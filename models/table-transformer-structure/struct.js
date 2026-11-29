// Shared client helpers, procedural canvas samples, geometry & grid reconstruction,
// and design-system-compliant styles for the Table Transformer Structure v1.1-all suite.
//
// Zero bundled raster images: all sample tables, full-page documents, and whiteboard sketches are
// rendered deterministically on an HTML <canvas> at runtime.

const BASE = "/web-ai-showcase/models/table-transformer-structure";

export const STRUCT_MODEL_ID = "Xenova/table-transformer-structure-recognition-v1.1-all";
export const DETECT_MODEL_ID = "Xenova/table-transformer-detection";

export const STRUCT_LABELS = [
  "table",
  "table column",
  "table row",
  "table column header",
  "table projected row header",
  "table spanning cell",
];

// High-contrast canvas stroke/fill colors (used only for canvas vector overlays & legend swatches).
export const STRUCT_META = {
  "table": {
    color: "#334155",
    short: "Table",
    desc: "Outer boundary of the whole table region.",
  },
  "table column": {
    color: "#0f766e",
    short: "Column",
    desc: "Vertical band spanning the height of one column.",
  },
  "table row": {
    color: "#1d4ed8",
    short: "Row",
    desc: "Horizontal band spanning the width of one row.",
  },
  "table column header": {
    color: "#be185d",
    short: "Column header",
    desc: "Top header band naming the columns below it.",
  },
  "table projected row header": {
    color: "#7e22ce",
    short: "Projected row header",
    desc: "Section divider row spanning across columns inside the table body.",
  },
  "table spanning cell": {
    color: "#b45309",
    short: "Spanning cell",
    desc: "Merged cell spanning multiple rows or columns (rowspan / colspan).",
  },
};

export function structColor(label) {
  return STRUCT_META[label]?.color || "#b91c1c";
}

export function escapeHTML(s) {
  return String(s).replace(/[&<>"']/g, (c) => (
    { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]
  ));
}

// ── Worker clients (all inference stays off the main thread) ────────────────

class BaseWorkerClient {
  constructor(workerUrl) {
    this._workerUrl = workerUrl;
    this.worker = null;
    this.ready = false;
    this.device = "wasm";
    this._loadWaiters = [];
    this._pending = new Map();
    this._id = 0;
    this.onProgress = null;
  }

  _ensureWorker() {
    if (this.worker) return;
    this.worker = new Worker(this._workerUrl, { type: "module" });
    this.worker.addEventListener("message", (e) => this._onMessage(e.data));
    this.worker.addEventListener("error", (e) => {
      const err = new Error(e.message || "Worker failed to start");
      this._rejectAll(err);
    });
  }

  _rejectAll(err) {
    for (const w of this._loadWaiters) w.reject(err);
    this._loadWaiters = [];
    for (const [, p] of this._pending) p.reject(err);
    this._pending.clear();
  }

  _onMessage(msg) {
    if (!msg) return;
    if (msg.type === "progress") {
      this.onProgress?.(msg.p);
    } else if (msg.type === "ready") {
      this.ready = true;
      this.device = msg.device || "wasm";
      for (const w of this._loadWaiters) w.resolve(this.device);
      this._loadWaiters = [];
    } else if (msg.type === "result" || msg.type === "disposed") {
      const p = this._pending.get(msg.id);
      if (p) {
        this._pending.delete(msg.id);
        p.resolve(msg);
      }
    } else if (msg.type === "error") {
      const err = new Error(msg.message || "Worker inference error");
      if (msg.id != null && this._pending.has(msg.id)) {
        this._pending.get(msg.id).reject(err);
        this._pending.delete(msg.id);
      } else {
        this._rejectAll(err);
      }
    }
  }

  load(onProgress) {
    if (onProgress) this.onProgress = onProgress;
    if (this.ready && this.worker) return Promise.resolve(this.device);
    this._ensureWorker();
    return new Promise((resolve, reject) => {
      this._loadWaiters.push({ resolve, reject });
      this.worker.postMessage({ type: "load" });
    });
  }

  _run(image, threshold) {
    this._ensureWorker();
    const id = ++this._id;
    return new Promise((resolve, reject) => {
      this._pending.set(id, { resolve, reject });
      this.worker.postMessage({ type: "run", id, image, threshold });
    });
  }

  async dispose() {
    this.ready = false;
    if (!this.worker) return;
    const w = this.worker;
    this.worker = null;
    try {
      const id = ++this._id;
      await Promise.race([
        new Promise((resolve, reject) => {
          this._pending.set(id, { resolve, reject });
          w.postMessage({ type: "dispose", id });
        }),
        new Promise((r) => setTimeout(r, 800)),
      ]);
    } catch {
      /* ignore teardown errors */
    } finally {
      this._pending.clear();
      this._loadWaiters = [];
      w.terminate();
    }
  }
}

export class StructureClient extends BaseWorkerClient {
  constructor() {
    super(`${BASE}/worker.js`);
  }
  recognize(imageURL, threshold = 0.25) {
    return this._run(imageURL, threshold);
  }
}

export class DetectionClient extends BaseWorkerClient {
  constructor() {
    super(`${BASE}/detect-worker.js`);
  }
  detect(imageURL, threshold = 0.3) {
    return this._run(imageURL, threshold);
  }
}

// ── Image & file utilities ──────────────────────────────────────────────────

export function fileToDataURL(file) {
  return new Promise((resolve, reject) => {
    const r = new FileReader();
    r.onload = () => resolve(r.result);
    r.onerror = () => reject(r.error || new Error("Could not read file"));
    r.readAsDataURL(file);
  });
}

export function decodeImage(url) {
  return new Promise((resolve, reject) => {
    const im = new Image();
    im.onload = () => resolve(im);
    im.onerror = () => reject(new Error("Could not decode image"));
    im.src = url;
  });
}

export function cropBoxToDataURL(img, box, pad = 0.06) {
  const iw = img.naturalWidth || img.width;
  const ih = img.naturalHeight || img.height;
  const bw = Math.max(1, box.xmax - box.xmin);
  const bh = Math.max(1, box.ymax - box.ymin);
  const sx = Math.max(0, Math.round(box.xmin - bw * pad));
  const sy = Math.max(0, Math.round(box.ymin - bh * pad));
  const sw = Math.max(1, Math.min(iw - sx, Math.round(bw * (1 + 2 * pad))));
  const sh = Math.max(1, Math.min(ih - sy, Math.round(bh * (1 + 2 * pad))));
  const cv = document.createElement("canvas");
  cv.width = sw;
  cv.height = sh;
  cv.getContext("2d").drawImage(img, sx, sy, sw, sh, 0, 0, sw, sh);
  return { url: cv.toDataURL("image/png"), sx, sy, sw, sh };
}

export function copyText(str) {
  if (navigator.clipboard?.writeText) {
    return navigator.clipboard.writeText(str);
  }
  const ta = document.createElement("textarea");
  ta.value = str;
  ta.style.position = "fixed";
  ta.style.opacity = "0";
  document.body.append(ta);
  ta.select();
  document.execCommand("copy");
  ta.remove();
  return Promise.resolve();
}

export function downloadFile(filename, text, mime = "text/plain;charset=utf-8") {
  const blob = new Blob([text], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

// ── Procedural sample table generators (zero raster files!) ─────────────────

function makeCanvas(w, h) {
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  const ctx = c.getContext("2d");
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, w, h);
  return { c, ctx };
}

/** Sample 1: FinTabNet-style quarterly financial table with horizontal rules & grouped header. */
function renderQuarterlyTable() {
  const W = 820, H = 440;
  const { c, ctx } = makeCanvas(W, H);
  const x0 = 40, y0 = 42, tw = W - 80;
  const colW = [230, 125, 125, 125, 135];
  const colX = [x0];
  for (let i = 0; i < colW.length; i++) colX.push(colX[i] + colW[i]);

  ctx.textBaseline = "middle";
  // Top rule
  ctx.strokeStyle = "#111827";
  ctx.lineWidth = 2.5;
  ctx.beginPath();
  ctx.moveTo(x0, y0);
  ctx.lineTo(x0 + tw, y0);
  ctx.stroke();

  // Super-header row (spanning Q1–Q4)
  const shH = 38;
  ctx.fillStyle = "#f1f5f9";
  ctx.fillRect(x0, y0 + 1, tw, shH + 40);

  ctx.fillStyle = "#0f172a";
  ctx.font = "700 15px Georgia, serif";
  ctx.textAlign = "left";
  ctx.fillText("Financial Metric ($M)", colX[0] + 12, y0 + 40);

  ctx.textAlign = "center";
  ctx.fillText("FY 2026 Quarterly Performance", (colX[1] + colX[4]) / 2, y0 + shH / 2 + 1);
  ctx.fillText("Full Year", (colX[4] + colX[5]) / 2, y0 + 40);

  // Rule under grouped header span
  ctx.strokeStyle = "#64748b";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(colX[1] + 8, y0 + shH);
  ctx.lineTo(colX[4] - 8, y0 + shH);
  ctx.stroke();

  // Sub-header labels
  const subY = y0 + shH + 20;
  ctx.font = "700 14px system-ui, sans-serif";
  ["Q1", "Q2", "Q3"].forEach((q, idx) => {
    ctx.fillText(q, (colX[idx + 1] + colX[idx + 2]) / 2, subY);
  });

  // Header bottom rule
  const bodyTop = y0 + shH + 42;
  ctx.strokeStyle = "#111827";
  ctx.lineWidth = 1.8;
  ctx.beginPath();
  ctx.moveTo(x0, bodyTop);
  ctx.lineTo(x0 + tw, bodyTop);
  ctx.stroke();

  const rows = [
    ["Cloud & Platform Revenue", "142.4", "158.9", "171.2", "658.4"],
    ["Enterprise Subscriptions", "98.6", "104.2", "112.5", "434.8"],
    ["Hardware & Edge Devices", "34.1", "36.8", "41.0", "156.2"],
    ["Gross Operating Margin", "68.2%", "69.4%", "70.1%", "69.8%"],
    ["R&D Investment", "41.0", "43.5", "46.2", "179.4"],
    ["Net Operating Income", "84.2", "96.4", "109.8", "401.6"],
  ];

  const rowH = 48;
  rows.forEach((vals, r) => {
    const ry = bodyTop + r * rowH;
    const isTotal = r === rows.length - 1;
    if (isTotal) {
      ctx.fillStyle = "#f8fafc";
      ctx.fillRect(x0, ry, tw, rowH);
      ctx.strokeStyle = "#111827";
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(x0, ry);
      ctx.lineTo(x0 + tw, ry);
      ctx.stroke();
    } else if (r > 0) {
      ctx.strokeStyle = "#cbd5e1";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(x0, ry);
      ctx.lineTo(x0 + tw, ry);
      ctx.stroke();
    }

    ctx.fillStyle = "#0f172a";
    ctx.font = isTotal ? "700 15px system-ui, sans-serif" : "500 15px system-ui, sans-serif";
    ctx.textAlign = "left";
    ctx.fillText(vals[0], colX[0] + 12, ry + rowH / 2);

    ctx.font = isTotal ? "700 15px ui-monospace, monospace" : "400 15px ui-monospace, monospace";
    ctx.textAlign = "right";
    for (let ci = 1; ci < vals.length; ci++) {
      ctx.fillText(vals[ci], colX[ci + 1] - 16, ry + rowH / 2);
    }
  });

  // Double bottom rule
  const botY = bodyTop + rows.length * rowH;
  ctx.strokeStyle = "#111827";
  ctx.lineWidth = 2.2;
  ctx.beginPath();
  ctx.moveTo(x0, botY);
  ctx.lineTo(x0 + tw, botY);
  ctx.moveTo(x0, botY + 4);
  ctx.lineTo(x0 + tw, botY + 4);
  ctx.stroke();

  return c.toDataURL("image/png");
}

/** Sample 2: Fully bordered commercial invoice line-items table. */
function renderInvoiceTable() {
  const W = 820, H = 430;
  const { c, ctx } = makeCanvas(W, H);
  const x0 = 36, y0 = 36, tw = W - 72;
  const colW = [105, 295, 85, 130, 133];
  const colX = [x0];
  for (let i = 0; i < colW.length; i++) colX.push(colX[i] + colW[i]);

  const headers = ["SKU", "Line Item Description", "Qty", "Unit Price", "Amount"];
  const rows = [
    ["HW-104", "Edge NPU Compute Module", "4", "$245.00", "$980.00"],
    ["SW-209", "On-Device SDK Annual Seat", "12", "$85.00", "$1,020.00"],
    ["CA-018", "Shielded USB4 Sensor Cable", "8", "$22.50", "$180.00"],
    ["SV-401", "Model Quantization Audit", "1", "$1,450.00", "$1,450.00"],
    ["SV-412", "Accessibility Conformance QA", "2", "$320.00", "$640.00"],
    ["TOTAL", "Total Due (Net 30, USD)", "27", "—", "$4,270.00"],
  ];

  const hdrH = 48;
  const rowH = 50;
  const totalH = hdrH + rows.length * rowH;

  // Header background
  ctx.fillStyle = "#1e293b";
  ctx.fillRect(x0, y0, tw, hdrH);

  // Zebra rows + total fill
  rows.forEach((_, r) => {
    const ry = y0 + hdrH + r * rowH;
    if (r === rows.length - 1) {
      ctx.fillStyle = "#e2e8f0";
      ctx.fillRect(x0, ry, tw, rowH);
    } else if (r % 2 === 1) {
      ctx.fillStyle = "#f8fafc";
      ctx.fillRect(x0, ry, tw, rowH);
    }
  });

  // Grid lines
  ctx.strokeStyle = "#475569";
  ctx.lineWidth = 1.4;
  ctx.strokeRect(x0, y0, tw, totalH);
  for (let i = 1; i < colX.length - 1; i++) {
    ctx.beginPath();
    ctx.moveTo(colX[i], y0);
    ctx.lineTo(colX[i], y0 + totalH);
    ctx.stroke();
  }
  for (let r = 0; r < rows.length; r++) {
    const ry = y0 + hdrH + r * rowH;
    ctx.beginPath();
    ctx.moveTo(x0, ry);
    ctx.lineTo(x0 + tw, ry);
    ctx.stroke();
  }

  // Header text
  ctx.textBaseline = "middle";
  ctx.fillStyle = "#ffffff";
  ctx.font = "700 15px system-ui, sans-serif";
  headers.forEach((h, i) => {
    ctx.textAlign = i >= 2 ? "right" : "left";
    const tx = i >= 2 ? colX[i + 1] - 14 : colX[i] + 12;
    ctx.fillText(h, tx, y0 + hdrH / 2);
  });

  // Body text
  rows.forEach((vals, r) => {
    const ry = y0 + hdrH + r * rowH + rowH / 2;
    const isTotal = r === rows.length - 1;
    ctx.fillStyle = "#0f172a";
    vals.forEach((v, i) => {
      ctx.font = isTotal
        ? "700 15px system-ui, sans-serif"
        : (i === 0 || i >= 2 ? "500 14px ui-monospace, monospace" : "400 15px system-ui, sans-serif");
      ctx.textAlign = i >= 2 ? "right" : "left";
      const tx = i >= 2 ? colX[i + 1] - 14 : colX[i] + 12;
      ctx.fillText(v, tx, ry);
    });
  });

  return c.toDataURL("image/png");
}

/** Sample 3: Lab & conference schedule with projected row headers + spanning break row. */
function renderScheduleTable() {
  const W = 820, H = 460;
  const { c, ctx } = makeCanvas(W, H);
  const x0 = 36, y0 = 34, tw = W - 72;
  const colW = [128, 220, 210, 190];
  const colX = [x0];
  for (let i = 0; i < colW.length; i++) colX.push(colX[i] + colW[i]);

  const rowSpecs = [
    { kind: "header", cells: ["Time", "Main Hall A", "Workshop Room B", "Lab Track C"] },
    { kind: "section", text: "Morning Session — Foundations" },
    { kind: "row", cells: ["09:00–10:00", "WebGPU Architecture", "ONNX Quantization", "Canvas & Workers"] },
    { kind: "row", cells: ["10:15–11:15", "Document Layout AI", "DETR Object Queries", "Table Parsing Lab"] },
    { kind: "span", time: "11:30–12:30", text: "Keynote Panel & Live Browser Demo Showcase (All Tracks)" },
    { kind: "section", text: "Afternoon Session — Production" },
    { kind: "row", cells: ["13:30–14:30", "Offline Cache UX", "WASM SIMD Tuning", "Multi-Model Chains"] },
    { kind: "row", cells: ["14:45–15:45", "Privacy & Provenance", "Mobile Perf Audits", "Export Pipelines"] },
  ];

  const rowHeights = rowSpecs.map((r) => (r.kind === "header" ? 48 : r.kind === "section" ? 38 : 48));
  const totalH = rowHeights.reduce((a, b) => a + b, 0);

  let y = y0;
  ctx.textBaseline = "middle";
  rowSpecs.forEach((spec, idx) => {
    const h = rowHeights[idx];
    if (spec.kind === "header") {
      ctx.fillStyle = "#312e81";
      ctx.fillRect(x0, y, tw, h);
      ctx.fillStyle = "#ffffff";
      ctx.font = "700 15px system-ui, sans-serif";
      ctx.textAlign = "left";
      spec.cells.forEach((t, i) => ctx.fillText(t, colX[i] + 12, y + h / 2));
    } else if (spec.kind === "section") {
      ctx.fillStyle = "#e0e7ff";
      ctx.fillRect(x0, y, tw, h);
      ctx.fillStyle = "#1e1b4b";
      ctx.font = "700 14px system-ui, sans-serif";
      ctx.textAlign = "left";
      ctx.fillText(spec.text, x0 + 12, y + h / 2);
    } else if (spec.kind === "span") {
      ctx.fillStyle = "#fef3c7";
      ctx.fillRect(x0, y, tw, h);
      ctx.fillStyle = "#0f172a";
      ctx.font = "600 14px ui-monospace, monospace";
      ctx.textAlign = "left";
      ctx.fillText(spec.time, colX[0] + 12, y + h / 2);
      ctx.font = "700 14px system-ui, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText(spec.text, (colX[1] + colX[4]) / 2, y + h / 2);
    } else {
      ctx.fillStyle = idx % 2 === 0 ? "#ffffff" : "#f8fafc";
      ctx.fillRect(x0, y, tw, h);
      ctx.fillStyle = "#0f172a";
      ctx.textAlign = "left";
      spec.cells.forEach((t, i) => {
        ctx.font = i === 0 ? "500 14px ui-monospace, monospace" : "400 14px system-ui, sans-serif";
        ctx.fillText(t, colX[i] + 12, y + h / 2);
      });
    }

    // Horizontal line
    ctx.strokeStyle = "#64748b";
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.moveTo(x0, y);
    ctx.lineTo(x0 + tw, y);
    ctx.stroke();

    // Vertical lines (skip inside section headers; skip col 2/3 inside span)
    if (spec.kind === "header" || spec.kind === "row") {
      for (let i = 1; i < colX.length - 1; i++) {
        ctx.beginPath();
        ctx.moveTo(colX[i], y);
        ctx.lineTo(colX[i], y + h);
        ctx.stroke();
      }
    } else if (spec.kind === "span") {
      ctx.beginPath();
      ctx.moveTo(colX[1], y);
      ctx.lineTo(colX[1], y + h);
      ctx.stroke();
    }

    y += h;
  });

  ctx.strokeStyle = "#1e293b";
  ctx.lineWidth = 1.6;
  ctx.strokeRect(x0, y0, tw, totalH);
  return c.toDataURL("image/png");
}

export const SAMPLE_TABLES = [
  {
    id: "quarterly",
    label: "Quarterly Financials",
    blurb: "FinTabNet-style horizontal rules + grouped header",
    render: renderQuarterlyTable,
  },
  {
    id: "invoice",
    label: "Invoice Line-Items",
    blurb: "Bordered 5×7 commercial invoice grid",
    render: renderInvoiceTable,
  },
  {
    id: "schedule",
    label: "Lab Schedule",
    blurb: "Projected section headers + spanning keynote row",
    render: renderScheduleTable,
  },
];

// ── Full-page document generators for Multi-Model (Stage 1 Detect → Stage 2 Structure) ──

function drawParagraph(ctx, text, x, y, maxW, lineH) {
  const words = text.split(" ");
  let line = "";
  let cy = y;
  for (const w of words) {
    const test = line ? `${line} ${w}` : w;
    if (ctx.measureText(test).width > maxW && line) {
      ctx.fillText(line, x, cy);
      line = w;
      cy += lineH;
    } else {
      line = test;
    }
  }
  if (line) {
    ctx.fillText(line, x, cy);
    cy += lineH;
  }
  return cy;
}

function drawEmbeddedTable(ctx, x0, y0, colW, headers, rows, opts = {}) {
  const tw = colW.reduce((a, b) => a + b, 0);
  const colX = [x0];
  for (let i = 0; i < colW.length; i++) colX.push(colX[i] + colW[i]);
  const hdrH = opts.hdrH || 38;
  const rowH = opts.rowH || 36;
  const totalH = hdrH + rows.length * rowH;

  ctx.fillStyle = opts.headerBg || "#1e293b";
  ctx.fillRect(x0, y0, tw, hdrH);

  rows.forEach((_, r) => {
    const ry = y0 + hdrH + r * rowH;
    ctx.fillStyle = r === rows.length - 1 && opts.boldLast
      ? "#e2e8f0"
      : (r % 2 === 1 ? "#f8fafc" : "#ffffff");
    ctx.fillRect(x0, ry, tw, rowH);
  });

  ctx.strokeStyle = "#475569";
  ctx.lineWidth = 1.2;
  ctx.strokeRect(x0, y0, tw, totalH);
  if (opts.verticals !== false) {
    for (let i = 1; i < colX.length - 1; i++) {
      ctx.beginPath();
      ctx.moveTo(colX[i], y0);
      ctx.lineTo(colX[i], y0 + totalH);
      ctx.stroke();
    }
  }
  for (let r = 0; r < rows.length; r++) {
    const ry = y0 + hdrH + r * rowH;
    ctx.beginPath();
    ctx.moveTo(x0, ry);
    ctx.lineTo(x0 + tw, ry);
    ctx.stroke();
  }

  ctx.textBaseline = "middle";
  ctx.fillStyle = opts.headerFg || "#ffffff";
  ctx.font = "700 13px system-ui, sans-serif";
  headers.forEach((h, i) => {
    const right = i >= (opts.rightFrom ?? 1);
    ctx.textAlign = right ? "right" : "left";
    ctx.fillText(h, right ? colX[i + 1] - 10 : colX[i] + 10, y0 + hdrH / 2);
  });

  rows.forEach((vals, r) => {
    const ry = y0 + hdrH + r * rowH + rowH / 2;
    const isLast = opts.boldLast && r === rows.length - 1;
    ctx.fillStyle = "#0f172a";
    vals.forEach((v, i) => {
      const right = i >= (opts.rightFrom ?? 1);
      ctx.font = isLast ? "700 13px system-ui, sans-serif" : "400 13px system-ui, sans-serif";
      ctx.textAlign = right ? "right" : "left";
      ctx.fillText(v, right ? colX[i + 1] - 10 : colX[i] + 10, ry);
    });
  });

  return y0 + totalH;
}

function renderAnnualMemoDoc() {
  const W = 820, H = 1040;
  const { c, ctx } = makeCanvas(W, H);
  ctx.fillStyle = "#0f172a";
  ctx.textAlign = "left";
  ctx.textBaseline = "top";
  ctx.font = "700 24px Georgia, serif";
  ctx.fillText("NORTHSTAR SYSTEMS — Q4 OPERATING BRIEF", 56, 48);

  ctx.fillStyle = "#475569";
  ctx.font = "500 13px ui-monospace, monospace";
  ctx.fillText("DOCUMENT ID: NS-2026-Q4  |  PREPARED FOR INTERNAL AUDIT  |  PAGE 1 OF 1", 56, 82);

  ctx.strokeStyle = "#cbd5e1";
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.moveTo(56, 108);
  ctx.lineTo(W - 56, 108);
  ctx.stroke();

  ctx.fillStyle = "#1e293b";
  ctx.font = "700 16px Georgia, serif";
  ctx.fillText("1. Executive Summary", 56, 130);
  ctx.font = "400 14px system-ui, sans-serif";
  let y = drawParagraph(
    ctx,
    "Browser-local AI deployments expanded across every enterprise segment during the fourth quarter. Reduced cloud inference egress lowered unit serving costs by 38% while keeping customer documents strictly on-device. Table 1 summarizes regional revenue, active seats, and gross margin across our four operating territories.",
    56,
    160,
    W - 112,
    22,
  );

  ctx.fillStyle = "#334155";
  ctx.font = "700 14px system-ui, sans-serif";
  ctx.fillText("Table 1. Regional Revenue & Margin Breakdown (FY 2026)", 56, y + 20);

  y = drawEmbeddedTable(
    ctx,
    56,
    y + 46,
    [220, 120, 120, 120, 128],
    ["Operating Region", "Q3 ($M)", "Q4 ($M)", "YoY Growth", "Gross Margin"],
    [
      ["North America", "64.2", "72.8", "+24.1%", "71.4%"],
      ["Europe & UK", "41.8", "47.5", "+19.6%", "69.8%"],
      ["Asia-Pacific", "28.4", "34.1", "+31.2%", "67.5%"],
      ["Latin America", "11.2", "13.6", "+22.8%", "65.1%"],
      ["Consolidated Total", "145.6", "168.0", "+23.9%", "69.7%"],
    ],
    { boldLast: true, rightFrom: 1, hdrH: 42, rowH: 42 },
  );

  ctx.textAlign = "left";
  ctx.textBaseline = "top";
  ctx.fillStyle = "#1e293b";
  ctx.font = "700 16px Georgia, serif";
  ctx.fillText("2. Operational Outlook & Notes", 56, y + 36);
  ctx.font = "400 14px system-ui, sans-serif";
  y = drawParagraph(
    ctx,
    "Capital expenditure remains concentrated in quantized model tooling and automated conformance benchmarks. Management expects edge WASM and WebGPU adoption to account for over 60% of interactive document extraction workloads in the coming fiscal year.",
    56,
    y + 66,
    W - 112,
    22,
  );
  drawParagraph(
    ctx,
    "Note: All figures are unaudited preliminary totals prepared for local pipeline verification. This synthetic document is generated client-side on HTML canvas.",
    56,
    y + 18,
    W - 112,
    20,
  );

  return c.toDataURL("image/png");
}

function renderInvoicePageDoc() {
  const W = 820, H = 1020;
  const { c, ctx } = makeCanvas(W, H);
  ctx.textAlign = "left";
  ctx.textBaseline = "top";

  ctx.fillStyle = "#0f172a";
  ctx.font = "700 28px Georgia, serif";
  ctx.fillText("INVOICE #2026-8841", 56, 48);
  ctx.fillStyle = "#475569";
  ctx.font = "500 14px system-ui, sans-serif";
  ctx.fillText("Meridian Precision Hardware Ltd.  ·  214 Harbor Way, Bristol BS1 4TR", 56, 86);

  // Bill-to / Meta boxes
  ctx.strokeStyle = "#cbd5e1";
  ctx.lineWidth = 1.2;
  ctx.strokeRect(56, 128, 330, 108);
  ctx.strokeRect(410, 128, 354, 108);

  ctx.fillStyle = "#0f172a";
  ctx.font = "700 13px system-ui, sans-serif";
  ctx.fillText("BILL TO", 72, 142);
  ctx.fillText("INVOICE DETAILS", 426, 142);
  ctx.font = "400 13px system-ui, sans-serif";
  ctx.fillText("Cobalt Labs Engineering", 72, 166);
  ctx.fillText("88 Market Street, Suite 400", 72, 186);
  ctx.fillText("San Francisco, CA 94105", 72, 206);

  ctx.fillText("Issue Date:  2026-11-15", 426, 166);
  ctx.fillText("Due Date:    2026-12-15 (Net 30)", 426, 186);
  ctx.fillText("PO Number:   PO-99214-EDGE", 426, 206);

  const yEnd = drawEmbeddedTable(
    ctx,
    56,
    284,
    [95, 293, 76, 118, 126],
    ["Code", "Item Description", "Qty", "Unit Cost", "Line Total"],
    [
      ["A-102", "Embedded Vision Camera Kit", "6", "$180.00", "$1,080.00"],
      ["A-215", "Industrial Aluminum Enclosure", "6", "$65.00", "$390.00"],
      ["C-088", "USB-C 10Gbps Braided Cable", "12", "$18.50", "$222.00"],
      ["S-500", "Factory Calibration Service", "1", "$450.00", "$450.00"],
      ["SUB", "Subtotal Before Tax", "25", "—", "$2,142.00"],
      ["DUE", "Balance Due (USD)", "—", "—", "$2,313.36"],
    ],
    { boldLast: true, rightFrom: 2, hdrH: 42, rowH: 42 },
  );

  ctx.textAlign = "left";
  ctx.textBaseline = "top";
  ctx.fillStyle = "#334155";
  ctx.font = "700 14px system-ui, sans-serif";
  ctx.fillText("Payment & Remittance Instructions", 56, yEnd + 40);
  ctx.font = "400 14px system-ui, sans-serif";
  drawParagraph(
    ctx,
    "Please reference Invoice #2026-8841 on all wire transfers. Direct billing inquiries to accounts@meridian-example.invalid. Late balances accrue 1.5% monthly interest after 30 days.",
    56,
    yEnd + 66,
    W - 112,
    22,
  );

  return c.toDataURL("image/png");
}

function renderDualTableDoc() {
  const W = 820, H = 1080;
  const { c, ctx } = makeCanvas(W, H);
  ctx.textAlign = "left";
  ctx.textBaseline = "top";

  ctx.fillStyle = "#0f172a";
  ctx.font = "700 22px Georgia, serif";
  ctx.fillText("On-Device Document Parsing: Benchmark Summary", 56, 44);
  ctx.fillStyle = "#334155";
  ctx.font = "400 14px system-ui, sans-serif";
  let y = drawParagraph(
    ctx,
    "This short technical note compares two-stage table extraction latency and accuracy across quantized ONNX checkpoints running in WebAssembly. Two separate tables appear on this page so stage one can detect both regions.",
    56,
    82,
    W - 112,
    21,
  );

  ctx.fillStyle = "#0f172a";
  ctx.font = "700 14px system-ui, sans-serif";
  ctx.fillText("Table 1. Checkpoint Footprint & Throughput", 56, y + 18);
  y = drawEmbeddedTable(
    ctx,
    56,
    y + 42,
    [258, 140, 150, 160],
    ["Model Stage", "Quantization", "Size (MB)", "WASM Latency"],
    [
      ["Table Detection", "q8", "30.0", "520 ms"],
      ["Structure v1.1-all", "q8", "30.3", "650 ms"],
      ["Combined Pipeline", "q8 + q8", "60.3", "1,170 ms"],
    ],
    { boldLast: true, rightFrom: 2, hdrH: 38, rowH: 38 },
  );

  ctx.textAlign = "left";
  ctx.textBaseline = "top";
  ctx.fillStyle = "#334155";
  ctx.font = "400 14px system-ui, sans-serif";
  y = drawParagraph(
    ctx,
    "Because both models share a ResNet-18 backbone with 6 encoder and 6 decoder layers, memory pressure stays modest even on mobile devices. Table 2 lists class-level detection targets produced during stage two.",
    56,
    y + 28,
    W - 112,
    21,
  );

  ctx.fillStyle = "#0f172a";
  ctx.font = "700 14px system-ui, sans-serif";
  ctx.fillText("Table 2. Structural Classes & Downstream Roles", 56, y + 18);
  drawEmbeddedTable(
    ctx,
    56,
    y + 42,
    [220, 180, 308],
    ["Class Label", "Geometry", "Downstream Pipeline Role"],
    [
      ["table row", "Horizontal band", "Defines row index & baseline"],
      ["table column", "Vertical band", "Defines column index & width"],
      ["table column header", "Top band", "Maps to semantic <thead> rows"],
      ["table spanning cell", "Merged rect", "Computes colspan & rowspan"],
    ],
    { rightFrom: 99, hdrH: 38, rowH: 38 },
  );

  return c.toDataURL("image/png");
}

export const SAMPLE_DOCUMENTS = [
  {
    id: "annual-memo",
    label: "Quarterly Earnings Memo",
    blurb: "Full-page report with prose + 5×6 metrics table",
    render: renderAnnualMemoDoc,
  },
  {
    id: "invoice-page",
    label: "Commercial Invoice Page",
    blurb: "Letterhead, bill-to block, and line-items table",
    render: renderInvoicePageDoc,
  },
  {
    id: "dual-table",
    label: "Dual-Table Research Brief",
    blurb: "Two separate tables on one page — click either to inspect",
    render: renderDualTableDoc,
  },
];

// ── Whiteboard hand-drawn preset painter (for wild/) ────────────────────────

function wobbleLine(ctx, x1, y1, x2, y2, seed = 1) {
  const steps = 18;
  ctx.beginPath();
  for (let i = 0; i <= steps; i++) {
    const t = i / steps;
    const wob = Math.sin(t * Math.PI * 3 + seed * 1.7) * 1.6;
    const x = x1 + (x2 - x1) * t + (Math.abs(y2 - y1) > Math.abs(x2 - x1) ? wob : 0);
    const y = y1 + (y2 - y1) * t + (Math.abs(x2 - x1) >= Math.abs(y2 - y1) ? wob : 0);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.stroke();
}

export function drawWhiteboardPreset(canvas, presetId = "sprint") {
  const ctx = canvas.getContext("2d");
  const W = canvas.width, H = canvas.height;
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, W, H);

  const presets = {
    sprint: {
      cols: [42, 195, 425, 590, W - 42],
      rows: [44, 108, 184, 260, 336, 412],
      labels: [
        ["Task", "Owner", "Status", "Pts"],
        ["Worker API", "Maya", "Done", "3"],
        ["Grid Merge", "Devon", "Review", "5"],
        ["Canvas UI", "Priya", "Doing", "3"],
        ["CSV Export", "Alex", "Todo", "2"],
      ],
    },
    weekly: {
      cols: [40, 170, 360, 550, W - 40],
      rows: [42, 104, 182, 260, 338, 416],
      labels: [
        ["Day", "Morning", "Afternoon", "Goal"],
        ["Mon", "Spec", "Prototype", "MVP"],
        ["Tue", "Model", "Benchmark", "WASM"],
        ["Wed", "UI", "Mobile QA", "A11y"],
        ["Thu", "Docs", "Ship!", "v1.1"],
      ],
    },
    budget: {
      cols: [48, 340, 540, W - 48],
      rows: [48, 114, 188, 262, 336, 410],
      labels: [
        ["Category", "Planned", "Actual"],
        ["Hosting", "$120", "$95"],
        ["Domains", "$45", "$45"],
        ["Hardware", "$650", "$610"],
        ["Total", "$815", "$750"],
      ],
    },
  };

  const p = presets[presetId] || presets.sprint;
  ctx.lineCap = "round";
  ctx.lineJoin = "round";

  // Subtle marker highlight on header row
  ctx.fillStyle = "#eef2ff";
  ctx.fillRect(
    p.cols[0] + 2,
    p.rows[0] + 2,
    p.cols[p.cols.length - 1] - p.cols[0] - 4,
    p.rows[1] - p.rows[0] - 4,
  );

  // Horizontal whiteboard marker lines
  p.rows.forEach((ry, ri) => {
    ctx.strokeStyle = ri === 0 || ri === 1 || ri === p.rows.length - 1 ? "#1e293b" : "#334155";
    ctx.lineWidth = ri === 1 ? 3.4 : 2.6;
    wobbleLine(ctx, p.cols[0], ry, p.cols[p.cols.length - 1], ry, ri + 1);
  });

  // Vertical whiteboard marker lines
  p.cols.forEach((cx, ci) => {
    ctx.strokeStyle = "#1e293b";
    ctx.lineWidth = 2.6;
    wobbleLine(ctx, cx, p.rows[0], cx, p.rows[p.rows.length - 1], ci + 10);
  });

  // Handwritten-style marker labels inside cells
  ctx.textBaseline = "middle";
  ctx.textAlign = "left";
  p.labels.forEach((rowVals, ri) => {
    const cy = (p.rows[ri] + p.rows[ri + 1]) / 2;
    rowVals.forEach((txt, ci) => {
      ctx.fillStyle = ri === 0 ? "#1e1b4b" : "#0f172a";
      ctx.font = ri === 0
        ? "700 20px 'Comic Sans MS', 'Marker Felt', 'Chalkboard SE', cursive, sans-serif"
        : "500 18px 'Comic Sans MS', 'Marker Felt', 'Chalkboard SE', cursive, sans-serif";
      ctx.fillText(txt, p.cols[ci] + 14, cy);
    });
  });
}

// ── Geometry & Grid Reconstruction ──────────────────────────────────────────

export function filterParts(parts, threshold = 0.5, enabledLabels = null) {
  return (parts || []).filter((p) => {
    if (p.score < threshold) return false;
    if (enabledLabels && !enabledLabels.has(p.label)) return false;
    return true;
  });
}

/** 1-D NMS deduplication for overlapping row/column bands so duplicate DETR queries merge cleanly. */
function dedupeBands(items, axis) {
  const sorted = [...items].sort((a, b) => b.score - a.score);
  const kept = [];
  for (const item of sorted) {
    const a0 = axis === "y" ? item.box.ymin : item.box.xmin;
    const a1 = axis === "y" ? item.box.ymax : item.box.xmax;
    const lenA = Math.max(1, a1 - a0);
    const dup = kept.some((k) => {
      const b0 = axis === "y" ? k.box.ymin : k.box.xmin;
      const b1 = axis === "y" ? k.box.ymax : k.box.xmax;
      const inter = Math.max(0, Math.min(a1, b1) - Math.max(a0, b0));
      const lenB = Math.max(1, b1 - b0);
      return inter / Math.min(lenA, lenB) > 0.65;
    });
    if (!dup) kept.push(item);
  }
  return kept.sort((a, b) =>
    axis === "y" ? a.box.ymin - b.box.ymin : a.box.xmin - b.box.xmin
  );
}

function overlapRatio1D(a0, a1, b0, b1) {
  const inter = Math.max(0, Math.min(a1, b1) - Math.max(a0, b0));
  const denom = Math.max(1, a1 - a0);
  return inter / denom;
}

/**
 * Reconstruct a structured row × column grid + header flags + spanning cells + HTML/JSON skeletons
 * from raw Table Transformer structure boxes.
 */
export function reconstructGrid(parts) {
  const tableBoxes = parts.filter((p) => p.label === "table").sort((a, b) => b.score - a.score);
  const tableBox = tableBoxes[0]?.box || null;
  const rows = dedupeBands(parts.filter((p) => p.label === "table row"), "y");
  const cols = dedupeBands(parts.filter((p) => p.label === "table column"), "x");
  const colHeaders = parts.filter((p) => p.label === "table column header");
  const projHeaders = parts.filter((p) => p.label === "table projected row header");
  const spans = parts.filter((p) => p.label === "table spanning cell");

  const headerRowSet = new Set();
  const projectedRowSet = new Set();

  rows.forEach((row, r) => {
    if (colHeaders.some((h) => overlapRatio1D(row.box.ymin, row.box.ymax, h.box.ymin, h.box.ymax) > 0.45)) {
      headerRowSet.add(r);
    }
    if (projHeaders.some((h) => overlapRatio1D(row.box.ymin, row.box.ymax, h.box.ymin, h.box.ymax) > 0.5)) {
      projectedRowSet.add(r);
    }
  });

  // Compute span rectangles mapped onto (r0..r1, c0..c1)
  const resolvedSpans = [];
  for (const sp of spans) {
    const rHits = [];
    rows.forEach((row, r) => {
      if (overlapRatio1D(row.box.ymin, row.box.ymax, sp.box.ymin, sp.box.ymax) > 0.45) rHits.push(r);
    });
    const cHits = [];
    cols.forEach((col, c) => {
      if (overlapRatio1D(col.box.xmin, col.box.xmax, sp.box.xmin, sp.box.xmax) > 0.45) cHits.push(c);
    });
    if (rHits.length && cHits.length && (rHits.length > 1 || cHits.length > 1)) {
      resolvedSpans.push({
        r0: rHits[0],
        r1: rHits[rHits.length - 1],
        c0: cHits[0],
        c1: cHits[cHits.length - 1],
        score: sp.score,
        box: sp.box,
      });
    }
  }

  // Projected row headers span all columns in their row if no explicit span covers them.
  for (const r of projectedRowSet) {
    if (cols.length > 1 && !resolvedSpans.some((s) => s.r0 <= r && r <= s.r1)) {
      resolvedSpans.push({
        r0: r,
        r1: r,
        c0: 0,
        c1: cols.length - 1,
        score: rows[r].score,
        box: rows[r].box,
        projected: true,
      });
    }
  }

  const covered = new Set();
  const cells = [];

  for (let r = 0; r < rows.length; r++) {
    for (let c = 0; c < cols.length; c++) {
      const key = `${r}:${c}`;
      if (covered.has(key)) continue;

      const sp = resolvedSpans.find((s) => s.r0 === r && s.c0 === c);
      const rowspan = sp ? sp.r1 - sp.r0 + 1 : 1;
      const colspan = sp ? sp.c1 - sp.c0 + 1 : 1;

      for (let rr = r; rr < r + rowspan; rr++) {
        for (let cc = c; cc < c + colspan; cc++) {
          covered.add(`${rr}:${cc}`);
        }
      }

      const box = {
        xmin: Math.round(cols[c].box.xmin),
        ymin: Math.round(rows[r].box.ymin),
        xmax: Math.round(cols[c + colspan - 1].box.xmax),
        ymax: Math.round(rows[r + rowspan - 1].box.ymax),
      };

      cells.push({
        id: `R${r + 1}C${c + 1}`,
        r,
        c,
        rowspan,
        colspan,
        isHeader: headerRowSet.has(r),
        isProjectedHeader: projectedRowSet.has(r),
        isSpanning: rowspan > 1 || colspan > 1,
        score: +Math.min(rows[r].score, cols[c].score).toFixed(4),
        box,
      });
    }
  }

  // Build semantic HTML table skeleton string
  const buildRowHtml = (r) => {
    const rowCells = cells.filter((cell) => cell.r === r);
    const tds = rowCells.map((cell) => {
      const tag = cell.isHeader || cell.isProjectedHeader ? "th" : "td";
      const attrs = [
        cell.colspan > 1 ? ` colspan="${cell.colspan}"` : "",
        cell.rowspan > 1 ? ` rowspan="${cell.rowspan}"` : "",
        ` data-bbox="${cell.box.xmin},${cell.box.ymin},${cell.box.xmax},${cell.box.ymax}"`,
      ].join("");
      return `      <${tag}${attrs}>${cell.id}</${tag}>`;
    }).join("\n");
    return `    <tr>\n${tds}\n    </tr>`;
  };

  const headRows = [];
  const bodyRows = [];
  for (let r = 0; r < rows.length; r++) {
    if (headerRowSet.has(r)) headRows.push(buildRowHtml(r));
    else bodyRows.push(buildRowHtml(r));
  }

  const htmlLines = ["<table>"];
  if (headRows.length) {
    htmlLines.push("  <thead>", ...headRows, "  </thead>");
  }
  if (bodyRows.length) {
    htmlLines.push("  <tbody>", ...bodyRows, "  </tbody>");
  }
  htmlLines.push("</table>");
  const htmlSkeleton = htmlLines.join("\n");

  const csvLines = [
    "cell_id,row,col,rowspan,colspan,is_header,is_projected_header,xmin,ymin,xmax,ymax,width,height,confidence",
    ...cells.map((cell) => [
      cell.id,
      cell.r + 1,
      cell.c + 1,
      cell.rowspan,
      cell.colspan,
      cell.isHeader,
      cell.isProjectedHeader,
      cell.box.xmin,
      cell.box.ymin,
      cell.box.xmax,
      cell.box.ymax,
      Math.max(0, cell.box.xmax - cell.box.xmin),
      Math.max(0, cell.box.ymax - cell.box.ymin),
      cell.score,
    ].join(",")),
  ];
  const csvCoordinates = csvLines.join("\n");

  const jsonPayload = {
    model: STRUCT_MODEL_ID,
    dimensions: { rows: rows.length, columns: cols.length, cells: cells.length },
    tableBox: tableBox
      ? {
          xmin: Math.round(tableBox.xmin),
          ymin: Math.round(tableBox.ymin),
          xmax: Math.round(tableBox.xmax),
          ymax: Math.round(tableBox.ymax),
        }
      : null,
    headerRows: [...headerRowSet].map((r) => r + 1),
    projectedHeaderRows: [...projectedRowSet].map((r) => r + 1),
    cells,
  };

  return {
    tableBox,
    rows,
    cols,
    colHeaders,
    projHeaders,
    spans,
    headerRowSet,
    projectedRowSet,
    cells,
    htmlSkeleton,
    csvCoordinates,
    jsonPayload,
  };
}

// ── Canvas overlay renderers ────────────────────────────────────────────────

export function drawStructureOverlay(canvas, source, parts, opts = {}) {
  const w = source.naturalWidth || source.width;
  const h = source.naturalHeight || source.height;
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d");
  ctx.drawImage(source, 0, 0, w, h);

  const enabled = opts.enabledLabels || new Set(STRUCT_LABELS);
  const lw = Math.max(2, w / 360);
  const drawOrder = [
    "table",
    "table row",
    "table column",
    "table column header",
    "table projected row header",
    "table spanning cell",
  ];

  for (const label of drawOrder) {
    if (!enabled.has(label)) continue;
    const color = structColor(label);
    for (const p of parts) {
      if (p.label !== label) continue;
      const { xmin, ymin, xmax, ymax } = p.box;
      const bw = xmax - xmin;
      const bh = ymax - ymin;

      ctx.save();
      if (label === "table") {
        ctx.setLineDash([8, 5]);
        ctx.lineWidth = lw * 1.1;
        ctx.strokeStyle = color;
        ctx.strokeRect(xmin, ymin, bw, bh);
      } else if (
        label === "table column header" ||
        label === "table projected row header" ||
        label === "table spanning cell"
      ) {
        ctx.fillStyle = color + "2e";
        ctx.fillRect(xmin, ymin, bw, bh);
        ctx.lineWidth = lw * 1.25;
        ctx.strokeStyle = color;
        ctx.strokeRect(xmin, ymin, bw, bh);
      } else {
        ctx.fillStyle = color + "14";
        ctx.fillRect(xmin, ymin, bw, bh);
        ctx.lineWidth = lw;
        ctx.strokeStyle = color;
        ctx.strokeRect(xmin, ymin, bw, bh);
      }
      ctx.restore();
    }
  }

  // Optional cell intersection badges / highlight
  if (opts.cells && opts.showCellIds) {
    const fontPx = Math.max(11, Math.round(w / 72));
    ctx.font = `700 ${fontPx}px ui-monospace, monospace`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    for (const cell of opts.cells) {
      const cx = (cell.box.xmin + cell.box.xmax) / 2;
      const cy = (cell.box.ymin + cell.box.ymax) / 2;
      ctx.fillStyle = "rgba(15, 23, 42, 0.72)";
      const tw = ctx.measureText(cell.id).width + 8;
      ctx.fillRect(cx - tw / 2, cy - fontPx * 0.7, tw, fontPx * 1.4);
      ctx.fillStyle = "#ffffff";
      ctx.fillText(cell.id, cx, cy);
    }
  }

  if (opts.selectedCell) {
    const b = opts.selectedCell.box;
    ctx.save();
    ctx.fillStyle = "rgba(75, 58, 255, 0.22)";
    ctx.fillRect(b.xmin, b.ymin, b.xmax - b.xmin, b.ymax - b.ymin);
    ctx.lineWidth = Math.max(3.5, lw * 1.8);
    ctx.strokeStyle = "#4b3aff";
    ctx.strokeRect(b.xmin, b.ymin, b.xmax - b.xmin, b.ymax - b.ymin);
    ctx.restore();
  }
}

export function drawDocumentDetections(canvas, source, detections, selectedIdx = 0) {
  const w = source.naturalWidth || source.width;
  const h = source.naturalHeight || source.height;
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d");
  ctx.drawImage(source, 0, 0, w, h);

  const lw = Math.max(3, w / 240);
  const fontPx = Math.max(14, Math.round(w / 44));
  ctx.font = `700 ${fontPx}px system-ui, sans-serif`;
  ctx.textBaseline = "middle";
  ctx.textAlign = "left";

  detections.forEach((d, idx) => {
    const { xmin, ymin, xmax, ymax } = d.box;
    const active = idx === selectedIdx;
    const color = d.label === "table rotated" ? "#b45309" : (active ? "#4b3aff" : "#0f766e");
    ctx.save();
    ctx.fillStyle = active ? "rgba(75, 58, 255, 0.10)" : "rgba(15, 118, 110, 0.08)";
    ctx.fillRect(xmin, ymin, xmax - xmin, ymax - ymin);
    ctx.lineWidth = active ? lw * 1.7 : lw;
    ctx.strokeStyle = color;
    ctx.strokeRect(xmin, ymin, xmax - xmin, ymax - ymin);

    const badge = `#${idx + 1} ${d.label} ${(d.score * 100).toFixed(0)}%`;
    const padX = fontPx * 0.4;
    const th = fontPx * 1.45;
    const tw = ctx.measureText(badge).width + padX * 2;
    const ly = Math.max(0, ymin - th);
    ctx.fillStyle = color;
    ctx.fillRect(xmin, ly, tw, th);
    ctx.fillStyle = "#ffffff";
    ctx.fillText(badge, xmin + padX, ly + th / 2);
    ctx.restore();
  });
}

// ── Shared design-system-compliant CSS (zero raw hex for text/bg!) ──────────

export const STRUCT_CSS = `
.tts-stack { display: flex; flex-direction: column; gap: 0.75rem; min-inline-size: 0; }
.tts-row { display: flex; flex-wrap: wrap; gap: 0.5rem; align-items: center; }
.tts-grid-2 { display: grid; grid-template-columns: minmax(0, 1.15fr) minmax(0, 1fr); gap: 1rem; align-items: start; }
@media (max-width: 820px) {
  .tts-grid-2 { grid-template-columns: minmax(0, 1fr); }
}

.dropzone {
  border: 2px dashed var(--border-strong);
  border-radius: var(--radius);
  padding: 0.9rem 1rem;
  text-align: center;
  background: var(--bg-raised);
  cursor: pointer;
  color: var(--color);
  min-block-size: 48px;
  display: flex;
  align-items: center;
  justify-content: center;
  gap: 0.5rem;
}
.dropzone.drag { border-color: var(--accent); background: var(--bg-secondary); }

.sample-strip {
  display: flex;
  flex-wrap: wrap;
  gap: 0.5rem;
  margin-block: 0.5rem;
}
.sample-btn {
  background: var(--bg-raised);
  color: var(--color);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 0.5rem 0.85rem;
  min-block-size: 44px;
  text-align: left;
  display: flex;
  flex-direction: column;
  gap: 0.1rem;
  flex: 1 1 180px;
}
.sample-btn strong { font-size: 0.88rem; }
.sample-btn span { font-size: 0.76rem; color: var(--muted); }
.sample-btn[aria-pressed="true"] {
  border-color: var(--accent);
  box-shadow: inset 0 0 0 1px var(--accent);
}

.slider-row {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.6rem;
  margin-block: 0.5rem;
}
.slider-row label { font-size: 0.88rem; font-weight: 600; }
.slider-row input[type="range"] { flex: 1 1 180px; min-block-size: 44px; }
.slider-row output { font-family: var(--font-mono); font-size: 0.85rem; min-inline-size: 3.2em; text-align: right; }

.canvas-wrap {
  border: 1px solid var(--border);
  border-radius: var(--radius);
  background: var(--bg-raised);
  overflow: hidden;
  padding: 0.35rem;
}
.stage-canvas {
  display: block;
  inline-size: 100%;
  block-size: auto;
  border-radius: 6px;
}
.draw-canvas {
  display: block;
  inline-size: 100%;
  block-size: auto;
  border-radius: 6px;
  touch-action: none;
  cursor: crosshair;
}

.toggle-row {
  display: flex;
  flex-wrap: wrap;
  gap: 0.45rem;
  margin-block: 0.5rem;
}
.layer-toggle {
  display: inline-flex;
  align-items: center;
  gap: 0.45rem;
  border: 1px solid var(--border);
  border-radius: 999px;
  background: var(--bg-raised);
  color: var(--color);
  padding: 0.35rem 0.75rem;
  min-block-size: 44px;
  min-inline-size: 44px;
  font-size: 0.82rem;
  cursor: pointer;
}
.layer-toggle input[type="checkbox"] {
  flex: none;
  inline-size: 1.5rem;
  block-size: 1.5rem;
  min-inline-size: 24px;
  min-block-size: 24px;
  margin: 0;
  accent-color: var(--accent);
  cursor: pointer;
}
.layer-swatch {
  inline-size: 11px;
  block-size: 11px;
  border-radius: 3px;
  display: inline-block;
  flex-shrink: 0;
}

.readout {
  display: flex;
  flex-wrap: wrap;
  gap: 0.75rem 1.25rem;
  font-family: var(--font-mono);
  font-size: 0.8rem;
  color: var(--muted);
  margin-block-start: 0.6rem;
  padding-block-start: 0.55rem;
  border-top: 1px solid var(--border);
}
.readout b { color: var(--color); }

.grid-scroll {
  overflow-x: auto;
  max-inline-size: 100%;
  border: 1px solid var(--border);
  border-radius: 8px;
  background: var(--bg-raised);
  content-visibility: auto;
  contain-intrinsic-size: auto 240px;
}
@supports not (content-visibility: auto) {
  .grid-scroll { contain: layout style paint; }
}

.recon-grid {
  border-collapse: collapse;
  inline-size: 100%;
  font-size: 0.82rem;
  font-family: var(--font-mono);
}
.recon-grid th,
.recon-grid td {
  border: 1px solid var(--border);
  padding: 0.45rem 0.55rem;
  text-align: left;
  color: var(--color);
  min-inline-size: 56px;
}
.recon-grid th {
  background: var(--bg-secondary);
  font-weight: 700;
}
.recon-grid .cell-btn {
  background: transparent;
  color: var(--color);
  border: none;
  padding: 0.25rem 0.35rem;
  min-block-size: 44px;
  inline-size: 100%;
  text-align: left;
  font-family: var(--font-mono);
  font-size: 0.78rem;
  border-radius: 4px;
}
.recon-grid .cell-btn:hover,
.recon-grid .cell-btn[aria-pressed="true"] {
  background: var(--accent);
  color: var(--accent-ink);
}
.recon-grid td[data-spanning="true"],
.recon-grid th[data-spanning="true"] {
  border-style: dashed;
  border-width: 2px;
}

.inside-scroll {
  overflow-x: auto;
  max-inline-size: 100%;
  content-visibility: auto;
  contain-intrinsic-size: auto 320px;
}
@supports not (content-visibility: auto) {
  .inside-scroll { contain: layout style paint; }
}

.inside-table {
  inline-size: 100%;
  border-collapse: collapse;
  font-size: 0.84rem;
}
.inside-table th,
.inside-table td {
  border-bottom: 1px solid var(--border);
  padding: 0.45rem 0.55rem;
  text-align: left;
  vertical-align: top;
}
.inside-table th {
  color: var(--muted);
  font-weight: 600;
  white-space: nowrap;
}

.conf-bar-track {
  inline-size: 100%;
  min-inline-size: 72px;
  block-size: 8px;
  border-radius: 999px;
  background: var(--bg-secondary);
  overflow: hidden;
  border: 1px solid var(--border);
}
.conf-bar-fill {
  block-size: 100%;
  background: var(--accent);
}

.code-export {
  background: var(--bg-raised);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 0.75rem;
  overflow-x: auto;
  max-block-size: 280px;
  font-family: var(--font-mono);
  font-size: 0.78rem;
  line-height: 1.5;
  margin: 0;
  color: var(--color);
}

.wireframe-table {
  border-collapse: collapse;
  inline-size: 100%;
  background: var(--bg-raised);
}
.wireframe-table th,
.wireframe-table td {
  border: 1px solid var(--border);
  padding: 0.35rem;
}
.wireframe-table th {
  background: var(--bg-secondary);
}
.wireframe-table input {
  inline-size: 100%;
  min-inline-size: 52px;
  min-block-size: 44px;
  border: 1px solid transparent;
  background: transparent;
  color: var(--color);
  padding: 0.3rem 0.4rem;
  font-size: 0.85rem;
}
.wireframe-table input:focus {
  border-color: var(--accent);
  background: var(--bg-raised);
}

.stage-badge {
  display: inline-flex;
  align-items: center;
  gap: 0.35rem;
  font-family: var(--font-mono);
  font-size: 0.74rem;
  padding: 0.2rem 0.55rem;
  border-radius: 999px;
  border: 1px solid var(--border);
  background: var(--bg-raised);
  color: var(--color);
}
.pill-btn {
  min-block-size: 44px;
  padding: 0.45rem 0.85rem;
}
.status.err { color: var(--bad); font-weight: 600; }
.status.ok { color: var(--good); }
`;
