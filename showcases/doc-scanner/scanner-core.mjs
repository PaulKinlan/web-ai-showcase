// Pure, browser-free document reconstruction & procedural document engine for
// /showcases/doc-scanner/ (Tactile Document-to-Markdown & Table Scanner).
//
// Zero DOM dependencies so Node unit tests verify every geometry, spatial-join,
// hit-testing, and Markdown/CSV/JSON export invariant deterministically.

export const OCR_MODEL_ID = "PaddlePaddle/PP-OCRv5_mobile_det_onnx";
export const OCR_REC_MODEL_ID = "PaddlePaddle/PP-OCRv5_mobile_rec_onnx";
export const TABLE_MODEL_ID = "Xenova/table-transformer-structure-recognition-v1.1-all";

export const PRESET_WIDTH = 960;
export const PRESET_HEIGHT = 640;

export const DOCUMENT_PRESETS = [
  {
    id: "cloud-report",
    label: "Q4 Cloud Infrastructure Report",
    shortLabel: "Cloud Report",
    category: "Engineering Finance",
    expectedGrid: "5 × 4",
    summary: "Executive title, KPI metadata bar, 4×5 regional infrastructure table, and Q4 note.",
  },
  {
    id: "clinical-panel",
    label: "Clinical Chemistry Panel",
    shortLabel: "Chemistry Panel",
    category: "Lab Diagnostics",
    expectedGrid: "5 × 4",
    summary: "Laboratory header, synthetic specimen metadata, 4×5 analyte/reference table, and footer.",
  },
  {
    id: "roasters-invoice",
    label: "Harbor Roasters Wholesale Invoice",
    shortLabel: "Wholesale Invoice",
    category: "Commercial Billing",
    expectedGrid: "5 × 4",
    summary: "Vendor letterhead, invoice terms, 4×5 coffee line-item table, and subtotal/total summary.",
  },
  {
    id: "conf-schedule",
    label: "Conference Track Schedule",
    shortLabel: "Track Schedule",
    category: "Event Timetable",
    expectedGrid: "5 × 3",
    summary: "Summit track header, venue metadata, 3×5 time/session/room table, and on-device note.",
  },
];

// High-contrast canvas overlay palette (vector overlays only — never injected into CSS).
export const OVERLAY_COLORS = {
  ocr: "#3f35e8",
  ocrFill: "rgba(63, 53, 232, 0.09)",
  table: "#334155",
  "table column": "#0f766e",
  "table row": "#1d4ed8",
  "table column header": "#be185d",
  "table projected row header": "#7e22ce",
  "table spanning cell": "#b45309",
  activeStroke: "#156c32",
  activeFill: "rgba(21, 108, 50, 0.22)",
};

// ── Procedural High-Resolution Document Presets (Canvas 2D, Zero External Assets) ────────────────

function drawSheetBase(ctx, W, H, accentColor) {
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, W, H);
  // Subtle top editorial accent bar
  ctx.fillStyle = accentColor;
  ctx.fillRect(0, 0, W, 8);
}

function drawDocumentTable(ctx, { x0, y0, colWidths, headers, rows, headerBg, accentRule, rightAlignFrom = 99 }) {
  const totalW = colWidths.reduce((a, b) => a + b, 0);
  const colX = [x0];
  for (let i = 0; i < colWidths.length; i++) colX.push(colX[i] + colWidths[i]);

  const hdrH = 54;
  const rowH = 58;
  const totalH = hdrH + rows.length * rowH;

  // Header band
  ctx.fillStyle = headerBg;
  ctx.fillRect(x0, y0, totalW, hdrH);

  // Subtle zebra body rows
  for (let r = 0; r < rows.length; r++) {
    const ry = y0 + hdrH + r * rowH;
    ctx.fillStyle = r % 2 === 1 ? "#f6f7fa" : "#ffffff";
    ctx.fillRect(x0, ry, totalW, rowH);
  }

  // Crisp grid rules (optimal contrast for Table Transformer Structure v1.1-all)
  ctx.strokeStyle = "#475569";
  ctx.lineWidth = 1.5;
  ctx.strokeRect(x0, y0, totalW, totalH);

  // Vertical column dividers
  ctx.strokeStyle = "#cbd5e1";
  ctx.lineWidth = 1.25;
  for (let c = 1; c < colX.length - 1; c++) {
    ctx.beginPath();
    ctx.moveTo(colX[c], y0);
    ctx.lineTo(colX[c], y0 + totalH);
    ctx.stroke();
  }

  // Header separator rule
  ctx.strokeStyle = accentRule || "#1e293b";
  ctx.lineWidth = 1.8;
  ctx.beginPath();
  ctx.moveTo(x0, y0 + hdrH);
  ctx.lineTo(x0 + totalW, y0 + hdrH);
  ctx.stroke();

  // Horizontal row rules
  ctx.strokeStyle = "#cbd5e1";
  ctx.lineWidth = 1.2;
  for (let r = 1; r < rows.length; r++) {
    const ry = y0 + hdrH + r * rowH;
    ctx.beginPath();
    ctx.moveTo(x0, ry);
    ctx.lineTo(x0 + totalW, ry);
    ctx.stroke();
  }

  // Header labels
  ctx.textBaseline = "middle";
  ctx.fillStyle = "#ffffff";
  ctx.font = "700 17px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";
  headers.forEach((h, c) => {
    const right = c >= rightAlignFrom;
    ctx.textAlign = right ? "right" : "left";
    const tx = right ? colX[c + 1] - 20 : colX[c] + 20;
    ctx.fillText(h, tx, y0 + hdrH / 2);
  });

  // Body cells (generous horizontal margins keep DBNet boxes cleanly per-cell)
  rows.forEach((vals, r) => {
    const cy = y0 + hdrH + r * rowH + rowH / 2;
    vals.forEach((val, c) => {
      const right = c >= rightAlignFrom;
      ctx.textAlign = right ? "right" : "left";
      ctx.fillStyle = "#111827";
      ctx.font = "500 17px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";
      const tx = right ? colX[c + 1] - 20 : colX[c] + 20;
      ctx.fillText(val, tx, cy);
    });
  });

  ctx.textAlign = "left";
  ctx.textBaseline = "alphabetic";
  return y0 + totalH;
}

export function renderDocumentPreset(ctx, presetId = "cloud-report", W = PRESET_WIDTH, H = PRESET_HEIGHT) {
  ctx.save();
  if (presetId === "clinical-panel") {
    drawSheetBase(ctx, W, H, "#0f766e");

    ctx.fillStyle = "#0f766e";
    ctx.font = "700 13px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";
    ctx.fillText("MERIDIAN DIAGNOSTICS LAB", 48, 42);

    ctx.fillStyle = "#0f172a";
    ctx.font = "700 26px Georgia, 'Times New Roman', serif";
    ctx.fillText("Clinical Chemistry Panel", 48, 80);

    ctx.fillStyle = "#334155";
    ctx.font = "500 16px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";
    ctx.fillText("Specimen: CL-88412   Collected: 2026-11-20   Status: Verified", 48, 118);

    ctx.strokeStyle = "#cbd5e1";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(48, 140);
    ctx.lineTo(W - 48, 140);
    ctx.stroke();

    const yEnd = drawDocumentTable(ctx, {
      x0: 48,
      y0: 186,
      colWidths: [284, 190, 210, 180],
      headers: ["Analyte", "Result", "Reference", "Flag"],
      rows: [
        ["Glucose Fasting", "92 mg/dL", "70 - 99", "Normal"],
        ["Hemoglobin A1c", "5.4 %", "4.0 - 5.6", "Normal"],
        ["LDL Cholesterol", "138 mg/dL", "< 100", "High"],
        ["Vitamin D 25-OH", "24 ng/mL", "30 - 100", "Low"],
      ],
      headerBg: "#115e59",
      accentRule: "#0f766e",
      rightAlignFrom: 99,
    });

    ctx.fillStyle = "#475569";
    ctx.font = "500 16px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";
    ctx.fillText("Analyzer: ChemCore-400 Automated Unit. Synthetic clinical reference sample.", 48, yEnd + 62);
    ctx.restore();
    return;
  }

  if (presetId === "roasters-invoice") {
    drawSheetBase(ctx, W, H, "#7c2d12");

    ctx.fillStyle = "#7c2d12";
    ctx.font = "700 13px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";
    ctx.fillText("HARBOR ROASTERS CO.", 48, 42);

    ctx.fillStyle = "#0f172a";
    ctx.font = "700 26px Georgia, 'Times New Roman', serif";
    ctx.fillText("Wholesale Invoice #HR-2026-419", 48, 80);

    ctx.fillStyle = "#334155";
    ctx.font = "500 16px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";
    ctx.fillText("Bill To: Beacon Bakery   Issued: 2026-11-18   Terms: Net 30", 48, 118);

    ctx.strokeStyle = "#d6d3d1";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(48, 140);
    ctx.lineTo(W - 48, 140);
    ctx.stroke();

    const yEnd = drawDocumentTable(ctx, {
      x0: 48,
      y0: 186,
      colWidths: [324, 150, 190, 200],
      headers: ["Coffee Origin", "Qty", "Unit Price", "Line Total"],
      rows: [
        ["Ethiopia Yirgacheffe", "24 kg", "$18.50", "$444.00"],
        ["Colombia Huila Washed", "30 kg", "$16.00", "$480.00"],
        ["Guatemala Antigua", "18 kg", "$17.25", "$310.50"],
        ["Decaf Swiss Water", "12 kg", "$15.50", "$186.00"],
      ],
      headerBg: "#292524",
      accentRule: "#7c2d12",
      rightAlignFrom: 1,
    });

    ctx.fillStyle = "#1c1917";
    ctx.font = "700 17px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";
    ctx.fillText("Subtotal: $1,420.50   Freight: $64.00   Total Due: $1,484.50", 48, yEnd + 62);
    ctx.restore();
    return;
  }

  if (presetId === "conf-schedule") {
    drawSheetBase(ctx, W, H, "#312e81");

    ctx.fillStyle = "#312e81";
    ctx.font = "700 13px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";
    ctx.fillText("BROWSER AI SUMMIT 2026", 48, 42);

    ctx.fillStyle = "#0f172a";
    ctx.font = "700 26px Georgia, 'Times New Roman', serif";
    ctx.fillText("Conference Track Schedule", 48, 80);

    ctx.fillStyle = "#334155";
    ctx.font = "500 16px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";
    ctx.fillText("Venue: Pier 27 Pavilion   Date: Nov 28, 2026   Track: Local Runtime", 48, 118);

    ctx.strokeStyle = "#cbd5e1";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(48, 140);
    ctx.lineTo(W - 48, 140);
    ctx.stroke();

    const yEnd = drawDocumentTable(ctx, {
      x0: 48,
      y0: 186,
      colWidths: [170, 484, 210],
      headers: ["Time", "Session Title", "Room"],
      rows: [
        ["09:30", "WebGPU Matrix Kernels in Practice", "Hall A"],
        ["10:45", "Zero-Copy Web Worker Pipelines", "Room 204"],
        ["13:15", "Quantizing Vision Transformers", "Hall A"],
        ["14:30", "Offline Cache and Provenance UX", "Studio B"],
      ],
      headerBg: "#312e81",
      accentRule: "#1e1b4b",
      rightAlignFrom: 99,
    });

    ctx.fillStyle = "#475569";
    ctx.font = "500 16px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";
    ctx.fillText("All sessions include live browser demos running strictly on-device.", 48, yEnd + 62);
    ctx.restore();
    return;
  }

  // Default: "cloud-report" — Q4 Cloud Infrastructure Report
  drawSheetBase(ctx, W, H, "#3f35e8");

  ctx.fillStyle = "#3f35e8";
  ctx.font = "700 13px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";
  ctx.fillText("NORTHSTAR CLOUD ENGINEERING", 48, 42);

  ctx.fillStyle = "#0f172a";
  ctx.font = "700 26px Georgia, 'Times New Roman', serif";
  ctx.fillText("Q4 Cloud Infrastructure Report", 48, 80);

  ctx.fillStyle = "#334155";
  ctx.font = "500 16px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";
  ctx.fillText("Quarter: Q4 2026   Clusters: 42 Active   Total Spend: $184,200", 48, 118);

  ctx.strokeStyle = "#cbd5e1";
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.moveTo(48, 140);
  ctx.lineTo(W - 48, 140);
  ctx.stroke();

  const yEnd = drawDocumentTable(ctx, {
    x0: 48,
    y0: 186,
    colWidths: [254, 200, 200, 210],
    headers: ["Region", "Compute", "Storage", "Q4 Spend"],
    rows: [
      ["US-East (VA)", "148 nodes", "42.5 TB", "$68,400"],
      ["EU-West (IE)", "112 nodes", "31.8 TB", "$51,900"],
      ["AP-South (SG)", "84 nodes", "24.1 TB", "$39,200"],
      ["US-West (OR)", "56 nodes", "16.4 TB", "$24,700"],
    ],
    headerBg: "#1e293b",
    accentRule: "#0f172a",
    rightAlignFrom: 1,
  });

  ctx.fillStyle = "#475569";
  ctx.font = "500 16px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";
  ctx.fillText("Note: Edge WASM inference cut cloud GPU egress by 34% quarter-over-quarter.", 48, yEnd + 62);
  ctx.restore();
}

/**
 * Locate a prominent ruled/bordered table region inside a full-page document image so
 * Table Transformer Structure v1.1-all receives the cropped table geometry it was trained on.
 * Returns `{ x, y, width, height }` in document coordinates, or `null` when the image is
 * already a cropped table or has no distinct ruled sub-page region.
 */
export function detectTableCropRegion(rgba, width, height) {
  if (
    !rgba ||
    !Number.isFinite(width) ||
    !Number.isFinite(height) ||
    width < 120 ||
    height < 120 ||
    rgba.length < width * height * 4
  ) {
    return null;
  }

  const topSkip = Math.min(20, Math.round(height * 0.03));
  const botSkip = Math.max(topSkip + 1, height - Math.min(12, Math.round(height * 0.02)));
  const rowHasInk = new Uint8Array(height);
  const rowIsRule = new Uint8Array(height);
  const rowMinX = new Int32Array(height).fill(width);
  const rowMaxX = new Int32Array(height).fill(-1);

  for (let y = topSkip; y < botSkip; y++) {
    const base = y * width * 4;
    let run = 0;
    let maxRun = 0;
    let inkCount = 0;
    let xmin = width;
    let xmax = -1;

    for (let x = 0; x < width; x++) {
      const p = base + x * 4;
      // Alpha-composite transparent pixels over solid white so transparent PNGs never read as dark ink
      const a = rgba[p + 3];
      const r = a === 255 ? rgba[p] : ((rgba[p] * a + 255 * (255 - a)) / 255) | 0;
      const g = a === 255 ? rgba[p + 1] : ((rgba[p + 1] * a + 255 * (255 - a)) / 255) | 0;
      const b = a === 255 ? rgba[p + 2] : ((rgba[p + 2] * a + 255 * (255 - a)) / 255) | 0;
      const luma = (r * 77 + g * 150 + b * 29) >> 8;
      if (luma < 246) {
        inkCount++;
        if (x < xmin) xmin = x;
        if (x > xmax) xmax = x;
      }
      if (luma < 236) {
        run++;
        if (run > maxRun) maxRun = run;
      } else {
        run = 0;
      }
    }

    if (inkCount >= 4) {
      rowHasInk[y] = 1;
      rowMinX[y] = xmin;
      rowMaxX[y] = xmax;
    }
    if (maxRun >= width * 0.45) {
      rowIsRule[y] = 1;
    }
  }

  // Group vertically connected ink regions (allowing <= 22px internal whitespace inside rows)
  const maxInternalGap = Math.max(16, Math.round(height * 0.032));
  const regions = [];
  let y = topSkip;
  while (y < botSkip) {
    if (!rowHasInk[y]) {
      y++;
      continue;
    }
    let y0 = y;
    let y1 = y;
    let gap = 0;
    let ruleBands = 0;
    let inRule = false;
    let xmin = width;
    let xmax = -1;

    while (y < botSkip) {
      if (rowHasInk[y]) {
        y1 = y;
        gap = 0;
        if (rowMinX[y] < xmin) xmin = rowMinX[y];
        if (rowMaxX[y] > xmax) xmax = rowMaxX[y];
        if (rowIsRule[y]) {
          if (!inRule) {
            ruleBands++;
            inRule = true;
          }
        } else {
          inRule = false;
        }
      } else {
        inRule = false;
        gap++;
        if (gap > maxInternalGap) break;
      }
      y++;
    }

    const rh = y1 - y0 + 1;
    const rw = xmax - xmin + 1;
    if (ruleBands >= 2 && rh >= height * 0.22 && rw >= width * 0.45) {
      regions.push({ x0: xmin, y0, x1: xmax, y1, rh, rw, ruleBands });
    }
  }

  if (!regions.length) return null;
  regions.sort((a, b) => b.rh * b.rw - a.rh * a.rw);
  const best = regions[0];

  // If the region already occupies nearly the entire page height, no sub-crop is needed
  if (best.rh >= height * 0.84) return null;

  const pad = 18;
  const cx0 = Math.max(0, best.x0 - pad);
  const cy0 = Math.max(0, best.y0 - pad);
  const cx1 = Math.min(width, best.x1 + pad);
  const cy1 = Math.min(height, best.y1 + pad);
  return { x: cx0, y: cy0, width: cx1 - cx0, height: cy1 - cy0 };
}

// ── Spatial Geometry Utilities ──────────────────────────────────────────────────────────────────

function toRect(raw) {
  if (!raw) return null;
  const xmin = Number(raw.xmin ?? raw.x0);
  const ymin = Number(raw.ymin ?? raw.y0);
  const xmax = Number(raw.xmax ?? raw.x1);
  const ymax = Number(raw.ymax ?? raw.y1);
  if (![xmin, ymin, xmax, ymax].every(Number.isFinite)) return null;
  return {
    xmin: Math.min(xmin, xmax),
    ymin: Math.min(ymin, ymax),
    xmax: Math.max(xmin, xmax),
    ymax: Math.max(ymin, ymax),
  };
}

export function normalizeOcrLines(ocrLines) {
  const out = [];
  for (let i = 0; i < (ocrLines || []).length; i++) {
    const raw = ocrLines[i];
    const text = String(raw?.text ?? "").trim();
    const box = toRect(raw?.box);
    if (!text || !box) continue;
    const width = Math.max(1, box.xmax - box.xmin);
    const height = Math.max(1, box.ymax - box.ymin);
    out.push({
      index: out.length,
      id: `ocr-${out.length + 1}`,
      text,
      box,
      cx: (box.xmin + box.xmax) / 2,
      cy: (box.ymin + box.ymax) / 2,
      width,
      height,
      points: Array.isArray(raw.points) ? raw.points : null,
      recScore: Number.isFinite(raw.recScore) ? raw.recScore : (Number.isFinite(raw.score) ? raw.score : 1),
      detScore: Number.isFinite(raw.detScore) ? raw.detScore : 1,
      chars: Array.isArray(raw.chars) ? raw.chars : null,
      timeSteps: Number.isFinite(raw.timeSteps) ? raw.timeSteps : 0,
      assignment: null,
    });
  }
  return out;
}

function overlap1D(a0, a1, b0, b1) {
  return Math.max(0, Math.min(a1, b1) - Math.max(a0, b0));
}

function overlapRatio1D(a0, a1, b0, b1) {
  const inter = overlap1D(a0, a1, b0, b1);
  const denom = Math.max(1, a1 - a0);
  return inter / denom;
}

function dedupeBands(items, axis, maxOverlap = 0.6) {
  const sorted = [...items].sort((a, b) => (b.score ?? 1) - (a.score ?? 1));
  const kept = [];
  for (const item of sorted) {
    const a0 = axis === "y" ? item.box.ymin : item.box.xmin;
    const a1 = axis === "y" ? item.box.ymax : item.box.xmax;
    const lenA = Math.max(1, a1 - a0);
    const isDup = kept.some((k) => {
      const b0 = axis === "y" ? k.box.ymin : k.box.xmin;
      const b1 = axis === "y" ? k.box.ymax : k.box.xmax;
      const lenB = Math.max(1, b1 - b0);
      return overlap1D(a0, a1, b0, b1) / Math.min(lenA, lenB) > maxOverlap;
    });
    if (!isDup) kept.push(item);
  }
  return kept.sort((a, b) => (axis === "y" ? a.box.ymin - b.box.ymin : a.box.xmin - b.box.xmin));
}

function clusterVisualRows(lines) {
  const sorted = [...lines].sort((a, b) => a.cy - b.cy || a.box.xmin - b.box.xmin);
  const rows = [];
  for (const line of sorted) {
    let target = null;
    for (const row of rows) {
      const tol = Math.max(8, Math.min(row.avgH, line.height) * 0.65);
      if (Math.abs(line.cy - row.cy) <= tol) {
        target = row;
        break;
      }
    }
    if (!target) {
      rows.push({
        lines: [line],
        cy: line.cy,
        avgH: line.height,
        ymin: line.box.ymin,
        ymax: line.box.ymax,
        xmin: line.box.xmin,
        xmax: line.box.xmax,
      });
    } else {
      target.lines.push(line);
      const n = target.lines.length;
      target.cy = target.lines.reduce((s, l) => s + l.cy, 0) / n;
      target.avgH = target.lines.reduce((s, l) => s + l.height, 0) / n;
      target.ymin = Math.min(target.ymin, line.box.ymin);
      target.ymax = Math.max(target.ymax, line.box.ymax);
      target.xmin = Math.min(target.xmin, line.box.xmin);
      target.xmax = Math.max(target.xmax, line.box.xmax);
    }
  }
  for (const row of rows) {
    row.lines.sort((a, b) => a.box.xmin - b.box.xmin);
  }
  return rows.sort((a, b) => a.cy - b.cy);
}

/**
 * Geometric fallback when Table Transformer emits <2 rows or <2 columns (e.g. OCR-only pass
 * or a borderless thermal receipt). Finds the strongest contiguous run of multi-column visual rows.
 */
function buildGeometricFallbackGrid(lines) {
  if (lines.length < 4) return null;
  const visualRows = clusterVisualRows(lines);
  let bestRun = [];
  let currentRun = [];

  for (const row of visualRows) {
    if (row.lines.length >= 2) {
      currentRun.push(row);
      if (currentRun.length > bestRun.length) bestRun = currentRun;
    } else {
      currentRun = [];
    }
  }
  if (bestRun.length < 2) return null;

  // Cluster horizontal spans from the multi-column rows into columns
  const intervals = bestRun
    .flatMap((r) => r.lines.map((l) => ({ xmin: l.box.xmin, xmax: l.box.xmax })))
    .sort((a, b) => a.xmin - b.xmin);

  const colClusters = [];
  for (const iv of intervals) {
    const match = colClusters.find((c) => overlap1D(c.xmin, c.xmax, iv.xmin, iv.xmax) > 0);
    if (match) {
      match.xmin = Math.min(match.xmin, iv.xmin);
      match.xmax = Math.max(match.xmax, iv.xmax);
    } else {
      colClusters.push({ xmin: iv.xmin, xmax: iv.xmax });
    }
  }
  if (colClusters.length < 2) return null;

  const tableBox = {
    xmin: Math.min(...bestRun.map((r) => r.xmin)) - 8,
    ymin: Math.min(...bestRun.map((r) => r.ymin)) - 8,
    xmax: Math.max(...bestRun.map((r) => r.xmax)) + 8,
    ymax: Math.max(...bestRun.map((r) => r.ymax)) + 8,
  };

  const rows = bestRun.map((r) => ({
    score: 0.75,
    box: { xmin: tableBox.xmin, ymin: r.ymin - 4, xmax: tableBox.xmax, ymax: r.ymax + 4 },
  }));
  const cols = colClusters.map((c) => ({
    score: 0.75,
    box: { xmin: c.xmin - 4, ymin: tableBox.ymin, xmax: c.xmax + 4, ymax: tableBox.ymax },
  }));

  return { tableBox, rows, cols, headerRowSet: new Set([0]), spans: [], source: "fallback" };
}

function groupProseBlocks(lines, position, maxLineHeight) {
  if (!lines.length) return [];
  const visualRows = clusterVisualRows(lines);
  return visualRows.map((row, idx) => {
    const text = row.lines.map((l) => l.text).join(" ").replace(/\s+/g, " ").trim();
    const conf = row.lines.reduce((s, l) => s + l.recScore, 0) / row.lines.length;
    const isTopHeading =
      position === "before" &&
      idx <= 1 &&
      row.avgH >= maxLineHeight * 0.78 &&
      text.length <= 80 &&
      !text.includes("   ") &&
      !/^[A-Z0-9 ._-]+:\s/.test(text);
    const role = isTopHeading ? "heading" : (idx === 0 && position === "before" && text === text.toUpperCase() ? "eyebrow" : "paragraph");
    return {
      id: `prose-${position}-${idx + 1}`,
      position,
      role,
      text,
      box: {
        xmin: Math.round(row.xmin),
        ymin: Math.round(row.ymin),
        xmax: Math.round(row.xmax),
        ymax: Math.round(row.ymax),
      },
      ocrIndices: row.lines.map((l) => l.index),
      confidence: Math.round(conf * 1000) / 1000,
    };
  });
}

function pickBestBandIndex(center, lo, hi, bands, axis) {
  let bestIdx = -1;
  let bestScore = -Infinity;
  for (let i = 0; i < bands.length; i++) {
    const b0 = axis === "y" ? bands[i].box.ymin : bands[i].box.xmin;
    const b1 = axis === "y" ? bands[i].box.ymax : bands[i].box.xmax;
    const contains = center >= b0 && center <= b1 ? 1 : 0;
    const ov = overlapRatio1D(lo, hi, b0, b1);
    const dist = Math.abs(center - (b0 + b1) / 2);
    const score = contains * 10 + ov * 4 - dist * 0.001;
    if (score > bestScore) {
      bestScore = score;
      bestIdx = i;
    }
  }
  return bestIdx;
}

/**
 * If a wide OCR line crosses significantly into >=2 distinct columns, split its whitespace tokens
 * into per-column segments using CTC timesteps when aligned or proportional character offsets.
 */
function splitLineAcrossColumns(line, cols) {
  if (cols.length < 2 || !/\s/.test(line.text)) return null;
  const covered = [];
  for (let c = 0; c < cols.length; c++) {
    const cb = cols[c].box;
    const inter = overlap1D(line.box.xmin, line.box.xmax, cb.xmin, cb.xmax);
    const fracLine = inter / Math.max(1, line.width);
    const fracCol = inter / Math.max(1, cb.xmax - cb.xmin);
    if (inter > 6 && (fracLine >= 0.18 || fracCol >= 0.25)) {
      covered.push(c);
    }
  }
  if (covered.length < 2) return null;

  const tokens = [];
  const re = /\S+/g;
  let m;
  while ((m = re.exec(line.text)) !== null) {
    tokens.push({ word: m[0], start: m.index, end: m.index + m[0].length });
  }
  if (tokens.length < 2) return null;

  const hasCtc =
    Array.isArray(line.chars) &&
    line.chars.length >= line.text.length &&
    line.timeSteps > 0;
  const totalChars = Math.max(1, line.text.length);

  const buckets = new Map();
  for (const tok of tokens) {
    let midFrac = (tok.start + tok.end) / (2 * totalChars);
    if (hasCtc) {
      const c0 = line.chars[tok.start];
      const c1 = line.chars[Math.min(line.chars.length - 1, tok.end - 1)];
      const s0 = c0?.step ?? c0?.t;
      const s1 = c1?.step ?? c1?.t;
      if (Number.isFinite(s0) && Number.isFinite(s1)) {
        midFrac = Math.max(0, Math.min(1, ((s0 + s1) / 2) / line.timeSteps));
      }
    }
    const wx = line.box.xmin + midFrac * line.width;
    const colIdx = pickBestBandIndex(wx, wx - 2, wx + 2, cols, "x");
    if (colIdx < 0) continue;
    if (!buckets.has(colIdx)) buckets.set(colIdx, []);
    buckets.get(colIdx).push(tok.word);
  }
  if (buckets.size < 2) return null;
  return [...buckets.entries()].map(([col, words]) => ({
    col,
    text: words.join(" "),
  }));
}

// ── Spatial Join Engine: Chaining PP-OCRv5 Lines + Table Transformer Geometry ────────────────────

export function reconstructDocument(
  ocrLines,
  tableBoxes,
  { imgWidth = PRESET_WIDTH, imgHeight = PRESET_HEIGHT, tableThreshold = 0.5 } = {},
) {
  const lines = normalizeOcrLines(ocrLines);
  const parts = (tableBoxes || [])
    .filter((p) => p && Number(p.score ?? 1) >= tableThreshold && toRect(p.box))
    .map((p) => ({ label: p.label, score: Number(p.score ?? 1), box: toRect(p.box) }));

  const neuralRows = dedupeBands(parts.filter((p) => p.label === "table row"), "y");
  const neuralCols = dedupeBands(parts.filter((p) => p.label === "table column"), "x");
  const neuralTables = parts.filter((p) => p.label === "table").sort((a, b) => b.score - a.score);
  const colHeaders = parts.filter((p) => p.label === "table column header");
  const projHeaders = parts.filter((p) => p.label === "table projected row header");
  const spanParts = parts.filter((p) => p.label === "table spanning cell");

  let gridSpec = null;
  if (neuralRows.length >= 2 && neuralCols.length >= 2) {
    // If DETR detected a clear column-header band below stray pre-header rows (uncropped page),
    // keep rows from the column header downward so document titles stay in proseBefore.
    let activeRows = neuralRows;
    if (colHeaders.length > 0) {
      const headerTop = Math.min(...colHeaders.map((h) => h.box.ymin));
      const trimmed = neuralRows.filter((r) => r.box.ymax > headerTop + 6);
      if (trimmed.length >= 2) activeRows = trimmed;
    }

    const minRowY = Math.min(...activeRows.map((r) => r.box.ymin));
    const maxRowY = Math.max(...activeRows.map((r) => r.box.ymax));
    const minColX = Math.min(...neuralCols.map((c) => c.box.xmin));
    const maxColX = Math.max(...neuralCols.map((c) => c.box.xmax));
    const primary = neuralTables[0]?.box;
    const tableBox = primary
      ? {
          xmin: Math.min(primary.xmin, minColX),
          ymin: Math.min(Math.max(primary.ymin, minRowY - 4), minRowY),
          xmax: Math.max(primary.xmax, maxColX),
          ymax: Math.max(primary.ymax, maxRowY),
        }
      : { xmin: minColX, ymin: minRowY, xmax: maxColX, ymax: maxRowY };

    const headerRowSet = new Set();
    activeRows.forEach((row, r) => {
      if (colHeaders.some((h) => overlapRatio1D(row.box.ymin, row.box.ymax, h.box.ymin, h.box.ymax) > 0.45)) {
        headerRowSet.add(r);
      }
    });
    if (headerRowSet.size === 0) headerRowSet.add(0);

    const projectedRowSet = new Set();
    activeRows.forEach((row, r) => {
      if (projHeaders.some((h) => overlapRatio1D(row.box.ymin, row.box.ymax, h.box.ymin, h.box.ymax) > 0.45)) {
        projectedRowSet.add(r);
      }
    });

    gridSpec = {
      tableBox,
      rows: activeRows,
      cols: neuralCols,
      headerRowSet,
      projectedRowSet,
      spans: spanParts,
      source: "neural",
    };
  } else {
    gridSpec = buildGeometricFallbackGrid(lines);
  }

  // Separate prose OCR lines (outside table) from table-interior OCR lines
  const proseBeforeRaw = [];
  const proseAfterRaw = [];
  const tableLines = [];

  if (gridSpec) {
    const tb = gridSpec.tableBox;
    const pad = 6;
    for (const line of lines) {
      const insideCenter =
        line.cx >= tb.xmin - pad &&
        line.cx <= tb.xmax + pad &&
        line.cy >= tb.ymin - pad &&
        line.cy <= tb.ymax + pad;
      const ovX = overlap1D(line.box.xmin, line.box.xmax, tb.xmin, tb.xmax);
      const ovY = overlap1D(line.box.ymin, line.box.ymax, tb.ymin, tb.ymax);
      const areaFrac = (ovX * ovY) / Math.max(1, line.width * line.height);

      if (insideCenter || areaFrac >= 0.5) {
        tableLines.push(line);
      } else if (line.cy < tb.ymin) {
        proseBeforeRaw.push(line);
      } else {
        proseAfterRaw.push(line);
      }
    }
  } else {
    proseBeforeRaw.push(...lines);
  }

  const maxLineH = lines.reduce((m, l) => Math.max(m, l.height), 1);
  const proseBefore = groupProseBlocks(proseBeforeRaw, "before", maxLineH);
  const proseAfter = groupProseBlocks(proseAfterRaw, "after", maxLineH);
  const prose = [...proseBefore, ...proseAfter];
  for (const block of prose) {
    for (const idx of block.ocrIndices) {
      if (lines[idx]) lines[idx].assignment = { kind: "prose", targetId: block.id };
    }
  }

  // Build R x C cell grid and map every table-interior OCR box into its (row, col) cell
  let table = null;
  if (gridSpec) {
    const { rows, cols, headerRowSet, projectedRowSet = new Set(), tableBox, source } = gridSpec;
    const grid = [];
    const cells = [];

    for (let r = 0; r < rows.length; r++) {
      const rowCells = [];
      for (let c = 0; c < cols.length; c++) {
        const cell = {
          id: `R${r + 1}C${c + 1}`,
          row: r,
          col: c,
          isHeader: headerRowSet.has(r),
          isProjectedHeader: projectedRowSet.has(r),
          text: "",
          fragments: [],
          ocrIndices: [],
          ocrBoxes: [],
          confidence: null,
          box: {
            xmin: Math.round(cols[c].box.xmin),
            ymin: Math.round(rows[r].box.ymin),
            xmax: Math.round(cols[c].box.xmax),
            ymax: Math.round(rows[r].box.ymax),
          },
        };
        rowCells.push(cell);
        cells.push(cell);
      }
      grid.push(rowCells);
    }

    for (const line of tableLines) {
      const r = pickBestBandIndex(line.cy, line.box.ymin, line.box.ymax, rows, "y");
      if (r < 0) continue;

      const split = !projectedRowSet.has(r) ? splitLineAcrossColumns(line, cols) : null;
      if (split) {
        for (const seg of split) {
          const cell = grid[r][seg.col];
          cell.fragments.push({ text: seg.text, cx: line.cx, cy: line.cy, h: line.height, score: line.recScore });
          cell.ocrIndices.push(line.index);
          cell.ocrBoxes.push(line.box);
        }
        line.assignment = { kind: "cell", targetId: grid[r][split[0].col].id };
      } else {
        const c = pickBestBandIndex(line.cx, line.box.xmin, line.box.xmax, cols, "x");
        if (c < 0) continue;
        const cell = grid[r][c];
        cell.fragments.push({ text: line.text, cx: line.cx, cy: line.cy, h: line.height, score: line.recScore });
        cell.ocrIndices.push(line.index);
        cell.ocrBoxes.push(line.box);
        line.assignment = { kind: "cell", targetId: cell.id };
      }
    }

    let filledCells = 0;
    for (const cell of cells) {
      if (cell.fragments.length) {
        cell.fragments.sort((a, b) => {
          const tol = Math.min(a.h, b.h) * 0.5;
          if (Math.abs(a.cy - b.cy) <= tol) return a.cx - b.cx;
          return a.cy - b.cy;
        });
        cell.text = cell.fragments.map((f) => f.text).join(" ").replace(/\s+/g, " ").trim();
        const avgConf = cell.fragments.reduce((s, f) => s + f.score, 0) / cell.fragments.length;
        cell.confidence = Math.round(avgConf * 1000) / 1000;
        if (cell.text) filledCells++;
      }
      delete cell.fragments;
    }

    // When OCR lines are present, drop any 100%-empty phantom columns emitted on noisy layouts
    let finalCols = cols;
    let finalGrid = grid;
    let finalCells = cells;
    if (tableLines.length > 0 && cols.length > 2) {
      const keepColIndices = [];
      for (let c = 0; c < cols.length; c++) {
        if (grid.some((row) => row[c].text.length > 0)) keepColIndices.push(c);
      }
      if (keepColIndices.length >= 2 && keepColIndices.length < cols.length) {
        finalCols = keepColIndices.map((ci) => cols[ci]);
        finalCells = [];
        finalGrid = grid.map((row, r) =>
          keepColIndices.map((ci, newC) => {
            const id = `R${r + 1}C${newC + 1}`;
            const cell = { ...row[ci], col: newC, id };
            for (const idx of cell.ocrIndices) {
              if (lines[idx]?.assignment?.kind === "cell") {
                lines[idx].assignment = { kind: "cell", targetId: id };
              }
            }
            finalCells.push(cell);
            return cell;
          }),
        );
      }
    }

    table = {
      source,
      box: {
        xmin: Math.round(tableBox.xmin),
        ymin: Math.round(tableBox.ymin),
        xmax: Math.round(tableBox.xmax),
        ymax: Math.round(tableBox.ymax),
      },
      rows: rows.map((r, i) => ({
        index: i,
        isHeader: headerRowSet.has(i),
        score: Math.round(r.score * 1000) / 1000,
        box: {
          xmin: Math.round(r.box.xmin),
          ymin: Math.round(r.box.ymin),
          xmax: Math.round(r.box.xmax),
          ymax: Math.round(r.box.ymax),
        },
      })),
      cols: finalCols.map((c, i) => ({
        index: i,
        score: Math.round(c.score * 1000) / 1000,
        box: {
          xmin: Math.round(c.box.xmin),
          ymin: Math.round(c.box.ymin),
          xmax: Math.round(c.box.xmax),
          ymax: Math.round(c.box.ymax),
        },
      })),
      headerRows: [...headerRowSet].sort((a, b) => a - b),
      cells: finalCells,
      grid: finalGrid,
      filledCells,
    };
  }

  const meanConfidence = lines.length
    ? Math.round((lines.reduce((s, l) => s + l.recScore, 0) / lines.length) * 1000) / 1000
    : null;

  return {
    imgWidth,
    imgHeight,
    proseBefore,
    proseAfter,
    prose,
    table,
    ocrLines: lines,
    tableParts: parts,
    stats: {
      totalOcrLines: lines.length,
      proseCount: prose.length,
      tableOcrCount: tableLines.length,
      rows: table ? table.rows.length : 0,
      cols: table ? table.cols.length : 0,
      cellCount: table ? table.cells.length : 0,
      filledCells: table ? table.filledCells : 0,
      meanConfidence,
      gridSource: table ? table.source : "none",
    },
  };
}

// ── Clean Document Exporters (GFM Markdown, RFC 4180 CSV, Structured JSON) ───────────────────────

function escapeMdCell(text) {
  return String(text ?? "")
    .replace(/\r?\n/g, " ")
    .replace(/\|/g, "\\|")
    .trim();
}

export function formatMarkdown(doc) {
  if (!doc) return "";
  const sections = [];

  if (doc.proseBefore?.length) {
    const lines = [];
    let sawHeading = false;
    for (const block of doc.proseBefore) {
      if (!block.text) continue;
      if (block.role === "heading" && !sawHeading) {
        lines.push(`# ${block.text}`);
        sawHeading = true;
      } else if (block.role === "eyebrow") {
        lines.push(`_${block.text}_`);
      } else {
        lines.push(block.text);
      }
    }
    if (lines.length) sections.push(lines.join("\n\n"));
  }

  if (doc.table && doc.table.grid.length > 0 && doc.table.cols.length > 0) {
    const numCols = doc.table.cols.length;
    const rawRows = doc.table.grid.map((row) => row.map((cell) => escapeMdCell(cell.text)));
    const headerIdx = doc.table.headerRows?.[0] ?? 0;
    const headerRow = rawRows[headerIdx] || Array.from({ length: numCols }, (_, i) => `Col ${i + 1}`);
    const bodyRows = rawRows.filter((_, r) => r !== headerIdx);

    // Pad column widths for crisp, readable aligned GitHub Flavored Markdown
    const widths = Array.from({ length: numCols }, (_, c) => {
      let w = Math.max(3, (headerRow[c] || "").length);
      for (const row of bodyRows) w = Math.max(w, (row[c] || "").length);
      return w;
    });

    const formatRow = (vals) =>
      `| ${vals.map((v, c) => (v || "").padEnd(widths[c], " ")).join(" | ")} |`;
    const sepRow = `| ${widths.map((w) => "-".repeat(w)).join(" | ")} |`;

    sections.push([formatRow(headerRow), sepRow, ...bodyRows.map(formatRow)].join("\n"));
  }

  if (doc.proseAfter?.length) {
    const tail = doc.proseAfter.map((b) => b.text).filter(Boolean);
    if (tail.length) sections.push(tail.join("\n\n"));
  }

  return sections.join("\n\n").trim();
}

export function escapeCsvField(value) {
  let s = String(value ?? "");
  // Neutralize spreadsheet formula injection while preserving signed numbers (-12.50, +4.2%)
  if (/^[=@\t\r]|^[+-](?!\s*\d)/.test(s)) {
    s = `'${s}`;
  }
  if (/[",\r\n]/.test(s)) {
    return `"${s.replace(/"/g, '""')}"`;
  }
  return s;
}

export function formatCsv(doc) {
  if (!doc) return "";
  if (doc.table && doc.table.grid.length > 0) {
    return doc.table.grid
      .map((row) => row.map((cell) => escapeCsvField(cell.text)).join(","))
      .join("\r\n");
  }
  if (doc.prose?.length) {
    const header = "Line,Role,Text";
    const rows = doc.prose.map((p, i) =>
      [i + 1, escapeCsvField(p.role), escapeCsvField(p.text)].join(","),
    );
    return [header, ...rows].join("\r\n");
  }
  return "";
}

export function formatStructuredJson(doc) {
  if (!doc) return "{}";
  const payload = {
    schema: "webai.doc-scanner.v1",
    models: {
      ocr: OCR_MODEL_ID,
      ocrRecognizer: OCR_REC_MODEL_ID,
      tableStructure: TABLE_MODEL_ID,
    },
    image: {
      width: doc.imgWidth,
      height: doc.imgHeight,
    },
    stats: doc.stats,
    prose: doc.prose.map((p) => ({
      id: p.id,
      position: p.position,
      role: p.role,
      text: p.text,
      confidence: p.confidence,
      box: p.box,
    })),
    table: doc.table
      ? {
          source: doc.table.source,
          box: doc.table.box,
          headerRows: doc.table.headerRows,
          rows: doc.table.grid.map((r) => r.map((c) => c.text)),
          cells: doc.table.cells.map((c) => ({
            id: c.id,
            row: c.row,
            col: c.col,
            isHeader: c.isHeader,
            text: c.text,
            confidence: c.confidence,
            box: c.box,
          })),
        }
      : null,
  };
  return JSON.stringify(payload, null, 2);
}

// ── Bidirectional Canvas <-> Inspector Hit Testing ──────────────────────────────────────────────

function pointInBox(x, y, box, pad = 0) {
  if (!box) return false;
  return x >= box.xmin - pad && x <= box.xmax + pad && y >= box.ymin - pad && y <= box.ymax + pad;
}

export function hitTestElement(x, y, doc) {
  if (!doc || !Number.isFinite(x) || !Number.isFinite(y)) return null;

  if (doc.table?.cells?.length) {
    for (const cell of doc.table.cells) {
      if (pointInBox(x, y, cell.box, 0)) {
        return {
          kind: "cell",
          id: cell.id,
          row: cell.row,
          col: cell.col,
          isHeader: cell.isHeader,
          text: cell.text,
          confidence: cell.confidence,
          box: cell.box,
        };
      }
    }
  }

  if (doc.prose?.length) {
    for (const block of doc.prose) {
      if (pointInBox(x, y, block.box, 4)) {
        return {
          kind: "prose",
          id: block.id,
          role: block.role,
          text: block.text,
          confidence: block.confidence,
          box: block.box,
        };
      }
    }
  }

  if (doc.ocrLines?.length) {
    for (const line of doc.ocrLines) {
      if (pointInBox(x, y, line.box, 4)) {
        return {
          kind: "ocr",
          id: line.id,
          text: line.text,
          confidence: line.recScore,
          box: line.box,
        };
      }
    }
  }

  return null;
}
