// Pure, browser-free & DOM-free core utilities for PP-DocLayoutV3
// (PaddlePaddle/PP-DocLayoutV3 -> alex-dinh/PP-DocLayoutV3-ONNX, Apache-2.0, 130.50 MB fp32).
//
// Exact tensor contract (verified against alex-dinh/PP-DocLayoutV3-ONNX/config.json & live ORT 1.21.0):
//   - Preprocess: Resize(800, 800) RGB scaled 0..1 (mean=[0,0,0], std=[1,1,1], norm_type="none") in NCHW float32
//   - Inputs:
//       im_shape     : float32 [1, 2]           = [800, 800]
//       image        : float32 [1, 3, 800, 800] = RGB 0..1 NCHW
//       scale_factor : float32 [1, 2]           = [800 / origH, 800 / origW]
//   - Outputs:
//       fetch_name_0 : float32 [300, 7]         = [class_id, score, xmin, ymin, xmax, ymax, reading_order]
//       fetch_name_1 : int32   [1]              = [num_boxes]
//       fetch_name_2 : int32   [300, 200, 200]  = binary {0, 1} full-page instance masks

export const SLUG = "pp-doclayoutv3";
export const UPSTREAM_MODEL = "PaddlePaddle/PP-DocLayoutV3";
export const ONNX_REPO = "alex-dinh/PP-DocLayoutV3-ONNX";
export const MODEL_FILE = "PP-DocLayoutV3_ir8.onnx";
export const MODEL_BYTES = 130502049;
export const MODEL_SIZE_MB = 130.5;
export const OCR_DET_MODEL_ID = "PaddlePaddle/PP-OCRv5_mobile_det_onnx";
export const OCR_REC_MODEL_ID = "PaddlePaddle/PP-OCRv5_mobile_rec_onnx";
export const OCR_SIZE_MB = 21.5;
export const COMBINED_SIZE_MB = 152.0;
export const TASK = "object-detection";
export const FAMILY = "pp-doclayout";
export const ARCHITECTURE = "PP-DocLayoutV3 (DETR Layout + Reading Order + 200×200 Instance Masks)";
export const LICENSE_NAME = "Apache-2.0";

export const INPUT_SIZE = 800;
export const MASK_SIZE = 200;
export const DEFAULT_SCORE_THRESHOLD = 0.5;
export const DEFAULT_MAX_DETECTIONS = 100;
export const RAW_KEEP_FLOOR = 0.15;
export const SWEEP_THRESHOLDS = Object.freeze([0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]);

// Exact 25-entry label_list from alex-dinh/PP-DocLayoutV3-ONNX/config.json (indices 0..24).
export const LABEL_LIST = Object.freeze([
  "abstract",
  "algorithm",
  "aside_text",
  "chart",
  "content",
  "display_formula",
  "doc_title",
  "figure_title",
  "footer",
  "footer_image",
  "footnote",
  "formula_number",
  "header",
  "header_image",
  "image",
  "inline_formula",
  "number",
  "paragraph_title",
  "reference",
  "reference_content",
  "seal",
  "table",
  "text",
  "vertical_text",
  "vision_footnote",
]);

export const CLASS_GROUPS = Object.freeze({
  headings: Object.freeze({
    id: "headings",
    label: "Headings & Titles",
    classes: Object.freeze(["doc_title", "paragraph_title", "figure_title"]),
  }),
  body: Object.freeze({
    id: "body",
    label: "Body & Notes",
    classes: Object.freeze([
      "text",
      "abstract",
      "content",
      "aside_text",
      "footnote",
      "vision_footnote",
      "reference",
      "reference_content",
      "vertical_text",
    ]),
  }),
  tables_charts: Object.freeze({
    id: "tables_charts",
    label: "Tables, Charts & Code",
    classes: Object.freeze(["table", "chart", "algorithm"]),
  }),
  figures: Object.freeze({
    id: "figures",
    label: "Figures & Seals",
    classes: Object.freeze(["image", "header_image", "footer_image", "seal"]),
  }),
  formulas: Object.freeze({
    id: "formulas",
    label: "Formulas",
    classes: Object.freeze(["display_formula", "inline_formula", "formula_number"]),
  }),
  chrome: Object.freeze({
    id: "chrome",
    label: "Headers, Footers & Numbers",
    classes: Object.freeze(["header", "footer", "number"]),
  }),
});

export const OCR_ELIGIBLE_CLASSES = new Set([
  "doc_title",
  "paragraph_title",
  "figure_title",
  "text",
  "abstract",
  "content",
  "aside_text",
  "footnote",
  "vision_footnote",
  "reference",
  "reference_content",
  "vertical_text",
  "table",
  "algorithm",
  "header",
  "footer",
  "number",
  "display_formula",
  "inline_formula",
  "formula_number",
]);

// Verified rights-cleared local presets from media/manifest.json (zero unledgered assets).
export const PRESET_IMAGES = Object.freeze([
  {
    id: "wikipedia-article",
    label: "Wikipedia Article",
    repoPath: "media/assets/screenshot-wikipedia-article.jpg",
    width: 1280,
    height: 900,
    alt: "Multi-column English Wikipedia article on Depth map with headings, body paragraphs, figures, captions, and sidebar",
    note: "Multi-column encyclopedia page (text, figures, captions, sidebar)",
  },
  {
    id: "technical-post",
    label: "Technical Article",
    repoPath: "media/assets/screenshot-paul-post.jpg",
    width: 1280,
    height: 900,
    alt: "Technical blog article on creating browser-friendly AI models with title, header, paragraphs, and structured sections",
    note: "Single-column engineering article with title, header, and dense prose",
  },
  {
    id: "blog-homepage",
    label: "Blog Directory",
    repoPath: "media/assets/screenshot-paul-home.jpg",
    width: 1280,
    height: 900,
    alt: "Personal blog homepage showing site header, navigation links, headings, and multi-item article index",
    note: "Structured web directory page with headers and stacked summaries",
  },
  {
    id: "bar-chart",
    label: "Statistics Chart",
    repoPath: "media/assets/statistics-chart.jpg",
    width: 967,
    height: 670,
    alt: "Vertical bar chart of survey responses with figure title, axes, bars, and category labels",
    note: "Standalone statistical chart with title and legend text",
  },
]);

/** Guard against zero, negative, or non-finite image dimensions before canvas/tensor ops. */
export function validateImageDimensions(width, height) {
  const w = Number(width);
  const h = Number(height);
  if (!Number.isFinite(w) || !Number.isFinite(h) || w <= 0 || h <= 0) {
    return { ok: false, reason: `Invalid image dimensions (${width}×${height}).` };
  }
  return { ok: true, width: Math.round(w), height: Math.round(h) };
}

/** Return the semantic group ID for a PP-DocLayoutV3 class label. */
export function getClassGroup(label) {
  for (const group of Object.values(CLASS_GROUPS)) {
    if (group.classes.includes(label)) return group.id;
  }
  return "body";
}

/** Format a snake_case class name for readable UI badges (e.g. "paragraph_title" -> "Paragraph title"). */
export function formatClassLabel(label) {
  const raw = String(label || "unknown").replace(/_/g, " ").trim();
  return raw ? raw[0].toUpperCase() + raw.slice(1) : "Unknown";
}

/** Compute the exact [scaleH, scaleW] scale_factor tensor expected by PP-DocLayoutV3. */
export function computeScaleFactor(origW, origH, targetSize = INPUT_SIZE) {
  const v = validateImageDimensions(origW, origH);
  if (!v.ok) throw new Error(v.reason);
  return [targetSize / v.height, targetSize / v.width];
}

/**
 * Convert an RGBA pixel buffer (width × height) to NCHW float32 RGB scaled 0..1
 * (mean=[0,0,0], std=[1,1,1] per alex-dinh/PP-DocLayoutV3-ONNX/config.json).
 * Optionally flattens transparent alpha against white (255,255,255) like document paper.
 */
export function rgbaToRgbZeroOneCHW(rgba, width, height, { flattenAlphaWhite = true } = {}) {
  const v = validateImageDimensions(width, height);
  if (!v.ok) throw new Error(v.reason);
  const N = v.width * v.height;
  if (!rgba || rgba.length < N * 4) {
    throw new Error(`RGBA buffer too short (got ${rgba?.length ?? 0}, need ${N * 4}).`);
  }
  const tensor = new Float32Array(3 * N);
  let rMin = Infinity, rMax = -Infinity, rSum = 0;
  let gMin = Infinity, gMax = -Infinity, gSum = 0;
  let bMin = Infinity, bMax = -Infinity, bSum = 0;

  for (let i = 0; i < N; i++) {
    const p = i * 4;
    let r = rgba[p];
    let g = rgba[p + 1];
    let b = rgba[p + 2];
    if (flattenAlphaWhite) {
      const a = rgba[p + 3];
      if (a < 255) {
        const af = a / 255;
        const inv = 255 * (1 - af);
        r = r * af + inv;
        g = g * af + inv;
        b = b * af + inv;
      }
    }
    const rn = r / 255;
    const gn = g / 255;
    const bn = b / 255;
    tensor[i] = rn;
    tensor[N + i] = gn;
    tensor[2 * N + i] = bn;

    if (rn < rMin) rMin = rn;
    if (rn > rMax) rMax = rn;
    rSum += rn;
    if (gn < gMin) gMin = gn;
    if (gn > gMax) gMax = gn;
    gSum += gn;
    if (bn < bMin) bMin = bn;
    if (bn > bMax) bMax = bn;
    bSum += bn;
  }

  const round4 = (x) => Math.round(x * 10000) / 10000;
  return {
    tensor,
    channelStats: {
      r: { min: round4(rMin), mean: round4(rSum / N), max: round4(rMax) },
      g: { min: round4(gMin), mean: round4(gSum / N), max: round4(gMax) },
      b: { min: round4(bMin), mean: round4(bSum / N), max: round4(bMax) },
    },
  };
}

/** Simplify a 2D polyline using Ramer-Douglas-Peucker with tolerance epsilon (in image px). */
export function simplifyPolygon(points, epsilon = 2.5) {
  if (!Array.isArray(points) || points.length <= 4) return points || [];
  const sqEps = epsilon * epsilon;

  function sqDistPointToSeg(p, a, b) {
    let x = a.x;
    let y = a.y;
    let dx = b.x - x;
    let dy = b.y - y;
    if (dx !== 0 || dy !== 0) {
      const t = ((p.x - x) * dx + (p.y - y) * dy) / (dx * dx + dy * dy);
      if (t > 1) {
        x = b.x;
        y = b.y;
      } else if (t > 0) {
        x += dx * t;
        y += dy * t;
      }
    }
    dx = p.x - x;
    dy = p.y - y;
    return dx * dx + dy * dy;
  }

  function rdp(pts, first, last, out) {
    let maxDist = 0;
    let idx = first;
    for (let i = first + 1; i < last; i++) {
      const d = sqDistPointToSeg(pts[i], pts[first], pts[last]);
      if (d > maxDist) {
        maxDist = d;
        idx = i;
      }
    }
    if (maxDist > sqEps && idx > first && idx < last) {
      rdp(pts, first, idx, out);
      out.push(pts[idx]);
      rdp(pts, idx, last, out);
    }
  }

  const simplified = [points[0]];
  rdp(points, 0, points.length - 1, simplified);
  simplified.push(points[points.length - 1]);
  return simplified.length >= 3 ? simplified : points;
}

/**
 * Extract a cropped binary mask slice and simplified image-space polygon from a single
 * 200×200 instance mask plane of fetch_name_2.
 */
export function extractInstanceMaskGeometry(maskData, maskOffset, maskW, maskH, origW, origH, box) {
  const sx = origW / maskW;
  const sy = origH / maskH;

  let minX = maskW;
  let minY = maskH;
  let maxX = -1;
  let maxY = -1;
  let activeCells = 0;
  let sumX = 0;
  let sumY = 0;

  // Scan within a slight margin around the projected box first, falling back to full plane if empty.
  const px0 = Math.max(0, Math.floor((box.x0 / origW) * maskW) - 2);
  const py0 = Math.max(0, Math.floor((box.y0 / origH) * maskH) - 2);
  const px1 = Math.min(maskW - 1, Math.ceil((box.x1 / origW) * maskW) + 2);
  const py1 = Math.min(maskH - 1, Math.ceil((box.y1 / origH) * maskH) + 2);

  const scanRegion = (xStart, yStart, xEnd, yEnd) => {
    for (let y = yStart; y <= yEnd; y++) {
      const rowOff = maskOffset + y * maskW;
      for (let x = xStart; x <= xEnd; x++) {
        if (maskData[rowOff + x] > 0) {
          activeCells++;
          sumX += x + 0.5;
          sumY += y + 0.5;
          if (x < minX) minX = x;
          if (x > maxX) maxX = x;
          if (y < minY) minY = y;
          if (y > maxY) maxY = y;
        }
      }
    }
  };

  scanRegion(px0, py0, px1, py1);
  if (activeCells === 0) {
    scanRegion(0, 0, maskW - 1, maskH - 1);
  }

  if (activeCells === 0 || maxX < minX || maxY < minY) {
    const fallbackPoly = [
      { x: Math.round(box.x0 * 10) / 10, y: Math.round(box.y0 * 10) / 10 },
      { x: Math.round(box.x1 * 10) / 10, y: Math.round(box.y0 * 10) / 10 },
      { x: Math.round(box.x1 * 10) / 10, y: Math.round(box.y1 * 10) / 10 },
      { x: Math.round(box.x0 * 10) / 10, y: Math.round(box.y1 * 10) / 10 },
    ];
    return {
      maskCrop: { mx0: 0, my0: 0, mw: 0, mh: 0, bits: new Uint8Array(0) },
      polygon: fallbackPoly,
      maskAreaCells: 0,
      maskFillRatio: 0,
      centroid: {
        x: Math.round(((box.x0 + box.x1) / 2) * 10) / 10,
        y: Math.round(((box.y0 + box.y1) / 2) * 10) / 10,
      },
    };
  }

  const mw = maxX - minX + 1;
  const mh = maxY - minY + 1;
  const bits = new Uint8Array(mw * mh);
  const leftEdge = [];
  const rightEdge = [];

  for (let ly = 0; ly < mh; ly++) {
    const y = minY + ly;
    const rowOff = maskOffset + y * maskW;
    let rowLeft = -1;
    let rowRight = -1;
    for (let lx = 0; lx < mw; lx++) {
      const v = maskData[rowOff + minX + lx] > 0 ? 1 : 0;
      bits[ly * mw + lx] = v;
      if (v) {
        if (rowLeft < 0) rowLeft = minX + lx;
        rowRight = minX + lx;
      }
    }
    if (rowLeft >= 0) {
      const py = Math.min(origH, Math.max(0, (y + 0.5) * sy));
      leftEdge.push({ x: Math.min(origW, Math.max(0, rowLeft * sx)), y: py });
      rightEdge.push({ x: Math.min(origW, Math.max(0, (rowRight + 1) * sx)), y: py });
    }
  }

  // Build closed scanline outer contour (top-left -> right edge down -> bottom -> left edge up)
  const rawContour = [];
  if (leftEdge.length > 0) {
    rawContour.push({ x: leftEdge[0].x, y: Math.max(0, minY * sy) });
    for (let i = 0; i < rightEdge.length; i++) rawContour.push(rightEdge[i]);
    const lastR = rightEdge[rightEdge.length - 1];
    const lastL = leftEdge[leftEdge.length - 1];
    const bottomY = Math.min(origH, (maxY + 1) * sy);
    rawContour.push({ x: lastR.x, y: bottomY });
    rawContour.push({ x: lastL.x, y: bottomY });
    for (let i = leftEdge.length - 1; i >= 0; i--) rawContour.push(leftEdge[i]);
  }

  const simp = simplifyPolygon(rawContour, Math.max(2, Math.min(origW, origH) * 0.003));
  const polygon = simp.map((pt) => ({
    x: Math.round(pt.x * 10) / 10,
    y: Math.round(pt.y * 10) / 10,
  }));

  const boxCells = Math.max(1, mw * mh);
  return {
    maskCrop: { mx0: minX, my0: minY, mw, mh, bits },
    polygon,
    maskAreaCells: activeCells,
    maskFillRatio: Math.round((activeCells / boxCells) * 1000) / 1000,
    centroid: {
      x: Math.round(((sumX / activeCells) * sx) * 10) / 10,
      y: Math.round(((sumY / activeCells) * sy) * 10) / 10,
    },
  };
}

/**
 * Decode PP-DocLayoutV3 ONNX outputs (fetch_name_0 [N,7], fetch_name_1 [1], fetch_name_2 [N,200,200])
 * into reading-order-sorted layout regions, threshold sweep histogram, group coverage, and nanCount.
 */
export function decodeDocLayoutOutputs(
  boxesTensor,
  countTensor,
  maskTensor,
  {
    origW,
    origH,
    scoreThreshold = DEFAULT_SCORE_THRESHOLD,
    maxDetections = DEFAULT_MAX_DETECTIONS,
  } = {},
) {
  const dimCheck = validateImageDimensions(origW, origH);
  if (!dimCheck.ok) throw new Error(dimCheck.reason);

  const boxData = boxesTensor?.data;
  const boxDims = boxesTensor?.dims || [0, 7];
  const rows = Number(boxDims[0]) || 0;
  const cols = Number(boxDims[1]) || 7;
  const countArr = countTensor?.data;
  const reportedCount = countArr && countArr.length > 0 ? Number(countArr[0]) : rows;
  const numBoxes = Math.max(0, Math.min(rows, Number.isFinite(reportedCount) ? reportedCount : rows));

  const maskData = maskTensor?.data || null;
  const maskDims = maskTensor?.dims || [0, MASK_SIZE, MASK_SIZE];
  const maskH = Number(maskDims[1]) || MASK_SIZE;
  const maskW = Number(maskDims[2]) || MASK_SIZE;
  const maskPlane = maskW * maskH;

  let nanCount = 0;
  if (boxData) {
    for (let i = 0; i < boxData.length; i++) {
      if (!Number.isFinite(boxData[i])) nanCount++;
    }
  }
  if (countArr) {
    for (let i = 0; i < countArr.length; i++) {
      if (!Number.isFinite(Number(countArr[i]))) nanCount++;
    }
  }

  const thresholdHistogram = {};
  for (const t of SWEEP_THRESHOLDS) thresholdHistogram[t.toFixed(1)] = 0;

  const pageArea = Math.max(1, origW * origH);
  const rawDetections = [];
  const kept = [];

  for (let r = 0; r < numBoxes; r++) {
    const off = r * cols;
    const rawCls = Math.round(Number(boxData[off + 0]));
    const score = Number(boxData[off + 1]);
    if (!Number.isFinite(score) || rawCls < 0 || rawCls >= LABEL_LIST.length) continue;

    for (const t of SWEEP_THRESHOLDS) {
      if (score >= t) thresholdHistogram[t.toFixed(1)] += 1;
    }

    const x0 = Math.max(0, Math.min(origW, Number(boxData[off + 2])));
    const y0 = Math.max(0, Math.min(origH, Number(boxData[off + 3])));
    const x1 = Math.max(0, Math.min(origW, Number(boxData[off + 4])));
    const y1 = Math.max(0, Math.min(origH, Number(boxData[off + 5])));
    const readOrder = cols >= 7 ? Number(boxData[off + 6]) : r;
    const w = Math.max(0, x1 - x0);
    const h = Math.max(0, y1 - y0);
    if (w < 1 || h < 1) continue;

    const label = LABEL_LIST[rawCls];
    const group = getClassGroup(label);

    if (score >= RAW_KEEP_FLOOR) {
      rawDetections.push({
        rawRow: r,
        classId: rawCls,
        label,
        group,
        score: Math.round(score * 10000) / 10000,
        box: {
          x0: Math.round(x0 * 10) / 10,
          y0: Math.round(y0 * 10) / 10,
          x1: Math.round(x1 * 10) / 10,
          y1: Math.round(y1 * 10) / 10,
          w: Math.round(w * 10) / 10,
          h: Math.round(h * 10) / 10,
        },
        readOrder: Math.round(readOrder * 100) / 100,
      });
    }

    if (score >= scoreThreshold) {
      const area = w * h;
      kept.push({
        rawRow: r,
        classId: rawCls,
        label,
        displayLabel: formatClassLabel(label),
        group,
        ocrEligible: OCR_ELIGIBLE_CLASSES.has(label),
        score: Math.round(score * 10000) / 10000,
        box: {
          x0: Math.round(x0 * 10) / 10,
          y0: Math.round(y0 * 10) / 10,
          x1: Math.round(x1 * 10) / 10,
          y1: Math.round(y1 * 10) / 10,
          w: Math.round(w * 10) / 10,
          h: Math.round(h * 10) / 10,
        },
        areaPx: Math.round(area),
        areaPct: Math.round((area / pageArea) * 10000) / 100,
        readOrder: Math.round(readOrder * 100) / 100,
      });
    }
  }

  // Keep top-scoring regions up to maxDetections, then sort strictly by learned reading order!
  kept.sort((a, b) => b.score - a.score);
  const limited = kept.slice(0, maxDetections);
  limited.sort((a, b) => a.readOrder - b.readOrder || a.box.y0 - b.box.y0 || a.box.x0 - b.box.x0);

  // Extract 200×200 instance mask geometry ONLY for the kept regions (fast & compact transfer!)
  const classCounts = {};
  const groupAreaPx = {};
  for (const g of Object.keys(CLASS_GROUPS)) groupAreaPx[g] = 0;

  const regions = limited.map((reg, idx) => {
    const orderRank = idx + 1;
    classCounts[reg.label] = (classCounts[reg.label] || 0) + 1;
    groupAreaPx[reg.group] = (groupAreaPx[reg.group] || 0) + reg.areaPx;

    let maskInfo = {
      maskCrop: { mx0: 0, my0: 0, mw: 0, mh: 0, bits: new Uint8Array(0) },
      polygon: [
        { x: reg.box.x0, y: reg.box.y0 },
        { x: reg.box.x1, y: reg.box.y0 },
        { x: reg.box.x1, y: reg.box.y1 },
        { x: reg.box.x0, y: reg.box.y1 },
      ],
      maskAreaCells: 0,
      maskFillRatio: 0,
      centroid: {
        x: Math.round(((reg.box.x0 + reg.box.x1) / 2) * 10) / 10,
        y: Math.round(((reg.box.y0 + reg.box.y1) / 2) * 10) / 10,
      },
    };
    if (maskData && maskData.length >= (reg.rawRow + 1) * maskPlane) {
      maskInfo = extractInstanceMaskGeometry(
        maskData,
        reg.rawRow * maskPlane,
        maskW,
        maskH,
        origW,
        origH,
        reg.box,
      );
    }
    return {
      ...reg,
      id: orderRank,
      orderRank,
      ...maskInfo,
    };
  });

  const groupCoveragePct = {};
  for (const [g, px] of Object.entries(groupAreaPx)) {
    groupCoveragePct[g] = Math.min(100, Math.round((px / pageArea) * 1000) / 10);
  }

  rawDetections.sort((a, b) => b.score - a.score);

  return {
    regions,
    rawDetections: rawDetections.slice(0, 120),
    totalSlots: numBoxes,
    keptCount: regions.length,
    nanCount,
    classCounts,
    groupCoveragePct,
    thresholdHistogram,
    outputShapes: {
      boxes: [...boxDims],
      count: countTensor?.dims ? [...countTensor.dims] : [1],
      masks: [...maskDims],
    },
  };
}

/**
 * Assemble structured Markdown from reading-order PP-DocLayoutV3 regions paired with
 * real PP-OCRv5 Mobile text lines.
 */
export function buildStructuredMarkdown(regionsWithOcr, { sourceLabel = "Document" } = {}) {
  const parts = [`<!-- Assembled locally by PP-DocLayoutV3 (reading order) + PP-OCRv5 Mobile (OCR) -->`];
  parts.push(`<!-- Source: ${String(sourceLabel).replace(/--+/g, "-")} -->\n`);

  for (const item of regionsWithOcr || []) {
    const reg = item.region;
    const text = String(item.text || "").trim();
    const label = reg?.label || "text";
    const rank = reg?.orderRank ?? "";

    if (!text) {
      if (label === "image" || label === "chart" || label === "header_image" || label === "footer_image" || label === "seal") {
        parts.push(`*[Region #${rank} · ${formatClassLabel(label)} · ${Math.round(reg.box.w)}×${Math.round(reg.box.h)} px]*\n`);
      }
      continue;
    }

    if (label === "doc_title") {
      parts.push(`# ${text.replace(/\s+/g, " ")}\n`);
    } else if (label === "paragraph_title") {
      parts.push(`## ${text.replace(/\s+/g, " ")}\n`);
    } else if (label === "figure_title") {
      parts.push(`*${text.replace(/\s+/g, " ")}*\n`);
    } else if (label === "algorithm") {
      parts.push("```text\n" + text + "\n```\n");
    } else if (label === "abstract" || label === "footnote" || label === "vision_footnote" || label === "aside_text") {
      const quoted = text.split(/\r?\n/).map((l) => `> ${l}`).join("\n");
      parts.push(`${quoted}\n`);
    } else if (label === "header" || label === "footer" || label === "number") {
      parts.push(`<!-- ${label} (#${rank}): ${text.replace(/\s+/g, " ")} -->\n`);
    } else if (label === "table") {
      const rows = text.split(/\r?\n/).filter(Boolean);
      parts.push(`### Table (Region #${rank})\n`);
      for (const r of rows) parts.push(`- ${r}`);
      parts.push("");
    } else {
      parts.push(`${text}\n`);
    }
  }

  return parts.join("\n").replace(/\n{3,}/g, "\n\n").trim() + "\n";
}

/** Formula-safe RFC 4180 CSV cell escaping (blocks Excel/Sheets formula injection). */
export function escapeCsvCell(value) {
  let s = String(value ?? "");
  if (/^[\t\r\n ]*[=+\-@]|^[\t\r\n]/.test(s)) {
    s = "'" + s;
  }
  if (/[",\r\n]/.test(s)) {
    s = `"${s.replace(/"/g, '""')}"`;
  }
  return s;
}

/** Format an array of row objects as RFC 4180 formula-safe CSV with CRLF endings. */
export function formatExportCsv(rows, columns) {
  const header = columns.map(escapeCsvCell).join(",");
  const body = (rows || []).map((row) => columns.map((c) => escapeCsvCell(row[c])).join(","));
  return [header, ...body].join("\r\n") + "\r\n";
}

/** Format a provenance-annotated Apache-2.0 JSON export payload. */
export function formatExportJson(payload) {
  return JSON.stringify(
    {
      model: "pp-doclayoutv3",
      upstreamModel: UPSTREAM_MODEL,
      onnxRepo: ONNX_REPO,
      onnxFile: MODEL_FILE,
      license: LICENSE_NAME,
      exportedAt: new Date().toISOString(),
      ...payload,
    },
    null,
    2,
  );
}
