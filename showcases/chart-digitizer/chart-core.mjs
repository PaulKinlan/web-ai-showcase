// Pure, browser-free domain logic for Chart-to-CSV & Live SVG Re-Plotter
// (/showcases/chart-digitizer/, Wave 31 Signature Showcase #59).
//
// Contains:
//   - Verified Apache-2.0 model metadata & download budgets
//   - Stage 1 OCR region classifier & linear Y-axis tick calibrator
//   - Deterministic Bar / Grouped-Bar / Line / Donut pixel geometry prober
//   - Stage 2 Qwen3.5-0.8B VLM structured-JSON prompt builder, parser & residual verifier
//   - Dataset normalization, sorting, normalized-% transform & standalone crisp SVG builder
//   - OWASP formula-injection-safe RFC 4180 CSV & audit JSON exporters
//
// Strictly zero DOM access, zero raw hex literals (rgb(...) only), and zero fake ground truth.

export const PP_OCRV5_DET_REPO = "PaddlePaddle/PP-OCRv5_mobile_det_onnx";
export const PP_OCRV5_REC_REPO = "PaddlePaddle/PP-OCRv5_mobile_rec_onnx";
export const PP_OCRV5_SIZE_MB = 21.5;

export const QWEN35_REPO = "onnx-community/Qwen3.5-0.8B-ONNX";
export const QWEN35_SIZE_MB_Q4F16 = 666.1;
export const QWEN35_SIZE_MB_Q4 = 736.9;
export const COMBINED_PACK_SIZE_MB = 687.6;

export const MAX_UPLOAD_BYTES = 18 * 1024 * 1024;
export const MAX_UPLOAD_SIDE = 1280;
export const VLM_MAX_IMAGE_EDGE = 448;
export const VLM_VISION_STRIDE = 32;

export const REPLOT_MODES = Object.freeze([
  "vertical-bar",
  "horizontal-bar",
  "line-area",
  "normalized-pct",
]);

export const SORT_MODES = Object.freeze(["original", "asc", "desc"]);

export const OVERLAY_MODES = Object.freeze(["all", "ocr", "none"]);

export const SERIES_PALETTE = Object.freeze([
  "rgb(63 53 232)",
  "rgb(19 122 99)",
  "rgb(196 104 16)",
  "rgb(176 46 82)",
  "rgb(24 114 176)",
  "rgb(112 68 184)",
]);

// ── Color & Pixel Helpers ────────────────────────────────────────────────────

export function rgbTupleToCss(rgb) {
  const r = Math.max(0, Math.min(255, Math.round(rgb[0] || 0)));
  const g = Math.max(0, Math.min(255, Math.round(rgb[1] || 0)));
  const b = Math.max(0, Math.min(255, Math.round(rgb[2] || 0)));
  return `rgb(${r} ${g} ${b})`;
}

export function isChromaticPixel(r, g, b, a = 255) {
  if (a < 128) return false;
  const max = Math.max(r, g, b);
  const min = Math.min(r, g, b);
  if (max - min < 26) return false;
  if (min > 232) return false;
  return true;
}

export function isDarkNeutralPixel(r, g, b, a = 255) {
  if (a < 128) return false;
  const max = Math.max(r, g, b);
  const min = Math.min(r, g, b);
  return max < 135 && max - min < 28;
}

export function rgbDistance(a, b) {
  const dr = (a[0] || 0) - (b[0] || 0);
  const dg = (a[1] || 0) - (b[1] || 0);
  const db = (a[2] || 0) - (b[2] || 0);
  return Math.sqrt(dr * dr + dg * dg + db * db);
}

// ── Numeric & Text Parsing Helpers ───────────────────────────────────────────

export function parseNumericTick(rawText) {
  const raw = String(rawText ?? "").trim();
  if (!raw || raw.length > 24) return null;
  // Reject category tokens like Q1, Q2, 2024-Q1, v2.0
  if (/^[a-zA-Z]/.test(raw) && !/^(?:USD|EUR|GBP)/i.test(raw)) return null;

  const cleaned = raw
    .replace(/^(?:USD|EUR|GBP|[$€£¥])\s*/i, "")
    .replace(/,/g, "")
    .trim();

  const m = cleaned.match(/^(-?\d+(?:\.\d+)?)\s*(%|k|m|ms|s|g|gb\/s|tok\/s|g\/kwh)?$/i);
  if (!m) return null;

  const num = Number(m[1]);
  if (!Number.isFinite(num)) return null;

  let value = num;
  const suffix = (m[2] || "").trim();
  let unit = "";
  if (suffix.toLowerCase() === "k") {
    value = num * 1000;
  } else if (suffix.toLowerCase() === "m") {
    value = num * 1000000;
  } else if (suffix) {
    unit = suffix;
  } else if (/[$€£¥]/.test(raw)) {
    const sym = raw.match(/[$€£¥]/);
    if (sym) unit = sym[0];
  }
  return { value, unit };
}

export function extractUnitFromTitle(title) {
  const s = String(title ?? "");
  const paren = s.match(/\(([^()]{1,18})\)/);
  if (paren && paren[1]) {
    const candidate = paren[1].trim();
    if (/^(?:%|ms|s|tok\/s|g\/kwh|gco2\/kwh|usd|\$|€|£|mb|gb|gb\/s|mhz|ghz|fps|req\/s|ops\/s|kw|mw|twh)$/i.test(candidate)) {
      return candidate;
    }
    if (candidate.length <= 10 && /[a-z%$€£/]/i.test(candidate)) {
      return candidate;
    }
  }
  if (/%/.test(s)) return "%";
  return "";
}

export function parseSafeFiniteNumber(raw) {
  if (typeof raw === "number") {
    return Number.isFinite(raw) ? raw : null;
  }
  const s = String(raw ?? "")
    .trim()
    .replace(/[$€£¥,\s]/g, "")
    .replace(/%$/, "");
  if (!s) return null;
  const n = Number(s);
  return Number.isFinite(n) ? n : null;
}

export function roundForAxisScale(value, axisSpan) {
  if (!Number.isFinite(value)) return 0;
  const span = Math.abs(Number(axisSpan) || 100);
  if (span <= 2) return Number(value.toFixed(3));
  if (span <= 20) return Number(value.toFixed(1));
  const nearInt = Math.round(value);
  if (Math.abs(value - nearInt) <= 0.35) return nearInt;
  return Number(value.toFixed(1));
}

// ── Stage 1: OCR Region Classification & Axis Calibration ───────────────────

function probeLegendSwatchLeft(rgba, width, height, box) {
  const cy = (box.y0 + box.y1) / 2;
  const xStart = Math.max(0, Math.floor(box.x0 - 54));
  const xEnd = Math.max(0, Math.floor(box.x0 - 4));
  const yStart = Math.max(0, Math.floor(cy - 12));
  const yEnd = Math.min(height - 1, Math.ceil(cy + 12));
  if (xEnd <= xStart || yEnd <= yStart) return null;

  let sumR = 0;
  let sumG = 0;
  let sumB = 0;
  let count = 0;
  let minX = width;
  let maxX = 0;
  let minY = height;
  let maxY = 0;

  for (let y = yStart; y <= yEnd; y++) {
    const rowOff = y * width * 4;
    for (let x = xStart; x <= xEnd; x++) {
      const idx = rowOff + x * 4;
      const r = rgba[idx];
      const g = rgba[idx + 1];
      const b = rgba[idx + 2];
      const a = rgba[idx + 3];
      if (isChromaticPixel(r, g, b, a)) {
        sumR += r;
        sumG += g;
        sumB += b;
        count += 1;
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
    }
  }

  if (count < 28) return null;
  const swW = maxX - minX + 1;
  const swH = maxY - minY + 1;
  if (swW < 6 || swH < 6 || swW > 40 || swH > 32) return null;

  const rgb = [Math.round(sumR / count), Math.round(sumG / count), Math.round(sumB / count)];
  return {
    rgb,
    color: rgbTupleToCss(rgb),
    rect: { x0: minX, y0: minY, x1: maxX, y1: maxY },
  };
}

export function fitAxisCalibration(rawTicks) {
  const ticks = (Array.isArray(rawTicks) ? rawTicks : [])
    .filter((t) => t && Number.isFinite(t.value) && Number.isFinite(t.cy))
    .sort((a, b) => a.cy - b.cy);

  if (ticks.length < 2) return null;

  // Choose the largest strictly-collinear subset with negative slope (value decreases as canvas y increases).
  let bestInliers = [];
  if (ticks.length === 2) {
    if (ticks[0].value > ticks[1].value && ticks[1].cy - ticks[0].cy >= 12) {
      bestInliers = ticks;
    }
  } else {
    for (let i = 0; i < ticks.length; i++) {
      for (let j = i + 1; j < ticks.length; j++) {
        const dy = ticks[j].cy - ticks[i].cy;
        const dv = ticks[j].value - ticks[i].value;
        if (dy < 12 || dv >= 0) continue;
        const slope = dv / dy;
        const intercept = ticks[i].value - slope * ticks[i].cy;
        const valSpan = Math.max(1, Math.abs(ticks[0].value - ticks[ticks.length - 1].value));
        const tol = valSpan * 0.045;
        const inliers = ticks.filter((t) => Math.abs(slope * t.cy + intercept - t.value) <= tol);
        if (inliers.length > bestInliers.length) {
          bestInliers = inliers;
        }
      }
    }
  }

  if (bestInliers.length < 2) return null;

  const n = bestInliers.length;
  let sumY = 0;
  let sumV = 0;
  let sumYY = 0;
  let sumYV = 0;
  for (const t of bestInliers) {
    sumY += t.cy;
    sumV += t.value;
    sumYY += t.cy * t.cy;
    sumYV += t.cy * t.value;
  }
  const denom = n * sumYY - sumY * sumY;
  if (Math.abs(denom) < 1e-9) return null;

  const slope = (n * sumYV - sumY * sumV) / denom;
  const intercept = (sumV - slope * sumY) / n;
  if (!Number.isFinite(slope) || !Number.isFinite(intercept) || slope >= 0) return null;

  const meanV = sumV / n;
  let ssTot = 0;
  let ssRes = 0;
  let maxErr = 0;
  for (const t of bestInliers) {
    const pred = slope * t.cy + intercept;
    const err = Math.abs(pred - t.value);
    if (err > maxErr) maxErr = err;
    ssRes += (t.value - pred) ** 2;
    ssTot += (t.value - meanV) ** 2;
  }
  const rSquared = ssTot > 1e-9 ? Math.max(0, Math.min(1, 1 - ssRes / ssTot)) : 1;

  const sortedByVal = [...bestInliers].sort((a, b) => a.value - b.value);
  const minVal = sortedByVal[0].value;
  const maxVal = sortedByVal[sortedByVal.length - 1].value;
  const topY = (maxVal - intercept) / slope;
  const bottomY = (minVal - intercept) / slope;
  const unit = bestInliers.find((t) => t.unit)?.unit || "";

  return {
    slope,
    intercept,
    minVal,
    maxVal,
    span: Math.max(1e-6, maxVal - minVal),
    topY,
    bottomY,
    rSquared: Number(rSquared.toFixed(5)),
    maxTickResidual: Number(maxErr.toFixed(3)),
    tickCount: bestInliers.length,
    unit,
    inliers: bestInliers,
  };
}

function detectAxisLinesFromPixels(rgba, width, height) {
  if (!rgba) return { axisLeftX: null, baselineY: null };

  // Find strongest dark vertical Y-axis spine in the left quarter of the image
  const vTop = Math.floor(height * 0.12);
  const vBot = Math.ceil(height * 0.92);
  let bestX = null;
  let bestVScore = 0;
  for (let x = Math.floor(width * 0.04); x <= Math.ceil(width * 0.26); x++) {
    let dark = 0;
    for (let y = vTop; y <= vBot; y++) {
      const i = (y * width + x) * 4;
      if (isDarkNeutralPixel(rgba[i], rgba[i + 1], rgba[i + 2], rgba[i + 3])) dark += 1;
    }
    if (dark > bestVScore && dark > height * 0.25) {
      bestVScore = dark;
      bestX = x;
    }
  }

  // Find strongest dark horizontal X-axis baseline in the lower half of the image
  const hStart = bestX != null ? bestX : Math.floor(width * 0.08);
  const hEnd = width - 16;
  let bestY = null;
  let bestHScore = 0;
  for (let y = Math.floor(height * 0.55); y <= Math.ceil(height * 0.94); y++) {
    let dark = 0;
    const rowOff = y * width * 4;
    for (let x = hStart; x < hEnd; x++) {
      const i = rowOff + x * 4;
      if (isDarkNeutralPixel(rgba[i], rgba[i + 1], rgba[i + 2], rgba[i + 3])) dark += 1;
    }
    if (dark > bestHScore && dark > width * 0.32) {
      bestHScore = dark;
      bestY = y;
    }
  }

  return { axisLeftX: bestX, baselineY: bestY };
}

function selectAlignedTickColumn(candidates) {
  if (candidates.length <= 2) return candidates;
  // Cluster candidates sharing a tight right-edge (x1) or left-edge (x0) margin column
  let bestGroup = [];
  let bestMinX1 = Infinity;
  for (const anchor of candidates) {
    const group = candidates.filter(
      (c) =>
        Math.abs(c.box.x1 - anchor.box.x1) <= 30 ||
        Math.abs(c.box.x0 - anchor.box.x0) <= 30,
    );
    const minX1 = Math.min(...group.map((g) => g.box.x1));
    if (group.length > bestGroup.length || (group.length === bestGroup.length && minX1 < bestMinX1)) {
      bestGroup = group;
      bestMinX1 = minX1;
    }
  }
  return bestGroup;
}

export function classifyOcrRegions(ocrLines, width, height, rgba = null) {
  const normalized = (Array.isArray(ocrLines) ? ocrLines : [])
    .filter((l) => l && typeof l.text === "string" && l.text.trim() && l.box)
    .map((l, idx) => {
      const x0 = Math.max(0, Number(l.box.x0) || 0);
      const y0 = Math.max(0, Number(l.box.y0) || 0);
      const x1 = Math.min(width, Number(l.box.x1) || x0);
      const y1 = Math.min(height, Number(l.box.y1) || y0);
      return {
        idx,
        text: l.text.trim(),
        recScore: Number(l.recScore ?? 1),
        detScore: Number(l.detScore ?? 1),
        box: { x0, y0, x1, y1 },
        cx: (x0 + x1) / 2,
        cy: (y0 + y1) / 2,
        w: Math.max(1, x1 - x0),
        h: Math.max(1, y1 - y0),
        role: "text",
      };
    });

  const axisHints = detectAxisLinesFromPixels(rgba, width, height);
  const used = new Set();
  const legendItems = [];

  // 1. Detect legend entries backed by an adjacent left-hand chromatic swatch
  if (rgba) {
    for (const line of normalized) {
      if (line.cy < height * 0.08) continue;
      if (parseNumericTick(line.text)) continue;
      const swatch = probeLegendSwatchLeft(rgba, width, height, line.box);
      if (swatch) {
        line.role = "legend";
        used.add(line.idx);
        legendItems.push({
          name: line.text,
          rgb: swatch.rgb,
          color: swatch.color,
          swatchRect: swatch.rect,
          box: line.box,
          cx: line.cx,
          cy: line.cy,
        });
      }
    }
  }

  // 2. Detect chart title & subtitle in top band
  const titleLines = [];
  for (const line of normalized) {
    if (used.has(line.idx)) continue;
    if (line.cy <= height * 0.16 && !parseNumericTick(line.text)) {
      line.role = titleLines.length === 0 ? "title" : "subtitle";
      used.add(line.idx);
      titleLines.push(line);
    }
  }
  titleLines.sort((a, b) => a.cy - b.cy || a.cx - b.cx);

  // 3. Detect left-column numeric Y-axis ticks (strictly left of detected Y-axis spine + aligned column)
  const yTickMaxX1 = axisHints.axisLeftX != null ? axisHints.axisLeftX + 6 : width * 0.28;
  const rawYTickCandidates = [];
  for (const line of normalized) {
    if (used.has(line.idx)) continue;
    if (line.box.x1 <= yTickMaxX1 && line.cy >= height * 0.12 && line.cy <= height * 0.94) {
      const parsed = parseNumericTick(line.text);
      if (parsed) {
        rawYTickCandidates.push({
          ...line,
          value: parsed.value,
          unit: parsed.unit,
        });
      }
    }
  }

  const alignedYTickCandidates = selectAlignedTickColumn(rawYTickCandidates);
  const calibration = fitAxisCalibration(alignedYTickCandidates);
  if (calibration) {
    for (const t of calibration.inliers) {
      const orig = normalized.find((n) => n.idx === t.idx);
      if (orig) orig.role = "y-tick";
      used.add(t.idx);
    }
  }

  // 3b. Mark numeric boxes sitting inside the plot body above the baseline as data callouts (never y-ticks or x-labels)
  const effectiveBaselineY =
    axisHints.baselineY != null
      ? axisHints.baselineY
      : calibration
        ? calibration.bottomY
        : height * 0.78;
  const plotLeftBound =
    axisHints.axisLeftX != null
      ? axisHints.axisLeftX
      : calibration
        ? Math.max(...calibration.inliers.map((t) => t.box.x1))
        : width * 0.08;

  for (const line of normalized) {
    if (used.has(line.idx)) continue;
    if (
      line.box.x0 >= plotLeftBound - 4 &&
      line.cy < effectiveBaselineY - 2 &&
      line.cy > height * 0.14 &&
      parseNumericTick(line.text)
    ) {
      line.role = "callout";
      used.add(line.idx);
    }
  }

  // 4. Detect bottom X-axis category labels strictly below the plot baseline
  const xLabels = [];
  const bottomThreshold = effectiveBaselineY + 2;
  const leftCenterThreshold = plotLeftBound - 12;

  for (const line of normalized) {
    if (used.has(line.idx)) continue;
    if (line.cy >= bottomThreshold && line.cx >= leftCenterThreshold && line.cy <= height * 0.98) {
      line.role = "x-label";
      used.add(line.idx);
      xLabels.push(line);
    }
  }
  xLabels.sort((a, b) => a.cx - b.cx);

  // Split any rare merged horizontal X-axis label box containing multiple spaced categories
  const splitXLabels = [];
  for (const xl of xLabels) {
    const tokens = xl.text.split(/\s+/).filter(Boolean);
    if (tokens.length >= 2 && xl.w > width * 0.42) {
      const stepW = xl.w / tokens.length;
      for (let i = 0; i < tokens.length; i++) {
        const sx0 = xl.box.x0 + i * stepW;
        const sx1 = sx0 + stepW;
        splitXLabels.push({
          ...xl,
          text: tokens[i],
          box: { x0: sx0, y0: xl.box.y0, x1: sx1, y1: xl.box.y1 },
          cx: (sx0 + sx1) / 2,
          w: stepW,
        });
      }
    } else {
      splitXLabels.push(xl);
    }
  }

  const title = titleLines[0]?.text || "Extracted Chart";
  const unit = calibration?.unit || extractUnitFromTitle(title) || "";

  return {
    title,
    subtitle: titleLines[1]?.text || "",
    unit,
    legendItems,
    yTicks: calibration ? calibration.inliers : [],
    calibration,
    xLabels: splitXLabels,
    allBoxes: normalized,
  };
}

// ── Stage 1: Deterministic Bar / Grouped-Bar / Line / Donut Pixel Prober ────

function buildExcludeMask(width, height, ocrRegions) {
  const mask = new Uint8Array(width * height);
  const paintRect = (r, pad) => {
    const x0 = Math.max(0, Math.floor(r.x0 - pad));
    const y0 = Math.max(0, Math.floor(r.y0 - pad));
    const x1 = Math.min(width - 1, Math.ceil(r.x1 + pad));
    const y1 = Math.min(height - 1, Math.ceil(r.y1 + pad));
    for (let y = y0; y <= y1; y++) {
      mask.fill(1, y * width + x0, y * width + x1 + 1);
    }
  };
  for (const b of ocrRegions.allBoxes || []) {
    paintRect(b.box, 3);
  }
  for (const leg of ocrRegions.legendItems || []) {
    if (leg.swatchRect) paintRect(leg.swatchRect, 4);
  }
  return mask;
}

function isAntiAliasBlend(candRgb, baseRgb, targetRgb, maxPerpDist = 28) {
  const vx = targetRgb[0] - baseRgb[0];
  const vy = targetRgb[1] - baseRgb[1];
  const vz = targetRgb[2] - baseRgb[2];
  const lenSq = vx * vx + vy * vy + vz * vz;
  if (lenSq < 400) return false;
  const wx = candRgb[0] - baseRgb[0];
  const wy = candRgb[1] - baseRgb[1];
  const wz = candRgb[2] - baseRgb[2];
  const t = (wx * vx + wy * vy + wz * vz) / lenSq;
  if (t <= 0.05 || t >= 0.96) return false;
  const px = baseRgb[0] + t * vx;
  const py = baseRgb[1] + t * vy;
  const pz = baseRgb[2] + t * vz;
  return rgbDistance(candRgb, [px, py, pz]) <= maxPerpDist;
}

function clusterChromaticColors(pixels, maxClusters = 6, mergeDist = 56) {
  // Quantize RGB into 16-level buckets, sort by popularity, merge nearby buckets into distinct series colors.
  const buckets = new Map();
  for (const p of pixels) {
    const kr = p[0] >> 4;
    const kg = p[1] >> 4;
    const kb = p[2] >> 4;
    const key = (kr << 8) | (kg << 4) | kb;
    let entry = buckets.get(key);
    if (!entry) {
      entry = { r: 0, g: 0, b: 0, n: 0 };
      buckets.set(key, entry);
    }
    entry.r += p[0];
    entry.g += p[1];
    entry.b += p[2];
    entry.n += 1;
  }

  const sorted = [...buckets.values()]
    .map((e) => ({ rgb: [e.r / e.n, e.g / e.n, e.b / e.n], count: e.n }))
    .sort((a, b) => b.count - a.count);

  const clusters = [];
  for (const cand of sorted) {
    let merged = false;
    for (const c of clusters) {
      if (rgbDistance(cand.rgb, c.rgb) <= mergeDist) {
        const tot = c.count + cand.count;
        c.rgb = [
          (c.rgb[0] * c.count + cand.rgb[0] * cand.count) / tot,
          (c.rgb[1] * c.count + cand.rgb[1] * cand.count) / tot,
          (c.rgb[2] * c.count + cand.rgb[2] * cand.count) / tot,
        ];
        c.count = tot;
        merged = true;
        break;
      }
    }
    if (!merged && clusters.length < maxClusters) {
      clusters.push({ rgb: [...cand.rgb], count: cand.count });
    }
  }

  clusters.sort((a, b) => b.count - a.count);
  const topCount = clusters[0]?.count || 0;
  const minCount = Math.max(45, topCount * 0.08);
  const WHITE_BG = [255, 255, 255];
  const DARK_BG = [25, 24, 22];

  const kept = [];
  for (const c of clusters) {
    if (c.count < minCount) continue;
    const isAaEdgeOfStronger = kept.some(
      (stronger) =>
        isAntiAliasBlend(c.rgb, stronger.rgb, WHITE_BG) ||
        isAntiAliasBlend(c.rgb, stronger.rgb, DARK_BG),
    );
    if (isAaEdgeOfStronger) continue;
    kept.push(c);
  }

  return kept.map((c) => ({
    rgb: c.rgb.map((v) => Math.round(v)),
    color: rgbTupleToCss(c.rgb),
    count: c.count,
  }));
}

function findCartesianPlotRect(rgba, width, height, mask, ocrRegions) {
  const cal = ocrRegions.calibration;
  const maxTickX = Math.max(...ocrRegions.yTicks.map((t) => t.box.x1));
  let plotTop = Math.max(16, Math.round(cal.topY));
  let plotBottom = Math.min(height - 20, Math.round(cal.bottomY));
  let plotLeft = Math.min(width - 40, Math.round(maxTickX + 12));
  let plotRight = width - 24;

  // 1. Snap plotLeft to the vertical Y-axis spine right of the Y-ticks across the full chart body
  const spineScanTop = Math.max(16, Math.floor(height * 0.14));
  const spineScanBottom = Math.min(height - 16, Math.ceil(height * 0.92));
  let bestColX = plotLeft;
  let bestColScore = 0;
  let spineMinY = plotTop;
  let spineMaxY = plotBottom;
  for (let x = Math.max(4, Math.floor(maxTickX + 2)); x <= Math.min(width - 40, Math.ceil(maxTickX + 52)); x++) {
    let dark = 0;
    let firstY = -1;
    let lastY = -1;
    for (let y = spineScanTop; y <= spineScanBottom; y++) {
      const i = (y * width + x) * 4;
      if (isDarkNeutralPixel(rgba[i], rgba[i + 1], rgba[i + 2], rgba[i + 3])) {
        dark += 1;
        if (firstY < 0) firstY = y;
        lastY = y;
      }
    }
    if (dark > bestColScore && dark > height * 0.25) {
      bestColScore = dark;
      bestColX = x;
      spineMinY = firstY;
      spineMaxY = lastY;
    }
  }
  plotLeft = bestColX;
  if (bestColScore > height * 0.25) {
    plotTop = Math.max(16, Math.min(plotTop, spineMinY));
    plotBottom = Math.min(height - 16, Math.max(plotBottom, spineMaxY));
  }

  // 2. Snap plotBottom to the strongest horizontal dark X-axis baseline from cal.bottomY down to 92% height
  const baseScanTop = Math.max(plotTop + 20, Math.min(plotBottom - 14, Math.round(cal.bottomY) - 14));
  const baseScanBottom = Math.min(height - 10, Math.max(plotBottom + 14, Math.round(height * 0.92)));
  let bestRowY = plotBottom;
  let bestRowScore = 0;
  for (let y = baseScanTop; y <= baseScanBottom; y++) {
    let dark = 0;
    const rowOff = y * width * 4;
    for (let x = plotLeft; x < width - 20; x++) {
      const i = rowOff + x * 4;
      if (isDarkNeutralPixel(rgba[i], rgba[i + 1], rgba[i + 2], rgba[i + 3])) dark += 1;
    }
    if (dark > bestRowScore && dark > width * 0.35) {
      bestRowScore = dark;
      bestRowY = y;
    }
  }
  if (bestRowScore > width * 0.35) {
    plotBottom = bestRowY;
  }

  // 3. Tighten plotRight using rightmost chromatic or axis pixel inside [plotTop, plotBottom]
  let maxXSeen = plotLeft + 100;
  for (let y = plotTop; y <= plotBottom; y += 2) {
    const rowOff = y * width * 4;
    for (let x = width - 8; x > maxXSeen; x--) {
      if (mask[y * width + x]) continue;
      const i = rowOff + x * 4;
      if (
        isChromaticPixel(rgba[i], rgba[i + 1], rgba[i + 2], rgba[i + 3]) ||
        isDarkNeutralPixel(rgba[i], rgba[i + 1], rgba[i + 2], rgba[i + 3])
      ) {
        maxXSeen = x;
        break;
      }
    }
  }
  plotRight = Math.min(width - 12, Math.max(plotLeft + 120, maxXSeen + 14));

  return { left: plotLeft, top: plotTop, right: plotRight, bottom: plotBottom };
}

function probeDonutChart({ rgba, width, height, mask, ocrRegions }) {
  const chromaticCoords = [];
  const samplePixels = [];

  for (let y = Math.floor(height * 0.14); y < height - 10; y += 2) {
    const rowOff = y * width * 4;
    for (let x = 10; x < width - 10; x += 2) {
      if (mask[y * width + x]) continue;
      const i = rowOff + x * 4;
      const r = rgba[i];
      const g = rgba[i + 1];
      const b = rgba[i + 2];
      const a = rgba[i + 3];
      if (isChromaticPixel(r, g, b, a)) {
        chromaticCoords.push({ x, y });
        samplePixels.push([r, g, b]);
      }
    }
  }

  if (chromaticCoords.length < 180) return null;

  let minX = width;
  let maxX = 0;
  let minY = height;
  let maxY = 0;
  let sumX = 0;
  let sumY = 0;
  for (const pt of chromaticCoords) {
    if (pt.x < minX) minX = pt.x;
    if (pt.x > maxX) maxX = pt.x;
    if (pt.y < minY) minY = pt.y;
    if (pt.y > maxY) maxY = pt.y;
    sumX += pt.x;
    sumY += pt.y;
  }

  const bboxW = maxX - minX + 1;
  const bboxH = maxY - minY + 1;
  const aspect = bboxW / Math.max(1, bboxH);
  if (aspect < 0.6 || aspect > 1.65) return null;

  // Use geometric bbox center (unbiased even when slices vary in area)
  const cx = (minX + maxX) / 2;
  const cy = (minY + maxY) / 2;
  const rOuter = (bboxW + bboxH) / 4;

  // Estimate inner radius by sampling radial distances of chromatic pixels
  const radii = chromaticCoords.map((p) => Math.hypot(p.x - cx, p.y - cy)).sort((a, b) => a - b);
  const rInner = radii[Math.floor(radii.length * 0.03)] || rOuter * 0.45;
  const rBandMin = rInner + (rOuter - rInner) * 0.22;
  const rBandMax = rOuter - (rOuter - rInner) * 0.18;

  // Prototypes: prefer legend swatch colors (exact label mapping!), else cluster colors
  let prototypes = [];
  if (ocrRegions.legendItems.length >= 2) {
    prototypes = ocrRegions.legendItems.map((leg) => ({
      name: leg.name,
      rgb: leg.rgb,
      color: leg.color,
      degCount: 0,
      angles: [],
    }));
  } else {
    const clusters = clusterChromaticColors(samplePixels, 6, 54);
    prototypes = clusters.map((c, idx) => ({
      name: `Slice ${idx + 1}`,
      rgb: c.rgb,
      color: c.color,
      degCount: 0,
      angles: [],
    }));
  }

  if (prototypes.length === 0) return null;

  // Sweep 360 degrees clockwise from -90 deg (12 o'clock)
  const angleLabels = new Int16Array(360).fill(-1);
  for (let deg = 0; deg < 360; deg++) {
    const rad = ((deg - 90) * Math.PI) / 180;
    const votes = new Int32Array(prototypes.length);
    for (let s = 0; s < 5; s++) {
      const r = rBandMin + ((rBandMax - rBandMin) * s) / 4;
      const px = Math.round(cx + Math.cos(rad) * r);
      const py = Math.round(cy + Math.sin(rad) * r);
      if (px < 0 || px >= width || py < 0 || py >= height) continue;
      if (mask[py * width + px]) continue;
      const idx = (py * width + px) * 4;
      const cr = rgba[idx];
      const cg = rgba[idx + 1];
      const cb = rgba[idx + 2];
      const ca = rgba[idx + 3];
      if (!isChromaticPixel(cr, cg, cb, ca)) continue;

      let bestIdx = -1;
      let bestDist = 78;
      for (let p = 0; p < prototypes.length; p++) {
        const d = rgbDistance([cr, cg, cb], prototypes[p].rgb);
        if (d < bestDist) {
          bestDist = d;
          bestIdx = p;
        }
      }
      if (bestIdx >= 0) votes[bestIdx] += 1;
    }

    let winner = -1;
    let bestV = 0;
    for (let p = 0; p < prototypes.length; p++) {
      if (votes[p] > bestV) {
        bestV = votes[p];
        winner = p;
      }
    }
    if (winner >= 0) {
      angleLabels[deg] = winner;
      prototypes[winner].degCount += 1;
      prototypes[winner].angles.push(deg);
    }
  }

  const active = prototypes.filter((p) => p.degCount >= 4);
  const totalDeg = active.reduce((acc, p) => acc + p.degCount, 0);
  if (active.length < 2 || totalDeg < 200) return null;

  const rawPcts = active.map((p) => (p.degCount / totalDeg) * 100);
  const roundedPcts = rawPcts.map((v) => {
    const nearInt = Math.round(v);
    return Math.abs(v - nearInt) <= 0.45 ? nearInt : Number(v.toFixed(1));
  });

  // Reconcile tiny rounding drift so percentage shares sum cleanly to 100
  const sumPct = roundedPcts.reduce((a, b) => a + b, 0);
  if (Math.abs(sumPct - 100) <= 1.2 && roundedPcts.length > 0) {
    roundedPcts[0] = Number((roundedPcts[0] + (100 - sumPct)).toFixed(1));
  }

  const marks = active.map((p, idx) => {
    const startDeg = p.angles[0] ?? 0;
    const endDeg = p.angles[p.angles.length - 1] ?? startDeg;
    return {
      kind: "sector",
      cx: Math.round(cx),
      cy: Math.round(cy),
      rInner: Math.round(rInner),
      rOuter: Math.round(rOuter),
      startAngleDeg: startDeg,
      endAngleDeg: endDeg,
      label: p.name,
      value: roundedPcts[idx],
      color: p.color,
    };
  });

  return {
    title: ocrRegions.title,
    unit: ocrRegions.unit || "%",
    chartType: "donut",
    categories: active.map((p) => p.name),
    series: [
      {
        name: "Share",
        color: active[0].color,
        sliceColors: active.map((p) => p.color),
        values: roundedPcts,
      },
    ],
    overlays: {
      plotRect: {
        left: Math.round(minX),
        top: Math.round(minY),
        right: Math.round(maxX),
        bottom: Math.round(maxY),
      },
      ocrBoxes: ocrRegions.allBoxes,
      marks,
    },
    calibration: {
      rSquared: 1,
      yMin: 0,
      yMax: 100,
      tickCount: 0,
      method: "angular-sector-sweep",
    },
    nanCount: 0,
  };
}

function probeCartesianChart({ rgba, width, height, mask, ocrRegions }) {
  const cal = ocrRegions.calibration;
  if (!cal) return null;

  const plot = findCartesianPlotRect(rgba, width, height, mask, ocrRegions);
  // Refine intercept cleanly to the detected X-axis baseline when the baseline evaluates near 0
  const baselineRawVal = cal.slope * plot.bottom + cal.intercept;
  const calibratedIntercept =
    Math.abs(baselineRawVal) <= Math.max(cal.span, 10) * 0.045
      ? -cal.slope * plot.bottom
      : cal.intercept;
  const yToValue = (y) => cal.slope * y + calibratedIntercept;
  const effectiveMinVal = Math.min(cal.minVal, Math.round(yToValue(plot.bottom)));
  const effectiveMaxVal = Math.max(cal.maxVal, Math.round(yToValue(plot.top)));
  const effectiveSpan = Math.max(1e-6, effectiveMaxVal - effectiveMinVal);

  // Gather chromatic pixels inside plotRect to discover or verify series colors
  const plotPixels = [];
  for (let y = plot.top; y < plot.bottom - 1; y += 2) {
    const rowOff = y * width * 4;
    for (let x = plot.left + 2; x <= plot.right - 2; x += 2) {
      if (mask[y * width + x]) continue;
      const i = rowOff + x * 4;
      const r = rgba[i];
      const g = rgba[i + 1];
      const b = rgba[i + 2];
      const a = rgba[i + 3];
      if (isChromaticPixel(r, g, b, a)) {
        plotPixels.push([r, g, b]);
      }
    }
  }

  let seriesProtos = [];
  if (ocrRegions.legendItems.length >= 1) {
    seriesProtos = ocrRegions.legendItems.map((leg) => ({
      name: leg.name,
      rgb: leg.rgb,
      color: leg.color,
    }));
  } else {
    const clusters = clusterChromaticColors(plotPixels, 4, 58);
    seriesProtos = clusters.map((c, idx) => ({
      name: clusters.length === 1 ? (ocrRegions.subtitle || "Value") : `Series ${idx + 1}`,
      rgb: c.rgb,
      color: c.color,
    }));
  }

  if (seriesProtos.length === 0) return null;

  // Classify Bar vs Line by measuring vertical fill height & baseline gap per column
  let floatingCols = 0;
  let baselineTouchingCols = 0;
  let thinCols = 0;
  let totalSeriesCols = 0;

  for (const proto of seriesProtos) {
    for (let x = plot.left + 3; x <= plot.right - 3; x += 2) {
      let minY = plot.bottom;
      let maxY = -1;
      let hits = 0;
      for (let y = plot.top; y < plot.bottom; y++) {
        if (mask[y * width + x]) continue;
        const i = (y * width + x) * 4;
        if (!isChromaticPixel(rgba[i], rgba[i + 1], rgba[i + 2], rgba[i + 3])) continue;
        if (rgbDistance([rgba[i], rgba[i + 1], rgba[i + 2]], proto.rgb) <= 64) {
          if (y < minY) minY = y;
          if (y > maxY) maxY = y;
          hits += 1;
        }
      }
      if (hits >= 3) {
        totalSeriesCols += 1;
        const spanY = maxY - minY + 1;
        const gapToBottom = plot.bottom - maxY;
        if (gapToBottom <= 10) baselineTouchingCols += 1;
        else floatingCols += 1;
        if (spanY <= 24) thinCols += 1;
      }
    }
  }

  const isLineChart =
    totalSeriesCols >= 10 &&
    floatingCols / totalSeriesCols >= 0.6 &&
    thinCols / totalSeriesCols >= 0.55;

  // Establish category labels & X anchors
  let xLabels = ocrRegions.xLabels;
  if (xLabels.length < 2) {
    // Fallback evenly spaced buckets if an uploaded chart has unreadable X labels
    const fallbackCount = 4;
    const step = (plot.right - plot.left) / fallbackCount;
    xLabels = Array.from({ length: fallbackCount }, (_, idx) => ({
      text: `Cat ${idx + 1}`,
      cx: plot.left + step * (idx + 0.5),
    }));
  }

  const categories = xLabels.map((l) => l.text);
  const marks = [];

  const pruneZeroSeries = (seriesList, markList) => {
    if (seriesList.length <= 1) return { series: seriesList, marks: markList };
    const hasNonZero = seriesList.some((s) => s.values.some((v) => Math.abs(v) > 1e-6));
    if (!hasNonZero) return { series: seriesList, marks: markList };
    const indexMap = new Map();
    const filteredSeries = [];
    seriesList.forEach((s, oldIdx) => {
      if (s.values.some((v) => Math.abs(v) > 1e-6)) {
        indexMap.set(oldIdx, filteredSeries.length);
        filteredSeries.push(s);
      }
    });
    const filteredMarks = markList
      .filter((m) => indexMap.has(m.seriesIndex))
      .map((m) => ({ ...m, seriesIndex: indexMap.get(m.seriesIndex) }));
    return { series: filteredSeries, marks: filteredMarks };
  };

  if (isLineChart) {
    const stepX =
      xLabels.length >= 2
        ? Math.min(...xLabels.slice(1).map((l, idx) => Math.max(16, l.cx - xLabels[idx].cx)))
        : (plot.right - plot.left) / 4;
    const halfNarrow = Math.max(5, Math.min(10, Math.floor(stepX * 0.14)));
    const halfWide = Math.max(12, Math.min(26, Math.floor(stepX * 0.28)));

    const seriesOut = seriesProtos.map((proto, sIdx) => {
      const values = [];
      for (let cIdx = 0; cIdx < xLabels.length; cIdx++) {
        const anchorX = Math.round(xLabels[cIdx].cx);
        const collectYs = (hw) => {
          const ys = [];
          const x0 = Math.max(plot.left + 2, anchorX - hw);
          const x1 = Math.min(plot.right - 2, anchorX + hw);
          for (let x = x0; x <= x1; x++) {
            for (let y = plot.top; y < plot.bottom; y++) {
              if (mask[y * width + x]) continue;
              const i = (y * width + x) * 4;
              if (!isChromaticPixel(rgba[i], rgba[i + 1], rgba[i + 2], rgba[i + 3])) continue;
              if (rgbDistance([rgba[i], rgba[i + 1], rgba[i + 2]], proto.rgb) <= 64) {
                ys.push(y);
              }
            }
          }
          return ys;
        };

        let ys = collectYs(halfNarrow);
        if (ys.length < 4) ys = collectYs(halfWide);

        if (ys.length > 0) {
          ys.sort((a, b) => a - b);
          const medY = ys[Math.floor(ys.length / 2)];
          const val = roundForAxisScale(Math.max(effectiveMinVal, yToValue(medY)), effectiveSpan);
          values.push(val);
          marks.push({
            kind: "point",
            x: anchorX,
            y: medY,
            seriesIndex: sIdx,
            categoryIndex: cIdx,
            value: val,
            color: proto.color,
          });
        } else {
          values.push(0);
        }
      }
      return { name: proto.name, color: proto.color, values };
    });

    const prunedLine = pruneZeroSeries(seriesOut, marks);
    return {
      title: ocrRegions.title,
      unit: ocrRegions.unit,
      chartType: "line",
      categories,
      series: prunedLine.series,
      overlays: {
        plotRect: plot,
        ocrBoxes: ocrRegions.allBoxes,
        marks: prunedLine.marks,
      },
      calibration: {
        rSquared: cal.rSquared,
        yMin: effectiveMinVal,
        yMax: effectiveMaxVal,
        tickCount: cal.tickCount,
        method: "y-tick-regression-line-centroid",
      },
      nanCount: 0,
    };
  }

  // Bar / Grouped Bar extraction: detect ALL measured bar clusters first so no bar column is ever dropped!
  const scanLeft = plot.left + 2;
  const scanRight = plot.right - 2;
  const anyBarCol = new Uint8Array(Math.max(0, scanRight - scanLeft + 1));
  for (let x = scanLeft; x <= scanRight; x++) {
    let hits = 0;
    let maxY = -1;
    for (let y = plot.top; y < plot.bottom; y++) {
      if (mask[y * width + x]) continue;
      const i = (y * width + x) * 4;
      if (!isChromaticPixel(rgba[i], rgba[i + 1], rgba[i + 2], rgba[i + 3])) continue;
      const px = [rgba[i], rgba[i + 1], rgba[i + 2]];
      if (seriesProtos.some((p) => rgbDistance(px, p.rgb) <= 64)) {
        hits += 1;
        if (y > maxY) maxY = y;
      }
    }
    if (hits >= 4 && maxY >= plot.bottom - 18) {
      anyBarCol[x - scanLeft] = 1;
    }
  }

  // Extract raw contiguous bar runs across the plot width
  const rawBarRuns = [];
  let runStart = -1;
  for (let k = 0; k <= anyBarCol.length; k++) {
    if (k < anyBarCol.length && anyBarCol[k]) {
      if (runStart < 0) runStart = k;
    } else if (runStart >= 0) {
      const len = k - runStart;
      if (len >= 4) {
        rawBarRuns.push({
          x0: scanLeft + runStart,
          x1: scanLeft + k - 1,
          w: len,
          cx: scanLeft + runStart + (len - 1) / 2,
        });
      }
      runStart = -1;
    }
  }

  // Merge adjacent bars inside the same multi-series group into category column clusters
  const barClusters = [];
  if (rawBarRuns.length > 0) {
    const avgBarW = rawBarRuns.reduce((acc, r) => acc + r.w, 0) / rawBarRuns.length;
    const intraGroupGap = seriesProtos.length > 1 ? Math.min(30, Math.max(8, avgBarW * 0.72)) : 3;
    let cur = { ...rawBarRuns[0] };
    for (let rIdx = 1; rIdx < rawBarRuns.length; rIdx++) {
      const nxt = rawBarRuns[rIdx];
      if (nxt.x0 - cur.x1 <= intraGroupGap) {
        cur.x1 = nxt.x1;
        cur.w = cur.x1 - cur.x0 + 1;
        cur.cx = (cur.x0 + cur.x1) / 2;
      } else {
        barClusters.push(cur);
        cur = { ...nxt };
      }
    }
    barClusters.push(cur);
  }

  // Reconcile detected bar clusters with OCR xLabels — NEVER drop a measured bar column
  const warnings = [];
  let resolvedAnchors = [];
  const rawXLabels = ocrRegions.xLabels || [];

  if (barClusters.length > 0 && barClusters.length >= rawXLabels.length) {
    const usedLabels = new Set();
    const pitch =
      barClusters.length >= 2
        ? Math.min(...barClusters.slice(1).map((c, idx) => Math.max(24, c.cx - barClusters[idx].cx)))
        : (plot.right - plot.left) / Math.max(1, barClusters.length);
    const maxMatchDist = Math.max(48, pitch * 0.52);

    let matchedLabelCount = 0;
    resolvedAnchors = barClusters.map((cluster, idx) => {
      let bestLabelIdx = -1;
      let bestDist = maxMatchDist;
      for (let li = 0; li < rawXLabels.length; li++) {
        if (usedLabels.has(li)) continue;
        const d = Math.abs(rawXLabels[li].cx - cluster.cx);
        if (d < bestDist) {
          bestDist = d;
          bestLabelIdx = li;
        }
      }
      if (bestLabelIdx >= 0) {
        usedLabels.add(bestLabelIdx);
        matchedLabelCount += 1;
        return { text: rawXLabels[bestLabelIdx].text, cx: cluster.cx, x0: cluster.x0, x1: cluster.x1 };
      }
      return { text: `Item ${idx + 1}`, cx: cluster.cx, x0: cluster.x0, x1: cluster.x1 };
    });

    if (matchedLabelCount < barClusters.length) {
      warnings.push(
        `Detected ${barClusters.length} bar columns but only ${matchedLabelCount} X-axis label${matchedLabelCount === 1 ? "" : "s"} matched; unlabeled column(s) assigned Item n.`,
      );
    }
  } else {
    resolvedAnchors = xLabels.map((lbl) => ({ text: lbl.text, cx: lbl.cx }));
  }

  const resolvedCategories = resolvedAnchors.map((a) => a.text);
  const windows = resolvedAnchors.map((anchor, idx) => {
    const prevCx = idx > 0 ? resolvedAnchors[idx - 1].cx : plot.left;
    const nextCx = idx < resolvedAnchors.length - 1 ? resolvedAnchors[idx + 1].cx : plot.right;
    const left = idx === 0 ? plot.left + 2 : Math.round((prevCx + anchor.cx) / 2);
    const right = idx === resolvedAnchors.length - 1 ? plot.right - 2 : Math.round((anchor.cx + nextCx) / 2);
    return { left: Math.max(plot.left + 2, left), right: Math.min(plot.right - 2, right) };
  });

  const seriesOut = seriesProtos.map((proto, sIdx) => {
    const values = [];
    for (let cIdx = 0; cIdx < resolvedAnchors.length; cIdx++) {
      const win = windows[cIdx];
      // Identify columns in this category window that carry this series near the baseline
      const colActive = [];
      for (let x = win.left; x <= win.right; x++) {
        let count = 0;
        let maxY = -1;
        for (let y = plot.top; y < plot.bottom; y++) {
          if (mask[y * width + x]) continue;
          const i = (y * width + x) * 4;
          if (!isChromaticPixel(rgba[i], rgba[i + 1], rgba[i + 2], rgba[i + 3])) continue;
          if (rgbDistance([rgba[i], rgba[i + 1], rgba[i + 2]], proto.rgb) <= 64) {
            count += 1;
            if (y > maxY) maxY = y;
          }
        }
        colActive.push(count >= 4 && maxY >= plot.bottom - 18);
      }

      // Find the widest contiguous horizontal bar run in this category window
      let bestStart = -1;
      let bestLen = 0;
      let curStart = -1;
      for (let k = 0; k <= colActive.length; k++) {
        if (k < colActive.length && colActive[k]) {
          if (curStart < 0) curStart = k;
        } else if (curStart >= 0) {
          const len = k - curStart;
          if (len > bestLen) {
            bestLen = len;
            bestStart = curStart;
          }
          curStart = -1;
        }
      }

      if (bestStart >= 0 && bestLen >= 4) {
        const barX0 = win.left + bestStart;
        const barX1 = barX0 + bestLen - 1;
        const innerX0 = bestLen >= 6 ? barX0 + 1 : barX0;
        const innerX1 = bestLen >= 6 ? barX1 - 1 : barX1;
        const innerW = Math.max(1, innerX1 - innerX0 + 1);

        let barTopY = plot.bottom;
        for (let y = plot.top; y < plot.bottom; y++) {
          let rowMatches = 0;
          for (let x = innerX0; x <= innerX1; x++) {
            if (mask[y * width + x]) continue;
            const i = (y * width + x) * 4;
            if (
              isChromaticPixel(rgba[i], rgba[i + 1], rgba[i + 2], rgba[i + 3]) &&
              rgbDistance([rgba[i], rgba[i + 1], rgba[i + 2]], proto.rgb) <= 64
            ) {
              rowMatches += 1;
            }
          }
          if (rowMatches >= innerW * 0.5) {
            barTopY = y;
            break;
          }
        }

        const val = roundForAxisScale(Math.max(effectiveMinVal, yToValue(barTopY)), effectiveSpan);
        values.push(val);
        marks.push({
          kind: "bar",
          x0: barX0,
          y0: barTopY,
          x1: barX1,
          y1: plot.bottom,
          seriesIndex: sIdx,
          categoryIndex: cIdx,
          value: val,
          color: proto.color,
        });
      } else {
        values.push(0);
      }
    }
    return { name: proto.name, color: proto.color, values };
  });

  const prunedBar = pruneZeroSeries(seriesOut, marks);
  const chartType = prunedBar.series.length > 1 ? "grouped-bar" : "bar";
  return {
    title: ocrRegions.title,
    unit: ocrRegions.unit,
    chartType,
    categories: resolvedCategories,
    series: prunedBar.series,
    overlays: {
      plotRect: plot,
      ocrBoxes: ocrRegions.allBoxes,
      marks: prunedBar.marks,
    },
    calibration: {
      rSquared: cal.rSquared,
      yMin: effectiveMinVal,
      yMax: effectiveMaxVal,
      tickCount: cal.tickCount,
      method: "y-tick-regression-bar-top",
    },
    warnings,
    nanCount: 0,
  };
}

export function extractChartFromOcrAndPixels({ rgba, width, height, ocrLines }) {
  const ocrRegions = classifyOcrRegions(ocrLines, width, height, rgba);
  const mask = buildExcludeMask(width, height, ocrRegions);

  let result = null;
  if (ocrRegions.calibration && ocrRegions.calibration.tickCount >= 2) {
    result = probeCartesianChart({ rgba, width, height, mask, ocrRegions });
  }
  if (!result) {
    result = probeDonutChart({ rgba, width, height, mask, ocrRegions });
  }
  if (!result) {
    // Graceful honest fallback when an uploaded image has no recognizable Cartesian ticks or donut ring
    const textNums = (ocrRegions.allBoxes || [])
      .map((b) => ({ label: b.text, parsed: parseNumericTick(b.text) }))
      .filter((x) => x.parsed);
    const categories = textNums.length
      ? textNums.map((x, idx) => `Item ${idx + 1}`)
      : (ocrRegions.allBoxes || []).slice(0, 4).map((b) => b.text);
    const values = textNums.length ? textNums.map((x) => x.parsed.value) : categories.map(() => 0);
    result = {
      title: ocrRegions.title || "Uploaded Chart",
      unit: ocrRegions.unit || "",
      chartType: "bar",
      categories: categories.length ? categories : ["Category 1"],
      series: [
        {
          name: "Extracted Value",
          color: SERIES_PALETTE[0],
          values: values.length ? values : [0],
        },
      ],
      overlays: {
        plotRect: null,
        ocrBoxes: ocrRegions.allBoxes,
        marks: [],
      },
      calibration: {
        rSquared: 0,
        yMin: 0,
        yMax: Math.max(1, ...values),
        tickCount: 0,
        method: "ocr-fallback-uncalibrated",
      },
      nanCount: 0,
    };
  }

  return normalizeDatasetResult(result);
}

// ── Dataset Normalization, Sorting, Normalization & Residuals ────────────────

export function normalizeDataset(raw) {
  const categories = Array.isArray(raw?.categories) && raw.categories.length
    ? raw.categories.map((c, idx) => String(c ?? `Cat ${idx + 1}`).trim() || `Cat ${idx + 1}`)
    : ["Item 1"];

  const rawSeries = Array.isArray(raw?.series) && raw.series.length
    ? raw.series
    : [{ name: "Series 1", color: SERIES_PALETTE[0], values: categories.map(() => 0) }];

  let nanCount = 0;
  const series = rawSeries.map((s, sIdx) => {
    const color =
      typeof s?.color === "string" && s.color.startsWith("rgb(")
        ? s.color
        : SERIES_PALETTE[sIdx % SERIES_PALETTE.length];
    const sliceColors = Array.isArray(s?.sliceColors)
      ? s.sliceColors.map((c, idx) =>
          typeof c === "string" && c.startsWith("rgb(")
            ? c
            : SERIES_PALETTE[idx % SERIES_PALETTE.length],
        )
      : null;

    const values = categories.map((_, cIdx) => {
      const parsed = parseSafeFiniteNumber(s?.values?.[cIdx]);
      if (parsed == null) {
        nanCount += 1;
        return 0;
      }
      return parsed;
    });

    return {
      name: String(s?.name ?? `Series ${sIdx + 1}`).trim() || `Series ${sIdx + 1}`,
      color,
      ...(sliceColors ? { sliceColors } : {}),
      values,
    };
  });

  return {
    title: String(raw?.title ?? "Digitized Chart").trim() || "Digitized Chart",
    unit: String(raw?.unit ?? "").trim(),
    chartType: String(raw?.chartType ?? "bar").trim() || "bar",
    categories,
    series,
    nanCount,
  };
}

function normalizeDatasetResult(res) {
  const norm = normalizeDataset(res);
  return {
    ...res,
    title: norm.title,
    unit: norm.unit,
    chartType: norm.chartType,
    categories: norm.categories,
    series: norm.series,
    warnings: Array.isArray(res?.warnings) ? res.warnings : [],
    nanCount: norm.nanCount,
  };
}

export function transformDatasetForPlot(dataset, { mode = "vertical-bar", sortMode = "original" } = {}) {
  const clean = normalizeDataset(dataset);
  const count = clean.categories.length;
  const indices = Array.from({ length: count }, (_, i) => i);

  // Sort categories by row sum across series (stable tie-breaker by original index)
  if (sortMode === "asc" || sortMode === "desc") {
    const rowScore = (idx) =>
      clean.series.reduce((acc, s) => acc + (Number.isFinite(s.values[idx]) ? s.values[idx] : 0), 0);
    indices.sort((a, b) => {
      const diff = rowScore(a) - rowScore(b);
      if (diff !== 0) return sortMode === "asc" ? diff : -diff;
      return a - b;
    });
  }

  const categories = indices.map((i) => clean.categories[i]);
  let series = clean.series.map((s) => ({
    ...s,
    values: indices.map((i) => s.values[i]),
    ...(s.sliceColors
      ? { sliceColors: indices.map((i) => s.sliceColors[i % s.sliceColors.length]) }
      : {}),
  }));

  let displayUnit = clean.unit;

  if (mode === "normalized-pct") {
    displayUnit = "%";
    if (series.length === 1) {
      const sum = series[0].values.reduce((acc, v) => acc + Math.max(0, v), 0) || 1;
      series = [
        {
          ...series[0],
          values: series[0].values.map((v) => Number(((Math.max(0, v) / sum) * 100).toFixed(1))),
        },
      ];
    } else {
      const colSums = categories.map(
        (_, cIdx) => series.reduce((acc, s) => acc + Math.max(0, s.values[cIdx]), 0) || 1,
      );
      series = series.map((s) => ({
        ...s,
        values: s.values.map((v, cIdx) =>
          Number(((Math.max(0, v) / colSums[cIdx]) * 100).toFixed(1)),
        ),
      }));
    }
  }

  let maxVal = 0;
  let minVal = 0;
  for (const s of series) {
    for (const v of s.values) {
      if (v > maxVal) maxVal = v;
      if (v < minVal) minVal = v;
    }
  }
  if (mode === "normalized-pct" && series.length > 1) {
    maxVal = 100;
  }
  if (maxVal <= minVal) {
    maxVal = minVal + 10;
  }

  return {
    title: clean.title,
    unit: displayUnit,
    mode,
    sortMode,
    categories,
    series,
    minVal: Math.min(0, minVal),
    maxVal,
  };
}

export function computeDatasetDiagnostics(dataset, referenceDataset = null) {
  const clean = normalizeDataset(dataset);
  const allVals = [];
  let rawNanCount = 0;

  for (const s of dataset?.series || []) {
    for (const v of s?.values || []) {
      const parsed = parseSafeFiniteNumber(v);
      if (parsed == null) rawNanCount += 1;
      else allVals.push(parsed);
    }
  }

  const cellCount = clean.categories.length * clean.series.length;
  const min = allVals.length ? Math.min(...allVals) : 0;
  const max = allVals.length ? Math.max(...allVals) : 0;
  const sum = allVals.reduce((a, b) => a + b, 0);

  let residual = null;
  if (referenceDataset && Array.isArray(referenceDataset.series) && referenceDataset.series.length) {
    const refClean = normalizeDataset(referenceDataset);
    let absErrSum = 0;
    let maxAbsErr = 0;
    let comparedCells = 0;
    const sCount = Math.min(clean.series.length, refClean.series.length);
    const cCount = Math.min(clean.categories.length, refClean.categories.length);

    for (let s = 0; s < sCount; s++) {
      for (let c = 0; c < cCount; c++) {
        const diff = Math.abs(clean.series[s].values[c] - refClean.series[s].values[c]);
        if (Number.isFinite(diff)) {
          absErrSum += diff;
          if (diff > maxAbsErr) maxAbsErr = diff;
          comparedCells += 1;
        }
      }
    }
    if (comparedCells > 0) {
      residual = {
        comparedCells,
        mae: Number((absErrSum / comparedCells).toFixed(2)),
        maxDelta: Number(maxAbsErr.toFixed(2)),
      };
    }
  }

  return {
    rows: clean.categories.length,
    seriesCount: clean.series.length,
    cellCount,
    finiteCells: allVals.length,
    nanCount: rawNanCount,
    min: Number(min.toFixed(2)),
    max: Number(max.toFixed(2)),
    sum: Number(sum.toFixed(2)),
    residual,
  };
}

// ── Stage 2: Qwen3.5-0.8B VLM Chart Fusion Prompt & JSON Parser ──────────────

export function computeBoundedVlmDimensions(width, height, maxEdge = VLM_MAX_IMAGE_EDGE) {
  const w = Math.max(32, Number(width) || 320);
  const h = Math.max(32, Number(height) || 224);
  const scale = Math.min(1, maxEdge / Math.max(w, h));
  const alignedW = Math.max(
    VLM_VISION_STRIDE,
    Math.round((w * scale) / VLM_VISION_STRIDE) * VLM_VISION_STRIDE,
  );
  const alignedH = Math.max(
    VLM_VISION_STRIDE,
    Math.round((h * scale) / VLM_VISION_STRIDE) * VLM_VISION_STRIDE,
  );
  return { width: alignedW, height: alignedH };
}

export function buildChartVlmPrompt({ ocrLines = [], stage1Dataset = null } = {}) {
  const ocrAnchorText = (Array.isArray(ocrLines) ? ocrLines : [])
    .slice(0, 28)
    .map((l) => String(l?.text || "").trim())
    .filter(Boolean)
    .join(" | ");

  const s1Summary = stage1Dataset
    ? JSON.stringify({
        title: stage1Dataset.title,
        chartType: stage1Dataset.chartType,
        unit: stage1Dataset.unit,
        categories: stage1Dataset.categories,
        series: (stage1Dataset.series || []).map((s) => ({ name: s.name, values: s.values })),
      })
    : "";

  return [
    "Digitize this chart into strict JSON ONLY (no markdown, no explanation).",
    'Required JSON schema: {"title":"string","chartType":"bar|grouped-bar|line|donut","unit":"string","categories":["..."],"series":[{"name":"string","values":[number]}]}',
    "Inspect the chart image directly to correct any OCR spelling or spacing typos in category or legend names, and verify all units and numeric values against Stage 1 geometry.",
    ocrAnchorText ? `OCR text labels: ${ocrAnchorText}` : "",
    s1Summary ? `Stage 1 geometry table: ${s1Summary}` : "",
  ]
    .filter(Boolean)
    .join("\n");
}

export function extractJsonFromVlmOutput(rawText) {
  const text = String(rawText ?? "")
    .replace(/<think>[\s\S]*?<\/think>/gi, "")
    .trim();
  if (!text) return { ok: false, data: null, error: "Empty VLM output" };

  const candidates = [];
  const fence = text.match(/```(?:json)?\s*([\s\S]*?)```/i);
  if (fence && fence[1]) candidates.push(fence[1].trim());
  candidates.push(text);

  const firstObj = text.indexOf("{");
  const lastObj = text.lastIndexOf("}");
  if (firstObj !== -1 && lastObj > firstObj) {
    candidates.push(text.slice(firstObj, lastObj + 1));
  }

  for (const cand of candidates) {
    try {
      const parsed = JSON.parse(cand);
      if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
        return { ok: true, data: parsed, error: null };
      }
    } catch {
      // Try next candidate
    }
  }
  return { ok: false, data: null, error: "Qwen3.5 output did not contain a valid JSON object" };
}

export function parseVlmChartDataset(rawText, fallbackDataset = null) {
  const extracted = extractJsonFromVlmOutput(rawText);
  if (!extracted.ok || !extracted.data) {
    return { ok: false, dataset: null, error: extracted.error };
  }
  const obj = extracted.data;
  const cats = Array.isArray(obj.categories)
    ? obj.categories.map((c) => String(c ?? "").trim()).filter(Boolean)
    : [];
  const rawSeries = Array.isArray(obj.series) ? obj.series : [];

  if (cats.length === 0 || rawSeries.length === 0) {
    return { ok: false, dataset: null, error: "VLM JSON missing non-empty categories or series" };
  }

  const fbSeries = fallbackDataset?.series || [];
  const series = [];
  for (let sIdx = 0; sIdx < rawSeries.length; sIdx++) {
    const s = rawSeries[sIdx];
    if (!s || !Array.isArray(s.values)) continue;
    const parsedVals = cats.map((_, cIdx) => {
      const n = parseSafeFiniteNumber(s.values[cIdx]);
      if (n != null) return n;
      const fbVal = parseSafeFiniteNumber(fbSeries[sIdx]?.values?.[cIdx]);
      return fbVal != null ? fbVal : 0;
    });
    series.push({
      name: String(s.name || fbSeries[sIdx]?.name || `Series ${sIdx + 1}`).trim(),
      color: fbSeries[sIdx]?.color || SERIES_PALETTE[sIdx % SERIES_PALETTE.length],
      ...(fbSeries[sIdx]?.sliceColors ? { sliceColors: fbSeries[sIdx].sliceColors } : {}),
      values: parsedVals,
    });
  }

  if (series.length === 0) {
    return { ok: false, dataset: null, error: "VLM JSON contained no numeric series arrays" };
  }

  const normalized = normalizeDataset({
    title: obj.title || fallbackDataset?.title || "Digitized Chart",
    unit: obj.unit ?? fallbackDataset?.unit ?? "",
    chartType: obj.chartType || fallbackDataset?.chartType || "bar",
    categories: cats,
    series,
  });

  return { ok: true, dataset: normalized, error: null };
}

// ── Vector SVG Geometry Layout & Standalone Export Builder ──────────────────

export function escapeXmlText(text) {
  return String(text ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&apos;");
}

export function computeNiceTicks(maxVal, count = 4) {
  const top = Math.max(1e-6, Number(maxVal) || 10);
  const rawStep = top / count;
  const pow = 10 ** Math.floor(Math.log10(rawStep));
  const norm = rawStep / pow;
  let nice = 1;
  if (norm <= 1) nice = 1;
  else if (norm <= 2) nice = 2;
  else if (norm <= 2.5) nice = 2.5;
  else if (norm <= 5) nice = 5;
  else nice = 10;

  const step = nice * pow;
  const niceMax = Math.ceil(top / step) * step;
  const ticks = [];
  for (let v = 0; v <= niceMax + step * 0.001; v += step) {
    ticks.push(Number(v.toFixed(2)));
  }
  return { ticks, niceMax };
}

export function buildStandaloneSvgString(
  dataset,
  { mode = "vertical-bar", sortMode = "original", width = 680, height = 420 } = {},
) {
  const plot = transformDatasetForPlot(dataset, { mode, sortMode });
  const pad = { left: 74, right: 24, top: 64, bottom: 58 };
  if (mode === "horizontal-bar") pad.left = 112;
  const innerW = Math.max(120, width - pad.left - pad.right);
  const innerH = Math.max(100, height - pad.top - pad.bottom);

  const bgFill = "rgb(255 255 255)";
  const ink = "rgb(25 24 22)";
  const muted = "rgb(87 83 78)";
  const grid = "rgb(226 221 211)";
  const axis = "rgb(74 70 66)";

  const { ticks, niceMax } =
    mode === "normalized-pct" && plot.series.length > 1
      ? { ticks: [0, 25, 50, 75, 100], niceMax: 100 }
      : computeNiceTicks(plot.maxVal, 4);

  const parts = [];
  parts.push(
    `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${width} ${height}" width="${width}" height="${height}" role="img">`,
  );
  parts.push(`  <title>${escapeXmlText(plot.title)}</title>`);
  parts.push(
    `  <desc>${escapeXmlText(`Re-plotted ${mode} chart (${plot.categories.length} categories, ${plot.series.length} series, unit: ${plot.unit || "none"})`)}</desc>`,
  );
  parts.push(`  <rect x="0" y="0" width="${width}" height="${height}" fill="${bgFill}" />`);
  parts.push(
    `  <text x="${pad.left}" y="26" fill="${ink}" font-family="Georgia, serif" font-size="16" font-weight="600">${escapeXmlText(plot.title)}</text>`,
  );

  // Legend row
  let lx = pad.left;
  for (const s of plot.series) {
    parts.push(`  <rect x="${lx}" y="38" width="11" height="11" rx="2" fill="${s.color}" />`);
    parts.push(
      `  <text x="${lx + 16}" y="48" fill="${muted}" font-family="system-ui, sans-serif" font-size="11.5">${escapeXmlText(s.name)}</text>`,
    );
    lx += Math.min(180, Math.max(90, s.name.length * 7.5 + 34));
  }

  if (mode === "horizontal-bar") {
    for (const t of ticks) {
      const x = pad.left + (t / niceMax) * innerW;
      parts.push(
        `  <line x1="${x.toFixed(1)}" y1="${pad.top}" x2="${x.toFixed(1)}" y2="${pad.top + innerH}" stroke="${t === 0 ? axis : grid}" stroke-width="${t === 0 ? 1.5 : 1}" />`,
      );
      parts.push(
        `  <text x="${x.toFixed(1)}" y="${pad.top + innerH + 18}" text-anchor="middle" fill="${muted}" font-family="ui-monospace, monospace" font-size="11">${escapeXmlText(String(t))}</text>`,
      );
    }

    const rowH = innerH / Math.max(1, plot.categories.length);
    const barGap = 4;
    const barH = Math.max(8, Math.min(28, (rowH * 0.72 - barGap * (plot.series.length - 1)) / plot.series.length));
    const groupH = barH * plot.series.length + barGap * (plot.series.length - 1);

    for (let c = 0; c < plot.categories.length; c++) {
      const cy = pad.top + rowH * (c + 0.5);
      const yStart = cy - groupH / 2;
      parts.push(
        `  <text x="${pad.left - 10}" y="${(cy + 4).toFixed(1)}" text-anchor="end" fill="${ink}" font-family="system-ui, sans-serif" font-size="12">${escapeXmlText(plot.categories[c])}</text>`,
      );
      for (let s = 0; s < plot.series.length; s++) {
        const ser = plot.series[s];
        const v = Math.max(0, ser.values[c]);
        const bw = (v / niceMax) * innerW;
        const y = yStart + s * (barH + barGap);
        const fill = plot.series.length === 1 && ser.sliceColors ? ser.sliceColors[c % ser.sliceColors.length] : ser.color;
        parts.push(
          `  <rect x="${pad.left}" y="${y.toFixed(1)}" width="${bw.toFixed(1)}" height="${barH.toFixed(1)}" rx="2.5" fill="${fill}" />`,
        );
        parts.push(
          `  <text x="${(pad.left + bw + 5).toFixed(1)}" y="${(y + barH * 0.72).toFixed(1)}" fill="${muted}" font-family="ui-monospace, monospace" font-size="10.5">${escapeXmlText(String(v))}</text>`,
        );
      }
    }
  } else if (mode === "line-area") {
    for (const t of ticks) {
      const y = pad.top + innerH - (t / niceMax) * innerH;
      parts.push(
        `  <line x1="${pad.left}" y1="${y.toFixed(1)}" x2="${pad.left + innerW}" y2="${y.toFixed(1)}" stroke="${t === 0 ? axis : grid}" stroke-width="${t === 0 ? 1.5 : 1}" />`,
      );
      parts.push(
        `  <text x="${pad.left - 10}" y="${(y + 4).toFixed(1)}" text-anchor="end" fill="${muted}" font-family="ui-monospace, monospace" font-size="11">${escapeXmlText(String(t))}</text>`,
      );
    }
    const xAt = (idx) =>
      pad.left + (plot.categories.length > 1 ? (idx / (plot.categories.length - 1)) * innerW : innerW / 2);
    const yAt = (v) => pad.top + innerH - (Math.max(0, v) / niceMax) * innerH;

    for (const ser of plot.series) {
      const pts = plot.categories.map((_, idx) => `${xAt(idx).toFixed(1)},${yAt(ser.values[idx]).toFixed(1)}`);
      const areaPts = [
        `${xAt(0).toFixed(1)},${(pad.top + innerH).toFixed(1)}`,
        ...pts,
        `${xAt(plot.categories.length - 1).toFixed(1)},${(pad.top + innerH).toFixed(1)}`,
      ];
      parts.push(`  <polygon points="${areaPts.join(" ")}" fill="${ser.color}" fill-opacity="0.12" />`);
      parts.push(
        `  <polyline points="${pts.join(" ")}" fill="none" stroke="${ser.color}" stroke-width="2.6" stroke-linejoin="round" stroke-linecap="round" />`,
      );
      for (let c = 0; c < plot.categories.length; c++) {
        parts.push(
          `  <circle cx="${xAt(c).toFixed(1)}" cy="${yAt(ser.values[c]).toFixed(1)}" r="4.2" fill="${ser.color}" stroke="${bgFill}" stroke-width="1.5" />`,
        );
      }
    }
    for (let c = 0; c < plot.categories.length; c++) {
      parts.push(
        `  <text x="${xAt(c).toFixed(1)}" y="${pad.top + innerH + 20}" text-anchor="middle" fill="${ink}" font-family="system-ui, sans-serif" font-size="12">${escapeXmlText(plot.categories[c])}</text>`,
      );
    }
  } else {
    // Vertical Bar OR Stacked Normalized % Bar
    for (const t of ticks) {
      const y = pad.top + innerH - (t / niceMax) * innerH;
      parts.push(
        `  <line x1="${pad.left}" y1="${y.toFixed(1)}" x2="${pad.left + innerW}" y2="${y.toFixed(1)}" stroke="${t === 0 ? axis : grid}" stroke-width="${t === 0 ? 1.5 : 1}" />`,
      );
      const tickStr = mode === "normalized-pct" ? `${t}%` : String(t);
      parts.push(
        `  <text x="${pad.left - 10}" y="${(y + 4).toFixed(1)}" text-anchor="end" fill="${muted}" font-family="ui-monospace, monospace" font-size="11">${escapeXmlText(tickStr)}</text>`,
      );
    }

    const colW = innerW / Math.max(1, plot.categories.length);
    const isStacked = mode === "normalized-pct" && plot.series.length > 1;
    const barGap = 4;
    const barW = isStacked
      ? Math.max(14, Math.min(54, colW * 0.56))
      : Math.max(10, Math.min(48, (colW * 0.68 - barGap * (plot.series.length - 1)) / plot.series.length));
    const groupW = isStacked ? barW : barW * plot.series.length + barGap * (plot.series.length - 1);

    for (let c = 0; c < plot.categories.length; c++) {
      const cx = pad.left + colW * (c + 0.5);
      const xStart = cx - groupW / 2;
      let stackBaseY = pad.top + innerH;

      for (let s = 0; s < plot.series.length; s++) {
        const ser = plot.series[s];
        const v = Math.max(0, ser.values[c]);
        const bh = (v / niceMax) * innerH;
        const fill = plot.series.length === 1 && ser.sliceColors ? ser.sliceColors[c % ser.sliceColors.length] : ser.color;
        if (isStacked) {
          const y = stackBaseY - bh;
          parts.push(
            `  <rect x="${xStart.toFixed(1)}" y="${y.toFixed(1)}" width="${barW.toFixed(1)}" height="${bh.toFixed(1)}" fill="${fill}" />`,
          );
          stackBaseY = y;
        } else {
          const x = xStart + s * (barW + barGap);
          const y = pad.top + innerH - bh;
          parts.push(
            `  <rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${barW.toFixed(1)}" height="${bh.toFixed(1)}" rx="2.5" fill="${fill}" />`,
          );
          const valLbl = mode === "normalized-pct" ? `${v}%` : String(v);
          parts.push(
            `  <text x="${(x + barW / 2).toFixed(1)}" y="${Math.max(pad.top + 10, y - 5).toFixed(1)}" text-anchor="middle" fill="${muted}" font-family="ui-monospace, monospace" font-size="10">${escapeXmlText(valLbl)}</text>`,
          );
        }
      }
      parts.push(
        `  <text x="${cx.toFixed(1)}" y="${pad.top + innerH + 20}" text-anchor="middle" fill="${ink}" font-family="system-ui, sans-serif" font-size="12">${escapeXmlText(plot.categories[c])}</text>`,
      );
    }
  }

  parts.push("</svg>");
  return `${parts.join("\n")}\n`;
}

// ── OWASP Formula-Injection-Safe CSV & Audit JSON Exporters ──────────────────

export function sanitizeFormulaCell(value) {
  const s = String(value ?? "").replace(/\u0000/g, "").replace(/\r?\n/g, " ");
  if (/^[\s]*[=+\-@\t\r]/.test(s)) {
    return `'${s}`;
  }
  return s;
}

export function escapeCsvCell(value) {
  const safe = sanitizeFormulaCell(value);
  if (/[",\r\n]/.test(safe)) {
    return `"${safe.replace(/"/g, '""')}"`;
  }
  return safe;
}

export function buildCsvExport(dataset) {
  const clean = normalizeDataset(dataset);
  const unitSuffix = clean.unit ? ` (${clean.unit})` : "";
  const header = [
    "Category",
    ...clean.series.map((s) => `${s.name}${unitSuffix}`),
  ];
  const lines = [header.map(escapeCsvCell).join(",")];
  for (let i = 0; i < clean.categories.length; i++) {
    const row = [
      clean.categories[i],
      ...clean.series.map((s) => s.values[i]),
    ];
    lines.push(row.map(escapeCsvCell).join(","));
  }
  return `${lines.join("\r\n")}\r\n`;
}

export function buildJsonExport({
  dataset,
  sourceName = "Chart",
  extractionStage = "stage1-ocr-geometry",
  calibration = null,
  diagnostics = null,
  stage1Reference = null,
} = {}) {
  const clean = normalizeDataset(dataset);
  const stats = computeDatasetDiagnostics(clean, stage1Reference);
  return JSON.stringify(
    {
      schema: "webai.chart-digitizer.v1",
      exportedAt: new Date().toISOString(),
      source: {
        name: sanitizeFormulaCell(sourceName),
        extractionStage,
      },
      chart: {
        title: sanitizeFormulaCell(clean.title),
        unit: sanitizeFormulaCell(clean.unit),
        chartType: clean.chartType,
        categories: clean.categories.map(sanitizeFormulaCell),
        series: clean.series.map((s) => ({
          name: sanitizeFormulaCell(s.name),
          color: s.color,
          values: s.values,
        })),
      },
      integrity: {
        nanCount: stats.nanCount,
        finiteCells: stats.finiteCells,
        cellCount: stats.cellCount,
        calibration: calibration || null,
        stageResidual: stats.residual,
      },
      models: {
        stage1OcrDetector: {
          hfRepo: "PaddlePaddle/PP-OCRv5_mobile_det_onnx",
          license: "Apache-2.0",
          runtime: "ONNX Runtime Web 1.21.0 (CPU WASM)",
          sizeMB: PP_OCRV5_SIZE_MB,
        },
        stage1OcrRecognizer: {
          hfRepo: "PaddlePaddle/PP-OCRv5_mobile_rec_onnx",
          license: "Apache-2.0",
          runtime: "ONNX Runtime Web 1.21.0 (CPU WASM)",
        },
        stage2ChartVlm: {
          hfRepo: "onnx-community/Qwen3.5-0.8B-ONNX",
          license: "Apache-2.0",
          runtime: "Transformers.js 4.3.2 (WebGPU q4f16/q4)",
          sizeMBQ4F16: QWEN35_SIZE_MB_Q4F16,
          sizeMBQ4: QWEN35_SIZE_MB_Q4,
        },
      },
      telemetry: diagnostics || {},
    },
    null,
    2,
  );
}
