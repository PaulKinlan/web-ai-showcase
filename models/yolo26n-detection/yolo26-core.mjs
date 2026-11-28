// Pure, browser-free domain logic for Ultralytics YOLO26 Nano (yolo26n-detection).
// Covers model metadata, verified media/assets presets, box clamping (for out-of-bounds
// YolosForObjectDetection predictions like xmin < 0), lightweight same-class IoU dedup,
// COCO class histograms, batch inventory aggregation, tripwire rect/polygon intersection,
// mask analytics (for YOLO26n -> EdgeTAM multi-model), and formula-safe CSV/JSON exports.

export const SLUG = "yolo26n-detection";
export const UPSTREAM_MODEL = "Ultralytics/YOLO26";
export const ONNX_REPO = "onnx-community/yolo26n-ONNX";
export const EDGETAM_UPSTREAM = "facebook/EdgeTAM";
export const EDGETAM_ONNX_REPO = "onnx-community/EdgeTAM-ONNX";

export const TASK = "object-detection";
export const FAMILY = "yolo26";
export const ARCHITECTURE = "YolosForObjectDetection";
export const MODEL_TYPE = "yolos";
export const LICENSE_NAME = "AGPL-3.0";
export const EDGETAM_LICENSE = "Apache-2.0";

export const INPUT_SIZE = 640;
export const NUM_QUERIES = 300;
export const NUM_CLASSES = 80;

export const DEVICE = "wasm";
export const DTYPE = "q8";
export const Q8_SIZE_MB = 2.85;
export const Q8_BYTES = 2851929;
export const FP16_SIZE_MB = 4.98;
export const FP16_BYTES = 4981250;
export const FP32_SIZE_MB = 9.89;
export const FP32_BYTES = 9890454;

export const EDGETAM_WEBGPU_SIZE_MB = 20.59;
export const EDGETAM_WASM_SIZE_MB = 31.08;

export const DETECTION_FLOOR = 0.15;
export const DEFAULT_THRESHOLD = 0.35;
export const DEFAULT_DEDUP_IOU = 0.65;

export const DTYPE_OPTIONS = Object.freeze([
  Object.freeze({
    id: "q8",
    label: "q8 INT8 (2.85 MB · Recommended)",
    sizeMB: Q8_SIZE_MB,
    bytes: Q8_BYTES,
    file: "onnx/model_quantized.onnx",
  }),
  Object.freeze({
    id: "fp16",
    label: "fp16 Half (4.98 MB)",
    sizeMB: FP16_SIZE_MB,
    bytes: FP16_BYTES,
    file: "onnx/model_fp16.onnx",
  }),
  Object.freeze({
    id: "fp32",
    label: "fp32 Full (9.89 MB)",
    sizeMB: FP32_SIZE_MB,
    bytes: FP32_BYTES,
    file: "onnx/model.onnx",
  }),
]);

export function getDtypeOption(dtype) {
  const key = String(dtype || DTYPE).toLowerCase();
  return DTYPE_OPTIONS.find((opt) => opt.id === key) || DTYPE_OPTIONS[0];
}

// Verified rights-safe photos from media/manifest.json (exact paths, dims, alt, credits).
export const PRESET_IMAGES = Object.freeze([
  Object.freeze({
    id: "obj-cat",
    label: "Cat on Sofa",
    repoPath: "media/assets/obj-cat.jpg",
    alt: "A black-and-white domestic cat sitting",
    width: 1200,
    height: 1600,
    creator: "Smirkybec",
    license: "CC BY-SA 4.0",
    defaultZone: Object.freeze({ x1: 0.12, y1: 0.12, x2: 0.88, y2: 0.90 }),
  }),
  Object.freeze({
    id: "food-pizza",
    label: "Pizza Plate",
    repoPath: "media/assets/food-pizza.jpg",
    alt: "A pizza on a round plate with a fork",
    width: 1280,
    height: 960,
    creator: "JIP",
    license: "CC BY-SA 4.0",
    defaultZone: Object.freeze({ x1: 0.14, y1: 0.15, x2: 0.86, y2: 0.88 }),
  }),
  Object.freeze({
    id: "city-street",
    label: "Evora Street",
    repoPath: "media/assets/city-street.jpg",
    alt: "Narrow historic street scene in Evora with pedestrians and parked cars",
    width: 1063,
    height: 1600,
    creator: "Ken & Nyetta",
    license: "CC BY 2.0",
    defaultZone: Object.freeze({ x1: 0.20, y1: 0.45, x2: 0.82, y2: 0.94 }),
  }),
  Object.freeze({
    id: "dog-outdoor",
    label: "Dog on Grass",
    repoPath: "media/assets/dog-outdoor.jpg",
    alt: "Portrait of a dog standing on the grass with a wire fence behind",
    width: 1275,
    height: 978,
    creator: "Collins, Tudor Washington, 1898-1970, photographer",
    license: "CC BY 4.0",
    defaultZone: Object.freeze({ x1: 0.22, y1: 0.14, x2: 0.82, y2: 0.92 }),
  }),
  Object.freeze({
    id: "bicycle-object",
    label: "Mountain Bike",
    repoPath: "media/assets/bicycle-object.jpg",
    alt: "A mountain bike leaning against a wall in the Port of Mainz, Germany",
    width: 1600,
    height: 1200,
    creator: "Ingolfson",
    license: "Public domain",
    defaultZone: Object.freeze({ x1: 0.15, y1: 0.20, x2: 0.85, y2: 0.90 }),
  }),
  Object.freeze({
    id: "market-crowd",
    label: "Market Stalls",
    repoPath: "media/assets/market-crowd.jpg",
    alt: "Busy outdoor market stalls with overlapping people and umbrellas",
    width: 1600,
    height: 1213,
    creator: "Francisco Anzola",
    license: "CC BY 3.0",
    defaultZone: Object.freeze({ x1: 0.25, y1: 0.35, x2: 0.78, y2: 0.88 }),
  }),
  Object.freeze({
    id: "people-group-hike",
    label: "Group Hike",
    repoPath: "media/assets/people-group-hike.jpg",
    alt: "A group of friends walking on a casual hike",
    width: 1280,
    height: 853,
    creator: "Altitonantis",
    license: "CC0",
    defaultZone: Object.freeze({ x1: 0.18, y1: 0.22, x2: 0.82, y2: 0.88 }),
  }),
  Object.freeze({
    id: "obj-room",
    label: "Bedroom",
    repoPath: "media/assets/obj-room.jpg",
    alt: "A furnished bedroom interior",
    width: 1280,
    height: 854,
    creator: "Sgerbic",
    license: "CC BY-SA 4.0",
    defaultZone: Object.freeze({ x1: 0.10, y1: 0.30, x2: 0.90, y2: 0.92 }),
  }),
]);

// High-contrast RGB tuples for bounding boxes & instance overlays (zero raw hex).
export const CLASS_PALETTE = Object.freeze([
  Object.freeze([63, 53, 232]),
  Object.freeze([14, 122, 95]),
  Object.freeze([196, 86, 18]),
  Object.freeze([156, 39, 134]),
  Object.freeze([24, 114, 178]),
  Object.freeze([180, 35, 24]),
  Object.freeze([122, 92, 12]),
  Object.freeze([38, 128, 62]),
  Object.freeze([111, 66, 193]),
  Object.freeze([194, 58, 92]),
  Object.freeze([22, 132, 148]),
  Object.freeze([142, 74, 34]),
]);

export function colorRgbForLabel(label) {
  const s = String(label || "object");
  let hash = 2166136261;
  for (let i = 0; i < s.length; i++) {
    hash ^= s.charCodeAt(i);
    hash = Math.imul(hash, 16777619);
  }
  return CLASS_PALETTE[Math.abs(hash) % CLASS_PALETTE.length];
}

export function rgbToCss(rgb, alpha = 1) {
  const [r, g, b] = Array.isArray(rgb) ? rgb : CLASS_PALETTE[0];
  if (alpha >= 1) return `rgb(${r}, ${g}, ${b})`;
  const a = Math.max(0, Math.min(1, Number(alpha) || 0));
  return `rgba(${r}, ${g}, ${b}, ${a.toFixed(3)})`;
}

// ── Image Dimension Guards & White-Flatten Prep ──────────────────────────────

export function validateImageDimensions(width, height) {
  const w = Number(width);
  const h = Number(height);
  if (!Number.isFinite(w) || !Number.isFinite(h) || w <= 0 || h <= 0) {
    return {
      ok: false,
      width: 0,
      height: 0,
      error: "Image has invalid 0×0 dimensions and cannot be processed.",
    };
  }
  return { ok: true, width: Math.round(w), height: Math.round(h), error: null };
}

export function computeBoundedDimensions(width, height, maxEdge = INPUT_SIZE) {
  const check = validateImageDimensions(width, height);
  if (!check.ok) return { width: 0, height: 0, scale: 0 };
  const limit = Math.max(32, Number(maxEdge) || INPUT_SIZE);
  const longest = Math.max(check.width, check.height);
  if (longest <= limit) {
    return { width: check.width, height: check.height, scale: 1 };
  }
  const scale = limit / longest;
  return {
    width: Math.max(1, Math.round(check.width * scale)),
    height: Math.max(1, Math.round(check.height * scale)),
    scale,
  };
}

/** Flatten RGBA pixel data onto a solid white background into packed RGB Uint8ClampedArray. */
export function flattenRgbaToWhiteRgb(rgba, width, height) {
  const check = validateImageDimensions(width, height);
  if (!check.ok) throw new Error(check.error);
  const count = check.width * check.height;
  if (!rgba || rgba.length < count * 4) {
    throw new Error(`RGBA buffer too small (${rgba?.length ?? 0} < ${count * 4}).`);
  }
  const rgb = new Uint8ClampedArray(count * 3);
  for (let i = 0; i < count; i++) {
    const si = i * 4;
    const di = i * 3;
    const alpha = rgba[si + 3];
    if (alpha === 255) {
      rgb[di] = rgba[si];
      rgb[di + 1] = rgba[si + 1];
      rgb[di + 2] = rgba[si + 2];
    } else if (alpha === 0) {
      rgb[di] = 255;
      rgb[di + 1] = 255;
      rgb[di + 2] = 255;
    } else {
      const a = alpha / 255;
      const inv = 1 - a;
      rgb[di] = Math.round(rgba[si] * a + 255 * inv);
      rgb[di + 1] = Math.round(rgba[si + 1] * a + 255 * inv);
      rgb[di + 2] = Math.round(rgba[si + 2] * a + 255 * inv);
    }
  }
  return rgb;
}

// ── YOLO26n Box Clamping & Same-Class IoU Dedup ──────────────────────────────

/**
 * Clamp raw YolosForObjectDetection pixel coordinates to [0, width] / [0, height].
 * Wide detections (e.g. "bed" on obj-cat.jpg) can emit negative coords like xmin: -24.
 */
export function clampBox(rawBox, width, height) {
  const check = validateImageDimensions(width, height);
  if (!check.ok || !rawBox || typeof rawBox !== "object") return null;

  const rx1 = Number(rawBox.xmin);
  const ry1 = Number(rawBox.ymin);
  const rx2 = Number(rawBox.xmax);
  const ry2 = Number(rawBox.ymax);
  if (![rx1, ry1, rx2, ry2].every(Number.isFinite)) return null;

  const rawMinX = Math.min(rx1, rx2);
  const rawMaxX = Math.max(rx1, rx2);
  const rawMinY = Math.min(ry1, ry2);
  const rawMaxY = Math.max(ry1, ry2);

  const xmin = Math.max(0, Math.min(check.width, rawMinX));
  const xmax = Math.max(0, Math.min(check.width, rawMaxX));
  const ymin = Math.max(0, Math.min(check.height, rawMinY));
  const ymax = Math.max(0, Math.min(check.height, rawMaxY));

  const w = xmax - xmin;
  const h = ymax - ymin;
  if (w < 1 || h < 1) return null;

  const wasClamped =
    rawMinX < 0 || rawMinY < 0 || rawMaxX > check.width || rawMaxY > check.height;

  return {
    box: {
      xmin: Math.round(xmin),
      ymin: Math.round(ymin),
      xmax: Math.round(xmax),
      ymax: Math.round(ymax),
    },
    rawBox: {
      xmin: Math.round(rawMinX),
      ymin: Math.round(rawMinY),
      xmax: Math.round(rawMaxX),
      ymax: Math.round(rawMaxY),
    },
    normBox: [
      xmin / check.width,
      ymin / check.height,
      xmax / check.width,
      ymax / check.height,
    ],
    width: Math.round(w),
    height: Math.round(h),
    area: Math.round(w * h),
    wasClamped,
  };
}

export function computeBoxIoU(a, b) {
  if (!a || !b) return 0;
  const ix1 = Math.max(a.xmin, b.xmin);
  const iy1 = Math.max(a.ymin, b.ymin);
  const ix2 = Math.min(a.xmax, b.xmax);
  const iy2 = Math.min(a.ymax, b.ymax);
  const iw = Math.max(0, ix2 - ix1);
  const ih = Math.max(0, iy2 - iy1);
  const inter = iw * ih;
  if (inter <= 0) return 0;
  const areaA = Math.max(0, a.xmax - a.xmin) * Math.max(0, a.ymax - a.ymin);
  const areaB = Math.max(0, b.xmax - b.xmin) * Math.max(0, b.ymax - b.ymin);
  const union = areaA + areaB - inter;
  return union > 0 ? inter / union : 0;
}

/**
 * Lightweight same-class IoU suppression (default IoU > 0.65) for occasional duplicate
 * overlapping boxes emitted by YolosForObjectDetection (especially on fp16).
 */
export function dedupSameClassDetections(detections, { iouThreshold = DEFAULT_DEDUP_IOU } = {}) {
  const list = Array.isArray(detections) ? [...detections] : [];
  list.sort((a, b) => (b.score || 0) - (a.score || 0));
  const thresh = Math.max(0.1, Math.min(1, Number(iouThreshold) || DEFAULT_DEDUP_IOU));

  const kept = [];
  const suppressed = [];
  for (const det of list) {
    let duplicateOf = null;
    for (const prev of kept) {
      if (prev.label === det.label) {
        const iou = computeBoxIoU(prev.box, det.box);
        if (iou > thresh) {
          duplicateOf = { label: prev.label, score: prev.score, iou };
          break;
        }
      }
    }
    if (duplicateOf) {
      suppressed.push({ ...det, duplicateOf });
    } else {
      kept.push(det);
    }
  }
  return { kept, suppressed };
}

/**
 * Full YOLO26n post-processing pipeline: clamp every box to [0, width] / [0, height],
 * filter by confidence threshold & optional class allowlist, and apply optional same-class
 * IoU dedup.
 */
export function postProcessDetections(
  rawDetections,
  width,
  height,
  {
    threshold = DEFAULT_THRESHOLD,
    dedupIou = DEFAULT_DEDUP_IOU,
    enableDedup = true,
    allowedClasses = null,
    maxDetections = null,
  } = {},
) {
  const raw = Array.isArray(rawDetections) ? rawDetections : [];
  const minScore = Math.max(0, Math.min(1, Number(threshold) || 0));
  const allowSet =
    allowedClasses && allowedClasses.size > 0
      ? allowedClasses
      : Array.isArray(allowedClasses) && allowedClasses.length > 0
        ? new Set(allowedClasses)
        : null;

  let clampedCount = 0;
  const clampedAll = [];
  for (const d of raw) {
    const score = Number(d?.score);
    if (!Number.isFinite(score)) continue;
    const clamped = clampBox(d?.box, width, height);
    if (!clamped) continue;
    if (clamped.wasClamped) clampedCount += 1;
    const label = String(d?.label ?? "unknown");
    clampedAll.push({
      label,
      score,
      box: clamped.box,
      rawBox: clamped.rawBox,
      normBox: clamped.normBox,
      width: clamped.width,
      height: clamped.height,
      area: clamped.area,
      wasClamped: clamped.wasClamped,
      rgb: colorRgbForLabel(label),
    });
  }

  const aboveThreshold = clampedAll
    .filter((d) => d.score >= minScore && (!allowSet || allowSet.has(d.label)))
    .sort((a, b) => b.score - a.score);

  const clampedAboveThreshold = aboveThreshold.filter((d) => d.wasClamped).length;

  const cap = Number.isFinite(Number(maxDetections)) && Number(maxDetections) > 0
    ? Math.floor(Number(maxDetections))
    : null;

  if (!enableDedup) {
    const capped = cap ? aboveThreshold.slice(0, cap) : aboveThreshold;
    return {
      detections: capped,
      suppressed: [],
      rawCount: raw.length,
      clampedCount,
      clampedAboveThreshold,
      aboveThresholdCount: aboveThreshold.length,
    };
  }

  const { kept, suppressed } = dedupSameClassDetections(aboveThreshold, {
    iouThreshold: dedupIou,
  });

  return {
    detections: cap ? kept.slice(0, cap) : kept,
    suppressed,
    rawCount: raw.length,
    clampedCount,
    clampedAboveThreshold,
    aboveThresholdCount: aboveThreshold.length,
  };
}

// ── COCO Class Histogram & Batch Inventory Aggregation ───────────────────────

export function aggregateClassCounts(detections) {
  const map = new Map();
  for (const d of Array.isArray(detections) ? detections : []) {
    const label = String(d?.label ?? "unknown");
    const score = Number(d?.score) || 0;
    const entry = map.get(label) || {
      label,
      count: 0,
      maxScore: 0,
      sumScore: 0,
      rgb: colorRgbForLabel(label),
    };
    entry.count += 1;
    if (score > entry.maxScore) entry.maxScore = score;
    entry.sumScore += score;
    map.set(label, entry);
  }
  return [...map.values()]
    .map((e) => ({
      label: e.label,
      count: e.count,
      maxScore: e.maxScore,
      avgScore: e.count > 0 ? e.sumScore / e.count : 0,
      rgb: e.rgb,
    }))
    .sort((a, b) => b.count - a.count || b.maxScore - a.maxScore || a.label.localeCompare(b.label));
}

export function aggregateBatchInventory(photoResults) {
  const photos = Array.isArray(photoResults) ? photoResults : [];
  const allDetections = [];
  const photoRows = [];

  for (const p of photos) {
    const dets = Array.isArray(p?.detections) ? p.detections : [];
    for (const d of dets) allDetections.push(d);
    const counts = aggregateClassCounts(dets);
    photoRows.push({
      id: String(p?.id || ""),
      name: String(p?.name || "Photo"),
      width: Number(p?.width) || 0,
      height: Number(p?.height) || 0,
      ms: Number(p?.ms) || 0,
      objectCount: dets.length,
      distinctClasses: counts.length,
      clampedCount: dets.filter((d) => d.wasClamped).length,
      topClasses: counts.map((c) => `${c.label} (${c.count})`).join("; ") || "None",
      topConfidence: dets.length > 0 ? Math.max(...dets.map((d) => d.score || 0)) : 0,
    });
  }

  const classSummary = aggregateClassCounts(allDetections);
  return {
    totalPhotos: photos.length,
    totalDetections: allDetections.length,
    uniqueClasses: classSummary.length,
    classSummary,
    photoRows,
  };
}

// ── Tripwire Zone / Polygon Intersection Logic ───────────────────────────────

export const ZONE_PRESETS = Object.freeze([
  Object.freeze({
    id: "center",
    label: "Center Zone",
    type: "rect",
    x1: 0.22,
    y1: 0.20,
    x2: 0.78,
    y2: 0.82,
  }),
  Object.freeze({
    id: "left-entry",
    label: "Left Entryway",
    type: "rect",
    x1: 0.04,
    y1: 0.14,
    x2: 0.46,
    y2: 0.90,
  }),
  Object.freeze({
    id: "lower-walkway",
    label: "Lower Walkway",
    type: "rect",
    x1: 0.08,
    y1: 0.48,
    x2: 0.92,
    y2: 0.95,
  }),
  Object.freeze({
    id: "diamond-poly",
    label: "Diamond Polygon",
    type: "polygon",
    points: Object.freeze([
      Object.freeze({ x: 0.50, y: 0.14 }),
      Object.freeze({ x: 0.86, y: 0.50 }),
      Object.freeze({ x: 0.50, y: 0.86 }),
      Object.freeze({ x: 0.14, y: 0.50 }),
    ]),
  }),
]);

export function normalizeZoneRect(rect, { minSpan = 0.04 } = {}) {
  if (!rect || typeof rect !== "object") return null;
  const x1 = Number(rect.x1);
  const y1 = Number(rect.y1);
  const x2 = Number(rect.x2);
  const y2 = Number(rect.y2);
  if (![x1, y1, x2, y2].every(Number.isFinite)) return null;
  const cx1 = Math.max(0, Math.min(1, Math.min(x1, x2)));
  const cy1 = Math.max(0, Math.min(1, Math.min(y1, y2)));
  const cx2 = Math.max(0, Math.min(1, Math.max(x1, x2)));
  const cy2 = Math.max(0, Math.min(1, Math.max(y1, y2)));
  if (cx2 - cx1 < minSpan || cy2 - cy1 < minSpan) return null;
  return { type: "rect", x1: cx1, y1: cy1, x2: cx2, y2: cy2 };
}

export function pointInPolygon(pt, polygon) {
  if (!pt || !Array.isArray(polygon) || polygon.length < 3) return false;
  let inside = false;
  const px = pt.x;
  const py = pt.y;
  for (let i = 0, j = polygon.length - 1; i < polygon.length; j = i++) {
    const xi = polygon[i].x;
    const yi = polygon[i].y;
    const xj = polygon[j].x;
    const yj = polygon[j].y;
    const intersects = yi > py !== yj > py && px < ((xj - xi) * (py - yi)) / (yj - yi) + xi;
    if (intersects) inside = !inside;
  }
  return inside;
}

function segmentsIntersect(a1, a2, b1, b2) {
  const ccw = (p1, p2, p3) => (p3.y - p1.y) * (p2.x - p1.x) > (p2.y - p1.y) * (p3.x - p1.x);
  return ccw(a1, b1, b2) !== ccw(a2, b1, b2) && ccw(a1, a2, b1) !== ccw(a1, a2, b2);
}

export function boxIntersectsRect(normBox, rect) {
  if (!Array.isArray(normBox) || normBox.length !== 4 || !rect) {
    return { intersects: false, centroidInside: false, overlapRatio: 0 };
  }
  const [bx1, by1, bx2, by2] = normBox;
  const cx = (bx1 + bx2) / 2;
  const cy = (by1 + by2) / 2;
  const centroidInside = cx >= rect.x1 && cx <= rect.x2 && cy >= rect.y1 && cy <= rect.y2;

  const ix1 = Math.max(bx1, rect.x1);
  const iy1 = Math.max(by1, rect.y1);
  const ix2 = Math.min(bx2, rect.x2);
  const iy2 = Math.min(by2, rect.y2);
  const iw = Math.max(0, ix2 - ix1);
  const ih = Math.max(0, iy2 - iy1);
  const inter = iw * ih;
  const boxArea = Math.max(1e-9, (bx2 - bx1) * (by2 - by1));
  const overlapRatio = inter / boxArea;

  return {
    intersects: inter > 0,
    centroidInside,
    overlapRatio,
  };
}

export function boxIntersectsPolygon(normBox, points) {
  if (!Array.isArray(normBox) || normBox.length !== 4 || !Array.isArray(points) || points.length < 3) {
    return { intersects: false, centroidInside: false, overlapRatio: 0 };
  }
  const [bx1, by1, bx2, by2] = normBox;
  const centroid = { x: (bx1 + bx2) / 2, y: (by1 + by2) / 2 };
  const centroidInside = pointInPolygon(centroid, points);

  const corners = [
    { x: bx1, y: by1 },
    { x: bx2, y: by1 },
    { x: bx2, y: by2 },
    { x: bx1, y: by2 },
  ];

  // Sample 5x5 grid inside the box to estimate fractional area inside the polygon.
  let insideSamples = 0;
  const gridN = 5;
  for (let gx = 0; gx < gridN; gx++) {
    for (let gy = 0; gy < gridN; gy++) {
      const sx = bx1 + ((gx + 0.5) / gridN) * (bx2 - bx1);
      const sy = by1 + ((gy + 0.5) / gridN) * (by2 - by1);
      if (pointInPolygon({ x: sx, y: sy }, points)) insideSamples += 1;
    }
  }
  const overlapRatio = insideSamples / (gridN * gridN);

  if (centroidInside || insideSamples > 0) {
    return { intersects: true, centroidInside, overlapRatio };
  }

  for (const c of corners) {
    if (pointInPolygon(c, points)) {
      return { intersects: true, centroidInside: false, overlapRatio: Math.max(overlapRatio, 0.04) };
    }
  }

  for (const v of points) {
    if (v.x >= bx1 && v.x <= bx2 && v.y >= by1 && v.y <= by2) {
      return { intersects: true, centroidInside: false, overlapRatio: Math.max(overlapRatio, 0.04) };
    }
  }

  const boxEdges = [
    [corners[0], corners[1]],
    [corners[1], corners[2]],
    [corners[2], corners[3]],
    [corners[3], corners[0]],
  ];
  for (let i = 0; i < points.length; i++) {
    const p1 = points[i];
    const p2 = points[(i + 1) % points.length];
    for (const [e1, e2] of boxEdges) {
      if (segmentsIntersect(p1, p2, e1, e2)) {
        return { intersects: true, centroidInside: false, overlapRatio: Math.max(overlapRatio, 0.04) };
      }
    }
  }

  return { intersects: false, centroidInside: false, overlapRatio: 0 };
}

/**
 * Evaluate which COCO detections enter a monitored tripwire zone (rect or polygon).
 */
export function evaluateTripwireZone(
  detections,
  zone,
  { triggerMode = "overlap", minOverlap = 0.05, watchClasses = null } = {},
) {
  const list = Array.isArray(detections) ? detections : [];
  const allowSet =
    watchClasses && watchClasses.size > 0
      ? watchClasses
      : Array.isArray(watchClasses) && watchClasses.length > 0
        ? new Set(watchClasses)
        : null;

  const hits = [];
  const outside = [];
  const minRatio = Math.max(0, Math.min(1, Number(minOverlap) || 0));

  for (const det of list) {
    const geom =
      zone?.type === "polygon"
        ? boxIntersectsPolygon(det.normBox, zone.points)
        : boxIntersectsRect(det.normBox, zone);

    const classMatch = !allowSet || allowSet.has(det.label);
    const zoneMatch =
      triggerMode === "centroid"
        ? geom.centroidInside
        : geom.intersects && geom.overlapRatio >= minRatio;

    const enriched = {
      ...det,
      inZone: classMatch && zoneMatch,
      centroidInside: geom.centroidInside,
      overlapRatio: geom.overlapRatio,
    };

    if (enriched.inZone) hits.push(enriched);
    else outside.push(enriched);
  }

  return {
    triggered: hits.length > 0,
    hits,
    outside,
    totalCount: list.length,
    hitCount: hits.length,
    summary: hits.length > 0 ? aggregateClassCounts(hits) : [],
  };
}

// ── Mask Metrics Helper (for YOLO26n -> EdgeTAM Multi-Model) ─────────────────

export function computeMaskMetrics(plane, width, height) {
  const check = validateImageDimensions(width, height);
  if (!check.ok || !plane || plane.length < check.width * check.height) {
    return { areaPx: 0, totalPx: 0, coveragePct: 0, bboxPx: null };
  }
  const w = check.width;
  const h = check.height;
  const totalPx = w * h;
  let areaPx = 0;
  let minX = w;
  let minY = h;
  let maxX = -1;
  let maxY = -1;

  for (let y = 0; y < h; y++) {
    const rowOff = y * w;
    for (let x = 0; x < w; x++) {
      if (plane[rowOff + x]) {
        areaPx += 1;
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
    }
  }

  return {
    areaPx,
    totalPx,
    coveragePct: totalPx > 0 ? (areaPx / totalPx) * 100 : 0,
    bboxPx:
      areaPx > 0
        ? {
            x1: minX,
            y1: minY,
            x2: maxX + 1,
            y2: maxY + 1,
            w: maxX - minX + 1,
            h: maxY - minY + 1,
          }
        : null,
  };
}

// ── Formula-Safe RFC 4180 CSV & JSON Exporters ───────────────────────────────

const FORMULA_TRIGGER_RE = /^[\t\r\n ]*[=+\-@]|^[\t\r\n]/;

export function escapeCsvCell(value) {
  let s = value == null ? "" : String(value);
  if (FORMULA_TRIGGER_RE.test(s)) {
    s = `'${s}`;
  }
  if (/[",\r\n]/.test(s)) {
    return `"${s.replace(/"/g, '""')}"`;
  }
  return s;
}

export function formatExportCsv(rows, columns) {
  const cols = Array.isArray(columns) ? columns : [];
  const lines = [cols.map(escapeCsvCell).join(",")];
  for (const row of Array.isArray(rows) ? rows : []) {
    lines.push(cols.map((c) => escapeCsvCell(row?.[c])).join(","));
  }
  return `${lines.join("\r\n")}\r\n`;
}

export function formatExportJson(payload = {}) {
  return JSON.stringify(
    {
      model: "yolo26n-detection",
      upstreamModel: UPSTREAM_MODEL,
      onnxRepo: ONNX_REPO,
      license: LICENSE_NAME,
      exportedAt: new Date().toISOString(),
      ...payload,
    },
    null,
    2,
  );
}
