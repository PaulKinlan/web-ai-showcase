// Pure, browser-free computer-vision helpers & metadata for Roboflow RF-DETR Nano
// (/models/rf-detr-nano/). Zero DOM / Worker / Web API dependencies so every box clamp,
// filter, IoU matcher, coverage sweep, hit-test, and COCO/YOLO/CSV exporter is unit-testable.

export const UPSTREAM_MODEL = "roboflow/rf-detr";
export const ONNX_REPO = "onnx-community/rfdetr_nano-ONNX";
export const DETR_REPO = "Xenova/detr-resnet-50";
export const TASK = "object-detection";
export const ARCHITECTURE = "RFDetrForObjectDetection";
export const LICENSE = "Apache-2.0";
export const DEVICE = "wasm";
export const DTYPE = "q8";
export const SIZE_MB = 28.8;
export const DETR_SIZE_MB = 43.1;
export const INPUT_SIZE = 384;
export const DETECTION_FLOOR = 0.15;
export const DEFAULT_THRESHOLD = 0.45;
export const COCO_CLASS_COUNT = 80;

/**
 * Exact 80 COCO detection categories from onnx-community/rfdetr_nano-ONNX config.json
 * ordered by canonical COCO category ID (1..90).
 */
export const COCO_LABELS = [
  "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
  "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog",
  "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
  "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
  "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
  "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich",
  "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
  "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote",
  "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book",
  "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
];

/** Curated rights-cleared, provenance-ledgered sample photographs from media/assets/. */
export const SAMPLE_PHOTOS = [
  {
    id: "obj-cat",
    label: "Domestic Cat",
    path: "media/assets/obj-cat.jpg",
    width: 1200,
    height: 1600,
    alt: "A black-and-white domestic cat sitting upright on a textured sofa indoors",
    creator: "Smirkybec",
    license: "CC BY-SA 4.0",
    caption: "Portrait pet & furniture scene (1200×1600)",
  },
  {
    id: "food-pizza",
    label: "Pizza on Plate",
    path: "media/assets/food-pizza.jpg",
    width: 1280,
    height: 960,
    alt: "A cooked round pizza served on a white ceramic plate beside a metal fork",
    creator: "JIP",
    license: "CC BY-SA 4.0",
    caption: "Tabletop food & utensil scene (1280×960)",
  },
  {
    id: "people-marathon",
    label: "Marathon Runners",
    path: "media/assets/people-marathon.jpg",
    width: 1280,
    height: 855,
    alt: "Several elite women runners competing side by side in the London Marathon",
    creator: "JULIAN MASON",
    license: "CC BY 2.0",
    caption: "Multi-person motion scene (1280×855)",
  },
  {
    id: "bicycle-object",
    label: "Mountain Bike",
    path: "media/assets/bicycle-object.jpg",
    width: 1600,
    height: 1200,
    alt: "A dark mountain bicycle leaning against a stone wall beside light snow",
    creator: "Ingolfson",
    license: "Public domain",
    caption: "Thin-structured vehicle object (1600×1200)",
  },
  {
    id: "market-crowd",
    label: "Market Stalls",
    path: "media/assets/market-crowd.jpg",
    width: 1600,
    height: 1213,
    alt: "Crowded outdoor riverside market stalls with shoppers, umbrellas, and vehicles",
    creator: "Francisco Anzola",
    license: "CC BY 3.0",
    caption: "Dense crowd & overlapping objects (1600×1213)",
  },
  {
    id: "dog-outdoor",
    label: "Dog on Grass",
    path: "media/assets/dog-outdoor.jpg",
    width: 1275,
    height: 978,
    alt: "A dog standing on grass outdoors in front of a wire fence",
    creator: "Collins, Tudor Washington",
    license: "CC BY 4.0",
    caption: "Outdoor single-animal subject (1275×978)",
  },
  {
    id: "obj-room",
    label: "Bedroom Interior",
    path: "media/assets/obj-room.jpg",
    width: 1280,
    height: 854,
    alt: "A furnished historic bedroom interior with a wooden bed headboard and chairs",
    creator: "Sgerbic",
    license: "CC BY-SA 4.0",
    caption: "Indoor furniture layout (1280×854)",
  },
  {
    id: "city-street",
    label: "Évora Street",
    path: "media/assets/city-street.jpg",
    width: 1063,
    height: 1600,
    alt: "Narrow sunlit cobblestone street lined with whitewashed buildings and parked cars in Évora",
    creator: "Ken & Nyetta",
    license: "CC BY 2.0",
    caption: "Portrait urban street scene (1063×1600)",
  },
];

/**
 * Clamp a detection bounding box cleanly into [0, width] x [0, height].
 * Wide background predictions from RF-DETR Nano can slightly exceed image bounds
 * (for example xmin: -10); clamping prevents out-of-frame rendering, invalid crops,
 * and negative YOLO/COCO coordinates.
 */
export function clampBox(box, width, height) {
  const maxW = Math.max(0, Number(width) || 0);
  const maxH = Math.max(0, Number(height) || 0);
  const rawX1 = Number(box?.xmin);
  const rawY1 = Number(box?.ymin);
  const rawX2 = Number(box?.xmax);
  const rawY2 = Number(box?.ymax);

  const safeX1 = Number.isFinite(rawX1) ? rawX1 : 0;
  const safeY1 = Number.isFinite(rawY1) ? rawY1 : 0;
  const safeX2 = Number.isFinite(rawX2) ? rawX2 : 0;
  const safeY2 = Number.isFinite(rawY2) ? rawY2 : 0;

  const loX = Math.min(safeX1, safeX2);
  const hiX = Math.max(safeX1, safeX2);
  const loY = Math.min(safeY1, safeY2);
  const hiY = Math.max(safeY1, safeY2);

  const xmin = maxW > 0 ? Math.min(maxW, Math.max(0, loX)) : Math.max(0, loX);
  const xmax = maxW > 0 ? Math.min(maxW, Math.max(xmin, hiX)) : Math.max(xmin, hiX);
  const ymin = maxH > 0 ? Math.min(maxH, Math.max(0, loY)) : Math.max(0, loY);
  const ymax = maxH > 0 ? Math.min(maxH, Math.max(ymin, hiY)) : Math.max(ymin, hiY);

  const boxWidth = Math.max(0, xmax - xmin);
  const boxHeight = Math.max(0, ymax - ymin);
  const wasClamped =
    loX < 0 ||
    loY < 0 ||
    (maxW > 0 && hiX > maxW) ||
    (maxH > 0 && hiY > maxH);

  return {
    xmin,
    ymin,
    xmax,
    ymax,
    width: boxWidth,
    height: boxHeight,
    area: boxWidth * boxHeight,
    wasClamped,
  };
}

/**
 * Normalize raw pipeline detections: assign stable ids, clamp boxes when image dimensions
 * are known, preserve rawBox for diagnostic inspection, and sort by confidence descending.
 */
export function normalizeDetections(raw, width = null, height = null) {
  if (!Array.isArray(raw) || raw.length === 0) return [];
  const hasDims = Number(width) > 0 && Number(height) > 0;
  const w = hasDims ? Number(width) : 0;
  const h = hasDims ? Number(height) : 0;

  const normalized = [];
  for (const d of raw) {
    if (!d || typeof d !== "object" || !d.box) continue;
    const score = Number(d.score);
    if (!Number.isFinite(score)) continue;
    const label = String(d.label ?? "unknown").trim() || "unknown";
    const rawX1 = Number(d.box.xmin);
    const rawY1 = Number(d.box.ymin);
    const rawX2 = Number(d.box.xmax);
    const rawY2 = Number(d.box.ymax);
    const rawBox = {
      xmin: Number.isFinite(rawX1) ? rawX1 : 0,
      ymin: Number.isFinite(rawY1) ? rawY1 : 0,
      xmax: Number.isFinite(rawX2) ? rawX2 : 0,
      ymax: Number.isFinite(rawY2) ? rawY2 : 0,
    };
    const clamped = hasDims
      ? clampBox(rawBox, w, h)
      : {
          xmin: Math.min(rawBox.xmin, rawBox.xmax),
          ymin: Math.min(rawBox.ymin, rawBox.ymax),
          xmax: Math.max(rawBox.xmin, rawBox.xmax),
          ymax: Math.max(rawBox.ymin, rawBox.ymax),
          width: Math.abs(rawBox.xmax - rawBox.xmin),
          height: Math.abs(rawBox.ymax - rawBox.ymin),
          area: Math.abs(rawBox.xmax - rawBox.xmin) * Math.abs(rawBox.ymax - rawBox.ymin),
          wasClamped: false,
        };
    normalized.push({
      label,
      score,
      box: {
        xmin: clamped.xmin,
        ymin: clamped.ymin,
        xmax: clamped.xmax,
        ymax: clamped.ymax,
      },
      rawBox,
      width: clamped.width,
      height: clamped.height,
      area: clamped.area,
      wasClamped: clamped.wasClamped,
    });
  }

  normalized.sort((a, b) => b.score - a.score || b.area - a.area || a.label.localeCompare(b.label));
  return normalized.map((det, idx) => ({
    id: `det-${idx}`,
    index: idx,
    ...det,
  }));
}

/**
 * Filter normalized or raw detections by confidence threshold and optional class filter.
 * When width and height are supplied, every returned box is guaranteed clamped to [0, W] x [0, H].
 */
export function filterDetections(raw, { threshold = DEFAULT_THRESHOLD, classFilter = null, width = null, height = null } = {}) {
  if (!Array.isArray(raw) || raw.length === 0) return [];
  const thr = Number.isFinite(Number(threshold)) ? Number(threshold) : DEFAULT_THRESHOLD;
  let allowedSet = null;
  if (typeof classFilter === "string" && classFilter.trim() && classFilter.trim().toLowerCase() !== "all") {
    allowedSet = new Set([classFilter.trim().toLowerCase()]);
  } else if (classFilter instanceof Set && classFilter.size > 0) {
    allowedSet = new Set([...classFilter].map((c) => String(c).trim().toLowerCase()).filter(Boolean));
  } else if (Array.isArray(classFilter) && classFilter.length > 0) {
    allowedSet = new Set(classFilter.map((c) => String(c).trim().toLowerCase()).filter(Boolean));
  }

  const hasDims = Number(width) > 0 && Number(height) > 0;
  const out = [];
  for (let i = 0; i < raw.length; i++) {
    const d = raw[i];
    if (!d || typeof d !== "object" || !d.box) continue;
    const score = Number(d.score);
    if (!Number.isFinite(score) || score < thr) continue;
    const label = String(d.label ?? "unknown").trim() || "unknown";
    if (allowedSet && !allowedSet.has(label.toLowerCase())) continue;

    if (hasDims) {
      const clamped = clampBox(d.box, width, height);
      out.push({
        ...d,
        id: d.id ?? `det-${i}`,
        label,
        score,
        box: { xmin: clamped.xmin, ymin: clamped.ymin, xmax: clamped.xmax, ymax: clamped.ymax },
        width: clamped.width,
        height: clamped.height,
        area: clamped.area,
        wasClamped: Boolean(d.wasClamped || clamped.wasClamped),
      });
    } else {
      const bx = d.box;
      const bw = Math.max(0, (Number(bx.xmax) || 0) - (Number(bx.xmin) || 0));
      const bh = Math.max(0, (Number(bx.ymax) || 0) - (Number(bx.ymin) || 0));
      out.push({
        ...d,
        id: d.id ?? `det-${i}`,
        label,
        score,
        width: d.width ?? bw,
        height: d.height ?? bh,
        area: d.area ?? bw * bh,
      });
    }
  }
  return out;
}

/**
 * Compute Intersection-over-Union (IoU) in [0, 1] for two axis-aligned boxes
 * (accepts either a box object { xmin, ymin, xmax, ymax } or a detection carrying .box).
 */
export function computeIou(a, b) {
  const boxA = a?.box ? a.box : a;
  const boxB = b?.box ? b.box : b;
  if (!boxA || !boxB) return 0;

  const ax1 = Math.min(Number(boxA.xmin) || 0, Number(boxA.xmax) || 0);
  const ax2 = Math.max(Number(boxA.xmin) || 0, Number(boxA.xmax) || 0);
  const ay1 = Math.min(Number(boxA.ymin) || 0, Number(boxA.ymax) || 0);
  const ay2 = Math.max(Number(boxA.ymin) || 0, Number(boxA.ymax) || 0);

  const bx1 = Math.min(Number(boxB.xmin) || 0, Number(boxB.xmax) || 0);
  const bx2 = Math.max(Number(boxB.xmin) || 0, Number(boxB.xmax) || 0);
  const by1 = Math.min(Number(boxB.ymin) || 0, Number(boxB.ymax) || 0);
  const by2 = Math.max(Number(boxB.ymin) || 0, Number(boxB.ymax) || 0);

  const interW = Math.max(0, Math.min(ax2, bx2) - Math.max(ax1, bx1));
  const interH = Math.max(0, Math.min(ay2, by2) - Math.max(ay1, by1));
  const interArea = interW * interH;
  if (interArea <= 0) return 0;

  const areaA = (ax2 - ax1) * (ay2 - ay1);
  const areaB = (bx2 - bx1) * (by2 - by1);
  const unionArea = areaA + areaB - interArea;
  if (unionArea <= 0) return 0;
  return interArea / unionArea;
}

/**
 * Summarize per-class counts, peak confidence, mean confidence, and cumulative area.
 */
export function summarizeClassCounts(dets) {
  if (!Array.isArray(dets) || dets.length === 0) return [];
  const map = new Map();
  for (const d of dets) {
    if (!d || typeof d !== "object") continue;
    const label = String(d.label ?? "unknown").trim() || "unknown";
    const score = Number(d.score) || 0;
    const bx = d.box || {};
    const area = Number.isFinite(d.area)
      ? d.area
      : Math.max(0, (Number(bx.xmax) || 0) - (Number(bx.xmin) || 0)) *
        Math.max(0, (Number(bx.ymax) || 0) - (Number(bx.ymin) || 0));
    let entry = map.get(label);
    if (!entry) {
      entry = { label, count: 0, maxScore: 0, scoreSum: 0, totalArea: 0 };
      map.set(label, entry);
    }
    entry.count += 1;
    entry.scoreSum += score;
    if (score > entry.maxScore) entry.maxScore = score;
    entry.totalArea += area;
  }
  return [...map.values()]
    .map((e) => ({
      label: e.label,
      count: e.count,
      maxScore: e.maxScore,
      meanScore: e.count ? e.scoreSum / e.count : 0,
      totalArea: e.totalArea,
    }))
    .sort((a, b) => b.count - a.count || b.maxScore - a.maxScore || a.label.localeCompare(b.label));
}

/**
 * Compute exact union area coverage of axis-aligned boxes within [0, width] x [0, height]
 * via deterministic vertical sweep-line integration (never double-counts overlapping boxes).
 */
export function computeAreaCoverage(dets, width, height) {
  const W = Math.max(0, Number(width) || 0);
  const H = Math.max(0, Number(height) || 0);
  const frameArea = W * H;
  if (!Array.isArray(dets) || dets.length === 0 || frameArea <= 0) {
    return {
      frameArea,
      unionArea: 0,
      coveragePct: 0,
      sumArea: 0,
      meanBoxPct: 0,
      clampedCount: 0,
    };
  }

  const rects = [];
  const xs = [];
  let sumArea = 0;
  let clampedCount = 0;

  for (const d of dets) {
    if (!d?.box) continue;
    const c = clampBox(d.box, W, H);
    if (d.wasClamped || c.wasClamped) clampedCount += 1;
    if (c.area <= 0) continue;
    sumArea += c.area;
    rects.push(c);
    xs.push(c.xmin, c.xmax);
  }

  if (rects.length === 0) {
    return { frameArea, unionArea: 0, coveragePct: 0, sumArea: 0, meanBoxPct: 0, clampedCount };
  }

  xs.sort((a, b) => a - b);
  let unionArea = 0;
  for (let i = 0; i < xs.length - 1; i++) {
    const x1 = xs[i];
    const x2 = xs[i + 1];
    const dx = x2 - x1;
    if (dx <= 1e-9) continue;
    const midX = (x1 + x2) * 0.5;
    const intervals = [];
    for (const r of rects) {
      if (r.xmin <= midX && midX <= r.xmax) {
        intervals.push([r.ymin, r.ymax]);
      }
    }
    if (!intervals.length) continue;
    intervals.sort((a, b) => a[0] - b[0]);
    let coveredY = 0;
    let curStart = intervals[0][0];
    let curEnd = intervals[0][1];
    for (let j = 1; j < intervals.length; j++) {
      const [s, e] = intervals[j];
      if (s <= curEnd) {
        if (e > curEnd) curEnd = e;
      } else {
        coveredY += curEnd - curStart;
        curStart = s;
        curEnd = e;
      }
    }
    coveredY += curEnd - curStart;
    unionArea += dx * coveredY;
  }

  return {
    frameArea,
    unionArea,
    coveragePct: Math.min(100, (unionArea / frameArea) * 100),
    sumArea,
    meanBoxPct: (sumArea / rects.length / frameArea) * 100,
    clampedCount,
  };
}

/**
 * Hit-test canvas pixel coordinate (x, y) against a list of detections.
 * When nested/overlapping boxes contain (x, y) (e.g. a cat inside a sofa), selects the
 * smallest-area containing box first (breaking ties by highest confidence).
 */
export function hitTestDetection(x, y, dets) {
  if (!Array.isArray(dets) || dets.length === 0) return null;
  const px = Number(x);
  const py = Number(y);
  if (!Number.isFinite(px) || !Number.isFinite(py)) return null;

  let best = null;
  let bestArea = Infinity;
  let bestScore = -1;

  for (const d of dets) {
    if (!d?.box) continue;
    const { xmin, ymin, xmax, ymax } = d.box;
    if (px >= xmin && px <= xmax && py >= ymin && py <= ymax) {
      const area = Math.max(0, xmax - xmin) * Math.max(0, ymax - ymin);
      const score = Number(d.score) || 0;
      if (area < bestArea || (area === bestArea && score > bestScore)) {
        best = d;
        bestArea = area;
        bestScore = score;
      }
    }
  }
  return best;
}

/**
 * Greedy 1-to-1 same-class bipartite matching between Model A (e.g. RF-DETR Nano) and
 * Model B (e.g. DETR-ResNet-50) above iouThresh.
 */
export function matchDetectionsAcrossModels(detsA, detsB, iouThresh = 0.5) {
  const listA = Array.isArray(detsA) ? detsA : [];
  const listB = Array.isArray(detsB) ? detsB : [];
  const thr = Number.isFinite(Number(iouThresh)) ? Math.max(0, Math.min(1, Number(iouThresh))) : 0.5;

  const pairs = [];
  for (let i = 0; i < listA.length; i++) {
    const a = listA[i];
    const lblA = String(a?.label ?? "").trim().toLowerCase();
    for (let j = 0; j < listB.length; j++) {
      const b = listB[j];
      const lblB = String(b?.label ?? "").trim().toLowerCase();
      if (!lblA || lblA !== lblB) continue;
      const iou = computeIou(a.box, b.box);
      if (iou >= thr) {
        pairs.push({ i, j, iou, scoreSum: (Number(a.score) || 0) + (Number(b.score) || 0) });
      }
    }
  }

  pairs.sort((p, q) => q.iou - p.iou || q.scoreSum - p.scoreSum || p.i - q.i || p.j - q.j);

  const usedA = new Set();
  const usedB = new Set();
  const matched = [];
  for (const p of pairs) {
    if (usedA.has(p.i) || usedB.has(p.j)) continue;
    usedA.add(p.i);
    usedB.add(p.j);
    const a = listA[p.i];
    const b = listB[p.j];
    matched.push({
      label: a.label,
      a,
      b,
      iou: p.iou,
      scoreDelta: (Number(a.score) || 0) - (Number(b.score) || 0),
    });
  }

  const onlyA = listA.filter((_, idx) => !usedA.has(idx));
  const onlyB = listB.filter((_, idx) => !usedB.has(idx));
  const meanIou = matched.length
    ? matched.reduce((acc, m) => acc + m.iou, 0) / matched.length
    : 0;
  const unionCount = matched.length + onlyA.length + onlyB.length;
  const agreementRate = unionCount > 0 ? matched.length / unionCount : 1;

  return {
    matched,
    onlyA,
    onlyB,
    meanIou,
    agreementRate,
    iouThresh: thr,
  };
}

/**
 * Escape a single RFC 4180 CSV cell AND neutralize spreadsheet formula injection
 * (cells starting with =, +, -, @, tab, or CR, optionally preceded by spaces/tabs).
 */
export function escapeCsvCell(value) {
  let str = String(value ?? "");
  if (/^[\t\r\n ]*[=+\-@]|^[\t\r\n]/.test(str)) {
    str = `'${str}`;
  }
  if (/[",\r\n]/.test(str)) {
    return `"${str.replace(/"/g, '""')}"`;
  }
  return str;
}

/**
 * Format detections into formula-safe RFC 4180 CSV.
 * Accepts either a flat detections array (for one image) or a batch array of
 * { fileName, width, height, detections } items.
 */
export function formatDetectionsCsv(detsOrBatch, { imageName = "image.jpg", width = 0, height = 0, includeHeader = true } = {}) {
  const rows = [];
  if (includeHeader) {
    rows.push("image,index,label,score,xmin,ymin,xmax,ymax,width,height,area_pct");
  }

  const isBatch =
    Array.isArray(detsOrBatch) &&
    detsOrBatch.length > 0 &&
    Array.isArray(detsOrBatch[0]?.detections);

  const items = isBatch
    ? detsOrBatch
    : [{ fileName: imageName, width, height, detections: Array.isArray(detsOrBatch) ? detsOrBatch : [] }];

  for (const item of items) {
    const W = Number(item.width) || 0;
    const H = Number(item.height) || 0;
    const frameArea = W > 0 && H > 0 ? W * H : 0;
    const list = Array.isArray(item.detections) ? item.detections : [];
    list.forEach((d, idx) => {
      if (!d?.box) return;
      const b = W > 0 && H > 0 ? clampBox(d.box, W, H) : clampBox(d.box, 0, 0);
      const areaPct = frameArea > 0 ? ((b.area / frameArea) * 100).toFixed(2) : "";
      rows.push(
        [
          escapeCsvCell(item.fileName ?? imageName),
          escapeCsvCell(idx + 1),
          escapeCsvCell(d.label),
          escapeCsvCell((Number(d.score) || 0).toFixed(4)),
          escapeCsvCell(Math.round(b.xmin)),
          escapeCsvCell(Math.round(b.ymin)),
          escapeCsvCell(Math.round(b.xmax)),
          escapeCsvCell(Math.round(b.ymax)),
          escapeCsvCell(Math.round(b.width)),
          escapeCsvCell(Math.round(b.height)),
          escapeCsvCell(areaPct),
        ].join(","),
      );
    });
  }
  return rows.join("\n");
}

/**
 * Format detections as standard MS-COCO Object Detection JSON.
 * Accepts either (dets, meta) for a single image or (batchItems, meta) where each item is
 * { fileName, width, height, detections }.
 */
export function formatCocoJson(detsOrBatch, meta = {}) {
  const isBatch =
    Array.isArray(detsOrBatch) &&
    detsOrBatch.length > 0 &&
    Array.isArray(detsOrBatch[0]?.detections);

  const items = isBatch
    ? detsOrBatch
    : [
        {
          fileName: meta.fileName || "image.jpg",
          width: Number(meta.width) || 0,
          height: Number(meta.height) || 0,
          detections: Array.isArray(detsOrBatch) ? detsOrBatch : [],
        },
      ];

  const categoryIds = new Map();
  const categories = [];
  const getCategoryId = (label) => {
    const key = String(label ?? "unknown").trim() || "unknown";
    if (categoryIds.has(key)) return categoryIds.get(key);
    const cocoIdx = COCO_LABELS.indexOf(key);
    const id = cocoIdx >= 0 ? cocoIdx + 1 : 100 + categories.length + 1;
    categoryIds.set(key, id);
    categories.push({ id, name: key, supercategory: "object" });
    return id;
  };

  const images = [];
  const annotations = [];
  let annId = 1;

  items.forEach((item, idx) => {
    const imgId = idx + 1;
    const W = Math.max(0, Math.round(Number(item.width) || 0));
    const H = Math.max(0, Math.round(Number(item.height) || 0));
    images.push({
      id: imgId,
      file_name: String(item.fileName || `image-${imgId}.jpg`),
      width: W,
      height: H,
    });

    for (const d of Array.isArray(item.detections) ? item.detections : []) {
      if (!d?.box) continue;
      const b = W > 0 && H > 0 ? clampBox(d.box, W, H) : clampBox(d.box, 0, 0);
      const x = Number(b.xmin.toFixed(2));
      const y = Number(b.ymin.toFixed(2));
      const bw = Number(b.width.toFixed(2));
      const bh = Number(b.height.toFixed(2));
      annotations.push({
        id: annId++,
        image_id: imgId,
        category_id: getCategoryId(d.label),
        category_name: String(d.label ?? "unknown"),
        bbox: [x, y, bw, bh],
        area: Number((bw * bh).toFixed(2)),
        score: Number((Number(d.score) || 0).toFixed(4)),
        iscrowd: 0,
      });
    }
  });

  categories.sort((a, b) => a.id - b.id);

  return JSON.stringify(
    {
      info: {
        description: meta.description || "RF-DETR Nano local browser auto-annotations",
        model: meta.model || ONNX_REPO,
        upstream: UPSTREAM_MODEL,
        license: LICENSE,
        generated_at: meta.generatedAt || new Date().toISOString(),
      },
      images,
      annotations,
      categories,
    },
    null,
    2,
  );
}

/**
 * Format detections for one image into YOLO darknet/Ultralytics .txt format:
 *   <class_id> <x_center> <y_center> <box_width> <box_height>
 * All coordinates are clamped to [0, width] x [0, height] and normalized to [0, 1].
 */
export function formatYoloTxt(dets, width, height, { classList = COCO_LABELS } = {}) {
  const W = Number(width) || 0;
  const H = Number(height) || 0;
  if (!Array.isArray(dets) || dets.length === 0 || W <= 0 || H <= 0) return "";

  const extraClasses = [];
  const lines = [];
  for (const d of dets) {
    if (!d?.box) continue;
    const b = clampBox(d.box, W, H);
    if (b.width <= 0 || b.height <= 0) continue;
    const label = String(d.label ?? "unknown").trim();
    let classId = classList.indexOf(label);
    if (classId < 0) {
      let extraIdx = extraClasses.indexOf(label);
      if (extraIdx < 0) {
        extraIdx = extraClasses.length;
        extraClasses.push(label);
      }
      classId = classList.length + extraIdx;
    }
    const cx = Math.min(1, Math.max(0, (b.xmin + b.width * 0.5) / W));
    const cy = Math.min(1, Math.max(0, (b.ymin + b.height * 0.5) / H));
    const nw = Math.min(1, Math.max(0, b.width / W));
    const nh = Math.min(1, Math.max(0, b.height / H));
    lines.push(`${classId} ${cx.toFixed(6)} ${cy.toFixed(6)} ${nw.toFixed(6)} ${nh.toFixed(6)}`);
  }
  return lines.join("\n");
}
