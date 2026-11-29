// Pure logic, grounded metadata, COCO-80 ontology, filtering, IoU matching, crop math,
// and OWASP-safe CSV / COCO JSON formatters for MediaPipe ObjectDetector.
// Zero DOM dependencies — 100% unit-testable in Node.

export const SLUG = "object-detector";
export const HF_ID = "mediapipe/object-detector";
export const TASK = "object-detection";
export const RUNTIME = "mediapipe";
export const TASKS_VISION_VERSION = "0.10.18";
export const LICENSE = "Apache-2.0";
export const DEFAULT_VARIANT_ID = "lite0_int8";
export const DEFAULT_SCORE_THRESHOLD = 0.30;
export const DEFAULT_MAX_RESULTS = 15;
export const WORKER_DETECTION_FLOOR = 0.15;

export const MODEL_VARIANTS = Object.freeze([
  Object.freeze({
    id: "lite0_int8",
    label: "EfficientDet-Lite0 INT8 (4.60 MB)",
    shortLabel: "Lite0 INT8",
    modelId: "object_detector/efficientdet_lite0/int8/1",
    url: "https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite0/int8/1/efficientdet_lite0.tflite",
    bytes: 4_602_795,
    sizeMB: 4.60,
    dtype: "int8",
    inputSize: 320,
    cocoAP: 25.69,
    generation: "1682636013497226",
    sha256: "0720bf247bd76e6594ea28fa9c6f7c5242be774818997dbbeffc4da460c723bb",
    summary: "Fastest default (320×320, full INT8 quantized, 25.69 COCO mAP).",
  }),
  Object.freeze({
    id: "lite2_int8",
    label: "EfficientDet-Lite2 INT8 (7.52 MB)",
    shortLabel: "Lite2 INT8",
    modelId: "object_detector/efficientdet_lite2/int8/1",
    url: "https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite2/int8/1/efficientdet_lite2.tflite",
    bytes: 7_515_971,
    sizeMB: 7.52,
    dtype: "int8",
    inputSize: 448,
    cocoAP: 33.97,
    generation: "1682636018933532",
    sha256: "b3f50554cb0ea559e90328845f7d9ba4d13c8bff372914d24e06bc8bb72fa896",
    summary: "Higher accuracy & small-object recall (448×448, INT8, 33.97 COCO mAP).",
  }),
  Object.freeze({
    id: "lite0_fp32",
    label: "EfficientDet-Lite0 Float32 (13.84 MB)",
    shortLabel: "Lite0 FP32",
    modelId: "object_detector/efficientdet_lite0/float32/1",
    url: "https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite0/float32/1/efficientdet_lite0.tflite",
    bytes: 13_836_895,
    sizeMB: 13.84,
    dtype: "float32",
    inputSize: 320,
    cocoAP: 26.41,
    generation: "1682636012161435",
    sha256: "40338edf5ec70d43e318b0a716a84d4564cd1802759a7a07170c7e43796dbf58",
    summary: "Unquantized float32 weights for comparing quantization drift (320×320, 26.41 COCO mAP).",
  }),
]);

export const VARIANT_BY_ID = Object.freeze(
  Object.fromEntries(MODEL_VARIANTS.map((v) => [v.id, v])),
);

export const STAGE2_MODEL = Object.freeze({
  slug: "mobilenetv3-small-100-lamb-in1k",
  upstream: "timm/mobilenetv3_small_100.lamb_in1k",
  modelId: "onnx-community/mobilenetv3_small_100.lamb_in1k",
  task: "image-classification",
  dtype: "fp32",
  backend: "wasm",
  sizeMB: 10.0,
  license: "Apache-2.0",
  numClasses: 1000,
});

export const COMBINED_MULTI_MODEL_MB = Number(
  (VARIANT_BY_ID.lite0_int8.sizeMB + STAGE2_MODEL.sizeMB).toFixed(2),
);

export function getVariant(id) {
  return VARIANT_BY_ID[id] || VARIANT_BY_ID[DEFAULT_VARIANT_ID];
}

// Official 80 COCO object categories emitted by MediaPipe EfficientDet-Lite models,
// paired with standard COCO 2017 category IDs (1..90) and supercategory groups.
const COCO_SPEC = [
  [1, "person", "people"],
  [2, "bicycle", "vehicles"],
  [3, "car", "vehicles"],
  [4, "motorcycle", "vehicles"],
  [5, "airplane", "vehicles"],
  [6, "bus", "vehicles"],
  [7, "train", "vehicles"],
  [8, "truck", "vehicles"],
  [9, "boat", "vehicles"],
  [10, "traffic light", "outdoor"],
  [11, "fire hydrant", "outdoor"],
  [13, "stop sign", "outdoor"],
  [14, "parking meter", "outdoor"],
  [15, "bench", "outdoor"],
  [16, "bird", "animals"],
  [17, "cat", "animals"],
  [18, "dog", "animals"],
  [19, "horse", "animals"],
  [20, "sheep", "animals"],
  [21, "cow", "animals"],
  [22, "elephant", "animals"],
  [23, "bear", "animals"],
  [24, "zebra", "animals"],
  [25, "giraffe", "animals"],
  [27, "backpack", "accessories"],
  [28, "umbrella", "accessories"],
  [31, "handbag", "accessories"],
  [32, "tie", "accessories"],
  [33, "suitcase", "accessories"],
  [34, "frisbee", "sports"],
  [35, "skis", "sports"],
  [36, "snowboard", "sports"],
  [37, "sports ball", "sports"],
  [38, "kite", "sports"],
  [39, "baseball bat", "sports"],
  [40, "baseball glove", "sports"],
  [41, "skateboard", "sports"],
  [42, "surfboard", "sports"],
  [43, "tennis racket", "sports"],
  [44, "bottle", "kitchen"],
  [46, "wine glass", "kitchen"],
  [47, "cup", "kitchen"],
  [48, "fork", "kitchen"],
  [49, "knife", "kitchen"],
  [50, "spoon", "kitchen"],
  [51, "bowl", "kitchen"],
  [52, "banana", "food"],
  [53, "apple", "food"],
  [54, "sandwich", "food"],
  [55, "orange", "food"],
  [56, "broccoli", "food"],
  [57, "carrot", "food"],
  [58, "hot dog", "food"],
  [59, "pizza", "food"],
  [60, "donut", "food"],
  [61, "cake", "food"],
  [62, "chair", "furniture"],
  [63, "couch", "furniture"],
  [64, "potted plant", "furniture"],
  [65, "bed", "furniture"],
  [67, "dining table", "furniture"],
  [70, "toilet", "furniture"],
  [72, "tv", "electronics"],
  [73, "laptop", "electronics"],
  [74, "mouse", "electronics"],
  [75, "remote", "electronics"],
  [76, "keyboard", "electronics"],
  [77, "cell phone", "electronics"],
  [78, "microwave", "appliances"],
  [79, "oven", "appliances"],
  [80, "toaster", "appliances"],
  [81, "sink", "appliances"],
  [82, "refrigerator", "appliances"],
  [84, "book", "indoor"],
  [85, "clock", "indoor"],
  [86, "vase", "indoor"],
  [87, "scissors", "indoor"],
  [88, "teddy bear", "indoor"],
  [89, "hair drier", "indoor"],
  [90, "toothbrush", "indoor"],
];

export const COCO_80_LABELS = Object.freeze(COCO_SPEC.map(([, name]) => name));
export const COCO_CATEGORY_IDS = Object.freeze(
  Object.fromEntries(COCO_SPEC.map(([id, name]) => [name, id])),
);
export const COCO_GROUPS = Object.freeze(
  Object.fromEntries(COCO_SPEC.map(([, name, group]) => [name, group])),
);
export const COCO_SUPER_CATEGORIES = Object.freeze([
  "all",
  "people",
  "animals",
  "vehicles",
  "accessories",
  "food",
  "kitchen",
  "furniture",
  "electronics",
  "outdoor",
  "sports",
  "appliances",
  "indoor",
]);

export function canonicalCocoLabel(raw) {
  const s = String(raw || "").trim().toLowerCase();
  if (!s) return "unknown";
  if (s === "sofa") return "couch";
  if (s === "tvmonitor") return "tv";
  if (s === "diningtable") return "dining table";
  if (s === "pottedplant") return "potted plant";
  if (s === "motorbike") return "motorcycle";
  if (s === "aeroplane") return "airplane";
  return s;
}

export function cocoCategoryId(label) {
  return COCO_CATEGORY_IDS[canonicalCocoLabel(label)] ?? 0;
}

export function groupForLabel(label) {
  return COCO_GROUPS[canonicalCocoLabel(label)] ?? "other";
}

// Rights-verified bundled sample photos matching image-provenance/ledger.json verbatim.
export const SAMPLE_PHOTOS = Object.freeze([
  Object.freeze({
    id: "obj-cat",
    label: "Tabby cat",
    path: "media/assets/obj-cat.webp",
    alt: "Close-up of a tabby cat resting indoors",
    creator: "Smirkybec",
    license: "CC-BY-SA-4.0",
    depictsPeople: false,
  }),
  Object.freeze({
    id: "people-group-hike",
    label: "Hikers & gear",
    path: "media/assets/people-group-hike.webp",
    alt: "Group of hikers carrying backpacks along an outdoor trail",
    creator: "Altitonantis",
    license: "CC0-1.0",
    depictsPeople: true,
  }),
  Object.freeze({
    id: "bicycle-object",
    label: "Bicycle",
    path: "media/assets/bicycle-object.webp",
    alt: "A bicycle parked outdoors",
    creator: "Ingolfson",
    license: "Public-Domain",
    depictsPeople: false,
  }),
  Object.freeze({
    id: "dog-outdoor",
    label: "Dog outdoors",
    path: "media/assets/dog-outdoor.webp",
    alt: "A dog standing outdoors in front of a wire fence",
    creator: "Collins, Tudor Washington, 1898-1970, photographer",
    license: "CC-BY-4.0",
    depictsPeople: false,
  }),
  Object.freeze({
    id: "food-pizza",
    label: "Pizza & table",
    path: "media/assets/food-pizza.webp",
    alt: "A pizza served on a plate with fork and knife",
    creator: "JIP",
    license: "CC-BY-SA-4.0",
    depictsPeople: false,
  }),
  Object.freeze({
    id: "obj-room",
    label: "Room interior",
    path: "media/assets/obj-room.webp",
    alt: "Furnished room interior with chairs, bed, and potted plant",
    creator: "Sgerbic",
    license: "CC-BY-SA-4.0",
    depictsPeople: false,
  }),
  Object.freeze({
    id: "city-street",
    label: "City street",
    path: "media/assets/city-street.webp",
    alt: "Narrow historic European street scene with pedestrians",
    creator: "Ken & Nyetta",
    license: "CC-BY-2.0",
    depictsPeople: true,
  }),
  Object.freeze({
    id: "fruit-still-life",
    label: "Citrus fruits",
    path: "media/assets/fruit-still-life.webp",
    alt: "Fresh citrus fruits arranged on a surface",
    creator: "Scott Bauer, USDA",
    license: "Public-Domain",
    depictsPeople: false,
  }),
]);

export function validateImageDimensions(width, height) {
  const w = Number(width);
  const h = Number(height);
  if (!Number.isFinite(w) || !Number.isFinite(h) || w < 1 || h < 1) {
    return { ok: false, reason: "Image has invalid or zero dimensions." };
  }
  if (w > 16384 || h > 16384) {
    return { ok: false, reason: "Image exceeds maximum supported dimension (16384 px)." };
  }
  return { ok: true, width: Math.round(w), height: Math.round(h) };
}

export function clampBox(box, imgWidth, imgHeight) {
  const w = Math.max(1, Number(imgWidth) || 1);
  const h = Math.max(1, Number(imgHeight) || 1);
  const xmin = Math.max(0, Math.min(w, Number(box.xmin)));
  const ymin = Math.max(0, Math.min(h, Number(box.ymin)));
  const xmax = Math.max(xmin, Math.min(w, Number(box.xmax)));
  const ymax = Math.max(ymin, Math.min(h, Number(box.ymax)));
  return {
    xmin: Math.round(xmin),
    ymin: Math.round(ymin),
    xmax: Math.round(xmax),
    ymax: Math.round(ymax),
  };
}

export function sizeBucketForAreaRatio(ratio) {
  if (!Number.isFinite(ratio) || ratio < 0.02) return "small";
  if (ratio <= 0.12) return "medium";
  return "large";
}

/**
 * Normalize raw MediaPipe ObjectDetectorResult.detections into deterministic sorted boxes.
 * Drops non-finite boxes/scores and reports `nanCount` honestly.
 */
export function normalizeMediaPipeDetections(rawDetections, imgWidth, imgHeight) {
  const w = Math.max(1, Number(imgWidth) || 1);
  const h = Math.max(1, Number(imgHeight) || 1);
  const frameArea = w * h;
  const list = Array.isArray(rawDetections) ? rawDetections : [];
  let nanCount = 0;
  const normalized = [];

  for (let i = 0; i < list.length; i++) {
    const det = list[i];
    const bb = det?.boundingBox;
    const cat = det?.categories?.[0];
    if (!bb || !cat) {
      nanCount++;
      continue;
    }
    const ox = Number(bb.originX);
    const oy = Number(bb.originY);
    const bw = Number(bb.width);
    const bh = Number(bb.height);
    const score = Number(cat.score);
    if (
      !Number.isFinite(ox) ||
      !Number.isFinite(oy) ||
      !Number.isFinite(bw) ||
      !Number.isFinite(bh) ||
      !Number.isFinite(score)
    ) {
      nanCount++;
      continue;
    }
    const clamped = clampBox(
      { xmin: ox, ymin: oy, xmax: ox + Math.max(0, bw), ymax: oy + Math.max(0, bh) },
      w,
      h,
    );
    const width = Math.max(0, clamped.xmax - clamped.xmin);
    const height = Math.max(0, clamped.ymax - clamped.ymin);
    if (width < 1 || height < 1) continue;
    const label = canonicalCocoLabel(cat.categoryName || cat.displayName || "unknown");
    const areaRatio = (width * height) / frameArea;
    normalized.push({
      id: "",
      rank: 0,
      label,
      categoryId: cocoCategoryId(label),
      group: groupForLabel(label),
      score: Math.max(0, Math.min(1, score)),
      xmin: clamped.xmin,
      ymin: clamped.ymin,
      xmax: clamped.xmax,
      ymax: clamped.ymax,
      width,
      height,
      normX: clamped.xmin / w,
      normY: clamped.ymin / h,
      normW: width / w,
      normH: height / h,
      areaRatio,
      sizeBucket: sizeBucketForAreaRatio(areaRatio),
    });
  }

  normalized.sort((a, b) => b.score - a.score || b.areaRatio - a.areaRatio);
  for (let i = 0; i < normalized.length; i++) {
    normalized[i].rank = i + 1;
    normalized[i].id = `det-${i + 1}-${normalized[i].label.replace(/\s+/g, "-")}`;
  }

  return { detections: normalized, nanCount };
}

export function parseCategoryList(input) {
  const known = new Set(COCO_80_LABELS);
  const rawTokens = String(input || "")
    .split(/[,\n;]+/)
    .map((s) => canonicalCocoLabel(s))
    .filter((s) => s && s !== "unknown");
  const seen = new Set();
  const valid = [];
  const unknown = [];
  for (const token of rawTokens) {
    if (seen.has(token)) continue;
    seen.add(token);
    if (known.has(token)) valid.push(token);
    else unknown.push(token);
  }
  return { all: [...seen], valid, unknown };
}

export function filterDetections(
  detections,
  {
    scoreThreshold = DEFAULT_SCORE_THRESHOLD,
    maxResults = DEFAULT_MAX_RESULTS,
    allowlist = [],
    denylist = [],
    group = "all",
  } = {},
) {
  const minScore = Number.isFinite(Number(scoreThreshold)) ? Number(scoreThreshold) : 0;
  const maxN = Number.isFinite(Number(maxResults)) && Number(maxResults) > 0
    ? Math.floor(Number(maxResults))
    : Infinity;
  const allow = new Set((allowlist || []).map(canonicalCocoLabel).filter((s) => s !== "unknown"));
  const deny = new Set((denylist || []).map(canonicalCocoLabel).filter((s) => s !== "unknown"));
  const grp = String(group || "all").toLowerCase();

  const out = [];
  for (const d of detections || []) {
    if (d.score < minScore) continue;
    if (allow.size > 0 && !allow.has(d.label)) continue;
    if (deny.size > 0 && deny.has(d.label)) continue;
    if (grp !== "all" && d.group !== grp) continue;
    out.push(d);
    if (out.length >= maxN) break;
  }
  return out;
}

export function summarizeDetections(detections, imgWidth = 1, imgHeight = 1) {
  const boxes = detections || [];
  const byClass = new Map();
  const buckets = { small: 0, medium: 0, large: 0 };
  const bins = [
    { label: "0.15–0.30", min: 0.15, max: 0.30, count: 0 },
    { label: "0.30–0.50", min: 0.30, max: 0.50, count: 0 },
    { label: "0.50–0.70", min: 0.50, max: 0.70, count: 0 },
    { label: "0.70–0.85", min: 0.70, max: 0.85, count: 0 },
    { label: "0.85–1.00", min: 0.85, max: 1.01, count: 0 },
  ];

  let totalScore = 0;
  let totalAreaRatio = 0;
  const frameArea = Math.max(1, (Number(imgWidth) || 1) * (Number(imgHeight) || 1));

  for (const b of boxes) {
    totalScore += b.score;
    const areaRatio = Number.isFinite(b.areaRatio) ? b.areaRatio : ((b.width * b.height) / frameArea);
    totalAreaRatio += areaRatio;
    buckets[b.sizeBucket || sizeBucketForAreaRatio(areaRatio)]++;

    for (const bin of bins) {
      if (b.score >= bin.min && b.score < bin.max) {
        bin.count++;
        break;
      }
    }

    const cur = byClass.get(b.label) || {
      label: b.label,
      group: b.group || groupForLabel(b.label),
      count: 0,
      bestScore: 0,
      scoreSum: 0,
      areaSum: 0,
    };
    cur.count++;
    if (b.score > cur.bestScore) cur.bestScore = b.score;
    cur.scoreSum += b.score;
    cur.areaSum += areaRatio;
    byClass.set(b.label, cur);
  }

  const classes = [...byClass.values()]
    .map((c) => ({
      label: c.label,
      group: c.group,
      count: c.count,
      bestScore: c.bestScore,
      meanScore: c.scoreSum / c.count,
      areaShare: Math.min(1, c.areaSum),
    }))
    .sort((a, b) => b.count - a.count || b.bestScore - a.bestScore);

  return {
    total: boxes.length,
    uniqueClasses: classes.length,
    meanScore: boxes.length ? totalScore / boxes.length : 0,
    topScore: boxes.length ? boxes[0].score : 0,
    totalAreaRatio: Math.min(1, totalAreaRatio),
    buckets,
    bins,
    classes,
  };
}

export function computeIoU(a, b) {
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
 * Greedy class-aware IoU matching between baseline boxes and degraded-probe boxes.
 * Note: boxes may come from a scaled canvas; pass normalized coords or pre-scaled pixel coords.
 */
export function matchDetections(baseBoxes, probeBoxes, iouThreshold = 0.45) {
  const base = baseBoxes || [];
  const probe = probeBoxes || [];
  const pairs = [];
  for (let bi = 0; bi < base.length; bi++) {
    for (let pi = 0; pi < probe.length; pi++) {
      if (base[bi].label !== probe[pi].label) continue;
      const iou = computeIoU(base[bi], probe[pi]);
      if (iou >= iouThreshold) pairs.push({ bi, pi, iou });
    }
  }
  pairs.sort((a, b) => b.iou - a.iou);
  const usedB = new Set();
  const usedP = new Set();
  const matched = [];
  for (const p of pairs) {
    if (usedB.has(p.bi) || usedP.has(p.pi)) continue;
    usedB.add(p.bi);
    usedP.add(p.pi);
    matched.push({
      label: base[p.bi].label,
      iou: p.iou,
      baseScore: base[p.bi].score,
      probeScore: probe[p.pi].score,
      scoreDelta: probe[p.pi].score - base[p.bi].score,
    });
  }
  const recall = base.length ? matched.length / base.length : probe.length === 0 ? 1 : 0;
  const precision = probe.length ? matched.length / probe.length : base.length === 0 ? 1 : 0;
  const meanIoU = matched.length
    ? matched.reduce((s, m) => s + m.iou, 0) / matched.length
    : 0;
  const meanConfDelta = matched.length
    ? matched.reduce((s, m) => s + m.scoreDelta, 0) / matched.length
    : 0;

  return {
    matchedCount: matched.length,
    missedCount: base.length - matched.length,
    extraCount: probe.length - matched.length,
    recall,
    precision,
    meanIoU,
    meanConfDelta,
    matched,
  };
}

export const WILD_PROBES = Object.freeze([
  Object.freeze({
    id: "baseline",
    label: "Baseline (1.0×)",
    brightness: 100,
    contrast: 100,
    blurPx: 0,
    scale: 1.0,
    note: "Unmodified reference frame.",
  }),
  Object.freeze({
    id: "downscale-half",
    label: "0.5× Resolution",
    brightness: 100,
    contrast: 100,
    blurPx: 0,
    scale: 0.5,
    note: "Simulates distant or low-resolution sensor input.",
  }),
  Object.freeze({
    id: "downscale-quarter",
    label: "0.25× Resolution",
    brightness: 100,
    contrast: 100,
    blurPx: 0,
    scale: 0.25,
    note: "Heavy spatial downsampling stressing 320×320 feature maps.",
  }),
  Object.freeze({
    id: "low-light",
    label: "Low light (-45%)",
    brightness: 55,
    contrast: 95,
    blurPx: 0,
    scale: 1.0,
    note: "Underexposed indoor or twilight capture.",
  }),
  Object.freeze({
    id: "high-contrast",
    label: "Harsh contrast (+65%)",
    brightness: 108,
    contrast: 165,
    blurPx: 0,
    scale: 1.0,
    note: "Direct sunlight shadows and clipped highlights.",
  }),
  Object.freeze({
    id: "soft-blur",
    label: "Defocus blur (2.5 px)",
    brightness: 100,
    contrast: 100,
    blurPx: 2.5,
    scale: 1.0,
    note: "Optical motion or out-of-focus softening.",
  }),
]);

export function buildCanvasFilter({ brightness = 100, contrast = 100, blurPx = 0 } = {}) {
  const b = Math.max(20, Math.min(200, Number(brightness) || 100));
  const c = Math.max(30, Math.min(220, Number(contrast) || 100));
  const bl = Math.max(0, Math.min(10, Number(blurPx) || 0));
  const parts = [];
  if (b !== 100) parts.push(`brightness(${b}%)`);
  if (c !== 100) parts.push(`contrast(${c}%)`);
  if (bl > 0) parts.push(`blur(${bl}px)`);
  return parts.length ? parts.join(" ") : "none";
}

export function computeCropRect(box, imgWidth, imgHeight, padRatio = 0.08) {
  const w = Math.max(1, Number(imgWidth) || 1);
  const h = Math.max(1, Number(imgHeight) || 1);
  const pad = Math.max(0, Math.min(0.4, Number(padRatio) || 0));
  const bw = Math.max(1, box.xmax - box.xmin);
  const bh = Math.max(1, box.ymax - box.ymin);
  const dx = Math.round(bw * pad);
  const dy = Math.round(bh * pad);
  const x = Math.max(0, Math.floor(box.xmin - dx));
  const y = Math.max(0, Math.floor(box.ymin - dy));
  const x2 = Math.min(w, Math.ceil(box.xmax + dx));
  const y2 = Math.min(h, Math.ceil(box.ymax + dy));
  return { x, y, width: Math.max(1, x2 - x), height: Math.max(1, y2 - y) };
}

// OWASP CSV formula injection protection.
export function escapeCsvCell(value) {
  const raw = value === null || value === undefined ? "" : String(value);
  const guarded = /^[=+\-@\t\r]/.test(raw) ? `'${raw}` : raw;
  if (/[",\n\r]/.test(guarded)) {
    return `"${guarded.replace(/"/g, '""')}"`;
  }
  return guarded;
}

export function formatDetectionsCsv(rows) {
  const header = [
    "image",
    "rank",
    "label",
    "group",
    "coco_category_id",
    "score",
    "xmin",
    "ymin",
    "xmax",
    "ymax",
    "width",
    "height",
    "area_pct",
    "variant",
  ];
  const lines = [header.join(",")];
  for (const r of rows || []) {
    lines.push(
      [
        r.image ?? "",
        r.rank ?? "",
        r.label ?? "",
        r.group ?? "",
        r.categoryId ?? 0,
        Number.isFinite(r.score) ? r.score.toFixed(4) : "",
        r.xmin ?? 0,
        r.ymin ?? 0,
        r.xmax ?? 0,
        r.ymax ?? 0,
        r.width ?? 0,
        r.height ?? 0,
        Number.isFinite(r.areaRatio) ? (r.areaRatio * 100).toFixed(2) : "",
        r.variant ?? DEFAULT_VARIANT_ID,
      ]
        .map(escapeCsvCell)
        .join(","),
    );
  }
  return lines.join("\n") + "\n";
}

export function formatCocoJson(items, { variantId = DEFAULT_VARIANT_ID } = {}) {
  const variant = getVariant(variantId);
  const images = [];
  const annotations = [];
  const usedCategories = new Map();
  let annId = 1;

  (items || []).forEach((item, idx) => {
    const imageId = idx + 1;
    images.push({
      id: imageId,
      file_name: String(item.name || `image-${imageId}.webp`),
      width: Number(item.width) || 0,
      height: Number(item.height) || 0,
    });
    for (const d of item.detections || []) {
      const catId = d.categoryId || cocoCategoryId(d.label) || 0;
      if (!usedCategories.has(catId)) {
        usedCategories.set(catId, {
          id: catId,
          name: d.label,
          supercategory: d.group || groupForLabel(d.label),
        });
      }
      annotations.push({
        id: annId++,
        image_id: imageId,
        category_id: catId,
        bbox: [d.xmin, d.ymin, d.width, d.height],
        area: d.width * d.height,
        score: Number(d.score.toFixed(4)),
        iscrowd: 0,
      });
    }
  });

  return JSON.stringify(
    {
      info: {
        description: "MediaPipe ObjectDetector local COCO export",
        runtime: `@mediapipe/tasks-vision@${TASKS_VISION_VERSION}`,
        model: variant.modelId,
        sha256: variant.sha256,
        license: LICENSE,
      },
      images,
      annotations,
      categories: [...usedCategories.values()].sort((a, b) => a.id - b.id),
    },
    null,
    2,
  );
}

export function summarizeBatch(items) {
  const list = items || [];
  let completed = 0;
  let cancelled = 0;
  let errored = 0;
  let pending = 0;
  let totalDetections = 0;
  let msSum = 0;
  const classCounts = new Map();

  for (const item of list) {
    if (item.status === "done") {
      completed++;
      if (Number.isFinite(item.inferenceMs)) msSum += item.inferenceMs;
      for (const d of item.detections || []) {
        totalDetections++;
        classCounts.set(d.label, (classCounts.get(d.label) || 0) + 1);
      }
    } else if (item.status === "cancelled") {
      cancelled++;
    } else if (item.status === "error") {
      errored++;
    } else {
      pending++;
    }
  }

  const topClasses = [...classCounts.entries()]
    .map(([label, count]) => ({ label, count, group: groupForLabel(label) }))
    .sort((a, b) => b.count - a.count || a.label.localeCompare(b.label));

  return {
    totalImages: list.length,
    completed,
    cancelled,
    errored,
    pending,
    totalDetections,
    meanInferenceMs: completed ? Math.round((msSum / completed) * 10) / 10 : 0,
    uniqueClasses: topClasses.length,
    topClasses,
  };
}

export function detectWebGLSupport(createCanvas) {
  if (typeof createCanvas !== "function") {
    return { available: false, version: null, reason: "Canvas API unavailable in this environment." };
  }
  try {
    const canvas = createCanvas();
    const gl2 = canvas?.getContext?.("webgl2");
    if (gl2) return { available: true, version: "webgl2", reason: "" };
    const gl1 = canvas?.getContext?.("webgl") || canvas?.getContext?.("experimental-webgl");
    if (gl1) return { available: true, version: "webgl", reason: "" };
    return {
      available: false,
      version: null,
      reason:
        "WebGL is disabled or unavailable. MediaPipe ObjectDetector requires WebGL (or SwiftShader WebGL) to upload image bitmaps into its vision graph.",
    };
  } catch (error) {
    return {
      available: false,
      version: null,
      reason: `WebGL probe failed: ${error?.message || String(error)}`,
    };
  }
}
