// Pure, browser-free helpers + grounded metadata for Baidu RT-DETRv2 R50vd (/models/rtdetr-v2-r50vd/).
// Zero DOM / Worker / Web API dependencies so every clamp, filter, query/scale/aspect breakdown,
// threshold & top-K ablation, duplicate-overlap audit, robustness IoU/confidence drift metric,
// v2-vs-v1 parity matcher, batch inventory aggregator, and OWASP CSV/JSON/COCO exporter is
// unit-testable under `node --test`.

export const SLUG = "rtdetr-v2-r50vd";
export const UPSTREAM_MODEL = "PekingU/rtdetr_v2_r50vd";
export const ONNX_REPO = "onnx-community/rtdetr_v2_r50vd-ONNX";
export const ONNX_FILE = "onnx/model_quantized.onnx";
export const TASK = "object-detection";
export const ARCHITECTURE = "RtDetrV2ForObjectDetection";
export const MODEL_TYPE = "rt_detr_v2";
export const LICENSE = "Apache-2.0";
export const DEVICE = "wasm";
export const DTYPE = "q8";
export const SIZE_BYTES = 44_326_915;
export const SIZE_MB = 44.33;
export const INPUT_SIZE = 640;
export const NUM_QUERIES = 300;
export const NUM_CLASSES = 80;
export const DECODER_LAYERS = 6;
export const DECODER_LEVELS = 3;
export const DECODER_POINTS = 4;
export const FEAT_STRIDES = Object.freeze([8, 16, 32]);
export const BACKBONE_DEPTHS = Object.freeze([3, 4, 6, 3]);
export const DETECTION_FLOOR = 0.15;
export const DEFAULT_THRESHOLD = 0.4;
export const DEFAULT_DUP_IOU = 0.5;

// Stage 2 for multi-model/: RT-DETR v1 R50vd (onnx-community/rtdetr_r50vd, q8 WASM) for true v1 vs v2 parity.
export const STAGE2_UPSTREAM = "PekingU/rtdetr_r50vd";
export const STAGE2_REPO = "onnx-community/rtdetr_r50vd";
export const STAGE2_TASK = "object-detection";
export const STAGE2_DTYPE = "q8";
export const STAGE2_SIZE_MB = 45.46;
export const STAGE2_LICENSE = "Apache-2.0";

/**
 * Exact 80 contiguous id2label names from onnx-community/rtdetr_v2_r50vd-ONNX/config.json.
 * RT-DETRv2 keeps the VOC-flavoured spellings "motorbike", "aeroplane", "sofa", "pottedplant",
 * "diningtable", and "tvmonitor".
 */
export const COCO_LABELS = Object.freeze([
  "person",
  "bicycle",
  "car",
  "motorbike",
  "aeroplane",
  "bus",
  "train",
  "truck",
  "boat",
  "traffic light",
  "fire hydrant",
  "stop sign",
  "parking meter",
  "bench",
  "bird",
  "cat",
  "dog",
  "horse",
  "sheep",
  "cow",
  "elephant",
  "bear",
  "zebra",
  "giraffe",
  "backpack",
  "umbrella",
  "handbag",
  "tie",
  "suitcase",
  "frisbee",
  "skis",
  "snowboard",
  "sports ball",
  "kite",
  "baseball bat",
  "baseball glove",
  "skateboard",
  "surfboard",
  "tennis racket",
  "bottle",
  "wine glass",
  "cup",
  "fork",
  "knife",
  "spoon",
  "bowl",
  "banana",
  "apple",
  "sandwich",
  "orange",
  "broccoli",
  "carrot",
  "hot dog",
  "pizza",
  "donut",
  "cake",
  "chair",
  "sofa",
  "pottedplant",
  "bed",
  "diningtable",
  "toilet",
  "tvmonitor",
  "laptop",
  "mouse",
  "remote",
  "keyboard",
  "cell phone",
  "microwave",
  "oven",
  "toaster",
  "sink",
  "refrigerator",
  "book",
  "clock",
  "vase",
  "scissors",
  "teddy bear",
  "hair drier",
  "toothbrush",
]);

/** Canonical MS-COCO 2017 category ids (1..90 with gaps) aligned index-for-index with COCO_LABELS. */
export const COCO_CATEGORY_IDS = Object.freeze([
  1,
  2,
  3,
  4,
  5,
  6,
  7,
  8,
  9,
  10,
  11,
  13,
  14,
  15,
  16,
  17,
  18,
  19,
  20,
  21,
  22,
  23,
  24,
  25,
  27,
  28,
  31,
  32,
  33,
  34,
  35,
  36,
  37,
  38,
  39,
  40,
  41,
  42,
  43,
  44,
  46,
  47,
  48,
  49,
  50,
  51,
  52,
  53,
  54,
  55,
  56,
  57,
  58,
  59,
  60,
  61,
  62,
  63,
  64,
  65,
  67,
  70,
  72,
  73,
  74,
  75,
  76,
  77,
  78,
  79,
  80,
  81,
  82,
  84,
  85,
  86,
  87,
  88,
  89,
  90,
]);

/** Canonical COCO names for the six labels RT-DETRv2 spells in PascalVOC style. */
export const COCO_CANONICAL_NAMES = Object.freeze({
  motorbike: "motorcycle",
  aeroplane: "airplane",
  sofa: "couch",
  pottedplant: "potted plant",
  diningtable: "dining table",
  tvmonitor: "tv",
});

/** COCO supercategory groups keyed by the checkpoint's literal id2label names. */
export const CLASS_GROUPS = Object.freeze({
  person: ["person"],
  vehicle: ["bicycle", "car", "motorbike", "aeroplane", "bus", "train", "truck", "boat"],
  outdoor: ["traffic light", "fire hydrant", "stop sign", "parking meter", "bench"],
  animal: ["bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe"],
  accessory: ["backpack", "umbrella", "handbag", "tie", "suitcase"],
  sports: [
    "frisbee",
    "skis",
    "snowboard",
    "sports ball",
    "kite",
    "baseball bat",
    "baseball glove",
    "skateboard",
    "surfboard",
    "tennis racket",
  ],
  kitchen: ["bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl"],
  food: [
    "banana",
    "apple",
    "sandwich",
    "orange",
    "broccoli",
    "carrot",
    "hot dog",
    "pizza",
    "donut",
    "cake",
  ],
  furniture: ["chair", "sofa", "pottedplant", "bed", "diningtable", "toilet"],
  electronic: ["tvmonitor", "laptop", "mouse", "remote", "keyboard", "cell phone"],
  appliance: ["microwave", "oven", "toaster", "sink", "refrigerator"],
  indoor: ["book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush"],
});

/** Curated zero-person scenes verified in media/manifest.json and image-provenance/ledger.json. */
export const SAMPLE_PHOTOS = Object.freeze([
  {
    id: "obj-room",
    label: "Bedroom interior",
    path: "media/assets/obj-room.jpg",
    width: 1280,
    height: 854,
    alt:
      "A furnished historic bedroom interior with a wooden bed headboard, potted plant, and chairs",
    creator: "Sgerbic",
    license: "CC BY-SA 4.0",
    expect: ["bed", "chair"],
  },
  {
    id: "obj-cat",
    label: "Cat on a sofa",
    path: "media/assets/obj-cat.jpg",
    width: 1200,
    height: 1600,
    alt: "A black-and-white domestic cat sitting upright on a textured sofa indoors",
    creator: "Smirkybec",
    license: "CC BY-SA 4.0",
    expect: ["cat", "sofa"],
  },
  {
    id: "food-pizza",
    label: "Pizza on a plate",
    path: "media/assets/food-pizza.jpg",
    width: 1280,
    height: 960,
    alt: "A cooked round pizza served on a white ceramic plate beside a metal fork",
    creator: "JIP",
    license: "CC BY-SA 4.0",
    expect: ["pizza", "fork"],
  },
  {
    id: "dog-outdoor",
    label: "Dog on grass",
    path: "media/assets/dog-outdoor.jpg",
    width: 1275,
    height: 978,
    alt: "A dog standing on grass outdoors in front of a wire fence",
    creator: "Collins, Tudor Washington, 1898-1970, photographer",
    license: "CC BY 4.0",
    expect: ["dog"],
  },
  {
    id: "bicycle-object",
    label: "Mountain bike",
    path: "media/assets/bicycle-object.jpg",
    width: 1600,
    height: 1200,
    alt: "A dark mountain bicycle leaning against a stone wall beside light snow",
    creator: "Ingolfson",
    license: "Public domain",
    expect: ["bicycle"],
  },
  {
    id: "fruit-still-life",
    label: "Citrus still life",
    path: "media/assets/fruit-still-life.jpg",
    width: 1600,
    height: 1054,
    alt: "Assorted ripe oranges and citrus fruit arranged closely together on a surface",
    creator: "Scott Bauer, USDA",
    license: "Public domain",
    expect: ["orange"],
  },
  {
    id: "food-salad",
    label: "Salad bowl",
    path: "media/assets/food-salad.jpg",
    width: 1280,
    height: 720,
    alt: "A bowl filled with fresh sliced vegetables, greens, and carrots",
    creator: "Suyash Dwivedi",
    license: "CC BY-SA 4.0",
    expect: ["bowl"],
  },
  {
    id: "night-city",
    label: "Night skyline",
    path: "media/assets/night-city.jpg",
    width: 1600,
    height: 800,
    alt: "Illuminated riverside city buildings reflected in dark water at night",
    creator: "King of Hearts",
    license: "CC BY-SA 3.0",
    expect: ["boat"],
  },
]);

/** Wild robustness stress probes: clean baseline vs downscale, crop, blur, contrast/low-light, JPEG. */
export const ROBUSTNESS_PROBES = Object.freeze([
  {
    id: "baseline",
    label: "Baseline (clean)",
    kind: "clean",
    scale: 1,
    cropFrac: 1,
    filter: "none",
    jpegQuality: null,
  },
  {
    id: "downscale",
    label: "Downscale 50% (resize)",
    kind: "downscale",
    scale: 0.5,
    cropFrac: 1,
    filter: "none",
    jpegQuality: null,
  },
  {
    id: "center-crop",
    label: "Centre crop (65%)",
    kind: "crop",
    scale: 1,
    cropFrac: 0.65,
    filter: "none",
    jpegQuality: null,
  },
  {
    id: "blur",
    label: "Defocus blur (2.5 px)",
    kind: "blur",
    scale: 1,
    cropFrac: 1,
    filter: "blur(2.5px)",
    jpegQuality: null,
  },
  {
    id: "low-light",
    label: "Low light & low contrast",
    kind: "contrast",
    scale: 1,
    cropFrac: 1,
    filter: "brightness(48%) contrast(82%)",
    jpegQuality: null,
  },
  {
    id: "jpeg",
    label: "JPEG compression (q=0.18)",
    kind: "jpeg",
    scale: 1,
    cropFrac: 1,
    filter: "none",
    jpegQuality: 0.18,
  },
]);

// ── Label helpers ────────────────────────────────────────────────────────────────────────────

export function normalizeLabel(label) {
  return String(label ?? "").trim().toLowerCase();
}

export function isCocoLabel(label) {
  return COCO_LABELS.includes(normalizeLabel(label));
}

export function canonicalCocoName(label) {
  const key = normalizeLabel(label);
  return COCO_CANONICAL_NAMES[key] || key;
}

export function cocoCategoryId(label) {
  const idx = COCO_LABELS.indexOf(normalizeLabel(label));
  return idx >= 0 ? COCO_CATEGORY_IDS[idx] : null;
}

export function groupForLabel(label) {
  const key = normalizeLabel(label);
  for (const [group, members] of Object.entries(CLASS_GROUPS)) {
    if (members.includes(key)) return group;
  }
  return "other";
}

/** Deterministic, high-contrast HSL colour keyed by class label (zero raw hex). */
export function colorForLabel(label) {
  const s = normalizeLabel(label);
  let h = 232;
  for (let i = 0; i < s.length; i++) h = (h * 31 + s.charCodeAt(i) * 19) % 360;
  return `hsl(${h} 72% 40%)`;
}

// ── Image dimension guards ───────────────────────────────────────────────────────────────────

export function validateImageDimensions(width, height) {
  const w = Number(width);
  const h = Number(height);
  if (!Number.isFinite(w) || !Number.isFinite(h) || w < 1 || h < 1) {
    return {
      ok: false,
      width: 0,
      height: 0,
      error: "Image has 0×0 (or invalid) dimensions and cannot be processed.",
    };
  }
  return { ok: true, width: Math.round(w), height: Math.round(h), error: null };
}

export function computeBoundedDimensions(width, height, maxEdge = 1280) {
  const check = validateImageDimensions(width, height);
  if (!check.ok) return { width: 0, height: 0, scale: 0 };
  const limit = Math.max(32, Number(maxEdge) || 1280);
  const longest = Math.max(check.width, check.height);
  if (longest <= limit) return { width: check.width, height: check.height, scale: 1 };
  const scale = limit / longest;
  return {
    width: Math.max(1, Math.round(check.width * scale)),
    height: Math.max(1, Math.round(check.height * scale)),
    scale,
  };
}

/** Composite RGBA pixels over opaque white and pack as RGB (RT-DETRv2 expects 3 channels). */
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
    const a = rgba[si + 3] / 255;
    const inv = 1 - a;
    rgb[di] = Math.round(rgba[si] * a + 255 * inv);
    rgb[di + 1] = Math.round(rgba[si + 1] * a + 255 * inv);
    rgb[di + 2] = Math.round(rgba[si + 2] * a + 255 * inv);
  }
  return rgb;
}

// ── Boxes: clamp, normalize, filter, scale ───────────────────────────────────────────────────

/** Clamp a { xmin, ymin, xmax, ymax } box into [0, width] × [0, height] (dims ≤ 0 ⇒ no upper clamp). */
export function clampBox(box, width, height) {
  const W = Math.max(0, Number(width) || 0);
  const H = Math.max(0, Number(height) || 0);
  const num = (v) => (Number.isFinite(Number(v)) ? Number(v) : 0);
  const x1 = num(box?.xmin);
  const y1 = num(box?.ymin);
  const x2 = num(box?.xmax);
  const y2 = num(box?.ymax);
  const loX = Math.min(x1, x2);
  const hiX = Math.max(x1, x2);
  const loY = Math.min(y1, y2);
  const hiY = Math.max(y1, y2);
  const xmin = W > 0 ? Math.min(W, Math.max(0, loX)) : Math.max(0, loX);
  const xmax = W > 0 ? Math.min(W, Math.max(xmin, hiX)) : Math.max(xmin, hiX);
  const ymin = H > 0 ? Math.min(H, Math.max(0, loY)) : Math.max(0, loY);
  const ymax = H > 0 ? Math.min(H, Math.max(ymin, hiY)) : Math.max(ymin, hiY);
  const bw = Math.max(0, xmax - xmin);
  const bh = Math.max(0, ymax - ymin);
  const wasClamped = loX < 0 || loY < 0 || (W > 0 && hiX > W) || (H > 0 && hiY > H);
  return { xmin, ymin, xmax, ymax, width: bw, height: bh, area: bw * bh, wasClamped };
}

/**
 * Normalize raw pipeline output: drop non-finite scores/coords, clamp boxes to the frame, attach
 * stable query rank ids, COCO group, canonical COCO name, and sort by score (desc) then area (desc).
 */
export function normalizeDetections(raw, width = 0, height = 0) {
  if (!Array.isArray(raw)) return [];
  const out = [];
  for (const d of raw) {
    if (!d || typeof d !== "object" || !d.box) continue;
    const score = Number(d.score);
    const coords = [d.box.xmin, d.box.ymin, d.box.xmax, d.box.ymax].map(Number);
    if (!Number.isFinite(score) || coords.some((v) => !Number.isFinite(v))) continue;
    const label = normalizeLabel(d.label) || "unknown";
    const clamped = clampBox(d.box, width, height);
    out.push({
      label,
      cocoName: canonicalCocoName(label),
      group: groupForLabel(label),
      score,
      box: { xmin: clamped.xmin, ymin: clamped.ymin, xmax: clamped.xmax, ymax: clamped.ymax },
      width: clamped.width,
      height: clamped.height,
      area: clamped.area,
      wasClamped: clamped.wasClamped,
    });
  }
  out.sort((a, b) => b.score - a.score || b.area - a.area || a.label.localeCompare(b.label));
  return out.map((d, i) => ({ ...d, id: `det-${i}`, queryRank: i + 1 }));
}

/** Scale detection boxes by a scalar factor (e.g. from bounded frame to original image pixels). */
export function scaleDetections(dets, factor = 1) {
  const f = Number(factor);
  if (!Number.isFinite(f) || f <= 0 || f === 1) {
    return (dets || []).map((d) => ({ ...d, box: { ...d.box } }));
  }
  return (dets || []).map((d) => {
    const box = {
      xmin: d.box.xmin * f,
      ymin: d.box.ymin * f,
      xmax: d.box.xmax * f,
      ymax: d.box.ymax * f,
    };
    const width = Math.max(0, box.xmax - box.xmin);
    const height = Math.max(0, box.ymax - box.ymin);
    return { ...d, box, width, height, area: width * height };
  });
}

function toLabelSet(val) {
  if (!val || val === "all") return null;
  const arr = val instanceof Set ? [...val] : Array.isArray(val) ? val : [val];
  const clean = arr.map(normalizeLabel).filter(Boolean);
  return clean.length ? new Set(clean) : null;
}

export function filterDetections(dets, { threshold = 0, classes = null, groups = null } = {}) {
  const minScore = Number(threshold) || 0;
  const classSet = toLabelSet(classes);
  const groupSet = toLabelSet(groups);
  return (Array.isArray(dets) ? dets : []).filter((d) => {
    if (!d || (Number(d.score) || 0) < minScore) return false;
    if (classSet && !classSet.has(normalizeLabel(d.label))) return false;
    if (groupSet && !groupSet.has(normalizeLabel(d.group || groupForLabel(d.label)))) return false;
    return true;
  });
}

/** Slice the top-K highest-scoring detections (for Top-K query ablation). */
export function topKSlice(dets, k = NUM_QUERIES) {
  const limit = Math.max(0, Math.round(Number(k) || 0));
  if (!Array.isArray(dets) || limit === 0) return [];
  return [...dets]
    .sort((a, b) =>
      (Number(b.score) || 0) - (Number(a.score) || 0) || (b.area || 0) - (a.area || 0)
    )
    .slice(0, limit);
}

// ── Scale, aspect, stride-level & threshold analytics ────────────────────────────────────────

/** MS-COCO object area bucket (in pixels²): small < 32², medium < 96², large ≥ 96². */
export function sizeBucket(area) {
  const a = Number(area) || 0;
  if (a < 32 * 32) return "small";
  if (a < 96 * 96) return "medium";
  return "large";
}

export function aspectBucket(width, height) {
  const w = Math.max(1e-6, Number(width) || 0);
  const h = Math.max(1e-6, Number(height) || 0);
  const r = w / h;
  if (r < 0.8) return "portrait";
  if (r <= 1.25) return "square";
  return "landscape";
}

/**
 * Estimate which RT-DETRv2 hybrid-encoder feature stride (`S8`, `S16`, `S32`) best fits a box's
 * footprint in the 640×640 decoder input space (feat_strides: [8, 16, 32]).
 */
export function strideLevelForBox(box, frameWidth, frameHeight) {
  const fw = Math.max(1, Number(frameWidth) || INPUT_SIZE);
  const fh = Math.max(1, Number(frameHeight) || INPUT_SIZE);
  const bw = Math.max(0, (Number(box?.xmax) || 0) - (Number(box?.xmin) || 0));
  const bh = Math.max(0, (Number(box?.ymax) || 0) - (Number(box?.ymin) || 0));
  const normArea640 = (bw / fw) * (bh / fh) * INPUT_SIZE * INPUT_SIZE;
  if (normArea640 < 64 * 64) return { stride: 8, level: "S8 (fine 80×80)" };
  if (normArea640 < 192 * 192) return { stride: 16, level: "S16 (mid 40×40)" };
  return { stride: 32, level: "S32 (coarse 20×20)" };
}

export function areaBreakdown(dets, frameWidth = 0, frameHeight = 0) {
  const init = () => ({ count: 0, meanScore: 0, labels: [] });
  const acc = { small: init(), medium: init(), large: init() };
  const sums = { small: 0, medium: 0, large: 0 };
  const sets = { small: new Set(), medium: new Set(), large: new Set() };
  for (const d of Array.isArray(dets) ? dets : []) {
    if (!d?.box) continue;
    const b = clampBox(d.box, frameWidth, frameHeight);
    const key = sizeBucket(b.area);
    acc[key].count += 1;
    sums[key] += Number(d.score) || 0;
    sets[key].add(normalizeLabel(d.label));
  }
  for (const key of ["small", "medium", "large"]) {
    acc[key].meanScore = acc[key].count ? sums[key] / acc[key].count : 0;
    acc[key].labels = [...sets[key]].sort();
  }
  return acc;
}

export function aspectBreakdown(dets) {
  const acc = {
    portrait: { count: 0, meanScore: 0 },
    square: { count: 0, meanScore: 0 },
    landscape: { count: 0, meanScore: 0 },
  };
  const sums = { portrait: 0, square: 0, landscape: 0 };
  for (const d of Array.isArray(dets) ? dets : []) {
    if (!d?.box) continue;
    const w = Math.max(0, (d.box.xmax ?? 0) - (d.box.xmin ?? 0));
    const h = Math.max(0, (d.box.ymax ?? 0) - (d.box.ymin ?? 0));
    const key = aspectBucket(w, h);
    acc[key].count += 1;
    sums[key] += Number(d.score) || 0;
  }
  for (const key of ["portrait", "square", "landscape"]) {
    acc[key].meanScore = acc[key].count ? sums[key] / acc[key].count : 0;
  }
  return acc;
}

export function strideBreakdown(dets, frameWidth, frameHeight) {
  const counts = { 8: 0, 16: 0, 32: 0 };
  const sums = { 8: 0, 16: 0, 32: 0 };
  for (const d of Array.isArray(dets) ? dets : []) {
    if (!d?.box) continue;
    const { stride } = strideLevelForBox(d.box, frameWidth, frameHeight);
    counts[stride] += 1;
    sums[stride] += Number(d.score) || 0;
  }
  return [8, 16, 32].map((stride) => ({
    stride,
    label: stride === 8 ? "S8 (80×80)" : stride === 16 ? "S16 (40×40)" : "S32 (20×20)",
    count: counts[stride],
    meanScore: counts[stride] ? sums[stride] / counts[stride] : 0,
  }));
}

export function thresholdSweep(dets, { from = 0.15, to = 0.85, step = 0.1 } = {}) {
  const list = Array.isArray(dets) ? dets : [];
  const rows = [];
  const steps = Math.round((to - from) / step) + 1;
  for (let i = 0; i < steps; i++) {
    const t = Number((from + i * step).toFixed(2));
    const kept = filterDetections(list, { threshold: t });
    const meanScore = kept.length ? kept.reduce((s, d) => s + d.score, 0) / kept.length : 0;
    const classes = new Set(kept.map((d) => d.label)).size;
    rows.push({ threshold: t, count: kept.length, classes, meanScore });
  }
  return rows;
}

export function summarizeClassCounts(dets) {
  const map = new Map();
  for (const d of Array.isArray(dets) ? dets : []) {
    const k = normalizeLabel(d.label);
    const e = map.get(k) || { label: k, group: groupForLabel(k), count: 0, maxScore: 0, sum: 0 };
    e.count += 1;
    e.maxScore = Math.max(e.maxScore, Number(d.score) || 0);
    e.sum += Number(d.score) || 0;
    map.set(k, e);
  }
  return [...map.values()]
    .map((e) => ({
      label: e.label,
      group: e.group,
      count: e.count,
      maxScore: e.maxScore,
      meanScore: e.sum / e.count,
    }))
    .sort((a, b) => b.count - a.count || b.maxScore - a.maxScore || a.label.localeCompare(b.label));
}

// ── IoU, duplicate-overlap audit & greedy-NMS reference ──────────────────────────────────────

export function computeIou(a, b) {
  if (!a || !b) return 0;
  const x1 = Math.max(Number(a.xmin) || 0, Number(b.xmin) || 0);
  const y1 = Math.max(Number(a.ymin) || 0, Number(b.ymin) || 0);
  const x2 = Math.min(Number(a.xmax) || 0, Number(b.xmax) || 0);
  const y2 = Math.min(Number(a.ymax) || 0, Number(b.ymax) || 0);
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  if (inter <= 0) return 0;
  const areaA = Math.max(0, (a.xmax ?? 0) - (a.xmin ?? 0)) *
    Math.max(0, (a.ymax ?? 0) - (a.ymin ?? 0));
  const areaB = Math.max(0, (b.xmax ?? 0) - (b.xmin ?? 0)) *
    Math.max(0, (b.ymax ?? 0) - (b.ymin ?? 0));
  const union = areaA + areaB - inter;
  return union > 0 ? inter / union : 0;
}

export function greedyNms(dets, iouThresh = DEFAULT_DUP_IOU) {
  const sorted = [...(Array.isArray(dets) ? dets : [])].sort((a, b) =>
    (b.score || 0) - (a.score || 0)
  );
  const kept = [];
  const suppressed = [];
  for (const cand of sorted) {
    let killer = null;
    let bestIou = 0;
    for (const k of kept) {
      if (normalizeLabel(k.label) !== normalizeLabel(cand.label)) continue;
      const iou = computeIou(k.box, cand.box);
      if (iou > iouThresh && iou > bestIou) {
        killer = k;
        bestIou = iou;
      }
    }
    if (killer) suppressed.push({ det: cand, by: killer, iou: bestIou });
    else kept.push(cand);
  }
  return { kept, suppressed };
}

export function auditDuplicateOverlaps(dets, { iouThresh = DEFAULT_DUP_IOU } = {}) {
  const list = [...(Array.isArray(dets) ? dets : [])].sort((a, b) =>
    (b.score || 0) - (a.score || 0)
  );
  const pairs = [];
  let sameClassPairs = 0;
  let crossClassPairs = 0;
  let maxSameClassIou = 0;
  for (let i = 0; i < list.length; i++) {
    for (let j = i + 1; j < list.length; j++) {
      const a = list[i];
      const b = list[j];
      const iou = computeIou(a.box, b.box);
      if (iou <= iouThresh) continue;
      const sameClass = normalizeLabel(a.label) === normalizeLabel(b.label);
      if (sameClass) {
        sameClassPairs += 1;
        if (iou > maxSameClassIou) maxSameClassIou = iou;
      } else {
        crossClassPairs += 1;
      }
      pairs.push({ a, b, iou, sameClass });
    }
  }
  pairs.sort((x, y) => Number(y.sameClass) - Number(x.sameClass) || y.iou - x.iou);
  const nms = greedyNms(list, iouThresh);
  return {
    total: list.length,
    sameClassPairs,
    crossClassPairs,
    maxSameClassIou,
    nmsWouldRemove: nms.suppressed.length,
    nmsSuppressed: nms.suppressed,
    pairs,
  };
}

// ── Canvas coordinate mapping & hit-testing ──────────────────────────────────────────────────

export function computeFittedRect(contentW, contentH, boxW, boxH) {
  const cw = Number(contentW) || 0;
  const ch = Number(contentH) || 0;
  const bw = Number(boxW) || 0;
  const bh = Number(boxH) || 0;
  if (cw <= 0 || ch <= 0 || bw <= 0 || bh <= 0) {
    return { left: 0, top: 0, width: 0, height: 0, scale: 0 };
  }
  const scale = Math.min(bw / cw, bh / ch);
  const width = cw * scale;
  const height = ch * scale;
  return { left: (bw - width) / 2, top: (bh - height) / 2, width, height, scale };
}

export function clientToImageCoords(canvasRect, imageW, imageH, clientX, clientY) {
  const fit = computeFittedRect(imageW, imageH, canvasRect?.width, canvasRect?.height);
  if (fit.scale <= 0) return { x: 0, y: 0, inside: false };
  const rx = clientX - (canvasRect.left + fit.left);
  const ry = clientY - (canvasRect.top + fit.top);
  const inside = rx >= 0 && ry >= 0 && rx <= fit.width && ry <= fit.height;
  const x = Math.min(imageW, Math.max(0, rx / fit.scale));
  const y = Math.min(imageH, Math.max(0, ry / fit.scale));
  return { x, y, inside };
}

export function hitTestDetection(x, y, dets) {
  const hits = (Array.isArray(dets) ? dets : []).filter((d) => {
    const b = d?.box;
    return b && x >= b.xmin && x <= b.xmax && y >= b.ymin && y <= b.ymax;
  });
  if (!hits.length) return null;
  hits.sort((a, b) => (a.area || 0) - (b.area || 0) || (b.score || 0) - (a.score || 0));
  return hits[0];
}

export function boxToPercentRect(box, width, height) {
  const W = Math.max(1, Number(width) || 1);
  const H = Math.max(1, Number(height) || 1);
  const b = clampBox(box, W, H);
  return {
    left: (b.xmin / W) * 100,
    top: (b.ymin / H) * 100,
    width: (b.width / W) * 100,
    height: (b.height / H) * 100,
    cx: ((b.xmin + b.width / 2) / W) * 100,
    cy: ((b.ymin + b.height / 2) / H) * 100,
  };
}

// ── Robustness probes (wild/) & v2-vs-v1 parity matcher (multi-model/) ──────────────────────

/**
 * Remap boxes detected on a centred crop (`cropFrac` of fullW × fullH, drawn into cropW × cropH)
 * back into full-image pixel coordinates so IoU can be measured directly against the clean baseline.
 */
export function remapCropDetections(dets, { cropFrac = 1, cropW, cropH, fullW, fullH } = {}) {
  const frac = Math.min(1, Math.max(0.1, Number(cropFrac) || 1));
  const fw = Math.max(1, Number(fullW) || 1);
  const fh = Math.max(1, Number(fullH) || 1);
  const cw = Math.max(1, Number(cropW) || fw * frac);
  const ch = Math.max(1, Number(cropH) || fh * frac);
  const sw = Math.max(1, Math.round(fw * frac));
  const sh = Math.max(1, Math.round(fh * frac));
  const sx = Math.floor((fw - sw) / 2);
  const sy = Math.floor((fh - sh) / 2);
  const scaleX = sw / cw;
  const scaleY = sh / ch;
  return (Array.isArray(dets) ? dets : []).map((d) => {
    const box = {
      xmin: sx + d.box.xmin * scaleX,
      ymin: sy + d.box.ymin * scaleY,
      xmax: sx + d.box.xmax * scaleX,
      ymax: sy + d.box.ymax * scaleY,
    };
    const clamped = clampBox(box, fw, fh);
    return {
      ...d,
      box: { xmin: clamped.xmin, ymin: clamped.ymin, xmax: clamped.xmax, ymax: clamped.ymax },
      width: clamped.width,
      height: clamped.height,
      area: clamped.area,
    };
  });
}

/**
 * Greedy bipartite same-class IoU matcher between reference detections (`baseDets`) and candidate
 * detections (`candDets`). Returns matched pairs with IoU & score delta, plus unmatched items.
 */
export function matchDetectionsByIoU(baseDets, candDets, { iouThresh = 0.3 } = {}) {
  const base = Array.isArray(baseDets) ? baseDets : [];
  const cand = Array.isArray(candDets) ? candDets : [];
  const candidates = [];
  for (let i = 0; i < base.length; i++) {
    for (let j = 0; j < cand.length; j++) {
      if (normalizeLabel(base[i].label) !== normalizeLabel(cand[j].label)) continue;
      const iou = computeIou(base[i].box, cand[j].box);
      if (iou >= iouThresh) candidates.push({ i, j, iou });
    }
  }
  candidates.sort((a, b) => b.iou - a.iou);
  const usedBase = new Set();
  const usedCand = new Set();
  const matched = [];
  for (const c of candidates) {
    if (usedBase.has(c.i) || usedCand.has(c.j)) continue;
    usedBase.add(c.i);
    usedCand.add(c.j);
    const bDet = base[c.i];
    const cDet = cand[c.j];
    matched.push({
      base: bDet,
      cand: cDet,
      iou: c.iou,
      scoreDelta: (Number(cDet.score) || 0) - (Number(bDet.score) || 0),
    });
  }
  const baseOnly = base.filter((_, i) => !usedBase.has(i));
  const candOnly = cand.filter((_, j) => !usedCand.has(j));
  const meanIoU = matched.length ? matched.reduce((s, m) => s + m.iou, 0) / matched.length : 0;
  const meanScoreDelta = matched.length
    ? matched.reduce((s, m) => s + m.scoreDelta, 0) / matched.length
    : 0;
  return {
    matched,
    baseOnly,
    candOnly,
    recall: base.length ? matched.length / base.length : null,
    precision: cand.length ? matched.length / cand.length : null,
    meanIoU,
    meanScoreDelta,
  };
}

/**
 * Head-to-head RT-DETRv2 vs RT-DETR v1 parity diff (shared ResNet-50-vd backbone).
 * Compares matched IoU, confidence shift (v2 - v1), small/medium/large bucket counts, and duplicates.
 */
export function compareDetectorParity(
  v2Dets,
  v1Dets,
  frameWidth = 0,
  frameHeight = 0,
  { iouThresh = 0.4 } = {},
) {
  const v2 = Array.isArray(v2Dets) ? v2Dets : [];
  const v1 = Array.isArray(v1Dets) ? v1Dets : [];
  const match = matchDetectionsByIoU(v1, v2, { iouThresh });
  const v2Buckets = areaBreakdown(v2, frameWidth, frameHeight);
  const v1Buckets = areaBreakdown(v1, frameWidth, frameHeight);
  const v2Audit = auditDuplicateOverlaps(v2, { iouThresh: DEFAULT_DUP_IOU });
  const v1Audit = auditDuplicateOverlaps(v1, { iouThresh: DEFAULT_DUP_IOU });
  return {
    matched: match.matched.map((m) => ({
      v1: m.base,
      v2: m.cand,
      iou: m.iou,
      scoreDelta: m.scoreDelta,
    })),
    v2Only: match.candOnly,
    v1Only: match.baseOnly,
    meanIoU: match.meanIoU,
    meanScoreDelta: match.meanScoreDelta,
    v2Count: v2.length,
    v1Count: v1.length,
    v2Buckets,
    v1Buckets,
    v2Dupes: v2Audit.sameClassPairs,
    v1Dupes: v1Audit.sameClassPairs,
  };
}

// ── Batch image queue (practical/) ───────────────────────────────────────────────────────────

export const QUEUE_STATES = Object.freeze(["queued", "running", "done", "error", "cancelled"]);

export function summarizeQueue(items) {
  const list = Array.isArray(items) ? items : [];
  const counts = Object.fromEntries(QUEUE_STATES.map((s) => [s, 0]));
  let msSum = 0;
  let objects = 0;
  for (const it of list) {
    const st = QUEUE_STATES.includes(it?.status) ? it.status : "queued";
    counts[st] += 1;
    if (st === "done") {
      msSum += Number(it.ms) || 0;
      objects += Array.isArray(it.detections) ? it.detections.length : 0;
    }
  }
  const finished = counts.done + counts.error + counts.cancelled;
  return {
    total: list.length,
    ...counts,
    finished,
    pending: counts.queued + counts.running,
    meanMs: counts.done ? Math.round(msSum / counts.done) : 0,
    objects,
    progress: list.length ? finished / list.length : 0,
  };
}

export function aggregateInventory(items, { threshold = DEFAULT_THRESHOLD, targets = null } = {}) {
  const totals = new Map();
  const perImage = [];
  for (const it of Array.isArray(items) ? items : []) {
    if (it?.status !== "done") continue;
    const kept = filterDetections(it.detections || [], { threshold });
    const counts = {};
    for (const d of kept) {
      const k = normalizeLabel(d.label);
      counts[k] = (counts[k] || 0) + 1;
      const t = totals.get(k) ||
        { label: k, group: groupForLabel(k), count: 0, images: new Set(), maxScore: 0 };
      t.count += 1;
      t.images.add(it.name);
      t.maxScore = Math.max(t.maxScore, Number(d.score) || 0);
      totals.set(k, t);
    }
    perImage.push({
      name: it.name,
      width: it.width,
      height: it.height,
      total: kept.length,
      counts,
      detections: kept,
    });
  }
  const classes = [...totals.values()]
    .map((t) => ({
      label: t.label,
      group: t.group,
      count: t.count,
      images: t.images.size,
      maxScore: t.maxScore,
    }))
    .sort((a, b) => b.count - a.count || a.label.localeCompare(b.label));
  const targetSet = toLabelSet(targets);
  const checklist = targetSet
    ? [...targetSet].map((label) => {
      const hit = classes.find((c) => c.label === label);
      return {
        label,
        found: Boolean(hit),
        total: hit?.count || 0,
        images: hit?.images || 0,
        valid: isCocoLabel(label),
      };
    })
    : [];
  return { classes, perImage, checklist, totalObjects: classes.reduce((s, c) => s + c.count, 0) };
}

// ── Exporters: OWASP formula-safe RFC 4180 CSV, JSON, COCO JSON ──────────────────────────────

/** RFC 4180 CSV cell escaping + OWASP spreadsheet formula-injection neutralisation (=, +, -, @, tab, CR). */
export function escapeCsvCell(value) {
  let s = String(value ?? "");
  if (/^[\t\r\n ]*[=+\-@]|^[\t\r]/.test(s)) s = `'${s}`;
  if (/[",\r\n]/.test(s)) return `"${s.replace(/"/g, '""')}"`;
  return s;
}

function toBatch(detsOrBatch, meta) {
  const isBatch = Array.isArray(detsOrBatch) && detsOrBatch.length > 0 &&
    Array.isArray(detsOrBatch[0]?.detections);
  if (isBatch) return detsOrBatch;
  return [{
    name: meta.name || meta.fileName || "image.jpg",
    width: Number(meta.width) || 0,
    height: Number(meta.height) || 0,
    detections: Array.isArray(detsOrBatch) ? detsOrBatch : [],
  }];
}

export function formatDetectionsCsv(detsOrBatch, meta = {}) {
  const rows = [
    "image,index,label,coco_name,coco_category_id,group,score,xmin,ymin,xmax,ymax,width,height,area_pct,scale_bucket,stride",
  ];
  for (const item of toBatch(detsOrBatch, meta)) {
    const W = Number(item.width) || 0;
    const H = Number(item.height) || 0;
    const frame = W * H;
    (item.detections || []).forEach((d, i) => {
      if (!d?.box) return;
      const b = clampBox(d.box, W, H);
      const { stride } = strideLevelForBox(b, W, H);
      rows.push(
        [
          item.name ?? item.fileName,
          i + 1,
          d.label,
          canonicalCocoName(d.label),
          cocoCategoryId(d.label) ?? "",
          groupForLabel(d.label),
          (Number(d.score) || 0).toFixed(4),
          Math.round(b.xmin),
          Math.round(b.ymin),
          Math.round(b.xmax),
          Math.round(b.ymax),
          Math.round(b.width),
          Math.round(b.height),
          frame ? ((b.area / frame) * 100).toFixed(2) : "",
          sizeBucket(b.area),
          `S${stride}`,
        ].map(escapeCsvCell).join(","),
      );
    });
  }
  return rows.join("\r\n");
}

export function formatInventoryCsv(inventory) {
  const rows = ["label,coco_name,group,count,images,max_score"];
  for (const c of inventory?.classes || []) {
    rows.push(
      [
        c.label,
        canonicalCocoName(c.label),
        c.group,
        c.count,
        c.images,
        (Number(c.maxScore) || 0).toFixed(4),
      ]
        .map(escapeCsvCell)
        .join(","),
    );
  }
  return rows.join("\r\n");
}

export function formatDetectionsJson(detsOrBatch, meta = {}) {
  const items = toBatch(detsOrBatch, meta).map((it) => ({
    image: String(it.name ?? it.fileName ?? "image.jpg"),
    width: Number(it.width) || 0,
    height: Number(it.height) || 0,
    detections: (it.detections || []).filter((d) => d?.box).map((d) => {
      const b = clampBox(d.box, it.width, it.height);
      const { stride } = strideLevelForBox(b, it.width, it.height);
      return {
        label: String(d.label),
        coco_name: canonicalCocoName(d.label),
        score: Number((Number(d.score) || 0).toFixed(4)),
        scale_bucket: sizeBucket(b.area),
        stride,
        box: {
          xmin: Math.round(b.xmin),
          ymin: Math.round(b.ymin),
          xmax: Math.round(b.xmax),
          ymax: Math.round(b.ymax),
        },
      };
    }),
  }));
  return JSON.stringify(
    {
      model: "onnx-community/rtdetr_v2_r50vd-ONNX",
      upstreamModel: UPSTREAM_MODEL,
      architecture: ARCHITECTURE,
      task: TASK,
      dtype: DTYPE,
      device: DEVICE,
      threshold: meta.threshold ?? null,
      generated_at: meta.generatedAt || new Date().toISOString(),
      images: items,
    },
    null,
    2,
  );
}

export function formatCocoJson(detsOrBatch, meta = {}) {
  const images = [];
  const annotations = [];
  const used = new Map();
  let annId = 1;
  toBatch(detsOrBatch, meta).forEach((it, idx) => {
    const W = Math.max(0, Math.round(Number(it.width) || 0));
    const H = Math.max(0, Math.round(Number(it.height) || 0));
    images.push({
      id: idx + 1,
      file_name: String(it.name ?? it.fileName ?? `image-${idx + 1}.jpg`),
      width: W,
      height: H,
    });
    for (const d of it.detections || []) {
      if (!d?.box) continue;
      const b = clampBox(d.box, W, H);
      const label = normalizeLabel(d.label);
      const catId = cocoCategoryId(label) ?? 1000 + used.size;
      if (!used.has(label)) used.set(label, catId);
      const bw = Number(b.width.toFixed(2));
      const bh = Number(b.height.toFixed(2));
      annotations.push({
        id: annId++,
        image_id: idx + 1,
        category_id: catId,
        bbox: [Number(b.xmin.toFixed(2)), Number(b.ymin.toFixed(2)), bw, bh],
        area: Number((bw * bh).toFixed(2)),
        score: Number((Number(d.score) || 0).toFixed(4)),
        iscrowd: 0,
      });
    }
  });
  const categories = [...used.entries()]
    .map(([label, id]) => ({
      id,
      name: canonicalCocoName(label),
      model_label: label,
      supercategory: groupForLabel(label),
    }))
    .sort((a, b) => a.id - b.id);
  return JSON.stringify(
    {
      info: {
        description: meta.description || "RT-DETRv2 R50vd on-device browser detections",
        model: "onnx-community/rtdetr_v2_r50vd-ONNX",
        upstreamModel: UPSTREAM_MODEL,
        license: LICENSE,
        threshold: meta.threshold ?? null,
        date_created: meta.generatedAt || new Date().toISOString(),
      },
      images,
      annotations,
      categories,
    },
    null,
    2,
  );
}

export function formatParityDiffJson(parity, meta = {}) {
  return JSON.stringify(
    {
      stage1: {
        model: "onnx-community/rtdetr_v2_r50vd-ONNX",
        upstreamModel: UPSTREAM_MODEL,
        dtype: DTYPE,
        device: DEVICE,
      },
      stage2: {
        model: "onnx-community/rtdetr_r50vd",
        upstreamModel: STAGE2_UPSTREAM,
        dtype: STAGE2_DTYPE,
        device: DEVICE,
      },
      image: meta.name || "image.jpg",
      threshold: meta.threshold ?? null,
      generated_at: meta.generatedAt || new Date().toISOString(),
      summary: {
        v2Count: parity.v2Count,
        v1Count: parity.v1Count,
        matchedCount: parity.matched.length,
        v2OnlyCount: parity.v2Only.length,
        v1OnlyCount: parity.v1Only.length,
        meanIoU: Number((parity.meanIoU || 0).toFixed(4)),
        meanScoreDelta: Number((parity.meanScoreDelta || 0).toFixed(4)),
        v2Dupes: parity.v2Dupes,
        v1Dupes: parity.v1Dupes,
      },
      matched: parity.matched.map((m) => ({
        label: m.v2.label,
        iou: Number(m.iou.toFixed(4)),
        v2Score: Number(m.v2.score.toFixed(4)),
        v1Score: Number(m.v1.score.toFixed(4)),
        scoreDelta: Number(m.scoreDelta.toFixed(4)),
      })),
      v2Only: parity.v2Only.map((d) => ({
        label: d.label,
        score: Number(d.score.toFixed(4)),
        box: d.box,
      })),
      v1Only: parity.v1Only.map((d) => ({
        label: d.label,
        score: Number(d.score.toFixed(4)),
        box: d.box,
      })),
    },
    null,
    2,
  );
}

/**
 * Determine the next pending detector stage for multi-model/ under concurrent pack loading.
 * Ensures whichever worker finishes first (even Stage 2 before Stage 1) never leaves the other
 * ready stage unrun.
 */
export function nextParityStage({ s1Ready, s2Ready, s1Res, s2Res } = {}) {
  if (s1Ready && !s1Res) return 1;
  if (s2Ready && !s2Res) return 2;
  return 0;
}
