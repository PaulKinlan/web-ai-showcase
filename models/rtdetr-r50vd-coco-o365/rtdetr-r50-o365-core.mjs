// Pure, browser-free helpers + grounded metadata for PekingU/rtdetr_r50vd_coco_o365
// (/models/rtdetr-r50vd-coco-o365/). Zero DOM / Worker / Web API dependencies so every
// clamp, filter, calibration histogram, stride profile, top-K query ablation, aspect/scale
// breakdown, duplicate-overlap audit, batch inventory + area coverage, robustness probe
// IoU/confidence drift metric, O365-vs-COCO cross-model matcher, and OWASP-safe CSV/JSON/COCO-JSON
// exporter is unit-tested under `node --test`.

export const SLUG = "rtdetr-r50vd-coco-o365";
export const UPSTREAM_MODEL = "PekingU/rtdetr_r50vd_coco_o365";
export const ONNX_REPO = "onnx-community/rtdetr_r50vd_coco_o365";
export const ONNX_FILE = "onnx/model_quantized.onnx";
export const ONNX_INT8_FILE = "onnx/model_int8.onnx";
export const TASK = "object-detection";
export const ARCHITECTURE = "RTDetrForObjectDetection";
export const MODEL_TYPE = "rt_detr";
export const LICENSE = "Apache-2.0";
export const DEVICE = "wasm";
export const DTYPE = "q8";
export const SIZE_BYTES = 45_463_461;
export const SIZE_MB = 45.46;
export const FP16_BYTES = 87_976_913;
export const FP16_MB = 87.98;
export const FP32_BYTES = 175_421_119;
export const FP32_MB = 175.42;
export const Q4_BYTES = 146_242_486;
export const Q4_MB = 146.24;
export const BACKBONE = "ResNet-50-vd";
export const BACKBONE_DEPTHS = Object.freeze([3, 4, 6, 3]);
export const ENCODER_IN_CHANNELS = Object.freeze([512, 1024, 2048]);
export const FEAT_STRIDES = Object.freeze([8, 16, 32]);
export const ENCODER_HIDDEN_DIM = 256;
export const D_MODEL = 256;
export const DECODER_LAYERS = 6;
export const INPUT_SIZE = 640;
export const NUM_QUERIES = 300;
export const NUM_CLASSES = 80;
export const DETECTION_FLOOR = 0.15;
export const DEFAULT_THRESHOLD = 0.4;
export const DEFAULT_DUP_IOU = 0.5;
export const MAX_FRAME_EDGE = 1280;

// Stage 2 sibling for multi-model/ head-to-head: COCO-only RT-DETR R50vd (45.46 MB q8 WASM).
export const STAGE2_SLUG = "rtdetr-r50vd";
export const STAGE2_UPSTREAM = "PekingU/rtdetr_r50vd";
export const STAGE2_REPO = "onnx-community/rtdetr_r50vd";
export const STAGE2_TASK = "object-detection";
export const STAGE2_DTYPE = "q8";
export const STAGE2_SIZE_MB = 45.46;
export const STAGE2_LICENSE = "Apache-2.0";
export const COMBINED_SIZE_MB = 90.92;

/** Grounded COCO val2017 evaluation metrics from PekingU/rtdetr_r50vd_coco_o365/README.md. */
export const PAPER_BENCHMARKS = Object.freeze([
  {
    id: "r18",
    label: "RT-DETR-R18 (COCO)",
    paramsM: 20,
    gflops: 60.7,
    ap: 46.5,
    ap50: 63.8,
    apS: 28.4,
    apM: 49.8,
    apL: 63.0,
  },
  {
    id: "r50",
    label: "RT-DETR-R50 (COCO-only)",
    paramsM: 42,
    gflops: 136.0,
    ap: 53.1,
    ap50: 71.3,
    apS: 34.8,
    apM: 58.0,
    apL: 70.0,
  },
  {
    id: "r50-o365",
    label: "RT-DETR-R50vd (O365 → COCO · this model)",
    paramsM: 42,
    gflops: 136.0,
    ap: 55.3,
    ap50: 73.4,
    apS: 37.9,
    apM: 59.9,
    apL: 71.8,
  },
  {
    id: "r101",
    label: "RT-DETR-R101 (COCO-only)",
    paramsM: 76,
    gflops: 259.0,
    ap: 54.3,
    ap50: 72.7,
    apS: 36.0,
    apM: 58.8,
    apL: 72.1,
  },
  {
    id: "r101-o365",
    label: "RT-DETR-R101vd (O365 → COCO)",
    paramsM: 76,
    gflops: 259.0,
    ap: 56.2,
    ap50: 74.6,
    apS: 38.3,
    apM: 60.5,
    apL: 73.5,
  },
]);

/** Multi-scale hybrid encoder feature pyramid strides at 640×640 input resolution. */
export const ENCODER_STRIDE_LEVELS = Object.freeze([
  {
    id: "stride-8",
    stride: 8,
    featureMap: "80 × 80",
    tokens: 6400,
    channels: 512,
    scaleBand: "small (< 32² px)",
  },
  {
    id: "stride-16",
    stride: 16,
    featureMap: "40 × 40",
    tokens: 1600,
    channels: 1024,
    scaleBand: "medium (32² – 96² px)",
  },
  {
    id: "stride-32",
    stride: 32,
    featureMap: "20 × 20",
    tokens: 400,
    channels: 2048,
    scaleBand: "large (≥ 96² px)",
  },
]);

/**
 * Exact 80 contiguous id2label names shipped in onnx-community/rtdetr_r50vd_coco_o365/config.json.
 * NOTE: retains RT-DETR's VOC-style spellings ("motorbike", "aeroplane", "sofa", "pottedplant",
 * "diningtable", "tvmonitor").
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

/** Canonical COCO names for the six labels RT-DETR spells in Pascal VOC style. */
export const COCO_CANONICAL_NAMES = Object.freeze({
  motorbike: "motorcycle",
  aeroplane: "airplane",
  sofa: "couch",
  pottedplant: "potted plant",
  diningtable: "dining table",
  tvmonitor: "tv",
});

/** COCO supercategory groups keyed by RT-DETR's literal id2label strings. */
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

/**
 * Curated zero-person scenes verified in media/manifest.json & image-provenance/ledger.json
 * (`depictsPeople: false`, exact verbatim `creator` and `license` strings from ledger.json).
 */
export const SAMPLE_PHOTOS = Object.freeze([
  {
    id: "obj-room",
    label: "Bedroom interior",
    path: "media/assets/obj-room.jpg",
    width: 1280,
    height: 854,
    alt:
      "A furnished historic bedroom interior with a wooden bed headboard, chairs, sofa, cup, and potted plant",
    creator: "Sgerbic",
    license: "CC-BY-SA-4.0",
    expect: ["bed", "chair", "pottedplant"],
  },
  {
    id: "food-pizza",
    label: "Pizza & tableware",
    path: "media/assets/food-pizza.jpg",
    width: 1280,
    height: 960,
    alt: "A cooked round pizza served on a white ceramic plate beside a metal fork and knife",
    creator: "JIP",
    license: "CC-BY-SA-4.0",
    expect: ["pizza", "fork", "knife"],
  },
  {
    id: "obj-cat",
    label: "Cat on sofa",
    path: "media/assets/obj-cat.jpg",
    width: 1200,
    height: 1600,
    alt: "A black-and-white domestic cat sitting upright on a textured sofa indoors",
    creator: "Smirkybec",
    license: "CC-BY-SA-4.0",
    expect: ["cat", "sofa"],
  },
  {
    id: "bicycle-object",
    label: "Mountain bike",
    path: "media/assets/bicycle-object.jpg",
    width: 1600,
    height: 1200,
    alt: "A dark mountain bicycle leaning against a stone wall beside light snow",
    creator: "Ingolfson",
    license: "Public-Domain",
    expect: ["bicycle"],
  },
  {
    id: "dog-outdoor",
    label: "Dog on grass",
    path: "media/assets/dog-outdoor.jpg",
    width: 1275,
    height: 978,
    alt: "A dog standing on grass outdoors in front of a wire fence",
    creator: "Collins, Tudor Washington, 1898-1970, photographer",
    license: "CC-BY-4.0",
    expect: ["dog"],
  },
  {
    id: "fruit-still-life",
    label: "Citrus cluster",
    path: "media/assets/fruit-still-life.jpg",
    width: 1600,
    height: 1054,
    alt: "Closely packed fresh citrus oranges and grapefruits arranged on a dark surface",
    creator: "Scott Bauer, USDA",
    license: "Public-Domain",
    expect: ["orange"],
  },
  {
    id: "food-salad",
    label: "Vegetable salad",
    path: "media/assets/food-salad.jpg",
    width: 1280,
    height: 720,
    alt: "A bowl of mixed vegetable salad with broccoli and sliced vegetables on a table",
    creator: "Suyash Dwivedi",
    license: "CC-BY-SA-4.0",
    expect: ["bowl"],
  },
  {
    id: "food-sushi",
    label: "Sushi platter",
    path: "media/assets/food-sushi.jpg",
    width: 1024,
    height: 768,
    alt: "Assorted sushi rolls arranged on a dark serving plate",
    creator: "Priscila Guimarães",
    license: "CC-BY-SA-2.0",
    expect: ["bowl"],
  },
  {
    id: "night-city",
    label: "Night skyline",
    path: "media/assets/night-city.jpg",
    width: 1600,
    height: 800,
    alt: "Low-light night skyline panorama of Long Island City across the water",
    creator: "King of Hearts",
    license: "CC-BY-SA-3.0",
    expect: ["boat"],
  },
]);

export const TOP_K_ABLATION_VALUES = Object.freeze([10, 25, 50, 100, 300]);

export const CONFIDENCE_BINS = Object.freeze([
  { id: "0.15-0.30", label: "0.15–0.30", min: 0.15, max: 0.3 },
  { id: "0.30-0.45", label: "0.30–0.45", min: 0.3, max: 0.45 },
  { id: "0.45-0.60", label: "0.45–0.60", min: 0.45, max: 0.6 },
  { id: "0.60-0.75", label: "0.60–0.75", min: 0.6, max: 0.75 },
  { id: "0.75-0.90", label: "0.75–0.90", min: 0.75, max: 0.9 },
  { id: "0.90-1.00", label: "0.90–1.00", min: 0.9, max: 1.01 },
]);

/** Wild robustness degradation probes keeping identical frame coordinates for exact IoU drift. */
export const WILD_DEGRADATION_PROBES = Object.freeze([
  {
    id: "clean",
    label: "Clean baseline (100%)",
    kind: "Baseline",
    description: "Unmodified frame bounded to 1280 px.",
    scale: 1,
    blurPx: 0,
    brightnessPct: 100,
    contrastPct: 100,
    occFraction: 0,
    borderCropFrac: 0,
    jpegDownscale: 1,
  },
  {
    id: "scale-50",
    label: "0.5× downscale",
    kind: "Scale stress",
    description: "Downsamples to 50% then upsamples back before 640×640 preprocessing.",
    scale: 0.5,
    blurPx: 0,
    brightnessPct: 100,
    contrastPct: 100,
    occFraction: 0,
    borderCropFrac: 0,
    jpegDownscale: 1,
  },
  {
    id: "border-crop",
    label: "16% border crop",
    kind: "Context removal",
    description: "Masks the outer 16% frame perimeter so edge objects lose surrounding context.",
    scale: 1,
    blurPx: 0,
    brightnessPct: 100,
    contrastPct: 100,
    occFraction: 0,
    borderCropFrac: 0.16,
    jpegDownscale: 1,
  },
  {
    id: "occ-center",
    label: "28% center occlusion",
    kind: "Occlusion",
    description: "Places a neutral 28% occluder patch across the center of the scene.",
    scale: 1,
    blurPx: 0,
    brightnessPct: 100,
    contrastPct: 100,
    occFraction: 0.28,
    borderCropFrac: 0,
    jpegDownscale: 1,
  },
  {
    id: "blur-3",
    label: "Gaussian blur (3 px)",
    kind: "Optics defocus",
    description: "Applies a 3 px Gaussian blur before the ResNet-50-vd stem.",
    scale: 1,
    blurPx: 3,
    brightnessPct: 100,
    contrastPct: 100,
    occFraction: 0,
    borderCropFrac: 0,
    jpegDownscale: 1,
  },
  {
    id: "low-light",
    label: "Low light (45% brightness)",
    kind: "Illumination",
    description: "Dims exposure to 45% brightness and 92% contrast.",
    scale: 1,
    blurPx: 0,
    brightnessPct: 45,
    contrastPct: 92,
    occFraction: 0,
    borderCropFrac: 0,
    jpegDownscale: 1,
  },
  {
    id: "jpeg-block",
    label: "Heavy blockiness (0.25×)",
    kind: "Compression",
    description: "Quantizes spatial blocks via 0.25× nearest-neighbor resample + contrast boost.",
    scale: 1,
    blurPx: 0,
    brightnessPct: 100,
    contrastPct: 120,
    occFraction: 0,
    borderCropFrac: 0,
    jpegDownscale: 0.25,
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

/** Deterministic high-contrast HSL colour keyed by class label (zero raw hex). */
export function colorForLabel(label) {
  const s = normalizeLabel(label);
  let h = 228;
  for (let i = 0; i < s.length; i++) h = (h * 31 + s.charCodeAt(i) * 17) % 360;
  return `hsl(${h} 72% 40%)`;
}

// ── Image dimension & RGB packing helpers ────────────────────────────────────────────────────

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

export function computeBoundedDimensions(width, height, maxEdge = MAX_FRAME_EDGE) {
  const check = validateImageDimensions(width, height);
  if (!check.ok) return { width: 0, height: 0, scale: 0 };
  const limit = Math.max(32, Number(maxEdge) || MAX_FRAME_EDGE);
  const longest = Math.max(check.width, check.height);
  if (longest <= limit) return { width: check.width, height: check.height, scale: 1 };
  const scale = limit / longest;
  return {
    width: Math.max(1, Math.round(check.width * scale)),
    height: Math.max(1, Math.round(check.height * scale)),
    scale,
  };
}

/** Composite RGBA pixels over opaque white and pack them as RGB (RT-DETR expects 3 channels). */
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

// ── Boxes: clamp, normalize, scale, filter ───────────────────────────────────────────────────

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
  const width_ = Math.max(0, xmax - xmin);
  const height_ = Math.max(0, ymax - ymin);
  const wasClamped = loX < 0 || loY < 0 || (W > 0 && hiX > W) || (H > 0 && hiY > H);
  return {
    xmin,
    ymin,
    xmax,
    ymax,
    width: width_,
    height: height_,
    area: width_ * height_,
    wasClamped,
  };
}

/**
 * Normalize raw pipeline output: drop non-finite values, clamp boxes to frame, attach stable
 * query-rank index, COCO supercategory group, and canonical COCO name.
 */
export function normalizeDetections(raw, width = 0, height = 0) {
  if (!Array.isArray(raw)) return [];
  const out = [];
  for (const d of raw) {
    if (!d || typeof d !== "object" || !d.box) continue;
    const score = Number(d.score);
    if (!Number.isFinite(score)) continue;
    const label = normalizeLabel(d.label) || "unknown";
    const c = clampBox(d.box, width, height);
    out.push({
      label,
      score,
      box: { xmin: c.xmin, ymin: c.ymin, xmax: c.xmax, ymax: c.ymax },
      width: c.width,
      height: c.height,
      area: c.area,
      wasClamped: c.wasClamped,
      group: groupForLabel(label),
      cocoName: canonicalCocoName(label),
    });
  }
  out.sort((a, b) => b.score - a.score || b.area - a.area || a.label.localeCompare(b.label));
  return out.map((d, i) => ({ id: `det-${i}`, index: i, ...d }));
}

export function scaleDetections(dets, factor) {
  const f = Number(factor);
  if (!Array.isArray(dets)) return [];
  if (!Number.isFinite(f) || f <= 0 || f === 1) return dets.map((d) => ({ ...d }));
  return dets.map((d) => {
    if (!d?.box) return { ...d };
    const box = {
      xmin: d.box.xmin * f,
      ymin: d.box.ymin * f,
      xmax: d.box.xmax * f,
      ymax: d.box.ymax * f,
    };
    const w = Math.max(0, box.xmax - box.xmin);
    const h = Math.max(0, box.ymax - box.ymin);
    return { ...d, box, width: w, height: h, area: w * h };
  });
}

function toLabelSet(list) {
  if (list == null) return null;
  if (typeof list === "string") {
    const k = normalizeLabel(list);
    return k && k !== "all" ? new Set([k]) : null;
  }
  const arr = list instanceof Set ? [...list] : Array.isArray(list) ? list : [];
  const set = new Set(arr.map(normalizeLabel).filter(Boolean));
  return set.size ? set : null;
}

export function filterDetections(
  dets,
  { threshold = DEFAULT_THRESHOLD, classes = null, groups = null, topK = null } = {},
) {
  if (!Array.isArray(dets)) return [];
  const thr = Number.isFinite(Number(threshold)) ? Number(threshold) : DEFAULT_THRESHOLD;
  const classSet = toLabelSet(classes);
  const groupSet = toLabelSet(groups);
  const k = topK == null ? Infinity : Math.max(1, Math.round(Number(topK) || 0));
  const pool = Number.isFinite(k) ? dets.slice(0, k) : dets;
  return pool.filter((d) => {
    if (!d?.box) return false;
    const s = Number(d.score);
    if (!Number.isFinite(s) || s < thr) return false;
    const label = normalizeLabel(d.label);
    if (classSet && !classSet.has(label)) return false;
    if (groupSet && !groupSet.has(d.group || groupForLabel(label))) return false;
    return true;
  });
}

// ── Calibration histogram, stride diagnostics, top-K query ablation, aspect & size ───────────

export function summarizeConfidenceHistogram(dets) {
  const list = Array.isArray(dets) ? dets : [];
  const bins = CONFIDENCE_BINS.map((b) => ({ ...b, count: 0 }));
  for (const d of list) {
    const s = Number(d?.score);
    if (!Number.isFinite(s)) continue;
    const bin = bins.find((b) => s >= b.min && s < b.max) ||
      (s >= 0.9 ? bins[bins.length - 1] : null);
    if (bin) bin.count += 1;
  }
  return { bins, total: list.length };
}

/** Map detections onto RT-DETR's 640×640 hybrid encoder strides (8 / 16 / 32) by scaled box area. */
export function strideQueryProfile(dets, width = INPUT_SIZE, height = INPUT_SIZE) {
  const list = Array.isArray(dets) ? dets.filter((d) => d?.box) : [];
  const W = Math.max(1, Number(width) || INPUT_SIZE);
  const H = Math.max(1, Number(height) || INPUT_SIZE);
  const sx = INPUT_SIZE / W;
  const sy = INPUT_SIZE / H;
  const buckets = { "stride-8": [], "stride-16": [], "stride-32": [] };
  for (const d of list) {
    const bw = Math.max(0, (Number(d.box.xmax) - Number(d.box.xmin)) * sx);
    const bh = Math.max(0, (Number(d.box.ymax) - Number(d.box.ymin)) * sy);
    const area640 = bw * bh;
    if (area640 < 32 * 32) buckets["stride-8"].push(d);
    else if (area640 < 96 * 96) buckets["stride-16"].push(d);
    else buckets["stride-32"].push(d);
  }
  return ENCODER_STRIDE_LEVELS.map((lvl) => {
    const arr = buckets[lvl.id];
    return {
      ...lvl,
      count: arr.length,
      meanScore: arr.length ? arr.reduce((s, d) => s + Number(d.score || 0), 0) / arr.length : 0,
      labels: [...new Set(arr.map((d) => normalizeLabel(d.label)))],
    };
  });
}

export function topKQueryAblation(
  dets,
  { threshold = DEFAULT_THRESHOLD, kValues = TOP_K_ABLATION_VALUES } = {},
) {
  const list = Array.isArray(dets) ? dets : [];
  const thr = Number.isFinite(Number(threshold)) ? Number(threshold) : DEFAULT_THRESHOLD;
  return kValues.map((k) => {
    const slice = list.slice(0, k);
    const kept = slice.filter((d) => Number(d?.score) >= thr);
    const audit = auditDuplicateOverlaps(kept, { iouThresh: DEFAULT_DUP_IOU });
    return {
      k,
      candidatesInTopK: slice.length,
      survivingCount: kept.length,
      classes: new Set(kept.map((d) => normalizeLabel(d.label))).size,
      sameClassDupes: audit.sameClassPairs,
      meanScore: kept.length ? kept.reduce((s, d) => s + Number(d.score), 0) / kept.length : 0,
    };
  });
}

export function aspectBucket(width, height) {
  const w = Number(width) || 0;
  const h = Number(height) || 0;
  if (w <= 0 || h <= 0) return "square";
  const ratio = w / h;
  if (ratio > 1.5) return "wide";
  if (ratio > 1.15) return "landscape";
  if (ratio >= 0.85) return "square";
  return "portrait";
}

export function boxAspectBreakdown(dets) {
  const list = Array.isArray(dets) ? dets.filter((d) => d?.box) : [];
  const buckets = { portrait: [], square: [], landscape: [], wide: [] };
  for (const d of list) {
    const w = Math.max(0, Number(d.width) || (Number(d.box.xmax) - Number(d.box.xmin)));
    const h = Math.max(0, Number(d.height) || (Number(d.box.ymax) - Number(d.box.ymin)));
    buckets[aspectBucket(w, h)].push(d);
  }
  const summarize = (arr) => ({
    count: arr.length,
    meanScore: arr.length ? arr.reduce((s, d) => s + Number(d.score || 0), 0) / arr.length : 0,
    labels: [...new Set(arr.map((d) => normalizeLabel(d.label)))],
  });
  return {
    portrait: summarize(buckets.portrait),
    square: summarize(buckets.square),
    landscape: summarize(buckets.landscape),
    wide: summarize(buckets.wide),
  };
}

// ── Geometry: IoU, duplicate-overlap audit, greedy NMS reference ─────────────────────────────

export function computeIou(a, b) {
  const A = a?.box ?? a;
  const B = b?.box ?? b;
  if (!A || !B) return 0;
  const ax1 = Math.min(+A.xmin || 0, +A.xmax || 0);
  const ax2 = Math.max(+A.xmin || 0, +A.xmax || 0);
  const ay1 = Math.min(+A.ymin || 0, +A.ymax || 0);
  const ay2 = Math.max(+A.ymin || 0, +A.ymax || 0);
  const bx1 = Math.min(+B.xmin || 0, +B.xmax || 0);
  const bx2 = Math.max(+B.xmin || 0, +B.xmax || 0);
  const by1 = Math.min(+B.ymin || 0, +B.ymax || 0);
  const by2 = Math.max(+B.ymin || 0, +B.ymax || 0);
  const iw = Math.max(0, Math.min(ax2, bx2) - Math.max(ax1, bx1));
  const ih = Math.max(0, Math.min(ay2, by2) - Math.max(ay1, by1));
  const inter = iw * ih;
  if (inter <= 0) return 0;
  const union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter;
  return union > 0 ? inter / union : 0;
}

export function greedyNms(dets, iouThresh = DEFAULT_DUP_IOU) {
  const list = Array.isArray(dets)
    ? [...dets].sort((a, b) => (+b.score || 0) - (+a.score || 0))
    : [];
  const kept = [];
  const suppressed = [];
  for (const d of list) {
    const victim = kept.find(
      (k) => normalizeLabel(k.label) === normalizeLabel(d.label) && computeIou(k, d) > iouThresh,
    );
    if (victim) suppressed.push({ det: d, by: victim, iou: computeIou(victim, d) });
    else kept.push(d);
  }
  return { kept, suppressed };
}

export function auditDuplicateOverlaps(dets, { iouThresh = DEFAULT_DUP_IOU } = {}) {
  const list = Array.isArray(dets) ? dets.filter((d) => d?.box) : [];
  const thr = Math.max(0, Math.min(1, Number(iouThresh) || 0));
  const pairs = [];
  let maxSameClassIou = 0;
  for (let i = 0; i < list.length; i++) {
    for (let j = i + 1; j < list.length; j++) {
      const iou = computeIou(list[i], list[j]);
      if (iou <= 0) continue;
      const sameClass = normalizeLabel(list[i].label) === normalizeLabel(list[j].label);
      if (sameClass && iou > maxSameClassIou) maxSameClassIou = iou;
      if (iou > thr) pairs.push({ a: list[i], b: list[j], iou, sameClass });
    }
  }
  pairs.sort((p, q) => q.iou - p.iou);
  const nms = greedyNms(list, thr);
  return {
    total: list.length,
    iouThresh: thr,
    pairs,
    sameClassPairs: pairs.filter((p) => p.sameClass).length,
    crossClassPairs: pairs.filter((p) => !p.sameClass).length,
    maxSameClassIou,
    nmsWouldRemove: nms.suppressed.length,
    nmsSuppressed: nms.suppressed,
    duplicateRate: list.length ? nms.suppressed.length / list.length : 0,
  };
}

export function thresholdSweep(dets, { from = 0.15, to = 0.85, step = 0.1 } = {}) {
  const list = Array.isArray(dets) ? dets : [];
  const st = Math.max(0.01, Number(step) || 0.1);
  const rows = [];
  for (let k = 0;; k++) {
    const t = Math.round((from + k * st) * 1000) / 1000;
    if (t > to + 1e-9) break;
    const kept = list.filter((d) => Number(d?.score) >= t);
    rows.push({
      threshold: t,
      count: kept.length,
      classes: new Set(kept.map((d) => normalizeLabel(d.label))).size,
      meanScore: kept.length ? kept.reduce((s, d) => s + Number(d.score), 0) / kept.length : 0,
    });
  }
  return rows;
}

export function sizeBucket(area) {
  const a = Number(area) || 0;
  if (a < 32 * 32) return "small";
  if (a < 96 * 96) return "medium";
  return "large";
}

export function areaBreakdown(dets, width = 0, height = 0) {
  const list = Array.isArray(dets) ? dets.filter((d) => d?.box) : [];
  const frame = Math.max(0, Number(width) || 0) * Math.max(0, Number(height) || 0);
  const buckets = { small: [], medium: [], large: [] };
  for (const d of list) {
    const c = clampBox(d.box, width, height);
    buckets[sizeBucket(c.area)].push({
      ...d,
      area: c.area,
      framePct: frame ? (c.area / frame) * 100 : 0,
    });
  }
  const summarize = (arr) => ({
    count: arr.length,
    meanScore: arr.length ? arr.reduce((s, d) => s + Number(d.score || 0), 0) / arr.length : 0,
    labels: [...new Set(arr.map((d) => normalizeLabel(d.label)))],
  });
  return {
    small: summarize(buckets.small),
    medium: summarize(buckets.medium),
    large: summarize(buckets.large),
    items: [...buckets.small, ...buckets.medium, ...buckets.large],
  };
}

export function summarizeClassCounts(dets, frameWidth = 0, frameHeight = 0) {
  const frame = Math.max(0, Number(frameWidth) || 0) * Math.max(0, Number(frameHeight) || 0);
  const map = new Map();
  for (const d of Array.isArray(dets) ? dets : []) {
    if (!d) continue;
    const label = normalizeLabel(d.label) || "unknown";
    const score = Number(d.score) || 0;
    const area = Number(d.area) || 0;
    const e = map.get(label) || {
      label,
      count: 0,
      maxScore: 0,
      scoreSum: 0,
      areaSum: 0,
      group: groupForLabel(label),
    };
    e.count += 1;
    e.scoreSum += score;
    e.areaSum += area;
    e.maxScore = Math.max(e.maxScore, score);
    map.set(label, e);
  }
  return [...map.values()]
    .map((e) => ({
      label: e.label,
      group: e.group,
      count: e.count,
      maxScore: e.maxScore,
      meanScore: e.scoreSum / e.count,
      areaPct: frame > 0 ? (e.areaSum / frame) * 100 : 0,
    }))
    .sort((a, b) => b.count - a.count || b.maxScore - a.maxScore || a.label.localeCompare(b.label));
}

// ── Fitted-rect coordinate mapping + hit-testing ─────────────────────────────────────────────

export function computeFittedRect(natW, natH, boxW, boxH) {
  const nw = Number(natW) || 0;
  const nh = Number(natH) || 0;
  const bw = Number(boxW) || 0;
  const bh = Number(boxH) || 0;
  if (nw <= 0 || nh <= 0 || bw <= 0 || bh <= 0) {
    return { left: 0, top: 0, width: 0, height: 0, scale: 0 };
  }
  const scale = Math.min(bw / nw, bh / nh);
  const width = nw * scale;
  const height = nh * scale;
  return { left: (bw - width) / 2, top: (bh - height) / 2, width, height, scale };
}

export function clientToImageCoords(rect, natW, natH, clientX, clientY) {
  const fit = computeFittedRect(natW, natH, rect?.width, rect?.height);
  if (!fit.scale) return { x: 0, y: 0, inside: false };
  const lx = Number(clientX) - (Number(rect.left) || 0) - fit.left;
  const ly = Number(clientY) - (Number(rect.top) || 0) - fit.top;
  const x = lx / fit.scale;
  const y = ly / fit.scale;
  const inside = x >= 0 && y >= 0 && x <= natW && y <= natH;
  return { x: Math.min(natW, Math.max(0, x)), y: Math.min(natH, Math.max(0, y)), inside };
}

export function hitTestDetection(x, y, dets) {
  const px = Number(x);
  const py = Number(y);
  if (!Number.isFinite(px) || !Number.isFinite(py) || !Array.isArray(dets)) return null;
  let best = null;
  let bestArea = Infinity;
  for (const d of dets) {
    const b = d?.box;
    if (!b || px < b.xmin || px > b.xmax || py < b.ymin || py > b.ymax) continue;
    const area = Math.max(0, b.xmax - b.xmin) * Math.max(0, b.ymax - b.ymin);
    if (area < bestArea || (area === bestArea && (+d.score || 0) > (+best?.score || 0))) {
      best = d;
      bestArea = area;
    }
  }
  return best;
}

export function boxToPercentRect(box, width, height) {
  const W = Number(width) || 0;
  const H = Number(height) || 0;
  if (W <= 0 || H <= 0) return { left: 0, top: 0, width: 0, height: 0, cx: 0, cy: 0 };
  const c = clampBox(box, W, H);
  return {
    left: (c.xmin / W) * 100,
    top: (c.ymin / H) * 100,
    width: (c.width / W) * 100,
    height: (c.height / H) * 100,
    cx: ((c.xmin + c.width / 2) / W) * 100,
    cy: ((c.ymin + c.height / 2) / H) * 100,
  };
}

// ── Wild Robustness Degradation Probe Matching (IoU + confidence drift) ──────────────────────

export function buildProbeFilter({ blurPx = 0, brightnessPct = 100, contrastPct = 100 } = {}) {
  const parts = [];
  if (Number(brightnessPct) !== 100) parts.push(`brightness(${Math.round(brightnessPct)}%)`);
  if (Number(contrastPct) !== 100) parts.push(`contrast(${Math.round(contrastPct)}%)`);
  if (Number(blurPx) > 0) parts.push(`blur(${Number(blurPx).toFixed(1)}px)`);
  return parts.length ? parts.join(" ") : "none";
}

/**
 * Greedily match baseline detections against probe detections by IoU (preferring same-class first).
 * Computes recall retention, mean matched IoU, mean confidence drift (probe - base), and lost/spurious counts.
 */
export function matchProbeDetections(baselineDets, probeDets, { minIou = 0.3 } = {}) {
  const base = Array.isArray(baselineDets) ? baselineDets.filter((d) => d?.box) : [];
  const probe = Array.isArray(probeDets) ? probeDets.filter((d) => d?.box) : [];
  const candidates = [];
  for (let bi = 0; bi < base.length; bi++) {
    for (let pi = 0; pi < probe.length; pi++) {
      if (normalizeLabel(base[bi].label) !== normalizeLabel(probe[pi].label)) continue;
      const iou = computeIou(base[bi], probe[pi]);
      if (iou >= minIou) candidates.push({ bi, pi, iou });
    }
  }
  candidates.sort((a, b) => b.iou - a.iou);
  const usedBase = new Set();
  const usedProbe = new Set();
  const matched = [];
  for (const c of candidates) {
    if (usedBase.has(c.bi) || usedProbe.has(c.pi)) continue;
    usedBase.add(c.bi);
    usedProbe.add(c.pi);
    const b = base[c.bi];
    const p = probe[c.pi];
    matched.push({
      base: b,
      probe: p,
      iou: c.iou,
      scoreDelta: (Number(p.score) || 0) - (Number(b.score) || 0),
    });
  }
  const missed = base.filter((_, i) => !usedBase.has(i));
  const spurious = probe.filter((_, i) => !usedProbe.has(i));
  const meanIou = matched.length ? matched.reduce((s, m) => s + m.iou, 0) / matched.length : 0;
  const meanConfDrift = matched.length
    ? matched.reduce((s, m) => s + m.scoreDelta, 0) / matched.length
    : 0;
  const recallRetention = base.length ? matched.length / base.length : 1;
  return {
    baselineCount: base.length,
    probeCount: probe.length,
    matchedCount: matched.length,
    missedCount: missed.length,
    spuriousCount: spurious.length,
    recallRetention,
    meanIou,
    meanConfDrift,
    matched,
    missed,
    spurious,
  };
}

// ── Multi-Model Head-to-Head: RT-DETR R50vd (O365 -> COCO) vs RT-DETR R50vd (COCO-only) ──────

/**
 * Compare filtered detections from Stage 1 (O365-pretrained R50vd) vs Stage 2 (COCO-only R50vd)
 * on the identical bounded RGB frame. Matches same-class boxes greedily by IoU >= `iouThresh`
 * and separates O365-only recall gains vs COCO-only boxes plus COCO small-object counts.
 */
export function compareDetectorRuns(o365Dets, cocoDets, { iouThresh = 0.4 } = {}) {
  const aList = Array.isArray(o365Dets) ? o365Dets.filter((d) => d?.box) : [];
  const bList = Array.isArray(cocoDets) ? cocoDets.filter((d) => d?.box) : [];
  const thr = Math.max(0.05, Math.min(0.95, Number(iouThresh) || 0.4));
  const pairs = [];
  for (let i = 0; i < aList.length; i++) {
    for (let j = 0; j < bList.length; j++) {
      if (normalizeLabel(aList[i].label) !== normalizeLabel(bList[j].label)) continue;
      const iou = computeIou(aList[i], bList[j]);
      if (iou >= thr) pairs.push({ i, j, iou });
    }
  }
  pairs.sort((x, y) => y.iou - x.iou);
  const usedA = new Set();
  const usedB = new Set();
  const matched = [];
  for (const p of pairs) {
    if (usedA.has(p.i) || usedB.has(p.j)) continue;
    usedA.add(p.i);
    usedB.add(p.j);
    const o365 = aList[p.i];
    const coco = bList[p.j];
    matched.push({
      label: o365.label,
      o365,
      coco,
      iou: p.iou,
      scoreDelta: (Number(o365.score) || 0) - (Number(coco.score) || 0),
    });
  }
  const o365Only = aList.filter((_, i) => !usedA.has(i));
  const cocoOnly = bList.filter((_, j) => !usedB.has(j));
  const meanIou = matched.length ? matched.reduce((s, m) => s + m.iou, 0) / matched.length : 0;
  const meanScoreDelta = matched.length
    ? matched.reduce((s, m) => s + m.scoreDelta, 0) / matched.length
    : 0;
  const smallCount = (list) => list.filter((d) => sizeBucket(d.area) === "small").length;
  return {
    o365Count: aList.length,
    cocoCount: bList.length,
    matchedCount: matched.length,
    o365OnlyCount: o365Only.length,
    cocoOnlyCount: cocoOnly.length,
    o365SmallCount: smallCount(aList),
    cocoSmallCount: smallCount(bList),
    meanIou,
    meanScoreDelta,
    matched,
    o365Only,
    cocoOnly,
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

/**
 * Aggregate per-class counts, frame area coverage %, and optional target-class checklist across
 * finished queue items at the active threshold.
 */
export function aggregateInventory(items, { threshold = DEFAULT_THRESHOLD, targets = null } = {}) {
  const totals = new Map();
  const perImage = [];
  let totalFramePixels = 0;
  const list = Array.isArray(items) ? items : [];
  for (let idx = 0; idx < list.length; idx++) {
    const it = list[idx];
    if (it?.status !== "done") continue;
    const W = Math.max(0, Number(it.width) || 0);
    const H = Math.max(0, Number(it.height) || 0);
    const frameArea = W * H;
    totalFramePixels += frameArea;
    const kept = filterDetections(it.detections || [], { threshold });
    const counts = {};
    let imageBoxArea = 0;
    const imageKey = it.id != null ? String(it.id) : `${it.name}#${idx}`;
    for (const d of kept) {
      const k = normalizeLabel(d.label);
      const bArea = Number(d.area) || 0;
      imageBoxArea += bArea;
      counts[k] = (counts[k] || 0) + 1;
      const t = totals.get(k) || {
        label: k,
        group: groupForLabel(k),
        count: 0,
        images: new Set(),
        maxScore: 0,
        areaSum: 0,
      };
      t.count += 1;
      t.images.add(imageKey);
      t.maxScore = Math.max(t.maxScore, Number(d.score) || 0);
      t.areaSum += bArea;
      totals.set(k, t);
    }
    perImage.push({
      name: it.name,
      width: W,
      height: H,
      total: kept.length,
      areaCoveragePct: frameArea > 0 ? Math.min(100, (imageBoxArea / frameArea) * 100) : 0,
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
      areaCoveragePct: totalFramePixels > 0 ? (t.areaSum / totalFramePixels) * 100 : 0,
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
  return {
    classes,
    perImage,
    checklist,
    totalObjects: classes.reduce((s, c) => s + c.count, 0),
  };
}

// ── Exporters: OWASP-safe CSV, JSON (with upstreamModel), COCO JSON ──────────────────────────

/** RFC 4180 CSV cell escaping + OWASP spreadsheet formula-injection neutralisation. */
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
    "image,index,label,coco_name,coco_category_id,group,score,xmin,ymin,xmax,ymax,width,height,area_pct",
  ];
  for (const item of toBatch(detsOrBatch, meta)) {
    const W = Number(item.width) || 0;
    const H = Number(item.height) || 0;
    const frame = W * H;
    (item.detections || []).forEach((d, i) => {
      if (!d?.box) return;
      const b = clampBox(d.box, W, H);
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
        ]
          .map(escapeCsvCell)
          .join(","),
      );
    });
  }
  return rows.join("\r\n");
}

export function formatInventoryCsv(inventory) {
  const rows = ["label,coco_name,group,count,images,area_coverage_pct,max_score"];
  for (const c of inventory?.classes || []) {
    rows.push(
      [
        c.label,
        canonicalCocoName(c.label),
        c.group,
        c.count,
        c.images,
        (Number(c.areaCoveragePct) || 0).toFixed(2),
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
    detections: (it.detections || [])
      .filter((d) => d?.box)
      .map((d) => {
        const b = clampBox(d.box, it.width, it.height);
        return {
          label: String(d.label),
          coco_name: canonicalCocoName(d.label),
          score: Number((Number(d.score) || 0).toFixed(4)),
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
      model: "onnx-community/rtdetr_r50vd_coco_o365",
      upstreamModel: UPSTREAM_MODEL,
      license: LICENSE,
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
        description: meta.description ||
          "RT-DETR R50vd (O365 -> COCO) on-device browser detections",
        model: "onnx-community/rtdetr_r50vd_coco_o365",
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

export function formatComparisonJson(payload) {
  return JSON.stringify(
    {
      model: "onnx-community/rtdetr_r50vd_coco_o365",
      upstreamModel: UPSTREAM_MODEL,
      stage2Model: STAGE2_REPO,
      stage2UpstreamModel: STAGE2_UPSTREAM,
      license: LICENSE,
      task: TASK,
      dtype: DTYPE,
      device: DEVICE,
      generated_at: new Date().toISOString(),
      ...payload,
    },
    null,
    2,
  );
}
