// Pure, browser-free helpers + grounded metadata for HUSTVL YOLOS-Small (/models/yolos-small/).
// Zero DOM / Worker / Web API dependencies so every patch-grid calculation, O(N²) attention cost,
// box clamp, filter, duplicate-overlap audit, threshold sweep, fitted-rect hit-test, batch queue,
// resolution-scaling fit, spatial depth band, and CSV/JSON/COCO exporter is unit-testable under Node.

export const SLUG = "yolos-small";
export const UPSTREAM_MODEL = "hustvl/yolos-small";
export const ONNX_REPO = "Xenova/yolos-small";
export const ONNX_FILE = "onnx/model_quantized.onnx";
export const TASK = "object-detection";
export const ARCHITECTURE = "YolosForObjectDetection";
export const MODEL_TYPE = "yolos";
export const LICENSE = "Apache-2.0";
export const DEVICE = "wasm";
export const DTYPE = "q8";
export const SIZE_MB = 56.96;

// Verified ViT-Small architecture values from Xenova/yolos-small/config.json + preprocessor_config.json
export const PATCH_SIZE = 16;
export const HIDDEN_SIZE = 384;
export const INTERMEDIATE_SIZE = 1536;
export const NUM_HEADS = 6;
export const NUM_LAYERS = 12;
export const PARAMS_M = 30.7;
export const NUM_DET_TOKENS = 100;
export const CLS_TOKENS = 1;
export const DEFAULT_SHORT_EDGE = 800;
export const DEFAULT_LONG_EDGE = 1333;
export const DETECTION_FLOOR = 0.15;
export const DEFAULT_THRESHOLD = 0.4;
export const DEFAULT_DUP_IOU = 0.5;

// Stage 2 for multi-model/: Depth Anything v2 Small (onnx-community/depth-anything-v2-small, q8 WASM)
export const STAGE2_UPSTREAM = "depth-anything/Depth-Anything-V2-Small";
export const STAGE2_REPO = "onnx-community/depth-anything-v2-small";
export const STAGE2_TASK = "depth-estimation";
export const STAGE2_DTYPE = "q8";
export const STAGE2_SIZE_MB = 27.26;
export const STAGE2_LICENSE = "Apache-2.0";

/**
 * Exact 80 COCO object classes shipped in Xenova/yolos-small/config.json (excluding the 11 "N/A"
 * gap slots in MS-COCO's 1..90 numbering).
 */
export const COCO_LABELS = Object.freeze([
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
]);

/** Canonical MS-COCO 2017 category ids (1..90 with gaps) matching Xenova/yolos-small/config.json. */
export const COCO_CATEGORY_IDS = Object.freeze([
  1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 27, 28,
  31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55,
  56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 67, 70, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 84,
  85, 86, 87, 88, 89, 90,
]);

/** COCO supercategory groups keyed by Xenova/yolos-small's literal labels. */
export const CLASS_GROUPS = Object.freeze({
  person: ["person"],
  vehicle: ["bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat"],
  outdoor: ["traffic light", "fire hydrant", "stop sign", "parking meter", "bench"],
  animal: ["bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe"],
  accessory: ["backpack", "umbrella", "handbag", "tie", "suitcase"],
  sports: [
    "frisbee", "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket",
  ],
  kitchen: ["bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl"],
  food: ["banana", "apple", "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake"],
  furniture: ["chair", "couch", "potted plant", "bed", "dining table", "toilet"],
  electronic: ["tv", "laptop", "mouse", "remote", "keyboard", "cell phone"],
  appliance: ["microwave", "oven", "toaster", "sink", "refrigerator"],
  indoor: ["book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush"],
});

/** Curated, provenance-ledgered Wikimedia Commons photos (all verified in image-provenance/ledger.json). */
export const SAMPLE_PHOTOS = Object.freeze([
  {
    id: "obj-room",
    label: "Bedroom interior",
    path: "media/assets/obj-room.jpg",
    width: 1280,
    height: 854,
    alt: "A furnished historic bedroom interior with a wooden bed headboard, potted plant, and chairs",
    creator: "Sgerbic",
    license: "CC BY-SA 4.0",
    expect: ["bed", "chair", "potted plant"],
  },
  {
    id: "obj-cat",
    label: "Cat on a couch",
    path: "media/assets/obj-cat.jpg",
    width: 1200,
    height: 1600,
    alt: "A black-and-white domestic cat sitting upright on a textured couch indoors",
    creator: "Smirkybec",
    license: "CC BY-SA 4.0",
    expect: ["cat", "couch"],
  },
  {
    id: "city-street",
    label: "Évora street",
    path: "media/assets/city-street.jpg",
    width: 1063,
    height: 1600,
    alt: "Narrow sunlit cobblestone street lined with whitewashed buildings and parked cars in Évora",
    creator: "Ken & Nyetta",
    license: "CC BY 2.0",
    expect: ["car"],
  },
  {
    id: "market-crowd",
    label: "Market stalls",
    path: "media/assets/market-crowd.jpg",
    width: 1600,
    height: 1213,
    alt: "Crowded outdoor riverside market stalls with shoppers, umbrellas, and vehicles",
    creator: "Francisco Anzola",
    license: "CC BY 3.0",
    expect: ["person", "umbrella"],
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
    id: "people-marathon",
    label: "Marathon runners",
    path: "media/assets/people-marathon.jpg",
    width: 1280,
    height: 855,
    alt: "Several elite women runners competing side by side in the London Marathon",
    creator: "JULIAN MASON",
    license: "CC BY 2.0",
    expect: ["person"],
  },
  {
    id: "dog-outdoor",
    label: "Dog on grass",
    path: "media/assets/dog-outdoor.jpg",
    width: 1275,
    height: 978,
    alt: "A dog standing on grass outdoors in front of a wire fence",
    creator: "Collins, Tudor Washington",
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
]);

/** Grounded architectural comparison against sibling detectors in the showcase. */
export const DETECTOR_COMPARE = Object.freeze([
  {
    name: "YOLOS-Small (this page)",
    backbone: "Pure ViT-Small (16×16 patches, no CNN)",
    decoder: "None — 100 [DET] tokens in 12 encoder layers",
    params: "30.7 M",
    q8MB: "56.96 MB",
    defaultInput: "800 px short side (O(N²) attention)",
  },
  {
    name: "YOLOS-Tiny",
    backbone: "Pure ViT-Tiny (16×16 patches, no CNN)",
    decoder: "None — 100 [DET] tokens (192d, 3 heads)",
    params: "6.5 M",
    q8MB: "~30 MB",
    defaultInput: "512 px short side",
  },
  {
    name: "RT-DETR R50vd",
    backbone: "ResNet-50-vd CNN + AIFI/CCFM hybrid",
    decoder: "6-layer Transformer decoder, 300 queries",
    params: "42 M",
    q8MB: "45.46 MB",
    defaultInput: "Fixed 640×640",
  },
  {
    name: "DETR ResNet-50",
    backbone: "ResNet-50 CNN",
    decoder: "6-layer encoder + 6-layer decoder, 100 queries",
    params: "41 M",
    q8MB: "~43 MB (159 MB fp32)",
    defaultInput: "800 px short side",
  },
]);

export const RESOLUTION_SWEEP_EDGES = Object.freeze([320, 480, 640, 800]);

export const PERTURBATION_PRESETS = Object.freeze([
  { id: "baseline", label: "Baseline (clean)", filter: "none", cropFrac: 1 },
  { id: "low-light", label: "Low light (48%)", filter: "brightness(48%) contrast(90%)", cropFrac: 1 },
  { id: "blur", label: "Defocus blur (3 px)", filter: "blur(3px)", cropFrac: 1 },
  { id: "high-contrast", label: "High contrast + sat", filter: "contrast(165%) saturate(145%)", cropFrac: 1 },
  { id: "center-crop", label: "Tight 60% centre crop", filter: "none", cropFrac: 0.6 },
]);

// ── Label helpers ────────────────────────────────────────────────────────────────────────────

export function normalizeLabel(label) {
  return String(label ?? "").trim().toLowerCase();
}

export function isCocoLabel(label) {
  return COCO_LABELS.includes(normalizeLabel(label));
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
  let h = 234;
  for (let i = 0; i < s.length; i++) h = (h * 33 + s.charCodeAt(i) * 19) % 360;
  return `hsl(${h} 72% 40%)`;
}

// ── ViT patch grid & O(N²) token sequence math ───────────────────────────────────────────────

/**
 * Exact YolosFeatureExtractor resize geometry: scale so shortest side == shortEdge, then clamp
 * longest side to <= longEdge while preserving aspect ratio.
 */
export function computeYolosPreprocessorDims(
  srcW,
  srcH,
  shortEdge = DEFAULT_SHORT_EDGE,
  longEdge = DEFAULT_LONG_EDGE,
) {
  const w = Number(srcW);
  const h = Number(srcH);
  if (!Number.isFinite(w) || !Number.isFinite(h) || w < 1 || h < 1) {
    return { width: 0, height: 0, scale: 0 };
  }
  const sEdge = Math.max(64, Number(shortEdge) || DEFAULT_SHORT_EDGE);
  const lEdge = Math.max(sEdge, Number(longEdge) || Math.round((sEdge * DEFAULT_LONG_EDGE) / DEFAULT_SHORT_EDGE));
  const minSide = Math.min(w, h);
  const maxSide = Math.max(w, h);
  let scale = sEdge / minSide;
  if (maxSide * scale > lEdge) scale = lEdge / maxSide;
  return {
    width: Math.max(PATCH_SIZE, Math.round(w * scale)),
    height: Math.max(PATCH_SIZE, Math.round(h * scale)),
    scale,
  };
}

/**
 * Compute exact ViT-Small patch count, sequence length (1 [CLS] + N patches + 100 [DET]), and
 * quadratic self-attention pair count across all 12 encoder layers.
 */
export function computeVitPatchTelemetry(
  srcW,
  srcH,
  shortEdge = DEFAULT_SHORT_EDGE,
  longEdge = Math.round((Math.max(64, Number(shortEdge) || DEFAULT_SHORT_EDGE) * DEFAULT_LONG_EDGE) / DEFAULT_SHORT_EDGE),
) {
  const dims = computeYolosPreprocessorDims(srcW, srcH, shortEdge, longEdge);
  if (!dims.width || !dims.height) {
    return {
      inputWidth: 0,
      inputHeight: 0,
      cols: 0,
      rows: 0,
      patchCount: 0,
      clsTokens: CLS_TOKENS,
      detTokens: NUM_DET_TOKENS,
      totalTokens: CLS_TOKENS + NUM_DET_TOKENS,
      attentionPairsPerLayer: 0,
      totalAttentionPairs: 0,
      relativePairsTo320: 0,
    };
  }
  const cols = Math.max(1, Math.floor(dims.width / PATCH_SIZE));
  const rows = Math.max(1, Math.floor(dims.height / PATCH_SIZE));
  const patchCount = cols * rows;
  const totalTokens = CLS_TOKENS + patchCount + NUM_DET_TOKENS;
  const attentionPairsPerLayer = totalTokens * totalTokens;
  const totalAttentionPairs = NUM_LAYERS * attentionPairsPerLayer;
  const baseDims = computeYolosPreprocessorDims(srcW, srcH, 320, Math.round((320 * DEFAULT_LONG_EDGE) / DEFAULT_SHORT_EDGE));
  const baseTokens = CLS_TOKENS + Math.floor(baseDims.width / PATCH_SIZE) * Math.floor(baseDims.height / PATCH_SIZE) + NUM_DET_TOKENS;
  const basePairs = NUM_LAYERS * baseTokens * baseTokens;
  return {
    inputWidth: dims.width,
    inputHeight: dims.height,
    cols,
    rows,
    patchCount,
    clsTokens: CLS_TOKENS,
    detTokens: NUM_DET_TOKENS,
    totalTokens,
    attentionPairsPerLayer,
    totalAttentionPairs,
    relativePairsTo320: basePairs > 0 ? totalAttentionPairs / basePairs : 1,
  };
}

// ── Image dimension guards ───────────────────────────────────────────────────────────────────

export function validateImageDimensions(width, height) {
  const w = Number(width);
  const h = Number(height);
  if (!Number.isFinite(w) || !Number.isFinite(h) || w < 1 || h < 1) {
    return { ok: false, width: 0, height: 0, error: "Image has 0×0 (or invalid) dimensions and cannot be processed." };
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

/** Composite RGBA pixels over opaque white and pack them as RGB (YOLOS expects 3 channels). */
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

// ── Boxes: clamp, normalize, filter ──────────────────────────────────────────────────────────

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
  return { xmin, ymin, xmax, ymax, width: width_, height: height_, area: width_ * height_, wasClamped };
}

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
    const box = { xmin: d.box.xmin * f, ymin: d.box.ymin * f, xmax: d.box.xmax * f, ymax: d.box.ymax * f };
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

export function filterDetections(dets, { threshold = DEFAULT_THRESHOLD, classes = null, groups = null } = {}) {
  if (!Array.isArray(dets)) return [];
  const thr = Number.isFinite(Number(threshold)) ? Number(threshold) : DEFAULT_THRESHOLD;
  const classSet = toLabelSet(classes);
  const groupSet = toLabelSet(groups);
  return dets.filter((d) => {
    if (!d?.box) return false;
    const s = Number(d.score);
    if (!Number.isFinite(s) || s < thr) return false;
    const label = normalizeLabel(d.label);
    if (classSet && !classSet.has(label)) return false;
    if (groupSet && !groupSet.has(d.group || groupForLabel(label))) return false;
    return true;
  });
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
  const list = Array.isArray(dets) ? [...dets].sort((a, b) => (+b.score || 0) - (+a.score || 0)) : [];
  const kept = [];
  const suppressed = [];
  for (const d of list) {
    const victim = kept.find((k) => normalizeLabel(k.label) === normalizeLabel(d.label) && computeIou(k, d) > iouThresh);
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

// ── Calibration: threshold sweep + size breakdown ────────────────────────────────────────────

export function thresholdSweep(dets, { from = 0.15, to = 0.85, step = 0.1 } = {}) {
  const list = Array.isArray(dets) ? dets : [];
  const st = Math.max(0.01, Number(step) || 0.1);
  const rows = [];
  for (let k = 0; ; k++) {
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
    buckets[sizeBucket(c.area)].push({ ...d, area: c.area, framePct: frame ? (c.area / frame) * 100 : 0 });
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

export function summarizeClassCounts(dets) {
  const map = new Map();
  for (const d of Array.isArray(dets) ? dets : []) {
    if (!d) continue;
    const label = normalizeLabel(d.label) || "unknown";
    const score = Number(d.score) || 0;
    const e = map.get(label) || { label, count: 0, maxScore: 0, scoreSum: 0, group: groupForLabel(label) };
    e.count += 1;
    e.scoreSum += score;
    e.maxScore = Math.max(e.maxScore, score);
    map.set(label, e);
  }
  return [...map.values()]
    .map((e) => ({ label: e.label, group: e.group, count: e.count, maxScore: e.maxScore, meanScore: e.scoreSum / e.count }))
    .sort((a, b) => b.count - a.count || b.maxScore - a.maxScore || a.label.localeCompare(b.label));
}

// ── Fitted-rect mapping + hit-testing ────────────────────────────────────────────────────────

export function computeFittedRect(natW, natH, boxW, boxH) {
  const nw = Number(natW) || 0;
  const nh = Number(natH) || 0;
  const bw = Number(boxW) || 0;
  const bh = Number(boxH) || 0;
  if (nw <= 0 || nh <= 0 || bw <= 0 || bh <= 0) return { left: 0, top: 0, width: 0, height: 0, scale: 0 };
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
  let totalMegapixels = 0;
  for (const it of Array.isArray(items) ? items : []) {
    if (it?.status !== "done") continue;
    const kept = filterDetections(it.detections || [], { threshold });
    const mp = ((Number(it.width) || 0) * (Number(it.height) || 0)) / 1e6;
    totalMegapixels += mp;
    const counts = {};
    for (const d of kept) {
      const k = normalizeLabel(d.label);
      counts[k] = (counts[k] || 0) + 1;
      const t = totals.get(k) || { label: k, group: groupForLabel(k), count: 0, images: new Set(), maxScore: 0 };
      t.count += 1;
      t.images.add(it.name);
      t.maxScore = Math.max(t.maxScore, Number(d.score) || 0);
      totals.set(k, t);
    }
    perImage.push({
      name: it.name,
      width: it.width,
      height: it.height,
      megapixels: mp,
      total: kept.length,
      densityPerMp: mp > 0 ? kept.length / mp : 0,
      counts,
      detections: kept,
    });
  }
  const classes = [...totals.values()]
    .map((t) => ({ label: t.label, group: t.group, count: t.count, images: t.images.size, maxScore: t.maxScore }))
    .sort((a, b) => b.count - a.count || a.label.localeCompare(b.label));
  const targetSet = toLabelSet(targets);
  const checklist = targetSet
    ? [...targetSet].map((label) => {
        const hit = classes.find((c) => c.label === label);
        return { label, found: Boolean(hit), total: hit?.count || 0, images: hit?.images || 0, valid: isCocoLabel(label) };
      })
    : [];
  const totalObjects = classes.reduce((s, c) => s + c.count, 0);
  return {
    classes,
    perImage,
    checklist,
    totalObjects,
    objectsPerImage: perImage.length ? totalObjects / perImage.length : 0,
    objectsPerMegapixel: totalMegapixels > 0 ? totalObjects / totalMegapixels : 0,
  };
}

// ── Wild: O(N²) resolution scaling & perturbation stress metrics ─────────────────────────────

/**
 * Compare candidate detections against a reference (e.g. 800px or clean baseline) by matching
 * same-class boxes greedily at IoU >= iouThresh.
 */
export function computeRecallVsBaseline(baselineDets, testDets, { iouThresh = 0.45 } = {}) {
  const base = Array.isArray(baselineDets) ? baselineDets.filter((d) => d?.box) : [];
  const test = Array.isArray(testDets) ? testDets.filter((d) => d?.box) : [];
  if (!base.length) {
    return { baselineCount: 0, testCount: test.length, matched: 0, recall: test.length === 0 ? 1 : 0, meanScoreDelta: 0 };
  }
  const used = new Set();
  let matched = 0;
  let scoreDeltaSum = 0;
  for (const b of base) {
    let bestIdx = -1;
    let bestIou = iouThresh;
    for (let i = 0; i < test.length; i++) {
      if (used.has(i)) continue;
      if (normalizeLabel(test[i].label) !== normalizeLabel(b.label)) continue;
      const iou = computeIou(b, test[i]);
      if (iou >= bestIou) {
        bestIou = iou;
        bestIdx = i;
      }
    }
    if (bestIdx >= 0) {
      used.add(bestIdx);
      matched += 1;
      scoreDeltaSum += (Number(test[bestIdx].score) || 0) - (Number(b.score) || 0);
    }
  }
  return {
    baselineCount: base.length,
    testCount: test.length,
    matched,
    recall: matched / base.length,
    meanScoreDelta: matched ? scoreDeltaSum / matched : 0,
  };
}

/**
 * Fit empirical ms ≈ a + b * (T / 1000)² over benchmark rows { totalTokens, ms } so the page
 * shows the real quadratic coefficient and predicted latency curve.
 */
export function computeQuadraticFit(points) {
  const getTokens = (p) => Number(p?.totalTokens ?? p?.patchStats?.totalTokens);
  const list = (Array.isArray(points) ? points : []).filter(
    (p) => Number.isFinite(getTokens(p)) && getTokens(p) > 0 && Number.isFinite(Number(p?.ms)),
  );
  if (!list.length) return { slopePerMillionPairs: 0, interceptMs: 0, rSquared: 0, points: [] };
  const xs = list.map((p) => {
    const t = getTokens(p);
    return (t * t) / 1e6;
  });
  const ys = list.map((p) => Number(p.ms));
  if (list.length === 1) {
    return {
      slopePerMillionPairs: xs[0] > 0 ? ys[0] / xs[0] : 0,
      interceptMs: 0,
      rSquared: 1,
      points: list.map((p, i) => ({ ...p, xMillionPairs: xs[i], predictedMs: ys[i] })),
    };
  }
  const n = xs.length;
  const mx = xs.reduce((a, b) => a + b, 0) / n;
  const my = ys.reduce((a, b) => a + b, 0) / n;
  let num = 0;
  let den = 0;
  for (let i = 0; i < n; i++) {
    num += (xs[i] - mx) * (ys[i] - my);
    den += (xs[i] - mx) * (xs[i] - mx);
  }
  const slope = den > 0 ? num / den : 0;
  const intercept = my - slope * mx;
  let ssRes = 0;
  let ssTot = 0;
  const enriched = list.map((p, i) => {
    const pred = Math.max(0, intercept + slope * xs[i]);
    ssRes += (ys[i] - pred) ** 2;
    ssTot += (ys[i] - my) ** 2;
    return { ...p, xMillionPairs: xs[i], predictedMs: Math.round(pred) };
  });
  return {
    slopePerMillionPairs: slope,
    interceptMs: intercept,
    rSquared: ssTot > 0 ? Math.max(0, 1 - ssRes / ssTot) : 1,
    points: enriched,
  };
}

// ── Multi-model: Per-box relative depth statistics (Depth Anything v2 Small) ─────────────────

/**
 * Sample the 0–255 relative inverse depth buffer inside a detection's bounding box.
 * Uses the inner core (default 70% central region, falling back to full box for tiny boxes) so
 * corner background pixels do not skew the object's median depth.
 */
export function computeBoxDepthStats(grayDepth, width, height, box, { innerFrac = 0.7 } = {}) {
  const W = Math.max(0, Math.round(Number(width) || 0));
  const H = Math.max(0, Math.round(Number(height) || 0));
  if (!grayDepth || !W || !H || grayDepth.length < W * H || !box) {
    return { pixelCount: 0, median: 0, mean: 0, p25: 0, p75: 0, min: 0, max: 0, depthNorm: 0, band: "unknown" };
  }
  const c = clampBox(box, W, H);
  if (c.width < 1 || c.height < 1) {
    return { pixelCount: 0, median: 0, mean: 0, p25: 0, p75: 0, min: 0, max: 0, depthNorm: 0, band: "unknown" };
  }
  const frac = Math.min(1, Math.max(0.25, Number(innerFrac) || 0.7));
  const padX = (c.width * (1 - frac)) / 2;
  const padY = (c.height * (1 - frac)) / 2;
  let x0 = Math.max(0, Math.floor(c.xmin + padX));
  let x1 = Math.min(W - 1, Math.floor(c.xmax - padX));
  let y0 = Math.max(0, Math.floor(c.ymin + padY));
  let y1 = Math.min(H - 1, Math.floor(c.ymax - padY));
  if (x1 < x0) {
    x0 = Math.max(0, Math.floor(c.xmin));
    x1 = Math.min(W - 1, Math.max(x0, Math.floor(c.xmax) - 1));
  }
  if (y1 < y0) {
    y0 = Math.max(0, Math.floor(c.ymin));
    y1 = Math.min(H - 1, Math.max(y0, Math.floor(c.ymax) - 1));
  }

  // Exact 256-bin histogram in O(box area) — zero sort allocation even for large boxes.
  const hist = new Uint32Array(256);
  let count = 0;
  let sum = 0;
  let min = 255;
  let max = 0;
  for (let y = y0; y <= y1; y++) {
    const row = y * W;
    for (let x = x0; x <= x1; x++) {
      const v = grayDepth[row + x] & 0xff;
      hist[v] += 1;
      count += 1;
      sum += v;
      if (v < min) min = v;
      if (v > max) max = v;
    }
  }
  if (!count) {
    return { pixelCount: 0, median: 0, mean: 0, p25: 0, p75: 0, min: 0, max: 0, depthNorm: 0, band: "unknown" };
  }
  const quantile = (q) => {
    const target = Math.max(0, Math.min(count - 1, Math.floor((count - 1) * q)));
    let acc = 0;
    for (let v = 0; v < 256; v++) {
      acc += hist[v];
      if (acc > target) return v;
    }
    return 255;
  };
  const p25 = quantile(0.25);
  const median = quantile(0.5);
  const p75 = quantile(0.75);
  const depthNorm = median / 255;
  return {
    pixelCount: count,
    median,
    mean: sum / count,
    p25,
    p75,
    min,
    max,
    depthNorm,
    band: classifyDepthBand(depthNorm),
  };
}

/** Relative inverse depth (Depth Anything: 1.0 = nearest foreground, 0.0 = farthest background). */
export function classifyDepthBand(depthNorm) {
  const v = Number(depthNorm);
  if (!Number.isFinite(v)) return "unknown";
  if (v >= 0.65) return "foreground";
  if (v >= 0.35) return "mid-ground";
  return "background";
}

/**
 * Combine Stage 1 detections (already in the depth map's pixel space) with Stage 2 depth buffer,
 * returning objects ordered nearest-to-farthest plus band counts.
 */
export function buildSpatialInventory(detections, grayDepth, width, height, { innerFrac = 0.7 } = {}) {
  const items = (Array.isArray(detections) ? detections : [])
    .filter((d) => d?.box)
    .map((d) => {
      const depth = computeBoxDepthStats(grayDepth, width, height, d.box, { innerFrac });
      return { ...d, depth };
    })
    .sort((a, b) => b.depth.median - a.depth.median || b.score - a.score);
  const ranked = items.map((it, idx) => ({ ...it, depthRank: idx + 1 }));
  const bands = { foreground: 0, "mid-ground": 0, background: 0 };
  for (const r of ranked) {
    if (r.depth.band in bands) bands[r.depth.band] += 1;
  }
  return { items: ranked, bands, total: ranked.length };
}

export function formatSpatialCsv(spatialItems, meta = {}) {
  const rows = ["image,depth_rank,label,group,score,depth_band,median_depth_0_255,depth_norm,iqr_p25,iqr_p75,xmin,ymin,xmax,ymax"];
  const name = meta.name || meta.fileName || "image.jpg";
  for (const it of Array.isArray(spatialItems) ? spatialItems : []) {
    const b = it.box || {};
    const d = it.depth || {};
    rows.push([
      name,
      it.depthRank ?? "",
      it.label,
      it.group || groupForLabel(it.label),
      (Number(it.score) || 0).toFixed(4),
      d.band || "unknown",
      d.median ?? 0,
      (Number(d.depthNorm) || 0).toFixed(4),
      d.p25 ?? 0,
      d.p75 ?? 0,
      Math.round(Number(b.xmin) || 0),
      Math.round(Number(b.ymin) || 0),
      Math.round(Number(b.xmax) || 0),
      Math.round(Number(b.ymax) || 0),
    ].map(escapeCsvCell).join(","));
  }
  return rows.join("\r\n");
}

export function formatSpatialJson(spatial, meta = {}) {
  return JSON.stringify({
    stage1_model: "Xenova/yolos-small",
    stage2_model: "onnx-community/depth-anything-v2-small",
    upstream_detector: UPSTREAM_MODEL,
    upstream_depth: STAGE2_UPSTREAM,
    image: meta.name || "image.jpg",
    width: Number(meta.width) || 0,
    height: Number(meta.height) || 0,
    threshold: meta.threshold ?? null,
    bands: spatial?.bands || { foreground: 0, "mid-ground": 0, background: 0 },
    generated_at: meta.generatedAt || new Date().toISOString(),
    objects: (spatial?.items || []).map((it) => ({
      depth_rank: it.depthRank,
      label: it.label,
      group: it.group || groupForLabel(it.label),
      score: Number((Number(it.score) || 0).toFixed(4)),
      depth_band: it.depth?.band,
      median_depth_255: it.depth?.median,
      depth_norm: Number((Number(it.depth?.depthNorm) || 0).toFixed(4)),
      p25: it.depth?.p25,
      p75: it.depth?.p75,
      box: {
        xmin: Math.round(Number(it.box?.xmin) || 0),
        ymin: Math.round(Number(it.box?.ymin) || 0),
        xmax: Math.round(Number(it.box?.xmax) || 0),
        ymax: Math.round(Number(it.box?.ymax) || 0),
      },
    })),
  }, null, 2);
}

// ── Exporters: formula-safe CSV, JSON, COCO JSON ─────────────────────────────────────────────

/** RFC 4180 CSV cell escaping + spreadsheet formula-injection neutralisation (=, +, -, @, tab, CR). */
export function escapeCsvCell(value) {
  let s = String(value ?? "");
  if (/^[\t\r\n ]*[=+\-@\t\r]/.test(s)) s = `'${s}`;
  if (/[",\r\n]/.test(s)) return `"${s.replace(/"/g, '""')}"`;
  return s;
}

function toBatch(detsOrBatch, meta) {
  const isBatch = Array.isArray(detsOrBatch) && detsOrBatch.length > 0 && Array.isArray(detsOrBatch[0]?.detections);
  if (isBatch) return detsOrBatch;
  return [{
    name: meta.name || meta.fileName || "image.jpg",
    width: Number(meta.width) || 0,
    height: Number(meta.height) || 0,
    detections: Array.isArray(detsOrBatch) ? detsOrBatch : [],
  }];
}

export function formatDetectionsCsv(detsOrBatch, meta = {}) {
  const rows = ["image,index,label,coco_category_id,group,score,xmin,ymin,xmax,ymax,width,height,area_pct"];
  for (const item of toBatch(detsOrBatch, meta)) {
    const W = Number(item.width) || 0;
    const H = Number(item.height) || 0;
    const frame = W * H;
    (item.detections || []).forEach((d, i) => {
      if (!d?.box) return;
      const b = clampBox(d.box, W, H);
      rows.push([
        item.name ?? item.fileName,
        i + 1,
        d.label,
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
      ].map(escapeCsvCell).join(","));
    });
  }
  return rows.join("\r\n");
}

export function formatInventoryCsv(inventory) {
  const rows = ["label,group,count,images,max_score"];
  for (const c of inventory?.classes || []) {
    rows.push([c.label, c.group, c.count, c.images, (Number(c.maxScore) || 0).toFixed(4)].map(escapeCsvCell).join(","));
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
      return {
        label: String(d.label),
        coco_category_id: cocoCategoryId(d.label),
        group: groupForLabel(d.label),
        score: Number((Number(d.score) || 0).toFixed(4)),
        box: { xmin: Math.round(b.xmin), ymin: Math.round(b.ymin), xmax: Math.round(b.xmax), ymax: Math.round(b.ymax) },
      };
    }),
  }));
  return JSON.stringify({
    model: "Xenova/yolos-small",
    upstreamModel: UPSTREAM_MODEL,
    task: TASK,
    dtype: DTYPE,
    device: DEVICE,
    threshold: meta.threshold ?? null,
    generated_at: meta.generatedAt || new Date().toISOString(),
    images: items,
  }, null, 2);
}

export function formatCocoJson(detsOrBatch, meta = {}) {
  const images = [];
  const annotations = [];
  const used = new Map();
  let annId = 1;
  toBatch(detsOrBatch, meta).forEach((it, idx) => {
    const W = Math.max(0, Math.round(Number(it.width) || 0));
    const H = Math.max(0, Math.round(Number(it.height) || 0));
    images.push({ id: idx + 1, file_name: String(it.name ?? it.fileName ?? `image-${idx + 1}.jpg`), width: W, height: H });
    for (const d of it.detections || []) {
      if (!d?.box) continue;
      const b = clampBox(d.box, W, H);
      const label = normalizeLabel(d.label);
      const catId = cocoCategoryId(label) ?? (used.has(label) ? used.get(label) : 1000 + used.size);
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
    .map(([label, id]) => ({ id, name: label, supercategory: groupForLabel(label) }))
    .sort((a, b) => a.id - b.id);
  return JSON.stringify({
    info: {
      description: meta.description || "YOLOS-Small on-device browser detections",
      model: "Xenova/yolos-small",
      upstreamModel: UPSTREAM_MODEL,
      license: LICENSE,
      threshold: meta.threshold ?? null,
      date_created: meta.generatedAt || new Date().toISOString(),
    },
    images,
    annotations,
    categories,
  }, null, 2);
}
