// Pure, browser-free domain logic for D-FINE Nano COCO (dfine-nano-coco).
// Grounded in ustc-community/dfine-nano-coco -> onnx-community/dfine_n_coco-ONNX (Apache-2.0):
// DFineForObjectDetection (d_fine, HGNetv2-B0 backbone, d_model 128, 3 decoder layers,
// 2 feature levels, max_num_bins 32 FDR, 300 queries, 640x640 RTDetrImageProcessor, 80 COCO classes).

export const SLUG = "dfine-nano-coco";
export const UPSTREAM_MODEL = "ustc-community/dfine-nano-coco";
export const ONNX_REPO = "onnx-community/dfine_n_coco-ONNX";
export const TINYCLIP_UPSTREAM = "wkcn/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M";
export const TINYCLIP_ONNX_REPO = "onnx-community/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M-ONNX";

export const TASK = "object-detection";
export const FAMILY = "dfine-nano";
export const ARCHITECTURE = "DFineForObjectDetection";
export const MODEL_TYPE = "d_fine";
export const BACKBONE_TYPE = "hgnet_v2";
export const IMAGE_PROCESSOR = "RTDetrImageProcessor";
export const LICENSE_NAME = "Apache-2.0";
export const TINYCLIP_LICENSE = "MIT";

export const INPUT_SIZE = 640;
export const NUM_QUERIES = 300;
export const NUM_CLASSES = 80;
export const D_MODEL = 128;
export const DECODER_LAYERS = 3;
export const NUM_FEATURE_LEVELS = 2;
export const MAX_NUM_BINS = 32;

export const DEVICE = "wasm";
export const DTYPE = "q8";
export const Q8_BYTES = 4477982;
export const Q8_SIZE_MB = 4.48;
export const FP16_BYTES = 7867551;
export const FP16_SIZE_MB = 7.87;
export const FP32_BYTES = 15258358;
export const FP32_SIZE_MB = 15.26;

export const TINYCLIP_Q8_BYTES = 24281512;
export const TINYCLIP_Q8_SIZE_MB = 24.28;
export const COMBINED_Q8_SIZE_MB = 28.76;

export const DETECTION_FLOOR = 0.15;
export const DEFAULT_THRESHOLD = 0.35;
export const DEFAULT_DEDUP_IOU = 0.65;
export const OVERLAP_AUDIT_IOU = 0.45;

export const DTYPE_OPTIONS = Object.freeze([
  Object.freeze({
    id: "q8",
    label: "q8 uint8 (4.48 MB · Recommended)",
    sizeMB: Q8_SIZE_MB,
    bytes: Q8_BYTES,
    file: "onnx/model_quantized.onnx",
  }),
  Object.freeze({
    id: "fp16",
    label: "fp16 Half (7.87 MB)",
    sizeMB: FP16_SIZE_MB,
    bytes: FP16_BYTES,
    file: "onnx/model_fp16.onnx",
  }),
  Object.freeze({
    id: "fp32",
    label: "fp32 Full (15.26 MB)",
    sizeMB: FP32_SIZE_MB,
    bytes: FP32_BYTES,
    file: "onnx/model.onnx",
  }),
]);

export function getDtypeOption(dtype) {
  const key = String(dtype || DTYPE).toLowerCase();
  return DTYPE_OPTIONS.find((opt) => opt.id === key) || DTYPE_OPTIONS[0];
}

// Exact 80 COCO labels from onnx-community/dfine_n_coco-ONNX/config.json (id2label 0..79).
export const COCO_CLASSES = Object.freeze([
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

// Standard MS-COCO 2017 category IDs (1..90 with 11 gap slots) aligned with COCO_CLASSES[0..79].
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

export const COCO_SUPER_GROUPS = Object.freeze({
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

export function normalizeCocoLabel(label) {
  return String(label ?? "").trim().toLowerCase();
}

export function getCocoClassIndex(label) {
  return COCO_CLASSES.indexOf(normalizeCocoLabel(label));
}

export function getCocoCategoryId(label) {
  const idx = getCocoClassIndex(label);
  return idx >= 0 ? COCO_CATEGORY_IDS[idx] : null;
}

export function getClassGroup(label) {
  const key = normalizeCocoLabel(label);
  for (const [group, members] of Object.entries(COCO_SUPER_GROUPS)) {
    if (members.includes(key)) return group;
  }
  return "other";
}

// Verified rights-safe photos strictly from media/manifest.json (exact paths, dims, creators, licenses).
export const PRESET_IMAGES = Object.freeze([
  Object.freeze({
    id: "market-crowd",
    label: "Market Crowd",
    repoPath: "media/assets/market-crowd.jpg",
    alt: "Crowded riverside market stalls with shoppers, umbrellas, and vehicles",
    width: 1600,
    height: 1213,
    creator: "Francisco Anzola",
    license: "CC BY 3.0",
    hint: "person, umbrella, car",
  }),
  Object.freeze({
    id: "obj-room",
    label: "Bedroom Interior",
    repoPath: "media/assets/obj-room.jpg",
    alt: "A furnished bedroom interior",
    width: 1280,
    height: 854,
    creator: "Sgerbic",
    license: "CC BY-SA 4.0",
    hint: "bed, chair, pottedplant",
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
    hint: "pizza, fork, diningtable",
  }),
  Object.freeze({
    id: "city-street",
    label: "Evora Street",
    repoPath: "media/assets/city-street.jpg",
    alt: "Narrow historic cobblestone street in Evora with pedestrians and parked cars",
    width: 1063,
    height: 1600,
    creator: "Ken & Nyetta",
    license: "CC BY 2.0",
    hint: "person, car, handbag",
  }),
  Object.freeze({
    id: "dog-outdoor",
    label: "Dog on Grass",
    repoPath: "media/assets/dog-outdoor.jpg",
    alt: "A dog standing on grass outdoors in front of a wire fence",
    width: 1275,
    height: 978,
    creator: "Collins, Tudor Washington, 1898-1970, photographer",
    license: "CC BY 4.0",
    hint: "dog",
  }),
  Object.freeze({
    id: "bicycle-object",
    label: "Mountain Bike",
    repoPath: "media/assets/bicycle-object.jpg",
    alt: "A dark mountain bike leaning against a wall in the Port of Mainz, Germany",
    width: 1600,
    height: 1200,
    creator: "Ingolfson",
    license: "Public domain",
    hint: "bicycle",
  }),
  Object.freeze({
    id: "obj-cat",
    label: "Cat on Sofa",
    repoPath: "media/assets/obj-cat.jpg",
    alt: "A black-and-white domestic cat sitting",
    width: 1200,
    height: 1600,
    creator: "Smirkybec",
    license: "CC BY-SA 4.0",
    hint: "cat, sofa",
  }),
  Object.freeze({
    id: "people-marathon",
    label: "Marathon Runners",
    repoPath: "media/assets/people-marathon.jpg",
    alt: "Elite women runners at the London Marathon",
    width: 1280,
    height: 855,
    creator: "JULIAN MASON",
    license: "CC BY 2.0",
    hint: "person",
  }),
]);

// Curated high-contrast RGB tuples for bounding boxes & chips (zero raw hex).
export const CLASS_PALETTE = Object.freeze([
  Object.freeze([63, 53, 232]),
  Object.freeze([14, 122, 95]),
  Object.freeze([196, 86, 18]),
  Object.freeze([156, 39, 134]),
  Object.freeze([22, 132, 148]),
  Object.freeze([180, 35, 24]),
  Object.freeze([111, 66, 193]),
  Object.freeze([52, 94, 132]),
]);

export function colorRgbForLabel(label) {
  const s = normalizeCocoLabel(label);
  let h = 23;
  for (let i = 0; i < s.length; i += 1) {
    h = (h * 31 + s.charCodeAt(i)) >>> 0;
  }
  return CLASS_PALETTE[h % CLASS_PALETTE.length];
}

export function rgbToCss(rgb, alpha = 1) {
  const [r, g, b] = rgb || CLASS_PALETTE[0];
  return alpha < 1 ? `rgb(${r} ${g} ${b} / ${alpha})` : `rgb(${r} ${g} ${b})`;
}

// ── Image Dimension & Pixel Prep Helpers ──────────────────────────────────────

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

export function computeBoundedDimensions(width, height, maxEdge = INPUT_SIZE) {
  const check = validateImageDimensions(width, height);
  if (!check.ok) return { width: 0, height: 0, scale: 0 };
  const limit = Math.max(32, Number(maxEdge) || INPUT_SIZE);
  const longest = Math.max(check.width, check.height);
  if (longest <= limit) return { width: check.width, height: check.height, scale: 1 };
  const scale = limit / longest;
  return {
    width: Math.max(1, Math.round(check.width * scale)),
    height: Math.max(1, Math.round(check.height * scale)),
    scale,
  };
}

export function flattenRgbaToWhiteRgb(rgba, width, height) {
  const check = validateImageDimensions(width, height);
  if (!check.ok) throw new Error(check.error);
  const pixelCount = check.width * check.height;
  if (!rgba || rgba.length < pixelCount * 4) {
    throw new Error(`Invalid RGBA buffer length (${rgba?.length ?? 0} < ${pixelCount * 4}).`);
  }
  const rgb = new Uint8ClampedArray(pixelCount * 3);
  for (let i = 0, j = 0; i < pixelCount; i += 1, j += 3) {
    const k = i * 4;
    const a = rgba[k + 3] / 255;
    const inv = 1 - a;
    rgb[j] = Math.round(rgba[k] * a + 255 * inv);
    rgb[j + 1] = Math.round(rgba[k + 1] * a + 255 * inv);
    rgb[j + 2] = Math.round(rgba[k + 2] * a + 255 * inv);
  }
  return rgb;
}

// ── Box Clamping, IoU, Overlap Audit & Post-Processing ────────────────────────

export function clampBox(box, width, height) {
  const check = validateImageDimensions(width, height);
  if (!check.ok || !box) return null;
  const rawX1 = Number(box.xmin);
  const rawY1 = Number(box.ymin);
  const rawX2 = Number(box.xmax);
  const rawY2 = Number(box.ymax);
  if (![rawX1, rawY1, rawX2, rawY2].every(Number.isFinite)) return null;

  const x1 = Math.max(0, Math.min(check.width, Math.min(rawX1, rawX2)));
  const y1 = Math.max(0, Math.min(check.height, Math.min(rawY1, rawY2)));
  const x2 = Math.max(0, Math.min(check.width, Math.max(rawX1, rawX2)));
  const y2 = Math.max(0, Math.min(check.height, Math.max(rawY1, rawY2)));
  if (x2 - x1 < 1 || y2 - y1 < 1) return null;

  const wasClamped = rawX1 < 0 || rawY1 < 0 || rawX2 > check.width || rawY2 > check.height;
  return {
    box: {
      xmin: Math.round(x1),
      ymin: Math.round(y1),
      xmax: Math.round(x2),
      ymax: Math.round(y2),
    },
    normBox: [x1 / check.width, y1 / check.height, x2 / check.width, y2 / check.height],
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

export function dedupSameClassDetections(detections, iouThreshold = DEFAULT_DEDUP_IOU) {
  const sorted = [...(Array.isArray(detections) ? detections : [])].sort(
    (a, b) => (b.score || 0) - (a.score || 0),
  );
  const kept = [];
  const suppressed = [];
  for (const det of sorted) {
    let dupOf = null;
    for (const prev of kept) {
      if (prev.label !== det.label) continue;
      const iou = computeBoxIoU(prev.box, det.box);
      if (iou >= iouThreshold) {
        dupOf = { label: prev.label, score: prev.score, iou };
        break;
      }
    }
    if (dupOf) suppressed.push({ ...det, dupOf });
    else kept.push(det);
  }
  return { kept, suppressed };
}

export function postProcessDetections(
  rawDetections,
  width,
  height,
  {
    threshold = DEFAULT_THRESHOLD,
    dedupIou = DEFAULT_DEDUP_IOU,
    enableDedup = false,
    allowedClasses = null,
    maxDetections = 100,
  } = {},
) {
  const check = validateImageDimensions(width, height);
  if (!check.ok) {
    return {
      detections: [],
      suppressed: [],
      nanCount: 0,
      clampedCount: 0,
      totalBeforeFilter: 0,
    };
  }
  const floor = Math.max(0.05, Math.min(0.95, Number(threshold) || DEFAULT_THRESHOLD));
  const areaTotal = check.width * check.height;
  const allowSet = allowedClasses && allowedClasses.size > 0 ? allowedClasses : null;

  let nanCount = 0;
  let clampedCount = 0;
  const candidates = [];

  for (const raw of Array.isArray(rawDetections) ? rawDetections : []) {
    const score = Number(raw?.score);
    if (!Number.isFinite(score)) {
      nanCount += 1;
      continue;
    }
    const label = String(raw?.label ?? "").trim();
    if (!label || label.toLowerCase() === "none") continue;
    const clamped = clampBox(raw?.box, check.width, check.height);
    if (!clamped) {
      if (
        raw?.box &&
        ![raw.box.xmin, raw.box.ymin, raw.box.xmax, raw.box.ymax].every((v) =>
          Number.isFinite(Number(v))
        )
      ) {
        nanCount += 1;
      }
      continue;
    }
    if (clamped.wasClamped) clampedCount += 1;
    if (score < floor) continue;
    if (allowSet && !allowSet.has(label)) continue;

    const bw = clamped.box.xmax - clamped.box.xmin;
    const bh = clamped.box.ymax - clamped.box.ymin;
    candidates.push({
      label,
      group: getClassGroup(label),
      categoryId: getCocoCategoryId(label),
      score,
      box: clamped.box,
      normBox: clamped.normBox,
      boxWidth: bw,
      boxHeight: bh,
      areaPct: areaTotal > 0 ? ((bw * bh) / areaTotal) * 100 : 0,
      aspectRatio: bh > 0 ? bw / bh : 1,
      rgb: colorRgbForLabel(label),
    });
  }

  candidates.sort((a, b) => b.score - a.score);
  const { kept, suppressed } = enableDedup
    ? dedupSameClassDetections(candidates, dedupIou)
    : { kept: candidates, suppressed: [] };

  const detections = kept.slice(0, Math.max(1, maxDetections));
  return {
    detections,
    suppressed,
    nanCount,
    clampedCount,
    totalBeforeFilter: candidates.length,
  };
}

/**
 * Audit overlapping bounding boxes across all pairs (both same-class near-duplicates and
 * cross-class spatial overlaps) so visitors can inspect DETR duplicate suppression behavior.
 */
export function auditOverlapPairs(detections, minIoU = OVERLAP_AUDIT_IOU) {
  const list = Array.isArray(detections) ? detections : [];
  const pairs = [];
  for (let i = 0; i < list.length; i += 1) {
    for (let j = i + 1; j < list.length; j += 1) {
      const a = list[i];
      const b = list[j];
      const iou = computeBoxIoU(a.box, b.box);
      if (iou >= minIoU) {
        pairs.push({
          indexA: i,
          indexB: j,
          labelA: a.label,
          labelB: b.label,
          scoreA: a.score,
          scoreB: b.score,
          iou,
          sameClass: normalizeCocoLabel(a.label) === normalizeCocoLabel(b.label),
        });
      }
    }
  }
  pairs.sort((x, y) => y.iou - x.iou);
  return {
    pairs,
    sameClassCount: pairs.filter((p) => p.sameClass).length,
    crossClassCount: pairs.filter((p) => !p.sameClass).length,
  };
}

// ── Threshold Sweep, Geometry Histograms & Precision Comparison (Basics) ──────

export const SWEEP_THRESHOLDS = Object.freeze([0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85]);

export function computeThresholdSweep(
  rawDetections,
  width,
  height,
  thresholds = SWEEP_THRESHOLDS,
) {
  return thresholds.map((thr) => {
    const proc = postProcessDetections(rawDetections, width, height, {
      threshold: thr,
      enableDedup: false,
    });
    const scores = proc.detections.map((d) => d.score);
    const meanScore = scores.length > 0 ? scores.reduce((s, v) => s + v, 0) / scores.length : 0;
    const minScore = scores.length > 0 ? Math.min(...scores) : 0;
    const classes = new Set(proc.detections.map((d) => d.label));
    return {
      threshold: Number(thr.toFixed(2)),
      total: proc.detections.length,
      uniqueClasses: classes.size,
      meanScore,
      minScore,
    };
  });
}

export function computeBoxGeometryHistogram(detections) {
  const list = Array.isArray(detections) ? detections : [];
  const areaBuckets = [
    { id: "tiny", label: "Tiny (<1%)", count: 0 },
    { id: "small", label: "Small (1–5%)", count: 0 },
    { id: "medium", label: "Medium (5–20%)", count: 0 },
    { id: "large", label: "Large (>20%)", count: 0 },
  ];
  const aspectBuckets = [
    { id: "tall", label: "Tall (<0.75)", count: 0 },
    { id: "square", label: "Square (0.75–1.35)", count: 0 },
    { id: "wide", label: "Wide (>1.35)", count: 0 },
  ];

  for (const d of list) {
    const area = Number(d?.areaPct) || 0;
    if (area < 1) areaBuckets[0].count += 1;
    else if (area < 5) areaBuckets[1].count += 1;
    else if (area < 20) areaBuckets[2].count += 1;
    else areaBuckets[3].count += 1;

    const ar = Number(d?.aspectRatio) || 1;
    if (ar < 0.75) aspectBuckets[0].count += 1;
    else if (ar <= 1.35) aspectBuckets[1].count += 1;
    else aspectBuckets[2].count += 1;
  }

  return { total: list.length, areaBuckets, aspectBuckets };
}

/**
 * Compare candidate precision (e.g., q8) against reference detections (e.g., fp32 or fp16)
 * via greedy same-class IoU >= 0.5 matching.
 */
export function computePrecisionDelta(referenceDets, candidateDets, matchIou = 0.5) {
  const refList = Array.isArray(referenceDets) ? referenceDets : [];
  const candList = Array.isArray(candidateDets) ? candidateDets : [];
  const used = new Set();
  const matches = [];

  for (const r of refList) {
    let bestIdx = -1;
    let bestIoU = 0;
    for (let j = 0; j < candList.length; j += 1) {
      if (used.has(j)) continue;
      if (normalizeCocoLabel(candList[j].label) !== normalizeCocoLabel(r.label)) continue;
      const iou = computeBoxIoU(r.box, candList[j].box);
      if (iou >= matchIou && iou > bestIoU) {
        bestIoU = iou;
        bestIdx = j;
      }
    }
    if (bestIdx >= 0) {
      used.add(bestIdx);
      matches.push({
        label: r.label,
        refScore: r.score,
        candScore: candList[bestIdx].score,
        scoreDelta: candList[bestIdx].score - r.score,
        iou: bestIoU,
      });
    }
  }

  const matchedCount = matches.length;
  const retentionRate = refList.length > 0 ? matchedCount / refList.length : 1;
  const meanIoU = matchedCount > 0 ? matches.reduce((s, m) => s + m.iou, 0) / matchedCount : 0;
  const meanAbsScoreDelta = matchedCount > 0
    ? matches.reduce((s, m) => s + Math.abs(m.scoreDelta), 0) / matchedCount
    : 0;

  return {
    refCount: refList.length,
    candCount: candList.length,
    matchedCount,
    retentionRate,
    meanIoU,
    meanAbsScoreDelta,
    matches,
  };
}

// ── Class Counts & Batch COCO Inventory (Overview + Practical) ────────────────

export function aggregateClassCounts(detections) {
  const map = new Map();
  for (const d of Array.isArray(detections) ? detections : []) {
    const label = String(d?.label ?? "").trim();
    if (!label) continue;
    const score = Number(d?.score) || 0;
    const entry = map.get(label) || {
      label,
      group: getClassGroup(label),
      categoryId: getCocoCategoryId(label),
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
      group: e.group,
      categoryId: e.categoryId,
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
      nanCount: Number(p?.nanCount) || 0,
      objectCount: dets.length,
      distinctClasses: counts.length,
      topClasses: counts
        .slice(0, 4)
        .map((c) => `${c.label} (${c.count})`)
        .join("; ") || "None",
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

export function buildCocoBatchPayload(photoResults) {
  const photos = Array.isArray(photoResults) ? photoResults : [];
  const images = [];
  const annotations = [];
  const usedCatIds = new Set();
  let annId = 1;

  photos.forEach((p, idx) => {
    const imageId = idx + 1;
    images.push({
      id: imageId,
      file_name: String(p?.name || `photo-${imageId}`),
      width: Number(p?.width) || 0,
      height: Number(p?.height) || 0,
      latency_ms: Number(p?.ms) || 0,
    });
    for (const d of Array.isArray(p?.detections) ? p.detections : []) {
      const catId = getCocoCategoryId(d.label) ?? 0;
      usedCatIds.add(catId);
      const x = Math.round(d.box.xmin);
      const y = Math.round(d.box.ymin);
      const w = Math.max(1, Math.round(d.box.xmax - d.box.xmin));
      const h = Math.max(1, Math.round(d.box.ymax - d.box.ymin));
      annotations.push({
        id: annId++,
        image_id: imageId,
        category_id: catId,
        category_name: d.label,
        score: Number((d.score || 0).toFixed(4)),
        bbox: [x, y, w, h],
        area: w * h,
        iscrowd: 0,
      });
    }
  });

  const categories = COCO_CLASSES.map((name, i) => ({
    id: COCO_CATEGORY_IDS[i],
    name,
    supercategory: getClassGroup(name),
  })).filter((c) => usedCatIds.has(c.id));

  return { images, annotations, categories };
}

// ── Wild Resolution Sweep & Perturbation Robustness Helpers ───────────────────

export const RESOLUTION_SWEEP_SIZES = Object.freeze([320, 480, 640]);

export const PERTURBATION_PRESETS = Object.freeze([
  Object.freeze({ id: "baseline", label: "Baseline (clean 640 px)", kind: "none" }),
  Object.freeze({ id: "low-light", label: "Low light (42% brightness)", kind: "filter" }),
  Object.freeze({ id: "blur", label: "Gaussian blur (3 px)", kind: "filter" }),
  Object.freeze({ id: "hflip", label: "Horizontal mirror flip", kind: "flip" }),
  Object.freeze({ id: "center-crop", label: "Tight 60% center crop", kind: "crop" }),
]);

/**
 * Remap boxes produced on a transformed canvas (e.g. horizontal flip or center crop)
 * back into normalized [0, 1] coordinates of the original unperturbed image.
 */
export function remapPerturbedDetectionsToOriginal(
  detections,
  perturbationId,
  canvasWidth,
  canvasHeight,
  origWidth,
  origHeight,
) {
  const cw = Math.max(1, Number(canvasWidth) || 1);
  const ch = Math.max(1, Number(canvasHeight) || 1);
  const ow = Math.max(1, Number(origWidth) || 1);
  const oh = Math.max(1, Number(origHeight) || 1);

  return (Array.isArray(detections) ? detections : []).map((d) => {
    let nx1 = d.box.xmin / cw;
    let ny1 = d.box.ymin / ch;
    let nx2 = d.box.xmax / cw;
    let ny2 = d.box.ymax / ch;

    if (perturbationId === "hflip") {
      const fx1 = 1 - nx2;
      const fx2 = 1 - nx1;
      nx1 = fx1;
      nx2 = fx2;
    } else if (perturbationId === "center-crop") {
      const cropFrac = 0.6;
      const off = (1 - cropFrac) / 2;
      nx1 = off + nx1 * cropFrac;
      nx2 = off + nx2 * cropFrac;
      ny1 = off + ny1 * cropFrac;
      ny2 = off + ny2 * cropFrac;
    }

    const box = {
      xmin: Math.round(nx1 * ow),
      ymin: Math.round(ny1 * oh),
      xmax: Math.round(nx2 * ow),
      ymax: Math.round(ny2 * oh),
    };
    return { ...d, box, normBox: [nx1, ny1, nx2, ny2] };
  });
}

export function computeRecallVsBaseline(
  baselineDets,
  candidateDets,
  { matchIou = 0.45 } = {},
) {
  const base = Array.isArray(baselineDets) ? baselineDets : [];
  const cand = Array.isArray(candidateDets) ? candidateDets : [];
  if (!base.length) {
    return {
      matched: 0,
      baselineCount: 0,
      recall: cand.length === 0 ? 1 : 0,
      meanScoreDrift: 0,
      meanIoU: 0,
    };
  }

  const used = new Set();
  let matched = 0;
  let scoreDriftSum = 0;
  let iouSum = 0;

  for (const b of base) {
    let bestIdx = -1;
    let bestIoU = 0;
    for (let i = 0; i < cand.length; i += 1) {
      if (used.has(i)) continue;
      if (normalizeCocoLabel(cand[i].label) !== normalizeCocoLabel(b.label)) continue;
      const iou = computeBoxIoU(b.box, cand[i].box);
      if (iou >= matchIou && iou > bestIoU) {
        bestIoU = iou;
        bestIdx = i;
      }
    }
    if (bestIdx >= 0) {
      used.add(bestIdx);
      matched += 1;
      scoreDriftSum += (cand[bestIdx].score || 0) - (b.score || 0);
      iouSum += bestIoU;
    }
  }

  return {
    matched,
    baselineCount: base.length,
    recall: matched / base.length,
    meanScoreDrift: matched > 0 ? scoreDriftSum / matched : 0,
    meanIoU: matched > 0 ? iouSum / matched : 0,
  };
}

// ── Multi-Model Stage 2 TinyCLIP Prompt Presets ───────────────────────────────

export const ATTRIBUTE_TAXONOMY_PRESETS = Object.freeze([
  Object.freeze({
    id: "material",
    label: "Materials & finishes",
    candidates: ["wooden", "metallic", "fabric", "glass or ceramic", "plastic", "stone"],
  }),
  Object.freeze({
    id: "style",
    label: "Style & era",
    candidates: ["vintage", "modern minimalist", "cozy rustic", "industrial", "sporty", "luxury"],
  }),
  Object.freeze({
    id: "vehicle-fine",
    label: "Fine-grained object role",
    candidates: [
      "delivery vehicle",
      "city pedestrian",
      "street vendor umbrella",
      "wooden furniture",
      "fresh food",
      "family pet",
    ],
  }),
]);

export function parseCandidateLabels(text) {
  const seen = new Set();
  const out = [];
  for (const part of String(text || "").split(/[\n,]+/)) {
    const clean = part.trim();
    if (!clean) continue;
    const key = clean.toLowerCase();
    if (seen.has(key)) continue;
    seen.add(key);
    out.push(clean);
  }
  return out;
}

// ── Formula-Safe RFC 4180 CSV & JSON Exporters (No bare `model:` key) ─────────

const FORMULA_TRIGGER_RE = /^[ \t\r\n]*[=+\-@\t\r]/;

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

export function formatExportJson(payload) {
  return `${
    JSON.stringify(
      {
        slug: SLUG,
        upstreamModel: UPSTREAM_MODEL,
        onnxRepo: ONNX_REPO,
        license: LICENSE_NAME,
        exportedAt: new Date().toISOString(),
        ...payload,
      },
      null,
      2,
    )
  }\n`;
}
