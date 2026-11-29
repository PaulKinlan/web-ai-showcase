// Pure, browser-free helpers + grounded metadata for Baidu RT-DETR R50vd (/models/rtdetr-r50vd/).
// Zero DOM / Worker / Web API dependencies, so every clamp, filter, duplicate-overlap audit,
// threshold sweep, fitted-rect mapping, hit-test, zone counter, batch-queue tally, crop-agreement
// check, and CSV / JSON / COCO-JSON exporter is unit-testable under `node --test`.

export const SLUG = "rtdetr-r50vd";
export const UPSTREAM_MODEL = "PekingU/rtdetr_r50vd";
export const ONNX_REPO = "onnx-community/rtdetr_r50vd";
export const ONNX_FILE = "onnx/model_quantized.onnx";
export const TASK = "object-detection";
export const ARCHITECTURE = "RTDetrForObjectDetection";
export const MODEL_TYPE = "rt_detr";
export const LICENSE = "Apache-2.0";
export const DEVICE = "wasm";
export const DTYPE = "q8";
export const SIZE_MB = 45.46;
export const SIZE_BYTES = 45_460_000;
export const INPUT_SIZE = 640;
export const NUM_QUERIES = 300;
export const NUM_CLASSES = 80;
export const DECODER_LAYERS = 6;
export const DETECTION_FLOOR = 0.15;
export const DEFAULT_THRESHOLD = 0.4;
export const DEFAULT_DUP_IOU = 0.5;

// Stage 2 for multi-model/: ImageNet-1k ViT crop classifier (Xenova/vit-base-patch16-224, q8).
export const STAGE2_UPSTREAM = "google/vit-base-patch16-224";
export const STAGE2_REPO = "Xenova/vit-base-patch16-224";
export const STAGE2_TASK = "image-classification";
export const STAGE2_DTYPE = "q8";
export const STAGE2_SIZE_MB = 88.26;
export const STAGE2_LICENSE = "Apache-2.0";
export const STAGE2_INPUT_SIZE = 224;

/**
 * The exact 80 contiguous id2label names shipped in onnx-community/rtdetr_r50vd/config.json.
 * NOTE: RT-DETR uses the VOC-flavoured spellings "motorbike", "aeroplane", "sofa", "pottedplant",
 * "diningtable", and "tvmonitor" — filters and exporters must match these literally.
 */
export const COCO_LABELS = Object.freeze([
  "person", "bicycle", "car", "motorbike", "aeroplane", "bus", "train", "truck", "boat",
  "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog",
  "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
  "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
  "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
  "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich",
  "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "sofa",
  "pottedplant", "bed", "diningtable", "toilet", "tvmonitor", "laptop", "mouse", "remote",
  "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book",
  "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
]);

/** Canonical MS-COCO 2017 category ids (1..90 with gaps) aligned index-for-index with COCO_LABELS. */
export const COCO_CATEGORY_IDS = Object.freeze([
  1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 27, 28,
  31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55,
  56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 67, 70, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 84,
  85, 86, 87, 88, 89, 90,
]);

/** Canonical COCO names for the six labels RT-DETR spells differently. */
export const COCO_CANONICAL_NAMES = Object.freeze({
  motorbike: "motorcycle",
  aeroplane: "airplane",
  sofa: "couch",
  pottedplant: "potted plant",
  diningtable: "dining table",
  tvmonitor: "tv",
});

/** COCO supercategory groups keyed by the model's literal labels (used by class-group filter chips). */
export const CLASS_GROUPS = Object.freeze({
  person: ["person"],
  vehicle: ["bicycle", "car", "motorbike", "aeroplane", "bus", "train", "truck", "boat"],
  outdoor: ["traffic light", "fire hydrant", "stop sign", "parking meter", "bench"],
  animal: ["bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe"],
  accessory: ["backpack", "umbrella", "handbag", "tie", "suitcase"],
  sports: [
    "frisbee", "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket",
  ],
  kitchen: ["bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl"],
  food: ["banana", "apple", "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake"],
  furniture: ["chair", "sofa", "pottedplant", "bed", "diningtable", "toilet"],
  electronic: ["tvmonitor", "laptop", "mouse", "remote", "keyboard", "cell phone"],
  appliance: ["microwave", "oven", "toaster", "sink", "refrigerator"],
  indoor: ["book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush"],
});

/** Curated, provenance-ledgered photographs (all present in image-provenance/ledger.json). */
export const SAMPLE_PHOTOS = Object.freeze([
  {
    id: "obj-room",
    label: "Bedroom interior",
    path: "media/assets/obj-room.jpg",
    width: 1280,
    height: 854,
    alt: "A furnished historic bedroom interior with a wooden bed headboard and chairs",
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

/** Deterministic, high-contrast HSL colour keyed by class label (no raw hex anywhere). */
export function colorForLabel(label) {
  const s = normalizeLabel(label);
  let h = 228;
  for (let i = 0; i < s.length; i++) h = (h * 31 + s.charCodeAt(i) * 17) % 360;
  return `hsl(${h} 72% 40%)`;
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

// ── Boxes: clamp, normalize, filter ──────────────────────────────────────────────────────────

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
  return { xmin, ymin, xmax, ymax, width: width_, height: height_, area: width_ * height_, wasClamped };
}

/**
 * Normalize raw pipeline output: drop non-finite scores, clamp boxes to the frame, attach stable
 * ids, COCO group + canonical name, and sort by score (desc) then area (desc).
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

/** Rescale detections by a uniform factor (e.g. prepared-buffer pixels → original image pixels). */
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

/**
 * Filter detections by score threshold, an optional class allow-list, and optional COCO
 * supercategory groups (e.g. ["animal", "furniture"]). Class and group filters intersect.
 */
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

/** Classic greedy per-class NMS — used ONLY as a reference to show what RT-DETR no longer needs. */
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

/**
 * NMS-free duplicate-overlap audit. RT-DETR is trained with one-to-one Hungarian matching, so each
 * object should own exactly one query; this counts how many same-class pairs still overlap above
 * `iouThresh` (true duplicates a post-hoc NMS would remove) vs. legitimate cross-class overlaps
 * (e.g. a cat on a sofa).
 */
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

/** Count detections (and distinct classes) surviving each threshold from `from` to `to`. */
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

/** MS-COCO size buckets by absolute pixel area: small < 32², medium < 96², large ≥ 96². */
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

// ── Fitted-rect coordinate mapping + hit-testing ─────────────────────────────────────────────

/** object-fit: contain placement of a natW×natH bitmap inside a boxW×boxH element. */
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

/**
 * Map a client (viewport) point onto natural image pixels for an element whose bounding rect is
 * `rect` and which displays a natW×natH bitmap with object-fit: contain.
 */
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

/** Pick the smallest-area box containing (x, y); ties go to the higher score. */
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

/** Box → percentage-of-frame geometry used to position overlay <button>s exactly on the canvas. */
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

/** Padded crop rectangle (integer pixels, clamped) for Stage 2 crops. */
export function cropRect(box, width, height, padFrac = 0.08) {
  const c = clampBox(box, width, height);
  const pad = Math.max(0, Number(padFrac) || 0);
  const px = c.width * pad;
  const py = c.height * pad;
  const g = clampBox({ xmin: c.xmin - px, ymin: c.ymin - py, xmax: c.xmax + px, ymax: c.ymax + py }, width, height);
  const x = Math.floor(g.xmin);
  const y = Math.floor(g.ymin);
  const w = Math.max(1, Math.ceil(g.xmax) - x);
  const h = Math.max(1, Math.ceil(g.ymax) - y);
  return { x, y, width: w, height: h };
}

// ── Spatial zones + alert rules (wild/) ──────────────────────────────────────────────────────

export const ZONE_PRESETS = Object.freeze([
  { id: "center", label: "Centre square", zone: { x1: 0.25, y1: 0.25, x2: 0.75, y2: 0.75 } },
  { id: "left", label: "Left half", zone: { x1: 0, y1: 0, x2: 0.5, y2: 1 } },
  { id: "right", label: "Right half", zone: { x1: 0.5, y1: 0, x2: 1, y2: 1 } },
  { id: "bottom", label: "Bottom third", zone: { x1: 0, y1: 0.667, x2: 1, y2: 1 } },
  { id: "doorway", label: "Doorway strip", zone: { x1: 0.4, y1: 0, x2: 0.6, y2: 1 } },
]);

/** Normalize two (0..1) drag points into an ordered zone; returns null if smaller than minSize. */
export function zoneFromPoints(p1, p2, minSize = 0.02) {
  const cl = (v) => Math.min(1, Math.max(0, Number(v) || 0));
  const x1 = Math.min(cl(p1?.x), cl(p2?.x));
  const x2 = Math.max(cl(p1?.x), cl(p2?.x));
  const y1 = Math.min(cl(p1?.y), cl(p2?.y));
  const y2 = Math.max(cl(p1?.y), cl(p2?.y));
  if (x2 - x1 < minSize || y2 - y1 < minSize) return null;
  return { x1, y1, x2, y2 };
}

/** Is a detection in the zone? mode "center" uses the box centre; "overlap" uses ≥ minOverlap of box area. */
export function detectionInZone(det, zone, width, height, { mode = "center", minOverlap = 0.3 } = {}) {
  if (!det?.box || !zone) return false;
  const W = Number(width) || 0;
  const H = Number(height) || 0;
  if (W <= 0 || H <= 0) return false;
  const zx1 = zone.x1 * W;
  const zx2 = zone.x2 * W;
  const zy1 = zone.y1 * H;
  const zy2 = zone.y2 * H;
  const b = clampBox(det.box, W, H);
  if (mode === "overlap") {
    if (b.area <= 0) return false;
    const iw = Math.max(0, Math.min(b.xmax, zx2) - Math.max(b.xmin, zx1));
    const ih = Math.max(0, Math.min(b.ymax, zy2) - Math.max(b.ymin, zy1));
    return (iw * ih) / b.area >= minOverlap;
  }
  const cx = b.xmin + b.width / 2;
  const cy = b.ymin + b.height / 2;
  return cx >= zx1 && cx <= zx2 && cy >= zy1 && cy <= zy2;
}

export function countZone(dets, zone, width, height, opts = {}) {
  const inside = [];
  const outside = [];
  for (const d of Array.isArray(dets) ? dets : []) {
    (detectionInZone(d, zone, width, height, opts) ? inside : outside).push(d);
  }
  const byClass = {};
  for (const d of inside) {
    const k = normalizeLabel(d.label);
    byClass[k] = (byClass[k] || 0) + 1;
  }
  return { inside, outside, byClass, insideCount: inside.length, outsideCount: outside.length };
}

/**
 * Evaluate alert rules against a zone tally. Rule: { label, op: ">=" | "==" | "<", count }.
 * Labels are matched literally against RT-DETR's id2label names.
 */
export function evaluateAlertRules(zoneResult, rules) {
  const byClass = zoneResult?.byClass || {};
  return (Array.isArray(rules) ? rules : []).map((r) => {
    const label = normalizeLabel(r?.label);
    const n = byClass[label] || 0;
    const target = Math.max(0, Math.round(Number(r?.count) || 0));
    const op = r?.op === "==" || r?.op === "<" ? r.op : ">=";
    const fired = op === "==" ? n === target : op === "<" ? n < target : n >= target;
    return { label, op, count: target, observed: n, fired, valid: isCocoLabel(label) };
  });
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
 * Aggregate per-class inventory across finished queue items at a threshold, with an optional
 * target-class checklist ({ label, found, total, images }).
 */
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
      const t = totals.get(k) || { label: k, group: groupForLabel(k), count: 0, images: new Set(), maxScore: 0 };
      t.count += 1;
      t.images.add(it.name);
      t.maxScore = Math.max(t.maxScore, Number(d.score) || 0);
      totals.set(k, t);
    }
    perImage.push({ name: it.name, width: it.width, height: it.height, total: kept.length, counts, detections: kept });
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
  return { classes, perImage, checklist, totalObjects: classes.reduce((s, c) => s + c.count, 0) };
}

// ── Stage 2 crop agreement (multi-model/) ────────────────────────────────────────────────────

/** ImageNet-1k index ranges / keywords that are semantically consistent with a COCO label. */
export const IMAGENET_HINTS = Object.freeze({
  dog: { ranges: [[151, 268]] },
  cat: { ranges: [[281, 285]] },
  bird: { ranges: [[7, 24], [80, 100], [127, 146]] },
  bear: { ranges: [[294, 297]] },
  zebra: { keywords: ["zebra"] },
  elephant: { keywords: ["elephant", "tusker"] },
  horse: { keywords: ["sorrel", "horse"] },
  sheep: { keywords: ["ram", "bighorn"] },
  cow: { keywords: ["ox", "water buffalo", "bison"] },
  car: { keywords: ["car", "cab", "jeep", "limousine", "minivan", "convertible", "racer", "wagon", "sports car", "pickup", "grille", "minibus"] },
  bus: { keywords: ["bus", "trolleybus", "minibus"] },
  truck: { keywords: ["truck", "pickup", "trailer", "van"] },
  bicycle: { keywords: ["bicycle", "tricycle", "unicycle", "mountain bike"] },
  motorbike: { keywords: ["moped", "scooter", "motor scooter"] },
  boat: { keywords: ["boat", "canoe", "gondola", "speedboat", "yawl", "catamaran", "liner", "schooner", "lifeboat", "fireboat"] },
  aeroplane: { keywords: ["airliner", "warplane", "airship", "wing"] },
  train: { keywords: ["locomotive", "train", "streetcar", "passenger car"] },
  pizza: { keywords: ["pizza"] },
  banana: { keywords: ["banana"] },
  orange: { keywords: ["orange"] },
  broccoli: { keywords: ["broccoli"] },
  cup: { keywords: ["cup", "mug", "espresso", "coffee"] },
  bottle: { keywords: ["bottle", "pop bottle", "water bottle", "wine bottle", "beer bottle"] },
  "wine glass": { keywords: ["goblet", "red wine", "beer glass"] },
  bowl: { keywords: ["bowl", "soup bowl", "mixing bowl"] },
  chair: { keywords: ["chair", "rocking chair", "folding chair", "barber chair", "throne"] },
  sofa: { keywords: ["studio couch", "couch"] },
  bed: { keywords: ["four-poster", "quilt", "cradle", "crib", "bed"] },
  diningtable: { keywords: ["dining table", "table"] },
  laptop: { keywords: ["laptop", "notebook"] },
  tvmonitor: { keywords: ["television", "monitor", "screen"] },
  keyboard: { keywords: ["keyboard", "typewriter"] },
  mouse: { keywords: ["mouse"] },
  "cell phone": { keywords: ["cellular telephone", "dial telephone", "ipod"] },
  umbrella: { keywords: ["umbrella"] },
  backpack: { keywords: ["backpack"] },
  clock: { keywords: ["clock"] },
  vase: { keywords: ["vase"] },
  "teddy bear": { keywords: ["teddy"] },
  pottedplant: { keywords: ["pot", "vase", "daisy"] },
});

/** Whole-word (or whole-phrase) match so "car" never matches "cardigan" and "ox" never matches "fox". */
export function hasWord(text, word) {
  const t = ` ${normalizeLabel(text).replace(/[^a-z0-9]+/g, " ")} `;
  const w = normalizeLabel(word).replace(/[^a-z0-9]+/g, " ").trim();
  return Boolean(w) && t.includes(` ${w} `);
}

/**
 * Heuristic agreement between an RT-DETR COCO label and a ViT ImageNet top-k list
 * ({ label, score, index }). "no-imagenet-class" flags COCO concepts ImageNet-1k never labels
 * (e.g. person), so the page can explain the gap honestly instead of calling it an error.
 */
export function assessCropAgreement(cocoLabel, topK) {
  const key = normalizeLabel(cocoLabel);
  const list = Array.isArray(topK) ? topK : [];
  if (key === "person") return { status: "no-imagenet-class", match: null, rank: -1 };
  const hint = IMAGENET_HINTS[key];
  if (!hint) return { status: "unmapped", match: null, rank: -1 };
  for (let i = 0; i < list.length; i++) {
    const t = list[i];
    const idx = t?.index == null ? NaN : Number(t.index);
    const name = normalizeLabel(t?.label);
    const byRange = Number.isFinite(idx) && (hint.ranges || []).some(([lo, hi]) => idx >= lo && idx <= hi);
    const byWord = (hint.keywords || []).some((k) => hasWord(name, k));
    if (byRange || byWord) return { status: i === 0 ? "consistent" : "partial", match: t, rank: i };
  }
  return { status: "divergent", match: null, rank: -1 };
}

// ── Exporters: formula-safe CSV, JSON, COCO JSON ─────────────────────────────────────────────

/** RFC 4180 CSV cell escaping + spreadsheet formula-injection neutralisation (=, +, -, @, tab, CR). */
export function escapeCsvCell(value) {
  let s = String(value ?? "");
  if (/^[\t\r\n ]*[=+\-@]|^[\t\r]/.test(s)) s = `'${s}`;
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

/** CSV rows for one image (dets + meta) or a batch of { name, width, height, detections }. */
export function formatDetectionsCsv(detsOrBatch, meta = {}) {
  const rows = ["image,index,label,coco_name,coco_category_id,group,score,xmin,ymin,xmax,ymax,width,height,area_pct"];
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
      ].map(escapeCsvCell).join(","));
    });
  }
  return rows.join("\r\n");
}

/** Inventory CSV: one row per class with totals across the batch. */
export function formatInventoryCsv(inventory) {
  const rows = ["label,coco_name,group,count,images,max_score"];
  for (const c of inventory?.classes || []) {
    rows.push([c.label, canonicalCocoName(c.label), c.group, c.count, c.images, (Number(c.maxScore) || 0).toFixed(4)]
      .map(escapeCsvCell).join(","));
  }
  return rows.join("\r\n");
}

/** Plain JSON snapshot with model provenance. */
export function formatDetectionsJson(detsOrBatch, meta = {}) {
  const items = toBatch(detsOrBatch, meta).map((it) => ({
    image: String(it.name ?? it.fileName ?? "image.jpg"),
    width: Number(it.width) || 0,
    height: Number(it.height) || 0,
    detections: (it.detections || []).filter((d) => d?.box).map((d) => {
      const b = clampBox(d.box, it.width, it.height);
      return {
        label: String(d.label),
        coco_name: canonicalCocoName(d.label),
        score: Number((Number(d.score) || 0).toFixed(4)),
        box: { xmin: Math.round(b.xmin), ymin: Math.round(b.ymin), xmax: Math.round(b.xmax), ymax: Math.round(b.ymax) },
      };
    }),
  }));
  return JSON.stringify({
    model: "onnx-community/rtdetr_r50vd",
    upstream: UPSTREAM_MODEL,
    task: TASK,
    dtype: DTYPE,
    device: DEVICE,
    threshold: meta.threshold ?? null,
    generated_at: meta.generatedAt || new Date().toISOString(),
    images: items,
  }, null, 2);
}

/** MS-COCO detection-results-style JSON with canonical category ids (bbox = [x, y, w, h]). */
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
    .map(([label, id]) => ({ id, name: canonicalCocoName(label), model_label: label, supercategory: groupForLabel(label) }))
    .sort((a, b) => a.id - b.id);
  return JSON.stringify({
    info: {
      description: meta.description || "RT-DETR R50vd on-device browser detections",
      model: "onnx-community/rtdetr_r50vd",
      upstream: UPSTREAM_MODEL,
      license: LICENSE,
      threshold: meta.threshold ?? null,
      date_created: meta.generatedAt || new Date().toISOString(),
    },
    images,
    annotations,
    categories,
  }, null, 2);
}
