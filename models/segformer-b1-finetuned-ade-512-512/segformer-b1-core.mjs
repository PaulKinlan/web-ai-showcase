// Pure, browser-free helpers + grounded metadata for nvidia/segformer-b1-finetuned-ade-512-512
// (/models/segformer-b1-finetuned-ade-512-512/). Zero DOM / Worker / Web API dependencies so every
// ADE20K class lookup, overlay compositor, confidence histogram, resolution ablation, batch inventory,
// robustness drift metric, B1-vs-B0 per-class IoU diff, and OWASP-safe CSV/JSON/Markdown exporter is
// unit-tested under `node --test`.

export const SLUG = "segformer-b1-finetuned-ade-512-512";
export const UPSTREAM_MODEL = "nvidia/segformer-b1-finetuned-ade-512-512";
export const ONNX_REPO = "Xenova/segformer-b1-finetuned-ade-512-512";
export const ONNX_FILE = "onnx/model_quantized.onnx";
export const TASK = "image-segmentation";
export const ARCHITECTURE = "SegformerForSemanticSegmentation";
export const MODEL_TYPE = "segformer";
export const LICENSE = "other";
export const LICENSE_NOTE = "NVIDIA Source Code License (research / non-commercial)";
export const DEVICE = "wasm";
export const DTYPE = "q8";
export const SIZE_BYTES = 14_492_685;
export const SIZE_MB = 14.49;
export const FP16_BYTES = 27_866_054;
export const FP16_MB = 27.87;
export const FP32_BYTES = 55_187_948;
export const FP32_MB = 55.19;
export const CONFIG_BYTES = 6958;
export const PREPROCESSOR_BYTES = 373;
export const QUANTIZE_CONFIG_BYTES = 749;
export const TOTAL_DOWNLOAD_BYTES = SIZE_BYTES + CONFIG_BYTES + PREPROCESSOR_BYTES +
  QUANTIZE_CONFIG_BYTES;
export const TOTAL_DOWNLOAD_MB = 14.5;
export const INPUT_SIZE = 512;
export const LOGITS_GRID = 128;
export const NUM_CLASSES = 150;
export const DECODER_HIDDEN_SIZE = 256;
export const BACKBONE_DEPTHS = Object.freeze([2, 2, 2, 2]);
export const BACKBONE_HIDDEN_SIZES = Object.freeze([64, 128, 320, 512]);
export const NUM_ATTENTION_HEADS = Object.freeze([1, 2, 5, 8]);
export const SR_RATIOS = Object.freeze([8, 4, 2, 1]);
export const PATCH_SIZES = Object.freeze([7, 3, 3, 3]);
export const STAGE_STRIDES = Object.freeze([4, 2, 2, 2]);
export const MLP_RATIOS = Object.freeze([4, 4, 4, 4]);
export const DEFAULT_OPACITY = 0.6;
export const DEFAULT_CONF_THRESHOLD = 0.0;
export const MAX_FRAME_EDGE = 768;

// Stage 2 sibling for multi-model head-to-head: SegFormer-B0 ADE20K (4.42 MB q8 WASM).
export const STAGE2_SLUG = "segformer-semantic";
export const STAGE2_UPSTREAM = "nvidia/segformer-b0-finetuned-ade-512-512";
export const STAGE2_REPO = "Xenova/segformer-b0-finetuned-ade-512-512";
export const STAGE2_TASK = "image-segmentation";
export const STAGE2_DTYPE = "q8";
export const STAGE2_SIZE_BYTES = 4_418_863;
export const STAGE2_SIZE_MB = 4.42;
export const STAGE2_LICENSE = "other";
export const COMBINED_SIZE_MB = 18.91;

/** Grounded MiT-B1 vs MiT-B0 4-stage hierarchical encoder telemetry at 512x512 input (from config.json). */
export const MIT_B1_STAGES = Object.freeze([
  {
    id: "stage-1",
    stage: 1,
    patchSize: 7,
    stride: 4,
    cumStride: 4,
    featureMap: "128 × 128",
    tokens: 16384,
    hiddenSize: 64,
    b0HiddenSize: 32,
    depth: 2,
    heads: 1,
    srRatio: 8,
    mlpRatio: 4,
    role: "Fine edges, thin structures, decode-head spatial resolution",
  },
  {
    id: "stage-2",
    stage: 2,
    patchSize: 3,
    stride: 2,
    cumStride: 8,
    featureMap: "64 × 64",
    tokens: 4096,
    hiddenSize: 128,
    b0HiddenSize: 64,
    depth: 2,
    heads: 2,
    srRatio: 4,
    mlpRatio: 4,
    role: "Local parts, window panes, furniture contours",
  },
  {
    id: "stage-3",
    stage: 3,
    patchSize: 3,
    stride: 2,
    cumStride: 16,
    featureMap: "32 × 32",
    tokens: 1024,
    hiddenSize: 320,
    b0HiddenSize: 160,
    depth: 2,
    heads: 5,
    srRatio: 2,
    mlpRatio: 4,
    role: "Object semantics, room & street context",
  },
  {
    id: "stage-4",
    stage: 4,
    patchSize: 3,
    stride: 2,
    cumStride: 32,
    featureMap: "16 × 16",
    tokens: 256,
    hiddenSize: 512,
    b0HiddenSize: 256,
    depth: 2,
    heads: 8,
    srRatio: 1,
    mlpRatio: 4,
    role: "Global scene layout (indoor vs street vs valley)",
  },
]);

/** Grounded ADE20K val benchmarks from Xie et al. (2021), arXiv:2105.15203 & HF ?blobs=true q8 ONNX sizes. */
export const PAPER_BENCHMARKS = Object.freeze([
  {
    id: "b0",
    label: "SegFormer-B0 (MiT-B0 · Stage 2 sibling)",
    encoderHidden: "[32, 64, 160, 256]",
    depths: "[2, 2, 2, 2]",
    decoderDim: 256,
    encoderParamsM: 3.4,
    decoderParamsM: 0.4,
    paramsM: 3.8,
    gflops: 8.4,
    miouSS: 37.4,
    miouMS: 38.0,
    q8OnnxMB: 4.42,
  },
  {
    id: "b1",
    label: "SegFormer-B1 (MiT-B1 · this model)",
    encoderHidden: "[64, 128, 320, 512]",
    depths: "[2, 2, 2, 2]",
    decoderDim: 256,
    encoderParamsM: 13.1,
    decoderParamsM: 0.6,
    paramsM: 13.7,
    gflops: 15.9,
    miouSS: 42.2,
    miouMS: 43.1,
    q8OnnxMB: 14.49,
  },
  {
    id: "b2",
    label: "SegFormer-B2 (MiT-B2)",
    encoderHidden: "[64, 128, 320, 512]",
    depths: "[3, 4, 6, 3]",
    decoderDim: 768,
    encoderParamsM: 24.2,
    decoderParamsM: 3.3,
    paramsM: 27.5,
    gflops: 62.4,
    miouSS: 46.5,
    miouMS: 47.5,
    q8OnnxMB: 28.94,
  },
  {
    id: "b3",
    label: "SegFormer-B3 (MiT-B3)",
    encoderHidden: "[64, 128, 320, 512]",
    depths: "[3, 4, 18, 3]",
    decoderDim: 768,
    encoderParamsM: 44.0,
    decoderParamsM: 3.3,
    paramsM: 47.3,
    gflops: 79.0,
    miouSS: 49.4,
    miouMS: 50.0,
    q8OnnxMB: 49.95,
  },
  {
    id: "b4",
    label: "SegFormer-B4 (MiT-B4)",
    encoderHidden: "[64, 128, 320, 512]",
    depths: "[3, 8, 27, 3]",
    decoderDim: 768,
    encoderParamsM: 60.8,
    decoderParamsM: 3.3,
    paramsM: 64.1,
    gflops: 95.7,
    miouSS: 50.3,
    miouMS: 51.1,
    q8OnnxMB: 67.86,
  },
  {
    id: "b5",
    label: "SegFormer-B5 (MiT-B5 · 640×640)",
    encoderHidden: "[64, 128, 320, 512]",
    depths: "[3, 6, 40, 3]",
    decoderDim: 768,
    encoderParamsM: 81.4,
    decoderParamsM: 3.3,
    paramsM: 84.7,
    gflops: 183.3,
    miouSS: 51.0,
    miouMS: 51.8,
    q8OnnxMB: 89.54,
  },
]);

/**
 * Exact 150 ADE20K id2label entries from nvidia/segformer-b1-finetuned-ade-512-512/config.json
 * (index 7 "bed " normalized via trim() for clean matching while preserving index 0..149).
 */
export const ADE20K_LABELS = Object.freeze([
  "wall",
  "building",
  "sky",
  "floor",
  "tree",
  "ceiling",
  "road",
  "bed",
  "windowpane",
  "grass",
  "cabinet",
  "sidewalk",
  "person",
  "earth",
  "door",
  "table",
  "mountain",
  "plant",
  "curtain",
  "chair",
  "car",
  "water",
  "painting",
  "sofa",
  "shelf",
  "house",
  "sea",
  "mirror",
  "rug",
  "field",
  "armchair",
  "seat",
  "fence",
  "desk",
  "rock",
  "wardrobe",
  "lamp",
  "bathtub",
  "railing",
  "cushion",
  "base",
  "box",
  "column",
  "signboard",
  "chest of drawers",
  "counter",
  "sand",
  "sink",
  "skyscraper",
  "fireplace",
  "refrigerator",
  "grandstand",
  "path",
  "stairs",
  "runway",
  "case",
  "pool table",
  "pillow",
  "screen door",
  "stairway",
  "river",
  "bridge",
  "bookcase",
  "blind",
  "coffee table",
  "toilet",
  "flower",
  "book",
  "hill",
  "bench",
  "countertop",
  "stove",
  "palm",
  "kitchen island",
  "computer",
  "swivel chair",
  "boat",
  "bar",
  "arcade machine",
  "hovel",
  "bus",
  "towel",
  "light",
  "truck",
  "tower",
  "chandelier",
  "awning",
  "streetlight",
  "booth",
  "television receiver",
  "airplane",
  "dirt track",
  "apparel",
  "pole",
  "land",
  "bannister",
  "escalator",
  "ottoman",
  "bottle",
  "buffet",
  "poster",
  "stage",
  "van",
  "ship",
  "fountain",
  "conveyer belt",
  "canopy",
  "washer",
  "plaything",
  "swimming pool",
  "stool",
  "barrel",
  "basket",
  "waterfall",
  "tent",
  "bag",
  "minibike",
  "cradle",
  "oven",
  "ball",
  "food",
  "step",
  "tank",
  "trade name",
  "microwave",
  "pot",
  "animal",
  "bicycle",
  "lake",
  "dishwasher",
  "screen",
  "blanket",
  "sculpture",
  "hood",
  "sconce",
  "vase",
  "traffic light",
  "tray",
  "ashcan",
  "fan",
  "pier",
  "crt screen",
  "plate",
  "monitor",
  "bulletin board",
  "shower",
  "radiator",
  "glass",
  "clock",
  "flag",
]);

export function normalizeAdeLabel(label) {
  return String(label ?? "").trim().toLowerCase();
}

export const ADE20K_INDEX_BY_LABEL = new Map(
  ADE20K_LABELS.map((label, index) => [label, index]),
);

export function classIndexForLabel(label) {
  const norm = normalizeAdeLabel(label);
  return ADE20K_INDEX_BY_LABEL.has(norm) ? ADE20K_INDEX_BY_LABEL.get(norm) : -1;
}

export const ADE20K_GROUPS = Object.freeze({
  architecture: new Set([
    "wall",
    "building",
    "floor",
    "ceiling",
    "windowpane",
    "door",
    "house",
    "fence",
    "column",
    "skyscraper",
    "stairs",
    "stairway",
    "bridge",
    "hovel",
    "tower",
    "awning",
    "bannister",
    "step",
    "pier",
    "railing",
    "screen door",
    "stage",
    "canopy",
  ]),
  nature: new Set([
    "sky",
    "tree",
    "grass",
    "earth",
    "mountain",
    "plant",
    "water",
    "sea",
    "field",
    "rock",
    "sand",
    "river",
    "flower",
    "hill",
    "palm",
    "land",
    "waterfall",
    "lake",
  ]),
  transit: new Set([
    "road",
    "sidewalk",
    "car",
    "path",
    "runway",
    "boat",
    "bus",
    "truck",
    "streetlight",
    "airplane",
    "dirt track",
    "van",
    "ship",
    "minibike",
    "bicycle",
    "traffic light",
    "pole",
  ]),
  furniture: new Set([
    "bed",
    "cabinet",
    "table",
    "curtain",
    "chair",
    "sofa",
    "shelf",
    "mirror",
    "rug",
    "armchair",
    "seat",
    "desk",
    "wardrobe",
    "lamp",
    "bathtub",
    "cushion",
    "chest of drawers",
    "counter",
    "fireplace",
    "refrigerator",
    "pool table",
    "pillow",
    "bookcase",
    "blind",
    "coffee table",
    "toilet",
    "bench",
    "countertop",
    "stove",
    "kitchen island",
    "swivel chair",
    "bar",
    "chandelier",
    "ottoman",
    "buffet",
    "washer",
    "stool",
    "cradle",
    "oven",
    "dishwasher",
    "blanket",
    "sconce",
    "shower",
    "radiator",
    "light",
  ]),
  living: new Set(["person", "animal"]),
});

export function groupForLabel(label) {
  const norm = normalizeAdeLabel(label);
  for (const [group, members] of Object.entries(ADE20K_GROUPS)) {
    if (members.has(norm)) return group;
  }
  return "objects";
}

function hslToRgb(h, s, l) {
  if (s === 0) {
    const v = Math.round(l * 255);
    return [v, v, v];
  }
  const q = l < 0.5 ? l * (1 + s) : l + s - l * s;
  const p = 2 * l - q;
  const hk = (t) => {
    let x = t;
    if (x < 0) x += 1;
    if (x > 1) x -= 1;
    if (x < 1 / 6) return p + (q - p) * 6 * x;
    if (x < 1 / 2) return q;
    if (x < 2 / 3) return p + (q - p) * (2 / 3 - x) * 6;
    return p;
  };
  return [
    Math.round(hk(h + 1 / 3) * 255),
    Math.round(hk(h) * 255),
    Math.round(hk(h - 1 / 3) * 255),
  ];
}

/** Deterministic, high-separation RGB color per ADE20K class index (0..149). */
export function colorTupleForClassId(classId) {
  const idx = Math.max(0, Number(classId) || 0);
  const h = (idx * 137.508 + 18) % 360;
  const s = idx % 2 ? 0.56 : 0.72;
  const l = idx % 3 === 0 ? 0.56 : 0.46;
  return hslToRgb(h / 360, s, l);
}

export function colorForClassId(classId) {
  const [r, g, b] = colorTupleForClassId(classId);
  return `rgb(${r} ${g} ${b})`;
}

export function colorForLabel(label) {
  const idx = classIndexForLabel(label);
  if (idx >= 0) return colorForClassId(idx);
  let hash = 0;
  for (const ch of String(label || "")) hash = (hash * 31 + ch.charCodeAt(0)) >>> 0;
  return colorForClassId(hash % 150);
}

/**
 * Curated strictly zero-person (depictsPeople=false, rightsCleared=true) scenes from
 * media/manifest.json with verbatim creator and license strings matching image-provenance/ledger.json.
 */
export const SAMPLE_PHOTOS = Object.freeze([
  {
    id: "obj-room",
    label: "Bedroom interior",
    path: "media/assets/obj-room.jpg",
    alt:
      "Historic bedroom interior with carved wooden headboard, bed, curtains, framed paintings, armchair, plant, and hardwood floor",
    creator: "Sgerbic",
    license: "CC-BY-SA-4.0",
    group: "interior",
  },
  {
    id: "obj-river",
    label: "Yosemite valley river",
    path: "media/assets/obj-river.jpg",
    alt:
      "Yosemite Valley river with granite cliffs, pine forest, rocks, grass, and cloudy blue sky",
    creator: "King of Hearts",
    license: "CC-BY-SA-3.0",
    group: "nature",
  },
  {
    id: "night-city",
    label: "Night city waterfront",
    path: "media/assets/night-city.jpg",
    alt:
      "Long Island City illuminated skyline reflecting across the East River at night with pier and twilight sky",
    creator: "King of Hearts",
    license: "CC-BY-SA-3.0",
    group: "urban",
  },
  {
    id: "mountain-landscape",
    label: "Pahalgam mountain valley",
    path: "media/assets/mountain-landscape.jpg",
    alt:
      "Pahalgam mountain valley with snowy peaks, pine forests, grassy slope, winding river, and clouds",
    creator: "KennyOMG",
    license: "CC-BY-SA-3.0",
    group: "nature",
  },
  {
    id: "bicycle-object",
    label: "Bicycle in snow",
    path: "media/assets/bicycle-object.jpg",
    alt: "Yellow bicycle leaning against a tiled stone wall over snow and autumn leaves",
    creator: "Ingolfson",
    license: "Public-Domain",
    group: "urban",
  },
  {
    id: "obj-cat",
    label: "Cat on sofa",
    path: "media/assets/obj-cat.jpg",
    alt: "Black-and-white domestic cat sitting on a patterned sofa",
    creator: "Smirkybec",
    license: "CC-BY-SA-4.0",
    group: "interior",
  },
  {
    id: "dog-outdoor",
    label: "Dog on grass",
    path: "media/assets/dog-outdoor.jpg",
    alt: "Vintage black-and-white photograph of a dog standing on grass beside a fence",
    creator: "Collins, Tudor Washington, 1898-1970, photographer",
    license: "CC-BY-4.0",
    group: "nature",
  },
  {
    id: "food-pizza",
    label: "Pizza on plate",
    path: "media/assets/food-pizza.jpg",
    alt: "Pizza on a patterned plate with a fork and knife on a wooden table",
    creator: "JIP",
    license: "CC-BY-SA-4.0",
    group: "interior",
  },
  {
    id: "wood-texture",
    label: "Painted planks",
    path: "media/assets/wood-texture.jpg",
    alt: "Close-up of weathered white-painted vertical wooden planks",
    creator: "Nikodem Nijaki",
    license: "CC-BY-SA-3.0",
    group: "edge",
  },
]);

export function validateImageDimensions(width, height) {
  const w = Number(width);
  const h = Number(height);
  if (!Number.isFinite(w) || !Number.isFinite(h) || w < 1 || h < 1) {
    return { ok: false, error: "Invalid image dimensions (width and height must be >= 1 px)." };
  }
  if (w > 16384 || h > 16384) {
    return { ok: false, error: `Image dimensions ${w}×${h} exceed 16,384 px limit.` };
  }
  return { ok: true, width: Math.round(w), height: Math.round(h) };
}

export function computeBoundedDimensions(width, height, maxEdge = MAX_FRAME_EDGE) {
  const check = validateImageDimensions(width, height);
  if (!check.ok) throw new Error(check.error);
  const cap = Math.max(16, Math.round(Number(maxEdge) || MAX_FRAME_EDGE));
  const longest = Math.max(check.width, check.height);
  const scale = longest > cap ? cap / longest : 1;
  return {
    width: Math.max(1, Math.round(check.width * scale)),
    height: Math.max(1, Math.round(check.height * scale)),
    scale,
  };
}

export function flattenRgbaToWhiteRgb(rgba, width, height) {
  const n = width * height;
  const rgb = new Uint8ClampedArray(n * 3);
  for (let i = 0; i < n; i++) {
    const si = i * 4;
    const di = i * 3;
    const a = rgba[si + 3] / 255;
    if (a >= 0.999) {
      rgb[di] = rgba[si];
      rgb[di + 1] = rgba[si + 1];
      rgb[di + 2] = rgba[si + 2];
    } else if (a <= 0.001) {
      rgb[di] = 255;
      rgb[di + 1] = 255;
      rgb[di + 2] = 255;
    } else {
      const bg = 255 * (1 - a);
      rgb[di] = Math.round(rgba[si] * a + bg);
      rgb[di + 1] = Math.round(rgba[si + 1] * a + bg);
      rgb[di + 2] = Math.round(rgba[si + 2] * a + bg);
    }
  }
  return rgb;
}

/**
 * Bilinearly upsample a single-channel 0..255 grid (e.g. 128×128 softmax confidence) to (width × height).
 */
export function bilinearUpsampleByteGrid(grid, gw, gh, width, height) {
  const out = new Uint8Array(width * height);
  if (!grid?.length || gw < 1 || gh < 1 || width < 1 || height < 1) return out;
  const xRatio = gw > 1 && width > 1 ? (gw - 1) / (width - 1) : 0;
  const yRatio = gh > 1 && height > 1 ? (gh - 1) / (height - 1) : 0;
  for (let y = 0; y < height; y++) {
    const gyf = y * yRatio;
    const y0 = Math.floor(gyf);
    const y1 = Math.min(gh - 1, y0 + 1);
    const wy = gyf - y0;
    const wy0 = 1 - wy;
    const row0 = y0 * gw;
    const row1 = y1 * gw;
    const outRow = y * width;
    for (let x = 0; x < width; x++) {
      const gxf = x * xRatio;
      const x0 = Math.floor(gxf);
      const x1 = Math.min(gw - 1, x0 + 1);
      const wx = gxf - x0;
      const wx0 = 1 - wx;
      const v = grid[row0 + x0] * wx0 * wy0 +
        grid[row0 + x1] * wx * wy0 +
        grid[row1 + x0] * wx0 * wy +
        grid[row1 + x1] * wx * wy;
      out[outRow + x] = Math.max(0, Math.min(255, Math.round(v)));
    }
  }
  return out;
}

/**
 * Rebuild RGBA overlay from per-pixel class indices (`labelMap`) and 0..255 winning softmax
 * confidences (`confMap`). Pixels below `confThreshold` (0..1) become transparent ("uncertain"),
 * if `allowedClassIds` is supplied non-matching classes are suppressed, and if `highlightClassId`
 * is >= 0, non-matching pixels are dimmed to make one class pop.
 */
export function buildClassOverlayRgba(
  labelMap,
  confMap,
  width,
  height,
  { confThreshold = 0, highlightClassId = -1, allowedClassIds = null, mapOnly = false } = {},
) {
  const n = width * height;
  const out = new Uint8ClampedArray(n * 4);
  const cut = Math.round(Math.max(0, Math.min(1, Number(confThreshold) || 0)) * 255);
  const hasHighlight = Number.isInteger(highlightClassId) && highlightClassId >= 0;
  const hasAllowed = allowedClassIds instanceof Set;
  for (let i = 0; i < n; i++) {
    const conf = confMap ? confMap[i] : 255;
    if (conf < cut) continue;
    const cid = labelMap[i];
    if (cid >= NUM_CLASSES) continue;
    if (hasAllowed && !allowedClassIds.has(cid)) continue;
    const o = i * 4;
    if (hasHighlight && cid !== highlightClassId) {
      out[o] = 18;
      out[o + 1] = 18;
      out[o + 2] = 22;
      out[o + 3] = mapOnly ? 255 : 140;
      continue;
    }
    const [r, g, b] = colorTupleForClassId(cid);
    out[o] = r;
    out[o + 1] = g;
    out[o + 2] = b;
    out[o + 3] = 255;
  }
  return out;
}

/**
 * Summarize per-class pixel counts, frame coverage, and mean confidence at a given confidence
 * threshold (0..1). Also returns how many pixels fell below the confidence threshold.
 */
export function summarizeSegmentationClasses(
  labelMap,
  confMap,
  width,
  height,
  { confThreshold = 0 } = {},
) {
  const n = Math.max(1, width * height);
  const cut = Math.round(Math.max(0, Math.min(1, Number(confThreshold) || 0)) * 255);
  const counts = new Int32Array(NUM_CLASSES);
  const confSums = new Float64Array(NUM_CLASSES);
  let coveredPixels = 0;
  let uncertainPixels = 0;
  let confTotal = 0;

  for (let i = 0; i < labelMap.length; i++) {
    const conf = confMap ? confMap[i] : 255;
    confTotal += conf / 255;
    if (conf < cut) {
      uncertainPixels += 1;
      continue;
    }
    const cid = labelMap[i];
    if (cid >= 0 && cid < NUM_CLASSES) {
      counts[cid] += 1;
      confSums[cid] += conf / 255;
      coveredPixels += 1;
    }
  }

  const classes = [];
  for (let cid = 0; cid < NUM_CLASSES; cid++) {
    const px = counts[cid];
    if (px <= 0) continue;
    const label = ADE20K_LABELS[cid];
    const [r, g, b] = colorTupleForClassId(cid);
    classes.push({
      id: cid,
      label,
      group: groupForLabel(label),
      r,
      g,
      b,
      color: `rgb(${r} ${g} ${b})`,
      pixels: px,
      coverage: px / n,
      meanConf: confSums[cid] / px,
    });
  }
  classes.sort((a, b) => b.pixels - a.pixels || a.id - b.id);
  return {
    classes,
    classCount: classes.length,
    totalPixels: n,
    coveredPixels,
    uncertainPixels,
    uncertainPct: (uncertainPixels / n) * 100,
    meanConf: confTotal / Math.max(1, labelMap.length),
  };
}

export function filterClasses(classes = [], { minCoveragePct = 0, groups = null } = {}) {
  const minFrac = Math.max(0, Number(minCoveragePct) || 0) / 100;
  const grpSet = groups && groups.size ? groups : null;
  return (Array.isArray(classes) ? classes : []).filter((c) => {
    if ((Number(c.coverage) || 0) < minFrac) return false;
    if (grpSet && !grpSet.has(c.group || groupForLabel(c.label))) return false;
    return true;
  });
}

export function summarizeGroupBreakdown(classes = []) {
  const order = ["architecture", "nature", "transit", "furniture", "living", "objects"];
  const map = new Map(
    order.map((k) => [k, { group: k, classCount: 0, pixels: 0, coverage: 0, topLabels: [] }]),
  );
  for (const c of Array.isArray(classes) ? classes : []) {
    const grp = c.group || groupForLabel(c.label);
    const entry = map.get(grp) ||
      { group: grp, classCount: 0, pixels: 0, coverage: 0, topLabels: [] };
    entry.classCount += 1;
    entry.pixels += Math.max(0, Number(c.pixels) || 0);
    entry.coverage += Math.max(0, Number(c.coverage) || 0);
    if (entry.topLabels.length < 4) entry.topLabels.push(c.label);
    map.set(grp, entry);
  }
  return [...map.values()].sort((a, b) => b.coverage - a.coverage);
}

const CONF_BINS = Object.freeze([
  { id: "0.00-0.25", label: "0.00–0.25", min: 0.0, max: 0.25 },
  { id: "0.25-0.45", label: "0.25–0.45", min: 0.25, max: 0.45 },
  { id: "0.45-0.65", label: "0.45–0.65", min: 0.45, max: 0.65 },
  { id: "0.65-0.80", label: "0.65–0.80", min: 0.65, max: 0.80 },
  { id: "0.80-0.92", label: "0.80–0.92", min: 0.80, max: 0.92 },
  { id: "0.92-1.00", label: "0.92–1.00", min: 0.92, max: 1.01 },
]);

export function summarizeConfidenceHistogram(confMap) {
  const bins = CONF_BINS.map((b) => ({ ...b, count: 0, pct: 0 }));
  const total = confMap?.length || 0;
  if (!total) return { bins, total: 0, meanConf: 0 };
  let sum = 0;
  for (let i = 0; i < total; i++) {
    const p = confMap[i] / 255;
    sum += p;
    for (let j = 0; j < bins.length; j++) {
      if (p >= bins[j].min && p < bins[j].max) {
        bins[j].count += 1;
        break;
      }
    }
  }
  for (const b of bins) b.pct = (b.count / total) * 100;
  return { bins, total, meanConf: sum / total };
}

/**
 * Resolution quantization ablation on a dense semantic labelMap: samples `labelMap` at coarser
 * spatial grids (e.g. 512, 256, 128 [stage-1 stride-4], 64 [stage-2 stride-8]) and measures
 * pixel-level agreement and small-class survival (<1% area) against the full-resolution map.
 */
export function summarizeResolutionAblation(
  labelMap,
  width,
  height,
  grids = [512, 256, 128, 64],
) {
  if (!labelMap?.length || width < 1 || height < 1) return [];
  const total = width * height;
  const fullCounts = new Map();
  for (let i = 0; i < total; i++) {
    const cid = labelMap[i];
    fullCounts.set(cid, (fullCounts.get(cid) || 0) + 1);
  }
  const smallClasses = new Set(
    [...fullCounts.entries()]
      .filter(([, px]) => px / total < 0.01)
      .map(([cid]) => cid),
  );

  return grids.map((targetLong) => {
    const cap = Math.max(8, Number(targetLong) || 512);
    const scale = Math.max(width, height) > cap ? cap / Math.max(width, height) : 1;
    const gw = Math.max(1, Math.round(width * scale));
    const gh = Math.max(1, Math.round(height * scale));
    const seen = new Set();
    let agree = 0;

    for (let y = 0; y < height; y++) {
      const sy = Math.min(gh - 1, Math.floor((y * gh) / height));
      const origSy = Math.min(height - 1, Math.floor(((sy + 0.5) * height) / gh));
      for (let x = 0; x < width; x++) {
        const sx = Math.min(gw - 1, Math.floor((x * gw) / width));
        const origSx = Math.min(width - 1, Math.floor(((sx + 0.5) * width) / gw));
        const pred = labelMap[origSy * width + origSx];
        seen.add(pred);
        if (pred === labelMap[y * width + x]) agree += 1;
      }
    }
    let smallRetained = 0;
    for (const cid of smallClasses) if (seen.has(cid)) smallRetained += 1;
    return {
      targetLong: cap,
      gridLabel: `${gw} × ${gh}`,
      classCount: seen.size,
      fullClassCount: fullCounts.size,
      pixelAgreementPct: (agree / total) * 100,
      smallTotal: smallClasses.size,
      smallRetained,
    };
  });
}

// ── Practical FIFO batch aggregation ─────────────────────────────────────────────────────────

export function summarizeQueue(items = []) {
  let done = 0;
  let running = 0;
  let queued = 0;
  let error = 0;
  let cancelled = 0;
  let msSum = 0;
  for (const it of items) {
    if (it.status === "done") {
      done += 1;
      msSum += Number(it.ms) || 0;
    } else if (it.status === "running") running += 1;
    else if (it.status === "queued") queued += 1;
    else if (it.status === "error") error += 1;
    else if (it.status === "cancelled") cancelled += 1;
  }
  const settled = done + error + cancelled;
  const total = items.length;
  return {
    total,
    done,
    running,
    queued,
    pending: queued + running,
    error,
    cancelled,
    meanMs: done ? Math.round(msSum / done) : 0,
    progress: total ? settled / total : 0,
  };
}

export function aggregateBatchSegmentation(
  items = [],
  { targets = [], minCoveragePct = 0 } = {},
) {
  const byClass = new Map();
  const perImage = [];
  const minFrac = Math.max(0, Number(minCoveragePct) || 0) / 100;
  const targetList = [...targets].map(normalizeAdeLabel).filter(Boolean);
  const doneItems = items.filter((it) => it.status === "done" && Array.isArray(it.classes));

  for (const it of doneItems) {
    const imageClasses = it.classes
      .map((c) => ({
        ...c,
        label: normalizeAdeLabel(c.label),
      }))
      .filter((c) => (Number(c.coverage) || 0) >= minFrac);
    perImage.push({
      id: it.id ?? it.name,
      name: it.name,
      width: it.width,
      height: it.height,
      ms: it.ms || 0,
      classCount: imageClasses.length,
      meanConf: it.meanConf || 0,
      classes: imageClasses,
    });
    for (const c of imageClasses) {
      let rec = byClass.get(c.label);
      if (!rec) {
        rec = {
          id: c.id,
          label: c.label,
          group: c.group || groupForLabel(c.label),
          color: c.color || colorForLabel(c.label),
          images: 0,
          coverageSum: 0,
          maxCoverage: 0,
          confSum: 0,
        };
        byClass.set(c.label, rec);
      }
      rec.images += 1;
      rec.coverageSum += c.coverage;
      if (c.coverage > rec.maxCoverage) rec.maxCoverage = c.coverage;
      rec.confSum += c.meanConf ?? 1;
    }
  }

  const nImages = Math.max(1, doneItems.length);
  const classes = [...byClass.values()]
    .map((r) => ({
      id: r.id,
      label: r.label,
      group: r.group,
      color: r.color,
      images: r.images,
      meanCoveragePct: (r.coverageSum / nImages) * 100,
      presentMeanCoveragePct: (r.coverageSum / Math.max(1, r.images)) * 100,
      maxCoveragePct: r.maxCoverage * 100,
      meanConf: r.confSum / Math.max(1, r.images),
    }))
    .sort((a, b) => b.meanCoveragePct - a.meanCoveragePct || b.images - a.images);

  const checklist = targetList.map((label) => {
    const rec = byClass.get(label);
    return {
      label,
      found: Boolean(rec && rec.images > 0),
      images: rec?.images || 0,
      meanCoveragePct: rec ? (rec.coverageSum / nImages) * 100 : 0,
    };
  });

  return {
    imageCount: doneItems.length,
    uniqueClasses: classes.length,
    classes,
    checklist,
    perImage,
  };
}

// ── Wild degradation stress probes + segmentation IoU drift ──────────────────────────────────

export const WILD_DEGRADATION_PROBES = Object.freeze([
  {
    id: "clean",
    label: "Clean baseline",
    kind: "Baseline",
    scale: 1,
    blurPx: 0,
    brightnessPct: 100,
    contrastPct: 100,
    borderCropFrac: 0,
    occFraction: 0,
    jpegDownscale: 1,
  },
  {
    id: "low-light",
    label: "Low light (38%)",
    kind: "Illumination",
    scale: 1,
    blurPx: 0,
    brightnessPct: 38,
    contrastPct: 92,
    borderCropFrac: 0,
    occFraction: 0,
    jpegDownscale: 1,
  },
  {
    id: "motion-blur",
    label: "Motion / lens blur (3.5px)",
    kind: "Blur",
    scale: 1,
    blurPx: 3.5,
    brightnessPct: 100,
    contrastPct: 100,
    borderCropFrac: 0,
    occFraction: 0,
    jpegDownscale: 1,
  },
  {
    id: "scale-25",
    label: "Downscale 0.25×",
    kind: "Resolution",
    scale: 0.25,
    blurPx: 0,
    brightnessPct: 100,
    contrastPct: 100,
    borderCropFrac: 0,
    occFraction: 0,
    jpegDownscale: 1,
  },
  {
    id: "border-crop",
    label: "Border crop (24%)",
    kind: "Framing",
    scale: 1,
    blurPx: 0,
    brightnessPct: 100,
    contrastPct: 100,
    borderCropFrac: 0.24,
    occFraction: 0,
    jpegDownscale: 1,
  },
  {
    id: "high-contrast",
    label: "Harsh contrast (175%)",
    kind: "Tone curve",
    scale: 1,
    blurPx: 0,
    brightnessPct: 82,
    contrastPct: 175,
    borderCropFrac: 0,
    occFraction: 0,
    jpegDownscale: 1,
  },
  {
    id: "jpeg-block",
    label: "Heavy JPEG block (0.18×)",
    kind: "Compression",
    scale: 1,
    blurPx: 0,
    brightnessPct: 100,
    contrastPct: 100,
    borderCropFrac: 0,
    occFraction: 0,
    jpegDownscale: 0.18,
  },
]);

export function buildProbeFilter(probe = {}) {
  const parts = [];
  const bright = Number(probe.brightnessPct);
  const contrast = Number(probe.contrastPct);
  const blur = Number(probe.blurPx);
  if (Number.isFinite(bright) && bright !== 100) parts.push(`brightness(${bright}%)`);
  if (Number.isFinite(contrast) && contrast !== 100) parts.push(`contrast(${contrast}%)`);
  if (Number.isFinite(blur) && blur > 0) parts.push(`blur(${blur.toFixed(1)}px)`);
  return parts.length ? parts.join(" ") : "none";
}

/**
 * Compare a degraded segmentation map against the clean baseline at matching (width × height)
 * dimensions: computes pixel agreement, macro mIoU across present classes, class recall retention,
 * mean confidence shift, and a pixel-agreement RGBA overlay (`diffRgba`).
 */
export function computeSegmentationDrift(
  baseLabelMap,
  baseConfMap,
  probeLabelMap,
  probeConfMap,
  width,
  height,
) {
  const n = Math.min(baseLabelMap.length, probeLabelMap.length, width * height);
  const diffRgba = new Uint8ClampedArray(Math.max(0, width * height) * 4);
  if (n <= 0) {
    return {
      pixelAgreement: 0,
      meanIou: 0,
      classRetention: 0,
      meanConfDrift: 0,
      baseClassCount: 0,
      probeClassCount: 0,
      retainedClassCount: 0,
      perClass: [],
      diffRgba,
    };
  }
  const baseCounts = new Int32Array(NUM_CLASSES);
  const probeCounts = new Int32Array(NUM_CLASSES);
  const interCounts = new Int32Array(NUM_CLASSES);
  let agree = 0;
  let baseConfSum = 0;
  let probeConfSum = 0;

  for (let i = 0; i < n; i++) {
    const b = baseLabelMap[i];
    const p = probeLabelMap[i];
    const o = i * 4;
    if (b === p) {
      agree += 1;
      diffRgba[o] = 28;
      diffRgba[o + 1] = 148;
      diffRgba[o + 2] = 94;
      diffRgba[o + 3] = 125;
    } else {
      diffRgba[o] = 214;
      diffRgba[o + 1] = 56;
      diffRgba[o + 2] = 56;
      diffRgba[o + 3] = 210;
    }
    if (b >= 0 && b < NUM_CLASSES) baseCounts[b] += 1;
    if (p >= 0 && p < NUM_CLASSES) probeCounts[p] += 1;
    if (b === p && b >= 0 && b < NUM_CLASSES) interCounts[b] += 1;
    if (baseConfMap) baseConfSum += baseConfMap[i] / 255;
    if (probeConfMap) probeConfSum += probeConfMap[i] / 255;
  }

  let iouSum = 0;
  let unionClasses = 0;
  let baseClasses = 0;
  let probeClasses = 0;
  let retainedClasses = 0;
  const perClass = [];

  for (let cid = 0; cid < NUM_CLASSES; cid++) {
    const bc = baseCounts[cid];
    const pc = probeCounts[cid];
    if (bc === 0 && pc === 0) continue;
    if (bc > 0) baseClasses += 1;
    if (pc > 0) probeClasses += 1;
    if (bc > 0 && pc > 0) retainedClasses += 1;
    const inter = interCounts[cid];
    const union = bc + pc - inter;
    const iou = union > 0 ? inter / union : 0;
    iouSum += iou;
    unionClasses += 1;
    perClass.push({
      id: cid,
      label: ADE20K_LABELS[cid],
      color: colorForClassId(cid),
      basePct: (bc / n) * 100,
      probePct: (pc / n) * 100,
      iou,
    });
  }
  perClass.sort((a, b) => (b.basePct + b.probePct) - (a.basePct + a.probePct));

  return {
    pixelAgreement: agree / n,
    meanIou: unionClasses ? iouSum / unionClasses : 0,
    classRetention: baseClasses ? retainedClasses / baseClasses : 0,
    meanConfDrift: baseConfMap && probeConfMap ? (probeConfSum - baseConfSum) / n : 0,
    baseClassCount: baseClasses,
    probeClassCount: probeClasses,
    retainedClassCount: retainedClasses,
    perClass,
    diffRgba,
  };
}

// ── Multi-model: SegFormer-B1 vs SegFormer-B0 per-class IoU & boundary disagreement ──────────

/**
 * Decode a SegFormer-B0 overlay RGBA buffer + `classes: [{ label, r, g, b }]` list (from
 * `../segformer-semantic/worker.js`) into an ADE20K class-index `Uint8Array(w * h)` (255 = unknown).
 */
export function decodeOverlayToLabelMap(overlayRgba, classes, width, height) {
  const n = width * height;
  const out = new Uint8Array(n);
  out.fill(255);
  const colorToClass = new Map();
  for (const c of classes || []) {
    const idx = classIndexForLabel(c.label);
    if (idx < 0) continue;
    const key = ((c.r & 255) << 16) | ((c.g & 255) << 8) | (c.b & 255);
    colorToClass.set(key, idx);
  }
  for (let i = 0; i < n; i++) {
    const o = i * 4;
    if (overlayRgba[o + 3] === 0) continue;
    const key = ((overlayRgba[o] & 255) << 16) | ((overlayRgba[o + 1] & 255) << 8) |
      (overlayRgba[o + 2] & 255);
    if (colorToClass.has(key)) out[i] = colorToClass.get(key);
  }
  return out;
}

/**
 * Compare B1 and B0 label maps at identical `(width × height)` dimensions. Computes overall pixel
 * agreement, boundary disagreement rate, macro mIoU, per-class IoU table, and an RGBA disagreement
 * overlay buffer (soft tint where B1 == B0; crisp crimson highlight where B1 != B0).
 */
export function compareB1VsB0(b1LabelMap, b0LabelMap, width, height) {
  const n = Math.min(b1LabelMap.length, b0LabelMap.length, width * height);
  const diffRgba = new Uint8ClampedArray(n * 4);
  if (n <= 0) {
    return {
      pixelAgreement: 0,
      disagreementRate: 0,
      boundaryDisagreementRate: 0,
      meanIou: 0,
      b1ClassCount: 0,
      b0ClassCount: 0,
      sharedClassCount: 0,
      b1OnlyCount: 0,
      b0OnlyCount: 0,
      rows: [],
      diffRgba,
    };
  }

  const b1Counts = new Int32Array(NUM_CLASSES);
  const b0Counts = new Int32Array(NUM_CLASSES);
  const interCounts = new Int32Array(NUM_CLASSES);
  let agree = 0;
  let valid = 0;
  let boundaryPixels = 0;
  let boundaryDisagree = 0;

  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const i = y * width + x;
      const c1 = b1LabelMap[i];
      const c0 = b0LabelMap[i];
      if (c1 < NUM_CLASSES) b1Counts[c1] += 1;
      if (c0 < NUM_CLASSES) b0Counts[c0] += 1;
      const isValid = c1 < NUM_CLASSES && c0 < NUM_CLASSES;
      if (isValid) valid += 1;

      const isEdge = (x + 1 < width && (b1LabelMap[i + 1] !== c1 || b0LabelMap[i + 1] !== c0)) ||
        (y + 1 < height && (b1LabelMap[i + width] !== c1 || b0LabelMap[i + width] !== c0));
      if (isEdge) boundaryPixels += 1;

      const o = i * 4;
      if (c1 === c0 && c1 < NUM_CLASSES) {
        agree += 1;
        interCounts[c1] += 1;
        const [r, g, b] = colorTupleForClassId(c1);
        diffRgba[o] = r;
        diffRgba[o + 1] = g;
        diffRgba[o + 2] = b;
        diffRgba[o + 3] = 55;
      } else {
        if (isEdge) boundaryDisagree += 1;
        diffRgba[o] = 220;
        diffRgba[o + 1] = 38;
        diffRgba[o + 2] = 38;
        diffRgba[o + 3] = isEdge ? 240 : 195;
      }
    }
  }

  const rows = [];
  let iouSum = 0;
  let b1ClassCount = 0;
  let b0ClassCount = 0;
  let sharedClassCount = 0;
  let b1OnlyCount = 0;
  let b0OnlyCount = 0;

  for (let cid = 0; cid < NUM_CLASSES; cid++) {
    const p1 = b1Counts[cid];
    const p0 = b0Counts[cid];
    if (p1 === 0 && p0 === 0) continue;
    if (p1 > 0) b1ClassCount += 1;
    if (p0 > 0) b0ClassCount += 1;
    let status = "Shared";
    if (p1 > 0 && p0 > 0) sharedClassCount += 1;
    else if (p1 > 0) {
      status = "B1-only";
      b1OnlyCount += 1;
    } else {
      status = "B0-only";
      b0OnlyCount += 1;
    }
    const inter = interCounts[cid];
    const union = p1 + p0 - inter;
    const iou = union > 0 ? inter / union : 0;
    iouSum += iou;
    const label = ADE20K_LABELS[cid];
    rows.push({
      id: cid,
      label,
      group: groupForLabel(label),
      color: colorForClassId(cid),
      b1Pct: (p1 / n) * 100,
      b0Pct: (p0 / n) * 100,
      areaDeltaPct: ((p1 - p0) / n) * 100,
      iou,
      status,
    });
  }
  rows.sort((a, b) => (b.b1Pct + b.b0Pct) - (a.b1Pct + a.b0Pct));

  const denom = Math.max(1, valid || n);
  return {
    pixelAgreement: agree / denom,
    disagreementRate: 1 - agree / denom,
    boundaryDisagreementRate: boundaryPixels ? boundaryDisagree / boundaryPixels : 0,
    meanIou: rows.length ? iouSum / rows.length : 0,
    b1ClassCount,
    b0ClassCount,
    sharedClassCount,
    b1OnlyCount,
    b0OnlyCount,
    rows,
    diffRgba,
  };
}

// ── OWASP-safe CSV, JSON, and Markdown exporters ─────────────────────────────────────────────

const FORMULA_LEAD = /^[\t\r\n ]*[=+\-@]|^[\t\r]/;

export function escapeCsvCell(value) {
  const raw = String(value ?? "");
  const safe = FORMULA_LEAD.test(raw) ? `'${raw}` : raw;
  return /[",\r\n]/.test(safe) ? `"${safe.replaceAll('"', '""')}"` : safe;
}

export function formatClassesCsv(classes = [], meta = {}) {
  const header = [
    "image",
    "width",
    "height",
    "conf_threshold",
    "class_id",
    "label",
    "group",
    "pixels",
    "coverage_pct",
    "mean_confidence",
    "upstream_model",
    "onnx_model",
  ].join(",");
  const rows = classes.map((c) =>
    [
      escapeCsvCell(meta.name || "scene"),
      escapeCsvCell(meta.width ?? ""),
      escapeCsvCell(meta.height ?? ""),
      escapeCsvCell(Number(meta.confThreshold || 0).toFixed(2)),
      escapeCsvCell(c.id),
      escapeCsvCell(c.label),
      escapeCsvCell(c.group || groupForLabel(c.label)),
      escapeCsvCell(c.pixels),
      escapeCsvCell((c.coverage * 100).toFixed(3)),
      escapeCsvCell((c.meanConf ?? 1).toFixed(4)),
      escapeCsvCell(UPSTREAM_MODEL),
      escapeCsvCell(ONNX_REPO),
    ].join(",")
  );
  return [header, ...rows].join("\n");
}

export function formatSegmentationJson(classes = [], meta = {}) {
  return JSON.stringify(
    {
      schema: "webai-showcase.semantic-segmentation.v1",
      upstreamModel: UPSTREAM_MODEL,
      model: "Xenova/segformer-b1-finetuned-ade-512-512",
      onnxFile: ONNX_FILE,
      architecture: ARCHITECTURE,
      task: TASK,
      dtype: DTYPE,
      device: DEVICE,
      license: LICENSE,
      image: meta.name || "scene",
      width: meta.width ?? null,
      height: meta.height ?? null,
      confThreshold: Number(meta.confThreshold || 0),
      ms: meta.ms ?? null,
      logitsShape: meta.logitsShape ?? null,
      meanConf: meta.meanConf ?? null,
      classCount: classes.length,
      classes: classes.map((c) => ({
        id: c.id,
        label: c.label,
        group: c.group || groupForLabel(c.label),
        pixels: c.pixels,
        coveragePct: Number((c.coverage * 100).toFixed(3)),
        meanConfidence: Number((c.meanConf ?? 1).toFixed(4)),
      })),
    },
    null,
    2,
  );
}

export function formatBatchCsv(inv) {
  const header = [
    "image",
    "width",
    "height",
    "ms",
    "class_id",
    "label",
    "group",
    "coverage_pct",
    "mean_confidence",
    "upstream_model",
  ].join(",");
  const rows = [];
  for (const img of inv?.perImage || []) {
    for (const c of img.classes || []) {
      rows.push(
        [
          escapeCsvCell(img.name),
          escapeCsvCell(img.width),
          escapeCsvCell(img.height),
          escapeCsvCell(img.ms),
          escapeCsvCell(c.id),
          escapeCsvCell(c.label),
          escapeCsvCell(c.group || groupForLabel(c.label)),
          escapeCsvCell((c.coverage * 100).toFixed(3)),
          escapeCsvCell((c.meanConf ?? 1).toFixed(4)),
          escapeCsvCell(UPSTREAM_MODEL),
        ].join(","),
      );
    }
  }
  return [header, ...rows].join("\n");
}

export function formatBatchJson(inv, meta = {}) {
  return JSON.stringify(
    {
      schema: "webai-showcase.semantic-batch.v1",
      upstreamModel: UPSTREAM_MODEL,
      model: "Xenova/segformer-b1-finetuned-ade-512-512",
      architecture: ARCHITECTURE,
      dtype: DTYPE,
      device: DEVICE,
      license: LICENSE,
      confThreshold: Number(meta.confThreshold || 0),
      imageCount: inv?.imageCount || 0,
      uniqueClasses: inv?.uniqueClasses || 0,
      checklist: inv?.checklist || [],
      aggregatedClasses: inv?.classes || [],
      perImage: inv?.perImage || [],
    },
    null,
    2,
  );
}

export function formatBatchMarkdown(inv) {
  const lines = [
    `# SegFormer-B1 ADE20K Scene Audit`,
    ``,
    `- Upstream checkpoint: \`${UPSTREAM_MODEL}\``,
    `- Browser ONNX: \`${ONNX_REPO}\` (${SIZE_MB} MB \`${DTYPE}\` \`${DEVICE}\`)`,
    `- Scenes audited: **${inv?.imageCount || 0}** · Unique ADE20K classes: **${
      inv?.uniqueClasses || 0
    }**`,
    ``,
    `## Top Aggregated Classes`,
    ``,
    `| Class | Group | Scenes | Mean area % | Max area % | Mean conf |`,
    `| --- | --- | ---: | ---: | ---: | ---: |`,
  ];
  for (const c of (inv?.classes || []).slice(0, 25)) {
    lines.push(
      `| ${c.label.replaceAll("|", "\\|")} | ${c.group} | ${c.images} | ${
        c.meanCoveragePct.toFixed(2)
      }% | ${c.maxCoveragePct.toFixed(2)}% | ${(c.meanConf * 100).toFixed(1)}% |`,
    );
  }
  if (inv?.checklist?.length) {
    lines.push(``, `## Target Checklist`, ``);
    for (const item of inv.checklist) {
      lines.push(
        `- [${item.found ? "x" : " "}] \`${item.label}\` — ${item.images} scene(s), ${
          item.meanCoveragePct.toFixed(2)
        }% mean area`,
      );
    }
  }
  return lines.join("\n");
}

export function formatComparisonJson(payload = {}) {
  return JSON.stringify(
    {
      schema: "webai-showcase.segformer-comparison.v1",
      upstreamModel: UPSTREAM_MODEL,
      model: "Xenova/segformer-b1-finetuned-ade-512-512",
      stage2UpstreamModel: STAGE2_UPSTREAM,
      stage2Model: STAGE2_REPO,
      architecture: ARCHITECTURE,
      dtype: DTYPE,
      device: DEVICE,
      license: LICENSE,
      generatedAt: new Date().toISOString(),
      ...payload,
    },
    null,
    2,
  );
}
