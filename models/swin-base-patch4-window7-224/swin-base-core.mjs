// Swin-Base (Patch4 Window7 224) — pure, DOM-free domain logic, math, preset catalog,
// hierarchical [2, 2, 18, 2] stage metadata, preprocessing inspection, crop/scale/orientation
// ablation, calibration curve math, batch triage, OOD/corruption stress suite, head-to-head
// Swin-Tiny vs Swin-Base comparison, and OWASP formula-safe exports.
//
// Upstream: microsoft/swin-base-patch4-window7-224 (Apache-2.0)
// ONNX:     Xenova/swin-base-patch4-window7-224 (onnx/model_quantized.onnx, 97,248,189 B;
//           + config.json 70,035 B + preprocessor_config.json 390 B = 97,318,614 B = 97.32 MB q8)
// Arch:     SwinForImageClassification — 4x4 patch partition, 7x7 shifted-window self-attention,
//           depths [2, 2, 18, 2], heads [4, 8, 16, 32], dims [128, 256, 512, 1024],
//           embed_dim 128, hidden_size 1024, spatial progression 56x56 -> 28x28 -> 14x14 -> 7x7,
//           ~88M params, 1,000 ImageNet-1k classes.

export const SLUG = "swin-base-patch4-window7-224";
export const UPSTREAM_MODEL = "microsoft/swin-base-patch4-window7-224";
export const ONNX_REPO = "Xenova/swin-base-patch4-window7-224";
export const ONNX_FILE = "onnx/model_quantized.onnx";
export const TASK = "image-classification";
export const MODALITY = "vision";
export const FAMILY = "swin-patch4-window7";
export const ARCHITECTURE =
  "SwinForImageClassification (4×4 patch partition, 7×7 shifted windows, depths [2, 2, 18, 2], embed_dim 128, hidden_size 1024, ~88M params)";
export const IMAGE_PROCESSOR =
  "ViTFeatureExtractor (224×224 bicubic resize, rescale 1/255, mean [0.485, 0.456, 0.406], std [0.229, 0.224, 0.225])";
export const LICENSE_NAME = "Apache-2.0";
export const DEVICE = "wasm";
export const DTYPE = "q8";

export const CONFIG_BYTES = 70035;
export const PREPROCESSOR_BYTES = 390;
export const Q8_MODEL_BYTES = 97248189;
export const Q8_BYTES = Q8_MODEL_BYTES + CONFIG_BYTES + PREPROCESSOR_BYTES; // 97,318,614 B
export const Q8_SIZE_MB = 97.32;
export const Q4_MODEL_BYTES = 64255140;
export const Q4_BYTES = Q4_MODEL_BYTES + CONFIG_BYTES + PREPROCESSOR_BYTES; // 64,325,565 B
export const Q4_SIZE_MB = 64.33;
export const FP16_MODEL_BYTES = 181882670;
export const FP16_BYTES = FP16_MODEL_BYTES + CONFIG_BYTES + PREPROCESSOR_BYTES; // 181,953,095 B
export const FP16_SIZE_MB = 181.95;

export const INPUT_SIZE = 224;
export const PATCH_SIZE = 4;
export const WINDOW_SIZE = 7;
export const PATCH_GRID = INPUT_SIZE / PATCH_SIZE; // 56
export const MAX_PREP_EDGE = 448;
export const NUM_CLASSES = 1000;

export const IMAGENET_MEAN = Object.freeze([0.485, 0.456, 0.406]);
export const IMAGENET_STD = Object.freeze([0.229, 0.224, 0.225]);

export const DTYPE_OPTIONS = Object.freeze([
  Object.freeze({
    id: "q8",
    label: "q8 INT8 (97.32 MB · Default)",
    sizeMB: Q8_SIZE_MB,
    bytes: Q8_BYTES,
    file: "onnx/model_quantized.onnx",
  }),
  Object.freeze({
    id: "q4",
    label: "q4 INT4 (64.33 MB)",
    sizeMB: Q4_SIZE_MB,
    bytes: Q4_BYTES,
    file: "onnx/model_q4.onnx",
  }),
  Object.freeze({
    id: "fp16",
    label: "fp16 Half (181.95 MB)",
    sizeMB: FP16_SIZE_MB,
    bytes: FP16_BYTES,
    file: "onnx/model_fp16.onnx",
  }),
]);

export function getDtypeOption(dtype) {
  const key = String(dtype || DTYPE).toLowerCase();
  return DTYPE_OPTIONS.find((opt) => opt.id === key) || DTYPE_OPTIONS[0];
}

// Swin-Base hierarchical stage geometry from Xenova/swin-base-patch4-window7-224 config.json.
export const SWIN_BASE_STAGES = Object.freeze([
  Object.freeze({
    stage: 1,
    name: "Patch Partition + Stage 1",
    resolution: 56,
    tokens: 3136,
    channels: 128,
    depth: 2,
    heads: 4,
    windowGrid: "8×8 windows of 7×7 tokens",
    receptiveNote: "4×4 px patches (embed_dim 128); W-MSA + SW-MSA shifts by 3 tokens (12 px)",
  }),
  Object.freeze({
    stage: 2,
    name: "Patch Merging + Stage 2",
    resolution: 28,
    tokens: 784,
    channels: 256,
    depth: 2,
    heads: 8,
    windowGrid: "4×4 windows of 7×7 tokens",
    receptiveNote: "8×8 px effective tokens; 16 windows partition the full 224×224 frame",
  }),
  Object.freeze({
    stage: 3,
    name: "Patch Merging + Stage 3",
    resolution: 14,
    tokens: 196,
    channels: 512,
    depth: 18,
    heads: 16,
    windowGrid: "2×2 windows of 7×7 tokens",
    receptiveNote: "16×16 px tokens; 18 deep blocks (3× Swin-Tiny's 6) mix cross-quadrant context",
  }),
  Object.freeze({
    stage: 4,
    name: "Patch Merging + Stage 4",
    resolution: 7,
    tokens: 49,
    channels: 1024,
    depth: 2,
    heads: 32,
    windowGrid: "1×1 global 7×7 window",
    receptiveNote: "32×32 px tokens; hidden_size 1024 → LayerNorm → global pool → 1,000 logits",
  }),
]);

// Multi-model Stage 1: Swin-Tiny (reusing ../swin-tiny/worker.js) vs Stage 2: Swin-Base.
export const SWIN_TINY_UPSTREAM = "microsoft/swin-tiny-patch4-window7-224";
export const SWIN_TINY_ONNX_REPO = "Xenova/swin-tiny-patch4-window7-224";
export const SWIN_TINY_BYTES = 32321076 + 70032 + 390; // 32,391,498 B
export const SWIN_TINY_SIZE_MB = 32.39;
export const SWIN_TINY_PARAMS = "28.3M";
export const SWIN_BASE_PARAMS = "88M";
export const COMBINED_SIZE_MB = Number((SWIN_TINY_SIZE_MB + Q8_SIZE_MB).toFixed(2)); // 129.71 MB

export const DEFAULT_TOP_K = 5;
export const MIN_TOP_K = 3;
export const MAX_TOP_K = 10;

export const TRIAGE_DEFAULTS = Object.freeze({
  high: 0.55,
  low: 0.25,
});

// Verified rights-cleared assets from media/manifest.json & image-provenance/ledger.json.
export const PRESET_IMAGES = Object.freeze([
  Object.freeze({
    id: "obj-cat",
    label: "Domestic Cat",
    repoPath: "media/assets/obj-cat.jpg",
    alt: "A black-and-white domestic cat sitting on a sofa",
    width: 1200,
    height: 1600,
    creator: "Smirkybec",
    license: "CC-BY-SA-4.0",
    domain: "Animals",
  }),
  Object.freeze({
    id: "dog-outdoor",
    label: "Dog on Grass",
    repoPath: "media/assets/dog-outdoor.jpg",
    alt: "A dog standing outdoors on green grass",
    width: 1275,
    height: 978,
    creator: "Collins, Tudor Washington, 1898-1970, photographer",
    license: "CC-BY-4.0",
    domain: "Animals",
  }),
  Object.freeze({
    id: "food-pizza",
    label: "Pizza Plate",
    repoPath: "media/assets/food-pizza.jpg",
    alt: "A pizza on a round plate with a fork",
    width: 1280,
    height: 960,
    creator: "JIP",
    license: "CC-BY-SA-4.0",
    domain: "Food",
  }),
  Object.freeze({
    id: "bicycle-object",
    label: "Bicycle",
    repoPath: "media/assets/bicycle-object.jpg",
    alt: "A bicycle parked outdoors against a wall",
    width: 1600,
    height: 1200,
    creator: "Ingolfson",
    license: "Public-Domain",
    domain: "Vehicles",
  }),
  Object.freeze({
    id: "fashion-sneaker",
    label: "Canvas Sneaker",
    repoPath: "media/assets/fashion-sneaker.jpg",
    alt: "A white canvas sneaker photographed as a museum specimen",
    width: 960,
    height: 595,
    creator: "Daderot",
    license: "CC0-1.0",
    domain: "Objects",
  }),
  Object.freeze({
    id: "fruit-still-life",
    label: "Fruit Still Life",
    repoPath: "media/assets/fruit-still-life.jpg",
    alt: "Assorted fresh citrus fruits arranged in a still life",
    width: 1600,
    height: 1054,
    creator: "Scott Bauer, USDA",
    license: "Public-Domain",
    domain: "Food",
  }),
  Object.freeze({
    id: "food-sushi",
    label: "Sushi Platter",
    repoPath: "media/assets/food-sushi.jpg",
    alt: "Sushi rolls arranged on a plate",
    width: 1024,
    height: 768,
    creator: "Priscila Guimarães",
    license: "CC-BY-SA-2.0",
    domain: "Food",
  }),
  Object.freeze({
    id: "food-salad",
    label: "Vegetable Salad",
    repoPath: "media/assets/food-salad.jpg",
    alt: "A bowl of mixed vegetable salad",
    width: 1280,
    height: 720,
    creator: "Suyash Dwivedi",
    license: "CC-BY-SA-4.0",
    domain: "Food",
  }),
  Object.freeze({
    id: "obj-room",
    label: "Bedroom Interior",
    repoPath: "media/assets/obj-room.jpg",
    alt: "A furnished bedroom interior with wooden headboard",
    width: 1280,
    height: 854,
    creator: "Sgerbic",
    license: "CC-BY-SA-4.0",
    domain: "Interiors",
  }),
  Object.freeze({
    id: "city-street",
    label: "Street Scene",
    repoPath: "media/assets/city-street.jpg",
    alt: "Narrow historic street scene with buildings and pedestrians",
    width: 1063,
    height: 1600,
    creator: "Ken & Nyetta",
    license: "CC-BY-2.0",
    domain: "Scenes",
  }),
  Object.freeze({
    id: "mountain-landscape",
    label: "Alpine Peaks",
    repoPath: "media/assets/mountain-landscape.jpg",
    alt: "Snow-capped mountain peaks above an alpine valley",
    width: 1600,
    height: 893,
    creator: "KennyOMG",
    license: "CC-BY-SA-3.0",
    domain: "Landscapes",
  }),
]);

export const OOD_PRESET_IMAGES = Object.freeze([
  Object.freeze({
    id: "wood-texture",
    label: "Painted Planks (Texture)",
    repoPath: "media/assets/wood-texture.jpg",
    alt: "Repeating white painted wood planks texture",
    width: 1225,
    height: 1600,
    creator: "Nikodem Nijaki",
    license: "CC-BY-SA-3.0",
    domain: "OOD Texture",
  }),
  Object.freeze({
    id: "statistics-chart",
    label: "Bar Chart (Synthetic)",
    repoPath: "media/assets/statistics-chart.jpg",
    alt: "Vertical bar chart graphic with text axes",
    width: 967,
    height: 670,
    creator: "User:Dcrjsr",
    license: "CC-BY-SA-3.0",
    domain: "OOD Graphic",
  }),
  Object.freeze({
    id: "glass-transparency",
    label: "Glass Circle (Refraction)",
    repoPath: "media/assets/glass-transparency.jpg",
    alt: "Transparent glass circle refracting background colours",
    width: 1600,
    height: 1071,
    creator: "steven powell",
    license: "CC-BY-2.0",
    domain: "OOD Optics",
  }),
  Object.freeze({
    id: "night-city",
    label: "Night Skyline (Low-Light)",
    repoPath: "media/assets/night-city.jpg",
    alt: "Low-light night city skyline panorama across water",
    width: 1600,
    height: 800,
    creator: "King of Hearts",
    license: "CC-BY-SA-3.0",
    domain: "Low-Light",
  }),
]);

export const WILD_PRESETS = Object.freeze([
  PRESET_IMAGES[2], // food-pizza
  PRESET_IMAGES[0], // obj-cat
  PRESET_IMAGES[3], // bicycle-object
  ...OOD_PRESET_IMAGES,
]);

export const MULTI_MODEL_PRESETS = Object.freeze([
  PRESET_IMAGES[0], // obj-cat
  PRESET_IMAGES[1], // dog-outdoor
  PRESET_IMAGES[2], // food-pizza
  PRESET_IMAGES[3], // bicycle-object
  PRESET_IMAGES[5], // fruit-still-life
  PRESET_IMAGES[7], // food-salad
  PRESET_IMAGES[8], // obj-room
  PRESET_IMAGES[9], // city-street
]);

export function findPreset(id) {
  return [...PRESET_IMAGES, ...OOD_PRESET_IMAGES].find((p) => p.id === id) || null;
}

export function clamp(value, min, max) {
  const n = Number(value);
  if (!Number.isFinite(n)) return min;
  return Math.min(max, Math.max(min, n));
}

export function formatPct(p, digits = 1) {
  const n = Number(p);
  if (!Number.isFinite(n)) return "–";
  return `${(n * 100).toFixed(digits)}%`;
}

export function validateImageDimensions(width, height) {
  const w = Number(width);
  const h = Number(height);
  if (!Number.isFinite(w) || !Number.isFinite(h) || w <= 0 || h <= 0) {
    return { ok: false, error: `Invalid image dimensions (${width}×${height}).` };
  }
  return { ok: true, width: Math.round(w), height: Math.round(h) };
}

export function computeBoundedDimensions(width, height, maxEdge = MAX_PREP_EDGE) {
  const check = validateImageDimensions(width, height);
  if (!check.ok) throw new Error(check.error);
  const scale = Math.min(1, maxEdge / Math.max(check.width, check.height));
  return {
    width: Math.max(1, Math.round(check.width * scale)),
    height: Math.max(1, Math.round(check.height * scale)),
    scale,
  };
}

/** Flatten RGBA onto an opaque white background and drop alpha -> RGB Uint8ClampedArray. */
export function flattenRgbaToWhiteRgb(rgba, width, height) {
  const check = validateImageDimensions(width, height);
  if (!check.ok) throw new Error(check.error);
  const pxCount = check.width * check.height;
  if (!rgba || rgba.length < pxCount * 4) {
    throw new Error(`Invalid RGBA buffer length (${rgba?.length ?? 0} < ${pxCount * 4}).`);
  }
  const rgb = new Uint8ClampedArray(pxCount * 3);
  for (let i = 0, j = 0; i < pxCount * 4; i += 4, j += 3) {
    const a = rgba[i + 3] / 255;
    const inv = 1 - a;
    rgb[j] = Math.round(rgba[i] * a + 255 * inv);
    rgb[j + 1] = Math.round(rgba[i + 1] * a + 255 * inv);
    rgb[j + 2] = Math.round(rgba[i + 2] * a + 255 * inv);
  }
  return rgb;
}

/** Inspect 224x224 ImageNet RGB channel statistics after ViTFeatureExtractor rescale + normalize. */
export function computePreprocessStats(rgba, width = INPUT_SIZE, height = INPUT_SIZE) {
  const check = validateImageDimensions(width, height);
  if (!check.ok) throw new Error(check.error);
  const pxCount = check.width * check.height;
  if (!rgba || rgba.length < pxCount * 4) {
    throw new Error(`Invalid RGBA buffer length (${rgba?.length ?? 0} < ${pxCount * 4}).`);
  }
  const sumRaw = [0, 0, 0];
  for (let i = 0; i < pxCount * 4; i += 4) {
    sumRaw[0] += rgba[i] / 255;
    sumRaw[1] += rgba[i + 1] / 255;
    sumRaw[2] += rgba[i + 2] / 255;
  }
  const channels = ["R", "G", "B"].map((name, c) => {
    const rawMean = sumRaw[c] / pxCount;
    const normMean = (rawMean - IMAGENET_MEAN[c]) / IMAGENET_STD[c];
    return {
      channel: name,
      rawMean,
      normMean,
      targetMean: IMAGENET_MEAN[c],
      targetStd: IMAGENET_STD[c],
    };
  });
  return {
    width: check.width,
    height: check.height,
    patchCount: (check.width / PATCH_SIZE) * (check.height / PATCH_SIZE),
    channels,
  };
}

/** Shannon entropy in bits over a probability vector (normalised if rawSum > 0). */
export function shannonEntropyBits(scores) {
  const vals = (Array.isArray(scores) ? scores : [])
    .map((s) => Number(typeof s === "number" ? s : s?.score))
    .filter((v) => Number.isFinite(v) && v > 0);
  const sum = vals.reduce((a, b) => a + b, 0);
  if (!(sum > 0)) return 0;
  let h = 0;
  for (const v of vals) {
    const p = v / sum;
    if (p > 0) h -= p * Math.log2(p);
  }
  return h;
}

/**
 * Parse raw Transformers.js `image-classification` output into ranked predictions, real nanCount,
 * top-1 vs top-2 margin, top-5 cumulative probability mass, and Shannon entropy.
 */
export function analyzeClassification(rawScores, { topK = DEFAULT_TOP_K } = {}) {
  const k = Math.round(clamp(topK, 1, NUM_CLASSES));
  const list = Array.isArray(rawScores?.[0])
    ? rawScores[0]
    : Array.isArray(rawScores)
    ? rawScores
    : [];

  let nanCount = 0;
  const valid = [];
  for (const item of list) {
    const score = Number(item?.score);
    const label = String(item?.label ?? "").trim();
    if (!Number.isFinite(score)) {
      nanCount += 1;
      continue;
    }
    if (!label) continue;
    valid.push({ label, score: Math.max(0, score) });
  }

  valid.sort((a, b) => b.score - a.score);
  const top1 = valid[0] || null;
  const top2 = valid[1] || null;
  const margin = top1 && top2 ? Math.max(0, top1.score - top2.score) : top1 ? top1.score : 0;
  const rawSum = valid.reduce((acc, item) => acc + item.score, 0);
  const top5Mass = valid.slice(0, 5).reduce((acc, item) => acc + item.score, 0);
  const entropyBits = shannonEntropyBits(valid);

  return {
    valid: valid.length > 0,
    top: valid.slice(0, k),
    all: valid,
    top1,
    top2,
    margin,
    rawSum,
    top5Mass,
    entropyBits,
    nanCount,
  };
}

export function findLabelScore(scores, targetLabel) {
  const target = String(targetLabel ?? "").trim().toLowerCase();
  if (!target) return 0;
  for (const item of Array.isArray(scores) ? scores : []) {
    if (String(item?.label ?? "").trim().toLowerCase() === target) {
      const s = Number(item.score);
      return Number.isFinite(s) ? Math.max(0, s) : 0;
    }
  }
  return 0;
}

/** Center-square crop region for Swin 224x224 framing tests (e.g. tight 60% center crop). */
export function computeCenterCropRect(width, height, pct = 1) {
  const check = validateImageDimensions(width, height);
  if (!check.ok) throw new Error(check.error);
  const ratio = clamp(pct, 0.2, 1);
  if (ratio >= 0.999) {
    return { x: 0, y: 0, w: check.width, h: check.height };
  }
  const minSide = Math.min(check.width, check.height);
  const side = Math.max(1, Math.round(minSide * ratio));
  return {
    x: Math.round((check.width - side) / 2),
    y: Math.round((check.height - side) / 2),
    w: side,
    h: side,
  };
}

/** Shifted-window (7x7) crop/scale & orientation ablation specs for basics/. */
export const ABLATION_SPECS = Object.freeze([
  Object.freeze({
    id: "full-100",
    label: "Full Frame (100%)",
    kind: "crop",
    cropPct: 1,
    rotateDeg: 0,
    mirrorH: false,
    dx: 0,
    dy: 0,
    note: "Unmodified 224×224 bicubic resize across full image",
  }),
  Object.freeze({
    id: "crop-75",
    label: "Center Crop (75%)",
    kind: "crop",
    cropPct: 0.75,
    rotateDeg: 0,
    mirrorH: false,
    dx: 0,
    dy: 0,
    note: "Central 75% square zoomed into 56×56 patch grid",
  }),
  Object.freeze({
    id: "crop-50",
    label: "Tight Crop (50%)",
    kind: "crop",
    cropPct: 0.5,
    rotateDeg: 0,
    mirrorH: false,
    dx: 0,
    dy: 0,
    note: "Central 50% zoom — tests fine-grained texture dominance",
  }),
  Object.freeze({
    id: "shift-w14",
    label: "Half-Window Shift (+14 px)",
    kind: "shift",
    cropPct: 1,
    rotateDeg: 0,
    mirrorH: false,
    dx: 14,
    dy: 14,
    note: "Shifts boundaries by half a Stage-2 7×7 window (14 px)",
  }),
  Object.freeze({
    id: "mirror-h",
    label: "Horizontal Mirror",
    kind: "mirror",
    cropPct: 1,
    rotateDeg: 0,
    mirrorH: true,
    dx: 0,
    dy: 0,
    note: "Left-right reflection testing relative position bias symmetry",
  }),
  Object.freeze({
    id: "rot-90",
    label: "Rotation 90° CW",
    kind: "rotate",
    cropPct: 1,
    rotateDeg: 90,
    mirrorH: false,
    dx: 0,
    dy: 0,
    note: "90° orientation change breaking canonical vertical priors",
  }),
]);

/** Compare two dtype runs (e.g. q8 vs q4/fp16) on top-1 agreement, probability shift, and latency. */
export function compareQuantRuns(baseRun, altRun) {
  const baseA = baseRun?.analysis;
  const altA = altRun?.analysis;
  if (!baseA?.valid || !altA?.valid || !baseA.top1 || !altA.top1) return null;

  const baseTop1 = baseA.top1;
  const altTop1 = altA.top1;
  const top1Match = baseTop1.label.toLowerCase() === altTop1.label.toLowerCase();
  const baseScoreInAlt = findLabelScore(altA.all, baseTop1.label);
  const top1ScoreDelta = altTop1.score - baseTop1.score;
  const targetProbShift = baseScoreInAlt - baseTop1.score;

  const unionLabels = new Set([
    ...baseA.top.map((x) => x.label.toLowerCase()),
    ...altA.top.map((x) => x.label.toLowerCase()),
  ]);
  let l1Diff = 0;
  for (const lbl of unionLabels) {
    l1Diff += Math.abs(findLabelScore(baseA.all, lbl) - findLabelScore(altA.all, lbl));
  }

  const baseMs = Number(baseRun.ms) || 0;
  const altMs = Number(altRun.ms) || 0;
  const speedup = baseMs > 0 && altMs > 0 ? altMs / baseMs : null;

  return {
    baseDtype: baseRun.dtype || "q8",
    altDtype: altRun.dtype || "q4",
    top1Match,
    baseTop1Label: baseTop1.label,
    baseTop1Score: baseTop1.score,
    altTop1Label: altTop1.label,
    altTop1Score: altTop1.score,
    top1ScoreDelta,
    targetProbShift,
    topKL1Diff: l1Diff,
    baseEntropyBits: baseA.entropyBits,
    altEntropyBits: altA.entropyBits,
    baseMs,
    altMs,
    speedup,
  };
}

/** Build calibration & entropy summary rows across a multi-sample sweep. */
export function summarizeCalibrationCurve(rows = []) {
  const valid = (Array.isArray(rows) ? rows : []).filter((r) =>
    r?.analysis?.valid && r.analysis.top1
  );
  if (!valid.length) {
    return {
      count: 0,
      meanTop1: null,
      meanMargin: null,
      meanEntropyBits: null,
      meanTop5Mass: null,
    };
  }
  const n = valid.length;
  const meanTop1 = valid.reduce((s, r) => s + r.analysis.top1.score, 0) / n;
  const meanMargin = valid.reduce((s, r) => s + r.analysis.margin, 0) / n;
  const meanEntropyBits = valid.reduce((s, r) => s + r.analysis.entropyBits, 0) / n;
  const meanTop5Mass = valid.reduce((s, r) => s + r.analysis.top5Mass, 0) / n;
  return { count: n, meanTop1, meanMargin, meanEntropyBits, meanTop5Mass };
}

/** Triage tier for batch image triage: "high" | "ambiguous" | "low". */
export function triageClassification(top1Score, thresholds = TRIAGE_DEFAULTS) {
  const s = Number(top1Score);
  const high = clamp(thresholds?.high ?? TRIAGE_DEFAULTS.high, 0.05, 0.99);
  const low = clamp(thresholds?.low ?? TRIAGE_DEFAULTS.low, 0.01, high - 0.01);
  if (!Number.isFinite(s) || s < low) return "low";
  if (s >= high) return "high";
  return "ambiguous";
}

export function triageLabel(tier) {
  if (tier === "high") return "High";
  if (tier === "ambiguous") return "Ambiguous";
  return "Low";
}

/** Filter batch queue items by confidence tier and tag/filename search query. */
export function filterBatchItems(
  items = [],
  { tier = "all", query = "", thresholds = TRIAGE_DEFAULTS } = {},
) {
  const q = String(query ?? "").trim().toLowerCase();
  const targetTier = String(tier || "all").toLowerCase();

  return (Array.isArray(items) ? items : []).filter((it) => {
    if (!it) return false;
    const isDone = it.state === "done" && it.analysis?.valid && it.analysis?.top1;
    const itemTier = isDone ? triageClassification(it.analysis.top1.score, thresholds) : null;
    if (targetTier !== "all") {
      if (!isDone || itemTier !== targetTier) return false;
    }
    if (!q) return true;
    const haystack = [
      it.name,
      it.analysis?.top1?.label,
      ...(it.analysis?.top || []).map((x) => x.label),
    ]
      .filter(Boolean)
      .join(" ")
      .toLowerCase();
    return haystack.includes(q);
  });
}

/** Build a 5-bin confidence histogram (0-20%, 20-40%, 40-60%, 60-80%, 80-100%). */
export function buildConfidenceHistogram(items = []) {
  const bins = [
    { id: "0-20", label: "0–20%", min: 0, max: 0.2, count: 0 },
    { id: "20-40", label: "20–40%", min: 0.2, max: 0.4, count: 0 },
    { id: "40-60", label: "40–60%", min: 0.4, max: 0.6, count: 0 },
    { id: "60-80", label: "60–80%", min: 0.6, max: 0.8, count: 0 },
    { id: "80-100", label: "80–100%", min: 0.8, max: 1.01, count: 0 },
  ];
  let total = 0;
  for (const it of Array.isArray(items) ? items : []) {
    if (it?.state !== "done" || !it?.analysis?.valid || !it?.analysis?.top1) continue;
    const s = clamp(it.analysis.top1.score, 0, 1);
    const bin = bins.find((b) => s >= b.min && s < b.max) || bins[bins.length - 1];
    bin.count += 1;
    total += 1;
  }
  return { bins, total };
}

/** Count distinct top-1 ImageNet tags across completed batch items, sorted by frequency. */
export function collectTagCounts(items = []) {
  const counts = new Map();
  for (const it of Array.isArray(items) ? items : []) {
    if (it?.state !== "done" || !it?.analysis?.valid || !it?.analysis?.top1) continue;
    const label = it.analysis.top1.label;
    counts.set(label, (counts.get(label) || 0) + 1);
  }
  return [...counts.entries()]
    .map(([label, count]) => ({ label, count }))
    .sort((a, b) => b.count - a.count || a.label.localeCompare(b.label));
}

export function aggregateBatch(items = [], thresholds = TRIAGE_DEFAULTS) {
  const done = items.filter((it) => it?.state === "done" && it?.analysis?.valid);
  let highCount = 0;
  let ambiguousCount = 0;
  let lowCount = 0;
  let sumTop1 = 0;
  let sumEntropy = 0;
  let sumMs = 0;
  const classes = new Set();

  for (const it of done) {
    const a = it.analysis;
    const tier = triageClassification(a.top1.score, thresholds);
    if (tier === "high") highCount += 1;
    else if (tier === "ambiguous") ambiguousCount += 1;
    else lowCount += 1;
    sumTop1 += a.top1.score;
    sumEntropy += a.entropyBits;
    sumMs += Number(it.ms) || 0;
    classes.add(a.top1.label);
  }

  const n = done.length;
  return {
    count: n,
    highCount,
    ambiguousCount,
    lowCount,
    meanTop1: n ? sumTop1 / n : null,
    meanEntropyBits: n ? sumEntropy / n : null,
    meanMs: n ? Math.round(sumMs / n) : null,
    uniqueTop1Count: classes.size,
  };
}

export const OVERVIEW_CSV_COLUMNS = Object.freeze([
  "rank",
  "label",
  "probability",
  "probability_pct",
]);

export const BATCH_CSV_COLUMNS = Object.freeze([
  "name",
  "top1_label",
  "top1_confidence_pct",
  "top2_label",
  "top3_label",
  "margin_pct",
  "entropy_bits",
  "triage",
  "latency_ms",
  "nan_count",
]);

export function buildBatchCsvRows(items = [], thresholds = TRIAGE_DEFAULTS) {
  const rows = [];
  for (const it of items) {
    if (it?.state !== "done" || !it?.analysis?.valid) continue;
    const a = it.analysis;
    const tier = triageClassification(a.top1.score, thresholds);
    rows.push({
      name: it.name || "image",
      top1_label: a.top1.label,
      top1_confidence_pct: (a.top1.score * 100).toFixed(2),
      top2_label: a.top2?.label || "",
      top3_label: a.top?.[2]?.label || "",
      margin_pct: (a.margin * 100).toFixed(2),
      entropy_bits: a.entropyBits.toFixed(3),
      triage: triageLabel(tier),
      latency_ms: Math.round(Number(it.ms) || 0),
      nan_count: Number(it.nanCount) || 0,
    });
  }
  return rows;
}

/** Wild route OOD, occlusion, blur, high-contrast, inverted, and noisy-texture stress suite. */
export const WILD_STRESS_SPECS = Object.freeze([
  Object.freeze({
    id: "clean",
    label: "Clean Baseline",
    group: "baseline",
    kind: "clean",
    params: Object.freeze({}),
  }),
  Object.freeze({
    id: "occ-center",
    label: "Center Occlusion (25%)",
    group: "occlusion",
    kind: "occlude",
    params: Object.freeze({ occFraction: 0.5 }),
  }),
  Object.freeze({
    id: "blur-4",
    label: "Gaussian Blur (4px)",
    group: "corruption",
    kind: "filter",
    params: Object.freeze({ blur: 4 }),
  }),
  Object.freeze({
    id: "high-contrast",
    label: "High Contrast (200%)",
    group: "corruption",
    kind: "filter",
    params: Object.freeze({ contrast: 200, brightness: 105 }),
  }),
  Object.freeze({
    id: "invert-100",
    label: "Color Invert (100%)",
    group: "ood",
    kind: "filter",
    params: Object.freeze({ invert: 100 }),
  }),
  Object.freeze({
    id: "sensor-noise",
    label: "Sensor Grain Noise",
    group: "noise",
    kind: "noise",
    params: Object.freeze({ noiseAmp: 64 }),
  }),
  Object.freeze({
    id: "low-light",
    label: "Low-Light (38%)",
    group: "corruption",
    kind: "filter",
    params: Object.freeze({ brightness: 38, contrast: 90 }),
  }),
  Object.freeze({
    id: "rot-90",
    label: "Rotation 90°",
    group: "orientation",
    kind: "rotate",
    params: Object.freeze({ rotateDeg: 90 }),
  }),
  Object.freeze({
    id: "ood-checker",
    label: "Synthetic OOD Checker",
    group: "ood",
    kind: "synthetic-ood",
    params: Object.freeze({ pattern: "checker-noise" }),
  }),
]);

export function buildPerturbationFilter(params = {}) {
  const parts = [];
  if (params.brightness != null && Number(params.brightness) !== 100) {
    parts.push(`brightness(${clamp(params.brightness, 20, 240)}%)`);
  }
  if (params.contrast != null && Number(params.contrast) !== 100) {
    parts.push(`contrast(${clamp(params.contrast, 20, 260)}%)`);
  }
  if (params.blur != null && Number(params.blur) > 0) {
    parts.push(`blur(${clamp(params.blur, 0, 12)}px)`);
  }
  if (params.invert != null && Number(params.invert) > 0) {
    parts.push(`invert(${clamp(params.invert, 0, 100)}%)`);
  }
  if (params.grayscale != null && Number(params.grayscale) > 0) {
    parts.push(`grayscale(${clamp(params.grayscale, 0, 100)}%)`);
  }
  return parts.length ? parts.join(" ") : "none";
}

export function describePerturbation(spec) {
  if (!spec || spec.kind === "clean") return "none (224×224)";
  const p = spec.params || {};
  if (spec.kind === "occlude") return "center mask 112×112 (25% area)";
  if (spec.kind === "noise") return `deterministic ±${p.noiseAmp || 64} RGB grain`;
  if (spec.kind === "synthetic-ood") return "procedural 16px checker + RGB noise (OOD)";
  if (spec.kind === "rotate") return `rotate(${p.rotateDeg}°)`;
  if (spec.kind === "crop") return `center-crop(${Math.round((p.cropPct || 0.6) * 100)}%)`;
  if (spec.kind === "mirror") return "scaleX(-1) horizontal flip";
  if (spec.kind === "shift") return `translate(+${p.dx}px, +${p.dy}px)`;
  return buildPerturbationFilter(p);
}

export function evaluatePerturbation(baselineAnalysis, perturbedAnalysis, spec) {
  const baseTop1 = baselineAnalysis?.top1 || { label: "", score: 0 };
  const pertTop1 = perturbedAnalysis?.top1 || { label: "", score: 0 };
  const targetScoreInPerturbed = findLabelScore(perturbedAnalysis?.all || [], baseTop1.label);
  const probShift = targetScoreInPerturbed - baseTop1.score;
  const retentionPct = baseTop1.score > 0 ? (targetScoreInPerturbed / baseTop1.score) * 100 : 0;
  const rankFlipped = Boolean(baseTop1.label && pertTop1.label) &&
    baseTop1.label.toLowerCase() !== pertTop1.label.toLowerCase();
  const baseEntropy = Number(baselineAnalysis?.entropyBits) || 0;
  const pertEntropy = Number(perturbedAnalysis?.entropyBits) || 0;

  return {
    id: spec.id,
    label: spec.label,
    group: spec.group,
    kind: spec.kind,
    transform: describePerturbation(spec),
    top1Label: pertTop1.label,
    top1Score: pertTop1.score,
    baselineLabel: baseTop1.label,
    baselineScore: baseTop1.score,
    targetScoreInPerturbed,
    probShift,
    retentionPct,
    labelMatch: !rankFlipped,
    rankFlipped,
    entropyBits: pertEntropy,
    entropyDelta: pertEntropy - baseEntropy,
  };
}

export function summarizeStressSuite(rows = []) {
  const nonBase = rows.filter((r) => r.kind !== "clean");
  const meanRetentionPct = nonBase.length
    ? nonBase.reduce((s, r) => s + (Number(r.retentionPct) || 0), 0) / nonBase.length
    : null;
  const meanAbsShift = nonBase.length
    ? nonBase.reduce((s, r) => s + Math.abs(Number(r.probShift) || 0), 0) / nonBase.length
    : null;
  const maxEntropyBits = rows.length
    ? rows.reduce((m, r) => Math.max(m, Number(r.entropyBits) || 0), 0)
    : null;
  const flipCount = nonBase.filter((r) => r.rankFlipped).length;
  const worst = nonBase.length
    ? [...nonBase].sort((a, b) => a.retentionPct - b.retentionPct)[0]
    : null;

  return {
    count: rows.length,
    nonBaseCount: nonBase.length,
    meanRetentionPct,
    meanAbsShift,
    maxEntropyBits,
    flipCount,
    worstRow: worst,
  };
}

/** Audit top-5 ImageNet synset ambiguity: margin, mass, runner-up ratios, and sibling overlap. */
export function analyzeSynsetAmbiguity(analysis) {
  if (!analysis?.valid || !analysis.top?.length) return null;
  const top5 = analysis.top.slice(0, 5);
  const top1 = top5[0];
  const top2 = top5[1] || null;
  const top1Tokens = new Set(
    top1.label.toLowerCase().split(/[\s,/-]+/).filter((w) => w.length >= 3),
  );

  const competitors = top5.slice(1).map((item, idx) => {
    const tokens = item.label.toLowerCase().split(/[\s,/-]+/).filter((w) => w.length >= 3);
    const shared = tokens.filter((t) => top1Tokens.has(t));
    const ratio = top1.score > 0 ? item.score / top1.score : 0;
    return {
      rank: idx + 2,
      label: item.label,
      score: item.score,
      ratioToTop1: ratio,
      gapFromTop1: Math.max(0, top1.score - item.score),
      sharedTerms: [...new Set(shared)],
      relation: shared.length > 0 ? "Semantic sibling synset" : "Distinct competing synset",
    };
  });

  const siblingCount = competitors.filter((c) => c.sharedTerms.length > 0).length;
  const margin = analysis.margin;
  const status = margin >= 0.35
    ? "Decisive synset separation"
    : margin >= 0.12
    ? "Moderate sibling competition"
    : "High ImageNet synset ambiguity";

  return {
    top1Label: top1.label,
    top1Score: top1.score,
    top2Label: top2?.label || "",
    top2Score: top2?.score || 0,
    margin,
    top5Mass: analysis.top5Mass ?? top5.reduce((s, x) => s + x.score, 0),
    entropyBits: analysis.entropyBits,
    siblingCount,
    status,
    competitors,
  };
}

/**
 * Compare Stage 1 (Swin-Tiny 28.3M) vs Stage 2 (Swin-Base 88M) on an identical frame or crop:
 * agreement, Top-1 confidence delta, margin delta, Shannon entropy delta, top-K L1 drift, latency ratio.
 */
export function compareSwinModels(tinyRun, baseRun) {
  const tA = tinyRun?.analysis;
  const bA = baseRun?.analysis;
  if (!tA?.valid || !bA?.valid || !tA.top1 || !bA.top1) return null;

  const tinyTop1 = tA.top1;
  const baseTop1 = bA.top1;
  const top1Agree = tinyTop1.label.toLowerCase() === baseTop1.label.toLowerCase();
  const baseScoreForTinyTop1 = findLabelScore(bA.all, tinyTop1.label);
  const tinyScoreForBaseTop1 = findLabelScore(tA.all, baseTop1.label);

  const unionLabels = new Set([
    ...tA.top.map((x) => x.label.toLowerCase()),
    ...bA.top.map((x) => x.label.toLowerCase()),
  ]);
  let topKL1Drift = 0;
  for (const lbl of unionLabels) {
    topKL1Drift += Math.abs(findLabelScore(tA.all, lbl) - findLabelScore(bA.all, lbl));
  }

  const tinyMs = Number(tinyRun.ms) || 0;
  const baseMs = Number(baseRun.ms) || 0;
  const latencyRatio = tinyMs > 0 && baseMs > 0 ? baseMs / tinyMs : null;

  return {
    top1Agree,
    tinyTop1Label: tinyTop1.label,
    tinyTop1Score: tinyTop1.score,
    baseTop1Label: baseTop1.label,
    baseTop1Score: baseTop1.score,
    baseScoreForTinyTop1,
    tinyScoreForBaseTop1,
    confidenceDelta: baseTop1.score - tinyTop1.score,
    marginDelta: bA.margin - tA.margin,
    entropyDelta: bA.entropyBits - tA.entropyBits,
    topKL1Drift,
    tinyMs,
    baseMs,
    latencyRatio,
  };
}

/** RFC 4180 CSV cell escaping with OWASP spreadsheet formula-injection neutralization. */
export function escapeCsvCell(value) {
  let s = String(value ?? "");
  if (/^[ \t\r\n]*[=+\-@\t\r]/.test(s)) {
    s = `'${s}`;
  }
  if (/[",\r\n]/.test(s)) {
    return `"${s.replace(/"/g, '""')}"`;
  }
  return s;
}

/** Format rows into RFC 4180 CSV, always emitting the explicit header row even on 0 rows. */
export function formatExportCsv(rows = [], columns = []) {
  const cols = Array.isArray(columns) ? columns : [];
  const header = cols.map(escapeCsvCell).join(",");
  const lines = [header];
  for (const row of Array.isArray(rows) ? rows : []) {
    lines.push(cols.map((c) => escapeCsvCell(row?.[c] ?? "")).join(","));
  }
  return lines.join("\r\n") + "\r\n";
}

export function formatExportJson(payload) {
  return JSON.stringify(
    {
      schema: "webai.swin-base.v1",
      exportedAt: new Date().toISOString(),
      upstreamModel: UPSTREAM_MODEL,
      onnxRepo: ONNX_REPO,
      license: LICENSE_NAME,
      ...payload,
    },
    null,
    2,
  );
}
