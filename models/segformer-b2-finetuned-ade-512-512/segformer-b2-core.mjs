// Pure, browser-free helpers + grounded metadata for nvidia/segformer-b2-finetuned-ade-512-512
// (/models/segformer-b2-finetuned-ade-512-512/). Zero DOM / Worker / Web API dependencies so every
// label lookup, class filter, super-category rollup, histogram, resolution/threshold ablation,
// batch inventory, robustness probe IoU/retention metric, B2-vs-B0 pixel IoU + tiny-object diff,
// and OWASP-safe CSV/JSON/Markdown exporter is unit-tested under `node --test`.

export const SLUG = "segformer-b2-finetuned-ade-512-512";
export const UPSTREAM_MODEL = "nvidia/segformer-b2-finetuned-ade-512-512";
export const ONNX_REPO = "Xenova/segformer-b2-finetuned-ade-512-512";
export const ONNX_FILE = "onnx/model_quantized.onnx";
export const TASK = "image-segmentation";
export const ARCHITECTURE = "SegformerForSemanticSegmentation";
export const MODEL_TYPE = "segformer";
export const LICENSE = "other";
export const LICENSE_NOTE = "NVIDIA Source Code License (research / non-commercial)";
export const DEVICE = "wasm";
export const DTYPE = "q8";
export const SIZE_BYTES = 28_939_869;
export const SIZE_MB = 28.94;
export const FP16_BYTES = 55_721_117;
export const FP16_MB = 55.72;
export const FP32_BYTES = 110_445_327;
export const FP32_MB = 110.45;
export const INPUT_SIZE = 512;
export const NUM_CLASSES = 150;
export const DEFAULT_MAX_EDGE = 768;
export const DEFAULT_OPACITY = 0.6;
export const DEFAULT_MIN_COVERAGE_PCT = 0;
export const TINY_CLASS_THRESHOLD_PCT = 2.0;

export const MIT_B2_DEPTHS = Object.freeze([3, 4, 6, 3]);
export const MIT_B2_HIDDEN_SIZES = Object.freeze([64, 128, 320, 512]);
export const MIT_B2_DECODER_DIM = 768;
export const MIT_B0_DEPTHS = Object.freeze([2, 2, 2, 2]);
export const MIT_B0_HIDDEN_SIZES = Object.freeze([32, 64, 160, 256]);
export const MIT_B0_DECODER_DIM = 256;

// Stage 2 sibling for multi-model/ comparison: ../segformer-semantic/worker.js (SegFormer-B0 ADE20K).
export const STAGE2_SLUG = "segformer-semantic";
export const STAGE2_UPSTREAM = "nvidia/segformer-b0-finetuned-ade-512-512";
export const STAGE2_REPO = "Xenova/segformer-b0-finetuned-ade-512-512";
export const STAGE2_TASK = "image-segmentation";
export const STAGE2_DTYPE = "q8";
export const STAGE2_BYTES = 4_418_863;
export const STAGE2_SIZE_MB = 4.42;
export const STAGE2_FP32_MB = 15.34;
export const COMBINED_SIZE_MB = 33.36;

/** Grounded 4-stage hierarchical Mix Transformer (MiT) specs from config.json (B2 vs B0). */
export const HIERARCHICAL_STAGES = Object.freeze([
  {
    stage: "Stage 1",
    stride: 4,
    featureMap512: "128 × 128",
    patchSize: 7,
    srRatio: 8,
    heads: 1,
    b2Depth: 3,
    b2Dim: 64,
    b0Depth: 2,
    b0Dim: 32,
  },
  {
    stage: "Stage 2",
    stride: 8,
    featureMap512: "64 × 64",
    patchSize: 3,
    srRatio: 4,
    heads: 2,
    b2Depth: 4,
    b2Dim: 128,
    b0Depth: 2,
    b0Dim: 64,
  },
  {
    stage: "Stage 3",
    stride: 16,
    featureMap512: "32 × 32",
    patchSize: 3,
    srRatio: 2,
    heads: 5,
    b2Depth: 6,
    b2Dim: 320,
    b0Depth: 2,
    b0Dim: 160,
  },
  {
    stage: "Stage 4",
    stride: 32,
    featureMap512: "16 × 16",
    patchSize: 3,
    srRatio: 1,
    heads: 8,
    b2Depth: 3,
    b2Dim: 512,
    b0Depth: 2,
    b0Dim: 256,
  },
]);

/** Grounded ADE20K val benchmarks from Xie et al. (SegFormer, NeurIPS 2021, arXiv:2105.15203). */
export const PAPER_BENCHMARKS = Object.freeze([
  {
    id: "b0",
    label: "SegFormer-B0 (Stage 2 sibling)",
    paramsM: 3.8,
    encoderParamsM: 3.4,
    decoderParamsM: 0.4,
    gflops: 8.4,
    mIoUSS: 37.4,
    mIoUMS: 38.0,
    q8MB: 4.42,
  },
  {
    id: "b2",
    label: "SegFormer-B2 (this model)",
    paramsM: 27.5,
    encoderParamsM: 24.2,
    decoderParamsM: 3.3,
    gflops: 62.4,
    mIoUSS: 46.5,
    mIoUMS: 47.5,
    q8MB: 28.94,
  },
]);

/**
 * Exact 150 ADE20K labels shipped in Xenova/segformer-b2-finetuned-ade-512-512/config.json.
 * Note: entry 7 in config.json is "bed " with a trailing space; kept raw here and trimmed via
 * normalizeLabel() for matching and display.
 */
export const RAW_ADE20K_ID2LABEL = Object.freeze([
  "wall",
  "building",
  "sky",
  "floor",
  "tree",
  "ceiling",
  "road",
  "bed ",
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

export function normalizeLabel(label) {
  return String(label ?? "").trim();
}

export const ADE20K_LABELS = Object.freeze(RAW_ADE20K_ID2LABEL.map((l) => normalizeLabel(l)));

const LABEL_TO_ID = new Map(ADE20K_LABELS.map((label, idx) => [label.toLowerCase(), idx]));

export function ade20kIdForLabel(label) {
  const idx = LABEL_TO_ID.get(normalizeLabel(label).toLowerCase());
  return idx === undefined ? -1 : idx;
}

export const ADE20K_CATEGORIES = Object.freeze({
  architecture: new Set([
    "wall",
    "building",
    "floor",
    "ceiling",
    "windowpane",
    "door",
    "house",
    "fence",
    "railing",
    "column",
    "skyscraper",
    "grandstand",
    "stairs",
    "screen door",
    "stairway",
    "bridge",
    "hovel",
    "tower",
    "awning",
    "booth",
    "bannister",
    "escalator",
    "stage",
    "canopy",
    "step",
    "pier",
    "shower",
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
    "path",
    "river",
    "flower",
    "hill",
    "palm",
    "dirt track",
    "land",
    "waterfall",
    "lake",
  ]),
  furniture: new Set([
    "bed",
    "cabinet",
    "table",
    "curtain",
    "chair",
    "painting",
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
    "sink",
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
    "microwave",
    "dishwasher",
    "blanket",
    "hood",
    "sconce",
    "radiator",
  ]),
  mobility: new Set([
    "road",
    "sidewalk",
    "car",
    "runway",
    "boat",
    "bus",
    "truck",
    "streetlight",
    "airplane",
    "van",
    "ship",
    "minibike",
    "bicycle",
    "traffic light",
  ]),
  living: new Set(["person", "animal"]),
});

export function categoryForLabel(label) {
  const norm = normalizeLabel(label).toLowerCase();
  for (const [cat, set] of Object.entries(ADE20K_CATEGORIES)) {
    if (set.has(norm)) return cat;
  }
  return "objects";
}

function hslToRgb(h, s, l) {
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

/**
 * Deterministic, high-separation RGB color keyed by canonical ADE20K class index (0..149) so the
 * same semantic label keeps the exact same swatch across scenes, probes, and routes.
 */
export function colorForAdeClass(classIdOrLabel) {
  const idx = typeof classIdOrLabel === "number" && Number.isFinite(classIdOrLabel)
    ? Math.max(0, Math.round(classIdOrLabel))
    : Math.max(0, ade20kIdForLabel(classIdOrLabel));
  const h = (idx * 137.508) % 360;
  const s = idx % 2 === 0 ? 0.68 : 0.54;
  const l = idx % 3 === 0 ? 0.52 : idx % 3 === 1 ? 0.44 : 0.6;
  return hslToRgb(h / 360, s, l);
}

/** Curated zero-person (depictsPeople=false, rightsCleared=true) scenes from image-provenance/ledger.json. */
export const SAMPLE_PHOTOS = Object.freeze([
  {
    id: "obj-room",
    label: "Bedroom interior",
    path: "media/assets/obj-room.jpg",
    alt:
      "Historic bedroom interior with carved wooden headboard, armchair, carpet, and framed wall paintings",
    creator: "Sgerbic",
    license: "CC-BY-SA-4.0",
  },
  {
    id: "obj-river",
    label: "Yosemite valley river",
    path: "media/assets/obj-river.jpg",
    alt: "Yosemite valley river reflecting granite cliffs, pine forest, and blue sky",
    creator: "King of Hearts",
    license: "CC-BY-SA-3.0",
  },
  {
    id: "night-city",
    label: "Night city waterfront",
    path: "media/assets/night-city.jpg",
    alt: "Long Island City illuminated skyline reflecting across the East River at night",
    creator: "King of Hearts",
    license: "CC-BY-SA-3.0",
  },
  {
    id: "mountain-landscape",
    label: "Pahalgam mountain valley",
    path: "media/assets/mountain-landscape.jpg",
    alt: "Wide mountain valley with distant peaks, evergreens, houses, and open sky",
    creator: "KennyOMG",
    license: "CC-BY-SA-3.0",
  },
  {
    id: "bicycle-object",
    label: "Mountain bike in snow",
    path: "media/assets/bicycle-object.jpg",
    alt: "Mountain bike standing on a snowy forest trail",
    creator: "Ingolfson",
    license: "Public-Domain",
  },
  {
    id: "obj-cat",
    label: "Cat on sofa",
    path: "media/assets/obj-cat.jpg",
    alt: "Tabby cat sitting upright on a cushioned sofa beside a wall",
    creator: "Smirkybec",
    license: "CC-BY-SA-4.0",
  },
  {
    id: "dog-outdoor",
    label: "Dog on grass",
    path: "media/assets/dog-outdoor.jpg",
    alt: "Dog standing on a grassy lawn with a wire fence and trees behind",
    creator: "Collins, Tudor Washington, 1898-1970, photographer",
    license: "CC-BY-4.0",
  },
  {
    id: "food-pizza",
    label: "Pizza on plate",
    path: "media/assets/food-pizza.jpg",
    alt: "Sliced pizza served on a white plate on a dining table",
    creator: "JIP",
    license: "CC-BY-SA-4.0",
  },
  {
    id: "fruit-still-life",
    label: "Citrus still life",
    path: "media/assets/fruit-still-life.jpg",
    alt: "Assorted oranges, grapefruits, and limes arranged on a surface",
    creator: "Scott Bauer, USDA",
    license: "Public-Domain",
  },
]);

export const WILD_DEGRADATION_PROBES = Object.freeze([
  {
    id: "baseline",
    label: "Clean baseline",
    kind: "Reference",
    scale: 1,
    blurPx: 0,
    brightnessPct: 100,
    contrastPct: 100,
    occFraction: 0,
    borderCropFrac: 0,
    jpegDownscale: 1,
  },
  {
    id: "scale-35",
    label: "Downscale 0.35×",
    kind: "Resolution",
    scale: 0.35,
    blurPx: 0,
    brightnessPct: 100,
    contrastPct: 100,
    occFraction: 0,
    borderCropFrac: 0,
    jpegDownscale: 1,
  },
  {
    id: "blur-35",
    label: "Motion blur 3.5px",
    kind: "Defocus",
    scale: 1,
    blurPx: 3.5,
    brightnessPct: 100,
    contrastPct: 100,
    occFraction: 0,
    borderCropFrac: 0,
    jpegDownscale: 1,
  },
  {
    id: "low-light",
    label: "Low light 42%",
    kind: "Illumination",
    scale: 1,
    blurPx: 0,
    brightnessPct: 42,
    contrastPct: 92,
    occFraction: 0,
    borderCropFrac: 0,
    jpegDownscale: 1,
  },
  {
    id: "low-contrast",
    label: "Hazy contrast 55%",
    kind: "Contrast",
    scale: 1,
    blurPx: 0.5,
    brightnessPct: 108,
    contrastPct: 55,
    occFraction: 0,
    borderCropFrac: 0,
    jpegDownscale: 1,
  },
  {
    id: "border-crop",
    label: "Border frame 24%",
    kind: "Framing",
    scale: 1,
    blurPx: 0,
    brightnessPct: 100,
    contrastPct: 100,
    occFraction: 0,
    borderCropFrac: 0.24,
    jpegDownscale: 1,
  },
  {
    id: "jpeg-blocky",
    label: "JPEG blockiness 0.28×",
    kind: "Compression",
    scale: 1,
    blurPx: 0,
    brightnessPct: 100,
    contrastPct: 100,
    occFraction: 0,
    borderCropFrac: 0,
    jpegDownscale: 0.28,
  },
]);

export function validateImageDimensions(width, height) {
  const w = Number(width);
  const h = Number(height);
  if (!Number.isFinite(w) || !Number.isFinite(h) || w <= 0 || h <= 0) {
    return { ok: false, width: 0, height: 0, error: "Image dimensions must be positive numbers." };
  }
  if (w > 16384 || h > 16384) {
    return { ok: false, width: 0, height: 0, error: "Image dimensions exceed 16,384px limit." };
  }
  return { ok: true, width: Math.round(w), height: Math.round(h), error: "" };
}

export function computeBoundedDimensions(width, height, maxEdge = DEFAULT_MAX_EDGE) {
  const check = validateImageDimensions(width, height);
  if (!check.ok) throw new Error(check.error);
  const cap = Math.max(64, Math.round(Number(maxEdge) || DEFAULT_MAX_EDGE));
  const longest = Math.max(check.width, check.height);
  if (longest <= cap) return { width: check.width, height: check.height, scale: 1 };
  const scale = cap / longest;
  return {
    width: Math.max(1, Math.round(check.width * scale)),
    height: Math.max(1, Math.round(check.height * scale)),
    scale,
  };
}

export function flattenRgbaToWhiteRgb(rgba, width, height) {
  const check = validateImageDimensions(width, height);
  if (!check.ok) throw new Error(check.error);
  const n = check.width * check.height;
  if (!rgba || rgba.length < n * 4) {
    throw new Error(`RGBA buffer too short (${rgba?.length ?? 0} < ${n * 4}).`);
  }
  const rgb = new Uint8ClampedArray(n * 3);
  for (let i = 0; i < n; i++) {
    const s = i * 4;
    const d = i * 3;
    const a = rgba[s + 3] / 255;
    if (a >= 0.999) {
      rgb[d] = rgba[s];
      rgb[d + 1] = rgba[s + 1];
      rgb[d + 2] = rgba[s + 2];
    } else {
      const bg = 255 * (1 - a);
      rgb[d] = Math.round(rgba[s] * a + bg);
      rgb[d + 1] = Math.round(rgba[s + 1] * a + bg);
      rgb[d + 2] = Math.round(rgba[s + 2] * a + bg);
    }
  }
  return rgb;
}

export function buildProbeFilter(probe = {}) {
  const bright = Math.max(10, Math.min(250, Number(probe.brightnessPct ?? 100)));
  const contrast = Math.max(10, Math.min(250, Number(probe.contrastPct ?? 100)));
  const blur = Math.max(0, Math.min(20, Number(probe.blurPx ?? 0)));
  return `brightness(${Math.round(bright)}%) contrast(${Math.round(contrast)}%) blur(${
    blur.toFixed(1)
  }px)`;
}

export function scaleTierForCoverage(coverage) {
  const pct = Number(coverage || 0) * 100;
  if (pct < 1) return "tiny";
  if (pct < 5) return "small";
  if (pct < 20) return "medium";
  return "dominant";
}

export function normalizeClasses(rawClasses = [], totalPixels = 1) {
  const denom = Math.max(1, Number(totalPixels) || 1);
  return (Array.isArray(rawClasses) ? rawClasses : [])
    .filter((c) => c && normalizeLabel(c.label) !== "")
    .map((c) => {
      const label = normalizeLabel(c.label);
      const id = Number.isFinite(Number(c.id)) && Number(c.id) >= 0
        ? Number(c.id)
        : ade20kIdForLabel(label);
      const pixels = Math.max(0, Math.round(Number(c.pixels) || 0));
      const coverage = Number.isFinite(Number(c.coverage)) ? Number(c.coverage) : pixels / denom;
      const [r, g, b] = Number.isFinite(Number(c.r))
        ? [Number(c.r), Number(c.g), Number(c.b)]
        : colorForAdeClass(id >= 0 ? id : label);
      return {
        id,
        label,
        category: c.category || categoryForLabel(label),
        r,
        g,
        b,
        pixels,
        coverage,
        coveragePct: coverage * 100,
        tier: scaleTierForCoverage(coverage),
      };
    })
    .sort((a, b) => b.pixels - a.pixels || a.label.localeCompare(b.label));
}

export function filterClasses(classes = [], { minCoveragePct = 0, categories = null } = {}) {
  const minFrac = Math.max(0, Number(minCoveragePct) || 0) / 100;
  const catSet = categories && categories.size ? categories : null;
  return (Array.isArray(classes) ? classes : []).filter((c) => {
    if ((Number(c.coverage) || 0) < minFrac) return false;
    if (catSet && !catSet.has(c.category || categoryForLabel(c.label))) return false;
    return true;
  });
}

export function summarizeCategoryBreakdown(classes = []) {
  const order = ["architecture", "nature", "furniture", "mobility", "objects", "living"];
  const map = new Map(
    order.map((k) => [k, { category: k, classCount: 0, pixels: 0, coverage: 0, topLabels: [] }]),
  );
  for (const c of Array.isArray(classes) ? classes : []) {
    const cat = c.category || categoryForLabel(c.label);
    const entry = map.get(cat) ||
      { category: cat, classCount: 0, pixels: 0, coverage: 0, topLabels: [] };
    entry.classCount += 1;
    entry.pixels += Math.max(0, Number(c.pixels) || 0);
    entry.coverage += Math.max(0, Number(c.coverage) || 0);
    if (entry.topLabels.length < 4) entry.topLabels.push(c.label);
    map.set(cat, entry);
  }
  return [...map.values()].sort((a, b) => b.coverage - a.coverage);
}

export function summarizePixelHistogram(classes = []) {
  const bins = [
    { id: "tiny", label: "< 0.5% (tiny)", min: 0, max: 0.005, count: 0, coverage: 0 },
    { id: "small", label: "0.5% – 2%", min: 0.005, max: 0.02, count: 0, coverage: 0 },
    { id: "medium", label: "2% – 10%", min: 0.02, max: 0.1, count: 0, coverage: 0 },
    { id: "large", label: "10% – 30%", min: 0.1, max: 0.3, count: 0, coverage: 0 },
    { id: "dominant", label: "> 30% (dominant)", min: 0.3, max: 1.01, count: 0, coverage: 0 },
  ];
  for (const c of Array.isArray(classes) ? classes : []) {
    const cov = Math.max(0, Number(c.coverage) || 0);
    const bin = bins.find((b) => cov >= b.min && cov < b.max) || bins[bins.length - 1];
    bin.count += 1;
    bin.coverage += cov;
  }
  return { bins, total: Array.isArray(classes) ? classes.length : 0 };
}

export function thresholdCoverageSweep(classes = [], thresholdsPct = [0, 0.25, 0.5, 1, 2, 5, 10]) {
  const list = Array.isArray(classes) ? classes : [];
  return thresholdsPct.map((pct) => {
    const kept = filterClasses(list, { minCoveragePct: pct });
    const retainedCoverage = kept.reduce((s, c) => s + (Number(c.coverage) || 0), 0);
    return {
      minCoveragePct: pct,
      classCount: kept.length,
      retainedCoveragePct: retainedCoverage * 100,
      tinyCount: kept.filter((c) =>
        (Number(c.coverage) || 0) * 100 < TINY_CLASS_THRESHOLD_PCT
      ).length,
    };
  });
}

/**
 * Decode a worker RGBA overlay + class palette (e.g. from ../segformer-semantic/worker.js) into
 * an Int16Array(width * height) of canonical ADE20K class IDs (-1 for unclaimed pixels).
 */
export function decodeWorkerOverlayToAdeMap(
  overlayRgba,
  classes,
  srcWidth,
  srcHeight,
  targetWidth = srcWidth,
  targetHeight = srcHeight,
) {
  const sw = Math.max(1, Math.round(Number(srcWidth) || 1));
  const sh = Math.max(1, Math.round(Number(srcHeight) || 1));
  const tw = Math.max(1, Math.round(Number(targetWidth) || sw));
  const th = Math.max(1, Math.round(Number(targetHeight) || sh));
  const out = new Int16Array(tw * th);
  out.fill(-1);
  if (!overlayRgba || !Array.isArray(classes) || !classes.length) return out;

  const rgbToId = new Map();
  for (const c of classes) {
    const key = ((c.r & 255) << 16) | ((c.g & 255) << 8) | (c.b & 255);
    const id = Number.isFinite(Number(c.id)) && Number(c.id) >= 0
      ? Number(c.id)
      : ade20kIdForLabel(c.label);
    if (id >= 0) rgbToId.set(key, id);
  }

  for (let y = 0; y < th; y++) {
    const sy = tw === sw && th === sh ? y : Math.min(sh - 1, Math.floor((y * sh) / th));
    for (let x = 0; x < tw; x++) {
      const sx = tw === sw && th === sh ? x : Math.min(sw - 1, Math.floor((x * sw) / tw));
      const o = (sy * sw + sx) * 4;
      if (overlayRgba[o + 3] < 128) continue;
      const key = (overlayRgba[o] << 16) | (overlayRgba[o + 1] << 8) | overlayRgba[o + 2];
      const id = rgbToId.get(key);
      if (id !== undefined) out[y * tw + x] = id;
    }
  }
  return out;
}

/** Convert Uint8Array(0..149, 255=unclaimed) labelIds into Int16Array(-1=unclaimed) at target W×H. */
export function normalizeAdeLabelMap(
  labelIds,
  srcWidth,
  srcHeight,
  targetWidth = srcWidth,
  targetHeight = srcHeight,
) {
  const sw = Math.max(1, Math.round(Number(srcWidth) || 1));
  const sh = Math.max(1, Math.round(Number(srcHeight) || 1));
  const tw = Math.max(1, Math.round(Number(targetWidth) || sw));
  const th = Math.max(1, Math.round(Number(targetHeight) || sh));
  const out = new Int16Array(tw * th);
  out.fill(-1);
  if (!labelIds || labelIds.length < sw * sh) return out;
  for (let y = 0; y < th; y++) {
    const sy = tw === sw && th === sh ? y : Math.min(sh - 1, Math.floor((y * sh) / th));
    for (let x = 0; x < tw; x++) {
      const sx = tw === sw && th === sh ? x : Math.min(sw - 1, Math.floor((x * sw) / tw));
      const v = labelIds[sy * sw + sx];
      out[y * tw + x] = v >= 0 && v < NUM_CLASSES ? v : -1;
    }
  }
  return out;
}

/**
 * Compute per-pixel agreement, mean IoU (mIoU), per-class pixel IoU, and tiny-object (<2% area)
 * class gains between two ADE20K label maps (A = SegFormer-B2 or baseline, B = SegFormer-B0 or probe).
 */
export function compareAdeLabelMaps(
  mapA,
  mapB,
  width,
  height,
  { tinyThresholdPct = TINY_CLASS_THRESHOLD_PCT } = {},
) {
  const W = Math.max(1, Math.round(Number(width) || 1));
  const H = Math.max(1, Math.round(Number(height) || 1));
  const n = W * H;
  const countsA = new Int32Array(NUM_CLASSES);
  const countsB = new Int32Array(NUM_CLASSES);
  const inter = new Int32Array(NUM_CLASSES);
  const diffMask = new Uint8Array(n); // 0 = agree, 1 = disagree, 2 = unclaimed in both
  let agreedPixels = 0;
  let validPixels = 0;

  for (let i = 0; i < n; i++) {
    const a = mapA?.[i] ?? -1;
    const b = mapB?.[i] ?? -1;
    if (a >= 0 && a < NUM_CLASSES) countsA[a] += 1;
    if (b >= 0 && b < NUM_CLASSES) countsB[b] += 1;
    if (a < 0 && b < 0) {
      diffMask[i] = 2;
      continue;
    }
    validPixels += 1;
    if (a === b) {
      agreedPixels += 1;
      inter[a] += 1;
      diffMask[i] = 0;
    } else {
      diffMask[i] = 1;
    }
  }

  const perClass = [];
  for (let id = 0; id < NUM_CLASSES; id++) {
    const pxA = countsA[id];
    const pxB = countsB[id];
    if (pxA === 0 && pxB === 0) continue;
    const isect = inter[id];
    const union = pxA + pxB - isect;
    const iou = union > 0 ? isect / union : 0;
    const covA = (pxA / n) * 100;
    const covB = (pxB / n) * 100;
    const isTiny = Math.max(covA, covB) < tinyThresholdPct;
    const status = pxA > 0 && pxB > 0 ? "shared" : pxA > 0 ? "a-only" : "b-only";
    perClass.push({
      id,
      label: ADE20K_LABELS[id],
      category: categoryForLabel(ADE20K_LABELS[id]),
      pixelsA: pxA,
      pixelsB: pxB,
      intersection: isect,
      union,
      iou,
      coveragePctA: covA,
      coveragePctB: covB,
      deltaPct: covA - covB,
      isTiny,
      status,
    });
  }
  perClass.sort((x, y) => y.union - x.union || x.label.localeCompare(y.label));

  const shared = perClass.filter((c) => c.status === "shared");
  const aOnly = perClass.filter((c) => c.status === "a-only");
  const bOnly = perClass.filter((c) => c.status === "b-only");
  const mIoU = perClass.length ? perClass.reduce((s, c) => s + c.iou, 0) / perClass.length : 0;
  const sharedMIoU = shared.length ? shared.reduce((s, c) => s + c.iou, 0) / shared.length : 0;
  const tinyA = perClass.filter((c) => c.pixelsA > 0 && c.coveragePctA < tinyThresholdPct).length;
  const tinyB = perClass.filter((c) => c.pixelsB > 0 && c.coveragePctB < tinyThresholdPct).length;

  return {
    width: W,
    height: H,
    totalPixels: n,
    validPixels,
    agreedPixels,
    pixelAccuracy: validPixels > 0 ? agreedPixels / validPixels : 0,
    mIoU,
    sharedMIoU,
    unionClassCount: perClass.length,
    sharedCount: shared.length,
    aOnlyCount: aOnly.length,
    bOnlyCount: bOnly.length,
    tinyCountA: tinyA,
    tinyCountB: tinyB,
    tinyGain: tinyA - tinyB,
    perClass,
    aOnly,
    bOnly,
    diffMask,
  };
}

export function summarizeBatchQueue(items = []) {
  let queued = 0;
  let running = 0;
  let done = 0;
  let error = 0;
  let cancelled = 0;
  let msSum = 0;
  for (const it of items) {
    if (it.status === "queued") queued += 1;
    else if (it.status === "running") running += 1;
    else if (it.status === "done") {
      done += 1;
      msSum += Number(it.ms) || 0;
    } else if (it.status === "error") error += 1;
    else if (it.status === "cancelled") cancelled += 1;
  }
  return {
    total: items.length,
    queued,
    running,
    done,
    error,
    cancelled,
    meanMs: done ? Math.round(msSum / done) : 0,
  };
}

export function aggregateBatchInventory(
  items = [],
  { minCoveragePct = 0, targets = [] } = {},
) {
  const doneItems = items.filter((it) => it.status === "done");
  const targetSet = new Set(Array.from(targets || [], (t) => normalizeLabel(t).toLowerCase()));
  const classAgg = new Map();
  const perImage = [];

  for (const it of doneItems) {
    const kept = filterClasses(it.classes || [], { minCoveragePct });
    perImage.push({
      id: it.id,
      name: it.name,
      width: it.width,
      height: it.height,
      ms: it.ms,
      classes: kept,
    });
    for (const c of kept) {
      const key = normalizeLabel(c.label);
      const cur = classAgg.get(key) || {
        id: c.id,
        label: key,
        category: c.category || categoryForLabel(key),
        r: c.r,
        g: c.g,
        b: c.b,
        images: 0,
        coverageSum: 0,
        maxCoveragePct: 0,
        pixelsTotal: 0,
      };
      cur.images += 1;
      cur.coverageSum += (Number(c.coverage) || 0) * 100;
      cur.maxCoveragePct = Math.max(cur.maxCoveragePct, (Number(c.coverage) || 0) * 100);
      cur.pixelsTotal += Number(c.pixels) || 0;
      classAgg.set(key, cur);
    }
  }

  const denom = Math.max(1, doneItems.length);
  const classes = [...classAgg.values()]
    .map((c) => ({
      ...c,
      meanCoveragePct: c.coverageSum / denom,
      presentCoveragePct: c.coverageSum / Math.max(1, c.images),
    }))
    .sort((a, b) => b.meanCoveragePct - a.meanCoveragePct || b.images - a.images);

  const checklist = [...targetSet].map((t) => {
    const hit = classes.find((c) => c.label.toLowerCase() === t);
    return {
      label: t,
      found: Boolean(hit),
      images: hit ? hit.images : 0,
      meanCoveragePct: hit ? hit.meanCoveragePct : 0,
    };
  });

  return {
    doneCount: doneItems.length,
    uniqueClasses: classes.length,
    classes,
    checklist,
    perImage,
  };
}

// ── OWASP-safe Exporters ─────────────────────────────────────────────────────────────────────

/** RFC 4180 CSV cell escaping + OWASP spreadsheet formula-injection neutralisation. */
export function escapeCsvCell(value) {
  let s = String(value ?? "");
  if (/^[\t\r\n ]*[=+\-@]|^[\t\r]/.test(s)) s = `'${s}`;
  if (/[",\r\n]/.test(s)) return `"${s.replace(/"/g, '""')}"`;
  return s;
}

export function formatClassesCsv(classesOrBatch, meta = {}) {
  const batch = Array.isArray(classesOrBatch) && classesOrBatch.length &&
      Array.isArray(classesOrBatch[0]?.classes)
    ? classesOrBatch
    : [{
      name: meta.name || "scene.jpg",
      width: meta.width || 0,
      height: meta.height || 0,
      classes: classesOrBatch || [],
    }];
  const rows = ["image,ade20k_id,label,category,pixels,coverage_pct,tier,width,height"];
  for (const item of batch) {
    for (const c of item.classes || []) {
      rows.push(
        [
          item.name,
          c.id ?? ade20kIdForLabel(c.label),
          c.label,
          c.category || categoryForLabel(c.label),
          c.pixels,
          ((Number(c.coverage) || 0) * 100).toFixed(3),
          c.tier || scaleTierForCoverage(c.coverage),
          item.width,
          item.height,
        ]
          .map(escapeCsvCell)
          .join(","),
      );
    }
  }
  return rows.join("\r\n");
}

export function formatInventoryCsv(inventory) {
  const rows = [
    "ade20k_id,label,category,images_present,mean_coverage_pct,max_coverage_pct,total_pixels",
  ];
  for (const c of inventory?.classes || []) {
    rows.push(
      [
        c.id ?? ade20kIdForLabel(c.label),
        c.label,
        c.category,
        c.images,
        (Number(c.meanCoveragePct) || 0).toFixed(3),
        (Number(c.maxCoveragePct) || 0).toFixed(3),
        c.pixelsTotal,
      ]
        .map(escapeCsvCell)
        .join(","),
    );
  }
  return rows.join("\r\n");
}

export function formatSegmentationJson(classesOrBatch, meta = {}) {
  const batch = Array.isArray(classesOrBatch) && classesOrBatch.length &&
      Array.isArray(classesOrBatch[0]?.classes)
    ? classesOrBatch
    : [{
      name: meta.name || "scene.jpg",
      width: meta.width || 0,
      height: meta.height || 0,
      ms: meta.ms || 0,
      classes: classesOrBatch || [],
    }];
  return JSON.stringify(
    {
      model: "Xenova/segformer-b2-finetuned-ade-512-512",
      upstreamModel: UPSTREAM_MODEL,
      architecture: ARCHITECTURE,
      task: TASK,
      dtype: DTYPE,
      device: DEVICE,
      license: LICENSE,
      minCoveragePct: meta.minCoveragePct ?? 0,
      generatedAt: meta.generatedAt || new Date().toISOString(),
      images: batch.map((it) => ({
        image: String(it.name || "scene.jpg"),
        width: Number(it.width) || 0,
        height: Number(it.height) || 0,
        ms: Number(it.ms) || 0,
        classes: (it.classes || []).map((c) => ({
          id: c.id ?? ade20kIdForLabel(c.label),
          label: normalizeLabel(c.label),
          category: c.category || categoryForLabel(c.label),
          pixels: Number(c.pixels) || 0,
          coveragePct: Number(((Number(c.coverage) || 0) * 100).toFixed(3)),
        })),
      })),
    },
    null,
    2,
  );
}

export function formatBatchMarkdown(inventory, summary = {}) {
  const lines = [
    `# SegFormer-B2 ADE20K Scene Inventory`,
    ``,
    `- Upstream checkpoint: \`${UPSTREAM_MODEL}\``,
    `- ONNX artifact: \`${ONNX_REPO}\` (${SIZE_MB} MB, ${DTYPE}, ${DEVICE})`,
    `- Scenes completed: ${inventory?.doneCount ?? 0} · Mean latency: ${
      summary?.meanMs ?? 0
    } ms · Unique ADE20K classes: ${inventory?.uniqueClasses ?? 0}`,
    ``,
    `| Class | Category | Images | Mean share | Max share |`,
    `| --- | --- | ---: | ---: | ---: |`,
  ];
  for (const c of (inventory?.classes || []).slice(0, 30)) {
    lines.push(
      `| ${c.label} | ${c.category} | ${c.images} | ${c.meanCoveragePct.toFixed(2)}% | ${
        c.maxCoveragePct.toFixed(2)
      }% |`,
    );
  }
  return lines.join("\n");
}

export function formatComparisonJson(payload = {}) {
  return JSON.stringify(
    {
      model: "Xenova/segformer-b2-finetuned-ade-512-512",
      upstreamModel: UPSTREAM_MODEL,
      stage2Model: STAGE2_REPO,
      stage2UpstreamModel: STAGE2_UPSTREAM,
      task: TASK,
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
