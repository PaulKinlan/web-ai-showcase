// SAM ViT-Base (facebook/sam-vit-base -> Xenova/sam-vit-base) — pure, DOM-free core utilities.
//
// Grounded directly in Hugging Face ?blobs=true and upstream config.json / preprocessor_config.json:
//   Upstream:  facebook/sam-vit-base (Apache-2.0, Meta AI Segment Anything, Kirillov et al., 2023)
//   ONNX repo: Xenova/sam-vit-base (revision e9ff25bcbb89d0be0758fcdf28e91193bb7eb6e9, Apache-2.0)
//   Task:      mask-generation via SamModel + AutoProcessor (@huggingface/transformers@3.7.5 via ../../lib/webai.js)
//   Exact q8:  onnx/vision_encoder_quantized.onnx (101,088,469 B)
//            + onnx/prompt_encoder_mask_decoder_quantized.onnx (4,903,810 B)
//            + config.json (440 B) + preprocessor_config.json (466 B)
//            = 105,993,185 B (105.99 MB / ~106.0 MB WASM q8)
//
// Zero DOM / browser globals: safe to import directly in Node unit tests and Web Workers.

export const SLUG = "sam-vit-base";
export const UPSTREAM_MODEL = "facebook/sam-vit-base";
export const ONNX_REPO = "Xenova/sam-vit-base";
export const ONNX_REVISION = "e9ff25bcbb89d0be0758fcdf28e91193bb7eb6e9";
export const TASK = "mask-generation";
export const DEVICE = "wasm";
export const DTYPE = "q8";
export const LICENSE_NAME = "Apache-2.0";

// Exact byte counts verified via https://huggingface.co/api/models/Xenova/sam-vit-base?blobs=true
export const VISION_Q8_BYTES = 101088469;
export const DECODER_Q8_BYTES = 4903810;
export const CONFIG_BYTES = 440;
export const PREPROCESSOR_BYTES = 466;
export const Q8_BYTES = VISION_Q8_BYTES + DECODER_Q8_BYTES + CONFIG_BYTES + PREPROCESSOR_BYTES;
export const Q8_SIZE_MB = 105.99;
export const Q8_DISPLAY_MB = 106.0;

export const VISION_FP16_BYTES = 180194619;
export const DECODER_FP16_BYTES = 8550118;
export const FP16_BYTES = VISION_FP16_BYTES + DECODER_FP16_BYTES + CONFIG_BYTES +
  PREPROCESSOR_BYTES;
export const FP16_SIZE_MB = 188.75;

export const VISION_FP32_BYTES = 359323905;
export const DECODER_FP32_BYTES = 16557892;
export const FP32_BYTES = VISION_FP32_BYTES + DECODER_FP32_BYTES + CONFIG_BYTES +
  PREPROCESSOR_BYTES;
export const FP32_SIZE_MB = 375.88;

// Stage 1 comparator on multi-model/: Xenova/slimsam-77-uniform via ../slimsam-segment-anything/worker.js
// Exact ?blobs=true bytes for slimsam-segment-anything/worker.js (vision_encoder q8 + decoder fp32):
export const SLIMSAM_ONNX_REPO = "Xenova/slimsam-77-uniform";
export const SLIMSAM_VISION_Q8_BYTES = 8882165;
export const SLIMSAM_DECODER_FP32_BYTES = 16557892;
export const SLIMSAM_CONFIG_BYTES = 379;
export const SLIMSAM_PREPROCESSOR_BYTES = 466;
export const SLIMSAM_ACTUAL_BYTES = SLIMSAM_VISION_Q8_BYTES +
  SLIMSAM_DECODER_FP32_BYTES +
  SLIMSAM_CONFIG_BYTES +
  SLIMSAM_PREPROCESSOR_BYTES;
export const SLIMSAM_SIZE_MB = 25.44;
export const SLIMSAM_CATALOGUE_MB = 40.0;
export const COMBINED_ACTUAL_MB = Math.round((SLIMSAM_SIZE_MB + Q8_SIZE_MB) * 100) / 100;
export const COMBINED_CATALOGUE_MB = Math.round((SLIMSAM_CATALOGUE_MB + Q8_DISPLAY_MB) * 10) / 10;

// Native SAM ViT-B/16 image/embedding geometry from facebook/sam-vit-base/config.json
export const INPUT_LONGEST_EDGE = 1024;
export const PATCH_SIZE = 16;
export const EMBED_GRID = 64; // 1024 / 16 = 64 -> 64x64 = 4,096 patch tokens
export const MAX_WORKING_EDGE = 960;
export const MIN_IMAGE_EDGE = 2;
export const MAX_IMAGE_EDGE = 8192;
export const DEFAULT_MASK_RGB = [63, 53, 232];

export const SAM_ARCHITECTURE_STAGES = Object.freeze([
  Object.freeze({
    id: "preprocess",
    name: "SamImageProcessor",
    detail: "Longest-edge 1024 bilinear resize + bottom/right pad to 1024×1024",
    shape: "[1, 3, 1024, 1024]",
    notes: "ImageNet RGB mean [0.485, 0.456, 0.406] · std [0.229, 0.224, 0.225]",
  }),
  Object.freeze({
    id: "vision",
    name: "ViT-B/16 Image Encoder",
    detail: "12 transformer blocks · 768 hidden · 12 heads · MLP 3072 · 14×14 windows",
    shape: "[1, 256, 64, 64]",
    notes: "4 global attention blocks at layers [2, 5, 8, 11] · run ONCE per image and cached",
  }),
  Object.freeze({
    id: "prompt",
    name: "Sparse Prompt Encoder",
    detail: "256-d positional embeddings for foreground (+1) and exclusion (0) points",
    shape: "[1, 1, N, 2] → 256-d",
    notes: "Maps normalized clicks into reshaped_input_sizes without re-running ViT-B",
  }),
  Object.freeze({
    id: "decoder",
    name: "Two-Way Mask Decoder",
    detail: "2 two-way attention layers · 8 heads · MLP 2048 · 3-layer IoU head",
    shape: "3 masks [1, 3, H, W] + IoU",
    notes: "Predicts Sub-part, Part, and Whole ambiguity masks in milliseconds per click",
  }),
]);

// Verified rights-cleared media/assets/*.jpg entries (all checked against image-provenance/ledger.json).
export const PRESET_IMAGES = Object.freeze([
  Object.freeze({
    id: "bicycle-object",
    label: "Mountain Bike",
    repoPath: "media/assets/bicycle-object.jpg",
    alt: "A mountain bicycle leaning against a textured wall in the snow",
    creator: "Ingolfson",
    license: "Public-Domain",
    defaultPoint: Object.freeze({ x: 0.49, y: 0.56, label: 1 }),
    refinePlus: Object.freeze({ x: 0.30, y: 0.66, label: 1 }),
    refineMinus: Object.freeze({ x: 0.50, y: 0.20, label: 0 }),
    multiTargets: Object.freeze([
      Object.freeze({ name: "Bicycle frame", x: 0.49, y: 0.56, label: 1 }),
      Object.freeze({ name: "Front wheel", x: 0.30, y: 0.66, label: 1 }),
      Object.freeze({ name: "Rear wheel", x: 0.69, y: 0.66, label: 1 }),
    ]),
  }),
  Object.freeze({
    id: "obj-cat",
    label: "Domestic Cat",
    repoPath: "media/assets/obj-cat.jpg",
    alt: "A black-and-white domestic cat sitting on a cushioned sofa",
    creator: "Smirkybec",
    license: "CC-BY-SA-4.0",
    defaultPoint: Object.freeze({ x: 0.48, y: 0.48, label: 1 }),
    refinePlus: Object.freeze({ x: 0.50, y: 0.27, label: 1 }),
    refineMinus: Object.freeze({ x: 0.16, y: 0.65, label: 0 }),
    multiTargets: Object.freeze([
      Object.freeze({ name: "Cat full body", x: 0.48, y: 0.48, label: 1 }),
      Object.freeze({ name: "Cat head", x: 0.50, y: 0.27, label: 1 }),
      Object.freeze({ name: "Sofa cushion", x: 0.18, y: 0.68, label: 1 }),
    ]),
  }),
  Object.freeze({
    id: "fruit-still-life",
    label: "Citrus Fruit",
    repoPath: "media/assets/fruit-still-life.jpg",
    alt: "Assorted whole and halved citrus fruits arranged on a surface",
    creator: "Scott Bauer, USDA",
    license: "Public-Domain",
    defaultPoint: Object.freeze({ x: 0.50, y: 0.52, label: 1 }),
    refinePlus: Object.freeze({ x: 0.62, y: 0.55, label: 1 }),
    refineMinus: Object.freeze({ x: 0.15, y: 0.15, label: 0 }),
    multiTargets: Object.freeze([
      Object.freeze({ name: "Center citrus", x: 0.50, y: 0.52, label: 1 }),
      Object.freeze({ name: "Left fruit", x: 0.26, y: 0.54, label: 1 }),
      Object.freeze({ name: "Right fruit", x: 0.74, y: 0.52, label: 1 }),
    ]),
  }),
  Object.freeze({
    id: "dog-outdoor",
    label: "Outdoor Dog",
    repoPath: "media/assets/dog-outdoor.jpg",
    alt: "A dog standing on grass outdoors with a wire fence behind it",
    creator: "Collins, Tudor Washington, 1898-1970, photographer",
    license: "CC-BY-4.0",
    defaultPoint: Object.freeze({ x: 0.48, y: 0.50, label: 1 }),
    refinePlus: Object.freeze({ x: 0.36, y: 0.36, label: 1 }),
    refineMinus: Object.freeze({ x: 0.82, y: 0.25, label: 0 }),
    multiTargets: Object.freeze([
      Object.freeze({ name: "Dog body", x: 0.48, y: 0.50, label: 1 }),
      Object.freeze({ name: "Dog head", x: 0.35, y: 0.36, label: 1 }),
      Object.freeze({ name: "Grass lawn", x: 0.78, y: 0.82, label: 1 }),
    ]),
  }),
  Object.freeze({
    id: "fashion-sneaker",
    label: "Canvas Sneaker",
    repoPath: "media/assets/fashion-sneaker.jpg",
    alt: "A white vintage Keds Champion women's canvas sneaker displayed in profile",
    creator: "Daderot",
    license: "CC0-1.0",
    defaultPoint: Object.freeze({ x: 0.52, y: 0.56, label: 1 }),
    refinePlus: Object.freeze({ x: 0.34, y: 0.62, label: 1 }),
    refineMinus: Object.freeze({ x: 0.14, y: 0.18, label: 0 }),
    multiTargets: Object.freeze([
      Object.freeze({ name: "Sneaker upper", x: 0.52, y: 0.56, label: 1 }),
      Object.freeze({ name: "Toe cap", x: 0.26, y: 0.64, label: 1 }),
      Object.freeze({ name: "Rubber sole", x: 0.52, y: 0.76, label: 1 }),
    ]),
  }),
  Object.freeze({
    id: "food-pizza",
    label: "Plated Pizza",
    repoPath: "media/assets/food-pizza.jpg",
    alt: "A cooked round pizza served on a white plate beside a metal fork",
    creator: "JIP",
    license: "CC-BY-SA-4.0",
    defaultPoint: Object.freeze({ x: 0.48, y: 0.52, label: 1 }),
    refinePlus: Object.freeze({ x: 0.36, y: 0.44, label: 1 }),
    refineMinus: Object.freeze({ x: 0.86, y: 0.18, label: 0 }),
    multiTargets: Object.freeze([
      Object.freeze({ name: "Pizza pie", x: 0.48, y: 0.52, label: 1 }),
      Object.freeze({ name: "Plate rim", x: 0.16, y: 0.52, label: 1 }),
      Object.freeze({ name: "Fork utensil", x: 0.84, y: 0.52, label: 1 }),
    ]),
  }),
]);

export const WILD_STRESS_PRESETS = Object.freeze([
  Object.freeze({
    id: "thin-structure",
    label: "Thin Spokes & Frame",
    challenge: "Thin structures",
    repoPath: "media/assets/bicycle-object.jpg",
    alt: "Mountain bicycle with thin wheel spokes and frame tubes against a wall",
    creator: "Ingolfson",
    license: "Public-Domain",
    positivePoint: Object.freeze({ x: 0.49, y: 0.56, label: 1 }),
    negativePoint: Object.freeze({ x: 0.50, y: 0.22, label: 0 }),
    expectation: "Thin spokes and open triangles test high perimeter-to-area mask crispness.",
  }),
  Object.freeze({
    id: "transparent-glass",
    label: "Transparent Glass",
    challenge: "Transparency & refraction",
    repoPath: "media/assets/glass-transparency.jpg",
    alt: "A transparent circular glass object refracting light against a clean backdrop",
    creator: "steven powell",
    license: "CC-BY-2.0",
    positivePoint: Object.freeze({ x: 0.50, y: 0.50, label: 1 }),
    negativePoint: Object.freeze({ x: 0.14, y: 0.15, label: 0 }),
    expectation: "Refractive edges carry weak colour contrast and easily bleed into background.",
  }),
  Object.freeze({
    id: "low-contrast-night",
    label: "Low-Light Night Skyline",
    challenge: "Low contrast & glare",
    repoPath: "media/assets/night-city.jpg",
    alt: "Long Island City skyline panorama photographed at night over dark water",
    creator: "King of Hearts",
    license: "CC-BY-SA-3.0",
    positivePoint: Object.freeze({ x: 0.52, y: 0.44, label: 1 }),
    negativePoint: Object.freeze({ x: 0.50, y: 0.14, label: 0 }),
    expectation: "Dark towers against night sky test low-SNR boundary separation.",
  }),
  Object.freeze({
    id: "cluttered-crowd",
    label: "Cluttered Market Stalls",
    challenge: "Dense occlusion & clutter",
    repoPath: "media/assets/market-crowd.jpg",
    alt: "Busy outdoor market stalls and overlapping pedestrians along a street",
    creator: "Francisco Anzola",
    license: "CC-BY-3.0",
    positivePoint: Object.freeze({ x: 0.50, y: 0.54, label: 1 }),
    negativePoint: Object.freeze({ x: 0.24, y: 0.28, label: 0 }),
    expectation: "Overlapping stalls & crowds provoke wide Whole-scene ambiguity unless pruned.",
  }),
  Object.freeze({
    id: "backlit-occlusion",
    label: "Backlit Silhouette",
    challenge: "Strong backlighting",
    repoPath: "media/assets/backlit-silhouette.jpg",
    alt: "Strongly backlit silhouette of a person against bright sunlight",
    creator: "Germán Gaviria Mesa",
    license: "CC-BY-SA-2.0",
    positivePoint: Object.freeze({ x: 0.50, y: 0.45, label: 1 }),
    negativePoint: Object.freeze({ x: 0.84, y: 0.18, label: 0 }),
    expectation: "Harsh halo bloom around backlit edges tests silhouette recall vs leakage.",
  }),
  Object.freeze({
    id: "tiny-target-salad",
    label: "Tiny Salad Ingredients",
    challenge: "Tiny targets in clutter",
    repoPath: "media/assets/food-salad.jpg",
    alt: "Close-up bowl of mixed cut vegetables with many small overlapping pieces",
    creator: "Suyash Dwivedi",
    license: "CC-BY-SA-4.0",
    positivePoint: Object.freeze({ x: 0.52, y: 0.48, label: 1 }),
    negativePoint: Object.freeze({ x: 0.12, y: 0.12, label: 0 }),
    expectation:
      "Isolating one small ingredient inside a dense bowl triggers Sub-part vs Whole tension.",
  }),
]);

export const DEGRADATION_MODES = Object.freeze([
  Object.freeze({ id: "clean", label: "Clean photo", filter: "none", noiseAmp: 0 }),
  Object.freeze({
    id: "low-contrast",
    label: "Low contrast (55%)",
    filter: "contrast(55%) brightness(92%)",
    noiseAmp: 0,
  }),
  Object.freeze({
    id: "blur-3px",
    label: "Defocus blur (3px)",
    filter: "blur(3px)",
    noiseAmp: 0,
  }),
  Object.freeze({
    id: "sensor-grain",
    label: "Sensor grain (±36)",
    filter: "none",
    noiseAmp: 36,
  }),
]);

export const PRACTICAL_PRESETS = Object.freeze([
  PRESET_IMAGES[2], // fruit-still-life
  PRESET_IMAGES[4], // fashion-sneaker
  PRESET_IMAGES[5], // food-pizza
  PRESET_IMAGES[0], // bicycle-object
]);

export const MULTI_MODEL_PRESETS = Object.freeze([
  PRESET_IMAGES[4], // fashion-sneaker
  PRESET_IMAGES[1], // obj-cat
  PRESET_IMAGES[3], // dog-outdoor
  PRESET_IMAGES[5], // food-pizza
  PRESET_IMAGES[2], // fruit-still-life
  PRESET_IMAGES[0], // bicycle-object
]);

export function findPreset(id) {
  return (
    PRESET_IMAGES.find((p) => p.id === id) ||
    WILD_STRESS_PRESETS.find((p) => p.id === id) ||
    null
  );
}

// ── Numeric & dimension helpers ──────────────────────────────────────────────

export function clamp(value, min, max) {
  const n = Number(value);
  if (!Number.isFinite(n)) return min;
  return Math.max(min, Math.min(max, n));
}

export function formatPct(ratio, digits = 1) {
  const n = Number(ratio);
  if (!Number.isFinite(n)) return "–";
  return `${(n * 100).toFixed(digits)}%`;
}

export function formatScore(value, digits = 3) {
  const n = Number(value);
  if (!Number.isFinite(n)) return "–";
  return n.toFixed(digits);
}

export function clampNormPoint(p) {
  return {
    x: clamp(p?.x ?? 0.5, 0, 1),
    y: clamp(p?.y ?? 0.5, 0, 1),
    label: Number(p?.label) === 0 ? 0 : 1,
  };
}

export function validateImageDimensions(width, height) {
  const w = Math.round(Number(width));
  const h = Math.round(Number(height));
  if (!Number.isFinite(w) || !Number.isFinite(h) || w < MIN_IMAGE_EDGE || h < MIN_IMAGE_EDGE) {
    return {
      ok: false,
      error: `Image dimensions must be at least ${MIN_IMAGE_EDGE}×${MIN_IMAGE_EDGE}px.`,
    };
  }
  if (w > MAX_IMAGE_EDGE || h > MAX_IMAGE_EDGE) {
    return { ok: false, error: `Image dimensions exceed ${MAX_IMAGE_EDGE}px safety bound.` };
  }
  return { ok: true, width: w, height: h };
}

export function computeBoundedDimensions(width, height, maxEdge = MAX_WORKING_EDGE) {
  const check = validateImageDimensions(width, height);
  if (!check.ok) throw new Error(check.error);
  const longest = Math.max(check.width, check.height);
  if (longest <= maxEdge) {
    return { width: check.width, height: check.height, scale: 1 };
  }
  const scale = maxEdge / longest;
  return {
    width: Math.max(MIN_IMAGE_EDGE, Math.round(check.width * scale)),
    height: Math.max(MIN_IMAGE_EDGE, Math.round(check.height * scale)),
    scale,
  };
}

/** Alpha-composite RGBA onto white RGB for SamImageProcessor (3-channel RGB RawImage). */
export function flattenRgbaToWhiteRgb(rgba, width, height) {
  const pixels = width * height;
  const rgb = new Uint8ClampedArray(pixels * 3);
  for (let i = 0; i < pixels; i++) {
    const j = i * 4;
    const k = i * 3;
    const a = rgba[j + 3];
    if (a === 255) {
      rgb[k] = rgba[j];
      rgb[k + 1] = rgba[j + 1];
      rgb[k + 2] = rgba[j + 2];
    } else if (a === 0) {
      rgb[k] = 255;
      rgb[k + 1] = 255;
      rgb[k + 2] = 255;
    } else {
      const af = a / 255;
      const inv = 1 - af;
      rgb[k] = Math.round(rgba[j] * af + 255 * inv);
      rgb[k + 1] = Math.round(rgba[j + 1] * af + 255 * inv);
      rgb[k + 2] = Math.round(rgba[j + 2] * af + 255 * inv);
    }
  }
  return rgb;
}

// ── Ambiguity-aware 3-mask analysis & geometry ───────────────────────────────

const SCALE_TIER_NAMES = ["Sub-part", "Part", "Whole"];

/**
 * Label SAM's 3 ambiguity masks ("Sub-part", "Part", "Whole") ordered by pixel area, while
 * preserving each mask's native head index (0..2), predicted IoU score, coverage %, and winner flag.
 */
export function labelAmbiguityMasks(scores = [], areas = [], width = 1, height = 1) {
  const totalPixels = Math.max(1, width * height);
  const count = Math.min(scores.length, areas.length);
  if (count === 0) return { candidates: [], bestIndex: 0, nanCount: 0 };

  let nanCount = 0;
  let bestIndex = 0;
  let bestScore = -Infinity;

  const raw = [];
  for (let i = 0; i < count; i++) {
    const rawScore = Number(scores[i]);
    const validScore = Number.isFinite(rawScore);
    if (!validScore) nanCount += 1;
    const score = validScore ? rawScore : 0;
    const area = Math.max(0, Math.round(Number(areas[i]) || 0));
    if (score > bestScore) {
      bestScore = score;
      bestIndex = i;
    }
    raw.push({
      index: i,
      score,
      validScore,
      area,
      coveragePct: (area / totalPixels) * 100,
    });
  }

  // Assign Sub-part -> Part -> Whole by ascending pixel area (tie-break by head index).
  const byArea = [...raw].sort((a, b) => a.area - b.area || a.index - b.index);
  const tierByIndex = new Map();
  byArea.forEach((item, rank) => {
    const tier = count === 3
      ? SCALE_TIER_NAMES[rank]
      : rank === 0
      ? "Sub-part"
      : rank === count - 1
      ? "Whole"
      : "Part";
    tierByIndex.set(item.index, tier);
  });

  const candidates = raw.map((item) => ({
    ...item,
    tier: tierByIndex.get(item.index) || `Mask #${item.index + 1}`,
    isBest: item.index === bestIndex,
  }));

  return { candidates, bestIndex, nanCount };
}

/** Deterministic 2D convex hull (Andrew's monotone chain) for mask boundary polygon export. */
export function computeConvexHull(points) {
  if (!Array.isArray(points) || points.length <= 2) return points ? [...points] : [];
  const sorted = [...points].sort((a, b) => a.x - b.x || a.y - b.y);
  const cross = (o, a, b) => (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);

  const lower = [];
  for (const p of sorted) {
    while (lower.length >= 2 && cross(lower[lower.length - 2], lower[lower.length - 1], p) <= 0) {
      lower.pop();
    }
    lower.push(p);
  }
  const upper = [];
  for (let i = sorted.length - 1; i >= 0; i--) {
    const p = sorted[i];
    while (upper.length >= 2 && cross(upper[upper.length - 2], upper[upper.length - 1], p) <= 0) {
      upper.pop();
    }
    upper.push(p);
  }
  lower.pop();
  upper.pop();
  return lower.concat(upper);
}

/** Compute area, coverage %, tight bbox, 4-connected perimeter, compactness, centroid, and hull polygon. */
export function computeMaskMetrics(plane, width, height) {
  const totalPixels = Math.max(1, width * height);
  if (!plane || plane.length < width * height) {
    return {
      area: 0,
      totalPixels,
      coveragePct: 0,
      bbox: null,
      perimeter: 0,
      boundaryRatio: 0,
      compactness: 0,
      centroid: null,
      polygon: [],
    };
  }

  let area = 0;
  let perimeter = 0;
  let minX = width;
  let minY = height;
  let maxX = -1;
  let maxY = -1;
  let sumX = 0;
  let sumY = 0;
  const boundarySamples = [];

  for (let y = 0; y < height; y++) {
    const rowOff = y * width;
    for (let x = 0; x < width; x++) {
      const idx = rowOff + x;
      if (!plane[idx]) continue;
      area += 1;
      sumX += x;
      sumY += y;
      if (x < minX) minX = x;
      if (x > maxX) maxX = x;
      if (y < minY) minY = y;
      if (y > maxY) maxY = y;

      const isEdge = x === 0 ||
        y === 0 ||
        x === width - 1 ||
        y === height - 1 ||
        !plane[idx - 1] ||
        !plane[idx + 1] ||
        !plane[idx - width] ||
        !plane[idx + width];
      if (isEdge) {
        perimeter += 1;
        boundarySamples.push({ x, y });
      }
    }
  }

  if (area === 0) {
    return {
      area: 0,
      totalPixels,
      coveragePct: 0,
      bbox: null,
      perimeter: 0,
      boundaryRatio: 0,
      compactness: 0,
      centroid: null,
      polygon: [],
    };
  }

  // Cap hull input stride if perimeter is huge so hull computation stays sub-millisecond.
  let hullInput = boundarySamples;
  if (boundarySamples.length > 2048) {
    const stride = Math.ceil(boundarySamples.length / 2048);
    hullInput = [];
    for (let i = 0; i < boundarySamples.length; i += stride) {
      hullInput.push(boundarySamples[i]);
    }
  }
  const polygon = computeConvexHull(hullInput);
  const compactness = perimeter > 0
    ? Math.min(1, (4 * Math.PI * area) / (perimeter * perimeter))
    : 0;

  return {
    area,
    totalPixels,
    coveragePct: (area / totalPixels) * 100,
    bbox: { x: minX, y: minY, w: maxX - minX + 1, h: maxY - minY + 1 },
    perimeter,
    boundaryRatio: perimeter / area,
    compactness,
    centroid: { x: sumX / area / width, y: sumY / area / height },
    polygon,
  };
}

/** Extract a 0/1 boundary plane (1 on 4-connected mask boundary pixels). */
export function extractBoundaryPlane(plane, width, height) {
  const out = new Uint8Array(width * height);
  let count = 0;
  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) {
      const idx = row + x;
      if (!plane[idx]) continue;
      const isEdge = x === 0 ||
        y === 0 ||
        x === width - 1 ||
        y === height - 1 ||
        !plane[idx - 1] ||
        !plane[idx + 1] ||
        !plane[idx - width] ||
        !plane[idx + width];
      if (isEdge) {
        out[idx] = 1;
        count += 1;
      }
    }
  }
  return { boundary: out, count };
}

/**
 * Compare two HxW binary masks: exact IoU, Dice (F1), pixel agreement breakdown, and
 * tolerance-matched Boundary Dice (default ±2 px) for comparing SlimSAM-77 vs SAM ViT-Base.
 */
export function compareBinaryMasks(planeA, planeB, width, height, { boundaryTol = 2 } = {}) {
  const n = width * height;
  if (!planeA || !planeB || planeA.length < n || planeB.length < n || n <= 0) {
    return null;
  }
  let areaA = 0;
  let areaB = 0;
  let intersection = 0;
  let onlyA = 0;
  let onlyB = 0;

  for (let i = 0; i < n; i++) {
    const a = planeA[i] ? 1 : 0;
    const b = planeB[i] ? 1 : 0;
    if (a) areaA += 1;
    if (b) areaB += 1;
    if (a && b) intersection += 1;
    else if (a) onlyA += 1;
    else if (b) onlyB += 1;
  }

  const union = areaA + areaB - intersection;
  const iou = union > 0 ? intersection / union : areaA === 0 && areaB === 0 ? 1 : 0;
  const dice = areaA + areaB > 0 ? (2 * intersection) / (areaA + areaB) : 1;

  // Tolerance-matched Boundary Dice (F1) between 4-connected edges of planeA and planeB.
  const bA = extractBoundaryPlane(planeA, width, height);
  const bB = extractBoundaryPlane(planeB, width, height);
  const tol = Math.max(0, Math.round(boundaryTol));

  const countMatched = (src, ref) => {
    let matched = 0;
    for (let y = 0; y < height; y++) {
      const y0 = Math.max(0, y - tol);
      const y1 = Math.min(height - 1, y + tol);
      const rowOff = y * width;
      for (let x = 0; x < width; x++) {
        if (!src[rowOff + x]) continue;
        const x0 = Math.max(0, x - tol);
        const x1 = Math.min(width - 1, x + tol);
        let found = false;
        for (let ry = y0; ry <= y1 && !found; ry++) {
          const rOff = ry * width;
          for (let rx = x0; rx <= x1; rx++) {
            if (ref[rOff + rx]) {
              found = true;
              break;
            }
          }
        }
        if (found) matched += 1;
      }
    }
    return matched;
  };

  let boundaryDice = 0;
  if (bA.count === 0 && bB.count === 0) {
    boundaryDice = 1;
  } else if (bA.count > 0 && bB.count > 0) {
    const matchA = countMatched(bA.boundary, bB.boundary);
    const matchB = countMatched(bB.boundary, bA.boundary);
    const prec = matchA / bA.count;
    const rec = matchB / bB.count;
    boundaryDice = prec + rec > 0 ? (2 * prec * rec) / (prec + rec) : 0;
  }

  return {
    width,
    height,
    areaA,
    areaB,
    intersection,
    union,
    onlyA,
    onlyB,
    iou,
    dice,
    boundaryDice,
    boundaryPixelsA: bA.count,
    boundaryPixelsB: bB.count,
    areaDeltaPct: ((areaB - areaA) / Math.max(1, n)) * 100,
  };
}

/** Summarize a multi-step positive/negative click refinement trace on Basics. */
export function summarizeRefinementTrace(steps = []) {
  if (!steps.length) {
    return {
      stepCount: 0,
      initialIou: 0,
      finalIou: 0,
      iouDelta: 0,
      initialCoveragePct: 0,
      finalCoveragePct: 0,
      coverageDeltaPct: 0,
      meanDecodeMs: 0,
    };
  }
  const first = steps[0];
  const last = steps[steps.length - 1];
  const meanDecodeMs = Math.round(
    steps.reduce((s, r) => s + (Number(r.decodeMs) || 0), 0) / steps.length,
  );
  return {
    stepCount: steps.length,
    initialIou: first.score || 0,
    finalIou: last.score || 0,
    iouDelta: (last.score || 0) - (first.score || 0),
    initialCoveragePct: first.coveragePct || 0,
    finalCoveragePct: last.coveragePct || 0,
    coverageDeltaPct: (last.coveragePct || 0) - (first.coveragePct || 0),
    meanDecodeMs,
  };
}

/** Summarize a 1x vision-encode vs Nx prompt-decode latency budget run on Basics. */
export function summarizeLatencyBudget(encodeMs, decodeTimings = []) {
  const enc = Math.max(0, Number(encodeMs) || 0);
  const valid = decodeTimings.map((v) => Math.max(0, Number(v) || 0));
  const clickCount = valid.length;
  const totalDecodeMs = valid.reduce((a, b) => a + b, 0);
  const meanDecodeMs = clickCount > 0 ? totalDecodeMs / clickCount : 0;
  const amortizationRatio = meanDecodeMs > 0 ? enc / meanDecodeMs : 0;
  const uncachedEquivalentMs = clickCount * (enc + meanDecodeMs);
  const cachedTotalMs = enc + totalDecodeMs;
  const savedMs = Math.max(0, uncachedEquivalentMs - cachedTotalMs);
  return {
    encodeMs: Math.round(enc),
    clickCount,
    totalDecodeMs: Math.round(totalDecodeMs),
    meanDecodeMs: Math.round(meanDecodeMs),
    amortizationRatio,
    cachedTotalMs: Math.round(cachedTotalMs),
    uncachedEquivalentMs: Math.round(uncachedEquivalentMs),
    savedMs: Math.round(savedMs),
  };
}

/** Evaluate a single Wild stress probe (single +1 click vs refined +1/-1 exclusion). */
export function evaluateWildStressProbe(singleRun, refinedRun, spec) {
  const sMetrics = singleRun?.metrics ||
    { area: 0, coveragePct: 0, compactness: 0, boundaryRatio: 0 };
  const rMetrics = refinedRun?.metrics || sMetrics;
  const cmp = singleRun?.mask && refinedRun?.mask
    ? compareBinaryMasks(singleRun.mask, refinedRun.mask, singleRun.width, singleRun.height)
    : null;
  const prunedPct = sMetrics.area > 0 ? ((sMetrics.area - rMetrics.area) / sMetrics.area) * 100 : 0;
  const iouDelta = (refinedRun?.score ?? 0) - (singleRun?.score ?? 0);

  let verdict = "Crisp isolation";
  if ((refinedRun?.score ?? 0) < 0.72 || rMetrics.compactness < 0.08) {
    verdict = "Challenging boundary";
  } else if (Math.abs(prunedPct) > 25 || (cmp && cmp.dice < 0.8)) {
    verdict = "Negative click reshaped mask";
  } else if ((refinedRun?.score ?? 0) < 0.86) {
    verdict = "Moderate edge leakage";
  }

  return {
    id: spec?.id || "custom",
    label: spec?.label || "Custom probe",
    challenge: spec?.challenge || "Edge stress",
    singleScore: singleRun?.score ?? 0,
    refinedScore: refinedRun?.score ?? 0,
    iouDelta,
    singleCoveragePct: sMetrics.coveragePct,
    refinedCoveragePct: rMetrics.coveragePct,
    prunedPct,
    compactness: rMetrics.compactness,
    boundaryRatio: rMetrics.boundaryRatio,
    exclusionDice: cmp?.dice ?? 1,
    boundaryDice: cmp?.boundaryDice ?? 1,
    encodeMs: singleRun?.encodeMs ?? 0,
    decodeMs: (singleRun?.decodeMs ?? 0) + (refinedRun?.decodeMs ?? 0),
    nanCount: (singleRun?.nanCount ?? 0) + (refinedRun?.nanCount ?? 0),
    verdict,
  };
}

// ── Practical batch sticker queue & OWASP formula-safe CSV/JSON export ───────

export const STICKER_CSV_COLUMNS = Object.freeze([
  "sticker_id",
  "source_image",
  "target_label",
  "prompt_points",
  "mask_tier",
  "predicted_iou",
  "area_px",
  "coverage_pct",
  "bbox_x",
  "bbox_y",
  "bbox_w",
  "bbox_h",
  "perimeter_px",
  "compactness",
  "hull_vertices",
  "decode_ms",
  "nan_count",
]);

/**
 * OWASP CSV formula-injection neutralization + RFC 4180 escaping.
 * Prefixes cells starting with =, +, -, @, tab, or CR (even after leading spaces) with a single quote.
 */
export function escapeCsvCell(value) {
  let str = value == null ? "" : String(value);
  if (/^[\t\r ]*[=+\-@\t\r]/.test(str)) {
    str = `'${str}`;
  }
  if (/[",\r\n]/.test(str)) {
    return `"${str.replace(/"/g, '""')}"`;
  }
  return str;
}

export function formatExportCsv(rows = [], columns = STICKER_CSV_COLUMNS) {
  const header = columns.map(escapeCsvCell).join(",");
  if (!rows.length) return `${header}\r\n`;
  const lines = rows.map((row) => columns.map((col) => escapeCsvCell(row?.[col])).join(","));
  return `${header}\r\n${lines.join("\r\n")}\r\n`;
}

export function buildStickerCsvRows(stickers = []) {
  return stickers.map((s) => ({
    sticker_id: s.id,
    source_image: s.imageLabel,
    target_label: s.name,
    prompt_points: (s.points || [])
      .map((p) => `${p.label === 0 ? "-" : "+"}(${p.x.toFixed(3)},${p.y.toFixed(3)})`)
      .join("; "),
    mask_tier: s.tier || "Best",
    predicted_iou: Number(s.score || 0).toFixed(4),
    area_px: s.metrics?.area ?? 0,
    coverage_pct: Number(s.metrics?.coveragePct || 0).toFixed(2),
    bbox_x: s.metrics?.bbox?.x ?? 0,
    bbox_y: s.metrics?.bbox?.y ?? 0,
    bbox_w: s.metrics?.bbox?.w ?? 0,
    bbox_h: s.metrics?.bbox?.h ?? 0,
    perimeter_px: s.metrics?.perimeter ?? 0,
    compactness: Number(s.metrics?.compactness || 0).toFixed(4),
    hull_vertices: s.metrics?.polygon?.length ?? 0,
    decode_ms: Math.round(s.decodeMs || 0),
    nan_count: s.nanCount ?? 0,
  }));
}

export function aggregateStickerBatch(stickers = []) {
  const count = stickers.length;
  if (!count) {
    return {
      count: 0,
      meanIou: 0,
      totalAreaPx: 0,
      meanCoveragePct: 0,
      meanDecodeMs: 0,
      totalNanCount: 0,
    };
  }
  const meanIou = stickers.reduce((a, s) => a + (Number(s.score) || 0), 0) / count;
  const totalAreaPx = stickers.reduce((a, s) => a + (s.metrics?.area || 0), 0);
  const meanCoveragePct = stickers.reduce((a, s) => a + (s.metrics?.coveragePct || 0), 0) / count;
  const meanDecodeMs = Math.round(
    stickers.reduce((a, s) => a + (Number(s.decodeMs) || 0), 0) / count,
  );
  const totalNanCount = stickers.reduce((a, s) => a + (Number(s.nanCount) || 0), 0);
  return { count, meanIou, totalAreaPx, meanCoveragePct, meanDecodeMs, totalNanCount };
}

export function formatExportJson(payload = {}) {
  return JSON.stringify(
    {
      upstreamModel: UPSTREAM_MODEL,
      onnxRepo: ONNX_REPO,
      onnxRevision: ONNX_REVISION,
      task: TASK,
      backend: DEVICE,
      dtype: DTYPE,
      sizeMB: Q8_SIZE_MB,
      license: LICENSE_NAME,
      exportedAt: new Date().toISOString(),
      ...payload,
    },
    null,
    2,
  );
}
