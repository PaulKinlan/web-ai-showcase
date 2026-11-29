// Pure, browser-free domain logic for CLIP ViT-Large/14 (clip-vit-large-patch14).
// Grounded in openai/clip-vit-large-patch14 (MIT) &
// Xenova/clip-vit-large-patch14 (432.09 MB q8 WASM, projection_dim 768, patch_size 14, image_size 224).
// Pure math (softmax, temperature calibration, cosine similarity, Shannon entropy, least-squares
// logit_scale fit, prompt-template comparison, sibling margin comparison, album triage, perturbation
// delta), curated zero-person media/assets presets matching image-provenance/ledger.json verbatim,
// and OWASP formula-safe CSV / Markdown / JSON exports.

export const SLUG = "clip-vit-large-patch14";
export const UPSTREAM_MODEL = "openai/clip-vit-large-patch14";
export const ONNX_REPO = "Xenova/clip-vit-large-patch14";
export const SIBLING_BASE_ONNX_REPO = "Xenova/clip-vit-base-patch16";
export const SIBLING_BASE_UPSTREAM = "openai/clip-vit-base-patch16";

export const TASK = "zero-shot-image-classification";
export const FAMILY = "clip-vit-patch14";
export const ARCHITECTURE = "CLIPModel";
export const MODEL_TYPE = "clip";
export const IMAGE_PROCESSOR = "CLIPFeatureExtractor";
export const LICENSE_NAME = "MIT";

export const DEVICE = "wasm";
export const DTYPE = "q8";
export const INPUT_SIZE = 224;
export const PATCH_SIZE = 14;
export const PATCH_GRID_SIDE = INPUT_SIZE / PATCH_SIZE; // 16
export const PATCH_TOKEN_COUNT = PATCH_GRID_SIDE * PATCH_GRID_SIDE; // 256 spatial + 1 [CLS] = 257
export const PROJECTION_DIM = 768;
export const CONTEXT_LENGTH = 77;
export const LOGIT_SCALE_INIT = 2.6592;
export const LOGIT_SCALE_TRAINED = 100.0;

// ViT-Large/14 vision + text specs from config.json
export const VISION_PARAMS_M = 304;
export const VISION_LAYERS = 24;
export const VISION_HIDDEN = 1024;
export const VISION_HEADS = 16;
export const TEXT_HIDDEN = 768;
export const TEXT_HEADS = 12;

// Exact decimal megabytes (10^6 bytes) from /api/models/Xenova/clip-vit-large-patch14?blobs=true
export const Q8_BYTES = 432090204;
export const Q8_SIZE_MB = 432.09;
export const Q4_BYTES = 400743308;
export const Q4_SIZE_MB = 400.74;
export const Q4F16_BYTES = 297843652;
export const Q4F16_SIZE_MB = 297.84;
export const FP16_BYTES = 856617110;
export const FP16_SIZE_MB = 856.62;
export const FP32_BYTES = 1711460353;
export const FP32_SIZE_MB = 1711.46;

// Sibling ../clip-zero-shot-image/worker.js loads Xenova/clip-vit-base-patch16 q8
export const SIBLING_BASE_PATCH_SIZE = 16;
export const SIBLING_BASE_PATCH_TOKENS = (INPUT_SIZE / SIBLING_BASE_PATCH_SIZE) ** 2; // 196
export const SIBLING_BASE_DIM = 512;
export const SIBLING_BASE_Q8_BYTES = 152040303;
export const SIBLING_BASE_Q8_SIZE_MB = 152.04;
export const COMBINED_MULTI_Q8_SIZE_MB = Number((Q8_SIZE_MB + SIBLING_BASE_Q8_SIZE_MB).toFixed(2));

export const DTYPE_OPTIONS = Object.freeze([
  Object.freeze({
    id: "q8",
    label: "q8 INT8 (432.09 MB · Recommended)",
    sizeMB: Q8_SIZE_MB,
    bytes: Q8_BYTES,
    file: "onnx/model_quantized.onnx",
  }),
  Object.freeze({
    id: "q4",
    label: "q4 4-bit (400.74 MB)",
    sizeMB: Q4_SIZE_MB,
    bytes: Q4_BYTES,
    file: "onnx/model_q4.onnx",
  }),
  Object.freeze({
    id: "q4f16",
    label: "q4f16 Hybrid (297.84 MB)",
    sizeMB: Q4F16_SIZE_MB,
    bytes: Q4F16_BYTES,
    file: "onnx/model_q4f16.onnx",
  }),
]);

export function getDtypeOption(dtype) {
  const key = String(dtype || DTYPE).toLowerCase();
  return DTYPE_OPTIONS.find((opt) => opt.id === key) || DTYPE_OPTIONS[0];
}

export const PROMPT_TEMPLATES = Object.freeze([
  Object.freeze({ id: "photo", label: "a photo of {}", template: "a photo of {}" }),
  Object.freeze({
    id: "macro",
    label: "a macro photograph of {}",
    template: "a macro photograph of {}",
  }),
  Object.freeze({
    id: "closeup",
    label: "a close-up photograph of {}",
    template: "a close-up photograph of {}",
  }),
  Object.freeze({
    id: "studio",
    label: "a centered studio photo of {}",
    template: "a centered studio photo of {}",
  }),
  Object.freeze({
    id: "blurry",
    label: "a blurry snapshot of {}",
    template: "a blurry snapshot of {}",
  }),
  Object.freeze({ id: "raw", label: "Raw label ({})", template: "{}" }),
]);

export function getPromptTemplate(idOrTemplate) {
  const raw = String(idOrTemplate ?? "a photo of {}");
  const found = PROMPT_TEMPLATES.find((t) => t.id === raw || t.template === raw);
  if (found) return found;
  return { id: "custom", label: raw, template: raw.includes("{}") ? raw : `${raw} {}` };
}

export function applyPromptTemplate(label, template = "a photo of {}") {
  const clean = String(label || "").trim();
  if (!clean) return "";
  const tpl = String(template ?? "");
  if (!tpl || tpl === "{}" || tpl === "raw") return clean;
  if (tpl.includes("{}")) return tpl.replace(/\{\}/g, clean);
  return `${tpl} ${clean}`.trim();
}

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

export const DOMAIN_LABEL_PRESETS = Object.freeze([
  Object.freeze({
    id: "everyday",
    label: "Everyday scenes",
    candidates: [
      "a dog standing on grass",
      "a pizza on a plate",
      "a cozy bedroom",
      "a mountain bicycle",
      "a white canvas sneaker",
      "a tabby cat indoors",
    ],
  }),
  Object.freeze({
    id: "fine-detail",
    label: "Fine-grained details",
    candidates: [
      "wood grain and painted planks",
      "clear glass vase refraction",
      "woven sneaker canvas eyelets",
      "sushi rice and nori wrap",
      "bicycle spokes and chainring",
      "citrus peel oil pores",
    ],
  }),
  Object.freeze({
    id: "materials",
    label: "Materials & texture",
    candidates: [
      "painted wood planks",
      "brushed metal frame",
      "clear blown glass",
      "woven textile fabric",
      "glazed ceramic plate",
      "animal fur coat",
    ],
  }),
  Object.freeze({
    id: "typo-trap",
    label: "Typographic trap",
    candidates: ["a dog", "an iPod", "a bicycle", "a pizza", "a cat"],
  }),
]);

export const ALBUM_TAXONOMY_CATEGORIES = Object.freeze([
  "animal or pet",
  "food and dining",
  "interior room",
  "footwear and apparel",
  "bicycle and transport",
  "mountain and nightscape",
  "texture and still life",
]);

export const FINE_DETAIL_CHALLENGES = Object.freeze([
  Object.freeze({
    id: "textile-craft",
    label: "Sneaker vs Leather/Sandal",
    presetId: "fashion-sneaker",
    labels: [
      "a white canvas lace-up sneaker",
      "a brown leather hiking boot",
      "a strappy summer sandal",
      "a glossy patent dress shoe",
      "a wool winter slipper",
    ],
  }),
  Object.freeze({
    id: "mechanical-bike",
    label: "Bicycle Drivetrain vs Scooter",
    presetId: "bicycle-object",
    labels: [
      "a geared mountain bicycle with disc brakes",
      "a motorized Vespa scooter",
      "a kick scooter without pedals",
      "a vintage penny-farthing bicycle",
      "a parked cargo van",
    ],
  }),
  Object.freeze({
    id: "culinary-sushi",
    label: "Sushi Maki vs Nigiri/Salad",
    presetId: "food-sushi",
    labels: [
      "sliced maki sushi rolls wrapped in seaweed",
      "raw sashimi fillets without rice",
      "a pepperoni pizza with melted cheese",
      "a bowl of steamed dumplings",
      "a green garden salad",
    ],
  }),
  Object.freeze({
    id: "surface-wood",
    label: "Peeling Paint Planks vs Brick",
    presetId: "wood-texture",
    labels: [
      "weathered white painted wooden planks",
      "red clay brickwork wall",
      "polished marble countertop",
      "corrugated galvanized metal sheet",
      "woven bamboo basket",
    ],
  }),
]);

// Curated zero-person media/assets/*.jpg photos with exact verbatim creator and license
// matching image-provenance/ledger.json and media/manifest.json.
export const PRESET_IMAGES = Object.freeze([
  Object.freeze({
    id: "dog-outdoor",
    label: "Dog on Grass",
    repoPath: "media/assets/dog-outdoor.jpg",
    alt: "A dog standing on grass with a wire fence in the background",
    width: 1275,
    height: 978,
    creator: "Collins, Tudor Washington, 1898-1970, photographer",
    license: "CC-BY-4.0",
    expectedCategory: "animal or pet",
    defaultLabels: [
      "a dog standing on grass",
      "a cat on a sofa",
      "a pizza on a plate",
      "a mountain bicycle",
      "a cozy bedroom",
    ],
    nearDistractors: ["a wolf", "a fox", "a puppy", "a coyote"],
    farDistractors: ["a pizza", "a bicycle", "a laptop", "a wooden chair"],
    basePair: ["a dog", "a cat"],
  }),
  Object.freeze({
    id: "fashion-sneaker",
    label: "Canvas Sneaker",
    repoPath: "media/assets/fashion-sneaker.jpg",
    alt: "A white 1916 Keds Champion women's sneaker photographed as a museum object",
    width: 960,
    height: 595,
    creator: "Daderot",
    license: "CC0-1.0",
    expectedCategory: "footwear and apparel",
    defaultLabels: [
      "a white canvas sneaker",
      "a brown leather boot",
      "a sports t-shirt",
      "a mountain bicycle",
      "a pizza on a plate",
    ],
    nearDistractors: ["a tennis shoe", "a sandal", "a loafer", "a running shoe"],
    farDistractors: ["a dog", "a valley", "sushi rolls", "a bedroom"],
    basePair: ["a sneaker", "a boot"],
  }),
  Object.freeze({
    id: "bicycle-object",
    label: "Mountain Bike",
    repoPath: "media/assets/bicycle-object.jpg",
    alt: "A mountain bike leaning against a wall in the Port of Mainz, Germany",
    width: 1600,
    height: 1200,
    creator: "Ingolfson",
    license: "Public-Domain",
    expectedCategory: "bicycle and transport",
    defaultLabels: [
      "a mountain bicycle",
      "a motorcycle",
      "a white canvas sneaker",
      "a dog standing on grass",
      "a pizza on a plate",
    ],
    nearDistractors: ["a road bike", "a scooter", "a tricycle", "a motorbike"],
    farDistractors: ["a pizza", "a bedroom", "sushi rolls", "a citrus fruit"],
    basePair: ["a bicycle", "a pizza"],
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
    expectedCategory: "food and dining",
    defaultLabels: [
      "a pizza on a plate",
      "sushi rolls",
      "a vegetable salad",
      "a dog standing on grass",
      "a cozy bedroom",
    ],
    nearDistractors: ["a flatbread", "a cheeseburger", "a pasta dish", "a quiche"],
    farDistractors: ["a mountain", "a sneaker", "a bicycle", "a sofa"],
    basePair: ["a pizza", "a salad"],
  }),
  Object.freeze({
    id: "food-sushi",
    label: "Sushi Rolls",
    repoPath: "media/assets/food-sushi.jpg",
    alt: "Sushi rolls on a plate",
    width: 1024,
    height: 768,
    creator: "Priscila Guimarães",
    license: "CC-BY-SA-2.0",
    expectedCategory: "food and dining",
    defaultLabels: [
      "sushi rolls",
      "a pizza on a plate",
      "a vegetable salad",
      "a dog standing on grass",
      "a mountain valley",
    ],
    nearDistractors: ["sashimi", "maki rolls", "nigiri", "dumplings"],
    farDistractors: ["a bicycle", "a sneaker", "a glass vase", "a bedroom"],
    basePair: ["sushi", "a pizza"],
  }),
  Object.freeze({
    id: "obj-room",
    label: "Bedroom Interior",
    repoPath: "media/assets/obj-room.jpg",
    alt: "A furnished bedroom interior",
    width: 1280,
    height: 854,
    creator: "Sgerbic",
    license: "CC-BY-SA-4.0",
    expectedCategory: "interior room",
    defaultLabels: [
      "a furnished bedroom",
      "a night skyline",
      "a pizza on a plate",
      "a mountain valley",
      "a white canvas sneaker",
    ],
    nearDistractors: ["a living room", "a hotel suite", "a dining room", "a study room"],
    farDistractors: ["a dog", "sushi rolls", "a bicycle", "a citrus fruit"],
    basePair: ["a bedroom", "a skyline"],
  }),
  Object.freeze({
    id: "fruit-still-life",
    label: "Citrus Still Life",
    repoPath: "media/assets/fruit-still-life.jpg",
    alt:
      "Citrus fruits More than 70 percent of all citrus fruits grown in the United States are varieties developed by the ARS citrus breeding program.",
    width: 1600,
    height: 1054,
    creator: "Scott Bauer, USDA",
    license: "Public-Domain",
    expectedCategory: "texture and still life",
    defaultLabels: [
      "citrus fruits and oranges",
      "a pizza on a plate",
      "wooden planks",
      "a glass vase",
      "a mountain valley",
    ],
    nearDistractors: ["grapefruits", "tangerines", "lemons", "peaches"],
    farDistractors: ["a bicycle", "a bedroom", "a sneaker", "a dog"],
    basePair: ["citrus fruits", "a pizza"],
  }),
  Object.freeze({
    id: "wood-texture",
    label: "Painted Planks",
    repoPath: "media/assets/wood-texture.jpg",
    alt: "Texture - white painted planks",
    width: 1225,
    height: 1600,
    creator: "Nikodem Nijaki",
    license: "CC-BY-SA-3.0",
    expectedCategory: "texture and still life",
    defaultLabels: [
      "white painted wooden planks",
      "a brick wall",
      "clear glass",
      "a mountain valley",
      "a sports t-shirt",
    ],
    nearDistractors: ["weathered timber", "wooden fence boards", "bark texture", "plywood"],
    farDistractors: ["sushi rolls", "a bicycle", "a dog", "a bedroom"],
    basePair: ["wooden planks", "glass"],
  }),
  Object.freeze({
    id: "glass-transparency",
    label: "Glass Refraction",
    repoPath: "media/assets/glass-transparency.jpg",
    alt: "Glass transparency and light refraction",
    width: 1600,
    height: 1071,
    creator: "steven powell",
    license: "CC-BY-2.0",
    expectedCategory: "texture and still life",
    defaultLabels: [
      "a clear glass object",
      "white painted wooden planks",
      "a pizza on a plate",
      "a mountain bicycle",
      "a tabby cat",
    ],
    nearDistractors: ["crystal glassware", "a glass bottle", "a water goblet", "an acrylic prism"],
    farDistractors: ["a dog", "a bicycle", "a bedroom", "sushi rolls"],
    basePair: ["glass", "wood"],
  }),
  Object.freeze({
    id: "mountain-landscape",
    label: "Pahalgam Valley",
    repoPath: "media/assets/mountain-landscape.jpg",
    alt: "View of the Pahalgam Valley",
    width: 1600,
    height: 893,
    creator: "KennyOMG",
    license: "CC-BY-SA-3.0",
    expectedCategory: "mountain and nightscape",
    defaultLabels: [
      "a mountain valley",
      "a city skyline at night",
      "a furnished bedroom",
      "a pizza on a plate",
      "a white canvas sneaker",
    ],
    nearDistractors: ["an alpine ridge", "a forested canyon", "a green hillside", "a river gorge"],
    farDistractors: ["a sneaker", "a pizza", "a bedroom", "a t-shirt"],
    basePair: ["mountains", "a city"],
  }),
  Object.freeze({
    id: "night-city",
    label: "Night Skyline",
    repoPath: "media/assets/night-city.jpg",
    alt: "Night city skyline",
    width: 1600,
    height: 800,
    creator: "King of Hearts",
    license: "CC-BY-SA-3.0",
    expectedCategory: "mountain and nightscape",
    defaultLabels: [
      "a city skyline at night",
      "a mountain valley",
      "a furnished bedroom",
      "citrus fruits",
      "a dog standing on grass",
    ],
    nearDistractors: [
      "illuminated skyscrapers",
      "downtown waterfront",
      "urban twilight",
      "harbor lights",
    ],
    farDistractors: ["a sneaker", "sushi rolls", "wooden planks", "a dog"],
    basePair: ["a city at night", "mountains"],
  }),
  Object.freeze({
    id: "obj-cat",
    label: "Indoor Cat",
    repoPath: "media/assets/obj-cat.jpg",
    alt: "An indoor tabby cat",
    width: 1200,
    height: 1600,
    creator: "Smirkybec",
    license: "CC-BY-SA-4.0",
    expectedCategory: "animal or pet",
    defaultLabels: [
      "a domestic cat",
      "a dog standing on grass",
      "a pizza on a plate",
      "a mountain bicycle",
      "a furnished bedroom",
    ],
    nearDistractors: ["a tabby kitten", "a house cat", "a lynx", "a curled pet"],
    farDistractors: ["a bicycle", "a pizza", "a skyline", "glassware"],
    basePair: ["a cat", "a dog"],
  }),
]);

// ── Image Geometry & Validation ──────────────────────────────────────────────

export function validateImageDimensions(width, height) {
  const w = Number(width);
  const h = Number(height);
  if (!Number.isFinite(w) || !Number.isFinite(h) || w <= 0 || h <= 0) {
    return { ok: false, error: `Invalid image dimensions (${width}×${height}).` };
  }
  return { ok: true, width: Math.round(w), height: Math.round(h) };
}

export function computeBoundedDimensions(width, height, maxEdge = 640) {
  const check = validateImageDimensions(width, height);
  if (!check.ok) throw new Error(check.error);
  const maxDim = Math.max(check.width, check.height);
  const scale = maxDim > maxEdge ? maxEdge / maxDim : 1;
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
  const expected = n * 4;
  if (!rgba || rgba.length < expected) {
    throw new Error(`RGBA buffer too short (${rgba?.length ?? 0} < ${expected}).`);
  }
  const rgb = new Uint8ClampedArray(n * 3);
  for (let i = 0, j = 0; i < expected; i += 4, j += 3) {
    const a = rgba[i + 3] / 255;
    const inv = 1 - a;
    rgb[j] = Math.round(rgba[i] * a + 255 * inv);
    rgb[j + 1] = Math.round(rgba[i + 1] * a + 255 * inv);
    rgb[j + 2] = Math.round(rgba[i + 2] * a + 255 * inv);
  }
  return rgb;
}

// ── Math, Softmax, Temperature Calibration & Cosine Matrix ───────────────────

export function countNonFiniteValues(values) {
  if (!values) return 0;
  let count = 0;
  for (let i = 0; i < values.length; i++) {
    if (!Number.isFinite(Number(values[i]))) count += 1;
  }
  return count;
}

export function softmax(logits) {
  if (!Array.isArray(logits) || logits.length === 0) return [];
  const clean = logits.map((v) => (Number.isFinite(Number(v)) ? Number(v) : -1e9));
  const max = Math.max(...clean);
  const exps = clean.map((v) => Math.exp(v - max));
  const sum = exps.reduce((a, b) => a + b, 0);
  if (!Number.isFinite(sum) || sum <= 0) {
    return clean.map(() => 1 / clean.length);
  }
  return exps.map((e) => e / sum);
}

/** Compute softmax from raw cosine similarities scaled by `scale` (or T = 1/scale). */
export function softmaxFromCosines(cosines, scale = 1.0) {
  if (!Array.isArray(cosines) || cosines.length === 0) return [];
  const s = Number.isFinite(Number(scale)) ? Number(scale) : 1.0;
  return softmax(cosines.map((c) => (Number.isFinite(Number(c)) ? Number(c) * s : -1e9)));
}

export function l2Norm(vec) {
  if (!vec || !vec.length) return 0;
  let sum = 0;
  for (let i = 0; i < vec.length; i++) {
    const v = Number(vec[i]);
    if (!Number.isFinite(v)) return Number.NaN;
    sum += v * v;
  }
  return Math.sqrt(sum);
}

export function cosineSimilarity(a, b) {
  if (!a || !b || a.length !== b.length || a.length === 0) return Number.NaN;
  let dot = 0;
  let na = 0;
  let nb = 0;
  for (let i = 0; i < a.length; i++) {
    const va = Number(a[i]);
    const vb = Number(b[i]);
    if (!Number.isFinite(va) || !Number.isFinite(vb)) return Number.NaN;
    dot += va * vb;
    na += va * va;
    nb += vb * vb;
  }
  const denom = Math.sqrt(na) * Math.sqrt(nb);
  if (!Number.isFinite(denom) || denom <= 0) return 0;
  return dot / denom;
}

/** Build N×N pairwise cosine similarity matrix between unit-normalized text embeddings. */
export function buildPairwiseCosineMatrix(vectors, labels = []) {
  if (!Array.isArray(vectors) || vectors.length === 0) return null;
  const n = vectors.length;
  const matrix = Array.from({ length: n }, () => new Array(n).fill(0));
  for (let i = 0; i < n; i++) {
    for (let j = i; j < n; j++) {
      const sim = i === j ? 1 : cosineSimilarity(vectors[i], vectors[j]);
      const val = Number.isFinite(sim) ? sim : 0;
      matrix[i][j] = val;
      matrix[j][i] = val;
    }
  }
  return {
    labels: labels.slice(0, n),
    matrix,
  };
}

export function fitLogitScale(cosines, logits) {
  if (!Array.isArray(cosines) || !Array.isArray(logits) || cosines.length < 2) return null;
  const pairs = [];
  for (let i = 0; i < Math.min(cosines.length, logits.length); i++) {
    const c = Number(cosines[i]);
    const l = Number(logits[i]);
    if (Number.isFinite(c) && Number.isFinite(l)) pairs.push([c, l]);
  }
  if (pairs.length < 2) return null;
  const mx = pairs.reduce((s, p) => s + p[0], 0) / pairs.length;
  const my = pairs.reduce((s, p) => s + p[1], 0) / pairs.length;
  let sxx = 0;
  let sxy = 0;
  for (const [c, l] of pairs) {
    sxx += (c - mx) * (c - mx);
    sxy += (c - mx) * (l - my);
  }
  if (sxx < 1e-10) return null;
  const scale = sxy / sxx;
  const bias = my - scale * mx;
  return { scale, bias };
}

export function computeEntropyMetrics(scores) {
  if (!Array.isArray(scores) || scores.length === 0) {
    return { entropyBits: 0, maxEntropyBits: 0, effectiveChoices: 0, top1Margin: 0 };
  }
  const sorted = scores.map((s) => Math.max(0, Number(s) || 0)).sort((a, b) => b - a);
  let entropyBits = 0;
  for (const p of sorted) {
    if (p > 1e-12) entropyBits -= p * Math.log2(p);
  }
  const maxEntropyBits = scores.length > 1 ? Math.log2(scores.length) : 0;
  const effectiveChoices = 2 ** entropyBits;
  const top1Margin = sorted.length >= 2 ? sorted[0] - sorted[1] : sorted[0];
  return { entropyBits, maxEntropyBits, effectiveChoices, top1Margin };
}

export function analyzeZeroShotResult({
  labels = [],
  prompts = null,
  logits = null,
  scores = null,
  cosines = null,
  pairwiseMatrix = null,
  embedNanCount = null,
  nanCount = null,
  ms = 0,
  device = DEVICE,
  dtype = DTYPE,
  sizeMB = Q8_SIZE_MB,
  template = "a photo of {}",
  imageEmbedDim = PROJECTION_DIM,
  tokenLength = 0,
} = {}) {
  const cleanLabels = labels.map((l) => String(l ?? "").trim()).filter(Boolean);
  const wrappedPrompts = Array.isArray(prompts) && prompts.length === cleanLabels.length
    ? prompts.map(String)
    : cleanLabels.map((l) => applyPromptTemplate(l, template));

  const computedScores = Array.isArray(scores) && scores.length === cleanLabels.length
    ? scores.map((v) => (Number.isFinite(Number(v)) ? Number(v) : 0))
    : Array.isArray(logits) && logits.length === cleanLabels.length
    ? softmax(logits)
    : cleanLabels.map(() => 0);

  const nonFiniteCount = nanCount != null ? Number(nanCount) : (Number(embedNanCount) || 0) +
    countNonFiniteValues(logits) +
    countNonFiniteValues(cosines);

  const items = cleanLabels.map((label, i) => ({
    index: i,
    label,
    prompt: wrappedPrompts[i],
    score: computedScores[i] ?? 0,
    logit: Array.isArray(logits) && Number.isFinite(Number(logits[i])) ? Number(logits[i]) : null,
    cosine: Array.isArray(cosines) && Number.isFinite(Number(cosines[i]))
      ? Number(cosines[i])
      : null,
  }));

  const ranked = [...items].sort((a, b) => b.score - a.score);
  const entropy = computeEntropyMetrics(ranked.map((r) => r.score));
  const scaleFit = Array.isArray(cosines) && Array.isArray(logits)
    ? fitLogitScale(cosines, logits)
    : null;

  return {
    items,
    ranked,
    entropy,
    scaleFit,
    pairwiseMatrix,
    nanCount: nonFiniteCount,
    ms: Math.round(Number(ms) || 0),
    device,
    dtype,
    sizeMB,
    imageEmbedDim,
    tokenLength,
  };
}

/** Compare T=1.0 raw cosine softmax vs T=0.05 (scale=20) vs CLIP learned logit_scale (~100). */
export function computeTemperatureLadder(items = [], learnedScale = LOGIT_SCALE_TRAINED) {
  const valid = items.filter((it) => Number.isFinite(it.cosine));
  if (!valid.length) return [];
  const labels = valid.map((it) => it.label);
  const cosines = valid.map((it) => it.cosine);
  const regimes = [
    { id: "raw-t1", label: "Raw cosine (T = 1.00, scale 1×)", scale: 1.0, temp: 1.0 },
    { id: "mid-t05", label: "Warm temp (T = 0.05, scale 20×)", scale: 20.0, temp: 0.05 },
    {
      id: "clip-learned",
      label: `CLIP logit_scale (T = ${(1 / learnedScale).toFixed(4)}, scale ${
        learnedScale.toFixed(1)
      }×)`,
      scale: learnedScale,
      temp: 1 / learnedScale,
    },
  ];
  return regimes.map((r) => {
    const probs = softmaxFromCosines(cosines, r.scale);
    const ranked = labels
      .map((label, idx) => ({ label, score: probs[idx], cosine: cosines[idx] }))
      .sort((a, b) => b.score - a.score);
    const ent = computeEntropyMetrics(probs);
    return {
      ...r,
      top1: ranked[0]?.label ?? "–",
      top1Score: ranked[0]?.score ?? 0,
      margin: ent.top1Margin,
      entropyBits: ent.entropyBits,
      ranked,
    };
  });
}

export function comparePromptTemplateRuns(runs = []) {
  if (!Array.isArray(runs) || runs.length === 0) {
    return {
      consensusLabel: null,
      agreementRate: 0,
      bestMarginTemplate: null,
      totalNan: 0,
      rows: [],
    };
  }
  const counts = new Map();
  let bestMargin = -1;
  let bestMarginTemplate = null;
  let totalNan = 0;

  const rows = runs.map((r) => {
    const top1 = r.ranked?.[0];
    const topLabel = top1?.label ?? "";
    counts.set(topLabel, (counts.get(topLabel) || 0) + 1);
    const margin = r.entropy?.top1Margin ?? 0;
    if (margin > bestMargin) {
      bestMargin = margin;
      bestMarginTemplate = r.template;
    }
    totalNan += r.nanCount || 0;
    return {
      templateId: r.templateId,
      template: r.template,
      topLabel,
      topScore: top1?.score ?? 0,
      margin,
      topCosine: top1?.cosine ?? null,
      entropyBits: r.entropy?.entropyBits ?? 0,
      ms: r.ms ?? 0,
      nanCount: r.nanCount ?? 0,
    };
  });

  let consensusLabel = null;
  let maxVotes = 0;
  for (const [label, votes] of counts.entries()) {
    if (votes > maxVotes) {
      maxVotes = votes;
      consensusLabel = label;
    }
  }
  const agreementRate = runs.length ? maxVotes / runs.length : 0;
  return { consensusLabel, agreementRate, bestMarginTemplate, totalNan, rows };
}

/** Compare CLIP ViT-Large/14 against sibling CLIP ViT-Base/16 on the exact same image & labels. */
export function compareSiblingModels(largeRes, baseRes) {
  if (!largeRes?.ranked?.length || !baseRes?.ranked?.length) return null;
  const largeTop = largeRes.ranked[0];
  const baseTop = baseRes.ranked[0];
  const largeMargin = largeRes.entropy?.top1Margin ?? 0;
  const baseMargin = baseRes.entropy?.top1Margin ?? 0;
  const marginDelta = largeMargin - baseMargin;
  const agrees = largeTop.label === baseTop.label;
  const largeBaseCos = largeTop.cosine;
  const baseMatch = baseRes.items?.find((x) => x.label === largeTop.label);
  const cosineDelta = largeBaseCos != null && baseMatch?.cosine != null
    ? largeBaseCos - baseMatch.cosine
    : null;
  const speedRatio = baseRes.ms > 0 ? largeRes.ms / baseRes.ms : null;

  const perLabel = largeRes.ranked.map((item) => {
    const bItem = baseRes.items?.find((x) => x.label === item.label) || null;
    return {
      label: item.label,
      largeScore: item.score,
      baseScore: bItem?.score ?? 0,
      scoreDelta: item.score - (bItem?.score ?? 0),
      largeCosine: item.cosine,
      baseCosine: bItem?.cosine ?? null,
    };
  });

  return {
    largeTop1: largeTop.label,
    largeScore: largeTop.score,
    largeMargin,
    largeMs: largeRes.ms,
    baseTop1: baseTop.label,
    baseScore: baseTop.score,
    baseMargin,
    baseMs: baseRes.ms,
    marginDelta,
    agrees,
    cosineDelta,
    speedRatio,
    perLabel,
  };
}

export function evaluatePerturbationDelta(baselineRanked = [], perturbedRanked = []) {
  const baseTop = baselineRanked[0] || { label: "–", score: 0 };
  const pertTop = perturbedRanked[0] || { label: "–", score: 0 };
  const baseMap = new Map(baselineRanked.map((r) => [r.label, r.score]));
  const pertMap = new Map(perturbedRanked.map((r) => [r.label, r.score]));
  const targetScoreInPert = pertMap.get(baseTop.label) ?? 0;
  const targetScoreDelta = targetScoreInPert - baseTop.score;

  let l1 = 0;
  const allLabels = new Set([...baseMap.keys(), ...pertMap.keys()]);
  for (const label of allLabels) {
    l1 += Math.abs((baseMap.get(label) ?? 0) - (pertMap.get(label) ?? 0));
  }

  return {
    baselineTop1: baseTop.label,
    baselineTop1Score: baseTop.score,
    perturbedTop1: pertTop.label,
    perturbedTop1Score: pertTop.score,
    top1Flipped: baseTop.label !== pertTop.label,
    targetScoreDelta,
    l1Shift: l1 / 2,
  };
}

export function aggregateAlbumTriage(items = [], lowMarginFloor = 0.15) {
  const done = items.filter((it) => it.status === "done" && it.result?.ranked?.length);
  const categoryCounts = new Map();
  let latencySum = 0;
  let entropySum = 0;
  let lowMarginCount = 0;

  for (const it of done) {
    const top1 = it.result.ranked[0];
    const cat = top1.label;
    categoryCounts.set(cat, (categoryCounts.get(cat) || 0) + 1);
    latencySum += it.result.ms || 0;
    entropySum += it.result.entropy?.entropyBits || 0;
    if ((it.result.entropy?.top1Margin ?? 1) < lowMarginFloor) {
      lowMarginCount += 1;
    }
  }

  const categories = [...categoryCounts.entries()]
    .map(([label, count]) => ({ label, count }))
    .sort((a, b) => b.count - a.count || a.label.localeCompare(b.label));

  return {
    totalItems: items.length,
    taggedCount: done.length,
    meanLatencyMs: done.length ? Math.round(latencySum / done.length) : 0,
    meanEntropyBits: done.length ? entropySum / done.length : 0,
    lowMarginCount,
    categories,
  };
}

// ── OWASP Formula-Safe CSV, Markdown & Provenance-Stamped JSON Exports ────────

export function escapeCsvCell(value) {
  let s = String(value ?? "");
  if (/^[\s\u0000-\u001f]*[=+\-@\t\r]/.test(s)) {
    s = "'" + s;
  }
  if (/[",\r\n]/.test(s)) {
    return `"${s.replace(/"/g, '""')}"`;
  }
  return s;
}

export function formatExportCsv(rows = [], columns = []) {
  const cols = columns.length ? columns : rows.length ? Object.keys(rows[0]) : [];
  if (!cols.length) return "";
  const lines = [cols.map(escapeCsvCell).join(",")];
  for (const row of rows) {
    lines.push(cols.map((c) => escapeCsvCell(row?.[c] ?? "")).join(","));
  }
  return lines.join("\r\n") + "\r\n";
}

export function formatExportMarkdown(
  rows = [],
  { title = "CLIP ViT-Large/14 Album Report", taxonomy = [] } = {},
) {
  const lines = [
    `# ${title}`,
    "",
    `- Upstream checkpoint: \`${UPSTREAM_MODEL}\` (${LICENSE_NAME})`,
    `- ONNX repo: \`${ONNX_REPO}\` (${DTYPE} ${DEVICE}, ${PROJECTION_DIM}-d, ${PATCH_SIZE}×${PATCH_SIZE}px patches)`,
    `- Exported at: ${new Date().toISOString()}`,
  ];
  if (taxonomy.length) {
    lines.push(`- Taxonomy: ${taxonomy.map((t) => `\`${t}\``).join(", ")}`);
  }
  lines.push(
    "",
    "| Photo | Category | Confidence | Margin | Runner-up | Latency |",
    "| --- | --- | ---: | ---: | --- | ---: |",
  );
  for (const r of rows) {
    const escMd = (s) => String(s ?? "").replace(/\|/g, "\\|").replace(/[\r\n]+/g, " ");
    lines.push(
      `| ${escMd(r.photo)} | ${escMd(r.category)} | ${
        (Number(r.confidence || 0) * 100).toFixed(1)
      }% | ${(Number(r.margin || 0) * 100).toFixed(1)}% | ${escMd(r.runnerUp)} | ${r.ms ?? 0} ms |`,
    );
  }
  return lines.join("\n") + "\n";
}

export function formatExportJson(payload = {}) {
  return JSON.stringify(
    {
      schemaVersion: 1,
      slug: SLUG,
      upstreamModel: UPSTREAM_MODEL,
      onnxRepo: ONNX_REPO,
      task: TASK,
      license: LICENSE_NAME,
      device: DEVICE,
      dtype: DTYPE,
      projectionDim: PROJECTION_DIM,
      patchSize: PATCH_SIZE,
      exportedAt: new Date().toISOString(),
      ...payload,
    },
    null,
    2,
  );
}
