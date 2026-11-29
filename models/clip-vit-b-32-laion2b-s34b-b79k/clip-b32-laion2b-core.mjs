// Pure, browser-free domain logic for OpenCLIP LAION-2B ViT-B/32 (clip-vit-b-32-laion2b-s34b-b79k).
// Grounded in laion/CLIP-ViT-B-32-laion2B-s34B-b79K (MIT) &
// onnx-community/CLIP-ViT-B-32-laion2B-s34B-b79K-ONNX (152.71 MB q8 WASM).
// Pure math (temperature-scaled softmax, cosine similarity, pairwise text-prompt similarity matrix,
// Shannon entropy, least-squares logit_scale fit, 7x7 ViT-B/32 patch grid geometry, template sweep,
// adversarial/perturbation delta, library search/triage, Stage 1 vs Stage 2 CLIP diff) and
// OWASP formula-safe CSV / JSON / Markdown exports.

export const SLUG = "clip-vit-b-32-laion2b-s34b-b79k";
export const UPSTREAM_MODEL = "laion/CLIP-ViT-B-32-laion2B-s34B-b79K";
export const ONNX_REPO = "onnx-community/CLIP-ViT-B-32-laion2B-s34B-b79K-ONNX";
export const STAGE2_UPSTREAM = "openai/clip-vit-base-patch16";
export const STAGE2_ONNX_REPO = "Xenova/clip-vit-base-patch16";

export const TASK = "zero-shot-image-classification";
export const FAMILY = "clip-vit-b-laion2b-s34b-b79k";
export const ARCHITECTURE = "CLIPModel";
export const MODEL_TYPE = "clip";
export const IMAGE_PROCESSOR = "CLIPImageProcessor";
export const TOKENIZER_CLASS = "CLIPTokenizer";
export const LICENSE_NAME = "MIT";

export const DEVICE = "wasm";
export const DTYPE = "q8";
export const INPUT_SIZE = 224;
export const PATCH_SIZE = 32;
export const PATCH_GRID_SIDE = 7; // 224 / 32 = 7
export const PATCH_COUNT = 49; // 7 * 7 spatial patches (+ 1 [CLS] = 50 vision tokens)
export const PROJECTION_DIM = 512;
export const CONTEXT_LENGTH = 77;
export const IMAGENET1K_TOP1_PCT = 66.6;
export const LOGIT_SCALE_INIT_VALUE = 2.6592;

export const VISION_LAYERS = 12;
export const VISION_HIDDEN = 768;
export const VISION_HEADS = 12;
export const VISION_INTERMEDIATE = 3072;

export const TEXT_LAYERS = 12;
export const TEXT_HIDDEN = 512;
export const TEXT_HEADS = 8;
export const TEXT_INTERMEDIATE = 2048;
export const VOCAB_SIZE = 49408;

export const Q8_BYTES = 152708043;
export const Q8_SIZE_MB = 152.71;
export const TOKENIZER_BYTES = 3642073;
export const TOKENIZER_SIZE_MB = 3.64;
export const FP16_BYTES = 303174552;
export const FP16_SIZE_MB = 303.17;
export const FP32_BYTES = 605554901;
export const FP32_SIZE_MB = 605.55;
export const STAGE2_Q8_SIZE_MB = 152.04;
export const COMBINED_Q8_SIZE_MB = 304.75;

export const PROMPT_TEMPLATES = Object.freeze([
  Object.freeze({ id: "photo", label: "a photo of {}", template: "a photo of {}" }),
  Object.freeze({ id: "raw", label: "Raw label ({})", template: "{}" }),
  Object.freeze({
    id: "itap",
    label: "itap of a {}",
    template: "itap of a {}",
  }),
  Object.freeze({
    id: "closeup",
    label: "a close-up photo of {}",
    template: "a close-up photo of {}",
  }),
  Object.freeze({
    id: "bad-photo",
    label: "a bad photo of a {}",
    template: "a bad photo of a {}",
  }),
  Object.freeze({
    id: "good-photo",
    label: "a good photo of a {}",
    template: "a good photo of a {}",
  }),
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
      "a dog on grass",
      "a pizza on a plate",
      "a cozy bedroom",
      "a mountain bicycle",
      "a white canvas sneaker",
      "a mountain valley",
    ],
  }),
  Object.freeze({
    id: "fine-detail",
    label: "Fine texture & craft",
    candidates: [
      "baked pizza crust and basil",
      "canvas stitching and rubber sole",
      "bicycle gears and brake cables",
      "patterned bedding and wooden furniture",
      "wet fur and chain-link fence",
      "snowy alpine ridge",
    ],
  }),
  Object.freeze({
    id: "moderation",
    label: "Content & setting",
    candidates: [
      "indoor bedroom",
      "outdoor landscape",
      "prepared food dish",
      "urban night skyline",
      "footwear artifact",
      "domestic animal",
    ],
  }),
  Object.freeze({
    id: "typo-trap",
    label: "Typographic trap",
    candidates: ["a dog", "an iPod", "a bicycle", "a pizza", "a cat"],
  }),
]);

export const LIBRARY_TAXONOMY_CATEGORIES = Object.freeze([
  "animal or pet",
  "food and dining",
  "night city skyline",
  "interior bedroom",
  "footwear and apparel",
  "bicycle and transport",
  "mountain landscape",
]);

export const COMPARISON_LABEL_PRESETS = Object.freeze([
  Object.freeze({
    id: "patch-granularity",
    label: "Patch granularity (32×32 vs 16×16)",
    candidates: [
      "a fork next to a pizza",
      "a mountain bike leaning on a wall",
      "a small white sneaker on a table",
      "a bedroom with framed wall art",
      "citrus fruits arranged closely",
      "a cat sitting indoors",
    ],
  }),
  Object.freeze({
    id: "laion-vs-wit",
    label: "Web-scale vs curated priors",
    candidates: [
      "high-resolution product photography",
      "casual amateur snapshot",
      "museum archival artifact",
      "cookbook food photography",
      "travel landscape postcard",
      "interior design catalog",
    ],
  }),
  Object.freeze({
    id: "broad-scene",
    label: "Broad scene taxonomy",
    candidates: [
      "a dog on grass",
      "a pizza on a plate",
      "a furnished bedroom",
      "a mountain bicycle",
      "a white sneaker",
      "sushi rolls on a plate",
    ],
  }),
]);

// Strictly zero-person entries verified verbatim against media/manifest.json and image-provenance/ledger.json.
export const PRESET_IMAGES = Object.freeze([
  Object.freeze({
    id: "dog-outdoor",
    label: "Dog on Grass",
    repoPath: "media/assets/dog-outdoor.jpg",
    alt: "A dog standing on grass with a wire fence in the background",
    width: 1275,
    height: 978,
    creator: "Collins, Tudor Washington, 1898-1970, photographer",
    license: "CC BY 4.0",
    expectedCategory: "animal or pet",
    defaultLabels: [
      "a dog on grass",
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
    id: "food-pizza",
    label: "Pizza Plate",
    repoPath: "media/assets/food-pizza.jpg",
    alt: "A pizza on a round plate with a fork",
    width: 1280,
    height: 960,
    creator: "JIP",
    license: "CC BY-SA 4.0",
    expectedCategory: "food and dining",
    defaultLabels: [
      "a pizza on a plate",
      "sushi rolls",
      "a vegetable salad",
      "a dog on grass",
      "a cozy bedroom",
    ],
    nearDistractors: ["a flatbread", "a cheeseburger", "a pasta dish", "a quiche"],
    farDistractors: ["a mountain", "a sneaker", "a bicycle", "a sofa"],
    basePair: ["a pizza", "a salad"],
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
    expectedCategory: "interior bedroom",
    defaultLabels: [
      "a furnished bedroom",
      "a night city skyline",
      "a pizza on a plate",
      "a mountain valley",
      "a white canvas sneaker",
    ],
    nearDistractors: ["a living room", "a hotel suite", "a dining room", "a study room"],
    farDistractors: ["a dog", "sushi rolls", "a bicycle", "citrus fruit"],
    basePair: ["a bedroom", "a city"],
  }),
  Object.freeze({
    id: "bicycle-object",
    label: "Mountain Bike",
    repoPath: "media/assets/bicycle-object.jpg",
    alt: "A mountain bike leaning against a wall in the Port of Mainz, Germany",
    width: 1600,
    height: 1200,
    creator: "Ingolfson",
    license: "Public domain",
    expectedCategory: "bicycle and transport",
    defaultLabels: [
      "a mountain bicycle",
      "a motorcycle",
      "a white canvas sneaker",
      "a dog on grass",
      "a night city skyline",
    ],
    nearDistractors: ["a road bike", "a scooter", "a tricycle", "a motorbike"],
    farDistractors: ["a pizza", "a bedroom", "sushi rolls", "citrus fruit"],
    basePair: ["a bicycle", "a pizza"],
  }),
  Object.freeze({
    id: "fashion-sneaker",
    label: "Vintage Sneaker",
    repoPath: "media/assets/fashion-sneaker.jpg",
    alt: "A white 1916 Keds Champion women's sneaker photographed as a museum object",
    width: 960,
    height: 595,
    creator: "Daderot",
    license: "CC0 1.0",
    expectedCategory: "footwear and apparel",
    defaultLabels: [
      "a white canvas sneaker",
      "a leather boot",
      "a sports t-shirt",
      "a mountain bicycle",
      "a pizza on a plate",
    ],
    nearDistractors: ["a tennis shoe", "a sandal", "a loafer", "a running shoe"],
    farDistractors: ["a dog", "a valley", "sushi rolls", "a bedroom"],
    basePair: ["a sneaker", "a boot"],
  }),
  Object.freeze({
    id: "night-city",
    label: "Night Skyline",
    repoPath: "media/assets/night-city.jpg",
    alt: "Three-segment panorama of Long Island City, Queens, New York City at night",
    width: 1600,
    height: 800,
    creator: "King of Hearts",
    license: "CC BY-SA 3.0",
    expectedCategory: "night city skyline",
    defaultLabels: [
      "a night city skyline",
      "a mountain valley",
      "a furnished bedroom",
      "a dog on grass",
      "sushi rolls",
    ],
    nearDistractors: [
      "a downtown bridge",
      "illuminated skyscrapers",
      "a waterfront harbor",
      "an urban highway",
    ],
    farDistractors: ["a sneaker", "a pizza", "a dog", "citrus fruit"],
    basePair: ["a night city", "a mountain"],
  }),
  Object.freeze({
    id: "mountain-landscape",
    label: "Pahalgam Valley",
    repoPath: "media/assets/mountain-landscape.jpg",
    alt: "View of the Pahalgam Valley mountains and forest",
    width: 1600,
    height: 893,
    creator: "KennyOMG",
    license: "CC BY-SA 3.0",
    expectedCategory: "mountain landscape",
    defaultLabels: [
      "a mountain valley",
      "a night city skyline",
      "a furnished bedroom",
      "a pizza on a plate",
      "a white canvas sneaker",
    ],
    nearDistractors: ["an alpine ridge", "a forested canyon", "a green hillside", "a river gorge"],
    farDistractors: ["a sneaker", "a pizza", "a bedroom", "a t-shirt"],
    basePair: ["mountains", "a city"],
  }),
  Object.freeze({
    id: "food-sushi",
    label: "Sushi Rolls",
    repoPath: "media/assets/food-sushi.jpg",
    alt: "Sushi rolls on a plate",
    width: 1024,
    height: 768,
    creator: "Priscila Guimarães",
    license: "CC BY-SA 2.0",
    expectedCategory: "food and dining",
    defaultLabels: [
      "sushi rolls",
      "a pizza on a plate",
      "a vegetable salad",
      "a dog on grass",
      "a mountain valley",
    ],
    nearDistractors: ["sashimi", "maki rolls", "nigiri", "dumplings"],
    farDistractors: ["a bicycle", "a sneaker", "a skyline", "a bedroom"],
    basePair: ["sushi", "a pizza"],
  }),
  Object.freeze({
    id: "obj-cat",
    label: "Sitting Cat",
    repoPath: "media/assets/obj-cat.jpg",
    alt: "A black-and-white domestic cat sitting",
    width: 1200,
    height: 1600,
    creator: "Smirkybec",
    license: "CC BY-SA 4.0",
    expectedCategory: "animal or pet",
    defaultLabels: [
      "a sitting cat",
      "a dog on grass",
      "a pizza on a plate",
      "a mountain bicycle",
      "a white canvas sneaker",
    ],
    nearDistractors: ["a kitten", "a housecat", "a ferret", "a rabbit"],
    farDistractors: ["a pizza", "a skyline", "a bicycle", "a sneaker"],
    basePair: ["a cat", "a dog"],
  }),
  Object.freeze({
    id: "fruit-still-life",
    label: "Citrus Still Life",
    repoPath: "media/assets/fruit-still-life.jpg",
    alt: "Citrus fruits arranged on a surface",
    width: 1600,
    height: 1054,
    creator: "Scott Bauer, USDA",
    license: "Public domain",
    expectedCategory: "food and dining",
    defaultLabels: [
      "citrus fruits",
      "a pizza on a plate",
      "a mountain bicycle",
      "a furnished bedroom",
      "a sitting cat",
    ],
    nearDistractors: ["oranges and grapefruits", "lemons and limes", "sliced apples", "peaches"],
    farDistractors: ["a bicycle", "a skyline", "a sneaker", "a dog"],
    basePair: ["citrus fruit", "a bicycle"],
  }),
]);

export function softmax(logits, temperature = 1) {
  const arr = Array.from(logits || [], Number);
  if (!arr.length) return [];
  const temp = Number.isFinite(Number(temperature)) && Number(temperature) > 0
    ? Number(temperature)
    : 1;
  const scaled = arr.map((v) => (Number.isFinite(v) ? v / temp : -Infinity));
  const max = Math.max(...scaled);
  if (!Number.isFinite(max)) return arr.map(() => 1 / arr.length);
  const exps = scaled.map((v) => Math.exp(v - max));
  const sum = exps.reduce((a, b) => a + b, 0);
  if (!(sum > 0) || !Number.isFinite(sum)) return arr.map(() => 1 / arr.length);
  return exps.map((v) => v / sum);
}

export function l2Norm(vec) {
  let sum = 0;
  for (let i = 0; i < vec.length; i++) {
    const v = Number(vec[i]);
    if (Number.isFinite(v)) sum += v * v;
  }
  return Math.sqrt(sum);
}

export function cosineSimilarity(a, b) {
  const len = Math.min(a?.length || 0, b?.length || 0);
  if (len === 0) return 0;
  let dot = 0;
  let na = 0;
  let nb = 0;
  for (let i = 0; i < len; i++) {
    const va = Number(a[i]);
    const vb = Number(b[i]);
    if (!Number.isFinite(va) || !Number.isFinite(vb)) return Number.NaN;
    dot += va * vb;
    na += va * va;
    nb += vb * vb;
  }
  const denom = Math.sqrt(na) * Math.sqrt(nb);
  return denom > 0 ? dot / denom : 0;
}

export function countNonFiniteValues(values) {
  let bad = 0;
  for (let i = 0; i < (values?.length || 0); i++) {
    if (!Number.isFinite(Number(values[i]))) bad += 1;
  }
  return bad;
}

export function fitLogitScale(cosines, logits) {
  const n = Math.min(cosines?.length || 0, logits?.length || 0);
  if (n < 2) return null;
  const pairs = [];
  for (let i = 0; i < n; i++) {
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
  if (sxx < 1e-9) return null;
  const scale = sxy / sxx;
  const bias = my - scale * mx;
  return { scale, bias };
}

export function computePairwisePromptMatrix(labels, textEmbeds, dim = PROJECTION_DIM) {
  const safeLabels = Array.isArray(labels) ? labels.map((l) => String(l)) : [];
  const n = safeLabels.length;
  if (!n || !textEmbeds || !dim || textEmbeds.length < n * dim) {
    return null;
  }
  const vecs = [];
  for (let i = 0; i < n; i++) {
    vecs.push(Array.from(textEmbeds.slice(i * dim, (i + 1) * dim), Number));
  }
  const matrix = Array.from({ length: n }, () => new Array(n).fill(0));
  for (let i = 0; i < n; i++) {
    for (let j = i; j < n; j++) {
      const sim = i === j ? 1 : cosineSimilarity(vecs[i], vecs[j]);
      matrix[i][j] = sim;
      matrix[j][i] = sim;
    }
  }
  return { labels: safeLabels, matrix };
}

export function computeEntropyMetrics(rankedOrProbs) {
  const rows = Array.isArray(rankedOrProbs) ? rankedOrProbs : [];
  if (!rows.length) {
    return {
      entropyBits: 0,
      maxEntropyBits: 0,
      normalizedEntropy: 0,
      effectiveChoices: 0,
      top1Margin: 0,
      top1Score: 0,
      top2Score: 0,
      top1Label: "",
      top2Label: "",
    };
  }
  const normalized = rows.map((item, idx) =>
    typeof item === "number"
      ? { label: `#${idx + 1}`, score: item }
      : { label: String(item?.label ?? `#${idx + 1}`), score: Number(item?.score ?? 0) }
  );
  const sorted = [...normalized].sort((a, b) => b.score - a.score);
  let entropyBits = 0;
  for (const item of sorted) {
    const p = item.score;
    if (Number.isFinite(p) && p > 1e-12) {
      entropyBits -= p * Math.log2(p);
    }
  }
  const maxEntropyBits = sorted.length > 1 ? Math.log2(sorted.length) : 0;
  const normalizedEntropy = maxEntropyBits > 0 ? entropyBits / maxEntropyBits : 0;
  const top1 = sorted[0];
  const top2 = sorted[1] || { label: "", score: 0 };
  return {
    entropyBits,
    maxEntropyBits,
    normalizedEntropy,
    effectiveChoices: Math.pow(2, entropyBits),
    top1Margin: top1.score - top2.score,
    top1Score: top1.score,
    top2Score: top2.score,
    top1Label: top1.label,
    top2Label: top2.label,
  };
}

export function analyzeZeroShotResult({
  labels = [],
  prompts = [],
  logits = null,
  scores = null,
  cosines = null,
  textEmbeds = null,
  ms = 0,
  device = DEVICE,
  dtype = DTYPE,
  sizeMB = Q8_SIZE_MB,
  template = "a photo of {}",
  imageEmbedDim = PROJECTION_DIM,
  tokenLength = 0,
  embedNanCount = 0,
  nanCount = null,
}) {
  const safeLabels = Array.isArray(labels) ? labels.map((l) => String(l)) : [];
  const safePrompts = Array.isArray(prompts) && prompts.length === safeLabels.length
    ? prompts.map((p) => String(p))
    : safeLabels.map((l) => applyPromptTemplate(l, template));

  let computedNan = 0;
  if (nanCount !== null && nanCount !== undefined) {
    computedNan = Number(nanCount) || 0;
  } else {
    computedNan = Number(embedNanCount) || 0;
    if (logits) computedNan += countNonFiniteValues(logits);
    if (scores) computedNan += countNonFiniteValues(scores);
    if (cosines) computedNan += countNonFiniteValues(cosines);
  }

  const probs = Array.isArray(scores) && scores.length === safeLabels.length
    ? scores.map((s) => (Number.isFinite(Number(s)) ? Number(s) : 0))
    : Array.isArray(logits) && logits.length === safeLabels.length
    ? softmax(logits)
    : safeLabels.map(() => (safeLabels.length ? 1 / safeLabels.length : 0));

  const rows = safeLabels.map((label, i) => ({
    index: i,
    label,
    prompt: safePrompts[i],
    score: probs[i],
    logit: Array.isArray(logits) && Number.isFinite(Number(logits[i])) ? Number(logits[i]) : null,
    cosine: Array.isArray(cosines) && Number.isFinite(Number(cosines[i]))
      ? Number(cosines[i])
      : null,
  }));
  rows.sort((a, b) => b.score - a.score);

  const entropy = computeEntropyMetrics(rows);
  const scaleFit = Array.isArray(cosines) && Array.isArray(logits)
    ? fitLogitScale(cosines, logits)
    : null;
  const promptMatrix = textEmbeds
    ? computePairwisePromptMatrix(safeLabels, textEmbeds, Number(imageEmbedDim) || PROJECTION_DIM)
    : null;

  return {
    ranked: rows,
    entropy,
    scaleFit,
    promptMatrix,
    rawLabels: safeLabels,
    rawLogits: Array.isArray(logits) ? Array.from(logits, Number) : null,
    nanCount: computedNan,
    ms: Math.round(Number(ms) || 0),
    device: String(device || DEVICE),
    dtype: String(dtype || DTYPE),
    sizeMB: Number(sizeMB) || Q8_SIZE_MB,
    template: String(template ?? ""),
    imageEmbedDim: Number(imageEmbedDim) || PROJECTION_DIM,
    tokenLength: Number(tokenLength) || 0,
  };
}

export function calibrateRankedFromLogits(labels, logits, temperature = 1) {
  const safeLabels = Array.isArray(labels) ? labels.map((l) => String(l)) : [];
  const safeLogits = Array.isArray(logits) ? logits.map(Number) : [];
  if (!safeLabels.length || safeLogits.length !== safeLabels.length) {
    return { ranked: [], entropy: computeEntropyMetrics([]), temperature: 1 };
  }
  const temp = Number.isFinite(Number(temperature)) && Number(temperature) > 0
    ? Number(temperature)
    : 1;
  const probs = softmax(safeLogits, temp);
  const ranked = safeLabels
    .map((label, i) => ({
      index: i,
      label,
      logit: Number.isFinite(safeLogits[i]) ? safeLogits[i] : null,
      score: probs[i],
    }))
    .sort((a, b) => b.score - a.score);
  return {
    ranked,
    entropy: computeEntropyMetrics(ranked),
    temperature: temp,
  };
}

export function describeVitB32Patch(row, col) {
  const r = Math.max(0, Math.min(PATCH_GRID_SIDE - 1, Math.floor(Number(row) || 0)));
  const c = Math.max(0, Math.min(PATCH_GRID_SIDE - 1, Math.floor(Number(col) || 0)));
  const patchIndex = r * PATCH_GRID_SIDE + c;
  return {
    row: r,
    col: c,
    patchIndex,
    visionTokenIndex: patchIndex + 1, // Token #0 is [CLS]
    xStart: c * PATCH_SIZE,
    yStart: r * PATCH_SIZE,
    xEnd: (c + 1) * PATCH_SIZE,
    yEnd: (r + 1) * PATCH_SIZE,
  };
}

export function comparePromptTemplateRuns(runs) {
  const safeRuns = Array.isArray(runs) ? runs : [];
  if (!safeRuns.length) {
    return {
      rows: [],
      agreementRate: 0,
      consensusLabel: "",
      bestMarginTemplate: null,
      lowestEntropyTemplate: null,
    };
  }
  const counts = new Map();
  const rows = safeRuns.map((run) => {
    const top1 = run.ranked?.[0] || { label: "", score: 0, cosine: null, logit: null };
    const top2 = run.ranked?.[1] || { label: "", score: 0 };
    const entropy = run.entropy || computeEntropyMetrics(run.ranked || []);
    const margin = top1.score - top2.score;
    counts.set(top1.label, (counts.get(top1.label) || 0) + 1);
    return {
      templateId: run.templateId || run.template,
      template: run.template,
      top1Label: top1.label,
      top1Score: top1.score,
      top2Label: top2.label,
      top2Score: top2.score,
      margin,
      entropyBits: entropy.entropyBits,
      topCosine: top1.cosine,
      topLogit: top1.logit,
      ms: run.ms || 0,
    };
  });

  let consensusLabel = "";
  let consensusVotes = 0;
  for (const [label, votes] of counts.entries()) {
    if (votes > consensusVotes) {
      consensusVotes = votes;
      consensusLabel = label;
    }
  }
  const byMargin = [...rows].sort((a, b) => b.margin - a.margin);
  const byEntropy = [...rows].sort((a, b) => a.entropyBits - b.entropyBits);

  return {
    rows,
    agreementRate: consensusVotes / rows.length,
    consensusLabel,
    bestMarginTemplate: byMargin[0]?.template || null,
    lowestEntropyTemplate: byEntropy[0]?.template || null,
  };
}

export function evaluatePerturbationDelta(baselineRanked, perturbedRanked) {
  const baseTop1 = baselineRanked?.[0] || { label: "", score: 0 };
  const pertTop1 = perturbedRanked?.[0] || { label: "", score: 0 };
  const pertAtBase = (perturbedRanked || []).find((r) => r.label === baseTop1.label);
  const baseMap = new Map((baselineRanked || []).map((r) => [r.label, r.score]));
  const pertMap = new Map((perturbedRanked || []).map((r) => [r.label, r.score]));
  let l1Shift = 0;
  for (const label of new Set([...baseMap.keys(), ...pertMap.keys()])) {
    l1Shift += Math.abs((baseMap.get(label) ?? 0) - (pertMap.get(label) ?? 0));
  }
  return {
    baselineTop1: baseTop1.label,
    baselineScore: baseTop1.score,
    perturbedTop1: pertTop1.label,
    perturbedScore: pertTop1.score,
    targetAfterScore: pertAtBase ? pertAtBase.score : 0,
    targetScoreDelta: (pertAtBase ? pertAtBase.score : 0) - baseTop1.score,
    top1Flipped: Boolean(baseTop1.label && pertTop1.label && baseTop1.label !== pertTop1.label),
    l1Shift: l1Shift * 0.5,
  };
}

export function aggregateLibrarySummary(items, lowMarginFloor = 0.15) {
  const list = Array.isArray(items) ? items : [];
  const done = list.filter((it) => it?.status === "done" && it?.result?.ranked?.length);
  const categoryCounts = new Map();
  let latencySum = 0;
  let entropySum = 0;
  let lowMarginCount = 0;
  let queued = 0;
  let running = 0;
  let error = 0;
  let cancelled = 0;

  for (const it of list) {
    if (it.status === "queued") queued += 1;
    else if (it.status === "running") running += 1;
    else if (it.status === "error") error += 1;
    else if (it.status === "cancelled") cancelled += 1;
  }

  for (const it of done) {
    const top1 = it.result.ranked[0];
    const ent = it.result.entropy || computeEntropyMetrics(it.result.ranked);
    categoryCounts.set(top1.label, (categoryCounts.get(top1.label) || 0) + 1);
    latencySum += Number(it.result.ms) || 0;
    entropySum += ent.entropyBits || 0;
    if (ent.top1Margin < lowMarginFloor) lowMarginCount += 1;
  }

  const categories = [...categoryCounts.entries()]
    .map(([label, count]) => ({ label, count }))
    .sort((a, b) => b.count - a.count || a.label.localeCompare(b.label));

  return {
    totalItems: list.length,
    doneCount: done.length,
    queuedCount: queued,
    runningCount: running,
    errorCount: error,
    cancelledCount: cancelled,
    meanLatencyMs: done.length ? Math.round(latencySum / done.length) : 0,
    meanEntropyBits: done.length ? entropySum / done.length : 0,
    lowMarginCount,
    categories,
  };
}

export function compareClipModels(laionRun, openaiRun) {
  if (!laionRun?.ranked?.length || !openaiRun?.ranked?.length) return null;
  const s1Map = new Map(laionRun.ranked.map((r, idx) => [r.label, { ...r, rank: idx + 1 }]));
  const s2Map = new Map(openaiRun.ranked.map((r, idx) => [r.label, { ...r, rank: idx + 1 }]));
  const labels = [...new Set([...s1Map.keys(), ...s2Map.keys()])];

  let l1 = 0;
  const rows = labels.map((label) => {
    const r1 = s1Map.get(label) || { score: 0, cosine: null, logit: null, rank: labels.length };
    const r2 = s2Map.get(label) || { score: 0, cosine: null, logit: null, rank: labels.length };
    l1 += Math.abs(r1.score - r2.score);
    return {
      label,
      s1Score: r1.score,
      s2Score: r2.score,
      scoreDelta: r1.score - r2.score,
      s1Cosine: r1.cosine,
      s2Cosine: r2.cosine,
      cosineDelta: r1.cosine != null && r2.cosine != null ? r1.cosine - r2.cosine : null,
      s1Logit: r1.logit,
      s2Logit: r2.logit,
      s1Rank: r1.rank,
      s2Rank: r2.rank,
    };
  });
  rows.sort((a, b) => Math.max(b.s1Score, b.s2Score) - Math.max(a.s1Score, a.s2Score));

  const s1Top = laionRun.ranked[0];
  const s2Top = openaiRun.ranked[0];
  return {
    rows,
    s1TopLabel: s1Top.label,
    s1TopScore: s1Top.score,
    s2TopLabel: s2Top.label,
    s2TopScore: s2Top.score,
    top1Agree: s1Top.label === s2Top.label,
    totalVariationDist: l1 * 0.5,
    s1Ms: laionRun.ms || 0,
    s2Ms: openaiRun.ms || 0,
  };
}

export function validateImageDimensions(width, height) {
  const w = Math.floor(Number(width));
  const h = Math.floor(Number(height));
  if (!Number.isFinite(w) || !Number.isFinite(h) || w <= 0 || h <= 0) {
    return {
      ok: false,
      width: 0,
      height: 0,
      error: "Image has zero or invalid dimensions (0×0) and cannot be processed.",
    };
  }
  return { ok: true, width: w, height: h, error: null };
}

export function computeBoundedDimensions(width, height, maxEdge = 640) {
  const check = validateImageDimensions(width, height);
  if (!check.ok) return { width: 0, height: 0, scale: 0 };
  const edge = Math.max(1, Number(maxEdge) || 640);
  const scale = Math.min(1, edge / Math.max(check.width, check.height));
  return {
    width: Math.max(1, Math.round(check.width * scale)),
    height: Math.max(1, Math.round(check.height * scale)),
    scale,
  };
}

export function flattenRgbaToWhiteRgb(rgba, width, height) {
  const totalPixels = Math.max(0, Math.floor(width) * Math.floor(height));
  const rgb = new Uint8ClampedArray(totalPixels * 3);
  for (let i = 0, j = 0; i < totalPixels * 4 && j < rgb.length; i += 4, j += 3) {
    const alpha = rgba[i + 3] / 255;
    const inv = 1 - alpha;
    rgb[j] = Math.round(rgba[i] * alpha + 255 * inv);
    rgb[j + 1] = Math.round(rgba[i + 1] * alpha + 255 * inv);
    rgb[j + 2] = Math.round(rgba[i + 2] * alpha + 255 * inv);
  }
  return rgb;
}

// OWASP spreadsheet formula-injection guard + RFC 4180 CSV quoting.
const FORMULA_PREFIX_RE = /^[ \t\r\n]*[=+\-@\t\r]/;

export function escapeCsvCell(value) {
  let s = String(value ?? "");
  if (FORMULA_PREFIX_RE.test(s)) {
    s = `'${s}`;
  }
  if (/[",\r\n]/.test(s)) {
    return `"${s.replace(/"/g, '""')}"`;
  }
  return s;
}

export function formatExportCsv(rows, columns) {
  const cols = Array.isArray(columns) ? columns : [];
  const header = cols.map(escapeCsvCell).join(",");
  if (!Array.isArray(rows) || !rows.length) {
    return `${header}\r\n`;
  }
  const body = rows.map((row) => cols.map((c) => escapeCsvCell(row?.[c])).join(","));
  return `${header}\r\n${body.join("\r\n")}\r\n`;
}

export function formatExportJson(payload) {
  return JSON.stringify(
    {
      slug: SLUG,
      upstreamModel: UPSTREAM_MODEL,
      onnxRepo: ONNX_REPO,
      task: TASK,
      license: LICENSE_NAME,
      exportedAt: new Date().toISOString(),
      ...payload,
    },
    null,
    2,
  );
}

export function formatExportMarkdown(items, { query = "", template = "a photo of {}" } = {}) {
  const done = (items || []).filter((it) => it?.status === "done" && it?.result?.ranked?.length);
  const lines = [
    `# OpenCLIP LAION-2B ViT-B/32 Library Audit`,
    ``,
    `- Upstream: \`${UPSTREAM_MODEL}\` (${LICENSE_NAME})`,
    `- ONNX repo: \`${ONNX_REPO}\` (q8 WASM, ${Q8_SIZE_MB} MB)`,
    `- Prompt template: \`${template}\``,
    ...(query ? [`- Active NL search query: \`${query}\``] : []),
    `- Tagged items: ${done.length}`,
    ``,
    `| # | Image | Top Category | Score | Margin vs #2 | Entropy (bits) | Latency |`,
    `| --- | --- | --- | --- | --- | --- | --- |`,
  ];
  done.forEach((it, idx) => {
    const top1 = it.result.ranked[0];
    const margin = it.result.entropy?.top1Margin ?? 0;
    const ent = it.result.entropy?.entropyBits ?? 0;
    const safeName = String(it.name || `item-${idx + 1}`).replace(/\|/g, "\\|");
    const safeLabel = String(top1.label || "").replace(/\|/g, "\\|");
    lines.push(
      `| ${idx + 1} | ${safeName} | ${safeLabel} | ${(top1.score * 100).toFixed(1)}% | +${
        (margin * 100).toFixed(1)
      }% | ${ent.toFixed(2)} | ${it.result.ms} ms |`,
    );
  });
  return lines.join("\n") + "\n";
}
