// Pure, browser-free domain logic for TinyCLIP ViT-8M/16 (tinyclip-vit-8m-16-text-3m-yfcc15m).
// Grounded in wkcn/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M (MIT) &
// onnx-community/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M-ONNX (24.28 MB q8 WASM).
// Pure math (softmax, cosine, Shannon entropy, least-squares logit_scale fit, distractor dilution,
// prompt-template comparison, perturbation delta), verified media/assets presets, album triage,
// and formula-safe RFC 4180 CSV / JSON exports.

export const SLUG = "tinyclip-vit-8m-16-text-3m-yfcc15m";
export const UPSTREAM_MODEL = "wkcn/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M";
export const ONNX_REPO = "onnx-community/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M-ONNX";
export const DFINE_UPSTREAM = "ustc-community/dfine-small-obj365";
export const DFINE_ONNX_REPO = "onnx-community/dfine_s_obj365-ONNX";

export const TASK = "zero-shot-image-classification";
export const FAMILY = "tinyclip-vit-8m-text-3m-yfcc15m";
export const ARCHITECTURE = "CLIPModel";
export const MODEL_TYPE = "clip";
export const IMAGE_PROCESSOR = "CLIPFeatureExtractor";
export const LICENSE_NAME = "MIT";

export const DEVICE = "wasm";
export const DTYPE = "q8";
export const INPUT_SIZE = 224;
export const PATCH_SIZE = 16;
export const PROJECTION_DIM = 512;
export const CONTEXT_LENGTH = 77;

export const VISION_PARAMS_M = 8;
export const VISION_LAYERS = 10;
export const VISION_HIDDEN = 256;
export const VISION_HEADS = 4;

export const TEXT_PARAMS_M = 3;
export const TEXT_LAYERS = 3;
export const TEXT_HIDDEN = 256;
export const TEXT_HEADS = 4;

export const Q8_BYTES = 24281512;
export const Q8_SIZE_MB = 24.28;
export const FP16_BYTES = 47180275;
export const FP16_SIZE_MB = 47.18;
export const FP32_BYTES = 94071688;
export const FP32_SIZE_MB = 94.07;

export const DFINE_Q8_SIZE_MB = 11.33;
export const COMBINED_Q8_SIZE_MB = 35.61;

export const DTYPE_OPTIONS = Object.freeze([
  Object.freeze({
    id: "q8",
    label: "q8 INT8 (24.28 MB · Recommended)",
    sizeMB: Q8_SIZE_MB,
    bytes: Q8_BYTES,
    file: "onnx/model_quantized.onnx",
  }),
  Object.freeze({
    id: "fp16",
    label: "fp16 Half (47.18 MB)",
    sizeMB: FP16_SIZE_MB,
    bytes: FP16_BYTES,
    file: "onnx/model_fp16.onnx",
  }),
  Object.freeze({
    id: "fp32",
    label: "fp32 Full (94.07 MB)",
    sizeMB: FP32_SIZE_MB,
    bytes: FP32_BYTES,
    file: "onnx/model.onnx",
  }),
]);

export function getDtypeOption(dtype) {
  const key = String(dtype || DTYPE).toLowerCase();
  return DTYPE_OPTIONS.find((opt) => opt.id === key) || DTYPE_OPTIONS[0];
}

export const PROMPT_TEMPLATES = Object.freeze([
  Object.freeze({ id: "photo", label: "a photo of {}", template: "a photo of {}" }),
  Object.freeze({ id: "raw", label: "Raw label ({})", template: "{}" }),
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
    id: "catalog",
    label: "a product catalog image of {}",
    template: "a product catalog image of {}",
  }),
  Object.freeze({
    id: "blurry",
    label: "a blurry snapshot of {}",
    template: "a blurry snapshot of {}",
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
      "a white sneaker",
      "a cobblestone street",
    ],
  }),
  Object.freeze({
    id: "materials",
    label: "Materials & texture",
    candidates: [
      "wood furniture",
      "metal frame",
      "woven fabric",
      "stone pavement",
      "ceramic plate",
      "soft fur",
    ],
  }),
  Object.freeze({
    id: "moderation",
    label: "Content & setting",
    candidates: [
      "indoor room",
      "outdoor nature",
      "food dish",
      "urban street",
      "retail product",
      "animal portrait",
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
  "street and architecture",
  "interior room",
  "footwear and apparel",
  "bicycle and transport",
  "mountain landscape",
]);

export const ATTRIBUTE_TAXONOMY_PRESETS = Object.freeze([
  Object.freeze({
    id: "material",
    label: "Materials",
    candidates: ["wooden", "metallic", "fabric", "glass or ceramic", "leather or canvas", "stone"],
  }),
  Object.freeze({
    id: "style",
    label: "Aesthetic / era",
    candidates: [
      "vintage",
      "modern minimalist",
      "cozy rustic",
      "industrial",
      "handcrafted",
      "sporty",
    ],
  }),
  Object.freeze({
    id: "condition",
    label: "Visual state",
    candidates: [
      "clean studio product",
      "lived-in indoor item",
      "outdoor weathered",
      "brightly colored",
      "monochrome",
    ],
  }),
]);

// Verified rights-safe photos strictly from media/manifest.json (0 unledgered files).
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
    expectedCategory: "interior room",
    defaultLabels: [
      "a furnished bedroom",
      "a city street",
      "a pizza on a plate",
      "a mountain valley",
      "a white sneaker",
    ],
    nearDistractors: ["a living room", "a hotel suite", "a dining room", "a study room"],
    farDistractors: ["a dog", "sushi rolls", "a bicycle", "a citrus fruit"],
    basePair: ["a bedroom", "a street"],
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
      "a white sneaker",
      "a dog on grass",
      "a city street",
    ],
    nearDistractors: ["a road bike", "a scooter", "a tricycle", "a motorbike"],
    farDistractors: ["a pizza", "a bedroom", "a sushi roll", "a citrus fruit"],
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
    id: "city-street",
    label: "Cobblestone Street",
    repoPath: "media/assets/city-street.jpg",
    alt: "Narrow historic street scene in Evora",
    width: 1063,
    height: 1600,
    creator: "Ken & Nyetta",
    license: "CC BY 2.0",
    expectedCategory: "street and architecture",
    defaultLabels: [
      "an old European street",
      "a mountain valley",
      "a furnished bedroom",
      "a dog on grass",
      "sushi rolls",
    ],
    nearDistractors: ["an alley", "a town square", "a stone archway", "a walkway"],
    farDistractors: ["a sneaker", "a pizza", "a dog", "citrus fruit"],
    basePair: ["a street", "a mountain"],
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
      "an old European street",
      "a furnished bedroom",
      "a pizza on a plate",
      "a white sneaker",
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
    farDistractors: ["a bicycle", "a sneaker", "a street", "a bedroom"],
    basePair: ["sushi", "a pizza"],
  }),
]);

export const EXTRA_MULTI_PRESETS = Object.freeze([
  Object.freeze({
    id: "obj-room",
    label: "Bedroom Interior",
    repoPath: "media/assets/obj-room.jpg",
    alt: "A furnished bedroom interior",
    width: 1280,
    height: 854,
    creator: "Sgerbic",
    license: "CC BY-SA 4.0",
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
  }),
  Object.freeze({
    id: "fashion-shirt",
    label: "Sports T-Shirt",
    repoPath: "media/assets/fashion-shirt.jpg",
    alt: "A white signed South Africa netball sports T-shirt photographed by Auckland Museum",
    width: 960,
    height: 889,
    creator: "Seven Tigers Clothing / Auckland Museum",
    license: "CC BY 4.0",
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
  imageEmbeds = null,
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
    if (imageEmbeds) computedNan += countNonFiniteValues(imageEmbeds);
    if (textEmbeds) computedNan += countNonFiniteValues(textEmbeds);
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

  return {
    ranked: rows,
    entropy,
    scaleFit,
    nanCount: computedNan,
    ms: Math.round(Number(ms) || 0),
    device: String(device || DEVICE),
    dtype: String(dtype || DTYPE),
    sizeMB: Number(sizeMB) || getDtypeOption(dtype).sizeMB,
    template: String(template ?? ""),
    imageEmbedDim: Number(imageEmbedDim) || PROJECTION_DIM,
    tokenLength: Number(tokenLength) || 0,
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

export function computeDistractorDilution({ baseRun, nearRun, farRun, targetLabel = null }) {
  const target = targetLabel || baseRun?.ranked?.[0]?.label || "";
  const findScore = (run) => {
    const hit = (run?.ranked || []).find((r) => r.label === target);
    return hit ? hit.score : 0;
  };
  const baseTargetScore = findScore(baseRun);
  const nearTargetScore = findScore(nearRun);
  const farTargetScore = findScore(farRun);

  const baseEnt = baseRun?.entropy?.entropyBits ??
    computeEntropyMetrics(baseRun?.ranked || []).entropyBits;
  const nearEnt = nearRun?.entropy?.entropyBits ??
    computeEntropyMetrics(nearRun?.ranked || []).entropyBits;
  const farEnt = farRun?.entropy?.entropyBits ??
    computeEntropyMetrics(farRun?.ranked || []).entropyBits;

  return {
    targetLabel: target,
    baseTargetScore,
    nearTargetScore,
    farTargetScore,
    nearDrop: baseTargetScore - nearTargetScore,
    farDrop: baseTargetScore - farTargetScore,
    nearPenaltyOverFar: farTargetScore - nearTargetScore,
    baseEntropyBits: baseEnt,
    nearEntropyBits: nearEnt,
    farEntropyBits: farEnt,
    nearTop1Label: nearRun?.ranked?.[0]?.label || "",
    farTop1Label: farRun?.ranked?.[0]?.label || "",
    nearFlipped: Boolean(nearRun?.ranked?.[0]?.label && nearRun.ranked[0].label !== target),
    farFlipped: Boolean(farRun?.ranked?.[0]?.label && farRun.ranked[0].label !== target),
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

export function aggregateAlbumTriage(items, lowMarginFloor = 0.15) {
  const done = (items || []).filter((it) => it?.state === "done" && it?.result?.ranked?.length);
  const categoryCounts = new Map();
  let latencySum = 0;
  let entropySum = 0;
  let lowMarginCount = 0;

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
    totalItems: (items || []).length,
    taggedCount: done.length,
    meanLatencyMs: done.length ? Math.round(latencySum / done.length) : 0,
    meanEntropyBits: done.length ? entropySum / done.length : 0,
    lowMarginCount,
    categories,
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
  const limit = Math.max(1, Math.floor(Number(maxEdge) || 640));
  const maxDim = Math.max(check.width, check.height);
  if (maxDim <= limit) return { width: check.width, height: check.height, scale: 1 };
  const scale = limit / maxDim;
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
  const expected = pixelCount * 4;
  if (!rgba || rgba.length < expected) {
    throw new Error(`RGBA buffer too short (${rgba?.length ?? 0} < ${expected}).`);
  }
  const rgb = new Uint8ClampedArray(pixelCount * 3);
  for (let i = 0, j = 0; i < expected; i += 4, j += 3) {
    const a = rgba[i + 3] / 255;
    const inv = 1 - a;
    rgb[j] = Math.round(rgba[i] * a + 255 * inv);
    rgb[j + 1] = Math.round(rgba[i + 1] * a + 255 * inv);
    rgb[j + 2] = Math.round(rgba[i + 2] * a + 255 * inv);
  }
  return rgb;
}

export function escapeCsvCell(value) {
  const str = String(value ?? "");
  const neutralized = /^[\t\r\n ]*[=+\-@\t\r]/.test(str) ? `'${str}` : str;
  if (/[",\r\n]/.test(neutralized)) {
    return `"${neutralized.replace(/"/g, '""')}"`;
  }
  return neutralized;
}

export function formatExportCsv(rows, columns) {
  const cols = Array.isArray(columns) ? columns : [];
  if (!cols.length) return "";
  const header = cols.map(escapeCsvCell).join(",");
  const body = (rows || []).map((row) =>
    cols.map((col) => escapeCsvCell(row?.[col] ?? "")).join(",")
  );
  return `${[header, ...body].join("\r\n")}\r\n`;
}

export function formatExportJson(payload) {
  return JSON.stringify(
    {
      slug: SLUG,
      upstreamModel: UPSTREAM_MODEL,
      onnxRepo: ONNX_REPO,
      task: TASK,
      license: LICENSE_NAME,
      ...payload,
    },
    null,
    2,
  );
}
