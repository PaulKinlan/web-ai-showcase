// Pure, DOM-free core for Marqo/marqo-fashionSigLIP (Apache-2.0) demos.
//
// Everything here is deterministic and Node-testable: verified artifact metadata, the SigLIP
// calibration math (checkpoint logit_scale / logit_bias read from model.safetensors), fashion tag
// banks + attribute probes, five stress regimes, background stripping from a SegFormer class map,
// facet records, and OWASP formula-safe CSV formatting. Zero DOM, zero innerHTML, zero raw hex.

// ── Verified model contract (HF API ?blobs=true @ c56244cc…, 2026-12-01) ─────────────────────────

export const MODEL_ID = "Marqo/marqo-fashionSigLIP";
export const MODEL_REVISION = "c56244cc94f92419e8369fa71efdaf403b124ce8";
export const TASK = "zero-shot-image-classification";
export const MODALITY = "vision";
export const FAMILY = "marqo-fashionsiglip";
export const LICENSE = "apache-2.0";
export const RUNTIME = "transformers.js";
export const TRANSFORMERS_VERSION = "4.3.2";

// The six files Transformers.js 4.3.2 actually fetches (verified with a cold-profile download-tracker
// run: special_tokens_map.json / spiece.model are never requested).
export const CONFIG_BYTES = Object.freeze({
  "config.json": 302,
  "preprocessor_config.json": 516,
  "tokenizer_config.json": 20579,
  "tokenizer.json": 2421300,
});

export const ARTIFACTS = Object.freeze({
  int8: Object.freeze({
    textModel: Object.freeze({ file: "onnx/text_model_int8.onnx", bytes: 111125229 }),
    visionModel: Object.freeze({ file: "onnx/vision_model_int8.onnx", bytes: 93973410 }),
  }),
  q4f16: Object.freeze({
    textModel: Object.freeze({ file: "onnx/text_model_q4f16.onnx", bytes: 108904023 }),
    visionModel: Object.freeze({ file: "onnx/vision_model_q4f16.onnx", bytes: 53686874 }),
  }),
});

export function totalDownloadBytes(dtype) {
  const a = ARTIFACTS[dtype];
  if (!a) throw new Error(`Unknown dtype ${dtype}`);
  const cfg = Object.values(CONFIG_BYTES).reduce((s, b) => s + b, 0);
  return a.textModel.bytes + a.visionModel.bytes + cfg;
}

export function bytesToDecimalMB(bytes) {
  return Math.round((bytes / 1e6) * 10) / 10;
}

export const SIZE_MB_INT8 = bytesToDecimalMB(totalDownloadBytes("int8")); // 207.5
export const SIZE_MB_Q4F16 = bytesToDecimalMB(totalDownloadBytes("q4f16")); // 165.0

export const BACKEND_PLANS = Object.freeze({
  webgpu: Object.freeze({ id: "webgpu", device: "webgpu", dtype: "q4f16", sizeMB: SIZE_MB_Q4F16, label: "WebGPU · q4f16" }),
  wasm: Object.freeze({ id: "wasm", device: "wasm", dtype: "int8", sizeMB: SIZE_MB_INT8, label: "CPU WASM · int8" }),
});

/** Choose the backend plan from a capability probe (pure — the probe itself lives in fashion.js). */
export function chooseBackendPlan({ hasAdapter = false, shaderF16 = false, forceWasm = false } = {}) {
  if (!forceWasm && hasAdapter && shaderF16) return BACKEND_PLANS.webgpu;
  return BACKEND_PLANS.wasm;
}

// Checkpoint constants read from model.safetensors / open_clip_model.safetensors headers at the
// pinned revision (Range-requested 8-byte F32 scalars): logit_scale = 4.520287 (exp → 91.862),
// logit_bias = 0.0. open_clip_config.json declares init_logit_bias = -10, embed_dim 768,
// context_length 64, image_size 224, mean/std 0.5, bicubic squash resize.
export const LOGIT_SCALE_LN = 4.520287036895752;
export const LOGIT_SCALE = Math.exp(LOGIT_SCALE_LN); // 91.862
export const LOGIT_BIAS = 0.0;
export const OPEN_CLIP_INIT_LOGIT_BIAS = -10;
export const CARD_SOFTMAX_SCALE = 100;
export const EMBED_DIM = 768;
export const CONTEXT_LENGTH = 64;
export const IMAGE_SIZE = 224;

// Stage 1 (multi-model) — the built models/segformer-b0-clothes/worker.js contract.
export const SEG_MODEL_ID = "Xenova/segformer_b0_clothes";
export const SEG_REVISION = "a2489ea8e7ec1ee912190546bad31a4906ccca76";
export const SEG_DTYPE = "q8";
export const SEG_ONNX_BYTES = 4384537;
export const SEG_SIZE_MB = 4.4;
export const SEG_LICENSE = "mit";

export const SEG_CLASS_LABELS = Object.freeze([
  "Background", "Hat", "Hair", "Sunglasses", "Upper-clothes", "Skirt", "Pants", "Dress", "Belt",
  "Left-shoe", "Right-shoe", "Face", "Left-leg", "Right-leg", "Left-arm", "Right-arm", "Bag", "Scarf",
]);
export const SEG_GARMENT_INDICES = Object.freeze([1, 3, 4, 5, 6, 7, 8, 9, 10, 16, 17]);

export const MAX_UPLOAD_BYTES = 25 * 1024 * 1024;

// ── Rights-safe apparel scenes (zero new rasters, zero identifiable faces) ───────────────────────

export const APPAREL_SCENES = Object.freeze([
  {
    id: "fashion-shirt",
    sku: "SKU-TEE-204",
    label: "Graphic Tee",
    kind: "asset",
    file: "media/assets/fashion-shirt.webp",
    alt: "White signed netball graphic T-shirt laid flat on a neutral museum backdrop",
    target: "tee",
  },
  {
    id: "fashion-sneaker",
    sku: "SKU-SHU-309",
    label: "Heritage Sneaker",
    kind: "asset",
    file: "media/assets/fashion-sneaker.webp",
    alt: "White 1916 Keds Champion canvas sneaker photographed in profile",
    target: "canvas",
  },
  {
    id: "atelier-blazer",
    sku: "SKU-ATL-101",
    label: "Atelier Blazer",
    kind: "procedural",
    file: null,
    alt: "Headless atelier tailor form wearing a navy tailored blazer, olive chinos, knit hat, russet scarf, belt, tote and boots",
    target: "blazer",
  },
  {
    id: "gallery-skirt",
    sku: "SKU-SKT-412",
    label: "Gallery Skirt",
    kind: "procedural",
    file: null,
    alt: "Headless dress form wearing a camel knit sweater, indigo pleated midi skirt, burgundy hat, belt, sage bag and boots",
    target: "skirt",
  },
  {
    id: "minimal-dress",
    sku: "SKU-DRS-518",
    label: "Atelier Dress",
    kind: "procedural",
    file: null,
    alt: "Headless linen dress form wearing a draped terracotta A-line midi dress, woven hat, waist belt, charcoal tote and boots",
    target: "dress",
  },
]);

export function getApparelScene(id) {
  return APPAREL_SCENES.find((s) => s.id === id) || APPAREL_SCENES[0];
}

export const STREET_BACKGROUND = Object.freeze({
  id: "city-street",
  file: "media/assets/city-street.webp",
  alt: "Busy Evora street scene used only as a cluttered background plate (no identifiable people)",
});

// ── Tag banks & probes ───────────────────────────────────────────────────────────────────────────

export const GARMENT_TAGS = Object.freeze([
  { id: "oxford", label: "Button-down oxford", prompt: "a button-down oxford shirt" },
  { id: "tee", label: "Graphic T-shirt", prompt: "a graphic t-shirt" },
  { id: "blazer", label: "Tailored blazer", prompt: "a tailored blazer" },
  { id: "running", label: "Athletic running sneaker", prompt: "an athletic running sneaker" },
  { id: "canvas", label: "Canvas lace-up sneaker", prompt: "a canvas lace-up sneaker" },
  { id: "boot", label: "Leather ankle boot", prompt: "a leather ankle boot" },
  { id: "skirt", label: "Pleated midi skirt", prompt: "a pleated midi skirt" },
  { id: "dress", label: "A-line midi dress", prompt: "an a-line midi dress" },
  { id: "hoodie", label: "Fleece hoodie", prompt: "a fleece hoodie" },
  { id: "denim", label: "Denim jacket", prompt: "a denim jacket" },
  { id: "tote", label: "Leather tote bag", prompt: "a leather tote bag" },
  { id: "chinos", label: "Chino trousers", prompt: "chino trousers" },
]);

export const STYLE_PROBES = Object.freeze([
  "a button-down oxford",
  "an athletic running sneaker",
  "a tailored blazer",
  "a vintage museum garment",
  "streetwear",
  "formal office wear",
]);

// Compositional fine-grained attribute groups (basics/): each group is softmaxed independently so
// material, colour and silhouette compete only within their own axis.
export const ATTRIBUTE_GROUPS = Object.freeze([
  {
    id: "material",
    label: "Material",
    options: [
      { id: "cotton", label: "Cotton jersey", prompt: "a garment made of cotton jersey" },
      { id: "wool", label: "Wool tweed", prompt: "a garment made of wool tweed" },
      { id: "leather", label: "Leather", prompt: "a garment made of leather" },
      { id: "denim", label: "Denim", prompt: "a garment made of denim" },
      { id: "canvas", label: "Canvas", prompt: "a garment made of canvas" },
      { id: "silk", label: "Silk satin", prompt: "a garment made of silk satin" },
    ],
  },
  {
    id: "color",
    label: "Colour",
    options: [
      { id: "white", label: "White", prompt: "a white garment" },
      { id: "navy", label: "Navy", prompt: "a navy blue garment" },
      { id: "terracotta", label: "Terracotta", prompt: "a terracotta orange garment" },
      { id: "olive", label: "Olive", prompt: "an olive green garment" },
      { id: "black", label: "Black", prompt: "a black garment" },
      { id: "camel", label: "Camel", prompt: "a camel beige garment" },
    ],
  },
  {
    id: "silhouette",
    label: "Silhouette",
    options: [
      { id: "fitted", label: "Fitted", prompt: "a fitted silhouette" },
      { id: "oversized", label: "Oversized", prompt: "an oversized silhouette" },
      { id: "aline", label: "A-line", prompt: "an a-line silhouette" },
      { id: "tailored", label: "Tailored", prompt: "a tailored structured silhouette" },
      { id: "lowtop", label: "Low-top", prompt: "a low-top shoe silhouette" },
      { id: "boxy", label: "Boxy", prompt: "a boxy flat-lay silhouette" },
    ],
  },
]);

// Structured e-commerce facets (practical/): category + colour + material + occasion.
export const CATALOG_FACETS = Object.freeze([
  {
    id: "category",
    label: "Category",
    options: GARMENT_TAGS.map((t) => ({ id: t.id, label: t.label, prompt: t.prompt })),
  },
  ATTRIBUTE_GROUPS[1],
  ATTRIBUTE_GROUPS[0],
  {
    id: "occasion",
    label: "Occasion",
    options: [
      { id: "casual", label: "Casual", prompt: "casual everyday clothing" },
      { id: "office", label: "Office", prompt: "formal office clothing" },
      { id: "athletic", label: "Athletic", prompt: "athletic sportswear" },
      { id: "evening", label: "Evening", prompt: "elegant evening wear" },
      { id: "heritage", label: "Heritage", prompt: "vintage heritage clothing" },
    ],
  },
]);

export function flattenGroupPrompts(groups) {
  const prompts = [];
  const index = [];
  for (const g of groups) {
    for (const o of g.options) {
      index.push({ groupId: g.id, optionId: o.id, at: prompts.length });
      prompts.push(o.prompt);
    }
  }
  return { prompts, index };
}

// ── Stress regimes (wild/) ───────────────────────────────────────────────────────────────────────

export const STRESS_REGIMES = Object.freeze([
  { id: "macro-crop", label: "Tight macro fabric crop (40%)", detail: "Centre 40% crop bilinear-upscaled back to frame — fabric texture without the silhouette." },
  { id: "grayscale", label: "Gray / desaturated", detail: "Rec. 709 luma — removes every colour cue." },
  { id: "street", label: "Busy street background", detail: "Garment photo pasted at 58% scale onto the ledgered city-street plate." },
  { id: "rotate-15", label: "15° rotation", detail: "Bilinear rotation about the centre with a neutral paper fill." },
  { id: "low-res", label: "Low-res 96px", detail: "Box-downsampled to a 96px long edge, then bilinear-upscaled." },
]);

// ── Text canonicalisation (open_clip tokenizer_kwargs.clean = "canonicalize") ─────────────────────

// Mirrors open_clip canonicalize_text(): "_" → space, DELETE string.punctuation, lowercase, collapse.
const ASCII_PUNCTUATION = /[!"#$%&'()*+,\-./:;<=>?@[\\\]^_`{|}~]/g;

export function canonicalizePrompt(text) {
  return String(text ?? "")
    .normalize("NFKC")
    .replace(/_/g, " ")
    .replace(ASCII_PUNCTUATION, "")
    .toLowerCase()
    .replace(/\s+/g, " ")
    .trim();
}

export function sanitizeText(text, maxLen = 120) {
  return String(text ?? "")
    .replace(/<[^>]*>/g, "")
    // eslint-disable-next-line no-control-regex
    .replace(/[\u0000-\u001f\u007f]/g, "")
    .trim()
    .slice(0, maxLen);
}

export function validateProbeText(text) {
  const clean = sanitizeText(text, 80);
  if (!clean) throw new Error("Type a garment or style probe first (e.g. \"tailored blazer\").");
  if (canonicalizePrompt(clean).length < 2) throw new Error("Probe must contain letters or numbers.");
  return clean;
}

// ── Vector + calibration math ────────────────────────────────────────────────────────────────────

export function countNonFinite(values) {
  let n = 0;
  if (!values) return 0;
  for (let i = 0; i < values.length; i++) if (!Number.isFinite(values[i])) n += 1;
  return n;
}

export function l2normalize(vec) {
  let s = 0;
  for (let i = 0; i < vec.length; i++) s += vec[i] * vec[i];
  const inv = s > 0 ? 1 / Math.sqrt(s) : 0;
  const out = new Float32Array(vec.length);
  for (let i = 0; i < vec.length; i++) out[i] = vec[i] * inv;
  return out;
}

export function dot(a, b) {
  const n = Math.min(a.length, b.length);
  let s = 0;
  for (let i = 0; i < n; i++) s += a[i] * b[i];
  return s;
}

export function cosineSimilarity(a, b) {
  let ab = 0;
  let aa = 0;
  let bb = 0;
  const n = Math.min(a.length, b.length);
  for (let i = 0; i < n; i++) {
    ab += a[i] * b[i];
    aa += a[i] * a[i];
    bb += b[i] * b[i];
  }
  if (aa === 0 || bb === 0) return 0;
  return ab / Math.sqrt(aa * bb);
}

export function sigmoid(x) {
  if (x >= 0) {
    const z = Math.exp(-x);
    return 1 / (1 + z);
  }
  const z = Math.exp(x);
  return z / (1 + z);
}

export function siglipLogit(cosine, scale = LOGIT_SCALE, bias = LOGIT_BIAS) {
  return scale * cosine + bias;
}

export function softmaxScaled(values, scale = CARD_SOFTMAX_SCALE) {
  if (!values.length) return [];
  let max = -Infinity;
  for (const v of values) if (scale * v > max) max = scale * v;
  const exps = values.map((v) => Math.exp(scale * v - max));
  const sum = exps.reduce((s, v) => s + v, 0);
  return exps.map((v) => (sum > 0 ? v / sum : 0));
}

export function entropyBits(probs) {
  let h = 0;
  for (const p of probs) if (p > 0) h -= p * Math.log2(p);
  return h;
}

/**
 * Full calibration table for one image against N prompts.
 * softmax: card-style (scale × cos).softmax; sigmoid: SigLIP-style independent σ(scale·cos + bias).
 */
export function calibrateScores(cosines, tags, {
  softmaxScale = CARD_SOFTMAX_SCALE,
  sigmoidScale = LOGIT_SCALE,
  sigmoidBias = LOGIT_BIAS,
} = {}) {
  if (cosines.length !== tags.length) throw new Error("cosines/tags length mismatch");
  const soft = softmaxScaled(cosines, softmaxScale);
  const rows = cosines.map((c, i) => {
    const logit = siglipLogit(c, sigmoidScale, sigmoidBias);
    return {
      id: tags[i].id,
      label: tags[i].label,
      prompt: tags[i].prompt,
      cosine: c,
      logit,
      sigmoid: sigmoid(logit),
      softmax: soft[i],
    };
  });
  const ranked = [...rows].sort((a, b) => b.cosine - a.cosine);
  ranked.forEach((r, i) => {
    r.rank = i + 1;
  });
  const top = ranked[0];
  const second = ranked[1] || null;
  return {
    rows,
    ranked,
    top,
    marginPp: second ? (top.softmax - second.softmax) * 100 : top.softmax * 100,
    cosineGap: second ? top.cosine - second.cosine : 0,
    entropyBits: entropyBits(soft),
    maxEntropyBits: Math.log2(Math.max(1, rows.length)),
    nanCount:
      countNonFinite(cosines) +
      countNonFinite(rows.map((r) => r.sigmoid)) +
      countNonFinite(soft),
    softmaxScale,
    sigmoidScale,
    sigmoidBias,
  };
}

export const TEMPERATURE_SWEEP = Object.freeze([10, 30, 60, LOGIT_SCALE, 100, 150]);
export const BIAS_SWEEP = Object.freeze([0, -5, -10, -15]);

/** Sweep softmax scale + sigmoid bias to show how calibration changes, not the ranking. */
export function temperatureSweep(cosines, tags, scales = TEMPERATURE_SWEEP) {
  return scales.map((s) => {
    const cal = calibrateScores(cosines, tags, { softmaxScale: s });
    return {
      scale: s,
      top: cal.top.label,
      topProbPct: cal.top.softmax * 100,
      marginPp: cal.marginPp,
      entropyBits: cal.entropyBits,
    };
  });
}

export function biasSweep(cosines, tags, biases = BIAS_SWEEP, scale = LOGIT_SCALE) {
  return biases.map((b) => {
    const cal = calibrateScores(cosines, tags, { sigmoidBias: b, sigmoidScale: scale });
    const above = cal.rows.filter((r) => r.sigmoid >= 0.5).length;
    return {
      bias: b,
      topSigmoidPct: cal.top.sigmoid * 100,
      meanSigmoidPct: (cal.rows.reduce((s, r) => s + r.sigmoid, 0) / cal.rows.length) * 100,
      tagsAboveHalf: above,
    };
  });
}

/** Per-group independent softmax for compositional attribute probes. */
export function scoreAttributeGroups(cosines, groups, softmaxScale = CARD_SOFTMAX_SCALE) {
  const { index } = flattenGroupPrompts(groups);
  if (cosines.length !== index.length) throw new Error("attribute cosine count mismatch");
  return groups.map((g) => {
    const entries = index.filter((e) => e.groupId === g.id);
    const cos = entries.map((e) => cosines[e.at]);
    const probs = softmaxScaled(cos, softmaxScale);
    const options = g.options.map((o, i) => ({
      id: o.id,
      label: o.label,
      cosine: cos[i],
      prob: probs[i],
    }));
    const sorted = [...options].sort((a, b) => b.prob - a.prob);
    return {
      id: g.id,
      label: g.label,
      options,
      winner: sorted[0],
      runnerUp: sorted[1] || null,
      marginPp: sorted[1] ? (sorted[0].prob - sorted[1].prob) * 100 : sorted[0].prob * 100,
      entropyBits: entropyBits(probs),
    };
  });
}

/** Build a structured catalog facet record from per-facet group scores. */
export function buildFacetRecord({ sku, name, groupScores, visionMs = 0, nanCount = 0, minMarginPp = 8 }) {
  const facets = {};
  let weakest = Infinity;
  for (const g of groupScores) {
    facets[g.id] = {
      value: g.winner.label,
      confidencePct: +(g.winner.prob * 100).toFixed(1),
      marginPp: +g.marginPp.toFixed(1),
      runnerUp: g.runnerUp ? g.runnerUp.label : null,
    };
    weakest = Math.min(weakest, g.marginPp);
  }
  const readiness = nanCount > 0 ? "Error" : weakest >= minMarginPp ? "Auto-Tagged" : "Needs-Review";
  return {
    sku: sanitizeText(sku, 40),
    name: sanitizeText(name, 80),
    facets,
    weakestMarginPp: Number.isFinite(weakest) ? +weakest.toFixed(1) : 0,
    readiness,
    visionMs,
    nanCount,
  };
}

// ── Stress-regime pixel transforms (pure RGBA in, RGBA out, same frame size) ──────────────────────

const PAPER = [240, 236, 228];

function sampleBilinear(src, sw, sh, x, y, out, o) {
  const x0 = Math.max(0, Math.min(sw - 1, Math.floor(x)));
  const y0 = Math.max(0, Math.min(sh - 1, Math.floor(y)));
  const x1 = Math.min(sw - 1, x0 + 1);
  const y1 = Math.min(sh - 1, y0 + 1);
  const fx = Math.max(0, Math.min(1, x - x0));
  const fy = Math.max(0, Math.min(1, y - y0));
  for (let c = 0; c < 4; c++) {
    const a = src[(y0 * sw + x0) * 4 + c];
    const b = src[(y0 * sw + x1) * 4 + c];
    const d = src[(y1 * sw + x0) * 4 + c];
    const e = src[(y1 * sw + x1) * 4 + c];
    out[o + c] = (a * (1 - fx) + b * fx) * (1 - fy) + (d * (1 - fx) + e * fx) * fy;
  }
}

export function resizeBilinear(src, sw, sh, dw, dh) {
  const out = new Uint8ClampedArray(dw * dh * 4);
  const sx = sw / dw;
  const sy = sh / dh;
  for (let y = 0; y < dh; y++) {
    for (let x = 0; x < dw; x++) {
      sampleBilinear(src, sw, sh, (x + 0.5) * sx - 0.5, (y + 0.5) * sy - 0.5, out, (y * dw + x) * 4);
    }
  }
  return out;
}

export function resizeBox(src, sw, sh, dw, dh) {
  const out = new Uint8ClampedArray(dw * dh * 4);
  for (let y = 0; y < dh; y++) {
    const ys = Math.floor((y * sh) / dh);
    const ye = Math.max(ys + 1, Math.floor(((y + 1) * sh) / dh));
    for (let x = 0; x < dw; x++) {
      const xs = Math.floor((x * sw) / dw);
      const xe = Math.max(xs + 1, Math.floor(((x + 1) * sw) / dw));
      const acc = [0, 0, 0, 0];
      let n = 0;
      for (let yy = ys; yy < ye; yy++) {
        for (let xx = xs; xx < xe; xx++) {
          const i = (yy * sw + xx) * 4;
          acc[0] += src[i];
          acc[1] += src[i + 1];
          acc[2] += src[i + 2];
          acc[3] += src[i + 3];
          n += 1;
        }
      }
      const o = (y * dw + x) * 4;
      for (let c = 0; c < 4; c++) out[o + c] = acc[c] / n;
    }
  }
  return out;
}

export function applyFashionStress(rgba, width, height, regimeId, { background = null } = {}) {
  const w = width;
  const h = height;
  if (regimeId === "grayscale") {
    const out = new Uint8ClampedArray(rgba.length);
    for (let i = 0; i < w * h; i++) {
      const o = i * 4;
      const y = 0.2126 * rgba[o] + 0.7152 * rgba[o + 1] + 0.0722 * rgba[o + 2];
      out[o] = y;
      out[o + 1] = y;
      out[o + 2] = y;
      out[o + 3] = 255;
    }
    return { rgba: out, width: w, height: h };
  }
  if (regimeId === "macro-crop") {
    const cw = Math.max(4, Math.round(w * 0.4));
    const ch = Math.max(4, Math.round(h * 0.4));
    const sx0 = Math.round((w - cw) / 2);
    const sy0 = Math.round((h - ch) / 2);
    const out = new Uint8ClampedArray(w * h * 4);
    const fx = cw / w;
    const fy = ch / h;
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        sampleBilinear(rgba, w, h, sx0 + (x + 0.5) * fx - 0.5, sy0 + (y + 0.5) * fy - 0.5, out, (y * w + x) * 4);
      }
    }
    return { rgba: out, width: w, height: h, cropRect: { sx: sx0, sy: sy0, sw: cw, sh: ch } };
  }
  if (regimeId === "rotate-15") {
    const out = new Uint8ClampedArray(w * h * 4);
    const ang = (15 * Math.PI) / 180;
    const cos = Math.cos(ang);
    const sin = Math.sin(ang);
    const cx = (w - 1) / 2;
    const cy = (h - 1) / 2;
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const dx = x - cx;
        const dy = y - cy;
        const sx = cos * dx + sin * dy + cx;
        const sy = -sin * dx + cos * dy + cy;
        const o = (y * w + x) * 4;
        if (sx < 0 || sy < 0 || sx > w - 1 || sy > h - 1) {
          out[o] = PAPER[0];
          out[o + 1] = PAPER[1];
          out[o + 2] = PAPER[2];
          out[o + 3] = 255;
        } else {
          sampleBilinear(rgba, w, h, sx, sy, out, o);
        }
      }
    }
    return { rgba: out, width: w, height: h };
  }
  if (regimeId === "low-res") {
    const scale = 96 / Math.max(w, h);
    const dw = Math.max(8, Math.round(w * scale));
    const dh = Math.max(8, Math.round(h * scale));
    const small = resizeBox(rgba, w, h, dw, dh);
    return { rgba: resizeBilinear(small, dw, dh, w, h), width: w, height: h, lowRes: { width: dw, height: dh } };
  }
  if (regimeId === "street") {
    let out;
    if (background?.rgba) {
      out = resizeBilinear(background.rgba, background.width, background.height, w, h);
    } else {
      out = new Uint8ClampedArray(w * h * 4);
      for (let y = 0; y < h; y++) {
        for (let x = 0; x < w; x++) {
          const o = (y * w + x) * 4;
          const stripe = ((x >> 3) + (y >> 4)) % 3;
          out[o] = 90 + stripe * 40;
          out[o + 1] = 84 + stripe * 30;
          out[o + 2] = 78 + stripe * 22;
          out[o + 3] = 255;
        }
      }
    }
    const pw = Math.max(4, Math.round(w * 0.58));
    const ph = Math.max(4, Math.round(h * 0.58));
    const small = resizeBilinear(rgba, w, h, pw, ph);
    const ox = Math.round((w - pw) / 2);
    const oy = Math.round(h - ph - h * 0.06);
    for (let y = 0; y < ph; y++) {
      for (let x = 0; x < pw; x++) {
        const s = (y * pw + x) * 4;
        const o = ((oy + y) * w + (ox + x)) * 4;
        out[o] = small[s];
        out[o + 1] = small[s + 1];
        out[o + 2] = small[s + 2];
        out[o + 3] = 255;
      }
    }
    return { rgba: out, width: w, height: h, pasteRect: { x: ox, y: oy, w: pw, h: ph } };
  }
  throw new Error(`Unknown stress regime: ${regimeId}`);
}

/** Compare baseline vs stressed scoring for one regime. */
export function computeStressRow({ regime, baseline, stressed, baseEmbedding, stressEmbedding, targetId = null, visionMs = 0 }) {
  const baseTop = baseline.top;
  const stressedTop = stressed.top;
  const pick = targetId || baseTop.id;
  const baseTarget = baseline.rows.find((r) => r.id === pick);
  const stressTarget = stressed.rows.find((r) => r.id === pick);
  const stressRank = stressed.ranked.findIndex((r) => r.id === pick) + 1;
  const embCos = baseEmbedding && stressEmbedding ? cosineSimilarity(baseEmbedding, stressEmbedding) : null;
  return {
    id: regime.id,
    label: regime.label,
    baselineTop: baseTop.label,
    stressedTop: stressedTop.label,
    rank1Retained: stressedTop.id === baseTop.id,
    trackedLabel: baseTarget ? baseTarget.label : pick,
    trackedRank: stressRank,
    trackedProbPct: stressTarget ? stressTarget.softmax * 100 : 0,
    probDeltaPp: baseTarget && stressTarget ? (stressTarget.softmax - baseTarget.softmax) * 100 : 0,
    cosineDelta: baseTarget && stressTarget ? stressTarget.cosine - baseTarget.cosine : 0,
    embeddingCosine: embCos,
    visionMs,
    nanCount: stressed.nanCount,
  };
}

export function summarizeStress(rows) {
  const n = rows.length || 1;
  return {
    retained: rows.filter((r) => r.rank1Retained).length,
    total: rows.length,
    retentionPct: (rows.filter((r) => r.rank1Retained).length / n) * 100,
    meanEmbeddingCosine: rows.reduce((s, r) => s + (r.embeddingCosine ?? 0), 0) / n,
    meanProbDeltaPp: rows.reduce((s, r) => s + r.probDeltaPp, 0) / n,
    nanCount: rows.reduce((s, r) => s + (r.nanCount || 0), 0),
  };
}

// ── Multi-model: background stripping from a SegFormer class map ─────────────────────────────────

// Which SegFormer-B0 Clothes classes carry each garment tag (target-isolation mode).
export const TARGET_SEG_CLASSES = Object.freeze({
  oxford: [4],
  tee: [4],
  blazer: [4],
  hoodie: [4],
  denim: [4],
  running: [9, 10],
  canvas: [9, 10],
  boot: [9, 10],
  skirt: [5],
  dress: [7],
  chinos: [6],
  tote: [16],
});

export function segClassesForTarget(targetId, mode = "target") {
  if (mode === "target" && TARGET_SEG_CLASSES[targetId]) return TARGET_SEG_CLASSES[targetId];
  return SEG_GARMENT_INDICES;
}

/**
 * Garment mask from a class map: keep pixels of `classIndices` that belong to 4-connected components
 * at least `minFrac` the size of the largest one (drops stray pedestrians' clothes in busy scenes,
 * keeps both shoes of a pair).
 */
export function garmentComponentMask(classMap, width, height, classIndices = SEG_GARMENT_INDICES, minFrac = 0.25) {
  const allowed = new Uint8Array(256);
  for (const i of classIndices) allowed[i] = 1;
  const total = width * height;
  const labels = new Int32Array(total);
  const stack = new Int32Array(total);
  const sizes = [0];
  let next = 0;
  let classPixels = 0;
  for (let p = 0; p < total; p++) {
    if (!allowed[classMap[p]]) continue;
    classPixels += 1;
    if (labels[p]) continue;
    next += 1;
    let size = 0;
    let sp = 0;
    stack[sp++] = p;
    labels[p] = next;
    while (sp > 0) {
      const q = stack[--sp];
      size += 1;
      const x = q % width;
      const y = (q - x) / width;
      if (x > 0) { const n = q - 1; if (!labels[n] && allowed[classMap[n]]) { labels[n] = next; stack[sp++] = n; } }
      if (x < width - 1) { const n = q + 1; if (!labels[n] && allowed[classMap[n]]) { labels[n] = next; stack[sp++] = n; } }
      if (y > 0) { const n = q - width; if (!labels[n] && allowed[classMap[n]]) { labels[n] = next; stack[sp++] = n; } }
      if (y < height - 1) { const n = q + width; if (!labels[n] && allowed[classMap[n]]) { labels[n] = next; stack[sp++] = n; } }
    }
    sizes.push(size);
  }
  const largest = Math.max(0, ...sizes);
  const keepLabel = sizes.map((s) => s > 0 && s >= largest * minFrac);
  const mask = new Uint8Array(total);
  let kept = 0;
  for (let p = 0; p < total; p++) {
    if (labels[p] && keepLabel[labels[p]]) {
      mask[p] = 1;
      kept += 1;
    }
  }
  return {
    mask,
    keptPixels: kept,
    classPixels,
    components: next,
    keptComponents: keepLabel.filter(Boolean).length,
    largestComponent: largest,
  };
}

/**
 * Replace every non-mask pixel with neutral SigLIP gray (127.5 ≈ 0 after (x/255-0.5)/0.5), then
 * crop to the mask bbox with padding and square-pad so the 224px squash resize keeps proportions.
 */
export function stripBackground({ rgba, width, height, mask, fill = 128, padFrac = 0.08 }) {
  let xmin = width;
  let ymin = height;
  let xmax = -1;
  let ymax = -1;
  let kept = 0;
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      if (mask[y * width + x]) {
        kept += 1;
        if (x < xmin) xmin = x;
        if (x > xmax) xmax = x;
        if (y < ymin) ymin = y;
        if (y > ymax) ymax = y;
      }
    }
  }
  if (kept === 0) {
    throw new Error("Stage 1 found no garment pixels to isolate — try another scene or upload.");
  }
  const bw = xmax - xmin + 1;
  const bh = ymax - ymin + 1;
  const side = Math.ceil(Math.max(bw, bh) * (1 + padFrac * 2));
  const out = new Uint8ClampedArray(side * side * 4);
  out.fill(fill);
  const ox = Math.floor((side - bw) / 2);
  const oy = Math.floor((side - bh) / 2);
  for (let y = 0; y < bh; y++) {
    for (let x = 0; x < bw; x++) {
      const sp = (ymin + y) * width + (xmin + x);
      const o = ((oy + y) * side + (ox + x)) * 4;
      if (mask[sp]) {
        out[o] = rgba[sp * 4];
        out[o + 1] = rgba[sp * 4 + 1];
        out[o + 2] = rgba[sp * 4 + 2];
      }
      out[o + 3] = 255;
    }
  }
  for (let i = 3; i < out.length; i += 4) out[i] = 255;
  return {
    rgba: out,
    width: side,
    height: side,
    bbox: { xmin, ymin, xmax, ymax },
    keptPct: (kept / (width * height)) * 100,
  };
}

/** Target-apparel margin: target softmax minus best non-target softmax (pp). */
export function targetMargin(calibration, targetId) {
  const target = calibration.rows.find((r) => r.id === targetId);
  if (!target) return { targetId, marginPp: 0, targetProbPct: 0, rival: null, rank: 0 };
  let rival = null;
  for (const r of calibration.rows) {
    if (r.id === targetId) continue;
    if (!rival || r.softmax > rival.softmax) rival = r;
  }
  return {
    targetId,
    targetLabel: target.label,
    targetProbPct: target.softmax * 100,
    rival: rival ? rival.label : null,
    rivalProbPct: rival ? rival.softmax * 100 : 0,
    marginPp: (target.softmax - (rival ? rival.softmax : 0)) * 100,
    cosine: target.cosine,
    rank: calibration.ranked.findIndex((r) => r.id === targetId) + 1,
  };
}

export function computeMarginLift(rawCal, isoCal, targetId) {
  const raw = targetMargin(rawCal, targetId);
  const iso = targetMargin(isoCal, targetId);
  return {
    targetId,
    targetLabel: raw.targetLabel || iso.targetLabel,
    raw,
    isolated: iso,
    liftPp: iso.marginPp - raw.marginPp,
    cosineLift: (iso.cosine ?? 0) - (raw.cosine ?? 0),
    lifted: iso.marginPp > raw.marginPp,
  };
}

// ── Upload validation ────────────────────────────────────────────────────────────────────────────

export function validateImageDimensions(width, height) {
  if (!Number.isFinite(width) || !Number.isFinite(height) || width < 8 || height < 8 || width > 8192 || height > 8192) {
    throw new Error(`Invalid image dimensions ${width}×${height} (must be 8–8192 px).`);
  }
}

export function validateUploadMeta({ name = "", type = "", size = 0 }) {
  if (size > MAX_UPLOAD_BYTES) throw new Error(`File "${sanitizeText(name, 60)}" exceeds the 25 MB browser limit.`);
  const hasImageMime = typeof type === "string" && type.startsWith("image/");
  const hasImageExt = /\.(png|jpe?g|webp|avif|gif|bmp)$/i.test(name);
  if (!hasImageMime && !hasImageExt) {
    throw new Error(
      `Unsupported file "${sanitizeText(name, 60)}" (${type || "unknown MIME"}). Choose a PNG, JPEG, WebP or AVIF image.`,
    );
  }
  return true;
}

// ── OWASP formula-safe CSV ───────────────────────────────────────────────────────────────────────

export function csvCell(value) {
  let s = value == null ? "" : String(value);
  if (/^[=+\-@\t\r]/.test(s)) s = `'${s}`;
  if (/[",\n\r]/.test(s)) s = `"${s.replace(/"/g, '""')}"`;
  return s;
}

export function toCsv(header, rows) {
  return [header.map(csvCell).join(","), ...rows.map((r) => r.map(csvCell).join(","))].join("\n") + "\n";
}

export function formatScoresCsv(calibration, source = "") {
  return toCsv(
    ["source", "rank", "tag", "prompt", "cosine", "logit", "sigmoid_pct", "softmax_pct"],
    calibration.ranked.map((r) => [
      source,
      r.rank,
      r.label,
      r.prompt,
      r.cosine.toFixed(5),
      r.logit.toFixed(3),
      (r.sigmoid * 100).toFixed(2),
      (r.softmax * 100).toFixed(2),
    ]),
  );
}

export function formatCatalogCsv(records) {
  return toCsv(
    ["sku", "name", "category", "category_pct", "colour", "colour_pct", "material", "material_pct", "occasion", "occasion_pct", "weakest_margin_pp", "readiness", "vision_ms", "nan_count"],
    records.map((r) => [
      r.sku,
      r.name,
      r.facets.category?.value,
      r.facets.category?.confidencePct,
      r.facets.color?.value,
      r.facets.color?.confidencePct,
      r.facets.material?.value,
      r.facets.material?.confidencePct,
      r.facets.occasion?.value,
      r.facets.occasion?.confidencePct,
      r.weakestMarginPp,
      r.readiness,
      r.visionMs,
      r.nanCount,
    ]),
  );
}

export function formatStressCsv(rows) {
  return toCsv(
    ["regime", "baseline_top", "stressed_top", "rank1_retained", "tracked_tag", "tracked_rank", "tracked_prob_pct", "prob_delta_pp", "cosine_delta", "embedding_cosine", "vision_ms", "nan_count"],
    rows.map((r) => [
      r.label,
      r.baselineTop,
      r.stressedTop,
      r.rank1Retained ? "yes" : "no",
      r.trackedLabel,
      r.trackedRank,
      r.trackedProbPct.toFixed(2),
      r.probDeltaPp.toFixed(2),
      r.cosineDelta.toFixed(5),
      r.embeddingCosine == null ? "" : r.embeddingCosine.toFixed(5),
      r.visionMs,
      r.nanCount,
    ]),
  );
}

export function formatMultiCsv(lift, rawCal, isoCal) {
  const rows = rawCal.rows.map((r) => {
    const iso = isoCal.rows.find((x) => x.id === r.id);
    return [
      r.label,
      (r.softmax * 100).toFixed(2),
      iso ? (iso.softmax * 100).toFixed(2) : "",
      iso ? ((iso.softmax - r.softmax) * 100).toFixed(2) : "",
      r.cosine.toFixed(5),
      iso ? iso.cosine.toFixed(5) : "",
    ];
  });
  rows.push([`target-margin-lift ${lift.targetLabel}`, lift.raw.marginPp.toFixed(2), lift.isolated.marginPp.toFixed(2), lift.liftPp.toFixed(2), "", ""]);
  return toCsv(["tag", "raw_whole_image_pct", "garment_isolated_pct", "delta_pp", "raw_cosine", "isolated_cosine"], rows);
}
