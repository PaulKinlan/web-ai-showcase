// Pure core engine for Xenova/segformer_b0_clothes (zero DOM / browser dependencies; Node 22 testable).
//
// Grounded model constants, 18-class ATR human-parsing taxonomy, 5-group Super-Category rollup,
// exact Björn Ottosson sRGB <-> Oklab <-> OKLCH garment tint math with locked body/background guards,
// confidence-threshold & spatial-resolution ablation summaries, multi-item e-commerce SKU manifest
// builders, 5-perturbation wardrobe robustness transforms + spatially-aligned garment IoU metrics,
// Stage-1 isolated garment crop box calculator, and OWASP-safe CSV/JSON formatters.

export const MODEL_ID = "Xenova/segformer_b0_clothes";
export const UPSTREAM_ID = "mattmdjaga/segformer_b0_clothes";
export const MODEL_REVISION = "a2489ea8e7ec1ee912190546bad31a4906ccca76";
export const TASK = "image-segmentation";
export const MODALITY = "vision";
export const FAMILY = "segformer-b0-clothes";
export const BACKEND = "wasm";
export const RUNTIME = "transformers.js";
export const DTYPE = "q8";
export const ONNX_FILE = "onnx/model_quantized.onnx";
export const ONNX_BYTES = 4384537;
export const CONFIG_BYTES = 1721 + 374;
export const TOTAL_BYTES = ONNX_BYTES + CONFIG_BYTES;
export const MODEL_SIZE_MB = 4.4;
export const LICENSE = "mit";

// Paired Stage 2 model on multi-model/ (reusing built models/fashion-clip/worker.js)
export const FASHION_CLIP_MODEL_ID = "patrickjohncyh/fashion-clip";
export const FASHION_CLIP_REVISION = "7e3ba62ce16b379a1ab479346b66f192e76f51b7";
export const FASHION_CLIP_DTYPE = "fp32";
export const FASHION_CLIP_ONNX_BYTES = 605804513;
export const FASHION_CLIP_SIZE_MB = 609.4;
export const COMBINED_MULTI_SIZE_MB = 613.8;

export const MAX_UPLOAD_BYTES = 25 * 1024 * 1024;
export const RESOLUTION_PRESETS = Object.freeze([256, 384, 512]);

// Exact 18 id2label classes from Xenova/segformer_b0_clothes config.json (indices 0..17)
export const CLOTHES_CLASSES = Object.freeze([
  { index: 0, label: "Background", pretty: "Background", superId: "background", garment: false, rgb: [148, 144, 136] },
  { index: 1, label: "Hat", pretty: "Hat", superId: "accessories", garment: true, rgb: [92, 118, 178] },
  { index: 2, label: "Hair", pretty: "Hair", superId: "background", garment: false, rgb: [120, 108, 98] },
  { index: 3, label: "Sunglasses", pretty: "Sunglasses", superId: "accessories", garment: true, rgb: [56, 136, 154] },
  { index: 4, label: "Upper-clothes", pretty: "Upper clothes", superId: "top", garment: true, rgb: [63, 79, 214] },
  { index: 5, label: "Skirt", pretty: "Skirt", superId: "bottom", garment: true, rgb: [176, 74, 126] },
  { index: 6, label: "Pants", pretty: "Pants", superId: "bottom", garment: true, rgb: [38, 140, 104] },
  { index: 7, label: "Dress", pretty: "Dress", superId: "top", garment: true, rgb: [198, 92, 52] },
  { index: 8, label: "Belt", pretty: "Belt", superId: "accessories", garment: true, rgb: [122, 82, 152] },
  { index: 9, label: "Left-shoe", pretty: "Left shoe", superId: "footwear", garment: true, rgb: [138, 92, 50] },
  { index: 10, label: "Right-shoe", pretty: "Right shoe", superId: "footwear", garment: true, rgb: [164, 112, 62] },
  { index: 11, label: "Face", pretty: "Face", superId: "background", garment: false, rgb: [144, 126, 114] },
  { index: 12, label: "Left-leg", pretty: "Left leg", superId: "background", garment: false, rgb: [136, 122, 110] },
  { index: 13, label: "Right-leg", pretty: "Right leg", superId: "background", garment: false, rgb: [128, 114, 104] },
  { index: 14, label: "Left-arm", pretty: "Left arm", superId: "background", garment: false, rgb: [140, 128, 118] },
  { index: 15, label: "Right-arm", pretty: "Right arm", superId: "background", garment: false, rgb: [132, 120, 112] },
  { index: 16, label: "Bag", pretty: "Bag", superId: "accessories", garment: true, rgb: [186, 134, 38] },
  { index: 17, label: "Scarf", pretty: "Scarf", superId: "accessories", garment: true, rgb: [188, 58, 66] },
]);

export const CLASS_INDEX_BY_LABEL = new Map(CLOTHES_CLASSES.map((c) => [c.label, c.index]));
export const GARMENT_CLASS_INDICES = new Set(CLOTHES_CLASSES.filter((c) => c.garment).map((c) => c.index));
export const LOCKED_CLASS_INDICES = new Set(CLOTHES_CLASSES.filter((c) => !c.garment).map((c) => c.index));

// 5-group Super-Category rollup for Basics taxonomy ablation
export const SUPER_CATEGORIES = Object.freeze([
  { id: "top", label: "Top", indices: [4, 7], rgb: [63, 79, 214] },
  { id: "bottom", label: "Bottom", indices: [5, 6], rgb: [38, 140, 104] },
  { id: "footwear", label: "Footwear", indices: [9, 10], rgb: [148, 98, 54] },
  { id: "accessories", label: "Accessories", indices: [1, 3, 8, 16, 17], rgb: [186, 134, 38] },
  { id: "background", label: "Background", indices: [0, 2, 11, 12, 13, 14, 15], rgb: [138, 132, 124] },
]);

export const SUPER_BY_CLASS = CLOTHES_CLASSES.map((c) => SUPER_CATEGORIES.find((s) => s.id === c.superId));

// Curated OKLCH dye swatches for Overview garment tinting
export const OKLCH_SWATCHES = Object.freeze([
  { id: "indigo", label: "Indigo", hue: 262, chroma: 0.14, lightnessShift: -0.02 },
  { id: "terracotta", label: "Terracotta", hue: 38, chroma: 0.15, lightnessShift: 0.02 },
  { id: "olive", label: "Olive", hue: 122, chroma: 0.095, lightnessShift: -0.02 },
  { id: "oxblood", label: "Oxblood", hue: 18, chroma: 0.14, lightnessShift: -0.08 },
  { id: "cobalt", label: "Cobalt", hue: 254, chroma: 0.2, lightnessShift: 0.0 },
  { id: "camel", label: "Camel", hue: 72, chroma: 0.11, lightnessShift: 0.08 },
  { id: "sage", label: "Sage", hue: 148, chroma: 0.08, lightnessShift: 0.06 },
  { id: "obsidian", label: "Obsidian", hue: 250, chroma: 0.015, lightnessShift: -0.22 },
]);

// Rights-safe starter wardrobe scenes: zero new raster binaries, zero identifiable faces.
// Combines first-party procedural headless tailor forms with existing ledgered media/assets/* items.
export const WARDROBE_SCENES = Object.freeze([
  {
    id: "atelier-blazer",
    sku: "SKU-ATL-101",
    label: "Atelier Blazer",
    kind: "procedural",
    width: 512,
    height: 640,
    file: null,
    alt: "Headless atelier tailor form wearing a navy tailored blazer, olive chinos, knit hat, russet scarf, saddle belt, cognac leather tote, and espresso lace-up boots",
    categoryHint: "Tailored Capsule",
  },
  {
    id: "fashion-shirt",
    sku: "SKU-TEE-204",
    label: "Graphic Tee",
    kind: "asset",
    file: "media/assets/fashion-shirt.webp",
    alt: "White signed netball graphic T-shirt laid flat on a neutral museum backdrop",
    categoryHint: "Athletic Top",
  },
  {
    id: "fashion-sneaker",
    sku: "SKU-SHU-309",
    label: "Heritage Sneaker",
    kind: "asset",
    file: "media/assets/fashion-sneaker.webp",
    alt: "White 1916 Keds Champion canvas sneaker photographed in profile",
    categoryHint: "Archive Footwear",
  },
  {
    id: "gallery-skirt",
    sku: "SKU-SKT-412",
    label: "Gallery Skirt",
    kind: "procedural",
    width: 512,
    height: 640,
    file: null,
    alt: "Headless dress form wearing a camel knit sweater, indigo pleated midi skirt, burgundy knit hat, leather belt, sage crossbody bag, and dark boots",
    categoryHint: "Midi Separates",
  },
  {
    id: "minimal-dress",
    sku: "SKU-DRS-518",
    label: "Atelier Dress",
    kind: "procedural",
    width: 512,
    height: 640,
    file: null,
    alt: "Headless linen dress form wearing a draped terracotta A-line midi dress, woven hat, leather waist belt, charcoal tote, and boots",
    categoryHint: "Occasion Dress",
  },
  {
    id: "people-group-hike",
    sku: "SKU-OUT-625",
    label: "Trail Layers",
    kind: "asset",
    file: "media/assets/people-group-hike.webp",
    alt: "Outdoor hikers walking along a mountain trail in layered tops, hiking pants, hats, and daypacks",
    categoryHint: "Outdoor Outerwear",
  },
]);

export function getWardrobeScene(id) {
  return WARDROBE_SCENES.find((s) => s.id === id) || WARDROBE_SCENES[0];
}

// 5-perturbation wardrobe robustness suite for wild/
export const WILD_PERTURBATIONS = Object.freeze([
  {
    id: "hue-light",
    label: "Hue & Lighting Shift",
    shortLabel: "Hue + Light",
    summary: "Warm tungsten color cast (+36° hue twist) with 0.78× low-key dimming",
  },
  {
    id: "pattern-noise",
    label: "Patterned Texture Noise",
    shortLabel: "Plaid Noise",
    summary: "High-frequency woven tartan check + sensor grain overlaid across garments",
  },
  {
    id: "tight-crop",
    label: "Tight Framing Crop (68%)",
    shortLabel: "Crop 68%",
    summary: "Center 68% framing crop rescaled back — tests partial garment silhouettes",
  },
  {
    id: "occlusion-box",
    label: "Mid-Torso Occlusion Box",
    shortLabel: "Occlusion",
    summary: "Opaque studio placard occluding 22%×22% across upper-mid garment boundary",
  },
  {
    id: "low-res",
    label: "Low-Res Thumbnail (96px)",
    shortLabel: "Low-Res 96px",
    summary: "Downsampled to 96px long edge then upscaled back — tests coarse edges",
  },
]);

// FashionCLIP 2.0 default zero-shot aesthetic / style prompts for multi-model/
export const DEFAULT_FASHION_PROMPTS = Object.freeze([
  "tailored navy blazer preppy menswear jacket",
  "casual white athletic graphic t-shirt jersey",
  "vintage canvas lace-up sneaker footwear",
  "pleated indigo midi skirt knitwear outfit",
  "draped terracotta minimalist linen dress",
  "structured leather crossbody tote bag",
  "rugged outdoor trail hiking outerwear",
  "cozy burgundy wool beanie hat and scarf",
]);

// ── Math & OKLCH Color-Space Helpers ─────────────────────────────────────────

export function clamp(value, min, max) {
  return value < min ? min : value > max ? max : value;
}

export function countNonFinite(arr) {
  let bad = 0;
  for (let i = 0; i < arr.length; i++) {
    if (!Number.isFinite(arr[i])) bad += 1;
  }
  return bad;
}

export function validateImageDimensions(width, height) {
  if (!Number.isFinite(width) || !Number.isFinite(height) || width < 8 || height < 8 || width > 8192 || height > 8192) {
    throw new Error(`Invalid image dimensions: ${width}x${height} (expected 8..8192 px).`);
  }
}

export function srgbChannelToLinear(c) {
  const x = clamp(c, 0, 1);
  return x <= 0.04045 ? x / 12.92 : Math.pow((x + 0.055) / 1.055, 2.4);
}

export function linearChannelToSrgb(c) {
  const x = clamp(c, 0, 1);
  return x <= 0.0031308 ? 12.92 * x : 1.055 * Math.pow(x, 1 / 2.4) - 0.055;
}

export function srgbToOklch(r255, g255, b255) {
  const r = srgbChannelToLinear(r255 / 255);
  const g = srgbChannelToLinear(g255 / 255);
  const b = srgbChannelToLinear(b255 / 255);

  const l = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b;
  const m = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b;
  const s = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b;

  const l_ = Math.cbrt(Math.max(0, l));
  const m_ = Math.cbrt(Math.max(0, m));
  const s_ = Math.cbrt(Math.max(0, s));

  const L = 0.2104542553 * l_ + 0.793617785 * m_ - 0.0040720468 * s_;
  const a = 1.9779984951 * l_ - 2.428592205 * m_ + 0.4505937099 * s_;
  const bOk = 0.0259040371 * l_ + 0.7827717662 * m_ - 0.808675766 * s_;

  const C = Math.hypot(a, bOk);
  let H = (Math.atan2(bOk, a) * 180) / Math.PI;
  if (H < 0) H += 360;
  return { L, C, H };
}

export function oklchToSrgb(L, C, H) {
  const hRad = (((H % 360) + 360) % 360 * Math.PI) / 180;
  const a = C * Math.cos(hRad);
  const bOk = C * Math.sin(hRad);

  const l_ = L + 0.3963377774 * a + 0.2158037573 * bOk;
  const m_ = L - 0.1055613458 * a - 0.0638541728 * bOk;
  const s_ = L - 0.0894841775 * a - 1.291485548 * bOk;

  const l = l_ * l_ * l_;
  const m = m_ * m_ * m_;
  const s = s_ * s_ * s_;

  const rLin = +4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s;
  const gLin = -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s;
  const bLin = -0.0041960863 * l - 0.7034186147 * m + 1.707614701 * s;

  return [
    Math.round(linearChannelToSrgb(rLin) * 255),
    Math.round(linearChannelToSrgb(gLin) * 255),
    Math.round(linearChannelToSrgb(bLin) * 255),
  ];
}

export function swatchCssRgb(swatch) {
  const baseL = clamp(0.54 + (swatch.lightnessShift || 0) * 0.85, 0.18, 0.88);
  const [r, g, b] = oklchToSrgb(baseL, clamp(swatch.chroma ?? 0.12, 0, 0.28), swatch.hue ?? 260);
  return `rgb(${r} ${g} ${b})`;
}

// ── Luminance-Preserving OKLCH Garment Recoloring (Strict Body/BG Lock) ─────

export function applyOklchGarmentTint({
  sourceRgba,
  classMap,
  confMap = null,
  width,
  height,
  selectedClasses,
  tint = { enabled: false, hue: 262, chroma: 0.14, lightnessShift: 0, strength: 0.85 },
  minConfidence = 0,
}) {
  const out = new Uint8ClampedArray(sourceRgba);
  const total = width * height;
  if (!classMap || classMap.length !== total || !tint?.enabled) {
    return { rgba: out, modifiedPixels: 0, lockedPixelsPreserved: total };
  }

  const targetSet = new Set(
    [...(selectedClasses || [])].filter((idx) => GARMENT_CLASS_INDICES.has(idx)),
  );
  if (targetSet.size === 0) {
    return { rgba: out, modifiedPixels: 0, lockedPixelsPreserved: total };
  }

  const strength = clamp(Number(tint.strength ?? 0.85), 0, 1);
  const hue = ((Number(tint.hue ?? 262) % 360) + 360) % 360;
  const chromaBase = clamp(Number(tint.chroma ?? 0.14), 0, 0.28);
  const lShift = clamp(Number(tint.lightnessShift ?? 0), -0.32, 0.32);
  const minConfByte = Math.round(clamp(minConfidence, 0, 1) * 255);

  let modifiedPixels = 0;
  let lockedPixelsPreserved = 0;

  for (let i = 0; i < total; i++) {
    const cls = classMap[i];
    if (!targetSet.has(cls) || (confMap && confMap[i] < minConfByte)) {
      lockedPixelsPreserved += 1;
      continue;
    }

    const o = i * 4;
    const r0 = sourceRgba[o];
    const g0 = sourceRgba[o + 1];
    const b0 = sourceRgba[o + 2];
    const { L: lSrc } = srgbToOklch(r0, g0, b0);

    const L = clamp(lSrc + lShift, 0.06, 0.95);
    const gamutEnvelope = Math.sin(clamp(L, 0.05, 0.95) * Math.PI);
    const targetC = chromaBase * Math.pow(gamutEnvelope, 0.45);
    const [rT, gT, bT] = oklchToSrgb(L, targetC, hue);

    out[o] = Math.round(r0 + (rT - r0) * strength);
    out[o + 1] = Math.round(g0 + (gT - g0) * strength);
    out[o + 2] = Math.round(b0 + (bT - b0) * strength);
    out[o + 3] = sourceRgba[o + 3];
    modifiedPixels += 1;
  }

  return { rgba: out, modifiedPixels, lockedPixelsPreserved };
}

// ── Per-Class Coverage, Bounding Boxes & Super-Category Aggregation ──────────

export function summarizeClassCoverage(classMap, confMap, width, height, { threshold = 0 } = {}) {
  const total = Math.max(1, width * height);
  const minConfByte = Math.round(clamp(threshold, 0, 1) * 255);
  const counts = new Uint32Array(CLOTHES_CLASSES.length);
  const confSums = new Float64Array(CLOTHES_CLASSES.length);
  const boxes = Array.from({ length: CLOTHES_CLASSES.length }, () => ({
    xmin: width,
    ymin: height,
    xmax: -1,
    ymax: -1,
  }));

  let uncertainPixels = 0;
  let confTotal = 0;

  for (let i = 0; i < width * height; i++) {
    const rawCls = classMap[i];
    const confByte = confMap ? confMap[i] : 255;
    confTotal += confByte / 255;

    let cls = rawCls < CLOTHES_CLASSES.length ? rawCls : 0;
    if (cls !== 0 && confByte < minConfByte) {
      uncertainPixels += 1;
      cls = 0;
    }

    counts[cls] += 1;
    confSums[cls] += confByte / 255;

    const x = i % width;
    const y = (i / width) | 0;
    const b = boxes[cls];
    if (x < b.xmin) b.xmin = x;
    if (y < b.ymin) b.ymin = y;
    if (x > b.xmax) b.xmax = x;
    if (y > b.ymax) b.ymax = y;
  }

  const classes = [];
  let garmentPixels = 0;
  let detectedGarmentCount = 0;

  for (const meta of CLOTHES_CLASSES) {
    const px = counts[meta.index];
    const pct = +((100 * px) / total).toFixed(2);
    const meanConf = px > 0 ? +(confSums[meta.index] / px).toFixed(4) : 0;
    const b = boxes[meta.index];
    const bbox = px > 0 ? { xmin: b.xmin, ymin: b.ymin, xmax: b.xmax, ymax: b.ymax } : null;
    if (meta.garment) {
      garmentPixels += px;
      if (px > 0 && pct >= 0.15) detectedGarmentCount += 1;
    }
    if (px > 0) {
      classes.push({
        index: meta.index,
        label: meta.label,
        pretty: meta.pretty,
        superId: meta.superId,
        garment: meta.garment,
        rgb: meta.rgb,
        pixels: px,
        pct,
        meanConf,
        bbox,
      });
    }
  }
  classes.sort((a, b) => b.pixels - a.pixels);

  const superCategories = SUPER_CATEGORIES.map((sc) => {
    let px = 0;
    let cSum = 0;
    for (const idx of sc.indices) {
      px += counts[idx];
      cSum += confSums[idx];
    }
    return {
      id: sc.id,
      label: sc.label,
      rgb: sc.rgb,
      pixels: px,
      pct: +((100 * px) / total).toFixed(2),
      meanConf: px > 0 ? +(cSum / px).toFixed(4) : 0,
      presentClasses: sc.indices
        .filter((idx) => counts[idx] > 0)
        .map((idx) => CLOTHES_CLASSES[idx].label),
    };
  }).sort((a, b) => b.pixels - a.pixels);

  return {
    width,
    height,
    totalPixels: width * height,
    threshold: +clamp(threshold, 0, 1).toFixed(2),
    meanConfidence: +(confTotal / total).toFixed(4),
    garmentPixels,
    garmentCoveragePct: +((100 * garmentPixels) / total).toFixed(2),
    backgroundCoveragePct: +((100 * (total - garmentPixels)) / total).toFixed(2),
    uncertainPixels,
    uncertainPct: +((100 * uncertainPixels) / total).toFixed(2),
    detectedClassCount: classes.length,
    detectedGarmentCount,
    classes,
    superCategories,
  };
}

// ── Build RGBA Mask Overlay (18-Class or 5-Group Super-Category + Threshold) ─

export function buildMaskOverlayRgba(classMap, confMap, width, height, {
  mode = "18-class",
  threshold = 0,
  highlightClass = null,
  opacity = 0.62,
} = {}) {
  const total = width * height;
  const rgba = new Uint8ClampedArray(total * 4);
  const minConfByte = Math.round(clamp(threshold, 0, 1) * 255);
  const baseAlpha = Math.round(clamp(opacity, 0, 1) * 255);

  for (let i = 0; i < total; i++) {
    const rawCls = classMap[i] < CLOTHES_CLASSES.length ? classMap[i] : 0;
    const confByte = confMap ? confMap[i] : 255;
    const cls = rawCls !== 0 && confByte < minConfByte ? 0 : rawCls;

    if (cls === 0) continue;

    const meta = CLOTHES_CLASSES[cls];
    const rgb = mode === "super-category" ? SUPER_BY_CLASS[cls].rgb : meta.rgb;
    const o = i * 4;
    rgba[o] = rgb[0];
    rgba[o + 1] = rgb[1];
    rgba[o + 2] = rgb[2];

    if (highlightClass != null) {
      rgba[o + 3] = cls === highlightClass ? Math.min(255, Math.round(baseAlpha * 1.25)) : Math.round(baseAlpha * 0.22);
    } else if (!meta.garment) {
      rgba[o + 3] = Math.round(baseAlpha * 0.42);
    } else {
      rgba[o + 3] = baseAlpha;
    }
  }
  return rgba;
}

// ── Stage-1 Garment Crop Box & Neutral Studio Isolator (for multi-model/) ────

export function computeGarmentCropRect(classMap, width, height, targetClasses, padRatio = 0.08) {
  const set = new Set(targetClasses && targetClasses.length ? targetClasses : [...GARMENT_CLASS_INDICES]);
  let xmin = width;
  let ymin = height;
  let xmax = -1;
  let ymax = -1;
  let count = 0;

  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) {
      if (set.has(classMap[row + x])) {
        if (x < xmin) xmin = x;
        if (y < ymin) ymin = y;
        if (x > xmax) xmax = x;
        if (y > ymax) ymax = y;
        count += 1;
      }
    }
  }

  if (count === 0) {
    return { sx: 0, sy: 0, sw: width, sh: height, pixelCount: 0, fallbackFull: true };
  }

  const rawW = xmax - xmin + 1;
  const rawH = ymax - ymin + 1;
  const padX = Math.round(rawW * padRatio);
  const padY = Math.round(rawH * padRatio);
  const sx = Math.max(0, xmin - padX);
  const sy = Math.max(0, ymin - padY);
  const ex = Math.min(width - 1, xmax + padX);
  const ey = Math.min(height - 1, ymax + padY);

  return {
    sx,
    sy,
    sw: Math.max(1, ex - sx + 1),
    sh: Math.max(1, ey - sy + 1),
    pixelCount: count,
    fallbackFull: false,
  };
}

export function extractIsolatedGarmentRgba({ sourceRgba, classMap, width, height, targetClasses, bgRgb = [245, 241, 233] }) {
  const set = new Set(targetClasses && targetClasses.length ? targetClasses : [...GARMENT_CLASS_INDICES]);
  const rect = computeGarmentCropRect(classMap, width, height, [...set]);
  const out = new Uint8ClampedArray(rect.sw * rect.sh * 4);

  for (let y = 0; y < rect.sh; y++) {
    const sy = rect.sy + y;
    for (let x = 0; x < rect.sw; x++) {
      const sx = rect.sx + x;
      const srcIdx = sy * width + sx;
      const dstO = (y * rect.sw + x) * 4;
      if (rect.fallbackFull || set.has(classMap[srcIdx])) {
        const srcO = srcIdx * 4;
        out[dstO] = sourceRgba[srcO];
        out[dstO + 1] = sourceRgba[srcO + 1];
        out[dstO + 2] = sourceRgba[srcO + 2];
        out[dstO + 3] = 255;
      } else {
        out[dstO] = bgRgb[0];
        out[dstO + 1] = bgRgb[1];
        out[dstO + 2] = bgRgb[2];
        out[dstO + 3] = 255;
      }
    }
  }

  return { rgba: out, width: rect.sw, height: rect.sh, rect };
}

// ── 5-Perturbation Wardrobe Robustness Transforms (Deterministic RGBA) ───────

export function computeCropWindow(width, height, frac = 0.68) {
  const sw = Math.max(16, Math.round(width * frac));
  const sh = Math.max(16, Math.round(height * frac));
  const sx = Math.floor((width - sw) / 2);
  const sy = Math.floor((height - sh) / 2);
  return { sx, sy, sw, sh };
}

export function applyWardrobePerturbation(sourceRgba, width, height, perturbationId) {
  const total = width * height;
  const out = new Uint8ClampedArray(total * 4);

  if (perturbationId === "hue-light") {
    for (let i = 0; i < total; i++) {
      const o = i * 4;
      const { L, C, H } = srgbToOklch(sourceRgba[o], sourceRgba[o + 1], sourceRgba[o + 2]);
      const shiftedL = clamp(L * 0.78 + 0.04, 0.03, 0.96);
      const shiftedC = clamp(C * 1.12, 0, 0.28);
      const [r, g, b] = oklchToSrgb(shiftedL, shiftedC, (H + 36) % 360);
      out[o] = r;
      out[o + 1] = g;
      out[o + 2] = b;
      out[o + 3] = sourceRgba[o + 3];
    }
    return { rgba: out, width, height, cropRect: null };
  }

  if (perturbationId === "pattern-noise") {
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const i = y * width + x;
        const o = i * 4;
        const stripeX = Math.sin(x * 0.42) * 26;
        const stripeY = Math.cos(y * 0.42) * 26;
        const grain = (((x * 37 + y * 73) ^ (x * y)) & 31) - 16;
        const deltaR = stripeX + grain;
        const deltaG = (stripeX - stripeY) * 0.65 + grain;
        const deltaB = -stripeY + grain;
        out[o] = clamp(Math.round(sourceRgba[o] + deltaR), 0, 255);
        out[o + 1] = clamp(Math.round(sourceRgba[o + 1] + deltaG), 0, 255);
        out[o + 2] = clamp(Math.round(sourceRgba[o + 2] + deltaB), 0, 255);
        out[o + 3] = sourceRgba[o + 3];
      }
    }
    return { rgba: out, width, height, cropRect: null };
  }

  if (perturbationId === "tight-crop") {
    const cropRect = computeCropWindow(width, height, 0.68);
    for (let y = 0; y < height; y++) {
      const sy = clamp(Math.floor(cropRect.sy + (y / Math.max(1, height - 1)) * (cropRect.sh - 1)), 0, height - 1);
      for (let x = 0; x < width; x++) {
        const sx = clamp(Math.floor(cropRect.sx + (x / Math.max(1, width - 1)) * (cropRect.sw - 1)), 0, width - 1);
        const so = (sy * width + sx) * 4;
        const do_ = (y * width + x) * 4;
        out[do_] = sourceRgba[so];
        out[do_ + 1] = sourceRgba[so + 1];
        out[do_ + 2] = sourceRgba[so + 2];
        out[do_ + 3] = sourceRgba[so + 3];
      }
    }
    return { rgba: out, width, height, cropRect };
  }

  if (perturbationId === "occlusion-box") {
    out.set(sourceRgba);
    const bx0 = Math.round(width * 0.39);
    const bx1 = Math.round(width * 0.61);
    const by0 = Math.round(height * 0.28);
    const by1 = Math.round(height * 0.50);
    for (let y = by0; y < by1; y++) {
      for (let x = bx0; x < bx1; x++) {
        const o = (y * width + x) * 4;
        const border = x < bx0 + 3 || x >= bx1 - 3 || y < by0 + 3 || y >= by1 - 3;
        out[o] = border ? 48 : 228;
        out[o + 1] = border ? 44 : 222;
        out[o + 2] = border ? 40 : 210;
        out[o + 3] = 255;
      }
    }
    return { rgba: out, width, height, cropRect: null };
  }

  if (perturbationId === "low-res") {
    const scale = 96 / Math.max(width, height);
    const lw = Math.max(12, Math.round(width * scale));
    const lh = Math.max(12, Math.round(height * scale));
    const small = new Uint8ClampedArray(lw * lh * 4);
    for (let y = 0; y < lh; y++) {
      const sy = Math.min(height - 1, Math.floor((y + 0.5) * (height / lh)));
      for (let x = 0; x < lw; x++) {
        const sx = Math.min(width - 1, Math.floor((x + 0.5) * (width / lw)));
        const so = (sy * width + sx) * 4;
        const lo = (y * lw + x) * 4;
        small[lo] = sourceRgba[so];
        small[lo + 1] = sourceRgba[so + 1];
        small[lo + 2] = sourceRgba[so + 2];
        small[lo + 3] = sourceRgba[so + 3];
      }
    }
    for (let y = 0; y < height; y++) {
      const ly = Math.min(lh - 1, Math.floor((y / height) * lh));
      for (let x = 0; x < width; x++) {
        const lx = Math.min(lw - 1, Math.floor((x / width) * lw));
        const lo = (ly * lw + lx) * 4;
        const do_ = (y * width + x) * 4;
        out[do_] = small[lo];
        out[do_ + 1] = small[lo + 1];
        out[do_ + 2] = small[lo + 2];
        out[do_ + 3] = small[lo + 3];
      }
    }
    return { rgba: out, width, height, cropRect: null };
  }

  out.set(sourceRgba);
  return { rgba: out, width, height, cropRect: null };
}

// ── Spatially-Aligned Garment IoU Retention Metric ───────────────────────────

export function computeGarmentIoU(baseClassMap, perturbedClassMap, width, height, { cropRect = null } = {}) {
  const total = width * height;
  const interByClass = new Uint32Array(CLOTHES_CLASSES.length);
  const unionByClass = new Uint32Array(CLOTHES_CLASSES.length);
  const baseByClass = new Uint32Array(CLOTHES_CLASSES.length);

  let garmentInter = 0;
  let garmentUnion = 0;
  let exactAgree = 0;

  for (let y = 0; y < height; y++) {
    const baseY = cropRect
      ? clamp(Math.floor(cropRect.sy + (y / Math.max(1, height - 1)) * (cropRect.sh - 1)), 0, height - 1)
      : y;
    for (let x = 0; x < width; x++) {
      const baseX = cropRect
        ? clamp(Math.floor(cropRect.sx + (x / Math.max(1, width - 1)) * (cropRect.sw - 1)), 0, width - 1)
        : x;

      const bCls = baseClassMap[baseY * width + baseX];
      const pCls = perturbedClassMap[y * width + x];

      if (bCls === pCls) exactAgree += 1;
      if (bCls < CLOTHES_CLASSES.length) baseByClass[bCls] += 1;

      const bGar = GARMENT_CLASS_INDICES.has(bCls);
      const pGar = GARMENT_CLASS_INDICES.has(pCls);
      if (bGar && pGar) garmentInter += 1;
      if (bGar || pGar) garmentUnion += 1;

      if (bCls === pCls && bCls < CLOTHES_CLASSES.length) {
        interByClass[bCls] += 1;
        unionByClass[bCls] += 1;
      } else {
        if (bCls < CLOTHES_CLASSES.length) unionByClass[bCls] += 1;
        if (pCls < CLOTHES_CLASSES.length) unionByClass[pCls] += 1;
      }
    }
  }

  const perClass = [];
  let sumGarmentClassIoU = 0;
  let garmentClassCount = 0;
  const minSupport = Math.max(20, Math.round(total * 0.002));

  for (const meta of CLOTHES_CLASSES) {
    if (!meta.garment) continue;
    if (baseByClass[meta.index] < minSupport) continue;
    const iou = unionByClass[meta.index] > 0 ? interByClass[meta.index] / unionByClass[meta.index] : 0;
    sumGarmentClassIoU += iou;
    garmentClassCount += 1;
    perClass.push({
      index: meta.index,
      label: meta.label,
      iou: +iou.toFixed(4),
      iouPct: +(iou * 100).toFixed(1),
    });
  }

  const garmentBinaryIoU = garmentUnion > 0 ? garmentInter / garmentUnion : 1;
  const garmentMeanIoU = garmentClassCount > 0 ? sumGarmentClassIoU / garmentClassCount : garmentBinaryIoU;
  const pixelAgreement = exactAgree / Math.max(1, total);

  return {
    garmentBinaryIoU: +garmentBinaryIoU.toFixed(4),
    garmentBinaryIoUPct: +(garmentBinaryIoU * 100).toFixed(1),
    garmentMeanIoU: +garmentMeanIoU.toFixed(4),
    garmentMeanIoUPct: +(garmentMeanIoU * 100).toFixed(1),
    pixelAgreementPct: +(pixelAgreement * 100).toFixed(1),
    perClass,
  };
}

// ── Practical E-Commerce Catalog SKU Tag Generator ───────────────────────────

export function buildSkuCatalogRecord({ sku, name, summary, elapsedMs, nanCount = 0 }) {
  const garmentClasses = (summary?.classes || []).filter((c) => c.garment && c.pct >= 0.35);
  const primary = garmentClasses[0] || null;
  const superTags = (summary?.superCategories || [])
    .filter((s) => s.id !== "background" && s.pct >= 0.35)
    .map((s) => s.label);

  const regionTags = garmentClasses.map((c) => ({
    label: c.label,
    superCategory: SUPER_BY_CLASS[c.index]?.label || "Other",
    coveragePct: c.pct,
    meanConfPct: +(c.meanConf * 100).toFixed(1),
    bbox: c.bbox,
  }));

  let readiness = "Review";
  if (garmentClasses.length >= 1 && summary.garmentCoveragePct >= 8) {
    readiness = "Catalog-Ready";
  } else if (garmentClasses.length === 0) {
    readiness = "No Garment";
  }

  return {
    sku: sanitizeText(sku || "SKU-CUSTOM", 32),
    name: sanitizeText(name || "item", 80),
    readiness,
    primaryGarment: primary ? primary.label : "None",
    primaryCoveragePct: primary ? primary.pct : 0,
    garmentCoveragePct: summary?.garmentCoveragePct ?? 0,
    superTags,
    regionTags,
    tagSummary: garmentClasses.map((c) => `${c.label} (${c.pct.toFixed(1)}%)`).join("; ") || "None",
    meanConfPct: +((summary?.meanConfidence ?? 0) * 100).toFixed(1),
    elapsedMs: Math.round(elapsedMs || 0),
    nanCount,
  };
}

// ── Multi-Model FashionCLIP Shift Comparison ─────────────────────────────────

export function computeFashionClipShift(fullResult, cropResult) {
  if (!fullResult?.labels?.length) return [];
  const rows = fullResult.labels.map((label, idx) => {
    const fullProbPct = +((fullResult.probabilities?.[idx] ?? 0) * 100).toFixed(2);
    const cropProbPct = cropResult ? +((cropResult.probabilities?.[idx] ?? 0) * 100).toFixed(2) : fullProbPct;
    const fullCos = +(fullResult.cosines?.[idx] ?? 0).toFixed(4);
    const cropCos = cropResult ? +(cropResult.cosines?.[idx] ?? 0).toFixed(4) : fullCos;
    return {
      label,
      fullProbPct,
      cropProbPct,
      deltaProbPp: +(cropProbPct - fullProbPct).toFixed(2),
      fullCos,
      cropCos,
      deltaCos: +(cropCos - fullCos).toFixed(4),
    };
  });
  rows.sort((a, b) => b.cropProbPct - a.cropProbPct);
  return rows;
}

// ── OWASP-Safe Text Sanitization & Formula-Safe CSV Formatters ───────────────

export function sanitizeText(value, maxLen = 160) {
  return String(value ?? "")
    .replace(/[\u0000-\u001f\u007f<>]/g, "")
    .trim()
    .slice(0, maxLen);
}

export function csvCell(value) {
  let s = String(value ?? "");
  if (/^[=+\-@\t\r]/.test(s)) {
    s = `'${s}`;
  }
  if (/[",\r\n]/.test(s)) {
    return `"${s.replace(/"/g, '""')}"`;
  }
  return s;
}

export function formatCoverageCsv(summary) {
  const header = [
    "class_index",
    "label",
    "super_category",
    "is_garment",
    "pixels",
    "coverage_pct",
    "mean_confidence",
    "bbox_xmin",
    "bbox_ymin",
    "bbox_xmax",
    "bbox_ymax",
  ];
  const lines = [header.join(",")];
  for (const c of summary?.classes || []) {
    lines.push([
      c.index,
      c.label,
      SUPER_BY_CLASS[c.index]?.label || "Background",
      c.garment ? "yes" : "no",
      c.pixels,
      c.pct.toFixed(2),
      c.meanConf.toFixed(4),
      c.bbox ? c.bbox.xmin : "",
      c.bbox ? c.bbox.ymin : "",
      c.bbox ? c.bbox.xmax : "",
      c.bbox ? c.bbox.ymax : "",
    ].map(csvCell).join(","));
  }
  return `${lines.join("\n")}\n`;
}

export function formatCatalogManifestCsv(records) {
  const header = [
    "sku",
    "item_name",
    "readiness",
    "primary_garment",
    "primary_coverage_pct",
    "total_garment_pct",
    "super_categories",
    "region_tags",
    "mean_conf_pct",
    "elapsed_ms",
    "nan_count",
  ];
  const lines = [header.join(",")];
  for (const r of records || []) {
    lines.push([
      r.sku,
      r.name,
      r.readiness,
      r.primaryGarment,
      r.primaryCoveragePct.toFixed(2),
      r.garmentCoveragePct.toFixed(2),
      (r.superTags || []).join(" | "),
      r.tagSummary,
      r.meanConfPct.toFixed(1),
      r.elapsedMs,
      r.nanCount,
    ].map(csvCell).join(","));
  }
  return `${lines.join("\n")}\n`;
}

export function formatRobustnessCsv(rows) {
  const header = [
    "perturbation_id",
    "perturbation_label",
    "garment_binary_iou_pct",
    "garment_mean_iou_pct",
    "pixel_agreement_pct",
    "garment_coverage_pct",
    "elapsed_ms",
    "nan_count",
  ];
  const lines = [header.join(",")];
  for (const r of rows || []) {
    lines.push([
      r.id,
      r.label,
      r.garmentBinaryIoUPct.toFixed(1),
      r.garmentMeanIoUPct.toFixed(1),
      r.pixelAgreementPct.toFixed(1),
      r.garmentCoveragePct.toFixed(2),
      r.elapsedMs,
      r.nanCount,
    ].map(csvCell).join(","));
  }
  return `${lines.join("\n")}\n`;
}

export function formatMultiModelCsv(shiftRows, cropSummary) {
  const header = [
    "stage",
    "prompt_or_class",
    "full_outfit_pct",
    "isolated_crop_pct",
    "delta_pp",
    "full_cosine",
    "crop_cosine",
  ];
  const lines = [header.join(",")];
  for (const c of (cropSummary?.classes || []).filter((x) => x.garment)) {
    lines.push([
      "stage1-segformer-b0-clothes",
      c.label,
      c.pct.toFixed(2),
      c.pct.toFixed(2),
      "0.00",
      c.meanConf.toFixed(4),
      c.meanConf.toFixed(4),
    ].map(csvCell).join(","));
  }
  for (const s of shiftRows || []) {
    lines.push([
      "stage2-fashion-clip",
      s.label,
      s.fullProbPct.toFixed(2),
      s.cropProbPct.toFixed(2),
      s.deltaProbPp.toFixed(2),
      s.fullCos.toFixed(4),
      s.cropCos.toFixed(4),
    ].map(csvCell).join(","));
  }
  return `${lines.join("\n")}\n`;
}
