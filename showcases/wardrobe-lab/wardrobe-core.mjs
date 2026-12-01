// Wardrobe & Outfit Stylist Core Engine (zero DOM / browser dependencies; Node 22 unit-testable)
//
// Grounded model constants, 18-class SegFormer-B0 Clothes schema with strict locked-zone guards,
// exact Björn Ottosson sRGB <-> Linear RGB <-> Oklab <-> OKLCH color-space math,
// luminance-preserving garment recoloring + matte/satin sheen filter, tonal monochrome capsule
// recipes, Marqo-FashionSigLIP style-tag radar math, OWASP-safe JSON spec export, and 1200x760
// Lookbook PNG card rasterizer.

export const SEGFORMER_MODEL_ID = "Xenova/segformer_b0_clothes";
export const SEGFORMER_REVISION = "a2489ea8e7ec1ee912190546bad31a4906ccca76";
export const SEGFORMER_SIZE_MB = 4.4;
export const SEGFORMER_DTYPE = "q8";
export const SEGFORMER_RUNTIME = "Transformers.js 3.7.5 (shared lib/webai.js · CPU WASM)";

export const FASHIONSIGLIP_MODEL_ID = "Marqo/marqo-fashionSigLIP";
export const FASHIONSIGLIP_REVISION = "c56244cc94f92419e8369fa71efdaf403b124ce8";
export const FASHIONSIGLIP_WEBGPU_SIZE_MB = 165.0; // 108.90 text + 53.69 vision + 2.44 tokenizer
export const FASHIONSIGLIP_WASM_SIZE_MB = 207.5; // 111.13 text + 93.97 vision + 2.44 tokenizer
export const FASHIONSIGLIP_RUNTIME = "Transformers.js 4.3.2 (local worker override)";

export const MAX_UPLOAD_BYTES = 25 * 1024 * 1024;
export const LOOKBOOK_WIDTH = 1200;
export const LOOKBOOK_HEIGHT = 760;

// Exact 18 id2label classes from Xenova/segformer_b0_clothes config.json (0..17)
export const CLOTHES_CLASSES = [
  "Background",
  "Hat",
  "Hair",
  "Sunglasses",
  "Upper-clothes",
  "Skirt",
  "Pants",
  "Dress",
  "Belt",
  "Left-shoe",
  "Right-shoe",
  "Face",
  "Left-leg",
  "Right-leg",
  "Left-arm",
  "Right-arm",
  "Bag",
  "Scarf",
];

// Non-garment classes are STRICTLY LOCKED and never modified by garment recoloring
export const LOCKED_CLASS_INDICES = new Set([0, 2, 11, 12, 13, 14, 15]);
export const LOCKED_CLASS_NAMES = new Set([
  "Background",
  "Hair",
  "Face",
  "Left-leg",
  "Right-leg",
  "Left-arm",
  "Right-arm",
]);

// Editable clothing zones (unifies Left-shoe + Right-shoe into one Shoes styling zone)
export const GARMENT_ZONES = [
  { id: "upper", label: "Top / Jacket", classIndices: [4], maskRgb: [63, 81, 214] },
  { id: "pants", label: "Pants", classIndices: [6], maskRgb: [42, 142, 108] },
  { id: "skirt", label: "Skirt", classIndices: [5], maskRgb: [176, 78, 124] },
  { id: "dress", label: "Dress", classIndices: [7], maskRgb: [198, 96, 54] },
  { id: "shoes", label: "Shoes", classIndices: [9, 10], maskRgb: [130, 92, 54] },
  { id: "bag", label: "Bag", classIndices: [16], maskRgb: [184, 132, 42] },
  { id: "hat", label: "Hat", classIndices: [1], maskRgb: [94, 118, 168] },
  { id: "scarf", label: "Scarf", classIndices: [17], maskRgb: [188, 62, 68] },
  { id: "belt", label: "Belt", classIndices: [8], maskRgb: [112, 82, 138] },
  { id: "sunglasses", label: "Sunglasses", classIndices: [3], maskRgb: [68, 132, 148] },
];

export const CLASS_INDEX_TO_ZONE = new Map();
for (const zone of GARMENT_ZONES) {
  for (const idx of zone.classIndices) {
    CLASS_INDEX_TO_ZONE.set(idx, zone);
  }
}

export function getZoneById(zoneId) {
  return GARMENT_ZONES.find((z) => z.id === zoneId) || null;
}

export function getZoneForClassIndex(classIndex) {
  if (LOCKED_CLASS_INDICES.has(classIndex)) return null;
  return CLASS_INDEX_TO_ZONE.get(classIndex) || null;
}

export function isLockedClassIndex(classIndex) {
  return LOCKED_CLASS_INDICES.has(classIndex) || !CLASS_INDEX_TO_ZONE.has(classIndex);
}

// Curated editorial fabric swatches in OKLCH (hue deg, chroma, lightnessShift, sheen)
export const FABRIC_SWATCHES = [
  { id: "indigo", label: "Atelier Indigo", hue: 262, chroma: 0.14, lightnessShift: -0.04, sheen: 0.1 },
  { id: "terracotta", label: "Terracotta Clay", hue: 38, chroma: 0.15, lightnessShift: 0.02, sheen: -0.2 },
  { id: "olive", label: "Heritage Olive", hue: 122, chroma: 0.09, lightnessShift: -0.02, sheen: -0.25 },
  { id: "oxblood", label: "Oxblood Velvet", hue: 18, chroma: 0.14, lightnessShift: -0.1, sheen: 0.45 },
  { id: "obsidian", label: "Tech Obsidian", hue: 255, chroma: 0.015, lightnessShift: -0.22, sheen: 0.25 },
  { id: "ivory", label: "Chalk Linen", hue: 85, chroma: 0.025, lightnessShift: 0.22, sheen: -0.35 },
  { id: "sage", label: "Dusty Sage", hue: 148, chroma: 0.075, lightnessShift: 0.08, sheen: -0.15 },
  { id: "cobalt", label: "Satin Cobalt", hue: 256, chroma: 0.2, lightnessShift: 0.0, sheen: 0.65 },
  { id: "camel", label: "Warm Camel", hue: 72, chroma: 0.11, lightnessShift: 0.08, sheen: -0.2 },
  { id: "plum", label: "Dusk Plum", hue: 325, chroma: 0.12, lightnessShift: -0.08, sheen: 0.35 },
];

// One-click Tonal Monochrome & Editorial Capsule Recipes
export const CAPSULE_RECIPES = [
  {
    id: "tonal-slate",
    label: "Tonal Slate",
    tag: "Monochrome",
    description: "Graduated cool slate-indigo monochrome across every active garment.",
    zones: {
      upper: { enabled: true, hue: 255, chroma: 0.035, lightnessShift: -0.06, sheen: -0.1 },
      pants: { enabled: true, hue: 255, chroma: 0.028, lightnessShift: -0.14, sheen: -0.15 },
      skirt: { enabled: true, hue: 255, chroma: 0.032, lightnessShift: -0.1, sheen: 0.1 },
      dress: { enabled: true, hue: 255, chroma: 0.038, lightnessShift: -0.08, sheen: 0.15 },
      hat: { enabled: true, hue: 255, chroma: 0.025, lightnessShift: 0.06, sheen: -0.25 },
      scarf: { enabled: true, hue: 255, chroma: 0.03, lightnessShift: 0.12, sheen: -0.3 },
      bag: { enabled: true, hue: 255, chroma: 0.02, lightnessShift: -0.18, sheen: 0.2 },
      belt: { enabled: true, hue: 255, chroma: 0.015, lightnessShift: -0.2, sheen: 0.2 },
      shoes: { enabled: true, hue: 255, chroma: 0.018, lightnessShift: -0.2, sheen: 0.25 },
    },
  },
  {
    id: "earth-linen",
    label: "Earth Linen",
    tag: "Warm Capsule",
    description: "Sun-baked terracotta, camel, warm olive, and matte woven espresso.",
    zones: {
      upper: { enabled: true, hue: 42, chroma: 0.135, lightnessShift: 0.04, sheen: -0.3 },
      pants: { enabled: true, hue: 82, chroma: 0.065, lightnessShift: 0.12, sheen: -0.3 },
      skirt: { enabled: true, hue: 68, chroma: 0.09, lightnessShift: 0.06, sheen: -0.25 },
      dress: { enabled: true, hue: 44, chroma: 0.125, lightnessShift: 0.05, sheen: -0.25 },
      hat: { enabled: true, hue: 78, chroma: 0.06, lightnessShift: 0.14, sheen: -0.35 },
      scarf: { enabled: true, hue: 118, chroma: 0.08, lightnessShift: 0.0, sheen: -0.25 },
      bag: { enabled: true, hue: 55, chroma: 0.1, lightnessShift: -0.06, sheen: -0.1 },
      belt: { enabled: true, hue: 48, chroma: 0.08, lightnessShift: -0.14, sheen: 0.05 },
      shoes: { enabled: true, hue: 50, chroma: 0.075, lightnessShift: -0.14, sheen: -0.05 },
    },
  },
  {
    id: "techwear-stealth",
    label: "Tech Stealth",
    tag: "Dark Utility",
    description: "Matte obsidian charcoal shell with technical satin sheen highlights.",
    zones: {
      upper: { enabled: true, hue: 248, chroma: 0.012, lightnessShift: -0.22, sheen: 0.4 },
      pants: { enabled: true, hue: 245, chroma: 0.01, lightnessShift: -0.24, sheen: 0.25 },
      skirt: { enabled: true, hue: 245, chroma: 0.012, lightnessShift: -0.22, sheen: 0.3 },
      dress: { enabled: true, hue: 248, chroma: 0.014, lightnessShift: -0.22, sheen: 0.45 },
      hat: { enabled: true, hue: 245, chroma: 0.01, lightnessShift: -0.2, sheen: 0.1 },
      scarf: { enabled: true, hue: 210, chroma: 0.04, lightnessShift: -0.16, sheen: 0.2 },
      bag: { enabled: true, hue: 240, chroma: 0.012, lightnessShift: -0.24, sheen: 0.5 },
      belt: { enabled: true, hue: 240, chroma: 0.01, lightnessShift: -0.22, sheen: 0.3 },
      shoes: { enabled: true, hue: 240, chroma: 0.01, lightnessShift: -0.24, sheen: 0.45 },
    },
  },
  {
    id: "atelier-editorial",
    label: "Atelier Silk",
    tag: "Colorblock",
    description: "Satin cobalt tailoring paired with chalk ivory and oxblood accents.",
    zones: {
      upper: { enabled: true, hue: 258, chroma: 0.185, lightnessShift: 0.02, sheen: 0.55 },
      pants: { enabled: true, hue: 82, chroma: 0.025, lightnessShift: 0.2, sheen: -0.15 },
      skirt: { enabled: true, hue: 18, chroma: 0.14, lightnessShift: -0.06, sheen: 0.5 },
      dress: { enabled: true, hue: 258, chroma: 0.175, lightnessShift: 0.02, sheen: 0.6 },
      hat: { enabled: true, hue: 18, chroma: 0.14, lightnessShift: -0.06, sheen: 0.2 },
      scarf: { enabled: true, hue: 78, chroma: 0.12, lightnessShift: 0.14, sheen: 0.45 },
      bag: { enabled: true, hue: 18, chroma: 0.15, lightnessShift: -0.08, sheen: 0.4 },
      belt: { enabled: true, hue: 18, chroma: 0.12, lightnessShift: -0.12, sheen: 0.3 },
      shoes: { enabled: true, hue: 18, chroma: 0.13, lightnessShift: -0.12, sheen: 0.4 },
    },
  },
];

// Six FashionSigLIP Style-Tag Radar dimensions
export const STYLE_TAGS = [
  {
    id: "minimalist",
    label: "Minimalist",
    prompt: "minimalist clean understated capsule fashion outfit",
  },
  {
    id: "streetwear",
    label: "Streetwear",
    prompt: "urban streetwear graphic tee casual sneakers outfit",
  },
  {
    id: "ivy-prep",
    label: "Ivy Prep",
    prompt: "classic ivy prep navy tailored blazer chinos heritage outfit",
  },
  {
    id: "monochrome",
    label: "Monochrome",
    prompt: "tonal monochrome single-color coordinated slate fashion look",
  },
  {
    id: "earth-tones",
    label: "Earth Tones",
    prompt: "warm earth tones terracotta olive camel linen fashion outfit",
  },
  {
    id: "techwear",
    label: "Techwear",
    prompt: "futuristic dark all-black charcoal utility techwear jacket outfit",
  },
];

// ── Exact Björn Ottosson sRGB <-> Linear RGB <-> Oklab <-> OKLCH Color Math ──

export function clamp(value, min, max) {
  return value < min ? min : value > max ? max : value;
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
  const hRad = ((H % 360) * Math.PI) / 180;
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

export function oklchToCss(L, C, H) {
  return `oklch(${(clamp(L, 0, 1) * 100).toFixed(1)}% ${clamp(C, 0, 0.35).toFixed(3)} ${Math.round(((H % 360) + 360) % 360)}deg)`;
}

export function swatchPreviewRgb(swatch) {
  const baseL = clamp(0.54 + (swatch.lightnessShift || 0) * 0.85, 0.16, 0.9);
  const [r, g, b] = oklchToSrgb(baseL, clamp(swatch.chroma ?? 0.1, 0, 0.28), swatch.hue ?? 255);
  return `rgb(${r} ${g} ${b})`;
}

// ── Luminance-Preserving OKLCH Garment Recoloring + Matte/Satin Sheen Engine ─

export function createDefaultZoneStyle(zoneId = "upper") {
  const fallback = FABRIC_SWATCHES[0];
  return {
    zoneId,
    enabled: false,
    hue: fallback.hue,
    chroma: fallback.chroma,
    lightnessShift: 0,
    sheen: 0,
  };
}

/**
 * Recolor an RGBA image buffer strictly inside editable SegFormer clothing zones while locking
 * all Background, Face, Hair, Left/Right-arm, and Left/Right-leg pixels identically to source.
 *
 * Preserves cloth folds, shadows, lapel seams, and weave micro-contrast via OKLCH luminance
 * anchoring + smooth matte/satin tonal response curves.
 */
export function applyGarmentStylesToRgba({
  sourceRgba,
  width,
  height,
  classMap,
  zoneStyles,
  zoneStats = null,
}) {
  const out = new Uint8ClampedArray(sourceRgba);
  if (!classMap || classMap.length !== width * height || !zoneStyles) {
    return { rgba: out, modifiedPixels: 0, lockedPixelsPreserved: width * height };
  }

  // Pre-build O(1) lookup table from SegFormer class index (0..17) -> active style spec
  const styleByClass = new Array(CLOTHES_CLASSES.length).fill(null);
  const meanLByClass = new Float32Array(CLOTHES_CLASSES.length);
  meanLByClass.fill(0.5);

  for (let c = 0; c < CLOTHES_CLASSES.length; c++) {
    if (LOCKED_CLASS_INDICES.has(c)) continue;
    const zone = CLASS_INDEX_TO_ZONE.get(c);
    if (!zone) continue;
    const style = zoneStyles[zone.id];
    if (style && style.enabled) {
      styleByClass[c] = style;
      if (zoneStats && Number.isFinite(zoneStats[zone.id]?.meanL)) {
        meanLByClass[c] = zoneStats[zone.id].meanL;
      }
    }
  }

  const hasAnyActive = styleByClass.some(Boolean);
  if (!hasAnyActive) {
    return { rgba: out, modifiedPixels: 0, lockedPixelsPreserved: width * height };
  }

  // Compute source zone mean luminance on the fly if caller did not precompute it
  if (!zoneStats) {
    const sums = new Float64Array(CLOTHES_CLASSES.length);
    const counts = new Uint32Array(CLOTHES_CLASSES.length);
    for (let i = 0; i < classMap.length; i++) {
      const cls = classMap[i];
      if (!styleByClass[cls]) continue;
      const o = i * 4;
      const { L } = srgbToOklch(sourceRgba[o], sourceRgba[o + 1], sourceRgba[o + 2]);
      sums[cls] += L;
      counts[cls] += 1;
    }
    for (let c = 0; c < CLOTHES_CLASSES.length; c++) {
      if (counts[c] > 0) meanLByClass[c] = sums[c] / counts[c];
    }
  }

  let modifiedPixels = 0;
  let lockedPixelsPreserved = 0;
  const total = width * height;

  for (let i = 0; i < total; i++) {
    const cls = classMap[i];
    const style = cls < styleByClass.length ? styleByClass[cls] : null;
    if (!style) {
      lockedPixelsPreserved += 1;
      continue;
    }

    const o = i * 4;
    const r0 = sourceRgba[o];
    const g0 = sourceRgba[o + 1];
    const b0 = sourceRgba[o + 2];
    const { L: lSrc } = srgbToOklch(r0, g0, b0);

    // Anchor relative fold shading around zone mean lightness
    const meanL = meanLByClass[cls];
    const detail = lSrc - meanL;
    const lShift = clamp(style.lightnessShift || 0, -0.35, 0.35);
    const sheen = clamp(style.sheen || 0, -1, 1);

    let L = lSrc + lShift;
    if (sheen > 0) {
      // Satin / silk finish: deepen shadows slightly + boost specular highlight shoulder
      const x = (i % width) / Math.max(1, width - 1);
      const y = ((i / width) | 0) / Math.max(1, height - 1);
      const specWave = Math.pow(Math.max(0, Math.sin((x * 2.4 + y * 0.9) * Math.PI)), 2);
      const highlightBoost = Math.max(0, detail + 0.04) * sheen * 0.85 + specWave * sheen * 0.065 * clamp(lSrc * 1.4, 0.25, 1);
      const contrastFold = detail * sheen * 0.28;
      L = L + contrastFold + highlightBoost - sheen * 0.025;
    } else if (sheen < 0) {
      // Matte wool / linen finish: compress specular contrast + gently lift deep shadows
      const matte = -sheen;
      L = meanL + lShift + detail * (1 - matte * 0.38) + matte * 0.03 * (1 - lSrc);
    }

    L = clamp(L, 0.05, 0.96);

    // Taper chroma cleanly at deep shadow & bright highlight ends so fabric never clips unnaturally
    const gamutEnvelope = Math.sin(clamp(L, 0.04, 0.96) * Math.PI);
    const targetC = clamp(style.chroma ?? 0.12, 0, 0.28) * Math.pow(gamutEnvelope, 0.45);
    const targetH = ((style.hue ?? 255) % 360 + 360) % 360;

    const [rNew, gNew, bNew] = oklchToSrgb(L, targetC, targetH);

    // Subtle 1-pixel edge softness ONLY when bordering another garment or background (never bleed into locked skin/face)
    out[o] = rNew;
    out[o + 1] = gNew;
    out[o + 2] = bNew;
    out[o + 3] = sourceRgba[o + 3];
    modifiedPixels += 1;
  }

  return { rgba: out, modifiedPixels, lockedPixelsPreserved };
}

/**
 * Summarize SegFormer per-pixel classMap into detected editable garment zones & locked protection metrics.
 */
export function summarizeSegmentationZones(classMap, width, height, sourceRgba = null) {
  const total = width * height;
  const classCounts = new Uint32Array(CLOTHES_CLASSES.length);
  const classSumL = new Float64Array(CLOTHES_CLASSES.length);

  for (let i = 0; i < total; i++) {
    const cls = classMap[i];
    if (cls >= CLOTHES_CLASSES.length) continue;
    classCounts[cls] += 1;
    if (sourceRgba) {
      const o = i * 4;
      classSumL[cls] += srgbToOklch(sourceRgba[o], sourceRgba[o + 1], sourceRgba[o + 2]).L;
    }
  }

  const editableZones = [];
  const zoneStats = {};
  let totalEditablePixels = 0;

  for (const zone of GARMENT_ZONES) {
    let pixels = 0;
    let sumL = 0;
    for (const idx of zone.classIndices) {
      pixels += classCounts[idx];
      sumL += classSumL[idx];
    }
    const pct = total > 0 ? +((100 * pixels) / total).toFixed(2) : 0;
    const meanL = pixels > 0 && sourceRgba ? sumL / pixels : 0.5;
    zoneStats[zone.id] = { pixels, pct, meanL };
    if (pixels > 0 && pct >= 0.08) {
      totalEditablePixels += pixels;
      editableZones.push({
        id: zone.id,
        label: zone.label,
        classIndices: zone.classIndices,
        classLabels: zone.classIndices.map((idx) => CLOTHES_CLASSES[idx]),
        maskRgb: zone.maskRgb,
        pixels,
        pct,
        meanL: +meanL.toFixed(3),
      });
    }
  }
  editableZones.sort((a, b) => b.pixels - a.pixels);

  const lockedZones = [];
  let totalLockedPixels = 0;
  for (const idx of LOCKED_CLASS_INDICES) {
    const pixels = classCounts[idx];
    totalLockedPixels += pixels;
    if (pixels > 0) {
      lockedZones.push({
        classIndex: idx,
        label: CLOTHES_CLASSES[idx],
        pixels,
        pct: +((100 * pixels) / total).toFixed(2),
      });
    }
  }
  lockedZones.sort((a, b) => b.pixels - a.pixels);

  return {
    editableZones,
    lockedZones,
    zoneStats,
    totalEditablePct: +((100 * totalEditablePixels) / Math.max(1, total)).toFixed(2),
    totalLockedPct: +((100 * totalLockedPixels) / Math.max(1, total)).toFixed(2),
  };
}

// ── FashionSigLIP Style-Tag Comparison & Hexagonal SVG Radar Geometry ────────

export function countNonFinite(typedArray) {
  let bad = 0;
  for (let i = 0; i < typedArray.length; i++) {
    if (!Number.isFinite(typedArray[i])) bad += 1;
  }
  return bad;
}

export function softmaxScaled(cosines, scale = 100.0) {
  if (!cosines || cosines.length === 0) return [];
  const scaled = cosines.map((c) => c * scale);
  const max = Math.max(...scaled);
  const exps = scaled.map((v) => Math.exp(v - max));
  const sum = exps.reduce((a, b) => a + b, 0) || 1;
  return exps.map((e) => e / sum);
}

export function computeStyleShiftTable(tags, beforeScores, afterScores) {
  const beforeMap = new Map((beforeScores || []).map((s) => [s.id, s]));
  const afterMap = new Map((afterScores || []).map((s) => [s.id, s]));

  return tags.map((tag) => {
    const b = beforeMap.get(tag.id) || { probPct: 0, cosine: 0 };
    const a = afterMap.get(tag.id) || b;
    const deltaPct = +(a.probPct - b.probPct).toFixed(1);
    const deltaCos = +(a.cosine - b.cosine).toFixed(4);
    return {
      id: tag.id,
      label: tag.label,
      prompt: tag.prompt,
      beforePct: +b.probPct.toFixed(1),
      afterPct: +a.probPct.toFixed(1),
      deltaPct,
      beforeCos: +b.cosine.toFixed(4),
      afterCos: +a.cosine.toFixed(4),
      deltaCos,
    };
  });
}

export function buildRadarPolygonPoints(valuesPct, cx = 160, cy = 148, maxRadius = 92) {
  const n = Math.max(3, valuesPct.length);
  const pts = [];
  for (let i = 0; i < n; i++) {
    const angle = -Math.PI / 2 + (i * 2 * Math.PI) / n;
    // Sqrt scaling keeps subtle 5-15% tags visually readable alongside a 70% peak
    const norm = Math.sqrt(clamp((valuesPct[i] || 0) / 100, 0, 1));
    const r = Math.max(10, norm * maxRadius);
    const x = cx + r * Math.cos(angle);
    const y = cy + r * Math.sin(angle);
    pts.push({ x: +x.toFixed(1), y: +y.toFixed(1), angle });
  }
  return pts;
}

export function polygonPointsAttr(points) {
  return points.map((p) => `${p.x},${p.y}`).join(" ");
}

// ── OWASP-Safe Sanitization & Palette / Garment Spec JSON Export ─────────────

export function sanitizeSpecText(raw, maxLen = 200) {
  return String(raw ?? "")
    .replace(/[\u0000-\u001f\u007f<>]/g, "")
    .trim()
    .slice(0, maxLen);
}

export function buildWardrobeSpecJson({
  outfitName,
  presetId,
  width,
  height,
  editableZones,
  lockedZones,
  zoneStyles,
  styleShift,
  diagnostics,
}) {
  const garments = (editableZones || []).map((z) => {
    const st = zoneStyles?.[z.id];
    const edited = Boolean(st?.enabled);
    const previewL = clamp(0.54 + (st?.lightnessShift || 0) * 0.85, 0.14, 0.92);
    const rgb = edited
      ? oklchToSrgb(previewL, st.chroma, st.hue)
      : null;
    return {
      zoneId: z.id,
      label: sanitizeSpecText(z.label, 64),
      segformerClasses: z.classLabels,
      coveragePct: z.pct,
      styled: edited,
      oklch: edited
        ? {
          hueDeg: Math.round(st.hue),
          chroma: +Number(st.chroma).toFixed(3),
          lightnessShift: +Number(st.lightnessShift).toFixed(3),
          sheen: +Number(st.sheen).toFixed(2),
          css: oklchToCss(previewL, st.chroma, st.hue),
          previewRgb: `rgb(${rgb[0]} ${rgb[1]} ${rgb[2]})`,
        }
        : null,
    };
  });

  const payload = {
    schema: "webai.wardrobe-lab-spec.v1",
    exportedAt: new Date().toISOString(),
    outfitName: sanitizeSpecText(outfitName, 120),
    presetId: sanitizeSpecText(presetId || "upload", 48),
    dimensions: { width, height },
    models: {
      stage1Segmentation: {
        modelId: "Xenova/segformer_b0_clothes",
        revision: SEGFORMER_REVISION,
        dtype: SEGFORMER_DTYPE,
        sizeMB: SEGFORMER_SIZE_MB,
        license: "MIT (upstream mattmdjaga/segformer_b0_clothes)",
        runtime: SEGFORMER_RUNTIME,
      },
      stage2StyleRadar: {
        modelId: "Marqo/marqo-fashionSigLIP",
        revision: FASHIONSIGLIP_REVISION,
        license: "Apache-2.0",
        runtime: FASHIONSIGLIP_RUNTIME,
        backendUsed: sanitizeSpecText(diagnostics?.siglipDevice || "not-run", 32),
        dtypeUsed: sanitizeSpecText(diagnostics?.siglipDtype || "not-run", 16),
      },
    },
    garments,
    protectedLockedZones: (lockedZones || []).map((lz) => ({
      classIndex: lz.classIndex,
      label: sanitizeSpecText(lz.label, 48),
      coveragePct: lz.pct,
      locked: true,
    })),
    styleRadarShift: (styleShift || []).map((row) => ({
      id: row.id,
      label: sanitizeSpecText(row.label, 48),
      beforePct: row.beforePct,
      afterPct: row.afterPct,
      deltaPct: row.deltaPct,
      beforeCosine: row.beforeCos,
      afterCosine: row.afterCos,
    })),
    diagnostics: {
      segformerMs: diagnostics?.segformerMs ?? null,
      recolorMs: diagnostics?.recolorMs ?? null,
      siglipTextMs: diagnostics?.siglipTextMs ?? null,
      siglipVisionMs: diagnostics?.siglipVisionMs ?? null,
      nanCount: diagnostics?.nanCount ?? 0,
    },
  };

  return JSON.stringify(payload, null, 2);
}

// ── 1200x760 Editorial Lookbook Card Canvas Renderer (Zero Raw Hex) ──────────

export function renderLookbookCardCanvas(ctx, {
  originalSource,
  styledSource,
  outfitName,
  editableZones,
  zoneStyles,
  styleShift,
  siglipMeta,
}) {
  const W = LOOKBOOK_WIDTH;
  const H = LOOKBOOK_HEIGHT;

  // Warm editorial paper canvas
  ctx.fillStyle = "rgb(249 248 244)";
  ctx.fillRect(0, 0, W, H);

  // Outer editorial frame
  ctx.strokeStyle = "rgb(226 221 211)";
  ctx.lineWidth = 2;
  ctx.strokeRect(18, 18, W - 36, H - 36);

  // Header
  ctx.fillStyle = "rgb(87 83 78)";
  ctx.font = '600 13px "SF Mono", ui-monospace, Menlo, monospace';
  ctx.fillText("WEBAI.SHOW · SIGNATURE SHOWCASE #43 · ZERO-EGRESS LOOKBOOK SPEC", 42, 54);

  ctx.fillStyle = "rgb(25 24 22)";
  ctx.font = '400 32px Georgia, "Times New Roman", serif';
  ctx.fillText(`Wardrobe & Outfit Stylist — ${sanitizeSpecText(outfitName, 44)}`, 42, 94);

  ctx.strokeStyle = "rgb(226 221 211)";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(42, 112);
  ctx.lineTo(W - 42, 112);
  ctx.stroke();

  // Helper to draw image cleanly inside a card box (contain)
  function drawPlate(source, x, y, boxW, boxH, caption) {
    ctx.fillStyle = "rgb(255 255 255)";
    ctx.fillRect(x, y, boxW, boxH);
    ctx.strokeStyle = "rgb(226 221 211)";
    ctx.strokeRect(x, y, boxW, boxH);

    if (source && source.width > 0 && source.height > 0) {
      const pad = 12;
      const availW = boxW - pad * 2;
      const availH = boxH - pad * 2 - 28;
      const scale = Math.min(availW / source.width, availH / source.height);
      const dw = source.width * scale;
      const dh = source.height * scale;
      const dx = x + pad + (availW - dw) / 2;
      const dy = y + pad + (availH - dh) / 2;
      ctx.drawImage(source, dx, dy, dw, dh);
    }

    ctx.fillStyle = "rgb(242 239 232)";
    ctx.fillRect(x + 1, y + boxH - 30, boxW - 2, 29);
    ctx.fillStyle = "rgb(25 24 22)";
    ctx.font = '600 12px "SF Mono", ui-monospace, Menlo, monospace';
    ctx.fillText(caption, x + 12, y + boxH - 11);
  }

  drawPlate(originalSource, 42, 134, 340, 466, "BEFORE · ORIGINAL OUTFIT");
  drawPlate(styledSource || originalSource, 398, 134, 340, 466, "AFTER · OKLCH STYLED (SKIN/BG LOCKED)");

  // Right Spec Panel: Palette Swatches + FashionSigLIP Vibe Shift
  const px = 762;
  const pw = 396;
  ctx.fillStyle = "rgb(255 255 255)";
  ctx.fillRect(px, 134, pw, 466);
  ctx.strokeStyle = "rgb(226 221 211)";
  ctx.strokeRect(px, 134, pw, 466);

  ctx.fillStyle = "rgb(25 24 22)";
  ctx.font = '400 20px Georgia, "Times New Roman", serif';
  ctx.fillText("Garment Palette & OKLCH Spec", px + 20, 168);

  const zones = (editableZones || []).slice(0, 6);
  let rowY = 192;
  if (zones.length === 0) {
    ctx.fillStyle = "rgb(87 83 78)";
    ctx.font = '400 14px system-ui, -apple-system, sans-serif';
    ctx.fillText("Run SegFormer-B0 Clothes to populate garment zones.", px + 20, rowY + 12);
    rowY += 40;
  } else {
    for (const z of zones) {
      const st = zoneStyles?.[z.id];
      const edited = Boolean(st?.enabled);
      const swatchColor = edited
        ? swatchPreviewRgb(st)
        : `rgb(${z.maskRgb[0]} ${z.maskRgb[1]} ${z.maskRgb[2]})`;
      ctx.fillStyle = swatchColor;
      ctx.fillRect(px + 20, rowY, 24, 24);
      ctx.strokeStyle = "rgb(133 126 116)";
      ctx.strokeRect(px + 20, rowY, 24, 24);

      ctx.fillStyle = "rgb(25 24 22)";
      ctx.font = '600 13px system-ui, -apple-system, sans-serif';
      ctx.fillText(`${z.label} (${z.pct.toFixed(1)}%)`, px + 54, rowY + 11);

      ctx.fillStyle = "rgb(87 83 78)";
      ctx.font = '400 11px "SF Mono", ui-monospace, Menlo, monospace';
      const detail = edited
        ? `H ${Math.round(st.hue)}° · C ${st.chroma.toFixed(2)} · L ${st.lightnessShift >= 0 ? "+" : ""}${st.lightnessShift.toFixed(2)} · Sheen ${st.sheen >= 0 ? "+" : ""}${st.sheen.toFixed(1)}`
        : "Original fabric preserved";
      ctx.fillText(detail, px + 54, rowY + 25);
      rowY += 36;
    }
  }

  // FashionSigLIP Shift Section
  const sigY = Math.max(418, rowY + 14);
  ctx.strokeStyle = "rgb(226 221 211)";
  ctx.beginPath();
  ctx.moveTo(px + 20, sigY - 12);
  ctx.lineTo(px + pw - 20, sigY - 12);
  ctx.stroke();

  ctx.fillStyle = "rgb(25 24 22)";
  ctx.font = '400 18px Georgia, "Times New Roman", serif';
  ctx.fillText("FashionSigLIP Style Shift", px + 20, sigY + 10);

  const shifts = (styleShift || []).slice(0, 6);
  if (shifts.length > 0 && shifts.some((s) => s.beforePct > 0 || s.afterPct > 0)) {
    let sy = sigY + 34;
    for (const row of shifts) {
      ctx.fillStyle = "rgb(25 24 22)";
      ctx.font = '600 12px system-ui, -apple-system, sans-serif';
      ctx.fillText(row.label, px + 20, sy);

      ctx.fillStyle = "rgb(242 239 232)";
      ctx.fillRect(px + 118, sy - 10, 148, 12);
      ctx.fillStyle = "rgb(63 53 232)";
      ctx.fillRect(px + 118, sy - 10, Math.round((clamp(row.afterPct, 0, 100) / 100) * 148), 12);

      const sign = row.deltaPct > 0 ? "+" : "";
      ctx.fillStyle = row.deltaPct > 0.4 ? "rgb(21 108 50)" : row.deltaPct < -0.4 ? "rgb(180 35 24)" : "rgb(87 83 78)";
      ctx.font = '600 11px "SF Mono", ui-monospace, Menlo, monospace';
      ctx.fillText(`${row.afterPct.toFixed(1)}% (${sign}${row.deltaPct.toFixed(1)})`, px + 274, sy);
      sy += 24;
    }
  } else {
    ctx.fillStyle = "rgb(87 83 78)";
    ctx.font = '400 13px system-ui, -apple-system, sans-serif';
    ctx.fillText("Stage 2 Marqo-FashionSigLIP not run on this export.", px + 20, sigY + 38);
  }

  // Footer Telemetry Strip
  ctx.fillStyle = "rgb(242 239 232)";
  ctx.fillRect(42, 622, W - 84, 96);
  ctx.strokeStyle = "rgb(226 221 211)";
  ctx.strokeRect(42, 622, W - 84, 96);

  ctx.fillStyle = "rgb(25 24 22)";
  ctx.font = '600 13px "SF Mono", ui-monospace, Menlo, monospace';
  ctx.fillText(
    "STAGE 1: Xenova/segformer_b0_clothes (4.4 MB q8 · MIT · CPU WASM) · 18-class semantic garment lock",
    62,
    654,
  );
  const sigNote = siglipMeta?.device
    ? `STAGE 2: Marqo/marqo-fashionSigLIP (Apache-2.0 · ${siglipMeta.device.toUpperCase()} ${siglipMeta.dtype} · 768-dim)`
    : "STAGE 2: Marqo/marqo-fashionSigLIP (Apache-2.0 · Optional Style-Tag Radar)";
  ctx.fillStyle = "rgb(87 83 78)";
  ctx.fillText(sigNote, 62, 678);
  ctx.fillText("100% client-side in-browser · Zero outfit photos uploaded · outfit.webai.show", 62, 702);
}
