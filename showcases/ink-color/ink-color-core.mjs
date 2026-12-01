// Pure browser-free color-science, procedural screentone halftone, manga cel-ink compositing,
// and layered JSON preset core for Signature Showcase #42: Colorize & Manga Ink Studio
// (/showcases/ink-color/, standalone PWA: ink.webai.show).
//
// Zero DOM access so both Node 22 unit tests and compositor-worker.js can import cleanly.

export const LINEART_MODEL_ID = "rocca/informative-drawings-line-art-onnx";
export const LINEART_SIZE_MB = 17;
export const LINEART_DTYPE = "fp32";
export const LINEART_RUNTIME = "onnxruntime-web";
export const LINEART_LICENSE = "MIT";

export const DDCOLOR_MODEL_ID = "edgetools/ddcolor";
export const DDCOLOR_SIZE_MB = 130;
export const DDCOLOR_DTYPE = "fp16";
export const DDCOLOR_RUNTIME = "onnxruntime-web";
export const DDCOLOR_LICENSE = "Apache-2.0";

export const ANIMEGAN_MODEL_ID = "vumichien/AnimeGANv2_Hayao";
export const ANIMEGAN_SIZE_MB = 8;
export const ANIMEGAN_DTYPE = "fp32";
export const ANIMEGAN_RUNTIME = "onnxruntime-web";
export const ANIMEGAN_LICENSE = "Apache-2.0";

export const MANGA_PACK_SIZE_MB = LINEART_SIZE_MB + ANIMEGAN_SIZE_MB; // 25 MB
export const FULL_PACK_SIZE_MB = LINEART_SIZE_MB + DDCOLOR_SIZE_MB + ANIMEGAN_SIZE_MB; // 155 MB
export const MAX_UPLOAD_BYTES = 25 * 1024 * 1024;
export const PRESET_SCHEMA = "webai.ink-color-preset.v1";

/** Rights-cleared zero-person starter plates reusing existing media/assets/*.webp (zero new image files). */
export const PLATE_PRESETS = Object.freeze([
  Object.freeze({
    id: "mountain-landscape",
    label: "Pahalgam Valley",
    shortLabel: "Valley",
    tag: "Landscape · B&W + Hayao",
    src: "../../media/assets/mountain-landscape.webp",
    fallbackSrc: "../../media/assets/mountain-landscape.jpg",
    width: 1600,
    height: 893,
    creator: "KennyOMG",
    license: "CC-BY-SA-3.0",
    sourceUrl: "https://commons.wikimedia.org/wiki/File%3APahalgam_Valley.jpg",
    attribution: "KennyOMG — Pahalgam Valley.jpg — via Wikimedia Commons — CC BY-SA 3.0",
    alt: "Alpine river valley framed by pine slopes, sunlit meadow, and snow-capped mountain peaks",
  }),
  Object.freeze({
    id: "city-street",
    label: "Évora Arches",
    shortLabel: "Arches",
    tag: "Architecture · Ink Lines",
    src: "../../media/assets/city-street.webp",
    fallbackSrc: "../../media/assets/city-street.jpg",
    width: 1063,
    height: 1600,
    creator: "Ken & Nyetta",
    license: "CC-BY-2.0",
    sourceUrl: "https://commons.wikimedia.org/wiki/File%3AEvora_Street_Scene_-_Apr_2011.jpg",
    attribution: "Ken & Nyetta — Evora Street Scene - Apr 2011.jpg — via Wikimedia Commons — CC BY 2.0",
    alt: "Historic cobblestone lane with stone arches, whitewashed walls, and hanging street lantern",
  }),
  Object.freeze({
    id: "bicycle-object",
    label: "Snow Bicycle",
    shortLabel: "Bicycle",
    tag: "Public Domain · Spokes",
    src: "../../media/assets/bicycle-object.webp",
    fallbackSrc: "../../media/assets/bicycle-object.jpg",
    width: 1600,
    height: 1200,
    creator: "Ingolfson",
    license: "Public-Domain",
    sourceUrl: "https://commons.wikimedia.org/wiki/File%3AMountain_Bike_In_The_Snow.jpg",
    attribution: "Ingolfson — Mountain Bike In The Snow.jpg — via Wikimedia Commons — Public domain",
    alt: "Yellow mountain bicycle resting against a stone wall above autumn leaves dusted with snow",
  }),
  Object.freeze({
    id: "obj-cat",
    label: "Tuxedo Cat",
    shortLabel: "Cat",
    tag: "Animal · Coloring Sheet",
    src: "../../media/assets/obj-cat.webp",
    fallbackSrc: "../../media/assets/obj-cat.jpg",
    width: 1200,
    height: 1600,
    creator: "Smirkybec",
    license: "CC-BY-SA-4.0",
    sourceUrl: "https://commons.wikimedia.org/wiki/File:Female_cat_sitting_down_on_sofa.jpg",
    attribution: "Smirkybec — Female cat sitting down on sofa.jpg — via Wikimedia Commons — CC BY-SA 4.0",
    alt: "Black-and-white domestic tuxedo cat seated calmly on a patterned fabric sofa",
  }),
]);

export const VINTAGE_PRESETS = Object.freeze([
  Object.freeze({ id: "natural", label: "Archival Natural", saturation: 1.0, warmth: 0, bwBlend: 0 }),
  Object.freeze({ id: "kodachrome", label: "1950s Kodachrome", saturation: 1.35, warmth: 18, bwBlend: 0 }),
  Object.freeze({ id: "sepia", label: "Hand-Tinted Sepia", saturation: 0.65, warmth: 48, bwBlend: 0.28 }),
  Object.freeze({ id: "cyanotype", label: "Cool Silver-Blue", saturation: 0.78, warmth: -42, bwBlend: 0.22 }),
]);

export const MANGA_FINISHES = Object.freeze([
  Object.freeze({
    id: "cel-ink",
    label: "Cel-Paint + Ink",
    inkThreshold: 0.62,
    halftoneDensity: 0.28,
    halftoneScale: 7,
    celBlend: 0.88,
  }),
  Object.freeze({
    id: "screentone",
    label: "B&W Screentone",
    inkThreshold: 0.65,
    halftoneDensity: 0.62,
    halftoneScale: 6,
    celBlend: 0.0,
  }),
  Object.freeze({
    id: "coloring-sheet",
    label: "Coloring-Book Sheet",
    inkThreshold: 0.68,
    halftoneDensity: 0.0,
    halftoneScale: 7,
    celBlend: 0.0,
  }),
]);

export const DEFAULT_PARAMS = Object.freeze({
  mode: "vintage", // "vintage" | "manga"
  vintageView: "split", // "split" | "color" | "bw" | "chroma"
  mangaView: "result", // "result" | "split" | "line-only" | "cel-only"
  splitPct: 50,
  saturation: 1.0, // 0.0 .. 2.0
  warmth: 0, // -100 .. 100
  bwBlend: 0, // 0.0 .. 1.0
  mangaFinish: "cel-ink", // "cel-ink" | "screentone" | "coloring-sheet"
  inkThreshold: 0.62, // 0.20 .. 0.90
  halftoneDensity: 0.28, // 0.0 .. 1.0
  halftoneScale: 7, // 4 .. 14 px
  celBlend: 0.88, // 0.0 .. 1.0
});

export function getPlatePreset(id) {
  return PLATE_PRESETS.find((p) => p.id === id) || PLATE_PRESETS[0];
}

export function getVintagePreset(id) {
  return VINTAGE_PRESETS.find((p) => p.id === id) || VINTAGE_PRESETS[0];
}

export function getMangaFinish(id) {
  return MANGA_FINISHES.find((f) => f.id === id) || MANGA_FINISHES[0];
}

export function clamp(value, min, max) {
  const n = Number(value);
  if (!Number.isFinite(n)) return min;
  return n < min ? min : n > max ? max : n;
}

export function smoothstep(edge0, edge1, x) {
  if (edge1 <= edge0) return x >= edge1 ? 1 : 0;
  const t = clamp((x - edge0) / (edge1 - edge0), 0, 1);
  return t * t * (3 - 2 * t);
}

// ── sRGB ↔ CIE-Lab (D65, OpenCV float convention matching DDColor) ──────────

function srgbToLinear(c) {
  return c > 0.04045 ? Math.pow((c + 0.055) / 1.055, 2.4) : c / 12.92;
}

function linearToSrgb(c) {
  const v = c <= 0.0031308 ? 12.92 * c : 1.055 * Math.pow(Math.max(0, c), 1 / 2.4) - 0.055;
  return clamp(v, 0, 1) * 255;
}

function fLab(t) {
  return t > 0.008856 ? Math.cbrt(t) : 7.787 * t + 16 / 116;
}

function fLabInv(t) {
  const t3 = t * t * t;
  return t3 > 0.008856 ? t3 : (t - 16 / 116) / 7.787;
}

export function rgbToLab(r, g, b) {
  const R = srgbToLinear(clamp(r, 0, 255) / 255);
  const G = srgbToLinear(clamp(g, 0, 255) / 255);
  const B = srgbToLinear(clamp(b, 0, 255) / 255);

  const x = (R * 0.4124564 + G * 0.3575761 + B * 0.1804375) / 0.95047;
  const y = R * 0.2126729 + G * 0.7151522 + B * 0.072175;
  const z = (R * 0.0193339 + G * 0.119192 + B * 0.9503041) / 1.08883;

  const fx = fLab(x);
  const fy = fLab(y);
  const fz = fLab(z);
  return [116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)];
}

export function labToRgb(L, a, b) {
  const y = (L + 16) / 116;
  const x = a / 500 + y;
  const z = y - b / 200;

  const X = 0.95047 * fLabInv(x);
  const Y = fLabInv(y);
  const Z = 1.08883 * fLabInv(z);

  const r = X * 3.2406 - Y * 1.5372 - Z * 0.4986;
  const g = -X * 0.9689 + Y * 1.8758 + Z * 0.0415;
  const bl = X * 0.0557 - Y * 0.204 + Z * 1.057;
  return [Math.round(linearToSrgb(r)), Math.round(linearToSrgb(g)), Math.round(linearToSrgb(bl))];
}

function labToRgbInto(L, a, b, out, offset) {
  const y = (L + 16) / 116;
  const x = a / 500 + y;
  const z = y - b / 200;

  const X = 0.95047 * fLabInv(x);
  const Y = fLabInv(y);
  const Z = 1.08883 * fLabInv(z);

  const r = X * 3.2406 - Y * 1.5372 - Z * 0.4986;
  const g = -X * 0.9689 + Y * 1.8758 + Z * 0.0415;
  const bl = X * 0.0557 - Y * 0.204 + Z * 1.057;

  out[offset] = linearToSrgb(r);
  out[offset + 1] = linearToSrgb(g);
  out[offset + 2] = linearToSrgb(bl);
  out[offset + 3] = 255;
}

/**
 * Desaturate an RGBA photo to its exact CIE-Lab luminance (L-only) vintage silver-gelatin plate,
 * matching the exact grayscale representation that DDColor consumes.
 */
export function desaturateToVintagePlate(srcRgba, width, height) {
  const n = width * height;
  const out = new Uint8ClampedArray(n * 4);
  for (let i = 0; i < n; i++) {
    const o = i * 4;
    const R = srgbToLinear(srcRgba[o] / 255);
    const G = srgbToLinear(srcRgba[o + 1] / 255);
    const B = srgbToLinear(srcRgba[o + 2] / 255);
    const y = R * 0.2126729 + G * 0.7151522 + B * 0.072175;
    const g = linearToSrgb(y);
    out[o] = g;
    out[o + 1] = g;
    out[o + 2] = g;
    out[o + 3] = 255;
  }
  return out;
}

/**
 * Real-time CIE-Lab vintage colorize grading over DDColor's full-res gray + colorized buffers.
 * Preserves original luminance strictly while adjusting chrominance saturation, warm/cool sepia
 * archival balance, and grayscale-preserve blend with zero NaN.
 */
export function gradeVintageColorize(
  grayRgba,
  colorRgba,
  width,
  height,
  { saturation = 1.0, warmth = 0, bwBlend = 0 } = {},
) {
  const n = width * height;
  const out = new Uint8ClampedArray(n * 4);
  const sat = clamp(saturation, 0, 2.2);
  const warmNorm = clamp(warmth, -100, 100) / 100;
  const colorMix = 1 - clamp(bwBlend, 0, 1);

  let chromaSum = 0;
  let nanCount = 0;

  for (let i = 0; i < n; i++) {
    const o = i * 4;
    const [L] = rgbToLab(grayRgba[o], grayRgba[o + 1], grayRgba[o + 2]);
    const [, rawA, rawB] = rgbToLab(colorRgba[o], colorRgba[o + 1], colorRgba[o + 2]);

    const lNorm = clamp(L / 100, 0, 1);
    const midEnv = 4 * lNorm * (1 - lNorm); // peaks at midtones, preserves deep blacks & paper whites

    let a = rawA * sat * colorMix;
    let b = rawB * sat * colorMix;

    if (warmNorm >= 0) {
      // Warm archival sepia / golden amber tint
      a += warmNorm * 10 * midEnv;
      b += warmNorm * 28 * midEnv;
    } else {
      // Cool silver-cyanotype / steel shadow tint
      a += warmNorm * 7 * midEnv;
      b += warmNorm * 26 * midEnv;
    }

    if (!Number.isFinite(L) || !Number.isFinite(a) || !Number.isFinite(b)) {
      nanCount += 1;
      out[o] = grayRgba[o];
      out[o + 1] = grayRgba[o + 1];
      out[o + 2] = grayRgba[o + 2];
      out[o + 3] = 255;
      continue;
    }

    chromaSum += Math.hypot(a, b);
    labToRgbInto(L, a, b, out, o);
  }

  return {
    rgba: out,
    width,
    height,
    meanChroma: n > 0 ? Number((chromaSum / n).toFixed(2)) : 0,
    nanCount,
  };
}

// ── Procedural 45° Manga Screentone Dot Halftone & Cel-Paint Compositor ──────

const SQRT1_2 = Math.SQRT1_2;

/**
 * Evaluate procedural 45-degree Ben-Day / manga screentone dot ink coverage in [0, 1].
 * darkness in [0, 1] (0 = bright paper, 1 = deep shadow).
 */
export function computeScreentoneDot(x, y, darkness, { scale = 7, density = 0.5 } = {}) {
  const dens = clamp(density, 0, 1);
  if (dens <= 0.001) return 0;
  const pitch = clamp(scale, 3, 24);
  const u = (x + y) * SQRT1_2 / pitch;
  const v = (y - x) * SQRT1_2 / pitch;
  const fu = u - Math.floor(u) - 0.5;
  const fv = v - Math.floor(v) - 0.5;
  const dist = Math.hypot(fu, fv);

  const tone = clamp((clamp(darkness, 0, 1) - 0.14) * 1.2 * dens, 0, 1);
  if (tone <= 0.002) return 0;

  const radius = Math.sqrt(tone) * 0.68;
  const aa = Math.max(0.06, 0.72 / pitch);
  return 1 - smoothstep(radius - aa, radius + aa, dist);
}

/**
 * Composite Informative Drawings neural line art + AnimeGANv2 Hayao cel fills + real procedural
 * 45° screentone halftone dots into either:
 *   - "cel-ink": Painterly Hayao cel fills + subtle halftone shadow texture + crisp ink contours
 *   - "screentone": Classic B&W tankōbon manga with crisp black ink + rotated dot screentones
 *   - "coloring-sheet": Pure white printable coloring-book line sheet with crisp dark ink outlines
 */
export function compositeMangaInk({
  lineRgba,
  celRgba = null,
  srcRgba = null,
  width,
  height,
  finish = "cel-ink",
  inkThreshold = 0.62,
  halftoneDensity = 0.28,
  halftoneScale = 7,
  celBlend = 0.88,
}) {
  const n = width * height;
  const out = new Uint8ClampedArray(n * 4);
  const thresh = clamp(inkThreshold, 0.2, 0.9);
  const density = finish === "coloring-sheet" ? 0 : clamp(halftoneDensity, 0, 1);
  const scale = clamp(halftoneScale, 4, 14);
  const celAmt = finish === "coloring-sheet" ? 0 : finish === "screentone" ? clamp(celBlend, 0, 1) * 0.25 : clamp(celBlend, 0, 1);

  const paperR = finish === "coloring-sheet" ? 255 : 249;
  const paperG = finish === "coloring-sheet" ? 255 : 248;
  const paperB = finish === "coloring-sheet" ? 255 : 244;

  const inkR = finish === "coloring-sheet" ? 16 : 22;
  const inkG = finish === "coloring-sheet" ? 16 : 20;
  const inkB = finish === "coloring-sheet" ? 16 : 24;

  const edgeLow = finish === "coloring-sheet" ? thresh - 0.14 : thresh - 0.18;
  const edgeHigh = finish === "coloring-sheet" ? thresh + 0.04 : thresh + 0.08;

  let inkPixels = 0;
  let halftonePixels = 0;
  let nanCount = 0;

  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const idx = y * width + x;
      const o = idx * 4;

      const lineVal = lineRgba ? lineRgba[o] / 255 : 1;
      const inkStrength = 1 - smoothstep(edgeLow, edgeHigh, lineVal);
      if (inkStrength >= 0.45) inkPixels += 1;

      // Base fill: interpolate warm/pure manga paper -> AnimeGAN cel shading (or fallback source)
      let baseR = paperR;
      let baseG = paperG;
      let baseB = paperB;
      const toneBuf = celRgba || srcRgba;

      if (toneBuf && celAmt > 0.001) {
        baseR = paperR + (toneBuf[o] - paperR) * celAmt;
        baseG = paperG + (toneBuf[o + 1] - paperG) * celAmt;
        baseB = paperB + (toneBuf[o + 2] - paperB) * celAmt;
      }

      // Procedural 45-degree screentone dot halftone keyed to cel/source luminance
      if (density > 0.001 && toneBuf) {
        const luma = (toneBuf[o] * 0.2126 + toneBuf[o + 1] * 0.7152 + toneBuf[o + 2] * 0.0722) / 255;
        const dotCov = computeScreentoneDot(x, y, 1 - luma, { scale, density });
        if (dotCov > 0.2) halftonePixels += 1;

        if (finish === "screentone") {
          // Crisp dark halftone dots over warm manga paper
          baseR = baseR * (1 - dotCov) + inkR * dotCov;
          baseG = baseG * (1 - dotCov) + inkG * dotCov;
          baseB = baseB * (1 - dotCov) + inkB * dotCov;
        } else {
          // Subtle shadow-band halftone print darkening over Hayao cel fills
          const shade = 1 - dotCov * 0.36;
          baseR *= shade;
          baseG *= shade;
          baseB *= shade;
        }
      }

      // Composite crisp neural ink outlines on top
      const r = baseR * (1 - inkStrength) + inkR * inkStrength;
      const g = baseG * (1 - inkStrength) + inkG * inkStrength;
      const b = baseB * (1 - inkStrength) + inkB * inkStrength;

      if (!Number.isFinite(r) || !Number.isFinite(g) || !Number.isFinite(b)) {
        nanCount += 1;
        out[o] = paperR;
        out[o + 1] = paperG;
        out[o + 2] = paperB;
        out[o + 3] = 255;
      } else {
        out[o] = clamp(r, 0, 255);
        out[o + 1] = clamp(g, 0, 255);
        out[o + 2] = clamp(b, 0, 255);
        out[o + 3] = 255;
      }
    }
  }

  return {
    rgba: out,
    width,
    height,
    inkCoverage: n > 0 ? Number((inkPixels / n).toFixed(4)) : 0,
    halftoneCoverage: n > 0 ? Number((halftonePixels / n).toFixed(4)) : 0,
    nanCount,
  };
}

/** Combine left [0..splitX) from beforeRgba and right [splitX..width) from afterRgba. */
export function compositeSplitWipe(beforeRgba, afterRgba, width, height, splitFraction = 0.5) {
  const frac = clamp(splitFraction, 0, 1);
  const splitX = Math.round(width * frac);
  const out = new Uint8ClampedArray(width * height * 4);
  for (let y = 0; y < height; y++) {
    const rowOff = y * width * 4;
    const splitOff = rowOff + splitX * 4;
    const rowEnd = rowOff + width * 4;
    if (splitX > 0) out.set(beforeRgba.subarray(rowOff, splitOff), rowOff);
    if (splitX < width) out.set(afterRgba.subarray(splitOff, rowEnd), splitOff);
  }
  return out;
}

// ── Layered JSON Preset Serialization & OWASP Neutralization ─────────────────

export function sanitizePresetText(value) {
  const s = String(value ?? "").replace(/[\u0000-\u0008\u000B\u000C\u000E-\u001F\u007F]/g, "").trim();
  if (/^[=+\-@\t\r]/.test(s)) return `'${s}`;
  return s;
}

export function buildLayeredPresetJson({
  mode = DEFAULT_PARAMS.mode,
  plateId = PLATE_PRESETS[0].id,
  plateLabel = PLATE_PRESETS[0].label,
  width = 0,
  height = 0,
  splitPct = DEFAULT_PARAMS.splitPct,
  vintage = {},
  manga = {},
  diagnostics = {},
} = {}) {
  const payload = {
    schema: PRESET_SCHEMA,
    studio: "Colorize & Manga Ink Studio",
    exportedAt: new Date().toISOString(),
    mode: mode === "manga" ? "manga" : "vintage",
    plate: {
      id: sanitizePresetText(plateId),
      label: sanitizePresetText(plateLabel),
      width: Math.max(0, Math.round(Number(width) || 0)),
      height: Math.max(0, Math.round(Number(height) || 0)),
    },
    splitWipePct: Math.round(clamp(splitPct, 0, 100)),
    layers: {
      vintageColorize: {
        view: sanitizePresetText(vintage.view || DEFAULT_PARAMS.vintageView),
        saturation: Number(clamp(vintage.saturation ?? DEFAULT_PARAMS.saturation, 0, 2.2).toFixed(2)),
        warmth: Math.round(clamp(vintage.warmth ?? DEFAULT_PARAMS.warmth, -100, 100)),
        bwBlend: Number(clamp(vintage.bwBlend ?? DEFAULT_PARAMS.bwBlend, 0, 1).toFixed(2)),
      },
      mangaInkCel: {
        finish: sanitizePresetText(manga.finish || DEFAULT_PARAMS.mangaFinish),
        view: sanitizePresetText(manga.view || DEFAULT_PARAMS.mangaView),
        inkThreshold: Number(clamp(manga.inkThreshold ?? DEFAULT_PARAMS.inkThreshold, 0.2, 0.9).toFixed(2)),
        halftoneDensity: Number(clamp(manga.halftoneDensity ?? DEFAULT_PARAMS.halftoneDensity, 0, 1).toFixed(2)),
        halftoneScale: Math.round(clamp(manga.halftoneScale ?? DEFAULT_PARAMS.halftoneScale, 4, 14)),
        celBlend: Number(clamp(manga.celBlend ?? DEFAULT_PARAMS.celBlend, 0, 1).toFixed(2)),
      },
    },
    models: {
      ddcolor: { id: DDCOLOR_MODEL_ID, sizeMB: DDCOLOR_SIZE_MB, dtype: DDCOLOR_DTYPE, license: DDCOLOR_LICENSE },
      lineart: { id: LINEART_MODEL_ID, sizeMB: LINEART_SIZE_MB, dtype: LINEART_DTYPE, license: LINEART_LICENSE },
      animegan: { id: ANIMEGAN_MODEL_ID, sizeMB: ANIMEGAN_SIZE_MB, dtype: ANIMEGAN_DTYPE, license: ANIMEGAN_LICENSE },
    },
    diagnostics: {
      ddcolorMs: Number.isFinite(diagnostics.ddcolorMs) ? Math.round(diagnostics.ddcolorMs) : null,
      lineartMs: Number.isFinite(diagnostics.lineartMs) ? Math.round(diagnostics.lineartMs) : null,
      animeganMs: Number.isFinite(diagnostics.animeganMs) ? Math.round(diagnostics.animeganMs) : null,
      compositeMs: Number.isFinite(diagnostics.compositeMs) ? Math.round(diagnostics.compositeMs) : null,
      aStd: Number.isFinite(diagnostics.aStd) ? Number(diagnostics.aStd.toFixed(2)) : null,
      bStd: Number.isFinite(diagnostics.bStd) ? Number(diagnostics.bStd.toFixed(2)) : null,
      inkCoverage: Number.isFinite(diagnostics.inkCoverage) ? Number(diagnostics.inkCoverage.toFixed(4)) : null,
      styleDelta: Number.isFinite(diagnostics.styleDelta) ? Number(diagnostics.styleDelta.toFixed(4)) : null,
      nanCount: Number.isFinite(diagnostics.nanCount) ? Math.max(0, Math.round(diagnostics.nanCount)) : 0,
    },
  };
  return JSON.stringify(payload, null, 2);
}

export function parseLayeredPresetJson(rawText) {
  const parsed = JSON.parse(String(rawText));
  if (!parsed || typeof parsed !== "object" || parsed.schema !== PRESET_SCHEMA) {
    throw new Error(`Expected preset schema ${PRESET_SCHEMA}`);
  }
  const v = parsed.layers?.vintageColorize || {};
  const m = parsed.layers?.mangaInkCel || {};
  const mode = parsed.mode === "manga" ? "manga" : "vintage";
  const mangaFinish = MANGA_FINISHES.some((f) => f.id === m.finish) ? m.finish : DEFAULT_PARAMS.mangaFinish;
  return {
    mode,
    splitPct: Math.round(clamp(parsed.splitWipePct ?? DEFAULT_PARAMS.splitPct, 0, 100)),
    saturation: Number(clamp(v.saturation ?? DEFAULT_PARAMS.saturation, 0, 2.2).toFixed(2)),
    warmth: Math.round(clamp(v.warmth ?? DEFAULT_PARAMS.warmth, -100, 100)),
    bwBlend: Number(clamp(v.bwBlend ?? DEFAULT_PARAMS.bwBlend, 0, 1).toFixed(2)),
    mangaFinish,
    inkThreshold: Number(clamp(m.inkThreshold ?? DEFAULT_PARAMS.inkThreshold, 0.2, 0.9).toFixed(2)),
    halftoneDensity: Number(clamp(m.halftoneDensity ?? DEFAULT_PARAMS.halftoneDensity, 0, 1).toFixed(2)),
    halftoneScale: Math.round(clamp(m.halftoneScale ?? DEFAULT_PARAMS.halftoneScale, 4, 14)),
    celBlend: Number(clamp(m.celBlend ?? DEFAULT_PARAMS.celBlend, 0, 1).toFixed(2)),
  };
}
