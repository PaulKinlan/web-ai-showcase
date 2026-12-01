// Sprite Forge Core — Pure-ESM Pixel-Art Cartridge Engine (zero DOM dependencies).
//
// Grounded model artifacts & sizes (verified live against Hugging Face API + Chrome ORT 1.21.0):
//   Stage 1: ihor-umanets/pixelsprite-canvas-v2 (80.31 MB total: onnx/decoder.onnx 0.53 MB +
//            onnx/decoder.f16 76.64 MB + onnx/embeddings.bin 3.12 MB + embeddings.json + palette.json)
//            License: CC BY-NC 4.0 weights / Apache-2.0 inference code (Ihor Umanets)
//   Stage 2: BritishWerewolf/U-2-Netp (4.57 MB fp32, onnxruntime-web 1.21.0, Apache-2.0)
//            Reuses ../../models/u-2-netp/worker.js directly for photo-to-silhouette extraction.
//   Stage 3 (optional): Xenova/paraphrase-multilingual-MiniLM-L12-v2 (118.31 MB q8, Transformers.js 3.7.5,
//            Apache-2.0). Reuses ../../models/distilbert-base-multilingual-cased-ner-hrl/embed-worker.js
//            for arbitrary custom captions in English, Russian, and Ukrainian beyond the 15 presets.

export const PIXELSPRITE_MODEL_ID = "ihor-umanets/pixelsprite-canvas-v2";
export const PIXELSPRITE_REVISION = "0a29494e9fc020a26feb6f97ec2047fc207ce898";
export const PIXELSPRITE_RUNTIME = "onnxruntime-web 1.21.0";
export const PIXELSPRITE_DTYPE = "fp16→fp32";
// 527,408 + 76,635,138 + 3,117,056 + 1,343 + 15,880 = 80,296,825 B (~80.30 MB)
export const PIXELSPRITE_SIZE_MB = 80.3;

export const PIXELSPRITE_HF_BASE =
  `https://huggingface.co/${PIXELSPRITE_MODEL_ID}/resolve/${PIXELSPRITE_REVISION}`;

export const PIXELSPRITE_URLS = Object.freeze({
  decoder: `${PIXELSPRITE_HF_BASE}/onnx/decoder.onnx`,
  weights: `${PIXELSPRITE_HF_BASE}/onnx/decoder.f16`,
  embJson: `${PIXELSPRITE_HF_BASE}/onnx/embeddings.json`,
  embBin: `${PIXELSPRITE_HF_BASE}/onnx/embeddings.bin`,
  palette: `${PIXELSPRITE_HF_BASE}/palette.json`,
});

export const U2NETP_MODEL_ID = "BritishWerewolf/U-2-Netp";
export const U2NETP_RUNTIME = "onnxruntime-web 1.21.0";
export const U2NETP_DTYPE = "fp32";
export const U2NETP_SIZE_MB = 4.57;
export const U2NETP_INPUT_SIZE = 320;

export const MINILM_MODEL_ID = "Xenova/paraphrase-multilingual-MiniLM-L12-v2";
export const MINILM_RUNTIME = "transformers.js";
export const MINILM_DTYPE = "q8";
export const MINILM_SIZE_MB = 118.31;

export const CORE_PACK_SIZE_MB = Number((PIXELSPRITE_SIZE_MB + U2NETP_SIZE_MB).toFixed(2));
export const FULL_PACK_SIZE_MB = Number((CORE_PACK_SIZE_MB + MINILM_SIZE_MB).toFixed(2));

export const SUPPORTED_SIZES = Object.freeze([16, 24, 32]);
export const MAX_UPLOAD_BYTES = 20 * 1024 * 1024;
export const CARTRIDGE_SLOTS = 4;

export const DEFAULT_PARAMS = Object.freeze({
  size: 16,
  seed: 7,
  gShape: 1.0,
  gColour: 2.0,
  temperature: 1.0,
  topP: 1.0,
  fastSinglePass: false,
  paletteId: "native",
  ditherMode: "none",
  saliencyThreshold: 0.45,
});

// ── Rights-Cleared Object Photos (media/assets/* only — zero people, zero unverified images) ──

export const PHOTO_PRESETS = Object.freeze([
  Object.freeze({
    id: "fashion-sneaker",
    label: "Canvas Sneaker",
    caption: "vintage red sneaker",
    defaultPrompt: "frost sword",
    src: "../../media/assets/fashion-sneaker.webp",
    fallbackSrc: "../../media/assets/fashion-sneaker.jpg",
    license: "CC0-1.0",
    attribution:
      "Daderot — Keds Champion sneaker, woman's, 1916 — via Wikimedia Commons — CC0 1.0",
    sourceUrl:
      "https://commons.wikimedia.org/wiki/File:Keds_Champion_sneaker,_woman%27s,_1916_-_Bata_Shoe_Museum_-_DSC00729.JPG",
  }),
  Object.freeze({
    id: "obj-cat",
    label: "Sitting Cat",
    caption: "orange pixel cat",
    defaultPrompt: "green slime",
    src: "../../media/assets/obj-cat.webp",
    fallbackSrc: "../../media/assets/obj-cat.jpg",
    license: "CC-BY-SA-4.0",
    attribution:
      "Smirkybec — Female cat sitting down on sofa.jpg — via Wikimedia Commons — CC BY-SA 4.0",
    sourceUrl: "https://commons.wikimedia.org/wiki/File:Female_cat_sitting_down_on_sofa.jpg",
  }),
  Object.freeze({
    id: "dog-outdoor",
    label: "Standing Dog",
    caption: "brown terrier dog",
    defaultPrompt: "wooden shield",
    src: "../../media/assets/dog-outdoor.webp",
    fallbackSrc: "../../media/assets/dog-outdoor.jpg",
    license: "CC-BY-4.0",
    attribution:
      "Collins, Tudor Washington, 1898-1970, photographer — Portrait of a dog standing on the grass (AM 76499-1).jpg — via Wikimedia Commons — CC BY 4.0",
    sourceUrl:
      "https://commons.wikimedia.org/wiki/File%3APortrait_of_a_dog_standing_on_the_grass_(AM_76499-1).jpg",
  }),
  Object.freeze({
    id: "food-pizza",
    label: "Round Pizza",
    caption: "pepperoni pizza",
    defaultPrompt: "pink cupcake",
    src: "../../media/assets/food-pizza.webp",
    fallbackSrc: "../../media/assets/food-pizza.jpg",
    license: "CC-BY-SA-4.0",
    attribution:
      "JIP — Convenience food pizza on a round plate.jpg — via Wikimedia Commons — CC BY-SA 4.0",
    sourceUrl:
      "https://commons.wikimedia.org/wiki/File:Convenience_food_pizza_on_a_round_plate.jpg",
  }),
  Object.freeze({
    id: "bicycle-object",
    label: "Mountain Bike",
    caption: "retro pixel bicycle",
    defaultPrompt: "treasure chest",
    src: "../../media/assets/bicycle-object.webp",
    fallbackSrc: "../../media/assets/bicycle-object.jpg",
    license: "Public-Domain",
    attribution:
      "Ingolfson — Mountain Bike In The Snow.jpg — via Wikimedia Commons — Public domain",
    sourceUrl: "https://commons.wikimedia.org/wiki/File%3AMountain_Bike_In_The_Snow.jpg",
  }),
]);

// ── 8 First-Party Procedural 16×16 Starter Silhouettes (exact-outline colorization targets) ──

const SILHOUETTE_GRIDS = Object.freeze({
  heart: [
    "................",
    "................",
    "...XXXX..XXXX...",
    "..XXXXXXXXXXXX..",
    ".XXXXXXXXXXXXXX.",
    ".XXXXXXXXXXXXXX.",
    ".XXXXXXXXXXXXXX.",
    "..XXXXXXXXXXXX..",
    "...XXXXXXXXXX...",
    "....XXXXXXXX....",
    ".....XXXXXX.....",
    "......XXXX......",
    ".......XX.......",
    "................",
    "................",
    "................",
  ],
  sword: [
    "............XXX.",
    "...........XXXX.",
    "..........XXXX..",
    ".........XXXX...",
    "........XXXX....",
    ".......XXXX.....",
    "......XXXX......",
    ".....XXXX.......",
    "..X.XXXX........",
    "...XXXX.........",
    "..XXXXX.........",
    ".XXXX.XX........",
    ".XXX...X........",
    ".XX.............",
    "................",
    "................",
  ],
  shield: [
    "................",
    "...XXXXXXXXXX...",
    "..XXXXXXXXXXXX..",
    "..XXXXXXXXXXXX..",
    "..XXXXXXXXXXXX..",
    "..XXXXXXXXXXXX..",
    "..XXXXXXXXXXXX..",
    "..XXXXXXXXXXXX..",
    "...XXXXXXXXXX...",
    "...XXXXXXXXXX...",
    "....XXXXXXXX....",
    ".....XXXXXX.....",
    "......XXXX......",
    ".......XX.......",
    "................",
    "................",
  ],
  potion: [
    "......XXXX......",
    "......XXXX......",
    ".......XX.......",
    "......XXXX......",
    ".....XXXXXX.....",
    "....XXXXXXXX....",
    "...XXXXXXXXXX...",
    "..XXXXXXXXXXXX..",
    "..XXXXXXXXXXXX..",
    "..XXXXXXXXXXXX..",
    "..XXXXXXXXXXXX..",
    "...XXXXXXXXXX...",
    "....XXXXXXXX....",
    ".....XXXXXX.....",
    "................",
    "................",
  ],
  mushroom: [
    ".....XXXXXX.....",
    "...XXXXXXXXXX...",
    "..XXXXXXXXXXXX..",
    ".XXXXXXXXXXXXXX.",
    ".XXXXXXXXXXXXXX.",
    ".XXXXXXXXXXXXXX.",
    "..XXXXXXXXXXXX..",
    ".....XXXXXX.....",
    ".....XXXXXX.....",
    ".....XXXXXX.....",
    ".....XXXXXX.....",
    "....XXXXXXXX....",
    "....XXXXXXXX....",
    ".....XXXXXX.....",
    "................",
    "................",
  ],
  ghost: [
    ".....XXXXXX.....",
    "...XXXXXXXXXX...",
    "..XXXXXXXXXXXX..",
    "..XXXXXXXXXXXX..",
    ".XXXXXXXXXXXXXX.",
    ".XXXXXXXXXXXXXX.",
    ".XXXXXXXXXXXXXX.",
    ".XXXXXXXXXXXXXX.",
    ".XXXXXXXXXXXXXX.",
    ".XXXXXXXXXXXXXX.",
    ".XXXXXXXXXXXXXX.",
    ".XXXXXXXXXXXXXX.",
    ".XXX.XXXXXX.XXX.",
    ".XX...XXXX...XX.",
    "................",
    "................",
  ],
  crown: [
    "................",
    "................",
    "................",
    ".X.....XX.....X.",
    ".XX...XXXX...XX.",
    ".XXX..XXXX..XXX.",
    ".XXXX.XXXX.XXXX.",
    ".XXXXXXXXXXXXXX.",
    ".XXXXXXXXXXXXXX.",
    ".XXXXXXXXXXXXXX.",
    "..XXXXXXXXXXXX..",
    "..XXXXXXXXXXXX..",
    "..XXXXXXXXXXXX..",
    "................",
    "................",
    "................",
  ],
  gem: [
    "................",
    "....XXXXXXXX....",
    "...XXXXXXXXXX...",
    "..XXXXXXXXXXXX..",
    ".XXXXXXXXXXXXXX.",
    ".XXXXXXXXXXXXXX.",
    "..XXXXXXXXXXXX..",
    "...XXXXXXXXXX...",
    "....XXXXXXXX....",
    ".....XXXXXX.....",
    "......XXXX......",
    ".......XX.......",
    "................",
    "................",
    "................",
    "................",
  ],
});

export const SILHOUETTE_PRESETS = Object.freeze([
  Object.freeze({ id: "heart", label: "Ruby Heart", suggestedPrompt: "red potion" }),
  Object.freeze({ id: "sword", label: "Rune Blade", suggestedPrompt: "frost sword" }),
  Object.freeze({ id: "shield", label: "Crest Shield", suggestedPrompt: "wooden shield" }),
  Object.freeze({ id: "potion", label: "Alchemist Flask", suggestedPrompt: "red potion" }),
  Object.freeze({ id: "mushroom", label: "Forest Cap", suggestedPrompt: "blue mushroom" }),
  Object.freeze({ id: "ghost", label: "Arcade Ghost", suggestedPrompt: "fire skull" }),
  Object.freeze({ id: "crown", label: "Royal Crown", suggestedPrompt: "golden crown" }),
  Object.freeze({ id: "gem", label: "Cut Crystal", suggestedPrompt: "a teal cookie jar" }),
]);

// ── Authentic Hardware Palettes (RGB integer tuples only — zero hex literals) ──

const GAMEBOY_COLORS = Object.freeze([
  [15, 56, 15],
  [48, 98, 48],
  [139, 172, 15],
  [155, 188, 15],
]);

const PICO8_COLORS = Object.freeze([
  [0, 0, 0],
  [29, 43, 83],
  [126, 37, 83],
  [0, 135, 81],
  [171, 82, 54],
  [95, 87, 79],
  [194, 195, 199],
  [255, 241, 232],
  [255, 0, 77],
  [255, 163, 0],
  [255, 236, 39],
  [0, 228, 54],
  [41, 173, 255],
  [131, 118, 156],
  [255, 119, 168],
  [255, 204, 170],
]);

// Authentic 2C02 NES master palette (54 distinct sRGB entries)
const NES_COLORS = Object.freeze([
  [84, 84, 84], [0, 30, 116], [8, 16, 144], [48, 0, 136], [68, 0, 100], [92, 0, 48],
  [84, 4, 0], [60, 24, 0], [32, 42, 0], [8, 58, 0], [0, 64, 0], [0, 60, 0], [0, 50, 60], [0, 0, 0],
  [152, 150, 152], [8, 76, 196], [48, 50, 236], [92, 30, 228], [136, 20, 176], [160, 20, 100],
  [152, 34, 32], [120, 60, 0], [84, 90, 0], [40, 114, 0], [8, 124, 0], [0, 118, 40], [0, 102, 120],
  [236, 238, 236], [76, 154, 236], [120, 124, 236], [176, 98, 236], [228, 84, 236], [236, 88, 180],
  [236, 106, 100], [212, 136, 32], [160, 170, 0], [116, 196, 0], [76, 208, 32], [56, 204, 108],
  [56, 180, 204], [60, 60, 60],
  [168, 204, 236], [188, 188, 236], [212, 178, 236], [236, 174, 236], [236, 174, 212],
  [236, 180, 176], [228, 196, 144], [204, 210, 120], [180, 222, 120], [168, 226, 144],
  [152, 226, 180], [160, 214, 228], [160, 162, 160],
]);

const CGA_COLORS = Object.freeze([
  [17, 17, 26],
  [85, 255, 255],
  [255, 85, 255],
  [255, 255, 255],
]);

const INK_1BIT_COLORS = Object.freeze([
  [25, 24, 22],
  [249, 248, 244],
]);

export const HARDWARE_PALETTES = Object.freeze([
  Object.freeze({
    id: "native",
    label: "Indexed 1024",
    shortLabel: "1024 OKLab",
    countLabel: "1,024 colors",
    colors: null,
  }),
  Object.freeze({
    id: "gameboy",
    label: "Game Boy DMG",
    shortLabel: "Game Boy",
    countLabel: "4 shades",
    colors: GAMEBOY_COLORS,
  }),
  Object.freeze({
    id: "pico8",
    label: "PICO-8",
    shortLabel: "PICO-8",
    countLabel: "16 colors",
    colors: PICO8_COLORS,
  }),
  Object.freeze({
    id: "nes",
    label: "NES 2C02",
    shortLabel: "NES 54",
    countLabel: "54 colors",
    colors: NES_COLORS,
  }),
  Object.freeze({
    id: "cga",
    label: "CGA Mode 4",
    shortLabel: "CGA 4",
    countLabel: "4 colors",
    colors: CGA_COLORS,
  }),
  Object.freeze({
    id: "ink1bit",
    label: "1-Bit Ink",
    shortLabel: "1-Bit Ink",
    countLabel: "2 tones",
    colors: INK_1BIT_COLORS,
  }),
]);

export function clamp(val, min, max) {
  return Math.min(max, Math.max(min, val));
}

export function rgbCss(rgb) {
  const [r = 0, g = 0, b = 0] = rgb || [];
  return `rgb(${clamp(Math.round(r), 0, 255)} ${clamp(Math.round(g), 0, 255)} ${clamp(Math.round(b), 0, 255)})`;
}

export function getHardwarePalette(id) {
  return HARDWARE_PALETTES.find((p) => p.id === id) || HARDWARE_PALETTES[0];
}

export function getPhotoPreset(id) {
  return PHOTO_PRESETS.find((p) => p.id === id) || PHOTO_PRESETS[0];
}

// ── sRGB -> OKLab Conversion & Perceptual Hardware Palette Quantization ──

function srgbToLinear(u8) {
  const c = u8 / 255;
  return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
}

export function rgbToOklab(r, g, b) {
  const rl = srgbToLinear(r);
  const gl = srgbToLinear(g);
  const bl = srgbToLinear(b);
  const l = Math.cbrt(0.4122214708 * rl + 0.5363325363 * gl + 0.0514459929 * bl);
  const m = Math.cbrt(0.2119034982 * rl + 0.6806995451 * gl + 0.1073969566 * bl);
  const s = Math.cbrt(0.0883024619 * rl + 0.2817188376 * gl + 0.6299787005 * bl);
  return [
    0.2104542553 * l + 0.793617785 * m - 0.0040720468 * s,
    1.9779984951 * l - 2.428592205 * m + 0.4505937099 * s,
    0.0259040371 * l + 0.7827717662 * m - 0.808675766 * s,
  ];
}

const OKLAB_CACHE = new Map();
function getPaletteOklab(palette) {
  if (OKLAB_CACHE.has(palette.id)) return OKLAB_CACHE.get(palette.id);
  const labs = (palette.colors || []).map(([r, g, b]) => rgbToOklab(r, g, b));
  OKLAB_CACHE.set(palette.id, labs);
  return labs;
}

const BAYER_2X2 = [
  [-0.375, 0.125],
  [0.375, -0.125],
];

/**
 * Quantize an RGBA pixel sprite non-destructively to a retro hardware palette in OKLab space,
 * preserving alpha transparency (a < 128 -> transparent) and supporting optional Bayer 2x2 dithering.
 */
export function quantizeRgbaToPalette(rgba, size, paletteId = "native", ditherMode = "none") {
  const out = new Uint8ClampedArray(rgba);
  const palette = getHardwarePalette(paletteId);
  if (!palette.colors || palette.colors.length === 0) {
    return out;
  }
  const colors = palette.colors;
  const labs = getPaletteOklab(palette);
  const useDither = ditherMode === "bayer2x2";
  // For tiny palettes (Game Boy 4 / 1-Bit 2), map luminance rank gently in OKLab L + chroma
  const isMonoLike = palette.id === "gameboy" || palette.id === "ink1bit";
  const ditherStrength = isMonoLike ? 0.11 : 0.055;

  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const idx = (y * size + x) * 4;
      if (out[idx + 3] < 128) {
        out[idx] = 0;
        out[idx + 1] = 0;
        out[idx + 2] = 0;
        out[idx + 3] = 0;
        continue;
      }
      const [L0, a0, b0] = rgbToOklab(out[idx], out[idx + 1], out[idx + 2]);
      const bias = useDither ? BAYER_2X2[y & 1][x & 1] * ditherStrength : 0;
      const L = clamp(L0 + bias, 0, 1);

      let bestIdx = 0;
      let bestDist = Infinity;
      for (let k = 0; k < colors.length; k++) {
        const [pL, pa, pb] = labs[k];
        const dL = L - pL;
        const dist = isMonoLike
          ? dL * dL
          : dL * dL + (a0 - pa) * (a0 - pa) + (b0 - pb) * (b0 - pb);
        if (dist < bestDist) {
          bestDist = dist;
          bestIdx = k;
        }
      }
      const picked = colors[bestIdx];
      out[idx] = picked[0];
      out[idx + 1] = picked[1];
      out[idx + 2] = picked[2];
      out[idx + 3] = 255;
    }
  }
  return out;
}

// ── Starter Silhouettes & U-2-Netp Saliency -> Binary Pixel Mask ──

export function resizeMaskNearest(srcMask, srcSize, dstSize) {
  if (srcSize === dstSize) return new Uint8Array(srcMask);
  const dst = new Uint8Array(dstSize * dstSize);
  for (let y = 0; y < dstSize; y++) {
    const sy = Math.min(srcSize - 1, Math.floor((y * srcSize) / dstSize));
    for (let x = 0; x < dstSize; x++) {
      const sx = Math.min(srcSize - 1, Math.floor((x * srcSize) / dstSize));
      dst[y * dstSize + x] = srcMask[sy * srcSize + sx] ? 1 : 0;
    }
  }
  return dst;
}

export function buildPresetSilhouetteMask(presetId, targetSize = 16) {
  const rows = SILHOUETTE_GRIDS[presetId] || SILHOUETTE_GRIDS.heart;
  const base = new Uint8Array(16 * 16);
  for (let y = 0; y < 16; y++) {
    const row = rows[y] || "";
    for (let x = 0; x < 16; x++) {
      base[y * 16 + x] = row[x] === "X" ? 1 : 0;
    }
  }
  return resizeMaskNearest(base, 16, targetSize);
}

/**
 * Compute aspect-preserving letterbox layout for Stage 2 U-2-Netp (320x320 square input).
 */
export function computeU2NetLayout(srcW, srcH, targetSize = U2NETP_INPUT_SIZE) {
  const w = Math.max(1, Math.round(srcW));
  const h = Math.max(1, Math.round(srcH));
  const scale = targetSize / Math.max(w, h);
  const drawW = Math.max(1, Math.min(targetSize, Math.round(w * scale)));
  const drawH = Math.max(1, Math.min(targetSize, Math.round(h * scale)));
  return {
    targetSize,
    srcW: w,
    srcH: h,
    drawW,
    drawH,
    padRight: targetSize - drawW,
    padBottom: targetSize - drawH,
  };
}

/**
 * Convert U-2-Netp normalized saliency [0..1] (320x320) into a crisp centered binary pixel
 * silhouette mask of dimensions targetSize x targetSize (16, 24, or 32) with 1px safety margin.
 */
export function extractSilhouetteFromSaliency(
  mask320,
  { drawW = U2NETP_INPUT_SIZE, drawH = U2NETP_INPUT_SIZE, maskSide = U2NETP_INPUT_SIZE } = {},
  targetSize = 16,
  threshold = 0.45,
) {
  const thr = clamp(Number(threshold) || 0.45, 0.05, 0.95);
  const effW = clamp(Math.round(drawW), 1, maskSide);
  const effH = clamp(Math.round(drawH), 1, maskSide);

  let minX = effW;
  let minY = effH;
  let maxX = -1;
  let maxY = -1;
  for (let y = 0; y < effH; y++) {
    const rowOff = y * maskSide;
    for (let x = 0; x < effW; x++) {
      if (mask320[rowOff + x] >= thr) {
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
    }
  }

  const out = new Uint8Array(targetSize * targetSize);
  if (maxX < minX || maxY < minY) {
    return { mask: out, filledPixels: 0, coveragePct: 0, bbox: null };
  }

  const bw = maxX - minX + 1;
  const bh = maxY - minY + 1;
  const margin = targetSize >= 24 ? 2 : 1;
  const inner = Math.max(4, targetSize - margin * 2);
  const scale = inner / Math.max(bw, bh);
  const scaledW = Math.max(1, Math.round(bw * scale));
  const scaledH = Math.max(1, Math.round(bh * scale));
  const offX = Math.floor((targetSize - scaledW) / 2);
  const offY = Math.floor((targetSize - scaledH) / 2);

  let filled = 0;
  for (let ty = 0; ty < scaledH; ty++) {
    const sy0 = minY + Math.floor((ty * bh) / scaledH);
    const sy1 = Math.max(sy0 + 1, minY + Math.floor(((ty + 1) * bh) / scaledH));
    for (let tx = 0; tx < scaledW; tx++) {
      const sx0 = minX + Math.floor((tx * bw) / scaledW);
      const sx1 = Math.max(sx0 + 1, minX + Math.floor(((tx + 1) * bw) / scaledW));
      let sum = 0;
      let cnt = 0;
      for (let sy = sy0; sy < sy1 && sy < effH; sy++) {
        const rowOff = sy * maskSide;
        for (let sx = sx0; sx < sx1 && sx < effW; sx++) {
          sum += mask320[rowOff + sx];
          cnt += 1;
        }
      }
      if (cnt > 0 && sum / cnt >= thr) {
        const dy = offY + ty;
        const dx = offX + tx;
        if (dx >= 0 && dx < targetSize && dy >= 0 && dy < targetSize) {
          out[dy * targetSize + dx] = 1;
          filled += 1;
        }
      }
    }
  }

  return {
    mask: out,
    filledPixels: filled,
    coveragePct: Number(((filled / (targetSize * targetSize)) * 100).toFixed(1)),
    bbox: { minX, minY, maxX, maxY, width: bw, height: bh },
  };
}

// ── Pixel-Grid Direct Manipulation Ops (Paint, Erase, Mirror, Flood-Fill, Flip) ──

export function paintPixel(rgba, size, x, y, colorRgba, { mirrorX = false } = {}) {
  const coords = [[x, y]];
  if (mirrorX) {
    const mx = size - 1 - x;
    if (mx !== x) coords.push([mx, y]);
  }
  let changed = 0;
  for (const [px, py] of coords) {
    if (px < 0 || px >= size || py < 0 || py >= size) continue;
    const idx = (py * size + px) * 4;
    if (
      rgba[idx] !== colorRgba[0] ||
      rgba[idx + 1] !== colorRgba[1] ||
      rgba[idx + 2] !== colorRgba[2] ||
      rgba[idx + 3] !== colorRgba[3]
    ) {
      rgba[idx] = colorRgba[0];
      rgba[idx + 1] = colorRgba[1];
      rgba[idx + 2] = colorRgba[2];
      rgba[idx + 3] = colorRgba[3];
      changed += 1;
    }
  }
  return changed;
}

export function paintMaskBit(mask, size, x, y, bitValue, { mirrorX = false } = {}) {
  const val = bitValue ? 1 : 0;
  const coords = [[x, y]];
  if (mirrorX) {
    const mx = size - 1 - x;
    if (mx !== x) coords.push([mx, y]);
  }
  let changed = 0;
  for (const [px, py] of coords) {
    if (px < 0 || px >= size || py < 0 || py >= size) continue;
    const idx = py * size + px;
    if (mask[idx] !== val) {
      mask[idx] = val;
      changed += 1;
    }
  }
  return changed;
}

export function floodFillPixels(rgba, size, startX, startY, fillRgba) {
  if (startX < 0 || startX >= size || startY < 0 || startY >= size) return 0;
  const startIdx = (startY * size + startX) * 4;
  const sr = rgba[startIdx];
  const sg = rgba[startIdx + 1];
  const sb = rgba[startIdx + 2];
  const sa = rgba[startIdx + 3];
  if (sr === fillRgba[0] && sg === fillRgba[1] && sb === fillRgba[2] && sa === fillRgba[3]) {
    return 0;
  }
  const visited = new Uint8Array(size * size);
  const queue = [startY * size + startX];
  visited[startY * size + startX] = 1;
  let head = 0;
  let changed = 0;
  while (head < queue.length) {
    const p = queue[head++];
    const idx = p * 4;
    if (rgba[idx] !== sr || rgba[idx + 1] !== sg || rgba[idx + 2] !== sb || rgba[idx + 3] !== sa) {
      continue;
    }
    rgba[idx] = fillRgba[0];
    rgba[idx + 1] = fillRgba[1];
    rgba[idx + 2] = fillRgba[2];
    rgba[idx + 3] = fillRgba[3];
    changed += 1;
    const x = p % size;
    const y = (p / size) | 0;
    const neighbors = [
      [x - 1, y],
      [x + 1, y],
      [x, y - 1],
      [x, y + 1],
    ];
    for (const [nx, ny] of neighbors) {
      if (nx < 0 || nx >= size || ny < 0 || ny >= size) continue;
      const np = ny * size + nx;
      if (!visited[np]) {
        visited[np] = 1;
        queue.push(np);
      }
    }
  }
  return changed;
}

export function flipHorizontalPixels(rgba, size) {
  const out = new Uint8ClampedArray(rgba.length);
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const src = (y * size + x) * 4;
      const dst = (y * size + (size - 1 - x)) * 4;
      out[dst] = rgba[src];
      out[dst + 1] = rgba[src + 1];
      out[dst + 2] = rgba[src + 2];
      out[dst + 3] = rgba[src + 3];
    }
  }
  return out;
}

export function extractUniqueColors(rgba, maxSwatches = 32) {
  const counts = new Map();
  for (let i = 0; i < rgba.length; i += 4) {
    if (rgba[i + 3] < 128) continue;
    const key = (rgba[i] << 16) | (rgba[i + 1] << 8) | rgba[i + 2];
    counts.set(key, (counts.get(key) || 0) + 1);
  }
  return [...counts.entries()]
    .sort((a, b) => b[1] - a[1])
    .slice(0, maxSwatches)
    .map(([key, count]) => ({
      rgb: [(key >> 16) & 255, (key >> 8) & 255, key & 255],
      count,
    }));
}

export function countSpriteStats(rgba, size) {
  const total = size * size;
  let filled = 0;
  const colorSet = new Set();
  for (let i = 0; i < total; i++) {
    const off = i * 4;
    if (rgba[off + 3] >= 128) {
      filled += 1;
      colorSet.add((rgba[off] << 16) | (rgba[off + 1] << 8) | rgba[off + 2]);
    }
  }
  return {
    totalPixels: total,
    filledPixels: filled,
    transparentPixels: total - filled,
    fillPct: total > 0 ? Number(((filled / total) * 100).toFixed(1)) : 0,
    uniqueColors: colorSet.size,
  };
}

/** Decode base64-encoded little-endian Float32Array (used by Apache-2.0 presets.json). */
export function decodeBase64Float32(b64) {
  let bytes;
  if (typeof globalThis.atob === "function") {
    const bin = globalThis.atob(String(b64 || ""));
    bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  } else if (typeof globalThis.Buffer !== "undefined") {
    const buf = globalThis.Buffer.from(String(b64 || ""), "base64");
    bytes = new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength).slice();
  } else {
    throw new Error("Base64 decoding unavailable in this runtime");
  }
  if (bytes.byteLength % 4 !== 0) {
    throw new Error(`Invalid float32 base64 byte length: ${bytes.byteLength}`);
  }
  return new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);
}

// ── Real Exports: CSS Pixel Art (box-shadow), Binary Multi-Size .ICO Favicon & Sprite Sheet ──

/**
 * Generate clean single-element CSS box-shadow pixel art using modern rgb() color syntax.
 */
export function buildCssBoxShadowArt(rgba, size, pixelPx = 8, className = "pixel-sprite") {
  const px = clamp(Math.round(pixelPx), 1, 32);
  const safeClass = String(className || "pixel-sprite").replace(/[^a-zA-Z0-9_-]/g, "") || "pixel-sprite";
  const shadows = [];
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const idx = (y * size + x) * 4;
      if (rgba[idx + 3] < 128) continue;
      shadows.push(
        `  ${(x + 1) * px}px ${(y + 1) * px}px 0 rgb(${rgba[idx]} ${rgba[idx + 1]} ${rgba[idx + 2]})`,
      );
    }
  }
  const canvasPx = size * px;
  const shadowBlock = shadows.length > 0 ? shadows.join(",\n") : "  none";
  return [
    `/* Generated locally by Sprite Forge (${size}x${size} px @ ${px}px scale) */`,
    `.${safeClass} {`,
    `  position: relative;`,
    `  width: ${canvasPx}px;`,
    `  height: ${canvasPx}px;`,
    `}`,
    `.${safeClass}::before {`,
    `  content: "";`,
    `  position: absolute;`,
    `  top: -${px}px;`,
    `  left: -${px}px;`,
    `  width: ${px}px;`,
    `  height: ${px}px;`,
    `  box-shadow:`,
    `${shadowBlock};`,
    `}`,
    "",
  ].join("\n");
}

/**
 * Package one or more PNG-encoded square frames (e.g., 16x16 and 32x32) into a standards-compliant
 * binary Windows/Browser Favicon .ICO file (ICONDIR 6B + 16B ICONDIRENTRY per frame + PNG payload).
 */
export function buildFaviconIcoBytes(frames) {
  const valid = (frames || []).filter(
    (f) => f && f.bytes instanceof Uint8Array && f.bytes.byteLength > 8 && f.size > 0 && f.size <= 256,
  );
  if (valid.length === 0) {
    throw new Error("buildFaviconIcoBytes requires at least one PNG frame");
  }
  const headerSize = 6 + valid.length * 16;
  let totalBytes = headerSize;
  for (const f of valid) totalBytes += f.bytes.byteLength;

  const out = new Uint8Array(totalBytes);
  const view = new DataView(out.buffer);
  // ICONDIR: reserved=0, type=1 (ICO), count=valid.length
  view.setUint16(0, 0, true);
  view.setUint16(2, 1, true);
  view.setUint16(4, valid.length, true);

  let offset = headerSize;
  for (let i = 0; i < valid.length; i++) {
    const f = valid[i];
    const dirOff = 6 + i * 16;
    const dim = f.size === 256 ? 0 : f.size;
    view.setUint8(dirOff + 0, dim); // width
    view.setUint8(dirOff + 1, dim); // height
    view.setUint8(dirOff + 2, 0); // palette count (0 for PNG)
    view.setUint8(dirOff + 3, 0); // reserved
    view.setUint16(dirOff + 4, 1, true); // color planes
    view.setUint16(dirOff + 6, 32, true); // bits per pixel
    view.setUint32(dirOff + 8, f.bytes.byteLength, true);
    view.setUint32(dirOff + 12, offset, true);
    out.set(f.bytes, offset);
    offset += f.bytes.byteLength;
  }
  return out;
}

/**
 * Compute crisp multi-scale + multi-slot sprite sheet layout for preview modal and PNG export.
 */
export function computeSpriteSheetLayout(slotCount = 1, spriteSize = 16) {
  const count = clamp(Math.round(slotCount), 1, CARTRIDGE_SLOTS);
  const size = SUPPORTED_SIZES.includes(spriteSize) ? spriteSize : 16;
  const scales = size === 32 ? [1, 2, 4] : [1, 2, 4, 8];
  const pad = 28;
  const headerH = 58;
  const footerH = 48;
  const rowGap = 20;
  const colGap = 22;

  const scaleCols = scales.map((s) => ({ scale: s, px: size * s }));
  const rowH = Math.max(size * scales[scales.length - 1], 72);
  const gridW = scaleCols.reduce((acc, c) => acc + c.px, 0) + colGap * (scaleCols.length - 1);
  const sheetW = Math.max(540, pad * 2 + gridW + 76);
  const sheetH = headerH + pad + count * rowH + Math.max(0, count - 1) * rowGap + footerH;

  const placements = [];
  for (let r = 0; r < count; r++) {
    const rowY = headerH + r * (rowH + rowGap);
    let cursorX = pad + 64;
    for (const sc of scaleCols) {
      placements.push({
        slotIndex: r,
        scale: sc.scale,
        x: cursorX,
        y: rowY + Math.floor((rowH - sc.px) / 2),
        w: sc.px,
        h: sc.px,
      });
      cursorX += sc.px + colGap;
    }
  }
  return {
    sheetW,
    sheetH,
    spriteSize: size,
    slotCount: count,
    scales,
    pad,
    headerH,
    footerH,
    rowH,
    rowGap,
    placements,
  };
}

/**
 * Render crisp nearest-neighbor multi-scale sprite sheet onto a 2D canvas context.
 */
export function renderSpriteSheet(
  ctx,
  slotEntries,
  { paletteLabel = "Indexed 1024", title = "SPRITE FORGE · CARTRIDGE SHEET", swatches = [] } = {},
) {
  const entries = (slotEntries || []).filter((e) => e && e.rgba && e.size);
  const primarySize = entries[0]?.size || 16;
  const layout = computeSpriteSheetLayout(Math.max(1, entries.length), primarySize);

  ctx.save();
  ctx.fillStyle = "rgb(249 248 244)";
  ctx.fillRect(0, 0, layout.sheetW, layout.sheetH);

  // Subtle architectural header rule
  ctx.fillStyle = "rgb(25 24 22)";
  ctx.font = "600 15px monospace";
  ctx.fillText(title, layout.pad, 30);
  ctx.fillStyle = "rgb(87 83 78)";
  ctx.font = "12px monospace";
  ctx.fillText(
    `${primarySize}x${primarySize} PX · ${paletteLabel.toUpperCase()} · ${entries.length} SLOT(S)`,
    layout.pad,
    48,
  );

  ctx.strokeStyle = "rgb(226 221 211)";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(layout.pad, layout.headerH - 4);
  ctx.lineTo(layout.sheetW - layout.pad, layout.headerH - 4);
  ctx.stroke();

  // Slot labels + nearest-neighbor pixels
  for (let r = 0; r < entries.length; r++) {
    const entry = entries[r];
    const rowY = layout.headerH + r * (layout.rowH + layout.rowGap);
    ctx.fillStyle = "rgb(87 83 78)";
    ctx.font = "600 11px monospace";
    ctx.fillText(`SLOT ${r + 1}`, layout.pad, rowY + 22);
    ctx.font = "10px monospace";
    ctx.fillText(`#${entry.seed ?? 0}`, layout.pad, rowY + 38);
  }

  for (const p of layout.placements) {
    const entry = entries[p.slotIndex];
    if (!entry) continue;
    // Crisp light-checker backdrop behind each sprite tile
    const cell = Math.max(4, Math.min(8, Math.floor(p.w / 4)));
    for (let cy = 0; cy < p.h; cy += cell) {
      for (let cx = 0; cx < p.w; cx += cell) {
        const even = (((cx / cell) | 0) + ((cy / cell) | 0)) % 2 === 0;
        ctx.fillStyle = even ? "rgb(242 239 232)" : "rgb(230 226 218)";
        ctx.fillRect(p.x + cx, p.y + cy, Math.min(cell, p.w - cx), Math.min(cell, p.h - cy));
      }
    }
    const sz = entry.size;
    const step = p.w / sz;
    for (let y = 0; y < sz; y++) {
      for (let x = 0; x < sz; x++) {
        const off = (y * sz + x) * 4;
        if (entry.rgba[off + 3] < 128) continue;
        ctx.fillStyle = `rgb(${entry.rgba[off]} ${entry.rgba[off + 1]} ${entry.rgba[off + 2]})`;
        ctx.fillRect(
          Math.floor(p.x + x * step),
          Math.floor(p.y + y * step),
          Math.ceil(step),
          Math.ceil(step),
        );
      }
    }
    ctx.strokeStyle = "rgb(133 126 116)";
    ctx.strokeRect(p.x - 0.5, p.y - 0.5, p.w + 1, p.h + 1);
    if (p.slotIndex === 0) {
      ctx.fillStyle = "rgb(87 83 78)";
      ctx.font = "10px monospace";
      ctx.fillText(`${p.scale}x`, p.x, p.y + p.h + 13);
    }
  }

  // Palette legend swatches along footer
  const footerY = layout.sheetH - 26;
  const maxSw = Math.min(16, swatches.length);
  for (let i = 0; i < maxSw; i++) {
    const sw = swatches[i];
    ctx.fillStyle = rgbCss(sw.rgb);
    ctx.fillRect(layout.pad + i * 18, footerY, 14, 14);
    ctx.strokeStyle = "rgb(133 126 116)";
    ctx.strokeRect(layout.pad + i * 18, footerY, 14, 14);
  }
  ctx.fillStyle = "rgb(87 83 78)";
  ctx.font = "10px monospace";
  ctx.fillText(
    "WEBAI.SHOW · SPRITE FORGE (PIXEL-SPRITE WEIGHTS CC BY-NC 4.0)",
    layout.pad + Math.max(0, maxSw) * 18 + (maxSw > 0 ? 10 : 0),
    footerY + 11,
  );
  ctx.restore();
  return layout;
}

// ── OWASP-Safe JSON Telemetry & Provenance Report ──

export function sanitizeReportText(value) {
  const clean = String(value ?? "")
    .replace(/[\u0000-\u001f\u007f]+/g, " ")
    .trim();
  if (/^[=+\-@\t\r]/.test(clean)) return `'${clean}`;
  return clean;
}

export function buildTelemetryReportJson({
  mode = "text",
  prompt = "",
  size = 16,
  seed = 7,
  paletteId = "native",
  ditherMode = "none",
  stats = null,
  diagnostics = {},
} = {}) {
  return JSON.stringify(
    {
      schema: "webai.sprite-forge-report.v1",
      generatedAt: new Date().toISOString(),
      mode: sanitizeReportText(mode),
      prompt: sanitizeReportText(prompt),
      canvasSize: size,
      seed,
      paletteId: sanitizeReportText(paletteId),
      ditherMode: sanitizeReportText(ditherMode),
      spriteStats: stats || null,
      models: {
        stage1SpriteGenerator: {
          id: PIXELSPRITE_MODEL_ID,
          revision: PIXELSPRITE_REVISION,
          runtime: PIXELSPRITE_RUNTIME,
          dtype: PIXELSPRITE_DTYPE,
          sizeMB: PIXELSPRITE_SIZE_MB,
          license: "CC-BY-NC-4.0 (weights) / Apache-2.0 (inference code)",
        },
        stage2SilhouetteExtractor: {
          id: U2NETP_MODEL_ID,
          runtime: U2NETP_RUNTIME,
          dtype: U2NETP_DTYPE,
          sizeMB: U2NETP_SIZE_MB,
          license: "Apache-2.0",
        },
        stage3OptionalTextEncoder: {
          id: MINILM_MODEL_ID,
          runtime: MINILM_RUNTIME,
          dtype: MINILM_DTYPE,
          sizeMB: MINILM_SIZE_MB,
          license: "Apache-2.0",
        },
      },
      diagnostics: {
        pixelSpriteMs: Number(diagnostics.pixelSpriteMs || 0),
        u2netMs: Number(diagnostics.u2netMs || 0),
        minilmMs: Number(diagnostics.minilmMs || 0),
        nanCount: Number(diagnostics.nanCount || 0),
        storageSource: sanitizeReportText(diagnostics.storageSource || "unknown"),
      },
    },
    null,
    2,
  );
}
