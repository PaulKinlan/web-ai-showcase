// PixelSprite Canvas v2 Core — Pure-ESM Pixel-Art Transformer Engine & Telemetry (zero DOM deps).
//
// Grounded model artifacts & sizes (verified against HF API rev 0a29494e9fc020a26feb6f97ec2047fc207ce898):
//   - Model: ihor-umanets/pixelsprite-canvas-v2 (CanvasGPT2: 39.1M params, 12 layers, 8 heads, d_model 512)
//   - Artifacts (80,296,825 B = 80.30 MB decimal):
//       onnx/decoder.onnx     527,408 B
//       onnx/decoder.f16   76,635,138 B  (float16 weights expanded via 65,536-entry LUT to float32)
//       onnx/embeddings.bin 3,117,056 B
//       onnx/embeddings.json    1,343 B
//       palette.json           15,880 B  (1,024 OKLab-indexed RGB colors + empty token 1024 + BOS 1025)
//   - Runtime: onnxruntime-web 1.21.0 CPU WASM (universal; no WebGPU required)
//   - Weights License: CC-BY-NC-4.0 (© 2026 Ihor Umanets, non-commercial use with attribution)
//   - Inference Algorithm & Starter Presets: Apache-2.0 (umanets/pixelsprite)
//   - Multi-model Stage 1: BritishWerewolf/U-2-Netp (4.57 MB fp32, onnxruntime-web 1.21.0, Apache-2.0)

export const SLUG = "pixelsprite-canvas-v2";
export const NAME = "PixelSprite Canvas v2";
export const UPSTREAM_MODEL = "ihor-umanets/pixelsprite-canvas-v2";
export const REVISION = "0a29494e9fc020a26feb6f97ec2047fc207ce898";
export const TASK = "text-to-image";
export const MODALITY = "vision";
export const ARCHITECTURE = "CanvasGPT2";
export const MODEL_TYPE = "canvas_gpt2";
export const RUNTIME = "onnxruntime-web";
export const ORT_VERSION = "1.21.0";
export const DEVICE = "wasm";
export const DTYPE = "fp16";

export const NUM_PARAMS_M = 39.1;
export const NUM_LAYERS = 12;
export const NUM_HEADS = 8;
export const D_MODEL = 512;
export const N_COLORS = 1024;
export const EMPTY_TOKEN = 1024;
export const BOS_TOKEN = 1025;
export const VOCAB_SIZE = 1025;
export const TEXT_EMBED_DIM = 384;

export const DECODER_ONNX_BYTES = 527408;
export const DECODER_F16_BYTES = 76635138;
export const EMBEDDINGS_BIN_BYTES = 3117056;
export const EMBEDDINGS_JSON_BYTES = 1343;
export const PALETTE_JSON_BYTES = 15880;
export const TOTAL_BYTES =
  DECODER_ONNX_BYTES +
  DECODER_F16_BYTES +
  EMBEDDINGS_BIN_BYTES +
  EMBEDDINGS_JSON_BYTES +
  PALETTE_JSON_BYTES;
export const SIZE_MB = 80.3;

export const LICENSE_NAME = "CC-BY-NC-4.0";
export const INFERENCE_CODE_LICENSE = "Apache-2.0";
export const LICENSE_NOTICE =
  "Model weights (ihor-umanets/pixelsprite-canvas-v2) are © 2026 Ihor Umanets under CC BY-NC 4.0 " +
  "(non-commercial use with attribution). Inference algorithm and 15 starter prompt embeddings are " +
  "adapted from umanets/pixelsprite (Apache-2.0).";

export const HF_BASE = `https://huggingface.co/${UPSTREAM_MODEL}/resolve/${REVISION}`;
export const ARTIFACT_URLS = Object.freeze({
  decoder: `${HF_BASE}/onnx/decoder.onnx`,
  weights: `${HF_BASE}/onnx/decoder.f16`,
  embJson: `${HF_BASE}/onnx/embeddings.json`,
  embBin: `${HF_BASE}/onnx/embeddings.bin`,
  palette: `${HF_BASE}/palette.json`,
});

export const U2NETP_MODEL_ID = "BritishWerewolf/U-2-Netp";
export const U2NETP_DTYPE = "fp32";
export const U2NETP_SIZE_MB = 4.57;
export const U2NETP_INPUT_SIZE = 320;
export const U2NETP_LICENSE = "Apache-2.0";
export const COMBINED_PIPELINE_MB = Number((SIZE_MB + U2NETP_SIZE_MB).toFixed(2));

export const SUPPORTED_SIZES = Object.freeze([16, 24, 32]);
export const MAX_UPLOAD_BYTES = 20 * 1024 * 1024;
export const MAX_IMAGE_DIM = 8192;

export const DEFAULT_PARAMS = Object.freeze({
  size: 16,
  seed: 7,
  gShape: 1.0,
  gColour: 2.0,
  temperature: 1.0,
  topP: 1.0,
  fastSinglePass: false,
});

// ── 8 First-Party Procedural 16×16 Starter Silhouettes ────────────────────────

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

// ── Curated Batch Prop Specs (Practical: Sprite Sheet & Favicon Factory) ────

export const BATCH_PROP_SPECS = Object.freeze([
  Object.freeze({
    id: "prop-frost-sword",
    name: "Frost Sword",
    category: "Weapon",
    prompt: "frost sword",
    seed: 7,
    silhouetteId: "sword",
  }),
  Object.freeze({
    id: "prop-red-potion",
    name: "Health Potion",
    category: "Consumable",
    prompt: "red potion",
    seed: 19,
    silhouetteId: "potion",
  }),
  Object.freeze({
    id: "prop-golden-crown",
    name: "Royal Crown",
    category: "Relic",
    prompt: "golden crown",
    seed: 31,
    silhouetteId: "crown",
  }),
  Object.freeze({
    id: "prop-wooden-shield",
    name: "Oak Shield",
    category: "Armor",
    prompt: "wooden shield",
    seed: 43,
    silhouetteId: "shield",
  }),
  Object.freeze({
    id: "prop-blue-mushroom",
    name: "Mana Cap",
    category: "Flora",
    prompt: "blue mushroom",
    seed: 59,
    silhouetteId: "mushroom",
  }),
  Object.freeze({
    id: "prop-treasure-chest",
    name: "Loot Chest",
    category: "Container",
    prompt: "treasure chest",
    seed: 73,
    silhouetteId: "none",
  }),
]);

export const CORE_BATCH_IDS = Object.freeze([
  "prop-frost-sword",
  "prop-red-potion",
  "prop-golden-crown",
  "prop-wooden-shield",
]);

// ── Rights-Cleared Media Assets for Multi-Model (U-2-Netp -> PixelSprite) ───

export const PHOTO_PRESETS = Object.freeze([
  Object.freeze({
    id: "bicycle-object",
    label: "Mountain Bike",
    suggestedPrompt: "frost sword",
    src: "../../../media/assets/bicycle-object.webp",
    fallbackSrc: "../../../media/assets/bicycle-object.jpg",
    license: "Public-Domain",
    attribution:
      "Ingolfson — Mountain Bike In The Snow.jpg — via Wikimedia Commons — Public domain",
    sourceUrl: "https://commons.wikimedia.org/wiki/File%3AMountain_Bike_In_The_Snow.jpg",
  }),
  Object.freeze({
    id: "obj-cat",
    label: "Sitting Cat",
    suggestedPrompt: "green slime",
    src: "../../../media/assets/obj-cat.webp",
    fallbackSrc: "../../../media/assets/obj-cat.jpg",
    license: "CC-BY-SA-4.0",
    attribution:
      "Smirkybec — Female cat sitting down on sofa.jpg — via Wikimedia Commons — CC BY-SA 4.0",
    sourceUrl: "https://commons.wikimedia.org/wiki/File:Female_cat_sitting_down_on_sofa.jpg",
  }),
  Object.freeze({
    id: "fruit-still-life",
    label: "Citrus Fruits",
    suggestedPrompt: "pink cupcake",
    src: "../../../media/assets/fruit-still-life.webp",
    fallbackSrc: "../../../media/assets/fruit-still-life.jpg",
    license: "Public-Domain",
    attribution:
      "Scott Bauer, USDA — Citrus fruits.jpg — via Wikimedia Commons — Public domain",
    sourceUrl: "https://commons.wikimedia.org/wiki/File%3ACitrus_fruits.jpg",
  }),
]);

// ── Numeric & PRNG Utilities ────────────────────────────────────────────────

export function clamp(val, min, max) {
  return Math.min(max, Math.max(min, val));
}

export function rgbCss(rgb) {
  const [r = 0, g = 0, b = 0] = rgb || [];
  return `rgb(${clamp(Math.round(r), 0, 255)} ${clamp(Math.round(g), 0, 255)} ${clamp(Math.round(b), 0, 255)})`;
}

export function makeRng(seed) {
  let a = (Number(seed) >>> 0) ^ 0x9e3779b9;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

let HALF_LUT = null;
export function halfToFloatBytes(bytes) {
  if (!HALF_LUT) {
    HALF_LUT = new Float32Array(65536);
    for (let h = 0; h < 65536; h++) {
      const sign = h & 0x8000 ? -1 : 1;
      const exp = (h >> 10) & 31;
      const frac = h & 1023;
      if (exp === 0) HALF_LUT[h] = sign * frac * Math.pow(2, -24);
      else if (exp === 31) HALF_LUT[h] = frac ? Number.NaN : sign * Number.POSITIVE_INFINITY;
      else HALF_LUT[h] = sign * (1 + frac / 1024) * Math.pow(2, exp - 15);
    }
  }
  const src = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
  const aligned = src.byteOffset % 2 === 0 ? src : src.slice();
  const u16 = new Uint16Array(aligned.buffer, aligned.byteOffset, aligned.byteLength >> 1);
  const out = new Float32Array(u16.length);
  for (let i = 0; i < u16.length; i++) out[i] = HALF_LUT[u16[i]];
  return new Uint8Array(out.buffer);
}

/** Decode base64-encoded little-endian Float32Array (Apache-2.0 starter presets). */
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

/** Blend two 384-d conditioning vectors while preserving L2 norm of vecA. */
export function blendTextVectors(vecA, vecB, alpha = 0.5) {
  if (!vecA && !vecB) return null;
  if (!vecA) return new Float32Array(vecB);
  if (!vecB) return new Float32Array(vecA);
  const t = clamp(Number(alpha) || 0, 0, 1);
  if (t <= 0) return new Float32Array(vecA);
  if (t >= 1) return new Float32Array(vecB);
  const len = Math.min(vecA.length, vecB.length);
  const out = new Float32Array(len);
  let normA = 0;
  let normOut = 0;
  for (let i = 0; i < len; i++) {
    normA += vecA[i] * vecA[i];
    const v = vecA[i] * (1 - t) + vecB[i] * t;
    out[i] = v;
    normOut += v * v;
  }
  const scale = normOut > 1e-12 && normA > 1e-12 ? Math.sqrt(normA / normOut) : 1;
  for (let i = 0; i < len; i++) out[i] *= scale;
  return out;
}

/** Add deterministic Box-Muller Gaussian jitter to a 384-d text vector (L2-norm preserved). */
export function perturbTextVector(vec, noiseSigma = 0.08, seed = 101) {
  if (!vec) return null;
  const sigma = Math.max(0, Number(noiseSigma) || 0);
  if (sigma <= 0) return new Float32Array(vec);
  const rng = makeRng(seed);
  const out = new Float32Array(vec.length);
  let normOrig = 0;
  let normNew = 0;
  for (let i = 0; i < vec.length; i += 2) {
    const u1 = Math.max(1e-7, rng());
    const u2 = rng();
    const mag = Math.sqrt(-2 * Math.log(u1)) * sigma;
    const z0 = mag * Math.cos(2 * Math.PI * u2);
    const z1 = mag * Math.sin(2 * Math.PI * u2);
    normOrig += vec[i] * vec[i];
    out[i] = vec[i] + z0;
    normNew += out[i] * out[i];
    if (i + 1 < vec.length) {
      normOrig += vec[i + 1] * vec[i + 1];
      out[i + 1] = vec[i + 1] + z1;
      normNew += out[i + 1] * out[i + 1];
    }
  }
  const scale = normNew > 1e-12 && normOrig > 1e-12 ? Math.sqrt(normOrig / normNew) : 1;
  for (let i = 0; i < out.length; i++) out[i] *= scale;
  return out;
}

// ── Perceptual OKLab Color Math ─────────────────────────────────────────────

function srgbToLinear(u8) {
  const c = clamp(u8, 0, 255) / 255;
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

export function oklabDistance(labA, labB) {
  const dL = (labA[0] || 0) - (labB[0] || 0);
  const da = (labA[1] || 0) - (labB[1] || 0);
  const db = (labA[2] || 0) - (labB[2] || 0);
  return Math.sqrt(dL * dL + da * da + db * db);
}

// ── Silhouette Masks, Edge Flags & U-2-Netp Saliency Extraction ─────────────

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

export function flipMaskHorizontal(mask, size) {
  const out = new Uint8Array(size * size);
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      out[y * size + (size - 1 - x)] = mask[y * size + x] ? 1 : 0;
    }
  }
  return out;
}

export function flipMaskVertical(mask, size) {
  const out = new Uint8Array(size * size);
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      out[(size - 1 - y) * size + x] = mask[y * size + x] ? 1 : 0;
    }
  }
  return out;
}

export function buildEdgeFlags(mask, S) {
  const e = new Int8Array(S * S);
  if (!mask) return e.fill(3);
  for (let y = 0; y < S; y++) {
    for (let x = 0; x < S; x++) {
      const p = y * S + x;
      if (!mask[p]) {
        e[p] = 2;
        continue;
      }
      const inner =
        y > 0 &&
        mask[p - S] &&
        y < S - 1 &&
        mask[p + S] &&
        x > 0 &&
        mask[p - 1] &&
        x < S - 1 &&
        mask[p + 1];
      e[p] = inner ? 0 : 1;
    }
  }
  return e;
}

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
 * silhouette mask of dimensions targetSize x targetSize (16, 24, or 32) with 1-2px margin.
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
    return { mask: out, filledPixels: 0, coveragePct: 0, boundaryPixels: 0, interiorPixels: 0, bbox: null };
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

  const edgeFlags = buildEdgeFlags(out, targetSize);
  let boundaryPixels = 0;
  let interiorPixels = 0;
  for (let i = 0; i < edgeFlags.length; i++) {
    if (edgeFlags[i] === 1) boundaryPixels += 1;
    else if (edgeFlags[i] === 0) interiorPixels += 1;
  }

  return {
    mask: out,
    filledPixels: filled,
    coveragePct: Number(((filled / (targetSize * targetSize)) * 100).toFixed(1)),
    boundaryPixels,
    interiorPixels,
    bbox: { minX, minY, maxX, maxY, width: bw, height: bh },
  };
}

// ── Sprite Stats, Token Telemetry & Palette Usage ───────────────────────────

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

export function extractPaletteUsage(tokenIndices, paletteRgb, topN = 12) {
  const counts = new Map();
  let filled = 0;
  for (let i = 0; i < tokenIndices.length; i++) {
    const tok = tokenIndices[i];
    if (tok < 0 || tok >= N_COLORS) continue;
    filled += 1;
    counts.set(tok, (counts.get(tok) || 0) + 1);
  }
  return [...counts.entries()]
    .sort((a, b) => b[1] - a[1] || a[0] - b[0])
    .slice(0, topN)
    .map(([tokenId, count]) => {
      const r = paletteRgb ? paletteRgb[tokenId * 3] : 0;
      const g = paletteRgb ? paletteRgb[tokenId * 3 + 1] : 0;
      const b = paletteRgb ? paletteRgb[tokenId * 3 + 2] : 0;
      const oklab = rgbToOklab(r, g, b);
      return {
        tokenId,
        count,
        sharePct: filled > 0 ? Number(((count / filled) * 100).toFixed(1)) : 0,
        rgb: [r, g, b],
        oklab: oklab.map((v) => Number(v.toFixed(4))),
      };
    });
}

export function computeTokenDiagnostics({
  tokenIndices,
  pEmptyGrid,
  entropyGrid,
  topProbGrid,
  edgeFlags,
  size,
}) {
  const total = size * size;
  let filled = 0;
  let sumEntropyFilled = 0;
  let maxEntropy = 0;
  let sumTopProbFilled = 0;
  let sumPEmptyFilled = 0;
  let sumPEmptyEmpty = 0;
  let boundaryCount = 0;
  let interiorCount = 0;
  let boundaryEntropySum = 0;
  let interiorEntropySum = 0;

  for (let i = 0; i < total; i++) {
    const tok = tokenIndices[i];
    const ent = entropyGrid?.[i] ?? 0;
    const pE = pEmptyGrid?.[i] ?? 0;
    const topP = topProbGrid?.[i] ?? 0;
    const ef = edgeFlags?.[i] ?? 3;
    if (tok >= 0) {
      filled += 1;
      sumEntropyFilled += ent;
      if (ent > maxEntropy) maxEntropy = ent;
      sumTopProbFilled += topP;
      sumPEmptyFilled += pE;
      if (ef === 1) {
        boundaryCount += 1;
        boundaryEntropySum += ent;
      } else if (ef === 0) {
        interiorCount += 1;
        interiorEntropySum += ent;
      }
    } else {
      sumPEmptyEmpty += pE;
    }
  }

  const empty = total - filled;
  return {
    totalPixels: total,
    filledPixels: filled,
    emptyPixels: empty,
    fillPct: total > 0 ? Number(((filled / total) * 100).toFixed(1)) : 0,
    meanEntropyBits: filled > 0 ? Number((sumEntropyFilled / filled).toFixed(3)) : 0,
    maxEntropyBits: Number(maxEntropy.toFixed(3)),
    meanTopProb: filled > 0 ? Number((sumTopProbFilled / filled).toFixed(4)) : 0,
    meanPEmptyOnFilled: filled > 0 ? Number((sumPEmptyFilled / filled).toFixed(4)) : 0,
    meanPEmptyOnEmpty: empty > 0 ? Number((sumPEmptyEmpty / empty).toFixed(4)) : 0,
    boundaryPixels: boundaryCount,
    interiorPixels: interiorCount,
    boundaryMeanEntropy: boundaryCount > 0 ? Number((boundaryEntropySum / boundaryCount).toFixed(3)) : 0,
    interiorMeanEntropy: interiorCount > 0 ? Number((interiorEntropySum / interiorCount).toFixed(3)) : 0,
  };
}

// ── OKLab Color Spread & Convergence Stability Metrics (Wild Sweep) ─────────

export function computeOklabColorSpread(rgba, size) {
  const total = size * size;
  const labs = [];
  let sumL = 0;
  let sumA = 0;
  let sumB = 0;
  for (let i = 0; i < total; i++) {
    const off = i * 4;
    if (rgba[off + 3] < 128) continue;
    const lab = rgbToOklab(rgba[off], rgba[off + 1], rgba[off + 2]);
    labs.push({ lab, rgb: [rgba[off], rgba[off + 1], rgba[off + 2]] });
    sumL += lab[0];
    sumA += lab[1];
    sumB += lab[2];
  }
  const n = labs.length;
  if (n === 0) {
    return {
      filledPixels: 0,
      centroid: [0, 0, 0],
      spreadRadius: 0,
      meanChroma: 0,
      points: [],
    };
  }
  const meanL = sumL / n;
  const meanA = sumA / n;
  const meanB = sumB / n;
  let sqDist = 0;
  let chromaSum = 0;
  for (const item of labs) {
    const dL = item.lab[0] - meanL;
    const da = item.lab[1] - meanA;
    const db = item.lab[2] - meanB;
    sqDist += dL * dL + da * da + db * db;
    chromaSum += Math.sqrt(item.lab[1] * item.lab[1] + item.lab[2] * item.lab[2]);
  }
  return {
    filledPixels: n,
    centroid: [Number(meanL.toFixed(4)), Number(meanA.toFixed(4)), Number(meanB.toFixed(4))],
    spreadRadius: Number(Math.sqrt(sqDist / n).toFixed(4)),
    meanChroma: Number((chromaSum / n).toFixed(4)),
    points: labs,
  };
}

/**
 * Compare a baseline generated sprite against a perturbed/CFG/seed variant in perceptual OKLab
 * space and silhouette IoU, producing per-pixel OKLab delta map and convergence stability [0..1].
 */
export function computeSpriteConvergenceMetrics(baseline, variant) {
  const size = baseline.size;
  const total = size * size;
  const deltaGrid = new Float32Array(total);
  let intersect = 0;
  let union = 0;
  let exactTokens = 0;
  let sumDeltaE = 0;
  let maxDeltaE = 0;

  for (let i = 0; i < total; i++) {
    const off = i * 4;
    const fA = baseline.rgba[off + 3] >= 128;
    const fB = variant.rgba[off + 3] >= 128;
    if (fA || fB) union += 1;
    if (fA && fB) {
      intersect += 1;
      const labA = rgbToOklab(baseline.rgba[off], baseline.rgba[off + 1], baseline.rgba[off + 2]);
      const labB = rgbToOklab(variant.rgba[off], variant.rgba[off + 1], variant.rgba[off + 2]);
      const dE = oklabDistance(labA, labB);
      deltaGrid[i] = dE;
      sumDeltaE += dE;
      if (dE > maxDeltaE) maxDeltaE = dE;
      if (
        baseline.tokenIndices &&
        variant.tokenIndices &&
        baseline.tokenIndices[i] === variant.tokenIndices[i]
      ) {
        exactTokens += 1;
      }
    } else if (fA !== fB) {
      // Mask mismatch penalty on delta heatmap
      deltaGrid[i] = 0.5;
    }
  }

  const silhouetteIoU = union > 0 ? intersect / union : 1;
  const meanOklabDeltaE = intersect > 0 ? sumDeltaE / intersect : 0;
  const tokenAgreementPct = union > 0 ? (exactTokens / union) * 100 : 100;
  const colorStability = Math.exp(-4.0 * meanOklabDeltaE);
  const convergenceScore = clamp(0.5 * silhouetteIoU + 0.5 * colorStability, 0, 1);
  const spread = computeOklabColorSpread(variant.rgba, size);

  return {
    silhouetteIoU: Number(silhouetteIoU.toFixed(4)),
    meanOklabDeltaE: Number(meanOklabDeltaE.toFixed(4)),
    maxOklabDeltaE: Number(maxDeltaE.toFixed(4)),
    colorSpreadOklab: spread.spreadRadius,
    meanChromaOklab: spread.meanChroma,
    tokenAgreementPct: Number(tokenAgreementPct.toFixed(1)),
    convergenceScore: Number(convergenceScore.toFixed(4)),
    deltaGrid,
    spread,
  };
}

// ── Binary Favicon .ICO & Multi-Scale Batch Sprite Sheet Layout ─────────────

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
  view.setUint16(0, 0, true);
  view.setUint16(2, 1, true);
  view.setUint16(4, valid.length, true);

  let offset = headerSize;
  for (let i = 0; i < valid.length; i++) {
    const f = valid[i];
    const dirOff = 6 + i * 16;
    const dim = f.size === 256 ? 0 : f.size;
    view.setUint8(dirOff + 0, dim);
    view.setUint8(dirOff + 1, dim);
    view.setUint8(dirOff + 2, 0);
    view.setUint8(dirOff + 3, 0);
    view.setUint16(dirOff + 4, 1, true);
    view.setUint16(dirOff + 6, 32, true);
    view.setUint32(dirOff + 8, f.bytes.byteLength, true);
    view.setUint32(dirOff + 12, offset, true);
    out.set(f.bytes, offset);
    offset += f.bytes.byteLength;
  }
  return out;
}

export function computeBatchSheetLayout(itemCount, spriteSize = 16) {
  const count = clamp(Math.round(itemCount) || 1, 1, 12);
  const size = SUPPORTED_SIZES.includes(spriteSize) ? spriteSize : 16;
  const scales = size === 32 ? [1, 2, 4] : [1, 2, 4, 8];
  const pad = 24;
  const headerH = 52;
  const footerH = 34;
  const rowGap = 16;
  const colGap = 20;
  const labelW = 116;

  const scaleCols = scales.map((s) => ({ scale: s, px: size * s }));
  const rowH = Math.max(size * scales[scales.length - 1], 68);
  const gridW = scaleCols.reduce((acc, c) => acc + c.px, 0) + colGap * (scaleCols.length - 1);
  const sheetW = Math.max(540, pad * 2 + labelW + gridW);
  const sheetH = headerH + pad + count * rowH + Math.max(0, count - 1) * rowGap + footerH;

  const placements = [];
  for (let r = 0; r < count; r++) {
    const rowY = headerH + r * (rowH + rowGap);
    let cursorX = pad + labelW;
    for (const sc of scaleCols) {
      placements.push({
        itemIndex: r,
        scale: sc.scale,
        x: cursorX,
        y: rowY + Math.floor((rowH - sc.px) / 2),
        w: sc.px,
        h: sc.px,
      });
      cursorX += sc.px + colGap;
    }
  }
  return { sheetW, sheetH, spriteSize: size, itemCount: count, scales, pad, headerH, footerH, rowH, rowGap, labelW, placements };
}

// ── Image Guards & OWASP Formula-Safe RFC 4180 CSV / JSON Exports ───────────

export function validateImageDimensions(width, height) {
  const w = Number(width);
  const h = Number(height);
  if (!Number.isFinite(w) || !Number.isFinite(h) || w < 1 || h < 1) {
    return { ok: false, reason: "Image has invalid or zero dimensions." };
  }
  if (w > MAX_IMAGE_DIM || h > MAX_IMAGE_DIM) {
    return { ok: false, reason: `Image dimensions (${w}×${h}) exceed maximum ${MAX_IMAGE_DIM}px.` };
  }
  return { ok: true, width: Math.round(w), height: Math.round(h) };
}

export function computeBoundedDimensions(width, height, maxEdge = 640) {
  const w = Math.max(1, Math.round(Number(width) || 1));
  const h = Math.max(1, Math.round(Number(height) || 1));
  const edge = Math.max(w, h);
  if (edge <= maxEdge) return { width: w, height: h, scale: 1 };
  const scale = maxEdge / edge;
  return {
    width: Math.max(1, Math.round(w * scale)),
    height: Math.max(1, Math.round(h * scale)),
    scale,
  };
}

export function sanitizeReportText(value) {
  const clean = String(value ?? "")
    .replace(/[\u0000-\u001f\u007f]+/g, " ")
    .trim();
  if (/^[=+\-@\t\r]/.test(clean)) return `'${clean}`;
  return clean;
}

export function escapeCsvCell(value) {
  let s = String(value ?? "");
  if (/^[\t\r ]*[=+\-@\t\r]/.test(s)) {
    s = `'${s}`;
  }
  if (/[",\r\n]/.test(s)) {
    return `"${s.replace(/"/g, '""')}"`;
  }
  return s;
}

export function formatExportCsv(rows, columns) {
  const header = columns.map(escapeCsvCell).join(",");
  const lines = [header];
  for (const row of rows || []) {
    lines.push(columns.map((c) => escapeCsvCell(row?.[c] ?? "")).join(","));
  }
  return `${lines.join("\r\n")}\r\n`;
}

export function formatExportJson(payload) {
  return JSON.stringify(
    {
      schema: "webai.pixelsprite-canvas-v2.v1",
      generatedAt: new Date().toISOString(),
      upstreamModel: UPSTREAM_MODEL,
      revision: REVISION,
      task: TASK,
      runtime: `${RUNTIME} ${ORT_VERSION}`,
      dtype: DTYPE,
      sizeMB: SIZE_MB,
      license: LICENSE_NAME,
      licenseNotice: LICENSE_NOTICE,
      ...payload,
    },
    null,
    2,
  );
}
