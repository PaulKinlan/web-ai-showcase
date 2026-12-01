// Pure core logic for Imagine Studio — Emoji & Compact Text-to-Image Studio.
// Zero DOM or browser globals at module top level so Node 22 unit tests can import and verify
// tokenizers, deterministic PRNG/noise, prompt composition, U-2-Netp die-cut sticker matting,
// crisp SVG pixel vectorization, multi-size binary .ICO packaging, and reproducible recipe JSON.

// ── Grounded Model Constants (verified via HF Hub API ?blobs=true) ───────────

export const TESSERA_MODEL_ID = "cfahlgren1/tessera-small-onnx";
export const TESSERA_REVISION = "aff5ff7803c772dda5cd9886e503f7b98442822f";
export const TESSERA_LICENSE = "CC-BY-NC-4.0";
export const TESSERA_DTYPE = "int8";
export const TESSERA_RUNTIME = "onnxruntime-web 1.21.0 (WebGPU / CPU WASM)";
export const TESSERA_BASE_URL = `https://huggingface.co/${TESSERA_MODEL_ID}/resolve/main/`;
export const TESSERA_FILES = Object.freeze({
  clip: Object.freeze({ path: "clip_text_w8.onnx", bytes: 64060515 }),
  denoiser: Object.freeze({ path: "tessera_w8.onnx", bytes: 50834182 }),
  tokenizer: Object.freeze({ path: "tokenizer.json", bytes: 2224041 }),
  palette: Object.freeze({ path: "palette.json", bytes: 8394 }),
  selftest: Object.freeze({ path: "selftest.json", bytes: 2508 }),
});
export const TESSERA_URLS = Object.freeze(
  Object.values(TESSERA_FILES).map((f) => `${TESSERA_BASE_URL}${f.path}`),
);
export const TESSERA_TOTAL_BYTES = Object.values(TESSERA_FILES).reduce((s, f) => s + f.bytes, 0);
export const TESSERA_SIZE_MB = Number((TESSERA_TOTAL_BYTES / 1e6).toFixed(2)); // 117.13

export const MINIT2I_MODEL_ID = "cfahlgren1/MiniT2I-B-16-MF-compact-webgpu-int8";
export const MINIT2I_REVISION = "cfdc0d1ed60ac43d922b7ba8da4f365dd8579feb";
export const MINIT2I_LICENSE = "MIT";
export const MINIT2I_DTYPE = "int8";
export const MINIT2I_RUNTIME = "onnxruntime-web 1.21.0 (WebGPU / CPU WASM)";
export const MINIT2I_BASE_URL = `https://huggingface.co/${MINIT2I_MODEL_ID}/resolve/main/`;
export const MINIT2I_FILES = Object.freeze({
  graph: Object.freeze({ path: "minit2i.onnx", bytes: 2336435 }),
  data: Object.freeze({ path: "minit2i.onnx.data", bytes: 310480256 }),
  vocab: Object.freeze({ path: "vocab.json", bytes: 1136194 }),
});
export const MINIT2I_URLS = Object.freeze(
  Object.values(MINIT2I_FILES).map((f) => `${MINIT2I_BASE_URL}${f.path}`),
);
export const MINIT2I_TOTAL_BYTES = Object.values(MINIT2I_FILES).reduce((s, f) => s + f.bytes, 0);
export const MINIT2I_SIZE_MB = Number((MINIT2I_TOTAL_BYTES / 1e6).toFixed(2)); // 313.95

export const U2NETP_MODEL_ID = "BritishWerewolf/U-2-Netp";
export const U2NETP_LICENSE = "Apache-2.0";
export const U2NETP_DTYPE = "fp32";
export const U2NETP_RUNTIME = "onnxruntime-web 1.21.0 (CPU WASM)";
export const U2NETP_SIZE_MB = 4.57;
export const U2NETP_INPUT_SIZE = 320;

export const CORE_PACK_SIZE_MB = Number((TESSERA_SIZE_MB + U2NETP_SIZE_MB).toFixed(2)); // 121.70
export const FULL_STUDIO_SIZE_MB = Number((CORE_PACK_SIZE_MB + MINIT2I_SIZE_MB).toFixed(2)); // 435.65

export const TESSERA_GRID = 16;
export const TESSERA_PIXELS = TESSERA_GRID * TESSERA_GRID;
export const TESSERA_PALETTE_SIZE = 512;
export const TESSERA_MASK_TOKEN = 512;
export const TESSERA_TEXT_LEN = 24;
export const TESSERA_TEXT_DIM = 512;

export const MINIT2I_SIZE = 512;
export const MINIT2I_TEXT_LEN = 256;
export const MAX_UPLOAD_BYTES = 20 * 1024 * 1024;
export const VARIATION_COUNT = 4;

export const DEFAULT_PARAMS = Object.freeze({
  engine: "tessera",
  seed: 7,
  seedLocked: false,
  steps: 16,
  guidance: 3.0,
  choiceTemperature: 2.0,
  noiseScale: 2.0,
  previewSize: 256,
  exportSize: 256,
  renderMode: "pixel",
  backdrop: "checker",
  cutoutThreshold: 0.45,
  cutoutFeather: 0.08,
  outlinePx: 6,
});

// ── Curated Zero-People Presets & Tactile Style / Avoidance Chips ────────────

export const PROMPT_PRESETS = Object.freeze([
  Object.freeze({
    id: "rubber-duck",
    label: "Rubber Duck",
    tesseraPrompt: "rubber duck",
    miniT2IPrompt: "a cheerful yellow rubber duck wearing retro sunglasses on a coral studio backdrop, clean icon",
    seed: 7,
  }),
  Object.freeze({
    id: "astronaut-cat",
    label: "Astronaut Cat",
    tesseraPrompt: "astronaut cat",
    miniT2IPrompt: "an orange tabby cat in a glossy white space helmet floating among stars, vinyl sticker art",
    seed: 42,
  }),
  Object.freeze({
    id: "coffee-cup",
    label: "Coffee Cup",
    tesseraPrompt: "coffee cup",
    miniT2IPrompt: "a steaming terracotta espresso mug with creamy foam swirl on a warm cream desk, cozy studio icon",
    seed: 19,
  }),
  Object.freeze({
    id: "frog-crown",
    label: "Crown Frog",
    tesseraPrompt: "frog wearing a crown",
    miniT2IPrompt: "a smiling emerald tree frog wearing a gleaming gold crown, bold die-cut sticker illustration",
    seed: 11,
  }),
  Object.freeze({
    id: "pizza-shades",
    label: "Pizza Shades",
    tesseraPrompt: "pizza wearing sunglasses",
    miniT2IPrompt: "a crispy pepperoni pizza slice wearing dark retro sunglasses, clean vibrant mascot decal",
    seed: 23,
  }),
  Object.freeze({
    id: "rocket",
    label: "Retro Rocket",
    tesseraPrompt: "rocket",
    miniT2IPrompt: "a sleek crimson and cream retro space rocket blasting off with bright golden flame, clean emblem",
    seed: 31,
  }),
  Object.freeze({
    id: "red-mushroom",
    label: "Red Mushroom",
    tesseraPrompt: "red mushroom",
    miniT2IPrompt: "a plump scarlet spotted toadstool mushroom on moss, crisp illustrated game item badge",
    seed: 55,
  }),
  Object.freeze({
    id: "crystal-potion",
    label: "Potion Flask",
    tesseraPrompt: "blue potion",
    miniT2IPrompt: "a glowing sapphire crystal potion flask with cork stopper and warm rim light, fantasy icon",
    seed: 88,
  }),
]);

export const STYLE_CHIPS = Object.freeze([
  Object.freeze({
    id: "vinyl-sticker",
    label: "Vinyl Sticker",
    tesseraClause: "sticker",
    miniT2IClause: "glossy die-cut vinyl sticker, bold silhouette, vibrant shading",
  }),
  Object.freeze({
    id: "flat-vector",
    label: "Flat Vector",
    tesseraClause: "icon",
    miniT2IClause: "clean flat vector badge, crisp geometric shapes, solid color blocks",
  }),
  Object.freeze({
    id: "retro-pixel",
    label: "Retro 16-Bit",
    tesseraClause: "pixel art",
    miniT2IClause: "crisp 16-bit retro game sprite aesthetic, chunky pixel highlights",
  }),
  Object.freeze({
    id: "studio-clay",
    label: "Studio Clay",
    tesseraClause: "cute 3d",
    miniT2IClause: "tactile matte clay miniature render, soft studio key lighting",
  }),
  Object.freeze({
    id: "isometric",
    label: "Isometric Badge",
    tesseraClause: "isometric",
    miniT2IClause: "clean isometric diorama badge, crisp shadows, centered object",
  }),
  Object.freeze({
    id: "neon-pop",
    label: "Neon Pop",
    tesseraClause: "glowing",
    miniT2IClause: "vivid neon rim lighting, high-contrast synth pop palette",
  }),
]);

export const NEGATIVE_CHIPS = Object.freeze([
  Object.freeze({
    id: "no-text",
    label: "No Text",
    tesseraClause: "",
    miniT2IClause: "no text, no letters",
  }),
  Object.freeze({
    id: "no-watermark",
    label: "No Watermark",
    tesseraClause: "",
    miniT2IClause: "no watermark, no signature",
  }),
  Object.freeze({
    id: "clean-backdrop",
    label: "Solid Backdrop",
    tesseraClause: "",
    miniT2IClause: "plain solid backdrop, uncluttered frame",
  }),
  Object.freeze({
    id: "centered",
    label: "Centered Decal",
    tesseraClause: "",
    miniT2IClause: "single centered subject with breathing room",
  }),
]);

// ── Numeric & Text Utilities ─────────────────────────────────────────────────

export function clamp(value, min, max) {
  const n = Number(value);
  if (!Number.isFinite(n)) return min;
  return Math.max(min, Math.min(max, n));
}

export function sanitizeExportText(value) {
  const text = String(value ?? "");
  if (!text) return "";
  return /^[=+\-@\t\r]/.test(text) ? `'${text}` : text;
}

export function slugifyFilename(value, fallback = "imagine-decal") {
  const slug = String(value || "")
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "")
    .slice(0, 48);
  return slug || fallback;
}

export function getPresetById(id) {
  return PROMPT_PRESETS.find((p) => p.id === id) || PROMPT_PRESETS[0];
}

/**
 * Compose an engine-grounded prompt from base text + selected style & avoidance chips.
 * Tessera uses a 24-token CLIP window where short subject-first prompts perform best;
 * MiniT2I uses a 256-token T5 encoder that honours detailed style and negative clauses.
 */
export function composePrompt({
  basePrompt = "",
  styleIds = [],
  negativeIds = [],
  engine = "tessera",
} = {}) {
  const cleanBase = String(basePrompt || "").replace(/\s+/g, " ").trim();
  if (!cleanBase) return "";
  const styleSet = new Set(Array.isArray(styleIds) ? styleIds : []);
  const negSet = new Set(Array.isArray(negativeIds) ? negativeIds : []);

  const parts = [cleanBase];
  for (const chip of STYLE_CHIPS) {
    if (!styleSet.has(chip.id)) continue;
    const clause = engine === "minit2i" ? chip.miniT2IClause : chip.tesseraClause;
    if (clause && !cleanBase.toLowerCase().includes(clause.toLowerCase())) {
      parts.push(clause);
    }
  }
  if (engine === "minit2i") {
    for (const chip of NEGATIVE_CHIPS) {
      if (!negSet.has(chip.id)) continue;
      if (chip.miniT2IClause && !cleanBase.toLowerCase().includes(chip.miniT2IClause.toLowerCase())) {
        parts.push(chip.miniT2IClause);
      }
    }
  }
  return parts.join(", ");
}

// ── Deterministic PRNG & MiniT2I Gaussian Noise ──────────────────────────────

export function mulberry32(seed) {
  let a = (Number(seed) >>> 0);
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Generate reproducible [1, 3, size, size] float32 Box-Muller Gaussian noise scaled by sigmaScale.
 * Upstream MiniT2I-B-16-MF uses standard normal * 2.0 (sigmaScale = 2.0).
 */
export function createMiniT2INoise(seed = 7, sigmaScale = 2.0, size = MINIT2I_SIZE) {
  const len = 3 * size * size;
  const scale = clamp(sigmaScale, 1.0, 3.0);
  const rand = mulberry32(seed);
  const out = new Float32Array(len);
  for (let i = 0; i < len; i += 2) {
    const u1 = Math.max(rand(), 1e-12);
    const u2 = rand();
    const r = Math.sqrt(-2 * Math.log(u1)) * scale;
    const theta = 2 * Math.PI * u2;
    out[i] = r * Math.cos(theta);
    if (i + 1 < len) out[i + 1] = r * Math.sin(theta);
  }
  return out;
}

// ── T5 Unigram SentencePiece Tokenizer (for MiniT2I-B-16-MF) ─────────────────

const T5_PAD_ID = 0;
const T5_EOS_ID = 1;
const T5_UNK_ID = 2;
const T5_FIRST_PIECE_ID = 3;

export class T5Tokenizer {
  constructor(vocab) {
    this.pieces = new Map();
    let maxLength = 0;
    let minScore = 0;
    (vocab || []).forEach(([piece, score], id) => {
      if (id < T5_FIRST_PIECE_ID) return;
      this.pieces.set(piece, [id, score]);
      if (piece.length > maxLength) maxLength = piece.length;
      if (score < minScore) minScore = score;
    });
    this.maxPieceLength = maxLength;
    this.unkScore = minScore - 10;
  }

  encode(text) {
    const words = String(text || "").normalize("NFKC").split(/\s+/).filter(Boolean);
    const ids = words.flatMap((word) => this._encodeWord(`\u2581${word}`));
    ids.push(T5_EOS_ID);
    return ids;
  }

  encodePadded(text, length = MINIT2I_TEXT_LEN) {
    let tokens = this.encode(text);
    const truncated = tokens.length > length;
    if (truncated) {
      tokens = [...tokens.slice(0, length - 1), T5_EOS_ID];
    }
    const ids = new BigInt64Array(length).fill(BigInt(T5_PAD_ID));
    const mask = new BigInt64Array(length);
    for (let i = 0; i < tokens.length; i++) {
      ids[i] = BigInt(tokens[i]);
      mask[i] = 1n;
    }
    return { ids, mask, tokenCount: tokens.length, truncated };
  }

  _encodeWord(word) {
    const n = word.length;
    const best = new Array(n + 1).fill(-Infinity);
    const back = new Array(n + 1);
    best[0] = 0;
    for (let i = 0; i < n; i++) {
      if (best[i] === -Infinity) continue;
      let hasSingleChar = false;
      const maxLen = Math.min(this.maxPieceLength, n - i);
      for (let len = 1; len <= maxLen; len++) {
        const entry = this.pieces.get(word.slice(i, i + len));
        if (!entry) continue;
        if (len === 1) hasSingleChar = true;
        const score = best[i] + entry[1];
        if (score > best[i + len]) {
          best[i + len] = score;
          back[i + len] = [i, entry[0]];
        }
      }
      if (!hasSingleChar && best[i] + this.unkScore > best[i + 1]) {
        best[i + 1] = best[i] + this.unkScore;
        back[i + 1] = [i, T5_UNK_ID];
      }
    }
    const out = [];
    for (let j = n; j > 0; j = back[j][0]) out.push(back[j][1]);
    out.reverse();
    return out.filter((id, k) => !(id === T5_UNK_ID && out[k - 1] === T5_UNK_ID));
  }
}

// ── CLIP BPE Tokenizer (for Tessera-small ONNX, openai/clip-vit-base-patch32) ─

const CLIP_SPLIT_RE =
  /<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+/gu;

function buildClipByteMap() {
  const bs = [];
  for (let i = 33; i <= 126; i++) bs.push(i);
  for (let i = 161; i <= 172; i++) bs.push(i);
  for (let i = 174; i <= 255; i++) bs.push(i);
  const cs = [...bs];
  let n = 0;
  for (let b = 0; b < 256; b++) {
    if (!bs.includes(b)) {
      bs.push(b);
      cs.push(256 + n);
      n++;
    }
  }
  const map = new Map();
  bs.forEach((b, i) => map.set(b, String.fromCharCode(cs[i])));
  return map;
}

export class ClipTokenizer {
  constructor(json) {
    const model = json?.model || {};
    this.vocab = model.vocab || {};
    const merges = Array.isArray(model.merges) ? model.merges : [];
    this.ranks = new Map(
      merges.map((m, i) => [typeof m === "string" ? m : m.join(" "), i]),
    );
    this.byteMap = buildClipByteMap();
    this.encoder = new TextEncoder();
    this.cache = new Map();
    this.bos = this.vocab["<|startoftext|>"] ?? 49406;
    this.eos = this.vocab["<|endoftext|>"] ?? 49407;
  }

  bpe(token) {
    const cached = this.cache.get(token);
    if (cached) return cached;
    let word = [...token];
    if (!word.length) return [];
    word[word.length - 1] += "</w>";
    while (word.length > 1) {
      let best = -1;
      let bestRank = Infinity;
      for (let i = 0; i < word.length - 1; i++) {
        const rank = this.ranks.get(`${word[i]} ${word[i + 1]}`);
        if (rank !== undefined && rank < bestRank) {
          bestRank = rank;
          best = i;
        }
      }
      if (best < 0) break;
      const a = word[best];
      const b = word[best + 1];
      const next = [];
      for (let i = 0; i < word.length; i++) {
        if (i < word.length - 1 && word[i] === a && word[i + 1] === b) {
          next.push(a + b);
          i++;
        } else {
          next.push(word[i]);
        }
      }
      word = next;
    }
    this.cache.set(token, word);
    return word;
  }

  encode(text, len = TESSERA_TEXT_LEN) {
    const norm = String(text || "").normalize("NFC").replace(/\s+/g, " ").toLowerCase();
    let ids = [this.bos];
    for (const match of norm.matchAll(CLIP_SPLIT_RE)) {
      const mapped = Array.from(this.encoder.encode(match[0]), (b) => this.byteMap.get(b)).join("");
      for (const piece of this.bpe(mapped)) {
        const id = this.vocab[piece];
        if (id !== undefined) ids.push(id);
      }
    }
    ids.push(this.eos);
    const activeCount = Math.min(ids.length, len);
    if (ids.length > len) ids = [...ids.slice(0, len - 1), this.eos];
    const out = new Array(len).fill(this.eos);
    for (let i = 0; i < ids.length; i++) out[i] = ids[i];
    return { ids: out, tokenCount: activeCount, truncated: ids.length > len };
  }
}

// ── Tensor -> RGBA Decoding & Integrity Stats ────────────────────────────────

export function miniT2ITensorToRgba(data, width = MINIT2I_SIZE, height = MINIT2I_SIZE) {
  const plane = width * height;
  const rgba = new Uint8ClampedArray(plane * 4);
  let nanCount = 0;
  let infCount = 0;
  let min = Infinity;
  let max = -Infinity;
  let sum = 0;
  let sumSq = 0;

  for (let i = 0; i < data.length; i++) {
    const v = data[i];
    if (Number.isNaN(v)) {
      nanCount++;
      continue;
    }
    if (!Number.isFinite(v)) {
      infCount++;
      continue;
    }
    if (v < min) min = v;
    if (v > max) max = v;
    sum += v;
    sumSq += v * v;
  }

  const validCount = Math.max(data.length - nanCount - infCount, 1);
  const mean = sum / validCount;
  const std = Math.sqrt(Math.max(0, sumSq / validCount - mean * mean));

  for (let p = 0; p < plane; p++) {
    const vr = Number.isFinite(data[p]) ? data[p] : 0;
    const vg = Number.isFinite(data[plane + p]) ? data[plane + p] : 0;
    const vb = Number.isFinite(data[2 * plane + p]) ? data[2 * plane + p] : 0;
    const off = p * 4;
    rgba[off] = Math.max(0, Math.min(255, Math.round(clamp(vr, -1, 1) * 127.5 + 127.5)));
    rgba[off + 1] = Math.max(0, Math.min(255, Math.round(clamp(vg, -1, 1) * 127.5 + 127.5)));
    rgba[off + 2] = Math.max(0, Math.min(255, Math.round(clamp(vb, -1, 1) * 127.5 + 127.5)));
    rgba[off + 3] = 255;
  }

  return {
    rgba,
    width,
    height,
    nanCount,
    infCount,
    min: Number.isFinite(min) ? Number(min.toFixed(4)) : 0,
    max: Number.isFinite(max) ? Number(max.toFixed(4)) : 0,
    mean: Number(mean.toFixed(4)),
    std: Number(std.toFixed(4)),
  };
}

export function tesseraTokensToRgba(tokens, paletteFlat) {
  const rgba = new Uint8ClampedArray(TESSERA_PIXELS * 4);
  let filledPixels = 0;
  const colorSet = new Set();
  for (let i = 0; i < TESSERA_PIXELS; i++) {
    const tok = clamp(tokens[i], 0, TESSERA_PALETTE_SIZE - 1) | 0;
    const pOff = tok * 4;
    const oOff = i * 4;
    rgba[oOff] = paletteFlat[pOff];
    rgba[oOff + 1] = paletteFlat[pOff + 1];
    rgba[oOff + 2] = paletteFlat[pOff + 2];
    rgba[oOff + 3] = paletteFlat[pOff + 3];
    if (paletteFlat[pOff + 3] > 0) {
      filledPixels++;
      colorSet.add(tok);
    }
  }
  return {
    rgba,
    width: TESSERA_GRID,
    height: TESSERA_GRID,
    filledPixels,
    uniqueColors: colorSet.size,
  };
}

export function countRgbaStats(rgba) {
  let opaquePixels = 0;
  let transparentPixels = 0;
  const totalPixels = Math.floor((rgba?.length || 0) / 4);
  for (let i = 0; i < totalPixels; i++) {
    if (rgba[i * 4 + 3] > 16) opaquePixels++;
    else transparentPixels++;
  }
  return {
    totalPixels,
    opaquePixels,
    transparentPixels,
    coveragePct: totalPixels > 0 ? Number(((opaquePixels / totalPixels) * 100).toFixed(1)) : 0,
  };
}

// ── U-2-Netp Transparent Sticker Cutout + Die-Cut Border Synthesis ───────────

/**
 * Apply a 320x320 U-2-Netp normalized [0..1] saliency map onto an RGBA image, producing a crisp
 * transparent sticker decal with optional soft feathering and a white die-cut sticker outline.
 */
export function applyU2NetCutout(
  srcRgba,
  width,
  height,
  saliency,
  {
    maskSide = U2NETP_INPUT_SIZE,
    threshold = 0.45,
    feather = 0.08,
    outlinePx = 6,
    outlineRgb = [255, 255, 255],
  } = {},
) {
  const n = width * height;
  const alphaMask = new Uint8Array(n);
  const thr = clamp(threshold, 0.05, 0.95);
  const halfF = clamp(feather, 0.01, 0.25);
  const lo = Math.max(0, thr - halfF);
  const hi = Math.min(1, thr + halfF);
  const span = Math.max(hi - lo, 1e-4);

  // Bilinear sample saliency [maskSide x maskSide] to [width x height]
  for (let y = 0; y < height; y++) {
    const sy = ((y + 0.5) / height) * maskSide - 0.5;
    const y0 = Math.max(0, Math.min(maskSide - 1, Math.floor(sy)));
    const y1 = Math.min(maskSide - 1, y0 + 1);
    const fy = Math.max(0, Math.min(1, sy - y0));
    const row0 = y0 * maskSide;
    const row1 = y1 * maskSide;

    for (let x = 0; x < width; x++) {
      const sx = ((x + 0.5) / width) * maskSide - 0.5;
      const x0 = Math.max(0, Math.min(maskSide - 1, Math.floor(sx)));
      const x1 = Math.min(maskSide - 1, x0 + 1);
      const fx = Math.max(0, Math.min(1, sx - x0));

      const s00 = saliency[row0 + x0] || 0;
      const s10 = saliency[row0 + x1] || 0;
      const s01 = saliency[row1 + x0] || 0;
      const s11 = saliency[row1 + x1] || 0;
      const val = (s00 * (1 - fx) + s10 * fx) * (1 - fy) + (s01 * (1 - fx) + s11 * fx) * fy;

      const t = clamp((val - lo) / span, 0, 1);
      // Smoothstep curve for clean anti-aliased sticker edge
      const smooth = t * t * (3 - 2 * t);
      alphaMask[y * width + x] = Math.round(smooth * 255);
    }
  }

  const radius = Math.max(0, Math.min(24, Math.round(outlinePx)));
  let dilated = alphaMask;
  if (radius > 0) {
    // Separable Euclidean-like circular/box dilation pass for crisp die-cut sticker halo
    const rSq = radius * radius;
    const offsets = [];
    for (let dy = -radius; dy <= radius; dy++) {
      for (let dx = -radius; dx <= radius; dx++) {
        if (dx * dx + dy * dy <= rSq) offsets.push([dx, dy]);
      }
    }
    // Downsample dilation work cleanly when radius > 4 by doing horizontal + vertical max pass
    // (exact octagon/rounded sticker border in O(W*H*R) instead of O(W*H*R^2))
    const hMax = new Uint8Array(n);
    for (let y = 0; y < height; y++) {
      const row = y * width;
      for (let x = 0; x < width; x++) {
        let best = 0;
        const xStart = Math.max(0, x - radius);
        const xEnd = Math.min(width - 1, x + radius);
        for (let xx = xStart; xx <= xEnd; xx++) {
          const v = alphaMask[row + xx];
          if (v > best) best = v;
        }
        hMax[row + x] = best;
      }
    }
    dilated = new Uint8Array(n);
    const diagCut = Math.max(1, Math.round(radius * 0.78));
    for (let y = 0; y < height; y++) {
      const row = y * width;
      const yStart = Math.max(0, y - radius);
      const yEnd = Math.min(height - 1, y + radius);
      for (let x = 0; x < width; x++) {
        let best = alphaMask[row + x];
        for (let yy = yStart; yy <= yEnd; yy++) {
          const dy = Math.abs(yy - y);
          const v = dy <= diagCut ? hMax[yy * width + x] : alphaMask[yy * width + x];
          if (v > best) best = v;
        }
        dilated[row + x] = best;
      }
    }
    void offsets;
  }

  const out = new Uint8ClampedArray(n * 4);
  const [br, bg, bb] = outlineRgb;
  let foregroundPixels = 0;
  for (let i = 0; i < n; i++) {
    const fgA = alphaMask[i];
    const outA = dilated[i];
    const off = i * 4;
    if (fgA > 16) foregroundPixels++;
    if (outA === 0) {
      out[off] = 0;
      out[off + 1] = 0;
      out[off + 2] = 0;
      out[off + 3] = 0;
      continue;
    }
    const fa = fgA / 255;
    const ba = (outA / 255) * (1 - fa);
    const totalA = fa + ba;
    if (totalA <= 1e-6) {
      out[off + 3] = 0;
      continue;
    }
    out[off] = Math.round((srcRgba[off] * fa + br * ba) / totalA);
    out[off + 1] = Math.round((srcRgba[off + 1] * fa + bg * ba) / totalA);
    out[off + 2] = Math.round((srcRgba[off + 2] * fa + bb * ba) / totalA);
    out[off + 3] = Math.round(totalA * 255);
  }

  return {
    rgba: out,
    width,
    height,
    foregroundPixels,
    foregroundRatio: Number((foregroundPixels / Math.max(n, 1)).toFixed(4)),
    outlinePx: radius,
  };
}

// ── Crisp Pixel Nearest-Neighbor Scaling & Vectorized SVG Decal Export ───────

export function resizeRgbaNearest(srcRgba, srcW, srcH, dstW, dstH) {
  const out = new Uint8ClampedArray(dstW * dstH * 4);
  for (let y = 0; y < dstH; y++) {
    const sy = Math.min(srcH - 1, Math.floor((y * srcH) / dstH));
    for (let x = 0; x < dstW; x++) {
      const sx = Math.min(srcW - 1, Math.floor((x * srcW) / dstW));
      const sOff = (sy * srcW + sx) * 4;
      const dOff = (y * dstW + x) * 4;
      out[dOff] = srcRgba[sOff];
      out[dOff + 1] = srcRgba[sOff + 1];
      out[dOff + 2] = srcRgba[sOff + 2];
      out[dOff + 3] = srcRgba[sOff + 3];
    }
  }
  return out;
}

/**
 * Vectorize a crisp pixel-art RGBA buffer (e.g. 16x16 Tessera sprite) into a clean, run-length
 * merged SVG using modern rgb() notation (zero raw hex literals) for infinite-resolution decals.
 */
export function buildCrispPixelSvg(rgba, width, height, { scale = 16, title = "Imagine Studio Emoji" } = {}) {
  const safeTitle = String(title || "Imagine Studio Emoji")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
  const outW = Math.max(16, Math.round(width * scale));
  const outH = Math.max(16, Math.round(height * scale));
  const rects = [];

  for (let y = 0; y < height; y++) {
    let x = 0;
    while (x < width) {
      const off = (y * width + x) * 4;
      const a = rgba[off + 3];
      if (a === 0) {
        x++;
        continue;
      }
      const r = rgba[off];
      const g = rgba[off + 1];
      const b = rgba[off + 2];
      let run = 1;
      while (x + run < width) {
        const nOff = (y * width + (x + run)) * 4;
        if (
          rgba[nOff] === r &&
          rgba[nOff + 1] === g &&
          rgba[nOff + 2] === b &&
          rgba[nOff + 3] === a
        ) {
          run++;
        } else {
          break;
        }
      }
      const fill = a === 255 ? `rgb(${r} ${g} ${b})` : `rgb(${r} ${g} ${b} / ${(a / 255).toFixed(3)})`;
      rects.push(`  <rect x="${x}" y="${y}" width="${run}" height="1" fill="${fill}" />`);
      x += run;
    }
  }

  return [
    `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${width} ${height}" width="${outW}" height="${outH}" shape-rendering="crispEdges" role="img" aria-label="${safeTitle}">`,
    `  <title>${safeTitle}</title>`,
    ...rects,
    `</svg>`,
    "",
  ].join("\n");
}

// ── Binary Multi-Resolution .ICO Favicon Encoder ─────────────────────────────

/**
 * Package one or more PNG-encoded frames ({ size: 16|32|48|128|256, bytes: Uint8Array }) into a
 * standards-compliant Windows/browser .ICO container.
 */
export function buildFaviconIcoBytes(frames) {
  const valid = (frames || []).filter((f) => f?.bytes instanceof Uint8Array && f.bytes.byteLength > 0);
  if (!valid.length) throw new Error("At least one PNG frame is required to build a .ico favicon");

  const headerSize = 6;
  const dirEntrySize = 16;
  const dataOffsetStart = headerSize + valid.length * dirEntrySize;
  const totalBytes = valid.reduce((acc, f) => acc + f.bytes.byteLength, dataOffsetStart);
  const out = new Uint8Array(totalBytes);
  const view = new DataView(out.buffer);

  view.setUint16(0, 0, true); // reserved
  view.setUint16(2, 1, true); // type = ICO
  view.setUint16(4, valid.length, true); // image count

  let offset = dataOffsetStart;
  valid.forEach((frame, idx) => {
    const dim = frame.size >= 256 ? 0 : Math.max(1, Math.min(255, Math.round(frame.size)));
    const entryOff = headerSize + idx * dirEntrySize;
    view.setUint8(entryOff, dim);
    view.setUint8(entryOff + 1, dim);
    view.setUint8(entryOff + 2, 0); // palette colors
    view.setUint8(entryOff + 3, 0); // reserved
    view.setUint16(entryOff + 4, 1, true); // color planes
    view.setUint16(entryOff + 6, 32, true); // bits per pixel
    view.setUint32(entryOff + 8, frame.bytes.byteLength, true);
    view.setUint32(entryOff + 12, offset, true);
    out.set(frame.bytes, offset);
    offset += frame.bytes.byteLength;
  });

  return out;
}

// ── 4-Up Variation Contact Sheet Layout & Reproducible Recipe JSON ───────────

export function computeContactSheetLayout(count = 4, tileSize = 256) {
  const n = Math.max(1, Math.min(4, Math.round(count)));
  const tile = Math.max(64, Math.min(512, Math.round(tileSize)));
  const cols = n === 1 ? 1 : 2;
  const rows = Math.ceil(n / cols);
  const pad = 20;
  const gap = 16;
  const headerH = 44;
  const footerH = 28;
  const width = pad * 2 + cols * tile + (cols - 1) * gap;
  const height = headerH + pad + rows * tile + (rows - 1) * gap + footerH;
  const slots = [];
  for (let i = 0; i < n; i++) {
    const c = i % cols;
    const r = Math.floor(i / cols);
    slots.push({
      index: i,
      x: pad + c * (tile + gap),
      y: headerH + r * (tile + gap),
      size: tile,
    });
  }
  return { count: n, cols, rows, tileSize: tile, width, height, headerH, footerH, slots };
}

export function buildGenerationRecipeJson({
  engine = "tessera",
  basePrompt = "",
  composedPrompt = "",
  styleIds = [],
  negativeIds = [],
  seed = 7,
  steps = 16,
  guidance = 3.0,
  choiceTemperature = 2.0,
  noiseScale = 2.0,
  renderMode = "pixel",
  exportSize = 256,
  cutoutApplied = false,
  cutoutThreshold = 0.45,
  outlinePx = 6,
  slotIndex = 0,
  slotCount = 1,
  diagnostics = {},
} = {}) {
  const isMini = engine === "minit2i";
  const payload = {
    schema: "webai.imagine-studio-recipe.v1",
    generatedAt: new Date().toISOString(),
    route: "/showcases/imagine-studio/",
    engine,
    prompt: sanitizeExportText(basePrompt),
    composedPrompt: sanitizeExportText(composedPrompt),
    styleChips: [...(styleIds || [])],
    negativeChips: [...(negativeIds || [])],
    seed: Number(seed) >>> 0,
    variationSlot: { index: slotIndex, total: slotCount },
    parameters: isMini
      ? {
          meanFlowSteps: 4,
          bakedGuidanceScale: 12.0,
          bakedGuidanceInterval: [0.2, 0.8],
          noiseScale: Number(clamp(noiseScale, 1.0, 3.0).toFixed(2)),
          nativeDimensions: [MINIT2I_SIZE, MINIT2I_SIZE],
          exportDimensions: [exportSize, exportSize],
        }
      : {
          steps: Math.round(clamp(steps, 4, 32)),
          guidanceScale: Number(clamp(guidance, 1.0, 8.0).toFixed(2)),
          choiceTemperature: Number(clamp(choiceTemperature, 0.2, 4.0).toFixed(2)),
          renderMode,
          nativeDimensions: [TESSERA_GRID, TESSERA_GRID],
          exportDimensions: [exportSize, exportSize],
        },
    stickerCutout: {
      applied: Boolean(cutoutApplied),
      id: U2NETP_MODEL_ID,
      license: U2NETP_LICENSE,
      threshold: Number(clamp(cutoutThreshold, 0.05, 0.95).toFixed(2)),
      outlinePx: Math.round(clamp(outlinePx, 0, 24)),
    },
    models: {
      tesseraEmoji: {
        id: TESSERA_MODEL_ID,
        revision: TESSERA_REVISION,
        sizeMB: TESSERA_SIZE_MB,
        dtype: TESSERA_DTYPE,
        license: TESSERA_LICENSE,
        attribution: "Tessera-small weights © Jagrat Patel (TheJagStudio), CC BY-NC 4.0 non-commercial use with attribution; CLIP ViT-B/32 MIT.",
      },
      miniT2I: {
        id: MINIT2I_MODEL_ID,
        revision: MINIT2I_REVISION,
        sizeMB: MINIT2I_SIZE_MB,
        dtype: MINIT2I_DTYPE,
        license: MINIT2I_LICENSE,
        attribution: "MiniT2I (Wang et al., compact by lox9973, ONNX int8 conversion by cfahlgren1), MIT License.",
      },
      cutout: {
        id: U2NETP_MODEL_ID,
        sizeMB: U2NETP_SIZE_MB,
        dtype: U2NETP_DTYPE,
        license: U2NETP_LICENSE,
      },
    },
    diagnostics: {
      device: sanitizeExportText(diagnostics.device || "unknown"),
      inferMs: Number.isFinite(diagnostics.inferMs) ? Math.round(diagnostics.inferMs) : null,
      cutoutMs: Number.isFinite(diagnostics.cutoutMs) ? Math.round(diagnostics.cutoutMs) : null,
      nanCount: Number.isFinite(diagnostics.nanCount) ? diagnostics.nanCount : 0,
      storageSource: sanitizeExportText(diagnostics.storageSource || "OPFS"),
    },
  };
  return JSON.stringify(payload, null, 2);
}
