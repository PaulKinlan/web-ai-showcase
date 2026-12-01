// Pure, browser-free core for /showcases/upscale-lab/
// (Signature Showcase #48: 4× Upscale, Deblur & Rescue Darkroom — upscale.webai.show).
//
// Zero DOM access, zero network calls, zero raw hex literals, zero runtime CDN URLs.
// Directly unit-tested in Node 22 (test/upscale-lab.test.mjs) and imported by app.js.

export const APISR_MODEL_ID = "Xenova/4x_APISR_GRL_GAN_generator-onnx";
export const APISR_REVISION = "5e55535f4fce1f4b3e4ab1c24835b86f08e7ba8f";
export const APISR_RUNTIME = "transformers.js";
export const APISR_DTYPE = "fp32";
export const APISR_SIZE_MB = 6.5; // 6.49 MB onnx/model.onnx (exact HF README dtype; passes 3.7.5 CPU WASM)
export const APISR_LICENSE = "GPL-3.0";

export const ESRGAN_MODEL_ID = "SceneWorks/real-esrgan-onnx";
export const ESRGAN_RUNTIME = "onnxruntime-web";
export const ESRGAN_DTYPE = "fp32";
export const ESRGAN_SIZE_MB = 67;
export const ESRGAN_LICENSE = "BSD-3-Clause";

export const NAFNET_MODEL_ID = "opencv/deblurring_nafnet";
export const NAFNET_RUNTIME = "onnxruntime-web";
export const NAFNET_DTYPE = "fp32";
export const NAFNET_SIZE_MB = 92;
export const NAFNET_LICENSE = "MIT";

export const SCUNET_MODEL_ID = "Heliosoph/scunet-onnx";
export const SCUNET_RUNTIME = "onnxruntime-web";
export const SCUNET_DTYPE = "fp32";
export const SCUNET_SIZE_MB = 75;
export const SCUNET_LICENSE = "Apache-2.0";

export const FAST_SR_SIZE_MB = APISR_SIZE_MB;
export const COMPARE_SR_SIZE_MB = Number((APISR_SIZE_MB + ESRGAN_SIZE_MB).toFixed(1));
export const FULL_PACK_SIZE_MB = Number(
  (APISR_SIZE_MB + ESRGAN_SIZE_MB + NAFNET_SIZE_MB + SCUNET_SIZE_MB).toFixed(1),
);

export const SCALE_FACTOR = 4;
export const DEFAULT_TILE_SIZE = 96;
export const DEFAULT_TILE_OVERLAP = 8;
export const SUPPORTED_TILE_SIZES = Object.freeze([64, 96, 128]);
export const SUPPORTED_INPUT_SIDES = Object.freeze([96, 128, 160]);
export const MAX_UPLOAD_BYTES = 24 * 1024 * 1024;
export const SPLIT_MIN_PCT = 25;
export const SPLIT_MAX_PCT = 75;
export const LOUPE_MAGNIFICATIONS = Object.freeze([2, 4, 6]);

export const SAMPLE_PLATES = Object.freeze([
  Object.freeze({
    id: "bicycle-object",
    label: "Snow Bike",
    subtitle: "Spokes & frame · Public Domain",
    src: "../../media/assets/bicycle-object.webp",
    fallbackSrc: "../../media/assets/bicycle-object.jpg",
    naturalWidth: 1600,
    naturalHeight: 1200,
    crop: Object.freeze({ x: 0.12, y: 0.10, w: 0.64, h: 0.64 }),
    defaultLoupe: Object.freeze({ x: 0.36, y: 0.45 }),
    defaultSplitPct: 44,
    recommendedDegrade: "jpeg-blocky",
    creator: "Ingolfson",
    license: "Public-Domain",
    licenseName: "Public domain",
    sourceUrl: "https://commons.wikimedia.org/wiki/File%3AMountain_Bike_In_The_Snow.jpg",
    attribution: "Ingolfson — Mountain Bike In The Snow.jpg — via Wikimedia Commons — Public domain",
  }),
  Object.freeze({
    id: "city-street",
    label: "Evora Street",
    subtitle: "Masonry & shutters · CC BY 2.0",
    src: "../../media/assets/city-street.webp",
    fallbackSrc: "../../media/assets/city-street.jpg",
    naturalWidth: 1063,
    naturalHeight: 1600,
    crop: Object.freeze({ x: 0.08, y: 0.24, w: 0.84, h: 0.42 }),
    defaultLoupe: Object.freeze({ x: 0.46, y: 0.48 }),
    defaultSplitPct: 48,
    recommendedDegrade: "motion-blur",
    creator: "Ken & Nyetta",
    license: "CC-BY-2.0",
    licenseName: "CC BY 2.0",
    sourceUrl: "https://commons.wikimedia.org/wiki/File%3AEvora_Street_Scene_-_Apr_2011.jpg",
    attribution: "Ken & Nyetta — Evora Street Scene - Apr 2011.jpg — via Wikimedia Commons — CC BY 2.0",
  }),
  Object.freeze({
    id: "mountain-landscape",
    label: "Alpine Valley",
    subtitle: "Pines & ridge detail · CC BY-SA 3.0",
    src: "../../media/assets/mountain-landscape.webp",
    fallbackSrc: "../../media/assets/mountain-landscape.jpg",
    naturalWidth: 1600,
    naturalHeight: 893,
    crop: Object.freeze({ x: 0.16, y: 0.10, w: 0.68, h: 0.80 }),
    defaultLoupe: Object.freeze({ x: 0.50, y: 0.52 }),
    defaultSplitPct: 50,
    recommendedDegrade: "sensor-grain",
    creator: "KennyOMG",
    license: "CC-BY-SA-3.0",
    licenseName: "CC BY-SA 3.0",
    sourceUrl: "https://commons.wikimedia.org/wiki/File%3APahalgam_Valley.jpg",
    attribution: "KennyOMG — Pahalgam Valley.jpg — via Wikimedia Commons — CC BY-SA 3.0",
  }),
  Object.freeze({
    id: "obj-cat",
    label: "Studio Cat",
    subtitle: "Whiskers & fur · CC BY-SA 4.0",
    src: "../../media/assets/obj-cat.webp",
    fallbackSrc: "../../media/assets/obj-cat.jpg",
    naturalWidth: 1200,
    naturalHeight: 1600,
    crop: Object.freeze({ x: 0.10, y: 0.12, w: 0.80, h: 0.45 }),
    defaultLoupe: Object.freeze({ x: 0.48, y: 0.44 }),
    defaultSplitPct: 48,
    recommendedDegrade: "jpeg-blocky",
    creator: "Smirkybec",
    license: "CC-BY-SA-4.0",
    licenseName: "CC BY-SA 4.0",
    sourceUrl: "https://commons.wikimedia.org/wiki/File:Female_cat_sitting_down_on_sofa.jpg",
    attribution: "Smirkybec — Female cat sitting down on sofa.jpg — via Wikimedia Commons — CC BY-SA 4.0",
  }),
]);

export const DEGRADATION_PRESETS = Object.freeze([
  Object.freeze({
    id: "jpeg-blocky",
    label: "JPEG Blocky",
    shortLabel: "JPEG 8×8",
    description: "Downsamples 4× with heavy 8×8 block quantization and chroma compression.",
  }),
  Object.freeze({
    id: "motion-blur",
    label: "Motion Blur",
    shortLabel: "Blur PSF",
    description: "Applies directional camera-shake blur before 4× downsampling (pairs with NAFNet).",
  }),
  Object.freeze({
    id: "sensor-grain",
    label: "Sensor Grain",
    shortLabel: "ISO Grain",
    description: "Injects high-ISO Gaussian luminance and chroma noise (pairs with SCUNet).",
  }),
  Object.freeze({
    id: "raw-crop",
    label: "Raw Crop",
    shortLabel: "Raw",
    description: "Zero synthetic degradation — passes the untouched crop straight into 4× rescue.",
  }),
]);

export const PRE_STAGES = Object.freeze([
  Object.freeze({
    id: "none",
    label: "Direct 4×",
    shortLabel: "None",
    sizeMB: 0,
    description: "Skip pre-restoration and run 4× super-resolution directly.",
  }),
  Object.freeze({
    id: "nafnet",
    label: "NAFNet Deblur",
    shortLabel: "Deblur (92 MB)",
    sizeMB: NAFNET_SIZE_MB,
    description: "OpenCV GoPro motion-blur removal (512×512) before 4× super-resolution.",
  }),
  Object.freeze({
    id: "scunet",
    label: "SCUNet Denoise",
    shortLabel: "Denoise (75 MB)",
    sizeMB: SCUNET_SIZE_MB,
    description: "Blind real-world Swin-Conv-UNet sensor denoiser before 4× super-resolution.",
  }),
]);

export const UPSCALER_MODES = Object.freeze([
  Object.freeze({
    id: "apisr",
    label: "4× APISR",
    shortLabel: "APISR (6.5 MB)",
    sizeMB: APISR_SIZE_MB,
    license: APISR_LICENSE,
    description: "6.5 MB fp32 GRL-GAN (GPL-3.0) — ultra-fast crisp lines, cel/graphic edges & deblocking.",
  }),
  Object.freeze({
    id: "esrgan",
    label: "Real-ESRGAN",
    shortLabel: "ESRGAN (67 MB)",
    sizeMB: ESRGAN_SIZE_MB,
    license: ESRGAN_LICENSE,
    description: "67 MB fp32 RRDBNet (BSD-3-Clause) — photographic blind texture & grain super-resolution.",
  }),
  Object.freeze({
    id: "compare",
    label: "A/B Both",
    shortLabel: "A/B (73.5 MB)",
    sizeMB: COMPARE_SR_SIZE_MB,
    license: "GPL-3.0 + BSD-3-Clause",
    description: "Run both 4× APISR and Real-ESRGAN x4plus to scrub directly between them in the loupe.",
  }),
]);

export function clamp(value, min, max, fallback = min) {
  const n = Number(value);
  if (!Number.isFinite(n)) return fallback;
  return Math.min(max, Math.max(min, n));
}

export function clampSplitPct(value) {
  return Math.round(clamp(value, SPLIT_MIN_PCT, SPLIT_MAX_PCT, 50));
}

export function getSamplePlate(id) {
  return SAMPLE_PLATES.find((p) => p.id === id) || SAMPLE_PLATES[0];
}

export function getDegradationPreset(id) {
  return DEGRADATION_PRESETS.find((p) => p.id === id) || DEGRADATION_PRESETS[0];
}

export function getPreStage(id) {
  return PRE_STAGES.find((p) => p.id === id) || PRE_STAGES[0];
}

export function getUpscalerMode(id) {
  return UPSCALER_MODES.find((m) => m.id === id) || UPSCALER_MODES[0];
}

/** Compute bounded working input (w, h) preserving aspect ratio so 4× stays memory-safe on WASM. */
export function computeWorkingInputDims(srcW, srcH, maxSide = 128) {
  const sw = Math.max(1, Math.round(Number(srcW) || 1));
  const sh = Math.max(1, Math.round(Number(srcH) || 1));
  const cap = clamp(maxSide, 48, 256, 128);
  const scale = Math.min(cap / Math.max(sw, sh), 1);
  const w = Math.max(16, Math.round(sw * scale));
  const h = Math.max(16, Math.round(sh * scale));
  return {
    inW: w,
    inH: h,
    outW: w * SCALE_FACTOR,
    outH: h * SCALE_FACTOR,
  };
}

/** Deterministic overlapping tile grid for 4× Swin2SR / APISR memory safety on WASM. */
export function planTiles(width, height, tileSize = DEFAULT_TILE_SIZE, overlap = DEFAULT_TILE_OVERLAP) {
  const W = Math.max(1, Math.round(Number(width) || 1));
  const H = Math.max(1, Math.round(Number(height) || 1));
  const step = clamp(tileSize, 32, 256, DEFAULT_TILE_SIZE);
  const pad = clamp(overlap, 0, Math.floor(step / 4), DEFAULT_TILE_OVERLAP);

  const xs = [];
  for (let x = 0; x < W; x += step) xs.push(x);
  const ys = [];
  for (let y = 0; y < H; y += step) ys.push(y);

  const tiles = [];
  let index = 0;
  for (let row = 0; row < ys.length; row++) {
    const ty = ys[row];
    for (let col = 0; col < xs.length; col++) {
      const tx = xs[col];
      const sx = Math.max(0, tx - pad);
      const sy = Math.max(0, ty - pad);
      const ex = Math.min(W, tx + step + pad);
      const ey = Math.min(H, ty + step + pad);
      const tw = ex - sx;
      const th = ey - sy;
      const validInW = Math.min(step, W - tx);
      const validInH = Math.min(step, H - ty);
      tiles.push({
        index: index++,
        col,
        row,
        tx,
        ty,
        sx,
        sy,
        tw,
        th,
        cropL: (tx - sx) * SCALE_FACTOR,
        cropT: (ty - sy) * SCALE_FACTOR,
        validW: validInW * SCALE_FACTOR,
        validH: validInH * SCALE_FACTOR,
        dstX: tx * SCALE_FACTOR,
        dstY: ty * SCALE_FACTOR,
      });
    }
  }

  return {
    width: W,
    height: H,
    outW: W * SCALE_FACTOR,
    outH: H * SCALE_FACTOR,
    cols: xs.length,
    rows: ys.length,
    tileSize: step,
    overlap: pad,
    tiles,
  };
}

/**
 * Copy the valid non-overlap core of a 4× upscaled tile (handling Swin2SR pad_size=4 extra right/bottom
 * padding safely) into the exact destination RGBA buffer of width `outW`.
 */
export function blitTileCore(dstRgba, outW, srcData, srcW, srcChannels, tile) {
  const ch = Math.max(1, srcChannels || 3);
  const maxSrcY = Math.floor(srcData.length / (srcW * ch));
  let nanCount = 0;
  for (let y = 0; y < tile.validH; y++) {
    const sy = Math.min(maxSrcY - 1, tile.cropT + y);
    const dy = tile.dstY + y;
    for (let x = 0; x < tile.validW; x++) {
      const sx = Math.min(srcW - 1, tile.cropL + x);
      const si = (sy * srcW + sx) * ch;
      const di = (dy * outW + (tile.dstX + x)) * 4;
      const r = srcData[si];
      const g = ch >= 2 ? srcData[si + 1] : r;
      const b = ch >= 3 ? srcData[si + 2] : r;
      if (!Number.isFinite(r) || !Number.isFinite(g) || !Number.isFinite(b)) {
        nanCount++;
      }
      dstRgba[di] = Number.isFinite(r) ? r : 0;
      dstRgba[di + 1] = Number.isFinite(g) ? g : 0;
      dstRgba[di + 2] = Number.isFinite(b) ? b : 0;
      dstRgba[di + 3] = 255;
    }
  }
  return nanCount;
}

/** Deterministic Mulberry32 PRNG for reproducible sensor grain simulation. */
export function createSeededRng(seed = 42) {
  let state = (Number(seed) >>> 0) || 1;
  return function nextFloat() {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Bilinear RGBA resampler for deterministic offscreen or Node-tested downscaling & alignment. */
export function resampleRgbaBilinear(src, srcW, srcH, dstW, dstH) {
  const sw = Math.max(1, Math.round(srcW));
  const sh = Math.max(1, Math.round(srcH));
  const dw = Math.max(1, Math.round(dstW));
  const dh = Math.max(1, Math.round(dstH));
  if (sw === dw && sh === dh) {
    return new Uint8ClampedArray(src.subarray(0, dw * dh * 4));
  }
  const out = new Uint8ClampedArray(dw * dh * 4);
  const xRatio = sw > 1 && dw > 1 ? (sw - 1) / (dw - 1) : 0;
  const yRatio = sh > 1 && dh > 1 ? (sh - 1) / (dh - 1) : 0;
  for (let dy = 0; dy < dh; dy++) {
    const sy = dy * yRatio;
    const y0 = Math.floor(sy);
    const y1 = Math.min(sh - 1, y0 + 1);
    const fy = sy - y0;
    const fy0 = 1 - fy;
    for (let dx = 0; dx < dw; dx++) {
      const sx = dx * xRatio;
      const x0 = Math.floor(sx);
      const x1 = Math.min(sw - 1, x0 + 1);
      const fx = sx - x0;
      const fx0 = 1 - fx;
      const i00 = (y0 * sw + x0) * 4;
      const i10 = (y0 * sw + x1) * 4;
      const i01 = (y1 * sw + x0) * 4;
      const i11 = (y1 * sw + x1) * 4;
      const w00 = fx0 * fy0;
      const w10 = fx * fy0;
      const w01 = fx0 * fy;
      const w11 = fx * fy;
      const d = (dy * dw + dx) * 4;
      out[d] = Math.round(src[i00] * w00 + src[i10] * w10 + src[i01] * w01 + src[i11] * w11);
      out[d + 1] = Math.round(
        src[i00 + 1] * w00 + src[i10 + 1] * w10 + src[i01 + 1] * w01 + src[i11 + 1] * w11,
      );
      out[d + 2] = Math.round(
        src[i00 + 2] * w00 + src[i10 + 2] * w10 + src[i01 + 2] * w01 + src[i11 + 2] * w11,
      );
      out[d + 3] = 255;
    }
  }
  return out;
}

/** Deterministic directional motion-blur kernel (camera shake PSF). */
export function simulateMotionBlurRgba(rgba, width, height, strength = 0.65, angleDeg = 18) {
  const w = Math.max(1, Math.round(width));
  const h = Math.max(1, Math.round(height));
  const amt = clamp(strength, 0, 1, 0.65);
  const out = new Uint8ClampedArray(w * h * 4);
  if (amt <= 0.01) {
    out.set(rgba.subarray(0, w * h * 4));
    return out;
  }
  const radius = Math.max(1, Math.round(1 + amt * 4));
  const taps = radius * 2 + 1;
  const rad = (angleDeg * Math.PI) / 180;
  const dx = Math.cos(rad);
  const dy = Math.sin(rad);

  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let r = 0;
      let g = 0;
      let b = 0;
      for (let k = -radius; k <= radius; k++) {
        const sx = Math.min(w - 1, Math.max(0, Math.round(x + k * dx)));
        const sy = Math.min(h - 1, Math.max(0, Math.round(y + k * dy)));
        const idx = (sy * w + sx) * 4;
        r += rgba[idx];
        g += rgba[idx + 1];
        b += rgba[idx + 2];
      }
      const d = (y * w + x) * 4;
      out[d] = Math.round(r / taps);
      out[d + 1] = Math.round(g / taps);
      out[d + 2] = Math.round(b / taps);
      out[d + 3] = 255;
    }
  }
  return out;
}

/** Deterministic high-ISO sensor grain (Box-Muller Gaussian luminance + chroma noise). */
export function simulateSensorGrainRgba(rgba, width, height, strength = 0.65, seed = 1337) {
  const w = Math.max(1, Math.round(width));
  const h = Math.max(1, Math.round(height));
  const amt = clamp(strength, 0, 1, 0.65);
  const out = new Uint8ClampedArray(w * h * 4);
  if (amt <= 0.01) {
    out.set(rgba.subarray(0, w * h * 4));
    return out;
  }
  const sigma = 8 + amt * 28; // ~10..36 / 255
  const rng = createSeededRng(seed);
  const gauss = () => {
    const u1 = Math.max(1e-7, rng());
    const u2 = rng();
    return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
  };
  for (let i = 0; i < w * h; i++) {
    const o = i * 4;
    const lumaNoise = gauss() * sigma * 0.78;
    const cr = gauss() * sigma * 0.45;
    const cg = gauss() * sigma * 0.35;
    const cb = gauss() * sigma * 0.50;
    out[o] = Math.round(clamp(rgba[o] + lumaNoise + cr, 0, 255));
    out[o + 1] = Math.round(clamp(rgba[o + 1] + lumaNoise + cg, 0, 255));
    out[o + 2] = Math.round(clamp(rgba[o + 2] + lumaNoise + cb, 0, 255));
    out[o + 3] = 255;
  }
  return out;
}

/** Deterministic blocky 8×8 JPEG-like macroblock quantization & 4:2:0 chroma subsampling. */
export function simulateJpegBlockyRgba(rgba, width, height, strength = 0.65) {
  const w = Math.max(1, Math.round(width));
  const h = Math.max(1, Math.round(height));
  const amt = clamp(strength, 0, 1, 0.65);
  const out = new Uint8ClampedArray(w * h * 4);
  if (amt <= 0.01) {
    out.set(rgba.subarray(0, w * h * 4));
    return out;
  }
  const block = amt > 0.72 ? 8 : 4;
  const quantStep = Math.max(4, Math.round(6 + amt * 26));
  const blend = 0.35 + amt * 0.50;

  for (let by = 0; by < h; by += block) {
    const bh = Math.min(block, h - by);
    for (let bx = 0; bx < w; bx += block) {
      const bw = Math.min(block, w - bx);
      let meanR = 0;
      let meanG = 0;
      let meanB = 0;
      const count = bw * bh;
      for (let y = 0; y < bh; y++) {
        for (let x = 0; x < bw; x++) {
          const i = ((by + y) * w + (bx + x)) * 4;
          meanR += rgba[i];
          meanG += rgba[i + 1];
          meanB += rgba[i + 2];
        }
      }
      meanR /= count;
      meanG /= count;
      meanB /= count;
      const qMeanR = Math.round(meanR / quantStep) * quantStep;
      const qMeanG = Math.round(meanG / quantStep) * quantStep;
      const qMeanB = Math.round(meanB / quantStep) * quantStep;

      for (let y = 0; y < bh; y++) {
        for (let x = 0; x < bw; x++) {
          const i = ((by + y) * w + (bx + x)) * 4;
          const r = rgba[i] * (1 - blend) + qMeanR * blend;
          const g = rgba[i + 1] * (1 - blend) + qMeanG * blend;
          const b = rgba[i + 2] * (1 - blend) + qMeanB * blend;
          out[i] = Math.round(clamp(Math.round(r / (quantStep * 0.5)) * (quantStep * 0.5), 0, 255));
          out[i + 1] = Math.round(clamp(Math.round(g / (quantStep * 0.5)) * (quantStep * 0.5), 0, 255));
          out[i + 2] = Math.round(clamp(Math.round(b / (quantStep * 0.5)) * (quantStep * 0.5), 0, 255));
          out[i + 3] = 255;
        }
      }
    }
  }
  return out;
}

/**
 * Build the degraded working input buffer (inW × inH) from a clean 4× reference buffer (4·inW × 4·inH).
 * In `raw-crop` mode, skips synthetic corruption and returns the untouched downsampled working frame.
 */
export function buildDegradedInputRgba(cleanRefRgba, refW, refH, inW, inH, opts = {}) {
  const mode = getDegradationPreset(opts.mode || "jpeg-blocky").id;
  const strength = clamp(opts.strength ?? 0.65, 0, 1, 0.65);
  const seed = Number.isFinite(opts.seed) ? opts.seed : 1337;

  const baseSmall = resampleRgbaBilinear(cleanRefRgba, refW, refH, inW, inH);
  if (mode === "raw-crop" || strength <= 0.01) {
    return baseSmall;
  }
  if (mode === "motion-blur") {
    return simulateMotionBlurRgba(baseSmall, inW, inH, strength, 18);
  }
  if (mode === "sensor-grain") {
    return simulateSensorGrainRgba(baseSmall, inW, inH, strength, seed);
  }
  return simulateJpegBlockyRgba(baseSmall, inW, inH, strength);
}

/** Laplacian variance of luminance — standard image sharpness / edge energy metric. */
export function computeSharpnessRgba(rgba, width, height) {
  const w = Math.max(1, Math.round(width));
  const h = Math.max(1, Math.round(height));
  if (w < 3 || h < 3) return 0;
  const N = w * h;
  const luma = new Float32Array(N);
  for (let i = 0; i < N; i++) {
    const o = i * 4;
    luma[i] = 0.2126 * rgba[o] + 0.7152 * rgba[o + 1] + 0.0722 * rgba[o + 2];
  }
  let sum = 0;
  let sumSq = 0;
  let count = 0;
  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const i = y * w + x;
      const lap = 4 * luma[i] - luma[i - 1] - luma[i + 1] - luma[i - w] - luma[i + w];
      sum += lap;
      sumSq += lap * lap;
      count++;
    }
  }
  if (!count) return 0;
  const mean = sum / count;
  return Math.max(0, sumSq / count - mean * mean);
}

/** Peak Signal-to-Noise Ratio (dB) between clean reference RGBA and restored RGBA of equal size. */
export function computePsnrRgba(refRgba, testRgba, width, height) {
  const total = Math.max(1, Math.round(width) * Math.round(height));
  let mseSum = 0;
  for (let i = 0; i < total; i++) {
    const o = i * 4;
    const dr = refRgba[o] - testRgba[o];
    const dg = refRgba[o + 1] - testRgba[o + 1];
    const db = refRgba[o + 2] - testRgba[o + 2];
    mseSum += dr * dr + dg * dg + db * db;
  }
  const mse = mseSum / (total * 3);
  if (mse <= 1e-9) return 99.99;
  return Number((10 * Math.log10((255 * 255) / mse)).toFixed(2));
}

/**
 * Windowed 8×8 luminance Structural Similarity Index (SSIM in [0, 1]) between reference and test RGBA.
 * Uses standard Wang et al. constants C1 = (0.01 * 255)^2 and C2 = (0.03 * 255)^2.
 */
export function computeSsimRgba(refRgba, testRgba, width, height) {
  const w = Math.max(1, Math.round(width));
  const h = Math.max(1, Math.round(height));
  const C1 = (0.01 * 255) ** 2;
  const C2 = (0.03 * 255) ** 2;
  const block = 8;

  let ssimSum = 0;
  let blocks = 0;
  for (let by = 0; by < h; by += block) {
    const bh = Math.min(block, h - by);
    for (let bx = 0; bx < w; bx += block) {
      const bw = Math.min(block, w - bx);
      const n = bw * bh;
      if (n < 4) continue;
      let muX = 0;
      let muY = 0;
      for (let y = 0; y < bh; y++) {
        for (let x = 0; x < bw; x++) {
          const o = ((by + y) * w + (bx + x)) * 4;
          muX += 0.2126 * refRgba[o] + 0.7152 * refRgba[o + 1] + 0.0722 * refRgba[o + 2];
          muY += 0.2126 * testRgba[o] + 0.7152 * testRgba[o + 1] + 0.0722 * testRgba[o + 2];
        }
      }
      muX /= n;
      muY /= n;
      let varX = 0;
      let varY = 0;
      let covXY = 0;
      for (let y = 0; y < bh; y++) {
        for (let x = 0; x < bw; x++) {
          const o = ((by + y) * w + (bx + x)) * 4;
          const lx = 0.2126 * refRgba[o] + 0.7152 * refRgba[o + 1] + 0.0722 * refRgba[o + 2] - muX;
          const ly = 0.2126 * testRgba[o] + 0.7152 * testRgba[o + 1] + 0.0722 * testRgba[o + 2] - muY;
          varX += lx * lx;
          varY += ly * ly;
          covXY += lx * ly;
        }
      }
      varX /= n;
      varY /= n;
      covXY /= n;
      const num = (2 * muX * muY + C1) * (2 * covXY + C2);
      const den = (muX * muX + muY * muY + C1) * (varX + varY + C2);
      if (den > 0) {
        ssimSum += clamp(num / den, 0, 1, 0);
        blocks++;
      }
    }
  }
  return blocks ? Number((ssimSum / blocks).toFixed(4)) : 0;
}

/** Synthesize a per-pixel neural detail-gain map (|neural − bicubic| amplified ×4). */
export function computeDetailGainRgba(bicubicRgba, neuralRgba, width, height) {
  const total = Math.max(1, Math.round(width) * Math.round(height));
  const out = new Uint8ClampedArray(total * 4);
  let meanDelta = 0;
  for (let i = 0; i < total; i++) {
    const o = i * 4;
    const d =
      (Math.abs(neuralRgba[o] - bicubicRgba[o]) +
        Math.abs(neuralRgba[o + 1] - bicubicRgba[o + 1]) +
        Math.abs(neuralRgba[o + 2] - bicubicRgba[o + 2])) /
      3;
    meanDelta += d;
    const t = Math.min(1, (d * 4.2) / 255);
    // Deep slate -> indigo -> luminous cyan-emerald detail ramp
    out[o] = Math.round(18 + t * 72);
    out[o + 1] = Math.round(22 + t * 196);
    out[o + 2] = Math.round(38 + t * 204);
    out[o + 3] = 255;
  }
  return {
    rgba: out,
    meanAbsDelta: Number((meanDelta / total).toFixed(2)),
  };
}

/** Compute complete restoration telemetry (sharpness, optional PSNR/SSIM vs reference, NaN integrity). */
export function computeRestorationMetrics({ bicubicRgba, neuralRgba, refRgba = null, width, height }) {
  const w = Math.max(1, Math.round(width));
  const h = Math.max(1, Math.round(height));
  let nanCount = 0;
  for (let i = 0; i < neuralRgba.length; i++) {
    if (!Number.isFinite(neuralRgba[i])) nanCount++;
  }
  const sharpBicubic = Number(computeSharpnessRgba(bicubicRgba, w, h).toFixed(2));
  const sharpNeural = Number(computeSharpnessRgba(neuralRgba, w, h).toFixed(2));
  const sharpnessRatio = sharpBicubic > 0.01
    ? Number((sharpNeural / sharpBicubic).toFixed(2))
    : 1;

  const hasReference = Boolean(refRgba && refRgba.length === w * h * 4);
  const psnrBicubic = hasReference ? computePsnrRgba(refRgba, bicubicRgba, w, h) : null;
  const psnrNeural = hasReference ? computePsnrRgba(refRgba, neuralRgba, w, h) : null;
  const ssimBicubic = hasReference ? computeSsimRgba(refRgba, bicubicRgba, w, h) : null;
  const ssimNeural = hasReference ? computeSsimRgba(refRgba, neuralRgba, w, h) : null;

  return {
    width: w,
    height: h,
    nanCount,
    sharpBicubic,
    sharpNeural,
    sharpnessRatio,
    hasReference,
    psnrBicubic,
    psnrNeural,
    ssimBicubic,
    ssimNeural,
  };
}

/** Determine the ordered list of model keys required by the active pipeline recipe. */
export function computeRequiredModels({ preStage = "none", upscaler = "apisr" } = {}) {
  const list = [];
  if (preStage === "nafnet") list.push("nafnet");
  else if (preStage === "scunet") list.push("scunet");
  if (upscaler === "apisr") list.push("apisr");
  else if (upscaler === "esrgan") list.push("esrgan");
  else if (upscaler === "compare") {
    list.push("apisr");
    list.push("esrgan");
  }
  return list;
}

const MODEL_SIZE_BY_KEY = Object.freeze({
  apisr: APISR_SIZE_MB,
  esrgan: ESRGAN_SIZE_MB,
  nafnet: NAFNET_SIZE_MB,
  scunet: SCUNET_SIZE_MB,
});

/** Compute the exact pending download MB for unready stages in the selected recipe. */
export function computePendingDownloadMB(recipe, readyMap = {}) {
  const needed = computeRequiredModels(recipe);
  let total = 0;
  for (const key of needed) {
    if (!readyMap[key]) total += MODEL_SIZE_BY_KEY[key] || 0;
  }
  return Number(total.toFixed(1));
}

/** Compute bounded source-image sampling rect and stage display position for the 4× split-wipe loupe. */
export function computeLoupeGeometry({
  normX = 0.5,
  normY = 0.5,
  imgW,
  imgH,
  stageW,
  stageH,
  magnification = 4,
  loupeDiameter = 152,
}) {
  const nx = clamp(normX, 0.04, 0.96, 0.5);
  const ny = clamp(normY, 0.04, 0.96, 0.5);
  const mag = clamp(magnification, 2, 8, 4);
  const dia = clamp(loupeDiameter, 88, Math.min(stageW, stageH) * 0.62, 148);
  const radius = dia / 2;

  const focusX = nx * imgW;
  const focusY = ny * imgH;
  const srcSpan = Math.max(16, Math.min(imgW, imgH, dia / mag));
  const sx = clamp(focusX - srcSpan / 2, 0, Math.max(0, imgW - srcSpan), 0);
  const sy = clamp(focusY - srcSpan / 2, 0, Math.max(0, imgH - srcSpan), 0);

  // Place loupe cleanly inside stage bounds, nudging opposite corner if cursor is near an edge
  const cx = clamp(nx * stageW, radius + 12, Math.max(radius + 12, stageW - radius - 12), stageW / 2);
  const cy = clamp(ny * stageH, radius + 12, Math.max(radius + 12, stageH - radius - 12), stageH / 2);

  return {
    nx,
    ny,
    cx,
    cy,
    radius,
    diameter: dia,
    sx,
    sy,
    sw: srcSpan,
    sh: srcSpan,
    magnification: mag,
  };
}

/** OWASP formula-injection neutralization for user-supplied strings exported into JSON reports. */
export function sanitizeReportText(text, maxLen = 200) {
  const clean = String(text ?? "")
    .replace(/[\u0000-\u001f\u007f]/g, " ")
    .replace(/\s+/g, " ")
    .trim()
    .slice(0, maxLen);
  if (!clean) return "";
  return /^[=+\-@\t\r]/.test(clean) ? `'${clean}` : clean;
}

/** Build structured restoration benchmark JSON for export & WebMCP inspection. */
export function buildBenchmarkReportJson({
  sourceLabel = "Snow Bike",
  degradation = { mode: "jpeg-blocky", strength: 0.65 },
  pipeline = { preStage: "none", upscaler: "apisr", inputSide: 128, tileSize: 96 },
  dimensions = { inW: 128, inH: 96, outW: 512, outH: 384, scale: 4 },
  metrics = null,
  timings = {},
  compareMetrics = null,
} = {}) {
  const payload = {
    schema: "webai.upscale-lab-benchmark.v1",
    exportedAt: new Date().toISOString(),
    source: sanitizeReportText(sourceLabel, 120),
    privacy: "100% client-side CPU WebAssembly — zero image uploads",
    licenses: {
      apisr: {
        hfRepo: APISR_MODEL_ID,
        revision: APISR_REVISION,
        license: APISR_LICENSE,
        attribution: "Kiteretsu77/APISR (CVPR 2024) ONNX export by Xenova — GPL-3.0",
      },
      realEsrgan: {
        hfRepo: ESRGAN_MODEL_ID,
        license: ESRGAN_LICENSE,
      },
      nafnet: {
        hfRepo: NAFNET_MODEL_ID,
        license: NAFNET_LICENSE,
      },
      scunet: {
        hfRepo: SCUNET_MODEL_ID,
        license: SCUNET_LICENSE,
      },
    },
    degradation: {
      mode: getDegradationPreset(degradation?.mode).id,
      strength: Number(clamp(degradation?.strength ?? 0.65, 0, 1, 0.65).toFixed(2)),
    },
    pipeline: {
      preStage: getPreStage(pipeline?.preStage).id,
      upscaler: getUpscalerMode(pipeline?.upscaler).id,
      inputSide: Number(pipeline?.inputSide) || 128,
      tileSize: Number(pipeline?.tileSize) || DEFAULT_TILE_SIZE,
      tileOverlap: DEFAULT_TILE_OVERLAP,
    },
    dimensions: {
      input: [Number(dimensions?.inW) || 0, Number(dimensions?.inH) || 0],
      output: [Number(dimensions?.outW) || 0, Number(dimensions?.outH) || 0],
      scale: SCALE_FACTOR,
      exact4x:
        Number(dimensions?.outW) === (Number(dimensions?.inW) || 0) * SCALE_FACTOR &&
        Number(dimensions?.outH) === (Number(dimensions?.inH) || 0) * SCALE_FACTOR,
    },
    metrics: metrics || null,
    compareRealEsrganMetrics: compareMetrics || null,
    timingsMs: {
      preStageMs: Number.isFinite(timings?.preStageMs) ? timings.preStageMs : null,
      apisrMs: Number.isFinite(timings?.apisrMs) ? timings.apisrMs : null,
      esrganMs: Number.isFinite(timings?.esrganMs) ? timings.esrganMs : null,
      totalMs: Number.isFinite(timings?.totalMs) ? timings.totalMs : null,
      tilesCompleted: Number.isFinite(timings?.tilesCompleted) ? timings.tilesCompleted : null,
    },
    integrity: {
      nanCount: metrics?.nanCount ?? 0,
    },
  };
  return JSON.stringify(payload, null, 2);
}
