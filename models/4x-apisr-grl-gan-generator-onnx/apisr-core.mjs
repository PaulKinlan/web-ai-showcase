// Pure, browser-free math, tiled Swin2SR/APISR geometry, deterministic resamplers,
// sharpness/acutance/ringing/seam/PSNR/SSIM metrics, 5-degradation stress transforms,
// U-2-Netp 4x alpha-cutout compositing, and OWASP formula-safe CSV/JSON exporters for
// Xenova/4x_APISR_GRL_GAN_generator-onnx (Kiteretsu77/APISR CVPR 2024, GPL-3.0, 6.49 MB fp32).
//
// Zero DOM access, zero network calls, zero raw hex literals. Directly unit-tested in Node 22.

export const SLUG = "4x-apisr-grl-gan-generator-onnx";
export const MODEL_ID = "Xenova/4x_APISR_GRL_GAN_generator-onnx";
export const UPSTREAM_REPO = "https://github.com/Kiteretsu77/APISR";
export const MODEL_REVISION = "5e55535f4fce1f4b3e4ab1c24835b86f08e7ba8f";
export const MODEL_FILE = "onnx/model.onnx";
export const MODEL_BYTES = 6488522;
export const CONFIG_BYTES = 30;
export const PREPROCESSOR_BYTES = 152;
export const TOTAL_VERIFIED_BYTES = MODEL_BYTES + CONFIG_BYTES + PREPROCESSOR_BYTES;
export const EXACT_SIZE_MB = 6.49;
export const MODEL_SIZE_MB = 6.5;
export const TASK = "image-to-image";
export const MODALITY = "vision";
export const FAMILY = "4x-apisr-grl-gan-generator";
export const MODEL_TYPE = "swin2sr";
export const BACKEND = "wasm";
export const RUNTIME = "transformers.js";
export const TRANSFORMERS_VERSION = "3.7.5";
export const DTYPE = "fp32";
export const LICENSE = "gpl-3.0";
export const LICENSE_DISPLAY = "GPL-3.0";

export const SCALE_FACTOR = 4;
export const PAD_SIZE = 4;
export const DEFAULT_TILE_SIZE = 96;
export const DEFAULT_TILE_OVERLAP = 8;
export const SUPPORTED_TILE_SIZES = Object.freeze([48, 64, 96, 128]);
export const SUPPORTED_OVERLAPS = Object.freeze([0, 8, 16]);
export const SUPPORTED_INPUT_SIDES = Object.freeze([96, 128, 160]);
export const PRACTICAL_INPUT_SIDES = Object.freeze([128, 192, 256]);
export const MAX_UPLOAD_BYTES = 24 * 1024 * 1024;
export const LOUPE_MAGNIFICATIONS = Object.freeze([2, 4, 6]);

// Stage 1 companion model for multi-model/ (reusing models/u-2-netp/worker.js)
export const U2NETP_MODEL_ID = "BritishWerewolf/U-2-Netp";
export const U2NETP_SIZE_MB = 4.57;
export const U2NETP_DTYPE = "fp32";
export const U2NETP_LICENSE = "apache-2.0";
export const U2NETP_INPUT_SIZE = 320;
export const COMBINED_MULTI_SIZE_MB = Number((EXACT_SIZE_MB + U2NETP_SIZE_MB).toFixed(2)); // 11.06

/**
 * 6 rights-cleared presets:
 * - 4 zero-person ledgered assets from media/assets/* (auto-credited by public/image-credit.js)
 * - 2 first-party procedural Canvas line-art & typography plates (zero raster binaries)
 */
export const SAMPLE_PRESETS = Object.freeze([
  Object.freeze({
    id: "bicycle-object",
    label: "Snow Bike",
    kind: "photo",
    subtitle: "Spokes & frame · Public Domain",
    file: "media/assets/bicycle-object.webp",
    fallbackFile: "media/assets/bicycle-object.jpg",
    alt: "Mountain bicycle frame and spokes resting in snow (Wikimedia Commons, Public domain)",
    crop: Object.freeze({ x: 0.12, y: 0.10, w: 0.64, h: 0.64 }),
    defaultLoupe: Object.freeze({ x: 0.42, y: 0.46 }),
    recommendedDegrade: "jpeg-q20",
  }),
  Object.freeze({
    id: "obj-cat",
    label: "Studio Cat",
    kind: "photo",
    subtitle: "Whiskers & fur · CC BY-SA 4.0",
    file: "media/assets/obj-cat.webp",
    fallbackFile: "media/assets/obj-cat.jpg",
    alt: "Domestic cat sitting upright on a sofa indoors (Wikimedia Commons, CC BY-SA 4.0)",
    crop: Object.freeze({ x: 0.12, y: 0.08, w: 0.76, h: 0.56 }),
    defaultLoupe: Object.freeze({ x: 0.50, y: 0.42 }),
    recommendedDegrade: "gaussian-blur",
  }),
  Object.freeze({
    id: "city-street",
    label: "Evora Street",
    kind: "photo",
    subtitle: "Shutters & tile · CC BY 2.0",
    file: "media/assets/city-street.webp",
    fallbackFile: "media/assets/city-street.jpg",
    alt: "Historic Evora stone street with window shutters and roofs (Wikimedia Commons, CC BY 2.0)",
    crop: Object.freeze({ x: 0.08, y: 0.24, w: 0.84, h: 0.46 }),
    defaultLoupe: Object.freeze({ x: 0.46, y: 0.48 }),
    recommendedDegrade: "motion-blur",
  }),
  Object.freeze({
    id: "fashion-sneaker",
    label: "1916 Sneaker",
    kind: "photo",
    subtitle: "Clean object · CC0 1.0",
    file: "media/assets/fashion-sneaker.webp",
    fallbackFile: "media/assets/fashion-sneaker.jpg",
    alt: "Vintage white 1916 canvas sneaker in side profile (Wikimedia Commons, CC0 1.0)",
    crop: Object.freeze({ x: 0.04, y: 0.04, w: 0.92, h: 0.92 }),
    defaultLoupe: Object.freeze({ x: 0.48, y: 0.52 }),
    recommendedDegrade: "downscale-2x-alias",
  }),
  Object.freeze({
    id: "proc-cel-crest",
    label: "Cel Line-Art",
    kind: "procedural",
    subtitle: "Procedural cel ink & star badge",
    file: null,
    fallbackFile: null,
    alt: "Procedural cel-shaded line-art crest with crisp black ink outlines, halftone shading, and star emblem",
    crop: null,
    defaultLoupe: Object.freeze({ x: 0.50, y: 0.48 }),
    recommendedDegrade: "jpeg-q20",
  }),
  Object.freeze({
    id: "proc-text-plate",
    label: "Type Plate",
    kind: "procedural",
    subtitle: "Procedural micro-typography card",
    file: null,
    fallbackFile: null,
    alt: "Procedural low-resolution typography and resolution wedge specimen card",
    crop: null,
    defaultLoupe: Object.freeze({ x: 0.48, y: 0.50 }),
    recommendedDegrade: "low-contrast-scan",
  }),
]);

export const PHOTO_PRESETS = Object.freeze(SAMPLE_PRESETS.filter((p) => p.kind === "photo"));

/** 5 deterministic degradation tests for the Wild stress suite. */
export const WILD_DEGRADATIONS = Object.freeze([
  Object.freeze({
    id: "jpeg-q20",
    label: "JPEG Q20 Artifacts",
    shortLabel: "JPEG Q20",
    description: "Heavy 8×8 macroblock quantization, ringing, and 4:2:0 chroma blocking.",
  }),
  Object.freeze({
    id: "gaussian-blur",
    label: "Gaussian Blur",
    shortLabel: "Gaussian σ1.6",
    description: "Isotropic 5-tap separable Gaussian lens defocus destroying fine high-frequency edges.",
  }),
  Object.freeze({
    id: "downscale-2x-alias",
    label: "2× Downscale Aliasing",
    shortLabel: "2× Aliasing",
    description: "Unfiltered point-sampled 2× decimation + nearest upsample introducing harsh stair-stepping.",
  }),
  Object.freeze({
    id: "motion-blur",
    label: "Motion Blur",
    shortLabel: "Motion 18°",
    description: "Directional camera-shake PSF kernel smearing edges along an 18° vector.",
  }),
  Object.freeze({
    id: "low-contrast-scan",
    label: "Low-Contrast Scan",
    shortLabel: "Faded Scan",
    description: "Compressed tonal range with lifted paper floor and subtle flatbed luminance grain.",
  }),
]);

export function clamp(value, min, max, fallback = min) {
  const n = Number(value);
  if (!Number.isFinite(n)) return fallback;
  return Math.min(max, Math.max(min, n));
}

export function getPreset(id) {
  return SAMPLE_PRESETS.find((p) => p.id === id) || SAMPLE_PRESETS[0];
}

export function getWildDegradation(id) {
  return WILD_DEGRADATIONS.find((d) => d.id === id) || WILD_DEGRADATIONS[0];
}

export function validateImageDimensions(width, height, { maxPixels = 16_000_000 } = {}) {
  const w = Math.round(Number(width));
  const h = Math.round(Number(height));
  if (!Number.isFinite(w) || !Number.isFinite(h) || w < 8 || h < 8) {
    throw new Error(`Invalid image dimensions (${width}×${height}); expected at least 8×8 pixels.`);
  }
  if (w * h > maxPixels) {
    throw new Error(`Image too large (${w}×${h}); maximum supported source is ${maxPixels} pixels.`);
  }
  return { width: w, height: h };
}

export function countNonFinite(typedArray) {
  if (!typedArray || typeof typedArray.length !== "number") return 0;
  let bad = 0;
  for (let i = 0; i < typedArray.length; i++) {
    if (!Number.isFinite(typedArray[i])) bad += 1;
  }
  return bad;
}

/** Compute bounded working input (inW, inH) and exact 4× output (outW, outH). */
export function computeWorkingInputDims(srcW, srcH, maxSide = 128) {
  const sw = Math.max(8, Math.round(Number(srcW) || 8));
  const sh = Math.max(8, Math.round(Number(srcH) || 8));
  const cap = clamp(maxSide, 32, 320, 128);
  const scale = Math.min(cap / Math.max(sw, sh), 1);
  const inW = Math.max(16, Math.round(sw * scale));
  const inH = Math.max(16, Math.round(sh * scale));
  return {
    inW,
    inH,
    outW: inW * SCALE_FACTOR,
    outH: inH * SCALE_FACTOR,
  };
}

/** Deterministic overlapping tile grid for memory-safe 4× APISR WASM execution. */
export function planTiles(width, height, tileSize = DEFAULT_TILE_SIZE, overlap = DEFAULT_TILE_OVERLAP) {
  const W = Math.max(1, Math.round(Number(width) || 1));
  const H = Math.max(1, Math.round(Number(height) || 1));
  const step = clamp(tileSize, 32, 256, DEFAULT_TILE_SIZE);
  const pad = clamp(overlap, 0, Math.floor(step / 3), DEFAULT_TILE_OVERLAP);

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
 * Copy the valid non-overlap core of a 4× upscaled tile into the exact destination RGBA buffer.
 * Strictly crops Swin2SRImageProcessor pad_size=4 extra right/bottom padding so output is EXACT 4W × 4H.
 */
export function blitTileCore(dstRgba, outW, srcData, srcW, srcChannels, tile) {
  const ch = Math.max(1, srcChannels || 3);
  const maxSrcY = Math.max(1, Math.floor(srcData.length / (srcW * ch)));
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
        nanCount += 1;
      }
      dstRgba[di] = Number.isFinite(r) ? r : 0;
      dstRgba[di + 1] = Number.isFinite(g) ? g : 0;
      dstRgba[di + 2] = Number.isFinite(b) ? b : 0;
      dstRgba[di + 3] = 255;
    }
  }
  return nanCount;
}

/** Nearest-neighbor RGBA resampler (used for 1× pixel grid & 2× aliasing degradation). */
export function resampleRgbaNearest(src, srcW, srcH, dstW, dstH) {
  const sw = Math.max(1, Math.round(srcW));
  const sh = Math.max(1, Math.round(srcH));
  const dw = Math.max(1, Math.round(dstW));
  const dh = Math.max(1, Math.round(dstH));
  const out = new Uint8ClampedArray(dw * dh * 4);
  for (let dy = 0; dy < dh; dy++) {
    const sy = Math.min(sh - 1, Math.floor((dy * sh) / dh));
    for (let dx = 0; dx < dw; dx++) {
      const sx = Math.min(sw - 1, Math.floor((dx * sw) / dw));
      const si = (sy * sw + sx) * 4;
      const di = (dy * dw + dx) * 4;
      out[di] = src[si];
      out[di + 1] = src[si + 1];
      out[di + 2] = src[si + 2];
      out[di + 3] = src[si + 3];
    }
  }
  return out;
}

/** Bilinear RGBA resampler (classic 2×2 linear interpolation baseline). */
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

function cubicWeight(t) {
  const a = -0.5; // Catmull-Rom bicubic kernel
  const x = Math.abs(t);
  if (x <= 1) return (a + 2) * x * x * x - (a + 3) * x * x + 1;
  if (x < 2) return a * x * x * x - 5 * a * x * x + 8 * a * x - 4 * a;
  return 0;
}

/** Deterministic Catmull-Rom 4×4 bicubic RGBA resampler (analytical cubic baseline). */
export function resampleRgbaBicubic(src, srcW, srcH, dstW, dstH) {
  const sw = Math.max(1, Math.round(srcW));
  const sh = Math.max(1, Math.round(srcH));
  const dw = Math.max(1, Math.round(dstW));
  const dh = Math.max(1, Math.round(dstH));
  if (sw === dw && sh === dh) {
    return new Uint8ClampedArray(src.subarray(0, dw * dh * 4));
  }
  const out = new Uint8ClampedArray(dw * dh * 4);
  const scaleX = sw / dw;
  const scaleY = sh / dh;

  for (let dy = 0; dy < dh; dy++) {
    const sy = (dy + 0.5) * scaleY - 0.5;
    const iy = Math.floor(sy);
    const wy = [
      cubicWeight(sy - (iy - 1)),
      cubicWeight(sy - iy),
      cubicWeight(sy - (iy + 1)),
      cubicWeight(sy - (iy + 2)),
    ];
    const py = [
      clamp(iy - 1, 0, sh - 1),
      clamp(iy, 0, sh - 1),
      clamp(iy + 1, 0, sh - 1),
      clamp(iy + 2, 0, sh - 1),
    ];

    for (let dx = 0; dx < dw; dx++) {
      const sx = (dx + 0.5) * scaleX - 0.5;
      const ix = Math.floor(sx);
      const wx = [
        cubicWeight(sx - (ix - 1)),
        cubicWeight(sx - ix),
        cubicWeight(sx - (ix + 1)),
        cubicWeight(sx - (ix + 2)),
      ];
      const px = [
        clamp(ix - 1, 0, sw - 1),
        clamp(ix, 0, sw - 1),
        clamp(ix + 1, 0, sw - 1),
        clamp(ix + 2, 0, sw - 1),
      ];

      let r = 0;
      let g = 0;
      let b = 0;
      let wSum = 0;
      for (let ky = 0; ky < 4; ky++) {
        const rowOff = py[ky] * sw;
        const wY = wy[ky];
        for (let kx = 0; kx < 4; kx++) {
          const w = wY * wx[kx];
          const si = (rowOff + px[kx]) * 4;
          r += src[si] * w;
          g += src[si + 1] * w;
          b += src[si + 2] * w;
          wSum += w;
        }
      }
      const inv = wSum > 1e-6 ? 1 / wSum : 1;
      const di = (dy * dw + dx) * 4;
      out[di] = Math.round(clamp(r * inv, 0, 255));
      out[di + 1] = Math.round(clamp(g * inv, 0, 255));
      out[di + 2] = Math.round(clamp(b * inv, 0, 255));
      out[di + 3] = 255;
    }
  }
  return out;
}

/** Deterministic Mulberry32 PRNG for reproducible scan grain simulation. */
export function createSeededRng(seed = 2026) {
  let state = (Number(seed) >>> 0) || 1;
  return function nextFloat() {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Apply one of the 5 Wild degradation stress transforms deterministically to an RGBA buffer.
 */
export function applyWildDegradation(rgba, width, height, mode = "jpeg-q20", strength = 0.72) {
  const w = Math.max(1, Math.round(width));
  const h = Math.max(1, Math.round(height));
  const amt = clamp(strength, 0, 1, 0.72);
  const out = new Uint8ClampedArray(w * h * 4);
  if (amt <= 0.01) {
    out.set(rgba.subarray(0, w * h * 4));
    return out;
  }

  if (mode === "gaussian-blur") {
    const k = [0.06136, 0.24477, 0.38774, 0.24477, 0.06136];
    const tmp = new Float32Array(w * h * 3);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        let r = 0, g = 0, b = 0;
        for (let t = -2; t <= 2; t++) {
          const sx = clamp(x + t, 0, w - 1);
          const si = (y * w + sx) * 4;
          const wt = k[t + 2];
          r += rgba[si] * wt;
          g += rgba[si + 1] * wt;
          b += rgba[si + 2] * wt;
        }
        const ti = (y * w + x) * 3;
        tmp[ti] = r;
        tmp[ti + 1] = g;
        tmp[ti + 2] = b;
      }
    }
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        let r = 0, g = 0, b = 0;
        for (let t = -2; t <= 2; t++) {
          const sy = clamp(y + t, 0, h - 1);
          const ti = (sy * w + x) * 3;
          const wt = k[t + 2];
          r += tmp[ti] * wt;
          g += tmp[ti + 1] * wt;
          b += tmp[ti + 2] * wt;
        }
        const di = (y * w + x) * 4;
        out[di] = Math.round(rgba[di] * (1 - amt) + r * amt);
        out[di + 1] = Math.round(rgba[di + 1] * (1 - amt) + g * amt);
        out[di + 2] = Math.round(rgba[di + 2] * (1 - amt) + b * amt);
        out[di + 3] = 255;
      }
    }
    return out;
  }

  if (mode === "downscale-2x-alias") {
    const halfW = Math.max(8, Math.floor(w / 2));
    const halfH = Math.max(8, Math.floor(h / 2));
    const tiny = resampleRgbaNearest(rgba, w, h, halfW, halfH);
    return resampleRgbaNearest(tiny, halfW, halfH, w, h);
  }

  if (mode === "motion-blur") {
    const radius = Math.max(1, Math.round(1 + amt * 3));
    const taps = radius * 2 + 1;
    const rad = (18 * Math.PI) / 180;
    const dx = Math.cos(rad);
    const dy = Math.sin(rad);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        let r = 0, g = 0, b = 0;
        for (let t = -radius; t <= radius; t++) {
          const sx = clamp(Math.round(x + t * dx), 0, w - 1);
          const sy = clamp(Math.round(y + t * dy), 0, h - 1);
          const si = (sy * w + sx) * 4;
          r += rgba[si];
          g += rgba[si + 1];
          b += rgba[si + 2];
        }
        const di = (y * w + x) * 4;
        out[di] = Math.round(r / taps);
        out[di + 1] = Math.round(g / taps);
        out[di + 2] = Math.round(b / taps);
        out[di + 3] = 255;
      }
    }
    return out;
  }

  if (mode === "low-contrast-scan") {
    const rng = createSeededRng(4096 + w * 13 + h);
    const gain = 1 - amt * 0.52;
    const floorLift = 42 * amt;
    for (let y = 0; y < h; y++) {
      const scanRipple = ((y & 1) === 0 ? 1.8 : -1.8) * amt;
      for (let x = 0; x < w; x++) {
        const i = (y * w + x) * 4;
        const grain = (rng() - 0.5) * 18 * amt;
        out[i] = Math.round(clamp(rgba[i] * gain + floorLift + 4 * amt + grain + scanRipple, 0, 255));
        out[i + 1] = Math.round(clamp(rgba[i + 1] * gain + floorLift + 2 * amt + grain + scanRipple, 0, 255));
        out[i + 2] = Math.round(clamp(rgba[i + 2] * gain + floorLift - 3 * amt + grain + scanRipple, 0, 255));
        out[i + 3] = 255;
      }
    }
    return out;
  }

  // Default: jpeg-q20 (8x8 macroblock quantization + chroma averaging)
  const block = 8;
  const quantStep = Math.max(8, Math.round(10 + amt * 24));
  const blend = 0.42 + amt * 0.44;
  for (let by = 0; by < h; by += block) {
    const bh = Math.min(block, h - by);
    for (let bx = 0; bx < w; bx += block) {
      const bw = Math.min(block, w - bx);
      let mr = 0, mg = 0, mb = 0;
      const count = bw * bh;
      for (let y = 0; y < bh; y++) {
        for (let x = 0; x < bw; x++) {
          const si = ((by + y) * w + (bx + x)) * 4;
          mr += rgba[si];
          mg += rgba[si + 1];
          mb += rgba[si + 2];
        }
      }
      const qr = Math.round(mr / count / quantStep) * quantStep;
      const qg = Math.round(mg / count / quantStep) * quantStep;
      const qb = Math.round(mb / count / quantStep) * quantStep;
      for (let y = 0; y < bh; y++) {
        for (let x = 0; x < bw; x++) {
          const di = ((by + y) * w + (bx + x)) * 4;
          const r = rgba[di] * (1 - blend) + qr * blend;
          const g = rgba[di + 1] * (1 - blend) + qg * blend;
          const b = rgba[di + 2] * (1 - blend) + qb * blend;
          const fine = quantStep * 0.5;
          out[di] = Math.round(clamp(Math.round(r / fine) * fine, 0, 255));
          out[di + 1] = Math.round(clamp(Math.round(g / fine) * fine, 0, 255));
          out[di + 2] = Math.round(clamp(Math.round(b / fine) * fine, 0, 255));
          out[di + 3] = 255;
        }
      }
    }
  }
  return out;
}

function lumaPlane(rgba, w, h) {
  const N = w * h;
  const luma = new Float32Array(N);
  for (let i = 0; i < N; i++) {
    const o = i * 4;
    luma[i] = 0.2126 * rgba[o] + 0.7152 * rgba[o + 1] + 0.0722 * rgba[o + 2];
  }
  return luma;
}

/** Laplacian variance of luminance — standard image sharpness / high-frequency edge energy. */
export function computeLaplacianVariance(rgba, width, height) {
  const w = Math.max(1, Math.round(width));
  const h = Math.max(1, Math.round(height));
  if (w < 3 || h < 3) return 0;
  const luma = lumaPlane(rgba, w, h);
  let sum = 0;
  let sumSq = 0;
  let count = 0;
  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const i = y * w + x;
      const lap = 4 * luma[i] - luma[i - 1] - luma[i + 1] - luma[i - w] - luma[i + w];
      sum += lap;
      sumSq += lap * lap;
      count += 1;
    }
  }
  if (!count) return 0;
  const mean = sum / count;
  return Number(Math.max(0, sumSq / count - mean * mean).toFixed(2));
}

/** Mean Sobel edge gradient magnitude on top-10% strongest edges (edge acutance). */
export function computeEdgeAcutance(rgba, width, height) {
  const w = Math.max(1, Math.round(width));
  const h = Math.max(1, Math.round(height));
  if (w < 3 || h < 3) return 0;
  const luma = lumaPlane(rgba, w, h);
  const mags = new Float32Array((w - 2) * (h - 2));
  let idx = 0;
  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const i = y * w + x;
      const gx =
        -luma[i - w - 1] + luma[i - w + 1] -
        2 * luma[i - 1] + 2 * luma[i + 1] -
        luma[i + w - 1] + luma[i + w + 1];
      const gy =
        -luma[i - w - 1] - 2 * luma[i - w] - luma[i - w + 1] +
        luma[i + w - 1] + 2 * luma[i + w] + luma[i + w + 1];
      mags[idx++] = Math.hypot(gx, gy) / 4;
    }
  }
  mags.sort();
  const topStart = Math.floor(mags.length * 0.9);
  let sum = 0;
  let n = 0;
  for (let i = topStart; i < mags.length; i++) {
    sum += mags[i];
    n += 1;
  }
  return n ? Number((sum / n).toFixed(2)) : 0;
}

/**
 * Estimate edge overshoot / ringing index by measuring how far candidate pixels overshoot
 * the local 3×3 luminance envelope of the analytical bicubic reference near strong edges.
 */
export function computeRingingIndex(testRgba, bicubicRgba, width, height) {
  const w = Math.max(1, Math.round(width));
  const h = Math.max(1, Math.round(height));
  if (w < 3 || h < 3) return 0;
  const lTest = lumaPlane(testRgba, w, h);
  const lBic = lumaPlane(bicubicRgba, w, h);
  let overSum = 0;
  let edgeCount = 0;
  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const i = y * w + x;
      let lo = 255;
      let hi = 0;
      for (let dy = -1; dy <= 1; dy++) {
        for (let dx = -1; dx <= 1; dx++) {
          const v = lBic[i + dy * w + dx];
          if (v < lo) lo = v;
          if (v > hi) hi = v;
        }
      }
      if (hi - lo >= 18) {
        edgeCount += 1;
        const val = lTest[i];
        if (val > hi) overSum += val - hi;
        else if (val < lo) overSum += lo - val;
      }
    }
  }
  if (!edgeCount) return 0;
  return Number((overSum / edgeCount).toFixed(2));
}

/**
 * Measure internal tile-boundary seam discontinuity ratio on a stitched 4× image.
 * Ratio ≈ 1.00 means tile seams are indistinguishable from normal neighboring pixels;
 * ratios >> 1.20 indicate visible blocking/seams (typically when tile overlap = 0 px).
 */
export function computeTileSeamDiscontinuity(rgba, width, height, plan) {
  const w = Math.max(1, Math.round(width));
  const h = Math.max(1, Math.round(height));
  if (!plan || (plan.cols <= 1 && plan.rows <= 1)) {
    return {
      seamCount: 0,
      boundaryJump: 0,
      interiorJump: 0,
      seamRatio: 1,
    };
  }
  const luma = lumaPlane(rgba, w, h);
  const vSeams = [];
  const hSeams = [];
  const stepPx = plan.tileSize * SCALE_FACTOR;
  for (let x = stepPx; x < w - 2; x += stepPx) vSeams.push(x);
  for (let y = stepPx; y < h - 2; y += stepPx) hSeams.push(y);

  let bSum = 0;
  let bN = 0;
  let iSum = 0;
  let iN = 0;

  for (const sx of vSeams) {
    for (let y = 0; y < h; y++) {
      const row = y * w;
      bSum += Math.abs(luma[row + sx] - luma[row + sx - 1]);
      bN += 1;
      if (sx >= 3 && sx + 2 < w) {
        iSum += Math.abs(luma[row + sx - 2] - luma[row + sx - 3]);
        iSum += Math.abs(luma[row + sx + 2] - luma[row + sx + 1]);
        iN += 2;
      }
    }
  }
  for (const sy of hSeams) {
    for (let x = 0; x < w; x++) {
      bSum += Math.abs(luma[sy * w + x] - luma[(sy - 1) * w + x]);
      bN += 1;
      if (sy >= 3 && sy + 2 < h) {
        iSum += Math.abs(luma[(sy - 2) * w + x] - luma[(sy - 3) * w + x]);
        iSum += Math.abs(luma[(sy + 2) * w + x] - luma[(sy + 1) * w + x]);
        iN += 2;
      }
    }
  }

  const boundaryJump = bN ? bSum / bN : 0;
  const interiorJump = iN ? iSum / iN : 0;
  const seamRatio = interiorJump > 0.05 ? boundaryJump / interiorJump : 1;
  return {
    seamCount: vSeams.length + hSeams.length,
    boundaryJump: Number(boundaryJump.toFixed(2)),
    interiorJump: Number(interiorJump.toFixed(2)),
    seamRatio: Number(seamRatio.toFixed(3)),
  };
}

/** Peak Signal-to-Noise Ratio (dB) between reference RGBA and candidate RGBA. */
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

/** Windowed 8×8 luminance Structural Similarity Index (SSIM in [0, 1]). */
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
        blocks += 1;
      }
    }
  }
  return blocks ? Number((ssimSum / blocks).toFixed(4)) : 0;
}

/** Synthesize per-pixel neural detail-gain map (|APISR − Bicubic| amplified ×4.2). */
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
    out[o] = Math.round(22 + t * 70);
    out[o + 1] = Math.round(24 + t * 186);
    out[o + 2] = Math.round(44 + t * 200);
    out[o + 3] = 255;
  }
  return {
    rgba: out,
    meanAbsDelta: Number((meanDelta / total).toFixed(2)),
  };
}

/** Compute 32-bin luminance histograms for before/after tonal inspection. */
export function computeLumaHistogram(rgba, bins = 32) {
  const hist = new Float32Array(bins);
  const total = Math.floor(rgba.length / 4);
  if (!total) return hist;
  for (let i = 0; i < total; i++) {
    const o = i * 4;
    const l = 0.2126 * rgba[o] + 0.7152 * rgba[o + 1] + 0.0722 * rgba[o + 2];
    const b = clamp(Math.floor((l / 256) * bins), 0, bins - 1);
    hist[b] += 1;
  }
  for (let b = 0; b < bins; b++) hist[b] = Number((hist[b] / total).toFixed(4));
  return hist;
}

/** Compute complete restoration & tensor telemetry for one upscaled image. */
export function computeRestorationMetrics({
  bicubicRgba,
  neuralRgba,
  refRgba = null,
  width,
  height,
  plan = null,
}) {
  const w = Math.max(1, Math.round(width));
  const h = Math.max(1, Math.round(height));
  const nanCount = countNonFinite(neuralRgba);
  const sharpBicubic = computeLaplacianVariance(bicubicRgba, w, h);
  const sharpNeural = computeLaplacianVariance(neuralRgba, w, h);
  const sharpnessRatio = sharpBicubic > 0.01
    ? Number((sharpNeural / sharpBicubic).toFixed(2))
    : 1;
  const acutanceBicubic = computeEdgeAcutance(bicubicRgba, w, h);
  const acutanceNeural = computeEdgeAcutance(neuralRgba, w, h);
  const ringingIndex = computeRingingIndex(neuralRgba, bicubicRgba, w, h);
  const seam = computeTileSeamDiscontinuity(neuralRgba, w, h, plan);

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
    acutanceBicubic,
    acutanceNeural,
    ringingIndex,
    seamCount: seam.seamCount,
    seamRatio: seam.seamRatio,
    boundaryJump: seam.boundaryJump,
    interiorJump: seam.interiorJump,
    hasReference,
    psnrBicubic,
    psnrNeural,
    ssimBicubic,
    ssimNeural,
  };
}

/** Bounded source-sampling rect & overlay placement for the interactive pixel loupe inspector. */
export function computeLoupeGeometry({
  normX = 0.5,
  normY = 0.5,
  imgW,
  imgH,
  stageW,
  stageH,
  magnification = 4,
  loupeDiameter = 148,
}) {
  const nx = clamp(normX, 0.04, 0.96, 0.5);
  const ny = clamp(normY, 0.04, 0.96, 0.5);
  const mag = clamp(magnification, 2, 8, 4);
  const dia = clamp(loupeDiameter, 84, Math.min(stageW, stageH) * 0.62, 144);
  const radius = dia / 2;

  const focusX = nx * imgW;
  const focusY = ny * imgH;
  const srcSpan = Math.max(16, Math.min(imgW, imgH, dia / mag));
  const sx = clamp(focusX - srcSpan / 2, 0, Math.max(0, imgW - srcSpan), 0);
  const sy = clamp(focusY - srcSpan / 2, 0, Math.max(0, imgH - srcSpan), 0);

  const cx = clamp(nx * stageW, radius + 10, Math.max(radius + 10, stageW - radius - 10), stageW / 2);
  const cy = clamp(ny * stageH, radius + 10, Math.max(radius + 10, stageH - radius - 10), stageH / 2);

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

/**
 * Composite a Stage 2 4× APISR super-resolved RGB image with a Stage 1 U-2-Netp 320×320 saliency
 * matte into a razor-sharp 4× transparent alpha cutout or die-cut sticker composite.
 */
export function buildAlphaCutoutFromMask(
  upscaledRgba,
  outW,
  outH,
  saliencyMask,
  maskW,
  maskH,
  { threshold = 0.45, softness = 0.14, stickerBorderPx = 0 } = {},
) {
  const w = Math.max(1, Math.round(outW));
  const h = Math.max(1, Math.round(outH));
  const mw = Math.max(1, Math.round(maskW));
  const mh = Math.max(1, Math.round(maskH));
  const thr = clamp(threshold, 0.05, 0.95, 0.45);
  const soft = clamp(softness, 0.02, 0.45, 0.14);
  const lo = Math.max(0, thr - soft * 0.5);
  const hi = Math.min(1, thr + soft * 0.5);
  const span = Math.max(1e-4, hi - lo);

  const alphaF = new Float32Array(w * h);
  const xRatio = mw > 1 && w > 1 ? (mw - 1) / (w - 1) : 0;
  const yRatio = mh > 1 && h > 1 ? (mh - 1) / (h - 1) : 0;

  let fgPixels = 0;
  let edgePixels = 0;
  let alphaSum = 0;

  for (let y = 0; y < h; y++) {
    const sy = y * yRatio;
    const y0 = Math.floor(sy);
    const y1 = Math.min(mh - 1, y0 + 1);
    const fy = sy - y0;
    const fy0 = 1 - fy;
    for (let x = 0; x < w; x++) {
      const sx = x * xRatio;
      const x0 = Math.floor(sx);
      const x1 = Math.min(mw - 1, x0 + 1);
      const fx = sx - x0;
      const fx0 = 1 - fx;
      const raw =
        saliencyMask[y0 * mw + x0] * fx0 * fy0 +
        saliencyMask[y0 * mw + x1] * fx * fy0 +
        saliencyMask[y1 * mw + x0] * fx0 * fy +
        saliencyMask[y1 * mw + x1] * fx * fy;
      const a = clamp((raw - lo) / span, 0, 1, 0);
      const idx = y * w + x;
      alphaF[idx] = a;
      if (a >= 0.5) fgPixels += 1;
      if (a > 0.06 && a < 0.94) edgePixels += 1;
      alphaSum += a;
    }
  }

  const border = Math.round(clamp(stickerBorderPx, 0, 12, 0));
  let dilated = null;
  if (border > 0) {
    // Separable max-filter dilation for crisp die-cut sticker white outline
    const tmp = new Float32Array(w * h);
    for (let y = 0; y < h; y++) {
      const row = y * w;
      for (let x = 0; x < w; x++) {
        let m = 0;
        const x0 = Math.max(0, x - border);
        const x1 = Math.min(w - 1, x + border);
        for (let k = x0; k <= x1; k++) {
          if (alphaF[row + k] > m) m = alphaF[row + k];
        }
        tmp[row + x] = m;
      }
    }
    dilated = new Float32Array(w * h);
    for (let y = 0; y < h; y++) {
      const y0 = Math.max(0, y - border);
      const y1 = Math.min(h - 1, y + border);
      for (let x = 0; x < w; x++) {
        let m = 0;
        for (let k = y0; k <= y1; k++) {
          if (tmp[k * w + x] > m) m = tmp[k * w + x];
        }
        dilated[y * w + x] = m;
      }
    }
  }

  const cutoutRgba = new Uint8ClampedArray(w * h * 4);
  for (let i = 0; i < w * h; i++) {
    const o = i * 4;
    const a = alphaF[i];
    if (dilated) {
      const d = dilated[i];
      const outA = Math.max(a, d);
      if (outA <= 0.005) {
        cutoutRgba[o + 3] = 0;
      } else {
        // Blend white sticker outline under foreground subject
        const r = upscaledRgba[o] * a + 252 * (1 - a);
        const g = upscaledRgba[o + 1] * a + 251 * (1 - a);
        const b = upscaledRgba[o + 2] * a + 247 * (1 - a);
        cutoutRgba[o] = Math.round(clamp(r, 0, 255));
        cutoutRgba[o + 1] = Math.round(clamp(g, 0, 255));
        cutoutRgba[o + 2] = Math.round(clamp(b, 0, 255));
        cutoutRgba[o + 3] = Math.round(outA * 255);
      }
    } else {
      cutoutRgba[o] = upscaledRgba[o];
      cutoutRgba[o + 1] = upscaledRgba[o + 1];
      cutoutRgba[o + 2] = upscaledRgba[o + 2];
      cutoutRgba[o + 3] = Math.round(a * 255);
    }
  }

  return {
    cutoutRgba,
    alphaStats: {
      width: w,
      height: h,
      fgCoveragePct: Number(((fgPixels / (w * h)) * 100).toFixed(1)),
      edgePixels,
      meanAlpha: Number((alphaSum / (w * h)).toFixed(3)),
      stickerBorderPx: border,
    },
  };
}

/** OWASP CSV formula-injection guard (neutralizes leading =, +, -, @, tab, CR). */
export function csvCell(value) {
  let s = String(value ?? "").replace(/\r?\n/g, " ");
  if (/^[=+\-@\t\r]/.test(s)) s = `'${s}`;
  if (/[",]/.test(s)) return `"${s.replace(/"/g, '""')}"`;
  return s;
}

export function sanitizeReportText(text, maxLen = 180) {
  const clean = String(text ?? "")
    .replace(/[\u0000-\u001f\u007f]/g, " ")
    .replace(/\s+/g, " ")
    .trim()
    .slice(0, maxLen);
  if (!clean) return "";
  return /^[=+\-@\t\r]/.test(clean) ? `'${clean}` : clean;
}

export function formatOverviewCsv(row) {
  const header = [
    "source",
    "hf_repo",
    "license",
    "dtype",
    "in_dims",
    "out_dims",
    "tiles",
    "tile_size",
    "overlap_px",
    "laplacian_bicubic",
    "laplacian_apisr",
    "sharpness_gain_x",
    "acutance_bicubic",
    "acutance_apisr",
    "ringing_index",
    "seam_ratio",
    "mean_abs_delta",
    "infer_ms",
    "nan_count",
  ];
  const values = [
    row.source,
    "Xenova/4x_APISR_GRL_GAN_generator-onnx",
    LICENSE_DISPLAY,
    DTYPE,
    `${row.inW}x${row.inH}`,
    `${row.outW}x${row.outH}`,
    row.tilesCompleted,
    row.tileSize,
    row.overlap,
    row.metrics.sharpBicubic,
    row.metrics.sharpNeural,
    row.metrics.sharpnessRatio,
    row.metrics.acutanceBicubic,
    row.metrics.acutanceNeural,
    row.metrics.ringingIndex,
    row.metrics.seamRatio,
    row.meanAbsDelta,
    row.infMs,
    row.metrics.nanCount,
  ];
  return [header.join(","), values.map(csvCell).join(",")].join("\n") + "\n";
}

export function formatBasicsAblationCsv(rows) {
  const header = [
    "method",
    "out_dims",
    "tile_size",
    "overlap_px",
    "laplacian_var",
    "edge_acutance",
    "ringing_index",
    "seam_ratio",
    "mean_abs_delta",
    "infer_ms",
    "nan_count",
  ];
  const lines = [header.join(",")];
  for (const r of rows || []) {
    lines.push(
      [
        r.method,
        `${r.outW}x${r.outH}`,
        r.tileSize ?? "n/a",
        r.overlap ?? "n/a",
        r.sharpness,
        r.acutance,
        r.ringingIndex,
        r.seamRatio,
        r.meanAbsDelta,
        r.inferMs,
        r.nanCount ?? 0,
      ]
        .map(csvCell)
        .join(","),
    );
  }
  return lines.join("\n") + "\n";
}

export function formatPracticalQueueCsv(items) {
  const header = [
    "item_id",
    "label",
    "status",
    "in_dims",
    "out_dims",
    "tiles",
    "laplacian_bicubic",
    "laplacian_apisr",
    "sharpness_gain_x",
    "edge_acutance",
    "seam_ratio",
    "infer_ms",
    "nan_count",
  ];
  const lines = [header.join(",")];
  for (const it of items || []) {
    lines.push(
      [
        it.id,
        it.label,
        it.status,
        it.inW ? `${it.inW}x${it.inH}` : "",
        it.outW ? `${it.outW}x${it.outH}` : "",
        it.tilesCompleted ?? "",
        it.metrics?.sharpBicubic ?? "",
        it.metrics?.sharpNeural ?? "",
        it.metrics?.sharpnessRatio ?? "",
        it.metrics?.acutanceNeural ?? "",
        it.metrics?.seamRatio ?? "",
        it.infMs ?? "",
        it.metrics?.nanCount ?? "",
      ]
        .map(csvCell)
        .join(","),
    );
  }
  return lines.join("\n") + "\n";
}

export function formatWildStressCsv(results) {
  const header = [
    "degradation_id",
    "degradation_label",
    "in_dims",
    "out_dims",
    "psnr_bicubic_db",
    "psnr_apisr_db",
    "psnr_delta_db",
    "ssim_bicubic",
    "ssim_apisr",
    "ssim_delta",
    "laplacian_bicubic",
    "laplacian_apisr",
    "sharpness_gain_x",
    "acutance_apisr",
    "infer_ms",
    "nan_count",
  ];
  const lines = [header.join(",")];
  for (const r of results || []) {
    const dPsnr = r.metrics.psnrNeural != null && r.metrics.psnrBicubic != null
      ? Number((r.metrics.psnrNeural - r.metrics.psnrBicubic).toFixed(2))
      : "";
    const dSsim = r.metrics.ssimNeural != null && r.metrics.ssimBicubic != null
      ? Number((r.metrics.ssimNeural - r.metrics.ssimBicubic).toFixed(4))
      : "";
    lines.push(
      [
        r.degradationId,
        r.label,
        `${r.inW}x${r.inH}`,
        `${r.outW}x${r.outH}`,
        r.metrics.psnrBicubic ?? "",
        r.metrics.psnrNeural ?? "",
        dPsnr,
        r.metrics.ssimBicubic ?? "",
        r.metrics.ssimNeural ?? "",
        dSsim,
        r.metrics.sharpBicubic,
        r.metrics.sharpNeural,
        r.metrics.sharpnessRatio,
        r.metrics.acutanceNeural,
        r.infMs,
        r.metrics.nanCount,
      ]
        .map(csvCell)
        .join(","),
    );
  }
  return lines.join("\n") + "\n";
}

export function formatMultiModelCsv({
  source,
  stage1,
  stage2,
  cutoutStats,
  threshold,
  stickerBorderPx,
}) {
  const header = [
    "stage",
    "hf_repo",
    "license",
    "size_mb",
    "dims",
    "metric_primary",
    "metric_secondary",
    "infer_ms",
    "nan_count",
  ];
  const lines = [header.join(",")];
  if (stage1) {
    lines.push(
      [
        "stage1-u2netp-saliency",
        "BritishWerewolf/U-2-Netp",
        "Apache-2.0",
        U2NETP_SIZE_MB,
        `${stage1.width}x${stage1.height}`,
        `fg_cov=${cutoutStats?.fgCoveragePct ?? 0}%`,
        `threshold=${threshold}`,
        stage1.inferMs ?? 0,
        stage1.nanCount ?? 0,
      ]
        .map(csvCell)
        .join(","),
    );
  }
  if (stage2) {
    lines.push(
      [
        "stage2-4x-apisr-grl-gan",
        "Xenova/4x_APISR_GRL_GAN_generator-onnx",
        LICENSE_DISPLAY,
        EXACT_SIZE_MB,
        `${stage2.inW}x${stage2.inH}->${stage2.outW}x${stage2.outH}`,
        `sharp_gain=${stage2.metrics?.sharpnessRatio ?? 1}x`,
        `border_px=${stickerBorderPx};source=${sanitizeReportText(source, 80)}`,
        stage2.infMs ?? 0,
        stage2.metrics?.nanCount ?? 0,
      ]
        .map(csvCell)
        .join(","),
    );
  }
  return lines.join("\n") + "\n";
}
