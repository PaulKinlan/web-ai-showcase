// Pure, DOM-free optical compositing, depth bokeh, Euclidean die-cut dilation, 3-layer parallax
// math, and matte+depth telemetry engine for /showcases/cutout-studio/.
//
// Chained local browser models (zero duplicate weights — shared Cache Storage):
//   Stage 1: onnx-community/ormbg-ONNX (ORMBG IS-Net, Apache-2.0, 44.3 MB WASM q8)
//   Stage 2: onnx-community/depth-anything-v2-small (Apache-2.0, ~27 MB WASM q8 / ~50 MB WebGPU fp16)

export const ORMBG_MODEL_ID = "onnx-community/ormbg-ONNX";
export const ORMBG_SIZE_MB = 44.3;
export const ORMBG_DTYPE = "q8";

export const DEPTH_MODEL_ID = "onnx-community/depth-anything-v2-small";
export const DEPTH_WASM_SIZE_MB = 27;
export const DEPTH_WEBGPU_SIZE_MB = 50;

export const MAX_STAGE_SIDE = 960;

export const VIEW_MODES = Object.freeze([
  {
    id: "poster",
    label: "Depth Poster",
    shortLabel: "Poster",
    description: "Editorial typography tucked between blurred background and crisp foreground cutout",
  },
  {
    id: "bokeh",
    label: "Synthetic Bokeh",
    shortLabel: "Bokeh",
    description: "Click anywhere to refocus the depth-guided synthetic aperture plane (0–255)",
  },
  {
    id: "sticker",
    label: "Die-Cut Sticker",
    shortLabel: "Sticker",
    description: "Euclidean vinyl die-cut outline with cast shadow and tactile 3D tilt sheen",
  },
  {
    id: "inspector",
    label: "Layer Inspector",
    shortLabel: "Inspector",
    description: "Split X-ray comparing ORMBG Matte | Depth Anything v2 | Final 3D Composite",
  },
]);

export const BACKDROP_PRESETS = Object.freeze([
  { id: "original-bokeh", label: "Original + Bokeh" },
  { id: "warm-paper", label: "Warm Paper" },
  { id: "studio-indigo", label: "Studio Indigo" },
  { id: "nocturne-dark", label: "Nocturne Dark" },
  { id: "transparent", label: "Transparent" },
]);

/**
 * Editorial headline palettes mapped strictly to public/styles.css semantic design-system tokens.
 * Studio UI resolves actual computed token colors at runtime for full light/dark parity.
 */
export const HEADLINE_PALETTES = Object.freeze([
  {
    id: "paper",
    label: "Alabaster Paper",
    fillToken: "--bg-raised",
    accentToken: "--accent",
    frameToken: "--border",
    kickerToken: "--background",
  },
  {
    id: "indigo",
    label: "Studio Indigo",
    fillToken: "--accent",
    accentToken: "--accent-hover",
    frameToken: "--accent",
    kickerToken: "--accent",
  },
  {
    id: "ink",
    label: "Editorial Ink",
    fillToken: "--color",
    accentToken: "--accent",
    frameToken: "--border-strong",
    kickerToken: "--color",
  },
  {
    id: "amber",
    label: "Warm Ochre",
    fillToken: "--warn",
    accentToken: "--bg-raised",
    frameToken: "--warn",
    kickerToken: "--warn",
  },
  {
    id: "emerald",
    label: "Botanical Green",
    fillToken: "--good",
    accentToken: "--bg-raised",
    frameToken: "--good",
    kickerToken: "--good",
  },
]);

/**
 * Curated rights-cleared photographs strictly referencing media/assets/
 * (every asset verified in media/manifest.json and image-provenance/ledger.json).
 */
export const STUDIO_PRESETS = Object.freeze([
  {
    id: "people-yoga",
    label: "Sunset Silhouette",
    category: "Landscape · Depth",
    path: "media/assets/people-yoga.jpg",
    width: 1600,
    height: 1067,
    creator: "Zach Dischner",
    license: "CC BY 2.0",
    alt: "Person holding a balancing yoga pose on a canyon overlook at sunset",
    defaultHeadline: "HORIZON",
    defaultKicker: "SOLSTICE · CANYON OVERLOOK",
    defaultPalette: "paper",
    defaultTextY: 0.44,
  },
  {
    id: "face-young-woman",
    label: "Editorial Portrait",
    category: "Portrait · Hair",
    path: "media/assets/face-young-woman.jpg",
    width: 1280,
    height: 850,
    creator: "Graham Crumb",
    license: "CC BY-SA 3.0",
    alt: "Close-up portrait of a smiling young woman against deep natural foliage",
    defaultHeadline: "PORTRAIT",
    defaultKicker: "ISSUE 06 · DEPTH EDITION",
    defaultPalette: "paper",
    defaultTextY: 0.25,
  },
  {
    id: "obj-cat",
    label: "Domestic Cat",
    category: "Animal · Whiskers",
    path: "media/assets/obj-cat.jpg",
    width: 1200,
    height: 1600,
    creator: "Smirkybec",
    license: "CC BY-SA 4.0",
    alt: "Black-and-white domestic cat sitting upright on a patterned sofa",
    defaultHeadline: "VELVET",
    defaultKicker: "WHISKER MATTE · IS-NET",
    defaultPalette: "indigo",
    defaultTextY: 0.24,
  },
  {
    id: "fashion-sneaker",
    label: "1916 Sneaker",
    category: "Product · Footwear",
    path: "media/assets/fashion-sneaker.jpg",
    width: 960,
    height: 595,
    creator: "Daderot",
    license: "CC0 1.0",
    alt: "Pair of vintage 1916 white canvas Keds Champion high-top sneakers",
    defaultHeadline: "ARCHIVE",
    defaultKicker: "1916 KEDS CHAMPION · CC0",
    defaultPalette: "ink",
    defaultTextY: 0.29,
  },
  {
    id: "portrait-person",
    label: "Vintage Studio",
    category: "Editorial · Classic",
    path: "media/assets/portrait-person.jpg",
    width: 1000,
    height: 722,
    creator: "Jones, W. A.",
    license: "Public domain",
    alt: "Vintage monochrome studio portrait of a woman in a striped cardigan on a chair",
    defaultHeadline: "ATELIER",
    defaultKicker: "STUDIO ARCHIVE · 1945",
    defaultPalette: "indigo",
    defaultTextY: 0.28,
  },
  {
    id: "face-woman-cup",
    label: "Summer Portrait",
    category: "Square · Bokeh",
    path: "media/assets/face-woman-cup.jpg",
    width: 1280,
    height: 1280,
    creator: "Basile Morin",
    license: "CC BY-SA 4.0",
    alt: "Smiling woman in a vibrant orange shirt holding a glass outdoors",
    defaultHeadline: "SUMMER",
    defaultKicker: "SYNTHETIC ƒ/1.4 · LOCAL",
    defaultPalette: "paper",
    defaultTextY: 0.23,
  },
]);

export function getPresetById(id) {
  return STUDIO_PRESETS.find((p) => p.id === id) || STUDIO_PRESETS[0];
}

/** Clamp a finite number into [min, max], returning fallback if non-finite. */
export function clampNumber(value, min, max, fallback = min) {
  const n = Number(value);
  if (!Number.isFinite(n)) return fallback;
  return Math.max(min, Math.min(max, n));
}

/** Reject zero or non-finite image dimensions cleanly before preprocessing or allocation. */
export function validateImageDimensions(width, height) {
  const w = Number(width);
  const h = Number(height);
  if (!Number.isFinite(w) || !Number.isFinite(h) || w <= 0 || h <= 0) {
    throw new Error("Image has zero intrinsic dimensions (0×0) and cannot be processed.");
  }
  return { width: Math.round(w), height: Math.round(h) };
}

/**
 * Compute working canvas dimensions preserving the photo's exact natural aspect ratio
 * (never hardcoding a fixed 3:2 box on portrait, square, or panoramic uploads).
 */
export function computeStageDimensions(naturalWidth, naturalHeight, maxSide = MAX_STAGE_SIDE) {
  const { width: w, height: h } = validateImageDimensions(naturalWidth, naturalHeight);
  const cap = Math.max(64, Math.round(Number(maxSide) || MAX_STAGE_SIDE));
  const longest = Math.max(w, h);
  if (longest <= cap) return { width: w, height: h, scale: 1 };
  const scale = cap / longest;
  return {
    width: Math.max(1, Math.round(w * scale)),
    height: Math.max(1, Math.round(h * scale)),
    scale,
  };
}

/**
 * Pure transparent-PNG white-flattening helper: composites RGBA pixels over opaque white
 * (255, 255, 255) so transparent PNG/WebP uploads feed clean opaque RGB pixels into
 * ORMBG and Depth Anything v2 without black-alpha halo artifacts.
 */
export function flattenImageToOpaqueWhite(rgba, width, height) {
  const { width: w, height: h } = validateImageDimensions(width, height);
  const total = w * h;
  if (!rgba || rgba.length < total * 4) {
    throw new Error("RGBA buffer is shorter than width × height × 4.");
  }
  const out = new Uint8ClampedArray(total * 4);
  for (let i = 0; i < total; i++) {
    const o = i * 4;
    const a = rgba[o + 3] / 255;
    const inv = 1 - a;
    out[o] = Math.round(rgba[o] * a + 255 * inv);
    out[o + 1] = Math.round(rgba[o + 1] * a + 255 * inv);
    out[o + 2] = Math.round(rgba[o + 2] * a + 255 * inv);
    out[o + 3] = 255;
  }
  return out;
}

/**
 * Bilinearly resample a single-channel 0..255 map (alpha matte or depth map) from
 * (srcW, srcH) to (dstW, dstH). Fast-paths exact-dimension copies.
 */
export function resampleSingleChannel(src, srcW, srcH, dstW, dstH) {
  const sw = Math.max(0, Math.round(Number(srcW) || 0));
  const sh = Math.max(0, Math.round(Number(srcH) || 0));
  const dw = Math.max(0, Math.round(Number(dstW) || 0));
  const dh = Math.max(0, Math.round(Number(dstH) || 0));
  const dstTotal = dw * dh;
  if (!src || sw <= 0 || sh <= 0 || dstTotal <= 0) return new Uint8Array(0);
  if (sw === dw && sh === dh) {
    return Uint8Array.from(src.subarray ? src.subarray(0, dstTotal) : src.slice(0, dstTotal));
  }

  const out = new Uint8Array(dstTotal);
  const scaleX = sw / dw;
  const scaleY = sh / dh;

  for (let y = 0; y < dh; y++) {
    const sy = Math.max(0, Math.min(sh - 1, (y + 0.5) * scaleY - 0.5));
    const y0 = Math.floor(sy);
    const y1 = Math.min(sh - 1, y0 + 1);
    const fy = sy - y0;
    const row0 = y0 * sw;
    const row1 = y1 * sw;
    const outRow = y * dw;

    for (let x = 0; x < dw; x++) {
      const sx = Math.max(0, Math.min(sw - 1, (x + 0.5) * scaleX - 0.5));
      const x0 = Math.floor(sx);
      const x1 = Math.min(sw - 1, x0 + 1);
      const fx = sx - x0;

      const v00 = src[row0 + x0];
      const v10 = src[row0 + x1];
      const v01 = src[row1 + x0];
      const v11 = src[row1 + x1];
      const top = v00 + (v10 - v00) * fx;
      const bot = v01 + (v11 - v01) * fx;
      out[outRow + x] = Math.round(top + (bot - top) * fy);
    }
  }
  return out;
}

/**
 * Separable O(W·H) sliding-window RGBA box blur (2 passes approximate a smooth Gaussian).
 * Complexity is strictly O(W·H) independent of blur radius so live slider scrubbing stays fast.
 */
export function separableBoxBlurRgba(rgba, width, height, radius, { passes = 2 } = {}) {
  const w = Math.max(0, Math.round(Number(width) || 0));
  const h = Math.max(0, Math.round(Number(height) || 0));
  const total = w * h;
  if (!rgba || total <= 0 || rgba.length < total * 4) return new Uint8ClampedArray(0);
  const r = Math.max(0, Math.min(48, Math.round(Number(radius) || 0)));
  const numPasses = Math.max(1, Math.min(3, Math.round(Number(passes) || 2)));

  let cur = new Uint8ClampedArray(rgba.subarray ? rgba.subarray(0, total * 4) : rgba.slice(0, total * 4));
  if (r === 0) return cur;

  const tmp = new Uint8ClampedArray(total * 4);
  const next = new Uint8ClampedArray(total * 4);
  const diam = r * 2 + 1;
  const invDiam = 1 / diam;

  for (let p = 0; p < numPasses; p++) {
    // Horizontal sliding-window pass
    for (let y = 0; y < h; y++) {
      const row = y * w;
      let sr = 0;
      let sg = 0;
      let sb = 0;
      let sa = 0;
      for (let dx = -r; dx <= r; dx++) {
        const cx = dx < 0 ? 0 : dx >= w ? w - 1 : dx;
        const o = (row + cx) * 4;
        sr += cur[o];
        sg += cur[o + 1];
        sb += cur[o + 2];
        sa += cur[o + 3];
      }
      for (let x = 0; x < w; x++) {
        const dst = (row + x) * 4;
        tmp[dst] = Math.round(sr * invDiam);
        tmp[dst + 1] = Math.round(sg * invDiam);
        tmp[dst + 2] = Math.round(sb * invDiam);
        tmp[dst + 3] = Math.round(sa * invDiam);

        const outX = x - r < 0 ? 0 : x - r;
        const inX = x + r + 1 >= w ? w - 1 : x + r + 1;
        const oOut = (row + outX) * 4;
        const oIn = (row + inX) * 4;
        sr += cur[oIn] - cur[oOut];
        sg += cur[oIn + 1] - cur[oOut + 1];
        sb += cur[oIn + 2] - cur[oOut + 2];
        sa += cur[oIn + 3] - cur[oOut + 3];
      }
    }

    // Vertical sliding-window pass
    for (let x = 0; x < w; x++) {
      let sr = 0;
      let sg = 0;
      let sb = 0;
      let sa = 0;
      for (let dy = -r; dy <= r; dy++) {
        const cy = dy < 0 ? 0 : dy >= h ? h - 1 : dy;
        const o = (cy * w + x) * 4;
        sr += tmp[o];
        sg += tmp[o + 1];
        sb += tmp[o + 2];
        sa += tmp[o + 3];
      }
      for (let y = 0; y < h; y++) {
        const dst = (y * w + x) * 4;
        next[dst] = Math.round(sr * invDiam);
        next[dst + 1] = Math.round(sg * invDiam);
        next[dst + 2] = Math.round(sb * invDiam);
        next[dst + 3] = Math.round(sa * invDiam);

        const outY = y - r < 0 ? 0 : y - r;
        const inY = y + r + 1 >= h ? h - 1 : y + r + 1;
        const oOut = (outY * w + x) * 4;
        const oIn = (inY * w + x) * 4;
        sr += tmp[oIn] - tmp[oOut];
        sg += tmp[oIn + 1] - tmp[oOut + 1];
        sb += tmp[oIn + 2] - tmp[oOut + 2];
        sa += tmp[oIn + 3] - tmp[oOut + 3];
      }
    }

    cur.set(next);
  }

  return cur;
}

/**
 * Separable O(W·H) background-weighted normalized RGBA blur.
 * Suppresses foreground color bleeding (halo artifacts) into the synthetic bokeh background plane
 * by weighting pixels by (1 - fgAlpha) during sliding-window accumulation and dividing by blurred weight.
 */
export function separableWeightedBlurRgba(rgba, alpha, width, height, radius, { passes = 2 } = {}) {
  const w = Math.max(0, Math.round(Number(width) || 0));
  const h = Math.max(0, Math.round(Number(height) || 0));
  const total = w * h;
  if (!rgba || total <= 0 || rgba.length < total * 4) return new Uint8ClampedArray(0);
  const r = Math.max(0, Math.min(48, Math.round(Number(radius) || 0)));
  if (r === 0 || !alpha || alpha.length < total) {
    return separableBoxBlurRgba(rgba, w, h, r, { passes });
  }

  const numPasses = Math.max(1, Math.min(2, Math.round(Number(passes) || 2)));
  const curR = new Float32Array(total);
  const curG = new Float32Array(total);
  const curB = new Float32Array(total);
  const curW = new Float32Array(total);

  // Small epsilon floor (0.015) prevents divide-by-zero deep inside large solid foreground silhouettes
  for (let i = 0; i < total; i++) {
    const bgW = Math.max(0.015, (255 - alpha[i]) / 255);
    const o = i * 4;
    curR[i] = rgba[o] * bgW;
    curG[i] = rgba[o + 1] * bgW;
    curB[i] = rgba[o + 2] * bgW;
    curW[i] = bgW;
  }

  const tmpR = new Float32Array(total);
  const tmpG = new Float32Array(total);
  const tmpB = new Float32Array(total);
  const tmpW = new Float32Array(total);
  const invDiam = 1 / (r * 2 + 1);

  for (let p = 0; p < numPasses; p++) {
    for (let y = 0; y < h; y++) {
      const row = y * w;
      let sr = 0;
      let sg = 0;
      let sb = 0;
      let sw = 0;
      for (let dx = -r; dx <= r; dx++) {
        const cx = dx < 0 ? 0 : dx >= w ? w - 1 : dx;
        const idx = row + cx;
        sr += curR[idx];
        sg += curG[idx];
        sb += curB[idx];
        sw += curW[idx];
      }
      for (let x = 0; x < w; x++) {
        const idx = row + x;
        tmpR[idx] = sr * invDiam;
        tmpG[idx] = sg * invDiam;
        tmpB[idx] = sb * invDiam;
        tmpW[idx] = sw * invDiam;

        const outIdx = row + (x - r < 0 ? 0 : x - r);
        const inIdx = row + (x + r + 1 >= w ? w - 1 : x + r + 1);
        sr += curR[inIdx] - curR[outIdx];
        sg += curG[inIdx] - curG[outIdx];
        sb += curB[inIdx] - curB[outIdx];
        sw += curW[inIdx] - curW[outIdx];
      }
    }

    for (let x = 0; x < w; x++) {
      let sr = 0;
      let sg = 0;
      let sb = 0;
      let sw = 0;
      for (let dy = -r; dy <= r; dy++) {
        const cy = dy < 0 ? 0 : dy >= h ? h - 1 : dy;
        const idx = cy * w + x;
        sr += tmpR[idx];
        sg += tmpG[idx];
        sb += tmpB[idx];
        sw += tmpW[idx];
      }
      for (let y = 0; y < h; y++) {
        const idx = y * w + x;
        curR[idx] = sr * invDiam;
        curG[idx] = sg * invDiam;
        curB[idx] = sb * invDiam;
        curW[idx] = sw * invDiam;

        const outIdx = (y - r < 0 ? 0 : y - r) * w + x;
        const inIdx = (y + r + 1 >= h ? h - 1 : y + r + 1) * w + x;
        sr += tmpR[inIdx] - tmpR[outIdx];
        sg += tmpG[inIdx] - tmpG[outIdx];
        sb += tmpB[inIdx] - tmpB[outIdx];
        sw += tmpW[inIdx] - tmpW[outIdx];
      }
    }
  }

  const out = new Uint8ClampedArray(total * 4);
  for (let i = 0; i < total; i++) {
    const o = i * 4;
    const denom = curW[i];
    if (denom > 1e-4) {
      out[o] = Math.round(clampNumber(curR[i] / denom, 0, 255, rgba[o]));
      out[o + 1] = Math.round(clampNumber(curG[i] / denom, 0, 255, rgba[o + 1]));
      out[o + 2] = Math.round(clampNumber(curB[i] / denom, 0, 255, rgba[o + 2]));
    } else {
      out[o] = rgba[o];
      out[o + 1] = rgba[o + 1];
      out[o + 2] = rgba[o + 2];
    }
    out[o + 3] = 255;
  }
  return out;
}

/**
 * Optical Circle-of-Confusion (CoC) weight in [0, 1] for a pixel depth value relative to the
 * active focal plane. Pixels inside `focusBand` stay crisp (0); far pixels ramp smoothly to 1.
 */
export function computeCircleOfConfusion(
  depthVal,
  focusDepth,
  { focusBand = 24, falloff = 92 } = {},
) {
  const delta = Math.abs(Number(depthVal) - Number(focusDepth));
  const band = Math.max(0, Number(focusBand) || 0);
  const span = Math.max(1, Number(falloff) || 1);
  if (delta <= band) return 0;
  const t = clampNumber((delta - band) / span, 0, 1, 0);
  return t * t * (3 - 2 * t);
}

/**
 * Precompute a 4-level separable O(W·H) bokeh blur pyramid [sharp, soft, medium, deep].
 * Caching these 4 levels lets focus-plane scrubbing re-composite in <8 ms with zero re-blurring.
 */
export function buildBokehMipLevels(rgba, width, height, maxRadius, { alpha = null } = {}) {
  const rMax = Math.max(0, Math.min(48, Math.round(Number(maxRadius) || 0)));
  const sharp = new Uint8ClampedArray(rgba);
  if (rMax === 0) {
    return { maxRadius: 0, levels: [sharp, sharp, sharp, sharp] };
  }
  const r1 = Math.max(1, Math.round(rMax * 0.34));
  const r2 = Math.max(r1 + 1, Math.round(rMax * 0.68));
  const r3 = Math.max(r2 + 1, rMax);

  const blurFn = alpha ? separableWeightedBlurRgba : separableBoxBlurRgba;
  const l1 = alpha ? blurFn(rgba, alpha, width, height, r1, { passes: 2 }) : blurFn(rgba, width, height, r1, { passes: 2 });
  const l2 = alpha ? blurFn(rgba, alpha, width, height, r2, { passes: 2 }) : blurFn(rgba, width, height, r2, { passes: 2 });
  const l3 = alpha ? blurFn(rgba, alpha, width, height, r3, { passes: 2 }) : blurFn(rgba, width, height, r3, { passes: 2 });

  return { maxRadius: rMax, levels: [sharp, l1, l2, l3] };
}

/**
 * Depth-guided synthetic bokeh compositor.
 * Blends smoothly across the 4-level O(W·H) separable blur pyramid using per-pixel Circle of
 * Confusion derived from Depth Anything v2's 0..255 relative depth map.
 */
export function composeDepthBokeh(
  srcRgba,
  depthMap,
  width,
  height,
  {
    focusDepth = 190,
    blurRadius = 14,
    focusBand = 24,
    falloff = 92,
    alpha = null,
    mipLevels = null,
  } = {},
) {
  const { width: w, height: h } = validateImageDimensions(width, height);
  const total = w * h;
  const radius = Math.max(0, Math.min(48, Math.round(Number(blurRadius) || 0)));

  if (!depthMap || depthMap.length < total || radius === 0) {
    return new Uint8ClampedArray(srcRgba.subarray ? srcRgba.subarray(0, total * 4) : srcRgba.slice(0, total * 4));
  }

  const levels =
    mipLevels && mipLevels.length === 4
      ? mipLevels
      : buildBokehMipLevels(srcRgba, w, h, radius, { alpha }).levels;

  // Build 256-entry CoC LUT so per-pixel compositing avoids transcendental/smoothstep math
  const cocLut = new Float32Array(256);
  const focus = clampNumber(focusDepth, 0, 255, 190);
  for (let d = 0; d < 256; d++) {
    cocLut[d] = computeCircleOfConfusion(d, focus, { focusBand, falloff }) * 3;
  }

  const out = new Uint8ClampedArray(total * 4);
  const l0 = levels[0];
  const l1 = levels[1];
  const l2 = levels[2];
  const l3 = levels[3];

  for (let i = 0; i < total; i++) {
    const s = cocLut[depthMap[i]];
    const o = i * 4;
    if (s <= 0.001) {
      out[o] = l0[o];
      out[o + 1] = l0[o + 1];
      out[o + 2] = l0[o + 2];
      out[o + 3] = 255;
      continue;
    }
    let aBuf;
    let bBuf;
    let f;
    if (s < 1) {
      aBuf = l0;
      bBuf = l1;
      f = s;
    } else if (s < 2) {
      aBuf = l1;
      bBuf = l2;
      f = s - 1;
    } else {
      aBuf = l2;
      bBuf = l3;
      f = Math.min(1, s - 2);
    }
    const inv = 1 - f;
    out[o] = Math.round(aBuf[o] * inv + bBuf[o] * f);
    out[o + 1] = Math.round(aBuf[o + 1] * inv + bBuf[o + 1] * f);
    out[o + 2] = Math.round(aBuf[o + 2] * inv + bBuf[o + 2] * f);
    out[o + 3] = 255;
  }

  return out;
}

// 1D exact squared Euclidean distance transform (Felzenszwalb & Huttenlocher, 2012) in O(N).
function edt1d(f, n, v, z, d) {
  const INF = 1e15;
  let k = 0;
  v[0] = 0;
  z[0] = -INF;
  z[1] = INF;

  for (let q = 1; q < n; q++) {
    let s = ((f[q] + q * q) - (f[v[k]] + v[k] * v[k])) / (2 * q - 2 * v[k]);
    while (s <= z[k]) {
      k--;
      s = ((f[q] + q * q) - (f[v[k]] + v[k] * v[k])) / (2 * q - 2 * v[k]);
    }
    k++;
    v[k] = q;
    z[k] = s;
    z[k + 1] = INF;
  }

  k = 0;
  for (let q = 0; q < n; q++) {
    while (z[k + 1] < q) k++;
    const dx = q - v[k];
    d[q] = dx * dx + f[v[k]];
  }
}

/**
 * Exact O(W·H) Felzenszwalb-Huttenlocher 2D Euclidean distance transform dilation for crisp,
 * circular anti-aliased die-cut vinyl sticker borders at any radius (0..64 px).
 */
export function dilateAlphaEuclidean(
  alpha,
  width,
  height,
  radius,
  { threshold = 128, antialiasPx = 1.3 } = {},
) {
  const w = Math.max(0, Math.round(Number(width) || 0));
  const h = Math.max(0, Math.round(Number(height) || 0));
  const total = w * h;
  if (!alpha || total <= 0 || alpha.length < total) return new Uint8Array(0);

  const r = clampNumber(radius, 0, 64, 0);
  const thr = clampNumber(threshold, 1, 255, 128);
  const aa = clampNumber(antialiasPx, 0.25, 4, 1.3);

  if (r <= 0) {
    const bin = new Uint8Array(total);
    for (let i = 0; i < total; i++) bin[i] = alpha[i] >= thr ? 255 : 0;
    return bin;
  }

  const INF = 1e12;
  const distSq = new Float64Array(total);
  let hasFg = false;
  for (let i = 0; i < total; i++) {
    if (alpha[i] >= thr) {
      distSq[i] = 0;
      hasFg = true;
    } else {
      distSq[i] = INF;
    }
  }
  if (!hasFg) return new Uint8Array(total);

  const maxDim = Math.max(w, h);
  const f = new Float64Array(maxDim);
  const d = new Float64Array(maxDim);
  const v = new Int32Array(maxDim);
  const z = new Float64Array(maxDim + 1);

  // Column pass
  for (let x = 0; x < w; x++) {
    for (let y = 0; y < h; y++) f[y] = distSq[y * w + x];
    edt1d(f, h, v, z, d);
    for (let y = 0; y < h; y++) distSq[y * w + x] = d[y];
  }

  // Row pass
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) f[x] = distSq[row + x];
    edt1d(f, w, v, z, d);
    for (let x = 0; x < w; x++) distSq[row + x] = d[x];
  }

  const out = new Uint8Array(total);
  const rOuter = r + aa;
  const rInnerSq = r * r;
  const rOuterSq = rOuter * rOuter;

  for (let i = 0; i < total; i++) {
    const d2 = distSq[i];
    if (d2 <= rInnerSq) {
      out[i] = 255;
    } else if (d2 < rOuterSq) {
      const dist = Math.sqrt(d2);
      const t = clampNumber((rOuter - dist) / aa, 0, 1, 0);
      out[i] = Math.round(t * 255);
    }
  }

  return out;
}

/**
 * 3-Layer Depth Parallax Offset Math for optical planes:
 *   Layer 1 (bg):  background plane (shifts opposite to tilt, overscaled so edges never gap)
 *   Layer 2 (mid): depth-sandwiched typography & graphic frame (sits optically between bg & fg)
 *   Layer 3 (fg):  crisp ORMBG foreground subject + tilt-tracked contact shadow
 *
 * When Depth Anything v2 provides real `depthSeparation` (fgMeanDepth - bgMeanDepth), foreground
 * parallax scales smoothly with measured optical separation. Honors `frozen` cleanly (zero shift).
 */
export function computeParallaxOffsets({
  tiltX = 0,
  tiltY = 0,
  strength = 0.65,
  width = 960,
  height = 640,
  depthSeparation = null,
  frozen = false,
} = {}) {
  const w = Math.max(1, Number(width) || 960);
  const h = Math.max(1, Number(height) || 640);
  const s = clampNumber(strength, 0, 1, 0.65);

  if (frozen || s <= 0.0001) {
    return {
      frozen: Boolean(frozen),
      tiltX: 0,
      tiltY: 0,
      effectiveStrength: 0,
      depthBoost: 1,
      bg: { dx: 0, dy: 0, scale: 1 },
      mid: { dx: 0, dy: 0, scale: 1 },
      fg: { dx: 0, dy: 0, scale: 1, shadowDx: 0, shadowDy: 6 },
    };
  }

  const tx = clampNumber(tiltX, -1, 1, 0);
  const ty = clampNumber(tiltY, -1, 1, 0);

  // Modulate parallax depth slightly by measured neural FG-vs-BG separation when available
  const depthBoost = Number.isFinite(depthSeparation)
    ? clampNumber(0.82 + (Math.max(0, depthSeparation) / 140) * 0.43, 0.78, 1.25, 1)
    : 1;

  const baseMaxX = w * 0.022 * s * depthBoost;
  const baseMaxY = h * 0.018 * s * depthBoost;

  const bgDx = -tx * baseMaxX * 0.72;
  const bgDy = -ty * baseMaxY * 0.72;
  const midDx = tx * baseMaxX * 0.22;
  const midDy = ty * baseMaxY * 0.22;
  const fgDx = tx * baseMaxX * 1.05;
  const fgDy = ty * baseMaxY * 1.05;

  // Overscan scale guarantees neither Layer 1 nor Layer 3 ever exposes raw empty canvas edges
  const bgOverscanX = (Math.abs(baseMaxX * 0.72) * 2.2) / w;
  const bgOverscanY = (Math.abs(baseMaxY * 0.72) * 2.2) / h;
  const bgScale = 1 + Math.max(bgOverscanX, bgOverscanY);
  const fgScale = 1 + 0.018 * s;

  return {
    frozen: false,
    tiltX: tx,
    tiltY: ty,
    effectiveStrength: Number((s * depthBoost).toFixed(3)),
    depthBoost: Number(depthBoost.toFixed(3)),
    bg: {
      dx: Number(bgDx.toFixed(2)),
      dy: Number(bgDy.toFixed(2)),
      scale: Number(bgScale.toFixed(4)),
    },
    mid: {
      dx: Number(midDx.toFixed(2)),
      dy: Number(midDy.toFixed(2)),
      scale: 1,
    },
    fg: {
      dx: Number(fgDx.toFixed(2)),
      dy: Number(fgDy.toFixed(2)),
      scale: Number(fgScale.toFixed(4)),
      shadowDx: Number((-tx * 16 * s).toFixed(2)),
      shadowDy: Number((8 - ty * 12 * s).toFixed(2)),
    },
  };
}

/**
 * Compute tight foreground bounding box (alpha >= threshold) in pixel coordinates.
 */
export function computeAlphaBoundingBox(alpha, width, height, threshold = 128) {
  const w = Math.max(0, Math.round(Number(width) || 0));
  const h = Math.max(0, Math.round(Number(height) || 0));
  const total = w * h;
  if (!alpha || total <= 0 || alpha.length < total) {
    return { xmin: 0, ymin: 0, xmax: 0, ymax: 0, width: 0, height: 0, areaPct: 0, empty: true };
  }
  const thr = clampNumber(threshold, 1, 255, 128);
  let xmin = w;
  let ymin = h;
  let xmax = -1;
  let ymax = -1;

  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      if (alpha[row + x] >= thr) {
        if (x < xmin) xmin = x;
        if (x > xmax) xmax = x;
        if (y < ymin) ymin = y;
        if (y > ymax) ymax = y;
      }
    }
  }
  if (xmax < xmin || ymax < ymin) {
    return { xmin: 0, ymin: 0, xmax: 0, ymax: 0, width: 0, height: 0, areaPct: 0, empty: true };
  }
  const bw = xmax - xmin + 1;
  const bh = ymax - ymin + 1;
  return {
    xmin,
    ymin,
    xmax: xmax + 1,
    ymax: ymax + 1,
    width: bw,
    height: bh,
    areaPct: Number((((bw * bh) / total) * 100).toFixed(2)),
    empty: false,
  };
}

/**
 * Combined Stage 1 (ORMBG matte) + Stage 2 (Depth Anything v2 depth map) quality diagnostics.
 * Computes solidFgPct, softEdgePct, solidBgPct, fgMeanDepth, bgMeanDepth, depthSeparation,
 * recommended autoFocusDepth, and 16-bin histograms for both signals.
 */
export function analyzeCutoutAndDepth({
  alpha = null,
  depth = null,
  width = 0,
  height = 0,
  rawDepthMeta = null,
  solidFgMin = 230,
  solidBgMax = 25,
  bins = 16,
} = {}) {
  const w = Math.max(0, Math.round(Number(width) || 0));
  const h = Math.max(0, Math.round(Number(height) || 0));
  const total = w * h;
  const binCount = Math.max(4, Math.min(32, Math.round(Number(bins) || 16)));
  const alphaHist = new Array(binCount).fill(0);
  const depthHist = new Array(binCount).fill(0);

  const hasMatte = Boolean(alpha && total > 0 && alpha.length >= total);
  const hasDepth = Boolean(depth && total > 0 && depth.length >= total);
  const scale = binCount / 256;

  let solidFgPixels = 0;
  let softEdgePixels = 0;
  let solidBgPixels = 0;
  let fgBinaryPixels = 0;
  let sumAlpha = 0;

  let depthMin = hasDepth ? 255 : null;
  let depthMax = hasDepth ? 0 : null;
  let sumDepth = 0;

  let fgDepthSum = 0;
  let fgDepthCount = 0;
  let bgDepthSum = 0;
  let bgDepthCount = 0;

  if (hasMatte || hasDepth) {
    for (let i = 0; i < total; i++) {
      let a = 0;
      if (hasMatte) {
        a = alpha[i];
        sumAlpha += a;
        if (a >= 128) fgBinaryPixels++;
        if (a >= solidFgMin) solidFgPixels++;
        else if (a <= solidBgMax) solidBgPixels++;
        else softEdgePixels++;
        alphaHist[Math.min(binCount - 1, Math.floor(a * scale))]++;
      }

      if (hasDepth) {
        const d = depth[i];
        sumDepth += d;
        if (d < depthMin) depthMin = d;
        if (d > depthMax) depthMax = d;
        depthHist[Math.min(binCount - 1, Math.floor(d * scale))]++;

        if (hasMatte) {
          if (a >= 180) {
            fgDepthSum += d;
            fgDepthCount++;
          } else if (a <= 40) {
            bgDepthSum += d;
            bgDepthCount++;
          }
        }
      }
    }
  }

  const bbox = hasMatte ? computeAlphaBoundingBox(alpha, w, h, 128) : computeAlphaBoundingBox(null, 0, 0);
  const fgMeanDepth = fgDepthCount > 0 ? Number((fgDepthSum / fgDepthCount).toFixed(1)) : null;
  const bgMeanDepth = bgDepthCount > 0 ? Number((bgDepthSum / bgDepthCount).toFixed(1)) : null;
  const depthSeparation =
    fgMeanDepth != null && bgMeanDepth != null
      ? Number((fgMeanDepth - bgMeanDepth).toFixed(1))
      : null;

  let depthConsistency = "none";
  if (depthSeparation != null) {
    depthConsistency = depthSeparation >= 35 ? "strong" : depthSeparation >= 12 ? "moderate" : "flat";
  } else if (hasMatte || hasDepth) {
    depthConsistency = "single-stage";
  }

  const autoFocusDepth =
    fgMeanDepth != null
      ? Math.round(clampNumber(fgMeanDepth, 0, 255, 190))
      : hasDepth
      ? Math.round(clampNumber(depthMin + (depthMax - depthMin) * 0.72, 0, 255, 190))
      : 190;

  return {
    width: w,
    height: h,
    totalPixels: total,
    hasMatte,
    hasDepth,
    solidFgPct: hasMatte ? Number(((solidFgPixels / total) * 100).toFixed(2)) : null,
    softEdgePct: hasMatte ? Number(((softEdgePixels / total) * 100).toFixed(2)) : null,
    solidBgPct: hasMatte ? Number(((solidBgPixels / total) * 100).toFixed(2)) : null,
    coveragePct: hasMatte ? Number(((fgBinaryPixels / total) * 100).toFixed(2)) : null,
    meanAlpha: hasMatte ? Number((sumAlpha / total).toFixed(1)) : null,
    bbox,
    depthMin,
    depthMax,
    depthMean: hasDepth ? Number((sumDepth / total).toFixed(1)) : null,
    fgMeanDepth,
    bgMeanDepth,
    depthSeparation,
    autoFocusDepth,
    depthConsistency,
    alphaHist,
    depthHist,
    rawDepth: rawDepthMeta
      ? {
          min: Number.isFinite(rawDepthMeta.rawMin) ? Number(rawDepthMeta.rawMin.toFixed(3)) : null,
          max: Number.isFinite(rawDepthMeta.rawMax) ? Number(rawDepthMeta.rawMax.toFixed(3)) : null,
          mean: Number.isFinite(rawDepthMeta.rawMean) ? Number(rawDepthMeta.rawMean.toFixed(3)) : null,
          dims: Array.isArray(rawDepthMeta.rawDims) ? [...rawDepthMeta.rawDims] : null,
        }
      : null,
  };
}

// Perceptual Turbo & Magma ramps for Layer Inspector depth visualization
const DEPTH_COLORMAPS = Object.freeze({
  turbo: [
    [48, 18, 59],
    [65, 69, 171],
    [57, 118, 209],
    [32, 163, 181],
    [48, 196, 120],
    [140, 208, 52],
    [216, 182, 29],
    [238, 116, 32],
    [165, 20, 24],
  ],
  magma: [
    [0, 0, 4],
    [81, 18, 124],
    [183, 55, 121],
    [252, 137, 97],
    [252, 253, 191],
  ],
});

/** Sample a perceptual depth colormap at t in [0, 1] -> [r, g, b]. */
export function sampleDepthColormap(t, mapName = "turbo") {
  const stops = DEPTH_COLORMAPS[mapName] || DEPTH_COLORMAPS.turbo;
  const x = clampNumber(t, 0, 1, 0) * (stops.length - 1);
  const i = Math.floor(x);
  const f = x - i;
  const a = stops[i];
  const b = stops[Math.min(stops.length - 1, i + 1)];
  return [
    Math.round(a[0] + (b[0] - a[0]) * f),
    Math.round(a[1] + (b[1] - a[1]) * f),
    Math.round(a[2] + (b[2] - a[2]) * f),
  ];
}

/**
 * Compute proportional typography layout for Layer 2 (depth-sandwiched editorial headline & kicker)
 * anchored cleanly inside canvas bounds so the foreground subject dramatically overlaps the letters.
 */
export function computeEditorialTextLayout(
  headline,
  kicker,
  width,
  height,
  { verticalBias = 0.3, bbox = null } = {},
) {
  const w = Math.max(64, Math.round(Number(width) || 960));
  const h = Math.max(64, Math.round(Number(height) || 640));
  const cleanHeadline = String(headline || "").trim().slice(0, 26).toUpperCase();
  const cleanKicker = String(kicker || "").trim().slice(0, 42).toUpperCase();
  const charCount = Math.max(4, cleanHeadline.length || 6);

  // Target bold magazine masthead spanning ~84% of canvas width, capped cleanly by height
  const widthBasedSize = (w * 0.84) / (charCount * 0.62);
  const heightCap = h * 0.27;
  const fontSize = Math.round(clampNumber(Math.min(widthBasedSize, heightCap), 28, 220, 96));

  let yRatio = clampNumber(verticalBias, 0.14, 0.78, 0.3);
  if (bbox && !bbox.empty && bbox.height > 0 && verticalBias == null) {
    // Position headline across the upper-third of the detected subject silhouette for natural occlusion
    yRatio = clampNumber((bbox.ymin + bbox.height * 0.24) / h, 0.18, 0.45, 0.3);
  }

  const headlineY = Math.round(h * yRatio);
  const kickerSize = Math.max(11, Math.round(Math.min(w, h) * 0.022));
  const kickerY = Math.max(kickerSize + 18, Math.round(headlineY - fontSize * 0.62));
  const margin = Math.max(16, Math.round(Math.min(w, h) * 0.035));

  return {
    headline: cleanHeadline,
    kicker: cleanKicker,
    fontSize,
    kickerSize,
    centerX: Math.round(w / 2),
    headlineY,
    kickerY,
    frameInset: margin,
  };
}

/**
 * Format snapshot-stamped JSON layer telemetry for local export.
 */
export function formatLayerTelemetryJson(snapshot) {
  const s = snapshot || {};
  const diag = s.diagnostics || {};
  const payload = {
    schema: "webai.cutout-studio.v1",
    exportedAt: s.exportedAt || new Date().toISOString(),
    source: {
      id: String(s.sourceId || "unknown"),
      label: String(s.sourceLabel || "Image"),
      naturalWidth: Number(s.naturalWidth) || 0,
      naturalHeight: Number(s.naturalHeight) || 0,
      stageWidth: Number(s.stageWidth) || 0,
      stageHeight: Number(s.stageHeight) || 0,
      isUpload: Boolean(s.isUpload),
    },
    models: {
      stage1Matting: {
        modelId: ORMBG_MODEL_ID,
        task: "background-removal",
        license: "Apache-2.0",
        device: s.ormbgDevice || "wasm",
        dtype: s.ormbgDtype || ORMBG_DTYPE,
        sizeMB: ORMBG_SIZE_MB,
        ran: Boolean(s.stagesAvailable?.ormbg),
        latencyMs: s.timingsMs?.ormbg ?? null,
      },
      stage2Depth: {
        modelId: DEPTH_MODEL_ID,
        task: "depth-estimation",
        license: "Apache-2.0",
        device: s.depthDevice || "wasm",
        dtype: s.depthDtype || "q8",
        sizeMB: (s.depthDtype || "q8") === "fp16" ? DEPTH_WEBGPU_SIZE_MB : DEPTH_WASM_SIZE_MB,
        ran: Boolean(s.stagesAvailable?.depth),
        latencyMs: s.timingsMs?.depth ?? null,
      },
    },
    controls: {
      viewMode: String(s.controls?.viewMode || "poster"),
      backdrop: String(s.controls?.backdrop || "original-bokeh"),
      headline: String(s.controls?.headline || ""),
      headlinePalette: String(s.controls?.headlinePalette || "paper"),
      parallaxStrength: Number(s.controls?.parallaxStrength ?? 0.65),
      bokehRadius: Number(s.controls?.bokehRadius ?? 14),
      focusDepth: Number(s.controls?.focusDepth ?? 190),
      stickerBorderPx: Number(s.controls?.stickerBorderPx ?? 0),
      tiltFrozen: Boolean(s.controls?.tiltFrozen),
    },
    diagnostics: {
      solidFgPct: diag.solidFgPct ?? null,
      softEdgePct: diag.softEdgePct ?? null,
      solidBgPct: diag.solidBgPct ?? null,
      coveragePct: diag.coveragePct ?? null,
      fgMeanDepth: diag.fgMeanDepth ?? null,
      bgMeanDepth: diag.bgMeanDepth ?? null,
      depthSeparation: diag.depthSeparation ?? null,
      autoFocusDepth: diag.autoFocusDepth ?? null,
      depthConsistency: diag.depthConsistency || "none",
      subjectBbox: diag.bbox || null,
      rawDepth: diag.rawDepth || null,
    },
  };
  return JSON.stringify(payload, null, 2);
}
