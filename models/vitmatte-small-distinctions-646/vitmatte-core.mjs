// Pure, browser-free core module for ViTMatte-Small (Distinctions-646) image matting.
// Upstream: hustvl/vitmatte-small-distinctions-646 (Apache-2.0)
// ONNX:     Xenova/vitmatte-small-distinctions-646 (27.50 MB decimal q8 WASM via Transformers.js 3.7.5)
//
// Zero DOM dependencies — 100% unit-testable in Node and shared by worker.js + all 5 routes.

export const SLUG = "vitmatte-small-distinctions-646";
export const UPSTREAM_MODEL = "hustvl/vitmatte-small-distinctions-646";
export const ONNX_REPO = "Xenova/vitmatte-small-distinctions-646";
export const STAGE1_ORMBG_REPO = "onnx-community/ormbg-ONNX";
export const STAGE1_ORMBG_UPSTREAM = "schirrmacher/ormbg";

export const TASK = "image-segmentation";
export const MODEL_CLASS = "VitMatteForImageMatting";
export const PROCESSOR_CLASS = "VitMatteImageProcessor";
export const LICENSE = "apache-2.0";
export const DEVICE = "wasm";
export const DTYPE = "q8";

// Verified decimal MB (10^6 bytes) from Hugging Face API (?blobs=true):
// onnx/model_quantized.onnx (27,499,369 B) + config.json (963 B)
// + preprocessor_config.json (284 B) + quantize_config.json (988 B) = 27,501,604 B = 27.50 MB
export const SIZE_MB = 27.5;
export const EXACT_Q8_BYTES = 27501604;
export const STAGE1_ORMBG_SIZE_MB = 44.3;
export const MULTI_MODEL_TOTAL_MB = 71.8;

export const ONNX_ARTIFACTS = Object.freeze({
  q8: { file: "onnx/model_quantized.onnx", bytes: 27499369, totalBytes: 27501604, sizeMB: 27.5 },
  fp32: { file: "onnx/model.onnx", bytes: 103885865, totalBytes: 103888100, sizeMB: 103.9 },
});

export const SIZE_DIVISIBILITY = 32;
export const BACKBONE_IMAGE_SIZE = 512;
export const DEFAULT_MAX_EDGE = 512;
export const MAX_ALLOWED_EDGE = 1024;

export const TRIMAP_BG = 0;
export const TRIMAP_UNKNOWN = 128;
export const TRIMAP_FG = 255;

// Exact architecture metadata from Xenova/vitmatte-small-distinctions-646/config.json
export const ARCHITECTURE_SPEC = Object.freeze({
  modelType: "vitmatte",
  architectures: ["VitMatteForImageMatting"],
  backbone: Object.freeze({
    modelType: "vitdet",
    numChannels: 4,
    imageSize: 512,
    hiddenSize: 384,
    numAttentionHeads: 6,
    windowSize: 14,
    windowBlockIndices: [0, 1, 3, 4, 6, 7, 9, 10],
    residualBlockIndices: [2, 5, 8, 11],
    useRelativePositionEmbeddings: true,
    outFeatures: ["stage12"],
  }),
  convstreamHiddenSizes: [48, 96, 192],
  fusionHiddenSizes: [256, 128, 64, 32],
  preprocessor: Object.freeze({
    type: "VitMatteImageProcessor",
    doRescale: true,
    rescaleFactor: 1 / 255,
    doNormalize: true,
    imageMean: [0.5, 0.5, 0.5],
    imageStd: [0.5, 0.5, 0.5],
    doPad: true,
    sizeDivisibility: 32,
  }),
});

// Rights-verified sample photographs from media/manifest.json & image-provenance/ledger.json.
// Subject priors guide the instant heuristic auto-trimap on single-model pages (before user brush edits
// or Stage 1 ORMBG masking in multi-model/).
export const SAMPLE_PHOTOS = Object.freeze([
  Object.freeze({
    id: "obj-cat",
    label: "Domestic Cat",
    shortLabel: "Cat fur",
    asset: "assets/obj-cat.webp",
    fallbackAsset: "assets/obj-cat.jpg",
    alt: "A black-and-white domestic cat sitting upright on a textured sofa indoors",
    width: 1200,
    height: 1600,
    creator: "Smirkybec",
    license: "CC-BY-SA-4.0",
    prior: { cx: 0.48, cy: 0.56, rx: 0.27, ry: 0.34, colorWeight: 0.10 },
  }),
  Object.freeze({
    id: "dog-outdoor",
    label: "Dog Outdoors",
    shortLabel: "Dog coat",
    asset: "assets/dog-outdoor.webp",
    fallbackAsset: "assets/dog-outdoor.jpg",
    alt: "A dog standing on grass outdoors in front of a wire fence",
    width: 1275,
    height: 978,
    creator: "Collins, Tudor Washington, 1898-1970, photographer",
    license: "CC-BY-4.0",
    prior: { cx: 0.50, cy: 0.54, rx: 0.31, ry: 0.33, colorWeight: 0.14 },
  }),
  Object.freeze({
    id: "fashion-sneaker",
    label: "1916 Sneaker",
    shortLabel: "Sneaker",
    asset: "assets/fashion-sneaker.webp",
    fallbackAsset: "assets/fashion-sneaker.jpg",
    alt: "A white vintage 1916 Keds Champion sneaker photographed in side profile",
    width: 960,
    height: 595,
    creator: "Daderot",
    license: "CC0-1.0",
    prior: { cx: 0.50, cy: 0.53, rx: 0.34, ry: 0.26, colorWeight: 0.22 },
  }),
  Object.freeze({
    id: "fruit-still-life",
    label: "Citrus Still Life",
    shortLabel: "Citrus",
    asset: "assets/fruit-still-life.webp",
    fallbackAsset: "assets/fruit-still-life.jpg",
    alt: "Assorted fresh citrus fruits arranged on a light table surface",
    width: 1600,
    height: 1054,
    creator: "Scott Bauer, USDA",
    license: "Public-Domain",
    prior: { cx: 0.50, cy: 0.54, rx: 0.35, ry: 0.32, colorWeight: 0.20 },
  }),
  Object.freeze({
    id: "glass-transparency",
    label: "Translucent Glass",
    shortLabel: "Glass",
    asset: "assets/glass-transparency.webp",
    fallbackAsset: "assets/glass-transparency.jpg",
    alt: "A translucent circular glass object photographed against a soft background",
    width: 1600,
    height: 1071,
    creator: "steven powell",
    license: "CC-BY-2.0",
    prior: { cx: 0.50, cy: 0.50, rx: 0.29, ry: 0.33, colorWeight: 0.14 },
  }),
  Object.freeze({
    id: "portrait-person",
    label: "Studio Portrait",
    shortLabel: "Portrait",
    asset: "assets/portrait-person.webp",
    fallbackAsset: "assets/portrait-person.jpg",
    alt: "Studio portrait of a young woman wearing a striped cardigan reclining on a chair",
    width: 1000,
    height: 722,
    creator: "Jones, W. A.",
    license: "Public-Domain",
    prior: { cx: 0.50, cy: 0.52, rx: 0.30, ry: 0.36, colorWeight: 0.14 },
  }),
]);

export const BACKDROP_PRESETS = Object.freeze([
  Object.freeze({ id: "checker", label: "Transparent", kind: "checker" }),
  Object.freeze({ id: "paper", label: "Warm Paper", kind: "solid", rgb: [249, 248, 244] }),
  Object.freeze({ id: "slate", label: "Dark Slate", kind: "solid", rgb: [26, 25, 23] }),
  Object.freeze({
    id: "indigo",
    label: "Studio Indigo",
    kind: "gradient",
    top: [56, 48, 178],
    bottom: [25, 22, 72],
  }),
  Object.freeze({
    id: "sand",
    label: "Editorial Sand",
    kind: "gradient",
    top: [244, 237, 224],
    bottom: [219, 206, 186],
  }),
  Object.freeze({
    id: "sage",
    label: "Botanical Sage",
    kind: "gradient",
    top: [217, 229, 220],
    bottom: [165, 188, 173],
  }),
  Object.freeze({ id: "alpha", label: "Alpha Matte", kind: "alpha" }),
]);

export function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

export function validateImageDimensions(width, height) {
  const w = Math.floor(Number(width));
  const h = Math.floor(Number(height));
  if (!Number.isFinite(w) || !Number.isFinite(h) || w < 8 || h < 8) {
    throw new RangeError(`Image dimensions must be at least 8×8 (got ${width}×${height}).`);
  }
  if (w > 8192 || h > 8192) {
    throw new RangeError(`Image dimensions exceed 8192px safety ceiling (got ${w}×${h}).`);
  }
  return { width: w, height: h };
}

/** Aspect-preserving resize keeping the longest edge <= maxEdge (minimum 32px). */
export function computeBoundedDims(width, height, maxEdge = DEFAULT_MAX_EDGE) {
  const { width: w, height: h } = validateImageDimensions(width, height);
  const limit = clamp(Math.round(Number(maxEdge) || DEFAULT_MAX_EDGE), 64, MAX_ALLOWED_EDGE);
  const longest = Math.max(w, h);
  if (longest <= limit) return { width: w, height: h, scale: 1 };
  const scale = limit / longest;
  return {
    width: Math.max(32, Math.round(w * scale)),
    height: Math.max(32, Math.round(h * scale)),
    scale,
  };
}

/** Exact right/bottom padding applied by VitMatteImageProcessor (size_divisibility: 32). */
export function computePaddedDims(width, height, divisibility = SIZE_DIVISIBILITY) {
  const div = Math.max(1, Math.floor(Number(divisibility) || SIZE_DIVISIBILITY));
  const padWidth = Math.ceil(width / div) * div;
  const padHeight = Math.ceil(height / div) * div;
  return {
    width,
    height,
    padWidth,
    padHeight,
    padRight: padWidth - width,
    padBottom: padHeight - height,
  };
}

// ── Exact O(W*H) 2D Euclidean Distance Transform (Felzenszwalb & Huttenlocher) ──────────────────
const EDT_INF = 1e12;

function edt1d(f, n, d, v, z) {
  let k = 0;
  v[0] = 0;
  z[0] = -EDT_INF;
  z[1] = EDT_INF;

  for (let q = 1; q < n; q++) {
    let s = ((f[q] + q * q) - (f[v[k]] + v[k] * v[k])) / (2 * q - 2 * v[k]);
    while (s <= z[k]) {
      k -= 1;
      s = ((f[q] + q * q) - (f[v[k]] + v[k] * v[k])) / (2 * q - 2 * v[k]);
    }
    k += 1;
    v[k] = q;
    z[k] = s;
    z[k + 1] = EDT_INF;
  }

  k = 0;
  for (let q = 0; q < n; q++) {
    while (z[k + 1] < q) k += 1;
    const diff = q - v[k];
    d[q] = diff * diff + f[v[k]];
  }
}

/**
 * Compute exact Euclidean distance from every pixel to the nearest pixel where `targetPredicate(mask[i])` is true.
 * Returns a Float32Array of length width * height containing Euclidean distances in pixels.
 */
export function euclideanDistanceToSet(mask, width, height, targetIsTruthy = true) {
  const total = width * height;
  const maxDim = Math.max(width, height);
  const grid = new Float64Array(total);

  let anyTarget = false;
  for (let i = 0; i < total; i++) {
    const isSet = targetIsTruthy ? mask[i] > 0 : mask[i] === 0;
    if (isSet) {
      grid[i] = 0;
      anyTarget = true;
    } else {
      grid[i] = EDT_INF;
    }
  }

  const out = new Float32Array(total);
  if (!anyTarget) {
    out.fill(maxDim * 2);
    return out;
  }

  const f = new Float64Array(maxDim);
  const d = new Float64Array(maxDim);
  const v = new Int32Array(maxDim);
  const z = new Float64Array(maxDim + 1);

  // Transform along columns
  for (let x = 0; x < width; x++) {
    for (let y = 0; y < height; y++) {
      f[y] = grid[y * width + x];
    }
    edt1d(f, height, d, v, z);
    for (let y = 0; y < height; y++) {
      grid[y * width + x] = d[y];
    }
  }

  // Transform along rows
  for (let y = 0; y < height; y++) {
    const rowOff = y * width;
    for (let x = 0; x < width; x++) {
      f[x] = grid[rowOff + x];
    }
    edt1d(f, width, d, v, z);
    for (let x = 0; x < width; x++) {
      out[rowOff + x] = Math.sqrt(Math.max(0, d[x]));
    }
  }

  return out;
}

/**
 * Synthesize a 3-class trimap (0 = Definite BG, 128 = Unknown, 255 = Definite FG) from any soft or
 * binary foreground mask using exact isotropic Euclidean erosion and dilation.
 */
export function generateTrimapFromMask(
  mask,
  width,
  height,
  { threshold = 128, erodeRadius = 10, dilateRadius = 16 } = {},
) {
  const total = width * height;
  const thr = clamp(Math.round(Number(threshold) || 128), 1, 254);
  const er = clamp(Number(erodeRadius) || 0, 0, Math.min(width, height));
  const dr = clamp(Number(dilateRadius) || 0, 0, Math.min(width, height));

  const binary = new Uint8Array(total);
  for (let i = 0; i < total; i++) {
    binary[i] = mask[i] >= thr ? 1 : 0;
  }

  const distToBg = euclideanDistanceToSet(binary, width, height, false);
  const distToFg = euclideanDistanceToSet(binary, width, height, true);

  const trimap = new Uint8Array(total);
  for (let i = 0; i < total; i++) {
    if (binary[i] === 1) {
      trimap[i] = distToBg[i] > er ? TRIMAP_FG : TRIMAP_UNKNOWN;
    } else {
      trimap[i] = distToFg[i] <= dr ? TRIMAP_UNKNOWN : TRIMAP_BG;
    }
  }
  return trimap;
}

/**
 * Build a smart initial trimap for any RGBA image without needing a separate segmentation model:
 * estimates border background color statistics along the image frame, combines color distance from
 * the border with a smooth elliptical subject prior, then applies Euclidean erode/dilate band sizing.
 */
export function generateAutoTrimap(
  rgba,
  width,
  height,
  { bandWidth = 22, prior = null } = {},
) {
  const total = width * height;
  const p = {
    cx: prior?.cx ?? 0.5,
    cy: prior?.cy ?? 0.52,
    rx: prior?.rx ?? 0.31,
    ry: prior?.ry ?? 0.35,
    colorWeight: prior?.colorWeight ?? 0.18,
  };

  // Sample border ring (outer 6% of frame) to estimate background mean RGB and spread.
  const borderX = Math.max(2, Math.round(width * 0.06));
  const borderY = Math.max(2, Math.round(height * 0.06));
  let sr = 0;
  let sg = 0;
  let sb = 0;
  let count = 0;

  for (let y = 0; y < height; y++) {
    const isTopBot = y < borderY || y >= height - borderY;
    for (let x = 0; x < width; x++) {
      if (!isTopBot && x >= borderX && x < width - borderX) continue;
      const o = (y * width + x) * 4;
      sr += rgba[o];
      sg += rgba[o + 1];
      sb += rgba[o + 2];
      count += 1;
    }
  }

  const bgR = count ? sr / count : 240;
  const bgG = count ? sg / count : 240;
  const bgB = count ? sb / count : 240;

  let varSum = 0;
  for (let y = 0; y < height; y++) {
    const isTopBot = y < borderY || y >= height - borderY;
    for (let x = 0; x < width; x++) {
      if (!isTopBot && x >= borderX && x < width - borderX) continue;
      const o = (y * width + x) * 4;
      const dr = rgba[o] - bgR;
      const dg = rgba[o + 1] - bgG;
      const db = rgba[o + 2] - bgB;
      varSum += Math.sqrt(dr * dr + dg * dg + db * db);
    }
  }
  const bgSpread = Math.max(24, count ? varSum / count : 36);

  // Score every pixel for foreground likelihood (smooth spatial prior + border color separation).
  const coarseMask = new Uint8Array(total);
  const cw = clamp(p.colorWeight, 0, 0.85);
  const sw = 1 - cw;

  for (let y = 0; y < height; y++) {
    const ny = (y / height - p.cy) / Math.max(0.08, p.ry);
    const ny2 = ny * ny;
    for (let x = 0; x < width; x++) {
      const nx = (x / width - p.cx) / Math.max(0.08, p.rx);
      const r2 = nx * nx + ny2;
      // Smooth spatial score: ~1 inside ellipse, ~0.5 on boundary, ~0 outside
      const spatial = Math.exp(-0.72 * r2);

      const idx = y * width + x;
      const o = idx * 4;
      const dr = rgba[o] - bgR;
      const dg = rgba[o + 1] - bgG;
      const db = rgba[o + 2] - bgB;
      const dist = Math.sqrt(dr * dr + dg * dg + db * db);
      const colorScore = clamp((dist - bgSpread * 0.55) / (bgSpread * 1.9), 0, 1);

      // Keep the far border strongly background while allowing central subject contours to adapt.
      const edgeFade = r2 > 2.4 ? 0 : 1;
      const score = (sw * spatial + cw * colorScore * Math.min(1, spatial * 1.65)) * edgeFade;
      coarseMask[idx] = score >= 0.42 ? 255 : 0;
    }
  }

  // Fallback: if border contrast was nearly uniform, use the clean central prior ellipse.
  let fgCount = 0;
  for (let i = 0; i < total; i++) {
    if (coarseMask[i] > 0) fgCount += 1;
  }
  if (fgCount < total * 0.04) {
    for (let y = 0; y < height; y++) {
      const ny = (y / height - p.cy) / Math.max(0.08, p.ry);
      for (let x = 0; x < width; x++) {
        const nx = (x / width - p.cx) / Math.max(0.08, p.rx);
        coarseMask[y * width + x] = nx * nx + ny * ny <= 1.0 ? 255 : 0;
      }
    }
  }

  const bw = clamp(Math.round(Number(bandWidth) || 22), 4, 96);
  const erodeRadius = Math.max(2, Math.round(bw * 0.44));
  const dilateRadius = Math.max(2, Math.round(bw * 0.56));
  return generateTrimapFromMask(coarseMask, width, height, {
    threshold: 128,
    erodeRadius,
    dilateRadius,
  });
}

/** Rasterize a smooth capsule brush stroke onto a Uint8Array trimap (0, 128, or 255). */
export function paintTrimapStroke(trimap, width, height, x0, y0, x1, y1, radius, value) {
  const val = value >= 200 ? TRIMAP_FG : value <= 55 ? TRIMAP_BG : TRIMAP_UNKNOWN;
  const r = clamp(Number(radius) || 12, 1, 160);
  const r2 = r * r;

  const minX = Math.max(0, Math.floor(Math.min(x0, x1) - r));
  const maxX = Math.min(width - 1, Math.ceil(Math.max(x0, x1) + r));
  const minY = Math.max(0, Math.floor(Math.min(y0, y1) - r));
  const maxY = Math.min(height - 1, Math.ceil(Math.max(y0, y1) + r));

  const dx = x1 - x0;
  const dy = y1 - y0;
  const len2 = dx * dx + dy * dy;
  let touched = 0;

  for (let y = minY; y <= maxY; y++) {
    const rowOff = y * width;
    for (let x = minX; x <= maxX; x++) {
      let t = 0;
      if (len2 > 1e-6) {
        t = clamp(((x - x0) * dx + (y - y0) * dy) / len2, 0, 1);
      }
      const px = x0 + t * dx;
      const py = y0 + t * dy;
      const ddx = x - px;
      const ddy = y - py;
      if (ddx * ddx + ddy * ddy <= r2) {
        if (trimap[rowOff + x] !== val) {
          trimap[rowOff + x] = val;
          touched += 1;
        }
      }
    }
  }
  return touched;
}

/**
 * Perturb a baseline trimap for empirical robustness & halo/fringe ablation in wild/.
 * Modes: "tight-band" | "wide-band" | "shift-offset" | "bg-leak" | "fg-leak"
 */
export function perturbTrimap(trimap, width, height, mode, strength = 1) {
  const total = width * height;
  const s = clamp(Number(strength) || 1, 0.25, 2.5);
  const out = new Uint8Array(trimap);

  // Extract a binary rough FG center mask from the baseline trimap (FG + inner half of Unknown).
  const fgBin = new Uint8Array(total);
  for (let i = 0; i < total; i++) {
    fgBin[i] = trimap[i] >= 200 ? 1 : 0;
  }

  if (mode === "tight-band") {
    const rough = new Uint8Array(total);
    for (let i = 0; i < total; i++) rough[i] = trimap[i] >= 128 ? 255 : 0;
    return generateTrimapFromMask(rough, width, height, {
      threshold: 128,
      erodeRadius: Math.max(2, Math.round(4 / s)),
      dilateRadius: Math.max(2, Math.round(5 / s)),
    });
  }

  if (mode === "wide-band") {
    const rough = new Uint8Array(total);
    for (let i = 0; i < total; i++) rough[i] = trimap[i] >= 128 ? 255 : 0;
    return generateTrimapFromMask(rough, width, height, {
      threshold: 128,
      erodeRadius: Math.round(18 * s),
      dilateRadius: Math.round(28 * s),
    });
  }

  if (mode === "shift-offset") {
    const shiftX = Math.round(12 * s);
    const shiftY = Math.round(6 * s);
    out.fill(TRIMAP_BG);
    for (let y = 0; y < height; y++) {
      const sy = y - shiftY;
      if (sy < 0 || sy >= height) continue;
      for (let x = 0; x < width; x++) {
        const sx = x - shiftX;
        if (sx < 0 || sx >= width) continue;
        out[y * width + x] = trimap[sy * width + sx];
      }
    }
    return out;
  }

  if (mode === "bg-leak") {
    // Expand Definite FG into half of the Unknown band (simulating sloppy over-painted FG brush -> halo risk).
    const distToFg = euclideanDistanceToSet(fgBin, width, height, true);
    const leakR = Math.max(3, Math.round(10 * s));
    for (let i = 0; i < total; i++) {
      if (trimap[i] === TRIMAP_UNKNOWN && distToFg[i] <= leakR) {
        out[i] = TRIMAP_FG;
      }
    }
    return out;
  }

  if (mode === "fg-leak") {
    // Expand Definite BG inward into the Unknown band (simulating aggressive BG trim -> clipped hair/fur).
    const bgBin = new Uint8Array(total);
    for (let i = 0; i < total; i++) bgBin[i] = trimap[i] <= 55 ? 1 : 0;
    const distToBg = euclideanDistanceToSet(bgBin, width, height, true);
    const leakR = Math.max(3, Math.round(10 * s));
    for (let i = 0; i < total; i++) {
      if (trimap[i] === TRIMAP_UNKNOWN && distToBg[i] <= leakR) {
        out[i] = TRIMAP_BG;
      }
    }
    return out;
  }

  return out;
}

/** Summarize trimap class composition (Definite FG / Unknown / Definite BG). */
export function analyzeTrimap(trimap) {
  const total = trimap.length;
  let fgPixels = 0;
  let unknownPixels = 0;
  let bgPixels = 0;

  for (let i = 0; i < total; i++) {
    const v = trimap[i];
    if (v >= 200) fgPixels += 1;
    else if (v <= 55) bgPixels += 1;
    else unknownPixels += 1;
  }

  const denom = Math.max(1, total);
  return {
    totalPixels: total,
    fgPixels,
    unknownPixels,
    bgPixels,
    fgPct: (fgPixels / denom) * 100,
    unknownPct: (unknownPixels / denom) * 100,
    bgPct: (bgPixels / denom) * 100,
  };
}

/** Tight bounding box of pixels with alpha >= threshold. */
export function computeAlphaBoundingBox(alpha, width, height, threshold = 128) {
  let xmin = width;
  let ymin = height;
  let xmax = -1;
  let ymax = -1;
  let count = 0;

  for (let y = 0; y < height; y++) {
    const rowOff = y * width;
    for (let x = 0; x < width; x++) {
      if (alpha[rowOff + x] >= threshold) {
        if (x < xmin) xmin = x;
        if (x > xmax) xmax = x;
        if (y < ymin) ymin = y;
        if (y > ymax) ymax = y;
        count += 1;
      }
    }
  }

  if (count === 0) {
    return { empty: true, xmin: 0, ymin: 0, xmax: 0, ymax: 0, width: 0, height: 0, area: 0 };
  }
  const bw = xmax - xmin + 1;
  const bh = ymax - ymin + 1;
  return {
    empty: false,
    xmin,
    ymin,
    xmax: xmax + 1,
    ymax: ymax + 1,
    width: bw,
    height: bh,
    area: bw * bh,
  };
}

/** Analyze a predicted 0..255 alpha matte (with optional unknown-band diagnostics from trimap). */
export function analyzeAlphaMatte(alpha, width, height, trimap = null) {
  const total = width * height;
  const hist = new Uint32Array(16);
  let solidFgPixels = 0;
  let softEdgePixels = 0;
  let solidBgPixels = 0;
  let fgBinaryPixels = 0;
  let sumAlpha = 0;
  let minAlpha = 255;
  let maxAlpha = 0;

  let unknownTotal = 0;
  let unknownSoft = 0;
  let unknownSum = 0;

  for (let i = 0; i < total; i++) {
    const a = alpha[i];
    sumAlpha += a;
    if (a < minAlpha) minAlpha = a;
    if (a > maxAlpha) maxAlpha = a;
    if (a >= 245) solidFgPixels += 1;
    else if (a <= 10) solidBgPixels += 1;
    else softEdgePixels += 1;
    if (a >= 128) fgBinaryPixels += 1;
    hist[Math.min(15, a >> 4)] += 1;

    if (trimap && trimap[i] > 55 && trimap[i] < 200) {
      unknownTotal += 1;
      unknownSum += a;
      if (a > 10 && a < 245) unknownSoft += 1;
    }
  }

  const denom = Math.max(1, total);
  return {
    width,
    height,
    totalPixels: total,
    solidFgPixels,
    softEdgePixels,
    solidBgPixels,
    fgBinaryPixels,
    solidFgPct: (solidFgPixels / denom) * 100,
    softEdgePct: (softEdgePixels / denom) * 100,
    solidBgPct: (solidBgPixels / denom) * 100,
    coveragePct: (fgBinaryPixels / denom) * 100,
    meanAlpha: sumAlpha / (denom * 255),
    minAlpha: total ? minAlpha / 255 : 0,
    maxAlpha: total ? maxAlpha / 255 : 0,
    unknownPixels: unknownTotal,
    unknownSoftPixels: unknownSoft,
    unknownSoftPct: unknownTotal ? (unknownSoft / unknownTotal) * 100 : 0,
    unknownMeanAlpha: unknownTotal ? unknownSum / (unknownTotal * 255) : 0,
    hist: Array.from(hist),
    bbox: computeAlphaBoundingBox(alpha, width, height, 128),
  };
}

/** Live 0ms alpha post-calibration (clip window, gamma, optional strict trimap clamping). */
export function calibrateAlphaMatte(
  rawAlpha,
  { lowClip = 0, highClip = 1, gamma = 1, clampToTrimap = false, trimap = null } = {},
) {
  const n = rawAlpha.length;
  const out = new Uint8Array(n);
  const lo = clamp(Number(lowClip) || 0, 0, 0.95);
  const hi = clamp(Number(highClip) ?? 1, lo + 0.02, 1);
  const g = clamp(Number(gamma) || 1, 0.25, 3.0);
  const span = hi - lo;
  const isIdentity = lo === 0 && hi === 1 && Math.abs(g - 1) < 1e-6;

  for (let i = 0; i < n; i++) {
    if (clampToTrimap && trimap) {
      if (trimap[i] >= 200) {
        out[i] = 255;
        continue;
      }
      if (trimap[i] <= 55) {
        out[i] = 0;
        continue;
      }
    }
    if (isIdentity) {
      out[i] = rawAlpha[i];
      continue;
    }
    const v = rawAlpha[i] / 255;
    const norm = clamp((v - lo) / span, 0, 1);
    const curved = Math.pow(norm, g);
    out[i] = Math.round(curved * 255);
  }
  return out;
}

/** Compare two alpha mattes (e.g. perturbed vs clean, or ViTMatte vs Stage 1 ORMBG). */
export function compareAlphaMattes(alphaA, alphaB, trimap = null) {
  const n = Math.min(alphaA.length, alphaB.length);
  let sumAbs = 0;
  let unknownCount = 0;
  let unknownAbs = 0;
  let inter = 0;
  let union = 0;
  let aFg = 0;
  let bFg = 0;
  let fringeDeltaPixels = 0;
  let softA = 0;
  let softB = 0;

  for (let i = 0; i < n; i++) {
    const a = alphaA[i];
    const b = alphaB[i];
    const diff = Math.abs(a - b);
    sumAbs += diff;
    if (diff >= 25) fringeDeltaPixels += 1;
    if (a > 10 && a < 245) softA += 1;
    if (b > 10 && b < 245) softB += 1;

    const fa = a >= 128;
    const fb = b >= 128;
    if (fa) aFg += 1;
    if (fb) bFg += 1;
    if (fa && fb) inter += 1;
    if (fa || fb) union += 1;

    if (trimap && trimap[i] > 55 && trimap[i] < 200) {
      unknownCount += 1;
      unknownAbs += diff;
    }
  }

  const denom = Math.max(1, n);
  const iou = union ? (inter / union) * 100 : 100;
  const dice = aFg + bFg ? ((2 * inter) / (aFg + bFg)) * 100 : 100;

  return {
    totalPixels: n,
    madPct: (sumAbs / (denom * 255)) * 100,
    unknownMadPct: unknownCount ? (unknownAbs / (unknownCount * 255)) * 100 : 0,
    unknownPixels: unknownCount,
    binaryIoUPct: iou,
    dicePct: dice,
    fringeDeltaPixels,
    fringeDeltaPct: (fringeDeltaPixels / denom) * 100,
    softPixelsA: softA,
    softPixelsB: softB,
    softDeltaPixels: softA - softB,
  };
}

/**
 * Composite foreground RGB + predicted alpha over a backdrop preset (with optional edge color
 * decontamination that suppresses dark/bright background spill on semi-transparent hair pixels).
 */
export function compositeAlphaRgba(
  srcRgba,
  alpha,
  width,
  height,
  backdrop = BACKDROP_PRESETS[0],
  { decontaminate = false } = {},
) {
  const total = width * height;
  const out = new Uint8ClampedArray(total * 4);
  const kind = backdrop?.kind || "checker";

  for (let y = 0; y < height; y++) {
    const ty = height > 1 ? y / (height - 1) : 0;
    for (let x = 0; x < width; x++) {
      const i = y * width + x;
      const o = i * 4;
      const a8 = alpha[i];

      if (kind === "alpha") {
        out[o] = a8;
        out[o + 1] = a8;
        out[o + 2] = a8;
        out[o + 3] = 255;
        continue;
      }

      const a = a8 / 255;
      let r = srcRgba[o];
      let g = srcRgba[o + 1];
      let b = srcRgba[o + 2];

      // Mild edge spill suppression on semi-transparent boundary pixels
      if (decontaminate && a > 0.04 && a < 0.92) {
        const boost = 1 + (1 - a) * 0.12;
        r = clamp(r * boost, 0, 255);
        g = clamp(g * boost, 0, 255);
        b = clamp(b * boost, 0, 255);
      }

      if (kind === "transparent") {
        out[o] = Math.round(r);
        out[o + 1] = Math.round(g);
        out[o + 2] = Math.round(b);
        out[o + 3] = a8;
        continue;
      }

      let br = 249;
      let bg = 248;
      let bb = 244;

      if (kind === "checker") {
        const isDark = (((x >> 3) + (y >> 3)) & 1) === 1;
        br = isDark ? 216 : 244;
        bg = isDark ? 213 : 242;
        bb = isDark ? 206 : 237;
      } else if (kind === "solid" && Array.isArray(backdrop.rgb)) {
        [br, bg, bb] = backdrop.rgb;
      } else if (
        kind === "gradient" && Array.isArray(backdrop.top) && Array.isArray(backdrop.bottom)
      ) {
        br = backdrop.top[0] + (backdrop.bottom[0] - backdrop.top[0]) * ty;
        bg = backdrop.top[1] + (backdrop.bottom[1] - backdrop.top[1]) * ty;
        bb = backdrop.top[2] + (backdrop.bottom[2] - backdrop.top[2]) * ty;
      }

      const inv = 1 - a;
      out[o] = Math.round(r * a + br * inv);
      out[o + 1] = Math.round(g * a + bg * inv);
      out[o + 2] = Math.round(b * a + bb * inv);
      out[o + 3] = 255;
    }
  }
  return out;
}

/** OWASP-safe CSV cell escaping (neutralizes spreadsheet formula prefixes = + - @ \t \r). */
export function escapeCsvCell(value) {
  let s = String(value ?? "");
  if (/^[=+\-@\t\r]/.test(s)) {
    s = `'${s}`;
  }
  if (/[",\r\n]/.test(s)) {
    return `"${s.replace(/"/g, '""')}"`;
  }
  return s;
}

export function formatBatchCsv(records) {
  const headers = [
    "id",
    "name",
    "width",
    "height",
    "padded_dims",
    "band_px",
    "infer_ms",
    "fg_pct",
    "soft_edge_pct",
    "unknown_pct",
    "mean_alpha",
    "status",
  ];
  const lines = [headers.join(",")];
  for (const r of records) {
    lines.push(
      [
        r.id,
        r.name,
        r.width ?? "",
        r.height ?? "",
        r.paddedDims ?? "",
        r.bandWidth ?? "",
        r.inferMs ?? "",
        r.solidFgPct != null ? r.solidFgPct.toFixed(2) : "",
        r.softEdgePct != null ? r.softEdgePct.toFixed(2) : "",
        r.unknownPct != null ? r.unknownPct.toFixed(2) : "",
        r.meanAlpha != null ? r.meanAlpha.toFixed(4) : "",
        r.status ?? "",
      ]
        .map(escapeCsvCell)
        .join(","),
    );
  }
  return `${lines.join("\n")}\n`;
}

export function formatBatchJson(records, meta = {}) {
  return JSON.stringify(
    {
      schema: "webai.vitmatte.batch.v1",
      generatedAt: new Date().toISOString(),
      upstreamModel: UPSTREAM_MODEL,
      onnxRepo: ONNX_REPO,
      dtype: DTYPE,
      device: DEVICE,
      sizeMB: SIZE_MB,
      ...meta,
      items: records,
    },
    null,
    2,
  );
}

export function formatComparisonJson(payload) {
  return JSON.stringify(
    {
      schema: "webai.vitmatte.comparison.v1",
      generatedAt: new Date().toISOString(),
      upstreamModel: UPSTREAM_MODEL,
      onnxRepo: ONNX_REPO,
      stage1Model: STAGE1_ORMBG_REPO,
      dtype: DTYPE,
      device: DEVICE,
      ...payload,
    },
    null,
    2,
  );
}
