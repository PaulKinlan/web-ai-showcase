// Pure, dependency-free geometry, preprocessing, colormap, 3D point-cloud unprojection,
// ASCII PLY 1.0, and formula-safe RFC 4180 CSV/JSON utilities for Depth Anything V3 Small.
//
// Upstream: depth-anything/DA3-SMALL (Apache-2.0)
// ONNX:     onnx-community/depth-anything-v3-small
//           onnx/model.onnx (0.64 MB) + onnx/model.onnx_data (104.70 MB) = 105.34 MB fp32
// Runtime:  onnxruntime-web@1.21.0 CPU WASM + externalData
// Contract: pixel_values [B, S, 3, H, W] (H, W multiples of 14, ImageNet mean/std) ->
//           predicted_depth [B, S, H, W], confidence [B, S, H, W],
//           intrinsics [B, S, 3, 3], extrinsics [B, S, 3, 4].

export const UPSTREAM_REPO = "depth-anything/DA3-SMALL";
export const MODEL_REPO = "onnx-community/depth-anything-v3-small";
export const MODEL_GRAPH_FILE = "onnx/model.onnx";
export const MODEL_DATA_FILE = "onnx/model.onnx_data";
export const MODEL_GRAPH_BYTES = 640_691;
export const MODEL_DATA_BYTES = 104_702_464;
export const TOTAL_BYTES = MODEL_GRAPH_BYTES + MODEL_DATA_BYTES;
export const TOTAL_SIZE_MB = 105.3;
export const LICENSE_SPDX = "Apache-2.0";
export const ORT_RUNTIME_VERSION = "onnxruntime-web@1.21.0";

export const PATCH_SIZE = 14;
export const DEFAULT_RES = 280; // 20x20 DINOv2 patches (~615 ms 1-view / ~1,274 ms 2-view CPU WASM)
export const DETAIL_RES = 392; // 28x28 DINOv2 patches (high-detail mode)

export const IMAGENET_MEAN = Object.freeze([0.485, 0.456, 0.406]);
export const IMAGENET_STD = Object.freeze([0.229, 0.224, 0.225]);

// Verified rights-cleared local assets from media/manifest.json (exact alt descriptions & attributions).
export const IMAGE_PRESETS = Object.freeze([
  {
    id: "obj-cat",
    label: "Domestic Cat",
    path: "media/assets/obj-cat.jpg",
    width: 1200,
    height: 1600,
    alt: "A black-and-white domestic cat sitting",
    creator: "Smirkybec",
    license: "CC BY-SA 4.0",
    attribution: "Smirkybec — Female cat sitting down on sofa.jpg — via Wikimedia Commons — CC BY-SA 4.0",
    note: "Close foreground subject vs receding sofa background (high 2.8x depth contrast).",
  },
  {
    id: "city-street",
    label: "Evora Street",
    path: "media/assets/city-street.jpg",
    width: 1063,
    height: 1600,
    alt: "Evora narrow historic pedestrian street receding into architectural depth",
    creator: "Ken & Nyetta",
    license: "CC BY 2.0",
    attribution: "Ken & Nyetta — Evora Street Scene - Apr 2011.jpg — via Wikimedia Commons — CC BY 2.0",
    note: "Deep vanishing-point urban corridor ideal for intrinsics & multi-view stereo yaw.",
  },
  {
    id: "mountain-landscape",
    label: "Pahalgam Valley",
    path: "media/assets/mountain-landscape.jpg",
    width: 1600,
    height: 893,
    alt: "View of the Pahalgam Valley",
    creator: "KennyOMG",
    license: "CC BY-SA 3.0",
    attribution: "KennyOMG — Pahalgam Valley.jpg — via Wikimedia Commons — CC BY-SA 3.0",
    note: "Layered mountains and distant sky highlighting confidence drop-off at horizon.",
  },
  {
    id: "bicycle-object",
    label: "Mountain Bike",
    path: "media/assets/bicycle-object.jpg",
    width: 1600,
    height: 1200,
    alt: "A mountain bike leaning against a wall in the Port of Mainz, Germany.",
    creator: "Ingolfson",
    license: "Public domain",
    attribution: "Ingolfson — Mountain Bike In The Snow.jpg — via Wikimedia Commons — Public domain",
    note: "Thin spokes and frame geometry resting near a textured wall.",
  },
  {
    id: "obj-room",
    label: "Bedroom Interior",
    path: "media/assets/obj-room.jpg",
    width: 1280,
    height: 854,
    alt: "A furnished bedroom interior",
    creator: "Sgerbic",
    license: "CC BY-SA 4.0",
    attribution: "Sgerbic — Winchester Mystery House bedroom with massive headboard.jpg — via Wikimedia Commons — CC BY-SA 4.0",
    note: "Indoor room planes and furniture geometry suited to 3D point-cloud unprojection.",
  },
  {
    id: "dog-outdoor",
    label: "Dog Outdoors",
    path: "media/assets/dog-outdoor.jpg",
    width: 1275,
    height: 978,
    alt: "Portrait of a dog standing on the grass with a wire fence in the background",
    creator: "Collins, Tudor Washington, 1898-1970, photographer",
    license: "CC BY 4.0",
    attribution:
      "Collins, Tudor Washington, 1898-1970, photographer — Portrait of a dog standing on the grass (AM 76499-1).jpg — via Wikimedia Commons — CC BY 4.0",
    note: "Crisp animal silhouette in front of grass and fence (ideal for ORMBG + DA3 cutout).",
  },
  {
    id: "fashion-sneaker",
    label: "1916 Sneaker",
    path: "media/assets/fashion-sneaker.jpg",
    width: 960,
    height: 595,
    alt: "A white 1916 Keds Champion women's sneaker photographed as a museum object",
    creator: "Daderot",
    license: "CC0 1.0",
    attribution: "Daderot — Keds Champion sneaker, woman's, 1916 — via Wikimedia Commons — CC0 1.0",
    note: "Isolated museum product shot suited to background-stripped 3D scanning.",
  },
]);

// Curated 2-view stereo-shift pairs derived cleanly from verified media/manifest.json photographs.
export const STEREO_PAIR_PRESETS = Object.freeze([
  {
    id: "street-yaw",
    label: "Evora Street (Horizontal Pan)",
    presetId: "city-street",
    description: "Left 80% vs Right 80% horizontal pan across Evora street — recovers ~8° camera yaw.",
    viewA: { sx: 0.0, sy: 0.0, sw: 0.8, sh: 1.0, label: "View 0 (Left 80%)" },
    viewB: { sx: 0.2, sy: 0.0, sw: 0.8, sh: 1.0, label: "View 1 (Right 80%)" },
  },
  {
    id: "room-pan",
    label: "Bedroom Interior (Indoor Pan)",
    presetId: "obj-room",
    description: "Left 78% vs Right 78% view across the furnished bedroom for indoor frustum alignment.",
    viewA: { sx: 0.0, sy: 0.0, sw: 0.78, sh: 1.0, label: "View 0 (Left 78%)" },
    viewB: { sx: 0.22, sy: 0.0, sw: 0.78, sh: 1.0, label: "View 1 (Right 78%)" },
  },
  {
    id: "valley-pan",
    label: "Pahalgam Valley (Wide Panorama)",
    presetId: "mountain-landscape",
    description: "Left 75% vs Right 75% sweep across the valley to test wide-angle pose & horizon confidence.",
    viewA: { sx: 0.0, sy: 0.0, sw: 0.75, sh: 1.0, label: "View 0 (Left 75%)" },
    viewB: { sx: 0.25, sy: 0.0, sw: 0.75, sh: 1.0, label: "View 1 (Right 75%)" },
  },
  {
    id: "bike-pan",
    label: "Mountain Bike (Near-Field Shift)",
    presetId: "bicycle-object",
    description: "Left 80% vs Right 80% shift across the leaning bike and wall.",
    viewA: { sx: 0.0, sy: 0.0, sw: 0.8, sh: 1.0, label: "View 0 (Left 80%)" },
    viewB: { sx: 0.2, sy: 0.0, sw: 0.8, sh: 1.0, label: "View 1 (Right 80%)" },
  },
]);

export function getPresetById(id) {
  return IMAGE_PRESETS.find((p) => p.id === id) || IMAGE_PRESETS[0];
}

export function getStereoPairById(id) {
  return STEREO_PAIR_PRESETS.find((p) => p.id === id) || STEREO_PAIR_PRESETS[0];
}

export function clampNumber(value, min, max) {
  if (!Number.isFinite(value)) return min;
  if (value < min) return min;
  if (value > max) return max;
  return value;
}

/** Validate decoded image dimensions (strictly rejects 0x0 or non-finite images). */
export function validateImageDimensions(width, height) {
  const w = Number(width);
  const h = Number(height);
  if (!Number.isFinite(w) || !Number.isFinite(h) || w < 1 || h < 1) {
    throw new Error(`Invalid image dimensions (${width}×${height}); expected positive non-zero size.`);
  }
  return { width: Math.round(w), height: Math.round(h) };
}

/** Snap a target pixel dimension to an exact DINOv2 patch multiple (14 px). */
export function roundToPatchMultiple(value, patchSize = PATCH_SIZE, min = 140, max = 518) {
  const clamped = clampNumber(Number(value) || DEFAULT_RES, min, max);
  const rounded = Math.round(clamped / patchSize) * patchSize;
  return Math.max(min, Math.min(max, rounded));
}

/**
 * Compute exact multiple-of-14 model input dimensions.
 * By default returns square [baseSize x baseSize] (matching the live-verified 280x280 / 392x392
 * DA3 contract), or aspect-preserving multiples of 14 when preserveAspect is true.
 */
export function computeTargetGrid(srcWidth, srcHeight, baseSize = DEFAULT_RES, { preserveAspect = false } = {}) {
  const { width: sw, height: sh } = validateImageDimensions(srcWidth, srcHeight);
  const target = roundToPatchMultiple(baseSize, PATCH_SIZE, 140, 518);
  if (!preserveAspect) {
    return { width: target, height: target };
  }
  const scale = target / Math.max(sw, sh);
  return {
    width: roundToPatchMultiple(sw * scale, PATCH_SIZE, 140, 518),
    height: roundToPatchMultiple(sh * scale, PATCH_SIZE, 140, 518),
  };
}

/**
 * Convert S RGBA views (each width x height, opaque-flattened) into DA3's 5D float32 NCHW tensor
 * pixel_values [1, S, 3, H, W] using ImageNet mean/std normalization.
 */
export function preprocessRgbaViewsTo5D(views, width, height) {
  if (!Array.isArray(views) || views.length === 0) {
    throw new Error("At least one RGBA view is required for Depth Anything V3 preprocessing.");
  }
  const { width: w, height: h } = validateImageDimensions(width, height);
  if (w % PATCH_SIZE !== 0 || h % PATCH_SIZE !== 0) {
    throw new Error(`Depth Anything V3 input (${w}×${h}) must be an exact multiple of ${PATCH_SIZE}.`);
  }

  const numViews = views.length;
  const hw = w * h;
  const expectedRgba = hw * 4;
  const data = new Float32Array(numViews * 3 * hw);

  const [m0, m1, m2] = IMAGENET_MEAN;
  const [s0, s1, s2] = IMAGENET_STD;
  const inv255 = 1 / 255;

  for (let s = 0; s < numViews; s++) {
    const view = views[s];
    const rgba = view?.rgba ?? view;
    if (!rgba || rgba.length < expectedRgba) {
      throw new Error(`View ${s} RGBA buffer length (${rgba?.length ?? 0}) is smaller than ${expectedRgba}.`);
    }
    const baseR = s * 3 * hw;
    const baseG = baseR + hw;
    const baseB = baseG + hw;
    for (let p = 0; p < hw; p++) {
      const o = p * 4;
      data[baseR + p] = (rgba[o] * inv255 - m0) / s0;
      data[baseG + p] = (rgba[o + 1] * inv255 - m1) / s1;
      data[baseB + p] = (rgba[o + 2] * inv255 - m2) / s2;
    }
  }

  return {
    data,
    dims: [1, numViews, 3, h, w],
    numViews,
    width: w,
    height: h,
  };
}

/** Compute distribution quantiles and NaN count for a 2D float32 depth or confidence field. */
export function computeFieldStats(values) {
  if (!values || values.length === 0) {
    throw new Error("Cannot compute stats on an empty field.");
  }
  let min = Infinity;
  let max = -Infinity;
  let sum = 0;
  let finiteCount = 0;
  let nanCount = 0;

  // Reservoir / stride sample for fast quantile estimation (<= 8,192 samples).
  const step = Math.max(1, Math.floor(values.length / 8192));
  const sample = [];

  for (let i = 0; i < values.length; i++) {
    const v = values[i];
    if (!Number.isFinite(v)) {
      nanCount++;
      continue;
    }
    if (v < min) min = v;
    if (v > max) max = v;
    sum += v;
    finiteCount++;
    if (i % step === 0) sample.push(v);
  }

  if (finiteCount === 0) {
    return {
      min: 0,
      max: 0,
      mean: 0,
      p02: 0,
      p05: 0,
      p50: 0,
      p95: 0,
      p98: 0,
      finiteCount: 0,
      nanCount,
      contrastRatio: 1,
    };
  }

  sample.sort((a, b) => a - b);
  const q = (p) => sample[Math.min(sample.length - 1, Math.max(0, Math.floor(p * (sample.length - 1))))];
  const p02 = q(0.02);
  const p05 = q(0.05);
  const p50 = q(0.5);
  const p95 = q(0.95);
  const p98 = q(0.98);
  const contrastRatio = p05 > 1e-5 ? p95 / p05 : max / Math.max(min, 1e-5);

  return {
    min,
    max,
    mean: sum / finiteCount,
    p02,
    p05,
    p50,
    p95,
    p98,
    finiteCount,
    nanCount,
    contrastRatio,
  };
}

// Piece-wise linear RGB LUT stops (pure numeric tuples — zero raw hex strings).
const PALETTE_STOPS = {
  turbo: [
    [0.0, 48, 18, 59],
    [0.15, 65, 69, 171],
    [0.3, 42, 138, 224],
    [0.45, 29, 202, 185],
    [0.6, 122, 238, 108],
    [0.75, 232, 211, 56],
    [0.88, 250, 126, 33],
    [1.0, 166, 20, 22],
  ],
  magma: [
    [0.0, 4, 4, 15],
    [0.25, 59, 15, 112],
    [0.5, 140, 41, 129],
    [0.75, 222, 73, 104],
    [0.9, 254, 159, 109],
    [1.0, 252, 253, 191],
  ],
  viridis: [
    [0.0, 68, 1, 84],
    [0.25, 59, 82, 139],
    [0.5, 33, 145, 140],
    [0.75, 94, 201, 98],
    [1.0, 253, 231, 37],
  ],
  grayscale: [
    [0.0, 14, 14, 18],
    [1.0, 246, 246, 248],
  ],
  confidence: [
    [0.0, 44, 17, 56],
    [0.3, 134, 38, 92],
    [0.55, 214, 96, 77],
    [0.78, 240, 178, 72],
    [1.0, 74, 214, 168],
  ],
};

const LUT_CACHE = new Map();

export function getColormapLut(name = "turbo") {
  const key = PALETTE_STOPS[name] ? name : "turbo";
  if (LUT_CACHE.has(key)) return LUT_CACHE.get(key);
  const stops = PALETTE_STOPS[key];
  const lut = new Uint8Array(256 * 3);
  for (let i = 0; i < 256; i++) {
    const t = i / 255;
    let s0 = stops[0];
    let s1 = stops[stops.length - 1];
    for (let k = 0; k < stops.length - 1; k++) {
      if (t >= stops[k][0] && t <= stops[k + 1][0]) {
        s0 = stops[k];
        s1 = stops[k + 1];
        break;
      }
    }
    const span = Math.max(1e-6, s1[0] - s0[0]);
    const u = clampNumber((t - s0[0]) / span, 0, 1);
    lut[i * 3] = Math.round(s0[1] + (s1[1] - s0[1]) * u);
    lut[i * 3 + 1] = Math.round(s0[2] + (s1[2] - s0[2]) * u);
    lut[i * 3 + 2] = Math.round(s0[3] + (s1[3] - s0[3]) * u);
  }
  LUT_CACHE.set(key, lut);
  return lut;
}

/**
 * Project a 2D depth map to RGBA pixels.
 * In Depth Anything V3, smaller predicted_depth values are CLOSER to the camera.
 * invert=true (default) maps closer surfaces to the warm/bright end of the palette.
 */
export function depthToColormapRgba(
  depth,
  width,
  height,
  { palette = "turbo", invert = true, minVal = null, maxVal = null } = {},
) {
  const { width: w, height: h } = validateImageDimensions(width, height);
  const total = w * h;
  const stats = minVal == null || maxVal == null ? computeFieldStats(depth.subarray(0, total)) : null;
  const lo = minVal != null ? minVal : stats.p02;
  const hi = maxVal != null ? maxVal : stats.p98;
  const span = hi - lo > 1e-6 ? hi - lo : 1;
  const lut = getColormapLut(palette);
  const rgba = new Uint8ClampedArray(total * 4);

  for (let i = 0; i < total; i++) {
    const v = depth[i];
    const norm = Number.isFinite(v) ? clampNumber((v - lo) / span, 0, 1) : 0;
    const t = invert ? 1 - norm : norm;
    const idx = Math.round(t * 255) * 3;
    const o = i * 4;
    rgba[o] = lut[idx];
    rgba[o + 1] = lut[idx + 1];
    rgba[o + 2] = lut[idx + 2];
    rgba[o + 3] = 255;
  }
  return rgba;
}

/** Project a 2D per-pixel confidence map to RGBA pixels (low certainty -> dark plum, high -> emerald). */
export function confidenceToColormapRgba(confidence, width, height, { minVal = null, maxVal = null } = {}) {
  return depthToColormapRgba(confidence, width, height, {
    palette: "confidence",
    invert: false,
    minVal,
    maxVal,
  });
}

/**
 * Extract focal lengths, principal point, horizontal/vertical FoV, and 35mm full-frame equivalent
 * from a 3x3 camera intrinsics matrix K (row-major 9 floats).
 */
export function extractIntrinsicsInfo(K9, width, height) {
  if (!K9 || K9.length < 9) {
    throw new Error("Intrinsics matrix must contain at least 9 numeric entries.");
  }
  const { width: w, height: h } = validateImageDimensions(width, height);
  const fx = Number(K9[0]);
  const fy = Number(K9[4]);
  const cx = Number(K9[2]);
  const cy = Number(K9[5]);
  const safeFx = Math.max(Math.abs(fx), 1e-4);
  const safeFy = Math.max(Math.abs(fy), 1e-4);

  const hfovDeg = (2 * Math.atan(w / (2 * safeFx)) * 180) / Math.PI;
  const vfovDeg = (2 * Math.atan(h / (2 * safeFy)) * 180) / Math.PI;
  const focal35mmEq = (36 * safeFx) / w;

  return {
    fx,
    fy,
    cx,
    cy,
    width: w,
    height: h,
    hfovDeg,
    vfovDeg,
    focal35mmEq,
    aspectRatio: safeFx / safeFy,
    matrix: [
      [Number(K9[0]), Number(K9[1]), Number(K9[2])],
      [Number(K9[3]), Number(K9[4]), Number(K9[5])],
      [Number(K9[6]), Number(K9[7]), Number(K9[8])],
    ],
  };
}

/**
 * Decompose a 3x4 world-to-camera extrinsics matrix [R | t] (12 row-major floats) into
 * Euler angles (yaw/pitch/roll in degrees), geodesic rotation angle, translation vector, and
 * camera center in world coordinates C = -R^T * t.
 */
export function extractExtrinsicsPose(ext12) {
  if (!ext12 || ext12.length < 12) {
    throw new Error("Extrinsics matrix must contain at least 12 numeric entries.");
  }
  const r00 = Number(ext12[0]);
  const r01 = Number(ext12[1]);
  const r02 = Number(ext12[2]);
  const tx = Number(ext12[3]);
  const r10 = Number(ext12[4]);
  const r11 = Number(ext12[5]);
  const r12 = Number(ext12[6]);
  const ty = Number(ext12[7]);
  const r20 = Number(ext12[8]);
  const r21 = Number(ext12[9]);
  const r22 = Number(ext12[10]);
  const tz = Number(ext12[11]);

  const radToDeg = 180 / Math.PI;
  const trace = r00 + r11 + r22;
  const cosAngle = clampNumber((trace - 1) * 0.5, -1, 1);
  const rotationAngleDeg = Math.acos(cosAngle) * radToDeg;

  // OpenCV camera convention (X right, Y down, Z forward) under R = R_z(roll) * R_y(-yaw) * R_x(-pitch):
  // r20 = sin(yaw), r21 = -cos(yaw)*sin(pitch), r22 = cos(yaw)*cos(pitch), r10 = sin(roll)*cos(yaw).
  const yawDeg = Math.atan2(r20, Math.hypot(r00, r10)) * radToDeg;
  const pitchDeg = Math.atan2(-r21, r22) * radToDeg;
  const rollDeg = Math.atan2(r10, r00) * radToDeg;

  // World-space optical center C = -R^T * t
  const cx = -(r00 * tx + r10 * ty + r20 * tz);
  const cy = -(r01 * tx + r11 * ty + r21 * tz);
  const cz = -(r02 * tx + r12 * ty + r22 * tz);

  const translationNorm = Math.hypot(tx, ty, tz);

  return {
    yawDeg,
    pitchDeg,
    rollDeg,
    rotationAngleDeg,
    translation: [tx, ty, tz],
    translationNorm,
    cameraCenter: [cx, cy, cz],
    matrix: [
      [r00, r01, r02, tx],
      [r10, r11, r12, ty],
      [r20, r21, r22, tz],
    ],
  };
}

/**
 * Compute relative camera pose from view 0 [R0 | t0] to view 1 [R1 | t1]:
 *   R_rel = R1 * R0^T,  t_rel = t1 - R_rel * t0,  deltaCenter = C1 - C0.
 */
export function computeRelativePose(ext0, ext1) {
  const p0 = extractExtrinsicsPose(ext0);
  const p1 = extractExtrinsicsPose(ext1);
  const R0 = p0.matrix;
  const R1 = p1.matrix;

  // R_rel[i][j] = sum_k R1[i][k] * R0[j][k]
  const rel12 = new Float32Array(12);
  for (let i = 0; i < 3; i++) {
    let r0t = 0;
    for (let j = 0; j < 3; j++) {
      const val = R1[i][0] * R0[j][0] + R1[i][1] * R0[j][1] + R1[i][2] * R0[j][2];
      rel12[i * 4 + j] = val;
      r0t += val * R0[j][3];
    }
    rel12[i * 4 + 3] = R1[i][3] - r0t;
  }

  const rel = extractExtrinsicsPose(rel12);
  const deltaCenter = [
    p1.cameraCenter[0] - p0.cameraCenter[0],
    p1.cameraCenter[1] - p0.cameraCenter[1],
    p1.cameraCenter[2] - p0.cameraCenter[2],
  ];
  const baseline = Math.hypot(deltaCenter[0], deltaCenter[1], deltaCenter[2]);

  return {
    ...rel,
    deltaCenter,
    baseline,
    view0: p0,
    view1: p1,
  };
}

/**
 * Unproject a 2D depth map + RGB image + intrinsics (+ optional world-to-camera extrinsics &
 * foreground alpha mask) into a 3D point cloud in shared world coordinates.
 * Filters out pixels below minConfidence or minAlpha (for ORMBG foreground isolation).
 */
export function unprojectDepthToPointCloud({
  depth,
  confidence = null,
  rgba,
  width,
  height,
  intrinsics,
  extrinsics = null,
  maskAlpha = null,
  minConfidence = 0,
  minAlpha = 0,
  stride = 2,
  maxDepth = Infinity,
  viewIndex = 0,
}) {
  const { width: w, height: h } = validateImageDimensions(width, height);
  const step = Math.max(1, Math.round(Number(stride) || 2));
  const K = extractIntrinsicsInfo(intrinsics, w, h);
  const invFx = 1 / Math.max(Math.abs(K.fx), 1e-4);
  const invFy = 1 / Math.max(Math.abs(K.fy), 1e-4);

  let hasExt = false;
  let r00 = 1, r01 = 0, r02 = 0, tx = 0;
  let r10 = 0, r11 = 1, r12 = 0, ty = 0;
  let r20 = 0, r21 = 0, r22 = 1, tz = 0;
  if (extrinsics && extrinsics.length >= 12) {
    hasExt = true;
    r00 = Number(extrinsics[0]); r01 = Number(extrinsics[1]); r02 = Number(extrinsics[2]); tx = Number(extrinsics[3]);
    r10 = Number(extrinsics[4]); r11 = Number(extrinsics[5]); r12 = Number(extrinsics[6]); ty = Number(extrinsics[7]);
    r20 = Number(extrinsics[8]); r21 = Number(extrinsics[9]); r22 = Number(extrinsics[10]); tz = Number(extrinsics[11]);
  }

  const maxSlots = Math.ceil(w / step) * Math.ceil(h / step);
  const posBuf = new Float32Array(maxSlots * 3);
  const colBuf = new Uint8Array(maxSlots * 3);
  const confBuf = new Float32Array(maxSlots);
  const depBuf = new Float32Array(maxSlots);
  const viewBuf = new Uint8Array(maxSlots);

  let count = 0;
  let totalSampled = 0;
  let droppedByConfidence = 0;
  let droppedByMask = 0;
  let droppedByDepth = 0;

  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;

  for (let v = 0; v < h; v += step) {
    const rowOff = v * w;
    for (let u = 0; u < w; u += step) {
      totalSampled++;
      const idx = rowOff + u;
      const z = depth[idx];
      if (!Number.isFinite(z) || z <= 1e-4 || z > maxDepth) {
        droppedByDepth++;
        continue;
      }
      if (maskAlpha && maskAlpha[idx] < minAlpha) {
        droppedByMask++;
        continue;
      }
      const conf = confidence ? confidence[idx] : 1;
      if (confidence && (!Number.isFinite(conf) || conf < minConfidence)) {
        droppedByConfidence++;
        continue;
      }

      // Camera-space 3D point (OpenCV convention: X right, Y down, Z forward)
      const xc = (u - K.cx) * z * invFx;
      const yc = (v - K.cy) * z * invFy;
      const zc = z;

      let wx = xc;
      let wy = yc;
      let wz = zc;
      if (hasExt) {
        // p_world = R^T * (p_cam - t)
        const dx = xc - tx;
        const dy = yc - ty;
        const dz = zc - tz;
        wx = r00 * dx + r10 * dy + r20 * dz;
        wy = r01 * dx + r11 * dy + r21 * dz;
        wz = r02 * dx + r12 * dy + r22 * dz;
      }

      const o3 = count * 3;
      posBuf[o3] = wx;
      posBuf[o3 + 1] = wy;
      posBuf[o3 + 2] = wz;

      const ro = idx * 4;
      colBuf[o3] = rgba ? rgba[ro] : 200;
      colBuf[o3 + 1] = rgba ? rgba[ro + 1] : 200;
      colBuf[o3 + 2] = rgba ? rgba[ro + 2] : 200;

      confBuf[count] = conf;
      depBuf[count] = z;
      viewBuf[count] = viewIndex;

      if (wx < minX) minX = wx;
      if (wy < minY) minY = wy;
      if (wz < minZ) minZ = wz;
      if (wx > maxX) maxX = wx;
      if (wy > maxY) maxY = wy;
      if (wz > maxZ) maxZ = wz;
      count++;
    }
  }

  const bounds = count > 0
    ? {
        min: [minX, minY, minZ],
        max: [maxX, maxY, maxZ],
        center: [(minX + maxX) * 0.5, (minY + maxY) * 0.5, (minZ + maxZ) * 0.5],
        radius: Math.max(0.15, Math.hypot(maxX - minX, maxY - minY, maxZ - minZ) * 0.5),
      }
    : {
        min: [0, 0, 0],
        max: [0, 0, 0],
        center: [0, 0, 1],
        radius: 1,
      };

  return {
    positions: posBuf.subarray(0, count * 3),
    colors: colBuf.subarray(0, count * 3),
    confidences: confBuf.subarray(0, count),
    depths: depBuf.subarray(0, count),
    viewIndices: viewBuf.subarray(0, count),
    count,
    totalSampled,
    droppedByConfidence,
    droppedByMask,
    droppedByDepth,
    bounds,
  };
}

/** Merge multiple per-view point clouds into a single unified world-space buffer. */
export function mergePointClouds(clouds) {
  const valid = (clouds || []).filter((c) => c && c.count > 0);
  const totalCount = valid.reduce((acc, c) => acc + c.count, 0);
  const positions = new Float32Array(totalCount * 3);
  const colors = new Uint8Array(totalCount * 3);
  const confidences = new Float32Array(totalCount);
  const depths = new Float32Array(totalCount);
  const viewIndices = new Uint8Array(totalCount);

  let offset = 0;
  let totalSampled = 0;
  let droppedByConfidence = 0;
  let droppedByMask = 0;
  let droppedByDepth = 0;
  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;

  for (const c of valid) {
    positions.set(c.positions, offset * 3);
    colors.set(c.colors, offset * 3);
    confidences.set(c.confidences, offset);
    depths.set(c.depths, offset);
    viewIndices.set(c.viewIndices, offset);
    offset += c.count;
    totalSampled += c.totalSampled || 0;
    droppedByConfidence += c.droppedByConfidence || 0;
    droppedByMask += c.droppedByMask || 0;
    droppedByDepth += c.droppedByDepth || 0;
    if (c.bounds.min[0] < minX) minX = c.bounds.min[0];
    if (c.bounds.min[1] < minY) minY = c.bounds.min[1];
    if (c.bounds.min[2] < minZ) minZ = c.bounds.min[2];
    if (c.bounds.max[0] > maxX) maxX = c.bounds.max[0];
    if (c.bounds.max[1] > maxY) maxY = c.bounds.max[1];
    if (c.bounds.max[2] > maxZ) maxZ = c.bounds.max[2];
  }

  const bounds = totalCount > 0
    ? {
        min: [minX, minY, minZ],
        max: [maxX, maxY, maxZ],
        center: [(minX + maxX) * 0.5, (minY + maxY) * 0.5, (minZ + maxZ) * 0.5],
        radius: Math.max(0.15, Math.hypot(maxX - minX, maxY - minY, maxZ - minZ) * 0.5),
      }
    : {
        min: [0, 0, 0],
        max: [0, 0, 0],
        center: [0, 0, 1],
        radius: 1,
      };

  return {
    positions,
    colors,
    confidences,
    depths,
    viewIndices,
    count: totalCount,
    totalSampled,
    droppedByConfidence,
    droppedByMask,
    droppedByDepth,
    bounds,
  };
}

/**
 * Build a 3D wireframe camera frustum in world coordinates from intrinsics K and extrinsics [R | t].
 */
export function buildCameraFrustumSegments(intrinsics, extrinsics, width, height, scale = 0.28) {
  const K = extractIntrinsicsInfo(intrinsics, width, height);
  const invFx = 1 / Math.max(Math.abs(K.fx), 1e-4);
  const invFy = 1 / Math.max(Math.abs(K.fy), 1e-4);

  const ext = extrinsics && extrinsics.length >= 12
    ? extrinsics
    : [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0];

  const r00 = Number(ext[0]), r01 = Number(ext[1]), r02 = Number(ext[2]), tx = Number(ext[3]);
  const r10 = Number(ext[4]), r11 = Number(ext[5]), r12 = Number(ext[6]), ty = Number(ext[7]);
  const r20 = Number(ext[8]), r21 = Number(ext[9]), r22 = Number(ext[10]), tz = Number(ext[11]);

  const camToWorld = (xc, yc, zc) => {
    const dx = xc - tx;
    const dy = yc - ty;
    const dz = zc - tz;
    return [
      r00 * dx + r10 * dy + r20 * dz,
      r01 * dx + r11 * dy + r21 * dz,
      r02 * dx + r12 * dy + r22 * dz,
    ];
  };

  const origin = camToWorld(0, 0, 0);
  const cornersCam = [
    [(0 - K.cx) * scale * invFx, (0 - K.cy) * scale * invFy, scale], // top-left
    [(width - K.cx) * scale * invFx, (0 - K.cy) * scale * invFy, scale], // top-right
    [(width - K.cx) * scale * invFx, (height - K.cy) * scale * invFy, scale], // bottom-right
    [(0 - K.cx) * scale * invFx, (height - K.cy) * scale * invFy, scale], // bottom-left
  ];
  const corners = cornersCam.map(([x, y, z]) => camToWorld(x, y, z));

  const edges = [
    [origin, corners[0]],
    [origin, corners[1]],
    [origin, corners[2]],
    [origin, corners[3]],
    [corners[0], corners[1]],
    [corners[1], corners[2]],
    [corners[2], corners[3]],
    [corners[3], corners[0]],
  ];

  return { origin, corners, edges };
}

/**
 * Export a 3D point cloud to valid ASCII PLY 1.0 (openable in Blender, MeshLab, CloudCompare).
 * Converts OpenCV camera axes (Y down, Z forward) to standard right-handed Y-up (x, -y, -z).
 */
export function formatPointCloudPly(cloud, { comment = "" } = {}) {
  const count = cloud?.count || 0;
  const safeComment = String(comment || "Generated locally by Depth Anything V3 Small (Apache-2.0)")
    .replace(/[\r\n]+/g, " ")
    .trim();
  const lines = [
    "ply",
    "format ascii 1.0",
    `comment ${safeComment}`,
    `comment model ${MODEL_REPO} (upstream ${UPSTREAM_REPO}, ${LICENSE_SPDX})`,
    "comment coordinates right-handed Y-up (x, -y_cam, -z_cam)",
    `element vertex ${count}`,
    "property float x",
    "property float y",
    "property float z",
    "property uchar red",
    "property uchar green",
    "property uchar blue",
    "end_header",
  ];

  const pos = cloud?.positions;
  const col = cloud?.colors;
  for (let i = 0; i < count; i++) {
    const o = i * 3;
    const x = pos[o];
    const y = -pos[o + 1];
    const z = -pos[o + 2];
    lines.push(
      `${x.toFixed(5)} ${y.toFixed(5)} ${z.toFixed(5)} ${col[o]} ${col[o + 1]} ${col[o + 2]}`,
    );
  }
  return `${lines.join("\n")}\n`;
}

/**
 * Formula-safe RFC 4180 CSV cell escaping (OWASP CSV injection defense).
 * Neutralizes leading =, +, -, @ (even after spaces/tabs/newlines) and leading control chars.
 */
export function escapeCsvCell(value) {
  let str = value == null ? "" : String(value);
  if (/^[\t\r\n ]*[=+\-@]|^[\t\r\n]/.test(str)) {
    str = `'${str}`;
  }
  if (/[",\r\n]/.test(str)) {
    return `"${str.replace(/"/g, '""')}"`;
  }
  return str;
}

/** Format 3D point-cloud and camera-geometry telemetry as formula-safe RFC 4180 CSV. */
export function formatGeometryCsv(cloud, { sceneLabel = "scene", maxRows = 2000 } = {}) {
  const header = ["point_index", "scene", "view", "x", "y_up", "z_back", "depth", "confidence", "r", "g", "b"];
  const rows = [header.join(",")];
  const count = cloud?.count || 0;
  const step = count > maxRows ? Math.ceil(count / maxRows) : 1;
  for (let i = 0; i < count; i += step) {
    const o = i * 3;
    rows.push(
      [
        i,
        escapeCsvCell(sceneLabel),
        cloud.viewIndices ? cloud.viewIndices[i] : 0,
        cloud.positions[o].toFixed(5),
        (-cloud.positions[o + 1]).toFixed(5),
        (-cloud.positions[o + 2]).toFixed(5),
        cloud.depths ? cloud.depths[i].toFixed(5) : "",
        cloud.confidences ? cloud.confidences[i].toFixed(5) : "",
        cloud.colors[o],
        cloud.colors[o + 1],
        cloud.colors[o + 2],
      ].join(","),
    );
  }
  return `${rows.join("\r\n")}\r\n`;
}

/** Format structured Depth Anything V3 telemetry & camera geometry JSON export. */
export function formatGeometryJson(payload = {}) {
  return JSON.stringify(
    {
      upstreamModel: UPSTREAM_REPO,
      model: "onnx-community/depth-anything-v3-small",
      onnxRepo: MODEL_REPO,
      license: LICENSE_SPDX,
      runtime: ORT_RUNTIME_VERSION,
      dtype: "fp32",
      sizeMB: TOTAL_SIZE_MB,
      exportedAt: new Date().toISOString(),
      ...payload,
    },
    null,
    2,
  );
}

/** Resample an alpha matte (srcW x srcH Uint8Array) to targetW x targetH using bilinear sampling. */
export function resampleAlphaMask(alpha, srcW, srcH, targetW, targetH) {
  validateImageDimensions(srcW, srcH);
  validateImageDimensions(targetW, targetH);
  const out = new Uint8Array(targetW * targetH);
  if (srcW === targetW && srcH === targetH && alpha.length >= out.length) {
    out.set(alpha.subarray(0, out.length));
    return out;
  }
  const scaleX = srcW / targetW;
  const scaleY = srcH / targetH;
  for (let y = 0; y < targetH; y++) {
    const sy = clampNumber((y + 0.5) * scaleY - 0.5, 0, srcH - 1);
    const y0 = Math.floor(sy);
    const y1 = Math.min(srcH - 1, y0 + 1);
    const fy = sy - y0;
    const row0 = y0 * srcW;
    const row1 = y1 * srcW;
    for (let x = 0; x < targetW; x++) {
      const sx = clampNumber((x + 0.5) * scaleX - 0.5, 0, srcW - 1);
      const x0 = Math.floor(sx);
      const x1 = Math.min(srcW - 1, x0 + 1);
      const fx = sx - x0;
      const a00 = alpha[row0 + x0];
      const a10 = alpha[row0 + x1];
      const a01 = alpha[row1 + x0];
      const a11 = alpha[row1 + x1];
      const top = a00 + (a10 - a00) * fx;
      const bot = a01 + (a11 - a01) * fx;
      out[y * targetW + x] = Math.round(top + (bot - top) * fy);
    }
  }
  return out;
}
