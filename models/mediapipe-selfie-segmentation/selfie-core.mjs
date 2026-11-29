// MediaPipe Selfie Segmentation — pure, browser-free, deterministic core logic, preset catalog,
// continuous alpha matte math, bilinear upsampling, threshold sweeps, IoU/Dice metrics,
// perturbation specs, YuNet face-vs-matte fusion, and OWASP formula-safe exports.
//
// Upstream & ONNX repo: onnx-community/mediapipe_selfie_segmentation (Apache-2.0)
// Architecture:         MobileNetV3-Small encoder + lightweight segmentation decoder
// Input:                pixel_values [1, 3, 256, 256] float32 RGB in [0..1] (rescale 1/255, no mean/std)
// Output:               alphas [1, 1, 256, 256] float32 continuous foreground probability in [0..1]
// Quantizations (HF):   q8 (onnx/model_quantized.onnx, 224,004 B = 0.22 MB)
//                       fp16 (onnx/model_fp16.onnx, 251,097 B = 0.25 MB)
//                       fp32 (onnx/model.onnx, 462,352 B = 0.46 MB)

export const SLUG = "mediapipe-selfie-segmentation";
export const UPSTREAM_MODEL = "onnx-community/mediapipe_selfie_segmentation";
export const ONNX_REPO = "onnx-community/mediapipe_selfie_segmentation";
export const ONNX_FILE_Q8 = "onnx/model_quantized.onnx";
export const ONNX_FILE_FP32 = "onnx/model.onnx";
export const ONNX_FILE_FP16 = "onnx/model_fp16.onnx";
export const TASK = "image-segmentation";
export const MODALITY = "vision";
export const FAMILY = "mediapipe-selfie-segmentation";
export const ARCHITECTURE =
  "MobileNetV3-Small Selfie Segmentation (256x256 input, continuous [1, 1, 256, 256] float32 alpha matte)";
export const IMAGE_PROCESSOR =
  "ImageFeatureExtractor (256x256 bilinear resize, rescale 1/255, do_normalize: false)";
export const LICENSE_NAME = "Apache-2.0";
export const DEVICE = "wasm";
export const DTYPE = "q8";
export const Q8_BYTES = 224004;
export const Q8_SIZE_MB = 0.22;
export const FP32_BYTES = 462352;
export const FP32_SIZE_MB = 0.46;
export const FP16_BYTES = 251097;
export const FP16_SIZE_MB = 0.25;
export const AVAILABLE_DTYPES = Object.freeze(["q8", "fp32", "fp16"]);
export const INPUT_SIZE = 256;
export const MAX_PREVIEW_EDGE = 768;

// Stage 2 of multi-model/: OpenCV YuNet 5-landmark face detector (reused ../../yunet-face-detection/worker.js).
export const YUNET_MODEL_ID = "opencv/face_detection_yunet";
export const YUNET_SIZE_MB = 0.23;
export const YUNET_LICENSE = "MIT";
export const PIPELINE_SIZE_MB = 0.45;
export const YUNET_INPUT_SIZE = 640;

export const DEFAULT_THRESHOLD = 0.5;
export const DEFAULT_FEATHER = 0.12;
export const DEFAULT_BLUR_PX = 14;

export const SWEEP_THRESHOLDS = Object.freeze([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]);

// Verified rights-cleared assets from media/manifest.json & image-provenance/ledger.json.
export const PRESET_IMAGES = Object.freeze([
  Object.freeze({
    id: "portrait-person",
    label: "Studio Portrait",
    repoPath: "media/assets/portrait-person.jpg",
    alt:
      "Young woman wearing a skirt and striped cardigan, reclining on a chair for a studio portrait, 1940-1950",
    width: 1000,
    height: 722,
    creator: "Jones, W. A.",
    license: "Public-Domain",
    category: "person",
  }),
  Object.freeze({
    id: "face-young-woman",
    label: "Smiling Portrait",
    repoPath: "media/assets/face-young-woman.jpg",
    alt: "Smiling young woman, close-up portrait",
    width: 1280,
    height: 850,
    creator: "Graham Crumb",
    license: "CC-BY-SA-3.0",
    category: "person",
  }),
  Object.freeze({
    id: "face-man-delhi",
    label: "Bearded Portrait",
    repoPath: "media/assets/face-man-delhi.jpg",
    alt: "Older man with grey beard and turban, close-up portrait",
    width: 1067,
    height: 1600,
    creator: "Jorge Royan",
    license: "CC-BY-SA-3.0",
    category: "person",
  }),
  Object.freeze({
    id: "face-colombia",
    label: "Sunglasses Cap",
    repoPath: "media/assets/face-colombia.jpg",
    alt: "Young man wearing a cap and round sunglasses, close-up portrait",
    width: 1191,
    height: 1459,
    creator: "RForster",
    license: "CC-BY-SA-4.0",
    category: "person",
  }),
  Object.freeze({
    id: "face-morocco",
    label: "Headscarf Portrait",
    repoPath: "media/assets/face-morocco.jpg",
    alt: "Young man wearing a headscarf, close-up portrait",
    width: 1280,
    height: 1102,
    creator: "RForster",
    license: "CC-BY-SA-4.0",
    category: "person",
  }),
  Object.freeze({
    id: "people-group-hike",
    label: "Group Hike",
    repoPath: "media/assets/people-group-hike.jpg",
    alt: "A group of friends walking on a casual hike",
    width: 1280,
    height: 853,
    creator: "Altitonantis",
    license: "CC0-1.0",
    category: "multi-person",
  }),
  Object.freeze({
    id: "people-yoga",
    label: "Sunset Yoga",
    repoPath: "media/assets/people-yoga.jpg",
    alt: "A person holding a yoga pose against a sunset sky",
    width: 1600,
    height: 1067,
    creator: "Zach Dischner",
    license: "CC-BY-2.0",
    category: "person",
  }),
  Object.freeze({
    id: "backlit-silhouette",
    label: "Backlit Silhouette",
    repoPath: "media/assets/backlit-silhouette.jpg",
    alt: "Backlit silhouette portrait",
    width: 1058,
    height: 1600,
    creator: "Germán Gaviria Mesa",
    license: "CC-BY-SA-2.0",
    category: "hard-person",
  }),
  Object.freeze({
    id: "obj-cat",
    label: "Domestic Cat",
    repoPath: "media/assets/obj-cat.jpg",
    alt: "A black-and-white domestic cat sitting on a sofa",
    width: 1200,
    height: 1600,
    creator: "Smirkybec",
    license: "CC-BY-SA-4.0",
    category: "non-person",
  }),
  Object.freeze({
    id: "obj-room",
    label: "Empty Room",
    repoPath: "media/assets/obj-room.jpg",
    alt: "A furnished bedroom interior with no people",
    width: 1280,
    height: 854,
    creator: "Sgerbic",
    license: "CC-BY-SA-4.0",
    category: "non-person",
  }),
]);

export const OVERVIEW_PRESETS = Object.freeze([
  PRESET_IMAGES[0], // portrait-person
  PRESET_IMAGES[1], // face-young-woman
  PRESET_IMAGES[2], // face-man-delhi
  PRESET_IMAGES[6], // people-yoga
  PRESET_IMAGES[7], // backlit-silhouette
  PRESET_IMAGES[8], // obj-cat
  PRESET_IMAGES[9], // obj-room
]);

export const PRACTICAL_STARTER_PRESETS = Object.freeze([
  PRESET_IMAGES[0], // portrait-person
  PRESET_IMAGES[1], // face-young-woman
  PRESET_IMAGES[2], // face-man-delhi
  PRESET_IMAGES[3], // face-colombia
  PRESET_IMAGES[4], // face-morocco
  PRESET_IMAGES[5], // people-group-hike
]);

export const WILD_PRESETS = Object.freeze([
  PRESET_IMAGES[0], // portrait-person
  PRESET_IMAGES[1], // face-young-woman
  PRESET_IMAGES[7], // backlit-silhouette
  PRESET_IMAGES[6], // people-yoga
  PRESET_IMAGES[8], // obj-cat (non-person failure case)
  PRESET_IMAGES[9], // obj-room (non-person empty scene)
]);

export const MULTI_MODEL_PRESETS = Object.freeze([
  PRESET_IMAGES[0], // portrait-person
  PRESET_IMAGES[1], // face-young-woman
  PRESET_IMAGES[5], // people-group-hike (multi-face!)
  PRESET_IMAGES[2], // face-man-delhi
  PRESET_IMAGES[3], // face-colombia
  PRESET_IMAGES[4], // face-morocco
]);

export const PERTURBATION_SPECS = Object.freeze([
  Object.freeze({
    id: "baseline",
    label: "Clean Baseline",
    kind: "clean",
    summary: "Unmodified 256×256 aspect-fitted portrait",
  }),
  Object.freeze({
    id: "low-light",
    label: "Low Light (42%)",
    kind: "photometric",
    filter: "brightness(0.42) contrast(0.92)",
    summary: "brightness(0.42) contrast(0.92)",
  }),
  Object.freeze({
    id: "flip-h",
    label: "Horizontal Mirror",
    kind: "geometric",
    flipH: true,
    summary: "Mirrored X axis (alpha un-flipped for IoU)",
  }),
  Object.freeze({
    id: "heavy-blur",
    label: "Heavy Blur (4 px)",
    kind: "photometric",
    filter: "blur(4px)",
    summary: "Gaussian blur(4px) soft focus",
  }),
  Object.freeze({
    id: "high-contrast",
    label: "High Contrast (185%)",
    kind: "photometric",
    filter: "contrast(1.85) saturate(1.25)",
    summary: "contrast(1.85) saturate(1.25)",
  }),
  Object.freeze({
    id: "occlusion",
    label: "Partial Occlusion",
    kind: "occlusion",
    occlude: { nx: 0.0, ny: 0.55, nw: 0.38, nh: 0.45 },
    summary: "Dark occluder over lower-left 38%×45%",
  }),
  Object.freeze({
    id: "center-crop",
    label: "Center Crop (70%)",
    kind: "geometric",
    cropRatio: 0.7,
    summary: "Central 70% zoom (central IoU vs baseline)",
  }),
]);

export function clamp(value, min, max) {
  const n = Number(value);
  if (!Number.isFinite(n)) return min;
  return n < min ? min : n > max ? max : n;
}

export function sizeMBForDtype(dtype) {
  if (dtype === "fp32") return FP32_SIZE_MB;
  if (dtype === "fp16") return FP16_SIZE_MB;
  return Q8_SIZE_MB;
}

export function formatPct(ratio, digits = 1) {
  const n = Number(ratio);
  if (!Number.isFinite(n)) return "–";
  return `${(n * 100).toFixed(digits)}%`;
}

export function validateImageDimensions(width, height) {
  const w = Number(width);
  const h = Number(height);
  if (!Number.isFinite(w) || !Number.isFinite(h) || w <= 0 || h <= 0) {
    return {
      ok: false,
      error: `Invalid image dimensions (${width}×${height}); width and height must be positive.`,
    };
  }
  return { ok: true, width: Math.round(w), height: Math.round(h) };
}

export function computeBoundedDimensions(width, height, maxEdge = MAX_PREVIEW_EDGE) {
  const check = validateImageDimensions(width, height);
  if (!check.ok) throw new Error(check.error);
  const scale = Math.min(1, maxEdge / Math.max(check.width, check.height));
  return {
    width: Math.max(1, Math.round(check.width * scale)),
    height: Math.max(1, Math.round(check.height * scale)),
    scale,
  };
}

/** Alpha-flatten RGBA onto opaque white (255, 255, 255) in RGB byte order. */
export function flattenRgbaToWhiteRgb(rgba, width, height) {
  const check = validateImageDimensions(width, height);
  if (!check.ok) throw new Error(check.error);
  const pxCount = check.width * check.height;
  if (!rgba || rgba.length < pxCount * 4) {
    throw new Error(`Invalid RGBA buffer length (${rgba?.length ?? 0} < ${pxCount * 4}).`);
  }
  const rgb = new Uint8ClampedArray(pxCount * 3);
  for (let i = 0, j = 0; i < pxCount * 4; i += 4, j += 3) {
    const a = rgba[i + 3] / 255;
    const inv = 1 - a;
    rgb[j] = Math.round(rgba[i] * a + 255 * inv);
    rgb[j + 1] = Math.round(rgba[i + 1] * a + 255 * inv);
    rgb[j + 2] = Math.round(rgba[i + 2] * a + 255 * inv);
  }
  return rgb;
}

/**
 * Analyze raw continuous [0..1] alpha matte predictions (typically length 256*256 = 65,536).
 * Counts real non-finite entries (`nanCount`), foreground coverage, boundary uncertainty
 * (0.2 <= alpha <= 0.8), confident separation (<0.1 or >0.9), and a 10-bin probability histogram.
 */
export function analyzeAlphaField(alphas, { threshold = DEFAULT_THRESHOLD, bins = 10 } = {}) {
  const arr = alphas && typeof alphas.length === "number" ? alphas : [];
  const total = arr.length;
  const thr = clamp(threshold, 0.01, 0.99);
  const binCount = Math.max(2, Math.round(Number(bins) || 10));
  const histogram = new Array(binCount).fill(0);

  if (total === 0) {
    return {
      total: 0,
      validCount: 0,
      nanCount: 0,
      min: 0,
      max: 0,
      mean: 0,
      stdDev: 0,
      foregroundCount: 0,
      foregroundPct: 0,
      uncertainCount: 0,
      uncertainPct: 0,
      confidentPct: 0,
      threshold: thr,
      histogram,
    };
  }

  let nanCount = 0;
  let validCount = 0;
  let min = Infinity;
  let max = -Infinity;
  let sum = 0;
  let sumSq = 0;
  let foregroundCount = 0;
  let uncertainCount = 0;
  let confidentCount = 0;

  for (let i = 0; i < total; i++) {
    const raw = Number(arr[i]);
    if (!Number.isFinite(raw)) {
      nanCount += 1;
      continue;
    }
    const v = raw < 0 ? 0 : raw > 1 ? 1 : raw;
    validCount += 1;
    if (v < min) min = v;
    if (v > max) max = v;
    sum += v;
    sumSq += v * v;
    if (v >= thr) foregroundCount += 1;
    if (v >= 0.2 && v <= 0.8) uncertainCount += 1;
    if (v < 0.1 || v > 0.9) confidentCount += 1;
    const b = Math.min(binCount - 1, Math.floor(v * binCount));
    histogram[b] += 1;
  }

  if (validCount === 0) {
    return {
      total,
      validCount: 0,
      nanCount,
      min: 0,
      max: 0,
      mean: 0,
      stdDev: 0,
      foregroundCount: 0,
      foregroundPct: 0,
      uncertainCount: 0,
      uncertainPct: 0,
      confidentPct: 0,
      threshold: thr,
      histogram,
    };
  }

  const mean = sum / validCount;
  const variance = Math.max(0, sumSq / validCount - mean * mean);
  return {
    total,
    validCount,
    nanCount,
    min,
    max,
    mean,
    stdDev: Math.sqrt(variance),
    foregroundCount,
    foregroundPct: (foregroundCount / validCount) * 100,
    uncertainCount,
    uncertainPct: (uncertainCount / validCount) * 100,
    confidentPct: (confidentCount / validCount) * 100,
    threshold: thr,
    histogram,
  };
}

/**
 * Convert continuous [0..1] alpha float predictions into [0..255] uint8 alpha values
 * using a threshold + smoothstep edge-feather ramp around [threshold - feather, threshold + feather].
 */
export function computeAlphaEdgeFeather(
  alphas,
  width,
  height,
  { threshold = DEFAULT_THRESHOLD, feather = DEFAULT_FEATHER } = {},
) {
  const check = validateImageDimensions(width, height);
  if (!check.ok) throw new Error(check.error);
  const total = check.width * check.height;
  if (!alphas || alphas.length < total) {
    throw new Error(`Alpha buffer too short (${alphas?.length ?? 0} < ${total}).`);
  }
  const thr = clamp(threshold, 0.01, 0.99);
  const f = clamp(feather, 0, 0.45);
  const out = new Uint8ClampedArray(total);

  if (f <= 1e-4) {
    for (let i = 0; i < total; i++) {
      const v = Number(alphas[i]);
      out[i] = Number.isFinite(v) && v >= thr ? 255 : 0;
    }
    return out;
  }

  const lo = Math.max(0, thr - f);
  const hi = Math.min(1, thr + f);
  const span = Math.max(1e-5, hi - lo);
  for (let i = 0; i < total; i++) {
    const raw = Number(alphas[i]);
    if (!Number.isFinite(raw)) {
      out[i] = 0;
      continue;
    }
    if (raw <= lo) {
      out[i] = 0;
    } else if (raw >= hi) {
      out[i] = 255;
    } else {
      const t = (raw - lo) / span;
      const smooth = t * t * (3 - 2 * t);
      out[i] = Math.round(smooth * 255);
    }
  }
  return out;
}

/**
 * Bilinear upsample of the 256x256 continuous float32 alpha matte to target (dstW x dstH).
 * Runs in pure JS/TypedArrays so it works identically in Web Workers and Node tests.
 */
export function bilinearUpsampleAlpha(srcAlphas, srcW, srcH, dstW, dstH) {
  const sCheck = validateImageDimensions(srcW, srcH);
  if (!sCheck.ok) throw new Error(sCheck.error);
  const dCheck = validateImageDimensions(dstW, dstH);
  if (!dCheck.ok) throw new Error(dCheck.error);
  const sw = sCheck.width;
  const sh = sCheck.height;
  const dw = dCheck.width;
  const dh = dCheck.height;
  if (!srcAlphas || srcAlphas.length < sw * sh) {
    throw new Error(`Source alpha buffer too short (${srcAlphas?.length ?? 0} < ${sw * sh}).`);
  }
  if (sw === dw && sh === dh) {
    const copy = new Float32Array(sw * sh);
    for (let i = 0; i < sw * sh; i++) {
      const v = Number(srcAlphas[i]);
      copy[i] = Number.isFinite(v) ? clamp(v, 0, 1) : 0;
    }
    return copy;
  }

  const out = new Float32Array(dw * dh);
  const xRatio = dw > 1 ? (sw - 1) / (dw - 1) : 0;
  const yRatio = dh > 1 ? (sh - 1) / (dh - 1) : 0;

  for (let dy = 0; dy < dh; dy++) {
    const sy = dy * yRatio;
    const y0 = Math.floor(sy);
    const y1 = Math.min(sh - 1, y0 + 1);
    const fy = sy - y0;
    const row0 = y0 * sw;
    const row1 = y1 * sw;
    const dstRow = dy * dw;

    for (let dx = 0; dx < dw; dx++) {
      const sx = dx * xRatio;
      const x0 = Math.floor(sx);
      const x1 = Math.min(sw - 1, x0 + 1);
      const fx = sx - x0;

      const v00 = Number.isFinite(srcAlphas[row0 + x0]) ? srcAlphas[row0 + x0] : 0;
      const v10 = Number.isFinite(srcAlphas[row0 + x1]) ? srcAlphas[row0 + x1] : 0;
      const v01 = Number.isFinite(srcAlphas[row1 + x0]) ? srcAlphas[row1 + x0] : 0;
      const v11 = Number.isFinite(srcAlphas[row1 + x1]) ? srcAlphas[row1 + x1] : 0;

      const top = v00 + (v10 - v00) * fx;
      const bot = v01 + (v11 - v01) * fx;
      out[dstRow + dx] = clamp(top + (bot - top) * fy, 0, 1);
    }
  }
  return out;
}

/** Sweep threshold values [0.1..0.9] over one continuous alpha prediction without re-running ORT. */
export function computeThresholdSweep(alphas, thresholds = SWEEP_THRESHOLDS) {
  const arr = alphas && typeof alphas.length === "number" ? alphas : [];
  const total = arr.length;
  return thresholds.map((rawT) => {
    const t = clamp(rawT, 0.05, 0.95);
    if (!total) {
      return { threshold: t, fgPct: 0, bgPct: 100, boundaryBandPct: 0 };
    }
    let valid = 0;
    let fg = 0;
    let band = 0;
    const bandLo = Math.max(0, t - 0.1);
    const bandHi = Math.min(1, t + 0.1);
    for (let i = 0; i < total; i++) {
      const v = Number(arr[i]);
      if (!Number.isFinite(v)) continue;
      valid += 1;
      if (v >= t) fg += 1;
      if (v >= bandLo && v <= bandHi) band += 1;
    }
    const fgPct = valid ? (fg / valid) * 100 : 0;
    return {
      threshold: Number(t.toFixed(2)),
      fgPct: Number(fgPct.toFixed(2)),
      bgPct: Number((100 - fgPct).toFixed(2)),
      boundaryBandPct: valid ? Number(((band / valid) * 100).toFixed(2)) : 0,
    };
  });
}

/**
 * Compute binary IoU, Dice, precision, recall, and continuous MAE / MaxAE between two alpha fields.
 */
export function computeMaskIoU(alphasA, alphasB, threshold = DEFAULT_THRESHOLD) {
  const len = Math.min(alphasA?.length ?? 0, alphasB?.length ?? 0);
  if (len === 0) {
    return {
      iou: 0,
      dice: 0,
      precision: 0,
      recall: 0,
      fgPctA: 0,
      fgPctB: 0,
      meanAbsDiff: 0,
      maxAbsDiff: 0,
      flippedPixelPct: 0,
    };
  }
  const thr = clamp(threshold, 0.01, 0.99);
  let inter = 0;
  let union = 0;
  let fgA = 0;
  let fgB = 0;
  let diffSum = 0;
  let maxDiff = 0;
  let xorCount = 0;
  let valid = 0;

  for (let i = 0; i < len; i++) {
    const va = Number(alphasA[i]);
    const vb = Number(alphasB[i]);
    if (!Number.isFinite(va) || !Number.isFinite(vb)) continue;
    valid += 1;
    const a = clamp(va, 0, 1);
    const b = clamp(vb, 0, 1);
    const ba = a >= thr;
    const bb = b >= thr;
    if (ba) fgA += 1;
    if (bb) fgB += 1;
    if (ba && bb) inter += 1;
    if (ba || bb) union += 1;
    if (ba !== bb) xorCount += 1;
    const d = Math.abs(a - b);
    diffSum += d;
    if (d > maxDiff) maxDiff = d;
  }

  const iou = union > 0 ? inter / union : fgA === 0 && fgB === 0 ? 1 : 0;
  const dice = fgA + fgB > 0 ? (2 * inter) / (fgA + fgB) : fgA === 0 && fgB === 0 ? 1 : 0;
  const precision = fgB > 0 ? inter / fgB : fgA === 0 ? 1 : 0;
  const recall = fgA > 0 ? inter / fgA : fgB === 0 ? 1 : 0;

  return {
    iou: Number(iou.toFixed(4)),
    dice: Number(dice.toFixed(4)),
    precision: Number(precision.toFixed(4)),
    recall: Number(recall.toFixed(4)),
    fgPctA: valid ? Number(((fgA / valid) * 100).toFixed(2)) : 0,
    fgPctB: valid ? Number(((fgB / valid) * 100).toFixed(2)) : 0,
    meanAbsDiff: valid ? Number((diffSum / valid).toFixed(5)) : 0,
    maxAbsDiff: Number(maxDiff.toFixed(5)),
    flippedPixelPct: valid ? Number(((xorCount / valid) * 100).toFixed(2)) : 0,
  };
}

/** Horizontally un-flip a (width x height) alpha array for mirror-equivariance IoU scoring. */
export function flipHorizontalAlpha(alphas, width, height) {
  const check = validateImageDimensions(width, height);
  if (!check.ok) throw new Error(check.error);
  const w = check.width;
  const h = check.height;
  if (!alphas || alphas.length < w * h) {
    throw new Error(`Alpha buffer too short (${alphas?.length ?? 0} < ${w * h}).`);
  }
  const out = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      out[row + x] = alphas[row + (w - 1 - x)];
    }
  }
  return out;
}

/**
 * Extract the central `cropRatio` sub-window from BOTH baseline and center-cropped alphas
 * into aligned grids so IoU compares identical physical pixels.
 */
export function extractCenterOverlapPair(
  baselineAlphas,
  cropAlphas,
  width,
  height,
  cropRatio = 0.7,
) {
  const check = validateImageDimensions(width, height);
  if (!check.ok) throw new Error(check.error);
  const w = check.width;
  const h = check.height;
  const ratio = clamp(cropRatio, 0.25, 1);
  const subW = Math.max(1, Math.round(w * ratio));
  const subH = Math.max(1, Math.round(h * ratio));
  const x0 = Math.floor((w - subW) / 2);
  const y0 = Math.floor((h - subH) / 2);

  // Extract central region of baseline
  const baseSub = new Float32Array(subW * subH);
  for (let y = 0; y < subH; y++) {
    const srcRow = (y0 + y) * w;
    const dstRow = y * subW;
    for (let x = 0; x < subW; x++) {
      baseSub[dstRow + x] = baselineAlphas[srcRow + x0 + x];
    }
  }
  // Downsample the center-cropped prediction back onto subW x subH
  const cropSub = bilinearUpsampleAlpha(cropAlphas, w, h, subW, subH);
  return { baseSub, cropSub, subW, subH };
}

/** Compute YuNet 32-divisible padded tensor dimensions matching ../../yunet-face-detection/worker.js. */
export function computePaddedYuNetInput(origWidth, origHeight, maxSide = YUNET_INPUT_SIZE) {
  const valid = validateImageDimensions(origWidth, origHeight);
  if (!valid.ok) throw new Error(valid.error);
  const target = clamp(Math.round(Number(maxSide) || YUNET_INPUT_SIZE), 160, YUNET_INPUT_SIZE);
  const scale = target / Math.max(valid.width, valid.height);
  const scaledW = Math.max(1, Math.min(YUNET_INPUT_SIZE, Math.round(valid.width * scale)));
  const scaledH = Math.max(1, Math.min(YUNET_INPUT_SIZE, Math.round(valid.height * scale)));
  return {
    origW: valid.width,
    origH: valid.height,
    scaledW,
    scaledH,
    padW: YUNET_INPUT_SIZE,
    padH: YUNET_INPUT_SIZE,
    scaleX: scaledW / valid.width,
    scaleY: scaledH / valid.height,
  };
}

/**
 * Fuse Stage 1 Selfie Segmentation alpha matte with Stage 2 YuNet face boxes.
 * Measures mean alpha overlap inside each detected face box and tags the largest/most-salient
 * foreground face as primary so Bystander-Only Privacy Blur can keep the speaker sharp while
 * blurring background faces.
 */
export function filterFacesByMatte(
  faces,
  alphas,
  maskW,
  maskH,
  origW,
  origH,
  { threshold = DEFAULT_THRESHOLD } = {},
) {
  const list = Array.isArray(faces) ? faces : [];
  if (!list.length || !alphas || !maskW || !maskH || !origW || !origH) return [];
  const thr = clamp(threshold, 0.05, 0.95);

  const enriched = list.map((f, idx) => {
    const bx = Math.max(0, Number(f?.box?.x) || 0);
    const by = Math.max(0, Number(f?.box?.y) || 0);
    const bw = Math.max(1, Number(f?.box?.w) || 1);
    const bh = Math.max(1, Number(f?.box?.h) || 1);
    const mx0 = Math.max(0, Math.floor((bx / origW) * maskW));
    const my0 = Math.max(0, Math.floor((by / origH) * maskH));
    const mx1 = Math.min(maskW - 1, Math.ceil(((bx + bw) / origW) * maskW));
    const my1 = Math.min(maskH - 1, Math.ceil(((by + bh) / origH) * maskH));

    let count = 0;
    let sum = 0;
    let fg = 0;
    for (let y = my0; y <= my1; y++) {
      const row = y * maskW;
      for (let x = mx0; x <= mx1; x++) {
        const v = Number(alphas[row + x]);
        if (!Number.isFinite(v)) continue;
        count += 1;
        sum += clamp(v, 0, 1);
        if (v >= thr) fg += 1;
      }
    }
    const meanAlpha = count ? sum / count : 0;
    const matteOverlapPct = count ? (fg / count) * 100 : 0;
    const area = bw * bh;
    return {
      ...f,
      index: idx,
      meanAlpha: Number(meanAlpha.toFixed(4)),
      matteOverlapPct: Number(matteOverlapPct.toFixed(1)),
      area,
      isPrimary: false,
    };
  });

  // Primary speaker = largest face that meaningfully overlaps the selfie foreground matte
  let bestIdx = -1;
  let bestScore = -1;
  for (let i = 0; i < enriched.length; i++) {
    const item = enriched[i];
    const weight = item.area * (0.2 + item.meanAlpha);
    if (weight > bestScore) {
      bestScore = weight;
      bestIdx = i;
    }
  }
  if (bestIdx >= 0) enriched[bestIdx].isPrimary = true;
  return enriched;
}

// ── Formula-safe RFC 4180 CSV & grounded JSON exports ────────────────────────

export function escapeCsvCell(value) {
  let s = String(value ?? "");
  if (/^[ \t\r\n]*[=+\-@\t\r]/.test(s)) {
    s = `'${s}`;
  }
  if (/[",\r\n]/.test(s)) {
    return `"${s.replace(/"/g, '""')}"`;
  }
  return s;
}

export function formatExportCsv(rows, columns) {
  const cols = Array.isArray(columns) ? columns : [];
  const header = cols.map(escapeCsvCell).join(",");
  if (!Array.isArray(rows) || rows.length === 0) {
    return `${header}\r\n`;
  }
  const body = rows.map((row) => cols.map((c) => escapeCsvCell(row?.[c])).join(",")).join("\r\n");
  return `${header}\r\n${body}\r\n`;
}

export function formatExportJson(payload = {}) {
  return JSON.stringify(
    {
      slug: SLUG,
      upstreamModel: UPSTREAM_MODEL,
      onnxRepo: ONNX_REPO,
      task: TASK,
      architecture: ARCHITECTURE,
      license: LICENSE_NAME,
      exportedAt: new Date().toISOString(),
      ...payload,
    },
    null,
    2,
  ) + "\n";
}
