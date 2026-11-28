// Pure, side-effect-free core logic for the Face Image-Quality Assessment (eDifFIQA-T) 5-route ladder.
// Browser-free and Node-testable: quality tier grading, pure deterministic RGBA degradation transforms
// (separable blur, motion blur, exposure/contrast, deterministic sensor noise), pixel & [1,3,112,112]
// RGB tensor diagnostics, crop clamping & padding math, burst-shot "Best Shot" ranking, alpha
// white-flattening + 0x0 dimension guards, verified ledgered portrait/scene presets (strictly from
// media/assets/), and formula-safe CSV / JSON audit exporters.

export const MODEL_ID = "opencv/face_image_quality_assessment_ediffiqa";
export const MODEL_NAME = "eDifFIQA(T)";
export const TASK = "face-image-quality";
export const RUNTIME = "onnxruntime-web";
export const ORT_VERSION = "1.21.0";
export const DTYPE = "fp32";
export const DEVICE = "wasm";
export const SIZE_MB = 7;
export const EXACT_SIZE_MB = 7.3;
export const LICENSE = "Apache-2.0";
export const INPUT_SIZE = 112;
export const SCORE_DISPLAY_SCALE = 0.5;
export const DEFAULT_GATE_THRESHOLD = 0.3;

// Stage 1 companion model for multi-model/ (reuses models/face-detector/worker.js, zero duplication)
export const DETECTOR_MODEL_ID =
  "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite";
export const DETECTOR_DISPLAY_ID = "mediapipe/face-detector";
export const DETECTOR_NAME = "MediaPipe FaceDetector (BlazeFace short-range)";
export const DETECTOR_RUNTIME = "mediapipe";
export const DETECTOR_SIZE_MB = 0.23;
export const DETECTOR_LICENSE = "Apache-2.0";
export const DEFAULT_DETECTOR_THRESHOLD = 0.45;
export const DETECTOR_FLOOR = 0.2;

/**
 * Verified portrait presets strictly referencing ledgered files in media/assets/ (see media/manifest.json).
 * Every identifiable person is rights-cleared with recorded creator and license.
 */
export const PORTRAIT_SAMPLES = Object.freeze([
  Object.freeze({
    id: "face-young-woman",
    name: "Portrait A · Young Woman",
    shortLabel: "Portrait A",
    file: "media/assets/face-young-woman.jpg",
    repoPath: "media/assets/face-young-woman.jpg",
    width: 1280,
    height: 850,
    alt: "Smiling young woman, close-up portrait",
    creator: "Graham Crumb",
    license: "CC-BY-SA-3.0",
    note: "Sharp frontal daylight portrait",
  }),
  Object.freeze({
    id: "face-old-woman",
    name: "Portrait B · Elderly Woman",
    shortLabel: "Portrait B",
    file: "media/assets/face-old-woman.jpg",
    repoPath: "media/assets/face-old-woman.jpg",
    width: 1280,
    height: 850,
    alt: "Smiling elderly woman, close-up portrait",
    creator: "Graham Crumb",
    license: "CC-BY-SA-3.0",
    note: "Natural-light frontal portrait",
  }),
  Object.freeze({
    id: "face-man-delhi",
    name: "Portrait C · Delhi Man",
    shortLabel: "Portrait C",
    file: "media/assets/face-man-delhi.jpg",
    repoPath: "media/assets/face-man-delhi.jpg",
    width: 1067,
    height: 1600,
    alt: "Older man with grey beard and turban, close-up portrait",
    creator: "Jorge Royan",
    license: "CC-BY-SA-3.0",
    note: "High-detail bearded portrait",
  }),
  Object.freeze({
    id: "face-colombia",
    name: "Portrait D · Cap & Sunglasses",
    shortLabel: "Portrait D",
    file: "media/assets/face-colombia.jpg",
    repoPath: "media/assets/face-colombia.jpg",
    width: 1191,
    height: 1459,
    alt: "Young man wearing a cap and round sunglasses, close-up portrait",
    creator: "RForster",
    license: "CC-BY-SA-4.0",
    note: "Sunglasses occlusion challenge",
  }),
  Object.freeze({
    id: "face-morocco",
    name: "Portrait E · Headscarf",
    shortLabel: "Portrait E",
    file: "media/assets/face-morocco.jpg",
    repoPath: "media/assets/face-morocco.jpg",
    width: 1280,
    height: 1102,
    alt: "Young man wearing a headscarf, close-up portrait",
    creator: "RForster",
    license: "CC-BY-SA-4.0",
    note: "Direct gaze with head covering",
  }),
  Object.freeze({
    id: "face-woman-paan",
    name: "Portrait F · Smiling Woman",
    shortLabel: "Portrait F",
    file: "media/assets/face-woman-paan.jpg",
    repoPath: "media/assets/face-woman-paan.jpg",
    width: 1280,
    height: 853,
    alt: "Smiling woman, close-up portrait",
    creator: "Basile Morin",
    license: "CC-BY-SA-4.0",
    note: "Warm outdoor expression",
  }),
  Object.freeze({
    id: "face-woman-cup",
    name: "Burst Pair · Frame 1",
    shortLabel: "Burst A-1",
    file: "media/assets/face-woman-cup.jpg",
    repoPath: "media/assets/face-woman-cup.jpg",
    width: 1280,
    height: 1280,
    alt: "Smiling woman in an orange shirt holding a glass (portrait A, image 1)",
    creator: "Basile Morin",
    license: "CC-BY-SA-4.0",
    note: "Same subject, framing 1",
  }),
  Object.freeze({
    id: "face-woman-cup2",
    name: "Burst Pair · Frame 2",
    shortLabel: "Burst A-2",
    file: "media/assets/face-woman-cup2.jpg",
    repoPath: "media/assets/face-woman-cup2.jpg",
    width: 1280,
    height: 1280,
    alt: "Smiling woman in an orange shirt holding a cup and bottle (portrait A, image 2)",
    creator: "Basile Morin",
    license: "CC-BY-SA-4.0",
    note: "Same subject, framing 2",
  }),
]);

export const ARCHIVAL_SAMPLES = Object.freeze([
  Object.freeze({
    id: "old-portrait-logger",
    name: "1906 Archival Portrait",
    shortLabel: "1906 Print",
    file: "media/assets/old-portrait-logger.jpg",
    repoPath: "media/assets/old-portrait-logger.jpg",
    width: 249,
    height: 249,
    alt: "Sam, a logger at Howkan, Alaska — 1906 aged studio portrait",
    creator: "B. A. Haldane (1906)",
    license: "Public-Domain",
    note: "Aged monochrome print (249×249)",
  }),
  Object.freeze({
    id: "old-portrait-elder",
    name: "1897 Archival Portrait",
    shortLabel: "1897 Print",
    file: "media/assets/old-portrait-elder.jpg",
    repoPath: "media/assets/old-portrait-elder.jpg",
    width: 231,
    height: 197,
    alt: "Starsh, a Tlingit man of Saxman, Alaska — 1897 aged studio portrait",
    creator: "B. A. Haldane (1897)",
    license: "Public-Domain",
    note: "Aged monochrome print (231×197)",
  }),
]);

/**
 * Verified multi-face, wide-frame, and non-face control scenes for the two-stage pipeline (multi-model/).
 */
export const SCENE_SAMPLES = Object.freeze([
  Object.freeze({
    id: "face-woman-cup",
    name: "Upper-Body Portrait",
    shortLabel: "Upper-Body",
    file: "media/assets/face-woman-cup.jpg",
    repoPath: "media/assets/face-woman-cup.jpg",
    width: 1280,
    height: 1280,
    alt: "Smiling woman in an orange shirt holding a glass",
    creator: "Basile Morin",
    license: "CC-BY-SA-4.0",
    expectedFaces: "single",
    isNonFaceControl: false,
  }),
  Object.freeze({
    id: "faces-crowd",
    name: "8-Portrait Montage (4×2)",
    shortLabel: "8-Face Grid",
    file: "media/assets/faces-crowd.jpg",
    repoPath: "media/assets/faces-crowd.jpg",
    width: 1356,
    height: 674,
    alt: "A montage of eight licensed portrait photos arranged 4 by 2",
    creator: "Composite (Graham Crumb, Jorge Royan, RForster, Basile Morin)",
    license: "CC-BY-SA-4.0",
    expectedFaces: "multi",
    isNonFaceControl: false,
  }),
  Object.freeze({
    id: "face-colombia",
    name: "Sunglasses Portrait",
    shortLabel: "Sunglasses",
    file: "media/assets/face-colombia.jpg",
    repoPath: "media/assets/face-colombia.jpg",
    width: 1191,
    height: 1459,
    alt: "Young man wearing a cap and round sunglasses",
    creator: "RForster",
    license: "CC-BY-SA-4.0",
    expectedFaces: "single",
    isNonFaceControl: false,
  }),
  Object.freeze({
    id: "face-man-delhi",
    name: "Delhi Portrait (Close-Up)",
    shortLabel: "Delhi Portrait",
    file: "media/assets/face-man-delhi.jpg",
    repoPath: "media/assets/face-man-delhi.jpg",
    width: 1067,
    height: 1600,
    alt: "Older man with grey beard and turban, close-up portrait",
    creator: "Jorge Royan",
    license: "CC-BY-SA-3.0",
    expectedFaces: "single",
    isNonFaceControl: false,
  }),
  Object.freeze({
    id: "face-morocco",
    name: "Headscarf Portrait",
    shortLabel: "Headscarf",
    file: "media/assets/face-morocco.jpg",
    repoPath: "media/assets/face-morocco.jpg",
    width: 1280,
    height: 1102,
    alt: "Young man wearing a headscarf, close-up portrait",
    creator: "RForster",
    license: "CC-BY-SA-4.0",
    expectedFaces: "single",
    isNonFaceControl: false,
  }),
  Object.freeze({
    id: "obj-river",
    name: "Yosemite Valley (0 Faces)",
    shortLabel: "River (0 Faces)",
    file: "media/assets/obj-river.jpg",
    repoPath: "media/assets/obj-river.jpg",
    width: 1280,
    height: 848,
    alt: "A river and mountains in Yosemite Valley — non-face gating control",
    creator: "King of Hearts",
    license: "CC-BY-SA-3.0",
    expectedFaces: "none",
    isNonFaceControl: true,
  }),
]);

/**
 * Resolve a media/assets/* sample path relative to overview (depth 0) or a ladder rung (depth 1).
 */
export function sampleRelativeUrl(sample, depth = 1) {
  const repoPath = typeof sample === "string" ? sample : sample?.repoPath || sample?.file || "";
  const clean = repoPath.replace(/^\/+/, "");
  const prefix = depth <= 0 ? "../../" : "../../../";
  return `${prefix}${clean}`;
}

/**
 * Grade a raw eDifFIQA(T) scalar quality score into an actionable biometric capture tier.
 * Raw eDifFIQA(T) outputs typically span ~0.05 (severely degraded) to ~0.46 (crisp studio frontal).
 */
export function gradeQualityScore(rawScore, { gateThreshold = DEFAULT_GATE_THRESHOLD } = {}) {
  const score = Number.isFinite(rawScore) ? Math.max(0, rawScore) : 0;
  const threshold = Number.isFinite(gateThreshold)
    ? Math.max(0.05, Math.min(0.6, gateThreshold))
    : DEFAULT_GATE_THRESHOLD;
  const normalizedPct = scoreToBarPercent(score);
  const passesGate = score >= threshold;

  if (score >= 0.36) {
    return {
      score,
      tier: "studio-ready",
      label: "Studio Ready",
      tone: "good",
      passesGate,
      normalizedPct,
      guidance: "High biometric usability — sharp, evenly lit, and ready for enrollment or matching.",
    };
  }
  if (score >= 0.28) {
    return {
      score,
      tier: "usable",
      label: "Usable",
      tone: "good",
      passesGate,
      normalizedPct,
      guidance: "Acceptable biometric capture quality for standard verification pipelines.",
    };
  }
  if (score >= 0.18) {
    return {
      score,
      tier: "borderline",
      label: "Borderline",
      tone: "warn",
      passesGate,
      normalizedPct,
      guidance: "Noticeable degradation or occlusion — review manually or request a cleaner frame.",
    };
  }
  return {
    score,
    tier: "reject",
    label: "Reject — Re-capture",
    tone: "bad",
    passesGate,
    normalizedPct,
    guidance: "Low capture usability (blur, poor exposure, extreme crop, or occlusion) — prompt re-capture.",
  };
}

/**
 * Map a raw eDifFIQA scalar onto a bounded 2..100% display bar width (never claiming calibrated probability).
 */
export function scoreToBarPercent(rawScore, scale = SCORE_DISPLAY_SCALE) {
  const s = Number.isFinite(rawScore) ? Math.max(0, rawScore) : 0;
  const denom = Number.isFinite(scale) && scale > 0 ? scale : SCORE_DISPLAY_SCALE;
  return Math.max(2, Math.min(100, (s / denom) * 100));
}

/**
 * Validate decoded image/canvas dimensions and fail closed on 0x0 or non-finite rasters.
 */
export function validateImageDimensions(width, height) {
  const w = Number(width);
  const h = Number(height);
  if (!Number.isFinite(w) || !Number.isFinite(h) || w <= 0 || h <= 0) {
    throw new Error(`Image has zero or invalid intrinsic dimensions (${width}×${height}).`);
  }
  return { width: Math.round(w), height: Math.round(h) };
}

/**
 * Composite translucent RGBA pixels over opaque white (255, 255, 255) so transparent PNG uploads
 * never become artificially darkened by premultiplied black. Returns a fresh Uint8ClampedArray.
 */
export function flattenRgbaOnWhite(rgba) {
  const out = new Uint8ClampedArray(rgba.length);
  for (let i = 0; i < rgba.length; i += 4) {
    const a = rgba[i + 3] / 255;
    const inv = 1 - a;
    out[i] = Math.round(rgba[i] * a + 255 * inv);
    out[i + 1] = Math.round(rgba[i + 1] * a + 255 * inv);
    out[i + 2] = Math.round(rgba[i + 2] * a + 255 * inv);
    out[i + 3] = 255;
  }
  return out;
}

/**
 * Fast, deterministic separable box blur (2 passes approximate Gaussian blur smoothly) on raw RGBA.
 * Pure JS (no browser ctx.filter quirks), O(W * H) per pass, returns a fresh Uint8ClampedArray.
 */
export function applySeparableBoxBlur(rgba, width, height, radius, passes = 2) {
  const r = Math.max(0, Math.min(20, Math.round(Number(radius) || 0)));
  if (r === 0 || width <= 1 || height <= 1) {
    return new Uint8ClampedArray(rgba);
  }
  const nPasses = Math.max(1, Math.min(4, Math.round(Number(passes) || 2)));
  let src = new Uint8ClampedArray(rgba);
  const tmp = new Uint8ClampedArray(rgba.length);
  const dst = new Uint8ClampedArray(rgba.length);
  const kernelSize = 2 * r + 1;

  for (let p = 0; p < nPasses; p++) {
    // Horizontal pass: src -> tmp
    for (let y = 0; y < height; y++) {
      const rowOff = y * width;
      let sr = 0;
      let sg = 0;
      let sb = 0;
      for (let k = -r; k <= r; k++) {
        const cx = Math.max(0, Math.min(width - 1, k));
        const idx = (rowOff + cx) * 4;
        sr += src[idx];
        sg += src[idx + 1];
        sb += src[idx + 2];
      }
      for (let x = 0; x < width; x++) {
        const outIdx = (rowOff + x) * 4;
        tmp[outIdx] = Math.round(sr / kernelSize);
        tmp[outIdx + 1] = Math.round(sg / kernelSize);
        tmp[outIdx + 2] = Math.round(sb / kernelSize);
        tmp[outIdx + 3] = 255;

        const prevX = Math.max(0, Math.min(width - 1, x - r));
        const nextX = Math.max(0, Math.min(width - 1, x + r + 1));
        const prevIdx = (rowOff + prevX) * 4;
        const nextIdx = (rowOff + nextX) * 4;
        sr += src[nextIdx] - src[prevIdx];
        sg += src[nextIdx + 1] - src[prevIdx + 1];
        sb += src[nextIdx + 2] - src[prevIdx + 2];
      }
    }

    // Vertical pass: tmp -> dst
    for (let x = 0; x < width; x++) {
      let sr = 0;
      let sg = 0;
      let sb = 0;
      for (let k = -r; k <= r; k++) {
        const cy = Math.max(0, Math.min(height - 1, k));
        const idx = (cy * width + x) * 4;
        sr += tmp[idx];
        sg += tmp[idx + 1];
        sb += tmp[idx + 2];
      }
      for (let y = 0; y < height; y++) {
        const outIdx = (y * width + x) * 4;
        dst[outIdx] = Math.round(sr / kernelSize);
        dst[outIdx + 1] = Math.round(sg / kernelSize);
        dst[outIdx + 2] = Math.round(sb / kernelSize);
        dst[outIdx + 3] = 255;

        const prevY = Math.max(0, Math.min(height - 1, y - r));
        const nextY = Math.max(0, Math.min(height - 1, y + r + 1));
        const prevIdx = (prevY * width + x) * 4;
        const nextIdx = (nextY * width + x) * 4;
        sr += tmp[nextIdx] - tmp[prevIdx];
        sg += tmp[nextIdx + 1] - tmp[prevIdx + 1];
        sb += tmp[nextIdx + 2] - tmp[prevIdx + 2];
      }
    }

    src = new Uint8ClampedArray(dst);
  }
  return src;
}

/**
 * Apply directional linear motion blur simulating hand-shake or subject movement.
 */
export function applyMotionBlur(rgba, width, height, length, angleDeg = 0) {
  const len = Math.max(0, Math.min(20, Math.round(Number(length) || 0)));
  if (len === 0 || width <= 1 || height <= 1) {
    return new Uint8ClampedArray(rgba);
  }
  const rad = ((Number(angleDeg) || 0) * Math.PI) / 180;
  const dx = Math.cos(rad);
  const dy = Math.sin(rad);
  const half = Math.floor(len / 2);
  const taps = 2 * half + 1;
  const out = new Uint8ClampedArray(rgba.length);

  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      let sr = 0;
      let sg = 0;
      let sb = 0;
      for (let t = -half; t <= half; t++) {
        const sx = Math.max(0, Math.min(width - 1, Math.round(x + t * dx)));
        const sy = Math.max(0, Math.min(height - 1, Math.round(y + t * dy)));
        const idx = (sy * width + sx) * 4;
        sr += rgba[idx];
        sg += rgba[idx + 1];
        sb += rgba[idx + 2];
      }
      const outIdx = (y * width + x) * 4;
      out[outIdx] = Math.round(sr / taps);
      out[outIdx + 1] = Math.round(sg / taps);
      out[outIdx + 2] = Math.round(sb / taps);
      out[outIdx + 3] = 255;
    }
  }
  return out;
}

/**
 * Apply exposure shift (under-exposure < 0, over-exposure > 0) and contrast scaling around mid-grey (128).
 */
export function applyExposureAndContrast(rgba, width, height, { exposure = 0, contrast = 1 } = {}) {
  const exp = Math.max(-0.9, Math.min(0.9, Number(exposure) || 0));
  const con = Math.max(0.15, Math.min(2.5, Number.isFinite(Number(contrast)) ? Number(contrast) : 1));
  const out = new Uint8ClampedArray(rgba.length);
  const darkGain = exp < 0 ? 1 + exp : 1;
  const brightGain = exp > 0 ? 1 + exp * 2.2 : 1;
  const brightLift = exp > 0 ? exp * 110 : 0;

  for (let i = 0; i < rgba.length; i += 4) {
    for (let c = 0; c < 3; c++) {
      let v = rgba[i + c];
      v = (v - 128) * con + 128;
      if (exp < 0) v = v * darkGain;
      else if (exp > 0) v = v * brightGain + brightLift;
      out[i + c] = Math.max(0, Math.min(255, Math.round(v)));
    }
    out[i + 3] = 255;
  }
  return out;
}

/**
 * Apply deterministic zero-mean sensor grain noise (reproducible xorshift32 PRNG) to raw RGBA.
 */
export function applyDeterministicNoise(rgba, width, height, amount, seed = 1337) {
  const amp = Math.max(0, Math.min(100, Number(amount) || 0));
  if (amp === 0) return new Uint8ClampedArray(rgba);
  const out = new Uint8ClampedArray(rgba.length);
  let state = (Number(seed) || 1337) >>> 0;
  if (state === 0) state = 0x9e3779b9;
  const nextRand = () => {
    state ^= state << 13;
    state ^= state >>> 17;
    state ^= state << 5;
    return ((state >>> 0) / 0xffffffff) * 2 - 1; // [-1, 1]
  };
  for (let i = 0; i < rgba.length; i += 4) {
    // Triangular distribution (sum of 2 uniforms) approximates Gaussian sensor read noise
    const nR = (nextRand() + nextRand()) * 0.75 * amp;
    const nG = (nextRand() + nextRand()) * 0.75 * amp;
    const nB = (nextRand() + nextRand()) * 0.75 * amp;
    out[i] = Math.max(0, Math.min(255, Math.round(rgba[i] + nR)));
    out[i + 1] = Math.max(0, Math.min(255, Math.round(rgba[i + 1] + nG)));
    out[i + 2] = Math.max(0, Math.min(255, Math.round(rgba[i + 2] + nB)));
    out[i + 3] = 255;
  }
  return out;
}

/**
 * Composable pure RGBA degradation pipeline (never mutates input).
 * Supports legacy `dark` in [0, 1] as well as signed `exposure` in [-0.9, 0.9], `blur`, `motionBlur`,
 * `contrast`, and `noise`.
 */
export function applyDegradationPipeline(
  rgba,
  width,
  height,
  {
    blur = 0,
    motionBlur = 0,
    motionAngle = 0,
    exposure = 0,
    dark = 0,
    contrast = 1,
    noise = 0,
    seed = 1337,
  } = {},
) {
  let buf = flattenRgbaOnWhite(rgba);
  if (Number(blur) > 0) {
    buf = applySeparableBoxBlur(buf, width, height, blur, 2);
  }
  if (Number(motionBlur) > 0) {
    buf = applyMotionBlur(buf, width, height, motionBlur, motionAngle);
  }
  const combinedExposure = Number(dark) > 0 ? -Math.max(0, Math.min(0.95, Number(dark))) : Number(exposure) || 0;
  if (Math.abs(combinedExposure) > 1e-4 || Math.abs((Number(contrast) || 1) - 1) > 1e-4) {
    buf = applyExposureAndContrast(buf, width, height, { exposure: combinedExposure, contrast });
  }
  if (Number(noise) > 0) {
    buf = applyDeterministicNoise(buf, width, height, noise, seed);
  }
  return buf;
}

/**
 * Pack 112×112 RGBA bytes into eDifFIQA's exact [1, 3, 112, 112] float32 RGB CHW tensor in [0, 1].
 */
export function packRgbaToChwFloat32(rgba, size = INPUT_SIZE) {
  const N = size * size;
  const out = new Float32Array(3 * N);
  for (let i = 0; i < N; i++) {
    out[i] = rgba[i * 4] / 255;
    out[N + i] = rgba[i * 4 + 1] / 255;
    out[2 * N + i] = rgba[i * 4 + 2] / 255;
  }
  return out;
}

/**
 * Compute pixel-level capture diagnostics and [1, 3, 112, 112] normalized RGB tensor statistics.
 */
export function computeCropSignalStats(rgba, width = INPUT_SIZE, height = INPUT_SIZE) {
  const n = Math.max(1, width * height);
  const luma = new Float32Array(n);
  let sumR = 0;
  let sumG = 0;
  let sumB = 0;
  let sumL = 0;
  let minVal = 1;
  let maxVal = 0;
  let clippedLow = 0;
  let clippedHigh = 0;

  for (let i = 0; i < n; i++) {
    const r = rgba[i * 4] / 255;
    const g = rgba[i * 4 + 1] / 255;
    const b = rgba[i * 4 + 2] / 255;
    sumR += r;
    sumG += g;
    sumB += b;
    const y = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    luma[i] = y;
    sumL += y;
    const lo = Math.min(r, g, b);
    const hi = Math.max(r, g, b);
    if (lo < minVal) minVal = lo;
    if (hi > maxVal) maxVal = hi;
    if (y <= 0.03) clippedLow += 1;
    if (y >= 0.97) clippedHigh += 1;
  }

  const meanLuma = sumL / n;
  let varSum = 0;
  for (let i = 0; i < n; i++) {
    const d = luma[i] - meanLuma;
    varSum += d * d;
  }
  const stdContrast = Math.sqrt(varSum / n);

  // Discrete 4-neighbor Laplacian variance (classic objective focus/sharpness metric)
  let lapSum = 0;
  let lapSqSum = 0;
  let lapCount = 0;
  for (let y = 1; y < height - 1; y++) {
    const row = y * width;
    for (let x = 1; x < width - 1; x++) {
      const c = row + x;
      const lap =
        luma[c - 1] + luma[c + 1] + luma[c - width] + luma[c + width] - 4 * luma[c];
      lapSum += lap;
      lapSqSum += lap * lap;
      lapCount += 1;
    }
  }
  const lapMean = lapCount ? lapSum / lapCount : 0;
  const laplacianSharpness = lapCount ? Math.max(0, lapSqSum / lapCount - lapMean * lapMean) * 1000 : 0;

  return {
    width,
    height,
    tensorShape: [1, 3, width, height],
    tensorFloatCount: 3 * width * height,
    tensorMin: Number(minVal.toFixed(4)),
    tensorMax: Number(maxVal.toFixed(4)),
    tensorMeanRgb: [
      Number((sumR / n).toFixed(3)),
      Number((sumG / n).toFixed(3)),
      Number((sumB / n).toFixed(3)),
    ],
    meanLuma: Number(meanLuma.toFixed(3)),
    stdContrast: Number(stdContrast.toFixed(3)),
    laplacianSharpness: Number(laplacianSharpness.toFixed(2)),
    clippedLowPct: Number(((clippedLow / n) * 100).toFixed(1)),
    clippedHighPct: Number(((clippedHigh / n) * 100).toFixed(1)),
  };
}

/**
 * Evaluate whether a degradation curve (increasing blur/darken/noise) drops monotonically.
 */
export function checkMonotonicDrop(curvePoints) {
  const pts = Array.isArray(curvePoints) ? curvePoints : [];
  if (pts.length === 0) {
    return {
      count: 0,
      initialScore: 0,
      finalScore: 0,
      totalDrop: 0,
      dropPct: 0,
      isMonotonicNonIncreasing: true,
      inversionCount: 0,
      maxStepDrop: 0,
    };
  }
  const scores = pts.map((p) => (Number.isFinite(p?.score) ? p.score : 0));
  const initialScore = scores[0];
  const finalScore = scores[scores.length - 1];
  const totalDrop = initialScore - finalScore;
  const dropPct = initialScore > 1e-6 ? (totalDrop / initialScore) * 100 : 0;

  let inversionCount = 0;
  let maxStepDrop = 0;
  for (let i = 1; i < scores.length; i++) {
    const diff = scores[i - 1] - scores[i];
    if (diff > maxStepDrop) maxStepDrop = diff;
    // Allow tiny float jitter (<= 0.002) without flagging an inversion
    if (scores[i] > scores[i - 1] + 0.002) {
      inversionCount += 1;
    }
  }
  return {
    count: scores.length,
    initialScore,
    finalScore,
    totalDrop,
    dropPct,
    isMonotonicNonIncreasing: inversionCount === 0 && totalDrop >= 0,
    inversionCount,
    maxStepDrop,
  };
}

/**
 * Clamp any crop rectangle cleanly inside [0, imgW] × [0, imgH], normalizing inverted or NaN inputs.
 */
export function clampCropRect(rect, imgW, imgH, { minSize = 16, square = false } = {}) {
  const W = Math.max(1, Math.round(Number(imgW) || 1));
  const H = Math.max(1, Math.round(Number(imgH) || 1));
  const minS = Math.max(1, Math.min(Math.min(W, H), Math.round(Number(minSize) || 16)));

  let x = Number.isFinite(rect?.x) ? Number(rect.x) : 0;
  let y = Number.isFinite(rect?.y) ? Number(rect.y) : 0;
  let w = Number.isFinite(rect?.w) ? Number(rect.w) : W;
  let h = Number.isFinite(rect?.h) ? Number(rect.h) : H;

  if (w < 0) {
    x += w;
    w = -w;
  }
  if (h < 0) {
    y += h;
    h = -h;
  }

  let wasClamped = false;
  if (square) {
    const cx = x + w / 2;
    const cy = y + h / 2;
    const maxSide = Math.min(W, H);
    let side = Math.max(w, h);
    if (side < minS) {
      side = minS;
      wasClamped = true;
    }
    if (side > maxSide) {
      side = maxSide;
      wasClamped = true;
    }
    x = cx - side / 2;
    y = cy - side / 2;
    w = side;
    h = side;
  } else {
    if (w < minS) {
      w = minS;
      wasClamped = true;
    }
    if (h < minS) {
      h = minS;
      wasClamped = true;
    }
    if (w > W) {
      w = W;
      wasClamped = true;
    }
    if (h > H) {
      h = H;
      wasClamped = true;
    }
  }

  if (x < 0) {
    x = 0;
    wasClamped = true;
  }
  if (y < 0) {
    y = 0;
    wasClamped = true;
  }
  if (x + w > W) {
    x = Math.max(0, W - w);
    wasClamped = true;
  }
  if (y + h > H) {
    y = Math.max(0, H - h);
    wasClamped = true;
  }

  const rx = Math.round(x);
  const ry = Math.round(y);
  const rw = Math.max(1, Math.min(W - rx, Math.round(w)));
  const rh = Math.max(1, Math.min(H - ry, Math.round(h)));
  const areaPct = ((rw * rh) / (W * H)) * 100;

  return { x: rx, y: ry, w: rw, h: rh, areaPct: Number(areaPct.toFixed(1)), wasClamped };
}

/**
 * Compute an interactive square crop rect from zoom [0.4..3.0] and pan offsets panX/panY in [-0.5..0.5].
 * Used in wild/ live framing lab.
 */
export function centerSquareCropRect(imgW, imgH, { zoom = 1, panX = 0, panY = 0 } = {}) {
  const W = Math.max(1, Math.round(Number(imgW) || 1));
  const H = Math.max(1, Math.round(Number(imgH) || 1));
  const baseSide = Math.min(W, H);
  const z = Math.max(0.4, Math.min(3.0, Number.isFinite(Number(zoom)) ? Number(zoom) : 1));
  const side = Math.max(24, Math.min(baseSide, Math.round(baseSide / z)));
  const px = Math.max(-0.5, Math.min(0.5, Number(panX) || 0));
  const py = Math.max(-0.5, Math.min(0.5, Number(panY) || 0));
  const cx = W / 2 + px * W;
  const cy = H / 2 + py * H;
  return clampCropRect(
    { x: cx - side / 2, y: cy - side / 2, w: side, h: side },
    W,
    H,
    { minSize: 24, square: true },
  );
}

/**
 * Convert a MediaPipe FaceDetector boundingBox ({ originX, originY, width, height }) into a
 * padded, square-centered, boundary-clamped face crop rect suited for eDifFIQA's 112×112 input.
 */
export function mediapipeBoxToCropRect(
  boundingBox,
  imgW,
  imgH,
  { paddingRatio = 0.2, square = true, minSize = 24 } = {},
) {
  const bx = Number(boundingBox?.originX) || 0;
  const by = Number(boundingBox?.originY) || 0;
  const bw = Math.max(1, Number(boundingBox?.width) || 1);
  const bh = Math.max(1, Number(boundingBox?.height) || 1);
  const pad = Math.max(0, Math.min(0.6, Number(paddingRatio) || 0));
  const base = square ? Math.max(bw, bh) : bw;
  const baseH = square ? Math.max(bw, bh) : bh;
  const pw = base * (1 + 2 * pad);
  const ph = baseH * (1 + 2 * pad);
  const cx = bx + bw / 2;
  const cy = by + bh / 2;

  return clampCropRect(
    { x: cx - pw / 2, y: cy - ph / 2, w: pw, h: ph },
    imgW,
    imgH,
    { minSize, square },
  );
}

/**
 * Filter & normalize MediaPipe FaceDetector detections by confidence threshold, clamped to image bounds.
 */
export function filterFaceDetections(detections, { threshold = DEFAULT_DETECTOR_THRESHOLD, width = 0, height = 0 } = {}) {
  const thr = Math.max(0, Math.min(1, Number(threshold) || 0));
  const list = Array.isArray(detections) ? detections : [];
  const kept = [];

  for (const d of list) {
    const score = Number(d?.categories?.[0]?.score ?? d?.score ?? 0);
    if (!Number.isFinite(score) || score < thr) continue;
    const b = d?.boundingBox || {};
    const rawBox = {
      originX: Number(b.originX) || 0,
      originY: Number(b.originY) || 0,
      width: Math.max(1, Number(b.width) || 0),
      height: Math.max(1, Number(b.height) || 0),
    };
    const clamped = width > 0 && height > 0
      ? clampCropRect(
          { x: rawBox.originX, y: rawBox.originY, w: rawBox.width, h: rawBox.height },
          width,
          height,
          { minSize: 8, square: false },
        )
      : { x: rawBox.originX, y: rawBox.originY, w: rawBox.width, h: rawBox.height };

    kept.push({
      score,
      boundingBox: {
        originX: clamped.x,
        originY: clamped.y,
        width: clamped.w,
        height: clamped.h,
      },
      keypoints: Array.isArray(d?.keypoints)
        ? d.keypoints.map((k) => ({ x: Number(k?.x) || 0, y: Number(k?.y) || 0 }))
        : [],
    });
  }

  kept.sort((a, b) => b.score - a.score || a.boundingBox.originX - b.boundingBox.originX);
  return kept.map((det, index) => ({
    ...det,
    id: `face-${index + 1}`,
    index,
  }));
}

/**
 * Rank a burst roll of scored face frames descending by eDifFIQA score, crown the #1 Best Shot,
 * and apply the adjustable biometric KYC Pass/Reject gate threshold.
 */
export function rankBurstShots(entries, { gateThreshold = DEFAULT_GATE_THRESHOLD } = {}) {
  const list = Array.isArray(entries) ? entries : [];
  const threshold = Number.isFinite(gateThreshold)
    ? Math.max(0.05, Math.min(0.6, gateThreshold))
    : DEFAULT_GATE_THRESHOLD;

  const scored = list.filter((e) => Number.isFinite(e?.score));
  const sorted = [...scored].sort((a, b) => {
    if (b.score !== a.score) return b.score - a.score;
    return String(a.id || a.name || "").localeCompare(String(b.id || b.name || ""));
  });

  const bestScore = sorted.length ? sorted[0].score : 0;
  const tierBreakdown = { "studio-ready": 0, usable: 0, borderline: 0, reject: 0 };
  let sumScore = 0;
  let passCount = 0;

  const ranked = sorted.map((item, idx) => {
    const grade = gradeQualityScore(item.score, { gateThreshold: threshold });
    tierBreakdown[grade.tier] += 1;
    sumScore += item.score;
    if (grade.passesGate) passCount += 1;
    return {
      ...item,
      rank: idx + 1,
      isBestShot: idx === 0 && item.score > 0,
      grade,
      passesGate: grade.passesGate,
      deltaFromBest: Number((item.score - bestScore).toFixed(4)),
    };
  });

  return {
    ranked,
    bestShot: ranked[0] || null,
    totalCount: list.length,
    scoredCount: ranked.length,
    passCount,
    rejectCount: ranked.length - passCount,
    gateThreshold: threshold,
    meanScore: ranked.length ? Number((sumScore / ranked.length).toFixed(4)) : 0,
    maxScore: ranked.length ? ranked[0].score : 0,
    minScore: ranked.length ? ranked[ranked.length - 1].score : 0,
    tierBreakdown,
  };
}

/**
 * Compare an un-cropped full-frame eDifFIQA score against a tightly localized Stage 1 face-crop score.
 */
export function compareFullFrameVsFaceCrop(fullScore, cropScore) {
  const f = Number.isFinite(fullScore) ? fullScore : 0;
  const c = Number.isFinite(cropScore) ? cropScore : 0;
  const delta = c - f;
  const deltaPct = f > 1e-6 ? (delta / f) * 100 : 0;

  let verdict = "maintained";
  let tone = "accent";
  if (delta >= 0.025) {
    verdict = "improved";
    tone = "good";
  } else if (delta <= -0.025) {
    verdict = "dropped";
    tone = "warn";
  }

  const sign = delta >= 0 ? "+" : "";
  const summary =
    verdict === "improved"
      ? `Face-cropped score rose ${sign}${delta.toFixed(3)} (${sign}${deltaPct.toFixed(1)}%) vs full-frame uncropped baseline — tight alignment removed background distraction.`
      : verdict === "dropped"
        ? `Face-cropped score shifted ${delta.toFixed(3)} (${deltaPct.toFixed(1)}%) vs full-frame baseline — tight crop exposed face-level blur, occlusion, or pose.`
        : `Face-cropped score (${c.toFixed(3)}) closely matched the full-frame baseline (${f.toFixed(3)}, ${sign}${delta.toFixed(3)}).`;

  return {
    fullScore: f,
    cropScore: c,
    delta: Number(delta.toFixed(4)),
    deltaPct: Number(deltaPct.toFixed(1)),
    verdict,
    tone,
    summary,
  };
}

/**
 * Formula-safe RFC-4180 CSV cell escaping neutralizing leading spreadsheet formula triggers
 * (including leading whitespace/tab/CR/LF followed by =, +, -, @, or leading tab/CR/LF).
 */
export function escapeCsvCell(value) {
  let str = String(value ?? "");
  if (/^[\t\r\n ]*[=+\-@]|^[\t\r\n]/.test(str)) {
    str = `'${str}`;
  }
  if (/[",\r\n]/.test(str)) {
    return `"${str.replace(/"/g, '""')}"`;
  }
  return str;
}

/**
 * Export a scored burst-roll snapshot as a formula-safe CSV audit log.
 */
export function formatBurstAuditCsv(entries, { gateThreshold = DEFAULT_GATE_THRESHOLD } = {}) {
  const summary = rankBurstShots(entries, { gateThreshold });
  const header = [
    "rank",
    "best_shot",
    "frame_id",
    "file_name",
    "variant",
    "ediffiqa_score",
    "delta_from_best",
    "quality_tier",
    "gate_threshold",
    "gate_decision",
    "latency_ms",
    "dimensions",
    "captured_at",
  ];
  const lines = [header.join(",")];
  for (const r of summary.ranked) {
    const row = [
      r.rank,
      r.isBestShot ? "BEST_SHOT" : "",
      r.id || "",
      r.fileName || r.name || "",
      r.variant || "original",
      r.score.toFixed(4),
      r.deltaFromBest.toFixed(4),
      r.grade.label,
      summary.gateThreshold.toFixed(2),
      r.passesGate ? "PASS" : "REJECT",
      Number.isFinite(r.ms) ? r.ms : "",
      r.width && r.height ? `${r.width}x${r.height}` : "",
      r.capturedAt || "",
    ];
    lines.push(row.map(escapeCsvCell).join(","));
  }
  return lines.join("\n");
}

/**
 * Export a scored burst-roll snapshot as a structured JSON biometric audit log.
 */
export function formatBurstAuditJson(
  entries,
  { gateThreshold = DEFAULT_GATE_THRESHOLD, generatedAt = new Date().toISOString() } = {},
) {
  const summary = rankBurstShots(entries, { gateThreshold });
  return JSON.stringify(
    {
      schema: "face-iqa-burst-audit-v1",
      generatedAt,
      model: {
        id: MODEL_ID,
        name: MODEL_NAME,
        task: TASK,
        runtime: RUNTIME,
        dtype: DTYPE,
        device: DEVICE,
        inputShape: [1, 3, INPUT_SIZE, INPUT_SIZE],
        license: LICENSE,
      },
      summary: {
        totalFrames: summary.totalCount,
        scoredFrames: summary.scoredCount,
        gateThreshold: summary.gateThreshold,
        passCount: summary.passCount,
        rejectCount: summary.rejectCount,
        bestShotId: summary.bestShot?.id || null,
        bestShotName: summary.bestShot?.fileName || summary.bestShot?.name || null,
        bestShotScore: summary.bestShot ? Number(summary.bestShot.score.toFixed(4)) : null,
        meanScore: summary.meanScore,
        tierBreakdown: summary.tierBreakdown,
      },
      frames: summary.ranked.map((r) => ({
        rank: r.rank,
        isBestShot: r.isBestShot,
        id: r.id,
        fileName: r.fileName || r.name || "",
        variant: r.variant || "original",
        score: Number(r.score.toFixed(4)),
        deltaFromBest: r.deltaFromBest,
        tier: r.grade.tier,
        tierLabel: r.grade.label,
        gateDecision: r.passesGate ? "PASS" : "REJECT",
        latencyMs: Number.isFinite(r.ms) ? r.ms : null,
        width: r.width || null,
        height: r.height || null,
        capturedAt: r.capturedAt || null,
      })),
    },
    null,
    2,
  );
}

/**
 * Export a Two-Stage Biometric Gatekeeper (MediaPipe FaceDetector -> eDifFIQA) snapshot as CSV.
 */
export function formatPipelineCsv(snap) {
  const header = [
    "scene_name",
    "subject",
    "detector_confidence",
    "crop_x",
    "crop_y",
    "crop_w",
    "crop_h",
    "frame_area_pct",
    "ediffiqa_score",
    "delta_vs_full_frame",
    "quality_tier",
    "gate_decision",
    "stage2_ms",
  ];
  const lines = [header.join(",")];
  if (!snap) return lines.join("\n");
  const gateThreshold = Number.isFinite(snap.gateThreshold) ? snap.gateThreshold : DEFAULT_GATE_THRESHOLD;

  if (snap.fullFrame && Number.isFinite(snap.fullFrame.score)) {
    const g = gradeQualityScore(snap.fullFrame.score, { gateThreshold });
    lines.push(
      [
        snap.sceneName || "",
        "Full-frame baseline (uncropped)",
        "",
        0,
        0,
        snap.width || "",
        snap.height || "",
        "100.0",
        snap.fullFrame.score.toFixed(4),
        "0.0000",
        g.label,
        g.passesGate ? "PASS" : "REJECT",
        snap.fullFrame.ms ?? "",
      ]
        .map(escapeCsvCell)
        .join(","),
    );
  }

  for (const face of snap.faceCrops || []) {
    if (!Number.isFinite(face.score)) continue;
    const g = gradeQualityScore(face.score, { gateThreshold });
    const delta = snap.fullFrame && Number.isFinite(snap.fullFrame.score)
      ? face.score - snap.fullFrame.score
      : 0;
    const r = face.cropRect || {};
    lines.push(
      [
        snap.sceneName || "",
        `Detected Face #${(face.index ?? 0) + 1}`,
        Number.isFinite(face.detectorScore) ? face.detectorScore.toFixed(3) : "",
        r.x ?? "",
        r.y ?? "",
        r.w ?? "",
        r.h ?? "",
        r.areaPct ?? "",
        face.score.toFixed(4),
        delta.toFixed(4),
        g.label,
        g.passesGate ? "PASS" : "REJECT",
        face.ms ?? "",
      ]
        .map(escapeCsvCell)
        .join(","),
    );
  }

  return lines.join("\n");
}

/**
 * Export a Two-Stage Biometric Gatekeeper snapshot as structured JSON.
 */
export function formatPipelineJson(snap) {
  return JSON.stringify(
    {
      schema: "biometric-two-stage-gatekeeper-v1",
      generatedAt: snap?.generatedAt || new Date().toISOString(),
      stage1Model: {
        id: DETECTOR_DISPLAY_ID,
        name: DETECTOR_NAME,
        runtime: DETECTOR_RUNTIME,
        sizeMB: DETECTOR_SIZE_MB,
        license: DETECTOR_LICENSE,
      },
      stage2Model: {
        id: MODEL_ID,
        name: MODEL_NAME,
        task: TASK,
        runtime: RUNTIME,
        dtype: DTYPE,
        device: DEVICE,
        sizeMB: EXACT_SIZE_MB,
        license: LICENSE,
      },
      scene: {
        name: snap?.sceneName || "",
        width: snap?.width || 0,
        height: snap?.height || 0,
        detectorThreshold: snap?.detectorThreshold ?? DEFAULT_DETECTOR_THRESHOLD,
        paddingRatio: snap?.paddingRatio ?? 0.2,
        gateThreshold: snap?.gateThreshold ?? DEFAULT_GATE_THRESHOLD,
        stage1Ms: snap?.stage1Ms ?? 0,
        totalStage2Ms: snap?.totalStage2Ms ?? 0,
      },
      fullFrameBaseline: snap?.fullFrame || null,
      detectedFaces: (snap?.faceCrops || []).map((f) => {
        const g = gradeQualityScore(f.score, { gateThreshold: snap?.gateThreshold });
        return {
          id: f.id,
          index: f.index,
          detectorScore: f.detectorScore,
          cropRect: f.cropRect,
          score: f.score,
          tier: g.tier,
          gateDecision: g.passesGate ? "PASS" : "REJECT",
          ms: f.ms,
        };
      }),
    },
    null,
    2,
  );
}
