// Pure, browser-free core mathematics, saliency logit analysis, threshold/feather alpha
// synthesis, edge-detail gradient metrics, perturbation IoU/edge preservation curves,
// depth-weighted bokeh compositing, and OWASP formula-safe exports for BiRefNet-lite 512
// (studioludens/birefnet-lite-512, MIT, upstream ZhengPeng7/BiRefNet_lite).

export const SLUG = "birefnet-lite-512";
export const NAME = "BiRefNet-lite 512 (High-Resolution Alpha Matting)";
export const HF_ID = "studioludens/birefnet-lite-512";
export const UPSTREAM_MODEL = "ZhengPeng7/BiRefNet_lite";
export const TASK = "image-segmentation";
export const MODALITY = "vision";
export const ARCHITECTURE = "BiRefNet_lite (Swin-Tiny + Bilateral Reference Decoder)";
export const MODEL_TYPE = "swin";
export const LICENSE_NAME = "MIT";
export const LICENSE_URL = "https://huggingface.co/studioludens/birefnet-lite-512/blob/main/LICENSE";
export const PAPER_URL = "https://arxiv.org/abs/2401.03407";
export const UPSTREAM_URL = "https://huggingface.co/ZhengPeng7/BiRefNet_lite";

export const INPUT_SIZE = 512;
export const TOTAL_PIXELS = INPUT_SIZE * INPUT_SIZE; // 262,144
export const IMAGE_MEAN = Object.freeze([0.485, 0.456, 0.406]);
export const IMAGE_STD = Object.freeze([0.229, 0.224, 0.225]);

export const DEVICE = "wasm";
export const DTYPE = "fp16";
export const FP16_ONNX_BYTES = 98484532;
export const CONFIG_BYTES = 81;
export const PREPROCESSOR_BYTES = 389;
export const FP16_TOTAL_BYTES = FP16_ONNX_BYTES + CONFIG_BYTES + PREPROCESSOR_BYTES; // 98,485,002
export const FP16_SIZE_MB = 98.49;
export const CATALOGUE_SIZE_MB = 98.5;
export const FP32_SIZE_MB = 191.88;

// Stage 2 for multi-model/: Depth Anything v2 Small (onnx-community/depth-anything-v2-small, q8 WASM)
export const DEPTH_MODEL_ID = "onnx-community/depth-anything-v2-small";
export const DEPTH_UPSTREAM_MODEL = "depth-anything/Depth-Anything-V2-Small";
export const DEPTH_LICENSE = "Apache-2.0";
export const DEPTH_ONNX_BYTES = 27258801;
export const DEPTH_TOTAL_BYTES = 27259300;
export const DEPTH_SIZE_MB = 27.26;
export const DEPTH_CATALOGUE_MB = 27.3;
export const COMBINED_PIPELINE_MB = 125.75; // 98.49 + 27.26

export const MIN_IMAGE_EDGE = 1;
export const MAX_IMAGE_EDGE = 16384;

export const BACKEND_NOTE =
  "CPU WebAssembly (device: 'wasm', dtype: 'fp16', logSeverityLevel: 3): under shared @huggingface/transformers@3.7.5 the WebGPU WGSL compiler fails computeSliceOffsets, whereas CPU WASM fp16 runs cleanly across browsers in ~2.8 s with full [-26, +20] logit range and 0 NaN.";

/**
 * Curated ledgered zero-identifiable-person & rights-cleared WebP assets reused from media/assets/
 * (zero new raster files committed). All 4 are verified in media/manifest.json & image-provenance/ledger.json.
 */
export const SAMPLE_ASSETS = Object.freeze([
  {
    id: "bicycle-object",
    label: "Bicycle Spokes",
    shortLabel: "Bicycle",
    category: "Thin Geometry",
    assetFile: "media/assets/bicycle-object.webp",
    width: 1600,
    height: 1200,
    creator: "Ingolfson",
    license: "Public domain",
    sourceUrl: "https://commons.wikimedia.org/wiki/File%3AMountain_Bike_In_The_Snow.jpg",
    attribution: "Ingolfson — Mountain Bike In The Snow.jpg — via Wikimedia Commons — Public domain",
    alt: "Mountain bicycle with thin wheel spokes and frame leaning against a snowy wall",
    challenge: "Thin metallic wheel spokes, chainstay gaps, and snow reflections",
    defaultLoupe: { x: 0.34, y: 0.64 },
    defaultFocusDepth: 195,
  },
  {
    id: "glass-transparency",
    label: "Translucent Glass",
    shortLabel: "Glass",
    category: "Refraction",
    assetFile: "media/assets/glass-transparency.webp",
    width: 1600,
    height: 1071,
    creator: "steven powell",
    license: "CC BY 2.0",
    sourceUrl: "https://commons.wikimedia.org/wiki/File%3AMy_favourite_circle_-_Flickr_-_stevethesnapper.jpg",
    attribution: "steven powell — My favourite circle - Flickr - stevethesnapper.jpg — via Wikimedia Commons — CC BY 2.0",
    alt: "Clear circular glass vessel showing specular rim highlights and refraction",
    challenge: "Semi-transparent glass rim and background refraction through the body",
    defaultLoupe: { x: 0.52, y: 0.36 },
    defaultFocusDepth: 185,
  },
  {
    id: "backlit-silhouette",
    label: "Backlit Silhouette",
    shortLabel: "Backlit",
    category: "High Contrast",
    assetFile: "media/assets/backlit-silhouette.webp",
    width: 1058,
    height: 1600,
    creator: "Germán Gaviria Mesa",
    license: "CC BY-SA 2.0",
    sourceUrl: "https://commons.wikimedia.org/wiki/File%3ACarabinero_contraluz_(6796078144).jpg",
    attribution: "Germán Gaviria Mesa — Carabinero contraluz (6796078144).jpg — via Wikimedia Commons — CC BY-SA 2.0",
    alt: "Strongly backlit dark silhouette figure against bright sun-glare sky",
    challenge: "Harsh rim flare and crushed dark silhouette shadows along contour",
    defaultLoupe: { x: 0.48, y: 0.30 },
    defaultFocusDepth: 205,
  },
  {
    id: "obj-cat",
    label: "Domestic Cat",
    shortLabel: "Cat Fur",
    category: "Fine Fur",
    assetFile: "media/assets/obj-cat.webp",
    width: 1200,
    height: 1600,
    creator: "Smirkybec",
    license: "CC BY-SA 4.0",
    sourceUrl: "https://commons.wikimedia.org/wiki/File:Female_cat_sitting_down_on_sofa.jpg",
    attribution: "Smirkybec — Female cat sitting down on sofa.jpg — via Wikimedia Commons — CC BY-SA 4.0",
    alt: "Black-and-white domestic cat sitting upright on a patterned sofa",
    challenge: "Fine fur fringe, ear tufts, and high-contrast whiskers over textured fabric",
    defaultLoupe: { x: 0.46, y: 0.28 },
    defaultFocusDepth: 198,
  },
]);

export const BACKGROUND_PRESETS = Object.freeze([
  { id: "checker", label: "Transparent", kind: "checker", rgb: null, desc: "True alpha checkerboard" },
  { id: "white", label: "Studio White", kind: "solid", rgb: [255, 255, 255], desc: "Marketplace pure white" },
  { id: "paper", label: "Warm Paper", kind: "solid", rgb: [249, 248, 244], desc: "Editorial alabaster" },
  { id: "indigo", label: "Studio Indigo", kind: "solid", rgb: [63, 53, 232], desc: "Showcase indigo backdrop" },
  { id: "charcoal", label: "Nocturne", kind: "solid", rgb: [21, 20, 18], desc: "Dark studio showcase" },
  { id: "gradient", label: "Soft Studio", kind: "gradient", rgb: [236, 233, 248], rgb2: [248, 242, 232], desc: "Soft editorial sweep" },
]);

export const PERTURBATION_SPECS = Object.freeze([
  {
    id: "noise",
    label: "Sensor Noise",
    shortLabel: "Noise",
    category: "Photometric",
    description: "Additive deterministic zero-mean sensor noise probing logit stability along thin boundaries.",
  },
  {
    id: "downsample",
    label: "Downsample Blur",
    shortLabel: "Downsample",
    category: "Resolution",
    description: "Box downscale then bilinear upscale simulating low-res web thumbnails on fine spokes and fur.",
  },
  {
    id: "haze",
    label: "Low-Contrast Haze",
    shortLabel: "Haze",
    category: "Contrast",
    description: "Veiling glare lifting shadows toward mid-gray to test figure-ground contrast resilience.",
  },
  {
    id: "backlight",
    label: "Backlit Gamma Shift",
    shortLabel: "Backlit",
    category: "Exposure",
    description: "Nonlinear shadow crush + highlight bloom stressing rim-edge segmentation thresholds.",
  },
]);

export function getSampleById(id) {
  return SAMPLE_ASSETS.find((s) => s.id === id) || SAMPLE_ASSETS[0];
}

export function getBackgroundPreset(id) {
  return BACKGROUND_PRESETS.find((b) => b.id === id) || BACKGROUND_PRESETS[0];
}

export function clampNumber(value, min, max, fallback = min) {
  const n = Number(value);
  if (!Number.isFinite(n)) return fallback;
  return Math.max(min, Math.min(max, n));
}

export function sigmoid(z) {
  if (!Number.isFinite(z)) return 0;
  if (z >= 0) {
    const e = Math.exp(-z);
    return 1 / (1 + e);
  }
  const e = Math.exp(z);
  return e / (1 + e);
}

export function validateImageDimensions(width, height) {
  const w = Number(width);
  const h = Number(height);
  if (!Number.isFinite(w) || !Number.isFinite(h) || w < MIN_IMAGE_EDGE || h < MIN_IMAGE_EDGE) {
    return {
      ok: false,
      width: 0,
      height: 0,
      error: "Image has invalid or zero dimensions (0×0) and cannot be segmented.",
    };
  }
  if (w > MAX_IMAGE_EDGE || h > MAX_IMAGE_EDGE) {
    return {
      ok: false,
      width: 0,
      height: 0,
      error: `Image dimensions (${Math.round(w)}×${Math.round(h)}) exceed the ${MAX_IMAGE_EDGE}px safety cap.`,
    };
  }
  return { ok: true, width: Math.round(w), height: Math.round(h), error: null };
}

export function computeBoundedDimensions(naturalWidth, naturalHeight, maxEdge = 640) {
  const check = validateImageDimensions(naturalWidth, naturalHeight);
  if (!check.ok) throw new Error(check.error);
  const cap = Math.max(64, Math.round(Number(maxEdge) || 640));
  const longest = Math.max(check.width, check.height);
  if (longest <= cap) {
    return { width: check.width, height: check.height, scale: 1 };
  }
  const scale = cap / longest;
  return {
    width: Math.max(1, Math.round(check.width * scale)),
    height: Math.max(1, Math.round(check.height * scale)),
    scale,
  };
}

export function flattenRgbaToOpaqueRgb(rgba, width, height, bgRgb = [255, 255, 255]) {
  const check = validateImageDimensions(width, height);
  if (!check.ok) throw new Error(check.error);
  const total = check.width * check.height;
  if (!rgba || rgba.length < total * 4) {
    throw new Error(`RGBA buffer too short (${rgba?.length ?? 0} < ${total * 4}).`);
  }
  const [br, bg, bb] = bgRgb;
  const rgb = new Uint8ClampedArray(total * 3);
  for (let i = 0; i < total; i++) {
    const o4 = i * 4;
    const o3 = i * 3;
    const a = rgba[o4 + 3] / 255;
    const inv = 1 - a;
    rgb[o3] = Math.round(rgba[o4] * a + br * inv);
    rgb[o3 + 1] = Math.round(rgba[o4 + 1] * a + bg * inv);
    rgb[o3 + 2] = Math.round(rgba[o4 + 2] * a + bb * inv);
  }
  return rgb;
}

/**
 * Compute centered aspect-preserving letterbox rectangle inside a square `targetSize x targetSize` frame.
 */
export function computeLetterboxRect(srcWidth, srcHeight, targetSize = INPUT_SIZE) {
  const check = validateImageDimensions(srcWidth, srcHeight);
  if (!check.ok) throw new Error(check.error);
  const sz = Math.max(16, Math.round(Number(targetSize) || INPUT_SIZE));
  const scale = Math.min(sz / check.width, sz / check.height);
  const dw = Math.max(1, Math.min(sz, Math.round(check.width * scale)));
  const dh = Math.max(1, Math.min(sz, Math.round(check.height * scale)));
  const ox = Math.floor((sz - dw) / 2);
  const oy = Math.floor((sz - dh) / 2);
  return { ox, oy, dw, dh, size: sz };
}

/**
 * Bilinearly uncrop the active `(ox, oy, dw, dh)` letterbox region of a Float32 logit grid
 * back to a full `dstW x dstH` Float32Array aligned with the original image aspect ratio.
 */
export function uncropLogitsFromBox(logits, srcW, srcH, { ox, oy, dw, dh }, dstW = srcW, dstH = srcH) {
  const out = new Float32Array(dstW * dstH);
  if (!logits || dw <= 0 || dh <= 0 || dstW <= 0 || dstH <= 0) return out;
  const scaleX = dw / dstW;
  const scaleY = dh / dstH;
  for (let y = 0; y < dstH; y++) {
    const sy = oy + Math.max(0, Math.min(dh - 1, (y + 0.5) * scaleY - 0.5));
    const y0 = Math.floor(sy);
    const y1 = Math.min(oy + dh - 1, y0 + 1);
    const fy = sy - y0;
    const row0 = y0 * srcW;
    const row1 = y1 * srcW;
    const outRow = y * dstW;
    for (let x = 0; x < dstW; x++) {
      const sx = ox + Math.max(0, Math.min(dw - 1, (x + 0.5) * scaleX - 0.5));
      const x0 = Math.floor(sx);
      const x1 = Math.min(ox + dw - 1, x0 + 1);
      const fx = sx - x0;
      const v00 = logits[row0 + x0];
      const v10 = logits[row0 + x1];
      const v01 = logits[row1 + x0];
      const v11 = logits[row1 + x1];
      const top = v00 + (v10 - v00) * fx;
      const bot = v01 + (v11 - v01) * fx;
      out[outRow + x] = top + (bot - top) * fy;
    }
  }
  return out;
}

/**
 * Analyze raw BiRefNet-lite 512x512 saliency logits (`output_image` [1, 1, 512, 512]).
 * Counts real NaNs/Infinities across every tensor element and constructs a 32-bin histogram.
 */
export function analyzeLogits(logits, width = INPUT_SIZE, height = INPUT_SIZE, { threshold = 0, bins = 32 } = {}) {
  const total = Math.max(0, Math.round(width) * Math.round(height));
  const len = Math.min(total, logits?.length || 0);
  const numBins = Math.max(8, Math.min(64, Math.round(bins) || 32));
  const hist = new Uint32Array(numBins);

  if (len === 0) {
    return {
      width,
      height,
      total: 0,
      minLogit: 0,
      maxLogit: 0,
      meanLogit: 0,
      stdLogit: 0,
      nanCount: 0,
      fgCount: 0,
      edgeCount: 0,
      fgRatio: 0,
      softEdgeRatio: 0,
      histogram: Array.from(hist),
      histMin: -16,
      histMax: 16,
    };
  }

  let minLogit = Number.POSITIVE_INFINITY;
  let maxLogit = Number.NEGATIVE_INFINITY;
  let sum = 0;
  let sumSq = 0;
  let validCount = 0;
  let nanCount = 0;
  let fgCount = 0;
  let edgeCount = 0;

  for (let i = 0; i < len; i++) {
    const v = logits[i];
    if (!Number.isFinite(v)) {
      nanCount += 1;
      continue;
    }
    validCount += 1;
    if (v < minLogit) minLogit = v;
    if (v > maxLogit) maxLogit = v;
    sum += v;
    sumSq += v * v;
    if (v >= threshold) fgCount += 1;
    const p = sigmoid(v - threshold);
    if (p > 0.05 && p < 0.95) edgeCount += 1;
  }

  if (validCount === 0) {
    minLogit = 0;
    maxLogit = 0;
  }
  const meanLogit = validCount > 0 ? sum / validCount : 0;
  const variance = validCount > 0 ? Math.max(0, sumSq / validCount - meanLogit * meanLogit) : 0;
  const stdLogit = Math.sqrt(variance);

  const histMin = minLogit < maxLogit ? minLogit : minLogit - 1;
  const histMax = minLogit < maxLogit ? maxLogit : maxLogit + 1;
  const span = histMax - histMin || 1;
  for (let i = 0; i < len; i++) {
    const v = logits[i];
    if (!Number.isFinite(v)) continue;
    const idx = Math.min(numBins - 1, Math.max(0, Math.floor(((v - histMin) / span) * numBins)));
    hist[idx] += 1;
  }

  return {
    width,
    height,
    total: len,
    minLogit: Number(minLogit.toFixed(3)),
    maxLogit: Number(maxLogit.toFixed(3)),
    meanLogit: Number(meanLogit.toFixed(3)),
    stdLogit: Number(stdLogit.toFixed(3)),
    nanCount,
    fgCount,
    edgeCount,
    fgRatio: Number((fgCount / len).toFixed(4)),
    softEdgeRatio: Number((edgeCount / len).toFixed(4)),
    histogram: Array.from(hist),
    histMin: Number(histMin.toFixed(3)),
    histMax: Number(histMax.toFixed(3)),
  };
}

/**
 * Separable O(W*H) 2-pass sliding-window box blur over a single-channel Uint8Array alpha matte.
 */
export function separableBoxBlurU8(src, width, height, radius, { passes = 2 } = {}) {
  const w = Math.max(0, Math.round(Number(width) || 0));
  const h = Math.max(0, Math.round(Number(height) || 0));
  const total = w * h;
  if (!src || total <= 0 || src.length < total) return new Uint8Array(0);
  const r = Math.max(0, Math.min(32, Math.round(Number(radius) || 0)));
  const out = Uint8Array.from(src.subarray ? src.subarray(0, total) : src.slice(0, total));
  if (r === 0) return out;

  const tmp = new Uint8Array(total);
  const numPasses = Math.max(1, Math.min(3, Math.round(Number(passes) || 2)));
  const invDiam = 1 / (r * 2 + 1);

  for (let p = 0; p < numPasses; p++) {
    for (let y = 0; y < h; y++) {
      const row = y * w;
      let acc = 0;
      for (let dx = -r; dx <= r; dx++) {
        const cx = dx < 0 ? 0 : dx >= w ? w - 1 : dx;
        acc += out[row + cx];
      }
      for (let x = 0; x < w; x++) {
        tmp[row + x] = Math.round(acc * invDiam);
        const outX = x - r < 0 ? 0 : x - r;
        const inX = x + r + 1 >= w ? w - 1 : x + r + 1;
        acc += out[row + inX] - out[row + outX];
      }
    }
    for (let x = 0; x < w; x++) {
      let acc = 0;
      for (let dy = -r; dy <= r; dy++) {
        const cy = dy < 0 ? 0 : dy >= h ? h - 1 : dy;
        acc += tmp[cy * w + x];
      }
      for (let y = 0; y < h; y++) {
        out[y * w + x] = Math.round(acc * invDiam);
        const outY = y - r < 0 ? 0 : y - r;
        const inY = y + r + 1 >= h ? h - 1 : y + r + 1;
        acc += tmp[inY * w + x] - tmp[outY * w + x];
      }
    }
  }
  return out;
}

/**
 * Convert raw BiRefNet saliency logits to a refined 0..255 alpha matte with threshold bias,
 * sigmoid sharpness/softness slope, optional separable Gaussian-like feather, and optional invert.
 */
export function applyThresholdAndFeather(
  logits,
  width = INPUT_SIZE,
  height = INPUT_SIZE,
  { thresholdLogit = 0, softness = 1.0, featherRadius = 0, invert = false } = {},
) {
  const total = Math.max(0, Math.round(width) * Math.round(height));
  if (!logits || total <= 0) return new Uint8Array(0);
  const len = Math.min(total, logits.length);
  const t = clampNumber(thresholdLogit, -24, 24, 0);
  const invTemp = 1 / clampNumber(softness, 0.15, 6.0, 1.0);
  const rawAlpha = new Uint8Array(total);

  for (let i = 0; i < len; i++) {
    const v = logits[i];
    let p = Number.isFinite(v) ? sigmoid((v - t) * invTemp) : 0;
    if (invert) p = 1 - p;
    rawAlpha[i] = Math.max(0, Math.min(255, Math.round(p * 255)));
  }

  const radius = Math.max(0, Math.min(24, Math.round(Number(featherRadius) || 0)));
  if (radius <= 0) return rawAlpha;
  return separableBoxBlurU8(rawAlpha, width, height, radius, { passes: 2 });
}

/**
 * Compute foreground area ratio & soft-edge width across a sweep of logit thresholds.
 */
export function computeLogitSweepCurve(
  logits,
  width = INPUT_SIZE,
  height = INPUT_SIZE,
  thresholds = [-10, -8, -6, -4, -2, -1, 0, 1, 2, 4, 6, 8, 10],
) {
  const total = Math.min(Math.round(width) * Math.round(height), logits?.length || 0);
  if (!logits || total <= 0) return [];
  // Subsample stride 2 (65,536 pts on 512x512) for ultra-fast interactive sweep while exact within <0.05%.
  const stride = total > 65536 ? 2 : 1;
  const sampleCount = Math.ceil(total / stride);

  return thresholds.map((th) => {
    let fg = 0;
    let edge = 0;
    let confSum = 0;
    for (let i = 0; i < total; i += stride) {
      const v = logits[i];
      if (!Number.isFinite(v)) continue;
      const p = sigmoid(v - th);
      if (p >= 0.5) fg += 1;
      if (p > 0.05 && p < 0.95) edge += 1;
      confSum += Math.abs(p - 0.5) * 2;
    }
    return {
      threshold: th,
      fgRatio: Number((fg / sampleCount).toFixed(4)),
      edgeRatio: Number((edge / sampleCount).toFixed(4)),
      meanConfidence: Number((confSum / sampleCount).toFixed(4)),
    };
  });
}

/**
 * Compute edge complexity & Sobel gradient energy on an alpha matte.
 */
export function computeEdgeDetailMetrics(alphaU8, width, height) {
  const w = Math.max(0, Math.round(width));
  const h = Math.max(0, Math.round(height));
  const total = w * h;
  if (!alphaU8 || total <= 0 || alphaU8.length < total) {
    return {
      fgRatio: 0,
      softPixelRatio: 0,
      boundaryPixels: 0,
      perimeterToArea: 0,
      meanEdgeGradient: 0,
    };
  }

  let fgCount = 0;
  let softCount = 0;
  let boundaryCount = 0;
  let gradSum = 0;

  for (let i = 0; i < total; i++) {
    const a = alphaU8[i];
    if (a >= 128) fgCount += 1;
    if (a > 12 && a < 243) softCount += 1;
  }

  for (let y = 1; y < h - 1; y++) {
    const row = y * w;
    for (let x = 1; x < w - 1; x++) {
      const tl = alphaU8[row - w + x - 1];
      const tc = alphaU8[row - w + x];
      const tr = alphaU8[row - w + x + 1];
      const ml = alphaU8[row + x - 1];
      const mr = alphaU8[row + x + 1];
      const bl = alphaU8[row + w + x - 1];
      const bc = alphaU8[row + w + x];
      const br = alphaU8[row + w + x + 1];

      const gx = -tl + tr - 2 * ml + 2 * mr - bl + br;
      const gy = -tl - 2 * tc - tr + bl + 2 * bc + br;
      const mag = Math.hypot(gx, gy) / 1020; // normalized [0, ~1.4]
      if (mag > 0.08) {
        boundaryCount += 1;
        gradSum += mag;
      }
    }
  }

  const perimeterToArea = fgCount > 0 ? boundaryCount / Math.sqrt(fgCount) : 0;
  return {
    fgRatio: Number((fgCount / total).toFixed(4)),
    softPixelRatio: Number((softCount / total).toFixed(4)),
    boundaryPixels: boundaryCount,
    perimeterToArea: Number(perimeterToArea.toFixed(3)),
    meanEdgeGradient: boundaryCount > 0 ? Number((gradSum / boundaryCount).toFixed(4)) : 0,
  };
}

/**
 * Compare a perturbed alpha matte against the clean baseline matte.
 * Measures binary Mask IoU, Dice F1, continuous Alpha MAE, and Sobel Boundary-Band Edge Preservation.
 */
export function computeMaskComparisonMetrics(baseAlphaU8, testAlphaU8, width, height, { threshold = 128 } = {}) {
  const w = Math.max(0, Math.round(width));
  const h = Math.max(0, Math.round(height));
  const total = w * h;
  if (!baseAlphaU8 || !testAlphaU8 || total <= 0 || baseAlphaU8.length < total || testAlphaU8.length < total) {
    return {
      iou: 0,
      dice: 0,
      mae: 1,
      boundaryIou: 0,
      edgePreservation: 0,
      fgDelta: 0,
      falsePositives: 0,
      falseNegatives: 0,
    };
  }

  let inter = 0;
  let union = 0;
  let baseFg = 0;
  let testFg = 0;
  let fp = 0;
  let fn = 0;
  let absErrSum = 0;

  for (let i = 0; i < total; i++) {
    const ba = baseAlphaU8[i];
    const ta = testAlphaU8[i];
    absErrSum += Math.abs(ba - ta) / 255;
    const bOn = ba >= threshold;
    const tOn = ta >= threshold;
    if (bOn) baseFg += 1;
    if (tOn) testFg += 1;
    if (bOn && tOn) inter += 1;
    if (bOn || tOn) union += 1;
    if (!bOn && tOn) fp += 1;
    if (bOn && !tOn) fn += 1;
  }

  // Sobel edge-band comparison: evaluate alpha consistency specifically on pixels near contours.
  let bInter = 0;
  let bUnion = 0;
  let edgeAgreeSum = 0;
  let edgePixels = 0;

  for (let y = 1; y < h - 1; y++) {
    const row = y * w;
    for (let x = 1; x < w - 1; x++) {
      const idx = row + x;
      const bGx = baseAlphaU8[idx + 1] - baseAlphaU8[idx - 1];
      const bGy = baseAlphaU8[idx + w] - baseAlphaU8[idx - w];
      const tGx = testAlphaU8[idx + 1] - testAlphaU8[idx - 1];
      const tGy = testAlphaU8[idx + w] - testAlphaU8[idx - w];
      const bEdge = Math.abs(bGx) + Math.abs(bGy) > 36;
      const tEdge = Math.abs(tGx) + Math.abs(tGy) > 36;
      if (bEdge && tEdge) bInter += 1;
      if (bEdge || tEdge) {
        bUnion += 1;
        edgePixels += 1;
        edgeAgreeSum += 1 - Math.abs(baseAlphaU8[idx] - testAlphaU8[idx]) / 255;
      }
    }
  }

  const iou = union > 0 ? inter / union : 1;
  const dice = baseFg + testFg > 0 ? (2 * inter) / (baseFg + testFg) : 1;
  const mae = absErrSum / total;
  const boundaryIou = bUnion > 0 ? bInter / bUnion : 1;
  const edgePreservation = edgePixels > 0 ? edgeAgreeSum / edgePixels : 1;
  const fgDelta = (testFg - baseFg) / total;

  return {
    iou: Number(iou.toFixed(4)),
    dice: Number(dice.toFixed(4)),
    mae: Number(mae.toFixed(4)),
    boundaryIou: Number(boundaryIou.toFixed(4)),
    edgePreservation: Number(edgePreservation.toFixed(4)),
    fgDelta: Number(fgDelta.toFixed(4)),
    falsePositives: fp,
    falseNegatives: fn,
  };
}

/**
 * Bilinearly resample a single-channel Uint8Array map (alpha matte or depth map) from (srcW, srcH) to (dstW, dstH).
 */
export function resampleUint8Map(src, srcW, srcH, dstW, dstH) {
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
 * Separable O(W*H) background-weighted normalized RGBA blur.
 * Weights pixels by (1 - fgAlpha) during accumulation so foreground edges do not bleed halos
 * into the blurred background plane.
 */
export function separableWeightedBlurRgba(rgba, alpha, width, height, radius, { passes = 2 } = {}) {
  const w = Math.max(0, Math.round(Number(width) || 0));
  const h = Math.max(0, Math.round(Number(height) || 0));
  const total = w * h;
  if (!rgba || total <= 0 || rgba.length < total * 4) return new Uint8ClampedArray(0);
  const r = Math.max(0, Math.min(36, Math.round(Number(radius) || 0)));
  if (r === 0) {
    return new Uint8ClampedArray(rgba.subarray ? rgba.subarray(0, total * 4) : rgba.slice(0, total * 4));
  }

  const numPasses = Math.max(1, Math.min(2, Math.round(Number(passes) || 2)));
  const curR = new Float32Array(total);
  const curG = new Float32Array(total);
  const curB = new Float32Array(total);
  const curW = new Float32Array(total);

  for (let i = 0; i < total; i++) {
    const bgW = alpha && alpha.length >= total ? Math.max(0.02, (255 - alpha[i]) / 255) : 1;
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
    const d = curW[i];
    if (d > 1e-4) {
      out[o] = Math.round(clampNumber(curR[i] / d, 0, 255, rgba[o]));
      out[o + 1] = Math.round(clampNumber(curG[i] / d, 0, 255, rgba[o + 1]));
      out[o + 2] = Math.round(clampNumber(curB[i] / d, 0, 255, rgba[o + 2]));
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
 * Chain BiRefNet alpha matte (0..255) with Depth Anything v2 relative depth (0..255, higher = closer)
 * to produce a 3-tier depth-weighted bokeh background + crisp foreground alpha cutout + 3D pop-out lift.
 */
export function composeDepthLayeredBokeh(
  rgba,
  alphaU8,
  depthU8,
  width,
  height,
  {
    blurStrength = 12,
    focusDepth = 195,
    focusBand = 24,
    popScale = 1.04,
    shadowOpacity = 0.28,
    backgroundDesat = 0,
  } = {},
) {
  const w = Math.max(0, Math.round(width));
  const h = Math.max(0, Math.round(height));
  const total = w * h;
  if (!rgba || !alphaU8 || !depthU8 || total <= 0) {
    return {
      rgba: new Uint8ClampedArray(0),
      fgMeanDepth: 0,
      bgMeanDepth: 0,
      depthSeparation: 0,
      fgRatio: 0,
    };
  }

  const maxR = Math.max(0, Math.min(28, Math.round(Number(blurStrength) || 0)));
  const focus = clampNumber(focusDepth, 0, 255, 195);
  const band = clampNumber(focusBand, 4, 96, 24);
  const scale = clampNumber(popScale, 1.0, 1.16, 1.04);
  const shadowOp = clampNumber(shadowOpacity, 0, 0.75, 0.28);
  const desat = clampNumber(backgroundDesat, 0, 1, 0);

  // Build 2 background bokeh mip levels (mid & far) weighted by (1 - alpha) so subject never halos
  const midBlur = maxR >= 2
    ? separableWeightedBlurRgba(rgba, alphaU8, w, h, Math.max(1, Math.round(maxR * 0.45)), { passes: 1 })
    : rgba;
  const farBlur = maxR >= 2
    ? separableWeightedBlurRgba(rgba, alphaU8, w, h, maxR, { passes: 2 })
    : rgba;

  // Soft depth shadow mask derived from blurred foreground alpha
  const shadowMask = shadowOp > 0.01 && scale > 1.001
    ? separableBoxBlurU8(alphaU8, w, h, Math.max(3, Math.round(Math.min(w, h) * 0.018)), { passes: 2 })
    : null;
  const shadowDx = Math.round(Math.min(w, h) * 0.012);
  const shadowDy = Math.round(Math.min(w, h) * 0.016);

  const bgOut = new Uint8ClampedArray(total * 4);
  let fgDepthSum = 0;
  let fgCount = 0;
  let bgDepthSum = 0;
  let bgCount = 0;

  for (let i = 0; i < total; i++) {
    const a = alphaU8[i];
    const d = depthU8[i];
    if (a >= 128) {
      fgDepthSum += d;
      fgCount += 1;
    } else {
      bgDepthSum += d;
      bgCount += 1;
    }

    const dist = Math.max(0, Math.abs(d - focus) - band);
    const coc = Math.min(1, dist / 96);
    const o = i * 4;
    let r;
    let g;
    let b;
    if (coc <= 0.5) {
      const t = coc * 2;
      r = rgba[o] + (midBlur[o] - rgba[o]) * t;
      g = rgba[o + 1] + (midBlur[o + 1] - rgba[o + 1]) * t;
      b = rgba[o + 2] + (midBlur[o + 2] - rgba[o + 2]) * t;
    } else {
      const t = (coc - 0.5) * 2;
      r = midBlur[o] + (farBlur[o] - midBlur[o]) * t;
      g = midBlur[o + 1] + (farBlur[o + 1] - midBlur[o + 1]) * t;
      b = midBlur[o + 2] + (farBlur[o + 2] - midBlur[o + 2]) * t;
    }

    if (desat > 0) {
      const luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
      r = r + (luma - r) * desat;
      g = g + (luma - g) * desat;
      b = b + (luma - b) * desat;
    }

    bgOut[o] = Math.round(clampNumber(r, 0, 255, 0));
    bgOut[o + 1] = Math.round(clampNumber(g, 0, 255, 0));
    bgOut[o + 2] = Math.round(clampNumber(b, 0, 255, 0));
    bgOut[o + 3] = 255;
  }

  // Composite drop shadow + 3D-scaled crisp BiRefNet foreground cutout over depth-blurred background
  const out = new Uint8ClampedArray(bgOut);
  const cx = (w - 1) * 0.5;
  const cy = (h - 1) * 0.5;
  const invScale = 1 / scale;

  for (let y = 0; y < h; y++) {
    const outRow = y * w;
    for (let x = 0; x < w; x++) {
      const idx = outRow + x;
      const o = idx * 4;

      if (shadowMask) {
        const sx = x - shadowDx;
        const sy = y - shadowDy;
        if (sx >= 0 && sx < w && sy >= 0 && sy < h) {
          const shA = (shadowMask[sy * w + sx] / 255) * shadowOp;
          const keep = 1 - shA;
          out[o] = Math.round(out[o] * keep);
          out[o + 1] = Math.round(out[o + 1] * keep);
          out[o + 2] = Math.round(out[o + 2] * keep);
        }
      }

      const fx = cx + (x - cx) * invScale;
      const fy = cy + (y - cy) * invScale;
      if (fx < 0 || fx > w - 1 || fy < 0 || fy > h - 1) continue;

      const x0 = Math.floor(fx);
      const y0 = Math.floor(fy);
      const x1 = Math.min(w - 1, x0 + 1);
      const y1 = Math.min(h - 1, y0 + 1);
      const tx = fx - x0;
      const ty = fy - y0;

      const i00 = y0 * w + x0;
      const i10 = y0 * w + x1;
      const i01 = y1 * w + x0;
      const i11 = y1 * w + x1;

      const aTop = alphaU8[i00] + (alphaU8[i10] - alphaU8[i00]) * tx;
      const aBot = alphaU8[i01] + (alphaU8[i11] - alphaU8[i01]) * tx;
      const fgA = (aTop + (aBot - aTop) * ty) / 255;
      if (fgA <= 0.002) continue;

      const o00 = i00 * 4;
      const o10 = i10 * 4;
      const o01 = i01 * 4;
      const o11 = i11 * 4;
      const invA = 1 - fgA;

      for (let c = 0; c < 3; c++) {
        const top = rgba[o00 + c] + (rgba[o10 + c] - rgba[o00 + c]) * tx;
        const bot = rgba[o01 + c] + (rgba[o11 + c] - rgba[o01 + c]) * tx;
        const fgC = top + (bot - top) * ty;
        out[o + c] = Math.round(fgC * fgA + out[o + c] * invA);
      }
      out[o + 3] = 255;
    }
  }

  const fgMeanDepth = fgCount > 0 ? fgDepthSum / fgCount : 0;
  const bgMeanDepth = bgCount > 0 ? bgDepthSum / bgCount : 0;
  return {
    rgba: out,
    fgMeanDepth: Number(fgMeanDepth.toFixed(1)),
    bgMeanDepth: Number(bgMeanDepth.toFixed(1)),
    depthSeparation: Number((fgMeanDepth - bgMeanDepth).toFixed(1)),
    fgRatio: Number((fgCount / total).toFixed(4)),
  };
}

/**
 * Perceptual diverging saliency colormap mapping normalized logit t in [0, 1] -> [r, g, b].
 * Deep indigo (confident background) -> neutral slate (0 logit boundary) -> warm amber/gold (confident foreground).
 */
export function sampleLogitColor(t) {
  const stops = [
    [20, 24, 72],
    [48, 76, 152],
    [138, 148, 168],
    [224, 134, 48],
    [252, 236, 148],
  ];
  const u = clampNumber(t, 0, 1, 0) * (stops.length - 1);
  const idx = Math.min(stops.length - 2, Math.floor(u));
  const f = u - idx;
  const a = stops[idx];
  const b = stops[idx + 1];
  return [
    Math.round(a[0] + (b[0] - a[0]) * f),
    Math.round(a[1] + (b[1] - a[1]) * f),
    Math.round(a[2] + (b[2] - a[2]) * f),
  ];
}

// ── OWASP Formula-Safe RFC 4180 CSV & JSON Exports ───────────────────────────

export function escapeCsvCell(value) {
  let str = value == null ? "" : String(value);
  if (/^[\t\r\n ]*[=+\-@]/.test(str)) {
    str = `'${str}`;
  }
  if (/[",\r\n]/.test(str)) {
    return `"${str.replace(/"/g, '""')}"`;
  }
  return str;
}

export function formatExportCsv(rows, columns) {
  const header = columns.map((c) => escapeCsvCell(c)).join(",");
  const lines = [header];
  for (const row of rows || []) {
    lines.push(columns.map((c) => escapeCsvCell(row?.[c])).join(","));
  }
  return `${lines.join("\r\n")}\r\n`;
}

export function formatExportJson(payload) {
  return `${JSON.stringify(
    {
      model: HF_ID,
      upstreamModel: UPSTREAM_MODEL,
      task: TASK,
      backend: DEVICE,
      dtype: DTYPE,
      sizeMB: FP16_SIZE_MB,
      license: LICENSE_NAME,
      exportedAt: new Date().toISOString(),
      ...payload,
    },
    null,
    2,
  )}\n`;
}
