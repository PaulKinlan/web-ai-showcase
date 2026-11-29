// Pure math, preprocessing, nested-U 7-stage decoding, threshold/feather post-processing,
// mask IoU/Dice metrics, OWASP-safe SVG silhouette contour builder, and formula-safe CSV/JSON
// formatters for BritishWerewolf/U-2-Netp (Apache-2.0, 4.57 MB fp32 ONNX).
//
// Zero DOM dependencies — tested directly under node:test in test/u-2-netp.test.mjs.

export const MODEL_ID = "BritishWerewolf/U-2-Netp";
export const MODEL_FILE = "onnx/model.onnx";
export const MODEL_URL = `https://huggingface.co/${MODEL_ID}/resolve/main/${MODEL_FILE}`;
export const MODEL_SIZE_BYTES = 4574861;
export const MODEL_SIZE_MB = 4.57;
export const INPUT_NAME = "input.1";
export const INPUT_SIZE = 320;
export const DEVICE = "wasm";
export const DTYPE = "fp32";
export const ORT_VERSION = "1.21.0";

export const TINYCLIP_MODEL_ID = "onnx-community/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M-ONNX";
export const TINYCLIP_UPSTREAM_ID = "wkcn/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M";
export const TINYCLIP_SIZE_MB = 24.28;
export const COMBINED_MULTI_SIZE_MB = Number((MODEL_SIZE_MB + TINYCLIP_SIZE_MB).toFixed(2)); // 28.85

export const IMAGENET_MEAN = Object.freeze([0.485, 0.456, 0.406]);
export const IMAGENET_STD = Object.freeze([0.229, 0.224, 0.225]);

export const DEFAULT_THRESHOLD = 0.5;
export const DEFAULT_FEATHER = 1.5;
export const DEFAULT_SOFTNESS = 0.14;
export const DEFAULT_PAD_PCT = 8;

/**
 * All 7 nested-U output tensors emitted by BritishWerewolf/U-2-Netp (config.json output_names).
 * d0 ("1959") is the fused composite saliency map combining all 6 side-output RSU stages d1..d6.
 */
export const STAGE_META = Object.freeze([
  Object.freeze({
    id: "1959",
    key: "d0",
    label: "d0 · Fused Composite",
    short: "d0 Fused",
    block: "Fusion 1×1 Conv + Sigmoid",
    role: "Final saliency map fusing all 6 nested RSU side outputs (d1–d6).",
  }),
  Object.freeze({
    id: "1960",
    key: "d1",
    label: "d1 · Stage 1 (RSU-7)",
    short: "d1 RSU-7",
    block: "RSU-7 · 320×320",
    role: "Finest spatial decoder resolution capturing hair, edges, and fine silhouettes.",
  }),
  Object.freeze({
    id: "1961",
    key: "d2",
    label: "d2 · Stage 2 (RSU-6)",
    short: "d2 RSU-6",
    block: "RSU-6 · 160×160",
    role: "High-resolution local structure and secondary edge refinement.",
  }),
  Object.freeze({
    id: "1962",
    key: "d3",
    label: "d3 · Stage 3 (RSU-5)",
    short: "d3 RSU-5",
    block: "RSU-5 · 80×80",
    role: "Mid-scale contour extraction balancing local boundary and object context.",
  }),
  Object.freeze({
    id: "1963",
    key: "d4",
    label: "d4 · Stage 4 (RSU-4)",
    short: "d4 RSU-4",
    block: "RSU-4 · 40×40",
    role: "Object-part grouping that bridges fine edges and global shape.",
  }),
  Object.freeze({
    id: "1964",
    key: "d5",
    label: "d5 · Stage 5 (RSU-4F)",
    short: "d5 RSU-4F",
    block: "RSU-4F Dilated · 20×20",
    role: "Dilated residual U-block capturing full-object semantic silhouette.",
  }),
  Object.freeze({
    id: "1965",
    key: "d6",
    label: "d6 · Stage 6 Bottleneck",
    short: "d6 Bottleneck",
    block: "RSU-4F Bottleneck · 10×10",
    role: "Deepest dilated bottleneck predicting coarse global object location.",
  }),
]);

export const OUTPUT_NAMES = Object.freeze(STAGE_META.map((s) => s.id));

/** Rights-cleared, ledger-verified sample photographs from media/assets/. */
export const SAMPLE_ASSETS = Object.freeze([
  Object.freeze({
    id: "obj-cat",
    label: "Domestic Cat",
    file: "media/assets/obj-cat.webp",
    thumb: "media/assets/obj-cat.jpg",
    alt: "A black-and-white domestic cat sitting upright on a textured sofa indoors",
    suggestedLabels: ["domestic cat", "leather sofa", "indoor rug", "ceramic mug", "dog"],
  }),
  Object.freeze({
    id: "fashion-sneaker",
    label: "1916 Sneaker",
    file: "media/assets/fashion-sneaker.webp",
    thumb: "media/assets/fashion-sneaker.jpg",
    alt: "A white vintage 1916 Keds Champion sneaker photographed in side profile",
    suggestedLabels: ["canvas sneaker", "leather boot", "wooden bench", "sports jersey", "backpack"],
  }),
  Object.freeze({
    id: "fashion-shirt",
    label: "Sports T-Shirt",
    file: "media/assets/fashion-shirt.webp",
    thumb: "media/assets/fashion-shirt.jpg",
    alt: "A white signed South Africa netball sports T-shirt photographed flat",
    suggestedLabels: ["sports t-shirt", "denim jacket", "running shoe", "wooden table", "baseball cap"],
  }),
  Object.freeze({
    id: "dog-outdoor",
    label: "Dog Outdoors",
    file: "media/assets/dog-outdoor.webp",
    thumb: "media/assets/dog-outdoor.jpg",
    alt: "A dog standing on grass outdoors in front of a wire fence",
    suggestedLabels: ["dog", "green lawn grass", "wire fence", "domestic cat", "bicycle"],
  }),
  Object.freeze({
    id: "food-pizza",
    label: "Pizza on Plate",
    file: "media/assets/food-pizza.webp",
    thumb: "media/assets/food-pizza.jpg",
    alt: "A cooked round pizza served on a white ceramic plate beside a metal fork",
    suggestedLabels: ["round pizza", "garden salad", "wooden dining table", "sushi roll", "coffee cup"],
  }),
  Object.freeze({
    id: "bicycle-object",
    label: "City Bicycle",
    file: "media/assets/bicycle-object.webp",
    thumb: "media/assets/bicycle-object.jpg",
    alt: "A parked bicycle seen in side profile against an urban wall",
    suggestedLabels: ["bicycle", "motorcycle", "brick wall", "streetlamp", "backpack"],
  }),
]);

export const ATTRIBUTE_PRESETS = Object.freeze([
  Object.freeze({
    id: "objects",
    label: "Everyday Objects",
    labels: ["domestic cat", "dog", "canvas sneaker", "sports t-shirt", "round pizza", "bicycle"],
  }),
  Object.freeze({
    id: "materials",
    label: "Surface & Material",
    labels: ["soft fur", "woven cotton fabric", "rubber and canvas", "painted metal", "baked food"],
  }),
  Object.freeze({
    id: "commerce",
    label: "Catalog Category",
    labels: ["pet portrait", "footwear product", "apparel item", "food dish", "urban vehicle"],
  }),
]);

export function clamp(value, lo, hi) {
  const n = Number(value);
  if (!Number.isFinite(n)) return lo;
  return n < lo ? lo : n > hi ? hi : n;
}

export function validateImageDimensions(width, height) {
  const w = Math.floor(Number(width));
  const h = Math.floor(Number(height));
  if (!Number.isFinite(w) || !Number.isFinite(h) || w <= 0 || h <= 0) {
    throw new Error(`Invalid image dimensions (${width}×${height}): expected positive width and height.`);
  }
  return { width: w, height: h };
}

/**
 * Compute U-2-Netp 320×320 input layout matching preprocessor_config.json:
 *   - "letterbox" (default): keep_aspect_ratio=true, longest_edge=320, pad right/bottom to 320×320
 *   - "stretch": direct 320×320 resize (used in basics/ to compare aspect distortion)
 */
export function computeLetterboxLayout(origWidth, origHeight, targetSize = INPUT_SIZE, mode = "letterbox") {
  const { width, height } = validateImageDimensions(origWidth, origHeight);
  const size = Math.max(32, Math.floor(Number(targetSize) || INPUT_SIZE));
  const normalizedMode = mode === "stretch" ? "stretch" : "letterbox";
  if (normalizedMode === "stretch") {
    return {
      mode: "stretch",
      origWidth: width,
      origHeight: height,
      targetSize: size,
      drawW: size,
      drawH: size,
      padRight: 0,
      padBottom: 0,
      scaleX: size / width,
      scaleY: size / height,
    };
  }
  const scale = Math.min(size / width, size / height);
  const drawW = Math.max(1, Math.min(size, Math.round(width * scale)));
  const drawH = Math.max(1, Math.min(size, Math.round(height * scale)));
  return {
    mode: "letterbox",
    origWidth: width,
    origHeight: height,
    targetSize: size,
    drawW,
    drawH,
    padRight: size - drawW,
    padBottom: size - drawH,
    scaleX: drawW / width,
    scaleY: drawH / height,
  };
}

/**
 * Convert an RGBA Uint8ClampedArray of size width×height×4 into a Float32Array [1, 3, H, W]
 * normalized with ImageNet RGB mean/std per BritishWerewolf/U-2-Netp preprocessor_config.json.
 */
export function rgbaToU2NetFloat32CHW(rgba, width = INPUT_SIZE, height = INPUT_SIZE) {
  const { width: w, height: h } = validateImageDimensions(width, height);
  const plane = w * h;
  if (!rgba || rgba.length < plane * 4) {
    throw new Error(`RGBA buffer too short (${rgba?.length ?? 0} < ${plane * 4}).`);
  }
  const out = new Float32Array(3 * plane);
  const m0 = IMAGENET_MEAN[0];
  const m1 = IMAGENET_MEAN[1];
  const m2 = IMAGENET_MEAN[2];
  const invS0 = 1 / IMAGENET_STD[0];
  const invS1 = 1 / IMAGENET_STD[1];
  const invS2 = 1 / IMAGENET_STD[2];
  const inv255 = 1 / 255;

  for (let i = 0; i < plane; i++) {
    const p = i * 4;
    out[i] = (rgba[p] * inv255 - m0) * invS0;
    out[plane + i] = (rgba[p + 1] * inv255 - m1) * invS1;
    out[2 * plane + i] = (rgba[p + 2] * inv255 - m2) * invS2;
  }
  return out;
}

/**
 * Sanitize and min-max normalize a raw [1, 1, 320, 320] U-2-Netp saliency map.
 * Counts any non-finite values so telemetry can report NaN count honestly.
 */
export function normalizeSaliencyMap(raw, expectedLength = INPUT_SIZE * INPUT_SIZE) {
  const len = Math.min(raw?.length ?? 0, expectedLength);
  const data = new Float32Array(expectedLength);
  let min = Infinity;
  let max = -Infinity;
  let nanCount = 0;

  for (let i = 0; i < len; i++) {
    const v = Number(raw[i]);
    if (!Number.isFinite(v)) {
      nanCount += 1;
      data[i] = 0;
      continue;
    }
    if (v < min) min = v;
    if (v > max) max = v;
    data[i] = v;
  }
  if (!Number.isFinite(min) || !Number.isFinite(max)) {
    return { data, rawMin: 0, rawMax: 0, nanCount };
  }

  // Official U-2-Net normPRED: rescale to [0, 1] only if range is positive and outside [0, 1]
  // or compressed. Keep exact [0, 1] probabilities when already well-calibrated.
  const span = max - min;
  if (span > 1e-6 && (min < -1e-4 || max > 1 + 1e-4 || span < 0.98)) {
    const inv = 1 / span;
    for (let i = 0; i < len; i++) {
      data[i] = clamp((data[i] - min) * inv, 0, 1);
    }
  } else {
    for (let i = 0; i < len; i++) {
      data[i] = clamp(data[i], 0, 1);
    }
  }
  return { data, rawMin: min, rawMax: max, nanCount };
}

/** Quantize a [0, 1] float saliency array to Uint8Array [0..255] for compact transfer. */
export function quantizeMaskToUint8(mask) {
  const out = new Uint8Array(mask.length);
  for (let i = 0; i < mask.length; i++) {
    const v = mask[i];
    out[i] = Number.isFinite(v) ? Math.round(clamp(v, 0, 1) * 255) : 0;
  }
  return out;
}

/** Dequantize a Uint8Array [0..255] mask back to Float32Array [0..1]. */
export function dequantizeMaskToFloat32(u8) {
  const out = new Float32Array(u8.length);
  const inv = 1 / 255;
  for (let i = 0; i < u8.length; i++) {
    out[i] = u8[i] * inv;
  }
  return out;
}

/**
 * Unpad a 320×320 saliency map back to the active image region (drawW × drawH)
 * so right/bottom letterbox padding never enters metrics, cutouts, or histograms.
 */
export function extractActiveMask(mask320, layout) {
  const size = layout.targetSize || INPUT_SIZE;
  const drawW = clamp(layout.drawW, 1, size);
  const drawH = clamp(layout.drawH, 1, size);
  const out = new Float32Array(drawW * drawH);
  for (let y = 0; y < drawH; y++) {
    const srcOff = y * size;
    const dstOff = y * drawW;
    for (let x = 0; x < drawW; x++) {
      out[dstOff + x] = mask320[srcOff + x] ?? 0;
    }
  }
  return { data: out, width: drawW, height: drawH };
}

/**
 * Apply smooth threshold transfer curve + optional separable box feathering (0..6 px)
 * in real time on the active mask (0 ms — no re-inference needed!).
 */
export function applyThresholdAndFeather(
  mask,
  width,
  height,
  { threshold = DEFAULT_THRESHOLD, softness = DEFAULT_SOFTNESS, featherPx = 0 } = {},
) {
  const len = width * height;
  const t = clamp(threshold, 0.05, 0.95);
  const s = clamp(softness, 0.01, 0.45);
  const lo = Math.max(0, t - s);
  const hi = Math.min(1, t + s);
  const invSpan = hi > lo ? 1 / (hi - lo) : 1;

  const shaped = new Float32Array(len);
  for (let i = 0; i < len; i++) {
    const v = clamp(mask[i], 0, 1);
    if (v <= lo) {
      shaped[i] = 0;
    } else if (v >= hi) {
      shaped[i] = 1;
    } else {
      // Smoothstep S-curve for natural antialiased edges
      const u = (v - lo) * invSpan;
      shaped[i] = u * u * (3 - 2 * u);
    }
  }

  const radius = Math.round(clamp(featherPx, 0, 8));
  if (radius <= 0) return shaped;

  // Separable 2-pass box blur (horizontal then vertical) for O(W*H) edge feathering
  const tmp = new Float32Array(len);
  const out = new Float32Array(len);
  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) {
      const x0 = Math.max(0, x - radius);
      const x1 = Math.min(width - 1, x + radius);
      let acc = 0;
      for (let k = x0; k <= x1; k++) acc += shaped[row + k];
      tmp[row + x] = acc / (x1 - x0 + 1);
    }
  }
  for (let x = 0; x < width; x++) {
    for (let y = 0; y < height; y++) {
      const y0 = Math.max(0, y - radius);
      const y1 = Math.min(height - 1, y + radius);
      let acc = 0;
      for (let k = y0; k <= y1; k++) acc += tmp[k * width + x];
      out[y * width + x] = clamp(acc / (y1 - y0 + 1), 0, 1);
    }
  }
  return out;
}

/**
 * Compute comprehensive per-mask telemetry: foreground %, background %, soft-edge %,
 * 16-bin alpha histogram, tight bounding box (normalized 0..1), border leakage, center mean, NaNs.
 */
export function computeMaskMetrics(mask, width, height, threshold = DEFAULT_THRESHOLD) {
  const len = width * height;
  const hist = new Array(16).fill(0);
  if (!len) {
    return {
      fgPct: 0,
      bgPct: 100,
      softEdgePct: 0,
      mean: 0,
      min: 0,
      max: 0,
      nanCount: 0,
      borderMean: 0,
      centerMean: 0,
      histogram16: hist,
      bbox: { x: 0, y: 0, w: 0, h: 0, empty: true },
    };
  }

  let fg = 0;
  let bg = 0;
  let soft = 0;
  let sum = 0;
  let min = Infinity;
  let max = -Infinity;
  let nanCount = 0;
  let minX = width;
  let minY = height;
  let maxX = -1;
  let maxY = -1;
  let borderSum = 0;
  let borderN = 0;
  let centerSum = 0;
  let centerN = 0;

  const borderBand = Math.max(2, Math.round(Math.min(width, height) * 0.04));
  const cx0 = Math.floor(width * 0.3);
  const cx1 = Math.ceil(width * 0.7);
  const cy0 = Math.floor(height * 0.3);
  const cy1 = Math.ceil(height * 0.7);

  for (let y = 0; y < height; y++) {
    const row = y * width;
    const isBorderY = y < borderBand || y >= height - borderBand;
    const isCenterY = y >= cy0 && y < cy1;
    for (let x = 0; x < width; x++) {
      const raw = mask[row + x];
      if (!Number.isFinite(raw)) {
        nanCount += 1;
        continue;
      }
      const v = clamp(raw, 0, 1);
      sum += v;
      if (v < min) min = v;
      if (v > max) max = v;
      const bin = Math.min(15, Math.floor(v * 16));
      hist[bin] += 1;

      if (v >= 0.9) fg += 1;
      else if (v <= 0.1) bg += 1;
      else soft += 1;

      if (v >= threshold) {
        if (x < minX) minX = x;
        if (y < minY) minY = y;
        if (x > maxX) maxX = x;
        if (y > maxY) maxY = y;
      }

      if (isBorderY || x < borderBand || x >= width - borderBand) {
        borderSum += v;
        borderN += 1;
      }
      if (isCenterY && x >= cx0 && x < cx1) {
        centerSum += v;
        centerN += 1;
      }
    }
  }

  const valid = Math.max(1, len - nanCount);
  const empty = maxX < minX || maxY < minY;
  const bbox = empty
    ? { x: 0, y: 0, w: 0, h: 0, empty: true }
    : {
        x: minX / width,
        y: minY / height,
        w: (maxX - minX + 1) / width,
        h: (maxY - minY + 1) / height,
        empty: false,
      };

  return {
    fgPct: Number(((fg / valid) * 100).toFixed(1)),
    bgPct: Number(((bg / valid) * 100).toFixed(1)),
    softEdgePct: Number(((soft / valid) * 100).toFixed(1)),
    mean: Number((sum / valid).toFixed(4)),
    min: Number((Number.isFinite(min) ? min : 0).toFixed(4)),
    max: Number((Number.isFinite(max) ? max : 0).toFixed(4)),
    nanCount,
    borderMean: Number((borderSum / Math.max(1, borderN)).toFixed(4)),
    centerMean: Number((centerSum / Math.max(1, centerN)).toFixed(4)),
    histogram16: hist,
    bbox,
  };
}

/**
 * Compute binary IoU, Dice, Precision, Recall, and mean absolute difference (MAD)
 * between two equal-length saliency masks.
 */
export function computeMaskIoU(maskA, maskB, threshold = DEFAULT_THRESHOLD) {
  const len = Math.min(maskA?.length ?? 0, maskB?.length ?? 0);
  if (!len) {
    return { iou: 0, dice: 0, precision: 0, recall: 0, tp: 0, fp: 0, fn: 0, mad: 0 };
  }
  let tp = 0;
  let fp = 0;
  let fn = 0;
  let absSum = 0;
  for (let i = 0; i < len; i++) {
    const a = clamp(maskA[i], 0, 1);
    const b = clamp(maskB[i], 0, 1);
    absSum += Math.abs(a - b);
    const ba = a >= threshold;
    const bb = b >= threshold;
    if (ba && bb) tp += 1;
    else if (ba && !bb) fn += 1;
    else if (!ba && bb) fp += 1;
  }
  const union = tp + fp + fn;
  const iou = union > 0 ? tp / union : 1;
  const diceDenom = 2 * tp + fp + fn;
  const dice = diceDenom > 0 ? (2 * tp) / diceDenom : 1;
  const precision = tp + fp > 0 ? tp / (tp + fp) : 1;
  const recall = tp + fn > 0 ? tp / (tp + fn) : 1;
  return {
    iou: Number(iou.toFixed(4)),
    dice: Number(dice.toFixed(4)),
    precision: Number(precision.toFixed(4)),
    recall: Number(recall.toFixed(4)),
    tp,
    fp,
    fn,
    mad: Number((absSum / len).toFixed(4)),
  };
}

/**
 * Compute integer pixel tight-crop rectangle with optional padding and square framing.
 */
export function computeTightCropBox(
  bbox,
  origWidth,
  origHeight,
  { padPct = DEFAULT_PAD_PCT, square = false } = {},
) {
  const { width, height } = validateImageDimensions(origWidth, origHeight);
  if (!bbox || bbox.empty || bbox.w <= 0 || bbox.h <= 0) {
    return { x: 0, y: 0, w: width, h: height, empty: true };
  }
  let x0 = Math.floor(bbox.x * width);
  let y0 = Math.floor(bbox.y * height);
  let x1 = Math.ceil((bbox.x + bbox.w) * width);
  let y1 = Math.ceil((bbox.y + bbox.h) * height);

  const bw = Math.max(1, x1 - x0);
  const bh = Math.max(1, y1 - y0);
  const padRatio = clamp(padPct, 0, 40) / 100;
  const padX = Math.round(bw * padRatio);
  const padY = Math.round(bh * padRatio);

  x0 = Math.max(0, x0 - padX);
  y0 = Math.max(0, y0 - padY);
  x1 = Math.min(width, x1 + padX);
  y1 = Math.min(height, y1 + padY);

  let cw = Math.max(1, x1 - x0);
  let ch = Math.max(1, y1 - y0);

  if (square) {
    const side = Math.min(Math.max(cw, ch), Math.max(width, height));
    const cx = x0 + cw / 2;
    const cy = y0 + ch / 2;
    const clampedSide = Math.min(side, width, height);
    x0 = Math.round(clamp(cx - clampedSide / 2, 0, Math.max(0, width - clampedSide)));
    y0 = Math.round(clamp(cy - clampedSide / 2, 0, Math.max(0, height - clampedSide)));
    cw = Math.max(1, Math.min(width - x0, Math.round(clampedSide)));
    ch = Math.max(1, Math.min(height - y0, Math.round(clampedSide)));
  }

  return { x: x0, y: y0, w: cw, h: ch, empty: false };
}

/** Escape text safely for XML/SVG text nodes and attributes (OWASP-safe). */
export function escapeXml(value) {
  return String(value ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

/**
 * Build an OWASP-safe static vector SVG silhouette from a saliency mask via horizontal
 * scanline run-length encoding (pure numeric coordinates, zero scripts/event handlers).
 */
export function buildMaskSvgDocument(
  mask,
  width,
  height,
  { threshold = DEFAULT_THRESHOLD, title = "U-2-Netp Salient Silhouette", step = 2 } = {},
) {
  const { width: w, height: h } = validateImageDimensions(width, height);
  const stride = Math.max(1, Math.min(8, Math.floor(Number(step) || 2)));
  const thresh = clamp(threshold, 0.05, 0.95);
  const segments = [];

  for (let y = 0; y < h; y += stride) {
    const row = y * w;
    let runStart = -1;
    for (let x = 0; x <= w; x++) {
      const inside = x < w && (mask[row + x] ?? 0) >= thresh;
      if (inside && runStart < 0) {
        runStart = x;
      } else if (!inside && runStart >= 0) {
        const runW = x - runStart;
        const rectH = Math.min(stride, h - y);
        segments.push(`M${runStart} ${y}h${runW}v${rectH}h-${runW}Z`);
        runStart = -1;
      }
    }
  }

  const safeTitle = escapeXml(title);
  const pathData = segments.join("");
  return [
    `<?xml version="1.0" encoding="UTF-8"?>`,
    `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${w} ${h}" width="${w}" height="${h}" role="img" aria-label="${safeTitle}">`,
    `  <title>${safeTitle}</title>`,
    `  <path fill="currentColor" d="${pathData}"/>`,
    `</svg>`,
  ].join("\n");
}

/** Parse comma/newline-separated candidate labels for TinyCLIP multi-model stage. */
export function parseCandidateLabels(raw) {
  const seen = new Set();
  const out = [];
  for (const part of String(raw ?? "").split(/[\n,;]+/)) {
    const clean = part.trim().replace(/\s+/g, " ");
    if (!clean) continue;
    const key = clean.toLowerCase();
    if (seen.has(key)) continue;
    seen.add(key);
    out.push(clean);
  }
  return out;
}

/** OWASP formula-injection-safe CSV cell encoder. */
export function csvCell(value) {
  let s = String(value ?? "");
  if (/^[\t\r\n ]*[=+\-@\t\r]/.test(s)) {
    s = `'${s}`;
  }
  if (/[",\r\n]/.test(s)) {
    return `"${s.replace(/"/g, '""')}"`;
  }
  return s;
}

export function formatCsvRows(headers, rows) {
  const lines = [headers.map(csvCell).join(",")];
  for (const row of rows) {
    lines.push(row.map(csvCell).join(","));
  }
  return lines.join("\n") + "\n";
}

export function formatStagesCsv(stageRows) {
  return formatCsvRows(
    ["stage_key", "tensor_name", "block", "fg_pct", "soft_edge_pct", "border_mean", "iou_vs_d0", "dice_vs_d0", "mad_vs_d0"],
    stageRows.map((r) => [
      r.key,
      r.id,
      r.block,
      r.fgPct,
      r.softEdgePct,
      r.borderMean,
      r.iouVsD0,
      r.diceVsD0,
      r.madVsD0,
    ]),
  );
}

export function formatBatchCsv(items) {
  return formatCsvRows(
    ["name", "width", "height", "crop_x", "crop_y", "crop_w", "crop_h", "fg_pct", "soft_edge_pct", "infer_ms", "nan_count", "status"],
    items.map((it) => [
      it.name,
      it.origWidth ?? "",
      it.origHeight ?? "",
      it.crop?.x ?? "",
      it.crop?.y ?? "",
      it.crop?.w ?? "",
      it.crop?.h ?? "",
      it.metrics?.fgPct ?? "",
      it.metrics?.softEdgePct ?? "",
      it.inferMs ?? "",
      it.nanCount ?? "",
      it.status ?? "",
    ]),
  );
}

export function formatRobustnessCsv(rows) {
  return formatCsvRows(
    ["condition", "scale_pct", "occlusion_pct", "noise_sigma", "brightness_pct", "iou_vs_clean", "dice_vs_clean", "mad_vs_clean", "fg_pct", "infer_ms"],
    rows.map((r) => [
      r.label,
      r.scalePct,
      r.occlusionPct,
      r.noiseSigma,
      r.brightnessPct,
      r.iou,
      r.dice,
      r.mad,
      r.fgPct,
      r.inferMs,
    ]),
  );
}

export function formatMultiModelCsv(rows) {
  return formatCsvRows(
    ["label", "full_scene_prob", "isolated_cutout_prob", "prob_delta", "full_scene_cosine", "isolated_cutout_cosine", "cosine_delta"],
    rows.map((r) => [
      r.label,
      r.fullProb,
      r.cutoutProb,
      r.probDelta,
      r.fullCosine,
      r.cutoutCosine,
      r.cosineDelta,
    ]),
  );
}
