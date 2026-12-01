// SAM 3 Tracker — Pure Browser-Free Core Math, Metadata, Geometry, Tracking,
// Compositing, Prompt Robustness, RT-DETRv2 Box Bridge, PKZIP, and Formula-Safe Exports.
// Imported by sam3.js, all 5 route pages, and Node 22 unit tests (zero DOM access at top level).

export const SLUG = "sam3-tracker-onnx";
export const NAME = "SAM 3 Tracker";
export const UPSTREAM_MODEL = "facebook/sam3";
export const ONNX_REPO = "onnx-community/sam3-tracker-ONNX";
export const TASK = "mask-generation";
export const MODALITY = "vision";
export const FAMILY = "sam3-tracker";
export const MODEL_TYPE = "sam3_tracker";
export const ARCHITECTURE = "Sam3TrackerModel";
export const LICENSE_NAME = "Meta SAM License (gated upstream; public community ONNX mirror)";
export const TRANSFORMERS_VERSION = "4.3.2";

// Exact Hugging Face Hub byte totals verified via /api/models/onnx-community/sam3-tracker-ONNX?blobs=true
export const CONFIG_BYTES = 5078;
export const PREPROCESSOR_BYTES = 702;
export const PROCESSOR_BYTES = 889;
export const SHARED_CONFIG_BYTES = CONFIG_BYTES + PREPROCESSOR_BYTES + PROCESSOR_BYTES; // 6,669 B

export const WEBGPU_DTYPE = "q4f16";
export const WEBGPU_VISION_ONNX_BYTES = 1307816;
export const WEBGPU_VISION_DATA_BYTES = 295622656;
export const WEBGPU_DECODER_ONNX_BYTES = 243598;
export const WEBGPU_DECODER_DATA_BYTES = 5121024;
export const WEBGPU_TOTAL_BYTES =
  WEBGPU_VISION_ONNX_BYTES +
  WEBGPU_VISION_DATA_BYTES +
  WEBGPU_DECODER_ONNX_BYTES +
  WEBGPU_DECODER_DATA_BYTES +
  SHARED_CONFIG_BYTES; // 302,301,763 B
export const WEBGPU_SIZE_MB = 302.3;

export const WASM_DTYPE = "q4";
export const WASM_VISION_ONNX_BYTES = 1320396;
export const WASM_VISION_DATA_BYTES = 368954368;
export const WASM_DECODER_ONNX_BYTES = 226444;
export const WASM_DECODER_DATA_BYTES = 8244224;
export const WASM_TOTAL_BYTES =
  WASM_VISION_ONNX_BYTES +
  WASM_VISION_DATA_BYTES +
  WASM_DECODER_ONNX_BYTES +
  WASM_DECODER_DATA_BYTES +
  SHARED_CONFIG_BYTES; // 378,752,101 B
export const WASM_SIZE_MB = 378.8;

export const BNB4_SIZE_MB = 350.7;
export const INT8_SIZE_MB = 538.7;
export const FP16_SIZE_MB = 947.2;
export const FP32_SIZE_MB = 1893.0;

// Verified SAM 3 Tracker vision_config + mask_decoder_config parameters
export const INPUT_IMAGE_SIZE = 1008;
export const PATCH_SIZE = 14;
export const VIT_LAYERS = 32;
export const VIT_HIDDEN_SIZE = 1024;
export const VIT_HEADS = 16;
export const FPN_HIDDEN_SIZE = 256;
export const FPN_FEATURE_SIZES = Object.freeze([
  Object.freeze([288, 288]),
  Object.freeze([144, 144]),
  Object.freeze([72, 72]),
]);
export const MASK_OUTPUT_SIZE = 288;
export const NUM_MULTIMASK_OUTPUTS = 3;
export const IMAGE_MEAN = Object.freeze([0.5, 0.5, 0.5]);
export const IMAGE_STD = Object.freeze([0.5, 0.5, 0.5]);

// Stage 1 / Multi-model partner: built models/rtdetr-v2-r18vd/worker.js
export const RTDETR_SLUG = "rtdetr-v2-r18vd";
export const RTDETR_UPSTREAM = "PekingU/rtdetr_v2_r18vd";
export const RTDETR_ONNX_REPO = "onnx-community/rtdetr_v2_r18vd-ONNX";
export const RTDETR_SIZE_MB = 21;
export const RTDETR_DTYPE = "q8";
export const RTDETR_LICENSE = "Apache-2.0";
export const COMBINED_WEBGPU_MB = 323.3;
export const COMBINED_WASM_MB = 399.8;

export const MAX_STAGE_EDGE = 768;
export const BURST_STAGE_WIDTH = 640;
export const BURST_STAGE_HEIGHT = 400;
export const DEFAULT_BURST_FRAMES = 6;
export const MAX_BURST_FRAMES = 10;

export const EFFECT_MODES = Object.freeze([
  Object.freeze({
    id: "mask-overlay",
    label: "SAM 3 Mask",
    description: "Translucent indigo mask fill with a crisp 1px silhouette contour.",
  }),
  Object.freeze({
    id: "cutout",
    label: "Transparent Cutout",
    description: "Lift the segmented subject onto lossless RGBA transparency.",
  }),
  Object.freeze({
    id: "color-pop",
    label: "Color Pop",
    description: "Keep the tracked subject in vivid color over a dimmed monochrome background.",
  }),
  Object.freeze({
    id: "privacy-blur",
    label: "Privacy Blur",
    description: "Smooth 2-pass blur over the segmented region (or invert for background bokeh).",
  }),
]);

// 4 rights-cleared, zero-person Wikimedia Commons assets reused from media/assets/* (zero new rasters).
export const STARTER_SCENES = Object.freeze([
  Object.freeze({
    id: "bicycle-object",
    label: "Snow Bicycle",
    subtitle: "Thin spokes & frame",
    subjectName: "Yellow mountain bike",
    assetPath: "media/assets/bicycle-object.webp",
    fallbackPath: "media/assets/bicycle-object.jpg",
    width: 1600,
    height: 1200,
    license: "Public-Domain",
    attribution: "Ingolfson — Mountain Bike In The Snow.jpg — via Wikimedia Commons — Public domain",
    sourceUrl: "https://commons.wikimedia.org/wiki/File%3AMountain_Bike_In_The_Snow.jpg",
    alt: "Yellow mountain bike leaning against snow with crisp frame tubes and spoke geometry",
    defaultPoint: Object.freeze({ x: 0.48, y: 0.45, label: 1 }),
    multiPoints: Object.freeze([
      Object.freeze({ x: 0.48, y: 0.45, label: 1 }),
      Object.freeze({ x: 0.28, y: 0.62, label: 1 }),
      Object.freeze({ x: 0.72, y: 0.58, label: 1 }),
    ]),
    negativePoints: Object.freeze([
      Object.freeze({ x: 0.48, y: 0.45, label: 1 }),
      Object.freeze({ x: 0.28, y: 0.62, label: 1 }),
      Object.freeze({ x: 0.50, y: 0.56, label: 0 }),
      Object.freeze({ x: 0.14, y: 0.20, label: 0 }),
    ]),
    defaultBox: Object.freeze([0.11, 0.14, 0.89, 0.87]),
    burstSeedPoints: Object.freeze([
      Object.freeze({ x: 0.46, y: 0.34, label: 1 }),
      Object.freeze({ x: 0.33, y: 0.52, label: 1 }),
      Object.freeze({ x: 0.71, y: 0.50, label: 1 }),
    ]),
    burstSeedBox: Object.freeze([0.09, 0.08, 0.91, 0.83]),
    motionProfile: Object.freeze({
      startScale: 1.12,
      endScale: 1.24,
      startPanX: 0.36,
      endPanX: 0.64,
      startPanY: 0.44,
      endPanY: 0.54,
    }),
  }),
  Object.freeze({
    id: "obj-cat",
    label: "Sofa Cat",
    subtitle: "Fur, ears & whiskers",
    subjectName: "Black-and-white domestic cat",
    assetPath: "media/assets/obj-cat.webp",
    fallbackPath: "media/assets/obj-cat.jpg",
    width: 1200,
    height: 1600,
    license: "CC-BY-SA-4.0",
    attribution: "Smirkybec — Female cat sitting down on sofa.jpg — via Wikimedia Commons — CC BY-SA 4.0",
    sourceUrl: "https://commons.wikimedia.org/wiki/File:Female_cat_sitting_down_on_sofa.jpg",
    alt: "Black-and-white domestic cat sitting upright on a textured sofa cushion",
    defaultPoint: Object.freeze({ x: 0.44, y: 0.48, label: 1 }),
    multiPoints: Object.freeze([
      Object.freeze({ x: 0.50, y: 0.28, label: 1 }),
      Object.freeze({ x: 0.36, y: 0.52, label: 1 }),
      Object.freeze({ x: 0.64, y: 0.56, label: 1 }),
    ]),
    negativePoints: Object.freeze([
      Object.freeze({ x: 0.44, y: 0.48, label: 1 }),
      Object.freeze({ x: 0.62, y: 0.56, label: 1 }),
      Object.freeze({ x: 0.14, y: 0.50, label: 0 }),
      Object.freeze({ x: 0.86, y: 0.55, label: 0 }),
    ]),
    defaultBox: Object.freeze([0.14, 0.08, 0.86, 0.90]),
    burstSeedPoints: Object.freeze([
      Object.freeze({ x: 0.52, y: 0.46, label: 1 }),
    ]),
    burstSeedBox: Object.freeze([0.14, 0.10, 0.86, 0.90]),
    motionProfile: Object.freeze({
      startScale: 1.06,
      endScale: 1.18,
      startPanX: 0.42,
      endPanX: 0.58,
      startPanY: 0.34,
      endPanY: 0.48,
    }),
  }),
  Object.freeze({
    id: "city-street",
    label: "Évora Street",
    subtitle: "Multi-object alley & cars",
    subjectName: "Parked street vehicle",
    assetPath: "media/assets/city-street.webp",
    fallbackPath: "media/assets/city-street.jpg",
    width: 1063,
    height: 1600,
    license: "CC-BY-2.0",
    attribution: "Ken & Nyetta — Evora Street Scene - Apr 2011.jpg — via Wikimedia Commons — CC BY 2.0",
    sourceUrl: "https://commons.wikimedia.org/wiki/File%3AEvora_Street_Scene_-_Apr_2011.jpg",
    alt: "Narrow historic cobblestone street in Evora lined with whitewashed buildings and parked cars",
    defaultPoint: Object.freeze({ x: 0.52, y: 0.68, label: 1 }),
    multiPoints: Object.freeze([
      Object.freeze({ x: 0.52, y: 0.68, label: 1 }),
      Object.freeze({ x: 0.44, y: 0.72, label: 1 }),
      Object.freeze({ x: 0.60, y: 0.66, label: 1 }),
    ]),
    negativePoints: Object.freeze([
      Object.freeze({ x: 0.52, y: 0.68, label: 1 }),
      Object.freeze({ x: 0.20, y: 0.30, label: 0 }),
      Object.freeze({ x: 0.84, y: 0.35, label: 0 }),
    ]),
    defaultBox: Object.freeze([0.30, 0.55, 0.75, 0.83]),
    burstSeedPoints: Object.freeze([
      Object.freeze({ x: 0.52, y: 0.62, label: 1 }),
    ]),
    burstSeedBox: Object.freeze([0.28, 0.48, 0.76, 0.84]),
    motionProfile: Object.freeze({
      startScale: 1.08,
      endScale: 1.20,
      startPanX: 0.40,
      endPanX: 0.60,
      startPanY: 0.54,
      endPanY: 0.64,
    }),
  }),
  Object.freeze({
    id: "mountain-landscape",
    label: "Alpine Valley",
    subtitle: "Layered ridge & pines",
    subjectName: "Foreground valley ridge",
    assetPath: "media/assets/mountain-landscape.webp",
    fallbackPath: "media/assets/mountain-landscape.jpg",
    width: 1600,
    height: 893,
    license: "CC-BY-SA-3.0",
    attribution: "KennyOMG — Pahalgam Valley.jpg — via Wikimedia Commons — CC BY-SA 3.0",
    sourceUrl: "https://commons.wikimedia.org/wiki/File%3APahalgam_Valley.jpg",
    alt: "Pahalgam Valley mountain landscape with evergreen conifers, river valley, and snow-dusted peaks",
    defaultPoint: Object.freeze({ x: 0.50, y: 0.36, label: 1 }),
    multiPoints: Object.freeze([
      Object.freeze({ x: 0.34, y: 0.34, label: 1 }),
      Object.freeze({ x: 0.52, y: 0.36, label: 1 }),
      Object.freeze({ x: 0.68, y: 0.34, label: 1 }),
    ]),
    negativePoints: Object.freeze([
      Object.freeze({ x: 0.50, y: 0.36, label: 1 }),
      Object.freeze({ x: 0.50, y: 0.10, label: 0 }),
      Object.freeze({ x: 0.50, y: 0.85, label: 0 }),
    ]),
    defaultBox: Object.freeze([0.08, 0.18, 0.92, 0.58]),
    burstSeedPoints: Object.freeze([
      Object.freeze({ x: 0.50, y: 0.40, label: 1 }),
    ]),
    burstSeedBox: Object.freeze([0.08, 0.18, 0.92, 0.62]),
    motionProfile: Object.freeze({
      startScale: 1.10,
      endScale: 1.24,
      startPanX: 0.34,
      endPanX: 0.66,
      startPanY: 0.42,
      endPanY: 0.56,
    }),
  }),
]);

export const PROMPT_AUDIT_SPECS = Object.freeze([
  Object.freeze({
    id: "single-point",
    label: "1-Point Center",
    kind: "cached-prompt",
    description: "Minimal single foreground click — measures raw 3-mask scale ambiguity.",
  }),
  Object.freeze({
    id: "multi-point",
    label: "Multi-Point (+3 FG)",
    kind: "cached-prompt",
    description: "Three spatially distributed foreground clicks anchoring the whole object.",
  }),
  Object.freeze({
    id: "negative-point",
    label: "Negative Refinement (+FG/−BG)",
    kind: "cached-prompt",
    description: "Combines foreground clicks with explicit background exclusion points.",
  }),
  Object.freeze({
    id: "tight-box",
    label: "Tight Box (Reference)",
    kind: "cached-prompt",
    description: "Full bounding box prompt establishing the geometric reference silhouette.",
  }),
  Object.freeze({
    id: "occluded-frame",
    label: "Occluded Frame (Box + FG)",
    kind: "occluded-reencode",
    description: "Re-encodes the scene with an 18% vertical occluder bar slicing across the target.",
  }),
]);

export function clamp(value, min, max) {
  return Math.max(min, Math.min(max, value));
}

export function getStarterScene(id) {
  return STARTER_SCENES.find((s) => s.id === id) || STARTER_SCENES[0];
}

export function getEffectMode(id) {
  return EFFECT_MODES.find((e) => e.id === id) || EFFECT_MODES[0];
}

export function validateImageDimensions(width, height) {
  const w = Math.floor(Number(width) || 0);
  const h = Math.floor(Number(height) || 0);
  if (!Number.isFinite(w) || !Number.isFinite(h) || w <= 0 || h <= 0) {
    return { ok: false, width: 0, height: 0, error: "Image dimensions must be positive integers." };
  }
  if (w > 16384 || h > 16384) {
    return { ok: false, width: w, height: h, error: `Image dimensions ${w}x${h} exceed 16384px limit.` };
  }
  return { ok: true, width: w, height: h, error: "" };
}

export function computeBoundedDimensions(srcW, srcH, maxEdge = MAX_STAGE_EDGE) {
  const check = validateImageDimensions(srcW, srcH);
  if (!check.ok) return { width: 0, height: 0, scale: 0 };
  const cap = Math.max(64, Math.floor(Number(maxEdge) || MAX_STAGE_EDGE));
  const longest = Math.max(check.width, check.height);
  if (longest <= cap) {
    return { width: check.width, height: check.height, scale: 1 };
  }
  const scale = cap / longest;
  return {
    width: Math.max(16, Math.round(check.width * scale)),
    height: Math.max(16, Math.round(check.height * scale)),
    scale,
  };
}

export function computeBurstFrameRect(
  frameIndex,
  frameCount,
  motionProfile,
  srcW,
  srcH,
  outW = BURST_STAGE_WIDTH,
  outH = BURST_STAGE_HEIGHT,
) {
  const count = Math.max(1, Math.floor(frameCount || 1));
  const idx = clamp(Math.floor(frameIndex || 0), 0, count - 1);
  const t = count === 1 ? 0 : idx / (count - 1);
  const ease = t < 0.5 ? 2 * t * t : 1 - Math.pow(-2 * t + 2, 2) / 2;

  const p = motionProfile || {
    startScale: 1.1,
    endScale: 1.22,
    startPanX: 0.38,
    endPanX: 0.62,
    startPanY: 0.45,
    endPanY: 0.55,
  };
  const scale = p.startScale + (p.endScale - p.startScale) * ease;
  const panX = p.startPanX + (p.endPanX - p.startPanX) * ease;
  const panY = p.startPanY + (p.endPanY - p.startPanY) * ease;

  const targetAspect = outW / outH;
  const srcAspect = srcW / srcH;

  let baseW;
  let baseH;
  if (srcAspect >= targetAspect) {
    baseH = srcH;
    baseW = srcH * targetAspect;
  } else {
    baseW = srcW;
    baseH = srcW / targetAspect;
  }

  const sw = clamp(baseW / scale, 16, srcW);
  const sh = clamp(baseH / scale, 16, srcH);
  const maxX = Math.max(0, srcW - sw);
  const maxY = Math.max(0, srcH - sh);
  const sx = clamp(maxX * panX, 0, maxX);
  const sy = clamp(maxY * panY, 0, maxY);

  return { sx, sy, sw, sh, t, ease, scale };
}

export function rgbaToLumaUint8(rgba, width, height) {
  const len = width * height;
  const out = new Uint8Array(len);
  for (let i = 0; i < len; i++) {
    const j = i * 4;
    out[i] = (rgba[j] * 77 + rgba[j + 1] * 150 + rgba[j + 2] * 29) >> 8;
  }
  return out;
}

export function estimateFrameMotionShift(
  prevLuma,
  currLuma,
  width,
  height,
  prevBbox,
  searchRadius = 48,
) {
  if (!prevLuma || !currLuma || !prevBbox || prevBbox.length !== 4) {
    return { dx: 0, dy: 0, sad: 0 };
  }
  const [rawX1, rawY1, rawX2, rawY2] = prevBbox;
  const x1 = clamp(Math.floor(rawX1), 2, width - 4);
  const y1 = clamp(Math.floor(rawY1), 2, height - 4);
  const x2 = clamp(Math.ceil(rawX2), x1 + 4, width - 2);
  const y2 = clamp(Math.ceil(rawY2), y1 + 4, height - 2);

  const bw = x2 - x1;
  const bh = y2 - y1;
  const stepX = Math.max(2, Math.floor(bw / 16));
  const stepY = Math.max(2, Math.floor(bh / 16));

  function evalShift(dx, dy) {
    let sum = 0;
    let count = 0;
    for (let y = y1; y <= y2; y += stepY) {
      const ny = y + dy;
      if (ny < 0 || ny >= height) continue;
      const rowA = y * width;
      const rowB = ny * width;
      for (let x = x1; x <= x2; x += stepX) {
        const nx = x + dx;
        if (nx < 0 || nx >= width) continue;
        sum += Math.abs(prevLuma[rowA + x] - currLuma[rowB + nx]);
        count += 1;
      }
    }
    return count > 0 ? sum / count : Number.POSITIVE_INFINITY;
  }

  let bestDx = 0;
  let bestDy = 0;
  let bestSad = evalShift(0, 0);

  const r = Math.max(6, Math.floor(searchRadius));
  for (let dy = -r; dy <= r; dy += 6) {
    for (let dx = -r; dx <= r; dx += 6) {
      const sad = evalShift(dx, dy);
      if (sad < bestSad - 0.15) {
        bestSad = sad;
        bestDx = dx;
        bestDy = dy;
      }
    }
  }

  const midDx = bestDx;
  const midDy = bestDy;
  for (let dy = midDy - 6; dy <= midDy + 6; dy += 2) {
    for (let dx = midDx - 6; dx <= midDx + 6; dx += 2) {
      const sad = evalShift(dx, dy);
      if (sad < bestSad - 0.05) {
        bestSad = sad;
        bestDx = dx;
        bestDy = dy;
      }
    }
  }

  const fineDx = bestDx;
  const fineDy = bestDy;
  for (let dy = fineDy - 2; dy <= fineDy + 2; dy += 1) {
    for (let dx = fineDx - 2; dx <= fineDx + 2; dx += 1) {
      const sad = evalShift(dx, dy);
      if (sad < bestSad - 0.01) {
        bestSad = sad;
        bestDx = dx;
        bestDy = dy;
      }
    }
  }

  return { dx: bestDx, dy: bestDy, sad: Number(bestSad.toFixed(2)) };
}

// Show-code target for basics/index.html (plain function declaration -> vm.Script balanced).
function extractMaskMetrics(maskU8, width, height, threshold = 128) {
  const total = width * height;
  let areaPx = 0;
  let sumX = 0;
  let sumY = 0;
  let minX = width;
  let minY = height;
  let maxX = -1;
  let maxY = -1;

  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) {
      if (maskU8[row + x] >= threshold) {
        areaPx += 1;
        sumX += x;
        sumY += y;
        if (x < minX) minX = x;
        if (y < minY) minY = y;
        if (x > maxX) maxX = x;
        if (y > maxY) maxY = y;
      }
    }
  }

  if (areaPx === 0) {
    return {
      areaPx: 0,
      areaRatio: 0,
      centroid: null,
      bbox: null,
      anchors: [],
    };
  }

  const cx = Math.round(sumX / areaPx);
  const cy = Math.round(sumY / areaPx);
  const bbox = [minX, minY, maxX, maxY];

  const anchors = [];
  const bw = Math.max(1, maxX - minX);
  const bh = Math.max(1, maxY - minY);
  const targetSpots = [
    [cx, cy],
    [Math.round(minX + bw * 0.32), Math.round(minY + bh * 0.42)],
    [Math.round(minX + bw * 0.68), Math.round(minY + bh * 0.58)],
  ];

  for (const [tx, ty] of targetSpots) {
    let bestX = -1;
    let bestY = -1;
    let bestDistSq = Number.POSITIVE_INFINITY;
    const step = Math.max(2, Math.floor(Math.min(bw, bh) / 20));
    for (let y = minY; y <= maxY; y += step) {
      const row = y * width;
      for (let x = minX; x <= maxX; x += step) {
        if (maskU8[row + x] < threshold) continue;
        const interior =
          x > 0 && x < width - 1 && y > 0 && y < height - 1 &&
          maskU8[row + x - 1] >= threshold &&
          maskU8[row + x + 1] >= threshold &&
          maskU8[row - width + x] >= threshold &&
          maskU8[row + width + x] >= threshold;
        const dSq = (x - tx) * (x - tx) + (y - ty) * (y - ty) + (interior ? 0 : 120);
        if (dSq < bestDistSq) {
          bestDistSq = dSq;
          bestX = x;
          bestY = y;
        }
      }
    }
    if (bestX >= 0) {
      const dup = anchors.some(
        (a) => Math.hypot(a.x - bestX, a.y - bestY) < Math.max(10, Math.min(bw, bh) * 0.14),
      );
      if (!dup) anchors.push({ x: bestX, y: bestY, label: 1 });
    }
  }

  return {
    areaPx,
    areaRatio: Number((areaPx / total).toFixed(4)),
    centroid: [cx, cy],
    bbox,
    anchors,
  };
}

// Show-code target for practical/index.html (plain function declaration -> vm.Script balanced).
function derivePropagatedPrompts(metrics, width, height, dx = 0, dy = 0, boxPadPx = 6) {
  if (!metrics || !metrics.bbox || metrics.areaPx === 0) {
    return null;
  }
  const [x1, y1, x2, y2] = metrics.bbox;
  const nx1 = Math.max(0.005, Math.min(0.98, (x1 + dx - boxPadPx) / width));
  const ny1 = Math.max(0.005, Math.min(0.98, (y1 + dy - boxPadPx) / height));
  const nx2 = Math.max(nx1 + 0.015, Math.min(0.995, (x2 + dx + boxPadPx) / width));
  const ny2 = Math.max(ny1 + 0.015, Math.min(0.995, (y2 + dy + boxPadPx) / height));

  const srcAnchors = metrics.anchors && metrics.anchors.length > 0
    ? metrics.anchors
    : [{ x: metrics.centroid[0], y: metrics.centroid[1], label: 1 }];

  const points = srcAnchors.map((pt) => ({
    x: Number(Math.max(0.01, Math.min(0.99, (pt.x + dx) / width)).toFixed(4)),
    y: Number(Math.max(0.01, Math.min(0.99, (pt.y + dy) / height)).toFixed(4)),
    label: pt.label ?? 1,
  }));

  return {
    points,
    box: [
      Number(nx1.toFixed(4)),
      Number(ny1.toFixed(4)),
      Number(nx2.toFixed(4)),
      Number(ny2.toFixed(4)),
    ],
  };
}

// Show-code target for wild/index.html (plain function declaration -> vm.Script balanced).
function computeMaskIoU(maskA, maskB, threshold = 128) {
  if (!maskA || !maskB || maskA.length !== maskB.length || maskA.length === 0) {
    return { iou: 0, dice: 0, intersection: 0, union: 0, areaA: 0, areaB: 0 };
  }
  let intersection = 0;
  let union = 0;
  let areaA = 0;
  let areaB = 0;
  for (let i = 0; i < maskA.length; i++) {
    const a = maskA[i] >= threshold;
    const b = maskB[i] >= threshold;
    if (a) areaA += 1;
    if (b) areaB += 1;
    if (a && b) intersection += 1;
    if (a || b) union += 1;
  }
  const iou = union > 0 ? intersection / union : 0;
  const dice = areaA + areaB > 0 ? (2 * intersection) / (areaA + areaB) : 0;
  return {
    iou: Number(iou.toFixed(4)),
    dice: Number(dice.toFixed(4)),
    intersection,
    union,
    areaA,
    areaB,
  };
}

// Show-code target for multi-model/index.html (plain function declaration -> vm.Script balanced).
function normalizeDetectorBox(detBox, imgWidth, imgHeight, padFraction = 0.015) {
  if (!detBox || imgWidth <= 0 || imgHeight <= 0) {
    return null;
  }
  const rawX1 = Number(detBox.xmin);
  const rawY1 = Number(detBox.ymin);
  const rawX2 = Number(detBox.xmax);
  const rawY2 = Number(detBox.ymax);
  if (
    !Number.isFinite(rawX1) ||
    !Number.isFinite(rawY1) ||
    !Number.isFinite(rawX2) ||
    !Number.isFinite(rawY2)
  ) {
    return null;
  }
  const padX = (rawX2 - rawX1) * padFraction;
  const padY = (rawY2 - rawY1) * padFraction;
  const x1 = Math.max(0.002, Math.min(0.99, (rawX1 - padX) / imgWidth));
  const y1 = Math.max(0.002, Math.min(0.99, (rawY1 - padY) / imgHeight));
  const x2 = Math.max(x1 + 0.01, Math.min(0.998, (rawX2 + padX) / imgWidth));
  const y2 = Math.max(y1 + 0.01, Math.min(0.998, (rawY2 + padY) / imgHeight));
  const cx = Number(((x1 + x2) / 2).toFixed(4));
  const cy = Number(((y1 + y2) / 2).toFixed(4));
  return {
    box: [
      Number(x1.toFixed(4)),
      Number(y1.toFixed(4)),
      Number(x2.toFixed(4)),
      Number(y2.toFixed(4)),
    ],
    centerPoint: { x: cx, y: cy, label: 1 },
    pixelArea: Math.max(1, Math.round((rawX2 - rawX1) * (rawY2 - rawY1))),
  };
}

export function rankDetectorProposals(detections, imgWidth, imgHeight, options = {}) {
  const minScore = Number.isFinite(options.minScore) ? options.minScore : 0.35;
  const maxInstances = Math.max(1, Math.floor(Number(options.maxInstances) || 6));
  const list = Array.isArray(detections) ? detections : [];
  const filtered = [];

  for (const det of list) {
    const score = Number(det?.score) || 0;
    if (score < minScore) continue;
    const norm = normalizeDetectorBox(det?.box, imgWidth, imgHeight, options.padFraction ?? 0.015);
    if (!norm) continue;
    filtered.push({
      label: String(det.label || "object"),
      score: Number(score.toFixed(4)),
      rawBox: {
        xmin: Math.round(det.box.xmin),
        ymin: Math.round(det.box.ymin),
        xmax: Math.round(det.box.xmax),
        ymax: Math.round(det.box.ymax),
      },
      normBox: norm.box,
      centerPoint: norm.centerPoint,
      boxPixelArea: norm.pixelArea,
    });
  }

  filtered.sort((a, b) => b.score - a.score);
  return filtered.slice(0, maxInstances).map((item, idx) => ({
    index: idx,
    ...item,
  }));
}

export function computeBoxMaskTightness(maskAreaPx, boxPixelArea) {
  if (!Number.isFinite(maskAreaPx) || !Number.isFinite(boxPixelArea) || boxPixelArea <= 0) {
    return 0;
  }
  return Number(clamp(maskAreaPx / boxPixelArea, 0, 2).toFixed(4));
}

export function computeAmbiguitySpread(scores) {
  const arr = Array.isArray(scores) ? scores.filter((v) => Number.isFinite(v)) : [];
  if (arr.length === 0) return { best: 0, worst: 0, spread: 0, mean: 0 };
  const best = Math.max(...arr);
  const worst = Math.min(...arr);
  const mean = arr.reduce((acc, v) => acc + v, 0) / arr.length;
  return {
    best: Number(best.toFixed(4)),
    worst: Number(worst.toFixed(4)),
    spread: Number((best - worst).toFixed(4)),
    mean: Number(mean.toFixed(4)),
  };
}

export function featherMaskU8(maskU8, width, height, radiusPx = 1) {
  const r = Math.max(0, Math.min(12, Math.floor(radiusPx)));
  if (r === 0) return new Uint8Array(maskU8);
  const tmp = new Float32Array(width * height);
  const out = new Uint8Array(width * height);
  const win = 2 * r + 1;

  for (let y = 0; y < height; y++) {
    const row = y * width;
    let sum = maskU8[row] * (r + 1);
    for (let k = 1; k <= r; k++) {
      sum += maskU8[row + Math.min(k, width - 1)];
    }
    for (let x = 0; x < width; x++) {
      tmp[row + x] = sum / win;
      const addIdx = Math.min(x + r + 1, width - 1);
      const remIdx = Math.max(x - r, 0);
      sum += maskU8[row + addIdx] - maskU8[row + remIdx];
    }
  }

  for (let x = 0; x < width; x++) {
    let sum = tmp[x] * (r + 1);
    for (let k = 1; k <= r; k++) {
      sum += tmp[Math.min(k, height - 1) * width + x];
    }
    for (let y = 0; y < height; y++) {
      out[y * width + x] = clamp(Math.round(sum / win), 0, 255);
      const addY = Math.min(y + r + 1, height - 1);
      const remY = Math.max(y - r, 0);
      sum += tmp[addY * width + x] - tmp[remY * width + x];
    }
  }
  return out;
}

export function boxBlurRgba(srcRgba, width, height, radius = 12) {
  const r = Math.max(1, Math.min(36, Math.floor(radius)));
  let curr = new Uint8ClampedArray(srcRgba);
  const tmp = new Uint8ClampedArray(srcRgba.length);
  const win = 2 * r + 1;

  for (let pass = 0; pass < 2; pass++) {
    for (let y = 0; y < height; y++) {
      const row = y * width;
      let sr = curr[row * 4] * (r + 1);
      let sg = curr[row * 4 + 1] * (r + 1);
      let sb = curr[row * 4 + 2] * (r + 1);
      for (let k = 1; k <= r; k++) {
        const j = (row + Math.min(k, width - 1)) * 4;
        sr += curr[j];
        sg += curr[j + 1];
        sb += curr[j + 2];
      }
      for (let x = 0; x < width; x++) {
        const outJ = (row + x) * 4;
        tmp[outJ] = Math.round(sr / win);
        tmp[outJ + 1] = Math.round(sg / win);
        tmp[outJ + 2] = Math.round(sb / win);
        tmp[outJ + 3] = 255;

        const addJ = (row + Math.min(x + r + 1, width - 1)) * 4;
        const remJ = (row + Math.max(x - r, 0)) * 4;
        sr += curr[addJ] - curr[remJ];
        sg += curr[addJ + 1] - curr[remJ + 1];
        sb += curr[addJ + 2] - curr[remJ + 2];
      }
    }

    const next = new Uint8ClampedArray(srcRgba.length);
    for (let x = 0; x < width; x++) {
      let sr = tmp[x * 4] * (r + 1);
      let sg = tmp[x * 4 + 1] * (r + 1);
      let sb = tmp[x * 4 + 2] * (r + 1);
      for (let k = 1; k <= r; k++) {
        const j = (Math.min(k, height - 1) * width + x) * 4;
        sr += tmp[j];
        sg += tmp[j + 1];
        sb += tmp[j + 2];
      }
      for (let y = 0; y < height; y++) {
        const outJ = (y * width + x) * 4;
        next[outJ] = Math.round(sr / win);
        next[outJ + 1] = Math.round(sg / win);
        next[outJ + 2] = Math.round(sb / win);
        next[outJ + 3] = 255;

        const addJ = (Math.min(y + r + 1, height - 1) * width + x) * 4;
        const remJ = (Math.max(y - r, 0) * width + x) * 4;
        sr += tmp[addJ] - tmp[remJ];
        sg += tmp[addJ + 1] - tmp[remJ + 1];
        sb += tmp[addJ + 2] - tmp[remJ + 2];
      }
    }
    curr = next;
  }
  return curr;
}

export function compositeEffectFrame(srcRgba, rawMaskU8, width, height, options = {}) {
  const {
    effect = "mask-overlay",
    invertMask = false,
    blurRadius = 14,
    featherPx = 1,
    showContour = true,
    tintRgb = [63, 53, 232],
  } = options;

  const pixelCount = width * height;
  if (!rawMaskU8 || rawMaskU8.length !== pixelCount) {
    return {
      displayRgba: new Uint8ClampedArray(srcRgba),
      exportRgba: new Uint8ClampedArray(srcRgba),
    };
  }

  const feathered = featherPx > 0 ? featherMaskU8(rawMaskU8, width, height, featherPx) : rawMaskU8;
  const displayRgba = new Uint8ClampedArray(pixelCount * 4);
  const exportRgba = new Uint8ClampedArray(pixelCount * 4);
  const blurred = effect === "privacy-blur" ? boxBlurRgba(srcRgba, width, height, blurRadius) : null;
  const [tr, tg, tb] = tintRgb;

  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) {
      const i = row + x;
      const j = i * 4;
      const r = srcRgba[j];
      const g = srcRgba[j + 1];
      const b = srcRgba[j + 2];

      const rawA = feathered[i] / 255;
      const a = invertMask ? 1 - rawA : rawA;

      if (effect === "color-pop") {
        const luma = Math.round(r * 0.299 + g * 0.587 + b * 0.114);
        const bgR = Math.round(luma * 0.72);
        const bgG = Math.round(luma * 0.74);
        const bgB = Math.round(luma * 0.78);

        const popR = clamp(Math.round(luma + (r - luma) * 1.18), 0, 255);
        const popG = clamp(Math.round(luma + (g - luma) * 1.18), 0, 255);
        const popB = clamp(Math.round(luma + (b - luma) * 1.18), 0, 255);

        displayRgba[j] = exportRgba[j] = Math.round(bgR + (popR - bgR) * a);
        displayRgba[j + 1] = exportRgba[j + 1] = Math.round(bgG + (popG - bgG) * a);
        displayRgba[j + 2] = exportRgba[j + 2] = Math.round(bgB + (popB - bgB) * a);
        displayRgba[j + 3] = exportRgba[j + 3] = 255;
      } else if (effect === "privacy-blur") {
        const br = blurred[j];
        const bg = blurred[j + 1];
        const bb = blurred[j + 2];
        displayRgba[j] = exportRgba[j] = Math.round(r + (br - r) * a);
        displayRgba[j + 1] = exportRgba[j + 1] = Math.round(g + (bg - g) * a);
        displayRgba[j + 2] = exportRgba[j + 2] = Math.round(b + (bb - b) * a);
        displayRgba[j + 3] = exportRgba[j + 3] = 255;
      } else if (effect === "cutout") {
        const checker = (((x >> 4) + (y >> 4)) & 1) === 0 ? 236 : 210;
        displayRgba[j] = Math.round(checker + (r - checker) * a);
        displayRgba[j + 1] = Math.round(checker + (g - checker) * a);
        displayRgba[j + 2] = Math.round(checker + (b - checker) * a);
        displayRgba[j + 3] = 255;

        exportRgba[j] = r;
        exportRgba[j + 1] = g;
        exportRgba[j + 2] = b;
        exportRgba[j + 3] = Math.round(a * 255);
      } else {
        const tint = a * 0.44;
        displayRgba[j] = exportRgba[j] = Math.round(r * (1 - tint) + tr * tint);
        displayRgba[j + 1] = exportRgba[j + 1] = Math.round(g * (1 - tint) + tg * tint);
        displayRgba[j + 2] = exportRgba[j + 2] = Math.round(b * (1 - tint) + tb * tint);
        displayRgba[j + 3] = exportRgba[j + 3] = 255;
      }
    }
  }

  if (showContour && effect === "mask-overlay") {
    for (let y = 1; y < height - 1; y++) {
      const row = y * width;
      for (let x = 1; x < width - 1; x++) {
        const i = row + x;
        const inside = (rawMaskU8[i] >= 128) !== invertMask;
        if (!inside) continue;
        const edge =
          ((rawMaskU8[i - 1] >= 128) !== invertMask) === false ||
          ((rawMaskU8[i + 1] >= 128) !== invertMask) === false ||
          ((rawMaskU8[i - width] >= 128) !== invertMask) === false ||
          ((rawMaskU8[i + width] >= 128) !== invertMask) === false;
        if (edge) {
          const j = i * 4;
          displayRgba[j] = exportRgba[j] = tr;
          displayRgba[j + 1] = exportRgba[j + 1] = tg;
          displayRgba[j + 2] = exportRgba[j + 2] = tb;
          displayRgba[j + 3] = exportRgba[j + 3] = 255;
        }
      }
    }
  }

  return { displayRgba, exportRgba };
}

// ── Zero-Dependency PKZIP (Store Mode / Method 0) Builder ────────────────────

const CRC32_TABLE = (() => {
  const table = new Uint32Array(256);
  for (let i = 0; i < 256; i++) {
    let c = i;
    for (let k = 0; k < 8; k++) {
      c = (c & 1) !== 0 ? (0xedb88320 ^ (c >>> 1)) : (c >>> 1);
    }
    table[i] = c >>> 0;
  }
  return table;
})();

export function crc32Uint8(bytes) {
  let c = 0xffffffff;
  for (let i = 0; i < bytes.length; i++) {
    c = CRC32_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  }
  return (c ^ 0xffffffff) >>> 0;
}

export function buildUncompressedZip(entries) {
  const encoder = new TextEncoder();
  const localParts = [];
  const centralParts = [];
  let offset = 0;

  for (const entry of entries) {
    const nameBytes = encoder.encode(String(entry.name || "file.bin"));
    const data = entry.data instanceof Uint8Array ? entry.data : new Uint8Array(entry.data);
    const crc = crc32Uint8(data);
    const size = data.byteLength;

    const lh = new Uint8Array(30 + nameBytes.length);
    const lv = new DataView(lh.buffer);
    lv.setUint32(0, 0x04034b50, true);
    lv.setUint16(4, 20, true);
    lv.setUint16(6, 0x0800, true);
    lv.setUint16(8, 0, true);
    lv.setUint16(10, 0, true);
    lv.setUint16(12, 0x5821, true);
    lv.setUint32(14, crc, true);
    lv.setUint32(18, size, true);
    lv.setUint32(22, size, true);
    lv.setUint16(26, nameBytes.length, true);
    lv.setUint16(28, 0, true);
    lh.set(nameBytes, 30);

    const ch = new Uint8Array(46 + nameBytes.length);
    const cv = new DataView(ch.buffer);
    cv.setUint32(0, 0x02014b50, true);
    cv.setUint16(4, 20, true);
    cv.setUint16(6, 20, true);
    cv.setUint16(8, 0x0800, true);
    cv.setUint16(10, 0, true);
    cv.setUint16(12, 0, true);
    cv.setUint16(14, 0x5821, true);
    cv.setUint32(16, crc, true);
    cv.setUint32(20, size, true);
    cv.setUint32(24, size, true);
    cv.setUint16(28, nameBytes.length, true);
    cv.setUint16(30, 0, true);
    cv.setUint16(32, 0, true);
    cv.setUint16(34, 0, true);
    cv.setUint16(36, 0, true);
    cv.setUint32(38, 0, true);
    cv.setUint32(42, offset, true);
    ch.set(nameBytes, 46);

    localParts.push(lh, data);
    centralParts.push(ch);
    offset += lh.byteLength + size;
  }

  const centralOffset = offset;
  let centralSize = 0;
  for (const ch of centralParts) centralSize += ch.byteLength;

  const eocd = new Uint8Array(22);
  const ev = new DataView(eocd.buffer);
  ev.setUint32(0, 0x06054b50, true);
  ev.setUint16(4, 0, true);
  ev.setUint16(6, 0, true);
  ev.setUint16(8, entries.length, true);
  ev.setUint16(10, entries.length, true);
  ev.setUint32(12, centralSize, true);
  ev.setUint32(16, centralOffset, true);
  ev.setUint16(20, 0, true);

  const archive = new Uint8Array(centralOffset + centralSize + eocd.byteLength);
  let pos = 0;
  for (const p of localParts) {
    archive.set(p, pos);
    pos += p.byteLength;
  }
  for (const c of centralParts) {
    archive.set(c, pos);
    pos += c.byteLength;
  }
  archive.set(eocd, pos);
  return archive;
}

// ── Formula-Safe CSV & JSON Export Helpers (OWASP CWE-1236) ──────────────────

export function sanitizeReportText(value) {
  const cleaned = String(value ?? "")
    .replace(/[\u0000-\u001f\u007f]+/g, " ")
    .replace(/\s+/g, " ")
    .trim();
  if (/^[=+\-@\t\r]/.test(cleaned)) {
    return `'${cleaned}`;
  }
  return cleaned;
}

export function escapeCsvCell(value) {
  let str = String(value ?? "");
  if (/^[\t\r ]*[=+\-@]/.test(str) || /^[\t\r]/.test(str)) {
    str = `'${str}`;
  }
  if (/[",\r\n]/.test(str)) {
    return `"${str.replace(/"/g, '""')}"`;
  }
  return str;
}

export function formatExportCsv(rows, columns) {
  const cols = Array.isArray(columns) ? columns : [];
  const header = cols.map((c) => escapeCsvCell(c)).join(",");
  const lines = [header];
  for (const row of Array.isArray(rows) ? rows : []) {
    lines.push(cols.map((c) => escapeCsvCell(row?.[c] ?? "")).join(","));
  }
  return `${lines.join("\r\n")}\r\n`;
}

export function formatExportJson(payload) {
  return JSON.stringify(
    {
      schema: "webai.sam3-tracker-onnx.v1",
      generatedAt: new Date().toISOString(),
      upstreamModel: UPSTREAM_MODEL,
      onnxRepo: ONNX_REPO,
      runtime: `Transformers.js ${TRANSFORMERS_VERSION} (local worker.js override)`,
      zeroBytesUploaded: true,
      ...payload,
    },
    null,
    2,
  );
}

export {
  computeMaskIoU,
  derivePropagatedPrompts,
  extractMaskMetrics,
  normalizeDetectorBox,
};
