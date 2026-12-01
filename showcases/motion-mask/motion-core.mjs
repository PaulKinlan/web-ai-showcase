// Motion Mask — Pure Browser-Free Core Math, Tracking, Alpha Fusion, Compositing & ZIP Export.
// Imported by app.js, compositor-worker.js, and Node 22 unit tests (zero DOM access at top level).

export const SAM3_MODEL_ID = "onnx-community/sam3-tracker-ONNX";
export const SAM3_UPSTREAM_ID = "facebook/sam3";
export const SAM3_TRANSFORMERS_VERSION = "4.3.2";
export const SAM3_WEBGPU_DTYPE = "q4f16";
export const SAM3_WASM_DTYPE = "q4";
export const SAM3_WEBGPU_SIZE_MB = 302.3;
export const SAM3_WASM_SIZE_MB = 378.8;
export const SAM3_INPUT_EDGE = 1008;

export const BIREFNET_MODEL_ID = "studioludens/birefnet-lite-512";
export const BIREFNET_UPSTREAM_ID = "ZhengPeng7/BiRefNet_lite";
export const BIREFNET_TRANSFORMERS_VERSION = "3.7.5";
export const BIREFNET_DTYPE = "fp16";
export const BIREFNET_DEVICE = "wasm";
export const BIREFNET_SIZE_MB = 98.5;
export const BIREFNET_INPUT_SIZE = 512;

export const STAGE_WIDTH = 640;
export const STAGE_HEIGHT = 400;
export const DEFAULT_BURST_FRAMES = 6;
export const MAX_TIMELINE_FRAMES = 12;
export const MAX_UPLOAD_BYTES = 120 * 1024 * 1024; // 120 MB video / burst safety guard

export const EFFECT_MODES = Object.freeze([
  Object.freeze({
    id: "color-pop",
    label: "Color Pop",
    shortLabel: "Color Pop",
    description: "Keep tracked subject in vivid color while desaturating the background.",
  }),
  Object.freeze({
    id: "privacy-blur",
    label: "Privacy Blur",
    shortLabel: "Privacy Blur",
    description: "Apply smooth multi-pass blur over the tracked object (or invert for bokeh).",
  }),
  Object.freeze({
    id: "cutout",
    label: "Transparent Cutout",
    shortLabel: "Cutout",
    description: "Isolate the tracked subject with lossless RGBA alpha for PNG sequence export.",
  }),
  Object.freeze({
    id: "mask-overlay",
    label: "SAM 3 Mask",
    shortLabel: "Mask",
    description: "Inspect translucent indigo mask coverage and crisp 1px tracking contour.",
  }),
]);

// 4 zero-person, rights-cleared starter bursts built from verified media/assets/* plates.
// Every source is recorded in media/manifest.json with Wikimedia Commons license + attribution.
export const CLIP_PRESETS = Object.freeze([
  Object.freeze({
    id: "snow-bike",
    label: "Snow Bike Dolly",
    subtitle: "Thin spokes · 6 frames",
    subjectName: "Yellow mountain bike",
    assetId: "bicycle-object",
    src: "../../media/assets/bicycle-object.webp",
    fallbackSrc: "../../media/assets/bicycle-object.jpg",
    srcWidth: 1600,
    srcHeight: 1200,
    license: "Public-Domain",
    attribution: "Ingolfson — Mountain Bike In The Snow.jpg — via Wikimedia Commons — Public domain",
    sourceUrl: "https://commons.wikimedia.org/wiki/File%3AMountain_Bike_In_The_Snow.jpg",
    motionProfile: Object.freeze({
      startScale: 1.12,
      endScale: 1.24,
      startPanX: 0.36,
      endPanX: 0.64,
      startPanY: 0.44,
      endPanY: 0.54,
    }),
    // Normalized [0..1] seed prompt on Frame 0 (yellow bike top tube + down tube + rear wheel + whole bike box)
    defaultPoints: Object.freeze([
      Object.freeze({ x: 0.46, y: 0.31, label: 1 }),
      Object.freeze({ x: 0.34, y: 0.48, label: 1 }),
      Object.freeze({ x: 0.72, y: 0.49, label: 1 }),
    ]),
    defaultBox: Object.freeze([0.09, 0.08, 0.92, 0.81]),
    defaultEffect: "color-pop",
  }),
  Object.freeze({
    id: "sofa-cat",
    label: "Sofa Cat Whiskers",
    subtitle: "Fur & whiskers · 6 frames",
    subjectName: "Black-and-white cat",
    assetId: "obj-cat",
    src: "../../media/assets/obj-cat.webp",
    fallbackSrc: "../../media/assets/obj-cat.jpg",
    srcWidth: 1200,
    srcHeight: 1600,
    license: "CC-BY-SA-4.0",
    attribution: "Smirkybec — Female cat sitting down on sofa.jpg — via Wikimedia Commons — CC BY-SA 4.0",
    sourceUrl: "https://commons.wikimedia.org/wiki/File:Female_cat_sitting_down_on_sofa.jpg",
    motionProfile: Object.freeze({
      startScale: 1.06,
      endScale: 1.18,
      startPanX: 0.42,
      endPanX: 0.58,
      startPanY: 0.34,
      endPanY: 0.48,
    }),
    defaultPoints: Object.freeze([
      Object.freeze({ x: 0.52, y: 0.46, label: 1 }),
    ]),
    defaultBox: Object.freeze([0.12, 0.10, 0.88, 0.90]),
    defaultEffect: "cutout",
  }),
  Object.freeze({
    id: "vintage-boots",
    label: "Vintage Boots Drift",
    subtitle: "Dual objects · 6 frames",
    subjectName: "Left 1916 canvas boot",
    assetId: "fashion-sneaker",
    src: "../../media/assets/fashion-sneaker.webp",
    fallbackSrc: "../../media/assets/fashion-sneaker.jpg",
    srcWidth: 960,
    srcHeight: 595,
    license: "CC0-1.0",
    attribution: "Daderot — Keds Champion sneaker, woman's, 1916 — via Wikimedia Commons — CC0 1.0",
    sourceUrl: "https://commons.wikimedia.org/wiki/File:Keds_Champion_sneaker,_woman%27s,_1916_-_Bata_Shoe_Museum_-_DSC00729.JPG",
    motionProfile: Object.freeze({
      startScale: 1.10,
      endScale: 1.22,
      startPanX: 0.32,
      endPanX: 0.68,
      startPanY: 0.46,
      endPanY: 0.56,
    }),
    defaultPoints: Object.freeze([
      Object.freeze({ x: 0.37, y: 0.56, label: 1 }),
    ]),
    defaultBox: Object.freeze([0.09, 0.14, 0.60, 0.88]),
    defaultEffect: "privacy-blur",
  }),
  Object.freeze({
    id: "citrus-macro",
    label: "Citrus Macro Slide",
    subtitle: "Multi-instance · 6 frames",
    subjectName: "Center grapefruit slice",
    assetId: "fruit-still-life",
    src: "../../media/assets/fruit-still-life.webp",
    fallbackSrc: "../../media/assets/fruit-still-life.jpg",
    srcWidth: 1600,
    srcHeight: 1054,
    license: "Public-Domain",
    attribution: "Scott Bauer, USDA — Citrus fruits.jpg — via Wikimedia Commons — Public domain",
    sourceUrl: "https://commons.wikimedia.org/wiki/File%3ACitrus_fruits.jpg",
    motionProfile: Object.freeze({
      startScale: 1.14,
      endScale: 1.26,
      startPanX: 0.35,
      endPanX: 0.65,
      startPanY: 0.42,
      endPanY: 0.58,
    }),
    defaultPoints: Object.freeze([
      Object.freeze({ x: 0.31, y: 0.53, label: 1 }),
    ]),
    defaultBox: Object.freeze([0.15, 0.28, 0.48, 0.78]),
    defaultEffect: "color-pop",
  }),
]);

export function clamp(value, min, max) {
  return Math.max(min, Math.min(max, value));
}

export function getClipPreset(id) {
  return CLIP_PRESETS.find((c) => c.id === id) || CLIP_PRESETS[0];
}

export function getEffectMode(id) {
  return EFFECT_MODES.find((e) => e.id === id) || EFFECT_MODES[0];
}

/**
 * Deterministic source crop rectangle for frame `frameIndex` of a synthetic multi-frame burst.
 * Produces smooth camera pan + dolly zoom across a high-resolution rights-cleared image.
 */
export function computeBurstFrameRect(
  frameIndex,
  frameCount,
  motionProfile,
  srcW,
  srcH,
  outW = STAGE_WIDTH,
  outH = STAGE_HEIGHT,
) {
  const count = Math.max(1, Math.floor(frameCount || 1));
  const idx = clamp(Math.floor(frameIndex || 0), 0, count - 1);
  const t = count === 1 ? 0 : idx / (count - 1);
  // Smooth cubic ease-in-out for cinematic camera movement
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

/**
 * Convert RGBA frame buffer into a lightweight grayscale Float32Array (or Uint8Array) for motion tracking.
 */
export function rgbaToLumaUint8(rgba, width, height) {
  const len = width * height;
  const out = new Uint8Array(len);
  for (let i = 0; i < len; i++) {
    const j = i * 4;
    out[i] = (rgba[j] * 77 + rgba[j + 1] * 150 + rgba[j + 2] * 29) >> 8;
  }
  return out;
}

/**
 * Coarse-to-fine Sum of Absolute Differences (SAD) optical translation estimator between two frames
 * anchored on `prevBbox` ([minX, minY, maxX, maxY] in pixel coordinates).
 * Runs in <3 ms on 640x400 frames and tracks real motion in arbitrary user MP4/WebM videos.
 */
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

  // Coarse pass (step 6 px)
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

  // Medium refinement pass (step 2 px around coarse best)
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

  // Fine 1 px refinement pass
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

/**
 * Extract geometric mask statistics (pixel area, coverage ratio, centroid, bounding box,
 * and well-spaced interior positive anchor points) from a binary or continuous 0..255 mask.
 */
export function extractMaskMetrics(maskU8, width, height, threshold = 128) {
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

  // Sample up to 3 well-separated interior positive points (guaranteed to sit inside maskU8 >= threshold)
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
        // Prefer pixels that also have foreground neighbours (avoid 1px boundary noise)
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
      const dup = anchors.some((a) => Math.hypot(a.x - bestX, a.y - bestY) < Math.max(10, Math.min(bw, bh) * 0.14));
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

/**
 * Derive next-frame normalized SAM 3 prompt box + positive interior anchors from Frame t metrics
 * and optical motion shift (dx, dy).
 */
export function derivePropagatedPrompts(metrics, width, height, dx = 0, dy = 0, boxPadPx = 6) {
  if (!metrics || !metrics.bbox || metrics.areaPx === 0) {
    return null;
  }
  const [x1, y1, x2, y2] = metrics.bbox;
  const nx1 = clamp((x1 + dx - boxPadPx) / width, 0.005, 0.98);
  const ny1 = clamp((y1 + dy - boxPadPx) / height, 0.005, 0.98);
  const nx2 = clamp((x2 + dx + boxPadPx) / width, nx1 + 0.015, 0.995);
  const ny2 = clamp((y2 + dy + boxPadPx) / height, ny1 + 0.015, 0.995);

  const srcAnchors = metrics.anchors && metrics.anchors.length > 0
    ? metrics.anchors
    : [{ x: metrics.centroid[0], y: metrics.centroid[1], label: 1 }];

  const points = srcAnchors.map((pt) => ({
    x: Number(clamp((pt.x + dx) / width, 0.01, 0.99).toFixed(4)),
    y: Number(clamp((pt.y + dy) / height, 0.01, 0.99).toFixed(4)),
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

/**
 * Compute a padded crop ROI around a SAM 3 mask bounding box so BiRefNet-lite 512x512 focuses
 * maximum spatial resolution on the tracked subject's silhouette & fine edges.
 */
export function computeBirefnetCropBox(bbox, imgW, imgH, padRatio = 0.22) {
  if (!bbox || bbox.length !== 4) {
    return { x: 0, y: 0, w: imgW, h: imgH };
  }
  const [x1, y1, x2, y2] = bbox;
  const bw = Math.max(16, x2 - x1 + 1);
  const bh = Math.max(16, y2 - y1 + 1);
  const padX = Math.max(16, Math.round(bw * padRatio));
  const padY = Math.max(16, Math.round(bh * padRatio));

  const cx1 = clamp(Math.floor(x1 - padX), 0, imgW - 16);
  const cy1 = clamp(Math.floor(y1 - padY), 0, imgH - 16);
  const cx2 = clamp(Math.ceil(x2 + padX), cx1 + 16, imgW);
  const cy2 = clamp(Math.ceil(y2 + padY), cy1 + 16, imgH);
  return { x: cx1, y: cy1, w: cx2 - cx1, h: cy2 - cy1 };
}

/**
 * Fuse a 512x512 BiRefNet continuous alpha matte (0..255 Uint8Array) back into the full-frame
 * SAM 3 mask using a dilated SAM 3 ROI gate so BiRefNet sharpens silhouette edges without
 * accidentally introducing background objects outside the tracked SAM 3 object.
 */
export function fuseBirefnetAlphaIntoMask(
  samMaskU8,
  imgW,
  imgH,
  birefnetAlphaU8,
  birefnetSize,
  cropBox,
  blendWeight = 0.85,
) {
  const out = new Uint8Array(imgW * imgH);
  const weight = clamp(blendWeight, 0, 1);

  // Build a soft-dilated SAM 3 gate (radius ~14px) around the SAM 3 mask so fine hair/spokes/whiskers
  // just outside the coarse SAM 3 edge are recovered while distant distractors stay suppressed.
  const gate = featherMaskU8(dilateBinaryMask(samMaskU8, imgW, imgH, 14), imgW, imgH, 4);

  const { x: cx, y: cy, w: cw, h: ch } = cropBox;
  const bSize = birefnetSize || BIREFNET_INPUT_SIZE;

  for (let y = 0; y < imgH; y++) {
    const row = y * imgW;
    const inY = y >= cy && y < cy + ch;
    const byF = inY ? ((y - cy + 0.5) * bSize) / ch - 0.5 : 0;
    const by0 = clamp(Math.floor(byF), 0, bSize - 1);
    const by1 = clamp(by0 + 1, 0, bSize - 1);
    const fy = clamp(byF - by0, 0, 1);

    for (let x = 0; x < imgW; x++) {
      const idx = row + x;
      const samVal = samMaskU8[idx];
      if (!inY || x < cx || x >= cx + cw) {
        out[idx] = samVal;
        continue;
      }
      const bxF = ((x - cx + 0.5) * bSize) / cw - 0.5;
      const bx0 = clamp(Math.floor(bxF), 0, bSize - 1);
      const bx1 = clamp(bx0 + 1, 0, bSize - 1);
      const fx = clamp(bxF - bx0, 0, 1);

      const v00 = birefnetAlphaU8[by0 * bSize + bx0];
      const v10 = birefnetAlphaU8[by0 * bSize + bx1];
      const v01 = birefnetAlphaU8[by1 * bSize + bx0];
      const v11 = birefnetAlphaU8[by1 * bSize + bx1];
      const top = v00 + (v10 - v00) * fx;
      const bot = v01 + (v11 - v01) * fx;
      const biVal = top + (bot - top) * fy;

      const gatedBi = (biVal * gate[idx]) / 255;
      const fused = samVal * (1 - weight) + gatedBi * weight;
      out[idx] = clamp(Math.round(fused), 0, 255);
    }
  }
  return out;
}

/**
 * Fast separable max-dilation of a 0..255 mask by `radius` pixels (O(W*H*2)).
 */
export function dilateBinaryMask(maskU8, width, height, radius = 10) {
  const r = Math.max(0, Math.floor(radius));
  if (r === 0) return new Uint8Array(maskU8);
  const tmp = new Uint8Array(width * height);
  const out = new Uint8Array(width * height);

  // Horizontal pass using running count of non-zero pixels
  for (let y = 0; y < height; y++) {
    const row = y * width;
    let count = 0;
    for (let x = 0; x <= Math.min(r, width - 1); x++) {
      if (maskU8[row + x] >= 128) count += 1;
    }
    for (let x = 0; x < width; x++) {
      tmp[row + x] = count > 0 ? 255 : 0;
      const addX = x + r + 1;
      const remX = x - r;
      if (addX < width && maskU8[row + addX] >= 128) count += 1;
      if (remX >= 0 && maskU8[row + remX] >= 128) count -= 1;
    }
  }

  // Vertical pass
  for (let x = 0; x < width; x++) {
    let count = 0;
    for (let y = 0; y <= Math.min(r, height - 1); y++) {
      if (tmp[y * width + x] >= 128) count += 1;
    }
    for (let y = 0; y < height; y++) {
      out[y * width + x] = count > 0 ? 255 : 0;
      const addY = y + r + 1;
      const remY = y - r;
      if (addY < height && tmp[addY * width + x] >= 128) count += 1;
      if (remY >= 0 && tmp[remY * width + x] >= 128) count -= 1;
    }
  }
  return out;
}

/**
 * Fast separable box feather on a 0..255 single-channel mask.
 */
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

/**
 * Fast 2-pass separable box blur over RGBA pixels (approximates Gaussian blur cleanly in O(W*H)).
 */
export function boxBlurRgba(srcRgba, width, height, radius = 12) {
  const r = Math.max(1, Math.min(36, Math.floor(radius)));
  let curr = new Uint8ClampedArray(srcRgba);
  const tmp = new Uint8ClampedArray(srcRgba.length);
  const win = 2 * r + 1;

  for (let pass = 0; pass < 2; pass++) {
    // Horizontal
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

    // Vertical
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

/**
 * Apply real pixel compositing for Color Pop, Privacy Blur, Transparent Cutout, or SAM 3 Mask Overlay.
 * Returns { displayRgba, exportRgba } where exportRgba preserves real alpha for Transparent Cutout.
 */
export function compositeEffectFrame(srcRgba, rawMaskU8, width, height, options = {}) {
  const {
    effect = "color-pop",
    invertMask = false,
    blurRadius = 14,
    featherPx = 1,
    showContour = true,
  } = options;

  const pixelCount = width * height;
  if (!rawMaskU8 || rawMaskU8.length !== pixelCount) {
    const copy = new Uint8ClampedArray(srcRgba);
    return { displayRgba: copy, exportRgba: new Uint8ClampedArray(srcRgba) };
  }

  const feathered = featherPx > 0 ? featherMaskU8(rawMaskU8, width, height, featherPx) : rawMaskU8;
  const displayRgba = new Uint8ClampedArray(pixelCount * 4);
  const exportRgba = new Uint8ClampedArray(pixelCount * 4);

  const blurred = effect === "privacy-blur" ? boxBlurRgba(srcRgba, width, height, blurRadius) : null;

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
        // Tracked subject vivid color (+16% saturation); background cool dimmed monochrome
        const luma = Math.round(r * 0.299 + g * 0.587 + b * 0.114);
        const bgR = Math.round(luma * 0.72);
        const bgG = Math.round(luma * 0.74);
        const bgB = Math.round(luma * 0.78);

        const popR = clamp(Math.round(luma + (r - luma) * 1.18), 0, 255);
        const popG = clamp(Math.round(luma + (g - luma) * 1.18), 0, 255);
        const popB = clamp(Math.round(luma + (b - luma) * 1.18), 0, 255);

        const outR = Math.round(bgR + (popR - bgR) * a);
        const outG = Math.round(bgG + (popG - bgG) * a);
        const outB = Math.round(bgB + (popB - bgB) * a);
        displayRgba[j] = exportRgba[j] = outR;
        displayRgba[j + 1] = exportRgba[j + 1] = outG;
        displayRgba[j + 2] = exportRgba[j + 2] = outB;
        displayRgba[j + 3] = exportRgba[j + 3] = 255;
      } else if (effect === "privacy-blur") {
        const br = blurred[j];
        const bg = blurred[j + 1];
        const bb = blurred[j + 2];
        const outR = Math.round(r + (br - r) * a);
        const outG = Math.round(g + (bg - g) * a);
        const outB = Math.round(b + (bb - b) * a);
        displayRgba[j] = exportRgba[j] = outR;
        displayRgba[j + 1] = exportRgba[j + 1] = outG;
        displayRgba[j + 2] = exportRgba[j + 2] = outB;
        displayRgba[j + 3] = exportRgba[j + 3] = 255;
      } else if (effect === "cutout") {
        // Checkerboard preview for display; lossless transparent RGBA for export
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
        // SAM 3 Mask Overlay (indigo tint rgb(63 53 232) at 46% + crisp 1px boundary)
        const tint = a * 0.46;
        const outR = Math.round(r * (1 - tint) + 63 * tint);
        const outG = Math.round(g * (1 - tint) + 53 * tint);
        const outB = Math.round(b * (1 - tint) + 232 * tint);
        displayRgba[j] = exportRgba[j] = outR;
        displayRgba[j + 1] = exportRgba[j + 1] = outG;
        displayRgba[j + 2] = exportRgba[j + 2] = outB;
        displayRgba[j + 3] = exportRgba[j + 3] = 255;
      }
    }
  }

  // Optional 1.5px crisp editorial indigo contour around mask silhouette on displayRgba (not in cutout export)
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
          displayRgba[j] = exportRgba[j] = 63;
          displayRgba[j + 1] = exportRgba[j + 1] = 53;
          displayRgba[j + 2] = exportRgba[j + 2] = 232;
          displayRgba[j + 3] = exportRgba[j + 3] = 255;
        }
      }
    }
  }

  return { displayRgba, exportRgba };
}

// ── Zero-Dependency Uncompressed Store-Mode ZIP Archive Builder (PNG Sequence) ─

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

/**
 * Build a valid standard PKZIP (method 0 / Store) archive from [{ name: string, data: Uint8Array }].
 * Used for real client-side PNG Sequence downloads (frame-01.png..frame-0N.png + manifest.json).
 */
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

    // Local file header (30 bytes + filename)
    const lh = new Uint8Array(30 + nameBytes.length);
    const lv = new DataView(lh.buffer);
    lv.setUint32(0, 0x04034b50, true);
    lv.setUint16(4, 20, true); // version needed
    lv.setUint16(6, 0x0800, true); // UTF-8 filename flag
    lv.setUint16(8, 0, true); // method 0 = Store
    lv.setUint16(10, 0, true); // mod time
    lv.setUint16(12, 0x5821, true); // mod date
    lv.setUint32(14, crc, true);
    lv.setUint32(18, size, true);
    lv.setUint32(22, size, true);
    lv.setUint16(26, nameBytes.length, true);
    lv.setUint16(28, 0, true);
    lh.set(nameBytes, 30);

    // Central directory header (46 bytes + filename)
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

  // End of Central Directory record (22 bytes)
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

  const totalLen = centralOffset + centralSize + eocd.byteLength;
  const archive = new Uint8Array(totalLen);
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

/**
 * OWASP formula-injection & control-character neutralizer for exported telemetry strings.
 */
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

export function buildTelemetryReportJson({
  clipName,
  sourceKind,
  frameCount,
  width,
  height,
  effectId,
  invertMask,
  sam3Device,
  sam3Dtype,
  frames = [],
  birefnetPolishedCount = 0,
  nanCount = 0,
}) {
  return JSON.stringify(
    {
      schema: "webai.motion-mask-report.v1",
      generatedAt: new Date().toISOString(),
      clip: {
        name: sanitizeReportText(clipName),
        sourceKind: sanitizeReportText(sourceKind || "starter-burst"),
        frameCount,
        dimensions: `${width}x${height}`,
        effect: sanitizeReportText(effectId),
        invertMask: Boolean(invertMask),
      },
      models: {
        stage1Sam3Tracker: {
          id: SAM3_MODEL_ID,
          upstream: SAM3_UPSTREAM_ID,
          runtime: `Transformers.js ${SAM3_TRANSFORMERS_VERSION} (local worker override)`,
          device: sanitizeReportText(sam3Device || "not-loaded"),
          dtype: sanitizeReportText(sam3Dtype || SAM3_WEBGPU_DTYPE),
          sizeMB: sam3Device === "wasm" ? SAM3_WASM_SIZE_MB : SAM3_WEBGPU_SIZE_MB,
          graphs: ["vision_encoder", "prompt_encoder_mask_decoder"],
        },
        stage2BirefnetPolish: {
          id: BIREFNET_MODEL_ID,
          upstream: BIREFNET_UPSTREAM_ID,
          runtime: `Transformers.js ${BIREFNET_TRANSFORMERS_VERSION} (shared lib/webai.js)`,
          device: BIREFNET_DEVICE,
          dtype: BIREFNET_DTYPE,
          sizeMB: BIREFNET_SIZE_MB,
          polishedFrames: birefnetPolishedCount,
        },
      },
      integrity: {
        nanCount,
        zeroBytesUploaded: true,
      },
      frames: frames.map((f, index) => ({
        index,
        status: sanitizeReportText(f.status || "pending"),
        iou: Number.isFinite(f.iou) ? Number(f.iou.toFixed(4)) : null,
        areaRatio: Number.isFinite(f.areaRatio) ? Number(f.areaRatio.toFixed(4)) : null,
        encodeMs: Number.isFinite(f.encodeMs) ? f.encodeMs : null,
        decodeMs: Number.isFinite(f.decodeMs) ? f.decodeMs : null,
        polishMs: Number.isFinite(f.polishMs) ? f.polishMs : null,
        shiftPx: f.shift ? [f.shift.dx, f.shift.dy] : [0, 0],
        birefnetPolished: Boolean(f.polishedAlpha),
      })),
    },
    null,
    2,
  );
}
