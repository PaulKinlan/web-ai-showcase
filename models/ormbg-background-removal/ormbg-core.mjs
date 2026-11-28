// Pure, DOM-free core logic for ORMBG Background Removal (/models/ormbg-background-removal/).
//
// Upstream: schirrmacher/ormbg (Apache-2.0 — commercial-safe alternative to CC-BY-NC-4.0 RMBG-1.4)
// ONNX:     onnx-community/ormbg-ONNX (q8: 44.32 MB, fp16: 88.12 MB, fp32: 176.12 MB)
// Runtime:  Shared @huggingface/transformers@3.7.5 via ../../lib/webai.js (WASM q8 default)
// Task:     image-segmentation (Transformers.js pipeline task "background-removal")
// Family:   isnet (1024x1024 ViTFeatureExtractor salient object matting -> RawImage [H, W, 4] RGBA)

export const UPSTREAM_MODEL = "schirrmacher/ormbg";
export const ONNX_REPO = "onnx-community/ormbg-ONNX";
export const MODNET_REPO = "Xenova/modnet";
export const TASK = "image-segmentation";
export const PIPELINE_TASK = "background-removal";
export const FAMILY = "isnet";
export const ARCHITECTURE = "ISNet (1024×1024 salient object matting)";
export const LICENSE = "Apache-2.0";
export const DEVICE = "wasm";
export const DTYPE = "q8";
export const SIZE_MB = 44.3;
export const MODNET_SIZE_MB = 26;
export const INPUT_SIZE = 1024;

export const ONNX_ARTIFACTS = Object.freeze([
  {
    file: "onnx/model_quantized.onnx",
    precision: "q8 (int8/uint8)",
    sizeMB: 44.32,
    status: "Active WASM default (shared Transformers.js 3.7.5)",
  },
  {
    file: "onnx/model_fp16.onnx",
    precision: "fp16",
    sizeMB: 88.12,
    status: "Half-precision alternative",
  },
  {
    file: "onnx/model.onnx",
    precision: "fp32",
    sizeMB: 176.12,
    status: "Reference full-precision export",
  },
]);

/**
 * Curated rights-cleared sample photographs from media/assets/ (every file verified in
 * media/manifest.json and image-provenance/ledger.json — zero new rasters bundled).
 */
export const SAMPLE_PHOTOS = Object.freeze([
  {
    id: "obj-cat",
    label: "Domestic Cat",
    category: "Animal · Fur",
    path: "media/assets/obj-cat.jpg",
    width: 1200,
    height: 1600,
    creator: "Smirkybec",
    license: "CC BY-SA 4.0",
    alt: "A black-and-white domestic cat sitting upright on a textured sofa indoors",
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
    alt: "A white vintage 1916 Keds Champion sneaker photographed in side profile",
  },
  {
    id: "fashion-shirt",
    label: "Sports T-Shirt",
    category: "Product · Apparel",
    path: "media/assets/fashion-shirt.jpg",
    width: 960,
    height: 889,
    creator: "Seven Tigers Clothing / Auckland Museum",
    license: "CC BY 4.0",
    alt: "A white signed South Africa netball sports T-shirt photographed flat",
  },
  {
    id: "face-young-woman",
    label: "Smiling Portrait",
    category: "Portrait · Hair",
    path: "media/assets/face-young-woman.jpg",
    width: 1280,
    height: 850,
    creator: "Graham Crumb",
    license: "CC BY-SA 3.0",
    alt: "Close-up portrait of a smiling young woman against a soft natural background",
  },
  {
    id: "dog-outdoor",
    label: "Dog Outdoors",
    category: "Animal · Grass",
    path: "media/assets/dog-outdoor.jpg",
    width: 1275,
    height: 978,
    creator: "Collins, Tudor Washington",
    license: "CC BY 4.0",
    alt: "A dog standing on grass outdoors in front of a wire fence",
  },
  {
    id: "food-pizza",
    label: "Pizza on Plate",
    category: "Food · Tableware",
    path: "media/assets/food-pizza.jpg",
    width: 1280,
    height: 960,
    creator: "JIP",
    license: "CC BY-SA 4.0",
    alt: "A cooked round pizza served on a white ceramic plate beside a metal fork",
  },
  {
    id: "portrait-person",
    label: "Studio Portrait",
    category: "Portrait · Vintage",
    path: "media/assets/portrait-person.jpg",
    width: 1000,
    height: 722,
    creator: "Jones, W. A.",
    license: "Public domain",
    alt: "Studio portrait of a woman in a striped cardigan reclining on a chair",
  },
  {
    id: "bicycle-object",
    label: "Mountain Bike",
    category: "Thin Structure",
    path: "media/assets/bicycle-object.jpg",
    width: 1600,
    height: 1200,
    creator: "Ingolfson",
    license: "Public domain",
    alt: "A dark mountain bicycle leaning against a stone wall beside light snow",
  },
]);

/** Clamp a finite number into [min, max], returning fallback when non-finite. */
export function clampNumber(value, min, max, fallback = min) {
  const n = Number(value);
  if (!Number.isFinite(n)) return fallback;
  return Math.max(min, Math.min(max, n));
}

/** Validate non-zero positive integer image dimensions; throws a descriptive Error on 0x0. */
export function validateImageDimensions(width, height) {
  const w = Number(width);
  const h = Number(height);
  if (!Number.isFinite(w) || !Number.isFinite(h) || w <= 0 || h <= 0) {
    throw new Error("Image has zero intrinsic dimensions and cannot be processed.");
  }
  return { width: Math.round(w), height: Math.round(h) };
}

/**
 * Compute tight bounding box of foreground pixels where alpha >= threshold.
 * Coordinates are clamped to [0, width] x [0, height].
 */
export function computeAlphaBoundingBox(alpha, width, height, threshold = 128) {
  const w = Math.max(0, Math.round(Number(width) || 0));
  const h = Math.max(0, Math.round(Number(height) || 0));
  const total = w * h;
  if (!alpha || total <= 0 || alpha.length < total) {
    return {
      xmin: 0,
      ymin: 0,
      xmax: 0,
      ymax: 0,
      width: 0,
      height: 0,
      area: 0,
      areaPct: 0,
      empty: true,
    };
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
    return {
      xmin: 0,
      ymin: 0,
      xmax: 0,
      ymax: 0,
      width: 0,
      height: 0,
      area: 0,
      areaPct: 0,
      empty: true,
    };
  }

  const bw = xmax - xmin + 1;
  const bh = ymax - ymin + 1;
  const area = bw * bh;
  return {
    xmin,
    ymin,
    xmax: xmax + 1,
    ymax: ymax + 1,
    width: bw,
    height: bh,
    area,
    areaPct: (area / total) * 100,
    empty: false,
  };
}

/**
 * Analyze a single-channel 0..255 alpha matte for "See inside" telemetry & histogram rendering.
 * Splits pixels into solid foreground (>= solidFgMin), soft edge transition, and solid background
 * (<= solidBgMax), plus binary foreground coverage (>= 128) and tight subject bounding box.
 */
export function analyzeAlphaMatte(
  alpha,
  width,
  height,
  { solidFgMin = 230, solidBgMax = 25, bins = 16 } = {},
) {
  const w = Math.max(0, Math.round(Number(width) || 0));
  const h = Math.max(0, Math.round(Number(height) || 0));
  const total = w * h;
  const binCount = Math.max(2, Math.min(64, Math.round(Number(bins) || 16)));
  const hist = new Array(binCount).fill(0);

  if (!alpha || total <= 0 || alpha.length < total) {
    return {
      width: w,
      height: h,
      totalPixels: 0,
      solidFgPixels: 0,
      softEdgePixels: 0,
      solidBgPixels: 0,
      fgBinaryPixels: 0,
      solidFgPct: 0,
      softEdgePct: 0,
      solidBgPct: 0,
      coveragePct: 0,
      meanAlpha: 0,
      meanEdgeAlpha: 0,
      hist,
      bbox: computeAlphaBoundingBox(null, 0, 0),
    };
  }

  let solidFg = 0;
  let softEdge = 0;
  let solidBg = 0;
  let fgBinary = 0;
  let sumAlpha = 0;
  let sumEdgeAlpha = 0;
  const scale = binCount / 256;

  for (let i = 0; i < total; i++) {
    const a = alpha[i];
    sumAlpha += a;
    if (a >= 128) fgBinary++;
    if (a >= solidFgMin) {
      solidFg++;
    } else if (a <= solidBgMax) {
      solidBg++;
    } else {
      softEdge++;
      sumEdgeAlpha += a;
    }
    const b = Math.min(binCount - 1, Math.floor(a * scale));
    hist[b]++;
  }

  const bbox = computeAlphaBoundingBox(alpha, w, h, 128);
  return {
    width: w,
    height: h,
    totalPixels: total,
    solidFgPixels: solidFg,
    softEdgePixels: softEdge,
    solidBgPixels: solidBg,
    fgBinaryPixels: fgBinary,
    solidFgPct: (solidFg / total) * 100,
    softEdgePct: (softEdge / total) * 100,
    solidBgPct: (solidBg / total) * 100,
    coveragePct: (fgBinary / total) * 100,
    meanAlpha: sumAlpha / total,
    meanEdgeAlpha: softEdge > 0 ? sumEdgeAlpha / softEdge : 0,
    hist,
    bbox,
  };
}

/**
 * Fast O(W*H) separable sliding-window box blur over an 8-bit single-channel alpha array.
 * Keeps UI scrubbing snappy even on high-resolution photos with zero re-inference.
 */
export function boxBlurAlpha(alpha, width, height, radius) {
  const w = Math.max(0, Math.round(Number(width) || 0));
  const h = Math.max(0, Math.round(Number(height) || 0));
  const total = w * h;
  if (!alpha || total <= 0) return new Uint8Array(0);
  const r = Math.max(0, Math.min(24, Math.round(Number(radius) || 0)));
  if (r === 0) return Uint8Array.from(alpha.subarray ? alpha.subarray(0, total) : alpha.slice(0, total));

  const tmp = new Uint8Array(total);
  const out = new Uint8Array(total);
  const diam = r * 2 + 1;

  // Horizontal pass
  for (let y = 0; y < h; y++) {
    const row = y * w;
    let sum = 0;
    for (let dx = -r; dx <= r; dx++) {
      const cx = dx < 0 ? 0 : dx >= w ? w - 1 : dx;
      sum += alpha[row + cx];
    }
    for (let x = 0; x < w; x++) {
      tmp[row + x] = Math.round(sum / diam);
      const outX = x - r;
      const inX = x + r + 1;
      const clampedOut = outX < 0 ? 0 : outX;
      const clampedIn = inX >= w ? w - 1 : inX;
      sum += alpha[row + clampedIn] - alpha[row + clampedOut];
    }
  }

  // Vertical pass
  for (let x = 0; x < w; x++) {
    let sum = 0;
    for (let dy = -r; dy <= r; dy++) {
      const cy = dy < 0 ? 0 : dy >= h ? h - 1 : dy;
      sum += tmp[cy * w + x];
    }
    for (let y = 0; y < h; y++) {
      out[y * w + x] = Math.round(sum / diam);
      const outY = y - r;
      const inY = y + r + 1;
      const clampedOut = outY < 0 ? 0 : outY;
      const clampedIn = inY >= h ? h - 1 : inY;
      sum += tmp[clampedIn * w + x] - tmp[clampedOut * w + x];
    }
  }

  return out;
}

/**
 * Refine a raw 0..255 alpha matte interactively (threshold, softness ramp, feather blur, invert)
 * without re-running model inference.
 * When threshold===0.5, softness===0.5, featherRadius===0, and invert===false, returns an exact
 * identity copy of the raw matte.
 */
export function refineAlphaMatte(
  alpha,
  width,
  height,
  { threshold = 0.5, softness = 0.5, featherRadius = 0, invert = false } = {},
) {
  const w = Math.max(0, Math.round(Number(width) || 0));
  const h = Math.max(0, Math.round(Number(height) || 0));
  const total = w * h;
  if (!alpha || total <= 0) return new Uint8Array(0);

  const thr = clampNumber(threshold, 0.01, 0.99, 0.5);
  const soft = clampNumber(softness, 0, 0.5, 0.5);
  const feather = Math.max(0, Math.min(24, Math.round(Number(featherRadius) || 0)));
  const identityRamp = Math.abs(thr - 0.5) < 1e-6 && Math.abs(soft - 0.5) < 1e-6;

  // Build 256-entry lookup table so pixel refinement is O(1) table lookup per pixel.
  const lut = new Uint8Array(256);
  const lo = Math.max(0, thr - soft);
  const hi = Math.min(1, thr + soft);
  const span = hi - lo;

  for (let a = 0; a < 256; a++) {
    let v;
    if (identityRamp) {
      v = a;
    } else {
      const norm = a / 255;
      if (span <= 1e-5) {
        v = norm >= thr ? 255 : 0;
      } else {
        const t = clampNumber((norm - lo) / span, 0, 1, 0);
        const smooth = t * t * (3 - 2 * t);
        v = Math.round(smooth * 255);
      }
    }
    lut[a] = invert ? 255 - v : v;
  }

  let refined = new Uint8Array(total);
  for (let i = 0; i < total; i++) {
    refined[i] = lut[alpha[i]];
  }

  if (feather > 0) {
    refined = boxBlurAlpha(refined, w, h, feather);
  }
  return refined;
}

// 1D squared Euclidean distance transform (Felzenszwalb & Huttenlocher, 2012) in O(N).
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
 * O(W*H) exact 2D Euclidean distance transform dilation for crisp, round anti-aliased die-cut
 * sticker outlines at any radius without O(W*H*R^2) main-thread stalls.
 */
export function dilateAlphaMask(alpha, width, height, radius, { threshold = 128 } = {}) {
  const w = Math.max(0, Math.round(Number(width) || 0));
  const h = Math.max(0, Math.round(Number(height) || 0));
  const total = w * h;
  if (!alpha || total <= 0) return new Uint8Array(0);
  const r = clampNumber(radius, 0, 96, 0);
  const thr = clampNumber(threshold, 1, 255, 128);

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

  // Transform along columns
  for (let x = 0; x < w; x++) {
    for (let y = 0; y < h; y++) f[y] = distSq[y * w + x];
    edt1d(f, h, v, z, d);
    for (let y = 0; y < h; y++) distSq[y * w + x] = d[y];
  }

  // Transform along rows
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) f[x] = distSq[row + x];
    edt1d(f, w, v, z, d);
    for (let x = 0; x < w; x++) distSq[row + x] = d[x];
  }

  // Anti-aliased radial falloff across [r, r + 1.2] px for smooth vinyl die-cut edges.
  const out = new Uint8Array(total);
  const rOuter = r + 1.2;
  const rInnerSq = r * r;
  const rOuterSq = rOuter * rOuter;
  for (let i = 0; i < total; i++) {
    const d2 = distSq[i];
    if (d2 <= rInnerSq) {
      out[i] = 255;
    } else if (d2 < rOuterSq) {
      const dist = Math.sqrt(d2);
      const t = clampNumber((rOuter - dist) / 1.2, 0, 1, 0);
      out[i] = Math.round(t * 255);
    }
  }
  return out;
}

/**
 * Pure Porter-Duff source-over RGB compositing of foreground pixel over opaque background pixel.
 */
export function compositePixelRgb(fgR, fgG, fgB, fgAlpha, bgR, bgG, bgB) {
  const a = clampNumber(fgAlpha, 0, 255, 0) / 255;
  const inv = 1 - a;
  return [
    Math.round(clampNumber(fgR * a + bgR * inv, 0, 255, 0)),
    Math.round(clampNumber(fgG * a + bgG * inv, 0, 255, 0)),
    Math.round(clampNumber(fgB * a + bgB * inv, 0, 255, 0)),
  ];
}

/**
 * Compute uniform studio auto-crop canvas dimensions and subject placement for e-commerce export.
 * Supports "tight", "1:1", "4:5", and "16:9" aspect presets with configurable percentage padding.
 */
export function computeStudioCropLayout(
  bbox,
  srcWidth,
  srcHeight,
  { paddingPct = 12, aspect = "tight", minSize = 64 } = {},
) {
  const sw = Math.max(1, Math.round(Number(srcWidth) || 1));
  const sh = Math.max(1, Math.round(Number(srcHeight) || 1));
  const hasBbox = bbox && !bbox.empty && bbox.width > 0 && bbox.height > 0;

  const sx = hasBbox ? Math.max(0, Math.min(sw - 1, Math.floor(bbox.xmin))) : 0;
  const sy = hasBbox ? Math.max(0, Math.min(sh - 1, Math.floor(bbox.ymin))) : 0;
  const bw = hasBbox ? Math.max(1, Math.min(sw - sx, Math.ceil(bbox.width))) : sw;
  const bh = hasBbox ? Math.max(1, Math.min(sh - sy, Math.ceil(bbox.height))) : sh;

  const padFrac = clampNumber(paddingPct, 0, 40, 12) / 100;
  const padPx = Math.round(Math.max(bw, bh) * padFrac);

  let cw = Math.max(minSize, bw + padPx * 2);
  let ch = Math.max(minSize, bh + padPx * 2);

  let targetRatio = null;
  if (aspect === "1:1") targetRatio = 1;
  else if (aspect === "4:5") targetRatio = 4 / 5;
  else if (aspect === "16:9") targetRatio = 16 / 9;

  if (targetRatio != null) {
    const curRatio = cw / ch;
    if (curRatio < targetRatio) {
      cw = Math.ceil(ch * targetRatio);
    } else if (curRatio > targetRatio) {
      ch = Math.ceil(cw / targetRatio);
    }
  }

  const dstX = Math.round((cw - bw) / 2);
  const dstY = Math.round((ch - bh) / 2);

  return {
    canvasWidth: cw,
    canvasHeight: ch,
    srcX: sx,
    srcY: sy,
    srcW: bw,
    srcH: bh,
    dstX,
    dstY,
    dstW: bw,
    dstH: bh,
    paddingPx: padPx,
    aspect,
  };
}

/**
 * Compare two single-channel 0..255 alpha mattes on the exact same image (ORMBG vs MODNet).
 * Returns binary foreground IoU, Dice, Mean Absolute Alpha Diff (0..1), disagreement breakdown,
 * and per-model soft-edge percentages.
 */
export function compareAlphaMattes(alphaA, alphaB, width, height, { threshold = 128 } = {}) {
  const w = Math.max(0, Math.round(Number(width) || 0));
  const h = Math.max(0, Math.round(Number(height) || 0));
  const total = w * h;
  if (!alphaA || !alphaB || total <= 0 || alphaA.length < total || alphaB.length < total) {
    return {
      totalPixels: 0,
      binaryIou: 0,
      dice: 0,
      meanAbsDiff: 0,
      maxAbsDiff: 0,
      bothFgPct: 0,
      onlyAPct: 0,
      onlyBPct: 0,
      bothBgPct: 0,
      disagreementPct: 0,
      softEdgeAPct: 0,
      softEdgeBPct: 0,
    };
  }

  const thr = clampNumber(threshold, 1, 255, 128);
  let bothFg = 0;
  let onlyA = 0;
  let onlyB = 0;
  let bothBg = 0;
  let sumAbs = 0;
  let maxAbs = 0;
  let softA = 0;
  let softB = 0;

  for (let i = 0; i < total; i++) {
    const a = alphaA[i];
    const b = alphaB[i];
    const diff = Math.abs(a - b);
    sumAbs += diff;
    if (diff > maxAbs) maxAbs = diff;

    if (a > 25 && a < 230) softA++;
    if (b > 25 && b < 230) softB++;

    const fa = a >= thr;
    const fb = b >= thr;
    if (fa && fb) bothFg++;
    else if (fa) onlyA++;
    else if (fb) onlyB++;
    else bothBg++;
  }

  const union = bothFg + onlyA + onlyB;
  const binaryIou = union > 0 ? bothFg / union : 1;
  const denomDice = 2 * bothFg + onlyA + onlyB;
  const dice = denomDice > 0 ? (2 * bothFg) / denomDice : 1;

  return {
    totalPixels: total,
    binaryIou,
    dice,
    meanAbsDiff: sumAbs / (total * 255),
    maxAbsDiff: maxAbs,
    bothFgPct: (bothFg / total) * 100,
    onlyAPct: (onlyA / total) * 100,
    onlyBPct: (onlyB / total) * 100,
    bothBgPct: (bothBg / total) * 100,
    disagreementPct: ((onlyA + onlyB) / total) * 100,
    softEdgeAPct: (softA / total) * 100,
    softEdgeBPct: (softB / total) * 100,
  };
}

/**
 * Formula-safe RFC 4180 CSV cell escaping: neutralizes leading formula characters
 * (=, +, -, @, even after whitespace/tabs/newlines) and leading control whitespace
 * (tab, CR, LF) by prefixing an apostrophe, then quotes if required by RFC 4180.
 */
const FORMULA_PREFIX_RE = /^[\t\r\n ]*[=+\-@]|^[\t\r\n]/;

export function escapeCsvCell(value) {
  let s = String(value ?? "");
  if (FORMULA_PREFIX_RE.test(s)) {
    s = "'" + s;
  }
  if (/[",\r\n]/.test(s)) {
    return `"${s.replace(/"/g, '""')}"`;
  }
  return s;
}

/** Format batch cutout metrics as formula-safe RFC 4180 CSV. */
export function formatBatchCsv(records = []) {
  const header = [
    "image",
    "width",
    "height",
    "solid_fg_pct",
    "soft_edge_pct",
    "solid_bg_pct",
    "coverage_pct",
    "bbox_x",
    "bbox_y",
    "bbox_w",
    "bbox_h",
    "export_w",
    "export_h",
    "ms",
    "device",
    "dtype",
  ].join(",");

  const rows = [header];
  for (const r of records) {
    const m = r?.metrics || {};
    const b = m.bbox || {};
    const layout = r?.layout || {};
    rows.push(
      [
        escapeCsvCell(r?.label || r?.id || "image"),
        Number(r?.width) || 0,
        Number(r?.height) || 0,
        (Number(m.solidFgPct) || 0).toFixed(2),
        (Number(m.softEdgePct) || 0).toFixed(2),
        (Number(m.solidBgPct) || 0).toFixed(2),
        (Number(m.coveragePct) || 0).toFixed(2),
        Math.round(Number(b.xmin) || 0),
        Math.round(Number(b.ymin) || 0),
        Math.round(Number(b.width) || 0),
        Math.round(Number(b.height) || 0),
        Math.round(Number(layout.canvasWidth) || Number(r?.width) || 0),
        Math.round(Number(layout.canvasHeight) || Number(r?.height) || 0),
        Math.round(Number(r?.ms) || 0),
        escapeCsvCell(r?.device || DEVICE),
        escapeCsvCell(r?.dtype || DTYPE),
      ].join(","),
    );
  }
  return rows.join("\n");
}

/** Format batch cutout manifest as structured JSON audit output. */
export function formatBatchJson(records = [], { generatedAt = new Date().toISOString(), settings = {} } = {}) {
  const payload = {
    schema: "ormbg-batch-cutout-manifest/v1",
    generatedAt,
    upstreamModel: UPSTREAM_MODEL,
    onnxRepo: ONNX_REPO,
    license: LICENSE,
    pipelineTask: PIPELINE_TASK,
    runtime: "@huggingface/transformers@3.7.5",
    device: DEVICE,
    dtype: DTYPE,
    settings: {
      aspect: settings.aspect || "tight",
      paddingPct: Number(settings.paddingPct ?? 12),
      backdrop: settings.backdrop || "transparent",
      shadow: Boolean(settings.shadow),
    },
    count: records.length,
    items: records.map((r) => {
      const m = r?.metrics || {};
      const b = m.bbox || {};
      const layout = r?.layout || {};
      return {
        id: String(r?.id || ""),
        label: String(r?.label || ""),
        width: Number(r?.width) || 0,
        height: Number(r?.height) || 0,
        ms: Math.round(Number(r?.ms) || 0),
        solidFgPct: Number((Number(m.solidFgPct) || 0).toFixed(2)),
        softEdgePct: Number((Number(m.softEdgePct) || 0).toFixed(2)),
        solidBgPct: Number((Number(m.solidBgPct) || 0).toFixed(2)),
        coveragePct: Number((Number(m.coveragePct) || 0).toFixed(2)),
        bbox: {
          xmin: Math.round(Number(b.xmin) || 0),
          ymin: Math.round(Number(b.ymin) || 0),
          width: Math.round(Number(b.width) || 0),
          height: Math.round(Number(b.height) || 0),
          empty: Boolean(b.empty),
        },
        exportCanvas: {
          width: Math.round(Number(layout.canvasWidth) || Number(r?.width) || 0),
          height: Math.round(Number(layout.canvasHeight) || Number(r?.height) || 0),
        },
      };
    }),
  };
  return JSON.stringify(payload, null, 2);
}
