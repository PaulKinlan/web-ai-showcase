// Pure, DOM-free core for Xenova/glpn-nyu (upstream vinvino02/glpn-nyu, Apache-2.0).
//
// Everything here is deterministic and Node-testable:
//   - Verified HF artifact metadata & exact decimal MB calculation (64.8 MB q8 WASM)
//   - 4-stage MiT-B4 SegFormer encoder & Global-Local Selective Feature Fusion architecture specs
//   - Rights-cleared indoor/object starter scenes from media/manifest.json (zero new rasters)
//   - Multiple-of-32 input grid sizing (matching preprocessor_config.json size_divisor: 32)
//   - Metric depth statistics (0–10 m), near/mid/far bands, 32-bin histogram
//   - Perceptual colormaps (pure numeric RGB stops, zero raw hex strings)
//   - Patch depth probing & 2-point metric comparison (Z_A, Z_B, ΔZ, pinhole 3D distance)
//   - Horizontal floorplan scanline projection (X_m, Z_m), clearance corridor spans & OWASP CSV
//   - Metric optical depth-of-field bokeh & red/cyan Dubois stereo anaglyph synthesis
//   - Multi-model RT-DETRv2 box -> GLPN median meter radar aggregation & OWASP CSV

export const MODEL_ID = "Xenova/glpn-nyu";
export const UPSTREAM_ID = "vinvino02/glpn-nyu";
export const MODEL_REVISION = "12ed5d2c6082d13e56f8f64c236a4872ff5ea0bb";
export const TASK = "depth-estimation";
export const MODALITY = "vision";
export const FAMILY = "glpn-nyu";
export const LICENSE = "Apache-2.0";
export const RUNTIME = "transformers.js";
export const SHARED_PIN = "3.7.5";
export const DTYPE = "q8";
export const BACKEND = "wasm";

export const ONNX_FILE = "onnx/model_quantized.onnx";
export const ONNX_BYTES = 64_785_689;
export const CONFIG_BYTES = 933;
export const PREPROCESSOR_BYTES = 187;
export const TOTAL_BYTES = ONNX_BYTES + CONFIG_BYTES + PREPROCESSOR_BYTES; // 64,786,809 B
export const SIZE_MB = Math.round((TOTAL_BYTES / 1e6) * 10) / 10; // 64.8 MB (decimal 10^6)

export const MAX_DEPTH_M = 10;
export const SIZE_DIVISOR = 32;
export const DEFAULT_MAX_SIDE = 384;
export const DEFAULT_HFOV_DEG = 58; // NYUv2 Kinect v1 horizontal field of view (~58 deg)
export const MAX_UPLOAD_BYTES = 25 * 1024 * 1024;

// Stage 1 partner for multi-model/ (reusing exact verified built contract)
export const STAGE1_MODEL_ID = "onnx-community/rtdetr_v2_r18vd-ONNX";
export const STAGE1_TASK = "object-detection";
export const STAGE1_DTYPE = "q8";
export const STAGE1_SIZE_MB = 21;
export const STAGE1_LICENSE = "Apache-2.0";

// Exact MiT-B4 SegFormer encoder + Global-Local Selective Feature Fusion decoder from config.json
export const ENCODER_STAGES = Object.freeze([
  { stage: 1, name: "Mix Transformer Block 1", stride: 4, patchSize: 7, channels: 64, blocks: 3, heads: 1, srRatio: 8, role: "Fine local edges & furniture boundaries" },
  { stage: 2, name: "Mix Transformer Block 2", stride: 8, patchSize: 3, channels: 128, blocks: 8, heads: 2, srRatio: 4, role: "Mid-scale object contours & surfaces" },
  { stage: 3, name: "Mix Transformer Block 3", stride: 16, patchSize: 3, channels: 320, blocks: 27, heads: 5, srRatio: 2, role: "Semantic room layout & occlusions" },
  { stage: 4, name: "Mix Transformer Block 4", stride: 32, patchSize: 3, channels: 512, blocks: 3, heads: 8, srRatio: 1, role: "Global scene scale & room envelope" },
]);

export const DECODER_SPEC = Object.freeze({
  name: "Selective Feature Fusion (SFF) Decoder",
  hiddenSize: 64,
  activation: "Sigmoid × max_depth (10.0 m)",
  trainingDataset: "NYU Depth V2 (indoor RGB-D, 0–10 m)",
});

// Rights-cleared starter scenes already ledgered in media/manifest.json & image-provenance/ledger.json
export const INDOOR_SCENES = Object.freeze([
  {
    id: "obj-room",
    label: "Bedroom Interior",
    file: "media/assets/obj-room.webp",
    width: 1280,
    height: 854,
    domain: "indoor",
    alt: "A furnished bedroom interior with wooden headboard, bedside furniture, and receding walls",
    note: "Canonical indoor NYUv2 domain: foreground bed/furniture planes receding to back walls.",
    defaultPointA: { xNorm: 0.34, yNorm: 0.72 },
    defaultPointB: { xNorm: 0.54, yNorm: 0.36 },
    defaultScanY: 0.58,
    defaultFocusNorm: { xNorm: 0.34, yNorm: 0.72 },
  },
  {
    id: "obj-cat",
    label: "Cat on Sofa",
    file: "media/assets/obj-cat.webp",
    width: 1200,
    height: 1600,
    domain: "indoor",
    alt: "A black-and-white domestic cat sitting on an indoor sofa",
    note: "Crisp foreground cat vs mid-ground sofa cushions vs background room — great for bokeh & object radar.",
    defaultPointA: { xNorm: 0.48, yNorm: 0.56 },
    defaultPointB: { xNorm: 0.16, yNorm: 0.22 },
    defaultScanY: 0.56,
    defaultFocusNorm: { xNorm: 0.48, yNorm: 0.56 },
  },
  {
    id: "portrait-person",
    label: "Studio Chair Portrait",
    file: "media/assets/portrait-person.webp",
    width: 1000,
    height: 722,
    domain: "indoor",
    alt: "Young woman wearing a skirt and striped cardigan reclining on a chair for a studio portrait",
    note: "Indoor studio portrait with clear foreground subject, chair geometry, and rear backdrop.",
    defaultPointA: { xNorm: 0.52, yNorm: 0.5 },
    defaultPointB: { xNorm: 0.86, yNorm: 0.2 },
    defaultScanY: 0.52,
    defaultFocusNorm: { xNorm: 0.52, yNorm: 0.46 },
  },
  {
    id: "food-pizza",
    label: "Tabletop Pizza",
    file: "media/assets/food-pizza.webp",
    width: 1280,
    height: 960,
    domain: "indoor-close",
    alt: "A pizza on a round plate with a fork on a tabletop",
    note: "Near-field indoor tabletop shot testing sub-1.5 m metric estimation and object detection.",
    defaultPointA: { xNorm: 0.48, yNorm: 0.54 },
    defaultPointB: { xNorm: 0.14, yNorm: 0.16 },
    defaultScanY: 0.54,
    defaultFocusNorm: { xNorm: 0.48, yNorm: 0.54 },
  },
  {
    id: "city-street",
    label: "Evora Street (Outdoor)",
    file: "media/assets/city-street.webp",
    width: 1063,
    height: 1600,
    domain: "outdoor-ood",
    alt: "Narrow historic Evora street receding into architectural depth",
    note: "Honest out-of-domain probe: NYUv2 indoor weights cap depth at 10 m on long outdoor alleys.",
    defaultPointA: { xNorm: 0.22, yNorm: 0.72 },
    defaultPointB: { xNorm: 0.52, yNorm: 0.34 },
    defaultScanY: 0.62,
    defaultFocusNorm: { xNorm: 0.22, yNorm: 0.72 },
  },
]);

export function getSceneById(id) {
  return INDOOR_SCENES.find((s) => s.id === id) || INDOOR_SCENES[0];
}

export function clamp(v, lo, hi) {
  if (!Number.isFinite(v)) return lo;
  return v < lo ? lo : v > hi ? hi : v;
}

export function validateImageDimensions(width, height) {
  const w = Number(width);
  const h = Number(height);
  if (!Number.isFinite(w) || !Number.isFinite(h) || w < 1 || h < 1) {
    throw new Error(`Invalid image dimensions (${width}×${height}); expected positive non-zero size.`);
  }
  return { width: Math.round(w), height: Math.round(h) };
}

const IMAGE_EXT_RE = /\.(png|jpe?g|webp|avif|gif|bmp)$/i;

export function validateUploadMeta(file) {
  if (!file) throw new Error("No file selected.");
  const name = String(file.name || "uploaded-image");
  const type = String(file.type || "").toLowerCase();
  const size = Number(file.size || 0);
  const isImageMime = type.startsWith("image/");
  const hasImageExt = IMAGE_EXT_RE.test(name);
  if (!isImageMime && !(type === "" && hasImageExt)) {
    throw new Error(`Unsupported file "${name}" (${type || "unknown type"}). Choose a PNG, JPEG, WebP, or AVIF image.`);
  }
  if (size <= 0) {
    throw new Error(`File "${name}" is empty (0 bytes).`);
  }
  if (size > MAX_UPLOAD_BYTES) {
    throw new Error(`File "${name}" is ${(size / 1e6).toFixed(1)} MB — maximum supported upload is ${(MAX_UPLOAD_BYTES / 1e6).toFixed(0)} MB.`);
  }
  return { name, type: type || "image/*", size };
}

/**
 * Snap input dimensions to exact multiples of SIZE_DIVISOR (32) required by GLPNFeatureExtractor
 * while keeping the longest edge <= maxSide so CPU WASM stays responsive.
 */
export function computeGlpnGrid(srcWidth, srcHeight, maxSide = DEFAULT_MAX_SIDE) {
  const { width: sw, height: sh } = validateImageDimensions(srcWidth, srcHeight);
  const capped = clamp(Number(maxSide) || DEFAULT_MAX_SIDE, 128, 640);
  const scale = Math.min(1, capped / Math.max(sw, sh));
  const snap = (val) => Math.max(64, Math.min(640, Math.round(val / SIZE_DIVISOR) * SIZE_DIVISOR));
  return {
    width: snap(sw * scale),
    height: snap(sh * scale),
  };
}

/**
 * Compute per-stage MiT-B4 spatial feature grid dimensions for an input grid (width × height).
 */
export function computeEncoderStageShapes(width, height) {
  const { width: w, height: h } = validateImageDimensions(width, height);
  return ENCODER_STAGES.map((st) => ({
    ...st,
    featW: Math.max(1, Math.floor(w / st.stride)),
    featH: Math.max(1, Math.floor(h / st.stride)),
    tokens: Math.max(1, Math.floor(w / st.stride)) * Math.max(1, Math.floor(h / st.stride)),
  }));
}

/**
 * Compute metric depth distribution stats (in meters), near/mid/far room bands, and a 32-bin histogram.
 * Near: < 2.0 m · Mid: 2.0 – 5.0 m · Far: >= 5.0 m (0–10 m NYUv2 indoor range).
 */
export function computeMetricStats(depthM, { bins = 32, histMinM = 0, histMaxM = MAX_DEPTH_M } = {}) {
  if (!depthM || depthM.length === 0) {
    throw new Error("Cannot compute metric depth stats on an empty buffer.");
  }
  let min = Infinity;
  let max = -Infinity;
  let sum = 0;
  let finiteCount = 0;
  let nanCount = 0;
  let nearCount = 0;
  let midCount = 0;
  let farCount = 0;

  const histogram = new Array(bins).fill(0);
  const span = Math.max(1e-4, histMaxM - histMinM);
  const step = Math.max(1, Math.floor(depthM.length / 8192));
  const sample = [];

  for (let i = 0; i < depthM.length; i++) {
    const v = depthM[i];
    if (!Number.isFinite(v)) {
      nanCount += 1;
      continue;
    }
    if (v < min) min = v;
    if (v > max) max = v;
    sum += v;
    finiteCount += 1;
    if (v < 2.0) nearCount += 1;
    else if (v < 5.0) midCount += 1;
    else farCount += 1;

    const b = Math.min(bins - 1, Math.max(0, Math.floor(((v - histMinM) / span) * bins)));
    histogram[b] += 1;
    if (i % step === 0) sample.push(v);
  }

  if (finiteCount === 0) {
    return {
      min: 0, max: 0, mean: 0, p05: 0, p25: 0, p50: 0, p75: 0, p95: 0,
      finiteCount: 0, nanCount,
      nearPct: 0, midPct: 0, farPct: 0,
      bandCounts: { near: 0, mid: 0, far: 0 },
      histogram,
      histMinM,
      histMaxM,
    };
  }

  sample.sort((a, b) => a - b);
  const q = (p) => sample[Math.min(sample.length - 1, Math.max(0, Math.floor(p * (sample.length - 1))))];

  return {
    min,
    max,
    mean: sum / finiteCount,
    p05: q(0.05),
    p25: q(0.25),
    p50: q(0.5),
    p75: q(0.75),
    p95: q(0.95),
    finiteCount,
    nanCount,
    nearPct: (nearCount / finiteCount) * 100,
    midPct: (midCount / finiteCount) * 100,
    farPct: (farCount / finiteCount) * 100,
    bandCounts: { near: nearCount, mid: midCount, far: farCount },
    histogram,
    histMinM,
    histMaxM,
  };
}

// ── Perceptual colormaps (pure numeric RGB tuples — zero raw hex strings) ─────────────────────────

const PALETTE_STOPS = Object.freeze({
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
  plasma: [
    [0.0, 13, 8, 135],
    [0.25, 126, 3, 168],
    [0.5, 204, 71, 120],
    [0.75, 248, 149, 64],
    [1.0, 240, 249, 33],
  ],
  grayscale: [
    [0.0, 18, 18, 22],
    [1.0, 246, 246, 248],
  ],
});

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
    const u = clamp((t - s0[0]) / span, 0, 1);
    lut[i * 3] = Math.round(s0[1] + (s1[1] - s0[1]) * u);
    lut[i * 3 + 1] = Math.round(s0[2] + (s1[2] - s0[2]) * u);
    lut[i * 3 + 2] = Math.round(s0[3] + (s1[3] - s0[3]) * u);
  }
  LUT_CACHE.set(key, lut);
  return lut;
}

/**
 * Colorize a metric depth Float32Array (in meters) into RGBA pixels.
 * Smaller meter values are nearer; invertNearWarm=true maps near -> warm/bright and far -> cool/dark.
 */
export function metricDepthToRgba(
  depthM,
  width,
  height,
  { palette = "turbo", minM = 0.3, maxM = 6.0, invertNearWarm = true } = {},
) {
  const { width: w, height: h } = validateImageDimensions(width, height);
  const total = w * h;
  const lo = Number.isFinite(minM) ? minM : 0;
  const hi = Number.isFinite(maxM) && maxM > lo + 1e-3 ? maxM : lo + 1;
  const span = hi - lo;
  const lut = getColormapLut(palette);
  const rgba = new Uint8ClampedArray(total * 4);

  for (let i = 0; i < total; i++) {
    const v = depthM[i];
    const norm = Number.isFinite(v) ? clamp((v - lo) / span, 0, 1) : 1;
    const t = invertNearWarm ? 1 - norm : norm;
    const idx = Math.round(t * 255) * 3;
    const o = i * 4;
    rgba[o] = lut[idx];
    rgba[o + 1] = lut[idx + 1];
    rgba[o + 2] = lut[idx + 2];
    rgba[o + 3] = 255;
  }
  return rgba;
}

// ── Point probing & two-point metric comparison (Overview + Basics) ───────────────────────────────

export function classifyDepthZone(meters) {
  if (!Number.isFinite(meters)) return "Unknown";
  if (meters < 2.0) return "Near (<2 m)";
  if (meters < 5.0) return "Mid (2–5 m)";
  return "Far (≥5 m)";
}

/** Sample robust patch median + raw center pixel depth in meters around (x, y). */
export function sampleDepthPatch(depthM, width, height, x, y, radius = 2) {
  const { width: w, height: h } = validateImageDimensions(width, height);
  const cx = clamp(Math.round(x), 0, w - 1);
  const cy = clamp(Math.round(y), 0, h - 1);
  const r = Math.max(0, Math.min(8, Math.round(radius)));
  const vals = [];
  for (let dy = -r; dy <= r; dy++) {
    const py = cy + dy;
    if (py < 0 || py >= h) continue;
    for (let dx = -r; dx <= r; dx++) {
      const px = cx + dx;
      if (px < 0 || px >= w) continue;
      const v = depthM[py * w + px];
      if (Number.isFinite(v)) vals.push(v);
    }
  }
  if (vals.length === 0) {
    return { x: cx, y: cy, centerM: 0, medianM: 0, minM: 0, maxM: 0, zone: "Unknown" };
  }
  vals.sort((a, b) => a - b);
  const medianM = vals[vals.length >> 1];
  const rawCenter = depthM[cy * w + cx];
  return {
    x: cx,
    y: cy,
    centerM: Number.isFinite(rawCenter) ? rawCenter : medianM,
    medianM,
    minM: vals[0],
    maxM: vals[vals.length - 1],
    zone: classifyDepthZone(medianM),
  };
}

/**
 * Compare two image points in metric 3D camera space using a pinhole model with horizontal FoV.
 * Returns exact metric Z values, depth delta ΔZ, approximate lateral/vertical offsets, and 3D distance.
 */
export function compareTwoPoints(depthM, width, height, pointA, pointB, { hfovDeg = DEFAULT_HFOV_DEG } = {}) {
  const { width: w, height: h } = validateImageDimensions(width, height);
  const a = sampleDepthPatch(depthM, w, h, pointA.x, pointA.y, 2);
  const b = sampleDepthPatch(depthM, w, h, pointB.x, pointB.y, 2);
  const fovRad = (clamp(hfovDeg, 25, 110) * Math.PI) / 180;
  const fx = w / (2 * Math.tan(fovRad / 2));
  const cx = w * 0.5;
  const cy = h * 0.5;

  const ax = ((a.x - cx) / fx) * a.medianM;
  const ay = ((a.y - cy) / fx) * a.medianM;
  const az = a.medianM;

  const bx = ((b.x - cx) / fx) * b.medianM;
  const by = ((b.y - cy) / fx) * b.medianM;
  const bz = b.medianM;

  const dx = bx - ax;
  const dy = by - ay;
  const dz = bz - az;
  const approxLateralM = Math.hypot(dx, dy);
  const approx3dDistM = Math.hypot(dx, dy, dz);
  const closer = Math.abs(dz) < 0.05 ? "Same depth plane" : dz > 0 ? "Point A is closer" : "Point B is closer";

  return {
    a: { ...a, xM: ax, yM: ay, zM: az },
    b: { ...b, xM: bx, yM: by, zM: bz },
    deltaZ: dz,
    absDeltaZ: Math.abs(dz),
    approxLateralM,
    approx3dDistM,
    closer,
    hfovDeg,
  };
}

// ── Horizontal floorplan scanline & doorway/furniture clearance (Practical) ───────────────────────

export function extractScanlineProfile(
  depthM,
  width,
  height,
  { yNorm = 0.58, bandHalfPx = 3, hfovDeg = DEFAULT_HFOV_DEG, clearanceThresholdM = 2.0 } = {},
) {
  const { width: w, height: h } = validateImageDimensions(width, height);
  const rowY = clamp(Math.round(clamp(yNorm, 0.05, 0.95) * (h - 1)), 0, h - 1);
  const half = Math.max(0, Math.min(12, Math.round(bandHalfPx)));
  const fovRad = (clamp(hfovDeg, 25, 110) * Math.PI) / 180;
  const fx = w / (2 * Math.tan(fovRad / 2));
  const cx = w * 0.5;
  const threshold = clamp(Number(clearanceThresholdM) || 2.0, 0.3, MAX_DEPTH_M);

  const columns = new Array(w);
  const zVals = [];
  let minObstacleM = Infinity;
  let maxDepthM = -Infinity;
  let openColumns = 0;

  for (let u = 0; u < w; u++) {
    const strip = [];
    for (let dy = -half; dy <= half; dy++) {
      const py = rowY + dy;
      if (py < 0 || py >= h) continue;
      const v = depthM[py * w + u];
      if (Number.isFinite(v)) strip.push(v);
    }
    strip.sort((a, b) => a - b);
    const zM = strip.length ? strip[strip.length >> 1] : 0;
    const xM = ((u - cx) / fx) * zM;
    const passable = zM >= threshold;
    if (passable) openColumns += 1;
    if (zM < minObstacleM) minObstacleM = zM;
    if (zM > maxDepthM) maxDepthM = zM;
    zVals.push(zM);
    columns[u] = { u, xM, zM, passable };
  }

  // Extract contiguous open-clearance spans (doorways / walkable corridors)
  const spans = [];
  let start = -1;
  for (let u = 0; u <= w; u++) {
    const ok = u < w && columns[u].passable;
    if (ok && start === -1) {
      start = u;
    } else if (!ok && start !== -1) {
      const end = u - 1;
      const pixelSpan = end - start + 1;
      if (pixelSpan >= 4) {
        // Estimate physical width at the span's entrance threshold depth (conservative bottleneck)
        const leftX = ((start - cx) / fx) * threshold;
        const rightX = ((end - cx) / fx) * threshold;
        let spanMaxZ = 0;
        let spanSumZ = 0;
        for (let k = start; k <= end; k++) {
          if (columns[k].zM > spanMaxZ) spanMaxZ = columns[k].zM;
          spanSumZ += columns[k].zM;
        }
        spans.push({
          startU: start,
          endU: end,
          pixelSpan,
          widthAtThresholdM: Math.abs(rightX - leftX),
          meanDepthM: spanSumZ / pixelSpan,
          maxDepthM: spanMaxZ,
        });
      }
      start = -1;
    }
  }
  spans.sort((a, b) => b.widthAtThresholdM - a.widthAtThresholdM);

  const sortedZ = [...zVals].sort((a, b) => a - b);
  const medianDepthM = sortedZ[sortedZ.length >> 1] || 0;
  const maxOpenWidthM = spans.length ? spans[0].widthAtThresholdM : 0;
  const openRatioPct = (openColumns / w) * 100;

  return {
    rowY,
    yNorm: rowY / Math.max(1, h - 1),
    width: w,
    height: h,
    hfovDeg,
    clearanceThresholdM: threshold,
    minObstacleM: Number.isFinite(minObstacleM) ? minObstacleM : 0,
    maxDepthM: Number.isFinite(maxDepthM) ? maxDepthM : 0,
    medianDepthM,
    openRatioPct,
    maxOpenWidthM,
    spans,
    columns,
  };
}

// ── Metric Depth-of-Field Bokeh & Stereo Red/Cyan Anaglyph (Wild — executed in worker) ────────────

/**
 * Synthesize optical metric depth-of-field bokeh from an RGBA image + float32 meter map.
 * Uses circle-of-confusion proportional to |1/z - 1/z_focus| (thin-lens optical formula) with
 * radial Poisson-like tap sampling so blur adapts smoothly per pixel off the main thread.
 */
export function synthesizeMetricBokeh(
  srcRgba,
  depthM,
  width,
  height,
  { focusM = 2.0, aperture = 4.0, maxRadiusPx = 9 } = {},
) {
  const { width: w, height: h } = validateImageDimensions(width, height);
  const fM = clamp(Number(focusM) || 2.0, 0.25, MAX_DEPTH_M);
  const invFocus = 1 / fM;
  const ap = clamp(Number(aperture) || 4.0, 0, 12);
  const maxR = clamp(Number(maxRadiusPx) || 9, 1, 14);
  const out = new Uint8ClampedArray(w * h * 4);

  if (ap <= 0.01) {
    out.set(srcRgba.subarray(0, w * h * 4));
    return out;
  }

  // 16-tap concentric disk offsets (2 rings: 6 inner + 10 outer) for smooth circular bokeh
  const taps = [];
  for (let i = 0; i < 6; i++) {
    const a = (i / 6) * Math.PI * 2;
    taps.push([Math.cos(a) * 0.45, Math.sin(a) * 0.45]);
  }
  for (let i = 0; i < 10; i++) {
    const a = (i / 10) * Math.PI * 2 + 0.31;
    taps.push([Math.cos(a), Math.sin(a)]);
  }

  for (let y = 0; y < h; y++) {
    const rowOff = y * w;
    for (let x = 0; x < w; x++) {
      const idx = rowOff + x;
      const z = Math.max(0.2, depthM[idx] || fM);
      const coc = Math.min(1, Math.abs(1 / z - invFocus) * ap * 0.85);
      const radius = coc * maxR;
      const o = idx * 4;

      if (radius < 0.45) {
        out[o] = srcRgba[o];
        out[o + 1] = srcRgba[o + 1];
        out[o + 2] = srcRgba[o + 2];
        out[o + 3] = 255;
        continue;
      }

      let rSum = srcRgba[o];
      let gSum = srcRgba[o + 1];
      let bSum = srcRgba[o + 2];
      let wSum = 1.0;

      for (let t = 0; t < taps.length; t++) {
        const sx = clamp(Math.round(x + taps[t][0] * radius), 0, w - 1);
        const sy = clamp(Math.round(y + taps[t][1] * radius), 0, h - 1);
        const sIdx = sy * w + sx;
        const sz = Math.max(0.2, depthM[sIdx] || fM);
        // Prevent sharp foreground edges from leaking excessively into deep background
        const sCoc = Math.min(1, Math.abs(1 / sz - invFocus) * ap * 0.85);
        const wt = sz < z - 0.35 ? Math.max(0.15, sCoc) : 1.0;
        const so = sIdx * 4;
        rSum += srcRgba[so] * wt;
        gSum += srcRgba[so + 1] * wt;
        bSum += srcRgba[so + 2] * wt;
        wSum += wt;
      }

      const invW = 1 / wSum;
      out[o] = Math.round(rSum * invW);
      out[o + 1] = Math.round(gSum * invW);
      out[o + 2] = Math.round(bSum * invW);
      out[o + 3] = 255;
    }
  }
  return out;
}

/**
 * Synthesize red/cyan 3D stereo anaglyph from an RGBA image + metric depth map (meters).
 * Zero-disparity convergence plane sits at `focusM` meters; closer objects pop out, farther recede.
 */
export function synthesizeStereoAnaglyph(
  srcRgba,
  depthM,
  width,
  height,
  { focusM = 2.0, baselinePx = 12, mode = "dubois" } = {},
) {
  const { width: w, height: h } = validateImageDimensions(width, height);
  const fM = clamp(Number(focusM) || 2.0, 0.25, MAX_DEPTH_M);
  const invFocus = 1 / fM;
  const maxShift = clamp(Number(baselinePx) || 12, 0, 28);
  const out = new Uint8ClampedArray(w * h * 4);

  const sampleRgb = (fx, y) => {
    const x0 = clamp(Math.floor(fx), 0, w - 1);
    const x1 = clamp(x0 + 1, 0, w - 1);
    const frac = clamp(fx - x0, 0, 1);
    const o0 = (y * w + x0) * 4;
    const o1 = (y * w + x1) * 4;
    return [
      srcRgba[o0] + (srcRgba[o1] - srcRgba[o0]) * frac,
      srcRgba[o0 + 1] + (srcRgba[o1 + 1] - srcRgba[o0 + 1]) * frac,
      srcRgba[o0 + 2] + (srcRgba[o1 + 2] - srcRgba[o0 + 2]) * frac,
    ];
  };

  for (let y = 0; y < h; y++) {
    const rowOff = y * w;
    for (let x = 0; x < w; x++) {
      const idx = rowOff + x;
      const z = Math.max(0.25, depthM[idx] || fM);
      // Signed parallax relative to convergence plane focusM
      const rawShift = (1 / z - invFocus) * fM * maxShift * 0.75;
      const shift = clamp(rawShift, -maxShift, maxShift);

      const [lr, lg, lb] = sampleRgb(x - shift * 0.5, y);
      const [rr, rg, rb] = sampleRgb(x + shift * 0.5, y);
      const o = idx * 4;

      if (mode === "classic") {
        out[o] = clamp(Math.round(lr), 0, 255);
        out[o + 1] = clamp(Math.round(rg), 0, 255);
        out[o + 2] = clamp(Math.round(rb), 0, 255);
      } else {
        // Dubois least-squares red/cyan anaglyph matrix (reduces retinal rivalry on colour scenes)
        const r = 0.4561 * lr + 0.500484 * lg + 0.176381 * lb - 0.0434706 * rr - 0.0879388 * rg - 0.00155529 * rb;
        const g = -0.0400822 * lr - 0.0378246 * lg - 0.0157589 * lb + 0.378476 * rr + 0.73364 * rg - 0.0184503 * rb;
        const b = -0.0152161 * lr - 0.0205971 * lg - 0.00546856 * lb - 0.0721527 * rr - 0.112961 * rg + 1.2264 * rb;
        out[o] = clamp(Math.round(r), 0, 255);
        out[o + 1] = clamp(Math.round(g), 0, 255);
        out[o + 2] = clamp(Math.round(b), 0, 255);
      }
      out[o + 3] = 255;
    }
  }
  return out;
}

// ── Multi-model Object Distance Radar (Stage 1 RT-DETRv2 -> Stage 2 GLPN NYUv2) ───────────────────

/**
 * Compute robust per-box metric distances by sampling the inner 60% core of each Stage-1 RT-DETRv2
 * bounding box against the Stage-2 GLPN metric depth map, plus lateral camera-space X_m for radar plotting.
 */
export function computeBoxMetricDistances(
  detections,
  depthM,
  depthW,
  depthH,
  srcW,
  srcH,
  { scoreThreshold = 0.35, hfovDeg = DEFAULT_HFOV_DEG } = {},
) {
  const { width: dw, height: dh } = validateImageDimensions(depthW, depthH);
  const { width: sw, height: sh } = validateImageDimensions(srcW, srcH);
  const sx = dw / sw;
  const sy = dh / sh;
  const fovRad = (clamp(hfovDeg, 25, 110) * Math.PI) / 180;
  const fx = dw / (2 * Math.tan(fovRad / 2));
  const cx = dw * 0.5;

  const filtered = (detections || []).filter((d) => Number(d?.score) >= scoreThreshold);
  const items = [];

  for (let i = 0; i < filtered.length; i++) {
    const d = filtered[i];
    const b = d.box || {};
    const x0 = clamp(Math.floor(Number(b.xmin) * sx), 0, dw - 1);
    const y0 = clamp(Math.floor(Number(b.ymin) * sy), 0, dh - 1);
    const x1 = clamp(Math.ceil(Number(b.xmax) * sx), x0 + 1, dw);
    const y1 = clamp(Math.ceil(Number(b.ymax) * sy), y0 + 1, dh);

    // Sample inner 60% core of box to avoid background spillover at corners
    const bw = x1 - x0;
    const bh = y1 - y0;
    const padX = Math.floor(bw * 0.2);
    const padY = Math.floor(bh * 0.2);
    const ix0 = x0 + padX;
    const ix1 = Math.max(ix0 + 1, x1 - padX);
    const iy0 = y0 + padY;
    const iy1 = Math.max(iy0 + 1, y1 - padY);

    const vals = [];
    const stride = Math.max(1, Math.floor(Math.sqrt(((ix1 - ix0) * (iy1 - iy0)) / 400)));
    for (let y = iy0; y < iy1; y += stride) {
      for (let x = ix0; x < ix1; x += stride) {
        const v = depthM[y * dw + x];
        if (Number.isFinite(v)) vals.push(v);
      }
    }
    if (vals.length === 0) continue;
    vals.sort((a, bVal) => a - bVal);
    const q = (p) => vals[Math.min(vals.length - 1, Math.max(0, Math.floor(p * (vals.length - 1))))];
    const medianM = q(0.5);
    const centerU = (x0 + x1) * 0.5;
    const lateralXM = ((centerU - cx) / fx) * medianM;
    const approxWidthM = (bw / fx) * medianM;

    items.push({
      id: i + 1,
      label: String(d.label || "object"),
      score: Number(d.score),
      box: {
        xmin: Number(b.xmin),
        ymin: Number(b.ymin),
        xmax: Number(b.xmax),
        ymax: Number(b.ymax),
      },
      medianM,
      p25M: q(0.25),
      p75M: q(0.75),
      minM: vals[0],
      maxM: vals[vals.length - 1],
      lateralXM,
      approxWidthM,
      zone: classifyDepthZone(medianM),
      samples: vals.length,
    });
  }

  items.sort((a, b) => a.medianM - b.medianM || b.score - a.score);
  return items;
}

// ── Formula-safe RFC 4180 CSV export (OWASP CSV Injection mitigation) ─────────────────────────────

export function escapeCsvCell(value) {
  let s = String(value ?? "");
  // Prefix leading formula trigger characters (=, +, -, @, tab, CR) with a single quote
  // while keeping signed numeric values (like -1.25) unprefixed when strictly numeric.
  const isStrictNumber = /^-?\d+(?:\.\d+)?$/.test(s.trim());
  if (!isStrictNumber && /^[\t\r=+\-@]/.test(s)) {
    s = `'${s}`;
  }
  if (/[",\r\n]/.test(s)) {
    return `"${s.replace(/"/g, '""')}"`;
  }
  return s;
}

export function formatScanlineCsv(profile, sceneName = "scene") {
  const header = ["scene", "row_y", "column_u", "lateral_x_m", "depth_z_m", "passable_clearance"];
  const rows = [header.join(",")];
  for (const c of profile.columns || []) {
    rows.push([
      escapeCsvCell(sceneName),
      escapeCsvCell(profile.rowY),
      escapeCsvCell(c.u),
      escapeCsvCell(c.xM.toFixed(4)),
      escapeCsvCell(c.zM.toFixed(4)),
      escapeCsvCell(c.passable ? "yes" : "no"),
    ].join(","));
  }
  return rows.join("\r\n") + "\r\n";
}

export function formatRadarCsv(items, sceneName = "scene") {
  const header = [
    "scene",
    "rank",
    "label",
    "confidence_pct",
    "median_depth_m",
    "p25_m",
    "p75_m",
    "lateral_x_m",
    "approx_width_m",
    "zone",
    "xmin",
    "ymin",
    "xmax",
    "ymax",
  ];
  const rows = [header.join(",")];
  items.forEach((it, idx) => {
    rows.push([
      escapeCsvCell(sceneName),
      escapeCsvCell(idx + 1),
      escapeCsvCell(it.label),
      escapeCsvCell((it.score * 100).toFixed(1)),
      escapeCsvCell(it.medianM.toFixed(3)),
      escapeCsvCell(it.p25M.toFixed(3)),
      escapeCsvCell(it.p75M.toFixed(3)),
      escapeCsvCell(it.lateralXM.toFixed(3)),
      escapeCsvCell(it.approxWidthM.toFixed(3)),
      escapeCsvCell(it.zone),
      escapeCsvCell(Math.round(it.box.xmin)),
      escapeCsvCell(Math.round(it.box.ymin)),
      escapeCsvCell(Math.round(it.box.xmax)),
      escapeCsvCell(Math.round(it.box.ymax)),
    ].join(","));
  });
  return rows.join("\r\n") + "\r\n";
}
