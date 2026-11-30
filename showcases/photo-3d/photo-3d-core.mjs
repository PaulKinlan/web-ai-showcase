// Pure, DOM-free math + serialization helpers for /showcases/photo-3d/ ("Photo 3D Studio").
//
// Everything here is deterministic and runs identically in the browser and in Node unit tests:
//   • preset manifest (rights-verified media/assets/ photos already tracked in image-provenance/ledger.json)
//   • fitted-rect / client → image coordinate mapping
//   • Depth Anything V3 aspect-preserving 14-px patch grid
//   • percentile statistics, bilinear field resampling, inverse-depth (disparity) normalisation
//   • RGBD point-cloud unprojection with DA3 intrinsics, confidence pruning, relief scaling + cutout pop
//   • a software z-buffered perspective point-cloud splatter (works on SwiftShader + real GPUs alike)
//   • depth-displaced parallax warping (fixed-point backward warp) + layered cutout pop-out compositor
//   • Turbo / Viridis colormaps, separable box blur, cutout RGBA builder, mask bounds
//   • standard ASCII + binary little-endian PLY serializers and a 8/16-bit grayscale PNG encoder
//   • bookmarkable #hash camera-rig state (parse / format with clamping) + export snapshot stamps

// ── Model constants (exact audited workers in /models/) ─────────────────────────────────────────

export const DA3_MODEL_ID = "onnx-community/depth-anything-v3-small";
export const DA3_SIZE_MB = 105.3;
export const DA3_LICENSE = "Apache-2.0";
export const DA3_PATCH = 14;
export const DA3_FAST_RES = 280;
export const DA3_DETAIL_RES = 392;

export const EDGETAM_MODEL_ID = "onnx-community/EdgeTAM-ONNX";
export const EDGETAM_WASM_MB = 31.08;
export const EDGETAM_WEBGPU_MB = 20.59;
export const EDGETAM_LICENSE = "Apache-2.0";

export const WORK_MAX_SIDE = 1024;
export const RENDER_MAX_SIDE = 640;

export const VIEW_MODES = Object.freeze([
  Object.freeze({
    id: "parallax",
    label: "3D Parallax",
    hint: "Depth-displaced perspective shift",
  }),
  Object.freeze({ id: "cloud", label: "Point Cloud", hint: "Orbit an RGBD point cloud" }),
  Object.freeze({ id: "depth", label: "Depth Map", hint: "Turbo / Viridis depth + confidence" }),
  Object.freeze({ id: "cutout", label: "Cutout Pop-Out", hint: "EdgeTAM subject floats in 3D" }),
]);
export const VIEW_MODE_IDS = Object.freeze(VIEW_MODES.map((m) => m.id));

export const PALETTES = Object.freeze(["turbo", "viridis"]);

// Curated rights-verified photos: identical files + attributions to the audited Depth Anything V3 page
// (models/depth-anything-v3-small/da3-core.mjs IMAGE_PRESETS), all present in image-provenance/ledger.json.
// `subject` is the default EdgeTAM foreground click (normalised 0..1) for the 1-click cutout.
export const PRESETS = Object.freeze([
  Object.freeze({
    id: "obj-cat",
    label: "Domestic Cat",
    path: "media/assets/obj-cat.jpg",
    thumb: "media/assets/obj-cat.webp",
    width: 1200,
    height: 1600,
    alt: "A black-and-white domestic cat sitting on a sofa",
    attribution:
      "Smirkybec — Female cat sitting down on sofa.jpg — via Wikimedia Commons — CC BY-SA 4.0",
    subject: Object.freeze({ x: 0.5, y: 0.5 }),
  }),
  Object.freeze({
    id: "dog-outdoor",
    label: "Dog Outdoors",
    path: "media/assets/dog-outdoor.jpg",
    thumb: "media/assets/dog-outdoor.webp",
    width: 1275,
    height: 978,
    alt: "Portrait of a dog standing on the grass with a wire fence in the background",
    attribution:
      "Collins, Tudor Washington, 1898-1970, photographer — Portrait of a dog standing on the grass (AM 76499-1).jpg — via Wikimedia Commons — CC BY 4.0",
    subject: Object.freeze({ x: 0.5, y: 0.56 }),
  }),
  Object.freeze({
    id: "city-street",
    label: "Evora Street",
    path: "media/assets/city-street.jpg",
    thumb: "media/assets/city-street.webp",
    width: 1063,
    height: 1600,
    alt: "Evora narrow historic pedestrian street receding into architectural depth",
    attribution:
      "Ken & Nyetta — Evora Street Scene - Apr 2011.jpg — via Wikimedia Commons — CC BY 2.0",
    subject: Object.freeze({ x: 0.5, y: 0.62 }),
  }),
  Object.freeze({
    id: "obj-room",
    label: "Bedroom Interior",
    path: "media/assets/obj-room.jpg",
    thumb: "media/assets/obj-room.webp",
    width: 1280,
    height: 854,
    alt: "A furnished bedroom interior",
    attribution:
      "Sgerbic — Winchester Mystery House bedroom with massive headboard.jpg — via Wikimedia Commons — CC BY-SA 4.0",
    subject: Object.freeze({ x: 0.5, y: 0.55 }),
  }),
  Object.freeze({
    id: "bicycle-object",
    label: "Mountain Bike",
    path: "media/assets/bicycle-object.jpg",
    thumb: "media/assets/bicycle-object.webp",
    width: 1600,
    height: 1200,
    alt: "A mountain bike leaning against a wall in the Port of Mainz, Germany",
    attribution:
      "Ingolfson — Mountain Bike In The Snow.jpg — via Wikimedia Commons — Public domain",
    subject: Object.freeze({ x: 0.5, y: 0.55 }),
  }),
  Object.freeze({
    id: "mountain-landscape",
    label: "Pahalgam Valley",
    path: "media/assets/mountain-landscape.jpg",
    thumb: "media/assets/mountain-landscape.webp",
    width: 1600,
    height: 893,
    alt: "View of the Pahalgam Valley",
    attribution: "KennyOMG — Pahalgam Valley.jpg — via Wikimedia Commons — CC BY-SA 3.0",
    subject: Object.freeze({ x: 0.5, y: 0.75 }),
  }),
  Object.freeze({
    id: "fashion-sneaker",
    label: "1916 Sneaker",
    path: "media/assets/fashion-sneaker.jpg",
    thumb: "media/assets/fashion-sneaker.webp",
    width: 960,
    height: 595,
    alt: "A white 1916 Keds Champion women's sneaker photographed as a museum object",
    attribution: "Daderot — Keds Champion sneaker, woman's, 1916 — via Wikimedia Commons — CC0 1.0",
    subject: Object.freeze({ x: 0.5, y: 0.5 }),
  }),
]);

export function getPresetById(id) {
  return PRESETS.find((p) => p.id === id) || null;
}

// ── Small numeric helpers ───────────────────────────────────────────────────────────────────────

export function clamp(value, min, max, fallback = min) {
  const n = Number(value);
  if (!Number.isFinite(n)) return fallback;
  return n < min ? min : n > max ? max : n;
}

export function validateImageDimensions(width, height) {
  const w = Number(width);
  const h = Number(height);
  if (!Number.isFinite(w) || !Number.isFinite(h) || w < 1 || h < 1) {
    throw new Error(
      `Invalid image dimensions (${width}×${height}); expected a positive non-zero size.`,
    );
  }
  return { width: Math.round(w), height: Math.round(h) };
}

/** Scale (w, h) down so the long side is at most maxSide (never upscales). */
export function computeBoundedSize(width, height, maxSide) {
  const { width: w, height: h } = validateImageDimensions(width, height);
  const scale = Math.min(1, maxSide / Math.max(w, h));
  return {
    width: Math.max(1, Math.round(w * scale)),
    height: Math.max(1, Math.round(h * scale)),
    scale,
  };
}

/** Aspect-preserving Depth Anything V3 input grid: both sides exact multiples of 14 in [140, 518]. */
export function computeDa3Grid(width, height, base = DA3_FAST_RES) {
  const { width: w, height: h } = validateImageDimensions(width, height);
  const snap = (v) => {
    const r = Math.round(clamp(v, 140, 518, base) / DA3_PATCH) * DA3_PATCH;
    return Math.max(140, Math.min(518, r));
  };
  const target = snap(base);
  const s = target / Math.max(w, h);
  return { width: snap(w * s), height: snap(h * s) };
}

/** object-fit: contain rectangle of a (srcW × srcH) image inside a (boxW × boxH) box. */
export function computeFittedRect(srcW, srcH, boxW, boxH) {
  const sw = Math.max(1, Number(srcW) || 1);
  const sh = Math.max(1, Number(srcH) || 1);
  const bw = Math.max(0, Number(boxW) || 0);
  const bh = Math.max(0, Number(boxH) || 0);
  const scale = Math.min(bw / sw, bh / sh);
  const width = sw * scale;
  const height = sh * scale;
  return { x: (bw - width) / 2, y: (bh - height) / 2, width, height, scale };
}

/**
 * Map a pointer client coordinate onto normalised image coordinates (0..1) for a canvas whose CSS box is
 * `rect` (getBoundingClientRect) and whose drawn image is letterboxed with object-fit: contain.
 */
export function clientToNormalized(clientX, clientY, rect, srcW, srcH) {
  const fit = computeFittedRect(srcW, srcH, rect.width, rect.height);
  const lx = clientX - rect.left - fit.x;
  const ly = clientY - rect.top - fit.y;
  const x = fit.width > 0 ? lx / fit.width : 0;
  const y = fit.height > 0 ? ly / fit.height : 0;
  return { x, y, inside: x >= 0 && x <= 1 && y >= 0 && y <= 1 };
}

// ── Field statistics + resampling ───────────────────────────────────────────────────────────────

/** Percentiles of the finite values in a field (deterministic stride subsample to ≤ maxSamples). */
export function computePercentiles(values, qs = [0.02, 0.5, 0.98], maxSamples = 40000) {
  const n = values?.length || 0;
  const stride = Math.max(1, Math.floor(n / maxSamples));
  const sample = [];
  for (let i = 0; i < n; i += stride) {
    const v = values[i];
    if (Number.isFinite(v)) sample.push(v);
  }
  if (!sample.length) return qs.map(() => 0);
  sample.sort((a, b) => a - b);
  return qs.map((q) => {
    const idx = clamp(q, 0, 1) * (sample.length - 1);
    const lo = Math.floor(idx);
    const hi = Math.min(sample.length - 1, lo + 1);
    const t = idx - lo;
    return sample[lo] * (1 - t) + sample[hi] * t;
  });
}

/** Bilinear resample of a scalar field (pixel-centre aligned). */
export function resampleFieldBilinear(field, sw, sh, tw, th) {
  const out = new Float32Array(tw * th);
  const sx = sw / tw;
  const sy = sh / th;
  for (let y = 0; y < th; y++) {
    const fy = Math.min(sh - 1, Math.max(0, (y + 0.5) * sy - 0.5));
    const y0 = Math.floor(fy);
    const y1 = Math.min(sh - 1, y0 + 1);
    const ty = fy - y0;
    for (let x = 0; x < tw; x++) {
      const fx = Math.min(sw - 1, Math.max(0, (x + 0.5) * sx - 0.5));
      const x0 = Math.floor(fx);
      const x1 = Math.min(sw - 1, x0 + 1);
      const tx = fx - x0;
      const a = field[y0 * sw + x0];
      const b = field[y0 * sw + x1];
      const c = field[y1 * sw + x0];
      const d = field[y1 * sw + x1];
      out[y * tw + x] = (a * (1 - tx) + b * tx) * (1 - ty) + (c * (1 - tx) + d * tx) * ty;
    }
  }
  return out;
}

/** Nearest-neighbour resample of a binary/uint8 mask plane. */
export function resampleMaskNearest(mask, sw, sh, tw, th) {
  const out = new Uint8Array(tw * th);
  for (let y = 0; y < th; y++) {
    const syi = Math.min(sh - 1, Math.floor(((y + 0.5) * sh) / th));
    for (let x = 0; x < tw; x++) {
      const sxi = Math.min(sw - 1, Math.floor(((x + 0.5) * sw) / tw));
      out[y * tw + x] = mask[syi * sw + sxi] ? 1 : 0;
    }
  }
  return out;
}

/**
 * Convert DA3 predicted depth (larger = farther) to normalised inverse depth / "nearness" in [0, 1]
 * (1 = nearest), robustly clipped at the p02/p98 depth percentiles.
 */
export function depthToNearness(depth, { lo = null, hi = null } = {}) {
  let dLo = lo;
  let dHi = hi;
  if (dLo == null || dHi == null) {
    const [p02, p98] = computePercentiles(depth, [0.02, 0.98]);
    dLo = dLo ?? p02;
    dHi = dHi ?? p98;
  }
  const eps = 1e-6;
  const invNear = 1 / Math.max(eps, dLo);
  const invFar = 1 / Math.max(eps, dHi);
  const span = Math.max(eps, invNear - invFar);
  const out = new Float32Array(depth.length);
  for (let i = 0; i < depth.length; i++) {
    const d = depth[i];
    if (!Number.isFinite(d) || d <= 0) {
      out[i] = 0;
      continue;
    }
    const t = (1 / Math.max(eps, d) - invFar) / span;
    out[i] = t < 0 ? 0 : t > 1 ? 1 : t;
  }
  return out;
}

// ── Colormaps ───────────────────────────────────────────────────────────────────────────────────

function turboAt(t) {
  const r = 0.13572138 +
    t *
      (4.6153926 + t * (-42.66032258 + t * (132.13108234 + t * (-152.94239396 + t * 59.28637943))));
  const g = 0.09140261 +
    t * (2.19418839 + t * (4.84296658 + t * (-14.18503333 + t * (4.27729857 + t * 2.82956604))));
  const b = 0.1066733 +
    t *
      (12.64194608 +
        t * (-60.58204836 + t * (110.36276771 + t * (-89.90310912 + t * 27.34824973))));
  return [r, g, b];
}

function viridisAt(t) {
  const c = [
    [0.2777273272234177, 0.005407344544966578, 0.3340998053353061],
    [0.1050930431085774, 1.404613529898575, 1.384590162594685],
    [-0.3308618287255563, 0.214847559468213, 0.09509516302823659],
    [-4.634230498983486, -5.799100973351585, -19.33244095627987],
    [6.228269936347081, 14.17993336680509, 56.69055260068105],
    [4.776384997670288, -13.74514537774601, -65.35303263337234],
    [-5.435455855934631, 4.645852612178535, 26.3124352495832],
  ];
  const out = [0, 0, 0];
  for (let k = 0; k < 3; k++) {
    let v = c[6][k];
    for (let j = 5; j >= 0; j--) v = c[j][k] + t * v;
    out[k] = v;
  }
  return out;
}

const LUT_CACHE = new Map();
/** 256-entry RGB lookup table (Uint8Array, 768 bytes) for "turbo" or "viridis". */
export function getColormapLut(name = "turbo") {
  const key = name === "viridis" ? "viridis" : "turbo";
  if (LUT_CACHE.has(key)) return LUT_CACHE.get(key);
  const fn = key === "viridis" ? viridisAt : turboAt;
  const lut = new Uint8Array(256 * 3);
  for (let i = 0; i < 256; i++) {
    const [r, g, b] = fn(i / 255);
    lut[i * 3] = Math.round(clamp(r, 0, 1) * 255);
    lut[i * 3 + 1] = Math.round(clamp(g, 0, 1) * 255);
    lut[i * 3 + 2] = Math.round(clamp(b, 0, 1) * 255);
  }
  LUT_CACHE.set(key, lut);
  return lut;
}

/**
 * Colourise a nearness field (0..1, 1 = near) into RGBA, optionally blending a confidence heat layer
 * (normalised confidence 0..1 in the complementary palette) with weight `overlay` (0..1).
 */
export function colorizeDepthView(
  { nearness, confidence = null, width, height, palette = "turbo", overlay = 0, out = null },
) {
  const n = width * height;
  const dst = out || new Uint8ClampedArray(n * 4);
  const lut = getColormapLut(palette);
  const confLut = getColormapLut(palette === "viridis" ? "turbo" : "viridis");
  const a = clamp(overlay, 0, 1, 0);
  for (let i = 0; i < n; i++) {
    const di = Math.round(clamp(nearness[i], 0, 1, 0) * 255) * 3;
    let r = lut[di];
    let g = lut[di + 1];
    let b = lut[di + 2];
    if (confidence && a > 0) {
      const ci = Math.round(clamp(confidence[i], 0, 1, 0) * 255) * 3;
      r = r * (1 - a) + confLut[ci] * a;
      g = g * (1 - a) + confLut[ci + 1] * a;
      b = b * (1 - a) + confLut[ci + 2] * a;
    }
    const o = i * 4;
    dst[o] = r;
    dst[o + 1] = g;
    dst[o + 2] = b;
    dst[o + 3] = 255;
  }
  return dst;
}

/** Normalise a raw confidence field to 0..1 using its p02/p98 percentiles. */
export function normalizeField(field, { lo = null, hi = null } = {}) {
  let a = lo;
  let b = hi;
  if (a == null || b == null) {
    const [p02, p98] = computePercentiles(field, [0.02, 0.98]);
    a = a ?? p02;
    b = b ?? p98;
  }
  const span = Math.max(1e-9, b - a);
  const out = new Float32Array(field.length);
  for (let i = 0; i < field.length; i++) {
    const v = (field[i] - a) / span;
    out[i] = Number.isFinite(v) ? (v < 0 ? 0 : v > 1 ? 1 : v) : 0;
  }
  return out;
}

// ── Intrinsics ──────────────────────────────────────────────────────────────────────────────────

/**
 * Read fx, fy, cx, cy from DA3's row-major 3x3 intrinsics (at the model input resolution). Falls back to
 * a 60° horizontal-FoV pinhole when the matrix is missing or degenerate.
 */
export function readIntrinsics(K9, width, height) {
  const fallbackF = (0.5 * width) / Math.tan((30 * Math.PI) / 180);
  const fx = Number(K9?.[0]);
  const fy = Number(K9?.[4]);
  const cx = Number(K9?.[2]);
  const cy = Number(K9?.[5]);
  const valid = [fx, fy, cx, cy].every(Number.isFinite) && fx > 1e-3 && fy > 1e-3;
  const out = valid
    ? { fx, fy, cx, cy, fromModel: true }
    : { fx: fallbackF, fy: fallbackF, cx: width / 2, cy: height / 2, fromModel: false };
  out.hfovDeg = (2 * Math.atan(width / (2 * out.fx)) * 180) / Math.PI;
  out.vfovDeg = (2 * Math.atan(height / (2 * out.fy)) * 180) / Math.PI;
  out.focal35mm = (36 * out.fx) / width;
  return out;
}

// ── RGBD point cloud ────────────────────────────────────────────────────────────────────────────

/**
 * Unproject a DA3 depth grid into a coloured point cloud in camera space (x right, y down, z forward).
 *
 * - step:      sample every Nth pixel (point density control)
 * - confCut:   prune the lowest `confCut` fraction (0..0.95) of DA3 confidence values
 * - farClip:   drop points beyond this depth percentile (sky / background spill), 0.5..1
 * - relief:    exaggerate (or flatten) depth around the median (identity view still reproduces the photo)
 * - mask:      optional EdgeTAM foreground plane at (maskWidth × maskHeight); masked points are pulled
 *              forward by `pop`, unmasked points pushed back + dimmed when `isolate` is set
 */
export function buildPointCloud({
  depth,
  confidence = null,
  rgba,
  width,
  height,
  intrinsics = null,
  step = 2,
  confCut = 0,
  farClip = 0.98,
  relief = 1,
  mask = null,
  maskWidth = 0,
  maskHeight = 0,
  pop = 0,
  isolate = false,
}) {
  const { width: w, height: h } = validateImageDimensions(width, height);
  if (!depth || depth.length < w * h) {
    throw new Error("Depth field is smaller than width × height.");
  }
  if (!rgba || rgba.length < w * h * 4) {
    throw new Error("RGBA buffer is smaller than width × height × 4.");
  }
  const s = Math.max(1, Math.round(Number(step) || 1));
  const K = readIntrinsics(intrinsics, w, h);
  const [zMedRaw, zFarRaw] = computePercentiles(depth, [0.5, clamp(farClip, 0.5, 1, 0.98)]);
  const zMed = Math.max(1e-4, zMedRaw);
  const zFar = farClip >= 1 ? Infinity : zFarRaw;
  const cut = clamp(confCut, 0, 0.95, 0);
  const confMin = confidence && cut > 0 ? computePercentiles(confidence, [cut])[0] : -Infinity;
  const rel = clamp(relief, 0, 4, 1);
  const popAmt = clamp(pop, 0, 2, 0);
  const useMask = Boolean(mask && maskWidth > 0 && maskHeight > 0);

  const cap = Math.ceil(w / s) * Math.ceil(h / s);
  const positions = new Float32Array(cap * 3);
  const colors = new Uint8Array(cap * 3);
  let count = 0;
  let prunedConf = 0;
  let prunedFar = 0;
  let maskedCount = 0;
  const invFx = 1 / K.fx;
  const invFy = 1 / K.fy;

  for (let y = 0; y < h; y += s) {
    for (let x = 0; x < w; x += s) {
      const i = y * w + x;
      const d = depth[i];
      if (!Number.isFinite(d) || d <= 0) {
        prunedFar++;
        continue;
      }
      if (d > zFar) {
        prunedFar++;
        continue;
      }
      if (confidence && confidence[i] < confMin) {
        prunedConf++;
        continue;
      }
      let z = zMed + (d - zMed) * rel;
      let dim = 1;
      if (useMask) {
        const mx = Math.min(maskWidth - 1, Math.floor(((x + 0.5) * maskWidth) / w));
        const my = Math.min(maskHeight - 1, Math.floor(((y + 0.5) * maskHeight) / h));
        if (mask[my * maskWidth + mx]) {
          z -= popAmt * zMed * 0.35;
          maskedCount++;
        } else if (isolate) {
          z += popAmt * zMed * 0.2;
          dim = 0.42;
        }
      }
      z = Math.max(zMed * 0.05, z);
      const o = count * 3;
      positions[o] = (x + 0.5 - K.cx) * invFx * z;
      positions[o + 1] = (y + 0.5 - K.cy) * invFy * z;
      positions[o + 2] = z;
      const c = i * 4;
      colors[o] = rgba[c] * dim;
      colors[o + 1] = rgba[c + 1] * dim;
      colors[o + 2] = rgba[c + 2] * dim;
      count++;
    }
  }

  return {
    positions: positions.subarray(0, count * 3),
    colors: colors.subarray(0, count * 3),
    count,
    sampled: cap,
    prunedConf,
    prunedFar,
    maskedCount,
    zMed,
    step: s,
    width: w,
    height: h,
    fx: K.fx,
    fy: K.fy,
    cx: K.cx,
    cy: K.cy,
    fromModel: K.fromModel,
  };
}

/** Rotate + perspective-project one camera-space point for the orbit rig. Returns null when clipped. */
export function projectOrbitPoint(px, py, pz, rig) {
  const { zMed, yaw, pitch, zoom, fx, fy, cx, cy } = rig;
  const cyw = Math.cos(yaw);
  const syw = Math.sin(yaw);
  const cp = Math.cos(pitch);
  const sp = Math.sin(pitch);
  const lx = px;
  const ly = py;
  const lz = pz - zMed;
  const x1 = lx * cyw + lz * syw;
  const z1 = -lx * syw + lz * cyw;
  const y2 = ly * cp - z1 * sp;
  const z2 = ly * sp + z1 * cp;
  const zc = z2 + zMed / Math.max(0.05, zoom);
  if (zc <= zMed * 0.02) return null;
  return { u: (fx * x1) / zc + cx, v: (fy * y2) / zc + cy, z: zc };
}

/**
 * Software z-buffered splat renderer: draws `cloud` into `out` ({data, width, height}) from an orbit
 * camera (yaw / pitch in degrees around the median-depth pivot, zoom > 1 = closer). At yaw = pitch = 0
 * and zoom = 1 it reproduces the original photograph.
 */
export function renderPointCloud({
  cloud,
  out,
  yaw = 0,
  pitch = 0,
  zoom = 1,
  pointSize = 1.5,
  background = [0, 0, 0],
  zbuf = null,
}) {
  const W = out.width;
  const H = out.height;
  const data = out.data;
  const n = W * H;
  const zb = zbuf && zbuf.length >= n ? zbuf : new Float32Array(n);
  zb.fill(Infinity, 0, n);
  const [br, bg, bb] = background;
  for (let i = 0; i < n; i++) {
    const o = i * 4;
    data[o] = br;
    data[o + 1] = bg;
    data[o + 2] = bb;
    data[o + 3] = 255;
  }
  if (!cloud || !cloud.count) return { drawn: 0 };
  const sx = W / cloud.width;
  const sy = H / cloud.height;
  const rig = {
    zMed: cloud.zMed,
    yaw: (clamp(yaw, -180, 180, 0) * Math.PI) / 180,
    pitch: (clamp(pitch, -89, 89, 0) * Math.PI) / 180,
    zoom: clamp(zoom, 0.2, 6, 1),
    fx: cloud.fx * sx,
    fy: cloud.fy * sy,
    cx: cloud.cx * sx,
    cy: cloud.cy * sy,
  };
  const base = Math.max(1, cloud.step * Math.max(sx, sy)) * clamp(pointSize, 0.5, 6, 2) * 0.85;
  const near = rig.zMed / rig.zoom;
  const P = cloud.positions;
  const C = cloud.colors;
  let drawn = 0;
  // Inline rotation constants (hot loop).
  const cyw = Math.cos(rig.yaw);
  const syw = Math.sin(rig.yaw);
  const cp = Math.cos(rig.pitch);
  const sp = Math.sin(rig.pitch);
  const zOff = rig.zMed / rig.zoom;
  const zMin = rig.zMed * 0.02;
  for (let k = 0; k < cloud.count; k++) {
    const o = k * 3;
    const lx = P[o];
    const ly = P[o + 1];
    const lz = P[o + 2] - rig.zMed;
    const x1 = lx * cyw + lz * syw;
    const z1 = -lx * syw + lz * cyw;
    const y2 = ly * cp - z1 * sp;
    const zc = ly * sp + z1 * cp + zOff;
    if (zc <= zMin) continue;
    const u = (rig.fx * x1) / zc + rig.cx;
    const v = (rig.fy * y2) / zc + rig.cy;
    const size = Math.min(14, Math.max(1, Math.round((base * near) / zc)));
    const x0 = Math.round(u - size / 2);
    const y0 = Math.round(v - size / 2);
    if (x0 >= W || y0 >= H || x0 + size <= 0 || y0 + size <= 0) continue;
    const r = C[o];
    const g = C[o + 1];
    const b = C[o + 2];
    let hit = false;
    const yEnd = Math.min(H, y0 + size);
    const xEnd = Math.min(W, x0 + size);
    for (let yy = Math.max(0, y0); yy < yEnd; yy++) {
      let idx = yy * W + Math.max(0, x0);
      for (let xx = Math.max(0, x0); xx < xEnd; xx++, idx++) {
        if (zc < zb[idx]) {
          zb[idx] = zc;
          const q = idx * 4;
          data[q] = r;
          data[q + 1] = g;
          data[q + 2] = b;
          hit = true;
        }
      }
    }
    if (hit) drawn++;
  }
  return { drawn };
}

// ── Depth-displaced parallax ────────────────────────────────────────────────────────────────────

/** Orbit yaw/pitch (degrees) → parallax pixel shift per unit nearness for a (width × height) frame. */
export function parallaxShiftFromOrbit(yaw, pitch, width, height, relief = 1) {
  const k = 0.11 * clamp(relief, 0, 4, 1);
  return {
    shiftX: Math.sin((clamp(yaw, -75, 75, 0) * Math.PI) / 180) * width * k,
    shiftY: Math.sin((clamp(pitch, -60, 60, 0) * Math.PI) / 180) * height * k,
  };
}

/**
 * Fixed-point inverse warp: find the source coordinate q such that q + shift·(n(q) − focus) lands on the
 * output pixel p (after zooming around the centre). Used both by the renderer and for click picking.
 */
export function warpSourceCoord(
  x,
  y,
  {
    nearness,
    width,
    height,
    shiftX,
    shiftY,
    focus = 0.4,
    zoom = 1,
    iterations = 3,
    gain = 1,
    bias = 0,
  },
) {
  const cxm = width / 2;
  const cym = height / 2;
  const z = Math.max(0.05, zoom);
  const px = (x + 0.5 - cxm) / z + cxm;
  const py = (y + 0.5 - cym) / z + cym;
  let qx = px;
  let qy = py;
  for (let it = 0; it < iterations; it++) {
    const ix = qx < 0 ? 0 : qx >= width ? width - 1 : qx | 0;
    const iy = qy < 0 ? 0 : qy >= height ? height - 1 : qy | 0;
    const d = nearness[iy * width + ix] * gain + bias - focus;
    qx = px - shiftX * d;
    qy = py - shiftY * d;
  }
  return { x: qx, y: qy };
}

/**
 * Depth-displaced parallax render of `src` (RGBA) into `out` (RGBA, same size). `edge: "clamp"` stretches
 * the border (full photo), `edge: "transparent"` leaves alpha 0 (layer rendering).
 */
export function parallaxWarp({
  src,
  nearness,
  width,
  height,
  out,
  shiftX = 0,
  shiftY = 0,
  focus = 0.4,
  zoom = 1,
  iterations = 3,
  edge = "clamp",
}) {
  const W = width;
  const H = height;
  const dst = out || new Uint8ClampedArray(W * H * 4);
  const cxm = W / 2;
  const cym = H / 2;
  const z = Math.max(0.05, zoom);
  const transparent = edge === "transparent";
  for (let y = 0; y < H; y++) {
    const py = (y + 0.5 - cym) / z + cym;
    for (let x = 0; x < W; x++) {
      const px = (x + 0.5 - cxm) / z + cxm;
      let qx = px;
      let qy = py;
      for (let it = 0; it < iterations; it++) {
        const ix = qx < 0 ? 0 : qx >= W ? W - 1 : qx | 0;
        const iy = qy < 0 ? 0 : qy >= H ? H - 1 : qy | 0;
        const d = nearness[iy * W + ix] - focus;
        qx = px - shiftX * d;
        qy = py - shiftY * d;
      }
      const o = (y * W + x) * 4;
      if (transparent && (qx < 0 || qy < 0 || qx >= W || qy >= H)) {
        dst[o + 3] = 0;
        continue;
      }
      const ix = qx < 0 ? 0 : qx >= W ? W - 1 : qx | 0;
      const iy = qy < 0 ? 0 : qy >= H ? H - 1 : qy | 0;
      const s = (iy * W + ix) * 4;
      dst[o] = src[s];
      dst[o + 1] = src[s + 1];
      dst[o + 2] = src[s + 2];
      dst[o + 3] = src[s + 3];
    }
  }
  return dst;
}

/** Gentle "cinema wobble" camera path (degrees) — a slow Lissajous loop, 0 at t = 0. */
export function cinemaWobble(tSeconds, amplitude = 1) {
  const a = clamp(amplitude, 0, 3, 1);
  const t = Number(tSeconds) || 0;
  return {
    yaw: 9 * a * Math.sin((2 * Math.PI * t) / 7),
    pitch: 4 * a * Math.sin((2 * Math.PI * t) / 3.5),
  };
}

/**
 * Layered 3D foreground cutout pop-out: blurred/dimmed background with damped parallax, a soft drop
 * shadow, then the masked subject with amplified relief floating forward (all in one RGBA `out`).
 */
export function renderCutoutScene({
  src,
  backdrop,
  nearness,
  mask,
  width,
  height,
  out,
  shiftX = 0,
  shiftY = 0,
  focus = 0.4,
  zoom = 1,
  pop = 0.6,
  fgAlpha = null,
}) {
  const W = width;
  const H = height;
  const n = W * H;
  const dst = out || new Uint8ClampedArray(n * 4);
  const p = clamp(pop, 0, 2, 0.6);
  // 1) Background: damped parallax, slightly recessed (zoomed out) so the subject reads as in front.
  parallaxWarp({
    src: backdrop,
    nearness,
    width: W,
    height: H,
    out: dst,
    shiftX: shiftX * 0.55,
    shiftY: shiftY * 0.55,
    focus,
    zoom: zoom * (1 - 0.03 * p),
  });
  // 2) Foreground subject sampling with amplified relief + forward pop.
  const fa = fgAlpha && fgAlpha.length >= n ? fgAlpha : new Uint8Array(n);
  fa.fill(0, 0, n);
  const fgSrcIdx = new Int32Array(n).fill(-1);
  const fgZoom = zoom * (1 + 0.05 * p);
  const gain = 1 + p;
  const bias = 0.35 * p;
  const fsx = shiftX * (1 + p * 0.6);
  const fsy = shiftY * (1 + p * 0.6);
  const cxm = W / 2;
  const cym = H / 2;
  for (let y = 0; y < H; y++) {
    const py = (y + 0.5 - cym) / fgZoom + cym;
    for (let x = 0; x < W; x++) {
      const px = (x + 0.5 - cxm) / fgZoom + cxm;
      let qx = px;
      let qy = py;
      for (let it = 0; it < 3; it++) {
        const ix = qx < 0 ? 0 : qx >= W ? W - 1 : qx | 0;
        const iy = qy < 0 ? 0 : qy >= H ? H - 1 : qy | 0;
        const d = nearness[iy * W + ix] * gain + bias - focus;
        qx = px - fsx * d;
        qy = py - fsy * d;
      }
      if (qx < 0 || qy < 0 || qx >= W || qy >= H) continue;
      const si = (qy | 0) * W + (qx | 0);
      if (mask[si]) {
        fa[y * W + x] = 1;
        fgSrcIdx[y * W + x] = si;
      }
    }
  }
  // 3) Drop shadow offset down-right of the floating subject.
  const sdx = Math.max(2, Math.round(W * 0.012 * (0.5 + p)));
  const sdy = Math.max(2, Math.round(H * 0.016 * (0.5 + p)));
  for (let y = sdy; y < H; y++) {
    for (let x = sdx; x < W; x++) {
      const i = y * W + x;
      if (fa[i]) continue;
      if (fa[(y - sdy) * W + (x - sdx)]) {
        const o = i * 4;
        dst[o] *= 0.5;
        dst[o + 1] *= 0.5;
        dst[o + 2] *= 0.5;
      }
    }
  }
  // 4) Subject on top.
  let fgCount = 0;
  for (let i = 0; i < n; i++) {
    const si = fgSrcIdx[i];
    if (si < 0) continue;
    const o = i * 4;
    const s = si * 4;
    dst[o] = src[s];
    dst[o + 1] = src[s + 1];
    dst[o + 2] = src[s + 2];
    dst[o + 3] = 255;
    fgCount++;
  }
  return { out: dst, fgCount };
}

// ── Image ops ───────────────────────────────────────────────────────────────────────────────────

/** Separable running-sum box blur on RGBA (radius r ≥ 1), returns a new buffer. */
export function boxBlurRgba(rgba, width, height, radius = 4) {
  const r = Math.max(1, Math.round(radius));
  const W = width;
  const H = height;
  const tmp = new Float32Array(W * H * 4);
  const out = new Uint8ClampedArray(W * H * 4);
  const win = 2 * r + 1;
  for (let y = 0; y < H; y++) {
    for (let c = 0; c < 4; c++) {
      let acc = 0;
      for (let k = -r; k <= r; k++) {
        const xx = k < 0 ? 0 : k >= W ? W - 1 : k;
        acc += rgba[(y * W + xx) * 4 + c];
      }
      for (let x = 0; x < W; x++) {
        tmp[(y * W + x) * 4 + c] = acc / win;
        const xOut = x - r < 0 ? 0 : x - r;
        const xIn = x + r + 1 >= W ? W - 1 : x + r + 1;
        acc += rgba[(y * W + xIn) * 4 + c] - rgba[(y * W + xOut) * 4 + c];
      }
    }
  }
  for (let x = 0; x < W; x++) {
    for (let c = 0; c < 4; c++) {
      let acc = 0;
      for (let k = -r; k <= r; k++) {
        const yy = k < 0 ? 0 : k >= H ? H - 1 : k;
        acc += tmp[(yy * W + x) * 4 + c];
      }
      for (let y = 0; y < H; y++) {
        out[(y * W + x) * 4 + c] = acc / win;
        const yOut = y - r < 0 ? 0 : y - r;
        const yIn = y + r + 1 >= H ? H - 1 : y + r + 1;
        acc += tmp[(yIn * W + x) * 4 + c] - tmp[(yOut * W + x) * 4 + c];
      }
    }
  }
  return out;
}

/** Multiply RGB by `factor` (alpha untouched), in place. */
export function dimRgba(rgba, factor = 0.6) {
  const f = clamp(factor, 0, 1, 0.6);
  for (let i = 0; i < rgba.length; i += 4) {
    rgba[i] *= f;
    rgba[i + 1] *= f;
    rgba[i + 2] *= f;
  }
  return rgba;
}

/** Bounding box, area and coverage of a binary mask plane. */
export function computeMaskBounds(mask, width, height) {
  let x0 = width;
  let y0 = height;
  let x1 = -1;
  let y1 = -1;
  let area = 0;
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      if (!mask[y * width + x]) continue;
      area++;
      if (x < x0) x0 = x;
      if (x > x1) x1 = x;
      if (y < y0) y0 = y;
      if (y > y1) y1 = y;
    }
  }
  if (!area) {
    return { empty: true, area: 0, coverage: 0, x0: 0, y0: 0, x1: 0, y1: 0, width: 0, height: 0 };
  }
  return {
    empty: false,
    area,
    coverage: area / (width * height),
    x0,
    y0,
    x1,
    y1,
    width: x1 - x0 + 1,
    height: y1 - y0 + 1,
  };
}

/**
 * Transparent foreground cutout RGBA (alpha = mask · 255), optionally cropped to the mask bounds with
 * `pad` pixels of margin. Returns { rgba, width, height, bounds }.
 */
export function buildCutoutRgba(rgba, mask, width, height, { crop = true, pad = 8 } = {}) {
  const b = computeMaskBounds(mask, width, height);
  if (b.empty) {
    throw new Error("The EdgeTAM mask is empty — click directly on the subject to select it.");
  }
  const x0 = crop ? Math.max(0, b.x0 - pad) : 0;
  const y0 = crop ? Math.max(0, b.y0 - pad) : 0;
  const x1 = crop ? Math.min(width - 1, b.x1 + pad) : width - 1;
  const y1 = crop ? Math.min(height - 1, b.y1 + pad) : height - 1;
  const cw = x1 - x0 + 1;
  const ch = y1 - y0 + 1;
  const out = new Uint8ClampedArray(cw * ch * 4);
  for (let y = 0; y < ch; y++) {
    for (let x = 0; x < cw; x++) {
      const si = (y + y0) * width + (x + x0);
      const o = (y * cw + x) * 4;
      const s = si * 4;
      out[o] = rgba[s];
      out[o + 1] = rgba[s + 1];
      out[o + 2] = rgba[s + 2];
      out[o + 3] = mask[si] ? 255 : 0;
    }
  }
  return { rgba: out, width: cw, height: ch, bounds: b, offsetX: x0, offsetY: y0 };
}

/** Drop alpha: RGBA → packed RGB (Uint8ClampedArray, length w·h·3) for EdgeTAM's RawImage input. */
export function rgbaToRgb(rgba, width, height) {
  const n = width * height;
  const out = new Uint8ClampedArray(n * 3);
  for (let i = 0; i < n; i++) {
    out[i * 3] = rgba[i * 4];
    out[i * 3 + 1] = rgba[i * 4 + 1];
    out[i * 3 + 2] = rgba[i * 4 + 2];
  }
  return out;
}

// ── PLY serializers ─────────────────────────────────────────────────────────────────────────────

/** Camera space (x right, y down, z forward) → OpenGL / Blender-friendly (x right, y up, z toward viewer). */
function toExportAxes(P, o) {
  return [P[o], -P[o + 1], -P[o + 2]];
}

function plyHeader(format, count, comments) {
  const lines = ["ply", `format ${format} 1.0`];
  for (const c of comments) lines.push(`comment ${String(c).replace(/[\r\n]+/g, " ")}`);
  lines.push(
    `element vertex ${count}`,
    "property float x",
    "property float y",
    "property float z",
    "property uchar red",
    "property uchar green",
    "property uchar blue",
    "end_header",
  );
  return `${lines.join("\n")}\n`;
}

function plyComments(cloud, comment) {
  const out = [
    "generated by webai.show Photo 3D Studio (Depth Anything V3 Small, on-device)",
    "axes: x right, y up, z toward viewer (OpenGL); units: DA3 relative depth",
  ];
  if (comment) out.push(comment);
  if (cloud?.fromModel === false) out.push("intrinsics: 60 degree fallback pinhole");
  return out;
}

/** Standard ASCII PLY (x y z red green blue per vertex). */
export function serializePlyAscii(cloud, { comment = "" } = {}) {
  const count = cloud?.count || 0;
  const parts = [plyHeader("ascii", count, plyComments(cloud, comment))];
  const P = cloud?.positions;
  const C = cloud?.colors;
  const rows = [];
  for (let k = 0; k < count; k++) {
    const o = k * 3;
    const [x, y, z] = toExportAxes(P, o);
    rows.push(`${x.toFixed(5)} ${y.toFixed(5)} ${z.toFixed(5)} ${C[o]} ${C[o + 1]} ${C[o + 2]}`);
  }
  parts.push(rows.join("\n"));
  if (rows.length) parts.push("\n");
  return parts.join("");
}

/** Standard binary little-endian PLY (3 × float32 + 3 × uint8 = 15 bytes per vertex). */
export function serializePlyBinary(cloud, { comment = "" } = {}) {
  const count = cloud?.count || 0;
  const header = new TextEncoder().encode(
    plyHeader("binary_little_endian", count, plyComments(cloud, comment)),
  );
  const bytes = new Uint8Array(header.length + count * 15);
  bytes.set(header, 0);
  const view = new DataView(bytes.buffer);
  const P = cloud?.positions;
  const C = cloud?.colors;
  let off = header.length;
  for (let k = 0; k < count; k++) {
    const o = k * 3;
    const [x, y, z] = toExportAxes(P, o);
    view.setFloat32(off, x, true);
    view.setFloat32(off + 4, y, true);
    view.setFloat32(off + 8, z, true);
    bytes[off + 12] = C[o];
    bytes[off + 13] = C[o + 1];
    bytes[off + 14] = C[o + 2];
    off += 15;
  }
  return bytes;
}

/** Parse a PLY header (ASCII or binary) — used to self-verify exports and in tests. */
export function parsePlyHeader(bytes) {
  const u8 = typeof bytes === "string" ? new TextEncoder().encode(bytes) : bytes;
  const marker = new TextEncoder().encode("end_header\n");
  let end = -1;
  for (let i = 0; i + marker.length <= u8.length && i < 65536; i++) {
    let ok = true;
    for (let j = 0; j < marker.length; j++) {
      if (u8[i + j] !== marker[j]) {
        ok = false;
        break;
      }
    }
    if (ok) {
      end = i + marker.length;
      break;
    }
  }
  if (end < 0) throw new Error("PLY header has no end_header line.");
  const text = new TextDecoder().decode(u8.subarray(0, end));
  const lines = text.split("\n").filter(Boolean);
  if (lines[0] !== "ply") throw new Error("Missing PLY magic.");
  const format = (lines.find((l) => l.startsWith("format ")) || "").split(" ")[1] || "";
  const vertexLine = lines.find((l) => l.startsWith("element vertex ")) || "";
  const vertexCount = Number(vertexLine.split(" ")[2]);
  const properties = lines.filter((l) => l.startsWith("property ")).map((l) =>
    l.split(" ").slice(1).join(" ")
  );
  return { format, vertexCount, properties, headerBytes: end };
}

// ── PNG encoder (grayscale 8 / 16-bit, injected zlib deflate) ───────────────────────────────────

let CRC_TABLE = null;
export function crc32(bytes, start = 0, end = bytes.length) {
  if (!CRC_TABLE) {
    CRC_TABLE = new Uint32Array(256);
    for (let n = 0; n < 256; n++) {
      let c = n;
      for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
      CRC_TABLE[n] = c >>> 0;
    }
  }
  let crc = 0xffffffff;
  for (let i = start; i < end; i++) crc = CRC_TABLE[(crc ^ bytes[i]) & 0xff] ^ (crc >>> 8);
  return (crc ^ 0xffffffff) >>> 0;
}

function pngChunk(type, data) {
  const out = new Uint8Array(12 + data.length);
  const view = new DataView(out.buffer);
  view.setUint32(0, data.length);
  for (let i = 0; i < 4; i++) out[4 + i] = type.charCodeAt(i);
  out.set(data, 8);
  view.setUint32(8 + data.length, crc32(out, 4, 8 + data.length));
  return out;
}

/** Quantise a nearness field (0..1) to Uint16 (65535 = nearest) or Uint8 (255 = nearest). */
export function quantizeNearness(nearness, bitDepth = 16) {
  const max = bitDepth === 8 ? 255 : 65535;
  const out = bitDepth === 8 ? new Uint8Array(nearness.length) : new Uint16Array(nearness.length);
  for (let i = 0; i < nearness.length; i++) out[i] = Math.round(clamp(nearness[i], 0, 1, 0) * max);
  return out;
}

/**
 * Encode a grayscale PNG. `deflate(bytes) → Uint8Array | Promise<Uint8Array>` must produce a zlib stream
 * (browser: CompressionStream("deflate"); Node: zlib.deflateSync). `text` adds tEXt key/value chunks.
 */
export async function encodePngGray({ values, width, height, bitDepth = 16, deflate, text = {} }) {
  const { width: w, height: h } = validateImageDimensions(width, height);
  if (bitDepth !== 8 && bitDepth !== 16) throw new Error("PNG bit depth must be 8 or 16.");
  if (!values || values.length < w * h) {
    throw new Error("PNG sample buffer is smaller than width × height.");
  }
  if (typeof deflate !== "function") throw new Error("A zlib deflate function is required.");
  const bpp = bitDepth / 8;
  const stride = w * bpp + 1;
  const raw = new Uint8Array(stride * h);
  for (let y = 0; y < h; y++) {
    const row = y * stride;
    raw[row] = 0; // filter: None
    for (let x = 0; x < w; x++) {
      const v = values[y * w + x];
      if (bitDepth === 16) {
        raw[row + 1 + x * 2] = (v >> 8) & 0xff;
        raw[row + 2 + x * 2] = v & 0xff;
      } else {
        raw[row + 1 + x] = v & 0xff;
      }
    }
  }
  const ihdr = new Uint8Array(13);
  const iv = new DataView(ihdr.buffer);
  iv.setUint32(0, w);
  iv.setUint32(4, h);
  ihdr[8] = bitDepth;
  ihdr[9] = 0; // grayscale
  ihdr[10] = 0;
  ihdr[11] = 0;
  ihdr[12] = 0;
  const idat = await deflate(raw);
  const chunks = [
    Uint8Array.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]),
    pngChunk("IHDR", ihdr),
  ];
  for (const [k, v] of Object.entries(text)) {
    const kv = `${String(k).slice(0, 79)}\u0000${String(v)}`;
    const bytes = new Uint8Array(kv.length);
    for (let i = 0; i < kv.length; i++) bytes[i] = kv.charCodeAt(i) & 0xff;
    chunks.push(pngChunk("tEXt", bytes));
  }
  chunks.push(
    pngChunk("IDAT", idat instanceof Uint8Array ? idat : new Uint8Array(idat)),
    pngChunk("IEND", new Uint8Array(0)),
  );
  const total = chunks.reduce((a, c) => a + c.length, 0);
  const png = new Uint8Array(total);
  let off = 0;
  for (const c of chunks) {
    png.set(c, off);
    off += c.length;
  }
  return png;
}

// ── Bookmarkable #hash camera rig ───────────────────────────────────────────────────────────────

export const DEFAULT_VIEW_STATE = Object.freeze({
  mode: "parallax",
  preset: "obj-cat",
  yaw: 0,
  pitch: 0,
  zoom: 1,
  relief: 1,
  focus: 0.4,
  dof: 0,
  density: 2,
  conf: 10,
  size: 2,
  wobble: true,
  palette: "turbo",
  overlay: 0,
  pop: 0.6,
  res: DA3_FAST_RES,
});

const HASH_NUMERIC = Object.freeze({
  yaw: [-75, 75, 1],
  pitch: [-60, 60, 1],
  zoom: [0.5, 3, 100],
  relief: [0, 3, 100],
  focus: [0, 1, 100],
  dof: [0, 1, 100],
  density: [1, 6, 1],
  conf: [0, 90, 1],
  size: [0.5, 4, 10],
  overlay: [0, 100, 1],
  pop: [0, 1.5, 100],
});

/** Parse a location.hash into a clamped view state (unknown keys / invalid values fall back to defaults). */
export function parseHashState(hash) {
  const state = { ...DEFAULT_VIEW_STATE };
  const raw = String(hash || "").replace(/^#/, "");
  if (!raw) return state;
  const params = new URLSearchParams(raw);
  const mode = params.get("mode");
  if (mode && VIEW_MODE_IDS.includes(mode)) state.mode = mode;
  const preset = params.get("preset");
  if (preset && getPresetById(preset)) state.preset = preset;
  for (const [key, [min, max, prec]] of Object.entries(HASH_NUMERIC)) {
    if (!params.has(key)) continue;
    const v = Number(params.get(key));
    if (!Number.isFinite(v)) continue;
    state[key] = Math.round(clamp(v, min, max, DEFAULT_VIEW_STATE[key]) * prec) / prec;
  }
  if (params.has("wobble")) state.wobble = params.get("wobble") !== "0";
  const pal = params.get("palette");
  if (pal && PALETTES.includes(pal)) state.palette = pal;
  const res = Number(params.get("res"));
  if (res === DA3_FAST_RES || res === DA3_DETAIL_RES) state.res = res;
  return state;
}

/** Serialise a view state to a compact "#…" hash (mode + preset always, other keys only when non-default). */
export function formatHashState(state) {
  const s = { ...DEFAULT_VIEW_STATE, ...(state || {}) };
  const params = new URLSearchParams();
  params.set("mode", VIEW_MODE_IDS.includes(s.mode) ? s.mode : DEFAULT_VIEW_STATE.mode);
  if (s.preset && getPresetById(s.preset)) params.set("preset", s.preset);
  for (const [key, [min, max, prec]] of Object.entries(HASH_NUMERIC)) {
    const v = Math.round(clamp(s[key], min, max, DEFAULT_VIEW_STATE[key]) * prec) / prec;
    if (v !== DEFAULT_VIEW_STATE[key]) params.set(key, String(v));
  }
  if (!s.wobble) params.set("wobble", "0");
  if (s.palette !== DEFAULT_VIEW_STATE.palette && PALETTES.includes(s.palette)) {
    params.set("palette", s.palette);
  }
  if (s.res === DA3_DETAIL_RES) params.set("res", String(DA3_DETAIL_RES));
  return `#${params.toString()}`;
}

// ── Export snapshot stamps ──────────────────────────────────────────────────────────────────────

/** Freeze the versions an export was started from so a late encode can't ship mismatched data. */
export function captureExportSnapshot(state) {
  return Object.freeze({
    sourceVersion: state?.sourceVersion ?? 0,
    depthVersion: state?.depthVersion ?? 0,
    maskVersion: state?.maskVersion ?? 0,
  });
}

export function isSnapshotCurrent(snapshot, state) {
  return Boolean(
    snapshot &&
      state &&
      snapshot.sourceVersion === (state.sourceVersion ?? 0) &&
      snapshot.depthVersion === (state.depthVersion ?? 0) &&
      snapshot.maskVersion === (state.maskVersion ?? 0),
  );
}

export function formatBytes(n) {
  const v = Number(n) || 0;
  if (v < 1024) return `${v} B`;
  if (v < 1024 * 1024) return `${(v / 1024).toFixed(1)} KB`;
  return `${(v / (1024 * 1024)).toFixed(2)} MB`;
}

/** Safe export filename stem from a source label. */
export function exportStem(label) {
  const s = String(label || "photo")
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "")
    .slice(0, 40);
  return `photo-3d-${s || "photo"}`;
}

/** Cache key for buildPointCloud: distinguishes "cutout" (isolate: true) from "cloud" (isolate: false). */
export function cloudCacheKey({
  depthVersion = 0,
  maskVersion = 0,
  density = 2,
  conf = 10,
  relief = 1,
  pop = 0.6,
  mode = "cloud",
} = {}) {
  return [depthVersion, maskVersion, density, conf, relief, pop, mode === "cutout" ? "iso" : ""]
    .join("|");
}

/**
 * Deterministic focal-plane depth-of-field blend: keeps pixels near `focus` sharp and smoothly blends
 * foreground/background planes toward a pre-blurred optical buffer as `|nearness - focus|` grows.
 */
export function applyFocusPlaneDof({
  sharp,
  blurred,
  nearness,
  width,
  height,
  focus = 0.4,
  strength = 0,
  deadzone = 0.08,
  out,
}) {
  const n = width * height;
  const dst = out || new Uint8ClampedArray(n * 4);
  const s = clamp(strength, 0, 1, 0);
  if (s <= 0.001 || !blurred || !nearness) {
    dst.set(sharp);
    return dst;
  }
  const f = clamp(focus, 0, 1, 0.4);
  const dz = clamp(deadzone, 0, 0.4, 0.08);
  const invSpan = 1 / Math.max(0.05, 0.42 - dz);
  for (let i = 0; i < n; i++) {
    const dist = Math.abs(nearness[i] - f) - dz;
    const coc = dist <= 0 ? 0 : Math.min(1, dist * invSpan) * s;
    const o = i * 4;
    if (coc <= 0) {
      dst[o] = sharp[o];
      dst[o + 1] = sharp[o + 1];
      dst[o + 2] = sharp[o + 2];
      dst[o + 3] = sharp[o + 3];
    } else {
      const keep = 1 - coc;
      dst[o] = Math.round(sharp[o] * keep + blurred[o] * coc);
      dst[o + 1] = Math.round(sharp[o + 1] * keep + blurred[o + 1] * coc);
      dst[o + 2] = Math.round(sharp[o + 2] * keep + blurred[o + 2] * coc);
      dst[o + 3] = sharp[o + 3];
    }
  }
  return dst;
}
