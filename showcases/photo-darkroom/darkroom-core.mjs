// Pure, browser-free computational darkroom core for /showcases/photo-darkroom/
// ("Photo Darkroom & Restoration Lab").
//
// Zero DOM access, zero network calls, zero raw hex literals, and zero runtime pins —
// every function here is directly unit-tested in Node (test/photo-darkroom.test.mjs)
// and imported cleanly by darkroom.js in the browser.

export const IAT_MODEL_ID = "Pezhgorski/IAT-ONNX";
export const DEHAZE_MODEL_ID = "Vive-k-kumar/micro-dehaze-net";
export const UVDOC_MODEL_ID = "PaddlePaddle/UVDoc_onnx";
export const ESRGAN_MODEL_ID = "SceneWorks/real-esrgan-onnx";

export const FAST_PACK_SIZE_MB = 5;
export const ALL_STAGES_SIZE_MB = 102;
export const MAX_WORKING_SIDE = 768;

export const STAGE_IDS = Object.freeze(["iat", "dehaze", "uvdoc", "esrgan"]);

export const RESTORATION_STAGES = Object.freeze([
  Object.freeze({
    id: "iat",
    order: 1,
    shortLabel: "Low-Light",
    title: "Stage 1 · Low-Light Rescue",
    modelName: "IAT LOL-v1",
    modelId: "Pezhgorski/IAT-ONNX",
    runtime: "onnxruntime-web",
    dtype: "fp32",
    sizeMB: 1,
    license: "Apache-2.0",
    pack: "fast",
    modelRoute: "../../models/iat-low-light-enhancement/",
    summary:
      "Illumination Adaptive Transformer lifts underexposed night and indoor shadows while preserving contrast.",
    defaultEnabled: true,
    defaultBlend: 100,
    maxSide: 512,
  }),
  Object.freeze({
    id: "dehaze",
    order: 2,
    shortLabel: "Dehaze",
    title: "Stage 2 · Haze & Glare Strip",
    modelName: "MicroDehazeNet",
    modelId: "Vive-k-kumar/micro-dehaze-net",
    runtime: "onnxruntime-web",
    dtype: "fp32",
    sizeMB: 4,
    license: "MIT",
    pack: "fast",
    modelRoute: "../../models/microdehaze-image-dehazing/",
    summary: "996K-param U-Net estimates atmospheric scattering and strips fog, veil, and glare.",
    defaultEnabled: true,
    defaultBlend: 100,
    maxSide: 512,
  }),
  Object.freeze({
    id: "uvdoc",
    order: 3,
    shortLabel: "Dewarp",
    title: "Stage 3 · Document Dewarp",
    modelName: "UVDoc",
    modelId: "PaddlePaddle/UVDoc_onnx",
    runtime: "onnxruntime-web",
    dtype: "fp32",
    sizeMB: 30,
    license: "Apache-2.0",
    pack: "pro",
    modelRoute: "../../models/uvdoc-document-dewarping/",
    summary:
      "Geometric page-rectification network flattens curved book pages, receipts, whiteboards, and posters.",
    defaultEnabled: false,
    defaultBlend: 100,
    maxSide: 512,
  }),
  Object.freeze({
    id: "esrgan",
    order: 4,
    shortLabel: "4× Upscale",
    title: "Stage 4 · 4× Super-Resolution",
    modelName: "Real-ESRGAN x4plus",
    modelId: "SceneWorks/real-esrgan-onnx",
    runtime: "onnxruntime-web",
    dtype: "fp32",
    sizeMB: 67,
    license: "BSD-3-Clause",
    pack: "pro",
    modelRoute: "../../models/real-esrgan-super-resolution/",
    summary:
      "RRDBNet blind super-resolution synthesizes crisp 4× edges and fine texture on bounded-RAM tiles.",
    defaultEnabled: false,
    defaultBlend: 100,
    maxIn: 192,
  }),
]);

export const STAGE_BY_ID = Object.freeze(
  Object.fromEntries(RESTORATION_STAGES.map((s) => [s.id, s])),
);

export const INSPECT_LAYERS = Object.freeze([
  Object.freeze({ id: "restored", label: "Restored Split" }),
  Object.freeze({ id: "iat-gain", label: "IAT Gain Map" }),
  Object.freeze({ id: "dehaze-map", label: "Haze Removed Map" }),
  Object.freeze({ id: "esrgan-delta", label: "4× Detail Gain" }),
]);

export const EXPORT_FORMATS = Object.freeze([
  Object.freeze({ id: "png", label: "PNG", mime: "image/png", ext: "png", lossy: false }),
  Object.freeze({ id: "webp", label: "WebP", mime: "image/webp", ext: "webp", lossy: true }),
  Object.freeze({ id: "avif", label: "AVIF", mime: "image/avif", ext: "avif", lossy: true }),
]);

// Curated rights-cleared presets strictly matching media/manifest.json & image-provenance/ledger.json
export const DARKROOM_PRESETS = Object.freeze([
  Object.freeze({
    id: "mountain-landscape",
    label: "Alpine Valley",
    subtitle: "Haze + twilight rescue",
    path: "media/assets/mountain-landscape.webp",
    relSrc: "../../media/assets/mountain-landscape.webp",
    width: 1600,
    height: 893,
    creator: "KennyOMG",
    license: "CC-BY-SA-3.0",
    licenseName: "CC BY-SA 3.0",
    sourceUrl: "https://commons.wikimedia.org/wiki/File%3APahalgam_Valley.jpg",
    attribution: "KennyOMG — Pahalgam Valley.jpg — via Wikimedia Commons — CC BY-SA 3.0",
    defaultSim: Object.freeze({ lowLight: true, haze: true, curl: false }),
    recommendedStages: Object.freeze(["iat", "dehaze"]),
    defaultBlends: Object.freeze({ iat: 100, dehaze: 65 }),
  }),
  Object.freeze({
    id: "night-city",
    label: "Night Skyline",
    subtitle: "Real low-light skyline",
    path: "media/assets/night-city.webp",
    relSrc: "../../media/assets/night-city.webp",
    width: 1600,
    height: 800,
    creator: "King of Hearts",
    license: "CC-BY-SA-3.0",
    licenseName: "CC BY-SA 3.0",
    sourceUrl:
      "https://commons.wikimedia.org/wiki/File%3ALong_Island_City_New_York_May_2015_panorama_3.jpg",
    attribution:
      "King of Hearts — Long Island City New York May 2015 panorama 3.jpg — via Wikimedia Commons — CC BY-SA 3.0",
    defaultSim: Object.freeze({ lowLight: false, haze: false, curl: false }),
    recommendedStages: Object.freeze(["iat", "dehaze"]),
  }),
  Object.freeze({
    id: "screenshot-wikipedia-article",
    label: "Reference Page",
    subtitle: "Curled doc → UVDoc",
    path: "media/assets/screenshot-wikipedia-article.webp",
    relSrc: "../../media/assets/screenshot-wikipedia-article.webp",
    width: 1280,
    height: 900,
    creator: "Wikipedia contributors",
    license: "CC-BY-SA-4.0",
    licenseName: "CC-BY-SA-4.0",
    sourceUrl: "https://en.wikipedia.org/wiki/Depth_map",
    attribution:
      "Screenshot of https://en.wikipedia.org/wiki/Depth_map — owner: Wikipedia contributors — CC-BY-SA-4.0",
    defaultSim: Object.freeze({ lowLight: false, haze: false, curl: true }),
    recommendedStages: Object.freeze(["uvdoc"]),
  }),
  Object.freeze({
    id: "fruit-still-life",
    label: "Citrus Macro",
    subtitle: "Texture + 4× detail",
    path: "media/assets/fruit-still-life.webp",
    relSrc: "../../media/assets/fruit-still-life.webp",
    width: 1600,
    height: 1054,
    creator: "Scott Bauer, USDA",
    license: "Public-Domain",
    licenseName: "Public domain",
    sourceUrl: "https://commons.wikimedia.org/wiki/File%3ACitrus_fruits.jpg",
    attribution: "Scott Bauer, USDA — Citrus fruits.jpg — via Wikimedia Commons — Public domain",
    defaultSim: Object.freeze({ lowLight: true, haze: false, curl: false }),
    recommendedStages: Object.freeze(["iat", "esrgan"]),
  }),
]);

export function getPresetById(id) {
  return DARKROOM_PRESETS.find((p) => p.id === id) || DARKROOM_PRESETS[0];
}

export function clampNumber(value, min, max, fallback = min) {
  const n = Number(value);
  if (!Number.isFinite(n)) return fallback;
  return Math.max(min, Math.min(max, n));
}

/** Guard against corrupt or 0×0 decoded images before touching canvas or worker buffers. */
export function validateImageDimensions(width, height) {
  const w = Number(width);
  const h = Number(height);
  if (!Number.isFinite(w) || !Number.isFinite(h) || w <= 0 || h <= 0) {
    throw new Error("Image has zero intrinsic dimensions (0×0) and cannot be processed.");
  }
  return { width: Math.round(w), height: Math.round(h) };
}

/** Preserve natural aspect ratio (portrait, square, or landscape) bounded to maxSide without upscaling. */
export function computeWorkingDimensions(naturalWidth, naturalHeight, maxSide = MAX_WORKING_SIDE) {
  const { width, height } = validateImageDimensions(naturalWidth, naturalHeight);
  const bound = Math.max(64, Math.round(clampNumber(maxSide, 64, 2048, MAX_WORKING_SIDE)));
  const longest = Math.max(width, height);
  const scale = longest > bound ? bound / longest : 1;
  return {
    width: Math.max(1, Math.round(width * scale)),
    height: Math.max(1, Math.round(height * scale)),
    scale,
  };
}

/**
 * Flatten an RGBA pixel buffer onto opaque white so transparent PNG regions never become
 * black premultiplied voids inside low-light or dehazing neural networks.
 */
export function flattenRgbaToOpaqueWhite(rgba, width, height) {
  const { width: w, height: h } = validateImageDimensions(width, height);
  const total = w * h;
  const out = new Uint8ClampedArray(total * 4);
  for (let i = 0; i < total; i++) {
    const o = i * 4;
    const a = (rgba[o + 3] ?? 255) / 255;
    const inv = 1 - a;
    out[o] = Math.round((rgba[o] ?? 0) * a + 255 * inv);
    out[o + 1] = Math.round((rgba[o + 1] ?? 0) * a + 255 * inv);
    out[o + 2] = Math.round((rgba[o + 2] ?? 0) * a + 255 * inv);
    out[o + 3] = 255;
  }
  return out;
}

/**
 * Exact 1:1 pointer projection from CSS client coordinates onto a natural-aspect-ratio canvas
 * (no object-fit: contain letterbox offset). Returns both pixel and normalized [0..1] coordinates.
 */
export function projectClientToImage(clientX, clientY, rect, imgWidth, imgHeight) {
  const { width: w, height: h } = validateImageDimensions(imgWidth, imgHeight);
  const rw = Number(rect?.width);
  const rh = Number(rect?.height);
  if (!Number.isFinite(rw) || !Number.isFinite(rh) || rw <= 0 || rh <= 0) {
    return { x: w * 0.5, y: h * 0.5, nx: 0.5, ny: 0.5 };
  }
  const nx = clampNumber((clientX - (Number(rect.left) || 0)) / rw, 0, 1, 0.5);
  const ny = clampNumber((clientY - (Number(rect.top) || 0)) / rh, 0, 1, 0.5);
  return {
    x: nx * w,
    y: ny * h,
    nx,
    ny,
  };
}

/** Bilinear RGBA resampler so neural outputs of any dimension align cleanly for wet/dry blending. */
export function resampleRgbaBilinear(src, srcW, srcH, dstW, dstH) {
  const sw = validateImageDimensions(srcW, srcH).width;
  const sh = validateImageDimensions(srcW, srcH).height;
  const dw = validateImageDimensions(dstW, dstH).width;
  const dh = validateImageDimensions(dstW, dstH).height;

  if (sw === dw && sh === dh) {
    return new Uint8ClampedArray(src.subarray(0, dw * dh * 4));
  }

  const out = new Uint8ClampedArray(dw * dh * 4);
  const xRatio = sw > 1 && dw > 1 ? (sw - 1) / (dw - 1) : 0;
  const yRatio = sh > 1 && dh > 1 ? (sh - 1) / (dh - 1) : 0;

  for (let dy = 0; dy < dh; dy++) {
    const sy = dy * yRatio;
    const y0 = Math.floor(sy);
    const y1 = Math.min(sh - 1, y0 + 1);
    const fy = sy - y0;
    const fy0 = 1 - fy;

    for (let dx = 0; dx < dw; dx++) {
      const sx = dx * xRatio;
      const x0 = Math.floor(sx);
      const x1 = Math.min(sw - 1, x0 + 1);
      const fx = sx - x0;
      const fx0 = 1 - fx;

      const i00 = (y0 * sw + x0) * 4;
      const i10 = (y0 * sw + x1) * 4;
      const i01 = (y1 * sw + x0) * 4;
      const i11 = (y1 * sw + x1) * 4;
      const w00 = fx0 * fy0;
      const w10 = fx * fy0;
      const w01 = fx0 * fy;
      const w11 = fx * fy;

      const dstIdx = (dy * dw + dx) * 4;
      out[dstIdx] = Math.round(src[i00] * w00 + src[i10] * w10 + src[i01] * w01 + src[i11] * w11);
      out[dstIdx + 1] = Math.round(
        src[i00 + 1] * w00 + src[i10 + 1] * w10 + src[i01 + 1] * w01 + src[i11 + 1] * w11,
      );
      out[dstIdx + 2] = Math.round(
        src[i00 + 2] * w00 + src[i10 + 2] * w10 + src[i01 + 2] * w01 + src[i11 + 2] * w11,
      );
      out[dstIdx + 3] = 255;
    }
  }
  return out;
}

/**
 * Deterministic underexposure preview transform (exposure drop + gamma roll-off) so visitors
 * can verify IAT Low-Light restoration on clean sample photography.
 */
export function simulateLowLightRgba(rgba, width, height, amount = 0.62) {
  const { width: w, height: h } = validateImageDimensions(width, height);
  const strength = clampNumber(amount, 0, 1, 0.62);
  const total = w * h;
  const out = new Uint8ClampedArray(total * 4);
  if (strength <= 0) {
    out.set(rgba.subarray(0, total * 4));
    return out;
  }
  const gain = 1 - 0.80 * strength;
  const gamma = 1 + 0.55 * strength;
  const lut = new Uint8ClampedArray(256);
  for (let v = 0; v < 256; v++) {
    lut[v] = Math.round(255 * Math.pow((v / 255) * gain, gamma));
  }
  for (let i = 0; i < total; i++) {
    const o = i * 4;
    out[o] = lut[rgba[o]];
    out[o + 1] = lut[rgba[o + 1]];
    out[o + 2] = lut[rgba[o + 2]];
    out[o + 3] = 255;
  }
  return out;
}

/**
 * Deterministic Koschmieder atmospheric-scattering haze simulator: I(x) = J(x)·t(y) + A·(1 − t(y)).
 * Thicker haze sits toward the distant horizon (top of frame), clearing slightly near the foreground.
 */
export function simulateHazeRgba(rgba, width, height, amount = 0.58, airlight = 232) {
  const { width: w, height: h } = validateImageDimensions(width, height);
  const strength = clampNumber(amount, 0, 1, 0.58);
  const aVal = clampNumber(airlight, 140, 255, 232);
  const out = new Uint8ClampedArray(w * h * 4);
  if (strength <= 0) {
    out.set(rgba.subarray(0, w * h * 4));
    return out;
  }
  const baseT = 1 - 0.72 * strength;
  for (let y = 0; y < h; y++) {
    const verticalDepth = 0.58 + 0.42 * (y / Math.max(1, h - 1));
    const t = Math.max(0.12, Math.min(1, baseT * verticalDepth));
    const veil = aVal * (1 - t);
    const rowOff = y * w * 4;
    for (let x = 0; x < w; x++) {
      const o = rowOff + x * 4;
      out[o] = Math.round(rgba[o] * t + veil);
      out[o + 1] = Math.round(rgba[o + 1] * t + veil);
      out[o + 2] = Math.round(rgba[o + 2] * t + veil);
      out[o + 3] = 255;
    }
  }
  return out;
}

/**
 * Deterministic cylindrical page-curl + perspective pinch simulator for testing UVDoc dewarping
 * on flat document scans. Pixels outside the curved page fall onto neutral paper backdrop.
 */
export function simulatePageCurlRgba(rgba, width, height, amount = 0.55) {
  const { width: w, height: h } = validateImageDimensions(width, height);
  const strength = clampNumber(amount, 0, 1, 0.55);
  const out = new Uint8ClampedArray(w * h * 4);
  if (strength <= 0) {
    out.set(rgba.subarray(0, w * h * 4));
    return out;
  }
  const bowPx = h * 0.12 * strength;
  const pinch = 0.14 * strength;
  const padX = w * 0.06 * strength;
  const padY = h * 0.05 * strength;

  for (let y = 0; y < h; y++) {
    const vNorm = y / Math.max(1, h - 1);
    // Perspective horizontal shrink toward top of page
    const rowScaleX = 1 - pinch * (1 - vNorm);
    const rowLeft = padX + ((w - 2 * padX) * (1 - rowScaleX)) * 0.5;
    const rowSpanX = Math.max(1, (w - 2 * padX) * rowScaleX);

    for (let x = 0; x < w; x++) {
      const dst = (y * w + x) * 4;
      const u = (x - rowLeft) / rowSpanX;
      if (u < 0 || u > 1) {
        out[dst] = 218;
        out[dst + 1] = 214;
        out[dst + 2] = 206;
        out[dst + 3] = 255;
        continue;
      }
      const bow = Math.sin(u * Math.PI) * bowPx;
      const pageTop = padY + bow;
      const pageHeight = Math.max(1, h - 2 * padY - bowPx);
      const v = (y - pageTop) / pageHeight;
      if (v < 0 || v > 1) {
        out[dst] = 218;
        out[dst + 1] = 214;
        out[dst + 2] = 206;
        out[dst + 3] = 255;
        continue;
      }
      const sx = Math.min(w - 1, Math.max(0, Math.round(u * (w - 1))));
      const sy = Math.min(h - 1, Math.max(0, Math.round(v * (h - 1))));
      const src = (sy * w + sx) * 4;
      // Subtle shading along curved page gutter
      const shade = 1 - 0.14 * strength * Math.pow(Math.abs(u - 0.5) * 2, 2);
      out[dst] = Math.round(rgba[src] * shade);
      out[dst + 1] = Math.round(rgba[src + 1] * shade);
      out[dst + 2] = Math.round(rgba[src + 2] * shade);
      out[dst + 3] = 255;
    }
  }
  return out;
}

/**
 * Compose enabled deterministic preview degradations in physically realistic optical order
 * (page geometry curl -> atmospheric haze in scene -> camera underexposure on sensor)
 * without mutating the source buffer.
 */
export function buildDegradedSourceRgba(cleanRgba, width, height, sim = {}) {
  const { width: w, height: h } = validateImageDimensions(width, height);
  let cur = new Uint8ClampedArray(cleanRgba.subarray(0, w * h * 4));
  if (sim.curl) {
    cur = simulatePageCurlRgba(cur, w, h, Number.isFinite(sim.curlAmount) ? sim.curlAmount : 0.55);
  }
  if (sim.haze) {
    cur = simulateHazeRgba(cur, w, h, Number.isFinite(sim.hazeAmount) ? sim.hazeAmount : 0.48);
  }
  if (sim.lowLight) {
    cur = simulateLowLightRgba(
      cur,
      w,
      h,
      Number.isFinite(sim.lowLightAmount) ? sim.lowLightAmount : 0.56,
    );
  }
  return cur;
}

/** Create a fresh non-destructive restoration recipe. */
export function createDefaultRecipe(preset = null) {
  const rec = {};
  const recommended = preset?.recommendedStages ? new Set(preset.recommendedStages) : null;
  for (const stage of RESTORATION_STAGES) {
    rec[stage.id] = {
      enabled: recommended ? recommended.has(stage.id) : stage.defaultEnabled,
      blend: preset?.defaultBlends?.[stage.id] ?? stage.defaultBlend,
    };
  }
  return rec;
}

/**
 * Pure O(W·H) wet/dry pixel blend between dry input and neural wet output (0 = dry, 100 = wet).
 * If dimensions differ (e.g., 4× Real-ESRGAN output), dry is bilinearly upsampled to match wet.
 */
export function blendRgbaBuffers(dryRgba, dryW, dryH, wetRgba, wetW, wetH, blendPct = 100) {
  const dw = validateImageDimensions(dryW, dryH).width;
  const dh = validateImageDimensions(dryW, dryH).height;
  const ww = validateImageDimensions(wetW, wetH).width;
  const wh = validateImageDimensions(wetW, wetH).height;
  const alpha = clampNumber(blendPct, 0, 100, 100) / 100;

  const alignedDry = dw === ww && dh === wh
    ? dryRgba
    : resampleRgbaBilinear(dryRgba, dw, dh, ww, wh);

  const total = ww * wh;
  const out = new Uint8ClampedArray(total * 4);
  if (alpha <= 0) {
    out.set(alignedDry.subarray(0, total * 4));
    return { rgba: out, width: ww, height: wh };
  }
  if (alpha >= 1) {
    out.set(wetRgba.subarray(0, total * 4));
    return { rgba: out, width: ww, height: wh };
  }
  const inv = 1 - alpha;
  for (let i = 0; i < total; i++) {
    const o = i * 4;
    out[o] = Math.round(alignedDry[o] * inv + wetRgba[o] * alpha);
    out[o + 1] = Math.round(alignedDry[o + 1] * inv + wetRgba[o + 1] * alpha);
    out[o + 2] = Math.round(alignedDry[o + 2] * inv + wetRgba[o + 2] * alpha);
    out[o + 3] = 255;
  }
  return { rgba: out, width: ww, height: wh };
}

/**
 * Non-destructive stage cache & incremental execution planner.
 * Computes the exact input signature for every stage in the 4-model chain so toggling a stage
 * or scrubbing wet/dry blend NEVER re-runs unaffected upstream stages.
 */
export function planRecipeExecution({
  recipe,
  readyStages = {},
  stageCache = {},
  inputKey = "source",
} = {}) {
  let upstreamSig = String(inputKey);
  const steps = [];

  for (const id of STAGE_IDS) {
    const cfg = recipe?.[id] || { enabled: false, blend: 100 };
    const enabled = Boolean(cfg.enabled);
    const blend = Math.round(clampNumber(cfg.blend, 0, 100, 100));
    const isReady = Boolean(readyStages[id]);
    const cached = stageCache[id] || null;
    const inputSig = upstreamSig;
    const cacheHit = Boolean(cached && cached.inputSig === inputSig && cached.wetRgba);

    let action = "bypass";
    if (enabled) {
      if (cacheHit) {
        action = "reuse";
      } else if (isReady) {
        action = "run";
      } else {
        action = "needs-model";
      }
    }

    steps.push({
      id,
      enabled,
      blend,
      isReady,
      inputSig,
      cacheHit,
      action,
    });

    // Only an active stage that actually runs or reuses cache with blend > 0 alters downstream input.
    if (enabled && (action === "reuse" || action === "run") && blend > 0) {
      upstreamSig = `${upstreamSig}|${id}@${blend}`;
    }
  }

  return {
    steps,
    stagesToRun: steps.filter((s) => s.action === "run").map((s) => s.id),
    stagesReused: steps.filter((s) => s.action === "reuse").map((s) => s.id),
    stagesMissingModel: steps.filter((s) => s.action === "needs-model").map((s) => s.id),
    canCompositeNow: steps.every((s) => s.action !== "run"),
  };
}

/**
 * Non-destructive 0 ms local re-compositor over cached neural stage outputs.
 * Applies enabled stages in order using each stage's current wet/dry blend without touching workers.
 */
export function compositeCachedRecipe({
  sourceRgba,
  sourceWidth,
  sourceHeight,
  recipe,
  stageCache = {},
  inputKey = "source",
}) {
  const { width: sw, height: sh } = validateImageDimensions(sourceWidth, sourceHeight);
  let curRgba = new Uint8ClampedArray(sourceRgba.subarray(0, sw * sh * 4));
  let curW = sw;
  let curH = sh;
  let upstreamSig = String(inputKey);
  const appliedStages = [];
  const staleStages = [];

  for (const id of STAGE_IDS) {
    const cfg = recipe?.[id] || { enabled: false, blend: 100 };
    if (!cfg.enabled) continue;
    const blend = Math.round(clampNumber(cfg.blend, 0, 100, 100));
    const cached = stageCache[id];
    if (!cached || !cached.wetRgba || cached.inputSig !== upstreamSig) {
      staleStages.push(id);
      continue;
    }
    const blended = blendRgbaBuffers(
      curRgba,
      curW,
      curH,
      cached.wetRgba,
      cached.wetWidth,
      cached.wetHeight,
      blend,
    );
    curRgba = blended.rgba;
    curW = blended.width;
    curH = blended.height;
    appliedStages.push({ id, blend, ms: cached.ms ?? 0 });
    if (blend > 0) {
      upstreamSig = `${upstreamSig}|${id}@${blend}`;
    }
  }

  return {
    rgba: curRgba,
    width: curW,
    height: curH,
    appliedStages,
    staleStages,
  };
}

/**
 * Compute Rec.709 RGB + Luminance histogram over an RGBA buffer (default 64 bins).
 * Used to render live Before vs After optical histograms without touching the DOM.
 */
export function computeRgbLuminanceHistogram(rgba, width, height, bins = 64) {
  const { width: w, height: h } = validateImageDimensions(width, height);
  const binCount = Math.max(8, Math.min(256, Math.round(clampNumber(bins, 8, 256, 64))));
  const r = new Uint32Array(binCount);
  const g = new Uint32Array(binCount);
  const b = new Uint32Array(binCount);
  const luma = new Uint32Array(binCount);
  const total = w * h;
  const scale = (binCount - 1) / 255;

  for (let i = 0; i < total; i++) {
    const o = i * 4;
    const rv = rgba[o];
    const gv = rgba[o + 1];
    const bv = rgba[o + 2];
    const yv = 0.2126 * rv + 0.7152 * gv + 0.0722 * bv;
    r[Math.round(rv * scale)]++;
    g[Math.round(gv * scale)]++;
    b[Math.round(bv * scale)]++;
    luma[Math.round(yv * scale)]++;
  }

  let maxChannel = 1;
  let maxLuma = 1;
  for (let i = 0; i < binCount; i++) {
    if (r[i] > maxChannel) maxChannel = r[i];
    if (g[i] > maxChannel) maxChannel = g[i];
    if (b[i] > maxChannel) maxChannel = b[i];
    if (luma[i] > maxLuma) maxLuma = luma[i];
  }

  return { r, g, b, luma, bins: binCount, maxChannel, maxLuma, pixelCount: total };
}

/**
 * Discrete 4-neighbor Laplacian variance on Rec.709 luminance — standard focus & detail sharpness metric.
 */
export function computeLaplacianSharpness(rgba, width, height) {
  const { width: w, height: h } = validateImageDimensions(width, height);
  if (w < 3 || h < 3) return 0;
  const total = w * h;
  const gray = new Float32Array(total);
  for (let i = 0; i < total; i++) {
    const o = i * 4;
    gray[i] = 0.2126 * rgba[o] + 0.7152 * rgba[o + 1] + 0.0722 * rgba[o + 2];
  }
  let sum = 0;
  let sumSq = 0;
  let count = 0;
  for (let y = 1; y < h - 1; y++) {
    const row = y * w;
    for (let x = 1; x < w - 1; x++) {
      const idx = row + x;
      const lap = 4 * gray[idx] - gray[idx - 1] - gray[idx + 1] - gray[idx - w] - gray[idx + w];
      sum += lap;
      sumSq += lap * lap;
      count++;
    }
  }
  if (count === 0) return 0;
  const mean = sum / count;
  return Math.max(0, sumSq / count - mean * mean);
}

/** Mean relative luminance and RMS contrast (Rec.709, [0..1]). */
export function computeLumaAndContrast(rgba, width, height) {
  const { width: w, height: h } = validateImageDimensions(width, height);
  const total = w * h;
  let sum = 0;
  let sumSq = 0;
  for (let i = 0; i < total; i++) {
    const o = i * 4;
    const y = (0.2126 * rgba[o] + 0.7152 * rgba[o + 1] + 0.0722 * rgba[o + 2]) / 255;
    sum += y;
    sumSq += y * y;
  }
  const meanLuma = sum / total;
  const rmsContrast = Math.sqrt(Math.max(0, sumSq / total - meanLuma * meanLuma));
  return { meanLuma, rmsContrast };
}

/** Full side-by-side optical delta (Before vs After): histograms, luminance, contrast, Laplacian sharpness. */
export function computeOpticalDelta(
  beforeRgba,
  beforeW,
  beforeH,
  afterRgba,
  afterW,
  afterH,
  bins = 64,
) {
  const bHist = computeRgbLuminanceHistogram(beforeRgba, beforeW, beforeH, bins);
  const aHist = computeRgbLuminanceHistogram(afterRgba, afterW, afterH, bins);
  const bLuma = computeLumaAndContrast(beforeRgba, beforeW, beforeH);
  const aLuma = computeLumaAndContrast(afterRgba, afterW, afterH);
  const beforeSharpness = computeLaplacianSharpness(beforeRgba, beforeW, beforeH);
  const afterSharpness = computeLaplacianSharpness(afterRgba, afterW, afterH);
  const sharpnessDeltaPct = beforeSharpness > 1e-6
    ? ((afterSharpness - beforeSharpness) / beforeSharpness) * 100
    : (afterSharpness > 0 ? 100 : 0);

  return {
    before: {
      width: beforeW,
      height: beforeH,
      meanLuma: bLuma.meanLuma,
      rmsContrast: bLuma.rmsContrast,
      sharpness: beforeSharpness,
      histogram: bHist,
    },
    after: {
      width: afterW,
      height: afterH,
      meanLuma: aLuma.meanLuma,
      rmsContrast: aLuma.rmsContrast,
      sharpness: afterSharpness,
      histogram: aHist,
    },
    lumaDeltaPct: (aLuma.meanLuma - bLuma.meanLuma) * 100,
    contrastDeltaPct: bLuma.rmsContrast > 1e-6
      ? ((aLuma.rmsContrast - bLuma.rmsContrast) / bLuma.rmsContrast) * 100
      : 0,
    sharpnessDeltaPct,
  };
}

/**
 * Compute bounded 4× pixel-magnifying loupe source crop and safe on-stage position so the loupe
 * never overflows the canvas frame or mobile viewport.
 */
export function computeLoupeViewport({
  nx = 0.5,
  ny = 0.5,
  imgWidth,
  imgHeight,
  loupeDiameter = 156,
  zoom = 4,
} = {}) {
  const { width: w, height: h } = validateImageDimensions(imgWidth, imgHeight);
  const cx = clampNumber(nx, 0, 1, 0.5);
  const cy = clampNumber(ny, 0, 1, 0.5);
  const z = clampNumber(zoom, 2, 8, 4);
  const d = clampNumber(loupeDiameter, 96, 240, 156);

  const srcSpanW = Math.min(w, Math.max(8, d / z));
  const srcSpanH = Math.min(h, Math.max(8, d / z));
  const centerPxX = cx * w;
  const centerPxY = cy * h;
  const sx = clampNumber(centerPxX - srcSpanW * 0.5, 0, Math.max(0, w - srcSpanW), 0);
  const sy = clampNumber(centerPxY - srcSpanH * 0.5, 0, Math.max(0, h - srcSpanH), 0);

  return {
    nx: cx,
    ny: cy,
    centerPxX: Math.round(centerPxX),
    centerPxY: Math.round(centerPxY),
    sx,
    sy,
    sw: srcSpanW,
    sh: srcSpanH,
    zoom: z,
    diameter: d,
    placeHudTop: cy > 0.72,
  };
}

/** Human-readable compressed file size readout (decimal KB/MB). */
export function formatByteSize(bytes) {
  const n = Number(bytes);
  if (!Number.isFinite(n) || n < 0) return "—";
  if (n < 1000) return `${Math.round(n)} B`;
  if (n < 1_000_000) return `${(n / 1000).toFixed(1)} KB`;
  return `${(n / 1_000_000).toFixed(2)} MB`;
}

export function sanitizeFileSlug(raw) {
  const cleaned = String(raw || "photo")
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "")
    .slice(0, 48);
  return cleaned || "photo";
}

/** Freeze immutable export metadata before async canvas.toBlob / OffscreenCanvas.convertToBlob runs. */
export function captureExportSnapshot({
  sourceId = "photo",
  sourceLabel = "Photo",
  formatId = "webp",
  quality = 88,
  width = 0,
  height = 0,
  recipe = {},
} = {}) {
  const fmt = EXPORT_FORMATS.find((f) => f.id === formatId) || EXPORT_FORMATS[0];
  const slug = sanitizeFileSlug(sourceId);
  const q = Math.round(clampNumber(quality, 50, 100, 88));
  return Object.freeze({
    sourceId: slug,
    sourceLabel: String(sourceLabel || "Photo"),
    formatId: fmt.id,
    mime: fmt.mime,
    ext: fmt.ext,
    lossy: fmt.lossy,
    quality: q,
    width: Math.max(0, Math.round(Number(width) || 0)),
    height: Math.max(0, Math.round(Number(height) || 0)),
    filename: `photo-darkroom-${slug}.${fmt.ext}`,
    recipe: JSON.parse(JSON.stringify(recipe || {})),
  });
}

/** Serialize the complete non-destructive restoration recipe, stage timings, and optical delta to JSON. */
export function formatDarkroomRecipeJson({
  exportedAt = new Date().toISOString(),
  sourceId = "photo",
  sourceLabel = "Photo",
  sourceAttribution = "",
  naturalWidth = 0,
  naturalHeight = 0,
  outputWidth = 0,
  outputHeight = 0,
  simulations = {},
  recipe = {},
  timingsMs = {},
  readyStages = {},
  opticalDelta = null,
  exportInfo = null,
} = {}) {
  const stages = RESTORATION_STAGES.map((stage) => {
    const entry = {
      id: stage.id,
      order: stage.order,
      modelName: stage.modelName,
      runtime: stage.runtime,
      dtype: stage.dtype,
      sizeMB: stage.sizeMB,
      license: stage.license,
      loaded: Boolean(readyStages[stage.id]),
      enabled: Boolean(recipe?.[stage.id]?.enabled),
      blendPct: Math.round(clampNumber(recipe?.[stage.id]?.blend, 0, 100, 100)),
      latencyMs: Number.isFinite(timingsMs?.[stage.id]) ? Math.round(timingsMs[stage.id]) : null,
    };
    entry.modelId = stage.modelId;
    return entry;
  });

  const payload = {
    schema: "webai.photo-darkroom.v1",
    exportedAt,
    source: {
      id: sanitizeFileSlug(sourceId),
      label: String(sourceLabel || "Photo"),
      attribution: String(sourceAttribution || ""),
      naturalDimensions: { width: naturalWidth, height: naturalHeight },
      outputDimensions: { width: outputWidth, height: outputHeight },
      previewSimulations: {
        lowLight: Boolean(simulations.lowLight),
        haze: Boolean(simulations.haze),
        curl: Boolean(simulations.curl),
      },
    },
    pipeline: {
      stages,
      totalInferenceMs: stages.reduce((sum, s) => sum + (s.latencyMs || 0), 0),
    },
    opticalDiagnostics: opticalDelta
      ? {
        beforeMeanLuma: Number(opticalDelta.before.meanLuma.toFixed(4)),
        afterMeanLuma: Number(opticalDelta.after.meanLuma.toFixed(4)),
        lumaDeltaPct: Number(opticalDelta.lumaDeltaPct.toFixed(2)),
        beforeRmsContrast: Number(opticalDelta.before.rmsContrast.toFixed(4)),
        afterRmsContrast: Number(opticalDelta.after.rmsContrast.toFixed(4)),
        beforeLaplacianSharpness: Number(opticalDelta.before.sharpness.toFixed(2)),
        afterLaplacianSharpness: Number(opticalDelta.after.sharpness.toFixed(2)),
        sharpnessDeltaPct: Number(opticalDelta.sharpnessDeltaPct.toFixed(2)),
      }
      : null,
    export: exportInfo
      ? {
        format: exportInfo.formatId,
        mime: exportInfo.mime,
        quality: exportInfo.lossy ? exportInfo.quality : null,
        bytes: Number.isFinite(exportInfo.bytes) ? exportInfo.bytes : null,
        formattedSize: Number.isFinite(exportInfo.bytes) ? formatByteSize(exportInfo.bytes) : null,
      }
      : null,
  };

  return JSON.stringify(payload, null, 2);
}
