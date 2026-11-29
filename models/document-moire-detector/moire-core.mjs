// Document Moiré Detector ViT — pure, DOM-free domain logic, math, preset catalog,
// synthetic LCD moiré interference model, 2D spatial frequency (DFT) spectrum,
// 4×4 patch occlusion saliency, batch KYC/invoice screening (filter, histogram,
// OWASP formula-safe CSV/JSON), JPEG/blur/aliasing/scan-line stress probes, and
// 2-stage Moiré Gate → PP-OCRv5 Mobile pipeline helpers.
//
// Upstream: Jwalit/document-moire-detector (Apache-2.0, DeiT-small patch16-224)
// ONNX:     onnx-community/document-moire-detector-ONNX (onnx/model_quantized.onnx, 22,444,734 B = 22.44 MB q8)
// Arch:     ViTForImageClassification — 16×16 patches (14×14 = 196 tokens + [CLS]),
//           12 layers, 6 heads, hidden_size 384, intermediate_size 1536, ~22.1M params,
//           2 classes: id2label { "0": "clean", "1": "moire" }.
// Runtime:  Local @huggingface/transformers@4.3.0 pin in ./worker.js ONLY (ConvInteger(10) fails on 3.7.5 WASM).

export const SLUG = "document-moire-detector";
export const UPSTREAM_MODEL = "Jwalit/document-moire-detector";
export const ONNX_REPO = "onnx-community/document-moire-detector-ONNX";
export const ONNX_FILE = "onnx/model_quantized.onnx";
export const TASK = "image-classification";
export const MODALITY = "vision";
export const FAMILY = "document-moire-detector";
export const ARCHITECTURE =
  "ViTForImageClassification (DeiT-small/16: 16×16 patches, 14×14=196 tokens, 12 layers, 6 heads, dim 384, ~22.1M params)";
export const IMAGE_PROCESSOR =
  "ViTImageProcessor (224×224 bilinear resize, rescale 1/255, mean [0.5, 0.5, 0.5], std [0.5, 0.5, 0.5])";
export const LICENSE_NAME = "Apache-2.0";
export const DEVICE = "wasm";
export const DTYPE = "q8";
export const Q8_BYTES = 22444734;
export const Q8_SIZE_MB = 22.44;
export const FP16_BYTES = 43602771;
export const FP16_SIZE_MB = 43.6;
export const FP32_BYTES = 86859941;
export const FP32_SIZE_MB = 86.86;
export const Q4_BYTES = 15207168;
export const Q4_SIZE_MB = 15.21;
export const INPUT_SIZE = 224;
export const PATCH_SIZE = 16;
export const PATCH_GRID = 14; // 224 / 16 = 14×14 = 196 patches
export const MAX_PREP_EDGE = 800;
export const NUM_CLASSES = 2;

export const DTYPE_OPTIONS = Object.freeze([
  Object.freeze({
    id: "q8",
    label: "q8 INT8 (22.44 MB · Default)",
    sizeMB: Q8_SIZE_MB,
    bytes: Q8_BYTES,
    file: "onnx/model_quantized.onnx",
  }),
  Object.freeze({
    id: "fp32",
    label: "fp32 Full (86.86 MB)",
    sizeMB: FP32_SIZE_MB,
    bytes: FP32_BYTES,
    file: "onnx/model.onnx",
  }),
  Object.freeze({
    id: "fp16",
    label: "fp16 Half (43.60 MB)",
    sizeMB: FP16_SIZE_MB,
    bytes: FP16_BYTES,
    file: "onnx/model_fp16.onnx",
  }),
  Object.freeze({
    id: "q4",
    label: "q4 4-bit (15.21 MB)",
    sizeMB: Q4_SIZE_MB,
    bytes: Q4_BYTES,
    file: "onnx/model_q4.onnx",
  }),
]);

export function getDtypeOption(dtype) {
  const key = String(dtype || DTYPE).toLowerCase();
  return DTYPE_OPTIONS.find((opt) => opt.id === key) || DTYPE_OPTIONS[0];
}

export const VIT_ARCHITECTURE_STAGES = Object.freeze([
  Object.freeze({
    stage: 1,
    name: "Patch Projection",
    shape: "14×14 = 196 patches",
    detail:
      "Conv2d(3, 384, kernel=16, stride=16) flattens each 16×16 pixel tile into a 384-d token.",
  }),
  Object.freeze({
    stage: 2,
    name: "Positional + [CLS] + [DIST]",
    shape: "198 tokens × 384",
    detail: "Learned 2D positional embeddings anchor periodic LCD grid frequencies across tiles.",
  }),
  Object.freeze({
    stage: 3,
    name: "12× Transformer Encoder",
    shape: "6 heads × 64-d · MLP 1536",
    detail: "Global self-attention correlates subtle subpixel beat waves across the whole page.",
  }),
  Object.freeze({
    stage: 4,
    name: "Binary Anti-Spoof Head",
    shape: "2 logits (clean / moire)",
    detail:
      "Linear classifier over [CLS] embedding emits softmax probabilities for clean vs moire.",
  }),
]);

// Stage 2 of multi-model/: PP-OCRv5 Mobile (reused ../../pp-ocrv5-mobile/worker.js).
export const PPOCR_DET_MODEL_ID = "PaddlePaddle/PP-OCRv5_mobile_det_onnx";
export const PPOCR_REC_MODEL_ID = "PaddlePaddle/PP-OCRv5_mobile_rec_onnx";
export const PPOCR_SIZE_MB = 21.5;
export const PPOCR_LICENSE = "Apache-2.0";
export const PIPELINE_SIZE_MB = Number((Q8_SIZE_MB + PPOCR_SIZE_MB).toFixed(2)); // 43.94 MB

export const DEFAULT_QUARANTINE_THRESHOLD = 0.5;
export const DEFAULT_REVIEW_BAND = 0.15;

// Procedural first-party document plates (rendered deterministically on canvas at runtime, zero disk files)
// paired with verified rights-cleared gallery assets from media/manifest.json & image-provenance/ledger.json.
export const PROCEDURAL_PLATES = Object.freeze([
  Object.freeze({
    id: "proc-invoice-clean",
    label: "Clean Invoice Scan",
    kind: "procedural",
    template: "invoice",
    defaultMoireStrength: 0,
    alt: "Clean scanned commercial freight invoice #4092 on off-white paper",
    width: 640,
    height: 800,
    domain: "Clean Scan",
  }),
  Object.freeze({
    id: "proc-invoice-moire",
    label: "Invoice Screen-Photo",
    kind: "procedural",
    template: "invoice",
    defaultMoireStrength: 0.85,
    alt: "Simulated LCD monitor recapture of commercial invoice #4092 with color moire waves",
    width: 640,
    height: 800,
    domain: "Screen Recapture",
  }),
  Object.freeze({
    id: "proc-kyc-clean",
    label: "Clean KYC Form",
    kind: "procedural",
    template: "kyc",
    defaultMoireStrength: 0,
    alt: "Clean identity verification and bank onboarding document form",
    width: 640,
    height: 800,
    domain: "Clean Scan",
  }),
  Object.freeze({
    id: "proc-receipt-moire",
    label: "Receipt Screen-Photo",
    kind: "procedural",
    template: "receipt",
    defaultMoireStrength: 0.78,
    alt:
      "Simulated phone photo of a retail receipt displayed on an LCD screen with subpixel stripes",
    width: 640,
    height: 800,
    domain: "Screen Recapture",
  }),
]);

export const LEDGERED_PLATES = Object.freeze([
  Object.freeze({
    id: "screenshot-wikipedia-article",
    label: "Wikipedia Article",
    kind: "ledgered",
    repoPath: "media/assets/screenshot-wikipedia-article.jpg",
    defaultMoireStrength: 0,
    alt: "Screenshot of the English Wikipedia Depth map article with dense text and figures",
    width: 1280,
    height: 900,
    creator: "Wikipedia contributors",
    license: "CC-BY-SA-4.0",
    domain: "Web Capture",
  }),
  Object.freeze({
    id: "screenshot-paul-post",
    label: "Tech Blog Article",
    kind: "ledgered",
    repoPath: "media/assets/screenshot-paul-post.jpg",
    defaultMoireStrength: 0,
    alt: "Screenshot of a technical blog post with headings and code blocks",
    width: 1280,
    height: 900,
    creator: "Paul Kinlan",
    license: "Proprietary-OwnerPermission",
    domain: "Web Capture",
  }),
  Object.freeze({
    id: "screenshot-paul-home",
    label: "Blog Index Page",
    kind: "ledgered",
    repoPath: "media/assets/screenshot-paul-home.jpg",
    defaultMoireStrength: 0,
    alt: "Screenshot of the paul.kinlan.me homepage layout",
    width: 1280,
    height: 900,
    creator: "Paul Kinlan",
    license: "Proprietary-OwnerPermission",
    domain: "Web Capture",
  }),
  Object.freeze({
    id: "statistics-chart",
    label: "Survey Bar Chart",
    kind: "ledgered",
    repoPath: "media/assets/statistics-chart.jpg",
    defaultMoireStrength: 0,
    alt: "Statistical bar chart showing survey responses with gridlines and labels",
    width: 967,
    height: 670,
    creator: "User:Dcrjsr",
    license: "CC-BY-SA-3.0",
    domain: "Chart",
  }),
]);

export const PRESET_PLATES = Object.freeze([...PROCEDURAL_PLATES, ...LEDGERED_PLATES]);

export const BATCH_STARTER_PLATES = Object.freeze([
  Object.freeze({ ...PROCEDURAL_PLATES[0], batchId: "kyc-01-invoice-clean" }),
  Object.freeze({ ...PROCEDURAL_PLATES[1], batchId: "kyc-02-invoice-screen" }),
  Object.freeze({ ...PROCEDURAL_PLATES[2], batchId: "kyc-03-kyc-clean" }),
  Object.freeze({ ...PROCEDURAL_PLATES[3], batchId: "kyc-04-receipt-screen" }),
  Object.freeze({
    id: "proc-kyc-moire-subtle",
    batchId: "kyc-05-kyc-subtle-moire",
    label: "KYC Subtle Moire",
    kind: "procedural",
    template: "kyc",
    defaultMoireStrength: 0.45,
    alt: "KYC document with subtle low-contrast diagonal moire interference",
    width: 640,
    height: 800,
    domain: "Subtle Recapture",
  }),
  Object.freeze({
    id: "proc-receipt-clean",
    batchId: "kyc-06-receipt-clean",
    label: "Clean POS Receipt",
    kind: "procedural",
    template: "receipt",
    defaultMoireStrength: 0,
    alt: "Clean scanned retail POS receipt on white thermal paper",
    width: 640,
    height: 800,
    domain: "Clean Scan",
  }),
  Object.freeze({ ...LEDGERED_PLATES[0], batchId: "kyc-07-wiki-capture" }),
  Object.freeze({ ...LEDGERED_PLATES[3], batchId: "kyc-08-chart-scan" }),
]);

export function findPlate(id) {
  return PRESET_PLATES.find((p) => p.id === id) || null;
}

export function clamp(value, min, max) {
  const n = Number(value);
  if (!Number.isFinite(n)) return min;
  return Math.min(max, Math.max(min, n));
}

export function formatPct(p, digits = 1) {
  const n = Number(p);
  if (!Number.isFinite(n)) return "–";
  return `${(n * 100).toFixed(digits)}%`;
}

export function validateImageDimensions(width, height) {
  const w = Number(width);
  const h = Number(height);
  if (!Number.isFinite(w) || !Number.isFinite(h) || w <= 0 || h <= 0) {
    return { ok: false, error: `Invalid image dimensions (${width}×${height}).` };
  }
  return { ok: true, width: Math.round(w), height: Math.round(h) };
}

export function computeBoundedDimensions(width, height, maxEdge = MAX_PREP_EDGE) {
  const check = validateImageDimensions(width, height);
  if (!check.ok) throw new Error(check.error);
  const scale = Math.min(1, maxEdge / Math.max(check.width, check.height));
  return {
    width: Math.max(1, Math.round(check.width * scale)),
    height: Math.max(1, Math.round(check.height * scale)),
    scale,
  };
}

/** Flatten RGBA onto an opaque white background and drop alpha -> RGB Uint8ClampedArray. */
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

/** Shannon entropy in bits over a probability vector (max 1.00 bit for binary clean/moire). */
export function shannonEntropyBits(scores) {
  const vals = (Array.isArray(scores) ? scores : [])
    .map((s) => Number(typeof s === "number" ? s : s?.score))
    .filter((v) => Number.isFinite(v) && v > 0);
  const sum = vals.reduce((a, b) => a + b, 0);
  if (!(sum > 0)) return 0;
  let h = 0;
  for (const v of vals) {
    const p = v / sum;
    if (p > 0) h -= p * Math.log2(p);
  }
  return h;
}

export function findLabelScore(scores, targetLabel) {
  const target = String(targetLabel ?? "").trim().toLowerCase();
  if (!target) return 0;
  for (const item of Array.isArray(scores) ? scores : []) {
    if (String(item?.label ?? "").trim().toLowerCase() === target) {
      const s = Number(item.score);
      return Number.isFinite(s) ? Math.max(0, s) : 0;
    }
  }
  return 0;
}

/**
 * Parse raw Transformers.js `image-classification` output (`clean` / `moire`) into ranked scores,
 * explicit cleanScore/moireScore, binary margin, Shannon entropy, and real nanCount.
 */
export function analyzeMoireClassification(rawScores) {
  const list = Array.isArray(rawScores?.[0])
    ? rawScores[0]
    : Array.isArray(rawScores)
    ? rawScores
    : [];

  let nanCount = 0;
  const valid = [];
  for (const item of list) {
    const score = Number(item?.score);
    const label = String(item?.label ?? "").trim().toLowerCase();
    if (!Number.isFinite(score)) {
      nanCount += 1;
      continue;
    }
    if (!label) continue;
    valid.push({ label, score: Math.max(0, score) });
  }

  valid.sort((a, b) => b.score - a.score);
  const top1 = valid[0] || null;
  const top2 = valid[1] || null;
  const cleanScore = findLabelScore(valid, "clean");
  const moireScore = findLabelScore(valid, "moire");
  const margin = top1 && top2 ? Math.max(0, top1.score - top2.score) : top1 ? top1.score : 0;
  const entropyBits = shannonEntropyBits(valid);

  return {
    valid: valid.length > 0,
    top: valid,
    top1,
    top2,
    cleanScore,
    moireScore,
    isMoire: moireScore >= cleanScore && valid.length > 0,
    margin,
    entropyBits,
    nanCount,
  };
}

/**
 * Apply deterministic synthetic LCD screen-recapture moiré interference directly onto an RGBA buffer.
 * Combines dual-frequency sinusoidal interference waves with RGB LCD subpixel color phase shifts.
 */
export function applySyntheticMoireToRgba(
  rgba,
  width,
  height,
  { strength = 0.8, freq = 1.0, localized = false } = {},
) {
  const check = validateImageDimensions(width, height);
  if (!check.ok) throw new Error(check.error);
  const s = clamp(strength, 0, 1);
  const out = new Uint8ClampedArray(rgba);
  if (s <= 0) return out;

  const f = clamp(freq, 0.25, 3.0);
  const w = check.width;
  const h = check.height;
  const amp = 48 * s;
  const subAmp = 18 * s;
  const cx = w * 0.52;
  const cy = h * 0.48;
  const rx = Math.max(1, w * 0.34);
  const ry = Math.max(1, h * 0.28);

  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let localWeight = 1;
      if (localized) {
        const dx = (x - cx) / rx;
        const dy = (y - cy) / ry;
        const dist2 = dx * dx + dy * dy;
        localWeight = Math.exp(-dist2 * 1.4);
        if (localWeight < 0.02) continue;
      }
      const w1 = Math.sin((x * 0.42 + y * 0.17) * f);
      const w2 = Math.cos((x * 0.14 - y * 0.39) * f);
      const sub = (x % 3 === 0 ? 1 : -0.5) * subAmp;
      const delta = ((w1 * 0.62 + w2 * 0.38) * amp + sub) * localWeight;
      const idx = (y * w + x) * 4;
      out[idx] = clamp(Math.round(out[idx] + delta), 0, 255);
      out[idx + 1] = clamp(Math.round(out[idx + 1] - delta * 0.55), 0, 255);
      out[idx + 2] = clamp(Math.round(out[idx + 2] + delta * 0.78), 0, 255);
    }
  }
  return out;
}

/**
 * Apply horizontal LCD/CRT scan-line bands onto an RGBA buffer (for Wild probe).
 */
export function applyScanlinesToRgba(rgba, width, height, { strength = 0.65, pitch = 3 } = {}) {
  const check = validateImageDimensions(width, height);
  if (!check.ok) throw new Error(check.error);
  const out = new Uint8ClampedArray(rgba);
  const s = clamp(strength, 0, 1);
  const p = Math.max(2, Math.round(pitch));
  for (let y = 0; y < check.height; y++) {
    const wave = Math.sin((y / p) * Math.PI * 2);
    const shift = wave * 34 * s;
    for (let x = 0; x < check.width; x++) {
      const idx = (y * check.width + x) * 4;
      out[idx] = clamp(Math.round(out[idx] + shift), 0, 255);
      out[idx + 1] = clamp(Math.round(out[idx + 1] + shift * 0.85), 0, 255);
      out[idx + 2] = clamp(Math.round(out[idx + 2] + shift * 1.05), 0, 255);
    }
  }
  return out;
}

/**
 * Compute real 2D spatial frequency magnitude spectrum (DFT on N×N grayscale patch, default 64×64)
 * and summarize DC / low / mid / high spatial frequency energy ratio.
 */
export function computeSpatialSpectrum(rgba, width, height, { size = 64 } = {}) {
  const check = validateImageDimensions(width, height);
  if (!check.ok) throw new Error(check.error);
  const n = Math.max(16, Math.min(64, Math.round(size)));
  const gray = new Float32Array(n * n);

  // Bilinear-free fast sample to n×n luminance and subtract mean (zero DC bleed)
  let mean = 0;
  for (let y = 0; y < n; y++) {
    const sy = Math.min(check.height - 1, Math.floor(((y + 0.5) * check.height) / n));
    for (let x = 0; x < n; x++) {
      const sx = Math.min(check.width - 1, Math.floor(((x + 0.5) * check.width) / n));
      const p = (sy * check.width + sx) * 4;
      const lum = (0.299 * rgba[p] + 0.587 * rgba[p + 1] + 0.114 * rgba[p + 2]) / 255;
      gray[y * n + x] = lum;
      mean += lum;
    }
  }
  mean /= n * n;
  for (let i = 0; i < gray.length; i++) gray[i] -= mean;

  // Separable 2D DFT (rows then cols)
  const rowRe = new Float32Array(n * n);
  const rowIm = new Float32Array(n * n);
  const twoPiOverN = (Math.PI * 2) / n;
  const cosT = new Float32Array(n * n);
  const sinT = new Float32Array(n * n);
  for (let k = 0; k < n; k++) {
    for (let t = 0; t < n; t++) {
      const ang = twoPiOverN * k * t;
      cosT[k * n + t] = Math.cos(ang);
      sinT[k * n + t] = Math.sin(ang);
    }
  }

  for (let y = 0; y < n; y++) {
    const rowOff = y * n;
    for (let u = 0; u < n; u++) {
      const kOff = u * n;
      let re = 0;
      let im = 0;
      for (let x = 0; x < n; x++) {
        const v = gray[rowOff + x];
        re += v * cosT[kOff + x];
        im -= v * sinT[kOff + x];
      }
      rowRe[rowOff + u] = re;
      rowIm[rowOff + u] = im;
    }
  }

  const mag = new Float32Array(n * n);
  const half = n >> 1;
  let maxLog = 0;
  let totalEnergy = 0;
  let highEnergy = 0;
  let midEnergy = 0;
  let lowEnergy = 0;
  const rMax = half * Math.SQRT2;

  for (let v = 0; v < n; v++) {
    const kOff = v * n;
    const sv = (v + half) % n;
    const dv = sv - half;
    for (let u = 0; u < n; u++) {
      let re = 0;
      let im = 0;
      for (let y = 0; y < n; y++) {
        const idx = y * n + u;
        const c = cosT[kOff + y];
        const s = sinT[kOff + y];
        re += rowRe[idx] * c + rowIm[idx] * s;
        im += rowIm[idx] * c - rowRe[idx] * s;
      }
      const su = (u + half) % n;
      const du = su - half;
      const m = Math.hypot(re, im);
      const logMag = Math.log1p(m);
      mag[sv * n + su] = logMag;
      if (logMag > maxLog) maxLog = logMag;

      const r = Math.hypot(du, dv) / rMax;
      const e = m * m;
      if (du !== 0 || dv !== 0) {
        totalEnergy += e;
        if (r >= 0.45) highEnergy += e;
        else if (r >= 0.18) midEnergy += e;
        else lowEnergy += e;
      }
    }
  }

  const hasSignal = totalEnergy > 1e-6;
  return {
    size: n,
    logMagnitudes: mag,
    maxLog,
    highFreqRatio: hasSignal ? highEnergy / totalEnergy : 0,
    midFreqRatio: hasSignal ? midEnergy / totalEnergy : 0,
    lowFreqRatio: hasSignal ? lowEnergy / totalEnergy : 0,
  };
}

/** Build an N×N occlusion patch grid over [0, width) × [0, height). */
export function computeOcclusionGrid(gridSize = 4, width = INPUT_SIZE, height = INPUT_SIZE) {
  const n = Math.round(clamp(gridSize, 2, 7));
  const check = validateImageDimensions(width, height);
  if (!check.ok) throw new Error(check.error);
  const cells = [];
  for (let row = 0; row < n; row++) {
    const y0 = Math.round((row * check.height) / n);
    const y1 = Math.round(((row + 1) * check.height) / n);
    for (let col = 0; col < n; col++) {
      const x0 = Math.round((col * check.width) / n);
      const x1 = Math.round(((col + 1) * check.width) / n);
      cells.push({
        index: row * n + col,
        row,
        col,
        x: x0,
        y: y0,
        w: Math.max(1, x1 - x0),
        h: Math.max(1, y1 - y0),
        nx: x0 / check.width,
        ny: y0 / check.height,
        nw: (x1 - x0) / check.width,
        nh: (y1 - y0) / check.height,
      });
    }
  }
  return cells;
}

/**
 * Compute occlusion sensitivity per cell: masking this region changes target-class ("moire" or "clean")
 * probability; positive drop means the region strongly supports that prediction.
 */
export function computeOcclusionSaliency(baselineScore, targetLabel, cellRuns = []) {
  const base = Number.isFinite(Number(baselineScore)) ? Math.max(0, Number(baselineScore)) : 0;
  const target = String(targetLabel ?? "").trim().toLowerCase();
  const rows = cellRuns.map((run) => {
    const occScore = Number.isFinite(Number(run?.targetScore))
      ? Math.max(0, Number(run.targetScore))
      : 0;
    const drop = base - occScore;
    const occTop1 = String(run?.top1Label ?? "").trim().toLowerCase();
    const occTop1Score = Number.isFinite(Number(run?.top1Score)) ? Number(run.top1Score) : 0;
    return {
      ...run,
      targetScore: occScore,
      drop,
      top1Label: occTop1,
      top1Score: occTop1Score,
      labelFlipped: Boolean(target && occTop1 && occTop1 !== target),
    };
  });

  const maxAbsDrop = rows.reduce((m, r) => Math.max(m, Math.abs(r.drop)), 0);
  const maxPosDrop = rows.reduce((m, r) => Math.max(m, r.drop), 0);
  const scored = rows.map((r) => ({
    ...r,
    importance: maxPosDrop > 0
      ? Math.max(0, r.drop) / maxPosDrop
      : maxAbsDrop > 0
      ? Math.abs(r.drop) / maxAbsDrop
      : 0,
  }));

  const sorted = [...scored].sort((a, b) => b.drop - a.drop);
  const mostCritical = sorted[0] || null;
  const flipCount = scored.filter((r) => r.labelFlipped).length;
  const meanDrop = scored.length ? scored.reduce((s, r) => s + r.drop, 0) / scored.length : 0;

  return {
    targetLabel: target,
    baselineScore: base,
    maxPosDrop,
    meanDrop,
    flipCount,
    mostCritical,
    cells: scored,
  };
}

export const MOIRE_SWEEP_STEPS = Object.freeze([0, 0.2, 0.4, 0.6, 0.8, 1.0]);

export function summarizeMoireSweep(rows = []) {
  if (!rows.length) {
    return { count: 0, cleanStart: null, flipStrength: null, peakMoireScore: null };
  }
  const cleanStart = rows[0]?.analysis?.cleanScore ?? null;
  const flipRow = rows.find((r) => r.analysis?.isMoire);
  const peakMoireScore = rows.reduce((m, r) => Math.max(m, r.analysis?.moireScore ?? 0), 0);
  return {
    count: rows.length,
    cleanStart,
    flipStrength: flipRow ? flipRow.strength : null,
    peakMoireScore,
  };
}

/** Triage tier for KYC/invoice screening: "quarantine" | "review" | "clean". */
export function triageDocumentScreening(
  moireScore,
  quarantineThreshold = DEFAULT_QUARANTINE_THRESHOLD,
) {
  const m = Number(moireScore);
  const thresh = clamp(quarantineThreshold ?? DEFAULT_QUARANTINE_THRESHOLD, 0.2, 0.95);
  const reviewFloor = Math.max(0.1, thresh - DEFAULT_REVIEW_BAND);
  if (!Number.isFinite(m) || m >= thresh) return "quarantine";
  if (m >= reviewFloor) return "review";
  return "clean";
}

export function triageLabel(tier) {
  if (tier === "quarantine") return "Quarantined (Moire)";
  if (tier === "review") return "Needs Review";
  return "Authentic Clean";
}

export function filterBatchItems(
  items = [],
  { tier = "all", query = "", quarantineThreshold = DEFAULT_QUARANTINE_THRESHOLD } = {},
) {
  const q = String(query ?? "").trim().toLowerCase();
  const targetTier = String(tier || "all").toLowerCase();

  return (Array.isArray(items) ? items : []).filter((it) => {
    if (!it) return false;
    const isDone = it.state === "done" && it.analysis?.valid;
    const itemTier = isDone
      ? triageDocumentScreening(it.analysis.moireScore, quarantineThreshold)
      : null;
    if (targetTier !== "all") {
      if (!isDone || itemTier !== targetTier) return false;
    }
    if (!q) return true;
    const haystack = [
      it.name,
      it.domain,
      it.analysis?.top1?.label,
      itemTier ? triageLabel(itemTier) : "",
    ]
      .filter(Boolean)
      .join(" ")
      .toLowerCase();
    return haystack.includes(q);
  });
}

export function buildMoireHistogram(items = []) {
  const bins = [
    { id: "0-20", label: "0–20% moire", min: 0, max: 0.2, count: 0 },
    { id: "20-40", label: "20–40% moire", min: 0.2, max: 0.4, count: 0 },
    { id: "40-60", label: "40–60% moire", min: 0.4, max: 0.6, count: 0 },
    { id: "60-80", label: "60–80% moire", min: 0.6, max: 0.8, count: 0 },
    { id: "80-100", label: "80–100% moire", min: 0.8, max: 1.01, count: 0 },
  ];
  let total = 0;
  for (const it of Array.isArray(items) ? items : []) {
    if (it?.state !== "done" || !it?.analysis?.valid) continue;
    const s = clamp(it.analysis.moireScore, 0, 1);
    const bin = bins.find((b) => s >= b.min && s < b.max) || bins[bins.length - 1];
    bin.count += 1;
    total += 1;
  }
  return { bins, total };
}

export function aggregateBatch(items = [], quarantineThreshold = DEFAULT_QUARANTINE_THRESHOLD) {
  const done = items.filter((it) => it?.state === "done" && it?.analysis?.valid);
  let cleanCount = 0;
  let reviewCount = 0;
  let quarantineCount = 0;
  let sumMoire = 0;
  let sumMs = 0;

  for (const it of done) {
    const a = it.analysis;
    const tier = triageDocumentScreening(a.moireScore, quarantineThreshold);
    if (tier === "clean") cleanCount += 1;
    else if (tier === "review") reviewCount += 1;
    else quarantineCount += 1;
    sumMoire += a.moireScore;
    sumMs += Number(it.ms) || 0;
  }

  const n = done.length;
  return {
    count: n,
    cleanCount,
    reviewCount,
    quarantineCount,
    meanMoire: n ? sumMoire / n : null,
    meanMs: n ? Math.round(sumMs / n) : null,
  };
}

export const OVERVIEW_CSV_COLUMNS = Object.freeze([
  "rank",
  "label",
  "probability",
  "probability_pct",
]);

export const BATCH_CSV_COLUMNS = Object.freeze([
  "name",
  "verdict",
  "top1_label",
  "clean_pct",
  "moire_pct",
  "margin_pct",
  "entropy_bits",
  "latency_ms",
  "nan_count",
]);

export function buildBatchCsvRows(items = [], quarantineThreshold = DEFAULT_QUARANTINE_THRESHOLD) {
  const rows = [];
  for (const it of items) {
    if (it?.state !== "done" || !it?.analysis?.valid) continue;
    const a = it.analysis;
    const tier = triageDocumentScreening(a.moireScore, quarantineThreshold);
    rows.push({
      name: it.name || "document",
      verdict: triageLabel(tier),
      top1_label: a.top1?.label || "",
      clean_pct: (a.cleanScore * 100).toFixed(2),
      moire_pct: (a.moireScore * 100).toFixed(2),
      margin_pct: (a.margin * 100).toFixed(2),
      entropy_bits: a.entropyBits.toFixed(3),
      latency_ms: Math.round(Number(it.ms) || 0),
      nan_count: Number(it.nanCount) || 0,
    });
  }
  return rows;
}

/** Wild Stress Lab probes: real JPEG recompression, blur, downscale aliasing, LCD scanlines, localized moiré. */
export const WILD_PROBES = Object.freeze([
  Object.freeze({
    id: "baseline",
    label: "Source baseline",
    group: "baseline",
    kind: "baseline",
    note: "Unmodified selected source document (clean or moire-injected).",
    params: Object.freeze({}),
  }),
  Object.freeze({
    id: "jpeg-q25",
    label: "JPEG Recompression (q=0.25)",
    group: "codec",
    kind: "jpeg",
    note: "Real browser JPEG encode/decode at quality 0.25 (8×8 DCT blocking).",
    params: Object.freeze({ quality: 0.25 }),
  }),
  Object.freeze({
    id: "jpeg-q10",
    label: "Heavy JPEG (q=0.10)",
    group: "codec",
    kind: "jpeg",
    note: "Aggressive JPEG recompression testing whether DCT artifacts trigger false moire.",
    params: Object.freeze({ quality: 0.1 }),
  }),
  Object.freeze({
    id: "blur-2",
    label: "Gaussian Blur (2.0px)",
    group: "smoothing",
    kind: "blur",
    note: "Mild optical/low-pass blur testing whether smoothing hides moire stripes.",
    params: Object.freeze({ blurPx: 2.0 }),
  }),
  Object.freeze({
    id: "downscale-112",
    label: "Downscale 112px + Nearest",
    group: "aliasing",
    kind: "downscale",
    note: "Downscale to 112×112 then nearest-neighbor upsample back to 224×224.",
    params: Object.freeze({ targetPx: 112 }),
  }),
  Object.freeze({
    id: "scanlines-h",
    label: "Horizontal Scan-Lines",
    group: "display",
    kind: "scanlines",
    note: "Horizontal LCD/CRT raster band modulation without diagonal beat waves.",
    params: Object.freeze({ strength: 0.68, pitch: 3 }),
  }),
  Object.freeze({
    id: "localized-moire",
    label: "Localized Screen Glare",
    group: "localized",
    kind: "localized-moire",
    note: "Elliptical off-center moire patch covering ~30% of the page.",
    params: Object.freeze({ strength: 0.9, freq: 1.05 }),
  }),
]);

export function evaluateStressProbe(baselineAnalysis, probeAnalysis, spec) {
  const baseLabel = baselineAnalysis?.top1?.label || "";
  const probeLabel = probeAnalysis?.top1?.label || "";
  const baseMoire = baselineAnalysis?.moireScore ?? 0;
  const probeMoire = probeAnalysis?.moireScore ?? 0;
  const moireDelta = probeMoire - baseMoire;
  const flipped = Boolean(baseLabel && probeLabel && baseLabel !== probeLabel);
  return {
    id: spec.id,
    label: spec.label,
    group: spec.group,
    kind: spec.kind,
    baseLabel,
    probeLabel,
    baseMoire,
    probeMoire,
    probeClean: probeAnalysis?.cleanScore ?? 0,
    moireDelta,
    flipped,
    entropyBits: probeAnalysis?.entropyBits ?? 0,
  };
}

export function summarizeStressLab(rows = []) {
  const probes = rows.filter((r) => r.kind !== "baseline");
  const flipCount = probes.filter((r) => r.flipped).length;
  const meanAbsDelta = probes.length
    ? probes.reduce((s, r) => s + Math.abs(r.moireDelta), 0) / probes.length
    : null;
  const maxMoireRow = probes.length
    ? [...probes].sort((a, b) => b.probeMoire - a.probeMoire)[0]
    : null;
  return {
    count: rows.length,
    probeCount: probes.length,
    flipCount,
    meanAbsDelta,
    maxMoireRow,
  };
}

/** RFC 4180 CSV cell escaping with OWASP spreadsheet formula-injection neutralization. */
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

/** Format rows into RFC 4180 CSV, always emitting the explicit header row even on 0 rows. */
export function formatExportCsv(rows = [], columns = []) {
  const cols = Array.isArray(columns) ? columns : [];
  const header = cols.map(escapeCsvCell).join(",");
  const lines = [header];
  for (const row of Array.isArray(rows) ? rows : []) {
    lines.push(cols.map((c) => escapeCsvCell(row?.[c] ?? "")).join(","));
  }
  return lines.join("\r\n") + "\r\n";
}

export function formatExportJson(payload) {
  return JSON.stringify(
    {
      schema: "webai.document-moire-detector.v1",
      exportedAt: new Date().toISOString(),
      upstreamModel: UPSTREAM_MODEL,
      onnxRepo: ONNX_REPO,
      license: LICENSE_NAME,
      ...payload,
    },
    null,
    2,
  );
}
