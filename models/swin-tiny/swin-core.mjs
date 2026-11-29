// Swin-Tiny (Patch4 Window7 224) — pure, DOM-free domain logic, math, preset catalog,
// hierarchical window metadata, occlusion grid, quantization comparison, batch auto-tagging
// (tag filter + confidence histogram), perturbation suite, synset ambiguity audit, and
// formula-safe exports shared by all 5 routes, the Web Worker, and the Node unit test suite.
//
// Upstream: microsoft/swin-tiny-patch4-window7-224 (Apache-2.0)
// ONNX:     Xenova/swin-tiny-patch4-window7-224 (onnx/model_quantized.onnx, 32,321,076 B = 32.32 MB q8)
// Arch:     SwinForImageClassification — 4×4 patch partition, 7×7 shifted-window self-attention,
//           stages [2, 2, 6, 2], heads [3, 6, 12, 24], hidden sizes [96, 192, 384, 768],
//           spatial progression 56×56 → 28×28 → 14×14 → 7×7, ~28.3M params, 1,000 ImageNet-1k classes.

export const SLUG = "swin-tiny";
export const UPSTREAM_MODEL = "microsoft/swin-tiny-patch4-window7-224";
export const ONNX_REPO = "Xenova/swin-tiny-patch4-window7-224";
export const ONNX_FILE = "onnx/model_quantized.onnx";
export const TASK = "image-classification";
export const MODALITY = "vision";
export const FAMILY = "swin-tiny";
export const ARCHITECTURE =
  "SwinForImageClassification (4×4 patch partition, 7×7 shifted-window self-attention, stages [2, 2, 6, 2], heads [3, 6, 12, 24], dims [96, 192, 384, 768], ~28.3M params)";
export const IMAGE_PROCESSOR =
  "ViTFeatureExtractor (224×224 bicubic resize, rescale 1/255, mean [0.485, 0.456, 0.406], std [0.229, 0.224, 0.225])";
export const LICENSE_NAME = "Apache-2.0";
export const DEVICE = "wasm";
export const DTYPE = "q8";
export const Q8_BYTES = 32321076;
export const Q8_SIZE_MB = 32.32;
export const FP16_BYTES = 59409433;
export const FP16_SIZE_MB = 59.41;
export const FP32_BYTES = 116001399;
export const FP32_SIZE_MB = 116.0;
export const INPUT_SIZE = 224;
export const PATCH_SIZE = 4;
export const WINDOW_SIZE = 7;
export const MAX_PREP_EDGE = 448;
export const NUM_CLASSES = 1000;

export const DTYPE_OPTIONS = Object.freeze([
  Object.freeze({
    id: "q8",
    label: "q8 INT8 (32.32 MB · Default)",
    sizeMB: Q8_SIZE_MB,
    bytes: Q8_BYTES,
    file: "onnx/model_quantized.onnx",
  }),
  Object.freeze({
    id: "fp32",
    label: "fp32 Full (116.00 MB)",
    sizeMB: FP32_SIZE_MB,
    bytes: FP32_BYTES,
    file: "onnx/model.onnx",
  }),
  Object.freeze({
    id: "fp16",
    label: "fp16 Half (59.41 MB)",
    sizeMB: FP16_SIZE_MB,
    bytes: FP16_BYTES,
    file: "onnx/model_fp16.onnx",
  }),
]);

export function getDtypeOption(dtype) {
  const key = String(dtype || DTYPE).toLowerCase();
  return DTYPE_OPTIONS.find((opt) => opt.id === key) || DTYPE_OPTIONS[0];
}

// Swin-Tiny hierarchical stage geometry from Xenova/swin-tiny-patch4-window7-224 config.json.
export const SWIN_STAGES = Object.freeze([
  Object.freeze({
    stage: 1,
    name: "Patch Partition + Stage 1",
    resolution: 56,
    tokens: 3136,
    channels: 96,
    depth: 2,
    heads: 3,
    windowGrid: "8×8 windows of 7×7 tokens",
    receptiveNote: "4×4 px patches; local W-MSA + SW-MSA shifts by 3 tokens (12 px)",
  }),
  Object.freeze({
    stage: 2,
    name: "Patch Merging + Stage 2",
    resolution: 28,
    tokens: 784,
    channels: 192,
    depth: 2,
    heads: 6,
    windowGrid: "4×4 windows of 7×7 tokens",
    receptiveNote: "8×8 px effective tokens; 16 windows cover the whole 224×224 frame",
  }),
  Object.freeze({
    stage: 3,
    name: "Patch Merging + Stage 3",
    resolution: 14,
    tokens: 196,
    channels: 384,
    depth: 6,
    heads: 12,
    windowGrid: "2×2 windows of 7×7 tokens",
    receptiveNote: "16×16 px tokens; 6 shifted-window blocks mix cross-quadrant context",
  }),
  Object.freeze({
    stage: 4,
    name: "Patch Merging + Stage 4",
    resolution: 7,
    tokens: 49,
    channels: 768,
    depth: 2,
    heads: 24,
    windowGrid: "1×1 global 7×7 window",
    receptiveNote: "32×32 px tokens; single 7×7 window → LayerNorm → global pool → 1,000 logits",
  }),
]);

// Stage 1 of multi-model/: D-FINE Small Obj365 (reused ../../dfine-small-obj365/worker.js).
export const DFINE_UPSTREAM = "ustc-community/dfine-small-obj365";
export const DFINE_ONNX_REPO = "onnx-community/dfine_s_obj365-ONNX";
export const DFINE_SIZE_MB = 11.33;
export const DFINE_LICENSE = "Apache-2.0";
export const PIPELINE_SIZE_MB = 43.65;

export const DEFAULT_TOP_K = 5;
export const MIN_TOP_K = 3;
export const MAX_TOP_K = 10;

export const TRIAGE_DEFAULTS = Object.freeze({
  high: 0.55,
  low: 0.25,
});

// Verified rights-cleared assets from media/manifest.json & image-provenance/ledger.json.
export const PRESET_IMAGES = Object.freeze([
  Object.freeze({
    id: "obj-cat",
    label: "Domestic Cat",
    repoPath: "media/assets/obj-cat.jpg",
    alt: "A black-and-white domestic cat sitting on a sofa",
    width: 1200,
    height: 1600,
    creator: "Smirkybec",
    license: "CC-BY-SA-4.0",
    domain: "Animals",
  }),
  Object.freeze({
    id: "dog-outdoor",
    label: "Dog on Grass",
    repoPath: "media/assets/dog-outdoor.jpg",
    alt: "A dog standing outdoors on green grass",
    width: 1275,
    height: 978,
    creator: "Collins, Tudor Washington, 1898-1970, photographer",
    license: "CC-BY-4.0",
    domain: "Animals",
  }),
  Object.freeze({
    id: "food-pizza",
    label: "Pizza Plate",
    repoPath: "media/assets/food-pizza.jpg",
    alt: "A pizza on a round plate with a fork",
    width: 1280,
    height: 960,
    creator: "JIP",
    license: "CC-BY-SA-4.0",
    domain: "Food",
  }),
  Object.freeze({
    id: "bicycle-object",
    label: "Bicycle",
    repoPath: "media/assets/bicycle-object.jpg",
    alt: "A bicycle parked outdoors",
    width: 1600,
    height: 1200,
    creator: "Ingolfson",
    license: "Public-Domain",
    domain: "Vehicles",
  }),
  Object.freeze({
    id: "fashion-sneaker",
    label: "Canvas Sneaker",
    repoPath: "media/assets/fashion-sneaker.jpg",
    alt: "A white canvas sneaker photographed as a museum specimen",
    width: 960,
    height: 595,
    creator: "Daderot",
    license: "CC0-1.0",
    domain: "Objects",
  }),
  Object.freeze({
    id: "fruit-still-life",
    label: "Fruit Still Life",
    repoPath: "media/assets/fruit-still-life.jpg",
    alt: "Assorted fresh fruits and vegetables arranged in a still life",
    width: 1600,
    height: 1054,
    creator: "Scott Bauer, USDA",
    license: "Public-Domain",
    domain: "Food",
  }),
  Object.freeze({
    id: "food-sushi",
    label: "Sushi Platter",
    repoPath: "media/assets/food-sushi.jpg",
    alt: "Sushi rolls arranged on a plate",
    width: 1024,
    height: 768,
    creator: "Priscila Guimarães",
    license: "CC-BY-SA-2.0",
    domain: "Food",
  }),
  Object.freeze({
    id: "obj-room",
    label: "Bedroom Interior",
    repoPath: "media/assets/obj-room.jpg",
    alt: "A furnished bedroom interior with framed art and pillows",
    width: 1280,
    height: 854,
    creator: "Sgerbic",
    license: "CC-BY-SA-4.0",
    domain: "Interiors",
  }),
  Object.freeze({
    id: "city-street",
    label: "Street Scene",
    repoPath: "media/assets/city-street.jpg",
    alt: "Narrow historic street scene with parked cars and pedestrians",
    width: 1063,
    height: 1600,
    creator: "Ken & Nyetta",
    license: "CC-BY-2.0",
    domain: "Scenes",
  }),
  Object.freeze({
    id: "mountain-landscape",
    label: "Alpine Peaks",
    repoPath: "media/assets/mountain-landscape.jpg",
    alt: "Snow-capped mountain peaks above an alpine valley",
    width: 1600,
    height: 893,
    creator: "KennyOMG",
    license: "CC-BY-SA-3.0",
    domain: "Landscapes",
  }),
]);

export const MULTI_MODEL_PRESETS = Object.freeze([
  PRESET_IMAGES[0], // obj-cat
  PRESET_IMAGES[1], // dog-outdoor
  PRESET_IMAGES[2], // food-pizza
  PRESET_IMAGES[3], // bicycle-object
  PRESET_IMAGES[5], // fruit-still-life
  PRESET_IMAGES[7], // obj-room
  PRESET_IMAGES[8], // city-street
  PRESET_IMAGES[4], // fashion-sneaker
]);

export function findPreset(id) {
  return PRESET_IMAGES.find((p) => p.id === id) || null;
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

/** Shannon entropy in bits over a probability vector (normalised if rawSum > 0). */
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

/**
 * Parse raw Transformers.js `image-classification` output into ranked predictions, real nanCount,
 * top-1 vs top-2 margin, top-5 cumulative probability mass, and Shannon entropy.
 */
export function analyzeClassification(rawScores, { topK = DEFAULT_TOP_K } = {}) {
  const k = Math.round(clamp(topK, 1, NUM_CLASSES));
  const list = Array.isArray(rawScores?.[0])
    ? rawScores[0]
    : Array.isArray(rawScores)
    ? rawScores
    : [];

  let nanCount = 0;
  const valid = [];
  for (const item of list) {
    const score = Number(item?.score);
    const label = String(item?.label ?? "").trim();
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
  const margin = top1 && top2 ? Math.max(0, top1.score - top2.score) : top1 ? top1.score : 0;
  const rawSum = valid.reduce((acc, item) => acc + item.score, 0);
  const top5Mass = valid.slice(0, 5).reduce((acc, item) => acc + item.score, 0);
  const entropyBits = shannonEntropyBits(valid);

  return {
    valid: valid.length > 0,
    top: valid.slice(0, k),
    all: valid,
    top1,
    top2,
    margin,
    rawSum,
    top5Mass,
    entropyBits,
    nanCount,
  };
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

/** Build an N×N occlusion patch grid over [0, width) × [0, height). */
export function computeOcclusionGrid(gridSize = 4, width = INPUT_SIZE, height = INPUT_SIZE) {
  const n = Math.round(clamp(gridSize, 2, 8));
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
 * Compute occlusion saliency per grid cell: positive drop = masking this 56×56 region
 * (one Stage-2 7×7 window / four Stage-1 7×7 windows) lowers the target class probability.
 */
export function computeOcclusionSaliency(baselineScore, targetLabel, cellRuns = []) {
  const base = Number.isFinite(Number(baselineScore)) ? Math.max(0, Number(baselineScore)) : 0;
  const target = String(targetLabel ?? "").trim();
  const rows = cellRuns.map((run) => {
    const occScore = Number.isFinite(Number(run?.targetScore))
      ? Math.max(0, Number(run.targetScore))
      : 0;
    const drop = base - occScore;
    const relDrop = base > 0 ? drop / base : 0;
    const occTop1 = String(run?.top1Label ?? "").trim();
    const occTop1Score = Number.isFinite(Number(run?.top1Score)) ? Number(run.top1Score) : 0;
    return {
      ...run,
      targetScore: occScore,
      drop,
      relDrop,
      top1Label: occTop1,
      top1Score: occTop1Score,
      labelFlipped: Boolean(target && occTop1 && occTop1.toLowerCase() !== target.toLowerCase()),
    };
  });

  const maxPosDrop = rows.reduce((m, r) => Math.max(m, r.drop), 0);
  const scored = rows.map((r) => ({
    ...r,
    importance: maxPosDrop > 0 ? Math.max(0, r.drop) / maxPosDrop : 0,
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

/** Compare two dtype runs (e.g. q8 vs fp32/fp16) on top-1 agreement, probability shift, and latency ratio. */
export function compareQuantRuns(baseRun, altRun) {
  const baseA = baseRun?.analysis;
  const altA = altRun?.analysis;
  if (!baseA?.valid || !altA?.valid || !baseA.top1 || !altA.top1) return null;

  const baseTop1 = baseA.top1;
  const altTop1 = altA.top1;
  const top1Match = baseTop1.label.toLowerCase() === altTop1.label.toLowerCase();
  const baseScoreInAlt = findLabelScore(altA.all, baseTop1.label);
  const top1ScoreDelta = altTop1.score - baseTop1.score;
  const targetProbShift = baseScoreInAlt - baseTop1.score;

  const unionLabels = new Set([
    ...baseA.top.map((x) => x.label.toLowerCase()),
    ...altA.top.map((x) => x.label.toLowerCase()),
  ]);
  let l1Diff = 0;
  for (const lbl of unionLabels) {
    l1Diff += Math.abs(findLabelScore(baseA.all, lbl) - findLabelScore(altA.all, lbl));
  }

  const baseMs = Number(baseRun.ms) || 0;
  const altMs = Number(altRun.ms) || 0;
  const speedup = baseMs > 0 && altMs > 0 ? altMs / baseMs : null;

  return {
    baseDtype: baseRun.dtype || "q8",
    altDtype: altRun.dtype || "fp32",
    top1Match,
    baseTop1Label: baseTop1.label,
    baseTop1Score: baseTop1.score,
    altTop1Label: altTop1.label,
    altTop1Score: altTop1.score,
    top1ScoreDelta,
    targetProbShift,
    topKL1Diff: l1Diff,
    baseEntropyBits: baseA.entropyBits,
    altEntropyBits: altA.entropyBits,
    baseMs,
    altMs,
    speedup,
  };
}

/** Triage tier for stock-photo batch auto-tagging: "high" | "ambiguous" | "low". */
export function triageClassification(top1Score, thresholds = TRIAGE_DEFAULTS) {
  const s = Number(top1Score);
  const high = clamp(thresholds?.high ?? TRIAGE_DEFAULTS.high, 0.05, 0.99);
  const low = clamp(thresholds?.low ?? TRIAGE_DEFAULTS.low, 0.01, high - 0.01);
  if (!Number.isFinite(s) || s < low) return "low";
  if (s >= high) return "high";
  return "ambiguous";
}

export function triageLabel(tier) {
  if (tier === "high") return "High";
  if (tier === "ambiguous") return "Ambiguous";
  return "Low";
}

/** Extract individual comma-separated ImageNet synset tags from a label string. */
export function splitSynsetTags(label) {
  return String(label ?? "")
    .split(",")
    .map((s) => s.trim())
    .filter(Boolean);
}

/** Filter batch queue items by confidence tier and tag/filename search query. */
export function filterBatchItems(
  items = [],
  { tier = "all", query = "", thresholds = TRIAGE_DEFAULTS } = {},
) {
  const q = String(query ?? "").trim().toLowerCase();
  const targetTier = String(tier || "all").toLowerCase();

  return (Array.isArray(items) ? items : []).filter((it) => {
    if (!it) return false;
    const isDone = it.state === "done" && it.analysis?.valid && it.analysis?.top1;
    const itemTier = isDone ? triageClassification(it.analysis.top1.score, thresholds) : null;
    if (targetTier !== "all") {
      if (!isDone || itemTier !== targetTier) return false;
    }
    if (!q) return true;
    const haystack = [
      it.name,
      it.analysis?.top1?.label,
      ...(it.analysis?.top || []).map((x) => x.label),
    ]
      .filter(Boolean)
      .join(" ")
      .toLowerCase();
    return haystack.includes(q);
  });
}

/** Build a 5-bin confidence histogram (0–20%, 20–40%, 40–60%, 60–80%, 80–100%) over completed items. */
export function buildConfidenceHistogram(items = []) {
  const bins = [
    { id: "0-20", label: "0–20%", min: 0, max: 0.2, count: 0 },
    { id: "20-40", label: "20–40%", min: 0.2, max: 0.4, count: 0 },
    { id: "40-60", label: "40–60%", min: 0.4, max: 0.6, count: 0 },
    { id: "60-80", label: "60–80%", min: 0.6, max: 0.8, count: 0 },
    { id: "80-100", label: "80–100%", min: 0.8, max: 1.01, count: 0 },
  ];
  let total = 0;
  for (const it of Array.isArray(items) ? items : []) {
    if (it?.state !== "done" || !it?.analysis?.valid || !it?.analysis?.top1) continue;
    const s = clamp(it.analysis.top1.score, 0, 1);
    const bin = bins.find((b) => s >= b.min && s < b.max) || bins[bins.length - 1];
    bin.count += 1;
    total += 1;
  }
  return { bins, total };
}

/** Count distinct top-1 ImageNet tags across completed batch items, sorted by frequency. */
export function collectTagCounts(items = []) {
  const counts = new Map();
  for (const it of Array.isArray(items) ? items : []) {
    if (it?.state !== "done" || !it?.analysis?.valid || !it?.analysis?.top1) continue;
    const label = it.analysis.top1.label;
    counts.set(label, (counts.get(label) || 0) + 1);
  }
  return [...counts.entries()]
    .map(([label, count]) => ({ label, count }))
    .sort((a, b) => b.count - a.count || a.label.localeCompare(b.label));
}

export function aggregateBatch(items = [], thresholds = TRIAGE_DEFAULTS) {
  const done = items.filter((it) => it?.state === "done" && it?.analysis?.valid);
  let highCount = 0;
  let ambiguousCount = 0;
  let lowCount = 0;
  let sumTop1 = 0;
  let sumEntropy = 0;
  let sumMs = 0;
  const classes = new Set();

  for (const it of done) {
    const a = it.analysis;
    const tier = triageClassification(a.top1.score, thresholds);
    if (tier === "high") highCount += 1;
    else if (tier === "ambiguous") ambiguousCount += 1;
    else lowCount += 1;
    sumTop1 += a.top1.score;
    sumEntropy += a.entropyBits;
    sumMs += Number(it.ms) || 0;
    classes.add(a.top1.label);
  }

  const n = done.length;
  return {
    count: n,
    highCount,
    ambiguousCount,
    lowCount,
    meanTop1: n ? sumTop1 / n : null,
    meanEntropyBits: n ? sumEntropy / n : null,
    meanMs: n ? Math.round(sumMs / n) : null,
    uniqueTop1Count: classes.size,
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
  "top1_label",
  "top1_confidence_pct",
  "top2_label",
  "top3_label",
  "margin_pct",
  "entropy_bits",
  "triage",
  "latency_ms",
  "nan_count",
]);

export function buildBatchCsvRows(items = [], thresholds = TRIAGE_DEFAULTS) {
  const rows = [];
  for (const it of items) {
    if (it?.state !== "done" || !it?.analysis?.valid) continue;
    const a = it.analysis;
    const tier = triageClassification(a.top1.score, thresholds);
    rows.push({
      name: it.name || "image",
      top1_label: a.top1.label,
      top1_confidence_pct: (a.top1.score * 100).toFixed(2),
      top2_label: a.top2?.label || "",
      top3_label: a.top?.[2]?.label || "",
      margin_pct: (a.margin * 100).toFixed(2),
      entropy_bits: a.entropyBits.toFixed(3),
      triage: triageLabel(tier),
      latency_ms: Math.round(Number(it.ms) || 0),
      nan_count: Number(it.nanCount) || 0,
    });
  }
  return rows;
}

/** Center-square crop region for Swin 224×224 framing tests (e.g. tight 60% center crop). */
export function computeCenterCropRect(width, height, pct = 1) {
  const check = validateImageDimensions(width, height);
  if (!check.ok) throw new Error(check.error);
  const ratio = clamp(pct, 0.25, 1);
  if (ratio >= 0.999) {
    return { x: 0, y: 0, w: check.width, h: check.height };
  }
  const minSide = Math.min(check.width, check.height);
  const side = Math.max(1, Math.round(minSide * ratio));
  return {
    x: Math.round((check.width - side) / 2),
    y: Math.round((check.height - side) / 2),
    w: side,
    h: side,
  };
}

/** Perturbation suite probing Swin-Tiny window boundaries, rotation, crop, mirror, and corruptions. */
export const PERTURBATION_SPECS = Object.freeze([
  Object.freeze({
    id: "clean",
    label: "Clean baseline",
    group: "baseline",
    kind: "clean",
    params: Object.freeze({}),
  }),
  Object.freeze({
    id: "rot-90",
    label: "Rotation 90°",
    group: "rotation",
    kind: "rotate",
    params: Object.freeze({ rotateDeg: 90 }),
  }),
  Object.freeze({
    id: "rot-180",
    label: "Rotation 180°",
    group: "rotation",
    kind: "rotate",
    params: Object.freeze({ rotateDeg: 180 }),
  }),
  Object.freeze({
    id: "center-crop-60",
    label: "Center Crop 60%",
    group: "crop",
    kind: "crop",
    params: Object.freeze({ cropPct: 0.6 }),
  }),
  Object.freeze({
    id: "mirror-h",
    label: "Horizontal Mirror",
    group: "symmetry",
    kind: "mirror",
    params: Object.freeze({ mirrorH: true }),
  }),
  Object.freeze({
    id: "shift-w14",
    label: "Window-Shift +14px",
    group: "window",
    kind: "shift",
    params: Object.freeze({ dx: 14, dy: 14 }),
  }),
  Object.freeze({
    id: "blur-3",
    label: "Blur (3px)",
    group: "corruption",
    kind: "filter",
    params: Object.freeze({ blur: 3 }),
  }),
  Object.freeze({
    id: "low-light",
    label: "Low-Light (42%)",
    group: "corruption",
    kind: "filter",
    params: Object.freeze({ brightness: 42, contrast: 90 }),
  }),
  Object.freeze({
    id: "high-contrast",
    label: "High Contrast (185%)",
    group: "corruption",
    kind: "filter",
    params: Object.freeze({ contrast: 185, brightness: 108 }),
  }),
]);

export function buildPerturbationFilter(params = {}) {
  const parts = [];
  if (params.brightness != null && Number(params.brightness) !== 100) {
    parts.push(`brightness(${clamp(params.brightness, 20, 220)}%)`);
  }
  if (params.contrast != null && Number(params.contrast) !== 100) {
    parts.push(`contrast(${clamp(params.contrast, 20, 240)}%)`);
  }
  if (params.blur != null && Number(params.blur) > 0) {
    parts.push(`blur(${clamp(params.blur, 0, 12)}px)`);
  }
  if (params.grayscale != null && Number(params.grayscale) > 0) {
    parts.push(`grayscale(${clamp(params.grayscale, 0, 100)}%)`);
  }
  return parts.length ? parts.join(" ") : "none";
}

export function describePerturbation(spec) {
  if (!spec || spec.kind === "clean") return "none (224×224)";
  const p = spec.params || {};
  if (spec.kind === "rotate") return `rotate(${p.rotateDeg}°)`;
  if (spec.kind === "crop") return `center-crop(${Math.round((p.cropPct || 0.6) * 100)}%)`;
  if (spec.kind === "mirror") return "scaleX(-1) horizontal flip";
  if (spec.kind === "shift") return `translate(+${p.dx}px, +${p.dy}px) [½ Stage-2 window]`;
  return buildPerturbationFilter(p);
}

export function evaluatePerturbation(baselineAnalysis, perturbedAnalysis, spec) {
  const baseTop1 = baselineAnalysis?.top1 || { label: "", score: 0 };
  const pertTop1 = perturbedAnalysis?.top1 || { label: "", score: 0 };
  const targetScoreInPerturbed = findLabelScore(perturbedAnalysis?.all || [], baseTop1.label);
  const probShift = targetScoreInPerturbed - baseTop1.score;
  const retentionPct = baseTop1.score > 0 ? (targetScoreInPerturbed / baseTop1.score) * 100 : 0;
  const rankFlipped = Boolean(baseTop1.label && pertTop1.label) &&
    baseTop1.label.toLowerCase() !== pertTop1.label.toLowerCase();

  return {
    id: spec.id,
    label: spec.label,
    group: spec.group,
    kind: spec.kind,
    transform: describePerturbation(spec),
    top1Label: pertTop1.label,
    top1Score: pertTop1.score,
    baselineLabel: baseTop1.label,
    baselineScore: baseTop1.score,
    targetScoreInPerturbed,
    probShift,
    retentionPct,
    labelMatch: !rankFlipped,
    rankFlipped,
    entropyBits: perturbedAnalysis?.entropyBits ?? 0,
  };
}

export function summarizeStressSuite(rows = []) {
  const nonBase = rows.filter((r) => r.kind !== "clean");
  const meanRetentionPct = nonBase.length
    ? nonBase.reduce((s, r) => s + (Number(r.retentionPct) || 0), 0) / nonBase.length
    : null;
  const meanAbsShift = nonBase.length
    ? nonBase.reduce((s, r) => s + Math.abs(Number(r.probShift) || 0), 0) / nonBase.length
    : null;
  const flipCount = nonBase.filter((r) => r.rankFlipped).length;
  const worst = nonBase.length
    ? [...nonBase].sort((a, b) => a.retentionPct - b.retentionPct)[0]
    : null;

  return {
    count: rows.length,
    nonBaseCount: nonBase.length,
    meanRetentionPct,
    meanAbsShift,
    flipCount,
    worstRow: worst,
  };
}

/**
 * Audit top-5 ImageNet synset ambiguity: measures top-1 vs top-2 margin, top-5 cumulative mass,
 * runner-up competition ratio, and synonym/sibling token overlap across the top-5 synsets.
 */
export function analyzeSynsetAmbiguity(analysis) {
  if (!analysis?.valid || !analysis.top?.length) return null;
  const top5 = analysis.top.slice(0, 5);
  const top1 = top5[0];
  const top2 = top5[1] || null;
  const top1Tokens = new Set(
    top1.label.toLowerCase().split(/[\s,/-]+/).filter((w) => w.length >= 3),
  );

  const competitors = top5.slice(1).map((item, idx) => {
    const tokens = item.label.toLowerCase().split(/[\s,/-]+/).filter((w) => w.length >= 3);
    const shared = tokens.filter((t) => top1Tokens.has(t));
    const ratio = top1.score > 0 ? item.score / top1.score : 0;
    return {
      rank: idx + 2,
      label: item.label,
      score: item.score,
      ratioToTop1: ratio,
      gapFromTop1: Math.max(0, top1.score - item.score),
      sharedTerms: [...new Set(shared)],
      relation: shared.length > 0 ? "Semantic sibling synset" : "Distinct competing synset",
    };
  });

  const siblingCount = competitors.filter((c) => c.sharedTerms.length > 0).length;
  const margin = analysis.margin;
  const status = margin >= 0.35
    ? "Decisive synset separation"
    : margin >= 0.12
    ? "Moderate sibling competition"
    : "High ImageNet synset ambiguity";

  return {
    top1Label: top1.label,
    top1Score: top1.score,
    top2Label: top2?.label || "",
    top2Score: top2?.score || 0,
    margin,
    top5Mass: analysis.top5Mass ?? top5.reduce((s, x) => s + x.score, 0),
    entropyBits: analysis.entropyBits,
    siblingCount,
    status,
    competitors,
  };
}

/** Expand a D-FINE detection box slightly while clamping within [0, imgW] × [0, imgH]. */
export function expandCropBox(box, imgW, imgH, padRatio = 0.08) {
  const check = validateImageDimensions(imgW, imgH);
  if (!check.ok || !box) return null;
  const xmin = clamp(box.xmin, 0, check.width);
  const ymin = clamp(box.ymin, 0, check.height);
  const xmax = clamp(box.xmax, xmin, check.width);
  const ymax = clamp(box.ymax, ymin, check.height);
  const bw = xmax - xmin;
  const bh = ymax - ymin;
  if (bw < 2 || bh < 2) return null;
  const padX = bw * clamp(padRatio, 0, 0.5);
  const padY = bh * clamp(padRatio, 0, 0.5);
  const x = Math.max(0, Math.floor(xmin - padX));
  const y = Math.max(0, Math.floor(ymin - padY));
  const x2 = Math.min(check.width, Math.ceil(xmax + padX));
  const y2 = Math.min(check.height, Math.ceil(ymax + padY));
  return {
    x,
    y,
    w: Math.max(1, x2 - x),
    h: Math.max(1, y2 - y),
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
      schema: "webai.swin-tiny.v1",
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
