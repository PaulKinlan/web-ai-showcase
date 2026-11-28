// Pure, deterministic core math, preprocessing, datasets, metrics, and formula-safe exporters
// for NVIDIA Kumo Tabular Small (nvidia/Kumo-Tabular -> onnx-community/kumo-tabular-small-classifier-ONNX).
//
// Zero DOM / Worker / ORT dependencies so every function is unit-testable in Node and reusable
// across worker.js, kumo.js, and all 5 showcase routes.
//
// Exact ONNX tensor contract (grounded in conversion/fixtures.py & live Chrome verification):
//   Inputs:
//     x                [R_context + R_query, C] float32 (context rows first, then query rows)
//     y_context        [R_context]              int32   class codes 0..K-1 (2 <= K <= 10)
//     categorical_mask [C]                      bool    true for columns derived from categorical features
//   Output:
//     logits           [R_query, 10]            float32 — ALWAYS slice first K columns before softmax!
//
// License: OpenMDW-1.1 (NVIDIA Open Model Data & Weights License Agreement, version 1.1;
//          Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES).

export const UPSTREAM_REPO = "nvidia/Kumo-Tabular";
export const MODEL_REPO = "onnx-community/kumo-tabular-small-classifier-ONNX";
export const MODEL_ONNX_FILE = "onnx/model.onnx";
export const MODEL_DATA_FILE = "onnx/model.onnx_data";
export const MODEL_ONNX_BYTES = 6015900;
export const MODEL_DATA_BYTES = 109797888;
export const MODEL_TOTAL_BYTES = MODEL_ONNX_BYTES + MODEL_DATA_BYTES; // 115,813,788 B (115.81 MB)
export const MODEL_SIZE_MB = 115.8;

export const MAX_CLASSES = 10;
export const MAX_COLUMNS = 500;
export const MIN_CONTEXT_ROWS = 2;
export const MIN_TOTAL_ROWS = 4;
export const LOGIT_WIDTH = 10;
export const STD_EPS = 1e-6;
export const HARD_CLIP = 100.0;
export const SIGMA_CLIP = 4.0;

export const LICENSE_NAME = "OpenMDW-1.1";
export const LICENSE_FULL =
  "OpenMDW License Agreement, version 1.1 (OpenMDW-1.1) — Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES";

// Deterministic PRNG (Mulberry32) so presets, splits, and tests are 100% reproducible.
export function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function gaussianRng(rng) {
  const u1 = Math.max(1e-12, rng());
  const u2 = rng();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

export function isMissingCell(v) {
  if (v === null || v === undefined) return true;
  if (typeof v === "number") return !Number.isFinite(v);
  if (typeof v === "boolean") return false;
  const s = String(v).trim();
  if (!s) return true;
  const low = s.toLowerCase();
  return low === "nan" || low === "null" || low === "none" || low === "na" || low === "n/a" || low === "?";
}

function parseNumericCell(v) {
  if (isMissingCell(v)) return Number.NaN;
  if (typeof v === "number") return Number.isFinite(v) ? v : Number.NaN;
  if (typeof v === "boolean") return Number.NaN;
  const s = String(v).trim();
  if (!s) return Number.NaN;
  const n = Number(s);
  return Number.isFinite(n) ? n : Number.NaN;
}

/**
 * Infer whether each feature column is "numerical" or "categorical" from context rows.
 * A column is numerical when >= 80% of its non-missing values parse as finite numbers.
 */
export function inferColumnTypes(rows, featureNames) {
  const result = {};
  for (const name of featureNames) {
    let nonMissing = 0;
    let numeric = 0;
    for (const row of rows) {
      const val = row?.[name];
      if (isMissingCell(val)) continue;
      nonMissing++;
      if (Number.isFinite(parseNumericCell(val))) numeric++;
    }
    result[name] = nonMissing > 0 && numeric / nonMissing >= 0.8 ? "numerical" : "categorical";
  }
  return result;
}

function clamp(v, lo, hi) {
  if (v < lo) return lo;
  if (v > hi) return hi;
  return v;
}

/**
 * Apply Kumo's deterministic numerical processor to a 1D float64 array where indices [0..Rc-1]
 * are context rows and [Rc..R-1] are query rows.
 * Pipeline (mirrors conversion/fixtures.py):
 *   1) DropConstantColumns (checked strictly on finite context rows)
 *   2) Standardize(eps=1e-6) using ONLY context-row mean & std; missing values impute to 0.0 (context mean)
 *   3) Clip(-100, 100)
 *   4) ClipSigma(threshold=4.0) using clipped context mean/std (equivalently [-4, 4] on standardized scale)
 */
function processNumericColumn(rawValues, contextCount) {
  let sum = 0;
  let count = 0;
  let minVal = Infinity;
  let maxVal = -Infinity;
  let missingContext = 0;
  for (let i = 0; i < contextCount; i++) {
    const v = rawValues[i];
    if (Number.isFinite(v)) {
      sum += v;
      count++;
      if (v < minVal) minVal = v;
      if (v > maxVal) maxVal = v;
    } else {
      missingContext++;
    }
  }
  if (count === 0 || maxVal - minVal <= 1e-12) {
    return { dropped: true, reason: count === 0 ? "all-missing" : "constant" };
  }

  const mean0 = sum / count;
  let sumSq0 = 0;
  for (let i = 0; i < contextCount; i++) {
    const v = rawValues[i];
    if (Number.isFinite(v)) {
      const d = v - mean0;
      sumSq0 += d * d;
    }
  }
  const std0 = Math.sqrt(sumSq0 / count);
  if (std0 <= 1e-12) {
    return { dropped: true, reason: "constant" };
  }
  const denom0 = Math.sqrt(std0 * std0 + STD_EPS);

  const total = rawValues.length;
  const stage1 = new Float64Array(total);
  let clipped100Count = 0;
  for (let i = 0; i < total; i++) {
    const v = rawValues[i];
    if (!Number.isFinite(v)) {
      stage1[i] = 0.0;
    } else {
      const z = (v - mean0) / denom0;
      const c = clamp(z, -HARD_CLIP, HARD_CLIP);
      if (c !== z) clipped100Count++;
      stage1[i] = c;
    }
  }

  // Recompute context mean/std after [-100, 100] hard clip for exact ClipSigma(4.0) bounds
  let sum1 = 0;
  for (let i = 0; i < contextCount; i++) sum1 += stage1[i];
  const mean1 = sum1 / contextCount;
  let sumSq1 = 0;
  for (let i = 0; i < contextCount; i++) {
    const d = stage1[i] - mean1;
    sumSq1 += d * d;
  }
  const std1 = Math.sqrt(sumSq1 / contextCount);
  const sigmaLo = std1 > 1e-12 ? Math.max(-SIGMA_CLIP, mean1 - SIGMA_CLIP * std1) : -SIGMA_CLIP;
  const sigmaHi = std1 > 1e-12 ? Math.min(SIGMA_CLIP, mean1 + SIGMA_CLIP * std1) : SIGMA_CLIP;

  const out = new Float32Array(total);
  let sigmaClippedCount = 0;
  for (let i = 0; i < total; i++) {
    const c = clamp(stage1[i], sigmaLo, sigmaHi);
    if (c !== stage1[i]) sigmaClippedCount++;
    out[i] = c;
  }

  return {
    dropped: false,
    values: out,
    mean: mean0,
    std: std0,
    min: minVal,
    max: maxVal,
    missingContext,
    clipped100Count,
    sigmaClippedCount,
  };
}

/**
 * Prepare exact Kumo Tabular Small ONNX input tensors from raw context & query tables.
 *
 * Strictly computes all statistics (mean, std, category vocabulary, constant-column check)
 * from CONTEXT rows ONLY to guarantee zero data leakage from query rows.
 */
export function prepareKumoTensors({
  contextRows,
  yContextLabels,
  queryRows,
  featureColumns = null,
  columnTypes = null,
  classNames = null,
} = {}) {
  if (!Array.isArray(contextRows) || contextRows.length < MIN_CONTEXT_ROWS) {
    throw new Error(`Kumo Tabular requires at least ${MIN_CONTEXT_ROWS} labeled context rows.`);
  }
  if (!Array.isArray(queryRows) || queryRows.length < 1) {
    throw new Error("Kumo Tabular requires at least 1 query row.");
  }
  if (!Array.isArray(yContextLabels) || yContextLabels.length !== contextRows.length) {
    throw new Error("yContextLabels length must match contextRows length.");
  }

  const contextCount = contextRows.length;
  const queryCount = queryRows.length;
  const totalRows = contextCount + queryCount;
  if (totalRows < MIN_TOTAL_ROWS) {
    throw new Error(
      `Kumo Tabular ONNX graph requires at least ${MIN_TOTAL_ROWS} combined context+query rows (got ${totalRows}).`,
    );
  }

  // Resolve sorted class vocabulary (max 10 classes)
  const labelStrings = yContextLabels.map((v) => String(v ?? "").trim());
  if (labelStrings.some((s) => !s)) {
    throw new Error("Context target labels contain empty or missing entries.");
  }
  let classes;
  if (Array.isArray(classNames) && classNames.length >= 2) {
    classes = [...new Set(classNames.map((c) => String(c).trim()).filter(Boolean))];
    for (const lbl of labelStrings) {
      if (!classes.includes(lbl)) classes.push(lbl);
    }
  } else {
    classes = [...new Set(labelStrings)].sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));
  }
  if (classes.length < 2) {
    throw new Error("Classification requires at least 2 distinct classes in the context rows.");
  }
  if (classes.length > MAX_CLASSES) {
    throw new Error(
      `Kumo Tabular Small classifier supports at most ${MAX_CLASSES} classes (found ${classes.length}).`,
    );
  }
  const classToId = new Map(classes.map((c, idx) => [c, idx]));
  const yContext = new Int32Array(contextCount);
  for (let i = 0; i < contextCount; i++) {
    yContext[i] = classToId.get(labelStrings[i]);
  }

  const candidateCols = Array.isArray(featureColumns) && featureColumns.length
    ? featureColumns.slice()
    : Object.keys(contextRows[0] || {});
  if (!candidateCols.length) {
    throw new Error("No feature columns provided.");
  }

  const inferred = inferColumnTypes(contextRows, candidateCols);
  const resolvedTypes = {};
  for (const col of candidateCols) {
    resolvedTypes[col] = columnTypes?.[col] === "categorical" || columnTypes?.[col] === "numerical"
      ? columnTypes[col]
      : inferred[col];
  }

  const allRows = [...contextRows, ...queryRows];
  const keptCols = [];
  const droppedColumns = [];
  const columnStats = [];

  for (const colName of candidateCols) {
    if (keptCols.length >= MAX_COLUMNS) break;
    const kind = resolvedTypes[colName];

    if (kind === "categorical") {
      // AlignCategories(sort_by="value") on context rows only
      const catSet = new Set();
      for (let r = 0; r < contextCount; r++) {
        const v = contextRows[r]?.[colName];
        if (!isMissingCell(v)) catSet.add(String(v).trim());
      }
      const categories = [...catSet].sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));
      if (categories.length <= 1) {
        droppedColumns.push({ name: colName, type: "categorical", reason: categories.length === 0 ? "all-missing" : "constant" });
        continue;
      }
      const catToCode = new Map(categories.map((cat, idx) => [cat, idx]));
      const rawCodes = new Float64Array(totalRows);
      for (let r = 0; r < totalRows; r++) {
        const v = allRows[r]?.[colName];
        if (isMissingCell(v)) {
          rawCodes[r] = Number.NaN;
        } else {
          const code = catToCode.get(String(v).trim());
          rawCodes[r] = code === undefined ? Number.NaN : code;
        }
      }
      const proc = processNumericColumn(rawCodes, contextCount);
      if (proc.dropped) {
        droppedColumns.push({ name: colName, type: "categorical", reason: proc.reason });
        continue;
      }
      keptCols.push({ name: colName, isCategorical: true, values: proc.values });
      columnStats.push({
        name: colName,
        type: "categorical",
        cardinality: categories.length,
        categories: categories.slice(0, 12),
        mean: proc.mean,
        std: proc.std,
        missingContext: proc.missingContext,
        sigmaClippedCount: proc.sigmaClippedCount,
      });

      // AddCategoryCounts(min_cardinality=50) mirrors conversion/fixtures.py for high-cardinality columns
      if (categories.length >= 50 && keptCols.length < MAX_COLUMNS) {
        const counts = new Map();
        for (let r = 0; r < contextCount; r++) {
          const v = contextRows[r]?.[colName];
          if (!isMissingCell(v)) {
            const key = String(v).trim();
            counts.set(key, (counts.get(key) || 0) + 1);
          }
        }
        const rawCounts = new Float64Array(totalRows);
        for (let r = 0; r < totalRows; r++) {
          const v = allRows[r]?.[colName];
          rawCounts[r] = isMissingCell(v) ? Number.NaN : (counts.get(String(v).trim()) || 0);
        }
        const countProc = processNumericColumn(rawCounts, contextCount);
        if (!countProc.dropped) {
          keptCols.push({ name: `${colName}__count`, isCategorical: false, values: countProc.values });
          columnStats.push({
            name: `${colName}__count`,
            type: "numerical",
            mean: countProc.mean,
            std: countProc.std,
            missingContext: countProc.missingContext,
            sigmaClippedCount: countProc.sigmaClippedCount,
          });
        }
      }
    } else {
      const rawNums = new Float64Array(totalRows);
      for (let r = 0; r < totalRows; r++) {
        rawNums[r] = parseNumericCell(allRows[r]?.[colName]);
      }
      const proc = processNumericColumn(rawNums, contextCount);
      if (proc.dropped) {
        droppedColumns.push({ name: colName, type: "numerical", reason: proc.reason });
        continue;
      }
      keptCols.push({ name: colName, isCategorical: false, values: proc.values });
      columnStats.push({
        name: colName,
        type: "numerical",
        mean: proc.mean,
        std: proc.std,
        min: proc.min,
        max: proc.max,
        missingContext: proc.missingContext,
        clipped100Count: proc.clipped100Count,
        sigmaClippedCount: proc.sigmaClippedCount,
      });
    }
  }

  if (!keptCols.length) {
    throw new Error("All feature columns were constant or empty in the context rows.");
  }

  const numFeatures = keptCols.length;
  const x = new Float32Array(totalRows * numFeatures);
  const categoricalMask = new Uint8Array(numFeatures);
  for (let c = 0; c < numFeatures; c++) {
    const col = keptCols[c];
    categoricalMask[c] = col.isCategorical ? 1 : 0;
    const vals = col.values;
    for (let r = 0; r < totalRows; r++) {
      x[r * numFeatures + c] = vals[r];
    }
  }

  return {
    x,
    yContext,
    categoricalMask,
    contextCount,
    queryCount,
    totalRows,
    numFeatures,
    classes,
    keptColumns: keptCols.map((c) => c.name),
    droppedColumns,
    columnStats,
  };
}

/**
 * Decode raw Kumo Tabular logits [R_query, 10] by ALWAYS slicing the first K columns (0..K-1)
 * before computing numerically stable softmax, Shannon entropy, confidence, and top-2 margin.
 */
export function decodeLogits(rawLogits, queryCount, classes) {
  const numClasses = Array.isArray(classes) ? classes.length : Number(classes);
  const classNames = Array.isArray(classes)
    ? classes
    : Array.from({ length: numClasses }, (_, i) => `class_${i}`);

  if (!rawLogits || rawLogits.length < queryCount * LOGIT_WIDTH) {
    throw new Error(
      `Expected at least ${queryCount * LOGIT_WIDTH} logit floats, got ${rawLogits?.length ?? 0}.`,
    );
  }
  if (numClasses < 2 || numClasses > MAX_CLASSES) {
    throw new Error(`Invalid class count ${numClasses} (expected 2..${MAX_CLASSES}).`);
  }

  let nanCount = 0;
  for (let q = 0; q < queryCount; q++) {
    const base = q * LOGIT_WIDTH;
    for (let c = 0; c < numClasses; c++) {
      if (!Number.isFinite(rawLogits[base + c])) nanCount++;
    }
  }
  if (nanCount > 0) {
    throw new Error(`ONNX output contained ${nanCount} NaN/non-finite active logits.`);
  }

  const probsFlat = new Float32Array(queryCount * numClasses);
  const predIndices = new Uint8Array(queryCount);
  const predictions = new Array(queryCount);
  const maxEntropy = Math.log2(numClasses);

  let sumConf = 0;
  let sumEntropy = 0;

  for (let q = 0; q < queryCount; q++) {
    const base = q * LOGIT_WIDTH;
    let maxL = -Infinity;
    for (let c = 0; c < numClasses; c++) {
      const v = rawLogits[base + c];
      if (v > maxL) maxL = v;
    }
    const exps = new Float64Array(numClasses);
    let expSum = 0;
    for (let c = 0; c < numClasses; c++) {
      const e = Math.exp(rawLogits[base + c] - maxL);
      exps[c] = e;
      expSum += e;
    }

    const probs = new Array(numClasses);
    const activeLogits = new Array(numClasses);
    let topIdx = 0;
    let topProb = -1;
    let secondProb = -1;
    let entropy = 0;

    for (let c = 0; c < numClasses; c++) {
      const p = exps[c] / (expSum || 1);
      probs[c] = p;
      probsFlat[q * numClasses + c] = p;
      activeLogits[c] = rawLogits[base + c];
      if (p > topProb) {
        secondProb = topProb;
        topProb = p;
        topIdx = c;
      } else if (p > secondProb) {
        secondProb = p;
      }
      if (p > 1e-12) entropy -= p * Math.log2(p);
    }

    const unusedLogits = [];
    for (let c = numClasses; c < LOGIT_WIDTH; c++) {
      unusedLogits.push(rawLogits[base + c]);
    }

    predIndices[q] = topIdx;
    sumConf += topProb;
    sumEntropy += entropy;

    predictions[q] = {
      rowIndex: q,
      predIndex: topIdx,
      predLabel: classNames[topIdx],
      confidence: topProb,
      margin: Math.max(0, topProb - Math.max(0, secondProb)),
      entropy,
      entropyNorm: maxEntropy > 0 ? clamp(entropy / maxEntropy, 0, 1) : 0,
      probs,
      activeLogits,
      unusedLogits,
    };
  }

  return {
    predictions,
    probsFlat,
    predIndices,
    nanCount: 0,
    meanConfidence: queryCount ? sumConf / queryCount : 0,
    meanEntropy: queryCount ? sumEntropy / queryCount : 0,
    meanEntropyNorm: queryCount && maxEntropy > 0 ? clamp(sumEntropy / queryCount / maxEntropy, 0, 1) : 0,
  };
}

/**
 * Evaluate multi-class predictions against ground-truth labels:
 * returns accuracy, K x K confusion matrix, per-class precision/recall/F1, and macro-F1.
 */
export function evaluateClassification(actualLabels, predictions, classes) {
  const k = classes.length;
  const classToIdx = new Map(classes.map((c, idx) => [c, idx]));
  const matrix = Array.from({ length: k }, () => new Array(k).fill(0));
  let evaluated = 0;
  let correct = 0;

  for (let i = 0; i < Math.min(actualLabels.length, predictions.length); i++) {
    const actualStr = String(actualLabels[i] ?? "").trim();
    const aIdx = classToIdx.get(actualStr);
    const pIdx = predictions[i]?.predIndex;
    if (aIdx === undefined || pIdx === undefined || pIdx < 0 || pIdx >= k) continue;
    evaluated++;
    matrix[aIdx][pIdx]++;
    if (aIdx === pIdx) correct++;
  }

  const perClass = classes.map((label, idx) => {
    const tp = matrix[idx][idx];
    let rowSum = 0;
    let colSum = 0;
    for (let j = 0; j < k; j++) {
      rowSum += matrix[idx][j];
      colSum += matrix[j][idx];
    }
    const precision = colSum > 0 ? tp / colSum : 0;
    const recall = rowSum > 0 ? tp / rowSum : 0;
    const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;
    return { label, support: rowSum, predicted: colSum, tp, precision, recall, f1 };
  });

  const activeClasses = perClass.filter((c) => c.support > 0);
  const macroF1 = activeClasses.length
    ? activeClasses.reduce((acc, c) => acc + c.f1, 0) / activeClasses.length
    : 0;

  return {
    evaluated,
    correct,
    accuracy: evaluated > 0 ? correct / evaluated : 0,
    macroF1,
    confusionMatrix: matrix,
    perClass,
  };
}

/**
 * Rank feature importance via leave-one-column-out ablation runs.
 * Each ablated run omits one column and re-runs Kumo Tabular on the same query row(s).
 */
export function computeFeatureAblationRank(baselinePrediction, ablatedItems) {
  if (!baselinePrediction || !Array.isArray(baselinePrediction.probs)) return [];
  const baseProbs = baselinePrediction.probs;
  const baseIdx = baselinePrediction.predIndex;
  const baseConf = baselinePrediction.confidence;

  return (ablatedItems || [])
    .map((item) => {
      const probs = item.prediction?.probs || [];
      let l1Shift = 0;
      for (let c = 0; c < baseProbs.length; c++) {
        l1Shift += Math.abs((baseProbs[c] || 0) - (probs[c] || 0));
      }
      const tvDistance = 0.5 * l1Shift; // Total variation distance in [0, 1]
      const targetProbDrop = baseConf - (probs[baseIdx] ?? 0);
      const flipped = item.prediction?.predIndex !== baseIdx;
      return {
        column: item.column,
        value: item.value,
        tvDistance,
        targetProbDrop,
        flipped,
        ablatedLabel: item.prediction?.predLabel ?? "—",
        ablatedConf: item.prediction?.confidence ?? 0,
        inferMs: item.inferMs ?? 0,
      };
    })
    .sort((a, b) => b.tvDistance - a.tvDistance || Math.abs(b.targetProbDrop) - Math.abs(a.targetProbDrop));
}

// ── Deterministic Curated Tabular Datasets (Zero external files) ──

function makeIrisPreset() {
  const rng = mulberry32(202601);
  const specs = [
    { label: "setosa", mean: [5.01, 3.43, 1.46, 0.25], std: [0.35, 0.38, 0.17, 0.10] },
    { label: "versicolor", mean: [5.94, 2.77, 4.26, 1.33], std: [0.51, 0.31, 0.47, 0.20] },
    { label: "virginica", mean: [6.59, 2.97, 5.55, 2.03], std: [0.63, 0.32, 0.55, 0.27] },
  ];
  const rows = [];
  for (let i = 0; i < 30; i++) {
    for (const s of specs) {
      const sl = +(s.mean[0] + gaussianRng(rng) * s.std[0]).toFixed(2);
      const sw = +(s.mean[1] + gaussianRng(rng) * s.std[1]).toFixed(2);
      const pl = +Math.max(0.9, s.mean[2] + gaussianRng(rng) * s.std[2]).toFixed(2);
      const pw = +Math.max(0.1, s.mean[3] + gaussianRng(rng) * s.std[3]).toFixed(2);
      rows.push({
        sepal_length: sl,
        sepal_width: sw,
        petal_length: pl,
        petal_width: pw,
        species: s.label,
      });
    }
  }
  return {
    id: "iris-botanical",
    title: "Iris Botanical Species",
    subtitle: "90 rows · 4 numeric features · 3 species",
    description: "Classic 4-feature botanical morphology benchmark (sepal & petal length/width -> 3 Iris species).",
    targetCol: "species",
    featureColumns: ["sepal_length", "sepal_width", "petal_length", "petal_width"],
    columnTypes: {
      sepal_length: "numerical",
      sepal_width: "numerical",
      petal_length: "numerical",
      petal_width: "numerical",
    },
    classes: ["setosa", "versicolor", "virginica"],
    rows,
  };
}

function makeWinePreset() {
  const rng = mulberry32(202602);
  const specs = [
    { label: "barolo", mean: [13.74, 2.01, 2.98, 5.53, 1.06, 1115], std: [0.46, 0.68, 0.40, 1.24, 0.12, 220] },
    { label: "grignolino", mean: [12.28, 1.93, 2.08, 3.09, 1.06, 519], std: [0.54, 1.01, 0.70, 0.92, 0.20, 155] },
    { label: "barbera", mean: [13.15, 3.33, 0.78, 7.40, 0.68, 630], std: [0.53, 1.08, 0.29, 2.31, 0.11, 115] },
  ];
  const rows = [];
  for (let i = 0; i < 30; i++) {
    for (const s of specs) {
      rows.push({
        alcohol: +(s.mean[0] + gaussianRng(rng) * s.std[0]).toFixed(2),
        malic_acid: +Math.max(0.6, s.mean[1] + gaussianRng(rng) * s.std[1]).toFixed(2),
        flavanoids: +Math.max(0.2, s.mean[2] + gaussianRng(rng) * s.std[2]).toFixed(2),
        color_intensity: +Math.max(1.2, s.mean[3] + gaussianRng(rng) * s.std[3]).toFixed(2),
        hue: +Math.max(0.4, s.mean[4] + gaussianRng(rng) * s.std[4]).toFixed(2),
        proline: Math.round(Math.max(260, s.mean[5] + gaussianRng(rng) * s.std[5])),
        cultivar: s.label,
      });
    }
  }
  return {
    id: "wine-cultivars",
    title: "Wine Chemistry Cultivars",
    subtitle: "90 rows · 6 numeric assays · 3 cultivars",
    description: "Italian cultivar chemistry across alcohol, malic acid, flavanoids, color intensity, hue, and proline.",
    targetCol: "cultivar",
    featureColumns: ["alcohol", "malic_acid", "flavanoids", "color_intensity", "hue", "proline"],
    columnTypes: {
      alcohol: "numerical",
      malic_acid: "numerical",
      flavanoids: "numerical",
      color_intensity: "numerical",
      hue: "numerical",
      proline: "numerical",
    },
    classes: ["barbera", "barolo", "grignolino"],
    rows,
  };
}

function makeCreditRiskPreset() {
  const rng = mulberry32(202603);
  const rows = [];
  const tiers = ["executive", "salaried", "contractor", "part_time"];
  const homes = ["own", "mortgage", "rent"];

  for (let i = 0; i < 96; i++) {
    const bucket = i % 3;
    let income, dti, history, delinq, tier, home, label;
    if (bucket === 0) {
      label = "approved";
      income = +(98 + gaussianRng(rng) * 20).toFixed(1);
      dti = +clamp(0.18 + gaussianRng(rng) * 0.06, 0.05, 0.36).toFixed(2);
      history = +clamp(11.5 + gaussianRng(rng) * 3.0, 4, 25).toFixed(1);
      delinq = rng() < 0.88 ? 0 : 1;
      tier = rng() < 0.5 ? tiers[0] : tiers[1];
      home = rng() < 0.55 ? homes[0] : homes[1];
    } else if (bucket === 1) {
      label = "manual_review";
      income = +(64 + gaussianRng(rng) * 14).toFixed(1);
      dti = +clamp(0.35 + gaussianRng(rng) * 0.07, 0.22, 0.52).toFixed(2);
      history = +clamp(5.4 + gaussianRng(rng) * 2.1, 1.5, 12).toFixed(1);
      delinq = rng() < 0.55 ? 1 : rng() < 0.8 ? 0 : 2;
      tier = rng() < 0.55 ? tiers[2] : tiers[1];
      home = rng() < 0.55 ? homes[1] : homes[2];
    } else {
      label = "high_risk";
      income = +Math.max(22, 37 + gaussianRng(rng) * 10).toFixed(1);
      dti = +clamp(0.57 + gaussianRng(rng) * 0.09, 0.42, 0.85).toFixed(2);
      history = +clamp(1.8 + gaussianRng(rng) * 1.1, 0.2, 5.5).toFixed(1);
      delinq = rng() < 0.4 ? 2 : rng() < 0.85 ? 3 : 4;
      tier = rng() < 0.65 ? tiers[3] : tiers[2];
      home = homes[2];
    }
    rows.push({
      annual_income_k: income,
      debt_to_income: dti,
      credit_history_yrs: history,
      delinquencies: delinq,
      employment_tier: tier,
      home_status: home,
      risk_tier: label,
    });
  }
  return {
    id: "credit-risk",
    title: "Consumer Credit Risk",
    subtitle: "96 rows · 4 numeric + 2 categorical · 3 tiers",
    description: "Mixed numerical + categorical underwriting table (income, DTI, history, delinquencies, employment & housing).",
    targetCol: "risk_tier",
    featureColumns: [
      "annual_income_k",
      "debt_to_income",
      "credit_history_yrs",
      "delinquencies",
      "employment_tier",
      "home_status",
    ],
    columnTypes: {
      annual_income_k: "numerical",
      debt_to_income: "numerical",
      credit_history_yrs: "numerical",
      delinquencies: "numerical",
      employment_tier: "categorical",
      home_status: "categorical",
    },
    classes: ["approved", "high_risk", "manual_review"],
    rows,
  };
}

function makeMushroomPreset() {
  const rng = mulberry32(202604);
  const rows = [];
  for (let i = 0; i < 96; i++) {
    const isPoison = i % 2 === 1;
    let odor, gillColor, capColor, stalkRing, habitat, sporeUm;
    if (!isPoison) {
      odor = rng() < 0.55 ? "none" : rng() < 0.8 ? "almond" : "anise";
      gillColor = rng() < 0.5 ? "white" : rng() < 0.8 ? "brown" : "pink";
      capColor = rng() < 0.45 ? "brown" : rng() < 0.8 ? "white" : "yellow";
      stalkRing = rng() < 0.75 ? "pendant" : "evanescent";
      habitat = rng() < 0.5 ? "woods" : rng() < 0.85 ? "meadows" : "grasses";
      sporeUm = +(7.2 + gaussianRng(rng) * 0.9).toFixed(2);
    } else {
      odor = rng() < 0.45 ? "foul" : rng() < 0.75 ? "pungent" : "spicy";
      gillColor = rng() < 0.55 ? "buff" : rng() < 0.85 ? "green" : "gray";
      capColor = rng() < 0.45 ? "red" : rng() < 0.8 ? "gray" : "yellow";
      stalkRing = rng() < 0.6 ? "flaring" : "none";
      habitat = rng() < 0.5 ? "paths" : rng() < 0.85 ? "urban" : "woods";
      sporeUm = +(10.8 + gaussianRng(rng) * 1.1).toFixed(2);
    }
    rows.push({
      odor,
      gill_color: gillColor,
      cap_color: capColor,
      stalk_ring: stalkRing,
      habitat,
      spore_size_um: sporeUm,
      edibility: isPoison ? "poisonous" : "edible",
    });
  }
  return {
    id: "mushroom-foraging",
    title: "Mushroom Foraging Guide",
    subtitle: "96 rows · 5 categorical + 1 numeric · binary",
    description: "Categorical-heavy mycology classification testing Kumo's native categorical_mask pathway.",
    targetCol: "edibility",
    featureColumns: ["odor", "gill_color", "cap_color", "stalk_ring", "habitat", "spore_size_um"],
    columnTypes: {
      odor: "categorical",
      gill_color: "categorical",
      cap_color: "categorical",
      stalk_ring: "categorical",
      habitat: "categorical",
      spore_size_um: "numerical",
    },
    classes: ["edible", "poisonous"],
    rows,
  };
}

export const TABULAR_PRESETS = [
  makeIrisPreset(),
  makeWinePreset(),
  makeCreditRiskPreset(),
  makeMushroomPreset(),
];

export function getPresetById(id) {
  return TABULAR_PRESETS.find((p) => p.id === id) || TABULAR_PRESETS[0];
}

/**
 * Deterministic stratified split into context (in-context training) and query (holdout) rows.
 * Guarantees every class with >= 2 rows appears in contextRows and at least 1 row goes to queryRows.
 */
export function stratifiedSplit(rows, targetCol, contextRatio = 0.67, seed = 42) {
  const rng = mulberry32(seed);
  const groups = new Map();
  for (const row of rows || []) {
    const key = String(row?.[targetCol] ?? "").trim();
    if (!key) continue;
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(row);
  }

  const contextRows = [];
  const queryRows = [];
  const keys = [...groups.keys()].sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));

  for (const k of keys) {
    const arr = groups.get(k).slice();
    // Fisher-Yates shuffle deterministically
    for (let i = arr.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      [arr[i], arr[j]] = [arr[j], arr[i]];
    }
    const nCtx = arr.length <= 1
      ? arr.length
      : Math.max(1, Math.min(arr.length - 1, Math.round(arr.length * contextRatio)));
    for (let i = 0; i < arr.length; i++) {
      if (i < nCtx) contextRows.push(arr[i]);
      else queryRows.push(arr[i]);
    }
  }

  return { contextRows, queryRows, classes: keys };
}

/**
 * Select a stratified subset of `count` context rows for context-size ablation curves (e.g., 10 -> 60).
 */
export function subsetContextStratified(contextRows, targetCol, count, seed = 7) {
  if (!Array.isArray(contextRows) || count >= contextRows.length) {
    return (contextRows || []).slice();
  }
  const rng = mulberry32(seed);
  const groups = new Map();
  for (const row of contextRows) {
    const key = String(row?.[targetCol] ?? "").trim();
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(row);
  }
  const keys = [...groups.keys()].sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));
  for (const k of keys) {
    const arr = groups.get(k);
    for (let i = arr.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      [arr[i], arr[j]] = [arr[j], arr[i]];
    }
  }
  const targetN = Math.max(keys.length, Math.min(contextRows.length, Math.floor(count)));
  const out = [];
  let cursor = 0;
  while (out.length < targetN) {
    let added = false;
    for (const k of keys) {
      const arr = groups.get(k);
      if (cursor < arr.length && out.length < targetN) {
        out.push(arr[cursor]);
        added = true;
      }
    }
    if (!added) break;
    cursor++;
  }
  return out;
}

// ── RFC 4180 CSV / TSV Parser ──

function parseDelimitedLine(line, delimiter) {
  const cells = [];
  let cur = "";
  let inQuotes = false;
  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (inQuotes) {
      if (ch === '"') {
        if (line[i + 1] === '"') {
          cur += '"';
          i++;
        } else {
          inQuotes = false;
        }
      } else {
        cur += ch;
      }
    } else if (ch === '"') {
      inQuotes = true;
    } else if (ch === delimiter) {
      cells.push(cur.trim());
      cur = "";
    } else {
      cur += ch;
    }
  }
  cells.push(cur.trim());
  return cells;
}

/**
 * Parse CSV or TSV text into headers, row objects, and candidate classification targets (2..10 classes).
 */
export function parseTabularText(text, { maxRows = 600 } = {}) {
  const trimmed = String(text ?? "").replace(/^\uFEFF/, "").trim();
  if (!trimmed) throw new Error("Input CSV/TSV is empty.");

  const rawLines = trimmed.split(/\r?\n/).filter((l) => l.trim().length > 0);
  if (rawLines.length < 5) {
    throw new Error("CSV/TSV requires a header row plus at least 4 data rows.");
  }

  const firstLine = rawLines[0];
  const tabCount = (firstLine.match(/\t/g) || []).length;
  const commaCount = (firstLine.match(/,/g) || []).length;
  const semiCount = (firstLine.match(/;/g) || []).length;
  const delimiter = tabCount >= commaCount && tabCount > 0
    ? "\t"
    : semiCount > commaCount && commaCount === 0
      ? ";"
      : ",";

  const rawHeaders = parseDelimitedLine(firstLine, delimiter);
  const seen = new Set();
  const headers = rawHeaders.map((h, idx) => {
    const base = h || `col_${idx + 1}`;
    let name = base;
    let n = 2;
    while (seen.has(name)) {
      name = `${base}_${n++}`;
    }
    seen.add(name);
    return name;
  });
  if (headers.length < 2) {
    throw new Error("CSV/TSV requires at least 2 columns (1+ feature column and 1 target column).");
  }

  const rows = [];
  const limit = Math.min(rawLines.length, maxRows + 1);
  for (let i = 1; i < limit; i++) {
    const cells = parseDelimitedLine(rawLines[i], delimiter);
    if (cells.length === 1 && !cells[0]) continue;
    const row = {};
    for (let c = 0; c < headers.length; c++) {
      row[headers[c]] = cells[c] ?? "";
    }
    rows.push(row);
  }
  if (rows.length < 4) {
    throw new Error(`CSV/TSV requires at least 4 data rows (parsed ${rows.length}).`);
  }

  // Identify valid classification targets (2..10 distinct non-missing values, each appearing >= 2 times)
  const candidateTargets = [];
  for (const col of headers) {
    const counts = new Map();
    for (const r of rows) {
      const v = r[col];
      if (!isMissingCell(v)) {
        const s = String(v).trim();
        counts.set(s, (counts.get(s) || 0) + 1);
      }
    }
    if (counts.size >= 2 && counts.size <= MAX_CLASSES) {
      const validClasses = [...counts.values()].filter((n) => n >= 2).length;
      if (validClasses >= 2) {
        candidateTargets.push({ column: col, classCount: counts.size });
      }
    }
  }

  // Default to the last valid target column (classic tabular convention)
  const defaultTarget = candidateTargets.length
    ? candidateTargets[candidateTargets.length - 1].column
    : headers[headers.length - 1];

  return {
    headers,
    rows,
    truncated: rawLines.length - 1 > maxRows,
    delimiter,
    candidateTargets,
    defaultTarget,
  };
}

// ── 2D Decision-Boundary Painter Helpers (wild/) ──

export function build2DContourGrid({
  minX = -1,
  maxX = 1,
  minY = -1,
  maxY = 1,
  gridSize = 22,
} = {}) {
  const n = Math.max(8, Math.min(36, Math.round(gridSize)));
  const queryRows = new Array(n * n);
  for (let gy = 0; gy < n; gy++) {
    const fy = (gy + 0.5) / n;
    // Top row gy=0 corresponds to maxY so canvas Y maps cleanly downward
    const y = maxY - fy * (maxY - minY);
    for (let gx = 0; gx < n; gx++) {
      const fx = (gx + 0.5) / n;
      const x = minX + fx * (maxX - minX);
      queryRows[gy * n + gx] = { x1: x, x2: y };
    }
  }
  return { gridSize: n, bounds: { minX, maxX, minY, maxY }, queryRows };
}

export function make2DPatternPreset(kind = "concentric-rings") {
  const rng = mulberry32(kind.length * 1013 + 77);
  const pts = [];
  if (kind === "xor-quadrants") {
    const centers = [
      [-0.52, 0.52, "Class A"],
      [0.52, -0.52, "Class A"],
      [0.52, 0.52, "Class B"],
      [-0.52, -0.52, "Class B"],
    ];
    for (const [cx, cy, label] of centers) {
      for (let i = 0; i < 8; i++) {
        pts.push({
          x1: +clamp(cx + gaussianRng(rng) * 0.16, -0.92, 0.92).toFixed(3),
          x2: +clamp(cy + gaussianRng(rng) * 0.16, -0.92, 0.92).toFixed(3),
          label,
        });
      }
    }
    return { classes: ["Class A", "Class B"], points: pts };
  }
  if (kind === "three-spirals") {
    const names = ["Class A", "Class B", "Class C"];
    for (let c = 0; c < 3; c++) {
      const phase = (c * 2 * Math.PI) / 3;
      for (let i = 0; i < 12; i++) {
        const t = (i + 1) / 12;
        const r = 0.14 + 0.72 * t;
        const theta = phase + t * 2.55 + gaussianRng(rng) * 0.14;
        pts.push({
          x1: +clamp(r * Math.cos(theta), -0.92, 0.92).toFixed(3),
          x2: +clamp(r * Math.sin(theta), -0.92, 0.92).toFixed(3),
          label: names[c],
        });
      }
    }
    return { classes: names, points: pts };
  }
  if (kind === "five-islands") {
    const centers = [
      [-0.58, 0.55, "Class A"],
      [0.58, 0.52, "Class B"],
      [0.0, 0.02, "Class C"],
      [-0.54, -0.56, "Class D"],
      [0.56, -0.54, "Class E"],
    ];
    for (const [cx, cy, label] of centers) {
      for (let i = 0; i < 7; i++) {
        pts.push({
          x1: +clamp(cx + gaussianRng(rng) * 0.13, -0.92, 0.92).toFixed(3),
          x2: +clamp(cy + gaussianRng(rng) * 0.13, -0.92, 0.92).toFixed(3),
          label,
        });
      }
    }
    return { classes: ["Class A", "Class B", "Class C", "Class D", "Class E"], points: pts };
  }
  // Default: concentric-rings (3 classes: inner core, mid ring, outer crescent)
  for (let i = 0; i < 12; i++) {
    const a = (i / 12) * Math.PI * 2 + gaussianRng(rng) * 0.15;
    const r = Math.abs(gaussianRng(rng) * 0.13);
    pts.push({
      x1: +clamp(r * Math.cos(a), -0.92, 0.92).toFixed(3),
      x2: +clamp(r * Math.sin(a), -0.92, 0.92).toFixed(3),
      label: "Class A",
    });
  }
  for (let i = 0; i < 16; i++) {
    const a = (i / 16) * Math.PI * 2 + gaussianRng(rng) * 0.08;
    const r = 0.50 + gaussianRng(rng) * 0.06;
    pts.push({
      x1: +clamp(r * Math.cos(a), -0.92, 0.92).toFixed(3),
      x2: +clamp(r * Math.sin(a), -0.92, 0.92).toFixed(3),
      label: "Class B",
    });
  }
  for (let i = 0; i < 12; i++) {
    const a = -0.3 + (i / 11) * Math.PI * 1.15;
    const r = 0.84 + gaussianRng(rng) * 0.04;
    pts.push({
      x1: +clamp(r * Math.cos(a), -0.92, 0.92).toFixed(3),
      x2: +clamp(r * Math.sin(a), -0.92, 0.92).toFixed(3),
      label: "Class C",
    });
  }
  return { classes: ["Class A", "Class B", "Class C"], points: pts };
}

// ── Executive Decision Brief Builder (multi-model/) ──

export function buildTabularDecisionBrief({
  datasetTitle,
  targetCol,
  caseLabel,
  queryRow,
  prediction,
  classes,
  ablationRanking = [],
  contextCount = 0,
}) {
  const topLabel = prediction?.predLabel ?? "unknown";
  const topPct = ((prediction?.confidence ?? 0) * 100).toFixed(1);
  const marginPct = ((prediction?.margin ?? 0) * 100).toFixed(1);
  const entBits = (prediction?.entropy ?? 0).toFixed(2);

  const probsText = (classes || [])
    .map((c, idx) => `${c}=${((prediction?.probs?.[idx] ?? 0) * 100).toFixed(1)}%`)
    .join(", ");

  const topDrivers = (ablationRanking || []).slice(0, 3).map((d) => {
    const flipNote = d.flipped ? ` (flips decision to ${d.ablatedLabel})` : "";
    return `${d.column}=${d.value} (TV shift ${(d.tvDistance * 100).toFixed(1)}%${flipNote})`;
  });

  const driverClause = topDrivers.length
    ? ` Leave-one-column-out ablation identifies the strongest drivers as ${topDrivers.join("; ")}.`
    : "";

  const postureCue = (prediction?.confidence ?? 0) < 0.65 || (prediction?.margin ?? 0) < 0.2
    ? " Prediction confidence is borderline with elevated uncertainty and requires manual review."
    : topLabel === "high_risk" || topLabel === "poisonous"
      ? " Model flags severe adverse risk with high conviction requiring immediate escalation or decline."
      : topLabel === "manual_review"
        ? " Case falls into the manual-review tier with moderate risk indicators."
        : " Case clears with strong positive confidence and low predictive entropy.";

  const featureSummary = Object.entries(queryRow || {})
    .filter(([k]) => k !== targetCol)
    .slice(0, 6)
    .map(([k, v]) => `${k}=${v}`)
    .join(", ");

  return (
    `Tabular decision brief for ${datasetTitle}${caseLabel ? ` (${caseLabel})` : ""}: ` +
    `Conditioned in-context on ${contextCount} labeled rows with zero training, Kumo Tabular predicts ` +
    `${targetCol}="${topLabel}" at ${topPct}% confidence (top-2 margin ${marginPct}%, entropy ${entBits} bits; ` +
    `distribution: ${probsText}). Observed attributes: ${featureSummary}.${driverClause}${postureCue}`
  );
}

// ── Formula-Safe RFC 4180 CSV & Snapshot-Aligned JSON Exporters ──

const FORMULA_INJECTION_RE = /^[\t\r\n ]*[=+\-@]|^[\t\r\n]/;

/**
 * Neutralize OWASP CSV formula injection payloads (=, +, -, @, leading tab/CR/LF) and
 * quote RFC 4180 cells containing delimiters, quotes, or newlines.
 */
export function escapeCsvCell(value) {
  let s = value === null || value === undefined ? "" : String(value);
  if (FORMULA_INJECTION_RE.test(s)) {
    s = "'" + s;
  }
  if (/[",\r\n]/.test(s)) {
    return `"${s.replace(/"/g, '""')}"`;
  }
  return s;
}

export function formatPredictionsCsv({
  queryRows = [],
  predictions = [],
  classes = [],
  targetCol = "target",
  featureColumns = [],
} = {}) {
  const header = [
    "row_index",
    ...featureColumns,
    `actual_${targetCol}`,
    `predicted_${targetCol}`,
    "confidence",
    "margin",
    "entropy_bits",
    ...classes.map((c) => `prob_${c}`),
  ];
  const lines = [header.map(escapeCsvCell).join(",")];
  for (let i = 0; i < predictions.length; i++) {
    const row = queryRows[i] || {};
    const pred = predictions[i];
    const cells = [
      i + 1,
      ...featureColumns.map((col) => row[col] ?? ""),
      row[targetCol] ?? "",
      pred.predLabel,
      pred.confidence.toFixed(6),
      pred.margin.toFixed(6),
      pred.entropy.toFixed(6),
      ...classes.map((_, ci) => (pred.probs[ci] ?? 0).toFixed(6)),
    ];
    lines.push(cells.map(escapeCsvCell).join(","));
  }
  return lines.join("\r\n") + "\r\n";
}

export function formatEvaluationJson({
  datasetTitle,
  targetCol,
  classes = [],
  contextCount = 0,
  queryCount = 0,
  keptColumns = [],
  droppedColumns = [],
  evaluation = null,
  predictions = [],
  latencyMs = 0,
  inferMs = 0,
  nanCount = 0,
} = {}) {
  return JSON.stringify(
    {
      upstreamModel: UPSTREAM_REPO,
      onnxRepo: "onnx-community/kumo-tabular-small-classifier-ONNX",
      license: LICENSE_FULL,
      runtime: "onnxruntime-web@1.21.0",
      device: "wasm",
      dtype: "fp32",
      datasetTitle,
      targetCol,
      classes,
      contextCount,
      queryCount,
      keptColumns,
      droppedColumns,
      latencyMs,
      inferMs,
      nanCount,
      evaluation,
      predictions: predictions.map((p) => ({
        rowIndex: p.rowIndex,
        predLabel: p.predLabel,
        confidence: Number(p.confidence.toFixed(6)),
        margin: Number(p.margin.toFixed(6)),
        entropy: Number(p.entropy.toFixed(6)),
        probs: p.probs.map((v) => Number(v.toFixed(6))),
      })),
    },
    null,
    2,
  );
}

/**
 * Resolve 3-way NLI softmax probabilities (contradiction / neutral / entailment) dynamically
 * from the model's `classNames` (`config.id2label`), falling back to DeBERTa-v3's actual
 * id2label order `{ 0: "contradiction", 1: "entailment", 2: "neutral" }`.
 */
export function resolveNliProbs(probs = [], classNames = []) {
  const names = Array.isArray(classNames) ? classNames.map((n) => String(n || "")) : [];
  const findIdx = (re, fallback) => {
    const idx = names.findIndex((n) => re.test(n));
    return idx >= 0 ? idx : fallback;
  };
  const cIdx = findIdx(/contradict/i, 0);
  const nIdx = findIdx(/neutral/i, 2);
  const eIdx = findIdx(/entail/i, 1);
  return {
    contradiction: Number(probs?.[cIdx] ?? 0),
    neutral: Number(probs?.[nIdx] ?? 0),
    entailment: Number(probs?.[eIdx] ?? 0),
  };
}
