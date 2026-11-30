// Pure, browser-free core mathematics, [1, 1370, 768] tensor unpacking, 37x37 spatial patch
// cosine heatmaps, anatomical lung-quadrant analysis, 3-component RGB PCA, patch L2-norm
// diagnostics, k-NN similarity & clustering, perturbation robustness audit metrics, Stage 1 ->
// Stage 2 Bio_ClinicalBERT study-note matching, and formula-safe exports for Microsoft RAD-DINO
// (microsoft/rad-dino -> onnx-community/rad-dino-ONNX, MIT).
//
// Research-only / non-clinical: RAD-DINO is released by Microsoft Health Futures for research
// purposes only and is not intended for clinical diagnosis, screening, or patient care.

export const SLUG = "rad-dino";
export const NAME = "rad-dino";
export const UPSTREAM_MODEL = "microsoft/rad-dino";
export const ONNX_REPO = "onnx-community/rad-dino-ONNX";

export const BIO_CLINICALBERT_UPSTREAM = "emilyalsentzer/Bio_ClinicalBERT";
export const BIO_CLINICALBERT_ONNX_REPO = "onnx-community/Bio_ClinicalBERT-ONNX";
export const BIO_CLINICALBERT_SIZE_MB = 131;

export const TASK = "image-feature-extraction";
export const MODALITY = "vision";
export const ARCHITECTURE = "Dinov2Model";
export const MODEL_TYPE = "dinov2";
export const LICENSE_NAME = "MIT";
export const LICENSE_URL = "https://huggingface.co/microsoft/rad-dino/blob/main/LICENSE";
export const PAPER_URL = "https://www.nature.com/articles/s42256-024-00965-w";
export const ARXIV_URL = "https://arxiv.org/abs/2401.10815";

export const NUM_PARAMS_M = 86.6;
export const HIDDEN_SIZE = 768;
export const NUM_LAYERS = 12;
export const NUM_HEADS = 12;
export const INTERMEDIATE_SIZE = 3072;
export const PATCH_SIZE = 14;
export const IMAGE_SIZE = 518;
export const GRID_SIZE = 37;
export const NUM_PATCHES = GRID_SIZE * GRID_SIZE; // 1,369
export const NUM_REGISTERS = 0;
export const TOTAL_TOKENS = 1 + NUM_REGISTERS + NUM_PATCHES; // 1,370
export const TOTAL_TENSOR_ELEMENTS = TOTAL_TOKENS * HIDDEN_SIZE; // 1,052,160

export const RADIOGRAPH_MEAN = Object.freeze([0.5307, 0.5307, 0.5307]);
export const RADIOGRAPH_STD = Object.freeze([0.2583, 0.2583, 0.2583]);

export const DEVICE = "wasm";
export const DTYPE = "q8";
export const WASM_DTYPE = "q8";
export const WASM_ONNX_BYTES = 90948899;
export const WASM_CONFIG_BYTES = 986;
export const WASM_PREPROCESSOR_BYTES = 442;
export const WASM_TOTAL_BYTES = WASM_ONNX_BYTES + WASM_CONFIG_BYTES + WASM_PREPROCESSOR_BYTES; // 90,950,327
export const WASM_SIZE_MB = 90.95;
export const CATALOGUE_SIZE_MB = 91.0;
export const COMBINED_PIPELINE_MB = 221.95; // 90.95 + 131
export const Q4_SIZE_MB = 59.96;
export const Q4F16_SIZE_MB = 53.47;
export const FP16_SIZE_MB = 175.55;
export const FP32_SIZE_MB = 346.61;

export const MIN_IMAGE_EDGE = 1;
export const MAX_IMAGE_EDGE = 16384;

export const RESEARCH_DISCLAIMER =
  "Research-only / non-clinical notice: microsoft/rad-dino is shared by Microsoft Health Futures for research purposes only and is not intended for clinical diagnosis, screening, or patient care.";

/**
 * Procedural 518x518 thoracic X-ray phantom plate definitions (100% Canvas 2D generated — zero
 * raster image binaries committed). Oriented in standard PA radiograph convention: viewer's left
 * corresponds to the phantom's anatomical right hemithorax.
 */
export const PHANTOM_PLATES = [
  {
    id: "symmetric-baseline",
    label: "Symmetric Baseline",
    shortLabel: "Baseline",
    category: "Baseline",
    seed: 101,
    defaultPatch: { row: 18, col: 11 },
    summary:
      "Balanced PA thoracic phantom with clear bilateral radiolucent lung fields, symmetric rib arcs, and normal cardiothoracic ratio (~0.45).",
    expectedZone: "Symmetric / Baseline",
    studyCue: "clear bilateral lung fields without focal opacity",
  },
  {
    id: "unilateral-opacity",
    label: "Unilateral Right Opacity",
    shortLabel: "Right Opacity",
    category: "Parenchymal",
    seed: 202,
    defaultPatch: { row: 23, col: 11 },
    summary:
      "Focal ground-glass/alveolar attenuation in the right lower-to-mid lung zone (viewer left) with subtle costophrenic blunting.",
    expectedZone: "Right Lower Lung",
    studyCue: "focal right lower-zone parenchymal attenuation",
  },
  {
    id: "cardiomegaly-phantom",
    label: "Cardiomegaly Silhouette",
    shortLabel: "Cardiomegaly",
    category: "Cardiac",
    seed: 303,
    defaultPatch: { row: 23, col: 21 },
    summary:
      "Enlarged left-shifted cardiomediastinal silhouette (cardiothoracic ratio ~0.64) with mildly prominent perihilar markings.",
    expectedZone: "Mediastinum / Cardiac",
    studyCue: "enlarged cardiomediastinal silhouette",
  },
  {
    id: "device-artifact",
    label: "Medical-Device Artifact",
    shortLabel: "Device Artifact",
    category: "Hardware",
    seed: 404,
    defaultPatch: { row: 9, col: 26 },
    summary:
      "Radiopaque left infraclavicular pulse-generator box with dual curving metallic lead wires projecting across the mediastinum.",
    expectedZone: "Left Upper Lung",
    studyCue: "radiopaque left-chest device generator and transvenous lead artifact",
  },
  {
    id: "bilateral-interstitial",
    label: "Bilateral Reticular",
    shortLabel: "Interstitial",
    category: "Parenchymal",
    seed: 505,
    defaultPatch: { row: 22, col: 26 },
    summary:
      "Diffuse bilateral reticular interstitial lines spanning both lower and mid hemithoraces without a single focal mass.",
    expectedZone: "Left Lower Lung",
    studyCue: "diffuse bilateral reticular interstitial pattern",
  },
  {
    id: "apical-nodule",
    label: "Left Apical Nodule",
    shortLabel: "Apical Nodule",
    category: "Focal",
    seed: 606,
    defaultPatch: { row: 11, col: 25 },
    summary:
      "Circumscribed radiopaque focal nodule in the left upper lung field (viewer right) against otherwise clear lower fields.",
    expectedZone: "Left Upper Lung",
    studyCue: "circumscribed left upper-zone focal nodule",
  },
];

export const CORE_PHANTOM_IDS = [
  "symmetric-baseline",
  "unilateral-opacity",
  "cardiomegaly-phantom",
  "device-artifact",
];

/**
 * Standard PA chest anatomical zones mapped onto the 37x37 RAD-DINO patch grid.
 * Viewer left (cols 4..15) = anatomical Right Lung; Viewer right (cols 21..32) = anatomical Left Lung;
 * Center band (cols 15..21) = Mediastinum / Cardiac silhouette.
 */
export const LUNG_QUADRANTS = [
  {
    id: "right-upper",
    label: "Right Upper Lung",
    shortLabel: "RUL",
    rowMin: 6,
    rowMax: 17,
    colMin: 5,
    colMax: 15,
    probeRow: 12,
    probeCol: 10,
  },
  {
    id: "right-lower",
    label: "Right Lower Lung",
    shortLabel: "RLL",
    rowMin: 18,
    rowMax: 29,
    colMin: 5,
    colMax: 15,
    probeRow: 23,
    probeCol: 10,
  },
  {
    id: "left-upper",
    label: "Left Upper Lung",
    shortLabel: "LUL",
    rowMin: 6,
    rowMax: 17,
    colMin: 21,
    colMax: 31,
    probeRow: 12,
    probeCol: 26,
  },
  {
    id: "left-lower",
    label: "Left Lower Lung",
    shortLabel: "LLL",
    rowMin: 18,
    rowMax: 29,
    colMin: 21,
    colMax: 31,
    probeRow: 23,
    probeCol: 26,
  },
  {
    id: "mediastinum",
    label: "Mediastinum / Cardiac",
    shortLabel: "MED",
    rowMin: 11,
    rowMax: 29,
    colMin: 16,
    colMax: 20,
    probeRow: 22,
    probeCol: 18,
  },
];

export const PERTURBATION_SPECS = [
  {
    id: "rotation",
    label: "Rotation (+12°)",
    shortLabel: "Rotate",
    category: "Geometric",
    description:
      "Patient positioning tilt rotating the entire thoracic cage around the plate center.",
  },
  {
    id: "invert",
    label: "Contrast Inversion",
    shortLabel: "Invert",
    category: "Photometric",
    description:
      "Monochrome1/Monochrome2 LUT polarity inversion flipping dark lung air to bright white.",
  },
  {
    id: "pacing-wire",
    label: "Synthetic Pacing Wire",
    shortLabel: "Pacing Wire",
    category: "Artifact",
    description:
      "Injected radiopaque left-chest generator and dual curving leads over the active phantom.",
  },
  {
    id: "intensity-shift",
    label: "Intensity Shift (+28%)",
    shortLabel: "Exposure",
    category: "Photometric",
    description:
      "Exposure/window-level brightness shift probing sensitivity to BitImageProcessor radiograph norm.",
  },
];

export const DEFAULT_CLINICAL_CANDIDATES = [
  "normal",
  "clear",
  "opacity",
  "consolidation",
  "effusion",
  "cardiomegaly",
  "pacemaker",
  "edema",
  "nodule",
  "infiltrate",
];

export const STUDY_NOTE_TEMPLATES = [
  {
    id: "note-baseline",
    title: "Baseline Clear Study Note",
    archetypeId: "symmetric-baseline",
    targetZone: "Symmetric / Baseline",
    template:
      "PA chest research phantom shows [MASK] lung fields with symmetric costophrenic angles and normal cardiac silhouette.",
    keyTerms: ["clear", "normal"],
  },
  {
    id: "note-opacity",
    title: "Right Lower-Zone Opacity Note",
    archetypeId: "unilateral-opacity",
    targetZone: "Right Lower Lung",
    template:
      "PA chest research phantom demonstrates focal right lower-lobe [MASK] with mild blunting of the costophrenic sulcus.",
    keyTerms: ["opacity", "consolidation", "effusion", "infiltrate"],
  },
  {
    id: "note-cardiomegaly",
    title: "Enlarged Cardiac Silhouette Note",
    archetypeId: "cardiomegaly-phantom",
    targetZone: "Mediastinum / Cardiac",
    template:
      "PA chest research phantom shows prominent enlargement of the cardiac silhouette consistent with [MASK] and mild perihilar crowding.",
    keyTerms: ["cardiomegaly", "edema"],
  },
  {
    id: "note-device",
    title: "Infraclavicular Device Artifact Note",
    archetypeId: "device-artifact",
    targetZone: "Left Upper Lung",
    template:
      "PA chest research phantom demonstrates a left chest-wall [MASK] generator with dual leads projecting over the right heart.",
    keyTerms: ["pacemaker", "normal"],
  },
];

// ── Vector & Similarity Mathematics ──────────────────────────────────────────

export function l2Norm(vec) {
  let sum = 0;
  for (let i = 0; i < vec.length; i++) {
    const v = Number(vec[i]);
    if (Number.isFinite(v)) sum += v * v;
  }
  return Math.sqrt(sum);
}

export function l2Normalize(vec) {
  const n = l2Norm(vec);
  const out = new Float32Array(vec.length);
  if (n > 0) {
    for (let i = 0; i < vec.length; i++) {
      const v = Number(vec[i]);
      out[i] = Number.isFinite(v) ? v / n : 0;
    }
  }
  return out;
}

export function cosineSimilarity(a, b) {
  if (!a || !b || a.length !== b.length || a.length === 0) return 0;
  let dot = 0;
  let na = 0;
  let nb = 0;
  for (let i = 0; i < a.length; i++) {
    const va = Number(a[i]);
    const vb = Number(b[i]);
    if (!Number.isFinite(va) || !Number.isFinite(vb)) continue;
    dot += va * vb;
    na += va * va;
    nb += vb * vb;
  }
  const denom = Math.sqrt(na) * Math.sqrt(nb);
  return denom > 0 ? Math.max(-1, Math.min(1, dot / denom)) : 0;
}

export function largestSquareSide(count) {
  const n = Math.max(0, Math.floor(Number(count) || 0));
  const s = Math.floor(Math.sqrt(n));
  return Math.max(1, s);
}

/**
 * Unpack RAD-DINO Dinov2Model hidden states ([1, 1370, 768] or [1370, 768]) into:
 *   - real `nanCount` across all seqLen * hidden tensor entries (1,052,160 entries)
 *   - index 0: [CLS] token (clsNorm + clsUnit + clsSample5)
 *   - indices 1..1369: 37x37 = 1,369 spatial patch tokens (0 register tokens)
 *   - meanPatchUnit and fusedUnit (L2-normalized [CLS]_unit + meanPatch_unit)
 */
export function unpackRadDinoHiddenState(data, dims) {
  if (!data || !dims || dims.length < 2) {
    throw new Error(
      "Invalid hidden-state tensor: expected [batch, tokens, hidden] or [tokens, hidden].",
    );
  }
  const seqLen = dims.length === 3 ? Number(dims[1]) : Number(dims[0]);
  const hidden = dims.length === 3 ? Number(dims[2]) : Number(dims[1]);
  if (!Number.isInteger(seqLen) || !Number.isInteger(hidden) || seqLen < 2 || hidden < 1) {
    throw new Error(`Unexpected hidden-state dims: [${dims.join(", ")}]`);
  }
  const needed = seqLen * hidden;
  if (data.length < needed) {
    throw new Error(`Hidden-state buffer too short (${data.length} < ${needed}).`);
  }

  let nanCount = 0;
  for (let i = 0; i < needed; i++) {
    if (!Number.isFinite(data[i])) nanCount += 1;
  }

  // Index 0: [CLS] token
  const clsRaw = new Float32Array(hidden);
  for (let d = 0; d < hidden; d++) {
    const v = Number(data[d]);
    clsRaw[d] = Number.isFinite(v) ? v : 0;
  }
  const clsNorm = l2Norm(clsRaw);
  const clsUnit = l2Normalize(clsRaw);
  const clsSample = Array.from(clsRaw.slice(0, Math.min(5, hidden)), (v) => Number(v.toFixed(4)));

  // Indices 1..1369: 37x37 spatial patch tokens (0 register tokens)
  const patchStart = 1;
  const availablePatches = Math.max(0, seqLen - patchStart);
  const gridSize = largestSquareSide(availablePatches);
  const numPatches = gridSize * gridSize;

  const patchNorms = new Float32Array(numPatches);
  const patchCosToCls = new Float32Array(numPatches);
  const patchUnitFlat = new Float32Array(numPatches * hidden);
  const meanPatchAccum = new Float64Array(hidden);

  for (let p = 0; p < numPatches; p++) {
    const base = (patchStart + p) * hidden;
    let normSq = 0;
    let dotCls = 0;
    for (let d = 0; d < hidden; d++) {
      const raw = Number(data[base + d]);
      const v = Number.isFinite(raw) ? raw : 0;
      normSq += v * v;
      dotCls += v * clsUnit[d];
      meanPatchAccum[d] += v;
    }
    const norm = Math.sqrt(normSq);
    patchNorms[p] = norm;
    patchCosToCls[p] = norm > 0 ? Math.max(-1, Math.min(1, dotCls / norm)) : 0;
    if (norm > 0) {
      for (let d = 0; d < hidden; d++) {
        const raw = Number(data[base + d]);
        const v = Number.isFinite(raw) ? raw : 0;
        patchUnitFlat[p * hidden + d] = v / norm;
      }
    }
  }

  const meanPatchRaw = new Float32Array(hidden);
  for (let d = 0; d < hidden; d++) {
    meanPatchRaw[d] = numPatches > 0 ? meanPatchAccum[d] / numPatches : 0;
  }
  const meanPatchUnit = l2Normalize(meanPatchRaw);

  const fusedRaw = new Float32Array(hidden);
  for (let d = 0; d < hidden; d++) {
    fusedRaw[d] = clsUnit[d] + meanPatchUnit[d];
  }
  const fusedUnit = l2Normalize(fusedRaw);

  return {
    dims: [1, seqLen, hidden],
    seqLen,
    hidden,
    patchStart,
    numRegisters: 0,
    gridSize,
    numPatches,
    nanCount,
    clsNorm,
    clsSample,
    clsUnit,
    meanPatchUnit,
    fusedUnit,
    patchNorms,
    patchCosToCls,
    patchUnitFlat,
  };
}

// ── 37x37 Patch-to-Patch Cosine Similarity Heatmap ───────────────────────────

export function computePatchToPatchHeatmap({
  patchUnitFlat,
  gridSize = GRID_SIZE,
  dim = HIDDEN_SIZE,
  queryRow = 18,
  queryCol = 18,
  highMatchThreshold = 0.65,
  topK = 5,
}) {
  const g = Math.max(1, Number(gridSize) || GRID_SIZE);
  const d = Math.max(1, Number(dim) || HIDDEN_SIZE);
  const n = g * g;
  const qRow = Math.max(0, Math.min(g - 1, Math.floor(Number(queryRow) || 0)));
  const qCol = Math.max(0, Math.min(g - 1, Math.floor(Number(queryCol) || 0)));
  const qIdx = qRow * g + qCol;
  const qBase = qIdx * d;

  const simGrid = new Float32Array(n);
  let minScore = Infinity;
  let maxScore = -Infinity;
  let sumScore = 0;
  let highMatchCount = 0;

  for (let i = 0; i < n; i++) {
    const base = i * d;
    let dot = 0;
    for (let j = 0; j < d; j++) {
      dot += patchUnitFlat[qBase + j] * patchUnitFlat[base + j];
    }
    const sim = Math.max(-1, Math.min(1, dot));
    simGrid[i] = sim;
    sumScore += sim;
    if (sim < minScore) minScore = sim;
    if (sim > maxScore) maxScore = sim;
    if (sim >= highMatchThreshold) highMatchCount += 1;
  }

  const others = [];
  for (let i = 0; i < n; i++) {
    if (i === qIdx) continue;
    const r = Math.floor(i / g);
    const c = i % g;
    if (Math.hypot(r - qRow, c - qCol) < 2) continue;
    others.push({
      index: i,
      row: r,
      col: c,
      zone: classifyPatchZone(r, c, g),
      score: simGrid[i],
    });
  }
  others.sort((a, b) => b.score - a.score);

  return {
    queryIndex: qIdx,
    queryRow: qRow,
    queryCol: qCol,
    queryZone: classifyPatchZone(qRow, qCol, g),
    simGrid,
    minScore: Number.isFinite(minScore) ? minScore : 0,
    maxScore: Number.isFinite(maxScore) ? maxScore : 0,
    meanScore: n > 0 ? sumScore / n : 0,
    highMatchCount,
    topMatches: others.slice(0, Math.max(1, Math.min(topK, others.length))),
  };
}

// ── Anatomical Quadrant Classification & Hemithorax Telemetry ────────────────

export function classifyPatchZone(row, col, gridSize = GRID_SIZE) {
  const g = Math.max(1, Number(gridSize) || GRID_SIZE);
  const scale = GRID_SIZE / g;
  const r = Math.round(row * scale);
  const c = Math.round(col * scale);
  for (const q of LUNG_QUADRANTS) {
    if (r >= q.rowMin && r <= q.rowMax && c >= q.colMin && c <= q.colMax) {
      return q.label;
    }
  }
  return "Thoracic Border / Soft Tissue";
}

export function computeQuadrantTelemetry({
  patchNorms,
  patchUnitFlat = null,
  simGrid = null,
  gridSize = GRID_SIZE,
  dim = HIDDEN_SIZE,
}) {
  const g = Math.max(1, Number(gridSize) || GRID_SIZE);
  const d = Math.max(1, Number(dim) || HIDDEN_SIZE);
  const scale = g / GRID_SIZE;

  const zones = [];
  const rightAccum = new Float64Array(d);
  const leftAccum = new Float64Array(d);
  let rightCount = 0;
  let leftCount = 0;

  for (const q of LUNG_QUADRANTS) {
    const r0 = Math.max(0, Math.floor(q.rowMin * scale));
    const r1 = Math.min(g - 1, Math.ceil(q.rowMax * scale));
    const c0 = Math.max(0, Math.floor(q.colMin * scale));
    const c1 = Math.min(g - 1, Math.ceil(q.colMax * scale));

    let count = 0;
    let normSum = 0;
    let simSum = 0;
    let maxNorm = 0;
    let peakRow = r0;
    let peakCol = c0;

    for (let r = r0; r <= r1; r++) {
      for (let c = c0; c <= c1; c++) {
        const idx = r * g + c;
        const nv = Number(patchNorms?.[idx]) || 0;
        normSum += nv;
        if (nv > maxNorm) {
          maxNorm = nv;
          peakRow = r;
          peakCol = c;
        }
        if (simGrid && idx < simGrid.length) {
          simSum += Number(simGrid[idx]) || 0;
        }
        if (patchUnitFlat && (idx + 1) * d <= patchUnitFlat.length) {
          const base = idx * d;
          if (q.id.startsWith("right-")) {
            for (let j = 0; j < d; j++) rightAccum[j] += patchUnitFlat[base + j];
            rightCount += 1;
          } else if (q.id.startsWith("left-")) {
            for (let j = 0; j < d; j++) leftAccum[j] += patchUnitFlat[base + j];
            leftCount += 1;
          }
        }
        count += 1;
      }
    }

    zones.push({
      id: q.id,
      label: q.label,
      shortLabel: q.shortLabel,
      patchCount: count,
      meanNorm: count > 0 ? normSum / count : 0,
      maxNorm,
      peakRow,
      peakCol,
      meanSim: simGrid && count > 0 ? simSum / count : null,
    });
  }

  let bilateralCosine = 1;
  if (rightCount > 0 && leftCount > 0) {
    const rightVec = new Float32Array(d);
    const leftVec = new Float32Array(d);
    for (let j = 0; j < d; j++) {
      rightVec[j] = rightAccum[j] / rightCount;
      leftVec[j] = leftAccum[j] / leftCount;
    }
    bilateralCosine = cosineSimilarity(rightVec, leftVec);
  }

  const sortedByNorm = [...zones].sort((a, b) => b.meanNorm - a.meanNorm);
  return {
    zones,
    peakNormZone: sortedByNorm[0] || null,
    bilateralCosine,
    asymmetryIndex: Math.max(0, Math.min(2, 1 - bilateralCosine)),
  };
}

// ── 3-Channel Power-Iteration PCA over 1,369 Spatial Patch Features ──────────

export function computePatchPcaRgb(
  patchFlat,
  numPatches,
  dim,
  { iterations = 16, mask = null } = {},
) {
  const n = Number(numPatches) || 0;
  const d = Number(dim) || 0;
  const rgb = new Uint8ClampedArray(n * 3);
  const pc1 = new Float32Array(n);
  const pc2 = new Float32Array(n);
  const pc3 = new Float32Array(n);

  if (n === 0 || d === 0 || !patchFlat || patchFlat.length < n * d) {
    return {
      rgb,
      pc1,
      pc2,
      pc3,
      explainedVarianceRatios: [0, 0, 0],
      activeCount: 0,
    };
  }

  const activeIndices = [];
  for (let i = 0; i < n; i++) {
    if (!mask || mask[i]) activeIndices.push(i);
  }
  if (activeIndices.length < 2) {
    activeIndices.length = 0;
    for (let i = 0; i < n; i++) activeIndices.push(i);
  }
  const m = activeIndices.length;

  const mean = new Float64Array(d);
  for (let idx = 0; idx < m; idx++) {
    const base = activeIndices[idx] * d;
    for (let j = 0; j < d; j++) mean[j] += patchFlat[base + j];
  }
  for (let j = 0; j < d; j++) mean[j] /= m;

  const X = new Float64Array(m * d);
  let totalVariance = 0;
  for (let idx = 0; idx < m; idx++) {
    const srcBase = activeIndices[idx] * d;
    const dstBase = idx * d;
    for (let j = 0; j < d; j++) {
      const val = patchFlat[srcBase + j] - mean[j];
      X[dstBase + j] = val;
      totalVariance += val * val;
    }
  }

  const comps = [];
  const variances = [0, 0, 0];
  const residual = new Float64Array(X);

  for (let c = 0; c < 3; c++) {
    const v = new Float64Array(d);
    let vNormSq = 0;
    for (let j = 0; j < d; j++) {
      const val = Math.sin((j + 1) * (c + 1) * 1.61803398875) + 0.25 * Math.cos((j + 3) * (c + 2));
      v[j] = val;
      vNormSq += val * val;
    }
    const vInitNorm = Math.sqrt(vNormSq) || 1;
    for (let j = 0; j < d; j++) v[j] /= vInitNorm;

    const scores = new Float64Array(m);
    const nextV = new Float64Array(d);

    for (let iter = 0; iter < iterations; iter++) {
      for (let i = 0; i < m; i++) {
        const base = i * d;
        let s = 0;
        for (let j = 0; j < d; j++) s += residual[base + j] * v[j];
        scores[i] = s;
      }
      nextV.fill(0);
      for (let i = 0; i < m; i++) {
        const s = scores[i];
        const base = i * d;
        for (let j = 0; j < d; j++) nextV[j] += residual[base + j] * s;
      }
      for (let prev = 0; prev < comps.length; prev++) {
        const u = comps[prev];
        let dot = 0;
        for (let j = 0; j < d; j++) dot += nextV[j] * u[j];
        for (let j = 0; j < d; j++) nextV[j] -= dot * u[j];
      }
      let normSq = 0;
      for (let j = 0; j < d; j++) normSq += nextV[j] * nextV[j];
      const norm = Math.sqrt(normSq);
      if (norm < 1e-12) break;
      for (let j = 0; j < d; j++) v[j] = nextV[j] / norm;
    }

    let maxAbs = 0;
    let maxIdx = 0;
    for (let j = 0; j < d; j++) {
      const a = Math.abs(v[j]);
      if (a > maxAbs) {
        maxAbs = a;
        maxIdx = j;
      }
    }
    if (v[maxIdx] < 0) {
      for (let j = 0; j < d; j++) v[j] = -v[j];
    }

    let compVar = 0;
    for (let i = 0; i < m; i++) {
      const base = i * d;
      let s = 0;
      for (let j = 0; j < d; j++) s += residual[base + j] * v[j];
      scores[i] = s;
      compVar += s * s;
      for (let j = 0; j < d; j++) residual[base + j] -= s * v[j];
    }
    comps.push(v);
    variances[c] = totalVariance > 0 ? compVar / totalVariance : 0;
  }

  const rawChannels = [pc1, pc2, pc3];
  for (let i = 0; i < n; i++) {
    const base = i * d;
    for (let c = 0; c < 3; c++) {
      const u = comps[c];
      let s = 0;
      for (let j = 0; j < d; j++) s += (patchFlat[base + j] - mean[j]) * u[j];
      rawChannels[c][i] = s;
    }
  }

  for (let c = 0; c < 3; c++) {
    const ch = rawChannels[c];
    let min = Infinity;
    let max = -Infinity;
    for (let i = 0; i < n; i++) {
      if (ch[i] < min) min = ch[i];
      if (ch[i] > max) max = ch[i];
    }
    const span = max - min;
    for (let i = 0; i < n; i++) {
      rgb[i * 3 + c] = span > 1e-9 ? Math.round(((ch[i] - min) / span) * 255) : 128;
    }
  }

  return {
    rgb,
    pc1,
    pc2,
    pc3,
    explainedVarianceRatios: variances,
    activeCount: m,
  };
}

export function buildForegroundMask(pc1, gridSize = GRID_SIZE, threshold = 0.0) {
  const n = pc1?.length || 0;
  const g = Math.max(1, Number(gridSize) || GRID_SIZE);
  const mask = new Uint8Array(n);
  if (!n) return { mask, foregroundCount: 0, flipped: false };

  let borderSum = 0;
  let borderCount = 0;
  let centerSum = 0;
  let centerCount = 0;

  for (let i = 0; i < n; i++) {
    const r = Math.floor(i / g);
    const c = i % g;
    const isBorder = r === 0 || c === 0 || r === g - 1 || c === g - 1;
    if (isBorder) {
      borderSum += pc1[i];
      borderCount += 1;
    } else if (r >= Math.floor(g * 0.25) && r < Math.ceil(g * 0.75)) {
      centerSum += pc1[i];
      centerCount += 1;
    }
  }

  const borderMean = borderCount ? borderSum / borderCount : 0;
  const centerMean = centerCount ? centerSum / centerCount : 0;
  const flipped = centerMean < borderMean;

  let foregroundCount = 0;
  for (let i = 0; i < n; i++) {
    const signed = flipped ? -pc1[i] : pc1[i];
    if (signed >= threshold) {
      mask[i] = 1;
      foregroundCount += 1;
    }
  }
  return { mask, foregroundCount, flipped };
}

// ── Patch L2-Norm Diagnostics ────────────────────────────────────────────────

export function computeNormDiagnostics({
  clsNorm = 0,
  patchNorms,
  gridSize = GRID_SIZE,
  outlierMultiplier = 1.5,
}) {
  const norms = Array.from(patchNorms || [], (v) => (Number.isFinite(v) ? Number(v) : 0));
  const n = norms.length;
  if (n === 0) {
    return {
      clsNorm: Number(clsNorm) || 0,
      patchMin: 0,
      patchMedian: 0,
      patchMean: 0,
      patchP95: 0,
      patchMax: 0,
      maxToMedianRatio: 1,
      outlierThreshold: 0,
      outlierCount: 0,
      topOutliers: [],
    };
  }

  const sorted = [...norms].sort((a, b) => a - b);
  const mid = Math.floor(n / 2);
  const patchMedian = n % 2 === 0 ? (sorted[mid - 1] + sorted[mid]) / 2 : sorted[mid];
  const patchMin = sorted[0];
  const patchMax = sorted[n - 1];
  const patchP95 = sorted[Math.min(n - 1, Math.floor(0.95 * (n - 1)))];
  const patchMean = norms.reduce((s, v) => s + v, 0) / n;
  const outlierThreshold = patchMedian * Math.max(1.05, Number(outlierMultiplier) || 1.5);
  const maxToMedianRatio = patchMedian > 0 ? patchMax / patchMedian : 1;

  const g = Math.max(1, Number(gridSize) || GRID_SIZE);
  const indexed = norms.map((val, idx) => ({
    index: idx,
    row: Math.floor(idx / g),
    col: idx % g,
    zone: classifyPatchZone(Math.floor(idx / g), idx % g, g),
    norm: val,
    ratioToMedian: patchMedian > 0 ? val / patchMedian : 1,
    isOutlier: val > outlierThreshold,
  }));
  indexed.sort((a, b) => b.norm - a.norm);

  return {
    clsNorm: Number(clsNorm) || 0,
    patchMin,
    patchMedian,
    patchMean,
    patchP95,
    patchMax,
    maxToMedianRatio,
    outlierThreshold,
    outlierCount: indexed.filter((x) => x.isOutlier).length,
    topOutliers: indexed.slice(0, 6),
  };
}

// ── Perturbation Robustness & Spatial Patch-Drift Audit (Wild + Multi-model) ─

/**
 * Compare a perturbed (or target) RAD-DINO feature bundle against a baseline feature bundle:
 *   - `clsCosine` & `clsDrift` (1 - clsCosine)
 *   - `meanPatchCosine` & `meanPatchDrift`
 *   - per-patch elementwise cosine stability `patchCosGrid` (1,369 values) & `patchDriftGrid` (1 - cos)
 *   - `meanPatchStability`, `minPatchStability`, `peakDriftRow`, `peakDriftCol`, `peakDriftZone`
 *   - quadrant mean drift map for spatial localization
 */
export function computePerturbationDrift(baseline, candidate, { gridSize = GRID_SIZE } = {}) {
  if (!baseline || !candidate) {
    throw new Error("computePerturbationDrift requires baseline and candidate feature results.");
  }
  const g = Math.max(1, Number(gridSize) || baseline.gridSize || GRID_SIZE);
  const d = Number(baseline.hidden) || HIDDEN_SIZE;
  const n = g * g;

  const clsCosine = cosineSimilarity(baseline.clsUnit, candidate.clsUnit);
  const clsDrift = Math.max(0, 1 - clsCosine);
  const meanPatchCosine = cosineSimilarity(baseline.meanPatchUnit, candidate.meanPatchUnit);
  const meanPatchDrift = Math.max(0, 1 - meanPatchCosine);

  const patchCosGrid = new Float32Array(n);
  const patchDriftGrid = new Float32Array(n);
  const pA = baseline.patchUnitFlat;
  const pB = candidate.patchUnitFlat;

  let sumCos = 0;
  let minCos = Infinity;
  let maxDrift = -Infinity;
  let peakIdx = 0;

  if (pA && pB && pA.length >= n * d && pB.length >= n * d) {
    for (let i = 0; i < n; i++) {
      const base = i * d;
      let dot = 0;
      for (let j = 0; j < d; j++) {
        dot += pA[base + j] * pB[base + j];
      }
      const c = Math.max(-1, Math.min(1, dot));
      const drift = Math.max(0, 1 - c);
      patchCosGrid[i] = c;
      patchDriftGrid[i] = drift;
      sumCos += c;
      if (c < minCos) minCos = c;
      if (drift > maxDrift) {
        maxDrift = drift;
        peakIdx = i;
      }
    }
  } else {
    patchCosGrid.fill(meanPatchCosine);
    patchDriftGrid.fill(meanPatchDrift);
    sumCos = meanPatchCosine * n;
    minCos = meanPatchCosine;
    maxDrift = meanPatchDrift;
  }

  const peakDriftRow = Math.floor(peakIdx / g);
  const peakDriftCol = peakIdx % g;
  const peakDriftZone = classifyPatchZone(peakDriftRow, peakDriftCol, g);
  const scale = g / GRID_SIZE;

  const quadrantDrifts = LUNG_QUADRANTS.map((q) => {
    const r0 = Math.max(0, Math.floor(q.rowMin * scale));
    const r1 = Math.min(g - 1, Math.ceil(q.rowMax * scale));
    const c0 = Math.max(0, Math.floor(q.colMin * scale));
    const c1 = Math.min(g - 1, Math.ceil(q.colMax * scale));
    let sum = 0;
    let cnt = 0;
    for (let r = r0; r <= r1; r++) {
      for (let c = c0; c <= c1; c++) {
        sum += patchDriftGrid[r * g + c];
        cnt += 1;
      }
    }
    return {
      id: q.id,
      label: q.label,
      shortLabel: q.shortLabel,
      meanDrift: cnt > 0 ? sum / cnt : 0,
    };
  }).sort((a, b) => b.meanDrift - a.meanDrift);

  return {
    clsCosine,
    clsDrift,
    meanPatchCosine,
    meanPatchDrift,
    meanPatchStability: n > 0 ? sumCos / n : 0,
    minPatchStability: Number.isFinite(minCos) ? minCos : 0,
    maxPatchDrift: Number.isFinite(maxDrift) ? maxDrift : 0,
    peakDriftRow,
    peakDriftCol,
    peakDriftZone,
    topDriftQuadrant: quadrantDrifts[0] || null,
    quadrantDrifts,
    patchCosGrid,
    patchDriftGrid,
  };
}

// ── k-NN Similarity Matrix, Clustering & LOO Evaluation (Practical) ──────────

export function computeSimilarityMatrix(items) {
  const n = Array.isArray(items) ? items.length : 0;
  const matrix = Array.from({ length: n }, () => new Array(n).fill(0));
  for (let i = 0; i < n; i++) {
    matrix[i][i] = 1.0;
    for (let j = i + 1; j < n; j++) {
      const sim = cosineSimilarity(items[i].embedding, items[j].embedding);
      matrix[i][j] = sim;
      matrix[j][i] = sim;
    }
  }
  return matrix;
}

export function rankNearestNeighbors(queryEmbedding, items, { excludeId = null } = {}) {
  const ranked = [];
  for (const item of items || []) {
    if (!item?.embedding) continue;
    if (excludeId != null && item.id === excludeId) continue;
    ranked.push({
      id: item.id,
      label: item.label,
      category: item.category || "",
      score: cosineSimilarity(queryEmbedding, item.embedding),
    });
  }
  ranked.sort((a, b) => b.score - a.score);
  return ranked.map((r, i) => ({ rank: i + 1, ...r }));
}

export function clusterNearDuplicates(items, threshold = 0.86) {
  const n = Array.isArray(items) ? items.length : 0;
  const matrix = computeSimilarityMatrix(items);
  const visited = new Uint8Array(n);
  const clusters = [];

  for (let i = 0; i < n; i++) {
    if (visited[i]) continue;
    const queue = [i];
    visited[i] = 1;
    const memberIndices = [];
    while (queue.length) {
      const cur = queue.shift();
      memberIndices.push(cur);
      for (let nxt = 0; nxt < n; nxt++) {
        if (!visited[nxt] && matrix[cur][nxt] >= threshold) {
          visited[nxt] = 1;
          queue.push(nxt);
        }
      }
    }

    let maxPairSim = 1;
    let minPairSim = 1;
    if (memberIndices.length > 1) {
      maxPairSim = -Infinity;
      minPairSim = Infinity;
      for (let a = 0; a < memberIndices.length; a++) {
        for (let b = a + 1; b < memberIndices.length; b++) {
          const s = matrix[memberIndices[a]][memberIndices[b]];
          if (s > maxPairSim) maxPairSim = s;
          if (s < minPairSim) minPairSim = s;
        }
      }
    }

    clusters.push({
      size: memberIndices.length,
      isDuplicateGroup: memberIndices.length > 1,
      minPairSim,
      maxPairSim,
      members: memberIndices.map((idx) => ({
        index: idx,
        id: items[idx].id,
        label: items[idx].label,
      })),
    });
  }

  clusters.sort((a, b) => b.size - a.size || b.maxPairSim - a.maxPairSim);
  return { matrix, clusters };
}

// ── Stage 1 -> Stage 2 Clinical Study-Note Synthesis & Ranking (Multi-model) ─

/**
 * Derive a research study-note cloze sentence containing `[MASK]` grounded in Stage 1 RAD-DINO
 * visual telemetry (deviation from symmetric baseline + top-drift anatomical lung quadrant).
 */
export function buildResearchStudyNote({
  phantomId = "",
  clsDriftFromBaseline = 0,
  topDriftQuadrant = null,
  asymmetryIndex = 0,
} = {}) {
  const zoneLabel = topDriftQuadrant?.label || "Thoracic Field";
  const zoneId = topDriftQuadrant?.id || "";

  if (clsDriftFromBaseline < 0.03 && asymmetryIndex < 0.04) {
    return {
      inferredFocus: "Symmetric / Baseline",
      maskedNote:
        "PA chest research phantom demonstrates [MASK] bilateral lung fields with symmetric costophrenic angles and unremarkable mediastinum.",
      rationale:
        `Low visual drift from symmetric baseline (CLS drift ${clsDriftFromBaseline.toFixed(4)}, ` +
        `hemithorax asymmetry ${asymmetryIndex.toFixed(4)}).`,
    };
  }

  if (zoneId === "mediastinum" || phantomId === "cardiomegaly-phantom") {
    return {
      inferredFocus: "Mediastinum / Cardiac",
      maskedNote:
        "PA chest research phantom shows widening of the central cardiomediastinal border suggestive of [MASK] on non-clinical review.",
      rationale: `Peak Stage 1 patch deviation localized to ${zoneLabel} (CLS drift ${
        clsDriftFromBaseline.toFixed(4)
      }).`,
    };
  }

  if (zoneId === "left-upper" && phantomId === "device-artifact") {
    return {
      inferredFocus: "Left Upper Lung",
      maskedNote:
        "PA chest research phantom shows a radiopaque left infraclavicular [MASK] box with dual leads projecting into the heart.",
      rationale: `High-intensity focal Stage 1 patch deviation in ${zoneLabel} (CLS drift ${
        clsDriftFromBaseline.toFixed(4)
      }).`,
    };
  }

  const sideDesc = zoneLabel.toLowerCase();
  return {
    inferredFocus: zoneLabel,
    maskedNote:
      `PA chest research phantom demonstrates focal ${sideDesc} [MASK] with altered local patch representation compared to baseline.`,
    rationale:
      `Peak Stage 1 37×37 patch drift localized to ${zoneLabel} (CLS drift ${
        clsDriftFromBaseline.toFixed(4)
      }, ` +
      `bilateral asymmetry ${asymmetryIndex.toFixed(4)}).`,
  };
}

/**
 * Rank research study-note templates by fusing Stage 1 RAD-DINO spatial-zone alignment with
 * Stage 2 Bio_ClinicalBERT candidate-term probability mass.
 */
export function rankStudyNoteMatches({
  inferredFocus = "Symmetric / Baseline",
  topDriftQuadrant = null,
  candidateScores = [],
  templates = STUDY_NOTE_TEMPLATES,
} = {}) {
  const probByWord = new Map();
  let maxProb = 0;
  for (const s of candidateScores || []) {
    const w = String(s?.word || "").trim().toLowerCase();
    const p = Number(s?.prob) || 0;
    if (w) {
      probByWord.set(w, p);
      if (p > maxProb) maxProb = p;
    }
  }
  const normDiv = maxProb > 1e-9 ? maxProb : 1;

  const ranked = (templates || []).map((tpl) => {
    const focusMatch = tpl.targetZone === inferredFocus
      ? 1.0
      : tpl.targetZone === topDriftQuadrant?.label
      ? 0.75
      : 0.2;

    let termSum = 0;
    let bestTerm = tpl.keyTerms?.[0] || "";
    let bestTermProb = 0;
    for (const term of tpl.keyTerms || []) {
      const p = probByWord.get(String(term).toLowerCase()) || 0;
      termSum += p;
      if (p >= bestTermProb) {
        bestTermProb = p;
        bestTerm = term;
      }
    }
    const termNorm = Math.min(1, bestTermProb / normDiv);
    const combinedScore = 0.55 * focusMatch + 0.45 * termNorm;

    return {
      id: tpl.id,
      title: tpl.title,
      targetZone: tpl.targetZone,
      template: tpl.template,
      stage1ZoneAlignment: focusMatch,
      stage2BestTerm: bestTerm,
      stage2BestProb: bestTermProb,
      stage2KeyMass: termSum,
      combinedScore,
    };
  });

  ranked.sort((a, b) => b.combinedScore - a.combinedScore);
  return ranked.map((r, i) => ({ rank: i + 1, ...r }));
}

// ── Image Dimension & Flattening Guards ──────────────────────────────────────

export function validateImageDimensions(width, height) {
  const w = Number(width);
  const h = Number(height);
  if (!Number.isFinite(w) || !Number.isFinite(h) || w < MIN_IMAGE_EDGE || h < MIN_IMAGE_EDGE) {
    return {
      ok: false,
      width: 0,
      height: 0,
      error:
        "Image has invalid 0×0 or unreadable dimensions. Choose a valid PNG, JPEG, or WebP radiograph.",
    };
  }
  if (w > MAX_IMAGE_EDGE || h > MAX_IMAGE_EDGE) {
    return {
      ok: false,
      width: 0,
      height: 0,
      error: `Image dimensions (${Math.round(w)}×${
        Math.round(h)
      }) exceed browser safety limit (${MAX_IMAGE_EDGE}px).`,
    };
  }
  return { ok: true, width: Math.round(w), height: Math.round(h), error: null };
}

export function computeBoundedDimensions(width, height, maxEdge = IMAGE_SIZE) {
  const check = validateImageDimensions(width, height);
  if (!check.ok) throw new Error(check.error);
  const limit = Math.max(16, Math.round(Number(maxEdge) || IMAGE_SIZE));
  const longest = Math.max(check.width, check.height);
  if (longest <= limit) {
    return { width: check.width, height: check.height, scale: 1 };
  }
  const scale = limit / longest;
  return {
    width: Math.max(1, Math.round(check.width * scale)),
    height: Math.max(1, Math.round(check.height * scale)),
    scale,
  };
}

export function flattenRgbaToBlackRgb(rgba, width, height) {
  const check = validateImageDimensions(width, height);
  if (!check.ok) throw new Error(check.error);
  const pixels = check.width * check.height;
  if (!rgba || rgba.length < pixels * 4) {
    throw new Error(`RGBA buffer too short (${rgba?.length ?? 0} < ${pixels * 4}).`);
  }
  const rgb = new Uint8ClampedArray(pixels * 3);
  for (let i = 0, o = 0; i < pixels * 4; i += 4, o += 3) {
    const a = rgba[i + 3] / 255;
    rgb[o] = Math.round(rgba[i] * a);
    rgb[o + 1] = Math.round(rgba[i + 1] * a);
    rgb[o + 2] = Math.round(rgba[i + 2] * a);
  }
  return rgb;
}

// ── Formula-Safe RFC 4180 CSV & JSON Exports ─────────────────────────────────

const FORMULA_LEAD_RE = /^[\t\r\n ]*[=+\-@\t\r]/;

export function escapeCsvCell(value) {
  let s = value == null ? "" : String(value);
  if (FORMULA_LEAD_RE.test(s)) {
    s = "'" + s;
  }
  if (/[",\r\n]/.test(s)) {
    s = '"' + s.replace(/"/g, '""') + '"';
  }
  return s;
}

export function formatExportCsv(rows, columns) {
  const cols = Array.isArray(columns) ? columns : [];
  const lines = [cols.map(escapeCsvCell).join(",")];
  for (const row of rows || []) {
    lines.push(cols.map((c) => escapeCsvCell(row?.[c])).join(","));
  }
  return lines.join("\r\n") + "\r\n";
}

export function buildSimilarityMatrixCsv(items, matrix) {
  const list = Array.isArray(items) ? items : [];
  const seen = new Map();
  const reserved = new Set(["phantom", "category"]);
  const colHeaders = list.map((item, idx) => {
    const base = String(item?.label || `phantom-${idx + 1}`);
    const count = (seen.get(base) || 0) + 1;
    seen.set(base, count);
    if (count > 1) return `${base} (#${count})`;
    if (reserved.has(base.toLowerCase())) return `${base} (sim)`;
    return base;
  });

  const headers = ["phantom", "category", ...colHeaders];
  const lines = [headers.map(escapeCsvCell).join(",")];
  for (let r = 0; r < list.length; r++) {
    const it = list[r];
    const rowValues = [
      it?.label ?? "",
      it?.category ?? "",
      ...list.map((_, c) => Number((matrix?.[r]?.[c] ?? 0).toFixed(4))),
    ];
    lines.push(rowValues.map(escapeCsvCell).join(","));
  }
  return lines.join("\r\n") + "\r\n";
}

export function formatExportJson(payload) {
  return (
    JSON.stringify(
      {
        upstreamModel: UPSTREAM_MODEL,
        onnxRepo: ONNX_REPO,
        task: TASK,
        architecture: ARCHITECTURE,
        license: LICENSE_NAME,
        licenseUrl: LICENSE_URL,
        disclaimer: RESEARCH_DISCLAIMER,
        exportedAt: new Date().toISOString(),
        ...payload,
      },
      null,
      2,
    ) + "\n"
  );
}
