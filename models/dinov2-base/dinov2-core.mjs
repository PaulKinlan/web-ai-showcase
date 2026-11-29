// Pure, browser-free core mathematics, tensor unpacking, 16x16 patch-to-patch cosine heatmaps,
// 3-component RGB PCA, high-norm artifact/outlier diagnostics, cross-image patch correspondence,
// near-duplicate clustering, multi-object crop Re-ID similarity, and formula-safe exports
// for Meta DINOv2-Base (facebook/dinov2-base -> Xenova/dinov2-base, Apache-2.0).

export const SLUG = "dinov2-base";
export const UPSTREAM_MODEL = "facebook/dinov2-base";
export const ONNX_REPO = "Xenova/dinov2-base";
export const DFINE_UPSTREAM_MODEL = "ustc-community/dfine-small-obj365";
export const DFINE_ONNX_REPO = "onnx-community/dfine_s_obj365-ONNX";
export const DFINE_SIZE_MB = 11.33;

export const TASK = "image-feature-extraction";
export const MODALITY = "vision";
export const ARCHITECTURE = "Dinov2Model";
export const MODEL_TYPE = "dinov2";
export const LICENSE_NAME = "Apache-2.0";
export const LICENSE_URL = "https://huggingface.co/facebook/dinov2-base";
export const PAPER_URL = "https://arxiv.org/abs/2304.07193";
export const REGISTERS_PAPER_URL = "https://arxiv.org/abs/2309.16588";

export const NUM_PARAMS_M = 86.6;
export const HIDDEN_SIZE = 768;
export const NUM_LAYERS = 12;
export const NUM_HEADS = 12;
export const INTERMEDIATE_SIZE = 3072;
export const PATCH_SIZE = 14;
export const IMAGE_SIZE = 224;
export const RESIZE_SHORTEST_EDGE = 256;
export const GRID_SIZE = 16;
export const NUM_PATCHES = GRID_SIZE * GRID_SIZE; // 256
export const NUM_REGISTERS = 0; // Register-free DINOv2-Base (0 registers)
export const TOTAL_TOKENS = 1 + NUM_REGISTERS + NUM_PATCHES; // 257
export const TOTAL_TENSOR_ELEMENTS = TOTAL_TOKENS * HIDDEN_SIZE; // 197,376

export const DEVICE = "wasm";
export const DTYPE = "q8";
export const WASM_DTYPE = "q8";
export const WASM_BYTES = 90974542;
export const WASM_SIZE_MB = 90.97;
export const UINT8_SIZE_MB = 87.00;
export const Q4_SIZE_MB = 56.43;
export const Q4F16_SIZE_MB = 49.54;
export const FP16_SIZE_MB = 173.48;
export const FP32_SIZE_MB = 346.56;
export const COMBINED_PIPELINE_MB = 102.3;

export const MIN_IMAGE_EDGE = 1;
export const MAX_IMAGE_EDGE = 16384;

/**
 * Curated, rights-verified sample photos from media/manifest.json (zero unledgered rasters).
 * Every path is repo-relative under media/assets/*.jpg and credited via public/image-credit.js.
 */
export const PRESET_IMAGES = [
  {
    id: "obj-cat",
    label: "Domestic cat",
    category: "Animal",
    repoPath: "media/assets/obj-cat.jpg",
    alt: "Black-and-white domestic cat sitting on a sofa",
    width: 1200,
    height: 1600,
    license: "CC BY-SA 4.0",
    credit: "Smirkybec",
  },
  {
    id: "dog-outdoor",
    label: "Dog on grass",
    category: "Animal",
    repoPath: "media/assets/dog-outdoor.jpg",
    alt: "Dog standing on grass in front of a wire fence",
    width: 1275,
    height: 978,
    license: "CC BY 4.0",
    credit: "Collins, Tudor Washington, 1898-1970, photographer",
  },
  {
    id: "bicycle-object",
    label: "Mountain bike",
    category: "Object",
    repoPath: "media/assets/bicycle-object.jpg",
    alt: "Mountain bike leaning against a plain wall",
    width: 1600,
    height: 1200,
    license: "Public domain",
    credit: "Ingolfson",
  },
  {
    id: "food-pizza",
    label: "Pizza on plate",
    category: "Food",
    repoPath: "media/assets/food-pizza.jpg",
    alt: "Pizza on a round plate with a fork",
    width: 1280,
    height: 960,
    license: "CC BY-SA 4.0",
    credit: "JIP",
  },
  {
    id: "food-salad",
    label: "Vegetable salad",
    category: "Food",
    repoPath: "media/assets/food-salad.jpg",
    alt: "Bowl of mixed vegetable salad",
    width: 1280,
    height: 720,
    license: "CC BY-SA 4.0",
    credit: "Suyash Dwivedi",
  },
  {
    id: "food-sushi",
    label: "Sushi platter",
    category: "Food",
    repoPath: "media/assets/food-sushi.jpg",
    alt: "Sushi rolls arranged on a plate",
    width: 1024,
    height: 768,
    license: "CC BY-SA 2.0",
    credit: "Priscila Guimarães",
  },
  {
    id: "face-woman-cup",
    label: "Portrait + cup A",
    category: "Portrait (same subject)",
    repoPath: "media/assets/face-woman-cup.jpg",
    alt: "Smiling woman in an orange shirt holding a glass (shot A)",
    width: 1280,
    height: 1280,
    license: "CC BY-SA 4.0",
    credit: "Basile Morin",
  },
  {
    id: "face-woman-cup2",
    label: "Portrait + cup B",
    category: "Portrait (same subject)",
    repoPath: "media/assets/face-woman-cup2.jpg",
    alt: "Smiling woman in an orange shirt holding a cup and bottle (shot B)",
    width: 1280,
    height: 1280,
    license: "CC BY-SA 4.0",
    credit: "Basile Morin",
  },
  {
    id: "face-young-woman",
    label: "Young woman portrait",
    category: "Portrait",
    repoPath: "media/assets/face-young-woman.jpg",
    alt: "Close-up portrait of a smiling young woman",
    width: 1280,
    height: 850,
    license: "CC BY-SA 3.0",
    credit: "Graham Crumb",
  },
  {
    id: "face-old-woman",
    label: "Elderly woman portrait",
    category: "Portrait",
    repoPath: "media/assets/face-old-woman.jpg",
    alt: "Close-up portrait of a smiling elderly woman",
    width: 1280,
    height: 850,
    license: "CC BY-SA 3.0",
    credit: "Graham Crumb",
  },
  {
    id: "mountain-landscape",
    label: "Pahalgam Valley",
    category: "Landscape",
    repoPath: "media/assets/mountain-landscape.jpg",
    alt: "Mountain valley landscape in Pahalgam",
    width: 1600,
    height: 893,
    license: "CC BY-SA 3.0",
    credit: "KennyOMG",
  },
  {
    id: "obj-river",
    label: "Yosemite Valley",
    category: "Landscape",
    repoPath: "media/assets/obj-river.jpg",
    alt: "River and mountains in Yosemite Valley",
    width: 1280,
    height: 848,
    license: "CC BY-SA 3.0",
    credit: "King of Hearts",
  },
  {
    id: "obj-room",
    label: "Bedroom interior",
    category: "Indoor",
    repoPath: "media/assets/obj-room.jpg",
    alt: "Indoor bedroom scene with pillows, picture frames, bed, and chairs",
    width: 1280,
    height: 854,
    license: "CC BY-SA 4.0",
    credit: "Sgerbic",
  },
  {
    id: "fruit-still-life",
    label: "Citrus fruits",
    category: "Objects",
    repoPath: "media/assets/fruit-still-life.jpg",
    alt: "Cluster of ripe citrus fruits arranged on a surface",
    width: 1600,
    height: 1054,
    license: "Public domain",
    credit: "Scott Bauer, USDA",
  },
  {
    id: "people-group-hike",
    label: "Group hike",
    category: "Scene",
    repoPath: "media/assets/people-group-hike.jpg",
    alt: "Group of friends hiking outdoors with backpacks",
    width: 1280,
    height: 853,
    license: "CC0",
    credit: "Altitonantis",
  },
  {
    id: "city-street",
    label: "Evora street",
    category: "Scene",
    repoPath: "media/assets/city-street.jpg",
    alt: "Pedestrian cobblestone street scene in Evora",
    width: 1063,
    height: 1600,
    license: "CC BY 2.0",
    credit: "Ken & Nyetta",
  },
];

export const CORRESPONDENCE_PAIRS = [
  {
    id: "same-subject-cup",
    label: "Same Subject (Cup A ↔ B)",
    sourceId: "face-woman-cup",
    targetId: "face-woman-cup2",
    defaultPatch: { row: 5, col: 7 },
    note:
      "Click the face, orange shirt, or glass in Shot A to locate the matching patch in Shot B.",
  },
  {
    id: "cat-to-dog",
    label: "Cat ↔ Dog (Cross-Species)",
    sourceId: "obj-cat",
    targetId: "dog-outdoor",
    defaultPatch: { row: 5, col: 8 },
    note:
      "Self-supervised part semantics: click the cat's head, ear, or torso to find the dog's corresponding region.",
  },
  {
    id: "portrait-to-portrait",
    label: "Portrait ↔ Portrait",
    sourceId: "face-young-woman",
    targetId: "face-old-woman",
    defaultPatch: { row: 6, col: 7 },
    note:
      "Cross-identity correspondence: eyes, nose, smile, and hair align across different people with zero labels.",
  },
  {
    id: "valley-to-valley",
    label: "Mountain Valley ↔ Yosemite",
    sourceId: "mountain-landscape",
    targetId: "obj-river",
    defaultPatch: { row: 4, col: 8 },
    note:
      "Scene geometry correspondence: sky, ridgelines, trees, and valley floor match without supervision.",
  },
  {
    id: "cat-vs-pizza",
    label: "Cat ↔ Pizza (Negative Control)",
    sourceId: "obj-cat",
    targetId: "food-pizza",
    defaultPatch: { row: 6, col: 8 },
    note:
      "Unrelated scenes stay lower-cosine across patches, proving matches track semantic similarity rather than coordinates.",
  },
];

export const REID_PRESETS = [
  "obj-room",
  "people-group-hike",
  "food-sushi",
  "fruit-still-life",
  "city-street",
  "bicycle-object",
];

/**
 * Resolve a repo-relative media path against dinov2-core.mjs (2 levels below repo root:
 * models/dinov2-base/dinov2-core.mjs -> ../../media/assets/...). Works from overview AND
 * every nested ladder rung (/basics/, /practical/, /wild/, /multi-model/).
 */
export function resolveMediaUrl(repoPath) {
  const clean = String(repoPath || "").replace(/^\/+/, "");
  return new URL("../../" + clean, import.meta.url).href;
}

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
 * Unpack DINOv2-Base last_hidden_state ([1, 257, 768] or [257, 768]) into:
 *   - real `nanCount` across all seqLen * hidden tensor entries (197,376 entries, never hardcoded!)
 *   - index 0: [CLS] token (clsNorm + clsUnit)
 *   - indices 1..256: 16x16 = 256 spatial patch tokens (0 register tokens)
 *   - meanPatchUnit and fusedUnit (L2-normalized [CLS]_unit + meanPatch_unit)
 */
export function unpackDinov2HiddenState(data, dims) {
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

  // Indices 1..end: 16x16 spatial patch tokens (DINOv2-Base has 0 registers)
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
    clsUnit,
    meanPatchUnit,
    fusedUnit,
    patchNorms,
    patchCosToCls,
    patchUnitFlat,
  };
}

// ── Single-Image Patch-to-Patch Cosine Similarity Heatmap ────────────────────

/**
 * Compute cosine similarity from patch (queryRow, queryCol) to every patch in the same 16x16 grid.
 */
export function computePatchToPatchHeatmap({
  patchUnitFlat,
  gridSize = GRID_SIZE,
  dim = HIDDEN_SIZE,
  queryRow = 8,
  queryCol = 8,
  highMatchThreshold = 0.6,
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
    others.push({
      index: i,
      row: Math.floor(i / g),
      col: i % g,
      score: simGrid[i],
    });
  }
  others.sort((a, b) => b.score - a.score);

  return {
    queryIndex: qIdx,
    queryRow: qRow,
    queryCol: qCol,
    simGrid,
    minScore: Number.isFinite(minScore) ? minScore : 0,
    maxScore: Number.isFinite(maxScore) ? maxScore : 0,
    meanScore: n > 0 ? sumScore / n : 0,
    highMatchCount,
    topMatches: others.slice(0, Math.max(1, Math.min(topK, others.length))),
  };
}

// ── 3-Channel Power-Iteration PCA over Spatial Patch Features ────────────────

/**
 * Deterministic 3-component PCA via power iteration + Hotelling deflation on [256, 768] patches,
 * mapping the 3 principal axes to RGB [0..255] to expose emergent object-part segmentation.
 */
export function computePatchPcaRgb(
  patchFlat,
  numPatches,
  dim,
  { iterations = 32, mask = null } = {},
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
    let lo = Infinity;
    let hi = -Infinity;
    for (let idx = 0; idx < m; idx++) {
      const val = ch[activeIndices[idx]];
      if (val < lo) lo = val;
      if (val > hi) hi = val;
    }
    const span = hi - lo;
    for (let i = 0; i < n; i++) {
      if (mask && !mask[i]) {
        rgb[i * 3 + c] = 0;
      } else {
        const norm = span > 1e-9 ? Math.max(0, Math.min(1, (ch[i] - lo) / span)) : 0.5;
        rgb[i * 3 + c] = Math.round(norm * 255);
      }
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

/**
 * Compute foreground boolean mask from PC1 (orienting center > border so subjects isolate cleanly).
 */
export function buildForegroundMask(pc1, gridSize = GRID_SIZE, thresholdNorm = 0.45) {
  const n = pc1.length;
  const mask = new Uint8Array(n);
  if (n === 0) {
    return { mask, foregroundCount: 0, inverted: false, normalized: new Float32Array(0) };
  }

  let lo = Infinity;
  let hi = -Infinity;
  for (let i = 0; i < n; i++) {
    if (pc1[i] < lo) lo = pc1[i];
    if (pc1[i] > hi) hi = pc1[i];
  }
  const span = hi - lo || 1;
  const norm = new Float32Array(n);
  for (let i = 0; i < n; i++) norm[i] = (pc1[i] - lo) / span;

  let centerSum = 0;
  let centerCount = 0;
  let borderSum = 0;
  let borderCount = 0;
  const side = Math.max(1, Number(gridSize) || largestSquareSide(n));
  for (let r = 0; r < side; r++) {
    for (let c = 0; c < side; c++) {
      const i = r * side + c;
      if (i >= n) continue;
      const isBorder = r === 0 || c === 0 || r === side - 1 || c === side - 1;
      if (isBorder) {
        borderSum += norm[i];
        borderCount += 1;
      } else {
        centerSum += norm[i];
        centerCount += 1;
      }
    }
  }
  const centerMean = centerCount ? centerSum / centerCount : 0.5;
  const borderMean = borderCount ? borderSum / borderCount : 0.5;
  const inverted = centerMean < borderMean;

  let fgCount = 0;
  for (let i = 0; i < n; i++) {
    const score = inverted ? 1 - norm[i] : norm[i];
    norm[i] = score;
    if (score >= thresholdNorm) {
      mask[i] = 1;
      fgCount += 1;
    }
  }
  return { mask, foregroundCount: fgCount, inverted, normalized: norm };
}

// ── Patch L2-Norm Artifact / Outlier Diagnostics (Register-Free ViT Story) ───

function quantile(sorted, q) {
  if (!sorted.length) return 0;
  const pos = (sorted.length - 1) * q;
  const base = Math.floor(pos);
  const rest = pos - base;
  if (sorted[base + 1] !== undefined) {
    return sorted[base] + rest * (sorted[base + 1] - sorted[base]);
  }
  return sorted[base];
}

/**
 * Quantify patch L2-norm distribution and high-norm artifact spikes in register-free DINOv2-Base.
 */
export function computeNormDiagnostics({
  clsNorm = 0,
  patchNorms = [],
  gridSize = GRID_SIZE,
  outlierMultiplier = 1.5,
}) {
  const norms = Array.from(patchNorms, Number).filter((v) => Number.isFinite(v));
  const n = norms.length;
  const side = Math.max(1, Number(gridSize) || largestSquareSide(n));

  if (n === 0) {
    return {
      clsNorm: Number(clsNorm) || 0,
      patchCount: 0,
      patchMin: 0,
      patchMedian: 0,
      patchMean: 0,
      patchStd: 0,
      patchP90: 0,
      patchP95: 0,
      patchMax: 0,
      patchRange: 0,
      maxToMinRatio: 0,
      maxToMedianRatio: 0,
      maxToMeanRatio: 0,
      coeffOfVariation: 0,
      outlierThreshold: 0,
      outlierCount: 0,
      highNormCount: 0,
      zScoreOutlierCount: 0,
      topOutliers: [],
    };
  }

  const sorted = [...norms].sort((a, b) => a - b);
  const patchMin = sorted[0];
  const patchMax = sorted[n - 1];
  const patchRange = patchMax - patchMin;
  const patchMedian = quantile(sorted, 0.5);
  const patchP90 = quantile(sorted, 0.9);
  const patchP95 = quantile(sorted, 0.95);
  const patchMean = norms.reduce((acc, v) => acc + v, 0) / n;
  const variance = norms.reduce((acc, v) => acc + (v - patchMean) ** 2, 0) / n;
  const patchStd = Math.sqrt(variance);

  const outlierThreshold = patchMedian * outlierMultiplier;
  const highThreshold = patchMean + 2 * patchStd;
  const zThreshold = patchMean + 3 * patchStd;

  const outliers = [];
  let highNormCount = 0;
  let zScoreOutlierCount = 0;
  for (let i = 0; i < n; i++) {
    const val = norms[i];
    if (patchStd > 1e-9 && val > highThreshold) highNormCount += 1;
    if (patchStd > 1e-9 && val > zThreshold) zScoreOutlierCount += 1;
    if (val > outlierThreshold) {
      outliers.push({
        index: i,
        row: Math.floor(i / side),
        col: i % side,
        norm: val,
        ratioToMedian: patchMedian > 0 ? val / patchMedian : 0,
      });
    }
  }
  outliers.sort((a, b) => b.norm - a.norm);

  const ranked = norms
    .map((val, i) => ({
      index: i,
      row: Math.floor(i / side),
      col: i % side,
      norm: val,
      ratioToMedian: patchMedian > 0 ? val / patchMedian : 0,
      isOutlier: val > outlierThreshold || (patchStd > 1e-9 && val > highThreshold),
    }))
    .sort((a, b) => b.norm - a.norm);

  return {
    clsNorm: Number(clsNorm) || 0,
    patchCount: n,
    patchMin,
    patchMedian,
    patchMean,
    patchStd,
    patchP90,
    patchP95,
    patchMax,
    patchRange,
    maxToMinRatio: patchMin > 0 ? patchMax / patchMin : 0,
    maxToMedianRatio: patchMedian > 0 ? patchMax / patchMedian : 0,
    maxToMeanRatio: patchMean > 0 ? patchMax / patchMean : 0,
    coeffOfVariation: patchMean > 0 ? patchStd / patchMean : 0,
    outlierThreshold,
    outlierCount: outliers.length,
    highNormCount,
    zScoreOutlierCount,
    topOutliers: ranked.slice(0, 8),
  };
}

// ── Cross-Image Dense Patch Correspondence (256 x 256 Cosine Matrix) ─────────

export function computePatchCorrespondence({
  patchUnitFlatA,
  gridSizeA = GRID_SIZE,
  patchUnitFlatB,
  gridSizeB = GRID_SIZE,
  dim = HIDDEN_SIZE,
  queryRow = 8,
  queryCol = 8,
  topK = 5,
}) {
  const gA = Math.max(1, Number(gridSizeA));
  const gB = Math.max(1, Number(gridSizeB));
  const d = Math.max(1, Number(dim));
  const nA = gA * gA;
  const nB = gB * gB;

  const qRow = Math.max(0, Math.min(gA - 1, Math.floor(Number(queryRow) || 0)));
  const qCol = Math.max(0, Math.min(gA - 1, Math.floor(Number(queryCol) || 0)));
  const qIdx = qRow * gA + qCol;
  const qBase = qIdx * d;

  const simGrid = new Float32Array(nB);
  let bestIdx = 0;
  let bestScore = -Infinity;
  let minScore = Infinity;
  let sumScore = 0;

  for (let b = 0; b < nB; b++) {
    const bBase = b * d;
    let dot = 0;
    for (let j = 0; j < d; j++) dot += patchUnitFlatA[qBase + j] * patchUnitFlatB[bBase + j];
    const sim = Math.max(-1, Math.min(1, dot));
    simGrid[b] = sim;
    sumScore += sim;
    if (sim < minScore) minScore = sim;
    if (sim > bestScore) {
      bestScore = sim;
      bestIdx = b;
    }
  }

  const bestRow = Math.floor(bestIdx / gB);
  const bestCol = bestIdx % gB;

  const rankedIndices = Array.from({ length: nB }, (_, i) => i);
  rankedIndices.sort((i, j) => simGrid[j] - simGrid[i]);
  const topMatches = rankedIndices.slice(0, Math.max(1, Math.min(topK, nB))).map((idx, rank) => ({
    rank: rank + 1,
    index: idx,
    row: Math.floor(idx / gB),
    col: idx % gB,
    score: simGrid[idx],
  }));

  const bBestBase = bestIdx * d;
  let reverseBestIdx = 0;
  let reverseBestScore = -Infinity;
  for (let a = 0; a < nA; a++) {
    const aBase = a * d;
    let dot = 0;
    for (let j = 0; j < d; j++) dot += patchUnitFlatB[bBestBase + j] * patchUnitFlatA[aBase + j];
    if (dot > reverseBestScore) {
      reverseBestScore = dot;
      reverseBestIdx = a;
    }
  }
  const reverseRow = Math.floor(reverseBestIdx / gA);
  const reverseCol = reverseBestIdx % gA;
  const cycleDistancePatches = Math.hypot(reverseRow - qRow, reverseCol - qCol);
  const cycleConsistent = cycleDistancePatches <= 1.5;

  return {
    queryIndex: qIdx,
    queryRow: qRow,
    queryCol: qCol,
    simGrid,
    minScore: Number.isFinite(minScore) ? minScore : 0,
    maxScore: Number.isFinite(bestScore) ? bestScore : 0,
    meanScore: nB > 0 ? sumScore / nB : 0,
    bestIndex: bestIdx,
    bestRow,
    bestCol,
    bestScore: Number.isFinite(bestScore) ? bestScore : 0,
    topMatches,
    reverseIndex: reverseBestIdx,
    reverseRow,
    reverseCol,
    cycleDistancePatches,
    cycleConsistent,
  };
}

export function findMutualCorrespondences({
  patchUnitFlatA,
  gridSizeA = GRID_SIZE,
  patchUnitFlatB,
  gridSizeB = GRID_SIZE,
  dim = HIDDEN_SIZE,
  maxPairs = 5,
  minSpatialGap = 2.2,
}) {
  const gA = Math.max(1, Number(gridSizeA));
  const gB = Math.max(1, Number(gridSizeB));
  const d = Math.max(1, Number(dim));
  const nA = gA * gA;
  const nB = gB * gB;

  const bestBForA = new Int32Array(nA);
  const bestScoreForA = new Float32Array(nA);
  const bestAForB = new Int32Array(nB);
  const bestScoreForB = new Float32Array(nB);
  bestScoreForB.fill(-Infinity);

  for (let a = 0; a < nA; a++) {
    const aBase = a * d;
    let bestB = 0;
    let bestS = -Infinity;
    for (let b = 0; b < nB; b++) {
      const bBase = b * d;
      let dot = 0;
      for (let j = 0; j < d; j++) dot += patchUnitFlatA[aBase + j] * patchUnitFlatB[bBase + j];
      if (dot > bestS) {
        bestS = dot;
        bestB = b;
      }
      if (dot > bestScoreForB[b]) {
        bestScoreForB[b] = dot;
        bestAForB[b] = a;
      }
    }
    bestBForA[a] = bestB;
    bestScoreForA[a] = bestS;
  }

  const mutual = [];
  for (let a = 0; a < nA; a++) {
    const b = bestBForA[a];
    if (bestAForB[b] === a) {
      mutual.push({
        sourceIndex: a,
        sourceRow: Math.floor(a / gA),
        sourceCol: a % gA,
        targetIndex: b,
        targetRow: Math.floor(b / gB),
        targetCol: b % gB,
        score: Math.max(-1, Math.min(1, bestScoreForA[a])),
      });
    }
  }

  mutual.sort((x, y) => y.score - x.score);

  const selected = [];
  for (const cand of mutual) {
    const tooClose = selected.some(
      (s) =>
        Math.hypot(s.sourceRow - cand.sourceRow, s.sourceCol - cand.sourceCol) < minSpatialGap ||
        Math.hypot(s.targetRow - cand.targetRow, s.targetCol - cand.targetCol) < minSpatialGap,
    );
    if (!tooClose) {
      selected.push(cand);
      if (selected.length >= maxPairs) break;
    }
  }

  return {
    totalMutualCount: mutual.length,
    pairs: selected,
  };
}

// ── Visual Search Matrix, Clustering & Crop Re-ID ────────────────────────────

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

export function clusterNearDuplicates(items, threshold = 0.72) {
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

/**
 * Rank visual twins for a selected cropped object (index `queryIndex`) across all embedded crops
 * from Stage 1 D-FINE 365 -> Stage 2 DINOv2-Base.
 */
export function rankCropTwins(queryIndex, crops) {
  const list = Array.isArray(crops) ? crops : [];
  const q = list[queryIndex];
  if (!q || !q.embedding) return [];
  const matches = [];
  for (let i = 0; i < list.length; i++) {
    if (i === queryIndex || !list[i]?.embedding) continue;
    matches.push({
      index: i,
      id: list[i].id ?? `crop-${i + 1}`,
      label: list[i].label || `Object #${i + 1}`,
      sourceLabel: list[i].sourceLabel || "",
      detScore: Number(list[i].detScore ?? list[i].score ?? 0),
      cosine: cosineSimilarity(q.embedding, list[i].embedding),
      sameLabel: String(list[i].label || "").toLowerCase() === String(q.label || "").toLowerCase(),
    });
  }
  matches.sort((a, b) => b.cosine - a.cosine);
  return matches.map((m, idx) => ({ rank: idx + 1, ...m }));
}

// ── Image Dimension & White-Flatten Guards ───────────────────────────────────

export function validateImageDimensions(width, height) {
  const w = Number(width);
  const h = Number(height);
  if (!Number.isFinite(w) || !Number.isFinite(h) || w < MIN_IMAGE_EDGE || h < MIN_IMAGE_EDGE) {
    return {
      ok: false,
      width: 0,
      height: 0,
      error:
        "Image has invalid 0×0 or unreadable dimensions. Choose a valid PNG, JPEG, or WebP photo.",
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

export function computeBoundedDimensions(width, height, maxEdge = 448) {
  const check = validateImageDimensions(width, height);
  if (!check.ok) throw new Error(check.error);
  const limit = Math.max(16, Math.round(Number(maxEdge) || 448));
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

export function flattenRgbaToWhiteRgb(rgba, width, height) {
  const check = validateImageDimensions(width, height);
  if (!check.ok) throw new Error(check.error);
  const pixels = check.width * check.height;
  if (!rgba || rgba.length < pixels * 4) {
    throw new Error(`RGBA buffer too short (${rgba?.length ?? 0} < ${pixels * 4}).`);
  }
  const rgb = new Uint8ClampedArray(pixels * 3);
  for (let i = 0, o = 0; i < pixels * 4; i += 4, o += 3) {
    const a = rgba[i + 3] / 255;
    const inv = 1 - a;
    rgb[o] = Math.round(rgba[i] * a + 255 * inv);
    rgb[o + 1] = Math.round(rgba[i + 1] * a + 255 * inv);
    rgb[o + 2] = Math.round(rgba[i + 2] * a + 255 * inv);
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
  const reserved = new Set(["photo", "category"]);
  const colHeaders = list.map((item, idx) => {
    const base = String(item?.label || `photo-${idx + 1}`);
    const count = (seen.get(base) || 0) + 1;
    seen.set(base, count);
    if (count > 1) return `${base} (#${count})`;
    if (reserved.has(base.toLowerCase())) return `${base} (sim)`;
    return base;
  });

  const headers = ["photo", "category", ...colHeaders];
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
        exportedAt: new Date().toISOString(),
        ...payload,
      },
      null,
      2,
    ) + "\n"
  );
}
