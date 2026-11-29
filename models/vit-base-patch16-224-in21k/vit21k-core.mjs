// Pure, browser-free core mathematics, [1, 197, 768] tensor unpacking, 14x14 patch cosine
// heatmaps, 3-component RGB PCA, patch L2-norm diagnostics, cross-image patch correspondence,
// few-shot k-NN & near-duplicate clustering, zero-shot cluster naming, and formula-safe exports
// for Google ViT-Base Patch16-224 IN21k (google/vit-base-patch16-224-in21k -> Xenova/vit-base-patch16-224-in21k, Apache-2.0).

export const SLUG = "vit-base-patch16-224-in21k";
export const UPSTREAM_MODEL = "google/vit-base-patch16-224-in21k";
export const ONNX_REPO = "Xenova/vit-base-patch16-224-in21k";
export const TINYCLIP_UPSTREAM = "wkcn/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M";
export const TINYCLIP_ONNX_REPO = "onnx-community/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M-ONNX";
export const TINYCLIP_SIZE_MB = 24.28;
export const COMBINED_PIPELINE_MB = 111.73;

export const TASK = "image-feature-extraction";
export const MODALITY = "vision";
export const ARCHITECTURE = "ViTModel";
export const MODEL_TYPE = "vit";
export const LICENSE_NAME = "Apache-2.0";
export const LICENSE_URL = "https://huggingface.co/google/vit-base-patch16-224-in21k";
export const PAPER_URL = "https://arxiv.org/abs/2010.11929";

export const NUM_PARAMS_M = 86.4;
export const HIDDEN_SIZE = 768;
export const NUM_LAYERS = 12;
export const NUM_HEADS = 12;
export const INTERMEDIATE_SIZE = 3072;
export const PATCH_SIZE = 16;
export const IMAGE_SIZE = 224;
export const GRID_SIZE = 14;
export const NUM_PATCHES = GRID_SIZE * GRID_SIZE; // 196
export const NUM_REGISTERS = 0;
export const TOTAL_TOKENS = 1 + NUM_REGISTERS + NUM_PATCHES; // 197
export const TOTAL_TENSOR_ELEMENTS = TOTAL_TOKENS * HIDDEN_SIZE; // 151,296

export const DEVICE = "wasm";
export const DTYPE = "q8";
export const WASM_DTYPE = "q8";
export const WASM_ONNX_BYTES = 87453205;
export const WASM_CONFIG_BYTES = 521;
export const WASM_PREPROCESSOR_BYTES = 327;
export const WASM_TOTAL_BYTES = WASM_ONNX_BYTES + WASM_CONFIG_BYTES + WASM_PREPROCESSOR_BYTES; // 87,454,053
export const WASM_SIZE_MB = 87.45;
export const UINT8_SIZE_MB = 86.89;
export const Q4_SIZE_MB = 56.73;
export const Q4F16_SIZE_MB = 49.70;
export const FP16_SIZE_MB = 171.92;
export const FP32_SIZE_MB = 343.44;

export const MIN_IMAGE_EDGE = 1;
export const MAX_IMAGE_EDGE = 16384;

export const DEFAULT_CLUSTER_CANDIDATES = [
  "cat or kitten",
  "dog on grass",
  "mountain bicycle",
  "pizza on a plate",
  "vegetable salad bowl",
  "sushi platter",
  "human portrait",
  "mountain valley landscape",
];

/**
 * Curated, rights-verified sample photos from media/manifest.json (zero unledgered binaries).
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
    category: "Portrait",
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
    category: "Portrait",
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
    defaultPatch: { row: 4, col: 6 },
    note:
      "Click the face, orange shirt, or glass in Shot A to probe matching 16×16 patches in Shot B.",
  },
  {
    id: "cat-to-dog",
    label: "Cat ↔ Dog (Cross-Species)",
    sourceId: "obj-cat",
    targetId: "dog-outdoor",
    defaultPatch: { row: 5, col: 7 },
    note: "Compare supervised ImageNet-21k patch alignment across distinct animal species.",
  },
  {
    id: "portrait-to-portrait",
    label: "Portrait ↔ Portrait",
    sourceId: "face-young-woman",
    targetId: "face-old-woman",
    defaultPatch: { row: 5, col: 6 },
    note:
      "Check how eyes, nose, smile, and hair patches correspond across distinct human portraits.",
  },
  {
    id: "valley-to-valley",
    label: "Mountain Valley ↔ Yosemite",
    sourceId: "mountain-landscape",
    targetId: "obj-river",
    defaultPatch: { row: 3, col: 7 },
    note: "Sky, mountain ridges, trees, and valley floor correspondence across landscape scenes.",
  },
  {
    id: "cat-vs-pizza",
    label: "Cat ↔ Pizza (Negative Control)",
    sourceId: "obj-cat",
    targetId: "food-pizza",
    defaultPatch: { row: 6, col: 7 },
    note: "Unrelated visual concepts remain lower-cosine across patches.",
  },
];

export const CLUSTER_PRESET_IDS = [
  "face-woman-cup",
  "face-woman-cup2",
  "food-pizza",
  "food-salad",
  "mountain-landscape",
  "obj-river",
  "obj-cat",
  "dog-outdoor",
];

/**
 * Resolve a repo-relative media path against vit21k-core.mjs (2 levels below repo root:
 * models/vit-base-patch16-224-in21k/vit21k-core.mjs -> ../../media/assets/...).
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
 * Unpack ViT-Base Patch16-224 IN21k last_hidden_state ([1, 197, 768] or [197, 768]) into:
 *   - real `nanCount` across all seqLen * hidden tensor entries (151,296 entries)
 *   - index 0: [CLS] token (clsNorm + clsUnit)
 *   - indices 1..196: 14x14 = 196 spatial patch tokens (0 register tokens)
 *   - meanPatchUnit and fusedUnit (L2-normalized [CLS]_unit + meanPatch_unit)
 */
export function unpackVitHiddenState(data, dims) {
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

  // Indices 1..196: 14x14 spatial patch tokens (0 registers)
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

// ── Single-Image 14x14 Patch-to-Patch Cosine Similarity Heatmap ─────────────

export function computePatchToPatchHeatmap({
  patchUnitFlat,
  gridSize = GRID_SIZE,
  dim = HIDDEN_SIZE,
  queryRow = 7,
  queryCol = 7,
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

// ── 3-Channel Power-Iteration PCA over 196 Spatial Patch Features ────────────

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

// ── Cross-Image 14x14 Semantic Correspondence ────────────────────────────────

export function computePatchCorrespondence({
  patchUnitFlatA,
  gridSizeA = GRID_SIZE,
  patchUnitFlatB,
  gridSizeB = GRID_SIZE,
  dim = HIDDEN_SIZE,
  queryRow = 7,
  queryCol = 7,
  topK = 5,
}) {
  const gA = Math.max(1, Number(gridSizeA) || GRID_SIZE);
  const gB = Math.max(1, Number(gridSizeB) || GRID_SIZE);
  const d = Math.max(1, Number(dim) || HIDDEN_SIZE);
  const nA = gA * gA;
  const nB = gB * gB;

  const qRow = Math.max(0, Math.min(gA - 1, Math.floor(Number(queryRow) || 0)));
  const qCol = Math.max(0, Math.min(gA - 1, Math.floor(Number(queryCol) || 0)));
  const qIdx = qRow * gA + qCol;
  const qBase = qIdx * d;

  const simGridB = new Float32Array(nB);
  let bestIdx = 0;
  let bestScore = -Infinity;

  for (let b = 0; b < nB; b++) {
    const bBase = b * d;
    let dot = 0;
    for (let j = 0; j < d; j++) {
      dot += patchUnitFlatA[qBase + j] * patchUnitFlatB[bBase + j];
    }
    const sim = Math.max(-1, Math.min(1, dot));
    simGridB[b] = sim;
    if (sim > bestScore) {
      bestScore = sim;
      bestIdx = b;
    }
  }

  const bestBBase = bestIdx * d;
  let reverseBestA = 0;
  let reverseBestScore = -Infinity;
  for (let a = 0; a < nA; a++) {
    const aBase = a * d;
    let dot = 0;
    for (let j = 0; j < d; j++) {
      dot += patchUnitFlatB[bestBBase + j] * patchUnitFlatA[aBase + j];
    }
    if (dot > reverseBestScore) {
      reverseBestScore = dot;
      reverseBestA = a;
    }
  }

  const ranked = [];
  for (let b = 0; b < nB; b++) {
    ranked.push({
      index: b,
      row: Math.floor(b / gB),
      col: b % gB,
      score: simGridB[b],
    });
  }
  ranked.sort((x, y) => y.score - x.score);

  return {
    queryIndex: qIdx,
    queryRow: qRow,
    queryCol: qCol,
    bestIndex: bestIdx,
    bestRow: Math.floor(bestIdx / gB),
    bestCol: bestIdx % gB,
    bestScore: Number.isFinite(bestScore) ? bestScore : 0,
    cycleConsistent: reverseBestA === qIdx,
    reverseBestRow: Math.floor(reverseBestA / gA),
    reverseBestCol: reverseBestA % gA,
    simGridB,
    topMatches: ranked.slice(0, Math.max(1, Math.min(topK, ranked.length))),
  };
}

export function findMutualCorrespondences({
  patchUnitFlatA,
  gridSizeA = GRID_SIZE,
  patchUnitFlatB,
  gridSizeB = GRID_SIZE,
  dim = HIDDEN_SIZE,
  maxPairs = 5,
  minSpatialGap = 2.0,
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

// ── Visual Search Matrix, Few-Shot k-NN & Clustering ─────────────────────────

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

export function clusterNearDuplicates(items, threshold = 0.68) {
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
 * Evaluate Leave-One-Out 1-NN / k-NN category classification accuracy across labeled gallery items.
 */
export function evaluateLooKnn(items, k = 3) {
  const valid = (items || []).filter((x) =>
    x?.embedding && x?.category && x.category !== "User upload"
  );
  if (valid.length < 2) {
    return { evaluated: 0, top1Correct: 0, top1Accuracy: 0, knnCorrect: 0, knnAccuracy: 0 };
  }
  let top1Correct = 0;
  let knnCorrect = 0;
  const kEff = Math.max(1, Math.min(k, valid.length - 1));

  for (const q of valid) {
    const neighbors = rankNearestNeighbors(q.embedding, valid, { excludeId: q.id });
    if (neighbors[0]?.category === q.category) top1Correct += 1;
    const votes = new Map();
    for (const n of neighbors.slice(0, kEff)) {
      votes.set(n.category, (votes.get(n.category) || 0) + Math.max(0, n.score));
    }
    const predicted = [...votes.entries()].sort((a, b) => b[1] - a[1])[0]?.[0];
    if (predicted === q.category) knnCorrect += 1;
  }

  return {
    evaluated: valid.length,
    top1Correct,
    top1Accuracy: top1Correct / valid.length,
    knnCorrect,
    knnAccuracy: knnCorrect / valid.length,
  };
}

/**
 * Aggregate dynamic Stage 2 zero-shot scores (`res.classNames` + `res.scores`) across each
 * Stage 1 ViT-21k visual similarity cluster to auto-name unlabeled clusters zero-shot.
 */
export function labelClustersFromZeroShot(clusters, itemsById) {
  return (clusters || []).map((cl, idx) => {
    const labelSums = new Map();
    const labelCounts = new Map();
    let labeledMembers = 0;

    for (const mem of cl.members || []) {
      const item = itemsById.get(mem.id);
      const classNames = Array.isArray(item?.zsClassNames) ? item.zsClassNames : [];
      const rawScores = Array.isArray(item?.zsScores) ? item.zsScores : [];
      if (!classNames.length || !rawScores.length) continue;
      labeledMembers += 1;
      for (let i = 0; i < classNames.length; i++) {
        const name = String(classNames[i] ?? "").trim();
        const sc = Number(rawScores[i]);
        if (!name || !Number.isFinite(sc)) continue;
        labelSums.set(name, (labelSums.get(name) || 0) + sc);
        labelCounts.set(name, (labelCounts.get(name) || 0) + 1);
      }
    }

    const rankedLabels = [...labelSums.entries()]
      .map(([label, sum]) => ({
        label,
        meanScore: sum / Math.max(1, labelCounts.get(label) || 1),
      }))
      .sort((a, b) => b.meanScore - a.meanScore);

    const topLabel = rankedLabels[0] || null;
    return {
      clusterIndex: idx + 1,
      size: cl.size,
      isDuplicateGroup: cl.isDuplicateGroup,
      minPairSim: cl.minPairSim,
      maxPairSim: cl.maxPairSim,
      members: cl.members,
      labeledMembers,
      assignedConcept: topLabel ? topLabel.label : "Unlabeled",
      conceptConfidence: topLabel ? topLabel.meanScore : 0,
      rankedLabels,
    };
  });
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
