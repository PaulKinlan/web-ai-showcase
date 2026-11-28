// Pure, browser-free core mathematics, token unpacking, PCA, dense correspondence,
// register-vs-patch norm diagnostics, preset catalog, and formula-safe export helpers
// for Meta DINOv3 ViT-S/16 (onnx-community/dinov3-vits16-pretrain-lvd1689m-ONNX)
// and paired DINOv2 Small (Xenova/dinov2-small).

export const SLUG = "dinov3-vits16";
export const UPSTREAM_MODEL = "facebook/dinov3-vits16-pretrain-lvd1689m";
export const ONNX_REPO = "onnx-community/dinov3-vits16-pretrain-lvd1689m-ONNX";
export const DINOV2_UPSTREAM_MODEL = "facebook/dinov2-small";
export const DINOV2_ONNX_REPO = "Xenova/dinov2-small";
export const TASK = "image-feature-extraction";
export const MODALITY = "vision";
export const ARCHITECTURE = "DINOv3ViTModel";
export const MODEL_TYPE = "dinov3_vit";
export const DINOV2_ARCHITECTURE = "Dinov2Model";

export const LICENSE_NAME = "DINOv3 License";
export const LICENSE_URL = "https://ai.meta.com/resources/models-and-libraries/dinov3-license";
export const LICENSE_DATE = "2025-08-14";
export const LICENSE_SUMMARY =
  "Custom Meta DINOv3 License (Aug 14, 2025): royalty-free, worldwide, non-transferable license permitting redistribution and derivatives subject to redistributing the DINOv3 License, research attribution, trade-control compliance, and no reverse-engineering.";

export const HIDDEN_SIZE = 384;
export const NUM_LAYERS = 12;
export const NUM_HEADS = 6;
export const INTERMEDIATE_SIZE = 1536;
export const PATCH_SIZE = 16;
export const IMAGE_SIZE = 224;
export const GRID_SIZE = 14;
export const NUM_PATCHES = GRID_SIZE * GRID_SIZE; // 196
export const NUM_REGISTERS = 4;
export const TOTAL_TOKENS = 1 + NUM_REGISTERS + NUM_PATCHES; // 201
export const ROPE_THETA = 100.0;

export const WASM_DTYPE = "q8";
export const WASM_SIZE_MB = 21.94;
export const WEBGPU_DTYPE = "q4";
export const WEBGPU_SIZE_MB = 14.83;
export const FP32_SIZE_MB = 86.49;

export const DINOV2_WASM_DTYPE = "q8";
export const DINOV2_WASM_SIZE_MB = 24.45;
export const DINOV2_PATCH_SIZE = 14;
export const DINOV2_GRID_SIZE = 16;
export const DINOV2_NUM_PATCHES = DINOV2_GRID_SIZE * DINOV2_GRID_SIZE; // 256
export const DINOV2_NUM_REGISTERS = 0;
export const DINOV2_TOTAL_TOKENS = 1 + DINOV2_NUM_PATCHES; // 257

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
    credit: "Tudor Washington Collins",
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
];

export const CORRESPONDENCE_PAIRS = [
  {
    id: "same-subject-cup",
    label: "Same Subject (Cup A ↔ B)",
    sourceId: "face-woman-cup",
    targetId: "face-woman-cup2",
    defaultPatch: { row: 4, col: 6 },
    note: "Click the face, orange shirt, glass, or hands in Shot A to track the exact part in Shot B.",
  },
  {
    id: "cat-to-dog",
    label: "Cat ↔ Dog (Cross-Species)",
    sourceId: "obj-cat",
    targetId: "dog-outdoor",
    defaultPatch: { row: 4, col: 7 },
    note: "Zero-shot cross-species anatomy: click the cat's head, ear, or torso to match the dog's corresponding anatomy.",
  },
  {
    id: "portrait-to-portrait",
    label: "Portrait ↔ Portrait",
    sourceId: "face-young-woman",
    targetId: "face-old-woman",
    defaultPatch: { row: 5, col: 6 },
    note: "Cross-identity facial correspondence: eyes, nose, smile, and hair align across different people with zero landmark labels.",
  },
  {
    id: "valley-to-valley",
    label: "Mountain Valley ↔ Yosemite",
    sourceId: "mountain-landscape",
    targetId: "obj-river",
    defaultPatch: { row: 3, col: 7 },
    note: "Scene geometry correspondence: sky, mountain ridgelines, conifers, and valley floor map cleanly across continents.",
  },
  {
    id: "cat-vs-pizza",
    label: "Cat ↔ Pizza (Negative Control)",
    sourceId: "obj-cat",
    targetId: "food-pizza",
    defaultPatch: { row: 5, col: 7 },
    note: "Unrelated scenes stay low-cosine across patches, proving matches are semantic rather than positional.",
  },
];

export const MULTIMODEL_PAIRS = [
  {
    id: "cat-vs-pizza",
    label: "Cat vs Pizza (Unrelated)",
    imageA: "obj-cat",
    imageB: "food-pizza",
    relation: "Different domain — lower cosine means cleaner separation",
  },
  {
    id: "same-subject",
    label: "Cup Shot A vs Shot B (Same Subject)",
    imageA: "face-woman-cup",
    imageB: "face-woman-cup2",
    relation: "Near-duplicate subject — higher cosine means stronger instance invariance",
  },
  {
    id: "cat-vs-dog",
    label: "Cat vs Dog (Related Animals)",
    imageA: "obj-cat",
    imageB: "dog-outdoor",
    relation: "Shared animal superclass — moderate semantic cosine",
  },
  {
    id: "valleys",
    label: "Pahalgam vs Yosemite (Landscapes)",
    imageA: "mountain-landscape",
    imageB: "obj-river",
    relation: "Shared mountain-valley scene — high scene similarity",
  },
];

/**
 * Resolve a repo-relative media path against dinov3-core.mjs (always 2 levels below repo root:
 * models/dinov3-vits16/dinov3-core.mjs -> ../../media/assets/...). Works from overview AND
 * every nested ladder rung (/basics/, /practical/, /wild/, /multi-model/) under both / and /web-ai-showcase/.
 */
export function resolveMediaUrl(repoPath) {
  const clean = String(repoPath || "").replace(/^\/+/, "");
  return new URL("../../" + clean, import.meta.url).href;
}

/**
 * Select execution backend & quantization configuration cleanly for DINOv3 ViT-S/16.
 * Accepts either selectBackendConfig({ preferredBackend, hasWebGPU }) or
 * selectBackendConfig(hasWebGPU, preferredBackend).
 */
export function selectBackendConfig(arg1 = {}, arg2 = "auto") {
  let preferredBackend = "auto";
  let hasWebGPU = false;
  if (typeof arg1 === "boolean") {
    hasWebGPU = arg1;
    preferredBackend = String(arg2 || "auto").toLowerCase();
  } else if (arg1 && typeof arg1 === "object") {
    preferredBackend = String(arg1.preferredBackend || "auto").toLowerCase();
    hasWebGPU = Boolean(arg1.hasWebGPU);
  }

  if (preferredBackend === "wasm") {
    return {
      device: "wasm",
      dtype: WASM_DTYPE,
      dtypeLabel: "q8 (WASM)",
      sizeMB: WASM_SIZE_MB,
      unsupported: false,
      reason: "forced-wasm",
    };
  }

  if (preferredBackend === "webgpu") {
    if (!hasWebGPU) {
      return {
        device: "webgpu",
        dtype: WEBGPU_DTYPE,
        dtypeLabel: "q4 (WebGPU)",
        sizeMB: WEBGPU_SIZE_MB,
        unsupported: true,
        reason: "webgpu-unavailable",
      };
    }
    return {
      device: "webgpu",
      dtype: WEBGPU_DTYPE,
      dtypeLabel: "q4 (WebGPU)",
      sizeMB: WEBGPU_SIZE_MB,
      unsupported: false,
      reason: "forced-webgpu",
    };
  }

  // Auto mode: prefer WebGPU q4 (14.83 MB) when available; universal CPU WASM q8 (21.94 MB) otherwise.
  if (hasWebGPU) {
    return {
      device: "webgpu",
      dtype: WEBGPU_DTYPE,
      dtypeLabel: "q4 (WebGPU)",
      sizeMB: WEBGPU_SIZE_MB,
      unsupported: false,
      reason: "auto-webgpu-q4",
    };
  }

  return {
    device: "wasm",
    dtype: WASM_DTYPE,
    dtypeLabel: "q8 (WASM)",
    sizeMB: WASM_SIZE_MB,
    unsupported: false,
    reason: "auto-wasm-q8",
  };
}

// ── Vector & Similarity Mathematics ──────────────────────────────────────────

export function l2Norm(vec) {
  let sum = 0;
  for (let i = 0; i < vec.length; i++) {
    const v = Number(vec[i]) || 0;
    sum += v * v;
  }
  return Math.sqrt(sum);
}

export function l2Normalize(vec) {
  const n = l2Norm(vec);
  const out = new Float32Array(vec.length);
  if (n > 0) {
    for (let i = 0; i < vec.length; i++) {
      out[i] = (Number(vec[i]) || 0) / n;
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
    const va = Number(a[i]) || 0;
    const vb = Number(b[i]) || 0;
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
 * Unpack ViT last_hidden_state ([1, seqLen, hidden] or [seqLen, hidden]) into:
 *   - index 0: [CLS] token (raw norm + unit vector)
 *   - indices 1..numRegisters: explicit register tokens (4 for DINOv3, 0 for DINOv2)
 *   - indices (1 + numRegisters)..end: spatial patch grid (14x14=196 for DINOv3, 16x16=256 for DINOv2)
 *
 * CRITICAL for DINOv3: register tokens at indices 1..4 MUST be skipped before reshaping patches!
 */
export function unpackHiddenState(data, dims, { numRegisters = null } = {}) {
  if (!data || !dims || dims.length < 2) {
    throw new Error("Invalid hidden-state tensor: expected [batch, tokens, hidden] or [tokens, hidden].");
  }
  const seqLen = dims.length === 3 ? Number(dims[1]) : Number(dims[0]);
  const hidden = dims.length === 3 ? Number(dims[2]) : Number(dims[1]);
  if (!Number.isInteger(seqLen) || !Number.isInteger(hidden) || seqLen < 2 || hidden < 1) {
    throw new Error(`Unexpected hidden-state dims: [${dims.join(", ")}]`);
  }
  if (data.length < seqLen * hidden) {
    throw new Error(`Hidden-state buffer too short (${data.length} < ${seqLen * hidden}).`);
  }

  let regCount;
  if (Number.isInteger(numRegisters) && numRegisters >= 0) {
    regCount = numRegisters;
  } else {
    const afterCls = seqLen - 1;
    const side = largestSquareSide(afterCls);
    regCount = Math.max(0, afterCls - side * side);
  }

  // Index 0: [CLS] token
  const clsRaw = new Float32Array(hidden);
  for (let d = 0; d < hidden; d++) clsRaw[d] = data[d];
  const clsNorm = l2Norm(clsRaw);
  const clsUnit = l2Normalize(clsRaw);

  // Indices 1..regCount: register tokens
  const registerNorms = new Float32Array(regCount);
  const registerCosToCls = new Float32Array(regCount);
  const registersUnitFlat = new Float32Array(regCount * hidden);
  for (let r = 0; r < regCount; r++) {
    const base = (1 + r) * hidden;
    let normSq = 0;
    let dotCls = 0;
    for (let d = 0; d < hidden; d++) {
      const v = data[base + d];
      normSq += v * v;
      dotCls += v * clsUnit[d];
    }
    const norm = Math.sqrt(normSq);
    registerNorms[r] = norm;
    registerCosToCls[r] = norm > 0 ? Math.max(-1, Math.min(1, dotCls / norm)) : 0;
    if (norm > 0) {
      for (let d = 0; d < hidden; d++) {
        registersUnitFlat[r * hidden + d] = data[base + d] / norm;
      }
    }
  }

  // Indices (1 + regCount)..end: spatial patch tokens (strictly skipping register tokens!)
  const patchStart = 1 + regCount;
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
      const v = data[base + d];
      normSq += v * v;
      dotCls += v * clsUnit[d];
      meanPatchAccum[d] += v;
    }
    const norm = Math.sqrt(normSq);
    patchNorms[p] = norm;
    patchCosToCls[p] = norm > 0 ? Math.max(-1, Math.min(1, dotCls / norm)) : 0;
    if (norm > 0) {
      for (let d = 0; d < hidden; d++) {
        patchUnitFlat[p * hidden + d] = data[base + d] / norm;
      }
    }
  }

  const meanPatchRaw = new Float32Array(hidden);
  for (let d = 0; d < hidden; d++) {
    meanPatchRaw[d] = numPatches > 0 ? meanPatchAccum[d] / numPatches : 0;
  }
  const meanPatchUnit = l2Normalize(meanPatchRaw);

  // Standard DINO retrieval fusion: unit([CLS]_unit + meanPatch_unit)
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
    numRegisters: regCount,
    gridSize,
    numPatches,
    clsNorm,
    clsUnit,
    meanPatchUnit,
    fusedUnit,
    registerNorms,
    registerCosToCls,
    registersUnitFlat,
    patchNorms,
    patchCosToCls,
    patchUnitFlat,
  };
}

// ── 3-Channel Power-Iteration PCA over Spatial Patch Features ────────────────

/**
 * Compute deterministic 3-component PCA via power iteration + Hotelling deflation on a
 * flat N x D patch embedding matrix, mapping the 3 principal axes to RGB [0..255].
 * Supports optional boolean `mask` (length N) to fit PCA only on foreground patches
 * (matching the DINOv2 / DINOv3 foreground part visualization!).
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

  // Active patch indices (all patches if mask is null; foreground subset if mask provided)
  const activeIndices = [];
  for (let i = 0; i < n; i++) {
    if (!mask || mask[i]) activeIndices.push(i);
  }
  if (activeIndices.length < 2) {
    // Fallback to all patches if mask was too strict
    activeIndices.length = 0;
    for (let i = 0; i < n; i++) activeIndices.push(i);
  }

  const m = activeIndices.length;

  // Mean over active patches
  const mean = new Float64Array(d);
  for (let idx = 0; idx < m; idx++) {
    const base = activeIndices[idx] * d;
    for (let j = 0; j < d; j++) mean[j] += patchFlat[base + j];
  }
  for (let j = 0; j < d; j++) mean[j] /= m;

  // Centered active matrix X (m x d)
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
    // Deterministic seeded initial vector (orthogonal-ish sinusoids across channels)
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
      // scores = residual * v
      for (let i = 0; i < m; i++) {
        const base = i * d;
        let s = 0;
        for (let j = 0; j < d; j++) s += residual[base + j] * v[j];
        scores[i] = s;
      }
      // nextV = residual^T * scores
      nextV.fill(0);
      for (let i = 0; i < m; i++) {
        const s = scores[i];
        const base = i * d;
        for (let j = 0; j < d; j++) nextV[j] += residual[base + j] * s;
      }
      // Gram-Schmidt re-orthogonalize against previous components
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

    // Deterministic sign convention: make largest-magnitude loading positive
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

    // Compute component variance and deflate residual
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

  // Project all N patches onto the 3 components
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

  // Normalize each channel across active patches into [0, 255]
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
 * Compute foreground boolean mask from PC1 (choosing whichever polarity concentrates
 * nearer the image center, since photographic subjects usually sit away from corners).
 */
export function buildForegroundMask(pc1, gridSize, thresholdNorm = 0.45) {
  const n = pc1.length;
  const mask = new Uint8Array(n);
  if (n === 0) return { mask, foregroundCount: 0, inverted: false, normalized: new Float32Array(0) };

  let lo = Infinity;
  let hi = -Infinity;
  for (let i = 0; i < n; i++) {
    if (pc1[i] < lo) lo = pc1[i];
    if (pc1[i] > hi) hi = pc1[i];
  }
  const span = hi - lo || 1;
  const norm = new Float32Array(n);
  for (let i = 0; i < n; i++) norm[i] = (pc1[i] - lo) / span;

  // Compare average normalized PC1 in the center ring vs border ring to orient foreground high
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

// ── Dense Patch-to-Patch Correspondence & Self-Similarity ────────────────────

/**
 * Compute cosine similarity from query patch (row, col) in image A against every patch in image B,
 * returning full similarity heatmap, argmax best match, top-K matches, and mutual cycle consistency.
 */
export function computePatchCorrespondence({
  patchUnitFlatA,
  gridSizeA,
  patchUnitFlatB,
  gridSizeB,
  dim,
  queryRow,
  queryCol,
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

  // Ranked top-K matches in B
  const rankedIndices = Array.from({ length: nB }, (_, i) => i);
  rankedIndices.sort((i, j) => simGrid[j] - simGrid[i]);
  const topMatches = rankedIndices.slice(0, Math.max(1, Math.min(topK, nB))).map((idx, rank) => ({
    rank: rank + 1,
    index: idx,
    row: Math.floor(idx / gB),
    col: idx % gB,
    score: simGrid[idx],
  }));

  // Reverse cycle-consistency check: which patch in A does B's best match prefer?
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

/**
 * Find the top-K spatially well-separated mutual nearest-neighbor correspondences
 * between two images (for the multi-arc correspondence mode on wild/).
 */
export function findMutualCorrespondences({
  patchUnitFlatA,
  gridSizeA,
  patchUnitFlatB,
  gridSizeB,
  dim,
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

// ── Register-Norm vs Patch-Norm Outlier Diagnostics ──────────────────────────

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
 * Quantify patch L2-norm flatness vs background artifact outlier spikes, alongside
 * [CLS] and register-token norms (Darcet et al., "Vision Transformers Need Registers").
 */
export function computeNormDiagnostics({
  clsNorm = 0,
  registerNorms = [],
  patchNorms = [],
  gridSize = GRID_SIZE,
  outlierMultiplier = 2.0,
}) {
  const norms = Array.from(patchNorms, Number).filter((v) => Number.isFinite(v));
  const regs = Array.from(registerNorms, Number).filter((v) => Number.isFinite(v));
  const n = norms.length;
  const side = Math.max(1, Number(gridSize) || largestSquareSide(n));

  if (n === 0) {
    return {
      clsNorm: Number(clsNorm) || 0,
      numRegisters: regs.length,
      registerNorms: regs,
      registerMean: 0,
      registerMax: 0,
      registerToPatchMedianRatio: null,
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

  const registerMean = regs.length ? regs.reduce((a, b) => a + b, 0) / regs.length : 0;
  const registerMax = regs.length ? Math.max(...regs) : 0;

  return {
    clsNorm: Number(clsNorm) || 0,
    numRegisters: regs.length,
    registerNorms: regs,
    registerMean,
    registerMax,
    registerToPatchMedianRatio:
      regs.length && patchMedian > 0 ? registerMean / patchMedian : null,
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
    topOutliers: outliers.slice(0, 8),
  };
}

// ── Visual Search Matrix & Near-Duplicate Clustering ─────────────────────────

/**
 * Compute pairwise cosine similarity matrix for an array of `{ id, label, embedding }` items.
 */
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

/**
 * Rank gallery items against a query embedding vector, returning descending cosine matches.
 */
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

/**
 * Group near-duplicate images via single-linkage connected components above cosine `threshold`.
 */
export function clusterNearDuplicates(items, threshold = 0.78) {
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

// ── Image Dimension & White-Flatten Guards ───────────────────────────────────

/**
 * Guard against 0x0, non-finite, or absurdly oversized decoded images before passing
 * pixel buffers to canvas or ONNX Runtime.
 */
export function validateImageDimensions(width, height) {
  const w = Number(width);
  const h = Number(height);
  if (!Number.isFinite(w) || !Number.isFinite(h) || w < MIN_IMAGE_EDGE || h < MIN_IMAGE_EDGE) {
    return {
      ok: false,
      width: 0,
      height: 0,
      error: "Image has invalid 0×0 or unreadable dimensions. Choose a valid PNG, JPEG, or WebP photo.",
    };
  }
  if (w > MAX_IMAGE_EDGE || h > MAX_IMAGE_EDGE) {
    return {
      ok: false,
      width: 0,
      height: 0,
      error: `Image dimensions (${Math.round(w)}×${Math.round(h)}) exceed browser safety limit (${MAX_IMAGE_EDGE}px).`,
    };
  }
  return { ok: true, width: Math.round(w), height: Math.round(h), error: null };
}

/**
 * Compute bounded canvas dimensions preserving the exact natural aspect ratio (never stretching!).
 */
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

/**
 * Flatten an RGBA pixel buffer onto an opaque white background and drop the alpha channel,
 * returning a tight RGB Uint8ClampedArray (length = width * height * 3).
 * Prevents transparent PNGs from collapsing to black silhouettes.
 */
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

const FORMULA_LEAD_RE = /^[\t\r\n ]*[=+\-@]|^[\t\r\n]/;

/**
 * Neutralize spreadsheet formula-injection prefixes and quote per RFC 4180.
 */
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

/**
 * Build a collision-proof, formula-safe RFC 4180 CSV for a pairwise similarity matrix.
 * Uses positional column construction (never object keys), so uploaded filenames like "photo",
 * "category", "__proto__", or duplicate filenames can never overwrite metadata or sibling columns.
 */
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
