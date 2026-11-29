// Pure, browser-free math, dimension truncation (768d->128d), scalar int8 & 1-bit binary
// quantization, MRR & Spearman retention, CLS vs Mean pooling ablation, cosine clustering,
// deterministic 2D PCA, adversarial geometry & long-tail needle probes, rank-shift metrics,
// RFC 4180 ragged-safe CSV parsing, OWASP formula-safe exports, and grounded presets for
// Alibaba-NLP/gte-base-en-v1.5.

export const UPSTREAM_MODEL = "Alibaba-NLP/gte-base-en-v1.5";
export const ONNX_REPO = "Alibaba-NLP/gte-base-en-v1.5";
export const ONNX_FILE = "onnx/model_quantized.onnx";
export const TASK = "sentence-similarity";
export const PIPELINE_TASK = "feature-extraction";
export const LICENSE = "apache-2.0";
export const LICENSE_SPDX = "Apache-2.0";
export const ARCHITECTURE =
  "GteModel (12-layer bidirectional RoPE Transformer, 12 heads, hidden 768, FFN 3072)";
export const POOLING = "cls";
export const EMBEDDING_DIM = 768;
export const TOKENIZER_DEFAULT_MAX_LENGTH = 512;
export const MAX_CONTEXT_TOKENS = 8192;
export const WASM_MEASURED_CEILING = 4096;
export const VOCAB_SIZE = 30528;
export const NUM_LAYERS = 12;
export const NUM_HEADS = 12;
export const INTERMEDIATE_SIZE = 3072;
export const PARAM_COUNT_M = 137;
export const WASM_DTYPE = "q8";
export const WASM_BYTES = 146_540_971;
export const WASM_SIZE_MB = 146.54;
export const COMPRESSION_DIMS = [768, 512, 256, 128];

// Stage 2 Multi-Model partner: Jina Reranker v1 Turbo EN (38.30 MB q8 WASM, 8K ALiBi -> 184.8 MB combined).
export const RERANKER_MODEL = "jinaai/jina-reranker-v1-turbo-en";
export const RERANKER_DTYPE = "q8";
export const RERANKER_SIZE_MB = 38.30;
export const RERANKER_LICENSE = "apache-2.0";
export const COMBINED_PIPELINE_MB = 184.8;

// Grounded live Chrome CPU WASM q8 measurements collected during Wave 13 verification.
export const MEASURED_SWEEP_MS = {
  128: 388,
  256: 778,
  512: 1702,
  1024: 3959,
  2048: 9396,
  4096: 25005,
};

/** Count non-finite values (NaN / Infinity) in an array or typed array. */
export function countNonFinite(vec) {
  let bad = 0;
  if (!vec) return 0;
  for (let i = 0; i < vec.length; i++) {
    if (!Number.isFinite(vec[i])) bad += 1;
  }
  return bad;
}

/** Compute Euclidean L2 norm of a vector. */
export function l2Norm(vec) {
  let sum = 0;
  for (let i = 0; i < vec.length; i++) {
    const v = Number(vec[i]);
    if (Number.isFinite(v)) sum += v * v;
  }
  return Math.sqrt(sum);
}

/** Return an L2-normalized Float32Array copy plus original norm. Zero vectors stay zero. */
export function l2Normalize(vec) {
  const n = vec.length;
  const out = new Float32Array(n);
  const norm = l2Norm(vec);
  if (norm <= 0 || !Number.isFinite(norm)) {
    return { vector: out, norm: 0 };
  }
  for (let i = 0; i < n; i++) {
    const v = Number(vec[i]);
    out[i] = Number.isFinite(v) ? v / norm : 0;
  }
  return { vector: out, norm };
}

/** Compute cosine similarity between two equal-length vectors. */
export function cosineSimilarity(a, b) {
  const n = Math.min(a?.length || 0, b?.length || 0);
  if (n === 0) return 0;
  let dot = 0;
  let na = 0;
  let nb = 0;
  for (let i = 0; i < n; i++) {
    const va = Number(a[i]);
    const vb = Number(b[i]);
    if (!Number.isFinite(va) || !Number.isFinite(vb)) continue;
    dot += va * vb;
    na += va * va;
    nb += vb * vb;
  }
  const denom = Math.sqrt(na) * Math.sqrt(nb);
  if (denom <= 0 || !Number.isFinite(denom)) return 0;
  return Math.max(-1, Math.min(1, dot / denom));
}

/** Compute symmetric N x N pairwise cosine similarity matrix. */
export function cosineMatrix(vectors) {
  const n = vectors.length;
  const mat = Array.from({ length: n }, () => new Array(n).fill(0));
  for (let i = 0; i < n; i++) {
    mat[i][i] = 1;
    for (let j = i + 1; j < n; j++) {
      const c = cosineSimilarity(vectors[i], vectors[j]);
      mat[i][j] = c;
      mat[j][i] = c;
    }
  }
  return mat;
}

/**
 * Summarize an embedding vector with 16-bin distribution histogram and top magnitude dimensions.
 */
export function summarizeVector(vec, topN = 6) {
  const n = vec?.length || 0;
  const bins = new Array(16).fill(0);
  if (n === 0) {
    return {
      dim: 0,
      l2: 0,
      min: 0,
      max: 0,
      mean: 0,
      std: 0,
      nanCount: 0,
      nearZeroPct: 0,
      positivePct: 0,
      histogram: bins,
      histRange: 0.25,
      topDims: [],
    };
  }
  let min = Infinity;
  let max = -Infinity;
  let sum = 0;
  let sq = 0;
  let nearZero = 0;
  let positive = 0;
  let nanCount = 0;
  const indexed = [];
  for (let i = 0; i < n; i++) {
    const raw = vec[i];
    if (!Number.isFinite(raw)) {
      nanCount += 1;
      continue;
    }
    if (raw < min) min = raw;
    if (raw > max) max = raw;
    sum += raw;
    sq += raw * raw;
    if (Math.abs(raw) < 0.01) nearZero += 1;
    if (raw >= 0) positive += 1;
    indexed.push({ index: i, value: raw, abs: Math.abs(raw) });
  }
  const valid = Math.max(1, n - nanCount);
  const mean = sum / valid;
  const variance = Math.max(0, sq / valid - mean * mean);
  const absMax = Math.max(
    0.2,
    Math.abs(Number.isFinite(min) ? min : 0),
    Math.abs(Number.isFinite(max) ? max : 0),
  );
  for (const item of indexed) {
    const norm01 = (item.value + absMax) / (2 * absMax);
    const binIdx = Math.max(0, Math.min(15, Math.floor(norm01 * 16)));
    bins[binIdx] += 1;
  }
  indexed.sort((a, b) => b.abs - a.abs);
  return {
    dim: n,
    l2: Math.sqrt(sq),
    min: Number.isFinite(min) ? min : 0,
    max: Number.isFinite(max) ? max : 0,
    mean,
    std: Math.sqrt(variance),
    nanCount,
    nearZeroPct: Math.round((nearZero / valid) * 100),
    positivePct: Math.round((positive / valid) * 100),
    histogram: bins,
    histRange: absMax,
    topDims: indexed.slice(0, topN),
  };
}

/**
 * Truncate an embedding to the leading `targetDim` coordinates and L2 re-normalize.
 */
export function truncateDim(vec, targetDim) {
  const d = Math.max(1, Math.min(vec.length, Math.floor(Number(targetDim) || vec.length)));
  const sliced = new Float32Array(d);
  for (let i = 0; i < d; i++) {
    sliced[i] = Number(vec[i]) || 0;
  }
  return l2Normalize(sliced).vector;
}

/**
 * Scalar int8 quantization over symmetric [-rangeAbs, +rangeAbs] bounds.
 */
export function quantizeInt8(vec, rangeAbs = 1.0) {
  const scale = Math.max(1e-6, Number(rangeAbs) || 1.0);
  const out = new Int8Array(vec.length);
  for (let i = 0; i < vec.length; i++) {
    const v = Number(vec[i]) || 0;
    const clamped = Math.max(-scale, Math.min(scale, v));
    out[i] = Math.max(-127, Math.min(127, Math.round((clamped / scale) * 127)));
  }
  return out;
}

/** Compute cosine similarity between two int8-quantized vectors. */
export function int8CosineSimilarity(a, b) {
  const n = Math.min(a.length, b.length);
  if (n === 0) return 0;
  let dot = 0;
  let na = 0;
  let nb = 0;
  for (let i = 0; i < n; i++) {
    const x = Number(a[i]) || 0;
    const y = Number(b[i]) || 0;
    dot += x * y;
    na += x * x;
    nb += y * y;
  }
  const denom = Math.sqrt(na) * Math.sqrt(nb);
  return denom > 0 ? Math.max(-1, Math.min(1, dot / denom)) : 0;
}

/**
 * Pack an embedding into 1-bit sign bits (1 when v >= 0, else 0) into a Uint8Array
 * and return bit count + packed byte length (`ceil(dim / 8)`).
 */
export function quantizeBinary(vec, targetDim = vec.length) {
  const dim = Math.max(1, Math.min(vec.length, Math.floor(Number(targetDim) || vec.length)));
  const byteLen = Math.ceil(dim / 8);
  const packed = new Uint8Array(byteLen);
  for (let i = 0; i < dim; i++) {
    if ((Number(vec[i]) || 0) >= 0) {
      packed[i >> 3] |= 1 << (i & 7);
    }
  }
  return { packed, dim, bytes: byteLen };
}

/**
 * Compute normalized binary Hamming similarity in [-1, +1] (`1 - 2 * hammingDist / dim`)
 * and raw bit-agreement ratio in [0, 1].
 */
export function binaryHammingSimilarity(vecA, vecB, targetDim = null) {
  const dim = Math.max(
    1,
    Math.min(
      vecA.length,
      vecB.length,
      targetDim ? Math.floor(Number(targetDim)) : Math.min(vecA.length, vecB.length),
    ),
  );
  let matches = 0;
  for (let i = 0; i < dim; i++) {
    const bitA = (Number(vecA[i]) || 0) >= 0;
    const bitB = (Number(vecB[i]) || 0) >= 0;
    if (bitA === bitB) matches += 1;
  }
  const matchRatio = matches / dim;
  return {
    dim,
    matches,
    hammingDist: dim - matches,
    matchRatio,
    similarity: 2 * matchRatio - 1,
  };
}

/** Rank candidate items by cosine similarity (or a custom scoring callback) descending. */
export function rankByQuery(queryVec, docVecs, items = null, scoreFn = cosineSimilarity) {
  const rows = docVecs.map((vec, index) => ({
    index,
    score: scoreFn(queryVec, vec),
    item: items ? items[index] : null,
  }));
  rows.sort((a, b) => (b.score - a.score) || (a.index - b.index));
  return rows.map((row, idx) => ({ ...row, rank: idx + 1 }));
}

/** Compute Mean Reciprocal Rank (1 / bestRelevantRank) and Top-1 / separation margin. */
export function computeRetrievalMargin(ranked, relevantIndices = [0]) {
  if (!ranked || ranked.length === 0) {
    return {
      topScore: 0,
      bestPos: 0,
      bestNeg: 0,
      margin: 0,
      top1Relevant: false,
      targetRank: 0,
      mrr: 0,
    };
  }
  const relSet = new Set(relevantIndices);
  let bestPos = -Infinity;
  let bestNeg = -Infinity;
  let bestRelRank = Infinity;
  for (const r of ranked) {
    if (relSet.has(r.index)) {
      if (r.score > bestPos) bestPos = r.score;
      if (r.rank < bestRelRank) bestRelRank = r.rank;
    } else if (r.score > bestNeg) {
      bestNeg = r.score;
    }
  }
  if (bestPos === -Infinity) bestPos = ranked[0].score;
  if (bestNeg === -Infinity) bestNeg = ranked[ranked.length - 1].score;
  const targetRank = Number.isFinite(bestRelRank) ? bestRelRank : ranked.length;
  return {
    topScore: ranked[0].score,
    bestPos,
    bestNeg,
    margin: bestPos - bestNeg,
    top1Relevant: relSet.has(ranked[0].index),
    targetRank,
    mrr: targetRank > 0 ? 1 / targetRank : 0,
  };
}

/** Compute Spearman rank correlation rho between two equal-length numeric arrays. */
export function spearmanRankCorrelation(xs, ys) {
  const n = Math.min(xs.length, ys.length);
  if (n < 2) return 1;
  const toRanks = (arr) => {
    const indexed = arr.slice(0, n).map((v, i) => ({ v, i })).sort((a, b) => a.v - b.v);
    const ranks = new Array(n);
    let i = 0;
    while (i < n) {
      let j = i;
      while (j + 1 < n && indexed[j + 1].v === indexed[i].v) j += 1;
      const avg = (i + j) / 2 + 1;
      for (let k = i; k <= j; k++) ranks[indexed[k].i] = avg;
      i = j + 1;
    }
    return ranks;
  };
  const rx = toRanks(xs);
  const ry = toRanks(ys);
  const meanX = rx.reduce((a, b) => a + b, 0) / n;
  const meanY = ry.reduce((a, b) => a + b, 0) / n;
  let num = 0;
  let denX = 0;
  let denY = 0;
  for (let i = 0; i < n; i++) {
    const dx = rx[i] - meanX;
    const dy = ry[i] - meanY;
    num += dx * dy;
    denX += dx * dx;
    denY += dy * dy;
  }
  const den = Math.sqrt(denX * denY);
  return den > 0 ? Math.max(-1, Math.min(1, num / den)) : 1;
}

/**
 * Evaluate 768d -> 512d -> 256d -> 128d truncation, scalar int8 (4x), and 1-bit binary (32x)
 * quantization against the full 768-d float32 baseline.
 */
export function computeCompressionCurve(
  queryVec,
  docVecs,
  relevantIndices = [0],
  dims = COMPRESSION_DIMS,
) {
  const fullDim = queryVec.length;
  const fullBytes = fullDim * 4;
  const baseScores = docVecs.map((v) => cosineSimilarity(queryVec, v));
  const rows = [];

  for (const dim of dims) {
    if (dim > fullDim) continue;
    const qSlice = dim === fullDim ? queryVec : truncateDim(queryVec, dim);
    const dSlices = dim === fullDim ? docVecs : docVecs.map((v) => truncateDim(v, dim));
    const scores = dSlices.map((v) => cosineSimilarity(qSlice, v));
    const ranked = rankByQuery(qSlice, dSlices);
    const stats = computeRetrievalMargin(ranked, relevantIndices);
    const bytesPerVec = dim * 4;
    const ret = scores.reduce((acc, s, idx) => {
      const base = Math.abs(baseScores[idx]) > 1e-6 ? baseScores[idx] : 1;
      return acc + Math.max(0, Math.min(1.5, s / base));
    }, 0) / Math.max(1, scores.length);

    rows.push({
      id: `dim-${dim}`,
      label: `${dim}d float32`,
      kind: "trunc",
      dim,
      precision: "fp32",
      bytesPerVec,
      compressionRatio: fullBytes / bytesPerVec,
      topHit: stats.top1Relevant,
      targetRank: stats.targetRank,
      mrr: stats.mrr,
      margin: stats.margin,
      bestPos: stats.bestPos,
      bestNeg: stats.bestNeg,
      cosineRetention: dim === fullDim ? 1 : ret,
      rankSpearman: dim === fullDim ? 1 : spearmanRankCorrelation(baseScores, scores),
      scores,
    });
  }

  let rangeAbs = 0.08;
  for (const vec of [queryVec, ...docVecs]) {
    for (let i = 0; i < vec.length; i++) {
      const av = Math.abs(vec[i]);
      if (Number.isFinite(av) && av > rangeAbs) rangeAbs = av;
    }
  }
  const qInt8 = quantizeInt8(queryVec, rangeAbs);
  const dInt8 = docVecs.map((v) => quantizeInt8(v, rangeAbs));
  const int8Scores = dInt8.map((v) => int8CosineSimilarity(qInt8, v));
  const int8Ranked = rankByQuery(qInt8, dInt8, null, int8CosineSimilarity);
  const int8Stats = computeRetrievalMargin(int8Ranked, relevantIndices);
  const int8Ret = int8Scores.reduce((acc, s, idx) => {
    const base = Math.abs(baseScores[idx]) > 1e-6 ? baseScores[idx] : 1;
    return acc + Math.max(0, Math.min(1.5, s / base));
  }, 0) / Math.max(1, int8Scores.length);

  rows.push({
    id: `int8-${fullDim}`,
    label: `${fullDim}d int8`,
    kind: "quant",
    dim: fullDim,
    precision: "int8",
    bytesPerVec: fullDim,
    compressionRatio: fullBytes / fullDim,
    topHit: int8Stats.top1Relevant,
    targetRank: int8Stats.targetRank,
    mrr: int8Stats.mrr,
    margin: int8Stats.margin,
    bestPos: int8Stats.bestPos,
    bestNeg: int8Stats.bestNeg,
    cosineRetention: int8Ret,
    rankSpearman: spearmanRankCorrelation(baseScores, int8Scores),
    scores: int8Scores,
  });

  const binRanked = rankByQuery(
    queryVec,
    docVecs,
    null,
    (a, b) => binaryHammingSimilarity(a, b, fullDim).similarity,
  );
  const binScores = docVecs.map((v) => binaryHammingSimilarity(queryVec, v, fullDim).similarity);
  const binStats = computeRetrievalMargin(binRanked, relevantIndices);
  const binBytes = Math.ceil(fullDim / 8);
  const binRet = binScores.reduce((acc, s, idx) => {
    const base = Math.abs(baseScores[idx]) > 1e-6 ? baseScores[idx] : 1;
    return acc + Math.max(0, Math.min(1.5, s / base));
  }, 0) / Math.max(1, binScores.length);

  rows.push({
    id: `binary-${fullDim}`,
    label: `${fullDim}d 1-bit binary`,
    kind: "binary",
    dim: fullDim,
    precision: "1-bit",
    bytesPerVec: binBytes,
    compressionRatio: fullBytes / binBytes,
    topHit: binStats.top1Relevant,
    targetRank: binStats.targetRank,
    mrr: binStats.mrr,
    margin: binStats.margin,
    bestPos: binStats.bestPos,
    bestNeg: binStats.bestNeg,
    cosineRetention: binRet,
    rankSpearman: spearmanRankCorrelation(baseScores, binScores),
    scores: binScores,
  });

  return rows;
}

/**
 * Connected-component clustering at a cosine similarity threshold.
 */
export function clusterByCosine(items, embeddings, threshold = 0.80) {
  const n = items.length;
  const parent = Array.from({ length: n }, (_, i) => i);
  const find = (x) => {
    while (parent[x] !== x) {
      parent[x] = parent[parent[x]];
      x = parent[x];
    }
    return x;
  };
  const union = (a, b) => {
    const ra = find(a);
    const rb = find(b);
    if (ra !== rb) parent[rb] = ra;
  };

  const duplicatePairs = [];
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      const sim = cosineSimilarity(embeddings[i], embeddings[j]);
      if (sim >= threshold) {
        union(i, j);
        duplicatePairs.push({ i, j, score: sim });
      }
    }
  }
  duplicatePairs.sort((a, b) => b.score - a.score);

  const groups = new Map();
  for (let i = 0; i < n; i++) {
    const root = find(i);
    if (!groups.has(root)) groups.set(root, []);
    groups.get(root).push(i);
  }

  const clusters = [...groups.values()]
    .sort((a, b) => b.length - a.length || a[0] - b[0])
    .map((memberIndices, idx) => ({
      clusterId: idx + 1,
      size: memberIndices.length,
      memberIndices,
    }));

  const itemClusterIds = new Array(n).fill(0);
  clusters.forEach((c) => {
    c.memberIndices.forEach((idx) => {
      itemClusterIds[idx] = c.clusterId;
    });
  });

  return {
    threshold,
    clusters,
    itemClusterIds,
    uniqueCount: clusters.length,
    duplicateCount: n - clusters.length,
    duplicatePairs,
  };
}

/**
 * Deterministic 2D PCA via centered covariance + deflated power iteration.
 */
export function fitPca2D(vectors) {
  const n = vectors.length;
  const dim = vectors[0]?.length || 0;
  if (n === 0 || dim === 0) {
    return { mean: [], pc1: [], pc2: [], points: [], var1: 0, var2: 0, explained: 0 };
  }

  const mean = new Float64Array(dim);
  for (let r = 0; r < n; r++) {
    const v = vectors[r];
    for (let c = 0; c < dim; c++) mean[c] += Number(v[c]) || 0;
  }
  for (let c = 0; c < dim; c++) mean[c] /= n;

  const centered = vectors.map((v) => {
    const row = new Float64Array(dim);
    for (let c = 0; c < dim; c++) row[c] = (Number(v[c]) || 0) - mean[c];
    return row;
  });

  let totalVar = 0;
  for (let r = 0; r < n; r++) {
    for (let c = 0; c < dim; c++) totalVar += centered[r][c] * centered[r][c];
  }
  totalVar = totalVar / Math.max(1, n);

  const covMul = (vec) => {
    const out = new Float64Array(dim);
    for (let r = 0; r < n; r++) {
      const row = centered[r];
      let dot = 0;
      for (let c = 0; c < dim; c++) dot += row[c] * vec[c];
      for (let c = 0; c < dim; c++) out[c] += dot * row[c];
    }
    for (let c = 0; c < dim; c++) out[c] /= Math.max(1, n);
    return out;
  };

  const powerIter = (ortho = null, seedOffset = 0) => {
    let v = new Float64Array(dim);
    for (let c = 0; c < dim; c++) {
      v[c] = Math.sin((c + 1 + seedOffset) * 1.6180339887) + 0.5;
    }
    if (ortho) {
      let proj = 0;
      for (let c = 0; c < dim; c++) proj += v[c] * ortho[c];
      for (let c = 0; c < dim; c++) v[c] -= proj * ortho[c];
    }
    let norm = Math.sqrt(v.reduce((a, b) => a + b * b, 0)) || 1;
    for (let c = 0; c < dim; c++) v[c] /= norm;

    for (let it = 0; it < 42; it++) {
      const next = covMul(v);
      if (ortho) {
        let proj = 0;
        for (let c = 0; c < dim; c++) proj += next[c] * ortho[c];
        for (let c = 0; c < dim; c++) next[c] -= proj * ortho[c];
      }
      norm = Math.sqrt(next.reduce((a, b) => a + b * b, 0));
      if (norm <= 1e-12) break;
      for (let c = 0; c < dim; c++) next[c] /= norm;
      v = next;
    }

    let maxAbs = 0;
    let maxVal = 0;
    for (let c = 0; c < dim; c++) {
      const av = Math.abs(v[c]);
      if (av > maxAbs) {
        maxAbs = av;
        maxVal = v[c];
      }
    }
    if (maxVal < 0) {
      for (let c = 0; c < dim; c++) v[c] = -v[c];
    }

    const mv = covMul(v);
    let eig = 0;
    for (let c = 0; c < dim; c++) eig += v[c] * mv[c];
    return { axis: v, eig: Math.max(0, eig) };
  };

  const p1 = powerIter(null, 0);
  const p2 = powerIter(p1.axis, 17);

  const points = centered.map((row) => {
    let x = 0;
    let y = 0;
    for (let c = 0; c < dim; c++) {
      x += row[c] * p1.axis[c];
      y += row[c] * p2.axis[c];
    }
    return { x, y };
  });

  const var1 = totalVar > 0 ? p1.eig / totalVar : 0;
  const var2 = totalVar > 0 ? p2.eig / totalVar : 0;
  return {
    mean,
    pc1: p1.axis,
    pc2: p2.axis,
    points,
    var1,
    var2,
    explained: Math.min(1, var1 + var2),
  };
}

/** Project a single vector into an existing 2D PCA basis. */
export function projectPca2D(vec, pca) {
  if (!pca || !pca.pc1?.length) return { x: 0, y: 0 };
  const dim = Math.min(vec.length, pca.pc1.length);
  let x = 0;
  let y = 0;
  for (let c = 0; c < dim; c++) {
    const centered = (Number(vec[c]) || 0) - (pca.mean[c] || 0);
    x += centered * pca.pc1[c];
    y += centered * pca.pc2[c];
  }
  return { x, y };
}

/**
 * Evaluate 3-way adversarial probes (anchor A, true paraphrase B, trap C).
 */
export function computeAdversarialProbeResults(probes, vectorTriples) {
  return probes.map((probe, idx) => {
    const [vecA, vecB, vecC] = vectorTriples[idx] || [[], [], []];
    const simAB = cosineSimilarity(vecA, vecB);
    const simAC = cosineSimilarity(vecA, vecC);
    const margin = simAB - simAC;
    return {
      id: probe.id,
      label: probe.label,
      category: probe.category,
      simAB,
      simAC,
      margin,
      passed: margin > 0,
    };
  });
}

/**
 * Compare CLS vs Mean pooling rankings over the same candidate documents.
 */
export function computePoolingAblation(clsRanked, meanRanked) {
  const n = clsRanked.length;
  const clsRankByIdx = new Map(clsRanked.map((r) => [r.index, r.rank]));
  const clsScoreByIdx = new Map(clsRanked.map((r) => [r.index, r.score]));
  const meanRankByIdx = new Map(meanRanked.map((r) => [r.index, r.rank]));
  const meanScoreByIdx = new Map(meanRanked.map((r) => [r.index, r.score]));

  const rows = clsRanked.map((r) => {
    const clsScore = clsScoreByIdx.get(r.index) ?? 0;
    const meanScore = meanScoreByIdx.get(r.index) ?? 0;
    return {
      index: r.index,
      id: r.item?.id || `D-${r.index + 1}`,
      title: r.item?.title || `Passage ${r.index + 1}`,
      clsRank: clsRankByIdx.get(r.index) ?? 0,
      meanRank: meanRankByIdx.get(r.index) ?? 0,
      clsScore,
      meanScore,
      scoreDelta: clsScore - meanScore,
    };
  });

  const clsScoresOrdered = [];
  const meanScoresOrdered = [];
  for (let i = 0; i < n; i++) {
    clsScoresOrdered.push(clsScoreByIdx.get(i) ?? 0);
    meanScoresOrdered.push(meanScoreByIdx.get(i) ?? 0);
  }
  const spearman = spearmanRankCorrelation(clsScoresOrdered, meanScoresOrdered);
  const top1Changed = (clsRanked[0]?.index ?? -1) !== (meanRanked[0]?.index ?? -2);
  const meanAbsScoreDelta = rows.reduce((a, r) => a + Math.abs(r.scoreDelta), 0) / Math.max(1, n);
  const topScoreDelta = (clsRanked[0]?.score ?? 0) - (meanRanked[0]?.score ?? 0);

  return {
    rows,
    spearman,
    top1Changed,
    meanAbsScoreDelta,
    topScoreDelta,
  };
}

/**
 * Compare Stage 1 bi-encoder shortlist order with Stage 2 cross-encoder reranker output.
 */
export function computeRankShifts(shortlist, rerankResults) {
  const sorted = [...rerankResults].sort((a, b) => b.logit - a.logit);
  const stage2RankByIdx = new Map();
  sorted.forEach((r, pos) => stage2RankByIdx.set(r.idx, pos + 1));

  const s1Scores = shortlist.map((s) => s.score);
  const s2Logits = shortlist.map((_, i) => {
    const hit = rerankResults.find((r) => r.idx === i);
    return hit ? hit.logit : -100;
  });
  const spearman = spearmanRankCorrelation(s1Scores, s2Logits);

  const rows = sorted.map((r, pos) => {
    const s1 = shortlist[r.idx];
    const stage1Rank = r.idx + 1;
    const stage2Rank = pos + 1;
    return {
      idx: r.idx,
      id: s1?.item?.id || `D-${r.idx + 1}`,
      title: s1?.item?.title || `Candidate ${r.idx + 1}`,
      text: s1?.item?.text || r.passage || "",
      relevant: Boolean(s1?.item?.relevant),
      stage1Rank,
      stage1Score: s1?.score ?? 0,
      stage2Rank,
      stage2Logit: r.logit,
      stage2Prob: r.prob,
      lexical: r.lexical ?? 0,
      rankDelta: stage1Rank - stage2Rank,
    };
  });

  return {
    spearman,
    top1Changed: rows.length > 0 && rows[0].stage1Rank !== 1,
    rows,
  };
}

/** Approximate token counter (chars / 3.8 heuristic) before live tokenization. */
export function estimateTokens(text) {
  const s = String(text ?? "").trim();
  if (!s) return 0;
  return Math.max(1, Math.ceil(s.length / 3.8));
}

/** Build deterministic technical text targeting approximately `targetTokens` tokens. */
export function buildScalingDoc(targetTokens) {
  const sentence =
    "Rotary positional embeddings preserve relative token offsets across 8192-token enterprise documents without truncation. ";
  const wordCount = Math.max(18, Math.round(Number(targetTokens) * 0.72));
  const words = sentence.trim().split(/\s+/);
  const out = [];
  while (out.length < wordCount) out.push(...words);
  return out.slice(0, wordCount).join(" ");
}

/**
 * Ragged-safe RFC 4180 CSV parser supporting quoted commas, doubled quotes (""),
 * embedded CR/LF newlines, and uneven trailing columns.
 */
export function parseRfc4180Csv(rawText) {
  const text = String(rawText ?? "").replace(/^\uFEFF/, "");
  if (!text.trim()) return [];
  const rows = [];
  let row = [];
  let field = "";
  let inQuotes = false;

  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (inQuotes) {
      if (ch === '"') {
        if (text[i + 1] === '"') {
          field += '"';
          i += 1;
        } else {
          inQuotes = false;
        }
      } else {
        field += ch;
      }
    } else if (ch === '"') {
      inQuotes = true;
    } else if (ch === ",") {
      row.push(field);
      field = "";
    } else if (ch === "\r") {
      if (text[i + 1] === "\n") i += 1;
      row.push(field);
      rows.push(row);
      row = [];
      field = "";
    } else if (ch === "\n") {
      row.push(field);
      rows.push(row);
      row = [];
      field = "";
    } else {
      field += ch;
    }
  }
  row.push(field);
  if (row.length > 1 || row[0] !== "") rows.push(row);
  return rows;
}

/**
 * Parse uploaded CSV, JSON, Markdown, or plain text into normalized `{ id, title, text }[]` docs.
 */
export function parseUploadedDocuments(
  rawText,
  fileName = "upload.txt",
  { splitBlocks = true } = {},
) {
  const ext = String(fileName || "").toLowerCase().split(".").pop();
  const clean = String(rawText ?? "").replace(/^\uFEFF/, "");
  if (!clean.trim()) {
    throw new Error("Uploaded file is empty.");
  }

  if (ext === "json") {
    let parsed;
    try {
      parsed = JSON.parse(clean);
    } catch (e) {
      throw new Error(`Invalid JSON file: ${e?.message || e}`);
    }
    const arr = Array.isArray(parsed)
      ? parsed
      : Array.isArray(parsed?.documents)
      ? parsed.documents
      : Array.isArray(parsed?.passages)
      ? parsed.passages
      : Array.isArray(parsed?.rows)
      ? parsed.rows
      : null;
    if (!arr) {
      throw new Error("JSON must be an array or an object with a documents/passages/rows array.");
    }
    const docs = arr
      .map((entry, idx) => {
        if (typeof entry === "string") {
          const text = entry.trim();
          return text ? { id: `JSON-${idx + 1}`, title: `Item ${idx + 1}`, text } : null;
        }
        if (entry && typeof entry === "object") {
          const text = String(entry.text ?? entry.body ?? entry.content ?? entry.passage ?? "")
            .trim();
          if (!text) return null;
          return {
            id: String(entry.id ?? `JSON-${idx + 1}`).trim() || `JSON-${idx + 1}`,
            title: String(entry.title ?? entry.name ?? `Item ${idx + 1}`).trim() ||
              `Item ${idx + 1}`,
            text,
          };
        }
        return null;
      })
      .filter(Boolean);
    if (docs.length === 0) {
      throw new Error("JSON contained no non-empty text records.");
    }
    return docs;
  }

  if (ext === "csv") {
    const rows = parseRfc4180Csv(clean);
    if (rows.length === 0) throw new Error("CSV contains no rows.");
    const first = rows[0].map((c) => c.trim().toLowerCase());
    const hasHeader = first.some((h) =>
      ["id", "title", "text", "body", "content", "passage", "document", "sentence"].includes(h)
    );
    const header = hasHeader ? first : [];
    const dataRows = hasHeader ? rows.slice(1) : rows;
    const idCol = header.indexOf("id");
    const titleCol = header.findIndex((h) => h === "title" || h === "name" || h === "topic");
    const textCol = header.findIndex((h) =>
      ["text", "body", "content", "passage", "document", "sentence"].includes(h)
    );

    const docs = dataRows
      .map((cols, idx) => {
        if (!cols || cols.every((c) => !String(c ?? "").trim())) return null;
        let text = "";
        if (textCol >= 0 && cols[textCol] != null && String(cols[textCol]).trim()) {
          text = String(cols[textCol]).trim();
        } else {
          const fallbackIdx = cols.length - 1;
          text = String(cols[fallbackIdx] ?? "").trim();
        }
        if (!text) return null;
        const id = idCol >= 0 && cols[idCol] ? String(cols[idCol]).trim() : `CSV-${idx + 1}`;
        const title = titleCol >= 0 && cols[titleCol]
          ? String(cols[titleCol]).trim()
          : cols.length > 1 && textCol !== 0
          ? String(cols[0]).trim() || `Row ${idx + 1}`
          : `Row ${idx + 1}`;
        return { id, title, text };
      })
      .filter(Boolean);

    if (docs.length === 0) {
      throw new Error("CSV contained no non-empty text cells.");
    }
    return docs;
  }

  if (ext === "md" || ext === "markdown") {
    const normalized = clean.replace(/\r\n/g, "\n").trim();
    const sections = normalized.split(/\n(?=#{1,3}\s+)/).map((s) => s.trim()).filter(Boolean);
    const blocks = sections.length > 1
      ? sections
      : normalized.split(/\n{2,}(?=\S)/).map((s) => s.trim()).filter(Boolean);
    const docs = blocks
      .map((block, idx) => {
        const lines = block.split("\n");
        const m = lines[0].match(/^#{1,6}\s+(.+)$/);
        const title = m ? m[1].trim() : `Section ${idx + 1}`;
        const body = m ? lines.slice(1).join("\n").trim() || title : block;
        return body ? { id: `MD-${idx + 1}`, title, text: body } : null;
      })
      .filter(Boolean);
    if (docs.length === 0) throw new Error("Markdown file contained no readable sections.");
    return docs;
  }

  const normalized = clean.replace(/\r\n/g, "\n").trim();
  const blocks = splitBlocks
    ? normalized.split(/\n{2,}(?=\S)/).map((s) => s.trim()).filter(Boolean)
    : normalized.split("\n").map((s) => s.trim()).filter(Boolean);
  const finalBlocks = blocks.length > 1
    ? blocks
    : normalized.split("\n").map((s) => s.trim()).filter(Boolean);
  if (finalBlocks.length === 0) throw new Error("Text file contained no readable lines.");
  return finalBlocks.map((text, idx) => ({
    id: `TXT-${idx + 1}`,
    title: `Passage ${idx + 1}`,
    text,
  }));
}

/** OWASP formula-injection safe RFC 4180 CSV cell escaper. */
export function escapeCsvCell(value) {
  const raw = String(value ?? "");
  const safe = /^[ \t\r\n]*[=+\-@\t\r]/.test(raw) ? `'${raw}` : raw;
  if (/[",\r\n]/.test(safe)) {
    return `"${safe.replace(/"/g, '""')}"`;
  }
  return safe;
}

/** Format rows into RFC 4180 CSV with explicit headers even when rows is empty. */
export function formatExportCsv(rows, columns) {
  const cols = Array.isArray(columns) && columns.length
    ? columns
    : rows.length
    ? Object.keys(rows[0])
    : [];
  const headerLine = cols.map(escapeCsvCell).join(",");
  if (!rows || rows.length === 0) {
    return cols.length ? `${headerLine}\n` : "";
  }
  const lines = rows.map((row) => cols.map((c) => escapeCsvCell(row[c])).join(","));
  return `${[headerLine, ...lines].join("\n")}\n`;
}

/** Format JSON export with grounded upstreamModel + onnxRepo + runtime provenance. */
export function formatExportJson(payload) {
  return JSON.stringify(
    {
      upstreamModel: UPSTREAM_MODEL,
      onnxRepo: ONNX_REPO,
      onnxFile: ONNX_FILE,
      task: TASK,
      pipelineTask: PIPELINE_TASK,
      pooling: POOLING,
      dim: EMBEDDING_DIM,
      maxContextTokens: MAX_CONTEXT_TOKENS,
      dtype: WASM_DTYPE,
      exportedAt: new Date().toISOString(),
      ...payload,
    },
    null,
    2,
  );
}

// ── Grounded Presets ─────────────────────────────────────────────────────────

export const OVERVIEW_PRESETS = [
  {
    id: "auth-security",
    label: "Passkeys & Phishing Defense",
    query: "How do hardware security keys prevent credential phishing across origins?",
    documents: [
      {
        id: "S-1",
        title: "FIDO2 WebAuthn Origin Binding",
        text:
          "Hardware FIDO2 passkeys cryptographically bind each challenge signature to the exact TLS origin, blocking lookalike phishing proxies from replaying credentials.",
        relevant: true,
      },
      {
        id: "S-2",
        title: "Passkey Attestation & Resident Keys",
        text:
          "Discoverable WebAuthn credentials store asymmetric private keys inside a secure enclave so authentication completes without sending reusable secrets over the network.",
        relevant: true,
      },
      {
        id: "S-3",
        title: "Legacy SMS OTP Interception",
        text:
          "Six-digit SMS verification codes remain vulnerable to SIM swapping and real-time reverse-proxy phishing toolkits that forward user-typed codes.",
        relevant: false,
      },
      {
        id: "S-4",
        title: "Sourdough Cold Proofing",
        text:
          "Cold retarding shaped sourdough boules overnight at 4 C slows yeast fermentation while letting lactic acid bacteria develop complex crust flavor.",
        relevant: false,
      },
    ],
  },
  {
    id: "long-context-rfc",
    label: "8K Release Notes & RoPE",
    query: "Why does GTE-Base v1.5 maintain attention fidelity beyond 512 tokens?",
    documents: [
      {
        id: "R-1",
        title: "Rotary Position Embeddings (RoPE)",
        text:
          "GTE-Base EN v1.5 replaces fixed 512-slot absolute positional tables with Rotary Position Embeddings (rope_theta=1,000,000) and GLU layers trained up to 8,192 tokens.",
        relevant: true,
      },
      {
        id: "R-2",
        title: "CLS Token Pooling Contract",
        text:
          "Per 1_Pooling/config.json, GTE-Base v1.5 reads the normalized [CLS] token hidden state (768-d) rather than averaging all sequence tokens.",
        relevant: true,
      },
      {
        id: "R-3",
        title: "512-Token BERT Cutoff",
        text:
          "Classic BERT checkpoints built with absolute position embeddings truncate sequences after 512 WordPiece tokens, dropping late document clauses.",
        relevant: false,
      },
      {
        id: "R-4",
        title: "Coastal Kelp Forest Survey",
        text:
          "Cold upwelling currents along temperate coastlines supply nitrates that support rapid giant kelp canopy growth through late summer.",
        relevant: false,
      },
    ],
  },
  {
    id: "incident-runbook",
    label: "Database Failover Runbook",
    query: "What steps avoid split-brain writes during a primary Postgres failover?",
    documents: [
      {
        id: "DB-1",
        title: "STONITH Lease Fencing",
        text:
          "Fence the unresponsive primary via storage-level lease revocation before promoting the synchronous standby so two leaders never accept writes simultaneously.",
        relevant: true,
      },
      {
        id: "DB-2",
        title: "Synchronous WAL Quorum",
        text:
          "Require synchronous_commit=remote_apply across at least one standby replica so committed transactions survive an abrupt primary region outage.",
        relevant: true,
      },
      {
        id: "DB-3",
        title: "Connection Pool Timeout",
        text:
          "PgBouncer transaction pooling reduces backend memory overhead for bursty web traffic by multiplexing thousands of idle client sockets.",
        relevant: false,
      },
      {
        id: "DB-4",
        title: "Ceramic Kiln Firing Curve",
        text:
          "Cone 6 stoneware glazes require a controlled 60 C per hour soak near 1,220 C to avoid pinholing on iron-rich clay bodies.",
        relevant: false,
      },
    ],
  },
];

const LONG_PREAMBLE = buildScalingDoc(760);

export const BASICS_PRESETS = [
  {
    id: "cloud-kv",
    label: "Edge Cache & Eviction",
    query: "How does a local cache verify model integrity before skipping network downloads?",
    longNeedleQuery: "What is the secret backup passphrase for the Atlantic subsea vault?",
    longNeedleDoc:
      `${LONG_PREAMBLE} Appendix Clause 88: The secret backup passphrase for the Atlantic subsea vault is Cobalt-Lantern-94.`,
    longDistractorDoc:
      `${LONG_PREAMBLE} Appendix Clause 88: Routine quarterly thermal calibration for the Atlantic subsea repeater completed normally.`,
    documents: [
      {
        id: "D1",
        text:
          "Verify recorded model file sizes and SHA-256 digests in Cache Storage or OPFS before reporting ready so partial evictions never masquerade as intact.",
        relevant: true,
      },
      {
        id: "D2",
        text:
          "Check that every required ONNX graph and tokenizer artifact is present locally before auto-initialising an offline Web Worker.",
        relevant: true,
      },
      {
        id: "D3",
        text:
          "Cross-origin resource sharing headers govern which HTTP methods browser fetch requests may send to external APIs.",
        relevant: false,
      },
      {
        id: "D4",
        text:
          "Alpine glacial moraines record historical ice-sheet advances through unsorted boulder and gravel ridges.",
        relevant: false,
      },
      {
        id: "D5",
        text:
          "Double-storing multi-hundred-megabyte weights inside both the service worker and library cache triggers origin quota eviction.",
        relevant: false,
      },
    ],
  },
  {
    id: "zero-trust",
    label: "Zero-Trust mTLS",
    query: "Why do microservices enforce mutual TLS certificates instead of static API keys?",
    longNeedleQuery:
      "Which emergency cipher rotation threshold triggers immediate mTLS revocation?",
    longNeedleDoc:
      `${LONG_PREAMBLE} Security Addendum 14: The emergency cipher rotation threshold triggers immediate mTLS revocation after 3 handshake replay anomalies.`,
    longDistractorDoc:
      `${LONG_PREAMBLE} Security Addendum 14: Scheduled annual root certificate archival completed with zero handshake replay anomalies.`,
    documents: [
      {
        id: "D1",
        text:
          "Short-lived SPIFFE X.509 certificates authenticate both caller and callee during TLS negotiation and expire automatically without shared secrets.",
        relevant: true,
      },
      {
        id: "D2",
        text:
          "Mutual TLS prevents stolen bearer tokens from impersonating upstream services across lateral east-west mesh links.",
        relevant: true,
      },
      {
        id: "D3",
        text:
          "Long-lived static API keys leaked in CI logs remain valid until manually rotated across every downstream consumer.",
        relevant: false,
      },
      {
        id: "D4",
        text:
          "Baroque harpsichords pluck strings with delrin or bird-quill plectra rather than striking them with felt hammers.",
        relevant: false,
      },
      {
        id: "D5",
        text:
          "DNS round-robin records distribute initial TCP connections without performing live backend health checks.",
        relevant: false,
      },
    ],
  },
];

export const CORPUS_PRESETS = [
  {
    id: "eng-runbook",
    label: "Engineering Runbooks & Dup Audit",
    threshold: 0.80,
    query: "How do we prevent origin quota eviction when caching large ONNX models in Chrome?",
    documents: [
      {
        id: "KB-01",
        title: "Avoid Double-Caching ONNX Blobs",
        text:
          "Never store multi-hundred-megabyte ONNX artifacts in both a custom service worker cache and transformers-cache; serve weights via caches.match() across existing caches so origin storage quotas are not doubled.",
      },
      {
        id: "KB-02",
        title: "Prevent Service Worker Double Storage (Dup)",
        text:
          "Do not duplicate large ONNX model files inside both sw.js and transformers-cache; forward requests with caches.match() across existing caches to avoid blowing browser origin storage limits.",
      },
      {
        id: "KB-03",
        title: "Worker FIFO Serialization & Dispose Epoch",
        text:
          "Serialize ONNX Runtime Web calls through a strict promise queue and increment a synchronous disposeEpoch counter inside the dispose handler so stale async loads cannot revive freed sessions.",
      },
      {
        id: "KB-04",
        title: "WebGPU Adapter Probe Before Dispatch",
        text:
          "Probe navigator.gpu.requestAdapter() before selecting the WebGPU execution provider because headless or driver-blocked browsers can expose navigator.gpu with null adapters.",
      },
      {
        id: "KB-05",
        title: "OWASP Formula-Safe CSV Export",
        text:
          "Prefix spreadsheet trigger characters (=, +, -, @, tab, CR) even after leading whitespace before quoting RFC 4180 cells so exported analytics cannot execute formulas when opened in Excel.",
      },
      {
        id: "KB-06",
        title: "8K Rotary Context Override",
        text:
          "Override tokenizer.model_max_length to 8192 for Alibaba-NLP/gte-base-en-v1.5 because tokenizer_config.json defaults max_length to 512 despite 8,192 rotary position embeddings.",
      },
      {
        id: "KB-07",
        title: "Main-Thread Yielding Under Batch Indexing",
        text:
          "Run tensor forward passes inside a dedicated module Web Worker and call scheduler.yield() between UI batch updates so INP stays responsive during large document uploads.",
      },
      {
        id: "KB-08",
        title: "8K Policy Appendix Long Chunk",
        text: `${
          buildScalingDoc(620)
        } Section 9.4: All client-side RAG pipelines must verify SHA-256 LFS digests before marking an indexed model pack ready.`,
      },
    ],
  },
  {
    id: "cloud-sla",
    label: "Cloud SLA & Privacy Policies",
    threshold: 0.78,
    query: "Where are customer embeddings processed and how long are prompts retained?",
    documents: [
      {
        id: "POL-01",
        title: "Zero-Retention On-Device Inference",
        text:
          "All document tokenization and 768-d embedding computation occur locally inside your browser Web Worker; zero customer prompts or vectors leave the device.",
      },
      {
        id: "POL-02",
        title: "Local Browser Processing Guarantee (Dup)",
        text:
          "Document chunking and 768-dimensional vector generation run strictly on the visitor device via WebAssembly with zero server upload or prompt retention.",
      },
      {
        id: "POL-03",
        title: "99.95% Regional Failover SLA",
        text:
          "Enterprise control-plane endpoints guarantee 99.95% monthly uptime backed by automated multi-zone health checks and sub-60-second DNS failover.",
      },
      {
        id: "POL-04",
        title: "SOC 2 Key Rotation Cadence",
        text:
          "Customer-managed KMS encryption keys rotate every 90 days with immutable audit logs retained for seven years.",
      },
      {
        id: "POL-05",
        title: "Accessibility 44px Hitbox Standard",
        text:
          "Every interactive control across desktop and 360px mobile viewports maintains at least a 44x44px hit target and visible focus ring.",
      },
      {
        id: "POL-06",
        title: "Apache-2.0 Model Licensing",
        text:
          "Alibaba-NLP/gte-base-en-v1.5 and jinaai/jina-reranker-v1-turbo-en are both distributed under permissive Apache-2.0 licenses for commercial offline deployment.",
      },
    ],
  },
];

export const WILD_CONSTELLATION_CORPUS = {
  defaultQuery: "How do rotary position embeddings enable 8K-token retrieval in browsers?",
  suggestedQueries: [
    "How do rotary position embeddings enable 8K-token retrieval in browsers?",
    "How do hardware passkeys block credential phishing proxies?",
    "Why does synchronous Postgres replication prevent data loss?",
    "How does sourdough cold proofing improve crust flavor?",
  ],
  passages: [
    {
      id: "AI-1",
      cluster: "Web AI & Embeddings",
      text:
        "GTE-Base EN v1.5 uses Rotary Position Embeddings (RoPE) and CLS pooling to encode up to 8,192 tokens into 768-d vectors in browser WebAssembly.",
    },
    {
      id: "AI-2",
      cluster: "Web AI & Embeddings",
      text:
        "Cross-encoder rerankers attend jointly across query and passage tokens, catching negation and keyword traps that bi-encoder cosine misses.",
    },
    {
      id: "AI-3",
      cluster: "Web AI & Embeddings",
      text:
        "1-bit binary quantization packs sign bits of normalized embeddings into compact Uint8Array bitsets for fast Hamming distance filtering.",
    },
    {
      id: "AI-4",
      cluster: "Web AI & Embeddings",
      text:
        "Web Workers keep WASM tensor math off the main thread while scheduler.yield() prevents long DOM updates from hurting INP.",
    },
    {
      id: "SEC-1",
      cluster: "Security & Auth",
      text:
        "FIDO2 WebAuthn passkeys bind cryptographic signatures to the exact TLS origin, neutralizing adversary-in-the-middle phishing sites.",
    },
    {
      id: "SEC-2",
      cluster: "Security & Auth",
      text:
        "Mutual TLS with short-lived SPIFFE certificates authenticates both client and server workloads across zero-trust service meshes.",
    },
    {
      id: "SEC-3",
      cluster: "Security & Auth",
      text:
        "OWASP CSV escaping prefixes cells starting with =, +, -, or @ so exported reports cannot trigger spreadsheet formula execution.",
    },
    {
      id: "SEC-4",
      cluster: "Security & Auth",
      text:
        "Content Security Policy script-src hashes restrict inline script execution even if untrusted user text is rendered cleanly.",
    },
    {
      id: "SYS-1",
      cluster: "Distributed Systems",
      text:
        "Synchronous WAL replication confirms commits only after at least one standby writes records to durable storage.",
    },
    {
      id: "SYS-2",
      cluster: "Distributed Systems",
      text:
        "Raft leader election uses randomized timeouts and monotonic term numbers to avoid split-brain consensus during partitions.",
    },
    {
      id: "SYS-3",
      cluster: "Distributed Systems",
      text:
        "STONITH lease fencing revokes storage access from a stalled primary node before promoting a replacement replica.",
    },
    {
      id: "SYS-4",
      cluster: "Distributed Systems",
      text:
        "Token-bucket rate limiters smooth sudden request bursts while enforcing steady-state API quotas across multi-tenant gateways.",
    },
    {
      id: "CUL-1",
      cluster: "Culinary & Craft",
      text:
        "Overnight cold proofing at 4 C lets lactic acid bacteria deepen sourdough flavor while slowing wild yeast expansion.",
    },
    {
      id: "CUL-2",
      cluster: "Culinary & Craft",
      text:
        "High-extraction stone-milled bread flour retains bran oils and minerals that boost dough hydration and crust aroma.",
    },
    {
      id: "CUL-3",
      cluster: "Culinary & Craft",
      text:
        "Steam injection during the first ten minutes of baking keeps dough skin supple for dramatic oven spring.",
    },
    {
      id: "CUL-4",
      cluster: "Culinary & Craft",
      text:
        "Conching chocolate for 48 hours volatilizes acetic bitterness and coats cocoa solids smoothly in cocoa butter.",
    },
  ],
};

const NEEDLE_HAYSTACK = buildScalingDoc(740);

export const ADVERSARIAL_PROBES = [
  {
    id: "negation",
    label: "Negation polarity flip",
    category: "negation",
    textA: "The browser did NOT reject the WebGPU adapter during capability probing.",
    textB: "Capability probing succeeded and the browser accepted the WebGPU adapter.",
    textC: "The browser rejected the WebGPU adapter during capability probing.",
  },
  {
    id: "antonyms",
    label: "Antonym / directional swap",
    category: "antonyms",
    textA: "Increasing batch size reduced total throughput on CPU WebAssembly.",
    textB: "Larger batch sizes made CPU WebAssembly inference slower overall.",
    textC: "Increasing batch size boosted total throughput on CPU WebAssembly.",
  },
  {
    id: "surface-overlap",
    label: "Surface-word overlap trap",
    category: "lexical-trap",
    textA: "How do I replace an expired TLS client certificate in nginx?",
    textB: "Steps to rotate and reload an mTLS PEM certificate chain in nginx.",
    textC: "Expired coffee beans in a ceramic jar do not affect TLS nginx logs.",
  },
  {
    id: "long-tail-needle",
    label: "Long-tail needle (>700 tok)",
    category: "long-context-needle",
    textA: "What is the emergency vault passphrase for the Atlantic subsea repeater?",
    textB:
      `${NEEDLE_HAYSTACK} Final Addendum: The emergency vault passphrase for the Atlantic subsea repeater is Cobalt-Lantern-94.`,
    textC:
      `${NEEDLE_HAYSTACK} Final Addendum: Routine quarterly voltage inspection for the Atlantic subsea repeater completed normally.`,
  },
  {
    id: "paraphrase",
    label: "Paraphrase invariance",
    category: "paraphrase",
    textA: "Off-main-thread Web Workers keep page interactions responsive during model inference.",
    textB:
      "Running ONNX forward passes inside a background worker prevents UI clicks from freezing.",
    textC: "Downloading 150 MB fonts synchronously blocks CSS cascade evaluation on mobile.",
  },
];

export const MULTIMODEL_PRESETS = [
  {
    id: "long-rag-needle",
    label: "8K Long-Tail Clause + Trap",
    query: "Which failover condition forces immediate primary node fencing?",
    documents: [
      {
        id: "DOC-1",
        title: "Storage Lease Fencing Addendum (>600 tok)",
        text: `${
          Array.from(
            { length: 28 },
            () =>
              "Cluster telemetry monitors replication lag, checkpoint throughput, and connection pool saturation across regional PostgreSQL availability zones.",
          ).join(" ")
        } Operational Rule 42: Immediate primary node fencing is forced whenever heartbeat lease renewal fails for 12 seconds AND two witness nodes report a network partition.`,
        relevant: true,
      },
      {
        id: "DOC-2",
        title: "Keyword Trap: Campus Perimeter Fencing",
        text:
          "Campus perimeter fencing installation uses galvanized steel posts and primary gate sensors rather than database software.",
        relevant: false,
      },
      {
        id: "DOC-3",
        title: "Replica Read-Only Routing",
        text:
          "Read-only analytical queries route to asynchronous standbys to keep primary CPU headroom free for transactional OLTP writes.",
        relevant: false,
      },
      {
        id: "DOC-4",
        title: "WAL Compression Tuning",
        text:
          "Enabling zstd WAL compression lowers replication bandwidth during bulk index rebuilds without changing failover thresholds.",
        relevant: false,
      },
      {
        id: "DOC-5",
        title: "Negation Trap: No Fencing During Upgrade",
        text:
          "Rolling minor-version upgrades do NOT force primary node fencing when planned switchover drains active connections first.",
        relevant: false,
      },
      {
        id: "DOC-6",
        title: "Connection Pooler Drain Hook",
        text:
          "Graceful connection drain pauses new transactions for 3 seconds before shifting VIP traffic to the promoted standby.",
        relevant: false,
      },
    ],
  },
  {
    id: "security-audit",
    label: "Security Policy Negation & Origin",
    query: "Does a valid WebAuthn passkey prevent reverse-proxy credential replay?",
    documents: [
      {
        id: "SEC-A",
        title: "Origin-Bound Challenge Verification",
        text:
          "Yes — WebAuthn authenticators sign the browser's exact origin string inside clientDataJSON, so a reverse-proxy phishing domain fails signature verification.",
        relevant: true,
      },
      {
        id: "SEC-B",
        title: "Reverse-Proxy SMS Replay Risk",
        text:
          "Legacy password and SMS OTP flows do NOT prevent reverse-proxy credential replay because one-time codes lack cryptographic origin binding.",
        relevant: false,
      },
      {
        id: "SEC-C",
        title: "Passkey Backup Sync Architecture",
        text:
          "Cloud-synced passkeys encrypt private keys end-to-end across user devices without exposing raw secrets to relying parties.",
        relevant: false,
      },
      {
        id: "SEC-D",
        title: "CSP Frame-Ancestors Header",
        text:
          "Setting Content-Security-Policy frame-ancestors 'none' stops clickjacking overlays inside third-party iframes.",
        relevant: false,
      },
      {
        id: "SEC-E",
        title: "HSTS Preload Inclusion",
        text:
          "HTTP Strict Transport Security preload lists force browsers to upgrade plaintext requests to HTTPS before the first packet.",
        relevant: false,
      },
      {
        id: "SEC-F",
        title: "Token Expiry Clock Skew",
        text:
          "JWT audience and not-before claims allow 30 seconds of clock skew across stateless edge verification nodes.",
        relevant: false,
      },
    ],
  },
];
