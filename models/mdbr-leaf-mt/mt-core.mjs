// Pure, browser-free math, MRL truncation, scalar int8 & 1-bit binary quantization,
// cosine clustering, deterministic 2D PCA, adversarial geometry probes, rank-shift metrics,
// RFC 4180 ragged-safe CSV parsing, OWASP formula-safe exports, and curated multi-task presets
// for MongoDB/mdbr-leaf-mt (Apache-2.0, 23M-param MiniLM-L6-v2 LEAF multi-task encoder).

export const UPSTREAM_MODEL = "MongoDB/mdbr-leaf-mt";
export const ONNX_REPO = "MongoDB/mdbr-leaf-mt";
export const ONNX_FILE = "onnx/model_quantized.onnx";
export const ONNX_DATA_FILE = "onnx/model_quantized.onnx_data";
export const TASK = "feature-extraction";
export const LICENSE = "apache-2.0";
export const LICENSE_SPDX = "Apache-2.0";
export const ARCHITECTURE =
  "BertModel (MiniLM-L6-v2 LEAF multi-task distillation, 6 layers, 12 heads)";
export const POOLING = "mean";
export const EMBEDDING_DIM = 384;
export const MAX_CONTEXT_TOKENS = 512;
export const VOCAB_SIZE = 30522;
export const NUM_LAYERS = 6;
export const NUM_HEADS = 12;
export const PARAM_COUNT_M = 23;
export const WASM_DTYPE = "q8";
export const WASM_BYTES = 23_270_152;
export const WASM_SIZE_MB = 23.27;
export const QUERY_PREFIX = "Represent this sentence for searching relevant passages: ";
export const MRL_DIMS = [384, 256, 128, 64];

// Stage 2 Multi-Model partner: MS MARCO MiniLM Cross-Encoder (22.7 MB q8 WASM -> 46.0 MB combined).
export const RERANKER_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2";
export const RERANKER_DTYPE = "q8";
export const RERANKER_SIZE_MB = 22.7;
export const RERANKER_LICENSE = "apache-2.0";
export const COMBINED_PIPELINE_MB = 46.0;

/** Format a query with MongoDB LEAF's retrieval prefix when asymmetric query prompting is enabled. */
export function formatQueryText(query, usePrefix = false) {
  const clean = String(query ?? "").trim();
  if (!clean) return "";
  if (!usePrefix) return clean;
  if (clean.startsWith(QUERY_PREFIX)) return clean;
  return `${QUERY_PREFIX}${clean}`;
}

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
 * Matryoshka Representation Learning (MRL) truncation:
 * slice the first `targetDim` dimensions and L2 re-normalize to unit length.
 */
export function truncateMrl(vec, targetDim) {
  const d = Math.max(1, Math.min(vec.length, Math.floor(Number(targetDim) || vec.length)));
  const sliced = new Float32Array(d);
  for (let i = 0; i < d; i++) {
    sliced[i] = Number(vec[i]) || 0;
  }
  return l2Normalize(sliced).vector;
}

/**
 * Scalar int8 quantization over symmetric [-rangeAbs, +rangeAbs] calibration bounds
 * (as documented in MongoDB/mdbr-leaf-mt model card).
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

/** Compute Top-1 hit and positive-vs-negative separation margin for ranked results. */
export function computeRetrievalMargin(ranked, relevantIndices = [0]) {
  if (!ranked || ranked.length === 0) {
    return { topScore: 0, bestPos: 0, bestNeg: 0, margin: 0, top1Relevant: false, targetRank: 0 };
  }
  const relSet = new Set(relevantIndices);
  let bestPos = -Infinity;
  let bestNeg = -Infinity;
  let targetRank = ranked.length;
  for (const r of ranked) {
    if (relSet.has(r.index)) {
      if (r.score > bestPos) bestPos = r.score;
      if (r.rank < targetRank) targetRank = r.rank;
    } else if (r.score > bestNeg) {
      bestNeg = r.score;
    }
  }
  if (!Number.isFinite(bestPos)) bestPos = 0;
  if (!Number.isFinite(bestNeg)) bestNeg = 0;
  return {
    topScore: ranked[0].score,
    bestPos,
    bestNeg,
    margin: bestPos - bestNeg,
    top1Relevant: relSet.has(ranked[0].index),
    targetRank,
  };
}

/** Compute Spearman rank correlation rho between two equal-length rank maps (by index). */
export function spearmanBetweenRankings(baseRanked, testRanked) {
  const n = Math.min(baseRanked.length, testRanked.length);
  if (n <= 1) return 1;
  const basePos = new Map();
  const testPos = new Map();
  baseRanked.forEach((r) => basePos.set(r.index, r.rank));
  testRanked.forEach((r) => testPos.set(r.index, r.rank));
  let sumD2 = 0;
  for (const [idx, r1] of basePos.entries()) {
    const r2 = testPos.get(idx) ?? n;
    const d = r1 - r2;
    sumD2 += d * d;
  }
  return 1 - (6 * sumD2) / (n * (n * n - 1));
}

/**
 * Evaluate MRL truncation (384d -> 256d -> 128d -> 64d) plus scalar int8 and 1-bit binary
 * quantization without re-running the encoder. Measures ranking Spearman retention, Top-1 hit,
 * pos/neg margin, and storage compression ratio vs 384-d float32 (1,536 bytes).
 */
export function computeCompressionCurve(
  queryVec,
  docVecs,
  relevantIndices = [0],
  dims = MRL_DIMS,
) {
  const fullDim = queryVec.length || EMBEDDING_DIM;
  const baselineBytes = fullDim * 4;
  const baseRanked = rankByQuery(queryVec, docVecs);
  const rows = [];

  for (const rawDim of dims) {
    const dim = Math.min(fullDim, rawDim);
    const qT = truncateMrl(queryVec, dim);
    const dT = docVecs.map((v) => truncateMrl(v, dim));
    const ranked = rankByQuery(qT, dT);
    const stats = computeRetrievalMargin(ranked, relevantIndices);
    const bytesPerVec = dim * 4;
    rows.push({
      id: `mrl-${dim}`,
      label: `${dim}-d float32`,
      kind: "mrl",
      dim,
      precision: "fp32",
      bytesPerVec,
      compressionRatio: baselineBytes / bytesPerVec,
      topHit: stats.top1Relevant,
      targetRank: stats.targetRank,
      bestPos: stats.bestPos,
      bestNeg: stats.bestNeg,
      margin: stats.margin,
      rankSpearman: spearmanBetweenRankings(baseRanked, ranked),
      ranked,
    });
  }

  // Scalar int8 quantization at full 384d (range [-0.35, +0.35] for unit-norm embeddings, or [-1, +1] safe)
  const qInt8 = quantizeInt8(queryVec, 1.0);
  const dInt8 = docVecs.map((v) => quantizeInt8(v, 1.0));
  const int8Ranked = rankByQuery(qInt8, dInt8, null, int8CosineSimilarity);
  const int8Stats = computeRetrievalMargin(int8Ranked, relevantIndices);
  rows.push({
    id: "int8-384",
    label: `${fullDim}-d int8`,
    kind: "quant",
    dim: fullDim,
    precision: "int8",
    bytesPerVec: fullDim,
    compressionRatio: baselineBytes / fullDim,
    topHit: int8Stats.top1Relevant,
    targetRank: int8Stats.targetRank,
    bestPos: int8Stats.bestPos,
    bestNeg: int8Stats.bestNeg,
    margin: int8Stats.margin,
    rankSpearman: spearmanBetweenRankings(baseRanked, int8Ranked),
    ranked: int8Ranked,
  });

  // 1-bit binary quantization at full 384d (48 bytes/vector = 32x smaller!)
  const binRanked = rankByQuery(
    queryVec,
    docVecs,
    null,
    (qa, db) => binaryHammingSimilarity(qa, db, fullDim).similarity,
  );
  const binStats = computeRetrievalMargin(binRanked, relevantIndices);
  const binBytes = Math.ceil(fullDim / 8);
  rows.push({
    id: "binary-384",
    label: `${fullDim}-d 1-bit binary`,
    kind: "binary",
    dim: fullDim,
    precision: "1-bit",
    bytesPerVec: binBytes,
    compressionRatio: baselineBytes / binBytes,
    topHit: binStats.top1Relevant,
    targetRank: binStats.targetRank,
    bestPos: binStats.bestPos,
    bestNeg: binStats.bestNeg,
    margin: binStats.margin,
    rankSpearman: spearmanBetweenRankings(baseRanked, binRanked),
    ranked: binRanked,
  });

  return rows;
}

/**
 * Connected-component cosine clustering and near-duplicate pair extraction.
 */
export function clusterByCosine(items, vectors, threshold = 0.82) {
  const n = Math.min(items.length, vectors.length);
  const adj = Array.from({ length: n }, () => []);
  const duplicatePairs = [];

  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      const sim = cosineSimilarity(vectors[i], vectors[j]);
      if (sim >= threshold) {
        adj[i].push(j);
        adj[j].push(i);
        duplicatePairs.push({ i, j, similarity: sim });
      }
    }
  }
  duplicatePairs.sort((a, b) => b.similarity - a.similarity);

  const visited = new Uint8Array(n);
  const clusters = [];
  const itemClusterIds = new Array(n).fill(0);

  for (let i = 0; i < n; i++) {
    if (visited[i]) continue;
    const queue = [i];
    visited[i] = 1;
    const members = [];
    while (queue.length > 0) {
      const cur = queue.shift();
      members.push(cur);
      for (const nxt of adj[cur]) {
        if (!visited[nxt]) {
          visited[nxt] = 1;
          queue.push(nxt);
        }
      }
    }
    members.sort((a, b) => a - b);
    const clusterId = clusters.length + 1;
    for (const m of members) itemClusterIds[m] = clusterId;
    clusters.push({ clusterId, memberIndices: members, size: members.length });
  }

  return {
    threshold,
    clusters,
    itemClusterIds,
    uniqueCount: clusters.length,
    duplicateCount: Math.max(0, n - clusters.length),
    duplicatePairs,
  };
}

/**
 * Deterministic 2D PCA via centered covariance power iteration + deflation.
 * Returns orthonormal principal axes, 2D coordinates, and variance explained.
 */
export function fitPca2D(vectors) {
  const n = vectors.length;
  if (n === 0) return { mean: [], pc1: [], pc2: [], points: [], var1: 0, var2: 0, explained: 0 };
  const dim = vectors[0].length;
  const mean = new Float64Array(dim);
  for (let i = 0; i < n; i++) {
    const v = vectors[i];
    for (let d = 0; d < dim; d++) mean[d] += Number(v[d]) || 0;
  }
  for (let d = 0; d < dim; d++) mean[d] /= n;

  const centered = vectors.map((v) => {
    const row = new Float64Array(dim);
    for (let d = 0; d < dim; d++) row[d] = (Number(v[d]) || 0) - mean[d];
    return row;
  });

  let totalVar = 0;
  for (let i = 0; i < n; i++) {
    for (let d = 0; d < dim; d++) totalVar += centered[i][d] * centered[i][d];
  }

  const powerIter = (data, orthoTo = null) => {
    const vec = new Float64Array(dim);
    for (let d = 0; d < dim; d++) vec[d] = Math.sin((d + 1) * 1.6180339) + 0.25;
    const normalizeVec = (w) => {
      if (orthoTo) {
        let proj = 0;
        for (let d = 0; d < dim; d++) proj += w[d] * orthoTo[d];
        for (let d = 0; d < dim; d++) w[d] -= proj * orthoTo[d];
      }
      let norm = 0;
      for (let d = 0; d < dim; d++) norm += w[d] * w[d];
      norm = Math.sqrt(norm);
      if (norm > 1e-12) {
        for (let d = 0; d < dim; d++) w[d] /= norm;
      } else {
        w.fill(0);
        for (let d = 0; d < dim; d++) {
          if (!orthoTo || Math.abs(orthoTo[d]) < 0.9) {
            w[d] = 1;
            break;
          }
        }
        if (orthoTo) {
          let p = 0;
          for (let d = 0; d < dim; d++) p += w[d] * orthoTo[d];
          for (let d = 0; d < dim; d++) w[d] -= p * orthoTo[d];
          let n2 = 0;
          for (let d = 0; d < dim; d++) n2 += w[d] * w[d];
          n2 = Math.sqrt(n2) || 1;
          for (let d = 0; d < dim; d++) w[d] /= n2;
        }
      }
    };
    normalizeVec(vec);
    const next = new Float64Array(dim);
    for (let iter = 0; iter < 40; iter++) {
      next.fill(0);
      for (let i = 0; i < n; i++) {
        const row = data[i];
        let dot = 0;
        for (let d = 0; d < dim; d++) dot += row[d] * vec[d];
        for (let d = 0; d < dim; d++) next[d] += dot * row[d];
      }
      normalizeVec(next);
      let diff = 0;
      for (let d = 0; d < dim; d++) diff += Math.abs(next[d] - vec[d]);
      vec.set(next);
      if (diff < 1e-9) break;
    }
    let eig = 0;
    for (let i = 0; i < n; i++) {
      let dot = 0;
      for (let d = 0; d < dim; d++) dot += data[i][d] * vec[d];
      eig += dot * dot;
    }
    return { axis: vec, eig };
  };

  const first = powerIter(centered, null);
  const deflated = centered.map((row) => {
    const out = new Float64Array(dim);
    let dot = 0;
    for (let d = 0; d < dim; d++) dot += row[d] * first.axis[d];
    for (let d = 0; d < dim; d++) out[d] = row[d] - dot * first.axis[d];
    return out;
  });
  const second = powerIter(deflated, first.axis);

  const points = centered.map((row) => {
    let x = 0;
    let y = 0;
    for (let d = 0; d < dim; d++) {
      x += row[d] * first.axis[d];
      y += row[d] * second.axis[d];
    }
    return { x, y };
  });

  const var1 = totalVar > 1e-12 ? first.eig / totalVar : 0;
  const var2 = totalVar > 1e-12 ? second.eig / totalVar : 0;
  return {
    mean: Array.from(mean),
    pc1: Array.from(first.axis),
    pc2: Array.from(second.axis),
    points,
    var1,
    var2,
    explained: Math.min(1, var1 + var2),
  };
}

/** Project a single out-of-sample vector onto a previously fitted 2D PCA basis. */
export function projectPca2D(vec, pca) {
  if (!pca || !pca.pc1?.length) return { x: 0, y: 0 };
  const dim = Math.min(vec.length, pca.pc1.length);
  let x = 0;
  let y = 0;
  for (let d = 0; d < dim; d++) {
    const centered = (Number(vec[d]) || 0) - (pca.mean[d] || 0);
    x += centered * pca.pc1[d];
    y += centered * pca.pc2[d];
  }
  return { x, y };
}

/**
 * Evaluate adversarial pair behaviors (cosine between A and B vs A and C distractor/opposite).
 */
export function computeAdversarialProbeResults(probes, embeddingsByProbe) {
  return probes.map((probe, idx) => {
    const [vecA, vecB, vecC] = embeddingsByProbe[idx] || [];
    const simAB = vecA && vecB ? cosineSimilarity(vecA, vecB) : 0;
    const simAC = vecA && vecC ? cosineSimilarity(vecA, vecC) : 0;
    const margin = simAB - simAC;
    const passed = probe.expectHigher === "AB" ? simAB > simAC : simAC > simAB;
    return {
      id: probe.id,
      label: probe.label,
      category: probe.category,
      textA: probe.textA,
      textB: probe.textB,
      textC: probe.textC,
      simAB,
      simAC,
      margin,
      passed,
      note: probe.note,
    };
  });
}

/**
 * Compute Stage 1 (bi-encoder) -> Stage 2 (cross-encoder) rank shifts and Spearman rho.
 */
export function computeRankShifts(shortlist, stage2Results) {
  const k = shortlist.length;
  const byIdx = new Map();
  stage2Results.forEach((res, s2Idx) => {
    byIdx.set(res.idx, {
      stage2Rank: s2Idx + 1,
      logit: res.logit,
      prob: res.prob,
      lexical: res.lexical,
    });
  });

  const rows = shortlist.map((cand, s1Idx) => {
    const s1Rank = s1Idx + 1;
    const s2 = byIdx.get(s1Idx) || {
      stage2Rank: s1Rank,
      logit: 0,
      prob: 0.5,
      lexical: 0,
    };
    const rankDelta = s1Rank - s2.stage2Rank;
    return {
      id: cand.item?.id ?? `C${s1Rank}`,
      title: cand.item?.title ?? `Candidate ${s1Rank}`,
      text: cand.item?.text ?? "",
      relevant: Boolean(cand.item?.relevant),
      stage1Rank: s1Rank,
      stage1Score: cand.score,
      stage2Rank: s2.stage2Rank,
      stage2Logit: s2.logit,
      stage2Prob: s2.prob,
      lexicalOverlap: s2.lexical,
      rankDelta,
    };
  });

  rows.sort((a, b) => a.stage2Rank - b.stage2Rank);

  let sumD2 = 0;
  let maxPromotion = 0;
  let maxDemotion = 0;
  for (const r of rows) {
    const d = r.stage1Rank - r.stage2Rank;
    sumD2 += d * d;
    if (r.rankDelta > maxPromotion) maxPromotion = r.rankDelta;
    if (-r.rankDelta > maxDemotion) maxDemotion = -r.rankDelta;
  }
  const spearman = k > 1 ? 1 - (6 * sumD2) / (k * (k * k - 1)) : 1;
  const top1Changed = rows.length > 0 && rows[0].stage1Rank !== 1;

  return {
    rows,
    spearman,
    top1Changed,
    maxPromotion,
    maxDemotion,
  };
}

/** Rough WordPiece token estimate for UI queue previews prior to worker tokenization. */
export function estimateTokens(text) {
  const clean = String(text ?? "").trim();
  if (!clean) return 0;
  const words = clean.split(/\s+/).filter(Boolean).length;
  return Math.max(1, Math.round(words * 1.32) + 2);
}

/**
 * Ragged-safe RFC 4180 CSV parser supporting quoted fields, doubled quotes (""),
 * CRLF/LF embedded newlines inside quotes, and uneven column counts per row.
 */
export function parseRfc4180Csv(text) {
  const src = String(text ?? "").replace(/^\uFEFF/, "");
  if (!src.trim()) return [];
  const rows = [];
  let row = [];
  let cell = "";
  let inQuotes = false;

  for (let i = 0; i < src.length; i++) {
    const ch = src[i];
    if (inQuotes) {
      if (ch === '"') {
        if (src[i + 1] === '"') {
          cell += '"';
          i += 1;
        } else {
          inQuotes = false;
        }
      } else {
        cell += ch;
      }
      continue;
    }

    if (ch === '"' && cell.length === 0) {
      inQuotes = true;
    } else if (ch === ",") {
      row.push(cell);
      cell = "";
    } else if (ch === "\r" || ch === "\n") {
      if (ch === "\r" && src[i + 1] === "\n") i += 1;
      row.push(cell);
      if (row.some((v) => v.length > 0)) rows.push(row);
      row = [];
      cell = "";
    } else {
      cell += ch;
    }
  }
  if (cell.length > 0 || row.length > 0) {
    row.push(cell);
    if (row.some((v) => v.length > 0)) rows.push(row);
  }
  return rows;
}

/**
 * Parse uploaded .csv (RFC 4180 ragged-safe), .json, .md, or .txt text into normalized document records.
 */
export function parseUploadedDocuments(
  rawText,
  filename = "corpus.txt",
  { splitBlocks = true } = {},
) {
  const ext = String(filename || "").toLowerCase().split(".").pop();
  const clean = String(rawText ?? "").replace(/\r\n?/g, "\n").trim();
  if (!clean) {
    throw new Error(`Uploaded file "${filename}" contains no rows or readable text.`);
  }

  if (ext === "json") {
    let parsed;
    try {
      parsed = JSON.parse(clean);
    } catch {
      throw new Error(`Invalid JSON in "${filename}".`);
    }
    const list = Array.isArray(parsed)
      ? parsed
      : Array.isArray(parsed?.documents)
      ? parsed.documents
      : null;
    if (!list) {
      throw new Error("JSON upload must be an array of strings or { id, title, text } objects.");
    }
    const docs = list
      .map((item, idx) => {
        if (typeof item === "string") {
          const text = item.trim();
          return text ? { id: `DOC-${idx + 1}`, title: `Document ${idx + 1}`, text } : null;
        }
        if (item && typeof item === "object") {
          const text = String(item.text ?? item.content ?? item.body ?? "").trim();
          if (!text) return null;
          return {
            id: String(item.id ?? `DOC-${idx + 1}`),
            title: String(item.title ?? item.name ?? `Document ${idx + 1}`),
            text,
          };
        }
        return null;
      })
      .filter(Boolean);
    if (!docs.length) throw new Error(`No non-empty documents found in "${filename}".`);
    return docs;
  }

  if (ext === "csv") {
    const rows = parseRfc4180Csv(rawText);
    if (rows.length === 0) throw new Error(`CSV "${filename}" has no rows.`);
    const header = rows[0].map((c) => c.trim().toLowerCase());
    const looksLikeHeader = header.some((h) =>
      ["id", "title", "name", "text", "body", "content", "passage", "document"].includes(h)
    );
    const dataRows = looksLikeHeader ? rows.slice(1) : rows;
    if (!dataRows.length) throw new Error(`CSV "${filename}" has a header but zero data rows.`);

    const idIdx = looksLikeHeader ? header.findIndex((h) => h === "id") : -1;
    const titleIdx = looksLikeHeader
      ? header.findIndex((h) => ["title", "name", "subject", "label"].includes(h))
      : -1;
    const textIdx = looksLikeHeader
      ? header.findIndex((h) => ["text", "body", "content", "passage", "document"].includes(h))
      : -1;

    const docs = [];
    dataRows.forEach((cols, rIdx) => {
      const safe = (i) => (i >= 0 && i < cols.length ? String(cols[i]).trim() : "");
      let text = textIdx >= 0 ? safe(textIdx) : "";
      let title = titleIdx >= 0 ? safe(titleIdx) : "";
      if (!text) {
        // Ragged fallback: pick the longest non-id column or join non-empty cells.
        const candidates = cols
          .map((c, idx) => ({ idx, val: String(c).trim() }))
          .filter((x) => x.val && x.idx !== idIdx);
        if (candidates.length) {
          candidates.sort((a, b) => b.val.length - a.val.length);
          text = candidates[0].val;
        }
      }
      if (!text) return;
      if (!title) {
        title = cols.length > 1 && safe(0) && safe(0) !== text ? safe(0) : `Row ${rIdx + 1}`;
      }
      docs.push({
        id: safe(idIdx) || `ROW-${rIdx + 1}`,
        title,
        text,
      });
    });
    if (!docs.length) throw new Error(`No non-empty text cells found in CSV "${filename}".`);
    return docs;
  }

  if (ext === "md" || ext === "markdown") {
    const sections = clean.split(/\n(?=#{1,3}\s+)/).map((s) => s.trim()).filter(Boolean);
    if (sections.length >= 2) {
      return sections.map((sec, idx) => {
        const lines = sec.split("\n");
        const headingMatch = lines[0].match(/^#{1,3}\s+(.+)/);
        const title = headingMatch ? headingMatch[1].trim() : `Section ${idx + 1}`;
        const body = (headingMatch ? lines.slice(1).join("\n") : sec).trim() || title;
        return { id: `SEC-${idx + 1}`, title, text: body };
      });
    }
  }

  const blocks = splitBlocks
    ? clean.split(/\n{2,}|\n(?=\S)/).map((s) => s.trim()).filter(Boolean)
    : [clean];
  return blocks.map((text, idx) => ({
    id: `DOC-${idx + 1}`,
    title: `Passage ${idx + 1}`,
    text,
  }));
}

/**
 * OWASP formula-safe RFC 4180 CSV cell escaping:
 * Neutralize cells matching /^[ \t\r\n]*[=+\-@\t\r]/ (prefix single-quote before RFC 4180 quoting).
 */
export function escapeCsvCell(value) {
  let str = String(value ?? "");
  if (/^[ \t\r\n]*[=+\-@\t\r]/.test(str)) {
    str = `'${str}`;
  }
  if (/[",\r\n]/.test(str)) {
    return `"${str.replace(/"/g, '""')}"`;
  }
  return str;
}

/**
 * Format formula-safe RFC 4180 CSV with CRLF line endings and explicit headers even for 0 rows.
 */
export function formatExportCsv(rows, columns) {
  const cols = Array.isArray(columns) && columns.length ? columns : [];
  const lines = [];
  if (cols.length) {
    lines.push(cols.map((c) => escapeCsvCell(c)).join(","));
  }
  for (const row of rows || []) {
    lines.push(cols.map((c) => escapeCsvCell(row?.[c] ?? "")).join(","));
  }
  return `${lines.join("\r\n")}\r\n`;
}

/** Format structured JSON export grounded in upstreamModel and model-card metadata. */
export function formatExportJson(payload) {
  return JSON.stringify(
    {
      exportedAt: new Date().toISOString(),
      upstreamModel: UPSTREAM_MODEL,
      onnxRepo: ONNX_REPO,
      dtype: WASM_DTYPE,
      pooling: POOLING,
      dim: EMBEDDING_DIM,
      maxContextTokens: MAX_CONTEXT_TOKENS,
      ...payload,
    },
    null,
    2,
  );
}

// ── Curated Multi-Task Presets ────────────────────────────────────────────────

export const OVERVIEW_PRESETS = [
  {
    id: "semantic-similarity",
    label: "Semantic Similarity",
    useQueryPrefix: false,
    query: "A dog is happily chasing a bright red ball across the park lawn.",
    documents: [
      {
        id: "S1",
        title: "Canine playing outside",
        relevant: true,
        text: "On the grassy field, a puppy runs joyfully after a crimson rubber toy.",
      },
      {
        id: "S2",
        title: "Dog sleeping indoors",
        relevant: false,
        text: "A tired hound is curled up fast asleep beside the warm kitchen fireplace.",
      },
      {
        id: "S3",
        title: "Park soccer match",
        relevant: false,
        text: "Two neighborhood teams are kicking a soccer ball across the muddy pitch.",
      },
      {
        id: "S4",
        title: "Database query indexing",
        relevant: false,
        text: "Composite B-tree indexes reduce disk page scans during multi-column range filters.",
      },
    ],
  },
  {
    id: "paraphrase-matching",
    label: "Paraphrase Matching",
    useQueryPrefix: false,
    query: "How can I rotate my expired API secret without breaking production traffic?",
    documents: [
      {
        id: "P1",
        title: "Zero-downtime key rotation",
        relevant: true,
        text:
          "Issue a secondary credentials token first, deploy it across workers, and revoke the old secret afterward.",
      },
      {
        id: "P2",
        title: "API rate limit headers",
        relevant: false,
        text:
          "Every HTTP 429 response includes a Retry-After header specifying how many seconds clients must wait.",
      },
      {
        id: "P3",
        title: "Two-factor recovery codes",
        relevant: false,
        text:
          "Print your ten single-use MFA backup passcodes and store them in an encrypted password vault.",
      },
      {
        id: "P4",
        title: "Credential revocation webhook",
        relevant: false,
        text:
          "Audit logs emit a signed webhook event whenever an administrator deletes an OAuth client.",
      },
    ],
  },
  {
    id: "faq-clustering",
    label: "FAQ Clustering",
    useQueryPrefix: false,
    query: "Invoice PDF export shows last month's billing address instead of the updated VAT ID.",
    documents: [
      {
        id: "F1",
        title: "Regenerate tax receipt",
        relevant: true,
        text:
          "Updated company tax registration numbers apply automatically when you reissue a historical PDF invoice.",
      },
      {
        id: "F2",
        title: "Billing seat proration",
        relevant: false,
        text:
          "Adding mid-cycle editor seats charges a prorated amount on the next monthly billing statement.",
      },
      {
        id: "F3",
        title: "SSO SAML clock skew",
        relevant: false,
        text:
          "SAML assertion validation fails if the identity provider clock drifts by more than 180 seconds.",
      },
      {
        id: "F4",
        title: "Browser OPFS quota",
        relevant: false,
        text:
          "Origin Private File System writes run fastest inside dedicated Web Workers via SyncAccessHandle.",
      },
    ],
  },
  {
    id: "cross-domain-retrieval",
    label: "Cross-Domain Retrieval",
    useQueryPrefix: true,
    query:
      "Why do Matryoshka embeddings keep retrieval accuracy after cutting dimensions from 384 to 128?",
    documents: [
      {
        id: "R1",
        title: "Coarse-to-fine MRL training",
        relevant: true,
        text:
          "Matryoshka Representation Learning optimizes loss across nested prefixes simultaneously so the earliest coordinates encode the strongest semantic signal.",
      },
      {
        id: "R2",
        title: "Cross-encoder attention cost",
        relevant: false,
        text:
          "Cross-encoders concatenate query and passage tokens through full self-attention, trading speed for fine-grained token interaction.",
      },
      {
        id: "R3",
        title: "WebGPU WGSL workgroup memory",
        relevant: false,
        text:
          "Tiled matrix multiplication shaders load sub-blocks into fast shared workgroup memory to cut global DRAM bandwidth.",
      },
      {
        id: "R4",
        title: "SQLite WAL checkpoints",
        relevant: false,
        text:
          "Write-ahead logging lets concurrent readers proceed without blocking a single writer transaction.",
      },
    ],
  },
];

export const BASICS_PRESETS = [
  {
    id: "mrl-multitask-suite",
    label: "Multi-Task MRL & Binary Suite",
    useQueryPrefix: true,
    query:
      "How do browser apps persist large binary model weights offline without blocking the UI thread?",
    relevantIndices: [0, 1],
    documents: [
      {
        id: "D1",
        title: "OPFS SyncAccessHandle in Workers",
        text:
          "Dedicated Web Workers can stream binary model shards directly into the Origin Private File System using SyncAccessHandle with zero main-thread jank.",
      },
      {
        id: "D2",
        title: "Cache Storage + IndexedDB persistence",
        text:
          "Transformers.js stores ONNX weights in Cache Storage so returning visits initialize offline via navigator.storage.persist without re-downloading.",
      },
      {
        id: "D3",
        title: "CSS anchor positioning tooltips",
        text:
          "CSS anchor-name and position-anchor align popovers dynamically against trigger buttons without JavaScript layout reads.",
      },
      {
        id: "D4",
        title: "WebRTC TURN relay fallback",
        text:
          "Symmetric corporate NAT firewalls block direct ICE peer-to-peer UDP packets and require a relay TURN server over TLS.",
      },
      {
        id: "D5",
        title: "Sourdough hydration fermentation",
        text:
          "Higher baker percentage hydration produces an open crumb structure when paired with gentle coil folds during bulk fermentation.",
      },
      {
        id: "D6",
        title: "PostgreSQL vacuum freeze",
        text:
          "Autovacuum marks old tuple transaction IDs as frozen to prevent transaction wraparound outages on high-write tables.",
      },
    ],
  },
  {
    id: "paraphrase-compression",
    label: "Paraphrase & Intent Compression",
    useQueryPrefix: false,
    query: "Our checkout webhook fired twice for the same Stripe payment intent.",
    relevantIndices: [0, 1],
    documents: [
      {
        id: "P1",
        title: "Idempotency key deduplication",
        text:
          "Store each event.id in a unique database constraint so duplicate payment webhook deliveries safely no-op.",
      },
      {
        id: "P2",
        title: "At-least-once webhook retries",
        text:
          "Payment gateways retry webhook POSTs when handlers time out or return 5xx, causing repeated charge notifications unless deduplicated.",
      },
      {
        id: "P3",
        title: "TLS certificate pin rotation",
        text:
          "Always ship backup intermediate SPKI hashes before rotating leaf TLS certificates in mobile clients.",
      },
      {
        id: "P4",
        title: "Kubernetes liveness probe timeout",
        text:
          "Aggressive liveness probe thresholds can restart healthy pods during brief JVM garbage collection pauses.",
      },
      {
        id: "P5",
        title: "AudioWorklet ring buffer",
        text:
          "Lock-free SharedArrayBuffer ring buffers move PCM audio frames between the main thread and real-time AudioWorklet render quantum.",
      },
      {
        id: "P6",
        title: "GraphQL persisted queries",
        text:
          "Sending a SHA-256 query hash instead of the raw AST shrinks mobile upload payloads and blocks arbitrary ad-hoc introspection.",
      },
    ],
  },
];

export const CORPUS_PRESETS = [
  {
    id: "support-kb-dedup",
    label: "Support KB + Near-Duplicates (10 docs)",
    threshold: 0.80,
    query: "How do I reset an expired hardware security key for an admin?",
    documents: [
      {
        id: "KB-01",
        title: "Admin FIDO2 key reset",
        text:
          "Organization owners can revoke a lost or expired FIDO2 hardware security key from Security -> MFA Devices after verifying a recovery code.",
      },
      {
        id: "KB-02",
        title: "Hardware MFA replacement (dup)",
        text:
          "To replace an expired or lost FIDO2 hardware security key for an admin account, open Security -> MFA Devices and authorize with a backup recovery code.",
      },
      {
        id: "KB-03",
        title: "SSO SAML certificate rollover",
        text:
          "Upload your secondary X.509 signing certificate in SSO Settings before the primary IdP cert expires so users experience zero sign-in interruption.",
      },
      {
        id: "KB-04",
        title: "SAML IdP cert rotation (dup)",
        text:
          "Add the new X.509 identity provider signing certificate ahead of expiration in SSO Settings to rotate SAML credentials without downtime.",
      },
      {
        id: "KB-05",
        title: "CSV export formula injection guard",
        text:
          "Every exported spreadsheet cell starting with =, +, -, or @ is prefixed with an apostrophe to neutralize Excel formula execution.",
      },
      {
        id: "KB-06",
        title: "Webhook HMAC signature check",
        text:
          "Verify the X-Signature-256 header using constant-time crypto.timingSafeEqual against the raw HTTP request body before parsing JSON.",
      },
      {
        id: "KB-07",
        title: "Worker OPFS model cache",
        text:
          "Browser AI pipelines store quantized ONNX shards in Cache Storage or OPFS so repeat sessions initialize offline without network transfer.",
      },
      {
        id: "KB-08",
        title: "Seat billing proration rules",
        text:
          "Upgrading workspace seats mid-month bills only for the remaining days of the current invoice cycle.",
      },
      {
        id: "KB-09",
        title: "API token scope narrowing",
        text:
          "Generate read-only personal access tokens scoped to specific repositories rather than granting full organization admin permissions.",
      },
      {
        id: "KB-10",
        title: "Audit log retention window",
        text:
          "Enterprise workspaces retain immutable security audit events for 365 days with streaming export to SIEM buckets.",
      },
    ],
  },
  {
    id: "incident-postmortems",
    label: "Incident Runbooks & Changelogs (8 docs)",
    threshold: 0.78,
    query: "Preventing main-thread UI freezes during client-side vector indexing",
    documents: [
      {
        id: "INC-1",
        title: "Off-main-thread inference workers",
        text:
          "Move ONNX Runtime Web sessions into dedicated module Web Workers and serialize operations through a FIFO promise queue.",
      },
      {
        id: "INC-2",
        title: "Worker FIFO serialization (dup)",
        text:
          "Run all WebAssembly embedding inference inside a module Web Worker with strict FIFO request queuing so interaction latency stays below 50 ms.",
      },
      {
        id: "INC-3",
        title: "Service worker double-cache eviction",
        text:
          "Never store Hugging Face model binaries in a second custom Cache Storage bucket; reuse transformers-cache via caches.match.",
      },
      {
        id: "INC-4",
        title: "DNS TTL propagation delay",
        text:
          "Lower A/AAAA record TTL to 60 seconds at least 24 hours before executing an origin IP cutover.",
      },
      {
        id: "INC-5",
        title: "Connection pool exhaustion",
        text:
          "Set explicit idleTimeoutMillis and statement_timeout on PgBouncer transaction pools to stop hung queries from starving workers.",
      },
      {
        id: "INC-6",
        title: "CSP connect-src allowlist",
        text:
          "Include huggingface.co and cdn-lfs.huggingface.co in Content-Security-Policy connect-src when loading browser ONNX weights.",
      },
      {
        id: "INC-7",
        title: "COOP/COEP SharedArrayBuffer headers",
        text:
          "Cross-Origin-Opener-Policy same-origin and Cross-Origin-Embedder-Policy require-corp unlock multi-threaded WASM SIMD pools.",
      },
      {
        id: "INC-8",
        title: "Graceful 429 exponential backoff",
        text:
          "Respect Retry-After headers and add full jitter to exponential retry delays during upstream CDN bursts.",
      },
    ],
  },
];

export const WILD_CONSTELLATION_CORPUS = {
  id: "four-domain-constellation",
  label: "4-Domain Constellation (16 passages)",
  defaultQuery: "Running quantized neural embeddings offline inside a Web Worker",
  suggestedQueries: [
    "Running quantized neural embeddings offline inside a Web Worker",
    "Preventing SQL injection and formula exploits in CSV exports",
    "Crisp crust steam baking for artisan country sourdough",
    "Exoplanet atmospheric spectroscopy with infrared space telescopes",
  ],
  passages: [
    // Cluster 0: Browser Web AI
    {
      id: "AI-1",
      cluster: "Browser AI",
      text:
        "Quantized int8 ONNX models run inside a Web Worker via WebAssembly without blocking UI responsiveness.",
    },
    {
      id: "AI-2",
      cluster: "Browser AI",
      text:
        "Matryoshka truncation slices 384-d embeddings down to 128-d for compact client-side vector search.",
    },
    {
      id: "AI-3",
      cluster: "Browser AI",
      text: "Cache Storage persists downloaded transformer weights offline across browser reloads.",
    },
    {
      id: "AI-4",
      cluster: "Browser AI",
      text: "WebGPU compute shaders accelerate matrix multiplications for local language models.",
    },
    // Cluster 1: App Security
    {
      id: "SEC-1",
      cluster: "Security",
      text:
        "Prefix spreadsheet cells starting with =, +, -, or @ with a quote to prevent CSV formula injection.",
    },
    {
      id: "SEC-2",
      cluster: "Security",
      text:
        "Parameterized SQL prepared statements separate untrusted user input from query syntax.",
    },
    {
      id: "SEC-3",
      cluster: "Security",
      text:
        "Verify webhook HMAC-SHA256 digests with constant-time comparison before handling events.",
    },
    {
      id: "SEC-4",
      cluster: "Security",
      text:
        "Hardware FIDO2 passkeys bind cryptographic signatures to the exact origin domain to defeat phishing.",
    },
    // Cluster 2: Baking & Culinary
    {
      id: "FOOD-1",
      cluster: "Culinary",
      text:
        "Trap steam inside a preheated Dutch oven for twenty minutes to maximize sourdough oven spring.",
    },
    {
      id: "FOOD-2",
      cluster: "Culinary",
      text:
        "Autolyse flour and water before adding levain and sea salt to strengthen gluten extensibility.",
    },
    {
      id: "FOOD-3",
      cluster: "Culinary",
      text:
        "Cold overnight proofing in a banneton develops complex lactic tang and crisp blistered crust.",
    },
    {
      id: "FOOD-4",
      cluster: "Culinary",
      text:
        "Temper dark chocolate to thirty-one degrees Celsius so cocoa butter crystals snap cleanly.",
    },
    // Cluster 3: Astrophysics
    {
      id: "ASTRO-1",
      cluster: "Astrophysics",
      text:
        "Transit transmission spectroscopy detects water vapor and methane in exoplanet atmospheres.",
    },
    {
      id: "ASTRO-2",
      cluster: "Astrophysics",
      text:
        "Gravitational lensing magnifies distant galaxies sitting behind massive foreground clusters.",
    },
    {
      id: "ASTRO-3",
      cluster: "Astrophysics",
      text: "Neutron star mergers forge heavy r-process elements like gold and platinum.",
    },
    {
      id: "ASTRO-4",
      cluster: "Astrophysics",
      text: "Cryogenic infrared detectors observe redshifted starlight from the cosmic dawn.",
    },
  ],
};

export const ADVERSARIAL_PROBES = [
  {
    id: "paraphrase",
    label: "Paraphrase Stability",
    category: "Invariance",
    expectHigher: "AB",
    textA: "The browser froze because synchronous matrix math ran on the main UI thread.",
    textB: "Executing heavy tensor algebra on the main thread made the web page unresponsive.",
    textC: "Mediterranean olive trees thrive in dry rocky soil with abundant summer sun.",
    note: "Distinct wording, same root cause should strongly outscore unrelated domain.",
  },
  {
    id: "typo-resilience",
    label: "Typo & Noise Resilience",
    category: "Robustness",
    expectHigher: "AB",
    textA: "How do I configure automatic failover for a distributed database cluster?",
    textB: "How do i configre automatc failovr for a distibuted datbase clustr?",
    textC: "How do I adjust sourdough hydration percentage for humid summer kitchens?",
    note:
      "Heavy typos in technical query should stay far closer to clean query than unrelated topic.",
  },
  {
    id: "lexical-trap",
    label: "Lexical Overlap Trap",
    category: "Semantics vs Keywords",
    expectHigher: "AB",
    textA: "How do I clear cached ONNX model files to free browser disk quota?",
    textB: "Evict stored model artifacts from Cache Storage to reclaim device disk space.",
    textC: "Model trains on toy wooden tracks are stored inside clear plastic storage boxes.",
    note:
      "True paraphrase shares few surface words, whereas C hijacks 'model', 'clear', 'stored', 'storage'.",
  },
  {
    id: "entity-swap",
    label: "Entity / Role Swap",
    category: "Subject-Object Binding",
    expectHigher: "AB",
    textA:
      "The security auditor rejected the vendor's SOC 2 report due to missing encryption logs.",
    textB:
      "Because encryption logs were incomplete, the auditor refused to approve the vendor's SOC 2.",
    textC:
      "The vendor rejected the security auditor's report and praised the complete encryption logs.",
    note:
      "Tests whether bag-of-words entity swapping lowers similarity relative to true role-preserving paraphrase.",
  },
  {
    id: "negation-sensitivity",
    label: "Negation Sensitivity",
    category: "Polarity Stress Test",
    expectHigher: "AB",
    textA: "The production deployment was NOT approved and remains blocked pending rollback.",
    textB: "Release authorization was denied; the deployment cannot ship until reverted.",
    textC: "The production deployment was approved and shipped smoothly with zero blockers.",
    note:
      "Classic stress test for 23M encoders: negation ('NOT approved') vs affirmative ('approved') with high word overlap.",
  },
];

export const MULTIMODEL_PRESETS = [
  {
    id: "storage-trap",
    label: "Browser Storage Lexical Trap",
    useQueryPrefix: true,
    query:
      "How do Web Workers write binary model shards synchronously without blocking the UI thread?",
    documents: [
      {
        id: "D1",
        title: "localStorage synchronous warning",
        relevant: false,
        text:
          "Avoid localStorage in Web Workers because localStorage is only exposed on Window and blocks the UI thread synchronously for string keys.",
      },
      {
        id: "D2",
        title: "OPFS SyncAccessHandle in Workers",
        relevant: true,
        text:
          "Inside a dedicated Web Worker, FileSystemFileHandle.createSyncAccessHandle() provides fast synchronous binary read/write access to OPFS files with zero UI thread blocking.",
      },
      {
        id: "D3",
        title: "IndexedDB async transactions",
        relevant: false,
        text:
          "IndexedDB stores structured JavaScript objects asynchronously across tabs without blocking rendering, though large blobs serialize slower than OPFS.",
      },
      {
        id: "D4",
        title: "Cache Storage HTTP responses",
        relevant: false,
        text:
          "Cache Storage persists Request/Response pairs for offline assets and Transformers.js model files across both Window and Worker contexts.",
      },
      {
        id: "D5",
        title: "Service Worker fetch interception",
        relevant: false,
        text:
          "A Service Worker intercepts fetch requests and serves cached app shell files while forwarding model downloads through caches.match.",
      },
      {
        id: "D6",
        title: "SessionStorage tab lifecycle",
        relevant: false,
        text:
          "SessionStorage holds temporary string state scoped to a single browser tab and clears automatically when the tab closes.",
      },
      {
        id: "D7",
        title: "Navigator storage quota API",
        relevant: false,
        text:
          "Call navigator.storage.estimate() to inspect remaining origin quota before caching multi-hundred-megabyte weights.",
      },
      {
        id: "D8",
        title: "BroadcastChannel worker sync",
        relevant: false,
        text:
          "BroadcastChannel lets multiple browser tabs exchange lightweight invalidation notices when cached files change.",
      },
    ],
  },
  {
    id: "auth-negation-trap",
    label: "Negation & Auth Policy Trap",
    useQueryPrefix: true,
    query: "Which authentication flows are forbidden for public single-page browser apps?",
    documents: [
      {
        id: "A1",
        title: "Client secrets recommended? (trap)",
        relevant: false,
        text:
          "Public single-page browser apps must never embed static OAuth client secrets; always use Authorization Code flow with PKCE instead.",
      },
      {
        id: "A2",
        title: "Deprecated Implicit Flow prohibition",
        relevant: true,
        text:
          "OAuth 2.1 explicitly forbids the Implicit grant flow (returning access tokens in URL fragments) and Resource Owner Password Credentials for public browser SPAs.",
      },
      {
        id: "A3",
        title: "PKCE S256 best practice",
        relevant: false,
        text:
          "Single-page apps should generate a fresh cryptographically random code_verifier and S256 code_challenge for every sign-in.",
      },
      {
        id: "A4",
        title: "HttpOnly SameSite cookies",
        relevant: false,
        text:
          "Backend-for-frontend proxies store refresh tokens inside HttpOnly Secure SameSite=Lax cookies unreachable by page scripts.",
      },
      {
        id: "A5",
        title: "WebAuthn passkey assertion",
        relevant: false,
        text:
          "Passkey authentication signs a server challenge with a hardware-bound private key scoped to the exact RP ID.",
      },
      {
        id: "A6",
        title: "CORS preflight headers",
        relevant: false,
        text:
          "Browsers issue an OPTIONS preflight before sending custom Authorization headers across origins.",
      },
    ],
  },
  {
    id: "wasm-threading-trap",
    label: "WASM Threading & Header Trap",
    useQueryPrefix: true,
    query: "Why is SharedArrayBuffer undefined when enabling multi-threaded WebAssembly?",
    documents: [
      {
        id: "W1",
        title: "WASM SIMD feature flag",
        relevant: false,
        text:
          "WebAssembly SIMD accelerates 128-bit vector dot products in browsers without requiring SharedArrayBuffer.",
      },
      {
        id: "W2",
        title: "Missing COOP / COEP cross-origin isolation",
        relevant: true,
        text:
          "SharedArrayBuffer requires crossOriginIsolated === true, which browsers only grant when the document serves Cross-Origin-Opener-Policy: same-origin and Cross-Origin-Embedder-Policy: require-corp.",
      },
      {
        id: "W3",
        title: "Atomics.wait main-thread restriction",
        relevant: false,
        text:
          "Calling Atomics.wait on a SharedArrayBuffer throws a TypeError on the main window thread and is allowed only inside Web Workers.",
      },
      {
        id: "W4",
        title: "WebGPU adapter fallback",
        relevant: false,
        text:
          "When navigator.gpu.requestAdapter() returns null in headless environments, pipelines fall back to CPU WebAssembly.",
      },
      {
        id: "W5",
        title: "ONNX quantized external data",
        relevant: false,
        text:
          "Transformers.js fetches both model_quantized.onnx and its external model_quantized.onnx_data weights sidecar automatically.",
      },
      {
        id: "W6",
        title: "Memory growth in wasm32",
        relevant: false,
        text: "32-bit WebAssembly linear memory addresses at most 4 GB per module instance.",
      },
    ],
  },
];
