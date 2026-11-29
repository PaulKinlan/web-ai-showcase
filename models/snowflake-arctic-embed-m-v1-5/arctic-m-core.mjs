// Pure math, MRL truncation, scalar quantization & storage estimation, MRR@5/nDCG@5 evaluation,
// Kendall's tau & Spearman rho, deterministic 2D PCA, rank-shift metrics, RFC 4180 ragged-safe CSV,
// OWASP formula-safe exports, and curated presets for Snowflake/snowflake-arctic-embed-m-v1.5.
// Browser-free, zero external dependencies — shared by worker.js, arctic-m.js, all 5 routes, and tests.

export const UPSTREAM_MODEL = "Snowflake/snowflake-arctic-embed-m-v1.5";
export const ONNX_REPO = "Snowflake/snowflake-arctic-embed-m-v1.5";
export const ONNX_FILE = "onnx/model_quantized.onnx";
export const TASK = "feature-extraction";
export const HF_PIPELINE_TAG = "sentence-similarity";
export const LICENSE = "apache-2.0";
export const LICENSE_SPDX = "Apache-2.0";
export const ARCHITECTURE = "BertModel (12 layers, 12 heads, 768 hidden, 30,522 vocab)";
export const POOLING = "cls";
export const EMBEDDING_DIM = 768;
export const MRL_DIM = 256;
export const MRL_DIMS = [768, 512, 256, 128];
export const MAX_CONTEXT_TOKENS = 512;
export const VOCAB_SIZE = 30522;
export const NUM_LAYERS = 12;
export const NUM_HEADS = 12;
export const PARAM_COUNT_M = 109;
export const WASM_DTYPE = "q8";
export const WASM_BYTES = 110_145_162;
export const WASM_SIZE_MB = 110.15;
export const QUERY_PREFIX = "Represent this sentence for searching relevant passages: ";
export const CLS_TOKEN_ID = 101;
export const SEP_TOKEN_ID = 102;
export const INT8_RANGE_ABS = 0.3;
export const INT4_RANGE_ABS = 0.18;
export const MTEB_RETRIEVAL_768 = 55.14;
export const MTEB_RETRIEVAL_256_INT8 = 54.2;
export const MTEB_RETRIEVAL_256_INT4 = 53.7;

// Stage 2 Multi-Model partner: MS MARCO MiniLM-L-12-v2 Cross-Encoder (34.20 MB q8 WASM).
export const RERANKER_UPSTREAM = "cross-encoder/ms-marco-MiniLM-L-12-v2";
export const RERANKER_MODEL = "Xenova/ms-marco-MiniLM-L-12-v2";
export const RERANKER_DTYPE = "q8";
export const RERANKER_SIZE_MB = 34.2;
export const RERANKER_LICENSE = "apache-2.0";
export const COMBINED_PIPELINE_MB = 144.35;

/** Format a query with Snowflake's official asymmetric retrieval query prefix when enabled. */
export function formatQuery(query, usePrefix = true) {
  const clean = String(query ?? "").trim();
  if (!clean) return "";
  if (!usePrefix) return clean;
  if (clean.startsWith(QUERY_PREFIX)) return clean;
  return `${QUERY_PREFIX}${clean}`;
}

/** Count NaN or non-finite values in a flat numeric array or array of vectors. */
export function countNonFinite(values) {
  let bad = 0;
  if (!values) return 0;
  for (let i = 0; i < values.length; i++) {
    const item = values[i];
    if (Array.isArray(item) || ArrayBuffer.isView(item)) {
      for (let j = 0; j < item.length; j++) {
        if (!Number.isFinite(item[j])) bad += 1;
      }
    } else if (!Number.isFinite(item)) {
      bad += 1;
    }
  }
  return bad;
}

/** Euclidean L2 norm of a numeric vector. */
export function l2Norm(vec) {
  let sum = 0;
  if (!vec) return 0;
  for (let i = 0; i < vec.length; i++) {
    const v = Number(vec[i]);
    if (Number.isFinite(v)) sum += v * v;
  }
  return Math.sqrt(sum);
}

/** Return an L2-normalized Float32Array copy plus original norm; zero vectors stay zero without NaN. */
export function l2Normalize(vec) {
  const n = vec?.length || 0;
  const out = new Float32Array(n);
  const norm = l2Norm(vec);
  if (!(norm > 0) || !Number.isFinite(norm)) {
    return { vector: out, norm: 0 };
  }
  for (let i = 0; i < n; i++) {
    const v = Number(vec[i]);
    out[i] = Number.isFinite(v) ? v / norm : 0;
  }
  return { vector: out, norm };
}

/**
 * Matryoshka Representation Learning (MRL) truncation:
 * slice the first `targetDim` coordinates (e.g. 768 -> 256) and L2-renormalize to unit length.
 */
export function truncateMrl(vec, targetDim) {
  const n = vec?.length || 0;
  const d = Math.max(1, Math.min(n, Math.floor(Number(targetDim) || n)));
  const sliced = new Float32Array(d);
  for (let i = 0; i < d; i++) {
    const v = Number(vec[i]);
    sliced[i] = Number.isFinite(v) ? v : 0;
  }
  return l2Normalize(sliced).vector;
}

/** Cosine similarity between two equal-length vectors (safe for unnormalized or zero vectors). */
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
  if (!(denom > 0) || !Number.isFinite(denom)) return 0;
  return Math.max(-1, Math.min(1, dot / denom));
}

/** Summary diagnostics for a single embedding vector with 16-bin histogram. */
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
      histogram: bins,
      histRange: 0.2,
      topDims: [],
    };
  }
  let min = Infinity;
  let max = -Infinity;
  let sum = 0;
  let sq = 0;
  let nearZero = 0;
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
    indexed.push({ index: i, value: raw, abs: Math.abs(raw) });
  }
  const valid = Math.max(1, n - nanCount);
  const mean = sum / valid;
  const variance = Math.max(0, sq / valid - mean * mean);
  const absMax = Math.max(
    0.15,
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
    histogram: bins,
    histRange: absMax,
    topDims: indexed.slice(0, topN),
  };
}

/** Rank candidate passages against a query vector, optionally applying MRL truncation to `dim`. */
export function rankByQuery(queryVec, passageVecs, passages = [], { dim = null } = {}) {
  const activeDim = dim && dim < (queryVec?.length || 0) ? dim : null;
  const qVec = activeDim ? truncateMrl(queryVec, activeDim) : queryVec;
  const scored = (passageVecs || []).map((vec, index) => {
    const dVec = activeDim ? truncateMrl(vec, activeDim) : vec;
    return {
      index,
      score: cosineSimilarity(qVec, dVec),
      item: (passages && passages[index]) ?? { text: "" },
    };
  });
  scored.sort((a, b) => (b.score - a.score) || (a.index - b.index));
  return scored.map((row, idx) => ({ ...row, rank: idx + 1 }));
}

/** Compute positive-vs-negative retrieval margin and Top-1 hit from ranked results. */
export function computeRetrievalMargin(ranked, relevantIndices = [0]) {
  if (!ranked || ranked.length === 0) {
    return {
      bestPos: 0,
      meanRel: 0,
      meanNonRel: 0,
      margin: 0,
      top1Relevant: false,
      targetRank: 0,
      top1Score: 0,
    };
  }
  const relSet = new Set(relevantIndices);
  let relSum = 0;
  let relCount = 0;
  let nonRelSum = 0;
  let nonRelCount = 0;
  let bestPos = -Infinity;
  let targetRank = ranked.length;

  for (const r of ranked) {
    if (relSet.has(r.index)) {
      relSum += r.score;
      relCount += 1;
      if (r.score > bestPos) bestPos = r.score;
      if (r.rank < targetRank) targetRank = r.rank;
    } else {
      nonRelSum += r.score;
      nonRelCount += 1;
    }
  }
  const meanRel = relCount > 0 ? relSum / relCount : 0;
  const meanNonRel = nonRelCount > 0 ? nonRelSum / nonRelCount : 0;
  return {
    bestPos: Number.isFinite(bestPos) ? bestPos : 0,
    meanRel,
    meanNonRel,
    margin: relCount > 0 && nonRelCount > 0 ? meanRel - meanNonRel : 0,
    top1Relevant: relSet.has(ranked[0].index),
    targetRank,
    top1Score: ranked[0].score,
  };
}

/** Compute Spearman rank correlation rho between two equal-length rankings (keyed by item index). */
export function spearmanBetweenRankings(baseRanked, testRanked) {
  const n = Math.min(baseRanked?.length || 0, testRanked?.length || 0);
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

/** Compute Kendall's tau-a rank correlation between two equal-length rankings (keyed by item index). */
export function kendallTauBetweenRankings(baseRanked, testRanked) {
  const n = Math.min(baseRanked?.length || 0, testRanked?.length || 0);
  if (n <= 1) return 1;
  const basePos = new Map();
  const testPos = new Map();
  baseRanked.forEach((r) => basePos.set(r.index, r.rank));
  testRanked.forEach((r) => testPos.set(r.index, r.rank));
  const indices = [...basePos.keys()];
  let concordant = 0;
  let discordant = 0;
  for (let i = 0; i < indices.length; i++) {
    for (let j = i + 1; j < indices.length; j++) {
      const a = indices[i];
      const b = indices[j];
      const da = (basePos.get(a) ?? 0) - (basePos.get(b) ?? 0);
      const db = (testPos.get(a) ?? 0) - (testPos.get(b) ?? 0);
      if (da * db > 0) concordant += 1;
      else if (da * db < 0) discordant += 1;
    }
  }
  const totalPairs = (n * (n - 1)) / 2;
  return totalPairs > 0 ? (concordant - discordant) / totalPairs : 1;
}

/**
 * Uniform scalar quantization simulation (int8 over [-0.3, +0.3], int4 over [-0.18, +0.18])
 * matching Snowflake/snowflake-arctic-embed-m-v1.5 model card calibration ranges.
 */
export function quantizeScalar(vec, bits = 8, rangeAbs = null) {
  const safeBits = bits === 4 ? 4 : 8;
  const scale = Number(rangeAbs) || (safeBits === 4 ? INT4_RANGE_ABS : INT8_RANGE_ABS);
  const maxQ = safeBits === 4 ? 7 : 127;
  const out = new Float32Array(vec.length);
  for (let i = 0; i < vec.length; i++) {
    const v = Number(vec[i]) || 0;
    const clamped = Math.max(-scale, Math.min(scale, v));
    const q = Math.max(-maxQ, Math.min(maxQ, Math.round((clamped / scale) * maxQ)));
    out[i] = (q / maxQ) * scale;
  }
  return out;
}

/**
 * Evaluate live Matryoshka truncation (768d -> 512d -> 256d -> 128d) plus 256d scalar int8 & int4
 * storage compression without re-running the model. Measures Kendall's tau, Spearman rho,
 * Top-1 hit, pos-vs-neg margin, and bytes/vector vs 768-d float32 (3,072 bytes).
 */
export function computeMrlRetentionCurve(
  queryVec,
  docVecs,
  relevantIndices = [0],
  dims = MRL_DIMS,
) {
  const fullDim = queryVec?.length || EMBEDDING_DIM;
  const baselineBytes = fullDim * 4;
  const baseRanked = rankByQuery(queryVec, docVecs);
  const rows = [];

  for (const rawDim of dims) {
    const dim = Math.min(fullDim, rawDim);
    const ranked = rankByQuery(queryVec, docVecs, null, { dim });
    const stats = computeRetrievalMargin(ranked, relevantIndices);
    const bytesPerVec = dim * 4;
    rows.push({
      id: `mrl-${dim}`,
      label: `${dim}-d fp32`,
      kind: "mrl",
      dim,
      precision: "fp32",
      bytesPerVec,
      compressionRatio: baselineBytes / bytesPerVec,
      topHit: stats.top1Relevant,
      targetRank: stats.targetRank,
      margin: stats.margin,
      meanRel: stats.meanRel,
      meanNonRel: stats.meanNonRel,
      rankSpearman: spearmanBetweenRankings(baseRanked, ranked),
      kendallTau: kendallTauBetweenRankings(baseRanked, ranked),
      ranked,
    });
  }

  const mrl256 = Math.min(fullDim, MRL_DIM);
  const q256 = truncateMrl(queryVec, mrl256);
  const d256 = docVecs.map((v) => truncateMrl(v, mrl256));

  const qInt8 = quantizeScalar(q256, 8, INT8_RANGE_ABS);
  const dInt8 = d256.map((v) => quantizeScalar(v, 8, INT8_RANGE_ABS));
  const int8Ranked = rankByQuery(qInt8, dInt8);
  const int8Stats = computeRetrievalMargin(int8Ranked, relevantIndices);
  rows.push({
    id: "mrl-256-int8",
    label: `${mrl256}-d int8`,
    kind: "int8",
    dim: mrl256,
    precision: "int8",
    bytesPerVec: mrl256,
    compressionRatio: baselineBytes / mrl256,
    topHit: int8Stats.top1Relevant,
    targetRank: int8Stats.targetRank,
    margin: int8Stats.margin,
    meanRel: int8Stats.meanRel,
    meanNonRel: int8Stats.meanNonRel,
    rankSpearman: spearmanBetweenRankings(baseRanked, int8Ranked),
    kendallTau: kendallTauBetweenRankings(baseRanked, int8Ranked),
    ranked: int8Ranked,
  });

  const qInt4 = quantizeScalar(q256, 4, INT4_RANGE_ABS);
  const dInt4 = d256.map((v) => quantizeScalar(v, 4, INT4_RANGE_ABS));
  const int4Ranked = rankByQuery(qInt4, dInt4);
  const int4Stats = computeRetrievalMargin(int4Ranked, relevantIndices);
  const int4Bytes = Math.ceil(mrl256 / 2);
  rows.push({
    id: "mrl-256-int4",
    label: `${mrl256}-d int4`,
    kind: "int4",
    dim: mrl256,
    precision: "int4",
    bytesPerVec: int4Bytes,
    compressionRatio: baselineBytes / int4Bytes,
    topHit: int4Stats.top1Relevant,
    targetRank: int4Stats.targetRank,
    margin: int4Stats.margin,
    meanRel: int4Stats.meanRel,
    meanNonRel: int4Stats.meanNonRel,
    rankSpearman: spearmanBetweenRankings(baseRanked, int4Ranked),
    kendallTau: kendallTauBetweenRankings(baseRanked, int4Ranked),
    ranked: int4Ranked,
  });

  return rows;
}

/** Estimate storage footprint for N vectors across FP32 / INT8 / INT4 and MRL dimensions. */
export function estimateMrlStorage(numDocs = 100000) {
  const count = Math.max(1, Math.floor(Number(numDocs) || 1));
  const baselineBytes = count * 768 * 4;
  const specs = [
    {
      id: "768-fp32",
      label: "768-d FP32 (baseline)",
      dim: 768,
      precision: "fp32",
      bytesPerVec: 3072,
    },
    { id: "768-int8", label: "768-d INT8", dim: 768, precision: "int8", bytesPerVec: 768 },
    { id: "256-fp32", label: "256-d MRL FP32", dim: 256, precision: "fp32", bytesPerVec: 1024 },
    { id: "256-int8", label: "256-d MRL INT8", dim: 256, precision: "int8", bytesPerVec: 256 },
    { id: "256-int4", label: "256-d MRL INT4", dim: 256, precision: "int4", bytesPerVec: 128 },
  ];
  return specs.map((s) => {
    const totalBytes = count * s.bytesPerVec;
    return {
      ...s,
      numDocs: count,
      totalBytes,
      totalMB: totalBytes / 1e6,
      savingsPct: ((baselineBytes - totalBytes) / baselineBytes) * 100,
      ratio: baselineBytes / totalBytes,
    };
  });
}

/** Compute Reciprocal Rank@K (1/rank of first relevant hit inside top-K, else 0). */
export function computeMrrAtK(ranked, relevantIds, k = 5) {
  const relSet = relevantIds instanceof Set ? relevantIds : new Set(relevantIds || []);
  const limit = Math.min(k, ranked?.length || 0);
  for (let i = 0; i < limit; i++) {
    const id = ranked[i].item?.id;
    if (relSet.has(id)) return 1 / (i + 1);
  }
  return 0;
}

/** Compute binary-relevance Normalized Discounted Cumulative Gain@K. */
export function computeNdcgAtK(ranked, relevantIds, k = 5) {
  const relSet = relevantIds instanceof Set ? relevantIds : new Set(relevantIds || []);
  const limit = Math.min(k, ranked?.length || 0);
  if (limit === 0 || relSet.size === 0) return 0;

  let dcg = 0;
  for (let i = 0; i < limit; i++) {
    const id = ranked[i].item?.id;
    if (relSet.has(id)) {
      dcg += 1 / Math.log2(i + 2);
    }
  }
  const idealHits = Math.min(limit, relSet.size);
  let idcg = 0;
  for (let i = 0; i < idealHits; i++) {
    idcg += 1 / Math.log2(i + 2);
  }
  return idcg > 0 ? dcg / idcg : 0;
}

/** Evaluate a batch of benchmark queries over embedded docs at a chosen MRL dimension. */
export function evaluateBatchQueries(queries, queryVecs, docVecs, docs, { dim = 768, k = 5 } = {}) {
  const rows = [];
  let sumMrr = 0;
  let sumNdcg = 0;
  let top1Hits = 0;

  for (let i = 0; i < queries.length; i++) {
    const q = queries[i];
    const qVec = queryVecs[i];
    const ranked = rankByQuery(qVec, docVecs, docs, { dim });
    const relSet = new Set(q.relevantIds || []);
    const mrr = computeMrrAtK(ranked, relSet, k);
    const ndcg = computeNdcgAtK(ranked, relSet, k);
    const top1Hit = ranked.length > 0 && relSet.has(ranked[0].item?.id);
    sumMrr += mrr;
    sumNdcg += ndcg;
    if (top1Hit) top1Hits += 1;
    rows.push({
      queryId: q.id,
      query: q.query,
      expectedIds: q.relevantIds,
      top1Id: ranked[0]?.item?.id ?? "–",
      top1Title: ranked[0]?.item?.title ?? "–",
      top1Score: ranked[0]?.score ?? 0,
      top1Hit,
      mrr,
      ndcg,
      ranked,
    });
  }
  const n = Math.max(1, rows.length);
  return {
    dim,
    k,
    count: rows.length,
    meanMrr: sumMrr / n,
    meanNdcg: sumNdcg / n,
    top1Recall: top1Hits / n,
    rows,
  };
}

/**
 * Deterministic 2D PCA via centered covariance power iteration + deflation.
 * Returns orthonormal principal axes, 2D coordinates, and variance explained.
 */
export function fitPca2D(vectors) {
  const n = vectors?.length || 0;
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
 * Compute Stage 1 (Arctic M v1.5 bi-encoder) -> Stage 2 (MS MARCO MiniLM-L-12-v2 cross-encoder)
 * rank shifts and Spearman rho. Sorts Stage 2 results by descending logit (since ms-marco-minilm-l12
 * returns results in input index order).
 */
export function computeRankShifts(shortlist, stage2Results) {
  const k = shortlist.length;
  const sortedS2 = [...(stage2Results || [])].sort(
    (a, b) => (b.logit - a.logit) || (a.idx - b.idx),
  );
  const byIdx = new Map();
  sortedS2.forEach((res, s2Idx) => {
    byIdx.set(res.idx, {
      stage2Rank: s2Idx + 1,
      logit: res.logit,
      prob: res.prob,
      lexical: res.lexical ?? 0,
      keptTokens: res.keptTokens ?? 0,
      truncated: Boolean(res.truncated),
    });
  });

  const rows = shortlist.map((cand, s1Idx) => {
    const s1Rank = s1Idx + 1;
    const s2 = byIdx.get(s1Idx) || {
      stage2Rank: s1Rank,
      logit: 0,
      prob: 0.5,
      lexical: 0,
      keptTokens: 0,
      truncated: false,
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
      keptTokens: s2.keptTokens,
      truncated: s2.truncated,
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

/** Rough WordPiece token estimate for UI previews prior to worker tokenization. */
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
 * Parse uploaded .csv (RFC 4180 ragged-safe, auto-detecting passage/text/body/content/document),
 * .json, .md, or .txt text into normalized document records.
 */
export function parseUploadedDocuments(
  rawText,
  filename = "corpus.txt",
  { splitBlocks = true, maxItems = 80 } = {},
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
      : Array.isArray(parsed?.passages)
      ? parsed.passages
      : null;
    if (!list) {
      throw new Error(
        "JSON upload must be an array of strings or { id, title, passage|text } objects.",
      );
    }
    const docs = list
      .map((item, idx) => {
        if (typeof item === "string") {
          const text = item.trim();
          return text ? { id: `DOC-${idx + 1}`, title: `Document ${idx + 1}`, text } : null;
        }
        if (item && typeof item === "object") {
          const text = String(item.passage ?? item.text ?? item.content ?? item.body ?? "").trim();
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
    return docs.slice(0, maxItems);
  }

  if (ext === "csv") {
    const rows = parseRfc4180Csv(rawText);
    if (rows.length === 0) throw new Error(`CSV "${filename}" has no rows.`);
    const header = rows[0].map((c) => c.trim().toLowerCase());
    const looksLikeHeader = header.some((h) =>
      [
        "id",
        "title",
        "name",
        "passage",
        "text",
        "body",
        "content",
        "document",
        "snippet",
      ].includes(h)
    );
    const dataRows = looksLikeHeader ? rows.slice(1) : rows;
    if (!dataRows.length) throw new Error(`CSV "${filename}" has a header but zero data rows.`);

    const idIdx = looksLikeHeader ? header.findIndex((h) => h === "id") : -1;
    const titleIdx = looksLikeHeader
      ? header.findIndex((h) => ["title", "name", "subject", "label"].includes(h))
      : -1;
    const textIdx = looksLikeHeader
      ? header.findIndex((h) =>
        ["passage", "text", "body", "content", "document", "snippet"].includes(h)
      )
      : -1;

    const docs = [];
    dataRows.forEach((cols, rIdx) => {
      const safe = (i) => (i >= 0 && i < cols.length ? String(cols[i]).trim() : "");
      let text = textIdx >= 0 ? safe(textIdx) : "";
      let title = titleIdx >= 0 ? safe(titleIdx) : "";
      if (!text) {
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
    return docs.slice(0, maxItems);
  }

  if (ext === "md" || ext === "markdown") {
    const sections = clean.split(/\n(?=#{1,3}\s+)/).map((s) => s.trim()).filter(Boolean);
    if (sections.length >= 2) {
      return sections.slice(0, maxItems).map((sec, idx) => {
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
  return blocks.slice(0, maxItems).map((text, idx) => ({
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
      mrlDim: MRL_DIM,
      maxContextTokens: MAX_CONTEXT_TOKENS,
      ...payload,
    },
    null,
    2,
  );
}

// ── Curated Domain Presets ────────────────────────────────────────────────────

export const OVERVIEW_PRESETS = [
  {
    id: "engineering-docs",
    label: "Engineering Docs",
    query:
      "How do I persist large ONNX weights locally in the browser without hitting IndexedDB quota limits?",
    passages: [
      {
        id: "ENG-1",
        title: "OPFS SyncAccessHandle Streaming",
        relevant: true,
        text:
          "Use the Origin Private File System inside a dedicated Web Worker with createSyncAccessHandle() to stream multi-hundred-megabyte model shards directly to disk with minimal RAM overhead.",
      },
      {
        id: "ENG-2",
        title: "SharedArrayBuffer COOP/COEP Headers",
        relevant: false,
        text:
          "Threaded WebAssembly execution requires Cross-Origin-Opener-Policy: same-origin and Cross-Origin-Embedder-Policy: require-corp HTTP response headers.",
      },
      {
        id: "ENG-3",
        title: "Matryoshka 256-d Truncation",
        relevant: false,
        text:
          "Slicing a 768-dimensional Arctic Embed vector to its first 256 coordinates and re-normalizing preserves 99% of retrieval quality at one-third the vector index footprint.",
      },
      {
        id: "ENG-4",
        title: "HTTP/2 Connection Coalescing",
        relevant: false,
        text:
          "Browsers reuse a single TLS socket across hostnames that share a SAN certificate and resolve to the same authoritative DNS IP.",
      },
      {
        id: "ENG-5",
        title: "WebGPU Compute Shader Workgroups",
        relevant: false,
        text:
          "Tune @workgroup_size(64, 1, 1) and shared tile memory so matrix multiplication saturates GPU execution units without bank conflicts.",
      },
    ],
  },
  {
    id: "financial-disclosures",
    label: "Financial Disclosures",
    query:
      "When does a multi-year enterprise SaaS contract recognize implementation fees as revenue?",
    passages: [
      {
        id: "FIN-1",
        title: "ASC 606 Performance Obligation Timing",
        relevant: true,
        text:
          "Under ASC 606, non-distinct onboarding and setup fees that do not transfer a separate service are deferred and amortized ratably over the expected customer subscription period.",
      },
      {
        id: "FIN-2",
        title: "Foreign Exchange Cash-Flow Hedge",
        relevant: false,
        text:
          "Unrealized gains and losses on designated EUR/USD forward contracts are recorded in other comprehensive income until the hedged forecasted transaction settles.",
      },
      {
        id: "FIN-3",
        title: "Operating Lease Right-of-Use Asset",
        relevant: false,
        text:
          "ASC 842 requires lessees to recognize a lease liability equal to the present value of future minimum payments alongside a corresponding right-of-use asset.",
      },
      {
        id: "FIN-4",
        title: "Inventory LIFO Reserve Adjustment",
        relevant: false,
        text:
          "Rising raw semiconductor wafer costs increased the year-end LIFO reserve valuation adjustment by $4.2 million compared with FIFO cost accounting.",
      },
      {
        id: "FIN-5",
        title: "Share-Based RSU Vesting Expense",
        relevant: false,
        text:
          "Restricted stock units vest over four years with a one-year cliff and are expensed straight-line based on grant-date fair value.",
      },
    ],
  },
  {
    id: "incident-runbooks",
    label: "Incident Runbooks",
    query: "API pods are returning 503 timeouts while database CPU stays below 15%.",
    passages: [
      {
        id: "OPS-1",
        title: "Connection Pool Exhaustion Triage",
        relevant: true,
        text:
          "When upstream pods stall on 503 errors with idle Postgres CPU, inspect pg_stat_activity for idle-in-transaction locks and verify PgBouncer max_client_conn saturation.",
      },
      {
        id: "OPS-2",
        title: "TLS Certificate Chain Expiry",
        relevant: false,
        text:
          "Verify intermediate CA renewal in cert-manager when external webhook clients fail handshakes with x509 certificate has expired alerts.",
      },
      {
        id: "OPS-3",
        title: "Kafka Consumer Group Rebalance",
        relevant: false,
        text:
          "Increase max.poll.interval.ms if batch consumers pause longer than 300 seconds during cold cache hydration and trigger repeated partition reassignments.",
      },
      {
        id: "OPS-4",
        title: "DNS Negative Cache TTL Spike",
        relevant: false,
        text:
          "Flush CoreDNS ndots cache entries after promoting a blue-green regional load balancer to clear stale NXDOMAIN responses.",
      },
      {
        id: "OPS-5",
        title: "EBS Volume Burst Balance Depletion",
        relevant: false,
        text:
          "Migrate gp2 volumes above 1 TB to gp3 provisioned IOPS when sustained random writes exhaust burst credit balances.",
      },
    ],
  },
  {
    id: "clinical-guidelines",
    label: "Clinical Guidelines",
    query:
      "First-line antihypertensive choice to avoid in a patient with bilateral renal artery stenosis",
    passages: [
      {
        id: "MED-1",
        title: "ACE Inhibitor & ARB Contraindication",
        relevant: true,
        text:
          "ACE inhibitors and angiotensin receptor blockers are contraindicated in bilateral renal artery stenosis because efferent arteriolar dilation precipitates acute GFR decline.",
      },
      {
        id: "MED-2",
        title: "HbA1c Glycemic Monitoring Cadence",
        relevant: false,
        text:
          "Repeat glycated hemoglobin testing every three months in patients whose insulin regimen changed or who have not yet achieved target glycemic control.",
      },
      {
        id: "MED-3",
        title: "Community-Acquired Pneumonia Empirical Therapy",
        relevant: false,
        text:
          "Outpatient adults without comorbidities typically receive amoxicillin or doxycycline unless local macrolide resistance falls below 25 percent.",
      },
      {
        id: "MED-4",
        title: "Sepsis Initial Crystalloid Resuscitation",
        relevant: false,
        text:
          "Administer at least 30 mL/kg of balanced intravenous crystalloid within three hours for sepsis-induced hypoperfusion with elevated serum lactate.",
      },
      {
        id: "MED-5",
        title: "Statin Primary Prevention Threshold",
        relevant: false,
        text:
          "Initiate moderate-intensity statin therapy for adults aged 40 to 75 with LDL-C >= 70 mg/dL and an estimated 10-year ASCVD risk of 7.5% or greater.",
      },
    ],
  },
];

export const BASICS_PRESETS = [
  {
    id: "mrl-cloud-retrieval",
    label: "Cloud Architecture MRL",
    query: "How can vector databases cut RAM usage by 3x without hurting retrieval precision?",
    passages: [
      "Matryoshka Representation Learning (MRL) concentrates coarse semantic signal into the first 256 coordinates so slicing 768-d vectors to 256-d retains 99% accuracy at 3x lower memory.",
      "Uniform int8 scalar quantization calibrated to [-0.3, +0.3] paired with 256-d MRL shrinks each Arctic Embed M v1.5 vector from 3,072 bytes to 256 bytes.",
      "Hierarchical Navigable Small World (HNSW) graphs store outgoing neighbor pointers per layer to keep approximate nearest-neighbor query latency logarithmic.",
      "PostgreSQL B-tree indexes accelerate exact equality and range predicates over scalar columns such as tenant_id and created_at timestamps.",
      "Kubernetes Horizontal Pod Autoscaler scales stateless API replicas based on p95 CPU utilization or custom Prometheus request-queue metrics.",
      "TLS 1.3 eliminates one round-trip during session establishment compared with TLS 1.2 by combining key share negotiation into the ClientHello.",
    ],
  },
  {
    id: "mrl-biomedical",
    label: "Biomedical Retrieval",
    query:
      "Which cellular mechanism allows mRNA vaccines to trigger adaptive immunity without entering the nucleus?",
    passages: [
      "Lipid nanoparticles deliver synthetic mRNA into the cytoplasm where host ribosomes translate spike antigen proteins directly without nuclear integration.",
      "Antigen-presenting dendritic cells display translated peptide fragments on MHC class I and II molecules to prime cytotoxic T cells and helper B cells.",
      "CRISPR-Cas9 ribonucleoproteins require nuclear localization signals to reach chromosomal DNA and induce targeted double-strand breaks.",
      "Mitochondrial ATP synthase couples the inner-membrane proton gradient to phosphorylation of ADP during oxidative respiration.",
      "Monoclonal antibodies neutralize circulating viral particles by binding conformational epitopes on surface glycoproteins.",
      "Hemoglobin oxygen dissociation curves shift rightward under elevated partial pressure of carbon dioxide and lower blood pH.",
    ],
  },
  {
    id: "mrl-minimal-pair",
    label: "Minimal 3-Passage Check",
    query: "Why is CLS pooling required instead of mean pooling for Snowflake Arctic Embed?",
    passages: [
      "Snowflake Arctic Embed M v1.5 extracts the hidden state at the leading [CLS] token (ID 101) and applies L2 normalization during contrastive training.",
      "Averaging all sequence tokens via mean pooling dilutes the specialized [CLS] representation that Arctic Embed's contrastive loss optimized.",
      "WordPiece tokenization splits rare words into subword pieces prefixed by double hashes before feeding integer token IDs to the transformer.",
    ],
  },
];

export const PRACTICAL_PRESETS = [
  {
    id: "enterprise-platform-kb",
    label: "Enterprise Platform KB (10 docs · 4 queries)",
    documents: [
      {
        id: "KB-01",
        title: "Zero-Downtime Postgres Migration",
        text:
          "Use expand-and-contract dual writes with nullable backfill columns before dropping legacy schema fields in zero-downtime PostgreSQL migrations.",
      },
      {
        id: "KB-02",
        title: "PgBouncer Pool Saturation Alert",
        text:
          "503 timeouts with idle database CPU indicate PgBouncer max_client_conn saturation or long-lived idle-in-transaction sessions holding connections.",
      },
      {
        id: "KB-03",
        title: "OPFS SyncAccessHandle Cache",
        text:
          "Web Workers persist large ONNX weights cleanly using Origin Private File System SyncAccessHandle rather than blocking IndexedDB structured cloning.",
      },
      {
        id: "KB-04",
        title: "Matryoshka 256-d Vector Index",
        text:
          "Truncating 768-d Snowflake Arctic embeddings to 256-d int8 reduces vector index RAM from 3,072 bytes to 256 bytes per passage with minimal NDCG@10 loss.",
      },
      {
        id: "KB-05",
        title: "SAML Assertion Clock Skew",
        text:
          "Enterprise SSO logins fail with InvalidAssertion when the identity provider NTP clock drifts more than 180 seconds from service provider UTC time.",
      },
      {
        id: "KB-06",
        title: "Kafka Consumer Rebalance Storm",
        text:
          "Raising max.poll.interval.ms and enabling CooperativeStickyAssignor prevents repetitive consumer group rebalances during slow batch processing.",
      },
      {
        id: "KB-07",
        title: "CSP Script Nonce Enforcement",
        text:
          "Strict Content-Security-Policy headers block inline script execution unless each script tag carries a per-response cryptographic nonce.",
      },
      {
        id: "KB-08",
        title: "Redis Eviction Policy volatile-lru",
        text:
          "Setting maxmemory-policy to volatile-lru prevents Redis from evicting persistent session keys that lack an expiration TTL.",
      },
      {
        id: "KB-09",
        title: "HTTP 429 Exponential Backoff",
        text:
          "SDK clients encountering HTTP 429 rate limits should honor the Retry-After header and add full jitter to exponential backoff intervals.",
      },
      {
        id: "KB-10",
        title: "Prometheus Histogram Quantiles",
        text:
          "Compute p99 latency across pod replicas with histogram_quantile(0.99, sum by (le) (rate(http_request_duration_seconds_bucket[5m]))) instead of averaging precomputed percentiles.",
      },
    ],
    queries: [
      {
        id: "Q1",
        query: "How to shrink Arctic Embed vector storage 12x with Matryoshka and int8?",
        relevantIds: ["KB-04"],
      },
      {
        id: "Q2",
        query: "Why are API requests returning 503 while Postgres CPU is nearly zero?",
        relevantIds: ["KB-02"],
      },
      {
        id: "Q3",
        query: "How do I aggregate p99 request latency accurately across Kubernetes pods?",
        relevantIds: ["KB-10"],
      },
      {
        id: "Q4",
        query: "How to alter database tables in production without locking writes?",
        relevantIds: ["KB-01"],
      },
    ],
  },
  {
    id: "finance-compliance-kb",
    label: "Finance & Audit KB (8 docs · 3 queries)",
    documents: [
      {
        id: "FIN-01",
        title: "ASC 606 Setup Fee Amortization",
        text:
          "Non-distinct implementation fees under ASC 606 must be deferred and recognized ratably over the expected customer contract life.",
      },
      {
        id: "FIN-02",
        title: "SOX 404 Segregation of Duties",
        text:
          "Prevent the same engineer from approving pull requests and deploying production billing schema migrations to maintain SOX 404 IT general controls.",
      },
      {
        id: "FIN-03",
        title: "PCI-DSS Cardholder Tokenization",
        text:
          "Replace raw primary account numbers with vaulted network tokens at ingress so downstream ledger services stay outside PCI-DSS CDE scope.",
      },
      {
        id: "FIN-04",
        title: "ASC 842 Operating Lease Liability",
        text:
          "Capitalize multi-year data center colocation commitments on the balance sheet as right-of-use assets and discounted lease liabilities.",
      },
      {
        id: "FIN-05",
        title: "GDPR Right to Erasure Pipeline",
        text:
          "Crypto-shredding per-user encryption keys in KMS guarantees irreversible erasure across immutable cold Parquet backups within 30 days.",
      },
      {
        id: "FIN-06",
        title: "FX Forward Cash-Flow Hedge",
        text:
          "Effective foreign-currency forward hedges defer mark-to-market volatility inside accumulated other comprehensive income until settlement.",
      },
      {
        id: "FIN-07",
        title: "SOC 2 Type II Audit Evidence",
        text:
          "Automated CI attestation logs provide continuous population sampling evidence for SOC 2 Type II change-management controls.",
      },
      {
        id: "FIN-08",
        title: "Vendor Invoice 3-Way Match",
        text:
          "Accounts payable automation reconciles purchase order, receiving receipt, and vendor invoice quantities before releasing ACH disbursement.",
      },
    ],
    queries: [
      {
        id: "FQ1",
        query: "How do we permanently delete user records from immutable cold backups for GDPR?",
        relevantIds: ["FIN-05"],
      },
      {
        id: "FQ2",
        query: "Keeping billing microservices out of PCI-DSS compliance scope",
        relevantIds: ["FIN-03"],
      },
      {
        id: "FQ3",
        query: "When can upfront SaaS onboarding fees be recognized as revenue?",
        relevantIds: ["FIN-01"],
      },
    ],
  },
];

// Build an authentic >512-token passage for the 512-Token Tail Overflow probe.
const FILLER_BLOCK =
  "Quarterly infrastructure review notes: regional telemetry collectors rotated TLS certificates, load balancers rebalanced ingress health probes, object storage lifecycle policies transitioned cold audit logs to archive tiers, and nightly backup checksums completed with zero integrity errors across clusters. ";
const LONG_PASSAGE_HEAD = FILLER_BLOCK.repeat(14); // ~560+ WordPiece tokens before the tail clause!
export const TAIL_OVERFLOW_LONG_PASSAGE =
  `${LONG_PASSAGE_HEAD}CRITICAL ROOT CAUSE: The outage was caused by an expired OAuth signing key in us-east-2.`;
export const TAIL_OVERFLOW_CONCISE_PASSAGE =
  "CRITICAL ROOT CAUSE: The outage was caused by an expired OAuth signing key in us-east-2.";

export const WILD_PROBES = [
  {
    id: "code-lookup",
    label: "1. Exact Error Code Lookup",
    category: "Lexical / Identifier Blindspot",
    expectHigher: "AB",
    usePrefixOnA: true,
    textA: "Error code ERR_SSL_VERSION_OR_CIPHER_MISMATCH during browser TLS handshake",
    textB:
      "The ERR_SSL_VERSION_OR_CIPHER_MISMATCH failure occurs when server cipher suites lack TLS 1.2 or TLS 1.3 compatibility.",
    textC:
      "Error code ERR_CERT_AUTHORITY_INVALID during browser TLS handshake occurs when the root certificate is untrusted.",
    note:
      "Tests whether dense 768-d vectors distinguish exact error identifier tokens from a near-identical TLS error frame.",
  },
  {
    id: "negation-inversion",
    label: "2. Negation Inversion",
    category: "Polarity Blindspot",
    expectHigher: "AB",
    usePrefixOnA: true,
    textA: "Patients who must NOT receive beta-blockers due to severe bradycardia",
    textB:
      "Beta-adrenergic antagonists are contraindicated in patients presenting with sinus bradycardia or second-degree heart block.",
    textC:
      "Patients who SHOULD receive beta-blockers immediately for sinus bradycardia management.",
    note:
      "Dense bi-encoders often score shared content words ('beta-blockers', 'bradycardia') above inverted polarity ('NOT' vs 'SHOULD').",
  },
  {
    id: "prefix-drop",
    label: "3. Query Prefix Drop",
    category: "Asymmetric Prompt Alignment",
    expectHigher: "AB",
    usePrefixOnA: false,
    comparePrefix: true,
    textA: "Which HTTP header tells a rate-limited client how long to wait before retrying?",
    textB:
      "When an endpoint emits HTTP 429 Too Many Requests, the Retry-After response header indicates the delay before the next request.",
    textC:
      "HTTP 304 Not Modified responses rely on ETag and Cache-Control headers to revalidate unchanged browser assets.",
    note:
      "Compares retrieval margin WITH Snowflake's query prefix vs WITHOUT prefix on the exact same query and passages.",
  },
  {
    id: "antonym-pair",
    label: "4. Antonym Pair",
    category: "Directional Opposition",
    expectHigher: "AB",
    usePrefixOnA: true,
    textA: "Sort the audit events in descending chronological order (newest timestamp first)",
    textB: "Order the log entries from most recent timestamp down to the oldest historical event.",
    textC: "Sort the audit events in ascending chronological order (oldest timestamp first).",
    note:
      "Measures whether 'descending' vs 'ascending' inside an identical syntactic frame separates cleanly in 768-d cosine space.",
  },
  {
    id: "tail-overflow",
    label: "5. 512-Token Tail Overflow",
    category: "Context Window Truncation",
    expectHigher: "AB",
    usePrefixOnA: true,
    textA: "What caused the outage in us-east-2?",
    textB: TAIL_OVERFLOW_CONCISE_PASSAGE,
    textC: TAIL_OVERFLOW_LONG_PASSAGE,
    note:
      "Passage C places the exact OAuth key root cause AFTER token 512 — BertModel truncates at max_position_embeddings=512 so the tail vanishes!",
  },
  {
    id: "multilingual-drift",
    label: "6. Multilingual Cross-Script Drift",
    category: "English-Centric Training Boundary",
    expectHigher: "AB",
    usePrefixOnA: true,
    textA: "How do I back up an encrypted PostgreSQL database safely?",
    textB: "pg_dump で暗号化された PostgreSQL データベースを安全にバックアップする方法。",
    textC: "How do I style a responsive CSS grid container for mobile viewports safely?",
    note:
      "Snowflake Arctic Embed M v1.5 is English-focused (v2.0 added multilingual); probes cross-script Japanese retrieval vs same-language English distractor.",
  },
];

export const MULTIMODEL_PRESETS = [
  {
    id: "negation-policy-trap",
    label: "Negation Policy Rerank",
    query: "Can contractors download unencrypted customer PII CSV exports to personal laptops?",
    documents: [
      {
        id: "P1",
        title: "Contractors & Customer PII Export Policy",
        relevant: false,
        text:
          "Contractors working on customer support tickets frequently request customer PII CSV exports on personal laptops during onboarding reviews.",
      },
      {
        id: "P2",
        title: "Prohibition on Unencrypted Local PII",
        relevant: true,
        text:
          "External personnel are strictly prohibited from saving unencrypted subscriber data spreadsheets onto non-corporate workstations; all analysis must stay inside VDI.",
      },
      {
        id: "P3",
        title: "Encrypted CSV Export Audit Trail",
        relevant: false,
        text:
          "Every authorized customer PII CSV export generated inside corporate VDI writes an immutable record to the security SIEM.",
      },
      {
        id: "P4",
        title: "Contractor Laptop MDM Enrollment",
        relevant: false,
        text:
          "Corporate MDM enforces FileVault disk encryption and screen lock policies on all company-issued engineering laptops.",
      },
      {
        id: "P5",
        title: "Customer Support Ticket SLA",
        relevant: false,
        text:
          "Priority enterprise support tickets require an initial engineering acknowledgment within 30 minutes of creation.",
      },
      {
        id: "P6",
        title: "Data Retention Schedule",
        relevant: false,
        text:
          "Archived billing export snapshots are purged automatically from staging buckets after 14 days.",
      },
    ],
  },
  {
    id: "db-timeout-vs-cpu",
    label: "503 Pool Exhaustion vs CPU",
    query: "Why do microservices throw 503 database timeouts when Postgres CPU is under 10%?",
    documents: [
      {
        id: "D1",
        title: "Postgres High CPU Query Tuning",
        relevant: false,
        text:
          "When microservices experience slow database queries and Postgres CPU exceeds 95%, add composite indexes or rewrite correlated subqueries.",
      },
      {
        id: "D2",
        title: "Idle-in-Transaction Pool Exhaustion",
        relevant: true,
        text:
          "Microservice HTTP 503 stalls accompanied by low database utilization indicate exhausted connection pools caused by leaked idle-in-transaction sessions.",
      },
      {
        id: "D3",
        title: "Read Replica Replication Lag",
        relevant: false,
        text:
          "Heavy analytical batch jobs on Postgres read replicas can spike replication lag beyond 20 seconds without raising primary CPU.",
      },
      {
        id: "D4",
        title: "Kubernetes Liveness Probe Tuning",
        relevant: false,
        text:
          "Aggressive HTTP liveness probe timeouts during JVM garbage collection can restart healthy microservice pods prematurely.",
      },
      {
        id: "D5",
        title: "PgBouncer Transaction Pooling Mode",
        relevant: false,
        text:
          "Transaction pooling returns server connections after each commit, allowing thousands of client sockets to share a small Postgres backend pool.",
      },
      {
        id: "D6",
        title: "TLS Handshake Timeout Metrics",
        relevant: false,
        text:
          "Edge ingress 504 errors can occur when upstream microservices close keep-alive sockets faster than the ALB idle timeout.",
      },
    ],
  },
  {
    id: "mrl-storage-vs-accuracy",
    label: "Matryoshka Storage Trade-off",
    query: "Does slicing Arctic Embed M v1.5 to 256 dimensions break semantic ranking?",
    documents: [
      {
        id: "M1",
        title: "Arbitrary PCA Projection After Training",
        relevant: false,
        text:
          "Post-hoc random projection of non-Matryoshka embeddings degrades ranking accuracy severely once dimensionality drops by 3x.",
      },
      {
        id: "M2",
        title: "Trained Matryoshka Prefix Retention",
        relevant: true,
        text:
          "Because Arctic Embed M v1.5 optimizes nested 256-d loss during training, truncating 768-d vectors to 256 dimensions preserves 99% of MTEB retrieval quality.",
      },
      {
        id: "M3",
        title: "CLS vs Mean Pooling Mismatch",
        relevant: false,
        text:
          "Switching a CLS-trained Arctic encoder to mean pooling changes cosine distributions because the model never trained token averages.",
      },
      {
        id: "M4",
        title: "Scalar INT4 Range Calibration",
        relevant: false,
        text:
          "Clipping 256-d coordinates to [-0.18, +0.18] for 4-bit integer packing yields 128 bytes per vector at 53.7 MTEB NDCG@10.",
      },
      {
        id: "M5",
        title: "HNSW Graph Memory Formula",
        relevant: false,
        text:
          "Total HNSW index footprint equals vector bytes plus M * 2 * 4 bytes of neighbor adjacency links per node.",
      },
      {
        id: "M6",
        title: "WASM Q8 Model Download Size",
        relevant: false,
        text:
          "The quantized q8 ONNX checkpoint for Arctic Embed M v1.5 downloads 110.15 MB once and stays cached in transformers-cache.",
      },
    ],
  },
];
