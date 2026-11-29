// Pure, side-effect-free domain logic for Snowflake/snowflake-arctic-embed-l-v2.0
// (Apache-2.0, 24-layer XLMRobertaModel on BAAI/bge-m3-retromae, 16 heads, 1024-d [CLS] pooling,
// 8192-token RoPE context, 250,002 SentencePiece vocab, Matryoshka MRL 1024->256).
//
// Verified Live on Hugging Face (?blobs=true & raw configs):
//   onnx/model_quantized.onnx : 569,721,975 B (569.72 MB)
//   tokenizer.json            :  17,083,074 B (17.08 MB)
//   tokenizer_config.json     :       1,339 B
//   config.json               :         818 B
//   First-visit download      : 586,807,206 B (586.81 MB decimal)
//   1_Pooling/config.json     : pooling_mode_cls_token = true, pooling_mode_mean_tokens = false,
//                               word_embedding_dimension = 1024, include_prompt = true
//   config_sentence_transformers.json: prompts.query = "query: "
//   config.json               : model_type = "xlm-roberta", architectures = ["XLMRobertaModel"],
//                               num_hidden_layers = 24, num_attention_heads = 16,
//                               hidden_size = 1024, intermediate_size = 4096,
//                               max_position_embeddings = 8194, vocab_size = 250002
//   tokenizer_config.json     : XLMRobertaTokenizer, model_max_length = 8192,
//                               <s>=0 (CLS/BOS), <pad>=1, </s>=2 (SEP/EOS), <unk>=3, <mask>=250001
//
// Stage 2 Multi-Model Sibling (reusing ../arctic-embed-v2/worker.js):
//   Snowflake/snowflake-arctic-embed-m-v2.0 (Apache-2.0, GTE-multilingual 305M, 768-d -> 256-d MRL,
//   q8 WASM: onnx/model_quantized.onnx = 310,916,060 B = 310.92 MB, catalogue sizeMB = 310,
//   with tokenizer/config = 328,002,344 B = 328.00 MB).

export const UPSTREAM_MODEL = "Snowflake/snowflake-arctic-embed-l-v2.0";
export const ONNX_REPO = "Snowflake/snowflake-arctic-embed-l-v2.0";
export const ONNX_FILE = "onnx/model_quantized.onnx";
export const WASM_BYTES = 569_721_975;
export const TOKENIZER_BYTES = 17_083_074;
export const CONFIG_BYTES = 818 + 1_339; // 2,157 B
export const WASM_TOTAL_BYTES = WASM_BYTES + TOKENIZER_BYTES + CONFIG_BYTES; // 586,807,206 B
export const WASM_SIZE_MB = 586.81;
export const ONNX_SIZE_MB = 569.72;
export const WASM_DTYPE = "q8";
export const TASK = "feature-extraction";
export const HF_PIPELINE_TAG = "sentence-similarity";
export const LICENSE = "apache-2.0";
export const LICENSE_SPDX = "Apache-2.0";
export const ARCHITECTURE =
  "XLMRobertaModel (24 layers, 16 heads, 1024 hidden, 4,096 FFN, 250,002 SentencePiece, 8,194 max_pos)";
export const NUM_LAYERS = 24;
export const NUM_HEADS = 16;
export const EMBEDDING_DIM = 1024;
export const INTERMEDIATE_SIZE = 4096;
export const VOCAB_SIZE = 250002;
export const MAX_POSITION_EMBEDDINGS = 8194;
export const MAX_CONTEXT_TOKENS = 8192;
export const MRL_DIM = 256;
export const MRL_DIMS = [1024, 512, 256, 128];
export const POOLING = "cls";
export const QUERY_PREFIX = "query: ";
export const PARAM_TOTAL_M = 568;
export const PARAM_NON_EMB_M = 303;

export const CLS_TOKEN_ID = 0; // <s>
export const PAD_TOKEN_ID = 1; // <pad>
export const SEP_TOKEN_ID = 2; // </s>
export const UNK_TOKEN_ID = 3; // <unk>
export const MASK_TOKEN_ID = 250001; // <mask>

// Official README.md NDCG@10 benchmarks (1024-d vs 256-d MRL)
export const MTEB_BENCHMARKS = Object.freeze({
  beir15_1024: 55.6,
  beir15_256: 54.3,
  miracl4_1024: 55.8,
  miracl4_256: 54.3,
  clefFocused_1024: 52.9,
  clefFocused_256: 51.9,
  clefFull_1024: 54.3,
  clefFull_256: 53.4,
});

// Stage 2 Sibling (../arctic-embed-v2/worker.js)
export const STAGE2_UPSTREAM = "Snowflake/snowflake-arctic-embed-m-v2.0";
export const STAGE2_REPO = "Snowflake/snowflake-arctic-embed-m-v2.0";
export const STAGE2_DIM = 768;
export const STAGE2_MRL_DIM = 256;
export const STAGE2_DTYPE = "q8";
export const STAGE2_LICENSE = "Apache-2.0";
export const STAGE2_ONNX_BYTES = 310_916_060;
export const STAGE2_SIZE_MB = 310;
export const STAGE2_FIRST_VISIT_BYTES = 328_002_344;
export const STAGE2_FIRST_VISIT_MB = 328.00;
export const COMBINED_ONNX_MB = 880.64;
export const COMBINED_FIRST_VISIT_MB = 914.81;

/** Apply Snowflake Arctic Embed v2.0 retrieval query prefix ("query: ") when enabled. */
export function formatQuery(query, usePrefix = true) {
  const clean = String(query ?? "").trim();
  if (!clean || !usePrefix) return clean;
  if (clean.startsWith(QUERY_PREFIX)) return clean;
  return `${QUERY_PREFIX}${clean}`;
}

export function clampNumber(value, min, max, fallback = min) {
  if (value === "" || value === null || value === undefined) return fallback;
  const n = Number(value);
  if (!Number.isFinite(n)) return fallback;
  return Math.min(max, Math.max(min, n));
}

/** Count NaN or non-finite values across one or more numeric iterables. */
export function countNonFinite(...arrays) {
  let count = 0;
  for (const arr of arrays) {
    if (!arr) continue;
    for (let i = 0; i < arr.length; i++) {
      const item = arr[i];
      if (Array.isArray(item) || ArrayBuffer.isView(item)) {
        for (let j = 0; j < item.length; j++) {
          if (!Number.isFinite(item[j])) count += 1;
        }
      } else if (!Number.isFinite(item)) {
        count += 1;
      }
    }
  }
  return count;
}

/** Compute Euclidean L2 norm of a vector. */
export function l2Norm(vec) {
  if (!vec || vec.length === 0) return 0;
  let sum = 0;
  for (let i = 0; i < vec.length; i++) {
    const v = Number(vec[i]);
    if (Number.isFinite(v)) sum += v * v;
  }
  return Math.sqrt(sum);
}

/** L2-normalize a vector, returning { vector: Float32Array, norm }. Zero-safe without NaN. */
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
 * slice the first `targetDim` coordinates (e.g. 1024 -> 256) and L2-renormalize.
 */
export function truncateMrl(vec, targetDim) {
  const n = vec?.length || 0;
  if (n === 0) return new Float32Array(0);
  const d = Math.max(1, Math.min(n, Math.floor(Number(targetDim) || n)));
  const sliced = new Float32Array(d);
  for (let i = 0; i < d; i++) {
    const v = Number(vec[i]);
    sliced[i] = Number.isFinite(v) ? v : 0;
  }
  return l2Normalize(sliced).vector;
}

/** Cosine similarity bounded in [-1, 1] with zero-norm protection. */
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

/** Euclidean (L2) distance between two equal-length vectors. */
export function euclideanDistance(a, b) {
  const n = Math.min(a?.length || 0, b?.length || 0);
  if (n === 0) return 0;
  let sum = 0;
  for (let i = 0; i < n; i++) {
    const d = (Number(a[i]) || 0) - (Number(b[i]) || 0);
    sum += d * d;
  }
  return Math.sqrt(sum);
}

/** Geodesic angle in degrees on the unit hypersphere: acos(cos) * 180 / pi. */
export function angularDistanceDeg(cosine) {
  const c = clampNumber(cosine, -1, 1, 0);
  return (Math.acos(c) * 180) / Math.PI;
}

/** Compute full N x N symmetric cosine similarity matrix (optionally truncated via MRL dim). */
export function cosineMatrix(vectors, dim = null) {
  const list = Array.isArray(vectors) ? vectors : [];
  const n = list.length;
  const prepared = dim ? list.map((v) => truncateMrl(v, dim)) : list;
  const matrix = Array.from({ length: n }, () => new Array(n).fill(0));
  for (let i = 0; i < n; i++) {
    matrix[i][i] = prepared[i]?.length ? 1 : 0;
    for (let j = i + 1; j < n; j++) {
      const c = cosineSimilarity(prepared[i], prepared[j]);
      matrix[i][j] = c;
      matrix[j][i] = c;
    }
  }
  return matrix;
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
    l2: l2Norm(vec),
    min: Number.isFinite(min) ? min : 0,
    max: Number.isFinite(max) ? max : 0,
    mean,
    std: Math.sqrt(variance),
    nanCount,
    nearZeroPct: (nearZero / valid) * 100,
    histogram: bins,
    histRange: absMax,
    topDims: indexed.slice(0, topN),
  };
}

/** Rank candidate documents by cosine similarity against a query vector (with optional MRL dim). */
export function rankByQuery(queryVec, docVecs, items, { dim = null } = {}) {
  const q = dim ? truncateMrl(queryVec, dim) : queryVec;
  const rows = (docVecs || []).map((dv, idx) => {
    const d = dim ? truncateMrl(dv, dim) : dv;
    const score = cosineSimilarity(q, d);
    return {
      idx,
      score,
      l2: euclideanDistance(q, d),
      angleDeg: angularDistanceDeg(score),
      item: items?.[idx] ?? { id: `D${idx + 1}`, text: "" },
    };
  });
  rows.sort((a, b) => b.score - a.score || a.idx - b.idx);
  return rows.map((r, rankIdx) => ({ ...r, rank: rankIdx + 1 }));
}

/** Compute Top-1, MRR@k, nDCG@k, and separation margin (best relevant - best distractor). */
export function computeRetrievalMetrics(ranked, relevantIds = null, k = 5) {
  const list = Array.isArray(ranked) ? ranked : [];
  if (list.length === 0) {
    return { top1Hit: false, mrrAtK: 0, ndcgAtK: 0, margin: 0, bestRel: 0, bestDist: 0 };
  }
  const relSet = relevantIds ? new Set(relevantIds) : null;
  const isRel = (r) => (relSet ? relSet.has(r.item?.id) : Boolean(r.item?.relevant));

  let mrrAtK = 0;
  let dcg = 0;
  let relCount = 0;
  let bestRel = -Infinity;
  let bestDist = -Infinity;

  list.forEach((r, i) => {
    const rel = isRel(r);
    if (rel) {
      relCount += 1;
      if (r.score > bestRel) bestRel = r.score;
      if (i < k) {
        if (mrrAtK === 0) mrrAtK = 1 / (i + 1);
        dcg += 1 / Math.log2(i + 2);
      }
    } else if (r.score > bestDist) {
      bestDist = r.score;
    }
  });

  let idcg = 0;
  const idealHits = Math.min(k, relCount);
  for (let i = 0; i < idealHits; i++) idcg += 1 / Math.log2(i + 2);
  const ndcgAtK = idcg > 0 ? dcg / idcg : 0;

  const top1Hit = isRel(list[0]);
  const margin = Number.isFinite(bestRel) && Number.isFinite(bestDist)
    ? bestRel - bestDist
    : list.length >= 2
    ? list[0].score - list[1].score
    : 0;

  return {
    top1Hit,
    mrrAtK,
    ndcgAtK,
    margin,
    bestRel: Number.isFinite(bestRel) ? bestRel : 0,
    bestDist: Number.isFinite(bestDist) ? bestDist : 0,
  };
}

/** Kendall tau-a rank correlation over two orderings of item indices. */
export function kendallTauBetweenRankings(orderA, orderB) {
  const n = Math.min(orderA?.length || 0, orderB?.length || 0);
  if (n < 2) return 1;
  const posB = new Map();
  orderB.forEach((id, idx) => posB.set(id, idx));
  let concordant = 0;
  let discordant = 0;
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      const aDiff = i - j;
      const bDiff = (posB.get(orderA[i]) ?? i) - (posB.get(orderA[j]) ?? j);
      if (aDiff * bDiff > 0) concordant += 1;
      else if (aDiff * bDiff < 0) discordant += 1;
    }
  }
  const denom = (n * (n - 1)) / 2;
  return denom > 0 ? (concordant - discordant) / denom : 1;
}

/** Spearman rank correlation rho over two orderings of item indices. */
export function spearmanBetweenRankings(orderA, orderB) {
  const n = Math.min(orderA?.length || 0, orderB?.length || 0);
  if (n < 2) return 1;
  const posB = new Map();
  orderB.forEach((id, idx) => posB.set(id, idx));
  let d2 = 0;
  for (let i = 0; i < n; i++) {
    const d = i - (posB.get(orderA[i]) ?? i);
    d2 += d * d;
  }
  return 1 - (6 * d2) / (n * (n * n - 1));
}

/**
 * Compute Matryoshka dimensionality sweep across dims (1024 -> 512 -> 256 -> 128),
 * comparing retrieval metrics, cosine retention, and Spearman rank correlation vs full 1024-d.
 */
export function computeMrlSweep(queryVec, docVecs, items, relevantIds = null, dims = MRL_DIMS) {
  const fullDim = queryVec?.length || EMBEDDING_DIM;
  const baseRanked = rankByQuery(queryVec, docVecs, items, { dim: fullDim });
  const baseOrder = baseRanked.map((r) => r.idx);
  const baseMetrics = computeRetrievalMetrics(baseRanked, relevantIds, 5);

  return dims.map((dim) => {
    const effectiveDim = Math.min(dim, fullDim);
    const ranked = rankByQuery(queryVec, docVecs, items, { dim: effectiveDim });
    const metrics = computeRetrievalMetrics(ranked, relevantIds, 5);
    const spearman = spearmanBetweenRankings(baseOrder, ranked.map((r) => r.idx));
    const tau = kendallTauBetweenRankings(baseOrder, ranked.map((r) => r.idx));
    const fullBytes = fullDim * 4;
    const fp32Bytes = effectiveDim * 4;
    return {
      dim: effectiveDim,
      ranked,
      top1Hit: metrics.top1Hit,
      mrrAt5: metrics.mrrAtK,
      ndcgAt5: metrics.ndcgAtK,
      margin: metrics.margin,
      bestRel: metrics.bestRel,
      bestDist: metrics.bestDist,
      marginRetentionPct: Math.abs(baseMetrics.margin) > 1e-9
        ? (metrics.margin / baseMetrics.margin) * 100
        : 100,
      spearmanRho: spearman,
      kendallTau: tau,
      fp32Bytes,
      int4Bytes: Math.ceil(effectiveDim / 2),
      compressionRatio: fullBytes / fp32Bytes,
    };
  });
}

/**
 * Compare Stage 1 Arctic-Embed-L v2.0 (1024-d) vs Stage 2 Arctic-Embed-M v2.0 (768-d)
 * including 256-d MRL truncated comparison across hard multilingual candidates.
 */
export function compareLvsM(
  lQueryVec,
  lDocVecs,
  mQueryVec,
  mDocVecs,
  items,
  { lMs = 0, mMs = 0 } = {},
) {
  const lFull = rankByQuery(lQueryVec, lDocVecs, items, { dim: EMBEDDING_DIM });
  const lMrl = rankByQuery(lQueryVec, lDocVecs, items, { dim: MRL_DIM });
  const mFull = rankByQuery(mQueryVec, mDocVecs, items, { dim: STAGE2_DIM });
  const mMrl = rankByQuery(mQueryVec, mDocVecs, items, { dim: STAGE2_MRL_DIM });

  const lFullMetrics = computeRetrievalMetrics(lFull, null, 5);
  const lMrlMetrics = computeRetrievalMetrics(lMrl, null, 5);
  const mFullMetrics = computeRetrievalMetrics(mFull, null, 5);
  const mMrlMetrics = computeRetrievalMetrics(mMrl, null, 5);

  const lOrder = lFull.map((r) => r.idx);
  const mOrder = mFull.map((r) => r.idx);
  const spearmanRho = spearmanBetweenRankings(lOrder, mOrder);
  const kendallTau = kendallTauBetweenRankings(lOrder, mOrder);

  const lMap = new Map(lFull.map((r) => [r.idx, r]));
  const lMrlMap = new Map(lMrl.map((r) => [r.idx, r]));
  const mMap = new Map(mFull.map((r) => [r.idx, r]));
  const mMrlMap = new Map(mMrl.map((r) => [r.idx, r]));

  const rows = mFull.map((mr) => {
    const lr = lMap.get(mr.idx);
    const l256 = lMrlMap.get(mr.idx);
    const m256 = mMrlMap.get(mr.idx);
    return {
      idx: mr.idx,
      id: mr.item.id,
      lang: mr.item.lang || "",
      role: mr.item.role || "",
      relevant: Boolean(mr.item.relevant),
      text: mr.item.text,
      lRank: lr.rank,
      lScore: lr.score,
      l256Rank: l256.rank,
      l256Score: l256.score,
      mRank: mr.rank,
      mScore: mr.score,
      m256Rank: m256.rank,
      m256Score: m256.score,
      rankDeltaMMinusL: lr.rank - mr.rank,
      scoreDeltaLMinusM: lr.score - mr.score,
    };
  });

  const nanCount = countNonFinite(lQueryVec, mQueryVec, ...lDocVecs, ...mDocVecs);

  return {
    lFull,
    lMrl,
    mFull,
    mMrl,
    rows,
    lMrr5: lFullMetrics.mrrAtK,
    l256Mrr5: lMrlMetrics.mrrAtK,
    mMrr5: mFullMetrics.mrrAtK,
    m256Mrr5: mMrlMetrics.mrrAtK,
    lMargin: lFullMetrics.margin,
    l256Margin: lMrlMetrics.margin,
    mMargin: mFullMetrics.margin,
    m256Margin: mMrlMetrics.margin,
    lTop1Id: lFull[0]?.item?.id ?? "",
    mTop1Id: mFull[0]?.item?.id ?? "",
    top1Agreed: lFull[0]?.idx === mFull[0]?.idx,
    spearmanRho,
    kendallTau,
    lMs,
    mMs,
    speedRatio: lMs > 0 ? mMs / lMs : 1,
    nanCount,
  };
}

/** Deterministic 2D PCA via Gram matrix power iteration (no Math.random). */
export function fitPca2D(vectors) {
  const list = Array.isArray(vectors) ? vectors : [];
  const n = list.length;
  const d = list[0]?.length || 0;
  if (n < 2 || d === 0) {
    return {
      mean: new Array(d).fill(0),
      basis: [new Array(d).fill(0), new Array(d).fill(0)],
      points: list.map(() => ({ x: 0, y: 0 })),
      explained: 0,
    };
  }

  const mean = new Array(d).fill(0);
  for (let i = 0; i < n; i++) {
    for (let k = 0; k < d; k++) mean[k] += (Number(list[i][k]) || 0) / n;
  }
  const centered = list.map((v) => v.map((val, k) => (Number(val) || 0) - mean[k]));

  const gram = Array.from({ length: n }, () => new Array(n).fill(0));
  let totalVar = 0;
  for (let i = 0; i < n; i++) {
    for (let j = i; j < n; j++) {
      let s = 0;
      for (let k = 0; k < d; k++) s += centered[i][k] * centered[j][k];
      gram[i][j] = s;
      gram[j][i] = s;
      if (i === j) totalVar += s;
    }
  }

  const powerIter = (mat) => {
    let vec = Array.from({ length: n }, (_, idx) => Math.sin(idx + 1) + 0.5);
    const normInit = Math.sqrt(vec.reduce((a, b) => a + b * b, 0)) || 1;
    vec = vec.map((v) => v / normInit);
    let eig = 0;
    for (let iter = 0; iter < 150; iter++) {
      const next = new Array(n).fill(0);
      for (let i = 0; i < n; i++) {
        let s = 0;
        for (let j = 0; j < n; j++) s += mat[i][j] * vec[j];
        next[i] = s;
      }
      const norm = Math.sqrt(next.reduce((a, b) => a + b * b, 0));
      if (norm < 1e-12) return { vec, eig: 0 };
      for (let i = 0; i < n; i++) next[i] /= norm;
      const diff = next.reduce((acc, v, i) => acc + Math.abs(v - vec[i]), 0);
      vec = next;
      eig = norm;
      if (diff < 1e-9) break;
    }
    return { vec, eig };
  };

  const { vec: u1, eig: l1 } = powerIter(gram);
  const deflated = gram.map((row, i) => row.map((v, j) => v - l1 * u1[i] * u1[j]));
  const { vec: u2, eig: l2 } = powerIter(deflated);

  const toFeatureAxis = (u, eig) => {
    const axis = new Array(d).fill(0);
    if (eig <= 1e-12) return axis;
    const inv = 1 / Math.sqrt(eig);
    for (let i = 0; i < n; i++) {
      for (let k = 0; k < d; k++) axis[k] += u[i] * centered[i][k] * inv;
    }
    return l2Normalize(axis).vector;
  };

  const b1 = Array.from(toFeatureAxis(u1, l1));
  const b2 = Array.from(toFeatureAxis(u2, l2));
  const s1 = Math.sqrt(Math.max(0, l1));
  const s2 = Math.sqrt(Math.max(0, l2));
  const points = u1.map((_, i) => ({ x: u1[i] * s1, y: u2[i] * s2 }));
  const explained = totalVar > 0 ? Math.min(1, (l1 + l2) / totalVar) : 0;

  return { mean, basis: [b1, b2], points, explained };
}

export function projectPca2D(vec, pca) {
  if (!pca || !vec) return { x: 0, y: 0 };
  const d = Math.min(vec.length, pca.mean.length);
  let x = 0;
  let y = 0;
  for (let k = 0; k < d; k++) {
    const c = (Number(vec[k]) || 0) - pca.mean[k];
    x += c * (pca.basis[0][k] || 0);
    y += c * (pca.basis[1][k] || 0);
  }
  return { x, y };
}

/** Estimate corpus storage across MRL dimensions & scalar quantizations. */
export function estimateVectorStorage(docCount = 1, dim = EMBEDDING_DIM) {
  const n = Math.max(0, Math.floor(Number(docCount) || 0));
  const d = Math.max(1, Math.floor(Number(dim) || EMBEDDING_DIM));
  return {
    docCount: n,
    dim: d,
    fp32Bytes: n * d * 4,
    fp16Bytes: n * d * 2,
    int8Bytes: n * d,
    int4Bytes: n * Math.ceil(d / 2),
    binaryBytes: n * Math.ceil(d / 8),
    mrl256Fp32Bytes: n * MRL_DIM * 4,
    mrl256Int4Bytes: n * Math.ceil(MRL_DIM / 2),
  };
}

/** Format byte counts cleanly. */
export function formatBytes(bytes) {
  const b = Math.max(0, Number(bytes) || 0);
  if (b >= 1e6) return `${(b / 1e6).toFixed(2)} MB`;
  if (b >= 1e3) return `${(b / 1e3).toFixed(1)} KB`;
  return `${b} B`;
}

/** Script / stopword heuristic for display-only UI language badges (NOT model inference). */
const LATIN_LANG_HINTS = [
  [
    "fr",
    /\b(le|la|les|des|une|est|dans|pour|avec|aujourd|vous|nous|c'est|pas|être|batterie|remboursement|où|comment)\b/i,
  ],
  [
    "es",
    /\b(el|la|los|las|una|está|para|con|pero|cómo|hoy|muy|más|qué|batería|reembolso|días|política)\b/i,
  ],
  [
    "de",
    /\b(der|die|das|und|ist|nicht|mit|für|ein|eine|auch|heute|akku|batterie|rückgabe|wird|über)\b/i,
  ],
];

export function guessLanguageBadge(text) {
  const t = String(text ?? "");
  if (/[\u3040-\u30ff]/.test(t)) return { code: "ja", label: "JA" };
  if (/[\uac00-\ud7af]/.test(t)) return { code: "ko", label: "KO" };
  if (/[\u4e00-\u9fff]/.test(t)) return { code: "zh", label: "ZH" };
  if (/[\u0400-\u04ff]/.test(t)) return { code: "ru", label: "RU" };
  if (/[\u0600-\u06ff]/.test(t)) return { code: "ar", label: "AR" };
  if (/[¿¡ñ]/.test(t)) return { code: "es", label: "ES" };
  if (/ß|[äöü]/i.test(t)) return { code: "de", label: "DE" };
  if (/[àâçéèêëîïôùûüÿœ]/i.test(t)) return { code: "fr", label: "FR" };
  for (const [code, re] of LATIN_LANG_HINTS) {
    if (re.test(t)) return { code, label: code.toUpperCase() };
  }
  return { code: "en", label: "EN" };
}

// ── RFC 4180 Ragged-Safe CSV + Column Picker + JSONL / JSON / TXT / MD ───────

export function parseRfc4180Csv(input) {
  const text = String(input ?? "").replace(/^\uFEFF/, "");
  const rows = [];
  let row = [];
  let cell = "";
  let inQuotes = false;

  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (inQuotes) {
      if (ch === '"') {
        if (text[i + 1] === '"') {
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
    if (ch === '"') {
      inQuotes = true;
    } else if (ch === ",") {
      row.push(cell);
      cell = "";
    } else if (ch === "\r") {
      if (text[i + 1] === "\n") i += 1;
      row.push(cell);
      rows.push(row);
      row = [];
      cell = "";
    } else if (ch === "\n") {
      row.push(cell);
      rows.push(row);
      row = [];
      cell = "";
    } else {
      cell += ch;
    }
  }
  if (cell.length > 0 || row.length > 0) {
    row.push(cell);
    rows.push(row);
  }
  return rows.filter((r) => r.some((c) => c.trim().length > 0));
}

export function normalizeCsvRow(row, width) {
  const out = [];
  for (let i = 0; i < width; i++) out.push(String(row?.[i] ?? ""));
  return out;
}

/** Inspect an RFC 4180 CSV table and suggest the primary text, id, and language columns. */
export function inspectCsvTable(rawText) {
  const rows = parseRfc4180Csv(rawText);
  if (rows.length === 0) {
    throw new Error("CSV contains no non-empty rows.");
  }
  const width = Math.max(...rows.map((r) => r.length));
  const rawHeaders = normalizeCsvRow(rows[0], width).map((h, i) => h.trim() || `column_${i + 1}`);
  const lower = rawHeaders.map((h) => h.toLowerCase());
  const textIdx = lower.findIndex((h) =>
    /^(text|passage|document|sentence|body|content|article|summary|entry)$/.test(h)
  );
  const idIdx = lower.findIndex((h) => /^(id|doc_id|key|sku|code)$/.test(h));
  const langIdx = lower.findIndex((h) => /^(lang|language|locale|region)$/.test(h));
  const topicIdx = lower.findIndex((h) => /^(topic|category|domain|cluster|tag)$/.test(h));
  const hasHeader = textIdx >= 0 || idIdx >= 0 || langIdx >= 0 || topicIdx >= 0;

  // If no named text column, pick the widest average-length non-id/non-lang column
  let suggestedTextIdx = textIdx;
  if (suggestedTextIdx < 0) {
    const sampleRows = (hasHeader ? rows.slice(1) : rows).slice(0, 20);
    let bestScore = -1;
    for (let c = 0; c < width; c++) {
      if (c === idIdx || c === langIdx) continue;
      let totalLen = 0;
      for (const r of sampleRows) totalLen += String(r[c] ?? "").trim().length;
      if (totalLen > bestScore) {
        bestScore = totalLen;
        suggestedTextIdx = c;
      }
    }
    if (suggestedTextIdx < 0) suggestedTextIdx = width - 1;
  }

  return {
    rows: rows.map((r) => normalizeCsvRow(r, width)),
    headers: hasHeader ? rawHeaders : rawHeaders.map((_, i) => `Column ${i + 1}`),
    hasHeader,
    width,
    suggestedTextIdx,
    idIdx,
    langIdx,
    topicIdx,
  };
}

/** Extract normalized passage items from a pre-inspected CSV table at the selected column index. */
export function extractPassagesFromCsvTable(table, colIdx = table.suggestedTextIdx) {
  const safeCol = Math.max(0, Math.min(table.width - 1, Math.floor(Number(colIdx) || 0)));
  const dataRows = table.hasHeader ? table.rows.slice(1) : table.rows;
  const items = [];
  dataRows.forEach((cols, idx) => {
    const val = String(cols[safeCol] ?? "").trim();
    if (!val) return;
    const id = table.idIdx >= 0 && String(cols[table.idIdx] ?? "").trim()
      ? String(cols[table.idIdx]).trim()
      : `DOC-${idx + 1}`;
    const lang = table.langIdx >= 0 && String(cols[table.langIdx] ?? "").trim()
      ? String(cols[table.langIdx]).trim()
      : guessLanguageBadge(val).label;
    const topic = table.topicIdx >= 0 ? String(cols[table.topicIdx] ?? "").trim() : "";
    items.push({ id, text: val, lang, topic });
  });
  if (!items.length) {
    throw new Error(`Selected CSV column "${table.headers[safeCol]}" has no non-empty passages.`);
  }
  return items;
}

/** Parse .txt, .md, .csv, .json, or .jsonl uploads into normalized passage items `{ id, text, lang, topic }`. */
export function parseUploadedPassages(filename, rawText, { csvColIndex = null } = {}) {
  const name = String(filename || "upload.txt");
  const ext = name.split(".").pop()?.toLowerCase() || "txt";
  const text = String(rawText ?? "").replace(/^\uFEFF/, "");
  const items = [];

  if (ext === "jsonl" || ext === "ndjson") {
    const lines = text.split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
    if (!lines.length) throw new Error(`JSONL file "${name}" contains no lines.`);
    lines.forEach((line, idx) => {
      let obj;
      try {
        obj = JSON.parse(line);
      } catch (err) {
        throw new Error(`Invalid JSONL on line ${idx + 1} in "${name}": ${err?.message || err}`);
      }
      if (typeof obj === "string" && obj.trim()) {
        const clean = obj.trim();
        items.push({
          id: `DOC-${idx + 1}`,
          text: clean,
          lang: guessLanguageBadge(clean).label,
          topic: "",
        });
      } else if (obj && typeof obj === "object") {
        const val = String(
          obj.text ?? obj.passage ?? obj.document ?? obj.sentence ?? obj.body ?? obj.content ?? "",
        ).trim();
        if (val) {
          items.push({
            id: String(obj.id || `DOC-${idx + 1}`),
            text: val,
            lang: String(obj.lang ?? obj.language ?? obj.locale ?? guessLanguageBadge(val).label),
            topic: String(obj.topic ?? obj.category ?? "").trim(),
          });
        }
      }
    });
  } else if (ext === "json") {
    let parsed;
    try {
      parsed = JSON.parse(text);
    } catch (err) {
      throw new Error(`Invalid JSON in "${name}": ${err?.message || err}`);
    }
    const arr = Array.isArray(parsed)
      ? parsed
      : Array.isArray(parsed?.items)
      ? parsed.items
      : Array.isArray(parsed?.passages)
      ? parsed.passages
      : Array.isArray(parsed?.documents)
      ? parsed.documents
      : Array.isArray(parsed?.sentences)
      ? parsed.sentences
      : [];
    if (!arr.length) {
      throw new Error(
        `JSON file "${name}" must contain an array of strings or { text / passage } objects.`,
      );
    }
    arr.forEach((entry, idx) => {
      if (typeof entry === "string" && entry.trim()) {
        const clean = entry.trim();
        items.push({
          id: `DOC-${idx + 1}`,
          text: clean,
          lang: guessLanguageBadge(clean).label,
          topic: "",
        });
      } else if (entry && typeof entry === "object") {
        const val = String(
          entry.text ?? entry.passage ?? entry.document ?? entry.sentence ?? entry.body ??
            entry.content ?? "",
        ).trim();
        if (val) {
          items.push({
            id: String(entry.id || `DOC-${idx + 1}`),
            text: val,
            lang: String(
              entry.lang ?? entry.language ?? entry.locale ?? guessLanguageBadge(val).label,
            ),
            topic: String(entry.topic ?? entry.category ?? "").trim(),
          });
        }
      }
    });
  } else if (ext === "csv") {
    const table = inspectCsvTable(text);
    return extractPassagesFromCsvTable(
      table,
      csvColIndex !== null ? csvColIndex : table.suggestedTextIdx,
    );
  } else {
    const lines = text.split(/\r?\n/);
    let seq = 0;
    for (const raw of lines) {
      const cleaned = raw.replace(/^[-*•\d.)\s]+(?=\S)/, "").trim();
      if (!cleaned) continue;
      seq += 1;
      const tabParts = cleaned.split("\t");
      if (tabParts.length >= 2 && tabParts[0].trim() && tabParts[1].trim()) {
        const body = tabParts.slice(1).join(" ").trim();
        items.push({
          id: `DOC-${seq}`,
          topic: tabParts[0].trim(),
          text: body,
          lang: guessLanguageBadge(body).label,
        });
      } else {
        items.push({
          id: `DOC-${seq}`,
          topic: "",
          text: cleaned,
          lang: guessLanguageBadge(cleaned).label,
        });
      }
    }
  }

  if (!items.length) {
    throw new Error(`No usable non-empty text passages found in "${name}".`);
  }
  return items;
}

// ── OWASP Formula-Safe CSV, JSON & Markdown Exports ──────────────────────────

/** Neutralize spreadsheet formula injection (=, +, -, @, tab, CR) per OWASP CSV guidance. */
export function escapeCsvCell(value) {
  let s = String(value ?? "");
  if (/^[\t\r\n ]*[=+\-@\t\r]/.test(s)) {
    s = `'${s}`;
  }
  if (/[",\r\n]/.test(s)) {
    return `"${s.replace(/"/g, '""')}"`;
  }
  return s;
}

export function formatExportCsv(rows, columns) {
  const cols = columns || [];
  const header = cols.map(escapeCsvCell).join(",");
  const body = (rows || []).map((r) => cols.map((c) => escapeCsvCell(r?.[c])).join(","));
  return [header, ...body].join("\r\n") + "\r\n";
}

export function formatExportJson(payload) {
  return JSON.stringify(
    {
      schema: "webai.show/snowflake-arctic-embed-l-v2-0/export/v1",
      exportedAt: new Date().toISOString(),
      upstreamModel: UPSTREAM_MODEL,
      onnxRepo: ONNX_REPO,
      pooling: POOLING,
      dim: EMBEDDING_DIM,
      mrlDim: MRL_DIM,
      layers: NUM_LAYERS,
      maxContextTokens: MAX_CONTEXT_TOKENS,
      queryPrefix: QUERY_PREFIX,
      dtype: WASM_DTYPE,
      ...payload,
    },
    null,
    2,
  );
}

export function formatExportMarkdown(title, summaryLines, columns, rows) {
  const safeCell = (v) => String(v ?? "").replace(/\|/g, "\\|").replace(/\r?\n/g, " ");
  const out = [`# ${title}`, ""];
  for (const line of summaryLines || []) out.push(`- ${line}`);
  out.push("");
  out.push(`| ${columns.join(" | ")} |`);
  out.push(`| ${columns.map(() => "---").join(" | ")} |`);
  for (const r of rows || []) {
    out.push(`| ${columns.map((c) => safeCell(r?.[c])).join(" | ")} |`);
  }
  return out.join("\n");
}

// ── Curated Multilingual Presets Across All 5 Routes ─────────────────────────

export const OVERVIEW_PRESETS = Object.freeze([
  {
    id: "battery-multilingual",
    label: "1. Battery Safety (EN/FR/DE/JA/ZH/ES)",
    query: "Why do lithium-ion batteries swell and how should users respond?",
    candidates: [
      {
        id: "P1-DE",
        lang: "DE",
        relevant: true,
        role: "Direct answer (German)",
        text:
          "Wenn sich ein Lithium-Ionen-Akku durch Gasbildung aus Elektrolytzersetzung aufbläht, schalten Sie das Gerät sofort aus und lassen Sie den Akku in einer Fachwerkstatt ersetzen.",
      },
      {
        id: "P2-JA",
        lang: "JA",
        relevant: true,
        role: "Direct answer (Japanese)",
        text:
          "リチウムイオン電池が膨張した場合は直ちに使用を中止し、穴を開けずに認定修理センターへ持ち込んでください。",
      },
      {
        id: "P3-FR",
        lang: "FR",
        relevant: false,
        role: "Near-topic distractor (French)",
        text:
          "Pour prolonger l'autonomie quotidienne de la batterie, réduisez la luminosité de l'écran et limitez les actualisations en arrière-plan.",
      },
      {
        id: "P4-ZH",
        lang: "ZH",
        relevant: false,
        role: "Billing distractor (Chinese)",
        text: "如果订单在发货前取消，全额退款将在三到五个工作日内退回至您的原始付款账户。",
      },
      {
        id: "P5-ES",
        lang: "ES",
        relevant: false,
        role: "Waterproofing distractor (Spanish)",
        text:
          "El dispositivo cuenta con certificación IP68 y resiste inmersiones en agua dulce hasta metro y medio durante treinta minutos.",
      },
      {
        id: "P6-EN",
        lang: "EN",
        relevant: true,
        role: "Direct answer (English)",
        text:
          "Internal electrolyte breakdown releases trapped gas inside sealed pouch cells; power off a swollen battery pack immediately and recycle it safely.",
      },
    ],
  },
  {
    id: "tls-incident",
    label: "2. TLS & Outage Runbook (6 Languages)",
    query: "How do we recover when an expired edge TLS certificate breaks API clients?",
    candidates: [
      {
        id: "P1-FR",
        lang: "FR",
        relevant: true,
        role: "Direct runbook (French)",
        text:
          "Renouvelez immédiatement le certificat TLS expiré via ACME, purgez le cache du répartiteur de charge et vérifiez la chaîne intermédiaire.",
      },
      {
        id: "P2-ZH",
        lang: "ZH",
        relevant: true,
        role: "Direct runbook (Chinese)",
        text:
          "当边缘节点的 TLS 证书过期导致握手失败时，请立即轮换新证书并重新加载反向代理配置以恢复连接。",
      },
      {
        id: "P3-DE",
        lang: "DE",
        relevant: false,
        role: "Database lock distractor (German)",
        text:
          "Langlaufende Datenbankmigrationen können Zeilensperren halten; führen Sie Schemaänderungen daher schrittweise ohne exklusiven Tabellen-Lock aus.",
      },
      {
        id: "P4-JA",
        lang: "JA",
        relevant: false,
        role: "Rate-limit distractor (Japanese)",
        text:
          "APIクライアントがHTTP 429を受け取った場合は、Retry-Afterヘッダーに従って指数バックオフで再試行してください。",
      },
      {
        id: "P5-ES",
        lang: "ES",
        relevant: false,
        role: "Backup distractor (Spanish)",
        text:
          "Las copias de seguridad incrementales se cifran con AES-256 antes de replicarse a una región secundaria.",
      },
      {
        id: "P6-EN",
        lang: "EN",
        relevant: false,
        role: "Keyword trap (English)",
        text:
          "Client devices verify server identity during setup, and enterprise admins can export audit logs in JSON format.",
      },
    ],
  },
  {
    id: "refund-policy",
    label: "3. Cross-Lingual Commerce Policy",
    query: "Can I return an opened software license key for a refund?",
    candidates: [
      {
        id: "P1-ES",
        lang: "ES",
        relevant: true,
        role: "Direct exception (Spanish)",
        text:
          "Las claves digitales de software ya canjeadas o activadas no admiten devolución salvo defecto técnico verificado.",
      },
      {
        id: "P2-DE",
        lang: "DE",
        relevant: true,
        role: "Direct exception (German)",
        text:
          "Digitale Lizenzschlüssel sind nach dem Einlösen oder Herunterladen vom Widerrufsrecht und einer Rückerstattung ausgeschlossen.",
      },
      {
        id: "P3-EN",
        lang: "EN",
        relevant: false,
        role: "Hardware return trap (English)",
        text:
          "Unopened hardware accessories may be returned within thirty days of delivery with the original receipt for a full refund.",
      },
      {
        id: "P4-FR",
        lang: "FR",
        relevant: false,
        role: "Shipping delay distractor (French)",
        text:
          "Les colis internationaux sont expédiés sous quarante-huit heures avec suivi douanier complet.",
      },
      {
        id: "P5-JA",
        lang: "JA",
        relevant: false,
        role: "Warranty distractor (Japanese)",
        text:
          "ハードウェア製品には購入日から二年間の製造保証が付帯しますが、落下による破損は対象外です。",
      },
    ],
  },
]);

export const BASICS_PRESETS = Object.freeze([
  {
    id: "mrl-cross-lingual",
    label: "1. Cross-Lingual Battery Swelling",
    query: "What should I do if a lithium-ion battery starts swelling?",
    candidates: [
      {
        id: "R1-DE",
        lang: "DE",
        relevant: true,
        text:
          "Schalten Sie das Gerät bei einem aufgeblähten Lithium-Ionen-Akku sofort ab und bringen Sie es zur sicheren Entsorgung in ein Servicecenter.",
      },
      {
        id: "R2-JA",
        lang: "JA",
        relevant: true,
        text:
          "膨らんだリチウムイオンバッテリーは発火の危険があるため、充電を止めて専門窓口で交換してください。",
      },
      {
        id: "D1-EN",
        lang: "EN",
        relevant: false,
        text:
          "Fast charging via USB-C Power Delivery negotiates voltage profiles to top up a healthy battery from zero to fifty percent.",
      },
      {
        id: "D2-FR",
        lang: "FR",
        relevant: false,
        text:
          "La garantie commerciale couvre les défauts de fabrication pendant vingt-quatre mois hors dommages accidentels.",
      },
      {
        id: "D3-ES",
        lang: "ES",
        relevant: false,
        text:
          "Los envíos estándar llegan en tres a cinco días laborables con código de seguimiento.",
      },
    ],
  },
  {
    id: "mrl-consensus",
    label: "2. Distributed Quorum & Split-Brain",
    query: "How does Raft prevent two leaders from committing conflicting writes?",
    candidates: [
      {
        id: "R1-FR",
        lang: "FR",
        relevant: true,
        text:
          "Dans Raft, chaque terme n'autorise qu'un seul leader élu à la majorité absolue des nœuds, empêchant toute écriture concurrente en cas de partition réseau.",
      },
      {
        id: "R2-ZH",
        lang: "ZH",
        relevant: true,
        text:
          "Raft 共识算法要求候选者获得超过半数节点的投票才能成为领导者，从而避免脑裂期间产生冲突提交。",
      },
      {
        id: "D1-EN",
        lang: "EN",
        relevant: false,
        text:
          "Leaderboards rank contributors weekly using cached Redis sorted sets and periodic background snapshots.",
      },
      {
        id: "D2-DE",
        lang: "DE",
        relevant: false,
        text:
          "Komprimierte Logdateien werden nach dreißig Tagen automatisch in den kalten Objektspeicher verschoben.",
      },
    ],
  },
  {
    id: "mrl-medical-plain",
    label: "3. Clinical Plain-Language -> Terminology",
    query: "Patient reports sudden chest tightness radiating to the left arm",
    candidates: [
      {
        id: "R1-ES",
        lang: "ES",
        relevant: true,
        text:
          "La angina de pecho aguda con dolor opresivo irradiado al brazo izquierdo requiere electrocardiograma urgente y troponina seriada.",
      },
      {
        id: "R2-EN",
        lang: "EN",
        relevant: true,
        text:
          "Acute myocardial ischemia often presents as retrosternal pressure radiating down the left ulnar border and warrants immediate ECG triage.",
      },
      {
        id: "D1-FR",
        lang: "FR",
        relevant: false,
        text:
          "Une entorse bénigne de la cheville se traite par repos, glaçage local et contention élastique.",
      },
      {
        id: "D2-JA",
        lang: "JA",
        relevant: false,
        text: "季節性アレルギー性鼻炎には抗ヒスタミン薬の点鼻や経口投与が広く用いられます。",
      },
    ],
  },
]);

export const PRACTICAL_PRESETS = Object.freeze([
  {
    id: "multilingual-kb",
    label: "1. Global Support KB (10 Docs · 6 Langs)",
    format: "lines",
    defaultQuery: "My mobile checkout failed with a 3D Secure timeout, was I charged?",
    content: [
      "auth\tSi l'authentification 3D Secure expire pendant le paiement, aucune capture définitive n'est effectuée et la pré-autorisation disparaît sous 48 heures.",
      "auth\tBei einem Timeout der 3D-Secure-Prüfung wird keine Buchung abgeschlossen; eine vorläufige Kartenreservierung verfällt automatisch.",
      "shipping\t国際配送の追跡番号は出荷完了メールに記載されており、通関状況は配送業者のポータルで確認できます。",
      "billing\t如果结算时重复点击付款按钮导致出现两笔待处理记录，系统会在日终对账时自动撤销未确认的预授权。",
      "warranty\tNuestra garantía cubre defectos de fábrica durante dos años, pero no daños por líquidos o caídas.",
      "privacy\tAll telemetry logs are scrubbed of personal email addresses before being retained for thirty days.",
      "api\tWebhooks retry up to five times with exponential backoff whenever your endpoint returns HTTP 5xx.",
      "refund\tLas devoluciones aprobadas se abonan al método de pago original en un plazo de cinco días hábiles.",
      "battery\tデバイスが異常に発熱した場合は電源を切り、充電ケーブルを外して涼しい場所で保管してください。",
      "account\tEnable hardware passkeys or TOTP two-factor authentication in Security Settings to protect admin roles.",
    ].join("\n"),
  },
  {
    id: "ragged-csv-kb",
    label: "2. Ragged Multilingual CSV (8 Rows)",
    format: "csv",
    defaultQuery: "How do I rotate leaked webhook signing secrets without downtime?",
    content: [
      "doc_id,locale,topic,passage,owner",
      'KB-01,en,security,"Add a secondary webhook signing secret first, deploy verification for both keys, then retire the leaked secret.",platform',
      'KB-02,de,security,"Fügen Sie zunächst ein zweites Signaturgeheimnis hinzu, prüfen Sie beide HMAC-Signaturen parallel und widerrufen Sie erst danach den alten Schlüssel."', // ragged: missing owner
      'KB-03,fr,storage,"Les instantanés quotidiens sont répliqués sur deux zones de disponibilité avec chiffrement KMS.",infra',
      'KB-04,ja,database,"コネクションプールの枯渇を防ぐため、アイドルタイムアウトと最大接続数をPgBouncer側で制限してください。",dba',
      'KB-05,es,security,"Para rotar una clave ""HMAC"" filtrada sin cortes, mantenga activas dos firmas válidas durante la ventana de transición.",secops',
      'KB-06,zh,network,"开启 TLS 1.3 0-RTT 前需评估重放攻击风险，仅对幂等 GET 请求启用。",net',
      'KB-07,en,billing,"Enterprise invoices are issued on the first business day of each month in USD or EUR.",finops',
      'KB-08,fr,compliance,"Les journaux d\'audit immuables sont conservés sept ans conformément aux exigences SOC 2.",legal',
    ].join("\n"),
  },
  {
    id: "incident-jsonl",
    label: "3. SRE Incident Postmortems (.jsonl)",
    format: "jsonl",
    defaultQuery: "Why did Redis memory spike and trigger OOM evictions?",
    content: [
      JSON.stringify({
        id: "INC-201",
        lang: "EN",
        topic: "cache",
        text:
          "Unbounded session keys without TTL exhausted maxmemory on the primary Redis shard, triggering allkeys-lru evictions.",
      }),
      JSON.stringify({
        id: "INC-202",
        lang: "DE",
        topic: "cache",
        text:
          "Fehlende Ablaufzeiten (TTL) bei temporären Warenkorb-Einträgen führten zu einem rapiden RAM-Anstieg und OOM-Verdrängung im Cache-Cluster.",
      }),
      JSON.stringify({
        id: "INC-203",
        lang: "JA",
        topic: "network",
        text:
          "DNSキャッシュのTTL設定ミスにより、フェイルオーバー後も旧IPアドレスへのトラフィックが継続しました。",
      }),
      JSON.stringify({
        id: "INC-204",
        lang: "FR",
        topic: "queue",
        text:
          "Un pic de messages malformés a saturé la file de lettres mortes et bloqué les consommateurs.",
      }),
      JSON.stringify({
        id: "INC-205",
        lang: "ES",
        topic: "database",
        text:
          "Una consulta sin índice provocó un escaneo secuencial completo sobre ochenta millones de filas.",
      }),
      JSON.stringify({
        id: "INC-206",
        lang: "ZH",
        topic: "storage",
        text: "对象存储生命周期策略未及时清理未完成的分片上传，导致账单存储占用异常增长。",
      }),
    ].join("\n"),
  },
]);

export const WILD_PROBES = Object.freeze([
  {
    id: "cross-en-de-ja",
    label: "1. Cross-Lingual EN Query -> DE/JA Docs",
    usePrefix: true,
    note:
      "Tests shared multilingual space: English query vs German true match vs English lexical-overlap trap.",
    a: "How do I reset a forgotten hardware security key on my account?",
    b: "Wenn Ihr Hardware-Sicherheitsschlüssel verloren geht, melden Sie sich mit einem Wiederherstellungscode an und entfernen Sie das verlorene FIDO2-Gerät.",
    c: "Hardware keyboard backlighting brightness can be reset to factory defaults using the function shortcut keys.",
  },
  {
    id: "homonym-bank",
    label: "2. Cross-Lingual Near-Homonym Disambiguation",
    usePrefix: true,
    note: "Distinguishes financial bank interest rates from river bank erosion across languages.",
    a: "Why did the central bank raise benchmark interest rates this quarter?",
    b: "Die Zentralbank erhöhte den Leitzins um 25 Basispunkte, um die hartnäckige Kerninflation einzudämmen.",
    c: "Heavy spring rainfall eroded the muddy river bank behind the wooden boat dock.",
  },
  {
    id: "long-800-tail",
    label: "3. Long-Context >512 Tokens Tail Fact",
    usePrefix: true,
    note:
      "Places the decisive answer past token ~600 (invisible to 512-token BERT models, visible inside Arctic-L's 8192-token RoPE window).",
    a: "Which backup generator fuel shutoff valve code must technicians verify?",
    b: `${
      "Routine facility inspection note: corridor lighting circuits, fire-door magnetic latches, roof drain strainers, and HVAC filter pressure gauges passed quarterly preventive maintenance checks across wings A through D without anomalous readings. "
        .repeat(
          18,
        )
    }Critical emergency rule: before servicing the diesel backup generator, technicians must close and tag shutoff valve code VAL-749-OMEGA.`,
    c: `${
      "Routine facility inspection note: corridor lighting circuits, fire-door magnetic latches, roof drain strainers, and HVAC filter pressure gauges passed quarterly preventive maintenance checks across wings A through D without anomalous readings. "
        .repeat(
          18,
        )
    }Standard procedure: verify the visitor badge printer ink level and sign the lobby clipboard after shift handover.`,
  },
  {
    id: "negation-reversal",
    label: "4. Negation & Prohibition Trap",
    usePrefix: true,
    note:
      "Adversarial negation probe: dense bi-encoders often struggle when B and C share almost identical tokens except 'not'/'never'.",
    a: "Can technicians open the high-voltage inverter enclosure while energized?",
    b: "Never open the high-voltage inverter cover while DC bus capacitors remain energized; wait ten minutes after lockout.",
    c: "Technicians may open the high-voltage inverter cover immediately while energized to speed up diagnostic probing.",
  },
  {
    id: "whitespace-punct",
    label: "5. Whitespace, Diacritics & Punctuation Noise",
    usePrefix: false,
    note:
      "Checks SentencePiece resilience under messy spacing, stripped French accents, and noisy punctuation.",
    a: "La batterie du téléphone se décharge très rapidement en hiver.",
    b: "  la   batterie  du  telephone   se   decharge   vite   quand  il  fait  froid !!!  ",
    c: "Le forfait mensuel inclut cinquante gigaoctets de données mobiles en itinérance.",
  },
  {
    id: "ja-zh-script-bridge",
    label: "6. JA Query -> ZH True Match vs JA Trap",
    usePrefix: true,
    note:
      "Tests CJK semantic transfer across Japanese and Chinese without falling for surface Japanese script overlap.",
    a: "オンライン決済で二重請求が発生した場合の返金手続きは？",
    b: "如果同一笔订单因网络重试发生重复扣款，请联系客服提供两笔交易流水号，核实后将原路退回多余款项。",
    c: "オンラインストアの会員ランクに応じて、毎月の購入金額に応じたポイント還元率が変動します。",
  },
]);

export const MULTIMODEL_PRESETS = Object.freeze([
  {
    id: "cross-lingual-battery",
    label: "1. Multilingual Battery & Warranty Traps",
    query: "Why is my phone battery swelling and is it safe to puncture?",
    candidates: [
      {
        id: "C1-DE",
        lang: "DE",
        relevant: true,
        role: "True answer (German)",
        text:
          "Ein aufgeblähter Akku entsteht durch Gasbildung bei Elektrolytzersetzung. Niemals einstechen — sofort ausschalten und fachgerecht entsorgen.",
      },
      {
        id: "C2-EN",
        lang: "EN",
        relevant: false,
        role: "Keyword trap (English)",
        text:
          "Phone battery calibration resets the percentage gauge by charging to 100% and draining safely during normal daily use.",
      },
      {
        id: "C3-JA",
        lang: "JA",
        relevant: true,
        role: "True answer (Japanese)",
        text:
          "電池の膨張は内部ガスの蓄積によるものです。穴を開けると発火する恐れがあるため、使用を中止して修理窓口へお持ちください。",
      },
      {
        id: "C4-FR",
        lang: "FR",
        relevant: false,
        role: "Warranty distractor (French)",
        text:
          "La garantie standard couvre deux ans pour les défauts de fabrication matérielle, hors usure normale.",
      },
      {
        id: "C5-ES",
        lang: "ES",
        relevant: false,
        role: "Charging distractor (Spanish)",
        text: "La carga rápida inalámbrica alcanza quince vatios con adaptadores certificados Qi.",
      },
    ],
  },
  {
    id: "long-tail-runbook",
    label: "2. Long-Context Policy Buried in Boilerplate",
    query: "What is the exact maximum retention period for EU audit logs?",
    candidates: [
      {
        id: "C1-FR",
        lang: "FR",
        relevant: true,
        role: "Buried clause (French >350 tok)",
        text: `${
          "Note générale de conformité sur l'infrastructure cloud régionale, le chiffrement au repos AES-256, la gestion des accès par rôle et la surveillance continue des journaux système sans stockage de secrets en clair. "
            .repeat(
              7,
            )
        }Clause de conservation UE : les journaux d'audit de sécurité européens sont conservés exactement quatre-vingt-dix jours avant suppression irréversible.`,
      },
      {
        id: "C2-EN",
        lang: "EN",
        relevant: false,
        role: "Short keyword trap (English)",
        text:
          "Audit logs record every administrator login event and export compliance summaries for EU and US workspaces.",
      },
      {
        id: "C3-DE",
        lang: "DE",
        relevant: false,
        role: "Billing retention distractor (German)",
        text:
          "Rechnungsbelege werden gemäß steuerlicher Aufbewahrungspflicht zehn Jahre lang archiviert.",
      },
      {
        id: "C4-ZH",
        lang: "ZH",
        relevant: false,
        role: "Backup distractor (Chinese)",
        text: "每日快照默认保留十四天，并支持一键恢复至任意时间点。",
      },
    ],
  },
  {
    id: "sre-outage-multilingual",
    label: "3. SRE Database Exhaustion (EN -> ES/JA/DE)",
    query: "How do we stop Postgres connection pool saturation during traffic spikes?",
    candidates: [
      {
        id: "C1-ES",
        lang: "ES",
        relevant: true,
        role: "True answer (Spanish)",
        text:
          "Coloque PgBouncer en modo de agrupación por transacción delante de PostgreSQL y limite las conexiones máximas por microservicio.",
      },
      {
        id: "C2-EN",
        lang: "EN",
        relevant: false,
        role: "Swimming pool homonym trap",
        text:
          "The community swimming pool closes at dusk during thunderstorm warnings and reopens once lightning clears.",
      },
      {
        id: "C3-JA",
        lang: "JA",
        relevant: true,
        role: "True answer (Japanese)",
        text:
          "スパイク時のPostgreSQL接続枯渇を防ぐには、PgBouncerのトランザクションプーリングを有効にし、アプリ側の接続上限を下げてください。",
      },
      {
        id: "C4-DE",
        lang: "DE",
        relevant: false,
        role: "Disk vacuum distractor (German)",
        text:
          "Regelmäßiges Autovacuum verhindert Tabellen-Bloat und hält die B-Tree-Indizes kompakt.",
      },
    ],
  },
]);
