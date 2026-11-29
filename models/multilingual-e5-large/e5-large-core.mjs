// Pure math, E5 asymmetric prefixing ("query: " vs "passage: "), protocol ablation drift,
// cosine similarity matrix, MRR@k / nDCG@k / Recall@k evaluation, deterministic 2D PCA,
// multilingual script telemetry, 1024-d storage footprint estimator, RFC 4180 ragged-safe CSV parser,
// OWASP formula-safe CSV / JSON / Markdown export, Stage 2 BGE-reranker merge helpers, and
// curated 100-language presets for intfloat/multilingual-e5-large (Xenova/multilingual-e5-large).
// Browser-free, zero external dependencies — shared by worker.js, e5-large.js, all 5 routes, and tests.

export const UPSTREAM_MODEL = "intfloat/multilingual-e5-large";
export const ONNX_REPO = "Xenova/multilingual-e5-large";
export const BASE_ENCODER = "xlm-roberta-large";
export const ONNX_FILE = "onnx/model_quantized.onnx";
export const TASK = "feature-extraction";
export const HF_PIPELINE_TAG = "sentence-similarity";
export const LICENSE = "mit";
export const LICENSE_SPDX = "MIT";
export const ARCHITECTURE =
  "XLMRobertaModel (24 layers, 16 heads, 1,024 hidden, 4,096 FFN, 250,002 SentencePiece Unigram vocab)";
export const POOLING = "mean";
export const EMBEDDING_DIM = 1024;
export const MAX_POSITION_EMBEDDINGS = 514;
export const MAX_CONTEXT_TOKENS = 512;
export const VOCAB_SIZE = 250_002;
export const NUM_LAYERS = 24;
export const NUM_HEADS = 16;
export const INTERMEDIATE_SIZE = 4096;
export const PARAM_COUNT_M = 560;
export const WASM_DTYPE = "q8";
export const WASM_BYTES = 561_768_762; // onnx/model_quantized.onnx (?blobs=true)
export const WASM_TOKENIZER_BYTES = 17_082_660; // tokenizer.json
export const WASM_CONFIG_BYTES = 1_210; // config.json (792) + tokenizer_config.json (418)
export const WASM_TOTAL_BYTES = WASM_BYTES + WASM_TOKENIZER_BYTES + WASM_CONFIG_BYTES; // 578,852,632 B
export const WASM_SIZE_MB = 578.85;
export const QUERY_PREFIX = "query: ";
export const PASSAGE_PREFIX = "passage: ";
export const CLS_TOKEN_ID = 0; // <s>
export const PAD_TOKEN_ID = 1; // <pad>
export const SEP_TOKEN_ID = 2; // </s>
export const UNK_TOKEN_ID = 3; // <unk>

// Stage 2 Multi-Model partner: BAAI/bge-reranker-base -> Xenova/bge-reranker-base (MIT, WASM q8).
export const STAGE2_UPSTREAM_MODEL = "BAAI/bge-reranker-base";
export const STAGE2_MODEL_ID = "Xenova/bge-reranker-base";
export const STAGE2_TASK = "text-classification";
export const STAGE2_DTYPE = "q8";
export const STAGE2_ONNX_BYTES = 279_301_077; // onnx/model_quantized.onnx (?blobs=true)
export const STAGE2_TOKENIZER_BYTES = 17_098_079; // tokenizer.json
export const STAGE2_CONFIG_BYTES = 1_225; // config.json (782) + tokenizer_config.json (443)
export const STAGE2_TOTAL_BYTES = STAGE2_ONNX_BYTES + STAGE2_TOKENIZER_BYTES + STAGE2_CONFIG_BYTES; // 296,400,381 B
export const STAGE2_ONNX_SIZE_MB = 279.3;
export const STAGE2_SIZE_MB = 296.4;
export const STAGE2_LICENSE = "MIT";
export const COMBINED_PACK_SIZE_MB = 875.25;

/**
 * Format an input string according to the E5 asymmetric prefix protocol ("query: " or "passage: ").
 * Avoids double-prefixing if the text already starts with a valid E5 prefix.
 */
export function formatE5Input(text, role = "query", applyPrefix = true) {
  const clean = String(text ?? "").trim();
  if (!clean) return "";
  if (!applyPrefix) return clean;
  const prefix = role === "passage" ? PASSAGE_PREFIX : QUERY_PREFIX;
  if (/^(?:query|passage):\s*/i.test(clean)) return clean;
  return `${prefix}${clean}`;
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

/** Compute symmetric N x N pairwise cosine similarity matrix. */
export function cosineMatrix(vectors) {
  const n = vectors?.length || 0;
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
  const valid = n - nanCount;
  if (valid === 0) {
    return {
      dim: n,
      l2: 0,
      min: 0,
      max: 0,
      mean: 0,
      std: 0,
      nanCount,
      nearZeroPct: 100,
      positivePct: 0,
      histogram: bins,
      histRange: 0.25,
      topDims: [],
    };
  }
  const mean = sum / valid;
  const variance = Math.max(0, sq / valid - mean * mean);
  const std = Math.sqrt(variance);
  const histRange = Math.max(0.12, Math.abs(min), Math.abs(max));
  for (const item of indexed) {
    const ratio = (item.value + histRange) / (2 * histRange);
    const bin = Math.max(0, Math.min(15, Math.floor(ratio * 16)));
    bins[bin] += 1;
  }
  indexed.sort((a, b) => b.abs - a.abs);
  return {
    dim: n,
    l2: l2Norm(vec),
    min,
    max,
    mean,
    std,
    nanCount,
    nearZeroPct: (nearZero / valid) * 100,
    positivePct: (positive / valid) * 100,
    histogram: bins,
    histRange,
    topDims: indexed.slice(0, topN),
  };
}

/** Rank documents against a query vector by descending cosine similarity. */
export function rankByQuery(queryVec, docVecs, items = null) {
  const scored = (docVecs || []).map((vec, index) => ({
    index,
    item: items ? items[index] : null,
    score: cosineSimilarity(queryVec, vec),
  }));
  scored.sort((a, b) => (b.score - a.score) || (a.index - b.index));
  return scored.map((entry, idx) => ({ ...entry, rank: idx + 1 }));
}

/** Kendall's tau-a rank correlation across two rankings of the same document indices. */
export function kendallTauBetweenRankings(rankA, rankB) {
  const n = rankA?.length || 0;
  if (n < 2) return 1;
  const posB = new Map();
  rankB.forEach((entry, i) => posB.set(entry.index, i));
  let concordant = 0;
  let discordant = 0;
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      const bi = posB.get(rankA[i].index);
      const bj = posB.get(rankA[j].index);
      if (bi == null || bj == null) continue;
      if (bi < bj) concordant += 1;
      else if (bi > bj) discordant += 1;
    }
  }
  const pairs = (n * (n - 1)) / 2;
  return pairs > 0 ? (concordant - discordant) / pairs : 1;
}

/** Spearman rank correlation rho across two rankings of the same document indices. */
export function spearmanBetweenRankings(rankA, rankB) {
  const n = rankA?.length || 0;
  if (n < 2) return 1;
  const posB = new Map();
  rankB.forEach((entry, i) => posB.set(entry.index, i + 1));
  let sumD2 = 0;
  for (let i = 0; i < n; i++) {
    const rb = posB.get(rankA[i].index);
    if (rb == null) continue;
    const d = (i + 1) - rb;
    sumD2 += d * d;
  }
  const denom = n * (n * n - 1);
  return denom > 0 ? 1 - (6 * sumD2) / denom : 1;
}

/** Compute separation margin between relevant and distractor passages for a ranking. */
export function computeRetrievalMargin(ranked, relevantIndices) {
  const relSet = new Set(relevantIndices || []);
  let relSum = 0;
  let relCount = 0;
  let nonRelSum = 0;
  let nonRelCount = 0;
  let bestRelRank = Infinity;
  for (const r of ranked || []) {
    if (relSet.has(r.index)) {
      relSum += r.score;
      relCount += 1;
      if (r.rank < bestRelRank) bestRelRank = r.rank;
    } else {
      nonRelSum += r.score;
      nonRelCount += 1;
    }
  }
  const meanRel = relCount > 0 ? relSum / relCount : 0;
  const meanNonRel = nonRelCount > 0 ? nonRelSum / nonRelCount : 0;
  return {
    meanRel,
    meanNonRel,
    margin: meanRel - meanNonRel,
    bestRelRank: Number.isFinite(bestRelRank) ? bestRelRank : 0,
    top1Relevant: (ranked?.[0] != null) && relSet.has(ranked[0].index),
  };
}

/**
 * Compare E5's canonical protocol (Mean pooling + asymmetric "query: " / "passage: ")
 * against Unprefixed Mean, Symmetric ("query: " / "query: ") Mean, and CLS+Asymmetric pooling.
 */
export function computeProtocolAblation({
  asymQueryVec,
  asymDocVecs,
  rawQueryVec,
  rawDocVecs,
  symDocVecs,
  clsQueryVec,
  clsDocVecs,
  relevantIndices = [0],
}) {
  const asymRanked = rankByQuery(asymQueryVec, asymDocVecs);
  const rawRanked = rankByQuery(rawQueryVec, rawDocVecs);
  const symRanked = rankByQuery(asymQueryVec, symDocVecs);
  const clsRanked = rankByQuery(clsQueryVec, clsDocVecs);

  const asymMargin = computeRetrievalMargin(asymRanked, relevantIndices);
  const rawMargin = computeRetrievalMargin(rawRanked, relevantIndices);
  const symMargin = computeRetrievalMargin(symRanked, relevantIndices);
  const clsMargin = computeRetrievalMargin(clsRanked, relevantIndices);

  const queryAsymVsRawCos = cosineSimilarity(asymQueryVec, rawQueryVec);
  const queryMeanVsClsCos = cosineSimilarity(asymQueryVec, clsQueryVec);

  return {
    asymRanked,
    rawRanked,
    symRanked,
    clsRanked,
    asymMargin,
    rawMargin,
    symMargin,
    clsMargin,
    queryAsymVsRawCos,
    queryMeanVsClsCos,
    tauAsymVsRaw: kendallTauBetweenRankings(asymRanked, rawRanked),
    rhoAsymVsRaw: spearmanBetweenRankings(asymRanked, rawRanked),
    tauAsymVsCls: kendallTauBetweenRankings(asymRanked, clsRanked),
    rhoAsymVsCls: spearmanBetweenRankings(asymRanked, clsRanked),
  };
}

/** Mean Reciprocal Rank at K for a ranked result list and relevant document IDs. */
export function computeMrrAtK(ranked, relevantIds, k = 5) {
  const rel = new Set(relevantIds || []);
  const limit = Math.min(k, ranked?.length || 0);
  for (let i = 0; i < limit; i++) {
    const id = ranked[i].item?.id ?? String(ranked[i].index);
    if (rel.has(id)) return 1 / (i + 1);
  }
  return 0;
}

/** Normalized Discounted Cumulative Gain at K with binary relevance. */
export function computeNdcgAtK(ranked, relevantIds, k = 5) {
  const rel = new Set(relevantIds || []);
  const limit = Math.min(k, ranked?.length || 0);
  let dcg = 0;
  for (let i = 0; i < limit; i++) {
    const id = ranked[i].item?.id ?? String(ranked[i].index);
    if (rel.has(id)) dcg += 1 / Math.log2(i + 2);
  }
  const idealHits = Math.min(rel.size, limit);
  let idcg = 0;
  for (let i = 0; i < idealHits; i++) {
    idcg += 1 / Math.log2(i + 2);
  }
  return idcg > 0 ? dcg / idcg : 0;
}

/** Recall at K for a ranked list and relevant document IDs. */
export function computeRecallAtK(ranked, relevantIds, k = 1) {
  const rel = new Set(relevantIds || []);
  if (rel.size === 0) return 0;
  const limit = Math.min(k, ranked?.length || 0);
  let hits = 0;
  for (let i = 0; i < limit; i++) {
    const id = ranked[i].item?.id ?? String(ranked[i].index);
    if (rel.has(id)) hits += 1;
  }
  return hits / rel.size;
}

/** Evaluate MRR@K, nDCG@K, and Top-1 recall across a batch of benchmark queries. */
export function evaluateBatchQueries(queries, queryVecs, docVecs, docs, { k = 5 } = {}) {
  const rows = [];
  let mrrSum = 0;
  let ndcgSum = 0;
  let top1Hits = 0;
  const qList = queries || [];
  for (let i = 0; i < qList.length; i++) {
    const q = qList[i];
    const qVec = queryVecs[i];
    const ranked = rankByQuery(qVec, docVecs, docs);
    const mrr = computeMrrAtK(ranked, q.relevantIds, k);
    const ndcg = computeNdcgAtK(ranked, q.relevantIds, k);
    const top1Id = ranked[0]?.item?.id ?? "";
    const top1Hit = new Set(q.relevantIds || []).has(top1Id);
    mrrSum += mrr;
    ndcgSum += ndcg;
    if (top1Hit) top1Hits += 1;
    rows.push({
      queryId: q.id || `Q${i + 1}`,
      query: q.query,
      expectedIds: q.relevantIds || [],
      top1Id,
      top1Score: ranked[0]?.score ?? 0,
      top1Hit,
      mrr,
      ndcg,
    });
  }
  const n = qList.length;
  return {
    rows,
    meanMrr: n > 0 ? mrrSum / n : 0,
    meanNdcg: n > 0 ? ndcgSum / n : 0,
    top1Recall: n > 0 ? top1Hits / n : 0,
  };
}

/** Deterministic 2D PCA via centered power iteration on high-dimensional vectors. */
export function fitPca2D(vectors) {
  const n = vectors?.length || 0;
  const dim = n > 0 ? vectors[0].length : 0;
  if (n === 0 || dim === 0) {
    return {
      mean: new Float32Array(0),
      pc1: new Float32Array(0),
      pc2: new Float32Array(0),
      points: [],
      explained: 0,
    };
  }
  const mean = new Float32Array(dim);
  for (let i = 0; i < n; i++) {
    const v = vectors[i];
    for (let d = 0; d < dim; d++) mean[d] += Number(v[d]) || 0;
  }
  for (let d = 0; d < dim; d++) mean[d] /= n;

  const centered = vectors.map((v) => {
    const row = new Float32Array(dim);
    for (let d = 0; d < dim; d++) row[d] = (Number(v[d]) || 0) - mean[d];
    return row;
  });

  let totalVar = 0;
  for (const row of centered) {
    for (let d = 0; d < dim; d++) totalVar += row[d] * row[d];
  }

  function powerComponent(rows, seedOffset, orthoVec = null) {
    const vec = new Float32Array(dim);
    for (let d = 0; d < dim; d++) {
      vec[d] = Math.sin((d + 1) * (1.37 + seedOffset)) + 0.25;
    }
    if (orthoVec) {
      let proj = 0;
      for (let d = 0; d < dim; d++) proj += vec[d] * orthoVec[d];
      for (let d = 0; d < dim; d++) vec[d] -= proj * orthoVec[d];
    }
    let norm = l2Norm(vec);
    if (norm > 0) { for (let d = 0; d < dim; d++) vec[d] /= norm; }

    for (let iter = 0; iter < 24; iter++) {
      const next = new Float32Array(dim);
      for (const row of rows) {
        let dot = 0;
        for (let d = 0; d < dim; d++) dot += row[d] * vec[d];
        for (let d = 0; d < dim; d++) next[d] += dot * row[d];
      }
      if (orthoVec) {
        let proj = 0;
        for (let d = 0; d < dim; d++) proj += next[d] * orthoVec[d];
        for (let d = 0; d < dim; d++) next[d] -= proj * orthoVec[d];
      }
      norm = l2Norm(next);
      if (norm <= 1e-12) break;
      for (let d = 0; d < dim; d++) vec[d] = next[d] / norm;
    }
    return vec;
  }

  const pc1 = powerComponent(centered, 0.11, null);
  const deflated = centered.map((row) => {
    let dot = 0;
    for (let d = 0; d < dim; d++) dot += row[d] * pc1[d];
    const out = new Float32Array(dim);
    for (let d = 0; d < dim; d++) out[d] = row[d] - dot * pc1[d];
    return out;
  });
  const pc2 = powerComponent(deflated, 0.73, pc1);

  let capturedVar = 0;
  const points = centered.map((row) => {
    let x = 0;
    let y = 0;
    for (let d = 0; d < dim; d++) {
      x += row[d] * pc1[d];
      y += row[d] * pc2[d];
    }
    capturedVar += x * x + y * y;
    return { x, y };
  });

  const explained = totalVar > 1e-12 ? Math.min(1, capturedVar / totalVar) : 1;
  return { mean, pc1, pc2, points, explained };
}

/** Project a single vector into an existing 2D PCA basis. */
export function projectPca2D(vec, pca) {
  if (!pca || !pca.pc1?.length || !vec?.length) return { x: 0, y: 0 };
  const dim = Math.min(vec.length, pca.pc1.length);
  let x = 0;
  let y = 0;
  for (let d = 0; d < dim; d++) {
    const c = (Number(vec[d]) || 0) - (pca.mean[d] || 0);
    x += c * pca.pc1[d];
    y += c * pca.pc2[d];
  }
  return { x, y };
}

/** Estimate 1024-d vector index footprint across FP32, FP16, INT8, and Binary storage tiers. */
export function estimateVectorStorage(docCount) {
  const n = Math.max(1, Math.round(Number(docCount) || 1));
  const formats = [
    { label: "FP32 (Float32)", bytesPerVec: EMBEDDING_DIM * 4, ratio: 1 },
    { label: "FP16 (Float16)", bytesPerVec: EMBEDDING_DIM * 2, ratio: 2 },
    { label: "INT8 (Scalar Q8)", bytesPerVec: EMBEDDING_DIM, ratio: 4 },
    { label: "Binary (1-bit packed)", bytesPerVec: EMBEDDING_DIM / 8, ratio: 32 },
  ];
  return formats.map((f) => ({
    ...f,
    totalBytes: n * f.bytesPerVec,
    totalMB: (n * f.bytesPerVec) / 1e6,
  }));
}

/** Detect dominant Unicode script family for 100-language telemetry. */
export function detectScriptFamily(text) {
  const s = String(text ?? "");
  const counts = {
    Arabic: (s.match(/[\u0600-\u06FF]/g) || []).length,
    CJK: (s.match(/[\u3040-\u30FF\u4E00-\u9FFF]/g) || []).length,
    Hangul: (s.match(/[\uAC00-\uD7AF]/g) || []).length,
    Devanagari: (s.match(/[\u0900-\u097F]/g) || []).length,
    Cyrillic: (s.match(/[\u0400-\u04FF]/g) || []).length,
    Latin: (s.match(/[A-Za-z\u00C0-\u024F]/g) || []).length,
  };
  const nonZero = Object.entries(counts)
    .filter(([, c]) => c > 0)
    .sort((a, b) => b[1] - a[1]);
  if (!nonZero.length) return "Neutral";
  if (nonZero.length >= 2 && nonZero[1][1] >= 2 && nonZero[1][1] / nonZero[0][1] >= 0.2) {
    return `Mixed (${nonZero[0][0]}+${nonZero[1][0]})`;
  }
  return nonZero[0][0];
}

/** Lightweight multilingual token/script telemetry helper (non-inference metadata). */
export function analyzeMultilingualText(text) {
  const s = String(text ?? "");
  const chars = Array.from(s);
  const cjk = (s.match(/[\u3040-\u30FF\u4E00-\u9FFF]/g) || []).length;
  const arabic = (s.match(/[\u0600-\u06FF]/g) || []).length;
  const cyrillic = (s.match(/[\u0400-\u04FF]/g) || []).length;
  const devanagari = (s.match(/[\u0900-\u097F]/g) || []).length;
  const hangul = (s.match(/[\uAC00-\uD7AF]/g) || []).length;
  const latin = (s.match(/[A-Za-z\u00C0-\u024F]/g) || []).length;
  const estimatedTokens = Math.max(
    2,
    Math.ceil((cjk + hangul) * 1.15 + (arabic + devanagari + cyrillic) * 0.55 + latin * 0.32) + 2,
  );
  return {
    charCount: chars.length,
    scriptHint: detectScriptFamily(s),
    estimatedTokens,
  };
}

/**
 * Ragged-safe RFC 4180 CSV parser supporting embedded CRLF/LF newlines, escaped "" quotes,
 * UTF-8 BOM stripping, and ragged row lengths.
 */
export function parseRfc4180Csv(text) {
  const src = String(text ?? "").replace(/^\uFEFF/, "");
  const rows = [];
  let row = [];
  let field = "";
  let inQuotes = false;

  for (let i = 0; i < src.length; i++) {
    const ch = src[i];
    if (inQuotes) {
      if (ch === '"') {
        if (src[i + 1] === '"') {
          field += '"';
          i += 1;
        } else {
          inQuotes = false;
        }
      } else {
        field += ch;
      }
      continue;
    }

    if (ch === '"') {
      inQuotes = true;
    } else if (ch === ",") {
      row.push(field);
      field = "";
    } else if (ch === "\r") {
      if (src[i + 1] === "\n") i += 1;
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

  if (field.length > 0 || row.length > 0) {
    row.push(field);
    rows.push(row);
  }

  return rows.filter((r) => r.some((cell) => String(cell).trim() !== ""));
}

/**
 * Parse uploaded .txt, .md, .csv, or .json content into normalized passage records
 * ({ id, title, text, source }). Throws an explicit error on empty/corrupt inputs.
 */
export function parseUploadedDocuments(
  rawText,
  filename = "upload.txt",
  { splitBlocks = true, maxItems = 120 } = {},
) {
  const clean = String(rawText ?? "").replace(/^\uFEFF/, "");
  const lower = String(filename || "").toLowerCase();
  if (!clean.trim()) {
    throw new Error(`"${filename}" contains no readable text.`);
  }

  const out = [];
  if (lower.endsWith(".json")) {
    let parsed;
    try {
      parsed = JSON.parse(clean);
    } catch (err) {
      throw new Error(`Invalid JSON in "${filename}": ${err?.message || err}`);
    }
    const items = Array.isArray(parsed)
      ? parsed
      : Array.isArray(parsed?.documents)
      ? parsed.documents
      : Array.isArray(parsed?.passages)
      ? parsed.passages
      : Array.isArray(parsed?.items)
      ? parsed.items
      : [parsed];
    for (let i = 0; i < items.length && out.length < maxItems; i++) {
      const it = items[i];
      if (typeof it === "string") {
        const txt = it.trim();
        if (txt) {
          out.push({ id: `JSON-${i + 1}`, title: `Item ${i + 1}`, text: txt, source: filename });
        }
      } else if (it && typeof it === "object") {
        const txt = String(it.text ?? it.passage ?? it.body ?? it.content ?? "").trim();
        if (!txt) continue;
        const id = String(it.id ?? `JSON-${i + 1}`).trim();
        const title = String(it.title ?? it.lang ?? id).trim();
        out.push({ id, title, text: txt, source: filename });
      }
    }
  } else if (lower.endsWith(".csv")) {
    const rows = parseRfc4180Csv(clean);
    if (!rows.length) throw new Error(`CSV "${filename}" had no rows.`);
    const header = rows[0].map((c) => c.trim().toLowerCase());
    const textCol = header.findIndex((h) => /^(text|passage|body|content|doc|sentence)$/.test(h));
    const titleCol = header.findIndex((h) => /^(title|lang|language|topic|name)$/.test(h));
    const idCol = header.findIndex((h) => /^(id|doc_id|key)$/.test(h));
    const hasHeader = textCol >= 0 || titleCol >= 0 || idCol >= 0;
    const startIdx = hasHeader ? 1 : 0;

    for (let r = startIdx; r < rows.length && out.length < maxItems; r++) {
      const cells = rows[r];
      const fallbackIdx = cells.reduce(
        (bestIdx, val, idx, arr) =>
          String(val || "").trim().length > String(arr[bestIdx] || "").trim().length
            ? idx
            : bestIdx,
        0,
      );
      const txtIdx = textCol >= 0 && textCol < cells.length ? textCol : fallbackIdx;
      const txt = String(cells[txtIdx] ?? "").trim();
      if (!txt) continue;
      const id = idCol >= 0 && cells[idCol]?.trim() ? cells[idCol].trim() : `CSV-${out.length + 1}`;
      const title = titleCol >= 0 && cells[titleCol]?.trim() ? cells[titleCol].trim() : id;
      out.push({ id, title, text: txt, source: filename });
    }
  } else {
    const blocks = splitBlocks ? clean.split(/\r?\n\s*\r?\n+/) : [clean];
    const chunks = blocks.length === 1 && splitBlocks && clean.includes("\n")
      ? clean.split(/\r?\n+/)
      : blocks;
    for (let i = 0; i < chunks.length && out.length < maxItems; i++) {
      const raw = chunks[i].replace(/^#+\s*/gm, "").trim();
      if (!raw) continue;
      const m = raw.match(/^\[([^\]]+)\]\s*([\s\S]+)$/);
      out.push({
        id: m ? m[1].trim() : `DOC-${out.length + 1}`,
        title: m ? m[1].trim() : `${filename} #${out.length + 1}`,
        text: m ? m[2].trim() : raw,
        source: filename,
      });
    }
  }

  if (!out.length) {
    throw new Error(`No non-empty text passages found in "${filename}".`);
  }
  return out;
}

// ── OWASP Formula-Safe CSV + Provenance JSON + Markdown Export ───────────────

const FORMULA_PREFIX_RE = /^[ \t\r\n]*[=+\-@\t\r]/;

export function escapeCsvCell(value) {
  let s = value == null ? "" : String(value);
  if (FORMULA_PREFIX_RE.test(s)) {
    s = "'" + s;
  }
  if (s.includes('"') || s.includes(",") || s.includes("\n") || s.includes("\r")) {
    return '"' + s.replaceAll('"', '""') + '"';
  }
  return s;
}

export function formatExportCsv(rows, columns) {
  const cols = Array.isArray(columns) ? columns : [];
  const header = `${cols.map(escapeCsvCell).join(",")}\r\n`;
  if (!Array.isArray(rows) || !rows.length) return header;
  const body = rows
    .map((row) => cols.map((col) => escapeCsvCell(row?.[col] ?? "")).join(","))
    .join("\r\n");
  return `${header}${body}\r\n`;
}

export function formatExportJson(payload) {
  return JSON.stringify(
    {
      upstreamModel: UPSTREAM_MODEL,
      onnxRepo: ONNX_REPO,
      baseEncoder: BASE_ENCODER,
      task: TASK,
      license: LICENSE_SPDX,
      pooling: POOLING,
      dim: EMBEDDING_DIM,
      maxContextTokens: MAX_CONTEXT_TOKENS,
      dtype: WASM_DTYPE,
      sizeMB: WASM_SIZE_MB,
      exportedAt: new Date().toISOString(),
      ...(payload && typeof payload === "object" ? payload : {}),
    },
    null,
    2,
  );
}

function escapeMdCell(value) {
  return String(value ?? "").replace(/\|/g, "\\|").replace(/\r?\n/g, " ").trim();
}

export function formatExportMarkdown(title, metaLines = [], columns = [], rows = []) {
  const lines = [
    `# ${title || "Multilingual E5 Large Export"}`,
    "",
    `- **Upstream model:** \`${UPSTREAM_MODEL}\``,
    `- **ONNX artifact:** \`${ONNX_REPO}\` (${WASM_DTYPE}, ${WASM_SIZE_MB} MB WASM, ${LICENSE_SPDX})`,
    ...metaLines.map((line) => `- ${line}`),
    "",
  ];
  if (columns.length) {
    lines.push(`| ${columns.map(escapeMdCell).join(" | ")} |`);
    lines.push(`| ${columns.map(() => "---").join(" | ")} |`);
    for (const row of rows) {
      lines.push(`| ${columns.map((c) => escapeMdCell(row?.[c] ?? "")).join(" | ")} |`);
    }
    lines.push("");
  }
  return lines.join("\n");
}

/**
 * Merge Stage 1 Multilingual E5 Large dense shortlist with Stage 2 BGE-reranker-base
 * cross-encoder logits, returning rows sorted by Stage 2 logit with rank shift deltas.
 */
export function mergeStage2Rerank(shortlist, rerankRes) {
  const s1List = Array.isArray(shortlist) ? shortlist : [];
  const s2Results = Array.isArray(rerankRes?.results) ? rerankRes.results : [];
  const classNames = Array.isArray(rerankRes?.classNames) && rerankRes.classNames.length
    ? rerankRes.classNames
    : ["LABEL_0"];

  const joined = s1List.map((entry, idx) => {
    const s2 = s2Results[idx] || {};
    const logit = Number.isFinite(Number(s2.logit)) ? Number(s2.logit) : 0;
    const prob = Number.isFinite(Number(s2.prob)) ? Number(s2.prob) : 0;
    const lexical = Number.isFinite(Number(s2.lexical)) ? Number(s2.lexical) : 0;
    return {
      id: entry.item?.id ?? `D${entry.index + 1}`,
      title: entry.item?.title ?? `Doc ${entry.index + 1}`,
      lang: entry.item?.lang ?? detectScriptFamily(entry.item?.text || ""),
      text: entry.item?.text ?? "",
      relevant: Boolean(entry.item?.relevant),
      stage1Rank: entry.rank,
      e5Cosine: entry.score,
      rerankLogit: logit,
      rerankProb: prob,
      lexicalOverlap: lexical,
      classNames,
    };
  });

  const sorted = [...joined].sort((a, b) =>
    (b.rerankLogit - a.rerankLogit) || (a.stage1Rank - b.stage1Rank)
  );
  return sorted.map((row, idx) => ({
    ...row,
    stage2Rank: idx + 1,
    rankDelta: row.stage1Rank - (idx + 1),
  }));
}

// ── Curated 100-Language Presets ─────────────────────────────────────────────

export const OVERVIEW_PRESETS = [
  {
    id: "global-culinary",
    label: "🇫🇷→🌍 Cross-Lingual Culinary & Travel",
    query: "Comment préparer une omelette baveuse sans la brûler ?",
    passages: [
      "[EN-Egg] Beat the eggs gently, cook over low heat with butter, and fold while the center stays softly set.",
      "[ES-Tortilla] Para hacer una tortilla jugosa, bate los huevos y cuájalos a fuego suave sin resecar.",
      "[JA-Tamago] 卵を溶きほぐし、弱火のフライパンで半熟のうちに手早く折りたたむのがコツです。",
      "[DE-Rad] Einen platten Fahrradreifen repariert man am besten mit einem Flickzeug und sauberem Schleifpapier.",
      "[AR-Geo] تقع مدينة كانبيرا في داخل أستراليا وهي العاصمة الرسمية للبلاد منذ عام 1913.",
      "[ZH-Dog] 每天带狗散步的时间取决于犬种体型、年龄与日常体能消耗。",
    ],
  },
  {
    id: "cloud-security",
    label: "🇪🇸→🌍 Zero-Egress Browser Security",
    query: "¿Cómo almacenar tokens de sesión de forma segura sin enviar datos fuera del navegador?",
    passages: [
      "[EN-Auth] Keep credentials inside in-memory worker closures or Origin Private File System, and validate signatures locally.",
      "[FR-Cache] Les jetons d'accès ne doivent jamais être exposés aux scripts tiers ni transmis hors du bac à sable local.",
      "[DE-WebGPU] Die WebGPU-Adapterprüfung ermittelt, ob hardwarebeschleunigte Gleitkommakernel auf dem Gerät verfügbar sind.",
      "[KO-Season] 서울의 가을 단풍은 10월 말부터 11월 초 사이에 가장 아름답게 물듭니다.",
      "[PT-Food] Cozinhe o arroz em caldo de legumes com açafrão até os grãos ficarem macios.",
      "[HI-Train] दिल्ली से जयपुर की सुबह की एक्सप्रेस ट्रेन सुबह छह बजे रवाना होती है।",
    ],
  },
  {
    id: "medical-triage",
    label: "🇩🇪→🌍 Multilingual Clinical FAQ",
    query:
      "Welche Symptome deuten auf eine saisonale Pollenallergie statt einer Virusinfektion hin?",
    passages: [
      "[EN-Allergy] Itchy eyes, clear watery nasal discharge, and sneezing without fever typically indicate seasonal allergic rhinitis.",
      "[FR-Rhinite] Les démangeaisons oculaires sans fièvre orientent plutôt vers une rhinite allergique au pollen.",
      "[ES-Fiebre] Una fiebre alta repentina acompañada de dolor muscular suele ser característica de una infección viral.",
      "[JA-Sleep] 深い睡眠を増やすには、就寝一時間前に画面の光を控えて室温を涼しく保つことが有効です。",
      "[RU-Solar] Фотоэлектрические панели преобразуют солнечный свет в постоянный электрический ток.",
      "[IT-Pasta] Cuocere la pasta al dente in acqua salata bollente per nove minuti esatti.",
    ],
  },
  {
    id: "climate-grid",
    label: "🇯🇵→🌍 Grid Storage & Renewables",
    query: "風力や太陽光などの変動性再生可能エネルギーを電力網で安定させる蓄電技術とは？",
    passages: [
      "[EN-BESS] Utility-scale lithium-iron-phosphate battery parks absorb midday solar peaks and discharge during evening demand.",
      "[DE-Netz] Pumpspeicherkraftwerke und Großbatterien gleichen Frequenzschwankungen bei starkem Windangebot aus.",
      "[ES-Solar] Los inversores formadores de red ayudan a mantener la inercia sintética cuando cae la generación térmica.",
      "[FR-Cuisine] La fermentation lente du levain développe des arômes complexes et améliore la digestibilité du pain.",
      "[AR-Books] تضم المكتبة الوطنية مخطوطات تاريخية تعود إلى القرن الرابع عشر الميلادي.",
      "[EN-Music] Tuners measure the fundamental frequency in hertz to check whether a guitar string is sharp or flat.",
    ],
  },
];

export const BASICS_PRESETS = [
  {
    id: "prefix-asymmetry",
    label: "FR→EN/DE/JA Protocol Ablation",
    query: "Comment réinitialiser un mot de passe oublié en toute sécurité ?",
    passages: [
      "Send a short-lived signed reset link to the verified email address and invalidate active refresh sessions.",
      "Ein zeitlich begrenzter Bestätigungslink per E-Mail erlaubt das sichere Zurücksetzen des Passworts.",
      "パスワードを忘れた場合は、有効期限付きの認証リンクを登録メールに送信して再設定します。",
      "Bake sourdough bread at 230 degrees Celsius inside a preheated cast-iron Dutch oven for twenty minutes.",
      "Die Hauptstadt von Australien heißt Canberra und liegt zwischen Sydney und Melbourne.",
    ],
  },
  {
    id: "cross-script-tech",
    label: "ES→ZH/AR/EN Semantic Drift",
    query: "¿Por qué la cuantización INT8 reduce el peso de un modelo ONNX en el navegador?",
    passages: [
      "Quantizing 32-bit floating-point weights to 8-bit integers cuts download size roughly 4x for WebAssembly execution.",
      "将32位浮点权重定量化为8位整数，可将浏览器下载体积缩减约四倍并加快WASM推理。",
      "تقلل عملية التكميم من دقة 32 بت إلى 8 بت حجم ملفات الشبكة العصبية بأربعة أضعاف تقريباً في المتصفح.",
      "Plant tomatoes after the last spring frost in well-drained soil with at least six hours of sun.",
      "Le train à grande vitesse relie Paris à Lyon en moins de deux heures.",
    ],
  },
  {
    id: "short-vs-passage",
    label: "JA→EN/FR Asymmetric Prefix Test",
    query: "ブラウザのIndexedDBとCache Storageの違い",
    passages: [
      "Cache Storage stores HTTP Request/Response pairs for offline assets, while IndexedDB persists structured records and byte chunks.",
      "Cache Storage met en cache des réponses HTTP pour le mode hors ligne, tandis qu'IndexedDB stocke des objets structurés.",
      "Les batteries lithium-soufre visent une densité énergétique plus élevée pour l'aviation légère.",
      "El partido de fútbol se pospuso por lluvia intensa en el estadio.",
      "Mount Fuji is the tallest mountain in Japan at 3,776 meters.",
    ],
  },
];

export const PRACTICAL_PRESETS = [
  {
    id: "global-support-kb",
    label: "100-Lang SaaS Support KB (8 docs)",
    docs: [
      {
        id: "KB-01",
        title: "EN · SSO SAML Rotation",
        text:
          "To rotate an expired SAML IdP certificate without downtime, upload the secondary X.509 certificate first and switch primary status after propagation.",
      },
      {
        id: "KB-02",
        title: "ES · Recuperación MFA",
        text:
          "Si un usuario pierde su dispositivo de autenticación en dos pasos, el administrador puede emitir un código de respaldo de un solo uso válido por 15 minutos.",
      },
      {
        id: "KB-03",
        title: "DE · Rechnungs-PDF Export",
        text:
          "Monatliche Rechnungen im PDF-Format inklusive Umsatzsteuer-Identifikationsnummer lassen sich unter Abrechnung automatisch per E-Mail zustellen.",
      },
      {
        id: "KB-04",
        title: "FR · Limitation de débit API",
        text:
          "Les appels API dépassant 120 requêtes par minute reçoivent un code HTTP 429 avec l'en-tête Retry-After indiquant le délai d'attente.",
      },
      {
        id: "KB-05",
        title: "JA · Webhook 署名検証",
        text:
          "Webhookのペイロードが改ざんされていないか確認するには、X-SignatureヘッダーをHMAC-SHA256で検証してください。",
      },
      {
        id: "KB-06",
        title: "ZH · 本地模型缓存清理",
        text:
          "当浏览器提示存储空间不足时，可在模型设置中单独清除 transformers-cache 以释放数百兆字节本地配额。",
      },
      {
        id: "KB-07",
        title: "PT · Exportação CSV Segura",
        text:
          "As exportações CSV escapam células iniciadas por sinais de igual, mais ou arroba para evitar injeção de fórmulas em planilhas.",
      },
      {
        id: "KB-08",
        title: "AR · نسخ احتياطي مشفر",
        text:
          "يتم تشفير النسخ الاحتياطية للمساحات المحلية بمفتاح AES-GCM قبل حفظها في نظام الملفات الخاص بالأصل.",
      },
    ],
    queries: [
      {
        id: "Q1",
        query: "How do I replace an expiring SAML certificate safely?",
        relevantIds: ["KB-01"],
      },
      {
        id: "Q2",
        query: "Comment éviter les erreurs 429 quand notre script appelle trop vite l'API ?",
        relevantIds: ["KB-04"],
      },
      {
        id: "Q3",
        query: "Employee lost their 2FA phone — how to issue a temporary backup code?",
        relevantIds: ["KB-02"],
      },
      {
        id: "Q4",
        query: "How to verify webhook payload authenticity with HMAC?",
        relevantIds: ["KB-05"],
      },
      {
        id: "Q5",
        query: "Wo kann ich monatliche Steuerrechnungen automatisch herunterladen?",
        relevantIds: ["KB-03"],
      },
    ],
  },
  {
    id: "research-abstracts",
    label: "Multilingual AI Policy Docs (6 docs)",
    docs: [
      {
        id: "POL-1",
        title: "EN · Local-First Inference",
        text:
          "Running quantized transformer embeddings in WebAssembly guarantees user documents never leave the origin sandbox.",
      },
      {
        id: "POL-2",
        title: "DE · Datenschutz-Folgenabschätzung",
        text:
          "Lokale KI-Verarbeitung im Browser vermeidet Drittlandtransfers personenbezogener Daten gemäß DSGVO.",
      },
      {
        id: "POL-3",
        title: "FR · Souveraineté des données",
        text:
          "L'exécution hors ligne via Service Worker permet aux cliniques d'analyser des comptes rendus sans connexion externe.",
      },
      {
        id: "POL-4",
        title: "ES · Auditoría de Sesgos",
        text:
          "La evaluación periódica en múltiples idiomas detecta caídas de recuperación en lenguas de bajos recursos.",
      },
      {
        id: "POL-5",
        title: "JA · コンテキスト長制限",
        text:
          "512トークンを超える長文は切り捨てられるため、検索インデックス作成前に段落単位で分割する必要があります。",
      },
      {
        id: "POL-6",
        title: "KO · 재순위화 파이프라인",
        text: "1단계 밀집 검색으로 상위 후보를 추린 뒤 2단계 교차 인코더로 정밀도를 높입니다.",
      },
    ],
    queries: [
      {
        id: "P1",
        query: "Why does browser-only inference simplify GDPR compliance?",
        relevantIds: ["POL-2", "POL-1"],
      },
      { id: "P2", query: "What happens if a document exceeds 512 tokens?", relevantIds: ["POL-5"] },
      {
        id: "P3",
        query: "Two-stage retrieval plus cross-encoder reranking architecture",
        relevantIds: ["POL-6"],
      },
    ],
  },
];

export const TAIL_OVERFLOW_LONG_PASSAGE =
  "Historical note on maritime navigation and ocean currents: " +
  Array.from(
    { length: 42 },
    (_, i) =>
      `Section ${
        i + 1
      }: coastal tide tables, barometric readings, and dead-reckoning logs were recorded before satellite positioning existed.`,
  ).join(" ") +
  " CRITICAL FINAL CLAUSE: The browser WebAssembly heap limit requires releasing unused ONNX Runtime sessions explicitly via pipe.dispose().";

export const WILD_PROBES = [
  {
    id: "cross-script-eq",
    label: "1. Cross-Script Equivalence (EN→JA/AR)",
    category: "Cross-Lingual",
    usePrefixOnA: true,
    compareNativeA: "新しいブラウザタブでローカルAIモデルがオフライン動作します。",
    textA: "The local AI model runs offline inside the browser tab with no server.",
    textB: "ネットワーク接続がなくても、ブラウザのタブ内でAIモデルがローカル実行されます。",
    textC: "The local bakery opens at six in the morning with fresh croissants and espresso.",
    note:
      "Tests semantic alignment between English query and Japanese paraphrase vs fluent English distractor.",
  },
  {
    id: "negation-trap",
    label: "2. Negation Blindspot (Without vs Requires)",
    category: "Negation",
    usePrefixOnA: true,
    textA: "A browser app that works completely offline without sending data to cloud APIs",
    textB: "Client-side WebAssembly execution keeps all user documents private on the device.",
    textC:
      "A browser app that sends every user document to remote cloud APIs and requires internet.",
    note:
      "Bi-encoders often over-reward shared vocabulary ('browser app', 'cloud APIs') over logical negation.",
  },
  {
    id: "entity-swap",
    label: "3. Entity / Country Swap (FR→ES)",
    category: "Entity Sensitivity",
    usePrefixOnA: true,
    textA: "Quelle est la capitale de l'Australie ?",
    textB: "La capital oficial de Australia es Canberra desde 1913.",
    textC: "La ciudad más poblada de Australia es Sídney, famosa por su ópera.",
    note: "Canberra (factual answer) vs Sydney (high-frequency entity co-occurrence distractor).",
  },
  {
    id: "lexical-foil",
    label: "4. Lexical Overlap Foil (Apple Fruit vs Tech)",
    category: "Polysemy",
    usePrefixOnA: true,
    textA: "How to prune an apple tree in late winter for better fruit yield",
    textB:
      "Trim dormant orchard branches before spring buds swell to improve sunlight and harvest.",
    textC: "Apple announced faster neural engine cores in its latest silicon MacBook lineup.",
    note: "True orchard synonym with zero shared words vs exact keyword 'Apple' in a tech context.",
  },
  {
    id: "mixed-script-code",
    label: "5. Mixed Script + Technical Identifiers",
    category: "SentencePiece 250k",
    usePrefixOnA: true,
    textA: "TypeError in ONNX Runtime WebAssembly when allocating Float32Array buffer",
    textB: "WASMメモリ不足により Float32Array バッファの確保に失敗しました。",
    textC: "El cultivo de trigo de invierno requiere precipitaciones moderadas en primavera.",
    note:
      "Measures 250,002-vocab SentencePiece tokenization across mixed Latin code tokens + Japanese.",
  },
  {
    id: "cliff-512",
    label: "6. 512-Token Truncation Cliff",
    category: "Context Limit",
    usePrefixOnA: true,
    textA: "How do I explicitly release unused ONNX Runtime sessions in browser WebAssembly?",
    textB:
      "Call pipe.dispose() inside an async worker queue to free WebAssembly memory after inference.",
    textC: TAIL_OVERFLOW_LONG_PASSAGE,
    note:
      "Passage C hides the exact answer past token 512 (>514 max_position_embeddings) where XLM-R truncates it.",
  },
];

export const MULTIMODEL_PRESETS = [
  {
    id: "mm-cross-rerank",
    label: "🇫🇷→🌍 Passwordless Auth (Lexical Trap)",
    query: "Comment activer l'authentification sans mot de passe avec empreinte biométrique ?",
    documents: [
      {
        id: "D1",
        lang: "English",
        title: "WebAuthn Passkeys Guide",
        relevant: true,
        text:
          "Register a WebAuthn passkey bound to Face ID or fingerprint hardware so users sign in without typing a password.",
      },
      {
        id: "D2",
        lang: "Deutsch",
        title: "Passwort-Richtlinie (Lexical Trap)",
        relevant: false,
        text:
          "Das Passwort muss mindestens zwölf Zeichen lang sein und alle neunzig Tage ohne Ausnahmen geändert werden.",
      },
      {
        id: "D3",
        lang: "Español",
        title: "Llaves de Acceso FIDO2",
        relevant: true,
        text:
          "Las llaves criptográficas FIDO2 permiten iniciar sesión mediante biometría local y eliminan las contraseñas compartidas.",
      },
      {
        id: "D4",
        lang: "日本語",
        title: "生体認証パスキー設定",
        relevant: true,
        text:
          "端末の指紋センサーや顔認証と連携したパスキーを登録すると、パスワード入力なしでログインできます。",
      },
      {
        id: "D5",
        lang: "Français",
        title: "Journal d'authentification (False Friend)",
        relevant: false,
        text:
          "Le mot de passe temporaire d'authentification expire après dix minutes si l'administrateur active la rotation forcée.",
      },
      {
        id: "D6",
        lang: "Italiano",
        title: "Backup Database",
        relevant: false,
        text:
          "Eseguire la replica notturna del database relazionale su un volume cifrato separato.",
      },
    ],
  },
  {
    id: "mm-gpu-fallback",
    label: "🇪🇸→🌍 WebGPU Adapter Fallback",
    query: "¿Qué hacer si navigator.gpu existe pero no hay adaptador WebGPU disponible?",
    documents: [
      {
        id: "D1",
        lang: "English",
        title: "Real Adapter Probe",
        relevant: true,
        text:
          "Always await navigator.gpu.requestAdapter() — if it returns null in headless or driver-blocked browsers, fall back cleanly to CPU WASM.",
      },
      {
        id: "D2",
        lang: "Français",
        title: "Repli WebAssembly honnête",
        relevant: true,
        text:
          "Lorsqu'aucun adaptateur GPU n'est détecté, l'application bascule sur le moteur WebAssembly q8 ou affiche un état non pris en charge.",
      },
      {
        id: "D3",
        lang: "Deutsch",
        title: "WebGPU Shader Compilation",
        relevant: false,
        text:
          "Compute-Shader in WGSL beschleunigen Matrixmultiplikationen auf dedizierten Grafikkarten erheblich.",
      },
      {
        id: "D4",
        lang: "中文",
        title: "模型缓存配额管理",
        relevant: false,
        text: "使用 navigator.storage.estimate() 检查浏览器可用配额，避免缓存大文件导致逐出。",
      },
      {
        id: "D5",
        lang: "Español",
        title: "Tabla de precios GPU (Trap)",
        relevant: false,
        text:
          "Las tarjetas gráficas dedicadas en la nube tienen tarifas por hora distintas según la región.",
      },
      {
        id: "D6",
        lang: "Português",
        title: "Detecção de Hardware",
        relevant: true,
        text:
          "Verificar apenas 'gpu' in navigator não basta; é preciso testar requestAdapter() para evitar travamentos na inicialização.",
      },
    ],
  },
  {
    id: "mm-medical-negation",
    label: "🇩🇪→🌍 Cold vs Allergy Differentiation",
    query: "Wann spricht klarer Schnupfen ohne Fieber für eine Allergie statt Erkältung?",
    documents: [
      {
        id: "D1",
        lang: "English",
        title: "Allergic Rhinitis Criteria",
        relevant: true,
        text:
          "Sudden sneezing fits, itchy eyes, and clear watery nasal discharge without fever point toward pollen allergy rather than a viral cold.",
      },
      {
        id: "D2",
        lang: "Español",
        title: "Resfriado Viral Común",
        relevant: false,
        text:
          "Un resfriado común suele comenzar con dolor de garganta, cansancio y febrícula durante los primeros tres días.",
      },
      {
        id: "D3",
        lang: "Français",
        title: "Rhinite allergique saisonnière",
        relevant: true,
        text:
          "Un écoulement nasal clair accompagné de démangeaisons oculaires sans fièvre est typique d'une réaction allergique.",
      },
      {
        id: "D4",
        lang: "日本語",
        title: "花粉症の特徴",
        relevant: true,
        text:
          "発熱がなく透明な鼻水と目のかゆみが続く場合は、風邪ではなく花粉症などのアレルギー性鼻炎が疑われます。",
      },
      {
        id: "D5",
        lang: "Deutsch",
        title: "Fiebersenkende Hausmittel (Trap)",
        relevant: false,
        text:
          "Bei hohem Fieber über 39 Grad und Schüttelfrost bei einer Erkältung sollte ärztlicher Rat eingeholt werden.",
      },
      {
        id: "D6",
        lang: "English",
        title: "Vitamin C Nutrition",
        relevant: false,
        text: "Citrus fruits and bell peppers supply daily vitamin C for general dietary balance.",
      },
    ],
  },
];
