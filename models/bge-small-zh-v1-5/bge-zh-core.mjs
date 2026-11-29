// Pure math, CLS vs Mean drift metrics, cosine matrix, MRR@k / nDCG@k evaluation,
// deterministic 2D PCA, CJK script & WordPiece telemetry, RFC 4180 ragged-safe CSV parsing,
// OWASP formula-safe CSV / JSON / Markdown export, Stage 2 translation merge helpers,
// and curated Chinese/bilingual presets for BAAI/bge-small-zh-v1.5 (Xenova/bge-small-zh-v1.5).
// Browser-free, zero external dependencies — shared by worker.js, bge-zh.js, all 5 routes, and tests.

export const UPSTREAM_MODEL = "BAAI/bge-small-zh-v1.5";
export const ONNX_REPO = "Xenova/bge-small-zh-v1.5";
export const ONNX_REVISION = "75c43b069aac4d136ba6bc1122f995fedcfd2781";
export const ONNX_FILE = "onnx/model_quantized.onnx";
export const TASK = "feature-extraction";
export const HF_PIPELINE_TAG = "sentence-similarity";
export const LICENSE = "mit";
export const LICENSE_SPDX = "MIT";
export const ARCHITECTURE =
  "BertModel (4 layers, 8 heads, 512 hidden, 2,048 FFN, 21,128 WordPiece vocab)";
export const POOLING = "cls";
export const EMBEDDING_DIM = 512;
export const MAX_CONTEXT_TOKENS = 512;
export const VOCAB_SIZE = 21128;
export const NUM_LAYERS = 4;
export const NUM_HEADS = 8;
export const INTERMEDIATE_SIZE = 2048;
export const PARAM_COUNT_M = 24;
export const WASM_DTYPE = "q8";
export const WASM_BYTES = 24_010_842;
export const WASM_SUPPORT_BYTES = 440_333;
export const WASM_TOTAL_BYTES = WASM_BYTES + WASM_SUPPORT_BYTES;
export const WASM_SIZE_MB = 24.45;
export const QUERY_INSTRUCTION = "为这个句子生成表示以用于检索相关文章：";
export const CLS_TOKEN_ID = 101;
export const SEP_TOKEN_ID = 102;
export const UNK_TOKEN_ID = 100;

// Stage 2 Multi-Model partner: Helsinki-NLP/opus-mt-zh-en (Xenova/opus-mt-zh-en, 113.11 MB q8 WASM).
export const TRANSLATOR_UPSTREAM = "Helsinki-NLP/opus-mt-zh-en";
export const TRANSLATOR_MODEL = "Xenova/opus-mt-zh-en";
export const TRANSLATOR_DTYPE = "q8";
export const TRANSLATOR_SIZE_MB = 113.11;
export const TRANSLATOR_LICENSE = "CC-BY-4.0";
export const COMBINED_PIPELINE_MB = 137.56;

const TRAD_HINT_CHARS = new Set([
  ..."學習電腦網絡軟體硬體語言翻譯數據資料開發設計實際應用環境系統測試瀏覽器模型訓練計算機處理時間問題經濟社會國家歷史文化藝術電影音樂傳統繁體簡體閱讀書寫語義結構變化強調觀察實驗結果記錄輸出輸入離線緩存檢索向量優化推論"
    .split(""),
]);
const SIMP_HINT_CHARS = new Set([
  ..."学习电脑网络软件硬件语言翻译数据资料开发设计实际应用环境系统测试浏览器模型训练计算机处理时间问题经济社会国家历史文化艺术电影音乐传统繁体简体阅读书写语义结构变化强调观察实验结果记录输出输入离线缓存检索向量优化推论"
    .split(""),
]);

/** Format a retrieval query with BAAI/bge-small-zh-v1.5's canonical Chinese instruction when enabled. */
export function formatQuery(query, useInstruction = true) {
  const clean = String(query ?? "").trim();
  if (!clean) return "";
  if (!useInstruction) return clean;
  if (clean.startsWith(QUERY_INSTRUCTION)) return clean;
  return `${QUERY_INSTRUCTION}${clean}`;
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
  const histRange = Math.max(0.15, Math.abs(min), Math.abs(max));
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
 * Compare BGE's trained CLS pooling against mismatched Mean pooling on identical vectors:
 * returns per-pooling retrieval margin, Top-1 accuracy, vector cosine drift, and Kendall/Spearman rank agreement.
 */
export function computeClsVsMeanDrift(
  clsQueryVec,
  clsDocVecs,
  meanQueryVec,
  meanDocVecs,
  relevantIndices = [0],
) {
  const clsRanked = rankByQuery(clsQueryVec, clsDocVecs);
  const meanRanked = rankByQuery(meanQueryVec, meanDocVecs);
  const clsMargin = computeRetrievalMargin(clsRanked, relevantIndices);
  const meanMargin = computeRetrievalMargin(meanRanked, relevantIndices);
  const queryVecCos = cosineSimilarity(clsQueryVec, meanQueryVec);
  const docDrift = (clsDocVecs || []).map((v, i) => cosineSimilarity(v, meanDocVecs?.[i] || []));
  const meanDocCos = docDrift.length > 0
    ? docDrift.reduce((a, b) => a + b, 0) / docDrift.length
    : 0;

  return {
    clsRanked,
    meanRanked,
    clsMargin,
    meanMargin,
    marginDelta: clsMargin.margin - meanMargin.margin,
    queryVecCos,
    meanDocCos,
    docDrift,
    kendallTau: kendallTauBetweenRankings(clsRanked, meanRanked),
    spearmanRho: spearmanBetweenRankings(clsRanked, meanRanked),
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
      let dot = 0;
      for (let d = 0; d < dim; d++) dot += vec[d] * orthoVec[d];
      for (let d = 0; d < dim; d++) vec[d] -= dot * orthoVec[d];
    }
    let norm = l2Norm(vec);
    if (norm > 0) { for (let d = 0; d < dim; d++) vec[d] /= norm; }

    const next = new Float32Array(dim);
    for (let iter = 0; iter < 18; iter++) {
      next.fill(0);
      for (const row of rows) {
        let proj = 0;
        for (let d = 0; d < dim; d++) proj += row[d] * vec[d];
        for (let d = 0; d < dim; d++) next[d] += proj * row[d];
      }
      if (orthoVec) {
        let dot = 0;
        for (let d = 0; d < dim; d++) dot += next[d] * orthoVec[d];
        for (let d = 0; d < dim; d++) next[d] -= dot * orthoVec[d];
      }
      norm = l2Norm(next);
      if (!(norm > 1e-12)) break;
      for (let d = 0; d < dim; d++) vec[d] = next[d] / norm;
    }

    let compVar = 0;
    for (const row of rows) {
      let proj = 0;
      for (let d = 0; d < dim; d++) proj += row[d] * vec[d];
      compVar += proj * proj;
    }
    return { vec, var: compVar };
  }

  const c1 = powerComponent(centered, 0.1, null);
  const deflated = centered.map((row) => {
    let proj = 0;
    for (let d = 0; d < dim; d++) proj += row[d] * c1.vec[d];
    const out = new Float32Array(dim);
    for (let d = 0; d < dim; d++) out[d] = row[d] - proj * c1.vec[d];
    return out;
  });
  const c2 = powerComponent(deflated, 2.7, c1.vec);

  const points = centered.map((row) => {
    let x = 0;
    let y = 0;
    for (let d = 0; d < dim; d++) {
      x += row[d] * c1.vec[d];
      y += row[d] * c2.vec[d];
    }
    return { x, y };
  });

  const explained = totalVar > 1e-12 ? Math.min(1, (c1.var + c2.var) / totalVar) : 1;
  return { mean, pc1: c1.vec, pc2: c2.vec, points, explained };
}

/** Project a single vector into a fitted 2D PCA coordinate system. */
export function projectPca2D(vec, pca) {
  if (!vec || !pca?.pc1?.length) return { x: 0, y: 0 };
  const dim = Math.min(vec.length, pca.mean.length);
  let x = 0;
  let y = 0;
  for (let d = 0; d < dim; d++) {
    const c = (Number(vec[d]) || 0) - pca.mean[d];
    x += c * pca.pc1[d];
    y += c * pca.pc2[d];
  }
  return { x, y };
}

/**
 * Analyze CJK / Latin script composition and estimate Chinese BERT WordPiece token count.
 * (In the browser, worker.js replaces this estimate with exact pipe.tokenizer counts.)
 */
export function analyzeCjkText(rawText) {
  const text = String(rawText ?? "");
  let hanCount = 0;
  let latinWords = 0;
  let digitRuns = 0;
  let tradHits = 0;
  let simpHits = 0;
  let uppercaseLatinRuns = 0;

  for (const ch of text) {
    if (/\p{Script=Han}/u.test(ch)) {
      hanCount += 1;
      if (TRAD_HINT_CHARS.has(ch)) tradHits += 1;
      if (SIMP_HINT_CHARS.has(ch)) simpHits += 1;
    }
  }
  const latinMatches = text.match(/[A-Za-z]+/g) || [];
  latinWords = latinMatches.length;
  for (const w of latinMatches) {
    if (/[A-Z]/.test(w)) uppercaseLatinRuns += 1;
  }
  digitRuns = (text.match(/[0-9]+/g) || []).length;

  let scriptHint = "Empty";
  if (hanCount > 0) {
    if (tradHits > simpHits && tradHits >= 1) {
      scriptHint = latinWords > 0 ? "Traditional ZH + Latin" : "Traditional Chinese";
    } else if (simpHits > tradHits && simpHits >= 1) {
      scriptHint = latinWords > 0 ? "Simplified ZH + Latin" : "Simplified Chinese";
    } else {
      scriptHint = latinWords > 0 ? "Chinese (Han) + Latin" : "Chinese (Han)";
    }
  } else if (latinWords > 0) {
    scriptHint = "Latin / English";
  }

  const estimatedTokens = hanCount + latinWords * 2 + digitRuns + 2;
  return {
    chars: [...text].length,
    hanCount,
    latinWords,
    uppercaseLatinRuns,
    digitRuns,
    tradHits,
    simpHits,
    scriptHint,
    estimatedTokens,
    exceedsMaxTokens: estimatedTokens > MAX_CONTEXT_TOKENS,
  };
}

/** Estimate storage footprint for 512-d vectors across FP32, INT8 scalar, and 1-bit binary. */
export function estimateVectorStorage(docCount) {
  const count = Math.max(1, Math.floor(Number(docCount) || 10000));
  const formats = [
    { label: "512-d FP32", bytesPerVec: EMBEDDING_DIM * 4, ratio: 1 },
    { label: "512-d FP16", bytesPerVec: EMBEDDING_DIM * 2, ratio: 2 },
    { label: "512-d INT8", bytesPerVec: EMBEDDING_DIM, ratio: 4 },
    { label: "512-d Binary (1-bit)", bytesPerVec: EMBEDDING_DIM / 8, ratio: 32 },
  ];
  return formats.map((f) => {
    const totalBytes = count * f.bytesPerVec;
    return {
      ...f,
      totalBytes,
      totalMB: totalBytes / 1_000_000,
    };
  });
}

/** RFC 4180 ragged-safe CSV parser handling CRLF, quoted commas, doubled quotes, and newlines inside quotes. */
export function parseRfc4180Csv(text) {
  const src = String(text ?? "").replace(/^\uFEFF/, "");
  const rows = [];
  let row = [];
  let cell = "";
  let inQuotes = false;
  let i = 0;

  while (i < src.length) {
    const ch = src[i];
    if (inQuotes) {
      if (ch === '"') {
        if (src[i + 1] === '"') {
          cell += '"';
          i += 2;
          continue;
        }
        inQuotes = false;
        i += 1;
        continue;
      }
      cell += ch;
      i += 1;
      continue;
    }

    if (ch === '"' && cell.length === 0) {
      inQuotes = true;
      i += 1;
      continue;
    }
    if (ch === ",") {
      row.push(cell);
      cell = "";
      i += 1;
      continue;
    }
    if (ch === "\r" || ch === "\n") {
      if (ch === "\r" && src[i + 1] === "\n") i += 1;
      row.push(cell);
      if (row.some((c) => c.trim() !== "")) rows.push(row);
      row = [];
      cell = "";
      i += 1;
      continue;
    }
    cell += ch;
    i += 1;
  }

  if (cell.length > 0 || row.length > 0) {
    row.push(cell);
    if (row.some((c) => c.trim() !== "")) rows.push(row);
  }
  return rows;
}

/** Parse uploaded .txt, .md, .csv, or .json content into normalized { id, title, text } documents. */
export function parseUploadedDocuments(
  rawText,
  filename = "upload.txt",
  { splitBlocks = true, maxItems = 80 } = {},
) {
  const clean = String(rawText ?? "").replace(/^\uFEFF/, "").trim();
  if (!clean) {
    throw new Error(`File "${filename}" contains no rows or text passages.`);
  }
  const lower = String(filename || "").toLowerCase();
  const docs = [];

  if (lower.endsWith(".json")) {
    let parsed;
    try {
      parsed = JSON.parse(clean);
    } catch {
      throw new Error(`File "${filename}" is not valid JSON.`);
    }
    const arr = Array.isArray(parsed)
      ? parsed
      : Array.isArray(parsed?.documents)
      ? parsed.documents
      : Array.isArray(parsed?.passages)
      ? parsed.passages
      : null;
    if (!arr) {
      throw new Error(`JSON file "${filename}" must be an array or { documents: [...] }.`);
    }
    arr.slice(0, maxItems).forEach((entry, idx) => {
      if (typeof entry === "string" && entry.trim()) {
        docs.push({ id: `DOC-${idx + 1}`, title: `Entry ${idx + 1}`, text: entry.trim() });
      } else if (entry && typeof entry === "object") {
        const txt = String(entry.text ?? entry.passage ?? entry.content ?? entry.body ?? "").trim();
        if (txt) {
          docs.push({
            id: String(entry.id ?? `DOC-${idx + 1}`),
            title: String(entry.title ?? entry.name ?? `Entry ${idx + 1}`),
            text: txt,
          });
        }
      }
    });
  } else if (lower.endsWith(".csv")) {
    const rows = parseRfc4180Csv(clean);
    if (rows.length === 0) {
      throw new Error(`CSV file "${filename}" has no rows.`);
    }
    const header = rows[0].map((h) => h.trim().toLowerCase());
    const hasHeader = header.some((h) =>
      ["id", "title", "text", "passage", "content", "body", "doc"].includes(h)
    );
    const idCol = header.indexOf("id");
    const titleCol = header.indexOf("title");
    const textCol = ["text", "passage", "content", "body", "doc"]
      .map((k) => header.indexOf(k))
      .find((idx) => idx >= 0) ?? -1;

    const startRow = hasHeader ? 1 : 0;
    if (hasHeader && rows.length < 2) {
      throw new Error(`CSV file "${filename}" has headers but no data rows.`);
    }
    for (let r = startRow; r < rows.length && docs.length < maxItems; r++) {
      const cols = rows[r];
      if (!cols || cols.length === 0) continue;
      let txt = "";
      if (textCol >= 0 && cols[textCol] != null && cols[textCol].trim()) {
        txt = cols[textCol].trim();
      } else {
        const nonEmpty = cols.map((c) => c.trim()).filter(Boolean);
        txt = nonEmpty.length > 0 ? nonEmpty[nonEmpty.length - 1] : "";
      }
      if (!txt) continue;
      const id = idCol >= 0 && cols[idCol]?.trim() ? cols[idCol].trim() : `CSV-${docs.length + 1}`;
      const title = titleCol >= 0 && cols[titleCol]?.trim()
        ? cols[titleCol].trim()
        : `Row ${docs.length + 1}`;
      docs.push({ id, title, text: txt });
    }
  } else {
    const blocks = splitBlocks
      ? clean.split(/\r?\n\s*\r?\n+/).map((b) => b.trim()).filter(Boolean)
      : [clean];
    const parts = blocks.length > 1
      ? blocks
      : clean.split(/\r?\n+/).map((l) => l.trim()).filter(Boolean);
    parts.slice(0, maxItems).forEach((block, idx) => {
      const firstLine = block.split(/\r?\n/)[0].trim();
      const title = firstLine.length > 28 ? `${firstLine.slice(0, 26)}…` : firstLine;
      docs.push({
        id: `TXT-${idx + 1}`,
        title: title || `Passage ${idx + 1}`,
        text: block,
      });
    });
  }

  if (docs.length === 0) {
    throw new Error(`File "${filename}" yielded zero usable passages.`);
  }
  return docs;
}

/** OWASP formula-injection-safe CSV cell escaping + RFC 4180 quoting. */
export function escapeCsvCell(value) {
  let str = String(value ?? "");
  if (/^[\s]*[=+\-@\t\r]/.test(str) || /^[\t\r]/.test(str)) {
    str = `'${str}`;
  }
  if (/[",\r\n]/.test(str)) {
    return `"${str.replace(/"/g, '""')}"`;
  }
  return str;
}

/** Format rows and column headers into an OWASP-safe RFC 4180 CSV string. */
export function formatExportCsv(rows, columns) {
  const cols = columns || [];
  const header = cols.map((c) => escapeCsvCell(c)).join(",");
  const body = (rows || []).map((row) => cols.map((c) => escapeCsvCell(row?.[c] ?? "")).join(","));
  return [header, ...body].join("\r\n") + "\r\n";
}

/** Format JSON export envelope stamped with BAAI/bge-small-zh-v1.5 metadata. */
export function formatExportJson(payload) {
  return JSON.stringify(
    {
      upstreamModel: UPSTREAM_MODEL,
      onnxRepo: ONNX_REPO,
      onnxRevision: ONNX_REVISION,
      task: TASK,
      pooling: POOLING,
      dim: EMBEDDING_DIM,
      maxContextTokens: MAX_CONTEXT_TOKENS,
      dtype: WASM_DTYPE,
      sizeMB: WASM_SIZE_MB,
      exportedAt: new Date().toISOString(),
      ...payload,
    },
    null,
    2,
  ) + "\n";
}

/** Format a clean Markdown report table with pipe-escaping. */
export function formatExportMarkdown(title, metaLines, columns, rows) {
  const escMd = (v) => String(v ?? "").replace(/\|/g, "\\|").replace(/\r?\n/g, " ");
  const lines = [
    `# ${title}`,
    "",
    `- Model: \`${UPSTREAM_MODEL}\` (\`${ONNX_REPO}\`, ${WASM_DTYPE} WASM, ${WASM_SIZE_MB} MB)`,
    `- Pooling / Dim: \`${POOLING}\` · ${EMBEDDING_DIM}-d · max ${MAX_CONTEXT_TOKENS} tokens`,
    ...(metaLines || []).map((l) => `- ${l}`),
    "",
    `| ${(columns || []).map(escMd).join(" | ")} |`,
    `| ${(columns || []).map(() => "---").join(" | ")} |`,
    ...(rows || []).map((r) =>
      `| ${(columns || []).map((c) => escMd(r?.[c] ?? "")).join(" | ")} |`
    ),
    "",
  ];
  return lines.join("\n");
}

/** Merge Stage 1 BGE-Small-ZH retrieval shortlist with Stage 2 OPUS-MT ZH->EN translation results. */
export function mergeStage2Translations(shortlist, translationResults) {
  const out = [];
  const list = shortlist || [];
  const trans = translationResults || [];
  for (let i = 0; i < list.length; i++) {
    const hit = list[i];
    const t = trans[i] || {};
    out.push({
      stage1Rank: hit.rank ?? i + 1,
      id: hit.item?.id ?? `D${i + 1}`,
      title: hit.item?.title ?? `Doc ${i + 1}`,
      relevant: Boolean(hit.item?.relevant),
      chineseText: hit.item?.text ?? "",
      cosine: hit.score ?? 0,
      englishBrief: String(t.translation ?? "").trim(),
      inTokens: t.inTokens ?? 0,
      outTokens: t.outTokens ?? 0,
      translateMs: t.ms ?? 0,
    });
  }
  return out;
}

// ── Curated Grounded Presets ──────────────────────────────────────────────────

export const OVERVIEW_PRESETS = [
  {
    id: "web-wasm",
    label: "浏览器端 WebAssembly 架构",
    query: "如何降低浏览器端人工智能推理的延迟并避免主线程卡顿？",
    passages: [
      "[ARCH-1] 在浏览器中通过 WebAssembly SIMD 与 Web Worker 独立线程执行 ONNX 模型推理，可将主线程交互延迟降至最低。",
      "[ARCH-2] 使用 Origin Private File System (OPFS) 与浏览器缓存持久化保存量化权重，避免二次访问重复下载大文件。",
      "[ARCH-3] 使用 CLS 池化并配合 L2 归一化将中文文本映射到 512 维单位向量空间，可直接用点积计算余弦相似度。",
      "[OPS-1] 若服务器返回 502 Bad Gateway，应检查反向代理超时配置以及后端应用进程的健康探针状态。",
      "[UI-1] 采用跨文档视图过渡与 content-visibility 属性能够显著减少长列表目录页的首次绘制开销。",
      "[FOOD-1] 杭州西湖醋鱼讲究选用草鱼现杀现烹，以糖醋勾芡突出鲜嫩酸甜的风味。",
    ],
  },
  {
    id: "biomedical",
    label: "临床与生物医学问答",
    query: "糖尿病患者空腹血糖控制目标与胰岛素注射注意事项有哪些？",
    passages: [
      "[MED-1] 成人 2 型糖尿病患者通常建议空腹血糖控制在 4.4 至 7.0 mmol/L 之间，餐后两小时血糖低于 10.0 mmol/L。",
      "[MED-2] 注射胰岛素时应轮换腹部、大腿外侧与上臂等皮下部位，避免同一位置长期注射引发脂肪增生。",
      "[MED-3] 定期监测糖化血红蛋白 (HbA1c) 有助于评估过去两到三个月内的整体血糖控制趋势。",
      "[FIN-1] 上市公司季度财报中的经营性现金流净额反映了核心业务的实际回款能力。",
      "[LAW-1] 劳动合同解除经济补偿金按劳动者在本单位工作的年限，每满一年支付一个月工资的标准计算。",
      "[TRAV-1] 秋季前往九寨沟游览建议提前预约门票并注意高原昼夜温差。",
    ],
  },
  {
    id: "finance",
    label: "金融研报与合规风控",
    query: "如何评估企业的短期偿债能力与经营现金流风险？",
    passages: [
      "[FIN-1] 评估短期偿债能力需结合流动比率、速动比率及经营活动产生的现金流量净额与流动负债的比值。",
      "[FIN-2] 当应收账款周转天数持续拉长且存货积压上升时，企业可能面临营运资金周转紧张。",
      "[FIN-3] 银行间市场流动性收紧往往推高同业存单发行利率与短端信用利差。",
      "[TECH-1] HTTP/3 基于 QUIC 协议建立在 UDP 之上，有效消除了传输层队头阻塞问题。",
      "[EDU-1] 双语教学课程设计应注重语境迁移与高频词汇在真实对话中的复现。",
      "[SPORT-1] 马拉松赛前两周通常需要逐步减量训练以储备肌糖原。",
    ],
  },
  {
    id: "cross-script",
    label: "繁简混排与跨语种文档",
    query: "繁體中文使用者如何在本機瀏覽器中安全地建立私有知識庫檢索？",
    passages: [
      "[TW-1] 透過本機瀏覽器的 WebAssembly 與 IndexedDB 快取，使用者無須將機密文件上傳至雲端即可完成語義檢索。",
      "[ZH-1] BGE-small-zh-v1.5 支持简体与繁体中文语义映射，可在纯前端离线环境中实现本地知识库问答。",
      "[EN-1] Local browser vector search keeps private enterprise documents on-device without external API calls.",
      "[TW-2] 雲端部署大規模語言模型時需考量 GPU 顯存頻寬與多租戶隔離成本。",
      "[COOK-1] 台灣牛肉麵湯頭常以牛骨、八角、花椒與豆瓣醬慢火熬製。",
      "[GEO-1] 長江三峽水利樞紐工程位於湖北省宜昌市境內，兼具防洪與發電功能。",
    ],
  },
];

export const BASICS_PRESETS = [
  {
    id: "wasm-perf",
    label: "WebAssembly 前端推理",
    query: "如何在前端浏览器里加速模型推理并保持页面流畅？",
    passages: [
      "把 ONNX 推理放进 Web Worker 后台线程并启用 WASM SIMD，可以防止页面主线程掉帧卡顿。",
      "通过 q8 INT8 量化将模型体积压缩四倍后，浏览器首次下载时间显著缩短且计算吞吐更高。",
      "今天北京颐和园的天气十分晴朗，适合下午去湖边散步拍照。",
      "在 PostgreSQL 数据库中为常用查询字段建立复合索引可以加快检索速度。",
      "清蒸鲈鱼需要水开后上锅蒸八分钟，出锅淋上热油与蒸鱼豉油。",
    ],
  },
  {
    id: "rag-prompt",
    label: "检索指令与向量规范",
    query: "为什么 BGE 中文模型检索时需要给查询语句加上特定前缀指令？",
    passages: [
      "BGE-v1.5 在对比学习阶段对查询句统一拼接“为这个句子生成表示以用于检索相关文章：”，而候选段落保持原文不加前缀。",
      "取 [CLS] 位置（token ID 101）的 512 维隐藏状态并做 L2 归一化，与直接对全部 token 做 mean 均值池化会产生不同的空间分布。",
      "端午节吃粽子和赛龙舟是中国多地流传已久的传统习俗。",
      "使用 Docker Compose 可以在本地一键启动数据库、消息队列与反向代理服务。",
      "城市地铁晚高峰期间请先下后上，注意站台与车厢之间的缝隙。",
    ],
  },
  {
    id: "trad-zh",
    label: "繁简跨字形语义对齐",
    query: "離線語音辨識與本機知識庫搜尋如何保護企業隱私？",
    passages: [
      "在用户设备上本地运行语音识别和向量检索，所有音频与企业文档均不离开浏览器沙盒，从而避免数据泄露。",
      "本機端離線檢索系統無需呼叫遠端 API，即使在斷網環境下也能快速查詢內部技術手冊。",
      "番茄炒蛋是一道家常菜，先将鸡蛋炒至金黄盛出再与番茄同炒。",
      "太阳系八大行星中木星的质量和体积都是最大的。",
      "Kubernetes 通过 Pod 调度和水平自动扩缩容保障微服务高可用。",
    ],
  },
];

export const PRACTICAL_PRESETS = [
  {
    id: "fe-eng-kb",
    label: "前端与 Web AI 知识库 (8篇)",
    documents: [
      {
        id: "KB-01",
        title: "Web Worker 异步推理",
        text:
          "将 Transformers.js 的 ONNX Runtime 会话隔离在专用 Web Worker 中，并使用 FIFO 操作队列串行化推理请求，避免阻塞用户点击响应 (INP)。",
      },
      {
        id: "KB-02",
        title: "Service Worker 缓存策略",
        text:
          "切勿在 sw.js 中重复存储大型模型权重；应直接复用 transformers-cache 中的模型分片，仅预缓存应用外壳与核心脚本。",
      },
      {
        id: "KB-03",
        title: "CLS 池化与余弦检索",
        text:
          "BGE-small-zh-v1.5 采用 4 层 BertModel 提取第 0 号 [CLS] 向量并做 L2 单位化，向量点积即等价于余弦相似度。",
      },
      {
        id: "KB-04",
        title: "INT8 量化与体积权衡",
        text:
          "onnx/model_quantized.onnx 采用逐通道 QInt8 量化，体积仅为 24.01 MB（含词表共 24.45 MB），适合移动端浏览器冷启动加载。",
      },
      {
        id: "KB-05",
        title: "Cross-Document 视图过渡",
        text:
          "在多页面应用中使用 @view-transition { navigation: auto; } 并结合 prefers-reduced-motion 媒体查询，可平滑切换模型阶梯页面。",
      },
      {
        id: "KB-06",
        title: "HTTP Range 断点续传",
        text:
          "大文件下载通过 Range 与 If-Range 请求头配合 IndexedDB 分片持久化及 WebCrypto SHA-256 校验，实现可验证的断点续传。",
      },
      {
        id: "KB-07",
        title: "RFC 4180 CSV 防注入导出",
        text:
          "导出用户检索结果到 CSV 时，应对以等号、加号、减号或 @ 开头的单元格添加前导单引号，防止电子表格公式注入漏洞。",
      },
      {
        id: "KB-08",
        title: "Canvas 2D 高分屏绘制",
        text:
          "通过 devicePixelRatio 缩放画布物理像素并读取 CSS 自定义属性令牌，可保证图表在浅色与深色模式下均满足 WCAG AA 对比度。",
      },
    ],
    queries: [
      {
        id: "Q1",
        query: "如何防止浏览器推理时主线程卡顿并管理 Worker 队列？",
        relevantIds: ["KB-01"],
      },
      { id: "Q2", query: "为什么 sw.js 不应该重复缓存大模型权重文件？", relevantIds: ["KB-02"] },
      {
        id: "Q3",
        query: "BGE 中文模型使用什么池化方式以及 q8 下载体积多大？",
        relevantIds: ["KB-03", "KB-04"],
      },
      { id: "Q4", query: "导出 CSV 报表时如何防止电子表格公式注入攻击？", relevantIds: ["KB-07"] },
    ],
  },
  {
    id: "enterprise-sop",
    label: "企业运维与安全规范 (8篇)",
    documents: [
      {
        id: "SOP-01",
        title: "数据库慢查询治理",
        text:
          "针对耗时超过 200 毫秒的 SQL 请求，应开启慢查询日志并通过 EXPLAIN ANALYZE 排查全表扫描与缺失索引。",
      },
      {
        id: "SOP-02",
        title: "零信任 API 密钥轮换",
        text:
          "生产环境服务间鉴权令牌需每 90 天自动轮换一次，严禁将私钥或明文密码提交至版本控制仓库。",
      },
      {
        id: "SOP-03",
        title: "容器内存 OOM 排查",
        text:
          "当 Kubernetes Pod 因 OOMKilled 重启时，需对比工作负载峰值 RSS 与 limits.memory 配额并检查堆内存泄漏。",
      },
      {
        id: "SOP-04",
        title: "灰度发布与金丝雀回滚",
        text:
          "新版本上线先向 5% 流量开放金丝雀实例，若 5xx 错误率或 P99 延迟异常升高则立即触发自动回滚。",
      },
      {
        id: "SOP-05",
        title: "异地多活灾备演练",
        text: "每季度执行一次跨可用区主从切换演练，验证 RTO 小于 5 分钟且 RPO 接近零数据丢失。",
      },
      {
        id: "SOP-06",
        title: "前端 CSP 安全头配置",
        text:
          "配置严格的 Content-Security-Policy 与 COOP/COEP 响应头，隔离跨源共享内存并阻断未授权脚本执行。",
      },
      {
        id: "SOP-07",
        title: "日志脱敏与 PII 审计",
        text:
          "应用日志落盘前必须对手机号、身份证号与银行卡号进行掩码脱敏，满足个人隐私合规审计要求。",
      },
      {
        id: "SOP-08",
        title: "冷备归档与生命周期",
        text: "超过 180 天的历史审计日志自动转储至低频归档对象存储，降低长期存储费用。",
      },
    ],
    queries: [
      {
        id: "Q1",
        query: "Pod 因为内存溢出被杀死应该如何定位和调整配额？",
        relevantIds: ["SOP-03"],
      },
      {
        id: "Q2",
        query: "日志里出现用户手机号和身份证号怎么处理合规风险？",
        relevantIds: ["SOP-07"],
      },
      { id: "Q3", query: "新版本灰度发布出错时如何控制影响范围并回退？", relevantIds: ["SOP-04"] },
      { id: "Q4", query: "SQL 执行很慢怎么排查索引问题？", relevantIds: ["SOP-01"] },
    ],
  },
];

export const TAIL_OVERFLOW_LONG_PASSAGE =
  "本文首先概述某分布式边缘计算网关的基础部署流程与日常巡检规范，包括电源接线检查、机柜温湿度监控、风扇转速记录以及面板指示灯状态核对。"
    .repeat(18) +
  "核心故障结论：当边缘节点触发 ERROR_WASM_OOM_512 错误码时，请立即将批处理分片大小从 64 降至 8 并重启 Worker 进程以恢复内存分配。";

export const WILD_PROBES = [
  {
    id: "trad-simp",
    label: "1. 简繁跨字形对齐",
    category: "Simplified vs Traditional",
    useInstructionOnA: true,
    note:
      "Tests whether Simplified Chinese query retrieves Traditional Chinese technical equivalent over a Simplified distractor sharing surface tokens.",
    textA: "如何在浏览器中通过缓存加速模型加载？",
    textB: "透過瀏覽器快取與本機持久化儲存機制，能顯著提升神經網路模型二次載入的速度。",
    textC: "如何设计一款简洁美观的桌面日历软件界面并配色？",
  },
  {
    id: "idiom-colloquial",
    label: "2. 文言成语 vs 白话",
    category: "Classical Idiom",
    useInstructionOnA: false,
    note:
      "Tests semantic alignment between a 4-character classical Chinese idiom (塞翁失马) and its modern colloquial paraphrase vs a literal horse-riding foil.",
    textA: "塞翁失马，焉知非福",
    textB: "眼前的损失或挫折从长远来看未必是坏事，有时反而可能带来意想不到的转机。",
    textC: "草原牧民清晨骑马去河边放牧，马匹跑得很快。",
  },
  {
    id: "en-zh-drop",
    label: "3. 英文查中文跨语种衰减",
    category: "Cross-Lingual EN→ZH",
    useInstructionOnA: true,
    compareNativeA: "如何提升浏览器端 WebAssembly 模型推理吞吐量？",
    note:
      "BGE-small-zh-v1.5 is Chinese-dominant; an English query still connects via shared subwords/BERT alignment but typically scores lower than native Chinese.",
    textA: "How to improve WebAssembly model inference throughput in the browser?",
    textB:
      "在浏览器中启用 WebAssembly SIMD 指令集与后台 Web Worker 并发调度，可有效提升端侧推理吞吐。",
    textC: "今天下午上海浦东机场的国际航班准点起飞。",
  },
  {
    id: "negation-trap",
    label: "4. 否定词相似度陷阱",
    category: "Negation Blindspot",
    useInstructionOnA: true,
    note:
      "Probes whether high lexical overlap with a negated clause ('不支持离线') fools dense cosine similarity into scoring higher than a semantically aligned positive paraphrase ('断网可用').",
    textA: "该产品支持在完全断网的离线环境中运行本地模型",
    textB: "即使设备处于无网络连接的飞行模式，本地沙盒仍可正常完成推理任务。",
    textC: "该产品不支持在断网或离线环境中运行本地模型，必须全程联网鉴权。",
  },
  {
    id: "mixed-code-unk",
    label: "5. 大小写与 [UNK] 敏感度",
    category: "Case & [UNK] Telemetry",
    useInstructionOnA: false,
    note:
      "Because tokenizer_config.json sets do_lower_case: false on a 21,128-token Chinese BERT vocab, capitalized English identifiers can emit [UNK] (ID 100) while lowercase or Chinese preserves signal.",
    textA: "WebAssembly SIMD Worker 线程推理加速",
    textB: "webassembly simd worker 线程加速端侧模型运行效率",
    textC: "传统纸质档案库房需要保持恒温恒湿与防虫防潮。",
  },
  {
    id: "truncation-cliff",
    label: "6. 512-token 截断悬崖",
    category: "Context Cutoff (>512 tok)",
    useInstructionOnA: true,
    note:
      "The true answer sits past token 512 of Foil C (>512 WordPiece tokens). BertModel silently truncates at 512, testing whether the head boilerplate dominates or collapses.",
    textA: "遇到 ERROR_WASM_OOM_512 错误码时应当如何处理？",
    textB: "出现 ERROR_WASM_OOM_512 内存溢出时，请将批大小调小至 8 并重建推理 Worker。",
    textC: TAIL_OVERFLOW_LONG_PASSAGE,
  },
];

export const MULTIMODEL_PRESETS = [
  {
    id: "mm-browser-ai",
    label: "Web AI 端侧架构文档",
    query: "如何在不上传用户数据的前提下加快浏览器中大型模型的再次启动？",
    documents: [
      {
        id: "DOC-1",
        title: "Cache Storage 持久化与防重复缓存",
        relevant: true,
        text:
          "Transformers.js 将下载的 ONNX 权重存入浏览器 Cache Storage，配合 Service Worker 优先命中本地缓存，可在零数据上传下实现秒级冷启动复用。",
      },
      {
        id: "DOC-2",
        title: "Web Worker 后台线程队列",
        relevant: true,
        text:
          "把模型加载与向量计算放进独立 Web Worker 并采用 FIFO 排队机制，能够确保前端界面点击与滚动始终保持流畅响应。",
      },
      {
        id: "DOC-3",
        title: "INT8 量化压缩优势",
        relevant: false,
        text:
          "通过逐通道 INT8 量化，原本近百兆的浮点模型可压缩至 24 MB 左右，大幅降低了首次访问的带宽消耗。",
      },
      {
        id: "DOC-4",
        title: "CLS 池化向量空间特性",
        relevant: false,
        text:
          "中文检索模型在微调时采用句首 [CLS] 标记的隐藏状态并做 L2 归一化，从而直接通过点积比较语义相关性。",
      },
      {
        id: "DOC-5",
        title: "关系型数据库索引原理",
        relevant: false,
        text: "B+ 树索引通过有序叶子节点链表优化范围扫描，减少磁盘随机寻道次数。",
      },
      {
        id: "DOC-6",
        title: "江南园林建筑风格",
        relevant: false,
        text: "苏州古典园林善于利用叠山理水与花窗借景，在有限空间内营造移步换景的意境。",
      },
    ],
  },
  {
    id: "mm-incident",
    label: "生产故障与安全合规简报",
    query: "微服务出现 OOM 内存崩溃以及日志包含个人敏感信息时该怎么处置？",
    documents: [
      {
        id: "INC-1",
        title: "Kubernetes OOMKilled 处置手册",
        relevant: true,
        text:
          "发现容器因 OOMKilled 频繁重启时，应立即采集堆转储快照分析内存泄漏，并核查容器内存上限与 JVM 或进程堆参数是否匹配。",
      },
      {
        id: "INC-2",
        title: "日志 PII 隐私脱敏规范",
        relevant: true,
        text:
          "所有在线服务输出日志前必须经过脱敏过滤器，对身份证号、手机号和邮箱地址进行掩码替换，防止敏感个人信息外泄。",
      },
      {
        id: "INC-3",
        title: "蓝绿部署流量切换",
        relevant: false,
        text: "发布新版本时可通过负载均衡器将健康流量逐步从旧集群切往新集群，降低一次性变更风险。",
      },
      {
        id: "INC-4",
        title: "HTTPS 证书自动续期",
        relevant: false,
        text: "使用 ACME 协议在证书到期前三十天自动完成域名验证与 TLS 证书续签，避免服务中断。",
      },
      {
        id: "INC-5",
        title: "气象台暴雨橙色预警",
        relevant: false,
        text: "受台风外围云系影响，预计明晚东南沿海地区将出现短时强降水与大风天气。",
      },
      {
        id: "INC-6",
        title: "咖啡烘焙温度曲线",
        relevant: false,
        text: "浅度烘焙咖啡豆通常在一爆结束后不久下豆，以保留明亮的果酸与花香风味。",
      },
    ],
  },
  {
    id: "mm-biomed",
    label: "中文临床指南跨语种摘要",
    query: "急性缺血性脑卒中患者黄金时间窗内的静脉溶栓指征是什么？",
    documents: [
      {
        id: "CLN-1",
        title: "阿替普酶静脉溶栓时间窗",
        relevant: true,
        text:
          "对于发病 4.5 小时以内的急性缺血性脑卒中患者，在排除颅内出血及溶栓禁忌证后，推荐尽早给予阿替普酶静脉溶栓治疗。",
      },
      {
        id: "CLN-2",
        title: "急诊头颅 CT 鉴别诊断",
        relevant: true,
        text:
          "疑似脑卒中患者到达急诊后应在 25 分钟内完成头颅平扫 CT 检查，首要目的是区分缺血性梗死与自发性脑出血。",
      },
      {
        id: "CLN-3",
        title: "高血压日常饮食控盐",
        relevant: false,
        text: "原发性高血压患者每日食盐摄入量建议控制在 5 克以下，并配合规律有氧运动。",
      },
      {
        id: "CLN-4",
        title: "季节性流感疫苗接种",
        relevant: false,
        text: "每年秋季接种流感疫苗可显著降低老年群体及慢性病患者的重症住院风险。",
      },
      {
        id: "CLN-5",
        title: "新能源汽车电池热管理",
        relevant: false,
        text: "液冷温控系统能够在冬季低温充电前对动力电池包进行预加热，提升充电效率。",
      },
      {
        id: "CLN-6",
        title: "敦煌莫高窟壁画保护",
        relevant: false,
        text: "文物保护团队通过高精度数字摄影与微环境监测减缓古代颜料的氧化褪色。",
      },
    ],
  },
];
