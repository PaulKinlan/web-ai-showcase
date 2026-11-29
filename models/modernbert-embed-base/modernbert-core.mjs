// Pure, browser-free math, retrieval, Matryoshka (MRL) truncation, mean pooling, long-document
// clipping, near-duplicate detection, needle placement, 2D PCA, rank-shift, and formula-safe export
// utilities for nomic-ai/modernbert-embed-base (Apache-2.0).
//
// Contract (model card + verified live in Chrome): feature-extraction, mean pooling over the
// token_embeddings output, L2 normalisation -> [N, 768] unit float32 vectors. The model REQUIRES task
// prefixes: "search_query: " for queries and "search_document: " for passages. Matryoshka truncation
// slices the pooled vector to the first k dimensions and re-normalises (card: 768 and 256 reported).

export const UPSTREAM_MODEL = "nomic-ai/modernbert-embed-base";
export const ONNX_REPO = "nomic-ai/modernbert-embed-base";
export const ONNX_FILE = "onnx/model_quantized.onnx";
export const TASK = "feature-extraction";
export const CATALOGUE_TASK = "sentence-similarity";
export const LICENSE = "apache-2.0";
export const LICENSE_SPDX = "Apache-2.0";
export const ARCHITECTURE = "ModernBertModel (22 layers, alternating global/local attention)";
export const POOLING = "mean";
export const EMBEDDING_DIM = 768;
export const MAX_CONTEXT_TOKENS = 8192;
export const BERT_BASELINE_TOKENS = 512;
export const DEFAULT_BROWSER_CAP = 2048;
export const WASM_MEASURED_CEILING = 4096;
export const CONTEXT_CAP_OPTIONS = [512, 1024, 2048, 4096];
export const VOCAB_SIZE = 50368;
export const NUM_LAYERS = 22;
export const NUM_HEADS = 12;
export const HIDDEN_SIZE = 768;
export const LOCAL_ATTENTION_WINDOW = 128;
export const GLOBAL_ATTN_EVERY_N_LAYERS = 3;
export const PARAM_COUNT_M = 149;
export const WASM_DTYPE = "q8";
export const WASM_BYTES = 150_336_419;
export const WASM_SIZE_MB = 150.34;
export const QUERY_PREFIX = "search_query: ";
export const DOCUMENT_PREFIX = "search_document: ";
export const MRL_DIMS = [64, 128, 256, 512, 768];
export const MRL_CARD_REPORTED_DIMS = [768, 256];

// Measured in headless Chrome (single-thread WASM q8, not cross-origin isolated) while building this
// page: one forward pass at each sequence length. 8,192 tokens aborted inside ONNX Runtime Web with
// error code 314398768 (the attention buffers exceed the WASM heap), so the in-browser ceiling we
// offer is 4,096 tokens even though the model itself was trained for 8,192.
export const MEASURED_FORWARD_MS = { 512: 2043, 1024: 4867, 2048: 12780, 4096: 38041 };
export const MEASURED_8192_ERROR = "314398768";
// Model-card example: fp32 cosine 0.7214; the same pair through the q8 WASM export measured 0.6481.
export const CARD_EXAMPLE_COSINE_FP32 = 0.7214;
export const CARD_EXAMPLE_COSINE_Q8 = 0.6481;

// Stage 2 Multi-Model partner (reusing ../ms-marco-reranker/worker.js)
export const RERANKER_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2";
export const RERANKER_DTYPE = "q8";
export const RERANKER_SIZE_MB = 23.1;
export const RERANKER_LICENSE = "apache-2.0";

/** Prepend the required "search_query: " prefix (idempotent). usePrefix=false returns raw text. */
export function formatQueryText(query, usePrefix = true) {
  const clean = stripTaskPrefix(query);
  if (!clean) return "";
  return usePrefix ? `${QUERY_PREFIX}${clean}` : clean;
}

/** Prepend the required "search_document: " prefix (idempotent). usePrefix=false returns raw text. */
export function formatDocumentText(text, usePrefix = true) {
  const clean = stripTaskPrefix(text);
  if (!clean) return "";
  return usePrefix ? `${DOCUMENT_PREFIX}${clean}` : clean;
}

/** Remove a leading search_query:/search_document: prefix so prefixes are never doubled. */
export function stripTaskPrefix(text) {
  return String(text ?? "")
    .trim()
    .replace(/^(?:search_query|search_document|classification|clustering):\s*/i, "")
    .trim();
}

/** Count non-finite values (NaN / Infinity) in a numeric array or typed array. */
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
    const v = Number(vec[i]) || 0;
    sum += v * v;
  }
  return Math.sqrt(sum);
}

/** Return unit-length L2-normalized copy of vec + original norm. Zero vector stays zero. */
export function l2Normalize(vec) {
  const n = vec.length;
  const out = new Float32Array(n);
  const norm = l2Norm(vec);
  if (norm <= 0 || !Number.isFinite(norm)) {
    return { vector: out, norm: 0 };
  }
  for (let i = 0; i < n; i++) {
    out[i] = (Number(vec[i]) || 0) / norm;
  }
  return { vector: out, norm };
}

/**
 * Masked mean pooling over a [1, T, D] token_embeddings tensor (flat data) with a [1, T] attention
 * mask. Mirrors the model card's mean_pooling(); returns { pooled, norm, vector, tokens }.
 */
export function meanPoolHidden(data, dims, mask = null) {
  const T = dims[dims.length - 2];
  const D = dims[dims.length - 1];
  const acc = new Float64Array(D);
  let count = 0;
  for (let t = 0; t < T; t++) {
    const m = mask ? Number(mask[t]) : 1;
    if (!m) continue;
    count += 1;
    const base = t * D;
    for (let k = 0; k < D; k++) acc[k] += Number(data[base + k]);
  }
  const denom = Math.max(1e-9, count);
  const pooled = new Float32Array(D);
  for (let k = 0; k < D; k++) pooled[k] = acc[k] / denom;
  const { vector, norm } = l2Normalize(pooled);
  return { pooled, norm, vector, tokens: count };
}

/**
 * Matryoshka Representation Learning (MRL) truncation:
 * slice the first `targetDim` dimensions of an embedding and L2 re-normalize.
 * (The card slices the pooled vector before normalisation — equivalent, since normalising is a
 * positive rescale of the whole vector.)
 */
export function truncateMrl(vec, targetDim) {
  const d = Math.max(1, Math.min(vec.length, Math.floor(Number(targetDim) || vec.length)));
  const sliced = new Float32Array(d);
  for (let i = 0; i < d; i++) {
    sliced[i] = Number(vec[i]) || 0;
  }
  return l2Normalize(sliced).vector;
}

/** Storage cost of an index of nDocs vectors at a Matryoshka dimension (float32 + int8 + binary). */
export function mrlStorage(dim, nDocs = 1_000_000) {
  const d = Math.max(1, Math.floor(Number(dim) || EMBEDDING_DIM));
  const n = Math.max(0, Math.floor(Number(nDocs) || 0));
  return {
    dim: d,
    nDocs: n,
    fp32BytesPerVec: d * 4,
    int8BytesPerVec: d,
    binaryBytesPerVec: Math.ceil(d / 8),
    fp32Total: d * 4 * n,
    shrinkVsFull: EMBEDDING_DIM / d,
  };
}

/** Human-readable decimal byte size (B / KB / MB / GB). */
export function formatBytes(bytes) {
  const b = Math.max(0, Number(bytes) || 0);
  if (b >= 1e9) return `${(b / 1e9).toFixed(2)} GB`;
  if (b >= 1e6) return `${(b / 1e6).toFixed(1)} MB`;
  if (b >= 1e3) return `${(b / 1e3).toFixed(1)} KB`;
  return `${Math.round(b)} B`;
}

/** Compute cosine similarity between two equal-length vectors. */
export function cosineSimilarity(a, b) {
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

/** Summarize an embedding vector for the "See inside" diagnostics panel. */
export function summarizeVector(vec, topN = 6) {
  const n = vec?.length || 0;
  if (n === 0) {
    return { dim: 0, l2: 0, min: 0, max: 0, mean: 0, std: 0, nanCount: 0, nearZeroPct: 0, topDims: [] };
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
    topDims: indexed.slice(0, topN),
  };
}

/** Rank candidate items by cosine similarity against a query embedding. */
export function rankByQuery(queryVec, docVecs, items = null) {
  const rows = docVecs.map((vec, index) => ({
    index,
    score: cosineSimilarity(queryVec, vec),
    item: items ? items[index] : null,
  }));
  rows.sort((a, b) => (b.score - a.score) || (a.index - b.index));
  return rows.map((row, idx) => ({ ...row, rank: idx + 1 }));
}

/**
 * Compute pos/neg margin given ranked results and a set of relevant indices.
 * If relevantIndices is omitted, returns top1 - top2 separation margin.
 */
export function computeRetrievalMargin(ranked, relevantIndices = null) {
  if (!ranked || ranked.length === 0) {
    return { topScore: 0, secondScore: 0, bestPos: 0, bestNeg: 0, margin: 0, top1Relevant: false };
  }
  const topScore = ranked[0].score;
  const secondScore = ranked.length > 1 ? ranked[1].score : 0;
  if (!relevantIndices || relevantIndices.length === 0) {
    return { topScore, secondScore, bestPos: topScore, bestNeg: secondScore, margin: topScore - secondScore, top1Relevant: true };
  }
  const relSet = new Set(relevantIndices);
  let bestPos = -Infinity;
  let bestNeg = -Infinity;
  for (const r of ranked) {
    if (relSet.has(r.index)) {
      if (r.score > bestPos) bestPos = r.score;
    } else if (r.score > bestNeg) {
      bestNeg = r.score;
    }
  }
  if (!Number.isFinite(bestPos)) bestPos = 0;
  if (!Number.isFinite(bestNeg)) bestNeg = 0;
  return { topScore, secondScore, bestPos, bestNeg, margin: bestPos - bestNeg, top1Relevant: relSet.has(ranked[0].index) };
}

/** Relevant indices for the Basics MRL curve: [0,1] when >=3 passages, else [0] (2-passage edge case). */
export function defaultRelevantIndices(passageCount) {
  return passageCount >= 3 ? [0, 1] : [0];
}

/**
 * Evaluate Matryoshka truncation sensitivity across candidate dimensions (64d..768d) without
 * re-running the encoder: per-dimension best-relevant cosine, best-distractor cosine, margin,
 * rank of the first relevant passage, rank agreement with the full 768-d ranking, and bytes.
 */
export function computeMrlRetentionCurve(queryVec, docVecs, relevantIndices = [0], dims = MRL_DIMS) {
  const relSet = new Set(relevantIndices);
  const fullDim = queryVec.length || EMBEDDING_DIM;
  const fullRanked = rankByQuery(queryVec, docVecs);
  const fullMargin = computeRetrievalMargin(fullRanked, relevantIndices);
  const baselineTop = fullMargin.bestPos || 1e-6;
  const fullOrder = fullRanked.map((r) => r.index);

  return dims.map((rawDim) => {
    const dim = Math.min(fullDim, rawDim);
    const qT = truncateMrl(queryVec, dim);
    const dT = docVecs.map((v) => truncateMrl(v, dim));
    const ranked = rankByQuery(qT, dT);
    const stats = computeRetrievalMargin(ranked, relevantIndices);
    const targetEntry = ranked.find((r) => relSet.has(r.index));
    const targetRank = targetEntry ? targetEntry.rank : ranked.length;
    const order = ranked.map((r) => r.index);
    let sameRankCount = 0;
    for (let i = 0; i < order.length; i++) if (order[i] === fullOrder[i]) sameRankCount += 1;
    const retentionPct = Math.max(0, Math.min(125, (stats.bestPos / baselineTop) * 100));
    return {
      dim,
      topHit: stats.top1Relevant,
      targetRank,
      bestPos: stats.bestPos,
      bestNeg: stats.bestNeg,
      margin: stats.margin,
      retentionPct,
      rankAgreementPct: order.length ? Math.round((sameRankCount / order.length) * 100) : 100,
      fp32Bytes: dim * 4,
      int8Bytes: dim,
      binaryBytes: Math.ceil(dim / 8),
      sizeReductionPct: Math.round((1 - dim / fullDim) * 100),
      shrinkVsFull: fullDim / dim,
    };
  });
}

/** Evaluate a batch of labeled queries against ranked doc results -> Recall@1, Recall@3, MRR. */
export function evaluateBatchQueries(evalCases, rankedLists) {
  const details = [];
  let hitsAt1 = 0;
  let hitsAt3 = 0;
  let mrrSum = 0;
  for (let i = 0; i < evalCases.length; i++) {
    const c = evalCases[i];
    const ranked = rankedLists[i] || [];
    const expected = new Set(c.expectedIds || []);
    let firstRank = null;
    for (const r of ranked) {
      const docId = r.item?.id ?? String(r.index);
      if (expected.has(docId)) {
        firstRank = r.rank;
        break;
      }
    }
    const hit1 = firstRank === 1;
    const hit3 = firstRank !== null && firstRank <= 3;
    const rr = firstRank !== null ? 1 / firstRank : 0;
    if (hit1) hitsAt1 += 1;
    if (hit3) hitsAt3 += 1;
    mrrSum += rr;
    details.push({
      query: c.query,
      expectedIds: c.expectedIds || [],
      topId: ranked[0]?.item?.id ?? String(ranked[0]?.index ?? ""),
      topTitle: ranked[0]?.item?.title ?? "",
      topScore: ranked[0]?.score ?? 0,
      firstRelevantRank: firstRank,
      hit1,
      hit3,
      rr,
    });
  }
  const n = Math.max(1, evalCases.length);
  return {
    count: evalCases.length,
    recallAt1: evalCases.length ? hitsAt1 / n : 0,
    recallAt3: evalCases.length ? hitsAt3 / n : 0,
    mrr: evalCases.length ? mrrSum / n : 0,
    details,
  };
}

/**
 * Near-duplicate pair finder over a set of document vectors.
 * Returns every unordered pair with cosine >= threshold, sorted by descending cosine.
 */
export function findNearDuplicatePairs(vectors, items = null, threshold = 0.9) {
  const tau = Math.max(-1, Math.min(1, Number(threshold)));
  const pairs = [];
  for (let i = 0; i < vectors.length; i++) {
    for (let j = i + 1; j < vectors.length; j++) {
      const score = cosineSimilarity(vectors[i], vectors[j]);
      if (score >= tau) {
        pairs.push({ i, j, score, a: items ? items[i] : null, b: items ? items[j] : null });
      }
    }
  }
  pairs.sort((x, y) => (y.score - x.score) || (x.i - y.i) || (x.j - y.j));
  return pairs;
}

/**
 * Compare full-context vs 512-token-clipped pairwise similarity for long documents.
 * Returns per-pair rows with both cosines, the delta, and a verdict for the "truncation blind
 * spot" (clipped view says duplicate, full view says different) and the reverse.
 */
export function compareClipVsFull(fullVecs, clipVecs, items = null, threshold = 0.9) {
  const tau = Math.max(-1, Math.min(1, Number(threshold)));
  const rows = [];
  const n = Math.min(fullVecs.length, clipVecs.length);
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      const full = cosineSimilarity(fullVecs[i], fullVecs[j]);
      const clip = cosineSimilarity(clipVecs[i], clipVecs[j]);
      const fullDup = full >= tau;
      const clipDup = clip >= tau;
      let verdict = "agree";
      if (clipDup && !fullDup) verdict = "clip-false-duplicate";
      else if (!clipDup && fullDup) verdict = "clip-missed-duplicate";
      rows.push({
        i,
        j,
        aId: items?.[i]?.id ?? `D${i + 1}`,
        bId: items?.[j]?.id ?? `D${j + 1}`,
        aTitle: items?.[i]?.title ?? "",
        bTitle: items?.[j]?.title ?? "",
        full,
        clip,
        delta: full - clip,
        fullDup,
        clipDup,
        verdict,
      });
    }
  }
  rows.sort((x, y) => (y.full - x.full) || (x.i - y.i) || (x.j - y.j));
  return rows;
}

/**
 * Insert a needle sentence into a haystack of filler sentences at a fractional position (0..1).
 * Returns the assembled text, the sentence index used, and the needle's character offset.
 */
export function buildNeedleDocument(fillerSentences, needle, positionFrac = 0.5) {
  const filler = (fillerSentences || []).map((s) => String(s).trim()).filter(Boolean);
  const cleanNeedle = String(needle ?? "").trim();
  const frac = Math.max(0, Math.min(1, Number(positionFrac)));
  const insertAt = Math.max(0, Math.min(filler.length, Math.round(frac * filler.length)));
  const sentences = [...filler.slice(0, insertAt), cleanNeedle, ...filler.slice(insertAt)].filter(Boolean);
  const before = filler.slice(0, insertAt).join(" ");
  const charOffset = before ? before.length + 1 : 0;
  return {
    text: sentences.join(" "),
    insertAt,
    sentenceCount: sentences.length,
    charOffset,
    positionFrac: frac,
  };
}

/**
 * Deterministic 2D PCA via centered covariance + sign-canonicalized power iteration.
 * Returns { mean, pc1, pc2, points: [{x, y}], explained, var1, var2 }.
 */
export function fitPca2D(vectors) {
  const n = vectors.length;
  if (n === 0) {
    return { mean: [], pc1: [], pc2: [], points: [], explained: 0, var1: 0, var2: 0 };
  }
  const d = vectors[0].length;
  const mean = new Float64Array(d);
  for (let i = 0; i < n; i++) {
    const v = vectors[i];
    for (let k = 0; k < d; k++) mean[k] += Number(v[k]) || 0;
  }
  for (let k = 0; k < d; k++) mean[k] /= n;

  const centered = vectors.map((v) => {
    const row = new Float64Array(d);
    for (let k = 0; k < d; k++) row[k] = (Number(v[k]) || 0) - mean[k];
    return row;
  });

  let totalVar = 0;
  for (let i = 0; i < n; i++) {
    for (let k = 0; k < d; k++) totalVar += centered[i][k] * centered[i][k];
  }
  if (totalVar <= 1e-12 || n < 2) {
    const pc1 = new Float64Array(d);
    const pc2 = new Float64Array(d);
    if (d > 0) pc1[0] = 1;
    if (d > 1) pc2[1] = 1;
    return {
      mean: Array.from(mean),
      pc1: Array.from(pc1),
      pc2: Array.from(pc2),
      points: vectors.map(() => ({ x: 0, y: 0 })),
      explained: 0,
      var1: 0,
      var2: 0,
    };
  }

  function powerComponent(rows, orth = null, seedOffset = 1) {
    let w = new Float64Array(d);
    for (let k = 0; k < d; k++) {
      w[k] = Math.sin((k + seedOffset) * 1.6180339887 + 0.37) + 0.15;
    }
    const projectOrth = (vec) => {
      if (!orth) return;
      let dot = 0;
      for (let k = 0; k < d; k++) dot += vec[k] * orth[k];
      for (let k = 0; k < d; k++) vec[k] -= dot * orth[k];
    };
    const normalize = (vec) => {
      let s = 0;
      for (let k = 0; k < d; k++) s += vec[k] * vec[k];
      const mag = Math.sqrt(s);
      if (mag <= 1e-12) return 0;
      for (let k = 0; k < d; k++) vec[k] /= mag;
      return mag;
    };

    projectOrth(w);
    normalize(w);

    for (let iter = 0; iter < 55; iter++) {
      const next = new Float64Array(d);
      for (let i = 0; i < rows.length; i++) {
        const r = rows[i];
        let proj = 0;
        for (let k = 0; k < d; k++) proj += r[k] * w[k];
        for (let k = 0; k < d; k++) next[k] += proj * r[k];
      }
      projectOrth(next);
      const mag = normalize(next);
      if (mag <= 1e-12) break;
      w = next;
    }

    // Deterministic sign canonicalization: largest-magnitude coordinate is positive.
    let maxIdx = 0;
    let maxAbs = -1;
    for (let k = 0; k < d; k++) {
      const a = Math.abs(w[k]);
      if (a > maxAbs) {
        maxAbs = a;
        maxIdx = k;
      }
    }
    if (w[maxIdx] < 0) {
      for (let k = 0; k < d; k++) w[k] = -w[k];
    }

    let variance = 0;
    for (let i = 0; i < rows.length; i++) {
      let proj = 0;
      for (let k = 0; k < d; k++) proj += rows[i][k] * w[k];
      variance += proj * proj;
    }
    return { axis: w, variance };
  }

  const c1 = powerComponent(centered, null, 1);
  const deflated = centered.map((r) => {
    let proj = 0;
    for (let k = 0; k < d; k++) proj += r[k] * c1.axis[k];
    const out = new Float64Array(d);
    for (let k = 0; k < d; k++) out[k] = r[k] - proj * c1.axis[k];
    return out;
  });
  const c2 = powerComponent(deflated, c1.axis, 7);

  const points = centered.map((r) => {
    let x = 0;
    let y = 0;
    for (let k = 0; k < d; k++) {
      x += r[k] * c1.axis[k];
      y += r[k] * c2.axis[k];
    }
    return { x, y };
  });

  return {
    mean: Array.from(mean),
    pc1: Array.from(c1.axis),
    pc2: Array.from(c2.axis),
    points,
    explained: Math.min(1, (c1.variance + c2.variance) / totalVar),
    var1: c1.variance / totalVar,
    var2: c2.variance / totalVar,
  };
}

/** Project a new out-of-sample embedding vector into an existing 2D PCA basis. */
export function projectPca2D(vec, pca) {
  if (!vec || !pca || !pca.pc1?.length) return { x: 0, y: 0 };
  const d = Math.min(vec.length, pca.mean.length);
  let x = 0;
  let y = 0;
  for (let k = 0; k < d; k++) {
    const centered = (Number(vec[k]) || 0) - pca.mean[k];
    x += centered * pca.pc1[k];
    y += centered * pca.pc2[k];
  }
  return { x, y };
}

/**
 * Pair Stage 1 (ModernBERT-Embed bi-encoder) candidate rankings with Stage 2 (MS MARCO cross-encoder)
 * reranked results to compute exact rank shifts and Spearman rank correlation.
 */
export function computeRankShifts(stage1Shortlist, stage2Results) {
  const n = stage1Shortlist.length;
  if (n === 0) {
    return { rows: [], spearman: 1, top1Changed: false, maxPromotion: 0, maxDemotion: 0 };
  }

  // stage2Results items have { idx: <index inside stage1Shortlist>, logit, prob, lexical } sorted desc
  const stage2RankByShortlistIdx = new Map();
  const stage2DataByShortlistIdx = new Map();
  stage2Results.forEach((res, pos) => {
    stage2RankByShortlistIdx.set(res.idx, pos + 1);
    stage2DataByShortlistIdx.set(res.idx, res);
  });

  const rows = stage1Shortlist.map((cand, sIdx) => {
    const stage1Rank = sIdx + 1;
    const stage2Rank = stage2RankByShortlistIdx.get(sIdx) ?? stage1Rank;
    const s2 = stage2DataByShortlistIdx.get(sIdx) || { logit: 0, prob: 0, lexical: 0 };
    const rankDelta = stage1Rank - stage2Rank; // + => promoted by cross-encoder
    return {
      shortlistIndex: sIdx,
      corpusIndex: cand.index,
      id: cand.item?.id ?? `P${cand.index + 1}`,
      title: cand.item?.title ?? `Passage ${cand.index + 1}`,
      text: cand.item?.text ?? "",
      relevant: Boolean(cand.item?.relevant),
      stage1Rank,
      stage1Score: cand.score,
      stage2Rank,
      stage2Logit: s2.logit,
      stage2Prob: s2.prob,
      lexical: s2.lexical ?? 0,
      rankDelta,
    };
  });

  rows.sort((a, b) => a.stage2Rank - b.stage2Rank);

  let sumSq = 0;
  let maxPromotion = 0;
  let maxDemotion = 0;
  for (const r of rows) {
    const diff = r.stage1Rank - r.stage2Rank;
    sumSq += diff * diff;
    if (diff > maxPromotion) maxPromotion = diff;
    if (-diff > maxDemotion) maxDemotion = -diff;
  }
  const spearman = n > 1 ? 1 - (6 * sumSq) / (n * (n * n - 1)) : 1;
  const top1Changed = rows.length > 0 && rows[0].stage1Rank !== 1;

  return { rows, spearman: Math.max(-1, Math.min(1, spearman)), top1Changed, maxPromotion, maxDemotion };
}

/** Compare the top-k membership of two rankings (e.g. 256-d MRL vs 768-d) -> overlap@k. */
export function topKOverlap(rankedA, rankedB, k = 5) {
  const kk = Math.max(1, Math.min(rankedA.length, rankedB.length, Math.floor(Number(k) || 5)));
  const a = new Set(rankedA.slice(0, kk).map((r) => r.index));
  let hits = 0;
  for (const r of rankedB.slice(0, kk)) if (a.has(r.index)) hits += 1;
  return { k: kk, hits, overlap: hits / kk };
}

/**
 * Split a long text into blank-line separated documents. Each block becomes one document (no
 * aggressive 512-token chunking — ModernBERT reads long blocks whole, up to the selected cap).
 */
export function splitDocuments(rawText, { minChars = 20 } = {}) {
  return String(rawText ?? "")
    .replace(/\r\n/g, "\n")
    .split(/\n{2,}(?=\S)/)
    .map((s) => s.trim())
    .filter((s) => s.length >= minChars);
}

/**
 * Parse an uploaded .txt, .md, or .json file into normalized { id, title, text } documents.
 * .json: array of strings/objects or {documents|passages|items: [...]}.
 * .md: one document per #/##/### section. .txt: one document per blank-line separated block
 * when splitBlocks=true, otherwise the whole file as ONE long document.
 */
export function parseUploadedDocuments(rawText, filename = "upload.txt", { splitBlocks = false } = {}) {
  const name = String(filename || "upload.txt");
  const lower = name.toLowerCase();
  const baseName = name.replace(/\.[^.]+$/, "");

  if (lower.endsWith(".json")) {
    const parsed = JSON.parse(rawText);
    const arr = Array.isArray(parsed)
      ? parsed
      : Array.isArray(parsed?.documents)
        ? parsed.documents
        : Array.isArray(parsed?.passages)
          ? parsed.passages
          : Array.isArray(parsed?.items)
            ? parsed.items
            : null;
    if (!arr) {
      throw new Error("JSON upload must be an array of strings/objects or contain a documents/passages/items array.");
    }
    const items = [];
    arr.forEach((entry, idx) => {
      if (typeof entry === "string") {
        const clean = entry.trim();
        if (clean) items.push({ id: `UP-${idx + 1}`, title: `${baseName} #${idx + 1}`, text: clean });
      } else if (entry && typeof entry === "object") {
        const body = String(entry.text ?? entry.body ?? entry.content ?? entry.passage ?? "").trim();
        if (body) {
          items.push({
            id: String(entry.id || `UP-${idx + 1}`),
            title: String(entry.title || `${baseName} #${idx + 1}`),
            text: body,
          });
        }
      }
    });
    return items;
  }

  if (lower.endsWith(".md") || lower.endsWith(".markdown")) {
    const sections = String(rawText ?? "").replace(/\r\n/g, "\n").split(/(?=^#{1,3}\s+)/m);
    const items = [];
    let counter = 1;
    for (const sec of sections) {
      const trimmed = sec.trim();
      if (!trimmed) continue;
      const headingMatch = trimmed.match(/^#{1,3}\s+(.+)$/m);
      const heading = headingMatch ? headingMatch[1].trim() : `${baseName} §${counter}`;
      const body = headingMatch ? trimmed.slice(headingMatch[0].length).trim() : trimmed;
      items.push({ id: `MD-${counter}`, title: heading, text: body || heading });
      counter += 1;
    }
    return items;
  }

  const text = String(rawText ?? "").trim();
  if (!text) return [];
  if (!splitBlocks) return [{ id: "TXT-1", title: baseName, text }];
  return splitDocuments(text).map((block, idx) => ({ id: `TXT-${idx + 1}`, title: `${baseName} #${idx + 1}`, text: block }));
}

/**
 * Formula-safe RFC 4180 CSV cell escaping.
 * Neutralizes spreadsheet formula triggers (=, +, -, @ — even after leading whitespace/control chars)
 * and leading tab/CR/LF by prefixing a single quote before RFC 4180 quoting.
 */
export function escapeCsvCell(value) {
  let str = value == null ? "" : String(value);
  if (/^[\s\t\r\n]*[=+\-@]/.test(str) || /^[\t\r\n]/.test(str)) {
    str = `'${str}`;
  }
  if (/[",\r\n]/.test(str)) {
    return `"${str.replace(/"/g, '""')}"`;
  }
  return str;
}

/** Format an array of row objects into a formula-safe RFC 4180 CSV string with CRLF endings. */
export function formatExportCsv(rows, columns) {
  const header = columns.map((c) => escapeCsvCell(c)).join(",");
  const lines = [header];
  for (const row of rows) {
    lines.push(columns.map((c) => escapeCsvCell(row?.[c])).join(","));
  }
  return `${lines.join("\r\n")}\r\n`;
}

/** Format structured export payload with canonical nomic-ai/modernbert-embed-base provenance metadata. */
export function formatExportJson(payload) {
  return JSON.stringify(
    {
      upstreamModel: UPSTREAM_MODEL,
      onnxRepo: ONNX_REPO,
      onnxFile: ONNX_FILE,
      license: LICENSE_SPDX,
      task: TASK,
      catalogueTask: CATALOGUE_TASK,
      pooling: POOLING,
      dim: EMBEDDING_DIM,
      dtype: WASM_DTYPE,
      sizeMB: WASM_SIZE_MB,
      queryPrefix: QUERY_PREFIX,
      documentPrefix: DOCUMENT_PREFIX,
      ...payload,
    },
    null,
    2,
  );
}

// ── Long-document building blocks ────────────────────────────────────────────
// A shared ~680-token corporate preamble: three wiki exports below open with it verbatim (title
// after the template header), so their first 512 tokens are byte-identical and a 512-token encoder
// only ever "sees" the preamble and calls the documents duplicates.

export const CORPORATE_PREAMBLE = [
  "Northwind Analytics Ltd. — Governance, Risk and Compliance Library. This document forms part of the controlled policy set maintained by the Office of the Chief Information Security Officer and is reviewed at least annually by the Policy Review Board.",
  "Scope and applicability. This policy applies to all employees, contractors, temporary staff, interns, and third-party service providers who access Northwind information systems, customer data, or facilities, regardless of location, employment type, or the device used. Where a local law imposes a stricter requirement, the stricter requirement prevails and the regional compliance lead must record the deviation in the policy exceptions register.",
  "Roles and responsibilities. The policy owner is accountable for keeping the content accurate and for communicating material changes. Line managers ensure their teams complete the mandatory annual training and acknowledge the current version. The Information Security team monitors adherence, investigates suspected breaches, and reports metrics to the Risk Committee every quarter. Every member of staff is personally responsible for reading, understanding, and following the requirements that apply to their role.",
  "Definitions. Personal data means any information relating to an identified or identifiable natural person. Customer data means any data submitted to Northwind services by or on behalf of a customer. Confidential information means non-public information whose disclosure could harm Northwind, its customers, or its partners. A system owner is the named individual accountable for an application, database, or infrastructure component. Retention period means the length of time a record must be kept before it is reviewed for deletion or archival.",
  "Policy compliance and exceptions. Compliance is measured through internal audits, automated control monitoring, and the annual external certification audit. Requests for an exception must be submitted through the governance portal with a business justification, a compensating control, and an expiry date no longer than twelve months. Exceptions are approved by the policy owner and the Chief Information Security Officer jointly. Non-compliance may result in disciplinary action up to and including termination of employment or contract, and may be reported to regulators where required by law.",
  "Training and awareness. All new joiners complete the information security induction within their first two weeks, and every member of staff completes the annual refresher course and assessment. Managers review completion dashboards monthly and follow up on overdue training. Additional role-based modules apply to engineers with production access, finance staff who approve payments, and anyone who handles special-category personal data. Training records are retained as evidence for the certification audit and are available to auditors on request.",
  "Document control. This document is version controlled in the governance portal. The authoritative copy is the online version; printed copies are uncontrolled and must not be relied upon after the date of printing. Material changes are summarised in the change log at the end of each revision and are communicated to all staff through the internal news channel.",
  "Related documents. Read this policy together with the Acceptable Use Policy, the Information Classification Standard, the Access Control Standard, the Third-Party Risk Management Procedure, and the Business Continuity Plan. Questions about interpretation should be directed to the policy owner through the governance portal.",
].join("\n\n");

const RETENTION_BODY_V32 = [
  "Section 7 — Retention schedule. Customer account records are retained for the life of the contract plus six years to satisfy contractual and tax obligations. Application logs containing IP addresses are retained for ninety days and then deleted automatically. Security audit logs are retained for one year in write-once storage. Support tickets are retained for three years after closure. Backups follow the same schedule as their source systems and are encrypted with keys rotated annually.",
  "Section 8 — Deletion and disposal. When a retention period ends, the system owner triggers deletion through the approved data lifecycle tooling, and evidence of deletion is recorded in the asset register. Paper records are cross-cut shredded on site. Decommissioned drives are degaussed and physically destroyed by a certified vendor who issues a certificate of destruction.",
].join("\n\n");

const RETENTION_BODY_V33 = [
  "Section 7 — Retention schedule (revised). Customer account records are retained for the life of the contract plus four years, reduced from six following the 2026 legal review. Application logs containing IP addresses are now retained for thirty days. Security audit logs are retained for two years in write-once storage to meet the new financial-services regulator guidance. Support tickets are retained for eighteen months after closure.",
  "Section 8 — Biometric templates (new). Fingerprint and face templates captured by office access-control readers are classified as special-category personal data. Templates are retained only while the employee holds an active badge and are deleted within seven days of badge deactivation. Raw biometric images are never stored; only salted, non-reversible templates are kept on the access-control appliance and are excluded from cloud backups.",
].join("\n\n");

const INCIDENT_BODY = [
  "Section 7 — Incident response runbook. On detection of a suspected security incident, the on-call engineer opens a severity-rated incident in the paging tool within fifteen minutes, starts a dedicated chat channel, and appoints an incident commander. Severity 1 incidents page the Chief Information Security Officer immediately. Evidence is preserved before any containment action: take memory captures and disk snapshots of affected hosts, export relevant cloud audit trails, and record every command run in the incident timeline.",
  "Section 8 — Containment and notification. Isolate compromised hosts by moving them into the quarantine security group rather than shutting them down. Rotate any credentials that may have been exposed, starting with cloud root keys and CI/CD deploy tokens. If personal data may have been affected, the Data Protection Officer assesses the 72-hour regulatory notification requirement and drafts customer communications with Legal. A blameless post-incident review is held within ten business days.",
].join("\n\n");

const EXPENSE_BODY = [
  "Travel and expense policy. Employees book flights through the corporate travel portal at least fourteen days in advance where possible. Economy class is standard for flights under six hours; premium economy may be booked for longer flights with manager approval. Hotel bookings must stay within the city rate cap published by Finance.",
  "Meals are reimbursed up to the daily per-diem for the destination country. Alcohol is not reimbursable except at approved client entertainment events. Receipts must be uploaded to the expense tool within thirty days; claims submitted after ninety days are rejected. Mileage for personal vehicles is reimbursed at the published per-kilometre rate when it is cheaper than a rental car.",
].join("\n\n");

const VENDOR_BODY = [
  "Vendor security questionnaire guidance. Before onboarding a new supplier that will process customer data, procurement sends the standard security questionnaire covering encryption at rest and in transit, single sign-on support, penetration-test cadence, sub-processor lists, and breach-notification commitments. Suppliers holding a current SOC 2 Type II report or ISO 27001 certificate may submit the report in place of sections three to six.",
  "Risk tiering. Suppliers are tiered by data sensitivity and integration depth. Tier 1 suppliers, which hold customer personal data or have production network access, are reassessed annually and must agree to a right-to-audit clause. Tier 3 suppliers with no data access complete a short attestation only.",
].join("\n\n");

/** Assemble the long-document dedup/finder corpus (policies run ~600-900 tokens each). */
export function buildPolicyCorpus() {
  return [
    {
      id: "POL-RET-3.2",
      title: "Data Retention Policy v3.2",
      text: `${CORPORATE_PREAMBLE}\n\nData Retention Policy, version 3.2.\n\n${RETENTION_BODY_V32}`,
    },
    {
      id: "POL-RET-3.3",
      title: "Data Retention Policy v3.3 (revised)",
      text: `${CORPORATE_PREAMBLE}\n\nData Retention Policy, version 3.3.\n\n${RETENTION_BODY_V33}`,
    },
    {
      id: "POL-RET-3.2-COPY",
      title: "Data Retention Policy v3.2 (re-exported copy)",
      text: `DATA RETENTION POLICY — v3.2 (exported from the legacy wiki)\n\n${CORPORATE_PREAMBLE.replace(/\n\n/g, "\n")}\n\n${RETENTION_BODY_V32.replace("Section 7 — ", "7. ").replace("Section 8 — ", "8. ")}`,
    },
    {
      id: "POL-IR-1.4",
      title: "Incident Response Policy v1.4",
      text: `${CORPORATE_PREAMBLE}\n\nIncident Response Policy, version 1.4.\n\n${INCIDENT_BODY}`,
    },
    {
      id: "POL-TRV-2.0",
      title: "Travel & Expense Policy v2.0",
      text: `Travel and Expense Policy, version 2.0.\n\n${EXPENSE_BODY}`,
    },
    {
      id: "PRC-VSQ-1.1",
      title: "Vendor Security Questionnaire Procedure",
      text: `Third-Party Security Review Procedure, version 1.1.\n\n${VENDOR_BODY}`,
    },
  ];
}

export const POLICY_FINDER_QUERIES = [
  { query: "How long do we keep fingerprint and face templates from the badge readers?", expectedIds: ["POL-RET-3.3"] },
  { query: "What do I do in the first fifteen minutes of a security incident?", expectedIds: ["POL-IR-1.4"] },
  { query: "Which revision cut the retention of logs containing IP addresses to thirty days?", expectedIds: ["POL-RET-3.3"] },
  { query: "Can I expense a premium economy flight?", expectedIds: ["POL-TRV-2.0"] },
];

// ── Curated Grounded Presets ─────────────────────────────────────────────────

export const OVERVIEW_PRESETS = [
  {
    id: "long-context",
    label: "Long-context encoders",
    query: "Why can ModernBERT read much longer documents than the original BERT?",
    documents: [
      {
        id: "D1",
        title: "ModernBERT architecture",
        relevant: true,
        text: "ModernBERT replaces BERT's learned absolute position embeddings with rotary position embeddings (RoPE), which extend to far longer sequences.\n\nIt alternates attention patterns: every third layer uses global attention across the whole sequence, while the other layers use a local sliding window of 128 tokens. Local layers cost linear rather than quadratic compute, which is what makes an 8,192-token context practical. Combined with unpadding and GeGLU feed-forward layers, the encoder stays fast at long lengths.",
      },
      {
        id: "D2",
        title: "Why BERT stops at 512",
        relevant: true,
        text: "The original BERT was pre-trained with 512 learned position embeddings, so any token beyond position 512 simply has no position vector. Libraries therefore truncate inputs to 512 tokens.\n\nFor long documents this means the second half of a contract or a report is silently ignored by a BERT-based embedder — retrieval only ever reflects the opening pages.",
      },
      {
        id: "D3",
        title: "Sourdough fermentation",
        relevant: false,
        text: "A long, cold bulk fermentation lets lactic acid bacteria develop flavour while slowing yeast activity.\n\nBakers often retard shaped loaves in the fridge overnight at around 4 °C, then bake straight from cold for a blistered, crackling crust.",
      },
      {
        id: "D4",
        title: "Long-exposure photography",
        relevant: false,
        text: "Long exposures of several seconds smooth moving water into mist and turn car headlights into light trails.\n\nA sturdy tripod, a remote shutter release, and a neutral-density filter let photographers keep the shutter open even in daylight.",
      },
      {
        id: "D5",
        title: "Recurrent networks and long sequences",
        relevant: false,
        text: "Recurrent neural networks process tokens one step at a time and carry a hidden state forward.\n\nIn practice gradients vanish over long sequences, so LSTMs and GRUs added gates to remember information for longer — but they still read strictly left to right and cannot be parallelised across time steps.",
      },
      {
        id: "D6",
        title: "Database long-running queries",
        relevant: false,
        text: "Long-running analytical queries can hold locks and starve transactional workloads.\n\nSet a statement timeout, move reporting to a read replica, and add covering indexes so the planner avoids full table scans.",
      },
    ],
  },
  {
    id: "browser-ml",
    label: "On-device ML in the browser",
    query: "How do I keep a web page responsive while a large embedding model runs locally?",
    documents: [
      {
        id: "D1",
        title: "Off-main-thread inference",
        relevant: true,
        text: "Run the model inside a dedicated module Web Worker. The worker owns the ONNX Runtime session and posts back progress events and results, so typing, clicking, and scrolling on the main thread stay well under a 200 ms Interaction to Next Paint budget.\n\nQueue requests in FIFO order inside the worker so two embeddings never compete for the same WebAssembly heap.",
      },
      {
        id: "D2",
        title: "Caching model weights",
        relevant: true,
        text: "Transformers.js stores downloaded weights in Cache Storage, so a returning visitor initialises the model from disk instead of the network.\n\nNever duplicate those blobs in your own service worker cache — double-storing a 150 MB model can push the origin over its quota and trigger eviction of everything.",
      },
      {
        id: "D3",
        title: "CSS container queries",
        relevant: false,
        text: "Container queries let a card change its layout based on the width of its parent rather than the viewport.\n\nDeclare container-type: inline-size on the wrapper, then write @container rules for the narrow and wide variants.",
      },
      {
        id: "D4",
        title: "HTTP cookies",
        relevant: false,
        text: "Cookies are limited to roughly 4 KB each and are attached to every matching request, so they suit tiny session identifiers rather than application data.\n\nMark authentication cookies HttpOnly, Secure, and SameSite=Lax.",
      },
      {
        id: "D5",
        title: "Server-side GPU batching",
        relevant: false,
        text: "On a server, dynamic batching groups incoming requests so a GPU processes many sequences per forward pass, maximising throughput.\n\nThis trades a little latency for much better hardware utilisation and lower cost per request.",
      },
      {
        id: "D6",
        title: "Garden composting",
        relevant: false,
        text: "A healthy compost heap balances nitrogen-rich green waste with carbon-rich brown material.\n\nTurn the pile every couple of weeks to keep it aerobic and it will be ready to dig into beds within a few months.",
      },
    ],
  },
  {
    id: "matryoshka",
    label: "Vector storage & Matryoshka",
    query: "How can I shrink my vector index without retraining the embedding model?",
    documents: [
      {
        id: "D1",
        title: "Matryoshka truncation",
        relevant: true,
        text: "Matryoshka Representation Learning trains an embedding so its leading dimensions carry the most information. You can keep only the first 256 of 768 dimensions and re-normalise, cutting storage by 3× with a small loss in retrieval quality.\n\nNo retraining or re-embedding is needed — truncation is a slice of the vector you already have.",
      },
      {
        id: "D2",
        title: "Scalar and binary quantisation",
        relevant: true,
        text: "Quantising float32 vectors to int8 cuts memory by 4×, and binary quantisation keeps one bit per dimension for a 32× reduction.\n\nA common recipe is to search with binary vectors first, then rescore the top candidates with the full-precision vectors.",
      },
      {
        id: "D3",
        title: "Image compression formats",
        relevant: false,
        text: "AVIF and WebP compress photographs far better than JPEG at the same visual quality.\n\nServe them with the picture element and a JPEG fallback for older browsers.",
      },
      {
        id: "D4",
        title: "Retraining with a smaller model",
        relevant: false,
        text: "Distilling a large teacher into a smaller student model produces lower-dimensional embeddings, but it requires a new training run and re-embedding the whole corpus.\n\nThe new vectors are not compatible with the old index.",
      },
      {
        id: "D5",
        title: "Database vacuuming",
        relevant: false,
        text: "PostgreSQL VACUUM reclaims space held by dead tuples after updates and deletes.\n\nAutovacuum thresholds should be tuned for tables with heavy write churn.",
      },
      {
        id: "D6",
        title: "Packing a suitcase",
        relevant: false,
        text: "Rolling clothes instead of folding them saves space and reduces creases.\n\nPacking cubes keep outfits grouped, and shoes fit best along the hinge side of the case.",
      },
    ],
  },
];

export const BASICS_PRESETS = [
  {
    id: "embedding-facts",
    label: "Embedding model facts",
    query: "Which embedding model was trained from ModernBERT-base on the Nomic Embed data?",
    passages: [
      { id: "P1", label: "ModernBERT Embed origin", text: "ModernBERT Embed is an embedding model trained from ModernBERT-base on the Nomic Embed weakly-supervised and supervised datasets." },
      { id: "P2", label: "Matryoshka 256-d", text: "modernbert-embed-base supports Matryoshka truncation to 256 dimensions, reducing memory by 3x with minimal performance loss." },
      { id: "P3", label: "Near-miss: BERT", text: "BERT-base was pre-trained on BooksCorpus and English Wikipedia with masked language modelling and next sentence prediction." },
      { id: "P4", label: "Near-miss: ASR", text: "Whisper is a sequence-to-sequence speech recognition model trained on 680,000 hours of multilingual audio." },
      { id: "P5", label: "Unrelated: botany", text: "Mycorrhizal fungi wrap tree roots and trade soil phosphorus for sugars made by photosynthesis." },
      { id: "P6", label: "Unrelated: astronomy", text: "Europa hides a salty ocean beneath an ice crust flexed by Jupiter's tidal pull." },
    ],
  },
  {
    id: "rag",
    label: "Local RAG grounding",
    query: "How can I reduce hallucinated answers in a browser RAG pipeline?",
    passages: [
      { id: "P1", label: "Retrieve + rerank", text: "Pair a fast embedding retriever with a cross-encoder reranker so only passages that answer the question reach the language model." },
      { id: "P2", label: "Citations", text: "Require the generator to quote verbatim source IDs for every claim so answers stay grounded in retrieved text." },
      { id: "P3", label: "Near-miss: canvas", text: "Scale canvas backing pixels by devicePixelRatio so charts stay sharp on high-density displays." },
      { id: "P4", label: "Near-miss: shaders", text: "WGSL compute shaders parallelise matrix multiplication across GPU workgroups." },
      { id: "P5", label: "Unrelated: espresso", text: "A 9-bar espresso shot of finely ground beans pulls a syrupy crema in about 28 seconds." },
      { id: "P6", label: "Unrelated: aviation", text: "Winglets weaken wingtip vortices and trim fuel burn on long-haul flights." },
    ],
  },
];

export const TOPIC_MAP_PRESETS = [
  {
    id: "engineering-docs",
    label: "Engineering knowledge base (15 docs)",
    suggestedQueries: [
      "How do we stop our cloud bill exploding?",
      "Making forms usable with a screen reader",
      "What to do when the database falls over at night",
    ],
    documents: [
      { id: "INF1", cluster: "Infrastructure", title: "Autoscaling policy", text: "Our Kubernetes clusters scale node pools on CPU and queue depth. Set requests and limits on every pod; unbounded pods starve neighbours and trigger runaway scale-outs. Spot instances are allowed for stateless workers only." },
      { id: "INF2", cluster: "Infrastructure", title: "Cloud cost guardrails", text: "Budgets alert at 80% of monthly spend. Idle load balancers, unattached volumes, and oversized databases are flagged weekly. Reserved instances cover the steady baseline; anything bursty runs on autoscaled on-demand capacity." },
      { id: "INF3", cluster: "Infrastructure", title: "Terraform workflow", text: "All infrastructure changes go through Terraform pull requests. Plans are posted automatically, two approvals are required for production, and state is locked in a remote backend to prevent concurrent applies." },
      { id: "OPS1", cluster: "Operations", title: "On-call handbook", text: "The on-call engineer acknowledges pages within five minutes, opens an incident channel, and posts status updates every thirty minutes. Escalate to the database specialist rotation for replication or storage alerts." },
      { id: "OPS2", cluster: "Operations", title: "Database failover", text: "If the primary database becomes unreachable, promote the synchronous replica, repoint the connection pooler, and verify write traffic. Never promote an asynchronous replica without checking replication lag first." },
      { id: "OPS3", cluster: "Operations", title: "Post-incident review", text: "Every severity 1 or 2 incident gets a blameless review within ten business days, with a timeline, contributing factors, and tracked follow-up actions owned by named engineers." },
      { id: "A11Y1", cluster: "Accessibility", title: "Form labelling", text: "Every input needs a programmatic label. Group related radio buttons in a fieldset with a legend, and connect error messages with aria-describedby so screen readers announce them." },
      { id: "A11Y2", cluster: "Accessibility", title: "Keyboard navigation", text: "All interactive elements must be reachable with Tab in a logical order and show a visible focus ring. Custom widgets implement arrow-key patterns from the ARIA authoring practices." },
      { id: "A11Y3", cluster: "Accessibility", title: "Colour contrast", text: "Body text needs a 4.5:1 contrast ratio against its background, and large text 3:1. Never convey state by colour alone; pair it with an icon or text." },
      { id: "SEC1", cluster: "Security", title: "Secrets management", text: "Secrets live in the vault, never in repositories or environment files. Applications fetch short-lived credentials at start-up, and CI tokens are scoped to a single repository." },
      { id: "SEC2", cluster: "Security", title: "Dependency scanning", text: "Automated scanners open pull requests for vulnerable dependencies. Critical CVEs must be patched within seven days; lockfiles are mandatory for every service." },
      { id: "SEC3", cluster: "Security", title: "Content Security Policy", text: "Web apps ship a strict Content-Security-Policy with per-request nonces, disallow inline event handlers, and report violations to the security telemetry endpoint." },
      { id: "ML1", cluster: "Machine learning", title: "Embedding search", text: "Product search embeds every catalogue item once and ranks by cosine similarity. Queries carry a search prefix, documents a document prefix, and the top results are reranked by a cross-encoder." },
      { id: "ML2", cluster: "Machine learning", title: "Model evaluation", text: "Offline evaluation tracks recall at 10 and nDCG on a frozen judgement set. A new model ships only if it beats the incumbent on both metrics and passes latency budgets." },
      { id: "ML3", cluster: "Machine learning", title: "On-device inference", text: "Small models run in the browser through WebAssembly or WebGPU so personal text never leaves the device. Weights are cached locally after the first download." },
    ],
  },
  {
    id: "science",
    label: "Natural science (12 docs)",
    suggestedQueries: [
      "How do animals find their way over huge distances?",
      "Why is the deep ocean not completely dark?",
    ],
    documents: [
      { id: "AST1", cluster: "Astronomy", title: "Tidal heating", text: "Jupiter's gravity flexes Europa's interior as it orbits, generating heat that keeps a subsurface ocean liquid beneath the ice." },
      { id: "AST2", cluster: "Astronomy", title: "Exoplanet transits", text: "When a planet crosses its star, the starlight dims by a tiny, periodic amount that reveals the planet's size and orbit." },
      { id: "AST3", cluster: "Astronomy", title: "Pulsars", text: "Pulsars are spinning neutron stars whose radio beams sweep past Earth with clock-like regularity." },
      { id: "OCN1", cluster: "Ocean", title: "Bioluminescence", text: "Lanternfish and anglerfish make their own cold blue light through luciferin chemistry in the midnight zone." },
      { id: "OCN2", cluster: "Ocean", title: "Hydrothermal vents", text: "Bacteria around deep-sea vents turn hydrogen sulfide into food without sunlight, supporting whole ecosystems." },
      { id: "OCN3", cluster: "Ocean", title: "Thermohaline circulation", text: "Cold salty water sinks in the North Atlantic and drives a global conveyor that moves heat around the planet." },
      { id: "BIO1", cluster: "Animal navigation", title: "Monarch migration", text: "Monarch butterflies use a sun compass corrected by a clock in their antennae to fly thousands of kilometres to Mexico." },
      { id: "BIO2", cluster: "Animal navigation", title: "Bird magnetoreception", text: "Migratory birds sense Earth's magnetic field, possibly through light-sensitive proteins in their eyes." },
      { id: "BIO3", cluster: "Animal navigation", title: "Salmon homing", text: "Salmon return to the stream where they hatched by following its unique chemical scent upstream." },
      { id: "PLT1", cluster: "Plants", title: "Stomata", text: "Guard cells open and close leaf pores to take in carbon dioxide while limiting water loss." },
      { id: "PLT2", cluster: "Plants", title: "Mycorrhizal networks", text: "Fungal threads link tree roots underground, trading minerals for sugar and passing chemical signals." },
      { id: "PLT3", cluster: "Plants", title: "C4 photosynthesis", text: "Tropical grasses concentrate carbon dioxide around Rubisco to stay efficient in hot, dry air." },
    ],
  },
];

export const NEEDLE_PRESETS = [
  {
    id: "audit-report",
    label: "Annual IT audit report",
    query: "Which system failed the backup restore test?",
    needle: "During the restore drill, the payroll database backup failed to restore because the encryption key had been rotated without updating the recovery runbook.",
    filler: [
      "This report summarises the annual information technology audit carried out across all Northwind offices.",
      "The audit team reviewed access control, change management, vendor oversight, and physical security.",
      "Interviews were held with system owners, the service desk, and members of the infrastructure team.",
      "Overall, the control environment has matured compared with the previous year.",
      "User access reviews were completed on time for ninety-four percent of in-scope applications.",
      "Two applications missed their quarterly review because the owners had changed roles.",
      "Change tickets were sampled across production releases from January to October.",
      "All sampled changes had an approved ticket and a documented rollback plan.",
      "Emergency changes were reviewed retrospectively by the change advisory board within the agreed window.",
      "Vendor contracts were checked for data processing terms and right-to-audit clauses.",
      "Three low-risk suppliers had not returned their annual attestation by the deadline.",
      "Physical security walkthroughs confirmed badge readers were functioning at every entrance.",
      "Visitor logs were complete, though one office still uses a paper sign-in sheet.",
      "Clean-desk checks found confidential printouts left on four desks after hours.",
      "Laptop encryption coverage reached one hundred percent of managed devices.",
      "Mobile device management enrolment rose to ninety-eight percent of company phones.",
      "Phishing simulation click rates fell from eleven percent to six percent over the year.",
      "Security awareness training completion stood at ninety-seven percent at year end.",
      "Patch compliance for critical vulnerabilities averaged nine days against a fourteen-day target.",
      "Server hardening baselines were applied to all new virtual machine images.",
      "Logging coverage was extended to the remaining legacy file servers in the second quarter.",
      "Alert triage times in the security operations centre improved by a third.",
      "The disaster recovery plan was updated to reflect the new cloud regions.",
      "Network segmentation between the office and production environments was verified by testing.",
      "Firewall rule reviews removed one hundred and twelve obsolete rules.",
      "Privileged accounts were moved behind the new just-in-time access broker.",
      "Shared administrator accounts were eliminated on all but two network appliances.",
      "Service account passwords were rotated in line with the credential standard.",
      "The asset inventory was reconciled against procurement and finance records.",
      "Fourteen unmanaged devices were discovered and either enrolled or retired.",
      "Software licence compliance was confirmed for the main productivity suite.",
      "Open-source licence obligations were reviewed for the customer-facing applications.",
      "Data classification labels were applied to the main document repositories.",
      "Retention rules were configured for email and collaboration workspaces.",
      "The audit recommends closing the remaining findings before the next certification visit.",
      "Management has accepted all recommendations and assigned owners and target dates.",
      "Follow-up testing will be performed in the first quarter of next year.",
      "The audit committee will receive a progress update at its next meeting.",
      "Appendix A lists the systems in scope and Appendix B the detailed sampling method.",
      "Appendix C contains management's formal responses to each finding.",
    ],
  },
  {
    id: "novel-chapter",
    label: "Novel chapter (fiction)",
    query: "Where did Mara hide the brass key?",
    needle: "Before anyone woke, Mara slid the brass key inside the hollow spine of the old atlas on the library's top shelf.",
    filler: [
      "The storm had blown in from the estuary just after midnight, rattling every shutter in the house.",
      "Mara lay awake listening to the rain drum against the attic skylight.",
      "Downstairs the grandfather clock struck two, then three, its chimes muffled by the wind.",
      "She thought about the letter her aunt had left on the kitchen table that evening.",
      "It had been sealed with green wax and addressed to nobody in particular.",
      "In the morning the garden was littered with branches and torn leaves.",
      "Her cousin Tobias was already in the kitchen, frying eggs and humming badly.",
      "He asked whether she had heard the crash of the greenhouse door in the night.",
      "She said she had slept through everything, which was not quite true.",
      "After breakfast they walked down to the harbour to see what the storm had done.",
      "Fishing boats lay tilted on the shingle where the tide had dropped them.",
      "An old man was mending nets beside the slipway and nodded as they passed.",
      "Tobias bought two paper bags of hot doughnuts from the kiosk by the pier.",
      "They ate them sitting on the sea wall, sugar blowing away on the wind.",
      "On the way home the lane was blocked by a fallen ash tree.",
      "They climbed over the trunk, laughing, and tore their sleeves on the twigs.",
      "The house felt different when they returned, as if someone had been inside.",
      "Their aunt's study door, always locked, now stood slightly open.",
      "Mara pushed it wider and saw papers scattered across the floor.",
      "A drawer of the writing desk had been pulled out and emptied.",
      "Tobias wanted to call the police, but Mara asked him to wait.",
      "She gathered the papers and noticed that every page mentioned the boathouse.",
      "That afternoon the rain returned, heavier than before.",
      "They spent the evening playing cards by the fire and saying very little.",
      "When Tobias finally went to bed, Mara sat alone with the green-wax letter.",
      "She read it three times before she understood what it was asking of her.",
      "The next day a stranger in a grey coat knocked at the front door.",
      "He said he was a friend of their aunt and asked to see her study.",
      "Mara told him politely that the room was locked and the key was lost.",
      "He smiled in a way she did not like and said he would come back.",
      "After he left, she watched from the window until his car turned out of the lane.",
      "Then she went down to the boathouse alone, ignoring the cold.",
      "Inside, beneath a tarpaulin, she found a small wooden chest.",
      "It was empty except for a pressed flower and a faded photograph.",
      "The photograph showed her aunt as a young woman, standing on the same slipway.",
      "On the back someone had written a date and a single word: remember.",
      "She walked back to the house as the light began to fade over the water.",
      "That night she did not sleep at all, turning the photograph over and over.",
      "By dawn she had made up her mind about what she must do.",
      "She would tell Tobias everything, but not until the stranger was gone for good.",
    ],
  },
];

export const MULTIMODEL_PRESETS = [
  {
    id: "worker-storage",
    label: "Worker binary storage (10 passages)",
    query: "Which browser storage API lets a dedicated Web Worker persist binary files quickly without blocking the main thread?",
    passages: [
      { id: "C1", title: "localStorage synchronous trap", relevant: false, text: "window.localStorage is a synchronous storage API limited to about 5 MB of strings on the main thread; dedicated Web Workers cannot access localStorage at all." },
      { id: "C2", title: "OPFS SyncAccessHandle", relevant: true, text: "The Origin Private File System runs inside dedicated Web Workers and exposes createSyncAccessHandle() for fast, non-blocking binary file persistence." },
      { id: "C3", title: "IndexedDB in workers", relevant: true, text: "IndexedDB is available in both window contexts and Web Workers, storing structured records and ArrayBuffers asynchronously across restarts." },
      { id: "C4", title: "sessionStorage tab scope", relevant: false, text: "sessionStorage mirrors the localStorage string API for a single tab session and is likewise unavailable inside Web Workers." },
      { id: "C5", title: "Cache Storage for responses", relevant: true, text: "The Cache Storage API is exposed on WorkerGlobalScope so workers can store and read Response streams such as ONNX model weights." },
      { id: "C6", title: "Storage quota comparison", relevant: false, text: "Comparing browser storage APIs: localStorage is capped near 5 MB of UTF-16 strings and blocks the main thread on every setItem call." },
      { id: "C7", title: "Transferable ArrayBuffers", relevant: false, text: "Transferring an ArrayBuffer via postMessage moves ownership to a Web Worker in constant time without copying bytes." },
      { id: "C8", title: "BroadcastChannel", relevant: false, text: "BroadcastChannel relays lightweight messages between tabs and workers on the same origin without persisting anything to disk." },
      { id: "C9", title: "CSS custom properties", relevant: false, text: "CSS custom properties inherit down the DOM tree and adapt to prefers-color-scheme media queries." },
      { id: "C10", title: "HttpOnly cookies", relevant: false, text: "Marking authentication cookies HttpOnly prevents client-side JavaScript from reading them through document.cookie." },
    ],
  },
  {
    id: "postgres-writes",
    label: "PostgreSQL write amplification (10 passages)",
    query: "Why does high write throughput slow down secondary B-tree indexes in PostgreSQL?",
    passages: [
      { id: "D1", title: "HOT updates disabled", relevant: true, text: "A secondary B-tree index on a modified column prevents Heap-Only Tuple updates, so every UPDATE inserts a new index entry and extra WAL." },
      { id: "D2", title: "B-tree read selectivity", relevant: false, text: "Secondary B-tree indexes speed up selective WHERE clauses and ORDER BY queries once tables grow past millions of rows." },
      { id: "D3", title: "Random keys and page splits", relevant: true, text: "Inserting random UUIDv4 keys scatters writes across cold leaf pages, causing frequent page splits and buffer cache churn." },
      { id: "D4", title: "Autovacuum index cleanup", relevant: true, text: "High write churn leaves dead tuple pointers in every secondary index, forcing autovacuum to scan and clean far more index pages." },
      { id: "D5", title: "GIN pending list", relevant: false, text: "GIN indexes buffer new postings in a fastupdate pending list before merging them during cleanup." },
      { id: "D6", title: "BRIN summaries", relevant: false, text: "BRIN indexes store min and max values per block range, which keeps them tiny for append-only time series." },
      { id: "D7", title: "Connection pooling", relevant: false, text: "PgBouncer multiplexes thousands of short client connections onto a small pool of backend processes." },
      { id: "D8", title: "Streaming replication", relevant: false, text: "Streaming replication ships write-ahead log records continuously from the primary to standby servers." },
      { id: "D9", title: "JSONB containment", relevant: false, text: "The @> operator checks whether a JSONB document contains all the key-value pairs on its right-hand side." },
      { id: "D10", title: "Guitar truss rod", relevant: false, text: "Adjusting a guitar truss rod in quarter turns counters string tension and restores comfortable action." },
    ],
  },
  {
    id: "modernbert-facts",
    label: "ModernBERT Embed facts (10 passages)",
    query: "What prefixes does modernbert-embed-base require for retrieval?",
    passages: [
      { id: "M1", title: "Task prefixes", relevant: true, text: "modernbert-embed-base requires task prefixes: prepend search_query: to queries and search_document: to the documents being indexed." },
      { id: "M2", title: "Nomic Embed lineage", relevant: true, text: "Like Nomic Embed, ModernBERT Embed was trained with instruction prefixes and expects the same search_query and search_document conventions." },
      { id: "M3", title: "Matryoshka 256", relevant: false, text: "Embeddings can be truncated to 256 dimensions for a 3x memory saving with a small drop in MTEB average." },
      { id: "M4", title: "Context length", relevant: false, text: "The ModernBERT backbone supports sequences of up to 8,192 tokens thanks to rotary embeddings and alternating attention." },
      { id: "M5", title: "Mean pooling", relevant: false, text: "Sentence embeddings are produced by mean pooling the last hidden state over non-padding tokens, followed by L2 normalisation." },
      { id: "M6", title: "E5 prefixes", relevant: false, text: "E5 models use query: and passage: prefixes, which differ from the Nomic-style prefixes." },
      { id: "M7", title: "BGE instruction", relevant: false, text: "BGE English models recommend a long instruction sentence before short queries but no prefix on passages." },
      { id: "M8", title: "Licence", relevant: false, text: "nomic-ai/modernbert-embed-base is released under the Apache-2.0 licence with ONNX exports." },
      { id: "M9", title: "Cross-encoder scoring", relevant: false, text: "A cross-encoder scores a query and a passage together and emits one relevance logit instead of separate vectors." },
      { id: "M10", title: "Tokenizer", relevant: false, text: "ModernBERT uses a modern BPE tokenizer with a 50,368-token vocabulary that handles code and whitespace well." },
    ],
  },
];
