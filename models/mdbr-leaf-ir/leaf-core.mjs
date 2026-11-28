// Pure, browser-free math, retrieval, MRL truncation, MMR diversity, 2D PCA, chunking,
// rank-shift, and formula-safe export utilities for MongoDB/mdbr-leaf-ir (Apache-2.0).

export const UPSTREAM_MODEL = "MongoDB/mdbr-leaf-ir";
export const ONNX_REPO = "MongoDB/mdbr-leaf-ir";
export const TASK = "feature-extraction";
export const CATALOGUE_TASK = "sentence-similarity";
export const LICENSE = "apache-2.0";
export const ARCHITECTURE = "BertModel (MiniLM-L6-v2 LEAF)";
export const POOLING = "mean";
export const EMBEDDING_DIM = 384;
export const MAX_CONTEXT_TOKENS = 512;
export const VOCAB_SIZE = 30522;
export const NUM_LAYERS = 6;
export const NUM_HEADS = 12;
export const PARAM_COUNT_M = 23;
export const WASM_DTYPE = "q8";
export const WASM_SIZE_MB = 23.17;
export const QUERY_PREFIX = "Represent this sentence for searching relevant passages: ";
export const MRL_DIMS = [64, 128, 256, 384];

// Stage 2 Multi-Model partner (reusing ../ms-marco-reranker/worker.js)
export const RERANKER_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2";
export const RERANKER_DTYPE = "q8";
export const RERANKER_SIZE_MB = 23.14;
export const RERANKER_LICENSE = "apache-2.0";

/** Format a query for asymmetric retrieval with optional MongoDB LEAF instruction prefix. */
export function formatQueryText(query, usePrefix = true) {
  const clean = String(query ?? "").trim();
  if (!clean) return "";
  if (!usePrefix) return clean;
  if (clean.startsWith(QUERY_PREFIX)) return clean;
  return `${QUERY_PREFIX}${clean}`;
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
 * Matryoshka Representation Learning (MRL) truncation:
 * slice the first `targetDim` dimensions of an embedding and L2 re-normalize.
 */
export function truncateMrl(vec, targetDim) {
  const d = Math.max(1, Math.min(vec.length, Math.floor(Number(targetDim) || vec.length)));
  const sliced = new Float32Array(d);
  for (let i = 0; i < d; i++) {
    sliced[i] = Number(vec[i]) || 0;
  }
  return l2Normalize(sliced).vector;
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
    return {
      dim: 0,
      l2: 0,
      min: 0,
      max: 0,
      mean: 0,
      std: 0,
      nanCount: 0,
      nearZeroPct: 0,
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
    return {
      topScore,
      secondScore,
      bestPos: topScore,
      bestNeg: secondScore,
      margin: topScore - secondScore,
      top1Relevant: true,
    };
  }
  const relSet = new Set(relevantIndices);
  let bestPos = -Infinity;
  let bestNeg = -Infinity;
  for (const r of ranked) {
    if (relSet.has(r.index)) {
      if (r.score > bestPos) bestPos = r.score;
    } else if (r.score > bestNeg) {
      if (r.score > bestNeg) bestNeg = r.score;
    }
  }
  if (!Number.isFinite(bestPos)) bestPos = 0;
  if (!Number.isFinite(bestNeg)) bestNeg = 0;
  return {
    topScore,
    secondScore,
    bestPos,
    bestNeg,
    margin: bestPos - bestNeg,
    top1Relevant: relSet.has(ranked[0].index),
  };
}

/**
 * Maximal Marginal Relevance (MMR) selection for diverse semantic retrieval.
 * lambda = 1.0 equals pure cosine relevance; smaller lambda penalizes redundancy.
 */
export function mmrSelect(queryVec, docVecs, items = null, { topK = 5, lambda = 0.65 } = {}) {
  const n = docVecs.length;
  const k = Math.max(0, Math.min(n, Math.floor(Number(topK) || n)));
  const lam = Math.max(0, Math.min(1, Number(lambda)));
  if (k === 0) return [];

  const relScores = docVecs.map((v) => cosineSimilarity(queryVec, v));
  const selected = [];
  const chosen = new Set();

  for (let step = 0; step < k; step++) {
    let bestIdx = -1;
    let bestMmr = -Infinity;
    let bestMaxSim = 0;

    for (let i = 0; i < n; i++) {
      if (chosen.has(i)) continue;
      let maxSim = 0;
      if (selected.length > 0) {
        maxSim = -Infinity;
        for (const s of selected) {
          const sim = cosineSimilarity(docVecs[i], docVecs[s.index]);
          if (sim > maxSim) maxSim = sim;
        }
      }
      const mmrScore = selected.length === 0
        ? relScores[i]
        : lam * relScores[i] - (1 - lam) * maxSim;

      if (mmrScore > bestMmr + 1e-12 || (Math.abs(mmrScore - bestMmr) <= 1e-12 && i < bestIdx)) {
        bestMmr = mmrScore;
        bestIdx = i;
        bestMaxSim = selected.length === 0 ? 0 : maxSim;
      }
    }

    if (bestIdx < 0) break;
    chosen.add(bestIdx);
    selected.push({
      index: bestIdx,
      rank: step + 1,
      score: relScores[bestIdx],
      mmrScore: bestMmr,
      maxRedundancy: bestMaxSim,
      item: items ? items[bestIdx] : null,
    });
  }
  return selected;
}

/**
 * Evaluate MRL (Matryoshka) truncation sensitivity across candidate dimensions
 * (64d / 128d / 256d / 384d) without re-running the encoder.
 */
export function computeMrlRetentionCurve(queryVec, docVecs, relevantIndices = [0], dims = MRL_DIMS) {
  const relSet = new Set(relevantIndices);
  const fullDim = queryVec.length || EMBEDDING_DIM;
  const fullRanked = rankByQuery(queryVec, docVecs);
  const fullMargin = computeRetrievalMargin(fullRanked, relevantIndices);
  const baselineTop = fullMargin.bestPos || 1e-6;

  return dims.map((rawDim) => {
    const dim = Math.min(fullDim, rawDim);
    const qT = truncateMrl(queryVec, dim);
    const dT = docVecs.map((v) => truncateMrl(v, dim));
    const ranked = rankByQuery(qT, dT);
    const stats = computeRetrievalMargin(ranked, relevantIndices);
    const targetEntry = ranked.find((r) => relSet.has(r.index));
    const targetRank = targetEntry ? targetEntry.rank : ranked.length;
    const retentionPct = Math.max(0, Math.min(125, (stats.bestPos / baselineTop) * 100));
    return {
      dim,
      topHit: stats.top1Relevant,
      targetRank,
      bestPos: stats.bestPos,
      bestNeg: stats.bestNeg,
      margin: stats.margin,
      retentionPct,
      fp32Bytes: dim * 4,
      int8Bytes: dim,
      binaryBytes: Math.ceil(dim / 8),
      sizeReductionPct: Math.round((1 - dim / fullDim) * 100),
    };
  });
}

/**
 * Evaluate a batch of labeled queries against ranked doc results -> Recall@1, Recall@3, MRR.
 */
export function evaluateBatchQueries(evalCases, rankedLists) {
  const details = [];
  let hitsAt1 = 0;
  let hitsAt3 = 0;
  let mrrSum = 0;
  let marginSum = 0;

  for (let i = 0; i < evalCases.length; i++) {
    const c = evalCases[i];
    const ranked = rankedLists[i] || [];
    const expected = new Set(c.expectedIds || []);
    let firstRank = null;
    let bestPos = -Infinity;
    let bestNeg = -Infinity;
    for (const r of ranked) {
      const docId = r.item?.id ?? String(r.index);
      const isRel = expected.has(docId);
      if (isRel) {
        if (firstRank === null) firstRank = r.rank;
        if (r.score > bestPos) bestPos = r.score;
      } else if (r.score > bestNeg) {
        bestNeg = r.score;
      }
    }
    const hit1 = firstRank === 1;
    const hit3 = firstRank !== null && firstRank <= 3;
    const rr = firstRank !== null ? 1 / firstRank : 0;
    const margin = Number.isFinite(bestPos) && Number.isFinite(bestNeg) ? bestPos - bestNeg : 0;

    if (hit1) hitsAt1 += 1;
    if (hit3) hitsAt3 += 1;
    mrrSum += rr;
    marginSum += margin;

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
      margin,
    });
  }

  const n = Math.max(1, evalCases.length);
  return {
    count: evalCases.length,
    recallAt1: evalCases.length ? hitsAt1 / n : 0,
    recallAt3: evalCases.length ? hitsAt3 / n : 0,
    mrr: evalCases.length ? mrrSum / n : 0,
    avgMargin: evalCases.length ? marginSum / n : 0,
    details,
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
 * Pair Stage 1 (MDBR-LEAF-IR bi-encoder) candidate rankings with Stage 2 (MS MARCO cross-encoder)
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

  // Sort rows by final Stage 2 rank for tabular presentation while preserving stage1Rank.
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

  return {
    rows,
    spearman: Math.max(-1, Math.min(1, spearman)),
    top1Changed,
    maxPromotion,
    maxDemotion,
  };
}

/**
 * Chunk arbitrary text into clean passages for local semantic indexing.
 * Supports "paragraphs" (blank-line split + long-paragraph windowing), "lines", or "auto".
 */
export function chunkDocumentText(rawText, { maxChars = 420, overlapChars = 60, mode = "auto" } = {}) {
  const text = String(rawText ?? "").replace(/\r\n/g, "\n").trim();
  if (!text) return [];

  const limit = Math.max(80, Math.floor(Number(maxChars) || 420));
  const overlap = Math.max(0, Math.min(Math.floor(limit / 2), Math.floor(Number(overlapChars) || 60)));

  let rawBlocks;
  if (mode === "lines") {
    rawBlocks = text.split("\n").map((s) => s.trim()).filter(Boolean);
  } else {
    const paras = text.split(/\n{2,}/).map((s) => s.replace(/\s+/g, " ").trim()).filter(Boolean);
    if (mode === "auto" && paras.length <= 1 && text.includes("\n")) {
      rawBlocks = text.split("\n").map((s) => s.trim()).filter(Boolean);
    } else {
      rawBlocks = paras;
    }
  }

  const chunks = [];
  for (const block of rawBlocks) {
    if (block.length <= limit) {
      chunks.push(block);
      continue;
    }
    let start = 0;
    while (start < block.length) {
      let end = Math.min(block.length, start + limit);
      if (end < block.length) {
        const lastSpace = block.lastIndexOf(" ", end);
        if (lastSpace > start + Math.floor(limit * 0.55)) {
          end = lastSpace;
        }
      }
      const slice = block.slice(start, end).trim();
      if (slice) chunks.push(slice);
      if (end >= block.length) break;
      start = Math.max(start + 1, end - overlap);
    }
  }
  return chunks;
}

/**
 * Parse an uploaded .txt, .md, or .json document into normalized { id, title, text } corpus items.
 */
export function parseUploadedCorpus(rawText, filename = "upload.txt", { maxChars = 420 } = {}) {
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
      const pieces = chunkDocumentText(body || heading, { maxChars });
      pieces.forEach((piece, pIdx) => {
        items.push({
          id: `MD-${counter}`,
          title: pieces.length > 1 ? `${heading} (${pIdx + 1}/${pieces.length})` : heading,
          text: piece,
        });
        counter += 1;
      });
    }
    return items;
  }

  const pieces = chunkDocumentText(rawText, { maxChars, mode: "auto" });
  return pieces.map((text, idx) => ({
    id: `TXT-${idx + 1}`,
    title: `${baseName} #${idx + 1}`,
    text,
  }));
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

/** Format structured export payload with canonical MongoDB/mdbr-leaf-ir provenance metadata. */
export function formatExportJson(payload) {
  return JSON.stringify(
    {
      upstreamModel: UPSTREAM_MODEL,
      onnxRepo: ONNX_REPO,
      license: LICENSE,
      task: TASK,
      catalogueTask: CATALOGUE_TASK,
      pooling: POOLING,
      dim: EMBEDDING_DIM,
      dtype: WASM_DTYPE,
      sizeMB: WASM_SIZE_MB,
      queryPrefix: QUERY_PREFIX,
      ...payload,
    },
    null,
    2,
  );
}

// ── Curated Grounded Presets Across All 5 Routes ─────────────────────────────

export const OVERVIEW_PRESETS = [
  {
    id: "web-storage",
    label: "Browser Storage & Offline Cache",
    query: "How do I persist large ML model weights offline in the browser without blocking the UI thread?",
    passages: [
      {
        id: "P1",
        title: "OPFS + Web Worker Streaming",
        relevant: true,
        text: "The Origin Private File System (OPFS) lets a dedicated Web Worker stream gigabyte-scale binary weights directly to sandboxed local storage without blocking main-thread rendering or duplicating memory.",
      },
      {
        id: "P2",
        title: "Cache Storage & Persistent Quota",
        relevant: true,
        text: "Calling navigator.storage.persist() alongside the Cache Storage API preserves downloaded ONNX tensors across reloads so returning visitors skip the network transfer.",
      },
      {
        id: "P3",
        title: "CSS Grid & Subgrid Layout",
        relevant: false,
        text: "CSS subgrid aligns nested card headers and footers across sibling tracks so editorial layouts stay crisp from 360px phones to wide desktop monitors.",
      },
      {
        id: "P4",
        title: "HTTP Cookies Size Limit",
        relevant: false,
        text: "Browser cookies are capped around 4 KB per entry and are attached to every matching HTTP request header, making them suited only for tiny session identifiers.",
      },
      {
        id: "P5",
        title: "Sourdough Bulk Fermentation",
        relevant: false,
        text: "Cold-proofing shaped sourdough loaves at 4 degrees Celsius overnight slows yeast activity while lactic acid bacteria develop a tangy crust.",
      },
      {
        id: "P6",
        title: "Vector Index Quantization",
        relevant: false,
        text: "Compressing 384-dimensional float32 embeddings into scalar int8 or 1-bit binary vectors cuts index RAM by 4x to 32x while keeping high recall.",
      },
    ],
  },
  {
    id: "db-indexing",
    label: "Database Indexing & Retrieval",
    query: "Why do asymmetric bi-encoders add a special instruction prefix only to search queries?",
    passages: [
      {
        id: "P1",
        title: "Query vs Passage Role Alignment",
        relevant: true,
        text: "Short user questions and long factual passages have different phrasing distributions; prepending a query instruction shifts the question vector into the same neighborhood as answering documents while documents stay unprefixed at index time.",
      },
      {
        id: "P2",
        title: "LEAF Teacher-Aligned Distillation",
        relevant: true,
        text: "MongoDB LEAF distills a compact 23M-parameter MiniLM student to align with a larger teacher embedding space, allowing asymmetric query encoding with high BEIR retrieval accuracy.",
      },
      {
        id: "P3",
        title: "B-Tree Range Scans",
        relevant: false,
        text: "A balanced B-tree index stores keys in sorted order on disk pages, enabling logarithmic point lookups and fast contiguous range scans on timestamps.",
      },
      {
        id: "P4",
        title: "Write-Ahead Logging Crash Recovery",
        relevant: false,
        text: "Write-ahead logging flushes sequential mutation records to durable storage before dirty buffer-pool pages are written back to heap files.",
      },
      {
        id: "P5",
        title: "GraphQL Schema Stitching",
        relevant: false,
        text: "Schema federation combines independent microservice type graphs behind a single gateway planner that batches downstream resolver calls.",
      },
      {
        id: "P6",
        title: "Solar Eclipse Corona Photography",
        relevant: false,
        text: "During totality, bracketed shutter exposures capture both inner crimson prominences and faint outer coronal streamers without clipping highlights.",
      },
    ],
  },
  {
    id: "tls-security",
    label: "TLS & Web Security",
    query: "How does COOP and COEP unlock SharedArrayBuffer for multi-threaded WebAssembly?",
    passages: [
      {
        id: "P1",
        title: "Cross-Origin Isolation Headers",
        relevant: true,
        text: "Serving Cross-Origin-Opener-Policy: same-origin and Cross-Origin-Embedder-Policy: require-corp places a page in a cross-origin isolated browsing context, re-enabling SharedArrayBuffer for pthreads in WASM.",
      },
      {
        id: "P2",
        title: "Spectre Mitigation & Process Isolation",
        relevant: true,
        text: "Browsers gate high-resolution timers and shared worker memory behind cross-origin isolation so untrusted third-party resources cannot share an address space with sensitive documents.",
      },
      {
        id: "P3",
        title: "TLS 1.3 1-RTT Handshake",
        relevant: false,
        text: "TLS 1.3 trims legacy cipher suites and completes key exchange in a single round trip using ephemeral elliptic-curve Diffie-Hellman parameters.",
      },
      {
        id: "P4",
        title: "Content Security Policy Nonces",
        relevant: false,
        text: "Per-request cryptographic nonces let strict Content-Security-Policy headers allow verified inline scripts while blocking injected markup.",
      },
      {
        id: "P5",
        title: "OAuth PKCE Proof Key",
        relevant: false,
        text: "Proof Key for Code Exchange binds public browser OAuth redirects to a hashed verifier secret so intercepted authorization codes cannot be replayed.",
      },
      {
        id: "P6",
        title: "Monsoon Wind Reversals",
        relevant: false,
        text: "Seasonal differential heating between continental interiors and adjacent oceans drives summer onshore moisture flow across South Asia.",
      },
    ],
  },
];

export const BASICS_PRESETS = [
  {
    id: "mrl-retrieval",
    label: "Asymmetric IR + MRL Probe",
    query: "Which compact embedding model ranks first on BEIR under 100M parameters?",
    relevantIndices: [0, 1],
    passages: [
      {
        id: "D1",
        label: "LEAF BEIR #1",
        text: "MongoDB mdbr-leaf-ir has 23 million parameters and ranks first on the BEIR retrieval benchmark among models with at most 100M parameters, scoring 53.55 nDCG@10.",
      },
      {
        id: "D2",
        label: "Matryoshka Truncation",
        text: "Trained with Matryoshka Representation Learning, mdbr-leaf-ir embeddings can be truncated from 384 dimensions down to 256 or 128 dimensions while retaining retrieval quality.",
      },
      {
        id: "D3",
        label: "Lexical Distractor (BM25)",
        text: "BM25 is a classic lexical ranking formula that scores term frequency and inverse document frequency without neural parameters or dense vectors.",
      },
      {
        id: "D4",
        label: "Near-Miss (Audio ASR)",
        text: "Whisper tiny is a 39M-parameter sequence-to-sequence speech recognition model trained on multilingual audio transcripts rather than text search.",
      },
      {
        id: "D5",
        label: "Unrelated (Botany)",
        text: "Mycorrhizal fungi form symbiotic filaments around forest tree roots, trading soil phosphorus for photosynthetic sugars.",
      },
      {
        id: "D6",
        label: "Unrelated (Astronomy)",
        text: "Europa harbors a salty liquid ocean beneath a fractured water-ice crust flexed continuously by Jupiter's tidal gravity.",
      },
    ],
  },
  {
    id: "rag-chunking",
    label: "RAG Chunking & Reranking",
    query: "How can I reduce hallucinated answers in a local browser RAG pipeline?",
    relevantIndices: [0, 1],
    passages: [
      {
        id: "D1",
        label: "Retrieve + Cross-Encoder",
        text: "Pairing a fast bi-encoder retriever with a second-stage cross-encoder reranker ensures only passages that directly answer the question enter the language model context window.",
      },
      {
        id: "D2",
        label: "Overlap Chunking + Citations",
        text: "Splitting manuals into 300-to-500-character chunks with sentence overlap and requiring verbatim source IDs keeps local RAG responses grounded in retrieved facts.",
      },
      {
        id: "D3",
        label: "Near-Miss (Browser Canvas)",
        text: "HiDPI canvas rendering scales backing pixels by window.devicePixelRatio so crisp typography and plots avoid blur on retina displays.",
      },
      {
        id: "D4",
        label: "Near-Miss (WebGPU Shaders)",
        text: "WGSL compute shaders parallelize matrix multiplication across GPU workgroups for fast client-side neural network execution.",
      },
      {
        id: "D5",
        label: "Unrelated (Espresso)",
        text: "Pulling an espresso shot at 9 bars with finely ground medium-roast beans extracts a syrupy crema in roughly 28 seconds.",
      },
      {
        id: "D6",
        label: "Unrelated (Aviation)",
        text: "Winglets curved upward at aircraft wingtips weaken induced drag vortices and trim fuel burn on long-haul cruise segments.",
      },
    ],
  },
];

export const KB_PRESETS = [
  {
    id: "webai-handbook",
    label: "Web AI Engineering FAQ (10 docs)",
    documents: [
      {
        id: "KB-01",
        title: "Off-Main-Thread Web Workers",
        text: "Always execute ONNX and Transformers.js inference inside a dedicated module Web Worker so clicks, typing, and scrolling remain below a 50 ms Interaction to Next Paint budget.",
      },
      {
        id: "KB-02",
        title: "Service Worker Double-Storage Trap",
        text: "Never copy Hugging Face model blobs into a custom Service Worker cache. Transformers.js manages its own transformers-cache; intercepting and duplicating multi-megabyte weights triggers origin storage eviction.",
      },
      {
        id: "KB-03",
        title: "Asymmetric Query Prefix Rule",
        text: "For MongoDB mdbr-leaf-ir, prepend 'Represent this sentence for searching relevant passages: ' to search queries while leaving stored document passages unprefixed.",
      },
      {
        id: "KB-04",
        title: "Matryoshka Dimension Compression",
        text: "Truncating 384-d LEAF vectors to 128-d and re-normalizing cuts vector index memory by 67% with minimal loss in retrieval accuracy.",
      },
      {
        id: "KB-05",
        title: "Scalar int8 Vector Quantization",
        text: "Calibrating float32 embeddings into int8 between -0.3 and +0.3 shrinks storage 4x while dot products stay tightly correlated with float cosine scores.",
      },
      {
        id: "KB-06",
        title: "Cross-Encoder Second-Stage Reranking",
        text: "Use a fast bi-encoder to recall top candidates in milliseconds, then run a cross-encoder like MS MARCO MiniLM over the shortlist so self-attention compares query and passage tokens jointly.",
      },
      {
        id: "KB-07",
        title: "WebGPU Adapter Verification",
        text: "Checking 'gpu' in navigator is insufficient because headless or virtualized browsers can expose the property without a usable adapter. Always await navigator.gpu.requestAdapter() before selecting WebGPU.",
      },
      {
        id: "KB-08",
        title: "Accessible Tap Targets & Focus",
        text: "Interactive controls on desktop and mobile must maintain at least 44x44 CSS pixels of hit area and display a visible high-contrast focus ring for keyboard navigation.",
      },
      {
        id: "KB-09",
        title: "Formula-Safe CSV Exports",
        text: "Neutralize user-controlled cells starting with '=', '+', '-', '@', tab, or newline by prefixing a single quote before RFC 4180 quoting so spreadsheets never execute injected formulas.",
      },
      {
        id: "KB-10",
        title: "Two-Phase Model Disposal",
        text: "Increment worker disposeEpoch synchronously before queuing operations, call pipe.dispose() during teardown, and suppress expected disposal rejections in UI handlers to avoid false error flashes.",
      },
    ],
    evalQueries: [
      { query: "Why shouldn't my service worker cache ONNX weight files twice?", expectedIds: ["KB-02"] },
      { query: "What prompt prefix does mdbr-leaf-ir expect on search queries?", expectedIds: ["KB-03"] },
      { query: "How do I safely verify WebGPU support before loading a GPU pipeline?", expectedIds: ["KB-07"] },
      { query: "How do I prevent Excel formula injection in exported CSV tables?", expectedIds: ["KB-09"] },
    ],
  },
  {
    id: "cloud-ops-runbook",
    label: "Cloud Incident Runbook (10 docs)",
    documents: [
      {
        id: "OPS-01",
        title: "Connection Pool Exhaustion",
        text: "When API pods throw ETIMEDOUT acquiring database connections, inspect pg_stat_activity for idle-in-transaction sessions and lower statement_timeout before scaling read replicas.",
      },
      {
        id: "OPS-02",
        title: "TLS Certificate Expiry Rollover",
        text: "Rotate edge TLS leaf certificates at least 14 days before expiration via ACME DNS-01 challenges and verify the full intermediate chain with openssl s_client.",
      },
      {
        id: "OPS-03",
        title: "CDN Cache Stampede Mitigation",
        text: "Enable stale-while-revalidate and request coalescing at the edge proxy so a hot key expiration triggers a single origin fill instead of thousands of concurrent misses.",
      },
      {
        id: "OPS-04",
        title: "Dead-Letter Queue Replay",
        text: "Before replaying messages from the dead-letter queue, confirm idempotency keys are enforced by downstream consumers and cap replay throughput to 20% of baseline traffic.",
      },
      {
        id: "OPS-05",
        title: "Memory Leak Heap Profiling",
        text: "Capture three spaced V8 heap snapshots under steady load and compare retained object counts between snapshots two and three to isolate unbounded closures or event listeners.",
      },
      {
        id: "OPS-06",
        title: "Canary Rollback Thresholds",
        text: "Automatically halt a canary deployment and roll back to the previous immutable image digest if 5xx error rate exceeds 0.5% or p99 latency doubles over five consecutive minutes.",
      },
      {
        id: "OPS-07",
        title: "Zero-Downtime Schema Migration",
        text: "Use the expand-and-contract pattern: add nullable columns first, dual-write from application code, backfill historical rows in throttled batches, and drop old columns in a later release.",
      },
      {
        id: "OPS-08",
        title: "Rate Limiter Token Bucket",
        text: "Protect public search endpoints with a per-tenant sliding window or token bucket limiter returning HTTP 429 and an explicit Retry-After header.",
      },
      {
        id: "OPS-09",
        title: "DNS TTL Pre-Migration Lowering",
        text: "Drop authoritative A and CNAME record TTLs to 60 seconds at least 24 hours ahead of a traffic cutover so recursive resolvers pick up new load balancer IPs rapidly.",
      },
      {
        id: "OPS-10",
        title: "Read-Replica Replication Lag",
        text: "Route read-your-own-writes sessions to the primary database whenever WAL replay lag on read replicas exceeds 250 milliseconds.",
      },
    ],
    evalQueries: [
      { query: "How do we stop thousands of origin requests when a popular CDN object expires?", expectedIds: ["OPS-03"] },
      { query: "How can we add a database column without taking the service offline?", expectedIds: ["OPS-07"] },
      { query: "What should we check when pods time out waiting for Postgres connections?", expectedIds: ["OPS-01"] },
      { query: "When should canary traffic automatically revert to the previous container?", expectedIds: ["OPS-06"] },
    ],
  },
];

export const CONSTELLATION_PRESETS = [
  {
    id: "tech-constellation",
    label: "5-Topic Engineering Atlas (20 passages)",
    suggestedQueries: [
      "How do I index embeddings with low memory overhead?",
      "Preventing XSS and cross-origin leaks in browser apps",
      "Running neural networks on WebAssembly threads",
      "Designing responsive accessible mobile interfaces",
    ],
    passages: [
      // Cluster 0: Databases & Search
      { id: "DB1", cluster: "Databases", label: "HNSW Graph Index", text: "Hierarchical Navigable Small World graphs connect nearby vectors in layered skip-lists for sub-millisecond approximate nearest neighbor search." },
      { id: "DB2", cluster: "Databases", label: "MRL Vector Compression", text: "Matryoshka embeddings pack coarse semantics into the leading 64 to 128 dimensions so vector databases shrink index RAM dramatically." },
      { id: "DB3", cluster: "Databases", label: "LSM-Tree Compaction", text: "Log-structured merge trees buffer writes sequentially in memory tables and periodically merge immutable sorted string tables on disk." },
      { id: "DB4", cluster: "Databases", label: "MVCC Snapshots", text: "Multi-version concurrency control lets analytical readers observe a consistent point-in-time snapshot without blocking concurrent row updates." },
      // Cluster 1: Browser AI & ML
      { id: "ML1", cluster: "Browser AI", label: "INT8 ONNX Quantization", text: "Dynamic 8-bit integer weight quantization shrinks transformer checkpoints 4x and accelerates CPU SIMD matrix products in ONNX Runtime Web." },
      { id: "ML2", cluster: "Browser AI", label: "Knowledge Distillation", text: "Teacher-student distillation trains a tiny 6-layer MiniLM encoder to match the cosine geometry of a much larger teacher model." },
      { id: "ML3", cluster: "Browser AI", label: "WebGPU Compute Shaders", text: "Dispatching tiled matmul kernels over WebGPU workgroups unlocks hardware-accelerated neural inference directly inside a browser tab." },
      { id: "ML4", cluster: "Browser AI", label: "Cross-Encoder Rerank", text: "Concatenating query and passage tokens inside a cross-encoder lets every attention head inspect fine-grained term alignment." },
      // Cluster 2: Web Security
      { id: "SEC1", cluster: "Security", label: "CSP Script Nonces", text: "Strict Content Security Policy nonces ensure only server-authorized script blocks execute, stopping reflected and stored XSS payloads." },
      { id: "SEC2", cluster: "Security", label: "COOP / COEP Isolation", text: "Cross-origin opener and embedder policies isolate a document's process boundary to mitigate Spectre side channels and unlock SharedArrayBuffer." },
      { id: "SEC3", cluster: "Security", label: "Passkeys & WebAuthn", text: "Phishing-resistant WebAuthn credentials bind cryptographic public-key signatures directly to the relying party origin." },
      { id: "SEC4", cluster: "Security", label: "DOM Sanitization", text: "Constructing UI via textContent and createElement instead of raw HTML string interpolation eliminates DOM-based injection sinks." },
      // Cluster 3: Frontend & A11y
      { id: "UI1", cluster: "Frontend UX", label: "44px Touch Targets", text: "Sizing buttons, chips, and file upload hitboxes to at least 44 by 44 CSS pixels prevents mis-taps on narrow mobile viewports." },
      { id: "UI2", cluster: "Frontend UX", label: "Container Queries", text: "CSS container queries adapt card layouts based on their parent container width rather than global viewport breakpoints." },
      { id: "UI3", cluster: "Frontend UX", label: "ARIA Live Regions", text: "Polite aria-live status banners announce asynchronous model download progress and inference completions to screen reader users." },
      { id: "UI4", cluster: "Frontend UX", label: "View Transitions", text: "Cross-document CSS view transitions morph page states smoothly while automatically honoring prefers-reduced-motion." },
      // Cluster 4: Networking & Edge
      { id: "NET1", cluster: "Networking", label: "HTTP/3 QUIC Streams", text: "QUIC multiplexes independent streams over UDP with 0-RTT resumption so a single dropped packet never stalls sibling downloads." },
      { id: "NET2", cluster: "Networking", label: "Range Resume Downloads", text: "Combining HTTP Range headers with strong ETag If-Range validators allows browsers to resume interrupted multi-megabyte weight downloads." },
      { id: "NET3", cluster: "Networking", label: "Edge Stale-While-Revalidate", text: "Serving cached CDN assets immediately while refreshing in the background eliminates tail-latency spikes at global edge PoPs." },
      { id: "NET4", cluster: "Networking", label: "Brotli Static Compression", text: "Pre-compressing JavaScript bundles and JSON vocabularies with Brotli shrinks wire payloads by 20% over gzip." },
    ],
  },
  {
    id: "science-constellation",
    label: "5-Topic Natural Science Map (15 passages)",
    suggestedQueries: [
      "How do deep-sea creatures produce light without sunlight?",
      "Why do bees communicate flower distance by dancing?",
      "How does Jupiter's gravity warm icy moons?",
    ],
    passages: [
      { id: "AST1", cluster: "Astronomy", label: "Tidal Heating on Europa", text: "Jupiter's elliptical gravitational pull flexes Europa's rocky mantle, generating internal heat that sustains a subsurface liquid ocean." },
      { id: "AST2", cluster: "Astronomy", label: "Pulsar Timing Arrays", text: "Rapidly spinning neutron stars sweep radio beams across space with atomic-clock regularity, enabling gravitational wave detection." },
      { id: "AST3", cluster: "Astronomy", label: "Exoplanet Transit Dips", text: "When a distant planet crosses in front of its host star, tiny periodic brightness dips reveal its orbital radius and atmosphere." },
      { id: "OCN1", cluster: "Oceanography", label: "Bioluminescent Luciferin", text: "Deep-sea lanternfish and anglerfish oxidize luciferin proteins via luciferase enzymes to emit cold blue light in the midnight zone." },
      { id: "OCN2", cluster: "Oceanography", label: "Hydrothermal Vent Ecosystems", text: "Chemosynthetic bacteria around black smoker vents convert dissolved hydrogen sulfide into organic carbon without any sunlight." },
      { id: "OCN3", cluster: "Oceanography", label: "Thermohaline Circulation", text: "Cold salty North Atlantic water sinks to the abyssal floor, driving a planetary conveyor belt that redistributes equatorial heat." },
      { id: "BOT1", cluster: "Botany", label: "Stomatal Gas Exchange", text: "Microscopic leaf guard cells swell or shrink to open stomata for carbon dioxide intake while minimizing water vapor loss." },
      { id: "BOT2", cluster: "Botany", label: "Mycorrhizal Root Networks", text: "Underground fungal hyphae link neighboring forest trees, exchanging mineral phosphorus and chemical stress signals." },
      { id: "BOT3", cluster: "Botany", label: "C4 Photosynthesis", text: "Tropical grasses concentrate carbon dioxide around Rubisco enzymes inside bundle-sheath cells to stay efficient in hot dry air." },
      { id: "ENT1", cluster: "Entomology", label: "Honeybee Waggle Dance", text: "Foraging honeybees perform figure-eight waggle dances inside dark hives whose angle and duration encode flower direction and distance." },
      { id: "ENT2", cluster: "Entomology", label: "Monarch Sun Compass", text: "Migrating monarch butterflies combine polarized skylight cues with a circadian antennal clock to fly thousands of kilometers south." },
      { id: "ENT3", cluster: "Entomology", label: "Leafcutter Fungus Farms", text: "Leafcutter ants harvest fresh foliage not to eat directly, but to fertilize underground gardens of symbiotic fungus." },
      { id: "ACO1", cluster: "Acoustics", label: "Bat Echolocation Chirps", text: "Insectivorous bats emit ultrasonic frequency-modulated pulses and measure microsecond echo delays to map flying moths in pitch darkness." },
      { id: "ACO2", cluster: "Acoustics", label: "Helmholtz Cavity Resonance", text: "Blowing air across a bottle neck oscillates the trapped air plug against the elastic volume inside at a single resonant pitch." },
      { id: "ACO3", cluster: "Acoustics", label: "Harmonic Overtone Series", text: "A plucked violin string vibrates simultaneously at integer multiples of its fundamental frequency, giving the instrument its warm timbre." },
    ],
  },
];

export const MULTIMODEL_PRESETS = [
  {
    id: "worker-storage-search",
    label: "Worker Binary Storage Search (10 passages)",
    query: "Which browser storage API lets a dedicated Web Worker persist binary files quickly without blocking the main thread?",
    passages: [
      {
        id: "C1",
        title: "localStorage Synchronous Trap",
        relevant: false,
        text: "window.localStorage is a synchronous browser storage API limited to 5 MB of strings on the main thread; dedicated Web Workers cannot access localStorage at all.",
      },
      {
        id: "C2",
        title: "OPFS SyncAccessHandle in Workers",
        relevant: true,
        text: "The Origin Private File System (OPFS) runs natively inside dedicated Web Workers and exposes createSyncAccessHandle() for fast, non-blocking binary file persistence.",
      },
      {
        id: "C3",
        title: "IndexedDB Async Worker Access",
        relevant: true,
        text: "IndexedDB is available in both window contexts and Web Workers, storing structured cloneable records and ArrayBuffers asynchronously across browser restarts.",
      },
      {
        id: "C4",
        title: "sessionStorage Tab Scope",
        relevant: false,
        text: "sessionStorage mirrors the localStorage key-value string API for a single tab session and is likewise unavailable inside Web Workers.",
      },
      {
        id: "C5",
        title: "Cache Storage for HTTP Responses",
        relevant: true,
        text: "The Cache Storage API (caches.open) is exposed on WorkerGlobalScope so workers can read and store Response streams such as ONNX model weights.",
      },
      {
        id: "C6",
        title: "localStorage Quota Comparison",
        relevant: false,
        text: "Comparing browser storage APIs: localStorage is capped near 5 MB of UTF-16 strings and blocks the main thread on every setItem call.",
      },
      {
        id: "C7",
        title: "Web Worker MessagePort Transfer",
        relevant: false,
        text: "Transferring an ArrayBuffer via postMessage moves ownership to a Web Worker in constant time without copying bytes across heaps.",
      },
      {
        id: "C8",
        title: "BroadcastChannel Tab Sync",
        relevant: false,
        text: "BroadcastChannel relays lightweight pub/sub events between tabs and workers on the same origin without persisting messages to disk.",
      },
      {
        id: "C9",
        title: "CSS Custom Properties Cascade",
        relevant: false,
        text: "CSS custom properties inherit down the DOM tree and adapt automatically to prefers-color-scheme media queries.",
      },
      {
        id: "C10",
        title: "Document.cookie HttpOnly Flag",
        relevant: false,
        text: "Marking authentication cookies HttpOnly prevents client-side JavaScript from reading them via document.cookie.",
      },
    ],
  },
  {
    id: "db-latency",
    label: "Database Production Search (10 passages)",
    query: "Why does high write throughput slow down secondary B-tree indexes in PostgreSQL?",
    passages: [
      {
        id: "D1",
        title: "HOT Update Bypass Failure",
        relevant: true,
        text: "Every secondary B-tree index referencing a modified column forces PostgreSQL to disable Heap-Only Tuple (HOT) updates and insert a new index entry plus WAL record on every UPDATE.",
      },
      {
        id: "D2",
        title: "B-Tree Read Selectivity Overview",
        relevant: false,
        text: "PostgreSQL secondary B-tree indexes dramatically speed up high-selectivity WHERE clauses and ORDER BY queries when tables grow past millions of rows.",
      },
      {
        id: "D3",
        title: "Random Page Splits & Write Amplification",
        relevant: true,
        text: "Inserting non-monotonic keys such as random UUIDv4s into secondary B-tree indexes scatters writes across cold leaf pages, triggering frequent page splits and cache eviction.",
      },
      {
        id: "D4",
        title: "Autovacuum Dead-Tuple Cleanup",
        relevant: true,
        text: "High write churn leaves dead tuple pointers across every secondary B-tree index, forcing autovacuum workers to scan and clean far more index pages.",
      },
      {
        id: "D5",
        title: "GIN Full-Text Index Pending List",
        relevant: false,
        text: "GIN inverted indexes buffer document token postings inside a fastupdate pending list before merging them during cleanup.",
      },
      {
        id: "D6",
        title: "BRIN Block Range Tiny Footprint",
        relevant: false,
        text: "BRIN indexes store only min/max summaries per block range, making them tiny for append-only time-series tables.",
      },
      {
        id: "D7",
        title: "PostgreSQL Connection Pooling",
        relevant: false,
        text: "PgBouncer multiplexes thousands of short-lived client connections onto a bounded pool of backend Postgres processes.",
      },
      {
        id: "D8",
        title: "Read Replica Streaming WAL",
        relevant: false,
        text: "Streaming replication ships write-ahead log segments continuously from primary to standby PostgreSQL instances.",
      },
      {
        id: "D9",
        title: "JSONB Containment Operator",
        relevant: false,
        text: "The PostgreSQL @> containment operator checks whether a left-hand JSONB document embeds all key-value pairs on the right.",
      },
      {
        id: "D10",
        title: "Acoustic Guitar Truss Rod",
        relevant: false,
        text: "Adjusting a guitar neck truss rod in quarter-turn increments counters string tension to restore comfortable fret action.",
      },
    ],
  },
  {
    id: "leaf-asymmetric",
    label: "LEAF Distillation & MRL (10 passages)",
    query: "Can mdbr-leaf-ir query embeddings search documents indexed by snowflake-arctic-embed-m-v1.5?",
    passages: [
      {
        id: "L1",
        title: "Teacher-Aligned Asymmetric Retrieval",
        relevant: true,
        text: "Yes — via its SentenceTransformers 2_Dense (384 to 768) projection layer, mdbr-leaf-ir aligns directly with Snowflake/snowflake-arctic-embed-m-v1.5 so fast 23M-param query embeddings can search documents indexed once by the larger teacher.",
      },
      {
        id: "L2",
        title: "Standard Symmetric Mode",
        relevant: false,
        text: "In symmetric mode, mdbr-leaf-ir encodes both queries (with the search prefix) and documents with the same 23M-parameter checkpoint, reaching 53.55 BEIR nDCG@10.",
      },
      {
        id: "L3",
        title: "Asymmetric BEIR Boost (54.03)",
        relevant: true,
        text: "Running mdbr-leaf-ir as the query encoder over snowflake-arctic-embed-m-v1.5 document vectors raises average BEIR nDCG@10 from 53.55 to 54.03 while keeping query latency tiny.",
      },
      {
        id: "L4",
        title: "Snowflake Arctic Embed XS",
        relevant: false,
        text: "snowflake-arctic-embed-xs is another 23M-parameter retrieval model scoring 50.15 on BEIR, but its vector space is distinct from larger teacher checkpoints unless aligned.",
      },
      {
        id: "L5",
        title: "MRL 256-d Truncation",
        relevant: false,
        text: "Matryoshka training allows truncating mdbr-leaf-ir vectors to 256 or 128 dimensions and re-normalizing for compact index storage.",
      },
      {
        id: "L6",
        title: "mdbr-leaf-mt Multi-Task Sibling",
        relevant: false,
        text: "MongoDB also released mdbr-leaf-mt for classification, clustering, and semantic textual similarity tasks rather than pure asymmetric search.",
      },
      {
        id: "L7",
        title: "Mean Pooling & L2 Norm",
        relevant: false,
        text: "The browser ONNX export of mdbr-leaf-ir runs the 384-d MiniLM-L6-v2 LEAF backbone (mean pooling + L2 normalization) without the optional 2_Dense 768-d SentenceTransformers projection layer.",
      },
      {
        id: "L8",
        title: "Apache-2.0 Open Weights",
        relevant: false,
        text: "MongoDB/mdbr-leaf-ir is published under the permissive Apache-2.0 license with native fp32, fp16, q8, q4, and q4f16 ONNX exports.",
      },
      {
        id: "L9",
        title: "Tokenizer 512-Token Limit",
        relevant: false,
        text: "Built on the 6-layer MiniLM BERT WordPiece tokenizer (30,522 tokens), mdbr-leaf-ir accepts up to 512 tokens per sequence.",
      },
      {
        id: "L10",
        title: "Cross-Encoder Pair Scoring",
        relevant: false,
        text: "MS MARCO MiniLM-L-6-v2 scores (query, passage) pairs jointly to output a raw relevance logit rather than independent document vectors.",
      },
    ],
  },
];
