// Pure math, SentencePiece analysis, 2D PCA, duplicate ticket clustering, paraphrase robustness
// scoring, two-stage retrieve-then-rerank evaluation, RFC 4180 CSV parsing, and OWASP-safe
// CSV/JSON/Markdown exporters for sentence-transformers/paraphrase-albert-small-v2.
// Browser-free, network-free, zero DOM dependencies.

// ── 1. Grounded Model & Stage 2 Metadata (verified via HF Hub API + config.json) ────────────

export const SLUG = "paraphrase-albert-small-v2";
export const MODEL_NAME = "paraphrase-albert-small-v2";
export const UPSTREAM_MODEL = "sentence-transformers/paraphrase-albert-small-v2";
export const ONNX_REPO = "Xenova/paraphrase-albert-small-v2";
export const ONNX_FILE = "onnx/model_int8.onnx";
export const TASK = "feature-extraction";
export const HF_PIPELINE_TAG = "sentence-similarity";
export const DEVICE = "wasm";
export const DTYPE = "int8";
export const LICENSE = "apache-2.0";
export const LICENSE_SPDX = "Apache-2.0";
export const RUNTIME = "transformers.js";
export const TRANSFORMERS_VERSION = "3.7.5";

// Exact byte sizes from https://huggingface.co/api/models/Xenova/paraphrase-albert-small-v2?blobs=true
export const EXACT_INT8_ONNX_BYTES = 11_377_403;
export const EXACT_TOKENIZER_BYTES = 2_272_525;
export const EXACT_CONFIG_BYTES = 1_515; // config.json (830) + tokenizer_config.json (685)
export const EXACT_FIRST_VISIT_BYTES = 13_651_443; // 13.651 MB decimal
export const SIZE_MB = 13.7;
export const EXACT_SIZE_MB = 13.65;
export const Q8_QUANTIZED_ONNX_BYTES = 39_725_402; // onnx/model_quantized.onnx (avoided by explicit int8)
export const FP32_ONNX_BYTES = 44_551_185; // onnx/model.onnx
export const INT8_SAVINGS_MB = 28.35; // 39.73 - 11.38 MB saved vs default q8

// Architecture constants from Xenova/paraphrase-albert-small-v2/config.json & tokenizer.json
export const MODEL_TYPE = "albert";
export const ARCHITECTURES = Object.freeze(["AlbertModel"]);
export const NUM_HIDDEN_LAYERS = 6;
export const NUM_HIDDEN_GROUPS = 1;
export const INNER_GROUP_NUM = 1;
export const NUM_ATTENTION_HEADS = 12;
export const EMBEDDING_SIZE = 128;
export const HIDDEN_SIZE = 768;
export const EMBEDDING_DIM = 768;
export const INTERMEDIATE_SIZE = 3072;
export const HIDDEN_ACT = "gelu_new";
export const VOCAB_SIZE = 30_000;
export const MAX_POSITION_EMBEDDINGS = 512;
export const SENTENCE_TRANSFORMER_MAX_SEQ = 100; // sentence_bert_config.json & tokenizer_config.json
export const POOLING = "mean"; // 1_Pooling/config.json: pooling_mode_mean_tokens = true
export const DO_LOWER_CASE = true;
export const PAD_TOKEN_ID = 0;
export const UNK_TOKEN_ID = 1;
export const CLS_TOKEN_ID = 2;
export const SEP_TOKEN_ID = 3;
export const MASK_TOKEN_ID = 4;

export const ARCHITECTURE_SUMMARY =
  "AlbertModel (6 parameter-shared layers, 1 hidden group, 12 heads, 128->768 factorized embedding, 3072 FFN, 30,000 SentencePiece Unigram)";

export const ARCHITECTURE_ROWS = Object.freeze([
  {
    component: "Token Embedding (Factorized)",
    spec: "30,000 SentencePiece Unigram × 128 -> Linear(128, 768)",
    role: "Cuts vocab matrix from 23.0M to 3.9M params while preserving 768-d hidden width.",
  },
  {
    component: "Cross-Layer Parameter Sharing",
    spec: "6 hidden layers · 1 hidden group · 12 attention heads · 3,072 GELU FFN",
    role:
      "Reuses one Transformer block 6 times iteratively, keeping weights compact (~11.7M params).",
  },
  {
    component: "Sentence-Transformers Pooling",
    spec: "1_Pooling/config.json -> pooling_mode_mean_tokens: true (768-d) + L2 norm",
    role:
      "Averages contextual token states over the attention mask; [CLS] is NOT trained for similarity.",
  },
  {
    component: "Sequence Window",
    spec: "Trained max_seq_length: 100 tokens · ALBERT positional ceiling: 512 tokens",
    role:
      "Fast on short queries, FAQs, and support tickets; texts >100 tokens truncate by default.",
  },
  {
    component: "Explicit int8 Quantization",
    spec: "dtype: 'int8' -> onnx/model_int8.onnx (11.38 MB) vs q8 model_quantized.onnx (39.73 MB)",
    role:
      "Passing explicit int8 saves 28.35 MB (3.49x smaller graph) with 13.65 MB total first visit.",
  },
]);

// Stage 2 Multi-Model partner — ALREADY-BUILT ms-marco-reranker (models/ms-marco-reranker/worker.js)
export const STAGE2_SLUG = "ms-marco-reranker";
export const STAGE2_UPSTREAM = "cross-encoder/ms-marco-MiniLM-L-6-v2";
export const STAGE2_REPO = "Xenova/ms-marco-MiniLM-L-6-v2";
export const STAGE2_TASK = "text-classification";
export const STAGE2_DTYPE = "q8";
export const STAGE2_ONNX_BYTES = 23_143_499;
export const STAGE2_FIRST_VISIT_BYTES = 23_856_961;
export const STAGE2_SIZE_MB = 23.9;
export const STAGE2_LAYERS = 6;
export const STAGE2_HIDDEN_SIZE = 384;
export const STAGE2_MAX_SEQ = 512;
export const COMBINED_SIZE_MB = 37.6; // 13.7 + 23.9 MB decimal

// ── 2. Vector Math & Cosine Similarity ──────────────────────────────────────────────────────

export function countNonFinite(vec) {
  if (!vec || typeof vec.length !== "number") return 0;
  let bad = 0;
  for (let i = 0; i < vec.length; i++) {
    if (!Number.isFinite(vec[i])) bad += 1;
  }
  return bad;
}

export function l2Norm(vec) {
  if (!vec || !vec.length) return 0;
  let sum = 0;
  for (let i = 0; i < vec.length; i++) {
    const v = vec[i];
    if (Number.isFinite(v)) sum += v * v;
  }
  return Math.sqrt(sum);
}

export function l2Normalize(vec) {
  const norm = l2Norm(vec);
  const out = new Float32Array(vec ? vec.length : 0);
  if (norm <= 0) return { vector: out, norm: 0 };
  const inv = 1 / norm;
  for (let i = 0; i < vec.length; i++) {
    out[i] = Number.isFinite(vec[i]) ? vec[i] * inv : 0;
  }
  return { vector: out, norm };
}

export function dotProduct(a, b) {
  const n = Math.min(a?.length || 0, b?.length || 0);
  let sum = 0;
  for (let i = 0; i < n; i++) {
    const av = a[i];
    const bv = b[i];
    if (Number.isFinite(av) && Number.isFinite(bv)) sum += av * bv;
  }
  return sum;
}

export function cosineSimilarity(a, b) {
  const na = l2Norm(a);
  const nb = l2Norm(b);
  if (na <= 0 || nb <= 0) return 0;
  const raw = dotProduct(a, b) / (na * nb);
  return Math.max(-1, Math.min(1, raw));
}

export function cosineMatrix(vectors) {
  const n = Array.isArray(vectors) ? vectors.length : 0;
  const mat = Array.from({ length: n }, () => new Array(n).fill(0));
  for (let i = 0; i < n; i++) {
    mat[i][i] = 1;
    for (let j = i + 1; j < n; j++) {
      const s = cosineSimilarity(vectors[i], vectors[j]);
      mat[i][j] = s;
      mat[j][i] = s;
    }
  }
  return mat;
}

export function rankByReference(refVec, candidateVecs, items) {
  const ranked = [];
  for (let i = 0; i < candidateVecs.length; i++) {
    ranked.push({
      idx: i,
      score: cosineSimilarity(refVec, candidateVecs[i]),
      dot: dotProduct(refVec, candidateVecs[i]),
      norm: l2Norm(candidateVecs[i]),
      item: items[i],
    });
  }
  ranked.sort((a, b) => (b.score - a.score) || (a.idx - b.idx));
  return ranked.map((row, r) => ({ ...row, rank: r + 1 }));
}

export function summarizeVector(vec, bins = 16) {
  const dim = vec?.length || 0;
  if (dim === 0) {
    return {
      dim: 0,
      norm: 0,
      min: 0,
      max: 0,
      mean: 0,
      std: 0,
      absMean: 0,
      nearZeroPct: 0,
      histogram: new Array(bins).fill(0),
      rangeAbs: 0,
      preview: [],
    };
  }
  let min = Infinity;
  let max = -Infinity;
  let sum = 0;
  let sqSum = 0;
  let absSum = 0;
  let nearZero = 0;
  for (let i = 0; i < dim; i++) {
    const v = Number.isFinite(vec[i]) ? vec[i] : 0;
    if (v < min) min = v;
    if (v > max) max = v;
    sum += v;
    sqSum += v * v;
    const av = Math.abs(v);
    absSum += av;
    if (av < 0.01) nearZero += 1;
  }
  const mean = sum / dim;
  const variance = Math.max(0, sqSum / dim - mean * mean);
  const std = Math.sqrt(variance);
  const norm = Math.sqrt(sqSum);
  const rangeAbs = Math.max(Math.abs(min), Math.abs(max), 1e-6);
  const histogram = new Array(bins).fill(0);
  for (let i = 0; i < dim; i++) {
    const v = Number.isFinite(vec[i]) ? vec[i] : 0;
    const t = (v + rangeAbs) / (2 * rangeAbs);
    const b = Math.max(0, Math.min(bins - 1, Math.floor(t * bins)));
    histogram[b] += 1;
  }
  const preview = Array.from({ length: Math.min(96, dim) }, (_, i) => vec[i]);
  return {
    dim,
    norm,
    min,
    max,
    mean,
    std,
    absMean: absSum / dim,
    nearZeroPct: (nearZero / dim) * 100,
    histogram,
    rangeAbs,
    preview,
  };
}

// ── 3. Exact 2D PCA via Gram-Matrix Power Iteration (fast O(N^2 D) for 768-d vectors) ───────

function powerIterSymmetric(matrix, n, seedSign = 1, maxIter = 80) {
  let v = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    v[i] = (i % 2 === 0 ? 1 : -1) * seedSign + 0.17 * ((i + 1) / n);
  }
  let vNorm = 0;
  for (let i = 0; i < n; i++) vNorm += v[i] * v[i];
  vNorm = Math.sqrt(vNorm) || 1;
  for (let i = 0; i < n; i++) v[i] /= vNorm;

  let lambda = 0;
  for (let iter = 0; iter < maxIter; iter++) {
    const next = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      let acc = 0;
      const row = matrix[i];
      for (let j = 0; j < n; j++) acc += row[j] * v[j];
      next[i] = acc;
    }
    let nextNorm = 0;
    for (let i = 0; i < n; i++) nextNorm += next[i] * next[i];
    nextNorm = Math.sqrt(nextNorm);
    if (nextNorm < 1e-12) return { eigenvalue: 0, eigenvector: new Float64Array(n) };
    let dot = 0;
    for (let i = 0; i < n; i++) {
      next[i] /= nextNorm;
      dot += next[i] * v[i];
    }
    v = next;
    lambda = nextNorm;
    if (1 - Math.abs(dot) < 1e-10) break;
  }
  // Canonical deterministic sign: largest-magnitude coordinate is positive
  let maxIdx = 0;
  for (let i = 1; i < n; i++) {
    if (Math.abs(v[i]) > Math.abs(v[maxIdx])) maxIdx = i;
  }
  if (v[maxIdx] < 0) {
    for (let i = 0; i < n; i++) v[i] = -v[i];
  }
  return { eigenvalue: lambda, eigenvector: v };
}

export function fitPca2D(vectors) {
  const n = Array.isArray(vectors) ? vectors.length : 0;
  const dim = n > 0 && vectors[0] ? vectors[0].length : 0;
  if (n === 0 || dim === 0) {
    return {
      dim: 0,
      mean: new Float64Array(0),
      pc1: new Float64Array(0),
      pc2: new Float64Array(0),
      ev1: 0,
      ev2: 0,
      totalVar: 0,
    };
  }
  const mean = new Float64Array(dim);
  for (let i = 0; i < n; i++) {
    const row = vectors[i];
    for (let d = 0; d < dim; d++) mean[d] += Number.isFinite(row[d]) ? row[d] : 0;
  }
  for (let d = 0; d < dim; d++) mean[d] /= n;

  const centered = Array.from({ length: n }, (_, i) => {
    const c = new Float64Array(dim);
    const row = vectors[i];
    for (let d = 0; d < dim; d++) c[d] = (Number.isFinite(row[d]) ? row[d] : 0) - mean[d];
    return c;
  });

  // Gram matrix G = X X^T (n x n); eigenvalues match X^T X
  const gram = Array.from({ length: n }, () => new Float64Array(n));
  let totalVar = 0;
  for (let i = 0; i < n; i++) {
    for (let j = i; j < n; j++) {
      let acc = 0;
      const ci = centered[i];
      const cj = centered[j];
      for (let d = 0; d < dim; d++) acc += ci[d] * cj[d];
      gram[i][j] = acc;
      gram[j][i] = acc;
      if (i === j) totalVar += acc;
    }
  }

  const recoverAxis = (u) => {
    const axis = new Float64Array(dim);
    for (let i = 0; i < n; i++) {
      const w = u[i];
      const ci = centered[i];
      for (let d = 0; d < dim; d++) axis[d] += w * ci[d];
    }
    let norm = 0;
    for (let d = 0; d < dim; d++) norm += axis[d] * axis[d];
    norm = Math.sqrt(norm);
    if (norm > 1e-12) {
      for (let d = 0; d < dim; d++) axis[d] /= norm;
    }
    return axis;
  };

  const e1 = powerIterSymmetric(gram, n, 1);
  const pc1 = recoverAxis(e1.eigenvector);

  // Hotelling deflation on Gram matrix for exact orthogonal PC2
  const deflated = Array.from({ length: n }, (_, i) => {
    const row = new Float64Array(n);
    for (let j = 0; j < n; j++) {
      row[j] = gram[i][j] - e1.eigenvalue * e1.eigenvector[i] * e1.eigenvector[j];
    }
    return row;
  });
  const e2 = n >= 2 ? powerIterSymmetric(deflated, n, -1) : {
    eigenvalue: 0,
    eigenvector: new Float64Array(n),
  };
  const pc2 = recoverAxis(e2.eigenvector);

  const safeTotal = totalVar > 1e-12 ? totalVar : 1;
  return {
    dim,
    mean,
    pc1,
    pc2,
    ev1: totalVar > 1e-12 ? Math.max(0, Math.min(1, e1.eigenvalue / safeTotal)) : 0,
    ev2: totalVar > 1e-12 ? Math.max(0, Math.min(1, e2.eigenvalue / safeTotal)) : 0,
    totalVar,
  };
}

export function projectPca2D(vectors, pcaState) {
  if (!Array.isArray(vectors) || !pcaState || !pcaState.dim) return [];
  const { dim, mean, pc1, pc2 } = pcaState;
  return vectors.map((vec, idx) => {
    let x = 0;
    let y = 0;
    for (let d = 0; d < dim; d++) {
      const centered = (Number.isFinite(vec[d]) ? vec[d] : 0) - mean[d];
      x += centered * pc1[d];
      y += centered * pc2[d];
    }
    return { idx, x, y };
  });
}

// ── 4. Rank Correlation & Pooling Lab Analysis ──────────────────────────────────────────────

export function kendallTauBetweenRankings(orderA, orderB) {
  const n = Math.min(orderA.length, orderB.length);
  if (n < 2) return 1;
  const posB = new Map();
  for (let i = 0; i < n; i++) posB.set(orderB[i], i);
  let concordant = 0;
  let discordant = 0;
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      const bi = posB.get(orderA[i]);
      const bj = posB.get(orderA[j]);
      if (bi === undefined || bj === undefined) continue;
      if (bi < bj) concordant += 1;
      else if (bi > bj) discordant += 1;
    }
  }
  const denom = concordant + discordant;
  return denom > 0 ? (concordant - discordant) / denom : 0;
}

export function spearmanBetweenRankings(orderA, orderB) {
  const n = Math.min(orderA.length, orderB.length);
  if (n < 2) return 1;
  const posB = new Map();
  for (let i = 0; i < n; i++) posB.set(orderB[i], i);
  let sumSq = 0;
  for (let i = 0; i < n; i++) {
    const bj = posB.get(orderA[i]);
    if (bj === undefined) continue;
    const d = i - bj;
    sumSq += d * d;
  }
  return 1 - (6 * sumSq) / (n * (n * n - 1));
}

export function comparePoolingModes({
  meanNormVecs,
  clsNormVecs,
  meanUnnormVecs,
  items,
}) {
  const n = items.length;
  const refMean = meanNormVecs[0] || [];
  const refCls = clsNormVecs[0] || [];
  const refUnnorm = meanUnnormVecs[0] || [];

  const rows = [];
  for (let i = 1; i < n; i++) {
    const meanCos = cosineSimilarity(refMean, meanNormVecs[i]);
    const clsCos = cosineSimilarity(refCls, clsNormVecs[i]);
    const rawDot = dotProduct(refUnnorm, meanUnnormVecs[i]);
    const rawNorm = l2Norm(meanUnnormVecs[i]);
    rows.push({
      idx: i,
      id: items[i].id || `S${i}`,
      label: items[i].label || items[i].text.slice(0, 36),
      text: items[i].text,
      sameTopic: Boolean(items[i].sameTopic),
      meanCos,
      clsCos,
      clsDelta: clsCos - meanCos,
      rawDot,
      rawNorm,
    });
  }

  const orderMean = [...rows].sort((a, b) => b.meanCos - a.meanCos).map((r) => r.idx);
  const orderCls = [...rows].sort((a, b) => b.clsCos - a.clsCos).map((r) => r.idx);
  const orderDot = [...rows].sort((a, b) => b.rawDot - a.rawDot).map((r) => r.idx);

  const rankOf = (order, idx) => order.indexOf(idx) + 1;
  const enriched = rows.map((r) => ({
    ...r,
    meanRank: rankOf(orderMean, r.idx),
    clsRank: rankOf(orderCls, r.idx),
    dotRank: rankOf(orderDot, r.idx),
  }));

  const avg = (list) => (list.length ? list.reduce((a, b) => a + b, 0) / list.length : 0);
  const pos = enriched.filter((r) => r.sameTopic);
  const neg = enriched.filter((r) => !r.sameTopic);
  const meanMargin = avg(pos.map((r) => r.meanCos)) - avg(neg.map((r) => r.meanCos));
  const clsMargin = avg(pos.map((r) => r.clsCos)) - avg(neg.map((r) => r.clsCos));

  const allUnnormNorms = meanUnnormVecs.map((v) => l2Norm(v));
  const minRawNorm = allUnnormNorms.length ? Math.min(...allUnnormNorms) : 0;
  const maxRawNorm = allUnnormNorms.length ? Math.max(...allUnnormNorms) : 0;

  return {
    rows: enriched,
    meanMargin,
    clsMargin,
    marginAdvantage: meanMargin - clsMargin,
    tauMeanVsCls: kendallTauBetweenRankings(orderMean, orderCls),
    tauMeanVsRawDot: kendallTauBetweenRankings(orderMean, orderDot),
    spearmanMeanVsCls: spearmanBetweenRankings(orderMean, orderCls),
    minRawNorm,
    maxRawNorm,
    normSpreadRatio: minRawNorm > 0 ? maxRawNorm / minRawNorm : 0,
    refRawNorm: l2Norm(refUnnorm),
  };
}

export function analyzeSentencePiecePieces(
  pieces,
  rawText = "",
  seqLimit = SENTENCE_TRANSFORMER_MAX_SEQ,
) {
  const list = Array.isArray(pieces) ? pieces : [];
  const classified = list.map((p, index) => {
    const piece = String(p?.piece ?? "");
    const id = Number(p?.id ?? -1);
    const isSpecial = id === PAD_TOKEN_ID || id === UNK_TOKEN_ID || id === CLS_TOKEN_ID ||
      id === SEP_TOKEN_ID || id === MASK_TOKEN_ID || /^\[[A-Z]+\]$|^<[a-z]+>$/.test(piece);
    const isWordStart = !isSpecial && piece.startsWith("\u2581");
    const kind = isSpecial ? "special" : isWordStart ? "word-start" : "subword";
    return {
      index,
      id,
      piece,
      display: piece.replace(/^\u2581/, "\u2581"),
      kind,
      truncated: index >= seqLimit,
    };
  });
  const contentPieces = classified.filter((c) => c.kind !== "special");
  const wordStarts = contentPieces.filter((c) => c.kind === "word-start").length;
  const subwords = contentPieces.filter((c) => c.kind === "subword").length;
  const words = String(rawText || "").trim().split(/\s+/).filter(Boolean).length;
  const fertility = words > 0 ? contentPieces.length / words : 0;
  return {
    pieces: classified,
    totalTokens: classified.length,
    contentTokens: contentPieces.length,
    wordStarts,
    subwords,
    wordCount: words,
    fertility,
    exceedsSbertLimit: classified.length > seqLimit,
    exceedsAlbertLimit: classified.length > MAX_POSITION_EMBEDDINGS,
  };
}

// ── 5. FAQ & Support-Ticket Duplicate Cluster Detector ──────────────────────────────────────

export function clusterDuplicateTickets(
  items,
  vectors,
  threshold = 0.68,
  { mode = "greedy" } = {},
) {
  const n = Math.min(items.length, vectors.length);
  const matrix = cosineMatrix(vectors.slice(0, n));
  const assignments = new Array(n).fill(-1);
  const clusters = [];

  if (mode === "connected") {
    const visited = new Uint8Array(n);
    for (let i = 0; i < n; i++) {
      if (visited[i]) continue;
      const cid = clusters.length;
      const members = [];
      const queue = [i];
      visited[i] = 1;
      while (queue.length) {
        const cur = queue.shift();
        members.push(cur);
        assignments[cur] = cid;
        for (let j = 0; j < n; j++) {
          if (!visited[j] && matrix[cur][j] >= threshold) {
            visited[j] = 1;
            queue.push(j);
          }
        }
      }
      members.sort((a, b) => a - b);
      // Pick medoid (highest mean intra-cluster cosine) as canonical representative
      let rep = members[0];
      let bestMean = -Infinity;
      for (const m of members) {
        let sum = 0;
        for (const o of members) sum += matrix[m][o];
        const meanSim = sum / members.length;
        if (meanSim > bestMean) {
          bestMean = meanSim;
          rep = m;
        }
      }
      clusters.push({
        clusterId: cid + 1,
        representativeIdx: rep,
        representative: items[rep],
        members: members.map((m) => ({
          idx: m,
          item: items[m],
          simToRep: matrix[rep][m],
          isRepresentative: m === rep,
        })),
        meanIntraSim: bestMean,
      });
    }
  } else {
    // Greedy leader clustering: avoids single-linkage transitive drift on large queues
    const leaders = [];
    for (let i = 0; i < n; i++) {
      let bestCid = -1;
      let bestSim = -Infinity;
      for (let c = 0; c < leaders.length; c++) {
        const sim = matrix[i][leaders[c]];
        if (sim >= threshold && sim > bestSim) {
          bestSim = sim;
          bestCid = c;
        }
      }
      if (bestCid === -1) {
        bestCid = leaders.length;
        leaders.push(i);
        clusters.push({
          clusterId: bestCid + 1,
          representativeIdx: i,
          representative: items[i],
          members: [{ idx: i, item: items[i], simToRep: 1, isRepresentative: true }],
          meanIntraSim: 1,
        });
      } else {
        clusters[bestCid].members.push({
          idx: i,
          item: items[i],
          simToRep: bestSim,
          isRepresentative: false,
        });
      }
      assignments[i] = bestCid;
    }
    for (const cl of clusters) {
      let sum = 0;
      for (const m of cl.members) sum += m.simToRep;
      cl.meanIntraSim = cl.members.length ? sum / cl.members.length : 1;
    }
  }

  clusters.sort((a, b) => (b.members.length - a.members.length) || (a.clusterId - b.clusterId));
  const renumbered = clusters.map((cl, idx) => ({ ...cl, clusterId: idx + 1 }));
  const finalAssign = new Array(n).fill(0);
  for (const cl of renumbered) {
    for (const m of cl.members) finalAssign[m.idx] = cl.clusterId;
  }

  const duplicateCount = Math.max(0, n - renumbered.length);
  const reductionPct = n > 0 ? (duplicateCount / n) * 100 : 0;

  return {
    clusters: renumbered,
    assignments: finalAssign,
    matrix,
    totalItems: n,
    clusterCount: renumbered.length,
    duplicateCount,
    reductionPct,
    threshold,
    mode,
  };
}

export function evaluateClusterQuality(items, assignments, matrix) {
  const n = Math.min(items.length, assignments.length);
  const labeled = items.slice(0, n).filter((it) => Boolean(it?.group && String(it.group).trim()));
  if (labeled.length < 2) {
    return {
      hasGroundTruth: false,
      precision: null,
      recall: null,
      f1: null,
      withinMean: null,
      betweenMean: null,
      margin: null,
    };
  }
  let tp = 0;
  let fp = 0;
  let fn = 0;
  let withinSum = 0;
  let withinCount = 0;
  let betweenSum = 0;
  let betweenCount = 0;

  for (let i = 0; i < n; i++) {
    const gi = items[i]?.group ? String(items[i].group).trim() : "";
    if (!gi) continue;
    for (let j = i + 1; j < n; j++) {
      const gj = items[j]?.group ? String(items[j].group).trim() : "";
      if (!gj) continue;
      const sameTrue = gi === gj;
      const samePred = assignments[i] === assignments[j];
      if (sameTrue && samePred) tp += 1;
      else if (!sameTrue && samePred) fp += 1;
      else if (sameTrue && !samePred) fn += 1;

      const sim = matrix?.[i]?.[j] ?? 0;
      if (sameTrue) {
        withinSum += sim;
        withinCount += 1;
      } else {
        betweenSum += sim;
        betweenCount += 1;
      }
    }
  }
  const precision = tp + fp > 0 ? tp / (tp + fp) : 1;
  const recall = tp + fn > 0 ? tp / (tp + fn) : 1;
  const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;
  const withinMean = withinCount > 0 ? withinSum / withinCount : 0;
  const betweenMean = betweenCount > 0 ? betweenSum / betweenCount : 0;
  return {
    hasGroundTruth: true,
    tp,
    fp,
    fn,
    precision,
    recall,
    f1,
    withinMean,
    betweenMean,
    margin: withinMean - betweenMean,
  };
}

// ── 6. Paraphrase Robustness Arena Evaluation ───────────────────────────────────────────────

export function evaluateRobustnessProbe(
  probe,
  { anchorVec, variantVec, distractorVec, anchorTokens, variantTokens },
) {
  const variantCos = cosineSimilarity(anchorVec, variantVec);
  const distractorCos = cosineSimilarity(anchorVec, distractorVec);
  const margin = variantCos - distractorCos;
  const tokenDelta = (variantTokens ?? 0) - (anchorTokens ?? 0);

  let verdict = "Observed";
  let tone = "muted";
  if (probe.expectHighSimilarity) {
    if (variantCos >= 0.5 && margin >= 0.12) {
      verdict = "Invariant paraphrase";
      tone = "good";
    } else if (margin > 0) {
      verdict = "Partial retention";
      tone = "warn";
    } else {
      verdict = "Distractor beat variant";
      tone = "bad";
    }
  } else {
    // Meaning-inverting / entity-swapping perturbation: high cosine exposes bi-encoder blindspot
    if (variantCos >= 0.72) {
      verdict = "Meaning-flip blindspot";
      tone = "bad";
    } else if (variantCos >= 0.55) {
      verdict = "Moderate sensitivity";
      tone = "warn";
    } else {
      verdict = "Detected meaning flip";
      tone = "good";
    }
  }

  return {
    id: probe.id,
    category: probe.category,
    title: probe.title,
    expectHighSimilarity: Boolean(probe.expectHighSimilarity),
    anchor: probe.anchor,
    variant: probe.variant,
    distractor: probe.distractor,
    variantCos,
    distractorCos,
    margin,
    anchorTokens: anchorTokens ?? 0,
    variantTokens: variantTokens ?? 0,
    tokenDelta,
    verdict,
    tone,
  };
}

// ── 7. Two-Stage Retrieve (ALBERT 768-d) -> Rerank (MS MARCO Cross-Encoder) ────────────────

export function combineRetrieveAndRerank(s1Shortlist, s2Results, { s1Ms = 0, s2Ms = 0 } = {}) {
  const byPos = new Map();
  let nanCount = 0;

  for (const r of s2Results || []) {
    if (!Number.isFinite(r.logit) || !Number.isFinite(r.prob)) nanCount += 1;
    byPos.set(r.idx, r);
  }

  const merged = s1Shortlist.map((s1, shortlistPos) => {
    const s2 = byPos.get(shortlistPos);
    const logit = s2 ? Number(s2.logit) : Number.NEGATIVE_INFINITY;
    const prob = s2 ? Number(s2.prob) : 0;
    const lexical = s2 ? Number(s2.lexical ?? 0) : 0;
    return {
      shortlistPos,
      corpusIdx: s1.idx,
      id: s1.item?.id || `P${s1.idx + 1}`,
      role: s1.item?.role || "Candidate",
      relevant: Boolean(s1.item?.relevant),
      text: s1.item?.text || "",
      s1Rank: s1.rank,
      s1Score: s1.score,
      s2Logit: logit,
      s2Prob: prob,
      lexical,
    };
  });

  const s2Sorted = [...merged].sort(
    (a, b) => (b.s2Logit - a.s2Logit) || (a.s1Rank - b.s1Rank),
  );
  const rows = s2Sorted.map((row, idx) => {
    const s2Rank = idx + 1;
    return {
      ...row,
      s2Rank,
      rankShift: row.s1Rank - s2Rank, // positive = promoted by Stage 2 cross-encoder
    };
  });

  const mrr = (ordered) => {
    const firstRel = ordered.findIndex((r) => r.relevant);
    return firstRel >= 0 ? 1 / (firstRel + 1) : 0;
  };
  const s1Order = [...rows].sort((a, b) => a.s1Rank - b.s1Rank);
  const s1Mrr = mrr(s1Order);
  const s2Mrr = mrr(rows);
  const topK = Math.min(3, rows.length);
  const s1RelTop3 = s1Order.slice(0, topK).filter((r) => r.relevant).length;
  const s2RelTop3 = rows.slice(0, topK).filter((r) => r.relevant).length;

  const order1 = s1Order.map((r) => r.id);
  const order2 = rows.map((r) => r.id);

  return {
    rows,
    s1Ms,
    s2Ms,
    totalMs: s1Ms + s2Ms,
    speedRatio: s1Ms > 0 ? s2Ms / s1Ms : 0,
    s1Mrr,
    s2Mrr,
    s1Top1Hit: Boolean(s1Order[0]?.relevant),
    s2Top1Hit: Boolean(rows[0]?.relevant),
    s1RelTop3,
    s2RelTop3,
    topK,
    kendallTau: kendallTauBetweenRankings(order1, order2),
    spearmanRho: spearmanBetweenRankings(order1, order2),
    nanCount,
  };
}

// ── 8. RFC 4180 CSV / Multi-Format Upload Parsing & OWASP-Safe Exports ──────────────────────

export function parseRfc4180Csv(text, delimiter = ",") {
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
    } else if (ch === '"') {
      inQuotes = true;
    } else if (ch === delimiter) {
      row.push(field);
      field = "";
    } else if (ch === "\r") {
      if (src[i + 1] === "\n") i += 1;
      row.push(field);
      if (row.some((cell) => cell.length > 0)) rows.push(row);
      row = [];
      field = "";
    } else if (ch === "\n") {
      row.push(field);
      if (row.some((cell) => cell.length > 0)) rows.push(row);
      row = [];
      field = "";
    } else {
      field += ch;
    }
  }
  row.push(field);
  if (row.some((cell) => cell.length > 0)) rows.push(row);
  return rows;
}

export function parseTicketUpload(filename, rawText) {
  const name = String(filename || "upload.txt").toLowerCase();
  const text = String(rawText ?? "").replace(/^\uFEFF/, "").trim();
  if (!text) return [];

  if (name.endsWith(".json") || text.startsWith("[") || text.startsWith("{")) {
    try {
      const parsed = JSON.parse(text);
      const arr = Array.isArray(parsed)
        ? parsed
        : Array.isArray(parsed?.items)
        ? parsed.items
        : Array.isArray(parsed?.tickets)
        ? parsed.tickets
        : [];
      return arr
        .map((entry, idx) => {
          if (typeof entry === "string") {
            return { id: `U${idx + 1}`, group: "", text: entry.trim() };
          }
          const body = String(
            entry?.text ?? entry?.question ?? entry?.subject ?? entry?.body ?? entry?.sentence ??
              "",
          ).trim();
          const group = String(
            entry?.group ?? entry?.cluster ?? entry?.intent ?? entry?.category ?? "",
          ).trim();
          const id = String(entry?.id ?? `U${idx + 1}`).trim();
          return { id, group, text: body };
        })
        .filter((it) => it.text.length > 0);
    } catch {
      // Fall through to JSONL / CSV / plain lines
    }
  }

  if (name.endsWith(".jsonl")) {
    const out = [];
    const lines = text.split(/\r?\n/);
    for (let i = 0; i < lines.length; i++) {
      const line = lines[i].trim();
      if (!line) continue;
      try {
        const obj = JSON.parse(line);
        const body = String(obj?.text ?? obj?.question ?? obj?.subject ?? "").trim();
        if (body) {
          out.push({
            id: String(obj?.id ?? `U${out.length + 1}`),
            group: String(obj?.group ?? obj?.cluster ?? obj?.intent ?? ""),
            text: body,
          });
        }
      } catch {
        out.push({ id: `U${out.length + 1}`, group: "", text: line });
      }
    }
    return out;
  }

  if (name.endsWith(".csv") || name.endsWith(".tsv")) {
    const delim = name.endsWith(".tsv") ? "\t" : ",";
    const rows = parseRfc4180Csv(text, delim);
    if (rows.length === 0) return [];
    const header = rows[0].map((h) => h.trim().toLowerCase());
    const textCol = header.findIndex((h) =>
      ["text", "question", "subject", "ticket", "sentence", "body"].includes(h)
    );
    const idCol = header.findIndex((h) => ["id", "ticket_id", "key"].includes(h));
    const groupCol = header.findIndex((h) =>
      ["group", "cluster", "intent", "category", "label"].includes(h)
    );
    const hasHeader = textCol >= 0 || idCol >= 0 || groupCol >= 0;
    const startRow = hasHeader ? 1 : 0;
    const out = [];
    for (let r = startRow; r < rows.length; r++) {
      const cols = rows[r];
      const body = textCol >= 0
        ? String(cols[textCol] ?? "").trim()
        : cols.length === 1
        ? String(cols[0] ?? "").trim()
        : String(cols[cols.length - 1] ?? "").trim();
      if (!body) continue;
      const id = idCol >= 0 && cols[idCol]?.trim() ? cols[idCol].trim() : `T${out.length + 1}`;
      const group = groupCol >= 0
        ? String(cols[groupCol] ?? "").trim()
        : (!hasHeader && cols.length >= 2 ? String(cols[0] ?? "").trim() : "");
      out.push({ id, group, text: body });
    }
    return out;
  }

  // Plain text / TSV lines
  const lines = text.split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
  return lines.map((line, idx) => {
    if (line.includes("\t")) {
      const [g, ...rest] = line.split("\t");
      return { id: `T${idx + 1}`, group: g.trim(), text: rest.join("\t").trim() };
    }
    return { id: `T${idx + 1}`, group: "", text: line };
  }).filter((it) => it.text.length > 0);
}

/** OWASP spreadsheet formula-injection-safe CSV cell encoder. */
export function escapeCsvCell(value) {
  let str = String(value ?? "");
  if (/^[\s]*[=+\-@\t\r]/.test(str)) {
    str = `'${str}`;
  }
  if (/[",\r\n]/.test(str)) {
    return `"${str.replace(/"/g, '""')}"`;
  }
  return str;
}

export function formatCsvExport(rows, columns) {
  const header = columns.map((c) => escapeCsvCell(c)).join(",");
  const body = rows.map((row) => columns.map((c) => escapeCsvCell(row[c])).join(","));
  return `${[header, ...body].join("\r\n")}\r\n`;
}

export function formatJsonExport(payload) {
  return JSON.stringify(
    {
      schemaVersion: 1,
      upstreamModel: UPSTREAM_MODEL,
      onnxRepo: ONNX_REPO,
      onnxFile: ONNX_FILE,
      dtype: DTYPE,
      backend: DEVICE,
      embeddingDim: EMBEDDING_DIM,
      pooling: POOLING,
      license: LICENSE_SPDX,
      generatedAt: new Date().toISOString(),
      ...payload,
    },
    null,
    2,
  ) + "\n";
}

export function formatMarkdownExport(title, metaLines, columns, rows) {
  const esc = (v) => String(v ?? "").replace(/\|/g, "\\|").replace(/\r?\n/g, " ");
  const lines = [`# ${title}`, ""];
  for (const m of metaLines || []) lines.push(`- ${m}`);
  lines.push("");
  lines.push(`| ${columns.map(esc).join(" | ")} |`);
  lines.push(`| ${columns.map(() => "---").join(" | ")} |`);
  for (const row of rows) {
    lines.push(`| ${columns.map((c) => esc(row[c])).join(" | ")} |`);
  }
  return `${lines.join("\n")}\n`;
}

// ── 9. Curated Presets Across All 5 Routes ──────────────────────────────────────────────────

export const OVERVIEW_PRESETS = Object.freeze([
  {
    id: "recovery",
    label: "Account & Passphrase Recovery",
    query: "How do I reset my forgotten recovery passphrase without losing encrypted notes?",
    candidates: [
      {
        id: "C1",
        group: "Recovery",
        text:
          "Steps to recover access when you lose your vault passphrase while keeping local data intact.",
      },
      {
        id: "C2",
        group: "Recovery",
        text:
          "What should I do if I cannot remember my master password for the encrypted notebook?",
      },
      {
        id: "C3",
        group: "Auth",
        text: "Enable hardware security keys and two-factor authentication for team sign-in.",
      },
      {
        id: "C4",
        group: "Auth",
        text: "Rotate expired OAuth refresh tokens after revoking a compromised session.",
      },
      {
        id: "C5",
        group: "Billing",
        text: "Download an itemized VAT invoice for last month's enterprise subscription charge.",
      },
      {
        id: "C6",
        group: "Cooking",
        text:
          "Ferment wild sourdough starter overnight at room temperature before folding the dough.",
      },
    ],
  },
  {
    id: "billing",
    label: "Billing & Refund Inquiries",
    query: "We were billed twice after switching from monthly to annual seats.",
    candidates: [
      {
        id: "C1",
        group: "Duplicate Charge",
        text:
          "My credit card shows two identical charges right after upgrading our plan to yearly billing.",
      },
      {
        id: "C2",
        group: "Duplicate Charge",
        text: "Request a refund for an accidental double payment during our annual tier migration.",
      },
      {
        id: "C3",
        group: "Seat Pricing",
        text: "How prorated seat pricing works when adding five new collaborators mid-cycle.",
      },
      {
        id: "C4",
        group: "Invoicing",
        text: "Update the legal company name and tax ID printed on future PDF receipts.",
      },
      {
        id: "C5",
        group: "Reliability",
        text: "Investigate elevated p99 webhook delivery latency in the Frankfurt edge region.",
      },
      {
        id: "C6",
        group: "Botany",
        text: "Prune dead lavender stems in early spring to encourage dense summer blooms.",
      },
    ],
  },
  {
    id: "webai",
    label: "Browser AI & Local Privacy",
    query: "Run quantized ONNX embeddings directly inside a Web Worker with zero cloud egress.",
    candidates: [
      {
        id: "C1",
        group: "Local Inference",
        text:
          "Compute int8 neural text vectors entirely on-device in browser background threads without sending user data to servers.",
      },
      {
        id: "C2",
        group: "Local Inference",
        text:
          "Execute client-side Transformers.js models in WebAssembly so private documents stay on the user's machine.",
      },
      {
        id: "C3",
        group: "Web Platform",
        text:
          "Persist downloaded model weights in Cache Storage so returning visitors initialise instantly offline.",
      },
      {
        id: "C4",
        group: "Web Platform",
        text:
          "Yield long main-thread batches with scheduler.yield to keep Interaction to Next Paint responsive.",
      },
      {
        id: "C5",
        group: "Cloud GPU",
        text:
          "Autoscale multi-node H100 inference clusters across availability zones behind a load balancer.",
      },
      {
        id: "C6",
        group: "Travel",
        text: "Reserve an overnight sleeper berth on the scenic mountain rail pass through Zurich.",
      },
    ],
  },
  {
    id: "caching",
    label: "Distributed Cache & Latency",
    query: "Why did Redis evict active session keys before their TTL expired?",
    candidates: [
      {
        id: "C1",
        group: "Eviction",
        text:
          "Memory pressure triggered the allkeys-lru policy and dropped live user sessions ahead of schedule.",
      },
      {
        id: "C2",
        group: "Eviction",
        text:
          "Troubleshoot premature cache key eviction when the in-memory store hits maxmemory limits.",
      },
      {
        id: "C3",
        group: "Replication",
        text:
          "Measure replica lag during heavy write bursts across asynchronous primary-standby nodes.",
      },
      {
        id: "C4",
        group: "CDN",
        text:
          "Set stale-while-revalidate Cache-Control headers for static immutable JavaScript bundles.",
      },
      {
        id: "C5",
        group: "SQL",
        text:
          "Add a composite B-tree index on tenant_id and created_at to avoid sequential table scans.",
      },
      {
        id: "C6",
        group: "Sports",
        text: "Replace worn cleats before playing a tournament match on wet natural turf.",
      },
    ],
  },
]);

export const BASICS_PRESETS = Object.freeze([
  {
    id: "pooling-contrast",
    label: "Mean vs CLS Separation",
    sentences: [
      {
        id: "REF",
        sameTopic: true,
        label: "Anchor",
        text: "How can I export my chat history as a CSV file without admin privileges?",
      },
      {
        id: "P1",
        sameTopic: true,
        label: "Paraphrase (short)",
        text: "Download my conversation logs to CSV as a standard user.",
      },
      {
        id: "P2",
        sameTopic: true,
        label: "Paraphrase (verbose)",
        text:
          "Is there a self-service option for regular workspace members without administrator permissions to save all of their past message transcripts in comma-separated format?",
      },
      {
        id: "D1",
        sameTopic: false,
        label: "Shared words / diff topic",
        text:
          "Admin privileges are required to configure single sign-on certificates and audit policies.",
      },
      {
        id: "D2",
        sameTopic: false,
        label: "Adjacent domain",
        text: "Import a spreadsheet of product SKUs into the warehouse inventory table.",
      },
      {
        id: "D3",
        sameTopic: false,
        label: "Off-topic",
        text:
          "Bake the sourdough boule inside a preheated Dutch oven for twenty minutes with the lid on.",
      },
    ],
  },
  {
    id: "sentencepiece-subwords",
    label: "SentencePiece Subword Fertility",
    sentences: [
      {
        id: "REF",
        sameTopic: true,
        label: "Anchor",
        text:
          "ONNXRuntime WebAssembly int8 quantization shrinks paraphrase-albert-small-v2 to 11.38 MB.",
      },
      {
        id: "P1",
        sameTopic: true,
        label: "Plain English paraphrase",
        text:
          "Converting the compact ALBERT paraphrase encoder to 8-bit integer weights brings its browser download down to about eleven megabytes.",
      },
      {
        id: "P2",
        sameTopic: true,
        label: "Technical tokens",
        text:
          "Using dtype=int8 selects onnx/model_int8.onnx instead of the 39.73 MB model_quantized.onnx artifact.",
      },
      {
        id: "D1",
        sameTopic: false,
        label: "Different model task",
        text:
          "Whisper-tiny transcribes 16 kHz mono speech waveforms into timestamped English captions.",
      },
      {
        id: "D2",
        sameTopic: false,
        label: "Length-heavy decoy",
        text:
          "PostgreSQL vacuum processes reclaim dead tuples left behind by frequent updates and deletes across partitioned append-only ledger tables during overnight maintenance windows.",
      },
    ],
  },
  {
    id: "truncation-100",
    label: "100-Token SBERT Limit Probe",
    sentences: [
      {
        id: "REF",
        sameTopic: true,
        label: "Anchor (short)",
        text: "Enable automatic daily encrypted backups to cold object storage.",
      },
      {
        id: "P1",
        sameTopic: true,
        label: "Match at start (<100 tok)",
        text:
          "Schedule automated nightly encrypted snapshots directly into archival object storage buckets so disaster recovery takes minutes.",
      },
      {
        id: "P2",
        sameTopic: true,
        label: "Match buried >100 tokens",
        text:
          "Quarterly office supply audits, conference room bookings, printer toner replacements, badge renewals, ergonomics checklists, catering vendor invoices, shuttle schedules, bicycle locker allocations, guest Wi-Fi vouchers, lobby signage updates, holiday calendar reminders, fire drill assembly maps, recycling bin labels, and elevator maintenance notices were reviewed during the Tuesday facilities briefing before the engineering lead finally added a footnote to enable automatic daily encrypted backups to cold object storage.",
      },
      {
        id: "D1",
        sameTopic: false,
        label: "Off-topic (<100 tok)",
        text:
          "Review conference room bookings, catering vendor invoices, and holiday calendar reminders during the Tuesday facilities briefing.",
      },
    ],
  },
]);

export const PRACTICAL_PRESETS = Object.freeze([
  {
    id: "saas-billing",
    label: "SaaS Billing & Accounts (14 tickets)",
    threshold: 0.5,
    tickets: [
      {
        id: "TK-101",
        group: "double-charge",
        text: "I was charged twice on my Visa card right after upgrading to the annual plan.",
      },
      {
        id: "TK-102",
        group: "double-charge",
        text:
          "Duplicate payment appeared on our statement when switching from monthly to yearly billing.",
      },
      {
        id: "TK-103",
        group: "double-charge",
        text: "Please refund the second identical invoice generated during our annual upgrade.",
      },
      {
        id: "TK-104",
        group: "vat-invoice",
        text: "How do I add our EU VAT registration number to past and future PDF invoices?",
      },
      {
        id: "TK-105",
        group: "vat-invoice",
        text: "Need to update company tax ID and billing address on our downloadable receipts.",
      },
      {
        id: "TK-106",
        group: "vat-invoice",
        text: "Where can finance download VAT-compliant receipts with our German tax number?",
      },
      {
        id: "TK-107",
        group: "sso-okta",
        text: "Okta SAML login returns an invalid ACS URL error for new employees.",
      },
      {
        id: "TK-108",
        group: "sso-okta",
        text:
          "Single sign-on via Okta fails with assertion consumer service mismatch after cert rotation.",
      },
      {
        id: "TK-109",
        group: "sso-okta",
        text: "Team members cannot sign in through SAML SSO because of a redirect endpoint error.",
      },
      {
        id: "TK-110",
        group: "seat-downgrade",
        text: "How do I remove three inactive team seats before the next renewal date?",
      },
      {
        id: "TK-111",
        group: "seat-downgrade",
        text: "Reduce licensed user count from 20 to 15 so we are not billed for departed staff.",
      },
      {
        id: "TK-112",
        group: "api-rate-limit",
        text:
          "Our CI pipeline is hitting HTTP 429 rate-limit errors on the webhook export endpoint.",
      },
      {
        id: "TK-113",
        group: "api-rate-limit",
        text:
          "Requests to the export API are being throttled with 429 Too Many Requests responses.",
      },
      {
        id: "TK-114",
        group: "soc2-report",
        text:
          "Can security review a copy of your latest SOC 2 Type II compliance attestation report?",
      },
    ],
  },
  {
    id: "dev-support",
    label: "Developer Platform Incidents (12 tickets)",
    threshold: 0.5,
    tickets: [
      {
        id: "DEV-01",
        group: "cors-worker",
        text:
          "Browser blocks module Web Worker fetch because Access-Control-Allow-Origin is missing.",
      },
      {
        id: "DEV-02",
        group: "cors-worker",
        text: "CORS preflight error prevents our client script from loading assets from the CDN.",
      },
      {
        id: "DEV-03",
        group: "cors-worker",
        text:
          "Cross-origin header rejection when fetching JSON files from the static storage bucket.",
      },
      {
        id: "DEV-04",
        group: "wasm-sab",
        text:
          "SharedArrayBuffer is undefined until we send COOP same-origin and COEP require-corp headers.",
      },
      {
        id: "DEV-05",
        group: "wasm-sab",
        text:
          "Multi-threaded WebAssembly fails because crossOriginIsolated is false on our domain.",
      },
      {
        id: "DEV-06",
        group: "wasm-sab",
        text:
          "How to enable Cross-Origin-Opener-Policy and Cross-Origin-Embedder-Policy for WASM threads?",
      },
      {
        id: "DEV-07",
        group: "tls-cert",
        text: "Custom domain shows NET::ERR_CERT_DATE_INVALID after automatic TLS renewal stalled.",
      },
      {
        id: "DEV-08",
        group: "tls-cert",
        text:
          "HTTPS certificate expired on our apex domain and browsers display a security warning.",
      },
      {
        id: "DEV-09",
        group: "webhook-sig",
        text:
          "HMAC-SHA256 webhook signature verification fails when payload contains Unicode emojis.",
      },
      {
        id: "DEV-10",
        group: "webhook-sig",
        text:
          "Validating the X-Signature header mismatches because middleware re-serialized the raw JSON body.",
      },
      {
        id: "DEV-11",
        group: "cache-evict",
        text: "Safari evicts IndexedDB model shards after seven days without user interaction.",
      },
      {
        id: "DEV-12",
        group: "dns-cname",
        text: "Apex domain CNAME flattening points to an outdated edge IPv4 record.",
      },
    ],
  },
  {
    id: "ecommerce-faq",
    label: "E-Commerce Returns & Shipping (12 tickets)",
    threshold: 0.5,
    tickets: [
      {
        id: "EC-01",
        group: "damaged-parcel",
        text:
          "My ceramic mug arrived shattered inside the delivery box — how do I get a replacement?",
      },
      {
        id: "EC-02",
        group: "damaged-parcel",
        text: "The package was crushed in transit and the item inside is broken.",
      },
      {
        id: "EC-03",
        group: "damaged-parcel",
        text: "Order arrived damaged during courier shipping; can you send a new unit?",
      },
      {
        id: "EC-04",
        group: "address-change",
        text:
          "I typed the wrong apartment number — can I change the shipping address before dispatch?",
      },
      {
        id: "EC-05",
        group: "address-change",
        text:
          "Please update the delivery destination on order ORD-8412 before the carrier picks it up.",
      },
      {
        id: "EC-06",
        group: "address-change",
        text: "Need to correct my street address on a parcel that has not left the warehouse yet.",
      },
      {
        id: "EC-07",
        group: "return-label",
        text: "Where can I print a prepaid return shipping label for an unworn jacket?",
      },
      {
        id: "EC-08",
        group: "return-label",
        text: "How do I generate a postage-paid barcode to send back shoes that did not fit?",
      },
      {
        id: "EC-09",
        group: "customs-duty",
        text:
          "Are international import duties and customs fees included at checkout for UK orders?",
      },
      {
        id: "EC-10",
        group: "customs-duty",
        text: "Will I have to pay extra customs VAT to the courier upon delivery outside the US?",
      },
      {
        id: "EC-11",
        group: "gift-receipt",
        text: "Can you hide prices on the packing slip since this order is a birthday gift?",
      },
      {
        id: "EC-12",
        group: "promo-stack",
        text: "Why does the newsletter 10% coupon not stack with the winter clearance discount?",
      },
    ],
  },
]);

export const WILD_PROBES = Object.freeze([
  {
    id: "word-order",
    category: "Syntax",
    title: "Word-Order & Role Reversal",
    expectHighSimilarity: false,
    anchor: "The database migration script overwrote the staging backup.",
    variant: "The staging backup overwrote the database migration script.",
    distractor: "Freshly roasted espresso beans should rest for five days before grinding.",
    note: "Identical vocabulary in swapped subject/object roles tests bag-of-words collapse.",
  },
  {
    id: "negation-flip",
    category: "Negation",
    title: "Warranty Negation Flip",
    expectHighSimilarity: false,
    anchor: "Accidental water damage is fully covered under the extended warranty plan.",
    variant: "Accidental water damage is NOT covered under the extended warranty plan.",
    distractor: "Store winter bicycle tires away from direct radiator heat.",
    note: "Bi-encoders famously assign high cosine to antonym/negation flips; inspect honestly!",
  },
  {
    id: "typo-noise",
    category: "Subword Noise",
    title: "Typos & Transposed Letters",
    expectHighSimilarity: true,
    anchor: "Configure encrypted offline synchronization across mobile devices.",
    variant: "Confgiure encrytped ofline synchronzation accross moblie devcies.",
    distractor: "Reserve two aisle seats on the afternoon regional ferry.",
    note: "Tests SentencePiece Unigram subword fragmentation under real keyboard typos.",
  },
  {
    id: "register-shift",
    category: "Paraphrase",
    title: "Formal vs Casual Register",
    expectHighSimilarity: true,
    anchor:
      "Pursuant to section four, subscribers may terminate recurring billing prior to renewal.",
    variant: "You can cancel your subscription anytime before it auto-renews.",
    distractor: "Pursuant to section four, visitors must wear hard hats inside the quarry.",
    note:
      "Zero shared content words with the true paraphrase vs heavy lexical overlap with the distractor.",
  },
  {
    id: "entity-swap",
    category: "Numbers & Entities",
    title: "Currency & City Substitution",
    expectHighSimilarity: false,
    anchor: "Wire $500 USD to our Berlin warehouse before Friday.",
    variant: "Wire $50,000 JPY to our Toronto warehouse before Monday.",
    distractor: "Tune the acoustic guitar strings half a step flat.",
    note:
      "Measures whether ALBERT focuses on template phrasing over critical numeric/entity slots.",
  },
  {
    id: "lexical-trap",
    category: "Distractor Trap",
    title: "Lexical-Overlap Trap vs Paraphrase",
    expectHighSimilarity: true,
    anchor: "How do I stop my laptop battery from draining overnight in sleep mode?",
    variant: "Prevent rapid portable computer charge loss while suspended until morning.",
    distractor: "How do I stop my kitchen sink drain from leaking overnight?",
    note:
      "Tests semantic paraphrase preference against a decoy sharing 'how do I stop my ... drain ... overnight'.",
  },
]);

export const MULTIMODEL_PRESETS = Object.freeze([
  {
    id: "cloud-billing-trap",
    label: "Billing Proration & Keyword Traps",
    query: "Why did my invoice jump immediately after adding two seats mid-month?",
    passages: [
      {
        id: "P1",
        role: "True answer",
        relevant: true,
        text:
          "When you add seats mid-month, your invoice jumps immediately because the billing system issues a prorated charge for the remaining days of the current cycle.",
      },
      {
        id: "P2",
        role: "Keyword trap",
        relevant: false,
        text: "Jump to the invoice archive page to add two new PDF billing contacts any month.",
      },
      {
        id: "P3",
        role: "Related nuance",
        relevant: true,
        text:
          "Extra seats added mid-cycle are invoiced proportionally on the day they join, whereas removed seats appear as credits on the next monthly statement.",
      },
      {
        id: "P4",
        role: "Keyword trap",
        relevant: false,
        text:
          "Annual invoice discounts drop per-seat pricing by twenty percent compared to monthly plans.",
      },
      {
        id: "P5",
        role: "Adjacent doc",
        relevant: false,
        text:
          "Update the default payment card on file so upcoming monthly invoices clear automatically.",
      },
      {
        id: "P6",
        role: "Adjacent doc",
        relevant: false,
        text: "Workspace owners can export itemized monthly invoice line items as RFC 4180 CSV.",
      },
      {
        id: "P7",
        role: "Distractor",
        relevant: false,
        text:
          "Enable hardware security keys to protect administrator sign-in flows across the organization.",
      },
      {
        id: "P8",
        role: "Distractor",
        relevant: false,
        text: "Configure SAML assertion consumer URLs when migrating single sign-on providers.",
      },
      {
        id: "P9",
        role: "Distractor",
        relevant: false,
        text:
          "WebAssembly threads require Cross-Origin-Opener-Policy and Cross-Origin-Embedder-Policy headers.",
      },
      {
        id: "P10",
        role: "Distractor",
        relevant: false,
        text:
          "Cold-brew coffee concentrate stays smooth for seven days when stored sealed in the fridge.",
      },
    ],
  },
  {
    id: "wasm-cors-debug",
    label: "Browser WASM & COOP/COEP Debugging",
    query: "How do I fix SharedArrayBuffer is not defined when running ONNX Runtime Web?",
    passages: [
      {
        id: "P1",
        role: "True answer",
        relevant: true,
        text:
          "Serve the page with Cross-Origin-Opener-Policy: same-origin and Cross-Origin-Embedder-Policy: require-corp so crossOriginIsolated becomes true.",
      },
      {
        id: "P2",
        role: "Related fallback",
        relevant: true,
        text:
          "If your static host cannot set isolation headers, set ort.env.wasm.numThreads = 1 so ONNX Runtime Web runs single-threaded without SharedArrayBuffer.",
      },
      {
        id: "P3",
        role: "Keyword trap",
        relevant: false,
        text:
          "ONNX Runtime Web supports FP16 WebGPU execution providers on browsers with a compatible GPU adapter.",
      },
      {
        id: "P4",
        role: "Keyword trap",
        relevant: false,
        text:
          "Define an ArrayBuffer transfer list in worker.postMessage to avoid cloning large image frames.",
      },
      {
        id: "P5",
        role: "Adjacent doc",
        relevant: false,
        text:
          "Cache downloaded ONNX graph weights in Cache Storage so repeat visits skip network transfer.",
      },
      {
        id: "P6",
        role: "Adjacent doc",
        relevant: false,
        text:
          "Passing explicit dtype int8 downloads the 11.38 MB ALBERT graph instead of the 39.73 MB q8 graph.",
      },
      {
        id: "P7",
        role: "Distractor",
        relevant: false,
        text:
          "Use scheduler.yield inside main-thread loops to prevent Interaction to Next Paint regressions.",
      },
      {
        id: "P8",
        role: "Distractor",
        relevant: false,
        text: "SentencePiece Unigram marks word boundaries with the lower one-eighth block glyph.",
      },
      {
        id: "P9",
        role: "Distractor",
        relevant: false,
        text: "PostgreSQL partial indexes keep write overhead small on sparse boolean columns.",
      },
      {
        id: "P10",
        role: "Distractor",
        relevant: false,
        text: "Replace worn bicycle brake pads before descending steep alpine switchbacks.",
      },
    ],
  },
  {
    id: "plant-care-travel",
    label: "Houseplants While Travelling",
    query: "How do I keep indoor potted plants alive during a two-week vacation?",
    passages: [
      {
        id: "P1",
        role: "True answer",
        relevant: true,
        text:
          "Water deeply before departure, insert terracotta self-watering spikes, and pull pots back from harsh direct sun.",
      },
      {
        id: "P2",
        role: "True answer",
        relevant: true,
        text:
          "Cluster tropical houseplants together in a bright bathroom to raise local humidity and slow soil evaporation while you are away.",
      },
      {
        id: "P3",
        role: "Keyword trap",
        relevant: false,
        text:
          "Two-week vacation packages to botanical gardens in Madeira include hotel transfers and flights.",
      },
      {
        id: "P4",
        role: "Keyword trap",
        relevant: false,
        text:
          "Repotting indoor plants into oversized containers can cause root rot if drainage holes clog.",
      },
      {
        id: "P5",
        role: "Adjacent doc",
        relevant: false,
        text: "Fertilize fast-growing monstera vines once a month during spring and summer.",
      },
      {
        id: "P6",
        role: "Adjacent doc",
        relevant: false,
        text: "Inspect leaf undersides with a magnifying glass for spider mites and scale insects.",
      },
      {
        id: "P7",
        role: "Distractor",
        relevant: false,
        text: "Outdoor lawn sprinklers waste less water when scheduled before dawn.",
      },
      {
        id: "P8",
        role: "Distractor",
        relevant: false,
        text:
          "Verify passport expiration dates at least six months prior to international flights.",
      },
      {
        id: "P9",
        role: "Distractor",
        relevant: false,
        text: "Use OWASP formula prefixing when exporting user-supplied text to CSV files.",
      },
      {
        id: "P10",
        role: "Distractor",
        relevant: false,
        text:
          "ALBERT reduces parameter count through factorized embeddings and cross-layer sharing.",
      },
    ],
  },
  {
    id: "negation-policy-check",
    label: "Policy Exclusion & Negation Precision",
    query: "Which expenses are NOT reimbursable on a business travel report?",
    passages: [
      {
        id: "P1",
        role: "True answer",
        relevant: true,
        text:
          "Personal entertainment, in-room movie rentals, traffic fines, and alcohol above the meal cap are excluded from company reimbursement.",
      },
      {
        id: "P2",
        role: "Negation trap",
        relevant: false,
        text:
          "Economy airfare, standard hotel rooms, airport transit, and client meals are fully reimbursable on a business travel report.",
      },
      {
        id: "P3",
        role: "True answer",
        relevant: true,
        text:
          "Expenses submitted without itemized receipts over $25 or luxury cabin upgrades without VP approval will be denied.",
      },
      {
        id: "P4",
        role: "Keyword trap",
        relevant: false,
        text:
          "Submit your business travel expense report within fourteen calendar days of returning home.",
      },
      {
        id: "P5",
        role: "Adjacent doc",
        relevant: false,
        text: "Mileage for personal vehicles is reimbursed at the published IRS standard rate.",
      },
      {
        id: "P6",
        role: "Adjacent doc",
        relevant: false,
        text:
          "Corporate travel cards automatically feed merchant receipts into the accounting queue.",
      },
      {
        id: "P7",
        role: "Distractor",
        relevant: false,
        text: "Download an annual tax summary PDF from the payroll portal in January.",
      },
      {
        id: "P8",
        role: "Distractor",
        relevant: false,
        text: "Rotate API signing secrets every ninety days via the workspace security console.",
      },
      {
        id: "P9",
        role: "Distractor",
        relevant: false,
        text:
          "Cross-encoders score query and passage jointly with full self-attention across both texts.",
      },
      {
        id: "P10",
        role: "Distractor",
        relevant: false,
        text: "Store dry sourdough flour in airtight glass jars away from kitchen steam.",
      },
    ],
  },
]);
