// Pure, side-effect-free domain logic for sentence-transformers/paraphrase-MiniLM-L3-v2
// (Xenova/paraphrase-MiniLM-L3-v2, Apache-2.0, 3-layer BertModel, 12 heads, 384-d mean pooling).
//
// Verified Live on Hugging Face (?blobs=true):
//   onnx/model_quantized.onnx : 17,452,106 B (17.45 MB)
//   tokenizer.json            :    711,649 B (0.71 MB)
//   config.json               :        657 B
//   tokenizer_config.json     :        366 B
//   First-visit download      : 18,164,778 B (18.16 MB decimal)
//   1_Pooling/config.json     : pooling_mode_mean_tokens = true, word_embedding_dimension = 384
//   sentence_bert_config.json : max_seq_length = 128
//   config.json               : num_hidden_layers = 3, num_attention_heads = 12,
//                               hidden_size = 384, intermediate_size = 1536,
//                               max_position_embeddings = 512, vocab_size = 30522
//
// Stage 2 Multi-Model Reranker (reusing ../ms-marco-minilm-l12/worker.js):
//   Xenova/ms-marco-MiniLM-L-12-v2 (Apache-2.0, q8, onnx/model_quantized.onnx = 34,201,341 B = 34.20 MB,
//   total with tokenizer/config = 34,915,527 B = 34.92 MB; combined weights = 51.65 MB, first-visit = 53.08 MB).

export const UPSTREAM_MODEL = "sentence-transformers/paraphrase-MiniLM-L3-v2";
export const ONNX_REPO = "Xenova/paraphrase-MiniLM-L3-v2";
export const ONNX_FILE = "onnx/model_quantized.onnx";
export const WASM_BYTES = 17_452_106;
export const TOKENIZER_BYTES = 711_649;
export const CONFIG_BYTES = 657 + 366;
export const WASM_TOTAL_BYTES = WASM_BYTES + TOKENIZER_BYTES + CONFIG_BYTES; // 18,164,778 B
export const WASM_SIZE_MB = 18.16;
export const WASM_DTYPE = "q8";
export const TASK = "feature-extraction";
export const HF_PIPELINE_TAG = "sentence-similarity";
export const LICENSE = "apache-2.0";
export const LICENSE_SPDX = "Apache-2.0";
export const ARCHITECTURE =
  "BertModel (3 layers, 12 heads, 384 hidden, 1,536 FFN, 30,522 uncased WordPiece)";
export const NUM_LAYERS = 3;
export const NUM_HEADS = 12;
export const EMBEDDING_DIM = 384;
export const INTERMEDIATE_SIZE = 1536;
export const VOCAB_SIZE = 30522;
export const MAX_POSITION_EMBEDDINGS = 512;
export const SENTENCE_TRANSFORMER_MAX_SEQ = 128;
export const POOLING = "mean";
export const DO_LOWER_CASE = true;
export const CLS_TOKEN_ID = 101;
export const SEP_TOKEN_ID = 102;
export const UNK_TOKEN_ID = 100;
export const PAD_TOKEN_ID = 0;

// Stage 2 Cross-Encoder Reranker constants (reusing ../ms-marco-minilm-l12/worker.js)
export const STAGE2_UPSTREAM = "cross-encoder/ms-marco-MiniLM-L-12-v2";
export const STAGE2_REPO = "Xenova/ms-marco-MiniLM-L-12-v2";
export const STAGE2_ONNX_BYTES = 34_201_341;
export const STAGE2_SIZE_MB = 34.20;
export const STAGE2_FIRST_VISIT_BYTES = 34_915_527;
export const STAGE2_FIRST_VISIT_MB = 34.92;
export const STAGE2_DTYPE = "q8";
export const STAGE2_LICENSE = "Apache-2.0";
export const COMBINED_WEIGHTS_MB = 51.65;
export const COMBINED_FIRST_VISIT_MB = 53.08;

export function clampNumber(value, min, max, fallback = min) {
  if (value === "" || value === null || value === undefined) return fallback;
  const n = Number(value);
  if (!Number.isFinite(n)) return fallback;
  return Math.min(max, Math.max(min, n));
}

/** Count NaN or +-Infinity values across one or more numeric iterables. */
export function countNonFinite(...arrays) {
  let count = 0;
  for (const arr of arrays) {
    if (!arr) continue;
    for (let i = 0; i < arr.length; i++) {
      if (!Number.isFinite(arr[i])) count += 1;
    }
  }
  return count;
}

/** Compute Euclidean L2 norm of a vector. */
export function l2Norm(vec) {
  if (!vec || vec.length === 0) return 0;
  let sum = 0;
  for (let i = 0; i < vec.length; i++) {
    const v = Number(vec[i]) || 0;
    sum += v * v;
  }
  return Math.sqrt(sum);
}

/** L2-normalize a vector, returning { vector: Float32Array, norm }. */
export function l2Normalize(vec) {
  const arr = vec || [];
  const out = new Float32Array(arr.length);
  const norm = l2Norm(arr);
  if (norm === 0) return { vector: out, norm: 0 };
  for (let i = 0; i < arr.length; i++) {
    out[i] = (Number(arr[i]) || 0) / norm;
  }
  return { vector: out, norm };
}

/** Dot product of two equal-length vectors. */
export function dotProduct(a, b) {
  const n = Math.min(a?.length || 0, b?.length || 0);
  let sum = 0;
  for (let i = 0; i < n; i++) {
    sum += (Number(a[i]) || 0) * (Number(b[i]) || 0);
  }
  return sum;
}

/** Cosine similarity bounded in [-1, 1] with zero-norm protection. */
export function cosineSimilarity(a, b) {
  const na = l2Norm(a);
  const nb = l2Norm(b);
  if (na === 0 || nb === 0) return 0;
  const raw = dotProduct(a, b) / (na * nb);
  return Math.max(-1, Math.min(1, raw));
}

/** Compute full N x N symmetric cosine similarity matrix. */
export function cosineMatrix(vectors) {
  const list = Array.isArray(vectors) ? vectors : [];
  const n = list.length;
  const matrix = Array.from({ length: n }, () => new Array(n).fill(0));
  for (let i = 0; i < n; i++) {
    matrix[i][i] = list[i]?.length ? 1 : 0;
    for (let j = i + 1; j < n; j++) {
      const c = cosineSimilarity(list[i], list[j]);
      matrix[i][j] = c;
      matrix[j][i] = c;
    }
  }
  return matrix;
}

/** Summarize distribution + 16-bin histogram of an embedding vector. */
export function summarizeVector(vec, bins = 16) {
  const n = vec?.length || 0;
  if (n === 0) {
    return {
      dim: 0,
      min: 0,
      max: 0,
      mean: 0,
      std: 0,
      l2Norm: 0,
      histRange: 0.2,
      histogram: new Array(bins).fill(0),
    };
  }
  let min = Infinity;
  let max = -Infinity;
  let sum = 0;
  let sq = 0;
  for (let i = 0; i < n; i++) {
    const v = Number(vec[i]) || 0;
    if (v < min) min = v;
    if (v > max) max = v;
    sum += v;
    sq += v * v;
  }
  const mean = sum / n;
  const variance = Math.max(0, sq / n - mean * mean);
  const std = Math.sqrt(variance);
  const histRange = Math.max(0.12, Math.abs(min), Math.abs(max));
  const histogram = new Array(bins).fill(0);
  for (let i = 0; i < n; i++) {
    const v = Number(vec[i]) || 0;
    const normPos = (v + histRange) / (2 * histRange);
    const idx = Math.max(0, Math.min(bins - 1, Math.floor(normPos * bins)));
    histogram[idx] += 1;
  }
  return {
    dim: n,
    min,
    max,
    mean,
    std,
    l2Norm: Math.sqrt(sq),
    histRange,
    histogram,
  };
}

/** Rank candidate items by cosine similarity to a reference vector. */
export function rankByReference(refVec, candVecs, items) {
  const ranked = (items || []).map((item, idx) => ({
    idx,
    item,
    score: cosineSimilarity(refVec, candVecs[idx] || []),
  }));
  ranked.sort((a, b) => b.score - a.score || a.idx - b.idx);
  return ranked.map((entry, pos) => ({ ...entry, rank: pos + 1 }));
}

function buildClusterRecord(clusterId, memberIndices, items, matrix) {
  let medoidIdx = memberIndices[0];
  let bestMean = -Infinity;
  for (const idx of memberIndices) {
    let sum = 0;
    for (const other of memberIndices) sum += matrix[idx][other];
    const mean = sum / memberIndices.length;
    if (mean > bestMean) {
      bestMean = mean;
      medoidIdx = idx;
    }
  }

  const members = memberIndices.map((idx) => ({
    idx,
    item: items[idx],
    simToCanonical: matrix[idx][medoidIdx],
    isCanonical: idx === medoidIdx,
  }));
  members.sort((a, b) =>
    Number(b.isCanonical) - Number(a.isCanonical) || b.simToCanonical - a.simToCanonical
  );

  let intraSum = 0;
  let intraPairs = 0;
  for (let i = 0; i < memberIndices.length; i++) {
    for (let j = i + 1; j < memberIndices.length; j++) {
      intraSum += matrix[memberIndices[i]][memberIndices[j]];
      intraPairs += 1;
    }
  }

  return {
    clusterId,
    canonicalIdx: medoidIdx,
    canonicalItem: items[medoidIdx],
    size: memberIndices.length,
    duplicateCount: memberIndices.length - 1,
    meanIntraCosine: intraPairs > 0 ? intraSum / intraPairs : 1,
    members,
  };
}

/**
 * Paraphrase clustering & deduplication over pairwise cosine similarity.
 * Supports greedy representative clustering and transitive connected components.
 */
export function clusterParaphrases(items, vectors, threshold = 0.44, { mode = "greedy" } = {}) {
  const list = Array.isArray(items) ? items : [];
  const vecs = Array.isArray(vectors) ? vectors : [];
  const n = list.length;
  const matrix = cosineMatrix(vecs);
  const clusters = [];

  if (n === 0) return { clusters, matrix, assignments: [], duplicateCount: 0, reductionPct: 0 };

  if (mode === "components") {
    const visited = new Uint8Array(n);
    for (let i = 0; i < n; i++) {
      if (visited[i]) continue;
      const queue = [i];
      visited[i] = 1;
      const members = [];
      while (queue.length) {
        const cur = queue.shift();
        members.push(cur);
        for (let j = 0; j < n; j++) {
          if (!visited[j] && matrix[cur][j] >= threshold) {
            visited[j] = 1;
            queue.push(j);
          }
        }
      }
      members.sort((a, b) => a - b);
      clusters.push(buildClusterRecord(clusters.length + 1, members, list, matrix));
    }
  } else {
    const reps = [];
    for (let i = 0; i < n; i++) {
      let bestCluster = -1;
      let bestSim = -Infinity;
      for (let c = 0; c < reps.length; c++) {
        const sim = matrix[i][reps[c].repIdx];
        if (sim >= threshold && sim > bestSim) {
          bestSim = sim;
          bestCluster = c;
        }
      }
      if (bestCluster >= 0) {
        reps[bestCluster].members.push(i);
      } else {
        reps.push({ repIdx: i, members: [i] });
      }
    }
    reps.forEach((r, idx) => {
      clusters.push(buildClusterRecord(idx + 1, r.members, list, matrix));
    });
  }

  const assignments = new Array(n).fill(0);
  clusters.forEach((c) => {
    for (const m of c.members) assignments[m.idx] = c.clusterId;
  });
  const duplicateCount = Math.max(0, n - clusters.length);
  const reductionPct = n > 0 ? (duplicateCount / n) * 100 : 0;
  return { clusters, matrix, assignments, duplicateCount, reductionPct };
}

/**
 * Evaluate predicted clustering against optional ground-truth `cluster` / `group` labels
 * using pairwise precision, recall, F1, plus intra-cluster vs inter-cluster cosine separation.
 */
export function evaluateClusteringQuality(items, assignments, matrix) {
  const n = items?.length || 0;
  if (n < 2) {
    return {
      hasGroundTruth: false,
      precision: null,
      recall: null,
      f1: null,
      tp: 0,
      fp: 0,
      fn: 0,
      intraMean: 1,
      interMean: 0,
      margin: 1,
    };
  }

  let hasGroundTruth = true;
  const truth = items.map((it) => {
    const lbl = String(it?.cluster ?? it?.group ?? "").trim();
    if (!lbl) hasGroundTruth = false;
    return lbl;
  });

  let tp = 0;
  let fp = 0;
  let fn = 0;
  let intraSum = 0;
  let intraCount = 0;
  let interSum = 0;
  let interCount = 0;

  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      const samePred = assignments[i] === assignments[j];
      const cos = matrix[i][j];
      if (hasGroundTruth) {
        const sameTrue = truth[i] === truth[j];
        if (samePred && sameTrue) tp += 1;
        else if (samePred && !sameTrue) fp += 1;
        else if (!samePred && sameTrue) fn += 1;

        if (sameTrue) {
          intraSum += cos;
          intraCount += 1;
        } else {
          interSum += cos;
          interCount += 1;
        }
      } else if (samePred) {
        intraSum += cos;
        intraCount += 1;
      } else {
        interSum += cos;
        interCount += 1;
      }
    }
  }

  const precision = hasGroundTruth ? (tp + fp > 0 ? tp / (tp + fp) : 1) : null;
  const recall = hasGroundTruth ? (tp + fn > 0 ? tp / (tp + fn) : 1) : null;
  const f1 = hasGroundTruth && precision + recall > 0
    ? (2 * precision * recall) / (precision + recall)
    : hasGroundTruth
    ? 0
    : null;
  const intraMean = intraCount > 0 ? intraSum / intraCount : 0;
  const interMean = interCount > 0 ? interSum / interCount : 0;

  return {
    hasGroundTruth,
    precision,
    recall,
    f1,
    tp,
    fp,
    fn,
    intraMean,
    interMean,
    margin: intraMean - interMean,
  };
}

/** Rank correlation (Kendall tau-b) between two ranked arrays of indices. */
export function kendallTauBetweenRankings(orderA, orderB) {
  const n = Math.min(orderA?.length || 0, orderB?.length || 0);
  if (n < 2) return 1;
  const posB = new Map(orderB.map((id, i) => [id, i]));
  let concordant = 0;
  let discordant = 0;
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      const aDiff = i - j;
      const bDiff = (posB.get(orderA[i]) ?? 0) - (posB.get(orderA[j]) ?? 0);
      if (aDiff * bDiff > 0) concordant += 1;
      else if (aDiff * bDiff < 0) discordant += 1;
    }
  }
  const denom = (n * (n - 1)) / 2;
  return denom ? (concordant - discordant) / denom : 1;
}

/** Rank correlation (Spearman rho) between two ranked arrays of indices. */
export function spearmanBetweenRankings(orderA, orderB) {
  const n = Math.min(orderA?.length || 0, orderB?.length || 0);
  if (n < 2) return 1;
  const posB = new Map(orderB.map((id, i) => [id, i]));
  let d2 = 0;
  for (let i = 0; i < n; i++) {
    const d = i - (posB.get(orderA[i]) ?? 0);
    d2 += d * d;
  }
  return 1 - (6 * d2) / (n * (n * n - 1));
}

/** Compute separation margin: mean(paraphrase cosines) - mean(distractor cosines). */
export function computeSeparationMargin(rankedEntries) {
  let relSum = 0;
  let relN = 0;
  let distSum = 0;
  let distN = 0;
  for (const r of rankedEntries || []) {
    if (r.item?.paraphrase) {
      relSum += r.score;
      relN += 1;
    } else {
      distSum += r.score;
      distN += 1;
    }
  }
  const relMean = relN ? relSum / relN : 0;
  const distMean = distN ? distSum / distN : 0;
  return { relMean, distMean, margin: relMean - distMean };
}

/** Mean Reciprocal Rank@K and Recall@1 over ranked entries carrying `item.paraphrase`. */
export function computeParaphraseRetrievalStats(rankedEntries, k = 5) {
  const slice = (rankedEntries || []).slice(0, k);
  let rr = 0;
  let hits = 0;
  let totalRel = 0;
  for (const r of rankedEntries || []) {
    if (r.item?.paraphrase) totalRel += 1;
  }
  for (let i = 0; i < slice.length; i++) {
    if (slice[i].item?.paraphrase) {
      if (rr === 0) rr = 1 / (i + 1);
      hits += 1;
    }
  }
  const top1Hit = Boolean(rankedEntries?.[0]?.item?.paraphrase);
  const precisionAtK = slice.length ? hits / slice.length : 0;
  const recallAtK = totalRel ? hits / totalRel : 0;
  return { rr, top1Hit, hits, totalRel, precisionAtK, recallAtK };
}

/** Fit 2D PCA via centered power iteration for semantic constellation plotting. */
export function fitPca2D(vectors, iterations = 24) {
  const list = Array.isArray(vectors) ? vectors : [];
  const n = list.length;
  const dim = list[0]?.length || 0;
  if (n === 0 || dim === 0) return { mean: [], pc1: [], pc2: [] };

  const mean = new Float64Array(dim);
  for (let i = 0; i < n; i++) {
    for (let d = 0; d < dim; d++) mean[d] += Number(list[i][d]) || 0;
  }
  for (let d = 0; d < dim; d++) mean[d] /= n;

  const centered = list.map((v) => {
    const out = new Float64Array(dim);
    for (let d = 0; d < dim; d++) out[d] = (Number(v[d]) || 0) - mean[d];
    return out;
  });

  const powerVec = (data, seedShift = 0) => {
    let vec = new Float64Array(dim);
    for (let d = 0; d < dim; d++) vec[d] = Math.sin((d + 1 + seedShift) * 1.6180339);
    const norm0 = l2Norm(vec) || 1;
    for (let d = 0; d < dim; d++) vec[d] /= norm0;

    for (let it = 0; it < iterations; it++) {
      const next = new Float64Array(dim);
      for (let i = 0; i < data.length; i++) {
        let dot = 0;
        const row = data[i];
        for (let d = 0; d < dim; d++) dot += row[d] * vec[d];
        for (let d = 0; d < dim; d++) next[d] += dot * row[d];
      }
      const norm = l2Norm(next);
      if (norm < 1e-12) break;
      for (let d = 0; d < dim; d++) vec[d] = next[d] / norm;
    }
    return vec;
  };

  const pc1 = powerVec(centered, 0);
  const deflated = centered.map((row) => {
    let proj = 0;
    for (let d = 0; d < dim; d++) proj += row[d] * pc1[d];
    const out = new Float64Array(dim);
    for (let d = 0; d < dim; d++) out[d] = row[d] - proj * pc1[d];
    return out;
  });
  const pc2 = powerVec(deflated, 17);
  return { mean: Array.from(mean), pc1: Array.from(pc1), pc2: Array.from(pc2) };
}

export function projectPca2D(vectors, pca) {
  if (!pca?.mean?.length) return (vectors || []).map(() => ({ x: 0, y: 0 }));
  return (vectors || []).map((v) => {
    let x = 0;
    let y = 0;
    for (let d = 0; d < pca.mean.length; d++) {
      const c = (Number(v[d]) || 0) - pca.mean[d];
      x += c * pca.pc1[d];
      y += c * pca.pc2[d];
    }
    return { x, y };
  });
}

/** Estimate memory/disk footprint for storing N 384-d vectors across precisions. */
export function estimateVectorStorage(count, dim = EMBEDDING_DIM) {
  const n = Math.max(0, Math.floor(Number(count) || 0));
  const d = Math.max(1, Math.floor(Number(dim) || EMBEDDING_DIM));
  const fp32Bytes = n * d * 4;
  const fp16Bytes = n * d * 2;
  const int8Bytes = n * d;
  const binaryBytes = n * Math.ceil(d / 8);
  const fmt = (bytes) => {
    if (bytes >= 1e6) return `${(bytes / 1e6).toFixed(2)} MB`;
    if (bytes >= 1e3) return `${(bytes / 1e3).toFixed(1)} KB`;
    return `${bytes} B`;
  };
  return {
    count: n,
    dim: d,
    fp32Bytes,
    fp16Bytes,
    int8Bytes,
    binaryBytes,
    fp32Label: fmt(fp32Bytes),
    fp16Label: fmt(fp16Bytes),
    int8Label: fmt(int8Bytes),
    binaryLabel: fmt(binaryBytes),
  };
}

// ── Stage 1 (3-Layer Bi-Encoder) -> Stage 2 (12-Layer Cross-Encoder) ─────────

/**
 * Join Stage 1 (Xenova/paraphrase-MiniLM-L3-v2) shortlist candidates with Stage 2
 * (Xenova/ms-marco-MiniLM-L-12-v2) cross-encoder logits/probs, measuring rank shifts,
 * MRR@5 gain, Spearman rho, and 3-layer vs 12-layer latency ratio.
 */
export function combineBiEncoderAndCrossEncoder(
  s1RankedShortlist,
  s2RawResults,
  { s1Ms = 0, s2Ms = 0 } = {},
) {
  const s1List = Array.isArray(s1RankedShortlist) ? s1RankedShortlist : [];
  const s2List = Array.isArray(s2RawResults) ? s2RawResults : [];
  if (s1List.length === 0 || s2List.length === 0) {
    return {
      rows: [],
      s1Mrr5: 0,
      s2Mrr5: 0,
      s1Top1Hit: false,
      s2Top1Hit: false,
      spearmanRho: 1,
      speedRatio: 1,
      nanCount: 0,
    };
  }

  const joined = s1List.map((s1Entry, pos) => {
    const r2 = s2List[pos] || {};
    const logit = Number(r2.logit ?? 0);
    const prob = Number(r2.prob ?? 0.5);
    return {
      id: s1Entry.item?.id || `C${s1Entry.idx + 1}`,
      role: s1Entry.item?.role || "Candidate",
      relevant: Boolean(s1Entry.item?.relevant),
      text: s1Entry.item?.text || "",
      origIdx: s1Entry.idx,
      s1Rank: s1Entry.rank,
      cosine: s1Entry.score,
      logit,
      prob,
      lexical: Number(r2.lexical ?? 0),
      keptTokens: Number(r2.keptTokens ?? 0),
      droppedTokens: Number(r2.droppedTokens ?? 0),
    };
  });

  const nanCount = countNonFinite(
    joined.map((r) => r.cosine),
    joined.map((r) => r.logit),
    joined.map((r) => r.prob),
  );

  const s2Sorted = [...joined].sort((a, b) => (b.logit - a.logit) || (a.s1Rank - b.s1Rank));
  const rows = s2Sorted.map((row, idx) => {
    const s2Rank = idx + 1;
    const rankShift = row.s1Rank - s2Rank;
    return {
      ...row,
      s2Rank,
      rankShift,
    };
  });

  const s1Order = s1List.map((r) => r.idx);
  const s2Order = rows.map((r) => r.origIdx);
  const spearmanRho = spearmanBetweenRankings(s1Order, s2Order);

  const mrrOf = (arr) => {
    const top = arr.slice(0, 5);
    for (let i = 0; i < top.length; i++) {
      if (top[i].relevant) return 1 / (i + 1);
    }
    return 0;
  };
  const s1Mrr5 = mrrOf(s1List.map((r) => ({ relevant: Boolean(r.item?.relevant) })));
  const s2Mrr5 = mrrOf(rows);
  const s1Top1Hit = Boolean(s1List[0]?.item?.relevant);
  const s2Top1Hit = Boolean(rows[0]?.relevant);
  const speedRatio = s1Ms > 0 ? +(s2Ms / s1Ms).toFixed(2) : 1;

  return {
    rows,
    s1Mrr5,
    s2Mrr5,
    s1Top1Hit,
    s2Top1Hit,
    spearmanRho,
    speedRatio,
    nanCount,
  };
}

// ── RFC 4180 CSV & Multi-Format Upload Parsing ───────────────────────────────

/** Ragged-safe RFC 4180 CSV parser supporting quoted multiline cells and escaped quotes. */
export function parseRfc4180Csv(text) {
  const src = String(text ?? "").replace(/^\uFEFF/, "");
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
    } else if (ch === '"') {
      inQuotes = true;
    } else if (ch === ",") {
      row.push(cell);
      cell = "";
    } else if (ch === "\r") {
      if (src[i + 1] === "\n") i += 1;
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

/** Parse .txt, .md, .csv, or .json uploads into normalized sentence items `{ id, text, cluster }`. */
export function parseUploadedSentences(filename, rawText) {
  const name = String(filename || "upload.txt");
  const ext = name.split(".").pop()?.toLowerCase() || "txt";
  const text = String(rawText ?? "").replace(/^\uFEFF/, "");
  const items = [];

  if (ext === "json") {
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
      : Array.isArray(parsed?.sentences)
      ? parsed.sentences
      : Array.isArray(parsed?.documents)
      ? parsed.documents
      : [];
    if (!arr.length) {
      throw new Error(`JSON file "${name}" must contain an array of strings or { text } objects.`);
    }
    arr.forEach((entry, idx) => {
      if (typeof entry === "string" && entry.trim()) {
        items.push({ id: `UP-${idx + 1}`, text: entry.trim(), cluster: "" });
      } else if (entry && typeof entry === "object") {
        const val = String(entry.text ?? entry.sentence ?? entry.body ?? entry.content ?? "")
          .trim();
        if (val) {
          items.push({
            id: String(entry.id || `UP-${idx + 1}`),
            text: val,
            cluster: String(entry.cluster ?? entry.group ?? entry.label ?? "").trim(),
          });
        }
      }
    });
  } else if (ext === "csv") {
    const rows = parseRfc4180Csv(text);
    if (!rows.length) throw new Error(`CSV file "${name}" contains no non-empty rows.`);
    const headers = rows[0].map((h) => h.trim().toLowerCase());
    const textIdx = headers.findIndex((h) =>
      /^(text|sentence|query|ticket|title|body|content)$/.test(h)
    );
    const clusterIdx = headers.findIndex((h) => /^(cluster|group|intent|label|topic)$/.test(h));
    const idIdx = headers.findIndex((h) => /^(id|key|ticket_id)$/.test(h));
    const hasHeader = textIdx >= 0 || clusterIdx >= 0 || idIdx >= 0;
    const startRow = hasHeader ? 1 : 0;
    const resolvedTextIdx = textIdx >= 0 ? textIdx : 0;

    for (let r = startRow; r < rows.length; r++) {
      const row = rows[r];
      const val = String(row[resolvedTextIdx] ?? "").trim();
      if (!val) continue;
      items.push({
        id: idIdx >= 0 && row[idIdx]?.trim() ? row[idIdx].trim() : `CSV-${items.length + 1}`,
        text: val,
        cluster: clusterIdx >= 0 ? String(row[clusterIdx] ?? "").trim() : "",
      });
    }
  } else {
    const lines = text
      .split(/\r?\n/)
      .map((l) => l.replace(/^[-*#>\s]+/, "").trim())
      .filter((l) => l.length > 0);
    lines.forEach((line, idx) => {
      const tabParts = line.split("\t");
      if (tabParts.length >= 2 && tabParts[1].trim()) {
        items.push({
          id: `LN-${idx + 1}`,
          text: tabParts[1].trim(),
          cluster: tabParts[0].trim(),
        });
      } else {
        items.push({ id: `LN-${idx + 1}`, text: line, cluster: "" });
      }
    });
  }

  if (!items.length) {
    throw new Error(`No usable sentences found in "${name}".`);
  }
  return items;
}

// ── OWASP Formula-Safe Exports (CSV / JSON / Markdown) ───────────────────────

/** Escape a CSV cell with OWASP CSV/Spreadsheet formula-injection protection. */
export function escapeCsvCell(value) {
  const raw = String(value ?? "");
  const safe = /^[=+\-@\t\r]/.test(raw) ? `'${raw}` : raw;
  if (/[",\r\n]/.test(safe)) {
    return `"${safe.replace(/"/g, '""')}"`;
  }
  return safe;
}

export function formatExportCsv(rows, columns) {
  const header = columns.map((c) => escapeCsvCell(c)).join(",");
  const body = (rows || []).map((row) =>
    columns.map((c) => escapeCsvCell(row?.[c] ?? "")).join(",")
  );
  return [header, ...body].join("\n");
}

export function formatExportJson(payload) {
  return JSON.stringify(
    {
      upstreamModel: UPSTREAM_MODEL,
      onnxRepo: ONNX_REPO,
      dtype: WASM_DTYPE,
      layers: NUM_LAYERS,
      dim: EMBEDDING_DIM,
      pooling: POOLING,
      exportedAt: new Date().toISOString(),
      ...payload,
    },
    null,
    2,
  );
}

export function formatExportMarkdown(title, metaLines, columns, rows) {
  const lines = [`# ${title}`, ""];
  for (const m of metaLines || []) lines.push(`- ${m}`);
  lines.push("");
  lines.push(`| ${columns.join(" | ")} |`);
  lines.push(`| ${columns.map(() => "---").join(" | ")} |`);
  for (const row of rows || []) {
    const cells = columns.map((c) =>
      String(row?.[c] ?? "").replace(/\|/g, "\\|").replace(/\r?\n/g, " ")
    );
    lines.push(`| ${cells.join(" | ")} |`);
  }
  return lines.join("\n");
}

// ── Curated Presets Across All 5 Routes ──────────────────────────────────────

export const OVERVIEW_PRESETS = [
  {
    id: "support-dedup",
    label: "Support Ticket Dedup",
    query: "How can I change the credit card linked to my monthly subscription?",
    candidates: [
      {
        id: "S1",
        text: "Where do I update my billing payment method for recurring charges?",
        paraphrase: true,
        role: "True paraphrase",
      },
      {
        id: "S2",
        text: "Steps to swap the debit or credit card on file for my plan.",
        paraphrase: true,
        role: "True paraphrase",
      },
      {
        id: "S3",
        text: "I need to switch to a different card before my next renewal.",
        paraphrase: true,
        role: "True paraphrase",
      },
      {
        id: "S4",
        text: "How do I cancel my subscription and request a full refund?",
        paraphrase: false,
        role: "Adjacent billing intent",
      },
      {
        id: "S5",
        text: "Why was my card declined twice during checkout yesterday?",
        paraphrase: false,
        role: "Related card failure",
      },
      {
        id: "S6",
        text: "Exporting annual PDF invoices for company expense reimbursement.",
        paraphrase: false,
        role: "Distractor",
      },
    ],
  },
  {
    id: "browser-perf",
    label: "3-Layer Edge Speed",
    query: "Cache ONNX model weights in browser storage so subsequent page visits work offline.",
    candidates: [
      {
        id: "E1",
        text: "Persist downloaded neural network blobs locally for zero-network reloads.",
        paraphrase: true,
        role: "True paraphrase",
      },
      {
        id: "E2",
        text: "Store quantized model files in Cache Storage to enable offline inference.",
        paraphrase: true,
        role: "True paraphrase",
      },
      {
        id: "E3",
        text: "Reuse locally saved weights across visits without re-fetching from Hugging Face.",
        paraphrase: true,
        role: "True paraphrase",
      },
      {
        id: "E4",
        text: "Render a responsive progress bar using CSS custom properties and ARIA live regions.",
        paraphrase: false,
        role: "UI layout topic",
      },
      {
        id: "E5",
        text: "Compress exported CSV tables to strip leading spreadsheet formula characters.",
        paraphrase: false,
        role: "Export security topic",
      },
      {
        id: "E6",
        text: "Configure TLS certificates on the upstream reverse proxy server.",
        paraphrase: false,
        role: "Distractor",
      },
    ],
  },
  {
    id: "release-notes",
    label: "Changelog Clustering",
    query: "Reduced cold-start latency by pre-compiling WebAssembly kernels at idle.",
    candidates: [
      {
        id: "R1",
        text: "Warming WASM shaders in background idle callbacks cuts startup delay.",
        paraphrase: true,
        role: "True paraphrase",
      },
      {
        id: "R2",
        text: "First-inference time dropped after ahead-of-time WebAssembly compilation.",
        paraphrase: true,
        role: "True paraphrase",
      },
      {
        id: "R3",
        text: "Pre-building WASM execution graphs eliminates initial stall on first run.",
        paraphrase: true,
        role: "True paraphrase",
      },
      {
        id: "R4",
        text: "Added dark-mode color tokens and responsive breakpoints to settings.",
        paraphrase: false,
        role: "UI change",
      },
      {
        id: "R5",
        text: "Increased maximum upload size limit to 50 MB for batch CSV imports.",
        paraphrase: false,
        role: "Storage change",
      },
      {
        id: "R6",
        text: "Fixed memory leak when disposing WebGL textures on tab navigation.",
        paraphrase: false,
        role: "Different subsystem",
      },
    ],
  },
  {
    id: "idiomatic-daily",
    label: "Conversational Paraphrases",
    query: "Let's postpone tomorrow's design review until next Tuesday morning.",
    candidates: [
      {
        id: "C1",
        text: "Can we push our UI walkthrough from tomorrow back to Tuesday AM?",
        paraphrase: true,
        role: "True paraphrase",
      },
      {
        id: "C2",
        text: "Moving tomorrow's architecture critique to early next week on Tuesday.",
        paraphrase: true,
        role: "True paraphrase",
      },
      {
        id: "C3",
        text: "Rescheduling the review session off tomorrow onto next Tuesday morning.",
        paraphrase: true,
        role: "True paraphrase",
      },
      {
        id: "C4",
        text: "Tomorrow's design review starts thirty minutes earlier than usual.",
        paraphrase: false,
        role: "Opposite schedule",
      },
      {
        id: "C5",
        text: "Please upload the Figma prototypes before tonight's deadline.",
        paraphrase: false,
        role: "Related task",
      },
      {
        id: "C6",
        text: "Quarterly budget sign-off was finalized by finance this afternoon.",
        paraphrase: false,
        role: "Distractor",
      },
    ],
  },
];

export const BASICS_PRESETS = [
  {
    id: "symmetric-paraphrase",
    label: "Symmetric Paraphrase Retrieval",
    query: "A small dog is sprinting across the wet grass in a public park.",
    candidates: [
      {
        id: "B1",
        text: "A puppy runs rapidly over damp lawn inside a city park.",
        paraphrase: true,
      },
      {
        id: "B2",
        text: "Across the rain-soaked meadow, a little terrier dashes forward.",
        paraphrase: true,
      },
      { id: "B3", text: "A tiny hound is racing through dewy turf outdoors.", paraphrase: true },
      { id: "B4", text: "A cat sleeps quietly on a sunlit living room sofa.", paraphrase: false },
      {
        id: "B5",
        text: "Park maintenance crews trimmed the oak trees near the gate.",
        paraphrase: false,
      },
      { id: "B6", text: "Two cyclists waited at a red traffic light downtown.", paraphrase: false },
    ],
  },
  {
    id: "intent-routing",
    label: "Fast 3-Layer Intent Routing",
    query: "Mobile Safari crashes when uploading photos larger than 12 megapixels.",
    candidates: [
      {
        id: "D1",
        text: "iOS Safari tab reloads unexpectedly on high-res camera uploads.",
        paraphrase: true,
      },
      {
        id: "D2",
        text: "Selecting oversized 12MP+ JPEG files terminates the Safari page on iPhone.",
        paraphrase: true,
      },
      {
        id: "D3",
        text: "Large image imports trigger an out-of-memory crash in Apple WebKit.",
        paraphrase: true,
      },
      {
        id: "D4",
        text: "Desktop Firefox renders SVG drop shadows slightly darker than Chrome.",
        paraphrase: false,
      },
      {
        id: "D5",
        text: "Password reset emails take three minutes to arrive on corporate domains.",
        paraphrase: false,
      },
      {
        id: "D6",
        text: "CSV export wraps negative numbers cleanly without Excel formula warnings.",
        paraphrase: false,
      },
    ],
  },
  {
    id: "long-context-128",
    label: "128-Token Limit vs Tail Signal",
    query: "Enable automatic two-factor recovery backup codes in account security settings.",
    candidates: [
      {
        id: "L1",
        text: "Turn on fallback MFA recovery keys inside your profile security panel.",
        paraphrase: true,
      },
      {
        id: "L2",
        text: `${
          "Quarterly server uptime logs, routine disk snapshots, bandwidth telemetry, and archival cache sweeps ran normally across regional clusters without incident. "
            .repeat(6)
        }Additionally, turn on automatic two-factor recovery backup codes inside account security settings.`,
        paraphrase: true,
      },
      {
        id: "L3",
        text: "Generate single-use 2FA backup passcodes so you never lose workspace access.",
        paraphrase: true,
      },
      {
        id: "L4",
        text: "Quarterly server uptime logs, routine disk snapshots, and bandwidth telemetry.",
        paraphrase: false,
      },
      {
        id: "L5",
        text: "Configure Slack webhook notifications for daily billing summary digests.",
        paraphrase: false,
      },
    ],
  },
];

export const PRACTICAL_PRESETS = [
  {
    id: "support-queue",
    label: "12 Support Tickets (4 Intents)",
    defaultThreshold: 0.36,
    items: [
      {
        id: "T-01",
        cluster: "billing-card",
        text: "How can I update the credit card on my monthly subscription?",
      },
      {
        id: "T-02",
        cluster: "billing-card",
        text: "Where do I change my saved payment method before renewal?",
      },
      {
        id: "T-03",
        cluster: "billing-card",
        text: "Need to swap out an expired Visa card for my plan.",
      },
      {
        id: "T-04",
        cluster: "sso-login",
        text: "Users see an SAML assertion mismatch error when signing in via Okta.",
      },
      {
        id: "T-05",
        cluster: "sso-login",
        text: "Single sign-on with Okta fails with invalid SAML signature.",
      },
      {
        id: "T-06",
        cluster: "sso-login",
        text: "Team members cannot log in through our corporate SSO identity provider.",
      },
      {
        id: "T-07",
        cluster: "csv-export",
        text: "Exported CSV report opens with garbled UTF-8 characters in Excel.",
      },
      {
        id: "T-08",
        cluster: "csv-export",
        text: "Downloaded spreadsheet shows broken accents when opened in Microsoft Excel.",
      },
      {
        id: "T-09",
        cluster: "csv-export",
        text: "How do I download table analytics as UTF-8 CSV without encoding issues?",
      },
      {
        id: "T-10",
        cluster: "api-rate",
        text: "Our webhook worker keeps hitting HTTP 429 rate-limit responses.",
      },
      {
        id: "T-11",
        cluster: "api-rate",
        text: "Requests are being throttled with 429 Too Many Requests errors.",
      },
      {
        id: "T-12",
        cluster: "api-rate",
        text: "What is the per-minute API burst quota before 429 throttling kicks in?",
      },
    ],
  },
  {
    id: "faq-variants",
    label: "10 Offline AI FAQs (3 Topics)",
    defaultThreshold: 0.42,
    items: [
      {
        id: "F-01",
        cluster: "offline-cache",
        text: "Does the app keep working on airplanes after the model is cached locally?",
      },
      {
        id: "F-02",
        cluster: "offline-cache",
        text: "Can I run inference completely offline once weights finish downloading?",
      },
      {
        id: "F-03",
        cluster: "offline-cache",
        text: "Will cached ONNX weights load without an internet connection?",
      },
      {
        id: "F-04",
        cluster: "offline-cache",
        text: "Is network access required after initial model download finishes?",
      },
      {
        id: "F-05",
        cluster: "privacy",
        text: "Are user prompts ever transmitted to external cloud APIs?",
      },
      {
        id: "F-06",
        cluster: "privacy",
        text: "Does any input text leave my browser tab during inference?",
      },
      {
        id: "F-07",
        cluster: "privacy",
        text: "Confirm that sensitive documents remain 100% on-device.",
      },
      {
        id: "F-08",
        cluster: "webgpu-fallback",
        text: "What happens on older laptops without WebGPU acceleration?",
      },
      {
        id: "F-09",
        cluster: "webgpu-fallback",
        text: "Does the demo automatically fall back to CPU WebAssembly when GPU is absent?",
      },
      {
        id: "F-10",
        cluster: "webgpu-fallback",
        text: "Can Firefox or Safari users run this without enabling experimental GPU flags?",
      },
    ],
  },
  {
    id: "incident-dedup",
    label: "8 Incident Alerts (3 Root Causes)",
    defaultThreshold: 0.40,
    items: [
      {
        id: "I-01",
        cluster: "db-pool",
        text: "Checkout API timing out waiting for PostgreSQL connection pool slots.",
      },
      {
        id: "I-02",
        cluster: "db-pool",
        text: "Postgres connection pool exhausted across eu-west-1 worker pods.",
      },
      {
        id: "I-03",
        cluster: "db-pool",
        text: "Orders failing with database acquire connection timeout errors.",
      },
      {
        id: "I-04",
        cluster: "tls-cert",
        text: "Staging webhook endpoint serving an expired TLS leaf certificate.",
      },
      {
        id: "I-05",
        cluster: "tls-cert",
        text: "SSL handshake failing because the gateway certificate expired at midnight.",
      },
      {
        id: "I-06",
        cluster: "tls-cert",
        text: "Renewed HTTPS cert did not propagate to edge ingress nodes.",
      },
      {
        id: "I-07",
        cluster: "dns-cache",
        text: "Clients resolve stale IP addresses due to oversized DNS TTL caching.",
      },
      {
        id: "I-08",
        cluster: "dns-cache",
        text: "Traffic still hitting decommissioned host because DNS records are cached.",
      },
    ],
  },
];

export const WILD_PROBES = [
  {
    id: "syntax-reorder",
    label: "1. Symmetric Word Reordering",
    expectPositiveMargin: true,
    hypothesis:
      "Even at 3 layers, paraphrase-MiniLM-L3-v2 maps active/passive paraphrases close together while rejecting unrelated scheduling sentences.",
    a: "The engineering team deployed the hotfix before morning traffic peaked.",
    b: "Prior to the morning rush, developers rolled out the emergency patch.",
    c: "The engineering team scheduled quarterly roadmap planning for Friday afternoon.",
  },
  {
    id: "negation-blindspot",
    label: "2. Negation Blindspot Trap",
    expectPositiveMargin: true,
    hypothesis:
      "3-layer bi-encoders pool tokens independently: a negated opposite ('did not pass') shares almost every lexical token and can beat a true paraphrase.",
    a: "The automated security audit passed every compliance check with zero findings.",
    b: "All regulatory verification rules succeeded cleanly during the automated review.",
    c: "The automated security audit did not pass compliance checks and flagged critical findings.",
  },
  {
    id: "numeric-direction",
    label: "3. Numeric & Direction Flip",
    expectPositiveMargin: true,
    hypothesis:
      "Directional changes ('rose 38%' vs 'fell 38%') share identical numbers and nouns, probing whether 3-layer cosine margin flips negative.",
    a: "Monthly recurring revenue rose by 38 percent after launching annual billing.",
    b: "Subscription income grew more than a third following yearly plan availability.",
    c: "Monthly recurring revenue fell by 38 percent after removing annual billing.",
  },
  {
    id: "subject-object-swap",
    label: "4. Subject–Object Reversal",
    expectPositiveMargin: true,
    hypothesis:
      "Mean pooling discards asymmetric subject/object word order when the same company names swap buyer vs acquired roles.",
    a: "Acme Cloud acquired Northwind Analytics for $140 million in cash.",
    b: "Northwind Analytics was purchased by Acme Cloud in a $140M all-cash deal.",
    c: "Northwind Analytics acquired Acme Cloud for $140 million in cash.",
  },
  {
    id: "register-shift",
    label: "5. Formal ↔ Colloquial Shift",
    expectPositiveMargin: true,
    hypothesis:
      "Tests whether 3-layer MiniLM-L3 bridges formal technical warnings and casual wording with minimal lexical overlap.",
    a: "Please refrain from powering off the workstation while firmware flashes.",
    b: "Don't unplug your computer until the BIOS update finishes.",
    c: "Please remember to back up your photos before traveling.",
  },
  {
    id: "cutoff-128",
    label: "6. 128-Token Cutoff Cliff",
    expectPositiveMargin: true,
    hypothesis:
      "sentence_bert_config.json sets max_seq_length = 128. Signals placed past token 128 get truncated unless expanded to 512 BERT positions.",
    a: "Enable hardware security key verification for administrator logins.",
    b: `${
      "Standard corporate compliance notice covering routine logging, archival backups, regional failover drills, and quarterly infrastructure checks across production clusters. "
        .repeat(5)
    }Require FIDO2 security keys whenever admins sign in.`,
    c: "Standard corporate compliance notice covering routine logging, archival backups, and regional failover drills.",
  },
];

export const MULTIMODEL_PRESETS = [
  {
    id: "browser-wasm-recall",
    label: "Browser WASM Speed vs Precision",
    query: "How can I prevent WebAssembly AI inference from freezing button clicks on the page?",
    candidates: [
      {
        id: "P1",
        text: "Run ONNX Runtime Web inside a dedicated module Web Worker off the main UI thread.",
        relevant: true,
        role: "True solution (low lexical overlap)",
      },
      {
        id: "P2",
        text:
          "Button clicks freeze when heavy loops stay synchronous; yield between items with scheduler.yield().",
        relevant: true,
        role: "Secondary fix",
      },
      {
        id: "P3",
        text:
          "WebAssembly AI models can download 18 MB q8 weights and report progress events per file.",
        relevant: false,
        role: "Keyword trap (WebAssembly AI)",
      },
      {
        id: "P4",
        text:
          "Button clicks inside WebAssembly retro games play synthetic chiptune sound effects cleanly.",
        relevant: false,
        role: "Keyword trap (WebAssembly button clicks)",
      },
      {
        id: "P5",
        text: "Check browser StorageManager quota estimates before saving large local files.",
        relevant: false,
        role: "Storage distractor",
      },
      {
        id: "P6",
        text:
          "Style interactive buttons with 44px minimum tap targets and high-contrast indigo borders.",
        relevant: false,
        role: "CSS distractor",
      },
    ],
  },
  {
    id: "incident-triage",
    label: "Incident Root Cause Rerank",
    query: "Why are EU checkout requests failing with 504 timeouts after the deploy?",
    candidates: [
      {
        id: "I1",
        text:
          "PostgreSQL connection pools on eu-west-1 exhausted all slots after a leaked transaction.",
        relevant: true,
        role: "Root cause",
      },
      {
        id: "I2",
        text: "EU checkout requests returned 200 OK during yesterday's pre-deploy load test.",
        relevant: false,
        role: "Keyword trap (EU checkout deploy)",
      },
      {
        id: "I3",
        text: "Configure Nginx proxy_read_timeout to 60 seconds in staging templates.",
        relevant: false,
        role: "Config distractor",
      },
      {
        id: "I4",
        text: "Edge TLS certificate renewal completed cleanly without dropping EU traffic.",
        relevant: false,
        role: "Unrelated status",
      },
      {
        id: "I5",
        text: "Database read replicas in eu-west-1 stalled under unclosed checkout pool locks.",
        relevant: true,
        role: "Supporting evidence",
      },
      {
        id: "I6",
        text: "Weekly deploy changelog lists updated React icons for the checkout footer.",
        relevant: false,
        role: "Keyword trap (deploy checkout)",
      },
    ],
  },
  {
    id: "security-policy",
    label: "CSV Formula Injection Audit",
    query: "How do we stop exported CSV spreadsheets from executing Excel formulas?",
    candidates: [
      {
        id: "C1",
        text:
          "Prefix any cell starting with =, +, -, @, tab, or CR with a leading single quote before quoting.",
        relevant: true,
        role: "OWASP mitigation",
      },
      {
        id: "C2",
        text: "Exported CSV spreadsheets support multi-line quoted fields under RFC 4180 parsing.",
        relevant: false,
        role: "Keyword trap (exported CSV spreadsheets)",
      },
      {
        id: "C3",
        text:
          "Excel formulas calculate quarterly revenue totals automatically inside financial sheets.",
        relevant: false,
        role: "Keyword trap (Excel formulas)",
      },
      {
        id: "C4",
        text:
          "Sanitize CSV output cells with OWASP formula neutralization so spreadsheet apps treat them as text.",
        relevant: true,
        role: "True defense",
      },
      {
        id: "C5",
        text: "Enable UTF-8 BOM headers when formatting localized numeric columns.",
        relevant: false,
        role: "Adjacent CSV detail",
      },
      {
        id: "C6",
        text: "Store JSON exports inside Blob URLs and revoke them during pagehide.",
        relevant: false,
        role: "Distractor",
      },
    ],
  },
  {
    id: "caching-rule",
    label: "Service Worker Model Cache Rule",
    query: "Why must sw.js avoid copying Transformers.js model blobs into a second cache?",
    candidates: [
      {
        id: "W1",
        text:
          "Double-storing large weights exhausts origin storage quota and causes browser cache eviction.",
        relevant: true,
        role: "Exact invariant",
      },
      {
        id: "W2",
        text:
          "Serve model files by matching across all existing caches while sw.js only stores the app shell.",
        relevant: true,
        role: "Shared architecture rule",
      },
      {
        id: "W3",
        text: "Transformers.js downloads quantized ONNX weights from Hugging Face CDN endpoints.",
        relevant: false,
        role: "Keyword trap (Transformers.js model)",
      },
      {
        id: "W4",
        text: "Registering sw.js enables offline navigation for static HTML and CSS pages.",
        relevant: false,
        role: "Keyword trap (sw.js offline)",
      },
      {
        id: "W5",
        text: "WebGPU shaders compile WGSL kernels faster on discrete desktop adapters.",
        relevant: false,
        role: "Distractor",
      },
      {
        id: "W6",
        text: "Model cards document license SPDX identifiers and hidden layer counts.",
        relevant: false,
        role: "Distractor",
      },
    ],
  },
];
