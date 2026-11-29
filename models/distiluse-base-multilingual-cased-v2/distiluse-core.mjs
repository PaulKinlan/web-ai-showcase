// Pure, side-effect-free domain logic for sentence-transformers/distiluse-base-multilingual-cased-v2
// (Xenova/distiluse-base-multilingual-cased-v2, Apache-2.0, ~134.7M params, 6-layer DistilBertModel,
// 119,547 cased multilingual WordPiece vocab, 15+ aligned languages).
//
// Verified Live on Hugging Face (?blobs=true):
//   onnx/model_quantized.onnx : 135,317,281 B (135.32 MB)
//   tokenizer.json            :   2,919,362 B (2.92 MB)
//   config.json               :         609 B
//   tokenizer_config.json     :         422 B
//   First-visit download      : 138,237,674 B (138.24 MB decimal)
//   1_Pooling/config.json     : pooling_mode_mean_tokens = true, word_embedding_dimension = 768
//   2_Dense/config.json       : in_features = 768, out_features = 512, Tanh (omitted in Xenova ONNX)
//   sentence_bert_config.json : max_seq_length = 128, do_lower_case = false
//   config.json               : max_position_embeddings = 512, vocab_size = 119547, dim = 768
//   Empirical Chrome check    : pipeline("feature-extraction", ...) outputs [N, 768] vectors
//
// Stage 2 Multi-Model Verifier (reusing ../mdeberta-v3-base-xnli-multilingual-nli-2mil7/worker.js):
//   Xenova/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7 (MIT, q8 WASM:
//   onnx/model_quantized.onnx = 338,679,132 B + tokenizer.json = 16,316,151 B + configs = 1,553 B
//   = 354,996,836 B = 355.0 MB; combined first-visit = 493.24 MB).

export const UPSTREAM_MODEL = "sentence-transformers/distiluse-base-multilingual-cased-v2";
export const ONNX_REPO = "Xenova/distiluse-base-multilingual-cased-v2";
export const ONNX_FILE = "onnx/model_quantized.onnx";
export const WASM_BYTES = 135_317_281;
export const TOKENIZER_BYTES = 2_919_362;
export const CONFIG_BYTES = 609 + 422; // 1,031 B
export const WASM_TOTAL_BYTES = WASM_BYTES + TOKENIZER_BYTES + CONFIG_BYTES; // 138,237,674 B
export const WASM_SIZE_MB = 138.24;
export const WASM_DTYPE = "q8";
export const TASK = "feature-extraction";
export const HF_PIPELINE_TAG = "sentence-similarity";
export const LICENSE = "apache-2.0";
export const LICENSE_SPDX = "Apache-2.0";
export const ARCHITECTURE =
  "DistilBertModel (6 layers, 12 heads, 768 hidden, 3,072 FFN, 119,547 cased multilingual WordPiece)";
export const PARAM_COUNT_M = 134.7;
export const EMBEDDING_DIM = 768;
export const UPSTREAM_DENSE_DIM = 512;
export const VOCAB_SIZE = 119547;
export const MAX_POSITION_EMBEDDINGS = 512;
export const SENTENCE_TRANSFORMER_MAX_SEQ = 128;
export const POOLING = "mean";
export const DO_LOWER_CASE = false;
export const CLS_TOKEN_ID = 101;
export const SEP_TOKEN_ID = 102;
export const UNK_TOKEN_ID = 100;
export const PAD_TOKEN_ID = 0;

export const SUPPORTED_LANGUAGES = Object.freeze([
  "ar",
  "de",
  "en",
  "es",
  "fr",
  "it",
  "ja",
  "ko",
  "nl",
  "pl",
  "pt",
  "ru",
  "th",
  "tr",
  "zh-Hans",
  "zh-Hant",
]);

// Stage 2 Cross-Lingual NLI verifier (reusing ../mdeberta-v3-base-xnli-multilingual-nli-2mil7/worker.js)
export const STAGE2_UPSTREAM = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7";
export const STAGE2_REPO = "Xenova/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7";
export const STAGE2_ONNX_BYTES = 338_679_132;
export const STAGE2_FIRST_VISIT_BYTES = 354_996_836;
export const STAGE2_SIZE_MB = 355.0;
export const STAGE2_DTYPE = "q8";
export const STAGE2_LICENSE = "MIT";
export const COMBINED_WEIGHTS_MB = 474.0; // 135.32 MB + 338.68 MB
export const COMBINED_FIRST_VISIT_MB = 493.24; // 138.24 MB + 355.00 MB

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
      histRange: 0.15,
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
  const histRange = Math.max(0.1, Math.abs(min), Math.abs(max));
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

/** Detect broad writing script of an input sentence for multilingual telemetry. */
export function detectScriptLabel(text) {
  const s = String(text ?? "");
  if (/[\u0600-\u06FF]/.test(s)) return "Arabic";
  if (/[\u3040-\u30FF]/.test(s)) return "Japanese";
  if (/[\uAC00-\uD7AF]/.test(s)) return "Korean";
  if (/[\u4E00-\u9FFF]/.test(s)) return "CJK";
  if (/[\u0400-\u04FF]/.test(s)) return "Cyrillic";
  if (/[\u0E00-\u0E7F]/.test(s)) return "Thai";
  if (/[äöüßÄÖÜ]/.test(s)) return "Latin-DE";
  if (/[ñáéíóú¿¡]/i.test(s)) return "Latin-ES";
  if (/[çàâêîôûéèëïü]/i.test(s)) return "Latin-FR/PT";
  return "Latin";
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

/**
 * Multilingual similarity clustering & deduplication over pairwise cosine similarity.
 * Supports "greedy" representative clustering and "components" connected-component linkage.
 */
export function clusterMultilingualSentences(
  items,
  vectors,
  threshold = 0.56,
  { mode = "greedy" } = {},
) {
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

  const languages = [
    ...new Set(members.map((m) => m.item?.lang || detectScriptLabel(m.item?.text))),
  ];

  return {
    clusterId,
    canonicalIdx: medoidIdx,
    canonicalItem: items[medoidIdx],
    size: memberIndices.length,
    duplicateCount: memberIndices.length - 1,
    meanIntraCosine: intraPairs > 0 ? intraSum / intraPairs : 1,
    languages,
    members,
  };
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

/** Compute separation margin: mean(equivalent cosines) - mean(distractor cosines). */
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

/** Mean Reciprocal Rank@K and Recall@K over ranked entries carrying `item.paraphrase`. */
export function computeCrossLingualRetrievalStats(rankedEntries, k = 5) {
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

/** Fit 2D PCA via centered power iteration for multilingual semantic constellation plotting. */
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
    const vec = new Float64Array(dim);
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

/** Estimate memory/disk footprint for storing N 768-d vectors across precisions. */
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

// ── Stage 2 Cross-Lingual NLI Verification (mDeBERTa-v3 XNLI) ────────────────

export function resolveNliClassIndices(classNames) {
  const names = (Array.isArray(classNames) ? classNames : []).map((s) => String(s).toLowerCase());
  const entailmentIdx = Math.max(0, names.findIndex((n) => n.includes("entail")));
  let contradictionIdx = names.findIndex((n) => n.includes("contra"));
  if (contradictionIdx < 0) contradictionIdx = Math.min(2, Math.max(0, names.length - 1));
  let neutralIdx = names.findIndex((n) => n.includes("neutr"));
  if (neutralIdx < 0) {
    neutralIdx = [0, 1, 2].find((i) => i !== entailmentIdx && i !== contradictionIdx) ?? 1;
  }
  return { entailmentIdx, neutralIdx, contradictionIdx };
}

/**
 * Evaluate Stage 1 multilingual bi-encoder cosine similarity alongside Stage 2
 * mDeBERTa-v3 XNLI direct cross-lingual entailment/contradiction probabilities.
 *
 * Uses dynamic `id2label` class mapping from mdeberta-v3 worker output (`res.nli[0]`).
 */
export function evaluateCrossLingualNli(cosine, nliResult) {
  const cos = Number.isFinite(Number(cosine)) ? Number(cosine) : 0;
  const row = Array.isArray(nliResult?.nli) ? nliResult.nli[0] : null;
  const classNames = Array.isArray(nliResult?.classNames) ? nliResult.classNames : [];
  const idxMap = nliResult?.indices || resolveNliClassIndices(classNames);
  const probs = Array.isArray(row?.probs) ? row.probs : [];

  const entailmentProb = Number(
    row?.entailmentProb ?? probs[idxMap.entailmentIdx] ?? 0,
  );
  const neutralProb = Number(
    row?.neutralProb ?? probs[idxMap.neutralIdx] ?? 0,
  );
  const contradictionProb = Number(
    row?.contradictionProb ?? probs[idxMap.contradictionIdx] ?? 0,
  );

  const pairDenom = entailmentProb + contradictionProb;
  const entailVsContra = pairDenom > 0 ? entailmentProb / pairDenom : 0.5;

  const nanCount = countNonFinite(
    [cos, entailmentProb, neutralProb, contradictionProb, entailVsContra],
    row?.logits || [],
  );

  let verdict = "CROSS-LINGUAL ENTAILMENT";
  let tone = "good";
  if (
    contradictionProb >= entailmentProb + 0.12 ||
    (contradictionProb >= 0.35 && entailmentProb < 0.25)
  ) {
    verdict = cos >= 0.5 ? "CONTRADICTION TRAP (HIGH COSINE)" : "CONTRADICTION";
    tone = "bad";
  } else if (entailmentProb < 0.42 || entailmentProb <= contradictionProb + 0.15) {
    verdict = cos >= 0.4 ? "RELATED TOPIC ONLY" : "UNRELATED";
    tone = "warn";
  }

  const combinedScore = Math.max(
    0,
    Math.min(1, cos * 0.35 + entailmentProb * 0.65 - contradictionProb * 0.6),
  );

  return {
    cosine: cos,
    entailmentProb,
    neutralProb,
    contradictionProb,
    entailVsContra,
    combinedScore,
    verdict,
    tone,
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
  if (inQuotes || cell.length > 0 || row.length > 0) {
    row.push(cell);
    rows.push(row);
  }
  return rows.filter((r) => r.some((c) => c.trim().length > 0));
}

/** Parse .txt, .md, .csv, or .json into normalized `{ id, cluster, lang, text }` items. */
export function parseUploadedSentences(filename, content) {
  const name = String(filename || "").toLowerCase();
  const raw = String(content ?? "").trim();
  if (!raw) throw new Error(`File "${filename || "upload"}" is empty.`);

  const out = [];
  if (name.endsWith(".json")) {
    const parsed = JSON.parse(raw);
    const arr = Array.isArray(parsed)
      ? parsed
      : Array.isArray(parsed?.items)
      ? parsed.items
      : Array.isArray(parsed?.sentences)
      ? parsed.sentences
      : null;
    if (!arr) {
      throw new Error("JSON upload must be an array of strings or { text, cluster } objects.");
    }
    arr.forEach((entry, idx) => {
      if (typeof entry === "string" && entry.trim()) {
        const text = entry.trim();
        out.push({ id: `D${idx + 1}`, cluster: "", lang: detectScriptLabel(text), text });
      } else if (entry && typeof entry === "object") {
        const text = String(entry.text ?? entry.sentence ?? entry.query ?? "").trim();
        if (text) {
          out.push({
            id: String(entry.id || `D${idx + 1}`),
            cluster: String(entry.cluster ?? entry.group ?? entry.intent ?? "").trim(),
            lang: String(entry.lang || detectScriptLabel(text)),
            text,
          });
        }
      }
    });
  } else if (name.endsWith(".csv")) {
    const rows = parseRfc4180Csv(raw);
    if (!rows.length) throw new Error("CSV file has no non-empty rows.");
    const header = rows[0].map((h) => h.trim().toLowerCase());
    const hasHeader = header.some((h) =>
      ["text", "sentence", "ticket", "query", "body", "cluster", "intent", "lang"].includes(h)
    );
    const startIdx = hasHeader ? 1 : 0;
    const textCol = hasHeader
      ? Math.max(
        0,
        header.findIndex((h) =>
          ["text", "sentence", "ticket", "query", "body", "title"].includes(h)
        ),
      )
      : 0;
    const clusterCol = hasHeader
      ? header.findIndex((h) => ["cluster", "group", "intent", "topic", "label"].includes(h))
      : rows[0].length > 1
      ? 1
      : -1;
    const langCol = hasHeader ? header.findIndex((h) => ["lang", "language"].includes(h)) : -1;

    for (let i = startIdx; i < rows.length; i++) {
      const cols = rows[i];
      const text = String(cols[textCol] ?? "").trim();
      if (!text) continue;
      const cluster = clusterCol >= 0 ? String(cols[clusterCol] ?? "").trim() : "";
      const lang = langCol >= 0 && cols[langCol]
        ? String(cols[langCol]).trim()
        : detectScriptLabel(text);
      out.push({ id: `D${out.length + 1}`, cluster, lang, text });
    }
  } else {
    const lines = raw.split(/\r?\n/);
    for (const line of lines) {
      const cleaned = line.replace(/^\s*(?:[-*+]|\d+[.)])\s+/, "").trim();
      if (!cleaned) continue;
      const tabParts = cleaned.split("\t");
      if (tabParts.length >= 2) {
        const text = tabParts.slice(1).join(" ").trim();
        out.push({
          id: `D${out.length + 1}`,
          cluster: tabParts[0].trim(),
          lang: detectScriptLabel(text),
          text,
        });
      } else {
        out.push({
          id: `D${out.length + 1}`,
          cluster: "",
          lang: detectScriptLabel(cleaned),
          text: cleaned,
        });
      }
    }
  }

  if (!out.length) throw new Error(`No usable sentences found in "${filename || "upload"}".`);
  return out.slice(0, 120);
}

// ── OWASP Formula-Safe CSV / JSON / Markdown Exports ─────────────────────────

/** Neutralize spreadsheet formula prefixes (=, +, -, @, tab, CR) and quote per RFC 4180. */
export function escapeCsvCell(value) {
  let str = String(value ?? "");
  if (/^[=+\-@\t\r]/.test(str) || /^[\t\r ]+[=+\-@]/.test(str)) {
    str = `'${str}`;
  }
  if (/[",\r\n]/.test(str)) {
    return `"${str.replace(/"/g, '""')}"`;
  }
  return str;
}

export function formatExportCsv(rows, columns) {
  const header = columns.map(escapeCsvCell).join(",");
  const body = (rows || []).map((row) =>
    columns.map((col) => escapeCsvCell(row?.[col] ?? "")).join(",")
  );
  return [header, ...body].join("\r\n");
}

export function formatExportJson(payload) {
  return JSON.stringify(
    {
      exportedAt: new Date().toISOString(),
      upstreamModel: UPSTREAM_MODEL,
      model: ONNX_REPO,
      dtype: WASM_DTYPE,
      dim: EMBEDDING_DIM,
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
  out.push(`| ${columns.map(safeCell).join(" | ")} |`);
  out.push(`| ${columns.map(() => "---").join(" | ")} |`);
  for (const r of rows || []) {
    out.push(`| ${columns.map((c) => safeCell(r?.[c])).join(" | ")} |`);
  }
  return out.join("\n");
}

// ── Curated Multilingual Presets Across All 5 Routes ─────────────────────────

export const OVERVIEW_PRESETS = [
  {
    id: "support-15lang",
    label: "1. Cross-Lingual Support (EN → 8 Languages)",
    query: "How do I reset my account password?",
    candidates: [
      {
        id: "S1",
        lang: "ES",
        text: "¿Cómo puedo restablecer la contraseña de mi cuenta?",
        paraphrase: true,
        role: "Spanish equivalent",
      },
      {
        id: "S2",
        lang: "DE",
        text: "Wie kann ich mein Kontopasswort zurücksetzen?",
        paraphrase: true,
        role: "German equivalent",
      },
      {
        id: "S3",
        lang: "FR",
        text: "Comment réinitialiser le mot de passe de mon compte ?",
        paraphrase: true,
        role: "French equivalent",
      },
      {
        id: "S4",
        lang: "JA",
        text: "パスワードをリセットするにはどうすればいいですか？",
        paraphrase: true,
        role: "Japanese equivalent",
      },
      {
        id: "S5",
        lang: "AR",
        text: "كيف يمكنني إعادة تعيين كلمة مرور حسابي؟",
        paraphrase: true,
        role: "Arabic equivalent",
      },
      {
        id: "S6",
        lang: "KO",
        text: "계정 비밀번호를 재설정하려면 어떻게 해야 하나요?",
        paraphrase: true,
        role: "Korean equivalent",
      },
      {
        id: "S7",
        lang: "EN-D",
        text: "The weather in Tokyo is sunny and mild today.",
        paraphrase: false,
        role: "Off-topic English",
      },
      {
        id: "S8",
        lang: "ES-D",
        text: "La factura mensual del servidor se pagó ayer por transferencia.",
        paraphrase: false,
        role: "Spanish billing distractor",
      },
    ],
  },
  {
    id: "ecommerce-search",
    label: "2. Cross-Lingual Product Catalog",
    query: "Waterproof wireless noise-cancelling over-ear headphones",
    candidates: [
      {
        id: "P1",
        lang: "DE",
        text: "Wasserdichte kabellose Over-Ear-Kopfhörer mit aktiver Geräuschunterdrückung",
        paraphrase: true,
        role: "German catalog match",
      },
      {
        id: "P2",
        lang: "FR",
        text: "Casque audio sans fil étanche à réduction de bruit active",
        paraphrase: true,
        role: "French catalog match",
      },
      {
        id: "P3",
        lang: "JA",
        text: "防水ワイヤレスノイズキャンセリングオーバーイヤーヘッドホン",
        paraphrase: true,
        role: "Japanese catalog match",
      },
      {
        id: "P4",
        lang: "ES",
        text: "Auriculares inalámbricos resistentes al agua con cancelación de ruido",
        paraphrase: true,
        role: "Spanish catalog match",
      },
      {
        id: "P5",
        lang: "IT",
        text: "Zaino impermeabile da trekking con caricatore solare integrato",
        paraphrase: false,
        role: "Italian backpack distractor",
      },
      {
        id: "P6",
        lang: "EN-D",
        text: "Stainless steel pour-over coffee kettle with gooseneck spout",
        paraphrase: false,
        role: "English kitchen distractor",
      },
    ],
  },
  {
    id: "news-alignment",
    label: "3. Global Headline Alignment (FR → Multi)",
    query: "Les banques centrales maintiennent les taux d'intérêt inchangés face à l'inflation.",
    candidates: [
      {
        id: "N1",
        lang: "EN",
        text: "Central banks keep interest rates unchanged amid inflation concerns.",
        paraphrase: true,
        role: "English headline",
      },
      {
        id: "N2",
        lang: "DE",
        text: "Zentralbanken lassen Leitzinsen angesichts der Inflation unverändert.",
        paraphrase: true,
        role: "German headline",
      },
      {
        id: "N3",
        lang: "ZH",
        text: "面对通胀压力，各国央行维持利率不变。",
        paraphrase: true,
        role: "Chinese headline",
      },
      {
        id: "N4",
        lang: "RU",
        text: "Центральные банки сохранили процентные ставки без изменений на фоне инфляции.",
        paraphrase: true,
        role: "Russian headline",
      },
      {
        id: "N5",
        lang: "ES",
        text: "El equipo nacional ganó la final del campeonato europeo en tiempo extra.",
        paraphrase: false,
        role: "Spanish sports distractor",
      },
      {
        id: "N6",
        lang: "FR-D",
        text: "Un nouveau télescope spatial détecte de la vapeur d'eau sur une exoplanète.",
        paraphrase: false,
        role: "French astronomy distractor",
      },
    ],
  },
  {
    id: "cased-entity-probe",
    label: "4. Cased Proper Nouns & Acronyms",
    query: "Apple opens a new robotics research laboratory in Munich.",
    candidates: [
      {
        id: "C1",
        lang: "DE",
        text: "Apple eröffnet ein neues Robotik-Forschungslabor in München.",
        paraphrase: true,
        role: "German cased match",
      },
      {
        id: "C2",
        lang: "PT",
        text: "A Apple inaugura um novo laboratório de pesquisa em robótica em Munique.",
        paraphrase: true,
        role: "Portuguese cased match",
      },
      {
        id: "C3",
        lang: "NL",
        text: "Apple opent een nieuw onderzoekslaboratorium voor robotica in München.",
        paraphrase: true,
        role: "Dutch cased match",
      },
      {
        id: "C4",
        lang: "EN-D",
        text: "Fresh green apples are harvested in orchards across Bavaria every autumn.",
        paraphrase: false,
        role: "Lowercase fruit homonym",
      },
      {
        id: "C5",
        lang: "DE-D",
        text: "Die Bäckerei am Marienplatz verkauft jeden Morgen frischen Apfelstrudel.",
        paraphrase: false,
        role: "German bakery distractor",
      },
    ],
  },
];

export const BASICS_PRESETS = [
  {
    id: "cross-lingual-pooling",
    label: "1. Cross-Lingual Mean vs CLS Alignment",
    query: "The overnight train to Zurich departs from platform four at 22:15.",
    candidates: [
      {
        id: "L1",
        paraphrase: true,
        text: "Der Nachtzug nach Zürich fährt um 22:15 Uhr von Gleis vier ab.",
      },
      {
        id: "L2",
        paraphrase: true,
        text: "El tren nocturno hacia Zúrich sale del andén cuatro a las 22:15.",
      },
      {
        id: "L3",
        paraphrase: true,
        text: "チューリッヒ行きの夜行列車は22時15分に4番線から出発します。",
      },
      {
        id: "L4",
        paraphrase: false,
        text: "Zurich airport expanded its international baggage terminal last spring.",
      },
      {
        id: "L5",
        paraphrase: false,
        text: "High-speed rail tickets in Germany require seat reservations on holidays.",
      },
    ],
  },
  {
    id: "cased-sensitivity",
    label: "2. Cased WordPiece Sensitivity (do_lower_case: false)",
    query: "WHO issues updated air quality guidelines for European cities.",
    candidates: [
      {
        id: "L1",
        paraphrase: true,
        text:
          "Die WHO veröffentlicht aktualisierte Luftqualitätsrichtlinien für europäische Städte.",
      },
      {
        id: "L2",
        paraphrase: true,
        text: "L'OMS publie des lignes directrices actualisées sur la qualité de l'air en Europe.",
      },
      {
        id: "L3",
        paraphrase: false,
        text: "who asked about the quality of those vintage speakers yesterday afternoon?",
      },
      {
        id: "L4",
        paraphrase: false,
        text: "Municipal water treatment plants lowered chlorine usage across southern Spain.",
      },
    ],
  },
  {
    id: "long-tail-128",
    label: "3. 128-Tok vs 512-Tok Tail Information Cutoff",
    query: "Where is the backup encryption recovery key stored?",
    candidates: [
      {
        id: "L1",
        paraphrase: true,
        text: "El código de recuperación de cifrado se guarda en la bóveda offline.",
      },
      {
        id: "L2",
        paraphrase: true,
        text:
          "This onboarding handbook covers standard workspace policies, browser cookie lifetimes, keyboard navigation shortcuts, regional holiday calendars, printer maintenance routines, office badge renewals, travel expense thresholds, quarterly hardware refresh windows, meeting room etiquette, guest wifi provisioning, ergonomic desk stipends, bicycle locker permits, mailroom forwarding rules, cafeteria composting bins, and visitor escort procedures across our Zurich and Madrid hubs. " +
          "Regarding disaster recovery for encrypted laptops: Der Backup-Wiederherstellungsschlüssel für die Festplattenverschlüsselung wird im Offline-Hardware-Tresor aufbewahrt.",
      },
      {
        id: "L3",
        paraphrase: false,
        text:
          "Workspace policies cover badge renewals, printer maintenance, and holiday calendars.",
      },
      {
        id: "L4",
        paraphrase: false,
        text: "Cafeteria composting bins and bicycle lockers are located near the east courtyard.",
      },
    ],
  },
];

export const PRACTICAL_PRESETS = [
  {
    id: "global-tickets",
    label: "1. Global 12-Language Support Queue (4 Intents × 3)",
    threshold: 0.56,
    items: [
      {
        id: "T1",
        cluster: "password-reset",
        lang: "EN",
        text: "I cannot log in because my password reset email never arrived.",
      },
      {
        id: "T2",
        cluster: "password-reset",
        lang: "ES",
        text:
          "No puedo iniciar sesión porque nunca llegó el correo para restablecer mi contraseña.",
      },
      {
        id: "T3",
        cluster: "password-reset",
        lang: "JA",
        text: "パスワード再設定メールが届かず、アカウントにログインできません。",
      },
      {
        id: "T4",
        cluster: "billing-refund",
        lang: "DE",
        text: "Meine Kreditkarte wurde doppelt belastet, bitte erstatten Sie die zweite Buchung.",
      },
      {
        id: "T5",
        cluster: "billing-refund",
        lang: "FR",
        text: "Ma carte bancaire a été débitée deux fois, merci de rembourser le doublon.",
      },
      {
        id: "T6",
        cluster: "billing-refund",
        lang: "PT",
        text: "Fui cobrado em duplicidade no cartão de crédito e preciso de reembolso.",
      },
      {
        id: "T7",
        cluster: "shipping-delay",
        lang: "IT",
        text: "Il mio pacco risulta bloccato in dogana da cinque giorni senza aggiornamenti.",
      },
      {
        id: "T8",
        cluster: "shipping-delay",
        lang: "NL",
        text: "Mijn pakket staat al vijf dagen stil bij de douane zonder nieuwe trackingstatus.",
      },
      {
        id: "T9",
        cluster: "shipping-delay",
        lang: "PL",
        text: "Moja paczka utknęła w odprawie celnej od pięciu dni bez aktualizacji.",
      },
      {
        id: "T10",
        cluster: "gdpr-export",
        lang: "EN",
        text: "How can I download a complete GDPR export of my personal workspace data?",
      },
      {
        id: "T11",
        cluster: "gdpr-export",
        lang: "AR",
        text: "كيف يمكنني تنزيل نسخة كاملة من بياناتي الشخصية وفقًا للائحة حماية البيانات؟",
      },
      {
        id: "T12",
        cluster: "gdpr-export",
        lang: "KO",
        text: "개인 작업 공간 데이터의 전체 백업 아카이브를 어떻게 다운로드하나요?",
      },
    ],
  },
  {
    id: "multilingual-faq",
    label: "2. Cross-Lingual Help Center FAQ Deduplication",
    threshold: 0.56,
    items: [
      {
        id: "F1",
        cluster: "cancel-plan",
        lang: "EN",
        text: "How do I cancel my annual Pro subscription before auto-renewal?",
      },
      {
        id: "F2",
        cluster: "cancel-plan",
        lang: "ES",
        text: "¿Cómo cancelo mi suscripción anual Pro antes de la renovación automática?",
      },
      {
        id: "F3",
        cluster: "cancel-plan",
        lang: "DE",
        text: "Wie kündige ich mein jährliches Pro-Abo vor der automatischen Verlängerung?",
      },
      {
        id: "F4",
        cluster: "sso-saml",
        lang: "FR",
        text: "Comment configurer l'authentification unique SAML 2.0 avec Okta ?",
      },
      {
        id: "F5",
        cluster: "sso-saml",
        lang: "EN",
        text: "Steps to set up SAML 2.0 single sign-on with Okta.",
      },
      {
        id: "F6",
        cluster: "sso-saml",
        lang: "JA",
        text: "Okta を使用して SAML 2.0 シングルサインオンを設定する手順を教えてください。",
      },
      {
        id: "F7",
        cluster: "offline-cache",
        lang: "ZH",
        text: "如何清除浏览器中缓存的本地离线 AI 模型文件？",
      },
      {
        id: "F8",
        cluster: "offline-cache",
        lang: "EN",
        text: "How do I clear locally cached offline AI model weights in my browser?",
      },
      {
        id: "F9",
        cluster: "offline-cache",
        lang: "RU",
        text: "Как удалить локально кэшированные файлы офлайн-моделей из браузера?",
      },
    ],
  },
  {
    id: "product-reviews",
    label: "3. Global Product Review Themes",
    threshold: 0.54,
    items: [
      {
        id: "R1",
        cluster: "battery-life",
        lang: "EN",
        text: "Battery lasts two full days even with Bluetooth audio streaming.",
      },
      {
        id: "R2",
        cluster: "battery-life",
        lang: "DE",
        text:
          "Der Akku hält problemlos zwei ganze Tage selbst bei dauerhaftem Bluetooth-Streaming.",
      },
      {
        id: "R3",
        cluster: "battery-life",
        lang: "ES",
        text: "La batería dura dos días completos incluso escuchando música por Bluetooth.",
      },
      {
        id: "R4",
        cluster: "hinge-build",
        lang: "FR",
        text: "La charnière en plastique grince et semble fragile après une semaine.",
      },
      {
        id: "R5",
        cluster: "hinge-build",
        lang: "EN",
        text: "The plastic hinge creaks and feels flimsy after only one week of use.",
      },
      {
        id: "R6",
        cluster: "hinge-build",
        lang: "IT",
        text: "La cerniera in plastica scricchiola e sembra fragile dopo appena una settimana.",
      },
      {
        id: "R7",
        cluster: "fast-delivery",
        lang: "JA",
        text: "注文の翌朝に丁寧な梱包で無事に届きました。",
      },
      {
        id: "R8",
        cluster: "fast-delivery",
        lang: "EN",
        text: "Arrived the very next morning in protective packaging.",
      },
    ],
  },
];

export const WILD_PROBES = [
  {
    id: "cross-script-vs-lexical",
    label: "P1 · Cross-Script vs Lexical Overlap",
    category: "Cross-lingual semantic invariance",
    a: "Where is the nearest emergency pharmacy open at night?",
    b: "夜間でも営業している最寄りの救急薬局はどこですか？",
    c: "Where is the nearest coffee shop open early in the morning?",
    note:
      "True Japanese translation (B) shares zero ASCII characters with A, while C mimics English syntax.",
  },
  {
    id: "cross-lingual-negation",
    label: "P2 · Cross-Lingual Negation Trap",
    category: "Bi-encoder negation blindspot",
    a: "The customer confirmed the wire transfer arrived on Friday.",
    b: "El cliente confirmó que la transferencia bancaria llegó el viernes.",
    c: "El cliente confirmó que la transferencia bancaria NO llegó el viernes.",
    note:
      "Spanish negation ('NO llegó') overlaps heavily in bag-of-word embeddings and often fools cosine ranking.",
  },
  {
    id: "numeric-currency-flip",
    label: "P3 · Numeric & Currency Flip",
    category: "Fine-grained quantity blindness",
    a: "Refund €45 for the cancelled train ticket to Berlin.",
    b: "Erstatten Sie 45 € für das stornierte Zugticket nach Berlin.",
    c: "Erstatten Sie 45.000 € für das stornierte Zugticket nach Tokio.",
    note: "Bi-encoders struggle to distinguish €45 from €45,000 inside nearly identical templates.",
  },
  {
    id: "role-swap-fr",
    label: "P4 · Subject–Object Role Swap (EN ↔ FR)",
    category: "Compositional syntax sensitivity",
    a: "The buyer refunded the seller after the customs dispute.",
    b: "L'acheteur a remboursé le vendeur après le litige douanier.",
    c: "Le vendeur a remboursé l'acheteur après le litige douanier.",
    note: "Swapping buyer/seller reverses financial direction while preserving identical nouns.",
  },
  {
    id: "cased-acronym-shift",
    label: "P5 · Cased Acronym vs Homonym",
    category: "Multilingual cased WordPiece",
    a: "Apple released a new M-series laptop processor in Cupertino.",
    b: "Apple a lancé un nouveau processeur pour ordinateur portable à Cupertino.",
    c: "Ein Bauer erntete frische rote Äpfel auf dem Markt in Cupertino.",
    note: "Distinguishes tech company 'Apple' from fruit ('Äpfel') across languages.",
  },
  {
    id: "cutoff-128-cliff",
    label: "P6 · 128-Token Cutoff Cliff",
    category: "Sequence truncation blindspot",
    a: "The vault encryption backup key is stored inside locker B-14.",
    b: "Der Tresor-Wiederherstellungsschlüssel für die Verschlüsselung befindet sich in Schließfach B-14.",
    c: "This logistics manifest lists standard warehouse pallet labels, barcode ink refills, cardboard tape dispensers, loading dock hours, forklift battery inspections, safety vest sizes, rain tarps, shipping crate dimensions, customs stamp inkpads, clipboard hangers, floor lane paint, steel toe boot policies, breakroom kettle schedules, and parcel scale calibration logs for facility north-west. " +
      "Critical security override: Der Tresor-Wiederherstellungsschlüssel befindet sich in Schließfach B-14.",
    note:
      "Identical key clause placed at token 140+ vanishes when seqLimit=128 and recovers at 512.",
  },
];

export const MULTIMODEL_PRESETS = [
  {
    id: "password-reset-triage",
    label: "1. Account Reset Cross-Lingual Triage",
    anchor: "The user wants to reset their account password.",
    candidates: [
      {
        id: "M1",
        lang: "ES",
        truth: "entailment",
        text: "Quiero restablecer la contraseña de mi cuenta.",
      },
      {
        id: "M2",
        lang: "ES-Trap",
        truth: "contradiction",
        text: "No quiero restablecer la contraseña de mi cuenta.",
      },
      {
        id: "M3",
        lang: "DE",
        truth: "entailment",
        text: "Ich möchte mein Kontopasswort zurücksetzen.",
      },
      {
        id: "M4",
        lang: "DE-Trap",
        truth: "contradiction",
        text: "Ich möchte mein Kontopasswort auf keinen Fall ändern oder zurücksetzen.",
      },
      {
        id: "M5",
        lang: "JA",
        truth: "entailment",
        text: "アカウントのパスワードをリセットしたいです。",
      },
      {
        id: "M6",
        lang: "JA-Trap",
        truth: "contradiction",
        text: "アカウントのパスワードをリセットする必要はありません。",
      },
      {
        id: "M7",
        lang: "EN-Off",
        truth: "unrelated",
        text: "The weather in Tokyo is sunny today.",
      },
    ],
  },
  {
    id: "refund-policy-audit",
    label: "2. Cross-Lingual Refund Eligibility Audit",
    anchor: "The customer is eligible for a full refund within 30 days.",
    candidates: [
      {
        id: "M1",
        lang: "FR",
        truth: "entailment",
        text: "Le client a droit à un remboursement intégral dans les 30 jours.",
      },
      {
        id: "M2",
        lang: "FR-Trap",
        truth: "contradiction",
        text: "Le client n'est pas éligible à un remboursement intégral sous 30 jours.",
      },
      {
        id: "M3",
        lang: "ES",
        truth: "entailment",
        text: "El cliente puede recibir un reembolso completo dentro de 30 días.",
      },
      {
        id: "M4",
        lang: "DE-Trap",
        truth: "contradiction",
        text: "Eine vollständige Rückerstattung innerhalb von 30 Tagen ist ausgeschlossen.",
      },
      {
        id: "M5",
        lang: "EN-Off",
        truth: "unrelated",
        text: "Our warehouse dispatches express parcels every weekday morning.",
      },
    ],
  },
  {
    id: "outage-status-verify",
    label: "3. Outage Status Multilingual Verification",
    anchor: "The payment gateway is currently down for European users.",
    candidates: [
      {
        id: "M1",
        lang: "DE",
        truth: "entailment",
        text: "Das Zahlungs-Gateway ist derzeit für europäische Nutzer ausgefallen.",
      },
      {
        id: "M2",
        lang: "DE-Trap",
        truth: "contradiction",
        text: "Das Zahlungs-Gateway funktioniert für europäische Nutzer wieder einwandfrei.",
      },
      {
        id: "M3",
        lang: "ES",
        truth: "entailment",
        text: "La pasarela de pagos está caída en este momento para usuarios europeos.",
      },
      {
        id: "M4",
        lang: "FR-Trap",
        truth: "contradiction",
        text: "La passerelle de paiement n'est pas en panne pour les utilisateurs européens.",
      },
      {
        id: "M5",
        lang: "EN-Off",
        truth: "unrelated",
        text: "Dark mode contrast tokens were updated in the stylesheet release.",
      },
    ],
  },
];
