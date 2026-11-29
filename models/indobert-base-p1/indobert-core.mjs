// Pure, side-effect-free domain logic for indobenchmark/indobert-base-p1
// (Xenova/indobert-base-p1, MIT, ~124.5M params, 12-layer BertModel encoder trained on Indo4B,
// 30,521 uncased Indonesian WordPiece tokens inside vocab.txt/tokenizer.json; config.vocab_size=50000).
//
// Verified Live on Hugging Face (?blobs=true):
//   onnx/model_quantized.onnx : 125,042,382 B (125.04 MB)
//   tokenizer.json            :     709,027 B (0.71 MB)
//   config.json               :       1,072 B
//   tokenizer_config.json     :         394 B
//   special_tokens_map.json   :         125 B
//   First-visit download      : 125,753,000 B (125.75 MB decimal)
//   config.json               : architectures=["BertModel"], model_type="bert", hidden_size=768,
//                               num_hidden_layers=12, num_attention_heads=12, intermediate_size=3072,
//                               max_position_embeddings=512, vocab_size=50000
//   tokenizer_config.json     : do_lower_case=true, [PAD]=0, [UNK]=1, [CLS]=2, [SEP]=3, [MASK]=4
//   Empirical Chrome check    : pipeline("feature-extraction", ...) outputs [N, 768] vectors;
//                               bare BertModel encoder has NO masked-LM head (never wire fill-mask).
//
// Stage 2 Multi-Model Verifier (reusing ../mbert-language-detection/worker.js):
//   onnx-community/language_detection-ONNX (MIT, q8 WASM, 201 FLORES-200 languages:
//   onnx/model_quantized.onnx = 24,714,523 B + tokenizer.json = 1,109,464 B + configs = 11,323 B
//   = 25,835,310 B = 25.84 MB; combined first-visit = 151.59 MB).

export const UPSTREAM_MODEL = "indobenchmark/indobert-base-p1";
export const ONNX_REPO = "Xenova/indobert-base-p1";
export const ONNX_FILE = "onnx/model_quantized.onnx";
export const WASM_BYTES = 125_042_382;
export const TOKENIZER_BYTES = 709_027;
export const CONFIG_BYTES = 1_072 + 394 + 125; // 1,591 B
export const WASM_TOTAL_BYTES = WASM_BYTES + TOKENIZER_BYTES + CONFIG_BYTES; // 125,753,000 B
export const WASM_SIZE_MB = 125.75;
export const WASM_DTYPE = "q8";
export const TASK = "feature-extraction";
export const HF_PIPELINE_TAG = "feature-extraction";
export const LICENSE = "mit";
export const LICENSE_SPDX = "MIT";
export const ARCHITECTURE =
  "BertModel (12 layers, 12 heads, 768 hidden, 3,072 FFN, 30,521 uncased Indonesian WordPiece)";
export const PARAM_COUNT_M = 124.5;
export const EMBEDDING_DIM = 768;
export const NUM_HIDDEN_LAYERS = 12;
export const NUM_ATTENTION_HEADS = 12;
export const INTERMEDIATE_SIZE = 3072;
export const CONFIG_VOCAB_SIZE = 50000;
export const TOKENIZER_VOCAB_SIZE = 30521;
export const MAX_POSITION_EMBEDDINGS = 512;
export const SHORT_SEQ_LIMIT = 128;
export const POOLING = "mean";
export const DO_LOWER_CASE = true;
export const HAS_MLM_HEAD = false;
export const PAD_TOKEN_ID = 0;
export const UNK_TOKEN_ID = 1;
export const CLS_TOKEN_ID = 2;
export const SEP_TOKEN_ID = 3;
export const MASK_TOKEN_ID = 4;
export const TRAINING_CORPUS =
  "Indo4B (23.43 GB Indonesian text: news, Wikipedia, social media, web)";

// Stage 2 FLORES-200 Nusantara Language Guard (reusing ../mbert-language-detection/worker.js)
export const STAGE2_UPSTREAM = "alexneakameni/language_detection";
export const STAGE2_REPO = "onnx-community/language_detection-ONNX";
export const STAGE2_ONNX_BYTES = 24_714_523;
export const STAGE2_FIRST_VISIT_BYTES = 25_835_310;
export const STAGE2_SIZE_MB = 25.84;
export const STAGE2_DTYPE = "q8";
export const STAGE2_LICENSE = "MIT";
export const STAGE2_NUM_LABELS = 201;
export const COMBINED_WEIGHTS_MB = 149.76; // 125.04 MB + 24.71 MB
export const COMBINED_FIRST_VISIT_MB = 151.59; // 125.75 MB + 25.84 MB

export const FLORES_DISPLAY_NAMES = Object.freeze({
  ind_Latn: "Indonesian (ind_Latn)",
  jav_Latn: "Javanese (jav_Latn)",
  sun_Latn: "Sundanese (sun_Latn)",
  zsm_Latn: "Standard Malay (zsm_Latn)",
  ban_Latn: "Balinese (ban_Latn)",
  min_Latn: "Minangkabau (min_Latn)",
  bjn_Latn: "Banjar (bjn_Latn)",
  eng_Latn: "English (eng_Latn)",
  nld_Latn: "Dutch (nld_Latn)",
  jpn_Jpan: "Japanese (jpn_Jpan)",
  arb_Arab: "Arabic (arb_Arab)",
});

export const NUSANTARA_LANG_CODES = new Set([
  "ind_Latn",
  "jav_Latn",
  "sun_Latn",
  "zsm_Latn",
  "ban_Latn",
  "min_Latn",
  "bjn_Latn",
  "ace_Latn",
  "bug_Latn",
]);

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

/** Lightweight metadata tagger for Indonesian register/dialect display labels (never model output). */
export function detectIndonesianRegister(text) {
  const s = String(text ?? "").toLowerCase();
  if (/\b(matur nuwun|sampun|dugi|kanthi|slamet|piye|ora popo|monggo|sanget|kula)\b/.test(s)) {
    return "Jawa";
  }
  if (/\b(hatur nuhun|pisan|akang|tos|dugi|bumi|kumaha|damang|teu nanaon|abdi)\b/.test(s)) {
    return "Sunda";
  }
  if (/\b(gak|nggak|bgt|otw|gue|nih|sih|dong|banget|mager|bucin|gercep|kuy)\b/.test(s)) {
    return "Gaul";
  }
  if (
    /\b(the|password|account|refund|shipping|expired|please|where|cannot)\b/.test(s) &&
    !/\b(yang|dan|tidak|sudah|belum|untuk|dengan|akun|pembayaran)\b/.test(s)
  ) {
    return "EN";
  }
  if (/\b(sila|anda|rasmi|aduan|kemukakan|akaun|penghantaran|kerana)\b/.test(s)) {
    return "MS";
  }
  return "ID";
}

/**
 * Analyze Indonesian WordPiece fertility and morphological affixes (me-/di-/ber-/ter-/ke-...-an/-kan/-i)
 * from real tokenizer subword pieces emitted by Xenova/indobert-base-p1.
 */
export function analyzeWordPieceFertility(text, samplePieces = []) {
  const words = String(text ?? "")
    .trim()
    .split(/\s+/)
    .filter(Boolean);
  const contentPieces = (samplePieces || []).filter(
    (p) => p && p.id !== CLS_TOKEN_ID && p.id !== SEP_TOKEN_ID && p.id !== PAD_TOKEN_ID,
  );
  const continuationCount = contentPieces.filter((p) => String(p.piece || "").startsWith("##"))
    .length;
  const unkCount = contentPieces.filter((p) => p.id === UNK_TOKEN_ID).length;
  const wordCount = Math.max(1, words.length);
  const fertility = contentPieces.length / wordCount;

  const affixTags = [];
  const lower = String(text ?? "").toLowerCase();
  if (/\b(me|mem|men|meng|meny)[a-z]{3,}/.test(lower)) affixTags.push("meN-");
  if (/\bdi[a-z]{3,}/.test(lower)) affixTags.push("di-");
  if (/\b(ber|bel)[a-z]{3,}/.test(lower)) affixTags.push("ber-");
  if (/\bter[a-z]{3,}/.test(lower)) affixTags.push("ter-");
  if (/\bke[a-z]+an\b/.test(lower)) affixTags.push("ke-..-an");
  if (/\b[a-z]{3,}kan\b/.test(lower)) affixTags.push("-kan");

  return {
    wordCount: words.length,
    pieceCount: contentPieces.length,
    continuationCount,
    unkCount,
    fertility,
    affixTags,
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

/**
 * Indonesian semantic clustering & deduplication over pairwise cosine similarity.
 * Supports "greedy" representative clustering and "components" connected-component linkage.
 */
export function clusterIndonesianSentences(
  items,
  vectors,
  threshold = 0.64,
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

  const registers = [
    ...new Set(members.map((m) => m.item?.lang || detectIndonesianRegister(m.item?.text))),
  ];

  return {
    clusterId,
    canonicalIdx: medoidIdx,
    canonicalItem: items[medoidIdx],
    size: memberIndices.length,
    duplicateCount: memberIndices.length - 1,
    meanIntraCosine: intraPairs > 0 ? intraSum / intraPairs : 1,
    registers,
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
export function computeRetrievalStats(rankedEntries, k = 5) {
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

/** Fit 2D PCA via centered power iteration for Indonesian semantic constellation plotting. */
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

// ── Stage 2 FLORES-200 Nusantara Scope Guard (onnx-community/language_detection-ONNX) ──

/**
 * Reconcile Stage 1 Xenova/indobert-base-p1 cosine retrieval with Stage 2
 * onnx-community/language_detection-ONNX (201 FLORES-200 labels) so a downstream
 * Indonesian retriever detects regional Nusantara dialects (jav_Latn, sun_Latn, zsm_Latn),
 * slang/code-switching uncertainty, or out-of-scope English/foreign candidates.
 */
export function reconcileIndoBertWithLanguageId(cosine, scores = []) {
  const cos = Number.isFinite(Number(cosine)) ? Number(cosine) : 0;
  const sorted = (Array.isArray(scores) ? scores : [])
    .map((s) => ({
      label: String(s?.label ?? ""),
      score: Number(s?.score ?? 0),
    }))
    .sort((a, b) => b.score - a.score);

  const top = sorted[0] || { label: "unknown", score: 0 };
  const second = sorted[1] || { label: "unknown", score: 0 };
  const indEntry = sorted.find((s) => s.label === "ind_Latn");
  const indProb = indEntry ? indEntry.score : 0;

  let nusantaraSum = 0;
  for (const s of sorted) {
    if (NUSANTARA_LANG_CODES.has(s.label)) nusantaraSum += s.score;
  }

  const nanCount = countNonFinite(
    [cos, top.score, second.score, indProb, nusantaraSum],
    sorted.slice(0, 5).map((s) => s.score),
  );

  let scopeVerdict = "OUT-OF-SCOPE LANGUAGE";
  let routingAction = "Route to Multilingual Fallback";
  let tone = "bad";

  if (top.label === "ind_Latn" && top.score >= 0.55) {
    if (cos >= 0.5) {
      scopeVerdict = "STANDARD INDONESIAN MATCH";
      routingAction = "Accept in IndoBERT Index";
      tone = "good";
    } else {
      scopeVerdict = "INDONESIAN · LOW SIMILARITY";
      routingAction = "Keep in Domain · Low Relevance";
      tone = "warn";
    }
  } else if (
    (top.label === "jav_Latn" || top.label === "sun_Latn" || top.label === "ban_Latn" ||
      top.label === "min_Latn" || top.label === "bjn_Latn" || top.label === "zsm_Latn") &&
    top.score >= 0.55
  ) {
    scopeVerdict = `REGIONAL / MALAY (${top.label})`;
    routingAction = "Flag Regional Dialect / Normalization";
    tone = "warn";
  } else if (nusantaraSum >= 0.45 && top.score < 0.55) {
    scopeVerdict = "CODE-SWITCH / BAHASA GAUL";
    routingAction = "Normalize Slang or Dual-Index";
    tone = "warn";
  } else if (!NUSANTARA_LANG_CODES.has(top.label) && top.score >= 0.55) {
    scopeVerdict = `NON-INDONESIAN (${top.label})`;
    routingAction = "Bypass IndoBERT · Route Elsewhere";
    tone = "bad";
  }

  const combinedScore = Math.max(
    0,
    Math.min(1, cos * 0.65 + indProb * 0.25 + nusantaraSum * 0.1),
  );

  return {
    cosine: cos,
    topLabel: top.label,
    topName: FLORES_DISPLAY_NAMES[top.label] || top.label,
    topProb: top.score,
    secondLabel: second.label,
    secondProb: second.score,
    indProb,
    nusantaraSum,
    scopeVerdict,
    routingAction,
    tone,
    combinedScore,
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
        out.push({ id: `D${idx + 1}`, cluster: "", lang: detectIndonesianRegister(text), text });
      } else if (entry && typeof entry === "object") {
        const text = String(entry.text ?? entry.sentence ?? entry.query ?? "").trim();
        if (text) {
          out.push({
            id: String(entry.id || `D${idx + 1}`),
            cluster: String(entry.cluster ?? entry.group ?? entry.intent ?? "").trim(),
            lang: String(entry.lang || detectIndonesianRegister(text)),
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
        : detectIndonesianRegister(text);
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
          lang: detectIndonesianRegister(text),
          text,
        });
      } else {
        out.push({
          id: `D${out.length + 1}`,
          cluster: "",
          lang: detectIndonesianRegister(cleaned),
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

// ── Curated Indonesian Presets Across All 5 Routes ───────────────────────────

export const OVERVIEW_PRESETS = [
  {
    id: "fintech-qris",
    label: "1. Perbankan & QRIS Digital (ID)",
    query: "Pembayaran tagihan listrik gagal karena saldo rekening tidak mencukupi.",
    candidates: [
      {
        id: "S1",
        lang: "ID",
        text: "Transaksi bayar tagihan listrik ditolak akibat saldo tidak cukup.",
        paraphrase: true,
        role: "Parafrase formal",
      },
      {
        id: "S2",
        lang: "ID",
        text: "Pembayaran PLN via QRIS tidak berhasil sebab dana di rekening kurang.",
        paraphrase: true,
        role: "Parafrase kanal QRIS",
      },
      {
        id: "S3",
        lang: "Gaul",
        text: "Mau bayar listrik eh gagal terus gara-gara saldo kurang nih.",
        paraphrase: true,
        role: "Bahasa gaul senada",
      },
      {
        id: "S4",
        lang: "ID-D",
        text: "Jadwal keberangkatan kereta api jarak jauh dari Stasiun Gambir mengalami penundaan.",
        paraphrase: false,
        role: "Distraktor transportasi",
      },
      {
        id: "S5",
        lang: "ID-D",
        text: "Resep rendang daging sapi khas Minangkabau menggunakan santan kelapa kental.",
        paraphrase: false,
        role: "Distraktor kuliner",
      },
      {
        id: "S6",
        lang: "ID-D",
        text: "Prakiraan cuaca wilayah Jakarta Selatan cerah berawan pada pagi hari.",
        paraphrase: false,
        role: "Distraktor cuaca",
      },
    ],
  },
  {
    id: "akun-keamanan",
    label: "2. Akses Akun & Kata Sandi",
    query: "Bagaimana cara mengatur ulang kata sandi akun yang terlupa?",
    candidates: [
      {
        id: "A1",
        lang: "ID",
        text: "Langkah reset password akun apabila pengguna lupa kata sandi masuk.",
        paraphrase: true,
        role: "Parafrase bantuan akun",
      },
      {
        id: "A2",
        lang: "Gaul",
        text: "Gak bisa login nih, lupa password akun gue cara gantinya gimana?",
        paraphrase: true,
        role: "Bahasa gaul login",
      },
      {
        id: "A3",
        lang: "ID",
        text: "Panduan pemulihan akses akun dan penggantian kata sandi baru.",
        paraphrase: true,
        role: "Parafrase pemulihan",
      },
      {
        id: "A4",
        lang: "ID-D",
        text: "Promo gratis ongkos kirim berlaku untuk transaksi minimum lima puluh ribu rupiah.",
        paraphrase: false,
        role: "Distraktor promo belanja",
      },
      {
        id: "A5",
        lang: "ID-D",
        text: "Tarif tol Jakarta–Bandung disesuaikan mulai awal bulan depan.",
        paraphrase: false,
        role: "Distraktor jalan tol",
      },
    ],
  },
  {
    id: "layanan-publik",
    label: "3. Transportasi & Layanan Publik",
    query: "Rute kereta api komuter dari Bogor menuju Stasiun Manggarai pagi ini.",
    candidates: [
      {
        id: "T1",
        lang: "ID",
        text: "Jadwal perjalanan KRL Commuter Line lintas Bogor–Manggarai pada jam sibuk pagi.",
        paraphrase: true,
        role: "Parafrase KRL",
      },
      {
        id: "T2",
        lang: "ID",
        text: "Informasi transit kereta komuter dari Stasiun Bogor ke Manggarai.",
        paraphrase: true,
        role: "Parafrase transit",
      },
      {
        id: "T3",
        lang: "ID-D",
        text: "Cara mendaftar kepesertaan BPJS Kesehatan secara daring melalui aplikasi.",
        paraphrase: false,
        role: "Distraktor kesehatan",
      },
      {
        id: "T4",
        lang: "ID-D",
        text: "Harga beras medium di pasar induk terpantau stabil sepanjang pekan ini.",
        paraphrase: false,
        role: "Distraktor pangan",
      },
    ],
  },
  {
    id: "nusantara-register",
    label: "4. Formal vs Gaul vs Jawa/Sunda",
    query: "Terima kasih banyak, paket pesanan saya sudah sampai dengan selamat.",
    candidates: [
      {
        id: "N1",
        lang: "ID",
        text: "Paket belanja sudah tiba di alamat tujuan dalam kondisi baik.",
        paraphrase: true,
        role: "Bahasa Indonesia baku",
      },
      {
        id: "N2",
        lang: "Gaul",
        text: "Makasih banget min, paketnya udah nyampe rumah dengan aman!",
        paraphrase: true,
        role: "Bahasa gaul",
      },
      {
        id: "N3",
        lang: "Jawa",
        text: "Matur nuwun sanget, barangipun sampun dugi kanthi slamet.",
        paraphrase: true,
        role: "Bahasa Jawa",
      },
      {
        id: "N4",
        lang: "Sunda",
        text: "Hatur nuhun pisan akang, barangna tos dugi ka bumi.",
        paraphrase: true,
        role: "Bahasa Sunda",
      },
      {
        id: "N5",
        lang: "ID-D",
        text: "Rapat koordinasi anggaran daerah ditunda hingga hari Senin mendatang.",
        paraphrase: false,
        role: "Distraktor birokrasi",
      },
    ],
  },
];

export const BASICS_PRESETS = [
  {
    id: "mean-vs-cls",
    label: "1. Mean vs [CLS] Pooling (Anisotropy Check)",
    query: "Pembayaran tagihan listrik gagal karena saldo tidak mencukupi.",
    candidates: [
      {
        id: "L1",
        paraphrase: true,
        text: "Transaksi bayar listrik ditolak akibat saldo rekening kurang.",
      },
      {
        id: "L2",
        paraphrase: true,
        text: "Pembayaran tagihan PLN tidak berhasil sebab dana rekening tidak cukup.",
      },
      {
        id: "L3",
        paraphrase: false,
        text: "Jadwal keberangkatan kereta api jarak jauh mengalami penundaan.",
      },
      {
        id: "L4",
        paraphrase: false,
        text: "Resep masakan rendang Padang menggunakan santan dan rempah pilihan.",
      },
    ],
  },
  {
    id: "indonesian-affixes",
    label: "2. Morfologi Imbuhan (me-/di-/ber-/ke-..-an)",
    query: "Perusahaan wajib mempertanggungjawabkan keberlanjutan lingkungan di sekitar pabrik.",
    candidates: [
      {
        id: "L1",
        paraphrase: true,
        text: "Pengelola pabrik harus mengimplementasikan program pelestarian alam berkelanjutan.",
      },
      {
        id: "L2",
        paraphrase: true,
        text: "Isu tanggung jawab ekologis dan keberlanjutan industri terus diperbincangkan.",
      },
      {
        id: "L3",
        paraphrase: false,
        text: "Pertandingan sepak bola antar pelajar digelar meriah di stadion kota.",
      },
      {
        id: "L4",
        paraphrase: false,
        text: "Ketidakadilan distribusi beras subsidi memicu protes warga di pasar.",
      },
    ],
  },
  {
    id: "seq-cutoff-512",
    label: "3. Batas 128 Token vs 512 Token (Dokumen Kebijakan)",
    query: "Di mana kunci cadangan enkripsi sistem disimpan secara luring?",
    candidates: [
      {
        id: "L1",
        paraphrase: true,
        text: "Kunci pemulihan enkripsi tersimpan di dalam brankas luring ruang arsip.",
      },
      {
        id: "L2",
        paraphrase: true,
        text:
          "Dokumen panduan operasional kantor ini mencakup aturan jam kerja harian, penggunaan ruang rapat bersama, pembaruan kartu akses karyawan, tata tertib parkir kendaraan roda dua dan empat, prosedur pengajuan cuti tahunan, jadwal pemeliharaan mesin pencetak, standar kebersihan pantri, ketentuan pengiriman surat pos, pengelolaan limbah kertas, tata cara peminjaman proyektor, pedoman pakaian kerja rapi, jadwal piket kebersihan mingguan, prosedur izin lembur divisi, mekanisme penggantian biaya perjalanan dinas, ketentuan penyimpanan alat tulis kantor, tata cara pelaporan kerusakan pendingin ruangan, jadwal pemeriksaan alat pemadam kebakaran bulanan, pedoman penerimaan tamu eksternal di meja resepsionis, alur peminjaman kendaraan operasional perusahaan, aturan penggunaan jaringan nirkabel tamu, prosedur pencatatan inventaris gudang arsip, tata tertib penggunaan lift barang, serta daftar kontak darurat gedung cabang Jakarta, Bandung, dan Surabaya. " +
          "Catatan keamanan penting: Kunci cadangan enkripsi basis data disimpan di dalam lemari besi luring ruang server.",
      },
      {
        id: "L3",
        paraphrase: false,
        text:
          "Panduan kantor membahas jam kerja, kartu akses, cuti tahunan, dan tata tertib pantri.",
      },
      {
        id: "L4",
        paraphrase: false,
        text: "Jadwal pemeliharaan mesin pencetak dilakukan setiap hari Jumat sore.",
      },
    ],
  },
];

export const PRACTICAL_PRESETS = [
  {
    id: "id-support-queue",
    label: "1. Antrean Tiket Layanan Pelanggan (12 Tiket · 4 Topik)",
    threshold: 0.68,
    items: [
      {
        id: "T1",
        cluster: "reset-akun",
        lang: "ID",
        text: "Saya tidak bisa masuk akun karena tautan reset kata sandi belum diterima.",
      },
      {
        id: "T2",
        cluster: "reset-akun",
        lang: "ID",
        text: "Lupa password akun sehingga gagal login di aplikasi seluler.",
      },
      {
        id: "T3",
        cluster: "reset-akun",
        lang: "Gaul",
        text: "Gak bisa login nih, email reset password gak masuk-masuk ke inbox gue.",
      },
      {
        id: "T4",
        cluster: "gagal-qris",
        lang: "ID",
        text: "Saldo terpotong dua kali saat melakukan pembayaran QRIS di kasir.",
      },
      {
        id: "T5",
        cluster: "gagal-qris",
        lang: "ID",
        text: "Transaksi QRIS terdebit ganda dan butuh pengembalian dana segera.",
      },
      {
        id: "T6",
        cluster: "gagal-qris",
        lang: "ID",
        text: "Pembayaran kode QR gagal tetapi saldo dompet digital sudah berkurang.",
      },
      {
        id: "T7",
        cluster: "kurir-terlambat",
        lang: "ID",
        text: "Paket kiriman tertahan di gudang sortir selama lima hari tanpa pembaruan.",
      },
      {
        id: "T8",
        cluster: "kurir-terlambat",
        lang: "ID",
        text: "Status resi pengiriman tidak bergerak sejak pekan lalu di pusat transit.",
      },
      {
        id: "T9",
        cluster: "kurir-terlambat",
        lang: "Gaul",
        text: "Paket gue nyangkut di gudang kurir udah lima hari gak gerak-gerak.",
      },
      {
        id: "T10",
        cluster: "klaim-asuransi",
        lang: "ID",
        text: "Bagaimana syarat pengajuan klaim rawat inap asuransi kesehatan?",
      },
      {
        id: "T11",
        cluster: "klaim-asuransi",
        lang: "ID",
        text: "Dokumen apa saja yang diperlukan untuk klaim penggantian biaya rumah sakit?",
      },
      {
        id: "T12",
        cluster: "klaim-asuransi",
        lang: "ID",
        text: "Prosedur pencairan manfaat rawat inap bagi peserta asuransi kesehatan.",
      },
    ],
  },
  {
    id: "ecommerce-faq",
    label: "2. FAQ Marketplace & Retur Barang (9 Item · 3 Topik)",
    threshold: 0.68,
    items: [
      {
        id: "F1",
        cluster: "retur-barang",
        lang: "ID",
        text: "Bagaimana cara mengajukan pengembalian barang rusak kepada penjual?",
      },
      {
        id: "F2",
        cluster: "retur-barang",
        lang: "ID",
        text: "Prosedur retur produk cacat dan pengembalian dana pembeli.",
      },
      {
        id: "F3",
        cluster: "retur-barang",
        lang: "Gaul",
        text: "Barang nyampe dalam keadaan pecah, cara komplain dan refund gimana ya?",
      },
      {
        id: "F4",
        cluster: "ubah-alamat",
        lang: "ID",
        text: "Apakah alamat pengiriman pesanan bisa diubah setelah pembayaran lunas?",
      },
      {
        id: "F5",
        cluster: "ubah-alamat",
        lang: "ID",
        text: "Mengganti tujuan pengiriman paket ketika pesanan sudah dibayar.",
      },
      {
        id: "F6",
        cluster: "ubah-alamat",
        lang: "ID",
        text: "Syarat revisi alamat penerima sebelum kurir menjemput barang.",
      },
      {
        id: "F7",
        cluster: "voucher-ongkir",
        lang: "ID",
        text: "Mengapa kupon gratis ongkos kirim tidak bisa dipakai saat checkout?",
      },
      {
        id: "F8",
        cluster: "voucher-ongkir",
        lang: "ID",
        text: "Ketentuan minimum belanja untuk menggunakan voucher bebas ongkir.",
      },
      {
        id: "F9",
        cluster: "voucher-ongkir",
        lang: "Gaul",
        text: "Voucher gratis ongkir gue gak muncul pas mau bayar pesanan.",
      },
    ],
  },
  {
    id: "public-policy",
    label: "3. Klaster Berita & Kebijakan Publik (8 Item · 3 Topik)",
    threshold: 0.66,
    items: [
      {
        id: "P1",
        cluster: "suku-bunga",
        lang: "ID",
        text: "Bank Indonesia mempertahankan suku bunga acuan untuk menjaga stabilitas rupiah.",
      },
      {
        id: "P2",
        cluster: "suku-bunga",
        lang: "ID",
        text: "Rapat dewan gubernur BI memutuskan menahan BI Rate di tengah tekanan inflasi.",
      },
      {
        id: "P3",
        cluster: "suku-bunga",
        lang: "ID",
        text: "Kebijakan moneter bank sentral difokuskan pada pengendalian nilai tukar rupiah.",
      },
      {
        id: "P4",
        cluster: "energi-surya",
        lang: "ID",
        text:
          "Pembangunan pembangkit listrik tenaga surya terapung dipercepat untuk transisi energi.",
      },
      {
        id: "P5",
        cluster: "energi-surya",
        lang: "ID",
        text: "Kapasitas panel surya nasional ditingkatkan guna mengurangi emisi karbon.",
      },
      {
        id: "P6",
        cluster: "energi-surya",
        lang: "ID",
        text: "Investasi energi baru terbarukan berbasis surya tumbuh di kawasan industri.",
      },
      {
        id: "P7",
        cluster: "kereta-cepat",
        lang: "ID",
        text: "Jumlah penumpang kereta cepat Jakarta–Bandung meningkat tajam saat akhir pekan.",
      },
      {
        id: "P8",
        cluster: "kereta-cepat",
        lang: "ID",
        text: "Okupansi layanan kereta cepat rute Halim–Padalarang melonjak pada musim liburan.",
      },
    ],
  },
];

export const WILD_PROBES = [
  {
    id: "gaul-vs-baku",
    label: "P1 · Bahasa Gaul vs Bahasa Baku",
    category: "Indo4B slang alignment",
    a: "Gak bisa login nih, lupa password akun gue.",
    b: "Tidak dapat masuk ke akun karena kata sandi terlupa.",
    c: "Promo diskon belanja akhir tahun berlaku hingga akhir bulan.",
    note:
      "Indo4B trained IndoBERT on social media and formal news, linking slang ('gak', 'gue', 'nih') to formal prose.",
  },
  {
    id: "negation-trap-id",
    label: "P2 · Jebakan Negasi (sudah vs belum)",
    category: "Encoder negation blindspot",
    a: "Pengiriman paket sudah sampai di alamat tujuan dengan selamat.",
    b: "Paket kiriman telah tiba di rumah penerima dalam kondisi baik.",
    c: "Pengiriman paket belum sampai di alamat tujuan hingga saat ini.",
    note:
      "Bare BertModel mean pooling shares nearly identical tokens with 'belum sampai' (measured ~0.88 cosine!), creating a classic negation trap.",
  },
  {
    id: "javanese-code-switch",
    label: "P3 · Alih Kode Bahasa Jawa",
    category: "Nusantara regional shift",
    a: "Terima kasih banyak, barangnya sudah tiba dengan aman.",
    b: "Matur nuwun sanget, barangipun sampun dugi kanthi slamet.",
    c: "Cuaca Surabaya hari ini diperkirakan cerah berawan hingga sore.",
    note:
      "Tests how an Indonesian-only Indo4B encoder separates Javanese krama ('matur nuwun', 'sampun dugi') from unrelated Indonesian.",
  },
  {
    id: "sundanese-code-switch",
    label: "P4 · Alih Kode Bahasa Sunda",
    category: "Nusantara regional shift",
    a: "Terima kasih banyak akang, paketnya sudah sampai di rumah.",
    b: "Hatur nuhun pisan akang, barangna tos dugi ka bumi.",
    c: "Jadwal keberangkatan kereta api Argo Parahyangan pukul tujuh pagi.",
    note:
      "Tests Sundanese lexical overlap ('hatur nuhun', 'dugi ka bumi') against unrelated Indonesian sentences.",
  },
  {
    id: "voice-role-swap",
    label: "P5 · Pembalikan Peran (me- vs di-)",
    category: "Active/passive role sensitivity",
    a: "Pembeli mengembalikan barang kepada penjual setelah sengketa pengiriman.",
    b: "Penjual menerima barang retur dari pembeli usai sengketa pengiriman.",
    c: "Penjual mengembalikan barang kepada pembeli setelah sengketa pengiriman.",
    note:
      "Bag-of-subwords cosine often rates swapped subject-object sentences almost identically despite opposite direction.",
  },
  {
    id: "cutoff-128-cliff",
    label: "P6 · Tebing Potongan 128 Token",
    category: "Sequence truncation blindspot",
    a: "Kunci cadangan enkripsi tersimpan di dalam lemari besi ruang arsip.",
    b: "Kunci pemulihan enkripsi luring berada pada brankas ruang arsip.",
    c: "Manual operasional gedung ini merangkum jadwal pembersihan lantai, aturan parkir motor, tata cara peminjaman ruang rapat, jadwal servis pendingin ruangan, prosedur tamu luar, standar seragam resepsionis, pengelolaan sampah daur ulang, daftar perlengkapan alat tulis kantor, aturan penggunaan pantri lantai tiga, ketentuan penerimaan paket kurir di pos keamanan, alur pengajuan kartu identitas pengunjung, pedoman keselamatan kerja gudang, jadwal uji coba generator cadangan mingguan, tata tertib penggunaan ruang laktasi dan musala kantor, prosedur pemesanan ruang konferensi lintas divisi, mekanisme pelaporan gangguan jaringan internal, serta jadwal inspeksi alat pemadam api ringan setiap bulan di seluruh lantai gedung utama. " +
      "Instruksi rahasia: Kunci cadangan enkripsi disimpan di dalam lemari besi ruang arsip.",
    note:
      "Key clause placed beyond token 128 disappears under a 128-token cutoff and recovers when seqLimit=512.",
  },
];

export const MULTIMODEL_PRESETS = [
  {
    id: "nusantara-support-triage",
    label: "1. Nusantara Support Triage (ID · Gaul · Jawa · Sunda · EN)",
    anchor: "Terima kasih, paket pesanan sudah tiba dengan selamat.",
    candidates: [
      {
        id: "M1",
        expectedLang: "ind_Latn",
        truth: "Indonesian",
        text: "Paket belanja saya sudah sampai di alamat tujuan dengan aman.",
      },
      {
        id: "M2",
        expectedLang: "ind_Latn / Gaul",
        truth: "Bahasa Gaul",
        text: "Makasih banget min, paketnya udah nyampe rumah nih!",
      },
      {
        id: "M3",
        expectedLang: "jav_Latn",
        truth: "Javanese",
        text: "Matur nuwun sanget, barangipun sampun dugi kanthi slamet.",
      },
      {
        id: "M4",
        expectedLang: "sun_Latn",
        truth: "Sundanese",
        text: "Hatur nuhun pisan akang, barangna tos dugi ka bumi.",
      },
      {
        id: "M5",
        expectedLang: "eng_Latn",
        truth: "English",
        text: "Thank you, my delivery parcel arrived safely at home today.",
      },
      {
        id: "M6",
        expectedLang: "ind_Latn",
        truth: "Off-topic ID",
        text: "Harga beras medium di pasar induk terpantau stabil sepanjang pekan ini.",
      },
    ],
  },
  {
    id: "id-vs-malay-english",
    label: "2. Indonesian vs Standard Malay (zsm_Latn) & English",
    anchor: "Pembayaran tagihan listrik gagal karena saldo tidak mencukupi.",
    candidates: [
      {
        id: "M1",
        expectedLang: "ind_Latn",
        truth: "Indonesian",
        text: "Transaksi pembayaran listrik ditolak sebab saldo rekening kurang.",
      },
      {
        id: "M2",
        expectedLang: "zsm_Latn / ind_Latn",
        truth: "Standard Malay",
        text: "Bayaran bil elektrik tidak berjaya kerana baki akaun tidak mencukupi.",
      },
      {
        id: "M3",
        expectedLang: "eng_Latn",
        truth: "English",
        text: "Electricity bill payment failed due to insufficient account balance.",
      },
      {
        id: "M4",
        expectedLang: "ind_Latn",
        truth: "Off-topic ID",
        text: "Jadwal kereta komuter rute Bogor menuju Jakarta Kota berjalan normal.",
      },
    ],
  },
  {
    id: "gaul-account-routing",
    label: "3. Account Login: Baku vs Bahasa Gaul vs English",
    anchor: "Tidak dapat masuk ke akun karena lupa kata sandi.",
    candidates: [
      {
        id: "M1",
        expectedLang: "ind_Latn",
        truth: "Indonesian",
        text: "Gagal login ke aplikasi akibat pengguna lupa password akun.",
      },
      {
        id: "M2",
        expectedLang: "Gaul (mixed)",
        truth: "Bahasa Gaul",
        text: "Gak bisa login nih, lupa password akun gue.",
      },
      {
        id: "M3",
        expectedLang: "eng_Latn",
        truth: "English",
        text: "My password reset link expired before I could open the email.",
      },
      {
        id: "M4",
        expectedLang: "ind_Latn",
        truth: "Off-topic ID",
        text: "Cuaca Bandung sore ini diperkirakan turun hujan berintensitas sedang.",
      },
    ],
  },
];
