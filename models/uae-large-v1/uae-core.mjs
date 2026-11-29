// Pure, side-effect-free domain logic for WhereIsAI/UAE-Large-V1
// (Xenova/UAE-Large-V1, MIT, 24-layer BertModel, 16 heads, 1024-d [CLS] pooling, AnglE embeddings).
//
// Verified Live on Hugging Face (?blobs=true & raw configs):
//   onnx/model_quantized.onnx : 336,983,164 B (336.98 MB)
//   tokenizer.json            :     711,396 B (0.71 MB)
//   tokenizer_config.json     :       1,242 B
//   config.json               :         720 B
//   special_tokens_map.json   :         695 B
//   First-visit download      : 337,697,217 B (337.70 MB decimal)
//   1_Pooling/config.json     : pooling_mode_cls_token = true, pooling_mode_mean_tokens = false,
//                               word_embedding_dimension = 1024, include_prompt = true
//   sentence_bert_config.json : max_seq_length = 512, do_lower_case = false
//   config.json               : model_type = "bert", num_hidden_layers = 24, num_attention_heads = 16,
//                               hidden_size = 1024, intermediate_size = 4096,
//                               max_position_embeddings = 512, vocab_size = 30522
//   tokenizer_config.json     : BertTokenizer, do_lower_case = true, [CLS]=101, [SEP]=102, [UNK]=100
//   Retrieval Prompt (Prompts.C): "Represent this sentence for searching relevant passages: "
//
// Stage 2 Multi-Model Reranker (reusing ../ms-marco-minilm-l12/worker.js):
//   Xenova/ms-marco-MiniLM-L-12-v2 (Apache-2.0, q8, onnx/model_quantized.onnx = 34,201,341 B = 34.20 MB,
//   total with tokenizer/config = 34,915,527 B = 34.92 MB; combined weights = 371.18 MB, first-visit = 372.62 MB).

export const UPSTREAM_MODEL = "WhereIsAI/UAE-Large-V1";
export const ONNX_REPO = "Xenova/UAE-Large-V1";
export const ONNX_FILE = "onnx/model_quantized.onnx";
export const WASM_BYTES = 336_983_164;
export const TOKENIZER_BYTES = 711_396;
export const CONFIG_BYTES = 1_242 + 720 + 695; // 2,657 B
export const WASM_TOTAL_BYTES = WASM_BYTES + TOKENIZER_BYTES + CONFIG_BYTES; // 337,697,217 B
export const WASM_SIZE_MB = 337.70;
export const WASM_DTYPE = "q8";
export const TASK = "feature-extraction";
export const HF_PIPELINE_TAG = "feature-extraction";
export const LICENSE = "mit";
export const LICENSE_SPDX = "MIT";
export const ARCHITECTURE =
  "BertModel (24 layers, 16 heads, 1024 hidden, 4,096 FFN, 30,522 WordPiece)";
export const NUM_LAYERS = 24;
export const NUM_HEADS = 16;
export const EMBEDDING_DIM = 1024;
export const INTERMEDIATE_SIZE = 4096;
export const VOCAB_SIZE = 30522;
export const MAX_POSITION_EMBEDDINGS = 512;
export const SENTENCE_TRANSFORMER_MAX_SEQ = 512;
export const POOLING = "cls";
export const DO_LOWER_CASE = true;
export const CLS_TOKEN_ID = 101;
export const SEP_TOKEN_ID = 102;
export const UNK_TOKEN_ID = 100;
export const PAD_TOKEN_ID = 0;
export const RETRIEVAL_QUERY_PREFIX = "Represent this sentence for searching relevant passages: ";

// Stage 2 Cross-Encoder Reranker constants (reusing ../ms-marco-minilm-l12/worker.js)
export const STAGE2_UPSTREAM = "cross-encoder/ms-marco-MiniLM-L-12-v2";
export const STAGE2_REPO = "Xenova/ms-marco-MiniLM-L-12-v2";
export const STAGE2_ONNX_BYTES = 34_201_341;
export const STAGE2_SIZE_MB = 34.20;
export const STAGE2_FIRST_VISIT_BYTES = 34_915_527;
export const STAGE2_FIRST_VISIT_MB = 34.92;
export const STAGE2_DTYPE = "q8";
export const STAGE2_LICENSE = "Apache-2.0";
export const COMBINED_WEIGHTS_MB = 371.18;
export const COMBINED_FIRST_VISIT_MB = 372.62;

/** Apply UAE-Large-V1 Prompts.C instruction prefix for asymmetric retrieval queries. */
export function formatRetrievalQuery(query, usePrefix = true) {
  const clean = String(query ?? "").trim();
  if (!clean || !usePrefix) return clean;
  if (clean.startsWith(RETRIEVAL_QUERY_PREFIX)) return clean;
  return `${RETRIEVAL_QUERY_PREFIX}${clean}`;
}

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

/** Euclidean (L2) distance between two vectors (for unit vectors equals sqrt(2*(1-cos))). */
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

/**
 * AnglE complex-pair phase difference intuition: splits an even-length vector into D/2 complex
 * pairs z_k = (x_{2k}, x_{2k+1}) and computes magnitude-weighted normalized phase alignment in [0, 1]
 * plus mean angular delta in degrees (mirrors AoE's complex-plane angle formulation).
 */
export function complexAngleMetrics(a, b) {
  const n = Math.min(a?.length || 0, b?.length || 0);
  const pairs = Math.floor(n / 2);
  if (pairs === 0) return { meanPhaseDeltaDeg: 90, complexCoherence: 0 };
  let weightedSin = 0;
  let weightedCos = 0;
  let totalWeight = 0;
  let deltaSum = 0;
  let activePairs = 0;
  for (let k = 0; k < pairs; k++) {
    const ar = Number(a[2 * k]) || 0;
    const ai = Number(a[2 * k + 1]) || 0;
    const br = Number(b[2 * k]) || 0;
    const bi = Number(b[2 * k + 1]) || 0;
    const ma = Math.hypot(ar, ai);
    const mb = Math.hypot(br, bi);
    const w = ma * mb;
    if (w <= 1e-12) continue;
    // Re(a * conj(b)) and Im(a * conj(b))
    const re = ar * br + ai * bi;
    const im = ai * br - ar * bi;
    const angleRad = Math.atan2(im, re);
    deltaSum += (Math.abs(angleRad) * 180) / Math.PI;
    weightedCos += re;
    weightedSin += im;
    totalWeight += w;
    activePairs += 1;
  }
  const meanPhaseDeltaDeg = activePairs > 0 ? deltaSum / activePairs : 90;
  const complexCoherence = totalWeight > 0 ? Math.hypot(weightedCos, weightedSin) / totalWeight : 0;
  return { meanPhaseDeltaDeg, complexCoherence };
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
  const histRange = Math.max(0.08, Math.abs(min), Math.abs(max));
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

/** Rank candidate items by cosine similarity to a reference vector, including Euclidean & angle metrics. */
export function rankByReference(refVec, candVecs, items) {
  const ranked = (items || []).map((item, idx) => {
    const vec = candVecs[idx] || [];
    const score = cosineSimilarity(refVec, vec);
    const l2Dist = euclideanDistance(refVec, vec);
    const angleDeg = angularDistanceDeg(score);
    const complex = complexAngleMetrics(refVec, vec);
    return {
      idx,
      item,
      score,
      l2Dist,
      angleDeg,
      meanPhaseDeltaDeg: complex.meanPhaseDeltaDeg,
      complexCoherence: complex.complexCoherence,
    };
  });
  ranked.sort((a, b) => b.score - a.score || a.idx - b.idx);
  return ranked.map((entry, pos) => ({ ...entry, rank: pos + 1 }));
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

/** Compute separation margin: mean(relevant cosines) - mean(distractor cosines). */
export function computeSeparationMargin(rankedEntries) {
  let relSum = 0;
  let relN = 0;
  let distSum = 0;
  let distN = 0;
  for (const r of rankedEntries || []) {
    if (r.item?.relevant) {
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

/** Mean Reciprocal Rank@K, Recall@1, and NDCG@K over ranked entries carrying `item.relevant`. */
export function computeRetrievalStats(rankedEntries, k = 5) {
  const slice = (rankedEntries || []).slice(0, k);
  let rr = 0;
  let hits = 0;
  let totalRel = 0;
  let dcg = 0;
  for (const r of rankedEntries || []) {
    if (r.item?.relevant) totalRel += 1;
  }
  for (let i = 0; i < slice.length; i++) {
    if (slice[i].item?.relevant) {
      if (rr === 0) rr = 1 / (i + 1);
      hits += 1;
      dcg += 1 / Math.log2(i + 2);
    }
  }
  let idcg = 0;
  const idealHits = Math.min(totalRel, slice.length);
  for (let i = 0; i < idealHits; i++) {
    idcg += 1 / Math.log2(i + 2);
  }
  const ndcgAtK = idcg > 0 ? dcg / idcg : 0;
  const top1Hit = Boolean(rankedEntries?.[0]?.item?.relevant);
  const precisionAtK = slice.length ? hits / slice.length : 0;
  const recallAtK = totalRel ? hits / totalRel : 0;
  return { rr, top1Hit, hits, totalRel, precisionAtK, recallAtK, ndcgAtK };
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

/** Estimate memory/disk footprint for storing N 1024-d vectors across precisions. */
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

// ── Stage 1 (UAE-Large-V1 24L Bi-Encoder) -> Stage 2 (MS MARCO MiniLM-L-12-v2 Cross-Encoder) ─

/**
 * Join Stage 1 (Xenova/UAE-Large-V1) shortlist candidates with Stage 2
 * (Xenova/ms-marco-MiniLM-L-12-v2) cross-encoder logits/probs, measuring rank shifts,
 * MRR@5 gain, Spearman rho, and latency ratio.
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

/** Parse .txt, .md, .csv, or .json uploads into normalized passage items `{ id, text, topic }`. */
export function parseUploadedPassages(filename, rawText) {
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
        items.push({ id: `DOC-${idx + 1}`, text: entry.trim(), topic: "" });
      } else if (entry && typeof entry === "object") {
        const val = String(
          entry.text ?? entry.passage ?? entry.sentence ?? entry.body ?? entry.content ?? "",
        ).trim();
        if (val) {
          items.push({
            id: String(entry.id || `DOC-${idx + 1}`),
            text: val,
            topic: String(entry.topic ?? entry.category ?? entry.cluster ?? entry.label ?? "")
              .trim(),
          });
        }
      }
    });
  } else if (ext === "csv") {
    const rows = parseRfc4180Csv(text);
    if (!rows.length) throw new Error(`CSV file "${name}" contains no non-empty rows.`);
    const headers = rows[0].map((h) => h.trim().toLowerCase());
    const textIdx = headers.findIndex((h) =>
      /^(text|passage|sentence|query|document|body|content)$/.test(h)
    );
    const topicIdx = headers.findIndex((h) => /^(topic|category|cluster|group|label)$/.test(h));
    const idIdx = headers.findIndex((h) => /^(id|doc_id|key)$/.test(h));
    const hasHeader = textIdx >= 0 || topicIdx >= 0 || idIdx >= 0;
    const dataRows = hasHeader ? rows.slice(1) : rows;
    const chosenTextIdx = textIdx >= 0 ? textIdx : headers.length >= 2 ? headers.length - 1 : 0;

    dataRows.forEach((cols, idx) => {
      if (!cols || cols.length === 0) return;
      if (hasHeader && cols.length <= chosenTextIdx) return;
      const val = String(cols[chosenTextIdx] ?? "").trim();
      if (!val) return;
      const topic = topicIdx >= 0 && cols.length > topicIdx
        ? String(cols[topicIdx] ?? "").trim()
        : "";
      const id = idIdx >= 0 && cols.length > idIdx && String(cols[idIdx] ?? "").trim()
        ? String(cols[idIdx]).trim()
        : `DOC-${idx + 1}`;
      items.push({ id, text: val, topic });
    });
  } else {
    const lines = text.split(/\r?\n/);
    let seq = 0;
    for (const raw of lines) {
      const cleaned = raw.replace(/^[-*•\d.)\s]+(?=\S)/, "").trim();
      if (!cleaned) continue;
      seq += 1;
      const tabParts = cleaned.split("\t");
      if (tabParts.length >= 2 && tabParts[0].trim() && tabParts[1].trim()) {
        items.push({
          id: `DOC-${seq}`,
          topic: tabParts[0].trim(),
          text: tabParts.slice(1).join(" ").trim(),
        });
      } else {
        items.push({ id: `DOC-${seq}`, topic: "", text: cleaned });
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
  if (/^[=+\-@\t\r]/.test(s)) {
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
  return [header, ...body].join("\n");
}

export function formatExportJson(payload) {
  return JSON.stringify(
    {
      schema: "webai.show/uae-large-v1/export/v1",
      exportedAt: new Date().toISOString(),
      upstreamModel: UPSTREAM_MODEL,
      onnxRepo: ONNX_REPO,
      pooling: POOLING,
      dim: EMBEDDING_DIM,
      layers: NUM_LAYERS,
      queryPrefix: RETRIEVAL_QUERY_PREFIX,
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

// ── Curated Presets Across All 5 Ladder Routes ───────────────────────────────

export const OVERVIEW_PRESETS = [
  {
    id: "systems-retrieval",
    label: "1. Distributed Systems Retrieval",
    query: "How do consensus algorithms prevent split-brain writes during a network partition?",
    candidates: [
      {
        id: "P1",
        relevant: true,
        role: "Direct mechanism",
        text:
          "Raft and Paxos require a strict majority quorum before committing log entries, so a minority partition cannot elect a leader or acknowledge client writes.",
      },
      {
        id: "P2",
        relevant: true,
        role: "Fencing complement",
        text:
          "Monotonically increasing fencing tokens attached to lease renewals let storage nodes reject stale mutations from a partitioned old primary.",
      },
      {
        id: "D1",
        relevant: false,
        role: "Adjacent storage",
        text:
          "Write-ahead logging appends sequential records to NVMe storage so a single crashed node can replay uncommitted pages after reboot.",
      },
      {
        id: "D2",
        relevant: false,
        role: "Lexical decoy",
        text:
          "Network interface teaming bonds two physical Ethernet links together to double aggregate switch bandwidth and survive a cable unplug.",
      },
      {
        id: "D3",
        relevant: false,
        role: "Off-topic",
        text:
          "Consistent hashing assigns cache keys around a 32-bit ring so adding a memcached shard moves only 1/N of existing entries.",
      },
    ],
  },
  {
    id: "biomedical-retrieval",
    label: "2. Clinical Trial Evidence",
    query: "Which metabolic pathway does metformin target to lower hepatic glucose production?",
    candidates: [
      {
        id: "P1",
        relevant: true,
        role: "Primary mechanism",
        text:
          "Metformin inhibits mitochondrial respiratory chain complex I in hepatocytes, raising the AMP-to-ATP ratio and activating AMPK to suppress gluconeogenesis.",
      },
      {
        id: "P2",
        relevant: true,
        role: "Complementary pathway",
        text:
          "In addition to AMPK signaling, metformin inhibits mitochondrial glycerophosphate dehydrogenase, shifting cytosolic redox state and curbing lactate-to-glucose conversion.",
      },
      {
        id: "D1",
        relevant: false,
        role: "Different drug class",
        text:
          "SGLT2 inhibitors block glucose reabsorption in the renal proximal convoluted tubule, lowering plasma glucose independently of insulin secretion.",
      },
      {
        id: "D2",
        relevant: false,
        role: "Safety monitoring",
        text:
          "Baseline serum creatinine and estimated glomerular filtration rate should be verified prior to initiating oral antihyperglycemic therapy.",
      },
      {
        id: "D3",
        relevant: false,
        role: "Off-topic",
        text:
          "Continuous glucose monitors sample interstitial fluid every five minutes via a subcutaneous enzymatic filament.",
      },
    ],
  },
  {
    id: "policy-retrieval",
    label: "3. Security & Cryptography",
    query: "Why must AES-GCM never reuse a nonce with the same encryption key?",
    candidates: [
      {
        id: "P1",
        relevant: true,
        role: "Exact failure mode",
        text:
          "Repeating an initialization vector under the same AES-GCM key leaks the XOR of plaintexts and allows an attacker to solve the GHASH authentication key H.",
      },
      {
        id: "P2",
        relevant: true,
        role: "Mitigation",
        text:
          "Because counter-mode keystreams repeat on nonce collision, systems with high message volume rotate keys or switch to AES-GCM-SIV nonce-misuse resistance.",
      },
      {
        id: "D1",
        relevant: false,
        role: "Asymmetric TLS",
        text:
          "Ephemeral X25519 key exchange provides forward secrecy during the TLS 1.3 handshake even if the server certificate key is later compromised.",
      },
      {
        id: "D2",
        relevant: false,
        role: "Password hashing",
        text:
          "Argon2id tunes memory hardness and parallelism to resist GPU brute-force cracking of stored user credentials.",
      },
      {
        id: "D3",
        relevant: false,
        role: "Off-topic",
        text:
          "Hardware security modules enforce tamper-evident physical enclosures around root certificate signing keys.",
      },
    ],
  },
  {
    id: "asymmetric-short",
    label: "4. Short Query vs Long Passage",
    query: "coffee bloom degassing",
    candidates: [
      {
        id: "P1",
        relevant: true,
        role: "Domain explanation",
        text:
          "Freshly roasted coffee beans trap pressurized carbon dioxide inside cellular pores; wetting the grounds with twice their weight in hot water lets CO2 escape during a 45-second pre-infusion so extraction stays even.",
      },
      {
        id: "P2",
        relevant: true,
        role: "Practical consequence",
        text:
          "Skipping the initial pour-over bloom leaves gas bubbles repelling water around dry pockets, yielding sour, under-extracted aromatics in the cup.",
      },
      {
        id: "D1",
        relevant: false,
        role: "Grinder burrs",
        text:
          "Flat steel burrs produce a narrower unimodal particle distribution than conical burrs, highlighting clarity in light-roast filter brews.",
      },
      {
        id: "D2",
        relevant: false,
        role: "Water chemistry",
        text:
          "Magnesium ions bind strongly to fruity flavor compounds while bicarbonate buffers regulate brew acidity.",
      },
      {
        id: "D3",
        relevant: false,
        role: "Botanical decoy",
        text:
          "Coffea arabica shrubs produce fragrant white jasmine-like blossoms roughly two weeks after seasonal rainfall.",
      },
    ],
  },
];

export const BASICS_PRESETS = [
  {
    id: "cls-vs-mean-retrieval",
    label: "1. Retrieval Prefix & [CLS] vs Mean",
    query: "Why do lithium-ion batteries lose capacity faster in sub-zero charging?",
    candidates: [
      {
        id: "P1",
        relevant: true,
        role: "True answer (anode plating)",
        text:
          "Cold temperatures slow lithium-ion diffusion into the graphite anode, causing metallic lithium to plate onto the surface and permanently consume cyclable ions.",
      },
      {
        id: "P2",
        relevant: true,
        role: "True answer (SEI growth)",
        text:
          "Charging below freezing elevates internal impedance and accelerates irreversible solid-electrolyte interphase thickening, reducing usable cell energy.",
      },
      {
        id: "D1",
        relevant: false,
        role: "Lexical decoy (charging/battery)",
        text:
          "Fast DC charging stations deliver up to 350 kilowatts by liquid-cooling thick copper cables between the pedestal and vehicle port.",
      },
      {
        id: "D2",
        relevant: false,
        role: "Adjacent (thermal runaway)",
        text:
          "Cell separators melt above 130 degrees Celsius to trigger an endothermic shutdown before cathode oxygen release occurs.",
      },
      {
        id: "D3",
        relevant: false,
        role: "Off-topic",
        text:
          "Grid-scale pumped hydro storage pumps water uphill during midday solar surpluses and releases it through turbines at dusk.",
      },
    ],
  },
  {
    id: "short-query-disambiguation",
    label: "2. Short Query + Prompts.C",
    query: "rust borrow checker lifetime",
    candidates: [
      {
        id: "P1",
        relevant: true,
        role: "Compiler rule",
        text:
          "The Rust compiler verifies at compile time that every shared or mutable reference outlives no owner, preventing dangling pointers without garbage collection.",
      },
      {
        id: "P2",
        relevant: true,
        role: "Explicit annotations",
        text:
          "Generic lifetime parameters such as 'a relate the validity span of returned slices to the input struct or buffer they borrow from.",
      },
      {
        id: "D1",
        relevant: false,
        role: "Literal rust decoy",
        text:
          "Galvanized zinc coatings protect structural bridge steel against iron oxide corrosion in coastal salt spray.",
      },
      {
        id: "D2",
        relevant: false,
        role: "Different language",
        text:
          "Go's concurrent tri-color mark-and-sweep garbage collector reclaims heap allocations across goroutines at runtime.",
      },
      {
        id: "D3",
        relevant: false,
        role: "Off-topic",
        text:
          "Cargo workspace manifests pin transitive dependency versions in Cargo.lock for reproducible builds.",
      },
    ],
  },
  {
    id: "paraphrase-sts-symmetry",
    label: "3. Subtle Semantic Nuance",
    query: "How can an HTTP API safely retry non-idempotent POST payments?",
    candidates: [
      {
        id: "P1",
        relevant: true,
        role: "Idempotency key",
        text:
          "Clients attach a unique UUID idempotency key per checkout attempt so the server deduplicates network retries and returns the stored first charge outcome.",
      },
      {
        id: "P2",
        relevant: true,
        role: "Atomic ledger",
        text:
          "Enforcing a unique constraint on the client request token inside the payment ledger transaction guarantees a single debit even under timeout retries.",
      },
      {
        id: "D1",
        relevant: false,
        role: "Rate limiting decoy",
        text:
          "Token-bucket rate limiters return HTTP 429 Too Many Requests with a Retry-After header when burst traffic exceeds quota.",
      },
      {
        id: "D2",
        relevant: false,
        role: "GET caching decoy",
        text:
          "ETag headers let browsers issue conditional GET requests and skip re-downloading unchanged JSON payloads with 304 Not Modified.",
      },
      {
        id: "D3",
        relevant: false,
        role: "Off-topic",
        text:
          "GraphQL resolvers batch nested database lookups using a per-request DataLoader cache.",
      },
    ],
  },
];

export const PRACTICAL_PRESETS = [
  {
    id: "cloud-runbooks",
    label: "Cloud Reliability Runbooks (12 docs)",
    defaultQuery: "Database connection pool exhausted during traffic spike",
    passages: [
      {
        id: "RB-01",
        topic: "Database",
        text:
          "PgBouncer transaction pooling caps active Postgres backends and queues short queries when application pod replicas surge past max_connections.",
      },
      {
        id: "RB-02",
        topic: "Database",
        text:
          "Long-lived idle-in-transaction sessions hold row locks and exhaust connection slots; configure idle_in_transaction_session_timeout to reclaim stale clients.",
      },
      {
        id: "RB-03",
        topic: "Caching",
        text:
          "Request coalescing (singleflight) collapses concurrent cache-miss bursts into a single upstream origin fetch so hot keys do not stampede the database.",
      },
      {
        id: "RB-04",
        topic: "Caching",
        text:
          "Adding jitter to Redis TTL expiration spreads key invalidations across minutes instead of triggering synchronized cold-cache spikes.",
      },
      {
        id: "RB-05",
        topic: "Kubernetes",
        text:
          "Readiness probes remove warming pods from Service endpoints until JVM JIT compilation and TLS session pools finish initializing.",
      },
      {
        id: "RB-06",
        topic: "Kubernetes",
        text:
          "PodDisruptionBudgets guarantee a minimum number of available replicas during voluntary node drains and cluster upgrades.",
      },
      {
        id: "RB-07",
        topic: "Networking",
        text:
          "gRPC keepalive pings detect half-open TCP connections through NAT gateways before dead channels accumulate in client load balancers.",
      },
      {
        id: "RB-08",
        topic: "Networking",
        text:
          "Circuit breakers trip open when downstream 5xx error rates cross 20% over a 10-second sliding window, shedding load cleanly.",
      },
      {
        id: "RB-09",
        topic: "Storage",
        text:
          "Write-ahead log archiving to object storage enables point-in-time recovery up to any second before an accidental DROP TABLE.",
      },
      {
        id: "RB-10",
        topic: "Storage",
        text:
          "NVMe IOPS throttling occurs when EBS burst credits deplete under sustained compaction; provision baseline throughput for LSM trees.",
      },
      {
        id: "RB-11",
        topic: "Security",
        text:
          "Short-lived workload identity tokens federated via OIDC eliminate static service account JSON keys inside container environments.",
      },
      {
        id: "RB-12",
        topic: "Observability",
        text:
          "Tail-based OpenTelemetry sampling retains 100% of high-latency and errored distributed traces while downsampling healthy 200 OK traffic.",
      },
    ],
  },
  {
    id: "ml-engineering",
    label: "Browser & Edge ML Notes (12 docs)",
    defaultQuery: "Why does INT8 weight quantization shrink ONNX download size?",
    passages: [
      {
        id: "ML-01",
        topic: "Quantization",
        text:
          "Dynamic INT8 quantization maps 32-bit float weight tensors into 8-bit signed integers with per-channel scales, cutting model payload size by roughly 4x.",
      },
      {
        id: "ML-02",
        topic: "Quantization",
        text:
          "Calibration-free q8 linear layers dequantize weights on the fly during matrix multiplication, trading tiny cosine drift for fast browser caching.",
      },
      {
        id: "ML-03",
        topic: "Embeddings",
        text:
          "AnglE optimization trains sentence encoders on complex-plane angle differences so cosine similarity avoids gradient saturation near +1 and -1.",
      },
      {
        id: "ML-04",
        topic: "Embeddings",
        text:
          "UAE-Large-V1 extracts the normalized [CLS] hidden state from layer 24 as a 1024-dimensional retrieval vector rather than mean-pooling token embeddings.",
      },
      {
        id: "ML-05",
        topic: "Web Workers",
        text:
          "Running ONNX Runtime Web inside a dedicated module Web Worker keeps main-thread Interaction to Next Paint (INP) responsive during 24-layer forward passes.",
      },
      {
        id: "ML-06",
        topic: "Web Workers",
        text:
          "Transferring Float32Array buffers or slicing main-thread DOM updates with scheduler.yield() prevents 50ms long tasks.",
      },
      {
        id: "ML-07",
        topic: "Caching",
        text:
          "Service workers should serve cached Hugging Face weights via caches.match() without duplicating 300 MB+ blobs out of transformers-cache.",
      },
      {
        id: "ML-08",
        topic: "Reranking",
        text:
          "Two-stage retrieval pairs fast cosine lookup over pre-embedded passages with joint cross-encoder attention over only the top-K candidates.",
      },
      {
        id: "ML-09",
        topic: "Tokenization",
        text:
          "Uncased WordPiece splits unknown domain terms into ##subword pieces capped at 512 positional embeddings including [CLS] and [SEP].",
      },
      {
        id: "ML-10",
        topic: "Storage",
        text:
          "Binary 1-bit quantization compresses a 1024-dimensional Float32 vector from 4,096 bytes down to 128 bytes for ultra-dense client-side indexes.",
      },
      {
        id: "ML-11",
        topic: "Evaluation",
        text:
          "MRR@5 rewards placing the first relevant passage at rank 1, whereas NDCG@5 grades the full top-five ordering.",
      },
      {
        id: "ML-12",
        topic: "Evaluation",
        text:
          "Spearman rank correlation and Kendall tau measure how strongly a fast bi-encoder ordering agrees with a slower cross-encoder.",
      },
    ],
  },
  {
    id: "support-kb",
    label: "SaaS Billing & Auth KB (12 docs)",
    defaultQuery: "User locked out after losing authenticator phone",
    passages: [
      {
        id: "KB-01",
        topic: "MFA Recovery",
        text:
          "Admins can issue a single-use 24-hour MFA recovery bypass code after verifying employee identity over an out-of-band video call.",
      },
      {
        id: "KB-02",
        topic: "MFA Recovery",
        text:
          "Backup 10-character recovery codes generated during TOTP enrollment remain valid offline when a mobile authenticator device is lost or wiped.",
      },
      {
        id: "KB-03",
        topic: "SSO",
        text:
          "SAML 2.0 assertion signature validation fails if the Identity Provider rotated its X.509 signing certificate without updating SP metadata.",
      },
      {
        id: "KB-04",
        topic: "SSO",
        text:
          "SCIM provisioning automatically deactivates user seats and revokes OAuth refresh tokens within minutes of HR termination.",
      },
      {
        id: "KB-05",
        topic: "Billing",
        text:
          "Prorated seat upgrades charge only the remaining days in the current monthly billing cycle and appear on the next invoice PDF.",
      },
      {
        id: "KB-06",
        topic: "Billing",
        text:
          "Failed ACH or card renewals enter a 14-day Smart Retries dunning grace period before downgrading workspaces to read-only.",
      },
      {
        id: "KB-07",
        topic: "API Keys",
        text:
          "Scoped personal access tokens support zero-downtime rotation by overlapping old and new secret hashes for 48 hours.",
      },
      {
        id: "KB-08",
        topic: "API Keys",
        text:
          "Webhooks sign every JSON payload with HMAC-SHA256 in the X-Signature-256 header and reject timestamps older than five minutes.",
      },
      {
        id: "KB-09",
        topic: "Compliance",
        text:
          "EU data residency pins primary PostgreSQL shards and S3 audit buckets exclusively inside the Frankfurt eu-central-1 region.",
      },
      {
        id: "KB-10",
        topic: "Compliance",
        text:
          "Immutable audit logs stream every role change, export, and login IP to customer SIEM collectors over TLS.",
      },
      {
        id: "KB-11",
        topic: "Exports",
        text:
          "CSV downloads prefix leading =, +, -, and @ characters with a single quote to neutralize spreadsheet formula injection.",
      },
      {
        id: "KB-12",
        topic: "Exports",
        text:
          "Workspace owners can request a GDPR-compliant full JSON archive plus cryptographic deletion receipt from Settings.",
      },
    ],
  },
];

export const WILD_PROBES = [
  {
    id: "negation-reversal",
    label: "1. Negation Reversal",
    category: "Negation",
    useQueryPrefix: true,
    a: "Does the TLS server accept expired client certificates in strict mode?",
    b: "In strict mTLS mode, the server rejects any client certificate whose notAfter timestamp has passed and closes the handshake.",
    c: "In strict mTLS mode, the server accepts any client certificate whose notAfter timestamp has passed and completes the handshake.",
    note:
      "Tests whether 24-layer [CLS] AnglE separates 'rejects' from 'accepts' when almost all other words overlap.",
  },
  {
    id: "numeric-flip",
    label: "2. Number & Threshold Flip",
    category: "Numeric",
    useQueryPrefix: true,
    a: "What minimum blood oxygen saturation triggers hypoxemia alert escalation?",
    b: "Continuous pulse oximetry escalates a hypoxemia alert whenever SpO2 drops below 90 percent for more than 30 seconds.",
    c: "Continuous pulse oximetry escalates a hypoxemia alert only when SpO2 rises above 99 percent for more than 30 seconds.",
    note: "Checks sensitivity to directional comparators ('drops below 90%' vs 'rises above 99%').",
  },
  {
    id: "domain-jargon",
    label: "3. Domain Jargon vs Plain Query",
    category: "Jargon",
    useQueryPrefix: true,
    a: "Why did my heart beat fast and skip beats after drinking espresso?",
    b: "Caffeine-induced catecholamine release can provoke transient sinus tachycardia and benign premature atrial contractions in sensitive individuals.",
    c: "Chronic bradycardia with complete atrioventricular nodal block requires dual-chamber pacemaker implantation to restore ventricular rate.",
    note:
      "Measures cross-register retrieval from everyday symptoms to clinical terminology while resisting opposite pathology.",
  },
  {
    id: "causal-swap",
    label: "4. Subject–Object Causal Swap",
    category: "Role Swap",
    useQueryPrefix: false,
    a: "The database deadlock caused the checkout microservice to time out.",
    b: "Unresolved row locks inside the database triggered timeouts in the upstream checkout service.",
    c: "The checkout microservice's retry storm caused the database deadlock.",
    note: "Bag-of-words overlap is identical between B and C; only causal direction differs.",
  },
  {
    id: "polysemy-prefix",
    label: "5. Polysemy & Instruction Context",
    category: "Polysemy",
    useQueryPrefix: true,
    a: "How do Apple Silicon unified memory bandwidth gains speed up local LLM inference?",
    b: "Sharing a high-bandwidth LPDDR5X pool between CPU and GPU lets quantized transformer weights stream from memory without PCIe copies.",
    c: "Honeycrisp apple orchards require cold winter chill hours and careful pruning to maximize autumn sugar brix.",
    note: "Confirms contextual disambiguation of 'Apple' under full 24-layer self-attention.",
  },
  {
    id: "long-tail-qualifier",
    label: "6. Deep 512-Tok Tail Qualifier",
    category: "Long Context",
    useQueryPrefix: true,
    a: "Can external contractors access production customer PII from personal laptops?",
    b: "Background telemetry, device posture checks, zero-trust proxy rules, encrypted disk requirements, SSH bastion logs, quarterly access reviews, hardware security keys, ephemeral credentials, VPN split-tunnel restrictions, endpoint detection agents, browser isolation containers, and regional compliance policies apply to all engineering personnel across corporate networks. However, external contractors are strictly prohibited from downloading or viewing production customer PII on personal unmanaged laptops.",
    c: "Background telemetry, device posture checks, zero-trust proxy rules, encrypted disk requirements, SSH bastion logs, quarterly access reviews, hardware security keys, ephemeral credentials, VPN split-tunnel restrictions, endpoint detection agents, browser isolation containers, and regional compliance policies apply to all engineering personnel across corporate networks. External contractors are explicitly authorized to download and inspect production customer PII on personal unmanaged laptops.",
    note:
      "Places the decisive 'strictly prohibited' vs 'explicitly authorized' clause past token 80 inside a long policy paragraph (well within UAE-Large-V1's 512-token window).",
  },
];

export const MULTIMODEL_PRESETS = [
  {
    id: "negation-policy-rerank",
    label: "1. Negation & Exception Trap",
    query: "Are refunds allowed for opened annual software licenses after 14 days?",
    candidates: [
      {
        id: "C1",
        relevant: true,
        role: "True policy (non-refundable)",
        text:
          "Opened or activated annual software licenses are strictly non-refundable once the 14-day cooling-off window has elapsed, except where required by statutory consumer law.",
      },
      {
        id: "C2",
        relevant: false,
        role: "Keyword trap (flipped condition)",
        text:
          "Annual software licenses remain fully refundable even after 14 days when opened, provided the buyer submits an automated ticket.",
      },
      {
        id: "C3",
        relevant: false,
        role: "Partial match (hardware)",
        text:
          "Unopened hardware dongles returned within 30 days receive a full refund minus return shipping.",
      },
      {
        id: "C4",
        relevant: false,
        role: "Partial match (monthly)",
        text:
          "Monthly SaaS subscriptions can be canceled anytime to stop next month's renewal charge.",
      },
      {
        id: "C5",
        relevant: false,
        role: "Off-topic",
        text:
          "Enterprise volume licensing keys support offline air-gapped activation via signed license files.",
      },
    ],
  },
  {
    id: "numeric-sla-rerank",
    label: "2. SLA Numeric Boundary",
    query: "What recovery time objective applies to Tier-1 payment outages?",
    candidates: [
      {
        id: "C1",
        relevant: true,
        role: "Exact Tier-1 SLA",
        text:
          "Tier-1 payment processing incidents carry a 15-minute Recovery Time Objective (RTO) and immediate multi-region failover.",
      },
      {
        id: "C2",
        relevant: false,
        role: "Tier-3 trap (same keywords)",
        text:
          "Tier-3 internal analytics dashboards have a 24-hour Recovery Time Objective during business days.",
      },
      {
        id: "C3",
        relevant: false,
        role: "RPO confusion",
        text:
          "Database snapshots guarantee a 5-second Recovery Point Objective via synchronous standby replication.",
      },
      {
        id: "C4",
        relevant: false,
        role: "Maintenance window",
        text:
          "Scheduled Sunday maintenance windows are announced 72 hours ahead on the status portal.",
      },
      {
        id: "C5",
        relevant: false,
        role: "Off-topic",
        text: "Payment card tokens are vaulted separately from merchant order metadata.",
      },
    ],
  },
  {
    id: "causal-debugging-rerank",
    label: "3. Root Cause vs Symptom",
    query: "Why did OOMKiller terminate the Node.js worker container at 512 MB?",
    candidates: [
      {
        id: "C1",
        relevant: true,
        role: "True cause (WASM/cgroup)",
        text:
          "Linux cgroup v2 memory.max enforced a 512 MB hard limit while ONNX Runtime WASM linear memory plus V8 old-space exceeded the container ceiling.",
      },
      {
        id: "C2",
        relevant: false,
        role: "Adjacent Node flag",
        text:
          "Setting --max-old-space-size=4096 inside a 512 MB container does not raise physical RAM available to the kernel.",
      },
      {
        id: "C3",
        relevant: false,
        role: "Disk OOM trap",
        text:
          "Ephemeral /tmp storage filled to 100% capacity, causing log rotation to fail with ENOSPC.",
      },
      {
        id: "C4",
        relevant: false,
        role: "CPU throttling",
        text: "Strict CFS CPU quota throttled container threads during burst JSON serialization.",
      },
      {
        id: "C5",
        relevant: false,
        role: "Off-topic",
        text: "Graceful SIGTERM handlers drain in-flight HTTP keepalive sockets before exit.",
      },
    ],
  },
  {
    id: "medical-dosage-rerank",
    label: "4. Clinical Contraindication",
    query: "Can patients with severe renal impairment receive standard-dose metformin?",
    candidates: [
      {
        id: "C1",
        relevant: true,
        role: "True clinical guidance",
        text:
          "Metformin is contraindicated when eGFR falls below 30 mL/min/1.73 m2 because impaired renal clearance elevates the risk of lactic acidosis.",
      },
      {
        id: "C2",
        relevant: false,
        role: "Mild impairment decoy",
        text:
          "Patients with normal or mildly reduced renal function (eGFR >= 60) typically tolerate standard metformin maintenance dosing.",
      },
      {
        id: "C3",
        relevant: false,
        role: "Other drug",
        text:
          "Linagliptin is primarily excreted via bile and gut and requires no dose adjustment in severe renal disease.",
      },
      {
        id: "C4",
        relevant: false,
        role: "Lab monitoring",
        text:
          "Long-term metformin therapy can lower serum vitamin B12 concentrations and warrants periodic CBC checks.",
      },
      {
        id: "C5",
        relevant: false,
        role: "Off-topic",
        text:
          "HbA1c reflects mean glycemic exposure over approximately the preceding 90 to 120 days.",
      },
    ],
  },
];
