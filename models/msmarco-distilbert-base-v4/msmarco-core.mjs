// Pure, side-effect-free domain logic for sentence-transformers/msmarco-distilbert-base-v4
// (Xenova/msmarco-distilbert-base-v4, Apache-2.0, 66.4M params, 6-layer DistilBertModel, 768-d mean pooling).
//
// Verified Live on Hugging Face (?blobs=true):
//   onnx/model_quantized.onnx : 66,946,080 B (66.95 MB)
//   tokenizer.json            :    711,649 B (0.71 MB)
//   config.json               :        543 B
//   tokenizer_config.json     :        320 B
//   special_tokens_map.json   :        125 B
//   First-visit download      : 67,658,717 B (67.66 MB decimal)
//   1_Pooling/config.json     : pooling_mode_mean_tokens = true, word_embedding_dimension = 768
//   config.json               : model_type = "distilbert", dim = 768, max_position_embeddings = 512, vocab_size = 30522
//   tokenizer_config.json     : tokenizer_class = "DistilBertTokenizer", do_lower_case = true
//
// Stage 2 Multi-Model Cross-Encoder Partner (reusing ../ms-marco-minilm-l12/worker.js):
//   cross-encoder/ms-marco-MiniLM-L-12-v2 -> Xenova/ms-marco-MiniLM-L-12-v2 (Apache-2.0, q8,
//   onnx/model_quantized.onnx = 34,201,341 B = 34.20 MB, combined weights = 101.86 MB).

export const UPSTREAM_MODEL = "sentence-transformers/msmarco-distilbert-base-v4";
export const ONNX_REPO = "Xenova/msmarco-distilbert-base-v4";
export const ONNX_FILE = "onnx/model_quantized.onnx";
export const WASM_BYTES = 66_946_080;
export const TOKENIZER_BYTES = 711_649;
export const CONFIG_BYTES = 543 + 320 + 125;
export const WASM_TOTAL_BYTES = WASM_BYTES + TOKENIZER_BYTES + CONFIG_BYTES; // 67,658,717 B
export const WASM_SIZE_MB = 67.66;
export const WASM_DTYPE = "q8";
export const TASK = "feature-extraction";
export const HF_PIPELINE_TAG = "sentence-similarity";
export const LICENSE = "apache-2.0";
export const LICENSE_SPDX = "Apache-2.0";
export const ARCHITECTURE =
  "DistilBertModel (6 layers, 12 heads, 768 hidden, 3,072 FFN, GELU, 30,522 uncased WordPiece)";
export const MODEL_TYPE = "distilbert";
export const TOKENIZER_CLASS = "DistilBertTokenizer";
export const PARAM_COUNT_M = 66.4;
export const EMBEDDING_DIM = 768;
export const VOCAB_SIZE = 30522;
export const MAX_POSITION_EMBEDDINGS = 512;
export const POOLING = "mean";
export const NORMALIZE = true;
export const DO_LOWER_CASE = true;
export const CLS_TOKEN_ID = 101;
export const SEP_TOKEN_ID = 102;
export const UNK_TOKEN_ID = 100;
export const PAD_TOKEN_ID = 0;

// Stage 2 cross-encoder constants (reusing ../ms-marco-minilm-l12/worker.js)
export const STAGE2_UPSTREAM = "cross-encoder/ms-marco-MiniLM-L-12-v2";
export const STAGE2_REPO = "Xenova/ms-marco-MiniLM-L-12-v2";
export const STAGE2_ONNX_BYTES = 34_201_341;
export const STAGE2_SIZE_MB = 34.20;
export const STAGE2_DTYPE = "q8";
export const STAGE2_LICENSE = "Apache-2.0";
export const COMBINED_WEIGHTS_MB = 101.86;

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

/**
 * Rank passages against a query vector using either L2-normalized cosine similarity
 * or raw dot product (used to demonstrate norm sensitivity across passage lengths).
 */
export function rankPassages(queryVec, passageVecs, items, { metric = "cosine" } = {}) {
  const useDot = metric === "dot";
  const ranked = (items || []).map((item, idx) => {
    const vec = passageVecs[idx] || [];
    const cosine = cosineSimilarity(queryVec, vec);
    const dot = dotProduct(queryVec, vec);
    return {
      idx,
      item,
      score: useDot ? dot : cosine,
      cosine,
      dot,
      norm: l2Norm(vec),
    };
  });
  ranked.sort((a, b) => b.score - a.score || a.idx - b.idx);
  return ranked.map((entry, pos) => ({ ...entry, rank: pos + 1 }));
}

const STOP_WORDS = new Set(
  "the a an of to in on and or is are was were be been being for with as at by from this that it its into their his her our your how what when where why who which do does did can could would should not no"
    .split(" "),
);

function contentWords(str) {
  return new Set(
    String(str ?? "")
      .toLowerCase()
      .replace(/[^\p{L}\p{N}\s]/gu, " ")
      .split(/\s+/)
      .filter((w) => w.length > 1 && !STOP_WORDS.has(w)),
  );
}

/** Naive query-term overlap ratio in [0, 1] used to contrast bi-encoder semantic recall vs BM25. */
export function lexicalOverlap(query, passage) {
  const qWords = contentWords(query);
  if (qWords.size === 0) return 0;
  const pWords = contentWords(passage);
  let hits = 0;
  for (const w of qWords) {
    if (pWords.has(w)) hits += 1;
  }
  return hits / qWords.size;
}

/** Compute MRR@k, nDCG@k, and Top-1 Recall for one ranked query result. */
export function computeQueryMetrics(ranked, k = 5) {
  const list = Array.isArray(ranked) ? ranked : [];
  const cutoff = Math.max(1, Math.min(k, list.length));
  const totalRelevant = list.filter((r) => Boolean(r.item?.relevant ?? r.relevant)).length;
  if (list.length === 0 || totalRelevant === 0) {
    return {
      mrrAtK: 0,
      ndcgAtK: 0,
      top1Hit: false,
      bestRelevantRank: null,
      totalRelevant,
    };
  }

  let bestRelevantRank = null;
  let dcg = 0;
  for (let i = 0; i < cutoff; i++) {
    const isRel = Boolean(list[i].item?.relevant ?? list[i].relevant);
    if (isRel) {
      const rank = i + 1;
      if (bestRelevantRank === null) bestRelevantRank = rank;
      dcg += 1 / Math.log2(rank + 1);
    }
  }
  const mrrAtK = bestRelevantRank !== null ? 1 / bestRelevantRank : 0;

  const idealHits = Math.min(totalRelevant, cutoff);
  let idcg = 0;
  for (let i = 0; i < idealHits; i++) {
    idcg += 1 / Math.log2(i + 2);
  }
  const ndcgAtK = idcg > 0 ? dcg / idcg : 0;

  return {
    mrrAtK,
    ndcgAtK,
    top1Hit: Boolean(list[0]?.item?.relevant ?? list[0]?.relevant),
    bestRelevantRank,
    totalRelevant,
  };
}

/** Aggregate MRR@5, nDCG@5, Top-1 Recall, mean latency, and NaN count across benchmark queries. */
export function aggregateBenchmarkMetrics(queryRuns, k = 5) {
  const list = Array.isArray(queryRuns) ? queryRuns : [];
  if (list.length === 0) {
    return {
      queries: 0,
      mrrAt5: 0,
      ndcgAt5: 0,
      top1Recall: 0,
      meanMs: 0,
      nanCount: 0,
    };
  }
  let mrrSum = 0;
  let ndcgSum = 0;
  let top1Hits = 0;
  let msSum = 0;
  let nanCount = 0;
  for (const run of list) {
    const m = computeQueryMetrics(run.ranked, k);
    mrrSum += m.mrrAtK;
    ndcgSum += m.ndcgAtK;
    if (m.top1Hit) top1Hits += 1;
    msSum += Number(run.ms) || 0;
    nanCount += Number(run.nanCount) || 0;
  }
  return {
    queries: list.length,
    mrrAt5: mrrSum / list.length,
    ndcgAt5: ndcgSum / list.length,
    top1Recall: top1Hits / list.length,
    meanMs: msSum / list.length,
    nanCount,
  };
}

/** Compute separation margin: mean(relevant scores) - mean(distractor scores). */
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

/**
 * Compute Stage 1 (MS MARCO DistilBERT bi-encoder) -> Stage 2 (MS MARCO MiniLM-L12 cross-encoder)
 * rank shifts, Spearman correlation, and Top-1 promotion check.
 */
export function computeRankShifts(s1Shortlist, s2RawResults) {
  const s1List = Array.isArray(s1Shortlist) ? s1Shortlist : [];
  const s2Sorted = [...(s2RawResults || [])].sort((a, b) => (b.logit - a.logit) || (a.idx - b.idx));
  const s2RankByIdx = new Map();
  const s2RowByIdx = new Map();
  s2Sorted.forEach((r, pos) => {
    s2RankByIdx.set(r.idx, pos + 1);
    s2RowByIdx.set(r.idx, r);
  });

  const rows = s1List.map((entry, s1Pos) => {
    const s1Rank = s1Pos + 1;
    const s2Row = s2RowByIdx.get(s1Pos) || { logit: 0, prob: 0.5 };
    const s2Rank = s2RankByIdx.get(s1Pos) || s1Rank;
    const shift = s1Rank - s2Rank; // positive => promoted by cross-encoder
    return {
      s1Idx: s1Pos,
      id: entry.item.id,
      text: entry.item.text,
      relevant: Boolean(entry.item.relevant),
      trapNote: entry.item.trapNote || "",
      s1Rank,
      s1Score: entry.score,
      s2Rank,
      s2Logit: s2Row.logit,
      s2Prob: s2Row.prob,
      shift,
    };
  });

  const s1Order = rows.map((r) => r.s1Idx);
  const s2Order = [...rows].sort((a, b) => a.s2Rank - b.s2Rank).map((r) => r.s1Idx);
  const spearman = spearmanBetweenRankings(s1Order, s2Order);
  const s1Top = rows[0] || null;
  const s2Top = [...rows].sort((a, b) => a.s2Rank - b.s2Rank)[0] || null;
  const top1Changed = Boolean(s1Top && s2Top && s1Top.id !== s2Top.id);

  return { rows, spearman, s1Top, s2Top, top1Changed };
}

/** Estimate storage bytes for N 768-d vectors across precision tiers. */
export function estimateVectorStorage(numDocs, dim = EMBEDDING_DIM) {
  const n = Math.max(0, Math.floor(Number(numDocs) || 0));
  const d = Math.max(1, Math.floor(Number(dim) || EMBEDDING_DIM));
  return {
    docs: n,
    dim: d,
    fp32Bytes: n * d * 4,
    fp16Bytes: n * d * 2,
    int8Bytes: n * d * 1,
    binaryBytes: n * Math.ceil(d / 8),
  };
}

/** Fit 2D PCA over vectors using deterministic power iteration with deflation. */
export function fitPca2D(vectors, iterations = 32) {
  const list = Array.isArray(vectors) ? vectors : [];
  const n = list.length;
  const d = list[0]?.length || 0;
  if (n === 0 || d === 0) return { mean: [], pc1: [], pc2: [], explained: [0, 0] };

  const mean = new Float64Array(d);
  for (let i = 0; i < n; i++) {
    const v = list[i];
    for (let j = 0; j < d; j++) mean[j] += Number(v[j]) || 0;
  }
  for (let j = 0; j < d; j++) mean[j] /= n;

  const centered = list.map((v) => {
    const row = new Float64Array(d);
    for (let j = 0; j < d; j++) row[j] = (Number(v[j]) || 0) - mean[j];
    return row;
  });

  let totalVar = 0;
  for (const row of centered) {
    for (let j = 0; j < d; j++) totalVar += row[j] * row[j];
  }

  function powerComponent(rows, orthoTo = null) {
    let vec = new Float64Array(d);
    for (let j = 0; j < d; j++) {
      vec[j] = Math.sin((j + 1) * (orthoTo ? 2.13 : 1.37)) + 0.25;
    }
    if (orthoTo) {
      let proj = 0;
      for (let j = 0; j < d; j++) proj += vec[j] * orthoTo[j];
      for (let j = 0; j < d; j++) vec[j] -= proj * orthoTo[j];
    }
    let norm = l2Norm(vec) || 1;
    for (let j = 0; j < d; j++) vec[j] /= norm;

    let eig = 0;
    for (let it = 0; it < iterations; it++) {
      const next = new Float64Array(d);
      for (let i = 0; i < rows.length; i++) {
        const r = rows[i];
        let dot = 0;
        for (let j = 0; j < d; j++) dot += r[j] * vec[j];
        for (let j = 0; j < d; j++) next[j] += dot * r[j];
      }
      if (orthoTo) {
        let proj = 0;
        for (let j = 0; j < d; j++) proj += next[j] * orthoTo[j];
        for (let j = 0; j < d; j++) next[j] -= proj * orthoTo[j];
      }
      norm = l2Norm(next);
      if (norm < 1e-12) break;
      eig = norm;
      for (let j = 0; j < d; j++) vec[j] = next[j] / norm;
    }
    return { vec, eig };
  }

  const c1 = powerComponent(centered, null);
  const deflated = centered.map((r) => {
    let dot = 0;
    for (let j = 0; j < d; j++) dot += r[j] * c1.vec[j];
    const row = new Float64Array(d);
    for (let j = 0; j < d; j++) row[j] = r[j] - dot * c1.vec[j];
    return row;
  });
  const c2 = powerComponent(deflated, c1.vec);
  const denom = totalVar > 1e-12 ? totalVar : 1;

  return {
    mean: Array.from(mean),
    pc1: Array.from(c1.vec),
    pc2: Array.from(c2.vec),
    explained: [
      Math.min(1, Math.max(0, c1.eig / denom)),
      Math.min(1, Math.max(0, c2.eig / denom)),
    ],
  };
}

/** Project vectors onto a fitted 2D PCA basis. */
export function projectPca2D(vectors, pca) {
  const mean = pca?.mean || [];
  const pc1 = pca?.pc1 || [];
  const pc2 = pca?.pc2 || [];
  return (vectors || []).map((v) => {
    let x = 0;
    let y = 0;
    for (let j = 0; j < pc1.length; j++) {
      const val = (Number(v[j]) || 0) - (mean[j] || 0);
      x += val * pc1[j];
      y += val * pc2[j];
    }
    return { x, y };
  });
}

// ── RFC 4180 Ragged-Safe CSV Parser & Multi-Format Corpus Upload ─────────────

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
    } else if (ch === "\r" || ch === "\n") {
      if (ch === "\r" && src[i + 1] === "\n") i += 1;
      row.push(cell);
      if (row.some((c) => c.trim().length > 0)) rows.push(row);
      row = [];
      cell = "";
    } else {
      cell += ch;
    }
  }
  row.push(cell);
  if (row.some((c) => c.trim().length > 0)) rows.push(row);
  return rows;
}

function parseBoolFlag(raw) {
  const v = String(raw ?? "").trim().toLowerCase();
  return v === "1" || v === "true" || v === "yes" || v === "relevant" || v === "gold";
}

/**
 * Parse uploaded .csv, .json, .md, or .txt into structured retrieval queries or corpus passages.
 * - Benchmark format (CSV with query+passage columns, or JSON array of {query, candidates}):
 *   returns { mode: "benchmark", queries: [...] }
 * - Passage list format (plain lines, markdown sections, JSON string/object array, CSV text column):
 *   returns { mode: "passages", passages: [...] }
 */
export function parseUploadedCorpus(filename, text) {
  const lower = String(filename || "").toLowerCase();
  const raw = String(text ?? "").trim();
  if (!raw) throw new Error("Uploaded file is empty.");

  if (lower.endsWith(".json")) {
    let data;
    try {
      data = JSON.parse(raw);
    } catch {
      throw new Error(
        "Invalid JSON file — expected an array of passages or { query, candidates } objects.",
      );
    }
    const arr = Array.isArray(data)
      ? data
      : (data.queries || data.passages || data.documents || []);
    if (!Array.isArray(arr) || arr.length === 0) {
      throw new Error("JSON must contain a non-empty array of queries or passages.");
    }
    if (
      arr.some((x) =>
        x && typeof x === "object" && typeof x.query === "string" && Array.isArray(x.candidates)
      )
    ) {
      const queries = arr
        .filter((x) =>
          String(x.query || "").trim() && Array.isArray(x.candidates) && x.candidates.length >= 2
        )
        .map((x, qi) => ({
          id: String(x.id || `Q${qi + 1}`).trim(),
          query: String(x.query).trim(),
          selected: true,
          candidates: x.candidates.map((c, ci) =>
            typeof c === "string" ? { id: `P${ci + 1}`, text: c.trim(), relevant: ci === 0 } : {
              id: String(c.id || `P${ci + 1}`).trim(),
              text: String(c.text ?? c.passage ?? "").trim(),
              relevant: Boolean(c.relevant ?? c.label),
            }
          ).filter((c) => c.text.length > 0),
        }))
        .filter((q) => q.candidates.length >= 2);
      if (!queries.length) {
        throw new Error("No valid benchmark queries (>=2 candidates each) in JSON.");
      }
      return { mode: "benchmark", queries };
    }
    const passages = arr
      .map((item, idx) =>
        typeof item === "string" ? { id: `DOC-${idx + 1}`, text: item.trim(), relevant: false } : {
          id: String(item?.id || `DOC-${idx + 1}`).trim(),
          text: String(item?.text ?? item?.passage ?? item?.content ?? "").trim(),
          relevant: Boolean(item?.relevant),
        }
      )
      .filter((p) => p.text.length > 0);
    if (!passages.length) throw new Error("No passage text fields found in JSON.");
    return { mode: "passages", passages };
  }

  if (lower.endsWith(".csv")) {
    const rows = parseRfc4180Csv(raw);
    if (rows.length === 0) throw new Error("CSV file has no rows.");
    const hdr = rows[0].map((c) => c.trim().toLowerCase());
    const qCol = hdr.findIndex((h) => h === "query" || h === "question");
    const pCol = hdr.findIndex((h) =>
      h === "passage" || h === "text" || h === "document" || h === "content"
    );
    const rCol = hdr.findIndex((h) => h === "relevant" || h === "label" || h === "gold");
    const idCol = hdr.findIndex((h) => h === "id" || h === "doc_id");

    if (qCol >= 0 && pCol >= 0) {
      const grouped = new Map();
      for (let i = 1; i < rows.length; i++) {
        const row = rows[i];
        if (row.length <= Math.max(qCol, pCol)) continue; // ragged-safe skip
        const qText = String(row[qCol] ?? "").trim();
        const pText = String(row[pCol] ?? "").trim();
        if (!qText || !pText) continue;
        if (!grouped.has(qText)) {
          grouped.set(qText, {
            id: `Q${grouped.size + 1}`,
            query: qText,
            selected: true,
            candidates: [],
          });
        }
        grouped.get(qText).candidates.push({
          id: idCol >= 0 && row[idCol]
            ? row[idCol].trim()
            : `P${grouped.get(qText).candidates.length + 1}`,
          text: pText,
          relevant: rCol >= 0 ? parseBoolFlag(row[rCol]) : false,
        });
      }
      const queries = [...grouped.values()].filter((q) => q.candidates.length >= 2);
      if (!queries.length) {
        throw new Error("CSV benchmark needs at least 1 query with >=2 non-empty passage rows.");
      }
      return { mode: "benchmark", queries };
    }

    const startRow = pCol >= 0 || idCol >= 0 ? 1 : 0;
    const colIdx = pCol >= 0 ? pCol : (rows[0].length > 1 ? 1 : 0);
    const passages = [];
    for (let i = startRow; i < rows.length; i++) {
      const row = rows[i];
      if (row.length <= colIdx) continue;
      const pText = String(row[colIdx] ?? "").trim();
      if (!pText) continue;
      passages.push({
        id: idCol >= 0 && row[idCol] ? row[idCol].trim() : `DOC-${passages.length + 1}`,
        text: pText,
        relevant: rCol >= 0 ? parseBoolFlag(row[rCol]) : false,
      });
    }
    if (!passages.length) throw new Error("No valid passage cells found in CSV.");
    return { mode: "passages", passages };
  }

  if (lower.endsWith(".md") || lower.endsWith(".markdown")) {
    const blocks = raw
      .split(/\r?\n\s*\r?\n/)
      .map((b) => b.replace(/^#+\s*/gm, "").trim())
      .filter((b) => b.length > 0);
    if (!blocks.length) throw new Error("No Markdown blocks found.");
    return {
      mode: "passages",
      passages: blocks.map((text, idx) => ({ id: `MD-${idx + 1}`, text, relevant: false })),
    };
  }

  const lines = raw.split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
  if (!lines.length) throw new Error("No non-empty lines found.");
  return {
    mode: "passages",
    passages: lines.map((line, idx) => {
      const rel = /^\[R\]\s*/i.test(line);
      const cleaned = line.replace(/^\[[RD]\]\s*/i, "").trim();
      return { id: `P${idx + 1}`, text: cleaned || line, relevant: rel };
    }),
  };
}

// ── OWASP Formula-Safe CSV, JSON & Markdown Exports ──────────────────────────

export function escapeCsvCell(value) {
  const s = String(value ?? "");
  const safe = /^[\t\r ]*[=+\-@]/.test(s) ? `'${s}` : s;
  return /[",\r\n]/.test(safe) ? `"${safe.replace(/"/g, '""')}"` : safe;
}

export function formatExportCsv(rows, columns) {
  const cols = Array.isArray(columns) ? columns : [];
  const header = cols.map((c) => escapeCsvCell(c)).join(",");
  const body = (rows || []).map((r) => cols.map((c) => escapeCsvCell(r?.[c] ?? "")).join(","));
  return [header, ...body].join("\n") + "\n";
}

export function formatExportJson(payload) {
  return JSON.stringify(
    {
      upstreamModel: UPSTREAM_MODEL,
      onnxRepo: ONNX_REPO,
      dtype: WASM_DTYPE,
      exportedAt: new Date().toISOString(),
      ...payload,
    },
    null,
    2,
  ) + "\n";
}

export function formatExportMarkdown(title, metaLines, columns, rows) {
  const esc = (v) => String(v ?? "").replace(/\|/g, "\\|").replace(/\r?\n/g, " ");
  const out = [`# ${title}`, ""];
  for (const m of metaLines || []) out.push(`- ${m}`);
  out.push("");
  out.push(`| ${columns.map(esc).join(" | ")} |`);
  out.push(`| ${columns.map(() => "---").join(" | ")} |`);
  for (const r of rows || []) {
    out.push(`| ${columns.map((c) => esc(r?.[c] ?? "")).join(" | ")} |`);
  }
  out.push("");
  return out.join("\n");
}

// ── Curated Presets Across All 5 Routes ──────────────────────────────────────

export const OVERVIEW_PRESETS = [
  {
    id: "msmarco-factoid",
    label: "MS MARCO Factoid",
    query: "how long does it take for concrete to fully cure",
    passages: [
      {
        id: "P1",
        relevant: true,
        text:
          "Standard Portland cement concrete reaches most of its design compressive strength after 28 days of hydration, though it can bear light foot traffic within 24 to 48 hours.",
      },
      {
        id: "P2",
        relevant: false,
        text:
          "Asphalt paving cools quickly after rolling and is commonly reopened to vehicle traffic the same afternoon once surface temperatures drop below 60 degrees Celsius.",
      },
      {
        id: "P3",
        relevant: false,
        text:
          "Adding calcium chloride accelerator speeds up initial concrete set time in cold weather, while retarders delay stiffening during summer pours.",
      },
      {
        id: "P4",
        relevant: false,
        text:
          "Epoxy garage floor coatings generally require two coats and a 72-hour wait before parking heavy SUVs on the cured resin.",
      },
      {
        id: "P5",
        relevant: false,
        text:
          "Portland cement is manufactured by heating limestone and clay in a rotary kiln to roughly 1,450 degrees Celsius to form clinker nodules.",
      },
    ],
  },
  {
    id: "cloud-runbook",
    label: "Cloud Runbook",
    query: "why are kubernetes pods stuck in CrashLoopBackOff after deploy",
    passages: [
      {
        id: "P1",
        relevant: true,
        text:
          "A CrashLoopBackOff status indicates the container starts, immediately exits with a non-zero status code—often due to missing environment secrets, failed liveness probes, or OOMKills—and kubelet delays each restart exponentially.",
      },
      {
        id: "P2",
        relevant: false,
        text:
          "ImagePullBackOff happens when kubelet cannot authenticate with the container registry or the specified image tag does not exist.",
      },
      {
        id: "P3",
        relevant: false,
        text:
          "Horizontal Pod Autoscaler queries the Metrics Server every 15 seconds to scale ReplicaSets based on CPU utilization.",
      },
      {
        id: "P4",
        relevant: false,
        text:
          "Kubernetes NetworkPolicies restrict east-west traffic between namespaces using pod and label selectors.",
      },
      {
        id: "P5",
        relevant: false,
        text:
          "Pending pods remain unscheduled when cluster nodes lack sufficient requested CPU or memory resources.",
      },
    ],
  },
  {
    id: "medical-faq",
    label: "Clinical Guidance",
    query: "what causes morning blood sugar spikes without eating breakfast",
    passages: [
      {
        id: "P1",
        relevant: true,
        text:
          "The dawn phenomenon occurs between 4 a.m. and 8 a.m. when counter-regulatory hormones such as cortisol and growth hormone prompt the liver to release stored glucose before waking.",
      },
      {
        id: "P2",
        relevant: false,
        text:
          "Postprandial hyperglycemia refers to elevated blood glucose measured one to two hours after consuming a high-carbohydrate meal.",
      },
      {
        id: "P3",
        relevant: false,
        text:
          "A1C laboratory assays estimate average glycated hemoglobin over the preceding two to three months.",
      },
      {
        id: "P4",
        relevant: false,
        text:
          "Reactive hypoglycemia typically presents as shaky symptoms a few hours after eating simple sugars.",
      },
      {
        id: "P5",
        relevant: false,
        text:
          "Dehydration concentrates plasma glucose readings and increases thirst during prolonged endurance exercise.",
      },
    ],
  },
  {
    id: "web-perf",
    label: "Web Performance",
    query: "how to reduce Interaction to Next Paint INP on heavy UI clicks",
    passages: [
      {
        id: "P1",
        relevant: true,
        text:
          "Move expensive compute into Web Workers and break up synchronous main-thread loops with scheduler.yield() so the browser can commit the next visual paint frame within 200 ms.",
      },
      {
        id: "P2",
        relevant: false,
        text:
          "Preconnecting to critical third-party font origins and inlining critical CSS improves Largest Contentful Paint on initial page load.",
      },
      {
        id: "P3",
        relevant: false,
        text:
          "Setting explicit width and height attributes on images prevents Cumulative Layout Shift when media finishes decoding.",
      },
      {
        id: "P4",
        relevant: false,
        text:
          "HTTP/3 QUIC multiplexing reduces head-of-line blocking during TLS handshakes on lossy mobile networks.",
      },
      {
        id: "P5",
        relevant: false,
        text:
          "Service Worker cache-first strategies speed up repeat navigation for static JavaScript bundles.",
      },
    ],
  },
];

export const BASICS_PRESETS = [
  {
    id: "asymmetric-q-vs-p",
    label: "Asymmetric Q → P vs P → P",
    query: "symptoms of vitamin d deficiency in adults",
    peerQuery: "signs an adult is low on vitamin d",
    passages: [
      {
        id: "P1",
        relevant: true,
        text:
          "[R] Adults lacking sufficient vitamin D frequently report persistent fatigue, bone ache, muscle weakness, and mood changes during winter months when sunlight exposure drops.",
      },
      {
        id: "P2",
        relevant: true,
        text:
          "[R] Low serum 25-hydroxyvitamin D levels can manifest clinically as osteomalacia, proximal muscle soreness, and heightened susceptibility to stress fractures.",
      },
      {
        id: "P3",
        relevant: false,
        text:
          "[D] Vitamin C acts as a water-soluble antioxidant essential for collagen synthesis and dietary non-heme iron absorption in citrus fruits.",
      },
      {
        id: "P4",
        relevant: false,
        text:
          "[D] Daily sunscreen with SPF 30 blocks UVB radiation to protect keratinocytes from ultraviolet DNA damage.",
      },
      {
        id: "P5",
        relevant: false,
        text:
          "[D] Vitamin B12 deficiency commonly triggers megaloblastic anemia and tingling paresthesia in the extremities.",
      },
    ],
  },
  {
    id: "length-norm-sensitivity",
    label: "Length & Norm Sensitivity",
    query: "minimum TLS version required for HTTP/2",
    peerQuery: "which TLS protocol version does HTTP/2 mandate",
    passages: [
      {
        id: "P1",
        relevant: true,
        text:
          "[R] RFC 9113 requires TLS 1.2 or higher with AEAD cipher suites for HTTP/2 over TLS.",
      },
      {
        id: "P2",
        relevant: false,
        text:
          "[D] Modern web servers expose configuration flags for TLS session tickets, ALPN negotiation, OCSP stapling, HTTP/2 multiplexing, HPACK header compression, flow-control windows, keepalive timeouts, cipher preference order, certificate chains, and gzip compression levels across production edge proxies.",
      },
      {
        id: "P3",
        relevant: false,
        text:
          "[D] QUIC replaces TCP with UDP transport streams in HTTP/3 to avoid transport head-of-line blocking.",
      },
      {
        id: "P4",
        relevant: false,
        text:
          "[D] Let's Encrypt ACME clients automate domain-validated X.509 certificate renewal every 60 days.",
      },
      {
        id: "P5",
        relevant: false,
        text:
          "[D] CORS preflight OPTIONS requests check Access-Control-Allow-Methods before cross-origin writes.",
      },
    ],
  },
  {
    id: "pooling-ablation",
    label: "Mean vs CLS Pooling",
    query: "how does lithium-ion battery thermal runaway start",
    peerQuery: "what triggers thermal runaway inside a lithium battery",
    passages: [
      {
        id: "P1",
        relevant: true,
        text:
          "[R] Internal short circuits or overcharging decompose the solid-electrolyte interphase around 80 to 120 degrees Celsius, releasing exothermic oxygen and flammable carbonate gases in a self-reinforcing loop.",
      },
      {
        id: "P2",
        relevant: false,
        text:
          "[D] Lithium-iron-phosphate cathode packs trade lower volumetric energy density for higher thermal stability and longer cycle life in stationary grid storage.",
      },
      {
        id: "P3",
        relevant: false,
        text:
          "[D] Fast DC chargers taper current above 80 percent state of charge to reduce lithium plating on graphite anodes.",
      },
      {
        id: "P4",
        relevant: false,
        text:
          "[D] Hydrometallurgical recycling recovers cobalt and nickel sulfates from shredded spent battery black mass.",
      },
      {
        id: "P5",
        relevant: false,
        text:
          "[D] Lead-acid starter batteries deliver high cold-cranking amps using sulfuric acid electrolyte.",
      },
    ],
  },
];

export const PRACTICAL_BENCHMARK_PRESETS = [
  {
    id: "msmarco-dev-mix",
    label: "MS MARCO Mixed Retrieval (6 Queries)",
    queries: [
      {
        id: "Q1",
        query: "what temperature kills salmonella in chicken",
        selected: true,
        candidates: [
          {
            id: "P1",
            relevant: true,
            text:
              "Cooking poultry to an internal temperature of 165 degrees Fahrenheit (74 degrees Celsius) measured at the thickest part destroys Salmonella and Campylobacter bacteria.",
          },
          {
            id: "P2",
            relevant: false,
            text:
              "Refrigerating raw chicken below 40 degrees Fahrenheit slows bacterial growth until you are ready to marinate or roast it.",
          },
          {
            id: "P3",
            relevant: false,
            text:
              "Brining chicken breasts in a four percent salt solution improves moisture retention during high-heat grilling.",
          },
          {
            id: "P4",
            relevant: false,
            text:
              "Washing raw poultry under a kitchen faucet splashes contaminated droplets onto nearby countertops.",
          },
          {
            id: "P5",
            relevant: false,
            text:
              "Medium-rare beef steaks are typically pulled from the pan at 130 to 135 degrees Fahrenheit.",
          },
        ],
      },
      {
        id: "Q2",
        query: "why is the sky blue during daytime",
        selected: true,
        candidates: [
          {
            id: "P1",
            relevant: true,
            text:
              "Rayleigh scattering by nitrogen and oxygen molecules scatters shorter blue wavelengths of sunlight far more strongly in all directions than longer red wavelengths.",
          },
          {
            id: "P2",
            relevant: false,
            text:
              "Sunsets appear crimson when sunlight traverses a thicker slice of atmosphere, scattering blue light away before it reaches the observer.",
          },
          {
            id: "P3",
            relevant: false,
            text:
              "Stratospheric ozone absorbs ultraviolet-B radiation between 20 and 30 kilometers above sea level.",
          },
          {
            id: "P4",
            relevant: false,
            text:
              "Cloud droplets scatter all visible wavelengths nearly equally via Mie scattering, making cumulus clouds look white.",
          },
          {
            id: "P5",
            relevant: false,
            text:
              "Ocean water looks turquoise in shallow reefs due to selective red-light absorption and white sand reflection.",
          },
        ],
      },
      {
        id: "Q3",
        query: "how to fix git detached head without losing commits",
        selected: true,
        candidates: [
          {
            id: "P1",
            relevant: true,
            text:
              "Create a branch at your current commit with git checkout -b rescue-branch (or git switch -c rescue-branch) before switching back to main so the orphan commits stay reachable.",
          },
          {
            id: "P2",
            relevant: false,
            text:
              "Running git reset --hard HEAD discards uncommitted modifications in your working tree and staging area.",
          },
          {
            id: "P3",
            relevant: false,
            text:
              "Git rebase replays local feature commits sequentially onto an updated upstream base branch.",
          },
          {
            id: "P4",
            relevant: false,
            text:
              "A shallow clone with --depth 1 downloads only the latest snapshot without full commit history.",
          },
          {
            id: "P5",
            relevant: false,
            text:
              "Git stash temporarily saves dirty tracked edits onto a stack while you switch tasks.",
          },
        ],
      },
      {
        id: "Q4",
        query: "difference between TCP and UDP for video streaming",
        selected: true,
        candidates: [
          {
            id: "P1",
            relevant: true,
            text:
              "UDP skips connection handshakes and retransmission stalls so live video packets arrive with minimal jitter, whereas TCP guarantees ordered delivery at the cost of head-of-line latency.",
          },
          {
            id: "P2",
            relevant: false,
            text:
              "HLS and DASH split recorded video into short HTTP segments served over CDN edge caches.",
          },
          {
            id: "P3",
            relevant: false,
            text:
              "AV1 and H.265 codecs compress 4K video frames at lower bitrates than legacy H.264 profiles.",
          },
          {
            id: "P4",
            relevant: false,
            text:
              "DNS translates human-readable domain names into IPv4 or IPv6 addresses over port 53.",
          },
          {
            id: "P5",
            relevant: false,
            text:
              "BGP routing tables advertise autonomous system prefixes across internet exchange points.",
          },
        ],
      },
      {
        id: "Q5",
        query: "can dogs eat xylitol artificial sweetener",
        selected: true,
        candidates: [
          {
            id: "P1",
            relevant: true,
            text:
              "Xylitol is dangerously toxic to dogs even in small amounts because it triggers rapid insulin release, life-threatening hypoglycemia, and acute liver failure.",
          },
          {
            id: "P2",
            relevant: false,
            text:
              "Sugar-free chewing gum often uses sorbitol or xylitol to prevent dental cavities in humans.",
          },
          {
            id: "P3",
            relevant: false,
            text:
              "Plain unsweetened peanut butter without birch-sugar additives is commonly used to stuff dog enrichment toys.",
          },
          {
            id: "P4",
            relevant: false,
            text:
              "Chocolate contains theobromine, a methylxanthine stimulant that dogs metabolize slowly.",
          },
          {
            id: "P5",
            relevant: false,
            text:
              "Routine veterinary dental cleanings remove tartar buildup under general anesthesia.",
          },
        ],
      },
      {
        id: "Q6",
        query: "what does HTTP 429 Too Many Requests mean",
        selected: true,
        candidates: [
          {
            id: "P1",
            relevant: true,
            text:
              "HTTP 429 indicates the client exceeded the server's rate-limiting quota in a given time window; clients should inspect the Retry-After header and apply exponential backoff.",
          },
          {
            id: "P2",
            relevant: false,
            text:
              "HTTP 503 Service Unavailable means an origin server is temporarily overloaded or down for maintenance.",
          },
          {
            id: "P3",
            relevant: false,
            text: "HTTP 401 Unauthorized signals missing or expired authentication credentials.",
          },
          {
            id: "P4",
            relevant: false,
            text:
              "HTTP 304 Not Modified tells the browser its cached ETag resource is still fresh.",
          },
          {
            id: "P5",
            relevant: false,
            text: "HTTP 206 Partial Content delivers byte ranges for resumable file downloads.",
          },
        ],
      },
    ],
  },
  {
    id: "saas-docs",
    label: "Developer Docs & Billing (4 Queries)",
    queries: [
      {
        id: "D1",
        query: "how to rotate leaked API keys without downtime",
        selected: true,
        candidates: [
          {
            id: "P1",
            relevant: true,
            text:
              "Issue a secondary secret key, deploy services with the new credential, verify traffic on the new key ID, and only then revoke the compromised primary token.",
          },
          {
            id: "P2",
            relevant: false,
            text: "API requests must include an Authorization: Bearer header over HTTPS.",
          },
          {
            id: "P3",
            relevant: false,
            text:
              "Webhook payloads are signed with HMAC-SHA256 using your endpoint signing secret.",
          },
          {
            id: "P4",
            relevant: false,
            text: "Audit logs retain admin permission changes for 365 days in JSON Lines format.",
          },
          {
            id: "P5",
            relevant: false,
            text: "SAML 2.0 single sign-on maps identity provider groups to workspace roles.",
          },
        ],
      },
      {
        id: "D2",
        query: "why did invoice prorate after adding seats mid month",
        selected: true,
        candidates: [
          {
            id: "P1",
            relevant: true,
            text:
              "Mid-cycle seat upgrades generate a prorated charge proportional to the remaining days in the current billing period, reconciled on your next statement.",
          },
          {
            id: "P2",
            relevant: false,
            text: "Annual subscriptions receive a 20 percent discount compared to monthly billing.",
          },
          {
            id: "P3",
            relevant: false,
            text: "VAT tax exemption certificates can be uploaded in the Billing Settings tab.",
          },
          {
            id: "P4",
            relevant: false,
            text:
              "Failed credit card renewals retry three times over seven days before pausing exports.",
          },
          {
            id: "P5",
            relevant: false,
            text: "Archived users do not count toward active seat licenses.",
          },
        ],
      },
      {
        id: "D3",
        query: "vector index dimension mismatch error 768 vs 384",
        selected: true,
        candidates: [
          {
            id: "P1",
            relevant: true,
            text:
              "Every document and query stored in a vector collection must come from the same embedding model; querying a 384-d MiniLM index with 768-d DistilBERT vectors throws a dimension mismatch.",
          },
          {
            id: "P2",
            relevant: false,
            text:
              "HNSW graph indexes trade extra RAM for sub-millisecond approximate nearest neighbor lookup.",
          },
          {
            id: "P3",
            relevant: false,
            text: "Product quantization compresses float32 vectors to reduce memory bandwidth.",
          },
          {
            id: "P4",
            relevant: false,
            text:
              "Metadata pre-filtering narrows candidate IDs by tenant_id before similarity scoring.",
          },
          {
            id: "P5",
            relevant: false,
            text:
              "Batch upserts of 100 records minimize network round trips during initial backfill.",
          },
        ],
      },
      {
        id: "D4",
        query: "offline caching models without filling browser quota",
        selected: true,
        candidates: [
          {
            id: "P1",
            relevant: true,
            text:
              "Let Transformers.js store model weights once in transformers-cache and have the Service Worker serve them via caches.match() without duplicating multi-megabyte ONNX blobs.",
          },
          {
            id: "P2",
            relevant: false,
            text:
              "Navigator.storage.estimate() returns approximate origin usage and quota in bytes.",
          },
          {
            id: "P3",
            relevant: false,
            text:
              "IndexedDB stores structured JavaScript objects asynchronously across page reloads.",
          },
          {
            id: "P4",
            relevant: false,
            text:
              "Cross-origin isolation headers enable SharedArrayBuffer for multi-threaded WASM.",
          },
          {
            id: "P5",
            relevant: false,
            text: "Content-visibility: auto defers offscreen layout work in long catalogue grids.",
          },
        ],
      },
    ],
  },
];

export const WILD_PROBES = [
  {
    id: "vocab-mismatch",
    label: "1 · Vocabulary Mismatch",
    category: "Bi-encoder Strength",
    query: "how to stop a car safely on black ice",
    relevant:
      "Ease off the accelerator, avoid slamming the brakes, and steer gently into the direction of a skid until tires regain traction on frozen pavement.",
    trap:
      "Black ice hockey pucks freeze solid before NHL games to reduce bouncing across the rink.",
    note:
      "Zero shared content words with 'car', 'stop', or 'safely' in Relevant; Trap repeats 'black ice'. Tests semantic recall vs lexical overlap.",
  },
  {
    id: "length-dilution",
    label: "2 · Length Dilution (Norm)",
    category: "Length & Norm Sensitivity",
    query: "does caffeine dehydrate you",
    relevant:
      "Moderate daily coffee or tea intake hydrates similarly to water; mild diuretic effects occur mainly at very high doses above 500 mg.",
    trap:
      "Coffee roasting profiles span light Nordic cinnamon roasts through medium city roasts and dark French roasts, shaping crema thickness, espresso extraction pressure, burr grinder particle uniformity, pour-over bloom timing, water mineral alkalinity, ceramic dripper heat retention, cafe milk microfoam texture, and decaffeination solvent methods across specialty coffee bars worldwide.",
    note:
      "Trap floods 50+ coffee tokens to dilute or inflate unnormalized dot products while L2-normalized cosine should resist topical padding.",
  },
  {
    id: "negation-trap",
    label: "3 · Negation Blindspot",
    category: "Bi-encoder Blindspot",
    query: "is ibuprofen safe during third trimester pregnancy",
    relevant:
      "Medical guidelines advise avoiding ibuprofen and other NSAIDs after 20 to 30 weeks of pregnancy because they can cause fetal kidney issues and premature ductus arteriosus closure.",
    trap:
      "Ibuprofen is completely safe and recommended as the preferred daily painkiller throughout the third trimester of pregnancy.",
    note:
      "Both texts share 'ibuprofen', 'safe', 'third trimester', and 'pregnancy'. Bag-of-embeddings mean pooling often ranks the dangerous opposite close.",
  },
  {
    id: "entity-swap",
    label: "4 · Entity / Role Swap",
    category: "Bi-encoder Blindspot",
    query: "did PostgreSQL acquire Citus Data or did Citus acquire PostgreSQL",
    relevant:
      "Microsoft acquired Citus Data, the company behind the distributed Citus extension for PostgreSQL, in January 2019.",
    trap:
      "Citus Data acquired PostgreSQL Global Development Group in January 2019 to privatize the open-source database license.",
    note:
      "Identical entity tokens in swapped subject/object roles produce nearly identical mean-pooled vectors.",
  },
  {
    id: "bm25-bait",
    label: "5 · Keyword Stuffing Bait",
    category: "Semantic vs BM25",
    query: "why do cats knead blankets with their paws",
    relevant:
      "Adult felines rhythmically press soft surfaces as a leftover nursing reflex from kittenhood that signals comfort, relaxation, and scent marking.",
    trap:
      "Cats knead blankets with paws: why cats knead, paws on blankets, cat kneading paws blanket behavior guide.",
    note:
      "Trap repeats every single query keyword; Relevant uses paraphrases ('felines', 'press soft surfaces', 'kittenhood').",
  },
  {
    id: "tail-cutoff",
    label: "6 · 512-Token Tail Cutoff",
    category: "Context Window Limit",
    query: "exact default TCP port for Redis server",
    relevant: `${
      "Redis supports pipelining, pub/sub channels, Lua scripting, streams, sorted sets, hyperloglog counters, RDB snapshots, and AOF persistence across cluster shards. "
        .repeat(31)
    }The default Redis server TCP port is 6379.`,
    trap: "Memcached listens by default on TCP and UDP port 11211 for in-memory key-value caching.",
    note:
      "Answer ('6379') sits past token 512 in Relevant! DistilBertModel truncates at 512 WordPiece tokens, hiding the tail answer.",
  },
];

export const MULTIMODEL_PRESETS = [
  {
    id: "negation-rerank",
    label: "Negation & Safety Rerank",
    query: "can you put aluminum foil inside a microwave oven",
    documents: [
      {
        id: "D1",
        relevant: false,
        trapNote: "Polarity flip (claims safe)",
        text:
          "Aluminum foil can safely wrap leftovers inside any standard kitchen microwave oven for faster reheating.",
      },
      {
        id: "D2",
        relevant: true,
        trapNote: "True answer (explains arcing risk)",
        text:
          "Crumpled or sharp-edged aluminum foil reflects microwaves and concentrates electric fields, causing sparks and arcing fires inside a microwave cavity.",
      },
      {
        id: "D3",
        relevant: false,
        trapNote: "Wrong appliance (convection oven)",
        text:
          "Heavy-duty aluminum foil lines baking sheets in conventional radiant ovens to catch drips during roasting.",
      },
      {
        id: "D4",
        relevant: false,
        trapNote: "Keyword bait (microwave + foil)",
        text:
          "Microwave oven aluminum foil guide: foil, microwave, oven wattage, defrost settings, and turntable size.",
      },
      {
        id: "D5",
        relevant: false,
        trapNote: "Unrelated container",
        text:
          "Borosilicate glass bowls handle rapid thermal transitions from refrigerator storage to reheating.",
      },
      {
        id: "D6",
        relevant: false,
        trapNote: "Unrelated physics",
        text:
          "Magnetrons generate 2.45 GHz electromagnetic waves that excite polar water molecules in food.",
      },
    ],
  },
  {
    id: "role-swap-rerank",
    label: "Cause vs Effect Swap",
    query: "does high inflation cause central banks to raise or cut interest rates",
    documents: [
      {
        id: "D1",
        relevant: false,
        trapNote: "Opposite policy prescription",
        text:
          "When inflation runs far above target, central banks aggressively cut benchmark interest rates to zero to cool consumer demand.",
      },
      {
        id: "D2",
        relevant: true,
        trapNote: "True monetary policy mechanism",
        text:
          "Central banks raise policy interest rates during high inflation to increase borrowing costs, slow credit expansion, and bring price growth back toward target.",
      },
      {
        id: "D3",
        relevant: false,
        trapNote: "Different regime (recession/deflation)",
        text:
          "During deflationary recessions, monetary policymakers lower overnight lending rates and purchase bonds to stimulate hiring.",
      },
      {
        id: "D4",
        relevant: false,
        trapNote: "Background definition",
        text:
          "The Consumer Price Index tracks weighted monthly price changes across housing, groceries, energy, and healthcare.",
      },
      {
        id: "D5",
        relevant: false,
        trapNote: "Keyword overlap",
        text:
          "Central bank interest rate announcements move treasury yields and foreign exchange pairs within milliseconds.",
      },
      {
        id: "D6",
        relevant: false,
        trapNote: "Unrelated",
        text:
          "Commercial banks maintain reserve balances at the central clearing facility to settle interbank wires.",
      },
    ],
  },
  {
    id: "code-bug-rerank",
    label: "SQL Injection Prevention",
    query: "does parameterized SQL prevent injection better than string escaping",
    documents: [
      {
        id: "D1",
        relevant: false,
        trapNote: "Inverted security advice",
        text:
          "Concatenating user strings with manual quote replacement prevents SQL injection more reliably than prepared parameterized statements.",
      },
      {
        id: "D2",
        relevant: true,
        trapNote: "True OWASP recommendation",
        text:
          "Parameterized queries (prepared statements) keep SQL syntax and user data strictly separated in the database driver, preventing injection regardless of quotes or encoding tricks.",
      },
      {
        id: "D3",
        relevant: false,
        trapNote: "Unrelated SQL optimization",
        text:
          "Composite B-tree indexes accelerate multi-column WHERE and ORDER BY clauses on large relational tables.",
      },
      {
        id: "D4",
        relevant: false,
        trapNote: "Keyword stuffing bait",
        text:
          "SQL injection prevention escaping parameterized SQL query string database security checklist.",
      },
      {
        id: "D5",
        relevant: false,
        trapNote: "Unrelated",
        text:
          "Connection pooling reuses open TCP sockets to PostgreSQL across concurrent API workers.",
      },
      {
        id: "D6",
        relevant: false,
        trapNote: "Unrelated",
        text:
          "Read replicas scale analytical SELECT queries away from the primary transactional node.",
      },
    ],
  },
  {
    id: "msmarco-bio-rerank",
    label: "Arteries vs Veins Direction",
    query: "do arteries carry blood away from or toward the heart",
    documents: [
      {
        id: "D1",
        relevant: false,
        trapNote: "Swapped artery/vein direction",
        text:
          "Arteries always carry deoxygenated blood from body tissues back toward the heart, whereas veins pump blood away from the ventricles.",
      },
      {
        id: "D2",
        relevant: true,
        trapNote: "True anatomy definition",
        text:
          "Arteries carry blood away from the heart under high pressure—most carry oxygenated blood except the pulmonary artery—while veins return blood toward the heart.",
      },
      {
        id: "D3",
        relevant: false,
        trapNote: "Capillary exchange",
        text:
          "Thin-walled capillaries allow oxygen, nutrients, and carbon dioxide to diffuse between blood plasma and surrounding cells.",
      },
      {
        id: "D4",
        relevant: false,
        trapNote: "Keyword overlap",
        text:
          "Coronary artery calcium scoring measures calcified plaque in vessels supplying the heart muscle.",
      },
      {
        id: "D5",
        relevant: false,
        trapNote: "Unrelated",
        text:
          "Heart valves open and close passively in response to pressure gradients across the four chambers.",
      },
      {
        id: "D6",
        relevant: false,
        trapNote: "Unrelated",
        text:
          "Red blood cells contain iron-rich hemoglobin proteins that bind oxygen in alveolar capillaries.",
      },
    ],
  },
];
