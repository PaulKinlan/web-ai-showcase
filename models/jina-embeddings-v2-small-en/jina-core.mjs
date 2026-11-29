// Pure, browser-free math, vector inspection, 2D PCA, clustering, needle placement,
// RFC 4180 ragged-safe CSV parsing, formula-safe CSV/JSON export, and curated presets
// for jinaai/jina-embeddings-v2-small-en (Apache-2.0, 33M-param JinaBERT + ALiBi + GEGLU).
//
// Grounding (HF config.json + Xenova/jina-embeddings-v2-small-en live Chrome verification):
// - Upstream model: jinaai/jina-embeddings-v2-small-en (Apache-2.0)
// - ONNX repo:      Xenova/jina-embeddings-v2-small-en (onnx/model_quantized.onnx, 32.77 MB)
// - Task:           feature-extraction (mean pooling + L2 normalize -> [1, 512], zero task prefixes)
// - Topology:       4 layers, 8 heads, hidden_size=512, intermediate_size=2048 (GEGLU), ALiBi, 8,192 trained ctx
// - Measured WASM:  128..4,096 tokens pass cleanly in Chrome WASM q8 (10 ms short, 6,059 ms @ 4,096 tok);
//                   6,144/8,192 tokens exceed single-thread WASM heap (ORT error 75016480), so worker caps at 4,096.

export const UPSTREAM_MODEL = "jinaai/jina-embeddings-v2-small-en";
export const ONNX_REPO = "Xenova/jina-embeddings-v2-small-en";
export const ONNX_FILE = "onnx/model_quantized.onnx";
export const TASK = "feature-extraction";
export const LICENSE = "apache-2.0";
export const LICENSE_SPDX = "Apache-2.0";
export const ARCHITECTURE = "JinaBertForMaskedLM (4 layers, 8 heads, GEGLU, ALiBi)";
export const POOLING = "mean";
export const EMBEDDING_DIM = 512;
export const MAX_CONTEXT_TOKENS = 8192;
export const WASM_MEASURED_CEILING = 4096;
export const BERT_BASELINE_TOKENS = 512;
export const VOCAB_SIZE = 30528;
export const NUM_LAYERS = 4;
export const NUM_HEADS = 8;
export const INTERMEDIATE_SIZE = 2048;
export const PARAM_COUNT_M = 33;
export const WASM_DTYPE = "q8";
export const WASM_BYTES = 32_765_276;
export const WASM_SIZE_MB = 32.77;
export const CLS_TOKEN_ID = 101;
export const SEP_TOKEN_ID = 102;

// Live headless Chrome CPU WASM q8 measurements collected during build verification.
export const MEASURED_SHORT_WARM_MS = 10;
export const MEASURED_SCALING_MS = {
  128: 69,
  256: 141,
  512: 311,
  1024: 754,
  2048: 1932,
  4096: 6059,
};
export const MEASURED_WASM_OVERFLOW_ERROR = "75016480";

// Stage 2 Multi-Model partner: MS MARCO MiniLM Cross-Encoder (22.7 MB q8 WASM -> 55.5 MB combined).
export const RERANKER_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2";
export const RERANKER_DTYPE = "q8";
export const RERANKER_SIZE_MB = 22.7;
export const RERANKER_BYTES = 23_143_499;
export const RERANKER_LICENSE = "apache-2.0";
export const COMBINED_PIPELINE_MB = 55.5;

/** Count non-finite values (NaN / Infinity) in an array or typed array. */
export function countNonFinite(vec) {
  let bad = 0;
  if (!vec) return 0;
  for (let i = 0; i < vec.length; i++) {
    if (!Number.isFinite(vec[i])) bad += 1;
  }
  return bad;
}

/** Euclidean L2 norm of a numeric vector. */
export function l2Norm(vec) {
  let sum = 0;
  for (let i = 0; i < vec.length; i++) {
    const v = Number(vec[i]);
    if (Number.isFinite(v)) sum += v * v;
  }
  return Math.sqrt(sum);
}

/** Return an L2-normalized Float32Array copy plus original norm. Zero vectors stay zero. */
export function l2Normalize(vec) {
  const n = vec.length;
  const out = new Float32Array(n);
  const norm = l2Norm(vec);
  if (norm <= 0 || !Number.isFinite(norm)) {
    return { vector: out, norm: 0 };
  }
  for (let i = 0; i < n; i++) {
    const v = Number(vec[i]);
    out[i] = Number.isFinite(v) ? v / norm : 0;
  }
  return { vector: out, norm };
}

/** Cosine similarity between two equal-length vectors. */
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
  return denom > 0 ? Math.max(-1, Math.min(1, dot / denom)) : 0;
}

/** Symmetric N×N cosine similarity matrix. */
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

/**
 * Summarize a 512-d embedding vector including real NaN count, min/max/mean/std,
 * L2 norm, near-zero density, top magnitude dimensions, and 16-bin histogram.
 */
export function summarizeVector(vec, topN = 6, numBins = 16) {
  const n = vec?.length || 0;
  if (n === 0) {
    return {
      dim: 0,
      l2: 0,
      l1: 0,
      min: 0,
      max: 0,
      mean: 0,
      std: 0,
      nanCount: 0,
      nearZeroPct: 0,
      topDims: [],
      histogram: new Array(numBins).fill(0),
      histMin: -0.2,
      histMax: 0.2,
    };
  }
  let min = Infinity;
  let max = -Infinity;
  let sum = 0;
  let sq = 0;
  let l1 = 0;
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
    l1 += Math.abs(raw);
    if (Math.abs(raw) < 0.01) nearZero += 1;
    indexed.push({ index: i, value: raw, abs: Math.abs(raw) });
  }
  const valid = Math.max(1, n - nanCount);
  const mean = sum / valid;
  const variance = Math.max(0, sq / valid - mean * mean);
  indexed.sort((a, b) => b.abs - a.abs);

  const histMin = Number.isFinite(min) ? min : -0.2;
  const histMax = Number.isFinite(max) && max > histMin ? max : histMin + 0.2;
  const span = histMax - histMin;
  const histogram = new Array(numBins).fill(0);
  for (let i = 0; i < n; i++) {
    const raw = vec[i];
    if (!Number.isFinite(raw)) continue;
    const bin = Math.max(0, Math.min(numBins - 1, Math.floor(((raw - histMin) / span) * numBins)));
    histogram[bin] += 1;
  }

  return {
    dim: n,
    l2: Math.sqrt(sq),
    l1,
    min: Number.isFinite(min) ? min : 0,
    max: Number.isFinite(max) ? max : 0,
    mean,
    std: Math.sqrt(variance),
    nanCount,
    nearZeroPct: Math.round((nearZero / valid) * 100),
    topDims: indexed.slice(0, topN),
    histogram,
    histMin,
    histMax,
  };
}

/** Rank candidate items by cosine similarity to a query embedding. */
export function rankByQuery(queryVec, docVecs, items = null) {
  const rows = docVecs.map((vec, index) => ({
    index,
    score: cosineSimilarity(queryVec, vec),
    item: items ? items[index] : null,
  }));
  rows.sort((a, b) => (b.score - a.score) || (a.index - b.index));
  return rows.map((row, idx) => ({ ...row, rank: idx + 1 }));
}

/** Measure target document rank and margin above highest-scoring distractor. */
export function computeNeedleMetrics(ranked, targetIndex) {
  if (!ranked || ranked.length === 0) {
    return { topHit: false, targetRank: 0, targetScore: 0, bestDistractorScore: 0, margin: 0 };
  }
  const targetRow = ranked.find((r) => r.index === targetIndex) || ranked[0];
  const distractors = ranked.filter((r) => r.index !== targetIndex);
  const bestDistractorScore = distractors.length ? distractors[0].score : 0;
  return {
    topHit: ranked[0].index === targetIndex,
    targetRank: targetRow.rank,
    targetScore: targetRow.score,
    bestDistractorScore,
    margin: targetRow.score - bestDistractorScore,
  };
}

/**
 * Connected-component semantic clustering at cosine >= threshold.
 * Returns { threshold, clusters, duplicatePairs, uniqueCount, duplicateCount, itemClusterIds }.
 */
export function clusterByCosine(items, vectors, threshold = 0.85) {
  const n = Math.min(items.length, vectors.length);
  const tau = Math.max(-1, Math.min(1, Number(threshold)));
  const parent = Array.from({ length: n }, (_, i) => i);
  const find = (x) => (parent[x] === x ? x : (parent[x] = find(parent[x])));
  const unite = (a, b) => {
    const ra = find(a);
    const rb = find(b);
    if (ra !== rb) parent[Math.max(ra, rb)] = Math.min(ra, rb);
  };

  const duplicatePairs = [];
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      const score = cosineSimilarity(vectors[i], vectors[j]);
      if (score >= tau) {
        unite(i, j);
        duplicatePairs.push({ i, j, score, a: items[i], b: items[j] });
      }
    }
  }
  duplicatePairs.sort((a, b) => (b.score - a.score) || (a.i - b.i) || (a.j - b.j));

  const groups = new Map();
  for (let i = 0; i < n; i++) {
    const root = find(i);
    if (!groups.has(root)) groups.set(root, []);
    groups.get(root).push(i);
  }

  const clusters = [];
  const itemClusterIds = new Array(n).fill(0);
  let clusterId = 1;
  for (const memberIndices of groups.values()) {
    memberIndices.forEach((idx) => {
      itemClusterIds[idx] = clusterId;
    });
    clusters.push({
      clusterId,
      size: memberIndices.length,
      memberIndices,
      representative: items[memberIndices[0]],
    });
    clusterId += 1;
  }
  clusters.sort((a, b) => (b.size - a.size) || (a.clusterId - b.clusterId));

  return {
    threshold: tau,
    clusters,
    duplicatePairs,
    uniqueCount: clusters.length,
    duplicateCount: Math.max(0, n - clusters.length),
    itemClusterIds,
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

/** Project an out-of-sample vector into an existing 2D PCA basis. */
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

/** Pair Stage 1 ALiBi dense rankings with Stage 2 MS MARCO cross-encoder rerank results. */
export function computeRankShifts(stage1Shortlist, stage2Results) {
  const n = stage1Shortlist.length;
  if (n === 0) {
    return { rows: [], spearman: 1, top1Changed: false, maxPromotion: 0, maxDemotion: 0 };
  }
  const s2Rank = new Map();
  const s2Data = new Map();
  stage2Results.forEach((res, pos) => {
    s2Rank.set(res.idx, pos + 1);
    s2Data.set(res.idx, res);
  });

  const rows = stage1Shortlist.map((cand, sIdx) => {
    const stage1Rank = sIdx + 1;
    const stage2Rank = s2Rank.get(sIdx) ?? stage1Rank;
    const s2 = s2Data.get(sIdx) || { logit: 0, prob: 0, lexical: 0 };
    const rankDelta = stage1Rank - stage2Rank;
    return {
      shortlistIndex: sIdx,
      corpusIndex: cand.index,
      id: cand.item?.id ?? `DOC-${cand.index + 1}`,
      title: cand.item?.title ?? `Document ${cand.index + 1}`,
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
  return {
    rows,
    spearman: Math.max(-1, Math.min(1, spearman)),
    top1Changed,
    maxPromotion,
    maxDemotion,
  };
}

/** Quick heuristic token estimate (~1.33x word count) when tokenizer is not yet loaded. */
export function estimateTokens(text) {
  const words = String(text ?? "").trim().split(/\s+/).filter(Boolean).length;
  return words === 0 ? 0 : Math.max(1, Math.round(words * 1.33));
}

/** Insert a needle sentence into a haystack at fractional position (0..1). */
export function buildNeedleDocument(fillerSentences, needle, positionFrac = 0.65) {
  const filler = (fillerSentences || []).map((s) => String(s).trim()).filter(Boolean);
  const cleanNeedle = String(needle ?? "").trim();
  const frac = Math.max(0, Math.min(1, Number(positionFrac)));
  const insertAt = Math.max(0, Math.min(filler.length, Math.round(frac * filler.length)));
  const sentences = [...filler.slice(0, insertAt), cleanNeedle, ...filler.slice(insertAt)].filter(
    Boolean,
  );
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
 * Ragged-safe RFC 4180 CSV parser.
 * Handles quoted fields, escaped quotes (""), embedded CR/LF inside quotes, and ragged row lengths.
 */
export function parseRfc4180Csv(rawText) {
  const src = String(rawText ?? "").replace(/^\uFEFF/, "");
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
  return rows.filter((r) => r.some((cell) => cell.trim() !== ""));
}

/**
 * Parse uploaded .csv (RFC 4180 ragged-safe), .json, .md, or .txt text into normalized
 * `{ id, title, text }` records. Throws an explicit error on empty or invalid structured uploads.
 */
export function parseUploadedDocuments(
  rawText,
  filename = "upload.txt",
  { splitBlocks = true } = {},
) {
  const name = String(filename || "upload.txt");
  const lower = name.toLowerCase();
  const baseName = name.replace(/\.[^.]+$/, "") || "upload";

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
      throw new Error(
        "JSON must be an array of strings/objects or contain a documents/passages/items array.",
      );
    }
    const items = [];
    arr.forEach((entry, idx) => {
      if (typeof entry === "string") {
        const clean = entry.trim();
        if (clean) {
          items.push({ id: `JSON-${idx + 1}`, title: `${baseName} #${idx + 1}`, text: clean });
        }
      } else if (entry && typeof entry === "object") {
        const body = String(
          entry.text ?? entry.body ?? entry.content ?? entry.passage ?? entry.document ?? "",
        ).trim();
        if (body) {
          items.push({
            id: String(entry.id || `JSON-${idx + 1}`),
            title: String(entry.title || entry.name || `${baseName} #${idx + 1}`),
            text: body,
          });
        }
      }
    });
    if (!items.length) throw new Error(`No non-empty documents found in ${name}.`);
    return items;
  }

  if (lower.endsWith(".csv")) {
    const rows = parseRfc4180Csv(rawText);
    if (rows.length === 0) throw new Error(`CSV file ${name} has no rows.`);
    const first = rows[0].map((c) => c.trim().toLowerCase());
    const textColNames = new Set([
      "text",
      "body",
      "content",
      "passage",
      "document",
      "clause",
      "description",
    ]);
    const titleColNames = new Set(["title", "name", "heading", "subject", "label"]);
    const idColNames = new Set(["id", "key", "doc_id"]);

    const hasHeader = first.some((h) =>
      textColNames.has(h) || titleColNames.has(h) || idColNames.has(h)
    );
    const dataRows = hasHeader ? rows.slice(1) : rows;
    if (dataRows.length === 0) {
      throw new Error(`CSV file ${name} has a header row but zero data rows.`);
    }

    const textIdx = hasHeader ? first.findIndex((h) => textColNames.has(h)) : -1;
    const titleIdx = hasHeader ? first.findIndex((h) => titleColNames.has(h)) : -1;
    const idIdx = hasHeader ? first.findIndex((h) => idColNames.has(h)) : -1;

    const items = [];
    dataRows.forEach((cols, rIdx) => {
      // Ragged rows may have fewer columns than header or extra trailing columns.
      const safeGet = (idx) => (idx >= 0 && idx < cols.length ? cols[idx].trim() : "");
      let text = textIdx >= 0 ? safeGet(textIdx) : "";
      if (!text) {
        const fallbackCols = cols
          .map((c, cIdx) => (cIdx === idIdx || cIdx === titleIdx ? "" : c.trim()))
          .filter(Boolean);
        text = fallbackCols.join(" — ") || (titleIdx >= 0 ? safeGet(titleIdx) : "") || safeGet(0);
      }
      if (!text) return;
      const id = (idIdx >= 0 ? safeGet(idIdx) : "") || `CSV-${rIdx + 1}`;
      const title = (titleIdx >= 0 ? safeGet(titleIdx) : "") || `${baseName} row ${rIdx + 1}`;
      items.push({ id, title, text });
    });
    if (!items.length) throw new Error(`No non-empty text cells found in ${name}.`);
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
    if (!items.length) throw new Error(`No non-empty sections found in ${name}.`);
    return items;
  }

  const text = String(rawText ?? "").replace(/\r\n/g, "\n").trim();
  if (!text) throw new Error(`File ${name} is empty.`);
  if (!splitBlocks) return [{ id: "TXT-1", title: baseName, text }];
  const blocks = text.split(/\n{2,}(?=\S)/).map((b) => b.trim()).filter(Boolean);
  if (blocks.length <= 1) return [{ id: "TXT-1", title: baseName, text }];
  return blocks.map((block, idx) => ({
    id: `TXT-${idx + 1}`,
    title: `${baseName} §${idx + 1}`,
    text: block,
  }));
}

/**
 * Formula-safe RFC 4180 CSV cell escaping.
 * Neutralizes leading formula characters (=, +, -, @, tab, CR) even after leading whitespace.
 */
export function escapeCsvCell(value) {
  let str = value == null ? "" : String(value);
  if (/^[\t\r\n ]*[=+\-@\t\r]/.test(str)) {
    str = `'${str}`;
  }
  if (/[",\r\n]/.test(str)) {
    return `"${str.replace(/"/g, '""')}"`;
  }
  return str;
}

/** Format row objects into formula-safe RFC 4180 CSV with explicit headers even on 0 rows. */
export function formatExportCsv(rows, columns) {
  const cols = Array.isArray(columns) ? columns : [];
  const header = cols.map((c) => escapeCsvCell(c)).join(",");
  const lines = [header];
  for (const row of rows || []) {
    lines.push(cols.map((c) => escapeCsvCell(row?.[c])).join(","));
  }
  return `${lines.join("\r\n")}\r\n`;
}

/** Format structured JSON export payload with upstreamModel provenance (STAGE_PATTERNS safe). */
export function formatExportJson(payload) {
  return JSON.stringify(
    {
      upstreamModel: UPSTREAM_MODEL,
      onnxRepo: ONNX_REPO,
      onnxFile: ONNX_FILE,
      license: LICENSE_SPDX,
      task: TASK,
      architecture: ARCHITECTURE,
      pooling: POOLING,
      dim: EMBEDDING_DIM,
      dtype: WASM_DTYPE,
      sizeMB: WASM_SIZE_MB,
      maxContextTokens: MAX_CONTEXT_TOKENS,
      wasmMeasuredCeiling: WASM_MEASURED_CEILING,
      ...payload,
    },
    null,
    2,
  );
}

// ── Curated Grounded Presets ─────────────────────────────────────────────────

export const OVERVIEW_PRESETS = [
  {
    id: "rfc-alibi",
    label: "Long technical RFC",
    query:
      "How does ALiBi let a 33M-parameter encoder score long RFCs without positional embeddings?",
    documents: [
      {
        id: "RFC-1",
        title: "RFC-9481 · ALiBi attention slopes",
        relevant: true,
        text:
          "Section 4.2 — Position Extrapolation via Linear Attention Biases (ALiBi). Standard BERT models allocate a fixed lookup table of 512 learned absolute position vectors, which fails past token 512. Jina Embeddings v2 Small EN drops positional embeddings altogether and adds a static, head-specific negative linear bias (-m * |i - j|) directly to query-key attention logits before softmax. Because each attention head receives a geometric slope m, short-range heads focus on adjacent tokens while long-range heads aggregate clauses thousands of tokens apart with zero new position parameters.",
      },
      {
        id: "RFC-2",
        title: "RFC-9481 · Symmetric GEGLU blocks",
        relevant: true,
        text:
          "Section 5.1 — Bidirectional Gated Linear Units (GEGLU). Across its 4 transformer layers (8 heads, 512 hidden dim), JinaBERT replaces the two-layer GELU MLP with a 2,048-wide gated linear projection split into value and GELU-activated gate branches. Mean pooling over non-padding token activations followed by L2 normalization yields a 512-dimensional unit vector in ~10–35 ms in WebAssembly without requiring task prefixes.",
      },
      {
        id: "RFC-3",
        title: "QUIC 0-RTT handshake replay",
        relevant: false,
        text:
          "QUIC allows clients with a cached session ticket to transmit 0-RTT application data in the first flight, though servers must reject non-idempotent requests unless replay protection tokens are verified.",
      },
      {
        id: "RFC-4",
        title: "BGP route flap dampening",
        relevant: false,
        text:
          "Border Gateway Protocol speakers suppress unstable prefixes when withdrawal and re-announcement penalties cross a suppress-limit threshold.",
      },
    ],
  },
  {
    id: "legal-clause",
    label: "Legal clause",
    query: "What is the vendor's aggregate liability cap for a data breach under this MSA?",
    documents: [
      {
        id: "LEG-1",
        title: "MSA §11.2 · Super-cap for security breach",
        relevant: true,
        text:
          "Section 11.2 (Limitation of Liability & Enhanced Security Cap). Except for breaches of Section 8 (Confidentiality) or Section 14 (Data Protection Addendum), either party's aggregate liability under this Master Services Agreement shall not exceed the total subscription fees paid by Customer in the twelve (12) months immediately preceding the event giving rise to the claim. For unauthorized disclosure of Customer Personal Data caused by Vendor's failure to maintain SOC 2 Type II encryption controls, Vendor's enhanced liability cap shall equal three times (3x) the annual fees paid or $1,500,000, whichever is greater.",
      },
      {
        id: "LEG-2",
        title: "MSA §9.4 · Auto-renewal notice",
        relevant: false,
        text:
          "Unless either party delivers written notice of non-renewal at least sixty (60) days before the end of the then-current subscription term, this Agreement automatically renews for successive twelve-month periods.",
      },
      {
        id: "LEG-3",
        title: "MSA §6.1 · Escrow source release",
        relevant: false,
        text:
          "Upon Provider's filing for bankruptcy or cessation of maintenance for more than thirty consecutive business days, the escrow agent shall release the deposited build scripts and source archives to Licensee.",
      },
      {
        id: "LEG-4",
        title: "Commercial lease force majeure",
        relevant: false,
        text:
          "Neither landlord nor tenant shall be liable for delays caused by flood, earthquake, or utility grid interruption, provided rent obligations continue unabated unless the premises are untenantable.",
      },
    ],
  },
  {
    id: "api-spec",
    label: "API spec",
    query: "How should webhook consumers verify the HMAC signature and avoid duplicate processing?",
    documents: [
      {
        id: "API-1",
        title: "Webhooks v3 · Signature & idempotency",
        relevant: true,
        text:
          "POST /v3/webhooks delivery contract. Every outbound webhook includes `X-Webhook-Signature: t=<unix_sec>,v1=<hex_hmac_sha256>` computed over `${t}.${rawBody}` using your endpoint signing secret, plus a stable `X-Idempotency-Key` UUID. Reject timestamps older than 300 seconds using constant-time digest comparison, return HTTP 200 within 5 seconds before running background work, and deduplicate retried deliveries by storing `X-Idempotency-Key` for 24 hours.",
      },
      {
        id: "API-2",
        title: "GraphQL cursor pagination",
        relevant: false,
        text:
          "Relay-style connections accept `first` and `after` opaque base64 cursors, returning `edges` and `pageInfo { hasNextPage, endCursor }` sorted deterministically by `(created_at, id)`.",
      },
      {
        id: "API-3",
        title: "OAuth 2.1 PKCE token exchange",
        relevant: false,
        text:
          "Public browser clients must generate a high-entropy `code_verifier` and transmit its SHA-256 `code_challenge` (`S256`) during the authorization request before exchanging the authorization code.",
      },
      {
        id: "API-4",
        title: "gRPC deadline propagation",
        relevant: false,
        text:
          "Clients set `grpc-timeout` metadata headers so downstream microservices abort orphaned RPCs once the caller's overall latency budget expires.",
      },
    ],
  },
  {
    id: "paraphrase-pair",
    label: "Near-duplicate paraphrase",
    query: "Can a buyer return an unopened appliance after three weeks and receive a full refund?",
    documents: [
      {
        id: "PAR-A",
        title: "Return policy (formal)",
        relevant: true,
        text:
          "Customers may return any undamaged household appliance within thirty calendar days of delivery for a 100% reimbursement to the original payment method, provided all factory seals and accessories are intact.",
      },
      {
        id: "PAR-B",
        title: "Return policy (paraphrase)",
        relevant: true,
        text:
          "If you send back an unopened kitchen or home device inside a one-month window after arrival with its box and parts complete, we will refund the full purchase price back to your card.",
      },
      {
        id: "PAR-C",
        title: "Extended warranty exclusion",
        relevant: false,
        text:
          "Manufacturer protection plans exclude cosmetic scratches, commercial restaurant usage, and power surges caused by ungrounded extension cords.",
      },
      {
        id: "PAR-D",
        title: "Cold-chain freight manifest",
        relevant: false,
        text:
          "Refrigerated pharmaceutical pallets must maintain telemetry logs between 2 °C and 8 °C across every customs handoff.",
      },
    ],
  },
];

// Shared ~1,120-token governance preamble so the first 512 tokens of long documents are identical!
export const SHARED_HANDBOOK_PREAMBLE = [
  "Northstar Cloud Platform — Engineering, Reliability & Security Governance Standard v4.2. This controlled handbook defines baseline operational controls across compute clusters, distributed object storage buckets, developer workstations, CI/CD release runners, and customer-facing edge APIs operated by Northstar Infrastructure Group across North America, Europe, and Asia-Pacific.",
  "Section 1: Scope, Ownership & Inventory Accountability. These requirements apply to all production clusters, staging sandboxes holding anonymized or synthetic customer records, CI/CD build agents, bastion hosts, and contractor environments. Each production microservice must register a named primary engineering owner, a secondary escalation rotation, a data classification tier, and an error-budget SLO in the internal service catalog prior to serving external customer traffic.",
  "Section 2: Identity, Hardware MFA & Ephemeral Credentials. Interactive access to production networks requires FIDO2 hardware-backed WebAuthn multi-factor authentication paired with short-lived OIDC workload certificates issued with an eight-hour maximum time-to-live. Shared administrative accounts, hardcoded service tokens, and long-lived static API keys are strictly prohibited across source repositories, environment templates, and container build layers.",
  "Section 3: Network Segmentation, Zero-Trust & Mutual TLS. All east-west microservice RPC traffic inside Kubernetes and bare-metal meshes must negotiate mutual TLS 1.3 with automated 24-hour SPIFFE/SPIRE leaf certificate rotation. Public ingress gateways enforce HSTS preloading, strict Content-Security-Policy headers with per-response nonces, DDoS rate limiting at the edge proxy, and egress allow-listing.",
  "Section 4: Structured Telemetry, Tracing & Immutable Audit Logs. Structured JSON logs must record distributed trace IDs, authenticated actor principals, HTTP method and status codes, and p95 latency histograms while scrubbing bearer tokens, session cookies, passwords, and raw payment card payloads. Security audit trails stream continuously to immutable append-only WORM object storage with mandatory 365-day retention and cryptographic tamper sealing.",
  "Section 5: Peer Review, Reproducible Builds & Canary Rollbacks. Production deployments require at least one independent peer code review, deterministic lockfile hash verification, hermetic SLSA provenance attestations, automated integration smoke suites, and progressive canary traffic shifting at 5%, 25%, and 100% increments guarded by automated latency and error-budget rollback gates.",
  "Section 6: Vulnerability Scanning & Patch SLAs. Automated dependency and container image scanners evaluate base layers, OS packages, and third-party libraries every twenty-four hours. Critical vulnerabilities (CVSS >= 9.0) must be patched and rolled out within 72 hours, high-severity vulnerabilities within 14 calendar days, and medium findings within 30 days unless a compensating WAF mitigation is approved.",
  "Section 7: Stateful Backups, Replication & Disaster Recovery. Stateful PostgreSQL clusters, Redis persistence volumes, and object stores execute encrypted incremental snapshots every four hours alongside cross-region asynchronous replication daily. Full restore drills are rehearsed quarterly against isolated recovery sandboxes with measured RTO and RPO timings signed off by infrastructure leadership.",
  "Section 8: Third-Party Subprocessors & Vendor Risk. External SaaS vendors and cloud subprocessors handling regulated customer datasets must maintain current SOC 2 Type II or ISO 27001 certifications, execute a formal Data Processing Addendum with standard contractual clauses, support SAML/OIDC single sign-on, and notify Northstar Security Operations within 24 hours of any confirmed data breach.",
  "Section 9: Workforce Readiness, Clean-Desk & Exception Governance. All engineers and operators complete secure coding, secrets hygiene, and blameless incident response tabletop exercises within thirty days of onboarding and annually thereafter. Temporary policy exceptions require written risk justification and compensating controls signed jointly by the VP of Engineering and Chief Information Security Officer for a maximum term of ninety days, tracked to expiration in the compliance ledger.",
  "Section 10: Physical Facilities, Media Sanitization & Asset Disposal. Colocation cages enforce dual-factor biometric and badge access logging, continuous CCTV retention for ninety days, and escorted vendor sign-in registers. Decommissioned solid-state drives and magnetic tapes undergo NIST SP 800-88 cryptographic erasure followed by witnessed physical shredding with serialized certificates of destruction archived by Procurement.",
  "Section 11: Customer Privacy, Data Minimization & Deletion SLAs. Telemetry pipelines anonymize client IP addresses within thirty days of ingestion and purge inactive trial tenant schemas automatically sixty days after subscription expiration. Verified GDPR and CCPA deletion requests propagate across primary databases and search indices within fourteen business days, excluding legally mandated tax ledger archives.",
  "Section 12: Document Control & Revision Governance. This standard is reviewed semiannually by the Architecture & Security Review Board. Printed copies are uncontrolled reference snapshots; engineers must consult the signed Git-backed governance portal for active regional addenda, escalation phone trees, and specialized hardware operating procedures appended below.",
].join("\n\n");

export const BASICS_PRESETS = [
  {
    id: "cryo-override",
    label: "1,200-tok Cryogenics Spec",
    query: "Who authorizes an emergency helium coolant purge and what is the required time window?",
    headerQuery: "How quickly must critical CVSS >= 9.0 vulnerabilities be patched?",
    documents: [
      {
        id: "DOC-A",
        shortLabel: "Cluster A · Standard Maintenance",
        text:
          `${SHARED_HANDBOOK_PREAMBLE}\n\nSection 10 — Routine Thermal Scheduling. Rack cooling fans in Zone A follow seasonal ambient curve adjustments. Preventive filter swaps occur on the first Tuesday of each month during low-traffic maintenance windows without interrupting compute workloads.`,
      },
      {
        id: "DOC-B",
        shortLabel: "Cluster B · Emergency Helium Purge (Needle)",
        text:
          `${SHARED_HANDBOOK_PREAMBLE}\n\nSection 10 — Emergency Helium Coolant Purge Protocol. If superconducting magnet pressure exceeds 18.4 bar, an emergency helium coolant purge requires simultaneous dual hardware-key authorization from the Cryogenics Duty Officer and Facility Safety Lead within 90 seconds before venting through stack valve V-14.`,
      },
      {
        id: "DOC-C",
        shortLabel: "Cluster C · Generator Fuel Reserve",
        text:
          `${SHARED_HANDBOOK_PREAMBLE}\n\nSection 10 — Diesel Backup Autonomy. On-site underground tanks store 72 hours of ultra-low-sulfur diesel for N+2 standby generators. Fuel polishing runs biweekly and automated load-bank tests verify transfer switches every quarter.`,
      },
      {
        id: "DOC-D",
        shortLabel: "Cluster D · Optical Fiber Diversity",
        text:
          `${SHARED_HANDBOOK_PREAMBLE}\n\nSection 10 — Metro Dark Fiber Paths. Dual 400G DWDM carrier circuits exit the building through physically separated north and south concrete conduits so a single street trench cut cannot isolate both WAN uplinks.`,
      },
    ],
    targetIndex: 1,
  },
  {
    id: "payroll-key",
    label: "1,200-tok Audit Addendum",
    query: "Why did the payroll database backup fail during the restore drill?",
    headerQuery: "What MFA and certificate TTL rules apply to production interactive access?",
    documents: [
      {
        id: "AUD-1",
        shortLabel: "Audit §A · Badge Access Audit",
        text:
          `${SHARED_HANDBOOK_PREAMBLE}\n\nSection 10 — Physical Badge Reconciliation. Quarterly badge audits confirmed 100% deactivation of departed contractor credentials within four hours of HR termination notice across all three regional offices.`,
      },
      {
        id: "AUD-2",
        shortLabel: "Audit §B · Payroll KMS Restore Failure (Needle)",
        text:
          `${SHARED_HANDBOOK_PREAMBLE}\n\nSection 10 — Restore Drill Exception Finding. During Tuesday's disaster recovery exercise, the payroll database backup failed to restore because the envelope KMS encryption key had been rotated without updating the offline recovery runbook manifest.`,
      },
      {
        id: "AUD-3",
        shortLabel: "Audit §C · Laptop Disk Encryption",
        text:
          `${SHARED_HANDBOOK_PREAMBLE}\n\nSection 10 — Endpoint MDM Posture. Device management telemetry verified FileVault and BitLocker full-disk encryption across 100% of corporate laptops with escrow recovery keys stored in the security vault.`,
      },
      {
        id: "AUD-4",
        shortLabel: "Audit §D · Billing Webhook Latency",
        text:
          `${SHARED_HANDBOOK_PREAMBLE}\n\nSection 10 — Payment Webhook SLA. Invoice settlement callbacks achieved 99.98% delivery within 1.2 seconds p95 across the fiscal quarter with zero unacknowledged dead-letter messages.`,
      },
    ],
    targetIndex: 1,
  },
];

export const CORPUS_PRESETS = [
  {
    id: "tech-handbook",
    label: "Technical Handbook Corpus (8 docs)",
    threshold: 0.86,
    query: "How do we recover from a rotated KMS key blocking database backup restores?",
    documents: [
      {
        id: "HB-01",
        title: "Database Backup & KMS Key Recovery Runbook",
        text: `${
          SHARED_HANDBOOK_PREAMBLE.slice(0, 950)
        }\n\nRunbook DB-402: When a PostgreSQL snapshot fails decryption after KMS key rotation, fetch the historical key ARN from the immutable recovery ledger, bind the read-only restore role, and replay WAL segments up to the target timestamp.`,
      },
      {
        id: "HB-02",
        title: "Database Backup & KMS Recovery (Legacy Wiki Copy)",
        text: `${
          SHARED_HANDBOOK_PREAMBLE.slice(0, 950)
        }\n\nLegacy Mirror DB-402: If a PostgreSQL snapshot fails decryption following KMS rotation, retrieve the prior key ARN from the recovery ledger, attach the restore IAM role, and replay WAL logs to the target point in time.`,
      },
      {
        id: "HB-03",
        title: "Zero-Downtime TLS Certificate Rotation",
        text:
          "Edge ingress proxies reload X.509 leaf certificates atomically via SDS gRPC streams every 12 hours without dropping active HTTP/2 or QUIC connections. OCSP stapling responses are refreshed 4 hours prior to expiry.",
      },
      {
        id: "HB-04",
        title: "TLS Rotation Procedure (Ops Mirror)",
        text:
          "Edge load balancers hot-swap X.509 certificates over SDS streams twice daily with zero connection resets on active HTTP/2 or QUIC clients, refreshing stapled OCSP proofs four hours ahead of expiration.",
      },
      {
        id: "HB-05",
        title: "Kubernetes Pod Disruption Budgets",
        text:
          "Stateless API deployments declare minAvailable: 80% PodDisruptionBudgets and topologySpreadConstraints across three availability zones so voluntary node drains never drop regional capacity below SLA.",
      },
      {
        id: "HB-06",
        title: "Browser ONNX Cache Storage Hygiene",
        text:
          "Transformers.js caches downloaded ONNX weights in the transformers-cache Cache Storage bucket. Service workers should match existing cache entries directly rather than duplicating multi-megabyte blobs into a second cache.",
      },
      {
        id: "HB-07",
        title: "Webhook HMAC Replay Protection",
        text:
          "Consumers validate X-Webhook-Signature using constant-time SHA-256 HMAC verification and reject requests whose Unix timestamp skews by more than 300 seconds, persisting idempotency keys for 24 hours.",
      },
      {
        id: "HB-08",
        title: "Incident Commander Escalation Checklist",
        text:
          "Within 10 minutes of a Sev-1 page, declare an incident channel, assign communications and engineering leads, freeze non-essential deploys, and publish customer status updates every 30 minutes.",
      },
    ],
  },
  {
    id: "cloud-faq",
    label: "Developer Docs & FAQs (6 docs)",
    threshold: 0.84,
    query: "How do I run ALiBi embeddings in a browser Web Worker without freezing UI clicks?",
    documents: [
      {
        id: "FAQ-1",
        title: "Off-main-thread Web Worker embeddings",
        text:
          "Instantiate a module Web Worker that imports Transformers.js and queues embed calls in strict FIFO order. The UI stays responsive under 50 ms INP while WASM executes forward passes in the background.",
      },
      {
        id: "FAQ-2",
        title: "Keeping UI responsive during local WASM inference",
        text:
          "Move ONNX Runtime Web sessions into a dedicated module Web Worker with sequential request queuing so user typing, scrolling, and button clicks never block on synchronous WASM tensor compute.",
      },
      {
        id: "FAQ-3",
        title: "ALiBi 8,192-token context vs 512-token BERT",
        text:
          "Unlike BERT's fixed 512 learned position vectors, ALiBi applies linear attention distance penalties so Jina Embeddings v2 Small EN handles long documents up to 8,192 trained tokens (4,096 safe in browser WASM).",
      },
      {
        id: "FAQ-4",
        title: "Formula-safe CSV exports",
        text:
          "Prefix cells matching leading spreadsheet formula triggers (=, +, -, @, tab, CR) with an apostrophe before RFC 4180 quoting so Excel and Google Sheets never evaluate untrusted formulas.",
      },
      {
        id: "FAQ-5",
        title: "Cross-encoder reranking stage",
        text:
          "Retrieve top-K candidate documents quickly with 512-d bi-encoder vectors, then pass (query, passage) pairs through MS MARCO MiniLM Cross-Encoder to refine ranking via full cross-attention.",
      },
      {
        id: "FAQ-6",
        title: "Postgres HOT update optimization",
        text:
          "Avoid creating secondary B-tree indexes on frequently mutated status columns so PostgreSQL can perform Heap-Only Tuple updates within the same page without index write amplification.",
      },
    ],
  },
];

export const WILD_NEEDLE_PRESETS = [
  {
    id: "substation-trip",
    label: "Substation Telemetry Report (~1,050 tok)",
    query: "What caused transformer T-4B to trip offline during the storm?",
    needle:
      "ROOT CAUSE EVENT: Differential relay tripped transformer T-4B offline at 02:14 UTC after moisture ingress corroded the nitrogen-blanket pressure transducer on bushing C.",
    filler: [
      "Regional Grid Operations — Autumn Substation Inspection & Telemetry Summary.",
      "Line crews completed infrared thermography scans across all twelve 138 kV bays before sunset.",
      "Ambient temperature hovered near 14 degrees Celsius with steady coastal gusts from the northwest.",
      "Primary busbar joints measured within normal resistance bands below 18 micro-ohms.",
      "Battery bank float voltages remained stable at 132.4 volts DC inside the control house.",
      "SCADA polling intervals stayed at 250 milliseconds across both redundant fiber rings.",
      "Breaker SF6 gas density gauges were logged by handheld barcode scanners at every pad.",
      "Oil dissolved-gas analysis samples from banks T-1A and T-2A showed zero acetylene traces.",
      "Vegetation management teams cleared overhanging alder branches along the eastern fence line.",
      "Perimeter security cameras passed automated night-vision calibration checks.",
      "Lightning arrestor surge counters showed zero activations on feeder circuits 4 through 9.",
      "Harmonic distortion analyzers recorded total voltage THD under 1.7 percent at peak load.",
      "Automatic tap changers executed fourteen routine voltage-regulation steps overnight.",
      "Station service backup generators ran a 30-minute unloaded exercise test without alarms.",
      "Grounding grid continuity probes confirmed step-and-touch potentials well below IEEE 80 limits.",
      "Control cabinet desiccant breathers were replaced on switchgear lineups North-1 and North-2.",
      "Operator shift handoff notes documented normal reactive power compensation from capacitor bank C-3.",
      "Microwave telemetry backhaul maintained a 48 dB fade margin despite heavy rain.",
      "Protective relay firmware hashes matched the approved NERC CIP baseline inventory.",
      "Cooling fan stage-two contactors cycled cleanly during midday ambient warmth.",
      "Oil containment sump pumps tested dry with float switches free of debris.",
      "Arc-flash boundary labels on medium-voltage cubicles were verified legible and intact.",
      "Synchronous condenser bearing temperatures held steady at 58 degrees Celsius.",
      "Substation revenue meters synchronized within 400 nanoseconds of GPS disciplined oscillators.",
      "Emergency spill kits and insulated rescue hooks were inspected inside bay three.",
      "Transformer radiator fins were pressure-washed earlier in the quarter to preserve airflow.",
      "DC ground-fault detectors reported >100 kilo-ohms isolation on both positive and negative rails.",
      "Teleprotection pilot-wire channels showed zero CRC errors across the 48-hour window.",
      "Standby HVAC units in the relay room kept humidity below 42 percent relative.",
      "Maintenance supervisors scheduled routine insulator silicone coating for next spring.",
      "Distribution reclosers along feeder 11 logged two momentary tree-contact clears.",
      "Voltage regulator bypass switches were padlocked in their normal operating positions.",
      "Diesel day-tank level sensors reported 96 percent capacity prior to shift change.",
      "Acoustic partial-discharge sensors mounted on tank walls stayed at background noise floors.",
      "Operations engineers archived raw COMTRADE waveform captures to long-term storage.",
      "Regional dispatchers balanced tie-line flows smoothly ahead of morning commuter ramp.",
      "Circuit breaker trip coil current traces remained symmetrical across all three phases.",
      "Substation yard gravel drainage ditches cleared standing rainwater within twenty minutes.",
      "Capacitor bank fuse links passed binocular visual inspection from the perimeter walkway.",
      "Optical current transducers on bus section B reported zero drift against reference meters.",
      "Emergency diesel fuel transfer pump primed cleanly during automated weekly self-test.",
      "Control house fire suppression cylinders verified full hydrostatic pressure on analog gauges.",
      "Remote terminal unit watchdog timers stayed quiet with zero unsolicited reboots overnight.",
      "Surge diverter leakage current monitors registered steady microampere baselines.",
      "Switchyard floodlight photocells switched off cleanly at 06:42 local sunrise.",
      "Fence intrusion vibration sensors calibrated cleanly along the southern access gate.",
      "Motor-operated disconnect switches completed stroke-time checks inside 4.2 seconds.",
      "Oil-to-air heat exchanger pumps alternated lead-lag duty cycles without bearing noise.",
      "Substation key-interlock Kirk schemes matched the approved switching order diagram.",
      "Telecom battery charger ripple voltage remained under 30 millivolts peak-to-peak.",
      "Station transformer neutral grounding resistor continuity tested within 0.2 ohms.",
      "Ice-detection optical sensors on overhead buswork remained inactive in mild air.",
      "Digital fault recorder storage partitions maintained 74 percent free capacity.",
      "Substation grounding copper pigtails were verified tight on every steel lattice leg.",
      "Weather station anemometer cups spun freely while logging 19-knot peak gusts.",
      "Field technicians uploaded signed inspection checklists to the asset database before departure.",
      "Relay panel terminal blocks showed zero thermal hotspots under handheld camera sweeps.",
      "Bus differential CT secondary shorting blocks were locked in normal service positions.",
      "Backup satellite telemetry link passed automated heartbeat polling at midnight.",
      "Portable earthing clamps and insulated hot-sticks were stowed inside heated lockers.",
      "Regional grid frequency held tightly between 59.98 Hz and 60.02 Hz through the night.",
      "All substation maintenance tags were reconciled and cleared prior to shift handover.",
    ],
    distractors: [
      {
        id: "DIST-SOLAR",
        title: "Utility Solar Inverter Firmware Notes",
        text:
          "Grid-forming solar inverters update droop frequency parameters over Modbus TCP so microgrids stabilize voltage within 40 milliseconds of islanding events.",
      },
      {
        id: "DIST-HYDRO",
        title: "Hydroelectric Spillway Gate Calibration",
        text:
          "Spring snowmelt schedules adjust radial spillway gate openings in 5-centimeter increments to protect downstream salmon spawning beds.",
      },
    ],
  },
  {
    id: "maritime-log",
    label: "Cargo Vessel Engineering Log (~1,050 tok)",
    query: "Why did auxiliary starboard generator #2 shut down mid-voyage?",
    needle:
      "MACHINERY INCIDENT: Auxiliary starboard generator #2 tripped on high jacket-water temperature after a cracked rubber impeller starved its seawater plate cooler.",
    filler: [
      "MV Pacific Horizon — Daily Engine Room & Deck Operations Logbook.",
      "Vessel departed berth 14 at 05:30 local time under calm harbor swell and light easterly wind.",
      "Main propulsion slow-speed diesel maintained 92 RPM on low-sulfur marine gas oil.",
      "Fuel oil purifiers operated continuously with bowl sludge discharge every 120 minutes.",
      "Stern tube sealing oil head tank levels remained steady with zero emulsification.",
      "Freshwater reverse-osmosis evaporators produced 28 metric tons of potable water.",
      "Steering gear hydraulic pumps alternated duty cycles cleanly across both rudder rams.",
      "Bridge ECDIS charts and AIS transponders synchronized smoothly with satellite GPS.",
      "Reefer container monitoring racks logged all 64 plugged units within setpoint tolerances.",
      "Ballast water UV treatment reactors verified full lamp intensity during departure de-ballasting.",
      "Exhaust gas scrubber wash-water pH monitors held steady above regulatory minimums.",
      "Main air compressors topped starting air receivers up to 30 bar automatically.",
      "Oily water separator bilge monitor recorded <5 ppm discharge compliance throughout watch.",
      "Lubricating oil duplex filters showed minimal differential pressure across both cartridges.",
      "Deck cranes were secured with sea-fastening turnbuckles prior to clearing the breakwater.",
      "Fire main jockey pump maintained 7.2 bar standby pressure along weather-deck hydrants.",
      "Cold-storage provision rooms held minus 20 degrees Celsius for frozen stores.",
      "Boiler feedwater chemical dosing kept alkalinity and sulfite residuals on target.",
      "Turbocharger water-washing cycle completed cleanly at reduced shaft power.",
      "Shaft generator frequency converter stabilized 60 Hz busbars during open-ocean cruise.",
      "Emergency battery locker hydrometers confirmed full specific gravity across all cells.",
      "Lifeboat davit limit switches and release hooks were greased during weekly safety rounds.",
      "Navigation radar magnetron hours and ARPA target tracking checked normal at dusk.",
      "Accommodation HVAC chilled-water loop ran smoothly at 6.5 degrees Celsius supply.",
      "Incinerator refractory lining passed visual borescope check prior to port arrival.",
      "Anchor windlass brake linings were measured with ample margin above wear limits.",
      "Crankcase oil mist detectors calibrated cleanly across all six main cylinders.",
      "Fuel bunker flowmeters tallied daily consumption within 0.4 percent of noon-report figures.",
      "Engine control room alarm printer logged routine watch-keeper deadman acknowledgments.",
      "Bow thruster variable-frequency drive cooling fans ran vibration-free during standby.",
      "Galley exhaust hood grease traps and CO2 suppression pins passed weekly inspection.",
      "Freshwater hydrophore pressure switch cycled smoothly between 3.2 and 4.5 bar.",
      "Deck scupper plugs were stowed once outer harbor pilot disembarked safely.",
      "Radio officer logged weekly GMDSS DSC distress test acknowledgement from coast station.",
      "Chief engineer reviewed upcoming dry-dock hull coating schedule with superintendent.",
      "All watertight bulkhead doors remained closed and indicated green on the bridge panel.",
      "Stern thruster tunnel anode inspections were scheduled for the next calm-water anchorage.",
      "Fuel oil viscosity controllers held steady at 12.5 centistokes entering the high-pressure pumps.",
      "Auxiliary boiler safety relief valves passed manual easing-gear lift verification.",
      "Engine room crane limit switches and brake pads tested clean before cylinder cover overhaul.",
      "Freshwater mineralizer cartridge differential pressure stayed inside manufacturer limits.",
      "Bridge wing gyrocompass repeaters matched the master ring-laser gyro within 0.1 degree.",
      "Cargo hold bilge high-level float alarms were tested individually by the third engineer.",
      "Exhaust economizer soot-blowing sequence ran on schedule after clearing coastal waters.",
      "Sea-chest strainers on the port cooling intake were cleaned and pressure-tested tight.",
      "Main engine cylinder liner cooling jackets maintained uniform 81 degrees Celsius outlet.",
      "Emergency fire pump primed from dry suction within twenty-two seconds during drill.",
      "Sewage treatment biological aeration blowers held steady dissolved-oxygen levels.",
      "Deck winch hydraulic oil samples showed zero water contamination in crackle testing.",
      "Voyage data recorder microphone capsules passed automated bridge audio diagnostics.",
      "Provision crane wire ropes were lubricated with marine-grade calcium sulfonate grease.",
      "Engine room ventilation supply fans balanced cabin overpressure cleanly at 22 Pascals.",
      "Steering compartment emergency rudder-angle indicator aligned smoothly with helm commands.",
      "Fuel oil settling tank drain cocks were checked for water separation every four hours.",
      "Main switchboard insulation resistance gauges read over 50 mega-ohms on 440V buses.",
      "Lifejacket strobes and immersion suit zippers in crew muster lockers passed inspection.",
      "Inert gas deck water seal maintained steady positive pressure across cargo manifolds.",
      "Shipboard potable water chlorine residual tests met port health authority standards.",
      "Propeller shaft earthing brush tension and slip-ring contact were cleaned during watch.",
      "Daily noon soundings confirmed zero unexpected ingress in ballast and void spaces.",
      "Bridge echo sounder transducer logged clean depth contours across the continental shelf.",
      "Machinery space logbook entries were countersigned by the master prior to midnight watch.",
    ],
    distractors: [
      {
        id: "DIST-PORT",
        title: "Container Crane Optical Alignment",
        text:
          "Ship-to-shore gantry cranes rely on laser anti-collision sensors and spreader twistlock interlocks when hoisting 40-foot containers in crosswinds.",
      },
      {
        id: "DIST-WEATHER",
        title: "North Atlantic Route Weather Brief",
        text:
          "Barometric troughs deepening east of Newfoundland shift great-circle shipping lanes southward by 180 nautical miles to avoid 7-meter beam seas.",
      },
    ],
  },
];

const MULTIMODEL_SHARED_INTRO =
  "Northstar Cloud Platform — Distributed Architecture & Browser AI Operations Reference. Engineers follow these architecture decision records (ADRs) when designing stateful services, consensus failover paths, and offline-first web applications across production clusters.";

export const MULTIMODEL_PRESETS = [
  {
    id: "long-arch-retrieval",
    label: "Architecture ADRs (8 docs)",
    query: "How do we prevent split-brain writes when a primary region loses quorum?",
    documents: [
      {
        id: "ARC-1",
        title: "ADR-19 · Fencing Tokens & Epoch Leases",
        relevant: true,
        text:
          `${MULTIMODEL_SHARED_INTRO}\n\nWhen a primary database region loses Raft quorum during a network partition, the storage engine rejects stale writes using monotonically increasing fencing tokens issued by the lease coordinator. Before committing any page mutation, the storage node verifies that the writer's fencing epoch is >= the highest seen epoch, guaranteeing old isolated primaries cannot corrupt state after healing.`,
      },
      {
        id: "ARC-2",
        title: "ADR-14 · Multi-Region Read Replica Routing",
        relevant: false,
        text:
          `${MULTIMODEL_SHARED_INTRO}\n\nCross-ocean asynchronous read replicas lag by 80–220 ms behind the primary region during high write bursts. Sticky session cookies carrying the client's last committed log sequence number (LSN) route immediate post-update reads back to the regional primary while letting dashboard analytics read from replicas.`,
      },
      {
        id: "ARC-3",
        title: "ADR-22 · Quorum Loss & Partition Recovery",
        relevant: true,
        text:
          `${MULTIMODEL_SHARED_INTRO}\n\nDuring a regional fiber cut, surviving nodes in the majority partition elect a new Raft term leader within 1.5 seconds. Clients retry idempotent mutations against the new leader while partitioned minority nodes enter read-only fencing mode until log catch-up completes.`,
      },
      {
        id: "ARC-4",
        title: "ADR-08 · Salted Partition Keys",
        relevant: false,
        text:
          `${MULTIMODEL_SHARED_INTRO}\n\nHigh-cardinality write hotspots on single tenant IDs are mitigated by appending a deterministic 4-bit hash salt (0..15) to partition keys and merging scatter-gather reads at the query router without altering primary consensus behavior.`,
      },
      {
        id: "ARC-5",
        title: "ADR-11 · PgBouncer Transaction Pooling",
        relevant: false,
        text:
          "PgBouncer in transaction pooling mode multiplexes 10,000 client sockets across 120 backend PostgreSQL connections, forbidding session-level prepared statements unless protocol-level named statement caching is enabled.",
      },
      {
        id: "ARC-6",
        title: "ADR-16 · Arrow Flight Columnar Export",
        relevant: false,
        text:
          "Analytical Parquet exports stream columnar Apache Arrow record batches over gRPC Flight streams without row-wise serialization overhead.",
      },
      {
        id: "ARC-7",
        title: "ADR-25 · Browser OPFS Worker Persistence",
        relevant: false,
        text:
          "Web Workers persist local SQLite WAL databases inside the Origin Private File System using createSyncAccessHandle() for synchronous non-blocking disk writes.",
      },
      {
        id: "ARC-8",
        title: "ADR-27 · CSS View Transitions Opt-in",
        relevant: false,
        text:
          "Adding @view-transition { navigation: auto } inside prefers-reduced-motion: no-preference enables smooth cross-document page transitions in supporting browsers.",
      },
    ],
  },
  {
    id: "browser-ai-ops",
    label: "Web AI Operations Corpus (8 docs)",
    query: "Why must a service worker avoid caching ONNX model blobs twice?",
    documents: [
      {
        id: "WEB-1",
        title: "WA-07 · Single-Copy Model Caching",
        relevant: true,
        text:
          `${MULTIMODEL_SHARED_INTRO}\n\nTransformers.js stores downloaded ONNX files inside the transformers-cache Cache Storage bucket. A service worker must serve model requests via caches.match() across all caches and only cache the app shell and library JS itself—double-storing multi-megabyte ONNX weights pushes the origin past its storage quota and causes the browser to evict everything.`,
      },
      {
        id: "WEB-2",
        title: "WA-11 · Resumable Range & SHA-256 Verification",
        relevant: true,
        text:
          `${MULTIMODEL_SHARED_INTRO}\n\nLarge model weights use HTTP Range requests with strong ETag If-Range checks, persist chunks in IndexedDB, and verify WebCrypto SHA-256 digests against the Git-LFS OID before marking a model ready.`,
      },
      {
        id: "WEB-3",
        title: "WA-03 · WebGPU Adapter Probe Fallback",
        relevant: false,
        text:
          `${MULTIMODEL_SHARED_INTRO}\n\nNever infer WebGPU availability from navigator.gpu alone; always await navigator.gpu.requestAdapter() and fall back cleanly to WASM or render an explicit needs-WebGPU message.`,
      },
      {
        id: "WEB-4",
        title: "WA-09 · Worker FIFO Serialization",
        relevant: false,
        text:
          "Web Workers serialize ONNX Runtime Web calls through a strict FIFO promise queue with monotonic disposeEpoch guards so releasing a model never flashes stale errors.",
      },
      {
        id: "WEB-5",
        title: "WA-12 · COOP/COEP Cross-Origin Isolation",
        relevant: false,
        text:
          "Serving Cross-Origin-Opener-Policy: same-origin and Cross-Origin-Embedder-Policy: require-corp unlocks SharedArrayBuffer for multi-threaded WASM SIMD pools.",
      },
      {
        id: "WEB-6",
        title: "WA-15 · HiDPI Canvas Backing Store",
        relevant: false,
        text:
          "Multiply CSS layout width and height by devicePixelRatio and call ctx.setTransform(dpr, 0, 0, dpr, 0, 0) so scatter plots remain crisp on Retina displays.",
      },
      {
        id: "WEB-7",
        title: "WA-18 · Keyboard Focus Ring Contrast",
        relevant: false,
        text:
          "Ensure focus-visible outlines meet 3:1 non-text contrast and interactive buttons satisfy >=44x44px hit targets across desktop and mobile viewports.",
      },
      {
        id: "WEB-8",
        title: "WA-21 · Formula-Safe CSV Escaping",
        relevant: false,
        text:
          "Neutralize leading =, +, -, @, tab, and carriage return triggers in exported CSV cells before applying RFC 4180 double-quote escaping.",
      },
    ],
  },
];
