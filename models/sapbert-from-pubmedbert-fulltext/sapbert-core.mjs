// Pure, side-effect-free domain logic for cambridgeltl/SapBERT-from-PubMedBERT-fulltext
// (Xenova/SapBERT-from-PubMedBERT-fulltext, Apache-2.0, 109.5M params, 12-layer BertModel,
// 768-d [CLS] token self-alignment biomedical entity embeddings).
//
// Verified Live on Hugging Face (?blobs=true):
//   onnx/model_quantized.onnx : 110,083,279 B (110.08 MB)
//   tokenizer.json            :     706,024 B (0.71 MB)
//   config.json               :         658 B
//   tokenizer_config.json     :         425 B
//   special_tokens_map.json   :         125 B
//   First-visit download      : 110,790,511 B (110.79 MB decimal)
//   config.json               : architectures=["BertModel"], model_type="bert", hidden_size=768,
//                               num_hidden_layers=12, num_attention_heads=12, intermediate_size=3072,
//                               max_position_embeddings=512, vocab_size=30522
//   tokenizer_config.json     : do_lower_case=true, do_basic_tokenize=true, tokenizer_class="BertTokenizer"
//   tokenizer.json            : [PAD]=0, [UNK]=1, [CLS]=2, [SEP]=3, [MASK]=4
//   Model card pooling        : [CLS] embedding of last hidden layer (pooling="cls", normalize=true)
//   Model card max_length     : 25 (entity-name snippet) vs 512 (full BertModel max_position_embeddings)
//
// Stage 1 Multi-Model Extractor (reusing ../biomedical-ner/worker.js):
//   onnx-community/biomedical-ner-all-ONNX (d4data/biomedical-ner-all, Apache-2.0, q8 WASM,
//   onnx/model_quantized.onnx = 67,002,983 B = 67.00 MB, total w/ tok+cfg = 67,722,557 B = 67.72 MB;
//   combined weights = 177.09 MB / 178.51 MB first visit).

export const UPSTREAM_MODEL = "cambridgeltl/SapBERT-from-PubMedBERT-fulltext";
export const ONNX_REPO = "Xenova/SapBERT-from-PubMedBERT-fulltext";
export const ONNX_FILE = "onnx/model_quantized.onnx";
export const WASM_BYTES = 110_083_279;
export const TOKENIZER_BYTES = 706_024;
export const CONFIG_BYTES = 658 + 425 + 125; // 1,208 B
export const WASM_TOTAL_BYTES = WASM_BYTES + TOKENIZER_BYTES + CONFIG_BYTES; // 110,790,511 B
export const WASM_SIZE_MB = 110.79;
export const WASM_DTYPE = "q8";
export const TASK = "feature-extraction";
export const HF_PIPELINE_TAG = "feature-extraction";
export const LICENSE = "apache-2.0";
export const LICENSE_SPDX = "Apache-2.0";
export const ARCHITECTURE =
  "BertModel (PubMedBERT-fulltext, 12 layers, 12 heads, 768 hidden, 3,072 FFN, 30,522 uncased WordPiece)";
export const PARAM_COUNT_M = 109.5;
export const EMBEDDING_DIM = 768;
export const VOCAB_SIZE = 30522;
export const MAX_POSITION_EMBEDDINGS = 512;
export const ENTITY_MAX_SEQ = 25;
export const FULL_MAX_SEQ = 512;
export const POOLING = "cls";
export const DO_LOWER_CASE = true;
export const PAD_TOKEN_ID = 0; // [PAD]
export const UNK_TOKEN_ID = 1; // [UNK]
export const CLS_TOKEN_ID = 2; // [CLS]
export const SEP_TOKEN_ID = 3; // [SEP]
export const MASK_TOKEN_ID = 4; // [MASK]

// Stage 1 Biomedical NER metadata (reusing ../biomedical-ner/worker.js)
export const STAGE1_UPSTREAM = "d4data/biomedical-ner-all";
export const STAGE1_REPO = "onnx-community/biomedical-ner-all-ONNX";
export const STAGE1_ONNX_BYTES = 67_002_983;
export const STAGE1_SIZE_MB = 67.00;
export const STAGE1_FIRST_VISIT_BYTES = 67_722_557;
export const STAGE1_FIRST_VISIT_MB = 67.72;
export const STAGE1_DTYPE = "q8";
export const STAGE1_LICENSE = "Apache-2.0";
export const COMBINED_WEIGHTS_MB = 177.09;
export const COMBINED_FIRST_VISIT_MB = 178.51;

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

/** Summarize distribution + 16-bin histogram of a 768-d embedding vector. */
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

/** Link one query mention against a UMLS concept dictionary (returning top-K + margin). */
export function linkMentionToConcepts(mentionVec, conceptVecs, concepts, topK = 3) {
  const ranked = rankByReference(mentionVec, conceptVecs, concepts);
  const top1 = ranked[0] || null;
  const top2 = ranked[1] || null;
  const margin = top1 && top2 ? top1.score - top2.score : top1 ? top1.score : 0;
  return {
    top1,
    top2,
    margin,
    topK: ranked.slice(0, Math.max(1, topK)),
    ranked,
  };
}

/** Evaluate UMLS synonym normalization accuracy, MRR, margin, and threshold coverage. */
export function evaluateEntityLinkingBatch(mentionResults, threshold = 0.6) {
  const list = Array.isArray(mentionResults) ? mentionResults : [];
  let evalTotal = 0;
  let top1Correct = 0;
  let rrSum = 0;
  let matchedCount = 0;
  let top1ScoreSum = 0;
  let marginSum = 0;

  for (const r of list) {
    const top1Score = r.top1?.score ?? 0;
    top1ScoreSum += top1Score;
    marginSum += r.margin ?? 0;
    if (top1Score >= threshold) matchedCount += 1;

    const goldCui = String(r.goldCui || "").trim();
    if (goldCui) {
      evalTotal += 1;
      const hitIdx = (r.ranked || []).findIndex((cand) => cand.item?.cui === goldCui);
      if (hitIdx === 0) top1Correct += 1;
      if (hitIdx >= 0) rrSum += 1 / (hitIdx + 1);
    }
  }

  return {
    total: list.length,
    matchedCount,
    autoLinkRate: list.length ? (matchedCount / list.length) * 100 : 0,
    evalTotal,
    top1Acc: evalTotal ? (top1Correct / evalTotal) * 100 : null,
    mrr: evalTotal ? rrSum / evalTotal : null,
    meanTop1Score: list.length ? top1ScoreSum / list.length : 0,
    meanMargin: list.length ? marginSum / list.length : 0,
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

/** Compute separation margin: mean(synonym cosines) - mean(distractor cosines). */
export function computeSeparationMargin(rankedEntries) {
  let synSum = 0;
  let synN = 0;
  let distSum = 0;
  let distN = 0;
  for (const r of rankedEntries || []) {
    if (r.item?.synonym) {
      synSum += r.score;
      synN += 1;
    } else {
      distSum += r.score;
      distN += 1;
    }
  }
  const synMean = synN ? synSum / synN : 0;
  const distMean = distN ? distSum / distN : 0;
  return { synMean, distMean, margin: synMean - distMean };
}

/** Mean Reciprocal Rank@K and Recall@K over ranked entries carrying `item.synonym`. */
export function computeSynonymRetrievalStats(rankedEntries, k = 5) {
  const slice = (rankedEntries || []).slice(0, k);
  let rr = 0;
  let hits = 0;
  let totalSyn = 0;
  for (const r of rankedEntries || []) {
    if (r.item?.synonym) totalSyn += 1;
  }
  for (let i = 0; i < slice.length; i++) {
    if (slice[i].item?.synonym) {
      if (rr === 0) rr = 1 / (i + 1);
      hits += 1;
    }
  }
  const top1Hit = Boolean(rankedEntries?.[0]?.item?.synonym);
  const precisionAtK = slice.length ? hits / slice.length : 0;
  const recallAtK = totalSyn ? hits / totalSyn : 0;
  return { rr, top1Hit, hits, totalSyn, precisionAtK, recallAtK };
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

/** Estimate memory/disk footprint for storing N 768-d UMLS concept vectors. */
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

// ── Stage 1 Biomedical NER + Stage 2 SapBERT UMLS Linking Helpers ────────────

const LINKABLE_NER_TYPES = new Set([
  "Disease_disorder",
  "Sign_symptom",
  "Medication",
  "Diagnostic_procedure",
  "Therapeutic_procedure",
  "Biological_structure",
  "Lab_value",
]);

/** Deduplicate and filter Stage 1 Biomedical NER spans into linkable clinical mentions. */
export function selectLinkableNerSpans(spans, { includeAllTypes = false, minScore = 0.4 } = {}) {
  const list = Array.isArray(spans) ? spans : [];
  const seen = new Set();
  const selected = [];
  for (const s of list) {
    const text = String(s?.text ?? "").trim();
    if (!text) continue;
    const score = Number(s?.score ?? 0);
    if (score < minScore) continue;
    if (!includeAllTypes && !LINKABLE_NER_TYPES.has(s?.type)) continue;
    const key = `${s.type}::${text.toLowerCase()}`;
    if (seen.has(key)) continue;
    seen.add(key);
    selected.push({
      id: `E${selected.length + 1}`,
      type: s.type || "Other_entity",
      text,
      score,
      start: s.start ?? null,
      end: s.end ?? null,
    });
  }
  return selected;
}

/** Classify Stage 2 UMLS link quality against confidence threshold & margin. */
export function classifyUmlsLinkVerdict(top1Score, margin, threshold = 0.58) {
  const cos = Number(top1Score) || 0;
  const m = Number(margin) || 0;
  if (cos >= threshold && m >= 0.06) {
    return { verdict: "CONFIDENT UMLS LINK", tone: "good" };
  }
  if (cos >= threshold) {
    return { verdict: "LINKED (AMBIGUOUS MARGIN)", tone: "warn" };
  }
  return { verdict: "BELOW THRESHOLD (REVIEW)", tone: "bad" };
}

// ── RFC 4180 CSV Parser, Multi-Format Uploader & OWASP Formula-Safe Exports ──

/** Parse RFC 4180 CSV text safely (quoted commas, escaped "" quotes, embedded newlines, ragged rows). */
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
  return rows.filter((r) => r.some((c) => c.trim() !== ""));
}

/**
 * Parse uploaded .txt / .md / .csv / .json clinical mention files.
 * Supports `cui\tmention` or `mention` lines, CSV columns (`mention`/`text`, optional `cui`/`goldCui`),
 * or JSON arrays of strings / `{ text|mention, cui|goldCui }`.
 */
export function parseUploadedMentions(filename, content) {
  const name = String(filename ?? "").toLowerCase();
  const raw = String(content ?? "").replace(/^\uFEFF/, "").trim();
  if (!raw) throw new Error(`File "${filename || "upload"}" is empty.`);

  if (name.endsWith(".json")) {
    let parsed;
    try {
      parsed = JSON.parse(raw);
    } catch {
      throw new Error(`Invalid JSON in "${filename}".`);
    }
    const arr = Array.isArray(parsed)
      ? parsed
      : Array.isArray(parsed?.mentions)
      ? parsed.mentions
      : Array.isArray(parsed?.items)
      ? parsed.items
      : null;
    if (!arr) {
      throw new Error(`JSON in "${filename}" must be an array or { mentions: [...] }.`);
    }
    const items = arr
      .map((entry, idx) => {
        if (typeof entry === "string") {
          return { id: `M${idx + 1}`, text: entry.trim(), goldCui: "" };
        }
        if (entry && typeof entry === "object") {
          const text = String(entry.text ?? entry.mention ?? entry.term ?? entry.query ?? "")
            .trim();
          const goldCui = String(entry.goldCui ?? entry.cui ?? entry.label ?? "").trim();
          return { id: String(entry.id || `M${idx + 1}`), text, goldCui };
        }
        return null;
      })
      .filter((it) => it && it.text.length > 0);
    if (!items.length) throw new Error(`No non-empty clinical mentions found in "${filename}".`);
    return items;
  }

  if (name.endsWith(".csv")) {
    const rows = parseRfc4180Csv(raw);
    if (!rows.length) throw new Error(`No CSV rows found in "${filename}".`);
    const header = rows[0].map((h) => h.trim().toLowerCase());
    const textCol = header.findIndex((h) =>
      ["text", "mention", "term", "entity", "sentence", "phrase"].includes(h)
    );
    const cuiCol = header.findIndex((h) =>
      ["cui", "goldcui", "gold_cui", "code", "label"].includes(h)
    );
    const idCol = header.findIndex((h) => h === "id");
    const hasHeader = textCol >= 0 || cuiCol >= 0 || idCol >= 0;
    const startIdx = hasHeader ? 1 : 0;
    const resolvedTextCol = textCol >= 0 ? textCol : 0;

    const items = [];
    for (let r = startIdx; r < rows.length; r++) {
      const row = rows[r];
      const text = String(row[resolvedTextCol] ?? "").trim();
      if (!text) continue;
      items.push({
        id: idCol >= 0 && row[idCol]?.trim() ? row[idCol].trim() : `M${items.length + 1}`,
        text,
        goldCui: cuiCol >= 0 ? String(row[cuiCol] ?? "").trim() : "",
      });
    }
    if (!items.length) throw new Error(`No non-empty mentions parsed from "${filename}".`);
    return items;
  }

  // .txt / .md / plain lines: optional `CUI\tmention`
  const items = [];
  for (const line of raw.split(/\r?\n/)) {
    const clean = line.trim().replace(/^[-*•]\s+/, "");
    if (!clean || clean.startsWith("#")) continue;
    const tabParts = clean.split("\t");
    if (tabParts.length >= 2 && /^C\d{5,8}$/i.test(tabParts[0].trim())) {
      items.push({
        id: `M${items.length + 1}`,
        goldCui: tabParts[0].trim().toUpperCase(),
        text: tabParts.slice(1).join(" ").trim(),
      });
    } else {
      items.push({ id: `M${items.length + 1}`, goldCui: "", text: clean });
    }
  }
  if (!items.length) throw new Error(`No non-empty lines found in "${filename}".`);
  return items;
}

/** OWASP CSV injection mitigation: prefix cells starting with =, +, -, @, tab, or CR with '. */
export function escapeCsvCell(value) {
  let str = String(value ?? "");
  if (/^[=+\-@\t\r]/.test(str)) {
    str = "'" + str;
  }
  if (/[",\r\n]/.test(str)) {
    return `"${str.replace(/"/g, '""')}"`;
  }
  return str;
}

export function formatExportCsv(rows, columns) {
  const cols = Array.isArray(columns) ? columns : [];
  const lines = [cols.map(escapeCsvCell).join(",")];
  for (const row of rows || []) {
    lines.push(cols.map((c) => escapeCsvCell(row?.[c] ?? "")).join(","));
  }
  return lines.join("\n") + "\n";
}

export function formatExportJson(payload) {
  return JSON.stringify(
    {
      schemaVersion: 1,
      exportedAt: new Date().toISOString(),
      upstreamModel: UPSTREAM_MODEL,
      onnxRepo: ONNX_REPO,
      dtype: WASM_DTYPE,
      pooling: POOLING,
      dim: EMBEDDING_DIM,
      ...payload,
    },
    null,
    2,
  ) + "\n";
}

export function formatExportMarkdown(title, metaLines, headers, rows) {
  const lines = [`# ${title}`, ""];
  for (const m of metaLines || []) lines.push(`- ${m}`);
  lines.push("");
  const esc = (v) => String(v ?? "").replace(/\|/g, "\\|").replace(/\r?\n/g, " ");
  lines.push(`| ${headers.map(esc).join(" | ")} |`);
  lines.push(`| ${headers.map(() => "---").join(" | ")} |`);
  for (const r of rows || []) {
    lines.push(`| ${headers.map((h) => esc(r?.[h] ?? "")).join(" | ")} |`);
  }
  return lines.join("\n") + "\n";
}

// ── Curated Presets Across All 5 Routes ──────────────────────────────────────

export const OVERVIEW_PRESETS = Object.freeze([
  {
    id: "cardio-mi",
    label: "Cardiology: Myocardial Infarction",
    query: "acute myocardial infarction",
    candidates: [
      { id: "U1", role: "Synonym (Lay)", synonym: true, text: "heart attack" },
      { id: "U2", role: "Synonym (Clinical)", synonym: true, text: "acute MI" },
      { id: "U3", role: "Synonym (Pathology)", synonym: true, text: "coronary artery thrombosis" },
      {
        id: "U4",
        role: "Synonym (ECG subtype)",
        synonym: true,
        text: "ST-elevation myocardial infarction",
      },
      { id: "D1", role: "Related (Neuro)", synonym: false, text: "ischemic cerebral stroke" },
      {
        id: "D2",
        role: "Distractor (GI)",
        synonym: false,
        text: "gastroesophageal reflux disease",
      },
      { id: "D3", role: "Distractor (Neuro)", synonym: false, text: "myasthenia gravis" },
    ],
  },
  {
    id: "pharma-brands",
    label: "Pharmacology: Brand ↔ Generic",
    query: "Glucophage",
    candidates: [
      { id: "U1", role: "Generic INN", synonym: true, text: "metformin" },
      { id: "U2", role: "Salt form", synonym: true, text: "metformin hydrochloride" },
      { id: "U3", role: "Extended brand", synonym: true, text: "Fortamet ER" },
      { id: "D1", role: "Other drug (Statin)", synonym: false, text: "atorvastatin" },
      { id: "D2", role: "Other drug (NSAID)", synonym: false, text: "ibuprofen" },
      { id: "D3", role: "Other drug (Loop diuretic)", synonym: false, text: "furosemide" },
    ],
  },
  {
    id: "oncology-terms",
    label: "Oncology: Neoplasm Synonyms",
    query: "glioblastoma multiforme",
    candidates: [
      { id: "U1", role: "Abbreviation", synonym: true, text: "GBM brain tumor" },
      { id: "U2", role: "WHO Grade", synonym: true, text: "grade IV astrocytoma" },
      { id: "U3", role: "Histology", synonym: true, text: "malignant cerebral glioma" },
      { id: "D1", role: "Distractor (Lung)", synonym: false, text: "small cell lung carcinoma" },
      { id: "D2", role: "Distractor (Benign)", synonym: false, text: "benign meningioma" },
      { id: "D3", role: "Distractor (Heme)", synonym: false, text: "acute myeloid leukemia" },
    ],
  },
  {
    id: "renal-metabolic",
    label: "Metabolic: Renal & Lab Terms",
    query: "high blood sugar",
    candidates: [
      { id: "U1", role: "Clinical term", synonym: true, text: "hyperglycemia" },
      { id: "U2", role: "Lab finding", synonym: true, text: "elevated serum glucose" },
      { id: "U3", role: "Diagnosis", synonym: true, text: "hyperglycaemic state" },
      { id: "D1", role: "Opposite", synonym: false, text: "hypoglycemia" },
      { id: "D2", role: "Distractor (Lipids)", synonym: false, text: "hypercholesterolemia" },
      { id: "D3", role: "Distractor (Renal)", synonym: false, text: "acute kidney injury" },
    ],
  },
]);

export const BASICS_PRESETS = Object.freeze([
  {
    id: "cls-vs-mean-synonyms",
    label: "1. [CLS] vs Mean: Medical Synonyms",
    focus:
      "Demonstrates why SapBERT self-aligns the [CLS] token (pooling='cls') rather than averaging all WordPiece subwords.",
    query: "myocardial infarction",
    candidates: [
      { id: "S1", synonym: true, text: "heart attack" },
      { id: "S2", synonym: true, text: "coronary thrombosis" },
      { id: "S3", synonym: true, text: "acute MI" },
      { id: "D1", synonym: false, text: "myasthenia gravis" },
      { id: "D2", synonym: false, text: "migraine headache" },
      { id: "D3", synonym: false, text: "chronic kidney disease" },
    ],
  },
  {
    id: "brand-vs-generic",
    label: "2. Brand vs Generic Drug Linking",
    focus:
      "Tests zero-lexical-overlap drug synonyms learned from UMLS 2020AA (e.g. Advil ↔ ibuprofen, Lipitor ↔ atorvastatin).",
    query: "Lipitor",
    candidates: [
      { id: "S1", synonym: true, text: "atorvastatin" },
      { id: "S2", synonym: true, text: "atorvastatin calcium" },
      { id: "D1", synonym: false, text: "ibuprofen" },
      { id: "D2", synonym: false, text: "Advil" },
      { id: "D3", synonym: false, text: "furosemide" },
      { id: "D4", synonym: false, text: "metformin" },
    ],
  },
  {
    id: "latin-greek-wordpiece",
    label: "3. Biomedical Latin/Greek WordPiece Roots",
    focus:
      "Inspects PubMedBERT lowercase WordPiece splits (##ectomy, ##emia, ##gram) and compares [CLS] vs mean pooling.",
    query: "surgical removal of the gallbladder",
    candidates: [
      { id: "S1", synonym: true, text: "cholecystectomy" },
      { id: "S2", synonym: true, text: "laparoscopic cholecystectomy" },
      { id: "D1", synonym: false, text: "appendectomy" },
      { id: "D2", synonym: false, text: "hypercholesterolemia" },
      { id: "D3", synonym: false, text: "electroencephalogram" },
      { id: "D4", synonym: false, text: "thrombocytopenia" },
    ],
  },
]);

export const PRACTICAL_PRESETS = Object.freeze([
  {
    id: "cardiopulm-umls",
    label: "Cardiopulmonary UMLS Concepts (10 CUIs)",
    concepts: [
      { cui: "C0027051", term: "Myocardial Infarction", semType: "Disease or Syndrome" },
      { cui: "C0018801", term: "Heart failure", semType: "Disease or Syndrome" },
      { cui: "C0020538", term: "Hypertensive disease", semType: "Disease or Syndrome" },
      { cui: "C0004238", term: "Atrial Fibrillation", semType: "Pathologic Function" },
      { cui: "C0034065", term: "Pulmonary Embolism", semType: "Pathologic Function" },
      {
        cui: "C0024117",
        term: "Chronic Obstructive Airway Disease",
        semType: "Disease or Syndrome",
      },
      { cui: "C0032285", term: "Pneumonia", semType: "Disease or Syndrome" },
      { cui: "C0013404", term: "Dyspnea", semType: "Sign or Symptom" },
      { cui: "C0008031", term: "Chest Pain", semType: "Sign or Symptom" },
      { cui: "C0013516", term: "Echocardiography", semType: "Diagnostic Procedure" },
    ],
    mentions: [
      { id: "M1", goldCui: "C0027051", text: "acute heart attack" },
      { id: "M2", goldCui: "C0018801", text: "congestive cardiac failure" },
      { id: "M3", goldCui: "C0020538", text: "high blood pressure" },
      { id: "M4", goldCui: "C0004238", text: "paroxysmal A-fib" },
      { id: "M5", goldCui: "C0034065", text: "blood clot in lung artery" },
      { id: "M6", goldCui: "C0024117", text: "emphysema and chronic bronchitis" },
      { id: "M7", goldCui: "C0013404", text: "shortness of breath" },
      { id: "M8", goldCui: "C0008031", text: "precordial chest discomfort" },
      { id: "M9", goldCui: "C0013516", text: "transthoracic cardiac ultrasound" },
      { id: "M10", goldCui: "C0032285", text: "community acquired lung infection" },
    ],
  },
  {
    id: "pharma-umls",
    label: "Pharmacology Brand → Generic RxNorm/UMLS (10 CUIs)",
    concepts: [
      { cui: "C0025598", term: "Metformin", semType: "Pharmacologic Substance" },
      { cui: "C0286651", term: "Atorvastatin", semType: "Pharmacologic Substance" },
      { cui: "C0020740", term: "Ibuprofen", semType: "Pharmacologic Substance" },
      { cui: "C0016860", term: "Furosemide", semType: "Pharmacologic Substance" },
      { cui: "C0043031", term: "Warfarin", semType: "Pharmacologic Substance" },
      { cui: "C0000970", term: "Acetaminophen", semType: "Pharmacologic Substance" },
      { cui: "C0028978", term: "Omeprazole", semType: "Pharmacologic Substance" },
      { cui: "C0023570", term: "Levothyroxine", semType: "Pharmacologic Substance" },
      { cui: "C0002645", term: "Amoxicillin", semType: "Pharmacologic Substance" },
      { cui: "C0023816", term: "Lisinopril", semType: "Pharmacologic Substance" },
    ],
    mentions: [
      { id: "M1", goldCui: "C0025598", text: "Glucophage" },
      { id: "M2", goldCui: "C0286651", text: "Lipitor" },
      { id: "M3", goldCui: "C0020740", text: "Advil" },
      { id: "M4", goldCui: "C0016860", text: "Lasix" },
      { id: "M5", goldCui: "C0043031", text: "Coumadin" },
      { id: "M6", goldCui: "C0000970", text: "Tylenol paracetamol" },
      { id: "M7", goldCui: "C0028978", text: "Prilosec" },
      { id: "M8", goldCui: "C0023570", text: "Synthroid" },
      { id: "M9", goldCui: "C0002645", text: "Amoxil" },
      { id: "M10", goldCui: "C0023816", text: "Prinivil" },
    ],
  },
  {
    id: "endo-renal-umls",
    label: "Endocrine & Metabolic UMLS Concepts (8 CUIs)",
    concepts: [
      {
        cui: "C0011860",
        term: "Diabetes Mellitus, Non-Insulin-Dependent",
        semType: "Disease or Syndrome",
      },
      { cui: "C0020456", term: "Hyperglycemia", semType: "Finding" },
      { cui: "C0020676", term: "Hypothyroidism", semType: "Disease or Syndrome" },
      { cui: "C1561643", term: "Chronic Kidney Diseases", semType: "Disease or Syndrome" },
      { cui: "C0020443", term: "Hypercholesterolemia", semType: "Disease or Syndrome" },
      { cui: "C0020461", term: "Hyperkalemia", semType: "Finding" },
      { cui: "C0011880", term: "Diabetic Ketoacidosis", semType: "Disease or Syndrome" },
      { cui: "C0002871", term: "Anemia", semType: "Disease or Syndrome" },
    ],
    mentions: [
      { id: "M1", goldCui: "C0011860", text: "adult-onset type 2 diabetes" },
      { id: "M2", goldCui: "C0020456", text: "elevated blood glucose" },
      { id: "M3", goldCui: "C0020676", text: "underactive thyroid gland" },
      { id: "M4", goldCui: "C1561643", text: "stage 3 chronic renal insufficiency" },
      { id: "M5", goldCui: "C0020443", text: "high serum LDL cholesterol" },
      { id: "M6", goldCui: "C0020461", text: "elevated serum potassium" },
      { id: "M7", goldCui: "C0011880", text: "DKA metabolic acidosis" },
      { id: "M8", goldCui: "C0002871", text: "low hemoglobin concentration" },
    ],
  },
]);

export const WILD_PROBES = Object.freeze([
  {
    id: "negation-blindspot",
    label: "1. Negation Blindspot",
    expect: "Trap risk: dense entity embedders under-weight 'no evidence of' negation",
    a: "acute myocardial infarction",
    b: "ST-segment elevation heart attack",
    c: "no evidence of myocardial infarction",
  },
  {
    id: "dosage-blindness",
    label: "2. Dosage Strength Blindness",
    expect: "Trap risk: '500 mg' vs '1000 mg' share the drug entity geometry",
    a: "metformin 500 mg oral tablet",
    b: "Glucophage 500mg tablet",
    c: "metformin 1000 mg extended-release tablet",
  },
  {
    id: "abbrev-ms",
    label: "3. Abbreviation Ambiguity (MS)",
    expect: "Polysemous abbreviation 'MS' (Multiple Sclerosis vs Mitral Stenosis)",
    a: "multiple sclerosis",
    b: "relapsing-remitting demyelinating MS",
    c: "mitral stenosis (MS)",
  },
  {
    id: "abbrev-pe",
    label: "4. Abbreviation Ambiguity (PE)",
    expect: "Polysemous 'PE' (Pulmonary Embolism vs Pleural Effusion / Physical Exam)",
    a: "pulmonary embolism",
    b: "acute PE on CT angiography",
    c: "bilateral pleural effusion",
  },
  {
    id: "laterality-flip",
    label: "5. Laterality / Vessel Flip",
    expect: "Trap risk: contralateral anatomy ('left anterior' vs 'right coronary')",
    a: "left anterior descending coronary artery stenosis",
    b: "proximal LAD coronary narrowing",
    c: "right coronary artery stenosis",
  },
  {
    id: "entity-window-25",
    label: "6. 25-Tok Card Cap vs 512-Tok Context",
    expect:
      "Flip seqLimit between 25 (card snippet) and 512 (full BertModel) to reveal tail truncation",
    a: "type 2 diabetes mellitus",
    b: "Patient is a 58-year-old retired machinist presenting for routine outpatient cardiology follow-up after blood pressure stabilization and lipid panel check, with longstanding non-insulin-dependent adult-onset type 2 diabetes mellitus managed on diet.",
    c: "Patient is a 58-year-old retired machinist presenting for routine outpatient cardiology follow-up after blood pressure stabilization and lipid panel check, with newly diagnosed gastroesophageal reflux disease managed on diet.",
  },
]);

export const MULTIMODEL_PRESETS = Object.freeze([
  {
    id: "cardio-admission",
    label: "Cardiology Admission Note",
    note:
      "A 63-year-old man presented with acute chest pain and shortness of breath. He was diagnosed with an inferior myocardial infarction and started on Glucophage 500mg, Lipitor 40mg, and aspirin. Transthoracic echocardiogram was ordered.",
    concepts: [
      { cui: "C0027051", term: "Myocardial Infarction", semType: "Disease_disorder" },
      { cui: "C0008031", term: "Chest Pain", semType: "Sign_symptom" },
      { cui: "C0013404", term: "Dyspnea", semType: "Sign_symptom" },
      { cui: "C0025598", term: "Metformin", semType: "Medication" },
      { cui: "C0286651", term: "Atorvastatin", semType: "Medication" },
      { cui: "C0004057", term: "Aspirin", semType: "Medication" },
      { cui: "C0013516", term: "Echocardiography", semType: "Diagnostic_procedure" },
      { cui: "C0032285", term: "Pneumonia", semType: "Disease_disorder" },
      { cui: "C0011860", term: "Type 2 Diabetes Mellitus", semType: "Disease_disorder" },
      { cui: "C0020538", term: "Hypertension", semType: "Disease_disorder" },
    ],
  },
  {
    id: "pulmonary-ed",
    label: "Emergency Dyspnea & PE Note",
    note:
      "A 54-year-old woman arrived with sudden dyspnea, pleuritic chest pain, and tachycardia. CT pulmonary angiography confirmed acute pulmonary embolism. Anticoagulation with Coumadin and Lasix was initiated.",
    concepts: [
      { cui: "C0013404", term: "Dyspnea", semType: "Sign_symptom" },
      { cui: "C0008031", term: "Chest Pain", semType: "Sign_symptom" },
      { cui: "C0039231", term: "Tachycardia", semType: "Sign_symptom" },
      { cui: "C0034065", term: "Pulmonary Embolism", semType: "Disease_disorder" },
      { cui: "C0043031", term: "Warfarin", semType: "Medication" },
      { cui: "C0016860", term: "Furosemide", semType: "Medication" },
      { cui: "C0032285", term: "Pneumonia", semType: "Disease_disorder" },
      { cui: "C0004238", term: "Atrial Fibrillation", semType: "Disease_disorder" },
    ],
  },
  {
    id: "endo-clinic",
    label: "Endocrine Follow-up Note",
    note:
      "The patient was treated with metformin and Advil for type 2 diabetes mellitus and joint pain. Elevated blood glucose and mild anemia were noted; thyroid ultrasound was negative for malignancy.",
    concepts: [
      { cui: "C0025598", term: "Metformin", semType: "Medication" },
      { cui: "C0020740", term: "Ibuprofen", semType: "Medication" },
      { cui: "C0011860", term: "Type 2 Diabetes Mellitus", semType: "Disease_disorder" },
      { cui: "C0003862", term: "Arthralgia", semType: "Sign_symptom" },
      { cui: "C0020456", term: "Hyperglycemia", semType: "Sign_symptom" },
      { cui: "C0002871", term: "Anemia", semType: "Disease_disorder" },
      { cui: "C0041618", term: "Ultrasonography", semType: "Diagnostic_procedure" },
      { cui: "C0020676", term: "Hypothyroidism", semType: "Disease_disorder" },
    ],
  },
  {
    id: "neuro-onc",
    label: "Neuro-Oncology Consult Note",
    note:
      "Brain MRI demonstrated an enhancing temporal lobe lesion consistent with glioblastoma multiforme. Patient had persistent headache and focal seizures; dexamethasone and levetiracetam were started.",
    concepts: [
      { cui: "C0017636", term: "Glioblastoma Multiforme", semType: "Disease_disorder" },
      { cui: "C0018681", term: "Headache", semType: "Sign_symptom" },
      { cui: "C0036572", term: "Seizures", semType: "Sign_symptom" },
      { cui: "C0024485", term: "Magnetic Resonance Imaging", semType: "Diagnostic_procedure" },
      { cui: "C0011777", term: "Dexamethasone", semType: "Medication" },
      { cui: "C0376450", term: "Levetiracetam", semType: "Medication" },
      { cui: "C0038454", term: "Cerebrovascular Accident", semType: "Disease_disorder" },
    ],
  },
]);
