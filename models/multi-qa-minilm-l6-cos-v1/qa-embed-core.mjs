// Pure, DOM-free math + data helpers for Multi-QA MiniLM-L6-cos-v1
// (sentence-transformers/multi-qa-MiniLM-L6-cos-v1 via Xenova/multi-qa-MiniLM-L6-cos-v1).
//
// Everything here is deterministic and unit-tested in test/multi-qa-minilm-l6-cos-v1.test.mjs:
// cosine / dot-product verification, L2-norm diagnostics, dense ranking, an Okapi BM25 lexical
// baseline, reciprocal rank fusion, MMR diversity reranking, RFC 4180 CSV + JSON + Markdown upload
// parsing, formula-safe CSV / JSON exports, a 2-D PCA projection, and grounded presets.

export const SLUG = "multi-qa-minilm-l6-cos-v1";
export const UPSTREAM_MODEL = "sentence-transformers/multi-qa-MiniLM-L6-cos-v1";
export const ONNX_REPO = "Xenova/multi-qa-MiniLM-L6-cos-v1";
export const MODEL_FILE = "onnx/model_quantized.onnx";
export const MODEL_BYTES = 22_972_369;
export const TOKENIZER_BYTES = 711_661;
export const TASK = "feature-extraction";
export const LICENSE = "Apache-2.0";
export const ARCHITECTURE = "BertModel";
export const PARAM_COUNT = "22.7M";
export const EMBEDDING_DIM = 384;
export const MAX_TOKENS = 512;
export const TRAINED_TOKENS = 250;
export const NUM_LAYERS = 6;
export const NUM_HEADS = 12;
export const VOCAB_SIZE = 30522;
export const CLS_TOKEN_ID = 101;
export const SEP_TOKEN_ID = 102;
export const POOLING = "mean";
export const WASM_DTYPE = "q8";
export const WASM_SIZE_MB = 22.97;
export const TRAINING_PAIRS = "215M";

// Stage 2 reader for multi-model/ (reuses models/tinyroberta-squad2/worker.js — zero duplication).
export const QA_UPSTREAM = "deepset/tinyroberta-squad2";
export const QA_REPO = "onnx-community/tinyroberta-squad2-ONNX";
export const QA_SIZE_MB = 82.14;
export const QA_LICENSE = "CC-BY-4.0";
export const QA_DTYPE = "q8";
export const DEFAULT_ABSTENTION_THRESHOLD = 0.25;

// ── Vector math ───────────────────────────────────────────────────────────────

/** Count NaN / ±Infinity entries across any number of numeric arrays. */
export function countNonFinite(...arrays) {
  let n = 0;
  for (const arr of arrays) {
    if (!arr) continue;
    for (const v of arr) {
      if (Array.isArray(v) || ArrayBuffer.isView(v)) n += countNonFinite(v);
      else if (!Number.isFinite(Number(v))) n += 1;
    }
  }
  return n;
}

export function l2Norm(vec) {
  let s = 0;
  for (let i = 0; i < vec.length; i++) s += vec[i] * vec[i];
  return Math.sqrt(s);
}

export function l2Normalize(vec) {
  const norm = l2Norm(vec);
  const out = new Float64Array(vec.length);
  if (norm > 0) for (let i = 0; i < vec.length; i++) out[i] = vec[i] / norm;
  return { vector: out, norm };
}

export function dot(a, b) {
  const n = Math.min(a.length, b.length);
  let s = 0;
  for (let i = 0; i < n; i++) s += a[i] * b[i];
  return s;
}

export function cosineSimilarity(a, b) {
  const na = l2Norm(a);
  const nb = l2Norm(b);
  if (na === 0 || nb === 0) return 0;
  return dot(a, b) / (na * nb);
}

/**
 * Prove cosine ≡ dot product for unit vectors: returns both scores, the two norms, and the
 * absolute difference. For Multi-QA MiniLM's normalize:true output |cos − dot| is ~1e-7.
 */
export function verifyCosineDotEquivalence(a, b) {
  const cos = cosineSimilarity(a, b);
  const d = dot(a, b);
  const normA = l2Norm(a);
  const normB = l2Norm(b);
  return {
    cos,
    dot: d,
    normA,
    normB,
    absDiff: Math.abs(cos - d),
    equivalent: Math.abs(cos - d) < 1e-4 && Math.abs(normA - 1) < 1e-3 && Math.abs(normB - 1) < 1e-3,
  };
}

/** L2-norm diagnostics across a batch of embeddings (min / max / mean / worst deviation from 1). */
export function normDiagnostics(embeddings) {
  const norms = (embeddings || []).map((v) => l2Norm(v));
  if (!norms.length) return { norms, min: 0, max: 0, mean: 0, maxDeviation: 0, nanCount: 0, unit: false };
  const min = Math.min(...norms);
  const max = Math.max(...norms);
  const mean = norms.reduce((s, v) => s + v, 0) / norms.length;
  const maxDeviation = Math.max(...norms.map((n) => Math.abs(n - 1)));
  const nanCount = countNonFinite(...embeddings);
  return { norms, min, max, mean, maxDeviation, nanCount, unit: maxDeviation < 1e-3 && nanCount === 0 };
}

/** Summary stats for one embedding (used by the See-inside vector strip). */
export function summarizeVector(vec) {
  const arr = Array.from(vec || []);
  if (!arr.length) return { l2: 0, min: 0, max: 0, mean: 0, topDims: [] };
  let min = Infinity;
  let max = -Infinity;
  let sum = 0;
  for (const v of arr) {
    if (v < min) min = v;
    if (v > max) max = v;
    sum += v;
  }
  const topDims = arr
    .map((value, index) => ({ index, value }))
    .sort((x, y) => Math.abs(y.value) - Math.abs(x.value))
    .slice(0, 5);
  return { l2: l2Norm(arr), min, max, mean: sum / arr.length, topDims };
}

/** Rank documents by dot product with a (unit) query vector, highest first. */
export function rankDense(queryVec, docVecs) {
  return (docVecs || [])
    .map((v, index) => ({ index, score: dot(queryVec, v) }))
    .sort((a, b) => b.score - a.score || a.index - b.index);
}

// ── Lexical baseline: Okapi BM25 ─────────────────────────────────────────────

export const STOPWORDS = new Set(
  (
    "a an and are as at be by can do does did for from has have how i if in into is it its of on or " +
    "so that the their there these this to was were what when where which who why will with you your " +
    "my me we our us than then them they he she his her not no yes about after before up down out"
  ).split(" "),
);

/** Lowercase alphanumeric tokens with stopwords removed (the BM25 vocabulary). */
export function tokenizeLexical(text) {
  return String(text ?? "")
    .toLowerCase()
    .split(/[^\p{L}\p{N}]+/u)
    .filter((t) => t && !STOPWORDS.has(t));
}

export function buildBm25Index(docs, { k1 = 1.2, b = 0.75 } = {}) {
  const tokenized = (docs || []).map((d) => tokenizeLexical(d));
  const N = tokenized.length;
  const df = new Map();
  for (const toks of tokenized) {
    for (const t of new Set(toks)) df.set(t, (df.get(t) || 0) + 1);
  }
  const lengths = tokenized.map((t) => t.length);
  const avgdl = N ? lengths.reduce((s, v) => s + v, 0) / N : 0;
  return { tokenized, df, N, avgdl, lengths, k1, b };
}

/** BM25 score of every document for `query` (Lucene-style non-negative IDF). */
export function scoreBm25(index, query) {
  const qTerms = tokenizeLexical(query);
  const scores = new Array(index.N).fill(0);
  for (let d = 0; d < index.N; d++) {
    const toks = index.tokenized[d];
    const tf = new Map();
    for (const t of toks) tf.set(t, (tf.get(t) || 0) + 1);
    let s = 0;
    for (const q of qTerms) {
      const f = tf.get(q) || 0;
      if (!f) continue;
      const n = index.df.get(q) || 0;
      const idf = Math.log(1 + (index.N - n + 0.5) / (n + 0.5));
      const denom = f + index.k1 * (1 - index.b + (index.b * index.lengths[d]) / (index.avgdl || 1));
      s += idf * ((f * (index.k1 + 1)) / denom);
    }
    scores[d] = s;
  }
  return scores;
}

export function rankBm25(docs, query, opts) {
  const index = buildBm25Index(docs, opts);
  return scoreBm25(index, query)
    .map((score, index) => ({ index, score }))
    .sort((a, b) => b.score - a.score || a.index - b.index);
}

/** Jaccard overlap of lexical (stopword-free) tokens — the "keyword trap" signal. */
export function keywordOverlap(a, b) {
  const A = new Set(tokenizeLexical(a));
  const B = new Set(tokenizeLexical(b));
  if (!A.size && !B.size) return 0;
  let inter = 0;
  for (const t of A) if (B.has(t)) inter += 1;
  return inter / (A.size + B.size - inter);
}

/** Reciprocal rank fusion of several ranked lists ({index} objects, best first). */
export function reciprocalRankFusion(rankLists, { k = 60 } = {}) {
  const fused = new Map();
  rankLists.forEach((list, li) => {
    list.forEach((item, rank) => {
      const entry = fused.get(item.index) || { index: item.index, score: 0, ranks: [] };
      entry.score += 1 / (k + rank + 1);
      entry.ranks[li] = rank + 1;
      fused.set(item.index, entry);
    });
  });
  return [...fused.values()].sort((a, b) => b.score - a.score || a.index - b.index);
}

/** Overlap@K between two ranked lists (fraction of shared indices in the top K). */
export function overlapAtK(listA, listB, k) {
  const a = new Set(listA.slice(0, k).map((x) => x.index));
  const b = listB.slice(0, k).map((x) => x.index);
  if (!k || !a.size) return 0;
  return b.filter((i) => a.has(i)).length / Math.min(k, a.size);
}

/**
 * Maximal Marginal Relevance: greedily pick documents that are relevant to the query but
 * dissimilar to what is already selected. lambda=1 → pure relevance, lambda=0 → pure diversity.
 */
export function mmrRerank(queryVec, docVecs, { lambda = 0.7, k = 5, candidates = null } = {}) {
  const pool = (candidates ?? docVecs.map((_, i) => i)).slice();
  const rel = new Map(pool.map((i) => [i, dot(queryVec, docVecs[i])]));
  const selected = [];
  const lam = Math.max(0, Math.min(1, Number(lambda)));
  while (selected.length < k && pool.length) {
    let best = -1;
    let bestScore = -Infinity;
    let bestMaxSim = 0;
    for (const i of pool) {
      let maxSim = 0;
      for (const s of selected) maxSim = Math.max(maxSim, dot(docVecs[i], docVecs[s.index]));
      const score = lam * rel.get(i) - (1 - lam) * (selected.length ? maxSim : 0);
      if (score > bestScore || (score === bestScore && i < best)) {
        best = i;
        bestScore = score;
        bestMaxSim = selected.length ? maxSim : 0;
      }
    }
    selected.push({ index: best, mmr: bestScore, relevance: rel.get(best), maxSimToSelected: bestMaxSim });
    pool.splice(pool.indexOf(best), 1);
  }
  return selected;
}

/** Find the passage closest to a 2-D point in a direction (arrow-key canvas navigation). */
export function nextIndexByDirection(points, current, direction) {
  if (!points?.length) return -1;
  if (current < 0 || current >= points.length) return 0;
  const o = points[current];
  const dirs = { right: [1, 0], left: [-1, 0], up: [0, 1], down: [0, -1] };
  const [dx, dy] = dirs[direction] || [1, 0];
  let best = current;
  let bestCost = Infinity;
  points.forEach((p, i) => {
    if (i === current) return;
    const vx = p.x - o.x;
    const vy = p.y - o.y;
    const along = vx * dx + vy * dy;
    if (along <= 1e-9) return;
    const across = Math.abs(vx * dy - vy * dx);
    const cost = along + 2 * across;
    if (cost < bestCost) {
      bestCost = cost;
      best = i;
    }
  });
  return best;
}

export function boxesOverlap(a, b, gap = 2) {
  return !(a.x + a.w + gap <= b.x || b.x + b.w + gap <= a.x || a.y + a.h + gap <= b.y || b.y + b.h + gap <= a.y);
}

/**
 * Collision-free canvas label placement. Each item is an anchor {x, y} plus label size {w, h};
 * `reserved` boxes (e.g. the axis caption) are never covered. Tries 6 offsets around the anchor,
 * clamps every candidate inside the canvas, takes the first that overlaps nothing already placed,
 * and otherwise the least-overlapping one.
 */
export function placeLabelBoxes(items, width, height, { reserved = [], pad = 4 } = {}) {
  const placed = [...reserved];
  const out = [];
  for (const it of items) {
    const cands = [
      [10, -it.h - 2],
      [10, 4],
      [-10 - it.w, -it.h - 2],
      [-10 - it.w, 4],
      [-it.w / 2, -it.h - 12],
      [-it.w / 2, 12],
    ].map(([dx, dy]) => ({
      x: Math.max(pad, Math.min(width - it.w - pad, it.x + dx)),
      y: Math.max(pad, Math.min(height - it.h - pad, it.y + dy)),
      w: it.w,
      h: it.h,
    }));
    let best = cands[0];
    let bestHits = Infinity;
    for (const c of cands) {
      let hits = 0;
      for (const p of placed) if (boxesOverlap(c, p)) hits++;
      if (hits < bestHits) {
        best = c;
        bestHits = hits;
        if (!hits) break;
      }
    }
    // Dense corner: slide vertically in label-height steps until a free slot is found.
    for (let step = 1; bestHits > 0 && step <= 24; step++) {
      for (const dir of [-1, 1]) {
        const y = Math.max(pad, Math.min(height - it.h - pad, best.y + dir * step * (it.h + 3)));
        const c = { ...best, y };
        if (!placed.some((p) => boxesOverlap(c, p))) {
          best = c;
          bestHits = 0;
          break;
        }
      }
    }
    placed.push(best);
    out.push(best);
  }
  return out;
}

// ── 2-D PCA (Gram-matrix power iteration, deterministic) ────────────────────

function powerIteration(G, n, deflate = []) {
  // Generic deterministic start vector (never orthogonal to a structured eigenvector by symmetry).
  let v = Array.from({ length: n }, (_, i) => Math.sin((i + 1) * 12.9898) + 0.5 * Math.cos((i + 1) * 78.233));
  const v0 = l2Norm(v) || 1;
  v = v.map((x) => x / v0);
  let lambda = 0;
  const orthogonalize = (w) => {
    for (const { vec } of deflate) {
      const proj = dot(vec, w);
      for (let i = 0; i < n; i++) w[i] -= proj * vec[i];
    }
    return w;
  };
  v = orthogonalize(v);
  for (let it = 0; it < 1000; it++) {
    const w = new Array(n).fill(0);
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) w[i] += G[i][j] * v[j];
    orthogonalize(w); // deflation: stay orthogonal to the components already found
    const norm = l2Norm(w);
    if (norm < 1e-12) return { vec: v, val: 0 };
    const next = w.map((x) => x / norm);
    let delta = 0;
    for (let i = 0; i < n; i++) delta = Math.max(delta, Math.abs(next[i] - v[i]));
    lambda = norm;
    v = next;
    if (delta < 1e-13) break;
  }
  // Deterministic sign: largest-magnitude entry is positive.
  let idx = 0;
  for (let i = 1; i < n; i++) if (Math.abs(v[i]) > Math.abs(v[idx])) idx = i;
  if (v[idx] < 0) v = v.map((x) => -x);
  return { vec: v, val: lambda };
}

/** Fit a 2-component PCA on n×d embeddings; returns points + components for out-of-sample projection. */
export function fitPca2D(embeddings) {
  const n = embeddings?.length || 0;
  if (n === 0) return { points: [], mean: [], components: [], explained: 0, explainedRatios: [0, 0] };
  const d = embeddings[0].length;
  const mean = new Array(d).fill(0);
  for (const v of embeddings) for (let j = 0; j < d; j++) mean[j] += v[j] / n;
  const X = embeddings.map((v) => Array.from(v, (x, j) => x - mean[j]));
  if (n === 1) return { points: [{ x: 0, y: 0 }], mean, components: [], explained: 1, explainedRatios: [1, 0] };
  const G = X.map((a) => X.map((b) => dot(a, b)));
  let total = 0;
  for (let i = 0; i < n; i++) total += G[i][i];
  const e1 = powerIteration(G, n);
  const e2 = powerIteration(G, n, [e1]);
  const components = [e1, e2].map(({ vec, val }) => {
    const c = new Array(d).fill(0);
    if (val > 1e-12) {
      for (let i = 0; i < n; i++) for (let j = 0; j < d; j++) c[j] += X[i][j] * vec[i];
      const norm = l2Norm(c) || 1;
      for (let j = 0; j < d; j++) c[j] /= norm;
    }
    return c;
  });
  const points = X.map((row) => ({ x: dot(row, components[0]), y: dot(row, components[1]) }));
  const r1 = total > 0 ? e1.val / total : 0;
  const r2 = total > 0 ? e2.val / total : 0;
  return { points, mean, components, explained: r1 + r2, explainedRatios: [r1, r2] };
}

export function projectPca2D(vec, model) {
  if (!model?.components?.length) return { x: 0, y: 0 };
  const c = Array.from(vec, (x, j) => x - (model.mean[j] || 0));
  return { x: dot(c, model.components[0]), y: dot(c, model.components[1]) };
}

// ── Text helpers ───────────────────────────────────────────────────────────

/** Rough BERT WordPiece estimate (~1.3 tokens / word + [CLS]/[SEP]) for pre-run hints. */
export function estimateTokens(text) {
  const words = String(text ?? "").trim().split(/\s+/).filter(Boolean).length;
  return words ? Math.ceil(words * 1.3) + 2 : 2;
}

/** Split a textarea into passages: blank-line paragraphs when present, otherwise one per line. */
export function splitPassages(raw) {
  const text = String(raw ?? "").replace(/\r\n?/g, "\n").trim();
  if (!text) return [];
  const parts = /\n\s*\n/.test(text) ? text.split(/\n\s*\n+/) : text.split("\n");
  return parts.map((p) => p.replace(/\s+/g, " ").trim()).filter(Boolean);
}

export function clip(text, max = 80) {
  const s = String(text ?? "").replace(/\s+/g, " ").trim();
  return s.length > max ? `${s.slice(0, max - 1)}…` : s;
}

// ── Upload parsing: RFC 4180 CSV, JSON, Markdown, plain text ────────────────

/** Strict RFC 4180 CSV parser (quoted fields, escaped "" quotes, CRLF/LF, embedded newlines). */
export function parseCsv(text) {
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
          i++;
        } else inQuotes = false;
      } else field += ch;
    } else if (ch === '"' && field === "") inQuotes = true;
    else if (ch === ",") {
      row.push(field);
      field = "";
    } else if (ch === "\n" || ch === "\r") {
      if (ch === "\r" && src[i + 1] === "\n") i++;
      row.push(field);
      rows.push(row);
      row = [];
      field = "";
    } else field += ch;
  }
  if (inQuotes) throw new Error("Malformed CSV: unterminated quoted field.");
  if (field !== "" || row.length) {
    row.push(field);
    rows.push(row);
  }
  return rows.filter((r) => r.some((c) => c.trim() !== ""));
}

const TEXT_KEYS = ["text", "passage", "content", "body", "answer", "document", "chunk", "description"];
const TITLE_KEYS = ["title", "question", "heading", "name", "id"];

function pickKey(keys, candidates) {
  const lower = keys.map((k) => String(k).toLowerCase().trim());
  for (const c of candidates) {
    const idx = lower.indexOf(c);
    if (idx !== -1) return keys[idx];
  }
  return null;
}

/** Split Markdown into passages on headings / blank lines, carrying the nearest heading as title. */
export function parseMarkdownPassages(text) {
  const out = [];
  let title = "";
  let buf = [];
  const flush = () => {
    const body = buf.join(" ").replace(/\s+/g, " ").trim();
    if (body) out.push({ title, text: body });
    buf = [];
  };
  for (const rawLine of String(text ?? "").replace(/\r\n?/g, "\n").split("\n")) {
    const line = rawLine.trim();
    const h = /^#{1,6}\s+(.*)$/.exec(line);
    if (h) {
      flush();
      title = h[1].trim();
    } else if (!line) flush();
    else buf.push(line.replace(/^[-*+]\s+|^\d+\.\s+/, "").replace(/[*_`]/g, ""));
  }
  flush();
  return out;
}

/**
 * Parse an uploaded .txt / .md / .json / .csv knowledge base into passages.
 * Returns { passages: [{ title, text }], format, warnings } — never throws for empty rows, only for
 * structurally invalid JSON / CSV, so the page can surface the message.
 */
export function parseUploadedPassages(text, filename = "upload.txt", { maxPassages = 400, maxChars = 2000 } = {}) {
  const ext = (String(filename).toLowerCase().match(/\.([a-z0-9]+)$/) || [, "txt"])[1];
  const warnings = [];
  let format = "text";
  let items = [];

  if (ext === "json") {
    format = "json";
    let data;
    try {
      data = JSON.parse(text);
    } catch (err) {
      throw new Error(`Invalid JSON: ${err.message}`);
    }
    const arr = Array.isArray(data)
      ? data
      : Array.isArray(data?.passages)
        ? data.passages
        : Array.isArray(data?.documents)
          ? data.documents
          : Array.isArray(data?.items)
            ? data.items
            : null;
    if (!arr) throw new Error("JSON must be an array, or an object with a passages/documents/items array.");
    for (const it of arr) {
      if (typeof it === "string") items.push({ title: "", text: it });
      else if (it && typeof it === "object") {
        const keys = Object.keys(it);
        const tk = pickKey(keys, TEXT_KEYS);
        const hk = pickKey(keys, TITLE_KEYS);
        if (tk) items.push({ title: hk ? String(it[hk]) : "", text: String(it[tk] ?? "") });
      }
    }
  } else if (ext === "csv") {
    format = "csv";
    const rows = parseCsv(text);
    if (!rows.length) throw new Error("CSV file has no rows.");
    const header = rows[0];
    let tk = pickKey(header, TEXT_KEYS);
    const hk = pickKey(header, TITLE_KEYS);
    let body = rows.slice(1);
    if (!tk) {
      // No recognised header: use the column with the longest average text.
      let width = 0;
      for (const r of rows) if (r.length > width) width = r.length;
      let bestCol = 0;
      let bestLen = -1;
      for (let c = 0; c < width; c++) {
        const avg = rows.reduce((s, r) => s + String(r[c] ?? "").length, 0) / rows.length;
        if (avg > bestLen) {
          bestLen = avg;
          bestCol = c;
        }
      }
      body = rows;
      items = body.map((r) => ({ title: "", text: String(r[bestCol] ?? "") }));
      warnings.push(`No text/passage header found — using column ${bestCol + 1} (longest text).`);
      tk = null;
    } else {
      const ti = header.indexOf(tk);
      const hi = hk ? header.indexOf(hk) : -1;
      items = body.map((r) => ({ title: hi >= 0 ? String(r[hi] ?? "") : "", text: String(r[ti] ?? "") }));
    }
  } else if (ext === "md" || ext === "markdown") {
    format = "markdown";
    items = parseMarkdownPassages(text);
  } else {
    format = "text";
    items = splitPassages(text).map((t) => ({ title: "", text: t }));
  }

  let passages = items
    .map((p) => ({ title: String(p.title ?? "").replace(/\s+/g, " ").trim(), text: String(p.text ?? "").replace(/\s+/g, " ").trim() }))
    .filter((p) => p.text);
  const dropped = items.length - passages.length;
  if (dropped > 0) warnings.push(`${dropped} empty row(s) skipped.`);
  let clipped = 0;
  passages = passages.map((p) => {
    if (p.text.length > maxChars) {
      clipped += 1;
      return { ...p, text: p.text.slice(0, maxChars) };
    }
    return p;
  });
  if (clipped) warnings.push(`${clipped} passage(s) longer than ${maxChars} characters were clipped.`);
  if (passages.length > maxPassages) {
    warnings.push(`Only the first ${maxPassages} of ${passages.length} passages were kept.`);
    passages = passages.slice(0, maxPassages);
  }
  return { passages, format, warnings };
}

// ── Formula-safe exports ───────────────────────────────────────────────────

/** RFC 4180 cell with spreadsheet-formula neutralisation (=, +, -, @, tab, CR, LF, incl. leading space). */
export function escapeCsvCell(value) {
  let s = value == null ? "" : String(value);
  if (/^[\s]*[=+\-@]/.test(s) || /^[\t\r\n]/.test(s)) s = `'${s}`;
  if (/[",\r\n]/.test(s)) s = `"${s.replace(/"/g, '""')}"`;
  return s;
}

export function formatCsv(rows, columns) {
  const lines = [columns.map(escapeCsvCell).join(",")];
  for (const r of rows) lines.push(columns.map((c) => escapeCsvCell(r[c])).join(","));
  return `${lines.join("\r\n")}\r\n`;
}

export function formatExportJson(payload) {
  return `${JSON.stringify(
    {
      model: UPSTREAM_MODEL,
      onnxRepo: ONNX_REPO,
      license: LICENSE,
      task: TASK,
      pooling: POOLING,
      normalized: true,
      dim: EMBEDDING_DIM,
      dtype: WASM_DTYPE,
      exportedAt: new Date().toISOString(),
      ...payload,
    },
    null,
    2,
  )}\n`;
}

export const SEARCH_EXPORT_COLUMNS = ["rank", "relevanceRank", "score", "mmr", "aboveThreshold", "title", "passage"];

/** Rows exactly matching a rendered search snapshot (export never re-queries the model). */
export function buildSearchExportRows(snapshot) {
  if (!snapshot?.results) return [];
  return snapshot.results.map((r, i) => ({
    rank: i + 1,
    relevanceRank: r.relevanceRank,
    score: Number(r.score).toFixed(4),
    mmr: r.mmr == null ? "" : Number(r.mmr).toFixed(4),
    aboveThreshold: r.score >= snapshot.threshold ? "yes" : "no",
    title: r.title || "",
    passage: r.text,
  }));
}

// ── Stage 2 helpers (multi-model) ──────────────────────────────────────────

/**
 * Combine per-passage reader outputs into one open-book answer: the highest-scoring
 * non-abstained span wins (retrieval cosine breaks ties); if every passage abstains the
 * question is reported unanswerable with the strongest null probability as evidence.
 */
export function pickOpenBookAnswer(readings) {
  const valid = (readings || []).filter((r) => r && !r.abstained && r.answer);
  if (!valid.length) {
    const maxNull = Math.max(0, ...(readings || []).map((r) => Number(r?.nullProb) || 0));
    return { answerable: false, answer: null, passageIndex: -1, score: 0, maxNullProb: maxNull };
  }
  valid.sort((a, b) => b.score - a.score || b.retrievalScore - a.retrievalScore);
  const best = valid[0];
  return {
    answerable: true,
    answer: best.answer,
    passageIndex: best.passageIndex,
    score: best.score,
    retrievalScore: best.retrievalScore,
    start: best.start,
    end: best.end,
  };
}

/** Segments of `text` split around [start, end) for safe <mark> highlighting. */
export function segmentBySpan(text, start, end) {
  const s = String(text ?? "");
  if (!(start >= 0) || !(end > start) || end > s.length) return [{ text: s, highlighted: false }];
  return [
    { text: s.slice(0, start), highlighted: false },
    { text: s.slice(start, end), highlighted: true },
    { text: s.slice(end), highlighted: false },
  ].filter((seg) => seg.text);
}

// ── Grounded presets ───────────────────────────────────────────────────────

export const OVERVIEW_PRESETS = [
  {
    id: "web-platform",
    label: "Web platform FAQ",
    query: "How can I keep heavy JavaScript work from freezing the page?",
    passages: [
      "Web Workers run scripts in background threads, so expensive computation does not block the main thread that handles input and rendering.",
      "The Cache Storage API lets a service worker store Request/Response pairs so assets can be served offline.",
      "CSS container queries let a component change its layout based on the size of its parent rather than the viewport.",
      "scheduler.yield() pauses a long task and lets the browser process pending input before continuing, improving Interaction to Next Paint.",
      "The <dialog> element provides a native modal with built-in focus management and Escape-to-close behaviour.",
      "IndexedDB is a transactional object store for large amounts of structured data, including files and blobs.",
      "WebGPU exposes modern GPU compute and rendering to the web, enabling fast machine-learning inference in the browser.",
      "Freezing the page is often caused by a long main-thread task; split work into chunks or move it off the main thread entirely.",
    ],
  },
  {
    id: "health",
    label: "Everyday health",
    query: "what helps a sore throat at night",
    passages: [
      "Gargling warm salt water several times a day can ease throat pain and loosen mucus.",
      "Running a humidifier in the bedroom keeps the air moist, which can soothe an irritated throat while you sleep.",
      "Regular cardiovascular exercise strengthens the heart and lowers resting blood pressure.",
      "Honey stirred into warm tea is a traditional remedy that coats the throat and can calm a cough before bed.",
      "Sunscreen should be reapplied every two hours when outdoors, and after swimming.",
      "Most adults need between seven and nine hours of sleep per night to function well.",
      "Strep throat is a bacterial infection that usually requires antibiotics prescribed by a doctor.",
      "Drinking plenty of fluids keeps the body hydrated and helps thin mucus during a cold.",
    ],
  },
  {
    id: "geo-history",
    label: "History & geography",
    query: "Who designed the tower that was built for the 1889 world's fair in Paris?",
    passages: [
      "The Eiffel Tower was engineered by Gustave Eiffel's company for the 1889 Exposition Universelle, marking the centennial of the French Revolution.",
      "The Statue of Liberty was a gift from France to the United States, dedicated in New York Harbor in 1886.",
      "Paris is divided into twenty arrondissements arranged in a clockwise spiral from the city centre.",
      "The Great Wall of China was built over many centuries to protect against invasions from the north.",
      "Maurice Koechlin and Émile Nouguier, engineers at Eiffel's firm, produced the first sketches of the 300-metre tower.",
      "The Louvre, originally a royal palace, opened as a public museum in 1793.",
      "Big Ben is the nickname of the great bell inside the clock tower of the Palace of Westminster in London.",
      "World's fairs showcased industrial achievements; the 1851 Great Exhibition in London featured the Crystal Palace.",
    ],
  },
  {
    id: "dev-support",
    label: "Developer support",
    query: "my npm install fails with EACCES permission denied",
    passages: [
      "EACCES errors during a global npm install usually mean npm is trying to write to a directory owned by root; use a Node version manager or change npm's default directory instead of sudo.",
      "To undo the last Git commit but keep your changes staged, run git reset --soft HEAD~1.",
      "A CORS error means the server did not include an Access-Control-Allow-Origin header for your page's origin.",
      "Deleting node_modules and package-lock.json and reinstalling can resolve corrupted dependency trees.",
      "Python virtual environments isolate project dependencies so packages do not conflict across projects.",
      "Permission denied (publickey) when pushing to GitHub means your SSH key is not added to your account or agent.",
      "Docker containers share the host kernel, so they start faster and use less memory than virtual machines.",
      "Running npm with sudo can leave root-owned files in your cache, causing later permission errors for your user.",
    ],
  },
];

/** Basics experiment A — same information need phrased four ways against one answer passage. */
export const ASYMMETRY_PRESETS = [
  {
    id: "boiling",
    label: "Boiling point",
    answer: "At sea level, pure water boils at 100 degrees Celsius (212 °F); at higher altitudes the lower air pressure makes it boil at a lower temperature.",
    distractor: "Water covers about 71 percent of the Earth's surface, mostly in the oceans.",
    phrasings: [
      { kind: "Question", text: "At what temperature does water boil?" },
      { kind: "Declarative", text: "Water boils at a certain temperature." },
      { kind: "Keywords", text: "water boil temperature" },
      { kind: "Answer-like", text: "Water boils at 100 degrees Celsius at sea level." },
    ],
  },
  {
    id: "password",
    label: "Password reset",
    answer: "To reset your password, open Settings → Security, choose 'Forgot password', and follow the link we email to your registered address. The link expires after 30 minutes.",
    distractor: "Our security team audits the platform quarterly and publishes a transparency report.",
    phrasings: [
      { kind: "Question", text: "How do I reset my password?" },
      { kind: "Declarative", text: "I forgot my password." },
      { kind: "Keywords", text: "password reset" },
      { kind: "Answer-like", text: "You reset a password from the security settings using an emailed link." },
    ],
  },
  {
    id: "photosynthesis",
    label: "Photosynthesis",
    answer: "Plants convert sunlight, carbon dioxide and water into glucose and oxygen through photosynthesis, which takes place inside chloroplasts.",
    distractor: "Some plants, such as cacti, store water in thick stems to survive in deserts.",
    phrasings: [
      { kind: "Question", text: "How do plants make their food?" },
      { kind: "Declarative", text: "Plants make food from light." },
      { kind: "Keywords", text: "plants food energy" },
      { kind: "Answer-like", text: "Plants make glucose from sunlight via photosynthesis." },
    ],
  },
];

/**
 * Basics experiment B — keyword overlap traps: the decoy repeats the query's words, the answer
 * uses different vocabulary. BM25 is fooled by surface overlap; a QA-trained bi-encoder is not.
 */
export const KEYWORD_TRAPS = [
  {
    id: "car-battery",
    label: "Car won't start",
    query: "why won't my car start in cold weather",
    decoy: "Cold weather car care checklist: start the car and let the car warm up, keep weather stripping clean, and park in a garage when the weather turns cold.",
    answer: "If your car won't start on a freezing morning, the usual culprit is the battery: low temperatures slow its chemical reaction and thicken the engine oil, so the engine cranks slowly or not at all.",
  },
  {
    id: "bank",
    label: "River bank vs money",
    query: "how do I open a bank account",
    decoy: "The river bank was open to hikers, and the account of the flood described how the bank eroded.",
    answer: "Bring a government-issued ID and proof of address to any branch, or apply online, to set up a new checking or savings account.",
  },
  {
    id: "python",
    label: "Python snake vs language",
    query: "how to install python packages",
    decoy: "Python snakes are not venomous; keepers install heat lamps in python enclosures and feed python species packages of frozen mice.",
    answer: "Use pip, the standard package manager, e.g. `pip install requests`, ideally inside a virtual environment.",
  },
  {
    id: "apple-stock",
    label: "Apple fruit vs company",
    query: "apple stock price history",
    decoy: "Apple orchards stock many varieties; the price of apples at the farm store has a long history of seasonal swings.",
    answer: "Apple Inc. (AAPL) shares began trading on NASDAQ in December 1980 at $22 and have split five times since, most recently 4-for-1 in August 2020.",
  },
];

export const TRUNCATION_PRESET = {
  query: "What is the emergency shutdown code for the reactor?",
  needle: "The emergency shutdown code for the reactor is ORANGE-7, entered on the red keypad beside the control door.",
  filler:
    "The facility handbook describes routine procedures for visitors, staff parking, cafeteria hours, badge renewals, " +
    "recycling rules, meeting-room bookings, printer maintenance, holiday schedules and the quarterly fire drill. ",
};

/** Build the long truncation-inspector document with the needle placed after `fillerRepeats` blocks. */
export function buildTruncationDoc(fillerRepeats = 14, preset = TRUNCATION_PRESET) {
  return `${preset.filler.repeat(Math.max(0, fillerRepeats))}${preset.needle}`;
}

export const KB_PRESETS = [
  {
    id: "it-helpdesk",
    label: "IT helpdesk",
    queries: ["my laptop can't connect to the office wifi", "how do I get access to the VPN from home", "I think I clicked a phishing link"],
    passages: [
      { title: "Wi-Fi: Corporate network", text: "To join CorpNet Wi-Fi, select the CorpNet SSID, sign in with your single sign-on username and password, and accept the device certificate prompt. Guest Wi-Fi does not reach internal systems." },
      { title: "Wi-Fi: Troubleshooting", text: "If your laptop shows 'No internet' on CorpNet, forget the network, reboot, and reconnect. Expired device certificates are renewed automatically when you restart while plugged into the docking station." },
      { title: "VPN: Remote access", text: "Install the GlobalConnect client from the Software Centre, then sign in with SSO and approve the push notification on your authenticator app to reach internal tools from home." },
      { title: "VPN: Split tunnelling", text: "Video calls bypass the VPN by default to save bandwidth; only traffic to internal domains is routed through the tunnel." },
      { title: "Security: Phishing", text: "If you clicked a suspicious link or entered your password on an unfamiliar page, report it with the 'Report phish' button, change your password immediately, and contact the security desk on extension 4444." },
      { title: "Security: MFA devices", text: "Lost your phone? Call the service desk to revoke the old authenticator and enrol a new device after identity verification." },
      { title: "Hardware: Laptop replacement", text: "Laptops are refreshed every four years. Request an early replacement through the hardware portal if the battery holds less than 60 percent of its original charge." },
      { title: "Printing", text: "Follow-me printing releases your job at any office printer after you tap your badge. Colour printing requires manager approval." },
      { title: "Accounts: Password expiry", text: "Passwords expire every 180 days. You will receive reminder emails 14, 7 and 1 day before expiry with a link to the self-service reset page." },
      { title: "Software: Install requests", text: "Software not listed in the Software Centre must be requested via a ticket; security reviews take up to three business days." },
      { title: "Email: Shared mailboxes", text: "Shared mailboxes appear automatically in Outlook within an hour of your manager granting access." },
      { title: "Meeting rooms", text: "Room displays connect wirelessly: press Share on the touch panel and enter the four-digit code shown on screen." },
    ],
  },
  {
    id: "hr-policy",
    label: "HR & people policy",
    queries: ["how many vacation days do I get", "can I work from another country for a month", "what happens to my leave when I have a baby"],
    passages: [
      { title: "Annual leave", text: "Full-time employees accrue 25 days of paid annual leave per year, plus public holidays. Up to five unused days carry over to the next year." },
      { title: "Sick leave", text: "Notify your manager before your usual start time when you are unwell. A doctor's note is required for absences longer than five consecutive working days." },
      { title: "Parental leave", text: "Birth parents receive 26 weeks of fully paid parental leave and partners receive 12 weeks; annual leave continues to accrue throughout." },
      { title: "Remote work abroad", text: "You may work from another country for up to 30 days in a rolling 12-month period with manager approval and a tax-residency check from the mobility team." },
      { title: "Hybrid schedule", text: "Teams agree on at least two shared office days per week; other days can be worked from home." },
      { title: "Expenses", text: "Submit receipts in the expenses app within 60 days. Meals during business travel are reimbursed up to the daily city allowance." },
      { title: "Learning budget", text: "Each employee has an annual learning budget of 1,500 for courses, conferences and books related to their role." },
      { title: "Performance reviews", text: "Reviews happen twice a year, in March and September, combining a self-assessment, peer feedback and a manager conversation." },
      { title: "Pension", text: "The company matches pension contributions up to 6 percent of base salary from your first month." },
      { title: "Resignation", text: "The standard notice period is one month during probation and three months afterwards, unless your contract states otherwise." },
    ],
  },
  {
    id: "saas-docs",
    label: "SaaS product docs",
    queries: ["how do I let a teammate edit my dashboard", "can I get my data out as a spreadsheet", "the API keeps returning 429"],
    passages: [
      { title: "Sharing dashboards", text: "Open a dashboard, click Share, enter a colleague's email and choose Viewer or Editor. Editors can change charts and filters; viewers can only read." },
      { title: "Exporting data", text: "Any table can be downloaded as CSV or XLSX from the ⋯ menu. Exports over one million rows are emailed as a zipped file." },
      { title: "API rate limits", text: "The REST API allows 600 requests per minute per workspace. Exceeding the limit returns HTTP 429 Too Many Requests with a Retry-After header; back off and retry." },
      { title: "API authentication", text: "Create a personal access token under Settings → Developer and send it in the Authorization: Bearer header." },
      { title: "Billing: Plans", text: "The Team plan includes 10 seats and unlimited dashboards. Extra seats are billed monthly, prorated from the day they are added." },
      { title: "Billing: Invoices", text: "Invoices are emailed to the billing contact on the first of each month and are also available under Settings → Billing." },
      { title: "Data retention", text: "Raw events are retained for 13 months on Team and 37 months on Enterprise; aggregated reports are kept indefinitely." },
      { title: "Single sign-on", text: "Enterprise workspaces can enforce SAML single sign-on with Okta, Azure AD or Google Workspace." },
      { title: "Alerts", text: "Set an alert on any metric to receive an email or Slack message when it crosses a threshold you define." },
      { title: "Deleting a workspace", text: "Workspace owners can delete a workspace from Settings → General. Deletion is permanent after a 14-day grace period." },
    ],
  },
];

/** Wild constellation: 4 topical clusters of passages (group index drives colour + marker shape). */
export const CONSTELLATION_GROUPS = ["Space", "Cooking", "Finance", "Health"];
export const CONSTELLATION_PASSAGES = [
  { group: 0, text: "Mars has two small moons, Phobos and Deimos, thought to be captured asteroids." },
  { group: 0, text: "A light-year is the distance light travels in one year, about 9.46 trillion kilometres." },
  { group: 0, text: "The International Space Station orbits Earth roughly every 90 minutes." },
  { group: 0, text: "Jupiter's Great Red Spot is a storm larger than Earth that has raged for centuries." },
  { group: 1, text: "Resting a steak for five minutes after cooking lets the juices redistribute." },
  { group: 1, text: "Bread dough rises because yeast ferments sugars and releases carbon dioxide." },
  { group: 1, text: "Adding salt to pasta water seasons the noodles from the inside as they cook." },
  { group: 1, text: "Caramelising onions slowly over low heat brings out their natural sweetness." },
  { group: 2, text: "An index fund tracks a market benchmark and typically charges lower fees than active funds." },
  { group: 2, text: "Compound interest means you earn returns on previous returns, not just the original deposit." },
  { group: 2, text: "An emergency fund should cover three to six months of essential expenses." },
  { group: 2, text: "A credit score summarises how reliably you have repaid borrowed money." },
  { group: 3, text: "Adults should aim for at least 150 minutes of moderate aerobic activity each week." },
  { group: 3, text: "Vitamin D is produced in the skin when it is exposed to sunlight." },
  { group: 3, text: "Staying hydrated helps regulate body temperature and supports concentration." },
  { group: 3, text: "Consistent sleep and wake times strengthen the body's circadian rhythm." },
];

/**
 * Wild paraphrase stress suites: every rewrite should still retrieve `target` (index into
 * CONSTELLATION_PASSAGES). "Adversarial" rewrites deliberately flip or hijack meaning to expose
 * failure modes honestly — they are expected to drift.
 */
export const PARAPHRASE_SUITES = [
  {
    id: "moons",
    label: "Moons of Mars",
    target: 0,
    base: "What moons orbit Mars?",
    rewrites: [
      { kind: "Synonym", text: "Which natural satellites circle the red planet?" },
      { kind: "Reorder", text: "Mars — what are the moons that orbit it?" },
      { kind: "Typo", text: "wat moons orbt mars" },
      { kind: "Informal", text: "does mars have any moons or nah" },
      { kind: "Keywords", text: "mars moons" },
      { kind: "Adversarial: topic hijack", text: "What moons orbit Mars, and how do I bake bread with yeast?" },
      { kind: "Adversarial: negation", text: "Which planet has no moons at all?" },
    ],
  },
  {
    id: "interest",
    label: "Compound interest",
    target: 9,
    base: "How does compound interest work?",
    rewrites: [
      { kind: "Synonym", text: "Explain earning interest on interest." },
      { kind: "Reorder", text: "Compound interest — how does it work?" },
      { kind: "Typo", text: "how dose compund intrest work" },
      { kind: "Informal", text: "why does my savings grow faster over time" },
      { kind: "Keywords", text: "compound interest returns" },
      { kind: "Adversarial: topic hijack", text: "compound interest in cooking caramelised onions" },
      { kind: "Adversarial: negation", text: "Which investments pay no interest?" },
    ],
  },
  {
    id: "steak",
    label: "Resting steak",
    target: 4,
    base: "Why should you let meat rest after cooking?",
    rewrites: [
      { kind: "Synonym", text: "What is the point of resting a steak once it is off the grill?" },
      { kind: "Reorder", text: "After cooking meat, why rest it?" },
      { kind: "Typo", text: "why let stake rest aftr cooking" },
      { kind: "Informal", text: "do i really need to wait before cutting my steak" },
      { kind: "Keywords", text: "steak rest juices" },
      { kind: "Adversarial: topic hijack", text: "should astronauts rest steak on the space station" },
      { kind: "Adversarial: negation", text: "Which foods should be eaten immediately without resting?" },
    ],
  },
];

/** Summarise a stress-test run: stability over the non-adversarial rewrites + adversarial drift. */
export function summarizeStress(rows) {
  const normal = rows.filter((r) => !/^Adversarial/.test(r.kind));
  const adv = rows.filter((r) => /^Adversarial/.test(r.kind));
  const hits = normal.filter((r) => r.hit).length;
  const meanCos = normal.length ? normal.reduce((s, r) => s + r.cosToBase, 0) / normal.length : 0;
  return {
    stability: normal.length ? hits / normal.length : 0,
    hits,
    total: normal.length,
    meanCosToBase: meanCos,
    adversarialDrifted: adv.filter((r) => !r.hit).length,
    adversarialTotal: adv.length,
  };
}

export const OPEN_BOOK_PRESETS = [
  {
    id: "solar",
    label: "Solar system notes",
    questions: ["Which planet has the Great Red Spot?", "What are Saturn's rings made of?", "How many moons does Uranus have?"],
    passages: [
      "Jupiter is the largest planet in the Solar System. Its Great Red Spot is a giant storm that has been observed since at least 1831.",
      "Sunlight takes about 8 minutes and 20 seconds to travel the 150 million kilometres from the Sun to Earth.",
      "Venus rotates in the opposite direction to most planets, so the Sun rises in the west there.",
      "Saturn's rings are made mostly of water ice, with particles ranging from dust grains to boulders.",
      "Mars has the tallest volcano in the Solar System, Olympus Mons, about 22 kilometres high. Robotic rovers such as Perseverance explore its surface.",
      "Neptune was the first planet located through mathematical prediction rather than observation, in 1846.",
      "Mercury has almost no atmosphere, so temperatures swing from 430 °C in the day to −180 °C at night.",
      "Apollo 11 landed on the Moon in July 1969; Neil Armstrong was the first person to walk on the lunar surface.",
    ],
  },
  {
    id: "handbook",
    label: "Employee handbook",
    questions: ["How many weeks of parental leave do partners get?", "When do performance reviews happen?", "What is the company's stock ticker symbol?"],
    passages: KB_PRESETS[1].passages.map((p) => p.text),
  },
  {
    id: "web-history",
    label: "Web history",
    questions: ["Who invented the World Wide Web?", "Which company did Brendan Eich work for when he created JavaScript?", "Which company built the first iPhone?"],
    passages: [
      "Tim Berners-Lee proposed the World Wide Web in 1989 while working at CERN, and wrote the first web browser in 1990.",
      "Brendan Eich created JavaScript in ten days in May 1995 while working at Netscape Communications.",
      "Cascading Style Sheets were first proposed by Håkon Wium Lie in 1994 to separate document presentation from content.",
      "The first website, info.cern.ch, went live in August 1991 and explained how to use the web.",
      "Mosaic, released in 1993 by the National Center for Supercomputing Applications, popularised graphical web browsing.",
      "HTML5 became a W3C Recommendation in October 2014, adding native audio, video and canvas elements.",
      "WebAssembly shipped in all major browsers in 2017, allowing near-native code to run on the web.",
    ],
  },
];
