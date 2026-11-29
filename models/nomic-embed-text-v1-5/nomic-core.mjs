// Pure, DOM-free math + data helpers for the Nomic Embed Text v1.5 suite
// (nomic-ai/nomic-embed-text-v1.5, Apache-2.0, 137M-param NomicBertModel, 768-d Matryoshka).
//
// Grounding (model card): every input MUST carry one of four task prefixes, and Matryoshka
// truncation is: mean-pool → layer_norm over the full 768-d hidden size → slice [:d] → L2 normalize.
// The worker returns the RAW (un-normalized) mean-pooled vector so every dimension below is exact.

export const SLUG = "nomic-embed-text-v1-5";
export const UPSTREAM_MODEL = "nomic-ai/nomic-embed-text-v1.5";
export const ONNX_REPO = "nomic-ai/nomic-embed-text-v1.5";
export const ONNX_FILE = "onnx/model_quantized.onnx";
export const TASK = "feature-extraction";
export const LICENSE = "apache-2.0";
export const ARCHITECTURE = "NomicBertModel";
export const PARAM_COUNT = "137M";
export const FULL_DIM = 768;
export const MATRYOSHKA_DIMS = Object.freeze([64, 128, 256, 512, 768]);
export const MAX_CONTEXT_TOKENS = 8192;
export const TRAINED_CONTEXT_TOKENS = 2048;
export const NUM_LAYERS = 12;
export const NUM_HEADS = 12;
export const ROTARY_BASE = 1000;
export const VOCAB_SIZE = 30528;
export const POOLING = "mean";
export const LAYER_NORM_EPS = 1e-5;
export const WASM_DTYPE = "q8";
export const WASM_SIZE_MB = 137.3; // onnx/model_quantized.onnx = 137,296,292 bytes (+0.71 MB tokenizer.json)
export const RERANKER_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2";
export const RERANKER_UPSTREAM = "cross-encoder/ms-marco-MiniLM-L-6-v2";
export const RERANKER_DTYPE = "q8";
export const RERANKER_SIZE_MB = 23.9; // onnx/model_quantized.onnx = 23,143,499 bytes + tokenizer

// ── Task prefixes (model card: "the text prompt must include a task instruction prefix") ──────

export const TASK_PREFIXES = Object.freeze({
  search_query: Object.freeze({
    key: "search_query",
    prefix: "search_query: ",
    label: "search_query:",
    use: "Embed a user question or search string for retrieval against documents.",
  }),
  search_document: Object.freeze({
    key: "search_document",
    prefix: "search_document: ",
    label: "search_document:",
    use: "Embed passages you index for RAG / semantic search.",
  }),
  clustering: Object.freeze({
    key: "clustering",
    prefix: "clustering: ",
    label: "clustering:",
    use: "Group texts by topic (k-means, agglomerative, dedup).",
  }),
  classification: Object.freeze({
    key: "classification",
    prefix: "classification: ",
    label: "classification:",
    use: "Features for a downstream classifier (sentiment, intent, label anchors).",
  }),
});
export const PREFIX_KEYS = Object.freeze(Object.keys(TASK_PREFIXES));

const PREFIX_RE = /^\s*(search_query|search_document|clustering|classification)\s*:\s*/i;

/** Return the task-prefix key a text already carries, or null. */
export function detectPrefix(text) {
  const m = PREFIX_RE.exec(String(text ?? ""));
  return m ? m[1].toLowerCase() : null;
}

/** Remove any leading Nomic task prefix. */
export function stripPrefix(text) {
  return String(text ?? "").replace(PREFIX_RE, "");
}

/**
 * Apply exactly one Nomic task prefix ("none" leaves the text raw). An existing prefix is replaced,
 * never doubled, so switching task never produces "search_query: search_document: …".
 */
export function formatWithPrefix(text, prefixKey = "search_document") {
  const body = stripPrefix(text).trim();
  if (!prefixKey || prefixKey === "none") return body;
  const spec = TASK_PREFIXES[prefixKey];
  if (!spec) throw new Error(`Unknown Nomic task prefix: ${prefixKey}`);
  return `${spec.prefix}${body}`;
}

// ── Vector math ───────────────────────────────────────────────────────────────

export function l2Norm(vec) {
  if (!vec || !vec.length) return 0;
  let s = 0;
  for (let i = 0; i < vec.length; i++) {
    const v = Number(vec[i]) || 0;
    s += v * v;
  }
  return Math.sqrt(s);
}

/** L2-normalize into a fresh Float32Array; zero vectors stay zero (never NaN). */
export function l2Normalize(vec) {
  const n = vec ? vec.length : 0;
  const out = new Float32Array(n);
  const norm = l2Norm(vec);
  if (norm > 1e-12) { for (let i = 0; i < n; i++) out[i] = (Number(vec[i]) || 0) / norm; }
  return { vector: out, norm };
}

export function countNaN(vec) {
  let c = 0;
  for (let i = 0; i < (vec?.length || 0); i++) if (!Number.isFinite(vec[i])) c++;
  return c;
}

export function dot(a, b) {
  const n = Math.min(a?.length || 0, b?.length || 0);
  let s = 0;
  for (let i = 0; i < n; i++) s += a[i] * b[i];
  return s;
}

export function cosineSimilarity(a, b) {
  if (!a || !b || !a.length || a.length !== b.length) return 0;
  let d = 0;
  let na = 0;
  let nb = 0;
  for (let i = 0; i < a.length; i++) {
    const x = Number(a[i]) || 0;
    const y = Number(b[i]) || 0;
    d += x * y;
    na += x * x;
    nb += y * y;
  }
  const den = Math.sqrt(na) * Math.sqrt(nb);
  if (den <= 1e-12) return 0;
  return Math.max(-1, Math.min(1, d / den));
}

export function cosineMatrix(vectors) {
  const n = Array.isArray(vectors) ? vectors.length : 0;
  const m = Array.from({ length: n }, () => new Array(n).fill(0));
  for (let i = 0; i < n; i++) {
    m[i][i] = 1;
    for (let j = i + 1; j < n; j++) {
      const s = cosineSimilarity(vectors[i], vectors[j]);
      m[i][j] = s;
      m[j][i] = s;
    }
  }
  return m;
}

/**
 * Parameter-free layer norm over the whole vector — equivalent to
 * `F.layer_norm(x, (768,))` / Transformers.js `layer_norm(x, [768])` with eps 1e-5.
 */
export function layerNorm(vec, eps = LAYER_NORM_EPS) {
  const n = vec ? vec.length : 0;
  const out = new Float32Array(n);
  if (!n) return out;
  let mean = 0;
  for (let i = 0; i < n; i++) mean += Number(vec[i]) || 0;
  mean /= n;
  let variance = 0;
  for (let i = 0; i < n; i++) {
    const c = (Number(vec[i]) || 0) - mean;
    variance += c * c;
  }
  variance /= n;
  const inv = 1 / Math.sqrt(variance + eps);
  for (let i = 0; i < n; i++) out[i] = ((Number(vec[i]) || 0) - mean) * inv;
  return out;
}

/**
 * EXACT Matryoshka truncation from the model card:
 * layer_norm(raw mean vector, [768]) → slice(0, dim) → L2 normalize.
 * Returns the unit vector plus the pre-normalization magnitude of the slice.
 */
export function matryoshkaEmbed(rawMean, dim = FULL_DIM) {
  const full = rawMean ? rawMean.length : 0;
  if (!MATRYOSHKA_DIMS.includes(dim) && !(dim > 0 && dim <= full)) {
    throw new Error(`Unsupported Matryoshka dimension ${dim}`);
  }
  const ln = layerNorm(rawMean);
  const sliced = ln.subarray(0, Math.min(dim, full));
  const { vector, norm } = l2Normalize(sliced);
  return { vector, sliceNorm: norm, dim: vector.length };
}

/** Matryoshka vectors at every supported dimension for one raw mean vector. */
export function matryoshkaAll(rawMean, dims = MATRYOSHKA_DIMS) {
  const out = {};
  for (const d of dims) out[d] = matryoshkaEmbed(rawMean, d).vector;
  return out;
}

/** Plain sentence-transformers style mean + L2 (no layer norm) for comparison. */
export function plainNormalize(rawMean) {
  return l2Normalize(rawMean).vector;
}

/** Inspectable stats for a vector (norm, range, strongest axes, NaN count). */
export function summarizeVector(vec) {
  const dim = vec?.length || 0;
  if (!dim) return { dim: 0, l2: 0, min: 0, max: 0, nanCount: 0, topDims: [] };
  let min = Infinity;
  let max = -Infinity;
  const idx = [];
  for (let i = 0; i < dim; i++) {
    const v = Number(vec[i]) || 0;
    if (v < min) min = v;
    if (v > max) max = v;
    idx.push({ index: i, value: v });
  }
  idx.sort((a, b) => Math.abs(b.value) - Math.abs(a.value));
  return { dim, l2: l2Norm(vec), min, max, nanCount: countNaN(vec), topDims: idx.slice(0, 5) };
}

// ── Storage / RAM calculator ──────────────────────────────────────────────────

export const PRECISIONS = Object.freeze([
  Object.freeze({ key: "float32", label: "float32", bitsPerDim: 32 }),
  Object.freeze({ key: "float16", label: "float16", bitsPerDim: 16 }),
  Object.freeze({ key: "int8", label: "int8 (scalar)", bitsPerDim: 8 }),
  Object.freeze({ key: "binary", label: "1-bit binary", bitsPerDim: 1 }),
]);

/** Exact bytes to store `count` vectors of `dim` dimensions at a precision. */
export function vectorBytes({ count = 1, dim = FULL_DIM, precision = "float32" } = {}) {
  const spec = PRECISIONS.find((p) => p.key === precision);
  if (!spec) throw new Error(`Unknown precision ${precision}`);
  const perVector = Math.ceil((dim * spec.bitsPerDim) / 8);
  return Math.max(0, Math.floor(count)) * perVector;
}

/** Storage table for every Matryoshka dim × precision with compression vs 768-d float32. */
export function storageTable(count = 1_000_000, dims = MATRYOSHKA_DIMS) {
  const baseline = vectorBytes({ count, dim: FULL_DIM, precision: "float32" });
  const rows = [];
  for (const dim of dims) {
    for (const p of PRECISIONS) {
      const bytes = vectorBytes({ count, dim, precision: p.key });
      rows.push({
        dim,
        precision: p.key,
        bytes,
        perVectorBytes: vectorBytes({ count: 1, dim, precision: p.key }),
        compression: bytes > 0 ? baseline / bytes : 0,
        savedPct: baseline > 0 ? (1 - bytes / baseline) * 100 : 0,
      });
    }
  }
  return { count, baselineBytes: baseline, rows };
}

export function formatBytes(bytes) {
  const b = Number(bytes) || 0;
  if (b < 1024) return `${b} B`;
  const units = ["KB", "MB", "GB", "TB"];
  let v = b;
  let u = -1;
  do {
    v /= 1024;
    u++;
  } while (v >= 1024 && u < units.length - 1);
  return `${v >= 100 ? v.toFixed(0) : v >= 10 ? v.toFixed(1) : v.toFixed(2)} ${units[u]}`;
}

// ── Ranking + retention metrics ───────────────────────────────────────────────

/** Rank docs against a query by cosine descending (ties broken by index for determinism). */
export function rankByQuery(queryVec, docVecs) {
  const scored = (docVecs || []).map((v, index) => ({
    index,
    score: cosineSimilarity(queryVec, v),
  }));
  scored.sort((a, b) => b.score - a.score || a.index - b.index);
  return scored.map((s, i) => ({ ...s, rank: i + 1 }));
}

/** Kendall tau-b between two equal-length score arrays (1 = identical ordering). */
export function kendallTau(scoresA, scoresB) {
  const n = Math.min(scoresA?.length || 0, scoresB?.length || 0);
  if (n < 2) return 1;
  let concordant = 0;
  let discordant = 0;
  let tiesA = 0;
  let tiesB = 0;
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      const da = Math.sign(scoresA[i] - scoresA[j]);
      const db = Math.sign(scoresB[i] - scoresB[j]);
      if (da === 0 && db === 0) continue;
      if (da === 0) tiesA++;
      else if (db === 0) tiesB++;
      else if (da === db) concordant++;
      else discordant++;
    }
  }
  const den = Math.sqrt((concordant + discordant + tiesA) * (concordant + discordant + tiesB));
  return den > 0 ? (concordant - discordant) / den : 1;
}

/** |top-k(reference) ∩ top-k(candidate)| / k, using ranking arrays from rankByQuery. */
export function recallAtK(referenceRanking, candidateRanking, k = 3) {
  const kk = Math.max(1, Math.min(k, referenceRanking?.length || 0));
  if (!referenceRanking?.length || !candidateRanking?.length) return 0;
  const ref = new Set(referenceRanking.slice(0, kk).map((r) => r.index));
  let hit = 0;
  for (const r of candidateRanking.slice(0, kk)) if (ref.has(r.index)) hit++;
  return hit / kk;
}

/**
 * Compare every Matryoshka dim against the 768-d reference for one query: Kendall tau over all
 * doc scores, top-1 agreement, recall@k, and (if `relevantIndex` given) whether top-1 is correct.
 */
export function retentionForQuery(
  queryRaw,
  docRaws,
  { dims = MATRYOSHKA_DIMS, k = 3, relevantIndex = null } = {},
) {
  const ref = rankByQuery(
    matryoshkaEmbed(queryRaw, FULL_DIM).vector,
    docRaws.map((r) => matryoshkaEmbed(r, FULL_DIM).vector),
  );
  const refScores = scoresByIndex(ref, docRaws.length);
  return dims.map((dim) => {
    const q = matryoshkaEmbed(queryRaw, dim).vector;
    const ranking = rankByQuery(q, docRaws.map((r) => matryoshkaEmbed(r, dim).vector));
    const scores = scoresByIndex(ranking, docRaws.length);
    return {
      dim,
      ranking,
      tau: kendallTau(refScores, scores),
      top1Agrees: ranking[0]?.index === ref[0]?.index,
      recallAtK: recallAtK(ref, ranking, k),
      top1Correct: relevantIndex == null ? null : ranking[0]?.index === relevantIndex,
      relevantRank: relevantIndex == null
        ? null
        : (ranking.find((r) => r.index === relevantIndex)?.rank ?? null),
      compression: FULL_DIM / dim,
    };
  });
}

function scoresByIndex(ranking, n) {
  const s = new Array(n).fill(0);
  for (const r of ranking) s[r.index] = r.score;
  return s;
}

/** Average a list of per-query retention rows into one curve point per dim. */
export function aggregateRetention(perQueryRows) {
  const byDim = new Map();
  for (const rows of perQueryRows || []) {
    for (const r of rows) {
      if (!byDim.has(r.dim)) byDim.set(r.dim, []);
      byDim.get(r.dim).push(r);
    }
  }
  return [...byDim.entries()].sort((a, b) => a[0] - b[0]).map(([dim, rows]) => {
    const n = rows.length || 1;
    const correct = rows.filter((r) => r.top1Correct != null);
    return {
      dim,
      queries: rows.length,
      meanTau: rows.reduce((s, r) => s + r.tau, 0) / n,
      top1Retention: rows.filter((r) => r.top1Agrees).length / n,
      meanRecallAtK: rows.reduce((s, r) => s + r.recallAtK, 0) / n,
      top1Accuracy: correct.length
        ? correct.filter((r) => r.top1Correct).length / correct.length
        : null,
      compression: FULL_DIM / dim,
    };
  });
}

// ── 1-bit binary quantization ─────────────────────────────────────────────────

/** Sign-binarize a vector into packed bits (bit = 1 when value > 0). */
export function binarize(vec) {
  const n = vec?.length || 0;
  const bits = new Uint8Array(Math.ceil(n / 8));
  for (let i = 0; i < n; i++) if (vec[i] > 0) bits[i >> 3] |= 1 << (i & 7);
  return bits;
}

const POPCOUNT = (() => {
  const t = new Uint8Array(256);
  for (let i = 0; i < 256; i++) t[i] = (i & 1) + t[i >> 1];
  return t;
})();

export function hammingDistance(a, b) {
  const n = Math.min(a?.length || 0, b?.length || 0);
  let d = 0;
  for (let i = 0; i < n; i++) d += POPCOUNT[a[i] ^ b[i]];
  return d;
}

/** Rank docs by Hamming distance of binarized vectors (ascending), with similarity = 1 - d/dim. */
export function hammingRank(queryVec, docVecs) {
  const qb = binarize(queryVec);
  const dim = queryVec?.length || 1;
  const scored = (docVecs || []).map((v, index) => {
    const distance = hammingDistance(qb, binarize(v));
    return { index, distance, score: 1 - distance / dim };
  });
  scored.sort((a, b) => a.distance - b.distance || a.index - b.index);
  return scored.map((s, i) => ({ ...s, rank: i + 1 }));
}

// ── Deterministic 2D PCA + Procrustes alignment (for the morphing constellation) ─────────────

function normalizeInPlace(arr) {
  let s = 0;
  for (let i = 0; i < arr.length; i++) s += arr[i] * arr[i];
  const n = Math.sqrt(s);
  if (n > 1e-12) { for (let i = 0; i < arr.length; i++) arr[i] /= n; }
  return n;
}

function seedVector(n, off) {
  const v = new Array(n);
  for (let i = 0; i < n; i++) {
    v[i] = Math.sin((i + 1) * (1.6180339887 + off * 0.7320508)) +
      0.15 * Math.cos((i + 2) * (off + 1.3));
  }
  normalizeInPlace(v);
  return v;
}

function topEigen(M, n, off) {
  let v = seedVector(n, off);
  let lambda = 0;
  for (let it = 0; it < 300; it++) {
    const w = new Array(n).fill(0);
    for (let i = 0; i < n; i++) {
      let s = 0;
      for (let j = 0; j < n; j++) s += M[i][j] * v[j];
      w[i] = s;
    }
    let ray = 0;
    for (let i = 0; i < n; i++) ray += v[i] * w[i];
    if (normalizeInPlace(w) < 1e-12) return [v, 0];
    let mi = 0;
    for (let i = 1; i < n; i++) if (Math.abs(w[i]) > Math.abs(w[mi])) mi = i;
    if (w[mi] < 0) { for (let i = 0; i < n; i++) w[i] = -w[i]; }
    let diff = 0;
    for (let i = 0; i < n; i++) diff += Math.abs(w[i] - v[i]);
    v = w;
    lambda = Math.max(0, ray);
    if (diff < 1e-10) break;
  }
  return [v, lambda];
}

/** Deterministic 2D PCA via the centered Gram matrix; returns points + explained variance. */
export function fitPca2D(vectors) {
  const n = vectors?.length || 0;
  const d = n ? vectors[0].length : 0;
  if (n < 2 || !d) {
    return {
      points: Array.from({ length: n }, () => ({ x: 0, y: 0 })),
      explained: 0,
      explainedRatios: [0, 0],
    };
  }
  const mean = new Float64Array(d);
  for (const v of vectors) for (let k = 0; k < d; k++) mean[k] += v[k] / n;
  const X = vectors.map((v) => {
    const r = new Float64Array(d);
    for (let k = 0; k < d; k++) r[k] = v[k] - mean[k];
    return r;
  });
  const G = Array.from({ length: n }, () => new Array(n).fill(0));
  let total = 0;
  for (let i = 0; i < n; i++) {
    for (let j = i; j < n; j++) {
      let s = 0;
      for (let k = 0; k < d; k++) s += X[i][k] * X[j][k];
      G[i][j] = s;
      G[j][i] = s;
      if (i === j) total += s;
    }
  }
  const [u1, l1] = topEigen(G, n, 0);
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) G[i][j] -= l1 * u1[i] * u1[j];
  const [u2, l2] = topEigen(G, n, 1);
  const s1 = Math.sqrt(Math.max(l1, 0));
  const s2 = Math.sqrt(Math.max(l2, 0));
  const points = u1.map((a, i) => ({ x: a * s1, y: u2[i] * s2 }));
  const r1 = total > 1e-12 ? l1 / total : 0;
  const r2 = total > 1e-12 ? l2 / total : 0;
  return { points, explained: Math.min(1, r1 + r2), explainedRatios: [r1, r2] };
}

/**
 * Orthogonal Procrustes in 2D: rotate/reflect `source` points (after centering) to best match
 * `target`, so a dimension change morphs smoothly instead of flipping PCA axes.
 */
export function alignPoints2D(source, target) {
  const n = Math.min(source?.length || 0, target?.length || 0);
  if (!n) return [];
  const c = (pts) => {
    let x = 0;
    let y = 0;
    for (let i = 0; i < n; i++) {
      x += pts[i].x / n;
      y += pts[i].y / n;
    }
    return { x, y };
  };
  const cs = c(source);
  const ct = c(target);
  let a = 0;
  let b = 0;
  let cc = 0;
  let dd = 0;
  for (let i = 0; i < n; i++) {
    const sx = source[i].x - cs.x;
    const sy = source[i].y - cs.y;
    const tx = target[i].x - ct.x;
    const ty = target[i].y - ct.y;
    a += sx * tx;
    b += sx * ty;
    cc += sy * tx;
    dd += sy * ty;
  }
  // Best proper rotation vs best reflection; pick the lower residual.
  const thetaR = Math.atan2(b - cc, a + dd);
  const thetaF = Math.atan2(b + cc, a - dd);
  const apply = (theta, reflect) =>
    source.slice(0, n).map((p) => {
      const x = p.x - cs.x;
      const y = reflect ? -(p.y - cs.y) : p.y - cs.y;
      return {
        x: x * Math.cos(theta) - y * Math.sin(theta) + ct.x,
        y: x * Math.sin(theta) + y * Math.cos(theta) + ct.y,
      };
    });
  const err = (pts) =>
    pts.reduce((s, p, i) => s + (p.x - target[i].x) ** 2 + (p.y - target[i].y) ** 2, 0);
  const rot = apply(thetaR, false);
  const ref = apply(thetaF, true);
  return err(ref) < err(rot) - 1e-12 ? ref : rot;
}

/** Scale points so their RMS radius is 1 (keeps morph frames comparable). */
export function normalizeSpread(points) {
  const n = points?.length || 0;
  if (!n) return [];
  let cx = 0;
  let cy = 0;
  for (const p of points) {
    cx += p.x / n;
    cy += p.y / n;
  }
  let r = 0;
  for (const p of points) r += ((p.x - cx) ** 2 + (p.y - cy) ** 2) / n;
  const s = r > 1e-12 ? 1 / Math.sqrt(r) : 1;
  return points.map((p) => ({ x: (p.x - cx) * s, y: (p.y - cy) * s }));
}

export function lerpPoints(a, b, t) {
  const tt = Math.max(0, Math.min(1, t));
  return (a || []).map((p, i) => ({
    x: p.x + ((b[i]?.x ?? p.x) - p.x) * tt,
    y: p.y + ((b[i]?.y ?? p.y) - p.y) * tt,
  }));
}

// ── Clustering (deterministic) ────────────────────────────────────────────────

function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function sqDist(a, b) {
  let s = 0;
  for (let i = 0; i < a.length; i++) {
    const d = a[i] - b[i];
    s += d * d;
  }
  return s;
}

/** Seeded k-means++ on unit vectors (spherical: centroids re-normalized each step). */
export function kMeans(vectors, k, { seed = 7, maxIter = 50 } = {}) {
  const n = vectors?.length || 0;
  const kk = Math.max(1, Math.min(k, n));
  if (!n) return { assignments: [], centroids: [], iterations: 0, inertia: 0 };
  const rand = mulberry32(seed);
  const centroids = [Float32Array.from(vectors[Math.floor(rand() * n)])];
  while (centroids.length < kk) {
    const d2 = vectors.map((v) => Math.min(...centroids.map((c) => sqDist(v, c))));
    const total = d2.reduce((s, x) => s + x, 0);
    let pick = 0;
    if (total > 0) {
      let r = rand() * total;
      for (let i = 0; i < n; i++) {
        r -= d2[i];
        if (r <= 0) {
          pick = i;
          break;
        }
      }
    } else pick = centroids.length % n;
    centroids.push(Float32Array.from(vectors[pick]));
  }
  let assignments = new Array(n).fill(0);
  let iterations = 0;
  for (; iterations < maxIter; iterations++) {
    let changed = iterations === 0;
    for (let i = 0; i < n; i++) {
      let best = 0;
      let bestD = Infinity;
      for (let c = 0; c < kk; c++) {
        const d = sqDist(vectors[i], centroids[c]);
        if (d < bestD) {
          bestD = d;
          best = c;
        }
      }
      if (assignments[i] !== best) changed = true;
      assignments[i] = best;
    }
    for (let c = 0; c < kk; c++) {
      const members = vectors.filter((_, i) => assignments[i] === c);
      if (!members.length) continue;
      const m = new Float32Array(vectors[0].length);
      for (const v of members) for (let j = 0; j < m.length; j++) m[j] += v[j];
      centroids[c] = l2Normalize(m).vector;
    }
    if (!changed) break;
  }
  assignments = relabelByFirstSeen(assignments);
  const means = new Map();
  vectors.forEach((v, i) => {
    const a = assignments[i];
    if (!means.has(a)) means.set(a, { sum: new Float64Array(v.length), n: 0 });
    const m = means.get(a);
    for (let j = 0; j < v.length; j++) m.sum[j] += v[j];
    m.n++;
  });
  let inertia = 0;
  vectors.forEach((v, i) => {
    const m = means.get(assignments[i]);
    for (let j = 0; j < v.length; j++) inertia += (v[j] - m.sum[j] / m.n) ** 2;
  });
  return { assignments, iterations: Math.min(iterations + 1, maxIter), inertia, k: kk };
}

/** Average-linkage agglomerative clustering on cosine distance down to k clusters. */
export function agglomerative(vectors, k) {
  const n = vectors?.length || 0;
  const kk = Math.max(1, Math.min(k, n));
  if (!n) return { assignments: [], merges: [] };
  const sim = cosineMatrix(vectors);
  let clusters = Array.from({ length: n }, (_, i) => [i]);
  const merges = [];
  while (clusters.length > kk) {
    let bi = 0;
    let bj = 1;
    let best = -Infinity;
    for (let i = 0; i < clusters.length; i++) {
      for (let j = i + 1; j < clusters.length; j++) {
        let s = 0;
        for (const a of clusters[i]) for (const b of clusters[j]) s += sim[a][b];
        s /= clusters[i].length * clusters[j].length;
        if (s > best) {
          best = s;
          bi = i;
          bj = j;
        }
      }
    }
    merges.push({ a: clusters[bi].slice(), b: clusters[bj].slice(), similarity: best });
    clusters[bi] = clusters[bi].concat(clusters[bj]);
    clusters = clusters.filter((_, idx) => idx !== bj);
  }
  const assignments = new Array(n).fill(0);
  clusters.forEach((members, c) => members.forEach((i) => (assignments[i] = c)));
  return { assignments: relabelByFirstSeen(assignments), merges };
}

function relabelByFirstSeen(assignments) {
  const map = new Map();
  return assignments.map((a) => {
    if (!map.has(a)) map.set(a, map.size);
    return map.get(a);
  });
}

/** Mean silhouette coefficient with cosine distance (−1…1; higher = tighter, better separated). */
export function silhouetteScore(vectors, assignments) {
  const n = vectors?.length || 0;
  const labels = new Set(assignments);
  if (n < 3 || labels.size < 2) return 0;
  const sim = cosineMatrix(vectors);
  let total = 0;
  for (let i = 0; i < n; i++) {
    const byLabel = new Map();
    for (let j = 0; j < n; j++) {
      if (i === j) continue;
      const l = assignments[j];
      if (!byLabel.has(l)) byLabel.set(l, []);
      byLabel.get(l).push(1 - sim[i][j]);
    }
    const own = byLabel.get(assignments[i]) || [];
    if (!own.length) continue;
    const a = own.reduce((s, x) => s + x, 0) / own.length;
    let b = Infinity;
    for (const [l, ds] of byLabel) {
      if (l !== assignments[i]) {
        b = Math.min(
          b,
          ds.reduce((s, x) => s + x, 0) / ds.length,
        );
      }
    }
    total += (b - a) / Math.max(a, b, 1e-12);
  }
  return total / n;
}

/** Adjusted-free agreement: fraction of item pairs whose same/different-cluster relation matches. */
export function pairAgreement(assignA, assignB) {
  const n = Math.min(assignA?.length || 0, assignB?.length || 0);
  if (n < 2) return 1;
  let agree = 0;
  let total = 0;
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      total++;
      if ((assignA[i] === assignA[j]) === (assignB[i] === assignB[j])) agree++;
    }
  }
  return agree / total;
}

// ── 3-tier Matryoshka funnel (64-d filter → 768-d score → cross-encoder) ─────────────────────

/**
 * Stage A: score every doc at `coarseDim`, keep `shortlist`. Stage B: re-score the shortlist at
 * 768-d and keep `rerankK` for the cross-encoder. Returns both tiers + FLOP-ish cost accounting.
 */
export function funnelRetrieve(
  queryRaw,
  docRaws,
  { coarseDim = 64, shortlist = 8, rerankK = 4 } = {},
) {
  const n = docRaws?.length || 0;
  const sl = Math.max(1, Math.min(shortlist, n));
  const rk = Math.max(1, Math.min(rerankK, sl));
  const qC = matryoshkaEmbed(queryRaw, coarseDim).vector;
  const coarse = rankByQuery(qC, docRaws.map((r) => matryoshkaEmbed(r, coarseDim).vector));
  const shortIdx = coarse.slice(0, sl).map((r) => r.index);
  const qF = matryoshkaEmbed(queryRaw, FULL_DIM).vector;
  const fine = shortIdx
    .map((index) => ({
      index,
      score: cosineSimilarity(qF, matryoshkaEmbed(docRaws[index], FULL_DIM).vector),
    }))
    .sort((a, b) => b.score - a.score || a.index - b.index)
    .map((r, i) => ({
      ...r,
      rank: i + 1,
      coarseRank: coarse.find((c) => c.index === r.index).rank,
    }));
  const fullRanking = rankByQuery(qF, docRaws.map((r) => matryoshkaEmbed(r, FULL_DIM).vector));
  return {
    coarseDim,
    coarse,
    shortlist: shortIdx,
    fine,
    rerankCandidates: fine.slice(0, rk).map((r) => r.index),
    fullRanking,
    shortlistRecall: recallAtK(fullRanking, coarse, sl),
    multiplyAdds: n * coarseDim + sl * FULL_DIM,
    bruteForceMultiplyAdds: n * FULL_DIM,
  };
}

/** Rank movements across tiers for a bump chart: [{index, ranks:[r0, r1, r2]}]. */
export function rankShifts(tiers) {
  const ids = new Set();
  for (const t of tiers) for (const r of t) ids.add(r.index);
  return [...ids].map((index) => ({
    index,
    ranks: tiers.map((t) => t.find((r) => r.index === index)?.rank ?? null),
  }));
}

// ── Documents: parsing + formula-safe export ──────────────────────────────────

/** RFC 4180 CSV parser (quoted fields, escaped quotes, CRLF/LF, embedded newlines). */
export function parseCsv(text) {
  const src = String(text ?? "").replace(/^\uFEFF/, "");
  const rows = [];
  let row = [];
  let field = "";
  let q = false;
  for (let i = 0; i < src.length; i++) {
    const ch = src[i];
    if (q) {
      if (ch === '"') {
        if (src[i + 1] === '"') {
          field += '"';
          i++;
        } else q = false;
      } else field += ch;
    } else if (ch === '"' && field === "") q = true;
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
  if (field !== "" || row.length) {
    row.push(field);
    rows.push(row);
  }
  return rows.filter((r) => r.some((c) => c.trim() !== ""));
}

const TEXT_KEYS = [
  "text",
  "content",
  "body",
  "document",
  "passage",
  "description",
  "abstract",
  "summary",
];
const TITLE_KEYS = ["title", "name", "heading", "id"];
export const MAX_DOC_CHARS = 6000;
export const MAX_DOCS = 200;

function clipDoc(s) {
  const t = String(s ?? "").replace(/\s+/g, " ").trim();
  return t.length > MAX_DOC_CHARS ? t.slice(0, MAX_DOC_CHARS) : t;
}

/**
 * Parse an uploaded/pasted file into documents. Supports .txt (blank-line paragraphs, falling back
 * to lines), .md (heading sections), .json (string array / object array / {documents:[…]}), .csv
 * (text-like column, else longest column). Strips any pre-existing Nomic prefix.
 */
export function parseDocuments(raw, filename = "pasted.txt") {
  const name = String(filename || "").toLowerCase();
  const text = String(raw ?? "").replace(/\r\n?/g, "\n");
  const warnings = [];
  let format = "txt";
  let docs = [];
  if (name.endsWith(".json")) {
    format = "json";
    let data;
    try {
      data = JSON.parse(text);
    } catch (e) {
      throw new Error(`Invalid JSON: ${e.message}`);
    }
    const arr = Array.isArray(data)
      ? data
      : Array.isArray(data?.documents)
      ? data.documents
      : Array.isArray(data?.items)
      ? data.items
      : null;
    if (!arr) throw new Error("JSON must be an array, or an object with a documents/items array.");
    docs = arr.map((item, i) => {
      if (typeof item === "string") return { title: `Item ${i + 1}`, text: item };
      if (item && typeof item === "object") {
        const tk = TEXT_KEYS.find((k) => typeof item[k] === "string");
        const hk = TITLE_KEYS.find((k) => item[k] != null);
        return { title: hk ? String(item[hk]) : `Item ${i + 1}`, text: tk ? item[tk] : "" };
      }
      return { title: `Item ${i + 1}`, text: "" };
    });
  } else if (name.endsWith(".csv")) {
    format = "csv";
    const rows = parseCsv(text);
    if (rows.length < 2) throw new Error("CSV needs a header row plus at least one data row.");
    const header = rows[0].map((h) => h.trim().toLowerCase());
    let col = header.findIndex((h) => TEXT_KEYS.includes(h));
    if (col < 0) {
      const lens = header.map((_, c) => rows.slice(1).reduce((s, r) => s + (r[c]?.length || 0), 0));
      col = lens.indexOf(Math.max(...lens));
      warnings.push(`No text/content column — using longest column "${rows[0][col]}".`);
    }
    const tcol = header.findIndex((h) => TITLE_KEYS.includes(h));
    docs = rows.slice(1).map((r, i) => ({
      title: tcol >= 0 && r[tcol]?.trim() ? r[tcol] : `Row ${i + 1}`,
      text: r[col] ?? "",
    }));
  } else if (name.endsWith(".md") || name.endsWith(".markdown")) {
    format = "md";
    const sections = text.split(/\n(?=#{1,6}\s)/);
    for (const sec of sections) {
      const m = /^#{1,6}\s+(.+)\n?([\s\S]*)$/.exec(sec.trim());
      const title = m ? m[1].trim() : `Section ${docs.length + 1}`;
      const body = (m ? m[2] : sec).replace(/[*_`>#]+/g, " ");
      for (const para of body.split(/\n\s*\n+/)) {
        if (para.trim()) docs.push({ title, text: para });
      }
    }
  } else {
    format = "txt";
    const paras = text.split(/\n\s*\n+/).filter((p) => p.trim());
    const parts = paras.length > 1 ? paras : text.split(/\n+/);
    docs = parts.map((p, i) => ({ title: `Doc ${i + 1}`, text: p }));
  }
  docs = docs.map((d) => ({
    title: clipDoc(d.title).slice(0, 120),
    text: clipDoc(stripPrefix(d.text)),
  })).filter((d) => d.text);
  if (docs.length > MAX_DOCS) {
    warnings.push(`Kept the first ${MAX_DOCS} of ${docs.length} documents.`);
    docs = docs.slice(0, MAX_DOCS);
  }
  return { docs: docs.map((d, i) => ({ id: i + 1, ...d })), format, warnings };
}

const CSV_FORMULA_RE = /^[\t\r\n ]*[=+\-@]|^[\t\r\n]/;

/** Formula-safe RFC 4180 cell: neutralize leading = + - @ / control chars, then quote. */
export function escapeCsvCell(value) {
  let s = value == null ? "" : String(value);
  if (CSV_FORMULA_RE.test(s)) s = `'${s}`;
  if (/[",\r\n]/.test(s)) return `"${s.replace(/"/g, '""')}"`;
  return s;
}

export function formatExportCsv(rows, columns) {
  const cols = Array.isArray(columns) ? columns : [];
  const lines = [cols.map(escapeCsvCell).join(",")];
  for (const r of rows || []) lines.push(cols.map((c) => escapeCsvCell(r?.[c])).join(","));
  return lines.join("\r\n") + "\r\n";
}

export function formatExportJson(payload) {
  return JSON.stringify(
    {
      model: "nomic-ai/nomic-embed-text-v1.5",
      onnxFile: ONNX_FILE,
      dtype: WASM_DTYPE,
      license: LICENSE,
      pooling: POOLING,
      matryoshka: "layer_norm → slice → L2",
      exportedAt: new Date().toISOString(),
      ...payload,
    },
    null,
    2,
  );
}

/** Markdown table export; pipes/newlines escaped, formula prefixes neutralized. */
export function formatExportMarkdown(rows, columns) {
  const cell = (v) => {
    let s = v == null ? "" : String(v);
    if (CSV_FORMULA_RE.test(s)) s = `'${s}`;
    return s.replace(/\|/g, "\\|").replace(/\r?\n/g, " ");
  };
  const cols = Array.isArray(columns) ? columns : [];
  const out = [`| ${cols.map(cell).join(" | ")} |`, `| ${cols.map(() => "---").join(" | ")} |`];
  for (const r of rows || []) out.push(`| ${cols.map((c) => cell(r?.[c])).join(" | ")} |`);
  return out.join("\n") + "\n";
}

export function estimateTokens(text) {
  const t = String(text ?? "").trim();
  return t ? Math.max(1, Math.round(t.split(/\s+/).length * 1.3)) : 0;
}

// ── Grounded presets ──────────────────────────────────────────────────────────

/** Overview: query + mixed corpus (paraphrase targets + near-miss distractors). */
export const OVERVIEW_PRESETS = Object.freeze([
  Object.freeze({
    id: "web-platform",
    label: "Web platform RAG",
    query: "How can I run a neural network inside the browser without a server?",
    docs: Object.freeze([
      "Transformers.js executes ONNX models client-side using WebAssembly or WebGPU, so inference never leaves the user's device.",
      "WebGPU exposes compute shaders to JavaScript, letting pages run matrix multiplications on the graphics card.",
      "Service workers intercept network requests and can cache assets for offline use.",
      "A Kubernetes cluster schedules containers across nodes and restarts failed pods automatically.",
      "CSS container queries let a component adapt its layout to the size of its parent rather than the viewport.",
      "Server-side GPU inference endpoints bill per token and add a network round trip to every request.",
      "Sourdough starters need regular feeding with flour and water to keep the yeast culture active.",
      "IndexedDB and the Origin Private File System give web apps durable storage for large binary blobs.",
    ]),
  }),
  Object.freeze({
    id: "support",
    label: "Customer support",
    query: "my card was charged twice for the same order",
    docs: Object.freeze([
      "Duplicate charges usually appear when a payment is retried; the extra authorization drops off within 3–5 business days.",
      "To request a refund for a double payment, open Orders, choose the order, and select Report a billing problem.",
      "Shipping times vary by region; standard delivery takes 4–7 business days.",
      "You can change your account password from Settings → Security at any time.",
      "Gift cards cannot be exchanged for cash and do not expire.",
      "If a package arrives damaged, photograph it and contact us within 14 days for a replacement.",
      "We accept Visa, Mastercard, American Express, and PayPal at checkout.",
      "Subscription renewals are billed on the same calendar day each month.",
    ]),
  }),
  Object.freeze({
    id: "science",
    label: "Science Q&A",
    query: "why is the sky blue during the day",
    docs: Object.freeze([
      "Rayleigh scattering makes shorter blue wavelengths of sunlight scatter far more strongly off air molecules than red light.",
      "At sunset light travels through more atmosphere, so blue is scattered away and reds and oranges dominate.",
      "The ocean looks blue mainly because water absorbs red wavelengths more strongly than blue ones.",
      "Photosynthesis converts carbon dioxide and water into glucose using energy from sunlight.",
      "Mars appears red because iron oxide dust covers much of its surface.",
      "Clouds look white because their water droplets scatter all visible wavelengths roughly equally.",
      "A rainbow forms when sunlight is refracted, reflected, and dispersed inside raindrops.",
      "Plate tectonics explains how continents drift slowly across the Earth's mantle.",
    ]),
  }),
]);

/**
 * Basics benchmark: 12-doc corpus + 8 queries, each with ONE known relevant doc index — used to
 * measure Matryoshka retention across dims and prefix-discipline effects.
 */
export const BENCHMARK = Object.freeze({
  docs: Object.freeze([
    "The Eiffel Tower in Paris was completed in 1889 for the World's Fair and stands about 330 metres tall.",
    "Photosynthesis in plant chloroplasts turns sunlight, water, and carbon dioxide into sugar and oxygen.",
    "A Roth IRA is funded with after-tax dollars, so qualified withdrawals in retirement are tax-free.",
    "Python list comprehensions build a new list by applying an expression to each item of an iterable.",
    "Regular aerobic exercise strengthens the heart and lowers resting blood pressure over time.",
    "The Great Barrier Reef off Queensland is the world's largest coral reef system.",
    "Espresso is brewed by forcing hot water through finely ground coffee at around nine bars of pressure.",
    "TCP guarantees ordered, reliable delivery using sequence numbers, acknowledgements, and retransmission.",
    "Vaccines train the immune system by exposing it to a harmless piece or version of a pathogen.",
    "Index funds track a market benchmark passively, which keeps their management fees low.",
    "Black holes form when massive stars collapse and their gravity becomes strong enough to trap light.",
    "Sourdough bread rises thanks to wild yeast and lactic acid bacteria living in the starter.",
  ]),
  queries: Object.freeze([
    Object.freeze({ q: "how tall is the iron tower in France", relevant: 0 }),
    Object.freeze({ q: "how do plants make food from light", relevant: 1 }),
    Object.freeze({ q: "retirement account where you pay tax up front", relevant: 2 }),
    Object.freeze({ q: "concise syntax to create lists in python", relevant: 3 }),
    Object.freeze({ q: "does cardio help blood pressure", relevant: 4 }),
    Object.freeze({ q: "what protocol makes sure packets arrive in order", relevant: 7 }),
    Object.freeze({ q: "cheap passive investing that follows the S&P 500", relevant: 9 }),
    Object.freeze({ q: "what happens when a giant star collapses", relevant: 10 }),
  ]),
});

/** Prefix-discipline variants compared on Basics. */
export const PREFIX_VARIANTS = Object.freeze([
  Object.freeze({
    id: "correct",
    label: "search_query: → search_document:",
    query: "search_query",
    doc: "search_document",
  }),
  Object.freeze({ id: "none", label: "No prefixes", query: "none", doc: "none" }),
  Object.freeze({
    id: "swapped",
    label: "Swapped (search_document: → search_query:)",
    query: "search_document",
    doc: "search_query",
  }),
  Object.freeze({
    id: "clustering",
    label: "clustering: on both sides",
    query: "clustering",
    doc: "clustering",
  }),
]);

/** Practical sample corpus (also exported as a downloadable example file). */
export const PRACTICAL_SAMPLE = Object.freeze([
  Object.freeze({
    title: "Refund window",
    text:
      "Customers can return unused items within 30 days of delivery for a full refund to the original payment method.",
  }),
  Object.freeze({
    title: "Damaged parcel",
    text:
      "If your order arrives broken or crushed, send us photos within 14 days and we will ship a replacement at no cost.",
  }),
  Object.freeze({
    title: "Double charge",
    text:
      "A duplicate card charge is usually a pending authorization from a retried payment and disappears within five business days.",
  }),
  Object.freeze({
    title: "Password reset",
    text: "Use the Forgot password link on the sign-in page to receive a one-time reset email.",
  }),
  Object.freeze({
    title: "Two-factor",
    text:
      "Turn on two-factor authentication in Security settings to require a code from your authenticator app at login.",
  }),
  Object.freeze({
    title: "Locked account",
    text:
      "After five failed sign-in attempts your account is locked for 15 minutes to protect against password guessing.",
  }),
  Object.freeze({
    title: "Express shipping",
    text:
      "Express delivery arrives in one to two business days and costs an extra 9.99 at checkout.",
  }),
  Object.freeze({
    title: "International",
    text:
      "We ship to over forty countries; import duties and taxes are calculated and collected at checkout.",
  }),
  Object.freeze({
    title: "Tracking",
    text:
      "A tracking link is emailed as soon as your parcel leaves the warehouse, usually within 24 hours.",
  }),
  Object.freeze({
    title: "Cancel plan",
    text:
      "You can cancel your subscription anytime from Billing; access continues until the end of the paid period.",
  }),
  Object.freeze({
    title: "Upgrade plan",
    text:
      "Upgrading mid-cycle charges a prorated amount for the remaining days of the current billing period.",
  }),
  Object.freeze({
    title: "Invoices",
    text: "Download PDF invoices for every payment from the Billing history page.",
  }),
]);

export const PRACTICAL_QUERIES = Object.freeze([
  "I was billed two times for one purchase",
  "my package showed up smashed",
  "how do I stop paying for the monthly plan",
  "can't log in after too many tries",
]);

/** Wild constellation: 4 topics × 5 sentences for the 2D Matryoshka morph. */
export const CONSTELLATION = Object.freeze([
  Object.freeze({
    topic: "Space",
    text: "The James Webb telescope captured infrared images of distant galaxies.",
  }),
  Object.freeze({
    topic: "Space",
    text: "Astronauts aboard the space station conduct microgravity experiments.",
  }),
  Object.freeze({
    topic: "Space",
    text: "A rover drilled into Martian rock to search for ancient microbial life.",
  }),
  Object.freeze({
    topic: "Space",
    text: "The rocket's reusable booster landed upright on a drone ship at sea.",
  }),
  Object.freeze({
    topic: "Space",
    text: "Saturn's rings are made mostly of ice particles and rocky debris.",
  }),
  Object.freeze({
    topic: "Cooking",
    text: "Simmer the tomato sauce slowly with garlic, basil, and a pinch of sugar.",
  }),
  Object.freeze({
    topic: "Cooking",
    text: "Knead the dough for ten minutes until it becomes smooth and elastic.",
  }),
  Object.freeze({
    topic: "Cooking",
    text: "Sear the steak in a hot cast-iron pan, then rest it before slicing.",
  }),
  Object.freeze({
    topic: "Cooking",
    text: "Whisk egg yolks and oil drop by drop to emulsify a homemade mayonnaise.",
  }),
  Object.freeze({
    topic: "Cooking",
    text: "Roast the vegetables at high heat so their edges caramelize.",
  }),
  Object.freeze({
    topic: "Finance",
    text: "The central bank raised interest rates to cool persistent inflation.",
  }),
  Object.freeze({
    topic: "Finance",
    text: "Diversifying a portfolio across asset classes reduces overall risk.",
  }),
  Object.freeze({
    topic: "Finance",
    text: "The company's quarterly earnings beat analyst expectations.",
  }),
  Object.freeze({ topic: "Finance", text: "Bond prices fall when market interest rates rise." }),
  Object.freeze({
    topic: "Finance",
    text: "A mortgage refinance can lower monthly payments when rates drop.",
  }),
  Object.freeze({
    topic: "Sports",
    text: "The striker curled a free kick into the top corner in stoppage time.",
  }),
  Object.freeze({
    topic: "Sports",
    text: "She shaved two seconds off her personal best in the 400 metre hurdles.",
  }),
  Object.freeze({
    topic: "Sports",
    text: "The point guard dished twelve assists in the playoff victory.",
  }),
  Object.freeze({
    topic: "Sports",
    text: "The cyclist attacked on the final mountain climb to win the stage.",
  }),
  Object.freeze({
    topic: "Sports",
    text: "The tennis match went to a fifth-set tiebreak after four hours.",
  }),
]);
export const CONSTELLATION_TOPICS = Object.freeze(["Space", "Cooking", "Finance", "Sports"]);

/** Multi-model funnel corpus: 16 docs with lexical near-misses that a cross-encoder can sort out. */
export const FUNNEL_PRESETS = Object.freeze([
  Object.freeze({
    id: "python-errors",
    label: "Python debugging",
    query: "how to fix ModuleNotFoundError when importing a package in python",
    docs: Object.freeze([
      "ModuleNotFoundError means Python cannot locate the package; install it into the active environment with pip install and check that the interpreter matches.",
      "Activate the correct virtual environment before running your script, otherwise imports resolve against the system Python.",
      "A KeyError is raised when you access a dictionary key that does not exist; use dict.get to supply a default.",
      "Python packages are distributed on PyPI and installed with pip.",
      "IndentationError occurs when tabs and spaces are mixed in a Python source file.",
      "Relative imports fail with ImportError when a module is executed directly instead of with python -m package.module.",
      "The Python Software Foundation manages the language's trademark and annual PyCon conference.",
      "Node.js reports Cannot find module when a dependency is missing from node_modules.",
      "Add the project root to PYTHONPATH or sys.path if your own module lives outside the working directory.",
      "Ball pythons are docile constrictor snakes native to West and Central Africa.",
      "Type hints in Python are optional annotations checked by tools such as mypy.",
      "A circular import between two modules can leave names undefined at import time.",
      "Jupyter notebooks can use a different kernel than your terminal, so a package installed in one may be missing in the other.",
      "Java throws ClassNotFoundException when a class is absent from the classpath at runtime.",
      "Pandas DataFrames store tabular data with labelled rows and columns.",
      "Upgrading pip itself is done with python -m pip install --upgrade pip.",
    ]),
  }),
  Object.freeze({
    id: "travel",
    label: "Travel planning",
    query: "do I need a visa to visit Japan as a tourist from the UK",
    docs: Object.freeze([
      "British passport holders can enter Japan visa-free for tourism stays of up to 90 days.",
      "Visitors to Japan must hold a passport valid for the entire length of their stay.",
      "The Japan Rail Pass offers unlimited travel on most JR trains for 7, 14, or 21 days.",
      "UK citizens need an ETA to visit the United States under the Visa Waiver Program.",
      "Cherry blossom season in Tokyo usually peaks in late March or early April.",
      "A working holiday visa lets young UK nationals live and work in Japan for up to a year.",
      "Japanese yen is the official currency, and many small shops still prefer cash.",
      "Since 2025 travellers to the UK from many countries need an Electronic Travel Authorisation.",
      "Tourists arriving in Japan complete immigration and customs forms online via Visit Japan Web.",
      "Kyoto is famous for its temples, shrines, and traditional wooden machiya houses.",
      "Schengen-area countries allow visa-free stays of up to 90 days in any 180-day period for UK citizens.",
      "Business visitors to Japan from the UK may also stay visa-free for short meetings, but cannot take paid work.",
      "Japan's shinkansen bullet trains reach speeds of up to 320 km/h.",
      "Travel insurance is strongly recommended because Japanese hospitals can be expensive for visitors.",
      "The UK passport office advises applying at least three weeks before travel.",
      "Sushi etiquette in Japan includes dipping the fish side, not the rice, into soy sauce.",
    ]),
  }),
]);
