// Pure math, retrieval evaluation, MMR diversity, 2D PCA, rank-shift metrics, presets,
// file parsing, and formula-safe RFC 4180 export helpers for Snowflake Arctic Embed XS.
// Browser-free, zero external dependencies — shared by worker.js, arctic.js, all 5 routes, and tests.

export const UPSTREAM_MODEL = "Snowflake/snowflake-arctic-embed-xs";
export const ONNX_REPO = "Snowflake/snowflake-arctic-embed-xs";
export const RERANK_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2";
export const TASK = "feature-extraction";
export const LICENSE = "Apache-2.0";
export const ARCHITECTURE = "BertModel";
export const PARAMS_MILLIONS = 22;
export const NUM_LAYERS = 6;
export const NUM_HEADS = 12;
export const EMBEDDING_DIM = 384;
export const MAX_CONTEXT_TOKENS = 512;
export const VOCAB_SIZE = 30522;
export const POOLING = "cls";
export const WASM_DTYPE = "q8";
export const WASM_SIZE_MB = 22.97;
export const RERANK_WASM_DTYPE = "q8";
export const RERANK_SIZE_MB = 23.1;
export const MTEB_RETRIEVAL_NDCG10 = 50.15;
export const QUERY_PREFIX = "Represent this sentence for searching relevant passages: ";
export const CLS_TOKEN_ID = 101;
export const SEP_TOKEN_ID = 102;

/** Apply Snowflake's official asymmetric retrieval query prefix when enabled. */
export function formatQuery(query, usePrefix = true) {
  const clean = String(query ?? "").trim();
  if (!usePrefix || !clean) return clean;
  if (clean.startsWith(QUERY_PREFIX)) return clean;
  return `${QUERY_PREFIX}${clean}`;
}

/** Euclidean (L2) norm of a numeric vector. */
export function l2Norm(vec) {
  let sum = 0;
  for (let i = 0; i < vec.length; i++) {
    const v = Number(vec[i]) || 0;
    sum += v * v;
  }
  return Math.sqrt(sum);
}

/** Count NaN or non-finite values in a flat numeric array or list of vectors. */
export function countNonFinite(values) {
  let bad = 0;
  if (!values) return 0;
  for (let i = 0; i < values.length; i++) {
    const item = values[i];
    if (Array.isArray(item) || ArrayBuffer.isView(item)) {
      for (let j = 0; j < item.length; j++) {
        if (!Number.isFinite(item[j])) bad++;
      }
    } else if (!Number.isFinite(item)) {
      bad++;
    }
  }
  return bad;
}

/** Return L2-normalized Float32Array and original norm; zero vectors degrade cleanly without NaN. */
export function l2Normalize(vec) {
  const norm = l2Norm(vec);
  const out = new Float32Array(vec.length);
  if (norm > 0 && Number.isFinite(norm)) {
    for (let i = 0; i < vec.length; i++) {
      out[i] = (Number(vec[i]) || 0) / norm;
    }
  }
  return { vector: out, norm };
}

/** Cosine similarity between two numeric vectors (safe for unnormalized or zero vectors). */
export function cosineSimilarity(a, b) {
  const n = Math.min(a.length, b.length);
  if (n === 0) return 0;
  let dot = 0;
  let na = 0;
  let nb = 0;
  for (let i = 0; i < n; i++) {
    const av = Number(a[i]) || 0;
    const bv = Number(b[i]) || 0;
    dot += av * bv;
    na += av * av;
    nb += bv * bv;
  }
  const denom = Math.sqrt(na) * Math.sqrt(nb);
  if (!(denom > 0) || !Number.isFinite(denom)) return 0;
  return Math.max(-1, Math.min(1, dot / denom));
}

/** Symmetric N x N cosine similarity matrix. */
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

/** Summary diagnostics for a single embedding vector. */
export function summarizeVector(vec) {
  const arr = Array.from(vec || [], (v) => Number(v) || 0);
  const dim = arr.length;
  if (dim === 0) {
    return { dim: 0, l2: 0, mean: 0, std: 0, min: 0, max: 0, nearZeroPct: 0, topDims: [] };
  }
  let sum = 0;
  let min = Infinity;
  let max = -Infinity;
  let nearZero = 0;
  for (let i = 0; i < dim; i++) {
    const v = arr[i];
    sum += v;
    if (v < min) min = v;
    if (v > max) max = v;
    if (Math.abs(v) < 0.01) nearZero++;
  }
  const mean = sum / dim;
  let varSum = 0;
  for (let i = 0; i < dim; i++) {
    const d = arr[i] - mean;
    varSum += d * d;
  }
  const topDims = arr
    .map((value, index) => ({ index, value, abs: Math.abs(value) }))
    .sort((a, b) => b.abs - a.abs)
    .slice(0, 6);

  return {
    dim,
    l2: l2Norm(arr),
    mean,
    std: Math.sqrt(varSum / dim),
    min,
    max,
    nearZeroPct: (nearZero / dim) * 100,
    topDims,
  };
}

/** Rank passages against a query embedding by descending cosine similarity. */
export function rankByQuery(queryVec, passageVecs, passages = []) {
  const scored = passageVecs.map((vec, index) => {
    const item = passages[index];
    return {
      index,
      score: cosineSimilarity(queryVec, vec),
      item: item ?? { text: "" },
    };
  });
  scored.sort((a, b) => b.score - a.score || a.index - b.index);
  return scored.map((row, idx) => ({ ...row, rank: idx + 1 }));
}

/**
 * Compute retrieval margin between relevant passages and non-relevant distractors.
 * 2-passage edge-case safe: defaults to [0, 1] when passages.length >= 3, else [0].
 */
export function computeAblationMargin(queryVec, passageVecs, relevantIndices = null) {
  const n = passageVecs.length;
  if (n < 2) {
    return {
      relIndices: n === 1 ? [0] : [],
      meanRel: n === 1 ? cosineSimilarity(queryVec, passageVecs[0]) : 0,
      meanNonRel: 0,
      margin: 0,
      topHitRelevant: n === 1,
      top1Score: n === 1 ? cosineSimilarity(queryVec, passageVecs[0]) : 0,
    };
  }
  const relIndices = Array.isArray(relevantIndices) && relevantIndices.length > 0
    ? relevantIndices.filter((i) => i >= 0 && i < n)
    : (n >= 3 ? [0, 1] : [0]);
  const relSet = new Set(relIndices);
  const scores = passageVecs.map((v) => cosineSimilarity(queryVec, v));

  let relSum = 0;
  let relCount = 0;
  let nonRelSum = 0;
  let nonRelCount = 0;
  for (let i = 0; i < n; i++) {
    if (relSet.has(i)) {
      relSum += scores[i];
      relCount++;
    } else {
      nonRelSum += scores[i];
      nonRelCount++;
    }
  }
  const meanRel = relCount > 0 ? relSum / relCount : 0;
  const meanNonRel = nonRelCount > 0 ? nonRelSum / nonRelCount : 0;

  let bestIdx = 0;
  for (let i = 1; i < n; i++) {
    if (scores[i] > scores[bestIdx]) bestIdx = i;
  }
  return {
    relIndices,
    meanRel,
    meanNonRel,
    margin: meanRel - meanNonRel,
    topHitRelevant: relSet.has(bestIdx),
    top1Score: scores[bestIdx],
    top1Index: bestIdx,
    scores,
  };
}

/**
 * Maximal Marginal Relevance (MMR) re-ranking over already-embedded passages.
 * lambda = 1.0 is pure query relevance; lambda = 0.0 maximizes inter-passage diversity.
 */
export function rankByMMR(queryVec, passageVecs, passages = [], { lambda = 0.65, topK = null } = {}) {
  const n = passageVecs.length;
  if (n === 0) return [];
  const k = Math.max(1, Math.min(n, topK ?? n));
  const lam = Math.max(0, Math.min(1, Number.isFinite(lambda) ? lambda : 0.65));

  const querySims = passageVecs.map((v) => cosineSimilarity(queryVec, v));
  const remaining = new Set(Array.from({ length: n }, (_, i) => i));
  const selected = [];

  while (selected.length < k && remaining.size > 0) {
    let bestIdx = -1;
    let bestMmr = -Infinity;
    let bestRedundancy = 0;

    for (const idx of remaining) {
      let maxSimToSelected = 0;
      for (const prev of selected) {
        const s = cosineSimilarity(passageVecs[idx], passageVecs[prev.index]);
        if (s > maxSimToSelected) maxSimToSelected = s;
      }
      const mmrScore = selected.length === 0
        ? querySims[idx]
        : lam * querySims[idx] - (1 - lam) * maxSimToSelected;
      if (mmrScore > bestMmr + 1e-12 || (Math.abs(mmrScore - bestMmr) <= 1e-12 && (bestIdx === -1 || idx < bestIdx))) {
        bestMmr = mmrScore;
        bestIdx = idx;
        bestRedundancy = maxSimToSelected;
      }
    }

    remaining.delete(bestIdx);
    selected.push({
      index: bestIdx,
      rank: selected.length + 1,
      score: querySims[bestIdx],
      mmrScore: bestMmr,
      maxRedundancy: bestRedundancy,
      item: passages[bestIdx] ?? { text: "" },
    });
  }
  return selected;
}

/**
 * Evaluate batch retrieval Recall@1, Recall@3, and MRR given query vectors, doc vectors,
 * and expected doc index (or array of expected doc indices) per query.
 */
export function evaluateBatchRecall(queries, queryVecs, docVecs, docs = []) {
  const rows = [];
  let hitsAt1 = 0;
  let hitsAt3 = 0;
  let rrSum = 0;

  for (let i = 0; i < queries.length; i++) {
    const q = queries[i];
    const qVec = queryVecs[i];
    const ranked = rankByQuery(qVec, docVecs, docs);
    const expectedList = Array.isArray(q.expectedIndices)
      ? q.expectedIndices
      : (Number.isInteger(q.expectedIndex) ? [q.expectedIndex] : []);
    const expectedSet = new Set(expectedList);

    let firstRelevantRank = null;
    for (const r of ranked) {
      if (expectedSet.has(r.index)) {
        firstRelevantRank = r.rank;
        break;
      }
    }
    const hit1 = firstRelevantRank === 1;
    const hit3 = firstRelevantRank !== null && firstRelevantRank <= 3;
    const rr = firstRelevantRank !== null ? 1 / firstRelevantRank : 0;
    if (hit1) hitsAt1++;
    if (hit3) hitsAt3++;
    rrSum += rr;

    rows.push({
      queryIndex: i,
      query: q.query,
      expectedIndices: expectedList,
      expectedLabel: expectedList.map((idx) => docs[idx]?.id || `D${idx + 1}`).join(", "),
      topIndex: ranked[0]?.index ?? -1,
      topLabel: ranked[0] ? (docs[ranked[0].index]?.id || `D${ranked[0].index + 1}`) : "–",
      topScore: ranked[0]?.score ?? 0,
      relevantRank: firstRelevantRank,
      reciprocalRank: rr,
      hit1,
      hit3,
    });
  }

  const total = queries.length;
  return {
    total,
    recallAt1: total > 0 ? hitsAt1 / total : 0,
    recallAt3: total > 0 ? hitsAt3 / total : 0,
    mrr: total > 0 ? rrSum / total : 0,
    hitsAt1,
    hitsAt3,
    rows,
  };
}

/**
 * Deterministic 2D PCA via Gram-Schmidt power iteration.
 * Returns { mean, pc1, pc2, points, explained, var1, var2 } for out-of-sample projection.
 */
export function fitPca2D(vectors, { iterations = 40 } = {}) {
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
    const c = new Float64Array(d);
    for (let k = 0; k < d; k++) c[k] = (Number(v[k]) || 0) - mean[k];
    return c;
  });

  let totalEnergy = 0;
  for (let i = 0; i < n; i++) {
    const c = centered[i];
    for (let k = 0; k < d; k++) totalEnergy += c[k] * c[k];
  }

  const normalize64 = (vec) => {
    let s = 0;
    for (let k = 0; k < vec.length; k++) s += vec[k] * vec[k];
    const len = Math.sqrt(s);
    if (len > 1e-12) {
      for (let k = 0; k < vec.length; k++) vec[k] /= len;
    }
    return len;
  };

  const matVec = (data, u) => {
    const out = new Float64Array(d);
    for (let i = 0; i < data.length; i++) {
      const row = data[i];
      let dot = 0;
      for (let k = 0; k < d; k++) dot += row[k] * u[k];
      for (let k = 0; k < d; k++) out[k] += dot * row[k];
    }
    return out;
  };

  const makeInit = (seedOffset) => {
    const u = new Float64Array(d);
    for (let k = 0; k < d; k++) {
      u[k] = Math.sin((k + 1) * 12.9898 + seedOffset * 78.233);
    }
    normalize64(u);
    return u;
  };

  const canonicalizeSign = (u) => {
    let maxIdx = 0;
    let maxAbs = -1;
    for (let k = 0; k < d; k++) {
      const a = Math.abs(u[k]);
      if (a > maxAbs) {
        maxAbs = a;
        maxIdx = k;
      }
    }
    if (u[maxIdx] < 0) {
      for (let k = 0; k < d; k++) u[k] = -u[k];
    }
    return u;
  };

  // First principal component
  let pc1 = makeInit(1);
  for (let it = 0; it < iterations; it++) {
    const next = matVec(centered, pc1);
    if (normalize64(next) < 1e-12) break;
    pc1 = next;
  }
  canonicalizeSign(pc1);

  // Deflate along pc1
  let var1 = 0;
  const deflated = centered.map((row) => {
    let dot = 0;
    for (let k = 0; k < d; k++) dot += row[k] * pc1[k];
    var1 += dot * dot;
    const rem = new Float64Array(d);
    for (let k = 0; k < d; k++) rem[k] = row[k] - dot * pc1[k];
    return rem;
  });

  // Second principal component orthogonal to pc1
  let pc2 = makeInit(2);
  let dot12 = 0;
  for (let k = 0; k < d; k++) dot12 += pc2[k] * pc1[k];
  for (let k = 0; k < d; k++) pc2[k] -= dot12 * pc1[k];
  normalize64(pc2);

  for (let it = 0; it < iterations; it++) {
    const next = matVec(deflated, pc2);
    let proj = 0;
    for (let k = 0; k < d; k++) proj += next[k] * pc1[k];
    for (let k = 0; k < d; k++) next[k] -= proj * pc1[k];
    if (normalize64(next) < 1e-12) break;
    pc2 = next;
  }
  canonicalizeSign(pc2);

  let var2 = 0;
  const points = centered.map((row) => {
    let x = 0;
    let y = 0;
    for (let k = 0; k < d; k++) {
      x += row[k] * pc1[k];
      y += row[k] * pc2[k];
    }
    var2 += y * y;
    return { x, y };
  });

  const explained = totalEnergy > 1e-12 ? Math.min(1, (var1 + var2) / totalEnergy) : 0;
  return {
    mean: Array.from(mean),
    pc1: Array.from(pc1),
    pc2: Array.from(pc2),
    points,
    explained,
    var1: totalEnergy > 1e-12 ? var1 / totalEnergy : 0,
    var2: totalEnergy > 1e-12 ? var2 / totalEnergy : 0,
  };
}

/** Project any new embedding vector onto a fitted 2D PCA basis. */
export function projectPca2D(vec, basis) {
  const { mean, pc1, pc2 } = basis;
  let x = 0;
  let y = 0;
  const d = Math.min(vec.length, mean.length, pc1.length, pc2.length);
  for (let k = 0; k < d; k++) {
    const c = (Number(vec[k]) || 0) - mean[k];
    x += c * pc1[k];
    y += c * pc2[k];
  }
  return { x, y };
}

/**
 * Compute Stage 1 (Arctic bi-encoder) -> Stage 2 (MS MARCO cross-encoder) rank-shift rows.
 * `rerankResults` follows ms-marco-reranker/worker.js shape: [{ idx, passage, logit, prob, lexical }]
 * sorted descending by logit, where `idx` indexes into `stage1Ranked`.
 */
export function computeRankShifts(stage1Ranked, rerankResults) {
  const s2RankByStage1Pos = new Map();
  const s2RowByStage1Pos = new Map();
  rerankResults.forEach((r, rankIdx) => {
    s2RankByStage1Pos.set(r.idx, rankIdx + 1);
    s2RowByStage1Pos.set(r.idx, r);
  });

  return stage1Ranked.map((s1, pos) => {
    const s2Rank = s2RankByStage1Pos.get(pos) ?? s1.rank;
    const s2 = s2RowByStage1Pos.get(pos) || null;
    return {
      corpusIndex: s1.index,
      id: s1.item?.id || `P${s1.index + 1}`,
      title: s1.item?.title || (s1.item?.text || "").slice(0, 48),
      text: s1.item?.text || "",
      relevant: Boolean(s1.item?.relevant),
      stage1Rank: s1.rank,
      stage1Score: s1.score,
      stage2Rank: s2Rank,
      stage2Logit: s2 ? s2.logit : null,
      stage2Prob: s2 ? s2.prob : null,
      lexical: s2 ? s2.lexical : null,
      delta: s1.rank - s2Rank, // positive = promoted by cross-encoder
    };
  });
}

/** Parse plain text, markdown, or JSON into corpus passages. */
export function parseCorpusText(rawText, { mode = "paragraphs", maxItems = 60 } = {}) {
  const raw = String(rawText ?? "").trim();
  if (!raw) return [];

  // Attempt JSON array or { passages / documents } object
  if (raw.startsWith("[") || raw.startsWith("{")) {
    try {
      const parsed = JSON.parse(raw);
      const arr = Array.isArray(parsed)
        ? parsed
        : (Array.isArray(parsed.passages) ? parsed.passages : (Array.isArray(parsed.documents) ? parsed.documents : null));
      if (arr) {
        return arr
          .map((item, idx) => {
            if (typeof item === "string") {
              const t = item.trim();
              return t ? { id: `DOC-${idx + 1}`, title: t.slice(0, 44), text: t } : null;
            }
            const t = String(item?.text ?? item?.body ?? item?.content ?? "").trim();
            if (!t) return null;
            return {
              id: String(item?.id || `DOC-${idx + 1}`),
              title: String(item?.title || t.slice(0, 44)),
              text: t,
              topic: item?.topic ? String(item.topic) : undefined,
            };
          })
          .filter(Boolean)
          .slice(0, maxItems);
      }
    } catch {
      // Fall through to plain text splitting
    }
  }

  const chunks = mode === "lines"
    ? raw.split(/\r?\n/)
    : raw.split(/\r?\n\s*\r?\n/);

  return chunks
    .map((s) => s.replace(/\s+/g, " ").trim())
    .filter((s) => s.length > 0)
    .slice(0, maxItems)
    .map((text, idx) => ({
      id: `P${idx + 1}`,
      title: text.length > 48 ? `${text.slice(0, 47)}…` : text,
      text,
    }));
}

/**
 * Formula-safe RFC 4180 CSV cell serializer.
 * Neutralizes leading spreadsheet formula triggers (=, +, -, @, tab, CR, LF) including after whitespace.
 */
export function escapeCsvCell(value) {
  let s = String(value ?? "");
  if (/^[\s]*[=+\-@\t\r\n]/.test(s) || /^[\t\r\n]/.test(s)) {
    s = `'${s}`;
  }
  if (/[",\r\n]/.test(s)) {
    return `"${s.replace(/"/g, '""')}"`;
  }
  return s;
}

/** Format an array of row objects as RFC 4180 CSV with CRLF line endings. */
export function formatExportCsv(rows, columns) {
  const header = columns.map(escapeCsvCell).join(",");
  const lines = rows.map((row) => columns.map((col) => escapeCsvCell(row[col])).join(","));
  return `${[header, ...lines].join("\r\n")}\r\n`;
}

/** Format structured JSON export stamped with Snowflake Arctic Embed XS provenance metadata. */
export function formatExportJson(payload) {
  return JSON.stringify(
    {
      upstreamModel: UPSTREAM_MODEL,
      onnxRepo: ONNX_REPO,
      license: LICENSE,
      architecture: ARCHITECTURE,
      pooling: POOLING,
      embeddingDim: EMBEDDING_DIM,
      dtype: WASM_DTYPE,
      sizeMB: WASM_SIZE_MB,
      queryPrefix: QUERY_PREFIX,
      exportedAt: new Date().toISOString(),
      ...payload,
    },
    null,
    2,
  );
}

// ── Curated Presets Across All 5 Routes ──────────────────────────────────────

export const OVERVIEW_PRESETS = [
  {
    id: "browser-ai",
    label: "On-Device Web AI",
    query: "How can a web app run private neural search offline without sending documents to a server?",
    passages: [
      "WebAssembly SIMD and WebGPU let browsers execute quantized ONNX embedding models locally in a Web Worker, indexing private documents entirely on-device with zero network egress.",
      "Cache Storage and OPFS persist model weights across page reloads so local semantic search boots in milliseconds even when the laptop is completely offline.",
      "Snowflake Arctic Embed XS compresses retrieval quality into 22 million parameters and a 23 MB quantized ONNX graph tuned with hard-negative contrastive triplets.",
      "Fresh sourdough boules develop a blistered golden crust when steamed inside a preheated Dutch oven at 245 degrees Celsius for the first twenty minutes.",
      "The Pacific Northwest temperate rainforest receives more than 300 centimeters of annual rainfall, sustaining Sitka spruce and Western hemlock canopies.",
      "PostgreSQL B-tree indexes accelerate exact equality and range predicates on scalar columns, though they cannot measure semantic proximity on free text.",
    ],
  },
  {
    id: "cloud-incident",
    label: "Incident Runbook",
    query: "Why did our API gateway return 502 errors right after rotating TLS certificates?",
    passages: [
      "Upstream ingress workers kept serving an expired intermediate certificate chain until a graceful reload flushed the TLS session ticket cache, triggering 502 handshake failures.",
      "Verify that the fullchain PEM bundle includes both the leaf certificate and intermediate CA before applying a rolling gateway restart.",
      "Connection pool exhaustion on the billing microservice manifests as HTTP 504 gateway timeouts when read replicas lag behind primary WAL replay.",
      "Quarterly SOC-2 access reviews require revoking stale SSH keys for contractors whose project engagement ended more than thirty days ago.",
      "Dark-roast espresso beans degas rapidly after roasting, producing thicker crema when brewed between days five and fourteen.",
    ],
  },
  {
    id: "biology",
    label: "Cellular Biology",
    query: "How do cells generate ATP energy during aerobic respiration?",
    passages: [
      "Mitochondrial oxidative phosphorylation drives protons down an electrochemical gradient through ATP synthase, converting ADP and inorganic phosphate into ATP using oxygen as the terminal electron acceptor.",
      "During the citric acid cycle in the mitochondrial matrix, pyruvate oxidation yields NADH and FADH2 electron carriers that fuel the inner-membrane electron transport chain.",
      "Ribosomes translate messenger RNA codons into polypeptide chains by pairing transfer RNA anticodons inside the cytosol or rough endoplasmic reticulum.",
      "Plate tectonics shifts oceanic crust into mantle subduction zones, recycling silicate minerals over tens of millions of years.",
      "TypeScript discriminated unions let the compiler verify exhaustive switch branches at build time without emitting runtime type-check overhead.",
    ],
  },
];

export const ABLATION_PRESETS = [
  {
    id: "retrieval-margin",
    label: "RAG Retrieval Margin (5 passages)",
    query: "What causes cold-start latency spikes in serverless functions and how can teams reduce them?",
    relevantIndices: [0, 1],
    passages: [
      "Provisioned concurrency and lightweight container snapshots eliminate serverless cold starts by keeping language runtimes initialized before traffic bursts arrive.",
      "Large dependency bundles slow function initialization because the runtime must unpack zip layers, parse modules, and open fresh TLS database connections on the first request.",
      "Consistent hashing rings minimize cache key reshuffling whenever a Redis shard joins or leaves a distributed cluster.",
      "Alpine Ibex navigate near-vertical hydroelectric dams to lick trace mineral salts deposited on weathered concrete walls.",
      "Cast-iron skillets build a polymerized oil seasoning layer when baked thin coat by thin coat above the oil smoke point.",
    ],
  },
  {
    id: "medical-triage",
    label: "Clinical Guidance (4 passages)",
    query: "When should an adult with sudden chest tightness seek emergency medical evaluation?",
    relevantIndices: [0, 1],
    passages: [
      "Acute chest pressure radiating to the jaw, left arm, or back accompanied by shortness of breath or diaphoresis warrants immediate emergency services activation and a 12-lead ECG.",
      "Sudden pleuritic chest pain with rapid heart rate after long-haul immobility should be evaluated urgently in the emergency department to rule out pulmonary embolism.",
      "Routine annual lipid panels measure fasting LDL, HDL, and triglyceride concentrations to estimate ten-year cardiovascular risk.",
      "Monarch butterflies migrate thousands of kilometers south each autumn using a time-compensated sun compass in their antennae.",
    ],
  },
  {
    id: "minimal-pair",
    label: "Minimal 2-Passage Edge Case",
    query: "How does CLS pooling extract a sentence vector from a BERT encoder?",
    relevantIndices: [0],
    passages: [
      "CLS pooling reads the hidden state of the leading [CLS] special token at position zero and L2-normalizes it into a unit-length retrieval vector.",
      "Classic French croissants laminate chilled butter into yeast dough through repeated folds so steam puffs dozens of flaky layers in the oven.",
    ],
  },
];

export const PRACTICAL_PRESET = {
  id: "support-kb",
  label: "Engineering Docs & Support KB (10 docs)",
  docs: [
    { id: "KB-101", title: "OAuth PKCE Refresh Token Rotation", text: "Single-page web apps should use Authorization Code Flow with PKCE and rotating refresh tokens. Reuse of an already-rotated token immediately invalidates the entire session family to contain token theft." },
    { id: "KB-102", title: "OAuth Silent Renewal Fallback", text: "When third-party cookies are blocked in modern browsers, silent iframe token renewal fails; rotate refresh tokens via a SameSite=Lax first-party backend or Web Crypto bound PKCE flow instead." },
    { id: "KB-103", title: "WebGPU Buffer Alignment & Staging", text: "WebGPU storage buffers must be 4-byte aligned and mapped staging buffers must be unmapped before submitting a command encoder to the GPU queue, preventing validation errors." },
    { id: "KB-104", title: "WASM SharedArrayBuffer COOP/COEP", text: "Multi-threaded WebAssembly requires cross-origin isolation headers: Cross-Origin-Opener-Policy: same-origin and Cross-Origin-Embedder-Policy: credentialless or require-corp." },
    { id: "KB-105", title: "PostgreSQL Vacuum & Bloat Recovery", text: "Long-running idle-in-transaction queries prevent autovacuum from reclaiming dead tuples, causing table bloat and transaction ID wraparound warnings." },
    { id: "KB-106", title: "Zero-Downtime Schema Migrations", text: "Use the expand-and-contract pattern for production migrations: add nullable columns first, backfill in throttled batches, switch readers, and drop legacy columns in a later deploy." },
    { id: "KB-107", title: "Service Worker Model Cache Policy", text: "Do not duplicate gigabyte ONNX model blobs inside custom service worker caches; let Transformers.js own transformers-cache and serve matches across caches to avoid origin quota eviction." },
    { id: "KB-108", title: "Rate Limiting with Token Buckets", text: "Edge gateways enforce smooth burst tolerance using per-tenant token buckets backed by atomic Lua scripts so sudden spikes do not starve steady background traffic." },
    { id: "KB-109", title: "TLS 1.3 0-RTT Replay Protection", text: "Because TLS 1.3 early data (0-RTT) is vulnerable to replay attacks, only enable it on strictly idempotent GET endpoints and reject 0-RTT on payment or state-mutating POST routes." },
    { id: "KB-110", title: "Accessible File Upload Hitboxes", text: "Overlay the native file input across the full clickable label hitbox with opacity zero and render a high-contrast :focus-within outline so keyboard and touch users get a >=44px target." },
  ],
  queries: [
    { query: "How do I enable multi-threaded WASM SharedArrayBuffer in the browser?", expectedIndex: 3 },
    { query: "Why is autovacuum failing to reclaim dead rows in Postgres?", expectedIndex: 4 },
    { query: "Preventing quota eviction when caching ONNX models with a service worker", expectedIndex: 6 },
    { query: "Securing single-page app refresh tokens against theft", expectedIndex: 0 },
    { query: "Why should payment POST endpoints reject TLS 1.3 early data?", expectedIndex: 8 },
    { query: "Fixing WebGPU storage buffer mapping errors before queue submit", expectedIndex: 2 },
  ],
};

export const WILD_CONSTELLATION = [
  // Group 0: Systems & Cloud
  { id: "S1", group: 0, topic: "Systems", label: "Kubernetes Pods", text: "Kubernetes schedules containerized pods across worker nodes, restarting crashed containers and reconciling desired replica counts." },
  { id: "S2", group: 0, topic: "Systems", label: "Linux eBPF", text: "Linux eBPF runs verified bytecode inside the kernel to trace syscalls and filter network packets with minimal overhead." },
  { id: "S3", group: 0, topic: "Systems", label: "Raft Consensus", text: "The Raft consensus protocol elects a single leader to replicate append-only log entries safely across distributed storage nodes." },
  // Group 1: Biology & Nature
  { id: "B1", group: 1, topic: "Biology", label: "Coral Reefs", text: "Symbiotic zooxanthellae algae live inside reef-building corals, supplying photosynthetic sugars in exchange for sheltered nutrients." },
  { id: "B2", group: 1, topic: "Biology", label: "CRISPR Editing", text: "CRISPR-Cas9 uses a programmable guide RNA sequence to direct precise double-strand DNA cuts in living cells." },
  { id: "B3", group: 1, topic: "Biology", label: "Mycelium Networks", text: "Underground mycorrhizal fungi connect forest tree roots, trading soil phosphorus and nitrogen for host plant carbon." },
  // Group 2: Culinary & Food
  { id: "C1", group: 2, topic: "Culinary", label: "Sourdough Crumb", text: "Long cold fermentation of wild sourdough starter develops lactic tang and an open, chewy crumb inside a blistered crust." },
  { id: "C2", group: 2, topic: "Culinary", label: "Ramen Broth", text: "Simmering pork bones at a rolling boil for twelve hours emulsifies collagen and fat into opaque, rich tonkotsu ramen broth." },
  { id: "C3", group: 2, topic: "Culinary", label: "Espresso Extraction", text: "Pressurized 9-bar hot water extracts aromatic oils and sweet caramelized solids from finely ground espresso beans in 28 seconds." },
  // Group 3: Finance & Markets
  { id: "F1", group: 3, topic: "Finance", label: "Bond Duration", text: "Fixed-rate treasury bond prices move inversely with interest rates, with longer-duration bonds exhibiting greater sensitivity to yield shifts." },
  { id: "F2", group: 3, topic: "Finance", label: "Index ETFs", text: "Low-cost broad market index funds diversify equity exposure across hundreds of companies while keeping annual expense ratios near zero." },
  { id: "F3", group: 3, topic: "Finance", label: "Cash Flow Audit", text: "Free cash flow subtracts capital expenditures from operating cash flow to measure how much real liquidity a business generates." },
  // Group 4: Space & Astronomy
  { id: "A1", group: 4, topic: "Astronomy", label: "Exoplanet Transits", text: "Space telescopes detect distant exoplanets by measuring tiny periodic dips in starlight as a planet transits across its host star." },
  { id: "A2", group: 4, topic: "Astronomy", label: "Neutron Stars", text: "Rapidly spinning pulsars are ultra-dense neutron star remnants that sweep beams of radio waves across interstellar space." },
  { id: "A3", group: 4, topic: "Astronomy", label: "Lagrange L2 Orbit", text: "The James Webb Space Telescope orbits the Sun-Earth L2 Lagrange point so its sunshield keeps infrared mirrors cryogenically cold." },
  // Group 5: Security & Crypto
  { id: "K1", group: 5, topic: "Security", label: "Ed25519 Signatures", text: "Ed25519 elliptic-curve digital signatures provide fast, deterministic cryptographic verification without relying on per-signature random nonces." },
  { id: "K2", group: 5, topic: "Security", label: "Zero-Trust mTLS", text: "Mutual TLS authenticates both client and server X.509 certificates on every internal microservice connection inside a zero-trust mesh." },
  { id: "K3", group: 5, topic: "Security", label: "Hardware Passkeys", text: "WebAuthn passkeys bind phishing-resistant public-key credentials to the exact origin domain inside a device hardware security enclave." },
];

export const WILD_QUERY_CHIPS = [
  "How do telescopes discover planets orbiting distant stars?",
  "Kernel packet tracing and container scheduling in Linux",
  "Brewing rich coffee and slow-fermented artisan bread",
  "Phishing-resistant hardware authentication and mutual TLS",
  "How do rising interest rates affect treasury bond prices?",
  "Symbiotic fungi exchanging soil nutrients with forest trees",
];

export const MULTIMODEL_PRESETS = [
  {
    id: "biomedical-exact",
    label: "Drug Interaction Decoy",
    query: "Why is grapefruit juice avoided when taking simvastatin?",
    passages: [
      { id: "P1", relevant: false, title: "Citrus Vitamin C Nutrition", text: "Fresh grapefruit juice is rich in vitamin C, potassium, and antioxidant flavonoids that support daily immune health." },
      { id: "P2", relevant: false, title: "Statin Cholesterol Reduction", text: "Simvastatin inhibits HMG-CoA reductase in the liver to lower LDL cholesterol and reduce long-term cardiovascular events." },
      { id: "P3", relevant: true, title: "CYP3A4 Intestinal Inhibition", text: "Furanocoumarins in grapefruit juice irreversibly inhibit intestinal CYP3A4 enzymes that normally metabolize simvastatin, sharply raising bloodstream drug levels and myopathy risk." },
      { id: "P4", relevant: false, title: "Evening Statin Dosing", text: "Short-acting statins like simvastatin are typically taken in the evening when endogenous hepatic cholesterol synthesis peaks." },
      { id: "P5", relevant: true, title: "Simvastatin Toxicity Warning", text: "Blocking CYP3A4 first-pass metabolism with grapefruit can multiply plasma simvastatin concentrations several-fold, increasing the danger of muscle breakdown (rhabdomyolysis)." },
      { id: "P6", relevant: false, title: "Pravastatin Alternative", text: "Unlike simvastatin, pravastatin is not primarily cleared by CYP3A4 and shows minimal pharmacokinetic interaction with grapefruit." },
      { id: "P7", relevant: false, title: "Mediterranean Diet Fats", text: "Replacing saturated fats with extra-virgin olive oil and omega-3 fatty acids modestly improves serum lipid ratios." },
      { id: "P8", relevant: false, title: "Grapefruit Agriculture", text: "Ruby Red grapefruit orchards thrive in subtropical sandy soils with warm winter nights in Texas and Florida." },
    ],
  },
  {
    id: "cors-preflight",
    label: "CORS Preflight 403",
    query: "How do I fix a CORS preflight OPTIONS request returning 403 on a browser fetch with Authorization header?",
    passages: [
      { id: "P1", relevant: false, title: "Browser Fetch API Overview", text: "The browser fetch() API sends HTTP requests with custom Authorization headers and parses JSON responses asynchronously." },
      { id: "P2", relevant: false, title: "HTTP 403 Forbidden Meaning", text: "An HTTP 403 Forbidden status code indicates the server understood the Authorization header but refused access to the resource." },
      { id: "P3", relevant: true, title: "Allow Unauthenticated OPTIONS Preflight", text: "Browsers never send the Authorization header on a CORS preflight OPTIONS request; configure your API gateway to return 204 with Access-Control-Allow-Headers: Authorization before auth middleware runs." },
      { id: "P4", relevant: false, title: "CORS Wildcard With Credentials", text: "When fetch uses credentials: 'include', Access-Control-Allow-Origin cannot be '*' and must echo the exact requesting origin." },
      { id: "P5", relevant: true, title: "Gateway Preflight Bypass Rule", text: "If your authentication middleware intercepts OPTIONS preflight requests and rejects them with 403, exempt OPTIONS from JWT checks and expose Access-Control-Allow-Methods and Authorization." },
      { id: "P6", relevant: false, title: "JWT Token Expiration", text: "Expired JWT access tokens return 401 Unauthorized until the client exchanges a valid refresh token for a new bearer credential." },
      { id: "P7", relevant: false, title: "HTTP/2 Header Compression", text: "HPACK compresses repeated HTTP request headers such as Authorization and User-Agent across multiplexed HTTP/2 streams." },
      { id: "P8", relevant: false, title: "Static Asset Cache-Control", text: "Serve immutable hashed JavaScript bundles with Cache-Control: public, max-age=31536000, immutable." },
    ],
  },
  {
    id: "negation-trap",
    label: "Negation Trap (hard for both)",
    query: "Which European capital is NOT located on the Danube river?",
    passages: [
      { id: "P1", relevant: false, title: "Vienna on the Danube", text: "Vienna, the capital of Austria, sits directly along the Danube river and hosts major Danube river cruise ports." },
      { id: "P2", relevant: false, title: "Budapest Split by Danube", text: "Budapest is a famous European capital divided into historic Buda and Pest by the wide waters of the Danube river." },
      { id: "P3", relevant: false, title: "Bratislava & Belgrade", text: "Both Bratislava in Slovakia and Belgrade in Serbia are European capitals built right on the banks of the Danube." },
      { id: "P4", relevant: true, title: "Prague sits on the Vltava", text: "Prague, the capital of the Czech Republic, is built along the Vltava river rather than the Danube, draining north toward the Elbe." },
      { id: "P5", relevant: true, title: "Warsaw on the Vistula", text: "Warsaw lies on the Vistula river in central Poland, hundreds of kilometers north of the Danube basin." },
      { id: "P6", relevant: false, title: "Danube Delta Geography", text: "The Danube flows through ten European countries before emptying into the Black Sea at the Romania-Ukraine delta." },
      { id: "P7", relevant: false, title: "European Rail Passes", text: "High-speed sleeper trains connect Paris, Zurich, and Milan overnight across the Alpine rail corridors." },
      { id: "P8", relevant: false, title: "Danube Cycling Route", text: "Cyclists riding EuroVelo 6 follow flat towpaths beside the Danube from Passau through Linz to Vienna." },
    ],
  },
];
