// Pure, testable core utilities, vector math, PCA projection, clustering, presets, and
// formula-safe exporters for IBM Granite Embedding Small English R2 (ModernBERT 8,192-ctx).
// Zero DOM or Web Worker dependencies so every function runs cleanly in Node unit tests and browsers.

export const SLUG = "granite-embedding-small-english-r2";
export const UPSTREAM_MODEL = "ibm-granite/granite-embedding-small-english-r2";
export const ONNX_REPO = "onnx-community/granite-embedding-small-english-r2-ONNX";
export const MINILM_MODEL = "Xenova/all-MiniLM-L6-v2";
export const MINILM_UPSTREAM = "sentence-transformers/all-MiniLM-L6-v2";
export const TASK = "feature-extraction";
export const LICENSE = "apache-2.0";
export const ARCHITECTURE = "ModernBertModel";
export const PARAM_COUNT = "47M";
export const EMBEDDING_DIM = 384;
export const MAX_CONTEXT_TOKENS = 8192;
export const MINILM_TRAINED_TOKENS = 256;
export const MINILM_MAX_TOKENS = 512;
export const VOCAB_SIZE = 50368;
export const NUM_LAYERS = 12;
export const NUM_HEADS = 12;
export const GLOBAL_ATTN_EVERY_N = 3;
export const LOCAL_ATTN_WINDOW = 128;
export const GLOBAL_ROPE_THETA = 80000;
export const LOCAL_ROPE_THETA = 10000;
export const CLS_TOKEN_ID = 50281;
export const SEP_TOKEN_ID = 50282;
export const PAD_TOKEN_ID = 50283;
export const POOLING = "cls";
export const WASM_DTYPE = "q8";
export const WASM_SIZE_MB = 54.61; // 0.60 MB graph + 51.89 MB .onnx_data + 2.13 MB tokenizer.json
export const MINILM_WASM_DTYPE = "q8";
export const MINILM_SIZE_MB = 23.7; // 22.97 MB model_quantized.onnx + 0.71 MB tokenizer.json

// 12 ModernBERT layers: global_attn_every_n_layers = 3 -> L0, L3, L6, L9 global (RoPE 80k),
// remaining 8 layers local sliding-window attention (window=128, RoPE 10k).
export const LAYER_TYPES = Array.from({ length: NUM_LAYERS }, (_, i) =>
  i % GLOBAL_ATTN_EVERY_N === 0 ? "global_attention" : "local_attention"
);

// ── Vector Math & Normalization ──────────────────────────────────────────────

/** Euclidean (L2) norm of a numeric vector or TypedArray. */
export function l2Norm(vec) {
  if (!vec || !vec.length) return 0;
  let sum = 0;
  for (let i = 0; i < vec.length; i++) {
    const v = Number(vec[i]) || 0;
    sum += v * v;
  }
  return Math.sqrt(sum);
}

/** Return L2-normalized Float32Array plus original pre-norm magnitude. */
export function l2Normalize(vec) {
  const n = vec ? vec.length : 0;
  const out = new Float32Array(n);
  const norm = l2Norm(vec);
  if (norm > 1e-12) {
    for (let i = 0; i < n; i++) out[i] = (Number(vec[i]) || 0) / norm;
  }
  return { vector: out, norm };
}

/** Cosine similarity between two equal-length vectors, clamped to [-1, 1]. */
export function cosineSimilarity(a, b) {
  if (!a || !b || a.length === 0 || a.length !== b.length) return 0;
  let dot = 0;
  let na = 0;
  let nb = 0;
  for (let i = 0; i < a.length; i++) {
    const av = Number(a[i]) || 0;
    const bv = Number(b[i]) || 0;
    dot += av * bv;
    na += av * av;
    nb += bv * bv;
  }
  const denom = Math.sqrt(na) * Math.sqrt(nb);
  if (denom <= 1e-12) return 0;
  return Math.max(-1, Math.min(1, dot / denom));
}

/** Symmetric n x n cosine similarity matrix with exact 1.0 diagonal. */
export function cosineMatrix(embeddings) {
  const n = Array.isArray(embeddings) ? embeddings.length : 0;
  const matrix = Array.from({ length: n }, () => new Array(n).fill(0));
  for (let i = 0; i < n; i++) {
    matrix[i][i] = 1;
    for (let j = i + 1; j < n; j++) {
      const s = cosineSimilarity(embeddings[i], embeddings[j]);
      matrix[i][j] = s;
      matrix[j][i] = s;
    }
  }
  return matrix;
}

/** Inspectable statistics for a single 384-d [CLS] embedding vector. */
export function summarizeVector(vec) {
  if (!vec || !vec.length) {
    return { dim: 0, l2: 0, l1: 0, min: 0, max: 0, meanAbs: 0, nearZeroPct: 0, topDims: [] };
  }
  const dim = vec.length;
  let sq = 0;
  let l1 = 0;
  let min = Infinity;
  let max = -Infinity;
  let nearZero = 0;
  const indexed = [];
  for (let i = 0; i < dim; i++) {
    const v = Number(vec[i]) || 0;
    sq += v * v;
    const av = Math.abs(v);
    l1 += av;
    if (v < min) min = v;
    if (v > max) max = v;
    if (av < 0.01) nearZero += 1;
    indexed.push({ index: i, value: v, abs: av });
  }
  indexed.sort((a, b) => b.abs - a.abs);
  return {
    dim,
    l2: Math.sqrt(sq),
    l1,
    min,
    max,
    meanAbs: l1 / dim,
    nearZeroPct: (nearZero / dim) * 100,
    topDims: indexed.slice(0, 6).map(({ index, value }) => ({ index, value })),
  };
}

// ── Deterministic 2D Power-Iteration PCA + Out-of-Sample Projection ──────────

function normalizeArrayInPlace(arr) {
  let s = 0;
  for (let i = 0; i < arr.length; i++) s += arr[i] * arr[i];
  const n = Math.sqrt(s);
  if (n > 1e-12) {
    for (let i = 0; i < arr.length; i++) arr[i] /= n;
  }
  return n;
}

function deterministicSeedVector(n, seedOffset) {
  const v = new Array(n);
  for (let i = 0; i < n; i++) {
    v[i] = Math.sin((i + 1) * (1.6180339887 + seedOffset * 0.7320508)) + 0.15 * Math.cos((i + 2) * (seedOffset + 1.3));
  }
  normalizeArrayInPlace(v);
  return v;
}

function topEigenSymmetric(M, n, seedOffset = 0) {
  let v = deterministicSeedVector(n, seedOffset);
  let lambda = 0;
  for (let iter = 0; iter < 250; iter++) {
    const w = new Array(n).fill(0);
    for (let i = 0; i < n; i++) {
      let s = 0;
      const row = M[i];
      for (let j = 0; j < n; j++) s += row[j] * v[j];
      w[i] = s;
    }
    // Rayleigh quotient preserves eigenvalue sign.
    let rayleigh = 0;
    for (let i = 0; i < n; i++) rayleigh += v[i] * w[i];
    const norm = normalizeArrayInPlace(w);
    if (norm < 1e-12) {
      lambda = 0;
      break;
    }
    // Fix sign ambiguity deterministically so repeated calls never flip axes.
    let maxIdx = 0;
    let maxAbs = 0;
    for (let i = 0; i < n; i++) {
      const a = Math.abs(w[i]);
      if (a > maxAbs) {
        maxAbs = a;
        maxIdx = i;
      }
    }
    if (w[maxIdx] < 0) {
      for (let i = 0; i < n; i++) w[i] = -w[i];
    }
    let diff = 0;
    for (let i = 0; i < n; i++) diff += Math.abs(w[i] - v[i]);
    v = w;
    lambda = Math.max(0, rayleigh);
    if (diff < 1e-10) break;
  }
  return [v, lambda];
}

function deflateSymmetric(M, u, lambda, n) {
  for (let i = 0; i < n; i++) {
    const lu = lambda * u[i];
    for (let j = 0; j < n; j++) {
      M[i][j] -= lu * u[j];
    }
  }
}

/**
 * Fit deterministic 2D PCA via the centered n x n Gram matrix and recover the exact
 * d-dimensional orthonormal basis vectors (pc1, pc2) so out-of-sample queries or live
 * edits can be projected cleanly onto the frozen constellation.
 */
export function fitPca2D(embeddings) {
  const n = Array.isArray(embeddings) ? embeddings.length : 0;
  const d = n > 0 && embeddings[0] ? embeddings[0].length : 0;
  if (n < 2 || d === 0) {
    return {
      points: Array.from({ length: n }, () => ({ x: 0, y: 0 })),
      mean: new Float32Array(d),
      pc1: new Float32Array(d),
      pc2: new Float32Array(d),
      eigenvalues: [0, 0],
      explainedRatios: [0, 0],
      explained: 0,
    };
  }

  const mean = new Float32Array(d);
  for (let i = 0; i < n; i++) {
    const v = embeddings[i];
    for (let k = 0; k < d; k++) mean[k] += (Number(v[k]) || 0) / n;
  }

  const X = Array.from({ length: n }, (_, i) => {
    const row = new Float32Array(d);
    const v = embeddings[i];
    for (let k = 0; k < d; k++) row[k] = (Number(v[k]) || 0) - mean[k];
    return row;
  });

  // Centered Gram matrix G = X * X^T (n x n).
  const G = Array.from({ length: n }, () => new Array(n).fill(0));
  let totalVar = 0;
  for (let i = 0; i < n; i++) {
    for (let j = i; j < n; j++) {
      let s = 0;
      const xi = X[i];
      const xj = X[j];
      for (let k = 0; k < d; k++) s += xi[k] * xj[k];
      G[i][j] = s;
      G[j][i] = s;
      if (i === j) totalVar += s;
    }
  }

  const [u1, l1] = topEigenSymmetric(G, n, 0);
  deflateSymmetric(G, u1, l1, n);
  const [u2, l2] = topEigenSymmetric(G, n, 1);

  // Recover d-dimensional principal directions v_m = X^T u_m / sqrt(lambda_m).
  const pc1 = new Float32Array(d);
  const pc2 = new Float32Array(d);
  if (l1 > 1e-12) {
    for (let i = 0; i < n; i++) {
      const w = u1[i];
      const xi = X[i];
      for (let k = 0; k < d; k++) pc1[k] += w * xi[k];
    }
    normalizeArrayInPlace(pc1);
  }
  if (l2 > 1e-12) {
    for (let i = 0; i < n; i++) {
      const w = u2[i];
      const xi = X[i];
      for (let k = 0; k < d; k++) pc2[k] += w * xi[k];
    }
    // Gram-Schmidt orthogonalize pc2 against pc1 for numerical precision.
    let dot12 = 0;
    for (let k = 0; k < d; k++) dot12 += pc2[k] * pc1[k];
    for (let k = 0; k < d; k++) pc2[k] -= dot12 * pc1[k];
    normalizeArrayInPlace(pc2);
  }

  // Project training points using the exact recovered (pc1, pc2) basis so out-of-sample
  // projections are 100% coordinate-consistent with training points.
  const points = X.map((xi) => {
    let x = 0;
    let y = 0;
    for (let k = 0; k < d; k++) {
      x += xi[k] * pc1[k];
      y += xi[k] * pc2[k];
    }
    return { x, y };
  });

  const r1 = totalVar > 1e-12 ? Math.min(1, l1 / totalVar) : 0;
  const r2 = totalVar > 1e-12 ? Math.min(1, l2 / totalVar) : 0;
  const explained = Math.min(1, r1 + r2);

  return {
    points,
    mean,
    pc1,
    pc2,
    eigenvalues: [l1, l2],
    explainedRatios: [r1, r2],
    explained,
  };
}

/** Project any out-of-sample embedding vector onto a fitted PCA 2D basis. */
export function projectPca2D(vec, pcaModel) {
  if (!vec || !pcaModel || !pcaModel.mean || vec.length !== pcaModel.mean.length) {
    return { x: 0, y: 0 };
  }
  const { mean, pc1, pc2 } = pcaModel;
  let x = 0;
  let y = 0;
  for (let k = 0; k < mean.length; k++) {
    const centered = (Number(vec[k]) || 0) - mean[k];
    x += centered * pc1[k];
    y += centered * pc2[k];
  }
  return { x, y };
}

// ── Semantic Clustering, Deduplication & Search Ranking ──────────────────────

/**
 * Connected-component clustering at cosine similarity >= threshold.
 * Returns clusters sorted by size descending, plus all duplicate pairs above threshold.
 */
export function clusterByCosine(items, embeddings, threshold = 0.82) {
  const n = Array.isArray(items) ? items.length : 0;
  if (n === 0 || !Array.isArray(embeddings) || embeddings.length !== n) {
    return { clusters: [], duplicatePairs: [], uniqueCount: 0, duplicateCount: 0, threshold };
  }
  const sim = cosineMatrix(embeddings);
  const parent = Array.from({ length: n }, (_, i) => i);
  const find = (x) => {
    while (parent[x] !== x) {
      parent[x] = parent[parent[x]];
      x = parent[x];
    }
    return x;
  };
  const union = (a, b) => {
    const ra = find(a);
    const rb = find(b);
    if (ra !== rb) {
      if (ra < rb) parent[rb] = ra;
      else parent[ra] = rb;
    }
  };

  const duplicatePairs = [];
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      if (sim[i][j] >= threshold) {
        union(i, j);
        duplicatePairs.push({ i, j, sim: sim[i][j] });
      }
    }
  }
  duplicatePairs.sort((a, b) => b.sim - a.sim);

  const groups = new Map();
  for (let i = 0; i < n; i++) {
    const r = find(i);
    if (!groups.has(r)) groups.set(r, []);
    groups.get(r).push(i);
  }

  const clusters = [...groups.values()].map((memberIndices, idx) => {
    // Representative = medoid (highest mean cosine similarity to other members in cluster).
    let bestRep = memberIndices[0];
    let bestAvg = -Infinity;
    let maxIntraSim = memberIndices.length > 1 ? -Infinity : 1;
    let minIntraSim = memberIndices.length > 1 ? Infinity : 1;
    for (const i of memberIndices) {
      let sum = 0;
      for (const j of memberIndices) {
        if (i === j) continue;
        const s = sim[i][j];
        sum += s;
        if (s > maxIntraSim) maxIntraSim = s;
        if (s < minIntraSim) minIntraSim = s;
      }
      const avg = memberIndices.length > 1 ? sum / (memberIndices.length - 1) : 1;
      if (avg > bestAvg) {
        bestAvg = avg;
        bestRep = i;
      }
    }
    return {
      id: idx + 1,
      representativeIndex: bestRep,
      memberIndices,
      size: memberIndices.length,
      maxIntraSim,
      minIntraSim,
    };
  });

  clusters.sort((a, b) => b.size - a.size || a.representativeIndex - b.representativeIndex);
  clusters.forEach((c, idx) => {
    c.id = idx + 1;
  });

  const uniqueCount = clusters.length;
  const duplicateCount = n - uniqueCount;
  return { clusters, duplicatePairs, uniqueCount, duplicateCount, threshold };
}

/** Rank documents against a query vector by cosine similarity descending. */
export function rankByQuery(queryVec, docVecs, docs = []) {
  const n = Array.isArray(docVecs) ? docVecs.length : 0;
  const scored = [];
  for (let i = 0; i < n; i++) {
    scored.push({
      index: i,
      score: cosineSimilarity(queryVec, docVecs[i]),
      doc: docs[i] ?? null,
    });
  }
  scored.sort((a, b) => b.score - a.score || a.index - b.index);
  return scored.map((entry, idx) => ({
    ...entry,
    rank: idx + 1,
  }));
}

/** Compute retrieval margin: target document score minus highest non-target distractor score. */
export function computeNeedleMetrics(rankedResults, targetIndex) {
  if (!Array.isArray(rankedResults) || rankedResults.length === 0) {
    return { targetRank: null, targetScore: null, bestDistractorScore: null, margin: null, topHit: false };
  }
  const target = rankedResults.find((r) => r.index === targetIndex);
  const distractors = rankedResults.filter((r) => r.index !== targetIndex);
  const bestDistractor = distractors.length ? distractors[0] : null;
  if (!target) {
    return { targetRank: null, targetScore: null, bestDistractorScore: null, margin: null, topHit: false };
  }
  const margin = bestDistractor ? target.score - bestDistractor.score : null;
  return {
    targetRank: target.rank,
    targetScore: target.score,
    bestDistractorIndex: bestDistractor ? bestDistractor.index : null,
    bestDistractorScore: bestDistractor ? bestDistractor.score : null,
    margin,
    topHit: target.rank === 1,
  };
}

// ── Text & Token Helpers ─────────────────────────────────────────────────────

/** Fast client-side subword token count estimate before running the real ModernBERT tokenizer. */
export function estimateTokens(text) {
  const trimmed = String(text ?? "").trim();
  if (!trimmed) return 0;
  const words = trimmed.split(/\s+/).length;
  return Math.max(1, Math.round(words * 1.28));
}

/** Truncate text cleanly at a word budget for previewing short-context limits. */
export function truncateToWordBudget(text, maxWords) {
  const words = String(text ?? "").trim().split(/\s+/).filter(Boolean);
  if (words.length <= maxWords) return { text: words.join(" "), truncated: false, keptWords: words.length, totalWords: words.length };
  return {
    text: words.slice(0, maxWords).join(" "),
    truncated: true,
    keptWords: maxWords,
    totalWords: words.length,
  };
}

/** Parse one-item-per-line or blank-line-separated paragraphs cleanly. */
export function parseTextItems(raw, { mode = "lines" } = {}) {
  const normalized = String(raw ?? "").replace(/\r\n?/g, "\n").trim();
  if (!normalized) return [];
  const parts = mode === "paragraphs"
    ? normalized.split(/\n\s*\n+/)
    : normalized.split(/\n+/);
  return parts.map((s) => s.trim()).filter(Boolean);
}

// ── Formula-Safe CSV & JSON Exporters ────────────────────────────────────────

const CSV_FORMULA_PREFIX_RE = /^[\t\r\n ]*[=+\-@]|^[\t\r\n]/;

/**
 * Neutralize spreadsheet formula triggers and apply RFC 4180 CSV cell quoting.
 * Guards against leading =, +, -, @ (including after spaces/tabs/newlines) and leading control chars.
 */
export function escapeCsvCell(value) {
  let str = value == null ? "" : String(value);
  if (CSV_FORMULA_PREFIX_RE.test(str)) {
    str = `'${str}`;
  }
  if (/[",\r\n]/.test(str)) {
    return `"${str.replace(/"/g, '""')}"`;
  }
  return str;
}

/** Format an array of row objects into RFC 4180 CRLF CSV with formula neutralization. */
export function formatExportCsv(rows, columns) {
  const cols = Array.isArray(columns) ? columns : [];
  const lines = [cols.map(escapeCsvCell).join(",")];
  for (const row of Array.isArray(rows) ? rows : []) {
    lines.push(cols.map((c) => escapeCsvCell(row?.[c])).join(","));
  }
  return lines.join("\r\n") + "\r\n";
}

/** Format a JSON export with consistent Granite R2 provenance metadata. */
export function formatExportJson(payload) {
  return JSON.stringify(
    {
      upstreamModel: UPSTREAM_MODEL,
      onnxRepo: ONNX_REPO,
      license: LICENSE,
      architecture: ARCHITECTURE,
      pooling: POOLING,
      embeddingDim: EMBEDDING_DIM,
      maxContextTokens: MAX_CONTEXT_TOKENS,
      exportedAt: new Date().toISOString(),
      ...payload,
    },
    null,
    2,
  );
}

// ── Curated Grounded Presets ─────────────────────────────────────────────────

export const OVERVIEW_PRESETS = [
  {
    id: "enterprise-paraphrases",
    label: "Enterprise RAG & Paraphrases",
    description: "Short query-passage pairs across cloud infrastructure, baking, and finance.",
    items: [
      "How do we rotate TLS certificates automatically across Kubernetes ingress controllers?",
      "Automated X.509 renewal with cert-manager refreshes ingress TLS secrets before expiration.",
      "Cold-fermenting sourdough dough overnight in the refrigerator develops lactic tang and open crumb.",
      "Retarding country bread loaves at 4°C for fourteen hours improves crust blistering and digestibility.",
      "Quarterly operating margin expanded by 180 basis points as cloud infrastructure utilization improved.",
      "Higher server fleet efficiency lifted Q3 EBITDA margins nearly two percentage points year over year.",
    ],
  },
  {
    id: "code-retrieval",
    label: "Code & API Retrieval",
    description: "Natural-language developer questions paired with implementation descriptions (COIR-style).",
    items: [
      "Serialize async tasks in JavaScript so only one Web Worker inference runs at a time.",
      "Chain each task onto a shared opQueue promise so concurrent worker requests execute strictly FIFO.",
      "Prevent CSV spreadsheet formula injection when exporting user-entered strings.",
      "Prefix cells matching leading equals, plus, minus, or at signs with a single quote before RFC 4180 escaping.",
      "Project 384-dimensional unit embeddings onto two axes without shifting anchor coordinates.",
      "Recover orthonormal principal component vectors from the centered Gram matrix to project out-of-sample queries.",
    ],
  },
  {
    id: "long-paragraphs",
    label: "Long Multi-Paragraph Policies",
    description: "Rich multi-sentence technical paragraphs exercising Granite R2's 8,192-token ModernBERT encoder.",
    items: [
      "Global Incident Response Charter: Primary telemetry ingestion runs across three availability zones with automated health probes every fifteen seconds. When regional packet loss exceeds two percent for ninety consecutive seconds, edge proxies drain active gRPC streams and shift read replicas to warm standby capacity while preserving write-ahead logs in object storage.",
      "Disaster Recovery Runbook: Regional failover triggers automatically whenever synthetic latency probes report elevated drop rates across edge nodes. Traffic managers drain active RPC connections gracefully and promote standby read clusters while maintaining durable WAL snapshots in multi-region buckets.",
      "Botanical Seed Bank Protocol: Recalcitrant tropical seeds cannot tolerate conventional sub-zero desiccation and lose viability below twenty percent moisture content. Curators instead excise embryonic axes under laminar airflow, apply sucrose cryoprotectant droplets, and vitrify specimens rapidly in liquid nitrogen vapor.",
      "Maritime Autonomous Navigation Note: Coastal surface vessels fuse X-band marine radar tracks with AIS transponders and optical horizon cameras to maintain COLREGs-compliant separation in dense fog. When GPS signals experience spoofing near busy straits, inertial dead reckoning cross-checks seabed bathymetry contours.",
    ],
  },
];

// Shared authentic long enterprise boilerplate prefix (~560 words / ~720+ tokens) used in
// Needle-in-a-Haystack presets so any 256-token or 512-token model truncates BEFORE the
// decisive buried fact at token ~750-950, while Granite R2 reads the entire document!
const SHARED_POLICY_PREAMBLE = [
  "SECTION 1 — ORGANIZATIONAL GOVERNANCE AND STANDARD OPERATING SCOPE. This operational handbook establishes uniform administrative procedures, cross-departmental review cadences, record-keeping responsibilities, and quarterly audit checkpoints applicable to all regional divisions, branch offices, contracted service providers, and internal platform engineering teams operating within the enterprise compliance perimeter.",
  "All departmental managers must maintain an up-to-date directory of authorized signatories, escalate material schedule changes through the standard change-advisory committee every Tuesday morning, and archive signed meeting minutes in the central document repository within five business days of adjournment. Routine correspondence, vendor onboarding questionnaires, facility badge requests, and annual training attestations follow the baseline retention calendar published by Corporate Operations.",
  "SECTION 2 — DOCUMENTATION FORMATTING, VERSIONING, AND REVIEW CYCLES. Every controlled specification carries a major-minor revision identifier, an effective date in ISO-8601 format, a designated document owner, and an executive sponsor. Draft revisions circulate for a minimum ten-day peer comment window during which stakeholders from legal affairs, procurement, finance, human resources, and workplace services may submit clarifying annotations.",
  "Editorial amendments that correct typography, update internal hyperlink paths, or refresh organizational chart titles do not require full committee re-ratification provided the document owner logs a concise rationale in the changelog table. Substantive operational changes must be accompanied by an impact checklist summarizing affected business units, employee communication timelines, and transitional grace periods.",
  "SECTION 3 — STANDARD WORKPLACE INFRASTRUCTURE AND GENERAL COMMUNICATIONS. Conference rooms, shared printing kiosks, corporate email distribution lists, project tracking boards, and intranet knowledge portals are provisioned centrally through the Enterprise Service Desk. Employees requesting temporary guest credentials for visiting auditors or external consultants should submit a standard access ticket at least forty-eight hours prior to arrival.",
  "Monthly operational digests summarize ticket resolution times, office occupancy trends, software license renewals, and upcoming maintenance windows scheduled on Sunday evenings between midnight and four in the morning local time. Teams planning routine quarterly offsites or cross-functional workshops must reconcile travel budgets against departmental cost centers before confirming external venue reservations.",
  "SECTION 4 — GENERAL CONTINUITY CHECKLIST AND VENDOR COORDINATION. Regional coordinators verify emergency contact trees at the beginning of each calendar quarter, confirm that backup battery packs in local wiring closets pass automated self-tests, and reconcile hardware asset inventories against procurement ledgers. External facility vendors receive quarterly performance scorecards measuring responsiveness, invoice accuracy, and adherence to scheduled preventive maintenance intervals.",
  "When routine software updates roll out to employee workstations, pilot cohorts evaluate compatibility across common productivity suites for seventy-two hours before general availability. Help-desk analysts categorize routine inquiries by severity tier, link recurring questions to curated self-service articles, and review customer satisfaction scores during Friday operational standups to identify documentation gaps across global offices.",
  "SECTION 5 — ARCHIVAL STEWARDSHIP AND QUARTERLY SIGN-OFF. Before closing each fiscal quarter, division controllers confirm that all standard operating manuals carry current review timestamps, verify that retired drafts are clearly watermarked as superseded in the shared portal, and transmit a brief compliance attestation memorandum to the Corporate Governance Secretariat for consolidated annual reporting.",
].join("\n\n");

export const NEEDLE_PRESETS = [
  {
    id: "cloud-failover-sla",
    label: "Buried Cloud Failover & RTO Clause (~820 tok)",
    description:
      "Four ~820-token enterprise handbooks sharing an identical ~700-token governance preamble. Only the final addendum (past token 700 — completely invisible to 256/512-token encoders!) differentiates the documents.",
    query:
      "Which regional failover cluster handles emergency PostgreSQL ledger recovery and what is the exact RTO target and cryptographic vault quorum?",
    headerQuery:
      "What is the weekly change-advisory committee schedule and document peer comment window?",
    targetIndex: 1,
    needleHighlight:
      "ADDENDUM B-14 (CRITICAL DATABASE FAILOVER): Emergency PostgreSQL ledger recovery fails over exclusively to the Frankfurt-Zurich sovereign cluster (eu-central-sov-2) under a hard 4-minute Recovery Time Objective (RTO) and zero-data-loss synchronous WAL replication. Decrypting the cold disaster-recovery snapshot requires a 3-of-5 Shamir cryptographic hardware-security-module (HSM) quorum signed by on-call SRE principals.",
    documents: [
      {
        id: "doc-a",
        title: "Handbook A — Office Catering & Commuter Shuttle Addendum",
        shortLabel: "Doc A (Shuttle)",
        text:
          SHARED_POLICY_PREAMBLE +
          "\n\nADDENDUM A-09 (CAMPUS COMMUTER SHUTTLES AND CAFETERIA HOURS): Electric commuter coaches depart the downtown rail terminal every twenty minutes from 07:00 to 09:40 and return every twenty-five minutes after 16:30. The north atrium cafeteria serves hot breakfast until 10:15, rotates seasonal Mediterranean lunch bowls on Wednesdays, and provides compostable takeout containers for evening study groups.",
      },
      {
        id: "doc-b",
        title: "Handbook B — Sovereign PostgreSQL Failover & HSM Quorum Addendum",
        shortLabel: "Doc B (Failover Needle)",
        text:
          SHARED_POLICY_PREAMBLE +
          "\n\nADDENDUM B-14 (CRITICAL DATABASE FAILOVER): Emergency PostgreSQL ledger recovery fails over exclusively to the Frankfurt-Zurich sovereign cluster (eu-central-sov-2) under a hard 4-minute Recovery Time Objective (RTO) and zero-data-loss synchronous WAL replication. Decrypting the cold disaster-recovery snapshot requires a 3-of-5 Shamir cryptographic hardware-security-module (HSM) quorum signed by on-call SRE principals.",
      },
      {
        id: "doc-c",
        title: "Handbook C — Ergonomic Furniture & Home-Office Stipend Addendum",
        shortLabel: "Doc C (Stipend)",
        text:
          SHARED_POLICY_PREAMBLE +
          "\n\nADDENDUM C-22 (ERGONOMIC WORKSPACE REIMBURSEMENT): Full-time remote staff are eligible for an annual $750 ergonomic stipend covering height-adjustable standing desks, lumbar task chairs, external monitor arms, and low-glare bias lighting. Receipts must be itemized and uploaded to the expense portal within forty-five days of purchase for payroll reimbursement.",
      },
      {
        id: "doc-d",
        title: "Handbook D — Trade-Show Booth Shipping & Swag Inventory Addendum",
        shortLabel: "Doc D (Events)",
        text:
          SHARED_POLICY_PREAMBLE +
          "\n\nADDENDUM D-31 (CONFERENCE LOGISTICS AND PROMOTIONAL MERCHANDISE): Modular exhibition backdrops, retractable banners, and recycled-cotton tote bags ship via freight consolidation ten business days ahead of industry conferences. Marketing coordinators must inspect crate seals upon arrival at the convention hall loading dock and log remaining sticker packs before return drayage.",
      },
    ],
  },
  {
    id: "biopharma-cold-chain",
    label: "Buried Cryogenic Cold-Chain Protocol (~830 tok)",
    description:
      "Four ~830-token operational manuals with identical administrative headers. The buried biological cold-chain excursion threshold lives past token 710.",
    query:
      "What is the maximum thermal excursion temperature for mRNA lipid nanoparticle vials and how quickly must samples move to dry-ice shippers?",
    headerQuery:
      "How should external facility vendors be evaluated and how long do workstation pilot cohorts test updates?",
    targetIndex: 2,
    needleHighlight:
      "APPENDIX M-7 (MRNA LIPID NANOPARTICLE COLD-CHAIN EXCURSION): Frozen mRNA-LNP clinical batches must stay at -70°C ± 10°C inside ultra-low-temperature freezers. If telemetry probes detect a thermal excursion above -55°C for more than 12 minutes, quality pharmacists must transfer sealed cartons into validated pelleted dry-ice shippers within 18 minutes and quarantine the lot for dynamic light-scattering assay.",
    documents: [
      {
        id: "bio-1",
        title: "Manual 1 — Fleet Vehicle Charging & Parking Garage Appendix",
        shortLabel: "Doc 1 (Fleet EV)",
        text:
          SHARED_POLICY_PREAMBLE +
          "\n\nAPPENDIX K-3 (ELECTRIC FLEET CHARGING STATIONS): Level-2 charging bays on underground deck P2 reserve four hours per employee session during weekday mornings. Drivers move vehicles promptly after reaching eighty percent state-of-charge so afternoon shift technicians can plug in pool hatchbacks before dusk.",
      },
      {
        id: "bio-2",
        title: "Manual 2 — Patent Filing Bonus & Academic Publishing Appendix",
        shortLabel: "Doc 2 (Patents)",
        text:
          SHARED_POLICY_PREAMBLE +
          "\n\nAPPENDIX L-5 (INVENTION DISCLOSURE AND JOURNAL PREPRINTS): Researchers submitting conference papers or open-source datasets notify intellectual property counsel thirty days ahead of camera-ready deadlines. Utility patent grants receive a recognition award split evenly among listed co-inventors during the autumn innovation town hall.",
      },
      {
        id: "bio-3",
        title: "Manual 3 — mRNA-LNP Ultra-Low Cold-Chain Excursion Appendix",
        shortLabel: "Doc 3 (Cold-Chain Needle)",
        text:
          SHARED_POLICY_PREAMBLE +
          "\n\nAPPENDIX M-7 (MRNA LIPID NANOPARTICLE COLD-CHAIN EXCURSION): Frozen mRNA-LNP clinical batches must stay at -70°C ± 10°C inside ultra-low-temperature freezers. If telemetry probes detect a thermal excursion above -55°C for more than 12 minutes, quality pharmacists must transfer sealed cartons into validated pelleted dry-ice shippers within 18 minutes and quarantine the lot for dynamic light-scattering assay.",
      },
      {
        id: "bio-4",
        title: "Manual 4 — Library Subscriptions & Interlibrary Loan Appendix",
        shortLabel: "Doc 4 (Library)",
        text:
          SHARED_POLICY_PREAMBLE +
          "\n\nAPPENDIX N-8 (DIGITAL ARCHIVE AND PERIODICAL SUBSCRIPTIONS): Departmental book orders and technical journal subscriptions renew automatically each November unless flagged for cancellation by research librarians. Out-of-print conference proceedings may be requested through consortium interlibrary loan with standard five-day PDF delivery.",
      },
    ],
  },
  {
    id: "satellite-attitude-control",
    label: "Buried Orbital Reaction-Wheel Desaturation (~830 tok)",
    description:
      "Four ~830-token engineering SOPs sharing the same governance preamble; only Addendum S-42 past token 710 specifies the magnetorquer desaturation maneuver.",
    query:
      "At what RPM threshold does the satellite fire its B-dot magnetorquer coils to desaturate the momentum reaction wheels?",
    headerQuery:
      "What are the formatting rules for document version numbers and editorial changelog updates?",
    targetIndex: 0,
    needleHighlight:
      "ADDENDUM S-42 (ATTITUDE CONTROL & REACTION-WHEEL DESATURATION): Whenever any three-axis reaction wheel exceeds 4,800 RPM due to secular solar-radiation torque, the flight computer autonomously pulses the tri-axial B-dot magnetorquer coils against Earth's geomagnetic field for 180 seconds during the ascending high-latitude pass until wheel speed drops below 1,200 RPM.",
    documents: [
      {
        id: "sat-1",
        title: "SOP 1 — Reaction-Wheel & Magnetorquer Desaturation Addendum",
        shortLabel: "Doc 1 (Orbital Needle)",
        text:
          SHARED_POLICY_PREAMBLE +
          "\n\nADDENDUM S-42 (ATTITUDE CONTROL & REACTION-WHEEL DESATURATION): Whenever any three-axis reaction wheel exceeds 4,800 RPM due to secular solar-radiation torque, the flight computer autonomously pulses the tri-axial B-dot magnetorquer coils against Earth's geomagnetic field for 180 seconds during the ascending high-latitude pass until wheel speed drops below 1,200 RPM.",
      },
      {
        id: "sat-2",
        title: "SOP 2 — Acoustic Studio Foam & Podcast Booking Addendum",
        shortLabel: "Doc 2 (Podcast)",
        text:
          SHARED_POLICY_PREAMBLE +
          "\n\nADDENDUM T-12 (INTERNAL BROADCAST ROOM RESERVATIONS): Employees recording product demos or engineering podcasts reserve the soundproof booth in ninety-minute blocks via the shared room calendar. Dynamic cardioid microphones, pop filters, and USB audio interfaces must be returned to the charging cabinet after sessions.",
      },
      {
        id: "sat-3",
        title: "SOP 3 — Botanical Courtyard Irrigation & Pollinator Beds Addendum",
        shortLabel: "Doc 3 (Courtyard)",
        text:
          SHARED_POLICY_PREAMBLE +
          "\n\nADDENDUM U-19 (LANDSCAPING AND RAINWATER HARVESTING): Native lavender, milkweed, and perennial grasses around the south courtyard rely on drip irrigation fed by rooftop cisterns. Grounds crews suspend mowing during May to support solitary bees and compost pruned branches on site.",
      },
      {
        id: "sat-4",
        title: "SOP 4 — Bicycle Locker Keycards & Shower Towel Service Addendum",
        shortLabel: "Doc 4 (Bike Room)",
        text:
          SHARED_POLICY_PREAMBLE +
          "\n\nADDENDUM V-04 (ACTIVE COMMUTER FACILITIES): Covered bicycle cages on the ground floor include dual-stage floor pumps, torque wrenches, and twenty-four e-bike charging lockers. Fresh cotton towels are restocked every morning in the locker rooms and laundered off-site three times weekly.",
      },
    ],
  },
];

export const CORPUS_PRESETS = [
  {
    id: "support-kb-dedup",
    label: "Support KB (Near-Duplicate Incident Guides)",
    query: "How do I recover a stuck WebGPU shader cache or clear IndexedDB model weights?",
    threshold: 0.80,
    documents: [
      {
        id: "kb-1",
        title: "KB-101 · Clearing Corrupted Browser Model Cache",
        text: "When a downloaded ONNX model fails checksum verification after an interrupted Wi-Fi session, open the model loader panel and click Clear cached model. This purges the transformers-cache Cache Storage entries and resets the IndexedDB validation record so the next load fetches clean verified shards.",
      },
      {
        id: "kb-2",
        title: "KB-102 · Fixing Interrupted ONNX Downloads & Cache Storage",
        text: "If an in-browser neural network stops initializing due to partial or corrupted weights from a dropped network connection, use the Clear cached model control to wipe transformers-cache blobs and IndexedDB validation metadata before downloading fresh weights.",
      },
      {
        id: "kb-3",
        title: "KB-103 · Recovering Stale WebGPU Pipeline Shaders",
        text: "After a GPU driver update on macOS or Windows, WebGPU compute pipelines can stall during shader compilation. Release the model from memory, reload the tab, or switch temporarily to CPU WASM q8 execution while the browser invalidates its compiled WGSL shader cache.",
      },
      {
        id: "kb-4",
        title: "KB-104 · Multi-Region PostgreSQL Read Replica Lag",
        text: "Elevated replication lag on read replicas typically stems from long-running analytical transactions blocking vacuum replay on the standby node. Enable hot_standby_feedback selectively and route batch reporting queries to a dedicated delayed replica so customer traffic stays fresh.",
      },
      {
        id: "kb-5",
        title: "KB-105 · Diagnosing Standby Database Replay Delay",
        text: "When PostgreSQL read-only standbys fall minutes behind the primary writer, inspect pg_stat_replication for heavy analytical queries preventing WAL apply. Moving long BI exports onto an isolated reporting replica prevents vacuum conflicts and restores low-latency reads.",
      },
      {
        id: "kb-6",
        title: "KB-106 · Configuring SAML Single Sign-On Group Claims",
        text: "Enterprise identity providers map organizational roles through SAML 2.0 assertion attributes. Configure the groups attribute URI in your IdP metadata XML, upload the X.509 signing certificate, and verify least-privilege role bindings in the staging workspace before enforcing SSO.",
      },
      {
        id: "kb-7",
        title: "KB-107 · Zero-Downtime TLS Certificate Rotation",
        text: "Automated ACME HTTP-01 and DNS-01 challenges renew leaf TLS certificates thirty days prior to expiry. Ingress controllers hot-reload updated PEM chains without dropping active HTTP/2 streams, while monitoring alerts fire if any certificate drops below fourteen days remaining.",
      },
      {
        id: "kb-8",
        title: "KB-108 · Eliminating Formula Injection in CSV Exports",
        text: "Spreadsheet applications execute cell values beginning with equals, plus, minus, or at symbols as active formulas. Neutralize untrusted export strings by prepending a single apostrophe whenever a cell matches leading formula characters or control tabs before RFC 4180 quoting.",
      },
    ],
  },
  {
    id: "rfc-archive",
    label: "Engineering RFCs & Architecture Notes",
    query: "Why does ModernBERT alternate global and sliding-window RoPE layers for 8192-token context?",
    threshold: 0.78,
    documents: [
      {
        id: "rfc-1",
        title: "RFC-01 · Alternating Attention for 8K Document Encoders",
        text: "Quadratic self-attention over 8,192 tokens creates prohibitive latency on CPU WASM. ModernBERT solves this by placing global RoPE (theta=80,000) full attention every third layer while the intermediate layers attend within a 128-token local sliding window (theta=10,000), keeping inference linear in document length.",
      },
      {
        id: "rfc-2",
        title: "RFC-02 · Scaling Transformer Context with Local + Global RoPE",
        text: "To support 8K-token bi-encoder retrieval without O(n^2) memory blowup, alternating attention schedules restrict two out of every three layers to a 128-token local window and reserve full-sequence RoPE attention for every third block so the [CLS] token aggregates global context cheaply.",
      },
      {
        id: "rfc-3",
        title: "RFC-03 · Worker FIFO Queue & Epoch Disposal Invariants",
        text: "Every browser AI worker must serialize ONNX Runtime calls through a strict FIFO promise queue because concurrent OrtRun invocations corrupt shared WASM heap arenas. Tracking separate loadEpoch and disposeEpoch counters guarantees a user clicking Release mid-load never triggers a ghost ready event.",
      },
      {
        id: "rfc-4",
        title: "RFC-04 · Content-Addressable OPFS Model Storage",
        text: "Origin Private File System streams allow browsers to persist large quantized model weights sequentially without double-buffering entire gigabyte ArrayBuffers in JavaScript RAM. Resumable HTTP Range fetches verify SHA-256 chunk digests before committing the manifest.",
      },
      {
        id: "rfc-5",
        title: "RFC-05 · Designing Accessible 44px Touch Controls",
        text: "Interactive lab controls including filter chips, range sliders, custom checkboxes, and disclosure summaries must maintain at least 44 by 44 CSS pixel tap targets at 360px mobile viewports and announce asynchronous worker transitions through polite aria-live status regions.",
      },
      {
        id: "rfc-6",
        title: "RFC-06 · CLS Token Pooling vs Mean Pooling in Bi-Encoders",
        text: "While older Sentence-BERT checkpoints average all non-padding token states, IBM Granite Embedding R2 is contrastively trained on the leading [CLS] token representation followed by L2 normalization. Using mean pooling on a CLS-trained model measurably degrades retrieval precision.",
      },
    ],
  },
];

export const WILD_ANCHORS = [
  {
    id: "distributed-systems",
    label: "Distributed Systems",
    shortLabel: "Systems",
    text: "Raft consensus protocols replicate state machine logs across fault-tolerant clusters using leader election, heartbeats, and quorum commits to prevent split-brain writes during network partitions.",
  },
  {
    id: "forest-ecology",
    label: "Forest Ecology",
    shortLabel: "Ecology",
    text: "Old-growth temperate rainforests cycle carbon and nitrogen through mycorrhizal fungal networks connecting Douglas fir root systems beneath mossy understory canopies.",
  },
  {
    id: "culinary-baking",
    label: "Artisan Baking",
    shortLabel: "Baking",
    text: "Wild-yeast sourdough fermentation relies on lactobacilli, high-hydration stone-milled wheat flour, steam-injected hearth ovens, and long cold proofing for caramelized crust flavor.",
  },
  {
    id: "orbital-mechanics",
    label: "Orbital Mechanics",
    shortLabel: "Orbital",
    text: "Sun-synchronous low-Earth satellites adjust orbital inclination and execute Hohmann transfer burns using star trackers, reaction wheels, and bipropellant thrusters.",
  },
  {
    id: "constitutional-law",
    label: "Constitutional Law",
    shortLabel: "Law",
    text: "Appellate courts interpret statutory ambiguity, procedural due process, and separation of powers through binding precedent, amicus briefs, and judicial review.",
  },
  {
    id: "acoustic-dsp",
    label: "Acoustic DSP",
    shortLabel: "Audio DSP",
    text: "Real-time polyphonic synthesizers shape harmonic spectra using oversampled wavetable oscillators, resonant biquad low-pass filters, and short-time Fourier phase vocoders.",
  },
];

export const WILD_DRIFT_SCENARIOS = [
  {
    id: "systems-to-ecology",
    label: "Systems → Forest Ecology → Baking",
    description: "Watch a paragraph morph sentence-by-sentence from distributed Raft consensus into fungal forest networks and finally into sourdough fermentation.",
    steps: [
      {
        label: "Step 1 · Pure Raft",
        text: "A distributed storage cluster coordinates leader election through Raft consensus, appending replicated log entries across five quorum nodes to survive sudden network partitions.",
      },
      {
        label: "Step 2 · Bio Metaphor",
        text: "A distributed cluster coordinates resource routing across resilient nodes, exchanging chemical-like heartbeat signals across underground links to survive sudden regional outages.",
      },
      {
        label: "Step 3 · Mycorrhizal Shift",
        text: "Underground mycorrhizal fungal networks route phosphorus and carbon across connected tree roots in a forest canopy, helping neighboring saplings survive seasonal drought.",
      },
      {
        label: "Step 4 · Living Cultures",
        text: "Living microbial colonies of wild fungi and lactobacilli metabolize complex plant starches slowly in damp, cool environments, releasing aromatic organic acids and carbon dioxide.",
      },
      {
        label: "Step 5 · Pure Sourdough",
        text: "Artisan sourdough bakers feed wild-yeast starters with stone-milled rye and wheat flour, folding high-hydration dough before baking crisp blistered boules in a steam-filled hearth oven.",
      },
    ],
  },
  {
    id: "orbital-to-law",
    label: "Orbital Mechanics → Space Law",
    description: "Trace semantic drift from thruster delta-v equations into international orbital treaties and appellate jurisdiction.",
    steps: [
      {
        label: "Step 1 · Orbital Burn",
        text: "Mission controllers compute a two-impulse Hohmann transfer burn to raise the satellite from parking orbit into a sun-synchronous altitude while monitoring reaction-wheel momentum.",
      },
      {
        label: "Step 2 · Debris Risk",
        text: "Operators track orbital conjunction alerts and execute collision-avoidance maneuvers in crowded low-Earth shells while coordinating ephemeris telemetry across international tracking stations.",
      },
      {
        label: "Step 3 · Licensing",
        text: "National telecommunications regulators mandate five-year post-mission deorbit compliance plans before granting commercial constellation operators orbital spectrum licenses.",
      },
      {
        label: "Step 4 · Treaty Law",
        text: "Under the Outer Space Treaty and international liability conventions, launching states bear continuing legal responsibility and appellate accountability for statutory violations in orbit.",
      },
    ],
  },
  {
    id: "dsp-to-systems",
    label: "Audio DSP → Real-Time Systems",
    description: "See Granite R2 bridge analog-modeled synthesizer DSP and low-latency lock-free ring buffers.",
    steps: [
      {
        label: "Step 1 · Analog Synth",
        text: "A polyphonic synthesizer blends detuned sawtooth oscillators through a self-oscillating resonant low-pass filter and lush stereo plate reverb to sculpt warm harmonic pads.",
      },
      {
        label: "Step 2 · AudioWorklet",
        text: "Inside a browser AudioWorklet processor, biquad filter coefficients and short-time Fourier transforms compute 128-sample blocks every 2.6 milliseconds without audio glitches.",
      },
      {
        label: "Step 3 · Lock-Free Queue",
        text: "Real-time audio threads avoid garbage collection stalls by passing fixed-size SharedArrayBuffer frames through a single-producer lock-free ring buffer with atomic memory fences.",
      },
      {
        label: "Step 4 · Distributed RPC",
        text: "High-throughput distributed message brokers replicate partitioned append-only logs across quorum servers using zero-copy ring buffers and deterministic consensus commits.",
      },
    ],
  },
];
