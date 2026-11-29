// Pure, DOM-free math, E5 prefix protocol helpers, telemetry, presets, clustering,
// RFC 4180 CSV / JSON / MD upload parsing, OWASP formula-safe exports, and Stage 2
// parity helpers for intfloat/e5-large-v2 (Xenova/e5-large-v2).

export const SLUG = "e5-large-v2";
export const UPSTREAM_MODEL = "intfloat/e5-large-v2";
export const LOADED_MODEL = "Xenova/e5-large-v2";
export const ONNX_FILE = "onnx/model_quantized.onnx";
export const TASK = "sentence-similarity";
export const PIPELINE_TASK = "feature-extraction";
export const LICENSE = "mit";
export const LICENSE_SPDX = "MIT";
export const ARCHITECTURE = "BertModel (24 layers, 16 heads, 1024-d, uncased WordPiece)";
export const NUM_LAYERS = 24;
export const NUM_HEADS = 16;
export const HIDDEN_SIZE = 1024;
export const INTERMEDIATE_SIZE = 4096;
export const EMBEDDING_DIM = 1024;
export const VOCAB_SIZE = 30522;
export const CLS_TOKEN_ID = 101;
export const SEP_TOKEN_ID = 102;
export const MAX_POSITION_EMBEDDINGS = 512;
export const E5_SEQ_LIMIT = 512;
export const PARAM_COUNT_M = 335.1;
export const POOLING = "mean";
export const NORMALIZE = true;
export const WASM_DTYPE = "q8";
export const ONNX_BYTES = 336_983_104;
export const TOKENIZER_BYTES = 711_396;
export const CONFIG_BYTES = 913; // config.json (599 B) + tokenizer_config.json (314 B)
export const TOTAL_DOWNLOAD_BYTES = 337_695_413;
export const WASM_SIZE_MB = 337.70;
export const ONNX_SIZE_MB = 336.98;

// Stage 2 Cross-Encoder partner for multi-model/ (reuses ../ms-marco-minilm-l12/worker.js).
export const STAGE2_UPSTREAM = "cross-encoder/ms-marco-MiniLM-L-12-v2";
export const STAGE2_MODEL = "Xenova/ms-marco-MiniLM-L-12-v2";
export const STAGE2_DTYPE = "q8";
export const STAGE2_SIZE_MB = 34.20;
export const COMBINED_PIPELINE_MB = 371.90;

// ── E5 Asymmetric Prefix Protocol ─────────────────────────────────────────────

export const E5_PREFIXES = {
  query: "query: ",
  passage: "passage: ",
  none: "",
};

/**
 * Format an input string according to the E5 prefix protocol:
 * - "query":   "query: <text>" (asymmetric search queries & symmetric similarity)
 * - "passage": "passage: <text>" (asymmetric corpus/document passages)
 * - "none":    raw text without prefix (for ablation / sensitivity testing)
 */
export function formatE5Input(text, role = "query") {
  const raw = String(text ?? "").trim();
  if (role === "none") return raw;
  const prefix = role === "passage" ? E5_PREFIXES.passage : E5_PREFIXES.query;
  if (!raw) return prefix.trimEnd();
  if (raw.toLowerCase().startsWith(prefix)) return raw;
  return `${prefix}${raw}`;
}

/** Strip any leading E5 "query:" or "passage:" prefix from text. */
export function stripE5Prefix(text) {
  return String(text ?? "").replace(/^\s*(?:query|passage):\s*/i, "").trim();
}

// ── Vector & Similarity Math ──────────────────────────────────────────────────

/** Count non-finite values (NaN / ±Infinity) across arrays or typed arrays. */
export function countNonFinite(...arrays) {
  let bad = 0;
  for (const arr of arrays) {
    if (!arr) continue;
    for (const v of arr) {
      if (Array.isArray(v) || ArrayBuffer.isView(v)) {
        bad += countNonFinite(v);
      } else if (!Number.isFinite(Number(v))) {
        bad += 1;
      }
    }
  }
  return bad;
}

export function l2Norm(vec) {
  let sum = 0;
  for (let i = 0; i < (vec?.length || 0); i++) {
    const v = Number(vec[i]);
    if (Number.isFinite(v)) sum += v * v;
  }
  return Math.sqrt(sum);
}

export function l2Normalize(vec) {
  const arr = Array.from(vec || [], (v) => (Number.isFinite(Number(v)) ? Number(v) : 0));
  const norm = l2Norm(arr);
  const vector = new Float64Array(arr.length);
  if (norm > 0) {
    for (let i = 0; i < arr.length; i++) vector[i] = arr[i] / norm;
  }
  return { vector, norm };
}

export function dot(a, b) {
  const n = Math.min(a?.length || 0, b?.length || 0);
  let sum = 0;
  for (let i = 0; i < n; i++) {
    const va = Number(a[i]);
    const vb = Number(b[i]);
    if (Number.isFinite(va) && Number.isFinite(vb)) sum += va * vb;
  }
  return sum;
}

export function cosineSimilarity(a, b) {
  const na = l2Norm(a);
  const nb = l2Norm(b);
  if (na <= 0 || nb <= 0) return 0;
  const raw = dot(a, b) / (na * nb);
  return Math.max(-1, Math.min(1, raw));
}

/** Symmetric N×N cosine similarity matrix with 1.0 diagonal. */
export function cosineSimilarityMatrix(vectors) {
  const n = vectors?.length || 0;
  const mat = Array.from({ length: n }, () => new Array(n).fill(0));
  for (let i = 0; i < n; i++) {
    mat[i][i] = l2Norm(vectors[i]) > 0 ? 1 : 0;
    for (let j = i + 1; j < n; j++) {
      const sim = cosineSimilarity(vectors[i], vectors[j]);
      mat[i][j] = sim;
      mat[j][i] = sim;
    }
  }
  return mat;
}

/** Verify cosine ≡ dot product for L2-normalised vectors. */
export function verifyCosineDotEquivalence(a, b) {
  const cos = cosineSimilarity(a, b);
  const d = dot(a, b);
  const normA = l2Norm(a);
  const normB = l2Norm(b);
  const absDiff = Math.abs(cos - d);
  return {
    cos,
    dot: d,
    normA,
    normB,
    absDiff,
    equivalent: absDiff < 1e-4 && Math.abs(normA - 1) < 1e-3 && Math.abs(normB - 1) < 1e-3,
  };
}

/** Summary L2 norm diagnostics across a batch of 1024-d vectors. */
export function normDiagnostics(embeddings) {
  const norms = (embeddings || []).map((v) => l2Norm(v));
  if (!norms.length) {
    return { norms, min: 0, max: 0, mean: 0, maxDeviation: 0, nanCount: 0, unit: false };
  }
  const min = Math.min(...norms);
  const max = Math.max(...norms);
  const mean = norms.reduce((s, v) => s + v, 0) / norms.length;
  const maxDeviation = Math.max(...norms.map((n) => Math.abs(n - 1)));
  const nanCount = countNonFinite(...embeddings);
  return {
    norms,
    min,
    max,
    mean,
    maxDeviation,
    nanCount,
    unit: maxDeviation < 1e-3 && nanCount === 0,
  };
}

/** Rank candidate items against a query vector by cosine similarity descending. */
export function rankAgainstQuery(queryVec, docVecs, items = null) {
  const rows = (docVecs || []).map((vec, index) => ({
    index,
    score: cosineSimilarity(queryVec, vec),
    dot: dot(queryVec, vec),
    item: items ? items[index] : null,
  }));
  rows.sort((a, b) => (b.score - a.score) || (a.index - b.index));
  return rows.map((row, idx) => ({ ...row, rank: idx + 1 }));
}

// ── Deterministic 2-D PCA Projection ──────────────────────────────────────────

function powerIteration(G, n, deflate = []) {
  let v = Array.from({ length: n }, (_, i) => Math.sin(i + 1) + 1);
  let lambda = 0;
  const orthogonalize = (w) => {
    for (const prev of deflate) {
      const proj = dot(prev.vec, w);
      for (let i = 0; i < n; i++) w[i] -= proj * prev.vec[i];
    }
    return w;
  };
  v = orthogonalize(v);
  const initNorm = l2Norm(v) || 1;
  v = v.map((x) => x / initNorm);
  for (let it = 0; it < 500; it++) {
    const w = new Array(n).fill(0);
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) w[i] += G[i][j] * v[j];
    }
    orthogonalize(w);
    const norm = l2Norm(w);
    if (norm < 1e-12) return { vec: v, val: 0 };
    const next = w.map((x) => x / norm);
    let delta = 0;
    for (let i = 0; i < n; i++) delta = Math.max(delta, Math.abs(next[i] - v[i]));
    lambda = norm;
    v = next;
    if (delta < 1e-12) break;
  }
  let maxIdx = 0;
  for (let i = 1; i < n; i++) if (Math.abs(v[i]) > Math.abs(v[maxIdx])) maxIdx = i;
  if (v[maxIdx] < 0) v = v.map((x) => -x);
  return { vec: v, val: lambda };
}

export function fitPca2D(embeddings) {
  const n = embeddings?.length || 0;
  if (n === 0) {
    return { points: [], mean: [], components: [], explained: 0, explainedRatios: [0, 0] };
  }
  const d = embeddings[0].length;
  const mean = new Array(d).fill(0);
  for (const v of embeddings) {
    for (let j = 0; j < d; j++) mean[j] += (Number(v[j]) || 0) / n;
  }
  const X = embeddings.map((v) => Array.from(v, (x, j) => (Number(x) || 0) - mean[j]));
  if (n === 1) {
    return {
      points: [{ x: 0, y: 0 }],
      mean,
      components: [],
      explained: 1,
      explainedRatios: [1, 0],
    };
  }
  const G = X.map((a) => X.map((b) => dot(a, b)));
  let total = 0;
  for (let i = 0; i < n; i++) total += G[i][i];
  const e1 = powerIteration(G, n);
  const e2 = powerIteration(G, n, [e1]);
  const components = [e1, e2].map(({ vec, val }) => {
    const comp = new Array(d).fill(0);
    if (val > 1e-12) {
      for (let i = 0; i < n; i++) {
        for (let j = 0; j < d; j++) comp[j] += X[i][j] * vec[i];
      }
      const norm = l2Norm(comp) || 1;
      for (let j = 0; j < d; j++) comp[j] /= norm;
    }
    return comp;
  });
  const points = X.map((row) => ({ x: dot(row, components[0]), y: dot(row, components[1]) }));
  const r1 = total > 0 ? e1.val / total : 0;
  const r2 = total > 0 ? e2.val / total : 0;
  return { points, mean, components, explained: r1 + r2, explainedRatios: [r1, r2] };
}

export function projectPca2D(vec, model) {
  if (!model?.components?.length || !vec?.length) return { x: 0, y: 0 };
  const centered = Array.from(vec, (x, j) => (Number(x) || 0) - (model.mean[j] || 0));
  return { x: dot(centered, model.components[0]), y: dot(centered, model.components[1]) };
}

// ── Token Budget & WordPiece Diagnostics ──────────────────────────────────────

/** Analyze WordPiece token counts against E5-large-v2's 512-token BERT ceiling. */
export function analyzeTokenBudget(
  tokenCounts,
  { seqLimit = E5_SEQ_LIMIT, bertLimit = MAX_POSITION_EMBEDDINGS } = {},
) {
  const counts = (tokenCounts || []).map((n) => Math.max(0, Math.floor(Number(n) || 0)));
  if (counts.length === 0) {
    return {
      count: 0,
      maxTokens: 0,
      meanTokens: 0,
      overLimitCount: 0,
      overBertLimitCount: 0,
      seqLimit,
      bertLimit,
    };
  }
  let maxTokens = 0;
  let sum = 0;
  let overLimitCount = 0;
  let overBertLimitCount = 0;
  for (const c of counts) {
    if (c > maxTokens) maxTokens = c;
    sum += c;
    if (c > seqLimit) overLimitCount += 1;
    if (c > bertLimit) overBertLimitCount += 1;
  }
  return {
    count: counts.length,
    maxTokens,
    meanTokens: +(sum / counts.length).toFixed(1),
    overLimitCount,
    overBertLimitCount,
    seqLimit,
    bertLimit,
  };
}

/** Summarize WordPiece token list: special tokens, ## subword continuations, and [UNK] count. */
export function summarizeWordPieceTokens(tokens) {
  const list = Array.isArray(tokens) ? tokens : [];
  let special = 0;
  let continuations = 0;
  let unk = 0;
  for (const tk of list) {
    const t = String(tk?.t ?? tk ?? "");
    if (t === "[CLS]" || t === "[SEP]" || t === "[PAD]") special += 1;
    if (t.startsWith("##")) continuations += 1;
    if (t === "[UNK]") unk += 1;
  }
  return {
    total: list.length,
    special,
    content: Math.max(0, list.length - special),
    continuations,
    unk,
  };
}

/** Build a controlled filler + needle document to test the 512-token BERT truncation cliff. */
export function buildTruncationProbeDoc(
  fillerBlocks = 18,
  needle =
    "CRITICAL RESOLUTION: Reset the primary hardware security key by holding the brass contact for eight seconds until the amber LED flashes twice.",
) {
  const filler =
    "Routine administrative telemetry log entry confirming periodic archival storage verification across standard backup partitions without configuration changes or hardware faults.";
  const n = Math.max(0, Math.min(40, Math.floor(Number(fillerBlocks) || 0)));
  const prefix = Array.from({ length: n }, () => filler).join(" ");
  return prefix ? `${prefix} ${needle}` : needle;
}

// ── Duplicate Clustering & Deduplication (Practical) ──────────────────────────

/**
 * Connected-component duplicate clustering over an N×N cosine similarity matrix.
 * Default threshold 0.86 is calibrated for E5-large-v2's tight InfoNCE cosine band (0.70-1.00).
 */
export function clusterDuplicates(items, simMatrix, threshold = 0.86) {
  const list = Array.isArray(items) ? items : [];
  const n = list.length;
  const thresh = Math.max(0, Math.min(1, Number(threshold) || 0.86));
  const pairs = [];
  const adj = Array.from({ length: n }, () => []);

  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      const sim = Number(simMatrix?.[i]?.[j] ?? 0);
      pairs.push({
        i,
        j,
        idA: list[i]?.id ?? `DOC-${i + 1}`,
        idB: list[j]?.id ?? `DOC-${j + 1}`,
        titleA: list[i]?.title ?? `Item ${i + 1}`,
        titleB: list[j]?.title ?? `Item ${j + 1}`,
        textA: list[i]?.text ?? "",
        textB: list[j]?.text ?? "",
        similarity: sim,
        isDuplicate: sim >= thresh,
      });
      if (sim >= thresh) {
        adj[i].push(j);
        adj[j].push(i);
      }
    }
  }
  pairs.sort((a, b) => (b.similarity - a.similarity) || (a.i - b.i) || (a.j - b.j));

  const visited = new Uint8Array(n);
  const clusters = [];
  let singletonCount = 0;

  for (let i = 0; i < n; i++) {
    if (visited[i]) continue;
    const queue = [i];
    visited[i] = 1;
    const members = [];
    while (queue.length) {
      const cur = queue.shift();
      members.push(cur);
      for (const nxt of adj[cur]) {
        if (!visited[nxt]) {
          visited[nxt] = 1;
          queue.push(nxt);
        }
      }
    }
    members.sort((a, b) => a - b);
    if (members.length >= 2) {
      let minIntraSim = 1;
      let sumIntraSim = 0;
      let intraCount = 0;
      for (let a = 0; a < members.length; a++) {
        for (let b = a + 1; b < members.length; b++) {
          const s = Number(simMatrix?.[members[a]]?.[members[b]] ?? 0);
          if (s < minIntraSim) minIntraSim = s;
          sumIntraSim += s;
          intraCount += 1;
        }
      }
      clusters.push({
        clusterId: `CL-${clusters.length + 1}`,
        canonicalIndex: members[0],
        canonicalId: list[members[0]]?.id ?? `DOC-${members[0] + 1}`,
        canonicalTitle: list[members[0]]?.title ?? `Item ${members[0] + 1}`,
        memberIndices: members,
        members: members.map((idx) => ({
          index: idx,
          id: list[idx]?.id ?? `DOC-${idx + 1}`,
          title: list[idx]?.title ?? `Item ${idx + 1}`,
          text: list[idx]?.text ?? "",
          simToCanonical: idx === members[0] ? 1 : Number(simMatrix?.[members[0]]?.[idx] ?? 0),
        })),
        meanIntraSim: intraCount > 0 ? sumIntraSim / intraCount : 1,
        minIntraSim,
      });
    } else {
      singletonCount += 1;
    }
  }

  clusters.sort((a, b) =>
    (b.members.length - a.members.length) || (b.meanIntraSim - a.meanIntraSim)
  );
  const duplicatePairs = pairs.filter((p) => p.isDuplicate);
  const uniqueAfterDedup = clusters.length + singletonCount;
  return {
    threshold: thresh,
    totalItems: n,
    pairCount: pairs.length,
    duplicatePairCount: duplicatePairs.length,
    clusterCount: clusters.length,
    singletonCount,
    uniqueAfterDedup,
    reductionCount: Math.max(0, n - uniqueAfterDedup),
    maxSimilarity: pairs[0]?.similarity ?? 0,
    clusters,
    pairs,
    duplicatePairs,
  };
}

// ── Upload Parsing (RFC 4180 CSV, JSON, Markdown, Plain Text) ─────────────────

export function parseRfc4180Csv(text) {
  const src = String(text ?? "").replace(/^\uFEFF/, "");
  if (!src.trim()) return [];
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

function normalizeUploadedRecord(rec, idx) {
  if (typeof rec === "string") {
    const t = rec.trim();
    return t ? { id: `UP-${idx + 1}`, title: `Line ${idx + 1}`, text: t } : null;
  }
  if (!rec || typeof rec !== "object") return null;
  const text = String(
    rec.text ?? rec.passage ?? rec.question ?? rec.body ?? rec.content ?? rec.sentence ?? "",
  ).trim();
  if (!text) return null;
  const id = String(rec.id ?? `UP-${idx + 1}`).trim() || `UP-${idx + 1}`;
  const title = String(rec.title ?? rec.category ?? rec.topic ?? id).trim() || id;
  return { id, title, text };
}

export function parseUploadedItems(rawText, filename = "upload.txt") {
  const text = String(rawText ?? "").replace(/^\uFEFF/, "").trim();
  if (!text) return [];
  const ext = filename.includes(".") ? filename.split(".").pop().toLowerCase() : "txt";

  if (ext === "json" || text.startsWith("[") || text.startsWith("{")) {
    try {
      const parsed = JSON.parse(text);
      const list = Array.isArray(parsed)
        ? parsed
        : Array.isArray(parsed?.items)
        ? parsed.items
        : Array.isArray(parsed?.passages)
        ? parsed.passages
        : Array.isArray(parsed?.rows)
        ? parsed.rows
        : [];
      const items = list.map((rec, i) => normalizeUploadedRecord(rec, i)).filter(Boolean);
      if (items.length) return items;
    } catch {
      // Fall through to plain line parsing when JSON is invalid.
    }
  }

  if (ext === "csv") {
    const rows = parseRfc4180Csv(text);
    if (!rows.length) return [];
    const header = rows[0].map((c) => c.trim().toLowerCase());
    const textIdx = header.findIndex((h) =>
      ["text", "passage", "question", "sentence", "body", "content", "description"].includes(h)
    );
    const titleIdx = header.findIndex((h) => ["title", "category", "topic", "subject"].includes(h));
    const idIdx = header.findIndex((h) => ["id", "key", "code"].includes(h));
    const hasHeader = textIdx >= 0 || titleIdx >= 0 || idIdx >= 0;
    const dataRows = hasHeader ? rows.slice(1) : rows;
    const out = [];
    for (let i = 0; i < dataRows.length; i++) {
      const cols = dataRows[i];
      const chosenText = (
        textIdx >= 0
          ? cols[textIdx]
          : cols.reduce((best, cur) => (cur.trim().length > best.trim().length ? cur : best), "")
      )?.trim();
      if (!chosenText) continue;
      const id = (idIdx >= 0 ? cols[idIdx]?.trim() : "") || `CSV-${out.length + 1}`;
      const title = (titleIdx >= 0 ? cols[titleIdx]?.trim() : "") || id;
      out.push({ id, title, text: chosenText });
    }
    return out;
  }

  if (ext === "md" || ext === "markdown") {
    const blocks = text.split(/\n{2,}/);
    const out = [];
    for (const block of blocks) {
      const lines = block.split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
      if (!lines.length) continue;
      const heading = lines[0].startsWith("#") ? lines[0].replace(/^#+\s*/, "").trim() : "";
      const bodyLines = heading ? lines.slice(1) : lines;
      const body = bodyLines.join(" ").replace(/^[-*]\s+/, "").trim() || heading;
      if (!body) continue;
      out.push({
        id: `MD-${out.length + 1}`,
        title: heading || `Section ${out.length + 1}`,
        text: body,
      });
    }
    if (out.length) return out;
  }

  return text
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter((l) => l.length > 0 && !l.startsWith("#"))
    .map((line, idx) => ({ id: `TXT-${idx + 1}`, title: `Line ${idx + 1}`, text: line }));
}

// ── OWASP Formula-Safe Exports ────────────────────────────────────────────────

export function escapeCsvCell(value) {
  let s = String(value ?? "");
  if (/^[\t\r ]*[=+\-@]/.test(s) || /^[\t\r]/.test(s)) {
    s = `'${s}`;
  }
  return `"${s.replace(/"/g, '""')}"`;
}

export function escapeMdCell(value) {
  let s = String(value ?? "").replace(/\r?\n/g, " ");
  if (/^[\t\r ]*[=+\-@]/.test(s)) {
    s = `'${s}`;
  }
  return s.replace(/\|/g, "\\|");
}

export function formatExportCsv(rows, columns) {
  const cols = Array.isArray(columns) && columns.length
    ? columns
    : rows.length
    ? Object.keys(rows[0])
    : [];
  const header = cols.map(escapeCsvCell).join(",");
  const body = rows.map((row) => cols.map((c) => escapeCsvCell(row?.[c] ?? "")).join(","));
  return `${[header, ...body].join("\n")}\n`;
}

export function formatExportJson(payload) {
  return `${JSON.stringify(payload, null, 2)}\n`;
}

export function formatExportMarkdown({ title, summaryLines = [], columns = [], rows = [] }) {
  const lines = [`# ${title}`, ""];
  for (const s of summaryLines) lines.push(`- ${s}`);
  if (summaryLines.length) lines.push("");
  if (columns.length) {
    lines.push(`| ${columns.map(escapeMdCell).join(" | ")} |`);
    lines.push(`| ${columns.map(() => "---").join(" | ")} |`);
    for (const r of rows) {
      lines.push(`| ${columns.map((c) => escapeMdCell(r?.[c] ?? "")).join(" | ")} |`);
    }
    lines.push("");
  }
  return lines.join("\n");
}

// ── Curated Presets ───────────────────────────────────────────────────────────

export const OVERVIEW_PRESETS = [
  {
    id: "cloud-auth",
    label: "Cloud auth & SSO (Asymmetric)",
    mode: "asymmetric",
    query:
      "How do I rotate compromised SAML signing certificates without locking out active users?",
    sentences: [
      "Upload the secondary X.509 certificate in the identity provider console before retiring the expiring primary key so active SAML assertions continue validating during the overlap window.",
      "Users locked out after five failed MFA attempts can recover access using one-time backup codes issued during enrollment.",
      "Configure TLS 1.3 cipher suites on edge load balancers to reduce handshake latency for mobile web clients.",
      "Export audit logs to immutable cloud object storage with a seven-year retention lock for SOC 2 compliance.",
      "Dual-certificate rollover lets enterprise tenants stage a new SAML signing key ahead of scheduled rotation without dropping single sign-on sessions.",
      "PostgreSQL read replicas offload analytical reporting queries from the primary transactional database cluster.",
    ],
  },
  {
    id: "e5-retrieval",
    label: "E5 temperature & contrastive retrieval",
    mode: "asymmetric",
    query: "Why do E5 cosine similarities cluster between 0.70 and 1.00?",
    sentences: [
      "E5 models train with a low InfoNCE temperature of 0.01 over in-batch negatives, compressing typical cosine scores into the 0.70 to 1.00 band where relative rank order matters more than absolute thresholds.",
      "Always prepend 'query: ' to search queries and 'passage: ' to candidate documents during asymmetric retrieval so the 24-layer encoder activates the right role embedding.",
      "For symmetric tasks such as paraphrase clustering or linear probing classification, the E5 model card recommends using 'query: ' on every text.",
      "Quantizing the 335M-parameter BertModel weights to 8-bit integers reduces the WASM ONNX payload from 1.34 GB fp32 down to 337 MB q8.",
      "Sourdough starter hydration levels control crumb openness and fermentation speed during overnight cold proofing.",
    ],
  },
  {
    id: "billing-policy",
    label: "Billing & refund policy",
    mode: "asymmetric",
    query: "Can an annual SaaS plan be refunded if cancelled within two weeks?",
    sentences: [
      "Annual workspace subscriptions cancelled within 14 calendar days of initial checkout qualify for a full refund back to the original card.",
      "Monthly seats remain active until the end of the current billing cycle and are prorated only when upgrading tiers.",
      "EU VAT exemptions require entering a valid tax registration number before invoice finalization.",
      "Chargeback disputes freeze outbound API webhooks until finance reconciles the settled transaction.",
      "Full money-back refunds apply to yearly plans terminated inside the first 14 days after purchase.",
      "Enable hardware security keys to protect organization billing administrator accounts.",
    ],
  },
  {
    id: "symmetric-cluster",
    label: "Symmetric paraphrase cluster (query:)",
    mode: "symmetric",
    query: "How can I free disk space used by cached browser models?",
    sentences: [
      "How do I delete downloaded ONNX model weights from browser Cache Storage?",
      "Ways to reclaim local storage occupied by offline AI models in Chrome.",
      "How to enable WebGPU shader caching for faster transformer startup?",
      "Steps to clear cached Hugging Face files in the web app settings.",
      "Best practices for streaming large JSON exports without blocking the UI thread.",
      "How do I adjust microphone gain in Web Audio API worklets?",
    ],
  },
];

export const PREFIX_ABLATION_PRESETS = [
  {
    id: "prefix-qa-auth",
    label: "Retrieval: SSO certificate rollover",
    query: "how to rotate SAML signing key without downtime",
    positive:
      "Add the new X.509 signing certificate alongside the current key in your SAML metadata, wait for service providers to refresh metadata, then remove the old certificate.",
    distractor:
      "SAML 2.0 XML assertions contain a NameID element and cryptographic signature issued by the enterprise identity provider.",
  },
  {
    id: "prefix-qa-db",
    label: "Retrieval: Postgres connection spikes",
    query: "how to prevent PostgreSQL max_connections exhaustion under serverless traffic",
    positive:
      "Place PgBouncer in transaction pooling mode in front of PostgreSQL so thousands of short-lived serverless functions multiplex onto a bounded pool of backend connections.",
    distractor:
      "PostgreSQL stores table rows in 8 KB heap pages managed by shared_buffers and write-ahead log checkpoints.",
  },
  {
    id: "prefix-qa-bio",
    label: "Retrieval: Vitamin D absorption",
    query: "what improves oral vitamin D3 absorption",
    positive:
      "Because vitamin D3 is fat-soluble, taking supplements alongside a meal containing dietary fats significantly increases intestinal micelle formation and serum absorption.",
    distractor:
      "Serum 25-hydroxyvitamin D concentration is measured in nanograms per milliliter during routine preventive blood panels.",
  },
];

export const POOLING_ABLATION_PRESETS = [
  {
    id: "pool-ml",
    label: "Semantic paraphrase vs topical distractor",
    anchor: "query: Why do client-side embeddings protect user privacy?",
    positive:
      "query: Running vector encoders locally in WebAssembly keeps sensitive documents off external servers.",
    distractor:
      "query: Cloud vector databases index billions of embeddings across distributed shards.",
  },
  {
    id: "pool-finance",
    label: "Invoice dispute vs general billing",
    anchor: "query: Our enterprise invoice includes two extra seats we already removed.",
    positive: "query: The monthly statement overbilled us for user licenses that were deactivated.",
    distractor: "query: Enterprise accounts can pay annual invoices via ACH wire transfer.",
  },
  {
    id: "pool-ops",
    label: "Memory leak vs CPU profile",
    anchor: "query: The background worker keeps growing in heap size after every inference batch.",
    positive:
      "query: ONNX tensors are not being disposed between runs, causing continuous RAM growth.",
    distractor:
      "query: Multi-threaded WebAssembly speeds up matrix multiplication across CPU cores.",
  },
];

export const PRACTICAL_PRESETS = [
  {
    id: "helpdesk-faqs",
    label: "SaaS Helpdesk FAQs (10 items)",
    threshold: 0.86,
    items: [
      {
        id: "FAQ-01",
        title: "Password Reset",
        text: "How do I reset my forgotten account password?",
      },
      {
        id: "FAQ-02",
        title: "Login Recovery",
        text: "I forgot my login password and need a recovery link.",
      },
      {
        id: "FAQ-03",
        title: "Password Change",
        text: "Steps to recover access when you cannot remember your password.",
      },
      {
        id: "FAQ-04",
        title: "Annual Refund",
        text: "Can I get a refund within 14 days on an annual subscription?",
      },
      {
        id: "FAQ-05",
        title: "Cancel Yearly Plan",
        text: "Are yearly plans eligible for a full refund in the first two weeks?",
      },
      {
        id: "FAQ-06",
        title: "SSO Metadata",
        text: "Where do I download our SAML 2.0 XML metadata for Okta?",
      },
      {
        id: "FAQ-07",
        title: "Okta SAML Setup",
        text: "How to export the SAML XML metadata file to configure Okta SSO.",
      },
      {
        id: "FAQ-08",
        title: "API Rate Limits",
        text: "What is the per-minute request quota for REST API tokens?",
      },
      {
        id: "FAQ-09",
        title: "SOC 2 Report",
        text: "How can enterprise security teams request our latest SOC 2 Type II report?",
      },
      {
        id: "FAQ-10",
        title: "Export Audit Logs",
        text: "How do administrators export workspace audit events to CSV?",
      },
    ],
  },
  {
    id: "incident-tickets",
    label: "SRE Incident Tickets (8 items)",
    threshold: 0.86,
    items: [
      {
        id: "INC-101",
        title: "EU-West 502s",
        text: "Ingress returning HTTP 502 Bad Gateway on eu-west checkout nodes.",
      },
      {
        id: "INC-102",
        title: "Checkout Gateway",
        text: "European checkout API intermittently failing with 502 upstream errors.",
      },
      {
        id: "INC-103",
        title: "OAuth Refresh",
        text: "Mobile iOS clients logged out after silent OAuth refresh token rotation.",
      },
      {
        id: "INC-104",
        title: "Token Rotation",
        text: "iOS app signs users out whenever refresh tokens rotate in background.",
      },
      {
        id: "INC-105",
        title: "DB Replica Lag",
        text: "Read replica replication lag exceeded 45 seconds during nightly ETL.",
      },
      {
        id: "INC-106",
        title: "ETL Replica Delay",
        text: "PostgreSQL read-only replica fell 45s behind primary during batch job.",
      },
      {
        id: "INC-107",
        title: "TLS Expiry Alert",
        text: "Staging webhook domain certificate expires in 72 hours.",
      },
      {
        id: "INC-108",
        title: "Redis Evictions",
        text: "Session cache hit rate dropped after Redis hit maxmemory eviction cap.",
      },
    ],
  },
  {
    id: "kb-chunks",
    label: "Knowledge Base Chunks (8 items)",
    threshold: 0.86,
    items: [
      {
        id: "KB-1",
        title: "Cache Persistence",
        text: "Request navigator.storage.persist() so Chrome keeps cached ONNX files.",
      },
      {
        id: "KB-2",
        title: "Eviction Protection",
        text: "Calling navigator.storage.persist prevents browser eviction of model weights.",
      },
      {
        id: "KB-3",
        title: "Worker Offload",
        text: "Run Transformers.js inference inside a module Web Worker to keep INP low.",
      },
      {
        id: "KB-4",
        title: "Main Thread INP",
        text: "Move ONNX pipeline calls off the main UI thread into a dedicated worker.",
      },
      {
        id: "KB-5",
        title: "E5 Prefixes",
        text: "Prepend query: to searches and passage: to documents for E5 retrieval.",
      },
      {
        id: "KB-6",
        title: "E5 Prefix Rule",
        text: "E5 embeddings require query: and passage: prefixes on asymmetric inputs.",
      },
      {
        id: "KB-7",
        title: "OWASP CSV",
        text: "Prefix leading =, +, -, or @ characters with an apostrophe in CSV exports.",
      },
      {
        id: "KB-8",
        title: "WebGPU Fallback",
        text: "Probe navigator.gpu.requestAdapter() before selecting the WebGPU backend.",
      },
    ],
  },
];

export const WILD_STRESS_PROBES = [
  {
    id: "prefix-protocol",
    title: "1. Prefix Protocol Sensitivity",
    category: "asymmetric-prefix",
    anchor: "query: how much protein should an adult woman eat daily",
    variantA:
      "passage: For sedentary adult women ages 19 to 70, the CDC recommends roughly 46 grams of protein per day, increasing during pregnancy or endurance training.",
    variantB:
      "For sedentary adult women ages 19 to 70, the CDC recommends roughly 46 grams of protein per day, increasing during pregnancy or endurance training.",
    labelA: "passage: prefix",
    labelB: "unprefixed raw",
    expectation:
      "Comparing proper 'passage: ' vs unprefixed input exposes how E5 shifts geometry when prefixes are omitted.",
  },
  {
    id: "negation-symmetry",
    title: "2. Negation & Antonym Symmetry",
    category: "negation",
    anchor: "query: The payment gateway approves international debit cards automatically.",
    variantA: "query: International debit cards are accepted immediately at checkout.",
    variantB: "query: The payment gateway never approves international debit cards automatically.",
    labelA: "affirmative paraphrase",
    labelB: "explicit negation",
    expectation:
      "Bi-encoders map shared lexical frames closely; negation ('never') often retains high cosine.",
  },
  {
    id: "bert-512-cliff",
    title: "3. 512-Token BERT Tail Drop",
    category: "truncation-512",
    anchor: "query: How do I reset the primary hardware security key?",
    variantA: `passage: ${buildTruncationProbeDoc(1)}`,
    variantB: `passage: ${buildTruncationProbeDoc(22)}`,
    labelA: "within 512 tok",
    labelB: "beyond 512 tok",
    expectation:
      "Beyond 512 WordPiece tokens, BERT positional embeddings truncate the tail needle sentence outright.",
  },
  {
    id: "uncased-folding",
    title: "4. Uncased WordPiece Entity Fold",
    category: "casing",
    anchor: "query: Did WHO publish new guidance on seasonal influenza?",
    variantA: "query: Did who publish new guidance on seasonal influenza?",
    variantB: "query: Did NASA publish new telemetry on solar flares?",
    labelA: "lowercased 'who'",
    labelB: "distinct entity",
    expectation:
      "e5-large-v2 uses bert-base-uncased WordPiece (do_lower_case: true), folding WHO and who identically.",
  },
  {
    id: "numeric-blindness",
    title: "5. Numeric Magnitude Blindness",
    category: "numerics",
    anchor: "query: The enterprise SLA penalty threshold is $500,000 per outage.",
    variantA: "query: The enterprise SLA penalty threshold is $500k per outage.",
    variantB: "query: The enterprise SLA penalty threshold is $50 per outage.",
    labelA: "$500k equivalent",
    labelB: "$50 (10,000× smaller)",
    expectation:
      "1024-d dense embeddings compress numeric magnitudes inside identical boilerplate syntax.",
  },
  {
    id: "zero-keyword",
    title: "6. Zero-Keyword Synonym Transfer",
    category: "paraphrase",
    anchor: "query: Canine arthritis reduces mobility during winter mornings.",
    variantA:
      "query: Elderly dogs often struggle with stiff joints when waking up in cold weather.",
    variantB: "query: Winter storms disrupted regional passenger rail schedules.",
    labelA: "zero-overlap synonym",
    labelB: "lexical 'winter' trap",
    expectation:
      "24-layer E5-large-v2 separates semantic meaning ('canine/elderly dogs') from surface word 'winter'.",
  },
];

export function evaluateStressProbe(probe, vectors, tokenCounts = []) {
  const [vAnchor, vA, vB] = vectors || [];
  const cosA = cosineSimilarity(vAnchor, vA);
  const cosB = cosineSimilarity(vAnchor, vB);
  const delta = cosB - cosA;
  const tokA = Number(tokenCounts?.[1] ?? 0);
  const tokB = Number(tokenCounts?.[2] ?? 0);
  const nanCount = countNonFinite(vAnchor, vA, vB);

  let finding = "";
  if (probe.id === "uncased-folding") {
    finding = `WHO vs who cos=${cosA.toFixed(4)} (${
      Math.abs(1 - cosA) < 0.01 ? "folded identically" : "diverged"
    })`;
  } else if (probe.id === "bert-512-cliff") {
    finding = `Within 512 (${tokA} tok) ${cosA.toFixed(4)} vs truncated (${tokB} tok) ${
      cosB.toFixed(4)
    }`;
  } else if (probe.id === "prefix-protocol") {
    finding = `passage: ${cosA.toFixed(4)} vs raw ${cosB.toFixed(4)} (Δ ${delta >= 0 ? "+" : ""}${
      delta.toFixed(4)
    })`;
  } else {
    finding = `${probe.labelA} ${cosA.toFixed(4)} vs ${probe.labelB} ${cosB.toFixed(4)} (Δ ${
      delta >= 0 ? "+" : ""
    }${delta.toFixed(4)})`;
  }

  return {
    id: probe.id,
    title: probe.title,
    category: probe.category,
    cosA,
    cosB,
    delta,
    tokA,
    tokB,
    nanCount,
    finding,
  };
}

export const MULTIMODEL_PRESETS = [
  {
    id: "mm-keyword-trap",
    label: "Authentication bypass vs keyword trap",
    query: "Why does SAML certificate mismatch break SSO login even when the user exists?",
    passages: [
      {
        id: "P1",
        title: "Stale IdP X.509 Cert",
        relevant: true,
        text:
          "When an identity provider rotates its X.509 signing key before the service provider updates trust metadata, SAML assertion signature verification fails and rejects valid users.",
      },
      {
        id: "P2",
        title: "SSO Keyword FAQ",
        relevant: false,
        text:
          "Single sign-on (SSO) login pages display your company logo and let users click Continue with Okta or Google Workspace to exist in multiple apps.",
      },
      {
        id: "P3",
        title: "Clock Skew Mismatch",
        relevant: true,
        text:
          "Even with a matching certificate, clock skew exceeding NotBefore/NotOnOrAfter tolerances causes SAML token validation errors for existing accounts.",
      },
      {
        id: "P4",
        title: "JIT User Provisioning",
        relevant: false,
        text:
          "Just-in-time provisioning creates new user profiles automatically on first SAML login when the account does not already exist in the directory.",
      },
      {
        id: "P5",
        title: "SCIM Group Sync",
        relevant: false,
        text:
          "SCIM directory sync updates user group memberships every fifteen minutes independently of SAML login assertions.",
      },
      {
        id: "P6",
        title: "Passwordless Magic Link",
        relevant: false,
        text:
          "Email magic links authenticate users without passwords when SSO is not enabled for a workspace.",
      },
      {
        id: "P7",
        title: "TLS Client Certs",
        relevant: false,
        text:
          "Mutual TLS verifies client device certificates at the reverse proxy layer before forwarding HTTP traffic.",
      },
      {
        id: "P8",
        title: "Audit Log Retention",
        relevant: false,
        text:
          "Security administrators can export SAML login timestamps from the workspace audit stream.",
      },
    ],
  },
  {
    id: "mm-negation-policy",
    label: "Negated refund exception",
    query: "Which plans are NOT eligible for a prorated refund after 30 days?",
    passages: [
      {
        id: "P1",
        title: "Monthly Non-Refundable",
        relevant: true,
        text:
          "Monthly starter subscriptions are non-refundable once the billing cycle starts, and accounts cancelled after day 30 receive zero prorated credit.",
      },
      {
        id: "P2",
        title: "Annual Prorated Eligible",
        relevant: false,
        text:
          "Enterprise annual contracts ARE eligible for a prorated refund of unused months if cancelled within the 30-day review period.",
      },
      {
        id: "P3",
        title: "Add-on Seat Credit",
        relevant: false,
        text:
          "Adding extra editor seats mid-month generates a prorated charge on your next billing statement.",
      },
      {
        id: "P4",
        title: "Usage Overage Exclusion",
        relevant: true,
        text:
          "Metred API overage bundles and dedicated GPU hours are explicitly excluded from refunds and never prorated after 30 days.",
      },
      {
        id: "P5",
        title: "Free Trial Window",
        relevant: false,
        text:
          "New workspaces include a 14-day free trial with no credit card required before selecting a plan.",
      },
      {
        id: "P6",
        title: "Invoice Payment Terms",
        relevant: false,
        text:
          "Net-30 wire transfer invoices are available for organizations spending over $10,000 annually.",
      },
      {
        id: "P7",
        title: "VAT Tax Receipt",
        relevant: false,
        text:
          "Download PDF tax receipts with company VAT numbers directly from the billing portal.",
      },
      {
        id: "P8",
        title: "Seat Downgrade Timing",
        relevant: false,
        text:
          "Removed seats take effect at the next renewal date without interrupting current collaborators.",
      },
    ],
  },
  {
    id: "mm-wasm-threads",
    label: "SharedArrayBuffer COOP/COEP gating",
    query: "Why do threaded WebAssembly ONNX workers fail without COOP and COEP headers?",
    passages: [
      {
        id: "P1",
        title: "Cross-Origin Isolation",
        relevant: true,
        text:
          "Browsers restrict SharedArrayBuffer to crossOriginIsolated contexts, which require serving Cross-Origin-Opener-Policy: same-origin and Cross-Origin-Embedder-Policy: require-corp.",
      },
      {
        id: "P2",
        title: "ONNX WASM Overview",
        relevant: false,
        text:
          "ONNX Runtime Web executes quantized Transformer graphs in WebAssembly inside modern browsers.",
      },
      {
        id: "P3",
        title: "Single-Thread Fallback",
        relevant: true,
        text:
          "Without COOP and COEP headers, crossOriginIsolated is false so ONNX Runtime Web falls back to single-threaded WASM execution.",
      },
      {
        id: "P4",
        title: "Service Worker Cache",
        relevant: false,
        text:
          "A service worker can cache WASM binaries and JavaScript modules for offline startup.",
      },
      {
        id: "P5",
        title: "WebGPU Compute Shaders",
        relevant: false,
        text:
          "WebGPU dispatches matrix multiplication kernels on the local GPU without using WASM threads.",
      },
      {
        id: "P6",
        title: "OPFS Storage Quota",
        relevant: false,
        text: "Origin Private File System stores large downloaded weights across page reloads.",
      },
      {
        id: "P7",
        title: "Worker Message Queue",
        relevant: false,
        text: "A FIFO queue ensures Web Worker inference requests execute one at a time.",
      },
      {
        id: "P8",
        title: "SIMD Acceleration",
        relevant: false,
        text: "WebAssembly 128-bit SIMD instructions vectorize quantized int8 dot products.",
      },
    ],
  },
];

// ── Stage 1 -> Stage 2 Rank-Shift & Spearman Audit ────────────────────────────

function rankVector(values) {
  const indexed = values.map((v, idx) => ({ v, idx })).sort((a, b) => a.v - b.v);
  const ranks = new Array(values.length);
  let i = 0;
  while (i < indexed.length) {
    let j = i;
    while (j + 1 < indexed.length && indexed[j + 1].v === indexed[i].v) j++;
    const avg = (i + j) / 2 + 1;
    for (let k = i; k <= j; k++) ranks[indexed[k].idx] = avg;
    i = j + 1;
  }
  return ranks;
}

export function computeRankShifts(stage1Shortlist, stage2Sorted) {
  const s1Map = new Map();
  stage1Shortlist.forEach((c, idx) => {
    s1Map.set(idx, {
      stage1Rank: idx + 1,
      stage1Score: c.score,
      item: c.item,
    });
  });

  const rows = stage2Sorted.map((r, s2Idx) => {
    const s1 = s1Map.get(r.idx);
    const stage1Rank = s1?.stage1Rank ?? s2Idx + 1;
    const stage2Rank = s2Idx + 1;
    return {
      idx: r.idx,
      id: s1?.item?.id ?? `P${r.idx + 1}`,
      title: s1?.item?.title ?? `Passage ${r.idx + 1}`,
      text: s1?.item?.text ?? "",
      relevant: Boolean(s1?.item?.relevant),
      stage1Rank,
      stage1Score: s1?.stage1Score ?? 0,
      stage2Rank,
      stage2Logit: r.logit,
      stage2Prob: r.prob,
      lexical: r.lexical ?? 0,
      rankDelta: stage1Rank - stage2Rank,
    };
  });

  const n = rows.length;
  let spearman = 1;
  if (n >= 2) {
    const x = rankVector(rows.map((r) => r.stage1Rank));
    const y = rankVector(rows.map((r) => r.stage2Rank));
    const mx = x.reduce((a, b) => a + b, 0) / n;
    const my = y.reduce((a, b) => a + b, 0) / n;
    let num = 0;
    let dx = 0;
    let dy = 0;
    for (let i = 0; i < n; i++) {
      const ax = x[i] - mx;
      const by = y[i] - my;
      num += ax * by;
      dx += ax * ax;
      dy += by * by;
    }
    const den = Math.sqrt(dx * dy);
    spearman = den > 0 ? num / den : 1;
  }

  const top1Changed = n > 0 && rows[0].stage1Rank !== 1;
  const maxPromotion = rows.reduce((m, r) => Math.max(m, r.rankDelta), 0);
  const maxDemotion = rows.reduce((m, r) => Math.max(m, -r.rankDelta), 0);

  return {
    rows,
    spearman,
    top1Changed,
    maxPromotion,
    maxDemotion,
  };
}
