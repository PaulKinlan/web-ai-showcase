// Pure, DOM-free math, telemetry, presets, clustering, RFC 4180 CSV / JSON / MD upload
// parsing, OWASP formula-safe exports, and Stage 2 parity helpers for
// sentence-transformers/all-MiniLM-L12-v2 (Xenova/all-MiniLM-L12-v2).

export const SLUG = "all-minilm-l12-v2";
export const UPSTREAM_MODEL = "sentence-transformers/all-MiniLM-L12-v2";
export const LOADED_MODEL = "Xenova/all-MiniLM-L12-v2";
export const ONNX_FILE = "onnx/model_quantized.onnx";
export const TASK = "sentence-similarity";
export const PIPELINE_TASK = "feature-extraction";
export const LICENSE = "apache-2.0";
export const LICENSE_SPDX = "Apache-2.0";
export const ARCHITECTURE = "BertModel (MiniLM-L12-H384-uncased, 12 layers, 12 heads, 384-d)";
export const NUM_LAYERS = 12;
export const NUM_HEADS = 12;
export const HIDDEN_SIZE = 384;
export const INTERMEDIATE_SIZE = 1536;
export const EMBEDDING_DIM = 384;
export const VOCAB_SIZE = 30522;
export const CLS_TOKEN_ID = 101;
export const SEP_TOKEN_ID = 102;
export const MAX_POSITION_EMBEDDINGS = 512;
export const SENTENCE_TRANSFORMER_SEQ_LIMIT = 256;
export const PARAM_COUNT_M = 33.4;
export const POOLING = "mean";
export const NORMALIZE = true;
export const WASM_DTYPE = "q8";
export const ONNX_BYTES = 34_014_366;
export const TOKENIZER_BYTES = 711_661;
export const CONFIG_BYTES = 1_101;
export const TOTAL_DOWNLOAD_BYTES = 34_727_128;
export const WASM_SIZE_MB = 34.73;
export const ONNX_SIZE_MB = 34.01;

// Stage 2 Cross-Encoder partner for multi-model/ (reuses ../ms-marco-minilm-l12/worker.js).
export const STAGE2_UPSTREAM = "cross-encoder/ms-marco-MiniLM-L-12-v2";
export const STAGE2_MODEL = "Xenova/ms-marco-MiniLM-L-12-v2";
export const STAGE2_DTYPE = "q8";
export const STAGE2_SIZE_MB = 34.20;
export const COMBINED_PIPELINE_MB = 68.93;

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

/** Summary L2 norm diagnostics across a batch of vectors. */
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

/** Analyze WordPiece token counts against the 256-tok SentenceTransformer & 512-tok BERT caps. */
export function analyzeTokenBudget(
  tokenCounts,
  { stLimit = SENTENCE_TRANSFORMER_SEQ_LIMIT, bertLimit = MAX_POSITION_EMBEDDINGS } = {},
) {
  const counts = (tokenCounts || []).map((n) => Math.max(0, Math.floor(Number(n) || 0)));
  if (counts.length === 0) {
    return {
      count: 0,
      maxTokens: 0,
      meanTokens: 0,
      overStLimitCount: 0,
      overBertLimitCount: 0,
      stLimit,
      bertLimit,
    };
  }
  let maxTokens = 0;
  let sum = 0;
  let overStLimitCount = 0;
  let overBertLimitCount = 0;
  for (const c of counts) {
    if (c > maxTokens) maxTokens = c;
    sum += c;
    if (c > stLimit) overStLimitCount += 1;
    if (c > bertLimit) overBertLimitCount += 1;
  }
  return {
    count: counts.length,
    maxTokens,
    meanTokens: +(sum / counts.length).toFixed(1),
    overStLimitCount,
    overBertLimitCount,
    stLimit,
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

/** Build a controlled filler + needle document to test the 256-token cliff vs 512-token cap. */
export function buildTruncationProbeDoc(
  fillerBlocks = 14,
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
 * Returns clusters (size >= 2 sorted largest-first), singleton count, and all pairs >= threshold.
 */
export function clusterDuplicates(items, simMatrix, threshold = 0.78) {
  const list = Array.isArray(items) ? items : [];
  const n = list.length;
  const thresh = Math.max(0, Math.min(1, Number(threshold) || 0.78));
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
      continue;
    }
    if (ch === '"' && cell.length === 0) {
      inQuotes = true;
    } else if (ch === ",") {
      row.push(cell);
      cell = "";
    } else if (ch === "\r" || ch === "\n") {
      if (ch === "\r" && src[i + 1] === "\n") i += 1;
      row.push(cell);
      if (row.some((v) => v.length > 0)) rows.push(row);
      row = [];
      cell = "";
    } else {
      cell += ch;
    }
  }
  if (inQuotes) throw new Error("Malformed CSV: unterminated quoted field.");
  if (cell.length > 0 || row.length > 0) {
    row.push(cell);
    if (row.some((v) => v.length > 0)) rows.push(row);
  }
  return rows;
}

export function parseUploadedItems(rawText, filename = "items.txt", { splitBlocks = false } = {}) {
  const ext = String(filename || "").toLowerCase().split(".").pop();
  const clean = String(rawText ?? "").replace(/\r\n?/g, "\n").trim();
  if (!clean) {
    throw new Error(`Uploaded file "${filename}" contains no readable rows or text.`);
  }

  if (ext === "json") {
    let parsed;
    try {
      parsed = JSON.parse(clean);
    } catch {
      throw new Error(`Invalid JSON in "${filename}".`);
    }
    const list = Array.isArray(parsed)
      ? parsed
      : Array.isArray(parsed?.items)
      ? parsed.items
      : Array.isArray(parsed?.passages)
      ? parsed.passages
      : Array.isArray(parsed?.faqs)
      ? parsed.faqs
      : null;
    if (!list) {
      throw new Error("JSON must be an array of strings or { id, title, text } objects.");
    }
    const items = list
      .map((item, idx) => {
        if (typeof item === "string") {
          const text = item.trim();
          return text
            ? { id: `ITEM-${idx + 1}`, title: `Item ${idx + 1}`, text, cluster: "Uploaded" }
            : null;
        }
        if (item && typeof item === "object") {
          const text = String(
            item.text ?? item.question ?? item.passage ?? item.content ?? item.body ?? "",
          ).trim();
          if (!text) return null;
          return {
            id: String(item.id ?? `ITEM-${idx + 1}`),
            title: String(item.title ?? item.topic ?? item.name ?? `Item ${idx + 1}`),
            text,
            cluster: String(item.cluster ?? item.category ?? "Uploaded"),
          };
        }
        return null;
      })
      .filter(Boolean);
    if (!items.length) throw new Error(`No non-empty text items found in "${filename}".`);
    return items;
  }

  if (ext === "csv") {
    const rows = parseRfc4180Csv(rawText);
    if (!rows.length) throw new Error(`CSV "${filename}" has no rows.`);
    const header = rows[0].map((c) => c.trim().toLowerCase());
    const looksLikeHeader = header.some((h) =>
      ["id", "title", "topic", "name", "text", "question", "passage", "body", "content", "cluster"]
        .includes(h)
    );
    const dataRows = looksLikeHeader ? rows.slice(1) : rows;
    if (!dataRows.length) throw new Error(`CSV "${filename}" has a header but zero data rows.`);
    const idIdx = looksLikeHeader ? header.findIndex((h) => h === "id") : -1;
    const titleIdx = looksLikeHeader
      ? header.findIndex((h) => ["title", "topic", "name", "subject", "cluster"].includes(h))
      : -1;
    const textIdx = looksLikeHeader
      ? header.findIndex((h) => ["text", "question", "passage", "body", "content"].includes(h))
      : -1;

    const items = [];
    dataRows.forEach((cols, rIdx) => {
      const safe = (i) => (i >= 0 && i < cols.length ? String(cols[i]).trim() : "");
      let text = textIdx >= 0 ? safe(textIdx) : "";
      if (!text) {
        const candidates = cols
          .map((c, idx) => ({ idx, val: String(c).trim() }))
          .filter((x) => x.val && x.idx !== idIdx);
        if (candidates.length) {
          candidates.sort((a, b) => b.val.length - a.val.length);
          text = candidates[0].val;
        }
      }
      if (!text) return;
      const title = safe(titleIdx) || `Row ${rIdx + 1}`;
      items.push({
        id: safe(idIdx) || `ROW-${rIdx + 1}`,
        title,
        text,
        cluster: safe(titleIdx) || "Uploaded",
      });
    });
    if (!items.length) throw new Error(`No non-empty text cells found in CSV "${filename}".`);
    return items;
  }

  if (ext === "md" || ext === "markdown") {
    const sections = clean.split(/\n(?=#{1,3}\s+)/).map((s) => s.trim()).filter(Boolean);
    if (sections.length >= 2) {
      return sections.map((sec, idx) => {
        const lines = sec.split("\n");
        const m = lines[0].match(/^#{1,3}\s+(.+)/);
        const title = m ? m[1].trim() : `Section ${idx + 1}`;
        const body = (m ? lines.slice(1).join(" ") : sec).replace(/\s+/g, " ").trim() || title;
        return { id: `SEC-${idx + 1}`, title, text: body, cluster: "Markdown" };
      });
    }
  }

  const lines = splitBlocks
    ? clean.split(/\n{2,}|\n(?=\S)/).map((s) => s.replace(/\s+/g, " ").trim()).filter(Boolean)
    : clean.split("\n").map((s) => s.trim()).filter(Boolean);
  return lines.map((text, idx) => ({
    id: `L-${idx + 1}`,
    title: `Sentence ${idx + 1}`,
    text,
    cluster: "Uploaded",
  }));
}

// ── OWASP Formula-Safe CSV, JSON & Markdown Exports ───────────────────────────

/** OWASP CSV Injection neutralization: prefix leading =, +, -, @, \t, \r with `'`. */
export function escapeCsvCell(value) {
  let s = String(value ?? "").replace(/\r?\n/g, " ");
  if (/^[=+\-@\t\r]/.test(s)) s = `'${s}`;
  if (/[",]/.test(s)) return `"${s.replace(/"/g, '""')}"`;
  return s;
}

export function formatExportCsv(rows, columns) {
  const head = columns.map(escapeCsvCell).join(",");
  const body = (rows || []).map((row) =>
    columns.map((c) => escapeCsvCell(row?.[c] ?? "")).join(",")
  );
  return [head, ...body].join("\n") + "\n";
}

export function formatExportJson(payload) {
  return JSON.stringify(payload, null, 2) + "\n";
}

/** Escape Markdown table cell & neutralize leading formula characters for safe copy/export. */
export function escapeMdCell(value) {
  let s = String(value ?? "").replace(/\r?\n/g, " ").trim();
  if (/^[=+\-@\t\r]/.test(s)) s = `'${s}`;
  return s.replace(/\|/g, "\\|");
}

export function formatExportMarkdown({ title, summaryLines = [], columns = [], rows = [] }) {
  const lines = [`# ${title}`, ""];
  for (const s of summaryLines) lines.push(`- ${s}`);
  if (columns.length && rows.length) {
    lines.push("", `| ${columns.map(escapeMdCell).join(" | ")} |`);
    lines.push(`| ${columns.map(() => "---").join(" | ")} |`);
    for (const row of rows) {
      lines.push(`| ${columns.map((c) => escapeMdCell(row?.[c] ?? "")).join(" | ")} |`);
    }
  }
  lines.push("");
  return lines.join("\n");
}

// ── Stage 2 Cross-Encoder Parity Helpers (Multi-Model) ────────────────────────

export function computeRankShifts(shortlist, stage2Results) {
  const k = shortlist.length;
  const byIdx = new Map();
  stage2Results.forEach((res, s2Idx) => {
    byIdx.set(res.idx, {
      stage2Rank: s2Idx + 1,
      logit: res.logit,
      prob: res.prob,
      lexical: res.lexical ?? 0,
    });
  });

  const rows = shortlist.map((cand, s1Idx) => {
    const s1Rank = s1Idx + 1;
    const s2 = byIdx.get(s1Idx) || { stage2Rank: s1Rank, logit: 0, prob: 0.5, lexical: 0 };
    const rankDelta = s1Rank - s2.stage2Rank;
    return {
      id: cand.item?.id ?? `C${s1Rank}`,
      title: cand.item?.title ?? `Candidate ${s1Rank}`,
      text: cand.item?.text ?? "",
      relevant: Boolean(cand.item?.relevant),
      stage1Rank: s1Rank,
      stage1Score: cand.score,
      stage2Rank: s2.stage2Rank,
      stage2Logit: s2.logit,
      stage2Prob: s2.prob,
      lexicalOverlap: s2.lexical,
      rankDelta,
    };
  });

  rows.sort((a, b) => a.stage2Rank - b.stage2Rank);

  let sumD2 = 0;
  let maxPromotion = 0;
  let maxDemotion = 0;
  let exactRankParity = 0;
  for (const r of rows) {
    const d = r.stage1Rank - r.stage2Rank;
    sumD2 += d * d;
    if (d === 0) exactRankParity += 1;
    if (r.rankDelta > maxPromotion) maxPromotion = r.rankDelta;
    if (-r.rankDelta > maxDemotion) maxDemotion = -r.rankDelta;
  }
  const spearman = k > 1 ? 1 - (6 * sumD2) / (k * (k * k - 1)) : 1;
  const top1Changed = rows.length > 0 && rows[0].stage1Rank !== 1;
  const parityRate = k > 0 ? exactRankParity / k : 1;

  return {
    rows,
    spearman,
    top1Changed,
    maxPromotion,
    maxDemotion,
    exactRankParity,
    parityRate,
  };
}

// ── Grounded Presets ──────────────────────────────────────────────────────────

export const OVERVIEW_PRESETS = [
  {
    id: "cloud-clusters",
    label: "Cloud & Distributed Systems",
    query:
      "How do I prevent duplicate payment charges when a client retries a timed-out HTTP request?",
    items: [
      {
        id: "S1",
        title: "Idempotency Keys",
        cluster: "Payments & API",
        text:
          "Attach a client-generated idempotency key header so retrying a timed-out POST charge returns the stored payment outcome instead of billing twice.",
      },
      {
        id: "S2",
        title: "Retry Backoff",
        cluster: "Payments & API",
        text:
          "Exponential backoff with full jitter spreads client retry storms out over time after 503 Service Unavailable responses.",
      },
      {
        id: "S3",
        title: "TLS Handshake",
        cluster: "Networking",
        text:
          "Mutual TLS verifies both client and server X.509 certificates during the TLS 1.3 handshake before transmitting application bytes.",
      },
      {
        id: "S4",
        title: "BGP Anycast",
        cluster: "Networking",
        text:
          "Anycast routing announces the same IP prefix from multiple edge PoPs so BGP steers packets to the nearest healthy data center.",
      },
      {
        id: "S5",
        title: "WAL Checkpoints",
        cluster: "Storage",
        text:
          "PostgreSQL writes mutations sequentially to the write-ahead log before flushing dirty shared buffers to heap pages.",
      },
      {
        id: "S6",
        title: "MVCC Vacuum",
        cluster: "Storage",
        text:
          "Autovacuum reclaims dead tuple versions left behind by concurrent MVCC updates and prevents transaction ID wraparound.",
      },
    ],
  },
  {
    id: "biomedical-clusters",
    label: "Biomedical & Clinical",
    query: "Why should blood pressure readings be taken after five minutes of quiet seated rest?",
    items: [
      {
        id: "B1",
        title: "Cuff Protocol",
        cluster: "Cardiology",
        text:
          "Resting silently for five minutes with feet flat and the cuff supported at heart level avoids acute sympathetic spikes in systolic pressure.",
      },
      {
        id: "B2",
        title: "White-Coat Effect",
        cluster: "Cardiology",
        text:
          "Ambulatory 24-hour cuff monitoring distinguishes sustained hypertension from transient clinic anxiety elevations.",
      },
      {
        id: "B3",
        title: "Insulin Resistance",
        cluster: "Metabolism",
        text:
          "Fasting HbA1c reflects average glycated hemoglobin exposure across roughly three months of red blood cell turnover.",
      },
      {
        id: "B4",
        title: "GLP-1 Satiety",
        cluster: "Metabolism",
        text:
          "Incretin receptor agonists slow gastric emptying and stimulate glucose-dependent pancreatic insulin secretion.",
      },
      {
        id: "B5",
        title: "PCR Annealing",
        cluster: "Genomics",
        text:
          "Primer annealing temperature in polymerase chain reaction controls specificity of complementary strand hybridization.",
      },
      {
        id: "B6",
        title: "CRISPR PAM",
        cluster: "Genomics",
        text:
          "Cas9 endonuclease requires a protospacer adjacent motif downstream of the target DNA sequence before double-strand cleavage.",
      },
    ],
  },
  {
    id: "legal-clauses",
    label: "Legal & Compliance",
    query:
      "Can either party terminate the software subscription early if a material breach goes uncured?",
    items: [
      {
        id: "L1",
        title: "Termination for Cause",
        cluster: "Remedies",
        text:
          "Either party may end this agreement upon written notice if the other fails to cure a material breach within thirty days.",
      },
      {
        id: "L2",
        title: "Liability Cap",
        cluster: "Remedies",
        text:
          "Aggregate direct damages under this contract shall not exceed the fees paid during the preceding twelve months.",
      },
      {
        id: "L3",
        title: "Subprocessor Notice",
        cluster: "Privacy",
        text:
          "The data processor must notify the controller at least fifteen days before authorizing a new third-party subprocessor.",
      },
      {
        id: "L4",
        title: "Data Deletion",
        cluster: "Privacy",
        text:
          "Upon account closure, all customer personal data backups are cryptographically erased within sixty calendar days.",
      },
      {
        id: "L5",
        title: "Source License",
        cluster: "IP Rights",
        text:
          "Contributions are licensed under Apache-2.0 with an explicit patent grant and preservation of copyright notices.",
      },
      {
        id: "L6",
        title: "Governing Venue",
        cluster: "IP Rights",
        text:
          "Disputes arising out of this agreement are governed by California law without regard to conflict-of-law principles.",
      },
    ],
  },
  {
    id: "customer-intents",
    label: "Support Ticket Intents",
    query: "My card was declined at checkout even though my bank says there are enough funds.",
    items: [
      {
        id: "T1",
        title: "3DS Verification",
        cluster: "Billing",
        text:
          "Payments fail when the issuing bank blocks an international charge or rejects an expired 3D Secure verification prompt.",
      },
      {
        id: "T2",
        title: "Invoice Receipt",
        cluster: "Billing",
        text:
          "Download PDF VAT receipts for past monthly renewals directly from the Organization Billing History page.",
      },
      {
        id: "T3",
        title: "SSO SAML Cert",
        cluster: "Auth",
        text:
          "Workspace login errors occur after an Okta SAML signing certificate expires without uploading the new metadata XML.",
      },
      {
        id: "T4",
        title: "MFA Recovery",
        cluster: "Auth",
        text:
          "Use one of your eight-digit backup recovery codes if you replaced your phone and lost authenticator app access.",
      },
      {
        id: "T5",
        title: "Webhook Retries",
        cluster: "API",
        text:
          "Endpoints must return HTTP 200 within five seconds or our webhook dispatcher marks the delivery attempt as timed out.",
      },
      {
        id: "T6",
        title: "Rate Limiting",
        cluster: "API",
        text:
          "Burst requests exceeding 120 calls per minute receive HTTP 429 with a Retry-After header in seconds.",
      },
    ],
  },
];

export const POOLING_ABLATION_PRESETS = [
  {
    id: "paraphrase-vs-topic",
    label: "Semantic Paraphrase vs Topical Trap",
    anchor: "How do I stop my browser tab from freezing while running neural networks?",
    positive:
      "Move ONNX model inference into a dedicated Web Worker so the main UI thread stays responsive.",
    distractor:
      "Chrome DevTools Performance tab records frame timings and neural network weight sizes on disk.",
  },
  {
    id: "negation-nuance",
    label: "Refund Eligibility vs Policy Noise",
    anchor: "Annual plans cancelled within 14 days receive a full refund automatically.",
    positive:
      "You get all your money back if you end a yearly subscription during the first two weeks.",
    distractor:
      "Monthly subscriptions cannot be refunded after renewal and annual invoices include tax IDs.",
  },
  {
    id: "code-intent",
    label: "Async Race Guard vs Syntax Match",
    anchor: "Ignore stale async responses when a newer user request has already started.",
    positive:
      "Capture a monotonically increasing request sequence counter and discard resolved promises whose ID no longer matches.",
    distractor:
      "Async functions always return a Promise object and can await multiple sequential requests.",
  },
];

export const L12_VS_L6_PRESETS = [
  {
    id: "subtle-negation-cluster",
    label: "12L Depth: Causal Distinction",
    query: "Database slowdown caused by unindexed foreign key lookups during joins",
    candidates: [
      {
        id: "A",
        label: "True causal match",
        text:
          "Missing B-tree indexes on foreign key columns force sequential table scans on every join.",
      },
      {
        id: "B",
        label: "Related DB symptom",
        text:
          "Connection pool exhaustion occurs when transactions hold locks while waiting on external HTTP calls.",
      },
      {
        id: "C",
        label: "Lexical overlap decoy",
        text:
          "Database join syntax supports inner, left outer, and cross joins across indexed primary tables.",
      },
    ],
    l6PublishedNote:
      "MiniLM-L6 (6 layers, 22.7M params, 68.06 STS-B / 63.3 avg MTEB) encodes surface semantics fast; MiniLM-L12 (12 layers, 33.4M params, 69.7 STS-B) adds 6 extra attention layers for finer relational separation.",
  },
  {
    id: "multi-hop-policy",
    label: "12L Depth: Multi-Clause Policy",
    query:
      "Temporary contractor access expires automatically after project offboarding unless renewed by security",
    candidates: [
      {
        id: "A",
        label: "True policy match",
        text:
          "Vendor credentials are revoked at contract end date unless an infosec sponsor extends the TTL.",
      },
      {
        id: "B",
        label: "Adjacent HR topic",
        text:
          "New full-time employees receive hardware laptops and security badges during Monday onboarding.",
      },
      {
        id: "C",
        label: "Surface keyword match",
        text:
          "Contractor agreements list hourly billing rates and automatic renewal clauses for office leases.",
      },
    ],
    l6PublishedNote:
      "Both L6 and L12 share 384-d output and 30,522 WordPiece vocab; L12 doubles transformer depth from 6 to 12 layers for multi-clause composition.",
  },
];

export const PRACTICAL_PRESETS = [
  {
    id: "saas-faq",
    label: "SaaS Helpdesk FAQs (10)",
    threshold: 0.68,
    items: [
      {
        id: "FAQ-01",
        title: "Password Reset (A)",
        cluster: "Auth",
        text: "How do I reset my forgotten account password?",
      },
      {
        id: "FAQ-02",
        title: "Password Reset (B)",
        cluster: "Auth",
        text: "I cannot remember my login password — where do I create a new one?",
      },
      {
        id: "FAQ-03",
        title: "Password Reset (C)",
        cluster: "Auth",
        text: "Steps to recover access when you forgot your sign-in passphrase.",
      },
      {
        id: "FAQ-04",
        title: "Invoice PDF (A)",
        cluster: "Billing",
        text: "Where can I download PDF receipts and monthly VAT invoices?",
      },
      {
        id: "FAQ-05",
        title: "Invoice PDF (B)",
        cluster: "Billing",
        text: "How do I get a downloadable tax invoice copy for last month's charge?",
      },
      {
        id: "FAQ-06",
        title: "Cancel Seat (A)",
        cluster: "Billing",
        text: "How do I cancel my paid workspace subscription before renewal?",
      },
      {
        id: "FAQ-07",
        title: "Cancel Seat (B)",
        cluster: "Billing",
        text: "Can I turn off auto-renew and downgrade to the free tier?",
      },
      {
        id: "FAQ-08",
        title: "SAML Metadata",
        cluster: "SSO",
        text: "How do I upload a rotated Okta SAML X.509 signing certificate?",
      },
      {
        id: "FAQ-09",
        title: "Webhook Timeout",
        cluster: "API",
        text: "Why does the webhook dispatcher retry events when our endpoint takes 8 seconds?",
      },
      {
        id: "FAQ-10",
        title: "Export Audit Log",
        cluster: "Security",
        text: "How do I export workspace SOC2 audit logs as JSON?",
      },
    ],
  },
  {
    id: "ecommerce-macros",
    label: "E-Commerce Support (8)",
    threshold: 0.78,
    items: [
      {
        id: "EC-01",
        title: "Return Label (A)",
        cluster: "Returns",
        text: "How do I print a prepaid return shipping label for an unwanted item?",
      },
      {
        id: "EC-02",
        title: "Return Label (B)",
        cluster: "Returns",
        text: "Where can I generate a postage-paid return label to send back my order?",
      },
      {
        id: "EC-03",
        title: "Damaged Box (A)",
        cluster: "Damage",
        text: "My parcel arrived crushed and the ceramic mug inside is broken.",
      },
      {
        id: "EC-04",
        title: "Damaged Box (B)",
        cluster: "Damage",
        text: "The package was damaged in transit and the product inside arrived shattered.",
      },
      {
        id: "EC-05",
        title: "Change Address",
        cluster: "Shipping",
        text: "Can I update the delivery street address after placing an order?",
      },
      {
        id: "EC-06",
        title: "Promo Code",
        cluster: "Checkout",
        text: "Why did my seasonal discount coupon fail to apply at checkout?",
      },
      {
        id: "EC-07",
        title: "Gift Receipt",
        cluster: "Gifting",
        text: "Does the packing slip hide item prices for gift deliveries?",
      },
      {
        id: "EC-08",
        title: "Customs Duty",
        cluster: "Customs",
        text: "Who pays international import duties and VAT on cross-border parcels?",
      },
    ],
  },
  {
    id: "incident-tickets",
    label: "Incident Alerts (8)",
    threshold: 0.76,
    items: [
      {
        id: "INC-01",
        title: "OOMKilled Pod (A)",
        cluster: "Memory",
        text:
          "Checkout worker container restarted with exit code 137 OOMKilled under traffic spike.",
      },
      {
        id: "INC-02",
        title: "OOMKilled Pod (B)",
        cluster: "Memory",
        text: "Payment service pod evicted due to memory limit exceeded SIGKILL 137.",
      },
      {
        id: "INC-03",
        title: "Cert Expired (A)",
        cluster: "TLS",
        text: "API gateway TLS handshake failing because the leaf certificate expired at midnight.",
      },
      {
        id: "INC-04",
        title: "Cert Expired (B)",
        cluster: "TLS",
        text: "Clients report x509 certificate has expired errors hitting edge HTTPS ingress.",
      },
      {
        id: "INC-05",
        title: "DNS NXDOMAIN",
        cluster: "DNS",
        text: "Internal service discovery returning NXDOMAIN for analytics-db.internal.",
      },
      {
        id: "INC-06",
        title: "Replica Lag",
        cluster: "DB",
        text: "Read replica replication lag climbed to 45 seconds during bulk backfill.",
      },
      {
        id: "INC-07",
        title: "Kafka Consumer",
        cluster: "Queue",
        text: "Order-events consumer group rebalance stalled after broker disk hit 95%.",
      },
      {
        id: "INC-08",
        title: "CDN Cache Miss",
        cluster: "Edge",
        text: "Vary: Cookie header bypassed edge CDN caching on static asset routes.",
      },
    ],
  },
];

export const WILD_STRESS_PROBES = [
  {
    id: "negation-symmetry",
    title: "1. Antonym & Negation Symmetry",
    category: "Negation / Antonym",
    expectation:
      "Bi-encoders often embed opposite claims close together because they share context.",
    anchor: "The patient tested positive for the viral antigen and requires isolation.",
    variantA: "The patient tested negative for the viral antigen and needs no isolation.",
    variantB: "Laboratory screening confirmed the patient carries the active viral antigen.",
    labelA: "Negated opposite",
    labelB: "True paraphrase",
  },
  {
    id: "256-token-cliff",
    title: "2. 256-Token SentenceTransformer Cliff",
    category: "Sequence Cutoff",
    expectation:
      "SentenceTransformers trained all-MiniLM-L12-v2 at 256 tokens; key facts placed past token 256 vanish under a 256-tok cap and dilute at 512.",
    anchor: "How do I reset the hardware security key LED?",
    variantA: buildTruncationProbeDoc(14),
    variantB:
      "Reset the primary hardware security key by holding the brass contact for eight seconds until the amber LED flashes twice.",
    labelA: "Buried past tok ~400",
    labelB: "Concise needle alone",
    forceMaxTokensA: 256,
  },
  {
    id: "uncased-entity-fold",
    title: "3. Uppercase vs Uncased Entity Fold",
    category: "Uncased WordPiece",
    expectation:
      "Xenova/all-MiniLM-L12-v2 uses do_lower_case: true, so proper-noun acronyms collapse identically to lowercase words.",
    anchor: "The WHO published updated respiratory guidelines in Geneva.",
    variantA: "the who published updated respiratory guidelines in geneva.",
    variantB: "Who published the updated respiratory guidelines in Geneva?",
    labelA: "Lowercased exact",
    labelB: "Interrogative 'Who'",
  },
  {
    id: "code-snippet-ambiguity",
    title: "4. Code-Snippet Semantic Ambiguity",
    category: "Code vs English",
    expectation:
      "Punctuation-heavy JS idioms split into WordPiece subwords and can collide with generic prose.",
    anchor: "const unique = [...new Set(items.map((x) => x.id))];",
    variantA: "Deduplicate an array of objects by extracting each element's unique identifier.",
    variantB: "Sort a linked list in place using a recursive merge comparator.",
    labelA: "True code intent",
    labelB: "Unrelated algorithm",
  },
  {
    id: "numeric-change-blindness",
    title: "5. Numeric Change Blindness",
    category: "Numeric Precision",
    expectation:
      "Cosine similarity barely notices a 100x numeric change inside an identical sentence frame.",
    anchor: "Wire transfer limit is $500 per day for unverified accounts.",
    variantA: "Wire transfer limit is $500,000 per day for unverified accounts.",
    variantB: "Daily outgoing bank transfer cap sits at five hundred dollars for unverified users.",
    labelA: "1000x wrong amount",
    labelB: "True spelled-out $500",
  },
  {
    id: "adversarial-synonym-paraphrase",
    title: "6. Adversarial Synonym Paraphrase",
    category: "Lexical Zero-Overlap",
    expectation:
      "Pure meaning match with almost zero shared content words vs a keyword-stuffed decoy.",
    anchor: "Why did my car battery die overnight in freezing weather?",
    variantA: "Lead-acid automotive cells lose cold-cranking amperage rapidly below zero Celsius.",
    variantB: "Car weather forecasts predict overnight highway traffic near battery park.",
    labelA: "Zero-keyword answer",
    labelB: "Keyword-stuffed decoy",
  },
];

/** Evaluate one Wild stress probe from live embeddings [anchor, varA, varB] + token counts. */
export function evaluateStressProbe(probe, embeddings, tokenCounts = [0, 0, 0]) {
  const [vAnchor, vA, vB] = embeddings;
  const cosA = cosineSimilarity(vAnchor, vA);
  const cosB = cosineSimilarity(vAnchor, vB);
  const deltaBMinusA = cosB - cosA;
  const tokAnchor = tokenCounts[0] ?? 0;
  const tokA = tokenCounts[1] ?? 0;
  const tokB = tokenCounts[2] ?? 0;

  let finding = "";
  if (probe.id === "negation-symmetry") {
    finding = cosA > 0.72
      ? `Negated opposite scored ${cosA.toFixed(3)} (bi-encoder negation blindness)`
      : `Separated opposite by ${(cosB - cosA).toFixed(3)}`;
  } else if (probe.id === "256-token-cliff") {
    finding = `Buried doc (${tokA} tok @ 256 cap) ${cosA.toFixed(3)} vs needle ${
      cosB.toFixed(3)
    } (Δ ${deltaBMinusA >= 0 ? "+" : ""}${deltaBMinusA.toFixed(3)})`;
  } else if (probe.id === "uncased-entity-fold") {
    finding = Math.abs(1 - cosA) < 1e-4
      ? `Exact 1.0000 collapse (uncased fold) vs question ${cosB.toFixed(3)}`
      : `Lowercase cos ${cosA.toFixed(3)} vs question ${cosB.toFixed(3)}`;
  } else if (probe.id === "numeric-change-blindness") {
    finding = cosA > cosB
      ? `1000x wrong number outscored true $500 (${cosA.toFixed(3)} > ${cosB.toFixed(3)})`
      : `True $500 led by +${(cosB - cosA).toFixed(3)}`;
  } else {
    finding = deltaBMinusA >= 0
      ? `Preferred ${probe.labelB} by +${deltaBMinusA.toFixed(3)}`
      : `${probe.labelA} led by +${Math.abs(deltaBMinusA).toFixed(3)}`;
  }

  return {
    id: probe.id,
    title: probe.title,
    category: probe.category,
    cosA,
    cosB,
    delta: deltaBMinusA,
    tokAnchor,
    tokA,
    tokB,
    nanCount: countNonFinite(vAnchor, vA, vB),
    finding,
  };
}

export const MULTIMODEL_PRESETS = [
  {
    id: "negation-trap-rag",
    label: "Negation & Exclusion Trap",
    query: "Can free tier workspaces enable SAML single sign-on without upgrading?",
    passages: [
      {
        id: "DOC-1",
        title: "Free Tier Limits",
        relevant: true,
        text:
          "Free tier workspaces do not support SAML single sign-on; SAML SSO requires upgrading to the Enterprise plan.",
      },
      {
        id: "DOC-2",
        title: "SSO Overview",
        relevant: false,
        text:
          "Workspaces can configure SAML single sign-on with Okta or Azure AD once enterprise identity add-ons are enabled.",
      },
      {
        id: "DOC-3",
        title: "Free Tier Features",
        relevant: false,
        text:
          "Free tier workspaces include unlimited public demos, local WebAssembly inference, and community support.",
      },
      {
        id: "DOC-4",
        title: "OAuth Login",
        relevant: false,
        text:
          "All users on Free and Pro tiers can sign in with GitHub or Google OAuth without extra configuration.",
      },
      {
        id: "DOC-5",
        title: "SCIM Provisioning",
        relevant: false,
        text:
          "Automated SCIM group sync pairs with SAML single sign-on on annual Enterprise contracts.",
      },
      {
        id: "DOC-6",
        title: "API Tokens",
        relevant: false,
        text:
          "Personal access tokens can be scoped read-only for CI scripts on any paid or free workspace.",
      },
      {
        id: "DOC-7",
        title: "Custom Domains",
        relevant: false,
        text:
          "Custom CNAME domains require TLS verification and a Pro or Enterprise workspace plan.",
      },
      {
        id: "DOC-8",
        title: "Audit Retention",
        relevant: false,
        text: "Audit logs are retained for 7 days on Pro workspaces and 365 days on Enterprise.",
      },
    ],
  },
  {
    id: "redis-failover-rag",
    label: "Incident Runbook Parity",
    query: "Why did Redis failover fail to promote the standby replica within 5 seconds?",
    passages: [
      {
        id: "RUN-1",
        title: "Quorum Deadlock",
        relevant: true,
        text:
          "Sentinel failed to promote the standby replica because two of three sentinels were partitioned, blocking failover quorum agreement.",
      },
      {
        id: "RUN-2",
        title: "Redis Pub/Sub",
        relevant: false,
        text:
          "Redis Pub/Sub channels deliver fire-and-forget messages to active subscribers within milliseconds.",
      },
      {
        id: "RUN-3",
        title: "Replica Sync",
        relevant: false,
        text:
          "Full RDB resynchronization occurs when a standby replica reconnects after exceeding the replication backlog buffer.",
      },
      {
        id: "RUN-4",
        title: "Failover Overview",
        relevant: false,
        text:
          "Automatic Redis failover promotes a healthy standby replica after the down-after-milliseconds timer expires.",
      },
      {
        id: "RUN-5",
        title: "Connection Pool",
        relevant: false,
        text:
          "Client connection pools should set a 5-second socket timeout and retry on READONLY replica errors.",
      },
      {
        id: "RUN-6",
        title: "Eviction Policy",
        relevant: false,
        text:
          "Set maxmemory-policy to allkeys-lru on ephemeral cache clusters to avoid OOM write errors.",
      },
      {
        id: "RUN-7",
        title: "TLS Stunnel",
        relevant: false,
        text: "Legacy Redis 5 clients connect over stunnel sidecars when mutual TLS is enforced.",
      },
      {
        id: "RUN-8",
        title: "AOF Rewrite",
        relevant: false,
        text:
          "Background AOF rewrite forks the server process and can double transient RSS memory usage.",
      },
    ],
  },
  {
    id: "clinical-contraindication",
    label: "Drug Contraindication Audit",
    query: "Which migraine medication must be avoided in patients with uncontrolled hypertension?",
    passages: [
      {
        id: "MED-1",
        title: "Triptan Warning",
        relevant: true,
        text:
          "Sumatriptan and other 5-HT1B/1D agonists are contraindicated in uncontrolled hypertension due to coronary vasoconstriction risk.",
      },
      {
        id: "MED-2",
        title: "Magnesium Prophylaxis",
        relevant: false,
        text:
          "Oral magnesium glycinate is studied as a mild preventive supplement for episodic migraine aura.",
      },
      {
        id: "MED-3",
        title: "Hypertension First-Line",
        relevant: false,
        text:
          "ACE inhibitors and thiazide diuretics lower baseline arterial blood pressure in primary hypertension.",
      },
      {
        id: "MED-4",
        title: "NSAID Caution",
        relevant: false,
        text:
          "Frequent ibuprofen overuse can trigger medication-overuse headache and irritate gastric mucosa.",
      },
      {
        id: "MED-5",
        title: "CGRP Antagonists",
        relevant: false,
        text:
          "Gepants block CGRP receptors without direct systemic vasoconstriction in acute migraine trials.",
      },
      {
        id: "MED-6",
        title: "Caffeine Triggers",
        relevant: false,
        text:
          "Abrupt caffeine withdrawal commonly precipitates bilateral throbbing headaches within 24 hours.",
      },
      {
        id: "MED-7",
        title: "Beta Blockers",
        relevant: false,
        text: "Propranolol treats both hypertension and migraine prevention when asthma is absent.",
      },
      {
        id: "MED-8",
        title: "Hydration Guidance",
        relevant: false,
        text: "Dehydration and skipped meals lower headache threshold during hot summer travel.",
      },
    ],
  },
];
