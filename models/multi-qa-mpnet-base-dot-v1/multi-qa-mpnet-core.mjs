// Pure, DOM-free math, telemetry, presets, QA coverage matching, RFC 4180 CSV / JSON / MD upload
// parsing, OWASP formula-safe exports, and Stage 2 cross-encoder parity helpers for
// sentence-transformers/multi-qa-mpnet-base-dot-v1 (Xenova/multi-qa-mpnet-base-dot-v1).

export const SLUG = "multi-qa-mpnet-base-dot-v1";
export const UPSTREAM_MODEL = "sentence-transformers/multi-qa-mpnet-base-dot-v1";
export const LOADED_MODEL = "Xenova/multi-qa-mpnet-base-dot-v1";
export const ONNX_FILE = "onnx/model_quantized.onnx";
export const TASK = "sentence-similarity";
export const PIPELINE_TASK = "feature-extraction";
export const LICENSE = "apache-2.0";
export const LICENSE_SPDX = "Apache-2.0";
export const ARCHITECTURE = "MPNetForMaskedLM (mpnet, 12 layers, 12 heads, 768-d, CLS dot-product)";
export const NUM_LAYERS = 12;
export const NUM_HEADS = 12;
export const HIDDEN_SIZE = 768;
export const INTERMEDIATE_SIZE = 3072;
export const EMBEDDING_DIM = 768;
export const VOCAB_SIZE = 30527;
export const BOS_TOKEN_ID = 0; // <s>
export const PAD_TOKEN_ID = 1; // <pad>
export const EOS_TOKEN_ID = 2; // </s>
export const MAX_POSITION_EMBEDDINGS = 514;
export const MAX_SEQ_LENGTH = 512;
export const PARAM_COUNT_M = 109.5;
export const POOLING = "cls";
export const NORMALIZE = false;
export const WASM_DTYPE = "q8";
export const ONNX_BYTES = 110_086_121;
export const TOKENIZER_BYTES = 710_944;
export const CONFIG_BYTES = 600;
export const TOKENIZER_CONFIG_BYTES = 357;
export const TOTAL_DOWNLOAD_BYTES = 110_798_022;
export const ONNX_SIZE_MB = 110.09;
export const WASM_SIZE_MB = 110.80;

// Stage 2 Cross-Encoder partner for multi-model/ (reuses ../ms-marco-minilm-l12/worker.js).
export const STAGE2_UPSTREAM = "cross-encoder/ms-marco-MiniLM-L-12-v2";
export const STAGE2_MODEL = "Xenova/ms-marco-MiniLM-L-12-v2";
export const STAGE2_DTYPE = "q8";
export const STAGE2_SIZE_MB = 34.20;
export const COMBINED_PIPELINE_MB = 145.00;

// ── Vector & Dot-Product / Cosine Math ────────────────────────────────────────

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

/** Symmetric N×N un-normalized dot-product matrix (canonical multi-qa-mpnet-base-dot-v1 metric). */
export function dotProductMatrix(vectors) {
  const n = vectors?.length || 0;
  const mat = Array.from({ length: n }, () => new Array(n).fill(0));
  for (let i = 0; i < n; i++) {
    mat[i][i] = dot(vectors[i], vectors[i]);
    for (let j = i + 1; j < n; j++) {
      const val = dot(vectors[i], vectors[j]);
      mat[i][j] = val;
      mat[j][i] = val;
    }
  }
  return mat;
}

/** Symmetric N×N cosine similarity matrix with 1.0 diagonal (for comparison vs dot product). */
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

/** Compare un-normalized dot product (||a||*||b||*cos) against unit cosine similarity. */
export function compareDotAndCosine(a, b) {
  const d = dot(a, b);
  const cos = cosineSimilarity(a, b);
  const normA = l2Norm(a);
  const normB = l2Norm(b);
  const normProduct = normA * normB;
  return {
    dot: d,
    cos,
    normA,
    normB,
    normProduct,
    absDiff: Math.abs(d - cos),
    isUnitNormalized: Math.abs(normA - 1) < 1e-3 && Math.abs(normB - 1) < 1e-3,
  };
}

/** Summary L2 norm diagnostics across a batch of vectors (non-unit when normalize:false). */
export function normDiagnostics(embeddings) {
  const norms = (embeddings || []).map((v) => l2Norm(v));
  if (!norms.length) {
    return { norms, min: 0, max: 0, mean: 0, maxDeviationFromUnit: 0, nanCount: 0, unit: false };
  }
  const min = Math.min(...norms);
  const max = Math.max(...norms);
  const mean = norms.reduce((s, v) => s + v, 0) / norms.length;
  const maxDeviationFromUnit = Math.max(...norms.map((n) => Math.abs(n - 1)));
  const nanCount = countNonFinite(...embeddings);
  return {
    norms,
    min,
    max,
    mean,
    maxDeviationFromUnit,
    nanCount,
    unit: maxDeviationFromUnit < 1e-3 && nanCount === 0,
  };
}

/**
 * Rank candidate answer vectors against a query vector using the model's canonical metric:
 * un-normalized dot product (metric = "dot") or L2-normalized cosine similarity (metric = "cosine").
 */
export function rankAgainstQuery(queryVec, docVecs, items = null, { metric = "dot" } = {}) {
  const rows = (docVecs || []).map((vec, index) => {
    const d = dot(queryVec, vec);
    const cos = cosineSimilarity(queryVec, vec);
    const norm = l2Norm(vec);
    const score = metric === "cosine" ? cos : d;
    return {
      index,
      score,
      dot: d,
      cos,
      norm,
      item: items ? items[index] : null,
    };
  });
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

// ── Token Budget & MPNet WordPiece Diagnostics ────────────────────────────────

/** Analyze MPNet token counts against the 512-token model_max_length cap. */
export function analyzeTokenBudget(tokenCounts, { maxSeqLength = MAX_SEQ_LENGTH } = {}) {
  const counts = (tokenCounts || []).map((n) => Math.max(0, Math.floor(Number(n) || 0)));
  if (counts.length === 0) {
    return {
      count: 0,
      maxTokens: 0,
      meanTokens: 0,
      overLimitCount: 0,
      maxSeqLength,
    };
  }
  let maxTokens = 0;
  let sum = 0;
  let overLimitCount = 0;
  for (const c of counts) {
    if (c > maxTokens) maxTokens = c;
    sum += c;
    if (c > maxSeqLength) overLimitCount += 1;
  }
  return {
    count: counts.length,
    maxTokens,
    meanTokens: +(sum / counts.length).toFixed(1),
    overLimitCount,
    maxSeqLength,
  };
}

/** Summarize MPNet WordPiece tokens: <s> / </s> / <pad> specials, ## subwords, and [UNK]/<unk>. */
export function summarizeMpnetTokens(tokens) {
  const list = Array.isArray(tokens) ? tokens : [];
  let special = 0;
  let continuations = 0;
  let unk = 0;
  for (const tk of list) {
    const t = String(tk?.t ?? tk ?? "");
    if (t === "<s>" || t === "</s>" || t === "<pad>" || t === "<mask>") special += 1;
    if (t.startsWith("##")) continuations += 1;
    if (t === "[UNK]" || t === "<unk>") unk += 1;
  }
  return {
    total: list.length,
    special,
    content: Math.max(0, list.length - special),
    continuations,
    unk,
  };
}

/** Build a controlled filler + answer needle document to test 256-tok vs 512-tok MPNet survival. */
export function buildTruncationProbeDoc(
  fillerBlocks = 14,
  needle =
    "CRITICAL RESOLUTION: Rotate the hardware security module root key by issuing hsm-admin rotate-root --verify-quorum twice.",
) {
  const filler =
    "Routine administrative telemetry log entry confirming periodic archival storage verification across standard backup partitions without configuration changes or hardware faults.";
  const n = Math.max(0, Math.min(40, Math.floor(Number(fillerBlocks) || 0)));
  const prefix = Array.from({ length: n }, () => filler).join(" ");
  return prefix ? `${prefix} ${needle}` : needle;
}

// ── QA Retrieval Coverage Evaluation (Practical) ──────────────────────────────

/**
 * Evaluate each test question against an answer corpus using un-normalized CLS dot product.
 * Flags questions whose best dot score falls below minDotScore as unanswered coverage gaps.
 */
export function evaluateQaCoverage(
  questions,
  queryVecs,
  answers,
  answerVecs,
  { minDotScore = 16.0, topK = 3 } = {},
) {
  const qList = Array.isArray(questions) ? questions : [];
  const aList = Array.isArray(answers) ? answers : [];
  const thresh = Number.isFinite(Number(minDotScore)) ? Number(minDotScore) : 16.0;
  const k = Math.max(1, Math.min(aList.length || 1, Math.floor(Number(topK) || 3)));

  const rows = [];
  let coveredCount = 0;
  let gapCount = 0;
  let sumTopDot = 0;
  let sumTopCos = 0;

  for (let i = 0; i < qList.length; i++) {
    const q = qList[i];
    const qVec = queryVecs[i];
    const ranked = rankAgainstQuery(qVec, answerVecs, aList, { metric: "dot" });
    const top = ranked[0] || null;
    const second = ranked[1] || null;
    const topDot = top ? top.dot : 0;
    const topCos = top ? top.cos : 0;
    const margin = top && second ? top.dot - second.dot : topDot;
    const covered = Boolean(top) && topDot >= thresh;
    if (covered) coveredCount += 1;
    else gapCount += 1;
    sumTopDot += topDot;
    sumTopCos += topCos;

    rows.push({
      qIndex: i,
      qId: q.id ?? `Q-${i + 1}`,
      qTitle: q.title ?? `Question ${i + 1}`,
      question: q.text ?? "",
      covered,
      topDot,
      topCos,
      margin,
      bestAnswerId: top?.item?.id ?? "–",
      bestAnswerTitle: top?.item?.title ?? "–",
      bestAnswerText: top?.item?.text ?? "",
      bestAnswerNorm: top?.norm ?? 0,
      topMatches: ranked.slice(0, k).map((r) => ({
        rank: r.rank,
        id: r.item?.id ?? `A-${r.index + 1}`,
        title: r.item?.title ?? `Answer ${r.index + 1}`,
        text: r.item?.text ?? "",
        dot: r.dot,
        cos: r.cos,
        norm: r.norm,
      })),
    });
  }

  const totalQuestions = qList.length;
  return {
    threshold: thresh,
    topK: k,
    totalQuestions,
    totalAnswers: aList.length,
    coveredCount,
    gapCount,
    coverageRate: totalQuestions > 0 ? coveredCount / totalQuestions : 0,
    meanTopDot: totalQuestions > 0 ? sumTopDot / totalQuestions : 0,
    meanTopCos: totalQuestions > 0 ? sumTopCos / totalQuestions : 0,
    rows,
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
      : Array.isArray(parsed?.answers)
      ? parsed.answers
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
            ? { id: `A-${idx + 1}`, title: `Passage ${idx + 1}`, text, cluster: "Uploaded" }
            : null;
        }
        if (item && typeof item === "object") {
          const text = String(
            item.text ?? item.answer ?? item.passage ?? item.question ?? item.content ??
              item.body ??
              "",
          ).trim();
          if (!text) return null;
          return {
            id: String(item.id ?? `A-${idx + 1}`),
            title: String(item.title ?? item.topic ?? item.name ?? `Passage ${idx + 1}`),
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
      ["id", "title", "topic", "name", "text", "answer", "question", "passage", "body", "content"]
        .includes(h)
    );
    const dataRows = looksLikeHeader ? rows.slice(1) : rows;
    if (!dataRows.length) throw new Error(`CSV "${filename}" has a header but zero data rows.`);
    const idIdx = looksLikeHeader ? header.findIndex((h) => h === "id") : -1;
    const titleIdx = looksLikeHeader
      ? header.findIndex((h) => ["title", "topic", "name", "subject", "cluster"].includes(h))
      : -1;
    const textIdx = looksLikeHeader
      ? header.findIndex((h) =>
        ["text", "answer", "question", "passage", "body", "content"].includes(h)
      )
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
    title: `Passage ${idx + 1}`,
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
      stage1Cos: cand.cos ?? 0,
      stage1Norm: cand.norm ?? 0,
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

// ── Grounded QA Presets ───────────────────────────────────────────────────────

export const OVERVIEW_PRESETS = [
  {
    id: "distributed-qa",
    label: "Distributed Systems QA",
    query:
      "How do I prevent duplicate payment charges when a client retries a timed-out POST request?",
    items: [
      {
        id: "A1",
        title: "Idempotency Keys",
        cluster: "Payments & API",
        text:
          "Send a unique client-generated idempotency key header on every charge request so the server returns the stored original outcome on retry instead of billing twice.",
      },
      {
        id: "A2",
        title: "Jittered Exponential Backoff",
        cluster: "Payments & API",
        text:
          "Use exponential backoff with full jitter after HTTP 503 responses to spread retry storms evenly across recovery windows.",
      },
      {
        id: "A3",
        title: "Circuit Breaker Half-Open",
        cluster: "Resilience",
        text:
          "A circuit breaker trips open when downstream failure rates exceed threshold and probes recovery with limited half-open requests.",
      },
      {
        id: "A4",
        title: "WAL Checkpoints",
        cluster: "Storage",
        text:
          "PostgreSQL records mutations sequentially in the write-ahead log before flushing dirty shared buffers to heap files.",
      },
      {
        id: "A5",
        title: "Raft Leader Election",
        cluster: "Consensus",
        text:
          "Raft requires a strict majority quorum of voting nodes to elect a new leader and commit log entries safely across partitions.",
      },
      {
        id: "A6",
        title: "Mutual TLS",
        cluster: "Security",
        text:
          "Mutual TLS verifies both client and server X.509 certificates during the TLS 1.3 handshake before application bytes flow.",
      },
    ],
  },
  {
    id: "web-platform-qa",
    label: "Web Platform & AI QA",
    query: "How do I keep a web page responsive while running ONNX models locally in the browser?",
    items: [
      {
        id: "W1",
        title: "Web Worker Offloading",
        cluster: "Concurrency",
        text:
          "Run ONNX Runtime Web and Transformers.js inference inside a dedicated module Web Worker and yield between main-thread DOM updates to keep INP low.",
      },
      {
        id: "W2",
        title: "Cache Storage Isolation",
        cluster: "Storage",
        text:
          "Let Transformers.js manage its own transformers-cache so the service worker avoids double-storing multi-hundred-megabyte model weights.",
      },
      {
        id: "W3",
        title: "WebGPU Adapter Probe",
        cluster: "Graphics & Compute",
        text:
          "Always await navigator.gpu.requestAdapter() before selecting the WebGPU backend because navigator.gpu can exist without a working adapter.",
      },
      {
        id: "W4",
        title: "Cross-Origin Isolation",
        cluster: "Security Headers",
        text:
          "Serve Cross-Origin-Opener-Policy same-origin and Cross-Origin-Embedder-Policy require-corp headers to unlock SharedArrayBuffer for threaded WASM.",
      },
      {
        id: "W5",
        title: "View Transitions API",
        cluster: "Rendering",
        text:
          "The CSS @view-transition navigation auto rule animates smooth cross-document transitions between catalogue cards and detail pages.",
      },
      {
        id: "W6",
        title: "Light DOM Custom Elements",
        cluster: "Components",
        text:
          "Rendering status widgets into light DOM lets custom elements inherit global editorial design tokens and dark-mode CSS variables directly.",
      },
    ],
  },
  {
    id: "clinical-qa",
    label: "Clinical & Pharmacology QA",
    query: "Why do patients sometimes develop a dry persistent cough after starting lisinopril?",
    items: [
      {
        id: "C1",
        title: "ACE Inhibitor Bradykinin",
        cluster: "Cardiology",
        text:
          "ACE inhibitors block angiotensin-converting enzyme, which also degrades bradykinin; accumulated bradykinin in bronchial tissue triggers a dry cough.",
      },
      {
        id: "C2",
        title: "ARB Switch Option",
        cluster: "Cardiology",
        text:
          "Angiotensin receptor blockers such as losartan selectively block AT1 receptors without raising bradykinin levels and rarely cause cough.",
      },
      {
        id: "C3",
        title: "HbA1c Window",
        cluster: "Endocrinology",
        text:
          "Glycated hemoglobin A1c reflects average plasma glucose exposure over roughly ninety to one hundred twenty days of erythrocyte lifespan.",
      },
      {
        id: "C4",
        title: "Metformin Renal Check",
        cluster: "Endocrinology",
        text:
          "Assess estimated glomerular filtration rate before continuing metformin because severe renal impairment increases lactic acidosis risk.",
      },
      {
        id: "C5",
        title: "Warfarin INR Target",
        cluster: "Hematology",
        text:
          "Vitamin K antagonists require serial INR monitoring because dietary vitamin K intake and CYP2C9 inhibitors shift anticoagulation intensity.",
      },
      {
        id: "C6",
        title: "Epinephrine First-Line",
        cluster: "Emergency",
        text:
          "Intramuscular epinephrine into the anterolateral thigh is the immediate first-line treatment for systemic anaphylaxis.",
      },
    ],
  },
  {
    id: "security-qa",
    label: "AppSec & Auth QA",
    query: "How can a spreadsheet export neutralize formula injection in untrusted user text?",
    items: [
      {
        id: "S1",
        title: "OWASP CSV Prefixing",
        cluster: "Export Safety",
        text:
          "Prefix any cell beginning with equals, plus, minus, at-sign, tab, or carriage return with a leading single quote so Excel and Sheets treat it as literal text.",
      },
      {
        id: "S2",
        title: "OAuth 2.0 PKCE",
        cluster: "Auth",
        text:
          "Proof Key for Code Exchange binds the authorization code to a client-held SHA-256 code verifier to stop interception on public clients.",
      },
      {
        id: "S3",
        title: "WebAuthn Passkeys",
        cluster: "Auth",
        text:
          "FIDO2 WebAuthn credentials sign server challenges with hardware-backed asymmetric keys bound to the relying party origin to defeat phishing.",
      },
      {
        id: "S4",
        title: "SameSite CSRF Defense",
        cluster: "Browser Security",
        text:
          "Setting session cookies to SameSite Lax or Strict prevents cross-site POST form submissions from carrying ambient credentials.",
      },
      {
        id: "S5",
        title: "Strict CSP Nonces",
        cluster: "Browser Security",
        text:
          "A Content Security Policy using per-response cryptographic nonces and strict-dynamic blocks injected inline scripts even if markup sanitization misses an edge case.",
      },
      {
        id: "S6",
        title: "TextContent DOM Creation",
        cluster: "XSS Prevention",
        text:
          "Constructing elements with document.createElement and assigning textContent instead of HTML strings eliminates DOM-based script injection.",
      },
    ],
  },
];

export const POOLING_ABLATION_PRESETS = [
  {
    id: "qa-cls-vs-mean",
    label: "QA Answer vs Topical Trap",
    anchor: "How many people live in London right now?",
    positive:
      "Around 9 million people live in Greater London according to recent UK census estimates.",
    distractor:
      "London is famous for its global financial district, red double-decker buses, and Thames bridges.",
  },
  {
    id: "worker-offload-qa",
    label: "Browser Threading QA",
    anchor: "How do I prevent ONNX inference from freezing button clicks on the page?",
    positive:
      "Move model initialization and tensor execution into a dedicated Web Worker so the main UI thread never blocks.",
    distractor:
      "ONNX quantized int8 graphs compress linear weights from 32-bit floats down to 8-bit integers on disk.",
  },
  {
    id: "refund-policy-qa",
    label: "Billing Eligibility QA",
    anchor: "Will I get my money back if I cancel an annual plan after ten days?",
    positive:
      "Yearly subscriptions cancelled within the first fourteen days are automatically eligible for a full refund.",
    distractor:
      "Enterprise annual contracts include dedicated account managers and custom VAT invoice numbering.",
  },
];

export const DOT_NORM_PROBE_PRESETS = [
  {
    id: "specificity-vs-vague",
    label: "Crisp Answer vs Vague Echo vs Trap",
    query: "What HTTP status code should an API return when a client exceeds rate limits?",
    candidates: [
      {
        id: "A",
        label: "Direct crisp answer",
        text:
          "Return HTTP 429 Too Many Requests along with a Retry-After header telling the client how many seconds to wait.",
      },
      {
        id: "B",
        label: "Generic HTTP prose",
        text:
          "RESTful web APIs communicate request outcomes using standard numerical HTTP status codes defined in RFC 9110.",
      },
      {
        id: "C",
        label: "Wrong-code distractor",
        text:
          "Return HTTP 404 Not Found when a requested resource identifier does not exist in the database.",
      },
    ],
    note:
      "Notice how multi-qa-mpnet-base-dot-v1 encodes both directional alignment (cos θ) and vector norm (‖d‖) into un-normalized q · d = ‖q‖·‖d‖·cos θ.",
  },
  {
    id: "qa-asymmetry-preset",
    label: "Answer Match vs Question Echo",
    query: "Why does ocean water taste salty?",
    candidates: [
      {
        id: "A",
        label: "Direct explanatory answer",
        text:
          "Rivers dissolve mineral salts from rocks on land and carry sodium and chloride ions into the sea, where evaporation concentrates them.",
      },
      {
        id: "B",
        label: "Rephrased question echo",
        text: "What makes seawater taste salty compared to freshwater lakes and rivers?",
      },
      {
        id: "C",
        label: "Topical decoy",
        text:
          "Deep ocean currents circulate cold dense water from polar regions toward the equator.",
      },
    ],
    note:
      "Trained on 215M (question, answer) pairs, multi-qa-mpnet-base-dot-v1 maps questions directly onto explanatory answers rather than requiring lexical overlap.",
  },
];

export const PRACTICAL_PRESETS = [
  {
    id: "cloud-kb",
    label: "Cloud Engineering Runbook (8 answers · 5 questions)",
    threshold: 18.0,
    answers: [
      {
        id: "KB-1",
        title: "Idempotent Billing Retries",
        text:
          "Include an Idempotency-Key header on payment POST calls so retried requests replay the original charge response without double-billing.",
      },
      {
        id: "KB-2",
        title: "PostgreSQL Dead Tuple Bloat",
        text:
          "Tune autovacuum_vacuum_scale_factor and monitor n_dead_tup to prevent MVCC table bloat and transaction ID wraparound.",
      },
      {
        id: "KB-3",
        title: "TLS 1.3 Cipher Negotiation",
        text:
          "Enable TLS 1.3 with AEAD ciphers and OCSP stapling to cut handshake round trips to 1-RTT.",
      },
      {
        id: "KB-4",
        title: "Redis Sentinel Quorum",
        text:
          "Deploy an odd number of Redis Sentinel nodes across failure domains so majority quorum promotes a standby replica automatically.",
      },
      {
        id: "KB-5",
        title: "S3 Presigned Uploads",
        text:
          "Issue short-lived S3 presigned PUT URLs so browsers upload large media files directly to object storage without routing bytes through API servers.",
      },
      {
        id: "KB-6",
        title: "Circuit Breaker Fallbacks",
        text:
          "Wrap flaky upstream dependencies in a circuit breaker that opens after consecutive timeouts and serves cached fallback data.",
      },
      {
        id: "KB-7",
        title: "Kubernetes Readiness Probes",
        text:
          "Configure HTTP readinessProbe checks so Service endpoints drop unready pods from load balancing during warm-up or database pool exhaustion.",
      },
      {
        id: "KB-8",
        title: "CSP Nonce Headers",
        text:
          "Attach a unique per-request cryptographic nonce to Content-Security-Policy script-src directives to mitigate XSS.",
      },
    ],
    questions: [
      {
        id: "Q1",
        title: "Double billing on retry",
        text: "How do we stop clients from charging a credit card twice on timeout retries?",
      },
      {
        id: "Q2",
        title: "Direct browser file upload",
        text: "How can users upload big files directly to cloud storage bypassing our backend?",
      },
      {
        id: "Q3",
        title: "Pod traffic during startup",
        text:
          "How do we keep Kubernetes from sending traffic to containers before startup finishes?",
      },
      {
        id: "Q4",
        title: "High Postgres bloat",
        text: "Why is our PostgreSQL table growing rapidly from frequent updates and deletes?",
      },
      {
        id: "Q5",
        title: "Uncovered: Billing VAT PDF",
        text: "Where can enterprise finance teams download monthly VAT tax invoices in PDF format?",
      },
    ],
  },
  {
    id: "browser-ai-kb",
    label: "Web AI Engineering Docs (6 answers · 4 questions)",
    threshold: 18.0,
    answers: [
      {
        id: "WKB-1",
        title: "Worker Offloading",
        text:
          "Move Transformers.js pipeline calls into a module Web Worker and yield between batches to keep INP responsive.",
      },
      {
        id: "WKB-2",
        title: "SW Cache Separation",
        text:
          "Never double-store model blobs in the service worker; serve model requests from caches.match() across transformers-cache.",
      },
      {
        id: "WKB-3",
        title: "WebGPU Probe",
        text:
          "Call navigator.gpu.requestAdapter() before initializing WebGPU inference and degrade honestly to WASM when null.",
      },
      {
        id: "WKB-4",
        title: "OPFS Persistence",
        text:
          "Use the Origin Private File System to store large local workspace artifacts and streamed SHA-256 verified weights.",
      },
      {
        id: "WKB-5",
        title: "COOP / COEP Headers",
        text:
          "Set Cross-Origin-Opener-Policy same-origin and Cross-Origin-Embedder-Policy require-corp so SharedArrayBuffer works.",
      },
      {
        id: "WKB-6",
        title: "OWASP CSV Escaping",
        text:
          "Prefix cells starting with =, +, -, @, tab, or CR with a single quote before downloading CSV or Markdown reports.",
      },
    ],
    questions: [
      {
        id: "WQ1",
        title: "Main-thread UI freeze",
        text:
          "How do I avoid freezing clicks and scrolling while running embeddings in the browser?",
      },
      {
        id: "WQ2",
        title: "WebGPU null adapter check",
        text: "Why should I probe requestAdapter instead of only checking if navigator.gpu exists?",
      },
      {
        id: "WQ3",
        title: "Quota eviction from SW",
        text: "Why did caching ONNX files inside the service worker double storage usage?",
      },
      {
        id: "WQ4",
        title: "Uncovered: WebRTC TURN",
        text:
          "How do I configure ICE TURN relays for peer-to-peer WebRTC calls behind strict NATs?",
      },
    ],
  },
  {
    id: "security-faq-kb",
    label: "Product Security FAQ (6 answers · 4 questions)",
    threshold: 18.0,
    answers: [
      {
        id: "SEC-1",
        title: "Passkeys & Phishing",
        text:
          "FIDO2 passkeys bind cryptographic signatures to the exact TLS origin, blocking credential replay on lookalike phishing domains.",
      },
      {
        id: "SEC-2",
        title: "PKCE Public Clients",
        text:
          "SPA and mobile OAuth flows must include S256 PKCE challenges so stolen authorization codes cannot be exchanged for tokens.",
      },
      {
        id: "SEC-3",
        title: "SameSite Session Cookies",
        text:
          "Mark session cookies HttpOnly, Secure, and SameSite=Lax to stop cross-origin CSRF attacks without sacrificing normal link navigation.",
      },
      {
        id: "SEC-4",
        title: "Key Rotation JWKS",
        text:
          "Publish active and upcoming signing keys on a JWKS endpoint with distinct kid headers for zero-downtime JWT rotation.",
      },
      {
        id: "SEC-5",
        title: "Argon2id Password Hash",
        text:
          "Hash user passwords with memory-hard Argon2id using a unique 16-byte random salt per account.",
      },
      {
        id: "SEC-6",
        title: "DOM XSS Hygiene",
        text:
          "Use createElement and textContent instead of HTML string sinks so untrusted strings never execute as markup.",
      },
    ],
    questions: [
      {
        id: "SQ1",
        title: "Stop phishing logins",
        text:
          "Which authentication method prevents users from entering credentials on fake lookalike sites?",
      },
      {
        id: "SQ2",
        title: "Rotate JWT signing keys",
        text: "How do we roll JWT signing certificates without logging active users out?",
      },
      {
        id: "SQ3",
        title: "Mobile OAuth code theft",
        text:
          "What protects an OAuth authorization code on a public single-page app without a client secret?",
      },
      {
        id: "SQ4",
        title: "Uncovered: Hardware HSM PIN",
        text: "What is the default factory PUK code printed on YubiKey FIPS smart cards?",
      },
    ],
  },
];

export const WILD_STRESS_PROBES = [
  {
    id: "dot-norm-inflation",
    title: "1. Dot-Norm Magnitude vs Cosine Rank Flip",
    category: "Un-normalized Dot Product",
    expectation:
      "Because multi-qa-mpnet-base-dot-v1 ranks by un-normalized q·d = ||q||·||d||·cos(θ), vector norm differences can shift scores or amplify high-norm passages relative to unit cosine.",
    anchor: "How do I enable CORS headers for static JSON responses in Nginx?",
    variantA:
      "Add add_header Access-Control-Allow-Origin *; inside the Nginx location block serving JSON files.",
    variantB:
      "Configure HTTP server middleware headers for cross-origin resource sharing, caching control, compression, security policies, MIME types, and TLS termination across static web assets.",
    labelA: "Concise Nginx answer",
    labelB: "Broad high-level prose",
  },
  {
    id: "512-token-survival",
    title: "2. 512-Token MPNet Needle Survival (vs 256-Tok Cap)",
    category: "Context Window",
    expectation:
      "Unlike 256-token MiniLM models, multi-qa-mpnet-base-dot-v1 supports 512 content tokens (max_position_embeddings: 514), so an answer buried past token ~290 survives at 512 tokens but drops if capped at 256.",
    anchor: "How do I rotate the hardware security module root key?",
    variantA: buildTruncationProbeDoc(12),
    variantB: buildTruncationProbeDoc(0),
    labelA: "Buried past tok ~290 (256-cap vs 512)",
    labelB: "Concise needle alone",
    forceMaxTokensA: 256,
  },
  {
    id: "qa-asymmetry",
    title: "3. Question → Answer vs Question → Question Echo",
    category: "215M QA Asymmetry",
    expectation:
      "Trained on 215M (question, answer) pairs, the CLS dot-product space should align an answer strongly with its question even without shared keywords, vs a near-empty question echo.",
    anchor: "Why do leaves turn red and orange in autumn?",
    variantA:
      "Shorter days halt chlorophyll production, unmasking yellow carotenoids and triggering crimson anthocyanin synthesis in tree foliage.",
    variantB: "What causes tree leaves to change color during the fall season?",
    labelA: "Explanatory answer",
    labelB: "Rephrased question",
  },
  {
    id: "negation-exclusion",
    title: "4. Negation & Exclusion Blindness",
    category: "Polarity Symmetry",
    expectation:
      "Bi-encoders embed the query and passage independently without cross-attention, so a direct negation ('do not include') often scores nearly as high as an affirmative claim.",
    anchor: "Does the Free plan include SAML single sign-on?",
    variantA:
      "The Free plan does not include SAML single sign-on; SAML SSO requires upgrading to Enterprise.",
    variantB: "The Enterprise plan includes SAML single sign-on with Okta and Microsoft Entra ID.",
    labelA: "Direct negative answer",
    labelB: "Affirmative Enterprise",
  },
  {
    id: "uncased-entity-fold",
    title: "5. Uncased WordPiece Entity Folding",
    category: "MPNet Tokenizer",
    expectation:
      "Xenova/multi-qa-mpnet-base-dot-v1 configures do_lower_case: true in tokenizer_config.json, so proper-noun acronyms collapse identically to lowercase words.",
    anchor: "The WHO published updated respiratory guidelines in Geneva.",
    variantA: "the who published updated respiratory guidelines in geneva.",
    variantB: "Who published the updated respiratory guidelines in Geneva?",
    labelA: "Lowercased exact",
    labelB: "Interrogative 'Who'",
  },
  {
    id: "numeric-precision",
    title: "6. Numeric & Magnitude Precision Blindness",
    category: "Quantitative Edge",
    expectation:
      "Dense 768-d sentence vectors compress magnitude tokens into nearby regions, making a 1000x numeric error score close to the exact match.",
    anchor: "What is the daily wire transfer limit for unverified accounts?",
    variantA: "Daily wire transfer limit is $500,000 per day for unverified accounts.",
    variantB: "Unverified accounts have a five hundred dollar per day outgoing wire transfer cap.",
    labelA: "1000x wrong ($500,000)",
    labelB: "True spelled-out $500",
  },
];

/** Evaluate one Wild stress probe from live embeddings [anchor, varA, varB] + token counts. */
export function evaluateStressProbe(probe, embeddings, tokenCounts = [0, 0, 0]) {
  const [vAnchor, vA, vB] = embeddings;
  const dotA = dot(vAnchor, vA);
  const dotB = dot(vAnchor, vB);
  const cosA = cosineSimilarity(vAnchor, vA);
  const cosB = cosineSimilarity(vAnchor, vB);
  const normA = l2Norm(vA);
  const normB = l2Norm(vB);
  const deltaDot = dotB - dotA;
  const deltaCos = cosB - cosA;
  const tokAnchor = tokenCounts[0] ?? 0;
  const tokA = tokenCounts[1] ?? 0;
  const tokB = tokenCounts[2] ?? 0;

  let finding = "";
  if (probe.id === "dot-norm-inflation") {
    const dotPrefersA = dotA >= dotB;
    const cosPrefersA = cosA >= cosB;
    finding = dotPrefersA !== cosPrefersA
      ? `Dot vs Cosine flipped! dot Δ=${deltaDot.toFixed(2)}, cos Δ=${deltaCos.toFixed(3)}`
      : `‖A‖=${normA.toFixed(2)} vs ‖B‖=${normB.toFixed(2)} · dot A=${dotA.toFixed(2)} vs B=${
        dotB.toFixed(2)
      }`;
  } else if (probe.id === "512-token-survival") {
    finding = `256-capped doc (${tokA} tok) dot ${dotA.toFixed(2)} vs needle dot ${
      dotB.toFixed(2)
    } (Δ ${deltaDot >= 0 ? "+" : ""}${deltaDot.toFixed(2)})`;
  } else if (probe.id === "uncased-entity-fold") {
    finding = Math.abs(1 - cosA) < 1e-4
      ? `Exact 1.0000 collapse (do_lower_case:true) · dot ${dotA.toFixed(2)} vs Q ${
        dotB.toFixed(2)
      }`
      : `Lowercase cos ${cosA.toFixed(4)} vs question ${cosB.toFixed(4)}`;
  } else if (probe.id === "negation-exclusion") {
    finding = `Negated dot ${dotA.toFixed(2)} (cos ${cosA.toFixed(3)}) vs affirmative dot ${
      dotB.toFixed(2)
    } (cos ${cosB.toFixed(3)})`;
  } else if (probe.id === "numeric-precision") {
    finding = dotA > dotB
      ? `1000x wrong $500k outscored true $500 (dot ${dotA.toFixed(2)} > ${dotB.toFixed(2)})`
      : `True $500 led by +${(dotB - dotA).toFixed(2)} dot`;
  } else {
    finding = deltaDot >= 0
      ? `Preferred ${probe.labelB} (+${deltaDot.toFixed(2)} dot / cos ${cosB.toFixed(3)})`
      : `${probe.labelA} led (+${Math.abs(deltaDot).toFixed(2)} dot / cos ${cosA.toFixed(3)})`;
  }

  return {
    id: probe.id,
    title: probe.title,
    category: probe.category,
    dotA,
    dotB,
    cosA,
    cosB,
    normA,
    normB,
    delta: deltaDot,
    deltaCos,
    tokAnchor,
    tokA,
    tokB,
    nanCount: countNonFinite(vAnchor, vA, vB),
    finding,
  };
}

export const MULTIMODEL_PRESETS = [
  {
    id: "negation-trap-qa",
    label: "Negation & Exclusion QA",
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
    id: "redis-failover-qa",
    label: "Incident Runbook QA",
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
    id: "clinical-contraindication-qa",
    label: "Pharmacology Safety QA",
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
