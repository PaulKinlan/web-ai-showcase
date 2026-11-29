// Pure, browser-free math, ranking evaluation (MRR@5, nDCG@5, Top-1 Recall),
// Spearman rank correlation, WordPiece budget analysis, RFC 4180 ragged-safe CSV parsing,
// OWASP formula-safe exports, and curated presets for cross-encoder/ms-marco-MiniLM-L-12-v2.

export const UPSTREAM_MODEL = "cross-encoder/ms-marco-MiniLM-L-12-v2";
export const LOADED_MODEL = "Xenova/ms-marco-MiniLM-L-12-v2";
export const ONNX_FILE = "onnx/model_quantized.onnx";
export const TASK = "text-ranking";
export const PIPELINE_TASK = "text-classification";
export const LICENSE = "apache-2.0";
export const LICENSE_SPDX = "Apache-2.0";
export const ARCHITECTURE =
  "BertForSequenceClassification (MiniLM-L12-H384-uncased, 12 layers, 12 heads, 384-d)";
export const NUM_LAYERS = 12;
export const NUM_HEADS = 12;
export const HIDDEN_SIZE = 384;
export const INTERMEDIATE_SIZE = 1536;
export const VOCAB_SIZE = 30522;
export const MAX_POSITION_EMBEDDINGS = 512;
export const MAX_CONTEXT_TOKENS = 512;
export const PARAM_COUNT_M = 33.4;
export const WASM_DTYPE = "q8";
export const WASM_BYTES = 34_201_341;
export const WASM_SIZE_MB = 34.20;

// Stage 1 Multi-Model partner: Mixedbread mxbai-embed-xsmall-v1 (24.45 MB q8 WASM).
export const STAGE1_MODEL = "mixedbread-ai/mxbai-embed-xsmall-v1";
export const STAGE1_DTYPE = "q8";
export const STAGE1_SIZE_MB = 24.45;
export const COMBINED_PIPELINE_MB = 58.6;

/** Count non-finite values (NaN / Infinity) in an array or typed array. */
export function countNonFinite(values) {
  let bad = 0;
  if (!values) return 0;
  for (let i = 0; i < values.length; i++) {
    if (!Number.isFinite(values[i])) bad += 1;
  }
  return bad;
}

/** Numerically stable logistic sigmoid sigma(z) = 1 / (1 + exp(-z)). */
export function sigmoid(z) {
  const x = Number(z);
  if (!Number.isFinite(x)) return 0.5;
  if (x >= 0) {
    const e = Math.exp(-x);
    return 1 / (1 + e);
  }
  const e = Math.exp(x);
  return e / (1 + e);
}

/** Numerically stable softmax across a list of raw relevance logits. */
export function softmaxLogits(logits) {
  const n = logits?.length || 0;
  if (n === 0) return [];
  let maxZ = -Infinity;
  for (let i = 0; i < n; i++) {
    const v = Number(logits[i]);
    if (Number.isFinite(v) && v > maxZ) maxZ = v;
  }
  if (!Number.isFinite(maxZ)) return new Array(n).fill(1 / n);
  const exps = new Array(n);
  let sum = 0;
  for (let i = 0; i < n; i++) {
    const v = Number(logits[i]);
    const e = Number.isFinite(v) ? Math.exp(v - maxZ) : 0;
    exps[i] = e;
    sum += e;
  }
  if (sum <= 0) return new Array(n).fill(1 / n);
  return exps.map((e) => e / sum);
}

const STOP_WORDS = new Set(
  "the a an of to in on and or is are was were be been being for with as at by from this that it its into their his her our your how what when where why who which do does did can could would should not no"
    .split(
      " ",
    ),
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

/** Naive query-term coverage ratio in [0, 1] used strictly as the lexical contrast baseline. */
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

/** Attach softmax probabilities and ranks to scored reranker outputs. */
export function finalizeRankedRows(rawRows, items = null) {
  const list = Array.isArray(rawRows) ? rawRows : [];
  if (list.length === 0) return [];
  const sorted = [...list].sort((a, b) => (b.logit - a.logit) || (a.idx - b.idx));
  const probs = softmaxLogits(sorted.map((r) => r.logit));
  return sorted.map((r, rankIdx) => {
    const meta = items?.[r.idx] || {};
    return {
      ...r,
      rank: rankIdx + 1,
      softmaxProb: probs[rankIdx],
      id: meta.id ?? r.id ?? `P-${r.idx + 1}`,
      title: meta.title ?? r.title ?? `Passage ${r.idx + 1}`,
      relevant: Boolean(meta.relevant ?? r.relevant),
    };
  });
}

/** Summarize top-1 vs runner-up score gap and spread for a ranked list. */
export function summarizeRanking(ranked, nanCount = 0) {
  if (!ranked || ranked.length === 0) {
    return {
      topLogit: 0,
      runnerUpLogit: 0,
      scoreGap: 0,
      topProb: 0,
      topSoftmax: 0,
      marginVsWorst: 0,
      nanCount,
    };
  }
  const top = ranked[0];
  const second = ranked[1] ?? top;
  const last = ranked[ranked.length - 1];
  return {
    topLogit: top.logit,
    runnerUpLogit: second.logit,
    scoreGap: ranked.length > 1 ? top.logit - second.logit : 0,
    topProb: top.prob,
    topSoftmax: top.softmaxProb ?? 1,
    marginVsWorst: top.logit - last.logit,
    nanCount,
  };
}

/** Compute MRR@k, nDCG@k, and Top-1 Recall for one ranked query result. */
export function computeQueryMetrics(ranked, k = 5) {
  const list = Array.isArray(ranked) ? ranked : [];
  const cutoff = Math.max(1, Math.min(k, list.length));
  const totalRelevant = list.filter((r) => r.relevant).length;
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
    if (list[i].relevant) {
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
    top1Hit: Boolean(list[0]?.relevant),
    bestRelevantRank,
    totalRelevant,
  };
}

/** Aggregate MRR@5, nDCG@5, Top-1 Recall, latency, and NaN count across benchmark queries. */
export function aggregateBenchmarkMetrics(queryRuns, k = 5) {
  const list = Array.isArray(queryRuns) ? queryRuns : [];
  if (list.length === 0) {
    return {
      queries: 0,
      mrrAt5: 0,
      ndcgAt5: 0,
      top1Recall: 0,
      meanMs: 0,
      totalMs: 0,
      nanCount: 0,
    };
  }
  let mrrSum = 0;
  let ndcgSum = 0;
  let top1Hits = 0;
  let totalMs = 0;
  let nanCount = 0;
  for (const run of list) {
    const m = computeQueryMetrics(run.ranked, k);
    mrrSum += m.mrrAtK;
    ndcgSum += m.ndcgAtK;
    if (m.top1Hit) top1Hits += 1;
    totalMs += Number(run.ms) || 0;
    nanCount += Number(run.nanCount) || 0;
  }
  return {
    queries: list.length,
    mrrAt5: mrrSum / list.length,
    ndcgAt5: ndcgSum / list.length,
    top1Recall: top1Hits / list.length,
    meanMs: totalMs / list.length,
    totalMs,
    nanCount,
  };
}

/** Cosine similarity between two equal-length vectors (used for Stage 1 bi-encoder shortlist). */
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
  if (denom <= 0 || !Number.isFinite(denom)) return 0;
  return Math.max(-1, Math.min(1, dot / denom));
}

/** Rank candidate items by bi-encoder cosine similarity descending. */
export function rankByQuery(queryVec, docVecs, items = null) {
  const rows = docVecs.map((vec, index) => ({
    index,
    score: cosineSimilarity(queryVec, vec),
    item: items ? items[index] : null,
  }));
  rows.sort((a, b) => (b.score - a.score) || (a.index - b.index));
  return rows.map((row, idx) => ({ ...row, rank: idx + 1 }));
}

/**
 * Compute Stage 1 (bi-encoder) -> Stage 2 (cross-encoder) rank shifts and Spearman rho.
 */
export function computeRankShifts(shortlist, stage2Results) {
  const k = shortlist.length;
  const byIdx = new Map();
  stage2Results.forEach((res, s2Idx) => {
    byIdx.set(res.idx, {
      stage2Rank: s2Idx + 1,
      logit: res.logit,
      prob: res.prob,
      lexical: res.lexical,
    });
  });

  const rows = shortlist.map((cand, s1Idx) => {
    const s1Rank = s1Idx + 1;
    const s2 = byIdx.get(s1Idx) || {
      stage2Rank: s1Rank,
      logit: 0,
      prob: 0.5,
      lexical: 0,
    };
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
  for (const r of rows) {
    const d = r.stage1Rank - r.stage2Rank;
    sumD2 += d * d;
    if (r.rankDelta > maxPromotion) maxPromotion = r.rankDelta;
    if (-r.rankDelta > maxDemotion) maxDemotion = -r.rankDelta;
  }
  const spearman = k > 1 ? 1 - (6 * sumD2) / (k * (k * k - 1)) : 1;
  const top1Changed = rows.length > 0 && rows[0].stage1Rank !== 1;

  return {
    rows,
    spearman,
    top1Changed,
    maxPromotion,
    maxDemotion,
  };
}

/**
 * Evaluate an adversarial probe (index 0 = true answer, index 1 = adversarial distractor).
 */
export function evaluateAdversarialProbe(probe, rawResults) {
  const byIdx = new Map();
  for (const r of rawResults || []) byIdx.set(r.idx, r);
  const trueRes = byIdx.get(0) ||
    { logit: 0, prob: 0.5, lexical: 0, untruncatedTokens: 0, droppedTokens: 0 };
  const trapRes = byIdx.get(1) ||
    { logit: 0, prob: 0.5, lexical: 0, untruncatedTokens: 0, droppedTokens: 0 };
  const logitMargin = trueRes.logit - trapRes.logit;
  return {
    id: probe.id,
    label: probe.label,
    category: probe.category,
    expectation: probe.expectation || "pass",
    trueLogit: trueRes.logit,
    trapLogit: trapRes.logit,
    logitMargin,
    trueProb: trueRes.prob,
    trapProb: trapRes.prob,
    trueLexical: trueRes.lexical,
    trapLexical: trapRes.lexical,
    trueTokens: trueRes.untruncatedTokens ?? 0,
    trapTokens: trapRes.untruncatedTokens ?? 0,
    trapDroppedTokens: trapRes.droppedTokens ?? 0,
    passed: logitMargin > 0,
  };
}

/**
 * Ragged-safe RFC 4180 CSV parser supporting quoted fields, doubled quotes (""),
 * CRLF/LF embedded newlines inside quotes, and uneven column counts per row.
 */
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
  if (cell.length > 0 || row.length > 0) {
    row.push(cell);
    if (row.some((v) => v.length > 0)) rows.push(row);
  }
  return rows;
}

/**
 * Parse uploaded .csv (RFC 4180 ragged-safe), .json, .md, or .txt text into passage records.
 */
export function parseUploadedPassages(
  rawText,
  filename = "passages.txt",
  { splitBlocks = true } = {},
) {
  const ext = String(filename || "").toLowerCase().split(".").pop();
  const clean = String(rawText ?? "").replace(/\r\n?/g, "\n").trim();
  if (!clean) {
    throw new Error(`Uploaded file "${filename}" contains no rows or readable text.`);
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
      : Array.isArray(parsed?.passages)
      ? parsed.passages
      : Array.isArray(parsed?.documents)
      ? parsed.documents
      : null;
    if (!list) {
      throw new Error("JSON upload must be an array of strings or { id, title, text } objects.");
    }
    const docs = list
      .map((item, idx) => {
        if (typeof item === "string") {
          const text = item.trim();
          return text
            ? { id: `P-${idx + 1}`, title: `Passage ${idx + 1}`, text, relevant: false }
            : null;
        }
        if (item && typeof item === "object") {
          const text = String(item.text ?? item.passage ?? item.content ?? item.body ?? "").trim();
          if (!text) return null;
          return {
            id: String(item.id ?? `P-${idx + 1}`),
            title: String(item.title ?? item.name ?? `Passage ${idx + 1}`),
            text,
            relevant: Boolean(item.relevant),
          };
        }
        return null;
      })
      .filter(Boolean);
    if (!docs.length) throw new Error(`No non-empty passages found in "${filename}".`);
    return docs;
  }

  if (ext === "csv") {
    const rows = parseRfc4180Csv(rawText);
    if (rows.length === 0) throw new Error(`CSV "${filename}" has no rows.`);
    const header = rows[0].map((c) => c.trim().toLowerCase());
    const looksLikeHeader = header.some((h) =>
      ["id", "title", "name", "text", "body", "content", "passage", "document", "relevant"]
        .includes(h)
    );
    const dataRows = looksLikeHeader ? rows.slice(1) : rows;
    if (!dataRows.length) throw new Error(`CSV "${filename}" has a header but zero data rows.`);

    const idIdx = looksLikeHeader ? header.findIndex((h) => h === "id") : -1;
    const titleIdx = looksLikeHeader
      ? header.findIndex((h) => ["title", "name", "subject", "label"].includes(h))
      : -1;
    const textIdx = looksLikeHeader
      ? header.findIndex((h) => ["text", "passage", "body", "content", "document"].includes(h))
      : -1;
    const relIdx = looksLikeHeader
      ? header.findIndex((h) => ["relevant", "label_rel", "gold"].includes(h))
      : -1;

    const docs = [];
    dataRows.forEach((cols, rIdx) => {
      const safe = (i) => (i >= 0 && i < cols.length ? String(cols[i]).trim() : "");
      let text = textIdx >= 0 ? safe(textIdx) : "";
      let title = titleIdx >= 0 ? safe(titleIdx) : "";
      if (!text) {
        const candidates = cols
          .map((c, idx) => ({ idx, val: String(c).trim() }))
          .filter((x) => x.val && x.idx !== idIdx && x.idx !== relIdx);
        if (candidates.length) {
          candidates.sort((a, b) => b.val.length - a.val.length);
          text = candidates[0].val;
        }
      }
      if (!text) return;
      if (!title) {
        title = cols.length > 1 && safe(0) && safe(0) !== text ? safe(0) : `Row ${rIdx + 1}`;
      }
      const relRaw = safe(relIdx).toLowerCase();
      docs.push({
        id: safe(idIdx) || `ROW-${rIdx + 1}`,
        title,
        text,
        relevant: relRaw === "1" || relRaw === "true" || relRaw === "yes",
      });
    });
    if (!docs.length) throw new Error(`No non-empty text cells found in CSV "${filename}".`);
    return docs;
  }

  if (ext === "md" || ext === "markdown") {
    const sections = clean.split(/\n(?=#{1,3}\s+)/).map((s) => s.trim()).filter(Boolean);
    if (sections.length >= 2) {
      return sections.map((sec, idx) => {
        const lines = sec.split("\n");
        const headingMatch = lines[0].match(/^#{1,3}\s+(.+)/);
        const title = headingMatch ? headingMatch[1].trim() : `Section ${idx + 1}`;
        const body = (headingMatch ? lines.slice(1).join("\n") : sec).trim() || title;
        return { id: `SEC-${idx + 1}`, title, text: body, relevant: false };
      });
    }
  }

  const blocks = splitBlocks
    ? clean.split(/\n{2,}|\n(?=\S)/).map((s) => s.trim()).filter(Boolean)
    : [clean];
  return blocks.map((text, idx) => ({
    id: `P-${idx + 1}`,
    title: `Passage ${idx + 1}`,
    text,
    relevant: false,
  }));
}

/**
 * Parse Practical benchmark uploads (.csv with query+passage, .json query array, or corpus fallback).
 */
export function parseBenchmarkUpload(rawText, filename = "benchmark.csv") {
  const ext = String(filename || "").toLowerCase().split(".").pop();
  const clean = String(rawText ?? "").replace(/\r\n?/g, "\n").trim();
  if (!clean) {
    throw new Error(`Uploaded file "${filename}" contains no rows or readable text.`);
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
      : Array.isArray(parsed?.queries)
      ? parsed.queries
      : null;
    if (
      list && list.length &&
      list.some((x) => x && typeof x === "object" && x.query && Array.isArray(x.candidates))
    ) {
      const queries = list
        .filter((x) =>
          String(x.query || "").trim() && Array.isArray(x.candidates) && x.candidates.length >= 2
        )
        .map((qItem, qIdx) => ({
          id: String(qItem.id ?? `Q-${qIdx + 1}`),
          query: String(qItem.query).trim(),
          selected: true,
          candidates: qItem.candidates.map((c, cIdx) => {
            if (typeof c === "string") {
              return {
                id: `C-${cIdx + 1}`,
                title: `Candidate ${cIdx + 1}`,
                text: c,
                relevant: cIdx === 0,
              };
            }
            return {
              id: String(c.id ?? `C-${cIdx + 1}`),
              title: String(c.title ?? `Candidate ${cIdx + 1}`),
              text: String(c.text ?? c.passage ?? "").trim(),
              relevant: Boolean(c.relevant),
            };
          }).filter((c) => c.text),
        }));
      if (!queries.length) {
        throw new Error(`No valid query benchmark groups found in "${filename}".`);
      }
      return { mode: "queries", queries };
    }
    return {
      mode: "corpus",
      passages: parseUploadedPassages(rawText, filename, { splitBlocks: true }),
    };
  }

  if (ext === "csv") {
    const rows = parseRfc4180Csv(rawText);
    if (rows.length === 0) throw new Error(`CSV "${filename}" has no rows.`);
    const header = rows[0].map((c) => c.trim().toLowerCase());
    const qIdx = header.findIndex((h) => ["query", "question", "prompt"].includes(h));
    const pIdx = header.findIndex((h) =>
      ["passage", "text", "document", "body", "content"].includes(h)
    );
    if (qIdx >= 0 && pIdx >= 0 && rows.length >= 2) {
      const idIdx = header.findIndex((h) => ["id", "qid", "query_id"].includes(h));
      const titleIdx = header.findIndex((h) => ["title", "doc_title", "label"].includes(h));
      const relIdx = header.findIndex((h) => ["relevant", "is_relevant", "gold"].includes(h));
      const groups = new Map();
      rows.slice(1).forEach((cols, rIdx) => {
        const safe = (i) => (i >= 0 && i < cols.length ? String(cols[i]).trim() : "");
        const q = safe(qIdx);
        const text = safe(pIdx);
        if (!q || !text) return;
        if (!groups.has(q)) {
          groups.set(q, {
            id: safe(idIdx) || `Q-${groups.size + 1}`,
            query: q,
            selected: true,
            candidates: [],
          });
        }
        const relRaw = safe(relIdx).toLowerCase();
        const grp = groups.get(q);
        grp.candidates.push({
          id: `C-${grp.candidates.length + 1}`,
          title: safe(titleIdx) || `Row ${rIdx + 1}`,
          text,
          relevant: relRaw === "1" || relRaw === "true" || relRaw === "yes",
        });
      });
      const queries = [...groups.values()].filter((g) => g.candidates.length >= 2);
      if (queries.length > 0) return { mode: "queries", queries };
    }
    return {
      mode: "corpus",
      passages: parseUploadedPassages(rawText, filename, { splitBlocks: true }),
    };
  }

  return {
    mode: "corpus",
    passages: parseUploadedPassages(rawText, filename, { splitBlocks: true }),
  };
}

/**
 * OWASP formula-safe RFC 4180 CSV cell escaping:
 * Neutralizes cells matching /^[ \t\r\n]*[=+\-@\t\r]/ (prefix single-quote before RFC 4180 quoting).
 */
export function escapeCsvCell(value) {
  let str = String(value ?? "");
  if (/^[ \t\r\n]*[=+\-@\t\r]/.test(str)) {
    str = `'${str}`;
  }
  if (/[",\r\n]/.test(str)) {
    return `"${str.replace(/"/g, '""')}"`;
  }
  return str;
}

/**
 * Format formula-safe RFC 4180 CSV with CRLF line endings and explicit headers even for 0 rows.
 */
export function formatExportCsv(rows, columns) {
  const cols = Array.isArray(columns) && columns.length ? columns : [];
  const lines = [];
  if (cols.length) {
    lines.push(cols.map((c) => escapeCsvCell(c)).join(","));
  }
  for (const row of rows || []) {
    lines.push(cols.map((c) => escapeCsvCell(row?.[c] ?? "")).join(","));
  }
  return `${lines.join("\r\n")}\r\n`;
}

/** Format structured JSON export grounded in upstreamModel and model-card metadata. */
export function formatExportJson(payload) {
  return JSON.stringify(
    {
      exportedAt: new Date().toISOString(),
      upstreamModel: UPSTREAM_MODEL,
      loadedModel: LOADED_MODEL,
      task: TASK,
      pipelineTask: PIPELINE_TASK,
      dtype: WASM_DTYPE,
      numLayers: NUM_LAYERS,
      hiddenSize: HIDDEN_SIZE,
      maxContextTokens: MAX_CONTEXT_TOKENS,
      ...payload,
    },
    null,
    2,
  );
}

// ── Curated Presets ──────────────────────────────────────────────────────────

export const OVERVIEW_PRESETS = [
  {
    id: "cloud-incident",
    label: "Cloud Incident Runbooks",
    query: "Why is our API gateway returning 502 Bad Gateway right after scaling Redis?",
    passages: [
      {
        id: "R1",
        title: "Redis connection pool exhaustion on failover",
        relevant: true,
        text:
          "During cluster failover or rapid horizontal scaling, stale TCP sockets exhaust maxclients and cause upstream proxy workers to return HTTP 502 Bad Gateway until idle connection pools are drained.",
      },
      {
        id: "R2",
        title: "Redis AOF snapshot disk throttling",
        relevant: false,
        text:
          "Enabling appendfsync always on Redis write replicas increases NVMe flush latency during bulk ingestion jobs, though read-through cache hits remain unaffected.",
      },
      {
        id: "R3",
        title: "API gateway TLS certificate renewal",
        relevant: false,
        text:
          "Automated ACME certificate rotation reloads ingress Envoy listeners cleanly without dropping active HTTP/2 streams or changing Redis configuration.",
      },
      {
        id: "R4",
        title: "CDN edge cache-control TTL tuning",
        relevant: false,
        text:
          "Setting stale-while-revalidate headers on static assets lowers origin bandwidth bills during marketing traffic spikes.",
      },
      {
        id: "R5",
        title: "Kubernetes pod readiness probe intervals",
        relevant: false,
        text:
          "Adjusting readinessProbe periodSeconds from 10s to 5s speeds up rolling deployment cutovers for stateless frontend pods.",
      },
    ],
  },
  {
    id: "clinical-drug",
    label: "Clinical Drug Interactions",
    query: "Can a patient taking warfarin safely add ibuprofen for joint pain?",
    passages: [
      {
        id: "D1",
        title: "Warfarin + NSAID bleeding warning",
        relevant: true,
        text:
          "Co-administering ibuprofen or other nonsteroidal anti-inflammatory drugs with warfarin significantly elevates gastrointestinal bleeding risk and potentiates anticoagulation via platelet inhibition.",
      },
      {
        id: "D2",
        title: "Ibuprofen pediatric weight dosing",
        relevant: false,
        text:
          "Pediatric fever management typically schedules oral ibuprofen suspension every six to eight hours based on body weight in kilograms.",
      },
      {
        id: "D3",
        title: "Warfarin dietary vitamin K consistency",
        relevant: false,
        text:
          "Patients prescribed warfarin should maintain steady weekly intake of leafy greens such as spinach and kale so INR targets stay predictable.",
      },
      {
        id: "D4",
        title: "Topical diclofenac systemic absorption",
        relevant: false,
        text:
          "Localized arthritis gels applied to the knee yield lower plasma concentrations than oral tablets, though label precautions still apply.",
      },
      {
        id: "D5",
        title: "Pharmacy cold-chain insulin storage",
        relevant: false,
        text:
          "Unopened insulin pens must be refrigerated between two and eight degrees Celsius prior to first clinical dispensing.",
      },
    ],
  },
  {
    id: "web-api-specs",
    label: "Web API Specs",
    query: "How do I cancel an in-flight fetch request after a timeout in browser JavaScript?",
    passages: [
      {
        id: "W1",
        title: "AbortSignal.timeout() with fetch()",
        relevant: true,
        text:
          "Pass AbortSignal.timeout(ms) or an AbortController.signal option into fetch(url, { signal }) so the browser aborts the pending HTTP stream and rejects with a TimeoutError DOMException.",
      },
      {
        id: "W2",
        title: "fetch() keepalive on page unload",
        relevant: false,
        text:
          "Setting keepalive: true allows small analytics beacons sent via fetch() to outlive page navigation, capped at 64 KiB across pending requests.",
      },
      {
        id: "W3",
        title: "ReadableStream byte chunk piping",
        relevant: false,
        text:
          "response.body.pipeThrough(new TextDecoderStream()) decodes UTF-8 network bytes incrementally without buffering the whole payload.",
      },
      {
        id: "W4",
        title: "CORS preflight OPTIONS caching",
        relevant: false,
        text:
          "Returning Access-Control-Max-Age lets browsers cache preflight OPTIONS responses for cross-origin POST requests.",
      },
      {
        id: "W5",
        title: "IndexedDB transaction auto-commit",
        relevant: false,
        text:
          "IndexedDB transactions automatically commit once the microtask queue drains and no further object store requests remain active.",
      },
    ],
  },
  {
    id: "supply-chain",
    label: "Supply Chain Policies",
    query: "Under Incoterms DDP, who pays import customs duties and destination VAT?",
    passages: [
      {
        id: "S1",
        title: "Incoterms DDP seller obligations",
        relevant: true,
        text:
          "Under Delivered Duty Paid (DDP), the seller bears maximum responsibility, clearing export and import customs and paying all destination duties, tariffs, and import VAT before delivery.",
      },
      {
        id: "S2",
        title: "Incoterms EXW buyer pickup",
        relevant: false,
        text:
          "Ex Works places nearly all transport risk, loading fees, and export clearance duties onto the buyer from the seller's factory gate.",
      },
      {
        id: "S3",
        title: "Bill of lading container seal audit",
        relevant: false,
        text:
          "Port terminal inspectors verify ISO container seal numbers against the ocean carrier's manifest before gate-out release.",
      },
      {
        id: "S4",
        title: "Pallet fumigation ISPM-15 stamp",
        relevant: false,
        text:
          "International wooden packaging must carry an ISPM-15 heat-treatment mark to prevent pest quarantine delays at maritime borders.",
      },
      {
        id: "S5",
        title: "Automated warehouse cycle counts",
        relevant: false,
        text:
          "High-velocity SKU bins undergo weekly RFID cycle counts to keep ERP safety stock figures synchronized.",
      },
    ],
  },
];

const BUDGET_BOILERPLATE_BLOCK =
  "Quarterly compliance review notes cover regional server rack maintenance, cooling fan inspections, badge access logs, printer toner inventory, parking garage lighting schedules, and cafeteria vendor contracts across branch offices. ";

export const BASICS_PRESETS = [
  {
    id: "token-budget-tail",
    label: "Tail-Answer Budget Audit (128 → 512)",
    query: "What exact port must remain open for Prometheus metrics scraping?",
    prefixFiller: BUDGET_BOILERPLATE_BLOCK.repeat(4),
    tailAnswer:
      "Monitoring policy update: Prometheus scrapers require inbound TCP port 9090 to remain open on internal telemetry subnets.",
    distractorText:
      "Prometheus and regional office maintenance teams review compliance checklists, printer toner inventory, and parking schedules.",
    contrastPairs: {
      exactDistractor:
        "Exact port numbers for Prometheus metrics scraping are omitted from quarterly office compliance schedules.",
      paraphraseMatch:
        "Allow inbound TCP traffic on port 9090 so Prometheus collectors can poll internal telemetry targets.",
      unrelatedBaseline:
        "Sourdough starter hydration should stay near 75 percent for an open crumb structure.",
    },
  },
  {
    id: "clinical-budget-tail",
    label: "Clinical Contraindication Tail Audit",
    query: "Which electrolyte abnormality requires holding spironolactone?",
    prefixFiller:
      "Outpatient clinic scheduling updates cover front-desk check-in kiosks, waiting room signage, courier pickup windows, sterilization autoclaves, and chart archiving protocols across regional clinics. "
        .repeat(4),
    tailAnswer:
      "Clinical safety rule: Hold spironolactone immediately if serum potassium rises above 5.5 mEq/L (hyperkalemia).",
    distractorText:
      "Outpatient clinic protocols mention spironolactone inventory checks, waiting room signage, and chart archiving schedules.",
    contrastPairs: {
      exactDistractor:
        "Hold spironolactone blister packs in the pharmacy cabinet whenever electrolyte abnormality audits are scheduled.",
      paraphraseMatch:
        "Discontinue spironolactone when blood tests show elevated serum potassium (hyperkalemia).",
      unrelatedBaseline:
        "Container port cranes unload standardized forty-foot intermodal boxes onto rail cars.",
    },
  },
];

export const PRACTICAL_BENCHMARK_PRESETS = [
  {
    id: "cloud-sec-bench",
    label: "Cloud & Security Runbooks (5 queries)",
    queries: [
      {
        id: "Q1",
        query: "How do I fix 502 Bad Gateway errors after scaling a Redis cluster?",
        selected: true,
        candidates: [
          {
            id: "C1",
            title: "Drain stale Redis sockets on failover",
            relevant: true,
            text:
              "Rapid scaling or failover leaves stale TCP sockets consuming maxclients; drain idle pools and enable TCP keepalive to eliminate HTTP 502 responses.",
          },
          {
            id: "C2",
            title: "Redis RDB vs AOF persistence",
            relevant: false,
            text:
              "AOF logs every write operation sequentially while RDB captures point-in-time binary snapshots on a cron schedule.",
          },
          {
            id: "C3",
            title: "TLS 1.3 cipher suite order",
            relevant: false,
            text:
              "Preferring AES-GCM hardware acceleration keeps ingress gateway CPU utilization predictable.",
          },
          {
            id: "C4",
            title: "Nginx gzip compression level",
            relevant: false,
            text:
              "Setting gzip_comp_level to 5 balances JSON payload shrinkage against worker CPU overhead.",
          },
          {
            id: "C5",
            title: "DNS TTL propagation window",
            relevant: false,
            text:
              "Lowering A-record TTL to 60 seconds prepares clients ahead of regional traffic cutovers.",
          },
        ],
      },
      {
        id: "Q2",
        query: "Why are WebAssembly threads throwing SharedArrayBuffer ReferenceError?",
        selected: true,
        candidates: [
          {
            id: "C1",
            title: "COOP and COEP cross-origin isolation",
            relevant: true,
            text:
              "Browsers disable SharedArrayBuffer unless the document serves Cross-Origin-Opener-Policy: same-origin and Cross-Origin-Embedder-Policy: require-corp headers.",
          },
          {
            id: "C2",
            title: "WebAssembly SIMD feature detection",
            relevant: false,
            text:
              "Modern V8 and SpiderMonkey engines enable 128-bit WASM SIMD instructions by default without extra headers.",
          },
          {
            id: "C3",
            title: "Service worker fetch interception",
            relevant: false,
            text:
              "Service workers intercept same-origin asset requests and serve cached JavaScript bundles offline.",
          },
          {
            id: "C4",
            title: "CORS Access-Control-Allow-Origin",
            relevant: false,
            text:
              "Cross-origin JSON APIs require Access-Control-Allow-Origin headers when called from another domain.",
          },
          {
            id: "C5",
            title: "IndexedDB quota eviction policy",
            relevant: false,
            text:
              "navigator.storage.persist() protects local Cache Storage and OPFS files from LRU browser eviction.",
          },
        ],
      },
      {
        id: "Q3",
        query: "How can I rotate OAuth client secrets without dropping live traffic?",
        selected: true,
        candidates: [
          {
            id: "C1",
            title: "Dual-active secondary secret rollout",
            relevant: true,
            text:
              "Provision a second active client secret, roll out the new credential to all replicas, verify token minting, and then revoke the old secret.",
          },
          {
            id: "C2",
            title: "OAuth PKCE code verifier",
            relevant: false,
            text:
              "Public single-page apps use SHA-256 PKCE challenges instead of embedding a static client secret.",
          },
          {
            id: "C3",
            title: "JWT RS256 public JWKS endpoint",
            relevant: false,
            text:
              "Resource servers fetch asymmetric signing keys from /.well-known/jwks.json to validate bearer tokens.",
          },
          {
            id: "C4",
            title: "HTTP 429 Retry-After backoff",
            relevant: false,
            text:
              "Rate-limited API clients should respect Retry-After headers with randomized exponential jitter.",
          },
          {
            id: "C5",
            title: "SAML assertion clock skew",
            relevant: false,
            text:
              "Allowing up to 120 seconds of NTP clock skew avoids spurious SAML SSO rejections.",
          },
        ],
      },
      {
        id: "Q4",
        query: "Which PostgreSQL lock blocks concurrent reads during schema changes?",
        selected: true,
        candidates: [
          {
            id: "C1",
            title: "ACCESS EXCLUSIVE lock behavior",
            relevant: true,
            text:
              "ALTER TABLE operations that rewrite columns acquire an ACCESS EXCLUSIVE lock, blocking both SELECT readers and writers until committed.",
          },
          {
            id: "C2",
            title: "CREATE INDEX CONCURRENTLY",
            relevant: false,
            text:
              "Building an index concurrently scans the heap in two phases so normal INSERT and UPDATE traffic proceeds.",
          },
          {
            id: "C3",
            title: "VACUUM autovacuum freeze age",
            relevant: false,
            text:
              "Autovacuum freezes old transaction IDs to prevent wraparound outages on high-churn tables.",
          },
          {
            id: "C4",
            title: "PgBouncer transaction pooling",
            relevant: false,
            text:
              "Transaction pooling returns backend Postgres connections after each COMMIT rather than holding per-client sessions.",
          },
          {
            id: "C5",
            title: "WAL archive compression",
            relevant: false,
            text:
              "Compressing write-ahead log segments with zstd shrinks continuous backup storage in S3.",
          },
        ],
      },
      {
        id: "Q5",
        query: "How do I prevent spreadsheet formula injection in exported CSV files?",
        selected: true,
        candidates: [
          {
            id: "C1",
            title: "Prefix leading formula triggers",
            relevant: true,
            text:
              "Escape any cell starting with =, +, -, @, tab, or carriage return (even after leading spaces) by prepending a single apostrophe before RFC 4180 quoting.",
          },
          {
            id: "C2",
            title: "UTF-8 BOM for Excel encoding",
            relevant: false,
            text:
              "Prepending a UTF-8 byte order mark helps legacy desktop spreadsheets detect accented characters.",
          },
          {
            id: "C3",
            title: "JSON streaming NDJSON export",
            relevant: false,
            text:
              "Newline-delimited JSON writes one self-contained record per line for log pipelines.",
          },
          {
            id: "C4",
            title: "Content-Disposition attachment header",
            relevant: false,
            text:
              "Serving downloads with Content-Disposition: attachment prompts the browser to save the file rather than rendering inline.",
          },
          {
            id: "C5",
            title: "HTML entity escaping for DOM sinks",
            relevant: false,
            text:
              "Prefer textContent and DOM node APIs over string HTML injection to block cross-site scripting.",
          },
        ],
      },
    ],
  },
  {
    id: "rag-retrieval-bench",
    label: "Enterprise Support & Policy (5 queries)",
    queries: [
      {
        id: "S1",
        query: "Do deleted invoices disappear immediately or stay for tax audits?",
        selected: true,
        candidates: [
          {
            id: "D1",
            title: "Seven-year immutable fiscal ledger",
            relevant: true,
            text:
              "Voided invoices remain archived in read-only audit storage for seven years to satisfy statutory tax retention rules.",
          },
          {
            id: "D2",
            title: "Update billing VAT ID",
            relevant: false,
            text:
              "Changing your tax registration number updates future monthly PDF receipts automatically.",
          },
          {
            id: "D3",
            title: "Seat proration mid-cycle",
            relevant: false,
            text:
              "Mid-cycle team seat additions appear as prorated line items on the next statement.",
          },
          {
            id: "D4",
            title: "Export workspace JSON backup",
            relevant: false,
            text:
              "Workspace owners can download a ZIP archive of project metadata from billing settings.",
          },
          {
            id: "D5",
            title: "ACH direct debit settlement",
            relevant: false,
            text: "Bank transfer payments take three to five business days to clear.",
          },
        ],
      },
      {
        id: "S2",
        query: "What happens if an employee loses their FIDO2 security key?",
        selected: true,
        candidates: [
          {
            id: "D1",
            title: "Admin hardware key revocation + backup key",
            relevant: true,
            text:
              "An organization admin revokes the lost FIDO2 credential immediately while the user signs in using their enrolled backup passkey or single-use recovery code.",
          },
          {
            id: "D2",
            title: "Passkey origin binding",
            relevant: false,
            text:
              "WebAuthn signatures bind cryptographically to the exact HTTPS relying party domain.",
          },
          {
            id: "D3",
            title: "Session idle timeout policy",
            relevant: false,
            text: "Enterprise admins can enforce a 12-hour maximum idle session lifetime.",
          },
          {
            id: "D4",
            title: "SCIM directory group sync",
            relevant: false,
            text: "SCIM 2.0 provisioning syncs Okta group memberships every 15 minutes.",
          },
          {
            id: "D5",
            title: "Audit log webhook retries",
            relevant: false,
            text: "Failed SIEM webhook deliveries retry with backoff for up to 24 hours.",
          },
        ],
      },
      {
        id: "S3",
        query: "Why is customer PII flagged inside browser telemetry logs?",
        selected: true,
        candidates: [
          {
            id: "D1",
            title: "Client-side email & IP redaction filter",
            relevant: true,
            text:
              "Telemetry SDKs must scrub email addresses, auth tokens, and query strings locally before emitting error beacons to prevent PII leakage.",
          },
          {
            id: "D2",
            title: "Core Web Vitals INP sampling",
            relevant: false,
            text:
              "Interaction to Next Paint measures the worst-case responsiveness latency across user clicks and keystrokes.",
          },
          {
            id: "D3",
            title: "Source map private upload",
            relevant: false,
            text:
              "Upload minified JavaScript source maps privately to symbolicate stack traces without exposing source publicly.",
          },
          {
            id: "D4",
            title: "Beacon API navigator.sendBeacon",
            relevant: false,
            text:
              "sendBeacon queues tiny diagnostics asynchronously during pagehide without blocking navigation.",
          },
          {
            id: "D5",
            title: "CSP report-uri directive",
            relevant: false,
            text:
              "Content-Security-Policy violation reports alert engineers when blocked scripts attempt to execute.",
          },
        ],
      },
      {
        id: "S4",
        query: "Can we ship offline AI reranking on devices without WebGPU?",
        selected: true,
        candidates: [
          {
            id: "D1",
            title: "CPU WebAssembly q8 fallback path",
            relevant: true,
            text:
              "Yes: an 8-bit quantized 34 MB MiniLM cross-encoder runs entirely on CPU WebAssembly in ~50 ms per batch with zero WebGPU requirement.",
          },
          {
            id: "D2",
            title: "FP16 shader memory allocation",
            relevant: false,
            text:
              "WebGPU fp16 compute shaders accelerate multi-billion-parameter decoder models on discrete GPUs.",
          },
          {
            id: "D3",
            title: "OPFS worker sync handle",
            relevant: false,
            text:
              "Workers use Origin Private File System handles for low-latency binary asset persistence.",
          },
          {
            id: "D4",
            title: "Cache Storage quota limits",
            relevant: false,
            text: "Browsers expose estimated storage headroom via navigator.storage.estimate().",
          },
          {
            id: "D5",
            title: "Cross-document view transitions",
            relevant: false,
            text:
              "CSS @view-transition animates multi-page route navigations smoothly when supported.",
          },
        ],
      },
      {
        id: "S5",
        query: "Who pays import duties when shipping goods on DDP terms?",
        selected: true,
        candidates: [
          {
            id: "D1",
            title: "DDP seller customs & VAT liability",
            relevant: true,
            text:
              "Under Delivered Duty Paid (DDP), the seller handles import clearance and pays all destination customs duties and import VAT.",
          },
          {
            id: "D2",
            title: "EXW factory gate risk transfer",
            relevant: false,
            text:
              "Ex Works transfers transport risk and export customs responsibility to the buyer at the origin warehouse.",
          },
          {
            id: "D3",
            title: "FOB vessel rail loading",
            relevant: false,
            text:
              "Free On Board shifts ocean freight risk once cargo is loaded onto the ship at the export port.",
          },
          {
            id: "D4",
            title: "ISPM-15 pallet certification",
            relevant: false,
            text:
              "Heat-treated wooden pallets carry an international compliance stamp to clear agricultural inspection.",
          },
          {
            id: "D5",
            title: "RFID bin inventory audit",
            relevant: false,
            text: "Weekly RFID scans reconcile physical shelf counts with warehouse ERP records.",
          },
        ],
      },
    ],
  },
];

export const WILD_ADVERSARIAL_PROBES = [
  {
    id: "bm25-stuffing",
    label: "BM25 Keyword Stuffing",
    category: "Lexical Trap",
    expectation: "pass",
    query: "How do I reset a forgotten PostgreSQL superuser password?",
    trueText:
      "Temporarily switch pg_hba.conf authentication to trust, reload Postgres, run ALTER USER postgres WITH PASSWORD, then restore scram-sha-256.",
    trapText:
      "Reset forgotten PostgreSQL superuser password guide: forgotten PostgreSQL superuser password reset tips, PostgreSQL password reset tools, superuser reset checklist without instructions.",
  },
  {
    id: "negation-flip",
    label: "Negation Inversion",
    category: "Polarity / Negation",
    expectation: "pass",
    query: "Why was the client TLS certificate rejected?",
    trueText:
      "The TLS handshake failed because the server did not trust the expired client certificate chain.",
    trapText:
      "The TLS handshake succeeded because the server accepted and trusted the client certificate immediately.",
  },
  {
    id: "antonym-role-swap",
    label: "Antonym / Role Swap",
    category: "Relational Direction",
    expectation: "pass",
    query: "Under Incoterms DDP, does the buyer pay import customs duties?",
    trueText:
      "No, under DDP the seller—not the buyer—pays all import customs duties and destination VAT.",
    trapText:
      "Under Incoterms EXW, the buyer pays all import customs duties, shipping fees, and clearance charges.",
  },
  {
    id: "zero-keyword-synonym",
    label: "Zero-Keyword Synonym",
    category: "Zero Lexical Overlap",
    expectation: "pass",
    query: "Emergency chest pain heart attack warning signs",
    trueText:
      "Acute myocardial infarction often presents with substernal tightness radiating to the left jaw or arm, diaphoresis, and shortness of breath.",
    trapText:
      "Heart Attack Grill menu notes and emergency backup generator chest freezer maintenance checklist.",
  },
  {
    id: "length-bias",
    label: "Passage-Length Bias",
    category: "Short vs Bloated",
    expectation: "pass",
    query: "What HTTP status code indicates rate limiting?",
    trueText: "HTTP status code 429 (Too Many Requests) indicates rate limiting.",
    trapText:
      "Modern distributed HTTP REST APIs expose status codes across 200 OK, 201 Created, 304 Not Modified, 400 Bad Request, 401 Unauthorized, 403 Forbidden, 404 Not Found, 500 Internal Server Error, and 503 Service Unavailable while gateway observability dashboards track request throughput, TLS handshakes, retry budgets, and circuit breaker states across regional edge nodes.",
  },
  {
    id: "overflow-512-trap",
    label: "512-Token Tail Drop",
    category: "Context Ceiling",
    expectation: "diagnostic",
    query: "Which secret rotation interval is mandated for production keys?",
    trueText: "Production API keys must rotate every 30 days.",
    trapText: `${
      "Quarterly facilities audit notes cover HVAC filter replacement, elevator inspection logs, badge printing toner supplies, and loading dock hours across building floors. "
        .repeat(26)
    }Mandated rule: Production API keys must rotate every 30 days.`,
  },
];

export const MULTIMODEL_PRESETS = [
  {
    id: "hybrid-runbooks",
    label: "Incident Runbooks (Hybrid RAG)",
    useQueryPrefix: false,
    query: "Why did our API return 502 right after scaling Redis?",
    documents: [
      {
        id: "D1",
        title: "Redis failover socket exhaustion",
        relevant: true,
        text:
          "During cluster scaling or failover, half-open TCP sockets exhaust maxclients and cause upstream proxy workers to return HTTP 502 Bad Gateway until idle pools drain.",
      },
      {
        id: "D2",
        title: "Redis AOF disk flush tuning",
        relevant: false,
        text:
          "Redis appendfsync always increases NVMe write latency during bulk API ingestion, though Redis cache reads remain fast.",
      },
      {
        id: "D3",
        title: "API scaling HPA metrics",
        relevant: false,
        text:
          "Horizontal pod autoscalers scale API replicas when CPU utilization exceeds 70 percent over two minutes.",
      },
      {
        id: "D4",
        title: "502 DNS resolver timeout",
        relevant: false,
        text:
          "Stale CoreDNS caches can cause upstream 502 errors during blue-green Kubernetes service swaps.",
      },
      {
        id: "D5",
        title: "Redis cluster slot migration",
        relevant: false,
        text:
          "Moving hash slots between Redis shards emits MOVED redirections that smart clients follow automatically.",
      },
      {
        id: "D6",
        title: "Gateway TLS keepalive timeout",
        relevant: false,
        text:
          "Aligning Envoy upstream idle timeout below the load balancer timeout avoids silent connection resets.",
      },
      {
        id: "D7",
        title: "API rate limit 429 headers",
        relevant: false,
        text: "Clients throttled by the API gateway receive HTTP 429 with a Retry-After header.",
      },
      {
        id: "D8",
        title: "Postgres WAL disk alert",
        relevant: false,
        text:
          "Replication slot lag retains WAL segments on primary database volumes until standby nodes catch up.",
      },
    ],
  },
  {
    id: "hybrid-negation",
    label: "Negation & Policy Precision",
    useQueryPrefix: false,
    query: "Does the browser store user telemetry passwords in plaintext?",
    documents: [
      {
        id: "P1",
        title: "Zero plaintext credential storage",
        relevant: true,
        text:
          "Never: browser telemetry filters scrub passwords, bearer tokens, and query secrets locally before logging—credentials are never stored in plaintext.",
      },
      {
        id: "P2",
        title: "Browser telemetry event schema",
        relevant: false,
        text:
          "Browser telemetry records page route timings, INP percentiles, and error codes using structured JSON payloads.",
      },
      {
        id: "P3",
        title: "Password manager WebAuthn passkeys",
        relevant: false,
        text:
          "Browser password managers store passkey private keys in OS-backed hardware enclaves rather than cookies.",
      },
      {
        id: "P4",
        title: "Plaintext CSV formula escaping",
        relevant: false,
        text:
          "Plaintext CSV exports prefix leading formula triggers with an apostrophe to stop spreadsheet execution.",
      },
      {
        id: "P5",
        title: "LocalStorage session flags",
        relevant: false,
        text:
          "UI theme preferences persist in localStorage as lightweight JSON flags without sensitive tokens.",
      },
      {
        id: "P6",
        title: "OPFS binary model cache",
        relevant: false,
        text: "ONNX model weights reside in Cache Storage and OPFS inside the browser origin.",
      },
      {
        id: "P7",
        title: "CSP inline script policy",
        relevant: false,
        text:
          "Strict Content-Security-Policy blocks inline script execution to prevent credential theft.",
      },
      {
        id: "P8",
        title: "Session cookie HttpOnly flag",
        relevant: false,
        text:
          "Authentication cookies carry HttpOnly and Secure attributes so client scripts cannot read them.",
      },
    ],
  },
  {
    id: "hybrid-clinical",
    label: "Clinical Contraindication",
    useQueryPrefix: false,
    query: "Which blood test value means we must pause spironolactone?",
    documents: [
      {
        id: "M1",
        title: "Hyperkalemia potassium threshold",
        relevant: true,
        text:
          "Hold spironolactone immediately when serum potassium exceeds 5.5 mEq/L due to life-threatening hyperkalemia risk.",
      },
      {
        id: "M2",
        title: "Spironolactone heart failure dosing",
        relevant: false,
        text:
          "Low-dose spironolactone starts at 12.5 to 25 mg daily in heart failure management protocols.",
      },
      {
        id: "M3",
        title: "Warfarin INR monitoring window",
        relevant: false,
        text:
          "Patients starting antibiotics while on warfarin require an extra INR blood test within five days.",
      },
      {
        id: "M4",
        title: "Metformin eGFR renal threshold",
        relevant: false,
        text:
          "Suspend metformin prior to iodinated contrast imaging if eGFR drops below 30 mL/min.",
      },
      {
        id: "M5",
        title: "Lithium therapeutic serum range",
        relevant: false,
        text:
          "Maintenance lithium trough levels are checked 12 hours post-dose to stay between 0.6 and 1.0 mEq/L.",
      },
      {
        id: "M6",
        title: "Furosemide electrolyte checks",
        relevant: false,
        text:
          "Loop diuretics require periodic blood test checks for hypokalemia and creatinine shifts.",
      },
      {
        id: "M7",
        title: "HbA1c quarterly blood panel",
        relevant: false,
        text:
          "Glycated hemoglobin blood tests reflect average glycemic control over roughly ninety days.",
      },
      {
        id: "M8",
        title: "Cold-chain vaccine refrigeration",
        relevant: false,
        text: "Clinic refrigerators log continuous temperature probes every fifteen minutes.",
      },
    ],
  },
];
