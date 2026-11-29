// Pure, side-effect-free extractive QA + SQuAD v2 [CLS] abstention logic, multilingual
// XQuAD/MLQA calibration sweeps, RFC 4180 CSV/JSON batch parser, sentence coverage heat-map,
// multilingual-e5-small Stage 1 ranking + Stage 2 open-book aggregation, and formula-safe exports
// for mDeBERTa-v3-base SQuAD2.
//
// Upstream model: timpal0l/mdeberta-v3-base-squad2 (MIT, 12-layer DeBERTa-v3, 251k SPM vocab, 80.88 EM / 84.01 F1)
// Loaded ONNX:    onnx-community/mdeberta-v3-base-squad2-ONNX (onnx/model_quantized.onnx 317.13 MB + tokenizer.json 16.32 MB = 333.45 MB q8)
// Multi-model S1: Xenova/multilingual-e5-small (MIT, 118 MB q8, 384-d XLM-R multilingual embeddings)

export const UPSTREAM_REPO = "timpal0l/mdeberta-v3-base-squad2";
export const MODEL_REPO = "onnx-community/mdeberta-v3-base-squad2-ONNX";
export const MODEL_FILE = "onnx/model_quantized.onnx";
export const MODEL_BYTES = 333_451_362;
export const MODEL_SIZE_MB = 333.45;
export const MODEL_DTYPE = "q8";
export const LICENSE_SPDX = "MIT";
export const MODEL_TYPE = "deberta-v2";
export const ARCHITECTURE = "DebertaV2ForQuestionAnswering";
export const NUM_LAYERS = 12;
export const NUM_HEADS = 12;
export const HIDDEN_SIZE = 768;
export const INTERMEDIATE_SIZE = 3072;
export const VOCAB_SIZE = 251_000;
export const POSITION_BUCKETS = 256;
export const MAX_SEQ_LENGTH = 512;
export const MAX_SPAN_TOKENS = 36;
export const DEFAULT_TOPK = 5;
export const DEFAULT_ABSTENTION_THRESHOLD = 0.25;

// Stage 1 Multi-Model cross-lingual retriever (reusing ../multilingual-e5-small/worker.js)
export const E5_REPO = "Xenova/multilingual-e5-small";
export const E5_UPSTREAM = "intfloat/multilingual-e5-small";
export const E5_SIZE_MB = 118;
export const E5_DTYPE = "q8";
export const E5_DIM = 384;
export const E5_LICENSE = "MIT";

export function clampNumber(value, min, max, fallback = min) {
  const n = Number(value);
  if (!Number.isFinite(n)) return fallback;
  return Math.min(max, Math.max(min, n));
}

/** Count NaN or ±Infinity entries across one or more numeric iterables. */
export function countNonFinite(...arrays) {
  let count = 0;
  for (const arr of arrays) {
    if (!arr) continue;
    for (let i = 0; i < arr.length; i++) {
      if (!Number.isFinite(arr[i])) count++;
    }
  }
  return count;
}

/**
 * Numerically stable softmax over an explicit list of valid token indices
 * (for SQuAD v2 DeBERTa-v2: [0, ctxStart, ..., ctxEnd], where index 0 is [CLS] null/no-answer).
 */
export function softmaxOverIndices(logits, indices) {
  const probs = new Float64Array(logits.length);
  if (!indices || indices.length === 0) return probs;
  let maxVal = -Infinity;
  for (let k = 0; k < indices.length; k++) {
    const idx = indices[k];
    const v = Number(logits[idx]);
    if (Number.isFinite(v) && v > maxVal) maxVal = v;
  }
  if (!Number.isFinite(maxVal)) return probs;
  let sum = 0;
  for (let k = 0; k < indices.length; k++) {
    const idx = indices[k];
    const v = Number(logits[idx]);
    const e = Number.isFinite(v) ? Math.exp(v - maxVal) : 0;
    probs[idx] = e;
    sum += e;
  }
  const denom = sum || 1;
  for (let k = 0; k < indices.length; k++) {
    const idx = indices[k];
    probs[idx] /= denom;
  }
  return probs;
}

/**
 * Find the context token range [ctxStart, ctxEnd] in a DeBERTa-v2 SentencePiece sequence:
 *   [CLS] question [SEP] context [SEP]
 * Uses token_type_ids (1 for context tokens, excluding trailing [SEP]) when available,
 * and falls back to [SEP] delimiter positions cleanly.
 */
export function findContextTokenRange(tokenIds, sepTokenId = 2, tokenTypeIds = null) {
  const sepIdx = [];
  for (let i = 0; i < tokenIds.length; i++) {
    if (tokenIds[i] === sepTokenId) sepIdx.push(i);
  }
  if (Array.isArray(tokenTypeIds) && tokenTypeIds.length === tokenIds.length) {
    let firstOne = -1;
    let lastOne = -1;
    for (let i = 0; i < tokenTypeIds.length; i++) {
      if (tokenTypeIds[i] === 1 && tokenIds[i] !== sepTokenId) {
        if (firstOne < 0) firstOne = i;
        lastOne = i;
      }
    }
    if (firstOne >= 0 && lastOne >= firstOne) {
      return { ctxStart: firstOne, ctxEnd: lastOne, sepIdx };
    }
  }
  if (sepIdx.length >= 3) {
    return {
      ctxStart: sepIdx[1] + 1,
      ctxEnd: sepIdx[sepIdx.length - 1] - 1,
      sepIdx,
    };
  }
  if (sepIdx.length === 2) {
    return {
      ctxStart: sepIdx[0] + 1,
      ctxEnd: sepIdx[1] - 1,
      sepIdx,
    };
  }
  return {
    ctxStart: Math.min(1, tokenIds.length - 1),
    ctxEnd: Math.max(0, tokenIds.length - 1),
    sepIdx,
  };
}

/**
 * Locate an extracted answer span inside the original context string, trimming SentencePiece
 * leading/trailing spaces and falling back to case-insensitive and whitespace-collapsed matching
 * so UTF-16 character offsets [start, end) align with multilingual passages.
 */
export function locateSpanInContext(context, rawAnswer, preferredFrom = 0) {
  const ctx = String(context ?? "");
  const raw = String(rawAnswer ?? "");
  const trimmed = raw.trim();
  if (!trimmed || !ctx) {
    return { answer: trimmed, rawAnswer: raw, start: -1, end: -1, located: false };
  }

  const from = Math.max(0, Math.min(preferredFrom, ctx.length));
  let idx = ctx.indexOf(trimmed, from);
  if (idx < 0 && from > 0) idx = ctx.indexOf(trimmed);
  if (idx >= 0) {
    return {
      answer: ctx.slice(idx, idx + trimmed.length),
      rawAnswer: raw,
      start: idx,
      end: idx + trimmed.length,
      located: true,
    };
  }

  const lowerCtx = ctx.toLowerCase();
  const lowerTrim = trimmed.toLowerCase();
  idx = lowerCtx.indexOf(lowerTrim, from);
  if (idx < 0 && from > 0) idx = lowerCtx.indexOf(lowerTrim);
  if (idx >= 0) {
    return {
      answer: ctx.slice(idx, idx + trimmed.length),
      rawAnswer: raw,
      start: idx,
      end: idx + trimmed.length,
      located: true,
    };
  }

  // Whitespace-collapsed scan (handles SentencePiece CJK spacing or multi-line breaks)
  const noWsNeedle = lowerTrim.replace(/\s+/g, "");
  if (noWsNeedle) {
    const mapIdx = [];
    let stripped = "";
    for (let k = 0; k < ctx.length; k++) {
      if (!/\s/.test(ctx[k])) {
        mapIdx.push(k);
        stripped += ctx[k].toLowerCase();
      }
    }
    const pos = stripped.indexOf(noWsNeedle);
    if (pos >= 0) {
      const start = mapIdx[pos];
      const end = mapIdx[pos + noWsNeedle.length - 1] + 1;
      return {
        answer: ctx.slice(start, end),
        rawAnswer: raw,
        start,
        end,
        located: true,
      };
    }
  }

  return { answer: trimmed, rawAnswer: raw, start: -1, end: -1, located: false };
}

/**
 * Decide SQuAD v2 answer vs honest abstention using the user-adjustable confidence threshold
 * clamped over [0, 1] (supporting τ = 0.00 and τ = 1.00 without falsy fallback)
 * alongside the model's exact [CLS] null probability P_start([CLS]) * P_end([CLS]).
 */
export function decideAbstention(
  topSpanScore,
  nullProb,
  threshold = DEFAULT_ABSTENTION_THRESHOLD,
) {
  const score = Number.isFinite(topSpanScore) ? Math.max(0, topSpanScore) : 0;
  const pNull = Number.isFinite(nullProb) ? clampNumber(nullProb, 0, 1, 0) : 0;
  const rawT = Number(threshold);
  const t = Number.isFinite(rawT) ? Math.min(1, Math.max(0, rawT)) : DEFAULT_ABSTENTION_THRESHOLD;
  const abstained = score < t;
  const confidenceMargin = score - pNull;
  const verdict = abstained ? "ABSTAINED (not stated in passage)" : "ANSWERED (grounded span)";
  const reason = abstained
    ? `Top span score ${(score * 100).toFixed(2)}% is below threshold ${
      (t * 100).toFixed(0)
    }% (null P([CLS]) ${(pNull * 100).toFixed(2)}%).`
    : `Top span score ${(score * 100).toFixed(2)}% meets threshold ${
      (t * 100).toFixed(0)
    }% (null P([CLS]) ${(pNull * 100).toFixed(2)}%).`;
  return {
    abstained,
    verdict,
    reason,
    threshold: t,
    topSpanScore: score,
    nullProb: pNull,
    confidenceMargin,
  };
}

/**
 * Split context into pure segments for safe zero-innerHTML DOM highlighting with TextNodes + <mark>.
 */
export function segmentContextBySpan(context, start, end) {
  const text = String(context ?? "");
  if (!text) return [];
  if (
    !Number.isInteger(start) ||
    !Number.isInteger(end) ||
    start < 0 ||
    end <= start ||
    end > text.length
  ) {
    return [{ text, highlighted: false }];
  }
  const segments = [];
  if (start > 0) segments.push({ text: text.slice(0, start), highlighted: false });
  segments.push({ text: text.slice(start, end), highlighted: true });
  if (end < text.length) segments.push({ text: text.slice(end), highlighted: false });
  return segments;
}

/**
 * Split a passage into sentences (supporting Latin + CJK punctuation) while preserving exact
 * UTF-16 character offsets [start, end) in the source text.
 */
export function splitSentencesWithOffsets(context) {
  const text = String(context ?? "");
  if (!text.trim()) return [];
  const sentences = [];
  const regex = /[^.!?。！？\n]+(?:[。！？]+|[.!?]+(?=\s|$)|(?=\n|$))/g;
  let match;
  let index = 0;
  while ((match = regex.exec(text)) !== null) {
    const raw = match[0];
    const leadTrim = raw.length - raw.trimStart().length;
    const trimmed = raw.trim();
    if (!trimmed) continue;
    const start = match.index + leadTrim;
    const end = start + trimmed.length;
    sentences.push({ index: index++, text: trimmed, start, end });
  }
  if (!sentences.length && text.trim()) {
    const lead = text.length - text.trimStart().length;
    const trimmed = text.trim();
    sentences.push({ index: 0, text: trimmed, start: lead, end: lead + trimmed.length });
  }
  return sentences;
}

/** Compute sentence-level evidence coverage heat-map from a list of QA outputs. */
export function computeSentenceCoverage(
  sentences,
  qaResults,
  threshold = DEFAULT_ABSTENTION_THRESHOLD,
) {
  const t = clampNumber(threshold, 0, 1, DEFAULT_ABSTENTION_THRESHOLD);
  const rows = sentences.map((s) => ({
    ...s,
    hits: 0,
    maxScore: 0,
    questions: [],
    spans: [],
  }));

  let answeredCount = 0;
  let abstainedCount = 0;

  for (const r of qaResults || []) {
    const score = Number(r?.topScore ?? r?.score ?? 0);
    const start = Number.isInteger(r?.start) ? r.start : -1;
    const end = Number.isInteger(r?.end) ? r.end : -1;
    if (score < t || start < 0 || end <= start) {
      abstainedCount++;
      continue;
    }
    answeredCount++;
    for (const row of rows) {
      if (start < row.end && end > row.start) {
        row.hits++;
        if (score > row.maxScore) row.maxScore = score;
        if (r.question) row.questions.push(r.question);
        if (r.answer) row.spans.push(r.answer);
      }
    }
  }

  const citedSentenceCount = rows.filter((r) => r.hits > 0).length;
  const maxHits = rows.reduce((m, r) => Math.max(m, r.hits), 0);
  const coverageRatio = rows.length ? citedSentenceCount / rows.length : 0;

  return {
    sentences: rows,
    totalSentences: rows.length,
    citedSentenceCount,
    uncitedSentenceCount: rows.length - citedSentenceCount,
    coverageRatio,
    maxHits,
    answeredCount,
    abstainedCount,
  };
}

/**
 * Sweep abstention thresholds [0.00..1.00] over labeled answerable + unanswerable QA runs
 * to plot mDeBERTa-v3's live abstention calibration curve (accuracy, hallucination rate, FN).
 */
export function computeCalibrationCurve(samples, steps = 21) {
  const list = Array.isArray(samples) ? samples : [];
  const count = Math.max(5, Math.min(101, Math.floor(steps)));
  const points = [];
  let bestPoint = null;

  for (let i = 0; i < count; i++) {
    const threshold = Number((i / (count - 1)).toFixed(4));
    let tp = 0;
    let fn = 0;
    let fp = 0;
    let tn = 0;

    for (const s of list) {
      const predictedAnswer = Number(s.topScore ?? 0) >= threshold;
      const isAnswerable = Boolean(s.answerable);
      if (isAnswerable && predictedAnswer) tp++;
      else if (isAnswerable && !predictedAnswer) fn++;
      else if (!isAnswerable && predictedAnswer) fp++;
      else tn++;
    }

    const total = list.length || 1;
    const accuracy = (tp + tn) / total;
    const precision = tp + fp > 0 ? tp / (tp + fp) : 1;
    const recall = tp + fn > 0 ? tp / (tp + fn) : 1;
    const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;
    const unanswerableTotal = fp + tn;
    const answerableTotal = tp + fn;
    const hallucinationRate = unanswerableTotal > 0 ? fp / unanswerableTotal : 0;
    const falseAbstentionRate = answerableTotal > 0 ? fn / answerableTotal : 0;
    const abstentionRecall = unanswerableTotal > 0 ? tn / unanswerableTotal : 1;

    const pt = {
      threshold,
      tp,
      fn,
      fp,
      tn,
      accuracy,
      precision,
      recall,
      f1,
      hallucinationRate,
      falseAbstentionRate,
      abstentionRecall,
    };
    points.push(pt);

    if (
      !bestPoint ||
      pt.accuracy > bestPoint.accuracy ||
      (pt.accuracy === bestPoint.accuracy && pt.hallucinationRate < bestPoint.hallucinationRate)
    ) {
      bestPoint = pt;
    }
  }

  return { points, bestPoint };
}

/** Parse RFC 4180 CSV text into an array of string row arrays. */
export function parseCsvRows(text) {
  const src = String(text ?? "").replace(/^\uFEFF/, "").replace(/\r\n?/g, "\n");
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
          i++;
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
    } else if (ch === "\n") {
      row.push(cell);
      if (row.some((c) => c.trim() !== "")) rows.push(row);
      row = [];
      cell = "";
    } else {
      cell += ch;
    }
  }
  if (cell.length > 0 || row.length > 0) {
    row.push(cell);
    if (row.some((c) => c.trim() !== "")) rows.push(row);
  }
  return rows;
}

/**
 * Parse uploaded Practical batch QA input (.csv, .json, or plain text document) cleanly.
 * Returns { kind: "batch-pairs" | "document", items?, documentText?, title? }.
 */
export function parseUploadedAuditInput(filename, rawText, fallbackContext = "") {
  const name = String(filename ?? "uploaded.txt").trim();
  const text = String(rawText ?? "").replace(/^\uFEFF/, "").trim();
  if (!text) throw new Error(`File “${name}” is empty.`);

  const lower = name.toLowerCase();
  if (lower.endsWith(".json")) {
    const parsed = JSON.parse(text);
    const list = Array.isArray(parsed)
      ? parsed
      : Array.isArray(parsed?.items)
      ? parsed.items
      : Array.isArray(parsed?.fields)
      ? parsed.fields
      : null;
    if (!list || !list.length) {
      throw new Error(
        `JSON file “${name}” must contain a non-empty array (or { items / fields: [...] }) with question strings.`,
      );
    }
    const docFallback = typeof parsed?.context === "string"
      ? parsed.context
      : typeof parsed?.document === "string"
      ? parsed.document
      : fallbackContext;
    const items = list.map((row, idx) => {
      const question = String(row?.question ?? row?.q ?? "").trim();
      const context = String(row?.context ?? row?.passage ?? docFallback ?? "").trim();
      const label = String(row?.label ?? row?.field ?? row?.id ?? `Item ${idx + 1}`).trim();
      if (!question) {
        throw new Error(`JSON entry #${idx + 1} in “${name}” is missing a question.`);
      }
      return { id: String(row?.id ?? `json-${idx + 1}`), label, question, context };
    });
    return {
      kind: "batch-pairs",
      title: name,
      documentText: docFallback || items[0].context,
      items,
    };
  }

  if (lower.endsWith(".csv")) {
    const rows = parseCsvRows(text);
    if (rows.length < 2) {
      throw new Error(`CSV file “${name}” must include a header row and at least one data row.`);
    }
    const headers = rows[0].map((h) => h.trim().toLowerCase());
    const qIdx = headers.findIndex((h) => ["question", "query", "q", "prompt"].includes(h));
    if (qIdx < 0) {
      throw new Error(`CSV file “${name}” needs a “question” column.`);
    }
    const cIdx = headers.findIndex((h) => ["context", "passage", "document", "text"].includes(h));
    const lIdx = headers.findIndex((h) => ["label", "field", "id", "title"].includes(h));
    const items = [];
    for (let i = 1; i < rows.length; i++) {
      const r = rows[i];
      const question = String(r[qIdx] ?? "").trim();
      if (!question) continue;
      const context = String((cIdx >= 0 ? r[cIdx] : "") || fallbackContext).trim();
      const label = String((lIdx >= 0 ? r[lIdx] : "") || `Row ${i}`).trim();
      items.push({ id: `csv-${i}`, label, question, context });
    }
    if (!items.length) {
      throw new Error(`CSV file “${name}” had no non-empty question rows.`);
    }
    return {
      kind: "batch-pairs",
      title: name,
      documentText: items[0].context || fallbackContext,
      items,
    };
  }

  return { kind: "document", title: name, documentText: text };
}

/** Cosine similarity between two numeric vectors (dot product when L2-normalized). */
export function cosineSimilarity(a, b) {
  if (!a || !b || a.length !== b.length || a.length === 0) return 0;
  let dot = 0;
  let na = 0;
  let nb = 0;
  for (let i = 0; i < a.length; i++) {
    const va = Number(a[i]);
    const vb = Number(b[i]);
    dot += va * vb;
    na += va * va;
    nb += vb * vb;
  }
  const denom = Math.sqrt(na) * Math.sqrt(nb);
  return denom > 0 ? dot / denom : 0;
}

/**
 * Rank passages by Stage 1 multilingual-e5-small cosine similarity against the query vector.
 * (multilingual-e5-small worker produces L2-normalized 384-d vectors with query:/passage: prefixes).
 */
export function rankPassagesByQuery(queryVec, docs, docEmbeddings, topK = 3) {
  const scored = (docs || []).map((doc, idx) => ({
    ...doc,
    docIndex: idx,
    similarity: cosineSimilarity(queryVec, docEmbeddings[idx]),
  }));
  scored.sort((a, b) => b.similarity - a.similarity);
  const k = Math.max(1, Math.min(scored.length, Math.floor(Number(topK) || 3)));
  return {
    allRanked: scored,
    topDocs: scored.slice(0, k),
  };
}

/**
 * Aggregate Stage 1 multilingual-e5-small rankings + Stage 2 mDeBERTa-v3-base-squad2 readings
 * across retrieved passages. Selects the highest-confidence grounded span, or abstains corpus-wide.
 */
export function aggregateOpenBookResults(
  topDocs,
  qaResults,
  threshold = DEFAULT_ABSTENTION_THRESHOLD,
) {
  const t = clampNumber(threshold, 0, 1, DEFAULT_ABSTENTION_THRESHOLD);
  const combined = (topDocs || []).map((doc, idx) => {
    const qa = qaResults?.[idx] || {};
    const topAns = qa.answers?.[0] || null;
    const spanScore = Number(topAns?.score ?? qa.topScore ?? 0);
    const nullProb = Number(qa.nullProb ?? 0);
    const decision = decideAbstention(spanScore, nullProb, t);
    return {
      docId: doc.id,
      title: doc.title,
      lang: doc.lang || "",
      category: doc.category || "",
      text: doc.text,
      similarity: doc.similarity,
      answer: decision.abstained ? "" : (topAns?.answer ?? ""),
      rawTopCandidate: topAns?.answer ?? "",
      start: topAns?.start ?? -1,
      end: topAns?.end ?? -1,
      spanScore,
      nullProb,
      abstained: decision.abstained,
      verdict: decision.verdict,
      ms: qa.ms ?? 0,
      nanCount: qa.nanCount ?? 0,
    };
  });

  const answered = combined
    .filter((r) => !r.abstained && r.answer)
    .sort((a, b) => b.spanScore - a.spanScore || b.similarity - a.similarity);

  const winner = answered[0] || null;
  const corpusAbstained = !winner;

  return {
    rows: combined,
    winner,
    corpusAbstained,
    threshold: t,
    answeredDocCount: answered.length,
    abstainedDocCount: combined.length - answered.length,
    totalNanCount: combined.reduce((s, r) => s + (r.nanCount || 0), 0),
  };
}

/**
 * OWASP formula-safe RFC 4180 CSV cell escaping. Neutralizes leading =, +, -, @, \t, \r, \n
 * (including after leading whitespace/newlines) to prevent spreadsheet formula injection.
 */
export function escapeCsvCell(value) {
  let s = String(value ?? "");
  if (/^[\s\t\r\n]*[=+\-@]/.test(s) || /^[\t\r\n]/.test(s)) {
    s = `'${s}`;
  }
  if (/[",\r\n]/.test(s)) {
    return `"${s.replace(/"/g, '""')}"`;
  }
  return s;
}

/** Format Practical Batch Audit results into formula-safe RFC 4180 CSV. */
export function formatAuditCsv(rows, meta = {}) {
  const header = [
    "field",
    "question",
    "status",
    "extracted_value",
    "span_score",
    "null_prob",
    "char_start",
    "char_end",
    "threshold",
    "upstream_model",
    "model_repo",
    "license",
  ];
  const lines = [header.join(",")];
  for (const r of rows || []) {
    lines.push(
      [
        r.label || "",
        r.question || "",
        r.abstained ? "ABSTAINED" : "ANSWERED",
        r.abstained ? "" : (r.answer || ""),
        Number(r.spanScore ?? 0).toFixed(6),
        Number(r.nullProb ?? 0).toFixed(6),
        r.abstained ? "" : (r.start ?? ""),
        r.abstained ? "" : (r.end ?? ""),
        Number(meta.threshold ?? DEFAULT_ABSTENTION_THRESHOLD).toFixed(2),
        meta.upstreamModel || UPSTREAM_REPO,
        meta.modelRepo || MODEL_REPO,
        meta.license || LICENSE_SPDX,
      ]
        .map(escapeCsvCell)
        .join(","),
    );
  }
  return `${lines.join("\r\n")}\r\n`;
}

/** Format Practical Batch Audit snapshot into structured JSON with upstreamModel metadata. */
export function formatAuditJson(rows, meta = {}) {
  return JSON.stringify(
    {
      upstreamModel: meta.upstreamModel || UPSTREAM_REPO,
      modelRepo: meta.modelRepo || MODEL_REPO,
      license: meta.license || LICENSE_SPDX,
      dtype: MODEL_DTYPE,
      threshold: Number(meta.threshold ?? DEFAULT_ABSTENTION_THRESHOLD),
      documentTitle: meta.documentTitle || "Custom multilingual document",
      documentLengthChars: Number(meta.documentLengthChars ?? 0),
      exportedAt: meta.exportedAt || new Date().toISOString(),
      fields: (rows || []).map((r) => ({
        field: r.label || "",
        question: r.question || "",
        status: r.abstained ? "ABSTAINED" : "ANSWERED",
        extractedValue: r.abstained ? null : (r.answer || ""),
        spanScore: Number(r.spanScore ?? 0),
        nullProb: Number(r.nullProb ?? 0),
        charStart: r.abstained ? null : (r.start ?? null),
        charEnd: r.abstained ? null : (r.end ?? null),
      })),
    },
    null,
    2,
  );
}

/** Format Multi-Model Open-Book QA snapshot into formula-safe RFC 4180 CSV. */
export function formatOpenBookCsv(summary, meta = {}) {
  const header = [
    "rank",
    "doc_id",
    "doc_title",
    "lang",
    "retrieval_cosine",
    "qa_status",
    "extracted_answer",
    "span_score",
    "null_prob",
    "char_start",
    "char_end",
    "stage1_model",
    "stage2_upstream",
    "stage2_model",
  ];
  const lines = [header.join(",")];
  (summary?.rows || []).forEach((r, idx) => {
    lines.push(
      [
        idx + 1,
        r.docId || "",
        r.title || "",
        r.lang || "",
        Number(r.similarity ?? 0).toFixed(4),
        r.abstained ? "ABSTAINED" : "ANSWERED",
        r.abstained ? "" : (r.answer || ""),
        Number(r.spanScore ?? 0).toFixed(6),
        Number(r.nullProb ?? 0).toFixed(6),
        r.abstained ? "" : (r.start ?? ""),
        r.abstained ? "" : (r.end ?? ""),
        meta.stage1Model || E5_REPO,
        meta.upstreamModel || UPSTREAM_REPO,
        meta.stage2Model || MODEL_REPO,
      ]
        .map(escapeCsvCell)
        .join(","),
    );
  });
  return `${lines.join("\r\n")}\r\n`;
}

/** Format Multi-Model Open-Book QA snapshot into structured JSON with upstreamModel metadata. */
export function formatOpenBookJson(summary, meta = {}) {
  return JSON.stringify(
    {
      question: meta.question || "",
      corpusName: meta.corpusName || "",
      upstreamModel: meta.upstreamModel || UPSTREAM_REPO,
      stage1Model: meta.stage1Model || E5_REPO,
      stage1Upstream: E5_UPSTREAM,
      stage1License: E5_LICENSE,
      stage2Model: meta.stage2Model || MODEL_REPO,
      stage2License: LICENSE_SPDX,
      threshold: Number(summary?.threshold ?? DEFAULT_ABSTENTION_THRESHOLD),
      corpusAbstained: Boolean(summary?.corpusAbstained),
      winner: summary?.winner
        ? {
          docId: summary.winner.docId,
          title: summary.winner.title,
          lang: summary.winner.lang,
          answer: summary.winner.answer,
          spanScore: summary.winner.spanScore,
          nullProb: summary.winner.nullProb,
          retrievalCosine: summary.winner.similarity,
          charStart: summary.winner.start,
          charEnd: summary.winner.end,
        }
        : null,
      readings: (summary?.rows || []).map((r, idx) => ({
        rank: idx + 1,
        docId: r.docId,
        title: r.title,
        lang: r.lang,
        retrievalCosine: r.similarity,
        status: r.abstained ? "ABSTAINED" : "ANSWERED",
        extractedAnswer: r.abstained ? null : r.answer,
        spanScore: r.spanScore,
        nullProb: r.nullProb,
        charStart: r.abstained ? null : r.start,
        charEnd: r.abstained ? null : r.end,
      })),
    },
    null,
    2,
  );
}

// ─── Curated Multilingual, Cross-Lingual & SQuAD2 Presets ────────────────────────────────────

export const QA_PRESETS = Object.freeze([
  {
    id: "de-history",
    label: "Deutsch + Cross-Lingual · Röntgen 1895",
    badge: "DE / EN Cross-Lingual",
    context:
      "Wilhelm Conrad Röntgen entdeckte am 8. November 1895 in Würzburg die nach ihm benannten Röntgenstrahlen. Im Jahr 1901 erhielt er dafür den ersten Nobelpreis für Physik.",
    questions: [
      {
        text: "In welchem Jahr erhielt Wilhelm Conrad Röntgen den Nobelpreis für Physik?",
        answerable: true,
        tag: "DE Answerable",
      },
      {
        text: "In which city did Wilhelm Conrad Röntgen discover the X-rays?",
        answerable: true,
        tag: "EN→DE Cross-Lingual",
      },
      {
        text: "Wer entdeckte die Röntgenstrahlung im Jahr 1895?",
        answerable: true,
        tag: "DE Answerable",
      },
      {
        text: "Wie viel Preisgeld erhielt Wilhelm Conrad Röntgen im Jahr 1901?",
        answerable: false,
        tag: "DE Trap",
      },
    ],
  },
  {
    id: "fr-treaty",
    label: "Français · Traité de Lisbonne",
    badge: "FR MLQA / SQuAD2",
    context:
      "Le traité fondateur a été signé à Lisbonne le 13 décembre 2007 par les vingt-sept États membres. Il est entré en vigueur le 1er décembre 2009.",
    questions: [
      {
        text: "Dans quelle ville le traité a-t-il été signé ?",
        answerable: true,
        tag: "FR Answerable",
      },
      {
        text: "Quand le traité est-il entré en vigueur ?",
        answerable: true,
        tag: "FR Answerable",
      },
      {
        text: "Quel président a refusé de ratifier le traité en 2008 ?",
        answerable: false,
        tag: "FR Trap",
      },
    ],
  },
  {
    id: "es-enterprise",
    label: "Español · Solaria Energía",
    badge: "ES / EN Cross-Lingual",
    context:
      "Elena Navarro fundó Solaria Energía en Valencia en abril de 2018 con una inversión inicial de cuatro millones de euros. En 2023 la compañía alcanzó los 180 empleados.",
    questions: [
      {
        text: "¿En qué ciudad se fundó Solaria Energía?",
        answerable: true,
        tag: "ES Answerable",
      },
      {
        text: "¿Quién fundó la empresa en 2018?",
        answerable: true,
        tag: "ES Answerable",
      },
      {
        text: "¿Cuál fue el beneficio neto de Solaria Energía en 2023?",
        answerable: false,
        tag: "ES Trap",
      },
    ],
  },
  {
    id: "zh-lab",
    label: "中文 · 光学精密实验室",
    badge: "ZH Answerable + Trap",
    context:
      "陈明博士于1998年在上海创立了光学精密实验室，专注于激光干涉仪的研发。该实验室于2012年推出了第一代商业化量子传感器。",
    questions: [
      {
        text: "光学精密实验室位于哪个城市？",
        answerable: true,
        tag: "ZH Answerable",
      },
      {
        text: "谁在1998年创立了这家实验室？",
        answerable: true,
        tag: "ZH Answerable",
      },
      {
        text: "该实验室有多少名全职工程师？",
        answerable: false,
        tag: "ZH Trap",
      },
    ],
  },
  {
    id: "en-science",
    label: "English · SQuAD2 Radiochemistry",
    badge: "EN SQuAD2",
    context:
      "Marie Curie and Pierre Curie isolated polonium and radium in 1898 while working in Paris. In 1903 she shared the Nobel Prize in Physics, and in 1911 she received the Nobel Prize in Chemistry for isolating pure radium.",
    questions: [
      {
        text: "Which two elements did Marie Curie discover in 1898?",
        answerable: true,
        tag: "EN Answerable",
      },
      {
        text: "Which university awarded Marie Curie her medical degree?",
        answerable: false,
        tag: "EN Trap",
      },
      {
        text: "How many kilograms of pitchblende did the Curies process in 1905?",
        answerable: false,
        tag: "EN Trap",
      },
    ],
  },
]);

export function getPresetById(id) {
  return QA_PRESETS.find((p) => p.id === id) || QA_PRESETS[0];
}

export const CALIBRATION_PACK = Object.freeze({
  title:
    "Multilingual XQuAD/MLQA + SQuAD2 Calibration Suite (6 Probes: 3 Answerable + 3 Unanswerable Traps)",
  context:
    "Wilhelm Conrad Röntgen entdeckte am 8. November 1895 in Würzburg die nach ihm benannten Röntgenstrahlen. Im Jahr 1901 erhielt er dafür den ersten Nobelpreis für Physik.",
  probes: [
    {
      id: "cal-de-year",
      lang: "DE (MLQA/XQuAD)",
      question: "In welchem Jahr erhielt Wilhelm Conrad Röntgen den Nobelpreis für Physik?",
      context:
        "Wilhelm Conrad Röntgen entdeckte am 8. November 1895 in Würzburg die nach ihm benannten Röntgenstrahlen. Im Jahr 1901 erhielt er dafür den ersten Nobelpreis für Physik.",
      answerable: true,
      expectedHint: "1901",
    },
    {
      id: "cal-fr-city",
      lang: "FR (XQuAD)",
      question: "Dans quelle ville le traité a-t-il été signé ?",
      context:
        "Le traité fondateur a été signé à Lisbonne le 13 décembre 2007 par les vingt-sept États membres. Il est entré en vigueur le 1er décembre 2009.",
      answerable: true,
      expectedHint: "Lisbonne",
    },
    {
      id: "cal-zh-city",
      lang: "ZH (XQuAD)",
      question: "光学精密实验室位于哪个城市？",
      context:
        "陈明博士于1998年在上海创立了光学精密实验室，专注于激光干涉仪的研发。该实验室于2012年推出了第一代商业化量子传感器。",
      answerable: true,
      expectedHint: "在上海",
    },
    {
      id: "cal-de-trap",
      lang: "DE (Unanswerable)",
      question: "Wie viel Preisgeld erhielt Wilhelm Conrad Röntgen im Jahr 1901?",
      context:
        "Wilhelm Conrad Röntgen entdeckte am 8. November 1895 in Würzburg die nach ihm benannten Röntgenstrahlen. Im Jahr 1901 erhielt er dafür den ersten Nobelpreis für Physik.",
      answerable: false,
      expectedHint: "Not stated → abstain",
    },
    {
      id: "cal-fr-trap",
      lang: "FR (Unanswerable)",
      question: "Quel président a refusé de ratifier le traité en 2008 ?",
      context:
        "Le traité fondateur a été signé à Lisbonne le 13 décembre 2007 par les vingt-sept États membres. Il est entré en vigueur le 1er décembre 2009.",
      answerable: false,
      expectedHint: "Not stated → abstain",
    },
    {
      id: "cal-en-trap",
      lang: "EN (SQuAD2 Trap)",
      question: "Which university awarded Marie Curie her medical degree?",
      context:
        "Marie Curie and Pierre Curie isolated polonium and radium in 1898 while working in Paris. In 1903 she shared the Nobel Prize in Physics, and in 1911 she received the Nobel Prize in Chemistry for isolating pure radium.",
      answerable: false,
      expectedHint: "Not stated → abstain",
    },
  ],
});

export const AUDIT_PRESETS = Object.freeze([
  {
    id: "rfc-security",
    label: "EN · Zero-Trust Service Mesh Spec",
    title: "Zero-Trust Service Mesh & mTLS Specification v2.4",
    document:
      "SERVICE MESH SECURITY SPECIFICATION v2.4\nTransport Identity: Workloads rotate SPIFFE X.509 SVID certificates every 12 hours.\nCipher Suite Policy: East-west mTLS requires TLS 1.3 and disables TLS 1.2 cluster-wide.\nKey Storage: Root CA signing keys are stored in Zurich, Switzerland inside FIPS 140-3 HSMs.\nRevocation & Audit: OCSP stapling refreshes every 30 minutes and denial logs are retained for 365 days.\nRate Limiting: Edge gateways throttle unauthenticated callers above 120 requests per second.",
    fields: [
      {
        id: "svid-rot",
        label: "SVID Rotation Interval",
        question: "How often do workloads rotate SPIFFE X.509 SVID certificates?",
      },
      {
        id: "tls-ver",
        label: "Mandated TLS Version",
        question: "Which TLS version does east-west mTLS require?",
      },
      {
        id: "hsm-loc",
        label: "HSM Key Custody City",
        question: "In which city are the Root CA signing keys stored?",
      },
      {
        id: "log-ret",
        label: "Denial Log Retention",
        question: "For how many days are denial logs retained?",
      },
      {
        id: "missing-pq",
        label: "Post-Quantum KEM (Missing Clause)",
        question: "Which post-quantum key encapsulation algorithm is required for external APIs?",
      },
    ],
  },
  {
    id: "de-gdpr-dpa",
    label: "DE · DSGVO Auftragsverarbeitung",
    title: "Meridian Cloud GmbH — DSGVO Auftragsverarbeitungsvertrag",
    document:
      "AUFTRAGSVERARBEITUNGSVERTRAG (DSGVO)\nInkrafttreten: Die Vereinbarung tritt am 1. Mai 2026 zwischen der Meridian Cloud GmbH und dem Auftraggeber in Kraft.\nDatenstandort: Alle personenbezogenen Telemetriedaten werden ausschließlich in Rechenzentren in Frankfurt am Main und Dublin gespeichert.\nLöschfrist: Nach Vertragsende werden sämtliche Produktions-Backups innerhalb von 45 Kalendertagen kryptografisch gelöscht.\nUnterauftragsverarbeiter: Neue Unterauftragsverarbeiter werden mindestens 30 Tage im Voraus schriftlich angekündigt.",
    fields: [
      {
        id: "de-eff",
        label: "Inkrafttreten (Effective Date)",
        question: "Wann tritt die Vereinbarung in Kraft?",
      },
      {
        id: "de-loc",
        label: "Datenstandort (Residency)",
        question: "In welchen Städten werden die personenbezogenen Telemetriedaten gespeichert?",
      },
      {
        id: "de-del",
        label: "Löschfrist (Deletion Window)",
        question:
          "Innerhalb wie vieler Kalendertage werden die Backups nach Vertragsende gelöscht?",
      },
      {
        id: "de-sub",
        label: "Ankündigungsfrist (Cross-Lingual Notice)",
        question: "With how many days advance written notice are new sub-processors announced?",
      },
      {
        id: "de-missing",
        label: "Vertragsstrafe (Missing Clause)",
        question: "Wie hoch ist die pauschale Vertragsstrafe in Euro bei verspäteter Meldung?",
      },
    ],
  },
  {
    id: "multilingual-csv-batch",
    label: "CSV · Multilingual Batch Queue",
    title: "Multilingual CSV Batch QA (DE / FR / ES / ZH)",
    document: "label,question,context\n" +
      'DE Röntgen Year,"In welchem Jahr erhielt Wilhelm Conrad Röntgen den Nobelpreis für Physik?","Wilhelm Conrad Röntgen entdeckte am 8. November 1895 in Würzburg die nach ihm benannten Röntgenstrahlen. Im Jahr 1901 erhielt er dafür den ersten Nobelpreis für Physik."\n' +
      'FR Lisbon Treaty,"Dans quelle ville le traité a-t-il été signé ?","Le traité fondateur a été signé à Lisbonne le 13 décembre 2007 par les vingt-sept États membres. Il est entré en vigueur le 1er décembre 2009."\n' +
      'ES Solaria City,"¿En qué ciudad se fundó Solaria Energía?","Elena Navarro fundó Solaria Energía en Valencia en abril de 2018 con una inversión inicial de cuatro millones de euros."\n' +
      'ZH Lab City,"光学精密实验室位于哪个城市？","陈明博士于1998年在上海创立了光学精密实验室，专注于激光干涉仪的研发。"\n' +
      'FR Missing Clause,"Quel président a refusé de ratifier le traité en 2008 ?","Le traité fondateur a été signé à Lisbonne le 13 décembre 2007 par les vingt-sept États membres. Il est entré en vigueur le 1er décembre 2009."',
    isCsvBatch: true,
    fields: [],
  },
]);

export const PERTURBATION_PRESETS = Object.freeze([
  {
    id: "negation-flip",
    label: "Negation & Abstention · German Treaty",
    question: "In welchem Jahr trat der Vertrag in Kraft?",
    passage:
      "Der Gründungsvertrag wurde am 13. Dezember 2007 in Lissabon unterzeichnet. Nach der Ratifizierung durch alle Mitgliedstaaten trat der Vertrag am 1. Dezember 2009 offiziell in Kraft. Das gemeinsame Sekretariat befindet sich in Brüssel.",
    knockouts: [
      {
        id: "ko-de-neg",
        label: "Negate effective date → never entered force",
        target: "trat der Vertrag am 1. Dezember 2009 offiziell in Kraft.",
        replacement: "trat der Vertrag jedoch nie in Kraft und wurde ohne Datum ausgesetzt.",
      },
      {
        id: "ko-de-city-ctrl",
        label: "Delete Brussels secretariat (control)",
        target: " Das gemeinsame Sekretariat befindet sich in Brüssel.",
        replacement: "",
      },
    ],
    coverageQuestions: [
      "Wo wurde der Gründungsvertrag unterzeichnet?",
      "In welchem Jahr trat der Vertrag in Kraft?",
      "In welcher Stadt befindet sich das gemeinsame Sekretariat?",
      "Wie viele Übersetzer beschäftigt das gemeinsame Sekretariat?",
    ],
  },
  {
    id: "vault-entity-ko",
    label: "Entity Knock-Out · Atlas Robotics Vault",
    question: "Where is the primary backup vault located?",
    passage:
      "Atlas Robotics operates its primary European backup vault in Zurich, Switzerland. Hardware security modules rotate root signing keys every 90 days. Regional telemetry collectors run in Dublin and Frankfurt without storing unencrypted biometric records.",
    knockouts: [
      {
        id: "ko-vault-zurich",
        label: "Delete Zurich vault clause (leaves Dublin/Frankfurt distractor)",
        target:
          "Atlas Robotics operates its primary European backup vault in Zurich, Switzerland. ",
        replacement: "",
      },
      {
        id: "ko-hsm-ctrl",
        label: "Delete 90-day rotation sentence (control)",
        target: "Hardware security modules rotate root signing keys every 90 days. ",
        replacement: "",
      },
    ],
    coverageQuestions: [
      "Where is the primary backup vault located?",
      "How often do hardware security modules rotate root signing keys?",
      "Which cities run regional telemetry collectors?",
      "What monthly power budget in kilowatts does the Zurich vault consume?",
    ],
  },
  {
    id: "date-swap-treaty",
    label: "Date-Swap & Distractor · Alpine Transit Accord",
    question: "When did the treaty take effect?",
    passage:
      "Delegates signed the Alpine Transit Accord on March 14, 1994, and the treaty formally took effect on January 1, 1996 after ratification. Cross-border rail freight quotas doubled across Gotthard and Brenner corridors within five years. An independent inspection panel in Bern audits tunnel safety compliance every autumn.",
    knockouts: [
      {
        id: "ko-date-pending",
        label: "Swap effective date → pending indefinitely",
        target: "and the treaty formally took effect on January 1, 1996 after ratification.",
        replacement:
          "though parliamentary ratification remained pending indefinitely with no effective date.",
      },
      {
        id: "ko-signed-also",
        label: "Delete signing date (remove 1994 distractor)",
        target: "on March 14, 1994, ",
        replacement: "",
      },
      {
        id: "ko-bern-ctrl",
        label: "Delete Bern inspection sentence (control)",
        target:
          " An independent inspection panel in Bern audits tunnel safety compliance every autumn.",
        replacement: "",
      },
    ],
    coverageQuestions: [
      "Where did delegates sign the Alpine Transit Accord?",
      "When did the treaty take effect?",
      "Which city hosts the independent inspection panel?",
      "How many locomotives were retired under the Alpine Transit Accord?",
    ],
  },
]);

export const CORPUS_PRESETS = Object.freeze([
  {
    id: "multilingual-knowledge",
    label: "Multilingual Global Knowledge Base (6 Docs · EN/DE/FR/ES/ZH/EN)",
    sampleQuestions: [
      {
        text: "In which city did Wilhelm Conrad Röntgen discover the X-rays?",
        answerable: true,
        tag: "EN→DE Cross-Lingual",
      },
      {
        text: "Dans quelle ville le traité fondateur a-t-il été signé ?",
        answerable: true,
        tag: "FR",
      },
      {
        text: "光学精密实验室位于哪个城市？",
        answerable: true,
        tag: "ZH",
      },
      {
        text: "Which browser storage bucket holds Transformers.js ONNX model weights?",
        answerable: true,
        tag: "EN",
      },
      {
        text: "What is the thermal design power in watts of the Orion X12 NPU?",
        answerable: false,
        tag: "Corpus-Wide Trap",
      },
    ],
    docs: [
      {
        id: "doc-de-roentgen",
        title: "DE · Röntgenstrahlen (1895)",
        lang: "DE",
        category: "Physics",
        text:
          "Wilhelm Conrad Röntgen entdeckte am 8. November 1895 in Würzburg die nach ihm benannten Röntgenstrahlen. Im Jahr 1901 erhielt er dafür den ersten Nobelpreis für Physik.",
      },
      {
        id: "doc-fr-lisbon",
        title: "FR · Traité fondateur (2007)",
        lang: "FR",
        category: "Law",
        text:
          "Le traité fondateur a été signé à Lisbonne le 13 décembre 2007 par les vingt-sept États membres. Il est entré en vigueur le 1er décembre 2009.",
      },
      {
        id: "doc-es-solaria",
        title: "ES · Solaria Energía (Valencia)",
        lang: "ES",
        category: "Energy",
        text:
          "Elena Navarro fundó Solaria Energía en Valencia en abril de 2018 con una inversión inicial de cuatro millones de euros. En 2023 la compañía alcanzó los 180 empleados.",
      },
      {
        id: "doc-zh-quantum",
        title: "ZH · 光学精密实验室 (上海)",
        lang: "ZH",
        category: "Optics",
        text:
          "陈明博士于1998年在上海创立了光学精密实验室，专注于激光干涉仪的研发。该实验室于2012年推出了第一代商业化量子传感器。",
      },
      {
        id: "doc-en-cache",
        title: "EN · Transformers.js Cache Storage",
        lang: "EN",
        category: "Web AI",
        text:
          "Transformers.js stores downloaded ONNX model weights in the browser Cache Storage bucket named transformers-cache. Service workers serve model files via caches.match without duplicating multi-hundred-megabyte blobs.",
      },
      {
        id: "doc-en-mdeberta",
        title: "EN · mDeBERTa-v3 SQuAD2 Architecture",
        lang: "EN",
        category: "Model Card",
        text:
          "timpal0l/mdeberta-v3-base-squad2 fine-tunes Microsoft's 12-layer mDeBERTa-v3-base encoder with a 250,000-token SentencePiece vocabulary on SQuAD 2.0, reaching 80.88 Exact Match and 84.01 F1.",
      },
    ],
  },
  {
    id: "multilingual-ops",
    label: "Multilingual SRE & GDPR Runbooks (5 Docs · EN/DE/FR)",
    sampleQuestions: [
      {
        text: "How often are SPIFFE X.509 SVID certificates rotated?",
        answerable: true,
        tag: "EN",
      },
      {
        text: "Innerhalb wie vieler Kalendertage werden Produktions-Backups gelöscht?",
        answerable: true,
        tag: "DE",
      },
      {
        text: "What Recovery Time Objective do AuroraDB clusters guarantee?",
        answerable: true,
        tag: "EN",
      },
      {
        text: "What is the company reimbursement cap for scuba diving gear?",
        answerable: false,
        tag: "Corpus-Wide Trap",
      },
    ],
    docs: [
      {
        id: "ops-mtls",
        title: "EN · Service Mesh mTLS Rotation",
        lang: "EN",
        category: "Security",
        text:
          "All east-west microservice traffic enforces TLS 1.3 mutual authentication using SPIFFE X.509 SVID certificates rotated automatically every 12 hours. Root CA keys remain sealed inside FIPS 140-3 Level 3 HSMs in Zurich, Switzerland.",
      },
      {
        id: "ops-de-gdpr",
        title: "DE · DSGVO Löschfrist & Standort",
        lang: "DE",
        category: "GDPR",
        text:
          "Alle personenbezogenen Telemetriedaten werden ausschließlich in Frankfurt am Main und Dublin gespeichert. Nach Vertragsende werden Produktions-Backups innerhalb von 45 Kalendertagen kryptografisch gelöscht.",
      },
      {
        id: "ops-dr",
        title: "EN · AuroraDB Disaster Recovery",
        lang: "EN",
        category: "Database",
        text:
          "Multi-region AuroraDB production clusters use synchronous write-ahead log replication to guarantee a Recovery Time Objective (RTO) of 90 seconds and a Recovery Point Objective (RPO) of 5 seconds.",
      },
      {
        id: "ops-fr-sev1",
        title: "FR · Protocole Incident SEV-1",
        lang: "FR",
        category: "SRE",
        text:
          "Tout taux d'erreur supérieur à 5 % pendant 3 minutes déclenche un incident SEV-1. Le responsable d'incident publie un bilan post-mortem dans un délai de 72 heures.",
      },
      {
        id: "ops-edge",
        title: "EN · Edge QUIC Ingress",
        lang: "EN",
        category: "Network",
        text:
          "Edge ingress gateways enforce a 1,200-byte minimum initial UDP datagram size for QUIC and throttle unauthenticated clients above 120 requests per second per IPv6 /64 prefix.",
      },
    ],
  },
]);
