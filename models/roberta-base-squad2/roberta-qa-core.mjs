// Pure, side-effect-free extractive QA + SQuAD v2 abstention domain logic, multi-clause presets,
// calibration curves, sentence coverage heat-maps, asymmetric MongoDB LEAF IR + RoBERTa-Base
// open-book retrieval ranking, and formula-safe RFC 4180 CSV / JSON exports for RoBERTa-Base SQuAD2.
//
// Upstream model: deepset/roberta-base-squad2 (CC-BY-4.0, 12-layer RoBERTa-Base, 125M params, 79.93 EM / 82.95 F1)
// Loaded ONNX:    onnx-community/roberta-base-squad2-ONNX (onnx/model_quantized.onnx, 125,257,626 B, 125.26 MB q8)
// Multi-model S1: MongoDB/mdbr-leaf-ir (Apache-2.0, 23.17 MB q8, 384-d asymmetric IR)

export const UPSTREAM_REPO = "deepset/roberta-base-squad2";
export const MODEL_REPO = "onnx-community/roberta-base-squad2-ONNX";
export const MODEL_FILE = "onnx/model_quantized.onnx";
export const MODEL_BYTES = 125_257_626;
export const MODEL_SIZE_MB = 125.26;
export const MODEL_DTYPE = "q8";
export const LICENSE_SPDX = "CC-BY-4.0";
export const NUM_LAYERS = 12;
export const NUM_HEADS = 12;
export const HIDDEN_SIZE = 768;
export const PARAM_COUNT_M = 125;
export const MAX_SEQ_LENGTH = 512;
export const MAX_SPAN_TOKENS = 36;
export const DEFAULT_TOPK = 5;
export const DEFAULT_ABSTENTION_THRESHOLD = 0.25;

// Stage 1 Multi-Model asymmetric retriever (reusing ../mdbr-leaf-ir/worker.js)
export const LEAF_REPO = "MongoDB/mdbr-leaf-ir";
export const LEAF_SIZE_MB = 23.17;
export const LEAF_DTYPE = "q8";
export const LEAF_DIM = 384;
export const LEAF_LICENSE = "Apache-2.0";
export const LEAF_QUERY_PREFIX = "Represent this sentence for searching relevant passages: ";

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

/** Format a query with MongoDB LEAF's asymmetric retrieval prefix (never applied to passages). */
export function formatLeafQuery(query, usePrefix = true) {
  const clean = String(query ?? "").trim();
  if (!clean) return "";
  if (!usePrefix) return clean;
  if (clean.startsWith(LEAF_QUERY_PREFIX)) return clean;
  return `${LEAF_QUERY_PREFIX}${clean}`;
}

/**
 * Numerically stable softmax over an explicit list of valid token indices
 * (for SQuAD v2 RoBERTa: [0, ctxStart, ..., ctxEnd], where index 0 is <s> null/no-answer).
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
 * Find the context token range [ctxStart, ctxEnd] in a RoBERTa sequence:
 *   <s> question </s> </s> context </s>
 * Works cleanly for both double-</s> RoBERTa and single-sep tokenizers.
 */
export function findContextTokenRange(tokenIds, sepTokenId) {
  const sepIdx = [];
  for (let i = 0; i < tokenIds.length; i++) {
    if (tokenIds[i] === sepTokenId) sepIdx.push(i);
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
 * Locate an extracted answer span inside the original context string, trimming Byte-Level BPE
 * leading/trailing spaces cleanly and falling back to case-insensitive and whitespace-collapsed
 * matching so character offsets [start, end) always align with the original passage.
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

  // Whitespace-collapsed scan (handles multi-space or newline breaks in original passage)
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
 * clamped cleanly over [0, 1] (supporting τ = 0.00 and τ = 1.00 without falsy fallback)
 * alongside the model's exact <s> null probability P_start(<s>) * P_end(<s>).
 */
export function decideAbstention(topSpanScore, nullProb, threshold = DEFAULT_ABSTENTION_THRESHOLD) {
  const score = Number.isFinite(topSpanScore) ? Math.max(0, topSpanScore) : 0;
  const pNull = Number.isFinite(nullProb) ? clampNumber(nullProb, 0, 1, 0) : 0;
  const rawT = Number(threshold);
  const t = Number.isFinite(rawT)
    ? Math.min(1, Math.max(0, rawT))
    : DEFAULT_ABSTENTION_THRESHOLD;
  const abstained = score < t;
  const confidenceMargin = score - pNull;
  const verdict = abstained ? "ABSTAINED (not stated in passage)" : "ANSWERED (grounded span)";
  const reason = abstained
    ? `Top span score ${(score * 100).toFixed(2)}% is below threshold ${(t * 100).toFixed(0)}% (null P(<s>) ${(pNull * 100).toFixed(2)}%).`
    : `Top span score ${(score * 100).toFixed(2)}% meets threshold ${(t * 100).toFixed(0)}% (null P(<s>) ${(pNull * 100).toFixed(2)}%).`;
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
  if (!Number.isInteger(start) || !Number.isInteger(end) || start < 0 || end <= start || end > text.length) {
    return [{ text, highlighted: false }];
  }
  const segments = [];
  if (start > 0) segments.push({ text: text.slice(0, start), highlighted: false });
  segments.push({ text: text.slice(start, end), highlighted: true });
  if (end < text.length) segments.push({ text: text.slice(end), highlighted: false });
  return segments;
}

/**
 * Split a passage into sentences while preserving exact [start, end) character offsets in the source text.
 */
export function splitSentencesWithOffsets(context) {
  const text = String(context ?? "");
  if (!text.trim()) return [];
  const sentences = [];
  const regex = /[^.!?\n]+(?:[.!?]+(?=\s|$)|(?=\n|$))/g;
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

/**
 * Compute sentence-level evidence coverage heat-map from a list of QA outputs.
 */
export function computeSentenceCoverage(sentences, qaResults, threshold = DEFAULT_ABSTENTION_THRESHOLD) {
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
 * to plot RoBERTa-Base SQuAD2's live abstention calibration curve (accuracy, hallucination rate, FN).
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
 * Rank documents by Stage 1 MongoDB LEAF IR cosine similarity against the asymmetric query vector.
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
 * Aggregate Stage 1 MongoDB LEAF IR rankings + Stage 2 RoBERTa-Base SQuAD2 readings across documents.
 * Selects the highest-confidence grounded span, or abstains corpus-wide if no passage meets τ.
 */
export function aggregateOpenBookResults(topDocs, qaResults, threshold = DEFAULT_ABSTENTION_THRESHOLD) {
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
 * Formula-safe RFC 4180 CSV cell escaping. Neutralizes leading =, +, -, @, \t, \r, \n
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

/** Format Practical Technical Spec & Compliance Audit results into formula-safe RFC 4180 CSV. */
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
        meta.modelRepo || MODEL_REPO,
        meta.license || LICENSE_SPDX,
      ]
        .map(escapeCsvCell)
        .join(","),
    );
  }
  return `${lines.join("\r\n")}\r\n`;
}

/** Format Practical Technical Spec & Compliance Audit snapshot into structured JSON. */
export function formatAuditJson(rows, meta = {}) {
  return JSON.stringify(
    {
      modelRepo: meta.modelRepo || MODEL_REPO,
      upstream: UPSTREAM_REPO,
      license: meta.license || LICENSE_SPDX,
      dtype: MODEL_DTYPE,
      threshold: Number(meta.threshold ?? DEFAULT_ABSTENTION_THRESHOLD),
      documentTitle: meta.documentTitle || "Custom technical specification",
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
    "retrieval_cosine",
    "qa_status",
    "extracted_answer",
    "span_score",
    "null_prob",
    "char_start",
    "char_end",
    "stage1_model",
    "stage2_model",
  ];
  const lines = [header.join(",")];
  (summary?.rows || []).forEach((r, idx) => {
    lines.push(
      [
        idx + 1,
        r.docId || "",
        r.title || "",
        Number(r.similarity ?? 0).toFixed(4),
        r.abstained ? "ABSTAINED" : "ANSWERED",
        r.abstained ? "" : (r.answer || ""),
        Number(r.spanScore ?? 0).toFixed(6),
        Number(r.nullProb ?? 0).toFixed(6),
        r.abstained ? "" : (r.start ?? ""),
        r.abstained ? "" : (r.end ?? ""),
        meta.stage1Model || LEAF_REPO,
        meta.stage2Model || MODEL_REPO,
      ]
        .map(escapeCsvCell)
        .join(","),
    );
  });
  return `${lines.join("\r\n")}\r\n`;
}

/** Format Multi-Model Open-Book QA snapshot into structured JSON. */
export function formatOpenBookJson(summary, meta = {}) {
  return JSON.stringify(
    {
      question: meta.question || "",
      corpusName: meta.corpusName || "",
      queryPrefixUsed: Boolean(meta.useQueryPrefix ?? true),
      stage1Model: meta.stage1Model || LEAF_REPO,
      stage1License: LEAF_LICENSE,
      stage2Model: meta.stage2Model || MODEL_REPO,
      stage2License: LICENSE_SPDX,
      threshold: Number(summary?.threshold ?? DEFAULT_ABSTENTION_THRESHOLD),
      corpusAbstained: Boolean(summary?.corpusAbstained),
      winner: summary?.winner
        ? {
            docId: summary.winner.docId,
            title: summary.winner.title,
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

// ─── Curated Multi-Clause Presets (Overview, Basics, Practical, Wild, Multi-Model) ────────────

export const QA_PRESETS = Object.freeze([
  {
    id: "science",
    label: "Scientific · Radiochemistry",
    badge: "Physics & Chemistry",
    context:
      "Marie Curie discovered polonium and radium in 1898 while processing tons of pitchblende ore in Paris alongside Pierre Curie. She became the first person to win two Nobel Prizes: the 1903 Nobel Prize in Physics (shared with Pierre Curie and Henri Becquerel for spontaneous radiation research) and the 1911 Nobel Prize in Chemistry for isolating pure metallic radium. Because radium-226 has a half-life of 1,600 years, her original laboratory notebooks remain stored in lead-lined boxes at the Bibliothèque nationale de France.",
    questions: [
      {
        text: "What elements did Marie Curie discover?",
        answerable: true,
        tag: "Answerable",
      },
      {
        text: "What is the half-life of radium-226?",
        answerable: true,
        tag: "Answerable",
      },
      {
        text: "What university did Marie Curie graduate from?",
        answerable: false,
        tag: "Subtle trap",
      },
      {
        text: "What is the half-life of polonium-210?",
        answerable: false,
        tag: "Subtle trap",
      },
    ],
  },
  {
    id: "rfc",
    label: "RFC / Engineering · QUIC & HTTP/3",
    badge: "Transport Spec",
    context:
      "Per RFC 9000, QUIC is a UDP-based multiplexed transport protocol that integrates TLS 1.3 directly into its handshake to achieve 1-RTT connection establishment and optional 0-RTT session resumption. Unlike TCP, each QUIC stream delivers bytes independently so packet loss on one stream does not induce head-of-line blocking on sibling streams. Endpoints enforce a minimum initial UDP datagram size of 1,200 bytes to prevent amplification attacks, while connection migration relies on 64-bit Connection IDs rather than IP address and port tuples.",
    questions: [
      {
        text: "Which TLS version is integrated directly into the QUIC handshake?",
        answerable: true,
        tag: "Answerable",
      },
      {
        text: "What is the minimum initial UDP datagram size enforced by QUIC endpoints?",
        answerable: true,
        tag: "Answerable",
      },
      {
        text: "What default idle timeout in seconds does RFC 9000 mandate?",
        answerable: false,
        tag: "Subtle trap",
      },
      {
        text: "Which congestion control algorithm replaces Cubic in RFC 9000?",
        answerable: false,
        tag: "Subtle trap",
      },
    ],
  },
  {
    id: "legal",
    label: "Legal · Multi-Clause Enterprise MSA",
    badge: "Indemnity & SLA",
    context:
      "Section 8.2 (Termination & Liability): Except for uncapped intellectual property indemnification obligations under Section 11, Vendor's aggregate cumulative liability arising out of this Enterprise Agreement shall not exceed twice the subscription fees paid by Customer during the twelve (12) months preceding the initial claim. Either party may terminate for material breach if the breaching party fails to cure within thirty (30) calendar days of written notice, whereas termination for convenience requires ninety (90) days advance written notice prior to the annual renewal date. Disputes not resolved through executive escalation are governed exclusively by the laws of England and Wales.",
    questions: [
      {
        text: "How many days of advance written notice are required for termination for convenience?",
        answerable: true,
        tag: "Answerable",
      },
      {
        text: "Which obligations are exempt from the aggregate liability cap?",
        answerable: true,
        tag: "Answerable",
      },
      {
        text: "What percentage late-payment interest applies to overdue invoices?",
        answerable: false,
        tag: "Subtle trap",
      },
      {
        text: "Which arbitrator organization conducts binding arbitration under Section 8.2?",
        answerable: false,
        tag: "Subtle trap",
      },
    ],
  },
  {
    id: "clinical",
    label: "Clinical · Cardiology Pharmacology",
    badge: "Synthetic Note",
    context:
      "Synthetic Cardiology Consultation: A 64-year-old patient with persistent non-valvular atrial fibrillation and stage 2 chronic kidney disease (eGFR 68 mL/min) transitioned from warfarin to apixaban 5 mg orally twice daily after an INR reading of 3.9 caused minor epistaxis. Concomitant rate control continues with diltiazem extended-release 180 mg once daily; strong dual CYP3A4 and P-gp inhibitors such as ketoconazole are contraindicated. Repeat renal panel and hemoglobin checks are scheduled in 28 days at Lakeside Heart Institute.",
    questions: [
      {
        text: "What apixaban dose was initiated after transitioning from warfarin?",
        answerable: true,
        tag: "Answerable",
      },
      {
        text: "What INR reading preceded the switch away from warfarin?",
        answerable: true,
        tag: "Answerable",
      },
      {
        text: "What was the patient's left ventricular ejection fraction on echocardiogram?",
        answerable: false,
        tag: "Subtle trap",
      },
      {
        text: "What dose of amiodarone was prescribed for rhythm control?",
        answerable: false,
        tag: "Subtle trap",
      },
    ],
  },
]);

export function getPresetById(id) {
  return QA_PRESETS.find((p) => p.id === id) || QA_PRESETS[0];
}

export const CALIBRATION_PACK = Object.freeze({
  title: "12-Layer RoBERTa-Base SQuAD v2 Calibration Suite (6 Probes: 3 Answerable + 3 Subtle Traps)",
  context:
    "Marie Curie discovered polonium and radium in 1898 while working in Paris with Pierre Curie. She became the first person to win two Nobel Prizes: the Nobel Prize in Physics in 1903 and the Nobel Prize in Chemistry in 1911 for isolating pure metallic radium. Because radium-226 has a half-life of 1,600 years, her original notebooks remain stored in lead-lined boxes in Paris.",
  probes: [
    {
      id: "cal-1",
      question: "What elements did Marie Curie discover?",
      answerable: true,
      expectedHint: "polonium and radium",
    },
    {
      id: "cal-2",
      question: "In what year did Marie Curie win the Nobel Prize in Chemistry?",
      answerable: true,
      expectedHint: "1911",
    },
    {
      id: "cal-3",
      question: "What is the half-life of radium-226?",
      answerable: true,
      expectedHint: "1,600 years",
    },
    {
      id: "cal-4",
      question: "What university did Marie Curie graduate from?",
      answerable: false,
      expectedHint: "Not stated → abstain",
    },
    {
      id: "cal-5",
      question: "What is the half-life of polonium-210?",
      answerable: false,
      expectedHint: "Subtle entity swap → abstain",
    },
    {
      id: "cal-6",
      question: "What salary did Pierre Curie earn in 1903?",
      answerable: false,
      expectedHint: "Not stated → abstain",
    },
  ],
});

export const AUDIT_PRESETS = Object.freeze([
  {
    id: "rfc-security",
    label: "RFC / Security Architecture Spec",
    title: "Zero-Trust Service Mesh & mTLS Specification v2.4",
    document:
      "SERVICE MESH SECURITY SPECIFICATION v2.4\nTransport Identity: Every workload receives a short-lived SPIFFE X.509 SVID rotated automatically every 12 hours by the local node agent.\nCipher Suite Policy: East-west mTLS connections mandate TLS 1.3 with ChaCha20-Poly1305 or AES-256-GCM; TLS 1.2 fallback is disabled cluster-wide.\nKey Storage: Root CA signing keys are sealed inside FIPS 140-3 Level 3 hardware security modules in Zurich, Switzerland.\nRevocation & Audit: OCSP stapling refreshes every 30 minutes and all authorization denials stream to immutable WORM logs retained for 365 days.\nRate Limiting: Edge ingress gateways throttle unauthenticated clients above 120 requests per second per IPv6 /64 prefix.",
    fields: [
      { id: "svid-rot", label: "SVID Rotation Interval", question: "How often is each workload's SPIFFE X.509 SVID rotated?" },
      { id: "tls-ver", label: "Mandated TLS Version", question: "Which TLS version is mandated for east-west mTLS connections?" },
      { id: "hsm-loc", label: "HSM Key Custody Region", question: "Where are the Root CA signing keys stored?" },
      { id: "log-ret", label: "Denial Log Retention", question: "For how many days are the immutable WORM logs retained?" },
      { id: "rate-lim", label: "Edge Rate Limit", question: "Above how many requests per second do ingress gateways throttle unauthenticated clients?" },
      { id: "missing-pq", label: "Post-Quantum KEM (Missing Clause)", question: "Which post-quantum key encapsulation algorithm is required for external APIs?" },
    ],
  },
  {
    id: "cloud-sla",
    label: "Cloud SLA & Incident Compliance",
    title: "AuroraDB Managed Cluster — Enterprise SLA & Compliance Schedule",
    document:
      "ENTERPRISE SLA & COMPLIANCE SCHEDULE\nAvailability Commitment: Multi-region AuroraDB clusters carry a 99.99% monthly uptime guarantee, excluding scheduled maintenance windows announced 14 days in advance.\nService Credits: If monthly uptime drops below 99.99% but remains above 99.90%, Customer receives a 10% credit on monthly cluster fees; uptime below 99.90% grants a 25% credit.\nRecovery Objectives: Cross-region failover guarantees a Recovery Time Objective (RTO) of 90 seconds and a Recovery Point Objective (RPO) of 5 seconds via synchronous WAL replication.\nBreach Notification: Security incidents impacting customer tables are reported within 18 hours of verification to the designated security contact.\nCompliance Scope: Annual SOC 2 Type II and ISO 27001 surveillance audits are completed every October by an accredited independent assessor.",
    fields: [
      { id: "uptime", label: "Monthly Uptime Target", question: "What monthly uptime guarantee do multi-region AuroraDB clusters carry?" },
      { id: "credit-tier", label: "Sub-99.90% Service Credit", question: "What percentage credit is granted if monthly uptime falls below 99.90%?" },
      { id: "rto", label: "Failover RTO", question: "What is the guaranteed Recovery Time Objective for cross-region failover?" },
      { id: "breach-sla", label: "Breach Notification Window", question: "Within how many hours are verified security incidents reported?" },
      { id: "missing-hipaa", label: "HIPAA BAA Fee (Missing Clause)", question: "What annual surcharge applies for executing a HIPAA Business Associate Agreement?" },
    ],
  },
  {
    id: "enterprise-dpa",
    label: "Data Governance & Sub-Processor DPA",
    title: "Meridian Telemetry — Enterprise Data Processing Addendum",
    document:
      "DATA PROCESSING ADDENDUM\nEffective Date: May 1, 2026 between Meridian Telemetry AG (Processor) and Harbor Freight Systems Ltd. (Controller).\nData Residency: Raw EU telemetry payloads remain pinned to Frankfurt (eu-central-1) and Dublin (eu-west-1) with customer-managed KMS keys.\nDeletion Window: Following contract termination, all production backups and snapshots are cryptographically erased within 45 calendar days.\nSub-Processor Notice: Processor gives at least 30 days advance written notice before authorizing any new sub-processor.\nSupervisory Contact: dpo-compliance@meridian-example.invalid.",
    fields: [
      { id: "eff-date", label: "Effective Date", question: "What is the effective date of the Data Processing Addendum?" },
      { id: "residency", label: "EU Residency Regions", question: "Which two regions hold raw EU telemetry payloads?" },
      { id: "deletion", label: "Post-Termination Deletion", question: "Within how many calendar days are backups cryptographically erased after termination?" },
      { id: "subproc", label: "Sub-Processor Notice", question: "How many days of advance written notice are given before adding a sub-processor?" },
      { id: "missing-fine", label: "Liquidated Damages Cap (Missing)", question: "What fixed euro liquidated damages penalty applies per delayed sub-processor notice?" },
    ],
  },
]);

export const PERTURBATION_PRESETS = Object.freeze([
  {
    id: "curie-trap",
    label: "Radiochemistry · Marie Curie",
    question: "What elements did Marie Curie discover?",
    passage:
      "Marie Curie discovered polonium and radium in 1898 while working in Paris with Pierre Curie. She won the Nobel Prize in Physics in 1903 and the Nobel Prize in Chemistry in 1911. Her original laboratory notebooks remain stored in lead-lined boxes at the Bibliothèque nationale de France. During World War I, she organized mobile X-ray vehicles called petites Curies.",
    knockouts: [
      { id: "ko-elements", label: "Delete “polonium and radium”", target: " polonium and radium", replacement: "" },
      { id: "ko-sentence", label: "Delete discovery sentence", target: "Marie Curie discovered polonium and radium in 1898 while working in Paris with Pierre Curie. ", replacement: "" },
      { id: "ko-year", label: "Delete “in 1898” (control)", target: " in 1898", replacement: "" },
    ],
    coverageQuestions: [
      "What elements did Marie Curie discover?",
      "In what year did she win the Nobel Prize in Chemistry?",
      "Where are her original laboratory notebooks stored?",
      "What were her mobile X-ray vehicles called?",
      "What university did Marie Curie graduate from?",
    ],
  },
  {
    id: "quic-trap",
    label: "RFC 9000 · QUIC Datagram Size",
    question: "What is the minimum initial UDP datagram size enforced by QUIC endpoints?",
    passage:
      "Per RFC 9000, QUIC integrates TLS 1.3 directly into its handshake to achieve 1-RTT connection setup. Endpoints enforce a minimum initial UDP datagram size of 1,200 bytes to prevent traffic amplification attacks. Connection migration uses 64-bit Connection IDs so mobile sessions survive Wi-Fi to cellular handoffs. Independent streams eliminate TCP head-of-line blocking across multiplexed HTTP/3 requests.",
    knockouts: [
      { id: "ko-bytes", label: "Delete “of 1,200 bytes”", target: " of 1,200 bytes", replacement: "" },
      { id: "ko-dgram-sent", label: "Delete datagram sentence", target: "Endpoints enforce a minimum initial UDP datagram size of 1,200 bytes to prevent traffic amplification attacks. ", replacement: "" },
      { id: "ko-cid", label: "Swap 64-bit to 128-bit (control)", target: "64-bit Connection IDs", replacement: "128-bit Connection IDs" },
    ],
    coverageQuestions: [
      "Which TLS version does QUIC integrate into its handshake?",
      "What is the minimum initial UDP datagram size enforced by QUIC endpoints?",
      "What bit length are QUIC Connection IDs?",
      "What default idle timeout in seconds does RFC 9000 require?",
    ],
  },
  {
    id: "sla-trap",
    label: "SLA · Cure & Convenience Notice",
    question: "How many days of advance written notice are required for termination for convenience?",
    passage:
      "This Enterprise MSA takes effect on May 1, 2026 for a 36-month initial term. Either party may terminate for material breach after a thirty (30) day written cure period, whereas termination for convenience requires ninety (90) days advance written notice. Aggregate liability is capped at twice the trailing twelve months of subscription fees. All disputes are governed by the laws of England and Wales.",
    knockouts: [
      { id: "ko-90days", label: "Delete “ninety (90) days” (leaves 30-day trap!)", target: "ninety (90) days ", replacement: "" },
      { id: "ko-conv", label: "Delete convenience clause", target: ", whereas termination for convenience requires ninety (90) days advance written notice", replacement: "" },
      { id: "ko-law", label: "Delete governing law (control)", target: " All disputes are governed by the laws of England and Wales.", replacement: "" },
    ],
    coverageQuestions: [
      "What is the initial term of the Enterprise MSA?",
      "How many days of advance written notice are required for termination for convenience?",
      "What is the aggregate liability cap?",
      "Which jurisdiction's laws govern disputes?",
      "What late-payment interest rate applies to overdue invoices?",
    ],
  },
]);

export const CORPUS_PRESETS = Object.freeze([
  {
    id: "web-ai-architecture",
    label: "Browser AI & Asymmetric IR Architecture (6 Docs)",
    sampleQuestions: [
      { text: "What is the name of the Cache Storage bucket where Transformers.js persists ONNX weights?", answerable: true },
      { text: "How many parameters does deepset/roberta-base-squad2 have?", answerable: true },
      { text: "What distillation method was MongoDB/mdbr-leaf-ir trained with?", answerable: true },
      { text: "Which browser feature does multi-threaded ONNX Runtime WebAssembly use?", answerable: true },
      { text: "What is the thermal design power in watts of the Orion X12 NPU?", answerable: false },
    ],
    docs: [
      {
        id: "doc-roberta-base",
        title: "RoBERTa-Base SQuAD2 (12-Layer Reader)",
        category: "Stage 2 Reader",
        text: "deepset/roberta-base-squad2 is the full 12-layer RoBERTa-Base architecture with 12 attention heads, 768 hidden dimension, 125 million parameters, and a 512-token context window. Fine-tuned on SQuAD v2.0, it reaches 79.93 Exact Match and 82.95 F1 while routing unanswerable queries to the <s> null token. Its quantized q8 ONNX checkpoint (onnx-community/roberta-base-squad2-ONNX) weighs 125.26 MB under CC-BY-4.0.",
      },
      {
        id: "doc-leaf-ir",
        title: "MongoDB MDBR-LEAF-IR Asymmetric Retriever",
        category: "Stage 1 Retriever",
        text: "MongoDB/mdbr-leaf-ir is a 23-million-parameter MiniLM-L6-v2 encoder trained with LEAF distillation for asymmetric information retrieval. Queries are formatted with the asymmetric prefix \"Represent this sentence for searching relevant passages: \" while passages are encoded raw into 384-dimensional mean-pooled L2-normalized vectors. The q8 ONNX weights total 23.17 MB under the Apache-2.0 license.",
      },
      {
        id: "doc-cache",
        title: "Single-Copy Cache Storage Architecture",
        category: "Storage",
        text: "Transformers.js persists fetched ONNX weights inside the browser Cache Storage bucket named transformers-cache. App service workers serve cached model files across all caches via caches.match without copying weights into a second app-shell cache, avoiding doubled origin storage pressure.",
      },
      {
        id: "doc-coi",
        title: "Cross-Origin Isolation & Threaded WebAssembly",
        category: "Platform",
        text: "Multi-threaded ONNX Runtime WebAssembly uses SharedArrayBuffer, which requires cross-origin isolation enabled by returning Cross-Origin-Opener-Policy: same-origin and Cross-Origin-Embedder-Policy: require-corp (or credentialless) HTTP response headers.",
      },
      {
        id: "doc-workers",
        title: "Epoch-Safe FIFO Web Workers & Low INP",
        category: "Performance",
        text: "Offloading ONNX inference to dedicated module Web Workers with FIFO serialization and separate disposeEpoch and loadEpoch guards keeps Interaction to Next Paint (INP) under 200 milliseconds while preventing stale results or spurious error flashes after releasing a model from memory.",
      },
      {
        id: "doc-squad2-abstain",
        title: "SQuAD v2 Unanswerable Abstention Mechanics",
        category: "Safety",
        text: "SQuAD v2.0 augments extractive QA with over 50,000 adversarial unanswerable questions containing plausible distractor entities. RoBERTa-Base SQuAD2 compares the best passage span logit sum against the <s> null logit sum so applications can abstain honestly instead of hallucinating citations.",
      },
    ],
  },
  {
    id: "security-runbooks",
    label: "Enterprise Security & SRE Runbooks (6 Docs)",
    sampleQuestions: [
      { text: "How often are SPIFFE X.509 SVID certificates rotated?", answerable: true },
      { text: "What Recovery Time Objective do multi-region AuroraDB clusters guarantee?", answerable: true },
      { text: "Within how many hours must critical CVSS 9.0+ vulnerabilities be patched?", answerable: true },
      { text: "What is the company's reimbursement limit for scuba diving equipment?", answerable: false },
    ],
    docs: [
      {
        id: "sec-mtls",
        title: "Service Mesh mTLS & Certificate Rotation",
        category: "Security",
        text: "All east-west microservice traffic enforces TLS 1.3 mutual authentication using SPIFFE X.509 SVID certificates rotated automatically every 12 hours. Root CA keys remain sealed inside FIPS 140-3 Level 3 HSMs located in Zurich, Switzerland.",
      },
      {
        id: "sec-db-dr",
        title: "AuroraDB Disaster Recovery & Failover",
        category: "Database",
        text: "Multi-region AuroraDB production clusters use synchronous write-ahead log replication to guarantee a Recovery Time Objective (RTO) of 90 seconds and a Recovery Point Objective (RPO) of 5 seconds during regional outages.",
      },
      {
        id: "sec-cve",
        title: "Vulnerability Remediation SLAs",
        category: "SecOps",
        text: "Security engineering triages CVEs by CVSS v3.1 score: Critical vulnerabilities (CVSS 9.0 to 10.0) must be patched in production within 24 hours of confirmation, High vulnerabilities within 7 days, and Medium issues within 30 days.",
      },
      {
        id: "sec-retention",
        title: "Audit Log Retention & Deletion Policy",
        category: "Compliance",
        text: "Immutable WORM authorization denial logs are retained for 365 days for SOC 2 Type II evidence. Following customer contract termination, production database backups are cryptographically erased within 45 calendar days.",
      },
      {
        id: "sec-sev1",
        title: "SEV-1 Incident Command Protocol",
        category: "SRE",
        text: "Any checkout error rate exceeding 5% for 3 consecutive minutes declares a SEV-1 incident. The Incident Commander acknowledges the page within 5 minutes, posts a status update within 15 minutes, and publishes a blameless postmortem within 72 hours.",
      },
      {
        id: "sec-edge",
        title: "Edge Ingress DDoS & Rate Limiting",
        category: "Networking",
        text: "Edge proxies terminate QUIC and HTTP/3 connections with a 1,200-byte minimum initial UDP datagram size and rate-limit unauthenticated callers exceeding 120 requests per second per IPv6 /64 prefix.",
      },
    ],
  },
]);
