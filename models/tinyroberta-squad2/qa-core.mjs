// Pure, side-effect-free extractive QA + SQuAD v2 abstention domain logic, presets,
// calibration curves, sentence coverage heat-maps, open-book retrieval ranking, and
// formula-safe RFC 4180 CSV / JSON exports for TinyRoBERTa-SQuAD2.
//
// Upstream model: deepset/tinyroberta-squad2 (CC-BY-4.0)
// Loaded ONNX:    onnx-community/tinyroberta-squad2-ONNX (onnx/model_quantized.onnx, 82,141,214 B, q8)
// Multi-model S1: Xenova/all-MiniLM-L6-v2 (onnx/model_quantized.onnx, 22,972,370 B, q8, Apache-2.0)

export const UPSTREAM_REPO = "deepset/tinyroberta-squad2";
export const MODEL_REPO = "onnx-community/tinyroberta-squad2-ONNX";
export const MODEL_FILE = "onnx/model_quantized.onnx";
export const MODEL_BYTES = 82_141_214;
export const MODEL_SIZE_MB = 82.1;
export const MODEL_DTYPE = "q8";
export const LICENSE_SPDX = "CC-BY-4.0";
export const MAX_SEQ_LENGTH = 512;
export const MAX_SPAN_TOKENS = 32;
export const DEFAULT_TOPK = 5;
export const DEFAULT_ABSTENTION_THRESHOLD = 0.25;

export const MINILM_REPO = "Xenova/all-MiniLM-L6-v2";
export const MINILM_BYTES = 22_972_370;
export const MINILM_SIZE_MB = 23.0;
export const MINILM_DTYPE = "q8";
export const MINILM_DIM = 384;
export const MINILM_LICENSE = "Apache-2.0";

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
 * alongside the model's exact <s> null probability P_start(<s>) * P_end(<s>).
 */
export function decideAbstention(topSpanScore, nullProb, threshold = DEFAULT_ABSTENTION_THRESHOLD) {
  const score = Number.isFinite(topSpanScore) ? Math.max(0, topSpanScore) : 0;
  const pNull = Number.isFinite(nullProb) ? clampNumber(nullProb, 0, 1, 0) : 0;
  const t = clampNumber(threshold, 0.01, 0.99, DEFAULT_ABSTENTION_THRESHOLD);
  const abstained = score < t;
  const confidenceMargin = score - pNull;
  const verdict = abstained ? "ABSTAINED (not stated in passage)" : "ANSWERED (grounded span)";
  const reason = abstained
    ? `Top span score ${(score * 100).toFixed(2)}% is below threshold ${(t * 100).toFixed(0)}% (null P(<s>) ${(pNull * 100).toFixed(2)}%).`
    : `Top span score ${(score * 100).toFixed(2)}% exceeds threshold ${(t * 100).toFixed(0)}% (null P(<s>) ${(pNull * 100).toFixed(2)}%).`;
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
  const t = clampNumber(threshold, 0.01, 0.99, DEFAULT_ABSTENTION_THRESHOLD);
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
      // Overlap check [start, end) ∩ [row.start, row.end)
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
 * to plot TinyRoBERTa-SQuAD2's real abstention calibration curve (F1, accuracy, hallucination rate).
 */
export function computeCalibrationCurve(samples, steps = 21) {
  const list = Array.isArray(samples) ? samples : [];
  const count = Math.max(5, Math.min(101, Math.floor(steps)));
  const points = [];
  let bestPoint = null;

  for (let i = 0; i < count; i++) {
    const threshold = Number((i / (count - 1)).toFixed(4));
    let tp = 0; // answerable & answered
    let fn = 0; // answerable & abstained (false abstention)
    let fp = 0; // unanswerable & answered (hallucination!)
    let tn = 0; // unanswerable & abstained (honest abstention!)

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
 * Rank documents by Stage 1 MiniLM cosine similarity against the query vector and return top-K.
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
 * Aggregate Stage 1 retrieval rankings + Stage 2 TinyRoBERTa-SQuAD2 readings across documents.
 * Picks the highest-confidence grounded span, OR honestly abstains across the whole corpus if
 * every retrieved passage falls below the abstention threshold.
 */
export function aggregateOpenBookResults(topDocs, qaResults, threshold = DEFAULT_ABSTENTION_THRESHOLD) {
  const t = clampNumber(threshold, 0.01, 0.99, DEFAULT_ABSTENTION_THRESHOLD);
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
 * Formula-safe RFC 4180 CSV cell escaping. Neutralizes leading =, +, -, @, \t, \r to prevent
 * spreadsheet formula injection when opened in Excel / Google Sheets.
 */
export function escapeCsvCell(value) {
  let s = String(value ?? "");
  if (/^[=+\-@\t\r]/.test(s)) {
    s = `'${s}`;
  }
  if (/[",\r\n]/.test(s)) {
    return `"${s.replace(/"/g, '""')}"`;
  }
  return s;
}

/** Format Practical Field Extractor results into formula-safe RFC 4180 CSV. */
export function formatChecklistCsv(rows, meta = {}) {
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

/** Format Practical Field Extractor snapshot into structured JSON. */
export function formatChecklistJson(rows, meta = {}) {
  return JSON.stringify(
    {
      modelRepo: meta.modelRepo || MODEL_REPO,
      upstream: UPSTREAM_REPO,
      license: meta.license || LICENSE_SPDX,
      dtype: MODEL_DTYPE,
      threshold: Number(meta.threshold ?? DEFAULT_ABSTENTION_THRESHOLD),
      documentTitle: meta.documentTitle || "Custom document",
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
        meta.stage1Model || MINILM_REPO,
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
      stage1Model: meta.stage1Model || MINILM_REPO,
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

// ─── Curated Presets (Overview, Basics, Practical, Wild, Multi-Model) ─────────────────────────

export const QA_PRESETS = Object.freeze([
  {
    id: "science",
    label: "Science · Marie Curie",
    badge: "Physics & Chemistry",
    context:
      "Marie Curie discovered polonium and radium in 1898 while working in Paris with Pierre Curie. She became the first person to win two Nobel Prizes: the Nobel Prize in Physics in 1903 (shared with Pierre Curie and Henri Becquerel) and the Nobel Prize in Chemistry in 1911 for isolating metallic radium. During World War I, she organized mobile X-ray units known as petites Curies to assist field surgeons.",
    questions: [
      {
        text: "What elements did Marie Curie discover?",
        answerable: true,
        tag: "Answerable",
      },
      {
        text: "In what year did she win the Nobel Prize in Chemistry?",
        answerable: true,
        tag: "Answerable",
      },
      {
        text: "What university did Marie Curie graduate from?",
        answerable: false,
        tag: "Unanswerable trap",
      },
      {
        text: "What was Marie Curie's annual laboratory budget in 1898?",
        answerable: false,
        tag: "Unanswerable trap",
      },
    ],
  },
  {
    id: "contract",
    label: "Policy · SaaS MSA",
    badge: "Legal / Contract",
    context:
      "This Master Services Agreement takes effect on April 1, 2026 between Northstar Cloud Inc. and Meridian Logistics Ltd. Either party may terminate this Agreement for convenience by providing sixty (60) days prior written notice. Northstar Cloud's aggregate liability under this Agreement shall not exceed the total fees paid by Customer in the twelve (12) months immediately preceding the claim. This Agreement is governed by the laws of the State of Delaware, excluding its conflict-of-law rules.",
    questions: [
      {
        text: "How many days of written notice are required to terminate for convenience?",
        answerable: true,
        tag: "Answerable",
      },
      {
        text: "Which state's laws govern this agreement?",
        answerable: true,
        tag: "Answerable",
      },
      {
        text: "What is the hourly fee for on-site employee training?",
        answerable: false,
        tag: "Unanswerable trap",
      },
      {
        text: "Which arbitration tribunal resolves patent disputes?",
        answerable: false,
        tag: "Unanswerable trap",
      },
    ],
  },
  {
    id: "news",
    label: "News · Clean Grid",
    badge: "Energy Report",
    context:
      "On May 14, 2026, the coastal microgrid on El Hierro Island completed a 180-hour uninterrupted run powered solely by wind turbines and pumped-hydro storage. Engineers added 42 megawatt-hours of lithium-iron-phosphate battery reserves in March 2026 to smooth rapid gust fluctuations. Peak daytime demand reached 7.8 megawatts while wholesale balancing costs dropped by 28 percent compared with diesel backup generators.",
    questions: [
      {
        text: "How much battery storage capacity was added in March 2026?",
        answerable: true,
        tag: "Answerable",
      },
      {
        text: "By how much did wholesale balancing costs drop?",
        answerable: true,
        tag: "Answerable",
      },
      {
        text: "Who is the chief executive officer of the island utility?",
        answerable: false,
        tag: "Unanswerable trap",
      },
    ],
  },
  {
    id: "medical",
    label: "Clinical · Discharge Note",
    badge: "Synthetic Summary",
    context:
      "Synthetic Patient Summary: A 58-year-old patient was admitted with paroxysmal atrial fibrillation and discharged in stable sinus rhythm after 48 hours of telemetry monitoring. Discharge medications include apixaban 5 mg twice daily and metoprolol succinate 25 mg once daily. The patient is scheduled for an outpatient 12-lead ECG and cardiology follow-up in 14 days at Harborview Clinic. Avoid grapefruit juice and report any dizziness or unusual bruising immediately.",
    questions: [
      {
        text: "What dosage of apixaban was prescribed at discharge?",
        answerable: true,
        tag: "Answerable",
      },
      {
        text: "When is the outpatient cardiology follow-up scheduled?",
        answerable: true,
        tag: "Answerable",
      },
      {
        text: "What blood type does the patient have?",
        answerable: false,
        tag: "Unanswerable trap",
      },
      {
        text: "What surgical procedure was performed on the patient's knee?",
        answerable: false,
        tag: "Unanswerable trap",
      },
    ],
  },
]);

export function getPresetById(id) {
  return QA_PRESETS.find((p) => p.id === id) || QA_PRESETS[0];
}

export const CALIBRATION_PACK = Object.freeze({
  title: "SQuAD v2 Answerable vs Unanswerable Calibration Suite (6 Probes)",
  context:
    "Marie Curie discovered polonium and radium in 1898 while working in Paris with Pierre Curie. She became the first person to win two Nobel Prizes: the Nobel Prize in Physics in 1903 and the Nobel Prize in Chemistry in 1911 for isolating metallic radium. During World War I, she organized mobile X-ray units known as petites Curies to help battlefield surgeons locate shrapnel.",
  probes: [
    {
      id: "cal-1",
      question: "What elements did Marie Curie discover?",
      answerable: true,
      expectedHint: "polonium and radium",
    },
    {
      id: "cal-2",
      question: "When did Marie Curie win the Nobel Prize in Chemistry?",
      answerable: true,
      expectedHint: "1911",
    },
    {
      id: "cal-3",
      question: "What were the mobile X-ray units called?",
      answerable: true,
      expectedHint: "petites Curies",
    },
    {
      id: "cal-4",
      question: "What university did Marie Curie graduate from?",
      answerable: false,
      expectedHint: "Not stated → abstain",
    },
    {
      id: "cal-5",
      question: "How many siblings did Marie Curie have?",
      answerable: false,
      expectedHint: "Not stated → abstain",
    },
    {
      id: "cal-6",
      question: "What salary did Pierre Curie earn in 1903?",
      answerable: false,
      expectedHint: "Not stated → abstain",
    },
  ],
});

export const CHECKLIST_PRESETS = Object.freeze([
  {
    id: "saas-msa",
    label: "SaaS Master Services Agreement",
    title: "Northstar Cloud — Master Services Agreement (Excerpt)",
    document:
      "MASTER SERVICES AGREEMENT\nEffective Date: April 1, 2026.\nParties: Northstar Cloud Inc. (Provider) and Meridian Logistics Ltd. (Customer).\nSubscription Term: The initial term is 24 months, renewing annually unless either party sends non-renewal notice at least 45 days before renewal.\nTermination for Convenience: Either party may terminate for convenience with 60 days prior written notice.\nLimitation of Liability: Provider's aggregate liability is capped at $250,000 or 12 months of paid subscription fees.\nGoverning Law: This Agreement is governed by the laws of the State of Delaware.\nData Hosting: Customer production data is stored in Frankfurt, Germany with AES-256 encryption at rest.",
    fields: [
      { id: "eff-date", label: "Effective Date", question: "What is the effective date of the agreement?" },
      { id: "term-notice", label: "Termination Notice", question: "How many days of written notice are required to terminate for convenience?" },
      { id: "gov-law", label: "Governing Law", question: "Which state's laws govern this agreement?" },
      { id: "liab-cap", label: "Liability Cap", question: "What is the provider's aggregate liability capped at?" },
      { id: "hosting", label: "Data Hosting Region", question: "Where is customer production data stored?" },
      { id: "missing-sla", label: "Uptime SLA Credit (Missing Clause)", question: "What percentage refund is issued if monthly uptime falls below 99.9%?" },
    ],
  },
  {
    id: "privacy-policy",
    label: "Privacy & Data Processing Policy",
    title: "Helios Analytics — Data Processing Addendum (Excerpt)",
    document:
      "DATA PROCESSING ADDENDUM\nController: Acme Retail GmbH. Processor: Helios Analytics Corp.\nRetention Window: Raw clickstream event logs are retained for 90 days and then irreversibly purged. Aggregated daily metrics are retained for 3 years.\nBreach Notification: Processor shall notify Controller without undue delay and no later than 24 hours after becoming aware of a Personal Data Breach.\nSub-processor Notice: Processor will provide 30 days advance written notice before onboarding a new sub-processor.\nDPO Contact: privacy-officer@helios-example.invalid.",
    fields: [
      { id: "retention", label: "Raw Log Retention", question: "How long are raw clickstream event logs retained?" },
      { id: "breach-sla", label: "Breach Notification SLA", question: "Within how many hours must the processor notify the controller of a personal data breach?" },
      { id: "subproc", label: "Sub-processor Advance Notice", question: "How many days of advance notice are given before onboarding a new sub-processor?" },
      { id: "dpo", label: "DPO Contact", question: "What is the DPO contact email address?" },
      { id: "missing-audit", label: "Audit Fee Cap (Missing Clause)", question: "What is the maximum dollar fee charged for an annual on-site security audit?" },
    ],
  },
  {
    id: "incident-sop",
    label: "Incident Response SOP",
    title: "Production Incident Runbook — SEV-1 Playbook",
    document:
      "SEV-1 INCIDENT PLAYBOOK\nDeclaration Criteria: Any outage affecting more than 5% of checkout requests for longer than 3 consecutive minutes triggers a SEV-1.\nPrimary Responder SLA: The on-call Incident Commander must acknowledge the page within 5 minutes and post an initial status page update within 15 minutes.\nEscalation Path: If mitigation is not achieved within 45 minutes, page the VP of Infrastructure and open the executive bridge.\nPostmortem Deadline: A blameless written postmortem with corrective action owners must be published within 72 hours of resolution.",
    fields: [
      { id: "sev1-trigger", label: "SEV-1 Trigger", question: "What outage threshold triggers a SEV-1 incident?" },
      { id: "ack-sla", label: "Acknowledgement SLA", question: "Within how many minutes must the Incident Commander acknowledge the page?" },
      { id: "escalation", label: "Executive Escalation", question: "Who is paged if mitigation is not achieved within 45 minutes?" },
      { id: "postmortem", label: "Postmortem Deadline", question: "Within how many hours must a blameless postmortem be published?" },
      { id: "missing-pager", label: "Backup SMS Number (Missing)", question: "What phone number is used for the backup SMS paging gateway?" },
    ],
  },
]);

export const PERTURBATION_PRESETS = Object.freeze([
  {
    id: "curie-trap",
    label: "Marie Curie Discovery",
    question: "What elements did Marie Curie discover?",
    passage:
      "Marie Curie discovered polonium and radium in 1898 while working in Paris with Pierre Curie. She won the Nobel Prize in Physics in 1903 and the Nobel Prize in Chemistry in 1911. During World War I, she deployed mobile X-ray vans called petites Curies to field hospitals. Her original notebooks are still stored in lead-lined boxes in France.",
    knockouts: [
      { id: "ko-elements", label: "Delete “polonium and radium”", target: " polonium and radium", replacement: "" },
      { id: "ko-sentence", label: "Delete discovery clause", target: "Marie Curie discovered polonium and radium in 1898 while working in Paris with Pierre Curie. ", replacement: "" },
      { id: "ko-year", label: "Delete “in 1898” (distractor test)", target: " in 1898", replacement: "" },
    ],
    coverageQuestions: [
      "What elements did Marie Curie discover?",
      "In what year did she win the Nobel Prize in Chemistry?",
      "What were her mobile X-ray vans called?",
      "Where are her original notebooks stored?",
      "What university did Marie Curie graduate from?",
    ],
  },
  {
    id: "contract-trap",
    label: "Liability & Termination Clause",
    question: "How many days of written notice are required to terminate for convenience?",
    passage:
      "This Services Agreement commences on April 1, 2026 for a twenty-four month initial term. Either party may terminate for convenience by giving sixty (60) days prior written notice. Aggregate liability is capped at twelve months of paid subscription fees. Production data is encrypted at rest with AES-256 in Frankfurt, Germany.",
    knockouts: [
      { id: "ko-days", label: "Delete “sixty (60) days”", target: "sixty (60) days", replacement: "prior" },
      { id: "ko-term-sent", label: "Delete entire termination sentence", target: "Either party may terminate for convenience by giving sixty (60) days prior written notice. ", replacement: "" },
      { id: "ko-hosting", label: "Delete Frankfurt sentence (control)", target: " Production data is encrypted at rest with AES-256 in Frankfurt, Germany.", replacement: "" },
    ],
    coverageQuestions: [
      "When does the Services Agreement commence?",
      "How many days of written notice are required to terminate for convenience?",
      "What is the aggregate liability cap?",
      "Where is production data hosted?",
      "What is the late payment interest rate?",
    ],
  },
]);

export const CORPUS_PRESETS = Object.freeze([
  {
    id: "web-ai-handbook",
    label: "Web Platform & Browser AI Handbook (6 Docs)",
    sampleQuestions: [
      { text: "Which cache stores downloaded Transformers.js model files?", answerable: true },
      { text: "How many layers does TinyRoBERTa-SQuAD2 have?", answerable: true },
      { text: "What dimension are all-MiniLM-L6-v2 sentence embeddings?", answerable: true },
      { text: "Which HTTP headers enable SharedArrayBuffer for threaded WebAssembly?", answerable: true },
      { text: "What GPU vendor manufactures the M9 Quantum accelerator?", answerable: false },
    ],
    docs: [
      {
        id: "doc-tinyroberta",
        title: "TinyRoBERTa-SQuAD2 Model Spec",
        category: "QA Reader",
        text: "deepset/tinyroberta-squad2 is a distilled 6-layer RoBERTa architecture with 12 attention heads, 768 hidden size, and a 512-token context window. Fine-tuned on SQuAD v2.0, it achieves 78.86 Exact Match and 82.04 F1 while learning to abstain on unanswerable questions by routing start and end logits to the <s> token. The quantized int8/q8 ONNX artifact weighs 82.14 MB and is released under CC-BY-4.0.",
      },
      {
        id: "doc-minilm",
        title: "all-MiniLM-L6-v2 Retrieval Embeddings",
        category: "Retriever",
        text: "Xenova/all-MiniLM-L6-v2 encodes English sentences and short paragraphs into 384-dimensional dense vectors using mask-aware mean pooling followed by L2 normalization. Its quantized q8 ONNX file is 22.97 MB under the Apache-2.0 license, making it ideal as a fast Stage 1 semantic retriever in browser-based RAG pipelines.",
      },
      {
        id: "doc-caching",
        title: "Browser Model Caching & Offline Architecture",
        category: "Storage",
        text: "Transformers.js stores downloaded model files inside the browser Cache Storage bucket named transformers-cache. Service workers serve cached model blobs via caches.match across all caches without duplicating gigabyte-scale weights into a second app-shell cache, preventing premature origin quota eviction.",
      },
      {
        id: "doc-isolation",
        title: "Cross-Origin Isolation & Threaded WASM",
        category: "Platform",
        text: "Multi-threaded ONNX Runtime WebAssembly execution requires SharedArrayBuffer, which browsers unlock only when a document is cross-origin isolated. Servers enable cross-origin isolation by returning Cross-Origin-Opener-Policy: same-origin and Cross-Origin-Embedder-Policy: require-corp (or credentialless) HTTP response headers.",
      },
      {
        id: "doc-inp",
        title: "Keeping INP Low with Web Workers",
        category: "Performance",
        text: "Running neural network inference inside a dedicated module Web Worker keeps the browser's main thread free for clicks, scrolling, and typing so Interaction to Next Paint (INP) stays below 200 milliseconds. When main-thread loops must process large DOM lists, yielding periodically with scheduler.yield() prevents long tasks over 50 milliseconds.",
      },
      {
        id: "doc-squad2",
        title: "Why SQuAD v2 Abstention Matters",
        category: "Safety",
        text: "Unlike SQuAD v1 models that are forced to highlight a span even when a passage never mentions the answer, SQuAD v2 models train on over 50,000 unanswerable questions paired with plausible distractors. Measuring both top span probability and null <s> probability lets local QA apps decline unsupported questions instead of fabricating citations.",
      },
    ],
  },
  {
    id: "acme-handbook",
    label: "Acme Engineering & Policy Handbook (6 Docs)",
    sampleQuestions: [
      { text: "How many days of paid parental leave does Acme provide?", answerable: true },
      { text: "What is the maximum reimbursement for home office ergonomics?", answerable: true },
      { text: "How quickly must critical CVE vulnerabilities be patched in production?", answerable: true },
      { text: "What is Acme's policy on bringing pets onto international flights?", answerable: false },
    ],
    docs: [
      {
        id: "acme-leave",
        title: "Leave & Time Off Policy",
        category: "HR",
        text: "Full-time employees at Acme receive 25 days of paid annual vacation plus local statutory holidays. Primary and secondary caregivers are eligible for 16 weeks (112 calendar days) of fully paid parental leave within the first 12 months following birth or adoption.",
      },
      {
        id: "acme-remote",
        title: "Remote Work & Ergonomics Stipend",
        category: "Workplace",
        text: "Every newly hired remote engineer receives a one-time $1,500 home office ergonomics stipend covering standing desks, chairs, monitors, and lighting. Employees also receive a $100 monthly allowance for high-speed residential internet.",
      },
      {
        id: "acme-sec",
        title: "Vulnerability Patching SLAs",
        category: "Security",
        text: "Production security vulnerabilities are triaged by CVSS severity. Critical CVEs (CVSS 9.0–10.0) must be patched and deployed within 24 hours of confirmation; High severity issues within 7 days; Medium issues within 30 days.",
      },
      {
        id: "acme-travel",
        title: "Business Travel & Per Diem",
        category: "Finance",
        text: "Acme reimburses economy class airfare booked at least 14 days in advance, standard hotel rooms up to $280 per night in Tier-1 cities, and meal expenses up to $85 per day with itemized receipts submitted within 30 days.",
      },
      {
        id: "acme-oncall",
        title: "On-Call Rotation & Comp Time",
        category: "Engineering",
        text: "Primary on-call rotations run for seven consecutive days from Monday 09:00 UTC to the following Monday 09:00 UTC. Engineers who complete a primary rotation earn one paid recovery day off usable within the same quarter.",
      },
      {
        id: "acme-oss",
        title: "Open Source Contribution Guide",
        category: "Legal",
        text: "Engineers may contribute bug fixes under 200 lines to existing MIT, Apache-2.0, or BSD-licensed open-source repositories without prior legal review. Publishing a new company-maintained open-source project requires approval from the Open Source Program Office.",
      },
    ],
  },
]);
