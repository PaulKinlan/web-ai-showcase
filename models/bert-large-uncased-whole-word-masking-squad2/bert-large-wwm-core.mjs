// Pure, side-effect-free extractive QA + SQuAD 2.0 abstention domain logic for
// BERT-Large Uncased Whole-Word Masking (SQuAD 2.0), 24-layer / 16-head / 1024-hidden boundary
// sharpness & entropy telemetry, 384/512 sliding-window doc_stride chunking, ragged RFC 4180
// CSV / multi-file parsing, OWASP formula-safe CSV/JSON/Markdown exports, and Stage 1
// all-MiniLM-L12-v2 -> Stage 2 BERT-Large WWM open-book RAG ranking helpers.
//
// Upstream model: deepset/bert-large-uncased-whole-word-masking-squad2
//   (CC-BY-4.0, fine-tuned from google-bert/bert-large-uncased-whole-word-masking on SQuAD 2.0;
//    24 layers, 16 heads, 1024 hidden, 4096 intermediate, 335M params, 80.88 EM / 83.88 F1)
// Loaded ONNX:    onnx-community/bert-large-uncased-whole-word-masking-squad2-ONNX
//   (onnx/model_quantized.onnx: 336,960,166 B = 336.96 MB q8;
//    first-visit: 337,673,798 B = 337.67 MB incl. tokenizer.json 711,396 B + configs 2,236 B)
// Stage 1 MM:     Xenova/all-MiniLM-L12-v2 (Apache-2.0, 34.73 MB q8 via ../all-minilm-l12-v2/worker.js)

export const UPSTREAM_REPO = "deepset/bert-large-uncased-whole-word-masking-squad2";
export const BASE_PRETRAIN_REPO = "google-bert/bert-large-uncased-whole-word-masking";
export const MODEL_REPO = "onnx-community/bert-large-uncased-whole-word-masking-squad2-ONNX";
export const MODEL_FILE = "onnx/model_quantized.onnx";
export const MODEL_BYTES = 336_960_166;
export const MODEL_SIZE_MB = 336.96;
export const TOKENIZER_BYTES = 711_396;
export const CONFIG_BYTES = 2_236; // config.json (811 B) + tokenizer_config.json (1,300 B) + special_tokens_map.json (125 B)
export const FIRST_VISIT_BYTES = MODEL_BYTES + TOKENIZER_BYTES + CONFIG_BYTES; // 337,673,798 B
export const FIRST_VISIT_SIZE_MB = 337.67;
export const MODEL_DTYPE = "q8";
export const LICENSE = "cc-by-4.0";
export const LICENSE_SPDX = "CC-BY-4.0";
export const TASK = "question-answering";
export const ARCHITECTURE =
  "BertForQuestionAnswering (24 layers, 16 heads, 1024 hidden, 335M params, WWM uncased)";
export const NUM_LAYERS = 24;
export const NUM_HEADS = 16;
export const HIDDEN_SIZE = 1024;
export const INTERMEDIATE_SIZE = 4096;
export const PARAM_COUNT_M = 335;
export const VOCAB_SIZE = 30522;
export const DO_LOWER_CASE = true;
export const SQUAD_VERSION = "2.0";
export const MAX_SEQ_LENGTH = 512;
export const DEFAULT_WINDOW_TOKENS = 384;
export const DEFAULT_DOC_STRIDE = 128;
export const DEFAULT_TOPK = 5;
export const DEFAULT_MAX_ANSWER_LEN = 16;
export const MAX_ALLOWED_ANSWER_LEN = 36;
export const DEFAULT_ABSTENTION_THRESHOLD = 0.25;

// Architectural comparison anchor: DistilBERT SQuAD (6 layers, 12 heads, 768 hidden)
export const DISTILBERT_REF_LAYERS = 6;
export const DISTILBERT_REF_HIDDEN = 768;

// Stage 1 Multi-Model Retriever (reusing ../all-minilm-l12-v2/worker.js)
export const STAGE1_REPO = "Xenova/all-MiniLM-L12-v2";
export const STAGE1_UPSTREAM = "sentence-transformers/all-MiniLM-L12-v2";
export const STAGE1_SIZE_MB = 34.73;
export const STAGE1_DTYPE = "q8";
export const STAGE1_DIM = 384;
export const STAGE1_LICENSE = "Apache-2.0";
export const COMBINED_PIPELINE_MB = 372.4;

export function clampNumber(value, min, max, fallback = min) {
  if (value === "" || value === null || value === undefined) return fallback;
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
      if (!Number.isFinite(arr[i])) count += 1;
    }
  }
  return count;
}

/**
 * Numerically stable softmax over an explicit list of valid token indices.
 * For BERT-Large SQuAD 2.0: [0, ctxStart, ..., ctxEnd] where index 0 is [CLS] (null/unanswerable).
 */
export function softmaxOverIndices(logits, indices) {
  const probs = new Float64Array(logits?.length || 0);
  if (!logits || !indices || indices.length === 0) return probs;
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
 * Locate question and context token spans in a BERT WordPiece sequence:
 *   [CLS] question [SEP] context [SEP]  (clsTokenId = 101, sepTokenId = 102)
 */
export function findContextTokenRange(tokenIds, sepTokenId = 102) {
  const ids = tokenIds || [];
  const sepIdx = [];
  for (let i = 0; i < ids.length; i++) {
    if (ids[i] === sepTokenId) sepIdx.push(i);
  }
  if (sepIdx.length >= 2) {
    const firstSep = sepIdx[0];
    const lastSep = sepIdx[sepIdx.length - 1];
    const ctxStart = sepIdx.length >= 3 && sepIdx[1] === firstSep + 1
      ? sepIdx[1] + 1
      : firstSep + 1;
    const ctxEnd = Math.max(ctxStart - 1, lastSep - 1);
    return {
      questionStart: 1,
      questionEnd: Math.max(0, firstSep - 1),
      ctxStart,
      ctxEnd,
      sepIdx,
    };
  }
  if (sepIdx.length === 1) {
    const firstSep = sepIdx[0];
    return {
      questionStart: 1,
      questionEnd: Math.max(0, firstSep - 1),
      ctxStart: firstSep + 1,
      ctxEnd: Math.max(firstSep, ids.length - 1),
      sepIdx,
    };
  }
  return {
    questionStart: 0,
    questionEnd: 0,
    ctxStart: Math.min(1, Math.max(0, ids.length - 1)),
    ctxEnd: Math.max(0, ids.length - 1),
    sepIdx,
  };
}

/**
 * Locate an extracted answer span inside the original context string:
 * 1) Exact match, 2) case-insensitive match (primary for uncased BERT WordPiece),
 * 3) whitespace-collapsed match (reconciles WordPiece punctuation spacing like "99 . 95 %").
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
 * Decode candidate (i <= j) context spans bounded by maxAnswerLen and ranked by
 * startLogit[i] + endLogit[j] (calibrated joint probability = startProbs[i] * endProbs[j]).
 */
export function decodeCandidateSpans({
  startLogits,
  endLogits,
  startProbs,
  endProbs,
  ctxStart,
  ctxEnd,
  topK = DEFAULT_TOPK,
  maxAnswerLen = DEFAULT_MAX_ANSWER_LEN,
}) {
  const k = Math.round(clampNumber(topK, 1, 10, DEFAULT_TOPK));
  const maxLen = Math.round(
    clampNumber(maxAnswerLen, 1, MAX_ALLOWED_ANSWER_LEN, DEFAULT_MAX_ANSWER_LEN),
  );
  if (!startLogits || !endLogits || ctxEnd < ctxStart) return [];

  const cands = [];
  for (let i = ctxStart; i <= ctxEnd; i++) {
    const sl = Number(startLogits[i]);
    if (!Number.isFinite(sl)) continue;
    const sp = Number(startProbs?.[i] ?? 0);
    const maxJ = Math.min(ctxEnd, i + maxLen - 1);
    for (let j = i; j <= maxJ; j++) {
      const el = Number(endLogits[j]);
      if (!Number.isFinite(el)) continue;
      const ep = Number(endProbs?.[j] ?? 0);
      cands.push({
        i,
        j,
        tokenLen: j - i + 1,
        startLogit: sl,
        endLogit: el,
        logitSum: sl + el,
        score: sp * ep,
      });
    }
  }
  cands.sort((a, b) => b.logitSum - a.logitSum);
  return cands.slice(0, Math.max(k * 4, k));
}

/**
 * SQuAD 2.0 abstention decision combining calibrated top span probability,
 * [CLS] null probability P_start([CLS]) * P_end([CLS]), and logit gap (bestSpan - nullLogitSum).
 */
export function decideAbstention(
  topSpanScore,
  nullProb,
  threshold = DEFAULT_ABSTENTION_THRESHOLD,
  spanMinusClsLogit = null,
) {
  const score = Number.isFinite(topSpanScore) ? Math.max(0, topSpanScore) : 0;
  const pNull = Number.isFinite(nullProb) ? clampNumber(nullProb, 0, 1, 0) : 0;
  const rawT = Number(threshold);
  const t = Number.isFinite(rawT) ? Math.min(1, Math.max(0, rawT)) : DEFAULT_ABSTENTION_THRESHOLD;

  const nullBeatsSpan = pNull > score && pNull >= 0.35;
  const negativeLogitGap = Number.isFinite(spanMinusClsLogit) && spanMinusClsLogit < 0;
  const belowThreshold = score < t;
  const abstained = belowThreshold || nullBeatsSpan || (negativeLogitGap && t > 0);

  let verdict = "ANSWERED";
  let verdictTone = "good";
  let reason = `Top span confidence ${(score * 100).toFixed(1)}% clears τ=${
    t.toFixed(2)
  } and outperforms [CLS] null sink (${(pNull * 100).toFixed(1)}%).`;

  if (abstained) {
    verdict = "ABSTAINED (UNANSWERABLE)";
    verdictTone = "warn";
    if (nullBeatsSpan || negativeLogitGap) {
      reason = `[CLS] null sink (${(pNull * 100).toFixed(1)}%${
        Number.isFinite(spanMinusClsLogit) ? `, span−[CLS] ${spanMinusClsLogit.toFixed(2)}` : ""
      }) rejects candidate span (${(score * 100).toFixed(1)}%).`;
    } else {
      reason = `Top span confidence (${
        (score * 100).toFixed(1)
      }%) falls below abstention threshold τ=${t.toFixed(2)}.`;
    }
  }

  return { abstained, verdict, verdictTone, reason, threshold: t, score, nullProb: pNull };
}

/**
 * Compute Shannon entropy (bits) of a discrete probability slice.
 * Lower entropy = sharper 24-layer boundary localization.
 */
export function computeDistributionEntropy(probs) {
  if (!probs || !probs.length) return 0;
  let h = 0;
  let sum = 0;
  for (let i = 0; i < probs.length; i++) {
    const p = Number(probs[i]);
    if (Number.isFinite(p) && p > 0) sum += p;
  }
  if (sum <= 0) return 0;
  for (let i = 0; i < probs.length; i++) {
    const p = Number(probs[i]) / sum;
    if (p > 1e-12) h -= p * Math.log2(p);
  }
  return Math.max(0, h);
}

/**
 * Summarize WordPiece ## subword pieces inside an extracted token span.
 * Whole-Word Masking forces the encoder to reconstruct entire masked words rather than
 * isolated ##suffixes, tightening span start/end alignment across multi-piece words.
 */
export function summarizeWordPieceSpan(tokens, seqStart, seqEnd) {
  if (!Array.isArray(tokens) || seqStart < 0 || seqEnd < seqStart || seqEnd >= tokens.length) {
    return { tokenCount: 0, subwordCount: 0, startsMidWord: false, pieces: [] };
  }
  const pieces = tokens.slice(seqStart, seqEnd + 1);
  let subwordCount = 0;
  for (const p of pieces) {
    if (String(p).startsWith("##")) subwordCount += 1;
  }
  return {
    tokenCount: pieces.length,
    subwordCount,
    startsMidWord: String(pieces[0] ?? "").startsWith("##"),
    pieces,
  };
}

/**
 * Compute 24-layer BERT-Large WWM boundary sharpness & SQuAD 2.0 margin diagnostics.
 */
export function computeBoundarySharpness({
  answers = [],
  startProbs = [],
  endProbs = [],
  clsStartLogit = 0,
  clsEndLogit = 0,
  nullProb = 0,
  tokens = [],
}) {
  const top = answers[0] || null;
  const second = answers[1] || null;
  const topScore = top?.score ?? 0;
  const runnerUpScore = second?.score ?? 0;
  const bestSpanLogitSum = top?.logitSum ?? 0;
  const runnerUpLogitSum = second?.logitSum ?? 0;
  const clsLogitSum = (Number(clsStartLogit) || 0) + (Number(clsEndLogit) || 0);
  const spanMinusClsLogit = bestSpanLogitSum - clsLogitSum;
  const logitMargin = answers.length >= 2 ? bestSpanLogitSum - runnerUpLogitSum : bestSpanLogitSum;

  const startEntropyBits = computeDistributionEntropy(startProbs);
  const endEntropyBits = computeDistributionEntropy(endProbs);
  const meanEntropyBits = (startEntropyBits + endEntropyBits) / 2;

  let startPeak = 0;
  let endPeak = 0;
  for (let i = 0; i < startProbs.length; i++) {
    if (startProbs[i] > startPeak) startPeak = startProbs[i];
  }
  for (let i = 0; i < endProbs.length; i++) {
    if (endProbs[i] > endPeak) endPeak = endProbs[i];
  }

  let subwordTokens = 0;
  for (const t of tokens) {
    if (String(t).startsWith("##")) subwordTokens += 1;
  }

  let sharpnessBand = "diffuse";
  if (meanEntropyBits <= 1.25 && startPeak >= 0.6 && endPeak >= 0.6) {
    sharpnessBand = "razor-sharp";
  } else if (meanEntropyBits <= 2.5) {
    sharpnessBand = "focused";
  }

  return {
    topScore,
    runnerUpScore,
    scoreGap: Math.max(0, topScore - runnerUpScore),
    bestSpanLogitSum,
    runnerUpLogitSum,
    logitMargin,
    clsLogitSum,
    spanMinusClsLogit,
    nullProb,
    startEntropyBits,
    endEntropyBits,
    meanEntropyBits,
    startPeak,
    endPeak,
    subwordTokens,
    sharpnessBand,
    archSummary:
      `${NUM_LAYERS}L/${NUM_HEADS}H/${HIDDEN_SIZE}d WWM vs ${DISTILBERT_REF_LAYERS}L/${DISTILBERT_REF_HIDDEN}d DistilBERT`,
  };
}

/**
 * Segment context string into plain and highlighted [start, end) slices for TextNode / Range / <mark>.
 */
export function segmentContextBySpan(context, start, end) {
  const ctx = String(context ?? "");
  if (!ctx) return [];
  if (
    !Number.isInteger(start) || !Number.isInteger(end) || start < 0 || end <= start ||
    end > ctx.length
  ) {
    return [{ text: ctx, highlighted: false }];
  }
  const out = [];
  if (start > 0) out.push({ text: ctx.slice(0, start), highlighted: false });
  out.push({ text: ctx.slice(start, end), highlighted: true });
  if (end < ctx.length) out.push({ text: ctx.slice(end), highlighted: false });
  return out;
}

/**
 * Token-level sliding-window chunker (384-token window with doc_stride=128 overlap).
 */
export function splitTokenWindows(
  tokens,
  { maxWindowTokens = DEFAULT_WINDOW_TOKENS, docStride = DEFAULT_DOC_STRIDE } = {},
) {
  const arr = Array.isArray(tokens) ? tokens : [];
  if (!arr.length) return [];
  const winLen = Math.round(
    clampNumber(maxWindowTokens, 16, MAX_SEQ_LENGTH, DEFAULT_WINDOW_TOKENS),
  );
  const stride = Math.round(clampNumber(docStride, 1, winLen - 1, DEFAULT_DOC_STRIDE));
  const step = Math.max(1, winLen - stride);

  const windows = [];
  let index = 0;
  for (let start = 0; start < arr.length; start += step) {
    const end = Math.min(arr.length, start + winLen);
    windows.push({ index, tokenStart: start, tokenEnd: end, tokens: arr.slice(start, end) });
    index += 1;
    if (end >= arr.length) break;
  }
  return windows;
}

/**
 * Split long passage into overlapping character windows snapped to word boundaries for doc_stride QA.
 */
export function splitContextWindows(context, { maxChars = 1150, strideChars = 350 } = {}) {
  const ctx = String(context ?? "");
  if (!ctx) return [];
  const maxLen = Math.round(clampNumber(maxChars, 300, 2600, 1150));
  const stride = Math.round(clampNumber(strideChars, 80, Math.floor(maxLen * 0.7), 350));
  if (ctx.length <= maxLen) return [{ index: 0, start: 0, end: ctx.length, text: ctx }];

  const windows = [];
  let start = 0;
  let index = 0;
  while (start < ctx.length) {
    let end = Math.min(ctx.length, start + maxLen);
    if (end < ctx.length) {
      const ws = ctx.lastIndexOf(" ", end);
      if (ws > start + Math.floor(maxLen * 0.65)) end = ws;
    }
    windows.push({ index, start, end, text: ctx.slice(start, end) });
    index += 1;
    if (end >= ctx.length) break;
    let nextStart = Math.max(start + 1, end - stride);
    if (nextStart > 0 && nextStart < ctx.length) {
      const ws = ctx.indexOf(" ", nextStart);
      if (ws > nextStart && ws < end - 40) nextStart = ws + 1;
    }
    start = nextStart;
  }
  return windows;
}

/**
 * Merge candidate spans across sliding windows by global best span−[CLS] logit margin & joint score.
 */
export function mergeWindowAnswers(windowRuns, threshold = DEFAULT_ABSTENTION_THRESHOLD) {
  let best = null;
  let totalNan = 0;
  for (const run of windowRuns || []) {
    totalNan += run?.nanCount ?? 0;
    const top = run?.answers?.[0];
    if (!top) continue;
    const globalStart = top.located ? run.windowStart + top.start : -1;
    const globalEnd = top.located ? run.windowStart + top.end : -1;
    const spanGap = Number.isFinite(run.spanMinusClsLogit)
      ? run.spanMinusClsLogit
      : (top.logitSum ?? 0);
    const rankScore = spanGap + (top.score ?? 0) * 2;
    if (!best || rankScore > best.rankScore) {
      best = {
        windowIndex: run.windowIndex,
        answer: top.answer,
        score: top.score ?? 0,
        logitSum: top.logitSum ?? 0,
        nullProb: run.nullProb ?? 0,
        spanMinusClsLogit: spanGap,
        start: globalStart,
        end: globalEnd,
        located: Boolean(top.located),
        rankScore,
      };
    }
  }
  if (!best) {
    return {
      windowIndex: -1,
      answer: "",
      score: 0,
      logitSum: 0,
      nullProb: 1,
      spanMinusClsLogit: -10,
      abstained: true,
      start: -1,
      end: -1,
      located: false,
      nanCount: totalNan,
    };
  }
  const decision = decideAbstention(best.score, best.nullProb, threshold, best.spanMinusClsLogit);
  return { ...best, abstained: decision.abstained, verdict: decision.verdict, nanCount: totalNan };
}

// ─── Ragged RFC 4180 CSV & Multi-Format Upload Parsing ───────────────────────────────────────

export function parseRfc4180Csv(text) {
  const src = String(text ?? "").replace(/\r\n?/g, "\n");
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
    } else if (ch === "\n") {
      row.push(cell);
      if (row.some((c) => c.trim() !== "")) rows.push(row);
      row = [];
      cell = "";
    } else {
      cell += ch;
    }
  }
  row.push(cell);
  if (row.some((c) => c.trim() !== "")) rows.push(row);
  return rows;
}

export function autoSelectContextColumn(rows) {
  if (!Array.isArray(rows) || !rows.length) {
    return { hasHeader: false, colIndex: 0, colName: "passage", dataRows: [] };
  }
  const first = rows[0].map((c) => String(c ?? "").trim());
  const headerRe =
    /^(text|context|passage|body|content|clause|policy|contract|handbook|document|doc|notes)$/i;
  const exactIdx = first.findIndex((h) => headerRe.test(h));
  const looksLikeHeader = exactIdx >= 0 ||
    (rows.length > 1 && first.every((h) => h.length > 0 && h.length <= 36 && !/[.!?]/.test(h)));
  const dataRows = looksLikeHeader ? rows.slice(1) : rows;
  if (!dataRows.length) {
    return {
      hasHeader: looksLikeHeader,
      colIndex: Math.max(0, exactIdx),
      colName: first[Math.max(0, exactIdx)] || "passage",
      dataRows: [],
    };
  }
  if (exactIdx >= 0) {
    return { hasHeader: true, colIndex: exactIdx, colName: first[exactIdx], dataRows };
  }

  let maxCols = 0;
  for (const r of dataRows) maxCols = Math.max(maxCols, r.length);
  let bestCol = 0;
  let bestLen = -1;
  for (let c = 0; c < maxCols; c++) {
    let total = 0;
    let count = 0;
    for (const r of dataRows) {
      const val = String(r[c] ?? "").trim();
      if (val) {
        total += val.length;
        count += 1;
      }
    }
    const mean = count ? total / count : 0;
    if (mean > bestLen) {
      bestLen = mean;
      bestCol = c;
    }
  }
  return {
    hasHeader: looksLikeHeader,
    colIndex: bestCol,
    colName: looksLikeHeader ? first[bestCol] || `col_${bestCol}` : `col_${bestCol}`,
    dataRows,
  };
}

export function parseUploadedDocumentOrBatch(filename, rawText) {
  const name = String(filename || "uploaded.txt");
  const lower = name.toLowerCase();
  const text = String(rawText ?? "").replace(/\r\n?/g, "\n").trim();
  if (!text) throw new Error(`File "${name}" is empty.`);

  if (lower.endsWith(".json")) {
    let parsed;
    try {
      parsed = JSON.parse(text);
    } catch (err) {
      throw new Error(`Invalid JSON in "${name}": ${err?.message || err}`);
    }
    if (Array.isArray(parsed)) {
      const docs = [];
      const questions = [];
      parsed.forEach((item, idx) => {
        if (typeof item === "string" && item.trim()) {
          docs.push({ id: `${name}#${idx + 1}`, title: `${name} #${idx + 1}`, text: item.trim() });
        } else if (item && typeof item === "object") {
          const body = String(
            item.context ?? item.passage ?? item.text ?? item.body ?? item.content ?? "",
          ).trim();
          const title = String(item.title ?? item.name ?? item.id ?? `${name} #${idx + 1}`);
          if (body) docs.push({ id: `${name}#${idx + 1}`, title, text: body });
          const q = String(item.question ?? "").trim();
          if (q) {
            questions.push({
              key: item.key ?? `q-${idx + 1}`,
              label: item.label ?? `Question ${idx + 1}`,
              question: q,
              selected: true,
            });
          }
        }
      });
      if (!docs.length && !questions.length) {
        throw new Error(
          `JSON array in "${name}" had no readable context/passage or question fields.`,
        );
      }
      return { kind: "json", docs, questions };
    }
    if (parsed && typeof parsed === "object") {
      const docs = [];
      const arrDocs = Array.isArray(parsed.documents)
        ? parsed.documents
        : Array.isArray(parsed.docs)
        ? parsed.docs
        : Array.isArray(parsed.passages)
        ? parsed.passages
        : null;
      if (arrDocs) {
        arrDocs.forEach((d, idx) => {
          const body = typeof d === "string"
            ? d.trim()
            : String(d?.context ?? d?.passage ?? d?.text ?? d?.body ?? "").trim();
          if (body) {
            docs.push({
              id: `${name}#${idx + 1}`,
              title: d?.title || `${name} #${idx + 1}`,
              text: body,
            });
          }
        });
      } else {
        const body = String(parsed.context ?? parsed.passage ?? parsed.text ?? parsed.body ?? "")
          .trim();
        if (body) docs.push({ id: name, title: parsed.title || name, text: body });
      }
      const questions = Array.isArray(parsed.questions)
        ? parsed.questions
          .map((q, idx) => {
            if (typeof q === "string" && q.trim()) {
              return {
                key: `q-${idx + 1}`,
                label: `Question ${idx + 1}`,
                question: q.trim(),
                selected: true,
              };
            }
            if (q && typeof q === "object" && String(q.question || "").trim()) {
              return {
                key: String(q.key || `q-${idx + 1}`),
                label: String(q.label || `Question ${idx + 1}`),
                question: String(q.question).trim(),
                selected: q.selected !== false,
              };
            }
            return null;
          })
          .filter(Boolean)
        : [];
      if (!docs.length && !questions.length) {
        throw new Error(
          `JSON object in "${name}" contained no readable document text or questions.`,
        );
      }
      return { kind: "json", docs, questions };
    }
    throw new Error(`JSON in "${name}" must be an object or array.`);
  }

  if (lower.endsWith(".csv")) {
    const rows = parseRfc4180Csv(text);
    const sel = autoSelectContextColumn(rows);
    const docs = [];
    const questions = [];
    const header = sel.hasHeader ? rows[0].map((c) => String(c ?? "").trim().toLowerCase()) : [];
    const qCol = header.findIndex((h) => h === "question" || h === "query");
    const titleCol = header.findIndex((h) =>
      h === "title" || h === "doc" || h === "name" || h === "id"
    );

    sel.dataRows.forEach((r, idx) => {
      const body = String(r[sel.colIndex] ?? "").trim();
      if (body) {
        const title = titleCol >= 0 && r[titleCol]
          ? String(r[titleCol]).trim()
          : `${name} row ${idx + 1}`;
        docs.push({ id: `${name}#${idx + 1}`, title, text: body });
      }
      if (qCol >= 0 && String(r[qCol] ?? "").trim()) {
        questions.push({
          key: `csv-q-${idx + 1}`,
          label: `Row ${idx + 1}`,
          question: String(r[qCol]).trim(),
          selected: true,
        });
      }
    });
    if (!docs.length) {
      throw new Error(`CSV "${name}" had no non-empty rows in column "${sel.colName}".`);
    }
    return { kind: "csv", docs, questions, selectedColumn: sel.colName };
  }

  return { kind: "text", docs: [{ id: name, title: name, text }], questions: [] };
}

// ─── OWASP Formula-Safe CSV, Markdown, and JSON Exports ──────────────────────────────────────

const FORMULA_TRIGGER_RE = /^[=+\-@\t\r]/;

export function escapeCsvCell(value) {
  let str = String(value ?? "");
  if (FORMULA_TRIGGER_RE.test(str) || /^\s+[=+\-@]/.test(str)) {
    str = `'${str}`;
  }
  if (/[",\r\n]/.test(str)) {
    return `"${str.replace(/"/g, '""')}"`;
  }
  return str;
}

export function formatExportCsv(rows, columns) {
  const cols = Array.isArray(columns) && columns.length ? columns : Object.keys(rows?.[0] || {});
  const header = cols.map((c) => escapeCsvCell(c)).join(",");
  const body = (rows || []).map((r) => cols.map((c) => escapeCsvCell(r?.[c] ?? "")).join(","));
  return [header, ...body].join("\r\n") + "\r\n";
}

export function formatExtractionMarkdown({ documentTitle, rows, summary = {} }) {
  const lines = [
    `# BERT-Large WWM SQuAD 2.0 Extraction Ledger — ${documentTitle || "Document"}`,
    "",
    `- **Upstream checkpoint:** \`${UPSTREAM_REPO}\` (\`${BASE_PRETRAIN_REPO}\` backbone, ${LICENSE_SPDX})`,
    `- **Loaded ONNX:** \`${MODEL_REPO}\` (\`${MODEL_DTYPE}\` WASM, ${MODEL_SIZE_MB} MB ONNX / ${FIRST_VISIT_SIZE_MB} MB first visit)`,
    `- **Mean latency:** ${Number(summary.meanMs ?? 0).toFixed(1)} ms · **NaNs:** ${
      summary.nanCount ?? 0
    }`,
    "",
    "| Field | Question | Extracted Answer | Status | Score / P([CLS]) | Citation |",
    "| --- | --- | --- | --- | --- | --- |",
  ];
  for (const r of rows || []) {
    const clean = (s) => String(s ?? "").replace(/\|/g, "\\|").replace(/\r?\n/g, " ");
    const spanTxt = r.abstained ? "[ABSTAINED]" : clean(r.answer || "—");
    const statusTxt = r.abstained ? "ABSTAINED" : "ANSWERED";
    const citeTxt = r.located ? `[${r.start}..${r.end}]` : "[unlocated]";
    const scoreTxt = `${(Number(r.score ?? 0) * 100).toFixed(2)}% / ${
      (Number(r.nullProb ?? 0) * 100).toFixed(1)
    }%`;
    lines.push(
      `| ${clean(r.label)} | ${
        clean(r.question)
      } | ${spanTxt} | ${statusTxt} | ${scoreTxt} | ${citeTxt} |`,
    );
  }
  return lines.join("\n") + "\n";
}

export function formatExportJson(payload) {
  return JSON.stringify(
    {
      schemaVersion: 1,
      exportedAt: new Date().toISOString(),
      upstreamModel: UPSTREAM_REPO,
      basePretrainModel: BASE_PRETRAIN_REPO,
      loadedModel: MODEL_REPO,
      architecture: ARCHITECTURE,
      dtype: MODEL_DTYPE,
      sizeMB: FIRST_VISIT_SIZE_MB,
      license: LICENSE_SPDX,
      doLowerCase: DO_LOWER_CASE,
      vocabSize: VOCAB_SIZE,
      squadVersion: SQUAD_VERSION,
      ...payload,
    },
    null,
    2,
  );
}

// ─── Stage 1 (all-MiniLM-L12-v2) -> Stage 2 (BERT-Large WWM SQuAD2) Helpers ──────────────────

export function cosineSimilarity(a, b) {
  if (!a || !b || a.length !== b.length || !a.length) return 0;
  let dot = 0;
  let na = 0;
  let nb = 0;
  for (let i = 0; i < a.length; i++) {
    const x = Number(a[i]);
    const y = Number(b[i]);
    if (!Number.isFinite(x) || !Number.isFinite(y)) continue;
    dot += x * y;
    na += x * x;
    nb += y * y;
  }
  const denom = Math.sqrt(na) * Math.sqrt(nb);
  return denom > 0 ? dot / denom : 0;
}

export function rankPassagesByEmbedding(queryVec, passageVecs, passages, topK = 3) {
  const k = Math.round(clampNumber(topK, 1, Math.max(1, passages?.length || 1), 3));
  const scored = (passages || []).map((p, idx) => ({
    index: idx,
    id: p.id || `doc-${idx + 1}`,
    title: p.title || `Passage ${idx + 1}`,
    text: p.text || "",
    similarity: cosineSimilarity(queryVec, passageVecs?.[idx]),
  }));
  scored.sort((a, b) => b.similarity - a.similarity);
  return scored.slice(0, k).map((item, rankIdx) => ({ ...item, stage1Rank: rankIdx + 1 }));
}

export function aggregateOpenBookResults(
  stage1Shortlist,
  stage2Runs,
  threshold = DEFAULT_ABSTENTION_THRESHOLD,
) {
  const rows = [];
  let totalNan = 0;
  for (let i = 0; i < (stage1Shortlist || []).length; i++) {
    const doc = stage1Shortlist[i];
    const qa = stage2Runs?.[i];
    if (!qa) continue;
    totalNan += qa.nanCount ?? 0;
    const top = qa.answers?.[0] || null;
    const decision = decideAbstention(
      qa.topScore ?? 0,
      qa.nullProb ?? 0,
      threshold,
      qa.spanMinusClsLogit,
    );
    const rankScore = decision.abstained
      ? -100 + (qa.spanMinusClsLogit ?? -10)
      : (qa.spanMinusClsLogit ?? 0) + (qa.topScore ?? 0) * 3 + doc.similarity;
    rows.push({
      id: doc.id,
      title: doc.title,
      text: doc.text,
      stage1Rank: doc.stage1Rank,
      similarity: doc.similarity,
      answer: top?.answer ?? "",
      start: top?.start ?? -1,
      end: top?.end ?? -1,
      located: Boolean(top?.located),
      topScore: qa.topScore ?? 0,
      nullProb: qa.nullProb ?? 0,
      spanMinusClsLogit: qa.spanMinusClsLogit ?? 0,
      abstained: decision.abstained,
      verdict: decision.verdict,
      ms: qa.ms ?? 0,
      rankScore,
    });
  }
  rows.sort((a, b) => b.rankScore - a.rankScore);
  const winner = rows.find((r) => !r.abstained) || null;
  return {
    winner,
    corpusAbstained: winner === null,
    rows,
    nanCount: totalNan,
  };
}

// ─── Curated Presets, Basics Probes, Practical Templates, Wild Stress Probes, MM Corpora ─────

export const OVERVIEW_PRESETS = [
  {
    id: "cloud-sla",
    label: "Cloud SLA & Incident Policy",
    context:
      "Helios Cloud guarantees 99.95% monthly uptime for multi-region Kubernetes clusters under the Enterprise SLA. Priority-1 outages trigger a 15-minute pager response and mandatory postmortem publication within 72 hours. Planned maintenance windows occur Sundays between 02:00 and 04:00 UTC and are excluded from downtime credits.",
    questions: [
      {
        text: "What monthly uptime does Helios Cloud guarantee?",
        tag: "Answerable",
        answerable: true,
      },
      {
        text: "How quickly must Priority-1 outages receive a pager response?",
        tag: "Answerable",
        answerable: true,
      },
      {
        text: "What is the annual per-seat fee for Enterprise support?",
        tag: "SQuAD 2.0 Trap",
        answerable: false,
      },
    ],
  },
  {
    id: "clinical-sop",
    label: "Clinical Trial Protocol",
    context:
      "Phase III protocol CT-408 enrolls 1,240 adult participants across 18 European cardiology clinics. Primary endpoint assessment measures systolic blood pressure reduction after 24 weeks of once-daily oral dosing at 40 mg. Unblinded interim safety reviews are conducted quarterly by an independent Data Monitoring Committee in Basel.",
    questions: [
      {
        text: "How many adult participants does protocol CT-408 enroll?",
        tag: "Answerable",
        answerable: true,
      },
      {
        text: "Where is the independent Data Monitoring Committee based?",
        tag: "Answerable",
        answerable: true,
      },
      {
        text: "Which pharmaceutical company manufactures the placebo?",
        tag: "SQuAD 2.0 Trap",
        answerable: false,
      },
    ],
  },
  {
    id: "eu-ai-act",
    label: "EU AI Act Obligations",
    context:
      "Under Regulation (EU) 2024/1689, providers of high-risk AI systems must maintain technical documentation and automatically generated event logs for at least six months unless national law specifies longer retention. General-purpose AI transparency obligations apply 12 months after entry into force, whereas prohibited practices ban took effect after 6 months.",
    questions: [
      {
        text: "How long must high-risk AI providers keep event logs?",
        tag: "Answerable",
        answerable: true,
      },
      {
        text: "When did the ban on prohibited AI practices take effect?",
        tag: "Answerable",
        answerable: true,
      },
      {
        text: "What maximum fine applies to open-source hobbyist developers?",
        tag: "SQuAD 2.0 Trap",
        answerable: false,
      },
    ],
  },
  {
    id: "supply-contract",
    label: "Maritime Freight Contract",
    context:
      "Meridian Logistics agrees to transport 420 refrigerated TEU containers monthly from Rotterdam to Halifax aboard ice-class vessel MV Borealis. Demurrage accrues at $1,850 per container per day after a 48-hour free discharge period. Force majeure notices must be delivered via signed EDI dispatch within 24 hours of port closure.",
    questions: [
      {
        text: "How much demurrage accrues per container per day?",
        tag: "Answerable",
        answerable: true,
      },
      {
        text: "Which vessel carries the containers from Rotterdam to Halifax?",
        tag: "Answerable",
        answerable: true,
      },
      {
        text: "What fuel surcharge rate applies during winter storms?",
        tag: "SQuAD 2.0 Trap",
        answerable: false,
      },
    ],
  },
  {
    id: "chip-fab",
    label: "3nm Fab Yield Note",
    context:
      "Fab 14 Line B achieved 84.6% defect-free wafer yield on the N3E logic process during Q3 using 13.5 nm extreme ultraviolet lithography. Cleanroom particle counts stayed below 3.2 particles per cubic meter at 0.1 micron sensitivity, while copper-cobalt barrier anneal temperature was held at 385 degrees Celsius.",
    questions: [
      {
        text: "What defect-free wafer yield did Fab 14 Line B achieve?",
        tag: "Answerable",
        answerable: true,
      },
      {
        text: "What wavelength is used for the extreme ultraviolet lithography?",
        tag: "Answerable",
        answerable: true,
      },
      {
        text: "How many backup power generators does Fab 14 maintain?",
        tag: "SQuAD 2.0 Trap",
        answerable: false,
      },
    ],
  },
];

export function getOverviewPreset(id) {
  return OVERVIEW_PRESETS.find((p) => p.id === id) || OVERVIEW_PRESETS[0];
}

export const BASICS_PROBES = [
  {
    id: "wwm-compound",
    label: "WWM Multi-Piece Boundary",
    context:
      "Continuous electrocardiography telemetry flagged intermittent atrial fibrillation after administering 150 milligrams of amiodarone intravenously over ten minutes in Ward 4B.",
    question: "Which medication was administered intravenously in Ward 4B?",
    note:
      "Whole-Word Masking forces the 24-layer encoder to align span start/end logits across multi-piece biomedical WordPieces (amiodarone).",
  },
  {
    id: "boundary-precision",
    label: "24-Layer Modifier Boundary",
    context:
      "The revised Series B term sheet sets a $42.5 million pre-money valuation cap with a 1.0x non-participating liquidation preference, replacing the earlier $35 million draft.",
    question: "What is the revised pre-money valuation cap?",
    note:
      "Tests sharp boundary localization excluding surrounding distractors ($35 million) and preserving currency + unit.",
  },
  {
    id: "squad2-null-sink",
    label: "SQuAD 2.0 [CLS] Null Sink",
    context:
      "Northern Rail operates electric commuter trains every 12 minutes between Central Station and Harbor Pier from 05:30 until 23:45 on weekdays.",
    question: "What is the price of an annual commuter rail pass?",
    note:
      "Because SQuAD 2.0 trains [CLS] as the unanswerable sink, start/end logits concentrate at index 0 rather than forcing a fake span.",
  },
  {
    id: "long-stride-probe",
    label: ">384-Tok doc_stride Chunk",
    context:
      "Section 1 covers legacy billing schedules from 2019 where annual audits were filed in Chicago and stored in cold tape vaults for 36 months under archived general-ledger batch codes and regional tax reconciliations across Midwestern municipal transit authorities. " +
      "Section 2 summarizes routine regional compliance logs, backup generator battery inspections, quarterly access-badge renewals, fire-door latch audits, and preventive HVAC chiller servicing across branch offices in Seattle, Austin, Denver, Boston, Phoenix, and Minneapolis. " +
      "Section 3 outlines physical perimeter security, badge turnstile calibrations, visitor escort logs, loading-dock manifest checks, air-filtration particulate logs, and fire-suppression pressure checks performed every Tuesday morning by licensed facilities contractors. " +
      "Section 4 records standard procurement approvals, vendor onboarding questionnaires, ergonomic workstation stipends, travel reimbursement ceilings, office supply replenishment ledgers, and internal courier schedules for routine administrative filings across regional hubs. " +
      "Section 5 documents legacy network routing tables, redundant fiber-optic trenching maps, uninterruptible power supply load-bank tests, diesel fuel-polishing schedules, and emergency generator reserves maintained across regional colocation cages in Virginia and Oregon. " +
      "Section 6 catalogs historical software release checklists, QA regression sign-off sheets, container registry pruning policies, static analysis lint exemptions, dependency license inventories, and quarterly disaster-recovery tabletop exercise attendance rosters. " +
      "Section 7 details archive media migration timelines, optical disc integrity checksums, warehouse shelving seismic bracing certifications, shredding vendor chain-of-custody receipts, and annual insurance underwriter property walkthrough reports from 2021 through 2025. " +
      "Section 8 records quarterly vendor business reviews, freight carrier fuel-surcharge adjustments, municipal recycling compliance certificates, ergonomic chair warranty claims, catering invoice reconciliations, and internal auditorium AV equipment checkout logs across European branch offices. " +
      "Section 9 summarizes historical fleet vehicle maintenance intervals, snow-tire seasonal changeover logs, parking garage gate transponder inventories, badge printer ribbon stock counts, and courier bicycle locker assignments recorded between 2018 and 2024. " +
      "Section 10 (Addendum 2026): Following the final board resolution, the primary cryptographic signing key escrow was relocated exclusively to Zurich Vault Z-94 under dual hardware-security-module custody.",
    question: "Where was the primary cryptographic signing key escrow relocated in Addendum 2026?",
    note:
      "Exceeds 512 tokens so single-pass truncation clips Section 8 completely; overlapping 384-tok doc_stride windows rescue Zurich Vault Z-94.",
  },
];

export const PRACTICAL_TEMPLATES = [
  {
    id: "nda-contract",
    label: "NDA & MSA Contract",
    title: "Master Services & Mutual NDA",
    document:
      "This Mutual Non-Disclosure and Master Services Agreement is entered into by Northstar Robotics Inc. and Veridian Sensors GmbH on March 14, 2026. Confidential technical specifications remain protected for 5 years after termination. Either party may terminate for convenience upon 45 days written notice. Aggregate liability under this Agreement is capped at $2,500,000, and any dispute shall be resolved by arbitration in Zurich under Swiss substantive law.",
    questions: [
      {
        key: "counterparty",
        label: "Counterparty",
        question: "Which German company signed the agreement with Northstar Robotics Inc.?",
      },
      {
        key: "effective_date",
        label: "Effective Date",
        question: "On what date was the agreement entered into?",
      },
      {
        key: "survival",
        label: "NDA Survival",
        question:
          "How long do confidential technical specifications remain protected after termination?",
      },
      {
        key: "liability_cap",
        label: "Liability Cap",
        question: "What is the aggregate liability cap under this Agreement?",
      },
      {
        key: "trap_royalty",
        label: "Royalty Trap (Unans.)",
        question: "What patent royalty percentage applies to hardware units?",
      },
    ],
  },
  {
    id: "infosec-policy",
    label: "InfoSec & Incident Policy",
    title: "Enterprise Information Security Policy v4.2",
    document:
      "All production administrative accounts must enforce FIDO2 hardware security keys with 12-hour session timeouts. Critical CVE vulnerabilities (CVSS >= 9.0) must be patched within 24 hours of vendor advisory publication. Customer backups are encrypted with AES-256-GCM using keys rotated every 90 days in KMS. Security incident notifications to enterprise tenants must be dispatched within 4 hours of confirmed unauthorized data exposure.",
    questions: [
      {
        key: "mfa",
        label: "Admin MFA",
        question: "What authentication standard must production administrative accounts enforce?",
      },
      {
        key: "patch_sla",
        label: "Critical Patch SLA",
        question: "Within how many hours must critical CVE vulnerabilities be patched?",
      },
      {
        key: "cipher",
        label: "Backup Encryption",
        question: "Which encryption algorithm protects customer backups?",
      },
      {
        key: "rotation",
        label: "Key Rotation",
        question: "How often are KMS encryption keys rotated?",
      },
      {
        key: "trap_bugbounty",
        label: "Bounty Trap (Unans.)",
        question: "What is the maximum dollar payout for a bug bounty report?",
      },
    ],
  },
  {
    id: "employee-handbook",
    label: "Employee Handbook",
    title: "2026 Employee Benefits & Leave Handbook",
    document:
      "Full-time employees accrue 22 days of paid annual leave per calendar year and receive 16 weeks of fully paid parental leave within 12 months of birth or adoption. The annual home-office ergonomics stipend is $1,200, reimbursed through Expensify within 10 business days. Standard core collaboration hours run from 10:00 to 15:00 in the employee's local time zone, and tuition reimbursement covers up to $5,250 annually for accredited courses.",
    questions: [
      {
        key: "pto",
        label: "Annual Leave",
        question: "How many days of paid annual leave do full-time employees accrue?",
      },
      {
        key: "parental",
        label: "Parental Leave",
        question: "How many weeks of paid parental leave do employees receive?",
      },
      {
        key: "ergo",
        label: "Ergonomics Stipend",
        question: "What is the annual home-office ergonomics stipend?",
      },
      {
        key: "tuition",
        label: "Tuition Limit",
        question: "How much does tuition reimbursement cover annually?",
      },
      {
        key: "trap_sabbatical",
        label: "Sabbatical Trap (Unans.)",
        question: "After how many years of tenure are employees eligible for an 8-week sabbatical?",
      },
    ],
  },
];

export const WILD_PROBES = [
  {
    id: "negation-flip",
    label: "Negation Flip (Abstain)",
    kind: "unanswerable",
    context:
      "Under the 2026 compliance directive, customer telemetry streams were explicitly prohibited from routing through Tokyo or Singapore data centers, and all EU traffic stayed inside Frankfurt.",
    flippedContext:
      "Under the 2026 compliance directive, customer telemetry streams were routed directly through Tokyo data centers for low-latency Pacific replication.",
    question: "Why were customer telemetry streams routed through Tokyo?",
    expectation:
      "Negated passage should trigger higher [CLS] null probability / abstention vs affirmative flip.",
  },
  {
    id: "date-distractor",
    label: "Date Distractor (3 Dates)",
    kind: "answerable",
    context:
      "The draft charter was circulated on January 9, 2024, ratified by shareholders on May 18, 2024, and the final merger officially closed on November 3, 2024 after antitrust clearance.",
    question: "When did the final merger officially close?",
    expectedSubstring: "November 3, 2024",
    expectation:
      "Must pick closing date (November 3, 2024) over draft (January 9) and ratification (May 18).",
  },
  {
    id: "number-distractor",
    label: "Numeric Distractor",
    kind: "answerable",
    context:
      "Server rack A-12 draws 4.8 kW at peak load, whereas cooling loop B-7 circulates 19 liters per minute and rack A-14 is provisioned for 11.2 kW under full GPU saturation.",
    question: "How much power does server rack A-14 draw under full GPU saturation?",
    expectedSubstring: "11.2 kW",
    expectation: "Must bind 11.2 kW to rack A-14 instead of 4.8 kW (rack A-12) or 19 liters.",
  },
  {
    id: "unanswerable-trap",
    label: "Unanswerable Entity Trap",
    kind: "unanswerable",
    context:
      "Atlas BioLabs completed Phase II dosing of compound ABL-204 in 96 patients with zero treatment-related discontinuations over 12 weeks in Munich.",
    question: "What was the stock ticker price of Atlas BioLabs after the Phase II readout?",
    expectation:
      "SQuAD 2.0 [CLS] null sink should trigger honest abstention (entity overlap without answer).",
  },
  {
    id: "long-stride-haystack",
    label: ">384-Tok doc_stride Haystack",
    kind: "long",
    context:
      "Paragraph 1: Historical archival records from 1998 describe analog telemetry relays installed across alpine weather stations in Austria and Bavaria with manual magnetic tape cartridges swapped biweekly by field engineers using tracked snowcats during winter storms. " +
      "Paragraph 2: Subsequent municipal upgrades replaced diesel heaters with solar battery enclosures, added redundant barometric pressure sensors, calibrated ultrasonic anemometers, installed heated tipping-bucket rain gauges, and standardized galvanized steel mounting masts at 3,100 meters elevation. " +
      "Paragraph 3: Administrative procurement memos detail winter helicopter charter schedules, avalanche transceiver safety kits, satellite handset billing codes, synthetic cold-weather lubricant specifications, insulated enclosure gasket replacements, and spare lithium cell inventory counts across five valley depots. " +
      "Paragraph 4: Routine environmental impact disclosures cover migratory bird flight corridors, spring snowpack runoff sampling, low-glare anti-reflective solar panel coatings, wildlife fencing clearances, and noise-dampening acoustic shrouds around auxiliary enclosure vents. " +
      "Paragraph 5: Regional grid coordination notes record seasonal transformer tap adjustments, lightning arrestor ground-impedance measurements, surge suppression cartridge inspections, and annual civil aviation obstacle-beacon luminance verifications filed with provincial transport regulators. " +
      "Paragraph 6: Legacy telemetry archive manifests list paper strip-chart serial numbers, microfiche reel indexes, calibrated thermometer mercury-free retrofits, anemometer bearing lubrication intervals, and retired VHF repeater frequencies decommissioned between 2008 and 2020. " +
      "Paragraph 7: Field station structural engineering appendices document concrete anchor-bolt torque inspections, guy-wire tension turnbuckle logs, alpine trail marker repainting schedules, snow-stake visibility flags, and seasonal permafrost thaw monitoring stakes along the northern ridge. " +
      "Paragraph 8: Regional meteorological coordination reports catalog historical barometer cross-calibrations, rain-gauge siphon cleanings, solar charge-controller firmware hashes, anodized aluminum junction-box desiccant packs, and spare thermistor probe storage bins at valley base camps. " +
      "Paragraph 9: Following the 2026 fiber backbone cutover, the emergency satellite uplink beacon was assigned exclusively to callsign ALPINE-OMEGA-77 on transponder channel 14B.",
    question: "What callsign was assigned to the emergency satellite uplink beacon in 2026?",
    expectedSubstring: "ALPINE-OMEGA-77",
    expectation:
      "Single-pass 512-tok truncation clips Paragraph 7; overlapping doc_stride windows rescue ALPINE-OMEGA-77.",
  },
  {
    id: "wwm-subword",
    label: "WWM Technical Compound",
    kind: "answerable",
    context:
      "Post-quantum TLS handshakes negotiated ML-KEM-768 key encapsulation paired with Ed25519 certificate signatures to protect long-lived archival streams against harvest-now-decrypt-later attacks.",
    question: "Which key encapsulation mechanism was negotiated for post-quantum TLS handshakes?",
    expectedSubstring: "ML-KEM-768",
    expectation:
      "Verifies uncased WordPiece span boundaries across hyphenated cryptographic identifiers.",
  },
  {
    id: "temporal-amendment",
    label: "Amendment Supersession",
    kind: "answerable",
    context:
      "Originally the vendor onboarding SLA required 14 business days for sanctions screening; however, Amendment 3 effective February 2026 shortened the binding SLA to 3 business days.",
    question: "Under Amendment 3, what is the binding vendor onboarding SLA?",
    expectedSubstring: "3 business days",
    expectation:
      "Must extract the amended SLA (3 business days) rather than the superseded 14 business days.",
  },
];

export const MULTIMODEL_PRESETS = [
  {
    id: "security-playbook",
    label: "Security Playbook (Answerable)",
    question: "How quickly must exposed production KMS credentials be revoked?",
    passages: [
      {
        id: "sec-1",
        title: "Credential Compromise Runbook",
        text:
          "When a production KMS credential or IAM secret is detected in a public repository or CI log, on-call engineers must revoke the exposed credential within 15 minutes and trigger immediate downstream key rotation.",
      },
      {
        id: "sec-2",
        title: "TLS Certificate Lifecycle",
        text:
          "Internal mTLS leaf certificates expire every 24 hours and are renewed automatically by the workload identity daemon without service restarts.",
      },
      {
        id: "sec-3",
        title: "Endpoint Disk Encryption",
        text:
          "Corporate laptops enforce FileVault or LUKS2 full-disk encryption with escrow recovery keys stored in the hardware-backed MDM vault.",
      },
      {
        id: "sec-4",
        title: "Vulnerability Scanning Cadence",
        text:
          "Container images are scanned on every pull request and rescanned nightly against NVD and GitHub Advisory feeds before promotion.",
      },
      {
        id: "sec-5",
        title: "Audit Log Retention",
        text:
          "Immutable CloudTrail and Kubernetes API audit logs are replicated to write-once object storage and retained for 7 years.",
      },
      {
        id: "sec-6",
        title: "Break-Glass Access",
        text:
          "Emergency break-glass root sessions require two-person approval from Security Engineering and automatically expire after 60 minutes.",
      },
    ],
  },
  {
    id: "cloud-runbook",
    label: "Cloud Runbook (Multi-Fact)",
    question: "What connection pool limit applies per regional PostgreSQL read replica?",
    passages: [
      {
        id: "ops-1",
        title: "Database Pool Limits",
        text:
          "Each regional PostgreSQL read replica enforces a hard PgBouncer transaction-pool ceiling of 450 concurrent client connections to protect shared-buffer cache locality during traffic spikes.",
      },
      {
        id: "ops-2",
        title: "Redis Eviction Policy",
        text:
          "Session cache clusters run Redis 7.2 in volatile-lru mode with 64 GB memory per shard and cross-AZ synchronous failover.",
      },
      {
        id: "ops-3",
        title: "CDN Cache-Control",
        text:
          "Immutable hashed asset bundles ship with Cache-Control max-age=31536000 and immutable directives across edge PoPs.",
      },
      {
        id: "ops-4",
        title: "gRPC Deadline Budget",
        text:
          "Edge API gateways propagate a strict 800 ms end-to-end gRPC deadline across internal checkout microservices.",
      },
      {
        id: "ops-5",
        title: "Canary Rollback Gate",
        text:
          "Automated canary controllers abort deployment whenever 5xx error rates exceed 0.5% over two consecutive 3-minute windows.",
      },
      {
        id: "ops-6",
        title: "Cold-Start Warmers",
        text:
          "Latency-sensitive worker pools maintain 12 pre-warmed sandbox isolates per availability zone during weekday peak hours.",
      },
    ],
  },
  {
    id: "biomedical-sop",
    label: "Clinical SOP (WWM Precision)",
    question: "At what temperature must plasma centrifuge tubes be stored after separation?",
    passages: [
      {
        id: "bio-1",
        title: "Plasma Cryostorage SOP",
        text:
          "Following 15-minute centrifugation at 2,000 g, aliquoted plasma specimens must be transferred into barcoded cryovials and stored at -80 degrees Celsius within 30 minutes.",
      },
      {
        id: "bio-2",
        title: "Informed Consent Archival",
        text:
          "Signed electronic informed consent forms are timestamped with SHA-256 checksums and retained for 25 years under EU CTR guidelines.",
      },
      {
        id: "bio-3",
        title: "Adverse Event Triage",
        text:
          "Suspected unexpected serious adverse reactions must be reported to the pharmacovigilance desk within 24 hours of investigator awareness.",
      },
      {
        id: "bio-4",
        title: "Dose Escalation Cohort",
        text:
          "Cohort 2 escalated oral dosing from 25 mg to 50 mg twice daily after zero dose-limiting toxicities occurred in the first 6 subjects.",
      },
      {
        id: "bio-5",
        title: "Site Monitoring Visits",
        text:
          "Central statistical monitors audit source-data verification logs every 6 weeks across participating university hospitals.",
      },
      {
        id: "bio-6",
        title: "Blinding Envelope Custody",
        text:
          "Emergency unblinding tokens are held exclusively by the 24-hour medical monitor outside the clinical trial site team.",
      },
    ],
  },
  {
    id: "unanswerable-corpus",
    label: "Unanswerable Corpus Trap",
    question: "What satellite orbit altitude does Helios Cloud use for disaster recovery?",
    passages: [
      {
        id: "trap-1",
        title: "Cross-Region Object Replication",
        text:
          "Helios Cloud replicates encrypted S3-compatible buckets asynchronously between Dublin and Frankfurt over dedicated terrestrial DWDM fiber links.",
      },
      {
        id: "trap-2",
        title: "BGP Anycast Routing",
        text:
          "Edge DNS and ingress proxies announce Anycast prefixes across 38 terrestrial colocation facilities with automatic RPKI validation.",
      },
      {
        id: "trap-3",
        title: "Backup Diesel Generators",
        text:
          "Primary Tier-IV data halls maintain 96 hours of on-site diesel reserves for emergency power generation during grid outages.",
      },
      {
        id: "trap-4",
        title: "Chaos Failover Drills",
        text:
          "Site Reliability Engineering runs quarterly regional evacuation drills simulating full availability-zone isolation.",
      },
      {
        id: "trap-5",
        title: "Subsea Cable Diversity",
        text:
          "Transatlantic backbone traffic splits evenly across three diverse subsea cable systems to avoid single-cut congestion.",
      },
      {
        id: "trap-6",
        title: "Customer Status Dashboard",
        text:
          "Public incident telemetry updates every 60 seconds with regional latency percentiles and automated webhook notifications.",
      },
    ],
  },
];
