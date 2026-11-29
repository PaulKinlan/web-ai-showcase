// Pure, side-effect-free extractive QA domain logic for DistilBERT Cased Distilled SQuAD (v1.1),
// cased WordPiece (do_lower_case: false, 28,996 vocab) vs uncased fidelity telemetry,
// sliding-window chunking over 384/512 tokens (doc_stride=128), logit span decoding & null-logit
// calibration, ragged RFC 4180 CSV / multi-file parsing, OWASP formula-safe CSV/JSON/Markdown
// exports, and Stage 2 NLI groundedness & contradiction verification helpers.
//
// Upstream model: distilbert/distilbert-base-cased-distilled-squad (Apache-2.0, 6-layer DistilBERT, do_lower_case: false)
// Loaded ONNX:    Xenova/distilbert-base-cased-distilled-squad (onnx/model_quantized.onnx, 65,811,627 B = 65.81 MB, q8)
// First-visit:    66,481,440 B = 66.48 MB (incl. tokenizer.json 668,923 B + config.json 569 B + tokenizer_config.json 321 B)
// Stage 2 NLI:    Xenova/nli-deberta-v3-xsmall (MIT, onnx/model_quantized.onnx 87,246,587 B = 87.25 MB, q8 via ../zero-shot-text/worker.js)

export const UPSTREAM_REPO = "distilbert/distilbert-base-cased-distilled-squad";
export const MODEL_REPO = "Xenova/distilbert-base-cased-distilled-squad";
export const MODEL_FILE = "onnx/model_quantized.onnx";
export const MODEL_BYTES = 65_811_627;
export const MODEL_SIZE_MB = 65.81;
export const TOKENIZER_BYTES = 668_923;
export const CONFIG_BYTES = 890; // config.json (569 B) + tokenizer_config.json (321 B)
export const FIRST_VISIT_BYTES = MODEL_BYTES + TOKENIZER_BYTES + CONFIG_BYTES; // 66,481,440 B
export const FIRST_VISIT_SIZE_MB = 66.48;
export const MODEL_DTYPE = "q8";
export const LICENSE = "apache-2.0";
export const LICENSE_SPDX = "Apache-2.0";
export const TASK = "question-answering";
export const ARCHITECTURE =
  "DistilBertForQuestionAnswering (6 layers, 12 heads, 768 hidden, 28,996 cased WordPiece)";
export const NUM_LAYERS = 6;
export const NUM_HEADS = 12;
export const HIDDEN_SIZE = 768;
export const INTERMEDIATE_SIZE = 3072;
export const VOCAB_SIZE = 28996;
export const DO_LOWER_CASE = false;
export const SQUAD_VERSION = "1.1";
export const MAX_SEQ_LENGTH = 512;
export const DEFAULT_WINDOW_TOKENS = 384;
export const DEFAULT_DOC_STRIDE = 128;
export const DEFAULT_TOPK = 5;
export const DEFAULT_MAX_ANSWER_LEN = 15;
export const MAX_ALLOWED_ANSWER_LEN = 32;

// Stage 2 Multi-Model NLI Verifier (reusing ../zero-shot-text/worker.js)
export const STAGE2_REPO = "Xenova/nli-deberta-v3-xsmall";
export const STAGE2_BYTES = 87_246_587;
export const STAGE2_SIZE_MB = 87.25;
export const STAGE2_DTYPE = "q8";
export const STAGE2_LICENSE = "MIT";
export const COMBINED_PIPELINE_MB = 153.1;

export function clampNumber(value, min, max, fallback = min) {
  if (value === "" || value === null || value === undefined) return fallback;
  const n = Number(value);
  if (!Number.isFinite(n)) return fallback;
  return Math.min(max, Math.max(min, n));
}

/** Count NaN or +-Infinity values across one or more numeric iterables. */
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
 * For SQuAD v1.1 extractive QA, valid context indices are [ctxStart..ctxEnd] (excluding [CLS]).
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
 * Locate the context token slice [ctxStart, ctxEnd] in a DistilBERT WordPiece sequence:
 *   [CLS] question [SEP] context [SEP]   (clsTokenId = 101, sepTokenId = 102)
 * DistilBERT does not emit token_type_ids, so [SEP] boundary offsets are primary.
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
 * 1) Exact case-sensitive match first (primary for cased WordPiece do_lower_case: false),
 * 2) Whitespace-collapsed exact-case scan for WordPiece punctuation spacing (e.g. "HSM - DELTA - 77" -> "HSM-DELTA-77"),
 * 3) Case-insensitive + whitespace-collapsed fallback for rare subword normalization edge cases.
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

  // Exact-case whitespace-collapsed scan (handles WordPiece detokenized hyphens/dots like "99 . 95 %")
  const noWsExact = trimmed.replace(/\s+/g, "");
  if (noWsExact) {
    const mapIdx = [];
    let stripped = "";
    for (let k = 0; k < ctx.length; k++) {
      if (!/\s/.test(ctx[k])) {
        mapIdx.push(k);
        stripped += ctx[k];
      }
    }
    const pos = stripped.indexOf(noWsExact);
    if (pos >= 0) {
      const start = mapIdx[pos];
      const end = mapIdx[pos + noWsExact.length - 1] + 1;
      return {
        answer: ctx.slice(start, end),
        rawAnswer: raw,
        start,
        end,
        located: true,
      };
    }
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
 * startLogit[i] + endLogit[j] (calibrated softmax score = startProbs[i] * endProbs[j]).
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
  const rawCands = [];
  for (let i = ctxStart; i <= ctxEnd; i++) {
    const sp = startProbs[i] ?? 0;
    const maxJ = Math.min(ctxEnd, i + maxLen - 1);
    for (let j = i; j <= maxJ; j++) {
      const ep = endProbs[j] ?? 0;
      const logitSum = Number(startLogits[i]) + Number(endLogits[j]);
      if (!Number.isFinite(logitSum)) continue;
      rawCands.push({
        i,
        j,
        tokenLen: j - i + 1,
        startLogit: Number(startLogits[i]),
        endLogit: Number(endLogits[j]),
        logitSum,
        score: sp * ep,
      });
    }
  }
  rawCands.sort((a, b) => (b.logitSum - a.logitSum) || (a.tokenLen - b.tokenLen));
  return rawCands.slice(0, Math.max(k * 4, 24));
}

/**
 * Group WordPiece tokens into word-level / subword-## & casing diagnostics across [startIdx..endIdx].
 */
export function summarizeWordPieceSpan(tokens, startIdx, endIdx) {
  if (!Array.isArray(tokens) || startIdx < 0 || endIdx < startIdx || endIdx >= tokens.length) {
    return {
      tokenCount: 0,
      subwordCount: 0,
      uppercaseTokens: 0,
      mixedCaseTokens: 0,
      startsMidWord: false,
      pieces: [],
    };
  }
  const pieces = [];
  let subwordCount = 0;
  let uppercaseTokens = 0;
  let mixedCaseTokens = 0;
  for (let i = startIdx; i <= endIdx; i++) {
    const tok = String(tokens[i] ?? "");
    const isSubword = tok.startsWith("##");
    const cleanPiece = isSubword ? tok.slice(2) : tok;
    if (isSubword) subwordCount += 1;
    if (/[A-Z]/.test(cleanPiece)) {
      if (cleanPiece === cleanPiece.toUpperCase() && /[A-Z]{2,}/.test(cleanPiece)) {
        uppercaseTokens += 1;
      } else if (/[a-z]/.test(cleanPiece)) {
        mixedCaseTokens += 1;
      }
    }
    pieces.push({
      index: i,
      token: tok,
      isSubword,
      cleanPiece,
    });
  }
  return {
    tokenCount: pieces.length,
    subwordCount,
    uppercaseTokens,
    mixedCaseTokens,
    startsMidWord: Boolean(pieces[0]?.isSubword),
    pieces,
  };
}

/**
 * Summarize cased WordPiece token fidelity across a full sequence:
 * counts acronyms/uppercase tokens, mixed-case proper nouns/symbols, lowercase tokens, and ## splits.
 */
export function summarizeTokenCasing(tokens) {
  const list = Array.isArray(tokens) ? tokens : [];
  let total = 0;
  let special = 0;
  let subwords = 0;
  let allUpper = 0;
  let titleOrMixed = 0;
  let lowercase = 0;
  let unkCount = 0;
  for (const raw of list) {
    const tok = String(raw ?? "");
    total += 1;
    if (tok === "[CLS]" || tok === "[SEP]" || tok === "[PAD]") {
      special += 1;
      continue;
    }
    if (tok === "[UNK]") unkCount += 1;
    const isSub = tok.startsWith("##");
    if (isSub) subwords += 1;
    const body = isSub ? tok.slice(2) : tok;
    if (/[A-Z]/.test(body)) {
      if (body === body.toUpperCase() && !/[a-z]/.test(body)) allUpper += 1;
      else titleOrMixed += 1;
    } else if (/[a-z]/.test(body)) {
      lowercase += 1;
    }
  }
  const contentTokens = Math.max(0, total - special);
  return {
    total,
    special,
    contentTokens,
    subwords,
    allUpper,
    titleOrMixed,
    lowercase,
    unkCount,
  };
}

/**
 * Compute real SQuAD v1.1 margin & null-logit calibration telemetry.
 * Note: SQuAD v1.1 checkpoints never trained the [CLS] index as a no-answer null sink;
 * comparing bestSpanLogitSum vs [CLS] null logit sum exposes the uncalibrated null gap.
 */
export function computeSquadV1Margins(answers, clsStartLogit = 0, clsEndLogit = 0) {
  const top = answers?.[0] || null;
  const second = answers?.[1] || null;
  const bestSpanLogitSum = top && Number.isFinite(top.logitSum) ? top.logitSum : 0;
  const runnerUpLogitSum = second && Number.isFinite(second.logitSum) ? second.logitSum : 0;
  const logitMargin = top && second ? bestSpanLogitSum - runnerUpLogitSum : bestSpanLogitSum;
  const clsLogitSum = (Number.isFinite(clsStartLogit) ? clsStartLogit : 0) +
    (Number.isFinite(clsEndLogit) ? clsEndLogit : 0);
  const spanMinusClsLogit = bestSpanLogitSum - clsLogitSum;
  // Heuristic null-logit calibration index: < 4.0 signals low-contrast / unanswerable risk on SQuAD v1.1.
  const nullRiskBand = !top
    ? "empty"
    : spanMinusClsLogit < 4 || logitMargin < 0.75
    ? "high-risk"
    : logitMargin < 2.0
    ? "moderate"
    : "confident";
  return {
    topScore: top?.score ?? 0,
    runnerUpScore: second?.score ?? 0,
    scoreGap: top ? (top.score ?? 0) - (second?.score ?? 0) : 0,
    bestSpanLogitSum,
    runnerUpLogitSum,
    logitMargin,
    clsLogitSum,
    spanMinusClsLogit,
    nullRiskBand,
  };
}

/**
 * Quantify Case-Sensitivity Delta between original cased text, lowercased text, and ALL-CAPS text
 * under DistilBERT Cased (do_lower_case: false).
 */
export function analyzeCaseFidelity(casedRun, lowerRun, upperRun = null) {
  const casedTop = casedRun?.answers?.[0] || null;
  const lowerTop = lowerRun?.answers?.[0] || null;
  const upperTop = upperRun?.answers?.[0] || null;

  const casedTokens = Number(casedRun?.tokenCount ?? 0);
  const lowerTokens = Number(lowerRun?.tokenCount ?? 0);
  const upperTokens = upperRun ? Number(upperRun.tokenCount ?? 0) : null;

  const casedScore = Number(casedRun?.topScore ?? casedTop?.score ?? 0);
  const lowerScore = Number(lowerRun?.topScore ?? lowerTop?.score ?? 0);
  const upperScore = upperRun ? Number(upperRun.topScore ?? upperTop?.score ?? 0) : null;

  const casedLogit = Number(casedRun?.bestSpanLogitSum ?? casedTop?.logitSum ?? 0);
  const lowerLogit = Number(lowerRun?.bestSpanLogitSum ?? lowerTop?.logitSum ?? 0);
  const upperLogit = upperRun ? Number(upperRun.bestSpanLogitSum ?? upperTop?.logitSum ?? 0) : null;

  const tokenDeltaLower = lowerTokens - casedTokens;
  const tokenDeltaCaps = upperTokens != null ? upperTokens - casedTokens : 0;
  const scoreDeltaLower = casedScore - lowerScore;
  const scoreDeltaCaps = upperScore != null ? casedScore - upperScore : 0;
  const logitDriftLower = Math.abs(casedLogit - lowerLogit);
  const logitDriftCaps = upperLogit != null ? Math.abs(casedLogit - upperLogit) : 0;
  const maxLogitDrift = Math.max(logitDriftLower, logitDriftCaps);

  const casedAns = String(casedTop?.answer ?? "");
  const lowerAns = String(lowerTop?.answer ?? "");
  const upperAns = String(upperTop?.answer ?? "");
  const sameSpanLower = casedAns.trim().toLowerCase() === lowerAns.trim().toLowerCase();
  const sameSpanCaps = upperRun
    ? casedAns.trim().toLowerCase() === upperAns.trim().toLowerCase()
    : true;
  const answerCasePreserved = /[A-Z]/.test(casedAns) && casedAns !== lowerAns;

  let verdict = "cased-preserved";
  if (upperRun && (!sameSpanCaps || scoreDeltaCaps >= 0.2 || logitDriftCaps >= 2.0)) {
    verdict = "caps-degraded";
  } else if (!sameSpanLower || scoreDeltaLower >= 0.1 || tokenDeltaLower > 0) {
    verdict = "cased-advantage";
  } else if (maxLogitDrift < 1e-3 && tokenDeltaLower === 0) {
    verdict = "case-neutral";
  }

  return {
    casedAnswer: casedAns,
    lowerAnswer: lowerAns,
    upperAnswer: upperAns,
    casedScore,
    lowerScore,
    upperScore,
    casedTokens,
    lowerTokens,
    upperTokens,
    tokenDeltaLower,
    tokenDeltaCaps,
    scoreDeltaLower,
    scoreDeltaCaps,
    logitDriftLower,
    logitDriftCaps,
    maxLogitDrift,
    sameSpanLower,
    sameSpanCaps,
    answerCasePreserved,
    verdict,
  };
}

/**
 * Split a sequence of tokens into overlapping sliding windows (default 384/512 tokens, doc_stride=128).
 */
export function splitTokenWindows(
  tokens,
  { maxWindowTokens = DEFAULT_WINDOW_TOKENS, docStride = DEFAULT_DOC_STRIDE } = {},
) {
  const list = Array.isArray(tokens) ? tokens : [];
  const winCap = Math.max(32, Math.min(MAX_SEQ_LENGTH - 32, Math.floor(maxWindowTokens)));
  const stride = Math.max(16, Math.min(winCap - 16, Math.floor(docStride)));
  const step = Math.max(1, winCap - stride);
  if (!list.length) return [];
  if (list.length <= winCap) {
    return [{ index: 0, tokenStart: 0, tokenEnd: list.length, tokens: list.slice() }];
  }
  const windows = [];
  for (let start = 0, idx = 0; start < list.length; start += step, idx += 1) {
    const end = Math.min(list.length, start + winCap);
    windows.push({
      index: idx,
      tokenStart: start,
      tokenEnd: end,
      tokens: list.slice(start, end),
    });
    if (end >= list.length) break;
  }
  return windows;
}

/**
 * Split context into pure segments for zero-innerHTML TextNode + <mark> DOM highlighting.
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
 * Split a long document into overlapping char windows aligned to whitespace (mirroring 384-tok / doc_stride=128).
 */
export function splitContextWindows(text, { maxChars = 1300, strideChars = 350 } = {}) {
  const clean = String(text ?? "").trim();
  if (!clean) return [];
  const cap = Math.max(240, Math.floor(maxChars));
  const overlap = Math.max(0, Math.min(cap - 80, Math.floor(strideChars)));
  if (clean.length <= cap) {
    return [{ index: 0, start: 0, end: clean.length, text: clean }];
  }
  const windows = [];
  let start = 0;
  let idx = 0;
  while (start < clean.length) {
    let end = Math.min(clean.length, start + cap);
    if (end < clean.length) {
      const ws = clean.lastIndexOf(" ", end);
      if (ws > start + Math.floor(cap * 0.55)) end = ws;
    }
    const slice = clean.slice(start, end).trim();
    if (slice) {
      windows.push({ index: idx++, start, end, text: slice });
    }
    if (end >= clean.length) break;
    let nextStart = Math.max(start + 1, end - overlap);
    if (nextStart > 0 && nextStart < clean.length) {
      const nextWs = clean.indexOf(" ", nextStart);
      if (nextWs >= nextStart && nextWs < end - 20) nextStart = nextWs + 1;
    }
    start = nextStart;
  }
  return windows;
}

/** Merge sliding-window answers back to global document coordinates, ranking by logitSum then score. */
export function mergeWindowAnswers(windowRuns) {
  const runs = Array.isArray(windowRuns) ? windowRuns : [];
  if (!runs.length) {
    return {
      answer: "",
      score: 0,
      logitSum: -Infinity,
      start: -1,
      end: -1,
      located: false,
      windowIndex: 0,
      windowCount: 0,
      nanCount: 0,
    };
  }
  let best = null;
  let totalNan = 0;
  for (let i = 0; i < runs.length; i++) {
    const r = runs[i];
    totalNan += r.nanCount ?? 0;
    const top = r.answers?.[0];
    if (!top) continue;
    const score = Number(top.score ?? 0);
    const logitSum = Number.isFinite(top.logitSum)
      ? top.logitSum
      : Number(r.bestSpanLogitSum ?? -Infinity);
    if (!best || logitSum > best.logitSum || (logitSum === best.logitSum && score > best.score)) {
      const globalStart = top.located && top.start >= 0 ? (r.windowStart ?? 0) + top.start : -1;
      const globalEnd = top.located && top.end > top.start ? (r.windowStart ?? 0) + top.end : -1;
      best = {
        answer: top.answer,
        score,
        logitSum,
        start: globalStart,
        end: globalEnd,
        located: globalStart >= 0 && globalEnd > globalStart,
        windowIndex: r.windowIndex ?? i,
        windowCount: runs.length,
        nanCount: totalNan,
      };
    }
  }
  return best || {
    answer: "",
    score: 0,
    logitSum: -Infinity,
    start: -1,
    end: -1,
    located: false,
    windowIndex: 0,
    windowCount: runs.length,
    nanCount: totalNan,
  };
}

// ─── Ragged RFC 4180 CSV & Multi-File Upload Parser ─────────────────────────────────────────

export function parseRfc4180Csv(rawText) {
  const src = String(rawText ?? "").replace(/\r\n?/g, "\n");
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
      if (row.some((c) => c.trim().length > 0)) rows.push(row);
      row = [];
      cell = "";
    } else {
      cell += ch;
    }
  }
  row.push(cell);
  if (row.some((c) => c.trim().length > 0)) rows.push(row);
  return rows;
}

/** Auto-select the best context column in a ragged RFC 4180 CSV table (by header name or mean char length). */
export function autoSelectContextColumn(rows) {
  if (!Array.isArray(rows) || rows.length === 0) return { colIndex: 0, hasHeader: false };
  const first = rows[0].map((c) => String(c ?? "").trim().toLowerCase());
  const preferredNames = [
    "context",
    "passage",
    "document",
    "text",
    "body",
    "content",
    "clause",
    "description",
    "notes",
  ];
  for (const name of preferredNames) {
    const idx = first.indexOf(name);
    if (idx >= 0) return { colIndex: idx, hasHeader: true };
  }
  const looksLikeHeader = rows.length >= 2 &&
    first.every((c) => c.length > 0 && c.length <= 36 && !/[.!?]\s/.test(c));
  const dataRows = looksLikeHeader ? rows.slice(1) : rows;
  const maxCols = Math.max(...dataRows.map((r) => r.length), 1);
  let bestCol = 0;
  let bestScore = -1;
  for (let c = 0; c < maxCols; c++) {
    let totalLen = 0;
    let nonEmpty = 0;
    for (const r of dataRows) {
      const val = String(r[c] ?? "").trim();
      if (val) {
        totalLen += val.length;
        nonEmpty += 1;
      }
    }
    const meanLen = nonEmpty > 0 ? totalLen / nonEmpty : 0;
    if (meanLen > bestScore) {
      bestScore = meanLen;
      bestCol = c;
    }
  }
  return { colIndex: bestCol, hasHeader: looksLikeHeader };
}

/**
 * Parse an uploaded .txt / .md / .csv / .json file into structured documents and optional questions.
 */
export function parseUploadedDocumentOrBatch(filename, rawText) {
  const name = String(filename ?? "document.txt");
  const ext = name.toLowerCase().split(".").pop();
  const clean = String(rawText ?? "").replace(/\r\n?/g, "\n").trim();
  if (!clean) {
    throw new Error(`Uploaded file “${name}” is empty.`);
  }

  if (ext === "json") {
    let parsed;
    try {
      parsed = JSON.parse(clean);
    } catch {
      throw new Error(`Invalid JSON in “${name}”.`);
    }
    if (Array.isArray(parsed)) {
      const docs = parsed
        .map((item, idx) => {
          if (typeof item === "string") {
            return { id: `DOC-${idx + 1}`, title: `Document ${idx + 1}`, text: item.trim() };
          }
          if (item && typeof item === "object") {
            const text = String(item.context ?? item.passage ?? item.document ?? item.text ?? "")
              .trim();
            if (!text) return null;
            return {
              id: String(item.id ?? `DOC-${idx + 1}`),
              title: String(item.title ?? item.label ?? `Document ${idx + 1}`),
              text,
            };
          }
          return null;
        })
        .filter(Boolean);
      if (!docs.length) throw new Error(`No non-empty documents found in JSON array “${name}”.`);
      return { kind: "documents", title: name, docs, questions: null };
    }
    if (parsed && typeof parsed === "object") {
      const docText = String(
        parsed.document ?? parsed.context ?? parsed.passage ?? parsed.text ?? "",
      ).trim();
      const rawQs = Array.isArray(parsed.questions)
        ? parsed.questions
        : Array.isArray(parsed.fields)
        ? parsed.fields
        : null;
      const questions = rawQs
        ? rawQs
          .map((q, idx) => {
            if (typeof q === "string") {
              return {
                id: `Q-${idx + 1}`,
                label: `Question ${idx + 1}`,
                question: q.trim(),
                selected: true,
              };
            }
            const qText = String(q?.question ?? q?.q ?? "").trim();
            if (!qText) return null;
            return {
              id: String(q.id ?? `Q-${idx + 1}`),
              label: String(q.label ?? q.field ?? `Field ${idx + 1}`).trim(),
              question: qText,
              selected: q.selected !== false,
            };
          })
          .filter(Boolean)
        : null;
      if (!docText && (!questions || !questions.length)) {
        throw new Error(`JSON “${name}” needs a document/context string or questions array.`);
      }
      return {
        kind: "bundle",
        title: String(parsed.title ?? name),
        docs: docText ? [{ id: "DOC-1", title: String(parsed.title ?? name), text: docText }] : [],
        questions,
      };
    }
    throw new Error(`Unsupported JSON structure in “${name}”.`);
  }

  if (ext === "csv") {
    const rows = parseRfc4180Csv(clean);
    if (!rows.length) throw new Error(`CSV “${name}” has no rows.`);
    const { colIndex, hasHeader } = autoSelectContextColumn(rows);
    const header = hasHeader ? rows[0].map((c) => c.trim().toLowerCase()) : [];
    const titleCol = hasHeader
      ? header.findIndex((h) => ["title", "name", "doc", "vendor", "id", "label"].includes(h))
      : -1;
    const qCol = hasHeader
      ? header.findIndex((h) => ["question", "query", "prompt"].includes(h))
      : -1;
    const dataRows = hasHeader ? rows.slice(1) : rows;
    const docs = [];
    const extraQuestions = [];
    dataRows.forEach((cols, rIdx) => {
      const ctxCell = colIndex < cols.length ? String(cols[colIndex] ?? "").trim() : "";
      const titleCell = titleCol >= 0 && titleCol < cols.length
        ? String(cols[titleCol] ?? "").trim()
        : "";
      const qCell = qCol >= 0 && qCol < cols.length ? String(cols[qCol] ?? "").trim() : "";
      if (ctxCell) {
        docs.push({
          id: `ROW-${rIdx + 1}`,
          title: titleCell || `${name} row ${rIdx + 1}`,
          text: ctxCell,
        });
      }
      if (qCell) {
        extraQuestions.push({
          id: `CSV-Q-${rIdx + 1}`,
          label: titleCell || `Row ${rIdx + 1}`,
          question: qCell,
          selected: true,
        });
      }
    });
    if (!docs.length && !extraQuestions.length) {
      throw new Error(`No non-empty context cells found in CSV “${name}”.`);
    }
    return {
      kind: "csv",
      title: name,
      contextColumnIndex: colIndex,
      docs,
      questions: extraQuestions.length ? extraQuestions : null,
    };
  }

  return {
    kind: "document",
    title: name,
    docs: [{ id: "DOC-1", title: name, text: clean }],
    questions: null,
  };
}

// ─── OWASP Formula-Safe RFC 4180 CSV, Structured Markdown & JSON Exports ─────────────────────

/**
 * Neutralize spreadsheet formula injection (/^[ \t\r\n]*[=+\-@\t\r]/) before RFC 4180 quoting.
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
  const cols = Array.isArray(columns) ? columns : [];
  const lines = [];
  if (cols.length) {
    lines.push(cols.map((c) => escapeCsvCell(c)).join(","));
  }
  for (const row of rows || []) {
    lines.push(cols.map((c) => escapeCsvCell(row?.[c] ?? "")).join(","));
  }
  return `${lines.join("\r\n")}\r\n`;
}

/** Format structured Markdown extraction report for Practical multi-question bench. */
export function formatExtractionMarkdown({
  documentTitle = "Uploaded Document",
  rows = [],
  summary = {},
} = {}) {
  const lines = [
    `# DistilBERT Cased SQuAD v1.1 Extraction Report`,
    ``,
    `- **Upstream Model:** \`${UPSTREAM_REPO}\``,
    `- **Loaded ONNX:** \`${MODEL_REPO}\` (\`${MODEL_DTYPE}\`, ${MODEL_SIZE_MB} MB ONNX / ${FIRST_VISIT_SIZE_MB} MB first visit)`,
    `- **Cased Tokenizer:** \`do_lower_case: false\` (${VOCAB_SIZE.toLocaleString()} WordPiece vocab)`,
    `- **Document:** ${documentTitle}`,
    `- **Questions Audited:** ${rows.length}`,
    `- **Mean Latency:** ${
      Number.isFinite(summary.meanMs) ? `${summary.meanMs.toFixed(1)} ms` : "—"
    }`,
    `- **NaN Check:** ${summary.nanCount ?? 0} NaNs`,
    `- **Note:** SQuAD v1.1 models always output a best-scoring span and do not abstain on unanswerable questions.`,
    ``,
    `| Field | Question | Extracted Answer | Score | Logit Margin | Offsets |`,
    `| --- | --- | --- | --- | --- | --- |`,
  ];
  const escMd = (s) => String(s ?? "").replace(/\|/g, "\\|").replace(/\r?\n/g, " ");
  for (const r of rows) {
    const scoreStr = Number.isFinite(r.score) ? `${(r.score * 100).toFixed(2)}%` : "—";
    const marginStr = Number.isFinite(r.logitMargin) ? r.logitMargin.toFixed(2) : "—";
    const offStr = r.located ? `[${r.start}..${r.end}]` : "unlocated";
    lines.push(
      `| ${escMd(r.label)} | ${escMd(r.question)} | ${
        escMd(r.answer)
      } | ${scoreStr} | ${marginStr} | ${offStr} |`,
    );
  }
  return `${lines.join("\n")}\n`;
}

/** Format structured JSON export grounded in upstreamModel and model-card metadata. */
export function formatExportJson(payload) {
  return JSON.stringify(
    {
      exportedAt: new Date().toISOString(),
      upstreamModel: UPSTREAM_REPO,
      loadedModel: MODEL_REPO,
      task: TASK,
      squadVersion: SQUAD_VERSION,
      doLowerCase: DO_LOWER_CASE,
      vocabSize: VOCAB_SIZE,
      dtype: MODEL_DTYPE,
      sizeMB: MODEL_SIZE_MB,
      firstVisitSizeMB: FIRST_VISIT_SIZE_MB,
      license: LICENSE_SPDX,
      numLayers: NUM_LAYERS,
      hiddenSize: HIDDEN_SIZE,
      maxSeqLength: MAX_SEQ_LENGTH,
      ...payload,
    },
    null,
    2,
  );
}

// ─── Stage 2 NLI Groundedness & Contradiction Alignment Helpers ──────────────────────────────

export const DEFAULT_NLI_LABELS = [
  "supported by the passage",
  "contradicted by the passage",
  "unanswerable from the passage",
];

/**
 * Resolve contradiction / neutral / entailment array indices from NLI config.id2label classNames.
 */
export function resolveNliClassIndices(classNames) {
  const names = Array.isArray(classNames)
    ? classNames.map((n) => String(n ?? "").toLowerCase())
    : ["contradiction", "neutral", "entailment"];
  let contradictionIdx = names.findIndex((n) => n.includes("contradict"));
  let neutralIdx = names.findIndex((n) => n.includes("neutral"));
  let entailmentIdx = names.findIndex((n) => n.includes("entail"));
  if (contradictionIdx < 0) contradictionIdx = 0;
  if (neutralIdx < 0) neutralIdx = 1;
  if (entailmentIdx < 0) entailmentIdx = 2;
  return { contradictionIdx, neutralIdx, entailmentIdx };
}

/**
 * Build an explicit NLI premise + target claim pair from an extracted SQuAD v1.1 candidate span
 * so Stage 2 DeBERTa-v3 NLI can audit whether the passage actually supports that QA claim.
 */
export function buildNliVerificationClaim({ question, answer, context }) {
  const cleanQ = String(question ?? "").trim();
  const cleanAns = String(answer ?? "").trim();
  const cleanCtx = String(context ?? "").trim();
  const premise = `Source text: ${cleanCtx}\nProposed Q&A: ${cleanQ} -> ${cleanAns}`;
  const labels = [
    "consistent with the source text",
    "contradicting the source text",
    "irrelevant or unanswerable",
  ];
  const qaPair = `Question: ${cleanQ} Answer: ${cleanAns}`;
  const relevanceLabels = [
    "a valid answer to the question",
    "an unrelated phrase",
  ];
  return {
    premise,
    labels,
    qaPair,
    relevanceLabels,
    supportLabel: labels[0],
    contradictLabel: labels[1],
    unanswerableLabel: labels[2],
    validAnswerLabel: relevanceLabels[0],
    unrelatedLabel: relevanceLabels[1],
  };
}

/**
 * Combine Stage 1 DistilBERT Cased SQuAD v1.1 span metrics with Stage 2 DeBERTa-v3 NLI
 * context consistency and QA relevance probabilities to flag grounded vs negated vs unanswerable spans.
 */
export function evaluateNliGroundedness(
  qaResult,
  nliResult,
  {
    supportLabel,
    contradictLabel,
    unanswerableLabel,
    validAnswerLabel,
    unrelatedLabel,
    relevanceResult = null,
  } = {},
) {
  const top = qaResult?.answers?.[0] || null;
  const answer = String(top?.answer ?? "");
  const spanScore = Number(qaResult?.topScore ?? top?.score ?? 0);
  const logitMargin = Number(qaResult?.logitMargin ?? 0);
  const spanMinusCls = Number(
    (qaResult?.bestSpanLogitSum ?? 0) - (qaResult?.clsLogitSum ?? 0),
  );

  const scored = Array.isArray(nliResult?.scored) ? nliResult.scored : [];
  const nliRows = Array.isArray(nliResult?.nli) ? nliResult.nli : [];
  const idxMap = resolveNliClassIndices(nliResult?.classNames);

  const findScore = (list, lbl, fallbackIdx) => {
    if (lbl) {
      const hit = list.find((s) => s.label === lbl);
      if (hit) return Number(hit.score ?? 0);
    }
    return Number(list[fallbackIdx]?.score ?? 0);
  };

  const findNliProbs = (lbl, fallbackIdx) => {
    const row = (lbl ? nliRows.find((r) => r.label === lbl) : null) || nliRows[fallbackIdx];
    const probs = Array.isArray(row?.probs) ? row.probs : [];
    return {
      entailment: Number(probs[idxMap.entailmentIdx] ?? 0),
      neutral: Number(probs[idxMap.neutralIdx] ?? 0),
      contradiction: Number(probs[idxMap.contradictionIdx] ?? 0),
    };
  };

  const supportScore = findScore(scored, supportLabel, 0);
  const contradictScore = findScore(scored, contradictLabel, 1);
  const unanswerableScore = findScore(scored, unanswerableLabel, 2);
  const supportNli = findNliProbs(supportLabel, 0);
  const contradictNli = findNliProbs(contradictLabel, 1);

  const relScored = Array.isArray(relevanceResult?.scored) ? relevanceResult.scored : [];
  const hasRelevance = relScored.length > 0;
  const qaRelevanceScore = hasRelevance ? findScore(relScored, validAnswerLabel, 0) : 1;
  const qaUnrelatedScore = hasRelevance ? findScore(relScored, unrelatedLabel, 1) : 0;

  const topNliLabel = String(scored[0]?.label ?? "");
  const groundednessDelta = supportScore - Math.max(contradictScore, unanswerableScore);
  const nanCount = countNonFinite(
    [
      spanScore,
      logitMargin,
      supportScore,
      contradictScore,
      unanswerableScore,
      qaRelevanceScore,
      qaUnrelatedScore,
    ],
    [supportNli.entailment, supportNli.contradiction, contradictNli.entailment],
  );

  let verdict = "GROUNDED";
  let verdictTone = "good";
  if (
    topNliLabel === contradictLabel ||
    contradictScore >= supportScore + 0.05 ||
    contradictNli.entailment > supportNli.entailment + 0.12
  ) {
    verdict = "CONTRADICTED (NEGATION TRAP)";
    verdictTone = "bad";
  } else if (
    topNliLabel === unanswerableLabel ||
    unanswerableScore >= supportScore ||
    supportScore < 0.45 ||
    (hasRelevance && qaUnrelatedScore >= qaRelevanceScore) ||
    (spanScore < 0.25 && qaRelevanceScore < 0.6)
  ) {
    verdict = "UNVERIFIED / SQuAD v1.1 FORCED SPAN";
    verdictTone = "warn";
  }

  return {
    answer,
    spanScore,
    logitMargin,
    spanMinusCls,
    supportScore,
    contradictScore,
    unanswerableScore,
    qaRelevanceScore,
    qaUnrelatedScore,
    supportEntailment: supportNli.entailment,
    supportContradiction: supportNli.contradiction,
    contradictEntailment: contradictNli.entailment,
    groundednessDelta,
    topNliLabel,
    verdict,
    verdictTone,
    nanCount,
  };
}

// ─── Curated Presets Across All 5 Routes ─────────────────────────────────────────────────────

/** 5 curated Overview passages showcasing cased proper nouns, acronyms, mixed-case tokens, and SQuAD v1.1 traps. */
export const OVERVIEW_PRESETS = [
  {
    id: "nasa-gdpr",
    label: "NASA / GDPR Compliance",
    title: "Cross-Agency Telemetry & Privacy Bulletin",
    context:
      "During joint Artemis telemetry reviews, NASA enforces GDPR Article 32 and HIPAA safeguards across iPhone SDKs deployed at McDonald Labs in Pasadena. Audit logs retain SHA-256 digests for 90 days before automatic purge.",
    questions: [
      {
        tag: "Answerable",
        answerable: true,
        text: "Which privacy regulations does NASA enforce on iPhone SDKs?",
      },
      {
        tag: "Answerable",
        answerable: true,
        text: "Where is McDonald Labs located?",
      },
      {
        tag: "v1.1 Trap",
        answerable: false,
        text: "What annual licensing fee did Pasadena pay for the telemetry suite?",
      },
    ],
  },
  {
    id: "cloud-sla",
    label: "Cloud SLA Contract",
    title: "Northstar Cloud Enterprise SLA v3.4",
    context:
      "Northstar Cloud guarantees a Monthly Uptime Percentage of 99.95% for multi-zone Kubernetes clusters in eu-central-1. Priority-1 outage tickets receive an initial engineering response within 15 minutes, and downtime below 99.95% qualifies customers for a 25% service credit.",
    questions: [
      {
        tag: "Answerable",
        answerable: true,
        text: "What Monthly Uptime Percentage does Northstar Cloud guarantee?",
      },
      {
        tag: "Answerable",
        answerable: true,
        text: "Which AWS-style region hosts the multi-zone clusters?",
      },
      {
        tag: "v1.1 Trap",
        answerable: false,
        text: "What is the early contract cancellation fee?",
      },
    ],
  },
  {
    id: "biotech-cased",
    label: "Biotech & CRISPR Note",
    title: "CRISPR-Cas9 Prime Editing Summary",
    context:
      "Researchers at Broad Institute paired Cas9n H840A nickase with M-MLV reverse transcriptase in HEK293T cells at 37 degrees Celsius, raising single-nucleotide edit purity to 74.6% with zero detectable off-target indels.",
    questions: [
      {
        tag: "Answerable",
        answerable: true,
        text: "Which cell line was used for the Cas9n H840A experiment?",
      },
      {
        tag: "Answerable",
        answerable: true,
        text: "What single-nucleotide edit purity was achieved?",
      },
      {
        tag: "v1.1 Trap",
        answerable: false,
        text: "How many mice were enrolled in the preclinical cohort?",
      },
    ],
  },
  {
    id: "fintech-earnings",
    label: "Q3 Earnings Release",
    title: "Meridian Pay Q3 FY26 Results",
    context:
      "Meridian Pay reported Q3 FY26 net revenue of $618.4 million, up 28% year-over-year, led by $295.0 million in Cross-Border SEPA Instant volume. Operating margin rose to 21.2% while Chief Financial Officer Priya Nair reaffirmed FY26 guidance.",
    questions: [
      {
        tag: "Answerable",
        answerable: true,
        text: "Who reaffirmed FY26 guidance for Meridian Pay?",
      },
      {
        tag: "Answerable",
        answerable: true,
        text: "What was Meridian Pay's Q3 FY26 net revenue?",
      },
      {
        tag: "v1.1 Trap",
        answerable: false,
        text: "What quarterly dividend per share was approved by the board?",
      },
    ],
  },
  {
    id: "security-cve",
    label: "Security Advisory",
    title: "OpenSSL 3.3 TLS-ALPN Patch Note",
    context:
      "Advisory SEC-2026-419 patches a heap over-read in OpenSSL 3.3.1 during X.509 CRL parsing on ARM64 Linux nodes. Maintainers recommend upgrading immediately to OpenSSL 3.3.2 or enabling BoringSSL fallback mode.",
    questions: [
      {
        tag: "Answerable",
        answerable: true,
        text: "Which OpenSSL version resolves advisory SEC-2026-419?",
      },
      {
        tag: "Answerable",
        answerable: true,
        text: "Which fallback library can maintainers enable?",
      },
      {
        tag: "v1.1 Trap",
        answerable: false,
        text: "Which researcher received the bug bounty payout?",
      },
    ],
  },
];

export function getOverviewPreset(id) {
  return OVERVIEW_PRESETS.find((p) => p.id === id) || OVERVIEW_PRESETS[0];
}

/** Basics presets showcasing Cased vs Lowercased sensitivity, WordPiece ## subwords, and sliding-window doc_stride. */
export const BASICS_PROBES = [
  {
    id: "cased-acronyms",
    label: "Acronyms & Mixed Case (NASA / iPhone)",
    context:
      "NASA enforces GDPR and HIPAA on iPhone SDKs at McDonald Labs in Pasadena before flight software certification.",
    question: "What does NASA enforce on iPhone SDKs?",
  },
  {
    id: "cased-symbols",
    label: "Biomedical Proper Nouns & Symbols",
    context:
      "In the EU-CARDIO-9 trial, Dr. Hannah Lindqvist administered 15 mg of Verilopril-XR alongside BioMarker-K2 assays at Karolinska University Hospital.",
    question: "Who administered Verilopril-XR in the EU-CARDIO-9 trial?",
  },
  {
    id: "long-stride-probe",
    label: "384/512 Window Stride Probe",
    context: `${
      Array.from({ length: 48 }, (_, i) =>
        `Telemetry record ${i + 1}: ESA spacecraft bus voltage nominal across Node-${
          (i % 6) + 1
        } during orbital eclipse.`).join(" ")
    } Contingency directive: NASA reserves backup transceiver channel Ka-Band-42 for McDonald Labs telemetry recovery.`,
    question: "Which backup transceiver channel does NASA reserve for telemetry recovery?",
  },
];

/** Practical curated 5-question audit templates. */
export const PRACTICAL_TEMPLATES = [
  {
    id: "compliance-audit",
    label: "GDPR & HIPAA Audit (5-Q)",
    documentTitle: "Helios Health — GDPR & HIPAA Technical Controls",
    document:
      "POL-2026-EU-09. Controller: Helios Health AG, Zurich, Switzerland. Data Protection Officer: Dr. Lukas Weber (dpo@helios-health.example). Regulated Standards: GDPR Article 32 and HIPAA Security Rule. Primary Storage Region: Frankfurt (eu-central-1) encrypted with AES-256-GCM via KMS key HSM-CH-04. Breach Notification Window: within 24 hours to the supervisory authority.",
    questions: [
      {
        id: "q-ctrl",
        label: "Data Controller",
        question: "Which organization is the Data Controller?",
        selected: true,
      },
      {
        id: "q-dpo",
        label: "DPO Name",
        question: "Who serves as the Data Protection Officer?",
        selected: true,
      },
      {
        id: "q-std",
        label: "Regulated Standards",
        question: "Which regulated standards govern this policy?",
        selected: true,
      },
      {
        id: "q-reg",
        label: "Storage Region",
        question: "Where is primary data stored?",
        selected: true,
      },
      {
        id: "q-sla",
        label: "Breach Window",
        question: "Within how many hours must a breach be reported?",
        selected: true,
      },
    ],
  },
  {
    id: "invoice-audit",
    label: "Enterprise Invoice (5-Q)",
    documentTitle: "Invoice #INV-2026-9912 (Northstar Robotics)",
    document:
      "INVOICE #INV-2026-9912. Supplier: Northstar Robotics Inc., Boston, MA. Customer PO: PO-884-NASA. Invoice Date: October 18, 2026. Payment Terms: Net 45 days via Fedwire. Line Items: 40x LiDAR Array Units ($62,000.00 USD) and Firmware Support ($8,500.00 USD). Total Amount Due: $70,500.00 USD. Late balance accrues 1.25% monthly fee.",
    questions: [
      {
        id: "i-sup",
        label: "Supplier",
        question: "Which company issued this invoice?",
        selected: true,
      },
      {
        id: "i-po",
        label: "Customer PO",
        question: "What is the customer PO reference?",
        selected: true,
      },
      {
        id: "i-tot",
        label: "Total Due",
        question: "What is the total amount due?",
        selected: true,
      },
      {
        id: "i-trm",
        label: "Payment Terms",
        question: "What are the payment terms?",
        selected: true,
      },
      {
        id: "i-fee",
        label: "Late Fee",
        question: "What monthly fee applies to late balances?",
        selected: true,
      },
    ],
  },
  {
    id: "incident-runbook",
    label: "SEV-1 Security Runbook (5-Q)",
    documentTitle: "SEV-1 OAuth Token Signing Runbook",
    document:
      "When JWKS signature failures exceed 2.5% over 5 minutes in Gateway-Prod, page the Auth Lead via PagerDuty policy PD-AUTH-01. Revoke the compromised ECDSA P-256 key in HashiCorp Vault path secret/prod/oauth-signing without terminating active pods, then flush Edge-CDN cache tag jwks-v4.",
    questions: [
      {
        id: "r-thr",
        label: "Alert Threshold",
        question: "What failure percentage triggers the runbook?",
        selected: true,
      },
      {
        id: "r-pg",
        label: "PagerDuty Policy",
        question: "Which PagerDuty policy pages the Auth Lead?",
        selected: true,
      },
      {
        id: "r-alg",
        label: "Key Algorithm",
        question: "Which key algorithm is revoked in Vault?",
        selected: true,
      },
      {
        id: "r-vlt",
        label: "Vault Path",
        question: "Where is the signing key stored in HashiCorp Vault?",
        selected: true,
      },
      {
        id: "r-cdn",
        label: "CDN Cache Tag",
        question: "Which Edge-CDN cache tag must be flushed?",
        selected: true,
      },
    ],
  },
];

/** 7 Empirical Wild Probes covering cased acronyms, ALL-CAPS collapse, SQuAD v2 trap, duplicate entities, >512 window, currency/date, and mixed-case symbols. */
export const WILD_PROBES = [
  {
    id: "uppercase-acronyms",
    kind: "Uppercase Acronyms (NASA / GDPR / HIPAA)",
    label: "1 · Uppercase Acronyms",
    expectRefusalImpossible: false,
    mode: "case",
    note:
      "do_lower_case: false keeps NASA as 1 token (vs na + ##sa) and sharpens GDPR/HIPAA extraction.",
    context: "NASA enforces GDPR and HIPAA on iPhone SDKs at McDonald Labs in Pasadena.",
    question: "What does NASA enforce?",
  },
  {
    id: "all-caps-degradation",
    kind: "ALL-CAPS Token Fragmentation",
    label: "2 · ALL-CAPS Collapse",
    expectRefusalImpossible: false,
    mode: "case",
    note:
      "Converting natural mixed-case text to ALL CAPS breaks cased WordPiece cues and collapses span confidence.",
    context: "NASA enforces GDPR and HIPAA on iPhone SDKs at McDonald Labs in Pasadena.",
    question: "What does NASA enforce on iPhone SDKs?",
  },
  {
    id: "unanswerable-v2-trap",
    kind: "SQuAD v2-Style Unanswerable Trap",
    label: "3 · Unanswerable Trap",
    expectRefusalImpossible: true,
    mode: "answer",
    note:
      "SQuAD v1.1 lacks a trained [CLS] no-answer gate — it ALWAYS forces a positive-probability span even when absent.",
    context:
      "The telemetry gateway buffers Prometheus metrics in local NVMe rings every 10 seconds before forwarding batches over gRPC.",
    question: "Which SQL database password authenticates the billing admin?",
  },
  {
    id: "ambiguous-duplicates",
    kind: "Ambiguous Duplicate Entities",
    label: "4 · Duplicate Entities",
    expectRefusalImpossible: false,
    mode: "answer",
    note:
      "Two entities share nearly identical roles across dates; tests whether attention disambiguates the active 2026 HQ from legacy 2018 offices.",
    context:
      "Acme Robotics maintained a legacy assembly facility in Detroit until 2018 and a regional sales branch in Austin, before relocating its global engineering headquarters to Zurich in 2026.",
    question: "Where is Acme Robotics' global engineering headquarters in 2026?",
  },
  {
    id: "long-window-haystack",
    kind: "Long Multi-Window Haystack (>512 tokens)",
    label: "5 · >512 Haystack",
    expectRefusalImpossible: false,
    mode: "window",
    note:
      "Target lies past token 512: single-pass truncation misses it completely, while 384-tok / doc_stride=128 windows rescue it.",
    context: `${
      Array.from({ length: 58 }, (_, i) =>
        `Audit log entry ${i + 1}: Kubernetes pod readiness probe passed in cluster shard-${
          i % 7
        } with nominal latency.`).join(" ")
    } Final compliance finding: the HSM emergency recovery seed is stored in Vault-Zurich-99.`,
    question: "Where is the HSM emergency recovery seed stored?",
  },
  {
    id: "numeric-currency-date",
    kind: "Numeric Currency & Date Disambiguation",
    label: "6 · Currency / Date",
    expectRefusalImpossible: false,
    mode: "answer",
    note:
      "Distinguishing 2025 vs 2026 dates and $14.2M seed vs $88.5M Series B valuation inside one compact sentence.",
    context:
      "On March 12, 2025 Vertex Bio closed a $14.2 million seed round, and on November 4, 2026 the company raised $88.5 million in Series B financing led by Sequoia.",
    question: "How much did Vertex Bio raise on November 4, 2026?",
  },
  {
    id: "mixed-case-symbols",
    kind: "Mixed-Case Proper Nouns & Symbols",
    label: "7 · Mixed-Case Symbols",
    expectRefusalImpossible: false,
    mode: "case",
    note:
      "Preserves mixed-case identifiers like iPhone, McDonald, PostgreSQL, and OpenSSL without normalizing them away.",
    context:
      "Lead Architect Clara O'Connor deployed PostgreSQL 17.2 with OpenSSL 3.3.2 on MacStudio-M4 nodes at McDonald Labs.",
    question: "Who deployed PostgreSQL 17.2 at McDonald Labs?",
  },
];

/** Multi-model Presets for Stage 1 DistilBERT Cased SQuAD -> Stage 2 DeBERTa-v3 NLI Groundedness & Contradiction Check. */
export const MULTIMODEL_PRESETS = [
  {
    id: "grounded-nasa",
    label: "Grounded · NASA / GDPR",
    expectedBehavior: "Stage 1 extracts GDPR and HIPAA; Stage 2 NLI confirms passage support.",
    context:
      "During joint Artemis reviews, NASA enforces GDPR and HIPAA safeguards on iPhone SDKs at McDonald Labs in Pasadena.",
    question: "Which privacy regulations does NASA enforce?",
  },
  {
    id: "negation-contradiction",
    label: "Trap · Negation Contradiction",
    expectedBehavior:
      "Stage 1 SQuAD v1.1 is lured onto 'Tokyo' despite explicit negation; Stage 2 NLI flags contradiction.",
    context:
      "The release team deployed staging services in Frankfurt, while production traffic was explicitly prohibited from deploying to Tokyo under export law.",
    question: "Where did production traffic deploy?",
  },
  {
    id: "unanswerable-trap",
    label: "Trap · Unanswerable Forced Span",
    expectedBehavior:
      "Stage 1 SQuAD v1.1 cannot abstain and forces a span; Stage 2 NLI flags missing passage support.",
    context:
      "The solar microgrid charges lithium-iron-phosphate battery banks to 95% capacity before sunset each afternoon.",
    question: "What is the CEO's personal phone number?",
  },
  {
    id: "currency-disambig",
    label: "Grounded · Currency Disambiguation",
    expectedBehavior:
      "Stage 1 separates $88.5 million Series B from $14.2 million seed; Stage 2 NLI verifies entailment.",
    context:
      "Vertex Bio closed a $14.2 million seed round in 2025 and later raised $88.5 million in Series B financing on November 4, 2026.",
    question: "How much did Vertex Bio raise in Series B financing?",
  },
];
