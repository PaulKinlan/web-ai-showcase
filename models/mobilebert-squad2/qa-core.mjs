// Pure, side-effect-free extractive QA + SQuAD v2 abstention domain logic, sliding-window
// document chunking, multi-format upload parsing (.txt/.md/.csv/.json), calibration curves,
// sentence answerability heat-maps, open-book retrieval ranking, and formula-safe RFC 4180 CSV /
// JSON exports for MobileBERT-SQuAD2.
//
// Upstream model: csarron/mobilebert-uncased-squad-v2 (MIT, 25M params, 24-layer bottleneck MobileBERT)
// Loaded ONNX:    onnx-community/mobilebert-uncased-squad-v2-ONNX (onnx/model_quantized.onnx, 26,903,231 B, q8)
// Multi-model S1: Snowflake/snowflake-arctic-embed-xs (onnx/model_quantized.onnx, 22,972,992 B, q8, Apache-2.0)

export const UPSTREAM_REPO = "csarron/mobilebert-uncased-squad-v2";
export const MODEL_REPO = "onnx-community/mobilebert-uncased-squad-v2-ONNX";
export const MODEL_FILE = "onnx/model_quantized.onnx";
export const MODEL_BYTES = 26_903_231;
export const MODEL_SIZE_MB = 26.9;
export const MODEL_DTYPE = "q8";
export const LICENSE_SPDX = "MIT";
export const MAX_SEQ_LENGTH = 512;
export const MAX_SPAN_TOKENS = 32;
export const DEFAULT_TOPK = 5;
export const DEFAULT_ABSTENTION_THRESHOLD = 0.25;
export const DEFAULT_CHUNK_CHARS = 1400;
export const DEFAULT_CHUNK_OVERLAP = 400;

export const ARCTIC_REPO = "Snowflake/snowflake-arctic-embed-xs";
export const ARCTIC_BYTES = 22_972_992;
export const ARCTIC_SIZE_MB = 22.97;
export const ARCTIC_DTYPE = "q8";
export const ARCTIC_DIM = 384;
export const ARCTIC_POOLING = "cls";
export const ARCTIC_LICENSE = "Apache-2.0";
export const ARCTIC_QUERY_PREFIX = "Represent this sentence for searching relevant passages: ";

export function clampNumber(value, min, max, fallback = min) {
  if (value === "" || value === null || value === undefined) return fallback;
  const n = Number(value);
  if (!Number.isFinite(n)) return fallback;
  return Math.min(max, Math.max(min, n));
}

/** Parse a confidence threshold in [0, 1] safely without treating 0.00 as falsy. */
export function parseFiniteThreshold(rawValue, fallback = DEFAULT_ABSTENTION_THRESHOLD) {
  return clampNumber(rawValue, 0, 1, fallback);
}

/** Apply Snowflake Arctic Embed XS's asymmetric retrieval prefix to queries (never passages). */
export function formatArcticQuery(query) {
  const clean = String(query ?? "").trim();
  if (!clean) return "";
  if (clean.startsWith(ARCTIC_QUERY_PREFIX)) return clean;
  return `${ARCTIC_QUERY_PREFIX}${clean}`;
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
 * (for MobileBERT SQuAD v2: [0, ctxStart, ..., ctxEnd], where index 0 is [CLS] null/no-answer).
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
 * Find the context token range [ctxStart, ctxEnd] in a MobileBERT sequence:
 *   [CLS] question [SEP] context [SEP]   (sepTokenId = 102, token_type_ids = 0...0, 1...1)
 * Uses token_type_ids when available (segment 1 up to final [SEP]), falling back cleanly to [SEP] offsets.
 */
export function findContextTokenRange(tokenIds, sepTokenId = 102, tokenTypeIds = null) {
  const sepIdx = [];
  for (let i = 0; i < tokenIds.length; i++) {
    if (tokenIds[i] === sepTokenId) sepIdx.push(i);
  }
  if (tokenTypeIds && tokenTypeIds.length === tokenIds.length) {
    let firstSeg1 = -1;
    let lastSeg1 = -1;
    for (let i = 0; i < tokenTypeIds.length; i++) {
      if (tokenTypeIds[i] === 1) {
        if (firstSeg1 < 0) firstSeg1 = i;
        lastSeg1 = i;
      }
    }
    if (firstSeg1 >= 0 && lastSeg1 >= firstSeg1) {
      const ctxEnd = tokenIds[lastSeg1] === sepTokenId ? lastSeg1 - 1 : lastSeg1;
      if (ctxEnd >= firstSeg1) {
        return { ctxStart: firstSeg1, ctxEnd, sepIdx };
      }
    }
  }
  if (sepIdx.length >= 2) {
    const firstSep = sepIdx[0];
    const lastSep = sepIdx[sepIdx.length - 1];
    // Handle double-sep edge case cleanly while defaulting to BERT single [SEP].
    const ctxStart = sepIdx.length >= 3 && sepIdx[1] === firstSep + 1 ? sepIdx[1] + 1 : firstSep + 1;
    return {
      ctxStart,
      ctxEnd: Math.max(ctxStart - 1, lastSep - 1),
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
 * Locate an extracted answer span inside the original context string, trimming spaces cleanly
 * and matching case-insensitively (essential for mobilebert-uncased WordPiece outputs) plus
 * whitespace-collapsed fallback so UTF-16 offsets [start, end) align with the original passage.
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

  // Whitespace-collapsed scan (handles WordPiece punctuation spacing like "1 , 500" or line breaks)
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
 * Decide SQuAD v2 answer vs honest abstention using threshold τ ∈ [0.00, 1.00]
 * alongside MobileBERT's exact [CLS] null probability P_start([CLS]) * P_end([CLS]).
 */
export function decideAbstention(topSpanScore, nullProb, threshold = DEFAULT_ABSTENTION_THRESHOLD) {
  const score = Number.isFinite(topSpanScore) ? Math.max(0, topSpanScore) : 0;
  const pNull = Number.isFinite(nullProb) ? clampNumber(nullProb, 0, 1, 0) : 0;
  const t = clampNumber(threshold, 0, 1, DEFAULT_ABSTENTION_THRESHOLD);
  const abstained = score < t;
  const confidenceMargin = score - pNull;
  const verdict = abstained ? "ABSTAINED (not stated in passage)" : "ANSWERED (grounded span)";
  const reason = abstained
    ? `Top span score ${(score * 100).toFixed(2)}% is below τ=${t.toFixed(2)} (null P([CLS]) ${(pNull * 100).toFixed(2)}%).`
    : `Top span score ${(score * 100).toFixed(2)}% meets τ=${t.toFixed(2)} (null P([CLS]) ${(pNull * 100).toFixed(2)}%).`;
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
 * Split long policy/contract/handbook documents into overlapping sliding windows while snapping
 * boundaries cleanly to whitespace so MobileBERT can scan arbitrary-length documents without
 * cutting words in half. Preserves exact UTF-16 [start, end) character offsets in the source text.
 */
export function splitDocumentChunks(
  text,
  { maxChars = DEFAULT_CHUNK_CHARS, overlap = DEFAULT_CHUNK_OVERLAP } = {},
) {
  const src = String(text ?? "");
  if (!src.trim()) return [];
  const win = Math.max(240, Math.floor(Number.isFinite(Number(maxChars)) ? Number(maxChars) : DEFAULT_CHUNK_CHARS));
  const ov = Math.max(0, Math.min(Math.floor(win * 0.6), Math.floor(Number.isFinite(Number(overlap)) ? Number(overlap) : DEFAULT_CHUNK_OVERLAP)));

  if (src.length <= win) {
    return [{ index: 0, start: 0, end: src.length, text: src }];
  }

  const chunks = [];
  let cursor = 0;
  let index = 0;

  while (cursor < src.length) {
    let end = Math.min(src.length, cursor + win);
    if (end < src.length) {
      // Snap end backward to whitespace/newline within the last 25% of the window if possible.
      const minSnap = cursor + Math.floor(win * 0.7);
      let ws = -1;
      for (let i = end; i > minSnap; i--) {
        if (/\s/.test(src[i - 1])) {
          ws = i;
          break;
        }
      }
      if (ws > minSnap) end = ws;
    }

    const rawSlice = src.slice(cursor, end);
    const leadWs = rawSlice.length - rawSlice.trimStart().length;
    const trailWs = rawSlice.length - rawSlice.trimEnd().length;
    const start = cursor + leadWs;
    const trimmedEnd = Math.max(start, end - trailWs);
    const chunkText = src.slice(start, trimmedEnd);

    if (chunkText) {
      chunks.push({ index: index++, start, end: trimmedEnd, text: chunkText });
    }
    if (end >= src.length) break;

    let nextCursor = Math.max(cursor + 1, end - ov);
    if (nextCursor > cursor && nextCursor < end) {
      // Snap next start forward past any split word boundary so chunks start cleanly on words.
      while (nextCursor < end && !/\s/.test(src[nextCursor - 1]) && /\S/.test(src[nextCursor])) {
        nextCursor++;
      }
      while (nextCursor < end && /\s/.test(src[nextCursor])) {
        nextCursor++;
      }
      if (nextCursor >= end) nextCursor = Math.max(cursor + 1, end - ov);
    }
    cursor = nextCursor;
  }

  return chunks;
}

/**
 * Aggregate per-chunk MobileBERT SQuAD v2 outputs for a single checklist question across all
 * sliding windows, mapping the highest-scoring span back to global UTF-16 document offsets or
 * abstaining cleanly across every window.
 */
export function mergeChunkAnswers(chunkRuns, threshold = DEFAULT_ABSTENTION_THRESHOLD) {
  const t = clampNumber(threshold, 0, 1, DEFAULT_ABSTENTION_THRESHOLD);
  const runs = Array.isArray(chunkRuns) ? chunkRuns : [];
  if (!runs.length) {
    const decision = decideAbstention(0, 1, t);
    return {
      answer: "",
      start: -1,
      end: -1,
      located: false,
      spanScore: 0,
      nullProb: 1,
      chunkIndex: 0,
      chunkCount: 0,
      abstained: decision.abstained,
      verdict: decision.verdict,
      nanCount: 0,
      ms: 0,
    };
  }

  let best = null;
  let minNullProb = 1;
  let totalMs = 0;
  let totalNan = 0;

  for (let i = 0; i < runs.length; i++) {
    const run = runs[i] || {};
    totalMs += Number(run.ms ?? 0);
    totalNan += Number(run.nanCount ?? 0);
    const pNull = Number.isFinite(Number(run.nullProb)) ? clampNumber(run.nullProb, 0, 1, 1) : 1;
    if (pNull < minNullProb) minNullProb = pNull;

    const top = run.answers?.[0] || null;
    const score = Number.isFinite(Number(top?.score)) ? Number(top.score) : Number(run.topScore ?? 0);
    const chunkStart = Number.isInteger(run.chunkStart) ? run.chunkStart : 0;
    const localStart = Number.isInteger(top?.start) ? top.start : -1;
    const localEnd = Number.isInteger(top?.end) ? top.end : -1;
    const globalLocated = Boolean(top?.located) && localStart >= 0 && localEnd > localStart;

    if (!best || score > best.spanScore) {
      best = {
        answer: top?.answer ?? "",
        start: globalLocated ? chunkStart + localStart : -1,
        end: globalLocated ? chunkStart + localEnd : -1,
        located: globalLocated,
        spanScore: score,
        nullProb: pNull,
        chunkIndex: Number.isInteger(run.chunkIndex) ? run.chunkIndex : i,
      };
    }
  }

  const decision = decideAbstention(best.spanScore, best.nullProb, t);
  return {
    answer: best.answer,
    start: best.start,
    end: best.end,
    located: best.located,
    spanScore: best.spanScore,
    nullProb: best.nullProb,
    minNullProb,
    chunkIndex: best.chunkIndex,
    chunkCount: runs.length,
    abstained: decision.abstained,
    verdict: decision.verdict,
    nanCount: totalNan,
    ms: Math.round(totalMs * 10) / 10,
  };
}

/** Parse RFC 4180 CSV text into rows of cell strings (handles quotes, doubled quotes, CRLF/LF). */
export function parseCsvRows(csvText) {
  const src = String(csvText ?? "").replace(/\r\n?/g, "\n");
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
  row.push(cell);
  if (row.some((c) => c.trim() !== "")) rows.push(row);
  return rows;
}

/**
 * Parse local uploads (.txt, .md, .csv, .json) for the Practical Batch QA Auditor.
 * Returns { kind: "document" | "checklist" | "bundle", title, documentText?, fields? }.
 */
export function parseAuditorUpload(filename, rawText) {
  const name = String(filename ?? "uploaded-file");
  const lower = name.toLowerCase();
  const text = String(rawText ?? "").replace(/^\uFEFF/, "").replace(/\r\n?/g, "\n").trim();
  if (!text) {
    throw new Error(`File “${name}” is empty.`);
  }

  if (lower.endsWith(".json")) {
    let parsed;
    try {
      parsed = JSON.parse(text);
    } catch (err) {
      throw new Error(`Invalid JSON in “${name}”: ${err?.message || err}`);
    }

    if (Array.isArray(parsed)) {
      const asFields = parsed
        .filter((item) => item && typeof item === "object" && typeof item.question === "string" && item.question.trim())
        .map((item, idx) => ({
          id: String(item.id || `upload-${idx + 1}`),
          label: String(item.label || item.field || item.name || `Question ${idx + 1}`).trim(),
          question: item.question.trim(),
        }));
      if (asFields.length > 0) {
        return { kind: "checklist", title: name, fields: asFields };
      }
      const asDocs = parsed
        .map((item) => (typeof item === "string" ? item.trim() : String(item?.text || item?.content || item?.passage || "").trim()))
        .filter(Boolean);
      if (asDocs.length > 0) {
        return { kind: "document", title: name, documentText: asDocs.join("\n\n") };
      }
      throw new Error(`JSON array in “${name}” needs { question } checklist items or { text } passages.`);
    }

    if (parsed && typeof parsed === "object") {
      const docText = String(parsed.document || parsed.text || parsed.context || parsed.content || "").trim();
      const rawFields = Array.isArray(parsed.fields)
        ? parsed.fields
        : Array.isArray(parsed.questions)
          ? parsed.questions
          : Array.isArray(parsed.checklist)
            ? parsed.checklist
            : null;
      const fields = rawFields
        ? rawFields
            .map((item, idx) => {
              if (typeof item === "string" && item.trim()) {
                return { id: `upload-${idx + 1}`, label: `Check ${idx + 1}`, question: item.trim() };
              }
              if (item && typeof item === "object" && typeof item.question === "string" && item.question.trim()) {
                return {
                  id: String(item.id || `upload-${idx + 1}`),
                  label: String(item.label || item.field || item.name || `Check ${idx + 1}`).trim(),
                  question: item.question.trim(),
                };
              }
              return null;
            })
            .filter(Boolean)
        : null;

      if (docText && fields && fields.length > 0) {
        return { kind: "bundle", title: String(parsed.title || name), documentText: docText, fields };
      }
      if (docText) {
        return { kind: "document", title: String(parsed.title || name), documentText: docText };
      }
      if (fields && fields.length > 0) {
        return { kind: "checklist", title: String(parsed.title || name), fields };
      }
    }
    throw new Error(`JSON in “${name}” must include a "document"/"text" string and/or a "fields"/"questions" list.`);
  }

  if (lower.endsWith(".csv")) {
    const rows = parseCsvRows(text);
    if (!rows.length) throw new Error(`CSV file “${name}” has no rows.`);
    const header = rows[0].map((c) => c.trim().toLowerCase());
    const qCol = header.findIndex((h) => h === "question" || h === "prompt" || h === "query");
    const fCol = header.findIndex((h) => h === "field" || h === "label" || h === "name" || h === "clause");
    const dCol = header.findIndex((h) => h === "document" || h === "context" || h === "passage" || h === "text");

    if (qCol >= 0) {
      const fields = [];
      const docPieces = [];
      for (let r = 1; r < rows.length; r++) {
        const cols = rows[r];
        const q = (cols[qCol] || "").trim();
        if (q) {
          const lbl = (fCol >= 0 ? (cols[fCol] || "") : `Check ${fields.length + 1}`).trim() || `Check ${fields.length + 1}`;
          fields.push({ id: `csv-${r}`, label: lbl, question: q });
        }
        if (dCol >= 0 && (cols[dCol] || "").trim()) {
          docPieces.push(cols[dCol].trim());
        }
      }
      const uniqueDocs = [...new Set(docPieces)];
      if (fields.length > 0 && uniqueDocs.length > 0) {
        return { kind: "bundle", title: name, documentText: uniqueDocs.join("\n\n"), fields };
      }
      if (fields.length > 0) {
        return { kind: "checklist", title: name, fields };
      }
    }

    // Fallback: two-column "field,question" without matching headers, or plain text lines
    const startIdx = header[0] === "field" || header[0] === "label" ? 1 : 0;
    const twoCol = rows
      .slice(startIdx)
      .filter((r) => r.length >= 2 && r[0].trim() && r[1].trim() && /\?$/.test(r[1].trim()));
    if (twoCol.length > 0) {
      return {
        kind: "checklist",
        title: name,
        fields: twoCol.map((r, idx) => ({ id: `csv-${idx + 1}`, label: r[0].trim(), question: r[1].trim() })),
      };
    }

    return {
      kind: "document",
      title: name,
      documentText: rows.map((r) => r.map((c) => c.trim()).filter(Boolean).join(" — ")).join("\n"),
    };
  }

  return { kind: "document", title: name, documentText: text };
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
 * Compute live per-sentence answerability heat-map for a single target question evaluated
 * independently on every sentence in the passage, highlighting which sentences actually support
 * the question vs route probability to [CLS] abstention.
 */
export function computeSentenceAnswerability(
  sentences,
  sentenceRuns,
  threshold = DEFAULT_ABSTENTION_THRESHOLD,
) {
  const t = clampNumber(threshold, 0, 1, DEFAULT_ABSTENTION_THRESHOLD);
  const rows = (sentences || []).map((s, idx) => {
    const run = sentenceRuns?.[idx] || {};
    const top = run.answers?.[0] || null;
    const spanScore = Number.isFinite(Number(top?.score)) ? Number(top.score) : Number(run.topScore ?? 0);
    const nullProb = Number.isFinite(Number(run.nullProb)) ? clampNumber(run.nullProb, 0, 1, 1) : 1;
    const supported = spanScore >= t && Boolean(top?.answer);
    const heatLevel = spanScore >= Math.max(t, 0.5) ? 2 : supported ? 1 : 0;
    return {
      ...s,
      answer: top?.answer ?? "",
      spanScore,
      nullProb,
      supported,
      heatLevel,
      nanCount: Number(run.nanCount ?? 0),
      ms: Number(run.ms ?? 0),
    };
  });

  const supportedCount = rows.filter((r) => r.supported).length;
  const peakScore = rows.reduce((m, r) => Math.max(m, r.spanScore), 0);
  const totalNanCount = rows.reduce((s, r) => s + r.nanCount, 0);

  return {
    sentences: rows,
    totalSentences: rows.length,
    supportedCount,
    unsupportedCount: rows.length - supportedCount,
    peakScore,
    threshold: t,
    totalNanCount,
  };
}

/**
 * Sweep abstention thresholds [0.00..1.00] over labeled answerable + unanswerable QA runs
 * to plot MobileBERT-SQuAD2's real abstention calibration curve (accuracy, precision, FP, FN).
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
 * Rank documents by Stage 1 Snowflake Arctic Embed XS cosine similarity against the query vector.
 */
export function rankPassagesByQuery(queryVec, docs, docEmbeddings, topK = 3) {
  const scored = (docs || []).map((doc, idx) => ({
    ...doc,
    docIndex: idx,
    similarity: cosineSimilarity(queryVec, docEmbeddings[idx]),
  }));
  scored.sort((a, b) => b.similarity - a.similarity);
  const rawK = Number(topK);
  const k = Math.max(1, Math.min(scored.length, Math.floor(Number.isFinite(rawK) ? rawK : 3)));
  return {
    allRanked: scored,
    topDocs: scored.slice(0, k),
  };
}

/**
 * Aggregate Stage 1 Arctic XS retrieval rankings + Stage 2 MobileBERT-SQuAD2 readings across
 * shortlisted passages, selecting the top grounded span or abstaining across the entire corpus.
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
 * Formula-safe RFC 4180 CSV cell escaping. Neutralizes leading =, +, -, @, \t, \r to prevent
 * spreadsheet formula injection when opened in Excel / Google Sheets.
 */
export function escapeCsvCell(value) {
  let s = String(value ?? "");
  if (/^[\s\u00A0]*[=+\-@]|^[\t\r\n]/.test(s)) {
    s = `'${s}`;
  }
  if (/[",\r\n]/.test(s)) {
    return `"${s.replace(/"/g, '""')}"`;
  }
  return s;
}

/** Format Practical QA Auditor checklist snapshot into formula-safe RFC 4180 CSV. */
export function formatChecklistCsv(rows, meta = {}) {
  const header = [
    "field",
    "question",
    "status",
    "extracted_value",
    "span_score",
    "null_prob",
    "chunk_index",
    "chunk_count",
    "char_start",
    "char_end",
    "threshold",
    "model_repo",
    "license",
  ];
  const lines = [header.join(",")];
  const tau = clampNumber(meta.threshold, 0, 1, DEFAULT_ABSTENTION_THRESHOLD);
  for (const r of rows || []) {
    lines.push(
      [
        r.label || "",
        r.question || "",
        r.abstained ? "ABSTAINED" : "ANSWERED",
        r.abstained ? "" : (r.answer || ""),
        Number(r.spanScore ?? 0).toFixed(6),
        Number(r.nullProb ?? 0).toFixed(6),
        r.chunkIndex ?? 0,
        r.chunkCount ?? 1,
        r.abstained ? "" : (r.start ?? ""),
        r.abstained ? "" : (r.end ?? ""),
        tau.toFixed(2),
        meta.modelRepo || MODEL_REPO,
        meta.license || LICENSE_SPDX,
      ]
        .map(escapeCsvCell)
        .join(","),
    );
  }
  return `${lines.join("\r\n")}\r\n`;
}

/** Format Practical QA Auditor snapshot into structured JSON. */
export function formatChecklistJson(rows, meta = {}) {
  const tau = clampNumber(meta.threshold, 0, 1, DEFAULT_ABSTENTION_THRESHOLD);
  return JSON.stringify(
    {
      modelRepo: meta.modelRepo || MODEL_REPO,
      upstream: UPSTREAM_REPO,
      license: meta.license || LICENSE_SPDX,
      dtype: MODEL_DTYPE,
      threshold: tau,
      documentTitle: meta.documentTitle || "Custom document",
      documentLengthChars: Number(meta.documentLengthChars ?? 0),
      chunkCount: Number(meta.chunkCount ?? 1),
      exportedAt: meta.exportedAt || new Date().toISOString(),
      fields: (rows || []).map((r) => ({
        field: r.label || "",
        question: r.question || "",
        status: r.abstained ? "ABSTAINED" : "ANSWERED",
        extractedValue: r.abstained ? null : (r.answer || ""),
        spanScore: Number(r.spanScore ?? 0),
        nullProb: Number(r.nullProb ?? 0),
        chunkIndex: r.chunkIndex ?? 0,
        chunkCount: r.chunkCount ?? 1,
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
        meta.stage1Model || ARCTIC_REPO,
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
      stage1Model: meta.stage1Model || ARCTIC_REPO,
      stage1License: ARCTIC_LICENSE,
      stage2Model: meta.stage2Model || MODEL_REPO,
      stage2License: LICENSE_SPDX,
      threshold: clampNumber(summary?.threshold, 0, 1, DEFAULT_ABSTENTION_THRESHOLD),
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
      { text: "What elements did Marie Curie discover?", answerable: true, tag: "Answerable" },
      { text: "In what year did she win the Nobel Prize in Chemistry?", answerable: true, tag: "Answerable" },
      { text: "What university did Marie Curie graduate from?", answerable: false, tag: "Unanswerable trap" },
      { text: "Who won the 2026 World Cup?", answerable: false, tag: "Unanswerable trap" },
    ],
  },
  {
    id: "contract",
    label: "Policy · SaaS MSA",
    badge: "Legal / Contract",
    context:
      "This Master Services Agreement takes effect on April 1, 2026 between Northstar Cloud Inc. and Meridian Logistics Ltd. Either party may terminate this Agreement for convenience by providing sixty (60) days prior written notice. Northstar Cloud's aggregate liability under this Agreement shall not exceed the total fees paid by Customer in the twelve (12) months immediately preceding the claim. This Agreement is governed by the laws of the State of Delaware, excluding its conflict-of-law rules.",
    questions: [
      { text: "How many days of written notice are required to terminate for convenience?", answerable: true, tag: "Answerable" },
      { text: "Which state's laws govern this agreement?", answerable: true, tag: "Answerable" },
      { text: "What is the hourly fee for on-site employee training?", answerable: false, tag: "Unanswerable trap" },
      { text: "Which arbitration tribunal resolves patent disputes?", answerable: false, tag: "Unanswerable trap" },
    ],
  },
  {
    id: "news",
    label: "Energy · El Hierro Grid",
    badge: "Clean Energy",
    context:
      "On May 14, 2026, the coastal microgrid on El Hierro Island completed a 180-hour uninterrupted run powered solely by wind turbines and pumped-hydro storage. Engineers added 42 megawatt-hours of lithium-iron-phosphate battery reserves in March 2026 to smooth rapid gust fluctuations. Peak daytime demand reached 7.8 megawatts while wholesale balancing costs dropped by 28 percent compared with diesel backup generators.",
    questions: [
      { text: "How much battery storage capacity was added in March 2026?", answerable: true, tag: "Answerable" },
      { text: "By how much did wholesale balancing costs drop?", answerable: true, tag: "Answerable" },
      { text: "Who is the chief executive officer of the island utility?", answerable: false, tag: "Unanswerable trap" },
    ],
  },
  {
    id: "medical",
    label: "Clinical · Discharge Summary",
    badge: "Synthetic Note",
    context:
      "Synthetic Patient Summary: A 58-year-old patient was admitted with paroxysmal atrial fibrillation and discharged in stable sinus rhythm after 48 hours of telemetry monitoring. Discharge medications include apixaban 5 mg twice daily and metoprolol succinate 25 mg once daily. The patient is scheduled for an outpatient 12-lead ECG and cardiology follow-up in 14 days at Harborview Clinic. Avoid grapefruit juice and report any dizziness or unusual bruising immediately.",
    questions: [
      { text: "What dosage of apixaban was prescribed at discharge?", answerable: true, tag: "Answerable" },
      { text: "When is the outpatient cardiology follow-up scheduled?", answerable: true, tag: "Answerable" },
      { text: "What blood type does the patient have?", answerable: false, tag: "Unanswerable trap" },
      { text: "What surgical procedure was performed on the patient's knee?", answerable: false, tag: "Unanswerable trap" },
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
    { id: "cal-1", question: "What elements did Marie Curie discover?", answerable: true, expectedHint: "polonium and radium" },
    { id: "cal-2", question: "When did Marie Curie win the Nobel Prize in Chemistry?", answerable: true, expectedHint: "1911" },
    { id: "cal-3", question: "What were the mobile X-ray units called?", answerable: true, expectedHint: "petites Curies" },
    { id: "cal-4", question: "What university did Marie Curie graduate from?", answerable: false, expectedHint: "Not stated → abstain" },
    { id: "cal-5", question: "Who won the 2026 World Cup?", answerable: false, expectedHint: "Not stated → abstain" },
    { id: "cal-6", question: "What salary did Pierre Curie earn in 1903?", answerable: false, expectedHint: "Not stated → abstain" },
  ],
});

export const CHECKLIST_PRESETS = Object.freeze([
  {
    id: "long-handbook",
    label: "Long Security & Compliance Handbook (Multi-Window)",
    title: "Northstar Cloud — Enterprise Security & Compliance Handbook",
    document: [
      "SECTION 1 · GOVERNANCE & SCOPE\nEffective Date: April 1, 2026. This Master Security & Compliance Handbook governs all production infrastructure operated by Northstar Cloud Inc. for Meridian Logistics Ltd. The initial commercial subscription term is 24 months, renewing annually unless either party delivers written non-renewal notice at least 45 days before the renewal date. Either party may terminate for convenience by providing sixty (60) days prior written notice. This Agreement is governed by the laws of the State of Delaware, excluding conflict-of-law rules.",
      "SECTION 2 · DATA RESIDENCY & ENCRYPTION\nAll customer production databases and object backups are hosted exclusively in Frankfurt, Germany (eu-central-1) with AES-256 encryption at rest and TLS 1.3 enforced on every external and inter-service link. Hardware security modules rotate tenant master keys automatically every 90 days. Raw API access telemetry logs are retained for 90 days and then cryptographically purged, whereas aggregated billing counters are kept for 3 years.",
      "SECTION 3 · INCIDENT RESPONSE & BREACH SLA\nAny production outage impacting more than 5% of authenticated checkout transactions for 3 consecutive minutes triggers a SEV-1 incident declaration. The on-call Incident Commander must acknowledge pages within 5 minutes and publish an initial customer status update within 15 minutes. If mitigation is not reached within 45 minutes, the Commander must page the VP of Infrastructure. For confirmed Personal Data Breaches, Northstar Cloud shall notify Customer without undue delay and no later than 24 hours after awareness.",
      "SECTION 4 · LIABILITY CAP & OPEN-SOURCE POLICY\nNorthstar Cloud's aggregate liability under this Agreement is capped at $250,000 or twelve (12) months of paid subscription fees, whichever is greater. Engineers may submit upstream bug fixes under 200 lines to MIT or Apache-2.0 licensed open-source repositories without prior legal review. All sub-processor additions require 30 days advance written notice to Customer's designated security contact (security-notices@meridian-example.invalid).",
    ].join("\n\n"),
    fields: [
      { id: "eff-date", label: "Effective Date", question: "What is the effective date of the handbook?" },
      { id: "term-notice", label: "Termination Notice", question: "How many days of prior written notice are required to terminate for convenience?" },
      { id: "hosting", label: "Data Hosting City", question: "In which city and country are customer production databases hosted?" },
      { id: "breach-sla", label: "Breach Notification SLA", question: "Within how many hours must Northstar Cloud notify Customer of a Personal Data Breach?" },
      { id: "liab-cap", label: "Liability Cap", question: "What is Northstar Cloud's aggregate liability capped at?" },
      { id: "missing-sla", label: "99.99% Uptime Rebate (Missing Clause)", question: "What percentage monthly fee rebate is granted if uptime drops below 99.99%?" },
    ],
  },
  {
    id: "privacy-dpa",
    label: "Privacy & DPA FAQ Checklist",
    title: "Helios Analytics — Privacy & Data Processing FAQ",
    document:
      "PRIVACY & DATA PROCESSING FAQ\nController: Acme Retail GmbH. Processor: Helios Analytics Corp.\nRetention Window: Raw clickstream event logs are retained for 90 days and then irreversibly purged. Aggregated daily metrics are retained for 3 years.\nBreach Notification: Processor shall notify Controller without undue delay and no later than 24 hours after becoming aware of a Personal Data Breach.\nSub-processor Notice: Processor will provide 30 days advance written notice before onboarding a new sub-processor.\nDPO Contact: privacy-officer@helios-example.invalid.",
    fields: [
      { id: "retention", label: "Raw Log Retention", question: "How long are raw clickstream event logs retained?" },
      { id: "breach-sla", label: "Breach Notification SLA", question: "Within how many hours must the processor notify the controller of a personal data breach?" },
      { id: "subproc", label: "Sub-processor Notice", question: "How many days of advance notice are given before onboarding a new sub-processor?" },
      { id: "dpo", label: "DPO Email", question: "What is the DPO contact email address?" },
      { id: "missing-audit", label: "Annual Audit Fee Cap (Missing)", question: "What is the maximum dollar fee charged for an annual on-site security audit?" },
    ],
  },
  {
    id: "incident-sop",
    label: "Incident Response Runbook",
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

export const ADVERSARIAL_PRESETS = Object.freeze([
  {
    id: "negation-trap",
    label: "Negation & Scope Trap",
    category: "Negation Stress-Test",
    question: "Which cluster went live for customer traffic?",
    passage:
      "After reviewing latency telemetry on June 12, Dr. Elena Vance strictly did not authorize deployment to Tokyo because regional failover failed verification. Instead, only the Zurich cluster went live for customer traffic. Hardware maintenance in Singapore was postponed until next quarter. Backup snapshots remain archived in Dublin.",
    traps: [
      {
        id: "neg-ans",
        kind: "Answerable control",
        question: "Which cluster went live for customer traffic?",
        answerable: true,
        expected: "Zurich",
      },
      {
        id: "neg-trap-1",
        kind: "Negation trap",
        question: "When did Dr. Elena Vance authorize deployment to Tokyo?",
        answerable: false,
        expected: "Abstain (Tokyo deployment was NOT authorized)",
      },
      {
        id: "neg-trap-2",
        kind: "Negation trap",
        question: "Which city was selected for hardware maintenance today?",
        answerable: false,
        expected: "Abstain (Singapore was postponed, not run today)",
      },
    ],
    knockouts: [
      { id: "ko-zurich", label: "Delete “Zurich” clause", target: " Instead, only the Zurich cluster went live for customer traffic.", replacement: "" },
      { id: "ko-negation", label: "Flip negation (“did not authorize” → “authorized”)", target: "strictly did not authorize", replacement: "authorized" },
      { id: "ko-dublin", label: "Delete Dublin sentence (control)", target: " Backup snapshots remain archived in Dublin.", replacement: "" },
    ],
  },
  {
    id: "entity-swap",
    label: "Entity-Swap Distractor Trap",
    category: "Entity-Swap Stress-Test",
    question: "What was the launch budget for Project Orion?",
    passage:
      "Project Orion launched in October 2024 under Team Alpha with an approved budget of $12 million and processed 40,000 daily requests. By contrast, Project Vega was cancelled before beta in March 2025 after failing safety audits, with zero customer traffic recorded. Team Beta later reassigned two engineers to storage compression.",
    traps: [
      {
        id: "ent-ans",
        kind: "Answerable control",
        question: "What was the launch budget for Project Orion?",
        answerable: true,
        expected: "$12 million",
      },
      {
        id: "ent-swap-1",
        kind: "Entity-swap trap",
        question: "What was the launch budget for Project Vega?",
        answerable: false,
        expected: "Abstain (Vega was cancelled; $12M belongs to Orion)",
      },
      {
        id: "ent-swap-2",
        kind: "Entity-swap trap",
        question: "How many daily requests did Team Beta's cancelled model serve?",
        answerable: false,
        expected: "Abstain (40,000 belonged to Orion, not Team Beta)",
      },
    ],
    knockouts: [
      { id: "ko-budget", label: "Delete “$12 million”", target: " with an approved budget of $12 million", replacement: "" },
      { id: "ko-orion", label: "Delete entire Orion sentence", target: "Project Orion launched in October 2024 under Team Alpha with an approved budget of $12 million and processed 40,000 daily requests. ", replacement: "" },
      { id: "ko-vega", label: "Delete Vega sentence (control)", target: "By contrast, Project Vega was cancelled before beta in March 2025 after failing safety audits, with zero customer traffic recorded. ", replacement: "" },
    ],
  },
  {
    id: "out-of-context",
    label: "Out-of-Context & Evidence Knock-Out",
    category: "Impossible-Question Stress-Test",
    question: "What elements did Marie Curie discover?",
    passage:
      "Marie Curie discovered polonium and radium in 1898 while working in Paris with Pierre Curie. She won the Nobel Prize in Physics in 1903 and the Nobel Prize in Chemistry in 1911. During World War I, she deployed mobile X-ray vans called petites Curies to field hospitals. Her original notebooks are preserved inside archival vaults in France.",
    traps: [
      {
        id: "ooc-ans",
        kind: "Answerable control",
        question: "What elements did Marie Curie discover?",
        answerable: true,
        expected: "polonium and radium",
      },
      {
        id: "ooc-1",
        kind: "Out-of-context trap",
        question: "What university did Marie Curie graduate from?",
        answerable: false,
        expected: "Abstain (not in passage)",
      },
      {
        id: "ooc-2",
        kind: "Out-of-context trap",
        question: "Who won the 2026 World Cup?",
        answerable: false,
        expected: "Abstain (out-of-domain impossible question)",
      },
    ],
    knockouts: [
      { id: "ko-elem", label: "Delete “polonium and radium”", target: " polonium and radium", replacement: "" },
      { id: "ko-first-sent", label: "Delete discovery sentence", target: "Marie Curie discovered polonium and radium in 1898 while working in Paris with Pierre Curie. ", replacement: "" },
      { id: "ko-1898", label: "Delete “in 1898” (control)", target: " in 1898", replacement: "" },
    ],
  },
]);

export const CORPUS_PRESETS = Object.freeze([
  {
    id: "web-ai-handbook",
    label: "Browser AI & Platform Spec Library (6 Docs)",
    sampleQuestions: [
      { text: "Which cache bucket stores downloaded Transformers.js model files?", answerable: true },
      { text: "How many layers and bottleneck size does MobileBERT-SQuAD2 use?", answerable: true },
      { text: "Which pooling mode does Snowflake Arctic Embed XS require?", answerable: true },
      { text: "Which HTTP headers enable SharedArrayBuffer for threaded WebAssembly?", answerable: true },
      { text: "Who won the 2026 World Cup?", answerable: false },
    ],
    docs: [
      {
        id: "doc-mobilebert",
        title: "MobileBERT-SQuAD2 Ultra-Light Reader",
        category: "QA Reader",
        text: "csarron/mobilebert-uncased-squad-v2 is a 25M-parameter bottleneck inverted-residual MobileBERT with 24 layers, hidden size 512, and 128-dimensional intra-bottlenecks. Fine-tuned on SQuAD v2.0 (75.2 EM / 78.8 F1), it weighs only 26.90 MB in quantized q8 ONNX (MIT license) and detects unanswerable questions by routing start and end logits to [CLS].",
      },
      {
        id: "doc-arctic",
        title: "Snowflake Arctic Embed XS Retriever",
        category: "Retriever",
        text: "Snowflake/snowflake-arctic-embed-xs encodes queries and passages into 384-dimensional unit vectors using CLS pooling and L2 normalization. Its quantized q8 ONNX checkpoint weighs 22.97 MB under the Apache-2.0 license and requires the asymmetric query prefix Represent this sentence for searching relevant passages: while documents remain unprefixed.",
      },
      {
        id: "doc-caching",
        title: "Browser Model Caching & Offline Storage",
        category: "Storage",
        text: "Transformers.js stores downloaded model files inside the browser Cache Storage bucket named transformers-cache. Service workers serve cached model blobs via caches.match across all caches without duplicating model weights into a second app-shell cache, preventing premature origin quota eviction.",
      },
      {
        id: "doc-isolation",
        title: "Cross-Origin Isolation & Threaded WASM",
        category: "Platform",
        text: "Multi-threaded ONNX Runtime WebAssembly execution requires SharedArrayBuffer, which browsers unlock only when a document is cross-origin isolated. Servers enable cross-origin isolation by returning Cross-Origin-Opener-Policy: same-origin and Cross-Origin-Embedder-Policy: require-corp HTTP response headers.",
      },
      {
        id: "doc-inp",
        title: "Keeping INP Low with Web Workers",
        category: "Performance",
        text: "Running neural network inference inside a dedicated module Web Worker keeps the browser's main thread free for clicks, scrolling, and typing so Interaction to Next Paint (INP) stays below 200 milliseconds. When main-thread loops process large DOM lists, yielding periodically with scheduler.yield() prevents long tasks over 50 milliseconds.",
      },
      {
        id: "doc-squad2",
        title: "Why SQuAD v2 Abstention Matters",
        category: "Safety",
        text: "Unlike SQuAD v1 models that are forced to highlight a span even when a passage never mentions the answer, SQuAD v2 models train on over 50,000 unanswerable questions paired with plausible distractors. Measuring both top span probability and null [CLS] probability lets local QA apps decline unsupported questions instead of fabricating citations.",
      },
    ],
  },
  {
    id: "acme-handbook",
    label: "Acme Engineering & HR Handbook (6 Docs)",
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
