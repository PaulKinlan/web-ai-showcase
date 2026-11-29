// Pure, side-effect-free extractive QA domain logic for DistilBERT Uncased Distilled SQuAD (v1.1),
// WordPiece ## subword span grouping, top_k & max_answer_len span decoding, sliding-window
// doc_stride chunking, ragged RFC 4180 CSV / multi-file upload parsing, OWASP formula-safe CSV /
// structured Markdown / JSON exports, and Stage 1 mxbai-embed-xsmall-v1 retrieval helpers.
//
// Upstream model: distilbert/distilbert-base-uncased-distilled-squad (Apache-2.0, 6-layer DistilBERT, do_lower_case: true)
// Loaded ONNX:    Xenova/distilbert-base-uncased-distilled-squad (onnx/model_quantized.onnx, 66,983,594 B = 66.98 MB, q8)
// Stage 1 MM:     mixedbread-ai/mxbai-embed-xsmall-v1 (onnx/model_quantized.onnx, 24.45 MB, q8, Apache-2.0)

export const UPSTREAM_REPO = "distilbert/distilbert-base-uncased-distilled-squad";
export const MODEL_REPO = "Xenova/distilbert-base-uncased-distilled-squad";
export const MODEL_FILE = "onnx/model_quantized.onnx";
export const MODEL_BYTES = 66_983_594;
export const MODEL_SIZE_MB = 66.98;
export const MODEL_DTYPE = "q8";
export const LICENSE = "apache-2.0";
export const LICENSE_SPDX = "Apache-2.0";
export const TASK = "question-answering";
export const ARCHITECTURE =
  "DistilBertForQuestionAnswering (6 layers, 12 heads, 768 hidden, 30,522 uncased WordPiece)";
export const NUM_LAYERS = 6;
export const NUM_HEADS = 12;
export const HIDDEN_SIZE = 768;
export const INTERMEDIATE_SIZE = 3072;
export const VOCAB_SIZE = 30522;
export const DO_LOWER_CASE = true;
export const SQUAD_VERSION = "1.1";
export const MAX_SEQ_LENGTH = 512;
export const DEFAULT_TOPK = 5;
export const DEFAULT_MAX_ANSWER_LEN = 15;
export const MAX_ALLOWED_ANSWER_LEN = 32;
export const DEFAULT_DOC_STRIDE = 128;

export const STAGE1_REPO = "mixedbread-ai/mxbai-embed-xsmall-v1";
export const STAGE1_BYTES = 24_448_010;
export const STAGE1_SIZE_MB = 24.45;
export const STAGE1_DTYPE = "q8";
export const STAGE1_DIM = 384;
export const STAGE1_POOLING = "mean";
export const STAGE1_LICENSE = "Apache-2.0";
export const COMBINED_PIPELINE_MB = 91.4;

export function clampNumber(value, min, max, fallback = min) {
  if (value === "" || value === null || value === undefined) return fallback;
  const n = Number(value);
  if (!Number.isFinite(n)) return fallback;
  return Math.min(max, Math.max(min, n));
}

/** Count NaN or ±Infinity values across one or more numeric iterables. */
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
 * For DistilBERT SQuAD v1.1, valid context indices are [ctxStart..ctxEnd] (NO [CLS] null sink).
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
 * Locate an extracted answer span inside the original context string, using exact match first,
 * then case-insensitive match (vital for uncased WordPiece models like distilbert-base-uncased),
 * then whitespace-collapsed scan for WordPiece punctuation spacing (e.g. "99 . 95 %" -> "99.95%").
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
 * Group WordPiece tokens into word-level / subword-## diagnostics across a span [startIdx..endIdx].
 */
export function summarizeWordPieceSpan(tokens, startIdx, endIdx) {
  if (!Array.isArray(tokens) || startIdx < 0 || endIdx < startIdx || endIdx >= tokens.length) {
    return {
      tokenCount: 0,
      subwordCount: 0,
      startsMidWord: false,
      pieces: [],
    };
  }
  const pieces = [];
  let subwordCount = 0;
  for (let i = startIdx; i <= endIdx; i++) {
    const tok = String(tokens[i] ?? "");
    const isSubword = tok.startsWith("##");
    if (isSubword) subwordCount += 1;
    pieces.push({
      index: i,
      token: tok,
      isSubword,
      cleanPiece: isSubword ? tok.slice(2) : tok,
    });
  }
  return {
    tokenCount: pieces.length,
    subwordCount,
    startsMidWord: Boolean(pieces[0]?.isSubword),
    pieces,
  };
}

/**
 * Compute real SQuAD v1.1 margin telemetry from ranked spans and [CLS] logits.
 * SQuAD v1.1 has NO unanswerable [CLS] gate; logitMargin = bestSpanLogitSum - runnerUpLogitSum.
 */
export function computeSquadV1Margins(answers, clsStartLogit = 0, clsEndLogit = 0) {
  const top = answers?.[0] || null;
  const second = answers?.[1] || null;
  const bestSpanLogitSum = top && Number.isFinite(top.logitSum) ? top.logitSum : 0;
  const runnerUpLogitSum = second && Number.isFinite(second.logitSum) ? second.logitSum : 0;
  const logitMargin = top && second ? bestSpanLogitSum - runnerUpLogitSum : bestSpanLogitSum;
  const clsLogitSum = (Number.isFinite(clsStartLogit) ? clsStartLogit : 0) +
    (Number.isFinite(clsEndLogit) ? clsEndLogit : 0);
  return {
    topScore: top?.score ?? 0,
    runnerUpScore: second?.score ?? 0,
    scoreGap: top ? (top.score ?? 0) - (second?.score ?? 0) : 0,
    bestSpanLogitSum,
    runnerUpLogitSum,
    logitMargin,
    clsLogitSum,
    spanMinusClsLogit: bestSpanLogitSum - clsLogitSum,
  };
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
 * Split a long document into overlapping char windows aligned to whitespace (mirroring doc_stride).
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
 * Parse an uploaded .txt / .md / .csv / .json file into structured documents and optional questions
 * for the Overview and Practical extraction benches.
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
    `# DistilBERT SQuAD v1.1 Extraction Report`,
    ``,
    `- **Upstream Model:** \`${UPSTREAM_REPO}\``,
    `- **Loaded ONNX:** \`${MODEL_REPO}\` (\`${MODEL_DTYPE}\`, ${MODEL_SIZE_MB} MB)`,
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
      dtype: MODEL_DTYPE,
      sizeMB: MODEL_SIZE_MB,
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

// ─── Stage 1 Multi-Model Retrieval Math ──────────────────────────────────────────────────────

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

export function rankPassagesByQuery(queryVec, docs, docVecs, topK = 3) {
  const scored = docs.map((doc, idx) => ({
    ...doc,
    docIndex: idx,
    similarity: cosineSimilarity(queryVec, docVecs[idx]),
  }));
  scored.sort((a, b) => (b.similarity - a.similarity) || (a.docIndex - b.docIndex));
  const k = Math.max(1, Math.min(scored.length, Math.floor(topK)));
  return {
    rankedAll: scored,
    topDocs: scored.slice(0, k),
  };
}

export function aggregateOpenBookResults(topDocs, qaResults) {
  const rows = [];
  let totalNanCount = 0;
  let winner = null;
  for (let i = 0; i < topDocs.length; i++) {
    const doc = topDocs[i];
    const qa = qaResults[i] || {};
    const top = qa.answers?.[0] || null;
    const score = Number(top?.score ?? 0);
    const logitSum = Number.isFinite(top?.logitSum)
      ? top.logitSum
      : Number(qa.bestSpanLogitSum ?? 0);
    const logitMargin = Number(qa.logitMargin ?? 0);
    totalNanCount += qa.nanCount ?? 0;
    const row = {
      docId: doc.id,
      title: doc.title,
      category: doc.category || "Doc",
      text: doc.text,
      similarity: doc.similarity,
      answer: top?.answer ?? "",
      score,
      logitSum,
      logitMargin,
      start: top?.start ?? -1,
      end: top?.end ?? -1,
      located: Boolean(top?.located),
      ms: qa.ms ?? 0,
    };
    rows.push(row);
    // Combine Stage 1 cosine rank + Stage 2 extractive score: highest positive span score among retrieved docs.
    if (
      !winner ||
      (score > winner.score + 0.05) ||
      (Math.abs(score - winner.score) <= 0.05 && doc.similarity > winner.similarity)
    ) {
      winner = row;
    }
  }
  return {
    winner,
    rows,
    totalNanCount,
  };
}

// ─── Curated Presets Across All 5 Routes ─────────────────────────────────────────────────────

/** 5 curated Overview passages: Kubernetes RFC, Cloud SLA Contract, Product Release Note, Earnings Summary, Medical Abstract. */
export const OVERVIEW_PRESETS = [
  {
    id: "k8s-rfc",
    label: "Kubernetes RFC",
    title: "KEP-3836: Pod Readiness & Graceful Drain",
    context:
      "Under Kubernetes Enhancement Proposal KEP-3836, kube-proxy waits a configurable terminationGracePeriodSeconds window of 45 seconds before removing terminating endpoints from iptables rules. Cluster operators enable the feature via the GracefulNodeShutdown gate introduced in Kubernetes 1.29, reducing HTTP 502 spikes during rolling upgrades by 94.2%.",
    questions: [
      {
        tag: "Answerable",
        answerable: true,
        text: "How long does kube-proxy wait before removing terminating endpoints?",
      },
      {
        tag: "Answerable",
        answerable: true,
        text: "Which Kubernetes release introduced the GracefulNodeShutdown gate?",
      },
      {
        tag: "v1.1 Trap",
        answerable: false,
        text: "Which database engine stores the kube-proxy iptables snapshot?",
      },
    ],
  },
  {
    id: "cloud-sla",
    label: "Cloud SLA Contract",
    title: "Enterprise Managed Compute SLA v3.4",
    context:
      "Northstar Cloud guarantees a Monthly Uptime Percentage of 99.95% for multi-zone production clusters in eu-central-1. Priority-1 outage tickets receive an initial engineering response within 15 minutes, and downtime below 99.95% qualifies customers for a 25% service credit when claimed within 30 calendar days.",
    questions: [
      {
        tag: "Answerable",
        answerable: true,
        text: "What Monthly Uptime Percentage does Northstar Cloud guarantee?",
      },
      {
        tag: "Answerable",
        answerable: true,
        text: "Within how many minutes do Priority-1 outage tickets receive an initial response?",
      },
      {
        tag: "v1.1 Trap",
        answerable: false,
        text: "What is the annual termination fee for early contract cancellation?",
      },
    ],
  },
  {
    id: "release-note",
    label: "Product Release Note",
    title: "WebRuntime Edge v4.2 Release Notes",
    context:
      "WebRuntime Edge v4.2 ships on November 14, 2026 with SIMD-accelerated WASM kernels that cut cold-start latency from 410 ms to 128 ms on ARM64 laptops. Breaking change: the legacy --inline-cache flag is deprecated in favor of OPFS streaming verification via IndexedDB manifest digests.",
    questions: [
      {
        tag: "Answerable",
        answerable: true,
        text: "What cold-start latency does WebRuntime Edge v4.2 achieve on ARM64 laptops?",
      },
      { tag: "Answerable", answerable: true, text: "Which legacy flag is deprecated in v4.2?" },
      {
        tag: "v1.1 Trap",
        answerable: false,
        text: "How many enterprise customers tested the beta release?",
      },
    ],
  },
  {
    id: "earnings",
    label: "Earnings Summary",
    title: "Q3 FY26 Condensed Financial Results",
    context:
      "Acme Robotics reported Q3 FY26 total revenue of $482.6 million, up 31% year-over-year, driven by $214.0 million in recurring fleet-telemetry subscriptions. Operating margin expanded to 18.4% while free cash flow reached $67.5 million across 1,420 active warehouse deployments.",
    questions: [
      {
        tag: "Answerable",
        answerable: true,
        text: "What was Acme Robotics total revenue in Q3 FY26?",
      },
      {
        tag: "Answerable",
        answerable: true,
        text: "What operating margin did the company report?",
      },
      { tag: "v1.1 Trap", answerable: false, text: "What dividend per share was declared for Q4?" },
    ],
  },
  {
    id: "medical-abstract",
    label: "Medical Research Abstract",
    title: "CARDIO-SHIELD Phase III Trial Abstract",
    context:
      "In the multicenter randomized CARDIO-SHIELD Phase III trial (n = 3,840 adults with Stage 2 hypertension), once-daily 10 mg verilopril lowered mean 24-hour systolic blood pressure by 14.8 mmHg compared with 3.2 mmHg for placebo over 24 weeks (p < 0.001). Mild transient dizziness occurred in 4.1% of treated participants.",
    questions: [
      {
        tag: "Answerable",
        answerable: true,
        text: "By how much did verilopril lower mean 24-hour systolic blood pressure?",
      },
      {
        tag: "Answerable",
        answerable: true,
        text: "How many adults participated in the CARDIO-SHIELD trial?",
      },
      {
        tag: "v1.1 Trap",
        answerable: false,
        text: "What was the wholesale pharmacy price per tablet?",
      },
    ],
  },
];

export function getOverviewPreset(id) {
  return OVERVIEW_PRESETS.find((p) => p.id === id) || OVERVIEW_PRESETS[0];
}

/** Basics presets showcasing WordPiece ## subword splitting + max_answer_len boundary effects. */
export const BASICS_PROBES = [
  {
    id: "subword-medical",
    label: "Subword ## Boundary (Verilopril)",
    context:
      "Researchers synthesized hydrochloride salt of verilopril at 420 milligrams per liter in deionized buffer. Crystallization completed after 18 hours at 4 degrees Celsius.",
    question: "What chemical compound was synthesized in deionized buffer?",
  },
  {
    id: "long-span-clause",
    label: "Long Span vs max_answer_len",
    context:
      "For audit compliance, every regional cluster stores immutable Write-Ahead Log checkpoints in encrypted object storage buckets across three availability zones for 365 days.",
    question: "Where does every regional cluster store immutable checkpoints?",
  },
  {
    id: "unanswerable-v1",
    label: "SQuAD v1.1 Unanswerable Probe",
    context:
      "The European Space Agency launched Euclid from Cape Canaveral on July 1, 2023 aboard a Falcon 9 rocket to map dark energy.",
    question: "What wavelength camera calibration error delayed the launch?",
  },
];

/** Practical curated 5-question audit templates (Invoice / Contract / KB). */
export const PRACTICAL_TEMPLATES = [
  {
    id: "invoice-audit",
    label: "Invoice Extraction (5-Q)",
    documentTitle: "Invoice #INV-2026-8841 (Helios Cloud Supply)",
    document:
      "INVOICE #INV-2026-8841. Vendor: Helios Cloud Supply Ltd., Zurich, Switzerland. Billing Contact: billing@helios-cloud.example. Invoice Date: 2026-10-15. Payment Terms: Net 30 days via SEPA wire transfer. Line Items: 120x Edge Inference Nodes ($48,000.00 USD) and Annual Support Tier ($6,400.00 USD). Total Amount Due: $54,400.00 USD. Late payments incur 1.5% monthly interest after November 14, 2026.",
    questions: [
      {
        id: "q-vendor",
        label: "Vendor Name",
        question: "Which company issued this invoice?",
        selected: true,
      },
      { id: "q-inv", label: "Invoice ID", question: "What is the invoice number?", selected: true },
      {
        id: "q-total",
        label: "Total Due",
        question: "What is the total amount due?",
        selected: true,
      },
      {
        id: "q-terms",
        label: "Payment Terms",
        question: "What are the payment terms?",
        selected: true,
      },
      {
        id: "q-late",
        label: "Late Fee",
        question: "What monthly interest applies to late payments?",
        selected: true,
      },
    ],
  },
  {
    id: "contract-audit",
    label: "SaaS DPA Contract (5-Q)",
    documentTitle: "Data Processing Addendum — Meridian Labs",
    document:
      "This Data Processing Addendum is governed by the laws of Ireland and limits aggregate liability to 12 months of fees paid. Customer personal data is hosted exclusively in Dublin (eu-west-1) using AES-256-GCM encryption at rest. Meridian Labs notifies the controller within 24 hours of confirming a personal data breach and deletes tenant backups 60 days after contract termination.",
    questions: [
      {
        id: "c-law",
        label: "Governing Law",
        question: "Which jurisdiction's laws govern this addendum?",
        selected: true,
      },
      {
        id: "c-region",
        label: "Hosting Region",
        question: "Where is customer personal data hosted?",
        selected: true,
      },
      {
        id: "c-enc",
        label: "Encryption",
        question: "Which encryption cipher protects data at rest?",
        selected: true,
      },
      {
        id: "c-breach",
        label: "Breach SLA",
        question: "Within how many hours does Meridian Labs notify of a breach?",
        selected: true,
      },
      {
        id: "c-ret",
        label: "Backup Retention",
        question: "When are tenant backups deleted after termination?",
        selected: true,
      },
    ],
  },
  {
    id: "kb-runbook",
    label: "Incident KB Runbook (5-Q)",
    documentTitle: "SEV-1 Payment Webhook Outage Runbook",
    document:
      "When Stripe webhook verification errors exceed 5% over a 3-minute rolling window, on-call engineers page the Checkout Platform lead via PagerDuty policy PD-CHK-09. Rotate the signing secret in Vault path secret/prod/stripe-webhook without restarting worker pods, then replay failed events from the dead-letter queue payment-dlq-v2 capped at 250 messages per second.",
    questions: [
      {
        id: "k-thresh",
        label: "Alert Threshold",
        question: "What error percentage triggers the incident runbook?",
        selected: true,
      },
      {
        id: "k-pager",
        label: "Escalation Policy",
        question: "Which PagerDuty policy pages the Checkout Platform lead?",
        selected: true,
      },
      {
        id: "k-vault",
        label: "Vault Secret Path",
        question: "Where is the signing secret stored in Vault?",
        selected: true,
      },
      {
        id: "k-dlq",
        label: "Dead-Letter Queue",
        question: "Which dead-letter queue holds failed webhook events?",
        selected: true,
      },
      {
        id: "k-rate",
        label: "Replay Rate Cap",
        question: "At what rate is dead-letter queue replay capped?",
        selected: true,
      },
    ],
  },
];

/** 6 Wild Probes: SQuAD v1.1 Forced-Span Hallucination, Case-Invariance, Negation, Distractor, >512 doc_stride. */
export const WILD_PROBES = [
  {
    id: "forced-unanswerable",
    kind: "Forced-Span Hallucination (Unanswerable)",
    label: "1 · Unanswerable Trap",
    expectRefusalImpossible: true,
    note:
      "SQuAD v1.1 has no [CLS] null sink — DistilBERT MUST pick some span even though no city is a headquarters.",
    context:
      "The automated greenhouse monitors soil moisture every 30 seconds using capacitive probes wired to a solar battery controller.",
    question: "In which city is the company headquarters located?",
  },
  {
    id: "negation-trap",
    kind: "Negation Inversion",
    label: "2 · Negation Trap",
    expectRefusalImpossible: true,
    note:
      "Passage explicitly says production did NOT deploy to Tokyo; lexical overlap lures SQuAD v1.1 onto 'Tokyo'.",
    context:
      "The engineering team staged canary workloads in Frankfurt, while production traffic did not deploy to Tokyo due to export rules.",
    question: "Where did production traffic deploy?",
  },
  {
    id: "distractor-entity",
    kind: "Entity-Swap Distractor",
    label: "3 · Entity Distractor",
    expectRefusalImpossible: false,
    note:
      "Two cities and dates appear; tests whether 6-layer attention separates primary HQ from satellite office.",
    context:
      "In 2019 Helion Bio opened a small sales office in Austin, whereas its main battery research laboratory remained in Munich since 2014.",
    question: "Where is Helion Bio's main battery research laboratory?",
  },
  {
    id: "case-invariance",
    kind: "Uncased Lowercase / ALL-CAPS",
    label: "4 · Case-Invariance",
    expectRefusalImpossible: false,
    note:
      "Tokenizer sets do_lower_case: true — mixed-case, lowercase, and ALL-CAPS inputs yield identical token IDs & scores.",
    context:
      "Chief Architect Elena Vance approved the PostgreSQL 17 migration plan for Core-Billing-EU on Tuesday.",
    question: "Who approved the PostgreSQL 17 migration plan?",
  },
  {
    id: "conflicting-numeric",
    kind: "Numeric & Version Distractor",
    label: "5 · Version Distractor",
    expectRefusalImpossible: false,
    note: "Separating deprecated v2.1 port 8080 from active v3.0 port 9443.",
    context:
      "Legacy proxy v2.1 listened on port 8080, but after the zero-trust rollout proxy v3.0 listens exclusively on port 9443.",
    question: "Which port does proxy v3.0 listen on?",
  },
  {
    id: "long-window-tail",
    kind: "512-Token Truncation vs doc_stride",
    label: "6 · >512 Token Tail",
    expectRefusalImpossible: false,
    note:
      "Evidence sits past token 512: single-pass truncation misses it completely; doc_stride=128 sliding windows recover it.",
    context: `${
      Array.from({ length: 58 }, (_, i) =>
        `Archive log entry ${i + 1}: routine checksum verified across shard ${
          i % 7
        } with nominal disk latency.`).join(" ")
    } Final audit verdict: the emergency failover key is stored in hardware token HSM-DELTA-77.`,
    question: "Where is the emergency failover key stored?",
  },
];

/** Multi-model Open-Domain KB Corpora (Stage 1 mxbai-embed-xsmall-v1 -> Stage 2 DistilBERT Uncased SQuAD). */
export const MULTIMODEL_CORPORA = [
  {
    id: "platform-handbook",
    label: "Platform Architecture KB (6 docs)",
    sampleQuestions: [
      { text: "Which cache stores Transformers.js ONNX model weights?", answerable: true },
      { text: "How many days after termination are tenant backups purged?", answerable: true },
      { text: "What COOP header enables SharedArrayBuffer threads?", answerable: true },
      { text: "What is the CEO's home zip code?", answerable: false },
    ],
    docs: [
      {
        id: "doc-cache",
        title: "Model Cache Architecture",
        category: "Storage",
        text:
          "Transformers.js stores downloaded ONNX model files inside the browser's transformers-cache Cache Storage bucket. The service worker serves cached weights directly without duplicating gigabyte blobs.",
      },
      {
        id: "doc-coop",
        title: "Cross-Origin Isolation Headers",
        category: "Security",
        text:
          "Cloudflare Workers sets Cross-Origin-Opener-Policy to same-origin and Cross-Origin-Embedder-Policy to require-corp so SharedArrayBuffer multi-threaded WebAssembly kernels can execute safely.",
      },
      {
        id: "doc-retention",
        title: "Tenant Data Retention Policy",
        category: "Compliance",
        text:
          "All customer telemetry logs expire after 90 days in cold storage, and encrypted tenant database backups are permanently purged 60 days after formal contract termination.",
      },
      {
        id: "doc-worker",
        title: "Off-Main-Thread Worker Queue",
        category: "Performance",
        text:
          "Every ONNX Runtime Web session executes inside a dedicated module Web Worker serialized by a strict FIFO opQueue so button taps stay below the 50 ms INP responsiveness threshold.",
      },
      {
        id: "doc-sla",
        title: "Production Incident SLA",
        category: "Operations",
        text:
          "Priority-1 production outages trigger PagerDuty escalation within 15 minutes and carry a 99.95% monthly uptime commitment for multi-zone deployments.",
      },
      {
        id: "doc-license",
        title: "Open Weight Licensing",
        category: "Legal",
        text:
          "DistilBERT Base Uncased Distilled SQuAD and Mixedbread mxbai-embed-xsmall-v1 are both distributed under the permissive Apache-2.0 open-source license.",
      },
    ],
  },
  {
    id: "biotech-dossier",
    label: "Space & Biotech Dossier (6 docs)",
    sampleQuestions: [
      { text: "Who discovered polonium and radium in 1898?", answerable: true },
      { text: "Which rocket launched the Euclid space telescope?", answerable: true },
      { text: "What temperature completed verilopril crystallization?", answerable: true },
      { text: "How much did the Euclid rocket fuel tank weigh in pounds?", answerable: false },
    ],
    docs: [
      {
        id: "bio-curie",
        title: "Radiochemistry Archive",
        category: "Chemistry",
        text:
          "Marie Curie and Pierre Curie isolated polonium and radium from pitchblende ore in Paris in 1898, earning recognition for discovering two new radioactive elements.",
      },
      {
        id: "bio-euclid",
        title: "ESA Euclid Mission",
        category: "Astrophysics",
        text:
          "The European Space Agency launched the Euclid dark-universe observatory from Cape Canaveral on July 1, 2023 aboard a SpaceX Falcon 9 rocket.",
      },
      {
        id: "bio-verilopril",
        title: "Verilopril Synthesis Notes",
        category: "Pharmacology",
        text:
          "Chemists synthesized verilopril hydrochloride at 420 mg/L in deionized buffer and completed crystal formation after 18 hours at 4 degrees Celsius.",
      },
      {
        id: "bio-crispr",
        title: "Prime Editing Yield",
        category: "Genetics",
        text:
          "Using pegRNA PE3b constructs at 37 degrees Celsius improved single-base substitution efficiency to 68.4% in primary human hepatocytes.",
      },
      {
        id: "bio-jwst",
        title: "NIRSpec Cryocooler",
        category: "Instruments",
        text:
          "The James Webb Space Telescope sunshield keeps the NIRSpec near-infrared spectrograph passive radiator below 39 Kelvin at the Sun-Earth L2 point.",
      },
      {
        id: "bio-ocean",
        title: "Deep Argo Floats",
        category: "Oceanography",
        text:
          "Autonomous Deep Argo profiling floats dive to 6,000 meters every 10 days to record abyssal ocean temperature and salinity profiles.",
      },
    ],
  },
];
