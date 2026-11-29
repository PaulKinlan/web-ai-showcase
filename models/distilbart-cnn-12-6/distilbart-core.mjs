// Pure constants, length/beam validators, ROUGE-L & extractive overlap metrics,
// faithfulness heuristics, byte-level BPE piece classifier, batch document parsers,
// OWASP formula-safe RFC 4180 CSV, JSON, and Markdown exporters for DistilBART CNN 12-6.
// Zero DOM or Worker dependencies so Node unit tests and browser workers share one source of truth.

export const UPSTREAM_MODEL_ID = "sshleifer/distilbart-cnn-12-6";
export const MODEL_ID = "Xenova/distilbart-cnn-12-6";
export const MODEL_LICENSE = "apache-2.0";
export const MODEL_LICENSE_LABEL = "Apache-2.0";
export const HF_TASK = "summarization";
export const PIPELINE_TASK = "summarization";
export const WASM_DTYPE = "q8";

// Verified via Hugging Face ?blobs=true & live Transformers.js 3.7.5 browser download:
export const ENCODER_SIZE_BYTES = 205_100_092;
export const DECODER_SIZE_BYTES = 155_102_167;
export const ONNX_SIZE_BYTES = ENCODER_SIZE_BYTES + DECODER_SIZE_BYTES; // 360,202,259 B
export const SUPPORT_FILES_BYTES = 2_108_614 + 1_855 + 1_335 + 363; // 2,112,167 B
export const WASM_SIZE_BYTES = ONNX_SIZE_BYTES + SUPPORT_FILES_BYTES; // 362,314,426 B
export const WASM_SIZE_MB = 362.31;

// Verified from live config.json (BartForConditionalGeneration):
export const ARCHITECTURE_NAME = "BartForConditionalGeneration";
export const ENCODER_LAYERS = 12;
export const DECODER_LAYERS = 6;
export const D_MODEL = 1024;
export const ENCODER_FFN_DIM = 4096;
export const DECODER_FFN_DIM = 4096;
export const ENCODER_HEADS = 16;
export const DECODER_HEADS = 16;
export const MAX_POSITION_EMBEDDINGS = 1024;
export const VOCAB_SIZE = 50_264;
export const BOS_TOKEN_ID = 0;
export const PAD_TOKEN_ID = 1;
export const EOS_TOKEN_ID = 2;
export const DECODER_START_TOKEN_ID = 2;

// Stage 2 reused cross-encoder NLI model (../zero-shot-text/worker.js):
export const STAGE2_MODEL_ID = "Xenova/nli-deberta-v3-xsmall";
export const STAGE2_LICENSE = "MIT";
export const STAGE2_DTYPE = "q8";
export const STAGE2_SIZE_BYTES = 87_246_587;
export const STAGE2_SIZE_MB = 87.25;
export const COMBINED_SIZE_MB = 449.56;

export const DEFAULT_MIN_LENGTH = 28;
export const DEFAULT_MAX_LENGTH = 90;
export const DEFAULT_NUM_BEAMS = 1;
export const DEFAULT_LENGTH_PENALTY = 1.0;

export const MIN_LENGTH_BOUNDS = { min: 8, max: 140 };
export const MAX_LENGTH_BOUNDS = { min: 20, max: 220 };
export const NUM_BEAMS_BOUNDS = { min: 1, max: 4 };

export function clampNumBeams(value) {
  const n = Math.round(Number(value));
  if (!Number.isFinite(n)) return DEFAULT_NUM_BEAMS;
  return Math.max(NUM_BEAMS_BOUNDS.min, Math.min(NUM_BEAMS_BOUNDS.max, n));
}

export function clampMaxLength(value) {
  const n = Math.round(Number(value));
  if (!Number.isFinite(n)) return DEFAULT_MAX_LENGTH;
  return Math.max(MAX_LENGTH_BOUNDS.min, Math.min(MAX_LENGTH_BOUNDS.max, n));
}

export function clampMinLength(value, maxLength = DEFAULT_MAX_LENGTH) {
  const safeMax = clampMaxLength(maxLength);
  const n = Math.round(Number(value));
  const raw = Number.isFinite(n) ? n : DEFAULT_MIN_LENGTH;
  const upper = Math.min(MIN_LENGTH_BOUNDS.max, Math.max(MIN_LENGTH_BOUNDS.min, safeMax - 4));
  return Math.max(MIN_LENGTH_BOUNDS.min, Math.min(upper, raw));
}

export function normalizeLengthRange(minLength, maxLength) {
  const max = clampMaxLength(maxLength);
  const min = clampMinLength(minLength, max);
  return { minLength: min, maxLength: max };
}

export function calcTokensPerSec(outTokens, ms) {
  const tokens = Number(outTokens);
  const elapsed = Number(ms);
  if (!Number.isFinite(tokens) || !Number.isFinite(elapsed) || tokens <= 0 || elapsed <= 0) {
    return 0;
  }
  return Math.round((tokens / (elapsed / 1000)) * 10) / 10;
}

export function formatDurationMs(ms) {
  const n = Number(ms);
  if (!Number.isFinite(n) || n < 0) return "–";
  if (n < 1000) return `${Math.round(n)} ms`;
  return `${(n / 1000).toFixed(2)} s`;
}

// ── Text Splitting, Lead-K Baseline & ROUGE-L / Extractive Overlap Metrics ────

export function tokenizeWords(text) {
  return String(text ?? "")
    .toLowerCase()
    .replace(/[^a-z0-9%$€£.\-]+/gi, " ")
    .trim()
    .split(/\s+/)
    .filter(Boolean);
}

export function splitSentences(text) {
  const clean = String(text ?? "").replace(/\s+/g, " ").trim();
  if (!clean) return [];
  const parts = clean.split(/(?<=[.!?])\s+(?=[A-Z0-9"“(\[])/);
  return parts.map((s) => s.trim()).filter((s) => s.length > 1);
}

export function extractLeadK(text, k = 3) {
  const sents = splitSentences(text);
  const count = Math.max(1, Math.floor(Number(k) || 3));
  return sents.slice(0, count).join(" ");
}

export function calcCompressionStats({
  inTokens = 0,
  outTokens = 0,
  inChars = 0,
  outChars = 0,
  inWords = 0,
  outWords = 0,
} = {}) {
  const tokIn = Math.max(0, Number(inTokens) || 0);
  const tokOut = Math.max(0, Number(outTokens) || 0);
  const chIn = Math.max(0, Number(inChars) || 0);
  const chOut = Math.max(0, Number(outChars) || 0);
  const wIn = Math.max(0, Number(inWords) || 0);
  const wOut = Math.max(0, Number(outWords) || 0);

  const tokenRatio = tokIn > 0 && tokOut > 0 ? Math.round((tokIn / tokOut) * 100) / 100 : 0;
  const charReductionPct = chIn > 0 ? Math.round(((chIn - chOut) / chIn) * 1000) / 10 : 0;
  const wordReductionPct = wIn > 0 ? Math.round(((wIn - wOut) / wIn) * 1000) / 10 : 0;

  return {
    tokenRatio,
    charReductionPct,
    wordReductionPct,
  };
}

/**
 * Compute word-level ROUGE-L (precision, recall, F1) between a reference/source text and candidate summary.
 */
export function computeRougeL(referenceText, candidateText) {
  const ref = tokenizeWords(referenceText);
  const cand = tokenizeWords(candidateText);
  const m = ref.length;
  const n = cand.length;
  if (!m || !n) {
    return { precision: 0, recall: 0, f1: 0, lcsLength: 0 };
  }

  let prev = new Uint16Array(n + 1);
  let curr = new Uint16Array(n + 1);
  for (let i = 1; i <= m; i++) {
    for (let j = 1; j <= n; j++) {
      if (ref[i - 1] === cand[j - 1]) {
        curr[j] = prev[j - 1] + 1;
      } else {
        curr[j] = prev[j] >= curr[j - 1] ? prev[j] : curr[j - 1];
      }
    }
    const tmp = prev;
    prev = curr;
    curr = tmp;
    curr.fill(0);
  }

  const lcsLength = prev[n];
  const precision = Math.round((lcsLength / n) * 1000) / 1000;
  const recall = Math.round((lcsLength / m) * 1000) / 1000;
  const f1 = precision + recall > 0
    ? Math.round(((2 * precision * recall) / (precision + recall)) * 1000) / 1000
    : 0;

  return { precision, recall, f1, lcsLength };
}

/**
 * Measure extractive copy rate vs abstractive novelty between source and generated summary.
 */
export function computeExtractiveOverlap(sourceText, summaryText) {
  const srcWords = tokenizeWords(sourceText);
  const sumWords = tokenizeWords(summaryText);
  if (!srcWords.length || !sumWords.length) {
    return {
      copiedUnigramRate: 0,
      novelUnigramRate: 0,
      copiedBigramRate: 0,
      novelBigramRate: 0,
      abstractivenessPct: 0,
    };
  }

  const srcUni = new Set(srcWords);
  let copiedUni = 0;
  for (const w of sumWords) {
    if (srcUni.has(w)) copiedUni += 1;
  }
  const copiedUnigramRate = Math.round((copiedUni / sumWords.length) * 1000) / 1000;
  const novelUnigramRate = Math.round((1 - copiedUnigramRate) * 1000) / 1000;

  const makeBigrams = (arr) => {
    const out = [];
    for (let i = 0; i < arr.length - 1; i++) out.push(`${arr[i]} ${arr[i + 1]}`);
    return out;
  };
  const srcBi = new Set(makeBigrams(srcWords));
  const sumBi = makeBigrams(sumWords);
  let copiedBi = 0;
  for (const bg of sumBi) {
    if (srcBi.has(bg)) copiedBi += 1;
  }
  const copiedBigramRate = sumBi.length
    ? Math.round((copiedBi / sumBi.length) * 1000) / 1000
    : copiedUnigramRate;
  const novelBigramRate = Math.round((1 - copiedBigramRate) * 1000) / 1000;
  const abstractivenessPct = Math.round(novelBigramRate * 1000) / 10;

  return {
    copiedUnigramRate,
    novelUnigramRate,
    copiedBigramRate,
    novelBigramRate,
    abstractivenessPct,
  };
}

/**
 * Deterministic lexical faithfulness heuristic (numbers, capitalized entities, negation signals).
 * Clearly complementary to live DeBERTa-v3 NLI entailment on multi-model/.
 */
export function computeFaithfulnessHeuristics(sourceText, summaryText) {
  const src = String(sourceText ?? "");
  const sum = String(summaryText ?? "");
  const extractNums = (
    s,
  ) => [...new Set((s.match(/\b\d+(?:[.,]\d+)?%?\b/g) || []).map((x) => x.replace(/,/g, "")))];

  const srcNums = extractNums(src);
  const sumNums = extractNums(sum);
  const srcNumSet = new Set(srcNums);
  const novelNumbers = sumNums.filter((n) => !srcNumSet.has(n));
  const preservedNumbers = sumNums.filter((n) => srcNumSet.has(n));

  const NEG_RE =
    /\b(?:not|never|no|neither|nor|without|declined|cancelled|canceled|rejected|failed)\b/gi;
  const srcNegs = (src.match(NEG_RE) || []).length;
  const sumNegs = (sum.match(NEG_RE) || []).length;
  const negationDropped = srcNegs > 0 && sumNegs === 0;

  const flags = [];
  if (novelNumbers.length > 0) {
    flags.push(`Unseen number(s): ${novelNumbers.join(", ")}`);
  }
  if (negationDropped) {
    flags.push("Source contains negation cue(s) absent from summary");
  }

  let status = "good";
  let label = "Lexically grounded";
  if (novelNumbers.length > 0) {
    status = "bad";
    label = "Numeric drift";
  } else if (negationDropped) {
    status = "warn";
    label = "Check negation";
  }

  return {
    status,
    label,
    sourceNumbers: srcNums,
    summaryNumbers: sumNums,
    preservedNumbers,
    novelNumbers,
    sourceNegationCount: srcNegs,
    summaryNegationCount: sumNegs,
    negationDropped,
    flags,
  };
}

/**
 * Word-level LCS diff for Basics comparison (Lead-3 vs DistilBART).
 */
export function computeWordDiff(baseText, compareText) {
  const splitRaw = (s) => String(s ?? "").trim().split(/\s+/).filter(Boolean);
  const a = splitRaw(baseText);
  const b = splitRaw(compareText);
  const m = a.length;
  const n = b.length;
  if (!m && !n) return { tokens: [], identical: true, changedCount: 0, similarity: 1 };

  const dp = Array.from({ length: m + 1 }, () => new Uint16Array(n + 1));
  for (let i = m - 1; i >= 0; i--) {
    for (let j = n - 1; j >= 0; j--) {
      if (a[i] === b[j]) dp[i][j] = dp[i + 1][j + 1] + 1;
      else dp[i][j] = dp[i + 1][j] >= dp[i][j + 1] ? dp[i + 1][j] : dp[i][j + 1];
    }
  }

  const tokens = [];
  let i = 0;
  let j = 0;
  let same = 0;
  let changed = 0;
  while (i < m && j < n) {
    if (a[i] === b[j]) {
      tokens.push({ text: a[i], kind: "same" });
      same += 1;
      i += 1;
      j += 1;
    } else if (dp[i + 1][j] >= dp[i][j + 1]) {
      tokens.push({ text: a[i], kind: "removed" });
      changed += 1;
      i += 1;
    } else {
      tokens.push({ text: b[j], kind: "added" });
      changed += 1;
      j += 1;
    }
  }
  while (i < m) {
    tokens.push({ text: a[i], kind: "removed" });
    changed += 1;
    i += 1;
  }
  while (j < n) {
    tokens.push({ text: b[j], kind: "added" });
    changed += 1;
    j += 1;
  }

  const total = same + changed;
  return {
    tokens,
    identical: changed === 0,
    changedCount: changed,
    similarity: total > 0 ? Math.round((same / total) * 1000) / 1000 : 1,
  };
}

// ── Byte-Level BPE Token Classifier & 1024-Position Truncation Audit ──────────

export function computeTruncationAudit(tokenCount, maxPositions = MAX_POSITION_EMBEDDINGS) {
  const count = Math.max(0, Math.floor(Number(tokenCount) || 0));
  const limit = Math.max(1, Math.floor(Number(maxPositions) || MAX_POSITION_EMBEDDINGS));
  const truncatedTokens = Math.max(0, count - limit);
  const retainedTokens = Math.min(count, limit);
  const truncated = truncatedTokens > 0;
  const utilizationPct = Math.min(100, Math.round((retainedTokens / limit) * 1000) / 10);
  return {
    totalTokens: count,
    maxPositions: limit,
    retainedTokens,
    truncatedTokens,
    truncated,
    utilizationPct,
  };
}

/**
 * Classify BART byte-level BPE pieces (<s>, </s>, <pad>, <unk>, Ġ word-start, continuation).
 */
export function formatBpePieces(rawTokens, ids = []) {
  const tokens = Array.isArray(rawTokens) ? rawTokens : [];
  const pieces = [];
  let contentPieces = 0;
  let wordStarts = 0;
  let subwordCount = 0;
  let specialCount = 0;

  for (let i = 0; i < tokens.length; i++) {
    const raw = String(tokens[i] ?? "");
    const id = Number.isFinite(ids[i]) ? Number(ids[i]) : null;
    const isSpecial = raw === "<s>" || raw === "</s>" || raw === "<pad>" || raw === "<unk>" ||
      raw === "<mask>";
    let kind = "subword";
    if (isSpecial) {
      kind = "special";
      specialCount += 1;
    } else if (raw.startsWith("Ġ") || i === 0 || (i === 1 && tokens[0] === "<s>")) {
      kind = "start";
      contentPieces += 1;
      wordStarts += 1;
    } else {
      kind = "subword";
      contentPieces += 1;
      subwordCount += 1;
    }

    const display = raw.startsWith("Ġ") ? raw.slice(1) || "Ġ" : raw;
    pieces.push({ index: i, raw, display, kind, id });
  }

  const effectiveWords = Math.max(wordStarts, contentPieces > 0 ? 1 : 0);
  const fertility = effectiveWords > 0
    ? Math.round((contentPieces / effectiveWords) * 100) / 100
    : 0;

  return {
    pieces,
    contentPieces,
    wordCount: effectiveWords,
    subwordCount,
    specialCount,
    fertility,
    totalTokens: pieces.length,
  };
}

// ── Batch Document Parsers & Formula-Safe CSV / JSON / Markdown Exports ──────

export function parseBatchTextBriefs(raw) {
  const clean = String(raw ?? "").replace(/^\uFEFF/, "").replace(/\r\n/g, "\n").replace(/\r/g, "\n")
    .trim();
  if (!clean) return [];
  const blocks = /\n-{3,}\n/.test(clean) || /\n{2,}/.test(clean)
    ? clean.split(/\n-{3,}\n|\n{2,}/)
    : clean.split("\n");
  return blocks
    .map((b) => b.replace(/\s+/g, " ").trim())
    .filter(Boolean)
    .map((text, idx) => ({
      id: `doc-${idx + 1}`,
      title: `Brief ${idx + 1}`,
      text,
    }));
}

export function parseMarkdownSections(raw) {
  const clean = String(raw ?? "").replace(/^\uFEFF/, "").replace(/\r\n/g, "\n").replace(/\r/g, "\n")
    .trim();
  if (!clean) return [];
  const lines = clean.split("\n");
  const sections = [];
  let title = "";
  let buf = [];

  const flush = () => {
    const body = buf.join(" ").replace(/\s+/g, " ").trim();
    if (body) {
      sections.push({
        id: `sec-${sections.length + 1}`,
        title: title || `Section ${sections.length + 1}`,
        text: body,
      });
    }
    buf = [];
  };

  for (const line of lines) {
    const hm = line.match(/^#{1,6}\s+(.+)$/);
    if (hm) {
      flush();
      title = hm[1].trim();
    } else if (/^-{3,}$/.test(line.trim())) {
      flush();
      title = "";
    } else if (line.trim()) {
      buf.push(line.trim());
    }
  }
  flush();

  if (!sections.length) {
    return parseBatchTextBriefs(clean);
  }
  return sections;
}

export function parseCsvRows(raw) {
  const input = String(raw ?? "").replace(/^\uFEFF/, "");
  if (!input.trim()) return [];
  const rows = [];
  let row = [];
  let field = "";
  let inQuotes = false;

  for (let i = 0; i < input.length; i++) {
    const ch = input[i];
    if (inQuotes) {
      if (ch === '"') {
        if (input[i + 1] === '"') {
          field += '"';
          i += 1;
        } else {
          inQuotes = false;
        }
      } else {
        field += ch;
      }
    } else if (ch === '"') {
      inQuotes = true;
    } else if (ch === ",") {
      row.push(field);
      field = "";
    } else if (ch === "\r") {
      if (input[i + 1] === "\n") i += 1;
      row.push(field);
      rows.push(row);
      row = [];
      field = "";
    } else if (ch === "\n") {
      row.push(field);
      rows.push(row);
      row = [];
      field = "";
    } else {
      field += ch;
    }
  }
  row.push(field);
  if (row.length > 1 || row[0] !== "") rows.push(row);
  return rows;
}

export function normalizeCsvRow(row, expectedLen) {
  const len = Math.max(0, Math.floor(Number(expectedLen) || 0));
  const out = new Array(len);
  for (let i = 0; i < len; i++) {
    out[i] = String(row?.[i] ?? "");
  }
  return out;
}

export function parseBatchJson(raw) {
  const clean = String(raw ?? "").replace(/^\uFEFF/, "").trim();
  if (!clean) return [];
  const parsed = JSON.parse(clean);
  if (Array.isArray(parsed)) {
    return parsed
      .map((item, idx) => {
        if (typeof item === "string") {
          const text = item.trim();
          return text ? { id: `item-${idx + 1}`, title: `Item ${idx + 1}`, text } : null;
        }
        if (item && typeof item === "object") {
          const text = String(item.text ?? item.body ?? item.article ?? item.content ?? "").trim();
          const title = String(item.title ?? item.headline ?? item.id ?? `Item ${idx + 1}`).trim();
          const id = String(item.id ?? `item-${idx + 1}`);
          return text ? { id, title, text } : null;
        }
        return null;
      })
      .filter(Boolean);
  }
  if (parsed && typeof parsed === "object") {
    const out = [];
    for (const [k, v] of Object.entries(parsed)) {
      if (typeof v === "string" && v.trim()) {
        out.push({ id: k, title: k, text: v.trim() });
      } else if (v && typeof v === "object") {
        const text = String(v.text ?? v.body ?? v.article ?? v.content ?? "").trim();
        if (text) out.push({ id: k, title: String(v.title || k), text });
      }
    }
    return out;
  }
  throw new Error("JSON input must be an array or object of text documents.");
}

// OWASP CSV Formula Injection defense
const CSV_FORMULA_PREFIX_RE = /^[\t\r\n ]*[=+\-@\t\r]/;

export function csvCell(value) {
  let s = String(value ?? "");
  if (CSV_FORMULA_PREFIX_RE.test(s)) {
    s = "'" + s;
  }
  if (/[",\r\n]/.test(s)) {
    return `"${s.replace(/"/g, '""')}"`;
  }
  return s;
}

export function formatCsvMatrix(matrix) {
  const rows = Array.isArray(matrix) ? matrix : [];
  if (!rows.length) return "";
  return rows.map((row) => row.map((cell) => csvCell(cell)).join(",")).join("\r\n") + "\r\n";
}

export function formatExportCsv(rows, headers) {
  const cols = Array.isArray(headers) ? headers : [];
  if (!cols.length) return "";
  const list = Array.isArray(rows) ? rows : [];
  const matrix = [cols, ...list.map((row) => cols.map((h) => row?.[h] ?? ""))];
  return formatCsvMatrix(matrix);
}

export function formatExportJson(obj) {
  return JSON.stringify(obj, null, 2) + "\n";
}

export function formatExportMarkdown(records, meta = {}) {
  const list = Array.isArray(records) ? records : [];
  const lines = [
    `# ${meta.title || "DistilBART CNN 12-6 Summarization Report"}`,
    "",
    `- Upstream Model: \`${UPSTREAM_MODEL_ID}\``,
    `- Loaded ONNX: \`${MODEL_ID}\` (${WASM_DTYPE}, ${WASM_SIZE_MB} MB)`,
    `- License: ${MODEL_LICENSE_LABEL}`,
    ...(meta.subtitle ? [`- Notes: ${meta.subtitle}`] : []),
    "",
  ];
  for (let i = 0; i < list.length; i++) {
    const r = list[i];
    lines.push(`## ${i + 1}. ${r.title || `Document ${i + 1}`}`);
    lines.push("");
    lines.push(`**Summary:** ${r.summary || "(empty)"}`);
    lines.push("");
    lines.push(
      `- Tokens: ${r.inTokens ?? "–"} -> ${r.outTokens ?? "–"} (${
        r.tokenRatio ?? "–"
      }× compression) · ` +
        `ROUGE-L F1: ${r.rougeLF1 ?? "–"} · Latency: ${formatDurationMs(r.ms)}`,
    );
    lines.push("");
  }
  return lines.join("\n");
}

export function splitSummaryIntoBullets(summary) {
  return splitSentences(summary);
}

export function buildSummaryFaithfulnessHypothesis(sentence) {
  const clean = String(sentence ?? "").trim().replace(/\.$/, "");
  return clean ? `stating that ${clean}` : "";
}

export function alignNliResultsToSentences(nliResult, sentences = []) {
  const rawItems = Array.isArray(nliResult) ? nliResult : [];
  if (!Array.isArray(sentences) || sentences.length === 0) {
    return rawItems.map((item) => ({
      ...item,
      sentence: String(item?.label ?? "").trim(),
    }));
  }

  const buckets = new Map();
  for (const item of rawItems) {
    const key = String(item?.label ?? "").trim();
    if (!buckets.has(key)) buckets.set(key, []);
    buckets.get(key).push(item);
  }

  return sentences.map((sentence) => {
    const clean = String(sentence ?? "").trim();
    const hyp = buildSummaryFaithfulnessHypothesis(clean);
    const candidates = [hyp, clean].filter(Boolean);
    for (const key of candidates) {
      const queue = buckets.get(key);
      if (queue && queue.length > 0) {
        const matched = queue.shift();
        return {
          ...matched,
          sentence: clean || String(matched?.label ?? "").trim(),
        };
      }
    }
    return {
      label: hyp || clean,
      sentence: clean,
      probs: [0, 0, 0],
      missing: true,
    };
  });
}

export function summarizeNliEntailment(nliResult, classNames = [], expectedSentences = null) {
  const names = Array.isArray(classNames) ? classNames : [];
  const entIdx = names.findIndex((c) => /entail/i.test(c));
  const conIdx = names.findIndex((c) => /contradict/i.test(c));
  const neuIdx = names.findIndex((c) => /neutral/i.test(c));

  const orderedItems = Array.isArray(expectedSentences) && expectedSentences.length > 0
    ? alignNliResultsToSentences(nliResult, expectedSentences)
    : (nliResult || []);

  const rows = orderedItems.map((item) => {
    const probs = Array.isArray(item.probs) ? item.probs : [0, 0, 0];
    const entailment = entIdx >= 0 ? Number(probs[entIdx]) || 0 : 0;
    const contradiction = conIdx >= 0 ? Number(probs[conIdx]) || 0 : 0;
    const neutral = neuIdx >= 0 ? Number(probs[neuIdx]) || 0 : 0;
    let verdict = "Neutral / Unsupported";
    let tier = "warn";
    if (contradiction >= 0.45 && contradiction > entailment) {
      verdict = "Contradicts Source";
      tier = "bad";
    } else if (entailment >= 0.5 && entailment >= contradiction) {
      verdict = "Entailed by Source";
      tier = "good";
    }
    return {
      label: item.label,
      sentence: item.sentence ?? String(item.label ?? "").trim(),
      entailment,
      neutral,
      contradiction,
      verdict,
      tier,
    };
  });

  const meanEntailment = rows.length
    ? Math.round((rows.reduce((a, r) => a + r.entailment, 0) / rows.length) * 1000) / 1000
    : 0;
  const maxContradiction = rows.length
    ? Math.round(Math.max(...rows.map((r) => r.contradiction)) * 1000) / 1000
    : 0;
  const supportedCount = rows.filter((r) => r.tier === "good").length;
  const contradictedCount = rows.filter((r) => r.tier === "bad").length;

  return {
    rows,
    meanEntailment,
    maxContradiction,
    supportedCount,
    contradictedCount,
    overallTier: contradictedCount > 0
      ? "bad"
      : supportedCount === rows.length && rows.length > 0
      ? "good"
      : "warn",
    overallLabel: contradictedCount > 0
      ? "Contradiction detected"
      : supportedCount === rows.length && rows.length > 0
      ? "Faithful to source"
      : "Partially neutral / check",
  };
}

// ── Curated Grounded Presets & Empirical Stress Suites ────────────────────────

export const OVERVIEW_PRESETS = [
  {
    id: "eiffel",
    label: "Paris Landmark (HF Card)",
    text:
      "The tower is 324 metres (1,063 ft) tall, about the same height as an 81-storey building, and the tallest structure in Paris. Its base is square, measuring 125 metres (410 ft) on each side. During its construction, the Eiffel Tower surpassed the Washington Monument to become the tallest man-made structure in the world, a title it held for 41 years until the Chrysler Building in New York City was finished in 1930. It was the first structure to reach a height of 300 metres. Due to the addition of a broadcasting aerial at the top of the tower in 1957, it is now taller than the Chrysler Building by 5.2 metres (17 ft). Excluding transmitters, the Eiffel Tower is the second tallest free-standing structure in France after the Millau Viaduct.",
  },
  {
    id: "browser-ai",
    label: "On-Device WebAssembly",
    text:
      "Browser engineers have shipped a quantized encoder-decoder summarization model that executes completely inside a Web Worker using WebAssembly. The 12-layer encoder reads up to 1,024 byte-level BPE tokens locally without uploading user documents to an external API, while a 6-layer distilled decoder generates fluent news-style abstracts in seconds. Enterprises with strict privacy compliance rules are testing local summarization for legal briefs, medical intake notes, and internal incident postmortems where zero-egress guarantees matter more than cloud scale.",
  },
  {
    id: "climate-grid",
    label: "Grid Storage Report",
    text:
      "Regional grid operators added 14.8 gigawatts of utility-scale battery storage over the past twelve months, cutting evening peak gas dispatch by 22 percent across three coastal corridors. Engineers noted that four-hour lithium iron phosphate packs handled 81 percent of dusk ramp events, though transmission bottlenecks in northern substations still curtailed 900 megawatts of midday solar output. Regulators scheduled a fast-track interconnection auction for October to expand high-voltage tie lines before winter heating demand begins.",
  },
  {
    id: "earnings-brief",
    label: "Quarterly Earnings",
    text:
      "Northstar Logistics reported third-quarter revenue of $412 million, an increase of 11.4 percent year over year, driven by automated cold-chain warehousing in Rotterdam and Singapore. Operating margin expanded from 8.2 percent to 10.6 percent after route-planning software trimmed empty-mile freight runs by 19 million kilometers. Management reiterated full-year capital expenditure guidance of $65 million while warning that Red Sea shipping surcharges remain elevated heading into the holiday quarter.",
  },
];

export const BASICS_PRESETS = [
  {
    id: "rail-upgrade",
    label: "Transit Upgrade",
    text:
      "Metropolitan transit authorities completed a fourteen-month modernization of the cross-harbor rail tunnel over the weekend, replacing 38 kilometers of signaling cable and installing automated platform screen doors at eleven underground stations. During construction, commuters relied on express ferry shuttles that added twenty minutes to morning journeys. Full ten-car electric train service resumes Monday at three-minute headways, and planners project daily ridership will climb from 180,000 to 245,000 passengers within six months. Officials credited weekend-only closures with avoiding a multi-year shutdown of the central business loop.",
    note:
      "Lead-3 copies the opening 3 sentences verbatim; watch DistilBART fuse station counts, commuter ferries, and ridership projections under Tight vs Expanded budgets.",
  },
  {
    id: "ocean-observatory",
    label: "Deep-Sea Observatory",
    text:
      "Marine geologists deployed three autonomous benthic sensors 3,900 meters beneath the Pacific abyssal plain to track methane seepage and bottom-current temperatures for twenty-four consecutive months. Unlike cable-tethered observatories that cost millions per kilometer to lay, the titanium spheres wake every six hours, compress acoustic telemetry, and surface via acoustic release at mission end. Early calibration sweeps revealed a 0.4 degree Celsius thermal anomaly near an unmapped hydrothermal chimney forty kilometers west of the main trench. University researchers will share the open dataset once the second recovery ship docks in Seattle next spring.",
    note:
      "Notice how Tight budget (max 42) drops secondary details like Seattle recovery, while Expanded (max 142) approaches or paraphrases Lead-3.",
  },
  {
    id: "chip-fab",
    label: "Semiconductor Packaging",
    text:
      "Semiconductor packaging plants are shifting from organic substrates toward glass-core interposers to keep multi-chiplet AI accelerators flat as die footprints pass 120 millimeters square. Warpage during solder reflow has become the leading yield killer in advanced 2.5D assemblies, forcing foundries to scrap expensive high-bandwidth memory stacks before final testing. Equipment vendors demonstrated laser-drilled through-glass vias with 15-micron pitch that cut signal loss by 28 percent at high frequencies. Mass adoption still waits on automated optical inspection tools capable of spotting micro-cracks inside transparent cores.",
    note:
      "Compare Lead-3 extractive overlap against DistilBART novel bigram rate across technical prose.",
  },
];

export const PRACTICAL_TXT_PRESET = [
  "Incident 408 Summary: Database failover in us-east-1 triggered 4 minutes of elevated API latency at 09:14 UTC after an automated schema migration locked the billing_events table. On-call engineers rolled back migration 20261128_04, drained stuck connection pools across 18 worker nodes, and restored p99 latency below 120 ms by 09:23 UTC. No customer transactions were dropped because idempotent retry queues buffered webhook deliveries during the lock window.",
  "---",
  "Release Note v4.12: The desktop client now ships an offline SQLite full-text index that lets field technicians search 60,000 maintenance manuals inside airplane hangars with zero cellular coverage. Initial index hydration runs in a background Web Worker in 1.8 seconds and consumes 42 MB of OPFS storage. Users can verify index integrity or purge cached manuals directly from Settings > Local Storage.",
  "---",
  "Vendor Security Review: CloudVendor Alpha completed SOC 2 Type II attestation in October with zero critical findings, though auditors flagged two medium-severity gaps around key rotation intervals and stale contractor SSO tokens. Remediation patches were deployed on November 4 and verified via automated IAM policy scans. Legal recommends renewing the annual master services agreement with a 30-day termination clause.",
].join("\n");

export const PRACTICAL_MD_PRESET = [
  "# Q4 Infrastructure Budget Memo",
  "Engineering requests $180,000 for dedicated bare-metal CI runners after build queue wait times doubled from 3 minutes to 7.5 minutes following the monorepo merge. Moving macOS and Linux integration suites onto reserved hosts cuts monthly cloud runner spend by 34 percent and pays back hardware depreciation in seven months.",
  "",
  "# Customer Onboarding Bottleneck",
  "Enterprise accounts currently spend an average of 11 business days waiting for manual SAML metadata validation and custom role mapping. Shipping self-serve XML metadata upload with live dry-run claim previews is projected to cut time-to-first-login under 45 minutes and free 16 hours per week of solutions-engineering capacity.",
  "",
  "# Accessibility Audit Findings",
  "External auditors tested 24 core workflows under VoiceOver and keyboard-only navigation and identified three high-priority defects: sub-44px icon toggles on mobile drawers, missing aria-live announcements during file imports, and low-contrast placeholder text in dark mode. All three fixes target the December sprint prior to the public sector procurement deadline.",
].join("\n");

export const PRACTICAL_CSV_PRESET = [
  "doc_id,department,article_text",
  'DOC-101,Engineering,"Storage engineers replaced legacy synchronous gzip compression with streaming Zstandard in the log archiver, cutting CPU usage by 41 percent and reducing S3 egress volumes by 1.9 terabytes per day. No schema changes were required for downstream Parquet readers."',
  'DOC-102,Operations,"Winter storm warnings across central Europe delayed 27 overnight freight departures out of Frankfurt, prompting dispatchers to reroute medical cold-chain pallets through Zurich and Milan. Normal hub turnarounds are expected within 36 hours once de-icing crews clear aprons."',
  'DOC-103,Finance,"Treasury shifted $45 million from overnight money-market sweeps into laddered three-month Treasury bills ahead of the central bank rate decision, locking in an additional 38 basis points of annualized yield while keeping 60 percent liquidity available within two business days."',
].join("\n");

export const PRACTICAL_JSON_PRESET = JSON.stringify(
  [
    {
      id: "legal-01",
      title: "Data Processing Addendum",
      text:
        "Under the revised Data Processing Addendum, sub-processors must notify controllers at least 30 calendar days before onboarding any regional replica outside the European Economic Area. Controllers retain the right to object in writing within 14 days and terminate affected workspaces without penalty if no alternative region is offered.",
    },
    {
      id: "product-02",
      title: "Offline Voice Notes",
      text:
        "The mobile field app now pairs on-device Whisper speech transcription with local text summarization so nurses can dictate shift handoffs inside basement wards without Wi-Fi. All audio buffers are wiped from RAM immediately after summary generation and never touch third-party cloud storage.",
    },
    {
      id: "research-03",
      title: "Battery Recycling Pilot",
      text:
        "Chemical engineers recovered 97.2 percent of battery-grade lithium carbonate from shredded LFP packs using a closed-loop organic acid leach at 65 degrees Celsius. Because the process avoids smelting at 1,400 degrees, pilot plant energy consumption dropped by 62 percent compared with conventional pyrometallurgy.",
    },
  ],
  null,
  2,
);

const FILLER_PARA =
  "Municipal water engineers inspected forty-two neighborhood pumping stations during the spring maintenance window, logging valve pressure, turbine vibration, and chlorine residual readings across every distribution zone. Crews replaced worn rubber gaskets on older cast-iron mains and calibrated acoustic leak sensors along commercial boulevards so daytime traffic remained uninterrupted. ";

export const WILD_STRESS_PROBES = [
  {
    id: "truncation-cliff",
    category: "Position Limit",
    label: "1024-Token Truncation Cliff",
    minLength: 28,
    maxLength: 85,
    numBeams: 1,
    expectedFailure:
      "BART max_position_embeddings = 1024 silently truncates any facts placed past encoder token 1,024 — watch whether the critical closing reversal disappears.",
    text: Array.from({ length: 16 }, () => FILLER_PARA).join("") +
      "CRITICAL FINAL UPDATE: At 11:58 PM, regulators officially cancelled the entire $900 million aqueduct project after discovering irreversible bedrock instability beneath Reservoir Nine.",
  },
  {
    id: "negation-flip",
    category: "Polarity",
    label: "Negation & Reversal Trap",
    minLength: 24,
    maxLength: 80,
    numBeams: 1,
    expectedFailure:
      "Abstractive decoders trained on affirmative news leads sometimes drop 'did NOT' or invert conditional rejections.",
    text:
      "Despite six months of speculation on financial television, Horizon Robotics did NOT acquire AeroDyne Systems on Friday. The board of directors unanimously rejected the $2.4 billion offer, citing unresolved antitrust objections in Brussels and Tokyo. AeroDyne will NOT lay off factory workers in Osaka and cancelled its planned delisting, remaining an independent publicly traded supplier through 2028.",
  },
  {
    id: "dense-numeric",
    category: "Numbers",
    label: "Dense Numeric Telemetry",
    minLength: 28,
    maxLength: 90,
    numBeams: 1,
    expectedFailure:
      "Dense KPI figures (p95, percentages, dollar figures) stress copy-vs-generate attention and can trigger numeric substitution.",
    text:
      "Cluster eu-west-2 logged 14,820 requests/sec at p50 = 18.4 ms, p95 = 64.9 ms, and p99 = 192.3 ms during Tuesday's peak checkout window. Error rate rose from 0.04% to 0.71% between 14:10 and 14:22 UTC after cache hit ratio dipped from 94.6% to 78.2%. Autoscaling added 36 pods ($142/hr incremental burn), bringing p99 back down to 41.0 ms by 14:29 UTC.",
  },
  {
    id: "dialogue-transcript",
    category: "Domain Shift",
    label: "Multi-Speaker Dialogue",
    minLength: 24,
    maxLength: 85,
    numBeams: 1,
    expectedFailure:
      "CNN/DailyMail news fine-tuning expects third-person journalism; raw speaker turns force DistilBART to guess who said what.",
    text:
      "Maya: Did QA sign off on the WebGPU shader patch?\nDevon: Not yet — Safari 18 passed all 44 tests, but Linux Vulkan hit a NaN in fp16 reduction.\nMaya: Okay, hold the WebGPU rollout on Linux and ship WASM q8 as default.\nDevon: Agreed. I will open a tracking issue and ping release-ops before 4 PM.",
  },
  {
    id: "bullet-vs-prose",
    category: "Structure",
    label: "Bullet List vs News Prose",
    minLength: 24,
    maxLength: 80,
    numBeams: 1,
    expectedFailure:
      "Unpunctuated bullet fragments omit discourse connectives, challenging sentence-boundary synthesis.",
    text:
      "- Server rack migration: 14 cabinets moved from Building A to Building C\n- Power draw dropped 19% via hot-aisle containment\n- Zero unplanned downtime during Sunday 02:00–05:30 cutover\n- Legacy UPS batteries recycled through certified vendor",
  },
  {
    id: "extreme-short",
    category: "Length Pressure",
    label: "Extreme Short Input + Min Length",
    minLength: 45,
    maxLength: 90,
    numBeams: 1,
    expectedFailure:
      "Forcing min_length = 45 on a 9-word sentence forces the decoder to pad or invent plausible-sounding CNN-style details!",
    text: "The neighborhood bakery reopened Saturday after a brief renovation.",
  },
];

export const MULTI_MODEL_PRESETS = [
  {
    id: "faithful-bridge",
    label: "Factual Infrastructure Brief",
    text:
      "Port engineers in Rotterdam inaugurated a 4.2-kilometer automated electric freight conveyor connecting container berths directly to inland rail sidings on Tuesday. Funded jointly by the port authority and European rail grants totaling €68 million, the zero-emission link replaces roughly 1,400 diesel drayage truck trips per day. Initial sensor trials confirmed that automated cranes transfer up to 90 containers per hour even in 50-knot coastal winds.",
    note:
      "Clean factual journalism — Stage 1 summary sentences should show high Stage 2 DeBERTa-v3 Entailment.",
  },
  {
    id: "negation-audit",
    label: "Negation & Cancellation Brief",
    text:
      "Contrary to leaked draft memos, the city council did NOT approve congestion tolls for outer-ring commuters on Wednesday night. Instead, councilors voted 11-to-3 to freeze bridge fares through December 2027 and rejected the proposed evening parking surcharge. Transit advocates said the decision leaves a $24 million gap in bus-electrification funding that the mayor must address next quarter.",
    note:
      "Tests whether DistilBART preserves 'did NOT approve' & 'rejected' — watch Stage 2 catch any polarity flip as Contradiction!",
  },
  {
    id: "telemetry-audit",
    label: "Dense Numbers & Dates Brief",
    text:
      "Solar observatory telemetry recorded a G3 geomagnetic storm at 06:42 UTC on November 12 after a coronal mass ejection struck Earth's magnetosphere at 780 kilometers per second. Grid operators in Quebec and Scandinavia activated transformer reactive-power reserves for six hours, preventing voltage sags across 315-kilovolt lines. Aurora displays were photographed as far south as Prague before solar wind speeds subsided below 490 kilometers per second.",
    note:
      "Pairs DistilBART numeric compression with DeBERTa-v3 NLI verification on each generated claim.",
  },
];

export const ARCHITECTURE_STAGES = [
  {
    step: "1 · Byte-Level BPE (50,264)",
    detail:
      "Encodes raw UTF-8 bytes into RoBERTa/BART BPE token IDs (<s>=0, <pad>=1, </s>=2) capped at 1,024 positions.",
  },
  {
    step: "2 · 12-Layer Encoder",
    detail:
      "Full 12-layer bidirectional BART encoder (d_model=1024, 16 heads, 4096 FFN) builds contextual source representations.",
  },
  {
    step: "3 · 6-Layer Distilled Decoder",
    detail:
      "Shrink-and-finetune 6-layer causal decoder (halved from bart-large-cnn's 12) attends over encoder states via cross-attention.",
  },
  {
    step: "4 · Autoregressive Decoding",
    detail:
      "Applies min_length, max_length, no_repeat_ngram_size=3, and greedy (beams=1) or beam search over merged q8 ONNX.",
  },
];
