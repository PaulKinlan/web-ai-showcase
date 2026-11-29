// Pure, Node-testable domain core for OPUS-MT EN→ES
// (Helsinki-NLP/opus-mt-en-es → Xenova/opus-mt-en-es, Apache-2.0).
// Zero DOM or browser globals: runs identically in Web Workers, browser pages, and Node tests.

export const UPSTREAM_REPO = "Helsinki-NLP/opus-mt-en-es";
export const MODEL_REPO = "Xenova/opus-mt-en-es";
export const LICENSE_NAME = "Apache-2.0";
export const PIPELINE_TASK = "translation";
export const WASM_DTYPE = "q8";

export const ENCODER_BYTES = 52_899_742;
export const DECODER_BYTES = 60_212_804;
export const MODEL_TOTAL_BYTES = ENCODER_BYTES + DECODER_BYTES; // 113,112,546 B (113.11 MB)
export const MODEL_SIZE_MB = 113.11;

export const MODEL_VOCAB_SIZE = 65_001;
export const MODEL_MAX_LENGTH = 512;
export const ENCODER_LAYERS = 6;
export const DECODER_LAYERS = 6;
export const D_MODEL = 512;
export const ATTENTION_HEADS = 8;
export const FFN_DIM = 2048;
export const PAD_TOKEN_ID = 65_000;
export const DECODER_START_TOKEN_ID = 65_000;
export const EOS_TOKEN_ID = 0;

export const TATOEBA_BLEU = 54.9;
export const TATOEBA_CHRF = 0.721;

export const STAGE2_UPSTREAM_REPO = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2";
export const STAGE2_MODEL_REPO = "Xenova/paraphrase-multilingual-MiniLM-L12-v2";
export const STAGE2_DTYPE = "q8";
export const STAGE2_SIZE_MB = 118;
export const STAGE2_LICENSE = "Apache-2.0";
export const STAGE2_DIM = 384;
export const COMBINED_MULTI_MB = Math.round((MODEL_SIZE_MB + STAGE2_SIZE_MB) * 100) / 100; // 231.11 MB

export const DEFAULT_NUM_BEAMS = 1;
export const MIN_NUM_BEAMS = 1;
export const MAX_NUM_BEAMS = 4;
export const DEFAULT_MAX_NEW_TOKENS = 256;
export const MIN_MAX_NEW_TOKENS = 32;
export const MAX_MAX_NEW_TOKENS = 512;

export function clampNumBeams(val) {
  const n = Math.round(Number(val));
  if (!Number.isFinite(n)) return DEFAULT_NUM_BEAMS;
  return Math.min(MAX_NUM_BEAMS, Math.max(MIN_NUM_BEAMS, n));
}

export function clampMaxNewTokens(val) {
  const n = Math.round(Number(val));
  if (!Number.isFinite(n)) return DEFAULT_MAX_NEW_TOKENS;
  return Math.min(MAX_MAX_NEW_TOKENS, Math.max(MIN_MAX_NEW_TOKENS, n));
}

export function formatDurationMs(ms) {
  const n = Number(ms);
  if (!Number.isFinite(n) || n < 0) return "—";
  if (n >= 1000) return `${(n / 1000).toFixed(2)} s`;
  return `${Math.round(n)} ms`;
}

// ── English & Spanish Text Analysis ───────────────────────────────────────────

const SPANISH_DIACRITIC_RE = /[áéíóúüñÁÉÍÓÚÜÑ]/g;
const SPANISH_INVERTED_RE = /[¿¡]/g;

export function analyzeEnglishText(text) {
  const raw = String(text ?? "");
  const trimmed = raw.trim();
  const totalChars = [...raw].length;
  const words = trimmed ? trimmed.split(/\s+/).filter(Boolean).length : 0;
  const asciiLetters = (raw.match(/[A-Za-z]/g) || []).length;
  const digits = (raw.match(/[0-9]/g) || []).length;
  const sentencesEstimate = trimmed ? splitEnglishSentences(trimmed, { maxChars: 240 }).length : 0;
  return {
    totalChars,
    words,
    asciiLetters,
    digits,
    sentencesEstimate,
  };
}

export function analyzeSpanishText(text) {
  const raw = String(text ?? "");
  const trimmed = raw.trim();
  const chars = [...trimmed].length;
  const words = trimmed ? trimmed.split(/\s+/).filter(Boolean).length : 0;
  const diacritics = (raw.match(SPANISH_DIACRITIC_RE) || []).length;
  const invertedPunct = (raw.match(SPANISH_INVERTED_RE) || []).length;
  return { chars, words, diacritics, invertedPunct };
}

// ── English Sentence Segmentation (512-token safety) ──────────────────────────

const ABBREVIATIONS = new Set([
  "mr",
  "mrs",
  "ms",
  "dr",
  "prof",
  "sr",
  "jr",
  "st",
  "inc",
  "ltd",
  "co",
  "corp",
  "vs",
  "etc",
  "e.g",
  "i.e",
  "u.s",
  "u.k",
  "no",
  "fig",
  "vol",
  "art",
  "sec",
]);

function endsWithAbbreviation(buf) {
  const m = buf.match(/([A-Za-z]+(?:\.[A-Za-z]+)*)\.$/);
  if (!m) return false;
  return ABBREVIATIONS.has(m[1].toLowerCase());
}

/**
 * Split English prose into MarianMT-safe chunks while preserving abbreviations, decimals, and URLs.
 */
export function splitEnglishSentences(text, { maxChars = 240 } = {}) {
  const normalized = String(text ?? "").replace(/\r\n?/g, "\n").trim();
  if (!normalized) return [];

  const paragraphs = normalized
    .split(/\n+/)
    .map((p) => p.trim())
    .filter(Boolean);

  const rawSentences = [];
  for (const para of paragraphs) {
    let cur = "";
    for (let i = 0; i < para.length; i++) {
      const ch = para[i];
      cur += ch;
      const next = para[i + 1] ?? "";
      const prev = i > 0 ? para[i - 1] : "";

      const isTerminal = ch === "!" || ch === "?" ||
        (ch === "." && !/\d/.test(prev) && !/\d/.test(next) && !endsWithAbbreviation(cur));
      const atBoundary = isTerminal && (next === "" || /\s/.test(next) || /["')\]”]/.test(next));

      if (atBoundary) {
        if (/["')\]”]/.test(next)) {
          cur += next;
          i++;
        }
        const trimmed = cur.trim();
        if (trimmed) rawSentences.push(trimmed);
        cur = "";
      }
    }
    if (cur.trim()) rawSentences.push(cur.trim());
  }

  const limit = Math.max(40, Number(maxChars) || 240);
  const out = [];
  for (const sent of rawSentences) {
    if (sent.length <= limit) {
      out.push(sent);
      continue;
    }
    const clauses = sent.split(/(?<=[,;:])\s+/);
    let buf = "";
    for (const clause of clauses) {
      if (buf && (buf.length + 1 + clause.length) > limit) {
        out.push(buf.trim());
        buf = clause;
      } else {
        buf = buf ? `${buf} ${clause}` : clause;
      }
    }
    if (buf.trim()) out.push(buf.trim());
  }
  return out;
}

// ── SentencePiece Subword & Fertility Diagnostics ─────────────────────────────

export function summarizeSentencePieceTokens(tokenEntries, sourceText) {
  const entries = Array.isArray(tokenEntries) ? tokenEntries : [];
  let specialCount = 0;
  let unkCount = 0;
  let wordStartCount = 0;

  const pieces = entries.map((t) => {
    const piece = String(t?.piece ?? "");
    const id = Number(t?.id);
    const isSpecial = piece === "</s>" || piece === "<pad>" || piece === "<unk>" ||
      id === EOS_TOKEN_ID || id === PAD_TOKEN_ID;
    const isUnk = piece === "<unk>";
    if (isSpecial) specialCount += 1;
    if (isUnk) unkCount += 1;
    if (!isSpecial && piece.startsWith("▁")) wordStartCount += 1;
    return {
      id: Number.isFinite(id) ? id : -1,
      piece,
      isSpecial,
      isUnk,
      isWordStart: !isSpecial && piece.startsWith("▁"),
    };
  });

  const contentCount = Math.max(0, pieces.length - specialCount);
  const trimmed = String(sourceText ?? "").trim();
  const srcWords = trimmed ? trimmed.split(/\s+/).filter(Boolean).length : 0;
  const srcChars = [...trimmed].length;
  const subwordFertility = srcWords > 0 ? Math.round((contentCount / srcWords) * 100) / 100 : 0;
  const charsPerToken = contentCount > 0 && srcChars > 0
    ? Math.round((srcChars / contentCount) * 100) / 100
    : 0;

  return {
    pieces,
    totalCount: pieces.length,
    contentCount,
    specialCount,
    unkCount,
    wordStartCount,
    srcWords,
    subwordFertility,
    charsPerToken,
  };
}

// ── Translation Metrics, Expansion & LCS Word Diff ────────────────────────────

export function computeTranslationMetrics(
  { source, translation, inTokens = 0, outTokens = 0, ms = 0 },
) {
  const srcTrimmed = String(source ?? "").trim();
  const tgtTrimmed = String(translation ?? "").trim();
  const srcChars = [...srcTrimmed].length;
  const tgtChars = [...tgtTrimmed].length;
  const srcWords = srcTrimmed ? srcTrimmed.split(/\s+/).filter(Boolean).length : 0;
  const esWords = tgtTrimmed ? tgtTrimmed.split(/\s+/).filter(Boolean).length : 0;
  const safeMs = Math.max(0.1, Number(ms) || 0);
  const tokensPerSec = outTokens > 0 ? Math.round((outTokens / (safeMs / 1000)) * 10) / 10 : 0;
  const tokenRatio = inTokens > 0 ? Math.round((outTokens / inTokens) * 100) / 100 : 0;
  const fertility = srcWords > 0 && inTokens > 0
    ? Math.round((inTokens / srcWords) * 100) / 100
    : 0;
  const expansionPct = srcChars > 0
    ? Math.round(((tgtChars - srcChars) / srcChars) * 1000) / 10
    : 0;

  return {
    srcChars,
    tgtChars,
    srcWords,
    esWords,
    inTokens,
    outTokens,
    tokenRatio,
    fertility,
    expansionPct,
    tokensPerSec,
    ms: Math.round(Number(ms) || 0),
  };
}

export function computeExpansionBudget(sourceText, translationText, maxChars = 24) {
  const srcLen = [...String(sourceText ?? "").trim()].length;
  const esLen = [...String(translationText ?? "").trim()].length;
  const budget = Math.max(1, Number(maxChars) || 24);
  const expansionPct = srcLen > 0 ? Math.round(((esLen - srcLen) / srcLen) * 1000) / 10 : 0;
  const overBy = Math.max(0, esLen - budget);
  let risk = "ok";
  if (esLen > budget) risk = "overflow";
  else if (esLen >= Math.floor(budget * 0.85)) risk = "tight";
  return { srcLen, esLen, budget, expansionPct, overBy, risk };
}

/**
 * Deterministic word-level LCS diff between two Spanish translations.
 * Preserves Unicode diacritics (áéíóúüñ) when comparing normalized tokens.
 */
export function computeWordDiff(textA, textB) {
  const tokenize = (s) =>
    String(s ?? "")
      .trim()
      .split(/\s+/)
      .filter(Boolean);
  const norm = (w) => w.toLowerCase().replace(/^[^\p{L}\p{N}]+|[^\p{L}\p{N}]+$/gu, "");

  const a = tokenize(textA);
  const b = tokenize(textB);
  const n = a.length;
  const m = b.length;

  if (n === 0 && m === 0) {
    return { aTokens: [], bTokens: [], identical: true, overlapRatio: 1 };
  }

  const dp = Array.from({ length: n + 1 }, () => new Uint16Array(m + 1));
  for (let i = n - 1; i >= 0; i--) {
    const ai = norm(a[i]);
    for (let j = m - 1; j >= 0; j--) {
      if (ai && ai === norm(b[j])) {
        dp[i][j] = dp[i + 1][j + 1] + 1;
      } else {
        dp[i][j] = dp[i + 1][j] >= dp[i][j + 1] ? dp[i + 1][j] : dp[i][j + 1];
      }
    }
  }

  const aSame = new Uint8Array(n);
  const bSame = new Uint8Array(m);
  let i = 0;
  let j = 0;
  let matched = 0;
  while (i < n && j < m) {
    const ai = norm(a[i]);
    if (ai && ai === norm(b[j]) && dp[i][j] === dp[i + 1][j + 1] + 1) {
      aSame[i] = 1;
      bSame[j] = 1;
      matched++;
      i++;
      j++;
    } else if (dp[i + 1][j] >= dp[i][j + 1]) {
      i++;
    } else {
      j++;
    }
  }

  const aTokens = a.map((text, idx) => ({ text, kind: aSame[idx] ? "same" : "changed" }));
  const bTokens = b.map((text, idx) => ({ text, kind: bSame[idx] ? "same" : "changed" }));
  const identical = a.join(" ") === b.join(" ");
  const denom = Math.max(1, Math.max(n, m));
  const overlapRatio = Math.round((matched / denom) * 1000) / 1000;

  return { aTokens, bTokens, identical, overlapRatio };
}

/**
 * Inspect real Spanish output for formal (usted/su/le) vs informal (tú/tu/te) register cues
 * and gendered endings (-o/-os vs -a/-as). Purely descriptive telemetry over live outputs.
 */
export function inspectSpanishRegister(translation) {
  const s = ` ${String(translation ?? "").toLowerCase()} `;
  const formalHits = (s.match(
    /\b(usted|ustedes|su|sus|le|les|por favor|disculpe|verifique|revise|firme|envíe|puede|tiene)\b/gu,
  ) || []).length;
  const informalHits = (s.match(
    /\b(tú|tu|tus|te|ti|contigo|verifica|revisa|firma|envía|puedes|tienes|eres|estás)\b/gu,
  ) || []).length;
  const femHits = (s.match(/\b[\p{L}]+(?:a|as)\b/gu) || []).length;
  const mascHits = (s.match(/\b[\p{L}]+(?:o|os)\b/gu) || []).length;

  let registerLabel = "Neutral / Implicit";
  if (formalHits > informalHits) registerLabel = "Formal (usted)";
  else if (informalHits > formalHits) registerLabel = "Informal (tú)";
  else if (formalHits > 0 && formalHits === informalHits) registerLabel = "Mixed (usted + tú)";

  return {
    registerLabel,
    formalHits,
    informalHits,
    femHits,
    mascHits,
  };
}

// ── Cross-Lingual Cosine Similarity & Fidelity Calibration ───────────────────

export function l2Normalize(vec) {
  const arr = Array.from(vec || [], (v) => (Number.isFinite(Number(v)) ? Number(v) : 0));
  let sumSq = 0;
  for (const v of arr) sumSq += v * v;
  const norm = Math.sqrt(sumSq);
  if (!norm) return arr.map(() => 0);
  return arr.map((v) => v / norm);
}

export function cosineSimilarity(vecA, vecB) {
  const a = Array.isArray(vecA) ? vecA : [];
  const b = Array.isArray(vecB) ? vecB : [];
  const len = Math.min(a.length, b.length);
  if (!len) return 0;
  let dot = 0;
  let normA = 0;
  let normB = 0;
  for (let i = 0; i < len; i++) {
    const va = Number.isFinite(Number(a[i])) ? Number(a[i]) : 0;
    const vb = Number.isFinite(Number(b[i])) ? Number(b[i]) : 0;
    dot += va * vb;
    normA += va * va;
    normB += vb * vb;
  }
  const denom = Math.sqrt(normA) * Math.sqrt(normB);
  if (!denom) return 0;
  return Math.max(-1, Math.min(1, dot / denom));
}

export function classifyFidelityScore(cosine) {
  const c = Number(cosine);
  if (!Number.isFinite(c)) {
    return { tier: "bad", verdict: "Review", label: "Review · Invalid score" };
  }
  if (c >= 0.8) {
    return { tier: "good", verdict: "Pass", label: "Pass · High fidelity" };
  }
  if (c >= 0.65) {
    return { tier: "warn", verdict: "Review", label: "Review · Moderate drift" };
  }
  return { tier: "bad", verdict: "Review", label: "Review · Semantic drift" };
}

// ── Lossless Sanitized SRT Parser & Formatter ─────────────────────────────────

const SRT_TIME_RE = /^(\d{2}:\d{2}:\d{2}[,.]\d{3})\s*-->\s*(\d{2}:\d{2}:\d{2}[,.]\d{3})(.*)$/;

export function parseSrt(rawText) {
  const normalized = String(rawText ?? "").replace(/^\uFEFF/, "").replace(/\r\n?/g, "\n").trim();
  if (!normalized) throw new Error("SRT input is empty.");

  const blocks = normalized.split(/\n{2,}/);
  const cues = [];

  for (const block of blocks) {
    const lines = block
      .split("\n")
      .map((l) => l.trimEnd())
      .filter((l) => l.length > 0);
    if (lines.length < 2) continue;

    let timeLineIdx = -1;
    for (let k = 0; k < Math.min(2, lines.length); k++) {
      if (SRT_TIME_RE.test(lines[k].trim())) {
        timeLineIdx = k;
        break;
      }
    }
    if (timeLineIdx < 0) continue;

    const index = timeLineIdx === 1 ? lines[0].trim() : String(cues.length + 1);
    const timeMatch = lines[timeLineIdx].trim().match(SRT_TIME_RE);
    const start = timeMatch[1];
    const end = timeMatch[2];
    const trailingSettings = timeMatch[3] || "";
    const timingLine = `${start} --> ${end}${trailingSettings}`;
    const textLines = lines.slice(timeLineIdx + 1).map((l) => l.trim()).filter(Boolean);
    const sourceText = textLines.join(" ");
    if (!sourceText) continue;

    cues.push({
      index,
      start,
      end,
      timingLine,
      sourceLines: textLines,
      sourceText,
    });
  }

  if (cues.length === 0) {
    throw new Error(
      "No valid SRT cues found (expected index + HH:MM:SS,mmm --> HH:MM:SS,mmm timing line).",
    );
  }
  return cues;
}

/**
 * Sanitize SRT cue body: neutralize arrow-like `-->` / `--->` (`/-{2,}>/g`) and collapse blank lines
 * so cue output can never forge SubRip headers or split cues.
 */
export function sanitizeSrtText(text) {
  const lines = String(text ?? "")
    .replace(/\r\n?/g, "\n")
    .split("\n")
    .map((line) => line.replace(/-{2,}>/g, "->").trim())
    .filter((line) => line.length > 0);
  return lines.join(" ").trim();
}

export function formatSrt(cues, { bilingual = false } = {}) {
  if (!Array.isArray(cues) || cues.length === 0) return "";
  return (
    cues
      .map((cue, idx) => {
        const num = String(cue.index || idx + 1)
          .replace(/[\r\n]+/g, " ")
          .replace(/-{2,}>/g, "->")
          .trim();
        const timing = cue.timingLine || `${cue.start} --> ${cue.end}`;
        const esBody = sanitizeSrtText(cue.translation || "");
        const srcBody = sanitizeSrtText(cue.sourceText || "");
        const body = bilingual ? [esBody, srcBody].filter(Boolean).join("\n") : esBody;
        return `${num}\n${timing}\n${body}`;
      })
      .join("\n\n") + "\n"
  );
}

// ── Ragged-Safe RFC 4180 CSV Parser & OWASP Formula-Safe Exporters ────────────

export function parseCsv(rawText) {
  const text = String(rawText ?? "").replace(/^\uFEFF/, "").replace(/\r\n?/g, "\n").trim();
  if (!text) throw new Error("CSV input is empty.");

  const firstLine = text.split("\n")[0] || "";
  const delimiter = firstLine.includes("\t") && !firstLine.includes(",") ? "\t" : ",";

  const rowsRaw = [];
  let row = [];
  let cell = "";
  let inQuotes = false;

  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (inQuotes) {
      if (ch === '"') {
        if (text[i + 1] === '"') {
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
    } else if (ch === delimiter) {
      row.push(cell);
      cell = "";
    } else if (ch === "\n") {
      row.push(cell);
      rowsRaw.push(row);
      row = [];
      cell = "";
    } else {
      cell += ch;
    }
  }
  row.push(cell);
  rowsRaw.push(row);

  const nonEmpty = rowsRaw.filter((r) => r.some((c) => c.trim().length > 0));
  if (nonEmpty.length < 2) {
    throw new Error("CSV needs a header row and at least 1 data row.");
  }

  const headers = nonEmpty[0].map((h, idx) => h.trim() || `col_${idx + 1}`);
  const rows = nonEmpty.slice(1).map((r) => {
    const obj = {};
    for (let i = 0; i < headers.length; i++) {
      obj[headers[i]] = (r[i] ?? "").trim();
    }
    return obj;
  });

  // Auto-select English source column by name first, then highest multi-word English prose density.
  let defaultTextCol =
    headers.find((h) =>
      /^(english|en|en_us|en_text|source|src|text|copy|title|body|summary|description|message|note|label)$/i
        .test(h)
    ) ||
    headers.find((h) => /english|en_|source|text|copy|title|body|desc|note|msg/i.test(h)) ||
    "";

  if (!defaultTextCol) {
    let bestScore = -1;
    for (const h of headers) {
      let score = 0;
      for (const r of rows) {
        const val = r[h] || "";
        const wordCount = val.trim() ? val.trim().split(/\s+/).length : 0;
        const alphaCount = (val.match(/[A-Za-z]/g) || []).length;
        score += wordCount * 3 + alphaCount;
      }
      if (score > bestScore) {
        bestScore = score;
        defaultTextCol = h;
      }
    }
  }
  if (!defaultTextCol) {
    defaultTextCol = headers.length > 1 ? headers[1] : headers[0];
  }

  return { headers, rows, delimiter, defaultTextCol };
}

/**
 * OWASP formula-injection-safe RFC 4180 CSV cell encoding.
 * Neutralizes cells matching `/^[ \t\r\n]*[=+\-@\t\r]/` with a leading single quote (`'`),
 * then RFC 4180 quotes cells containing commas, quotes, CR, or LF.
 */
export function escapeCsvCell(value) {
  let s = String(value ?? "");
  if (/^[ \t\r\n]*[=+\-@\t\r]/.test(s)) {
    s = `'${s}`;
  }
  if (/[",\r\n]/.test(s)) {
    return `"${s.replace(/"/g, '""')}"`;
  }
  return s;
}

/**
 * Format translated SRT, TXT, or CSV rows into formula-safe RFC 4180 CSV.
 * Always emits an explicit header line even when `items` is empty (0 rows).
 */
export function formatBatchCsv(mode, items, headers = []) {
  const safeItems = Array.isArray(items) ? items : [];
  if (mode === "srt") {
    const cols = [
      "cue_index",
      "timing",
      "en_source",
      "es_translation",
      "in_tokens",
      "out_tokens",
      "ms",
    ];
    const lines = [cols.map(escapeCsvCell).join(",")];
    for (const it of safeItems) {
      lines.push(
        [
          it.index,
          it.timingLine,
          it.sourceText,
          it.translation,
          it.inTokens ?? "",
          it.outTokens ?? "",
          it.ms ?? "",
        ]
          .map(escapeCsvCell)
          .join(","),
      );
    }
    return lines.join("\r\n") + "\r\n";
  }

  if (mode === "txt") {
    const cols = ["sentence_index", "en_source", "es_translation", "in_tokens", "out_tokens", "ms"];
    const lines = [cols.map(escapeCsvCell).join(",")];
    for (const it of safeItems) {
      lines.push(
        [
          it.index,
          it.sourceText,
          it.translation,
          it.inTokens ?? "",
          it.outTokens ?? "",
          it.ms ?? "",
        ]
          .map(escapeCsvCell)
          .join(","),
      );
    }
    return lines.join("\r\n") + "\r\n";
  }

  const baseHeaders = Array.isArray(headers) && headers.length ? headers : ["en_source"];
  const outHeaders = [...baseHeaders, "es_translation", "in_tokens", "out_tokens", "ms"];
  const lines = [outHeaders.map(escapeCsvCell).join(",")];
  for (const it of safeItems) {
    const vals = baseHeaders.map((h) => it.row?.[h] ?? "");
    vals.push(it.translation ?? "", it.inTokens ?? "", it.outTokens ?? "", it.ms ?? "");
    lines.push(vals.map(escapeCsvCell).join(","));
  }
  return lines.join("\r\n") + "\r\n";
}

export function formatI18nBundle(mode, items, selectedCol = "en_source") {
  const en = {};
  const es = {};
  for (let i = 0; i < (Array.isArray(items) ? items.length : 0); i++) {
    const it = items[i];
    const key = mode === "csv"
      ? (it.row?.key || it.row?.id || it.row?.string_id || `row_${i + 1}`)
      : mode === "srt"
      ? `cue_${it.index || i + 1}`
      : `line_${it.index || i + 1}`;
    en[key] = it.sourceText ?? "";
    es[key] = it.translation ?? "";
  }
  return (
    JSON.stringify(
      {
        upstreamModel: UPSTREAM_REPO,
        onnxRepo: MODEL_REPO,
        license: LICENSE_NAME,
        sourceColumn: mode === "csv" ? selectedCol : mode,
        en,
        es,
      },
      null,
      2,
    ) + "\n"
  );
}

export function formatTranslationJson({ route, mode, items, stats, numBeams, maxNewTokens }) {
  return (
    JSON.stringify(
      {
        upstreamModel: UPSTREAM_REPO,
        onnxRepo: MODEL_REPO,
        license: LICENSE_NAME,
        task: PIPELINE_TASK,
        backend: "wasm",
        dtype: WASM_DTYPE,
        route,
        mode,
        numBeams,
        maxNewTokens,
        stats,
        items,
      },
      null,
      2,
    ) + "\n"
  );
}

export function formatFidelityCsv(rows) {
  const cols = [
    "label",
    "cosine_fidelity",
    "verdict",
    "stage1_ms",
    "stage2_ms",
    "english_source",
    "spanish_translation",
  ];
  const lines = [cols.map(escapeCsvCell).join(",")];
  for (const r of Array.isArray(rows) ? rows : []) {
    lines.push(
      [
        r.label,
        r.cosineFidelity,
        r.verdict,
        r.stage1Ms,
        r.stage2Ms,
        r.englishSource,
        r.spanishTranslation,
      ]
        .map(escapeCsvCell)
        .join(","),
    );
  }
  return lines.join("\r\n") + "\r\n";
}

// ── Curated Presets Across All 5 Routes ───────────────────────────────────────

export const OVERVIEW_PRESETS = [
  {
    id: "tech-release-note",
    title: "Technical Release Note",
    sub: "Local WASM · version & metrics",
    text:
      "Release 3.7.5 moves all neural translation into a dedicated WebAssembly worker. Weights are quantized to 8-bit integers (113.11 MB) and cached locally on your device with zero server round-trips.",
  },
  {
    id: "ecommerce-checkout",
    title: "E-Commerce Checkout",
    sub: "UI microcopy · shipping & returns",
    text:
      "Your order ships within 24 hours. Enter your promotional code before completing payment, and download your VAT invoice anytime from your account settings.",
  },
  {
    id: "legal-privacy",
    title: "Legal Privacy Clause",
    sub: "GDPR · data retention notice",
    text:
      "Under Article 17, you have the right to request permanent deletion of your personal data. All document processing occurs strictly on your local device without third-party cloud transfer.",
  },
  {
    id: "medical-leaflet",
    title: "Medical Patient Leaflet",
    sub: "Dosage & safety warning",
    text:
      "Take one 500 mg tablet every eight hours with food. Do not exceed three doses in 24 hours, and consult a physician immediately if dizziness or fever persists.",
  },
  {
    id: "conversational-dialogue",
    title: "Conversational Dialogue",
    sub: "Everyday greeting & question",
    text:
      "Hi Elena! Did you catch the early train to Madrid this morning? Let me know when you arrive at the station so we can grab coffee near the plaza.",
  },
];

export const BASICS_BEAM_PRESETS = [
  {
    id: "beam-idiom-clause",
    title: "Subjunctive & Clause Order",
    sub: "Modal + subjunctive trigger",
    text:
      "Before you publish the report, make sure every financial figure has been verified by the audit team.",
  },
  {
    id: "beam-tech-compact",
    title: "Technical Compression",
    sub: "Compound noun modifiers",
    text:
      "Browser-based offline translation models eliminate network latency while preserving strict enterprise privacy.",
  },
  {
    id: "beam-customer-reply",
    title: "Polite Support Escalation",
    sub: "Apology + action step",
    text:
      "We apologize for the billing delay and have issued a full refund to your original payment method.",
  },
  {
    id: "beam-conditional",
    title: "Counterfactual Conditional",
    sub: "Would have + past participle",
    text: "If the sensor had alerted the operator sooner, the factory line would not have stopped.",
  },
];

export const BASICS_REGISTER_PRESETS = [
  {
    id: "usted-vs-tu",
    label: "Formal usted vs Informal tú",
    note:
      "English 'you' hides formality. Adding 'Dear Dr. Morales,' vs 'Hey Marco,' steers Spanish between formal usted (verifique/su) and informal tú (verifica/tu).",
    labelA: "Formal Context (usted)",
    labelB: "Informal Context (tú)",
    textA: "Dear Dr. Morales, please verify your password before you submit your medical report.",
    textB: "Hey Marco, please verify your password before you submit your school report.",
  },
  {
    id: "gender-doctor-nurse",
    label: "Gender Agreement (Profesión)",
    note:
      "English nouns like 'doctor', 'engineer', and 'tired' are gender-neutral. Context pronouns ('she' vs 'he') steer Spanish articles and adjective endings (-a vs -o).",
    labelA: "Feminine Context (ella / -a)",
    labelB: "Masculine Context (él / -o)",
    textA: "She is a brilliant software engineer and she was very tired after the long flight.",
    textB: "He is a brilliant software engineer and he was very tired after the long flight.",
  },
  {
    id: "plural-agreement",
    label: "Plural Subject Agreement",
    note:
      "Compare how singular vs plural subjects propagate grammatical agreement across Spanish determiners, nouns, and adjectives.",
    labelA: "Singular (el / nuevo)",
    labelB: "Plural (los / nuevos)",
    textA: "The new Spanish user guide is ready and clear for every customer.",
    textB: "The new Spanish user guides are ready and clear for every customer.",
  },
  {
    id: "imperative-politeness",
    label: "Polite Request vs Direct Command",
    note:
      "Compare how modal politeness vs direct imperative phrasing alters Spanish verb mood and pronoun placement.",
    labelA: "Polite Institutional Request",
    labelB: "Casual Peer Command",
    textA: "Could you please send me the signed contract when you have a moment?",
    textB: "Send me that signed contract right now when you see this!",
  },
];

export const PRACTICAL_SRT_SAMPLE = `1
00:00:01,000 --> 00:00:04,200
Welcome to the offline browser translation studio.

2
00:00:04,500 --> 00:00:08,100
Every subtitle cue is translated locally in WebAssembly.

3
00:00:08,400 --> 00:00:12,000
Timestamps and cue numbers remain verbatim.

4
00:00:12,300 --> 00:00:15,800
Export sanitized .SRT tracks or bilingual captions offline.

5
00:00:16,100 --> 00:00:19,500
No dialogue ever leaves your computer.`;

export const PRACTICAL_CSV_SAMPLE = `key,surface,english_copy,max_chars
nav.save,button,"Save changes",24
auth.signin,cta,"Sign in to your workspace",32
billing.cancel,notice,"Cancel your subscription anytime without fees.",56
privacy.local,badge,"Processed 100% locally in your browser.",48
status.offline,banner,"Offline model cached and ready.",40`;

export const PRACTICAL_TXT_SAMPLE =
  `Dr. Elena Vance deployed the quantized MarianMT model inside a Web Worker. Each sentence is segmented safely before translation so long documents never exceed the 512-token limit. Can enterprise teams localize release notes completely offline? Yes, the 113.11 MB model stays cached in the browser.`;

export const WILD_STRESS_PROBES = [
  {
    id: "spanglish-codeswitch",
    title: "EN/ES Spanglish Code-Switching",
    sub: "Mixed English + Spanish tokens",
    note:
      "Tests how a bilingual EN→ES MarianMT encoder handles English prose already peppered with Spanish nouns and loanwords.",
    labelA: "Clean English Baseline",
    labelB: "EN/ES Code-Switched Input",
    budget: 80,
    textA: "Please deploy the update before lunch, because the client wants the receipt today.",
    textB: "Please haz deploy del update antes del lunch, porque el client quiere el recibo hoy.",
  },
  {
    id: "phrasal-verbs-idioms",
    title: "Idiomatic Phrasal Verbs",
    sub: "Non-literal figurative idioms",
    note:
      "Probes whether OPUS-MT EN→ES translates figurative phrasal verbs ('call off', 'break a leg', 'hit the ground running') idiomatically or word-for-word.",
    labelA: "Literal Phrasing",
    labelB: "Idiomatic Phrasal Verbs",
    budget: 90,
    textA:
      "Let us cancel the meeting today and start working effectively from the first hour tomorrow.",
    textB: "Let us call off the meeting today and hit the ground running first thing tomorrow.",
  },
  {
    id: "us-latam-castilian",
    title: "US vs LatAm/Castilian Lexical Cues",
    sub: "Regional vocabulary steering",
    note:
      "Spanish spans Latin America and Spain (computadora vs ordenador, boleto vs billete, celular vs móvil). See which register MarianMT favors.",
    labelA: "Neutral US Tech/Travel",
    labelB: "UK / European Cues",
    budget: 85,
    textA: "Buy your train ticket on your cell phone and open the file on your computer.",
    textB:
      "Purchase your railway ticket on your mobile phone and open the folder on your personal computer.",
  },
  {
    id: "ambiguous-pronouns",
    title: "Ambiguous Pronouns & Gender",
    sub: "Neutral 'they' & 'friend'",
    note:
      "Singular 'they' and ungendered English nouns force the Spanish decoder to pick a default masculine or plural inflection.",
    labelA: "Explicit Pronouns (she / her)",
    labelB: "Singular Neutral 'they'",
    budget: 85,
    textA: "A new engineer joined our team today, and she already fixed the broken build.",
    textB: "A new engineer joined our team today, and they already fixed the broken build.",
  },
  {
    id: "technical-acronyms",
    title: "Technical Acronyms & Units",
    sub: "API, OAuth2, JSON, 113.11 MB",
    note:
      "Verifies whether uppercase acronyms, URLs/flags, and decimal units survive translation without corrupting numbers.",
    labelA: "Plain Prose",
    labelB: "Acronyms, Flags & Decimals",
    budget: 110,
    textA: "The browser loads the compressed model and runs translation locally in memory.",
    textB:
      "The WASM worker loads Xenova/opus-mt-en-es (113.11 MB q8) via HTTP/2 and outputs JSON with 0 NaN.",
  },
  {
    id: "ui-expansion-budget",
    title: "UI Button Text Expansion %",
    sub: "Compact button overflow check",
    note:
      "Spanish UI labels typically expand 15–35% over English. Measure live character growth against a strict 28-char button budget!",
    labelA: "Short CTA Label",
    labelB: "Compound Action CTA",
    budget: 28,
    textA: "Save changes",
    textB: "Save changes & discard draft",
  },
];

export const MULTI_MODEL_PRESETS = [
  {
    id: "mm-tech",
    label: "Technical Release Note",
    note:
      "Clear technical prose typically yields high EN↔ES MiniLM cosine fidelity (>= 0.80 Pass).",
    text:
      "All model weights stay cached locally in your browser so private documents never leave your device.",
  },
  {
    id: "mm-checkout",
    label: "SaaS Checkout Policy",
    note:
      "Billing terms and cancellation commitments are tested for semantic preservation across EN→ES.",
    text:
      "Your annual subscription renews automatically on Friday, and you can cancel anytime without fees.",
  },
  {
    id: "mm-medical",
    label: "Medical Dosage Safety",
    note: "Safety-critical numbers and instructions must preserve exact meaning in Spanish.",
    text: "Take one tablet every eight hours with food and do not exceed three doses per day.",
  },
  {
    id: "mm-idiom",
    label: "Idiomatic Trap Probe",
    note:
      "Literal translations of English idioms often drop in cross-lingual MiniLM cosine fidelity (< 0.80 Review).",
    text: "Break a leg tonight before you go on stage, and keep your chin up!",
  },
  {
    id: "mm-legal",
    label: "GDPR Deletion Right",
    note: "Structured legal rights in plain English vs Spanish output.",
    text:
      "Under Article 17, you may export or permanently delete your local workspace cache at any time.",
  },
];
