// Pure, zero-DOM core logic for Helsinki-NLP/opus-mt-en-zh (Xenova/opus-mt-en-zh, Apache-2.0):
//   - Canonical model metadata (encoder 52.90 MB + decoder_merged 60.21 MB = 113.11 MB q8 WASM)
//   - English sentence segmentation respecting abbreviations & decimal numbers under 512 tokens
//   - SentencePiece subword classification & word-to-token fertility calculation
//   - Chinese (Simplified Hanzi) character, punctuation density & compaction ratio analytics
//   - Deterministic Chinese character-level LCS diff & English word-level LCS diff
//   - Lossless sanitized .SRT subtitle parser & formatter (empty-array safe, --> neutralized)
//   - Ragged-safe RFC 4180 CSV parser (English column auto-detection) & OWASP formula-safe CSV
//   - Stage 2 Round-Trip EN->ZH->EN Drift & Key-Term Preservation Auditor (with opus-mt-zh-en)
//   - Curated presets across all 5 routes

export const UPSTREAM_REPO = "Helsinki-NLP/opus-mt-en-zh";
export const MODEL_REPO = "Xenova/opus-mt-en-zh";
export const LICENSE_NAME = "Apache-2.0";
export const LICENSE_URL = "https://www.apache.org/licenses/LICENSE-2.0";
export const MODEL_TASK = "translation";
export const MODEL_DTYPE = "q8";
export const MODEL_RUNTIME = "transformers.js";
export const ENCODER_FILE = "onnx/encoder_model_quantized.onnx";
export const DECODER_FILE = "onnx/decoder_model_merged_quantized.onnx";
export const ENCODER_BYTES = 52899742; // 52.90 MB
export const DECODER_BYTES = 60212804; // 60.21 MB
export const MODEL_TOTAL_BYTES = ENCODER_BYTES + DECODER_BYTES; // 113,112,546 B = 113.11 MB
export const MODEL_SIZE_MB = 113.11;
export const MODEL_VOCAB_SIZE = 65001;
export const MODEL_MAX_LENGTH = 512;

export const STAGE2_UPSTREAM_REPO = "Helsinki-NLP/opus-mt-zh-en";
export const STAGE2_REPO = "Xenova/opus-mt-zh-en";
export const STAGE2_LICENSE = "CC-BY-4.0";
export const STAGE2_DTYPE = "q8";
export const STAGE2_SIZE_MB = 113.11;
export const COMBINED_MULTI_MB = 226.22;

export const INLINE_SCRIPT_TAGS = [
  { code: "default", tag: "", label: "Default (Simplified Hanzi)", tokenId: null },
  {
    code: "cmn_Hans",
    tag: ">>cmn_Hans<<",
    label: "Explicit >>cmn_Hans<< (Simplified)",
    tokenId: 5,
  },
  {
    code: "cmn_Hant",
    tag: ">>cmn_Hant<<",
    label: "Explicit >>cmn_Hant<< (Traditional)",
    tokenId: 21,
  },
];

const CJK_PUNCT_RE = /[，。？！；：、（）《》〈〉「」『』【】“”‘’—…·]/;

/**
 * Analyze English source text composition.
 */
export function analyzeEnglishText(rawText) {
  const text = String(rawText ?? "");
  const totalChars = [...text].length;
  const nonSpaceChars = [...text.replace(/\s+/g, "")].length;
  const words = text.trim() ? text.trim().split(/\s+/).filter(Boolean) : [];
  let latinCount = 0;
  let digitCount = 0;
  let punctCount = 0;

  for (const ch of text) {
    if (/[A-Za-z]/.test(ch)) latinCount++;
    else if (/[0-9]/.test(ch)) digitCount++;
    else if (/[^\s]/.test(ch)) punctCount++;
  }

  return {
    totalChars,
    nonSpaceChars,
    wordCount: words.length,
    latinCount,
    digitCount,
    punctCount,
  };
}

/**
 * Analyze Chinese (Hanzi) translation output: Han characters, CJK vs ASCII punctuation density,
 * Latin loanwords/acronyms preserved, and digits.
 */
export function analyzeChineseOutput(rawText) {
  const text = String(rawText ?? "");
  let hanCount = 0;
  let cjkPunctCount = 0;
  let asciiPunctCount = 0;
  let latinCount = 0;
  let digitCount = 0;

  for (const ch of text) {
    if (/\p{Script=Han}/u.test(ch)) {
      hanCount++;
    } else if (CJK_PUNCT_RE.test(ch)) {
      cjkPunctCount++;
    } else if (/[A-Za-z]/.test(ch)) {
      latinCount++;
    } else if (/[0-9０-９]/.test(ch)) {
      digitCount++;
    } else if (/[^\s]/.test(ch)) {
      asciiPunctCount++;
    }
  }

  const totalChars = [...text].length;
  const nonSpaceChars = [...text.replace(/\s+/g, "")].length;
  const totalPunct = cjkPunctCount + asciiPunctCount;
  const hanziDensityPct = nonSpaceChars > 0 ? Math.round((hanCount / nonSpaceChars) * 100) : 0;
  const cjkPunctPct = totalPunct > 0 ? Math.round((cjkPunctCount / totalPunct) * 100) : 0;

  let scriptHint = "No output";
  if (hanCount > 0) {
    scriptHint = latinCount > 0 ? "Hanzi + Latin/Acronyms" : "Simplified Hanzi";
  } else if (nonSpaceChars > 0) {
    scriptHint = "Non-Hanzi output";
  }

  return {
    totalChars,
    nonSpaceChars,
    hanCount,
    cjkPunctCount,
    asciiPunctCount,
    totalPunct,
    latinCount,
    digitCount,
    hanziDensityPct,
    cjkPunctPct,
    scriptHint,
  };
}

/**
 * Classify an English MarianTokenizer SentencePiece token piece.
 */
export function classifyPieceClass(piece) {
  const raw = String(piece ?? "");
  if (raw === "</s>" || raw === "<s>" || raw === "<pad>" || raw === "<unk>") {
    return "special";
  }
  if (/^>>.+<<$/.test(raw)) {
    return "langtag";
  }
  if (raw.startsWith("▁")) {
    const rest = raw.slice(1);
    if (!rest) return "punct";
    if (/^[0-9]+$/.test(rest)) return "digit";
    if (/^[^\w]+$/.test(rest)) return "punct";
    return "start";
  }
  if (/^[0-9]+$/.test(raw)) return "digit";
  if (/^[^\w]+$/.test(raw)) return "punct";
  return "subword";
}

/**
 * Compute SentencePiece subword fertility (tokens per English word) and piece class breakdown.
 */
export function computeSubwordFertility(sourceText, tokens = []) {
  const analysis = analyzeEnglishText(sourceText);
  const all = Array.isArray(tokens) ? tokens : [];
  const counts = {
    start: 0,
    subword: 0,
    digit: 0,
    punct: 0,
    langtag: 0,
    special: 0,
  };

  for (const tok of all) {
    const cls = classifyPieceClass(tok?.piece);
    counts[cls] = (counts[cls] || 0) + 1;
  }

  const contentCount = all.filter((t) => {
    const cls = classifyPieceClass(t?.piece);
    return cls !== "special" && cls !== "langtag";
  }).length;
  const wordCount = analysis.wordCount;
  const fertility = wordCount > 0 ? Math.round((contentCount / wordCount) * 100) / 100 : 0;
  const wordsPerToken = contentCount > 0 ? Math.round((wordCount / contentCount) * 100) / 100 : 0;

  return {
    wordCount,
    charCount: analysis.nonSpaceChars,
    tokenCount: contentCount,
    totalIds: all.length,
    fertility,
    wordsPerToken,
    counts,
    analysis,
  };
}

const ENGLISH_ABBREVIATIONS = new Set([
  "dr",
  "mr",
  "mrs",
  "ms",
  "prof",
  "sr",
  "jr",
  "st",
  "vs",
  "v",
  "e.g",
  "i.e",
  "etc",
  "fig",
  "no",
  "vol",
  "inc",
  "ltd",
  "u.s",
  "u.k",
  "approx",
]);

/**
 * Segment English prose into MarianMT-safe sentence chunks under the 512-token window.
 * Respects abbreviations (Dr., e.g., i.e.), decimal numbers (113.11), quotes, and paragraph breaks.
 */
export function splitEnglishSentences(rawText, { maxChars = 280 } = {}) {
  const normalized = String(rawText ?? "").replace(/\r\n?/g, "\n").trim();
  if (!normalized) return [];
  const cap = Math.max(60, Math.floor(Number(maxChars) || 280));

  const paragraphs = normalized
    .split(/\n+/)
    .map((p) => p.trim())
    .filter(Boolean);

  const rawSentences = [];
  for (const para of paragraphs) {
    let start = 0;
    let depth = 0;
    for (let i = 0; i < para.length; i++) {
      const ch = para[i];
      if (ch === "(" || ch === "[") {
        depth++;
        continue;
      }
      if (ch === ")" || ch === "]") {
        depth = Math.max(0, depth - 1);
        continue;
      }
      if (ch !== "." && ch !== "!" && ch !== "?") continue;
      if (depth > 0) continue;

      let end = i + 1;
      while (end < para.length && /["'”’)\]]/.test(para[end])) {
        if (para[end] === ")" || para[end] === "]") depth = Math.max(0, depth - 1);
        end += 1;
      }

      if (end < para.length && !/\s/.test(para[end])) continue;

      if (ch === ".") {
        const before = para.slice(start, i);
        const tokenMatch = before.match(/([A-Za-z0-9.]+)$/);
        const prevToken = tokenMatch ? tokenMatch[1] : "";
        const lower = prevToken.toLowerCase();
        if (ENGLISH_ABBREVIATIONS.has(lower) || /^[A-Za-z]$/.test(prevToken)) {
          continue;
        }
      }

      const chunk = para.slice(start, end).trim();
      if (chunk) rawSentences.push(chunk);
      start = end;
      while (start < para.length && /\s/.test(para[start])) start += 1;
      i = start - 1;
    }

    const tail = para.slice(start).trim();
    if (tail) rawSentences.push(tail);
  }

  const out = [];
  for (const sent of rawSentences) {
    if (sent.length <= cap) {
      out.push(sent);
      continue;
    }
    const clauses = sent
      .split(/(?<=[,;:])\s+/)
      .map((s) => s.trim())
      .filter(Boolean);
    let buf = "";
    for (const clause of clauses) {
      if (clause.length > cap) {
        if (buf) {
          out.push(buf.trim());
          buf = "";
        }
        const words = clause.split(/\s+/);
        let wBuf = "";
        for (const w of words) {
          if (wBuf && wBuf.length + 1 + w.length > cap) {
            out.push(wBuf);
            wBuf = w;
          } else {
            wBuf = wBuf ? `${wBuf} ${w}` : w;
          }
        }
        if (wBuf) out.push(wBuf);
        continue;
      }
      if (buf && buf.length + 1 + clause.length > cap) {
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

/**
 * Compute live EN->ZH translation metrics: throughput, Chinese compaction ratio, Hanzi density.
 */
export function computeTranslationMetrics({
  source,
  translation,
  inTokens = 0,
  outTokens = 0,
  ms = 0,
}) {
  const enInfo = analyzeEnglishText(source);
  const zhInfo = analyzeChineseOutput(translation);
  const srcChars = enInfo.nonSpaceChars;
  const tgtChars = zhInfo.nonSpaceChars;
  const safeMs = Math.max(0.1, Number(ms) || 0);
  const tokensPerSec = outTokens > 0 ? Math.round((outTokens / (safeMs / 1000)) * 10) / 10 : 0;
  const wordsPerSec = enInfo.wordCount > 0
    ? Math.round((enInfo.wordCount / (safeMs / 1000)) * 10) / 10
    : 0;
  const tokenRatio = inTokens > 0 ? Math.round((outTokens / inTokens) * 100) / 100 : 0;
  const charCompactionRatio = srcChars > 0 ? Math.round((tgtChars / srcChars) * 100) / 100 : 0;
  const compactionPct = srcChars > 0
    ? Math.round(((srcChars - tgtChars) / srcChars) * 1000) / 10
    : 0;

  return {
    srcChars,
    srcWords: enInfo.wordCount,
    tgtChars,
    hanCount: zhInfo.hanCount,
    cjkPunctCount: zhInfo.cjkPunctCount,
    asciiPunctCount: zhInfo.asciiPunctCount,
    hanziDensityPct: zhInfo.hanziDensityPct,
    cjkPunctPct: zhInfo.cjkPunctPct,
    inTokens,
    outTokens,
    tokenRatio,
    charCompactionRatio,
    compactionPct,
    tokensPerSec,
    wordsPerSec,
    ms: Math.round(Number(ms) || 0),
  };
}

/**
 * Deterministic character-level LCS diff for Chinese strings.
 * Returns { aChars, bChars, identical, overlapRatio }.
 */
export function computeCharDiff(zhA, zhB) {
  const a = [...String(zhA ?? "").trim()];
  const b = [...String(zhB ?? "").trim()];
  const n = a.length;
  const m = b.length;

  if (n === 0 && m === 0) {
    return { aChars: [], bChars: [], identical: true, overlapRatio: 1 };
  }

  const dp = Array.from({ length: n + 1 }, () => new Uint16Array(m + 1));
  for (let i = n - 1; i >= 0; i--) {
    for (let j = m - 1; j >= 0; j--) {
      if (a[i] === b[j]) dp[i][j] = dp[i + 1][j + 1] + 1;
      else dp[i][j] = dp[i + 1][j] >= dp[i][j + 1] ? dp[i + 1][j] : dp[i][j + 1];
    }
  }

  const aSame = new Uint8Array(n);
  const bSame = new Uint8Array(m);
  let i = 0;
  let j = 0;
  let matched = 0;
  while (i < n && j < m) {
    if (a[i] === b[j] && dp[i][j] === dp[i + 1][j + 1] + 1) {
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

  return {
    aChars: a.map((ch, idx) => ({ text: ch, kind: aSame[idx] ? "same" : "changed" })),
    bChars: b.map((ch, idx) => ({ text: ch, kind: bSame[idx] ? "same" : "changed" })),
    identical: a.join("") === b.join(""),
    overlapRatio: Math.round((matched / Math.max(1, n, m)) * 1000) / 1000,
  };
}

/**
 * Deterministic word-level LCS diff between two English strings (used for Round-Trip audit).
 */
export function computeWordDiff(textA, textB) {
  const tokenize = (s) =>
    String(s ?? "")
      .trim()
      .split(/\s+/)
      .filter(Boolean);
  const norm = (w) => w.toLowerCase().replace(/^[^\w]+|[^\w]+$/g, "");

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
  const overlapRatio = Math.round((matched / Math.max(1, n, m)) * 1000) / 1000;

  return { aTokens, bTokens, identical, overlapRatio };
}

// ── SRT Subtitle Parser & Lossless Sanitized Formatter ───────────────────────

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
    const textLines = lines.slice(timeLineIdx + 1);
    const sourceText = textLines.join(" ").trim();
    if (!sourceText) continue;

    cues.push({
      index,
      start,
      end,
      trailingSettings,
      timingLine: `${start} --> ${end}${trailingSettings}`,
      sourceText,
    });
  }

  if (cues.length === 0) {
    throw new Error("No valid SRT cues found (expected index + HH:MM:SS,mmm --> HH:MM:SS,mmm).");
  }
  return cues;
}

function sanitizeSrtBody(raw) {
  return String(raw ?? "")
    .replace(/\r\n?/g, "\n")
    .replace(/-{2,}>/g, "→")
    .split("\n")
    .map((line) => line.trim())
    .filter(Boolean)
    .join("\n");
}

export function formatSrt(cues, { bilingual = false } = {}) {
  if (!Array.isArray(cues) || cues.length === 0) return "";
  return (
    cues
      .map((cue, idx) => {
        const index = cue.index ?? String(idx + 1);
        const timing = cue.timingLine || `${cue.start} --> ${cue.end}${cue.trailingSettings || ""}`;
        const zhBody = sanitizeSrtBody(cue.translation ?? "");
        const srcBody = sanitizeSrtBody(cue.sourceText ?? "");
        const body = bilingual ? [zhBody, srcBody].filter(Boolean).join("\n") : zhBody || srcBody;
        return `${index}\n${timing}\n${body}`;
      })
      .join("\n\n") + "\n"
  );
}

// ── Ragged-Safe RFC 4180 CSV Parser & OWASP Formula-Safe Exporters ───────────

function parseDelimitedRecords(text, delim) {
  const records = [];
  let row = [];
  let field = "";
  let inQuotes = false;

  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (inQuotes) {
      if (ch === '"') {
        if (text[i + 1] === '"') {
          field += '"';
          i++;
        } else {
          inQuotes = false;
        }
      } else {
        field += ch;
      }
    } else if (ch === '"') {
      inQuotes = true;
    } else if (ch === delim) {
      row.push(field);
      field = "";
    } else if (ch === "\n") {
      row.push(field);
      records.push(row);
      row = [];
      field = "";
    } else {
      field += ch;
    }
  }
  if (field.length > 0 || row.length > 0) {
    row.push(field);
    records.push(row);
  }
  return records.filter((r) => r.some((cell) => cell.trim() !== ""));
}

const ENGLISH_PROSE_HINT_RE = /[A-Za-z]{2,}\s+[A-Za-z]{2,}/;

export function parseCsv(rawText) {
  const normalized = String(rawText ?? "").replace(/^\uFEFF/, "").replace(/\r\n?/g, "\n").trim();
  if (!normalized) throw new Error("CSV input is empty.");

  const firstLine = normalized.split("\n")[0] || "";
  const delim = firstLine.includes("\t") && !firstLine.includes(",") ? "\t" : ",";
  const records = parseDelimitedRecords(normalized, delim);
  if (records.length < 2) {
    throw new Error("CSV requires a header row and at least one data row.");
  }

  // Support ragged rows gracefully by expanding headers up to the widest row if needed.
  const maxCols = Math.max(...records.map((r) => r.length));
  const rawHead = records[0];
  const headers = [];
  for (let i = 0; i < maxCols; i++) {
    const h = (rawHead[i] ?? "").trim();
    headers.push(h || `col_${i + 1}`);
  }

  const rows = records.slice(1).map((cols) => {
    const obj = {};
    for (let i = 0; i < headers.length; i++) {
      obj[headers[i]] = (cols[i] ?? "").trim();
    }
    return obj;
  });

  const preferredNames = [
    "en_text",
    "english_text",
    "english",
    "en",
    "source",
    "text",
    "title",
    "message",
    "description",
    "body",
    "subtitle",
    "name",
  ];
  const prefRank = (h) => {
    const idx = preferredNames.indexOf(h.toLowerCase());
    return idx >= 0 ? idx : preferredNames.length;
  };

  let defaultTextCol = "";
  let bestScore = -1;
  for (const h of headers) {
    const proseHits = rows.reduce(
      (acc, r) => acc + (ENGLISH_PROSE_HINT_RE.test(r[h] || "") ? 1 : 0),
      0,
    );
    const wordScore = rows.reduce((acc, r) => {
      const val = r[h] || "";
      const words = val.match(/[A-Za-z]{2,}/g) || [];
      return acc + Math.min(6, words.length);
    }, 0);
    const isIdLike = /^(?:sku|id|key|code|surface|category|price|max_chars)$/i.test(h);
    const score = proseHits * 100 + wordScore - (isIdLike ? 50 : 0);
    if (
      score > bestScore ||
      (score === bestScore && prefRank(h) < prefRank(defaultTextCol))
    ) {
      bestScore = score;
      defaultTextCol = h;
    }
  }
  if (!defaultTextCol) {
    defaultTextCol = headers.find((h) => preferredNames.includes(h.toLowerCase())) || headers[0];
  }

  return { headers, rows, defaultTextCol, delimiter: delim };
}

/**
 * Parse English .txt document into sequential translation segments via splitEnglishSentences.
 */
export function parseTxtDocument(rawText) {
  const normalized = String(rawText ?? "").replace(/^\uFEFF/, "").trim();
  if (!normalized) throw new Error("Document text input is empty.");
  const segments = splitEnglishSentences(normalized, { maxChars: 280 });
  if (segments.length === 0) throw new Error("No translatable English sentences found.");
  return segments.map((sourceText, idx) => ({
    index: String(idx + 1),
    sourceText,
    metaSummary: `${analyzeEnglishText(sourceText).wordCount} words`,
  }));
}

// OWASP formula-injection pattern matching leading whitespace + trigger characters (=, +, -, @, TAB, CR).
const FORMULA_INJECTION_RE = /^[ \t\r\n]*[=+\-@\t\r]/;

export function escapeCsvCell(value) {
  let s = value == null ? "" : String(value);
  if (FORMULA_INJECTION_RE.test(s)) {
    s = `'${s}`;
  }
  if (/[",\n\r]/.test(s)) {
    return `"${s.replace(/"/g, '""')}"`;
  }
  return s;
}

export function formatBatchCsv(mode, items, headers = []) {
  const safeItems = Array.isArray(items) ? items : [];
  if (mode === "srt") {
    const head = [
      "cue_index",
      "timestamp",
      "en_source",
      "zh_hans_translation",
      "in_tokens",
      "out_tokens",
      "ms",
    ];
    const lines = [head.map(escapeCsvCell).join(",")];
    for (const it of safeItems) {
      lines.push(
        [
          it.index ?? "",
          it.timingLine ?? "",
          it.sourceText ?? "",
          it.translation ?? "",
          it.inTokens ?? 0,
          it.outTokens ?? 0,
          it.ms != null ? Math.round(it.ms) : 0,
        ]
          .map(escapeCsvCell)
          .join(","),
      );
    }
    return lines.join("\r\n") + "\r\n";
  }

  if (mode === "txt") {
    const head = [
      "segment_index",
      "en_source",
      "zh_hans_translation",
      "in_tokens",
      "out_tokens",
      "ms",
    ];
    const lines = [head.map(escapeCsvCell).join(",")];
    for (const it of safeItems) {
      lines.push(
        [
          it.index ?? "",
          it.sourceText ?? "",
          it.translation ?? "",
          it.inTokens ?? 0,
          it.outTokens ?? 0,
          it.ms != null ? Math.round(it.ms) : 0,
        ]
          .map(escapeCsvCell)
          .join(","),
      );
    }
    return lines.join("\r\n") + "\r\n";
  }

  const cols = Array.isArray(headers) && headers.length > 0 ? headers : ["source"];
  const head = [...cols, "zh_hans_translation", "in_tokens", "out_tokens", "ms"];
  const lines = [head.map(escapeCsvCell).join(",")];
  for (const it of safeItems) {
    const rowVals = cols.map((h) => it.row?.[h] ?? "");
    lines.push(
      [
        ...rowVals,
        it.translation ?? "",
        it.inTokens ?? 0,
        it.outTokens ?? 0,
        it.ms != null ? Math.round(it.ms) : 0,
      ]
        .map(escapeCsvCell)
        .join(","),
    );
  }
  return lines.join("\r\n") + "\r\n";
}

/**
 * Format batch localization results as an i18n JSON bundle ({ en, "zh-Hans", _meta }).
 */
export function formatI18nJson({ route, mode, items, numBeams = 1 }) {
  const en = {};
  const zhHans = {};
  (Array.isArray(items) ? items : []).forEach((it, idx) => {
    const key = it.row?.key ||
      it.row?.string_id ||
      it.row?.id ||
      it.row?.sku ||
      `${mode}_${it.index ?? idx + 1}`;
    en[key] = it.sourceText ?? "";
    zhHans[key] = it.translation ?? "";
  });
  return (
    JSON.stringify(
      {
        _meta: {
          route,
          mode,
          upstreamModel: UPSTREAM_REPO,
          onnxRepo: MODEL_REPO,
          license: LICENSE_NAME,
          dtype: MODEL_DTYPE,
          device: "wasm",
          numBeams,
          exportedAt: new Date().toISOString(),
        },
        en,
        "zh-Hans": zhHans,
      },
      null,
      2,
    ) + "\n"
  );
}

export function formatTranslationJson({ route, mode, items, stats, numBeams, maxNewTokens }) {
  return JSON.stringify(
    {
      route,
      mode,
      upstreamModel: UPSTREAM_REPO,
      onnxRepo: MODEL_REPO,
      license: LICENSE_NAME,
      dtype: MODEL_DTYPE,
      device: "wasm",
      numBeams,
      maxNewTokens,
      stats,
      items,
      exportedAt: new Date().toISOString(),
    },
    null,
    2,
  );
}

export function formatTranslationTxt({ source, translation, segments = [], numBeams = 1, ms = 0 }) {
  const lines = [
    `OPUS-MT EN->ZH (${UPSTREAM_REPO} via ${MODEL_REPO}, ${LICENSE_NAME})`,
    `Beams: ${numBeams} | Latency: ${Math.round(ms)} ms`,
    "",
    "--- English Source ---",
    String(source ?? "").trim(),
    "",
    "--- Chinese (Simplified Hanzi) Translation ---",
    String(translation ?? "").trim(),
  ];
  if (segments.length > 1) {
    lines.push("", "--- Segment Alignment ---");
    segments.forEach((s, i) => {
      lines.push(`[${i + 1}] ${s.source} -> ${s.translation} (${Math.round(s.ms)} ms)`);
    });
  }
  return lines.join("\n") + "\n";
}

// ── Stage 2 Multi-Model: Round-Trip EN -> ZH -> EN Drift & Key-Term Auditor ──

const AUDIT_STOPWORDS = new Set([
  "about",
  "after",
  "again",
  "all",
  "also",
  "always",
  "and",
  "any",
  "are",
  "because",
  "been",
  "before",
  "being",
  "both",
  "but",
  "can",
  "could",
  "each",
  "every",
  "for",
  "from",
  "have",
  "into",
  "just",
  "may",
  "more",
  "most",
  "must",
  "never",
  "not",
  "now",
  "only",
  "other",
  "our",
  "out",
  "over",
  "same",
  "should",
  "some",
  "such",
  "than",
  "that",
  "the",
  "their",
  "them",
  "then",
  "there",
  "these",
  "they",
  "this",
  "those",
  "through",
  "under",
  "very",
  "was",
  "were",
  "what",
  "when",
  "where",
  "which",
  "while",
  "who",
  "will",
  "with",
  "without",
  "would",
  "your",
]);

/**
 * Extract key terms (numbers, acronyms, and significant content words) from English source text.
 */
export function extractEnglishKeyTerms(text) {
  const raw = String(text ?? "");
  const matches = raw.match(/[A-Za-z0-9][A-Za-z0-9._-]{1,}/g) || [];
  const seen = new Set();
  const terms = [];

  for (const m of matches) {
    const clean = m.replace(/[.,;:!?]+$/, "");
    if (!clean) continue;
    const lower = clean.toLowerCase();
    const isNum = /\d/.test(clean);
    const isAcronym = /^[A-Z0-9-]{2,}$/.test(clean);
    const isContentWord = clean.length >= 4 && !AUDIT_STOPWORDS.has(lower);
    if (!isNum && !isAcronym && !isContentWord) continue;
    if (seen.has(lower)) continue;
    seen.add(lower);
    terms.push({
      term: clean,
      norm: lower,
      kind: isNum ? "number" : isAcronym ? "acronym" : "keyword",
    });
  }
  return terms;
}

/**
 * Compare Original English vs Stage 2 Back-Translated English (via Xenova/opus-mt-zh-en)
 * to compute LCS word overlap, key-term preservation recall, and semantic drift tier.
 */
export function auditRoundTrip(sourceEn, zhTranslation, backEn) {
  const diff = computeWordDiff(sourceEn, backEn);
  const terms = extractEnglishKeyTerms(sourceEn);
  const backLower = String(backEn ?? "").toLowerCase();
  const backWords = backLower.match(/[a-z0-9][a-z0-9._-]*/g) || [];

  const termChecks = terms.map((t) => {
    let preserved = false;
    if (t.kind === "number") {
      preserved = backLower.includes(t.norm);
    } else if (t.kind === "acronym") {
      preserved = backWords.includes(t.norm) || backLower.includes(t.norm);
    } else {
      const stem = t.norm.slice(0, Math.max(4, t.norm.length - 2));
      preserved = backWords.some((w) => w === t.norm || w.startsWith(stem));
    }
    return { ...t, preserved };
  });

  const keptCount = termChecks.filter((t) => t.preserved).length;
  const keyTermRecall = termChecks.length > 0
    ? Math.round((keptCount / termChecks.length) * 1000) / 1000
    : 1;

  const combinedScore = Math.round(((diff.overlapRatio * 0.55) + (keyTermRecall * 0.45)) * 1000) /
    1000;
  let driftTier = "good";
  let driftLabel = "High round-trip fidelity";
  if (combinedScore < 0.45) {
    driftTier = "bad";
    driftLabel = "High semantic / lexical drift";
  } else if (combinedScore < 0.68) {
    driftTier = "warn";
    driftLabel = "Moderate paraphrase / drift";
  }

  const zhStats = analyzeChineseOutput(zhTranslation);
  const enStats = analyzeEnglishText(sourceEn);
  const compactionPct = enStats.nonSpaceChars > 0
    ? Math.round(((enStats.nonSpaceChars - zhStats.nonSpaceChars) / enStats.nonSpaceChars) * 1000) /
      10
    : 0;

  return {
    diff,
    wordOverlapRatio: diff.overlapRatio,
    termChecks,
    keptCount,
    totalTerms: termChecks.length,
    keyTermRecall,
    combinedScore,
    driftTier,
    driftLabel,
    hanCount: zhStats.hanCount,
    compactionPct,
  };
}

export function formatAuditCsv(
  audit,
  { sourceEn = "", zhTranslation = "", backEn = "", s1Ms = 0, s2Ms = 0 } = {},
) {
  const cols = [
    "source_en",
    "stage1_zh_hans",
    "stage2_back_en",
    "word_overlap_pct",
    "key_term_recall_pct",
    "drift_verdict",
    "hanzi_chars",
    "compaction_pct",
    "stage1_ms",
    "stage2_ms",
  ];
  const row = [
    sourceEn,
    zhTranslation,
    backEn,
    ((audit?.wordOverlapRatio ?? 0) * 100).toFixed(1),
    ((audit?.keyTermRecall ?? 0) * 100).toFixed(1),
    audit?.driftLabel ?? "",
    audit?.hanCount ?? 0,
    audit?.compactionPct ?? 0,
    Math.round(s1Ms),
    Math.round(s2Ms),
  ];
  return [cols.map(escapeCsvCell).join(","), row.map(escapeCsvCell).join(",")].join("\r\n") +
    "\r\n";
}

export function formatAuditJson({
  presetLabel = "Custom English Text",
  sourceEn = "",
  zhTranslation = "",
  backEn = "",
  stage1Ms = 0,
  stage2Ms = 0,
  nanCount = 0,
  audit = null,
}) {
  return JSON.stringify(
    {
      schemaVersion: 1,
      exportedAt: new Date().toISOString(),
      route: "models/opus-mt-en-zh/multi-model/",
      presetLabel,
      stage1EnToZh: {
        upstreamModel: UPSTREAM_REPO,
        onnxRepo: MODEL_REPO,
        license: LICENSE_NAME,
        dtype: MODEL_DTYPE,
        ms: stage1Ms,
        sourceEn,
        zhHansTranslation: zhTranslation,
      },
      stage2ZhToEnBackTranslation: {
        upstreamModel: STAGE2_UPSTREAM_REPO,
        onnxRepo: STAGE2_REPO,
        license: STAGE2_LICENSE,
        dtype: STAGE2_DTYPE,
        ms: stage2Ms,
        backTranslatedEn: backEn,
      },
      audit: {
        wordOverlapRatio: audit?.wordOverlapRatio ?? 0,
        keyTermRecall: audit?.keyTermRecall ?? 0,
        combinedScore: audit?.combinedScore ?? 0,
        driftTier: audit?.driftTier ?? "warn",
        driftLabel: audit?.driftLabel ?? "",
        hanCount: audit?.hanCount ?? 0,
        compactionPct: audit?.compactionPct ?? 0,
        termChecks: audit?.termChecks ?? [],
        nanCount,
      },
    },
    null,
    2,
  );
}

// ── Curated Presets Across All 5 Routes ──────────────────────────────────────

export const OVERVIEW_PRESETS = [
  {
    id: "tech-release",
    title: "Technical Release Note",
    sub: "Browser AI & WASM · 3 sentences",
    text:
      "Artificial intelligence models can now run directly in your browser. Quantized WebAssembly weights stay cached locally on your device, so private documents never leave your laptop. Even when offline, neural translation finishes in milliseconds.",
  },
  {
    id: "ecommerce-checkout",
    title: "E-Commerce Checkout",
    sub: "Cart, shipping & refund policy",
    text:
      "Your order has been confirmed and will ship within two business days. Free express delivery applies to orders over fifty dollars. You can track your parcel or request a full refund within thirty days.",
  },
  {
    id: "privacy-notice",
    title: "Privacy Compliance Notice",
    sub: "Zero-upload guarantee · legal prose",
    text:
      "We process all text locally inside an isolated browser thread. No personal drafts, account numbers, or diagnostic logs are ever transmitted to external cloud servers. You may clear your local model cache at any time.",
  },
  {
    id: "travel-guide",
    title: "Travel Guide & Transit",
    sub: "Station directions & dining tips",
    text:
      "Welcome to the central railway station. Please keep your ticket ready, take the escalator to the second floor, and arrive fifteen minutes before boarding. Nearby tea houses serve fresh dumplings until ten in the evening.",
  },
  {
    id: "idiomatic-lit",
    title: "Idiomatic Literature",
    sub: "Figurative prose & reflection",
    text:
      "After years of quiet preparation, she finally decided to turn over a new leaf and sail toward distant shores. Every setback had been a blessing in disguise that taught her patience and courage.",
  },
];

export const BASICS_PRESETS = [
  {
    id: "browser-ai-clause",
    title: "Browser AI Headline",
    sub: "Technical SVO → Chinese order",
    text:
      "Local neural translation runs in your browser without sending private files to any remote server.",
  },
  {
    id: "prepositional-reorder",
    title: "Prepositional Reordering",
    sub: "Tests Beam 1 vs 2 vs 4 modifier placement",
    text:
      "In the quiet museum by the river, engineers demonstrated an offline translator built during the winter workshop.",
  },
  {
    id: "financial-metrics",
    title: "Quarterly Financial Brief",
    sub: "Percentages, dates & passive voice",
    text:
      "Driven by strong overseas demand, third-quarter revenue rose by eighteen percent while operating costs declined.",
  },
  {
    id: "protocol-steps",
    title: "Multi-Clause Safety Step",
    sub: "Conditionals & imperative phrasing",
    text:
      "Before exporting the final archive, verify the checksum and close any background tabs that hold unsaved changes.",
  },
];

export const SENSITIVITY_PROBES = [
  {
    id: "measure-words",
    title: "Hanzi Measure Words (量词: 本 / 台 / 杯)",
    note:
      "English uses bare numbers + nouns, whereas Chinese requires semantic classifiers (本 for books, 台 for machines, 杯 for cups). Watch how MarianMT selects measure words live.",
    items: [
      { label: "Book (本)", text: "I bought two books at the airport bookstore." },
      { label: "Computer (台)", text: "The lab ordered three new computers for testing." },
      { label: "Tea (杯)", text: "She ordered one cup of green tea and two bowls of noodles." },
    ],
  },
  {
    id: "aspect-particles",
    title: "Aspect Particles (了 completion vs 过 experience)",
    note:
      "Chinese has no verb tense inflection; instead it marks completed action (了) vs past life experience (过) and ongoing state (正在).",
    items: [
      { label: "Completed (了)", text: "I finished reading the technical report this morning." },
      { label: "Experiential (过)", text: "Have you ever visited Beijing or Shanghai before?" },
      {
        label: "Progressive (正在)",
        text: "The browser is currently downloading the quantized weights.",
      },
    ],
  },
  {
    id: "register-nin-ni",
    title: "Polite vs Casual Address (您 vs 你)",
    note:
      "English uses 'you' for every social register. Test how polite phrasing ('kindly', 'sir', 'please') shifts MarianMT between respectful 您 and casual 你.",
    items: [
      { label: "Casual (你)", text: "Hey, can you check if the file works on your phone?" },
      {
        label: "Polite (您)",
        text: "Thank you for your patience; please contact us if you need further assistance.",
      },
      {
        label: "Honorific (您好)",
        text: "Welcome, sir. Could you kindly show your boarding pass?",
      },
    ],
  },
];

export const PRACTICAL_SRT_SAMPLE = `1
00:00:01,200 --> 00:00:04,500
Welcome to today's walkthrough of local browser AI.

2
00:00:04,900 --> 00:00:08,600
Previously, neural translation models required expensive cloud GPUs.

3
00:00:09,000 --> 00:00:13,200
Now an eight-bit quantized encoder and decoder fit inside 113 megabytes.

4
00:00:13,600 --> 00:00:17,800
Your browser caches the weights locally and translates line by line off-thread.

5
00:00:18,200 --> 00:00:22,400
For private subtitles and sensitive drafts, zero data ever leaves your device.

6
00:00:22,800 --> 00:00:26,000
Thanks for watching, and remember to save your bilingual subtitle file!
`;

export const PRACTICAL_CSV_SAMPLE = `string_id,surface,en_text,max_chars
UI-101,primary_cta,"Save changes and publish draft",24
UI-102,offline_banner,"Offline language cache ready for use.",36
UI-103,billing_note,"Your annual subscription renews automatically on Friday.",48
UI-104,privacy_tip,"All documents are processed locally on your device.",45
UI-105,cancel_action,"Cancel anytime with zero penalty fees.",32
UI-106,error_msg,"Could not open the file. Please choose a smaller document.",60`;

export const PRACTICAL_TXT_SAMPLE =
  `Local machine translation keeps private drafts inside your browser.
Every sentence is segmented cleanly before entering the 512-token MarianMT encoder.
Quantized WebAssembly weights stay cached across reloads, so returning visitors start immediately.
When finished, you can export plain Chinese prose, formula-safe CSV sheets, or an i18n JSON bundle.`;

export const WILD_STRESS_CASES = [
  {
    id: "compaction-ui",
    title: "UI Compaction vs Expansion",
    category: "UI Width Budget",
    note:
      "English software UI copy typically compacts by 45–65% in Chinese character count (Hanzi packs whole words into 1–2 characters), while verbose explanations may expand slightly in subwords.",
    labelA: "Compact UI Actions (A)",
    labelB: "Verbose Status Copy (B)",
    textA: "Save changes, export report, or discard your unsaved local draft.",
    textB: "Please make sure you save your modifications before closing this browser window.",
  },
  {
    id: "acronyms-loanwords",
    title: "Acronyms & Tech Loanwords",
    category: "Code-Switching",
    note:
      "Tests whether MarianMT preserves technical acronyms (WebGPU, ONNX, API, HTTPS) verbatim inside Chinese prose or transliterates/drops them.",
    labelA: "Literal / Acronym-Dense (A)",
    labelB: "Plain English Equivalent (B)",
    textA: "The WebGPU worker loads q8 ONNX weights via HTTPS and caches them in OPFS.",
    textB:
      "The background worker loads compressed weights over a secure connection and saves them locally.",
  },
  {
    id: "idioms-figurative",
    title: "English Idioms (Literal vs Figurative)",
    category: "Idiomatic Stress",
    note:
      "Idioms like 'bite the bullet' or 'once in a blue moon' often break literal translators. Compare the idiomatic version against its plain paraphrase.",
    labelA: "Idiomatic English (A)",
    labelB: "Plain Paraphrase (B)",
    textA: "Once in a blue moon, we bite the bullet and rewrite the legacy system overnight.",
    textB: "Very rarely, we accept the difficult task and rewrite the old system overnight.",
  },
  {
    id: "ambiguity-voice",
    title: "Passive Voice & Lexical Ambiguity",
    category: "Syntax / Voice",
    note:
      "Tests Chinese topic-prominent passive (被 / 由) vs active restructuring and polysemous English words like 'bank' or 'light'.",
    labelA: "Passive + Polysemy (A)",
    labelB: "Disambiguated Active (B)",
    textA: "The light portable server was placed near the river bank before the storm hit.",
    textB:
      "Engineers placed the lightweight portable server beside the river shore before the storm arrived.",
  },
  {
    id: "numeric-formatting",
    title: "Numbers, Units & Currencies",
    category: "Numeric Fidelity",
    note:
      "Probes preservation of decimals, percentages, currencies ($149.99), and large English scale words (1.5 million vs 150万).",
    labelA: "Decimals & Currency (A)",
    labelB: "Large Scale Words (B)",
    textA: "The 113.11 MB model achieved 99.4% uptime and saved $149.99 per seat.",
    textB: "Over 1.5 million users downloaded two hundred thousand offline language packs.",
  },
  {
    id: "negation-scope",
    title: "Negation & Double-Clause Scope",
    category: "Negation Polarity",
    note:
      "Safety-critical privacy and medical strings fail catastrophically if negation ('never', 'unless', 'without') flips polarity in translation.",
    labelA: "Strict Prohibition (A)",
    labelB: "Conditional Exception (B)",
    textA: "Do not upload unencrypted patient files unless explicit written consent is verified.",
    textB: "Never transmit personal records without verifying explicit written permission first.",
  },
];

export const PARAGRAPH_STRESS_CASES = [
  {
    id: "long-arch-note",
    title: "Dense 7-Sentence Engineering Overview (900+ chars)",
    text:
      "Browser-based neural machine translation has evolved rapidly over the past three years. With 8-bit integer quantization and WebAssembly SIMD execution, encoder-decoder models that once required dedicated cloud servers now run inside ordinary laptops and smartphones. For English-to-Chinese translation, the quantized encoder and merged KV-cached decoder total just 113.11 megabytes. On a visitor's first visit, the browser downloads and verifies the ONNX weights once into Cache Storage. On every subsequent visit, the shared loader initializes the model automatically from local cache with zero extra network transfer. Because all tokenization and decoding happen inside an isolated Web Worker, sensitive legal contracts, medical notes, and private emails never leave the device. However, MarianMT enforces a hard 512-token context limit, so splitting long paragraphs at sentence boundaries prevents trailing clauses from being truncated.",
  },
  {
    id: "long-commerce-policy",
    title: "Multi-Clause Store Policy & Travel Guide (750+ chars)",
    text:
      "Welcome to our spring international release event in Hangzhou. Doors open promptly at eight thirty in the morning at the east exhibition hall. Visitors holding digital passes may proceed directly through Gate 3 without printing paper tickets. Inside the main pavilion, live product demonstrations cover offline speech recognition, local document translation, and privacy-first browser search. Complimentary green tea and light refreshments will be served on the second-floor terrace from noon until two o'clock. Please note that flash photography is not permitted inside the prototype gallery. If you need assistance with accessible seating or luggage storage, speak with any staff member wearing a blue lanyard.",
  },
];

export const MULTI_MODEL_PRESETS = [
  {
    id: "tech-privacy",
    label: "Local Browser AI (Clean Prose)",
    note:
      "Clear technical prose typically achieves high EN→ZH→EN round-trip word overlap and 100% key-term preservation.",
    text:
      "Artificial intelligence models now run directly in your browser using WebAssembly without uploading private documents to cloud servers.",
  },
  {
    id: "numbers-invoice",
    label: "Invoice & Error Code (Numeric Check)",
    note:
      "Tests whether invoice IDs, dollar amounts, and HTTP error codes survive EN → 中文 → EN round-trip translation intact.",
    text:
      "Urgent notice: invoice 4082 charged 149 dollars twice on Friday, and the export button returned error 503.",
  },
  {
    id: "idiom-drift-probe",
    label: "Idiom & Metaphor (Drift Probe)",
    note:
      "Idiomatic expressions ('hit the nail on the head', 'spill the beans') often paraphrase or drift during double translation, surfacing measurable divergence.",
    text:
      "Once in a blue moon, she hits the nail on the head and solves a thorny engineering bug before anyone spills the beans.",
  },
  {
    id: "negation-safety",
    label: "Privacy Negation & Policy",
    note:
      "Verifies that negation ('never', 'without') and key compliance nouns survive round-trip translation without flipping meaning.",
    text:
      "Never share unencrypted medical records online without obtaining written consent from the patient.",
  },
];
