// Core domain logic for Opus-MT Arabic→English (Helsinki-NLP/opus-mt-ar-en → Xenova/opus-mt-ar-en).
// Pure ESM module with zero DOM dependencies so it runs identically in Web Workers, browsers, and Node tests.

export const UPSTREAM_REPO = "Helsinki-NLP/opus-mt-ar-en";
export const MODEL_REPO = "Xenova/opus-mt-ar-en";
export const LICENSE_NAME = "Apache-2.0";
export const PIPELINE_TASK = "translation";
export const WASM_DTYPE = "q8";

// Verified exact ONNX byte sizes from Xenova/opus-mt-ar-en (?blobs=true).
export const ENCODER_BYTES = 51790238;
export const DECODER_BYTES = 59094632;
export const MODEL_TOTAL_BYTES = ENCODER_BYTES + DECODER_BYTES; // 110,884,870 B
export const MODEL_SIZE_MB = 110.88;

// Verified MarianMT architecture constants from Xenova/opus-mt-ar-en config.json.
export const ENCODER_LAYERS = 6;
export const DECODER_LAYERS = 6;
export const D_MODEL = 512;
export const ATTENTION_HEADS = 8;
export const FFN_DIM = 2048;
export const MODEL_VOCAB_SIZE = 62834;
export const MODEL_MAX_LENGTH = 512;
export const PAD_TOKEN_ID = 62833;
export const EOS_TOKEN_ID = 0;

// Verified Tatoeba benchmark from Helsinki-NLP/opus-mt-ar-en model card.
export const TATOEBA_BLEU = 49.4;
export const TATOEBA_CHRF = 0.661;

// Stage 2 Zero-Shot NLI model (reuses ../zero-shot-text/worker.js).
export const STAGE2_MODEL_REPO = "Xenova/nli-deberta-v3-xsmall";
export const STAGE2_DTYPE = "q8";
export const STAGE2_BYTES = 87246587;
export const STAGE2_SIZE_MB = 87.25;
export const STAGE2_LICENSE = "MIT";
export const COMBINED_MULTI_MB = 198.13;

export const DEFAULT_NUM_BEAMS = 1;
export const DEFAULT_MAX_NEW_TOKENS = 256;

export function clampNumBeams(v) {
  const n = Math.floor(Number(v) || 1);
  return Math.max(1, Math.min(4, n));
}

export function clampMaxNewTokens(v) {
  const n = Math.floor(Number(v) || DEFAULT_MAX_NEW_TOKENS);
  return Math.max(16, Math.min(512, n));
}

export function formatDurationMs(ms) {
  const n = Number(ms);
  if (!Number.isFinite(n) || n < 0) return "—";
  if (n >= 1000) return `${(n / 1000).toFixed(2)} s`;
  return `${Math.round(n)} ms`;
}

// ── Arabic Script, Tashkeel, Eastern Numerals & Alef-Hamza Utilities ──────────

// Arabic harakat / tashkeel diacritics (tanwin, fatha, damma, kasra, shadda, sukun, superscript alef, Quranic marks).
const TASHKEEL_RE = /[\u064B-\u065F\u0670\u06D6-\u06ED]/g;
const TATWEEL_RE = /\u0640/g;
const ARABIC_LETTER_RE = /[\u0621-\u064A\u0671-\u06D3]/g;
const EASTERN_DIGIT_RE = /[\u0660-\u0669]/g;
const WESTERN_DIGIT_RE = /[0-9]/g;
const LATIN_LETTER_RE = /[A-Za-z]/g;
const ALEF_HAMZA_RE = /[أإآٱ]/g;
const TA_MARBUTA_RE = /ة/g;

const EASTERN_TO_WESTERN_MAP = {
  "٠": "0",
  "١": "1",
  "٢": "2",
  "٣": "3",
  "٤": "4",
  "٥": "5",
  "٦": "6",
  "٧": "7",
  "٨": "8",
  "٩": "9",
  "٫": ".",
  "٬": ",",
};

const WESTERN_TO_EASTERN_MAP = {
  0: "٠",
  1: "١",
  2: "٢",
  3: "٣",
  4: "٤",
  5: "٥",
  6: "٦",
  7: "٧",
  8: "٨",
  9: "٩",
};

/** Remove Arabic vocalization diacritics (tashkeel / harakat) while preserving letters and spaces. */
export function stripTashkeel(text, { stripTatweel = false } = {}) {
  let s = String(text ?? "").replace(TASHKEEL_RE, "");
  if (stripTatweel) s = s.replace(TATWEEL_RE, "");
  return s;
}

/** Normalize Alef forms (أ/إ/آ/ٱ → ا), Ta-Marbuta (ة → ه), and Alef Maksura (ى → ي). */
export function normalizeAlefTaMarbuta(text, { mapTaMarbuta = true, mapAlefMaksura = false } = {}) {
  let s = String(text ?? "").replace(/[أإآٱ]/g, "ا");
  if (mapTaMarbuta) s = s.replace(/ة/g, "ه");
  if (mapAlefMaksura) s = s.replace(/ى/g, "ي");
  return s;
}

/** Convert Eastern Arabic numerals (٠١٢٣٤٥٦٧٨٩) to Western ASCII digits (0-9). */
export function easternToWesternDigits(text) {
  return String(text ?? "").replace(/[٠-٩٫٬]/g, (ch) => EASTERN_TO_WESTERN_MAP[ch] ?? ch);
}

/** Convert Western ASCII digits (0-9) to Eastern Arabic numerals (٠١٢٣٤٥٦٧٨٩). */
export function westernToEasternDigits(text) {
  return String(text ?? "").replace(/[0-9]/g, (ch) => WESTERN_TO_EASTERN_MAP[ch] ?? ch);
}

/** Analyze Arabic script density, tashkeel vocalization, numerals, Alef/Ta-Marbuta, and Bidi mixing. */
export function analyzeArabicText(text) {
  const src = String(text ?? "");
  const totalChars = [...src].length;
  const arabicCount = (src.match(ARABIC_LETTER_RE) || []).length;
  const tashkeelCount = (src.match(TASHKEEL_RE) || []).length;
  const easternDigitCount = (src.match(EASTERN_DIGIT_RE) || []).length;
  const westernDigitCount = (src.match(WESTERN_DIGIT_RE) || []).length;
  const latinCount = (src.match(LATIN_LETTER_RE) || []).length;
  const alefHamzaCount = (src.match(ALEF_HAMZA_RE) || []).length;
  const taMarbutaCount = (src.match(TA_MARBUTA_RE) || []).length;
  const words = src.trim() ? src.trim().split(/\s+/).filter(Boolean).length : 0;
  const diacriticDensity = arabicCount > 0
    ? Math.round((tashkeelCount / arabicCount) * 1000) / 1000
    : 0;
  const bidiMixed = arabicCount > 0 && (latinCount > 0 || westernDigitCount > 0);

  let scriptHint = "Empty";
  if (totalChars > 0) {
    if (arabicCount === 0 && latinCount > 0) {
      scriptHint = "LTR Latin only";
    } else if (tashkeelCount >= 4 && bidiMixed) {
      scriptHint = "Arabic RTL + Tashkeel + Bidi";
    } else if (tashkeelCount >= 4) {
      scriptHint = "Arabic RTL + Tashkeel";
    } else if (bidiMixed) {
      scriptHint = "Arabic RTL + Bidi (EN/Digits)";
    } else if (easternDigitCount > 0) {
      scriptHint = "Arabic RTL + Eastern Digits";
    } else if (arabicCount > 0) {
      scriptHint = "Arabic RTL (MSA)";
    } else {
      scriptHint = "Symbols / Numerals";
    }
  }

  return {
    totalChars,
    words,
    arabicCount,
    tashkeelCount,
    diacriticDensity,
    easternDigitCount,
    westernDigitCount,
    latinCount,
    alefHamzaCount,
    taMarbutaCount,
    bidiMixed,
    scriptHint,
  };
}

// ── Arabic Sentence Segmentation (512-token attention safety) ─────────────────

const AR_STRONG_END_RE = /[.!?؟。！\n]/;
const AR_CLAUSE_PAUSE_RE = /[،؛,:;—]/;
const AR_CLOSING_PUNCT_RE = /^[»"”'’)\]]+$/;

/**
 * Split Arabic prose into MarianMT-safe sentence/clause chunks respecting `. ؟ !` and closing quotes.
 * Long run-on sentences exceeding `maxChars` fall back cleanly to comma/semicolon/whitespace boundaries.
 */
export function splitArabicSentences(text, { maxChars = 240 } = {}) {
  const clean = String(text ?? "").replace(/\r\n?/g, "\n").trim();
  if (!clean) return [];

  const paragraphs = clean
    .split(/\n+/)
    .map((p) => p.trim())
    .filter(Boolean);

  const rawSentences = [];
  for (const para of paragraphs) {
    let cur = "";
    const chars = [...para];
    for (let i = 0; i < chars.length; i++) {
      const ch = chars[i];
      cur += ch;
      if (AR_STRONG_END_RE.test(ch)) {
        // Consume any trailing closing quotes or punctuation right after `. ؟ !`.
        while (
          i + 1 < chars.length &&
          (AR_CLOSING_PUNCT_RE.test(chars[i + 1]) || /[.!?؟]/.test(chars[i + 1]))
        ) {
          i++;
          cur += chars[i];
        }
        const trimmed = cur.trim();
        if (trimmed) rawSentences.push(trimmed);
        cur = "";
      }
    }
    const tail = cur.trim();
    if (tail) rawSentences.push(tail);
  }

  const out = [];
  for (const sent of rawSentences) {
    if ([...sent].length <= maxChars) {
      out.push(sent);
      continue;
    }
    // Split oversized run-on sentence on Arabic comma/semicolon or whitespace boundaries.
    const tokens = sent.split(/(\s+)/);
    let buf = "";
    for (const tok of tokens) {
      if ([...(buf + tok)].length <= maxChars) {
        buf += tok;
      } else {
        if (buf.trim()) out.push(buf.trim());
        if ([...tok].length > maxChars) {
          const pieceChars = [...tok];
          for (let k = 0; k < pieceChars.length; k += maxChars) {
            const chunk = pieceChars.slice(k, k + maxChars).join("").trim();
            if (chunk) out.push(chunk);
          }
          buf = "";
        } else {
          buf = tok.trimStart();
        }
      }
      if (
        [...buf].length >= Math.floor(maxChars * 0.65) && AR_CLAUSE_PAUSE_RE.test(buf.slice(-1))
      ) {
        out.push(buf.trim());
        buf = "";
      }
    }
    if (buf.trim()) out.push(buf.trim());
  }

  return out;
}

// ── SentencePiece Subword & Fertility Diagnostics ─────────────────────────────

/**
 * Format SentencePiece token entries into structured inspector data with root/affix fertility.
 * @param {Array<{id:number,piece:string}>} tokenEntries
 * @param {string} sourceText
 */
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
  const srcWords = String(sourceText ?? "").trim()
    ? String(sourceText).trim().split(/\s+/).filter(Boolean).length
    : 0;
  const arabicChars = (String(sourceText ?? "").match(ARABIC_LETTER_RE) || []).length;
  const rootAffixFertility = srcWords > 0 ? Math.round((contentCount / srcWords) * 100) / 100 : 0;
  const charsPerToken = contentCount > 0 && arabicChars > 0
    ? Math.round((arabicChars / contentCount) * 100) / 100
    : 0;

  return {
    pieces,
    totalCount: pieces.length,
    contentCount,
    specialCount,
    unkCount,
    wordStartCount,
    srcWords,
    rootAffixFertility,
    charsPerToken,
  };
}

// ── Translation Metrics & LCS Word Diff ───────────────────────────────────────

export function computeTranslationMetrics(
  { source, translation, inTokens = 0, outTokens = 0, ms = 0 },
) {
  const srcChars = [...String(source ?? "").trim()].length;
  const tgtText = String(translation ?? "").trim();
  const tgtChars = [...tgtText].length;
  const enWords = tgtText ? tgtText.split(/\s+/).filter(Boolean).length : 0;
  const srcWords = String(source ?? "").trim()
    ? String(source).trim().split(/\s+/).filter(Boolean).length
    : 0;
  const safeMs = Math.max(0.1, Number(ms) || 0);
  const tokensPerSec = outTokens > 0 ? Math.round((outTokens / (safeMs / 1000)) * 10) / 10 : 0;
  const tokenRatio = inTokens > 0 ? Math.round((outTokens / inTokens) * 100) / 100 : 0;
  const fertility = srcWords > 0 && inTokens > 0
    ? Math.round((inTokens / srcWords) * 100) / 100
    : 0;

  return {
    srcChars,
    tgtChars,
    srcWords,
    enWords,
    inTokens,
    outTokens,
    tokenRatio,
    fertility,
    tokensPerSec,
    ms: Math.round(Number(ms) || 0),
  };
}

/**
 * Deterministic word-level LCS diff between two English translations.
 * Returns { aTokens, bTokens, identical, overlapRatio }.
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
  const denom = Math.max(1, Math.max(n, m));
  const overlapRatio = Math.round((matched / denom) * 1000) / 1000;

  return { aTokens, bTokens, identical, overlapRatio };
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
        const enBody = sanitizeSrtText(cue.translation || "");
        const srcBody = sanitizeSrtText(cue.sourceText || "");
        const body = bilingual
          ? enBody && srcBody ? `${enBody}\n${srcBody}` : enBody || srcBody
          : enBody;
        return `${num}\n${timing}\n${body}`;
      })
      .join("\n\n") + "\n"
  );
}

// ── RFC 4180 CSV Parser & OWASP Formula-Safe Exporters ────────────────────────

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

  // Auto-select the column with the highest Arabic letter density (or fallback to named text column).
  let defaultTextCol = headers[0];
  let bestAr = -1;
  for (const h of headers) {
    let ar = 0;
    for (const r of rows) {
      ar += analyzeArabicText(r[h]).arabicCount;
    }
    if (ar > bestAr) {
      bestAr = ar;
      defaultTextCol = h;
    }
  }
  if (bestAr === 0) {
    const named = headers.find((h) => /arabic|ar_|text|title|body|desc|note|msg|source/i.test(h));
    if (named) defaultTextCol = named;
    else if (headers.length > 1) defaultTextCol = headers[1];
  }

  return { headers, rows, delimiter, defaultTextCol };
}

/**
 * Formula-injection-safe RFC 4180 CSV cell encoding.
 * Neutralizes cells matching `/^[\t\r\n ]*[=+\-@\t\r]/` with a leading single quote (`'`),
 * then RFC 4180 quotes cells containing commas, quotes, CR, or LF.
 */
export function escapeCsvCell(value) {
  let s = String(value ?? "");
  if (/^[\t\r\n ]*[=+\-@\t\r]/.test(s)) {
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
      "ar_source",
      "en_translation",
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
    const cols = ["sentence_index", "ar_source", "en_translation", "in_tokens", "out_tokens", "ms"];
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

  const baseHeaders = Array.isArray(headers) && headers.length ? headers : ["ar_source"];
  const outHeaders = [...baseHeaders, "en_translation", "in_tokens", "out_tokens", "ms"];
  const lines = [outHeaders.map(escapeCsvCell).join(",")];
  for (const it of safeItems) {
    const vals = baseHeaders.map((h) => it.row?.[h] ?? "");
    vals.push(it.translation ?? "", it.inTokens ?? "", it.outTokens ?? "", it.ms ?? "");
    lines.push(vals.map(escapeCsvCell).join(","));
  }
  return lines.join("\r\n") + "\r\n";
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

// ── Dynamic Stage 2 Zero-Shot NLI Mapping (from res.classNames) ──────────────

export function mapNliClassProbabilities(nliEntries, classNames) {
  const names = Array.isArray(classNames) && classNames.length
    ? classNames.map((c) => String(c || "").toLowerCase())
    : ["contradiction", "neutral", "entailment"];

  const findIdx = (needle, fallback) => {
    const exact = names.indexOf(needle);
    if (exact !== -1) return exact;
    const partial = names.findIndex((n) => n.includes(needle));
    return partial !== -1 ? partial : fallback;
  };

  const indices = {
    contradiction: findIdx("contradiction", 0),
    entailment: findIdx("entailment", Math.min(2, names.length - 1)),
    neutral: findIdx("neutral", Math.min(1, names.length - 1)),
  };

  const rows = (Array.isArray(nliEntries) ? nliEntries : []).map((entry) => {
    const probs = Array.isArray(entry?.probs) ? entry.probs : [];
    const logits = Array.isArray(entry?.logits) ? entry.logits : [];
    const num = (v) => (Number.isFinite(Number(v)) ? Number(v) : 0);
    return {
      label: String(entry?.label ?? ""),
      entailment: num(probs[indices.entailment]),
      neutral: num(probs[indices.neutral]),
      contradiction: num(probs[indices.contradiction]),
      logits: {
        entailment: num(logits[indices.entailment]),
        neutral: num(logits[indices.neutral]),
        contradiction: num(logits[indices.contradiction]),
      },
    };
  });

  return { classNames: names, indices, rows };
}

export function formatRoutingCsv(rows) {
  const cols = [
    "rank",
    "routing_queue",
    "score",
    "entailment",
    "neutral",
    "contradiction",
    "arabic_source",
    "english_translation",
  ];
  const lines = [cols.map(escapeCsvCell).join(",")];
  for (const r of Array.isArray(rows) ? rows : []) {
    lines.push(
      [
        r.rank,
        r.routingQueue,
        r.score,
        r.entailment,
        r.neutral,
        r.contradiction,
        r.arabicSource,
        r.englishTranslation,
      ]
        .map(escapeCsvCell)
        .join(","),
    );
  }
  return lines.join("\r\n") + "\r\n";
}

export function formatRoutingJson(payload) {
  return JSON.stringify(payload, null, 2) + "\n";
}

// ── Curated Arabic RTL Presets Across All 5 Routes ────────────────────────────

export const OVERVIEW_PRESETS = [
  {
    id: "tech-browser-ai",
    title: "Tech / Browser AI",
    sub: "MSA · WebAssembly · local",
    text:
      "تستطيع نماذج الذكاء الاصطناعي الآن العمل مباشرة داخل متصفح الويب باستخدام WebAssembly دون إرسال أي بيانات إلى الخوادم السحابية. هذا النهج يضمن الخصوصية الكاملة للمستخدمين ويقلل زمن الاستجابة بشكل ملحوظ.",
  },
  {
    id: "cairo-riyadh-news",
    title: "Cairo / Riyadh News Wire",
    sub: "MSA · economy & solar",
    text:
      "أعلنت عدة شركات في القاهرة والرياض اليوم عن إطلاق مشاريع جديدة للطاقة الشمسية ومراكز البيانات الخضراء. ومن المتوقع أن تسهم هذه المبادرات في توفير آلاف فرص العمل ودعم التحول الرقمي في المنطقة.",
  },
  {
    id: "travel-hospitality",
    title: "Travel & Hospitality",
    sub: "Concierge & transit",
    text:
      "مرحبًا بكم في مطار الملك خالد الدولي. يرجى التوجه إلى البوابة رقم ١٤ قبل موعد الإقلاع بثلاثين دقيقة، كما يمكنكم استلام بطاقات الصعود من أجهزة الخدمة الذاتية في الصالة الرئيسية.",
  },
  {
    id: "business-email",
    title: "Business Email",
    sub: "Formal MSA · Q3 review",
    text:
      "تحية طيبة وبعد، نود إعلامكم بأننا راجعنا مسودة العقد الجديد وأضفنا الملاحظات القانونية المطلوبة. نأمل عقد اجتماع قصير صباح يوم الثلاثاء القادم لمناقشة الجدول الزمني للتسليم.",
  },
  {
    id: "vocalized-proverb",
    title: "Vocalized Classical Proverb",
    sub: "Full tashkeel · harakat",
    text:
      "العِلْمُ نُورٌ وَالجَهْلُ ظَلَامٌ، وَمَنْ طَلَبَ العُلَا سَهِرَ اللَّيَالِيَ. إِنَّ الصَّبْرَ مِفْتَاحُ الفَرَجِ وَالتَّعَاوُنَ أَسَاسُ النَّجَاحِ.",
  },
];

export const BASICS_PRESETS = [
  {
    id: "beam-idiomatic",
    title: "Passive & Word Order",
    sub: "VSO vs SVO reordering",
    text: "ناقش المهندسون في المؤتمر السنوي سبل تحسين سرعة الترجمة الفورية على الأجهزة المحمولة.",
  },
  {
    id: "beam-vocalized-science",
    title: "Vocalized Academic Prose",
    sub: "Tashkeel + complex noun chain",
    text: "يُعَدُّ تَعَلُّمُ الآلَةِ مِن أَهَمِّ التِّقْنِيَّاتِ الحَدِيثَةِ الَّتِي تُسَاعِدُ البَاحِثِينَ فِي تَحْلِيلِ البَيَانَاتِ الضَّخْمَةِ.",
  },
  {
    id: "beam-ambiguous",
    title: "Lexical Ambiguity",
    sub: "Greedy vs Beam-4 choice",
    text: "قدمت الوزارة خطة شاملة لتطوير شبكة النقل العام وتخفيف الازدحام المروري في وسط المدينة.",
  },
  {
    id: "beam-compact-proverb",
    title: "Classical Maxim",
    sub: "Short high-density Arabic",
    text: "خَيْرُ الكَلَامِ مَا قَلَّ وَدَلَّ، وَالتَّجْرِبَةُ خَيْرُ بُرْهَانٍ.",
  },
];

export const TASHKEEL_ABLATION_PRESETS = [
  {
    id: "ilm-noor",
    label: "العِلْمُ نُورٌ (Knowledge is light)",
    vocalized: "العِلْمُ نُورٌ وَالعَمَلُ بِهِ حَيَاةٌ.",
  },
  {
    id: "kataba-talib",
    label: "كَتَبَ الطَّالِبُ (Active vs passive case)",
    vocalized: "كَتَبَ الطَّالِبُ الدَّرْسَ بِخَطٍّ وَاضِحٍ فِي الدَّفْتَرِ.",
  },
  {
    id: "qaraa-kitab",
    label: "قُرِئَ الكِتَابُ (Passive voice diacritics)",
    vocalized: "قُرِئَ الكِتَابُ فِي المَكْتَبَةِ المَرْكَزِيَّةِ أَمَامَ الجَمِيعِ.",
  },
];

export const PRACTICAL_SRT_SAMPLE = `1
00:00:01,000 --> 00:00:04,200
مرحبا بكم في هذا العرض التوضيحي للذكاء الاصطناعي.

2
00:00:04,500 --> 00:00:08,100
اليوم نترجم الترجمة النصية العربية إلى الإنجليزية مباشرة في المتصفح.

3
00:00:08,400 --> 00:00:12,300
لا يتم إرسال أي ملفات أو نصوص إلى خوادم خارجية.

4
00:00:12,700 --> 00:00:16,500
يمكنكم تعديل ملفات الترجمة وتصديرها بصيغة متوافقة فوراً.

5
00:00:17,000 --> 00:00:20,800
شكراً لمتابعتكم، ونتمنى لكم تجربة رائعة ومفيدة.
`;

export const PRACTICAL_CSV_SAMPLE = `ticket_id,region,priority,arabic_summary
AR-1041,Riyadh,High,"لم يصلني رمز التحقق لتسجيل الدخول إلى حسابي منذ الصباح."
AR-1042,Cairo,Urgent,"تم خصم مبلغ الفاتورة مرتين من بطاقتي الائتمانية هذا الأسبوع."
AR-1043,Dubai,Normal,"هل يدعم التطبيق تصدير التقارير الشهرية بصيغة CSV و PDF؟"
AR-1044,Amman,High,"توقف الخادم المحلي عن الاستجابة بعد تحديث الواجهة البرمجية."
AR-1045,Doha,Low,"أود معرفة مواعيد شحن الطلب رقم ٨٤٩٢ إلى الدوحة."
`;

export const PRACTICAL_TXT_SAMPLE =
  `بدأت المكتبة الوطنية مشروعاً رقمياً جديداً لحفظ المخطوطات التاريخية القديمة.
هل يمكن للباحثين تصفح هذه الوثائق النادرة مجاناً عبر الإنترنت؟ نعم، ستكون متاحة للجميع نهاية العام!
كما يتضمن المشروع أداة للترجمة الفورية تساعد الطلاب في قراءة النصوص بسهولة.`;

export const WILD_STRESS_CASES = [
  {
    id: "msa-vs-dialect",
    title: "MSA vs Gulf / Egyptian / Levantine",
    sub: "Register & dialect shift",
    note:
      "OPUS-MT is trained heavily on Modern Standard Arabic (OPUS UN/news/subtitles). Colloquial dialectal particles (عايز / أبغى / بدي / شلونك) test out-of-distribution generalization.",
    labelA: "Modern Standard Arabic (MSA)",
    textA: "أريد أن أحجز تذكرة سفر إلى القاهرة صباح الغد من فضلك.",
    labelB: "Egyptian & Gulf Colloquial Mix",
    textB: "عايز أحجز تذكرة للقاهرة بكرة الصبح، ولو سمحت شوفلي أرخص رحلة.",
  },
  {
    id: "heavy-tashkeel",
    title: "Heavy Tashkeel vs Unvocalized",
    sub: "Diacritic token inflation",
    note:
      "Because SentencePiece vocab (62,834) learns mostly unvocalized modern news tokens, adding full harakat fragments words into extra subword/character pieces.",
    labelA: "Unvocalized Modern Arabic",
    textA: "قرأ الباحث التقرير العلمي الجديد بعناية كبيرة قبل نشره.",
    labelB: "Fully Vocalized (Heavy Tashkeel)",
    textB: "قَرَأَ البَاحِثُ التَّقْرِيرَ العِلْمِيَّ الجَدِيدَ بِعِنَايَةٍ كَبِيرَةٍ قَبْلَ نَشْرِهِ.",
  },
  {
    id: "eastern-vs-western-digits",
    title: "Eastern (٢٠٢٦) vs Western (2026) Numerals",
    sub: "Arabic-Indic digit preservation",
    note:
      "Arabic documents frequently use Eastern Arabic-Indic numerals (٠١٢٣٤٥٦٧٨٩). Compare whether MarianMT maps them cleanly to Western numbers.",
    labelA: "Eastern Arabic Numerals (٢٠٢٦)",
    textA:
      "ارتفعت المبيعات بنسبة ٢٥ في المئة خلال الربع الثالث من عام ٢٠٢٦ لتصل إلى ١٤٠٠ طلب يومياً.",
    labelB: "Western ASCII Digits (2026)",
    textB:
      "ارتفعت المبيعات بنسبة 25 في المئة خلال الربع الثالث من عام 2026 لتصل إلى 1400 طلب يومياً.",
  },
  {
    id: "alef-hamza-normalization",
    title: "Missing Alef Hamzas (إ→ا) & Ta-Marbuta (ة→ه)",
    sub: "Informal social-media spelling",
    note:
      "Social posts and fast chats often drop hamzas (إدارة → ادارة, أكثر → اكثر) and write ة as ه. Probe how robust MarianMT is to unnormalized orthography.",
    labelA: "Standard Hamza & Ta-Marbuta",
    textA: "أعلنت إدارة المدرسة أن الامتحان النهائي سيبدأ يوم الأربعاء الساعة التاسعة صباحاً.",
    labelB: "Dropped Hamzas (ا) & Final ه",
    textB: "اعلنت اداره المدرسه ان الامتحان النهائي سيبدا يوم الاربعاء الساعه التاسعه صباحا.",
  },
  {
    id: "bidi-code-brands",
    title: "Mixed RTL Arabic + LTR Code & Brands (Bidi)",
    sub: "Inline technical identifiers",
    note:
      "Real Arabic developer docs mix RTL prose with LTR tokens like WebAssembly, JSON, or API flags. Inspect how MarianMT preserves LTR identifiers.",
    labelA: "Pure Arabic Technical Prose",
    textA:
      "يعمل محرك الترجمة داخل المتصفح باستخدام صيغة ثمانية البتات وتقنية تجميع الويب دون اتصال بالشبكة.",
    labelB: "Mixed RTL + LTR Code/Brands",
    textB:
      "يعمل نموذج Xenova/opus-mt-ar-en داخل المتصفح عبر WebAssembly بصيغة q8 ويصدر النتائج بصيغة JSON.",
  },
];

export const DEFAULT_ROUTING_LABELS =
  "billing refund and duplicate charge, technical bug or server outage, account login and security, shipping and delivery status, feature request or product question";

export const MULTI_MODEL_PRESETS = [
  {
    id: "billing-duplicate",
    label: "Billing Duplicate Charge (AR)",
    text:
      "مرحباً، تم خصم مبلغ الاشتراك الشهري مرتين من بطاقتي الائتمانية هذا الصباح. أرجو استرداد المبلغ المكرر وإرسال فاتورة محدثة في أقرب وقت.",
  },
  {
    id: "api-outage",
    label: "API / Server Outage (AR)",
    text:
      "نواجه خطأ 502 وتوقفاً كاملاً في واجهة برمجة التطبيقات منذ عشرين دقيقة، ولا يستطيع فريقنا تسجيل الدخول إلى لوحة التحكم.",
  },
  {
    id: "login-2fa",
    label: "2FA & Account Lockout (AR)",
    text:
      "حسابي مقفل بعد تغيير رقم هاتفي، ولا تصلني رموز التحقق الثنائي عبر البريد الإلكتروني للدخول إلى النظام.",
  },
  {
    id: "shipping-delay",
    label: "Shipping & Customs Delay (AR)",
    text:
      "طلبي رقم ٧٨٤٢ ما زال متوقفاً في مركز الشحن منذ خمسة أيام دون تحديث على رقم التتبع، متى سيصل الطرد؟",
  },
  {
    id: "feature-export",
    label: "Feature & CSV Export Inquiry (AR)",
    text:
      "هل تخططون لإضافة ميزة تصدير الجداول بصيغة CSV و JSON تلقائياً إلى لوحة التقارير الشهرية في الإصدار القادم؟",
  },
];
