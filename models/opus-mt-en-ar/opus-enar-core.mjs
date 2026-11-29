// Core domain logic for Opus-MT English→Arabic (Helsinki-NLP/opus-mt-en-ar → Xenova/opus-mt-en-ar).
// Pure ESM module with zero DOM dependencies so it runs identically in Web Workers, browsers, and Node tests.

export const UPSTREAM_REPO = "Helsinki-NLP/opus-mt-en-ar";
export const MODEL_REPO = "Xenova/opus-mt-en-ar";
export const LICENSE_NAME = "Apache-2.0";
export const PIPELINE_TASK = "translation";
export const DEVICE = "wasm";
export const WASM_DTYPE = "q8";

// Verified exact byte sizes from Xenova/opus-mt-en-ar (?blobs=true).
export const ENCODER_BYTES = 51773854;
export const DECODER_BYTES = 59078120;
export const TOKENIZER_BYTES = 6748848;
export const CONFIG_BYTES = 1389 + 293 + 282 + 74; // config.json + generation_config.json + tokenizer_config.json + special_tokens_map.json
export const ONNX_WEIGHTS_BYTES = ENCODER_BYTES + DECODER_BYTES; // 110,851,974 B
export const MODEL_TOTAL_BYTES = ONNX_WEIGHTS_BYTES + TOKENIZER_BYTES + CONFIG_BYTES; // 117,602,860 B
export const MODEL_SIZE_MB = 117.60;

// Verified MarianMT architecture constants from Xenova/opus-mt-en-ar config.json & tokenizer.json.
export const ENCODER_LAYERS = 6;
export const DECODER_LAYERS = 6;
export const D_MODEL = 512;
export const ATTENTION_HEADS = 8;
export const FFN_DIM = 2048;
export const MODEL_VOCAB_SIZE = 62802;
export const MODEL_MAX_LENGTH = 512;
export const PAD_TOKEN_ID = 62801;
export const EOS_TOKEN_ID = 0;
export const UNK_TOKEN_ID = 1;
export const DEFAULT_TARGET_TAG = ">>ara<<";
export const DEFAULT_TARGET_TAG_ID = 4;

// Verified Tatoeba benchmark from Helsinki-NLP/opus-mt-en-ar model card.
export const TATOEBA_BLEU = 14.0;
export const TATOEBA_CHRF = 0.437;

// Stage 2 Reverse Round-Trip Verifier (reuses ../opus-mt-ar-en/worker.js).
export const STAGE2_UPSTREAM_REPO = "Helsinki-NLP/opus-mt-ar-en";
export const STAGE2_MODEL_REPO = "Xenova/opus-mt-ar-en";
export const STAGE2_DTYPE = "q8";
export const STAGE2_BYTES = 110884870;
export const STAGE2_SIZE_MB = 110.88;
export const STAGE2_LICENSE = "Apache-2.0";
export const COMBINED_MULTI_MB = 228.48;

export const DEFAULT_NUM_BEAMS = 1;
export const DEFAULT_MAX_NEW_TOKENS = 256;

export const TARGET_TAGS = [
  { id: "ara", tag: ">>ara<<", tokenId: 4, label: "Modern Standard Arabic (>>ara<<)" },
  { id: "arz", tag: ">>arz<<", tokenId: 61865, label: "Egyptian Arabic (>>arz<<)" },
  { id: "arq", tag: ">>arq<<", tokenId: 61323, label: "Algerian Arabic (>>arq<<)" },
  { id: "ara_Latn", tag: ">>ara_Latn<<", tokenId: 30667, label: "Romanized Arabic (>>ara_Latn<<)" },
  { id: "none", tag: "", tokenId: null, label: "Untagged (no >>id<< prefix)" },
];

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

const TARGET_TAG_PREFIX_RE = /^(?:>>[A-Za-z0-9_+-]+<<\s*)+/;

/**
 * Strip any pre-existing `>>id<<` prefix and prepend the selected MarianMT target language token.
 * Helsinki-NLP/opus-mt-en-ar requires `>>ara<<` (#4) for clean MSA disambiguation.
 */
export function buildTaggedEnglishInput(text, targetTag = DEFAULT_TARGET_TAG) {
  const clean = String(text ?? "").trim().replace(TARGET_TAG_PREFIX_RE, "");
  if (!clean) return "";
  const tag = String(targetTag ?? "").trim();
  return tag ? `${tag} ${clean}` : clean;
}

// ── English Segmentation (512-token attention safety) ─────────────────────────

const EN_ABBR_RE =
  /\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|vs|etc|e\.g|i\.e|Fig|No|Vol|approx|Inc|Ltd|U\.S|U\.K)\.$/i;
const EN_DECIMAL_OR_VER_RE = /\d+\.\d*$/;

/**
 * Split English prose into MarianMT-safe sentence/clause chunks without breaking
 * common abbreviations (`e.g.`, `Dr.`), decimals (`3.14`), or URLs (`https://...`).
 */
export function splitEnglishSentences(text, { maxChars = 280 } = {}) {
  const clean = String(text ?? "").replace(/\r\n?/g, "\n").trim();
  if (!clean) return [];

  const paragraphs = clean
    .split(/\n+/)
    .map((p) => p.trim())
    .filter(Boolean);

  const rawSentences = [];
  for (const para of paragraphs) {
    let buf = "";
    for (let i = 0; i < para.length; i++) {
      const ch = para[i];
      buf += ch;
      if (ch === "." || ch === "!" || ch === "?") {
        const next = para[i + 1] ?? "";
        const isWhitespaceOrEnd = !next || /\s/.test(next) || /["'”’)\]]/.test(next);
        if (!isWhitespaceOrEnd) continue;
        if (ch === "." && (EN_ABBR_RE.test(buf) || EN_DECIMAL_OR_VER_RE.test(buf))) {
          continue;
        }
        while (i + 1 < para.length && /["'”’)\]]/.test(para[i + 1])) {
          i++;
          buf += para[i];
        }
        const trimmed = buf.trim();
        if (trimmed) rawSentences.push(trimmed);
        buf = "";
      }
    }
    const tail = buf.trim();
    if (tail) rawSentences.push(tail);
  }

  const out = [];
  for (const sent of rawSentences) {
    if (sent.length <= maxChars) {
      out.push(sent);
      continue;
    }
    const parts = sent.split(/(\s+)/);
    let line = "";
    for (const part of parts) {
      if ((line + part).length <= maxChars) {
        line += part;
      } else {
        if (line.trim()) out.push(line.trim());
        if (part.length > maxChars) {
          for (let k = 0; k < part.length; k += maxChars) {
            const chunk = part.slice(k, k + maxChars).trim();
            if (chunk) out.push(chunk);
          }
          line = "";
        } else {
          line = part.trimStart();
        }
      }
      if (line.length >= Math.floor(maxChars * 0.7) && /[,;:—]$/.test(line)) {
        out.push(line.trim());
        line = "";
      }
    }
    if (line.trim()) out.push(line.trim());
  }

  return out;
}

// ── Arabic Output Script & Bidi Analyzer ──────────────────────────────────────

const ARABIC_LETTER_RE = /[\u0621-\u064A\u0671-\u06D3]/g;
const TASHKEEL_RE = /[\u064B-\u065F\u0670\u06D6-\u06ED]/g;
const ALEF_HAMZA_RE = /[أإآٱ]/g;
const TA_MARBUTA_RE = /ة/g;
const EASTERN_DIGIT_RE = /[\u0660-\u0669]/g;
const WESTERN_DIGIT_RE = /[0-9]/g;
const LATIN_LETTER_RE = /[A-Za-z]/g;

/**
 * Inspect generated Arabic output (or mixed bidi text) for Arabic script coverage,
 * Alef-Hamza/Ta-Marbuta morphology, tashkeel marks, numerals, and Latin pass-throughs.
 */
export function analyzeArabicOutput(text) {
  const src = String(text ?? "");
  const totalChars = [...src].length;
  const arabicCount = (src.match(ARABIC_LETTER_RE) || []).length;
  const tashkeelCount = (src.match(TASHKEEL_RE) || []).length;
  const alefHamzaCount = (src.match(ALEF_HAMZA_RE) || []).length;
  const taMarbutaCount = (src.match(TA_MARBUTA_RE) || []).length;
  const easternDigitCount = (src.match(EASTERN_DIGIT_RE) || []).length;
  const westernDigitCount = (src.match(WESTERN_DIGIT_RE) || []).length;
  const latinCount = (src.match(LATIN_LETTER_RE) || []).length;
  const words = src.trim() ? src.trim().split(/\s+/).filter(Boolean).length : 0;
  const bidiMixed = arabicCount > 0 && (latinCount > 0 || westernDigitCount > 0);
  const arabicRatio = totalChars > 0 ? Math.round((arabicCount / totalChars) * 1000) / 1000 : 0;

  let scriptHint = "Empty";
  if (totalChars > 0) {
    if (arabicCount === 0 && latinCount > 0) {
      scriptHint = "LTR Latin (No Arabic)";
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
    alefHamzaCount,
    taMarbutaCount,
    easternDigitCount,
    westernDigitCount,
    latinCount,
    bidiMixed,
    arabicRatio,
    scriptHint,
  };
}

// ── SentencePiece Subword & Fertility Diagnostics ─────────────────────────────

/**
 * Summarize MarianTokenizer SentencePiece source pieces (including `>>id<<` control tags).
 */
export function summarizeSentencePieceTokens(tokenEntries, sourceText) {
  const entries = Array.isArray(tokenEntries) ? tokenEntries : [];
  let specialCount = 0;
  let unkCount = 0;
  let controlTagCount = 0;
  let wordStartCount = 0;

  const pieces = entries.map((t) => {
    const piece = String(t?.piece ?? "");
    const id = Number(t?.id);
    const isControlTag = /^>>[A-Za-z0-9_+-]+<<$/.test(piece);
    const isSpecial = piece === "</s>" || piece === "<pad>" || piece === "<unk>" ||
      isControlTag || id === EOS_TOKEN_ID || id === PAD_TOKEN_ID;
    const isUnk = piece === "<unk>";
    if (isControlTag) controlTagCount += 1;
    if (isSpecial) specialCount += 1;
    if (isUnk) unkCount += 1;
    if (!isSpecial && piece.startsWith("▁")) wordStartCount += 1;
    return {
      id: Number.isFinite(id) ? id : -1,
      piece,
      isSpecial,
      isControlTag,
      isUnk,
      isWordStart: !isSpecial && piece.startsWith("▁"),
    };
  });

  const contentCount = Math.max(0, pieces.length - specialCount);
  const cleanSrc = String(sourceText ?? "").replace(TARGET_TAG_PREFIX_RE, "").trim();
  const srcWords = cleanSrc ? cleanSrc.split(/\s+/).filter(Boolean).length : 0;
  const fertility = srcWords > 0 ? Math.round((contentCount / srcWords) * 100) / 100 : 0;

  return {
    pieces,
    totalCount: pieces.length,
    contentCount,
    specialCount,
    controlTagCount,
    unkCount,
    wordStartCount,
    srcWords,
    fertility,
  };
}

// ── Translation Metrics & Bilingual Word Diff ─────────────────────────────────

export function computeTranslationMetrics(
  { source, translation, inTokens = 0, outTokens = 0, ms = 0 },
) {
  const cleanSrc = String(source ?? "").replace(TARGET_TAG_PREFIX_RE, "").trim();
  const srcChars = [...cleanSrc].length;
  const tgtText = String(translation ?? "").trim();
  const tgtChars = [...tgtText].length;
  const srcWords = cleanSrc ? cleanSrc.split(/\s+/).filter(Boolean).length : 0;
  const tgtWords = tgtText ? tgtText.split(/\s+/).filter(Boolean).length : 0;
  const safeMs = Math.max(0.1, Number(ms) || 0);
  const tokensPerSec = outTokens > 0 ? Math.round((outTokens / (safeMs / 1000)) * 10) / 10 : 0;
  const tokenRatio = inTokens > 0 ? Math.round((outTokens / inTokens) * 100) / 100 : 0;
  const fertility = srcWords > 0 && inTokens > 0
    ? Math.round((inTokens / srcWords) * 100) / 100
    : 0;
  const charExpansionPct = srcChars > 0
    ? Math.round(((tgtChars - srcChars) / srcChars) * 1000) / 10
    : 0;

  return {
    srcChars,
    tgtChars,
    srcWords,
    tgtWords,
    inTokens,
    outTokens,
    tokenRatio,
    fertility,
    charExpansionPct,
    tokensPerSec,
    ms: Math.round(Number(ms) || 0),
    arabic: analyzeArabicOutput(tgtText),
  };
}

/**
 * Deterministic word-level LCS diff supporting both Latin (EN) and Arabic (AR) tokens.
 */
export function computeWordDiff(textA, textB) {
  const tokenize = (s) =>
    String(s ?? "")
      .trim()
      .split(/\s+/)
      .filter(Boolean);
  const norm = (w) =>
    w
      .toLowerCase()
      .replace(/[\u064B-\u065F\u0670]/g, "")
      .replace(/^[^\p{L}\p{N}]+|[^\p{L}\p{N}]+$/gu, "");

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

// ── Round-Trip Verification Metrics (BLEU-4, chrF, Numeric Parity) ────────────

function extractDigitsList(text) {
  const normalized = String(text ?? "").replace(/[٠-٩]/g, (d) => String("٠١٢٣٤٥٦٧٨٩".indexOf(d)));
  return normalized.match(/\d+(?:[.,]\d+)?/g) || [];
}

function computeNgramPrecision(refTokens, hypTokens, maxN = 4) {
  if (!hypTokens.length || !refTokens.length) return 0;
  let logSum = 0;
  let used = 0;
  for (let n = 1; n <= maxN; n++) {
    const refCounts = new Map();
    for (let i = 0; i <= refTokens.length - n; i++) {
      const g = refTokens.slice(i, i + n).join("\u0001");
      refCounts.set(g, (refCounts.get(g) || 0) + 1);
    }
    let clipped = 0;
    let total = 0;
    const hypCounts = new Map();
    for (let i = 0; i <= hypTokens.length - n; i++) {
      const g = hypTokens.slice(i, i + n).join("\u0001");
      hypCounts.set(g, (hypCounts.get(g) || 0) + 1);
      total++;
    }
    for (const [g, c] of hypCounts) {
      clipped += Math.min(c, refCounts.get(g) || 0);
    }
    // Add-1 smoothing for n > 1 (Chen & Cherry smoothing1)
    const p = total > 0 ? (n === 1 ? clipped / total : (clipped + 1) / (total + 1)) : 0;
    if (p <= 0) return 0;
    logSum += Math.log(p);
    used++;
  }
  const bp = hypTokens.length >= refTokens.length
    ? 1
    : Math.exp(1 - refTokens.length / Math.max(1, hypTokens.length));
  return bp * Math.exp(logSum / Math.max(1, used));
}

function computeChrFScore(refText, hypText, maxN = 6, beta = 2) {
  const ref = String(refText ?? "").replace(/\s+/g, "");
  const hyp = String(hypText ?? "").replace(/\s+/g, "");
  if (!ref || !hyp) return 0;
  let fSum = 0;
  let orders = 0;
  for (let n = 1; n <= maxN; n++) {
    if (ref.length < n || hyp.length < n) continue;
    const rMap = new Map();
    for (let i = 0; i <= ref.length - n; i++) {
      const g = ref.slice(i, i + n);
      rMap.set(g, (rMap.get(g) || 0) + 1);
    }
    const hMap = new Map();
    for (let i = 0; i <= hyp.length - n; i++) {
      const g = hyp.slice(i, i + n);
      hMap.set(g, (hMap.get(g) || 0) + 1);
    }
    let matches = 0;
    for (const [g, c] of hMap) {
      matches += Math.min(c, rMap.get(g) || 0);
    }
    const prec = matches / Math.max(1, hyp.length - n + 1);
    const rec = matches / Math.max(1, ref.length - n + 1);
    const b2 = beta * beta;
    const f = prec + rec > 0 ? ((1 + b2) * prec * rec) / (b2 * prec + rec) : 0;
    fSum += f;
    orders++;
  }
  return orders > 0 ? fSum / orders : 0;
}

/**
 * Evaluate EN → AR → EN round-trip semantic preservation, Arabic script sanity, and numeric parity.
 */
export function computeRoundTripMetrics(sourceEn, arabicText, backEn) {
  const normTok = (s) =>
    String(s ?? "")
      .toLowerCase()
      .replace(/[^\p{L}\p{N}\s]/gu, " ")
      .split(/\s+/)
      .filter(Boolean);

  const refTokens = normTok(sourceEn);
  const hypTokens = normTok(backEn);
  const diff = computeWordDiff(sourceEn, backEn);
  const bleuPct = Math.round(computeNgramPrecision(refTokens, hypTokens, 4) * 1000) / 10;
  const chrfPct =
    Math.round(computeChrFScore(sourceEn.toLowerCase(), backEn.toLowerCase()) * 1000) / 10;
  const wordOverlapPct = Math.round(diff.overlapRatio * 1000) / 10;

  const srcNums = extractDigitsList(sourceEn);
  const backNums = extractDigitsList(backEn);
  const backSet = new Set(backNums);
  const preservedNums = srcNums.filter((n) => backSet.has(n));
  const preservedPct = srcNums.length > 0
    ? Math.round((preservedNums.length / srcNums.length) * 100)
    : 100;

  const arInfo = analyzeArabicOutput(arabicText);
  let verdict = "drifted";
  if (arInfo.arabicCount === 0) {
    verdict = "script-missing";
  } else if (chrfPct >= 62 || wordOverlapPct >= 65) {
    verdict = "faithful";
  } else if (chrfPct >= 42 || wordOverlapPct >= 40) {
    verdict = "moderate";
  }

  return {
    bleuPct,
    chrfPct,
    wordOverlapPct,
    arabicLetters: arInfo.arabicCount,
    arabicRatio: arInfo.arabicRatio,
    numericParity: {
      source: srcNums,
      back: backNums,
      preservedPct,
    },
    driftDiff: diff,
    verdict,
  };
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
 * so translated cue text can never forge SubRip headers or split cues.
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
        const arBody = sanitizeSrtText(cue.translation || "");
        const srcBody = sanitizeSrtText(cue.sourceText || "");
        const body = bilingual
          ? arBody && srcBody ? `${arBody}\n${srcBody}` : arBody || srcBody
          : arBody;
        return `${num}\n${timing}\n${body}`;
      })
      .join("\n\n") + "\n"
  );
}

// ── RFC 4180 CSV & i18n JSON Parsers + OWASP Formula-Safe Exporters ──────────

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

  // Auto-select the most likely English prose column.
  let defaultTextCol = headers[0];
  const named = headers.find((h) =>
    /english|en_|source|text|title|copy|label|summary|body|msg/i.test(h)
  );
  if (named) {
    defaultTextCol = named;
  } else {
    let bestScore = -1;
    for (const h of headers) {
      let score = 0;
      for (const r of rows) {
        const v = r[h] || "";
        score += (v.match(/[A-Za-z]/g) || []).length + (v.includes(" ") ? 5 : 0);
      }
      if (score > bestScore) {
        bestScore = score;
        defaultTextCol = h;
      }
    }
  }

  return { headers, rows, delimiter, defaultTextCol };
}

export function parseI18nJson(rawText) {
  let parsed;
  try {
    parsed = JSON.parse(String(rawText ?? ""));
  } catch (err) {
    throw new Error(`Invalid JSON: ${err?.message || err}`);
  }
  if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
    throw new Error("i18n JSON must be a flat object mapping string keys to English strings.");
  }
  const entries = [];
  for (const [key, val] of Object.entries(parsed)) {
    if (typeof val !== "string" || !val.trim()) continue;
    entries.push({ key, sourceText: val.trim() });
  }
  if (entries.length === 0) {
    throw new Error("i18n JSON has no non-empty string values to localize.");
  }
  return entries;
}

export function formatI18nArabicBundle(items) {
  const out = {};
  for (const it of Array.isArray(items) ? items : []) {
    if (it.key) out[it.key] = it.translation ?? "";
  }
  return JSON.stringify(out, null, 2) + "\n";
}

/**
 * Formula-injection-safe RFC 4180 CSV cell encoding (OWASP CSV Injection defense).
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
 * Format translated SRT, i18n JSON, or CSV rows into formula-safe RFC 4180 CSV.
 * Always emits an explicit header line even when `items` is empty (0 rows).
 */
export function formatBatchCsv(mode, items, headers = []) {
  const safeItems = Array.isArray(items) ? items : [];
  if (mode === "srt") {
    const cols = [
      "cue_index",
      "timing",
      "en_source",
      "ar_translation",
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

  if (mode === "json") {
    const cols = ["i18n_key", "en_source", "ar_translation", "in_tokens", "out_tokens", "ms"];
    const lines = [cols.map(escapeCsvCell).join(",")];
    for (const it of safeItems) {
      lines.push(
        [
          it.key ?? it.index,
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
  const outHeaders = [...baseHeaders, "ar_translation", "in_tokens", "out_tokens", "ms"];
  const lines = [outHeaders.map(escapeCsvCell).join(",")];
  for (const it of safeItems) {
    const vals = baseHeaders.map((h) => it.row?.[h] ?? "");
    vals.push(it.translation ?? "", it.inTokens ?? "", it.outTokens ?? "", it.ms ?? "");
    lines.push(vals.map(escapeCsvCell).join(","));
  }
  return lines.join("\r\n") + "\r\n";
}

export function formatTranslationJson({
  route,
  mode,
  targetTag = DEFAULT_TARGET_TAG,
  items,
  stats,
  numBeams,
  maxNewTokens,
}) {
  return (
    JSON.stringify(
      {
        upstreamModel: UPSTREAM_REPO,
        onnxRepo: MODEL_REPO,
        license: LICENSE_NAME,
        task: PIPELINE_TASK,
        backend: DEVICE,
        dtype: WASM_DTYPE,
        targetTag,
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

export function formatRoundTripCsv(rows) {
  const cols = [
    "preset_id",
    "en_source",
    "ar_translation",
    "en_back_translation",
    "word_overlap_pct",
    "bleu_pct",
    "chrf_pct",
    "arabic_letters",
    "numeric_preserved_pct",
    "stage1_ms",
    "stage2_ms",
    "verdict",
  ];
  const lines = [cols.map(escapeCsvCell).join(",")];
  for (const r of Array.isArray(rows) ? rows : []) {
    lines.push(
      [
        r.presetId ?? "",
        r.sourceText ?? "",
        r.arabicText ?? "",
        r.backText ?? "",
        r.metrics?.wordOverlapPct ?? "",
        r.metrics?.bleuPct ?? "",
        r.metrics?.chrfPct ?? "",
        r.metrics?.arabicLetters ?? "",
        r.metrics?.numericParity?.preservedPct ?? "",
        r.stage1Ms ?? "",
        r.stage2Ms ?? "",
        r.metrics?.verdict ?? "",
      ]
        .map(escapeCsvCell)
        .join(","),
    );
  }
  return lines.join("\r\n") + "\r\n";
}

export function formatRoundTripJson(payload) {
  return (
    JSON.stringify(
      {
        upstreamModel: UPSTREAM_REPO,
        onnxRepo: MODEL_REPO,
        license: LICENSE_NAME,
        stage2UpstreamModel: STAGE2_UPSTREAM_REPO,
        stage2OnnxRepo: STAGE2_MODEL_REPO,
        stage2License: STAGE2_LICENSE,
        ...payload,
      },
      null,
      2,
    ) + "\n"
  );
}

// ── Curated Presets Across All 5 Routes ───────────────────────────────────────

export const OVERVIEW_PRESETS = [
  {
    id: "browser-ai-privacy",
    title: "Browser AI & Privacy",
    sub: "MSA · WebAssembly · local",
    text:
      "Artificial intelligence models can now run directly inside the web browser without sending data to cloud servers. This architecture protects user privacy and reduces latency across every device.",
  },
  {
    id: "airport-transit",
    title: "Airport & Travel Gate",
    sub: "Concierge · numbers & time",
    text:
      "Welcome to King Khalid International Airport. Please proceed to Gate 14 thirty minutes before departure, and collect your boarding pass at the self-service kiosk in Hall 2.",
  },
  {
    id: "bidi-changelog",
    title: "Bidi Software Release",
    sub: "Mixed LTR acronyms & versions",
    text:
      "The WebGPU v2.4 update improves TLS 1.3 security, reduces memory usage by 35%, and adds offline Arabic localization via OPFS cache.",
  },
  {
    id: "ecommerce-copy",
    title: "Product Launch Notice",
    sub: "Commercial MSA copy",
    text:
      "Your order has been confirmed and will arrive within two business days. You can track the shipment status anytime from your account settings.",
  },
  {
    id: "civic-weather",
    title: "Weather & Civic Dispatch",
    sub: "Formal news style",
    text:
      "Solar energy projects expanded rapidly this year across Cairo and Riyadh, creating thousands of engineering jobs and lowering electricity costs.",
  },
];

export const BASICS_PRESETS = [
  {
    id: "svo-to-vso",
    title: "SVO → VSO Clause Order",
    sub: "Beam 1 vs Beam 4 fluency",
    text:
      "Engineers at the annual conference discussed practical ways to accelerate real-time translation on mobile devices.",
  },
  {
    id: "complex-subordinate",
    title: "Relative Clause & Agreement",
    sub: "Gender/number agreement",
    text:
      "Although the two hospitals opened new clinics last month, patients still requested faster digital appointment scheduling.",
  },
  {
    id: "policy-announcement",
    title: "Formal Policy Statement",
    sub: "Nominal vs verbal MSA",
    text:
      "The committee emphasized that transparent open-source benchmarks help developers evaluate model quality fairly.",
  },
  {
    id: "short-imperative",
    title: "Concise UI Instruction",
    sub: "Short-sequence decoding",
    text: "Save your recovery code in a secure offline folder before closing this browser tab.",
  },
];

export const BASICS_ABLATION_PRESETS = [
  {
    id: "bidi-acronyms-numbers",
    label: "Bidi Numbers & Acronyms",
    note:
      "Contrast pure English prose (Arm A) against the same sentence carrying LTR acronyms, decimal versions, and percentages (Arm B) to measure SentencePiece token expansion and RTL bidi preservation.",
    labelA: "Plain English Baseline",
    labelB: "Bidi Mixed Numbers & Acronyms",
    textA:
      "The mobile application upgraded its security protocol and reduced download size by a third in the latest release.",
    textB:
      "The iOS/Android app v4.2 upgraded TLS 1.3 over HTTPS and cut WASM size by 33.5% in 2026.",
    mode: "paired-bidi",
  },
  {
    id: "control-tag-ablation",
    label: ">>ara<< Tag vs Untagged",
    note:
      "Helsinki-NLP/opus-mt-en-ar ships target control token >>ara<< (#4). Omitting >>ara<< can shift lexical choices (e.g. 'intelligence' -> 'الاستخبارات' spy intelligence instead of 'الذكاء' AI).",
    labelA: "With >>ara<< (#4) Control Tag",
    labelB: "Untagged (No >>id<< Prefix)",
    textA:
      "Artificial intelligence models can now run directly inside the web browser without sending data to cloud servers.",
    textB:
      "Artificial intelligence models can now run directly inside the web browser without sending data to cloud servers.",
    tagA: ">>ara<<",
    tagB: "",
    mode: "tag-ablation",
  },
  {
    id: "units-dates-bidi",
    label: "Dates, Units & Endpoints",
    note:
      "Probe how MarianMT transfers ISO dates (2026-11-29), megabyte sizes (117.6 MB), and Latin endpoint paths inside RTL Arabic sentences.",
    labelA: "Written-Out Quantities",
    labelB: "ISO Date + MB Units + Path",
    textA:
      "The November update lowered model weight to roughly one hundred eighteen megabytes on desktop browsers.",
    textB: "On 2026-11-29, the /models/opus-mt-en-ar/ build weighed 117.60 MB on CPU WASM q8.",
    mode: "paired-bidi",
  },
];

export const PRACTICAL_CSV_SAMPLE = `key,screen,en_copy,max_chars
auth_login,SignIn,"Sign in to your workspace using a passkey or security key.",64
billing_retry,Billing,"Your card payment was declined. Please update your billing details.",72
offline_ready,Sync,"All documents are cached locally and ready for offline editing.",68
export_done,Export,"Your encrypted backup archive has been saved to Downloads.",64
delete_confirm,Settings,"Are you sure you want to remove this device from your account?",72`;

export const PRACTICAL_SRT_SAMPLE = `1
00:00:01,000 --> 00:00:04,200
Welcome to the local Web AI developer workshop.

2
00:00:04,500 --> 00:00:08,100
Today we run English-to-Arabic translation directly in the browser.

3
00:00:08,400 --> 00:00:12,000
No user text or private files ever leave your device.

4
00:00:12,300 --> 00:00:16,100
SentencePiece splits English words into 62,802 subword tokens.

5
00:00:16,400 --> 00:00:20,200
Right-to-left Arabic output streams cleanly off the main thread.`;

export const PRACTICAL_JSON_SAMPLE = `{
  "nav.home": "All models",
  "nav.settings": "Account settings",
  "cta.download": "Download offline pack",
  "cta.cancel": "Cancel translation",
  "status.saved": "Changes saved locally to your device.",
  "error.network": "Network connection lost. Cached models still work offline.",
  "billing.invoice": "Download monthly PDF invoice",
  "privacy.banner": "Zero telemetry leaves your browser."
}`;

export const WILD_STRESS_CASES = [
  {
    id: "idioms-figurative",
    title: "English Idioms & Metaphors",
    sub: "Literal vs idiomatic transfer",
    expectation:
      "Watch whether MarianMT translates English idioms literally word-for-word or finds an Arabic paraphrase.",
    text:
      "Let's not beat around the bush: our team bit the bullet, burned the midnight oil, and hit the nail on the head before launch.",
    maxNewTokens: 160,
  },
  {
    id: "negation-scope",
    title: "Negation & Conditional Scope",
    sub: "never / unless / do not",
    expectation:
      "Nested negations ('never ... unless ... do not') often reveal polarity flips or dropped negative particles (لا / لن / لم).",
    text:
      "Never disable disk encryption unless the administrator explicitly approves it, and do not store unencrypted keys in browser cookies.",
    maxNewTokens: 160,
  },
  {
    id: "rtl-technical-bidi",
    title: "RTL Technical Bidi (URLs, Units, Dates)",
    sub: "URL + ISO date + 117.60 MB",
    expectation:
      "Inspect how URLs, ISO dates, units (117.60 MB), and proper nouns embed inside Arabic RTL text without corrupting digits.",
    text:
      "Download Xenova/opus-mt-en-ar (117.60 MB q8) from https://huggingface.co/Xenova/opus-mt-en-ar before 2026-11-29 at 09:30 UTC.",
    maxNewTokens: 160,
  },
  {
    id: "homographs-polysemy",
    title: "Homographs & Lexical Ambiguity",
    sub: "bank · spring · address · seal",
    expectation:
      "Same English spelling, distinct senses: financial bank vs river bank, metal spring vs season, street address vs speech.",
    text:
      "The bank clerk walked along the river bank to address the mailing address problem before the broken spring delayed the spring launch.",
    maxNewTokens: 160,
  },
  {
    id: "truncation-budget",
    title: "Long-Form & Token Budget Truncation",
    sub: "120+ words vs max_new_tokens",
    expectation:
      "Set a tight max_new_tokens budget (e.g. 24–48 below) or run this multi-clause paragraph to observe honest output truncation.",
    text:
      "Modern client-side neural machine translation pipelines combine a six-layer encoder, a six-layer autoregressive decoder with key-value caching, a shared sixty-two-thousand-token SentencePiece vocabulary, and strict browser sandbox memory limits. When input paragraphs exceed a tight token generation budget, the decoder halts cleanly at max_new_tokens rather than inventing end-of-sentence punctuation, demonstrating why sentence segmentation and honest truncation telemetry matter in production localization tools.",
    maxNewTokens: 48,
  },
];

export const MULTI_MODEL_PRESETS = [
  {
    id: "privacy-architecture",
    label: "Browser AI Privacy",
    text:
      "Artificial intelligence models now run inside the browser using WebAssembly without sending private files to cloud servers.",
  },
  {
    id: "airport-gate",
    label: "Airport Gate 14",
    text: "Please proceed to Gate 14 thirty minutes before departure and keep your passport ready.",
  },
  {
    id: "medical-clinic",
    label: "Clinic Appointment",
    text:
      "The patient has an appointment on Tuesday morning at 10:30 to review the laboratory test results.",
  },
  {
    id: "payment-alert",
    label: "Billing Alert",
    text:
      "Your subscription payment of 49 dollars was declined twice today. Please update your payment card.",
  },
  {
    id: "solar-energy",
    label: "Solar Grid Expansion",
    text:
      "New solar power plants in Cairo and Riyadh will supply clean electricity to more than 250,000 homes.",
  },
];
