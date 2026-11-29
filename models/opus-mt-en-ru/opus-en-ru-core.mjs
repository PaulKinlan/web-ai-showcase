// Pure, zero-DOM core logic for Helsinki-NLP/opus-mt-en-ru (Xenova/opus-mt-en-ru, Apache-2.0):
//   - Canonical model metadata (encoder 51.63 MB + decoder_merged 58.93 MB = 110.56 MB q8 WASM)
//   - Multi-model Stage 2 metadata (Xenova/opus-mt-ru-en, 110.56 MB q8 WASM, CC-BY-4.0, ~221 MB total)
//   - English & Russian Cyrillic script/UTF-8 byte analytics, SentencePiece fertility & throughput metrics
//   - English sentence segmentation preserving abbreviations, initials, decimals, and closing quotes
//   - Unicode-aware deterministic LCS word-level diffing & Russian Вы/ты register + round-trip audit
//   - Verbatim-timestamp .SRT parser & lossless sanitized .SRT formatter (collapses /-{2,}>/g & blank lines)
//   - Ragged-safe RFC 4180 CSV/TSV parser (with English-column auto-detection) & OWASP formula-safe CSV
//   - Snapshot-aligned i18n JSON (with upstreamModel:) and bilingual TXT exports
//   - Curated presets across all 5 routes (Overview, Basics, Practical, Wild, Multi-model)

export const SLUG = "opus-mt-en-ru";
export const UPSTREAM_MODEL = "Helsinki-NLP/opus-mt-en-ru";
export const ONNX_REPO = "Xenova/opus-mt-en-ru";
export const TASK = "translation";
export const DTYPE = "q8";
export const DEVICE = "wasm";
export const RUNTIME = "transformers.js";
export const LICENSE_NAME = "Apache-2.0";
export const LICENSE_URL = "https://www.apache.org/licenses/LICENSE-2.0";

export const ENCODER_FILE = "onnx/encoder_model_quantized.onnx";
export const DECODER_FILE = "onnx/decoder_model_merged_quantized.onnx";
export const ENCODER_BYTES = 51628446; // 51.63 MB
export const DECODER_BYTES = 58931576; // 58.93 MB
export const MODEL_TOTAL_BYTES = ENCODER_BYTES + DECODER_BYTES; // 110,560,022 B = 110.56 MB
export const MODEL_SIZE_MB = Number((MODEL_TOTAL_BYTES / 1e6).toFixed(2)); // 110.56
export const MODEL_VOCAB_SIZE = 62518;
export const MODEL_MAX_LENGTH = 512;

export const STAGE2_UPSTREAM_MODEL = "Helsinki-NLP/opus-mt-ru-en";
export const STAGE2_ONNX_REPO = "Xenova/opus-mt-ru-en";
export const STAGE2_BYTES = 110560022; // 51,628,446 + 58,931,576 = 110.56 MB
export const STAGE2_SIZE_MB = Number((STAGE2_BYTES / 1e6).toFixed(2)); // 110.56
export const STAGE2_LICENSE = "CC-BY-4.0";
export const STAGE2_LICENSE_URL = "https://creativecommons.org/licenses/by/4.0/";
export const COMBINED_MULTI_MB = Number(((MODEL_TOTAL_BYTES + STAGE2_BYTES) / 1e6).toFixed(2)); // 221.12

const ENGLISH_ABBREV_RE =
  /(?:^|[\s(“"'(])(?:dr|mr|mrs|ms|prof|sr|jr|st|vs|v|e\.g|i\.e|etc|fig|no|vol|inc|ltd|corp|u\.s|u\.k|approx|dept|est|min|max)\.?$/i;

const UTF8_ENCODER = new TextEncoder();

export function utf8ByteLength(text) {
  return UTF8_ENCODER.encode(String(text ?? "")).length;
}

/**
 * Analyze script & UTF-8 byte composition of English / mixed input text.
 */
export function analyzeEnglishText(rawText) {
  const text = String(rawText ?? "");
  let latinCount = 0;
  let cyrillicCount = 0;
  let digitCount = 0;
  let punctCount = 0;

  for (const ch of text) {
    if (/[A-Za-z]/.test(ch)) {
      latinCount += 1;
    } else if (/\p{Script=Cyrillic}/u.test(ch)) {
      cyrillicCount += 1;
    } else if (/[0-9]/.test(ch)) {
      digitCount += 1;
    } else if (/[^\s]/.test(ch)) {
      punctCount += 1;
    }
  }

  const words = text.trim() ? text.trim().split(/\s+/).filter(Boolean) : [];
  let scriptHint = "No text detected";
  if (latinCount > 0 && cyrillicCount > 0) {
    scriptHint = "English (Latin) + Cyrillic";
  } else if (latinCount > 0) {
    scriptHint = "English (Latin)";
  } else if (cyrillicCount > 0) {
    scriptHint = "Cyrillic (non-English source)";
  } else if (digitCount > 0) {
    scriptHint = "Numeric / Symbols";
  }

  return {
    totalChars: [...text].length,
    nonSpaceChars: [...text.replace(/\s+/g, "")].length,
    utf8Bytes: utf8ByteLength(text),
    wordCount: words.length,
    latinCount,
    cyrillicCount,
    digitCount,
    punctCount,
    scriptHint,
  };
}

/**
 * Analyze Cyrillic density and UTF-8 byte/char characteristics of Russian output text.
 */
export function analyzeRussianOutput(rawText) {
  const text = String(rawText ?? "");
  let cyrillicCount = 0;
  let yoCount = 0;
  let latinCount = 0;
  let digitCount = 0;

  for (const ch of text) {
    if (/\p{Script=Cyrillic}/u.test(ch)) {
      cyrillicCount += 1;
      if (ch === "ё" || ch === "Ё") yoCount += 1;
    } else if (/[A-Za-z]/.test(ch)) {
      latinCount += 1;
    } else if (/[0-9]/.test(ch)) {
      digitCount += 1;
    }
  }

  const chars = [...text];
  const utf8Bytes = utf8ByteLength(text);
  const words = text.trim() ? text.trim().split(/\s+/).filter(Boolean) : [];
  const bytesPerChar = chars.length > 0 ? Math.round((utf8Bytes / chars.length) * 100) / 100 : 0;

  return {
    totalChars: chars.length,
    utf8Bytes,
    bytesPerChar,
    wordCount: words.length,
    cyrillicCount,
    yoCount,
    latinCount,
    digitCount,
  };
}

/**
 * Segment English prose into sentence-sized chunks under MarianMT's 512-token window.
 * Preserves English abbreviations (Dr., e.g., i.e., vs.), initials, decimals, and closing quotes.
 */
export function splitEnglishSentences(rawText, { maxChars = 260 } = {}) {
  const normalized = String(rawText ?? "").replace(/\r\n?/g, "\n").trim();
  if (!normalized) return [];
  const cap = Math.max(48, Math.floor(Number(maxChars) || 260));

  const paragraphs = normalized
    .split(/\n+/)
    .map((p) => p.trim())
    .filter(Boolean);

  const out = [];
  for (const para of paragraphs) {
    const rawParts = [];
    let buf = "";
    const chars = [...para];

    for (let i = 0; i < chars.length; i++) {
      const ch = chars[i];
      buf += ch;

      if (ch === "." || ch === "!" || ch === "?" || ch === "…") {
        while (i + 1 < chars.length && /[.!?…]/.test(chars[i + 1])) {
          i += 1;
          buf += chars[i];
        }
        let closing = "";
        let j = i;
        while (j + 1 < chars.length && /[”’"')\]}»]/.test(chars[j + 1])) {
          j += 1;
          closing += chars[j];
        }

        const nextAfterClose = j + 1 < chars.length ? chars[j + 1] : "";
        const prevChar = i > 0 ? chars[i - 1] : "";
        const isDecimal = ch === "." && /\d/.test(prevChar) && /\d/.test(chars[i + 1] || "");
        const isInitial = ch === "." && /(?:^|\s)[A-Z]$/.test(buf.slice(0, -1));
        const isAbbrev = ch === "." && ENGLISH_ABBREV_RE.test(buf.slice(0, -1));
        const endsBeforeSpaceOrEof = j === chars.length - 1 || /\s/.test(nextAfterClose);
        const atParagraphEnd = j === chars.length - 1;

        const shouldSplit = !isDecimal &&
          endsBeforeSpaceOrEof &&
          (ch !== "." || atParagraphEnd || (!isAbbrev && !isInitial));

        if (shouldSplit) {
          buf += closing;
          i = j;
          const trimmed = buf.trim();
          if (trimmed) rawParts.push(trimmed);
          buf = "";
        }
      }
    }
    if (buf.trim()) rawParts.push(buf.trim());

    for (const part of rawParts) {
      if ([...part].length <= cap) {
        out.push(part);
        continue;
      }
      const clauses = part
        .split(/(?<=[;:—,])\s+/u)
        .map((s) => s.trim())
        .filter(Boolean);
      let chunk = "";
      for (const clause of clauses) {
        if ([...clause].length > cap) {
          if (chunk) {
            out.push(chunk.trim());
            chunk = "";
          }
          const words = clause.split(/\s+/);
          let wBuf = "";
          for (const w of words) {
            if ([...w].length > cap) {
              if (wBuf) {
                out.push(wBuf.trim());
                wBuf = "";
              }
              const wArr = [...w];
              for (let k = 0; k < wArr.length; k += cap) {
                out.push(wArr.slice(k, k + cap).join(""));
              }
              continue;
            }
            if (wBuf && [...wBuf].length + 1 + [...w].length > cap) {
              out.push(wBuf.trim());
              wBuf = w;
            } else {
              wBuf = wBuf ? `${wBuf} ${w}` : w;
            }
          }
          if (wBuf.trim()) out.push(wBuf.trim());
          continue;
        }
        if (chunk && [...chunk].length + 1 + [...clause].length > cap) {
          out.push(chunk.trim());
          chunk = clause;
        } else {
          chunk = chunk ? `${chunk} ${clause}` : clause;
        }
      }
      if (chunk.trim()) out.push(chunk.trim());
    }
  }
  return out;
}

/**
 * Compute live translation throughput, SentencePiece subword fertility, and Cyrillic UTF-8 byte expansion.
 */
export function computeTranslationMetrics({
  source,
  translation,
  inTokens = 0,
  outTokens = 0,
  ms = 0,
}) {
  const srcText = String(source ?? "").trim();
  const tgtText = String(translation ?? "").trim();
  const srcChars = [...srcText].length;
  const tgtChars = [...tgtText].length;
  const srcBytes = utf8ByteLength(srcText);
  const tgtBytes = utf8ByteLength(tgtText);
  const srcWords = srcText ? srcText.split(/\s+/).filter(Boolean).length : 0;
  const ruWords = tgtText ? tgtText.split(/\s+/).filter(Boolean).length : 0;
  const safeMs = Math.max(0.1, Number(ms) || 0);
  const validIn = Number.isFinite(inTokens) ? Math.max(0, inTokens) : 0;
  const validOut = Number.isFinite(outTokens) ? Math.max(0, outTokens) : 0;

  const tokensPerSec = validOut > 0 && Number.isFinite(ms) && ms > 0
    ? Math.round((validOut / (safeMs / 1000)) * 10) / 10
    : 0;
  const fertility = srcWords > 0 && validIn > 0 ? Math.round((validIn / srcWords) * 100) / 100 : 0;
  const ruFertility = ruWords > 0 && validOut > 0
    ? Math.round((validOut / ruWords) * 100) / 100
    : 0;
  const tokenRatio = validIn > 0 ? Math.round((validOut / validIn) * 100) / 100 : 0;
  const charRatio = srcChars > 0 ? Math.round((tgtChars / srcChars) * 100) / 100 : 0;
  const byteRatio = srcBytes > 0 ? Math.round((tgtBytes / srcBytes) * 100) / 100 : 0;
  const charInflationPct = srcChars > 0
    ? Math.round(((tgtChars - srcChars) / srcChars) * 1000) / 10
    : 0;

  return {
    srcChars,
    srcWords,
    srcBytes,
    tgtChars,
    ruWords,
    tgtBytes,
    inTokens: validIn,
    outTokens: validOut,
    fertility,
    ruFertility,
    tokenRatio,
    charRatio,
    byteRatio,
    charInflationPct,
    tokensPerSec,
    ms: Number.isFinite(ms) ? Math.round(ms) : 0,
  };
}

/**
 * Unicode-aware deterministic word-level LCS diff (handles both Latin English and Cyrillic Russian).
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
      matched += 1;
      i += 1;
      j += 1;
    } else if (dp[i + 1][j] >= dp[i][j + 1]) {
      i += 1;
    } else {
      j += 1;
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
 * Inspect Russian translation output for Formal (Вы) vs Informal (ты) register markers.
 */
export function detectRussianRegister(rawText) {
  const text = String(rawText ?? "");
  const words = text
    .toLowerCase()
    .split(/[^а-яёa-z0-9-]+/iu)
    .filter(Boolean);

  const formalSet = new Set([
    "вы",
    "вас",
    "вам",
    "вами",
    "ваш",
    "ваша",
    "ваше",
    "ваши",
    "вашего",
    "вашей",
    "вашему",
    "вашим",
    "ваших",
    "вашу",
    "пожалуйста",
  ]);
  const informalSet = new Set([
    "ты",
    "тебя",
    "тебе",
    "тобой",
    "тобою",
    "твой",
    "твоя",
    "твоё",
    "твое",
    "твои",
    "твоего",
    "твоей",
    "твоему",
    "твоим",
    "твоих",
    "твою",
    "привет",
    "дружище",
    "приятель",
  ]);

  const formalHits = [];
  const informalHits = [];

  for (const w of words) {
    if (formalSet.has(w)) {
      formalHits.push(w);
    } else if (informalSet.has(w)) {
      informalHits.push(w);
    } else if (/(?:ите|ьте|ете|ёте)$/u.test(w) && w.length >= 5) {
      formalHits.push(w);
    } else if (/(?:ешь|ёшь|ишь)$/u.test(w) && w.length >= 4) {
      informalHits.push(w);
    }
  }

  let register = "neutral";
  if (formalHits.length > informalHits.length) register = "formal (Вы)";
  else if (informalHits.length > formalHits.length) register = "informal (ты)";
  else if (formalHits.length > 0 && informalHits.length > 0) register = "mixed (Вы + ты)";

  return {
    register,
    formalHits: [...new Set(formalHits)],
    informalHits: [...new Set(informalHits)],
  };
}

/**
 * Measure UI length inflation % and layout budget risk when translating English strings to Cyrillic.
 */
export function computeUiExpansion(sourceText, russianText, budgetChars = null) {
  const src = String(sourceText ?? "").trim();
  const tgt = String(russianText ?? "").trim();
  const srcChars = [...src].length;
  const tgtChars = [...tgt].length;
  const deltaChars = tgtChars - srcChars;
  const inflationPct = srcChars > 0 ? Math.round((deltaChars / srcChars) * 1000) / 10 : 0;
  const utf8Bytes = utf8ByteLength(tgt);

  let risk = "good";
  let riskLabel = "Fits UI width";
  if (budgetChars && Number.isFinite(Number(budgetChars)) && tgtChars > Number(budgetChars)) {
    risk = "bad";
    riskLabel = `+${tgtChars - Number(budgetChars)} chars over ${budgetChars}-char cap`;
  } else if (inflationPct >= 30) {
    risk = "bad";
    riskLabel = `+${inflationPct.toFixed(1)}% expansion — wrap/clip risk`;
  } else if (inflationPct >= 15) {
    risk = "warn";
    riskLabel = `+${inflationPct.toFixed(1)}% moderate expansion`;
  }

  return {
    srcChars,
    tgtChars,
    deltaChars,
    inflationPct,
    utf8Bytes,
    risk,
    riskLabel,
  };
}

/**
 * Compute live Round-Trip Consistency & Semantic Drift metrics for EN -> RU -> EN back-translation.
 */
export function computeRoundTripAudit(originalEn, russianDraft, backTranslatedEn) {
  const orig = String(originalEn ?? "").trim();
  const ru = String(russianDraft ?? "").trim();
  const back = String(backTranslatedEn ?? "").trim();

  const diff = computeWordDiff(orig, back);
  const normWords = (s) =>
    s
      .toLowerCase()
      .split(/\s+/)
      .map((w) => w.replace(/^[^\p{L}\p{N}]+|[^\p{L}\p{N}]+$/gu, ""))
      .filter(Boolean);

  const wA = normWords(orig);
  const wB = normWords(back);

  const bigrams = (arr) => {
    const set = new Set();
    for (let i = 0; i < arr.length - 1; i++) set.add(`${arr[i]} ${arr[i + 1]}`);
    if (arr.length === 1) set.add(arr[0]);
    return set;
  };
  const bgA = bigrams(wA);
  const bgB = bigrams(wB);
  let bgInter = 0;
  for (const g of bgA) {
    if (bgB.has(g)) bgInter += 1;
  }
  const bgUnion = new Set([...bgA, ...bgB]).size;
  const bigramJaccard = bgUnion > 0 ? Math.round((bgInter / bgUnion) * 1000) / 1000 : 1;

  // Numeric token & negation polarity checks
  const numsA = orig.match(/\d+(?:[.,]\d+)?/g) || [];
  const numsB = back.match(/\d+(?:[.,]\d+)?/g) || [];
  const numbersPreserved = numsA.every((n) => numsB.includes(n));

  const negRe = /\b(not|no|never|without|cannot|can't|won't|don't|doesn't|didn't|neither|nor)\b/gi;
  const negA = (orig.match(negRe) || []).length;
  const negB = (back.match(negRe) || []).length;
  const negationPreserved = (negA === 0 && negB === 0) || (negA > 0 && negB > 0);

  // Composite round-trip consistency score (0..100%)
  const rawScore = 0.65 * diff.overlapRatio + 0.35 * bigramJaccard;
  const penalty = (!numbersPreserved ? 0.15 : 0) + (!negationPreserved ? 0.15 : 0);
  const consistencyPct = Math.max(0, Math.min(100, Math.round((rawScore - penalty) * 1000) / 10));

  let verdict = "High round-trip fidelity";
  let tier = "good";
  if (consistencyPct < 55 || !numbersPreserved || !negationPreserved) {
    verdict = !negationPreserved
      ? "Polarity / negation drift detected"
      : !numbersPreserved
      ? "Numeric value drift detected"
      : "Noticeable semantic drift";
    tier = "bad";
  } else if (consistencyPct < 75) {
    verdict = "Minor lexical paraphrase";
    tier = "warn";
  }

  return {
    diff,
    wordOverlapPct: Math.round(diff.overlapRatio * 1000) / 10,
    bigramJaccardPct: Math.round(bigramJaccard * 1000) / 10,
    numbersPreserved,
    negationPreserved,
    consistencyPct,
    verdict,
    tier,
    ruChars: [...ru].length,
    ruBytes: utf8ByteLength(ru),
    enLengthRatio: orig.length > 0 ? Math.round((back.length / orig.length) * 100) / 100 : 1,
  };
}

// ── SRT Subtitle Parser & Lossless Sanitized Formatter ────────────────────────

const SRT_TIME_RE = /^(\d{2}:\d{2}:\d{2}[,.]\d{3})\s*-->\s*(\d{2}:\d{2}:\d{2}[,.]\d{3})(.*)$/;

/**
 * Sanitize cue body text for lossless SubRip (.srt) output:
 *   - Neutralizes `-->` / `--->` arrow sequences (`/-{2,}>/g` -> `→`)
 *   - Collapses blank lines so cues never split into phantom blocks
 */
export function sanitizeSrtBody(text) {
  return String(text ?? "")
    .replace(/\r\n?/g, "\n")
    .replace(/-{2,}>/g, "→")
    .split("\n")
    .map((l) => l.trim())
    .filter(Boolean)
    .join("\n");
}

/**
 * Parse a SubRip (.srt) string into structured cue objects, preserving index numbers and exact
 * timestamp strings verbatim.
 */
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
      "No valid SRT cues found (expected cue index + HH:MM:SS,mmm --> HH:MM:SS,mmm timing line).",
    );
  }
  return cues;
}

/**
 * Format translated cues back into valid, lossless sanitized SubRip (.srt).
 * formatSrt([]) === "". Bilingual cues join [ruBody, srcBody].filter(Boolean).join("\n").
 */
export function formatSrt(cues, { bilingual = false } = {}) {
  const list = Array.isArray(cues) ? cues : [];
  if (list.length === 0) return "";
  return (
    list
      .map((cue, idx) => {
        const num = sanitizeSrtBody(cue.index || String(idx + 1)).replace(/\n/g, " ");
        const timing = cue.timingLine || `${cue.start} --> ${cue.end}`;
        const ruBody = sanitizeSrtBody(cue.translation || "");
        const srcBody = sanitizeSrtBody(cue.sourceText || "");
        const body = bilingual ? [ruBody, srcBody].filter(Boolean).join("\n") : ruBody;
        return `${num}\n${timing}\n${body}`;
      })
      .join("\n\n") + "\n"
  );
}

// ── Plain Document / Line Batch Parser ───────────────────────────────────────

export function parsePlainBatch(rawText) {
  const normalized = String(rawText ?? "").replace(/^\uFEFF/, "").replace(/\r\n?/g, "\n").trim();
  if (!normalized) throw new Error("Document input is empty.");

  const blocks = normalized
    .split(/\n{2,}/)
    .map((b) => b.replace(/\n+/g, " ").trim())
    .filter(Boolean);

  const items = [];
  if (blocks.length >= 2) {
    blocks.forEach((b, idx) => {
      items.push({ index: String(idx + 1), metaSummary: `Paragraph ${idx + 1}`, sourceText: b });
    });
  } else {
    const segs = splitEnglishSentences(normalized, { maxChars: 240 });
    segs.forEach((s, idx) => {
      items.push({ index: String(idx + 1), metaSummary: `Sentence ${idx + 1}`, sourceText: s });
    });
  }

  if (items.length === 0) throw new Error("No English text lines found to translate.");
  return items;
}

// ── Ragged-Safe RFC 4180 CSV/TSV Parser & Formula-Safe Exporters ─────────────

/**
 * Parse ragged-safe RFC 4180 CSV/TSV into { headers, rows, delimiter, defaultTextCol }.
 * Automatically detects the English prose column (favoring multi-word Latin text over IDs/numbers).
 */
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
          i += 1;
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

  // Normalize ragged rows to max column count across header + data rows.
  const maxCols = Math.max(...nonEmpty.map((r) => r.length));
  const headers = Array.from({ length: maxCols }, (_, idx) => {
    const raw = (nonEmpty[0][idx] ?? "").trim();
    return raw || `col_${idx + 1}`;
  });

  // Ensure unique header keys if duplicates or empty columns exist
  const seenHeaders = new Map();
  const uniqueHeaders = headers.map((h) => {
    const count = seenHeaders.get(h) || 0;
    seenHeaders.set(h, count + 1);
    return count === 0 ? h : `${h}_${count + 1}`;
  });

  const rows = nonEmpty.slice(1).map((r) => {
    const obj = {};
    for (let i = 0; i < uniqueHeaders.length; i++) {
      obj[uniqueHeaders[i]] = (r[i] ?? "").trim();
    }
    return obj;
  });

  // Auto-detect the English prose column.
  let defaultTextCol = uniqueHeaders[0];
  let bestScore = -Infinity;
  for (const h of uniqueHeaders) {
    let latin = 0;
    let spaces = 0;
    let digits = 0;
    for (const r of rows) {
      const val = r[h] || "";
      const info = analyzeEnglishText(val);
      latin += info.latinCount;
      digits += info.digitCount;
      spaces += (val.match(/\s+/g) || []).length;
    }
    let headerBonus = 0;
    if (
      /(?:^|_)(?:en|eng|english|text|copy|message|description|desc|source|label|prompt)(?:$|_)/i
        .test(h)
    ) {
      headerBonus += 40;
    }
    if (/^(?:id|key|sku|code|surface|category|price|cost|qty|max_chars|status)$/i.test(h)) {
      headerBonus -= 30;
    }
    const score = latin + spaces * 8 - digits * 2 + headerBonus;
    if (score > bestScore) {
      bestScore = score;
      defaultTextCol = h;
    }
  }

  return { headers: uniqueHeaders, rows, delimiter, defaultTextCol };
}

/**
 * OWASP formula-injection-safe RFC 4180 CSV cell escaping.
 * Neutralizes any string matching /^[ \t\r\n]*[=+\-@\t\r]/ by prepending a single quote ('),
 * then RFC-4180 quotes cells containing quotes, commas, or newlines.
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
 * Format translated SRT, CSV, or TXT batch items into formula-safe RFC 4180 CSV.
 * Always emits explicit headers even when items.length === 0.
 */
export function formatBatchCsv(mode, items = [], headers = []) {
  const list = Array.isArray(items) ? items : [];
  if (mode === "srt") {
    const cols = [
      "file_name",
      "cue_index",
      "timing",
      "en_source",
      "ru_translation",
      "in_tokens",
      "out_tokens",
      "ms",
    ];
    const lines = [cols.map(escapeCsvCell).join(",")];
    for (const it of list) {
      lines.push(
        [
          it.fileName ?? "",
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
    const cols = [
      "file_name",
      "item_index",
      "segment_label",
      "en_source",
      "ru_translation",
      "in_tokens",
      "out_tokens",
      "ms",
    ];
    const lines = [cols.map(escapeCsvCell).join(",")];
    for (const it of list) {
      lines.push(
        [
          it.fileName ?? "",
          it.index,
          it.metaSummary,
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

  const safeHeaders = Array.isArray(headers) && headers.length > 0 ? headers : ["en_text"];
  const outHeaders = [...safeHeaders, "ru_translation", "in_tokens", "out_tokens", "ms"];
  const lines = [outHeaders.map(escapeCsvCell).join(",")];
  for (const it of list) {
    const vals = safeHeaders.map((h) => it.row?.[h] ?? "");
    vals.push(it.translation ?? "", it.inTokens ?? "", it.outTokens ?? "", it.ms ?? "");
    lines.push(vals.map(escapeCsvCell).join(","));
  }
  return lines.join("\r\n") + "\r\n";
}

/**
 * Format snapshot-aligned JSON export with full attribution (uses upstreamModel:, never bare model:).
 */
export function formatTranslationJson({ route, mode, items, stats, numBeams, maxNewTokens }) {
  return JSON.stringify(
    {
      schemaVersion: 1,
      exportedAt: new Date().toISOString(),
      route,
      mode,
      upstreamModel: UPSTREAM_MODEL,
      onnxRepo: ONNX_REPO,
      license: LICENSE_NAME,
      licenseUrl: LICENSE_URL,
      runtime: "@huggingface/transformers@3.7.5 (WASM q8)",
      params: { numBeams, maxNewTokens },
      stats,
      items,
    },
    null,
    2,
  );
}

/**
 * Format an i18n localization JSON bundle ({ en: {...}, ru: {...}, ... }) with upstreamModel attribution.
 */
export function formatI18nJson({
  route = "models/opus-mt-en-ru/practical/",
  mode = "csv",
  items = [],
  headers = [],
  stats = {},
  numBeams = 1,
  maxNewTokens = 192,
}) {
  const en = {};
  const ru = {};
  const list = Array.isArray(items) ? items : [];
  const keyCol = Array.isArray(headers) && headers.length > 0 ? headers[0] : null;
  const usedKeys = new Set();

  list.forEach((it, idx) => {
    let baseKey = "";
    if (mode === "csv" && keyCol && it.row?.[keyCol]) {
      baseKey = String(it.row[keyCol]).trim();
    } else if (mode === "srt") {
      baseKey = it.fileName
        ? `${it.fileName}:cue_${it.index || idx + 1}`
        : `cue_${it.index || idx + 1}`;
    } else {
      baseKey = it.fileName
        ? `${it.fileName}:item_${it.index || idx + 1}`
        : `item_${it.index || idx + 1}`;
    }
    let key = baseKey || `item_${idx + 1}`;
    if (usedKeys.has(key)) key = `${key}_${idx + 1}`;
    usedKeys.add(key);
    en[key] = it.sourceText ?? it.source ?? "";
    ru[key] = it.translation ?? "";
  });

  return JSON.stringify(
    {
      schemaVersion: 1,
      exportedAt: new Date().toISOString(),
      route,
      mode,
      sourceLocale: "en",
      targetLocale: "ru",
      upstreamModel: UPSTREAM_MODEL,
      onnxRepo: ONNX_REPO,
      license: LICENSE_NAME,
      licenseUrl: LICENSE_URL,
      runtime: "@huggingface/transformers@3.7.5 (WASM q8)",
      params: { numBeams, maxNewTokens },
      stats,
      en,
      ru,
      items: list,
    },
    null,
    2,
  );
}

/**
 * Format plain TXT export with bilingual or Russian-only lines.
 */
export function formatTranslationTxt(items = [], { bilingual = false } = {}) {
  const list = Array.isArray(items) ? items : [];
  if (bilingual) {
    return (
      list
        .map((it) => `[EN] ${it.source || it.sourceText || ""}\n[RU] ${it.translation || ""}`)
        .join("\n\n") + "\n"
    );
  }
  return list.map((it) => it.translation || "").filter(Boolean).join("\n\n") + "\n";
}

/**
 * Format Multi-Model EN->RU->EN Round-Trip Audit CSV (formula-safe).
 */
export function formatRoundTripCsv(items = []) {
  const cols = [
    "probe_id",
    "en_source",
    "ru_stage1",
    "en_roundtrip_stage2",
    "consistency_pct",
    "word_overlap_pct",
    "bigram_jaccard_pct",
    "numbers_preserved",
    "negation_preserved",
    "verdict",
    "stage1_ms",
    "stage2_ms",
  ];
  const lines = [cols.map(escapeCsvCell).join(",")];
  for (const it of items) {
    lines.push(
      [
        it.probeId ?? "",
        it.sourceText ?? "",
        it.russian ?? "",
        it.backTranslation ?? "",
        it.consistencyPct != null ? it.consistencyPct.toFixed(1) : "",
        it.wordOverlapPct != null ? it.wordOverlapPct.toFixed(1) : "",
        it.bigramJaccardPct != null ? it.bigramJaccardPct.toFixed(1) : "",
        it.numbersPreserved != null ? String(it.numbersPreserved) : "",
        it.negationPreserved != null ? String(it.negationPreserved) : "",
        it.verdict ?? "",
        it.stage1Ms ?? "",
        it.stage2Ms ?? "",
      ]
        .map(escapeCsvCell)
        .join(","),
    );
  }
  return lines.join("\r\n") + "\r\n";
}

/**
 * Format Multi-Model EN->RU->EN Round-Trip Audit JSON.
 */
export function formatRoundTripJson({
  probeId,
  sourceText,
  russian,
  backTranslation,
  audit,
  stage1Stats,
  stage2Stats,
}) {
  return JSON.stringify(
    {
      schemaVersion: 1,
      exportedAt: new Date().toISOString(),
      route: "models/opus-mt-en-ru/multi-model/",
      probeId,
      stage1Translation: {
        upstreamModel: UPSTREAM_MODEL,
        onnxRepo: ONNX_REPO,
        license: LICENSE_NAME,
        runtime: "@huggingface/transformers@3.7.5 (WASM q8)",
        ...stage1Stats,
      },
      stage2BackTranslation: {
        upstreamModel: STAGE2_UPSTREAM_MODEL,
        onnxRepo: STAGE2_ONNX_REPO,
        license: STAGE2_LICENSE,
        runtime: "@huggingface/transformers@3.7.5 (WASM q8)",
        ...stage2Stats,
      },
      sourceText,
      russian,
      backTranslation,
      audit,
    },
    null,
    2,
  );
}

// ── Curated Presets Across All 5 Routes ──────────────────────────────────────

export const OVERVIEW_PRESETS = [
  {
    id: "tech-api-release",
    title: "Technical API Release Note",
    sub: "Versioning, latency & WebAssembly",
    text:
      "Release 2.4 reduces inference latency by 38% in WebAssembly workers and caches model weights locally in your browser. " +
      "No API keys or cloud endpoints are required after the initial download.",
  },
  {
    id: "support-status",
    title: "Support Status Notice",
    sub: "Incident status & customer guidance",
    text:
      "We identified an issue affecting CSV exports on large workspaces and deployed a fix at 14:30 UTC. " +
      "Please refresh your browser tab and contact support if your ticket remains unresolved.",
  },
  {
    id: "legal-privacy",
    title: "Legal Privacy Clause",
    sub: "GDPR local processing & user rights",
    text:
      "All uploaded documents are processed strictly on your device and are never transmitted to external servers. " +
      "Under Article 17, you may export or permanently delete your local cache at any time.",
  },
  {
    id: "travel-itinerary",
    title: "Travel Itinerary",
    sub: "Rail departure, platform & booking",
    text: "Your express train departs from Central Station Platform 4 at 08:15 tomorrow morning. " +
      "Please keep your digital boarding pass ready and arrive fifteen minutes before departure.",
  },
  {
    id: "editorial-excerpt",
    title: "Editorial Excerpt",
    sub: "Science journalism & Cyrillic style",
    text:
      "Astronomers mapped faint radio signals from a distant galaxy using open archives and shared algorithms. " +
      "Within three weeks, independent teams verified the measurements across five observatories.",
  },
];

export const BASICS_PRESETS = [
  {
    id: "conditional-subjunctive",
    title: "Conditional & Subjunctive",
    sub: "Beam 1 vs 2 vs 4 Russian phrasing",
    text:
      "If we had left before dawn, we would have reached the mountain pass without a single delay.",
  },
  {
    id: "technical-docs",
    title: "Technical Documentation",
    sub: "Acronyms, numbers & case agreement",
    text:
      "Dr. Elena Vance updated the offline worker pipeline to quantize weights to 8-bit integers, cutting size to 110.56 MB.",
  },
  {
    id: "formal-notice",
    title: "Formal Correspondence",
    sub: "Subordinate clauses & deadlines",
    text:
      "Dear colleagues, please confirm receipt of the updated delivery schedule before Friday at 18:00 local time.",
  },
  {
    id: "dialogue-idiom",
    title: "Conversational Dialogue",
    sub: "Natural Russian word choice",
    text:
      "We spent all night debugging that memory leak, and by morning the solution was sitting right in front of us.",
  },
];

export const REGISTER_CASE_PAIRS = [
  {
    id: "vy-vs-ty-account",
    title: "Formal (Вы) vs Informal (ты) · Account",
    sub: "Polite notice vs casual friend",
    note:
      "English uses 'you' for both polite/plural and singular familiar address. Polite framing nudges Russian toward Вы/Ваш, while casual markers nudge toward ты/твой.",
    labelA: "Formal polite request (→ Вы)",
    labelB: "Casual friend tone (→ ты)",
    textA: "Dear customer, please verify your account settings before you confirm your payment.",
    textB: "Hey buddy, check your account settings before you hit confirm!",
  },
  {
    id: "vy-vs-ty-help",
    title: "Formal (Вы) vs Informal (ты) · Help",
    sub: "Support vs peer chat",
    note:
      "Imperative verbs in Russian carry -те (plural/formal Вы) vs bare stem/-й (singular informal ты).",
    labelA: "Formal help desk (→ Вы)",
    labelB: "Casual peer chat (→ ты)",
    textA: "Could you please send us the diagnostic log when you have a moment?",
    textB: "Hey friend, send me the log whenever you get a second, okay?",
  },
  {
    id: "case-subject-object",
    title: "Case Inflection · Subject vs Object",
    sub: "Nominative vs Accusative (-у/-а)",
    note:
      "Swapping subject and object in English swaps Russian nominative and accusative case endings (e.g. кошка/кошку, разработчик/разработчика).",
    labelA: "Subject: cat / Object: mouse",
    labelB: "Subject: mouse / Object: cat",
    textA: "The quick fox chased the little rabbit across the snowy field.",
    textB: "The little rabbit chased the quick fox across the snowy field.",
  },
  {
    id: "case-dative-instrument",
    title: "Case Inflection · Dative & Instrumental",
    sub: "Recipient (-у/-е) vs Tool (-ом/-ой)",
    note:
      "English prepositions 'to' and 'with' map to Russian Dative (коллеге) and Instrumental (ключом / сертификатом) case suffixes without prepositions.",
    labelA: "Dative recipient ('to the engineer')",
    labelB: "Instrumental tool ('with a digital key')",
    textA: "The manager handed the encrypted archive to the senior engineer.",
    textB: "The senior engineer unlocked the encrypted archive with a hardware key.",
  },
];

export const PRACTICAL_SRT_SAMPLE = `1
00:00:01,200 --> 00:00:04,500
Welcome to our local browser translation studio.

2
00:00:04,900 --> 00:00:08,600
OPUS-MT translates English scripts into Cyrillic Russian directly on your device.

3
00:00:09,000 --> 00:00:13,100
Every cue index and timestamp stays completely untouched.

4
00:00:13,500 --> 00:00:17,400
Zero draft lines ever leave your browser tab.

5
00:00:17,800 --> 00:00:21,600
Export sanitized subtitles, formula-safe CSV sheets, or i18n JSON bundles.
`;

export const PRACTICAL_CSV_SAMPLE = `string_id,surface,max_chars,english_text
UI-101,primary_cta,26,"Save changes and publish"
UI-102,offline_banner,48,"Offline language cache ready on this device"
UI-103,billing_note,54,"Your annual subscription renews automatically on Friday."
UI-104,privacy_badge,50,"All files are processed locally in your browser."
UI-105,error_prompt,64,"Could not open file. Please choose a valid document."
`;

export const PRACTICAL_TXT_SAMPLE =
  `Local English-to-Russian translation keeps sensitive product roadmaps on your own device.

Each paragraph is processed sequentially in a dedicated Web Worker so the interface stays responsive.

When finished, you can export Russian text, formula-safe CSV tables, or an i18n JSON bundle.`;

export const WILD_PROBES = [
  {
    id: "ui-expansion",
    title: "UI Button Length Inflation (%)",
    category: "UI Layout Budget",
    budgetChars: 24,
    note:
      "Russian Cyrillic strings frequently expand +15% to +45% in characters over terse English UI verbs — threatening narrow buttons and navigation pills.",
    labelA: "Compact CTA button",
    labelB: "Expanded explanation",
    inputA: "Save & publish draft",
    inputB: "Save your workspace changes and publish the draft now",
  },
  {
    id: "you-ambiguity",
    title: "Ambiguous 'you' (Вы / ты / plural)",
    category: "Pronoun Register",
    budgetChars: null,
    note:
      "English 'you' encodes neither formality nor number. Compare a neutral UI prompt against explicit polite framing.",
    labelA: "Bare English 'you'",
    labelB: "Explicit polite / plural cue",
    inputA: "You can update your password anytime.",
    inputB: "Ladies and gentlemen, you may update your passwords at any time.",
  },
  {
    id: "gender-agreement",
    title: "Genderless English Actor Agreement",
    category: "Grammatical Gender",
    budgetChars: null,
    note:
      "English 'the doctor / my friend' has no grammatical gender, whereas Russian past-tense verbs inflect (-л vs -ла). Compare neutral vs explicit feminine context.",
    labelA: "Unmarked English actor",
    labelB: "Explicit feminine context",
    inputA: "The doctor arrived early and signed the report.",
    inputB: "My sister is a doctor; she arrived early and signed the report.",
  },
  {
    id: "false-friends",
    title: "False Friends & Loanwords",
    category: "Lexical Trap",
    budgetChars: null,
    note:
      "English 'magazine' (журнал) vs 'shop' (магазин), and 'actual' (фактический) vs 'relevant' (актуальный) test whether MarianMT resists look-alike traps.",
    labelA: "Magazine + actual trap",
    labelB: "Store + relevant contrast",
    inputA: "We read an actual science magazine on the train.",
    inputB: "We bought a relevant physics journal at the bookstore.",
  },
  {
    id: "passive-voice",
    title: "Passive Voice → Russian Reflexive",
    category: "Voice & Syntax",
    budgetChars: null,
    note:
      "English analytic passives ('was compiled and sent') often shift into Russian reflexive -ся verbs or impersonal 3rd-person plural constructions.",
    labelA: "English passive voice",
    labelB: "Active voice equivalent",
    inputA: "The security patch was compiled overnight and shipped to all users.",
    inputB: "The release team compiled the security patch overnight and shipped it to all users.",
  },
  {
    id: "idioms",
    title: "English Idioms & Figurative Prose",
    category: "Idiomatic Drift",
    budgetChars: null,
    note:
      "Idioms like 'bite the bullet' or 'under the weather' expose literal calques vs natural Russian equivalents.",
    labelA: "Figurative idiom",
    labelB: "Plain literal paraphrase",
    inputA:
      "Even though she was under the weather, she decided to bite the bullet and finish the launch.",
    inputB:
      "Even though she felt slightly ill, she decided to endure the difficult task and finish the launch.",
  },
];

export const ROUNDTRIP_PRESETS = [
  {
    id: "rt-tech-release",
    probeId: "RT-01",
    title: "Technical Release Note",
    sub: "Numbers, units & WebAssembly",
    note:
      "Clean technical prose with exact numbers (38%, 110 MB) typically survives EN→RU→EN round-trip with high overlap.",
    text:
      "Version 2.4 reduces browser inference latency by 38% and caches the 110 MB weights locally without sending user data to any server.",
  },
  {
    id: "rt-legal-negation",
    probeId: "RT-02",
    title: "Legal Negation & Privacy",
    sub: "Negation polarity preservation",
    note:
      "Tests whether 'never' and 'without' survive double translation into Russian double-negation and back.",
    text:
      "Your private contracts never leave this browser tab, and no third party can access cached files without explicit consent.",
  },
  {
    id: "rt-medical-units",
    probeId: "RT-03",
    title: "Clinical Dosage & Schedule",
    sub: "Exact numerals & safety instructions",
    note:
      "Verifies numeric integrity (500 mg, twice daily, 7 days) across English → Cyrillic → English.",
    text:
      "Take one 500 mg tablet twice daily after meals for 7 days, and do not exceed 1000 mg within 24 hours.",
  },
  {
    id: "rt-idiom-drift",
    probeId: "RT-04",
    title: "Idiomatic Drift Probe",
    sub: "Figurative idiom round-trip",
    note:
      "Idioms often paraphrase or shift literally during EN→RU→EN round-trip, exposing measurable lexical drift.",
    text:
      "Once in a blue moon, the team bites the bullet and ships a hotfix before dawn so nobody misses the boat.",
  },
  {
    id: "rt-gender-pronoun",
    probeId: "RT-05",
    title: "Gender & Pronoun Resolution",
    sub: "Singular 'they' round-trip",
    note:
      "Russian lacks gender-neutral singular 'they', so EN→RU→EN frequently resolves or shifts the pronoun.",
    text:
      "The architect forgot their badge at home and asked the guard to verify their identity at the gate.",
  },
];
