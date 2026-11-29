// Pure, zero-DOM core logic for Helsinki-NLP/opus-mt-ko-en (Xenova/opus-mt-ko-en, Apache-2.0):
//   - Canonical model metadata (encoder 52.90 MB + decoder_merged 60.21 MB = 113.11 MB q8 WASM)
//   - Multi-model Stage 2 metadata (Xenova/nli-deberta-v3-xsmall, 87.25 MB q8 WASM, ~200 MB total)
//   - Hangul syllable / Jamo / Hanja / Konglish-Latin script analytics & SentencePiece fertility
//   - Quote-aware Korean sentence segmentation keeping Korean/ASCII quotes & quotatives intact
//   - Deterministic LCS word-level diffing for Beam 1/2/4 & Speech-Level / Pro-Drop / Wild labs
//   - Verbatim-timestamp .SRT parser & lossless sanitized .SRT formatter (/-{2,}>/g & blank lines)
//   - Ragged-safe RFC 4180 CSV/TSV parser with Hangul-density ([가-힣]) auto-column detection
//   - OWASP formula-injection-safe CSV (explicit headers on 0 rows) + JSON (upstreamModel:) / TXT exports
//   - Dynamic res.classNames NLI logit/probability mapping for Stage 2 DeBERTa-v3 zero-shot triage
//   - Curated presets across all 5 routes (Overview, Basics, Practical, Wild, Multi-model)

export const SLUG = "opus-mt-ko-en";
export const UPSTREAM_MODEL = "Helsinki-NLP/opus-mt-ko-en";
export const ONNX_REPO = "Xenova/opus-mt-ko-en";
export const TASK = "translation";
export const DTYPE = "q8";
export const DEVICE = "wasm";
export const RUNTIME = "transformers.js";
export const LICENSE_NAME = "Apache-2.0";
export const LICENSE_URL = "https://www.apache.org/licenses/LICENSE-2.0";

export const ENCODER_FILE = "onnx/encoder_model_quantized.onnx";
export const DECODER_FILE = "onnx/decoder_model_merged_quantized.onnx";
export const ENCODER_BYTES = 52899741; // 52.90 MB
export const DECODER_BYTES = 60212803; // 60.21 MB
export const MODEL_TOTAL_BYTES = ENCODER_BYTES + DECODER_BYTES; // 113,112,544 B = 113.11 MB
export const MODEL_SIZE_MB = Number((MODEL_TOTAL_BYTES / 1e6).toFixed(2)); // 113.11
export const MODEL_VOCAB_SIZE = 65001;
export const MODEL_MAX_LENGTH = 512;

export const DEBERTA_ONNX_REPO = "Xenova/nli-deberta-v3-xsmall";
export const DEBERTA_BYTES = 87246587; // 87.25 MB
export const DEBERTA_SIZE_MB = Number((DEBERTA_BYTES / 1e6).toFixed(2)); // 87.25
export const DEBERTA_LICENSE = "MIT";
export const COMBINED_MULTI_MB = Number(((MODEL_TOTAL_BYTES + DEBERTA_BYTES) / 1e6).toFixed(2)); // 200.36 (~200 MB)

const HANGUL_SYLLABLE_RE = /[\uAC00-\uD7A3]/;
const HANGUL_JAMO_RE = /[\u1100-\u11FF\u3130-\u318F\uA960-\uA97F\uD7B0-\uD7FF]/;
const HANJA_RE = /\p{Script=Han}/u;
const EN_ABBREV_RE =
  /(?:^|[\s(“"'(])(?:Dr|Mr|Mrs|Ms|Prof|Sr|Jr|vs|etc|e\.g|i\.e|No|Fig|Vol|Inc|Corp|Ltd|Co)\.?$/i;
const KO_QUOTATIVE_RE = /^(?:라고|이라고|고|하며|라며|라는|이라는|라고도|하고|면서)/;

/**
 * Analyze script composition of Korean / mixed Hangul-Hanja-Konglish text.
 */
export function analyzeKoreanText(rawText) {
  const text = String(rawText ?? "");
  let hangulSyllableCount = 0;
  let jamoCount = 0;
  let hanjaCount = 0;
  let latinCount = 0;
  let digitCount = 0;
  let punctCount = 0;

  for (const ch of text) {
    if (HANGUL_SYLLABLE_RE.test(ch)) {
      hangulSyllableCount++;
    } else if (HANGUL_JAMO_RE.test(ch)) {
      jamoCount++;
    } else if (HANJA_RE.test(ch)) {
      hanjaCount++;
    } else if (/[A-Za-z]/.test(ch)) {
      latinCount++;
    } else if (/[0-9]/.test(ch)) {
      digitCount++;
    } else if (/[^\s]/.test(ch)) {
      punctCount++;
    }
  }

  const hangulCount = hangulSyllableCount + jamoCount;
  const eojeolCount = text.trim() ? text.trim().split(/\s+/).filter(Boolean).length : 0;

  let scriptHint = "No Korean detected";
  if (hangulCount > 0 || hanjaCount > 0) {
    const parts = [];
    if (hangulSyllableCount > 0) parts.push("Hangul");
    if (jamoCount > 0) parts.push("Jamo");
    if (hanjaCount > 0) parts.push("Hanja");
    if (latinCount > 2) parts.push("Latin");
    scriptHint = parts.length ? parts.join(" + ") : "Hangul";
  } else if (latinCount > 0) {
    scriptHint = "Latin / English";
  }

  return {
    totalChars: [...text].length,
    nonSpaceChars: [...text.replace(/\s+/g, "")].length,
    eojeolCount,
    hangulSyllableCount,
    jamoCount,
    hangulCount,
    hanjaCount,
    latinCount,
    digitCount,
    punctCount,
    scriptHint,
  };
}

/**
 * Classify a SentencePiece subword piece by its dominant script.
 */
export function classifyPieceScript(piece) {
  const raw = String(piece ?? "");
  if (raw === "</s>" || raw === "<s>" || raw === "<pad>" || raw === "<unk>") {
    return "special";
  }
  const clean = raw.replace(/^▁+/, "");
  if (!clean) return "punct";
  if (HANGUL_SYLLABLE_RE.test(clean)) return "hangul";
  if (HANGUL_JAMO_RE.test(clean)) return "jamo";
  if (HANJA_RE.test(clean)) return "hanja";
  if (/[A-Za-z]/.test(clean)) return "latin";
  if (/[0-9]/.test(clean)) return "digit";
  return "punct";
}

/**
 * Compute SentencePiece subword compression fertility across Hangul syllables, Jamo, Hanja, and Latin.
 */
export function computeSubwordFertility(sourceText, tokens = []) {
  const analysis = analyzeKoreanText(sourceText);
  const nonSpecial = (Array.isArray(tokens) ? tokens : []).filter((t) => {
    const p = String(t?.piece ?? "");
    return p !== "</s>" && p !== "<s>" && p !== "<pad>";
  });

  const counts = {
    hangul: 0,
    jamo: 0,
    hanja: 0,
    latin: 0,
    digit: 0,
    punct: 0,
    special: 0,
  };

  for (const tok of Array.isArray(tokens) ? tokens : []) {
    const cls = classifyPieceScript(tok?.piece);
    counts[cls] = (counts[cls] || 0) + 1;
  }

  const tokenCount = nonSpecial.length;
  const charCount = analysis.nonSpaceChars;
  const eojeolCount = analysis.eojeolCount;
  const tokensPerEojeol = eojeolCount > 0 ? Math.round((tokenCount / eojeolCount) * 100) / 100 : 0;
  const tokensPerSyllable = charCount > 0 ? Math.round((tokenCount / charCount) * 100) / 100 : 0;
  const charsPerToken = tokenCount > 0 ? Math.round((charCount / tokenCount) * 100) / 100 : 0;

  return {
    charCount,
    eojeolCount,
    tokenCount,
    totalIds: Array.isArray(tokens) ? tokens.length : 0,
    tokensPerEojeol,
    tokensPerSyllable,
    charsPerToken,
    counts,
    analysis,
  };
}

/**
 * Quote-aware Korean (and mixed Hangul/Hanja/English) sentence splitter under MarianMT's
 * 512-token window. Preserves paired quotes/brackets (“ ” ‘ ’ 「 」 『 』 《 》 ( )),
 * avoids splitting inside quoted dialogue or before Korean quotative particles (라고/고/며),
 * keeps decimals/acronyms intact, and subdivides overlong runs cleanly.
 */
export function splitKoreanSentences(rawText, { maxChars = 240 } = {}) {
  const normalized = String(rawText ?? "").replace(/\r\n?/g, "\n").trim();
  if (!normalized) return [];
  const cap = Math.max(48, Math.floor(Number(maxChars) || 240));

  const paragraphs = normalized
    .split(/\n+/)
    .map((p) => p.trim())
    .filter(Boolean);

  const out = [];
  for (const para of paragraphs) {
    const rawParts = [];
    let buf = "";
    let depth = 0;
    let inAsciiDouble = false;
    const chars = [...para];

    for (let i = 0; i < chars.length; i++) {
      const ch = chars[i];
      buf += ch;

      if (/[“‘「『（【《(\[]/.test(ch)) {
        depth++;
        continue;
      }
      if (/[”’」』）】》)\]]/.test(ch)) {
        depth = Math.max(0, depth - 1);
        continue;
      }
      if (ch === '"') {
        inAsciiDouble = !inAsciiDouble;
        continue;
      }

      if (
        ch === "." || ch === "!" || ch === "?" || ch === "…" || ch === "。" || ch === "！" ||
        ch === "？"
      ) {
        while (i + 1 < chars.length && /[.!?…！？]/.test(chars[i + 1])) {
          i++;
          buf += chars[i];
        }

        let closing = "";
        let j = i;
        while (j + 1 < chars.length && /[”’」』）】》)"'\]]/.test(chars[j + 1])) {
          j++;
          const c = chars[j];
          closing += c;
          if (/[”’」』）】》)\]]/.test(c)) {
            depth = Math.max(0, depth - 1);
          } else if (c === '"') {
            inAsciiDouble = false;
          }
        }

        const restAfterClose = chars.slice(j + 1).join("").trimStart();
        const nextChar = j + 1 < chars.length ? chars[j + 1] : "";
        const prevChar = i > 0 ? chars[i - 1] : "";
        const isDecimal = ch === "." && /\d/.test(prevChar) && /\d/.test(chars[i + 1] || "");
        const isAcronym = ch === "." && /[A-Za-z]/.test(prevChar) &&
          /[A-Za-z]/.test(chars[i + 1] || "");
        const isAbbrev = ch === "." && EN_ABBREV_RE.test(buf.slice(0, -1));
        const hasQuotativeSuffix = closing.length > 0 && KO_QUOTATIVE_RE.test(restAfterClose);
        const endsBeforeSpaceOrEof = j === chars.length - 1 || /\s/.test(nextChar);
        const atParagraphEnd = j === chars.length - 1;

        const insideQuotes = depth > 0 || inAsciiDouble;
        const shouldSplit = !insideQuotes &&
          !isDecimal &&
          !isAcronym &&
          !hasQuotativeSuffix &&
          (ch === "。" || ch === "！" || ch === "？" || endsBeforeSpaceOrEof) &&
          (ch !== "." || atParagraphEnd || !isAbbrev);

        if (shouldSplit) {
          buf += closing;
          i = j;
          const trimmed = buf.trim();
          if (trimmed) rawParts.push(trimmed);
          buf = "";
        } else if (closing) {
          buf += closing;
          i = j;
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
 * Compute live translation throughput, SentencePiece eojeol fertility, and length ratios.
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
  const eojeolCount = srcText ? srcText.split(/\s+/).filter(Boolean).length : 0;
  const enWords = tgtText ? tgtText.split(/\s+/).filter(Boolean).length : 0;
  const safeMs = Math.max(0.1, Number(ms) || 0);
  const validIn = Number.isFinite(inTokens) ? Math.max(0, inTokens) : 0;
  const validOut = Number.isFinite(outTokens) ? Math.max(0, outTokens) : 0;
  const tokensPerSec = validOut > 0 && Number.isFinite(ms) && ms > 0
    ? Math.round((validOut / (safeMs / 1000)) * 10) / 10
    : 0;
  const fertility = eojeolCount > 0 && validIn > 0
    ? Math.round((validIn / eojeolCount) * 100) / 100
    : 0;
  const tokenRatio = validIn > 0 ? Math.round((validOut / validIn) * 100) / 100 : 0;
  const charRatio = srcChars > 0 ? Math.round((tgtChars / srcChars) * 100) / 100 : 0;

  return {
    srcChars,
    eojeolCount,
    tgtChars,
    enWords,
    inTokens: validIn,
    outTokens: validOut,
    fertility,
    tokenRatio,
    charRatio,
    tokensPerSec,
    ms: Number.isFinite(ms) ? Math.round(ms) : 0,
  };
}

/**
 * Deterministic word-level LCS diff between two English strings.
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

// ── SRT Subtitle Parser & Lossless Sanitized Formatter ────────────────────────

const SRT_TIME_RE = /^(\d{2}:\d{2}:\d{2}[,.]\d{3})\s*-->\s*(\d{2}:\d{2}:\d{2}[,.]\d{3})(.*)$/;

/**
 * Sanitize cue body text for lossless SubRip (.srt) output:
 *   - Neutralizes any `-->` / `--->` arrow sequences (`/-{2,}>/g` -> `→`) that could corrupt cue timing lines
 *   - Collapses blank lines into single line breaks so cues never split into phantom blocks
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
      trailingSettings,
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
 */
export function formatSrt(cues, { bilingual = false } = {}) {
  const list = Array.isArray(cues) ? cues : [];
  if (list.length === 0) return "";
  return (
    list
      .map((cue, idx) => {
        const num = sanitizeSrtBody(cue.index || String(idx + 1)).replace(/\n/g, " ");
        const timing = cue.timingLine || `${cue.start} --> ${cue.end}${cue.trailingSettings || ""}`;
        const enBody = sanitizeSrtBody(cue.translation || "");
        const koBody = sanitizeSrtBody(cue.sourceText || "");
        const body = bilingual ? [enBody, koBody].filter(Boolean).join("\n") : enBody;
        return `${num}\n${timing}\n${body}`;
      })
      .join("\n\n") + "\n"
  );
}

// ── Plain Document / Line Batch Parser ───────────────────────────────────────

/**
 * Parse plain text / Markdown into non-empty paragraph/sentence items for batch localization.
 */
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
    const segs = splitKoreanSentences(normalized, { maxChars: 240 });
    segs.forEach((s, idx) => {
      items.push({ index: String(idx + 1), metaSummary: `Sentence ${idx + 1}`, sourceText: s });
    });
  }

  if (items.length === 0) throw new Error("No Korean text lines found to translate.");
  return items;
}

// ── Ragged-Safe RFC 4180 CSV/TSV Parser & OWASP Formula-Safe Exporters ───────

const HANGUL_GLOBAL_RE = /[가-힣]/g;

/**
 * Parse ragged-safe RFC 4180 CSV or TSV text into { headers, rows, delimiter, defaultTextCol }.
 * Auto-detects the Korean column by counting Hangul syllables ([가-힣]) across all rows.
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

  // Ragged-safe normalization: tolerate both shorter and wider data rows without dropping cells.
  const maxCols = Math.max(...nonEmpty.map((r) => r.length));
  const rawHeader = nonEmpty[0];
  const headers = [];
  const seenNames = new Set();
  for (let idx = 0; idx < maxCols; idx++) {
    const base = (rawHeader[idx] ?? "").trim() || `col_${idx + 1}`;
    let name = base;
    let suffix = 2;
    while (seenNames.has(name)) {
      name = `${base}_${suffix++}`;
    }
    seenNames.add(name);
    headers.push(name);
  }

  const rows = nonEmpty.slice(1).map((r) => {
    const obj = {};
    for (let i = 0; i < headers.length; i++) {
      obj[headers[i]] = (r[i] ?? "").trim();
    }
    return obj;
  });

  // Auto-select the column with the highest Hangul syllable ([가-힣]) density.
  let defaultTextCol = headers[0];
  let bestHangul = -1;
  for (const h of headers) {
    let hangul = 0;
    for (const r of rows) {
      const m = String(r[h] ?? "").match(HANGUL_GLOBAL_RE);
      hangul += m ? m.length : 0;
    }
    if (hangul > bestHangul) {
      bestHangul = hangul;
      defaultTextCol = h;
    }
  }

  return { headers, rows, delimiter, defaultTextCol };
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
      "cue_index",
      "timing",
      "ko_source",
      "en_translation",
      "in_tokens",
      "out_tokens",
      "ms",
    ];
    const lines = [cols.map(escapeCsvCell).join(",")];
    for (const it of list) {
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
    const cols = [
      "item_index",
      "segment_label",
      "ko_source",
      "en_translation",
      "in_tokens",
      "out_tokens",
      "ms",
    ];
    const lines = [cols.map(escapeCsvCell).join(",")];
    for (const it of list) {
      lines.push(
        [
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

  const safeHeaders = Array.isArray(headers) && headers.length > 0 ? headers : ["ko_text"];
  const outHeaders = [...safeHeaders, "en_translation", "in_tokens", "out_tokens", "ms"];
  const lines = [outHeaders.map(escapeCsvCell).join(",")];
  for (const it of list) {
    const vals = safeHeaders.map((h) => it.row?.[h] ?? "");
    vals.push(it.translation ?? "", it.inTokens ?? "", it.outTokens ?? "", it.ms ?? "");
    lines.push(vals.map(escapeCsvCell).join(","));
  }
  return lines.join("\r\n") + "\r\n";
}

/**
 * Format i18n-friendly JSON export for Practical batch localization (keyed items + metadata).
 */
export function formatI18nBatchJson({ route, mode, items, stats, numBeams, maxNewTokens }) {
  const list = Array.isArray(items) ? items : [];
  const messages = {};
  list.forEach((it, idx) => {
    const key = it.key || `${mode}_${it.index || idx + 1}`;
    messages[key] = {
      sourceKo: it.sourceText ?? it.source ?? "",
      en: it.translation ?? "",
      ...(it.timingLine ? { timing: it.timingLine } : {}),
      ...(it.metaSummary ? { meta: it.metaSummary } : {}),
    };
  });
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
      messages,
      items: list,
    },
    null,
    2,
  );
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
 * Format plain TXT export with bilingual or English-only lines.
 */
export function formatTranslationTxt(items = [], { bilingual = false } = {}) {
  const list = Array.isArray(items) ? items : [];
  if (bilingual) {
    return (
      list
        .map((it) => `[KO] ${it.source || it.sourceText || ""}\n[EN] ${it.translation || ""}`)
        .join("\n\n") + "\n"
    );
  }
  return list.map((it) => it.translation || "").filter(Boolean).join("\n\n") + "\n";
}

// ── Dynamic NLI Class-Name Mapping for Stage 2 DeBERTa-v3 ────────────────────

/**
 * Dynamically map DeBERTa-v3 raw NLI logits/probs using `res.classNames` rather than assuming
 * a fixed index order (Xenova/nli-deberta-v3-xsmall uses {0:"contradiction", 1:"entailment", 2:"neutral"}).
 */
export function mapNliDistribution(classNames = [], logits = [], probs = []) {
  const names = Array.isArray(classNames) && classNames.length
    ? classNames
    : ["contradiction", "entailment", "neutral"];
  const mapped = {
    contradiction: { logit: 0, prob: 0 },
    neutral: { logit: 0, prob: 0 },
    entailment: { logit: 0, prob: 0 },
  };
  for (let i = 0; i < names.length; i++) {
    const key = String(names[i] || "").toLowerCase().trim();
    if (key in mapped) {
      mapped[key] = {
        logit: Number.isFinite(logits[i]) ? logits[i] : 0,
        prob: Number.isFinite(probs[i]) ? probs[i] : 0,
      };
    }
  }
  return mapped;
}

/**
 * Format multi-model Korean Feedback → English → DeBERTa-v3 Triage CSV (formula-safe).
 */
export function formatTriageCsv(items = []) {
  const cols = [
    "ticket_id",
    "ko_feedback",
    "en_translation",
    "top_queue",
    "top_score",
    "entailment_prob",
    "contradiction_prob",
    "stage1_ms",
    "stage2_ms",
  ];
  const lines = [cols.map(escapeCsvCell).join(",")];
  for (const it of items) {
    lines.push(
      [
        it.ticketId ?? "",
        it.sourceText ?? "",
        it.translation ?? "",
        it.topLabel ?? "",
        it.topScore != null ? it.topScore.toFixed(4) : "",
        it.entailmentProb != null ? it.entailmentProb.toFixed(4) : "",
        it.contradictionProb != null ? it.contradictionProb.toFixed(4) : "",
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
 * Format multi-model Korean Feedback → English → DeBERTa-v3 Triage JSON.
 */
export function formatTriageJson({
  ticketId,
  sourceText,
  translation,
  labels,
  multiLabel,
  scored,
  nli,
  classNames,
  stage1Stats,
  stage2Stats,
}) {
  return JSON.stringify(
    {
      schemaVersion: 1,
      exportedAt: new Date().toISOString(),
      route: "models/opus-mt-ko-en/multi-model/",
      ticketId,
      stage1Translation: {
        upstreamModel: UPSTREAM_MODEL,
        onnxRepo: ONNX_REPO,
        license: LICENSE_NAME,
        runtime: "@huggingface/transformers@3.7.5 (WASM q8)",
        ...stage1Stats,
      },
      stage2ZeroShot: {
        onnxRepo: DEBERTA_ONNX_REPO,
        license: DEBERTA_LICENSE,
        runtime: "@huggingface/transformers@3.7.5 (WASM q8)",
        labels,
        multiLabel: Boolean(multiLabel),
        classNames,
        ...stage2Stats,
      },
      sourceText,
      translation,
      scored,
      nli,
    },
    null,
    2,
  );
}

// ── Curated Presets Across All 5 Routes ──────────────────────────────────────

export const OVERVIEW_PRESETS = [
  {
    id: "tech-release",
    title: "Tech Release Note",
    sub: "Hangul + WebAssembly / AI terms",
    text:
      "이번 업데이트에서는 WebAssembly 기반 온디바이스 번역 엔진을 도입하여 서버 전송 없이 브라우저에서 한국어 문서를 즉시 영어로 변환합니다. " +
      "첫 다운로드 이후에는 오프라인 캐시에서 자동으로 초기화되므로 개인정보가 외부로 유출되지 않습니다.",
  },
  {
    id: "support-ticket",
    title: "Customer Support Ticket",
    sub: "Billing & account inquiry",
    text:
      "안녕하세요. 어제 연간 구독 결제가 제 신용카드에서 두 번 중복 승인되었는데, 계정 화면에는 이용권이 하나만 표시됩니다. " +
      "주문번호 KR-48219 내역을 확인해 주시고 중복 결제된 금액을 환불해 주세요.",
  },
  {
    id: "news-lead",
    title: "News Lead",
    sub: "Hanja, acronyms & economic figures",
    text:
      "韓國과 미국 연구진은 차세대 AI 반도체 패키징 기술을 공동 개발하고 올해 하반기 시범 생산에 들어간다고 밝혔다. " +
      "양측은 이번 협력을 통해 에너지 효율을 32.5% 개선하고 R&D 비용을 크게 절감할 수 있을 것으로 기대했다.",
  },
  {
    id: "webtoon-dialogue",
    title: "Webtoon Dialogue",
    sub: "Colloquial banmal & quoted speech",
    text: "“야, 지금 몇 시인데 아직도 출발 안 했어?” 민수가 가방을 메며 소리쳤다. " +
      "심장이 두근두근 뛰었지만 지수는 웃으면서 “걱정 마, 지름길로 가면 딱 맞게 도착해!”라고 답했다.",
  },
  {
    id: "formal-email",
    title: "Honorific Formal Email",
    sub: "합쇼체 & business honorifics",
    text: "김 팀장님께, 요청하신 3분기 보안 점검 보고서와 수정 일정을 첨부하여 보내드립니다. " +
      "내일 오전 회의 전까지 검토해 주시면 감사하겠으며, 추가 문의 사항이 있으시면 언제든 말씀해 주십시오.",
  },
];

export const BASICS_PRESETS = [
  {
    id: "conditional-clause",
    title: "Conditional & Clause Order",
    sub: "Beam 1 vs 2 vs 4 phrasing",
    text:
      "만약 우리가 새벽 다섯 시에 출발했다면 정오가 되기 전에 산 정상에 무사히 도착했을 것입니다.",
  },
  {
    id: "proper-names",
    title: "Korean Names & Cities",
    sub: "Hangul romanization & institutions",
    text:
      "박지현 교수는 부산에서 열린 국제 인공지능 학회에서 경량 신경망 번역 모델의 성능을 발표했습니다.",
  },
  {
    id: "dense-compliance",
    title: "Dense Formal Clause",
    sub: "Subordinate modifier chain",
    text:
      "일시적인 네트워크 지연에도 불구하고 사용자 기기 내부에 저장된 모든 문서는 손실 없이 정상적으로 복구되었습니다.",
  },
  {
    id: "korean-idiom",
    title: "Idiomatic Expression",
    sub: "Literal vs natural English",
    text: "팀원들이 밤을 새워 원인을 찾은 끝에 마침내 까다로운 버그를 말끔히 해결했습니다.",
  },
];

export const SPEECH_LEVEL_TRIPLES = [
  {
    id: "meeting-update",
    title: "Project Status Report",
    note:
      "Identical proposition across 합쇼체 (formal deferential -습니다), 해요체 (polite informal -어요), and 해체 (casual banmal -어).",
    formal: "오늘 오후에 새로운 번역 모델을 배포하고 테스트 결과를 보고하겠습니다.",
    polite: "오늘 오후에 새로운 번역 모델을 배포하고 테스트 결과를 보고할게요.",
    banmal: "오늘 오후에 새 번역 모델을 배포하고 테스트 결과를 알려줄게.",
  },
  {
    id: "apology-delay",
    title: "Schedule Delay Notice",
    note:
      "Compare how English politeness markers shift when Korean endings move from -드립니다 to -드려요 to -해.",
    formal: "답변이 늦어져서 대단히 죄송합니다. 지금 바로 확인하여 회신드리겠습니다.",
    polite: "답변이 늦어져서 정말 죄송해요. 지금 바로 확인해서 답장드릴게요.",
    banmal: "답장이 늦어서 미안해. 지금 바로 확인해서 알려줄게.",
  },
  {
    id: "lunch-question",
    title: "Direct Question",
    note:
      "Korean speech levels encode social hierarchy at the clause-final verb ending without changing lexical verbs.",
    formal: "내일 오전 회의 자료를 이미 검토하셨습니까?",
    polite: "내일 오전 회의 자료는 벌써 확인하셨어요?",
    banmal: "내일 오전 회의 자료 벌써 다 봤어?",
  },
];

export const SUBJECT_DROP_PAIRS = [
  {
    id: "prodrop-laptop",
    title: "Dropped 'I' in Support Inquiry",
    note:
      "Korean routinely drops 1st-person subjects (제가) when pragmatic context implies the speaker; English requires an explicit pronoun.",
    proDrop: "어제 주문한 노트북이 아직 도착하지 않아서 배송 상태를 확인하고 싶습니다.",
    explicit: "제가 어제 주문한 노트북이 아직 도착하지 않아서 제가 배송 상태를 확인하고 싶습니다.",
  },
  {
    id: "prodrop-call",
    title: "Dropped 'I' & 'You' in Promise",
    note:
      "Both subject ('I') and recipient ('you') are omitted in natural Korean; MarianMT must infer them from -할게.",
    proDrop: "공항에 도착하자마자 바로 전화할게. 걱정하지 마.",
    explicit: "내가 공항에 도착하자마자 너에게 바로 전화할게. 너는 걱정하지 마.",
  },
  {
    id: "prodrop-finish",
    title: "Dropped Subject in Question",
    note:
      "Interrogative ending without an overt subject can resolve to 'you' or 'we' depending on context.",
    proDrop: "보고서를 벌써 다 작성해서 팀장님께 제출했나요?",
    explicit: "당신은 보고서를 벌써 다 작성해서 팀장님께 제출했나요?",
  },
];

export const PRACTICAL_SRT_SAMPLE = `1
00:00:01,200 --> 00:00:04,500
브라우저 안에서 실행되는 로컬 한국어 번역 데모에 오신 것을 환영합니다.

2
00:00:04,900 --> 00:00:08,800
OPUS-MT 모델은 외부 서버 연결 없이 한글 문장을 영어로 변환합니다.

3
00:00:09,200 --> 00:00:13,100
모든 자막 번호와 타임코드는 한 글자도 바뀌지 않고 그대로 유지됩니다.

4
00:00:13,500 --> 00:00:17,400
사용자의 대본이나 회의 자막은 브라우저 탭 밖으로 전송되지 않습니다.

5
00:00:17,800 --> 00:00:21,600
번역이 끝나면 .SRT, 수식 안전 CSV, 그리고 i18n JSON 파일로 내보낼 수 있습니다.
`;

export const PRACTICAL_CSV_SAMPLE = `bug_id,severity,component,ko_summary
BUG-201,High,Auth,"비밀번호 재설정 링크를 클릭하면 만료 오류가 계속 발생합니다"
BUG-202,Critical,Billing,"결제 완료 후에도 구독 상태가 무료 플랜으로 표시됩니다"
BUG-203,Medium,Exporter,"대용량 CSV 파일을 내보낼 때 모바일 사파리 탭이 멈춥니다"
BUG-204,Low,UI,"다크 모드에서 자막 미리보기 표의 테두리 대비가 너무 낮습니다"
BUG-205,High,Worker,"연속 번역 중 취소 버튼을 누르면 이전 작업 상태가 남아 있습니다"
`;

export const PRACTICAL_TXT_SAMPLE =
  `브라우저 내 WebAssembly 환경에서 동작하는 오프라인 한국어-영어 번역기는 보안 문서를 안전하게 처리합니다.

각 문단은 백그라운드 Web Worker에서 순차적으로 처리되므로 사용자 인터페이스가 멈추지 않습니다.

배치 작업이 완료되면 결과를 다국어 i18n JSON, 안전한 RFC 4180 CSV, 또는 텍스트로 저장할 수 있습니다.`;

export const WILD_PROBES = [
  {
    id: "spacing-errors",
    title: "Hangul Spacing Errors (띄어쓰기)",
    category: "Orthography",
    referenceGloss:
      "Missing Hangul word spaces (띄어쓰기) alter SentencePiece boundaries and can shift grammatical grouping.",
    labelA: "Unspaced Hangul",
    labelB: "Standard Spacing",
    inputA: "오늘저녁에친구랑같이집앞카페에서만나기로했어요.",
    inputB: "오늘 저녁에 친구랑 같이 집 앞 카페에서 만나기로 했어요.",
  },
  {
    id: "konglish-loanwords",
    title: "Konglish Loanwords",
    category: "Lexical Adaptation",
    referenceGloss:
      "Korean-coined English loanwords (핸드폰, 원룸, 아이쇼핑, 아르바이트) differ from standard English usage (mobile phone, studio apartment, window shopping, part-time job).",
    labelA: "Konglish-dense phrasing",
    labelB: "Plain Korean paraphrase",
    inputA: "핸드폰 배터리가 다 닳아서 원룸 근처 카페에서 노트북으로 아르바이트 지원서를 썼어요.",
    inputB:
      "휴대전화 전지가 다 되어서 작은 자취방 근처 가게에서 휴대용 컴퓨터로 시간제 일자리에 지원했어요.",
  },
  {
    id: "pro-drop",
    title: "Pro-Drop (Dropped Subjects & Objects)",
    category: "Zero Anaphora",
    referenceGloss:
      "Korean drops both subject and object when clear from discourse, forcing MarianMT to reconstruct English pronouns.",
    labelA: "Zero-pronoun Korean",
    labelB: "Explicit pronouns",
    inputA: "어제 빌려줬는데 벌써 다 읽었어? 재밌으면 주말에 또 빌려줄게.",
    inputB:
      "내가 어제 너에게 그 책을 빌려줬는데 네가 벌써 다 읽었어? 네가 재밌어하면 내가 주말에 또 빌려줄게.",
  },
  {
    id: "honorific-shifts",
    title: "Honorific Shifts (높임말 · 께서/드리다)",
    category: "Social Register",
    referenceGloss:
      "Subject honorific -께서/-시- and humble verb 드리다 reverse who acts on whom even with similar nouns.",
    labelA: "Humble / Honorific",
    labelB: "Plain non-honorific",
    inputA: "선생님께서 학생들에게 직접 사인하신 책을 한 권씩 선물해 주셨습니다.",
    inputB: "학생들이 선생님께 직접 쓴 편지를 한 통씩 드렸습니다.",
  },
  {
    id: "hanja-acronyms",
    title: "Mixed Hanja & Acronyms (漢字 + AI)",
    category: "Mixed Script",
    referenceGloss:
      "Korean headlines blend Hanja (韓·美, 前, 現) and Latin acronyms (AI, FTA, R&D) with Hangul particles.",
    labelA: "Hanja + Acronyms",
    labelB: "Pure Hangul expansion",
    inputA: "韓·美 양국은 AI 및 R&D 협력을 강화하고 前 장관의 자문을 반영하기로 합의했다.",
    inputB:
      "한국과 미국 양국은 인공지능 및 연구개발 협력을 강화하고 전직 장관의 자문을 반영하기로 합의했다.",
  },
  {
    id: "quoted-dialogue",
    title: "Quoted Dialogue & Quote-Aware Split",
    category: "Discourse & Quotes",
    referenceGloss:
      "Multi-sentence Korean quotes (“... ...”라고 말했다) must stay grouped with their reporting verb rather than splitting mid-quote.",
    labelA: "Multi-sentence Korean quote",
    labelB: "Direct unquoted sequence",
    inputA:
      "김 대리는 “서버가 복구되었습니다. 지금 바로 배포할까요?”라고 물었다. 모두 고개를 끄덕였다.",
    inputB: "서버가 복구되었습니다. 지금 바로 배포할까요? 모두 고개를 끄덕였다.",
  },
];

export const WILD_STRESS_CASES = [
  {
    id: "onomatopoeia-mimetics",
    title: "Onomatopoeia & Mimetics (의성어·의태어)",
    category: "Ideophones",
    note:
      "Korean has thousands of sound/manner ideophones (두근두근, 반짝반짝, 우르르, 아기자기) that rarely map 1:1 to English adverbs.",
    labelA: "Rich ideophones",
    labelB: "Plain descriptive verbs",
    inputA:
      "밤하늘의 별들이 반짝반짝 빛나고, 아이들은 설레는 마음에 가슴이 두근두근 뛰며 우르르 달려 나갔다.",
    inputB:
      "밤하늘의 별들이 밝게 빛나고, 아이들은 설레는 마음에 가슴이 빠르게 뛰며 한꺼번에 달려 나갔다.",
  },
  {
    id: "severe-spacing-collapse",
    title: "Severe Spacing Collapse",
    category: "Spacing Stress",
    note:
      "Tests SentencePiece Hangul tokenization when every space is removed from a 20-syllable clause.",
    labelA: "Zero spaces",
    labelB: "Standard Korean spacing",
    inputA: "내일아침아홉시까지회의실로모여서최종발표자료를점검합시다.",
    inputB: "내일 아침 아홉 시까지 회의실로 모여서 최종 발표 자료를 점검합시다.",
  },
  {
    id: "quote-preservation",
    title: "Nested Quotes & Exclamations",
    category: "Quote Segmentation",
    note:
      "Verifies quote-aware sentence splitting keeps quoted multi-sentence speech paired with its speaker clause.",
    labelA: "Quoted speech + reporting clause",
    labelB: "Separate flat sentences",
    inputA: "팀장은 “배포 준비가 끝났습니다! 바로 시작합시다.”라고 외친 뒤 화면을 열었다.",
    inputB: "배포 준비가 끝났습니다! 바로 시작합시다. 팀장은 그렇게 외친 뒤 화면을 열었다.",
  },
];

export const DEFAULT_TRIAGE_LABELS = [
  "billing and refund",
  "software bug or crash",
  "account access and security",
  "feature request",
  "urgent service outage",
];

export const TRIAGE_PRESETS = [
  {
    id: "ticket-billing",
    ticketId: "KO-4821",
    title: "Double Billing & Refund",
    sub: "Expected: billing and refund",
    text: "안녕하세요! 어제 제 카드로 연간 구독 요금 29달러가 두 번 중복 결제되었습니다. " +
      "중복 승인된 결제를 취소하고 환불 처리해 주시기 바랍니다.",
  },
  {
    id: "ticket-bug",
    ticketId: "KO-4822",
    title: "CSV Export Freeze / Crash",
    sub: "Expected: software bug or crash",
    text:
      "대용량 CSV 내보내기 버튼을 누르면 브라우저 탭이 즉시 멈추고 콘솔에 메모리 오류가 발생합니다. " +
      "5천 행이 넘는 표에서 매번 똑같이 재현됩니다.",
  },
  {
    id: "ticket-access",
    ticketId: "KO-4823",
    title: "2FA Locked Account",
    sub: "Expected: account access and security",
    text: "2단계 인증 앱이 설치된 휴대전화를 분실해서 제 계정에 로그인할 수 없습니다. " +
      "백업 코드도 작동하지 않으니 계정 접근 권한을 복구해 주세요.",
  },
  {
    id: "ticket-feature",
    ticketId: "KO-4824",
    title: "Keyboard Shortcuts & Dark Mode",
    sub: "Expected: feature request",
    text:
      "다음 업데이트에 자막 편집기용 사용자 지정 단축키와 고대비 다크 테마 옵션을 추가해 주시면 정말 편리할 것 같습니다.",
  },
  {
    id: "ticket-outage",
    ticketId: "KO-4825",
    title: "Production API Down (502)",
    sub: "Expected: urgent service outage",
    text:
      "긴급 상황입니다! 현재 운영 게이트웨이 서버가 20분째 완전히 중단되어 모든 고객에게 502 Bad Gateway 오류가 발생하고 있습니다!",
  },
];
