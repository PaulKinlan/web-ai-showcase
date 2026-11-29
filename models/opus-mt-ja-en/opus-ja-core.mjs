// Pure, zero-DOM core logic for Helsinki-NLP/opus-mt-ja-en (Xenova/opus-mt-ja-en, Apache-2.0):
//   - Canonical model metadata (encoder 50.71 MB + decoder_merged 58.00 MB = 108.71 MB q8 WASM)
//   - Japanese script composition analytics (Kanji, Hiragana, Katakana, Full-width, Latin)
//   - SentencePiece subword script classification & compression fertility calculation
//   - Japanese sentence segmentation & safe chunking under MarianMT's 512-token ceiling
//   - Deterministic word-level LCS diffing for Beam 1/2/4 & Keigo/Katakana/Zero-Pronoun stress labs
//   - Verbatim-timestamp .SRT parser & formatter, RFC 4180 CSV parser (auto-column), TXT batcher
//   - OWASP formula-injection-safe CSV & snapshot-aligned JSON/TXT exporters
//   - Dynamic res.classNames NLI probability mapper for Stage 2 Xenova/nli-deberta-v3-xsmall
//   - Curated presets across all 5 routes

export const UPSTREAM_REPO = "Helsinki-NLP/opus-mt-ja-en";
export const MODEL_REPO = "Xenova/opus-mt-ja-en";
export const LICENSE_NAME = "Apache-2.0";
export const LICENSE_URL = "https://www.apache.org/licenses/LICENSE-2.0";
export const MODEL_TASK = "translation";
export const MODEL_DTYPE = "q8";
export const MODEL_RUNTIME = "transformers.js";
export const ENCODER_FILE = "onnx/encoder_model_quantized.onnx";
export const DECODER_FILE = "onnx/decoder_model_merged_quantized.onnx";
export const ENCODER_BYTES = 50705822; // 50.71 MB
export const DECODER_BYTES = 58001744; // 58.00 MB
export const MODEL_TOTAL_BYTES = ENCODER_BYTES + DECODER_BYTES; // 108,707,566 B = 108.71 MB
export const MODEL_SIZE_MB = 108.71;
export const MODEL_VOCAB_SIZE = 60716;
export const MODEL_MAX_LENGTH = 512;

export const STAGE2_UPSTREAM_REPO = "Xenova/nli-deberta-v3-xsmall";
export const STAGE2_REPO = "Xenova/nli-deberta-v3-xsmall";
export const STAGE2_LICENSE = "MIT";
export const STAGE2_DTYPE = "q8";
export const STAGE2_SIZE_MB = 87.3;
export const COMBINED_MULTI_MB = 196.0;

/**
 * Analyze Japanese script composition (Kanji, Hiragana, Katakana, full-width symbols, Latin, digits).
 */
export function analyzeJapaneseText(rawText) {
  const text = String(rawText ?? "");
  let kanjiCount = 0;
  let hiraganaCount = 0;
  let katakanaCount = 0;
  let fullWidthCount = 0;
  let latinCount = 0;
  let digitCount = 0;
  let punctCount = 0;

  for (const ch of text) {
    if (/\p{Script=Han}/u.test(ch)) {
      kanjiCount++;
    } else if (/\p{Script=Hiragana}/u.test(ch)) {
      hiraganaCount++;
    } else if (/\p{Script=Katakana}/u.test(ch) || ch === "ー" || /[\uFF66-\uFF9F]/.test(ch)) {
      katakanaCount++;
    } else if (/[\uFF01-\uFF5E]/.test(ch)) {
      fullWidthCount++;
    } else if (/[A-Za-z]/.test(ch)) {
      latinCount++;
    } else if (/[0-9]/.test(ch)) {
      digitCount++;
    } else if (/[^\s]/.test(ch)) {
      punctCount++;
    }
  }

  const jaChars = kanjiCount + hiraganaCount + katakanaCount;
  const denom = Math.max(1, jaChars);
  const kanjiPct = Math.round((kanjiCount / denom) * 100);
  const hiraganaPct = Math.round((hiraganaCount / denom) * 100);
  const katakanaPct = Math.round((katakanaCount / denom) * 100);

  let scriptHint = "No Japanese detected";
  if (jaChars > 0) {
    if (kanjiCount > 0 && hiraganaCount > 0 && katakanaCount > 0) {
      scriptHint = "Kanji + Hiragana + Katakana";
    } else if (kanjiCount === 0 && hiraganaCount > 0 && katakanaCount === 0) {
      scriptHint = "Hiragana-only";
    } else if (katakanaCount >= jaChars * 0.5) {
      scriptHint = "Katakana-heavy";
    } else if (kanjiCount > 0 && hiraganaCount > 0) {
      scriptHint = "Kanji + Hiragana";
    } else if (kanjiCount > 0 && katakanaCount > 0) {
      scriptHint = "Kanji + Katakana";
    } else if (kanjiCount > 0) {
      scriptHint = "Kanji-only";
    } else {
      scriptHint = "Kana";
    }
    if (latinCount > 3) {
      scriptHint += " + Latin";
    }
  } else if (latinCount > 0) {
    scriptHint = "Latin / English";
  }

  return {
    totalChars: [...text].length,
    nonSpaceChars: [...text.replace(/\s+/g, "")].length,
    jaChars,
    kanjiCount,
    hiraganaCount,
    katakanaCount,
    fullWidthCount,
    latinCount,
    digitCount,
    punctCount,
    kanjiPct,
    hiraganaPct,
    katakanaPct,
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
  if (/\p{Script=Han}/u.test(clean)) return "kanji";
  if (/\p{Script=Katakana}/u.test(clean) || clean.includes("ー")) return "katakana";
  if (/\p{Script=Hiragana}/u.test(clean)) return "hiragana";
  if (/[A-Za-z]/.test(clean)) return "latin";
  if (/[0-9０-９]/.test(clean)) return "digit";
  return "punct";
}

/**
 * Compute SentencePiece subword compression fertility across Japanese scripts.
 */
export function computeSubwordFertility(sourceText, tokens = []) {
  const analysis = analyzeJapaneseText(sourceText);
  const nonSpecial = (Array.isArray(tokens) ? tokens : []).filter((t) => {
    const p = String(t?.piece ?? "");
    return p !== "</s>" && p !== "<s>" && p !== "<pad>";
  });

  const counts = {
    kanji: 0,
    hiragana: 0,
    katakana: 0,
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
  const charsPerToken = tokenCount > 0 ? Math.round((charCount / tokenCount) * 100) / 100 : 0;
  const fertility = charCount > 0 ? Math.round((tokenCount / charCount) * 100) / 100 : 0;

  return {
    charCount,
    tokenCount,
    totalIds: Array.isArray(tokens) ? tokens.length : 0,
    charsPerToken,
    fertility,
    counts,
    analysis,
  };
}

/**
 * Segment Japanese (and mixed Japanese/English) text into sentence-sized chunks under MarianMT's
 * 512-token context limit. Preserves paired Japanese closing quotes/brackets (」』）】》) with
 * their sentence, respects paragraph breaks, and splits long runs on Japanese clause punctuation.
 */
export function splitJapaneseSentences(rawText, { maxChars = 220 } = {}) {
  const normalized = String(rawText ?? "").replace(/\r\n?/g, "\n").trim();
  if (!normalized) return [];
  const cap = Math.max(40, Math.floor(Number(maxChars) || 220));

  const paragraphs = normalized
    .split(/\n+/)
    .map((p) => p.trim())
    .filter(Boolean);

  const out = [];
  for (const para of paragraphs) {
    const rawParts = [];
    let buf = "";
    let depth = 0;
    const chars = [...para];
    for (let i = 0; i < chars.length; i++) {
      const ch = chars[i];
      buf += ch;
      if (/[「『（【《(]/.test(ch)) {
        depth++;
        continue;
      }
      if (/[」』）】》)]/.test(ch)) {
        depth = Math.max(0, depth - 1);
        continue;
      }
      const isJaEnd = ch === "。" || ch === "！" || ch === "？";
      const isAsciiEnd = (ch === "." || ch === "!" || ch === "?") &&
        (i === chars.length - 1 || /\s/.test(chars[i + 1])) &&
        !/\d/.test(chars[i - 1] || "");
      if (isJaEnd || isAsciiEnd) {
        let closedQuote = false;
        while (
          i + 1 < chars.length &&
          /[」』）】》”’\])"']/.test(chars[i + 1])
        ) {
          i++;
          buf += chars[i];
          if (/[」』）】》)]/.test(chars[i])) {
            depth = Math.max(0, depth - 1);
          }
          closedQuote = true;
        }
        // Only split when quote/bracket depth is 0 and not followed by quotative と/っ
        if (depth > 0) continue;
        if (
          closedQuote && i + 1 < chars.length && (chars[i + 1] === "と" || chars[i + 1] === "っ")
        ) {
          continue;
        }
        const trimmed = buf.trim();
        if (trimmed) rawParts.push(trimmed);
        buf = "";
      }
    }
    if (buf.trim()) rawParts.push(buf.trim());

    for (const part of rawParts) {
      if ([...part].length <= cap) {
        out.push(part);
        continue;
      }
      const clauses = part
        .split(/(?<=[、，：,;])/u)
        .map((s) => s.trim())
        .filter(Boolean);
      let chunk = "";
      for (const clause of clauses) {
        const clauseLen = [...clause].length;
        if (clauseLen > cap) {
          if (chunk) {
            out.push(chunk.trim());
            chunk = "";
          }
          const cArr = [...clause];
          for (let j = 0; j < cArr.length; j += cap) {
            const slice = cArr.slice(j, j + cap).join("").trim();
            if (slice) out.push(slice);
          }
          continue;
        }
        if ([...chunk].length + clauseLen > cap && chunk) {
          out.push(chunk.trim());
          chunk = clause;
        } else {
          chunk = chunk ? `${chunk}${clause}` : clause;
        }
      }
      if (chunk.trim()) out.push(chunk.trim());
    }
  }
  return out;
}

/**
 * Compute live translation throughput, length ratio, and English word counts.
 */
export function computeTranslationMetrics(
  { source, translation, inTokens = 0, outTokens = 0, ms = 0 },
) {
  const srcChars = [...String(source ?? "").trim()].length;
  const tgtText = String(translation ?? "").trim();
  const tgtChars = [...tgtText].length;
  const enWords = tgtText ? tgtText.split(/\s+/).filter(Boolean).length : 0;
  const safeMs = Math.max(0.1, Number(ms) || 0);
  const tokensPerSec = outTokens > 0 ? Math.round((outTokens / (safeMs / 1000)) * 10) / 10 : 0;
  const charsPerSec = srcChars > 0 ? Math.round((srcChars / (safeMs / 1000)) * 10) / 10 : 0;
  const tokenRatio = inTokens > 0 ? Math.round((outTokens / inTokens) * 100) / 100 : 0;
  const charRatio = srcChars > 0 ? Math.round((tgtChars / srcChars) * 100) / 100 : 0;

  return {
    srcChars,
    tgtChars,
    enWords,
    inTokens,
    outTokens,
    tokenRatio,
    charRatio,
    tokensPerSec,
    charsPerSec,
    ms: Math.round(Number(ms) || 0),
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

// ── SRT Subtitle Parser & Formatter ──────────────────────────────────────────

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
  return cues
    .map((cue, idx) => {
      const index = cue.index ?? String(idx + 1);
      const timing = cue.timingLine || `${cue.start} --> ${cue.end}${cue.trailingSettings || ""}`;
      const en = sanitizeSrtBody(cue.translation ?? "");
      const ja = sanitizeSrtBody(cue.sourceText ?? "");
      const body = bilingual && en && ja ? `${en}\n${ja}` : en || ja;
      return `${index}\n${timing}\n${body}`;
    })
    .join("\n\n") + "\n";
}

// ── RFC 4180 CSV Parser & OWASP Formula-Safe Exporters ───────────────────────

const JA_CHAR_RE = /[\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}]/u;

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

export function parseCsv(rawText) {
  const normalized = String(rawText ?? "").replace(/^\uFEFF/, "").replace(/\r\n?/g, "\n").trim();
  if (!normalized) throw new Error("CSV input is empty.");

  const firstLine = normalized.split("\n")[0] || "";
  const delim = firstLine.includes("\t") && !firstLine.includes(",") ? "\t" : ",";
  const records = parseDelimitedRecords(normalized, delim);
  if (records.length < 2) {
    throw new Error("CSV requires a header row and at least one data row.");
  }

  const headers = records[0].map((h, i) => h.trim() || `col_${i + 1}`);
  const rows = records.slice(1).map((cols) => {
    const obj = {};
    for (let i = 0; i < headers.length; i++) {
      obj[headers[i]] = (cols[i] ?? "").trim();
    }
    return obj;
  });

  // Auto-detect Japanese text column: score actual Japanese character presence first (tie-broken by
  // preferred column names), falling back to preferredNames alone if no column contains Japanese.
  const preferredNames = [
    "ja_title",
    "ja_text",
    "japanese",
    "ja",
    "jp",
    "source",
    "text",
    "title",
    "name",
    "description",
    "body",
    "comment",
    "subtitle",
  ];
  const prefRank = (h) => {
    const idx = preferredNames.indexOf(h.toLowerCase());
    return idx >= 0 ? idx : preferredNames.length;
  };
  let defaultTextCol = "";
  let bestScore = 0;
  for (const h of headers) {
    const score = rows.reduce((acc, r) => acc + (JA_CHAR_RE.test(r[h] || "") ? 1 : 0), 0);
    if (
      score > bestScore ||
      (score > 0 && score === bestScore && prefRank(h) < prefRank(defaultTextCol))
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
 * Parse Japanese .txt document into sequential translation segments using Japanese terminators (。？！).
 */
export function parseTxtDocument(rawText) {
  const normalized = String(rawText ?? "").replace(/^\uFEFF/, "").trim();
  if (!normalized) throw new Error("Document text input is empty.");
  const segments = splitJapaneseSentences(normalized, { maxChars: 220 });
  if (segments.length === 0) throw new Error("No translatable Japanese sentences found.");
  return segments.map((sourceText, idx) => ({
    index: String(idx + 1),
    sourceText,
    metaSummary: `${[...sourceText].length} chars`,
  }));
}

// OWASP formula-injection pattern matching leading whitespace + trigger characters (=, +, -, @, TAB, CR).
const FORMULA_INJECTION_RE = /^[\t\r\n ]*[=+\-@\t\r]/;

/**
 * Neutralize spreadsheet formula prefixes and quote per RFC 4180.
 */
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

/**
 * Format batch translation results as formula-safe RFC 4180 CSV with explicit headers even on 0 rows.
 */
export function formatBatchCsv(mode, items, headers = []) {
  const safeItems = Array.isArray(items) ? items : [];
  if (mode === "srt") {
    const head = [
      "cue_index",
      "timestamp",
      "ja_source",
      "en_translation",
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
    const head = ["segment_index", "ja_source", "en_translation", "in_tokens", "out_tokens", "ms"];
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
  const head = [...cols, "en_translation", "in_tokens", "out_tokens", "ms"];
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
    `OPUS-MT JA->EN (${UPSTREAM_REPO} via ${MODEL_REPO}, ${LICENSE_NAME})`,
    `Beams: ${numBeams} | Latency: ${Math.round(ms)} ms`,
    "",
    "--- Japanese Source ---",
    String(source ?? "").trim(),
    "",
    "--- English Translation ---",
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

// ── Stage 2 Multi-Model Dynamic NLI Mapping & Triage Exporters ───────────────

/**
 * Dynamically map zero-shot-text/worker.js NLI output using `res.classNames` rather than
 * hardcoded indices, because DeBERTa-v3-xsmall's id2label ordering places entailment at index 1.
 */
export function mapNliClassProbabilities(nliRows, classNames) {
  const names = Array.isArray(classNames) && classNames.length > 0
    ? classNames.map((n) => String(n).toLowerCase())
    : ["contradiction", "neutral", "entailment"];

  const findIdx = (needle, fallback) => {
    const idx = names.findIndex((n) => n.includes(needle));
    return idx >= 0 ? idx : fallback;
  };

  const entailIdx = findIdx("entail", Math.min(2, names.length - 1));
  const contraIdx = findIdx("contra", 0);
  const neutralIdx = findIdx(
    "neutr",
    [0, 1, 2].find((i) => i !== entailIdx && i !== contraIdx && i < names.length) ?? 1,
  );

  const rows = (Array.isArray(nliRows) ? nliRows : []).map((row) => {
    const probs = Array.isArray(row?.probs) ? row.probs : [];
    const logits = Array.isArray(row?.logits) ? row.logits : [];
    return {
      label: String(row?.label ?? ""),
      entailment: Number.isFinite(probs[entailIdx]) ? probs[entailIdx] : 0,
      neutral: Number.isFinite(probs[neutralIdx]) ? probs[neutralIdx] : 0,
      contradiction: Number.isFinite(probs[contraIdx]) ? probs[contraIdx] : 0,
      entailmentLogit: Number.isFinite(logits[entailIdx]) ? logits[entailIdx] : 0,
      neutralLogit: Number.isFinite(logits[neutralIdx]) ? logits[neutralIdx] : 0,
      contradictionLogit: Number.isFinite(logits[contraIdx]) ? logits[contraIdx] : 0,
    };
  });

  return {
    classNames: names,
    indices: {
      entailment: entailIdx,
      neutral: neutralIdx,
      contradiction: contraIdx,
    },
    rows,
  };
}

export function formatTriageCsv(
  scored = [],
  mappedNli = [],
  { jaText = "", enTranslation = "" } = {},
) {
  const head = [
    "rank",
    "queue_label",
    "score",
    "entailment",
    "neutral",
    "contradiction",
    "japanese_ticket",
    "english_translation",
  ];
  const lines = [head.map(escapeCsvCell).join(",")];
  const nliByLabel = new Map((Array.isArray(mappedNli) ? mappedNli : []).map((r) => [r.label, r]));
  (Array.isArray(scored) ? scored : []).forEach((item, idx) => {
    const nli = nliByLabel.get(item.label) || {};
    lines.push(
      [
        idx + 1,
        item.label,
        Number(item.score ?? 0).toFixed(6),
        Number(nli.entailment ?? 0).toFixed(6),
        Number(nli.neutral ?? 0).toFixed(6),
        Number(nli.contradiction ?? 0).toFixed(6),
        jaText,
        enTranslation,
      ]
        .map(escapeCsvCell)
        .join(","),
    );
  });
  return lines.join("\r\n") + "\r\n";
}

export function formatTriageJson({
  presetLabel = "Custom Ticket",
  jaText = "",
  enTranslation = "",
  queues = [],
  multiLabel = true,
  stage1Ms = 0,
  stage2Ms = 0,
  nanCount = 0,
  classNames = [],
  scored = [],
  mappedNli = [],
}) {
  return JSON.stringify(
    {
      route: "models/opus-mt-ja-en/multi-model/",
      presetLabel,
      stage1Translation: {
        upstreamModel: UPSTREAM_REPO,
        onnxRepo: MODEL_REPO,
        license: LICENSE_NAME,
        dtype: MODEL_DTYPE,
        ms: stage1Ms,
        japaneseSource: jaText,
        englishTranslation: enTranslation,
      },
      stage2Triage: {
        upstreamModel: STAGE2_UPSTREAM_REPO,
        onnxRepo: STAGE2_REPO,
        license: STAGE2_LICENSE,
        dtype: STAGE2_DTYPE,
        ms: stage2Ms,
        multiLabel: Boolean(multiLabel),
        classNames,
        queues,
        scored,
        nliBreakdown: mappedNli,
      },
      nanCount,
      exportedAt: new Date().toISOString(),
    },
    null,
    2,
  );
}

// ── Curated Presets Across All 5 Routes ──────────────────────────────────────

export const OVERVIEW_PRESETS = [
  {
    id: "tech-browser",
    title: "Tech / Browser AI",
    sub: "Katakana + Kanji",
    text:
      "最新のAI翻訳モデルは、ブラウザ上のWebAssemblyだけで高速に動作します。データを外部サーバーへ送信しないため、企業の機密文書も安全に翻訳できます。",
  },
  {
    id: "kyoto-travel",
    title: "Kyoto Travel Guide",
    sub: "Kanji + Hiragana",
    text:
      "京都駅から地下鉄に乗ると、十五分ほどで古いお寺が並ぶ東山エリアに到着します。秋の紅葉シーズンは混雑するため、朝早く出発するのがおすすめです。",
  },
  {
    id: "business-keigo",
    title: "Business Keigo Email",
    sub: "Honorifics (敬語)",
    text:
      "平素は格別のご高配を賜り、厚く御礼申し上げます。先ほどお送りいただいた契約書の内容を確認いたしましたので、修正案を添付にてご送付いたします。",
  },
  {
    id: "anime-casual",
    title: "Anime / Casual Dialogue",
    sub: "Colloquial + 「」",
    text:
      "「ちょっと待ってよ！そんな難しいこと、一人でできるわけないじゃん。」と彼女は笑いながら言った。",
  },
  {
    id: "news-wire",
    title: "News Wire",
    sub: "Formal Reporting",
    text:
      "気象庁の発表によると、今週末は強い寒気の影響で日本海側を中心に大雪となる見込みです。交通機関の乱れに十分ご注意ください。",
  },
];

export const BASICS_PRESETS = [
  {
    id: "sov-clause",
    title: "SOV Clause Reordering",
    sub: "Verb-final Japanese → SVO",
    text: "昨日私が駅前の本屋で買った技術書は、とても分かりやすかった。",
  },
  {
    id: "script-kanji",
    title: "Script Trio · Formal Kanji",
    sub: "Dense Kanji compounds",
    text: "本日、新しい高速ブラウザ翻訳ソフトウェアを公開しました。",
  },
  {
    id: "script-hiragana",
    title: "Script Trio · All-Hiragana",
    sub: "No Kanji boundaries",
    text: "ほんじつ、あたらしいこうそくぶらうざほんやくそふとうぇあをこうかいしました。",
  },
  {
    id: "script-katakana",
    title: "Script Trio · Katakana Tech",
    sub: "Loanword phonetics",
    text: "ブラウザ上でオンデマンドのニューラル翻訳エンジンがローカル動作します。",
  },
];

export const SCRIPT_FERTILITY_TRIO = [
  {
    id: "kanji-form",
    label: "Formal Kanji + Kana",
    text: "私は毎日ブラウザで新しい日本語の文章を翻訳しています。",
  },
  {
    id: "hiragana-form",
    label: "All-Hiragana (Children's / No Kanji)",
    text: "わたしはまいにちぶらうざであたらしいにほんごのぶんしょうをほんやくしています。",
  },
  {
    id: "katakana-form",
    label: "Katakana-Heavy Tech Loanwords",
    text: "ブラウザのクライアントワーカーでニューラルモデルのシステムテストを実行します。",
  },
];

export const PRACTICAL_SRT_SAMPLE = `1
00:00:01,200 --> 00:00:04,500
皆さんこんにちは、ローカルWeb AIチュートリアルへようこそ。

2
00:00:04,800 --> 00:00:08,600
今日はブラウザだけで日本語の字幕を翻訳する方法を紹介します。

3
00:00:09,000 --> 00:00:13,100
データは一切クラウドへ送信されず、すべて自分の端末内で処理されます。

4
00:00:13,500 --> 00:00:17,400
オフライン環境でもキャッシュされたモデルがすぐに起動します。

5
00:00:17,800 --> 00:00:21,500
タイムスタンプと字幕番号はそのまま維持されます。

6
00:00:21,900 --> 00:00:25,600
ぜひお気に入りの動画や講義資料で試してみてください。
`;

export const PRACTICAL_CSV_SAMPLE = `sku,category,price_jpy,ja_title
JP-101,Audio,14800,ノイズキャンセリング搭載ワイヤレスヘッドホン
JP-102,Keyboard,18500,日本語配列メカニカルキーボード（静音赤軸）
JP-103,Tea,2400,京都宇治産オーガニック抹茶パウダー 100g
JP-104,Stationery,1650,万年筆用ブルーブラックインクボトル 50ml
JP-105,Travel,6800,軽量USB-C急速充電器（海外対応プラグ付き）
JP-106,Kitchen,4200,保温機能付きステンレス製ドリップケトル
`;

export const PRACTICAL_TXT_SAMPLE =
  `東京駅の新幹線ホームでは、発車の十分前から乗車案内が始まります。大きなスーツケースをお持ちのお客様は、車両の最後部にある荷物スペースをご利用ください！車内では無料Wi-Fiに接続できますか？ご不明な点がございましたら、お近くの乗務員までお気軽にお声がけください。`;

export const WILD_STRESS_CASES = [
  {
    id: "keigo-vs-casual",
    title: "Keigo (敬語) vs Casual (タメ口)",
    category: "Register Shift",
    labelA: "Polite Business Keigo (敬語)",
    textA: "恐れ入りますが、明日の会議の資料を本日中にご共有いただけますでしょうか。",
    labelB: "Casual Speech (タメ口)",
    textB: "悪いけど、明日の会議の資料を今日中に送ってくれる？",
    note:
      "Both sentences ask for tomorrow's meeting slides today, testing whether MarianMT preserves polite request register vs casual tone.",
  },
  {
    id: "katakana-loanwords",
    title: "Katakana Loanwords & Wasei-eigo",
    category: "Transliteration",
    labelA: "Katakana Tech Loanwords",
    textA: "ブラウザのアップデート後にパソコンのリモートデスクトップがフリーズしました。",
    labelB: "Native Kanji Technical Equivalent",
    textB: "閲覧ソフトの更新後に個人用計算機の遠隔画面が停止しました。",
    note:
      "Tests Katakana phonetic loanword decoding (ブラウザ→browser, パソコン→PC, フリーズ→freeze) vs pure Sino-Japanese Kanji compounds.",
  },
  {
    id: "zero-pronoun",
    title: "Zero-Pronoun Subject Omission",
    category: "Pro-Drop",
    labelA: "Omitted Subjects (Zero-Pronoun)",
    textA: "食べた。明日行きます。もう終わりましたか。",
    labelB: "Explicit Pronouns Restored",
    textB: "私は昼ご飯を食べました。私は明日東京に行きます。あなたはもう仕事を終えましたか。",
    note:
      "Japanese routinely drops subjects ('I/you/it'). Without context, MarianMT must guess a pronoun (often 'I', 'he', or 'we') or keep it ambiguous.",
  },
  {
    id: "fullwidth-vs-halfwidth",
    title: "Full-Width vs Half-Width Numbers",
    category: "Unicode Width",
    labelA: "Full-Width Digits & Latin (０-９Ａ-Ｚ)",
    textA:
      "２０２６年１１月、ＡＩモデルは１０８ＭＢのメモリで動作し、精度は９４．５％に達しました！",
    labelB: "Half-Width ASCII Digits & Latin (0-9A-Z)",
    textB: "2026年11月、AIモデルは108MBのメモリで動作し、精度は94.5%に達しました!",
    note:
      "Full-width Japanese digits/letters (２０２６, ＡＩ, ％) vs ASCII half-width equivalents — tests SentencePiece NFKC normalization.",
  },
  {
    id: "idiom-neko",
    title: "猫の手も借りたい (Idiom)",
    category: "Idiom · Isolated vs Context",
    labelA: "Isolated Idiom",
    textA: "猫の手も借りたい。",
    labelB: "Contextual Usage",
    textB: "年末の締め切り前は忙しすぎて、本当に猫の手も借りたいほどです。",
    note:
      "Literally 'want to borrow even a cat's paw' — means 'swamped / desperately short-handed'.",
  },
  {
    id: "idiom-saru",
    title: "猿も木から落ちる (Proverb)",
    category: "Proverb · Isolated vs Context",
    labelA: "Isolated Proverb",
    textA: "猿も木から落ちる。",
    labelB: "Contextual Usage",
    textB: "ベテランのエンジニアでも設定ミスをすることがある。猿も木から落ちるというものだ。",
    note: "Literally 'even monkeys fall from trees' — equivalent to 'even experts make mistakes'.",
  },
];

export const PARAGRAPH_STRESS_CASES = [
  {
    id: "ja-support-report",
    title: "7-Sentence Japanese Technical Incident Report (~260 chars)",
    text:
      "今朝九時ごろから、東京データセンターの認証サーバーで応答遅延が発生しました。多くのユーザーがログイン画面でタイムアウトエラーに遭遇しました。エンジニアチームは直ちにログを調査し、キャッシュ設定の不具合を特定しました。午前十時十五分に修正パッチを適用し、負荷分散を再調整しました。その結果、すべてのサービスは正常な速度に回復しました。現在は追加の監視アラートを有効にして再発防止に努めています。ご不便をおかけしたお客様に深くお詫び申し上げます。",
  },
  {
    id: "ja-product-launch",
    title: "6-Sentence Japanese Local-First Product Announcement (~240 chars)",
    text:
      "本日、ブラウザ完結型の日本語翻訳スタジオを公開しました。このアプリは百八メガバイトのニューラルモデルを端末内にキャッシュします。一度読み込めば、飛行機の中やオフライン環境でも高速に翻訳できます。字幕ファイルや商品カタログの一括処理にも対応しています。すべての処理はローカルのWebAssemblyワーカー内で完結します。プライバシーを重視するチームに最適な設計です。",
  },
];

export const DEFAULT_TRIAGE_QUEUES =
  "billing refund, technical bug, shipping delivery, feature feedback";

export const MULTI_MODEL_PRESETS = [
  {
    id: "ticket-billing",
    label: "Billing / Double Charge",
    text:
      "昨日クレジットカードで月額プランを更新したのですが、請求が二重に引き落とされているようです。注文番号JP-8842の返金手続きをお願いできますか。",
  },
  {
    id: "ticket-tech",
    label: "Login / 2FA Technical Bug",
    text:
      "最新のアップデート後、ブラウザからアカウントにログインしようとすると二段階認証のコード入力画面でエラー500が表示され、先に進めません。",
  },
  {
    id: "ticket-shipping",
    label: "Shipping / Damaged Parcel",
    text:
      "先週金曜日に注文したキーボードが先ほど届きましたが、外箱が大きく潰れており、中のキーキャップが一つ破損していました。交換品を再発送してください。",
  },
  {
    id: "ticket-feedback",
    label: "Feature Request / Praise",
    text:
      "オフライン翻訳機能はとても便利で毎日使っています！次回アップデートでダークモードのショートカットキーとSRT一括出力機能も追加してほしいです。",
  },
];
