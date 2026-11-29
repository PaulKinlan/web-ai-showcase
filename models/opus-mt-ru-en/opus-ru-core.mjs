// Pure, zero-DOM core logic for Helsinki-NLP/opus-mt-ru-en (Xenova/opus-mt-ru-en, CC-BY-4.0):
//   - Canonical model metadata (encoder 51.63 MB + decoder_merged 58.93 MB = 110.56 MB q8 WASM)
//   - Multi-model Stage 2 metadata (Xenova/nli-deberta-v3-xsmall, 87.25 MB q8 WASM, ~198 MB total)
//   - Cyrillic / ё / Latin script analytics, SentencePiece fertility & translation throughput metrics
//   - Russian sentence segmentation keeping abbreviations, initials, decimals, and closing quotes intact
//   - Deterministic LCS word-level diffing for Beam 1/2/4, ё/е, case word-order, and false-friend labs
//   - Verbatim-timestamp .SRT parser & lossless sanitized .SRT formatter (collapses /-{2,}>/g & blank lines)
//   - RFC 4180 CSV/TSV parser & OWASP formula-injection-safe CSV (explicit headers on 0 rows) + JSON/TXT exports
//   - Dynamic res.classNames NLI logit/probability mapping for Stage 2 DeBERTa-v3 zero-shot triage
//   - Curated presets across all 5 routes (Overview, Basics, Practical, Wild, Multi-model)

export const SLUG = "opus-mt-ru-en";
export const UPSTREAM_MODEL = "Helsinki-NLP/opus-mt-ru-en";
export const ONNX_REPO = "Xenova/opus-mt-ru-en";
export const TASK = "translation";
export const DTYPE = "q8";
export const DEVICE = "wasm";
export const RUNTIME = "transformers.js";
export const LICENSE_NAME = "CC-BY-4.0";
export const LICENSE_URL = "https://creativecommons.org/licenses/by/4.0/";

export const ENCODER_FILE = "onnx/encoder_model_quantized.onnx";
export const DECODER_FILE = "onnx/decoder_model_merged_quantized.onnx";
export const ENCODER_BYTES = 51628446; // 51.63 MB
export const DECODER_BYTES = 58931576; // 58.93 MB
export const MODEL_TOTAL_BYTES = ENCODER_BYTES + DECODER_BYTES; // 110,560,022 B = 110.56 MB
export const MODEL_SIZE_MB = Number((MODEL_TOTAL_BYTES / 1e6).toFixed(2)); // 110.56
export const MODEL_VOCAB_SIZE = 62518;
export const MODEL_MAX_LENGTH = 512;

export const DEBERTA_ONNX_REPO = "Xenova/nli-deberta-v3-xsmall";
export const DEBERTA_BYTES = 87246587; // 87.25 MB
export const DEBERTA_SIZE_MB = Number((DEBERTA_BYTES / 1e6).toFixed(2)); // 87.25
export const DEBERTA_LICENSE = "MIT";
export const COMBINED_MULTI_MB = Number(((MODEL_TOTAL_BYTES + DEBERTA_BYTES) / 1e6).toFixed(2)); // 197.81 (~198 MB)

const ABBREV_RE =
  /(?:^|[\s(«"'])(?:т\.д|т\.п|т\.е|т\.к|и т\.д|и т\.п|г|гг|в|вв|ул|пр|д|кв|стр|рис|табл|см|ср|прим|проф|акад|доц|д-р|к\.т\.н|руб|коп|млн|млрд|тыс|шт|экз|др|пр)\.?$/i;

/**
 * Analyze script composition of Russian / mixed Cyrillic-Latin text.
 */
export function analyzeRussianText(rawText) {
  const text = String(rawText ?? "");
  let cyrillicCount = 0;
  let yoCount = 0;
  let latinCount = 0;
  let digitCount = 0;
  let punctCount = 0;

  for (const ch of text) {
    if (/\p{Script=Cyrillic}/u.test(ch)) {
      cyrillicCount++;
      if (ch === "ё" || ch === "Ё") yoCount++;
    } else if (/[A-Za-z]/.test(ch)) {
      latinCount++;
    } else if (/[0-9]/.test(ch)) {
      digitCount++;
    } else if (/[^\s]/.test(ch)) {
      punctCount++;
    }
  }

  const words = text.trim() ? text.trim().split(/\s+/).filter(Boolean) : [];
  let scriptHint = "No Cyrillic detected";
  if (cyrillicCount > 0) {
    if (latinCount > 3) {
      scriptHint = yoCount > 0 ? "Cyrillic (with ё) + Latin" : "Cyrillic + Latin (Mixed)";
    } else {
      scriptHint = yoCount > 0 ? "Cyrillic (Russian · with ё)" : "Cyrillic (Russian)";
    }
  } else if (latinCount > 0) {
    scriptHint = "Latin / English";
  }

  return {
    totalChars: [...text].length,
    nonSpaceChars: [...text.replace(/\s+/g, "")].length,
    wordCount: words.length,
    cyrillicCount,
    yoCount,
    latinCount,
    digitCount,
    punctCount,
    scriptHint,
  };
}

/**
 * Segment Russian (and mixed Cyrillic/English) text into sentence-sized chunks under
 * MarianMT's 512-token window. Preserves common Russian abbreviations, initials, decimals,
 * and trailing closing quotes/brackets with their sentence.
 */
export function splitRussianSentences(rawText, { maxChars = 260 } = {}) {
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
        // Consume repeated terminators like "?!" or "..."
        while (i + 1 < chars.length && /[.!?…]/.test(chars[i + 1])) {
          i++;
          buf += chars[i];
        }
        // Attach closing Russian/ASCII quotes or brackets to the sentence
        let closing = "";
        let j = i;
        while (j + 1 < chars.length && /[»”’"')\]}]/.test(chars[j + 1])) {
          j++;
          closing += chars[j];
        }

        const nextAfterClose = j + 1 < chars.length ? chars[j + 1] : "";
        const prevChar = i > 0 ? chars[i - 1] : "";
        const isDecimal = ch === "." && /\d/.test(prevChar) && /\d/.test(chars[i + 1] || "");
        const isInitial = ch === "." && /(?:^|\s)[А-ЯЁA-Z]$/.test(buf.slice(0, -1));
        const isAbbrev = ch === "." && ABBREV_RE.test(buf.slice(0, -1));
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
      // Subdivide overlong sentences cleanly at clauses (; : — ,) or spaces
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
 * Compute live translation throughput, SentencePiece subword fertility, and length ratios.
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
  const srcWords = srcText ? srcText.split(/\s+/).filter(Boolean).length : 0;
  const enWords = tgtText ? tgtText.split(/\s+/).filter(Boolean).length : 0;
  const safeMs = Math.max(0.1, Number(ms) || 0);
  const validIn = Number.isFinite(inTokens) ? Math.max(0, inTokens) : 0;
  const validOut = Number.isFinite(outTokens) ? Math.max(0, outTokens) : 0;
  const tokensPerSec = validOut > 0 && Number.isFinite(ms) && ms > 0
    ? Math.round((validOut / (safeMs / 1000)) * 10) / 10
    : 0;
  const fertility = srcWords > 0 && validIn > 0 ? Math.round((validIn / srcWords) * 100) / 100 : 0;
  const tokenRatio = validIn > 0 ? Math.round((validOut / validIn) * 100) / 100 : 0;
  const charRatio = srcChars > 0 ? Math.round((tgtChars / srcChars) * 100) / 100 : 0;

  return {
    srcChars,
    srcWords,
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
 * Compute a lightweight deterministic word-level LCS diff between two English translations.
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
 *   - Collapses blank lines (`\n{2,}`) into single line breaks so cues never split into phantom blocks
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
 */
export function formatSrt(cues, { bilingual = false } = {}) {
  const list = Array.isArray(cues) ? cues : [];
  if (list.length === 0) return "";
  return (
    list
      .map((cue, idx) => {
        const num = sanitizeSrtBody(cue.index || String(idx + 1)).replace(/\n/g, " ");
        const timing = cue.timingLine || `${cue.start} --> ${cue.end}`;
        const enBody = sanitizeSrtBody(cue.translation || "");
        const srcBody = sanitizeSrtBody(cue.sourceText || "");
        const body = bilingual ? [enBody, srcBody].filter(Boolean).join("\n") : enBody;
        return `${num}\n${timing}\n${body}`;
      })
      .join("\n\n") + "\n"
  );
}

// ── Plain Document / Line Batch Parser ───────────────────────────────────────

/**
 * Parse plain text / Markdown into non-empty paragraph/line items for batch localization.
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
    const segs = splitRussianSentences(normalized, { maxChars: 240 });
    segs.forEach((s, idx) => {
      items.push({ index: String(idx + 1), metaSummary: `Sentence ${idx + 1}`, sourceText: s });
    });
  }

  if (items.length === 0) throw new Error("No Russian text lines found to translate.");
  return items;
}

// ── RFC 4180 CSV/TSV Parser & Formula-Safe Exporters ─────────────────────────

/**
 * Parse CSV or TSV text into { headers, rows, delimiter, defaultTextCol }.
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

  const headers = nonEmpty[0].map((h, idx) => h.trim() || `col_${idx + 1}`);
  const rows = nonEmpty.slice(1).map((r) => {
    const obj = {};
    for (let i = 0; i < headers.length; i++) {
      obj[headers[i]] = (r[i] ?? "").trim();
    }
    return obj;
  });

  // Auto-select the column with the most Cyrillic characters.
  let defaultTextCol = headers[0];
  let bestCyr = -1;
  for (const h of headers) {
    let cyr = 0;
    for (const r of rows) {
      cyr += analyzeRussianText(r[h]).cyrillicCount;
    }
    if (cyr > bestCyr) {
      bestCyr = cyr;
      defaultTextCol = h;
    }
  }

  return { headers, rows, delimiter, defaultTextCol };
}

/**
 * OWASP formula-injection-safe RFC 4180 CSV cell escaping.
 * Neutralizes any string matching /^[\t\r\n ]*[=+\-@\t\r]/ by prepending a single quote ('),
 * then RFC-4180 quotes cells containing quotes, commas, or newlines.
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
 * Format translated SRT, CSV, or TXT batch items into formula-safe RFC 4180 CSV.
 * Always emits explicit headers even when items.length === 0.
 */
export function formatBatchCsv(mode, items = [], headers = []) {
  const list = Array.isArray(items) ? items : [];
  if (mode === "srt") {
    const cols = [
      "cue_index",
      "timing",
      "ru_source",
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
      "ru_source",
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

  const safeHeaders = Array.isArray(headers) && headers.length > 0 ? headers : ["ru_text"];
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
        .map((it) => `[RU] ${it.source || it.sourceText || ""}\n[EN] ${it.translation || ""}`)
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
 * Format multi-model Russian Support Ticket → English → DeBERTa-v3 Triage CSV (formula-safe).
 */
export function formatTriageCsv(items = []) {
  const cols = [
    "ticket_id",
    "ru_ticket",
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
 * Format multi-model Russian Support Ticket → English → DeBERTa-v3 Triage JSON.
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
      route: "models/opus-mt-ru-en/multi-model/",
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
    id: "tech-browser-ai",
    title: "Tech / Browser AI",
    sub: "Mixed Cyrillic + WebAssembly terms",
    text:
      "Нейросеть переводит русский текст прямо в браузере через WebAssembly без отправки данных на сервер. " +
      "После первого кеширования модель работает полностью автономно и сохраняет приватность пользователя.",
  },
  {
    id: "science-space",
    title: "Science / Space Wire",
    sub: "Numerals, abbreviations & orbital terms",
    text:
      "Автоматическая межпланетная станция передала на Землю новые спектральные снимки полярного сияния и уточнила температуру верхних слоёв атмосферы. " +
      "Учёные проанализировали 14,8 ГБ телеметрии и опубликовали открытый набор данных для всех исследователей.",
  },
  {
    id: "literary-idioms",
    title: "Literary / Idioms",
    sub: "Aspectual verbs, cases & ё",
    text:
      "На рассвете старый капитан закрыл бортовой журнал, посмотрел на тихую Неву и вспомнил всё, что пережил за тридцать лет плаваний. " +
      "Хотя ветер крепчал, команда не вешала нос и уверенно вела судно к знакомому маяку.",
  },
  {
    id: "support-ticket",
    title: "Support Ticket",
    sub: "Billing & account issue",
    text:
      "Здравствуйте! Вчера с моей банковской карты дважды списали оплату за годовую подписку, хотя в личном кабинете активен только один тариф. " +
      "Пожалуйста, проверьте транзакцию №48219 и оформите возврат лишнего списания.",
  },
  {
    id: "business-email",
    title: "Formal Business Email",
    sub: "Contract & delivery schedule",
    text:
      "Уважаемые коллеги, направляем обновлённый график поставки оборудования и финальный протокол согласования технических требований. " +
      "Просим подтвердить получение документов до пятницы, 18:00 по московскому времени.",
  },
];

export const BASICS_PRESETS = [
  {
    id: "aspect-nuance",
    title: "Aspect & Subjunctive Nuance",
    sub: "Beam 1 vs 2 vs 4 phrasing",
    text:
      "Если бы мы выехали на рассвете, то уже к полудню добрались бы до горного перевала без единой задержки.",
  },
  {
    id: "cyrillic-names",
    title: "Cyrillic Transliteration",
    sub: "Names, cities & institutions",
    text:
      "Профессор Екатерина Соколова выступила на конференции в Санкт-Петербурге с докладом о квантовой криптографии.",
  },
  {
    id: "dense-legal",
    title: "Dense Formal Clause",
    sub: "Long subordinate structure",
    text:
      "Несмотря на временное ограничение пропускной способности канала, все критически важные сообщения были доставлены в установленный срок.",
  },
  {
    id: "idiomatic-shift",
    title: "Conversational Idiom",
    sub: "Literal vs fluent English",
    text:
      "Мы бились над этой ошибкой всю ночь, и только под утро решение наконец-то лежало на поверхности.",
  },
];

export const YO_MINIMAL_PAIRS = [
  {
    id: "vse-vs-vsyo",
    title: "все vs всё",
    note: "Plural 'everyone/all' (все) vs neuter singular 'everything' (всё).",
    withYo: "Он рассказал нам всё, что знал об этом проекте.",
    withoutYo: "Он рассказал нам все, что знал об этом проекте.",
  },
  {
    id: "peredohnem",
    title: "передохнём vs передохнем",
    note: "'Let us take a breather' (передохнём) vs 'we will die off' (передохнем)!",
    withYo: "Давайте немного передохнём на вершине холма и пойдём дальше.",
    withoutYo: "Давайте немного передохнем на вершине холма и пойдём дальше.",
  },
  {
    id: "uznaem",
    title: "узнаём vs узнаем",
    note:
      "Present imperfective 'we recognize' (узнаём) vs future perfective 'we will find out' (узнаем).",
    withYo: "Мы всегда узнаём старых друзей по голосу.",
    withoutYo: "Мы всегда узнаем старых друзей по голосу.",
  },
  {
    id: "nebo",
    title: "нёбо vs небо",
    note: "Anatomical 'palate / roof of the mouth' (нёбо) vs 'sky / heaven' (небо).",
    withYo: "Врач осмотрел горло и мягкое нёбо пациента.",
    withoutYo: "Врач осмотрел горло и мягкое небо пациента.",
  },
];

export const CASE_WORD_ORDER_PAIRS = [
  {
    id: "cat-mouse",
    title: "Кошка поймала мышь (SVO vs OVS)",
    note:
      "Inflected feminine accusative/nominative endings preserve 'who caught whom' across flipped order.",
    svo: "Рыжая кошка мгновенно поймала серую мышь.",
    ovs: "Серую мышь мгновенно поймала рыжая кошка.",
  },
  {
    id: "dev-code",
    title: "Разработчик исправил ошибку (SVO vs OVS)",
    note: "Accusative '-у' on 'ошибку' marks the object even when placed first for topic focus.",
    svo: "Опытный разработчик быстро исправил критическую ошибку.",
    ovs: "Критическую ошибку быстро исправил опытный разработчик.",
  },
  {
    id: "student-book",
    title: "Студентка читает книгу (SVO vs OVS)",
    note:
      "Russian OVS topicalization foregrounds 'the book' while keeping 'the student' as grammatical subject.",
    svo: "Внимательная студентка читает редкую книгу.",
    ovs: "Редкую книгу читает внимательная студентка.",
  },
];

export const PRACTICAL_SRT_SAMPLE = `1
00:00:01,200 --> 00:00:04,500
Добро пожаловать на демонстрацию локального машинного перевода в браузере.

2
00:00:04,900 --> 00:00:08,600
Модель OPUS-MT преобразует кириллический текст в английский прямо на вашем устройстве.

3
00:00:09,000 --> 00:00:13,100
Все таймкоды субтитров и номера реплик сохраняются без изменений.

4
00:00:13,500 --> 00:00:17,400
Ни одна строка сценария не покидает вашу вкладку и не отправляется в облако.

5
00:00:17,800 --> 00:00:21,600
Вы можете экспортировать готовый файл .SRT или таблицу с защитой от CSV-инъекций.
`;

export const PRACTICAL_CSV_SAMPLE = `sku,category,price_usd,ru_description
SKU-101,Audio,149.00,"Беспроводные наушники с активным шумоподавлением и 40 часами работы"
SKU-102,Keyboards,189.50,"Механическая клавиатура с алюминиевым корпусом и тихими переключателями"
SKU-103,Storage,94.00,"Портативный твердотельный накопитель USB-C со скоростью чтения 1050 МБ/с"
SKU-104,Cameras,279.00,"Веб-камера 4K с двойным микрофоном и автоматической коррекцией света"
SKU-105,Power,59.90,"Внешний аккумулятор 20000 мА·ч с быстрой зарядкой для ноутбука"
`;

export const PRACTICAL_TXT_SAMPLE =
  `Локальный перевод технической документации ускоряет проверку внутренних отчётов.

Каждый абзац разбивается на предложения в фоновом потоке Web Worker, чтобы интерфейс оставался отзывчивым.

После завершения работы весь пакет можно выгрузить в JSON, CSV или обычный текст.`;

export const WILD_FALSE_FRIENDS = [
  {
    id: "magazin",
    title: "магазин (shop ≠ magazine)",
    category: "False Friend",
    referenceGloss: "RU 'магазин' means store/shop (or rifle magazine), NOT a periodical 'журнал'.",
    isolatedLabel: "Isolated noun",
    contextualLabel: "Full sentence",
    inputA: "магазин",
    inputB: "Мы зашли в книжный магазин на углу, чтобы купить новый журнал.",
  },
  {
    id: "familiya",
    title: "фамилия (surname ≠ family)",
    category: "False Friend",
    referenceGloss: "RU 'фамилия' means last name / surname, whereas 'семья' means family.",
    isolatedLabel: "Isolated noun",
    contextualLabel: "Full sentence",
    inputA: "фамилия",
    inputB: "Его фамилия написана в верхней строке анкеты рядом с адресом семьи.",
  },
  {
    id: "aktualny",
    title: "актуальный (relevant ≠ actual)",
    category: "False Friend",
    referenceGloss: "RU 'актуальный' means timely/relevant/pressing, NOT 'фактический' (actual).",
    isolatedLabel: "Isolated adjective",
    contextualLabel: "Full sentence",
    inputA: "актуальный",
    inputB: "Этот отчёт остаётся актуальным для обсуждения на завтрашней встрече.",
  },
  {
    id: "simpatichny",
    title: "симпатичный (nice/cute ≠ sympathetic)",
    category: "False Friend",
    referenceGloss:
      "RU 'симпатичный' means likeable/attractive/cute, NOT 'сочувствующий' (sympathetic).",
    isolatedLabel: "Isolated adjective",
    contextualLabel: "Full sentence",
    inputA: "симпатичный",
    inputB: "У них очень симпатичный новый офис с большими окнами во двор.",
  },
  {
    id: "prezervativ",
    title: "презерватив (condom ≠ preservative)",
    category: "False Friend",
    referenceGloss: "RU 'презерватив' means condom; food preservative is 'консервант'!",
    isolatedLabel: "Isolated noun",
    contextualLabel: "Full sentence",
    inputA: "презерватив vs консервант",
    inputB: "На этикетке указано, что этот сок не содержит ни одного искусственного консерванта.",
  },
  {
    id: "dannye",
    title: "данные (data ≠ Danny / given)",
    category: "Polysemy & Capitalization",
    referenceGloss:
      "RU 'данные' means data/records (plural participle), often mistranslated when isolated without context.",
    isolatedLabel: "Isolated word",
    contextualLabel: "Technical sentence",
    inputA: "данные",
    inputB: "Все персональные данные шифруются локально до сохранения в браузере.",
  },
];

export const WILD_STRESS_CASES = [
  {
    id: "yo-drop-ambiguity",
    title: "ё-omission ambiguity (with ё vs without ё)",
    category: "Diacritic Drop",
    note:
      "Russian publishers routinely replace ё with е, forcing MarianMT to disambiguate from surrounding syntax.",
    labelA: "Explicit ё",
    labelB: "Dropped е",
    inputA: "Всё уже готово, так что мы передохнём перед дорогой и всё успеем.",
    inputB: "Все уже готово, так что мы передохнем перед дорогой и все успеем.",
  },
  {
    id: "slang-abbr",
    title: "Informal Chat & Abbreviations",
    category: "Register Shift",
    note: "Colloquial Telegram/chat shorthand vs standard formal Russian phrasing.",
    labelA: "Informal chat / abbreviations",
    labelB: "Standard Russian",
    inputA: "Привет! Сорян, что поздно пишу — сервак упал, щас всё подниму и скину логи в тг, ок?",
    inputB:
      "Здравствуйте! Извините за задержку — сервер перезагружается, скоро я восстановлю работу и отправлю журнал ошибок.",
  },
  {
    id: "mixed-cyrillic-en",
    title: "Mixed Cyrillic + English Tech Stack",
    category: "Code-Switching",
    note:
      "Modern Russian engineering prose mixes Cyrillic inflection with unadapted English acronyms.",
    labelA: "Code-switched Russian + English",
    labelB: "Pure Cyrillic paraphrase",
    inputA:
      "Мы задеплоили WebAssembly-воркер с квантованием int8 и снизили latency в браузере на 42%.",
    inputB:
      "Мы развернули фоновый веб-поток с восьмибитным квантованием и снизили задержку в браузере на 42%.",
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
    ticketId: "RU-4821",
    title: "Double Billing & Refund",
    sub: "Expected: billing and refund",
    text: "Здравствуйте! Вчера с моей карты дважды списали 29 долларов за продление подписки. " +
      "Пожалуйста, отмените дублирующий платёж и верните средства на карту.",
  },
  {
    id: "ticket-bug",
    ticketId: "RU-4822",
    title: "Export Crash on Safari",
    sub: "Expected: software bug or crash",
    text:
      "При нажатии на кнопку экспорта большого CSV-файла вкладка мгновенно зависает и выдаёт ошибку памяти в консоли. " +
      "Проблема воспроизводится каждый раз на таблице из пяти тысяч строк.",
  },
  {
    id: "ticket-access",
    ticketId: "RU-4823",
    title: "2FA Locked Account",
    sub: "Expected: account access and security",
    text:
      "Я потерял телефон с приложением двухфакторной аутентификации и теперь не могу войти в свой аккаунт. " +
      "Резервные коды тоже не подходят, прошу помочь восстановить доступ.",
  },
  {
    id: "ticket-feature",
    ticketId: "RU-4824",
    title: "Keyboard Shortcuts Request",
    sub: "Expected: feature request",
    text:
      "Было бы очень удобно добавить настраиваемые горячие клавиши и тёмную тему для редактора субтитров в следующем обновлении.",
  },
  {
    id: "ticket-outage",
    ticketId: "RU-4825",
    title: "Production API Down (502)",
    sub: "Expected: urgent service outage",
    text:
      "Срочно! Наш рабочий шлюз полностью недоступен уже двадцать минут, все клиенты получают ошибку 502 Bad Gateway!",
  },
];
