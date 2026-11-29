// Core domain logic for Opus-MT Italian→Spanish (Helsinki-NLP/opus-mt-it-es → Xenova/opus-mt-it-es).
// Pure ESM module with zero DOM dependencies so it runs identically in Web Workers, browsers, and Node tests.

export const UPSTREAM_REPO = "Helsinki-NLP/opus-mt-it-es";
export const MODEL_REPO = "Xenova/opus-mt-it-es";
export const LICENSE_NAME = "Apache-2.0";
export const PIPELINE_TASK = "translation";
export const DEVICE = "wasm";
export const WASM_DTYPE = "q8";

// Verified exact byte sizes from Xenova/opus-mt-it-es (?blobs=true).
export const ENCODER_BYTES = 49843102;
export const DECODER_BYTES = 57132284;
export const TOKENIZER_BYTES = 5711996;
export const CONFIG_BYTES = 1376 + 293 + 280 + 74; // config.json + generation_config.json + tokenizer_config.json + special_tokens_map.json
export const ONNX_WEIGHTS_BYTES = ENCODER_BYTES + DECODER_BYTES; // 106,975,386 B
export const MODEL_TOTAL_BYTES = ONNX_WEIGHTS_BYTES + TOKENIZER_BYTES + CONFIG_BYTES; // 112,689,405 B
export const MODEL_SIZE_MB = 112.69;

// Verified MarianMT architecture constants from Xenova/opus-mt-it-es config.json & tokenizer_config.json.
export const ENCODER_LAYERS = 6;
export const DECODER_LAYERS = 6;
export const D_MODEL = 512;
export const ATTENTION_HEADS = 8;
export const FFN_DIM = 2048;
export const MODEL_VOCAB_SIZE = 59031;
export const MODEL_MAX_LENGTH = 512;
export const PAD_TOKEN_ID = 59030;
export const EOS_TOKEN_ID = 0;
export const UNK_TOKEN_ID = 1;

// Verified Tatoeba.it.es benchmark from Helsinki-NLP/opus-mt-it-es model card.
export const TATOEBA_BLEU = 61.2;
export const TATOEBA_CHRF = 0.761;

// Stage 2 FLORES-200 201-Language Auditor (reuses ../mbert-language-detection/worker.js).
export const STAGE2_UPSTREAM_REPO = "alexneakameni/language_detection";
export const STAGE2_MODEL_REPO = "onnx-community/language_detection-ONNX";
export const STAGE2_DTYPE = "q8";
export const STAGE2_BYTES = 25835310; // model_quantized.onnx (24,714,523) + tokenizer.json (1,109,464) + configs (11,323)
export const STAGE2_SIZE_MB = 25.84;
export const STAGE2_LICENSE = "MIT";
export const COMBINED_MULTI_MB = 138.53;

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

// ── Italian Segmentation (512-token attention safety) ─────────────────────────

const IT_ABBR_RE =
  /\b(?:Dott|Prof|Sig|Sig\.ra|Ing|Avv|Arch|Rag|On|Sen|S\.p\.A|S\.r\.l|ecc|es|p\.es|c\.a|n|pag|pagg|vol|cap|art|tel|fig|v|vs|ca)\.$/i;
const IT_DECIMAL_OR_VER_RE = /\d+\.\d*$/;

/**
 * Split Italian prose into MarianMT-safe sentence/clause chunks without breaking
 * common Italian abbreviations (`Dott.`, `Prof.`, `Sig.`, `Ing.`, `ecc.`), decimals, or URLs.
 */
export function splitItalianSentences(text, { maxChars = 280 } = {}) {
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
        const isWhitespaceOrEnd = !next || /\s/.test(next) || /["'»”’)\]]/.test(next);
        if (!isWhitespaceOrEnd) continue;
        if (ch === "." && (IT_ABBR_RE.test(buf) || IT_DECIMAL_OR_VER_RE.test(buf))) {
          continue;
        }
        while (i + 1 < para.length && /["'»”’)\]]/.test(para[i + 1])) {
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

// ── Italian & Spanish Romance Orthography Analyzer ────────────────────────────

const IT_ACCENT_RE = /[àèéìòùÀÈÉÌÒÙ]/g;
const IT_GRAVE_RE = /[àèìòùÀÈÌÒÙ]/g;
const IT_ELISION_RE = /\b(?:l|un|dell|all|dall|nell|sull|quest|quell|c|d|m|t|s|v)['’][a-zàèéìòù]/gi;
const ES_ACUTE_RE = /[áéíóúüÁÉÍÓÚÜ]/g;
const ES_ENYE_RE = /[ñÑ]/g;
const ES_INVERTED_RE = /[¿¡]/g;
const DIGIT_RE = /\d+(?:[.,]\d+)*/g;

/**
 * Inspect Italian source and Spanish target orthography: Italian grave/acute accents
 * (`à è é ì ò ù`) and apostrophe elisions (`l'`, `dell'`), versus Spanish acute accents
 * (`á é í ó ú ü`), eñe (`ñ`), and inverted punctuation (`¿`, `¡`).
 */
export function analyzeItalianSpanishText(sourceIt, targetEs) {
  const src = String(sourceIt ?? "");
  const tgt = String(targetEs ?? "");
  const itAccents = (src.match(IT_ACCENT_RE) || []).length;
  const itGraves = (src.match(IT_GRAVE_RE) || []).length;
  const itElisions = (src.match(IT_ELISION_RE) || []).length;
  const esAcutes = (tgt.match(ES_ACUTE_RE) || []).length;
  const esEnye = (tgt.match(ES_ENYE_RE) || []).length;
  const esInverted = (tgt.match(ES_INVERTED_RE) || []).length;
  const tgtGraveLeak = (tgt.match(IT_GRAVE_RE) || []).length;
  const srcNumbers = src.match(DIGIT_RE) || [];
  const tgtNumbers = tgt.match(DIGIT_RE) || [];

  let orthoNote = "Empty";
  if (tgt.trim()) {
    if (tgtGraveLeak > 0) {
      orthoNote = `Warning: ${tgtGraveLeak} grave accent(s) in ES output`;
    } else if (esInverted > 0 && esEnye > 0) {
      orthoNote = "Spanish ñ + ¿/¡ + acutes";
    } else if (esInverted > 0) {
      orthoNote = "Spanish ¿/¡ punctuation active";
    } else if (esEnye > 0) {
      orthoNote = "Spanish ñ + orthography active";
    } else if (esAcutes > 0) {
      orthoNote = "Spanish acute diacritics active";
    } else {
      orthoNote = "Plain Latin Spanish";
    }
  }

  return {
    itAccents,
    itGraves,
    itElisions,
    esAcutes,
    esEnye,
    esInverted,
    tgtGraveLeak,
    srcNumberCount: srcNumbers.length,
    tgtNumberCount: tgtNumbers.length,
    orthoNote,
  };
}

// ── SentencePiece Subword & Fertility Diagnostics ─────────────────────────────

/**
 * Summarize MarianTokenizer shared IT/ES SentencePiece tokens (59,031-token vocab, `▁` word boundaries).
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
    const isUnk = piece === "<unk>" || id === UNK_TOKEN_ID;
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
  const cleanSrc = String(sourceText ?? "").trim();
  const srcWords = cleanSrc ? cleanSrc.split(/\s+/).filter(Boolean).length : 0;
  const fertility = srcWords > 0 ? Math.round((contentCount / srcWords) * 100) / 100 : 0;

  return {
    pieces,
    totalCount: pieces.length,
    contentCount,
    specialCount,
    unkCount,
    wordStartCount,
    srcWords,
    fertility,
  };
}

// ── Translation Metrics & Romance Word Diff ───────────────────────────────────

export function computeTranslationMetrics(
  { source, translation, inTokens = 0, outTokens = 0, ms = 0 },
) {
  const cleanSrc = String(source ?? "").trim();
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
    ortho: analyzeItalianSpanishText(cleanSrc, tgtText),
  };
}

/**
 * Deterministic word-level LCS diff preserving Spanish diacritics (`á é í ó ú ü ñ`) and `¿`/`¡`.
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

// ── Stage 2 FLORES-200 Language-Shift & Italian-Leak Audit ────────────────────

const FLORES_FRIENDLY_NAMES = {
  ita_Latn: "Italian (ita_Latn)",
  spa_Latn: "Spanish (spa_Latn)",
  cat_Latn: "Catalan (cat_Latn)",
  por_Latn: "Portuguese (por_Latn)",
  fra_Latn: "French (fra_Latn)",
  glg_Latn: "Galician (glg_Latn)",
  oci_Latn: "Occitan (oci_Latn)",
  scn_Latn: "Sicilian (scn_Latn)",
  vec_Latn: "Venetian (vec_Latn)",
  lmo_Latn: "Lombard (lmo_Latn)",
  srd_Latn: "Sardinian (srd_Latn)",
  ron_Latn: "Romanian (ron_Latn)",
  eng_Latn: "English (eng_Latn)",
  deu_Latn: "German (deu_Latn)",
};

export function formatFloresLabel(code) {
  const c = String(code ?? "").trim();
  return FLORES_FRIENDLY_NAMES[c] || c || "unknown";
}

function getScoreFor(scores, label) {
  if (!Array.isArray(scores)) return 0;
  const hit = scores.find((s) => s?.label === label);
  const val = Number(hit?.score);
  return Number.isFinite(val) ? val : 0;
}

/**
 * Evaluate the Stage 1 (IT→ES) → Stage 2 (mBERT 201-language FLORES-200) language shift:
 * confirms ita_Latn -> spa_Latn transfer, quantifies residual Italian leak probability,
 * and flags Romance drift (Catalan/Portuguese/Galician/English) or untranslated copy.
 */
export function evaluateLanguageShift(
  sourceScores,
  targetScores,
  sourceText = "",
  targetText = "",
) {
  const srcList = Array.isArray(sourceScores) ? sourceScores : [];
  const tgtList = Array.isArray(targetScores) ? targetScores : [];

  const srcTop = srcList[0] || { label: "unknown", score: 0 };
  const tgtTop = tgtList[0] || { label: "unknown", score: 0 };

  const srcIta = getScoreFor(srcList, "ita_Latn");
  const srcSpa = getScoreFor(srcList, "spa_Latn");
  const tgtSpa = getScoreFor(tgtList, "spa_Latn");
  const tgtItaLeak = getScoreFor(tgtList, "ita_Latn");
  const shiftGain = Math.round((tgtSpa - srcSpa) * 1000) / 10; // percentage points
  const itaDrop = Math.round((srcIta - tgtItaLeak) * 1000) / 10;

  const cleanSrc = String(sourceText ?? "").trim().toLowerCase();
  const cleanTgt = String(targetText ?? "").trim().toLowerCase();
  const copiedUnchanged = Boolean(cleanSrc && cleanSrc === cleanTgt);
  const ortho = analyzeItalianSpanishText(sourceText, targetText);

  let verdict = "romance-drift";
  let summary = `Stage 2 top target is ${formatFloresLabel(tgtTop.label)} (${
    (tgtTop.score * 100).toFixed(1)
  }%).`;

  if (copiedUnchanged) {
    verdict = "untranslated-copy";
    summary = "Output is identical to source — likely untranslated Italian or proper-noun copy.";
  } else if (tgtTop.label === "ita_Latn" || tgtItaLeak >= 0.15) {
    verdict = "italian-leak";
    summary = `Italian leak detected: residual ita_Latn=${
      (tgtItaLeak * 100).toFixed(1)
    }% (spa_Latn=${(tgtSpa * 100).toFixed(1)}%).`;
  } else if (
    tgtTop.label === "spa_Latn" && tgtSpa >= 0.85 && tgtItaLeak < 0.05 && ortho.tgtGraveLeak === 0
  ) {
    verdict = "clean-es-shift";
    summary = `Clean ita_Latn → spa_Latn shift (${(tgtSpa * 100).toFixed(1)}% Spanish, ${
      (tgtItaLeak * 100).toFixed(2)
    }% Italian leak).`;
  } else if (tgtTop.label === "spa_Latn" && tgtSpa >= 0.5) {
    verdict = "moderate-es-shift";
    summary = `Spanish dominant (${
      (tgtSpa * 100).toFixed(1)
    }%), with mild residual ambiguity (ita_Latn ${(tgtItaLeak * 100).toFixed(1)}%).`;
  }

  return {
    srcTop: { label: srcTop.label, score: Number(srcTop.score) || 0 },
    tgtTop: { label: tgtTop.label, score: Number(tgtTop.score) || 0 },
    srcItaPct: Math.round(srcIta * 1000) / 10,
    srcSpaPct: Math.round(srcSpa * 1000) / 10,
    tgtSpaPct: Math.round(tgtSpa * 1000) / 10,
    tgtItaLeakPct: Math.round(tgtItaLeak * 1000) / 10,
    shiftGainPct: shiftGain,
    itaDropPct: itaDrop,
    copiedUnchanged,
    tgtGraveLeak: ortho.tgtGraveLeak,
    verdict,
    summary,
    srcTop5: srcList.slice(0, 5),
    tgtTop5: tgtList.slice(0, 5),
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
        const esBody = sanitizeSrtText(cue.translation || "");
        const srcBody = sanitizeSrtText(cue.sourceText || "");
        const body = bilingual
          ? esBody && srcBody ? `${esBody}\n${srcBody}` : esBody || srcBody
          : esBody;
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

  // Auto-select the most likely Italian prose column.
  let defaultTextCol = headers[0];
  const named = headers.find((h) =>
    /italian|it_|testo|source|text|title|copy|label|summary|body|msg/i.test(h)
  );
  if (named) {
    defaultTextCol = named;
  } else {
    let bestScore = -1;
    for (const h of headers) {
      let score = 0;
      for (const r of rows) {
        const v = r[h] || "";
        score += (v.match(/[A-Za-zàèéìòùÀÈÉÌÒÙ]/g) || []).length + (v.includes(" ") ? 5 : 0);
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
    throw new Error("i18n JSON must be a flat object mapping string keys to Italian strings.");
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

export function formatI18nSpanishBundle(items) {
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
      "it_source",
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

  if (mode === "json") {
    const cols = ["i18n_key", "it_source", "es_translation", "in_tokens", "out_tokens", "ms"];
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

  const baseHeaders = Array.isArray(headers) && headers.length ? headers : ["it_source"];
  const outHeaders = [...baseHeaders, "es_translation", "in_tokens", "out_tokens", "ms"];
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

export function formatLanguageShiftCsv(rows) {
  const cols = [
    "preset_id",
    "it_source",
    "es_translation",
    "src_top_lang",
    "src_ita_pct",
    "tgt_top_lang",
    "tgt_spa_pct",
    "tgt_ita_leak_pct",
    "shift_gain_pct",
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
        r.spanishText ?? "",
        r.audit?.srcTop?.label ?? "",
        r.audit?.srcItaPct ?? "",
        r.audit?.tgtTop?.label ?? "",
        r.audit?.tgtSpaPct ?? "",
        r.audit?.tgtItaLeakPct ?? "",
        r.audit?.shiftGainPct ?? "",
        r.stage1Ms ?? "",
        r.stage2Ms ?? "",
        r.audit?.verdict ?? "",
      ]
        .map(escapeCsvCell)
        .join(","),
    );
  }
  return lines.join("\r\n") + "\r\n";
}

export function formatLanguageShiftJson(payload) {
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

// ── Curated Italian → Spanish Presets Across All 5 Routes ─────────────────────

export const OVERVIEW_PRESETS = [
  {
    id: "browser-ai-privacy",
    title: "IA nel Browser & Privacy",
    sub: "Accenti à è é ì ò ù · zero-pivot",
    text:
      "Perché inviare documenti riservati a un server remoto quando l'intelligenza artificiale può girare localmente nel browser? Questa architettura protegge la privacy dell'utente e garantisce velocità anche offline.",
  },
  {
    id: "rail-concierge",
    title: "Stazione & Viaggio (¿ / ¡)",
    sub: "Domande · esclamazioni · orari",
    text:
      "Buongiorno! Dove si trova il binario 14 per il treno ad alta velocità verso Madrid? La partenza è prevista alle 09:45, ma conviene arrivare con venti minuti di anticipo.",
  },
  {
    id: "falsi-amici-preview",
    title: "Falsi Amici & Cucina",
    sub: "burro · salire · guardare · officina",
    text:
      "Sono salito al secondo piano con il burro fresco e ho guardato fuori dalla finestra verso l'officina meccanica. Che splendida giornata d'autunno!",
  },
  {
    id: "release-changelog",
    title: "Note di Rilascio Software",
    sub: "WASM q8 · 112,69 MB · sigle",
    text:
      "L'aggiornamento v3.7.5 riduce l'uso di memoria del 34%, accelera la decodifica ONNX in WebAssembly e mantiene i pesi salvati nella cache locale senza alcun tracciamento.",
  },
  {
    id: "formal-lei-notice",
    title: "Comunicazione Formale (Lei)",
    sub: "Registro Lei → usted · cortesia",
    text:
      "Gentile Dottoressa Rossi, La ringraziamo per la Sua richiesta di ieri. Potrebbe confermare l'appuntamento di martedì alle 15:30 presso la nostra sede di Milano?",
  },
];

export const BASICS_PRESETS = [
  {
    id: "false-friends-core",
    title: "Falsi Amici IT→ES",
    sub: "burro · salire · guardare · officina",
    text:
      "Prima di salire in autobus ho comprato del burro al mercato, ho guardato l'orario e sono passato davanti all'officina dove lavorava mio nonno.",
  },
  {
    id: "formal-lei-usted",
    title: "Registro Formale (Lei → usted)",
    sub: "Pronomi di cortesia & congiuntivo",
    text:
      "Se Lei desidera modificare la prenotazione, La preghiamo di comunicarcelo entro quarantotto ore affinché possiamo aggiornare il biglietto.",
  },
  {
    id: "imbarazzata-context",
    title: "Imbarazzata vs Embarazada",
    sub: "Disambiguazione lessicale",
    text:
      "Giulia era molto imbarazzata per aver dimenticato il nome del relatore durante la conferenza annuale di Bologna.",
  },
  {
    id: "questions-exclamations",
    title: "Inserimento ¿...? e ¡...!",
    sub: "Punteggiatura spagnola",
    text:
      "Quanti anni ha questo ponte storico? Che panorama straordinario si vede dalla terrazza al tramonto!",
  },
];

export const BASICS_ABLATION_PRESETS = [
  {
    id: "falsi-amici-ablation",
    label: "Falsi Amici vs Sinonimi",
    note:
      "Compare Italian false friends (burro=butter, salire=climb, guardare=look, officina=workshop, imbarazzata=embarrassed) in Arm A against neutral Italian paraphrases in Arm B to verify whether zero-pivot Opus-MT avoids Spanish trap cognates (burro=donkey, salir=leave, guardar=keep, oficina=office, embarazada=pregnant).",
    labelA: "Falsi Amici (burro / salire / officina / imbarazzata)",
    labelB: "Parafrasi Senza Falsi Amici",
    textA:
      "Ero imbarazzata quando sono salita nell'officina per guardare dove avevano messo il burro fresco.",
    textB:
      "Provavo vergogna quando sono entrata al piano superiore del laboratorio per osservare dove avevano posato il panetto di crema di latte.",
  },
  {
    id: "lei-vs-tu-register",
    label: "Formale Lei vs Informale tu",
    note:
      "Contrast Italian polite third-person Lei (Arm A) against informal tu (Arm B) to measure whether MarianMT maps directly to Spanish usted vs tú verb morphology without pivoting through English 'you'.",
    labelA: "Registro Formale (Lei → usted)",
    labelB: "Registro Informale (tu → tú)",
    textA:
      "Scusi, potrebbe Lei indicarmi dove si trova la biglietteria centrale e se accetta pagamenti con carta?",
    textB:
      "Scusa, potresti tu indicarmi dove si trova la biglietteria centrale e se accetta pagamenti con carta?",
  },
  {
    id: "diacritics-fertility",
    label: "Accenti & Elisioni vs ASCII",
    note:
      "Italian grave accents (à è ì ò ù) and apostrophe elisions (l', dell', un') are frequent in the 59,031-token SentencePiece vocabulary. Stripping accents (Arm B) fragments subwords and shifts tense/meaning (è vs e, perché vs perche).",
    labelA: "Italiano Accentuato + Elisioni",
    labelB: "Stesso Testo Senza Accenti (ASCII)",
    textA:
      "La città è più tranquilla d'estate perché l'università chiude e metà degli studenti torna al mare.",
    textB:
      "La citta e piu tranquilla d estate perche l universita chiude e meta degli studenti torna al mare.",
  },
  {
    id: "spanish-punctuation",
    label: "Dichiarativa vs ¿Domanda? / ¡Esclamazione!",
    note:
      "Italian uses only closing ? and !. Compare a declarative Italian sentence (Arm A) against its interrogative/exclamative form (Arm B) to verify Spanish opening ¿ and ¡ generation.",
    labelA: "Frase Dichiarativa",
    labelB: "Interrogativa + Esclamativa",
    textA: "Il treno per Barcellona parte tra dieci minuti dal binario tre.",
    textB:
      "Il treno per Barcellona parte tra dieci minuti dal binario tre? Che fortuna incredibile!",
  },
];

export const PRACTICAL_CSV_SAMPLE = `key,screen,it_copy,max_chars
auth_login,Accesso,"Accedi al tuo spazio di lavoro con una passkey o chiave di sicurezza.",72
billing_retry,Fatturazione,"Il pagamento con carta è stato rifiutato. Aggiorna i dati di fatturazione.",76
offline_ready,Sincronia,"Tutti i documenti sono salvati in locale e pronti per la modifica offline.",76
export_done,Esporta,"L'archivio cifrato è stato salvato nella cartella Download.",64
delete_confirm,Impostazioni,"Sei sicuro di voler rimuovere questo dispositivo dal tuo account?",72`;

export const PRACTICAL_SRT_SAMPLE = `1
00:00:01,000 --> 00:00:04,300
Benvenuti al laboratorio pratico di intelligenza artificiale nel browser.

2
00:00:04,600 --> 00:00:08,200
Oggi eseguiamo la traduzione diretta dall'italiano allo spagnolo senza pivot inglese.

3
00:00:08,500 --> 00:00:12,100
Nessun testo privato o file aziendale lascia mai il vostro dispositivo.

4
00:00:12,400 --> 00:00:16,200
SentencePiece suddivide le frasi usando un vocabolario condiviso di 59.031 sottoparole.

5
00:00:16,500 --> 00:00:20,400
Potete esportare sottotitoli spagnoli puliti, file CSV sicuri o bundle es.json!`;

export const PRACTICAL_JSON_SAMPLE = `{
  "nav.home": "Tutti i modelli",
  "nav.settings": "Impostazioni dell'account",
  "cta.download": "Scarica il pacchetto offline",
  "cta.cancel": "Annulla la traduzione",
  "status.saved": "Modifiche salvate localmente sul dispositivo.",
  "error.network": "Connessione di rete persa. I modelli in cache funzionano comunque offline.",
  "billing.invoice": "Scarica la fattura mensile in PDF",
  "privacy.banner": "Nessuna telemetria esce dal tuo browser."
}`;

export const WILD_STRESS_CASES = [
  {
    id: "italian-idioms",
    title: "Modi di Dire & Proverbi Italiani",
    sub: "in bocca al lupo · mani in pasta",
    expectation:
      "Probe whether zero-pivot Opus-MT IT→ES translates colorful Italian idioms literally or maps them to natural Spanish equivalents.",
    text:
      "In bocca al lupo per la presentazione! Il direttore non ha peli sulla lingua, ma con le mani in pasta riuscirai a prendere due piccioni con una fava.",
    maxNewTokens: 160,
  },
  {
    id: "false-friends-gauntlet",
    title: "Percorso a Ostacoli: Falsi Amici",
    sub: "burro · salire · guardare · officina · aceto · imbarazzata",
    expectation:
      "Packs six classic IT/ES false friends into two sentences: burro (mantequilla ≠ donkey), salire (subir ≠ salir), guardare (mirar ≠ guardar), officina (taller ≠ oficina), aceto (vinagre ≠ aceite), imbarazzata (avergonzada ≠ embarazada).",
    text:
      "Sono salito di corsa sopra l'officina per guardare chi aveva rovesciato l'aceto accanto al burro. La commessa era davvero imbarazzata davanti a tutti i clienti.",
    maxNewTokens: 160,
  },
  {
    id: "codeswitch-regional",
    title: "Regionale & Code-Switching IT/ES/EN",
    sub: "Colloquiale + spagnolo + termini tech",
    expectation:
      "Mixed Italian colloquialisms ('daje', 'figurati'), embedded Spanish phrases, and English engineering terms test whether the decoder harmonizes into Spanish or leaks mixed tokens.",
    text:
      "Daje ragazzi, figurati se il deploy di venerdì sera su WebGPU non ci regala una sorpresa: facciamo un rollback rapido, luego revisamos los logs, e lunedì riapriamo il ticket!",
    maxNewTokens: 160,
  },
  {
    id: "nested-negation",
    title: "Negazioni Annidate & Congiuntivo",
    sub: "non ... mai ... a meno che non ... senza che",
    expectation:
      "Italian pleonastic/nested negation ('non ... mai ... a meno che non ... senza che nessuno') tests polarity preservation and Spanish subjunctive agreement.",
    text:
      "Non disattivare mai la cifratura del disco a meno che non lo approvi l'amministratore, e non salvare chiavi in chiaro senza che nessuno controlli i permessi.",
    maxNewTokens: 160,
  },
  {
    id: "numeric-eu-format",
    title: "Numeri Europei, Valute & Date ISO",
    sub: "1.250,75 € · 112,69 MB · 2026-11-29",
    expectation:
      "Check European decimal commas, thousands dots, Euro symbols, percentages, ISO dates, and repository URLs under MarianMT tokenization.",
    text:
      "La fattura #IT-2026-089 ammonta a 1.250,75 € (+22,5% IVA) per il pacchetto Xenova/opus-mt-it-es da 112,69 MB scaricato il 2026-11-29 alle 09:30 da https://huggingface.co/Xenova/opus-mt-it-es.",
    maxNewTokens: 160,
  },
  {
    id: "over-512-truncation",
    title: "Overflow >512 Token & Budget Stretto",
    sub: "Input >512 SP + max_new_tokens=48",
    expectation:
      "Exceeds MarianMT's hard 512-token encoder limit AND enforces a tight 48-token generation budget so both inputTruncated (>512) and outputTruncated (@48) are observed honestly on-device.",
    text:
      "L'architettura MarianMT di Helsinki-NLP per la traduzione diretta dall'italiano allo spagnolo combina sei livelli di codifica e sei livelli di decodifica con attenzione multi-testa a otto teste, dimensione nascosta di cinquecentododici unità, rete feed-forward da duemilaquarantotto neuroni con attivazione swish, posizioni sinusoidali statiche e un vocabolario SentencePiece condiviso di cinquantanovemilatrentuno sottoparole. " +
      "Quando un documento tecnico, un contratto commerciale, un manuale ferroviario o una trascrizione parlamentare supera in un unico blocco il limite massimo di cinquecentododici token del codificatore senza segmentazione preliminare in frasi, il trasformatore non può prestare attenzione ai token oltre la posizione cinquecentododici e tronca la coda dell'input prima ancora di avviare la decodifica autoregressiva in spagnolo. " +
      "Allo stesso modo, impostando un budget ristretto di quarantotto nuovi token massimi durante la generazione con cache chiave-valore quantizzata a otto bit in WebAssembly, il decodificatore arresta la sequenza in modo netto al raggiungimento della soglia invece di inventare una conclusione artificiale. " +
      "Nel contesto dei flussi di localizzazione aziendale tra Milano, Torino, Bologna, Roma, Napoli, Madrid, Barcellona, Siviglia, Valencia, Bilbao e Buenos Aires, la suddivisione deterministica in frasi preserva le abbreviazioni italiane come Dott., Prof., Ing., Avv. ed ecc., mantiene intatti gli importi con separatore decimale europeo e garantisce che nessun paragrafo lungo venga silenziosamente tagliato a metà. " +
      "Inoltre la traduzione diretta zero-pivot dall'italiano allo spagnolo evita la perdita sistematica di genere grammaticale, del registro di cortesia tra Lei e usted, dell'accordo del congiuntivo passato e imperfetto, e delle sfumature lessicali tipiche delle lingue romanze che spesso si degradano quando una pipeline passa attraverso un modello intermedio in inglese. " +
      "Osservando in tempo reale il contatore dei token in ingresso e in uscita, la fertilità sub-lessicale per parola, l'assenza di valori NaN nei tensori quantizzati e gli indicatori espliciti di troncamento sia in ingresso sia in uscita, sviluppatori e traduttori possono tarare con precisione la dimensione dei blocchi prima di spedire traduzioni in produzione. " +
      "Infine, questo ultimo periodo conclusivo serve proprio a verificare che oltre la soglia di cinquecentododici sottoparole l'interfaccia segnali onestamente il superamento della finestra di contesto del modello MarianMT.",
    maxNewTokens: 48,
  },
];

export const MULTI_MODEL_PRESETS = [
  {
    id: "clean-italian-ai",
    label: "Clean Italian (AI & Privacy)",
    text:
      "L'intelligenza artificiale locale nel browser traduce i documenti dall'italiano allo spagnolo senza inviare alcun dato privato nel cloud.",
  },
  {
    id: "false-friends-audit",
    label: "Falsi Amici Audit",
    text:
      "Sono salito in cucina per prendere il burro fresco e ho guardato dalla finestra verso l'officina meccanica di fronte.",
  },
  {
    id: "formal-lei-audit",
    label: "Formal Lei → usted",
    text:
      "Gentile Direttore, La preghiamo di confermare la Sua partecipazione al convegno di martedì mattina presso la sede di Barcellona.",
  },
  {
    id: "codeswitch-leak-probe",
    label: "Code-Switch / Leak Probe",
    text:
      "Daje, ci vediamo domani alla Stazione Centrale con i biglietti Frecciarossa, poi facciamo un giro sui Navigli prima del volo.",
  },
  {
    id: "tech-wasm-release",
    label: "Technical WASM Release",
    text:
      "La versione 3.7.5 riduce l'impronta in memoria a 112,69 MB con quantizzazione q8 su WebAssembly e caching offline nel browser.",
  },
];
