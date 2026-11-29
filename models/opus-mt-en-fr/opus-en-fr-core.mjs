// Pure, Node-testable domain core for OPUS-MT EN→FR (Helsinki-NLP/opus-mt-en-fr → Xenova/opus-mt-en-fr).
// Zero DOM or browser globals: runs identically in the Web Worker, browser pages, and Node unit tests.

export const SLUG = "opus-mt-en-fr";
export const UPSTREAM_MODEL = "Helsinki-NLP/opus-mt-en-fr";
export const ONNX_REPO = "Xenova/opus-mt-en-fr";
export const TASK = "translation";
export const DTYPE = "q8";
export const DEVICE = "wasm";
export const RUNTIME = "transformers.js";
export const LICENSE_NAME = "Apache-2.0";
export const LICENSE_URL = "https://www.apache.org/licenses/LICENSE-2.0";

export const ENCODER_BYTES = 50_090_398; // onnx/encoder_model_quantized.onnx
export const DECODER_BYTES = 57_381_512; // onnx/decoder_model_merged_quantized.onnx
export const MODEL_TOTAL_BYTES = ENCODER_BYTES + DECODER_BYTES; // 107,471,910 B
export const MODEL_SIZE_MB = 107.47;
export const MODEL_VOCAB_SIZE = 59_514;
export const MODEL_MAX_LENGTH = 512;
export const ENCODER_LAYERS = 6;
export const DECODER_LAYERS = 6;
export const D_MODEL = 512;
export const ATTENTION_HEADS = 8;
export const FFN_DIM = 2048;

// Stage 2: OPUS-MT FR→EN Back-Translation Verifier (reuses ../../opus-mt-fr-en/worker.js)
export const STAGE2_UPSTREAM_MODEL = "Helsinki-NLP/opus-mt-fr-en";
export const STAGE2_ONNX_REPO = "Xenova/opus-mt-fr-en";
export const STAGE2_DTYPE = "q8";
export const STAGE2_ENCODER_BYTES = 50_090_398;
export const STAGE2_DECODER_BYTES = 57_381_512;
export const STAGE2_TOTAL_BYTES = STAGE2_ENCODER_BYTES + STAGE2_DECODER_BYTES;
export const STAGE2_SIZE_MB = 107.5;
export const STAGE2_LICENSE = "Apache-2.0";
export const COMBINED_MULTI_MB = 214.94;

// ── Architecture Pipeline Strip Metadata ─────────────────────────────────────

export const ARCHITECTURE_STAGES = [
  {
    step: "1. SentencePiece",
    detail:
      "Shared 59,514-piece EN/FR vocabulary segments English compounds and emits accented French subwords (é, è, ê, ç, œ) cleanly.",
  },
  {
    step: "2. 6-Layer Encoder",
    detail:
      "encoder_model_quantized.onnx (50.09 MB q8): d_model=512, 8 heads, Swish FFN=2048, sinusoidal positions up to 512 tokens.",
  },
  {
    step: "3. 6-Layer Decoder",
    detail:
      "decoder_model_merged_quantized.onnx (57.38 MB q8): KV-cached cross-attention inserts French articles, gender agreement, and pre-verbal clitics.",
  },
  {
    step: "4. Greedy / Beam Search",
    detail:
      "num_beams=1 for fast greedy decoding, or 2–4 (model card default 4) to refine French agreement and idiomatic phrasing.",
  },
];

// ── English Sentence Splitter ────────────────────────────────────────────────

const EN_ABBREVIATIONS = new Set([
  "mr",
  "mrs",
  "ms",
  "dr",
  "prof",
  "sr",
  "jr",
  "st",
  "vs",
  "etc",
  "e.g",
  "i.e",
  "fig",
  "vol",
  "no",
  "inc",
  "ltd",
  "corp",
  "co",
  "approx",
  "est",
  "dept",
  "jan",
  "feb",
  "mar",
  "apr",
  "aug",
  "sept",
  "oct",
  "nov",
  "dec",
  "u.s",
  "u.k",
]);

const CLOSERS_RE = /["'”’)\]]/;
const SPACE_RE = /\s/;

function splitOverlongClause(sentence, maxChars) {
  const s = String(sentence ?? "").trim();
  if (!s) return [];
  if ([...s].length <= maxChars) return [s];

  const out = [];
  let remaining = s;
  while ([...remaining].length > maxChars) {
    const slice = [...remaining].slice(0, maxChars).join("");
    let cut = -1;
    for (const sep of ["; ", ": ", " — ", " - ", ", "]) {
      const idx = slice.lastIndexOf(sep);
      if (idx >= Math.floor(maxChars * 0.35)) {
        cut = idx + sep.length;
        break;
      }
    }
    if (cut === -1) {
      const sp = slice.lastIndexOf(" ");
      cut = sp > 10 ? sp + 1 : slice.length;
    }
    const head = remaining.slice(0, cut).trim();
    if (head) out.push(head);
    remaining = remaining.slice(cut).trim();
  }
  if (remaining) out.push(remaining);
  return out;
}

/**
 * Split English prose into sentences while respecting abbreviations (Mr., Dr., e.g., i.e., etc.),
 * initials (J. K.), decimal numbers (3.14), and closing quotes/brackets.
 */
export function splitEnglishSentences(text, { maxChars = 260 } = {}) {
  const raw = String(text ?? "").trim();
  if (!raw) return [];

  const sentences = [];
  const paragraphs = raw.split(/\r?\n+/).map((p) => p.trim()).filter(Boolean);

  for (const para of paragraphs) {
    let start = 0;
    for (let i = 0; i < para.length; i++) {
      const ch = para[i];
      if (ch !== "." && ch !== "!" && ch !== "?" && ch !== "…") continue;

      let punctEnd = i + 1;
      while (punctEnd < para.length && /[.!?…]/.test(para[punctEnd])) punctEnd += 1;
      let end = punctEnd;
      while (end < para.length && CLOSERS_RE.test(para[end])) end += 1;

      if (end < para.length && !SPACE_RE.test(para[end])) continue;

      if (ch === "." && punctEnd === i + 1) {
        const before = para.slice(start, i);
        const lastWord = (before.match(/([\p{L}\p{N}.\-]+)$/u) || [])[1] || "";
        const lowerWord = lastWord.toLowerCase();
        const after = para.slice(end).trimStart();
        const isEtcBoundary = lowerWord === "etc" && /^[\p{Lu}"'“]/u.test(after);
        if ((EN_ABBREVIATIONS.has(lowerWord) || /^\p{Lu}$/u.test(lastWord)) && !isEtcBoundary) {
          continue;
        }
        if (/^\d+$/.test(lastWord) && /^\p{Ll}/u.test(after)) {
          continue;
        }
      }

      const chunk = para.slice(start, end).trim();
      if (chunk) sentences.push(...splitOverlongClause(chunk, maxChars));
      start = end;
      while (start < para.length && SPACE_RE.test(para[start])) start += 1;
      i = start - 1;
    }

    const tail = para.slice(start).trim();
    if (tail) sentences.push(...splitOverlongClause(tail, maxChars));
  }

  return sentences;
}

// ── French Orthography, Typographic Spacing & Subword Fertility ──────────────

const FR_ELISION_RE =
  /(?<!\p{L})(jusqu|lorsqu|puisqu|quoiqu|presqu|qu|[ldjmnstc])['’](\p{L}[\p{L}\-]*)/giu;
const FR_ACCENT_RE = /[àâäçéèêëîïôöùûüÿœæ]/giu;
const FR_SPACED_PUNCT_RE = /[\s\u00A0\u202F]+[?!:;»]/g;
const FR_OPEN_GUILLEMET_RE = /«[\s\u00A0\u202F]+/g;

/**
 * Analyze French target orthography and typographic conventions:
 *   - Elided clitics (l', d', qu', n', s')
 *   - Diacritic & ligature characters (é, è, ê, ç, œ, à, ù…)
 *   - French spaced punctuation before ! ? : ; and inside « guillemets »
 */
export function analyzeFrenchOrthography(text) {
  const src = String(text ?? "");
  const elisions = [];
  for (const m of src.matchAll(FR_ELISION_RE)) {
    elisions.push(m[0]);
  }
  const accents = src.match(FR_ACCENT_RE) || [];
  const spacedPunctMatches = src.match(FR_SPACED_PUNCT_RE) || [];
  const guillemetOpenMatches = src.match(FR_OPEN_GUILLEMET_RE) || [];
  const guillemetCount = (src.match(/[«»]/g) || []).length;
  const unspacedPunctCount = (src.match(/\S[?!:;]/g) || []).length;

  let typographyNote = "Standard French prose";
  if (guillemetCount > 0 || spacedPunctMatches.length > 0) {
    typographyNote =
      `French spaced punctuation (${spacedPunctMatches.length} spaced marks, ${guillemetCount} guillemets)`;
  } else if (unspacedPunctCount > 0) {
    typographyNote = `Tight punctuation (${unspacedPunctCount} mark${
      unspacedPunctCount === 1 ? "" : "s"
    } without thin space)`;
  }

  return {
    elisionCount: elisions.length,
    elisions: [...new Set(elisions)],
    accentCount: accents.length,
    spacedPunctCount: spacedPunctMatches.length + guillemetOpenMatches.length,
    guillemetCount,
    unspacedPunctCount,
    typographyNote,
  };
}

/**
 * Compute live source/target translation diagnostics including character expansion % and tok/s.
 */
export function computeTranslationMetrics({
  source = "",
  translation = "",
  inTokens = 0,
  outTokens = 0,
  ms = 0,
} = {}) {
  const src = String(source ?? "").trim();
  const tgt = String(translation ?? "").trim();
  const srcWords = src ? src.split(/\s+/).filter((w) => /[\p{L}\p{N}]/u.test(w)).length : 0;
  const tgtWords = tgt
    ? tgt.split(/[\s\u00A0\u202F]+/).filter((w) => /[\p{L}\p{N}]/u.test(w)).length
    : 0;
  const srcChars = [...src].length;
  const tgtChars = [...tgt].length;
  const charExpansionPct = srcChars > 0
    ? Math.round(((tgtChars - srcChars) / srcChars) * 1000) / 10
    : 0;
  const fertility = srcWords > 0 ? Math.round((Number(inTokens) / srcWords) * 100) / 100 : 0;
  const tokensPerSec = ms > 0 && outTokens > 0
    ? Math.round((Number(outTokens) / (Number(ms) / 1000)) * 10) / 10
    : 0;
  const french = analyzeFrenchOrthography(tgt);

  return {
    srcWords,
    tgtWords,
    srcChars,
    tgtChars,
    charExpansionPct,
    fertility,
    tokensPerSec,
    french,
  };
}

/**
 * Group SentencePiece pieces into surface words using the U+2581 ('▁') boundary marker.
 */
export function groupPiecesIntoWords(tokens) {
  const list = Array.isArray(tokens) ? tokens : [];
  const groups = [];
  for (const tok of list) {
    const raw = String(tok?.piece ?? tok ?? "");
    if (!raw || raw === "</s>" || raw === "<pad>" || raw === "<unk>" || /^<.*>$/.test(raw)) {
      continue;
    }
    const isStart = raw.startsWith("▁");
    const piece = isStart ? raw.slice(1) : raw;
    if (isStart || groups.length === 0) {
      groups.push({
        text: piece || "▁",
        pieces: [piece || "▁"],
        count: 1,
      });
    } else {
      const last = groups[groups.length - 1];
      last.text += piece;
      last.pieces.push(piece);
      last.count += 1;
    }
  }
  return groups.filter((g) => g.text.length > 0 || g.count > 1);
}

// ── Deterministic Word-Level LCS Diff & Round-Trip Drift Metrics ─────────────

/**
 * Deterministic word-level LCS diff between two strings.
 */
export function computeWordDiff(textA, textB) {
  const a = String(textA ?? "").trim().split(/[\s\u00A0\u202F]+/).filter(Boolean);
  const b = String(textB ?? "").trim().split(/[\s\u00A0\u202F]+/).filter(Boolean);
  const m = a.length;
  const n = b.length;

  const dp = Array.from({ length: m + 1 }, () => new Uint16Array(n + 1));
  for (let i = m - 1; i >= 0; i--) {
    for (let j = n - 1; j >= 0; j--) {
      if (a[i] === b[j]) dp[i][j] = dp[i + 1][j + 1] + 1;
      else dp[i][j] = dp[i + 1][j] >= dp[i][j + 1] ? dp[i + 1][j] : dp[i][j + 1];
    }
  }

  const aTokens = [];
  const bTokens = [];
  let i = 0;
  let j = 0;
  let matched = 0;
  while (i < m && j < n) {
    if (a[i] === b[j]) {
      aTokens.push({ text: a[i], kind: "same" });
      bTokens.push({ text: b[j], kind: "same" });
      matched += 1;
      i += 1;
      j += 1;
    } else if (dp[i + 1][j] >= dp[i][j + 1]) {
      aTokens.push({ text: a[i], kind: "changed" });
      i += 1;
    } else {
      bTokens.push({ text: b[j], kind: "changed" });
      j += 1;
    }
  }
  while (i < m) aTokens.push({ text: a[i++], kind: "changed" });
  while (j < n) bTokens.push({ text: b[j++], kind: "changed" });

  const identical = a.join(" ") === b.join(" ");
  const denom = Math.max(1, Math.max(m, n));
  const overlapRatio = Math.round((matched / denom) * 1000) / 1000;
  const changedWords = aTokens.filter((t) => t.kind === "changed").length +
    bTokens.filter((t) => t.kind === "changed").length;

  return { aTokens, bTokens, identical, changedWords, overlapRatio };
}

function normalizeWordsForDrift(text) {
  return String(text ?? "")
    .toLowerCase()
    .replace(/[^\p{L}\p{N}'’-]+/gu, " ")
    .trim()
    .split(/\s+/)
    .filter(Boolean);
}

/**
 * Compute smoothed sentence-level BLEU-4 (0-100), chrF (0-100), word overlap %, and length expansion %
 * for EN → FR → EN round-trip consistency & drift detection.
 */
export function computeRoundTripMetrics(originalEn, frenchMid, backEn) {
  const refWords = normalizeWordsForDrift(originalEn);
  const hypWords = normalizeWordsForDrift(backEn);

  // Word overlap via case-insensitive LCS
  const m = refWords.length;
  const n = hypWords.length;
  const dp = Array.from({ length: m + 1 }, () => new Uint16Array(n + 1));
  for (let i = m - 1; i >= 0; i--) {
    for (let j = n - 1; j >= 0; j--) {
      dp[i][j] = refWords[i] === hypWords[j]
        ? dp[i + 1][j + 1] + 1
        : Math.max(dp[i + 1][j], dp[i][j + 1]);
    }
  }
  const lcsWords = dp[0][0];
  const wordOverlapPct = Math.round((lcsWords / Math.max(1, Math.max(m, n))) * 1000) / 10;

  // Smoothed sentence BLEU-4 (add-1 smoothing on n >= 2)
  let logPrecSum = 0;
  let activeOrders = 0;
  for (let order = 1; order <= 4; order++) {
    const hypTotal = Math.max(0, n - order + 1);
    const refTotal = Math.max(0, m - order + 1);
    if (hypTotal === 0 || refTotal === 0) continue;
    const refCounts = new Map();
    for (let i = 0; i <= m - order; i++) {
      const gram = refWords.slice(i, i + order).join("\u0000");
      refCounts.set(gram, (refCounts.get(gram) || 0) + 1);
    }
    let clipped = 0;
    const used = new Map();
    for (let i = 0; i <= n - order; i++) {
      const gram = hypWords.slice(i, i + order).join("\u0000");
      const maxAllow = refCounts.get(gram) || 0;
      const seen = used.get(gram) || 0;
      if (seen < maxAllow) {
        clipped += 1;
        used.set(gram, seen + 1);
      }
    }
    const smooth = order === 1 ? 0 : 1;
    const p = Math.max(1e-6, (clipped + smooth) / (hypTotal + smooth));
    logPrecSum += Math.log(p);
    activeOrders += 1;
  }
  const bp = n === 0 ? 0 : n >= m ? 1 : Math.exp(1 - m / Math.max(1, n));
  const bleuPct = activeOrders > 0
    ? Math.round(bp * Math.exp(logPrecSum / activeOrders) * 1000) / 10
    : 0;

  // chrF (character n-grams 1..6, beta=2)
  const refChars = [...String(originalEn ?? "").trim().replace(/\s+/g, " ")];
  const hypChars = [...String(backEn ?? "").trim().replace(/\s+/g, " ")];
  let chrfSum = 0;
  let chrfOrders = 0;
  const betaSq = 4;
  for (let order = 1; order <= 6; order++) {
    if (refChars.length < order || hypChars.length < order) continue;
    const refMap = new Map();
    for (let i = 0; i <= refChars.length - order; i++) {
      const g = refChars.slice(i, i + order).join("");
      refMap.set(g, (refMap.get(g) || 0) + 1);
    }
    const hypMap = new Map();
    for (let i = 0; i <= hypChars.length - order; i++) {
      const g = hypChars.slice(i, i + order).join("");
      hypMap.set(g, (hypMap.get(g) || 0) + 1);
    }
    let match = 0;
    for (const [g, count] of hypMap) {
      match += Math.min(count, refMap.get(g) || 0);
    }
    const hypDen = Math.max(1, hypChars.length - order + 1);
    const refDen = Math.max(1, refChars.length - order + 1);
    const prec = match / hypDen;
    const rec = match / refDen;
    const denom = betaSq * prec + rec;
    const f = denom > 0 ? ((1 + betaSq) * prec * rec) / denom : 0;
    chrfSum += f;
    chrfOrders += 1;
  }
  const chrfPct = chrfOrders > 0 ? Math.round((chrfSum / chrfOrders) * 1000) / 10 : 0;

  const enCharLen = [...String(originalEn ?? "").trim()].length;
  const frCharLen = [...String(frenchMid ?? "").trim()].length;
  const frExpansionPct = enCharLen > 0
    ? Math.round(((frCharLen - enCharLen) / enCharLen) * 1000) / 10
    : 0;

  const driftDiff = computeWordDiff(originalEn, backEn);
  const verdict = chrfPct >= 65 || wordOverlapPct >= 65
    ? "faithful"
    : chrfPct >= 40 || wordOverlapPct >= 40
    ? "moderate"
    : "drifted";

  return {
    wordOverlapPct,
    bleuPct,
    chrfPct,
    frExpansionPct,
    identical: driftDiff.identical,
    driftDiff,
    verdict,
  };
}

// ── Lossless Sanitized .SRT Parser & Formatter ───────────────────────────────

const SRT_TIME_RE = /^(\d{2}:\d{2}:\d{2}[,.]\d{3})\s*-->\s*(\d{2}:\d{2}:\d{2}[,.]\d{3})(.*)$/;

/**
 * Sanitize cue body text for lossless SubRip (.srt) output:
 *   - Neutralizes any `/-{2,}>/g` arrow sequences (`-->`, `--->`) to `→` so cue timing cannot break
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
 * Parse a SubRip (.srt) string into structured cue objects, preserving index & timing verbatim.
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
 * Returns "" when cues is empty. Bilingual mode emits `[frBody, srcBody].filter(Boolean).join("\n")`.
 */
export function formatSrt(cues, { bilingual = false } = {}) {
  const list = Array.isArray(cues) ? cues : [];
  if (list.length === 0) return "";
  return (
    list
      .map((cue, idx) => {
        const num = sanitizeSrtBody(cue.index || String(idx + 1)).replace(/\n/g, " ");
        const timing = cue.timingLine || `${cue.start} --> ${cue.end}`;
        const frBody = sanitizeSrtBody(cue.translation || "");
        const srcBody = sanitizeSrtBody(cue.sourceText || "");
        const body = bilingual ? [frBody, srcBody].filter(Boolean).join("\n") : frBody;
        return `${num}\n${timing}\n${body}`;
      })
      .join("\n\n") + "\n"
  );
}

// ── Plain Document / Line Batch Parser ───────────────────────────────────────

/**
 * Parse plain text / Markdown into non-empty paragraph or sentence items for batch translation.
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
    const segs = splitEnglishSentences(normalized, { maxChars: 240 });
    segs.forEach((s, idx) => {
      items.push({ index: String(idx + 1), metaSummary: `Sentence ${idx + 1}`, sourceText: s });
    });
  }

  if (items.length === 0) throw new Error("No English text lines found to translate.");
  return items;
}

// ── Ragged-Safe RFC 4180 CSV/TSV Parser & OWASP Formula-Safe Exporters ───────

function scoreEnglishColumn(header, values) {
  let score = 0;
  const h = String(header || "").trim().toLowerCase();
  if (
    /^(?:en|eng|english|en_string|en_text|source_en|copy|message|title|description|body|text|label)$/
      .test(h)
  ) {
    score += 120;
  } else if (/english|en_|_en|copy|text|label|desc|msg|prompt/.test(h)) {
    score += 70;
  }
  if (/^(?:id|key|sku|code|screen|max_chars|limit|price|url|status|date)$/.test(h)) {
    score -= 60;
  }

  let wordBonus = 0;
  let numericOrCodeCount = 0;
  for (const raw of values) {
    const v = String(raw ?? "").trim();
    if (!v) continue;
    const words = v.split(/\s+/).filter((w) => /^[A-Za-z][A-Za-z'’-]*$/.test(w));
    wordBonus += words.length * 6 + (/[a-z]{3,}/.test(v) ? 10 : 0);
    if (/^(?:\d+(?:\.\d+)?|[A-Z0-9_.-]+)$/.test(v)) numericOrCodeCount += 1;
  }
  return score + wordBonus - numericOrCodeCount * 15;
}

/**
 * Parse ragged-safe RFC 4180 CSV or TSV text into { headers, rows, delimiter, defaultTextCol }.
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

  const maxCols = Math.max(
    nonEmpty[0].length,
    ...nonEmpty.slice(1).map((r) => r.length),
  );
  const headers = Array.from({ length: maxCols }, (_, idx) => {
    const rawH = (nonEmpty[0][idx] ?? "").trim();
    return rawH || `col_${idx + 1}`;
  });

  const rows = nonEmpty.slice(1).map((r) => {
    const obj = {};
    for (let i = 0; i < headers.length; i++) {
      obj[headers[i]] = (r[i] ?? "").trim();
    }
    return obj;
  });

  let defaultTextCol = headers[0];
  let bestScore = -Infinity;
  for (const h of headers) {
    const s = scoreEnglishColumn(h, rows.map((r) => r[h]));
    if (s > bestScore) {
      bestScore = s;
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
      "file",
      "cue_index",
      "timing",
      "en_source",
      "fr_translation",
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
      "file",
      "item_index",
      "segment_label",
      "en_source",
      "fr_translation",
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

  const safeHeaders = Array.isArray(headers) && headers.length > 0 ? headers : ["en_string"];
  const outHeaders = [...safeHeaders, "fr_translation", "in_tokens", "out_tokens", "ms"];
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
 * Format i18n JSON bundle for localized UI strings (Practical localization export).
 */
export function formatI18nJson({ route, mode, items, stats, numBeams }) {
  const frBundle = {};
  const enBundle = {};
  items.forEach((it, idx) => {
    const key = it.row?.key || it.row?.id || `${mode}_${it.index || idx + 1}`;
    enBundle[key] = it.sourceText ?? "";
    frBundle[key] = it.translation ?? "";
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
      runtime: "@huggingface/transformers@3.7.5 (WASM q8)",
      numBeams,
      stats,
      locales: {
        en: enBundle,
        fr: frBundle,
      },
      items,
    },
    null,
    2,
  );
}

/**
 * Format plain TXT export (French-only or bilingual EN + FR).
 */
export function formatTranslationTxt(items = [], { bilingual = false } = {}) {
  const list = Array.isArray(items) ? items : [];
  if (bilingual) {
    return (
      list
        .map((it) => `[EN] ${it.source || it.sourceText || ""}\n[FR] ${it.translation || ""}`)
        .join("\n\n") + "\n"
    );
  }
  return list.map((it) => it.translation || "").filter(Boolean).join("\n\n") + "\n";
}

/**
 * Format Multi-Model EN→FR→EN Round-Trip Verification CSV (OWASP formula-safe, explicit headers on 0 rows).
 */
export function formatRoundTripCsv(items = []) {
  const cols = [
    "preset_id",
    "en_source",
    "fr_intermediate",
    "en_back_translation",
    "word_overlap_pct",
    "bleu_pct",
    "chrf_pct",
    "fr_expansion_pct",
    "stage1_ms",
    "stage2_ms",
  ];
  const lines = [cols.map(escapeCsvCell).join(",")];
  for (const it of items) {
    lines.push(
      [
        it.presetId ?? "",
        it.sourceText ?? "",
        it.frenchText ?? "",
        it.backText ?? "",
        it.metrics?.wordOverlapPct ?? "",
        it.metrics?.bleuPct ?? "",
        it.metrics?.chrfPct ?? "",
        it.metrics?.frExpansionPct ?? "",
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
 * Format Multi-Model EN→FR→EN Round-Trip Verification JSON.
 */
export function formatRoundTripJson({
  presetId,
  sourceText,
  frenchText,
  backText,
  metrics,
  stage1Stats,
  stage2Stats,
}) {
  return JSON.stringify(
    {
      schemaVersion: 1,
      exportedAt: new Date().toISOString(),
      route: "models/opus-mt-en-fr/multi-model/",
      presetId,
      stage1Forward: {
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
      frenchText,
      backText,
      roundTripMetrics: {
        wordOverlapPct: metrics?.wordOverlapPct ?? 0,
        bleuPct: metrics?.bleuPct ?? 0,
        chrfPct: metrics?.chrfPct ?? 0,
        frExpansionPct: metrics?.frExpansionPct ?? 0,
        verdict: metrics?.verdict ?? "unknown",
      },
    },
    null,
    2,
  );
}

// ── Curated Presets Across All 5 Routes ──────────────────────────────────────

export const OVERVIEW_PRESETS = [
  {
    id: "dev-docs",
    title: "Developer Docs",
    sub: "Browser workers, caching & local inference",
    text:
      "The translation worker runs entirely in your browser using WebAssembly without sending text to an external server. " +
      "Once cached locally, the model starts automatically offline and keeps user documents private.",
  },
  {
    id: "ux-microcopy",
    title: "UX Microcopy",
    sub: "UI actions, questions & confirmations",
    text:
      "Are you sure you want to delete this draft? This action cannot be undone! Click Save changes before closing the tab, or export your project as a local file.",
  },
  {
    id: "legal-terms",
    title: "Legal Terms",
    sub: "Data processing & contractual clauses",
    text:
      "Pursuant to Article 5, the processor shall retain personal data solely for the duration of the agreement and shall notify the controller without undue delay in the event of a security incident.",
  },
  {
    id: "medical-flyer",
    title: "Medical Flyer",
    sub: "Dosage instructions & patient guidance",
    text:
      "Take one tablet twice daily with a full glass of water after meals. Do not exceed the recommended dose, and consult your pharmacist or doctor if symptoms persist for more than three days.",
  },
  {
    id: "editorial-essay",
    title: "Editorial Essay",
    sub: "Literary cadence, quotes & punctuation",
    text:
      'When the morning train crossed the iron bridge, the mist lifted from the river and revealed the old stone roofs. Someone in the carriage whispered: "Look, the whole valley is awake!"',
  },
];

export const BASICS_PRESETS = [
  {
    id: "conditional-nuance",
    title: "Conditional & Hypothetical",
    sub: "Beam 1 vs 2 vs 4 phrasing",
    text:
      "If we had left before dawn, we would have reached the mountain pass by noon without encountering any traffic.",
  },
  {
    id: "relative-clauses",
    title: "Nested Relative Clauses",
    sub: "Gender & participle agreement",
    text:
      "The documents that the engineer sent yesterday evening were already reviewed by the Paris legal team this morning.",
  },
  {
    id: "technical-compound",
    title: "English Noun Stacks",
    sub: "Decomposing prepositional chains",
    text:
      "Browser memory usage and neural model download progress are displayed inside an accessible live status panel.",
  },
  {
    id: "idiomatic-register",
    title: "Polite Request & Modal",
    sub: "Could you / would you mind",
    text:
      "Could you please confirm whether the updated French user interface strings fit inside the navigation bar?",
  },
];

export const REGISTER_SUBJUNCTIVE_PAIRS = [
  {
    id: "vous-vs-tu",
    title: "Formal vous vs Informal tu",
    sub: "Polite customer vs friend chat",
    note:
      "English uses 'you' for both registers. Notice how polite modals ('Could you please…') trigger French 'vous', while casual markers ('Hey… thanks!') can shift toward 'tu' or stay formal depending on training bias.",
    labelA: "Formal polite request (→ vous)",
    labelB: "Casual colleague chat (→ tu?)",
    inputA:
      "Could you please send me the quarterly report before Friday? Thank you very much for your help.",
    inputB: "Hey, can you send me the file tonight? Thanks, you're awesome!",
  },
  {
    id: "subjunctive-necessity",
    title: "Indicative vs Subjunctive (il faut que)",
    sub: "Certainty vs necessity trigger",
    note:
      "French requires the subjunctive mood after necessity/desire ('Il est essentiel que… soit / fasse') whereas certainty ('Il est certain que… est / fait') takes the indicative.",
    labelA: "Certainty trigger (→ indicative)",
    labelB: "Necessity trigger (→ subjunctive)",
    inputA: "It is clear that the team knows the schedule and is ready for the launch.",
    inputB: "It is essential that the team know the schedule and be ready for the launch.",
  },
  {
    id: "subjunctive-concession",
    title: "Causal (because) vs Concessive (although)",
    sub: "parce que + ind. vs bien que + subj.",
    note:
      "Replacing 'because' with 'although' flips French from indicative ('parce qu'il fait') to subjunctive ('bien qu'il fasse').",
    labelA: "Causal clause (→ indicative)",
    labelB: "Concessive clause (→ subjunctive)",
    inputA: "We stayed indoors because the weather was cold and the wind was strong.",
    inputB: "We went out although the weather was cold and the wind was strong.",
  },
  {
    id: "imperative-ui",
    title: "Formal UI Prompt vs Friendly Tip",
    sub: "Veuillez + inf. vs imperative",
    note:
      "Software localization alternates between formal 'Veuillez saisir…' and concise infinitive/tu commands.",
    labelA: "Formal instruction",
    labelB: "Direct friendly prompt",
    inputA: "Please enter a valid email address before submitting your application.",
    inputB: "Enter your email address and hit send when you're ready.",
  },
];

export const PRACTICAL_SRT_SAMPLE = `1
00:00:01,000 --> 00:00:04,200
Welcome to our offline browser translation demo.

2
00:00:04,600 --> 00:00:08,400
Every subtitle cue and timestamp stays untouched on your device.

3
00:00:08,800 --> 00:00:12,500
OPUS-MT translates English lines into French inside a Web Worker.

4
00:00:12,900 --> 00:00:16,800
You can cancel mid-batch or export bilingual subtitles right away.

5
00:00:17,200 --> 00:00:21,000
Zero servers, zero API keys, and full privacy for unreleased scripts.
`;

export const PRACTICAL_CSV_SAMPLE = `key,screen,max_chars,en_string,notes
nav.save_changes,editor,24,"Save changes before leaving",Primary toolbar button
auth.sign_out,account,18,"Sign out of all devices",Account menu action
upload.drop_hint,importer,64,"Drop a subtitle, CSV, or text file here to translate locally",Dropzone prompt
error.offline_retry,status,52,"Connection lost. Please check your network and retry.",Banner error message
export.formula_safe,export,58,"Exported spreadsheet cells are protected against formulas",Security tooltip
`;

export const PRACTICAL_TXT_SAMPLE =
  `Local machine translation unlocks zero-egress localization for product teams.

Every paragraph is translated sequentially inside a background Web Worker so the interface stays responsive while large files process.

When the batch completes, export ready-to-ship French subtitles, localization JSON bundles, or formula-safe spreadsheets.`;

export const WILD_STRESS_PROBES = [
  {
    id: "ui-inflation",
    title: "UI Button Inflation %",
    category: "UI Expansion",
    metricLabel: "Char expansion",
    note:
      "French UI copy routinely expands 15–40% over compact English buttons and tooltips, breaking narrow mobile button layouts unless measured upfront.",
    labelA: "Compact UI buttons",
    labelB: "Descriptive UI tooltip",
    inputA: "Save changes. Undo. Sign out. Settings. Upload file.",
    inputB: "Save your recent changes locally before closing the settings panel or signing out.",
  },
  {
    id: "faux-amis",
    title: "Faux-Amis Traps",
    category: "False Friends",
    metricLabel: "Lexical shift",
    note:
      "English 'actually' ≠ 'actuellement' (means currently), 'eventually' ≠ 'éventuellement' (possibly), 'library' ≠ 'librairie' (bookshop), 'resume' ≠ 'résumé' (summary).",
    labelA: "Faux-amis dense sentence",
    labelB: "Explicit unambiguous gloss",
    inputA: "Actually, I will eventually attend the talk at the library after I update my resume.",
    inputB: "In fact, I will finally go to the lecture at the public library after I update my CV.",
  },
  {
    id: "gender-ambiguity",
    title: "Gender & Number Agreement",
    category: "Morphology",
    metricLabel: "Agreement shift",
    note:
      "English nouns and adjectives ('my friend', 'engineer', 'brilliant', 'they') hide grammatical gender; French forces masculine/feminine agreement across articles, nouns, and adjectives.",
    labelA: "Gender-neutral English",
    labelB: "Explicit feminine context",
    inputA: "My brilliant friend is a talented engineer and a very patient teacher.",
    inputB: "My sister is a talented engineer and she is also a very patient teacher.",
  },
  {
    id: "idioms",
    title: "English Idioms",
    category: "Figurative",
    metricLabel: "Idiom overlap",
    note:
      "Probes whether MarianMT maps fixed English idioms ('raining cats and dogs', 'break a leg', 'piece of cake') to natural French equivalents or literal calques.",
    labelA: "Idiomatic English",
    labelB: "Literal paraphrase",
    inputA:
      "It is raining cats and dogs outside, so installing this local model will be a piece of cake.",
    inputB: "It is raining heavily outside, so installing this local model will be very easy.",
  },
  {
    id: "acronyms",
    title: "Tech Acronyms & Anglicisms",
    category: "Terminology",
    metricLabel: "Terminology delta",
    note:
      "French technical writing keeps some acronyms (API, JSON, HTTP) while translating others (AI → IA, CPU → processeur, FAQ → foire aux questions).",
    labelA: "Acronym-heavy stack",
    labelB: "Expanded technical prose",
    inputA: "Our browser AI uses WebAssembly to parse JSON from the API and export a local PDF.",
    inputB:
      "Our browser artificial intelligence parses structured data from the interface and exports a local document.",
  },
  {
    id: "passive-voice",
    title: "English Passive Voice",
    category: "Voice & Syntax",
    metricLabel: "Syntactic shift",
    note:
      "English relies heavily on passive constructions ('was fixed by', 'was shipped'); French often shifts to active 'on', pronominal 'se', or explicit passive 'a été corrigé par'.",
    labelA: "Passive voice",
    labelB: "Active voice",
    inputA:
      "The critical security bug was fixed by the engineering team before the release was shipped.",
    inputB: "The engineering team fixed the critical security bug before they shipped the release.",
  },
];

export const MULTI_MODEL_PRESETS = [
  {
    id: "ux-action",
    title: "UX Confirmation Copy",
    sub: "Short product microcopy",
    text:
      "Are you sure you want to clear the cached model weights from your browser? You can re-download them anytime.",
  },
  {
    id: "worker-arch",
    title: "Web Worker Architecture",
    sub: "Technical browser prose",
    text:
      "Running neural translation inside a dedicated Web Worker keeps the user interface responsive while WebAssembly computes each token.",
  },
  {
    id: "faux-ami-roundtrip",
    title: "Faux-Amis Round-Trip",
    sub: "Stress lexical drift",
    text:
      "Actually, the librarian eventually found the missing archive in the basement and sent a brief summary to the director.",
  },
  {
    id: "support-reply",
    title: "Support Escalation Reply",
    sub: "Customer billing & polite tone",
    text:
      "Thank you for reporting the duplicate charge on your annual subscription. Our billing team has issued a full refund to your card.",
  },
  {
    id: "privacy-clause",
    title: "Zero-Egress Privacy Clause",
    sub: "Legal & compliance text",
    text:
      "All uploaded subtitle files and spreadsheets are processed exclusively on your device and are never transmitted to any third-party server.",
  },
];
