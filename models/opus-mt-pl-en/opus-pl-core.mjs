// Pure, Node-testable domain core for OPUS-MT PL→EN (Helsinki-NLP/opus-mt-pl-en → Xenova/opus-mt-pl-en).
// Zero DOM or browser globals: runs identically in the Web Worker, browser pages, and Node unit tests.

export const SLUG = "opus-mt-pl-en";
export const UPSTREAM_MODEL = "Helsinki-NLP/opus-mt-pl-en";
export const ONNX_REPO = "Xenova/opus-mt-pl-en";
export const TASK = "translation";
export const DTYPE = "q8";
export const DEVICE = "wasm";
export const RUNTIME = "transformers.js";
export const LICENSE_NAME = "Apache-2.0";
export const LICENSE_URL = "https://www.apache.org/licenses/LICENSE-2.0";

// Verified live via https://huggingface.co/api/models/Xenova/opus-mt-pl-en?blobs=true
// and live headless Chrome network capture on @huggingface/transformers@3.7.5 (dtype: "q8").
export const ENCODER_BYTES = 52_095_390; // onnx/encoder_model_quantized.onnx
export const DECODER_BYTES = 59_402_168; // onnx/decoder_model_merged_quantized.onnx
export const MODEL_TOTAL_BYTES = ENCODER_BYTES + DECODER_BYTES; // 111,497,558 B (111.50 MB q8 ONNX)
export const MODEL_SIZE_MB = 111.5;
export const TOKENIZER_BYTES = 6_118_576; // tokenizer.json
export const CONFIG_BYTES = 1_376 + 293 + 280 + 74; // config.json + generation_config.json + tokenizer_config.json + special_tokens_map.json
export const FIRST_VISIT_BYTES = MODEL_TOTAL_BYTES + TOKENIZER_BYTES + CONFIG_BYTES; // 117,618,157 B
export const FIRST_VISIT_MB = 117.62;

// Verified live via https://huggingface.co/Xenova/opus-mt-pl-en/resolve/main/config.json
export const MODEL_VOCAB_SIZE = 63_430;
export const MODEL_MAX_LENGTH = 512;
export const ENCODER_LAYERS = 6;
export const DECODER_LAYERS = 6;
export const D_MODEL = 512;
export const ATTENTION_HEADS = 8;
export const FFN_DIM = 2048;
export const PAD_TOKEN_ID = 63_429;
export const DECODER_START_TOKEN_ID = 63_429;
export const EOS_TOKEN_ID = 0;
export const DEFAULT_CONFIG_BEAMS = 6;

// Upstream Helsinki-NLP/opus-mt-pl-en evaluation benchmarks (OPUS-2019-12-18)
export const BENCHMARKS = {
  tatoebaBleu: 54.9,
  tatoebaChrf: 0.701,
};

// Stage 2: DistilBERT SST-2 English Sentiment Verifier (reuses ../distilbert-base-uncased-finetuned-sst-2-english/worker.js)
// Verified live via https://huggingface.co/api/models/Xenova/distilbert-base-uncased-finetuned-sst-2-english?blobs=true
export const STAGE2_UPSTREAM_MODEL = "distilbert/distilbert-base-uncased-finetuned-sst-2-english";
export const STAGE2_ONNX_REPO = "Xenova/distilbert-base-uncased-finetuned-sst-2-english";
export const STAGE2_DTYPE = "q8";
export const STAGE2_ONNX_BYTES = 67_581_197; // onnx/model_quantized.onnx
export const STAGE2_SIZE_MB = 67.58;
export const STAGE2_TOKENIZER_BYTES = 712_628; // tokenizer.json + configs
export const STAGE2_FIRST_VISIT_MB = 68.29;
export const STAGE2_LICENSE = "Apache-2.0";
export const COMBINED_MULTI_MB = 179.08; // 111.50 + 67.58 MB q8 ONNX
export const COMBINED_FIRST_VISIT_MB = 185.91; // 117.62 + 68.29 MB first visit

export const DEFAULT_NUM_BEAMS = 1;
export const MIN_NUM_BEAMS = 1;
export const MAX_NUM_BEAMS = 6;
export const DEFAULT_LENGTH_PENALTY = 1.0;
export const MIN_LENGTH_PENALTY = 0.5;
export const MAX_LENGTH_PENALTY = 2.0;
export const DEFAULT_MAX_NEW_TOKENS = 256;
export const MIN_MAX_NEW_TOKENS = 16;
export const MAX_MAX_NEW_TOKENS = 512;

export function clampNumBeams(val) {
  const n = Math.round(Number(val));
  if (!Number.isFinite(n)) return DEFAULT_NUM_BEAMS;
  return Math.min(MAX_NUM_BEAMS, Math.max(MIN_NUM_BEAMS, n));
}

export function clampLengthPenalty(val) {
  const n = Number(val);
  if (!Number.isFinite(n)) return DEFAULT_LENGTH_PENALTY;
  return Math.round(Math.min(MAX_LENGTH_PENALTY, Math.max(MIN_LENGTH_PENALTY, n)) * 100) / 100;
}

export function clampMaxNewTokens(val) {
  const n = Math.round(Number(val));
  if (!Number.isFinite(n)) return DEFAULT_MAX_NEW_TOKENS;
  return Math.min(MAX_MAX_NEW_TOKENS, Math.max(MIN_MAX_NEW_TOKENS, n));
}

// ── Architecture Pipeline Strip Metadata ─────────────────────────────────────

export const ARCHITECTURE_STAGES = [
  {
    step: "1. SentencePiece",
    detail:
      "Shared 63,430-piece PL/EN vocabulary preserves all 9 Polish diacritics (ą ć ę ł ń ó ś ź ż) and segments consonant clusters (szcz, chrz, źdź) and case endings.",
  },
  {
    step: "2. 6-Layer Encoder",
    detail:
      "encoder_model_quantized.onnx (52.10 MB q8): d_model=512, 8 heads, Swish FFN=2048, static sinusoidal positions up to 512 tokens.",
  },
  {
    step: "3. 6-Layer Decoder",
    detail:
      "decoder_model_merged_quantized.onnx (59.40 MB q8): KV-cached cross-attention resolves Polish pro-drop subjects, 7 grammatical cases, and verbal aspect.",
  },
  {
    step: "4. Beam & Length Penalty",
    detail:
      "num_beams=1 for fast greedy TextStreamer output, or 2–6 (config default 6) with length_penalty (0.5–2.0) to balance concise vs fuller English phrasing.",
  },
];

// ── Polish Sentence Splitter ─────────────────────────────────────────────────

const PL_ABBREVIATIONS = new Set([
  "np",
  "tj",
  "tzn",
  "m.in",
  "itd",
  "itp",
  "prof",
  "dr",
  "mgr",
  "inż",
  "hab",
  "ul",
  "al",
  "pl",
  "os",
  "ok",
  "godz",
  "zł",
  "tys",
  "mln",
  "mld",
  "r",
  "w",
  "nr",
  "str",
  "pkt",
  "ust",
  "art",
  "poz",
  "dz",
  "sp",
  "z o.o",
  "s.a",
  "św",
  "bł",
  "tzw",
  "ds",
  "ws",
  "wg",
  "dot",
  "cdn",
  "jw",
  "ps",
  "st",
  "lut",
  "mar",
  "kwi",
  "cze",
  "lip",
  "sie",
  "wrz",
  "paź",
  "lis",
  "gru",
]);

const CLOSERS_RE = /["'»”’)\]]/;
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
 * Split Polish prose into MarianMT-safe sentences while preserving Polish abbreviations
 * (np., tj., tzn., m.in., itd., itp., prof., dr., ul., godz., tys., r.), initials, ordinals, and quotes.
 */
export function splitPolishSentences(text, { maxChars = 260 } = {}) {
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
        const lastWord = (before.match(/([\p{L}\p{N}./\-]+)$/u) || [])[1] || "";
        const lowerWord = lastWord.toLowerCase();
        const after = para.slice(end).trimStart();
        const isItdBoundary = (lowerWord === "itd" || lowerWord === "itp") &&
          /^[\p{Lu}"'»„“]/u.test(after);
        if ((PL_ABBREVIATIONS.has(lowerWord) || /^\p{Lu}$/u.test(lastWord)) && !isItdBoundary) {
          continue;
        }
        // Polish ordinals ("29. listopada") or lowercase continuation after digits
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

// ── Polish Morphology, Diacritics (ą ć ę ł ń ó ś ź ż) & PLN Tokens ───────────

const PL_DIACRITIC_RE = /[ąćęłńóśźżĄĆĘŁŃÓŚŹŻ]/g;
const PL_WORD_RE = /[\p{L}][\p{L}'’\-]*/gu;
const PL_DIGRAPH_RE = /(?:sz|cz|rz|dz|dź|dż|ch)/gi;
const PL_CURRENCY_RE =
  /(?:(?<![\p{L}\p{N}])\d[\d\s.]*(?:,\d+)?\s*(?:zł\.?|PLN|złotych|złote|złoty)(?![\p{L}\p{N}])|(?<![\p{L}\p{N}])(?:PLN|zł\.?)\s*\d[\d\s.]*(?:,\d+)?(?![\p{L}\p{N}]))/giu;

const PL_ASCII_MAP = {
  ą: "a",
  ć: "c",
  ę: "e",
  ł: "l",
  ń: "n",
  ó: "o",
  ś: "s",
  ź: "z",
  ż: "z",
  Ą: "A",
  Ć: "C",
  Ę: "E",
  Ł: "L",
  Ń: "N",
  Ó: "O",
  Ś: "S",
  Ź: "Z",
  Ż: "Z",
};

/**
 * Strip the 9 Polish diacritic characters (ą ć ę ł ń ó ś ź ż) to plain ASCII equivalents
 * for live diacritic ablation testing.
 */
export function stripPolishDiacritics(text) {
  return String(text ?? "").replace(PL_DIACRITIC_RE, (ch) => PL_ASCII_MAP[ch] ?? ch);
}

/**
 * Analyze Polish source morphology: 9-diacritic count, long inflected/compound words (>=11 letters),
 * consonant digraphs (sz/cz/rz/dz/dź/dż/ch), and zł/PLN currency tokens.
 */
export function analyzePolishMorphology(text) {
  const src = String(text ?? "");
  const diacritics = src.match(PL_DIACRITIC_RE) || [];
  const words = src.match(PL_WORD_RE) || [];
  const longWords = [];
  for (const w of words) {
    const clean = w.replace(/['’-]/g, "");
    if ([...clean].length >= 11) longWords.push(w);
  }
  const uniqueLongWords = [...new Set(longWords)];
  const digraphs = src.match(PL_DIGRAPH_RE) || [];
  const currencyHits = src.match(PL_CURRENCY_RE) || [];

  const breakdown = {
    aogonek: (src.match(/[ąĄ]/g) || []).length,
    cacute: (src.match(/[ćĆ]/g) || []).length,
    eogonek: (src.match(/[ęĘ]/g) || []).length,
    lstroke: (src.match(/[łŁ]/g) || []).length,
    nacute: (src.match(/[ńŃ]/g) || []).length,
    oacute: (src.match(/[óÓ]/g) || []).length,
    sacute: (src.match(/[śŚ]/g) || []).length,
    zacute: (src.match(/[źŹ]/g) || []).length,
    zdot: (src.match(/[żŻ]/g) || []).length,
  };

  const parts = [];
  if (diacritics.length > 0) {
    parts.push(`${diacritics.length} Polish diacritic${diacritics.length === 1 ? "" : "s"}`);
  }
  if (uniqueLongWords.length > 0) {
    parts.push(
      `${uniqueLongWords.length} long inflected/compound${uniqueLongWords.length === 1 ? "" : "s"}`,
    );
  }
  if (digraphs.length > 0) {
    parts.push(`${digraphs.length} digraph${digraphs.length === 1 ? "" : "s"}`);
  }
  if (currencyHits.length > 0) {
    parts.push(`${currencyHits.length} zł/PLN`);
  }

  return {
    diacriticCount: diacritics.length,
    breakdown,
    longWordCount: uniqueLongWords.length,
    longWords: uniqueLongWords,
    digraphCount: digraphs.length,
    currencyCount: currencyHits.length,
    wordCount: words.length,
    summaryNote: parts.length > 0 ? parts.join(" · ") : "ASCII-only / unaccented text",
  };
}

// ── Glossary Parsing & Hit Coverage Diagnostics ──────────────────────────────

export function parseGlossaryText(rawText) {
  const lines = String(rawText ?? "")
    .replace(/^\uFEFF/, "")
    .replace(/\r\n?/g, "\n")
    .split("\n");
  const entries = [];
  const seen = new Set();

  for (const rawLine of lines) {
    const line = rawLine.trim();
    if (!line || line.startsWith("#") || line.startsWith("//")) continue;
    let parts = null;
    for (const sep of ["=>", "->", "=", "\t", ","]) {
      const idx = line.indexOf(sep);
      if (idx > 0) {
        parts = [line.slice(0, idx).trim(), line.slice(idx + sep.length).trim()];
        break;
      }
    }
    if (!parts || !parts[0] || !parts[1]) continue;
    const key = parts[0].toLowerCase();
    if (seen.has(key)) continue;
    seen.add(key);
    entries.push({ sourceTerm: parts[0], targetTerm: parts[1] });
  }
  return entries;
}

function escapeRegExp(str) {
  return String(str).replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

function containsTerm(haystack, term) {
  const t = String(term ?? "").trim();
  if (!t) return false;
  const re = new RegExp(`(?<![\\p{L}\\p{N}])${escapeRegExp(t)}(?![\\p{L}\\p{N}])`, "iu");
  return re.test(String(haystack ?? ""));
}

export function evaluateGlossaryHits(sourceText, englishText, glossaryEntries = []) {
  const list = Array.isArray(glossaryEntries) ? glossaryEntries : [];
  const applicable = [];
  const matched = [];
  const missed = [];

  for (const entry of list) {
    if (!entry?.sourceTerm || !entry?.targetTerm) continue;
    if (!containsTerm(sourceText, entry.sourceTerm)) continue;
    const hit = containsTerm(englishText, entry.targetTerm);
    const rec = { ...entry, matched: hit };
    applicable.push(rec);
    if (hit) matched.push(rec);
    else missed.push(rec);
  }

  const coveragePct = applicable.length > 0
    ? Math.round((matched.length / applicable.length) * 1000) / 10
    : null;

  return {
    totalRules: list.length,
    applicableCount: applicable.length,
    matchedCount: matched.length,
    missedCount: missed.length,
    coveragePct,
    applicable,
    matched,
    missed,
  };
}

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
  const polish = analyzePolishMorphology(src);

  return {
    srcWords,
    tgtWords,
    srcChars,
    tgtChars,
    charExpansionPct,
    fertility,
    tokensPerSec,
    polish,
  };
}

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

// ── Deterministic Word-Level LCS Diff, Numeric/PLN Parity & BLEU / chrF ──────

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

function normalizeWords(text) {
  return String(text ?? "")
    .toLowerCase()
    .replace(/[^\p{L}\p{N}'’-]+/gu, " ")
    .trim()
    .split(/\s+/)
    .filter(Boolean);
}

function normalizeNumToken(tok) {
  return String(tok ?? "").replace(/,/g, ".");
}

/**
 * Compute numeric/digit parity between Polish source and English translation,
 * treating Polish decimal commas (`149,50`, `37,5`) and English decimal points (`149.50`, `37.5`) as equivalent,
 * and flagging currency hallucinations (`zł`/`PLN` rewritten to `$`/`USD`).
 */
export function computeNumericParity(sourcePl, targetEn) {
  const src = String(sourcePl ?? "");
  const tgt = String(targetEn ?? "");
  const numsOrig = (src.match(/\d+(?:[.,]\d+)?/g) || []).map(normalizeNumToken);
  const numsTgt = (tgt.match(/\d+(?:[.,]\d+)?/g) || []).map(normalizeNumToken);
  const tgtCounts = new Map();
  for (const n of numsTgt) tgtCounts.set(n, (tgtCounts.get(n) || 0) + 1);
  let matched = 0;
  for (const n of numsOrig) {
    const rem = tgtCounts.get(n) || 0;
    if (rem > 0) {
      matched += 1;
      tgtCounts.set(n, rem - 1);
    }
  }
  const total = numsOrig.length;
  const preservedPct = total > 0 ? Math.round((matched / total) * 1000) / 10 : 100;
  const srcHadPln = /(?<![\p{L}\p{N}])(?:zł\.?|PLN|złotych|złote|złoty)(?![\p{L}\p{N}])/iu.test(
    src,
  );
  const tgtHallucinatedUsd = srcHadPln && /\$|\bUSD\b/i.test(tgt) &&
    !/(?<![\p{L}\p{N}])(?:zł\.?|PLN|zloty|zlotys|złoty|złotych|złote)(?![\p{L}\p{N}])/iu.test(
      tgt,
    );
  return { expectedCount: total, matchedCount: matched, preservedPct, tgtHallucinatedUsd };
}

export function computeBleuChrfMetrics(referenceText, hypothesisText) {
  const refWords = normalizeWords(referenceText);
  const hypWords = normalizeWords(hypothesisText);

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

  const refChars = [...String(referenceText ?? "").trim().replace(/\s+/g, " ")];
  const hypChars = [...String(hypothesisText ?? "").trim().replace(/\s+/g, " ")];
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

  return { wordOverlapPct, bleuPct, chrfPct };
}

export function evaluateFalseFriend(translation, item) {
  const out = String(translation ?? "");
  const trapHit = item?.trapRe ? new RegExp(item.trapRe, "i").test(out) : false;
  const correctHit = item?.correctRe ? new RegExp(item.correctRe, "i").test(out) : false;
  let verdict = "unclear";
  if (correctHit && !trapHit) verdict = "avoided";
  else if (trapHit && !correctHit) verdict = "trapped";
  else if (trapHit && correctHit) verdict = "mixed";
  return { trapHit, correctHit, verdict };
}

// ── Lossless Sanitized .SRT Parser & Formatter ───────────────────────────────

const SRT_TIME_RE = /^(\d{2}:\d{2}:\d{2}[,.]\d{3})\s*-->\s*(\d{2}:\d{2}:\d{2}[,.]\d{3})(.*)$/;

export function sanitizeSrtBody(text) {
  return String(text ?? "")
    .replace(/\r\n?/g, "\n")
    .replace(/-{2,}>/g, "→")
    .split("\n")
    .map((l) => l.trim())
    .filter(Boolean)
    .join("\n");
}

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
    const segs = splitPolishSentences(normalized, { maxChars: 240 });
    segs.forEach((s, idx) => {
      items.push({ index: String(idx + 1), metaSummary: `Sentence ${idx + 1}`, sourceText: s });
    });
  }

  if (items.length === 0) throw new Error("No Polish text lines found to translate.");
  return items;
}

// ── JSON Localization Input Parser ───────────────────────────────────────────

function flattenJsonLocale(obj, prefix = "", out = []) {
  for (const [k, v] of Object.entries(obj)) {
    const fullKey = prefix ? `${prefix}.${k}` : k;
    if (typeof v === "string") {
      if (v.trim()) out.push({ key: fullKey, text: v.trim() });
    } else if (v && typeof v === "object" && !Array.isArray(v)) {
      flattenJsonLocale(v, fullKey, out);
    }
  }
  return out;
}

export function parseJsonBatch(rawText) {
  const normalized = String(rawText ?? "").replace(/^\uFEFF/, "").trim();
  if (!normalized) throw new Error("JSON input is empty.");

  let parsed;
  try {
    parsed = JSON.parse(normalized);
  } catch (err) {
    throw new Error(`Invalid JSON syntax: ${err?.message || err}`);
  }

  const items = [];
  if (Array.isArray(parsed)) {
    parsed.forEach((entry, idx) => {
      if (typeof entry === "string" && entry.trim()) {
        items.push({
          index: String(idx + 1),
          row: { key: `item_${idx + 1}` },
          metaSummary: `item_${idx + 1}`,
          sourceText: entry.trim(),
        });
      } else if (entry && typeof entry === "object") {
        const key = String(entry.key ?? entry.id ?? `item_${idx + 1}`);
        const text = String(
          entry.pl ?? entry.pl_string ?? entry.polish ?? entry.source ?? entry.text ?? "",
        ).trim();
        if (text) {
          items.push({
            index: String(idx + 1),
            row: { key },
            metaSummary: key,
            sourceText: text,
          });
        }
      }
    });
  } else if (parsed && typeof parsed === "object") {
    const root = parsed.locales?.pl && typeof parsed.locales.pl === "object"
      ? parsed.locales.pl
      : parsed;
    const flat = flattenJsonLocale(root);
    flat.forEach((pair, idx) => {
      items.push({
        index: String(idx + 1),
        row: { key: pair.key },
        metaSummary: pair.key,
        sourceText: pair.text,
      });
    });
  }

  if (items.length === 0) {
    throw new Error("No translatable Polish strings found in JSON.");
  }
  return items;
}

// ── Ragged-Safe RFC 4180 CSV/TSV Parser & OWASP Formula-Safe Exporters ───────

function scorePolishColumn(header, values) {
  let score = 0;
  const h = String(header || "").trim().toLowerCase();
  if (
    /^(?:pl|pol|polish|polski|pl_string|pl_text|source_pl|tekst|zdanie|wiadomość|wiadomosc|opis|tytuł|tytul|treść|tresc|copy|message|title|description|body|text|label)$/
      .test(h)
  ) {
    score += 120;
  } else if (/polish|polski|pl_|_pl|tekst|zdanie|copy|text|label|desc|msg|prompt/.test(h)) {
    score += 70;
  }
  if (
    /^(?:id|key|sku|code|screen|max_chars|limit|price|url|status|date|priority|priorytet)$/.test(h)
  ) {
    score -= 60;
  }

  let wordBonus = 0;
  let numericOrCodeCount = 0;
  for (const raw of values) {
    const v = String(raw ?? "").trim();
    if (!v) continue;
    const words = v.split(/\s+/).filter((w) => /^[\p{L}][\p{L}'’-]*$/u.test(w));
    wordBonus += words.length * 6 + (/[\p{Ll}]{3,}/u.test(v) ? 10 : 0);
    if (/[ąćęłńóśźż]/i.test(v)) wordBonus += 20;
    if (/^(?:\d+(?:[.,]\d+)?|[A-Z0-9_.-]+)$/.test(v)) numericOrCodeCount += 1;
  }
  return score + wordBonus - numericOrCodeCount * 15;
}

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
    const s = scorePolishColumn(h, rows.map((r) => r[h]));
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

export function formatBatchCsv(mode, items = [], headers = []) {
  const list = Array.isArray(items) ? items : [];
  if (mode === "srt") {
    const cols = [
      "file",
      "cue_index",
      "timing",
      "pl_source",
      "en_translation",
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

  if (mode === "txt" || mode === "json") {
    const cols = [
      "file",
      "item_index",
      "key_or_segment",
      "pl_source",
      "en_translation",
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
          it.row?.key || it.metaSummary || "",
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

  const safeHeaders = Array.isArray(headers) && headers.length > 0 ? headers : ["pl_string"];
  const outHeaders = [...safeHeaders, "en_translation", "in_tokens", "out_tokens", "ms"];
  const lines = [outHeaders.map(escapeCsvCell).join(",")];
  for (const it of list) {
    const vals = safeHeaders.map((h) => it.row?.[h] ?? "");
    vals.push(it.translation ?? "", it.inTokens ?? "", it.outTokens ?? "", it.ms ?? "");
    lines.push(vals.map(escapeCsvCell).join(","));
  }
  return lines.join("\r\n") + "\r\n";
}

export function escapeXml(value) {
  return String(value ?? "")
    .replace(/[\u0000-\u0008\u000B\u000C\u000E-\u001F\u007F]/g, "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&apos;");
}

export function formatBatchTmx(
  items = [],
  { creationTool = "web-ai-showcase/opus-mt-pl-en" } = {},
) {
  const list = Array.isArray(items) ? items : [];
  const header = [
    `<?xml version="1.0" encoding="UTF-8"?>`,
    `<tmx version="1.4">`,
    `  <header creationtool="${
      escapeXml(creationTool)
    }" creationtoolversion="1.0" datatype="PlainText" segtype="sentence" adminlang="en" srclang="pl" o-tmf="OPUS-MT">`,
    `    <note>${escapeXml(`${UPSTREAM_MODEL} (${ONNX_REPO}, ${LICENSE_NAME})`)}</note>`,
    `  </header>`,
    `  <body>`,
  ];
  const body = list.map((it, idx) => {
    const tuid = escapeXml(
      it.row?.key || it.row?.id || `${it.fileName ? it.fileName + "#" : ""}${it.index || idx + 1}`,
    );
    const src = escapeXml(it.sourceText ?? it.source ?? "");
    const tgt = escapeXml(it.translation ?? "");
    return [
      `    <tu tuid="${tuid}">`,
      `      <tuv xml:lang="pl"><seg>${src}</seg></tuv>`,
      `      <tuv xml:lang="en"><seg>${tgt}</seg></tuv>`,
      `    </tu>`,
    ].join("\n");
  });
  return [...header, ...body, `  </body>`, `</tmx>`].join("\n") + "\n";
}

export function escapeMarkdownCell(value) {
  return String(value ?? "")
    .replace(/\r\n?/g, " ")
    .replace(/\n+/g, " ")
    .replace(/\|/g, "\\|")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .trim();
}

export function formatBatchMarkdown(mode, items = []) {
  const list = Array.isArray(items) ? items : [];
  const lines = [
    `# OPUS-MT PL→EN Localization Export (${String(mode || "batch").toUpperCase()})`,
    ``,
    `- **Upstream model:** ${UPSTREAM_MODEL} (${ONNX_REPO}, ${LICENSE_NAME})`,
    `- **Runtime:** @huggingface/transformers@3.7.5 (WASM q8)`,
    `- **Items:** ${list.length}`,
    ``,
    `| # | Context | Polish Source | English Translation | ms |`,
    `| --- | --- | --- | --- | ---: |`,
  ];
  list.forEach((it, idx) => {
    const ctx = it.fileName
      ? `${it.fileName} · ${it.timingLine || it.metaSummary || ""}`
      : (it.timingLine || it.metaSummary || "—");
    lines.push(
      `| ${escapeMarkdownCell(it.index || idx + 1)} | ${escapeMarkdownCell(ctx)} | ${
        escapeMarkdownCell(it.sourceText ?? "")
      } | ${escapeMarkdownCell(it.translation ?? "")} | ${
        it.ms != null ? Math.round(it.ms) : "—"
      } |`,
    );
  });
  return lines.join("\n") + "\n";
}

export function formatTranslationJson(
  { route, mode, items, stats, numBeams, lengthPenalty = 1.0, maxNewTokens },
) {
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
      params: { numBeams, lengthPenalty, maxNewTokens },
      stats,
      items,
    },
    null,
    2,
  );
}

export function formatI18nJson({ route, mode, items, stats, numBeams }) {
  const plBundle = {};
  const enBundle = {};
  items.forEach((it, idx) => {
    const key = it.row?.key || it.row?.id || `${mode}_${it.index || idx + 1}`;
    plBundle[key] = it.sourceText ?? "";
    enBundle[key] = it.translation ?? "";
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
        pl: plBundle,
        en: enBundle,
      },
      items,
    },
    null,
    2,
  );
}

export function formatTranslationTxt(items = [], { bilingual = false } = {}) {
  const list = Array.isArray(items) ? items : [];
  if (bilingual) {
    return (
      list
        .map((it) => `[PL] ${it.source || it.sourceText || ""}\n[EN] ${it.translation || ""}`)
        .join("\n\n") + "\n"
    );
  }
  return list.map((it) => it.translation || "").filter(Boolean).join("\n\n") + "\n";
}

// ── Multi-Model PL→EN + DistilBERT SST-2 Triage Exporters ────────────────────

export function formatTriageCsv(items = []) {
  const cols = [
    "preset_id",
    "pl_source",
    "en_translation",
    "sst2_label",
    "sst2_confidence",
    "logit_margin",
    "triage_action",
    "numeric_parity_pct",
    "pln_hallucination",
    "stage1_ms",
    "stage2_ms",
  ];
  const lines = [cols.map(escapeCsvCell).join(",")];
  for (const it of items) {
    lines.push(
      [
        it.presetId ?? "",
        it.sourceText ?? "",
        it.translation ?? "",
        it.sst2Label ?? "",
        it.sst2Score != null ? Number(it.sst2Score).toFixed(4) : "",
        it.logitMargin != null ? Number(it.logitMargin).toFixed(3) : "",
        it.triageAction ?? "",
        it.numericParityPct ?? "",
        it.tgtHallucinatedUsd ? "usd_hallucination" : "ok",
        it.stage1Ms ?? "",
        it.stage2Ms ?? "",
      ]
        .map(escapeCsvCell)
        .join(","),
    );
  }
  return lines.join("\r\n") + "\r\n";
}

export function formatTriageMarkdown(items = []) {
  const list = Array.isArray(items) ? items : [];
  const lines = [
    `# PL → EN Translation + DistilBERT SST-2 English Sentiment Triage`,
    ``,
    `- **Stage 1:** \`${UPSTREAM_MODEL}\` (\`${ONNX_REPO}\`, ${LICENSE_NAME})`,
    `- **Stage 2:** \`${STAGE2_UPSTREAM_MODEL}\` (\`${STAGE2_ONNX_REPO}\`, ${STAGE2_LICENSE})`,
    ``,
    `| Preset | Polish Source | English Translation | SST-2 Sentiment | Margin | Latency |`,
    `| --- | --- | --- | --- | ---: | ---: |`,
  ];
  for (const it of list) {
    const labelCell = it.sst2Label
      ? `${it.sst2Label} (${
        it.sst2Score != null ? (Number(it.sst2Score) * 100).toFixed(1) + "%" : "—"
      })`
      : "—";
    const marginCell = it.logitMargin != null ? Number(it.logitMargin).toFixed(2) : "—";
    const ms = Number(it.stage1Ms || 0) + Number(it.stage2Ms || 0);
    lines.push(
      `| ${escapeMarkdownCell(it.presetId ?? "")} | ${escapeMarkdownCell(it.sourceText ?? "")} | ${
        escapeMarkdownCell(it.translation ?? "")
      } | ${escapeMarkdownCell(labelCell)} | ${marginCell} | ${ms} ms |`,
    );
  }
  return lines.join("\n") + "\n";
}

export function formatTriageJson({
  presetId,
  sourceText,
  translation,
  sst2Label,
  sst2Score,
  probs,
  rawLogits,
  logitMargin,
  entropyBits,
  triageAction,
  numericParity,
  stage1Stats,
  stage2Stats,
}) {
  return JSON.stringify(
    {
      schemaVersion: 1,
      exportedAt: new Date().toISOString(),
      route: "models/opus-mt-pl-en/multi-model/",
      presetId,
      stages: [
        {
          stage: 1,
          task: "translation",
          upstreamModel: UPSTREAM_MODEL,
          onnxRepo: ONNX_REPO,
          dtype: DTYPE,
          license: LICENSE_NAME,
          ...stage1Stats,
        },
        {
          stage: 2,
          task: "text-classification",
          upstreamModel: STAGE2_UPSTREAM_MODEL,
          onnxRepo: STAGE2_ONNX_REPO,
          dtype: STAGE2_DTYPE,
          license: STAGE2_LICENSE,
          ...stage2Stats,
        },
      ],
      sourcePl: sourceText,
      translationEn: translation,
      sentimentTriage: {
        label: sst2Label,
        confidence: sst2Score,
        probs,
        rawLogits,
        logitMargin,
        entropyBits,
        triageAction,
      },
      numericParity,
    },
    null,
    2,
  );
}

// ── Curated Polish 5-Route Presets ───────────────────────────────────────────

export const OVERVIEW_PRESETS = [
  {
    id: "diacritics-all9",
    title: "All 9 Diacritics · Żółć & Łódź",
    sub: "ą ć ę ł ń ó ś ź ż",
    text:
      "Zażółć gęślą jaźń — powiedział przewodnik w Łodzi, pokazując źródło czystej wody i piękny park miejski.",
  },
  {
    id: "gdpr-legal",
    title: "GDPR & Legal Compliance",
    sub: "Formal register · abbreviations",
    text:
      "Zgodnie z art. 13 ust. 1 RODO administrator danych (np. spółka z o.o.) informuje o przetwarzaniu dokumentów wyłącznie lokalnie w przeglądarce.",
  },
  {
    id: "support-pln",
    title: "E-Commerce Support · zł / PLN",
    sub: "Comma decimal · invoice",
    text:
      "Zamówienie nr 4821 zostało opłacone kwotą 149,50 zł, ale przesyłka kurierska wciąż czeka na odbiór w punkcie w Krakowie.",
  },
  {
    id: "tech-release",
    title: "Engineering Release Note",
    sub: "Inflected compounds · WASM",
    text:
      "Nowa aktualizacja zmniejsza opóźnienia sieciowe o 37,5% oraz przenosi wnioskowanie neuronowe całkowicie do wątku roboczego Web Worker.",
  },
  {
    id: "literary-prodrop",
    title: "Pro-Drop Literary Prose",
    sub: "Implied subject · aspect",
    text:
      "Wyszliśmy wcześnie rano, zanim mgła opadła nad Wisłą. Mieliśmy nadzieję, że zdążymy na pierwszy pociąg do Gdańska.",
  },
];

export const BASICS_PRESETS = [
  {
    id: "prodrop-aspect",
    title: "Pro-Drop & Verbal Aspect",
    sub: "Missing pronoun + perfective",
    text:
      "Przeczytaliśmy cały raport wczoraj wieczorem i natychmiast wysłaliśmy poprawioną wersję do zespołu w Warszawie.",
  },
  {
    id: "diacritic-heavy",
    title: "All 9 Polish Diacritics",
    sub: "ą ć ę ł ń ó ś ź ż",
    text: "Pójdźże, kiń tę chmurność w głąb flaszy i zażółć gęślą jaźń nad rzeką.",
  },
  {
    id: "case-inversion",
    title: "O-V-S Case Reordering",
    sub: "Accusative-first word order",
    text: "Tę trudną decyzję podjął zarząd po długiej debacie nad budżetem na przyszły rok.",
  },
  {
    id: "abbreviations",
    title: "Abbreviations & Ordinals",
    sub: "prof., m.in., 29., PLN",
    text: "Prof. dr hab. Nowak omówił m.in. projekt z 29. listopada o wartości 2500 zł brutto.",
  },
];

export const DIACRITIC_ABLATION_PAIRS = [
  {
    id: "sad-vs-sad",
    title: "sąd (court) vs sad (orchard)",
    sub: "ą → a minimal pair",
    note:
      "Polish 'sąd' (court/judgment) and 'sad' (orchard) differ solely by the nasal ogonek on 'ą'. Stripping diacritics collapses both to 'sad'.",
    text: "Sąd najwyższy wydał wczoraj ważny wyrok w sprawie nieruchomości.",
  },
  {
    id: "laska-vs-laska",
    title: "łaska (grace) vs laska (cane)",
    sub: "ł → l minimal pair",
    note:
      "Stroked 'ł' distinguishes 'łaska' (mercy/grace) and 'Łódź' from ASCII 'laska' (walking stick/girl) and 'Lodz'.",
    text: "Pociąg z Łodzi przyjechał na czas, a łaska króla uratowała więźnia.",
  },
  {
    id: "kat-vs-kat",
    title: "kąt (corner) vs kat (executioner)",
    sub: "ą → a · pójdę → pojde",
    note:
      "Stripping 'ą', 'ó', 'ę' merges 'kąt' (corner/angle) into 'kat' (executioner) and fragments SentencePiece tokens.",
    text: "Pójdę w spokojny kąt biblioteki, żeby dokończyć książkę.",
  },
  {
    id: "pangram",
    title: "Zażółć gęślą jaźń (All 9)",
    sub: "Full diacritic stress",
    note:
      "Classic Polish pangram containing all 9 Polish diacritics (ą ć ę ł ń ó ś ź ż); ASCII stripping forces phonetic guessing.",
    text: "Zażółć gęślą jaźń, zanim słońce zajdzie za wzgórze.",
  },
];

export const POLISH_WORD_PROBES = [
  { word: "Chrząszcz", kind: "cluster", morphology: "Beetle (ch-rz-ą-sz-cz cluster)" },
  { word: "Szczebrzeszynie", kind: "locative", morphology: "Locative case of Szczebrzeszyn" },
  { word: "Zażółć", kind: "diacritics", morphology: "Imperative with ż + ó + ł + ć" },
  { word: "rzeczywistość", kind: "abstract", morphology: "Reality (-ość nominal suffix)" },
  { word: "współodpowiedzialność", kind: "compound", morphology: "Co-responsibility (21 chars)" },
  { word: "najprawdopodobniej", kind: "superlative", morphology: "Most probably (18 chars)" },
  { word: "przeprowadzkowy", kind: "derived", morphology: "Moving/relocation adj. (-owy)" },
  { word: "spółdzielczość", kind: "diacritics", morphology: "Cooperative movement (ó + ł + ć)" },
  { word: "Łódź", kind: "proper", morphology: "City of Łódź (capitalized)" },
  { word: "łódź", kind: "common", morphology: "Boat / vessel (lowercase)" },
];

export const PRACTICAL_SRT_SAMPLE = `1
00:00:01,000 --> 00:00:04,200
Witamy w przeglądarkowym tłumaczu OPUS-MT.

2
00:00:04,500 --> 00:00:08,100
Wszystkie napisy są tłumaczone lokalnie na Twoim urządzeniu.

3
00:00:08,400 --> 00:00:12,000
Żadne dane nie opuszczają przeglądarki ani sieci firmowej.

4
00:00:12,300 --> 00:00:15,800
Wątek roboczy Web Worker utrzymuje płynny interfejs.

5
00:00:16,100 --> 00:00:19,500
Eksport zachowuje dokładne znaczniki czasu SubRip.
`;

export const PRACTICAL_CSV_SAMPLE = `id,screen,pl_string,max_chars
btn_save,settings,Zapisz zmiany lokalnie,28
msg_offline,banner,Tryb offline gotowy — model zapisany w pamięci podręcznej.,64
err_timeout,toast,Przekroczono limit czasu połączenia sieciowego.,52
lbl_privacy,onboarding,Twoje dokumenty pozostają w 100% prywatne.,48
cta_export,toolbar,Eksportuj raport CSV i napisy SRT,38
`;

export const PRACTICAL_JSON_SAMPLE = `{
  "app": {
    "title": "Lokalny Asystent Dokumentów",
    "statusReady": "Model gotowy do pracy w trybie offline.",
    "privacyNotice": "Przetwarzanie odbywa się wyłącznie w Twojej przeglądarce.",
    "errors": {
      "emptyFile": "Wybrany plik jest pusty."
    },
    "actions": {
      "exportCsv": "Pobierz bezpieczny plik CSV"
    }
  }
}`;

export const PRACTICAL_TXT_SAMPLE =
  `Nasze wsparcie techniczne obsługuje zgłoszenia z Warszawy, Krakowa i Gdańska w trybie całkowicie lokalnym.

Zespół inżynierów wdrożył nową wersję aplikacji, która skraca czas odpowiedzi o 40% i chroni prywatność użytkowników.

Przed eksportem sprawdź słownik terminów firmowych oraz spójność kwot w złotych.
`;

export const PRACTICAL_GLOSSARY_SAMPLE = `przeglądarka => browser
urządzeniu => device
napisy => subtitles
prywatność => privacy
wątek roboczy => Web Worker
`;

export const WILD_STRESS_PROBES = [
  {
    id: "idiom-circus",
    title: "Polish Idioms vs Literal Gloss",
    category: "Idioms",
    metricLabel: "Figurative transfer",
    note:
      "Idioms like 'bułka z masłem' (piece of cake) and 'nie mój cyrk, nie moje małpy' test whether MarianMT translates figuratively or word-for-word.",
    labelA: "Idiomatic Polish",
    inputA: "Ten egzamin to była bułka z masłem, ale ten spór to nie mój cyrk i nie moje małpy.",
    labelB: "Literal paraphrase",
    inputB: "Ten egzamin był bardzo łatwy, a ten problem w ogóle mnie nie dotyczy.",
  },
  {
    id: "seven-cases",
    title: "7 Grammatical Cases (Przypadki)",
    category: "Case inflection",
    metricLabel: "Role assignment",
    note:
      "Polish marks subject vs object with case endings rather than strict SVO order. Swapping endings flips who helped whom even when word order stays fixed.",
    labelA: "Nominative Marek → Accusative Annę",
    inputA: "Marek zaprosił Annę na konferencję w Krakowie.",
    labelB: "Accusative Marka ← Nominative Anna",
    inputB: "Marka zaprosiła Anna na konferencję w Krakowie.",
  },
  {
    id: "code-switching",
    title: "PL + EN Tech Code-Switching",
    category: "Code-switching",
    metricLabel: "Anglicism inflection",
    note:
      "Polish developer Slack routinely inflects English loanwords with Polish prefixes and case endings ('zdeployowałem', 'na stagingu', 'wywalił się').",
    labelA: "Developer Slack (PL+EN)",
    inputA:
      "Zdeployowałem hotfixa na stagingu, ale pipeline CI wywalił się na testach integracyjnych.",
    labelB: "Standard Polish prose",
    inputB:
      "Wdrożyłem pilną poprawkę na serwerze testowym, lecz testy automatyczne zakończyły się błędem.",
  },
  {
    id: "truncation-512",
    title: "512-Token Truncation Boundary",
    category: "Context limit",
    metricLabel: "max_length = 512",
    note:
      "MarianMT has static sinusoidal positional embeddings capped at 512 tokens. Inputs exceeding 512 SentencePiece tokens are truncated cleanly by the encoder.",
    labelA: "Short baseline (<50 tok)",
    inputA: "Krótki raport z Warszawy potwierdza stabilną pracę systemu po aktualizacji.",
    labelB: "Long Polish document (>512 tok)",
    inputB: Array.from(
      { length: 24 },
      (_, idx) =>
        `Ustęp ${
          idx + 1
        }: Szczegółowy przegląd lokalnych procedur przetwarzania danych w przedsiębiorstwach przemysłowych w Łodzi, Szczecinie i Wrocławiu wykazał pełną zgodność z wymogami bezpieczeństwa oraz zachowanie poufności dokumentacji technicznej.`,
    ).join(" "),
  },
  {
    id: "lodz-capitalization",
    title: "Proper Noun vs Common Noun (Łódź / łódź)",
    category: "Orthography",
    metricLabel: "Case sensitivity",
    note:
      "SentencePiece distinguishes capitalized 'Łódź' (major Polish city) from lowercase 'łódź' (boat) — plus locative 'w Łodzi' vs 'w łodzi'.",
    labelA: "City of Łódź (w Łodzi)",
    inputA: "Spotkanie projektowe odbędzie się jutro w centrum Łodzi obok dworca kolejowego.",
    labelB: "Wooden boat (w łodzi)",
    inputB: "Wiosła i kamizelki ratunkowe znajdują się w starej drewnianej łodzi przy pomoście.",
  },
  {
    id: "pln-currency-parity",
    title: "PLN Comma-Decimal & zł Parity",
    category: "Numeric parity",
    metricLabel: "149,50 zł preservation",
    note:
      "Checks whether Polish comma decimals (1 249,50 zł / 37,5%) survive as 1249.50 / 37.5% without currency drift to USD ($).",
    labelA: "Polish PLN & comma decimal",
    inputA: "Faktura nr 904 opiewa na 149,50 zł brutto z rabatem 12,5% dla klienta z Poznania.",
    labelB: "English-style period & PLN",
    inputB: "Faktura nr 904 opiewa na 149.50 PLN brutto z rabatem 12.5% dla klienta z Poznania.",
  },
];

export const FALSE_FRIENDS = [
  {
    id: "sympatyczny",
    term: "sympatyczny",
    trap: "sympathetic",
    meaning: "nice / likeable / friendly",
    sentence: "Nasz nowy kierownik jest bardzo sympatyczny i chętnie pomaga zespołowi.",
    trapRe: "\\bsympathetic\\b",
    correctRe: "\\b(?:nice|likeable|likable|friendly|pleasant|kind|congenial|amiable)\\b",
  },
  {
    id: "aktualny",
    term: "aktualny",
    trap: "actual",
    meaning: "current / up-to-date",
    sentence: "Proszę sprawdzić aktualny cennik usług na naszej stronie internetowej.",
    trapRe: "\\bactual\\b",
    correctRe: "\\b(?:current|up-to-date|up to date|present|latest|valid)\\b",
  },
  {
    id: "ewentualnie",
    term: "ewentualnie",
    trap: "eventually",
    meaning: "possibly / alternatively / or",
    sentence: "Spotkamy się w piątek o dziesiątej, ewentualnie w poniedziałek rano.",
    trapRe: "\\beventually\\b",
    correctRe: "\\b(?:possibly|alternatively|perhaps|maybe|or|if necessary|potentially)\\b",
  },
  {
    id: "fabryka",
    term: "fabryka",
    trap: "fabric",
    meaning: "factory / plant",
    sentence: "Nowa fabryka samochodów elektrycznych powstanie pod Wrocławiem.",
    trapRe: "\\bfabric\\b",
    correctRe: "\\b(?:factory|plant|mill|works)\\b",
  },
  {
    id: "pensja",
    term: "pensja",
    trap: "pension",
    meaning: "salary / pay / wages",
    sentence: "Po awansie jego miesięczna pensja wzrosła o dwadzieścia procent.",
    trapRe: "\\bpension\\b",
    correctRe: "\\b(?:salary|pay|wage|wages|paycheck|income)\\b",
  },
  {
    id: "hazard",
    term: "hazard",
    trap: "hazard (danger)",
    meaning: "gambling",
    sentence: "Uzależnienie od hazardu online stanowi poważny problem społeczny.",
    trapRe: "\\bhazard\\b",
    correctRe: "\\b(?:gambling|betting|gaming)\\b",
  },
  {
    id: "dywan",
    term: "dywan",
    trap: "divan",
    meaning: "carpet / rug",
    sentence: "Na podłodze w salonie leży gruby wełniany dywan w geometryczne wzory.",
    trapRe: "\\bdivan\\b",
    correctRe: "\\b(?:carpet|rug|mat)\\b",
  },
  {
    id: "pln-trap",
    term: "149,50 zł",
    trap: "$ / USD",
    meaning: "PLN / zloty (149.50)",
    sentence: "Koszt naprawy urządzenia wynosi dokładnie 149,50 zł wraz z podatkiem VAT.",
    trapRe: "\\$|\\bUSD\\b|\\bdollars?\\b",
    correctRe: "(?:149[.,]50|PLN|zloty|zlotys|zł)",
  },
];

export const MULTI_MODEL_PRESETS = [
  {
    id: "billing-defect-neg",
    title: "Angry Billing Defect (zł)",
    sub: "Negative escalation · 149,50 zł",
    text:
      "To jest niedopuszczalne! Pobrano mi podwójną opłatę 149,50 zł za zepsuty produkt, a obsługa klienta nie odpowiada od tygodnia.",
    expectedSentiment: "NEGATIVE",
  },
  {
    id: "delight-praise-pos",
    title: "Customer Praise (Fast Delivery)",
    sub: "Positive feedback · Kraków",
    text:
      "Świetna jakość wykonania i błyskawiczna dostawa do Krakowa. Wszystko działa bez zarzutu, serdecznie polecam!",
    expectedSentiment: "POSITIVE",
  },
  {
    id: "outage-urgent-neg",
    title: "Service Outage Report",
    sub: "Negative incident · login broken",
    text:
      "Aplikacja zawiesza się przy każdym logowaniu od wczorajszej aktualizacji i straciliśmy wszystkie zapisane formularze.",
    expectedSentiment: "NEGATIVE",
  },
  {
    id: "support-resolved-pos",
    title: "Resolved Support Ticket",
    sub: "Positive resolution · helpful",
    text:
      "Bardzo dziękuję za szybką pomoc techniczną i wyrozumiałość — problem z fakturą został rozwiązany w pięć minut.",
    expectedSentiment: "POSITIVE",
  },
  {
    id: "damaged-parcel-neg",
    title: "Damaged Parcel Refund",
    sub: "Negative claim · 329,00 zł",
    text:
      "Paczka dotarła całkowicie zniszczona i brakuje ładowarki. Żądam natychmiastowego zwrotu 329,00 zł na konto.",
    expectedSentiment: "NEGATIVE",
  },
];
