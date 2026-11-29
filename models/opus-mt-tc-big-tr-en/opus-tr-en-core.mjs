// Pure, Node-testable domain core for OPUS-MT TR→EN
// (Helsinki-NLP/opus-mt-tc-big-tr-en → onnx-community/opus-mt-tc-big-tr-en).
// Zero DOM or browser globals: runs identically in the Web Worker, browser pages, and Node unit tests.

export const SLUG = "opus-mt-tc-big-tr-en";
export const UPSTREAM_MODEL = "Helsinki-NLP/opus-mt-tc-big-tr-en";
export const ONNX_REPO = "onnx-community/opus-mt-tc-big-tr-en";
export const TASK = "translation";
export const DTYPE = "q8";
export const DEVICE = "wasm";
export const RUNTIME = "transformers.js";
export const LICENSE_NAME = "CC-BY-4.0";
export const LICENSE_URL = "https://creativecommons.org/licenses/by/4.0/";

// Verified live via https://huggingface.co/api/models/onnx-community/opus-mt-tc-big-tr-en?blobs=true
// (Note: Xenova/opus-mt-tc-big-tr-en emits repeated token ID 12213 "Bethlehem"/"connect" across q8/int8/uint8/q4/fp32;
// onnx-community/opus-mt-tc-big-tr-en produces accurate translations once tokenizer.json pieces are remapped via vocab.json.)
export const ENCODER_BYTES = 135_730_164; // onnx/encoder_model_quantized.onnx
export const DECODER_BYTES = 395_716_769; // onnx/decoder_model_merged_quantized.onnx
export const MODEL_TOTAL_BYTES = ENCODER_BYTES + DECODER_BYTES; // 531,446,933 B (531.45 MB q8 ONNX)
export const MODEL_SIZE_MB = 531.45;
export const TOKENIZER_BYTES = 5_606_923; // tokenizer.json
export const VOCAB_BYTES = 1_501_287; // vocab.json (required to remap tokenizer.json source.spm IDs to Marian vocab IDs)
export const CONFIG_BYTES = 1_120 + 296 + 855; // config.json + generation_config.json + tokenizer_config.json
export const SPECIAL_TOKENS_MAP_BYTES = 74; // special_tokens_map.json
export const FIRST_VISIT_BYTES = MODEL_TOTAL_BYTES + TOKENIZER_BYTES + VOCAB_BYTES + CONFIG_BYTES; // 538,557,414 B
export const FIRST_VISIT_MB = 538.56;

// Verified live via https://huggingface.co/onnx-community/opus-mt-tc-big-tr-en/resolve/main/config.json
export const MODEL_VOCAB_SIZE = 57_060;
export const MODEL_MAX_LENGTH = 512;
export const MAX_POSITION_EMBEDDINGS = 1024;
export const ENCODER_LAYERS = 6;
export const DECODER_LAYERS = 6;
export const D_MODEL = 1024;
export const ATTENTION_HEADS = 16;
export const FFN_DIM = 4096;
export const PAD_TOKEN_ID = 57_059;
export const DECODER_START_TOKEN_ID = 57_059;
export const EOS_TOKEN_ID = 43_741;
export const BOS_TOKEN_ID = 0;
export const DEFAULT_CONFIG_BEAMS = 4;

// Upstream Helsinki-NLP/opus-mt-tc-big-tr-en evaluation benchmarks
export const BENCHMARKS = {
  flores101Bleu: 37.6,
  newsdev2016Bleu: 32.1,
  tatoebaBleu: 57.6,
  newstest2016Bleu: 29.3,
  newstest2017Bleu: 29.7,
  newstest2018Bleu: 30.7,
};

// Stage 2: Multilingual-E5-Small Cross-Lingual Semantic Fidelity & Distractor Check
// Reuses ../multilingual-e5-small/worker.js
// Verified live via https://huggingface.co/api/models/Xenova/multilingual-e5-small?blobs=true
export const STAGE2_UPSTREAM_MODEL = "Xenova/multilingual-e5-small";
export const STAGE2_ONNX_REPO = "Xenova/multilingual-e5-small";
export const STAGE2_DTYPE = "q8";
export const STAGE2_ONNX_BYTES = 118_308_185; // onnx/model_quantized.onnx
export const STAGE2_TOKENIZER_BYTES = 17_082_730; // tokenizer.json
export const STAGE2_SIZE_MB = 118.31;
export const STAGE2_FIRST_VISIT_MB = 135.39;
export const STAGE2_DIMS = 384;
export const STAGE2_LICENSE = "MIT";
export const COMBINED_MULTI_ONNX_MB = 649.76; // 531.45 + 118.31 MB q8 ONNX
export const COMBINED_MULTI_FIRST_VISIT_MB = 673.95; // 538.56 + 135.39 MB first visit

export const DEFAULT_NUM_BEAMS = 1;
export const MIN_NUM_BEAMS = 1;
export const MAX_NUM_BEAMS = 4;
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
    step: "1. SentencePiece + Vocab Remap",
    detail:
      "Shared 57,060-piece vocabulary segments Turkish diacritics (ç ğ ı İ ö ş ü) and agglutinative suffixes, then remaps tokenizer.json Unigram indices to Marian vocab.json IDs.",
  },
  {
    step: "2. 6-Layer Big Encoder",
    detail:
      "encoder_model_quantized.onnx (135.73 MB q8): Transformer-Big d_model=1024, 16 heads, ReLU FFN=4096, static sinusoidal positions up to 512 tokens.",
  },
  {
    step: "3. 6-Layer Big Decoder",
    detail:
      "decoder_model_merged_quantized.onnx (395.72 MB q8): KV-cached cross-attention reorders Turkish SOV verb-final clauses and unpacks stacked suffixes into English.",
  },
  {
    step: "4. Beam & Length Penalty",
    detail:
      "num_beams=1 for fast greedy streaming, or 2–4 (config default 4) with length_penalty (0.5–2.0) to balance concise vs expanded English syntax.",
  },
];

// ── Turkish Sentence Splitter ────────────────────────────────────────────────

const TR_ABBREVIATIONS = new Set([
  "dr",
  "prof",
  "doç",
  "yrd",
  "uzm",
  "av",
  "müh",
  "mim",
  "sn",
  "say",
  "alb",
  "ynb",
  "bşk",
  "gn",
  "gen",
  "vb",
  "vs",
  "vd",
  "bkz",
  "çev",
  "yay",
  "haz",
  "s",
  "ss",
  "c",
  "no",
  "tel",
  "faks",
  "mah",
  "cad",
  "sok",
  "bulv",
  "apt",
  "kat",
  "st",
  "ltd",
  "a.ş",
  "şti",
  "t.c",
  "abd",
  "ab",
  "yy",
  "m.ö",
  "m.s",
  "örn",
  "yak",
  "oc",
  "şub",
  "mar",
  "nis",
  "may",
  "haz",
  "tem",
  "ağu",
  "eyl",
  "ek",
  "kas",
  "ara",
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
 * Split Turkish prose into MarianMT-safe sentences while preserving Turkish abbreviations
 * (Dr., Prof., Av., vb., vd., bkz., T.C., A.Ş.), ordinal dots (1., 2.), and quotes.
 */
export function splitTurkishSentences(text, { maxChars = 260 } = {}) {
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
        const lowerWord = lastWord.toLocaleLowerCase("tr-TR");
        const after = para.slice(end).trimStart();
        const isListEnd = (lowerWord === "vb" || lowerWord === "vs") &&
          /^[\p{Lu}"'«“]/u.test(after);
        if ((TR_ABBREVIATIONS.has(lowerWord) || /^\p{Lu}$/u.test(lastWord)) && !isListEnd) {
          continue;
        }
        // Turkish ordinal numerals ("1. madde", "20. yüzyıl") stay attached to the following lowercase word.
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

// ── Turkish Morphology, Agglutinative Suffixes, Diacritics & Register ────────

const TR_DIACRITIC_RE = /[çğıİöşüÇĞÖŞÜ]/g;
const TR_POSSESSIVE_PLURAL_RE =
  /\b[\p{L}]{2,}(?:lerimiz|larımız|leriniz|larınız|lerimizde|larımızda|lerimizden|larımızdan|lerimizi|larımızı|lerimize|larımıza|lerim|larım|imiz|ımız|umuz|ümüz)\b/giu;
const TR_CASE_SUFFIX_RE =
  /\b[\p{L}]{2,}(?:lerde|larda|lerden|lardan|deki|daki|teki|taki|de|da|te|ta|den|dan|ten|tan|yle|yla)\b/giu;
const TR_MODAL_ABILITY_RE =
  /\b[\p{L}]{2,}(?:ebil|abil|ebilir|abilir|ebilecek|abilecek|emedi|amadı|emiyor|amıyor|meli|malı|iyor|ıyor|uyor|üyor)(?:[\p{L}'’]*)\b/giu;
const TR_SIZ_FORMAL_RE =
  /\b(?:Siz|Sizin|Size|Sizi|Sizden|Lütfen|Sayın|[\p{L}]+(?:ınız|iniz|unuz|ünüz|yınız|yiniz|yunuz|yünüz))\b/gu;
const TR_SEN_INFORMAL_RE = /\b(?:sen|senin|sana|seni|senden|selam|merhaba|lütfen söyle|bak)\b/giu;
const TR_WORD_RE = /[\p{L}][\p{L}'’\-]*/gu;

/**
 * Analyze Turkish source orthography & agglutination:
 * special Turkish diacritics (ç ğ ı İ ö ş ü), stacked possessive+plural+case chains,
 * locative/ablative case suffixes (-dA/-dAn), modal/ability suffixes (-Abil), and Siz/sen register.
 */
export function analyzeTurkishMorphology(text) {
  const src = String(text ?? "");
  const diacritics = src.match(TR_DIACRITIC_RE) || [];
  const possessivePlurals = src.match(TR_POSSESSIVE_PLURAL_RE) || [];
  const caseChains = src.match(TR_CASE_SUFFIX_RE) || [];
  const modalChains = src.match(TR_MODAL_ABILITY_RE) || [];
  const words = src.match(TR_WORD_RE) || [];

  const sizMatches = src.match(TR_SIZ_FORMAL_RE) || [];
  const senMatches = src.match(TR_SEN_INFORMAL_RE) || [];

  let registerLabel = "neutral";
  if (sizMatches.length > 0 && senMatches.length === 0) registerLabel = "Siz (formal)";
  else if (senMatches.length > 0 && sizMatches.length === 0) registerLabel = "sen (informal)";
  else if (sizMatches.length > 0 && senMatches.length > 0) registerLabel = "mixed Siz/sen";

  const suffixWords = [
    ...new Set([
      ...possessivePlurals.map((w) => w.toLocaleLowerCase("tr-TR")),
      ...caseChains.map((w) => w.toLocaleLowerCase("tr-TR")),
      ...modalChains.map((w) => w.toLocaleLowerCase("tr-TR")),
    ]),
  ];

  const parts = [];
  if (suffixWords.length > 0) {
    parts.push(`${suffixWords.length} agglutinated word${suffixWords.length === 1 ? "" : "s"}`);
  }
  if (diacritics.length > 0) {
    parts.push(`${diacritics.length} TR diacritic${diacritics.length === 1 ? "" : "s"}`);
  } else if (words.length > 0) {
    parts.push("ASCII-only (0 TR diacritics)");
  }

  return {
    diacriticCount: diacritics.length,
    possessivePluralCount: possessivePlurals.length,
    caseSuffixCount: caseChains.length,
    modalSuffixCount: modalChains.length,
    suffixWordCount: suffixWords.length,
    suffixWords,
    wordCount: words.length,
    sizCount: sizMatches.length,
    senCount: senMatches.length,
    registerLabel,
    summaryNote: parts.length > 0 ? parts.join(" · ") : "Standard Turkish orthography",
  };
}

/**
 * ASCII-fold Turkish diacritics (ç→c, ğ→g, ı→i, İ→I, ö→o, ş→s, ü→u) for interactive
 * diacritic-sensitivity comparison.
 */
export function foldTurkishDiacritics(text) {
  return String(text ?? "")
    .replace(/ç/g, "c")
    .replace(/Ç/g, "C")
    .replace(/ğ/g, "g")
    .replace(/Ğ/g, "G")
    .replace(/ı/g, "i")
    .replace(/İ/g, "I")
    .replace(/ö/g, "o")
    .replace(/Ö/g, "O")
    .replace(/ş/g, "s")
    .replace(/Ş/g, "S")
    .replace(/ü/g, "u")
    .replace(/Ü/g, "U");
}

// ── Glossary Parsing & Hit Coverage Diagnostics ──────────────────────────────

/**
 * Parse glossary lines of the form `turkish => english`, `turkish -> english`, `turkish = english`,
 * `turkish\tenglish`, or `turkish,english`.
 */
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
    const key = parts[0].toLocaleLowerCase("tr-TR");
    if (seen.has(key)) continue;
    seen.add(key);
    entries.push({ sourceTerm: parts[0], targetTerm: parts[1] });
  }
  return entries;
}

function escapeRegExp(str) {
  return String(str).replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

function containsTerm(haystack, term, { allowPrefix = false } = {}) {
  const t = String(term ?? "").trim();
  if (!t) return false;
  const suffixBound = allowPrefix ? "" : "(?![\\p{L}\\p{N}])";
  const re = new RegExp(`(?<![\\p{L}\\p{N}])${escapeRegExp(t)}${suffixBound}`, "iu");
  return re.test(String(haystack ?? ""));
}

/**
 * Evaluate how many glossary Turkish terms appear (including agglutinated suffix inflections on the
 * source stem) and whether their expected English target terms appear in the live English output.
 */
export function evaluateGlossaryHits(sourceText, englishText, glossaryEntries = []) {
  const list = Array.isArray(glossaryEntries) ? glossaryEntries : [];
  const applicable = [];
  const matched = [];
  const missed = [];

  for (const entry of list) {
    if (!entry?.sourceTerm || !entry?.targetTerm) continue;
    if (!containsTerm(sourceText, entry.sourceTerm, { allowPrefix: true })) continue;
    const hit = containsTerm(englishText, entry.targetTerm, { allowPrefix: true });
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

/**
 * Compute live source/target translation diagnostics including char delta %, SentencePiece fertility,
 * tok/s, and Turkish source agglutination / diacritic analytics.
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
  const turkish = analyzeTurkishMorphology(src);

  return {
    srcWords,
    tgtWords,
    srcChars,
    tgtChars,
    charExpansionPct,
    fertility,
    tokensPerSec,
    turkish,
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

// ── Deterministic Word-Level LCS Diff, Numeric Parity & BLEU / chrF ──────────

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

function normalizeWords(text) {
  return String(text ?? "")
    .toLowerCase()
    .replace(/[^\p{L}\p{N}'’-]+/gu, " ")
    .trim()
    .split(/\s+/)
    .filter(Boolean);
}

function normalizeNumToken(tok) {
  const s = String(tok ?? "").trim();
  // Normalize Turkish 1.250,50 or 37,50 into canonical comparable value (1250.50 / 37.50)
  if (/^\d{1,3}(?:\.\d{3})+,\d+$/.test(s)) {
    return s.replace(/\./g, "").replace(",", ".");
  }
  if (/^\d{1,3}(?:,\d{3})+\.\d+$/.test(s)) {
    return s.replace(/,/g, "");
  }
  if (/^\d{1,3}(?:\.\d{3})+$/.test(s) && s.includes(".")) {
    return s.replace(/\./g, "");
  }
  if (/^\d{1,3}(?:,\d{3})+$/.test(s) && s.includes(",")) {
    return s.replace(/,/g, "");
  }
  return s.replace(/,/g, ".");
}

/**
 * Compute numeric & currency parity between Turkish source (`%37,5`, `₺1.250,50`, `29.11.2026`)
 * and English translation (`37.5%`, `1,250.50`, `29.11.2026`), normalizing comma-decimal and
 * grouping separators.
 */
export function computeNumericParity(sourceTr, targetEn) {
  const numsOrig = (String(sourceTr ?? "").match(/\d+(?:[.,]\d+)*/g) || []).map(normalizeNumToken);
  const numsTgt = (String(targetEn ?? "").match(/\d+(?:[.,]\d+)*/g) || []).map(normalizeNumToken);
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
  return { expectedCount: total, matchedCount: matched, preservedPct };
}

/**
 * Compute smoothed sentence-level BLEU-4 (0-100), chrF (0-100), and word overlap % between two strings.
 */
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

/**
 * Score a live English translation of a Turkish idiom or diacritic-sensitive sentence against its
 * literal-calque trap vs figurative/accurate English meaning (pure regex over real model output).
 */
export function evaluateIdiomOrTrap(translation, item) {
  const out = String(translation ?? "");
  const trapHit = item?.trapRe ? new RegExp(item.trapRe, "i").test(out) : false;
  const correctHit = item?.correctRe ? new RegExp(item.correctRe, "i").test(out) : false;
  let verdict = "unclear";
  if (correctHit && !trapHit) verdict = "idiomatic";
  else if (trapHit && !correctHit) verdict = "literal-trap";
  else if (trapHit && correctHit) verdict = "mixed";
  return { trapHit, correctHit, verdict };
}

/**
 * Score Stage 2 Multilingual-E5 cross-lingual semantic fidelity:
 * compares cosine(TR source, Stage 1 EN translation) against cosine(TR source, English distractors).
 */
export function evaluateSemanticFidelity(simsMatrix, candidateLabels = []) {
  if (!Array.isArray(simsMatrix) || simsMatrix.length < 2) {
    return {
      translationSim: 0,
      bestDistractorSim: 0,
      bestDistractorLabel: "",
      margin: 0,
      ranked: [],
      passed: false,
    };
  }
  const queryRow = Array.isArray(simsMatrix[0]) ? simsMatrix[0] : [];
  const translationSim = Number.isFinite(Number(queryRow[1])) ? Number(queryRow[1]) : 0;
  const ranked = [];
  for (let i = 1; i < queryRow.length; i++) {
    const score = Number.isFinite(Number(queryRow[i])) ? Number(queryRow[i]) : 0;
    ranked.push({
      index: i,
      kind: i === 1 ? "translation" : "distractor",
      label: String(
        candidateLabels[i - 1] ?? (i === 1 ? "Stage 1 EN translation" : `Distractor ${i - 1}`),
      ),
      similarity: score,
    });
  }
  ranked.sort((a, b) => b.similarity - a.similarity);
  const distractors = ranked.filter((r) => r.kind === "distractor");
  const bestDistractor = distractors[0] || { similarity: 0, label: "" };
  const margin = Math.round((translationSim - bestDistractor.similarity) * 10000) / 10000;
  return {
    translationSim,
    bestDistractorSim: bestDistractor.similarity,
    bestDistractorLabel: bestDistractor.label,
    margin,
    ranked,
    passed: translationSim > bestDistractor.similarity && translationSim >= 0.72,
  };
}

// ── Lossless Sanitized .SRT Parser & Formatter ───────────────────────────────

const SRT_TIME_RE = /^(\d{2}:\d{2}:\d{2}[,.]\d{3})\s*-->\s*(\d{2}:\d{2}:\d{2}[,.]\d{3})(.*)$/;

/**
 * Sanitize cue body text for lossless SubRip (.srt) output:
 *   - Neutralizes any `/-{2,}>/g` arrow sequences (`-->`, `--->`) to `→`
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

// ── Plain Document & JSON Localization Parsers ────────────────────────────────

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
    const segs = splitTurkishSentences(normalized, { maxChars: 240 });
    segs.forEach((s, idx) => {
      items.push({ index: String(idx + 1), metaSummary: `Sentence ${idx + 1}`, sourceText: s });
    });
  }

  if (items.length === 0) throw new Error("No Turkish text lines found to translate.");
  return items;
}

function flattenJsonLocaleObject(obj, prefix = "", out = []) {
  for (const [k, v] of Object.entries(obj)) {
    const key = prefix ? `${prefix}.${k}` : k;
    if (typeof v === "string") {
      if (v.trim()) out.push({ key, sourceText: v.trim() });
    } else if (v && typeof v === "object" && !Array.isArray(v)) {
      flattenJsonLocaleObject(v, key, out);
    }
  }
  return out;
}

/**
 * Parse localization JSON: supports flat/nested `{ "nav": { "save": "Kaydet" } }`,
 * `{ "locales": { "tr": { ... } } }`, or an array of `{ key/id, tr/source/text }` objects or strings.
 */
export function parseJsonBatch(rawText) {
  const text = String(rawText ?? "").replace(/^\uFEFF/, "").trim();
  if (!text) throw new Error("JSON input is empty.");
  let parsed;
  try {
    parsed = JSON.parse(text);
  } catch (err) {
    throw new Error(`Invalid JSON syntax: ${err?.message || err}`);
  }

  const rows = [];
  if (Array.isArray(parsed)) {
    parsed.forEach((entry, idx) => {
      if (typeof entry === "string") {
        if (entry.trim()) rows.push({ key: `item_${idx + 1}`, sourceText: entry.trim() });
      } else if (entry && typeof entry === "object") {
        const key = String(entry.key ?? entry.id ?? `item_${idx + 1}`);
        const val = entry.tr ?? entry.tr_string ?? entry.turkish ?? entry.source ?? entry.text ??
          entry.message ?? "";
        if (String(val).trim()) rows.push({ key, sourceText: String(val).trim() });
      }
    });
  } else if (parsed && typeof parsed === "object") {
    const root = parsed.locales?.tr && typeof parsed.locales.tr === "object"
      ? parsed.locales.tr
      : parsed;
    flattenJsonLocaleObject(root, "", rows);
  }

  if (rows.length === 0) {
    throw new Error("JSON contains no non-empty Turkish string values to translate.");
  }

  return rows.map((r, idx) => ({
    index: String(idx + 1),
    row: { key: r.key },
    metaSummary: r.key,
    sourceText: r.sourceText,
  }));
}

// ── Ragged-Safe RFC 4180 CSV/TSV Parser & OWASP Formula-Safe Exporters ───────

function scoreTurkishColumn(header, values) {
  let score = 0;
  const h = String(header || "").trim().toLowerCase();
  if (
    /^(?:tr|tur|turkish|turkce|türkçe|tr_string|tr_text|source_tr|metin|cumle|cümle|mesaj|copy|message|title|description|body|text|label)$/
      .test(h)
  ) {
    score += 120;
  } else if (
    /turkish|turkce|türkçe|tr_|_tr|metin|cumle|cümle|copy|text|label|desc|msg|prompt/.test(h)
  ) {
    score += 70;
  }
  if (
    /^(?:id|key|sku|code|screen|max_chars|limit|price|url|status|date|priority|oncelik)$/.test(h)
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
    if (/[çğıİöşü]/i.test(v)) wordBonus += 15;
    if (/^(?:\d+(?:[.,]\d+)?|[A-Z0-9_.-]+)$/.test(v)) numericOrCodeCount += 1;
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
    const s = scoreTurkishColumn(h, rows.map((r) => r[h]));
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
 * Format translated SRT, CSV, JSON, or TXT batch items into formula-safe RFC 4180 CSV.
 * Always emits explicit headers even when items.length === 0.
 */
export function formatBatchCsv(mode, items = [], headers = []) {
  const list = Array.isArray(items) ? items : [];
  if (mode === "srt") {
    const cols = [
      "file",
      "cue_index",
      "timing",
      "tr_source",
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
      "segment_label",
      "tr_source",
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

  const safeHeaders = Array.isArray(headers) && headers.length > 0 ? headers : ["tr_string"];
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
 * Strip illegal XML 1.0 control characters and escape XML entities for safe TMX 1.4 export.
 */
export function escapeXml(value) {
  return String(value ?? "")
    .replace(/[\u0000-\u0008\u000B\u000C\u000E-\u001F\u007F]/g, "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&apos;");
}

/**
 * Format translated batch items as standards-compliant TMX 1.4 (Translation Memory eXchange).
 */
export function formatBatchTmx(
  items = [],
  { creationTool = "web-ai-showcase/opus-mt-tc-big-tr-en" } = {},
) {
  const list = Array.isArray(items) ? items : [];
  const header = [
    `<?xml version="1.0" encoding="UTF-8"?>`,
    `<tmx version="1.4">`,
    `  <header creationtool="${
      escapeXml(creationTool)
    }" creationtoolversion="1.0" datatype="PlainText" segtype="sentence" adminlang="en" srclang="tr" o-tmf="OPUS-MT">`,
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
      `      <tuv xml:lang="tr"><seg>${src}</seg></tuv>`,
      `      <tuv xml:lang="en"><seg>${tgt}</seg></tuv>`,
      `    </tu>`,
    ].join("\n");
  });
  return [...header, ...body, `  </body>`, `</tmx>`].join("\n") + "\n";
}

/**
 * Escape Markdown table cell content.
 */
export function escapeMarkdownCell(value) {
  return String(value ?? "")
    .replace(/\r\n?/g, " ")
    .replace(/\n+/g, " ")
    .replace(/\|/g, "\\|")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .trim();
}

/**
 * Format translated batch items as a clean Markdown localization table with attribution header.
 */
export function formatBatchMarkdown(mode, items = []) {
  const list = Array.isArray(items) ? items : [];
  const lines = [
    `# OPUS-MT TR→EN Localization Export (${String(mode || "batch").toUpperCase()})`,
    ``,
    `- **Upstream model:** ${UPSTREAM_MODEL} (${ONNX_REPO}, ${LICENSE_NAME})`,
    `- **Runtime:** @huggingface/transformers@3.7.5 (WASM q8)`,
    `- **Items:** ${list.length}`,
    ``,
    `| # | Context | Turkish Source | English Translation | ms |`,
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

/**
 * Format snapshot-aligned JSON export with full attribution (uses upstreamModel:, never bare model:).
 */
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

/**
 * Format i18n JSON bundle for localized UI strings (Practical localization export).
 */
export function formatI18nJson({ route, mode, items, stats, numBeams }) {
  const trBundle = {};
  const enBundle = {};
  items.forEach((it, idx) => {
    const key = it.row?.key || it.row?.id || `${mode}_${it.index || idx + 1}`;
    trBundle[key] = it.sourceText ?? "";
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
        tr: trBundle,
        en: enBundle,
      },
      items,
    },
    null,
    2,
  );
}

/**
 * Format plain TXT export (English-only or bilingual TR + EN).
 */
export function formatTranslationTxt(items = [], { bilingual = false } = {}) {
  const list = Array.isArray(items) ? items : [];
  if (bilingual) {
    return (
      list
        .map((it) => `[TR] ${it.source || it.sourceText || ""}\n[EN] ${it.translation || ""}`)
        .join("\n\n") + "\n"
    );
  }
  return list.map((it) => it.translation || "").filter(Boolean).join("\n\n") + "\n";
}

/**
 * Format Multi-Model TR→EN + Multilingual-E5 Semantic Fidelity CSV (OWASP formula-safe, explicit headers on 0 rows).
 */
export function formatSemanticCsv(items = []) {
  const cols = [
    "preset_id",
    "tr_source",
    "en_translation",
    "translation_cosine",
    "best_distractor",
    "distractor_cosine",
    "fidelity_margin",
    "numeric_parity_pct",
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
        it.translationSim != null ? Number(it.translationSim).toFixed(4) : "",
        it.bestDistractorLabel ?? "",
        it.bestDistractorSim != null ? Number(it.bestDistractorSim).toFixed(4) : "",
        it.margin != null ? Number(it.margin).toFixed(4) : "",
        it.numericParityPct ?? "",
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
 * Format Multi-Model TR→EN + Multilingual-E5 Semantic Fidelity Markdown table.
 */
export function formatSemanticMarkdown(items = []) {
  const list = Array.isArray(items) ? items : [];
  const lines = [
    `# OPUS-MT TR→EN + Multilingual-E5 Semantic Fidelity Report`,
    ``,
    `- **Stage 1:** ${UPSTREAM_MODEL} (${ONNX_REPO}, ${LICENSE_NAME}, 531.45 MB q8 ONNX / 538.56 MB first visit)`,
    `- **Stage 2:** ${STAGE2_UPSTREAM_MODEL} (${STAGE2_DIMS}-dim E5, ${STAGE2_LICENSE}, 118.31 MB q8 ONNX / 135.39 MB first visit)`,
    `- **Cases:** ${list.length}`,
    ``,
    `| Preset | Turkish Source | English Translation | Cos(TR,EN) | Best Distractor | Margin | Total ms |`,
    `| --- | --- | --- | ---: | --- | ---: | ---: |`,
  ];
  for (const it of list) {
    const totalMs = (Number(it.stage1Ms) || 0) + (Number(it.stage2Ms) || 0);
    lines.push(
      `| ${escapeMarkdownCell(it.presetId)} | ${escapeMarkdownCell(it.sourceText)} | ${
        escapeMarkdownCell(it.translation)
      } | ${Number(it.translationSim || 0).toFixed(3)} | ${
        escapeMarkdownCell(it.bestDistractorLabel)
      } (${Number(it.bestDistractorSim || 0).toFixed(3)}) | ${
        Number(it.margin || 0) >= 0 ? "+" : ""
      }${Number(it.margin || 0).toFixed(3)} | ${Math.round(totalMs)} ms |`,
    );
  }
  return lines.join("\n") + "\n";
}

/**
 * Format Multi-Model JSON snapshot with explicit upstreamModel attribution for both stages.
 */
export function formatSemanticJson(snapshot) {
  return JSON.stringify(
    {
      schemaVersion: 1,
      exportedAt: new Date().toISOString(),
      route: "models/opus-mt-tc-big-tr-en/multi-model/",
      presetId: snapshot.presetId,
      sourceText: snapshot.sourceText,
      stage1Translation: {
        upstreamModel: UPSTREAM_MODEL,
        onnxRepo: ONNX_REPO,
        license: LICENSE_NAME,
        translation: snapshot.translation,
        stats: snapshot.stage1Stats,
        numericParity: snapshot.numericParity,
      },
      stage2SemanticFidelity: {
        upstreamModel: STAGE2_UPSTREAM_MODEL,
        onnxRepo: STAGE2_ONNX_REPO,
        license: STAGE2_LICENSE,
        dims: STAGE2_DIMS,
        translationSim: snapshot.fidelity.translationSim,
        bestDistractorLabel: snapshot.fidelity.bestDistractorLabel,
        bestDistractorSim: snapshot.fidelity.bestDistractorSim,
        margin: snapshot.fidelity.margin,
        passed: snapshot.fidelity.passed,
        ranked: snapshot.fidelity.ranked,
        simsMatrix: snapshot.simsMatrix,
        stats: snapshot.stage2Stats,
      },
    },
    null,
    2,
  );
}

// ── Curated Turkish Datasets Across All 5 Routes ─────────────────────────────

export const OVERVIEW_PRESETS = [
  {
    id: "news-tech",
    title: "News & Local AI",
    sub: "Agglutination · diacritics · metrics",
    text:
      "İstanbul'daki araştırmacılar, 538 MB ağırlığındaki Türkçe-İngilizce çeviri modelini doğrudan tarayıcıda çalıştırarak bulut sunuculara veri göndermeden %98 doğrulukla sonuç elde etti. Dr. Zeynep Kaya, bu yöntemin gizliliği koruduğunu belirtti.",
  },
  {
    id: "suffix-chain",
    title: "Suffix Stacking",
    sub: "-lArImIzdAn · -ebilecek",
    text:
      "Evlerimizden çıkarabildiğimiz eski belgeleri şehir kütüphanelerimizdeki dijital arşive aktarabileceğimizi düşünüyoruz.",
  },
  {
    id: "formal-siz",
    title: "Formal Banking (Siz)",
    sub: "Polite imperative · currency",
    text:
      "Sayın müşterimiz, lütfen ₺1.250,50 tutarındaki faturanızı 15 gün içinde onaylayınız ve dijital dekontunuzu indiriniz.",
  },
  {
    id: "sov-clause",
    title: "SOV Relative Clause",
    sub: "Verb-final reordering",
    text:
      "Dün sabah Ankara'da düzenlenen uluslararası konferansta tanıttığımız yeni güneş enerjisi paneli büyük ilgi gördü.",
  },
  {
    id: "support-ticket",
    title: "Support Escalation",
    sub: "Diacritics · order tracking",
    text:
      "Sipariş numaram TR-48219 olan kargom üç gündür dağıtım merkezinde bekliyor; adres değişikliği talebim hâlâ işlenmedi.",
  },
];

export const BASICS_PRESETS = [
  {
    id: "sov-reorder",
    title: "Deep SOV Reordering",
    sub: "Embedded -dIk participle",
    text:
      "Geçen hafta İzmir'de açılan sergide gördüğümüz el yapımı seramik vazoların çoğu müzeye bağışlandı.",
  },
  {
    id: "agglutination",
    title: "Agglutinative Chain",
    sub: "Multi-suffix expansion",
    text: "Komşularımızdakilerden birkaçını akşamki toplantıya davet edebileceğimizi söyledik.",
  },
  {
    id: "diacritic-heavy",
    title: "7 Turkish Diacritics",
    sub: "ç ğ ı İ ö ş ü",
    text:
      "Iğdır'daki küçük çiçekçi dükkânında çalışan öğrenci, yağmurlu öğleden sonra sıcak çay ikram etti.",
  },
  {
    id: "policy-clause",
    title: "Modal & Passive Voice",
    sub: "Subjunctive / passive",
    text:
      "Yüklenen dosyalar cihazınızdan dışarı çıkarılmaz; yalnızca yerel WebAssembly belleğinde işlenir.",
  },
];

export const SUFFIX_WORD_PROBES = [
  {
    word: "evlerimizden",
    kind: "agglutination",
    morphology: "ev + -ler (plural) + -imiz (1pl poss) + -den (ablative) → from our houses",
  },
  {
    word: "odalarımızda",
    kind: "vowel-harmony",
    morphology: "oda + -lar (back plural) + -ımız + -da (locative) → in our rooms",
  },
  {
    word: "görüştürebileceklerimizden",
    kind: "verb-chain",
    morphology: "görüş + -tür + -ebil + -ecek + -ler + -imiz + -den → among those we can introduce",
  },
  {
    word: "çiçekçiler",
    kind: "diacritic",
    morphology: "çiçek (flower) + -çi (agent) + -ler (plural) → florists",
  },
  {
    word: "cicekciler",
    kind: "ascii-folded",
    morphology: "ASCII-folded ç→c of çiçekçiler — tests subword fallback",
  },
  {
    word: "Iğdır'da",
    kind: "diacritic",
    morphology: "Proper noun with dotless ı / İ / ğ + locative -da → in Igdir",
  },
  {
    word: "Igdir'da",
    kind: "ascii-folded",
    morphology: "ASCII-folded ı→i, ğ→g of Iğdır'da — tests OOV / subword drift",
  },
  {
    word: "yağmurluklarımızı",
    kind: "harmony-chain",
    morphology: "yağmur + -luk + -lar + -ımız + -ı (acc) → our raincoats",
  },
  {
    word: "öğrencilerimize",
    kind: "diacritic-dative",
    morphology: "öğrenci + -ler + -imiz + -e (dative) → to our students",
  },
  {
    word: "çalışamayabilirim",
    kind: "negative-modal",
    morphology: "çalış + -ama (unable) + -yabil (may) + -ir + -im → I might not be able to work",
  },
];

export const MORPHOLOGY_PAIRS = [
  {
    id: "agglutination-stack",
    title: "Suffix Stack vs Analytic",
    sub: "-lArImIzdAn",
    labelA: "Agglutinated (-lArImIzdAn)",
    labelB: "Analytic paraphrase",
    inputA: "Kitaplarımızdan ikisini yeni kütüphanemize götürdük.",
    inputB: "Bize ait olan kitaplardan ikisini yeni kütüphanemize götürdük.",
    note:
      "Turkish packs plural (-lar), 1st-person plural possessive (-ımız), and ablative (-dan) onto one stem; OPUS-MT unpacks it into 'two of our books'.",
  },
  {
    id: "vowel-harmony",
    title: "Front vs Back Harmony",
    sub: "-lEr/-dE vs -lAr/-dA",
    labelA: "Front vowels (e/i/ö/ü)",
    labelB: "Back vowels (a/ı/o/u)",
    inputA: "Defterlerimizdeki notları öğrencilerimize dağıttık.",
    inputB: "Dosyalarımızdaki belgeleri çalışanlarımıza dağıttık.",
    note:
      "Front-rounded stems select -ler/-imiz/-de/-e while back stems select -lar/-ımız/-da/-a; inspect how SentencePiece segments both harmonies.",
  },
  {
    id: "diacritic-vs-ascii",
    title: "Diacritic vs ASCII-Folded",
    sub: "ç/ğ/ı/ö/ş/ü vs ASCII",
    labelA: "Standard Turkish diacritics",
    labelB: "ASCII-folded (no ç/ğ/ı/ö/ş/ü)",
    inputA: "Şişli'deki küçük fırından taze poğaça ve sıcak çay aldık.",
    inputB: "Sisli'deki kucuk firindan taze pogaca ve sicak cay aldik.",
    note:
      "Tests whether MarianMT recovers meaning when visitors type ASCII-only Turkish without ç, ğ, ı, İ, ö, ş, or ü.",
  },
  {
    id: "formal-siz-vs-sen",
    title: "Formal Siz vs Casual sen",
    sub: "Polite imperative -InIz",
    labelA: "Formal Siz (-InIz)",
    labelB: "Informal sen",
    inputA: "Lütfen sözleşmeyi imzalayınız ve kimlik belgenizi yanınızda getiriniz.",
    inputB: "Lütfen sözleşmeyi imzala ve kimlik belgeni yanında getir.",
    note:
      "Turkish encodes politeness on the verb suffix (-ınız/-iniz); English collapses both to 'please sign...', though modal tone can shift.",
  },
];

export const PRACTICAL_SRT_SAMPLE = `1
00:00:01,000 --> 00:00:04,200
Tarayıcınızda çalışan yerel çeviri motoruna hoş geldiniz.

2
00:00:04,600 --> 00:00:08,100
Tüm altyazı satırları cihazınızdan ayrılmadan İngilizceye çevrilir.

3
00:00:08,500 --> 00:00:12,000
Özel Web Worker mimarisi sayesinde kullanıcı arayüzü akıcı kalır.

4
00:00:12,400 --> 00:00:16,200
Eklemeli Türkçe ekler ve zaman damgaları eksiksiz korunur.

5
00:00:16,600 --> 00:00:20,400
Sonuçları temizlenmiş SRT, CSV, TMX veya JSON olarak dışa aktarabilirsiniz.`;

export const PRACTICAL_CSV_SAMPLE = `id,key,tr_string,max_chars
1,nav.offline,"Çevrimdışı model tarayıcı önbelleğinde hazır.",56
2,cta.translate,"Türkçe metni yerel olarak İngilizceye çevir",52
3,err.empty,"Lütfen çeviri için geçerli bir metin giriniz.",52
4,privacy.note,"Gizlilik garantisi: hiçbir cümle sunucuya gönderilmez.",60
5,export.csv,"Yerelleştirme tablosunu CSV olarak indir",48`;

export const PRACTICAL_JSON_SAMPLE = `{
  "nav": {
    "ready": "Yerel çeviri modeli önbellekte hazır.",
    "clearCache": "Önbelleği temizle"
  },
  "checkout": {
    "total": "Toplam tutar ₺499,90 olarak hesaplandı.",
    "confirm": "Siparişi onaylamak için düğmeye basınız."
  },
  "errors": {
    "network": "Bağlantı kesildi ancak önbellek çalışmaya devam ediyor."
  }
}`;

export const PRACTICAL_TXT_SAMPLE =
  `İstanbul ve Ankara'daki yazılım ekipleri, kullanıcı verilerini bulut sunucularına göndermeden doğrudan tarayıcıda çalışan çeviri araçları geliştiriyor.

Bu yaklaşım özellikle sağlık, hukuk ve bankacılık gibi gizliliğin kritik olduğu sektörlerde büyük avantaj sağlıyor.

Yerel önbellekte saklanan modeller sayesinde çevrimdışı ortamlarda bile saniyeler içinde İngilizce çıktı alınabiliyor.`;

export const PRACTICAL_GLOSSARY_SAMPLE = `# Turkish => English terminology audit (diagnostic only)
tarayıcı => browser
önbellek => cache
altyazı => subtitle
gizlilik => privacy
cihaz => device`;

export const WILD_STRESS_PROBES = [
  {
    id: "ascii-folded-orthography",
    title: "ASCII-Folded vs Diacritics",
    category: "orthography",
    metricLabel: "EN overlap",
    labelA: "Standard Turkish (ç ğ ı İ ö ş ü)",
    labelB: "ASCII-folded (igdir / cicek / istanbul)",
    inputA: "Iğdır'dan İstanbul'a gelen çiçekçi, yağmurlu günde sıcak çay dağıttı.",
    inputB: "Igdir'dan Istanbul'a gelen cicekci, yagmurlu gunde sicak cay dagitti.",
    note:
      "Measures how robustly OPUS-MT Transformer-Big handles diacritic-stripped Turkish social/search text ('igdir', 'cicekci', 'yagmurlu').",
  },
  {
    id: "turkish-idioms",
    title: "Idiomatic vs Literal",
    category: "idioms",
    metricLabel: "Idiomaticity",
    labelA: "Figurative Turkish idiom",
    labelB: "Plain literal paraphrase",
    inputA: "Sınavı kazandığını öğrenince etekleri zil çaldı ve hemen ailesini aradı.",
    inputB: "Sınavı kazandığını öğrenince çok sevindi ve hemen ailesini aradı.",
    note:
      "Tests whether 'etekleri zil çalmak' (lit. skirts ringing like bells → overjoyed) translates figuratively or leaks literal words.",
  },
  {
    id: "sov-long-clause",
    title: "SOV Verb-Final Reordering",
    category: "syntax",
    metricLabel: "Word reorder",
    labelA: "Nested pre-nominal SOV clause",
    labelB: "Split two-sentence SVO-like form",
    inputA:
      "Geçen yıl Ankara'da başlattığımız açık kaynaklı yapay zekâ projesine katılan genç mühendisler ödül kazandı.",
    inputB:
      "Genç mühendisler ödül kazandı. Geçen yıl Ankara'da başlattığımız açık kaynaklı yapay zekâ projesine katılmışlardı.",
    note:
      "In Turkish, the modifier chain precedes 'genç mühendisler' and the main verb 'kazandı' sits at the very end.",
  },
  {
    id: "truncation-512",
    title: "512-Token Boundary Probe",
    category: "context-limit",
    metricLabel: "Truncation check",
    labelA: "Compact summary (<60 tokens)",
    labelB: "Long Turkish clause (>512 tokens)",
    inputA: "Raporun son maddesi: 2026 bütçesi %18 artışla ₺4.500.000 olarak onaylandı.",
    inputB: Array.from(
      { length: 28 },
      (_, i) =>
        `Bölüm ${
          i + 1
        }: İstanbul merkezli tedarik zinciri izleme sistemi, bölgesel depolarımızdaki sıcaklık ve nem sensörlerinden gelen verileri yerel olarak değerlendirip gecikmeleri azaltmaktadır.`,
    ).join(" ") + " Sonuç: 2026 bütçesi %18 artışla ₺4.500.000 olarak onaylandı.",
    note:
      "MarianMT's static sinusoidal positional buffer stops at 512 tokens; the trailing budget figure in Variant B drops past token 512 unless chunked.",
  },
  {
    id: "agglutinative-density",
    title: "Agglutination Compression",
    category: "morphology",
    metricLabel: "Char delta",
    labelA: "Dense Turkish suffixation",
    labelB: "Unpacked Turkish paraphrase",
    inputA: "Tanıştıramadıklarımızdan biriyle tesadüfen havaalanında karşılaştık.",
    inputB:
      "Daha önce birbirleriyle tanıştıramadığımız kişilerden biriyle tesadüfen havaalanında karşılaştık.",
    note:
      "A single 27-character Turkish word ('tanıştıramadıklarımızdan') expands into an entire English relative clause.",
  },
  {
    id: "currency-date-parity",
    title: "₺ Currency & Comma-Decimals",
    category: "localization",
    metricLabel: "Numeric parity",
    labelA: "Turkish ₺ + comma decimals",
    labelB: "Plain Turkish integers",
    inputA: "29.11.2026 tarihinde birim fiyat %12,5 indirimle ₺1.250,75 oldu.",
    inputB: "29.11.2026 tarihinde birim fiyat %12 indirimle 1250 TL oldu.",
    note:
      "Verifies whether dates, percentages (%12,5), and Lira amounts (₺1.250,75) survive Turkish→English translation intact.",
  },
];

export const IDIOM_AND_TRAP_PROBES = [
  {
    id: "etekleri-zil",
    term: "etekleri zil çalmak",
    trap: "skirts ring bells (literal)",
    meaning: "to be overjoyed / thrilled",
    sentence: "Tatil haberini alınca etekleri zil çaldı.",
    trapRe: "\\bskirts?\\b|\\bbells?\\b",
    correctRe: "\\b(overjoyed|thrilled|delighted|happy|ecstatic|excited|elated|moon)\\b",
  },
  {
    id: "gozden-dusmek",
    term: "gözden düşmek",
    trap: "fall from the eye (literal)",
    meaning: "fall out of favor / lose prestige",
    sentence: "Bu hatadan sonra yöneticinin gözünden düştü.",
    trapRe: "\\bfrom (the |his |her )?eye\\b",
    correctRe: "\\b(favor|favour|disfavor|disgrace|fell out|lost|esteem|eyes)\\b",
  },
  {
    id: "kulak-misafiri",
    term: "kulak misafiri olmak",
    trap: "ear guest (literal)",
    meaning: "overhear",
    sentence: "Trende yan masadaki konuşmaya istemeden kulak misafiri oldum.",
    trapRe: "\\bear guest\\b",
    correctRe: "\\b(overheard|eavesdropped|overhearing)\\b",
  },
  {
    id: "yagmur-dolu",
    term: "yağmurdan kaçarken doluya tutulmak",
    trap: "caught in hail? (proverb)",
    meaning: "out of the frying pan into the fire / worse trouble",
    sentence: "Eski işinden ayrıldı ama yağmurdan kaçarken doluya tutuldu.",
    trapRe: "\\bcaught in (the )?hail\\b",
    correctRe: "\\b(frying pan|worse|fire|hail|rain)\\b",
  },
  {
    id: "kar-vs-kar",
    term: "kâr (circumflex) vs kar",
    trap: "snow (without circumflex)",
    meaning: "profit",
    sentence: "Şirket geçen çeyrekte net kârını yüzde yirmi artırdı.",
    trapRe: "\\bsnow\\b",
    correctRe: "\\b(profit|profits|earnings|margin|gain)\\b",
  },
  {
    id: "ascii-cicek",
    term: "cicekci (ASCII-folded çiçekçi)",
    trap: "untranslated 'cicekci'",
    meaning: "florist / flower shop",
    sentence: "Kosedeki kucuk cicekci sabah erken aciliyor.",
    trapRe: "\\bcicekci\\b|\\bkucuk\\b",
    correctRe: "\\b(florist|flower|flowers)\\b",
  },
  {
    id: "ascii-igdir",
    term: "igdir + ogrenci (ASCII-folded)",
    trap: "untranslated 'ogrenci'",
    meaning: "student from Igdir",
    sentence: "Igdir'dan gelen ogrenci sinavda birinci oldu.",
    trapRe: "\\bogrenci\\b|\\bsinavda\\b",
    correctRe: "\\b(student|pupil)\\b",
  },
  {
    id: "dil-dokmek",
    term: "dil dökmek",
    trap: "pour tongue (literal)",
    meaning: "persuade / sweet-talk / plead",
    sentence: "Müşteriyi ikna etmek için saatlerce dil döktü.",
    trapRe: "\\bpour(ed|ing)? (his |her )?tongue\\b|\\bspill(ed)? tongue\\b",
    correctRe: "\\b(persuad|convinc|plead|sweet-talk|talked|begged|flatter)\\b",
  },
];

export const MULTI_MODEL_PRESETS = [
  {
    id: "transit-refund",
    title: "Airline Refund Claim",
    sub: "Billing · currency · formal",
    text:
      "İstanbul'dan Londra'ya olan uçuşum 6 saat rötar yaptığı için ₺4.850 tutarındaki bilet ücretimin iadesini talep ediyorum.",
    distractors: [
      "How to bake sourdough bread with olive oil and rosemary at home.",
      "Weekly weather forecast for northern Scandinavia shows heavy snowfall.",
      "Tutorial for configuring a local PostgreSQL database connection pool.",
    ],
  },
  {
    id: "local-privacy",
    title: "On-Device Privacy Notice",
    sub: "Browser AI · zero egress",
    text:
      "Belgeleriniz yalnızca tarayıcınızın WebAssembly belleğinde çevrilir; hiçbir metin uzak sunuculara aktarılmaz.",
    distractors: [
      "Quarterly agricultural yield report for sunflower farms in Thrace.",
      "How to tune guitar strings for a standard acoustic performance.",
      "Airport security checkpoint wait times during summer holidays.",
    ],
  },
  {
    id: "hardware-warranty",
    title: "Laptop Battery Warranty",
    sub: "Support · device repair",
    text:
      "Üç ay önce satın aldığım dizüstü bilgisayarın pili şarj tutmuyor; garanti kapsamında ücretsiz değişim istiyorum.",
    distractors: [
      "Mediterranean pasta recipe with roasted tomatoes and fresh basil.",
      "Marathon runners gathered early Sunday morning along the Bosphorus.",
      "Introduction to classical Ottoman miniature painting techniques.",
    ],
  },
  {
    id: "ag-research",
    title: "Solar Grid Engineering",
    sub: "Clean energy · SOV clause",
    text:
      "Konya'da kurulan yeni güneş enerjisi santrali, bölgedeki 45.000 hanenin yıllık elektrik ihtiyacını karşılayacak.",
    distractors: [
      "Dental clinic appointment cancellation and rescheduling policy.",
      "How to train a puppy to walk calmly on a leash in the park.",
      "Book review of a nineteenth-century maritime adventure novel.",
    ],
  },
  {
    id: "medical-portal",
    title: "Lab Report Portal",
    sub: "Healthcare · appointment",
    text:
      "Kan tahlili sonuçlarınız hazır olduğunda hasta portalınız üzerinden PDF olarak indirebilirsiniz.",
    distractors: [
      "Tips for growing heirloom tomatoes on a sunny apartment balcony.",
      "Championship football match highlights and post-game press conference.",
      "Guide to upgrading bicycle disc brakes before a mountain trail ride.",
    ],
  },
];
