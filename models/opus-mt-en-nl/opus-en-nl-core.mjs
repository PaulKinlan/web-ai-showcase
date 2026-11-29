// Pure, Node-testable domain core for OPUS-MT EN→NL (Helsinki-NLP/opus-mt-en-nl → Xenova/opus-mt-en-nl).
// Zero DOM or browser globals: runs identically in the Web Worker, browser pages, and Node tests.

export const SLUG = "opus-mt-en-nl";
export const UPSTREAM_MODEL = "Helsinki-NLP/opus-mt-en-nl";
export const ONNX_REPO = "Xenova/opus-mt-en-nl";
export const TASK = "translation";
export const DTYPE = "q8";
export const DEVICE = "wasm";
export const RUNTIME = "transformers.js";
export const LICENSE_NAME = "Apache-2.0";
export const LICENSE_URL = "https://www.apache.org/licenses/LICENSE-2.0";

// Verified live via https://huggingface.co/api/models/Xenova/opus-mt-en-nl?blobs=true
export const ENCODER_BYTES = 53_937_565; // onnx/encoder_model_quantized.onnx (53.94 MB)
export const DECODER_BYTES = 61_258_735; // onnx/decoder_model_merged_quantized.onnx (61.26 MB)
export const MODEL_TOTAL_BYTES = ENCODER_BYTES + DECODER_BYTES; // 115,196,300 B (115.20 MB q8 ONNX)
export const MODEL_SIZE_MB = 115.2;
export const DECODER_SIZE_MB = 61.26;
export const ENCODER_SIZE_MB = 53.94;
export const TOKENIZER_BYTES = 6_433_167; // tokenizer.json
export const CONFIG_BYTES = 1_376 + 293 + 280; // config.json + generation_config.json + tokenizer_config.json
export const FIRST_VISIT_BYTES = MODEL_TOTAL_BYTES + TOKENIZER_BYTES + CONFIG_BYTES; // 121,631,416 B
export const FIRST_VISIT_MB = 121.63;

// Verified live via https://huggingface.co/Xenova/opus-mt-en-nl/resolve/main/config.json & tokenizer.json
export const MODEL_VOCAB_SIZE = 67_028;
export const MODEL_MAX_LENGTH = 512;
export const ENCODER_LAYERS = 6;
export const DECODER_LAYERS = 6;
export const D_MODEL = 512;
export const ATTENTION_HEADS = 8;
export const FFN_DIM = 2048;
export const PAD_TOKEN_ID = 67_027;
export const DECODER_START_TOKEN_ID = 67_027;
export const EOS_TOKEN_ID = 0;
export const UNK_TOKEN_ID = 1;
export const SP_PERIOD_FALLBACK_ID = 2;
export const DEFAULT_CONFIG_BEAMS = 4;

// Upstream Helsinki-NLP/opus-mt-en-nl README benchmark
export const BENCHMARKS = {
  tatoebaBleu: 57.1,
  tatoebaChrf: 0.73,
};

// Stage 2: OPUS-MT NL→EN Back-Translation Verifier (reuses ../opus-mt-nl-en/worker.js)
export const STAGE2_UPSTREAM_MODEL = "Helsinki-NLP/opus-mt-nl-en";
export const STAGE2_ONNX_REPO = "Xenova/opus-mt-nl-en";
export const STAGE2_DTYPE = "q8";
export const STAGE2_ENCODER_BYTES = 53_937_566;
export const STAGE2_DECODER_BYTES = 61_258_736;
export const STAGE2_TOTAL_BYTES = STAGE2_ENCODER_BYTES + STAGE2_DECODER_BYTES; // 115,196,302 B
export const STAGE2_SIZE_MB = 115.2;
export const STAGE2_FIRST_VISIT_MB = 121.63;
export const STAGE2_LICENSE = "Apache-2.0";
export const COMBINED_MULTI_MB = 230.4;

export const DEFAULT_NUM_BEAMS = 1;
export const MIN_NUM_BEAMS = 1;
export const MAX_NUM_BEAMS = 4;
export const DEFAULT_REPETITION_PENALTY = 1.0;
export const MIN_REPETITION_PENALTY = 1.0;
export const MAX_REPETITION_PENALTY = 1.6;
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

export function clampRepetitionPenalty(val) {
  const n = Number(val);
  if (!Number.isFinite(n)) return DEFAULT_REPETITION_PENALTY;
  return Math.round(Math.min(MAX_REPETITION_PENALTY, Math.max(MIN_REPETITION_PENALTY, n)) * 100) /
    100;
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

export function calcTokensPerSec(tokenCount, ms) {
  const toks = Number(tokenCount);
  const dur = Number(ms);
  if (!Number.isFinite(toks) || !Number.isFinite(dur) || toks <= 0 || dur <= 0) return 0;
  return Math.round((toks / (dur / 1000)) * 10) / 10;
}

// ── Architecture Pipeline Strip Metadata ─────────────────────────────────────

export const ARCHITECTURE_STAGES = [
  {
    step: "1. SentencePiece (67,028)",
    detail:
      "Shared 67,028-piece EN/NL Unigram vocabulary segments English phrases and synthesizes Dutch compounds, ij digraphs, and ë/ï tremas.",
  },
  {
    step: "2. 6-Layer Encoder (53.94 MB)",
    detail:
      "encoder_model_quantized.onnx (53.94 MB q8): d_model=512, 8 heads, Swish FFN=2048, static sinusoidal positions capped at 512 tokens.",
  },
  {
    step: "3. Merged Decoder (61.26 MB)",
    detail:
      "decoder_model_merged_quantized.onnx (61.26 MB q8): KV-cached cross-attention resolves Dutch V2 inversion and separable verb brackets.",
  },
  {
    step: "4. Beam & Repetition Control",
    detail:
      "num_beams=1 for live greedy TextStreamer output, or 2–4 (config default 4) with repetition_penalty (1.0–1.6) to curb loop drift.",
  },
];

// ── Sentence Splitters (EN & NL) ─────────────────────────────────────────────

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

const NL_ABBREVIATIONS = new Set([
  "bijv",
  "bv",
  "enz",
  "etc",
  "dhr",
  "mevr",
  "dr",
  "prof",
  "ir",
  "mr",
  "nr",
  "pag",
  "blz",
  "ca",
  "o.a",
  "m.b.t",
  "i.v.m",
  "t.o.v",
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

function splitSentencesByAbbrev(text, abbrevSet, maxChars = 260) {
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
        const isEtcBoundary = (lowerWord === "etc" || lowerWord === "enz") &&
          /^[\p{Lu}"'“]/u.test(after);
        if ((abbrevSet.has(lowerWord) || /^\p{Lu}$/u.test(lastWord)) && !isEtcBoundary) {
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

/**
 * Split English prose into MarianMT-safe sentences while preserving abbreviations (Mr., Dr., e.g.),
 * initials (J. K.), decimal numbers (3.14), and closing quotes/brackets.
 */
export function splitEnglishSentences(text, { maxChars = 260 } = {}) {
  return splitSentencesByAbbrev(text, EN_ABBREVIATIONS, maxChars);
}

/**
 * Split Dutch prose into MarianMT-safe sentences for Stage 2 NL→EN back-translation.
 */
export function splitDutchSentences(text, { maxChars = 260 } = {}) {
  return splitSentencesByAbbrev(text, NL_ABBREVIATIONS, maxChars);
}

// ── Dutch Orthography, Compound Nouns & Grammar Diagnostics ──────────────────

const NL_TREMA_RE = /[ëïöüéèêËÏÖÜÉÈÊ]/g;
const NL_IJ_RE = /(?:ij|IJ|Ij)/g;
const NL_WORD_RE = /[\p{L}][\p{L}\-]*/gu;
const NL_U_RE = /\b(?:u|uw)\b/gi;
const NL_JE_RE = /\b(?:je|jij|jou|jouw|jullie)\b/gi;
const NL_SEPARABLE_END_RE =
  /\b(?:aan|af|bij|door|in|mee|na|om|op|over|terug|toe|uit|vast|voor|weg)(?=[.,;!?\s"“”]|$)/g;

/**
 * Analyze Dutch target orthography: `ij` digraphs, trema/diaeresis vowels (`ë`, `ï`),
 * closed compound nouns (>= 14 chars), trailing separable verb particles, and `u`/`je` register.
 */
export function analyzeDutchOrthography(text) {
  const src = String(text ?? "");
  const tremas = src.match(NL_TREMA_RE) || [];
  const ijMatches = src.match(NL_IJ_RE) || [];
  const words = src.match(NL_WORD_RE) || [];

  const compoundNouns = [];
  const seenCompounds = new Set();
  for (const w of words) {
    const cleanLen = [...w.replace(/-/g, "")].length;
    if (cleanLen >= 14 && !seenCompounds.has(w)) {
      seenCompounds.add(w);
      compoundNouns.push(w);
    }
  }

  const uMatches = src.match(NL_U_RE) || [];
  const jeMatches = src.match(NL_JE_RE) || [];
  const separableParticles = src.match(NL_SEPARABLE_END_RE) || [];

  let registerLabel = "neutral";
  if (uMatches.length > 0 && jeMatches.length === 0) registerLabel = "u (formal)";
  else if (jeMatches.length > 0 && uMatches.length === 0) registerLabel = "je/jij (informal)";
  else if (uMatches.length > 0 && jeMatches.length > 0) registerLabel = "mixed u/je";

  const parts = [];
  if (compoundNouns.length > 0) {
    parts.push(`${compoundNouns.length} compound${compoundNouns.length === 1 ? "" : "s"}`);
  }
  if (ijMatches.length > 0) {
    parts.push(`${ijMatches.length} ij`);
  }
  if (tremas.length > 0) {
    parts.push(`${tremas.length} ë/ï/é`);
  }
  if (separableParticles.length > 0) {
    parts.push(
      `${separableParticles.length} particle${separableParticles.length === 1 ? "" : "s"}`,
    );
  }

  return {
    tremaCount: tremas.length,
    ijCount: ijMatches.length,
    diacriticTotal: tremas.length + ijMatches.length,
    wordCount: words.length,
    compoundNouns,
    compoundCount: compoundNouns.length,
    uCount: uMatches.length,
    jeCount: jeMatches.length,
    registerLabel,
    separableParticles: [...new Set(separableParticles)],
    summaryNote: parts.length > 0 ? parts.join(" · ") : "Standard Dutch orthography",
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

export function evaluateGlossaryHits(sourceText, dutchText, glossaryEntries = []) {
  const list = Array.isArray(glossaryEntries) ? glossaryEntries : [];
  const applicable = [];
  const matched = [];
  const missed = [];

  for (const entry of list) {
    if (!entry?.sourceTerm || !entry?.targetTerm) continue;
    if (!containsTerm(sourceText, entry.sourceTerm)) continue;
    const hit = containsTerm(dutchText, entry.targetTerm);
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
 * Compute live source/target translation diagnostics including char expansion %, fertility, tok/s,
 * and Dutch orthography / compound-noun analytics.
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
  const tokensPerSec = calcTokensPerSec(outTokens, ms);
  const dutch = analyzeDutchOrthography(tgt);

  return {
    srcWords,
    tgtWords,
    srcChars,
    tgtChars,
    charExpansionPct,
    fertility,
    tokensPerSec,
    dutch,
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

export function computeNumericParity(originalEn, backEn) {
  const numsOrig = String(originalEn ?? "").match(/\d+(?:[.,]\d+)?/g) || [];
  const numsBack = String(backEn ?? "").match(/\d+(?:[.,]\d+)?/g) || [];
  const backCounts = new Map();
  for (const n of numsBack) backCounts.set(n, (backCounts.get(n) || 0) + 1);
  let matched = 0;
  for (const n of numsOrig) {
    const rem = backCounts.get(n) || 0;
    if (rem > 0) {
      matched += 1;
      backCounts.set(n, rem - 1);
    }
  }
  const total = numsOrig.length;
  const preservedPct = total > 0 ? Math.round((matched / total) * 1000) / 10 : 100;
  return { expectedCount: total, matchedCount: matched, preservedPct };
}

/**
 * Compute smoothed sentence-level BLEU-4 (0-100), chrF (0-100), word overlap %, NL expansion %,
 * and numeric parity for EN → NL → EN round-trip consistency & drift detection.
 */
export function computeRoundTripMetrics(originalEn, dutchMid, backEn) {
  const refWords = normalizeWordsForDrift(originalEn);
  const hypWords = normalizeWordsForDrift(backEn);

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
  const nlCharLen = [...String(dutchMid ?? "").trim()].length;
  const nlExpansionPct = enCharLen > 0
    ? Math.round(((nlCharLen - enCharLen) / enCharLen) * 1000) / 10
    : 0;

  const numericParity = computeNumericParity(originalEn, backEn);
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
    nlExpansionPct,
    numericParity,
    identical: driftDiff.identical,
    driftDiff,
    verdict,
  };
}

// ── Lossless Sanitized .SRT, .JSON, .TXT, & RFC 4180 CSV Parsers ─────────────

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
        const nlBody = sanitizeSrtBody(cue.translation || "");
        const srcBody = sanitizeSrtBody(cue.sourceText || "");
        const body = bilingual ? [nlBody, srcBody].filter(Boolean).join("\n") : nlBody;
        return `${num}\n${timing}\n${body}`;
      })
      .join("\n\n") + "\n"
  );
}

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

function flattenJsonEntries(obj, prefix = "", out = []) {
  if (typeof obj === "string") {
    const s = obj.trim();
    if (s) out.push({ key: prefix || String(out.length + 1), sourceText: s });
    return out;
  }
  if (Array.isArray(obj)) {
    obj.forEach((item, idx) => {
      const k = prefix ? `${prefix}[${idx}]` : `item_${idx + 1}`;
      if (typeof item === "string" && item.trim()) {
        out.push({ key: k, sourceText: item.trim() });
      } else if (item && typeof item === "object") {
        const candidate = item.en ?? item.english ?? item.source ?? item.text ?? item.message ??
          item.label ?? item.title;
        if (typeof candidate === "string" && candidate.trim()) {
          out.push({
            key: String(item.key || item.id || k),
            sourceText: candidate.trim(),
          });
        } else {
          flattenJsonEntries(item, k, out);
        }
      }
    });
    return out;
  }
  if (obj && typeof obj === "object") {
    for (const [k, v] of Object.entries(obj)) {
      if (k === "schemaVersion" || k === "exportedAt" || k === "locale") continue;
      const nextKey = prefix ? `${prefix}.${k}` : k;
      flattenJsonEntries(v, nextKey, out);
    }
  }
  return out;
}

/**
 * Parse i18n JSON objects, arrays of strings, or arrays of `{ key, source/en/text }` objects.
 */
export function parseJsonBatch(rawText) {
  const normalized = String(rawText ?? "").replace(/^\uFEFF/, "").trim();
  if (!normalized) throw new Error("JSON input is empty.");
  let data;
  try {
    data = JSON.parse(normalized);
  } catch (err) {
    throw new Error(`Invalid JSON: ${err?.message || err}`);
  }
  const rawEntries = flattenJsonEntries(data);
  if (rawEntries.length === 0) {
    throw new Error("No translatable string values found in JSON.");
  }
  return rawEntries.map((entry, idx) => ({
    index: String(idx + 1),
    metaSummary: entry.key,
    row: { key: entry.key, en: entry.sourceText },
    sourceText: entry.sourceText,
  }));
}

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
 * Extract plain English text from `.txt`, `.md`, `.srt`, `.csv`, `.tsv`, or `.json` files
 * for the Overview studio translator.
 */
export function extractOverviewTextFromFile(fileName, rawText) {
  const lower = String(fileName || "").toLowerCase();
  const raw = String(rawText ?? "").replace(/^\uFEFF/, "").trim();
  if (!raw) throw new Error(`"${fileName || "file"}" is empty.`);
  if (lower.endsWith(".srt")) {
    return parseSrt(raw).map((c) => c.sourceText).join("\n");
  }
  if (lower.endsWith(".csv") || lower.endsWith(".tsv")) {
    const parsed = parseCsv(raw);
    return parsed.rows.map((r) => r[parsed.defaultTextCol]).filter(Boolean).join("\n");
  }
  if (lower.endsWith(".json")) {
    return parseJsonBatch(raw).map((it) => it.sourceText).join("\n");
  }
  return raw;
}

// ── OWASP Formula-Safe CSV, TMX 1.4, Markdown & JSON Exporters ───────────────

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
 * Format Overview translated segments into OWASP formula-safe RFC 4180 CSV.
 */
export function formatOverviewCsv(segments = []) {
  const list = Array.isArray(segments) ? segments : [];
  const cols = [
    "segment_index",
    "en_source",
    "nl_translation",
    "in_tokens",
    "out_tokens",
    "ms",
  ];
  const lines = [cols.map(escapeCsvCell).join(",")];
  list.forEach((seg, idx) => {
    lines.push(
      [
        String(idx + 1),
        seg.source ?? "",
        seg.translation ?? "",
        seg.inTokens ?? "",
        seg.outTokens ?? "",
        seg.ms ?? "",
      ]
        .map(escapeCsvCell)
        .join(","),
    );
  });
  return lines.join("\r\n") + "\r\n";
}

export function formatBatchCsv(mode, items = [], headers = []) {
  const list = Array.isArray(items) ? items : [];
  if (mode === "srt") {
    const cols = [
      "file",
      "cue_index",
      "timing",
      "en_source",
      "nl_translation",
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
      "en_source",
      "nl_translation",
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
  const outHeaders = [...safeHeaders, "nl_translation", "in_tokens", "out_tokens", "ms"];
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
  { creationTool = "web-ai-showcase/opus-mt-en-nl" } = {},
) {
  const list = Array.isArray(items) ? items : [];
  const header = [
    `<?xml version="1.0" encoding="UTF-8"?>`,
    `<tmx version="1.4">`,
    `  <header creationtool="${
      escapeXml(creationTool)
    }" creationtoolversion="1.0" datatype="PlainText" segtype="sentence" adminlang="en" srclang="en" o-tmf="OPUS-MT">`,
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
      `      <tuv xml:lang="en"><seg>${src}</seg></tuv>`,
      `      <tuv xml:lang="nl"><seg>${tgt}</seg></tuv>`,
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
    `# OPUS-MT EN→NL Localization Export (${String(mode || "batch").toUpperCase()})`,
    ``,
    `- **Upstream model:** ${UPSTREAM_MODEL} (${ONNX_REPO}, ${LICENSE_NAME})`,
    `- **Runtime:** @huggingface/transformers@3.7.5 (WASM q8)`,
    `- **Items:** ${list.length}`,
    ``,
    `| # | Context | English Source | Dutch Translation | ms |`,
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
  { route, mode, items, stats, numBeams, repetitionPenalty = 1.0, maxNewTokens },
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
      params: { numBeams, repetitionPenalty, maxNewTokens },
      stats,
      items,
    },
    null,
    2,
  );
}

export function formatI18nJson({ route, mode, items, stats, numBeams }) {
  const nlBundle = {};
  const enBundle = {};
  items.forEach((it, idx) => {
    const key = it.row?.key || it.row?.id || it.metaSummary || `${mode}_${it.index || idx + 1}`;
    enBundle[key] = it.sourceText ?? "";
    nlBundle[key] = it.translation ?? "";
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
        nl: nlBundle,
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
        .map((it) => `[EN] ${it.source || it.sourceText || ""}\n[NL] ${it.translation || ""}`)
        .join("\n\n") + "\n"
    );
  }
  return list.map((it) => it.translation || "").filter(Boolean).join("\n\n") + "\n";
}

export function formatRoundTripCsv(items = []) {
  const cols = [
    "preset_id",
    "en_source",
    "nl_intermediate",
    "en_back_translation",
    "word_overlap_pct",
    "bleu_pct",
    "chrf_pct",
    "nl_expansion_pct",
    "numeric_parity_pct",
    "stage1_ms",
    "stage2_ms",
    "verdict",
  ];
  const lines = [cols.map(escapeCsvCell).join(",")];
  for (const it of Array.isArray(items) ? items : []) {
    const m = it.metrics || {};
    lines.push(
      [
        it.presetId ?? "",
        it.sourceText ?? "",
        it.dutchText ?? "",
        it.backText ?? "",
        m.wordOverlapPct ?? "",
        m.bleuPct ?? "",
        m.chrfPct ?? "",
        m.nlExpansionPct ?? "",
        m.numericParity?.preservedPct ?? "",
        it.stage1Ms ?? "",
        it.stage2Ms ?? "",
        m.verdict ?? "",
      ]
        .map(escapeCsvCell)
        .join(","),
    );
  }
  return lines.join("\r\n") + "\r\n";
}

export function formatRoundTripMarkdown(items = []) {
  const list = Array.isArray(items) ? items : [];
  const lines = [
    `# OPUS-MT EN→NL→EN Round-Trip Verification Report`,
    ``,
    `- **Stage 1:** ${UPSTREAM_MODEL} (${ONNX_REPO}, ${LICENSE_NAME})`,
    `- **Stage 2:** ${STAGE2_UPSTREAM_MODEL} (${STAGE2_ONNX_REPO}, ${STAGE2_LICENSE})`,
    `- **Pairs:** ${list.length}`,
    ``,
    `| Preset | Original EN | Intermediate NL | Back-Translated EN | Overlap % | BLEU | chrF | Verdict |`,
    `| --- | --- | --- | --- | ---: | ---: | ---: | --- |`,
  ];
  for (const it of list) {
    const m = it.metrics || {};
    lines.push(
      `| ${escapeMarkdownCell(it.presetId ?? "")} | ${escapeMarkdownCell(it.sourceText ?? "")} | ${
        escapeMarkdownCell(it.dutchText ?? "")
      } | ${escapeMarkdownCell(it.backText ?? "")} | ${m.wordOverlapPct ?? "—"}% | ${
        m.bleuPct ?? "—"
      } | ${m.chrfPct ?? "—"} | ${escapeMarkdownCell(m.verdict ?? "—")} |`,
    );
  }
  return lines.join("\n") + "\n";
}

export function formatRoundTripJson(snapshot) {
  return JSON.stringify(
    {
      schemaVersion: 1,
      exportedAt: new Date().toISOString(),
      route: "models/opus-mt-en-nl/multi-model/",
      upstreamModel: UPSTREAM_MODEL,
      stage1: {
        upstreamModel: UPSTREAM_MODEL,
        onnxRepo: ONNX_REPO,
        dtype: DTYPE,
        license: LICENSE_NAME,
        ...snapshot.stage1Stats,
      },
      stage2: {
        upstreamModel: STAGE2_UPSTREAM_MODEL,
        onnxRepo: STAGE2_ONNX_REPO,
        dtype: STAGE2_DTYPE,
        license: STAGE2_LICENSE,
        ...snapshot.stage2Stats,
      },
      metrics: {
        wordOverlapPct: snapshot.metrics.wordOverlapPct,
        bleuPct: snapshot.metrics.bleuPct,
        chrfPct: snapshot.metrics.chrfPct,
        nlExpansionPct: snapshot.metrics.nlExpansionPct,
        numericParity: snapshot.metrics.numericParity,
        identical: snapshot.metrics.identical,
        verdict: snapshot.metrics.verdict,
      },
      sourceText: snapshot.sourceText,
      dutchText: snapshot.dutchText,
      backText: snapshot.backText,
    },
    null,
    2,
  );
}

// ── Curated Presets, Morphology Pairs, Batch Samples & Stress Probes ─────────

export const OVERVIEW_PRESETS = [
  {
    id: "v2-separable",
    title: "Dutch V2 & Separable Verbs",
    sub: "Utrecht · ophalen",
    text:
      "Tomorrow morning I will pick up the new bicycle at the station in Utrecht. Afterward, I will call my colleague back before the 14:30 meeting.",
  },
  {
    id: "ij-trema",
    title: "ij Digraphs & Trema (ë / ï)",
    sub: "België · bacteriën · skiën",
    text:
      "In Belgium and the Netherlands, scientists study bacteria, skiing, and social insurance companies across coastal provinces.",
  },
  {
    id: "rail-compounds",
    title: "Rail & Infra Compounds",
    sub: "spoorwegverkeersleiding",
    text:
      "The railway traffic control center announced a weekend maintenance schedule. Passengers should check departure boards before boarding.",
  },
  {
    id: "privacy-ui",
    title: "Zero-Egress Privacy Copy",
    sub: "AVG / GDPR · browser",
    text:
      "Your documents never leave this browser. All neural translation weights run locally in WebAssembly without cloud API keys.",
  },
  {
    id: "dev-urls",
    title: "Developer Docs & URLs",
    sub: "https:// · npm test",
    text:
      "Check https://example.org/docs?v=2 before running npm test in your terminal. Save your configuration file before restarting.",
  },
];

export const BASICS_PRESETS = [
  {
    id: "compound-schedule",
    title: "Railway Traffic & Maintenance",
    sub: "Compound noun synthesis",
    text:
      "The railway traffic control center announced a weekend maintenance schedule for regional electric trains.",
  },
  {
    id: "subclause-v2",
    title: "V2 Inversion & Subordinate Clause",
    sub: "Clause-final verb placement",
    text:
      "Yesterday afternoon the engineers stayed late because the backup water pump failed during the storm.",
  },
  {
    id: "separable-pair",
    title: "Separable Verb & Trema",
    sub: "ophalen / voorbereiden / België",
    text:
      "We are preparing the annual safety report for our partner office in Belgium and will send the signed copy tomorrow.",
  },
];

export const MORPHOLOGY_PAIRS = [
  {
    id: "compound-fusion",
    title: "Compound Noun Fusion",
    sub: "Noun stacks → Dutch compounds",
    labelA: "Modifier stack",
    labelB: "Analytical prepositional phrase",
    inputA: "The social insurance company updated its health care policy.",
    inputB: "The company for social insurance updated its policy for health care.",
    note:
      "Dutch fuses consecutive nouns into closed compounds (verzekeringsmaatschappij, gezondheidszorg) segmented into compact SentencePiece subwords.",
  },
  {
    id: "v2-inversion",
    title: "Dutch V2 Word Order",
    sub: "Subject-first vs fronted adverbial",
    labelA: "SVO baseline",
    labelB: "Fronted time adverbial (V2)",
    inputA: "I will pick up the bicycle at the station tomorrow morning.",
    inputB: "Tomorrow morning I will pick up the bicycle at the station.",
    note:
      "Dutch is a V2 (verb-second) language: fronting 'Morgenochtend' triggers subject-verb inversion ('haal ik ... op' instead of 'ik haal').",
  },
  {
    id: "separable-verbs",
    title: "Separable Verb Bracket",
    sub: "Finite main clause vs modal infinitive",
    labelA: "Simple present (splits prefix)",
    labelB: "Modal verb (keeps prefix attached)",
    inputA: "She calls the Dutch supplier back immediately.",
    inputB: "She must call the Dutch supplier back immediately.",
    note:
      "In main clauses without an auxiliary, Dutch splits separable verbs ('belt ... terug'); with a modal ('moet'), the infinitive reunites at the clause end ('terugbellen').",
  },
  {
    id: "register-u-je",
    title: "Formal u vs Informal je",
    sub: "Imperative & possessive cues",
    labelA: "Formal customer copy",
    labelB: "Casual friend message",
    inputA: "Please confirm your reservation before Friday, sir.",
    inputB: "Hey, can you text me when you arrive at the cafe?",
    note:
      "Polite markers ('Please', 'sir') nudge MarianMT toward formal 'u/uw', while casual conversational cues select informal 'je/jij'.",
  },
];

export const PRACTICAL_SRT_SAMPLE = `1
00:00:01,200 --> 00:00:04,500
Welcome to the offline browser translation studio.

2
00:00:04,800 --> 00:00:08,100
Every subtitle cue runs locally in WebAssembly without uploading audio or text.

3
00:00:08,400 --> 00:00:11,900
Tomorrow morning our team in Utrecht will test the railway telemetry dashboard.

4
00:00:12,200 --> 00:00:15,600
Save your preferences before closing the application window.

5
00:00:16,000 --> 00:00:19,500
Check the release notes at https://webai.show before deploying.
`;

export const PRACTICAL_CSV_SAMPLE = `key,screen,max_chars,en_string
nav.home,header,18,Home
auth.signin,login,28,Sign in to your account
sync.offline,banner,72,"Offline mode is active, and your changes stay on this device."
cache.clear,settings,54,Clear cached model weights
export.tmx,toolbar,34,Export translation memory (TMX 1.4)
`;

export const PRACTICAL_JSON_SAMPLE = `{
  "nav": {
    "overview": "Overview",
    "release_notes": "Read the latest release notes"
  },
  "banner": {
    "privacy": "Your files are translated locally in the browser.",
    "offline_ready": "Cached weights initialize automatically on your next visit."
  },
  "actions": {
    "save_changes": "Save changes before leaving"
  }
}`;

export const PRACTICAL_TXT_SAMPLE =
  `Privacy-first Dutch localization keeps sensitive product documentation and legal notices entirely inside the visitor's browser.

Tomorrow morning the engineering team in Amsterdam will deploy the updated offline translation pipeline.

Users can export formula-safe CSV sheets, sanitized SubRip subtitles, and standards-compliant TMX 1.4 translation memories.`;

export const PRACTICAL_GLOSSARY_SAMPLE = `browser => browser
WebAssembly => WebAssembly
offline => offline
Utrecht => Utrecht
Amsterdam => Amsterdam
save => opslaan
translation => vertaling`;

export const WILD_STRESS_PROBES = [
  {
    id: "long-512",
    title: ">512-Token Truncation Check",
    category: "Context Cap",
    metricLabel: "Unsplit vs segmented",
    labelA: "Unsplit >512-token block (triggers positional cap)",
    labelB: "Short 2-sentence slice (clean window)",
    inputA: Array.from(
      { length: 36 },
      (_, i) =>
        `Item ${
          i + 1
        }: The municipal water board monitors canal levels across Amsterdam and Utrecht every morning.`,
    ).join(" "),
    inputB:
      "Item 1: The municipal water board monitors canal levels across Amsterdam and Utrecht every morning. Item 36: All floodgates remain nominal.",
    note:
      "MarianMT uses static 512-position sinusoidal embeddings: feeding >512 tokens unsplit exceeds the positional window and induces repetition/truncation, whereas sentence splitting keeps every chunk well under 512.",
  },
  {
    id: "compound-splits",
    title: "Compound Noun Splits",
    category: "Morphology",
    metricLabel: "Closed vs hyphenated",
    labelA: "Dense English noun stack",
    labelB: "Decomposed phrase",
    inputA: "The railway traffic control center approved the winter maintenance budget.",
    inputB: "The center for railway traffic control approved the budget for winter maintenance.",
    note:
      "Measures whether OPUS-MT EN→NL fuses multi-noun stacks into a single Dutch compound (spoorwegverkeersleiding) or leaves analytical prepositional splits.",
  },
  {
    id: "false-friends",
    title: "English–Dutch False Friends",
    category: "Semantics",
    metricLabel: "Lexical traps",
    labelA: "False-friend trap sentence",
    labelB: "Unambiguous paraphrase",
    inputA: "Eventually, the brave engineer became the director of the large fabric factory.",
    inputB: "In the end, the courageous engineer became the manager of the large textile plant.",
    note:
      "Tests cognate traps: 'eventually'≠eventueel ('uiteindelijk'), 'brave'≠braaf ('dapper'), 'fabric'≠fabriek ('stof').",
  },
  {
    id: "code-url-parity",
    title: "Code, URLs & Numeric Parity",
    category: "Markup",
    metricLabel: "Token preservation",
    labelA: "URL + CLI command + flags",
    labelB: "Prose with decimals & dates",
    inputA:
      "Check https://example.org/docs?v=2 before running npm test -- --watch in your terminal.",
    inputB: "On 2026-11-29 the sensor logged 98.4% uptime and 12.5 ms latency across 3 nodes.",
    note:
      "Audits whether SentencePiece subword splits preserve URLs, CLI flags, ISO dates, and decimal numbers intact.",
  },
  {
    id: "v2-separable",
    title: "V2 Inversion & Separable Verbs",
    category: "Syntax",
    metricLabel: "Word order shift",
    labelA: "Fronted adverbial + phrasal verb",
    labelB: "Simple subject-first order",
    inputA: "Tomorrow morning I will pick up the new bicycle and call my colleague back.",
    inputB: "I will pick up the new bicycle and call my colleague back tomorrow morning.",
    note:
      "Probes Dutch V2 inversion after fronted time expressions and clause-final placement of separable verb prefixes (op, terug).",
  },
  {
    id: "diaeresis-ij",
    title: "Trema (ë/ï), ij & Register",
    category: "Orthography",
    metricLabel: "Diacritics + u/je",
    labelA: "Formal notice with trema words",
    labelB: "Informal conversational phrasing",
    inputA:
      "Please note that flights to Belgium and skiing holidays require updated medical insurance.",
    inputB: "Hey, are you joining our skiing trip through Belgium next weekend?",
    note:
      "Verifies preservation of Dutch diaeresis/trema vowels (België, skiën, bacteriën), ij digraphs, and formal 'u' vs informal 'je' selection.",
  },
];

export const MULTI_MODEL_PRESETS = [
  {
    id: "ux-action",
    title: "UI Settings & Privacy",
    sub: "Local storage copy",
    text:
      "Save your changes before leaving this page. Your preferences remain stored locally on this device.",
  },
  {
    id: "utrecht-v2",
    title: "Travel & Separable Verb",
    sub: "V2 · Utrecht · ophalen",
    text: "Tomorrow morning I will pick up the bicycle at the station in Utrecht before 09:30.",
  },
  {
    id: "belgium-trema",
    title: "Science & Trema Orthography",
    sub: "België · bacteriën",
    text:
      "In Belgium and the Netherlands, researchers published 14 new studies on bacteria and marine biology in 2025.",
  },
  {
    id: "rail-schedule",
    title: "Rail Maintenance Notice",
    sub: "Numeric parity · 45 min",
    text:
      "The railway traffic control center announced a 45 minute maintenance window on Sunday evening.",
  },
  {
    id: "release-notes",
    title: "Software Release SLA",
    sub: "99.9% · 3 steps",
    text:
      "Version 2.4 reduces offline startup latency by 35 percent while maintaining 99.9 percent availability.",
  },
];
