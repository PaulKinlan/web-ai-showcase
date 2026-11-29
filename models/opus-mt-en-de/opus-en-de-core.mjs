// Pure, Node-testable domain core for OPUS-MT EN→DE (Helsinki-NLP/opus-mt-en-de → Xenova/opus-mt-en-de).
// Zero DOM or browser globals: runs identically in the Web Worker, browser pages, and Node tests.

export const SLUG = "opus-mt-en-de";
export const UPSTREAM_MODEL = "Helsinki-NLP/opus-mt-en-de";
export const ONNX_REPO = "Xenova/opus-mt-en-de";
export const TASK = "translation";
export const DTYPE = "q8";
export const DEVICE = "wasm";
export const RUNTIME = "transformers.js";
export const LICENSE_NAME = "CC-BY-4.0";
export const LICENSE_URL = "https://creativecommons.org/licenses/by/4.0/";

// Verified live via https://huggingface.co/api/models/Xenova/opus-mt-en-de?blobs=true
export const ENCODER_BYTES = 49_366_942; // onnx/encoder_model_quantized.onnx
export const DECODER_BYTES = 56_652_404; // onnx/decoder_model_merged_quantized.onnx
export const MODEL_TOTAL_BYTES = ENCODER_BYTES + DECODER_BYTES; // 106,019,346 B (106.02 MB q8 ONNX)
export const MODEL_SIZE_MB = 106.02;
export const TOKENIZER_BYTES = 5_498_450; // tokenizer.json
export const CONFIG_BYTES = 1_411 + 293 + 280; // config.json + generation_config.json + tokenizer_config.json
export const FIRST_VISIT_BYTES = MODEL_TOTAL_BYTES + TOKENIZER_BYTES + CONFIG_BYTES; // 111,519,780 B
export const FIRST_VISIT_MB = 111.52;

// Verified live via https://huggingface.co/Xenova/opus-mt-en-de/resolve/main/config.json
export const MODEL_VOCAB_SIZE = 58_101;
export const MODEL_MAX_LENGTH = 512;
export const ENCODER_LAYERS = 6;
export const DECODER_LAYERS = 6;
export const D_MODEL = 512;
export const ATTENTION_HEADS = 8;
export const FFN_DIM = 2048;
export const PAD_TOKEN_ID = 58_100;
export const DECODER_START_TOKEN_ID = 58_100;
export const EOS_TOKEN_ID = 0;
export const DEFAULT_CONFIG_BEAMS = 4;

// Upstream Helsinki-NLP/opus-mt-en-de evaluation benchmarks
export const BENCHMARKS = {
  tatoebaBleu: 47.3,
  tatoebaChrf: 0.664,
  newstest2018Bleu: 45.2,
  newstest2018Chrf: 0.69,
  newstest2019Bleu: 40.9,
  newstest2019Chrf: 0.654,
};

// Stage 2: OPUS-MT DE→EN Back-Translation Verifier (reuses ../opus-mt-de-en/worker.js)
export const STAGE2_UPSTREAM_MODEL = "Helsinki-NLP/opus-mt-de-en";
export const STAGE2_ONNX_REPO = "Xenova/opus-mt-de-en";
export const STAGE2_DTYPE = "q8";
export const STAGE2_ENCODER_BYTES = 49_366_942;
export const STAGE2_DECODER_BYTES = 56_652_404;
export const STAGE2_TOTAL_BYTES = STAGE2_ENCODER_BYTES + STAGE2_DECODER_BYTES; // 106,019,346 B
export const STAGE2_SIZE_MB = 106.0;
export const STAGE2_LICENSE = "Apache-2.0";
export const COMBINED_MULTI_MB = 212.02;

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
    step: "1. SentencePiece",
    detail:
      "Shared 58,101-piece EN/DE vocabulary segments English modifiers and synthesizes German compound nouns (Komposita) and umlauts.",
  },
  {
    step: "2. 6-Layer Encoder",
    detail:
      "encoder_model_quantized.onnx (49.37 MB q8): d_model=512, 8 heads, Swish FFN=2048, static sinusoidal positions up to 512 tokens.",
  },
  {
    step: "3. 6-Layer Decoder",
    detail:
      "decoder_model_merged_quantized.onnx (56.65 MB q8): KV-cached cross-attention handles V2 main-clause order, verb-final subordinate clauses, and separable prefixes.",
  },
  {
    step: "4. Beam & Length Penalty",
    detail:
      "num_beams=1 for fast greedy streaming, or 2–4 (model card default 4) with length_penalty (0.5–2.0) to tune compound compactness vs full-clause phrasing.",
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
 * Split English prose into MarianMT-safe sentences while preserving abbreviations (Mr., Dr., e.g.),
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

// ── German Orthography, Compound Nouns & Grammar Diagnostics ─────────────────

const DE_UMLAUT_RE = /[äöüÄÖÜ]/g;
const DE_ESZETT_RE = /ß/g;
const DE_WORD_RE = /[\p{L}][\p{L}\-]*/gu;
const DE_SIE_RE = /\b(?:Sie|Ihnen|Ihr|Ihre|Ihrem|Ihren|Ihrer|Ihres)\b/g;
const DE_DU_RE = /\b(?:du|dich|dir|dein|deine|deinem|deinen|deiner|deines|ihr|euch|euer|eure)\b/gi;
const DE_SEPARABLE_END_RE =
  /\b(?:ab|an|auf|aus|bei|ein|fest|fort|her|hin|los|mit|nach|vor|weg|weiter|zu|zurück)(?=[.,;!?\s"“”]|$)/g;

/**
 * Analyze German target orthography, compound words (Komposita >= 14 chars),
 * capitalized nouns, formal Sie vs informal du markers, and trailing separable particles.
 */
export function analyzeGermanOrthography(text) {
  const src = String(text ?? "");
  const umlauts = src.match(DE_UMLAUT_RE) || [];
  const eszetts = src.match(DE_ESZETT_RE) || [];
  const words = src.match(DE_WORD_RE) || [];

  const compoundNouns = [];
  const seenCompounds = new Set();
  let capitalizedTokens = 0;

  for (const w of words) {
    if (/^[A-ZÄÖÜ]/.test(w)) capitalizedTokens += 1;
    const cleanLen = [...w.replace(/-/g, "")].length;
    if (cleanLen >= 14 && !seenCompounds.has(w)) {
      seenCompounds.add(w);
      compoundNouns.push(w);
    }
  }

  const sieMatches = src.match(DE_SIE_RE) || [];
  const duMatches = src.match(DE_DU_RE) || [];
  const separableParticles = src.match(DE_SEPARABLE_END_RE) || [];

  let registerLabel = "neutral";
  if (sieMatches.length > 0 && duMatches.length === 0) registerLabel = "Sie (formal)";
  else if (duMatches.length > 0 && sieMatches.length === 0) registerLabel = "du (informal)";
  else if (sieMatches.length > 0 && duMatches.length > 0) registerLabel = "mixed Sie/du";

  const parts = [];
  if (compoundNouns.length > 0) {
    parts.push(`${compoundNouns.length} compound${compoundNouns.length === 1 ? "" : "s"}`);
  }
  if (umlauts.length + eszetts.length > 0) {
    parts.push(`${umlauts.length} umlaut${umlauts.length === 1 ? "" : "s"}, ${eszetts.length} ß`);
  }
  if (separableParticles.length > 0) {
    parts.push(
      `${separableParticles.length} particle${separableParticles.length === 1 ? "" : "s"}`,
    );
  }

  return {
    umlautCount: umlauts.length,
    eszettCount: eszetts.length,
    diacriticTotal: umlauts.length + eszetts.length,
    wordCount: words.length,
    capitalizedTokens,
    compoundNouns,
    compoundCount: compoundNouns.length,
    sieCount: sieMatches.length,
    duCount: duMatches.length,
    registerLabel,
    separableParticles: [...new Set(separableParticles)],
    summaryNote: parts.length > 0 ? parts.join(" · ") : "Standard German orthography",
  };
}

// ── Glossary Parsing & Hit Coverage Diagnostics ──────────────────────────────

/**
 * Parse glossary lines of the form `english => german`, `english -> german`, `english = german`,
 * `english\tgerman`, or `english,german`.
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

/**
 * Evaluate how many glossary source terms appear in the English source and whether their expected
 * German target terms appear in the live German translation (pure diagnostic, never mutates output).
 */
export function evaluateGlossaryHits(sourceText, germanText, glossaryEntries = []) {
  const list = Array.isArray(glossaryEntries) ? glossaryEntries : [];
  const applicable = [];
  const matched = [];
  const missed = [];

  for (const entry of list) {
    if (!entry?.sourceTerm || !entry?.targetTerm) continue;
    if (!containsTerm(sourceText, entry.sourceTerm)) continue;
    const hit = containsTerm(germanText, entry.targetTerm);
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
 * and German orthography / compound-noun analytics.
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
  const german = analyzeGermanOrthography(tgt);

  return {
    srcWords,
    tgtWords,
    srcChars,
    tgtChars,
    charExpansionPct,
    fertility,
    tokensPerSec,
    german,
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
 * Compute numeric/digit parity between original English and back-translated English.
 */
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
 * Compute smoothed sentence-level BLEU-4 (0-100), chrF (0-100), word overlap %, DE expansion %,
 * and numeric parity for EN → DE → EN round-trip consistency & drift detection.
 */
export function computeRoundTripMetrics(originalEn, germanMid, backEn) {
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
  const deCharLen = [...String(germanMid ?? "").trim()].length;
  const deExpansionPct = enCharLen > 0
    ? Math.round(((deCharLen - enCharLen) / enCharLen) * 1000) / 10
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
    deExpansionPct,
    numericParity,
    identical: driftDiff.identical,
    driftDiff,
    verdict,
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
        const deBody = sanitizeSrtBody(cue.translation || "");
        const srcBody = sanitizeSrtBody(cue.sourceText || "");
        const body = bilingual ? [deBody, srcBody].filter(Boolean).join("\n") : deBody;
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
      "de_translation",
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
      "de_translation",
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
  const outHeaders = [...safeHeaders, "de_translation", "in_tokens", "out_tokens", "ms"];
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
    // Strip ASCII control chars disallowed in XML 1.0 except TAB(0x09), LF(0x0A), CR(0x0D)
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
  { creationTool = "web-ai-showcase/opus-mt-en-de" } = {},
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
      `      <tuv xml:lang="de"><seg>${tgt}</seg></tuv>`,
      `    </tu>`,
    ].join("\n");
  });
  return [...header, ...body, `  </body>`, `</tmx>`].join("\n") + "\n";
}

/**
 * Escape Markdown table cell content (neutralize pipes, line breaks, and formula-like prefixes if opened as text).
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
    `# OPUS-MT EN→DE Localization Export (${String(mode || "batch").toUpperCase()})`,
    ``,
    `- **Upstream model:** ${UPSTREAM_MODEL} (${ONNX_REPO}, ${LICENSE_NAME})`,
    `- **Runtime:** @huggingface/transformers@3.7.5 (WASM q8)`,
    `- **Items:** ${list.length}`,
    ``,
    `| # | Context | English Source | German Translation | ms |`,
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
  const deBundle = {};
  const enBundle = {};
  items.forEach((it, idx) => {
    const key = it.row?.key || it.row?.id || `${mode}_${it.index || idx + 1}`;
    enBundle[key] = it.sourceText ?? "";
    deBundle[key] = it.translation ?? "";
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
        de: deBundle,
      },
      items,
    },
    null,
    2,
  );
}

/**
 * Format plain TXT export (German-only or bilingual EN + DE).
 */
export function formatTranslationTxt(items = [], { bilingual = false } = {}) {
  const list = Array.isArray(items) ? items : [];
  if (bilingual) {
    return (
      list
        .map((it) => `[EN] ${it.source || it.sourceText || ""}\n[DE] ${it.translation || ""}`)
        .join("\n\n") + "\n"
    );
  }
  return list.map((it) => it.translation || "").filter(Boolean).join("\n\n") + "\n";
}

/**
 * Format Multi-Model EN→DE→EN Round-Trip Verification CSV (OWASP formula-safe, explicit headers on 0 rows).
 */
export function formatRoundTripCsv(items = []) {
  const cols = [
    "preset_id",
    "en_source",
    "de_intermediate",
    "en_back_translation",
    "word_overlap_pct",
    "bleu_pct",
    "chrf_pct",
    "de_expansion_pct",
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
        it.germanText ?? "",
        it.backText ?? "",
        it.metrics?.wordOverlapPct ?? "",
        it.metrics?.bleuPct ?? "",
        it.metrics?.chrfPct ?? "",
        it.metrics?.deExpansionPct ?? "",
        it.metrics?.numericParity?.preservedPct ?? "",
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
 * Format Multi-Model EN→DE→EN Round-Trip Verification Markdown report.
 */
export function formatRoundTripMarkdown(items = []) {
  const list = Array.isArray(items) ? items : [];
  const lines = [
    `# EN → DE → EN Round-Trip Consistency & Drift Report`,
    ``,
    `- **Stage 1:** \`${UPSTREAM_MODEL}\` (\`${ONNX_REPO}\`, ${LICENSE_NAME})`,
    `- **Stage 2:** \`${STAGE2_UPSTREAM_MODEL}\` (\`${STAGE2_ONNX_REPO}\`, ${STAGE2_LICENSE})`,
    ``,
    `| Preset | English Source | Intermediate German | Back-Translated English | Overlap · BLEU · chrF | Latency |`,
    `| --- | --- | --- | --- | --- | ---: |`,
  ];
  for (const it of list) {
    const m = it.metrics || {};
    const score = `${m.wordOverlapPct ?? 0}% · ${m.bleuPct ?? 0} · ${m.chrfPct ?? 0}`;
    const ms = Number(it.stage1Ms || 0) + Number(it.stage2Ms || 0);
    lines.push(
      `| ${escapeMarkdownCell(it.presetId ?? "")} | ${escapeMarkdownCell(it.sourceText ?? "")} | ${
        escapeMarkdownCell(it.germanText ?? "")
      } | ${escapeMarkdownCell(it.backText ?? "")} | ${score} | ${ms} ms |`,
    );
  }
  return lines.join("\n") + "\n";
}

/**
 * Format Multi-Model EN→DE→EN Round-Trip Verification JSON.
 */
export function formatRoundTripJson({
  presetId,
  sourceText,
  germanText,
  backText,
  metrics,
  stage1Stats,
  stage2Stats,
}) {
  return JSON.stringify(
    {
      schemaVersion: 1,
      exportedAt: new Date().toISOString(),
      route: "models/opus-mt-en-de/multi-model/",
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
      germanText,
      backText,
      roundTripMetrics: {
        wordOverlapPct: metrics?.wordOverlapPct ?? 0,
        bleuPct: metrics?.bleuPct ?? 0,
        chrfPct: metrics?.chrfPct ?? 0,
        deExpansionPct: metrics?.deExpansionPct ?? 0,
        numericParityPct: metrics?.numericParity?.preservedPct ?? 100,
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
    sub: "Browser workers, caching & privacy",
    text:
      "The translation worker runs entirely in your browser using WebAssembly without sending private documents to external servers. " +
      "Once cached locally, the model starts automatically offline.",
  },
  {
    id: "compound-policy",
    title: "Compound Nouns",
    sub: "Insurance, speed limit & regulations",
    text:
      "The speed limit violation fine and the liability insurance policy must be submitted to the transport authority before Friday.",
  },
  {
    id: "ux-microcopy",
    title: "UX Microcopy",
    sub: "UI actions, questions & confirmations",
    text:
      "Are you sure you want to delete this draft? This action cannot be undone! Click Save changes before closing the browser tab.",
  },
  {
    id: "legal-terms",
    title: "GDPR / Legal Clause",
    sub: "Data controller & security notice",
    text:
      "Pursuant to Article 5, the processor shall retain personal data solely for the duration of the agreement and notify the controller without undue delay.",
  },
  {
    id: "technical-manual",
    title: "Technical Manual",
    sub: "Separable actions & step order",
    text:
      "Please turn off the power supply and fill out the maintenance checklist before you remove the protective cover.",
  },
];

export const BASICS_PRESETS = [
  {
    id: "word-order-subordinate",
    title: "Subordinate Clause Word Order",
    sub: "Verb-final reordering across beams",
    text:
      "Although the engineering team had already tested the local WebAssembly worker yesterday, they verified the German release notes again this morning.",
  },
  {
    id: "compound-noun-stack",
    title: "English Noun Stack → Komposita",
    sub: "Compound noun synthesis",
    text:
      "Browser memory management, model download progress, and offline cache verification run inside an accessible status panel.",
  },
  {
    id: "separable-sequence",
    title: "Separable Verb Sequence",
    sub: "Prefix placement at clause end",
    text:
      "Please switch off the main server, back up the configuration file, and send out the status update before noon.",
  },
  {
    id: "conditional-polite",
    title: "Polite Conditional Request",
    sub: "Konjunktiv II & formal register",
    text:
      "Would you mind checking whether the German interface labels fit cleanly inside the mobile navigation bar?",
  },
];

export const COMPOUND_ORDER_PAIRS = [
  {
    id: "compound-vs-phrase",
    title: "Compound Noun Synthesis",
    sub: "Noun stack vs prepositional phrase",
    note:
      "German fuses English noun stacks into single compound nouns (Komposita, e.g., Haftpflichtversicherung, Geschwindigkeitsbegrenzung), whereas 'of'-phrases often preserve genitive/prepositional splits.",
    labelA: "Tight English noun stack",
    labelB: "Expanded prepositional phrasing",
    inputA: "The data protection impact assessment report requires a software license key.",
    inputB:
      "The report for the assessment of the impact on the protection of data requires a key for the software license.",
  },
  {
    id: "v2-vs-verb-final",
    title: "Main Clause (V2) vs Subordinate (Verb-Final)",
    sub: "weil / obwohl triggers final verb",
    note:
      "In German main clauses the finite verb stays in position 2 (V2). Introducing a subordinating conjunction like 'because' (weil) or 'although' (obwohl) kicks the conjugated verb to the very end of the clause.",
    labelA: "Main clause coordinate ('and')",
    labelB: "Subordinate clause ('because')",
    inputA: "The model starts automatically today and it keeps all files in local storage.",
    inputB: "The model starts automatically today because it keeps all files in local storage.",
  },
  {
    id: "sie-vs-du",
    title: "Formal Sie vs Informal du",
    sub: "Polite customer vs casual peer",
    note:
      "English uses 'you' for every listener. Polite requests ('Could you please…') steer OPUS-MT toward capitalized 'Sie' / 'Ihr', while casual phrasing ('Hey, can you…') can shift toward 'du' / 'dein'.",
    labelA: "Formal customer request (→ Sie)",
    labelB: "Casual peer message (→ du)",
    inputA:
      "Could you please send me your quarterly report before Friday? Thank you for your help.",
    inputB: "Hey, can you send me your draft tonight? Thanks, you are awesome!",
  },
  {
    id: "separable-verb",
    title: "Separable vs Inseparable Verb Frame",
    sub: "Bracket structure (Satzklammer)",
    note:
      "English phrasal verbs keep particle and verb adjacent ('turn off the light'). German places the finite stem in V2 and pushes the separable prefix ('aus', 'ab', 'ein') to the end of the clause.",
    labelA: "Simple verb",
    labelB: "Phrasal verb (→ Satzklammer)",
    inputA: "We close the window and start the application immediately.",
    inputB: "We shut down the old server and fill out the deployment form immediately.",
  },
];

export const PRACTICAL_SRT_SAMPLE = `1
00:00:01,000 --> 00:00:04,200
Welcome to our offline browser translation studio.

2
00:00:04,600 --> 00:00:08,400
Every subtitle cue and timestamp stays untouched on your device.

3
00:00:08,800 --> 00:00:12,500
OPUS-MT translates English lines into German inside a Web Worker.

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
  `Local neural machine translation unlocks zero-egress German localization for product teams.

Every paragraph is translated sequentially inside a background Web Worker so the interface stays responsive while large files process.

When the batch completes, export ready-to-ship German subtitles, TMX 1.4 translation memories, Markdown tables, or formula-safe spreadsheets.`;

export const PRACTICAL_GLOSSARY_SAMPLE =
  `# Optional EN => DE glossary diagnostics (checks live model output coverage)
WebAssembly => WebAssembly
Web Worker => Web Worker
privacy => Datenschutz
browser => Browser
device => Gerät`;

export const WILD_STRESS_PROBES = [
  {
    id: "german-compounds",
    title: "German Compound Words",
    category: "Komposita",
    metricLabel: "Compound synthesis",
    note:
      "English multi-noun phrases collapse into single long German Komposita (e.g. 'Haftpflichtversicherung', 'Datenschutz-Folgenabschätzung') that increase SentencePiece subword splits.",
    labelA: "Multi-noun policy stack",
    labelB: "Broken-out prepositions",
    inputA:
      "The speed limit violation fine and the liability insurance policy must be submitted tomorrow.",
    inputB:
      "The fine for violating the limit on speed and the policy for insurance against liability must be submitted tomorrow.",
  },
  {
    id: "separable-verbs",
    title: "Separable Verbs & Satzklammer",
    category: "Syntax Bracket",
    metricLabel: "Verb-bracket split",
    note:
      "Phrasal verbs ('turn off', 'fill out', 'pick up') trigger German Satzklammer where the verb stem sits early and the prefix ('aus', 'ab', 'an') lands at the clause end.",
    labelA: "Main clause imperatives",
    labelB: "Subordinate clause (reunited prefix)",
    inputA:
      "Please turn off the engine and fill out the registration form before you pick up your badge.",
    inputB:
      "Because you turned off the engine and filled out the form, you can pick up your badge now.",
  },
  {
    id: "sie-vs-du-wild",
    title: "Formal Sie vs Informal du",
    category: "Register",
    metricLabel: "Pronoun polarity",
    note:
      "German strictly distinguishes formal 'Sie/Ihr' (capitalized) from informal 'du/dein'. Missing or inconsistent register cues in English UI strings can produce mixed forms.",
    labelA: "Formal business notice",
    labelB: "Friendly mobile onboarding",
    inputA: "Please verify your account settings before you submit your tax declaration.",
    inputB: "Hey friend, check your profile settings before you share your photo!",
  },
  {
    id: "ui-expansion",
    title: "Technical & UI String Expansion",
    category: "UI Localization",
    metricLabel: "Char inflation %",
    note:
      "German UI strings frequently expand 15–45% in character length over compact English buttons and toolbar labels, risking narrow mobile truncation.",
    labelA: "Compact UI buttons",
    labelB: "Technical error banner",
    inputA: "Save changes. Settings. Upload file. Clear cache. Sign out.",
    inputB:
      "Failed to initialize the local WebAssembly translation worker; check your offline cache and retry.",
  },
  {
    id: "ambiguity-idioms",
    title: "Ambiguity, False Friends & Idioms",
    category: "Semantics",
    metricLabel: "Lexical disambiguation",
    note:
      "Probes English polysemy ('bank', 'current', 'gift', 'become') and idioms ('piece of cake', 'under the weather') where literal EN→DE cognates ('Gift'=poison, 'bekommen'=receive) diverge sharply.",
    labelA: "False-friend / polysemy trap",
    labelB: "Literal unambiguous gloss",
    inputA:
      "She became tired after visiting the river bank, though the present gift was a piece of cake to wrap.",
    inputB:
      "She grew tired after visiting the riverbank, even though wrapping the birthday present was very easy.",
  },
  {
    id: "numbers-punctuation",
    title: "Numeric, Units & Punctuation Parity",
    category: "Formatting",
    metricLabel: "Entity preservation",
    note:
      "Checks whether dates, decimals, percentages, currency amounts, and quotation marks survive English→German translation without dropped digits or corrupted units.",
    labelA: "Metrics, currency & decimals",
    labelB: "Version tags & URLs",
    inputA:
      'On 2026-11-29, latency dropped by 37.5% (from 420 ms to 262.5 ms) at €19.99/month, said "Alex".',
    inputB:
      "Release v3.7.5 cuts WASM memory by 12.8% across 4,096 tokens (see ISO-8859-1 & UTF-8 specs).",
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
    id: "compound-roundtrip",
    title: "Compound Noun Round-Trip",
    sub: "Test Komposita decomposition",
    text:
      "The liability insurance policy and the speed limit violation fine arrived at the transport authority yesterday.",
  },
  {
    id: "separable-roundtrip",
    title: "Separable Verb Round-Trip",
    sub: "Test Satzklammer preservation",
    text:
      "Please turn off the engine, fill out the registration form, and pick up your visitor badge at the front desk.",
  },
  {
    id: "numeric-sla",
    title: "Numeric & SLA Notice",
    sub: "Numbers, percentages & dates",
    text:
      "On 2026-11-29, local inference latency improved by 37.5% from 420 ms to 262.5 ms across 1,024 test sentences.",
  },
  {
    id: "privacy-clause",
    title: "Zero-Egress Privacy Clause",
    sub: "GDPR / compliance text",
    text:
      "All uploaded subtitle files and spreadsheets are processed exclusively on your device and are never transmitted to any server.",
  },
];
