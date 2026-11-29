// Pure, Node-testable domain core for OPUS-MT DA→EN (Helsinki-NLP/opus-mt-da-en → Xenova/opus-mt-da-en).
// Zero DOM or browser globals: runs identically in the Web Worker, browser pages, and Node unit tests.

export const SLUG = "opus-mt-da-en";
export const UPSTREAM_MODEL = "Helsinki-NLP/opus-mt-da-en";
export const ONNX_REPO = "Xenova/opus-mt-da-en";
export const TASK = "translation";
export const DTYPE = "q8";
export const DEVICE = "wasm";
export const RUNTIME = "transformers.js";
export const LICENSE_NAME = "Apache-2.0";
export const LICENSE_URL = "https://www.apache.org/licenses/LICENSE-2.0";

// Verified live via https://huggingface.co/api/models/Xenova/opus-mt-da-en?blobs=true
// and live headless Chrome network capture on @huggingface/transformers@3.7.5 (dtype: "q8").
export const ENCODER_BYTES = 49_791_389; // onnx/encoder_model_quantized.onnx
export const DECODER_BYTES = 57_080_167; // onnx/decoder_model_merged_quantized.onnx
export const MODEL_TOTAL_BYTES = ENCODER_BYTES + DECODER_BYTES; // 106,871,556 B (106.87 MB q8 ONNX)
export const MODEL_SIZE_MB = 106.87;
export const TOKENIZER_BYTES = 5_685_484; // tokenizer.json
export const CONFIG_BYTES = 1_376 + 293 + 280; // config.json + generation_config.json + tokenizer_config.json
export const FIRST_VISIT_BYTES = MODEL_TOTAL_BYTES + TOKENIZER_BYTES + CONFIG_BYTES; // 112,558,989 B
export const FIRST_VISIT_MB = 112.56;

// Verified live via https://huggingface.co/Xenova/opus-mt-da-en/resolve/main/config.json
export const MODEL_VOCAB_SIZE = 58_930;
export const MODEL_MAX_LENGTH = 512;
export const ENCODER_LAYERS = 6;
export const DECODER_LAYERS = 6;
export const D_MODEL = 512;
export const ATTENTION_HEADS = 8;
export const FFN_DIM = 2048;
export const PAD_TOKEN_ID = 58_929;
export const DECODER_START_TOKEN_ID = 58_929;
export const EOS_TOKEN_ID = 0;
export const DEFAULT_CONFIG_BEAMS = 4;

// Upstream Helsinki-NLP/opus-mt-da-en evaluation benchmarks (OPUS-2019-12-18)
export const BENCHMARKS = {
  tatoebaBleu: 63.6,
  tatoebaChrf: 0.769,
};

// Stage 2: Multilingual E5 Small Cross-Lingual Semantic Verifier (reuses ../multilingual-e5-small/worker.js)
// Verified live via https://huggingface.co/api/models/Xenova/multilingual-e5-small?blobs=true
export const STAGE2_UPSTREAM_MODEL = "intfloat/multilingual-e5-small";
export const STAGE2_ONNX_REPO = "Xenova/multilingual-e5-small";
export const STAGE2_DTYPE = "q8";
export const STAGE2_ONNX_BYTES = 118_308_185; // onnx/model_quantized.onnx
export const STAGE2_SIZE_MB = 118.31;
export const STAGE2_TOKENIZER_BYTES = 17_082_730; // tokenizer.json
export const STAGE2_FIRST_VISIT_MB = 135.39;
export const STAGE2_LICENSE = "MIT";
export const STAGE2_EMBED_DIM = 384;
export const COMBINED_MULTI_MB = 225.18; // 106.87 + 118.31 MB q8 ONNX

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
      "Shared 58,930-piece DA/EN vocabulary preserves Danish letters (æ ø å Æ Ø Å) and segments long compound nouns (▁Special·læg·e·praksis…) without OOV fallback.",
  },
  {
    step: "2. 6-Layer Encoder",
    detail:
      "encoder_model_quantized.onnx (49.79 MB q8): d_model=512, 8 heads, Swish FFN=2048, static sinusoidal positions up to 512 tokens.",
  },
  {
    step: "3. 6-Layer Decoder",
    detail:
      "decoder_model_merged_quantized.onnx (57.08 MB q8): KV-cached cross-attention resolves Danish V2 word order and postnominal definites (-et, -en, -ene).",
  },
  {
    step: "4. Beam & Length Penalty",
    detail:
      "num_beams=1 for fast greedy TextStreamer output, or 2–4 (config default 4) with length_penalty (0.5–2.0) to balance concise vs expanded phrasing.",
  },
];

// ── Danish Sentence Splitter ─────────────────────────────────────────────────

const DA_ABBREVIATIONS = new Set([
  "f.eks",
  "bl.a",
  "dvs",
  "ca",
  "kl",
  "hr",
  "fr",
  "dr",
  "prof",
  "osv",
  "kr",
  "mio",
  "mia",
  "m.m",
  "m.fl",
  "o.l",
  "nr",
  "jf",
  "pga",
  "iflg",
  "evt",
  "inkl",
  "ekskl",
  "vedr",
  "tlf",
  "st",
  "th",
  "tv",
  "a/s",
  "aps",
  "jan",
  "feb",
  "mar",
  "apr",
  "jun",
  "jul",
  "aug",
  "sep",
  "okt",
  "nov",
  "dec",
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
 * Split Danish prose into MarianMT-safe sentences while preserving Danish abbreviations
 * (f.eks., bl.a., dvs., ca., kl., kr., osv., Hr., Dr.), initials, ordinal/decimal numbers, and quotes.
 */
export function splitDanishSentences(text, { maxChars = 260 } = {}) {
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
        const isOsvBoundary = lowerWord === "osv" && /^[\p{Lu}"'»“]/u.test(after);
        if ((DA_ABBREVIATIONS.has(lowerWord) || /^\p{Lu}$/u.test(lastWord)) && !isOsvBoundary) {
          continue;
        }
        // Danish ordinals ("den 29. november") or lowercase continuation after digits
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

// ── Danish Morphology, Diacritics (æ/ø/å), Compounds & Definites ─────────────

const DA_DIACRITIC_RE = /[æøåÆØÅ]/g;
const DA_WORD_RE = /[\p{L}][\p{L}'’\-]*/gu;
const DA_DEFINITE_SUFFIX_RE = /\b[\p{L}]{4,}(?:et|en|ene|erne|hed|heden|skab|skabet)\b/giu;
const DA_CURRENCY_RE =
  /(?:\b\d[\d.]*(?:,\d+)?\s*(?:kr\.?|DKK)\b|\b(?:kr\.?|DKK)\s*\d[\d.]*(?:,\d+)?\b)/gi;

/**
 * Analyze Danish source morphology: æ/ø/å diacritic count, long compound nouns (>=12 letters),
 * postnominal definite/nominal suffixes, and kr./DKK currency tokens.
 */
export function analyzeDanishMorphology(text) {
  const src = String(text ?? "");
  const diacritics = src.match(DA_DIACRITIC_RE) || [];
  const words = src.match(DA_WORD_RE) || [];
  const compounds = [];
  for (const w of words) {
    const clean = w.replace(/['’-]/g, "");
    if ([...clean].length >= 12) compounds.push(w);
  }
  const uniqueCompounds = [...new Set(compounds)];
  const definiteForms = src.match(DA_DEFINITE_SUFFIX_RE) || [];
  const currencyHits = src.match(DA_CURRENCY_RE) || [];

  const aeCount = (src.match(/[æÆ]/g) || []).length;
  const oeCount = (src.match(/[øØ]/g) || []).length;
  const aaCount = (src.match(/[åÅ]/g) || []).length;

  const parts = [];
  if (uniqueCompounds.length > 0) {
    parts.push(`${uniqueCompounds.length} compound${uniqueCompounds.length === 1 ? "" : "s"}`);
  }
  if (diacritics.length > 0) {
    parts.push(`${diacritics.length} æ/ø/å (æ:${aeCount} ø:${oeCount} å:${aaCount})`);
  }
  if (definiteForms.length > 0) {
    parts.push(`${definiteForms.length} suffixed noun${definiteForms.length === 1 ? "" : "s"}`);
  }
  if (currencyHits.length > 0) {
    parts.push(`${currencyHits.length} kr./DKK`);
  }

  return {
    diacriticCount: diacritics.length,
    aeCount,
    oeCount,
    aaCount,
    compoundCount: uniqueCompounds.length,
    compounds: uniqueCompounds,
    definiteCount: definiteForms.length,
    currencyCount: currencyHits.length,
    wordCount: words.length,
    summaryNote: parts.length > 0 ? parts.join(" · ") : "Standard Danish orthography",
  };
}

// ── Glossary Parsing & Hit Coverage Diagnostics ──────────────────────────────

/**
 * Parse glossary lines of the form `danish => english`, `danish -> english`, `danish = english`,
 * `danish\tenglish`, or `danish,english`.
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
 * Evaluate how many glossary source terms appear in the Danish source and whether their expected
 * English target terms appear in the live English translation (pure diagnostic, never mutates output).
 */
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

/**
 * Compute live source/target translation diagnostics including char delta %, SentencePiece fertility,
 * tok/s, and Danish morphology analytics.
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
  const danish = analyzeDanishMorphology(src);

  return {
    srcWords,
    tgtWords,
    srcChars,
    tgtChars,
    charExpansionPct,
    fertility,
    tokensPerSec,
    danish,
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

// ── Deterministic Word-Level LCS Diff, Numeric/Currency Parity & BLEU / chrF ──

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
  return String(tok ?? "").replace(/,/g, ".");
}

/**
 * Compute numeric/digit parity between Danish source and English translation,
 * treating Danish decimal commas (`149,50`, `37,5`) and English decimal points (`149.50`, `37.5`) as equivalent,
 * and flagging currency hallucinations (e.g. `kr.` rewritten to `$`).
 */
export function computeNumericParity(sourceDa, targetEn) {
  const src = String(sourceDa ?? "");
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
  const srcHadDkk = /\b(?:kr\.?|DKK|kroner)\b/i.test(src);
  const tgtHallucinatedUsd = srcHadDkk && /\$|\bUSD\b/i.test(tgt) &&
    !/\b(?:kr\.?|DKK|kroner)\b/i.test(tgt);
  return { expectedCount: total, matchedCount: matched, preservedPct, tgtHallucinatedUsd };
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
 * Grade a live English translation of a Danish false-friend / currency-trap sentence against its
 * look-alike English trap vs true meaning. Pure regex over real worker output.
 */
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
    const segs = splitDanishSentences(normalized, { maxChars: 240 });
    segs.forEach((s, idx) => {
      items.push({ index: String(idx + 1), metaSummary: `Sentence ${idx + 1}`, sourceText: s });
    });
  }

  if (items.length === 0) throw new Error("No Danish text lines found to translate.");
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

/**
 * Parse a localization `.json` payload (flat/nested key→Danish map, `{ locales: { da } }`,
 * or array of `{ key/id, da/da_string/text/source }`) into batch items.
 */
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
          entry.da ?? entry.da_string ?? entry.danish ?? entry.source ?? entry.text ?? "",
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
    const root = parsed.locales?.da && typeof parsed.locales.da === "object"
      ? parsed.locales.da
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
    throw new Error("No translatable Danish strings found in JSON.");
  }
  return items;
}

// ── Ragged-Safe RFC 4180 CSV/TSV Parser & OWASP Formula-Safe Exporters ───────

function scoreDanishColumn(header, values) {
  let score = 0;
  const h = String(header || "").trim().toLowerCase();
  if (
    /^(?:da|dan|dk|danish|dansk|da_string|da_text|source_da|tekst|sætning|besked|copy|message|title|description|body|text|label)$/
      .test(h)
  ) {
    score += 120;
  } else if (/danish|dansk|da_|_da|tekst|sætning|copy|text|label|desc|msg|prompt/.test(h)) {
    score += 70;
  }
  if (
    /^(?:id|key|sku|code|screen|max_chars|limit|price|url|status|date|priority|prioritet)$/.test(h)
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
    if (/[æøå]/i.test(v)) wordBonus += 18;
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
    const s = scoreDanishColumn(h, rows.map((r) => r[h]));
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
      "da_source",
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
      "da_source",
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

  const safeHeaders = Array.isArray(headers) && headers.length > 0 ? headers : ["da_string"];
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
  { creationTool = "web-ai-showcase/opus-mt-da-en" } = {},
) {
  const list = Array.isArray(items) ? items : [];
  const header = [
    `<?xml version="1.0" encoding="UTF-8"?>`,
    `<tmx version="1.4">`,
    `  <header creationtool="${
      escapeXml(creationTool)
    }" creationtoolversion="1.0" datatype="PlainText" segtype="sentence" adminlang="en" srclang="da" o-tmf="OPUS-MT">`,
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
      `      <tuv xml:lang="da"><seg>${src}</seg></tuv>`,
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
    `# OPUS-MT DA→EN Localization Export (${String(mode || "batch").toUpperCase()})`,
    ``,
    `- **Upstream model:** ${UPSTREAM_MODEL} (${ONNX_REPO}, ${LICENSE_NAME})`,
    `- **Runtime:** @huggingface/transformers@3.7.5 (WASM q8)`,
    `- **Items:** ${list.length}`,
    ``,
    `| # | Context | Danish Source | English Translation | ms |`,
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
  const daBundle = {};
  const enBundle = {};
  items.forEach((it, idx) => {
    const key = it.row?.key || it.row?.id || `${mode}_${it.index || idx + 1}`;
    daBundle[key] = it.sourceText ?? "";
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
        da: daBundle,
        en: enBundle,
      },
      items,
    },
    null,
    2,
  );
}

/**
 * Format plain TXT export (English-only or bilingual DA + EN).
 */
export function formatTranslationTxt(items = [], { bilingual = false } = {}) {
  const list = Array.isArray(items) ? items : [];
  if (bilingual) {
    return (
      list
        .map((it) => `[DA] ${it.source || it.sourceText || ""}\n[EN] ${it.translation || ""}`)
        .join("\n\n") + "\n"
    );
  }
  return list.map((it) => it.translation || "").filter(Boolean).join("\n\n") + "\n";
}

/**
 * Format Multi-Model DA→EN + Multilingual-E5 Cross-Lingual Semantic Check CSV (OWASP formula-safe).
 */
export function formatSemanticAuditCsv(items = []) {
  const cols = [
    "preset_id",
    "da_source",
    "en_translation",
    "cross_lingual_cosine",
    "rank_among_candidates",
    "margin_over_next_distractor",
    "numeric_parity_pct",
    "currency_hallucination",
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
        it.crossLingualCos != null ? Number(it.crossLingualCos).toFixed(4) : "",
        it.rank ?? "",
        it.marginOverDistractor != null ? Number(it.marginOverDistractor).toFixed(4) : "",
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

/**
 * Format Multi-Model DA→EN + Multilingual-E5 Semantic Check Markdown report.
 */
export function formatSemanticAuditMarkdown(items = []) {
  const list = Array.isArray(items) ? items : [];
  const lines = [
    `# DA → EN Translation + Multilingual-E5 Cross-Lingual Semantic Back-Check`,
    ``,
    `- **Stage 1:** \`${UPSTREAM_MODEL}\` (\`${ONNX_REPO}\`, ${LICENSE_NAME})`,
    `- **Stage 2:** \`${STAGE2_UPSTREAM_MODEL}\` (\`${STAGE2_ONNX_REPO}\`, ${STAGE2_LICENSE})`,
    ``,
    `| Preset | Danish Source | English Translation | E5 cos(DA, EN) | Rank · Margin | Latency |`,
    `| --- | --- | --- | ---: | --- | ---: |`,
  ];
  for (const it of list) {
    const cosCell = it.crossLingualCos != null ? Number(it.crossLingualCos).toFixed(4) : "—";
    const rankCell = it.rank != null
      ? `#${it.rank} (${
        it.marginOverDistractor != null
          ? `${it.marginOverDistractor >= 0 ? "+" : ""}${
            Number(it.marginOverDistractor).toFixed(4)
          }`
          : "—"
      })`
      : "—";
    const ms = Number(it.stage1Ms || 0) + Number(it.stage2Ms || 0);
    lines.push(
      `| ${escapeMarkdownCell(it.presetId ?? "")} | ${escapeMarkdownCell(it.sourceText ?? "")} | ${
        escapeMarkdownCell(it.translation ?? "")
      } | ${cosCell} | ${escapeMarkdownCell(rankCell)} | ${ms} ms |`,
    );
  }
  return lines.join("\n") + "\n";
}

/**
 * Format Multi-Model DA→EN + Multilingual-E5 Semantic Check JSON (uses upstreamModel: on both stages).
 */
export function formatSemanticAuditJson({
  presetId,
  sourceText,
  translation,
  crossLingualCos,
  rank,
  marginOverDistractor,
  rankedCandidates,
  queryVectorPreview,
  numericParity,
  stage1Stats,
  stage2Stats,
}) {
  return JSON.stringify(
    {
      schemaVersion: 1,
      exportedAt: new Date().toISOString(),
      route: "models/opus-mt-da-en/multi-model/",
      presetId,
      stage1Translation: {
        upstreamModel: UPSTREAM_MODEL,
        onnxRepo: ONNX_REPO,
        license: LICENSE_NAME,
        runtime: "@huggingface/transformers@3.7.5 (WASM q8)",
        ...stage1Stats,
      },
      stage2CrossLingualE5: {
        upstreamModel: STAGE2_UPSTREAM_MODEL,
        onnxRepo: STAGE2_ONNX_REPO,
        license: STAGE2_LICENSE,
        runtime: "@huggingface/transformers@3.7.5 (WASM q8)",
        embeddingDim: STAGE2_EMBED_DIM,
        ...stage2Stats,
      },
      sourceText,
      translation,
      numericParity,
      semanticAudit: {
        crossLingualCos,
        rank,
        marginOverDistractor,
        rankedCandidates,
        queryVectorPreview,
      },
    },
    null,
    2,
  );
}

// ── Curated Presets Across All 5 Routes ──────────────────────────────────────

export const OVERVIEW_PRESETS = [
  {
    id: "news-diacritics",
    title: "News & æ/ø/å Diacritics",
    sub: "Copenhagen rail & Øresundsbroen",
    text:
      "Godmorgen! I dag er vejret i København klart og køligt. Forskere på Danmarks Tekniske Universitet har udgivet en dansk-engelsk oversættelsesmodel, som kører lokalt i browseren over Øresundsbroen og på Bornholm uden servere.",
  },
  {
    id: "compound-nouns",
    title: "Compound Nouns",
    sub: "Long fused Danish nominal chains",
    text:
      "Speciallægepraksisplanlægningsstabiliseringsperiode og arbejdsløshedsunderstøttelse er lange sammensatte ord. Sygehusvæsenets patientsikkerhedsråd gennemgår i dag databeskyttelsesforordningen for børnehavelærere.",
  },
  {
    id: "support-dkk",
    title: "Support & kr. Decimals",
    sub: "Customer refund & Danish dates",
    text:
      "Kære kundeservice, jeg købte en bærbar computer i sidste uge, og beløbet på 149,50 kr. er blevet trukket to gange den 29/11/2026. Kan I sende en returlabel inden på fredag?",
  },
  {
    id: "cinema-definites",
    title: "Cinema Dialogue",
    sub: "Postnominal definites & V2 order",
    text:
      "Tror du virkelig, at toget kommer til tiden i aften? Huset ved søen står stadig tomt, og børnene venter på stationen. Fortæl mig ærligt: har du allerede talt med direktøren?",
  },
  {
    id: "recipe-imperatives",
    title: "Recipe (Rødgrød & Æblekage)",
    sub: "Imperatives & æ/ø/å pantry terms",
    text:
      "Skær æblerne i små stykker og kog dem med blåbær, sukker og vanilje i ti minutter. Rør rødgrøden forsigtigt, lad den køle af, og server den med kold fløde og sprøde makroner.",
  },
];

export const BASICS_PRESETS = [
  {
    id: "v2-inversion",
    title: "V2 Verb-Second Inversion",
    sub: "Adverb-first Danish clause order",
    text:
      "I går aftes læste ingeniøren hele sikkerhedsrapporten igennem, før hun sendte den opdaterede oversættelse til kollegerne i Aarhus.",
  },
  {
    id: "long-compounds",
    title: "Long Compound Chain",
    sub: "SentencePiece morpheme splitting",
    text:
      "Efteruddannelsesinstitutionernes kvalitetsstyringsværktøj hjælper speciallæger med at dokumentere sundhedsforsikringssager.",
  },
  {
    id: "postnominal-definites",
    title: "Postnominal Definites (-et/-en/-ene)",
    sub: "huset / bogen / børnene",
    text:
      "Barnet læste bogen i vinduet, mens forældrene dækkede bordet i køkkenet og hunden sov på gulvtæppet.",
  },
  {
    id: "diacritic-density",
    title: "æ / ø / å Diacritic Load",
    sub: "Åbenbaring, Øresund, blåbærgrød",
    text:
      "På Øresundsbroen mod Malmø nød rejsende friskbagt æblekage, varm øllebrød og kold rødgrød med fløde fra årets første høst.",
  },
];

export const COMPOUND_WORD_PROBES = [
  {
    word: "Speciallægepraksisplanlægningsstabiliseringsperiode",
    morphology: "special+læge+praksis+planlægning+s+stabilisering+s+periode (51-char compound)",
    kind: "compound",
  },
  {
    word: "arbejdsløshedsunderstøttelse",
    morphology: "arbejde+s+løs+hed+s+understøttelse (unemployment benefit)",
    kind: "compound",
  },
  {
    word: "Øresundsbroen",
    morphology: "Øresund + -s- + bro + -en (postnominal definite 'the Øresund Bridge')",
    kind: "diacritic+definite",
  },
  {
    word: "øresundsbroen",
    morphology: "Lowercase øresundsbroen — tests case sensitivity ('ear-sound' vs proper noun)",
    kind: "case-contrast",
  },
  {
    word: "rødgrød",
    morphology: "rød (red) + grød (porridge/compote) — iconic ø tongue-twister",
    kind: "diacritic",
  },
  {
    word: "børnehavelærer",
    morphology: "børn+e+have+lærer (kindergarten teacher)",
    kind: "compound",
  },
  {
    word: "fødselsdagsgave",
    morphology: "fødsel+s+dag+s+gave (birthday present)",
    kind: "compound",
  },
  {
    word: "blåbærgrød",
    morphology: "blå + bær + grød — carries å, æ, and ø in a single 10-letter word",
    kind: "æ-ø-å triple",
  },
  {
    word: "jernbanestationen",
    morphology: "jern+bane+station+-en (the railway station)",
    kind: "definite",
  },
  {
    word: "menneskerettighedskonvention",
    morphology: "menneske+rettighed+s+konvention (human rights convention)",
    kind: "compound",
  },
];

export const MORPHOLOGY_PAIRS = [
  {
    id: "compound-vs-analytic",
    title: "Fused Danish Compound vs Analytic Phrase",
    sub: "Single token chain vs prepositional gloss",
    note:
      "Danish fuses modifiers directly onto head nouns (sundhedsforsikringsselskab). SentencePiece splits the compound into morphemes so MarianMT can unpack them into English noun phrases.",
    labelA: "Fused Danish compound",
    labelB: "Analytic Danish phrasing",
    inputA: "Sundhedsforsikringsselskabet godkendte ansøgningen om genoptræningstimer.",
    inputB: "Selskabet for sundhedsforsikring godkendte ansøgningen om timer til genoptræning.",
  },
  {
    id: "definite-suffix-vs-indefinite",
    title: "Postnominal Definite (-et/-en/-ene) vs Indefinite",
    sub: "huset vs et hus · bøgerne vs bøger",
    note:
      "Unlike English 'the', Danish attaches definiteness to the end of the noun (et hus → huset = a house → the house; bøger → bøgerne = books → the books).",
    labelA: "Definite suffixes (-et / -ne)",
    labelB: "Indefinite articles (et / flere)",
    inputA: "Huset ved søen er solgt, og nøglerne ligger allerede på bordet.",
    inputB: "Et hus ved en sø er solgt, og nogle nøgler ligger allerede på et bord.",
  },
  {
    id: "v2-vs-svo",
    title: "V2 Verb-Second Inversion vs SVO Order",
    sub: "I morgen rejser vi vs Vi rejser i morgen",
    note:
      "Danish is a strict V2 language: fronting a time or place adverb forces the finite verb ahead of the subject ('I morgen rejser vi'). English must restore SVO ('Tomorrow we leave').",
    labelA: "Fronted adverb (V2 inversion)",
    labelB: "Canonical SVO order",
    inputA: "I morgen tidlig kører vi over broen, hvis vejret tillader det.",
    inputB: "Vi kører over broen i morgen tidlig, hvis vejret tillader det.",
  },
  {
    id: "diacritic-minimal-pair",
    title: "æ / ø / å Minimal-Pair Diacritics",
    sub: "løn vs lån · rød vs rod",
    note:
      "Replacing ø with å or o changes the Danish word completely (løn = salary vs lån = loan; rød = red vs rod = root/mess). Watch MarianMT flip English lemmas accordingly.",
    labelA: "ø / æ forms (løn, rød, bær)",
    labelB: "å / o forms (lån, rod, bor)",
    inputA: "Min nye løn rækker til en rød cykel og friske bær fra torvet.",
    inputB: "Mit nye lån rækker til en gammel rod og et nyt bor fra værkstedet.",
  },
];

export const PRACTICAL_SRT_SAMPLE = `1
00:00:01,000 --> 00:00:04,200
Velkommen til vores lokale oversættelsesværksted i browseren.

2
00:00:04,600 --> 00:00:08,400
Hver undertekst og hvert tidsstempel bliver på din egen enhed.

3
00:00:08,800 --> 00:00:12,500
OPUS-MT oversætter fra dansk til engelsk inde i en Web Worker.

4
00:00:12,900 --> 00:00:16,800
Du kan annullere midt i kørslen eller eksportere tosprogede undertekster.

5
00:00:17,200 --> 00:00:21,000
Ingen servere, ingen API-nøgler og fuldt privatliv for dine filer.
`;

export const PRACTICAL_CSV_SAMPLE = `key,screen,max_chars,da_string,notes
nav.save_changes,editor,24,"Gem ændringerne før du lukker",Primær knap
auth.sign_out,account,22,"Log ud af alle enheder",Kontomenu
upload.drop_hint,importer,68,"Træk en SRT-, CSV-, JSON- eller TXT-fil hertil for lokal oversættelse",Uploadfelt
error.offline_retry,status,54,"Ingen internetforbindelse. Tjek netværket og prøv igen.",Fejlbanner
export.formula_safe,export,60,"Eksporterede celler er beskyttet mod skadelige formler",Sikkerhedsnote
`;

export const PRACTICAL_JSON_SAMPLE = `{
  "app.title": "Lokal dansk-engelsk oversætter",
  "nav.open_file": "Åbn lokal fil",
  "status.cached_ready": "Modellen er klar i browserens cache",
  "dialog.confirm_clear": "Vil du slette de gemte vægte fra cachen?",
  "footer.privacy_note": "Ingen dansk tekst forlader din enhed."
}`;

export const PRACTICAL_TXT_SAMPLE =
  `Lokal neural maskinoversættelse gør det muligt for nordiske teams at oversætte fortrolige dokumenter uden at sende data til eksterne servere.

Hvert afsnit behandles sekventielt i en dedikeret Web Worker, så brugerfladen forbliver hurtig og responsiv selv ved store filer.

Når kørslen er færdig, kan du eksportere engelske undertekster, TMX 1.4-oversættelseshukommelser, Markdown-tabeller eller sikre CSV-ark.`;

export const PRACTICAL_GLOSSARY_SAMPLE =
  `# Optional DA => EN glossary diagnostics (audits live model output coverage)
Web Worker => Web Worker
enhed => device
browseren => browser
undertekster => subtitles
privatliv => privacy`;

export const FALSE_FRIENDS = [
  {
    id: "fabrik",
    term: "fabrik",
    trap: "fabric",
    meaning: "factory / plant",
    sentence: "Min søster arbejder på en moderne fabrik uden for Odense.",
    trapRe: "\\bfabric\\b",
    correctRe: "\\bfactor(y|ies)|plant|mill",
  },
  {
    id: "aktuel",
    term: "aktuel",
    trap: "actual",
    meaning: "current / topical / relevant",
    sentence: "Det er en meget aktuel debat om lokal kunstig intelligens.",
    trapRe: "\\bactual(ly)?\\b",
    correctRe: "current|topical|timely|present|relevant",
  },
  {
    id: "eventuelt",
    term: "eventuelt",
    trap: "eventually",
    meaning: "possibly / if needed / optionally",
    sentence: "Vi kan eventuelt flytte mødet til torsdag eftermiddag.",
    trapRe: "\\beventually\\b",
    correctRe: "possibly|perhaps|maybe|optionally|potentially|if necessary",
  },
  {
    id: "gravid",
    term: "gravid",
    trap: "grave / gravid",
    meaning: "pregnant",
    sentence: "Hun er gravid i syvende måned og skal snart på barsel.",
    trapRe: "\\bgrave\\b",
    correctRe: "\\bpregnant|expecting",
  },
  {
    id: "frokost",
    term: "frokost",
    trap: "frost / breakfast",
    meaning: "lunch",
    sentence: "Vi spiser altid frokost klokken tolv i kantinen.",
    trapRe: "\\b(breakfast|frost)\\b",
    correctRe: "\\blunch",
  },
  {
    id: "kæmpe",
    term: "kæmpe",
    trap: "camp",
    meaning: "giant / huge / fight",
    sentence: "Det var en kæmpe succes for hele det danske hold.",
    trapRe: "\\bcamp\\b",
    correctRe: "huge|giant|enormous|great|big|massive",
  },
  {
    id: "snart",
    term: "snart",
    trap: "smart",
    meaning: "soon / shortly",
    sentence: "Toget ankommer snart til Københavns Hovedbanegård.",
    trapRe: "\\bsmart\\b",
    correctRe: "\\bsoon|shortly",
  },
  {
    id: "kroner-149",
    term: "149,50 kr.",
    trap: "$ (USD hallucination)",
    meaning: "149.50 kr. / DKK",
    sentence: "Kære kunde, beløbet på 149,50 kr. bliver refunderet i dag.",
    trapRe: "\\$|\\bUSD\\b|14\\.50",
    correctRe: "(?:149[.,]50.*(?:kr|DKK|crown|kroner)|(?:kr\\.?|DKK|crown|kroner)\\s*149[.,]50)",
  },
];

export const WILD_STRESS_PROBES = [
  {
    id: "danish-idioms",
    title: "Danish Idioms (Talemåder)",
    category: "Idioms",
    metricLabel: "Figurative transfer",
    note:
      "Tests whether MarianMT translates Danish idioms figuratively or falls back to literal calques ('out in the woods', 'cold water in the blood').",
    labelA: "Idiomatic Danish",
    labelB: "Plain literal gloss",
    inputA:
      "Det forslag er helt ude i skoven, så vi må slå koldt vand i blodet og ikke stikke en pind i hjulet.",
    inputB: "Det forslag er helt forkert, så vi må bevare roen og ikke skabe unødige problemer.",
  },
  {
    id: "code-switching",
    title: "DA + EN Code-Switching",
    category: "Code-Switching",
    metricLabel: "Mixed-script fidelity",
    note:
      "Modern Danish engineering Slack messages mix English jargon ('release', 'cache', 'rollback', 'PR') with Danish inflections ('pushet', 'featuren', 'buildet').",
    labelA: "Mixed DA+EN Slack update",
    labelB: "Pure Danish equivalent",
    inputA:
      "Vi har lige merget PR'en og pushet buildet til staging; kan du tjekke om cachen stadig driller efter rollback?",
    inputB:
      "Vi har lige samlet ændringen og sendt programmet til testmiljøet; kan du tjekke om mellemlageret stadig fejler?",
  },
  {
    id: "length-truncation",
    title: "Length & 512-Token Truncation",
    category: "Truncation Boundary",
    metricLabel: "max_length=512 probe",
    note:
      "MarianMT's static sinusoidal positional embeddings cap at 512 tokens. Variant A stays comfortably inside the window; Variant B tests >512 SentencePiece tokens so truncation triggers honestly.",
    labelA: "Short safe paragraph (<100 tokens)",
    labelB: "Over-limit 512+ token stress block",
    inputA:
      "Dette afsnit holder sig langt under grænsen på 512 SentencePiece-tokens, så hele den danske tekst bliver oversat uden afkortning.",
    inputB: Array.from(
      { length: 24 },
      (_, idx) =>
        `Afsnit ${
          idx + 1
        }: Speciallægepraksisplanlægningsstabiliseringsperiode og arbejdsløshedsunderstøttelse på Øresundsbroen kræver omhyggelig dansk-engelsk dokumentation i browserens lokale hukommelse.`,
    ).join(" "),
  },
  {
    id: "compounds-wild",
    title: "30+ Char Danish Compounds",
    category: "Compounds",
    metricLabel: "Subword reassembly",
    note:
      "Danish compounds join 3–5 roots without spaces. Compare a dense compound chain against its spaced prepositional expansion.",
    labelA: "Dense fused compounds",
    labelB: "Unpacked prepositional prose",
    inputA:
      "Speciallægepraksisplanlægningsstabiliseringsperiode blev drøftet af børnehavelærerforeningen og sundhedsforsikringsnævnet.",
    inputB:
      "Perioden for stabilisering af planlægning af praksis for speciallæger blev drøftet af foreningen for lærere i børnehaver.",
  },
  {
    id: "case-diacritics-wild",
    title: "æ / ø / å & Case Sensitivity",
    category: "Diacritics & Case",
    metricLabel: "Proper-noun stability",
    note:
      "Compare capitalized proper nouns ('Øresundsbroen') against lowercase ('øresundsbroen', which literally looks like 'ear-sound bridge') and ASCII transliterations ('ae/oe/aa').",
    labelA: "Proper Danish æ / ø / å",
    labelB: "Lowercase / ASCII ae-oe-aa",
    inputA:
      "Øresundsbroen forbinder København og Malmø, mens vi spiser rødgrød med fløde på Bornholm.",
    inputB:
      "øresundsbroen forbinder koebenhavn og malmoe, mens vi spiser roedgroed med floede paa bornholm.",
  },
  {
    id: "currency-numeric-wild",
    title: "Danish kr., Comma Decimals & Dates",
    category: "Numeric & Currency Parity",
    metricLabel: "kr. / decimal preservation",
    note:
      "Probes whether OPUS-MT DA→EN preserves Danish amounts ('149,50 kr.', '37,5%') or drifts into USD ('$') or dropped digits — measured live, never hidden.",
    labelA: "Kroner & comma decimals",
    labelB: "Release metrics & percentages",
    inputA:
      "Den 29/11/2026 faldt prisen med 37,5% til 149,50 kr. pr. måned for alle danske brugere.",
    inputB: "Version v3.7.5 sænkede svartiden fra 420 ms til 262,5 ms på 4.096 UTF-8 tokens.",
  },
];

export const MULTI_MODEL_PRESETS = [
  {
    id: "billing-dkk",
    title: "Billing Refund (kr.)",
    sub: "Double charge · semantic & numeric check",
    text:
      "Kære kundeservice, på min konto er beløbet på 149,50 kr. blevet trukket to gange den 29/11/2026, selvom jeg opsagde abonnementet sidste måned. Kan I venligst refundere beløbet inden fem hverdage?",
    distractors: [
      "The ferry across Øresund departs every twenty minutes from Copenhagen.",
      "Please attach your passport scan to complete the GDPR deletion request.",
      "Our local weather forecast predicts snow and strong winds on Bornholm.",
    ],
  },
  {
    id: "compound-healthcare",
    title: "Healthcare Compound",
    sub: "Speciallæge + arbejdsløshed",
    text:
      "Sundhedsstyrelsen har udgivet nye retningslinjer for speciallægepraksisplanlægning og arbejdsløshedsunderstøttelse i Region Hovedstaden.",
    distractors: [
      "Cut the apples into small pieces and cook them with blueberries and cream.",
      "The database connection timed out with an HTTP 503 error at 08:30.",
      "Thank you for ordering a new wireless keyboard from our Aarhus warehouse.",
    ],
  },
  {
    id: "tech-outage-da",
    title: "API Outage (Urgent)",
    sub: "HTTP 503 · Copenhagen warehouse",
    text:
      "Hasteopgave: siden klokken 08:30 får alle medarbejdere en 503-fejl, når de kalder synkroniserings-API'et! Databasen låser efter ti sekunder og stopper hele lageret i København.",
    distractors: [
      "Dear customer, your refund of 149.50 DKK has been credited to your card.",
      "We are hiring a kindergarten teacher in Odense starting in August.",
      "Red berry pudding with cream is a classic Danish summer dessert.",
    ],
  },
  {
    id: "gdpr-privacy-da",
    title: "GDPR Data Erasure",
    sub: "Art. 17 request · local privacy",
    text:
      "Jeg ønsker hermed indsigt i og permanent sletning af mine personoplysninger i henhold til databeskyttelsesforordningens artikel 17.",
    distractors: [
      "The train to Copenhagen Central Station was delayed by fifteen minutes.",
      "All employees reported an unexpected 503 timeout during morning sync.",
      "Please stir the blueberry porridge gently before serving with cold cream.",
    ],
  },
  {
    id: "positive-review-da",
    title: "Offline Praise (æ/ø/å)",
    sub: "Zero-egress browser translation",
    text:
      "Stor ros til hele holdet! Den lokale dansk-engelske oversætter virker fejlfrit offline på vores bærbare computere og sparer os mange timers manuelt arbejde hver uge.",
    distractors: [
      "My credit card was charged twice and I would like an immediate refund.",
      "Under GDPR Article 17 please delete all stored user logs from your servers.",
      "Heavy traffic on the Øresund Bridge caused delays throughout Friday evening.",
    ],
  },
];
