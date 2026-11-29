// Pure, Node-testable domain core for OPUS-MT FR→ES (Helsinki-NLP/opus-mt-fr-es → Xenova/opus-mt-fr-es).
// Zero DOM or browser globals: runs identically in the Web Worker, browser pages, and Node unit tests.

export const SLUG = "opus-mt-fr-es";
export const UPSTREAM_MODEL = "Helsinki-NLP/opus-mt-fr-es";
export const ONNX_REPO = "Xenova/opus-mt-fr-es";
export const TASK = "translation";
export const DTYPE = "q8";
export const DEVICE = "wasm";
export const RUNTIME = "transformers.js";
export const LICENSE_NAME = "Apache-2.0";
export const LICENSE_URL = "https://www.apache.org/licenses/LICENSE-2.0";

// Verified live via https://huggingface.co/api/models/Xenova/opus-mt-fr-es?blobs=true
// on @huggingface/transformers@3.7.5 (device: "wasm", dtype: "q8").
export const ENCODER_BYTES = 57_928_094; // onnx/encoder_model_quantized.onnx
export const DECODER_BYTES = 65_280_440; // onnx/decoder_model_merged_quantized.onnx
export const ONNX_WEIGHTS_BYTES = ENCODER_BYTES + DECODER_BYTES; // 123,208,534 B (123.21 MB ONNX weights)
export const ONNX_WEIGHTS_MB = 123.21;
export const TOKENIZER_BYTES = 7_583_355; // tokenizer.json
export const CONFIG_BYTES = 1_376 + 293 + 280 + 74; // config + generation_config + tokenizer_config + special_tokens_map
export const MODEL_TOTAL_BYTES = ONNX_WEIGHTS_BYTES + TOKENIZER_BYTES + CONFIG_BYTES; // 130,793,912 B
export const MODEL_SIZE_MB = 130.79;

// Verified live via https://huggingface.co/Xenova/opus-mt-fr-es/raw/main/config.json
export const MODEL_VOCAB_SIZE = 74_822;
export const MODEL_MAX_LENGTH = 512;
export const ENCODER_LAYERS = 6;
export const DECODER_LAYERS = 6;
export const D_MODEL = 512;
export const ATTENTION_HEADS = 8;
export const FFN_DIM = 2048;
export const PAD_TOKEN_ID = 74_821;
export const DECODER_START_TOKEN_ID = 74_821;
export const EOS_TOKEN_ID = 0;
export const BOS_TOKEN_ID = 0;
export const DEFAULT_CONFIG_BEAMS = 4;

// Upstream Helsinki-NLP/opus-mt-fr-es evaluation benchmarks (OPUS 2020-01-09)
export const BENCHMARKS = {
  tatoebaBleu: 53.2,
  tatoebaChrf: 0.709,
  newstest2011Bleu: 38.3,
  newstest2011Chrf: 0.622,
  newstest2012Bleu: 38.1,
  newstest2012Chrf: 0.619,
  newstest2013Bleu: 34.0,
  newstest2013Chrf: 0.587,
};

// Stage 2: OPUS-MT ES→EN Multi-Hop Semantic Fidelity Verifier (reuses ../opus-mt-es-en/worker.js)
// Verified live via https://huggingface.co/api/models/Xenova/opus-mt-es-en?blobs=true
export const STAGE2_UPSTREAM_MODEL = "Helsinki-NLP/opus-mt-es-en";
export const STAGE2_ONNX_REPO = "Xenova/opus-mt-es-en";
export const STAGE2_DTYPE = "q8";
export const STAGE2_ENCODER_BYTES = 52_899_742; // onnx/encoder_model_quantized.onnx
export const STAGE2_DECODER_BYTES = 60_212_804; // onnx/decoder_model_merged_quantized.onnx
export const STAGE2_ONNX_BYTES = STAGE2_ENCODER_BYTES + STAGE2_DECODER_BYTES; // 113,112,546 B (113.11 MB)
export const STAGE2_ONNX_MB = 113.11;
export const STAGE2_TOKENIZER_BYTES = 6_262_682; // tokenizer.json
export const STAGE2_CONFIG_BYTES = 1_433 + 293 + 282 + 74; // 2,082 B
export const STAGE2_TOTAL_BYTES = STAGE2_ONNX_BYTES + STAGE2_TOKENIZER_BYTES + STAGE2_CONFIG_BYTES; // 119,377,310 B
export const STAGE2_SIZE_MB = 119.38;
export const STAGE2_LICENSE = "Apache-2.0";
export const COMBINED_MULTI_MB = 250.17; // 130.79 + 119.38 MB first visit
export const COMBINED_ONNX_MB = 236.32; // 123.21 + 113.11 MB ONNX weights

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
    step: "1. Shared SentencePiece",
    detail:
      "Joint 74,822-piece FR/ES vocabulary (tokenizer.json 7.58 MB) encodes French diacritics (é è ê ç œ à ù), elisions (l' · d' · qu'), and Spanish inverted punctuation (¿ ¡ ñ) without an English pivot.",
  },
  {
    step: "2. 6-Layer Encoder",
    detail:
      "encoder_model_quantized.onnx (57.93 MB q8): d_model=512, 8 attention heads, Swish FFN=2048, static sinusoidal positions up to 512 tokens.",
  },
  {
    step: "3. 6-Layer Decoder",
    detail:
      "decoder_model_merged_quantized.onnx (65.28 MB q8): KV-cached Romance cross-attention maps vous→usted vs tu→tú, gender agreement, and faux amis directly into Spanish.",
  },
  {
    step: "4. Greedy & Beam Search",
    detail:
      "num_beams=1 streams tokens live via TextStreamer; num_beams=2–4 (config default 4) with length_penalty (0.5–2.0) refines Spanish phrasing and punctuation.",
  },
];

// ── French Sentence Splitter ─────────────────────────────────────────────────

const FR_ABBREVIATIONS = new Set([
  "m",
  "mme",
  "mlle",
  "mmes",
  "dr",
  "pr",
  "st",
  "ste",
  "etc",
  "cf",
  "p.ex",
  "ex",
  "art",
  "al",
  "vol",
  "ch",
  "env",
  "av",
  "bd",
  "pl",
  "tél",
  "tel",
  "no",
  "nos",
  "fig",
  "tab",
  "janv",
  "févr",
  "fevr",
  "avr",
  "juil",
  "sept",
  "oct",
  "nov",
  "déc",
  "dec",
  "éd",
  "ed",
  "p",
  "pp",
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
 * Split French prose into MarianMT-safe sentences while preserving French abbreviations
 * (M., Mme., Dr., Pr., p.ex., etc., av., bd., janv.), initials, guillemets (« … »), and decimals.
 */
export function splitFrenchSentences(text, { maxChars = 260 } = {}) {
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
      while (end < para.length && (CLOSERS_RE.test(para[end]) || SPACE_RE.test(para[end]))) {
        if (SPACE_RE.test(para[end]) && !CLOSERS_RE.test(para[end + 1] || "")) break;
        end += 1;
      }

      if (end < para.length && !SPACE_RE.test(para[end])) continue;

      if (ch === "." && punctEnd === i + 1) {
        const before = para.slice(start, i);
        const lastWord = (before.match(/([\p{L}\p{N}./\-]+)$/u) || [])[1] || "";
        const lowerWord = lastWord.toLowerCase();
        const after = para.slice(end).trimStart();
        const isEtcBoundary = lowerWord === "etc" && /^[\p{Lu}"'«“]/u.test(after);
        if ((FR_ABBREVIATIONS.has(lowerWord) || /^\p{Lu}$/u.test(lastWord)) && !isEtcBoundary) {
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

// ── French Diacritic & Spanish Romance Surface Diagnostics ───────────────────

const FR_DIACRITIC_RE = /[éèêëàâùûüîïôçœæÉÈÊËÀÂÙÛÜÎÏÔÇŒÆ]/g;
const FR_ELISION_RE = /\b(?:l|d|qu|j|n|s|c|m|t|jusqu|lorsqu|puisqu)['’][\p{L}]/giu;
const FR_GUILLEMET_RE = /[«»]/g;
const ES_INVERTED_RE = /[¿¡]/g;
const ES_ENYE_RE = /[ñÑ]/g;
const ES_ACCENT_RE = /[áéíóúüÁÉÍÓÚÜ]/g;
const EUR_CURRENCY_RE =
  /(?:\d[\d.\s]*(?:,\d+)?\s*(?:€|EUR\b|euros?\b)|(?:€|EUR)\s*\d[\d.]*(?:,\d+)?)/gi;

/**
 * Analyze French source orthography (é, è, ê, ç, œ, à, ù, elisions, guillemets)
 * and Spanish target Romance surface features (¿, ¡, ñ, Spanish acute accents, register cues).
 */
export function analyzeRomanceFeatures(sourceFr, targetEs = "") {
  const src = String(sourceFr ?? "");
  const tgt = String(targetEs ?? "");

  const frDiacritics = src.match(FR_DIACRITIC_RE) || [];
  const frLigatures = src.match(/[œæŒÆ]/g) || [];
  const frCedillas = src.match(/[çÇ]/g) || [];
  const frElisions = src.match(FR_ELISION_RE) || [];
  const frGuillemets = src.match(FR_GUILLEMET_RE) || [];
  const eurHits = src.match(EUR_CURRENCY_RE) || [];

  const esInverted = tgt.match(ES_INVERTED_RE) || [];
  const esEnye = tgt.match(ES_ENYE_RE) || [];
  const esAccents = tgt.match(ES_ACCENT_RE) || [];

  const srcHasVous = /(?<!\p{L})(?:vous|votre|vos)(?!\p{L})/iu.test(src);
  const srcHasTu = /(?<!\p{L})(?:tu|ton|ta|tes|toi|te)(?!\p{L})/iu.test(src);
  const tgtHasUsted = /(?<!\p{L})(?:usted|ustedes|su|sus|podría|confirme)(?!\p{L})/iu.test(tgt);
  const tgtHasTu = /(?<!\p{L})(?:tú|tu|tus|puedes|indícame|confírmame|dime)(?!\p{L})/iu.test(tgt);

  let registerCue = "neutral";
  if (srcHasVous && !srcHasTu) registerCue = tgtHasUsted ? "vous → usted" : "vous → es";
  else if (srcHasTu && !srcHasVous) registerCue = tgtHasTu ? "tu → tú" : "tu → es";
  else if (srcHasVous && srcHasTu) registerCue = "mixed vous/tu";

  const parts = [];
  if (frDiacritics.length > 0) {
    parts.push(`${frDiacritics.length} FR diacritics`);
  }
  if (frCedillas.length > 0 || frLigatures.length > 0) {
    parts.push(`ç:${frCedillas.length} œ:${frLigatures.length}`);
  }
  if (frElisions.length > 0) {
    parts.push(`${frElisions.length} elision${frElisions.length === 1 ? "" : "s"}`);
  }
  if (esInverted.length > 0 || esEnye.length > 0) {
    parts.push(`ES ¿¡:${esInverted.length} ñ:${esEnye.length}`);
  }
  if (eurHits.length > 0) {
    parts.push(`${eurHits.length} €/EUR`);
  }

  return {
    frDiacriticCount: frDiacritics.length,
    frLigatureCount: frLigatures.length,
    frCedillaCount: frCedillas.length,
    frElisionCount: frElisions.length,
    frGuillemetCount: frGuillemets.length,
    eurCount: eurHits.length,
    esInvertedCount: esInverted.length,
    esEnyeCount: esEnye.length,
    esAccentCount: esAccents.length,
    registerCue,
    summaryNote: parts.length > 0 ? parts.join(" · ") : "Standard FR → ES orthography",
  };
}

// ── Glossary Parsing & Hit Coverage Diagnostics ──────────────────────────────

/**
 * Parse glossary lines of the form `french => spanish`, `french -> spanish`,
 * `french = spanish`, `french\tspanish`, or `french,spanish`.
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
 * Evaluate how many FR→ES glossary terms appear in the French source and whether their expected
 * Spanish terms appear in the live Spanish output (pure diagnostic, never mutates output).
 */
export function evaluateGlossaryHits(sourceFr, spanishText, glossaryEntries = []) {
  const list = Array.isArray(glossaryEntries) ? glossaryEntries : [];
  const applicable = [];
  const matched = [];
  const missed = [];

  for (const entry of list) {
    if (!entry?.sourceTerm || !entry?.targetTerm) continue;
    if (!containsTerm(sourceFr, entry.sourceTerm)) continue;
    const hit = containsTerm(spanishText, entry.targetTerm);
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
 * Compute live FR→ES translation diagnostics: char expansion %, SentencePiece fertility,
 * tok/s, and French/Spanish Romance orthographic features.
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
  const srcWords = src
    ? src.split(/[\s\u00A0\u202F]+/).filter((w) => /[\p{L}\p{N}]/u.test(w)).length
    : 0;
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
  const romance = analyzeRomanceFeatures(src, tgt);

  return {
    srcWords,
    tgtWords,
    srcChars,
    tgtChars,
    charExpansionPct,
    fertility,
    tokensPerSec,
    romance,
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
 * Compute numeric/digit parity between source and target text, treating European comma decimals
 * (`149,50`, `37,5`) and dot decimals (`149.50`, `37.5`) as equivalent, and flagging EUR→USD drift.
 */
export function computeNumericParity(sourceText, targetText) {
  const src = String(sourceText ?? "");
  const tgt = String(targetText ?? "");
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
  const srcHadEur = /€|\b(?:EUR|euros?)\b/i.test(src);
  const tgtHallucinatedUsd = srcHadEur && /\$|\bUSD\b/i.test(tgt) &&
    !/€|\b(?:EUR|euros?)\b/i.test(tgt);
  return { expectedCount: total, matchedCount: matched, preservedPct, tgtHallucinatedUsd };
}

/**
 * Compute smoothed sentence-level BLEU-4 (0-100), chrF (0-100), and LCS word overlap % between two strings.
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
    let clipped = 0;
    const used = new Map();
    for (let i = 0; i <= hypChars.length - order; i++) {
      const g = hypChars.slice(i, i + order).join("");
      const maxAllow = refMap.get(g) || 0;
      const seen = used.get(g) || 0;
      if (seen < maxAllow) {
        clipped += 1;
        used.set(g, seen + 1);
      }
    }
    const prec = clipped / Math.max(1, hypChars.length - order + 1);
    const rec = clipped / Math.max(1, refChars.length - order + 1);
    const f = prec + rec > 0 ? ((1 + betaSq) * prec * rec) / (betaSq * prec + rec) : 0;
    chrfSum += f;
    chrfOrders += 1;
  }
  const chrfPct = chrfOrders > 0 ? Math.round((chrfSum / chrfOrders) * 1000) / 10 : 0;

  return { wordOverlapPct, bleuPct, chrfPct };
}

/**
 * Evaluate a live Spanish output against a French→Spanish faux-ami trap item.
 * Pure diagnostic: inspects live model text without ever altering it.
 */
export function evaluateFalseFriend(spanishText, item) {
  const tgt = String(spanishText ?? "");
  const trapHit = item?.trapRe ? item.trapRe.test(tgt) : false;
  const correctHit = item?.correctRe ? item.correctRe.test(tgt) : false;
  let verdict = "unclear";
  if (trapHit && !correctHit) verdict = "trapped";
  else if (!trapHit && correctHit) verdict = "avoided";
  else if (trapHit && correctHit) verdict = "mixed";
  return { verdict, trapHit, correctHit };
}

// ── Lossless Sanitized SubRip (.SRT), Ragged CSV, JSON, TMX 1.4, Markdown, TXT Exports ──

/**
 * Sanitize translated subtitle text so it cannot break SubRip cue boundaries:
 * neutralizes `-->` arrows (`/-{2,}>/g` → `→`) and collapses empty/whitespace-only lines.
 */
export function sanitizeSrtBody(text) {
  return String(text ?? "")
    .replace(/\r\n?/g, "\n")
    .replace(/-{2,}>/g, "→")
    .split("\n")
    .map((line) => line.trim())
    .filter((line) => line.length > 0)
    .join("\n");
}

const SRT_TIMING_RE = /^\d{2}:\d{2}:\d{2}[,.]\d{3}\s*-->\s*\d{2}:\d{2}:\d{2}[,.]\d{3}(?:.*)?$/;

/**
 * Parse a SubRip (.srt) transcript into lossless cue records preserving index & timingLine verbatim.
 */
export function parseSrt(raw) {
  const clean = String(raw ?? "").replace(/^\uFEFF/, "").replace(/\r\n?/g, "\n").trim();
  if (!clean) throw new Error("SRT input is empty.");

  const blocks = clean.split(/\n{2,}/);
  const cues = [];
  for (const block of blocks) {
    const lines = block.split("\n").map((l) => l.trimEnd());
    if (lines.length < 2) continue;
    let timingIdx = -1;
    for (let i = 0; i < Math.min(3, lines.length); i++) {
      if (SRT_TIMING_RE.test(lines[i].trim())) {
        timingIdx = i;
        break;
      }
    }
    if (timingIdx < 0) continue;
    const index = timingIdx > 0 && /^\d+$/.test(lines[timingIdx - 1].trim())
      ? lines[timingIdx - 1].trim()
      : String(cues.length + 1);
    const timingLine = lines[timingIdx].trim();
    const bodyLines = lines.slice(timingIdx + 1).map((l) => l.trim()).filter(Boolean);
    if (!bodyLines.length) continue;
    cues.push({
      index,
      timingLine,
      sourceText: bodyLines.join(" "),
      metaSummary: timingLine,
    });
  }
  if (!cues.length) {
    throw new Error("No valid SRT cues found (expected HH:MM:SS,mmm --> HH:MM:SS,mmm timestamps).");
  }
  return cues;
}

/**
 * Format translated SRT cues with sanitized body text and optional bilingual (ES + FR) lines.
 */
export function formatSrt(cues, { bilingual = false } = {}) {
  if (!Array.isArray(cues) || cues.length === 0) return "";
  return (
    cues
      .map((c, idx) => {
        const num = c.index || String(idx + 1);
        const es = sanitizeSrtBody(c.translation || c.sourceText || "");
        const fr = sanitizeSrtBody(c.sourceText || "");
        const body = bilingual && fr ? `${es}\n${fr}` : es;
        return `${num}\n${c.timingLine}\n${body}`;
      })
      .join("\n\n") + "\n"
  );
}

/**
 * Parse plain text paragraphs / non-empty lines into sequential batch items.
 */
export function parsePlainBatch(raw) {
  const clean = String(raw ?? "").replace(/^\uFEFF/, "").replace(/\r\n?/g, "\n").trim();
  if (!clean) throw new Error("Text input is empty.");
  const blocks = clean.split(/\n{2,}/).map((b) => b.replace(/\n+/g, " ").trim()).filter(Boolean);
  const parts = blocks.length > 1 ? blocks : clean.split("\n").map((l) => l.trim()).filter(Boolean);
  if (!parts.length) throw new Error("No translatable French lines found.");
  return parts.map((text, idx) => ({
    index: String(idx + 1),
    sourceText: text,
    metaSummary: `Paragraph ${idx + 1}`,
  }));
}

/**
 * Parse an i18n JSON bundle (flat or nested string map, or array of `{key, fr|source|text}`).
 */
export function parseJsonBatch(raw) {
  const clean = String(raw ?? "").replace(/^\uFEFF/, "").trim();
  if (!clean) throw new Error("JSON input is empty.");
  let parsed;
  try {
    parsed = JSON.parse(clean);
  } catch (err) {
    throw new Error(`Invalid JSON syntax: ${err?.message || err}`);
  }

  const items = [];
  const pushEntry = (key, val) => {
    const s = String(val ?? "").trim();
    if (!s) return;
    items.push({
      index: String(items.length + 1),
      row: { key: String(key) },
      sourceText: s,
      metaSummary: String(key),
    });
  };

  if (Array.isArray(parsed)) {
    parsed.forEach((entry, idx) => {
      if (typeof entry === "string") {
        pushEntry(`item_${idx + 1}`, entry);
      } else if (entry && typeof entry === "object") {
        const key = entry.key || entry.id || `row_${idx + 1}`;
        const val = entry.fr ?? entry.french ?? entry.fr_string ?? entry.source ?? entry.text ??
          entry.value ?? "";
        pushEntry(key, val);
      }
    });
  } else if (parsed && typeof parsed === "object") {
    const walk = (obj, prefix) => {
      for (const [k, v] of Object.entries(obj)) {
        const fullKey = prefix ? `${prefix}.${k}` : k;
        if (typeof v === "string") pushEntry(fullKey, v);
        else if (v && typeof v === "object" && !Array.isArray(v)) walk(v, fullKey);
      }
    };
    walk(parsed, "");
  } else {
    throw new Error("Expected a JSON object or array of French strings.");
  }

  if (!items.length) {
    throw new Error("No non-empty French string values found in the JSON bundle.");
  }
  return items;
}

function detectDelimiter(headerLine) {
  const tabs = (headerLine.match(/\t/g) || []).length;
  const commas = (headerLine.match(/,/g) || []).length;
  const semis = (headerLine.match(/;/g) || []).length;
  if (tabs > commas && tabs >= semis) return "\t";
  if (semis > commas && semis > tabs) return ";";
  return ",";
}

/**
 * RFC 4180 ragged-safe CSV / TSV parser that auto-selects the French source column.
 */
export function parseCsv(raw) {
  const clean = String(raw ?? "").replace(/^\uFEFF/, "").replace(/\r\n?/g, "\n").trim();
  if (!clean) throw new Error("CSV input is empty.");

  const firstLine = clean.split("\n")[0] || "";
  const delim = detectDelimiter(firstLine);

  const matrix = [];
  let row = [];
  let cell = "";
  let inQuotes = false;

  for (let i = 0; i < clean.length; i++) {
    const ch = clean[i];
    if (inQuotes) {
      if (ch === '"' && clean[i + 1] === '"') {
        cell += '"';
        i += 1;
      } else if (ch === '"') {
        inQuotes = false;
      } else {
        cell += ch;
      }
    } else if (ch === '"') {
      inQuotes = true;
    } else if (ch === delim) {
      row.push(cell);
      cell = "";
    } else if (ch === "\n") {
      row.push(cell);
      matrix.push(row);
      row = [];
      cell = "";
    } else {
      cell += ch;
    }
  }
  row.push(cell);
  if (row.some((c) => c.trim().length > 0)) matrix.push(row);

  if (matrix.length < 2) {
    throw new Error("CSV needs a header row and at least one data row.");
  }

  let maxCols = 0;
  for (const r of matrix) {
    if (r.length > maxCols) maxCols = r.length;
  }

  const rawHeaders = matrix[0].map((h, idx) => h.trim() || `col_${idx + 1}`);
  const headers = [...rawHeaders];
  for (let c = headers.length; c < maxCols; c++) {
    headers.push(`col_${c + 1}`);
  }

  const rows = [];
  for (let r = 1; r < matrix.length; r++) {
    const vals = matrix[r];
    if (!vals.some((v) => String(v).trim().length > 0)) continue;
    const obj = {};
    for (let c = 0; c < headers.length; c++) {
      obj[headers[c]] = String(vals[c] ?? "").trim();
    }
    rows.push(obj);
  }
  if (!rows.length) throw new Error("CSV contains zero non-empty data rows.");

  const preferredCol =
    headers.find((h) =>
      /^(?:fr|fr_string|fr_text|french|fran[çc]ais|source|source_text|text|string|message|label)$/i
        .test(h)
    ) ||
    headers.find((h) => /(?:fr|french|source|text|string)/i.test(h)) ||
    headers[Math.min(1, headers.length - 1)];

  return { headers, rows, delimiter: delim, defaultTextCol: preferredCol };
}

/**
 * OWASP formula-injection safe RFC 4180 CSV cell escaping:
 * prefixes leading `=`, `+`, `-`, `@`, TAB, CR (even after leading whitespace) with `'`.
 */
export function escapeCsvCell(val) {
  let s = String(val ?? "");
  if (/^[ \t\r\n]*[=+\-@\t\r]/.test(s)) {
    s = `'${s}`;
  }
  if (/[",\r\n]/.test(s)) {
    return `"${s.replace(/"/g, '""')}"`;
  }
  return s;
}

/**
 * Format batch translation items into a formula-safe RFC 4180 CSV with CRLF line endings.
 */
export function formatBatchCsv(mode, items, headers = []) {
  const list = Array.isArray(items) ? items : [];
  if (mode === "csv" && Array.isArray(headers) && headers.length > 0) {
    const cols = [...headers, "es_translation", "in_tokens", "out_tokens", "ms"];
    const lines = [cols.map(escapeCsvCell).join(",")];
    for (const it of list) {
      const vals = [
        ...headers.map((h) => it.row?.[h] ?? (h === "file" ? it.fileName || "" : "")),
        it.translation ?? "",
        it.inTokens ?? 0,
        it.outTokens ?? 0,
        it.ms != null ? Math.round(it.ms) : "",
      ];
      lines.push(vals.map(escapeCsvCell).join(","));
    }
    return lines.join("\r\n") + "\r\n";
  }

  const head = mode === "srt"
    ? [
      "file",
      "cue_index",
      "timing",
      "fr_source",
      "es_translation",
      "in_tokens",
      "out_tokens",
      "ms",
    ]
    : [
      "file",
      "index",
      "key_or_meta",
      "fr_source",
      "es_translation",
      "in_tokens",
      "out_tokens",
      "ms",
    ];
  const lines = [head.map(escapeCsvCell).join(",")];
  for (const it of list) {
    const vals = mode === "srt"
      ? [
        it.fileName || "",
        it.index || "",
        it.timingLine || "",
        it.sourceText || "",
        it.translation || "",
        it.inTokens ?? 0,
        it.outTokens ?? 0,
        it.ms != null ? Math.round(it.ms) : "",
      ]
      : [
        it.fileName || "",
        it.index || "",
        it.metaSummary || "",
        it.sourceText || "",
        it.translation || "",
        it.inTokens ?? 0,
        it.outTokens ?? 0,
        it.ms != null ? Math.round(it.ms) : "",
      ];
    lines.push(vals.map(escapeCsvCell).join(","));
  }
  return lines.join("\r\n") + "\r\n";
}

/**
 * XML 1.0 character escaping and control-character stripping for TMX 1.4 export.
 */
export function escapeXml(val) {
  return String(val ?? "")
    // deno-lint-ignore no-control-regex
    .replace(/[\u0000-\u0008\u000B\u000C\u000E-\u001F\uFFFE\uFFFF]/g, "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&apos;");
}

/**
 * Export French→Spanish translation units as a standards-compliant TMX 1.4 document.
 */
export function formatBatchTmx(items) {
  const list = Array.isArray(items) ? items : [];
  const tus = list
    .map((it, idx) => {
      const id = escapeXml(it.row?.key || it.index || String(idx + 1));
      const fr = escapeXml(it.sourceText || "");
      const es = escapeXml(it.translation || "");
      return [
        `    <tu tuid="${id}">`,
        `      <tuv xml:lang="fr"><seg>${fr}</seg></tuv>`,
        `      <tuv xml:lang="es"><seg>${es}</seg></tuv>`,
        `    </tu>`,
      ].join("\n");
    })
    .join("\n");

  return [
    `<?xml version="1.0" encoding="UTF-8"?>`,
    `<tmx version="1.4">`,
    `  <header creationtool="web-ai-showcase" creationtoolversion="1.0" datatype="PlainText" segtype="sentence" adminlang="en" srclang="fr" o-tmf="OPUS-MT-FR-ES"/>`,
    `  <body>`,
    tus,
    `  </body>`,
    `</tmx>`,
    "",
  ].join("\n");
}

/**
 * Escape Markdown table cell pipes and newlines.
 */
export function escapeMarkdownCell(val) {
  return String(val ?? "")
    .replace(/\r?\n/g, " ")
    .replace(/\|/g, "\\|")
    .trim();
}

/**
 * Format translation items into a clean Markdown report table.
 */
export function formatBatchMarkdown(mode, items) {
  const list = Array.isArray(items) ? items : [];
  const lines = [
    `# OPUS-MT FR→ES Localization Report (${mode.toUpperCase()})`,
    "",
    `- Upstream: \`${UPSTREAM_MODEL}\` → \`${ONNX_REPO}\` (${DTYPE} ${DEVICE}, ${LICENSE_NAME})`,
    "",
    "| # | Metadata | French source | Spanish translation | ms |",
    "| --- | --- | --- | --- | --- |",
  ];
  for (let i = 0; i < list.length; i++) {
    const it = list[i];
    const num = escapeMarkdownCell(it.index || String(i + 1));
    const meta = escapeMarkdownCell(
      it.fileName ? `${it.fileName} · ${it.metaSummary || ""}` : it.metaSummary || "—",
    );
    const fr = escapeMarkdownCell(it.sourceText || "");
    const es = escapeMarkdownCell(it.translation || "");
    const ms = it.ms != null ? String(Math.round(it.ms)) : "—";
    lines.push(`| ${num} | ${meta} | ${fr} | ${es} | ${ms} |`);
  }
  return lines.join("\n") + "\n";
}

/**
 * Format overview translation segments into plain `.txt` (Spanish-only or bilingual FR+ES).
 */
export function formatTranslationTxt(segments, { bilingual = false } = {}) {
  const list = Array.isArray(segments) ? segments : [];
  if (!list.length) return "";
  if (!bilingual) {
    return list.map((s) => String(s.translation ?? "").trim()).filter(Boolean).join("\n") + "\n";
  }
  return (
    list
      .map((s) =>
        `[FR] ${String(s.source ?? "").trim()}\n[ES] ${String(s.translation ?? "").trim()}`
      )
      .join("\n\n") + "\n"
  );
}

/**
 * Format overview translation snapshot as JSON (uses `upstreamModel:`, never bare `model:`).
 */
export function formatTranslationJson({
  route = "models/opus-mt-fr-es/",
  mode = "overview",
  items = [],
  stats = {},
  numBeams = DEFAULT_NUM_BEAMS,
  lengthPenalty = DEFAULT_LENGTH_PENALTY,
  maxNewTokens = DEFAULT_MAX_NEW_TOKENS,
} = {}) {
  return (
    JSON.stringify(
      {
        route,
        mode,
        upstreamModel: UPSTREAM_MODEL,
        onnxRepo: ONNX_REPO,
        task: TASK,
        dtype: DTYPE,
        device: DEVICE,
        license: LICENSE_NAME,
        decoding: { numBeams, lengthPenalty, maxNewTokens },
        stats,
        items,
      },
      null,
      2,
    ) + "\n"
  );
}

/**
 * Format Practical batch output as an i18n JSON bundle (uses `upstreamModel:`, never bare `model:`).
 */
export function formatI18nJson({
  route = "models/opus-mt-fr-es/practical/",
  mode = "csv",
  items = [],
  stats = {},
  numBeams = DEFAULT_NUM_BEAMS,
} = {}) {
  const frLocale = {};
  const esLocale = {};
  (Array.isArray(items) ? items : []).forEach((it, idx) => {
    const key = it.row?.key || it.row?.id || `item_${it.index || idx + 1}`;
    frLocale[key] = it.sourceText || "";
    esLocale[key] = it.translation || "";
  });
  return (
    JSON.stringify(
      {
        route,
        mode,
        upstreamModel: UPSTREAM_MODEL,
        onnxRepo: ONNX_REPO,
        task: TASK,
        dtype: DTYPE,
        device: DEVICE,
        license: LICENSE_NAME,
        numBeams,
        stats,
        locales: { fr: frLocale, es: esLocale },
      },
      null,
      2,
    ) + "\n"
  );
}

/**
 * Format Multi-Model FR→ES→EN multi-hop relay audit rows into formula-safe CSV.
 */
export function formatRelayAuditCsv(items) {
  const list = Array.isArray(items) ? items : [];
  const head = [
    "preset_id",
    "fr_source",
    "es_direct_translation",
    "en_relay_translation",
    "en_reference",
    "bleu_pct",
    "chrf_pct",
    "word_overlap_pct",
    "numeric_parity_pct",
    "eur_to_usd_drift",
    "stage1_ms",
    "stage2_ms",
  ];
  const lines = [head.map(escapeCsvCell).join(",")];
  for (const it of list) {
    lines.push(
      [
        it.presetId || "",
        it.sourceText || "",
        it.spanishText || "",
        it.englishText || "",
        it.referenceEn || "",
        it.bleuPct != null ? Number(it.bleuPct).toFixed(1) : "",
        it.chrfPct != null ? Number(it.chrfPct).toFixed(1) : "",
        it.wordOverlapPct != null ? Number(it.wordOverlapPct).toFixed(1) : "",
        it.numericParityPct != null ? Number(it.numericParityPct).toFixed(1) : "",
        it.tgtHallucinatedUsd ? "yes" : "no",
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
 * Format Multi-Model FR→ES→EN multi-hop relay audit rows into Markdown.
 */
export function formatRelayAuditMarkdown(items) {
  const list = Array.isArray(items) ? items : [];
  const lines = [
    "# OPUS-MT FR→ES → OPUS-MT ES→EN Multi-Hop Semantic Fidelity Audit",
    "",
    `- Stage 1: \`${UPSTREAM_MODEL}\` → \`${ONNX_REPO}\` (${MODEL_SIZE_MB} MB ${DTYPE} ${DEVICE}, ${LICENSE_NAME})`,
    `- Stage 2: \`${STAGE2_UPSTREAM_MODEL}\` → \`${STAGE2_ONNX_REPO}\` (${STAGE2_SIZE_MB} MB ${STAGE2_DTYPE} ${DEVICE}, ${STAGE2_LICENSE})`,
    "",
    "| Preset | Spanish (Stage 1) | English Relay (Stage 2) | chrF · BLEU | Total ms |",
    "| --- | --- | --- | --- | --- |",
  ];
  for (const it of list) {
    const tot = Math.round((it.stage1Ms || 0) + (it.stage2Ms || 0));
    lines.push(
      `| ${escapeMarkdownCell(it.presetId)} | ${escapeMarkdownCell(it.spanishText)} | ${
        escapeMarkdownCell(it.englishText)
      } | ${Number(it.chrfPct ?? 0).toFixed(1)}% · ${
        Number(it.bleuPct ?? 0).toFixed(1)
      }% | ${tot} ms |`,
    );
  }
  return lines.join("\n") + "\n";
}

/**
 * Format a Multi-Model FR→ES→EN semantic relay audit snapshot as JSON (uses `upstreamModel:`).
 */
export function formatRelayAuditJson(snapshot) {
  return (
    JSON.stringify(
      {
        route: "models/opus-mt-fr-es/multi-model/",
        combinedFirstVisitMB: COMBINED_MULTI_MB,
        combinedOnnxMB: COMBINED_ONNX_MB,
        stage1DirectFrEs: {
          upstreamModel: UPSTREAM_MODEL,
          onnxRepo: ONNX_REPO,
          dtype: DTYPE,
          device: DEVICE,
          license: LICENSE_NAME,
          ...(snapshot?.stage1Stats || {}),
        },
        stage2RelayEsEn: {
          upstreamModel: STAGE2_UPSTREAM_MODEL,
          onnxRepo: STAGE2_ONNX_REPO,
          dtype: STAGE2_DTYPE,
          device: DEVICE,
          license: STAGE2_LICENSE,
          ...(snapshot?.stage2Stats || {}),
        },
        presetId: snapshot?.presetId || "custom",
        sourceFrench: snapshot?.sourceText || "",
        directSpanish: snapshot?.spanishText || "",
        relayEnglish: snapshot?.englishText || "",
        referenceEnglish: snapshot?.referenceEn || "",
        fidelityMetrics: snapshot?.fidelity || null,
        numericParity: snapshot?.numericParity || null,
      },
      null,
      2,
    ) + "\n"
  );
}

// ── Curated Presets Across All 5 Routes ──────────────────────────────────────

export const OVERVIEW_PRESETS = [
  {
    id: "news-diacritics",
    title: "News & Diacritics (é è ê ç œ)",
    sub: "Guillemets · question → ¿…?",
    text:
      "Le cœur de cette œuvre française réunit des chercheurs européens à Lyon et Madrid. Est-ce que le réseau ferroviaire réduira les émissions dès l'automne ? « C'est une étape décisive », souligne la directrice.",
  },
  {
    id: "formal-vous",
    title: "Formal vous & Support (¿ / ¡ / €)",
    sub: "vous→usted · 149,50 €",
    text:
      "Bonjour Madame, pourriez-vous nous confirmer le remboursement de 149,50 € avant vendredi ? Quelle rapidité ! Nous vous remercions chaleureusement pour votre aide.",
  },
  {
    id: "faux-amis",
    title: "Romance Faux Amis (Zero-Pivot)",
    sub: "embarrassé · subir · attendre",
    text:
      "Le voyageur était très embarrassé d'avoir fait attendre son collègue. Ils ont dû subir deux heures de retard avant d'atteindre la gare.",
  },
  {
    id: "gastronomy-oe",
    title: "Gastronomy & Ligatures (œ ç ù)",
    sub: "bœuf · garçon · où · crème",
    text:
      "Le jeune garçon nous a montré où le chef prépare le bœuf bourguignon et les œufs pochés. Grâce à une recette traditionnelle, chaque plat garde sa fraîcheur.",
  },
  {
    id: "webai-privacy",
    title: "Zero-Pivot Web AI Copy",
    sub: "Direct FR→ES · offline WASM",
    text:
      "Ce traducteur neuronal convertit directement le français vers l'espagnol sans passer par l'anglais. Vos documents confidentiels restent intégralement sur votre appareil, même hors ligne.",
  },
];

export const BASICS_PRESETS = [
  {
    id: "formal-request",
    title: "Formal vous Conditional",
    sub: "Register + inverted ¿…?",
    text:
      "Pourriez-vous nous confirmer si la nouvelle directrice technique participera à la réunion de mardi à Barcelone ?",
  },
  {
    id: "faux-amis-clause",
    title: "Faux Amis in Context",
    sub: "embarrassé + attendre + subir",
    text:
      "Bien qu'il soit embarrassé par ce contretemps, il refuse de subir davantage de retards en attendant une réponse officielle.",
  },
  {
    id: "gender-agreement",
    title: "Gender & Negation",
    sub: "ne… pas + feminine agreement",
    text:
      "La nouvelle chercheuse française n'a pas encore publié la version définitive de son étude sur les énergies renouvelables.",
  },
  {
    id: "ligatures-exclaim",
    title: "Ligatures & Exclamation",
    sub: "cœur · œuvre · ¡…!",
    text:
      "Quelle merveilleuse surprise ! Le cœur de cette œuvre reste profondément fidèle à l'esprit original du roman.",
  },
];

export const COGNATE_WORD_PROBES = [
  {
    word: "embarrassé",
    kind: "faux ami",
    morphology: "Means embarrassed (NOT ES embarazada = pregnant)",
  },
  {
    word: "constipé",
    kind: "faux ami",
    morphology: "Means constipated (NOT ES constipado = having a cold)",
  },
  {
    word: "subir",
    kind: "faux ami",
    morphology: "Means to undergo/suffer (NOT ES subir = go up)",
  },
  {
    word: "attendre",
    kind: "faux ami",
    morphology: "Means to wait (NOT ES atender = assist/attend)",
  },
  {
    word: "cœur",
    kind: "ligature œ",
    morphology: "French œ ligature → Spanish corazón",
  },
  {
    word: "chef-d'œuvre",
    kind: "elision + œ",
    morphology: "Hyphen + elision d' + œ ligature → obra maestra",
  },
  {
    word: "français",
    kind: "cedilla ç",
    morphology: "Cedilla ç before a → Spanish francés",
  },
  {
    word: "garçon",
    kind: "cedilla ç",
    morphology: "Cedilla ç before o → chico / camarero",
  },
  {
    word: "où",
    kind: "grave ù",
    morphology: "Only common French word with ù → dónde",
  },
  {
    word: "rendez-vous",
    kind: "compound",
    morphology: "Hyphenated French compound → cita",
  },
];

export const REGISTER_GENDER_PAIRS = [
  {
    id: "vous-vs-tu",
    title: "Register: vous vs tu",
    sub: "usted vs tú in Spanish",
    labelA: "Formal (vous)",
    labelB: "Informal (tu)",
    inputA: "Pourriez-vous m'indiquer où se trouve votre bureau, s'il vous plaît ?",
    inputB: "Peux-tu m'indiquer où se trouve ton bureau, s'il te plaît ?",
    note:
      "Direct FR→ES maps polite French vous directly onto Spanish usted/su without collapsing register through English 'you'.",
  },
  {
    id: "gender-agreement",
    title: "Grammatical Gender (F vs M)",
    sub: "la nouvelle vs le nouvel",
    labelA: "Feminine subject",
    labelB: "Masculine subject",
    inputA: "La nouvelle ingénieure française est très compétente et prête pour la réunion.",
    inputB: "Le nouvel ingénieur français est très compétent et prêt pour la réunion.",
    note:
      "Because both French and Spanish mark noun/adjective gender, direct zero-pivot decoding preserves feminine vs masculine morphology without English gender loss.",
  },
  {
    id: "faux-ami-vs-cognate",
    title: "Faux Amis vs True Cognates",
    sub: "subir / attendre vs conférence",
    labelA: "Romance false friends",
    labelB: "Transparent cognates",
    inputA: "Nous avons dû subir de longs retards en attendant le train à la gare.",
    inputB:
      "Nous avons décidé d'organiser une conférence internationale sur l'architecture moderne.",
    note:
      "Contrasts Romance false friends (subir → sufrir, attendre → esperar) against high-overlap French–Spanish cognates.",
  },
  {
    id: "inverted-punct",
    title: "Inverted Punctuation (¿ / ¡)",
    sub: "Declarative vs ¿…? / ¡…!",
    labelA: "Declarative statement",
    labelB: "Exclamation + question",
    inputA: "Cette traduction directe du français vers l'espagnol fonctionne hors ligne.",
    inputB:
      "Incroyable ! Est-ce que cette traduction directe du français vers l'espagnol fonctionne vraiment hors ligne ?",
    note:
      "Tests whether MarianMT inserts Spanish opening inverted marks (¡ and ¿) automatically from French closing ! and ?.",
  },
];

export const PRACTICAL_SRT_SAMPLE = `1
00:00:01,000 --> 00:00:04,200
Bienvenue dans notre atelier de traduction neuronale hors ligne.

2
00:00:04,600 --> 00:00:08,100
Un Web Worker exécute le modèle directement dans votre navigateur.

3
00:00:08,500 --> 00:00:12,000
Est-ce que vos sous-titres quittent votre appareil ? Jamais !

4
00:00:12,400 --> 00:00:16,200
La confidentialité reste garantie, même sans connexion Internet.

5
00:00:16,600 --> 00:00:20,000
Exportez ensuite vos fichiers SRT, CSV ou JSON en un seul clic.`;

export const PRACTICAL_CSV_SAMPLE = `key,fr_string,context,max_chars
nav.save,"Enregistrer les modifications",Button,32
nav.cancel,"Annuler la traduction en cours",Button,36
banner.privacy,"Vos documents restent privés sur votre appareil hors ligne.",Banner,72
subtitles.ready,"Les sous-titres français sont prêts pour l'exportation.",Toast,64
billing.refund,"Remboursement confirmé : 149,50 € sous trois jours ouvrés.",Email,72`;

export const PRACTICAL_JSON_SAMPLE = JSON.stringify(
  {
    "app.title": "Studio de traduction hors ligne",
    "app.subtitle": "Traduction directe du français vers l'espagnol sur votre appareil.",
    "action.export": "Exporter les sous-titres traduits",
    "status.privacy": "Confidentialité totale grâce au traitement local en Web Worker.",
    "billing.amount": "Montant total réglé : 149,50 € toutes taxes comprises.",
  },
  null,
  2,
);

export const PRACTICAL_TXT_SAMPLE =
  `Le modèle OPUS-MT FR→ES traduit le français directement vers l'espagnol dans un Web Worker dédié, sans serveur distant.

Vos sous-titres, tables de localisation et courriels confidentiels restent entièrement sur votre appareil, avec un contrôle clair de la confidentialité.

Grâce à la quantification q8 en WebAssembly, chaque phrase est traduite en quelques centaines de millisecondes hors ligne.`;

export const PRACTICAL_GLOSSARY_SAMPLE = `hors ligne => sin conexión
sous-titres => subtítulos
confidentialité => privacidad
appareil => dispositivo
Web Worker => Web Worker`;

const LONG_FR_SENTENCE =
  "Le conseil européen de recherche linguistique a confirmé aujourd'hui que les systèmes de traduction neuronale directe entre le français et l'espagnol améliorent nettement la préservation du registre formel, de l'accord de genre et des expressions idiomatiques sans passer par l'anglais. ";

export const WILD_STRESS_PROBES = [
  {
    id: "idioms-fr",
    title: "French Idioms vs Literal",
    category: "Idioms",
    metricLabel: "Figurative transfer",
    labelA: "Idiomatic French",
    labelB: "Literal French paraphrase",
    inputA:
      "Il pleut des cordes aujourd'hui et j'ai un chat dans la gorge, donc je donne ma langue au chat.",
    inputB:
      "Il pleut très fort aujourd'hui et j'ai mal à la gorge, donc j'abandonne et je ne connais pas la réponse.",
    note:
      "Tests whether OPUS-MT FR→ES maps classic French idioms (pleuvoir des cordes, avoir un chat dans la gorge, donner sa langue au chat) idiomatically or calques them word-for-word.",
  },
  {
    id: "quebec-regional",
    title: "Québécois vs Metropolitan FR",
    category: "Regional",
    metricLabel: "Dialect shift",
    labelA: "Québécois French",
    labelB: "Metropolitan French",
    inputA:
      "On s'est stationné proche du dépanneur avec notre char pour magasiner une tuque avant le souper.",
    inputB:
      "Nous nous sommes garés près de l'épicerie avec notre voiture pour acheter un bonnet avant le dîner.",
    note:
      "Compares Quebec lexicon (dépanneur, char, magasiner, tuque, souper) against Metropolitan French equivalents in OPUS-MT training data.",
  },
  {
    id: "negation-subjunctive",
    title: "Double Negation & Subjunctive",
    category: "Syntax",
    metricLabel: "Polarity & mood",
    labelA: "Negated + subjunctive",
    labelB: "Affirmative indicative",
    inputA:
      "Je ne pense pas qu'il puisse venir avant demain, bien qu'il n'ait jamais manqué aucune réunion importante.",
    inputB:
      "Je pense qu'il peut venir demain, car il assiste toujours à chaque réunion importante.",
    note:
      "Probes whether Spanish subjunctive mood (pueda / haya) and negative polarity (nunca / ninguna) survive zero-pivot FR→ES decoding.",
  },
  {
    id: "code-switching",
    title: "FR / ES / EN Code-Switching",
    category: "Code-Switch",
    metricLabel: "Trilingual noise",
    labelA: "Trilingual Slack message",
    labelB: "Clean French equivalent",
    inputA:
      "On va merger la pull request avant el despliegue de production porque le pipeline CI est déjà green.",
    inputB:
      "Nous allons fusionner la demande de modification avant le déploiement en production car le pipeline d'intégration continue est déjà vert.",
    note:
      "Tests how MarianMT handles mixed French, Spanish, and English engineering slang in one sentence.",
  },
  {
    id: "diacritic-drop",
    title: "Stripped Diacritics vs Full FR",
    category: "Orthography",
    metricLabel: "Accent robustness",
    labelA: "ASCII-stripped French",
    labelB: "Proper French diacritics",
    inputA: "Ou est passe l'oeuvre du garcon francais? Le cout depasse deja 149,50 euros!",
    inputB: "Où est passée l'œuvre du garçon français ? Le coût dépasse déjà 149,50 euros !",
    note:
      "Measures how missing French accents/cedillas/ligatures (ou/oeuvre/garcon/francais/cout) affect Spanish lexical choice and inverted punctuation.",
  },
  {
    id: "truncation-512",
    title: "512-Token Truncation Boundary",
    category: "Truncation",
    metricLabel: ">512 tok clip",
    labelA: "Short baseline (<60 tok)",
    labelB: "Oversized French doc (>550 tok)",
    inputA:
      "La traduction directe du français vers l'espagnol tient facilement dans la fenêtre de 512 tokens. La fin de la phrase reste intacte.",
    inputB: LONG_FR_SENTENCE.repeat(12) +
      "Phrase finale critique : le montant garanti est de 999 euros.",
    note:
      "MarianMT has max_position_embeddings=512. Variant B exceeds 512 SentencePiece tokens so the final sentence is clipped before the encoder sees it.",
  },
];

export const FALSE_FRIENDS = [
  {
    id: "embarrasse",
    term: "embarrassé",
    trap: "embarazado/a (pregnant)",
    meaning: "avergonzado / incómodo (embarrassed)",
    sentence: "Marc était très embarrassé devant ses collègues après son erreur.",
    trapRe: /\bembarazad[oa]s?\b/i,
    correctRe: /\b(?:avergonzad|incómod|incomod|turbado|apurad|molest|confundid|desconcertad)/i,
  },
  {
    id: "constipe",
    term: "constipé",
    trap: "constipado (having a cold)",
    meaning: "estreñido (constipated)",
    sentence: "Le patient a dit au médecin qu'il était constipé depuis trois jours.",
    trapRe: /\b(?:constipad[oa]s?|resfriad[oa]s?|acatarrad[oa]s?)\b/i,
    correctRe: /\bestreñid[oa]s?\b/i,
  },
  {
    id: "subir",
    term: "subir",
    trap: "subir (to go up / climb)",
    meaning: "sufrir / soportar / padecer (undergo)",
    sentence: "Les voyageurs ont dû subir trois heures de retard à l'aéroport.",
    trapRe: /\b(?:subir|subi[óo]|subieron|subiendo|subimos)\b/i,
    correctRe: /\b(?:sufr|soport|padec|aguant|experiment|somet|afront)/i,
  },
  {
    id: "attendre",
    term: "attendre",
    trap: "atender (to assist / serve)",
    meaning: "esperar (to wait)",
    sentence: "Nous allons attendre notre ami devant la gare centrale jusqu'à midi.",
    trapRe: /\b(?:atender|atiend|atend[ií]|atendiendo)\b/i,
    correctRe: /\besper/i,
  },
  {
    id: "quitter",
    term: "quitter",
    trap: "quitar (to remove / take away)",
    meaning: "dejar / abandonar / salir de (leave)",
    sentence: "Elle a décidé de quitter son ancien emploi pour lancer son entreprise.",
    trapRe: /\b(?:quitar|quit[óoaé]|quitando)\b/i,
    correctRe: /\b(?:dej|abandon|renunci|salir|sali[óo]|march)/i,
  },
  {
    id: "salir",
    term: "salir",
    trap: "salir (to go out / exit)",
    meaning: "ensuciar / manchar (to make dirty)",
    sentence: "Ne marche pas dans la boue, tu vas salir tes chaussures neuves.",
    trapRe: /\b(?:salir|saldr|sali[óo]|sales?\b)/i,
    correctRe: /\b(?:ensuci|manch)/i,
  },
  {
    id: "entendre",
    term: "entendre",
    trap: "entender (to understand)",
    meaning: "oír / escuchar (to hear)",
    sentence: "Depuis la fenêtre ouverte, on peut entendre les cloches de l'église.",
    trapRe: /\b(?:entend|entiend)/i,
    correctRe: /\b(?:o[ií]r|oye|oyen|oigo|oy[óo]|escuch)/i,
  },
  {
    id: "regarder",
    term: "regarder",
    trap: "guardar (to keep / save)",
    meaning: "mirar / ver (to look at / watch)",
    sentence: "Les enfants aiment regarder les étoiles pendant les nuits d'été.",
    trapRe: /\bguard/i,
    correctRe: /\b(?:mir|ver|ven|observ|contempl)/i,
  },
];

export const MULTI_MODEL_PRESETS = [
  {
    id: "euro-invoice",
    title: "Invoice & Euro Parity (149,50 €)",
    sub: "FR → ES → EN numeric audit",
    text:
      "Bonjour Madame, le remboursement de 149,50 € pour la facture du 29/11/2026 sera crédité sur votre compte sous trois jours ouvrés.",
    referenceEn:
      "Hello Madam, the refund of 149.50 EUR for the invoice dated 29/11/2026 will be credited to your account within three business days.",
  },
  {
    id: "faux-amis-relay",
    title: "Faux Amis Relay Check",
    sub: "embarrassé + attendre survival",
    text:
      "Marc était très embarrassé d'avoir fait attendre ses collègues devant la gare pendant quarante minutes.",
    referenceEn:
      "Marc was very embarrassed to have kept his colleagues waiting in front of the station for forty minutes.",
  },
  {
    id: "formal-support",
    title: "Formal vous & Inverted ¿…?",
    sub: "Polite support question",
    text:
      "Pourriez-vous nous indiquer si votre équipe participera à la conférence technique de Barcelone la semaine prochaine ?",
    referenceEn:
      "Could you let us know whether your team will attend the technical conference in Barcelona next week?",
  },
  {
    id: "cultural-news",
    title: "Cultural News & œ Ligature",
    sub: "cœur · œuvre · Lyon/Madrid",
    text:
      "Le cœur de cette œuvre française explore l'histoire commune des musiciens de Lyon et de Madrid au dix-neuvième siècle.",
    referenceEn:
      "The heart of this French work explores the shared history of musicians from Lyon and Madrid in the nineteenth century.",
  },
  {
    id: "offline-privacy",
    title: "Local WebAssembly Privacy",
    sub: "Two-worker zero-server check",
    text:
      "Ce traducteur neuronal fonctionne entièrement sur votre appareil en WebAssembly, afin que vos documents confidentiels ne quittent jamais le navigateur.",
    referenceEn:
      "This neural translator runs entirely on your device in WebAssembly, so your confidential documents never leave the browser.",
  },
];
