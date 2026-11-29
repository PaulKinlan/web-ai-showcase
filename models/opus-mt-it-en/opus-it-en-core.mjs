// Pure, Node-testable domain core for OPUS-MT IT→EN (Helsinki-NLP/opus-mt-it-en → Xenova/opus-mt-it-en).
// Zero DOM or browser globals: runs identically in the Web Worker, browser pages, and Node unit tests.

export const SLUG = "opus-mt-it-en";
export const UPSTREAM_MODEL = "Helsinki-NLP/opus-mt-it-en";
export const ONNX_REPO = "Xenova/opus-mt-it-en";
export const TASK = "translation";
export const DTYPE = "q8";
export const DEVICE = "wasm";
export const RUNTIME = "transformers.js";
export const LICENSE_NAME = "Apache-2.0";
export const LICENSE_URL = "https://www.apache.org/licenses/LICENSE-2.0";

// Verified live via https://huggingface.co/api/models/Xenova/opus-mt-it-en?blobs=true
export const ENCODER_BYTES = 60_773_278; // onnx/encoder_model_quantized.onnx
export const DECODER_BYTES = 68_147_852; // onnx/decoder_model_merged_quantized.onnx
export const MODEL_TOTAL_BYTES = ENCODER_BYTES + DECODER_BYTES; // 128,921,130 B (128.92 MB q8 ONNX)
export const MODEL_SIZE_MB = 128.92;
export const TOKENIZER_BYTES = 7_942_314; // tokenizer.json
export const CONFIG_BYTES = 1_376 + 293 + 280 + 74; // config + generation + tokenizer_config + special_tokens_map
export const FIRST_VISIT_BYTES = MODEL_TOTAL_BYTES + TOKENIZER_BYTES + CONFIG_BYTES; // 136,865,467 B
export const FIRST_VISIT_MB = 136.87;

// Verified live via https://huggingface.co/Xenova/opus-mt-it-en/raw/main/config.json
export const MODEL_VOCAB_SIZE = 80_379;
export const MODEL_MAX_LENGTH = 512;
export const ENCODER_LAYERS = 6;
export const DECODER_LAYERS = 6;
export const D_MODEL = 512;
export const ATTENTION_HEADS = 8;
export const FFN_DIM = 2048;
export const PAD_TOKEN_ID = 80_378;
export const DECODER_START_TOKEN_ID = 80_378;
export const EOS_TOKEN_ID = 0;
export const DEFAULT_CONFIG_BEAMS = 6;

// Upstream Helsinki-NLP/opus-mt-it-en evaluation benchmarks (OPUS-2019-12-18)
export const BENCHMARKS = {
  newssyscomb2009Bleu: 35.3,
  newssyscomb2009Chrf: 0.600,
  newstest2009Bleu: 34.0,
  newstest2009Chrf: 0.594,
  tatoebaBleu: 70.9,
  tatoebaChrf: 0.808,
};

// Stage 2: DeBERTa-v3 Zero-Shot NLI Topic & Tone Auditor (reuses ../zero-shot-text/worker.js)
// Verified live via https://huggingface.co/api/models/Xenova/nli-deberta-v3-xsmall?blobs=true
export const STAGE2_UPSTREAM_MODEL = "Xenova/nli-deberta-v3-xsmall";
export const STAGE2_ONNX_REPO = "Xenova/nli-deberta-v3-xsmall";
export const STAGE2_DTYPE = "q8";
export const STAGE2_ONNX_BYTES = 87_246_587; // onnx/model_quantized.onnx
export const STAGE2_SIZE_MB = 87.25;
export const STAGE2_LICENSE = "MIT";
export const COMBINED_MULTI_MB = 216.17; // 128.92 + 87.25 MB q8 ONNX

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
      "Shared 80,379-piece IT/EN vocabulary preserves Italian accents (à è é ì ò ù), elided apostrophes (dell', un'), and splits double clitics (gli + elo, dam + melo).",
  },
  {
    step: "2. 6-Layer Encoder",
    detail:
      "encoder_model_quantized.onnx (60.77 MB q8): d_model=512, 8 heads, Swish FFN=2048, static sinusoidal positions up to 512 tokens.",
  },
  {
    step: "3. 6-Layer Decoder",
    detail:
      "decoder_model_merged_quantized.onnx (68.15 MB q8): KV-cached cross-attention recovers omitted Italian pro-drop subjects and resolves subjunctive mood.",
  },
  {
    step: "4. Beam & Length Penalty",
    detail:
      "num_beams=1 for fast greedy streaming, or 2–4 (config default 6) with length_penalty (0.5–2.0) to tune concise vs expanded English phrasing.",
  },
];

// ── Italian Sentence Splitter ────────────────────────────────────────────────

const IT_ABBREVIATIONS = new Set([
  "sig",
  "sig.ra",
  "sigg",
  "dott",
  "dott.ssa",
  "dr",
  "dr.ssa",
  "prof",
  "prof.ssa",
  "ing",
  "avv",
  "arch",
  "rag",
  "geom",
  "on",
  "sen",
  "ecc",
  "es",
  "p.es",
  "cfr",
  "pag",
  "pagg",
  "vol",
  "cap",
  "art",
  "fig",
  "n",
  "nr",
  "tel",
  "cell",
  "uff",
  "dip",
  "s.r.l",
  "s.p.a",
  "s.n.c",
  "u.s.a",
  "u.e",
  "a.c",
  "d.c",
  "gen",
  "feb",
  "mar",
  "apr",
  "mag",
  "giu",
  "lug",
  "ago",
  "set",
  "ott",
  "nov",
  "dic",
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
 * Split Italian prose into MarianMT-safe sentences while preserving Italian abbreviations
 * (Sig., Dott.ssa, Prof., p.es., S.r.l., ecc.), initials (G. B.), decimal numbers, and guillemets («...»).
 */
export function splitItalianSentences(text, { maxChars = 260 } = {}) {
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
        const isEccBoundary = lowerWord === "ecc" && /^[\p{Lu}"'«“]/u.test(after);
        if ((IT_ABBREVIATIONS.has(lowerWord) || /^\p{Lu}$/u.test(lastWord)) && !isEccBoundary) {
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

// ── Italian Morphology, Enclitics, Elisions & Register Diagnostics ───────────

const IT_ACCENT_RE = /[àèéìíîòóùúÀÈÉÌÍÎÒÓÙÚ]/g;
const IT_ELISION_RE =
  /\b(?:l|un|nell|dell|all|dall|sull|coll|bell|quell|quest|tutt|anch|c|d|m|t|s|v|n)['’][\p{L}]+/giu;
const IT_ENCLITIC_RE =
  /\b[\p{L}]{2,}(?:glielo|gliela|glieli|gliele|gliene|melo|mela|meli|mele|mene|telo|tela|teli|tele|tene|celo|cela|celi|cele|cene|velo|vela|veli|vele|vene|selo|sela|seli|sele|sene|mmi|tti|ssi|cci|vvi|gli)\b|\b(?:andarsene|andiamocene|farglielo|dirglielo|dammelo|dammela|dimmelo|portamelo|mandamelo|mangiarselo|metterselo|farlo|farla|farli|farle|dirlo|dirla|avendolo|avendoglielo|essendosi|vederci|sentirci|prendilo|prendila|guardalo|guardala)\b/giu;
const IT_ARTICULATED_PREP_RE =
  /\b(?:del|dello|della|dei|degli|delle|al|allo|alla|ai|agli|alle|dal|dallo|dalla|dai|dagli|dalle|nel|nello|nella|nei|negli|nelle|sul|sullo|sulla|sui|sugli|sulle|col|coi)\b/giu;
const IT_LEI_FORMAL_RE =
  /\b(?:Lei|Le|Suo|Sua|Suoi|Sue|Egregio|Gentile|Spettabile|Cordiali saluti)\b/g;
const IT_TU_INFORMAL_RE = /\b(?:tu|ti|te|tuo|tua|tuoi|tue|ciao|dimmi|dammi|vieni|stai)\b/gi;
const IT_WORD_RE = /[\p{L}][\p{L}'’\-]*/gu;

/**
 * Analyze Italian source morphology: accents, apostrophe elisions (l', dell', un'),
 * enclitic pronoun clusters (glielo, dammelo), articulated prepositions, and Lei/tu register.
 */
export function analyzeItalianMorphology(text) {
  const src = String(text ?? "");
  const accents = src.match(IT_ACCENT_RE) || [];
  const elisions = src.match(IT_ELISION_RE) || [];
  const enclitics = src.match(IT_ENCLITIC_RE) || [];
  const artPreps = src.match(IT_ARTICULATED_PREP_RE) || [];
  const words = src.match(IT_WORD_RE) || [];

  const leiMatches = src.match(IT_LEI_FORMAL_RE) || [];
  const tuMatches = src.match(IT_TU_INFORMAL_RE) || [];

  let registerLabel = "neutral";
  if (leiMatches.length > 0 && tuMatches.length === 0) registerLabel = "Lei (formal)";
  else if (tuMatches.length > 0 && leiMatches.length === 0) registerLabel = "tu (informal)";
  else if (leiMatches.length > 0 && tuMatches.length > 0) registerLabel = "mixed Lei/tu";

  const uniqueEnclitics = [...new Set(enclitics.map((w) => w.toLowerCase()))];
  const uniqueElisions = [...new Set(elisions.map((w) => w.toLowerCase()))];

  const parts = [];
  if (uniqueEnclitics.length > 0) {
    parts.push(`${uniqueEnclitics.length} enclitic${uniqueEnclitics.length === 1 ? "" : "s"}`);
  }
  if (elisions.length > 0) {
    parts.push(`${elisions.length} elision${elisions.length === 1 ? "" : "s"}`);
  }
  if (artPreps.length > 0) {
    parts.push(`${artPreps.length} art. prep${artPreps.length === 1 ? "" : "s"}`);
  }
  if (accents.length > 0) {
    parts.push(`${accents.length} accent${accents.length === 1 ? "" : "s"}`);
  }

  return {
    accentCount: accents.length,
    elisionCount: elisions.length,
    elisions: uniqueElisions,
    encliticCount: uniqueEnclitics.length,
    enclitics: uniqueEnclitics,
    articulatedPrepCount: artPreps.length,
    wordCount: words.length,
    leiCount: leiMatches.length,
    tuCount: tuMatches.length,
    registerLabel,
    summaryNote: parts.length > 0 ? parts.join(" · ") : "Standard Italian orthography",
  };
}

// ── Glossary Parsing & Hit Coverage Diagnostics ──────────────────────────────

/**
 * Parse glossary lines of the form `italian => english`, `italian -> english`, `italian = english`,
 * `italian\tenglish`, or `italian,english`.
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
 * Evaluate how many glossary source terms appear in the Italian source and whether their expected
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
 * tok/s, and Italian source morphology analytics.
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
  const italian = analyzeItalianMorphology(src);

  return {
    srcWords,
    tgtWords,
    srcChars,
    tgtChars,
    charExpansionPct,
    fertility,
    tokensPerSec,
    italian,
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
  return String(tok ?? "").replace(/,/g, ".");
}

/**
 * Compute numeric/digit parity between Italian source and English translation,
 * treating Italian decimal commas (`37,5`) and English decimal points (`37.5`) as equivalent.
 */
export function computeNumericParity(sourceIt, targetEn) {
  const numsOrig = (String(sourceIt ?? "").match(/\d+(?:[.,]\d+)?/g) || []).map(normalizeNumToken);
  const numsTgt = (String(targetEn ?? "").match(/\d+(?:[.,]\d+)?/g) || []).map(normalizeNumToken);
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
 * Score a live English translation of an Italian false-friend sentence against its look-alike trap
 * vs true meaning. Pure regex over actual model output — never a canned result.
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

/**
 * Dynamically map Stage 2 DeBERTa-v3 NLI class probabilities (`contradiction`, `neutral`, `entailment`)
 * from `res.classNames` (id2label order) so no fixed index order is ever assumed.
 */
export function mapNliClassProbabilities(nliRows = [], classNames = []) {
  const names = Array.isArray(classNames) && classNames.length
    ? classNames.map((n) => String(n).toLowerCase())
    : ["contradiction", "neutral", "entailment"];

  const entIdx = names.indexOf("entailment");
  const neuIdx = names.indexOf("neutral");
  const conIdx = names.indexOf("contradiction");

  const rows = (Array.isArray(nliRows) ? nliRows : []).map((row) => {
    const probs = Array.isArray(row?.probs) ? row.probs.map(Number) : [];
    const logits = Array.isArray(row?.logits) ? row.logits.map(Number) : [];
    const safeProb = (idx) => (idx >= 0 && Number.isFinite(probs[idx]) ? probs[idx] : 0);
    return {
      label: String(row?.label ?? ""),
      entailment: safeProb(entIdx),
      neutral: safeProb(neuIdx),
      contradiction: safeProb(conIdx),
      probs,
      logits,
    };
  });

  return { classNames: names, rows };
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
    const segs = splitItalianSentences(normalized, { maxChars: 240 });
    segs.forEach((s, idx) => {
      items.push({ index: String(idx + 1), metaSummary: `Sentence ${idx + 1}`, sourceText: s });
    });
  }

  if (items.length === 0) throw new Error("No Italian text lines found to translate.");
  return items;
}

// ── Ragged-Safe RFC 4180 CSV/TSV Parser & OWASP Formula-Safe Exporters ───────

function scoreItalianColumn(header, values) {
  let score = 0;
  const h = String(header || "").trim().toLowerCase();
  if (
    /^(?:it|ita|italian|italiano|it_string|it_text|source_it|testo|frase|messaggio|copy|message|title|description|body|text|label)$/
      .test(h)
  ) {
    score += 120;
  } else if (/italian|italiano|it_|_it|testo|frase|copy|text|label|desc|msg|prompt/.test(h)) {
    score += 70;
  }
  if (
    /^(?:id|key|sku|code|screen|max_chars|limit|price|url|status|date|priority|priorita)$/.test(h)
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
    if (/[àèéìòù]/i.test(v)) wordBonus += 15;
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
    const s = scoreItalianColumn(h, rows.map((r) => r[h]));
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
      "it_source",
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

  if (mode === "txt") {
    const cols = [
      "file",
      "item_index",
      "segment_label",
      "it_source",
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

  const safeHeaders = Array.isArray(headers) && headers.length > 0 ? headers : ["it_string"];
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
  { creationTool = "web-ai-showcase/opus-mt-it-en" } = {},
) {
  const list = Array.isArray(items) ? items : [];
  const header = [
    `<?xml version="1.0" encoding="UTF-8"?>`,
    `<tmx version="1.4">`,
    `  <header creationtool="${
      escapeXml(creationTool)
    }" creationtoolversion="1.0" datatype="PlainText" segtype="sentence" adminlang="en" srclang="it" o-tmf="OPUS-MT">`,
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
      `      <tuv xml:lang="it"><seg>${src}</seg></tuv>`,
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
    `# OPUS-MT IT→EN Localization Export (${String(mode || "batch").toUpperCase()})`,
    ``,
    `- **Upstream model:** ${UPSTREAM_MODEL} (${ONNX_REPO}, ${LICENSE_NAME})`,
    `- **Runtime:** @huggingface/transformers@3.7.5 (WASM q8)`,
    `- **Items:** ${list.length}`,
    ``,
    `| # | Context | Italian Source | English Translation | ms |`,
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
  const itBundle = {};
  const enBundle = {};
  items.forEach((it, idx) => {
    const key = it.row?.key || it.row?.id || `${mode}_${it.index || idx + 1}`;
    itBundle[key] = it.sourceText ?? "";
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
        it: itBundle,
        en: enBundle,
      },
      items,
    },
    null,
    2,
  );
}

/**
 * Format plain TXT export (English-only or bilingual IT + EN).
 */
export function formatTranslationTxt(items = [], { bilingual = false } = {}) {
  const list = Array.isArray(items) ? items : [];
  if (bilingual) {
    return (
      list
        .map((it) => `[IT] ${it.source || it.sourceText || ""}\n[EN] ${it.translation || ""}`)
        .join("\n\n") + "\n"
    );
  }
  return list.map((it) => it.translation || "").filter(Boolean).join("\n\n") + "\n";
}

/**
 * Format Multi-Model IT→EN + DeBERTa-v3 Zero-Shot NLI Audit CSV (OWASP formula-safe, explicit headers on 0 rows).
 */
export function formatAuditCsv(items = []) {
  const cols = [
    "preset_id",
    "it_source",
    "en_translation",
    "top_topic",
    "top_topic_score",
    "top_tone",
    "top_tone_score",
    "entailment_prob",
    "contradiction_prob",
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
        it.topTopic ?? "",
        it.topTopicScore != null ? Number(it.topTopicScore).toFixed(4) : "",
        it.topTone ?? "",
        it.topToneScore != null ? Number(it.topToneScore).toFixed(4) : "",
        it.entailmentProb != null ? Number(it.entailmentProb).toFixed(4) : "",
        it.contradictionProb != null ? Number(it.contradictionProb).toFixed(4) : "",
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
 * Format Multi-Model IT→EN + Zero-Shot NLI Audit Markdown report.
 */
export function formatAuditMarkdown(items = []) {
  const list = Array.isArray(items) ? items : [];
  const lines = [
    `# IT → EN Translation + Zero-Shot Topic & Tone NLI Audit`,
    ``,
    `- **Stage 1:** \`${UPSTREAM_MODEL}\` (\`${ONNX_REPO}\`, ${LICENSE_NAME})`,
    `- **Stage 2:** \`${STAGE2_UPSTREAM_MODEL}\` (\`${STAGE2_ONNX_REPO}\`, ${STAGE2_LICENSE})`,
    ``,
    `| Preset | Italian Source | English Translation | Topic (score) | Tone (score) | Latency |`,
    `| --- | --- | --- | --- | --- | ---: |`,
  ];
  for (const it of list) {
    const topicCell = `${it.topTopic ?? "—"} (${
      it.topTopicScore != null ? `${(it.topTopicScore * 100).toFixed(1)}%` : "—"
    })`;
    const toneCell = `${it.topTone ?? "—"} (${
      it.topToneScore != null ? `${(it.topToneScore * 100).toFixed(1)}%` : "—"
    })`;
    const ms = Number(it.stage1Ms || 0) + Number(it.stage2Ms || 0);
    lines.push(
      `| ${escapeMarkdownCell(it.presetId ?? "")} | ${escapeMarkdownCell(it.sourceText ?? "")} | ${
        escapeMarkdownCell(it.translation ?? "")
      } | ${escapeMarkdownCell(topicCell)} | ${escapeMarkdownCell(toneCell)} | ${ms} ms |`,
    );
  }
  return lines.join("\n") + "\n";
}

/**
 * Format Multi-Model IT→EN + Zero-Shot NLI Audit JSON.
 */
export function formatAuditJson({
  presetId,
  sourceText,
  translation,
  topicScored,
  toneScored,
  topicNli,
  toneNli,
  classNames,
  numericParity,
  stage1Stats,
  stage2Stats,
}) {
  return JSON.stringify(
    {
      schemaVersion: 1,
      exportedAt: new Date().toISOString(),
      route: "models/opus-mt-it-en/multi-model/",
      presetId,
      stage1Translation: {
        upstreamModel: UPSTREAM_MODEL,
        onnxRepo: ONNX_REPO,
        license: LICENSE_NAME,
        runtime: "@huggingface/transformers@3.7.5 (WASM q8)",
        ...stage1Stats,
      },
      stage2ZeroShotNli: {
        upstreamModel: STAGE2_UPSTREAM_MODEL,
        onnxRepo: STAGE2_ONNX_REPO,
        license: STAGE2_LICENSE,
        runtime: "@huggingface/transformers@3.7.5 (WASM q8)",
        classNames,
        ...stage2Stats,
      },
      sourceText,
      translation,
      numericParity,
      topicAudit: {
        scored: topicScored,
        nli: topicNli,
      },
      toneAudit: {
        scored: toneScored,
        nli: toneNli,
      },
    },
    null,
    2,
  );
}

// ── Curated Presets Across All 5 Routes ──────────────────────────────────────

export const OVERVIEW_PRESETS = [
  {
    id: "news-tech",
    title: "News / Tech",
    sub: "Browser AI, privacy & accents",
    text:
      "Buongiorno! Oggi a Milano il cielo è sereno. I ricercatori del Politecnico hanno pubblicato un modello di traduzione neurale che funziona interamente nel browser, perché tutti i pesi restano nella cache locale del dispositivo.",
  },
  {
    id: "formal-lei",
    title: "Formal Letter (Lei)",
    sub: "Honorific Lei & abbreviations",
    text:
      "Gentile Dott.ssa Conti, Le scrivo per conto dell'Ing. Rossi per confermare la riunione di lunedì prossimo. Le chiediamo di portare i documenti firmati, p.es. il contratto e le fatture di marzo. Potrebbe confermarci la Sua disponibilità entro venerdì?",
  },
  {
    id: "cinema-dialogue",
    title: "Cinema Dialogue",
    sub: "Clitics, elisions & exclamations",
    text:
      "Ma davvero pensi che venga stasera? Non ci posso credere! Lo aspettiamo da tre anni e all'improvviso ci chiama da Napoli. Dimmelo con sincerità: glielo hai già detto oppure preferisci aspettare domani?",
  },
  {
    id: "support-ticket",
    title: "Support Ticket",
    sub: "Customer issue & euro decimals",
    text:
      "Salve, ho acquistato un portatile sul vostro sito giovedì scorso e da ieri non si accende più. Ho pagato €899,50 con carta, ma il caricabatterie si scalda troppo. Potete inviarmi un'etichetta di reso entro domani?",
  },
  {
    id: "recipe-imperatives",
    title: "Recipe (Enclitics)",
    sub: "Imperatives + clitic pronouns",
    text:
      "Taglia i pomodori a cubetti piccoli e mettili in una ciotola. Scalda l'olio extravergine in una padella larga, aggiungi l'aglio e lascialo dorare per due minuti. Scola la pasta al dente, versala nel sugo e servila subito.",
  },
];

export const BASICS_PRESETS = [
  {
    id: "clitic-cluster",
    title: "Double Clitic Clusters",
    sub: "glielo / dammelo / portamelo",
    text:
      "Dammelo subito e non dirglielo a nessuno; quando finisci la relazione, portamela in ufficio prima delle cinque.",
  },
  {
    id: "pro-drop-subject",
    title: "Pro-Drop Subject Recovery",
    sub: "Omitted Italian subject pronouns",
    text:
      "Siamo arrivati tardi perché abbiamo perso il treno regionale, ma abbiamo già avvisato i colleghi e domani invieremo il rapporto completo.",
  },
  {
    id: "subjunctive-mood",
    title: "Congiuntivo (Subjunctive)",
    sub: "Conditional & modal phrasing",
    text:
      "Spero che tu venga alla conferenza anche se dovesse piovere; se avessi più tempo, ti aiuterei volentieri a preparare le slide.",
  },
  {
    id: "elided-prepositions",
    title: "Elisions & Articulated Preps",
    sub: "nell', dell', all', sull'",
    text:
      "Nell'archivio dell'università abbiamo trovato un'antica lettera sull'astronomia che risale all'inizio dell'Ottocento.",
  },
];

export const ENCLITIC_WORD_PROBES = [
  {
    word: "glielo",
    morphology: "gli (to him/her) + lo (it) — combined clitic pronoun",
    kind: "enclitic",
  },
  {
    word: "dammelo",
    morphology: "da' (give, imp.) + me (to me) + lo (it) — consonant doubling",
    kind: "enclitic",
  },
  { word: "portamela", morphology: "porta (bring) + me (to me) + la (it, fem.)", kind: "enclitic" },
  {
    word: "andiamocene",
    morphology: "andiamo (let's go) + ce (us) + ne (from here)",
    kind: "enclitic",
  },
  {
    word: "farglielo",
    morphology: "fare (to do/make) + gli (to him/her) + lo (it)",
    kind: "enclitic",
  },
  {
    word: "avendoglielo",
    morphology: "avendo (having) + glielo (it to him/her)",
    kind: "enclitic",
  },
  {
    word: "nell'ufficio",
    morphology: "in + l' (elided article) + ufficio = in the office",
    kind: "elision",
  },
  {
    word: "dell'università",
    morphology: "di + l' + università (stressed final à)",
    kind: "elision",
  },
  {
    word: "parleremmo",
    morphology: "parl- + -eremmo (conditional, 1pl) = we would speak",
    kind: "conjugation",
  },
  { word: "perché", morphology: "acute accent é (closed e) = because / why", kind: "accent" },
];

export const MORPHOLOGY_PAIRS = [
  {
    id: "enclitic-vs-analytic",
    title: "Enclitic Pronoun Cluster vs Prepositional",
    sub: "dammelo / glielo vs explicit phrases",
    note:
      "Italian attaches indirect + direct object pronouns onto imperatives and infinitives (dammelo = da' + me + lo, farglielo = far + glielo). MarianMT must unpack one Italian token into multiple English words.",
    labelA: "Enclitic cluster (glielo / dammelo)",
    labelB: "Analytic phrasing (without clitics)",
    inputA: "Dammelo adesso e promettimi che non glielo racconterai mai.",
    inputB: "Dai questo libro a me adesso e prometti che non racconterai questa storia a Marco.",
  },
  {
    id: "pro-drop-vs-explicit",
    title: "Pro-Drop vs Explicit Subject",
    sub: "Verb ending carries person/number",
    note:
      "Italian usually omits subject pronouns (arriveremo = we will arrive, piove = it is raining). Watch whether the decoder infers the exact same English subject without explicit io/noi.",
    labelA: "Natural Italian pro-drop",
    labelB: "Explicit subject pronouns",
    inputA: "Partiamo domattina presto perché vogliamo visitare gli Uffizi prima di mezzogiorno.",
    inputB:
      "Noi partiamo domattina presto perché noi vogliamo visitare gli Uffizi prima di mezzogiorno.",
  },
  {
    id: "subjunctive-vs-indicative",
    title: "Congiuntivo (Subjunctive) vs Indicative",
    sub: "penso che sia vs so che è",
    note:
      "Verbs of opinion or doubt trigger the Italian subjunctive (che sia, che abbia). Compare how MarianMT renders hypothetical/uncertain clauses vs factual indicatives.",
    labelA: "Subjunctive (uncertainty)",
    labelB: "Indicative (certainty)",
    inputA: "Non sono sicuro che il sistema funzioni offline senza connessione.",
    inputB: "Sono sicuro che il sistema funziona offline senza connessione.",
  },
  {
    id: "lei-vs-tu",
    title: "Formal Lei vs Informal tu",
    sub: "Politeness encoded in verb & pronoun",
    note:
      "English uses 'you' for both formal Lei (3rd-person singular agreement) and informal tu (2nd-person). Formal Italian steers English toward modal politeness ('Could you please', 'Thank you').",
    labelA: "Formal Lei register",
    labelB: "Informal tu register",
    inputA:
      "Gentile cliente, potrebbe verificare i Suoi dati prima di inviare il modulo? La ringraziamo.",
    inputB: "Ciao amico, puoi controllare i tuoi dati prima di mandare il modulo? Grazie mille!",
  },
];

export const PRACTICAL_SRT_SAMPLE = `1
00:00:01,000 --> 00:00:04,200
Benvenuti nel nostro studio di traduzione locale nel browser.

2
00:00:04,600 --> 00:00:08,400
Ogni sottotitolo e ogni timestamp resta sul tuo dispositivo.

3
00:00:08,800 --> 00:00:12,500
OPUS-MT traduce dall'italiano all'inglese dentro un Web Worker.

4
00:00:12,900 --> 00:00:16,800
Puoi annullare a metà lotto o esportare subito i sottotitoli bilingui.

5
00:00:17,200 --> 00:00:21,000
Zero server, zero chiavi API e massima privacy per i tuoi file.
`;

export const PRACTICAL_CSV_SAMPLE = `key,screen,max_chars,it_string,notes
nav.save_changes,editor,24,"Salva le modifiche prima di uscire",Pulsante principale
auth.sign_out,account,20,"Disconnetti tutti i dispositivi",Menu account
upload.drop_hint,importer,68,"Trascina qui un file SRT, CSV o TXT per tradurlo in locale",Area caricamento
error.offline_retry,status,54,"Connessione assente. Controlla la rete e riprova.",Banner di errore
export.formula_safe,export,60,"Le celle esportate sono protette contro formule dannose",Nota sicurezza
`;

export const PRACTICAL_TXT_SAMPLE =
  `La traduzione automatica neurale in locale consente ai team europei di localizzare documenti riservati senza inviare dati a server esterni.

Ogni paragrafo viene elaborato in sequenza dentro un Web Worker dedicato, così l'interfaccia resta fluida e reattiva anche su file lunghi.

Al termine del lotto puoi esportare sottotitoli in inglese, memorie di traduzione TMX 1.4, tabelle Markdown o fogli CSV sicuri.`;

export const PRACTICAL_GLOSSARY_SAMPLE =
  `# Optional IT => EN glossary diagnostics (audits live model output coverage)
Web Worker => Web Worker
dispositivo => device
browser => browser
sottotitoli => subtitles
privacy => privacy`;

export const FALSE_FRIENDS = [
  {
    id: "attualmente",
    term: "attualmente",
    trap: "actually",
    meaning: "currently / nowadays",
    sentence: "Attualmente lavoro in un laboratorio di ricerca a Bologna.",
    trapRe: "\\bactually\\b",
    correctRe: "current|now|present|today|at the moment",
  },
  {
    id: "fattoria",
    term: "fattoria",
    trap: "factory",
    meaning: "farm",
    sentence: "Mio zio vive in una fattoria vicino a Siena con venti pecore.",
    trapRe: "\\bfactor(y|ies)\\b",
    correctRe: "\\bfarm",
  },
  {
    id: "morbido",
    term: "morbido",
    trap: "morbid",
    meaning: "soft / tender",
    sentence: "Questo maglione di lana merino è molto morbido e caldo.",
    trapRe: "\\bmorbid",
    correctRe: "\\bsoft|smooth|fluffy|gentle",
  },
  {
    id: "genitori",
    term: "genitori",
    trap: "genitals",
    meaning: "parents",
    sentence: "Domani vado a cena con i miei genitori nel centro storico.",
    trapRe: "\\bgenital",
    correctRe: "\\bparent",
  },
  {
    id: "annoiato",
    term: "annoiato",
    trap: "annoyed",
    meaning: "bored",
    sentence: "Il bambino era molto annoiato durante la lunga riunione.",
    trapRe: "\\bannoy",
    correctRe: "\\bbor(ed|ing)",
  },
  {
    id: "camera",
    term: "camera",
    trap: "camera (photo)",
    meaning: "room / bedroom",
    sentence: "Ho prenotato una camera doppia con vista sul mare per tre notti.",
    trapRe: "\\bcamera\\b",
    correctRe: "\\b(bed)?room|suite",
  },
  {
    id: "libreria",
    term: "libreria",
    trap: "library",
    meaning: "bookshop / bookstore / bookcase",
    sentence: "Ho comprato due romanzi gialli nella libreria dietro l'angolo.",
    trapRe: "\\blibrar",
    correctRe: "book ?(shop|store|case|shelf)",
  },
  {
    id: "parenti",
    term: "parenti",
    trap: "parents",
    meaning: "relatives / extended family",
    sentence: "A Natale invitiamo tutti i nostri parenti da Torino e Bari.",
    trapRe: "\\bparents\\b",
    correctRe: "\\brelative|kin|family",
  },
];

export const WILD_STRESS_PROBES = [
  {
    id: "false-friends-it",
    title: "False Friends (Falsi Amici)",
    category: "Falsi Amici",
    metricLabel: "Trap avoidance",
    note:
      "Italian cognates like attualmente ('currently', not 'actually'), fattoria ('farm', not 'factory'), morbido ('soft', not 'morbid'), and genitori ('parents') are classic NMT traps.",
    labelA: "Multi-trap sentence",
    labelB: "Everyday room & bookshop trap",
    inputA:
      "Attualmente i miei genitori vivono in una fattoria tranquilla dove producono un formaggio morbido.",
    inputB:
      "Ero annoiato in camera, quindi sono sceso nella libreria sotto casa per comprare un romanzo.",
  },
  {
    id: "pro-drop-wild",
    title: "Pro-Drop Subject Inference",
    category: "Pro-Drop",
    metricLabel: "Subject recovery",
    note:
      "Italian drops both personal pronouns (sono andato = I went, abbiamo deciso = we decided) and dummy 'it' (piove = it is raining). MarianMT must infer person & number from verb endings.",
    labelA: "Omitted subjects (natural IT)",
    labelB: "Weather & impersonal drop",
    inputA: "Siamo usciti presto ma abbiamo dimenticato le chiavi; torniamo subito a prenderle.",
    inputB: "Pioveva forte tutto il pomeriggio, però sembra che domani faccia bello.",
  },
  {
    id: "subjunctive-formal-lei",
    title: "Subjunctive & Formal Lei",
    category: "Congiuntivo / Lei",
    metricLabel: "Polite modality",
    note:
      "Formal Italian uses capitalized 3rd-person pronouns (Lei / Le / Suo) combined with imperfect subjunctive (potesse) and conditional (sarei grato) for courteous requests.",
    labelA: "Formal Lei + congiuntivo",
    labelB: "Casual tu + indicative",
    inputA:
      "Gentile Direttore, Le sarei grato se potesse esaminare la nostra proposta entro lunedì.",
    inputB: "Ciao Marco, puoi dare un'occhiata alla nostra proposta entro lunedì?",
  },
  {
    id: "clitic-pronouns-wild",
    title: "Clitic Pronouns (glielo / dammelo)",
    category: "Enclitics & Proclitics",
    metricLabel: "Cluster unpacking",
    note:
      "Double clitic combinations attach two pronouns to one verb (dammelo, portamelo) or precede finite verbs (glielo, ce ne). Watch how English unpacks each referent.",
    labelA: "Enclitic imperative cluster",
    labelB: "Proclitic & partitive ne",
    inputA: "Dammelo subito, leggilo con attenzione e poi restituiscimelo prima di uscire.",
    inputB: "Glielo abbiamo chiesto ieri sera, ma ce ne ha parlato soltanto stamattina.",
  },
  {
    id: "italian-idioms",
    title: "Italian Idioms (Modi di dire)",
    category: "Idioms",
    metricLabel: "Figurative transfer",
    note:
      "Figurative expressions like 'in bocca al lupo' (good luck), 'costare un occhio della testa' (cost an arm and a leg), and 'essere al verde' (be broke) test non-literal decoding.",
    labelA: "Idiomatic phrasing",
    labelB: "Literal plain gloss",
    inputA: "In bocca al lupo per l'esame! Quel corso costa un occhio della testa e sono al verde.",
    inputB: "Buona fortuna per l'esame! Quel corso è molto costoso e non ho più soldi.",
  },
  {
    id: "numeric-guillemets",
    title: "Numeric, Euro & Guillemet Parity",
    category: "Formatting",
    metricLabel: "Digit & quote parity",
    note:
      "Checks whether European decimal commas (€19,99, 37,5%), dates (29/11/2026), version strings (v3.7.5), and Italian guillemets («...») survive translation accurately.",
    labelA: "Euro decimals & guillemets",
    labelB: "Release metrics & tokens",
    inputA:
      "Il 29/11/2026 il prezzo è sceso del 37,5% a €19,99 al mese: «Un risultato eccellente», ha detto Giulia.",
    inputB: "La versione v3.7.5 riduce la latenza da 420 ms a 262,5 ms su 4.096 token UTF-8.",
  },
];

export const DEFAULT_TOPIC_LABELS =
  "billing dispute and refund, technical bug or outage, data privacy request, positive customer feedback, shipping and delivery issue";

export const DEFAULT_TONE_LABELS =
  "formal polite request, urgent frustrated complaint, calm legal notice, warm enthusiastic praise";

export const MULTI_MODEL_PRESETS = [
  {
    id: "billing-refund",
    title: "Billing Dispute (Lei)",
    sub: "Double charge · formal refund",
    expectedTopic: "billing dispute and refund",
    expectedTone: "formal polite request",
    text:
      "Gentile Servizio Clienti, sull'estratto conto della mia carta di credito appare due volte l'addebito annuale di €149,00, sebbene abbia disdetto l'abbonamento il 2 ottobre. Le sarei grato se potesse disporre il rimborso entro cinque giorni lavorativi.",
  },
  {
    id: "tech-outage",
    title: "Technical Outage (Urgent)",
    sub: "HTTP 503 · API sync failure",
    expectedTopic: "technical bug or outage",
    expectedTone: "urgent frustrated complaint",
    text:
      "Avviso urgente: dalle 8:30 tutti i nostri colleghi ricevono un errore 503 quando chiamano l'API di sincronizzazione! Il database si blocca dopo dieci secondi e ferma tutto il magazzino di Torino.",
  },
  {
    id: "privacy-gdpr",
    title: "GDPR Privacy Request",
    sub: "Art. 17 erasure · legal notice",
    expectedTopic: "data privacy request",
    expectedTone: "calm legal notice",
    text:
      "Con la presente esercito il mio diritto di accesso e cancellazione dei dati personali ai sensi dell'articolo 17 del GDPR. Vi chiedo di inviarmi copia delle informazioni archiviate e di eliminare definitivamente il mio profilo.",
  },
  {
    id: "shipping-delay",
    title: "Shipping Delay (Support)",
    sub: "Courier parcel stuck 4 days",
    expectedTopic: "shipping and delivery issue",
    expectedTone: "urgent frustrated complaint",
    text:
      "Salve, ho ordinato una stampante due settimane fa ma la spedizione è ancora ferma. Il corriere segnala il pacco in deposito a Bologna da lunedì scorso senza aggiornamenti. Quando verrà consegnato?",
  },
  {
    id: "positive-feedback",
    title: "Positive Praise (tu)",
    sub: "Offline WASM workflow praise",
    expectedTopic: "positive customer feedback",
    expectedTone: "warm enthusiastic praise",
    text:
      "Complimenti davvero a tutto il team! Il nuovo traduttore locale funziona benissimo anche senza rete sui nostri portatili, fa risparmiare ore ogni settimana e in redazione a Roma ne siamo entusiasti.",
  },
];
