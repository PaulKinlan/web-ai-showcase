// Core domain logic for Opus-MT TC-Big English→Turkish
// (Helsinki-NLP/opus-mt-tc-big-en-tr → onnx-community/opus-mt-tc-big-en-tr).
// Pure ESM module with zero DOM dependencies so it runs identically in Web Workers, browsers, and Node tests.

export const SLUG = "opus-mt-tc-big-en-tr";
export const UPSTREAM_REPO = "Helsinki-NLP/opus-mt-tc-big-en-tr";
export const MODEL_REPO = "onnx-community/opus-mt-tc-big-en-tr";
export const LICENSE_NAME = "CC-BY-4.0";
export const LICENSE_URL = "https://creativecommons.org/licenses/by/4.0/";
export const PIPELINE_TASK = "translation";
export const DEVICE = "wasm";
export const WASM_DTYPE = "q8";

// Verified exact byte sizes from onnx-community/opus-mt-tc-big-en-tr (?blobs=true)
// and confirmed live via Chrome Network telemetry on @huggingface/transformers@3.7.5.
export const ENCODER_BYTES = 135_730_164; // onnx/encoder_model_quantized.onnx
export const DECODER_BYTES = 395_716_769; // onnx/decoder_model_merged_quantized.onnx
export const ONNX_WEIGHTS_BYTES = ENCODER_BYTES + DECODER_BYTES; // 531,446,933 B (531.45 MB)
export const TOKENIZER_BYTES = 5_606_923; // tokenizer.json
export const VOCAB_BYTES = 1_501_287; // vocab.json (canonical MarianMT piece->ID map)
export const CONFIG_BYTES = 1_099 + 296 + 824; // config.json + generation_config.json + tokenizer_config.json = 2,219 B
export const MODEL_TOTAL_BYTES = ONNX_WEIGHTS_BYTES + TOKENIZER_BYTES + VOCAB_BYTES + CONFIG_BYTES; // 538,557,362 B
export const MODEL_SIZE_MB = 538.56;

// Verified Transformer-big MarianMT architecture constants from config.json & tokenizer_config.json.
export const ENCODER_LAYERS = 6;
export const DECODER_LAYERS = 6;
export const D_MODEL = 1024;
export const ATTENTION_HEADS = 16;
export const FFN_DIM = 4096;
export const ACTIVATION_FN = "relu";
export const MODEL_VOCAB_SIZE = 57_060;
export const MODEL_MAX_LENGTH = 512;
export const MAX_POSITION_EMBEDDINGS = 1024;
export const BOS_TOKEN_ID = 0;
export const EOS_TOKEN_ID = 43_741;
export const UNK_TOKEN_ID = 52_508;
export const PAD_TOKEN_ID = 57_059;
export const DECODER_START_TOKEN_ID = 57_059;

// Verified benchmarks from Helsinki-NLP/opus-mt-tc-big-en-tr model card (eng-tur).
export const BENCHMARKS = {
  tatoebaBleu: 42.3,
  flores101Bleu: 31.4,
  newstest2017Bleu: 25.4,
  newstest2016Bleu: 23.4,
  newstest2018Bleu: 22.6,
  newsdev2016Bleu: 21.9,
};

// Stage 2 FLORES-200 201-Language Auditor (reuses ../mbert-language-detection/worker.js).
export const STAGE2_UPSTREAM_REPO = "alexneakameni/language_detection";
export const STAGE2_MODEL_REPO = "onnx-community/language_detection-ONNX";
export const STAGE2_DTYPE = "q8";
export const STAGE2_BYTES = 25_835_310; // model_quantized.onnx (24,714,523) + tokenizer.json (1,109,464) + configs (11,323)
export const STAGE2_SIZE_MB = 25.84;
export const STAGE2_LICENSE = "MIT";
export const COMBINED_MULTI_MB = 564.40;

export const DEFAULT_NUM_BEAMS = 1;
export const MIN_NUM_BEAMS = 1;
export const MAX_NUM_BEAMS = 4;
export const DEFAULT_MAX_NEW_TOKENS = 256;
export const MIN_MAX_NEW_TOKENS = 16;
export const MAX_MAX_NEW_TOKENS = 512;
export const DEFAULT_REPETITION_PENALTY = 1.05;
export const MIN_REPETITION_PENALTY = 1.0;
export const MAX_REPETITION_PENALTY = 1.5;

/**
 * Align a MarianTokenizer Unigram model's piece<->ID arrays against the canonical vocab.json map.
 * onnx-community/opus-mt-tc-big-en-tr's auto-exported tokenizer.json sorted pieces alphabetically,
 * shifting 57,054/57,060 token IDs relative to the trained encoder/decoder embeddings in vocab.json.
 */
export function buildAlignedVocabArrays(oldVocab, oldScores, canonicalVocabMap) {
  const size = Array.isArray(oldVocab) ? oldVocab.length : 0;
  const scoreByPiece = new Map();
  for (let i = 0; i < size; i++) {
    scoreByPiece.set(oldVocab[i], oldScores ? oldScores[i] : -10);
  }
  const entries = Object.entries(canonicalVocabMap || {});
  const targetSize = Math.max(size, entries.length);
  const newVocab = new Array(targetSize);
  const newScores = new Float64Array(targetSize);
  const newMap = new Map();
  for (const [piece, rawId] of entries) {
    const id = Number(rawId);
    if (!Number.isInteger(id) || id < 0 || id >= targetSize) continue;
    newVocab[id] = piece;
    newScores[id] = scoreByPiece.get(piece) ?? -10;
    newMap.set(piece, id);
  }
  for (let i = 0; i < targetSize; i++) {
    if (newVocab[i] == null) {
      newVocab[i] = `<unused_${i}>`;
      newScores[i] = -100;
    }
  }
  return { newVocab, newScores, newMap };
}

export function clampNumBeams(v) {
  const n = Math.round(Number(v));
  if (!Number.isFinite(n)) return DEFAULT_NUM_BEAMS;
  return Math.max(MIN_NUM_BEAMS, Math.min(MAX_NUM_BEAMS, n));
}

export function clampMaxNewTokens(v) {
  const n = Math.round(Number(v));
  if (!Number.isFinite(n)) return DEFAULT_MAX_NEW_TOKENS;
  return Math.max(MIN_MAX_NEW_TOKENS, Math.min(MAX_MAX_NEW_TOKENS, n));
}

export function clampRepetitionPenalty(v) {
  const n = Number(v);
  if (!Number.isFinite(n)) return DEFAULT_REPETITION_PENALTY;
  return Math.round(Math.max(MIN_REPETITION_PENALTY, Math.min(MAX_REPETITION_PENALTY, n)) * 100) /
    100;
}

export function formatDurationMs(ms) {
  const n = Number(ms);
  if (!Number.isFinite(n) || n < 0) return "—";
  if (n >= 1000) return `${(n / 1000).toFixed(2)} s`;
  return `${Math.round(n)} ms`;
}

// ── Architecture Pipeline Strip Metadata ─────────────────────────────────────

export const ARCHITECTURE_STAGES = [
  {
    step: "1. MarianTokenizer",
    detail:
      "Shared 57,060-piece EN/TR SentencePiece vocabulary (tokenizer.json 5.61 MB + canonical vocab.json 1.50 MB, separate_vocabs: false) — dedicated single-pair EN→TR with no >>tur<< tag needed.",
  },
  {
    step: "2. 6-Layer Big Encoder",
    detail:
      "encoder_model_quantized.onnx (135.73 MB q8): Transformer-big d_model=1024, 16 heads, ReLU FFN=4096, static sinusoidal positions up to 512 tokens.",
  },
  {
    step: "3. 6-Layer Big Decoder",
    detail:
      "decoder_model_merged_quantized.onnx (395.72 MB q8): KV-cached cross-attention maps English SVO clauses into Turkish SOV word order and vowel-harmonic suffixes.",
  },
  {
    step: "4. Beam & Penalty Control",
    detail:
      "num_beams=1 for fast greedy streaming, or 2–4 (config default 4) with repetition_penalty (1.0–1.5) to curb agglutinative suffix loops.",
  },
];

// ── English Sentence Splitter (512-token attention safety) ───────────────────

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
 * Split English prose into MarianMT-safe sentence/clause chunks without breaking
 * common abbreviations (`Dr.`, `e.g.`, `U.S.`), decimals (`3.14`), or URLs.
 */
export function splitEnglishSentences(text, { maxChars = 260 } = {}) {
  const raw = String(text ?? "").replace(/\r\n?/g, "\n").trim();
  if (!raw) return [];

  const sentences = [];
  const paragraphs = raw.split(/\n+/).map((p) => p.trim()).filter(Boolean);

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

// ── Turkish Diacritics, Case Integrity & Agglutinative Morphology Analyzer ───

const TR_WORD_RE = /[\p{L}][\p{L}'’\-]*/gu;
const EN_WORD_RE = /[\p{L}\p{N}][\p{L}\p{N}'’\-]*/gu;
const DIGIT_RE = /\d+(?:[.,]\d+)*/g;
const TR_INTERROGATIVE_RE =
  /\b(?:mi|mı|mu|mü|midir|mıdır|mudur|müdür|misin|mısın|musun|müsün|misiniz|mısınız|musunuz|müsünüz|miyim|mıyım|muyum|müyüm|miyiz|mıyız|muyuz|müyüz)\b/giu;
const TR_NEGATION_RE =
  /\b(?:değil(?:im|sin|iz|ler|dir|di|miş)?|yok(?:tur|tu|muş)?|hayır|hiç(?:bir)?)\b|m[ae](?:y[ıiuü]|d[ıiuü]|m[ıiuü]|z|s[ıiuü]n)/giu;

/**
 * Inspect Turkish target diacritics (`ğ/Ğ`, `ş/Ş`, `ı`, `İ`, `ö/Ö`, `ü/Ü`, `ç/Ç`),
 * agglutinative long words (>= 10 chars), interrogative clitics (`-mi/-mı/-mu/-mü`),
 * negation markers, and numeric preservation against English source text.
 */
export function analyzeTurkishText(sourceEn, targetTr) {
  const src = String(sourceEn ?? "");
  const tgt = String(targetTr ?? "");

  const counts = {
    yumusakG: (tgt.match(/[ğĞ]/g) || []).length,
    sCedilla: (tgt.match(/[şŞ]/g) || []).length,
    dotlessI: (tgt.match(/ı/g) || []).length,
    dottedCapI: (tgt.match(/İ/g) || []).length,
    oUmlaut: (tgt.match(/[öÖ]/g) || []).length,
    uUmlaut: (tgt.match(/[üÜ]/g) || []).length,
    cCedilla: (tgt.match(/[çÇ]/g) || []).length,
  };
  const diacriticTotal = counts.yumusakG + counts.sCedilla + counts.dotlessI +
    counts.dottedCapI + counts.oUmlaut + counts.uUmlaut + counts.cCedilla;

  const srcWords = src.match(EN_WORD_RE) || [];
  const tgtWords = tgt.match(TR_WORD_RE) || [];
  const agglutinatedWords = [];
  const seenAgg = new Set();
  let totalWordLen = 0;

  for (const w of tgtWords) {
    const cleanLen = [...w.replace(/['’\-]/g, "")].length;
    totalWordLen += cleanLen;
    if (cleanLen >= 10 && !seenAgg.has(w)) {
      seenAgg.add(w);
      agglutinatedWords.push(w);
    }
  }
  agglutinatedWords.sort((a, b) => [...b].length - [...a].length);

  const avgWordLen = tgtWords.length > 0
    ? Math.round((totalWordLen / tgtWords.length) * 10) / 10
    : 0;
  const wordCompressionRatio = srcWords.length > 0 && tgtWords.length > 0
    ? Math.round((tgtWords.length / srcWords.length) * 100) / 100
    : 0;

  const interrogativeClitics = (tgt.match(TR_INTERROGATIVE_RE) || []).length;
  const negationMarkers = (tgt.match(TR_NEGATION_RE) || []).length;
  const replacementChars = (tgt.match(/\uFFFD/g) || []).length;
  const srcNumbers = src.match(DIGIT_RE) || [];
  const tgtNumbers = tgt.match(DIGIT_RE) || [];

  let orthoNote = "Empty";
  if (tgt.trim()) {
    if (replacementChars > 0) {
      orthoNote = `Warning: ${replacementChars} replacement char(s) (U+FFFD)`;
    } else if (diacriticTotal > 0 && agglutinatedWords.length > 0) {
      orthoNote =
        `${diacriticTotal} TR diacritics · ${agglutinatedWords.length} agglutinated (>=10ch)`;
    } else if (diacriticTotal > 0) {
      orthoNote = `Turkish diacritics preserved (${diacriticTotal})`;
    } else if (agglutinatedWords.length > 0) {
      orthoNote = `${agglutinatedWords.length} agglutinated Turkish word(s)`;
    } else {
      orthoNote = "Plain Latin Turkish (no special diacritics triggered)";
    }
  }

  return {
    ...counts,
    diacriticTotal,
    srcWordCount: srcWords.length,
    tgtWordCount: tgtWords.length,
    avgWordLen,
    wordCompressionRatio,
    agglutinatedWords,
    agglutinatedCount: agglutinatedWords.length,
    interrogativeClitics,
    negationMarkers,
    replacementChars,
    srcNumberCount: srcNumbers.length,
    tgtNumberCount: tgtNumbers.length,
    orthoNote,
  };
}

// ── SentencePiece Subword & Fertility Diagnostics ────────────────────────────

/**
 * Summarize MarianTokenizer shared EN/TR SentencePiece tokens (57,060-token vocab, `▁` word boundaries).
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

// ── Translation Metrics & Turkish Word Diff ──────────────────────────────────

export function computeTranslationMetrics({
  source,
  translation,
  inTokens = 0,
  outTokens = 0,
  ms = 0,
}) {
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
    ortho: analyzeTurkishText(cleanSrc, tgtText),
  };
}

/**
 * Deterministic word-level LCS diff preserving Turkish diacritics (`ğ ş ı İ ö ü ç`).
 */
export function computeWordDiff(textA, textB) {
  const tokenize = (s) =>
    String(s ?? "")
      .trim()
      .split(/\s+/)
      .filter(Boolean);
  const norm = (w) =>
    w
      .toLocaleLowerCase("tr-TR")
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

// ── Glossary & Turkish Quality Flag Diagnostics ──────────────────────────────

/**
 * Parse glossary rules of the form `english => turkish`, `english -> turkish`, `english = turkish`,
 * `english\tturkish`, or `english,turkish`.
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
 * Evaluate Turkish localization quality flags for one translated item:
 * glossary coverage, numeric preservation, U+FFFD absence, and untranslated English copy guard.
 */
export function evaluateTurkishQualityFlags(sourceEn, targetTr, glossaryEntries = []) {
  const src = String(sourceEn ?? "").trim();
  const tgt = String(targetTr ?? "").trim();
  const ortho = analyzeTurkishText(src, tgt);
  const list = Array.isArray(glossaryEntries) ? glossaryEntries : [];

  const applicable = [];
  const matched = [];
  const missed = [];
  for (const entry of list) {
    if (!entry?.sourceTerm || !entry?.targetTerm) continue;
    if (!containsTerm(src, entry.sourceTerm)) continue;
    // Allow Turkish agglutinative suffixes after the glossary stem (e.g. "tarayıcı" matching "tarayıcıda").
    const stemRe = new RegExp(
      `(?<![\\p{L}\\p{N}])${escapeRegExp(entry.targetTerm)}[\\p{L}'’]*`,
      "iu",
    );
    const hit = stemRe.test(tgt);
    const rec = { ...entry, matched: hit };
    applicable.push(rec);
    if (hit) matched.push(rec);
    else missed.push(rec);
  }

  const flags = [];
  if (!tgt) flags.push("empty-output");
  if (src && tgt && src.toLowerCase() === tgt.toLowerCase() && src.split(/\s+/).length >= 3) {
    flags.push("untranslated-copy");
  }
  if (ortho.replacementChars > 0) flags.push("corrupted-unicode");
  if (ortho.srcNumberCount > ortho.tgtNumberCount) flags.push("number-mismatch");
  if (missed.length > 0) flags.push(`glossary-miss(${missed.length})`);

  return {
    status: flags.length === 0 ? "ok" : "warn",
    flags,
    applicableCount: applicable.length,
    matchedCount: matched.length,
    missedCount: missed.length,
    matched,
    missed,
    diacriticTotal: ortho.diacriticTotal,
    agglutinatedCount: ortho.agglutinatedCount,
  };
}

// ── Stage 2 FLORES-200 Language-Shift & English-Leak Audit ───────────────────

const FLORES_FRIENDLY_NAMES = {
  eng_Latn: "English (eng_Latn)",
  tur_Latn: "Turkish (tur_Latn)",
  azj_Latn: "North Azerbaijani (azj_Latn)",
  crh_Latn: "Crimean Tatar (crh_Latn)",
  uzn_Latn: "Northern Uzbek (uzn_Latn)",
  tuk_Latn: "Turkmen (tuk_Latn)",
  deu_Latn: "German (deu_Latn)",
  fra_Latn: "French (fra_Latn)",
  spa_Latn: "Spanish (spa_Latn)",
  ita_Latn: "Italian (ita_Latn)",
  nld_Latn: "Dutch (nld_Latn)",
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
 * Evaluate Stage 1 (EN→TR) → Stage 2 (mBERT 201-language FLORES-200) language shift:
 * confirms eng_Latn -> tur_Latn transfer, quantifies residual English leak probability,
 * and checks Turkish diacritics & agglutinative morphology.
 */
export function evaluateTurkishLanguageShift(
  sourceScores,
  targetScores,
  sourceText = "",
  targetText = "",
) {
  const srcList = Array.isArray(sourceScores) ? sourceScores : [];
  const tgtList = Array.isArray(targetScores) ? targetScores : [];

  const srcTop = srcList[0] || { label: "unknown", score: 0 };
  const tgtTop = tgtList[0] || { label: "unknown", score: 0 };

  const srcEng = getScoreFor(srcList, "eng_Latn");
  const srcTur = getScoreFor(srcList, "tur_Latn");
  const tgtTur = getScoreFor(tgtList, "tur_Latn");
  const tgtEngLeak = getScoreFor(tgtList, "eng_Latn");
  const shiftGain = Math.round((tgtTur - srcTur) * 1000) / 10;
  const engDrop = Math.round((srcEng - tgtEngLeak) * 1000) / 10;

  const cleanSrc = String(sourceText ?? "").trim().toLowerCase();
  const cleanTgt = String(targetText ?? "").trim().toLowerCase();
  const copiedUnchanged = Boolean(cleanSrc && cleanSrc === cleanTgt);
  const ortho = analyzeTurkishText(sourceText, targetText);

  let verdict = "other-lang-drift";
  let summary = `Stage 2 top target is ${formatFloresLabel(tgtTop.label)} (${
    (tgtTop.score * 100).toFixed(1)
  }%).`;

  if (copiedUnchanged) {
    verdict = "untranslated-copy";
    summary = "Output is identical to English source — untranslated copy.";
  } else if (tgtTop.label === "eng_Latn" || tgtEngLeak >= 0.15) {
    verdict = "english-leak";
    summary = `English leak detected: residual eng_Latn=${
      (tgtEngLeak * 100).toFixed(1)
    }% (tur_Latn=${(tgtTur * 100).toFixed(1)}%).`;
  } else if (tgtTop.label === "tur_Latn" && tgtTur >= 0.85 && tgtEngLeak < 0.05) {
    verdict = "clean-tr-shift";
    summary = `Clean eng_Latn → tur_Latn shift (${(tgtTur * 100).toFixed(1)}% Turkish, ${
      (tgtEngLeak * 100).toFixed(2)
    }% English leak, ${ortho.diacriticTotal} TR diacritics).`;
  } else if (tgtTop.label === "tur_Latn" && tgtTur >= 0.5) {
    verdict = "moderate-tr-shift";
    summary = `Turkish dominant (${
      (tgtTur * 100).toFixed(1)
    }%), with mild residual ambiguity (eng_Latn ${(tgtEngLeak * 100).toFixed(1)}%).`;
  }

  return {
    srcTop: { label: srcTop.label, score: Number(srcTop.score) || 0 },
    tgtTop: { label: tgtTop.label, score: Number(tgtTop.score) || 0 },
    srcEngPct: Math.round(srcEng * 1000) / 10,
    srcTurPct: Math.round(srcTur * 1000) / 10,
    tgtTurPct: Math.round(tgtTur * 1000) / 10,
    tgtEngLeakPct: Math.round(tgtEngLeak * 1000) / 10,
    shiftGainPct: shiftGain,
    engDropPct: engDrop,
    copiedUnchanged,
    diacriticTotal: ortho.diacriticTotal,
    agglutinatedCount: ortho.agglutinatedCount,
    verdict,
    summary,
    srcTop5: srcList.slice(0, 5),
    tgtTop5: tgtList.slice(0, 5),
  };
}

// ── RFC 4180 CSV, Markdown, & i18n JSON Parsers ──────────────────────────────

/**
 * RFC 4180 CSV/TSV parser supporting quoted fields, embedded newlines, escaped quotes (""),
 * ragged rows, and automatic column selection for English localization tables.
 */
export function parseCsv(rawText) {
  const clean = String(rawText ?? "").replace(/^\uFEFF/, "").replace(/\r\n?/g, "\n");
  if (!clean.trim()) return { headers: [], rows: [], delimiter: ",", defaultTextCol: 0 };

  const firstLine = clean.split("\n")[0] || "";
  const tabCount = (firstLine.match(/\t/g) || []).length;
  const commaCount = (firstLine.match(/,/g) || []).length;
  const semiCount = (firstLine.match(/;/g) || []).length;
  let delimiter = ",";
  if (tabCount > commaCount && tabCount >= semiCount) delimiter = "\t";
  else if (semiCount > commaCount && semiCount > tabCount) delimiter = ";";

  const records = [];
  let row = [];
  let cell = "";
  let inQuotes = false;

  for (let i = 0; i < clean.length; i++) {
    const ch = clean[i];
    if (inQuotes) {
      if (ch === '"') {
        if (clean[i + 1] === '"') {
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
      if (row.some((c) => c.trim() !== "")) records.push(row);
      row = [];
      cell = "";
    } else {
      cell += ch;
    }
  }
  row.push(cell);
  if (row.some((c) => c.trim() !== "")) records.push(row);

  if (records.length === 0) return { headers: [], rows: [], delimiter, defaultTextCol: 0 };

  const headers = records[0].map((h, idx) => h.trim() || `col_${idx + 1}`);
  const rows = records.slice(1).map((r) => {
    const padded = r.slice(0, headers.length);
    while (padded.length < headers.length) padded.push("");
    return padded;
  });

  const defaultTextCol = detectCsvTextCol(headers, rows);
  return { headers, rows, delimiter, defaultTextCol };
}

export function detectCsvTextCol(headers, rows) {
  const list = Array.isArray(headers) ? headers : [];
  const preferredNames = [
    "english",
    "en",
    "source",
    "text",
    "message",
    "copy",
    "description",
    "prompt",
    "label",
  ];
  for (const pref of preferredNames) {
    const idx = list.findIndex((h) => h.toLowerCase() === pref || h.toLowerCase().includes(pref));
    if (idx >= 0) return idx;
  }
  let bestCol = 0;
  let bestScore = -Infinity;
  const sample = (Array.isArray(rows) ? rows : []).slice(0, 12);
  for (let c = 0; c < list.length; c++) {
    let score = 0;
    for (const r of sample) {
      const val = String(r[c] ?? "").trim();
      const words = val.split(/\s+/).filter(Boolean).length;
      score += val.length + words * 4;
      if (/^[a-z0-9_.-]+$/i.test(val) && !val.includes(" ")) score -= 12;
    }
    if (score > bestScore) {
      bestScore = score;
      bestCol = c;
    }
  }
  return bestCol;
}

/**
 * Parse a Markdown or plain-text document into translatable blocks while keeping
 * heading hashes (`# `, `## `) or bullet prefixes intact for round-trip Markdown export.
 */
export function parseMarkdownItems(rawText) {
  const clean = String(rawText ?? "").replace(/^\uFEFF/, "").replace(/\r\n?/g, "\n");
  const lines = clean.split("\n");
  const items = [];

  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    const trimmed = line.trim();
    if (!trimmed) continue;
    const m = trimmed.match(/^(#{1,6}\s+|[-*+]\s+|\d+\.\s+|>\s+)(.+)$/);
    if (m) {
      items.push({
        index: items.length,
        key: `line_${i + 1}`,
        prefix: m[1],
        source: m[2].trim(),
      });
    } else {
      items.push({
        index: items.length,
        key: `line_${i + 1}`,
        prefix: "",
        source: trimmed,
      });
    }
  }
  return items;
}

/**
 * Flatten nested or flat i18n JSON objects into `{ keyPath, source }` entries.
 */
export function parseI18nJson(rawText) {
  const parsed = JSON.parse(String(rawText ?? "{}"));
  if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
    throw new Error("i18n JSON must be a key-value object.");
  }
  const items = [];
  const walk = (obj, prefix) => {
    for (const [k, v] of Object.entries(obj)) {
      const keyPath = prefix ? `${prefix}.${k}` : k;
      if (typeof v === "string") {
        const clean = v.trim();
        if (clean) items.push({ keyPath, source: clean });
      } else if (v && typeof v === "object" && !Array.isArray(v)) {
        walk(v, keyPath);
      }
    }
  };
  walk(parsed, "");
  return items;
}

export function formatI18nTurkishBundle(items) {
  const root = {};
  for (const item of items || []) {
    const parts = String(item.keyPath || item.key || "").split(".").filter(Boolean);
    if (parts.length === 0) continue;
    let cur = root;
    for (let i = 0; i < parts.length - 1; i++) {
      if (!cur[parts[i]] || typeof cur[parts[i]] !== "object") cur[parts[i]] = {};
      cur = cur[parts[i]];
    }
    cur[parts[parts.length - 1]] = String(item.translation ?? "");
  }
  return JSON.stringify(root, null, 2) + "\n";
}

// ── OWASP Formula-Safe CSV, Markdown & JSON Exporters ────────────────────────

/**
 * Escape a CSV cell per RFC 4180 and neutralize OWASP CSV spreadsheet formula injection
 * (`=`, `+`, `-`, `@`, `\t`, `\r`) with a leading single quote.
 */
export function escapeCsvCell(value) {
  let s = String(value ?? "");
  if (/^[=+\-@\t\r]/.test(s)) {
    s = "'" + s;
  }
  if (/[",\r\n]/.test(s)) {
    return `"${s.replace(/"/g, '""')}"`;
  }
  return s;
}

export function formatTranslationJson(snapshot) {
  const s = snapshot || {};
  return (
    JSON.stringify(
      {
        upstreamModel: UPSTREAM_REPO,
        onnxRepo: MODEL_REPO,
        license: LICENSE_NAME,
        task: PIPELINE_TASK,
        device: s.device || DEVICE,
        dtype: WASM_DTYPE,
        sizeMB: MODEL_SIZE_MB,
        params: {
          num_beams: s.beams ?? DEFAULT_NUM_BEAMS,
          max_new_tokens: s.maxNewTokens ?? DEFAULT_MAX_NEW_TOKENS,
          repetition_penalty: s.repetitionPenalty ?? DEFAULT_REPETITION_PENALTY,
        },
        source: s.source || "",
        translation: s.translation || "",
        metrics: s.metrics || null,
        segments: s.segments || [],
        nanCount: s.nanCount ?? 0,
      },
      null,
      2,
    ) + "\n"
  );
}

export function formatOverviewCsv(snapshot) {
  const s = snapshot || {};
  const header = [
    "segment_index",
    "upstream_model",
    "source_en",
    "translation_tr",
    "in_tokens",
    "out_tokens",
    "latency_ms",
  ];
  const segments = Array.isArray(s.segments) && s.segments.length > 0 ? s.segments : [
    {
      source: s.source || "",
      translation: s.translation || "",
      inTokens: s.inTokens ?? 0,
      outTokens: s.outTokens ?? 0,
      ms: s.ms ?? 0,
    },
  ];
  const lines = [header.map(escapeCsvCell).join(",")];
  segments.forEach((seg, idx) => {
    lines.push(
      [
        idx + 1,
        UPSTREAM_REPO,
        seg.source || "",
        seg.translation || "",
        seg.inTokens ?? 0,
        seg.outTokens ?? 0,
        seg.ms ?? 0,
      ]
        .map(escapeCsvCell)
        .join(","),
    );
  });
  return lines.join("\r\n") + "\r\n";
}

export function formatBatchCsv(results) {
  const list = Array.isArray(results) ? results : [];
  const header = [
    "index",
    "key_or_file",
    "source_en",
    "translation_tr",
    "quality_status",
    "quality_flags",
    "tr_diacritics",
    "agglutinated_words",
    "in_tokens",
    "out_tokens",
    "latency_ms",
  ];
  const lines = [header.map(escapeCsvCell).join(",")];
  for (const r of list) {
    lines.push(
      [
        (r.index ?? 0) + 1,
        r.key || "",
        r.source || "",
        r.translation || "",
        r.quality?.status || "ok",
        (r.quality?.flags || []).join("; "),
        r.quality?.diacriticTotal ?? 0,
        r.quality?.agglutinatedCount ?? 0,
        r.inTokens ?? 0,
        r.outTokens ?? 0,
        r.ms ?? 0,
      ]
        .map(escapeCsvCell)
        .join(","),
    );
  }
  return lines.join("\r\n") + "\r\n";
}

export function formatBatchMarkdown(results) {
  const list = Array.isArray(results) ? results : [];
  const lines = [
    `# English → Turkish Localization Output (${UPSTREAM_REPO})`,
    "",
    "| # | Key / Block | English | Turkish (Türkçe) | Flags | ms |",
    "| --- | --- | --- | --- | --- | --- |",
  ];
  for (const r of list) {
    const clean = (s) => String(s ?? "").replace(/\|/g, "\\|").replace(/\r?\n+/g, " ");
    const flags = r.quality?.flags?.length ? r.quality.flags.join(", ") : "ok";
    lines.push(
      `| ${(r.index ?? 0) + 1} | ${clean(r.key)} | ${clean(r.source)} | ${clean(r.translation)} | ${
        clean(flags)
      } | ${Math.round(Number(r.ms) || 0)} |`,
    );
  }
  return lines.join("\n") + "\n";
}

export function formatBatchJson(snapshot) {
  const s = snapshot || {};
  return (
    JSON.stringify(
      {
        upstreamModel: UPSTREAM_REPO,
        onnxRepo: MODEL_REPO,
        license: LICENSE_NAME,
        task: PIPELINE_TASK,
        mode: s.mode || "csv",
        beams: s.beams ?? DEFAULT_NUM_BEAMS,
        completed: s.completed ?? 0,
        total: s.total ?? 0,
        cancelled: Boolean(s.cancelled),
        totalMs: s.totalMs ?? 0,
        nanCount: s.nanCount ?? 0,
        items: s.results || [],
      },
      null,
      2,
    ) + "\n"
  );
}

export function formatLanguageShiftCsv(rows) {
  const list = Array.isArray(rows) ? rows : [];
  const header = [
    "preset_id",
    "upstream_model",
    "stage2_model",
    "source_en",
    "translation_tr",
    "src_eng_pct",
    "tgt_tur_pct",
    "eng_leak_pct",
    "shift_gain_pp",
    "tr_diacritics",
    "verdict",
    "stage1_ms",
    "stage2_ms",
  ];
  const lines = [header.map(escapeCsvCell).join(",")];
  for (const r of list) {
    lines.push(
      [
        r.presetId || "custom",
        UPSTREAM_REPO,
        STAGE2_UPSTREAM_REPO,
        r.sourceText || "",
        r.turkishText || "",
        r.audit?.srcEngPct ?? 0,
        r.audit?.tgtTurPct ?? 0,
        r.audit?.tgtEngLeakPct ?? 0,
        r.audit?.shiftGainPct ?? 0,
        r.audit?.diacriticTotal ?? 0,
        r.audit?.verdict || "",
        r.stage1Ms ?? 0,
        r.stage2Ms ?? 0,
      ]
        .map(escapeCsvCell)
        .join(","),
    );
  }
  return lines.join("\r\n") + "\r\n";
}

export function formatLanguageShiftJson(snapshot) {
  const r = snapshot || {};
  return (
    JSON.stringify(
      {
        upstreamModel: UPSTREAM_REPO,
        onnxRepo: MODEL_REPO,
        license: LICENSE_NAME,
        stage2: {
          upstreamModel: STAGE2_UPSTREAM_REPO,
          onnxRepo: STAGE2_MODEL_REPO,
          license: STAGE2_LICENSE,
          dtype: STAGE2_DTYPE,
          sizeMB: STAGE2_SIZE_MB,
        },
        presetId: r.presetId || "custom",
        sourceText: r.sourceText || "",
        turkishText: r.turkishText || "",
        audit: r.audit || null,
        stage1Ms: r.stage1Ms ?? 0,
        stage2Ms: r.stage2Ms ?? 0,
        nanCount: r.nanCount ?? 0,
      },
      null,
      2,
    ) + "\n"
  );
}

// ── Curated 5-Route Presets (Tailored to English → Turkish MarianMT) ─────────

export const OVERVIEW_PRESETS = [
  {
    id: "browser-ai",
    title: "Browser AI & Privacy",
    sub: "Agglutination + technical EN→TR",
    text:
      "Artificial intelligence now runs directly inside your browser without sending personal data to external servers.",
  },
  {
    id: "istanbul-travel",
    title: "Istanbul & Diacritics",
    sub: "Triggers ğ, ş, ı, İ, ö, ü, ç",
    text:
      "Tomorrow morning we are meeting at the Galata Bridge in Istanbul before taking the ferry across the Bosphorus.",
  },
  {
    id: "agglutinative-chain",
    title: "Agglutinative Verbs",
    sub: "Analytic EN phrases → TR suffixes",
    text:
      "We were not able to understand why our engineers could not connect to the central database yesterday.",
  },
  {
    id: "release-notes",
    title: "Product Release Notes",
    sub: "Multi-sentence + numbers",
    text:
      "Version 3.7.5 reduces memory usage by 24.5% on desktop browsers. Please restart the application to apply the security update.",
  },
  {
    id: "polite-question",
    title: "Question Clitic (-mi/-mı)",
    sub: "Vowel-harmonic interrogative",
    text:
      "Could you show me where the train station is, and does the express bus leave before six o'clock?",
  },
];

export const BASICS_PRESETS = [
  {
    id: "beam-agglutination",
    title: "Agglutination & Word Order",
    sub: "SVO English → SOV Turkish",
    text:
      "The researchers who analyzed the ancient manuscripts discovered three previously unknown letters in the library.",
  },
  {
    id: "beam-diacritics",
    title: "Diacritic & Vowel Harmony",
    sub: "Tests ğ, ş, ı, ö, ü, ç accuracy",
    text:
      "Every evening the students study Turkish grammar together in the quiet garden behind the university.",
  },
  {
    id: "beam-clause",
    title: "Subordinate Clause Inversion",
    sub: "Beam 1 vs 2 vs 4 fluency",
    text:
      "Although the weather was unexpectedly cold, thousands of visitors walked along the historic streets of Ankara.",
  },
];

export const BASICS_ABLATION_PRESETS = [
  {
    id: "analytic-vs-agglutinative",
    label: "1. Analytic EN vs Agglutinative Compression",
    note:
      "Compare a compact phrase ('from our houses') vs a multi-auxiliary clause ('we could not be understood') to see how Turkish folds English prepositions, possessives, and modals into single agglutinated stems.",
    armALabel: "Arm A · Possessive + Case Stack",
    armAText: "They walked slowly from our houses toward the sunlit square.",
    armBLabel: "Arm B · Modal + Passive + Negation Stack",
    armBText: "Unfortunately, our proposal could not be understood by the committee.",
  },
  {
    id: "interrogative-harmony",
    label: "2. Back vs Front Vowel Harmony (-mı vs -mi / -mu vs -mü)",
    note:
      "Turkish question clitics harmonize with the preceding stem vowel (a/ı→mı, e/i→mi, o/u→mu, ö/ü→mü). Contrast back-vowel vs front-rounded contexts.",
    armALabel: "Arm A · Back-Vowel Context",
    armAText: "Is the door open, and is this road safe at night?",
    armBLabel: "Arm B · Front-Rounded Context",
    armBText: "Did you see the bridge, and is the water cold today?",
  },
  {
    id: "chunking-vs-long",
    label: "3. Multi-Sentence Chunking vs Unsplit Paragraph",
    note:
      "Observe how MarianMT behaves on two clean sentences separated into chunks versus a dense unsplit paragraph with abbreviations and decimals.",
    armALabel: "Arm A · Short Clean Clause",
    armAText: "Dr. Yılmaz updated the report. The latency dropped to 18.4 ms.",
    armBLabel: "Arm B · Compound Multi-Clause",
    armBText:
      "Dr. Yılmaz updated the benchmark report at 09:30, and because the cache was already warm, median latency dropped to 18.4 ms across all 12 tests.",
  },
];

export const PRACTICAL_CSV_SAMPLE = [
  "key,context,english",
  "nav.home,Top navigation,Home",
  "auth.signin,Button label,Sign in to your account",
  "status.offline,Banner message,Offline mode is active and your changes stay on this device.",
  "export.csv,Action button,Export formula-safe spreadsheet",
  "error.retry,Alert text,The connection timed out. Please try again in a moment.",
  "settings.cache,Settings panel,Clear cached model weights (538.56 MB)",
].join("\n");

export const PRACTICAL_MD_SAMPLE = [
  "# Local-First Translation Release Notes",
  "",
  "1. Models now run directly in WebAssembly without server round trips.",
  "2. Turkish diacritics (ğ, ş, ı, İ, ö, ü, ç) are preserved across exports.",
  "- Drag and drop .txt, .md, .csv, or .json files to localize in batches.",
].join("\n");

export const PRACTICAL_JSON_SAMPLE = JSON.stringify(
  {
    app: {
      title: "Browser Translation Studio",
      saveButton: "Save changes locally",
      cancelNotice: "You can cancel an active batch at any time.",
    },
    diagnostics: {
      cacheReady: "The model is cached on your device.",
      errorEmpty: "Please enter English text before starting translation.",
    },
  },
  null,
  2,
);

export const PRACTICAL_GLOSSARY_SAMPLE = [
  "browser => tarayıcı",
  "offline => çevrimdışı",
  "device => cihaz",
  "cache => önbellek",
  "account => hesap",
].join("\n");

export const WILD_STRESS_CASES = [
  {
    id: "vowel-harmony-names",
    title: "Vowel Harmony & Proper Names",
    sub: "Dotted İ / dotless ı & case suffixes",
    note:
      "Proper names like Istanbul, Izmir, and Ankara trigger Turkish apostrophe case suffixes ('İstanbul'da', 'İzmir'e') and strict dotted-İ / dotless-ı orthography.",
    text:
      "On Friday, İlker flew from İzmir to İstanbul and met Özgür at Beşiktaş Pier before driving to Ankara.",
    maxNewTokens: 160,
  },
  {
    id: "idioms-metaphors",
    title: "English Idioms & Metaphors",
    sub: "Non-literal phrasing stress test",
    note:
      "English idioms ('break the ice', 'piece of cake', 'under the weather') test whether Transformer-big maps idiomatic meaning or translates word-for-word.",
    text:
      "Even though she felt under the weather, the presentation was a piece of cake and helped break the ice with the new team.",
    maxNewTokens: 160,
  },
  {
    id: "pronoun-o-ambiguity",
    title: "Gender-Neutral Pronoun (he/she/it → o)",
    sub: "Pronoun collapse & coreference",
    note:
      "Turkish uses a single gender-neutral third-person pronoun 'o' for he, she, and it. Inspect how English gender distinctions collapse or disambiguate through context.",
    text:
      "He gave her his umbrella because she forgot hers, and it kept them both dry during the sudden storm.",
    maxNewTokens: 160,
  },
  {
    id: "code-url-numbers",
    title: "Code, URLs & Numeric Parity",
    sub: "Preserving technical tokens",
    note:
      "Tests whether SentencePiece preserves inline code identifiers, HTTPS URLs, versions, and decimal percentages without mangling ASCII symbols.",
    text:
      "Call `translateBatch()` via https://webai.show/models/opus-mt-tc-big-en-tr/ with max_new_tokens=256 to reduce errors by 99.4% in 2026.",
    maxNewTokens: 192,
  },
  {
    id: "negation-interrogative",
    title: "Negation & Interrogative Clitics",
    sub: "Stacked -ma/-me + -mi/-mı",
    note:
      "Combines negative polarity, modality, and embedded questions to stress Turkish `-ma/-me` negation and `-mi/-mı/-mu/-mü` clitic placement.",
    text:
      "Didn't you tell him that we shouldn't deploy the update until the Turkish tests pass, or wouldn't that matter?",
    maxNewTokens: 160,
  },
  {
    id: "long-context-truncation",
    title: "Long-Input & Tight Token Budget",
    sub: "Honest truncation boundary",
    note:
      "Feeds a multi-clause paragraph with max_new_tokens=48 to surface honest output truncation telemetry rather than hiding clipped sentences.",
    text:
      "Modern web applications increasingly rely on local neural models for privacy-preserving document translation, offline accessibility tooling, real-time subtitle generation, customer support triage, and interactive education software across desktop and mobile devices without uploading sensitive user records to remote cloud APIs.",
    maxNewTokens: 48,
  },
];

export const MULTI_MODEL_PRESETS = [
  {
    id: "mm-browser-ai",
    label: "Browser AI & Privacy",
    text:
      "Artificial intelligence now runs directly inside your browser without sending personal data to remote servers.",
  },
  {
    id: "mm-istanbul-ferry",
    label: "Istanbul Ferry & Diacritics",
    text:
      "Tomorrow morning we will take the ferry across the Bosphorus from Kadıköy to Karaköy and drink Turkish tea.",
  },
  {
    id: "mm-agglutination",
    label: "Agglutinative Verbs",
    text:
      "Our engineers could not understand why the database connection failed yesterday afternoon.",
  },
  {
    id: "mm-release-numbers",
    label: "Release Notes & Numbers",
    text:
      "Version 3.7.5 reduces memory usage by 24.5% on desktop browsers and caches weights locally.",
  },
  {
    id: "mm-code-mix",
    label: "Technical Code-Mix Leak Probe",
    text:
      "Run `npm run build` inside `dist/workers/` and verify HTTP 200 OK headers on Cloudflare Workers.",
  },
];
