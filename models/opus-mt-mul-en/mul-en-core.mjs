// Pure, Node-testable domain core for OPUS-MT Multilingual→English (Many→One)
// (Helsinki-NLP/opus-mt-mul-en → Xenova/opus-mt-mul-en).
// Zero DOM or browser globals: runs identically in the Web Worker, browser pages, and Node tests.

export const SLUG = "opus-mt-mul-en";
export const UPSTREAM_MODEL = "Helsinki-NLP/opus-mt-mul-en";
export const ONNX_REPO = "Xenova/opus-mt-mul-en";
export const TASK = "translation";
export const DTYPE = "q8";
export const DEVICE = "wasm";
export const RUNTIME = "transformers.js";
export const LICENSE_NAME = "Apache-2.0";
export const LICENSE_URL = "https://www.apache.org/licenses/LICENSE-2.0";

// Verified live via https://huggingface.co/api/models/Xenova/opus-mt-mul-en?blobs=true
export const ENCODER_BYTES = 52_475_294; // onnx/encoder_model_quantized.onnx
export const DECODER_BYTES = 59_785_040; // onnx/decoder_model_merged_quantized.onnx
export const ONNX_TOTAL_BYTES = ENCODER_BYTES + DECODER_BYTES; // 112,260,334 B (112.26 MB q8 ONNX)
export const MODEL_ONNX_MB = 112.26;
export const TOKENIZER_BYTES = 6_089_424; // tokenizer.json
export const CONFIG_BYTES = 1_390 + 293 + 282; // config.json + generation_config.json + tokenizer_config.json
export const MODEL_TOTAL_BYTES = ONNX_TOTAL_BYTES + TOKENIZER_BYTES + CONFIG_BYTES; // 118,351,723 B
export const MODEL_SIZE_MB = 118.35;

// Verified live via Xenova/opus-mt-mul-en config.json, generation_config.json, tokenizer.json, vocab.json
export const MODEL_VOCAB_SIZE = 64_172;
export const MODEL_MAX_LENGTH = 512;
export const ENCODER_LAYERS = 6;
export const DECODER_LAYERS = 6;
export const D_MODEL = 512;
export const ATTENTION_HEADS = 8;
export const FFN_DIM = 2048;
export const PAD_TOKEN_ID = 64_171;
export const DECODER_START_TOKEN_ID = 64_171;
export const EOS_TOKEN_ID = 0;
export const UNK_TOKEN_ID = 2; // tokenizer.json sets model.unk_id = 2 (vocab["."] = 2)
export const DEFAULT_CONFIG_BEAMS = 6;

// Representative language families covered by Helsinki-NLP/opus-mt-mul-en (200+ ISO-639-3 codes)
export const LANGUAGE_FAMILIES = [
  {
    code: "it",
    name: "Italian",
    family: "Romance",
    script: "Latin",
    bcp47: "it",
    strayTag: ">>ita<<",
  },
  {
    code: "fr",
    name: "French",
    family: "Romance",
    script: "Latin",
    bcp47: "fr",
    strayTag: ">>fra<<",
  },
  {
    code: "es",
    name: "Spanish",
    family: "Romance",
    script: "Latin",
    bcp47: "es",
    strayTag: ">>spa<<",
  },
  {
    code: "pt",
    name: "Portuguese",
    family: "Romance",
    script: "Latin",
    bcp47: "pt",
    strayTag: ">>por<<",
  },
  {
    code: "de",
    name: "German",
    family: "Germanic",
    script: "Latin",
    bcp47: "de",
    strayTag: ">>deu<<",
  },
  {
    code: "nl",
    name: "Dutch",
    family: "Germanic",
    script: "Latin",
    bcp47: "nl",
    strayTag: ">>nld<<",
  },
  {
    code: "ru",
    name: "Russian",
    family: "Slavic",
    script: "Cyrillic",
    bcp47: "ru",
    strayTag: ">>rus<<",
  },
  {
    code: "uk",
    name: "Ukrainian",
    family: "Slavic",
    script: "Cyrillic",
    bcp47: "uk",
    strayTag: ">>ukr<<",
  },
  {
    code: "pl",
    name: "Polish",
    family: "Slavic",
    script: "Latin",
    bcp47: "pl",
    strayTag: ">>pol<<",
  },
  {
    code: "ja",
    name: "Japanese",
    family: "Japonic",
    script: "Kana + Kanji",
    bcp47: "ja",
    strayTag: ">>jpn<<",
  },
  {
    code: "zh",
    name: "Chinese",
    family: "Sino-Tibetan",
    script: "Han",
    bcp47: "zh",
    strayTag: ">>cmn<<",
  },
  {
    code: "ar",
    name: "Arabic",
    family: "Semitic",
    script: "Arabic",
    bcp47: "ar",
    strayTag: ">>ara<<",
  },
  {
    code: "tr",
    name: "Turkish",
    family: "Turkic",
    script: "Latin",
    bcp47: "tr",
    strayTag: ">>tur<<",
  },
  {
    code: "hi",
    name: "Hindi",
    family: "Indo-Aryan",
    script: "Devanagari",
    bcp47: "hi",
    strayTag: ">>hin<<",
  },
  {
    code: "fi",
    name: "Finnish",
    family: "Uralic",
    script: "Latin",
    bcp47: "fi",
    strayTag: ">>fin<<",
  },
  {
    code: "ko",
    name: "Korean",
    family: "Koreanic",
    script: "Hangul",
    bcp47: "ko",
    strayTag: ">>kor<<",
  },
];

const LANG_META_MAP = new Map(LANGUAGE_FAMILIES.map((l) => [l.code, l]));

export function getLanguageMeta(code) {
  const key = String(code ?? "").trim().toLowerCase();
  return LANG_META_MAP.get(key) || {
    code: key || "und",
    name: key ? key.toUpperCase() : "Auto-detect",
    family: "Multilingual",
    script: "Multi-script",
    bcp47: key || "und",
    strayTag: ">>mul<<",
  };
}

// Stage 2: DeBERTa-v3 Zero-Shot NLI (reuses ../zero-shot-text/worker.js)
export const DEBERTA_UPSTREAM_MODEL = "cross-encoder/nli-deberta-v3-xsmall";
export const DEBERTA_ONNX_REPO = "Xenova/nli-deberta-v3-xsmall";
export const DEBERTA_DTYPE = "q8";
export const DEBERTA_SIZE_MB = 87.25;
export const DEBERTA_LICENSE = "MIT";
export const COMBINED_MULTI_MB = 205.6;

export const DEFAULT_NUM_BEAMS = 1;
export const MIN_NUM_BEAMS = 1;
export const MAX_NUM_BEAMS = 6;
export const DEFAULT_LENGTH_PENALTY = 1.0;
export const MIN_LENGTH_PENALTY = 0.5;
export const MAX_LENGTH_PENALTY = 2.0;
export const DEFAULT_MAX_NEW_TOKENS = 256;
export const MIN_MAX_NEW_TOKENS = 16;
export const MAX_MAX_NEW_TOKENS = 512;
export const DEFAULT_NO_REPEAT_NGRAM = 3;
export const MIN_NO_REPEAT_NGRAM = 0;
export const MAX_NO_REPEAT_NGRAM = 6;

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

export function clampNoRepeatNgram(val) {
  const n = Math.round(Number(val));
  if (!Number.isFinite(n)) return 0;
  return Math.min(MAX_NO_REPEAT_NGRAM, Math.max(MIN_NO_REPEAT_NGRAM, n));
}

export function calcTokensPerSec(tokenCount, ms) {
  const toks = Number(tokenCount);
  const dur = Number(ms);
  if (!Number.isFinite(toks) || !Number.isFinite(dur) || toks <= 0 || dur <= 0) return 0;
  return Math.round((toks / (dur / 1000)) * 10) / 10;
}

export function formatDurationMs(ms) {
  const n = Number(ms);
  if (!Number.isFinite(n) || n < 0) return "—";
  if (n < 1000) return `${Math.round(n)} ms`;
  return `${(n / 1000).toFixed(2)} s`;
}

// ── Architecture Pipeline Strip Metadata ─────────────────────────────────────

export const ARCHITECTURE_STAGES = [
  {
    step: "1. Zero-Tag 200+ Language Input",
    detail:
      "vocab.json contains 0 >>lang<< tokens across 64,172 pieces: Latin, Cyrillic, Han, Kana, Arabic, and Devanagari enter raw without prefix tokens.",
  },
  {
    step: "2. Shared 64,172-Piece Unigram SPM",
    detail:
      "One 6.09 MB SentencePiece tokenizer spans 200+ ISO-639-3 varieties; tokenizer.json maps unseen OOV pieces or stray >>xxx<< tags to unk_id = 2 ('.').",
  },
  {
    step: "3. 6+6 MarianMT Encoder-Decoder",
    detail:
      "encoder_model_quantized.onnx (52.48 MB) + decoder_model_merged_quantized.onnx (59.79 MB) = 112.26 MB q8 ONNX (118.35 MB first visit) with d_model=512.",
  },
  {
    step: "4. Breadth vs Per-Language Capacity",
    detail:
      "High-resource European, Slavic, and short CJK/Arabic phrases normalize into English offline, while rare scripts expose capacity & unk_id=2 trade-offs.",
  },
];

// ── Multi-Script & Language Family Detector ──────────────────────────────────

export function hasStrayControlTag(text) {
  return /^(?:>>[A-Za-z0-9_+-]+<<\s*)+/.test(String(text ?? "").trim());
}

export function stripStrayControlTags(text) {
  return String(text ?? "").trim().replace(/^(?:>>[A-Za-z0-9_+-]+<<\s*)+/, "");
}

const LATIN_HINTS = [
  {
    code: "fr",
    chars: /[œŒêÊëËïÏûÛùÙàÀâÂçÇéÉèÈ]/g,
    words: new Set([
      "le",
      "la",
      "les",
      "des",
      "dans",
      "pour",
      "avec",
      "sans",
      "votre",
      "notre",
      "bonjour",
      "partira",
      "vol",
      "données",
      "navigateur",
    ]),
  },
  {
    code: "es",
    chars: /[ñÑ¿¡áÁéÉíÍóÓúÚ]/g,
    words: new Set([
      "el",
      "la",
      "los",
      "las",
      "para",
      "por",
      "reunión",
      "empezará",
      "diez",
      "cliente",
      "minutos",
      "empresa",
      "trabajo",
      "piel",
    ]),
  },
  {
    code: "it",
    chars: /[ìÌàÀèÈéÉòÒùÙ]/g,
    words: new Set([
      "stazione",
      "centrale",
      "minuti",
      "piedi",
      "museo",
      "belle",
      "arti",
      "grazie",
      "buongiorno",
      "sono",
      "alla",
      "delle",
      "dal",
    ]),
  },
  {
    code: "pt",
    chars: /[ãÃõÕçÇáÁéÉíÍóÓúÚ]/g,
    words: new Set([
      "fatura",
      "cartão",
      "crédito",
      "ontem",
      "noite",
      "navegador",
      "privacidade",
      "executa",
      "obrigado",
      "não",
      "para",
      "com",
      "pelo",
    ]),
  },
  {
    code: "de",
    chars: /[äÄöÖüÜß]/g,
    words: new Set([
      "der",
      "die",
      "das",
      "zug",
      "nach",
      "heute",
      "bitte",
      "mit",
      "von",
      "und",
      "pünktlich",
      "uhr",
      "verspätung",
      "rechnung",
    ]),
  },
  {
    code: "nl",
    chars: /[ëËïÏéÉ]/g,
    words: new Set([
      "het",
      "de",
      "trein",
      "naar",
      "over",
      "vijf",
      "minuten",
      "spoor",
      "uw",
      "gegevens",
      "werkt",
      "zonder",
    ]),
  },
  {
    code: "pl",
    chars: /[ąĄćĆęĘłŁńŃóÓśŚźŹżŻ]/g,
    words: new Set([
      "pociąg",
      "warszawy",
      "odjeżdża",
      "peronu",
      "godzinie",
      "sztuczna",
      "przeglądarce",
      "bez",
      "danych",
    ]),
  },
  {
    code: "tr",
    chars: /[çÇğĞıİöÖşŞüÜ]/g,
    words: new Set([
      "hesabıma",
      "giriş",
      "yapamıyorum",
      "şifre",
      "çalışmıyor",
      "yapay",
      "zeka",
      "sunucuya",
      "doğrudan",
    ]),
  },
  {
    code: "fi",
    chars: /[äÄöÖ]/g,
    words: new Set([
      "juna",
      "helsinkiin",
      "lähtee",
      "kymmenen",
      "minuutin",
      "kuluttua",
      "raiteelta",
      "kaksi",
    ]),
  },
  {
    code: "sv",
    chars: /[åÅäÄöÖ]/g,
    words: new Set([
      "tåget",
      "till",
      "stockholm",
      "avgår",
      "om",
      "tio",
      "minuter",
      "från",
      "spår",
      "tre",
    ]),
  },
];

/**
 * Detect primary script family and best-effort language code across Latin, Cyrillic,
 * Japanese Kana+Kanji, Chinese Han, Arabic, Hangul, Devanagari, Greek, Hebrew, and Thai.
 */
export function detectSourceScriptAndLang(text) {
  const raw = stripStrayControlTags(text);
  if (!raw) {
    return {
      code: "und",
      name: "Auto-detect",
      family: "Multilingual",
      script: "Empty",
      bcp47: "und",
      confidence: 0,
      isMixed: false,
      scriptsDetected: [],
    };
  }

  const kanaCount = (raw.match(/[\u3040-\u309F\u30A0-\u30FF]/g) || []).length;
  const hanCount = (raw.match(/[\u4E00-\u9FFF]/g) || []).length;
  const hangulCount = (raw.match(/[\uAC00-\uD7AF\u1100-\u11FF\u3130-\u318F]/g) || []).length;
  const cyrillicCount = (raw.match(/[\u0400-\u04FF]/g) || []).length;
  const arabicCount = (raw.match(/[\u0600-\u06FF]/g) || []).length;
  const devanagariCount = (raw.match(/[\u0900-\u097F]/g) || []).length;
  const greekCount = (raw.match(/[\u0370-\u03FF]/g) || []).length;
  const hebrewCount = (raw.match(/[\u0590-\u05FF]/g) || []).length;
  const thaiCount = (raw.match(/[\u0E00-\u0E7F]/g) || []).length;
  const latinCount = (raw.match(/[A-Za-z\u00C0-\u024F\u1E00-\u1EFF]/g) || []).length;

  const scriptsDetected = [];
  if (kanaCount > 0) scriptsDetected.push("Kana");
  if (hanCount > 0) scriptsDetected.push("Han");
  if (hangulCount > 0) scriptsDetected.push("Hangul");
  if (cyrillicCount > 0) scriptsDetected.push("Cyrillic");
  if (arabicCount > 0) scriptsDetected.push("Arabic");
  if (devanagariCount > 0) scriptsDetected.push("Devanagari");
  if (greekCount > 0) scriptsDetected.push("Greek");
  if (hebrewCount > 0) scriptsDetected.push("Hebrew");
  if (thaiCount > 0) scriptsDetected.push("Thai");
  if (latinCount > 0) scriptsDetected.push("Latin");

  const nonAsciiScriptBuckets = [
    kanaCount > 0 ? "ja" : null,
    hanCount > 0 && kanaCount === 0 ? "zh" : null,
    hangulCount > 0 ? "ko" : null,
    cyrillicCount > 0 ? "cyrl" : null,
    arabicCount > 0 ? "ar" : null,
    devanagariCount > 0 ? "hi" : null,
    greekCount > 0 ? "el" : null,
    hebrewCount > 0 ? "he" : null,
    thaiCount > 0 ? "th" : null,
  ].filter(Boolean);

  const isMixedScript = nonAsciiScriptBuckets.length >= 2 ||
    (nonAsciiScriptBuckets.length >= 1 && latinCount >= 18 &&
      !/\b(?:CPU|WASM|ONNX|API|CSV|SRT|JSON|AI|MB|ms|q8)\b/.test(raw));

  const counts = [
    { kind: "ja", n: kanaCount > 0 ? kanaCount + hanCount : 0 },
    { kind: "zh", n: kanaCount === 0 ? hanCount : 0 },
    { kind: "ko", n: hangulCount },
    { kind: "cyrl", n: cyrillicCount },
    { kind: "ar", n: arabicCount },
    { kind: "hi", n: devanagariCount },
    { kind: "el", n: greekCount },
    { kind: "he", n: hebrewCount },
    { kind: "th", n: thaiCount },
    { kind: "latin", n: latinCount },
  ].sort((a, b) => b.n - a.n);

  const top = counts[0];
  if (!top || top.n === 0) {
    return {
      ...getLanguageMeta("und"),
      confidence: 0,
      isMixed: false,
      scriptsDetected,
    };
  }

  if (top.kind === "ja") {
    return { ...getLanguageMeta("ja"), confidence: 0.96, isMixed: isMixedScript, scriptsDetected };
  }
  if (top.kind === "zh") {
    return { ...getLanguageMeta("zh"), confidence: 0.94, isMixed: isMixedScript, scriptsDetected };
  }
  if (top.kind === "ko") {
    return { ...getLanguageMeta("ko"), confidence: 0.96, isMixed: isMixedScript, scriptsDetected };
  }
  if (top.kind === "ar") {
    return { ...getLanguageMeta("ar"), confidence: 0.95, isMixed: isMixedScript, scriptsDetected };
  }
  if (top.kind === "hi") {
    return { ...getLanguageMeta("hi"), confidence: 0.94, isMixed: isMixedScript, scriptsDetected };
  }
  if (top.kind === "cyrl") {
    const isUkr = /[іїєґІЇЄҐ]/.test(raw);
    const code = isUkr ? "uk" : "ru";
    return { ...getLanguageMeta(code), confidence: 0.92, isMixed: isMixedScript, scriptsDetected };
  }
  if (top.kind === "el") {
    return {
      code: "el",
      name: "Greek",
      family: "Hellenic",
      script: "Greek",
      bcp47: "el",
      strayTag: ">>ell<<",
      confidence: 0.94,
      isMixed: isMixedScript,
      scriptsDetected,
    };
  }
  if (top.kind === "he") {
    return {
      code: "he",
      name: "Hebrew",
      family: "Semitic",
      script: "Hebrew",
      bcp47: "he",
      strayTag: ">>heb<<",
      confidence: 0.94,
      isMixed: isMixedScript,
      scriptsDetected,
    };
  }
  if (top.kind === "th") {
    return {
      code: "th",
      name: "Thai",
      family: "Kra-Dai",
      script: "Thai",
      bcp47: "th",
      strayTag: ">>tha<<",
      confidence: 0.94,
      isMixed: isMixedScript,
      scriptsDetected,
    };
  }

  // Latin script scoring
  const tokens = raw.toLowerCase().match(/[\p{L}'’-]+/gu) || [];
  let bestCode = "und";
  let bestScore = 0;
  let secondScore = 0;
  for (const h of LATIN_HINTS) {
    let sc = 0;
    const chHits = raw.match(h.chars) || [];
    sc += chHits.length * 3;
    for (const tok of tokens) {
      if (h.words.has(tok)) sc += 4.5;
    }
    if (h.code === "de" && /\b(?:der|die|das|und|mit|für|von)\b/i.test(raw)) sc += 3;
    if (h.code === "pl" && /[łńśźżąćę]/i.test(raw)) sc += 6;
    if (h.code === "tr" && /[ğışİŞ]/i.test(raw)) sc += 6;
    if (h.code === "nl" && /\b(?:het|naar|voor|zijn|van|met)\b/i.test(raw)) sc += 3;
    if (sc > bestScore) {
      secondScore = bestScore;
      bestScore = sc;
      bestCode = h.code;
    } else if (sc > secondScore) {
      secondScore = sc;
    }
  }

  const meta = getLanguageMeta(bestScore > 0 ? bestCode : "und");
  const total = bestScore + secondScore || 1;
  const conf = bestScore > 0 ? Math.min(0.96, Math.round((bestScore / total) * 100) / 100) : 0.4;
  const isMixedLatin = secondScore >= 9 && bestScore > 0 && secondScore / bestScore >= 0.55;

  return {
    ...meta,
    confidence: conf,
    isMixed: isMixedScript || isMixedLatin,
    scriptsDetected,
  };
}

// ── Curated 5-Route Presets (Grounded in Live Xenova/opus-mt-mul-en Runs) ────

export const OVERVIEW_PRESETS = [
  {
    id: "it-transit",
    langCode: "it",
    label: "Italian · Transit",
    register: "Italian (Romance) · pro-drop & prepositional contractions",
    text: "La stazione centrale è a dieci minuti a piedi dal museo delle belle arti.",
  },
  {
    id: "ru-refund",
    langCode: "ru",
    label: "Russian · Order Refund",
    register: "Russian (Cyrillic Slavic) · negated past + refund request",
    text: "Мой заказ не пришёл вовремя, и я хочу вернуть деньги за покупку.",
  },
  {
    id: "ja-walk",
    langCode: "ja",
    label: "Japanese · Daily Walk",
    register: "Japanese (Kana + Kanji) · multi-sentence with 。 delimiter",
    text: "今日はいい天気ですね。公園を散歩しましょう。",
  },
  {
    id: "zh-order",
    langCode: "zh",
    label: "Chinese · Order Status",
    register: "Chinese (Simplified Han) · unsegmented characters",
    text: "我昨天购买的订单还没有收到，请帮我查询物流状态。",
  },
  {
    id: "uk-account",
    langCode: "uk",
    label: "Ukrainian · Security",
    register: "Ukrainian (Cyrillic Slavic · і/ї) · passive security alert",
    text: "Мій обліковий запис заблоковано після оновлення пароля.",
  },
  {
    id: "fr-browser",
    langCode: "fr",
    label: "French · Browser AI",
    register: "French (Romance) · elision L' & nasal/accented Latin",
    text:
      "L'intelligence artificielle fonctionne désormais directement dans votre navigateur sans envoyer de données à un serveur externe.",
  },
  {
    id: "es-meeting",
    langCode: "es",
    label: "Spanish · Schedule",
    register: "Spanish (Romance) · future tense & numeric duration",
    text: "La reunión empezará a las diez en punto y durará cuarenta minutos.",
  },
  {
    id: "ar-browser",
    langCode: "ar",
    label: "Arabic · Privacy",
    register: "Arabic (RTL Semitic) · right-to-left script normalization",
    text: "يعمل الذكاء الاصطناعي الآن مباشرة في متصفحك دون إرسال البيانات إلى خادم خارجي.",
  },
];

export const BASICS_PRESETS = [
  {
    id: "it-museum",
    langCode: "it",
    title: "Italian · Transit & Arts",
    sub: "Beam / length_penalty / n-gram guard",
    text: "La stazione centrale è a dieci minuti a piedi dal museo delle belle arti.",
  },
  {
    id: "ru-order",
    langCode: "ru",
    title: "Russian · Order Inquiry",
    sub: "Cyrillic → English clause order",
    text: "Мой заказ не пришёл вовремя, и я хочу вернуть деньги за покупку.",
  },
  {
    id: "ja-weather",
    langCode: "ja",
    title: "Japanese · Two-Sentence Kana",
    sub: "SOV → SVO + 。 boundary",
    text: "今日はいい天気ですね。公園を散歩しましょう。",
  },
  {
    id: "fi-repeat",
    langCode: "fi",
    title: "Finnish · Repetition Guard",
    sub: "Shows no_repeat_ngram_size impact",
    text: "Juna Helsinkiin lähtee kymmenen minuutin kuluttua raiteelta kaksi.",
  },
];

export const PREFIX_ABLATION_PROBES = [
  {
    id: "fr-tag",
    langCode: "fr",
    label: "French · Raw vs >>fra<<",
    raw:
      "L'intelligence artificielle fonctionne désormais directement dans votre navigateur sans envoyer de données à un serveur externe.",
    prefixed:
      ">>fra<< L'intelligence artificielle fonctionne désormais directement dans votre navigateur sans envoyer de données à un serveur externe.",
    note:
      "vocab.json has 0 >>lang<< tokens and tokenizer.json sets unk_id=2 ('.'), so >>fra<< prepends a literal '.' (#2) token and perturbs decoder output.",
  },
  {
    id: "ja-tag",
    langCode: "ja",
    label: "Japanese · Raw vs >>jpn<<",
    raw: "今日はいい天気ですね。公園を散歩しましょう。",
    prefixed: ">>jpn<< 今日はいい天気ですね。公園を散歩しましょう。",
    note:
      "Prepending >>jpn<< injects an extra unk_id=2 ('.') token before Japanese Kana/Kanji instead of selecting a language.",
  },
  {
    id: "ar-tag",
    langCode: "ar",
    label: "Arabic · Raw vs >>ara<<",
    raw: "يعمل الذكاء الاصطناعي الآن مباشرة في متصفحك دون إرسال البيانات إلى خادم خارجي.",
    prefixed:
      ">>ara<< يعمل الذكاء الاصطناعي الآن مباشرة في متصفحك دون إرسال البيانات إلى خادم خارجي.",
    note:
      "Demonstrates why opus-mt-mul-en (Many→One) accepts raw RTL/CJK/Cyrillic/Latin directly without 1→Many >>lang<< tags.",
  },
];

export const PRACTICAL_SRT_PRESET = `1
00:00:01,000 --> 00:00:04,200
La stazione centrale è a dieci minuti a piedi dal museo delle belle arti.

2
00:00:04,600 --> 00:00:08,100
Мой заказ не пришёл вовремя, и я хочу вернуть деньги за покупку.

3
00:00:08,500 --> 00:00:12,000
今日はいい天気ですね。公園を散歩しましょう。

4
00:00:12,400 --> 00:00:16,200
La reunión empezará a las diez en punto y durará cuarenta minutos.

5
00:00:16,600 --> 00:00:20,100
今天天气很好，我们去公园散步吧。
`;

export const PRACTICAL_CSV_PRESET = `ticket_id,lang,source_text,priority
GL-101,uk,"Мій обліковий запис заблоковано після оновлення пароля.",high
GL-102,ru,"Мой заказ не пришёл вовремя, и я хочу вернуть деньги за покупку.",high
GL-103,it,"La stazione centrale è a dieci minuti a piedi dal museo delle belle arti.",low
GL-104,ja,"昨日の夜、クレジットカードが二重に請求されました。返金をお願いします。",high
GL-105,zh,"今天天气很好，我们去公园散步吧。",low
GL-106,es,"La reunión empezará a las diez en punto y durará cuarenta minutos.",medium
`;

export const PRACTICAL_TXT_PRESET =
  `La stazione centrale è a dieci minuti a piedi dal museo delle belle arti.

Мой заказ не пришёл вовремя, и я хочу вернуть деньги за покупку.

Мій обліковий запис заблоковано після оновлення пароля.`;

export const PRACTICAL_GLOSSARY_PRESET = `stazione centrale => central station
museo => museum
заказ => order
деньги => money
обліковий запис => account
пароля => password
парк => park
`;

export const WILD_STRESS_PROBES = [
  {
    id: "unk-id-hangul",
    title: "OOV unk_id=2 ('.') Leakage",
    category: "vocab-capacity",
    metricLabel: "OOV #2 count",
    langCode: "ko",
    input: "인공지능이 이제 외부 서버로 데이터를 전송하지 않고 브라우저에서 직접 실행됩니다.",
    note:
      "Empirically reveals tokenizer.json's unk_id=2 ('.') defect: rare Hangul syllables missing from the 64,172 shared vocab fall back to '.' (#2), causing degenerate punctuation runs.",
  },
  {
    id: "multi-script-switch",
    title: "3-Script Code-Switch",
    category: "code-switching",
    metricLabel: "3 scripts",
    langCode: "mixed",
    input: "La stazione centrale è aperta. Мой заказ не пришёл. 今天天气很好。",
    note:
      "Mixes Latin (Italian), Cyrillic (Russian), and Han (Chinese) in a single encoder pass with zero language tags.",
  },
  {
    id: "ngram-repetition",
    title: "Repetition Loop Stress",
    category: "decoding-drift",
    metricLabel: "n-gram guard",
    langCode: "fi",
    input: "Juna Helsinkiin lähtee kymmenen minuutin kuluttua raiteelta kaksi.",
    note:
      "Low-resource Uralic input where unguarded greedy decoding can repeat phrases; toggle no_repeat_ngram_size=3 in Basics or compare here.",
  },
  {
    id: "stray-tag-perturbation",
    title: "Stray >>deu<< Tag Noise",
    category: "control-tag",
    metricLabel: "Token #2 shift",
    langCode: "de",
    input: ">>deu<< Bitte senden Sie uns die Rechnung bis Freitag per E-Mail.",
    note:
      "Supplying an unsupported 1→Many >>deu<< tag maps it to token #2 ('.') instead of selecting German.",
  },
  {
    id: "numeric-iso-parity",
    title: "Multi-Script Numeric Parity",
    category: "numeric-parity",
    metricLabel: "100% digit parity",
    langCode: "ru",
    input: "Заказ 4821 от 2026-11-29 на сумму 118.35 евро (скидка 15%) доставлен в 14:30.",
    note:
      "Checks whether Cyrillic order IDs, ISO dates (2026-11-29), decimals (118.35), and times (14:30) survive translation intact.",
  },
  {
    id: "entity-compression",
    title: "64K Shared Entity Drift",
    category: "capacity-tradeoff",
    metricLabel: "Entity fidelity",
    langCode: "sv",
    input: "Tåget till Stockholm avgår om tio minuter från spår tre.",
    note:
      "Shows the breadth-vs-accuracy trade-off of a single 64K-vocab 200-language checkpoint on Nordic proper nouns compared to dedicated bilingual models.",
  },
];

export const DEFAULT_TRIAGE_LABELS = [
  "billing and refund",
  "account access and security",
  "shipping and delivery",
  "meeting and schedule",
  "travel and directions",
];

export const TRIAGE_PRESETS = [
  {
    id: "ticket-ru-refund",
    ticketId: "MUL-401",
    langCode: "ru",
    title: "Russian · Delayed Order Refund",
    sub: "RU → EN → shipping / refund",
    text: "Мой заказ не пришёл вовремя, и я хочу вернуть деньги за покупку.",
  },
  {
    id: "ticket-uk-security",
    ticketId: "MUL-402",
    langCode: "uk",
    title: "Ukrainian · Locked Account",
    sub: "UK → EN → account security",
    text: "Мій обліковий запис заблоковано після оновлення пароля.",
  },
  {
    id: "ticket-ja-billing",
    ticketId: "MUL-403",
    langCode: "ja",
    title: "Japanese · Double Credit Charge",
    sub: "JA → EN → billing and refund",
    text: "昨日の夜、クレジットカードが二重に請求されました。返金をお願いします。",
  },
  {
    id: "ticket-es-schedule",
    ticketId: "MUL-404",
    langCode: "es",
    title: "Spanish · Meeting Timing",
    sub: "ES → EN → meeting and schedule",
    text: "La reunión empezará a las diez en punto y durará cuarenta minutos.",
  },
  {
    id: "ticket-it-transit",
    ticketId: "MUL-405",
    langCode: "it",
    title: "Italian · Station Directions",
    sub: "IT → EN → travel and directions",
    text: "La stazione centrale è a dieci minuti a piedi dal museo delle belle arti.",
  },
];

// ── Multi-Script Sentence Splitter ───────────────────────────────────────────

const LATIN_ABBREVIATIONS = new Set([
  "sr",
  "sra",
  "srta",
  "dr",
  "dra",
  "prof",
  "m",
  "mme",
  "mlle",
  "st",
  "av",
  "bd",
  "etc",
  "z.b",
  "d.h",
  "p.ej",
  "c.à.d",
  "vol",
  "fig",
  "approx",
]);

function splitOverlongClause(sentence, maxChars) {
  const s = String(sentence ?? "").trim();
  if (!s) return [];
  if ([...s].length <= maxChars) return [s];

  const out = [];
  let remaining = s;
  while ([...remaining].length > maxChars) {
    const slice = [...remaining].slice(0, maxChars).join("");
    let cut = -1;
    for (const sep of ["；", "、", "; ", ": ", " — ", " - ", ", "]) {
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
 * Split multi-script prose (Latin, Cyrillic, CJK 。！？, Arabic ؟, Devanagari ।)
 * into MarianMT-safe sentences while preserving decimals and abbreviations.
 */
export function splitMultilingualSentences(text, { maxChars = 260 } = {}) {
  const raw = String(text ?? "").trim();
  if (!raw) return [];

  const sentences = [];
  const paragraphs = raw.split(/\r?\n+/).map((p) => p.trim()).filter(Boolean);

  for (const para of paragraphs) {
    let start = 0;
    let openQ = 0;
    let openEx = 0;

    for (let i = 0; i < para.length; i++) {
      const ch = para[i];
      if (ch === "¿") openQ += 1;
      else if (ch === "¡") openEx += 1;

      const isCjkOrIndicEnd = ch === "。" || ch === "！" || ch === "？" || ch === "؟" || ch === "।";
      const isAsciiEnd = ch === "." || ch === "!" || ch === "?" || ch === "…";
      if (!isCjkOrIndicEnd && !isAsciiEnd) continue;

      if (ch === "?") openQ = Math.max(0, openQ - 1);
      if (ch === "!") openEx = Math.max(0, openEx - 1);

      let punctEnd = i + 1;
      while (punctEnd < para.length && /[.!?…。！？؟।]/.test(para[punctEnd])) {
        if (para[punctEnd] === "?") openQ = Math.max(0, openQ - 1);
        if (para[punctEnd] === "!") openEx = Math.max(0, openEx - 1);
        punctEnd += 1;
      }
      let end = punctEnd;
      while (end < para.length && /["'»”’」』）\])]/.test(para[end])) end += 1;

      if (!isCjkOrIndicEnd) {
        if (end < para.length && !/\s/.test(para[end])) {
          i = end - 1;
          continue;
        }
        if (openQ > 0 || openEx > 0) {
          i = end - 1;
          continue;
        }
        if (ch === "." && punctEnd === i + 1) {
          const before = para.slice(start, i);
          const lastWord = (before.match(/([\p{L}\p{N}.-]+)$/u) || [])[1] || "";
          if (LATIN_ABBREVIATIONS.has(lastWord.toLowerCase()) || /^\p{Lu}$/u.test(lastWord)) {
            continue;
          }
        }
      }

      const chunk = para.slice(start, end).trim();
      if (chunk) sentences.push(...splitOverlongClause(chunk, maxChars));
      start = end;
      while (start < para.length && /\s/.test(para[start])) start += 1;
      i = start - 1;
    }

    const tail = para.slice(start).trim();
    if (tail) sentences.push(...splitOverlongClause(tail, maxChars));
  }

  return sentences;
}

// ── SentencePiece Token Grouping & Diagnostics ───────────────────────────────

export function formatSubwordPieces(tokens, ids, rawInput) {
  const list = Array.isArray(tokens) ? tokens : [];
  const idList = Array.isArray(ids) ? ids : [];
  const pieces = [];
  let wordCount = 0;
  let subwordCount = 0;
  let contentPieces = 0;
  let unkFallbackCount = 0;

  for (let i = 0; i < list.length; i++) {
    const piece = String(list[i] ?? "");
    const id = Number(idList[i] ?? 0);
    if (id === UNK_TOKEN_ID && piece === ".") {
      unkFallbackCount += 1;
    }
    if (piece === "</s>" || piece === "<pad>" || piece === "<unk>") {
      pieces.push({ piece, id, kind: "special" });
    } else if (piece.startsWith("▁")) {
      wordCount += 1;
      contentPieces += 1;
      pieces.push({ piece, id, kind: "start" });
    } else {
      subwordCount += 1;
      contentPieces += 1;
      pieces.push({ piece, id, kind: "subword" });
    }
  }

  const rawUnits = String(rawInput ?? "").trim().split(/\s+/).filter(Boolean).length;
  const fertility = rawUnits > 0 ? Math.round((contentPieces / rawUnits) * 100) / 100 : 0;
  return {
    pieces,
    wordCount,
    subwordCount,
    contentPieces,
    unkFallbackCount,
    fertility,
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

export function computeNumericParity(sourceText, targetText) {
  const numsSrc = String(sourceText ?? "").match(/\d+(?:[.,]\d+)?/g) || [];
  const numsTgt = String(targetText ?? "").match(/\d+(?:[.,]\d+)?/g) || [];
  const tgtCounts = new Map();
  for (const n of numsTgt) tgtCounts.set(n, (tgtCounts.get(n) || 0) + 1);
  let matched = 0;
  for (const n of numsSrc) {
    const rem = tgtCounts.get(n) || 0;
    if (rem > 0) {
      matched += 1;
      tgtCounts.set(n, rem - 1);
    }
  }
  const total = numsSrc.length;
  const preservedPct = total > 0 ? Math.round((matched / total) * 1000) / 10 : 100;
  return { expectedCount: total, matchedCount: matched, preservedPct };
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
  const tgtWords = tgt ? tgt.split(/\s+/).filter((w) => /[\p{L}\p{N}]/u.test(w)).length : 0;
  const srcChars = [...src].length;
  const tgtChars = [...tgt].length;
  const charExpansionPct = srcChars > 0
    ? Math.round(((tgtChars - srcChars) / srcChars) * 1000) / 10
    : 0;
  const fertility = srcWords > 0 ? Math.round((Number(inTokens) / srcWords) * 100) / 100 : 0;
  const tokensPerSec = calcTokensPerSec(outTokens, ms);
  const detected = detectSourceScriptAndLang(src);
  const numericParity = computeNumericParity(src, tgt);

  return {
    srcWords,
    tgtWords,
    srcChars,
    tgtChars,
    charExpansionPct,
    fertility,
    tokensPerSec,
    detected,
    numericParity,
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

// ── Deterministic Word-Level LCS Diff ────────────────────────────────────────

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

// ── Dynamic NLI Class-Name Mapping for Stage 2 DeBERTa-v3 ────────────────────

/**
 * Dynamically map DeBERTa-v3 raw NLI logits/probs using `res.classNames` rather than assuming
 * a fixed index order (Xenova/nli-deberta-v3-xsmall uses {0:"contradiction", 1:"entailment", 2:"neutral"}).
 */
export function mapNliDistribution(classNames = [], logits = [], probs = []) {
  const names = Array.isArray(classNames) && classNames.length
    ? classNames
    : ["contradiction", "entailment", "neutral"];
  const mapped = {
    contradiction: { logit: 0, prob: 0 },
    neutral: { logit: 0, prob: 0 },
    entailment: { logit: 0, prob: 0 },
  };
  for (let i = 0; i < names.length; i++) {
    const key = String(names[i] || "").toLowerCase().trim();
    if (key in mapped) {
      mapped[key] = {
        logit: Number.isFinite(logits[i]) ? logits[i] : 0,
        prob: Number.isFinite(probs[i]) ? probs[i] : 0,
      };
    }
  }
  return mapped;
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
    const segs = splitMultilingualSentences(normalized, { maxChars: 240 });
    segs.forEach((s, idx) => {
      items.push({ index: String(idx + 1), metaSummary: `Sentence ${idx + 1}`, sourceText: s });
    });
  }

  if (items.length === 0) throw new Error("No multilingual text lines found to translate.");
  return items;
}

// ── Ragged-Safe RFC 4180 CSV/TSV Parser & OWASP Formula-Safe Exporters ───────

function scoreSourceColumn(header, values) {
  let score = 0;
  const h = String(header || "").trim().toLowerCase();
  if (/^(?:source|source_text|src|text|copy|message|body|feedback|prompt)$/.test(h)) {
    score += 120;
  } else if (/source|src|text|copy|msg|feedback/.test(h)) {
    score += 70;
  }
  if (/^(?:id|ticket_id|key|sku|code|lang|language|priority|url|status|date)$/.test(h)) {
    score -= 60;
  }

  let wordBonus = 0;
  let numericOrCodeCount = 0;
  for (const raw of values) {
    const v = String(raw ?? "").trim();
    if (!v) continue;
    const words = v.split(/\s+/).filter((w) => /[\p{L}]/u.test(w));
    wordBonus += words.length * 6 + (/[\p{L}]{3,}/u.test(v) ? 10 : 0);
    if (/^(?:\d+(?:\.\d+)?|[A-Za-z0-9_.-]{1,12})$/.test(v) && !/\s/.test(v)) {
      numericOrCodeCount += 1;
    }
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
    const s = scoreSourceColumn(h, rows.map((r) => r[h]));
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
      "detected_lang",
      "source_text",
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
          it.detectedLang ?? "",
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
      "detected_lang",
      "source_text",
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
          it.detectedLang ?? "",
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

  const safeHeaders = Array.isArray(headers) && headers.length > 0 ? headers : ["source_text"];
  const outHeaders = [
    ...safeHeaders,
    "detected_lang",
    "en_translation",
    "in_tokens",
    "out_tokens",
    "ms",
  ];
  const lines = [outHeaders.map(escapeCsvCell).join(",")];
  for (const it of list) {
    const vals = safeHeaders.map((h) => it.row?.[h] ?? "");
    vals.push(
      it.detectedLang ?? "",
      it.translation ?? "",
      it.inTokens ?? "",
      it.outTokens ?? "",
      it.ms ?? "",
    );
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
  { creationTool = "web-ai-showcase/opus-mt-mul-en" } = {},
) {
  const list = Array.isArray(items) ? items : [];
  const header = [
    `<?xml version="1.0" encoding="UTF-8"?>`,
    `<tmx version="1.4">`,
    `  <header creationtool="${
      escapeXml(creationTool)
    }" creationtoolversion="1.0" datatype="PlainText" segtype="sentence" adminlang="en" srclang="*all*" o-tmf="OPUS-MT">`,
    `    <note>${escapeXml(`${UPSTREAM_MODEL} (${ONNX_REPO}, ${LICENSE_NAME})`)}</note>`,
    `  </header>`,
    `  <body>`,
  ];
  const body = list.map((it, idx) => {
    const tuid = escapeXml(
      it.row?.key || it.row?.ticket_id || it.row?.id ||
        `${it.fileName ? it.fileName + "#" : ""}${it.index || idx + 1}`,
    );
    const srcLang = escapeXml(
      it.detectedLang && it.detectedLang !== "und" ? it.detectedLang : "mul",
    );
    const src = escapeXml(it.sourceText ?? it.source ?? "");
    const tgt = escapeXml(it.translation ?? "");
    return [
      `    <tu tuid="${tuid}">`,
      `      <tuv xml:lang="${srcLang}"><seg>${src}</seg></tuv>`,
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
    `# OPUS-MT Multilingual→EN Localization Export (${String(mode || "batch").toUpperCase()})`,
    ``,
    `- **Upstream model:** ${UPSTREAM_MODEL} (${ONNX_REPO}, ${LICENSE_NAME})`,
    `- **Runtime:** @huggingface/transformers@3.7.5 (WASM q8)`,
    `- **Items:** ${list.length}`,
    ``,
    `| # | Lang | Context | Source | English Translation | ms |`,
    `| --- | --- | --- | --- | --- | ---: |`,
  ];
  list.forEach((it, idx) => {
    const ctx = it.fileName
      ? `${it.fileName} · ${it.timingLine || it.metaSummary || ""}`
      : (it.timingLine || it.metaSummary || "—");
    lines.push(
      `| ${escapeMarkdownCell(it.index || idx + 1)} | ${
        escapeMarkdownCell(it.detectedLang || "auto")
      } | ${escapeMarkdownCell(ctx)} | ${escapeMarkdownCell(it.sourceText ?? "")} | ${
        escapeMarkdownCell(it.translation ?? "")
      } | ${it.ms != null ? Math.round(it.ms) : "—"} |`,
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
  const sourceBundle = {};
  const enBundle = {};
  items.forEach((it, idx) => {
    const key = it.row?.key || it.row?.ticket_id || it.row?.id || `${mode}_${it.index || idx + 1}`;
    sourceBundle[key] = it.sourceText ?? "";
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
        mul: sourceBundle,
        en: enBundle,
      },
    },
    null,
    2,
  );
}

export function formatTranslationTxt(items = [], { bilingual = true } = {}) {
  const list = Array.isArray(items) ? items : [];
  return list
    .map((it) => {
      const en = String(it.translation ?? "").trim();
      const src = String(it.source ?? it.sourceText ?? "").trim();
      const tag = String(it.detectedLang || "MUL").toUpperCase();
      return bilingual ? `[${tag}] ${src}\n[EN] ${en}` : en;
    })
    .filter(Boolean)
    .join("\n\n") + "\n";
}

export function formatTriageCsv(items = []) {
  const cols = [
    "ticket_id",
    "source_lang",
    "source_text",
    "en_translation",
    "top_queue",
    "top_score",
    "entailment_prob",
    "contradiction_prob",
    "stage1_ms",
    "stage2_ms",
  ];
  const lines = [cols.map(escapeCsvCell).join(",")];
  for (const it of Array.isArray(items) ? items : []) {
    lines.push(
      [
        it.ticketId ?? "",
        it.langCode ?? "",
        it.sourceText ?? "",
        it.translation ?? "",
        it.topLabel ?? "",
        it.topScore != null ? it.topScore.toFixed(4) : "",
        it.entailmentProb != null ? it.entailmentProb.toFixed(4) : "",
        it.contradictionProb != null ? it.contradictionProb.toFixed(4) : "",
        it.stage1Ms ?? "",
        it.stage2Ms ?? "",
      ]
        .map(escapeCsvCell)
        .join(","),
    );
  }
  return lines.join("\r\n") + "\r\n";
}

export function formatTriageJson({
  ticketId,
  langCode,
  sourceText,
  translation,
  labels,
  multiLabel,
  scored,
  nli,
  classNames,
  stage1Stats,
  stage2Stats,
}) {
  return JSON.stringify(
    {
      schemaVersion: 1,
      exportedAt: new Date().toISOString(),
      route: "models/opus-mt-mul-en/multi-model/",
      ticketId,
      langCode,
      stage1Translation: {
        upstreamModel: UPSTREAM_MODEL,
        onnxRepo: ONNX_REPO,
        license: LICENSE_NAME,
        runtime: "@huggingface/transformers@3.7.5 (WASM q8)",
        ...stage1Stats,
      },
      stage2ZeroShot: {
        upstreamModel: DEBERTA_UPSTREAM_MODEL,
        onnxRepo: DEBERTA_ONNX_REPO,
        license: DEBERTA_LICENSE,
        runtime: "@huggingface/transformers@3.7.5 (WASM q8)",
        labels,
        multiLabel: Boolean(multiLabel),
        classNames,
        ...stage2Stats,
      },
      sourceText,
      translation,
      scored,
      nli,
    },
    null,
    2,
  );
}
