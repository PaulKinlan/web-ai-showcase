// Pure, Node-testable domain core for OPUS-MT Romance→English (Many→One)
// (Helsinki-NLP/opus-mt-ROMANCE-en → Xenova/opus-mt-ROMANCE-en).
// Zero DOM or browser globals: runs identically in the Web Worker, browser pages, and Node tests.

export const SLUG = "opus-mt-romance-en";
export const UPSTREAM_MODEL = "Helsinki-NLP/opus-mt-ROMANCE-en";
export const ONNX_REPO = "Xenova/opus-mt-ROMANCE-en";
export const TASK = "translation";
export const DTYPE = "q8";
export const DEVICE = "wasm";
export const RUNTIME = "transformers.js";
export const LICENSE_NAME = "Apache-2.0";
export const LICENSE_URL = "https://www.apache.org/licenses/LICENSE-2.0";

// Verified live via https://huggingface.co/api/models/Xenova/opus-mt-ROMANCE-en?blobs=true
export const ENCODER_BYTES = 52_899_741; // onnx/encoder_model_quantized.onnx
export const DECODER_BYTES = 60_212_803; // onnx/decoder_model_merged_quantized.onnx
export const MODEL_TOTAL_BYTES = ENCODER_BYTES + DECODER_BYTES; // 113,112,544 B (113.11 MB q8 ONNX)
export const MODEL_SIZE_MB = 113.11;
export const TOKENIZER_BYTES = 6_120_151; // tokenizer.json
export const VOCAB_BYTES = 1_590_308; // vocab.json
export const CONFIG_BYTES = 1_361 + 503 + 293 + 74; // config + tokenizer_config + generation_config + special_tokens_map
export const FIRST_VISIT_BYTES = MODEL_TOTAL_BYTES + TOKENIZER_BYTES + 1_361 + 503 + 293; // 119,234,852 B
export const FIRST_VISIT_MB = 119.23;

// Verified live via https://huggingface.co/Xenova/opus-mt-ROMANCE-en/resolve/main/config.json
export const MODEL_VOCAB_SIZE = 65_001;
export const MODEL_MAX_LENGTH = 512;
export const ENCODER_LAYERS = 6;
export const DECODER_LAYERS = 6;
export const D_MODEL = 512;
export const ATTENTION_HEADS = 8;
export const FFN_DIM = 2048;
export const PAD_TOKEN_ID = 65_000;
export const DECODER_START_TOKEN_ID = 65_000;
export const EOS_TOKEN_ID = 0;
export const DEFAULT_CONFIG_BEAMS = 4;

// Upstream Helsinki-NLP/opus-mt-ROMANCE-en evaluation benchmarks (README.md)
export const BENCHMARKS = {
  tatoebaFrEnBleu: 62.2,
  tatoebaFrEnChrf: 0.75,
};

// All 48 source_lang codes declared in Xenova/opus-mt-ROMANCE-en tokenizer_config.json
export const SOURCE_LANGUAGE_VARIANTS = [
  "fr",
  "fr_BE",
  "fr_CA",
  "fr_FR",
  "wa",
  "frp",
  "oc",
  "ca",
  "rm",
  "lld",
  "fur",
  "lij",
  "lmo",
  "es",
  "es_AR",
  "es_CL",
  "es_CO",
  "es_CR",
  "es_DO",
  "es_EC",
  "es_ES",
  "es_GT",
  "es_HN",
  "es_MX",
  "es_NI",
  "es_PA",
  "es_PE",
  "es_PR",
  "es_SV",
  "es_UY",
  "es_VE",
  "pt",
  "pt_br",
  "pt_BR",
  "pt_PT",
  "gl",
  "lad",
  "an",
  "mwl",
  "it",
  "it_IT",
  "co",
  "nap",
  "scn",
  "vec",
  "sc",
  "ro",
  "la",
];

// Primary Romance languages showcased in the UI & round-trip Stage 2 (>>lang<< tags in opus-mt-en-ROMANCE)
export const ROMANCE_LANGUAGES = [
  { code: "fr", name: "French", nativeName: "Français", bcp47: "fr", stage2Tag: ">>fr<<" },
  { code: "es", name: "Spanish", nativeName: "Español", bcp47: "es", stage2Tag: ">>es<<" },
  { code: "it", name: "Italian", nativeName: "Italiano", bcp47: "it", stage2Tag: ">>it<<" },
  { code: "pt", name: "Portuguese", nativeName: "Português", bcp47: "pt", stage2Tag: ">>pt<<" },
  { code: "ro", name: "Romanian", nativeName: "Română", bcp47: "ro", stage2Tag: ">>ro<<" },
  { code: "ca", name: "Catalan", nativeName: "Català", bcp47: "ca", stage2Tag: ">>ca<<" },
  { code: "gl", name: "Galician", nativeName: "Galego", bcp47: "gl", stage2Tag: ">>gl<<" },
];

const ROMANCE_LANG_MAP = new Map(ROMANCE_LANGUAGES.map((l) => [l.code, l]));

export function getRomanceLanguageMeta(code) {
  const key = String(code ?? "").trim().toLowerCase();
  return ROMANCE_LANG_MAP.get(key) || {
    code: key || "und",
    name: key ? key.toUpperCase() : "Auto-detected",
    nativeName: key || "Undetermined",
    bcp47: key || "und",
    stage2Tag: ">>fr<<",
  };
}

// Stage 2: OPUS-MT EN→Romance Round-Trip Verifier (reuses ../opus-mt-en-romance/worker.js)
export const STAGE2_UPSTREAM_MODEL = "Helsinki-NLP/opus-mt-en-ROMANCE";
export const STAGE2_ONNX_REPO = "Xenova/opus-mt-en-ROMANCE";
export const STAGE2_DTYPE = "q8";
export const STAGE2_ENCODER_BYTES = 52_899_742;
export const STAGE2_DECODER_BYTES = 60_212_804;
export const STAGE2_TOTAL_BYTES = STAGE2_ENCODER_BYTES + STAGE2_DECODER_BYTES; // 113,112,546 B
export const STAGE2_SIZE_MB = 113.1;
export const STAGE2_LICENSE = "Apache-2.0";
export const COMBINED_MULTI_MB = 226.21;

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
    step: "1. Zero-Tag Many→One Input",
    detail:
      "Unlike opus-mt-en-ROMANCE (47 >>lang<< tags), vocab.json here has 0 >>lang<< tokens: any of 48 Romance languages/varieties feeds directly into the encoder.",
  },
  {
    step: "2. Shared 65,001-Piece SentencePiece",
    detail:
      "Unified Romance + English subword vocabulary preserves French œ/ç, Spanish ñ/¿/¡, Portuguese ã/õ, Romanian ș/ț/ă/î, Catalan l·l, and Galician accents.",
  },
  {
    step: "3. 6-Layer Encoder & Decoder",
    detail:
      "encoder_model_quantized.onnx (52.90 MB) + decoder_model_merged_quantized.onnx (60.21 MB) = 113.11 MB q8 ONNX with Swish FFN=2048 and KV cache.",
  },
  {
    step: "4. Cross-Romance English Normalization",
    detail:
      "Recovers omitted pro-drop subjects across ES/IT/PT/RO/CA/GL, resolves Romance false friends in context, and handles beam 1–4 + length_penalty.",
  },
];

// ── Multi-Romance Script / Diacritic & Function-Word Language Guesser ────────

const LANG_SIGNATURES = {
  fr: {
    uniqueChars: /[œŒêÊëËïÏûÛùÙ]/g,
    sharedChars: /[àÀâÂçÇéÉèÈîÎôÔ]/g,
    words: new Set([
      "le",
      "la",
      "les",
      "des",
      "une",
      "un",
      "dans",
      "pour",
      "avec",
      "sans",
      "sur",
      "sous",
      "qui",
      "que",
      "est",
      "sont",
      "nous",
      "vous",
      "ils",
      "elles",
      "mais",
      "donc",
      "très",
      "plus",
      "aussi",
      "cette",
      "cet",
      "ces",
      "votre",
      "notre",
      "directement",
      "navigateur",
      "désormais",
      "données",
      "toujours",
      "aujourd'hui",
      "bonjour",
      "merci",
      "être",
      "avoir",
    ]),
    patterns: [
      /\b(?:l'|d'|qu'|c'|n'|j'|s'|jusqu'à|aujourd'hui)\p{L}*/giu,
      /\b\p{L}+tion\b/giu,
      /\b\p{L}+ment\b/giu,
    ],
  },
  es: {
    uniqueChars: /[ñÑ¿¡]/g,
    sharedChars: /[áÁéÉíÍóÓúÚüÜ]/g,
    words: new Set([
      "el",
      "la",
      "los",
      "las",
      "un",
      "una",
      "unos",
      "unas",
      "en",
      "con",
      "sin",
      "para",
      "por",
      "sobre",
      "entre",
      "pero",
      "porque",
      "aunque",
      "está",
      "están",
      "estoy",
      "somos",
      "tengo",
      "tiene",
      "muy",
      "más",
      "también",
      "ahora",
      "aquí",
      "donde",
      "dónde",
      "cuando",
      "actualmente",
      "empresa",
      "navegador",
      "datos",
      "gracias",
      "hola",
      "buenos",
      "días",
      "hermanos",
      "hermana",
      "embarazada",
      "usted",
      "ustedes",
      "nuestro",
      "nuestra",
    ]),
    patterns: [/\b\p{L}+ción\b/giu, /\b\p{L}+mente\b/giu, /\bdel\b/giu],
  },
  it: {
    uniqueChars: /[ìÌ]/g,
    sharedChars: /[àÀèÈéÉòÒùÙ]/g,
    words: new Set([
      "il",
      "lo",
      "la",
      "gli",
      "le",
      "un",
      "una",
      "uno",
      "che",
      "chi",
      "per",
      "con",
      "senza",
      "nel",
      "nella",
      "nello",
      "sul",
      "sulla",
      "dal",
      "dalla",
      "del",
      "della",
      "degli",
      "delle",
      "sono",
      "siamo",
      "è",
      "hanno",
      "molto",
      "più",
      "anche",
      "questo",
      "questa",
      "questi",
      "queste",
      "stazione",
      "centrale",
      "minuti",
      "piedi",
      "museo",
      "belle",
      "arti",
      "grazie",
      "buongiorno",
      "browser",
      "sempre",
      "perché",
    ]),
    patterns: [
      /\b(?:dell'|nell'|sull'|all'|l'|un')\p{L}+/giu,
      /\b\p{L}+zione\b/giu,
      /\b\p{L}+(?:tt|zz|ss|ll|pp|cc)[\p{L}]*/giu,
    ],
  },
  pt: {
    uniqueChars: /[ãÃõÕ]/g,
    sharedChars: /[áÁâÂàÀçÇéÉêÊíÍóÓôÔúÚ]/g,
    words: new Set([
      "o",
      "os",
      "a",
      "as",
      "um",
      "uma",
      "uns",
      "umas",
      "no",
      "na",
      "nos",
      "nas",
      "do",
      "da",
      "dos",
      "das",
      "ao",
      "aos",
      "à",
      "às",
      "pelo",
      "pela",
      "para",
      "com",
      "sem",
      "em",
      "por",
      "não",
      "sim",
      "muito",
      "mais",
      "também",
      "já",
      "ainda",
      "seu",
      "sua",
      "seus",
      "suas",
      "nosso",
      "nossa",
      "navegador",
      "dados",
      "privacidade",
      "inteligência",
      "obrigado",
      "obrigada",
      "olá",
      "você",
      "vocês",
      "está",
      "estão",
    ]),
    patterns: [/\b\p{L}+ções?\b/giu, /\b\p{L}+lh\p{L}+/giu, /\b\p{L}+nh\p{L}+/giu],
  },
  ro: {
    uniqueChars: /[ăĂâÂîÎșȘțȚşŞţŢ]/g,
    sharedChars: [],
    words: new Set([
      "și",
      "si",
      "în",
      "din",
      "prin",
      "pentru",
      "fără",
      "către",
      "cu",
      "pe",
      "la",
      "sau",
      "dar",
      "însă",
      "este",
      "sunt",
      "rulează",
      "direct",
      "niciun",
      "dumneavoastră",
      "noastră",
      "nostru",
      "acest",
      "această",
      "aceste",
      "foarte",
      "mult",
      "mai",
      "bună",
      "ziua",
      "mulțumesc",
      "date",
      "datele",
      "local",
      "browserul",
      "inteligența",
    ]),
    patterns: [
      /\b\p{L}+(?:ului|ilor|elor|ății|ățile)\b/giu,
      /\b(?:într-o|într-un|dintr-o|să)\b/giu,
    ],
  },
  ca: {
    uniqueChars: /l·l/gi,
    sharedChars: /[àÀèÈéÉíÍïÏòÒóÓúÚüÜçÇ]/g,
    words: new Set([
      "el",
      "la",
      "els",
      "les",
      "un",
      "una",
      "amb",
      "sense",
      "per",
      "dels",
      "del",
      "pel",
      "pels",
      "als",
      "al",
      "que",
      "qui",
      "ahir",
      "avui",
      "demà",
      "molt",
      "més",
      "també",
      "govern",
      "llei",
      "boscos",
      "antics",
      "aprovar",
      "protegir",
      "aquest",
      "aquesta",
      "aquests",
      "aquestes",
      "gràcies",
      "hola",
      "bon",
      "dia",
      "nostre",
      "vostre",
      "navegador",
      "dades",
      "perquè",
      "llengua",
    ]),
    patterns: [
      /\b\p{L}+ny\p{L}*/giu,
      /\b\p{L}+tx\p{L}*/giu,
      /\bl·l\b|\p{L}+l·l\p{L}+/giu,
      /\b(?:d'|l'|s'|n')\p{L}+/giu,
    ],
  },
  gl: {
    uniqueChars: /[ñÑ]/g,
    sharedChars: /[áÁéÉíÍóÓúÚüÜ]/g,
    words: new Set([
      "o",
      "os",
      "a",
      "as",
      "un",
      "unha",
      "uns",
      "unhas",
      "no",
      "na",
      "nos",
      "nas",
      "do",
      "da",
      "dos",
      "das",
      "ao",
      "á",
      "ás",
      "polo",
      "pola",
      "polos",
      "polas",
      "con",
      "sen",
      "para",
      "por",
      "en",
      "agás",
      "todos",
      "todas",
      "días",
      "mañá",
      "hoxe",
      "onte",
      "moito",
      "máis",
      "tamén",
      "museo",
      "abre",
      "dez",
      "luns",
      "galego",
      "grazas",
      "ola",
      "bos",
      "non",
      "é",
      "son",
      "meu",
      "miña",
    ]),
    patterns: [/\b\p{L}+iñ[oa]s?\b/giu, /\b\p{L}+ción\b/giu, /\bunh[ao]s?\b/giu],
  },
};

export function hasStrayControlTag(text) {
  return /^(?:>>[A-Za-z0-9_+-]+<<\s*)+/.test(String(text ?? "").trim());
}

export function stripStrayControlTags(text) {
  return String(text ?? "").trim().replace(/^(?:>>[A-Za-z0-9_+-]+<<\s*)+/, "");
}

/**
 * Heuristic Romance script, diacritic, and function-word language guesser across
 * FR, ES, IT, PT, RO, CA, GL. Returns best code, confidence, and mixed-language flag.
 */
export function detectRomanceLanguage(text) {
  const raw = stripStrayControlTags(text);
  if (!raw) {
    return {
      code: "und",
      name: "Undetermined",
      bcp47: "und",
      confidence: 0,
      isMixed: false,
      candidates: [],
      diacriticHits: [],
    };
  }

  const tokens = raw.toLowerCase().match(/[\p{L}'’·-]+/gu) || [];
  const scores = {};
  const evidence = {};

  for (const [code, sig] of Object.entries(LANG_SIGNATURES)) {
    let score = 0;
    const reasons = [];

    const uniqMatches = raw.match(sig.uniqueChars) || [];
    if (uniqMatches.length > 0) {
      const bonus = code === "gl" ? uniqMatches.length * 4 : uniqMatches.length * 8;
      score += bonus;
      reasons.push(`${uniqMatches.length} script char`);
    }

    const sharedMatches = sig.sharedChars ? (raw.match(sig.sharedChars) || []) : [];
    if (sharedMatches.length > 0) {
      score += Math.min(6, sharedMatches.length * 1.2);
    }

    let wordHits = 0;
    for (const tok of tokens) {
      const clean = tok.replace(/^['’]+|['’]+$/g, "");
      if (sig.words.has(clean)) wordHits += 1;
    }
    if (wordHits > 0) {
      score += wordHits * 4.5;
      reasons.push(`${wordHits} lexical`);
    }

    let patHits = 0;
    for (const re of sig.patterns) {
      re.lastIndex = 0;
      const m = raw.match(re) || [];
      patHits += m.length;
    }
    if (patHits > 0) {
      score += Math.min(12, patHits * 2.5);
    }

    scores[code] = Math.round(score * 10) / 10;
    evidence[code] = reasons;
  }

  // Disambiguate Spanish vs Galician when ñ appears without Galician-only tokens (unha, agás, mañá, polo)
  if ((scores.gl || 0) > 0 && (scores.es || 0) > 0) {
    const hasUniqueGl = /\b(?:unha|unhas|agás|mañá|hoxe|onte|polo|pola|grazas|luns|galego|ás)\b/iu
      .test(raw);
    if (hasUniqueGl) scores.gl += 10;
    else scores.es += 4;
  }
  // Disambiguate Catalan vs French/Spanish when Catalan-only tokens appear
  if (
    /\b(?:els|les|amb|ahir|avui|boscos|llei|aprovar|protegir|molt|gràcies|perquè)\b|l·l/iu.test(raw)
  ) {
    scores.ca += 8;
  }

  const ranked = Object.entries(scores)
    .map(([code, score]) => ({
      code,
      ...getRomanceLanguageMeta(code),
      score,
      reasons: evidence[code],
    }))
    .filter((c) => c.score > 0)
    .sort((a, b) => b.score - a.score);

  if (ranked.length === 0) {
    return {
      code: "und",
      name: "Undetermined Romance",
      bcp47: "und",
      confidence: 0,
      isMixed: false,
      candidates: [],
      diacriticHits: raw.match(/[^\x00-\x7F]/g) || [],
    };
  }

  const totalScore = ranked.reduce((acc, r) => acc + r.score, 0) || 1;
  const top = ranked[0];
  const second = ranked[1];
  const confidence = Math.min(0.99, Math.round((top.score / totalScore) * 100) / 100);
  const isMixed = Boolean(
    second &&
      second.score >= 8 &&
      top.score > 0 &&
      second.score / top.score >= 0.45 &&
      tokens.length >= 6,
  );

  return {
    code: top.code,
    name: top.name,
    nativeName: top.nativeName,
    bcp47: top.bcp47,
    confidence,
    isMixed,
    candidates: ranked.slice(0, 4),
    diacriticHits: [...new Set(raw.match(/[^\x00-\x7F]/g) || [])],
  };
}

// ── Curated 5-Route Presets (7 Romance Languages: FR, ES, IT, PT, RO, CA, GL) ─

export const OVERVIEW_PRESETS = [
  {
    id: "fr-browser",
    langCode: "fr",
    label: "French · Browser AI",
    register: "French · diacritics é/à/œ & direct browser inference",
    text:
      "L'intelligence artificielle fonctionne désormais directement dans votre navigateur sans envoyer de données à un serveur externe.",
  },
  {
    id: "es-workplace",
    langCode: "es",
    label: "Spanish · Workplace",
    register: "Spanish · false friends actualmente & sensible in context",
    text:
      "Actualmente trabajo en una empresa de software en Madrid y tengo la piel muy sensible al sol.",
  },
  {
    id: "it-travel",
    langCode: "it",
    label: "Italian · City Guide",
    register: "Italian · pro-drop & prepositional contractions (dal/alle)",
    text:
      "La stazione centrale è a dieci minuti a piedi dal museo delle belle arti. Passiamo prima dal bar?",
  },
  {
    id: "pt-privacy",
    langCode: "pt",
    label: "Portuguese · Privacy",
    register: "Portuguese · nasal vowels ã/õ & enclitic executa-se",
    text:
      "A inteligência artificial executa-se localmente no seu navegador com total privacidade e sem custos de API.",
  },
  {
    id: "ro-local",
    langCode: "ro",
    label: "Romanian · Local-First",
    register: "Romanian · Eastern Romance ș/ț/ă/î & definite suffixes",
    text:
      "Inteligența artificială rulează direct în browserul dumneavoastră fără niciun server extern.",
  },
  {
    id: "ca-policy",
    langCode: "ca",
    label: "Catalan · Policy",
    register: "Catalan · periphrastic preterite (va aprovar) & geminate l·l",
    text:
      "El govern va aprovar ahir una llei ambiental per protegir els boscos antics i reduir les emissions.",
  },
  {
    id: "gl-museum",
    langCode: "gl",
    label: "Galician · Museum",
    register: "Galician · ás/mañá/agás/luns & Iberian-Romance bridge",
    text:
      "O museo abre ás dez da mañá todos os días agás os luns e ofrece entrada gratuíta aos estudantes.",
  },
];

export const BASICS_PRESETS = [
  {
    id: "es-clause",
    langCode: "es",
    title: "Spanish · Subordinate & Past",
    sub: "Aunque… logramos firmar (pro-drop)",
    text:
      "Aunque la reunión se retrasó tres horas por la lluvia intensa, logramos firmar el contrato definitivo antes de la medianoche.",
  },
  {
    id: "fr-conditional",
    langCode: "fr",
    title: "French · Idiomatic Nuance",
    sub: "Faute de temps… nous avons reporté",
    text:
      "Faute de temps, nous avons dû reporter la mise en production à mardi matin afin de vérifier chaque module.",
  },
  {
    id: "it-prodrop",
    langCode: "it",
    title: "Italian · Pro-Drop & Clitics",
    sub: "Ce l'abbiamo fatta…",
    text:
      "Nonostante il traffico del venerdì sera, siamo arrivati in stazione in anticipo e abbiamo preso il treno delle otto.",
  },
  {
    id: "ro-morphology",
    langCode: "ro",
    title: "Romanian · Enclitic Articles",
    sub: "Raportul final…",
    text:
      "Raportul final a fost publicat aseară pe portalul instituției și conține toate datele verificate.",
  },
];

export const PREFIX_ABLATION_PROBES = [
  {
    id: "fr-hello",
    langCode: "fr",
    label: "French · Stray >>fr<< vs Raw",
    raw: "Bonjour tout le monde, comment allez-vous aujourd'hui ?",
    prefixed: ">>fr<< Bonjour tout le monde, comment allez-vous aujourd'hui ?",
    note:
      "vocab.json has 0 >>lang<< tokens, so prepending >>fr<< leaks literal punctuation/subwords into the encoder.",
  },
  {
    id: "es-schedule",
    langCode: "es",
    label: "Spanish · Stray >>es<< vs Raw",
    raw: "La reunión empezará a las diez en punto y durará cuarenta minutos.",
    prefixed: ">>es<< La reunión empezará a las diez en punto y durará cuarenta minutos.",
    note: "Raw Romance feeds straight into MarianMT; adding >>es<< adds unnecessary subword noise.",
  },
  {
    id: "pt-privacy",
    langCode: "pt",
    label: "Portuguese · Stray >>pt<< vs Raw",
    raw: "Todos os arquivos permanecem salvos localmente no seu dispositivo.",
    prefixed: ">>pt<< Todos os arquivos permanecem salvos localmente no seu dispositivo.",
    note:
      "Demonstrates why opus-mt-ROMANCE-en (Many→One) never uses opus-mt-en-ROMANCE target tags.",
  },
];

export const PRACTICAL_SRT_PRESET = `1
00:00:01,000 --> 00:00:04,200
Bonjour à tous. Bienvenue à la conférence sur l'IA locale.

2
00:00:04,600 --> 00:00:08,100
Hoy veremos cómo ejecutar modelos directamente en el navegador.

3
00:00:08,500 --> 00:00:12,000
Tutti i dati restano sul dispositivo dell'utente, senza cloud.

4
00:00:12,400 --> 00:00:16,200
A instalação leva menos de um minuto com cache persistente.

5
00:00:16,600 --> 00:00:20,100
Mulțumim tuturor celor care au testat această versiune.
`;

export const PRACTICAL_CSV_PRESET = `ticket_id,lang,romance_text,priority
RM-101,fr,"Le paiement a été débité deux fois sur ma carte ce matin, merci de me rembourser.",high
RM-102,es,"La aplicación se cierra cuando abro un archivo con acentos o la letra ñ.",high
RM-103,it,"Non ho ancora ricevuto il pacco ordinato venerdì scorso a Milano.",medium
RM-104,pt,"Gostaria de exportar todos os meus dados pessoais antes de encerrar a conta.",medium
RM-105,ro,"Noua versiune funcționează foarte rapid și fără conexiune la internet.",low
RM-106,ca,"El botó de desament queda tallat a la pantalla del mòbil.",medium
`;

export const PRACTICAL_TXT_PRESET =
  `Le nouveau système de transport urbain entre en service lundi avec 24 bus électriques et 12 stations accessibles.

El Ayuntamiento ha confirmado que los abonos mensuales bajarán un 15 % para estudiantes y personas mayores a partir del 1 de mayo.

In caso di maltempo, tutti gli aggiornamenti verranno pubblicati alle 07:30 sul portale ufficiale della città.`;

export const PRACTICAL_GLOSSARY_PRESET = `navigateur => browser
navegador => browser
server => server
servidor => server
dispositivo => device
dispositif => device
rembourser => refund
datos personales => personal data
`;

export const WILD_STRESS_PROBES = [
  {
    id: "false-friends-es",
    title: "Spanish False Friends",
    category: "false-friends",
    metricLabel: "Trap avoidance",
    langCode: "es",
    input:
      "Mi hermana está embarazada de cinco meses, trabaja actualmente en una librería y tiene la piel muy sensible.",
    traps: [
      {
        term: "embarazada",
        trap: "embarrassed",
        meaning: "pregnant",
        trapRe: "\\bembarrass",
        correctRe: "pregnan",
      },
      {
        term: "actualmente",
        trap: "actually",
        meaning: "currently / nowadays",
        trapRe: "\\bactually\\b",
        correctRe: "current|now|present|today",
      },
      {
        term: "librería",
        trap: "library",
        meaning: "bookshop / bookstore",
        trapRe: "\\blibrar",
        correctRe: "book ?(?:shop|store)",
      },
      {
        term: "sensible",
        trap: "sensible",
        meaning: "sensitive",
        trapRe: "\\bsensible\\b",
        correctRe: "sensitiv",
      },
    ],
    note:
      "Tests whether context disambiguates 4 classic Spanish false friends (embarazada, actualmente, librería, sensible) in a single sentence.",
  },
  {
    id: "false-friends-fr-it",
    title: "FR / IT False Friends",
    category: "false-friends",
    metricLabel: "Trap avoidance",
    langCode: "fr",
    input:
      "Il est très sensible aux critiques, attend la sortie du film et a acheté du pain sans conservateurs.",
    traps: [
      {
        term: "sensible",
        trap: "sensible",
        meaning: "sensitive",
        trapRe: "\\bsensible\\b",
        correctRe: "sensitiv",
      },
      {
        term: "attend",
        trap: "attends",
        meaning: "waits for",
        trapRe: "\\battends?\\b",
        correctRe: "wait",
      },
      {
        term: "conservateurs",
        trap: "conservatives",
        meaning: "preservatives",
        trapRe: "conservativ",
        correctRe: "preservativ",
      },
    ],
    note:
      "French false friends: sensible ≠ sensible, attendre ≠ attend, conservateurs ≠ conservatives (food preservatives).",
  },
  {
    id: "mixed-code-switch",
    title: "5-Language Code-Switch",
    category: "code-switching",
    metricLabel: "Cross-Romance",
    langCode: "mixed",
    input:
      "Bonjour, estoy buscando una librería cerca de la stazione centrale, obrigado pela ajuda și o zi bună!",
    traps: [],
    note:
      "One sentence weaving French + Spanish + Italian + Portuguese + Romanian without any language markers.",
  },
  {
    id: "ca-ro-low-resource",
    title: "Catalan & Romanian Drift",
    category: "low-resource",
    metricLabel: "CA + RO parity",
    langCode: "ro",
    input:
      "Totul funcționează fără conexiune; a més, la memòria cau conserva totes les dades al dispositiu.",
    traps: [],
    note:
      "Tests Eastern Romance (Romanian) paired with Catalan ('memòria cau' = cache) inside one Many→One forward pass.",
  },
  {
    id: "ui-numeric-parity",
    title: "UI & Numeric Parity",
    category: "numeric-parity",
    metricLabel: "100% digit parity",
    langCode: "pt",
    input:
      "Em 2026-11-29, a latência caiu 37.5% (de 420 ms para 262.5 ms) no modelo q8 de 113.11 MB.",
    traps: [],
    note:
      "Verifies ISO dates, decimals (37.5%, 262.5, 113.11), and technical abbreviations survive Romance→EN untouched.",
  },
  {
    id: "romance-idioms",
    title: "Romance Idioms",
    category: "idioms",
    metricLabel: "Figurative sense",
    langCode: "es",
    input: "No hay que buscarle tres pies al gato; mieux vaut prévenir que guérir.",
    traps: [],
    note:
      "Pairs Spanish 'buscarle tres pies al gato' (overcomplicate) with French 'mieux vaut prévenir que guérir' (better safe than sorry).",
  },
];

export const MULTI_MODEL_PRESETS = [
  {
    id: "fr-local-ai",
    langCode: "fr",
    label: "French · Local AI",
    note: "Technical prose usually survives FR → EN → FR with high chrF and 100% numeric parity.",
    text:
      "L'intelligence artificielle fonctionne directement dans votre navigateur avec 113.11 MB de poids quantifiés.",
  },
  {
    id: "es-support",
    langCode: "es",
    label: "Spanish · Support",
    note:
      "Tests pro-drop recovery (ES → EN restores 'we/you') and round-trip parity back to >>es<<.",
    text:
      "Confirmamos la cancelación de su suscripción anual de 49 euros y el reembolso llegará en 5 días.",
  },
  {
    id: "it-transit",
    langCode: "it",
    label: "Italian · Transit",
    note:
      "Tests Italian → English → >>it<< round-trip stability on times, numbers, and directions.",
    text: "Il treno parte dal binario 4 alle 18:30 e arriva a Firenze in quarantacinque minuti.",
  },
  {
    id: "pt-privacy",
    langCode: "pt",
    label: "Portuguese · Privacy",
    note: "Tests Portuguese nasalization and reflexive verbs through EN back to >>pt<<.",
    text:
      "Todos os documentos permanecem no seu dispositivo e nunca são enviados para servidores externos.",
  },
  {
    id: "ro-portal",
    langCode: "ro",
    label: "Romanian · Portal",
    note: "Tests lower-resource Romanian diacritics (ș, ț, ă, î) through EN back to >>ro<<.",
    text:
      "Puteți descărca raportul complet în format CSV sau puteți șterge memoria locală oricând.",
  },
];

// ── Romance Sentence Splitter ────────────────────────────────────────────────

const ROMANCE_ABBREVIATIONS = new Set([
  "sr",
  "sra",
  "srta",
  "sres",
  "dr",
  "dra",
  "lic",
  "ing",
  "prof",
  "d",
  "dña",
  "ud",
  "uds",
  "vd",
  "vds",
  "ej",
  "etc",
  "pág",
  "págs",
  "núm",
  "n.º",
  "m",
  "mme",
  "mlle",
  "mmes",
  "st",
  "ste",
  "av",
  "bd",
  "ex",
  "env",
  "chap",
  "dott",
  "sig",
  "sig.ra",
  "ing",
  "arch",
  "geom",
  "pag",
  "tel",
  "art",
  "vol",
  "fig",
  "approx",
  "s.a",
  "s.l",
  "s.r.l",
  "ee.uu",
  "p.ej",
  "c.à.d",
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
 * Split Romance prose (FR/ES/IT/PT/RO/CA/GL) into MarianMT-safe sentences while preserving
 * Spanish ¿…? / ¡…! pairs, Romance abbreviations (Sr., Mme., Dott., p. ej.), and decimals.
 */
export function splitRomanceSentences(text, { maxChars = 260 } = {}) {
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
      if (ch !== "." && ch !== "!" && ch !== "?" && ch !== "…") continue;

      if (ch === "?") openQ = Math.max(0, openQ - 1);
      if (ch === "!") openEx = Math.max(0, openEx - 1);

      let punctEnd = i + 1;
      while (punctEnd < para.length && /[.!?…]/.test(para[punctEnd])) {
        if (para[punctEnd] === "?") openQ = Math.max(0, openQ - 1);
        if (para[punctEnd] === "!") openEx = Math.max(0, openEx - 1);
        punctEnd += 1;
      }
      let end = punctEnd;
      while (end < para.length && /["'»”’)\]]/.test(para[end])) end += 1;

      if (end < para.length && !/\s/.test(para[end])) {
        i = end - 1;
        continue;
      }
      if (openQ > 0 || openEx > 0) {
        i = end - 1;
        continue;
      }

      const after = para.slice(end).trimStart();
      if (after && !/^[\p{Lu}\p{N}¿¡«"“'(—–-]/u.test(after)) {
        i = end - 1;
        continue;
      }

      if (ch === "." && punctEnd === i + 1) {
        const before = para.slice(start, i);
        const lastWord = (before.match(/([\p{L}\p{N}.ºª\-]+)$/u) || [])[1] || "";
        const lowerWord = lastWord.toLowerCase();
        if (ROMANCE_ABBREVIATIONS.has(lowerWord) || /^\p{Lu}$/u.test(lastWord)) {
          continue;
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

  for (let i = 0; i < list.length; i++) {
    const piece = String(list[i] ?? "");
    const id = Number(idList[i] ?? 0);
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

  const rawWords = String(rawInput ?? "").trim().split(/\s+/).filter(Boolean).length;
  const fertility = rawWords > 0 ? Math.round((contentPieces / rawWords) * 100) / 100 : 0;
  return {
    pieces,
    wordCount,
    subwordCount,
    contentPieces,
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
  const detected = detectRomanceLanguage(src);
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

// ── False-Friend Trap Evaluator ──────────────────────────────────────────────

export function evaluateFalseFriends(translation, traps = []) {
  const out = String(translation ?? "");
  const list = Array.isArray(traps) ? traps : [];
  if (list.length === 0) {
    return { checked: 0, passed: 0, trapped: 0, results: [], status: "not-applicable" };
  }
  const results = list.map((t) => {
    const trapHit = new RegExp(t.trapRe, "i").test(out);
    const meaningHit = new RegExp(t.correctRe, "i").test(out);
    let verdict = "unclear";
    if (!trapHit && meaningHit) verdict = "clean";
    else if (trapHit) verdict = "trapped";
    return { ...t, trapHit, meaningHit, verdict };
  });
  const passed = results.filter((r) => r.verdict === "clean").length;
  const trapped = results.filter((r) => r.verdict === "trapped").length;
  const status = trapped > 0 ? "trapped" : passed === results.length ? "clean" : "partial";
  return { checked: results.length, passed, trapped, results, status };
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

// ── Deterministic Word-Level LCS Diff, Numeric Parity & BLEU / chrF ──────────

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

/**
 * Compute smoothed sentence-level BLEU-4 (0-100), chrF (0-100), word overlap %,
 * EN compression %, and numeric parity for Romance → EN → Romance round-trip verification.
 */
export function computeRoundTripMetrics(originalRomance, englishMid, backRomance) {
  const refWords = normalizeWordsForDrift(originalRomance);
  const hypWords = normalizeWordsForDrift(backRomance);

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

  const refChars = [...String(originalRomance ?? "").trim().replace(/\s+/g, " ")];
  const hypChars = [...String(backRomance ?? "").trim().replace(/\s+/g, " ")];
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

  const romLen = [...String(originalRomance ?? "").trim()].length;
  const enLen = [...String(englishMid ?? "").trim()].length;
  const enDeltaPct = romLen > 0 ? Math.round(((enLen - romLen) / romLen) * 1000) / 10 : 0;

  const numericParity = computeNumericParity(originalRomance, backRomance);
  const driftDiff = computeWordDiff(originalRomance, backRomance);
  const verdict = chrfPct >= 65 || wordOverlapPct >= 65
    ? "faithful"
    : chrfPct >= 40 || wordOverlapPct >= 40
    ? "moderate"
    : "drifted";

  return {
    wordOverlapPct,
    bleuPct,
    chrfPct,
    enDeltaPct,
    numericParity,
    identical: driftDiff.identical,
    driftDiff,
    verdict,
  };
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
    const segs = splitRomanceSentences(normalized, { maxChars: 240 });
    segs.forEach((s, idx) => {
      items.push({ index: String(idx + 1), metaSummary: `Sentence ${idx + 1}`, sourceText: s });
    });
  }

  if (items.length === 0) throw new Error("No Romance text lines found to translate.");
  return items;
}

// ── Ragged-Safe RFC 4180 CSV/TSV Parser & OWASP Formula-Safe Exporters ───────

function scoreRomanceColumn(header, values) {
  let score = 0;
  const h = String(header || "").trim().toLowerCase();
  if (
    /^(?:romance|romance_text|source|src|text|copy|message|body|fr|es|it|pt|ro|ca|gl|french|spanish|italian|portuguese|romanian)$/
      .test(h)
  ) {
    score += 120;
  } else if (
    /romance|source|src|text|copy|msg|french|spanish|italian|portuguese|romanian/.test(h)
  ) {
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
    const s = scoreRomanceColumn(h, rows.map((r) => r[h]));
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
      "romance_source",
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
      "romance_source",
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

  const safeHeaders = Array.isArray(headers) && headers.length > 0 ? headers : ["romance_text"];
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
  { creationTool = "web-ai-showcase/opus-mt-romance-en" } = {},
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
      it.detectedLang && it.detectedLang !== "und" ? it.detectedLang : "roa",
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
    `# OPUS-MT Romance→EN Localization Export (${String(mode || "batch").toUpperCase()})`,
    ``,
    `- **Upstream model:** ${UPSTREAM_MODEL} (${ONNX_REPO}, ${LICENSE_NAME})`,
    `- **Runtime:** @huggingface/transformers@3.7.5 (WASM q8)`,
    `- **Items:** ${list.length}`,
    ``,
    `| # | Lang | Context | Romance Source | English Translation | ms |`,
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
        romance: sourceBundle,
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
      const tag = String(it.detectedLang || "ROA").toUpperCase();
      return bilingual ? `[${tag}] ${src}\n[EN] ${en}` : en;
    })
    .filter(Boolean)
    .join("\n\n") + "\n";
}

export function formatRoundTripCsv(items = []) {
  const cols = [
    "preset_id",
    "source_lang",
    "romance_source",
    "en_intermediate",
    "romance_back_translation",
    "word_overlap_pct",
    "bleu_pct",
    "chrf_pct",
    "en_delta_pct",
    "numeric_parity_pct",
    "stage1_ms",
    "stage2_ms",
  ];
  const lines = [cols.map(escapeCsvCell).join(",")];
  for (const it of Array.isArray(items) ? items : []) {
    const m = it.metrics || {};
    lines.push(
      [
        it.presetId ?? "",
        it.langCode ?? "",
        it.sourceText ?? "",
        it.englishText ?? "",
        it.backText ?? "",
        m.wordOverlapPct ?? "",
        m.bleuPct ?? "",
        m.chrfPct ?? "",
        m.enDeltaPct ?? "",
        m.numericParity?.preservedPct ?? "",
        it.stage1Ms ?? "",
        it.stage2Ms ?? "",
      ]
        .map(escapeCsvCell)
        .join(","),
    );
  }
  return lines.join("\r\n") + "\r\n";
}

export function formatRoundTripJson({
  presetId,
  langCode,
  sourceText,
  englishText,
  backText,
  metrics,
  stage1Stats,
  stage2Stats,
}) {
  return JSON.stringify(
    {
      schemaVersion: 1,
      exportedAt: new Date().toISOString(),
      route: "models/opus-mt-romance-en/multi-model/",
      stage1Forward: {
        upstreamModel: UPSTREAM_MODEL,
        onnxRepo: ONNX_REPO,
        license: LICENSE_NAME,
        ...stage1Stats,
      },
      stage2BackTranslation: {
        upstreamModel: STAGE2_UPSTREAM_MODEL,
        onnxRepo: STAGE2_ONNX_REPO,
        license: STAGE2_LICENSE,
        ...stage2Stats,
      },
      presetId,
      langCode,
      romanceSource: sourceText,
      englishIntermediate: englishText,
      romanceBackTranslation: backText,
      metrics: {
        wordOverlapPct: metrics.wordOverlapPct,
        bleuPct: metrics.bleuPct,
        chrfPct: metrics.chrfPct,
        enDeltaPct: metrics.enDeltaPct,
        numericParity: metrics.numericParity,
        identical: metrics.identical,
        verdict: metrics.verdict,
      },
    },
    null,
    2,
  );
}

export function formatRoundTripMarkdown(items = []) {
  const list = Array.isArray(items) ? items : [];
  const lines = [
    `# OPUS-MT Romance → EN → Romance Round-Trip Drift Report`,
    ``,
    `- **Stage 1:** ${UPSTREAM_MODEL} (${ONNX_REPO}, ${LICENSE_NAME})`,
    `- **Stage 2:** ${STAGE2_UPSTREAM_MODEL} (${STAGE2_ONNX_REPO}, ${STAGE2_LICENSE})`,
    ``,
    `| Preset | Lang | Romance Source | Intermediate English | Back-Translated Romance | Overlap · BLEU · chrF | Total ms |`,
    `| --- | --- | --- | --- | --- | --- | ---: |`,
  ];
  for (const it of list) {
    const m = it.metrics || {};
    const totalMs = Math.round((it.stage1Ms || 0) + (it.stage2Ms || 0));
    lines.push(
      `| ${escapeMarkdownCell(it.presetId)} | ${escapeMarkdownCell(it.langCode || "")} | ${
        escapeMarkdownCell(it.sourceText)
      } | ${escapeMarkdownCell(it.englishText)} | ${escapeMarkdownCell(it.backText)} | ${
        m.wordOverlapPct ?? 0
      }% · ${m.bleuPct ?? 0} · ${m.chrfPct ?? 0} | ${totalMs} ms |`,
    );
  }
  return lines.join("\n") + "\n";
}
