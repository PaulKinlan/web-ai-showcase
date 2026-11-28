// Pure, testable core logic for the Grapheme-to-Phoneme (CharsiuG2P byT5) 5-route family.
// Zero DOM dependencies — shared across worker.js, g2p.js, all 5 routes, and Node unit tests.
//
// Model facts (grounded in github.com/lingjzhu/CharsiuG2P + ONNX export):
//   - Repo: Santyyy/g2p_multilingual_byT5_tiny_16_layers_100-onnx (MIT, ~84 MB fp32 WASM)
//   - Architecture: T5ForConditionalGeneration (byT5 tiny, 16 layers, 100 languages)
//   - Tokenizer: Fixed UTF-8 byte map — pad=0, eos=1, unk=2, byte b (0..255) -> token id b + 3
//   - Input prompt: "<lang-code>: word" (the space after the colon is mandatory)

export const MODEL_ID = "Santyyy/g2p_multilingual_byT5_tiny_16_layers_100-onnx";
export const KITTEN_MODEL_ID = "KittenML/kitten-tts-nano-0.8-int8";
export const KITTEN_SAMPLE_RATE = 24000;
export const KITTEN_VOICES = Object.freeze([
  "Bella",
  "Jasper",
  "Luna",
  "Bruno",
  "Rosie",
  "Hugo",
  "Kiki",
  "Leo",
]);

export const PAD_ID = 0;
export const EOS_ID = 1;
export const UNK_ID = 2;
export const BYTE_OFFSET = 3;

// Preserved 18-language dropdown list for the published Overview route (durable compatibility).
export const LEGACY_OVERVIEW_LANGUAGES = Object.freeze([
  { code: "eng-us", name: "English (US)" },
  { code: "eng-uk", name: "English (UK)" },
  { code: "fra", name: "French" },
  { code: "ger", name: "German" },
  { code: "spa", name: "Spanish" },
  { code: "ita", name: "Italian" },
  { code: "por", name: "Portuguese" },
  { code: "dut", name: "Dutch" },
  { code: "swe", name: "Swedish" },
  { code: "pol", name: "Polish" },
  { code: "tur", name: "Turkish" },
  { code: "gre", name: "Greek" },
  { code: "rus", name: "Russian" },
  { code: "ara", name: "Arabic" },
  { code: "hin", name: "Hindi" },
  { code: "jpn", name: "Japanese" },
  { code: "kor", name: "Korean" },
  { code: "vie-n", name: "Vietnamese (N)" },
]);

// Curated subset of CharsiuG2P's 100 trained prefix codes (verified against upstream
// lingjzhu/CharsiuG2P multilingual_results/multilingual/byt5_16_layers_baseline_100)
// paired with ISO 639-3, BCP-47 (for W3C SSML), script, and family metadata.
export const G2P_LANGUAGES = Object.freeze([
  { code: "eng-us", iso639_3: "eng", bcp47: "en-US", name: "English (US)", script: "Latin", family: "Germanic", sampleWord: "colonel", note: "Rhotic General American pronunciation" },
  { code: "eng-uk", iso639_3: "eng", bcp47: "en-GB", name: "English (UK)", script: "Latin", family: "Germanic", sampleWord: "schedule", note: "Non-rhotic Received Pronunciation" },
  { code: "fra", iso639_3: "fra", bcp47: "fr", name: "French", script: "Latin", family: "Romance", sampleWord: "bonjour", note: "Nasal vowels, uvular rhotic, silent codas" },
  { code: "ger", iso639_3: "deu", bcp47: "de", name: "German", script: "Latin", family: "Germanic", sampleWord: "Straße", note: "Charsiu code <ger> (ISO 639-3: deu); 2-byte UTF-8 ß" },
  { code: "spa", iso639_3: "spa", bcp47: "es-ES", name: "Spanish (Castilian)", script: "Latin", family: "Romance", sampleWord: "gracias", note: "Near-phonemic orthography with /θ/ distinction" },
  { code: "spa-latin", iso639_3: "spa", bcp47: "es-419", name: "Spanish (Latin America)", script: "Latin", family: "Romance", sampleWord: "corazón", note: "Seseo (/s/ merger) dialect prefix" },
  { code: "ita", iso639_3: "ita", bcp47: "it", name: "Italian", script: "Latin", family: "Romance", sampleWord: "gnocchi", note: "Geminate consonants and palatal digraphs" },
  { code: "por-bz", iso639_3: "por", bcp47: "pt-BR", name: "Portuguese (Brazil)", script: "Latin", family: "Romance", sampleWord: "obrigado", note: "Brazilian Portuguese nasal diphthongs" },
  { code: "por-po", iso639_3: "por", bcp47: "pt-PT", name: "Portuguese (Portugal)", script: "Latin", family: "Romance", sampleWord: "saudade", note: "European Portuguese vowel reduction" },
  { code: "dut", iso639_3: "nld", bcp47: "nl", name: "Dutch", script: "Latin", family: "Germanic", sampleWord: "gezellig", note: "Charsiu code <dut> (ISO 639-3: nld); velar fricatives" },
  { code: "swe", iso639_3: "swe", bcp47: "sv", name: "Swedish", script: "Latin", family: "Germanic", sampleWord: "sjuksköterska", note: "Front rounded vowels and sj-sound" },
  { code: "pol", iso639_3: "pol", bcp47: "pl", name: "Polish", script: "Latin", family: "Slavic", sampleWord: "chrząszcz", note: "Dense consonant clusters and nasal vowels" },
  { code: "cze", iso639_3: "ces", bcp47: "cs", name: "Czech", script: "Latin", family: "Slavic", sampleWord: "příliš", note: "Raised alveolar trill /r̝/ and diacritics" },
  { code: "fin", iso639_3: "fin", bcp47: "fi", name: "Finnish", script: "Latin", family: "Uralic", sampleWord: "kiitos", note: "Phonemic vowel & consonant length contrasts" },
  { code: "tur", iso639_3: "tur", bcp47: "tr", name: "Turkish", script: "Latin", family: "Turkic", sampleWord: "teşekkür", note: "Vowel harmony and 2-byte UTF-8 diacritics" },
  { code: "gre", iso639_3: "ell", bcp47: "el", name: "Greek", script: "Greek", family: "Hellenic", sampleWord: "ευχαριστώ", note: "Charsiu code <gre> (ISO 639-3: ell); 2-byte UTF-8 Greek" },
  { code: "rus", iso639_3: "rus", bcp47: "ru", name: "Russian", script: "Cyrillic", family: "Slavic", sampleWord: "спасибо", note: "2-byte UTF-8 Cyrillic; palatalization & vowel reduction" },
  { code: "ukr", iso639_3: "ukr", bcp47: "uk", name: "Ukrainian", script: "Cyrillic", family: "Slavic", sampleWord: "дякую", note: "2-byte UTF-8 Cyrillic with voiced glottal fricative" },
  { code: "ara", iso639_3: "ara", bcp47: "ar", name: "Arabic", script: "Arabic", family: "Semitic", sampleWord: "مرحبا", note: "2-byte UTF-8 right-to-left abjad" },
  { code: "hin", iso639_3: "hin", bcp47: "hi", name: "Hindi", script: "Devanagari", family: "Indo-Aryan", sampleWord: "नमस्ते", note: "3-byte UTF-8 Devanagari abugida" },
  { code: "tam", iso639_3: "tam", bcp47: "ta", name: "Tamil", script: "Tamil", family: "Dravidian", sampleWord: "வணக்கம்", note: "3-byte UTF-8 Tamil script with retroflexes" },
  { code: "tha", iso639_3: "tha", bcp47: "th", name: "Thai", script: "Thai", family: "Kra-Dai", sampleWord: "ภาษา", note: "3-byte UTF-8 Thai with explicit Chao tone letters" },
  { code: "jpn", iso639_3: "jpn", bcp47: "ja", name: "Japanese", script: "Kana / Kanji", family: "Japonic", sampleWord: "ありがとう", note: "3-byte UTF-8 Hiragana/Katakana/Kanji" },
  { code: "kor", iso639_3: "kor", bcp47: "ko", name: "Korean", script: "Hangul", family: "Koreanic", sampleWord: "안녕하세요", note: "3-byte UTF-8 Hangul syllable blocks" },
  { code: "zho-s", iso639_3: "cmn", bcp47: "zh-Hans", name: "Mandarin (Simplified)", script: "Han", family: "Sino-Tibetan", sampleWord: "你好", note: "Charsiu code <zho-s> (ISO 639-3: cmn); 3-byte UTF-8 Han" },
  { code: "vie-n", iso639_3: "vie", bcp47: "vi", name: "Vietnamese (Northern)", script: "Latin", family: "Austroasiatic", sampleWord: "cảm", note: "Stacked tone diacritics in 2-3 byte UTF-8" },
]);

const LANG_BY_CODE = new Map(G2P_LANGUAGES.map((l) => [l.code, l]));

// ISO 639-3 & BCP-47 alias map -> trained CharsiuG2P prefix codes.
export const LANG_ALIASES = Object.freeze({
  "en": "eng-us",
  "en-us": "eng-us",
  "eng": "eng-us",
  "en-gb": "eng-uk",
  "en-uk": "eng-uk",
  "fr": "fra",
  "fr-fr": "fra",
  "de": "ger",
  "de-de": "ger",
  "deu": "ger",
  "es": "spa",
  "es-es": "spa",
  "es-419": "spa-latin",
  "it": "ita",
  "pt": "por-bz",
  "por": "por-bz",
  "pt-br": "por-bz",
  "pt-pt": "por-po",
  "nl": "dut",
  "nld": "dut",
  "sv": "swe",
  "pl": "pol",
  "cs": "cze",
  "ces": "cze",
  "fi": "fin",
  "tr": "tur",
  "el": "gre",
  "ell": "gre",
  "ru": "rus",
  "uk": "ukr",
  "ar": "ara",
  "hi": "hin",
  "ta": "tam",
  "th": "tha",
  "ja": "jpn",
  "ko": "kor",
  "zh": "zho-s",
  "zh-cn": "zho-s",
  "zh-hans": "zho-s",
  "cmn": "zho-s",
  "vi": "vie-n",
  "vie": "vie-n",
});

/** Resolve any CharsiuG2P code, ISO 639-3 code, or BCP-47 tag to a valid CharsiuG2P code. */
export function resolveLangCode(input, fallback = "eng-us") {
  const raw = String(input ?? "").trim().toLowerCase().replace(/^<|>$/g, "");
  if (!raw) return fallback;
  if (LANG_BY_CODE.has(raw)) return raw;
  if (Object.prototype.hasOwnProperty.call(LANG_ALIASES, raw)) return LANG_ALIASES[raw];
  return fallback;
}

/** Return language catalog metadata for a CharsiuG2P code (or ISO/BCP-47 alias). */
export function getLanguageMeta(code) {
  const resolved = resolveLangCode(code, "eng-us");
  return LANG_BY_CODE.get(resolved) || G2P_LANGUAGES[0];
}

// ── Prompt Formatting & Byte-Level byT5 Encoding ────────────────────────────────────────────────

/** Format a single CharsiuG2P query string: "<lang-code>: word". */
export function formatG2pPrompt(code, word) {
  const cleanCode = String(code ?? "eng-us").trim().replace(/^<|>$/g, "") || "eng-us";
  const cleanWord = String(word ?? "").trim();
  return `<${cleanCode}>: ${cleanWord}`;
}

/**
 * Encode a UTF-8 string into ByT5 token IDs (id = byte + 3).
 * Matches CharsiuG2P's upstream tokenizer(..., add_special_tokens=False) default: omitting
 * trailing EOS on encoder input avoids phantom trailing phoneme artifacts on non-English & -ough words.
 */
export function textToIds(text, { addEos = false } = {}) {
  const bytes = new TextEncoder().encode(String(text ?? ""));
  const ids = new Array(bytes.length + (addEos ? 1 : 0));
  for (let i = 0; i < bytes.length; i++) ids[i] = bytes[i] + BYTE_OFFSET;
  if (addEos) ids[bytes.length] = EOS_ID;
  return ids;
}

/** Decode ByT5 output token IDs back to UTF-8 text (ids 3..258 -> byte = id - 3). */
export function idsToText(ids) {
  const bytes = [];
  for (const id of ids || []) {
    const n = Number(id);
    if (n >= BYTE_OFFSET && n <= BYTE_OFFSET + 255) bytes.push(n - BYTE_OFFSET);
  }
  return new TextDecoder().decode(new Uint8Array(bytes));
}

/**
 * Inspect how ByT5 converts "<lang>: word" into raw UTF-8 bytes and integer IDs (byte + 3)
 * with add_special_tokens=False (matching upstream CharsiuG2P inference). Breaks the prompt into
 * grapheme-level groups so Latin 1-byte, Cyrillic/Greek/Arabic 2-byte, and Kana/Devanagari/Hangul/Han
 * 3-byte sequences are directly visible.
 */
export function inspectUtf8Bytes(code, word) {
  const cleanCode = String(code ?? "eng-us").trim().replace(/^<|>$/g, "") || "eng-us";
  const cleanWord = String(word ?? "").trim();
  const prefix = `<${cleanCode}>: `;
  const prompt = `${prefix}${cleanWord}`;
  const enc = new TextEncoder();
  const graphemeGroups = [];
  const rawIds = [];

  const pushSegment = (segmentText, region) => {
    for (const ch of Array.from(segmentText)) {
      const bytes = Array.from(enc.encode(ch));
      const cp = ch.codePointAt(0) ?? 0;
      const mapped = bytes.map((b) => {
        const byt5Id = b + BYTE_OFFSET;
        rawIds.push(byt5Id);
        return {
          byte: b,
          hex: b.toString(16).toUpperCase().padStart(2, "0"),
          byt5Id,
        };
      });
      graphemeGroups.push({
        char: ch,
        codePoint: cp,
        hexCodePoint: `U+${cp.toString(16).toUpperCase().padStart(4, "0")}`,
        byteLength: bytes.length,
        bytes: mapped,
        region,
      });
    }
  };

  pushSegment(prefix, "prefix");
  pushSegment(cleanWord, "word");

  const wordBytes = graphemeGroups
    .filter((g) => g.region === "word")
    .reduce((sum, g) => sum + g.byteLength, 0);
  const maxBytesPerChar = graphemeGroups
    .filter((g) => g.region === "word")
    .reduce((m, g) => Math.max(m, g.byteLength), 0);

  return {
    code: cleanCode,
    word: cleanWord,
    prefix,
    prompt,
    wordCharCount: Array.from(cleanWord).length,
    wordByteCount: wordBytes,
    totalByteCount: rawIds.length,
    tokenCount: rawIds.length,
    maxBytesPerChar,
    graphemeGroups,
    rawIds,
  };
}

// ── IPA Phoneme Tokenizer & Articulatory Feature Analyzer ───────────────────────────────────────

// Design-system-only category metadata (zero raw hex).
export const ARTICULATORY_GROUPS = Object.freeze({
  vowel: {
    id: "vowel",
    label: "Vowel",
    shortLabel: "V",
    color: "var(--accent)",
    description: "Open vocal-tract vowel nucleus or diphthong element",
  },
  plosive: {
    id: "plosive",
    label: "Plosive / Affricate",
    shortLabel: "P",
    color: "var(--bad)",
    description: "Complete oral closure and burst release (stops & affricates)",
  },
  fricative: {
    id: "fricative",
    label: "Fricative",
    shortLabel: "F",
    color: "var(--warn)",
    description: "Turbulent airflow through a narrow articulatory constriction",
  },
  nasal: {
    id: "nasal",
    label: "Nasal",
    shortLabel: "N",
    color: "var(--good)",
    description: "Airflow directed through the nasal cavity",
  },
  approximant: {
    id: "approximant",
    label: "Liquid / Glide",
    shortLabel: "A",
    color: "var(--color)",
    description: "Smooth rhotics, laterals, flaps, trills, and semivowels",
  },
  suprasegmental: {
    id: "suprasegmental",
    label: "Stress / Length / Tone",
    shortLabel: "S",
    color: "var(--muted)",
    description: "Prosodic stress markers, phonemic length, syllable breaks, or tone",
  },
});

export const ARTICULATORY_ORDER = Object.freeze([
  "vowel",
  "plosive",
  "fricative",
  "nasal",
  "approximant",
  "suprasegmental",
]);

const IPA_VOWELS = new Set(Array.from("iyɨʉɯuɪʏʊeøɘɵɤoəɛœɜɞʌɔæɐaɶɑɒɚɝ"));
const IPA_PLOSIVES = new Set(Array.from("pbtdʈɖcɟkɡgqɢʔɓɗʄɠʛ"));
const IPA_FRICATIVES = new Set(Array.from("ɸβfvθðszʃʒʂʐçʝxɣχʁħʕhɦɬɮɕʑɧ"));
const IPA_NASALS = new Set(Array.from("mɱnɳɲŋɴ"));
const IPA_APPROXIMANTS = new Set(Array.from("ʋɹɻjɰlɭʎʟɫɾɽrʀʙⱱwɥʍɺ"));
const IPA_SUPRA = new Set(Array.from("ˈˌːˑ.‿|‖˥˦˧˨˩↗↘"));

const IPA_AFFRICATE_DIGRAPHS = new Set([
  "tʃ", "dʒ", "ts", "dz", "tɕ", "dʑ", "ʈʂ", "ɖʐ", "pf", "kx", "tθ", "dð",
]);

const IPA_DIPHTHONGS = new Set([
  "aɪ", "eɪ", "ɔɪ", "aʊ", "oʊ", "əʊ", "ɪə", "eə", "ʊə", "ɛə", "ɔə", "ai", "au", "ei", "oi", "ou",
]);

const MODIFIER_LETTERS = new Set(Array.from("ʰʷʲˠˤⁿˡʼ˞ʱ"));
const COMBINING_RE = /\p{M}/u;

const SYMBOL_NOTES = Object.freeze({
  "ˈ": "Primary stress on following syllable",
  "ˌ": "Secondary stress on following syllable",
  "ː": "Long phoneme duration",
  "ˑ": "Half-long duration",
  ".": "Syllable boundary",
  "tʃ": "Voiceless postalveolar affricate (as in church)",
  "dʒ": "Voiced postalveolar affricate (as in judge)",
  "ts": "Voiceless alveolar affricate",
  "dz": "Voiced alveolar affricate",
  "tɕ": "Voiceless alveolo-palatal affricate",
  "dʑ": "Voiced alveolo-palatal affricate",
  "θ": "Voiceless dental fricative (as in think)",
  "ð": "Voiced dental fricative (as in this)",
  "ʃ": "Voiceless postalveolar fricative (as in ship)",
  "ʒ": "Voiced postalveolar fricative (as in measure)",
  "ʁ": "Voiced uvular fricative (French/German r)",
  "x": "Voiceless velar fricative (as in Bach)",
  "ŋ": "Velar nasal (as in sing)",
  "ɲ": "Palatal nasal (as in gnocchi / baño)",
  "ɫ": "Velarized dark L",
  "ɹ": "Alveolar approximant (English r)",
  "ɾ": "Alveolar tap / flap",
  "ə": "Mid-central schwa vowel",
  "ɜ": "Open-mid central vowel (as in nurse)",
  "ɛ": "Open-mid front vowel (as in dress)",
  "æ": "Near-open front vowel (as in trap)",
  "ʌ": "Open-mid back unrounded vowel (as in strut)",
  "ɔ": "Open-mid back rounded vowel (as in thought)",
  "ɑ": "Open back unrounded vowel (as in palm)",
  "ɪ": "Near-close front vowel (as in kit)",
  "ʊ": "Near-close back vowel (as in foot)",
  "ɯ": "Close back unrounded vowel (Japanese u)",
  "ɐ": "Near-open central vowel",
});

function classifyBaseSymbol(base) {
  if (IPA_AFFRICATE_DIGRAPHS.has(base)) return "plosive";
  if (IPA_SUPRA.has(base)) return "suprasegmental";
  if (IPA_VOWELS.has(base)) return "vowel";
  if (IPA_PLOSIVES.has(base)) return "plosive";
  if (IPA_FRICATIVES.has(base)) return "fricative";
  if (IPA_NASALS.has(base)) return "nasal";
  if (IPA_APPROXIMANTS.has(base)) return "approximant";
  return "suprasegmental";
}

function describeSegment(symbol, base, category, features) {
  const parts = [];
  if (SYMBOL_NOTES[base]) parts.push(SYMBOL_NOTES[base]);
  else parts.push(ARTICULATORY_GROUPS[category]?.label || "IPA symbol");
  if (features.nasalized) parts.push("nasalized");
  if (features.aspirated) parts.push("aspirated");
  if (features.palatalized) parts.push("palatalized");
  if (features.labialized) parts.push("labialized");
  if (features.syllabic) parts.push("syllabic");
  if (features.voiceless) parts.push("devoiced");
  if (features.long) parts.push("long");
  return parts.join(" · ");
}

/**
 * Segment an IPA transcription string into linguistically meaningful phoneme units,
 * keeping tie-bar/digraph affricates and combining diacritics/modifiers attached to
 * their host phoneme, and annotating each segment with articulatory categories & features.
 */
export function tokenizeIpa(ipa) {
  const chars = Array.from(String(ipa ?? "").trim());
  const segments = [];
  let i = 0;

  while (i < chars.length) {
    const ch = chars[i];
    if (/\s/.test(ch)) {
      i += 1;
      continue;
    }

    // Handle explicit tie-bar affricates/co-articulations (e.g. t͡ʃ, d͜ʒ)
    let base = ch;
    let symbol = ch;
    i += 1;

    if (i + 1 < chars.length && (chars[i] === "\u0361" || chars[i] === "\u035C")) {
      symbol += chars[i] + chars[i + 1];
      base = ch + chars[i + 1];
      i += 2;
    } else if (i < chars.length && IPA_AFFRICATE_DIGRAPHS.has(ch + chars[i])) {
      base = ch + chars[i];
      symbol = base;
      i += 1;
    }

    // Attach combining marks (nasal tilde \u0303, syllabic \u0329, dental \u032A, etc.)
    // and phonetic modifier letters (ʰ, ʲ, ʷ, ˤ, etc.) to non-suprasegmental hosts.
    if (!IPA_SUPRA.has(base)) {
      while (i < chars.length && (COMBINING_RE.test(chars[i]) || MODIFIER_LETTERS.has(chars[i]))) {
        symbol += chars[i];
        i += 1;
      }
    }

    const category = classifyBaseSymbol(base);
    const features = {
      nasalized: symbol.includes("\u0303"),
      aspirated: symbol.includes("ʰ") || symbol.includes("ʱ"),
      palatalized: symbol.includes("ʲ"),
      labialized: symbol.includes("ʷ"),
      syllabic: symbol.includes("\u0329") || symbol.includes("\u030D"),
      voiceless: symbol.includes("\u0325") || symbol.includes("\u030A"),
      long: base === "ː" || base === "ˑ",
      stress: base === "ˈ" ? "primary" : base === "ˌ" ? "secondary" : null,
    };

    segments.push({
      symbol,
      base,
      category,
      features,
      description: describeSegment(symbol, base, category, features),
    });
  }

  return segments;
}

/**
 * Compute articulatory & prosodic summary statistics from a real IPA string:
 * phoneme counts, vowel/consonant breakdown, diphthong-aware syllable estimate,
 * stress/length/nasalization flags, and category tallies.
 */
export function analyzeIpaFeatures(ipa) {
  const segments = tokenizeIpa(ipa);
  const categoryCounts = Object.fromEntries(ARTICULATORY_ORDER.map((k) => [k, 0]));
  let vowelCount = 0;
  let consonantCount = 0;
  let hasPrimaryStress = false;
  let hasSecondaryStress = false;
  let hasLength = false;
  let hasNasalization = false;

  for (const seg of segments) {
    categoryCounts[seg.category] = (categoryCounts[seg.category] || 0) + 1;
    if (seg.category === "vowel") vowelCount += 1;
    else if (seg.category !== "suprasegmental") consonantCount += 1;
    if (seg.features.stress === "primary") hasPrimaryStress = true;
    if (seg.features.stress === "secondary") hasSecondaryStress = true;
    if (seg.features.long) hasLength = true;
    if (seg.features.nasalized) hasNasalization = true;
  }

  // Estimate syllable nuclei: collapse known diphthongs (e.g. aɪ, oʊ, eɪ) into one nucleus
  // and count syllabic consonants (e.g. n̩, l̩) as nuclei.
  let syllableEstimate = 0;
  for (let i = 0; i < segments.length; i++) {
    const seg = segments[i];
    if (seg.category === "vowel") {
      syllableEstimate += 1;
      const next = segments[i + 1];
      if (next && next.category === "vowel" && IPA_DIPHTHONGS.has(seg.base + next.base)) {
        i += 1;
      }
    } else if (seg.features.syllabic) {
      syllableEstimate += 1;
    }
  }
  if (syllableEstimate === 0 && segments.length > 0 && (vowelCount > 0 || consonantCount > 0)) {
    syllableEstimate = 1;
  }

  const corePhonemes = segments.filter((s) => s.category !== "suprasegmental");
  return {
    ipa: String(ipa ?? "").trim(),
    segments,
    phonemeCount: corePhonemes.length,
    vowelCount,
    consonantCount,
    syllableEstimate,
    hasPrimaryStress,
    hasSecondaryStress,
    hasLength,
    hasNasalization,
    categoryCounts,
    ipaWithoutSuprasegmentals: corePhonemes.map((s) => s.symbol).join(""),
  };
}

// ── Phonetic Similarity, Rhyme-Tail Extraction & G2P Comparison ─────────────────────────────────

const NEAR_EQUIV_GROUPS = [
  new Set(["l", "ɫ", "ɭ"]),
  new Set(["ɹ", "r", "ɾ", "ʁ", "ɻ"]),
  new Set(["ɑ", "a", "ɒ", "ɐ"]),
  new Set(["ə", "ɜ", "ʌ", "ɐ"]),
  new Set(["i", "ɪ"]),
  new Set(["u", "ʊ", "ɯ"]),
  new Set(["e", "ɛ"]),
  new Set(["o", "ɔ"]),
  new Set(["g", "ɡ"]),
  new Set(["tʃ", "t͡ʃ"]),
  new Set(["dʒ", "d͡ʒ"]),
];

function canonicalCorePhonemes(ipa) {
  return tokenizeIpa(ipa)
    .filter((s) => s.category !== "suprasegmental")
    .map((s) => s.symbol.replace(/ɡ/g, "g").replace(/[\u0361\u035C]/g, ""));
}

function substitutionCost(a, b) {
  if (a === b) return 0;
  const baseA = a.replace(/\p{M}|[ʰʷʲˠˤ˞]/gu, "");
  const baseB = b.replace(/\p{M}|[ʰʷʲˠˤ˞]/gu, "");
  if (baseA === baseB) return 0.35;
  for (const grp of NEAR_EQUIV_GROUPS) {
    if (grp.has(baseA) && grp.has(baseB)) return 0.5;
  }
  return 1;
}

/**
 * Weighted phoneme Levenshtein distance over core IPA segments (ignoring stress/length
 * markers, with reduced substitution cost for allophonic pairs like dark/clear l or rhotics).
 */
export function phonemeEditDistance(ipaA, ipaB) {
  const a = Array.isArray(ipaA) ? ipaA : canonicalCorePhonemes(ipaA);
  const b = Array.isArray(ipaB) ? ipaB : canonicalCorePhonemes(ipaB);
  const m = a.length;
  const n = b.length;
  if (m === 0) return n;
  if (n === 0) return m;

  const prev = new Float64Array(n + 1);
  const curr = new Float64Array(n + 1);
  for (let j = 0; j <= n; j++) prev[j] = j;

  for (let i = 1; i <= m; i++) {
    curr[0] = i;
    for (let j = 1; j <= n; j++) {
      const sub = prev[j - 1] + substitutionCost(a[i - 1], b[j - 1]);
      const del = prev[j] + 1;
      const ins = curr[j - 1] + 1;
      curr[j] = Math.min(sub, del, ins);
    }
    prev.set(curr);
  }
  return Math.round(prev[n] * 100) / 100;
}

/**
 * Extract the phonetic rhyme tail of a word from its IPA:
 * starts at the last primary-stressed vowel nucleus (or final vowel nucleus if unstressed)
 * through the end of the word, stripping suprasegmental marks for clean comparison.
 */
export function extractRhymeTail(ipa) {
  const segs = tokenizeIpa(ipa);
  if (!segs.length) return "";

  let primaryStressIdx = -1;
  for (let i = segs.length - 1; i >= 0; i--) {
    if (segs[i].features.stress === "primary") {
      primaryStressIdx = i;
      break;
    }
  }

  let startIdx = -1;
  if (primaryStressIdx >= 0) {
    for (let i = primaryStressIdx + 1; i < segs.length; i++) {
      if (segs[i].category === "vowel") {
        startIdx = i;
        break;
      }
    }
  }
  if (startIdx < 0) {
    // Fall back to the last vowel (backing up one if it forms the glide of a diphthong)
    for (let i = segs.length - 1; i >= 0; i--) {
      if (segs[i].category === "vowel") {
        startIdx = i;
        if (i > 0 && segs[i - 1].category === "vowel" && IPA_DIPHTHONGS.has(segs[i - 1].base + segs[i].base)) {
          startIdx = i - 1;
        }
        break;
      }
    }
  }
  if (startIdx < 0) {
    return segs.filter((s) => s.category !== "suprasegmental").map((s) => s.symbol).join("");
  }
  return segs
    .slice(startIdx)
    .filter((s) => s.category !== "suprasegmental")
    .map((s) => s.symbol)
    .join("");
}

/**
 * Score phonetic similarity and rhyme quality between two IPA strings.
 * Uses both full-word phoneme Levenshtein similarity and rhyme-tail similarity.
 */
export function scorePhoneticSimilarity(ipaA, ipaB) {
  const coreA = canonicalCorePhonemes(ipaA);
  const coreB = canonicalCorePhonemes(ipaB);
  const maxLen = Math.max(coreA.length, coreB.length, 1);
  const editDistance = phonemeEditDistance(coreA, coreB);
  const similarity = Math.max(0, Math.min(1, 1 - editDistance / maxLen));

  const tailA = extractRhymeTail(ipaA);
  const tailB = extractRhymeTail(ipaB);
  const tailCoreA = canonicalCorePhonemes(tailA);
  const tailCoreB = canonicalCorePhonemes(tailB);
  const tailMax = Math.max(tailCoreA.length, tailCoreB.length, 1);
  const tailDist = phonemeEditDistance(tailCoreA, tailCoreB);
  const tailSimilarity = tailCoreA.length && tailCoreB.length
    ? Math.max(0, Math.min(1, 1 - tailDist / tailMax))
    : 0;

  const isExactRhyme = Boolean(tailCoreA.length && tailDist <= 0.5);
  const isNearRhyme = !isExactRhyme && tailSimilarity >= 0.65;
  const rhymeVerdict = isExactRhyme
    ? "exact"
    : isNearRhyme
    ? "near"
    : tailSimilarity >= 0.4
    ? "slant"
    : "distinct";

  return {
    similarity: Math.round(similarity * 1000) / 1000,
    editDistance,
    tailA,
    tailB,
    tailDistance: tailDist,
    tailSimilarity: Math.round(tailSimilarity * 1000) / 1000,
    isExactRhyme,
    isNearRhyme,
    rhymeVerdict,
  };
}

/** Rank candidate [{ word, ipa, code? }] entries against a target IPA by rhyme tail + similarity. */
export function rankRhymeCandidates(targetWord, targetIpa, candidates) {
  const normTarget = String(targetWord ?? "").trim().toLowerCase();
  return (Array.isArray(candidates) ? candidates : [])
    .map((c) => {
      const scores = scorePhoneticSimilarity(targetIpa, c.ipa);
      const isSameWord = String(c.word ?? "").trim().toLowerCase() === normTarget;
      return {
        ...c,
        ...scores,
        isSameWord,
      };
    })
    .sort((a, b) => {
      if (a.isSameWord !== b.isSameWord) return a.isSameWord ? 1 : -1;
      if (b.tailSimilarity !== a.tailSimilarity) return b.tailSimilarity - a.tailSimilarity;
      if (b.similarity !== a.similarity) return b.similarity - a.similarity;
      return String(a.word).localeCompare(String(b.word));
    });
}

/**
 * Compare Stage 1 neural CharsiuG2P IPA vs Stage 2 KittenTTS eSpeak-NG rule-based IPA
 * for the Multi-Model pronunciation pipeline.
 */
export function compareIpaTranscripts(charsiuIpa, espeakIpa) {
  const cleanCharsiu = String(charsiuIpa ?? "").trim();
  const cleanEspeak = String(espeakIpa ?? "").trim();
  const cFeat = analyzeIpaFeatures(cleanCharsiu);
  const eFeat = analyzeIpaFeatures(cleanEspeak);
  const scores = scorePhoneticSimilarity(cleanCharsiu, cleanEspeak);

  const notes = [];
  if (cleanCharsiu.includes("ɫ") && !cleanEspeak.includes("ɫ") && cleanEspeak.includes("l")) {
    notes.push("CharsiuG2P transcribes velarized dark-L (ɫ) where eSpeak-NG uses plain /l/.");
  }
  if (cleanEspeak.includes("ː") && !cleanCharsiu.includes("ː")) {
    notes.push("eSpeak-NG explicitly marks vowel length (ː) whereas CharsiuG2P US omits length marks.");
  }
  if (cFeat.syllableEstimate !== eFeat.syllableEstimate) {
    notes.push(`Syllable count estimate differs (${cFeat.syllableEstimate} vs ${eFeat.syllableEstimate}).`);
  }
  if (!notes.length) {
    notes.push(
      scores.similarity >= 0.85
        ? "Strong phoneme-level agreement between neural byT5 G2P and eSpeak-NG."
        : "Notable phonetic divergence — inspect per-word IPA transcriptions side-by-side.",
    );
  }

  return {
    charsiuIpa: cleanCharsiu,
    espeakIpa: cleanEspeak,
    similarity: scores.similarity,
    similarityPct: Math.round(scores.similarity * 1000) / 10,
    editDistance: scores.editDistance,
    charsiuPhonemes: cFeat.phonemeCount,
    espeakPhonemes: eFeat.phonemeCount,
    charsiuSyllables: cFeat.syllableEstimate,
    espeakSyllables: eFeat.syllableEstimate,
    notes,
  };
}

// ── Multi-Word Batch Parser & SSML / Lexicon / Formula-Safe CSV / JSON Exporters ────────────────

function parseCsvRows(text) {
  const rows = [];
  let row = [];
  let cell = "";
  let inQuotes = false;
  const s = String(text ?? "").replace(/\r\n?/g, "\n");

  for (let i = 0; i < s.length; i++) {
    const ch = s[i];
    if (inQuotes) {
      if (ch === '"') {
        if (s[i + 1] === '"') {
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
    } else if (ch === ",") {
      row.push(cell);
      cell = "";
    } else if (ch === "\n") {
      row.push(cell);
      rows.push(row);
      row = [];
      cell = "";
    } else {
      cell += ch;
    }
  }
  if (cell.length > 0 || row.length > 0) {
    row.push(cell);
    rows.push(row);
  }
  return rows;
}

/**
 * Parse a wordlist or multilingual glossary from .txt, .csv, or .json into normalized
 * { entries: [{ id, word, code, note }], format, truncatedCount }.
 * Supports:
 *   - JSON arrays of strings or { word|term|text, lang|language|code, note }
 *   - CSV with optional header (word/term, lang/language/code, note)
 *   - TXT lines: "word", "<lang>: word", "lang\tword", or "word\tlang"
 */
export function parseBatchEntries(
  rawText,
  { filename = "", format = "auto", defaultLang = "eng-us", maxEntries = 48 } = {},
) {
  const source = String(rawText ?? "").trim();
  const safeDefault = resolveLangCode(defaultLang, "eng-us");
  if (!source) return { entries: [], format: "txt", truncatedCount: 0 };

  const ext = String(filename ?? "").toLowerCase().split(".").pop();
  let detected = format;
  if (detected === "auto") {
    if (ext === "json" || source.startsWith("[") || source.startsWith("{")) detected = "json";
    else if (ext === "csv") detected = "csv";
    else detected = "txt";
  }

  const parsed = [];

  if (detected === "json") {
    const data = JSON.parse(source);
    const arr = Array.isArray(data)
      ? data
      : Array.isArray(data?.entries)
      ? data.entries
      : Array.isArray(data?.words)
      ? data.words
      : [];
    for (const item of arr) {
      if (typeof item === "string") {
        const w = item.trim();
        if (w) parsed.push({ word: w, code: safeDefault, note: "" });
      } else if (item && typeof item === "object") {
        const w = String(item.word ?? item.term ?? item.text ?? "").trim();
        if (!w) continue;
        const langRaw = item.code ?? item.lang ?? item.language ?? "";
        parsed.push({
          word: w,
          code: langRaw ? resolveLangCode(langRaw, safeDefault) : safeDefault,
          note: String(item.note ?? "").trim(),
        });
      }
    }
  } else if (detected === "csv") {
    const rows = parseCsvRows(source).filter((r) => r.some((c) => c.trim() !== ""));
    if (rows.length) {
      const header = rows[0].map((c) => c.trim().toLowerCase());
      const wordIdx = header.findIndex((h) => ["word", "term", "text", "entry", "grapheme"].includes(h));
      const langIdx = header.findIndex((h) => ["lang", "language", "code", "locale"].includes(h));
      const noteIdx = header.findIndex((h) => ["note", "notes", "category", "gloss"].includes(h));
      const hasHeader = wordIdx >= 0 || langIdx >= 0;
      const startRow = hasHeader ? 1 : 0;
      const wCol = wordIdx >= 0 ? wordIdx : 0;
      const lCol = langIdx >= 0 ? langIdx : hasHeader ? -1 : 1;
      const nCol = noteIdx >= 0 ? noteIdx : hasHeader ? -1 : 2;

      for (let i = startRow; i < rows.length; i++) {
        const cols = rows[i];
        const w = String(cols[wCol] ?? "").trim();
        if (!w) continue;
        const lRaw = lCol >= 0 ? String(cols[lCol] ?? "").trim() : "";
        const nRaw = nCol >= 0 ? String(cols[nCol] ?? "").trim() : "";
        parsed.push({
          word: w,
          code: lRaw ? resolveLangCode(lRaw, safeDefault) : safeDefault,
          note: nRaw,
        });
      }
    }
  } else {
    const lines = source.replace(/\r\n?/g, "\n").split("\n");
    for (const rawLine of lines) {
      const line = rawLine.trim();
      if (!line || line.startsWith("#")) continue;

      // Support "<lang>: word" syntax directly
      const prefixMatch = line.match(/^<([a-zA-Z0-9-]+)>\s*:\s*(.+)$/);
      if (prefixMatch) {
        const w = prefixMatch[2].trim();
        if (w) parsed.push({ word: w, code: resolveLangCode(prefixMatch[1], safeDefault), note: "" });
        continue;
      }

      // Support tab-delimited "word\tlang[\tnote]" or "lang\tword"
      if (line.includes("\t")) {
        const parts = line.split("\t").map((p) => p.trim());
        const firstLower = parts[0].toLowerCase();
        const firstIsLang = Boolean(
          LANG_BY_CODE.has(firstLower) || Object.prototype.hasOwnProperty.call(LANG_ALIASES, firstLower),
        );
        if (firstIsLang && parts[1]) {
          parsed.push({ word: parts[1], code: resolveLangCode(parts[0], safeDefault), note: parts[2] || "" });
        } else if (parts[0]) {
          parsed.push({
            word: parts[0],
            code: parts[1] ? resolveLangCode(parts[1], safeDefault) : safeDefault,
            note: parts[2] || "",
          });
        }
        continue;
      }

      // Support comma-delimited "word, lang" in plain text if second token is a known language code
      const commaParts = line.split(",");
      if (commaParts.length >= 2) {
        const maybeLang = commaParts[1].trim().toLowerCase();
        if (LANG_BY_CODE.has(maybeLang) || Object.prototype.hasOwnProperty.call(LANG_ALIASES, maybeLang)) {
          const w = commaParts[0].trim();
          if (w) {
            parsed.push({
              word: w,
              code: resolveLangCode(maybeLang, safeDefault),
              note: commaParts.slice(2).join(",").trim(),
            });
            continue;
          }
        }
      }

      parsed.push({ word: line, code: safeDefault, note: "" });
    }
  }

  const limit = Math.max(1, Number(maxEntries) || 48);
  const truncatedCount = Math.max(0, parsed.length - limit);
  const entries = parsed.slice(0, limit).map((e, idx) => ({
    id: `TERM-${idx + 1}`,
    ...e,
  }));

  return { entries, format: detected, truncatedCount };
}

/** Escape XML special characters for W3C SSML attributes and element text. */
export function escapeXml(str) {
  return String(str ?? "").replace(
    /[&<>"']/g,
    (ch) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&apos;" }[ch]),
  );
}

/**
 * Neutralize spreadsheet formula injection (leading =, +, -, @, tab, CR, LF,
 * even after leading whitespace) and apply RFC 4180 CSV quoting.
 */
export function escapeCsvCell(value) {
  let str = String(value ?? "");
  if (/^[\t\r\n ]*[=+\-@]|^[\t\r\n]/.test(str)) {
    str = `'${str}`;
  }
  if (/[",\r\n]/.test(str)) {
    return `"${str.replace(/"/g, '""')}"`;
  }
  return str;
}

/** Build a single W3C SSML 1.1 <phoneme alphabet="ipa" ph="..."> element. */
export function formatSsmlPhonemeTag(word, ipa) {
  return `<phoneme alphabet="ipa" ph="${escapeXml(ipa)}">${escapeXml(word)}</phoneme>`;
}

/**
 * Export a phonemized pronunciation glossary as a W3C SSML 1.1 XML document.
 * Wraps entries whose BCP-47 language differs from the root language in <lang xml:lang="...">.
 */
export function formatSsmlDocument(entries, { defaultLang = "eng-us", includeBreakMs = 250 } = {}) {
  const rootMeta = getLanguageMeta(defaultLang);
  const lines = [
    `<?xml version="1.0" encoding="UTF-8"?>`,
    `<speak version="1.1" xmlns="http://www.w3.org/2001/10/synthesis" xml:lang="${escapeXml(rootMeta.bcp47)}">`,
  ];
  const breakTag = includeBreakMs > 0 ? `<break time="${Math.round(includeBreakMs)}ms"/>` : "";

  for (let i = 0; i < (entries || []).length; i++) {
    const e = entries[i];
    const meta = getLanguageMeta(e.code || defaultLang);
    const ph = formatSsmlPhonemeTag(e.word, e.ipa);
    const wrapped = meta.bcp47 !== rootMeta.bcp47
      ? `<lang xml:lang="${escapeXml(meta.bcp47)}">${ph}</lang>`
      : ph;
    const suffix = i < entries.length - 1 && breakTag ? ` ${breakTag}` : "";
    lines.push(`  <s>${wrapped}${suffix}</s>`);
  }
  lines.push("</speak>");
  return lines.join("\n");
}

/** Export a pronunciation glossary as formula-safe CSV. */
export function formatLexiconCsv(entries) {
  const header = ["id", "word", "charsiu_code", "bcp47", "ipa", "syllables", "phonemes", "utf8_bytes", "ms", "note"];
  const rows = [header.join(",")];
  for (const e of entries || []) {
    const meta = getLanguageMeta(e.code);
    rows.push(
      [
        e.id ?? "",
        e.word ?? "",
        e.code ?? meta.code,
        meta.bcp47,
        e.ipa ?? "",
        e.syllables ?? "",
        e.phonemes ?? "",
        e.utf8Bytes ?? "",
        e.ms ?? "",
        e.note ?? "",
      ]
        .map(escapeCsvCell)
        .join(","),
    );
  }
  return rows.join("\n") + "\n";
}

/** Export a pronunciation glossary as a tab-separated TTS/CMU-style lexicon. */
export function formatLexiconTxt(entries) {
  return (entries || [])
    .map((e) => `${e.word}\t${e.ipa}\t${e.code}`)
    .join("\n") + "\n";
}

/** Export a multi-model G2P -> TTS comparison benchmark as formula-safe CSV. */
export function formatMultiModelCsv(rows) {
  const header = [
    "preset",
    "stage1_lang",
    "charsiu_ipa",
    "charsiu_uk_ipa",
    "espeak_ipa",
    "ipa_similarity_pct",
    "voice",
    "speed",
    "audio_sec",
    "rtf",
    "stage1_ms",
    "stage2_ms",
  ];
  const lines = [header.join(",")];
  for (const r of rows || []) {
    lines.push(
      [
        r.preset,
        r.lang,
        r.charsiuIpa,
        r.charsiuUkIpa ?? "",
        r.espeakIpa,
        r.similarityPct,
        r.voice,
        r.speed,
        r.durSec,
        r.rtf,
        r.stage1Ms,
        r.stage2Ms,
      ]
        .map(escapeCsvCell)
        .join(","),
    );
  }
  return lines.join("\n") + "\n";
}

/** Pretty-print structured lexicon or benchmark JSON. */
export function formatLexiconJson(payload) {
  return JSON.stringify(payload, null, 2) + "\n";
}

// ── Curated Preset Suites Across All 4 New Ladder Rungs ─────────────────────────────────────────

export const BASICS_PRESETS = Object.freeze([
  { id: "colonel", code: "eng-us", word: "colonel", label: "colonel (EN-US)", note: "Classic silent-L /r/ orthography mismatch in ASCII (1 byte/char)." },
  { id: "strasse", code: "ger", word: "Straße", label: "Straße (DE)", note: "German ß encodes as 2 UTF-8 bytes (0xC3 0x9F → IDs 198, 162)." },
  { id: "bonjour", code: "fra", word: "bonjour", label: "bonjour (FR)", note: "French nasal vowel /ɔ̃/ + postalveolar /ʒ/ + uvular /ʁ/." },
  { id: "spasibo", code: "rus", word: "спасибо", label: "спасибо (RU)", note: "Cyrillic: 7 characters expand into 14 UTF-8 bytes — zero vocabulary needed." },
  { id: "efcharisto", code: "gre", word: "ευχαριστώ", label: "ευχαριστώ (EL)", note: "Greek 2-byte UTF-8: digraph ευ maps to /ef/ before voiceless χ (/x/)." },
  { id: "arigato", code: "jpn", word: "ありがとう", label: "ありがとう (JA)", note: "Japanese Hiragana: 5 characters → 15 UTF-8 bytes (3 bytes/kana)." },
  { id: "namaste", code: "hin", word: "नमस्ते", label: "नमस्ते (HI)", note: "Devanagari abugida with virama conjunct (3 bytes per code point)." },
  { id: "marhaba", code: "ara", word: "مرحبا", label: "مرحبا (AR)", note: "Right-to-left Arabic abjad: unvocalized consonants predict short vowels." },
]);

export const CROSS_ACCENT_PRESETS = Object.freeze([
  { word: "schedule", note: "US /sk-/ vs UK /ʃ-/ split plus vowel differences." },
  { word: "tomato", note: "US /eɪ/ + alveolar flap vs UK /ɑː/." },
  { word: "ballet", note: "English final stress vs French /balɛ/ vs German." },
  { word: "garage", note: "US vs UK stress placement & final consonant." },
  { word: "vitamin", note: "US /aɪ/ vs UK /ɪ/ first-syllable split." },
  { word: "water", note: "US rhotic coda vs UK non-rhotic long vowel." },
]);

export const PRACTICAL_PRESETS = Object.freeze([
  {
    id: "medical",
    name: "Medical & Clinical Glossary",
    defaultLang: "eng-us",
    note: "High-stakes clinical terms with silent letters and Greek/Latin roots (ideal for TTS patient read-aloud).",
    raw: "anesthesia\narrhythmia\npneumonia\nphlegm\ndyspnea\nesophagus\nhemorrhage\nsciatica",
  },
  {
    id: "tech",
    name: "Tech & Open-Source Names",
    defaultLang: "eng-us",
    note: "Acronyms and developer product names that standard TTS engines frequently stumble over.",
    raw: "Kubernetes\nPostgreSQL\nPyTorch\nNginx\nOAuth\nSQLite\nUbuntu\nDebian",
  },
  {
    id: "traps",
    name: "English Spelling Traps",
    defaultLang: "eng-us",
    note: "Notorious English words whose spelling gives almost zero clue to their spoken IPA.",
    raw: "colonel\nchoir\nquay\nsubtle\nepitome\nhyperbole\ndraught\nthorough",
  },
  {
    id: "multilingual",
    name: "Multilingual Phrasebook (8 scripts)",
    defaultLang: "eng-us",
    note: "Mixed-language batch using explicit <lang>: word prefixes across Latin, Cyrillic, Greek, Kana, and Devanagari.",
    raw: "<fra>: bonjour\n<ger>: Straße\n<spa>: gracias\n<por-bz>: obrigado\n<rus>: спасибо\n<gre>: ευχαριστώ\n<jpn>: ありがとう\n<hin>: नमस्ते",
  },
]);

export const WILD_OUGH_WORDS = Object.freeze([
  "rough",
  "through",
  "though",
  "bough",
  "cough",
  "thought",
  "thorough",
  "dough",
  "tough",
]);

export const WILD_RHYME_PRESETS = Object.freeze([
  {
    id: "night",
    name: "night vs -ite / -eight",
    code: "eng-us",
    target: "night",
    candidates: ["light", "bright", "kite", "bite", "sight", "weight", "eight", "knit"],
    note: "Tests cross-spelling exact rhymes (-ight matching -ite) while rejecting visual decoys like 'weight', 'eight', and 'knit'.",
  },
  {
    id: "though",
    name: "though vs -ow / -ough",
    code: "eng-us",
    target: "though",
    candidates: ["dough", "snow", "slow", "glow", "through", "thought", "cough", "thorough"],
    note: "Compares '-ough' rhymes ('though', 'dough') and '-ow' cross-spelling rhymes ('snow', 'slow') against divergent '-ough' spellings.",
  },
  {
    id: "station",
    name: "station vs -ation / -ocean",
    code: "eng-us",
    target: "station",
    candidates: ["nation", "creation", "patience", "ocean", "motion", "passion", "ration", "status"],
    note: "Multi-syllable rhyme-tail ranking comparing stressed '-eɪʃən' endings against near/slant rhymes ('ocean', 'motion', 'passion').",
  },
]);

export const WILD_FALSE_FRIENDS = Object.freeze([
  {
    id: "gift",
    label: "gift (EN vs DE)",
    note: "Identical 4 ASCII bytes — 'present' in English (/ɡɪft/), 'poison' in German.",
    items: [
      { code: "eng-us", word: "gift" },
      { code: "ger", word: "Gift" },
    ],
  },
  {
    id: "pain",
    label: "pain (EN vs FR)",
    note: "English 'ache' (/peɪn/) vs French 'bread' (/pɛ̃/) — diphthong vs nasal vowel.",
    items: [
      { code: "eng-us", word: "pain" },
      { code: "fra", word: "pain" },
    ],
  },
  {
    id: "chat",
    label: "chat (EN vs FR)",
    note: "English affricate /tʃæt/ vs French fricative + silent-t /ʃa/ ('cat').",
    items: [
      { code: "eng-us", word: "chat" },
      { code: "fra", word: "chat" },
    ],
  },
  {
    id: "station",
    label: "station (EN · FR · DE)",
    note: "International cognate across three European languages with completely different suffix phonology.",
    items: [
      { code: "eng-us", word: "station" },
      { code: "fra", word: "station" },
      { code: "ger", word: "Station" },
    ],
  },
  {
    id: "radio-scripts",
    label: "radio across 5 scripts",
    note: "International loanword across Latin, Cyrillic (радио), Greek (ράδιο), Japanese Katakana (ラジオ), and Hindi (रेडियो).",
    items: [
      { code: "eng-us", word: "radio" },
      { code: "spa", word: "radio" },
      { code: "rus", word: "радио" },
      { code: "gre", word: "ράδιο" },
      { code: "jpn", word: "ラジオ" },
      { code: "hin", word: "रेडियो" },
    ],
  },
]);

export const WILD_STRESS_GROUPS = Object.freeze([
  {
    id: "photo-family",
    name: "Derivational stress jump (photograph family)",
    code: "eng-us",
    words: ["photograph", "photography", "photographic"],
    note: "Watch primary stress ˈ migrate across syllables as suffixes attach: PHO-tograph → pho-TOG-raphy → photo-GRAPH-ic.",
  },
  {
    id: "economy-family",
    name: "Stress shift (economy family)",
    code: "eng-us",
    words: ["economy", "economic", "economical"],
    note: "Suffixes pull primary stress rightward while changing unstressed vowels to schwa /ə/.",
  },
  {
    id: "homographs",
    name: "Context-free homographs (honest limitation)",
    code: "eng-us",
    words: ["record", "present", "permit", "desert", "contract", "object"],
    note: "Honest limitation: because CharsiuG2P runs on isolated words without sentence syntax, each noun/verb homograph receives only one canonical stress prediction.",
  },
]);

export const MULTI_MODEL_PRESETS = Object.freeze([
  {
    id: "classics",
    name: "Tricky English Classics",
    lang: "eng-us",
    text: "The colonel walked through a thorough choir rehearsal.",
    note: "Compares CharsiuG2P neural IPA (US & UK) against KittenTTS Nano's built-in eSpeak-NG phonemizer and real 24 kHz speech.",
  },
  {
    id: "ough",
    name: "-ough Gauntlet",
    lang: "eng-us",
    text: "Though the rough cough was tough, we pushed through.",
    note: "Five distinct pronunciations of the same four-letter '-ough' sequence in one spoken sentence.",
  },
  {
    id: "loanwords",
    name: "Loanwords in English",
    lang: "eng-us",
    text: "A ballet chef ordered espresso, croissant, and quinoa.",
    note: "French, Italian, and Quechua loanwords adapted into English speech synthesis.",
  },
  {
    id: "accents",
    name: "US vs UK Accent Split",
    lang: "eng-uk",
    text: "Schedule a vitamin tomato laboratory tutorial.",
    note: "Stage 1 predicts British (<eng-uk>) vs American (<eng-us>) IPA side-by-side while Stage 2 speaks via KittenTTS en-us.",
  },
  {
    id: "medical",
    name: "Clinical Terms",
    lang: "eng-us",
    text: "Pneumonia and arrhythmia require careful anesthesia.",
    note: "Greek/Latin clinical vocabulary showing neural G2P vs rule-based TTS alignment.",
  },
]);
