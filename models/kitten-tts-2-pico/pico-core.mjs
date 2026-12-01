// Pure, zero-DOM core for Kitten TTS 2 Pico (KittenML/kitten-tts-2-pico, Apache-2.0).
// Implements English text normalization (numbers, currency, time, ordinals, units, acronyms),
// Misaki US G2P lookup & fallback, IPA token mapping, ZIP64-aware NumPy .npz/.npy parsing,
// 24 kHz WAV encoding, 24->16 kHz resampling, spectral centroid & clipping DSP, A/B timbre
// comparison, dialogue script parsing & timeline stitching, SRT/OWASP-CSV export, and WER diff.

export const HF_MODEL_ID = "KittenML/kitten-tts-2-pico";
export const MODEL_COMMIT = "a5632deac7d92f6178db814d933eba746a97f2dc";
export const MODEL_LICENSE = "apache-2.0";
export const MODEL_TASK = "text-to-speech";
export const MODEL_BACKEND = "wasm";
export const MODEL_RUNTIME = "onnxruntime-web";
export const MODEL_DTYPE = "int8";
export const MODEL_PARAMS = "7.2M";

// Exact Hugging Face ?blobs=true byte totals for the English CPU WASM int8 bundle:
//   kitten_tts_2_pico_en.onnx (7,953,526 B) + voices_en.npz (2,089,952 B)
//   + g2p/cmu_misaki_us.json (3,418,388 B) + vocab.json (1,313 B) = 13,463,179 B (13.46 MB).
export const MODEL_FILE_BYTES = Object.freeze({
  onnx: 7_953_526,
  voices: 2_089_952,
  g2p: 3_418_388,
  vocab: 1_313,
});
export const MODEL_SIZE_BYTES =
  MODEL_FILE_BYTES.onnx +
  MODEL_FILE_BYTES.voices +
  MODEL_FILE_BYTES.g2p +
  MODEL_FILE_BYTES.vocab;
export const MODEL_SIZE_MB = 13.46;
export const CATALOG_SIZE_MB = 13.5;

export const MODEL_FILES = Object.freeze({
  onnx: "kitten_tts_2_pico_en.onnx",
  voices: "voices_en.npz",
  g2p: "g2p/cmu_misaki_us.json",
  vocab: "vocab.json",
});

export const SAMPLE_RATE = 24000;
export const ASR_SAMPLE_RATE = 16000;
export const TRIM_TAIL_SAMPLES = 3600;
export const MAX_CHUNK_LEN = 320;
export const MIN_SPEED = 0.6;
export const MAX_SPEED = 1.6;
export const DEFAULT_SPEED = 1.0;

// Stage 2 multi-model verification partner (reuses ../moonshine-tiny/worker.js with zero duplication).
export const MOONSHINE_UPSTREAM_ID = "UsefulSensors/moonshine-tiny";
export const MOONSHINE_MODEL_ID = "onnx-community/moonshine-tiny-ONNX";
export const MOONSHINE_DTYPE = "q8";
export const MOONSHINE_LICENSE = "mit";
export const MOONSHINE_SIZE_BYTES = 28_180_947;
export const MOONSHINE_SIZE_MB = 28.18;
export const COMBINED_SIZE_MB = Number((MODEL_SIZE_MB + MOONSHINE_SIZE_MB).toFixed(1));

export const PICO_VOICES = Object.freeze([
  Object.freeze({
    key: "eleanor",
    label: "Eleanor",
    gender: "Female",
    description: "Somber historian",
    timbreHint: "Clear, measured editorial narrator",
  }),
  Object.freeze({
    key: "edith",
    label: "Edith",
    gender: "Female",
    description: "Elderly grandmother soft",
    timbreHint: "Warm, gentle storyteller cadence",
  }),
  Object.freeze({
    key: "otis",
    label: "Otis",
    gender: "Male",
    description: "Rumbling blues musician",
    timbreHint: "Deep baritone warmth and weight",
  }),
  Object.freeze({
    key: "frank",
    label: "Frank",
    gender: "Male",
    description: "Grizzled war veteran gravelly",
    timbreHint: "Gravelly, textured dramatic presence",
  }),
]);

export const OVERVIEW_PRESETS = Object.freeze([
  Object.freeze({
    id: "intro",
    label: "Studio intro",
    text: "Kitten TTS Two Pico packs a seven point two million parameter voice synthesizer into thirteen point five megabytes right inside your browser.",
  }),
  Object.freeze({
    id: "numbers",
    label: "Numbers & units",
    text: "Dr. Patel tested 3 takes at 24 kHz for $14.50, achieving 98.5% clarity in under 420 ms on local CPU WASM.",
  }),
  Object.freeze({
    id: "noir",
    label: "Harbor story",
    text: "Lights up on Pier Four at dawn. Nobody heard the fog bell ring twice — yet the brass lantern still burned.",
  }),
  Object.freeze({
    id: "crisp",
    label: "Crisp cadence",
    text: "Four distinct English voices synthesize clean 24 kHz speech offline with zero cloud API keys or per-character billing.",
  }),
]);

export const COMPARISON_PRESETS = Object.freeze([
  Object.freeze({
    id: "eleanor-vs-otis",
    label: "Eleanor vs Otis (1.00×)",
    text: "Across the quiet harbor, clear acoustic telemetry reveals how vocal timbre shifts between speakers.",
    voiceA: "eleanor",
    speedA: 1.0,
    voiceB: "otis",
    speedB: 1.0,
  }),
  Object.freeze({
    id: "edith-vs-frank",
    label: "Edith vs Frank (1.00×)",
    text: "Every brass gear inside the workshop still kept steady time after forty winters by the coast.",
    voiceA: "edith",
    speedA: 1.0,
    voiceB: "frank",
    speedB: 1.0,
  }),
  Object.freeze({
    id: "eleanor-rate-sweep",
    label: "Eleanor 0.80× vs 1.30×",
    text: "Speaking rate adjusts phoneme duration directly inside the neural prosody predictor without pitch chipmunking.",
    voiceA: "eleanor",
    speedA: 0.8,
    voiceB: "eleanor",
    speedB: 1.3,
  }),
  Object.freeze({
    id: "otis-rate-sweep",
    label: "Otis 0.85× vs 1.25×",
    text: "Hold steady on channel four; the local browser model finishes synthesis faster than real time.",
    voiceA: "otis",
    speedA: 0.85,
    voiceB: "otis",
    speedB: 1.25,
  }),
]);

export const DIALOGUE_PRESETS = Object.freeze([
  Object.freeze({
    id: "harbor-dispatch",
    label: "Harbor Radio Dispatch (4 lines)",
    gapSec: 0.35,
    script: [
      "Eleanor [1.00x]: Good evening from Pier Four. The tide chart reads 4.2 meters and visibility is holding steady.",
      "Otis [0.95x]: Copy that, Eleanor. Ferry number 12 just cleared the outer breakwater with zero delay.",
      "Edith [1.02x]: Tell the crew the warm tea kettle is already whistling inside the harbor watch house.",
      "Frank [0.96x]: Understood. Logging final arrival at 21:15 local time — shutting down the beacon relay now.",
    ].join("\n"),
  }),
  Object.freeze({
    id: "clockmaker-chapter",
    label: "Clockmaker Audiobook (4 lines)",
    gapSec: 0.45,
    script: [
      "Edith [0.96x]: By October, the old clockmaker's ledger held more curious stories than broken springs.",
      "Eleanor [1.00x]: Look closely at the brass escapement; every tiny tooth carries a date from 1894.",
      "Frank [0.94x]: Time never actually goes missing, my friend. People simply misplace their patience.",
      "Otis [1.04x]: And right on the stroke of midnight, all four pendulum clocks chimed together in harmony.",
    ].join("\n"),
  }),
  Object.freeze({
    id: "podcast-brief",
    label: "Local AI Podcast (5 lines)",
    gapSec: 0.3,
    script: [
      "Eleanor [1.02x]: Welcome back to Local First Radio. Today we are testing a 13.5 MB voice model in the browser.",
      "Otis [1.00x]: No GPU required — just CPU WASM running an int8 ONNX graph at 24 kHz mono.",
      "Edith [1.00x]: That means audiobooks, screen-reader previews, and private notes never leave your laptop.",
      "Frank [0.98x]: Even better, each line renders off the main thread so you can pause, edit, or export anytime.",
      "Eleanor [1.04x]: Let's export the stitched master WAV, SRT captions, and CSV telemetry ledger right now.",
    ].join("\n"),
  }),
]);

export const STRESS_SUITE_CASES = Object.freeze([
  Object.freeze({
    id: "numbers-currency",
    label: "1 · Numbers, Currency & Decimals",
    category: "Numeric expansion",
    text: "Dr. Chen paid $1,420.50 for 3.75 kg of acoustic foam at 98.6% purity on 1st May.",
  }),
  Object.freeze({
    id: "acronyms-tech",
    label: "2 · Tech Acronyms & Initialisms",
    category: "Acronym G2P",
    text: "The CPU runs WASM and ONNX at 24 kHz while the API streams JSON over HTTPS.",
  }),
  Object.freeze({
    id: "punctuation-cadence",
    label: "3 · Punctuation & Em-Dash Cadence",
    category: "Prosodic pauses",
    text: "Wait — did you hear that? Stop! Listen closely: three faint bells... then complete silence.",
  }),
  Object.freeze({
    id: "mixed-clauses",
    label: "4 · Mixed Clauses, Titles & Times",
    category: "Multi-clause flow",
    text: "At 14:30, Ms. Alvarez checked 2nd-stage RTF vs. peak gain — e.g., 0.25x real time in 13.5 MB.",
  }),
  Object.freeze({
    id: "sibilants-plosives",
    label: "5 · Sibilants, Plosives & Clipping",
    category: "Acoustic peak test",
    text: "Six crisp studio speakers swiftly test sharp sibilants, plosive bursts, and brisk pacing!",
  }),
]);

export const ROUNDTRIP_PRESETS = Object.freeze([
  Object.freeze({
    id: "clear-local",
    label: "Browser speech check",
    text: "Local speech synthesis runs directly in your browser without sending audio to a remote server.",
    voice: "eleanor",
    speed: 1.0,
  }),
  Object.freeze({
    id: "numbers-verify",
    label: "Numbers & dates check",
    text: "Flight forty two departs at nine thirty with twenty four passengers on board.",
    voice: "otis",
    speed: 0.98,
  }),
  Object.freeze({
    id: "story-verify",
    label: "Narrative sentence",
    text: "The lantern on the stone pier flickered twice before the morning ferry arrived.",
    voice: "edith",
    speed: 1.0,
  }),
  Object.freeze({
    id: "tech-verify",
    label: "Acronym & tech check",
    text: "Our local API exports clean audio files and verifies every spoken word automatically.",
    voice: "frank",
    speed: 0.96,
  }),
]);

export function clamp(value, min, max) {
  const n = Number(value);
  if (!Number.isFinite(n)) return min;
  return Math.max(min, Math.min(max, n));
}

export function getPicoVoice(key) {
  const norm = String(key || "").trim().toLowerCase();
  return (
    PICO_VOICES.find((v) => v.key === norm || v.label.toLowerCase() === norm) || PICO_VOICES[0]
  );
}

// ── 1. English Text Normalization (Numbers, Currency, Time, Ordinals, Units, Acronyms) ──

const ONES = [
  "", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
  "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
  "seventeen", "eighteen", "nineteen",
];
const TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"];
const SCALES = ["", "thousand", "million", "billion", "trillion"];

const ORDINAL_ONES = {
  1: "first", 2: "second", 3: "third", 4: "fourth", 5: "fifth",
  6: "sixth", 7: "seventh", 8: "eighth", 9: "ninth", 10: "tenth",
  11: "eleventh", 12: "twelfth", 13: "thirteenth", 14: "fourteenth", 15: "fifteenth",
  16: "sixteenth", 17: "seventeenth", 18: "eighteenth", 19: "nineteenth",
};
const ORDINAL_TENS = {
  20: "twentieth", 30: "thirtieth", 40: "fortieth", 50: "fiftieth",
  60: "sixtieth", 70: "seventieth", 80: "eightieth", 90: "ninetieth",
};

function threeDigitsToWords(n) {
  if (n === 0) return "";
  const parts = [];
  const hundreds = Math.floor(n / 100);
  const rem = n % 100;
  if (hundreds) parts.push(`${ONES[hundreds]} hundred`);
  if (rem > 0 && rem < 20) parts.push(ONES[rem]);
  else if (rem >= 20) {
    const t = TENS[Math.floor(rem / 10)];
    const o = ONES[rem % 10];
    parts.push(o ? `${t} ${o}` : t);
  }
  return parts.join(" ");
}

export function numberToWords(value) {
  let n = Math.trunc(Number(value));
  if (!Number.isFinite(n)) return String(value);
  if (n === 0) return "zero";
  if (n < 0) return `negative ${numberToWords(-n)}`;
  const parts = [];
  for (let i = 0; i < SCALES.length && n > 0; i++) {
    const chunk = n % 1000;
    if (chunk) {
      const w = threeDigitsToWords(chunk);
      parts.push(SCALES[i] ? `${w} ${SCALES[i]}` : w);
    }
    n = Math.floor(n / 1000);
  }
  return parts.reverse().join(" ");
}

export function ordinalToWords(value) {
  const n = Math.trunc(Number(value));
  if (!Number.isFinite(n) || n <= 0) return numberToWords(value);
  if (ORDINAL_ONES[n]) return ORDINAL_ONES[n];
  if (ORDINAL_TENS[n]) return ORDINAL_TENS[n];
  if (n < 100) {
    const tens = Math.floor(n / 10) * 10;
    const rem = n % 10;
    return `${TENS[tens / 10]} ${ORDINAL_ONES[rem]}`;
  }
  const base = numberToWords(n);
  if (base.endsWith("y")) return `${base.slice(0, -1)}ieth`;
  if (base.endsWith("one")) return `${base.slice(0, -3)}first`;
  if (base.endsWith("two")) return `${base.slice(0, -3)}second`;
  if (base.endsWith("three")) return `${base.slice(0, -5)}third`;
  if (base.endsWith("five")) return `${base.slice(0, -4)}fifth`;
  if (base.endsWith("eight")) return `${base}h`;
  if (base.endsWith("nine")) return `${base.slice(0, -1)}th`;
  if (base.endsWith("twelve")) return `${base.slice(0, -2)}fth`;
  return `${base}th`;
}

function decimalStringToWords(raw) {
  const neg = raw.startsWith("-");
  const clean = neg ? raw.slice(1) : raw;
  const [intPart, decPart] = clean.split(".");
  const intWords = intPart ? numberToWords(Number(intPart)) : "zero";
  if (decPart === undefined) return neg ? `negative ${intWords}` : intWords;
  const digitWords = [...decPart]
    .map((d) => (d === "0" ? "zero" : ONES[Number(d)] || d))
    .join(" ");
  const joined = `${intWords} point ${digitWords}`;
  return neg ? `negative ${joined}` : joined;
}

const LETTER_SPOKEN = Object.freeze({
  A: "A", B: "bee", C: "see", D: "dee", E: "ee", F: "ef", G: "jee",
  H: "aitch", I: "eye", J: "jay", K: "kay", L: "el", M: "em", N: "en",
  O: "oh", P: "pee", Q: "cue", R: "are", S: "ess", T: "tee", U: "you",
  V: "vee", W: "double you", X: "ex", Y: "why", Z: "zee",
});

// Explicit pronunciations for common technical acronyms/initialisms encountered in browser AI text.
const ACRONYM_EXPANSIONS = Object.freeze({
  API: "A P I",
  ASR: "A S R",
  CPU: "C P U",
  CSV: "C S V",
  DNS: "D N S",
  GPU: "G P U",
  HTML: "H T M L",
  HTTP: "H T T P",
  HTTPS: "H T T P S",
  IPA: "I P A",
  JSON: "jason",
  LLM: "L L M",
  NLP: "N L P",
  ONNX: "onyx",
  OWASP: "oh wasp",
  PCM: "P C M",
  PDF: "P D F",
  RMS: "R M S",
  RTF: "R T F",
  SNR: "S N R",
  SQL: "sequel",
  SRT: "S R T",
  TTS: "T T S",
  URL: "U R L",
  USA: "U S A",
  VAD: "V A D",
  WASM: "wasm",
  WAV: "wave",
});

const ABBREV_REPLACEMENTS = [
  [/\bDr\./gi, "Doctor"],
  [/\bProf\./gi, "Professor"],
  [/\bMr\./gi, "Mister"],
  [/\bMrs\./gi, "Missus"],
  [/\bMs\./gi, "Miz"],
  [/\bSt\./gi, "Saint"],
  [/\bvs\./gi, "versus"],
  [/\betc\./gi, "etcetera"],
  [/\be\.g\.,?/gi, "for example,"],
  [/\bi\.e\.,?/gi, "that is,"],
];

/**
 * Normalize English text for Kitten TTS 2 Pico (Misaki US G2P): expands titles, currency,
 * times, percentages, units, ordinals, decimals, integers, and technical acronyms while
 * preserving prosodic punctuation (`; : , . ! ? — …`).
 */
export function normalizeEnglishForPico(raw) {
  let text = String(raw ?? "")
    .normalize("NFKC")
    .replace(/[\u2018\u2019]/g, "'")
    .replace(/[\u201C\u201D]/g, '"')
    .replace(/\u2013/g, " — ")
    .replace(/\s+--\s+/g, " — ")
    .replace(/\s+/g, " ")
    .trim();
  if (!text) return "";

  for (const [re, rep] of ABBREV_REPLACEMENTS) {
    text = text.replace(re, rep);
  }

  // Currency: $1,420.50 or $14.50 or $120
  text = text.replace(/\$(\d+(?:,\d{3})*)(?:\.(\d{1,2}))?\b/g, (_, whole, cents) => {
    const w = Number(whole.replace(/,/g, ""));
    const unit = w === 1 ? "dollar" : "dollars";
    if (!cents) return `${numberToWords(w)} ${unit}`;
    const c = Number(cents.padEnd(2, "0"));
    if (c === 0) return `${numberToWords(w)} ${unit}`;
    const cUnit = c === 1 ? "cent" : "cents";
    return `${numberToWords(w)} ${unit} and ${numberToWords(c)} ${cUnit}`;
  });

  // 24-hour or 12-hour clock times: 14:30 -> fourteen thirty, 9:05 -> nine oh five
  text = text.replace(/\b([01]?\d|2[0-3]):([0-5]\d)\b/g, (_, hh, mm) => {
    const h = Number(hh);
    const m = Number(mm);
    const hWord = numberToWords(h);
    if (m === 0) return `${hWord} hundred`;
    if (m < 10) return `${hWord} oh ${numberToWords(m)}`;
    return `${hWord} ${numberToWords(m)}`;
  });

  // Speed multipliers like 0.25x or 1.25×
  text = text.replace(/\b(\d+(?:\.\d+)?)[x×]\b/g, (_, num) => `${decimalStringToWords(num)} times`);

  // Common acoustic/data units paired with numbers
  text = text.replace(/\b(\d+(?:\.\d+)?)\s*kHz\b/gi, (_, num) => `${decimalStringToWords(num)} kilohertz`);
  text = text.replace(/\b(\d+(?:\.\d+)?)\s*Hz\b/gi, (_, num) => `${decimalStringToWords(num)} hertz`);
  text = text.replace(/\b(\d+(?:\.\d+)?)\s*MB\b/g, (_, num) => `${decimalStringToWords(num)} megabytes`);
  text = text.replace(/\b(\d+(?:\.\d+)?)\s*ms\b/g, (_, num) => `${decimalStringToWords(num)} milliseconds`);
  text = text.replace(/\b(\d+(?:\.\d+)?)\s*kg\b/gi, (_, num) => `${decimalStringToWords(num)} kilograms`);
  text = text.replace(/\b(\d+(?:\.\d+)?)\s*dB\b/gi, (_, num) => `${decimalStringToWords(num)} decibels`);

  // Percentages: 98.6% or 15%
  text = text.replace(/(-?\d+(?:\.\d+)?)%/g, (_, num) => `${decimalStringToWords(num)} percent`);

  // Ordinals: 1st, 2nd, 3rd, 4th, 21st
  text = text.replace(/\b(\d+)(?:st|nd|rd|th)\b/gi, (_, num) => ordinalToWords(Number(num)));

  // Decimals: 3.75 or 13.5
  text = text.replace(/\b(-?\d+\.\d+)\b/g, (_, num) => decimalStringToWords(num));

  // Comma-grouped integers: 24,000 or 1,420
  text = text.replace(/\b(\d{1,3}(?:,\d{3})+)\b/g, (_, num) =>
    numberToWords(Number(num.replace(/,/g, "")))
  );

  // Plain integers up to 12 digits (including 4-digit years like 1894 -> eighteen ninety four)
  text = text.replace(/\b(\d{1,12})\b/g, (_, num) => {
    const n = Number(num);
    if (num.length === 4 && n >= 1100 && n <= 1999) {
      const hi = Math.floor(n / 100);
      const lo = n % 100;
      if (lo === 0) return `${numberToWords(hi)} hundred`;
      if (lo < 10) return `${numberToWords(hi)} oh ${numberToWords(lo)}`;
      return `${numberToWords(hi)} ${numberToWords(lo)}`;
    }
    return numberToWords(n);
  });

  // Expand known uppercase acronyms while leaving ordinary capitalized words untouched
  text = text.replace(/\b([A-Z]{2,6})\b/g, (word) => {
    if (ACRONYM_EXPANSIONS[word]) return ACRONYM_EXPANSIONS[word];
    return word;
  });

  // Convert standalone single-letter tokens produced by initialisms (except "A" and "I")
  text = text.replace(/\b([B-HJ-Z])\b/g, (_, ch) => LETTER_SPOKEN[ch] || ch);

  return text.replace(/\s+/g, " ").trim();
}

export function splitTextForPico(text, maxLen = MAX_CHUNK_LEN) {
  const s = String(text ?? "").replace(/\s+/g, " ").trim();
  if (!s) return [];
  const rawSentences = s.match(/[^.!?]+[.!?]*/g) || [s];
  const chunks = [];
  for (const part of rawSentences) {
    const clean = part.trim();
    if (!clean) continue;
    const punctuated = /[.!?,;:]$/.test(clean) ? clean : `${clean}.`;
    if (punctuated.length <= maxLen) {
      chunks.push(punctuated);
      continue;
    }
    const words = punctuated.split(/\s+/);
    let buf = "";
    for (const w of words) {
      if (!buf) buf = w;
      else if (buf.length + 1 + w.length <= maxLen) buf += ` ${w}`;
      else {
        chunks.push(/[.!?,;:]$/.test(buf) ? buf : `${buf},`);
        buf = w;
      }
    }
    if (buf) chunks.push(/[.!?,;:]$/.test(buf) ? buf : `${buf}.`);
  }
  return chunks;
}

// ── 2. Misaki US G2P Dictionary Lookup, Fallback & Vocab Tokenization ──

export function fallbackWordToMisaki(word) {
  const lower = String(word || "").toLowerCase().replace(/[^a-z]/g, "");
  if (!lower) return "";
  const DIGRAPHS = [
    ["tion", "ʃən"], ["sion", "ʒən"], ["igh", "I"], ["tch", "ʧ"], ["ch", "ʧ"],
    ["sh", "ʃ"], ["th", "θ"], ["ph", "f"], ["wh", "w"], ["ck", "k"],
    ["ng", "ŋ"], ["qu", "kw"], ["ee", "i"], ["ea", "i"], ["oo", "u"],
    ["ou", "W"], ["ow", "O"], ["ai", "A"], ["ay", "A"], ["oi", "Y"], ["oy", "Y"],
  ];
  const SINGLE = {
    a: "æ", b: "b", c: "k", d: "d", e: "ɛ", f: "f", g: "ɡ", h: "h",
    i: "ɪ", j: "ʤ", k: "k", l: "l", m: "m", n: "n", o: "ɑ", p: "p",
    q: "k", r: "ɹ", s: "s", t: "t", u: "ʌ", v: "v", w: "w", x: "ks",
    y: "j", z: "z",
  };
  let out = "";
  let i = 0;
  while (i < lower.length) {
    let matched = false;
    for (const [pat, rep] of DIGRAPHS) {
      if (lower.startsWith(pat, i)) {
        out += rep;
        i += pat.length;
        matched = true;
        break;
      }
    }
    if (!matched) {
      out += SINGLE[lower[i]] || "";
      i += 1;
    }
  }
  return out;
}

function lookupMisakiWord(word, dict) {
  if (!dict) return null;
  const lower = word.toLowerCase();
  if (dict[lower]) return { ipa: dict[lower], source: "cmu" };
  if (lower.includes("-")) {
    const parts = lower.split("-").filter(Boolean);
    const mapped = parts.map((p) => dict[p] || fallbackWordToMisaki(p));
    return { ipa: mapped.join(" "), source: "hyphen" };
  }
  if (lower.endsWith("'s") && dict[lower.slice(0, -2)]) {
    return { ipa: `${dict[lower.slice(0, -2)]}z`, source: "suffix" };
  }
  if (lower.endsWith("s") && lower.length > 3 && dict[lower.slice(0, -1)]) {
    return { ipa: `${dict[lower.slice(0, -1)]}z`, source: "suffix" };
  }
  if (lower.endsWith("ed") && lower.length > 4 && dict[lower.slice(0, -2)]) {
    return { ipa: `${dict[lower.slice(0, -2)]}d`, source: "suffix" };
  }
  if (lower.endsWith("ing") && lower.length > 5 && dict[lower.slice(0, -3)]) {
    return { ipa: `${dict[lower.slice(0, -3)]}ɪŋ`, source: "suffix" };
  }
  return null;
}

/**
 * Convert English text to Misaki US IPA phonemes using `g2p/cmu_misaki_us.json`, tracking
 * dictionary hits, morphological suffix rules, and rule-based OOV fallbacks.
 */
export function textToMisakiIpa(text, cmuDict) {
  const tokens = String(text ?? "").match(/[A-Za-z]+(?:[-'][A-Za-z]+)*|[^\sA-Za-z]+/g) || [];
  const ipaParts = [];
  const oov = [];
  const wordTrace = [];

  for (const tok of tokens) {
    if (/^[A-Za-z]/.test(tok)) {
      const hit = lookupMisakiWord(tok, cmuDict);
      if (hit) {
        ipaParts.push(hit.ipa);
        wordTrace.push({ word: tok, ipa: hit.ipa, source: hit.source });
      } else {
        oov.push(tok);
        const fb = fallbackWordToMisaki(tok);
        if (fb) ipaParts.push(fb);
        wordTrace.push({ word: tok, ipa: fb, source: "fallback" });
      }
    } else {
      ipaParts.push(tok);
    }
  }

  const ipa = ipaParts
    .join(" ")
    .replace(/\s+([,.;:!?])/g, "$1")
    .replace(/([(“"])\s+/g, "$1")
    .replace(/\s+/g, " ")
    .trim();
  return { ipa, oov, wordTrace };
}

export function ipaToPicoTokenIds(ipa, vocab) {
  const ids = [0];
  const mapped = [];
  const skipped = [];
  for (const ch of String(ipa ?? "")) {
    const idx = vocab?.[ch];
    if (idx !== undefined) {
      ids.push(idx);
      mapped.push({ char: ch, id: idx });
    } else {
      skipped.push(ch);
    }
  }
  ids.push(0);
  const tensorData = new BigInt64Array(ids.length);
  for (let i = 0; i < ids.length; i++) tensorData[i] = BigInt(ids[i]);
  return { ids, tensorData, mapped, skipped };
}

// ── 3. Pure-JS NumPy .npy & ZIP64-aware .npz Parser (for voices_en.npz) ──

export function parseNpy(input) {
  const bytes = input instanceof Uint8Array ? input : new Uint8Array(input);
  if (bytes.byteLength < 10) throw new Error("NPY buffer too short");
  if (
    bytes[0] !== 0x93 || bytes[1] !== 0x4e || bytes[2] !== 0x55 ||
    bytes[3] !== 0x4d || bytes[4] !== 0x50 || bytes[5] !== 0x59
  ) {
    throw new Error("Invalid NPY magic header");
  }
  const major = bytes[6];
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let headerLen;
  let headerOffset;
  if (major === 1) {
    headerLen = dv.getUint16(8, true);
    headerOffset = 10;
  } else if (major === 2 || major === 3) {
    if (bytes.byteLength < 12) throw new Error("NPY v2/v3 buffer too short");
    headerLen = dv.getUint32(8, true);
    headerOffset = 12;
  } else {
    throw new Error(`Unsupported NPY major version: ${major}`);
  }
  const dataOffset = headerOffset + headerLen;
  if (dataOffset > bytes.byteLength) throw new Error("NPY header length exceeds buffer");

  const headerText = new TextDecoder("latin1")
    .decode(bytes.subarray(headerOffset, dataOffset))
    .trim();
  const descrMatch = headerText.match(/'descr'\s*:\s*'([^']+)'/);
  const shapeMatch = headerText.match(/'shape'\s*:\s*\(([^)]*)\)/);
  if (!descrMatch || !shapeMatch) throw new Error(`Malformed NPY header: ${headerText}`);
  const descr = descrMatch[1];
  const shape = shapeMatch[1]
    .split(",")
    .map((s) => s.trim())
    .filter(Boolean)
    .map((s) => Number(s));
  const elemCount = shape.reduce((a, d) => a * d, 1);
  const rawPayload = bytes.subarray(dataOffset);
  let data;
  if (descr === "<f4" || descr === "|f4") {
    const byteLen = elemCount * 4;
    if (rawPayload.byteLength < byteLen) throw new Error("Truncated NPY <f4 payload");
    const aligned = new Uint8Array(byteLen);
    aligned.set(rawPayload.subarray(0, byteLen));
    data = new Float32Array(aligned.buffer);
  } else if (descr === "<f8") {
    const byteLen = elemCount * 8;
    if (rawPayload.byteLength < byteLen) throw new Error("Truncated NPY <f8 payload");
    const aligned = new Uint8Array(byteLen);
    aligned.set(rawPayload.subarray(0, byteLen));
    data = new Float32Array(new Float64Array(aligned.buffer));
  } else {
    throw new Error(`Unsupported NPY dtype: ${descr}`);
  }
  return {
    shape,
    rows: shape.length >= 2 ? shape[0] : 1,
    cols: shape.length >= 2 ? shape[1] : (shape[0] ?? 0),
    descr,
    data,
  };
}

async function inflateRaw(compressed) {
  if (typeof DecompressionStream === "undefined") {
    throw new Error("DecompressionStream('deflate-raw') is unavailable for compressed NPZ");
  }
  const stream = new Blob([compressed]).stream().pipeThrough(new DecompressionStream("deflate-raw"));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

/**
 * Parse a NumPy `.npz` ZIP archive (supporting standard ZIP, ZIP64 extra fields, stored
 * method 0, and deflate method 8) into `{ [voiceKey]: { shape, rows, cols, data } }`.
 */
export async function parseNpz(input) {
  const bytes = input instanceof Uint8Array ? input : new Uint8Array(input);
  if (bytes.byteLength < 22) throw new Error("NPZ archive too short");
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let eocdOff = -1;
  const minOff = Math.max(0, bytes.byteLength - 65557);
  for (let i = bytes.byteLength - 22; i >= minOff; i--) {
    if (dv.getUint32(i, true) === 0x06054b50) {
      eocdOff = i;
      break;
    }
  }
  if (eocdOff < 0) throw new Error("NPZ missing ZIP EOCD");
  let entryCount = dv.getUint16(eocdOff + 10, true);
  let cdOffset = dv.getUint32(eocdOff + 16, true);
  if ((entryCount === 0xffff || cdOffset === 0xffffffff) && eocdOff >= 20) {
    const locOff = eocdOff - 20;
    if (dv.getUint32(locOff, true) === 0x07064b50) {
      const zip64Off = Number(dv.getBigUint64(locOff + 8, true));
      if (dv.getUint32(zip64Off, true) === 0x06064b50) {
        entryCount = Number(dv.getBigUint64(zip64Off + 32, true));
        cdOffset = Number(dv.getBigUint64(zip64Off + 48, true));
      }
    }
  }
  const arrays = {};
  const td = new TextDecoder("utf-8");
  let off = cdOffset;
  for (let i = 0; i < entryCount; i++) {
    if (dv.getUint32(off, true) !== 0x02014b50) throw new Error(`Corrupt ZIP CD at ${i}`);
    const method = dv.getUint16(off + 10, true);
    let compSize = dv.getUint32(off + 20, true);
    let uncompSize = dv.getUint32(off + 24, true);
    const nameLen = dv.getUint16(off + 28, true);
    const extraLen = dv.getUint16(off + 30, true);
    const commentLen = dv.getUint16(off + 32, true);
    let localOff = dv.getUint32(off + 42, true);
    const fileName = td.decode(bytes.subarray(off + 46, off + 46 + nameLen));
    let eo = off + 46 + nameLen;
    const extraEnd = eo + extraLen;
    while (eo + 4 <= extraEnd) {
      const eid = dv.getUint16(eo, true);
      const elen = dv.getUint16(eo + 2, true);
      if (eid === 0x0001) {
        let p = eo + 4;
        if (uncompSize === 0xffffffff && p + 8 <= eo + 4 + elen) {
          uncompSize = Number(dv.getBigUint64(p, true));
          p += 8;
        }
        if (compSize === 0xffffffff && p + 8 <= eo + 4 + elen) {
          compSize = Number(dv.getBigUint64(p, true));
          p += 8;
        }
        if (localOff === 0xffffffff && p + 8 <= eo + 4 + elen) {
          localOff = Number(dv.getBigUint64(p, true));
          p += 8;
        }
      }
      eo += 4 + elen;
    }
    off += 46 + nameLen + extraLen + commentLen;
    if (!fileName.endsWith(".npy")) continue;
    const lNameLen = dv.getUint16(localOff + 26, true);
    const lExtraLen = dv.getUint16(localOff + 28, true);
    const dataOff = localOff + 30 + lNameLen + lExtraLen;
    const rawEntry = bytes.subarray(dataOff, dataOff + compSize);
    const npyBytes = method === 0 ? rawEntry : method === 8 ? await inflateRaw(rawEntry) : null;
    if (!npyBytes) throw new Error(`Unsupported ZIP method ${method}`);
    arrays[fileName.slice(0, -4)] = parseNpy(npyBytes);
  }
  return arrays;
}

export function selectStyleVector(voiceMatrix, textLength) {
  if (!voiceMatrix || !voiceMatrix.data || !voiceMatrix.cols) {
    throw new Error("Invalid voice matrix");
  }
  const rows = voiceMatrix.rows || Math.floor(voiceMatrix.data.length / voiceMatrix.cols);
  const cols = voiceMatrix.cols;
  const refId = clamp(Math.trunc(Number(textLength) || 0), 0, Math.max(0, rows - 1));
  const start = refId * cols;
  const style = new Float32Array(cols);
  style.set(voiceMatrix.data.subarray(start, start + cols));
  return { refId, rows, cols, style };
}

// ── 4. Audio DSP, Spectral Centroid (Radix-2 FFT), Timbre Comparison & WAV Codec ──

export function trimWaveformTail(samples, trimSamples = TRIM_TAIL_SAMPLES) {
  if (!samples || !samples.length) return new Float32Array(0);
  if (samples.length <= trimSamples + 1200) return Float32Array.from(samples);
  return Float32Array.from(samples.subarray(0, samples.length - trimSamples));
}

function fftInPlace(re, im) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      const tr = re[i];
      re[i] = re[j];
      re[j] = tr;
      const ti = im[i];
      im[i] = im[j];
      im[j] = ti;
    }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const half = len >> 1;
    const ang = (-2 * Math.PI) / len;
    const wLenRe = Math.cos(ang);
    const wLenIm = Math.sin(ang);
    for (let i = 0; i < n; i += len) {
      let wRe = 1;
      let wIm = 0;
      for (let j = 0; j < half; j++) {
        const uRe = re[i + j];
        const uIm = im[i + j];
        const vRe = re[i + j + half] * wRe - im[i + j + half] * wIm;
        const vIm = re[i + j + half] * wIm + im[i + j + half] * wRe;
        re[i + j] = uRe + vRe;
        im[i + j] = uIm + vIm;
        re[i + j + half] = uRe - vRe;
        im[i + j + half] = uIm - vIm;
        const nextRe = wRe * wLenRe - wIm * wLenIm;
        wIm = wRe * wLenIm + wIm * wLenRe;
        wRe = nextRe;
      }
    }
  }
}

/**
 * Compute energy-weighted spectral centroid in Hz over up to 24 Hann-windowed 1024-point
 * FFT frames so voice timbre shifts (baritone vs bright female) are quantified accurately.
 */
export function computeSpectralCentroidHz(samples, sampleRate = SAMPLE_RATE) {
  if (!samples || samples.length < 64 || !(sampleRate > 0)) return 0;
  const fftSize = 1024;
  const half = fftSize >> 1;
  const maxFrames = 24;
  const avail = Math.max(1, samples.length - fftSize);
  const frameCount = samples.length <= fftSize ? 1 : Math.min(maxFrames, Math.max(1, Math.floor(samples.length / 512)));
  const step = frameCount > 1 ? Math.floor(avail / (frameCount - 1)) : 0;

  const hann = new Float32Array(fftSize);
  for (let i = 0; i < fftSize; i++) {
    hann[i] = 0.5 * (1 - Math.cos((2 * Math.PI * i) / (fftSize - 1)));
  }

  const re = new Float32Array(fftSize);
  const im = new Float32Array(fftSize);
  let weightedFreqSum = 0;
  let totalMagSum = 0;

  for (let f = 0; f < frameCount; f++) {
    const start = f * step;
    let frameEnergy = 0;
    for (let i = 0; i < fftSize; i++) {
      const idx = start + i;
      const v = idx < samples.length && Number.isFinite(samples[idx]) ? samples[idx] : 0;
      const wv = v * hann[i];
      re[i] = wv;
      im[i] = 0;
      frameEnergy += wv * wv;
    }
    if (frameEnergy < 1e-8) continue;
    fftInPlace(re, im);
    const hzPerBin = sampleRate / fftSize;
    for (let k = 1; k < half; k++) {
      const mag = Math.hypot(re[k], im[k]);
      weightedFreqSum += mag * (k * hzPerBin);
      totalMagSum += mag;
    }
  }
  return totalMagSum > 0 ? Math.round(weightedFreqSum / totalMagSum) : 0;
}

export function computeAudioStats(samples, sampleRate = SAMPLE_RATE) {
  if (!samples || !samples.length) {
    return {
      sampleCount: 0,
      durationSec: 0,
      rms: 0,
      rmsDb: -96,
      peak: 0,
      peakDb: -96,
      clippedSamples: 0,
      clippingPct: 0,
      zcr: 0,
      spectralCentroidHz: 0,
      nanCount: 0,
      finite: true,
    };
  }
  let sumSq = 0;
  let peak = 0;
  let clippedSamples = 0;
  let nanCount = 0;
  let crossings = 0;
  let prev = 0;

  for (let i = 0; i < samples.length; i++) {
    const v = samples[i];
    if (!Number.isFinite(v)) {
      nanCount += 1;
      continue;
    }
    sumSq += v * v;
    const a = Math.abs(v);
    if (a > peak) peak = a;
    if (a >= 0.99) clippedSamples += 1;
    if (i > 0 && ((prev >= 0 && v < 0) || (prev < 0 && v >= 0))) crossings += 1;
    prev = v;
  }

  const rms = Math.sqrt(sumSq / samples.length);
  const toDb = (val) => (val > 1e-5 ? Math.round(20 * Math.log10(val) * 10) / 10 : -96);
  const spectralCentroidHz = computeSpectralCentroidHz(samples, sampleRate);

  return {
    sampleCount: samples.length,
    durationSec: samples.length / sampleRate,
    rms: Math.round(rms * 10000) / 10000,
    rmsDb: toDb(rms),
    peak: Math.round(peak * 10000) / 10000,
    peakDb: toDb(peak),
    clippedSamples,
    clippingPct: Math.round((clippedSamples / samples.length) * 10000) / 100,
    zcr: Math.round((crossings / Math.max(1, samples.length - 1)) * 10000) / 10000,
    spectralCentroidHz,
    nanCount,
    finite: nanCount === 0,
  };
}

export function compareTimbreAndRate(takeA, takeB) {
  const durA = Number(takeA?.durSec) || 0;
  const durB = Number(takeB?.durSec) || 0;
  const rmsDbA = Number.isFinite(takeA?.rmsDb) ? takeA.rmsDb : -96;
  const rmsDbB = Number.isFinite(takeB?.rmsDb) ? takeB.rmsDb : -96;
  const centA = Number(takeA?.spectralCentroidHz) || 0;
  const centB = Number(takeB?.spectralCentroidHz) || 0;
  const zcrA = Number(takeA?.zcr) || 0;
  const zcrB = Number(takeB?.zcr) || 0;
  const rtfA = Number(takeA?.rtf) || 0;
  const rtfB = Number(takeB?.rtf) || 0;

  const durationDeltaSec = Math.round((durB - durA) * 1000) / 1000;
  const durationRatio = durA > 0 ? Math.round((durB / durA) * 100) / 100 : 0;
  const rmsDeltaDb = Math.round((rmsDbB - rmsDbA) * 10) / 10;
  const centroidDeltaHz = Math.round(centB - centA);
  const zcrDelta = Math.round((zcrB - zcrA) * 10000) / 10000;
  const rtfDelta = Math.round((rtfB - rtfA) * 100) / 100;

  const brightnessNote =
    Math.abs(centroidDeltaHz) < 60
      ? "matched spectral brightness"
      : centroidDeltaHz > 0
        ? `Take B is brighter (+${centroidDeltaHz} Hz centroid)`
        : `Take B is darker (${centroidDeltaHz} Hz centroid)`;
  const paceNote =
    Math.abs(durationDeltaSec) < 0.08
      ? "near-identical duration"
      : durationDeltaSec < 0
        ? `Take B finishes ${Math.abs(durationDeltaSec).toFixed(2)} s faster (${durationRatio.toFixed(2)}×)`
        : `Take B runs ${durationDeltaSec.toFixed(2)} s longer (${durationRatio.toFixed(2)}×)`;

  return {
    durationDeltaSec,
    durationRatio,
    rmsDeltaDb,
    centroidDeltaHz,
    zcrDelta,
    rtfDelta,
    summary: `${paceNote}; ${brightnessNote}; loudness delta ${rmsDeltaDb >= 0 ? "+" : ""}${rmsDeltaDb.toFixed(1)} dB.`,
  };
}

export function computeWaveformBins(samples, binCount = 128) {
  const n = Math.max(1, Math.trunc(binCount));
  const peaks = new Float32Array(n);
  const rmsBins = new Float32Array(n);
  if (!samples || !samples.length) return { peaks, rmsBins, maxPeak: 0 };
  const step = samples.length / n;
  let maxPeak = 0;
  for (let b = 0; b < n; b++) {
    const s = Math.floor(b * step);
    const e = Math.min(samples.length, Math.max(s + 1, Math.floor((b + 1) * step)));
    let pk = 0;
    let sq = 0;
    const len = e - s;
    for (let i = s; i < e; i++) {
      const v = Number.isFinite(samples[i]) ? samples[i] : 0;
      const a = Math.abs(v);
      if (a > pk) pk = a;
      sq += v * v;
    }
    peaks[b] = pk;
    rmsBins[b] = Math.sqrt(sq / Math.max(1, len));
    if (pk > maxPeak) maxPeak = pk;
  }
  return { peaks, rmsBins, maxPeak };
}

export function encodeWavPcm16(samples, sampleRate = SAMPLE_RATE) {
  const n = samples?.length || 0;
  const buf = new ArrayBuffer(44 + n * 2);
  const dv = new DataView(buf);
  const writeAscii = (off, str) => {
    for (let i = 0; i < str.length; i++) dv.setUint8(off + i, str.charCodeAt(i));
  };
  writeAscii(0, "RIFF");
  dv.setUint32(4, 36 + n * 2, true);
  writeAscii(8, "WAVE");
  writeAscii(12, "fmt ");
  dv.setUint32(16, 16, true);
  dv.setUint16(20, 1, true);
  dv.setUint16(22, 1, true);
  dv.setUint32(24, sampleRate, true);
  dv.setUint32(28, sampleRate * 2, true);
  dv.setUint16(32, 2, true);
  dv.setUint16(34, 16, true);
  writeAscii(36, "data");
  dv.setUint32(40, n * 2, true);
  let off = 44;
  for (let i = 0; i < n; i++) {
    const v = Number.isFinite(samples[i]) ? clamp(samples[i], -1, 1) : 0;
    dv.setInt16(off, v < 0 ? Math.round(v * 0x8000) : Math.round(v * 0x7fff), true);
    off += 2;
  }
  return buf;
}

export function resampleLinear(samples, srcRate = SAMPLE_RATE, dstRate = ASR_SAMPLE_RATE) {
  if (!(srcRate > 0) || !(dstRate > 0)) throw new Error("Sample rates must be positive");
  if (!samples || !samples.length) return new Float32Array(0);
  if (srcRate === dstRate) return Float32Array.from(samples);
  const ratio = srcRate / dstRate;
  const outLen = Math.max(1, Math.round(samples.length / ratio));
  const out = new Float32Array(outLen);
  const last = samples.length - 1;
  for (let i = 0; i < outLen; i++) {
    const pos = i * ratio;
    const i0 = Math.min(last, Math.floor(pos));
    const i1 = Math.min(last, i0 + 1);
    const frac = pos - i0;
    out[i] = samples[i0] * (1 - frac) + samples[i1] * frac;
  }
  return out;
}

// ── 5. Dialogue Script Parsing, Timeline Stitching, SRT & OWASP-Safe CSV/JSON Exports ──

export function parseDialogueScript(raw, defaultVoice = "eleanor") {
  const fallback = getPicoVoice(defaultVoice);
  const voiceByLower = new Map();
  for (const v of PICO_VOICES) {
    voiceByLower.set(v.key.toLowerCase(), v);
    voiceByLower.set(v.label.toLowerCase(), v);
  }
  const lines = String(raw ?? "").split(/\r?\n/);
  const rows = [];
  for (const rawLine of lines) {
    const trimmed = rawLine.trim();
    if (!trimmed || trimmed.startsWith("#")) continue;
    const m = trimmed.match(/^([A-Za-z][A-Za-z0-9 _-]{0,24})(?:\s*\[(\d+(?:\.\d+)?)x?\])?\s*:\s*(.+)$/);
    if (m) {
      const candidate = m[1].trim();
      const matchedVoice = voiceByLower.get(candidate.toLowerCase());
      const speed = m[2] ? clamp(Number(m[2]), MIN_SPEED, MAX_SPEED) : DEFAULT_SPEED;
      rows.push({
        index: rows.length + 1,
        speaker: matchedVoice ? matchedVoice.label : candidate,
        voice: matchedVoice ? matchedVoice.key : fallback.key,
        speed: Math.round(speed * 100) / 100,
        text: m[3].trim(),
      });
    } else {
      rows.push({
        index: rows.length + 1,
        speaker: fallback.label,
        voice: fallback.key,
        speed: DEFAULT_SPEED,
        text: trimmed,
      });
    }
  }
  return rows;
}

/**
 * Stitch rendered 24 kHz dialogue takes sequentially with calibrated silence gaps and build
 * exact start/end timeline markers for master WAV and synchronized SRT caption export.
 */
export function stitchDialogueTakes(takes, sampleRate = SAMPLE_RATE, gapSec = 0.35) {
  const ready = (takes || []).filter((t) => t?.pcm && t.pcm.length > 0);
  if (!ready.length) {
    return { pcm: new Float32Array(0), sampleRate, durationSec: 0, segments: [] };
  }
  const gapSamples = Math.max(0, Math.round(clamp(gapSec, 0, 2.0) * sampleRate));
  let total = 0;
  for (let i = 0; i < ready.length; i++) {
    total += ready[i].pcm.length + (i < ready.length - 1 ? gapSamples : 0);
  }
  const pcm = new Float32Array(total);
  const segments = [];
  let off = 0;
  for (let i = 0; i < ready.length; i++) {
    const t = ready[i];
    pcm.set(t.pcm, off);
    const startSec = off / sampleRate;
    const endSec = (off + t.pcm.length) / sampleRate;
    segments.push({
      index: i + 1,
      speaker: t.speaker || getPicoVoice(t.voice).label,
      voice: t.voice || "eleanor",
      speed: t.speed ?? DEFAULT_SPEED,
      text: t.text || "",
      startSec,
      endSec,
      durationSec: endSec - startSec,
      ms: t.ms ?? 0,
      rtf: t.rtf ?? 0,
      rmsDb: t.rmsDb ?? -96,
      peak: t.peak ?? 0,
      nanCount: t.nanCount ?? 0,
    });
    off += t.pcm.length + (i < ready.length - 1 ? gapSamples : 0);
  }
  return { pcm, sampleRate, durationSec: total / sampleRate, segments };
}

export function formatSrtTimestamp(sec) {
  const totalMs = Math.max(0, Math.round((Number(sec) || 0) * 1000));
  const hrs = Math.floor(totalMs / 3600000);
  const mins = Math.floor((totalMs % 3600000) / 60000);
  const secs = Math.floor((totalMs % 60000) / 1000);
  const ms = totalMs % 1000;
  return `${String(hrs).padStart(2, "0")}:${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")},${String(ms).padStart(3, "0")}`;
}

export function buildSrtFromSegments(segments) {
  if (!Array.isArray(segments) || !segments.length) return "";
  return segments
    .map((seg, idx) => {
      const cleanLine = sanitizeExportText(seg.text || "").replace(/\n+/g, " ");
      const speaker = sanitizeExportText(seg.speaker || "");
      const caption = speaker ? `${speaker}: ${cleanLine}` : cleanLine;
      return `${idx + 1}\n${formatSrtTimestamp(seg.startSec)} --> ${formatSrtTimestamp(seg.endSec)}\n${caption}\n`;
    })
    .join("\n");
}

export function sanitizeExportText(value) {
  return String(value ?? "")
    .replace(/\r\n/g, "\n")
    .replace(/\r/g, "\n")
    .replace(/[\u0000-\u0008\u000b\u000c\u000e-\u001f\u007f]/g, "")
    .trim();
}

/**
 * OWASP formula-injection safe RFC 4180 CSV cell escaping: neutralizes leading `=`, `+`, `-`,
 * `@`, `\t`, `\r` (including after leading whitespace) with a single-quote prefix.
 */
export function escapeCsvCell(value) {
  let str = String(value ?? "").replace(/\r\n/g, "\n").replace(/\r/g, "\n");
  if (/^[\s]*[=+\-@\t\r]/.test(str)) {
    str = `'${str}`;
  }
  if (/[",\n\r]/.test(str)) {
    return `"${str.replace(/"/g, '""')}"`;
  }
  return str;
}

export function formatCsvRows(rows, headers) {
  const cols = Array.isArray(headers) ? headers : [];
  const lines = [cols.map(escapeCsvCell).join(",")];
  for (const row of rows || []) {
    lines.push(cols.map((h) => escapeCsvCell(row?.[h] ?? "")).join(","));
  }
  return `${lines.join("\r\n")}\r\n`;
}

export function formatJsonExport(payload) {
  return JSON.stringify(
    {
      schema: "webai.kitten-tts-2-pico.v1",
      generatedAt: new Date().toISOString(),
      upstreamModel: HF_MODEL_ID,
      commit: MODEL_COMMIT,
      license: MODEL_LICENSE,
      runtime: `${MODEL_RUNTIME} (${MODEL_BACKEND} ${MODEL_DTYPE})`,
      sampleRate: SAMPLE_RATE,
      ...payload,
    },
    null,
    2,
  );
}

// ── 6. Stress Suite Audit & Round-Trip WER Word-Level Diff ──

export function auditStressTake(caseMeta, synthResult) {
  const peak = Number(synthResult?.peak) || 0;
  const clippingPct = Number(synthResult?.clippingPct) || 0;
  const rtf = Number(synthResult?.rtf) || 0;
  const durSec = Number(synthResult?.durSec) || 0;
  const nanCount = Number(synthResult?.nanCount) || 0;
  const oovCount = Array.isArray(synthResult?.oovWords) ? synthResult.oovWords.length : 0;

  let verdict = "PASS";
  const flags = [];
  if (nanCount > 0 || durSec <= 0) {
    verdict = "FAIL";
    flags.push("non-finite or empty PCM");
  }
  if (peak >= 0.99 || clippingPct > 0.1) {
    if (verdict !== "FAIL") verdict = "WARN";
    flags.push(`peak ${peak.toFixed(2)} (${clippingPct.toFixed(2)}% clipped)`);
  }
  if (rtf >= 1.0) {
    if (verdict !== "FAIL") verdict = "WARN";
    flags.push(`slower than RT (${rtf.toFixed(2)}×)`);
  }
  if (oovCount > 0) {
    flags.push(`${oovCount} OOV fallback`);
  }
  if (!flags.length) flags.push("clean headroom & real-time");

  return {
    id: caseMeta?.id || "custom",
    label: caseMeta?.label || "Custom input",
    category: caseMeta?.category || "Custom",
    verdict,
    flags: flags.join(" · "),
    rtf,
    durSec,
    ms: synthResult?.ms ?? 0,
    peak,
    rmsDb: synthResult?.rmsDb ?? -96,
    clippingPct,
    oovCount,
    nanCount,
  };
}

/**
 * Compute Word Error Rate (WER), word match %, and Levenshtein alignment ops (`equal`, `sub`,
 * `ins`, `del`) between reference text and Stage 2 ASR transcript.
 */
export function computeWerAndDiff(reference, hypothesis) {
  const tokenize = (s) =>
    normalizeEnglishForPico(String(s ?? ""))
      .toLowerCase()
      .replace(/[^a-z0-9'\s]/g, " ")
      .replace(/\s+/g, " ")
      .trim()
      .split(" ")
      .filter(Boolean);

  const ref = tokenize(reference);
  const hyp = tokenize(hypothesis);
  const m = ref.length;
  const n = hyp.length;

  if (m === 0) {
    return {
      wer: n ? 1 : 0,
      matchPct: n ? 0 : 100,
      edits: n,
      substitutions: 0,
      insertions: n,
      deletions: 0,
      refWords: 0,
      hypWords: n,
      ops: hyp.map((w) => ({ op: "ins", ref: "", hyp: w })),
    };
  }

  const dp = Array.from({ length: m + 1 }, () => new Int32Array(n + 1));
  for (let i = 0; i <= m; i++) dp[i][0] = i;
  for (let j = 0; j <= n; j++) dp[0][j] = j;

  for (let i = 1; i <= m; i++) {
    for (let j = 1; j <= n; j++) {
      const cost = ref[i - 1] === hyp[j - 1] ? 0 : 1;
      dp[i][j] = Math.min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost);
    }
  }

  const ops = [];
  let i = m;
  let j = n;
  let substitutions = 0;
  let insertions = 0;
  let deletions = 0;

  while (i > 0 || j > 0) {
    if (i > 0 && j > 0 && ref[i - 1] === hyp[j - 1] && dp[i][j] === dp[i - 1][j - 1]) {
      ops.push({ op: "equal", ref: ref[i - 1], hyp: hyp[j - 1] });
      i -= 1;
      j -= 1;
    } else if (i > 0 && j > 0 && dp[i][j] === dp[i - 1][j - 1] + 1) {
      ops.push({ op: "sub", ref: ref[i - 1], hyp: hyp[j - 1] });
      substitutions += 1;
      i -= 1;
      j -= 1;
    } else if (i > 0 && dp[i][j] === dp[i - 1][j] + 1) {
      ops.push({ op: "del", ref: ref[i - 1], hyp: "" });
      deletions += 1;
      i -= 1;
    } else {
      ops.push({ op: "ins", ref: "", hyp: hyp[j - 1] });
      insertions += 1;
      j -= 1;
    }
  }
  ops.reverse();

  const edits = dp[m][n];
  const wer = Math.round((edits / m) * 10000) / 10000;
  const matchPct = Math.max(0, Math.round((1 - edits / m) * 1000) / 10);

  return {
    wer,
    matchPct,
    edits,
    substitutions,
    insertions,
    deletions,
    refWords: m,
    hypWords: n,
    ops,
  };
}
