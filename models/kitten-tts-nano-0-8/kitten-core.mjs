// Pure, zero-DOM helpers for KittenTTS Nano 0.8 (KittenML/kitten-tts-nano-0.8-int8, Apache-2.0).
// Implements exact upstream StyleTTS 2 tokenization (TextCleaner + Unicode IPA tokenizer),
// ZIP64-aware NumPy .npz/.npy parsing, English text normalization + chunking, 256-dim latent style
// selection & blending, 24 kHz WAV encoding, 24->16 kHz resampling, dialogue parsing, and WER diff.

export const MODEL_REPO = "KittenML/kitten-tts-nano-0.8-int8";
export const MODEL_COMMIT = "84781d74e29ee25217551556398b42f80593a813";
export const MODEL_SIZE_MB = 27.6;
export const SAMPLE_RATE = 24000;
export const TRIM_TAIL_SAMPLES = 5000;
export const STYLE_DIM = 256;
export const MAX_CHUNK_LEN = 400;

export const MODEL_FILES = {
  config: "config.json",
  voices: "voices.npz",
  onnx: "kitten_tts_nano_v0_8.onnx",
};

export const VOICES = [
  { alias: "Bella", key: "expr-voice-2-f", gender: "Female", speedPrior: 0.8, tone: "Warm expressive narrator" },
  { alias: "Jasper", key: "expr-voice-2-m", gender: "Male", speedPrior: 0.8, tone: "Clear resonant studio host" },
  { alias: "Luna", key: "expr-voice-3-f", gender: "Female", speedPrior: 0.8, tone: "Bright nimble storyteller" },
  { alias: "Bruno", key: "expr-voice-3-m", gender: "Male", speedPrior: 0.8, tone: "Grounded baritone reader" },
  { alias: "Rosie", key: "expr-voice-4-f", gender: "Female", speedPrior: 0.8, tone: "Lively conversational guide" },
  { alias: "Hugo", key: "expr-voice-4-m", gender: "Male", speedPrior: 0.9, tone: "Brisk authoritative anchor" },
  { alias: "Kiki", key: "expr-voice-5-f", gender: "Female", speedPrior: 0.8, tone: "Crisp energetic announcer" },
  { alias: "Leo", key: "expr-voice-5-m", gender: "Male", speedPrior: 0.8, tone: "Calm natural narrator" },
];

export const DEFAULT_VOICE_ALIASES = Object.fromEntries(VOICES.map((v) => [v.alias, v.key]));
export const DEFAULT_SPEED_PRIORS = Object.fromEntries(VOICES.map((v) => [v.key, v.speedPrior]));
export const VALID_VOICE_KEYS = new Set(VOICES.map((v) => v.key));
export const VALID_VOICE_ALIASES = new Set(VOICES.map((v) => v.alias));

// Exact upstream symbol table from KittenML/KittenTTS kittenml/kittentts_legacy/onnx_model.py.
// Note: _punctuation has 16 code points (all three quote marks are ASCII U+0022), and _letters_ipa
// has 109 code points (including two U+0027 apostrophes flanking U+0329 combining mark). Because
// Python builds dicts with last-write-wins over the 178-element list, preserving exact positions
// keeps every subsequent symbol index (including space=16, A=17, ɑ=69, ᵻ=177) 100% faithful.
export const PAD_SYMBOL = "$";
export const PUNCTUATION_SYMBOLS = ';:,.!?¡¿—…"«»"" ';
export const LETTER_SYMBOLS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
export const IPA_SYMBOLS =
  "ɑɐɒæɓʙβɔɕçɗɖðʤəɘɚɛɜɝɞɟʄɡɠɢʛɦɧħɥʜɨɪʝɭɬɫɮʟɱɯɰŋɳɲɴøɵɸθœɶʘɹɺɾɻʀʁɽʂʃʈʧʉʊʋⱱʌɣɤʍχʎʏʑʐʒʔʡʕʢǀǁǂǃˈˌːˑʼʴʰʱʲʷˠˤ˞↓↑→↗↘'̩'ᵻ";

export const ALL_SYMBOLS = [
  PAD_SYMBOL,
  ...PUNCTUATION_SYMBOLS,
  ...LETTER_SYMBOLS,
  ...IPA_SYMBOLS,
];

/**
 * Exact JavaScript equivalent of upstream `TextCleaner` from KittenML/KittenTTS.
 * Maps IPA + punctuation characters to their 0..177 integer token IDs.
 */
export class TextCleaner {
  constructor() {
    this.wordIndexDictionary = new Map();
    for (let i = 0; i < ALL_SYMBOLS.length; i++) {
      this.wordIndexDictionary.set(ALL_SYMBOLS[i], i);
    }
  }

  /** Map a tokenized IPA string to integer IDs, skipping unmapped characters (upstream parity). */
  toIds(text) {
    const ids = [];
    for (const ch of String(text ?? "")) {
      const idx = this.wordIndexDictionary.get(ch);
      if (idx !== undefined) ids.push(idx);
    }
    return ids;
  }

  /** Detailed per-character trace for the Basics IPA/token inspector. */
  inspect(text) {
    const ids = [];
    const mapped = [];
    const skipped = [];
    for (const ch of String(text ?? "")) {
      const idx = this.wordIndexDictionary.get(ch);
      if (idx !== undefined) {
        ids.push(idx);
        mapped.push({ char: ch, id: idx });
      } else {
        skipped.push(ch);
      }
    }
    return { ids, mapped, skipped };
  }
}

export const defaultTextCleaner = new TextCleaner();

/**
 * Unicode-aware equivalent of Python `re.findall(r"\w+|[^\w\s]", text)`.
 * Verified identical across all 109 IPA symbols (Python \w matches Unicode letters + modifier
 * letters like ˈ ˌ ː ɚ ᵻ, whereas ASCII JS \w would incorrectly split IPA words apart).
 */
export function basicEnglishTokenize(text) {
  const s = String(text ?? "");
  return s.match(/[\p{L}\p{N}_]+|[^\p{L}\p{N}_\s]/gu) || [];
}

/**
 * Build the exact ONNX `input_ids` tensor `[1, N]` (BigInt64Array) from an IPA string:
 * basicEnglishTokenize -> join(" ") -> TextCleaner -> wrap `[0, ...ids, 10, 0]`.
 */
export function buildTokenIds(ipa, cleaner = defaultTextCleaner) {
  const tokens = basicEnglishTokenize(ipa);
  const tokenizedIpa = tokens.join(" ");
  const trace = cleaner.inspect(tokenizedIpa);
  const wrappedIds = [0, ...trace.ids, 10, 0];
  const tensorData = new BigInt64Array(wrappedIds.length);
  for (let i = 0; i < wrappedIds.length; i++) {
    tensorData[i] = BigInt(wrappedIds[i]);
  }
  return {
    tokenizedIpa,
    rawIds: trace.ids,
    wrappedIds,
    tensorData,
    mapped: trace.mapped,
    skipped: trace.skipped,
  };
}

// ── Lightweight English text normalization & chunking (matches upstream preprocess.py) ──────────

const ONES = [
  "", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
  "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
  "seventeen", "eighteen", "nineteen",
];
const TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"];
const SCALES = ["", "thousand", "million", "billion", "trillion"];

function threeDigitsToWords(n) {
  if (n === 0) return "";
  const parts = [];
  const hundreds = Math.floor(n / 100);
  const rem = n % 100;
  if (hundreds) parts.push(`${ONES[hundreds]} hundred`);
  if (rem > 0 && rem < 20) {
    parts.push(ONES[rem]);
  } else if (rem >= 20) {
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
  if (n >= 100 && n <= 9999 && n % 100 === 0 && n % 1000 !== 0) {
    const h = Math.floor(n / 100);
    if (h < 20) return `${ONES[h]} hundred`;
  }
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

function floatStringToWords(raw) {
  const neg = raw.startsWith("-");
  const clean = neg ? raw.slice(1) : raw;
  const [intPart, decPart] = clean.split(".");
  const intWords = intPart ? numberToWords(Number(intPart)) : "zero";
  if (decPart === undefined) return neg ? `negative ${intWords}` : intWords;
  const digitWords = [...decPart].map((d) => (d === "0" ? "zero" : ONES[Number(d)])).join(" ");
  const joined = `${intWords} point ${digitWords}`;
  return neg ? `negative ${joined}` : joined;
}

const ABBREV_MAP = [
  [/\bDr\./gi, "Doctor"],
  [/\bProf\./gi, "Professor"],
  [/\bMr\./gi, "Mister"],
  [/\bMrs\./gi, "Missus"],
  [/\bMs\./gi, "Miz"],
  [/\bSt\./gi, "Saint"],
  [/\bvs\./gi, "versus"],
  [/\betc\./gi, "etcetera"],
];

/**
 * Clean and normalize English text before eSpeak-NG phonemization: expands abbreviations,
 * currency, percentages, floats, and integers so sentence boundaries stay crisp.
 */
export function normalizeTextForTts(raw) {
  let text = String(raw ?? "")
    .normalize("NFKC")
    .replace(/[\u2018\u2019]/g, "'")
    .replace(/[\u201C\u201D]/g, '"')
    .replace(/\u2013/g, " — ")
    .replace(/\s+/g, " ")
    .trim();
  if (!text) return "";

  for (const [re, rep] of ABBREV_MAP) text = text.replace(re, rep);

  // Currency like $4.50 or $120
  text = text.replace(/\$(\d+(?:,\d{3})*)(?:\.(\d{1,2}))?\b/g, (_, whole, cents) => {
    const w = Number(whole.replace(/,/g, ""));
    const unit = w === 1 ? "dollar" : "dollars";
    if (!cents) return `${numberToWords(w)} ${unit}`;
    const c = Number(cents.padEnd(2, "0"));
    if (c === 0) return `${numberToWords(w)} ${unit}`;
    const cUnit = c === 1 ? "cent" : "cents";
    return `${numberToWords(w)} ${unit} and ${numberToWords(c)} ${cUnit}`;
  });

  // Percentages like 25% or 3.5%
  text = text.replace(/(-?\d+(?:\.\d+)?)%/g, (_, num) => `${floatStringToWords(num)} percent`);

  // Decimals like 0.8 or 27.6
  text = text.replace(/\b(-?\d+\.\d+)\b/g, (_, num) => floatStringToWords(num));

  // Comma-grouped integers like 24,000
  text = text.replace(/\b(\d{1,3}(?:,\d{3})+)\b/g, (_, num) =>
    numberToWords(Number(num.replace(/,/g, "")))
  );

  // Plain integers up to 12 digits
  text = text.replace(/\b(\d{1,12})\b/g, (_, num) => numberToWords(Number(num)));

  return text.replace(/\s+/g, " ").trim();
}

export function ensurePunctuation(text) {
  const s = String(text ?? "").trim();
  if (!s) return "";
  return /[.!?,;:]$/.test(s) ? s : `${s},`;
}

const NON_BOUNDARY_ABBREV = new Set([
  "dr", "prof", "mr", "mrs", "ms", "fig", "figs", "pp", "p", "ch", "sec",
  "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct",
  "nov", "dec", "al",
]);

function isSentenceBoundary(text, idx) {
  const ch = text[idx];
  if (ch !== "." && ch !== "!" && ch !== "?") return false;
  if (ch === ".") {
    if (idx > 0 && idx < text.length - 1 && /\d/.test(text[idx - 1]) && /\d/.test(text[idx + 1])) {
      return false;
    }
    const before = text.slice(0, idx);
    const m = before.match(/([A-Za-z]+)$/);
    const tok = m ? m[1].toLowerCase() : "";
    if (NON_BOUNDARY_ABBREV.has(tok)) return false;
  }
  return true;
}

/**
 * Split long prose into prosodically punctuated chunks <= maxLen characters (default 400, matching
 * the 400 rows of KittenTTS `voices.npz`).
 */
export function splitTextChunks(text, maxLen = MAX_CHUNK_LEN) {
  const s = String(text ?? "").replace(/\s+/g, " ").trim();
  if (!s) return [];
  const sentences = [];
  let start = 0;
  for (let i = 0; i < s.length; i++) {
    if (isSentenceBoundary(s, i)) {
      sentences.push(s.slice(start, i + 1));
      start = i + 1;
    }
  }
  if (start < s.length) sentences.push(s.slice(start));

  const chunks = [];
  for (const rawSentence of sentences) {
    const sentence = rawSentence.trim();
    if (!sentence) continue;
    if (sentence.length <= maxLen) {
      chunks.push(ensurePunctuation(sentence));
      continue;
    }
    const words = sentence.split(/\s+/);
    let buf = "";
    for (const word of words) {
      if (!buf) {
        buf = word;
      } else if (buf.length + 1 + word.length <= maxLen) {
        buf += ` ${word}`;
      } else {
        chunks.push(ensurePunctuation(buf));
        buf = word;
      }
    }
    if (buf) chunks.push(ensurePunctuation(buf));
  }
  return chunks;
}

/**
 * Split a chunk into alternating verbal segments and punctuation tokens so phonemizer@1.2.1
 * (which strips clause-boundary punctuation) preserves exact prosodic punctuation when reassembled.
 */
export function splitForPhonemizer(chunk) {
  const parts = String(chunk ?? "").split(/([;:,.!?¡¿—…]+)/);
  const out = [];
  for (let i = 0; i < parts.length; i++) {
    const value = parts[i];
    if (!value) continue;
    if (i % 2 === 1) {
      out.push({ kind: "punct", value });
    } else if (value.trim()) {
      out.push({ kind: "text", value: value.trim() });
    }
  }
  return out;
}

// ── Pure-JS NumPy .npy and ZIP64-aware .npz parser ──────────────────────────────────────────────

/**
 * Parse a single NumPy `.npy` binary buffer (v1.0 / v2.0 / v3.0) into `{ shape, descr, fortranOrder, data }`.
 * Handles little-endian float32 `<f4` (KittenTTS voices.npz) plus `|f4`, `>f4`, and `<f8` safely
 * even when the slice sits at an arbitrary unaligned byte offset inside an archive.
 */
export function parseNpy(input) {
  const bytes = input instanceof Uint8Array ? input : new Uint8Array(input);
  if (bytes.byteLength < 10) throw new Error("NPY buffer too short");
  // Magic: \x93NUMPY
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
  const fortranMatch = headerText.match(/'fortran_order'\s*:\s*(True|False)/);
  const shapeMatch = headerText.match(/'shape'\s*:\s*\(([^)]*)\)/);
  if (!descrMatch || !shapeMatch) {
    throw new Error(`Malformed NPY header: ${headerText}`);
  }
  const descr = descrMatch[1];
  const fortranOrder = fortranMatch ? fortranMatch[1] === "True" : false;
  const shape = shapeMatch[1]
    .split(",")
    .map((s) => s.trim())
    .filter(Boolean)
    .map((s) => {
      const n = Number(s);
      if (!Number.isInteger(n) || n < 0) throw new Error(`Invalid NPY shape dim: ${s}`);
      return n;
    });

  const elemCount = shape.reduce((acc, d) => acc * d, 1);
  const rawPayload = bytes.subarray(dataOffset);
  let data;
  if (descr === "<f4" || descr === "|f4") {
    const byteLen = elemCount * 4;
    if (rawPayload.byteLength < byteLen) throw new Error("Truncated NPY <f4 payload");
    const aligned = new Uint8Array(byteLen);
    aligned.set(rawPayload.subarray(0, byteLen));
    data = new Float32Array(aligned.buffer);
  } else if (descr === ">f4") {
    const byteLen = elemCount * 4;
    if (rawPayload.byteLength < byteLen) throw new Error("Truncated NPY >f4 payload");
    const pdv = new DataView(rawPayload.buffer, rawPayload.byteOffset, byteLen);
    data = new Float32Array(elemCount);
    for (let i = 0; i < elemCount; i++) data[i] = pdv.getFloat32(i * 4, false);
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
    cols: shape.length >= 2 ? shape[1] : shape[0] ?? 0,
    descr,
    fortranOrder,
    data,
  };
}

async function inflateRaw(compressed) {
  if (typeof DecompressionStream === "undefined") {
    throw new Error("DecompressionStream('deflate-raw') is unavailable for compressed NPZ");
  }
  const stream = new Blob([compressed]).stream().pipeThrough(new DecompressionStream("deflate-raw"));
  const ab = await new Response(stream).arrayBuffer();
  return new Uint8Array(ab);
}

/**
 * Parse a NumPy `.npz` ZIP archive (supporting standard ZIP, ZIP64 extra fields used by NumPy
 * `allowZip64=True`, stored method 0, and deflate method 8). Returns `{ [arrayName]: parsedNpy }`.
 */
export async function parseNpz(input) {
  const bytes = input instanceof Uint8Array ? input : new Uint8Array(input);
  if (bytes.byteLength < 22) throw new Error("NPZ archive too short");
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);

  // Locate End of Central Directory signature 0x06054b50 scanning backward from EOF.
  let eocdOff = -1;
  const minOff = Math.max(0, bytes.byteLength - 65557);
  for (let i = bytes.byteLength - 22; i >= minOff; i--) {
    if (dv.getUint32(i, true) === 0x06054b50) {
      eocdOff = i;
      break;
    }
  }
  if (eocdOff < 0) throw new Error("NPZ missing ZIP End of Central Directory");

  let entryCount = dv.getUint16(eocdOff + 10, true);
  let cdOffset = dv.getUint32(eocdOff + 16, true);

  // Support ZIP64 EOCD locator (0x07064b50) immediately preceding EOCD when fields overflow 32-bit.
  if ((entryCount === 0xffff || cdOffset === 0xffffffff) && eocdOff >= 20) {
    const locOff = eocdOff - 20;
    if (dv.getUint32(locOff, true) === 0x07064b50) {
      const zip64EocdOff = Number(dv.getBigUint64(locOff + 8, true));
      if (zip64EocdOff < 0 || zip64EocdOff + 56 > bytes.byteLength) {
        throw new Error("NPZ ZIP64 EOCD offset out of bounds");
      }
      if (dv.getUint32(zip64EocdOff, true) === 0x06064b50) {
        entryCount = Number(dv.getBigUint64(zip64EocdOff + 32, true));
        cdOffset = Number(dv.getBigUint64(zip64EocdOff + 48, true));
      }
    }
  }

  const arrays = {};
  const td = new TextDecoder("utf-8");
  let off = cdOffset;

  for (let i = 0; i < entryCount; i++) {
    if (off + 46 > bytes.byteLength || dv.getUint32(off, true) !== 0x02014b50) {
      throw new Error(`NPZ corrupt Central Directory header at entry ${i}`);
    }
    const method = dv.getUint16(off + 10, true);
    let compSize = dv.getUint32(off + 20, true);
    let uncompSize = dv.getUint32(off + 24, true);
    const nameLen = dv.getUint16(off + 28, true);
    const extraLen = dv.getUint16(off + 30, true);
    const commentLen = dv.getUint16(off + 32, true);
    let localOff = dv.getUint32(off + 42, true);

    if (off + 46 + nameLen + extraLen + commentLen > bytes.byteLength) {
      throw new Error(`NPZ Central Directory entry ${i} exceeds archive bounds`);
    }

    const fileName = td.decode(bytes.subarray(off + 46, off + 46 + nameLen));

    // Read ZIP64 extra field (header id 0x0001) when any size/offset is 0xFFFFFFFF.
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
    if (localOff + 30 > bytes.byteLength || dv.getUint32(localOff, true) !== 0x04034b50) {
      throw new Error(`NPZ corrupt Local File Header for ${fileName}`);
    }
    const lNameLen = dv.getUint16(localOff + 26, true);
    const lExtraLen = dv.getUint16(localOff + 28, true);
    const dataOff = localOff + 30 + lNameLen + lExtraLen;
    if (dataOff + compSize > bytes.byteLength) {
      throw new Error(`NPZ entry ${fileName} exceeds archive bounds`);
    }

    const rawEntry = bytes.subarray(dataOff, dataOff + compSize);
    let npyBytes;
    if (method === 0) {
      npyBytes = rawEntry;
    } else if (method === 8) {
      npyBytes = await inflateRaw(rawEntry);
    } else {
      throw new Error(`Unsupported ZIP compression method ${method} for ${fileName}`);
    }

    const key = fileName.slice(0, -4);
    arrays[key] = parseNpy(npyBytes);
  }

  return arrays;
}

// ── Voice resolution, style-vector selection & latent interpolation ─────────────────────────────

export function resolveVoiceKey(voice, aliases = DEFAULT_VOICE_ALIASES) {
  const v = String(voice || "Bella").trim();
  if (aliases && aliases[v]) return aliases[v];
  // Case-insensitive alias lookup
  const lower = v.toLowerCase();
  for (const [alias, key] of Object.entries(aliases || DEFAULT_VOICE_ALIASES)) {
    if (alias.toLowerCase() === lower) return key;
  }
  if (VALID_VOICE_KEYS.has(v)) return v;
  return DEFAULT_VOICE_ALIASES.Bella;
}

export function voiceInfoFor(voice) {
  const key = resolveVoiceKey(voice);
  return VOICES.find((v) => v.key === key) || VOICES[0];
}

export function effectiveSpeedForVoice(speed, voiceKey, speedPriors = DEFAULT_SPEED_PRIORS) {
  const clamped = Math.max(0.5, Math.min(2.0, Number(speed) || 1.0));
  const prior = Number(speedPriors?.[voiceKey] ?? 1.0);
  return {
    requestedSpeed: Math.round(clamped * 100) / 100,
    speedPrior: prior,
    effectiveSpeed: Math.round(clamped * prior * 10000) / 10000,
  };
}

/**
 * Select row `ref_id = min(textLength, rows - 1)` from a `(rows, 256)` voice matrix.
 */
export function selectStyleVector(voiceMatrix, textLength) {
  if (!voiceMatrix || !voiceMatrix.data || !voiceMatrix.cols) {
    throw new Error("Invalid voice matrix");
  }
  const rows = voiceMatrix.rows || Math.floor(voiceMatrix.data.length / voiceMatrix.cols);
  const cols = voiceMatrix.cols;
  if (rows <= 0 || voiceMatrix.data.length < cols) {
    throw new Error("Voice matrix has no valid style rows");
  }
  const refId = Math.max(0, Math.min(Math.trunc(Number(textLength) || 0), rows - 1));
  const start = refId * cols;
  const style = new Float32Array(cols);
  style.set(voiceMatrix.data.subarray(start, start + cols));
  return { refId, rows, cols, style };
}

/** Linearly interpolate two 256-dim StyleTTS 2 speaker vectors: `(1 - alpha) * a + alpha * b`. */
export function interpolateStyleVectors(vecA, vecB, alpha = 0.5) {
  if (!vecA || !vecB || vecA.length !== vecB.length) {
    throw new Error("Style vectors must have identical dimensions");
  }
  const raw = Number(alpha);
  const t = Number.isFinite(raw) ? Math.max(0, Math.min(1, raw)) : 0.5;
  const inv = 1 - t;
  const out = new Float32Array(vecA.length);
  for (let i = 0; i < vecA.length; i++) {
    out[i] = vecA[i] * inv + vecB[i] * t;
  }
  return out;
}

/** Weighted barycentric blend of N style vectors (normalizes positive weights to sum to 1). */
export function blendStyleVectors(entries) {
  if (!Array.isArray(entries) || entries.length === 0) {
    throw new Error("At least one style vector is required");
  }
  const dim = entries[0].vector.length;
  let totalW = 0;
  for (const e of entries) {
    if (!e.vector || e.vector.length !== dim) throw new Error("Mismatched style vector dimensions");
    totalW += Math.max(0, Number(e.weight) || 0);
  }
  const out = new Float32Array(dim);
  if (totalW <= 0) {
    out.set(entries[0].vector);
    return out;
  }
  for (const e of entries) {
    const w = Math.max(0, Number(e.weight) || 0) / totalW;
    if (w === 0) continue;
    for (let i = 0; i < dim; i++) out[i] += e.vector[i] * w;
  }
  return out;
}

export function vectorL2Norm(vec) {
  let sum = 0;
  for (let i = 0; i < vec.length; i++) sum += vec[i] * vec[i];
  return Math.sqrt(sum);
}

export function vectorCosineSimilarity(a, b) {
  if (!a || !b || a.length !== b.length) return 0;
  let dot = 0;
  let na = 0;
  let nb = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  const denom = Math.sqrt(na) * Math.sqrt(nb);
  return denom > 0 ? dot / denom : 0;
}

// ── Audio DSP, WAV encoding, resampling, dialogue parsing & WER diff ────────────────────────────

export function trimWaveformTail(samples, trimSamples = TRIM_TAIL_SAMPLES) {
  if (!samples || !samples.length) return new Float32Array(0);
  if (samples.length <= trimSamples + 480) return Float32Array.from(samples);
  return Float32Array.from(samples.subarray(0, samples.length - trimSamples));
}

export function computeAudioStats(samples) {
  if (!samples || !samples.length) return { rms: 0, peak: 0, finite: true };
  let sumSq = 0;
  let peak = 0;
  let finite = true;
  for (let i = 0; i < samples.length; i++) {
    const v = samples[i];
    if (!Number.isFinite(v)) {
      finite = false;
      continue;
    }
    sumSq += v * v;
    const a = Math.abs(v);
    if (a > peak) peak = a;
  }
  return {
    rms: Math.sqrt(sumSq / samples.length),
    peak,
    finite,
  };
}

/** Encode mono Float32Array PCM [-1..1] to a 16-bit RIFF WAVE ArrayBuffer at 24 kHz. */
export function encodeWav24k(samples, sampleRate = SAMPLE_RATE) {
  const n = samples.length;
  const buf = new ArrayBuffer(44 + n * 2);
  const dv = new DataView(buf);
  const wr = (o, s) => {
    for (let i = 0; i < s.length; i++) dv.setUint8(o + i, s.charCodeAt(i));
  };
  wr(0, "RIFF");
  dv.setUint32(4, 36 + n * 2, true);
  wr(8, "WAVE");
  wr(12, "fmt ");
  dv.setUint32(16, 16, true);
  dv.setUint16(20, 1, true);
  dv.setUint16(22, 1, true);
  dv.setUint32(24, sampleRate, true);
  dv.setUint32(28, sampleRate * 2, true);
  dv.setUint16(32, 2, true);
  dv.setUint16(34, 16, true);
  wr(36, "data");
  dv.setUint32(40, n * 2, true);
  let off = 44;
  for (let i = 0; i < n; i++) {
    const sample = Number.isFinite(samples[i]) ? samples[i] : 0;
    const clamped = Math.max(-1, Math.min(1, sample));
    dv.setInt16(off, clamped < 0 ? Math.round(clamped * 0x8000) : Math.round(clamped * 0x7fff), true);
    off += 2;
  }
  return buf;
}

export function concatAudioClips(clips, sampleRate = SAMPLE_RATE, gapSec = 0.35) {
  const valid = (clips || []).filter((c) => c && c.length > 0);
  if (!valid.length) return new Float32Array(0);
  const gap = Math.max(0, Math.round(gapSec * sampleRate));
  let total = 0;
  for (let i = 0; i < valid.length; i++) {
    total += valid[i].length + (i < valid.length - 1 ? gap : 0);
  }
  const out = new Float32Array(total);
  let off = 0;
  for (let i = 0; i < valid.length; i++) {
    out.set(valid[i], off);
    off += valid[i].length + (i < valid.length - 1 ? gap : 0);
  }
  return out;
}

/** Resample mono PCM (e.g. 24 kHz KittenTTS -> 16 kHz Moonshine ASR) with linear interpolation. */
export function resamplePcm(samples, srcRate = SAMPLE_RATE, dstRate = 16000) {
  if (!(srcRate > 0) || !(dstRate > 0)) {
    throw new Error("Sample rates must be positive numbers");
  }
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

/**
 * Parse a multi-turn KittenTTS dialogue script:
 *   `Bella: Welcome to the tiny voice studio!`
 *   `Hugo [1.1x]: Running at twenty-seven megabytes locally.`
 */
export function parseDialogueScript(raw) {
  const aliasByLower = new Map(VOICES.map((v) => [v.alias.toLowerCase(), v.alias]));
  for (const v of VOICES) aliasByLower.set(v.key.toLowerCase(), v.alias);

  const lines = String(raw ?? "").split(/\r?\n/);
  const turns = [];
  for (const line of lines) {
    const trimmed = line.trim();
    if (!trimmed || trimmed.startsWith("#")) continue;
    const m = trimmed.match(/^([A-Za-z0-9-]+)(?:\s*\[(\d+(?:\.\d+)?)x?\])?\s*:\s*(.+)$/);
    if (m && aliasByLower.has(m[1].toLowerCase())) {
      const voice = aliasByLower.get(m[1].toLowerCase());
      const speed = m[2] ? Math.max(0.6, Math.min(1.6, Number(m[2]))) : 1.0;
      turns.push({ voice, speed, text: m[3].trim() });
    } else {
      turns.push({ voice: "Bella", speed: 1.0, text: trimmed });
    }
  }
  return turns;
}

/**
 * Compute Word Error Rate (WER), word match %, and word-level alignment ops between reference and
 * ASR hypothesis text.
 */
export function computeWer(reference, hypothesis) {
  const norm = (s) =>
    String(s ?? "")
      .toLowerCase()
      .replace(/[^a-z0-9\s']/g, " ")
      .replace(/\s+/g, " ")
      .trim()
      .split(" ")
      .filter(Boolean);

  const ref = norm(reference);
  const hyp = norm(hypothesis);
  const m = ref.length;
  const n = hyp.length;

  if (m === 0) {
    return {
      wer: n ? 1 : 0,
      matchPct: n ? 0 : 100,
      edits: n,
      refWords: 0,
      hypWords: n,
      ops: hyp.map((w) => ({ type: "ins", ref: null, hyp: w })),
    };
  }

  const dp = Array.from({ length: m + 1 }, () => new Uint16Array(n + 1));
  for (let i = 0; i <= m; i++) dp[i][0] = i;
  for (let j = 0; j <= n; j++) dp[0][j] = j;

  for (let i = 1; i <= m; i++) {
    for (let j = 1; j <= n; j++) {
      const cost = ref[i - 1] === hyp[j - 1] ? 0 : 1;
      dp[i][j] = Math.min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost);
    }
  }

  // Backtrack for visual word diff
  const ops = [];
  let i = m;
  let j = n;
  while (i > 0 || j > 0) {
    if (i > 0 && j > 0 && ref[i - 1] === hyp[j - 1] && dp[i][j] === dp[i - 1][j - 1]) {
      ops.push({ type: "eq", ref: ref[i - 1], hyp: hyp[j - 1] });
      i--;
      j--;
    } else if (i > 0 && j > 0 && dp[i][j] === dp[i - 1][j - 1] + 1) {
      ops.push({ type: "sub", ref: ref[i - 1], hyp: hyp[j - 1] });
      i--;
      j--;
    } else if (i > 0 && dp[i][j] === dp[i - 1][j] + 1) {
      ops.push({ type: "del", ref: ref[i - 1], hyp: null });
      i--;
    } else {
      ops.push({ type: "ins", ref: null, hyp: hyp[j - 1] });
      j--;
    }
  }
  ops.reverse();

  const edits = dp[m][n];
  const wer = edits / m;
  const matchPct = Math.max(0, Math.round((1 - wer) * 100));
  return {
    wer: Math.round(wer * 1000) / 1000,
    matchPct,
    edits,
    refWords: m,
    hypWords: n,
    ops,
  };
}
