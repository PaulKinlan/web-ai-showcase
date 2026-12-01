// Pure, zero-DOM DSP, G2P, NPZ, cue-sheet, timeline-stitching, WAV & SRT helpers for
// Voice Director (/showcases/voice-director/, standalone PWA: dub.webai.show).

export const CHATTERBOX_MODEL_ID = "ResembleAI/chatterbox-turbo-ONNX";
export const CHATTERBOX_COMMIT = "d21799bd0354adb85e348b8a0442a8405110a2cf";
export const CHATTERBOX_SIZE_MB = 561.8;
export const CHATTERBOX_DTYPE = "q4f16";
export const CHATTERBOX_RUNTIME = "Transformers.js 4.3.2 · WebGPU";

export const PICO_MODEL_ID = "KittenML/kitten-tts-2-pico";
export const PICO_COMMIT = "a5632deac7d92f6178db814d933eba746a97f2dc";
export const PICO_ONNX_FILE = "kitten_tts_2_pico_en.onnx";
export const PICO_VOICES_FILE = "voices_en.npz";
export const PICO_VOCAB_FILE = "vocab.json";
export const PICO_G2P_FILE = "g2p/cmu_misaki_us.json";
export const PICO_SIZE_MB = 13.5;
export const PICO_DTYPE = "int8";
export const PICO_RUNTIME = "ONNX Runtime Web 1.21.0 · WASM";

export const VAD_MODEL_ID = "onnx-community/silero-vad";
export const VAD_SIZE_MB = 2.2;
export const VAD_DTYPE = "fp32";
export const VAD_RUNTIME = "ONNX Runtime Web 1.20.1 · WASM";

export const FULL_PACK_SIZE_MB = Number((CHATTERBOX_SIZE_MB + PICO_SIZE_MB + VAD_SIZE_MB).toFixed(1));
export const CPU_PACK_SIZE_MB = Number((PICO_SIZE_MB + VAD_SIZE_MB).toFixed(1));

export const SAMPLE_RATE = 24000;
export const VAD_SAMPLE_RATE = 16000;
export const MAX_REF_SECONDS = 8.0;
export const MIN_REF_SECONDS = 1.0;
export const MAX_UPLOAD_BYTES = 24 * 1024 * 1024;
export const PICO_TRIM_TAIL_SAMPLES = 3600;
export const PICO_MAX_CHUNK_LEN = 320;

// Reuses ONLY existing ledgered audio assets (zero new audio files added to the repository).
export const REFERENCE_CLIPS = Object.freeze([
  Object.freeze({
    id: "libri-narrator",
    label: "LibriSpeech Narrator",
    meta: "4.9 s · Clean studio read · CC BY 4.0",
    src: "../../models/whisper-speech-to-text/libri-61-70968-0000-16k-mono.wav",
    attribution: "LibriSpeech test-clean 61-70968-0000 (OpenSLR SLR12, CC BY 4.0)",
  }),
  Object.freeze({
    id: "studio-speaker",
    label: "Studio Speaker Sample",
    meta: "Warm conversational tone · Repo ledgered",
    src: "../../models/speech-emotion-recognition/speech-sample.wav",
    attribution: "Existing ledgered speech-emotion-recognition reference clip",
  }),
]);

export const PICO_VOICES = Object.freeze([
  Object.freeze({ key: "eleanor", label: "Eleanor", tone: "Somber F" }),
  Object.freeze({ key: "edith", label: "Edith", tone: "Soft F" }),
  Object.freeze({ key: "otis", label: "Otis", tone: "Baritone M" }),
  Object.freeze({ key: "frank", label: "Frank", tone: "Grizzled M" }),
]);

export const PARALINGUISTIC_TAGS = Object.freeze([
  Object.freeze({ tag: "[sigh]", label: "Sigh", tokenId: 50268 }),
  Object.freeze({ tag: "[chuckle]", label: "Chuckle", tokenId: 50274 }),
  Object.freeze({ tag: "[laugh]", label: "Laugh", tokenId: 50275 }),
  Object.freeze({ tag: "[cough]", label: "Cough", tokenId: 50270 }),
  Object.freeze({ tag: "[gasp]", label: "Gasp", tokenId: 50273 }),
  Object.freeze({ tag: "[clear throat]", label: "Clear Throat", tokenId: 50267 }),
  Object.freeze({ tag: "[whispering]", label: "Whisper", tokenId: 50260 }),
  Object.freeze({ tag: "[dramatic]", label: "Dramatic", tokenId: 50262 }),
]);

const KNOWN_TAG_SET = new Set([
  "[angry]", "[fear]", "[surprised]", "[whispering]", "[advertisement]", "[dramatic]",
  "[narration]", "[crying]", "[happy]", "[sarcastic]", "[clear throat]", "[sigh]",
  "[shush]", "[cough]", "[groan]", "[sniff]", "[gasp]", "[chuckle]", "[laugh]",
]);

export const SCENE_PRESETS = Object.freeze([
  Object.freeze({
    id: "harbor-noir",
    title: "Harbor Noir",
    subtitle: "3 cues · Thriller cold open",
    gapSec: 0.35,
    cues: Object.freeze([
      Object.freeze({
        id: "cue-1",
        speaker: "NARRATOR",
        direction: "Quiet, measured",
        text: "Lights up on the harbor at dawn. [sigh] Nobody heard the fog bell ring twice.",
        picoVoice: "eleanor",
        speed: 1.0,
        temperature: 0.72,
      }),
      Object.freeze({
        id: "cue-2",
        speaker: "DETECTIVE",
        direction: "Wry realization",
        text: "Wait a second, [chuckle] you actually left the lantern burning on Pier Four.",
        picoVoice: "otis",
        speed: 1.02,
        temperature: 0.8,
      }),
      Object.freeze({
        id: "cue-3",
        speaker: "HARBOR MASTER",
        direction: "Urgent whisper",
        text: "[whispering] Check the manifest before the ferry clears the breakwater.",
        picoVoice: "frank",
        speed: 0.98,
        temperature: 0.76,
      }),
    ]),
  }),
  Object.freeze({
    id: "midnight-radio",
    title: "Midnight Radio",
    subtitle: "3 cues · Late-night booth",
    gapSec: 0.3,
    cues: Object.freeze([
      Object.freeze({
        id: "cue-1",
        speaker: "HOST",
        direction: "Warm on-air intro",
        text: "[clear throat] Good evening, night owls. You are tuned to Signal Ninety-Four.",
        picoVoice: "eleanor",
        speed: 1.0,
        temperature: 0.75,
      }),
      Object.freeze({
        id: "cue-2",
        speaker: "CALLER",
        direction: "Amused confession",
        text: "Honestly, [laugh] I only called because the streetlight outside just blinked in Morse code.",
        picoVoice: "edith",
        speed: 1.05,
        temperature: 0.85,
      }),
      Object.freeze({
        id: "cue-3",
        speaker: "PRODUCER",
        direction: "Surprised cue",
        text: "[gasp] Hold line two, we have the observatory calling in right now.",
        picoVoice: "otis",
        speed: 1.04,
        temperature: 0.82,
      }),
    ]),
  }),
  Object.freeze({
    id: "audiobook-chapter",
    title: "Audiobook Chapter",
    subtitle: "3 cues · Literary fiction",
    gapSec: 0.45,
    cues: Object.freeze([
      Object.freeze({
        id: "cue-1",
        speaker: "CHAPTER ONE",
        direction: "Reflective opening",
        text: "By October, the clockmaker's ledger held more apologies than repairs. [sigh]",
        picoVoice: "edith",
        speed: 0.96,
        temperature: 0.7,
      }),
      Object.freeze({
        id: "cue-2",
        speaker: "APPRENTICE",
        direction: "Quiet wonder",
        text: "[dramatic] Look closely at the brass escapement; every tooth is engraved with a date.",
        picoVoice: "eleanor",
        speed: 0.98,
        temperature: 0.78,
      }),
      Object.freeze({
        id: "cue-3",
        speaker: "CLOCKMAKER",
        direction: "Warm dry humor",
        text: "[chuckle] Time never goes missing, child. People simply misplace their patience.",
        picoVoice: "frank",
        speed: 0.95,
        temperature: 0.74,
      }),
    ]),
  }),
]);

export function clamp(value, min, max) {
  const n = Number(value);
  if (!Number.isFinite(n)) return min;
  return Math.max(min, Math.min(max, n));
}

export function getScenePreset(id) {
  return SCENE_PRESETS.find((s) => s.id === id) || SCENE_PRESETS[0];
}

export function getReferenceClip(id) {
  return REFERENCE_CLIPS.find((r) => r.id === id) || REFERENCE_CLIPS[0];
}

export function getPicoVoice(key) {
  const norm = String(key || "").trim().toLowerCase();
  return PICO_VOICES.find((v) => v.key === norm) || PICO_VOICES[0];
}

// ── Paralinguistic Tag Extraction, Stripping & Cursor Insertion ─────────────

export function extractParalinguisticTags(text) {
  const matches = String(text ?? "").match(/\[[a-zA-Z ]+\]/g) || [];
  return matches
    .map((m) => m.toLowerCase())
    .filter((m) => KNOWN_TAG_SET.has(m));
}

export function stripParalinguisticTags(text) {
  return String(text ?? "")
    .replace(/\[[a-zA-Z ]+\]/g, (hit) => (KNOWN_TAG_SET.has(hit.toLowerCase()) ? " " : hit))
    .replace(/\s+([,.;:!?])/g, "$1")
    .replace(/\s+/g, " ")
    .trim();
}

export function insertTagAtCursor(text, tag, selStart = null, selEnd = null) {
  const src = String(text ?? "");
  const cleanTag = String(tag ?? "").trim();
  if (!cleanTag) return { text: src, cursor: src.length };
  const start = selStart == null ? src.length : clamp(Math.trunc(selStart), 0, src.length);
  const end = selEnd == null ? start : clamp(Math.trunc(selEnd), start, src.length);
  const before = src.slice(0, start);
  const after = src.slice(end);
  const needLeadSpace = before.length > 0 && !/\s$/.test(before);
  const needTrailSpace = after.length > 0 && !/^[\s,.;:!?]/.test(after);
  const insert = `${needLeadSpace ? " " : ""}${cleanTag}${needTrailSpace ? " " : ""}`;
  return {
    text: `${before}${insert}${after}`,
    cursor: before.length + insert.length,
  };
}

// ── Kitten TTS 2 Pico Text Normalization & Misaki US G2P ────────────────────

const ONES = [
  "", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
  "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
  "seventeen", "eighteen", "nineteen",
];
const TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"];
const SCALES = ["", "thousand", "million", "billion"];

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

export function normalizeEnglishForPico(raw) {
  let text = stripParalinguisticTags(raw)
    .normalize("NFKC")
    .replace(/[\u2018\u2019]/g, "'")
    .replace(/[\u201C\u201D]/g, '"')
    .replace(/\u2013/g, " — ")
    .replace(/\s+/g, " ")
    .trim();
  if (!text) return "";
  text = text
    .replace(/\bDr\./gi, "Doctor")
    .replace(/\bMr\./gi, "Mister")
    .replace(/\bMrs\./gi, "Missus")
    .replace(/\bMs\./gi, "Miz")
    .replace(/\bSt\./gi, "Saint")
    .replace(/\b(\d+)\.(\d+)\b/g, (_, a, b) => `${numberToWords(Number(a))} point ${[...b].map((d) => (d === "0" ? "zero" : ONES[Number(d)])).join(" ")}`)
    .replace(/\b(\d{1,9})\b/g, (_, num) => numberToWords(Number(num)));
  return text.replace(/\s+/g, " ").trim();
}

export function splitTextForPico(text, maxLen = PICO_MAX_CHUNK_LEN) {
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

// Lightweight fallback Misaki approximation for rare English words absent from cmu_misaki_us.json.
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
  if (dict[lower]) return dict[lower];
  // Handle hyphenated compounds or possessive/plural suffixes cleanly.
  if (lower.includes("-")) {
    const parts = lower.split("-").filter(Boolean);
    const mapped = parts.map((p) => dict[p] || fallbackWordToMisaki(p));
    return mapped.join(" ");
  }
  if (lower.endsWith("'s") && dict[lower.slice(0, -2)]) {
    return `${dict[lower.slice(0, -2)]}z`;
  }
  if (lower.endsWith("s") && lower.length > 3 && dict[lower.slice(0, -1)]) {
    return `${dict[lower.slice(0, -1)]}z`;
  }
  if (lower.endsWith("ed") && lower.length > 4 && dict[lower.slice(0, -2)]) {
    return `${dict[lower.slice(0, -2)]}d`;
  }
  if (lower.endsWith("ing") && lower.length > 5 && dict[lower.slice(0, -3)]) {
    return `${dict[lower.slice(0, -3)]}ɪŋ`;
  }
  return null;
}

export function textToMisakiIpa(text, cmuDict) {
  const tokens = String(text ?? "").match(/[A-Za-z]+(?:[-'][A-Za-z]+)*|[^\sA-Za-z]+/g) || [];
  const ipaParts = [];
  const oov = [];
  for (const tok of tokens) {
    if (/^[A-Za-z]/.test(tok)) {
      const hit = lookupMisakiWord(tok, cmuDict);
      if (hit) {
        ipaParts.push(hit);
      } else {
        oov.push(tok);
        const fb = fallbackWordToMisaki(tok);
        if (fb) ipaParts.push(fb);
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
  return { ipa, oov };
}

export function ipaToPicoTokenIds(ipa, vocab) {
  const ids = [0];
  const skipped = [];
  for (const ch of String(ipa ?? "")) {
    const idx = vocab?.[ch];
    if (idx !== undefined) ids.push(idx);
    else skipped.push(ch);
  }
  ids.push(0);
  const tensorData = new BigInt64Array(ids.length);
  for (let i = 0; i < ids.length; i++) tensorData[i] = BigInt(ids[i]);
  return { ids, tensorData, skipped };
}

// ── Pure-JS NumPy .npy & ZIP64-aware .npz Parser (for voices_en.npz) ────────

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
    headerLen = dv.getUint32(8, true);
    headerOffset = 12;
  } else {
    throw new Error(`Unsupported NPY major version: ${major}`);
  }
  const dataOffset = headerOffset + headerLen;
  const headerText = new TextDecoder("latin1").decode(bytes.subarray(headerOffset, dataOffset)).trim();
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
    const aligned = new Uint8Array(byteLen);
    aligned.set(rawPayload.subarray(0, byteLen));
    data = new Float32Array(aligned.buffer);
  } else if (descr === "<f8") {
    const byteLen = elemCount * 8;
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
    data,
  };
}

async function inflateRaw(compressed) {
  const stream = new Blob([compressed]).stream().pipeThrough(new DecompressionStream("deflate-raw"));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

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
        if (uncompSize === 0xffffffff && p + 8 <= eo + 4 + elen) { uncompSize = Number(dv.getBigUint64(p, true)); p += 8; }
        if (compSize === 0xffffffff && p + 8 <= eo + 4 + elen) { compSize = Number(dv.getBigUint64(p, true)); p += 8; }
        if (localOff === 0xffffffff && p + 8 <= eo + 4 + elen) { localOff = Number(dv.getBigUint64(p, true)); p += 8; }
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
  const rows = voiceMatrix.rows || Math.floor(voiceMatrix.data.length / voiceMatrix.cols);
  const cols = voiceMatrix.cols;
  const refId = clamp(Math.trunc(Number(textLength) || 0), 0, Math.max(0, rows - 1));
  const start = refId * cols;
  const style = new Float32Array(cols);
  style.set(voiceMatrix.data.subarray(start, start + cols));
  return { refId, rows, cols, style };
}

// ── Audio DSP, VAD Speech Window, Stitching, WAV & SRT Exports ──────────────

export function resampleLinear(samples, srcRate, dstRate) {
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

export function trimAudioWindow(samples, sampleRate, startSec, endSec) {
  if (!samples || !samples.length) return new Float32Array(0);
  const dur = samples.length / sampleRate;
  const s = clamp(startSec, 0, Math.max(0, dur - 0.1));
  const e = clamp(endSec, s + 0.1, dur);
  const i0 = Math.floor(s * sampleRate);
  const i1 = Math.min(samples.length, Math.ceil(e * sampleRate));
  return Float32Array.from(samples.subarray(i0, i1));
}

export function deriveCleanSpeechWindow(segments, durationSec, maxSec = MAX_REF_SECONDS) {
  const dur = Math.max(0.1, Number(durationSec) || 0.1);
  const valid = (segments || []).filter((s) => Number.isFinite(s.start) && Number.isFinite(s.end) && s.end > s.start);
  if (!valid.length) {
    return {
      startSec: 0,
      endSec: Math.min(dur, maxSec),
      speechSec: 0,
      speechCount: 0,
    };
  }
  const firstStart = clamp(valid[0].start, 0, dur);
  let chosenEnd = clamp(valid[valid.length - 1].end, firstStart + 0.2, dur);
  if (chosenEnd - firstStart > maxSec) {
    chosenEnd = Math.min(dur, firstStart + maxSec);
  }
  if (chosenEnd - firstStart < MIN_REF_SECONDS && dur >= MIN_REF_SECONDS) {
    chosenEnd = Math.min(dur, firstStart + MIN_REF_SECONDS);
  }
  const speechSec = valid.reduce((acc, s) => acc + Math.max(0, s.end - s.start), 0);
  return {
    startSec: Math.round(firstStart * 100) / 100,
    endSec: Math.round(chosenEnd * 100) / 100,
    speechSec: Math.round(speechSec * 100) / 100,
    speechCount: valid.length,
  };
}

export function computeAudioStats(samples) {
  if (!samples || !samples.length) return { rms: 0, peak: 0, nan: 0, finite: true };
  let sumSq = 0;
  let peak = 0;
  let nan = 0;
  for (let i = 0; i < samples.length; i++) {
    const v = samples[i];
    if (!Number.isFinite(v)) {
      nan += 1;
      continue;
    }
    sumSq += v * v;
    const a = Math.abs(v);
    if (a > peak) peak = a;
  }
  return {
    rms: Math.round(Math.sqrt(sumSq / samples.length) * 10000) / 10000,
    peak: Math.round(peak * 10000) / 10000,
    nan,
    finite: nan === 0,
  };
}

export function computeWaveformPeaks(samples, bucketCount = 120) {
  const n = Math.max(1, Math.trunc(bucketCount));
  const peaks = new Float32Array(n);
  if (!samples || !samples.length) return peaks;
  const step = samples.length / n;
  for (let b = 0; b < n; b++) {
    const s = Math.floor(b * step);
    const e = Math.min(samples.length, Math.max(s + 1, Math.floor((b + 1) * step)));
    let maxVal = 0;
    for (let i = s; i < e; i++) {
      const a = Math.abs(samples[i]);
      if (Number.isFinite(a) && a > maxVal) maxVal = a;
    }
    peaks[b] = maxVal;
  }
  return peaks;
}

export function trimWaveformTail(samples, trimSamples = PICO_TRIM_TAIL_SAMPLES) {
  if (!samples || !samples.length) return new Float32Array(0);
  if (samples.length <= trimSamples + 1200) return Float32Array.from(samples);
  return Float32Array.from(samples.subarray(0, samples.length - trimSamples));
}

export function stitchCueTakes(takes, sampleRate = SAMPLE_RATE, gapSec = 0.35) {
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
      cueId: t.cueId,
      index: i + 1,
      speaker: t.speaker || `CUE ${i + 1}`,
      text: t.text || "",
      mode: t.mode || "draft",
      startSec,
      endSec,
      durationSec: endSec - startSec,
    });
    off += t.pcm.length + (i < ready.length - 1 ? gapSamples : 0);
  }
  return {
    pcm,
    sampleRate,
    durationSec: total / sampleRate,
    segments,
  };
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

export function formatTimecode(sec) {
  const s = Math.max(0, Number(sec) || 0);
  const mins = Math.floor(s / 60);
  const rem = s - mins * 60;
  return `${String(mins).padStart(2, "0")}:${rem.toFixed(1).padStart(4, "0")}`;
}

export function formatSrtTimestamp(sec) {
  const totalMs = Math.max(0, Math.round((Number(sec) || 0) * 1000));
  const hrs = Math.floor(totalMs / 3600000);
  const mins = Math.floor((totalMs % 3600000) / 60000);
  const secs = Math.floor((totalMs % 60000) / 1000);
  const ms = totalMs % 1000;
  return `${String(hrs).padStart(2, "0")}:${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")},${String(ms).padStart(3, "0")}`;
}

export function buildSrtFromTimeline(segments) {
  if (!Array.isArray(segments) || !segments.length) return "";
  return segments
    .map((seg, idx) => {
      const cleanLine = stripParalinguisticTags(seg.text || "") || String(seg.text || "").trim();
      const speaker = String(seg.speaker || "").trim();
      const caption = speaker ? `${speaker}: ${cleanLine}` : cleanLine;
      return `${idx + 1}\n${formatSrtTimestamp(seg.startSec)} --> ${formatSrtTimestamp(seg.endSec)}\n${caption}\n`;
    })
    .join("\n");
}

export function sanitizeReportText(value) {
  const cleaned = String(value ?? "")
    .replace(/[\u0000-\u001f\u007f]+/g, " ")
    .replace(/\s+/g, " ")
    .trim();
  if (/^[=+\-@\t\r]/.test(cleaned)) return `'${cleaned}`;
  return cleaned;
}

export function buildDirectorSessionJson({
  sceneTitle = "",
  referenceLabel = "",
  trimWindow = null,
  gapSec = 0.35,
  cues = [],
  timelineSegments = [],
  diagnostics = {},
} = {}) {
  const payload = {
    schema: "webai.voice-director-session.v1",
    generatedAt: new Date().toISOString(),
    scene: sanitizeReportText(sceneTitle),
    referenceVoice: {
      label: sanitizeReportText(referenceLabel),
      startSec: trimWindow?.startSec ?? 0,
      endSec: trimWindow?.endSec ?? 0,
      speechRatio: trimWindow?.speechRatio ?? null,
    },
    gapSec,
    cues: (cues || []).map((c, idx) => ({
      index: idx + 1,
      id: sanitizeReportText(c.id),
      speaker: sanitizeReportText(c.speaker),
      direction: sanitizeReportText(c.direction),
      text: sanitizeReportText(c.text),
      paralinguisticTags: extractParalinguisticTags(c.text),
      picoVoice: sanitizeReportText(c.picoVoice),
      speed: Number(c.speed) || 1.0,
      temperature: Number(c.temperature) || 0.75,
      activeTake: c.activeTake || null,
    })),
    timeline: (timelineSegments || []).map((s) => ({
      cueId: sanitizeReportText(s.cueId),
      speaker: sanitizeReportText(s.speaker),
      mode: s.mode,
      startSec: Math.round((s.startSec || 0) * 1000) / 1000,
      endSec: Math.round((s.endSec || 0) * 1000) / 1000,
    })),
    models: {
      stage1VoiceCloning: { id: CHATTERBOX_MODEL_ID, dtype: CHATTERBOX_DTYPE, sizeMB: CHATTERBOX_SIZE_MB, license: "MIT" },
      stage2DraftTts: { id: PICO_MODEL_ID, dtype: PICO_DTYPE, sizeMB: PICO_SIZE_MB, license: "Apache-2.0" },
      stage3Vad: { id: VAD_MODEL_ID, dtype: VAD_DTYPE, sizeMB: VAD_SIZE_MB, license: "MIT" },
    },
    diagnostics,
  };
  return JSON.stringify(payload, null, 2);
}
