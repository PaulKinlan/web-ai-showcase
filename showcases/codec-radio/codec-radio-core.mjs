// Pure, browser-free codec framing, 12-bit bitpacking, Base64URL #p= postcard protocol,
// 16-byte WeSpeaker SimHash voiceprint seal, DSP resampling/SNR/WAV encoding, and
// formula-safe export helpers for /showcases/codec-radio/ ("Codec Radio").
// Zero DOM or Web Worker dependencies so every function is deterministically unit-testable in Node.

export const SNAC_SAMPLE_RATE = 24000;
export const SPEECH_SAMPLE_RATE = 16000;
export const ENCODER_HOP = 512;
export const COARSE_HOP = 2048; // 24000 / 2048 = 11.71875 Hz (~12 Hz coarse frame = 85.33 ms)
export const CODEBOOK_SIZE = 4096;
export const BITS_PER_TOKEN = 12;
export const RAW_PCM16_BPS = SNAC_SAMPLE_RATE * 16; // 384,000 bps (384 kbps)

export const POSTCARD_MAGIC = "CR01";
export const HEADER_BYTES = 12;
export const VOICEPRINT_BYTES = 16;
export const VOICEPRINT_BITS = VOICEPRINT_BYTES * 8;
export const CRC_BYTES = 2;
export const MAX_COARSE_FRAMES = 144; // ~12.29 s max @ 24 kHz
export const MAX_POSTCARD_SAMPLES = SNAC_SAMPLE_RATE * 12; // 288,000 samples (12.0 s)
export const MAX_HASH_CHARS = 4096;

export const FLAG_L0 = 0x01;
export const FLAG_L1 = 0x02;
export const FLAG_L2 = 0x04;
export const FLAG_VOICEPRINT = 0x08;
export const FLAG_TURN_COMPLETE = 0x10;
export const FLAG_HAS_TURN = 0x20;
export const FLAG_RESERVED_MASK = 0xc0;

export const DEFAULT_TURN_THRESHOLD = 0.5;
export const DEFAULT_VOICEPRINT_THRESHOLD = 0.5;
export const EMBEDDING_DIM = 256;

export const CODEC_ONLY_MB = 80.3;
export const FULL_STACK_MB = 95.6;

export const STAGE_IDS = Object.freeze(["snac", "turn", "speaker"]);

export const STAGE_SPECS = Object.freeze([
  Object.freeze({
    id: "snac",
    order: 1,
    title: "Neural Audio Codec",
    shortLabel: "SNAC 24kHz",
    modelId: "onnx-community/snac_24khz-ONNX",
    upstream: "hubertsiuzdak/snac_24khz",
    runtime: "transformers.js",
    dtype: "fp32",
    sizeMB: 80.3,
    license: "MIT",
    role: "Encodes 24 kHz speech into 3 hierarchical 12-bit codebooks (~1 kbps) and decodes #p= links back to audio.",
  }),
  Object.freeze({
    id: "turn",
    order: 2,
    title: "Semantic Turn Gate",
    shortLabel: "Smart-Turn v3",
    modelId: "onnx-community/smart-turn-v3-ONNX",
    upstream: "pipecat-ai/smart-turn-v3",
    runtime: "onnxruntime-web",
    dtype: "q8",
    sizeMB: 8.6,
    license: "BSD-2-Clause",
    role: "Classifies semantic end-of-turn completeness on 16 kHz audio (Ready to Transmit vs Mid-Sentence Hold).",
  }),
  Object.freeze({
    id: "speaker",
    order: 3,
    title: "Speaker Voiceprint Seal",
    shortLabel: "WeSpeaker ResNet34-LM",
    modelId: "onnx-community/wespeaker-voxceleb-resnet34-LM",
    upstream: "Wespeaker/wespeaker-voxceleb-resnet34-LM",
    runtime: "transformers.js",
    dtype: "q8",
    sizeMB: 6.69,
    license: "CC-BY-4.0",
    role: "Extracts 256-d x-vectors to embed a 16-byte voiceprint seal inside every postcard and verify fidelity.",
  }),
]);

export const STAGE_BY_ID = Object.freeze(
  Object.fromEntries(STAGE_SPECS.map((s) => [s.id, s])),
);

export const CODEBOOK_TIERS = Object.freeze([
  Object.freeze({
    index: 0,
    key: "L0",
    name: "L0 · Coarse (12 Hz)",
    shortName: "L0 Coarse",
    hzLabel: "12 Hz",
    nominalHz: SNAC_SAMPLE_RATE / 2048,
    hopSamples: 2048,
    multiplier: 1,
    role: "Global prosody, rhythm & speaker timbre",
  }),
  Object.freeze({
    index: 1,
    key: "L1",
    name: "L1 · Mid (24 Hz)",
    shortName: "L1 Mid",
    hzLabel: "24 Hz",
    nominalHz: SNAC_SAMPLE_RATE / 1024,
    hopSamples: 1024,
    multiplier: 2,
    role: "Syllable cadence, vowel formants & pitch contour",
  }),
  Object.freeze({
    index: 2,
    key: "L2",
    name: "L2 · Fine (48 Hz)",
    shortName: "L2 Fine",
    hzLabel: "48 Hz",
    nominalHz: SNAC_SAMPLE_RATE / 512,
    hopSamples: 512,
    multiplier: 4,
    role: "Consonant crispness, fricatives & high-frequency detail",
  }),
]);

/**
 * Curated licensed repository speech presets (sliced client-side to crisp 2-5 s radio messages).
 * Reuses ONLY existing verified repo WAV files — zero new bundled audio files.
 */
export const CURATED_PRESETS = Object.freeze([
  Object.freeze({
    id: "libri-complete",
    title: "Robin Hood · Complete",
    subtitle: "4.9 s · Complete · CC BY 4.0",
    speakerId: "libri",
    speakerLabel: "LibriSpeech Narrator",
    sourcePath: "models/whisper-speech-to-text/libri-61-70968-0000-16k-mono.wav",
    relPath: "../../models/whisper-speech-to-text/libri-61-70968-0000-16k-mono.wav",
    startSec: 0.0,
    endSec: 4.91,
    expectedTurn: "complete",
    transcript:
      "“He began a confused complaint against the wizard, who had vanished behind the curtain on the left.”",
    attribution:
      "LibriSpeech test-clean 61-70968-0000 — Paul-Gabriel Wiener reading Robin Hood (Panayotov et al., OpenSLR SLR12, CC BY 4.0), resampled locally to 24 kHz.",
  }),
  Object.freeze({
    id: "jfk-complete",
    title: "JFK · Ask Not",
    subtitle: "3.9 s · Complete · Public Domain",
    speakerId: "jfk",
    speakerLabel: "John F. Kennedy (1961)",
    sourcePath: "models/whisper-speech-to-text/jfk.wav",
    relPath: "../../models/whisper-speech-to-text/jfk.wav",
    startSec: 7.1,
    endSec: 11.0,
    expectedTurn: "complete",
    transcript: "“…ask what you can do for your country.”",
    attribution:
      "John F. Kennedy Inaugural Address excerpt (20 Jan 1961) — Public Domain (U.S. federal government work), resampled locally to 24 kHz.",
  }),
  Object.freeze({
    id: "libri-mid",
    title: "Robin Hood · Mid-Cut",
    subtitle: "2.0 s · Mid-Sentence · CC BY 4.0",
    speakerId: "libri",
    speakerLabel: "LibriSpeech Narrator",
    sourcePath: "models/whisper-speech-to-text/libri-61-70968-0000-16k-mono.wav",
    relPath: "../../models/whisper-speech-to-text/libri-61-70968-0000-16k-mono.wav",
    startSec: 0.0,
    endSec: 1.98,
    expectedTurn: "incomplete",
    transcript: "“He began a confused complaint against…”",
    attribution:
      "LibriSpeech test-clean 61-70968-0000 (first 2.0 s slice) — Paul-Gabriel Wiener (OpenSLR SLR12, CC BY 4.0), resampled locally to 24 kHz.",
  }),
  Object.freeze({
    id: "jfk-mid",
    title: "JFK · Mid-Clause",
    subtitle: "3.4 s · Mid-Sentence · Public Domain",
    speakerId: "jfk",
    speakerLabel: "John F. Kennedy (1961)",
    sourcePath: "models/whisper-speech-to-text/jfk.wav",
    relPath: "../../models/whisper-speech-to-text/jfk.wav",
    startSec: 0.0,
    endSec: 3.4,
    expectedTurn: "incomplete",
    transcript: "“And so, my fellow Americans: ask not what your country…”",
    attribution:
      "John F. Kennedy Inaugural Address opening slice (20 Jan 1961) — Public Domain (U.S. federal government work), resampled locally to 24 kHz.",
  }),
]);

export function getPresetById(id) {
  return CURATED_PRESETS.find((p) => p.id === id) || CURATED_PRESETS[0];
}

// ── 1. Core Math & Multi-Scale SNAC Codebook Utilities ──────────────────────

export function clamp(value, min, max, fallback = min) {
  const n = Number(value);
  if (!Number.isFinite(n)) return fallback;
  return Math.min(max, Math.max(min, n));
}

export function clampCode(value) {
  const n = typeof value === "bigint" ? Number(value) : Number(value);
  if (!Number.isFinite(n)) return 0;
  const rounded = Math.round(n);
  if (rounded < 0) return 0;
  if (rounded >= CODEBOOK_SIZE) return CODEBOOK_SIZE - 1;
  return rounded;
}

/** Enforce SNAC's strict 1 : 2 : 4 multi-scale tier lengths and 12-bit range [0, 4095]. */
export function normalizeCodeTiers(codes) {
  if (!Array.isArray(codes) || codes.length !== 3) {
    throw new Error("SNAC codes must be an array of 3 codebook tiers [L0, L1, L2].");
  }
  const c0 = codes[0];
  const c1 = codes[1];
  const c2 = codes[2];
  const len0 = Math.min(
    c0?.length || 0,
    Math.floor((c1?.length || 0) / 2),
    Math.floor((c2?.length || 0) / 4),
  );
  if (len0 <= 0) {
    throw new Error("SNAC code tiers must be non-empty and satisfy 1 : 2 : 4 alignment.");
  }
  const out0 = new Int32Array(len0);
  const out1 = new Int32Array(len0 * 2);
  const out2 = new Int32Array(len0 * 4);
  for (let i = 0; i < len0; i++) out0[i] = clampCode(c0[i]);
  for (let i = 0; i < len0 * 2; i++) out1[i] = clampCode(c1[i]);
  for (let i = 0; i < len0 * 4; i++) out2[i] = clampCode(c2[i]);
  return [out0, out1, out2];
}

/** Zero out disabled SNAC codebook tiers cleanly while preserving exact 1 : 2 : 4 alignment. */
export function applyTierAblation(codes, activeTiers = [true, true, true]) {
  const norm = normalizeCodeTiers(codes);
  const active = [0, 1, 2].map((i) => activeTiers[i] !== false);
  const out = norm.map((tier, idx) => {
    const copy = new Int32Array(tier);
    if (!active[idx]) copy.fill(0);
    return copy;
  });
  return { codes: out, activeTiers: active };
}

// ── 2. CRC-16/CCITT-FALSE, 12-Bit Token Bitpacker & Base64URL #p= Framing ───

/** Compute deterministic CRC-16/CCITT-FALSE checksum (poly 0x1021, init 0xffff). */
export function crc16Ccitt(bytes) {
  const arr = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes || []);
  let crc = 0xffff;
  for (let i = 0; i < arr.length; i++) {
    crc ^= arr[i] << 8;
    for (let bit = 0; bit < 8; bit++) {
      if (crc & 0x8000) {
        crc = ((crc << 1) ^ 0x1021) & 0xffff;
      } else {
        crc = (crc << 1) & 0xffff;
      }
    }
  }
  return crc;
}

/** Tightly bitpack K 12-bit unsigned integers [0..4095] into ceil(K * 12 / 8) bytes. */
export function pack12BitTokens(tokens) {
  const count = tokens?.length || 0;
  const byteLen = Math.ceil((count * 12) / 8);
  const out = new Uint8Array(byteLen);
  let outPos = 0;
  let i = 0;
  while (i + 1 < count) {
    const a = clampCode(tokens[i]);
    const b = clampCode(tokens[i + 1]);
    out[outPos++] = (a >> 4) & 0xff;
    out[outPos++] = ((a & 0x0f) << 4) | ((b >> 8) & 0x0f);
    out[outPos++] = b & 0xff;
    i += 2;
  }
  if (i < count) {
    const a = clampCode(tokens[i]);
    out[outPos++] = (a >> 4) & 0xff;
    out[outPos++] = (a & 0x0f) << 4;
  }
  return out;
}

/** Unpack exact `count` 12-bit unsigned integers [0..4095] from tightly packed bytes. */
export function unpack12BitTokens(bytes, count) {
  const n = Math.max(0, Math.trunc(Number(count) || 0));
  const expectedBytes = Math.ceil((n * 12) / 8);
  const arr = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes || []);
  if (arr.byteLength < expectedBytes) {
    throw new Error(`Truncated 12-bit token stream (expected ${expectedBytes} B, got ${arr.byteLength} B).`);
  }
  const out = new Int32Array(n);
  let inPos = 0;
  let i = 0;
  while (i + 1 < n) {
    const b0 = arr[inPos++];
    const b1 = arr[inPos++];
    const b2 = arr[inPos++];
    out[i++] = (b0 << 4) | (b1 >> 4);
    out[i++] = ((b1 & 0x0f) << 8) | b2;
  }
  if (i < n) {
    const b0 = arr[inPos++];
    const b1 = arr[inPos++];
    out[i++] = (b0 << 4) | (b1 >> 4);
  }
  return out;
}

const B64URL_ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
const B64URL_LOOKUP = (() => {
  const table = new Int16Array(128).fill(-1);
  for (let i = 0; i < B64URL_ALPHABET.length; i++) {
    table[B64URL_ALPHABET.charCodeAt(i)] = i;
  }
  return table;
})();

/** Pure RFC 4648 §5 Base64URL encoder (unpadded, deterministic across Node and browsers). */
export function encodeBase64Url(bytes) {
  const arr = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes || []);
  let out = "";
  let i = 0;
  for (; i + 2 < arr.length; i += 3) {
    const n = (arr[i] << 16) | (arr[i + 1] << 8) | arr[i + 2];
    out +=
      B64URL_ALPHABET[(n >> 18) & 63] +
      B64URL_ALPHABET[(n >> 12) & 63] +
      B64URL_ALPHABET[(n >> 6) & 63] +
      B64URL_ALPHABET[n & 63];
  }
  const rem = arr.length - i;
  if (rem === 1) {
    const n = arr[i] << 16;
    out += B64URL_ALPHABET[(n >> 18) & 63] + B64URL_ALPHABET[(n >> 12) & 63];
  } else if (rem === 2) {
    const n = (arr[i] << 16) | (arr[i + 1] << 8);
    out +=
      B64URL_ALPHABET[(n >> 18) & 63] +
      B64URL_ALPHABET[(n >> 12) & 63] +
      B64URL_ALPHABET[(n >> 6) & 63];
  }
  return out;
}

/** Strict RFC 4648 §5 Base64URL decoder rejecting invalid chars, trailing garbage, or illegal lengths. */
export function decodeBase64Url(input) {
  if (typeof input !== "string" || input.length === 0) {
    throw new Error("Base64URL payload is empty.");
  }
  if (input.length % 4 === 1) {
    throw new Error("Invalid Base64URL payload length.");
  }
  const outLen = Math.floor((input.length * 3) / 4);
  const out = new Uint8Array(outLen);
  let outPos = 0;
  let i = 0;
  while (i < input.length) {
    const c0 = input.charCodeAt(i);
    const c1 = input.charCodeAt(i + 1);
    const v0 = c0 < 128 ? B64URL_LOOKUP[c0] : -1;
    const v1 = c1 < 128 ? B64URL_LOOKUP[c1] : -1;
    if (v0 < 0 || v1 < 0) throw new Error("Postcard payload contains invalid Base64URL characters.");

    if (i + 2 >= input.length) {
      if ((v1 & 0x0f) !== 0) throw new Error("Non-canonical Base64URL trailing bits.");
      out[outPos++] = (v0 << 2) | (v1 >> 4);
      break;
    }
    const c2 = input.charCodeAt(i + 2);
    const v2 = c2 < 128 ? B64URL_LOOKUP[c2] : -1;
    if (v2 < 0) throw new Error("Postcard payload contains invalid Base64URL characters.");

    if (i + 3 >= input.length) {
      if ((v2 & 0x03) !== 0) throw new Error("Non-canonical Base64URL trailing bits.");
      out[outPos++] = (v0 << 2) | (v1 >> 4);
      out[outPos++] = ((v1 & 0x0f) << 4) | (v2 >> 2);
      break;
    }
    const c3 = input.charCodeAt(i + 3);
    const v3 = c3 < 128 ? B64URL_LOOKUP[c3] : -1;
    if (v3 < 0) throw new Error("Postcard payload contains invalid Base64URL characters.");

    out[outPos++] = (v0 << 2) | (v1 >> 4);
    out[outPos++] = ((v1 & 0x0f) << 4) | (v2 >> 2);
    out[outPos++] = ((v2 & 0x03) << 6) | v3;
    i += 4;
  }
  return out;
}

/**
 * Pack SNAC 3-tier discrete codes + optional 16-byte WeSpeaker voiceprint digest + Smart-Turn badge
 * into a self-validating binary CR01 frame with CRC-16 checksum.
 */
export function packPostcard({
  codes,
  activeTiers = [true, true, true],
  targetSamples = null,
  voiceprintDigest = null,
  turnProb = null,
  turnComplete = null,
}) {
  const norm = normalizeCodeTiers(codes);
  const coarseFrames = norm[0].length;
  if (coarseFrames < 1 || coarseFrames > MAX_COARSE_FRAMES) {
    throw new Error(`Postcard length out of bounds (${coarseFrames} frames; max ${MAX_COARSE_FRAMES}).`);
  }

  const active = [0, 1, 2].map((i) => activeTiers[i] !== false);
  if (!active[0] && !active[1] && !active[2]) {
    throw new Error("Enable at least one SNAC codebook tier (L0, L1, or L2) to pack a postcard.");
  }

  const maxSamples = Math.min(MAX_POSTCARD_SAMPLES, coarseFrames * COARSE_HOP);
  const resolvedSamples = Number.isFinite(Number(targetSamples)) && Number(targetSamples) > 0
    ? Math.min(maxSamples, Math.max(1, Math.round(Number(targetSamples))))
    : maxSamples;

  let digest = null;
  if (voiceprintDigest != null) {
    const arr = voiceprintDigest instanceof Uint8Array ? voiceprintDigest : new Uint8Array(voiceprintDigest);
    if (arr.byteLength !== VOICEPRINT_BYTES) {
      throw new Error(`Voiceprint digest must be exactly ${VOICEPRINT_BYTES} bytes (got ${arr.byteLength}).`);
    }
    digest = arr;
  }

  let flags = 0;
  if (active[0]) flags |= FLAG_L0;
  if (active[1]) flags |= FLAG_L1;
  if (active[2]) flags |= FLAG_L2;
  if (digest) flags |= FLAG_VOICEPRINT;

  const hasTurn = turnProb != null && Number.isFinite(Number(turnProb));
  let turnProbByte = 0;
  if (hasTurn) {
    flags |= FLAG_HAS_TURN;
    const p = clamp(turnProb, 0, 1, 0);
    turnProbByte = Math.round(p * 255);
    const isComplete = turnComplete != null ? Boolean(turnComplete) : p >= DEFAULT_TURN_THRESHOLD;
    if (isComplete) flags |= FLAG_TURN_COMPLETE;
  }

  // Concatenate active tier tokens in deterministic L0 -> L1 -> L2 order
  const totalActiveTokens =
    (active[0] ? coarseFrames : 0) +
    (active[1] ? coarseFrames * 2 : 0) +
    (active[2] ? coarseFrames * 4 : 0);
  const flatTokens = new Int32Array(totalActiveTokens);
  let cursor = 0;
  for (let t = 0; t < 3; t++) {
    if (!active[t]) continue;
    flatTokens.set(norm[t], cursor);
    cursor += norm[t].length;
  }
  const packedTokens = pack12BitTokens(flatTokens);

  const totalBytes = HEADER_BYTES + (digest ? VOICEPRINT_BYTES : 0) + packedTokens.byteLength + CRC_BYTES;
  const frame = new Uint8Array(totalBytes);
  frame[0] = POSTCARD_MAGIC.charCodeAt(0);
  frame[1] = POSTCARD_MAGIC.charCodeAt(1);
  frame[2] = POSTCARD_MAGIC.charCodeAt(2);
  frame[3] = POSTCARD_MAGIC.charCodeAt(3);
  frame[4] = flags;
  frame[5] = turnProbByte;
  frame[6] = coarseFrames & 0xff;
  frame[7] = (coarseFrames >> 8) & 0xff;
  frame[8] = resolvedSamples & 0xff;
  frame[9] = (resolvedSamples >> 8) & 0xff;
  frame[10] = (resolvedSamples >> 16) & 0xff;
  frame[11] = 0;

  let offset = HEADER_BYTES;
  if (digest) {
    frame.set(digest, offset);
    offset += VOICEPRINT_BYTES;
  }
  frame.set(packedTokens, offset);
  offset += packedTokens.byteLength;

  const crc = crc16Ccitt(frame.subarray(0, offset));
  frame[offset] = crc & 0xff;
  frame[offset + 1] = (crc >> 8) & 0xff;

  return {
    bytes: frame,
    headerBytes: HEADER_BYTES,
    voiceprintBytes: digest ? VOICEPRINT_BYTES : 0,
    tokenBytes: packedTokens.byteLength,
    crcBytes: CRC_BYTES,
    crc16: crc,
    coarseFrames,
    targetSamples: resolvedSamples,
    durationSec: resolvedSamples / SNAC_SAMPLE_RATE,
    activeTiers: active,
    activeTokens: totalActiveTokens,
    hasVoiceprint: Boolean(digest),
    hasTurn,
    turnProb: hasTurn ? turnProbByte / 255 : null,
    turnComplete: hasTurn ? Boolean(flags & FLAG_TURN_COMPLETE) : null,
  };
}

/** Validate and unpack a binary CR01 `.snac` postcard frame deterministically. */
export function unpackPostcard(inputBytes) {
  const frame = inputBytes instanceof Uint8Array ? inputBytes : new Uint8Array(inputBytes || []);
  const minBytes = HEADER_BYTES + CRC_BYTES;
  if (frame.byteLength < minBytes) {
    throw new Error(`Postcard frame is too short (${frame.byteLength} B; minimum ${minBytes} B).`);
  }

  const magic = String.fromCharCode(frame[0], frame[1], frame[2], frame[3]);
  if (magic !== POSTCARD_MAGIC) {
    throw new Error(`Unsupported postcard magic "${magic}" (expected "${POSTCARD_MAGIC}").`);
  }

  const storedCrc = frame[frame.byteLength - 2] | (frame[frame.byteLength - 1] << 8);
  const computedCrc = crc16Ccitt(frame.subarray(0, frame.byteLength - 2));
  if (storedCrc !== computedCrc) {
    throw new Error("Postcard CRC-16 checksum mismatch — link or .snac file appears truncated or corrupted.");
  }

  const flags = frame[4];
  if (flags & FLAG_RESERVED_MASK) {
    throw new Error("Postcard header uses unsupported reserved flags.");
  }
  if (frame[11] !== 0) {
    throw new Error("Unsupported postcard header extension byte.");
  }

  const activeTiers = [
    Boolean(flags & FLAG_L0),
    Boolean(flags & FLAG_L1),
    Boolean(flags & FLAG_L2),
  ];
  if (!activeTiers[0] && !activeTiers[1] && !activeTiers[2]) {
    throw new Error("Postcard declares zero active codebook tiers.");
  }

  const hasVoiceprint = Boolean(flags & FLAG_VOICEPRINT);
  const hasTurn = Boolean(flags & FLAG_HAS_TURN);
  const turnProbByte = frame[5];
  const turnProb = hasTurn ? turnProbByte / 255 : null;
  const turnComplete = hasTurn ? Boolean(flags & FLAG_TURN_COMPLETE) : null;

  const coarseFrames = frame[6] | (frame[7] << 8);
  if (coarseFrames < 1 || coarseFrames > MAX_COARSE_FRAMES) {
    throw new Error(`Invalid postcard frame count (${coarseFrames}; allowed 1..${MAX_COARSE_FRAMES}).`);
  }

  const targetSamples = frame[8] | (frame[9] << 8) | (frame[10] << 16);
  const maxSamples = Math.min(MAX_POSTCARD_SAMPLES, coarseFrames * COARSE_HOP);
  if (targetSamples < 1 || targetSamples > maxSamples) {
    throw new Error(`Invalid postcard sample count (${targetSamples}; allowed 1..${maxSamples}).`);
  }

  const totalActiveTokens =
    (activeTiers[0] ? coarseFrames : 0) +
    (activeTiers[1] ? coarseFrames * 2 : 0) +
    (activeTiers[2] ? coarseFrames * 4 : 0);
  const expectedTokenBytes = Math.ceil((totalActiveTokens * 12) / 8);
  const expectedTotalBytes = HEADER_BYTES + (hasVoiceprint ? VOICEPRINT_BYTES : 0) + expectedTokenBytes + CRC_BYTES;
  if (frame.byteLength !== expectedTotalBytes) {
    throw new Error(`Postcard byte length mismatch (got ${frame.byteLength} B, expected ${expectedTotalBytes} B).`);
  }

  let offset = HEADER_BYTES;
  let voiceprintDigest = null;
  if (hasVoiceprint) {
    voiceprintDigest = new Uint8Array(frame.subarray(offset, offset + VOICEPRINT_BYTES));
    offset += VOICEPRINT_BYTES;
  }

  const flatTokens = unpack12BitTokens(frame.subarray(offset, offset + expectedTokenBytes), totalActiveTokens);
  const codes = [
    new Int32Array(coarseFrames),
    new Int32Array(coarseFrames * 2),
    new Int32Array(coarseFrames * 4),
  ];
  let tokCursor = 0;
  for (let t = 0; t < 3; t++) {
    if (!activeTiers[t]) continue;
    const len = codes[t].length;
    codes[t].set(flatTokens.subarray(tokCursor, tokCursor + len));
    tokCursor += len;
  }

  return {
    magic,
    bytes: new Uint8Array(frame),
    byteLength: frame.byteLength,
    headerBytes: HEADER_BYTES,
    voiceprintBytes: hasVoiceprint ? VOICEPRINT_BYTES : 0,
    tokenBytes: expectedTokenBytes,
    crcBytes: CRC_BYTES,
    crc16: storedCrc,
    codes,
    activeTiers,
    coarseFrames,
    targetSamples,
    durationSec: targetSamples / SNAC_SAMPLE_RATE,
    activeTokens: totalActiveTokens,
    hasVoiceprint,
    voiceprintDigest,
    hasTurn,
    turnProb,
    turnComplete,
  };
}

/** Encode a postcard directly into a `#p=<Base64URL>` fragment string. */
export function encodePostcardHash(postcardParams) {
  const packed = packPostcard(postcardParams);
  const b64 = encodeBase64Url(packed.bytes);
  const hash = `#p=${b64}`;
  if (hash.length > MAX_HASH_CHARS) {
    throw new Error(`Encoded postcard hash exceeds ${MAX_HASH_CHARS} characters (${hash.length}).`);
  }
  return {
    ...packed,
    payload: b64,
    hash,
    hashChars: hash.length,
  };
}

/**
 * Parse and validate a URL `#p=...` hash fragment (or full URL containing `#p=...`).
 * Never throws; returns `{ ok, present, postcard, payload, hashChars, error }`.
 */
export function parsePostcardHash(rawInput) {
  if (typeof rawInput !== "string") {
    return { ok: false, present: false, postcard: null, payload: "", hashChars: 0, error: null };
  }
  const trimmed = rawInput.trim();
  const hashIdx = trimmed.indexOf("#");
  const fragment = hashIdx >= 0 ? trimmed.slice(hashIdx + 1) : trimmed;
  if (!fragment) {
    return { ok: false, present: false, postcard: null, payload: "", hashChars: 0, error: null };
  }

  // Extract `p=` parameter cleanly (supports `#p=...` or `#foo=1&p=...`)
  let payload = null;
  for (const part of fragment.split("&")) {
    if (part.startsWith("p=")) {
      payload = part.slice(2);
      break;
    }
  }
  if (payload === null) {
    return { ok: false, present: false, postcard: null, payload: "", hashChars: 0, error: null };
  }

  const hashChars = payload.length + 3;
  if (!payload) {
    return {
      ok: false,
      present: true,
      postcard: null,
      payload: "",
      hashChars,
      error: "Postcard URL hash #p= is empty.",
    };
  }
  if (hashChars > MAX_HASH_CHARS) {
    return {
      ok: false,
      present: true,
      postcard: null,
      payload: "",
      hashChars,
      error: `Postcard URL hash is oversized (${hashChars} chars; maximum ${MAX_HASH_CHARS}).`,
    };
  }
  if (!/^[A-Za-z0-9_-]+$/.test(payload)) {
    return {
      ok: false,
      present: true,
      postcard: null,
      payload: "",
      hashChars,
      error: "Postcard URL hash contains illegal characters (expected Base64URL).",
    };
  }

  try {
    const bytes = decodeBase64Url(payload);
    const postcard = unpackPostcard(bytes);
    return {
      ok: true,
      present: true,
      postcard,
      payload,
      hashChars,
      error: null,
    };
  } catch (err) {
    return {
      ok: false,
      present: true,
      postcard: null,
      payload,
      hashChars,
      error: String(err?.message || err),
    };
  }
}

// ── 3. Bitrate & Byte-Budget Accounting ─────────────────────────────────────

export function formatByteSize(bytes) {
  const n = Math.max(0, Number(bytes) || 0);
  if (n < 1024) return `${Math.round(n)} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
  return `${(n / (1024 * 1024)).toFixed(2)} MB`;
}

/**
 * Compute exact compression budget comparing raw 24 kHz 16-bit WAV vs SNAC neural tokens
 * and complete signed CR01 postcard frame (including Base64URL overhead).
 */
export function computePostcardBudget({
  codes,
  activeTiers = [true, true, true],
  durationSec = null,
  targetSamples = null,
  hasVoiceprint = false,
}) {
  const norm = normalizeCodeTiers(codes);
  const active = [0, 1, 2].map((i) => activeTiers[i] !== false);
  const coarseFrames = norm[0].length;
  const samples = Number.isFinite(Number(targetSamples)) && Number(targetSamples) > 0
    ? Math.round(Number(targetSamples))
    : Number.isFinite(Number(durationSec)) && Number(durationSec) > 0
      ? Math.round(Number(durationSec) * SNAC_SAMPLE_RATE)
      : coarseFrames * COARSE_HOP;
  const effDur = Math.max(1 / SNAC_SAMPLE_RATE, samples / SNAC_SAMPLE_RATE);

  const tierCounts = [
    active[0] ? norm[0].length : 0,
    active[1] ? norm[1].length : 0,
    active[2] ? norm[2].length : 0,
  ];
  const activeTokens = tierCounts[0] + tierCounts[1] + tierCounts[2];
  const totalTokens = norm[0].length + norm[1].length + norm[2].length;
  const tokenBits = activeTokens * BITS_PER_TOKEN;
  const tokenBytes = Math.ceil(tokenBits / 8);
  const overheadBytes = HEADER_BYTES + (hasVoiceprint ? VOICEPRINT_BYTES : 0) + CRC_BYTES;
  const frameBytes = tokenBytes + overheadBytes;
  const urlHashChars = 3 + Math.ceil((frameBytes * 4) / 3); // "#p=" + Base64URL

  const wavBytes = 44 + samples * 2; // 24 kHz mono 16-bit PCM WAV
  const realizedBps = tokenBits / effDur;
  const realizedKbps = realizedBps / 1000;
  const tokenCompressionRatio = tokenBytes > 0 ? wavBytes / tokenBytes : 0;
  const frameCompressionRatio = frameBytes > 0 ? wavBytes / frameBytes : 0;
  const savingsPct = wavBytes > 0 ? Math.max(0, (1 - frameBytes / wavBytes) * 100) : 0;

  return {
    durationSec: effDur,
    samples,
    coarseFrames,
    activeTiers: active,
    tierCounts,
    activeTokens,
    totalTokens,
    tokenBits,
    tokenBytes,
    overheadBytes,
    frameBytes,
    urlHashChars,
    wavBytes,
    realizedBps: Math.round(realizedBps * 10) / 10,
    realizedKbps: Math.round(realizedKbps * 100) / 100,
    tokenCompressionRatio: Math.round(tokenCompressionRatio * 10) / 10,
    frameCompressionRatio: Math.round(frameCompressionRatio * 10) / 10,
    savingsPct: Math.round(savingsPct * 100) / 100,
  };
}

// ── 4. WeSpeaker 256-d Voiceprint & 16-Byte SimHash Seal ────────────────────

export function l2Normalize(vec) {
  const n = vec?.length || 0;
  const out = new Float32Array(n);
  let sumSq = 0;
  for (let i = 0; i < n; i++) {
    const v = Number(vec[i]);
    if (Number.isFinite(v)) sumSq += v * v;
  }
  const norm = Math.sqrt(sumSq);
  if (norm === 0) return { vector: out, norm: 0 };
  for (let i = 0; i < n; i++) {
    const v = Number(vec[i]);
    out[i] = Number.isFinite(v) ? v / norm : 0;
  }
  return { vector: out, norm };
}

export function cosineSimilarity(a, b) {
  if (!a || !b || a.length === 0 || a.length !== b.length) return 0;
  let dot = 0;
  let na = 0;
  let nb = 0;
  for (let i = 0; i < a.length; i++) {
    const va = Number(a[i]);
    const vb = Number(b[i]);
    if (!Number.isFinite(va) || !Number.isFinite(vb)) continue;
    dot += va * vb;
    na += va * va;
    nb += vb * vb;
  }
  const denom = Math.sqrt(na) * Math.sqrt(nb);
  if (denom === 0) return 0;
  return clamp(dot / denom, -1, 1, 0);
}

function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

let cachedSimHashBasis = null;

/** Deterministic 128 × 256 Gaussian SimHash hyperplane basis (computed lazily once, ~0.5 ms). */
function getSimHashBasis() {
  if (cachedSimHashBasis) return cachedSimHashBasis;
  const rand = mulberry32(0x43523031); // "CR01"
  const basis = new Float32Array(VOICEPRINT_BITS * EMBEDDING_DIM);
  for (let i = 0; i < basis.length; i += 2) {
    const u1 = Math.max(1e-12, rand());
    const u2 = rand();
    const r = Math.sqrt(-2 * Math.log(u1));
    const theta = 2 * Math.PI * u2;
    basis[i] = r * Math.cos(theta);
    if (i + 1 < basis.length) basis[i + 1] = r * Math.sin(theta);
  }
  cachedSimHashBasis = basis;
  return basis;
}

/**
 * Quantize a 256-d unit WeSpeaker voiceprint into a compact 16-byte (128-bit) SimHash seal
 * via deterministic Gaussian hyperplane projections. Preserves angular cosine geometry inside URLs.
 */
export function quantizeVoiceprint16(vec256) {
  if (!vec256 || vec256.length < EMBEDDING_DIM) {
    throw new Error(`Expected ${EMBEDDING_DIM}-d voiceprint vector (got ${vec256?.length || 0}).`);
  }
  const { vector } = l2Normalize(vec256.slice(0, EMBEDDING_DIM));
  const basis = getSimHashBasis();
  const digest = new Uint8Array(VOICEPRINT_BYTES);
  for (let bit = 0; bit < VOICEPRINT_BITS; bit++) {
    const rowOff = bit * EMBEDDING_DIM;
    let acc = 0;
    for (let d = 0; d < EMBEDDING_DIM; d++) {
      acc += basis[rowOff + d] * vector[d];
    }
    if (acc >= 0) {
      digest[bit >> 3] |= 1 << (bit & 7);
    }
  }
  return digest;
}

/** Format a 16-byte voiceprint digest as grouped uppercase hex blocks (zero CSS `#` prefix). */
export function voiceprintDigestToHex(digest) {
  if (!digest || digest.length !== VOICEPRINT_BYTES) return "—";
  const parts = [];
  for (let i = 0; i < VOICEPRINT_BYTES; i += 2) {
    const a = digest[i].toString(16).padStart(2, "0");
    const b = digest[i + 1].toString(16).padStart(2, "0");
    parts.push((a + b).toUpperCase());
  }
  return parts.join("·");
}

/** Compare two 16-byte SimHash voiceprint seals via Goemans-Williamson angular estimator. */
export function compareVoiceprintDigests(digestA, digestB) {
  if (!digestA || !digestB || digestA.length !== VOICEPRINT_BYTES || digestB.length !== VOICEPRINT_BYTES) {
    return { hammingDist: VOICEPRINT_BITS, matchBits: 0, agreementPct: 0, estimatedCosine: 0 };
  }
  let diff = 0;
  for (let i = 0; i < VOICEPRINT_BYTES; i++) {
    let x = digestA[i] ^ digestB[i];
    while (x) {
      diff += x & 1;
      x >>= 1;
    }
  }
  const matchBits = VOICEPRINT_BITS - diff;
  const agreementPct = Math.round((matchBits / VOICEPRINT_BITS) * 1000) / 10;
  const estimatedCosine = clamp(Math.cos((Math.PI * diff) / VOICEPRINT_BITS), -1, 1, 0);
  return {
    hammingDist: diff,
    matchBits,
    agreementPct,
    estimatedCosine: Math.round(estimatedCosine * 1000) / 1000,
  };
}

/** Compare a live 256-d WeSpeaker voiceprint against a postcard's embedded 16-byte seal. */
export function compareVoiceprintToDigest(vec256, digest16) {
  const liveDigest = quantizeVoiceprint16(vec256);
  return compareVoiceprintDigests(liveDigest, digest16);
}

/** Evaluate overall voiceprint fidelity & sender verification status cleanly. */
export function evaluateVoiceprintSeal({
  originalVec = null,
  reconstructedVec = null,
  postcardDigest = null,
  enrolledVec = null,
  enrolledDigest = null,
  threshold = DEFAULT_VOICEPRINT_THRESHOLD,
} = {}) {
  const thr = clamp(threshold, 0.2, 0.9, DEFAULT_VOICEPRINT_THRESHOLD);
  let fidelityCosine = null;
  let fidelitySource = "none";

  if (originalVec && reconstructedVec) {
    fidelityCosine = Math.round(cosineSimilarity(originalVec, reconstructedVec) * 1000) / 1000;
    fidelitySource = "exact-256d";
  } else if (reconstructedVec && postcardDigest) {
    fidelityCosine = compareVoiceprintToDigest(reconstructedVec, postcardDigest).estimatedCosine;
    fidelitySource = "seal-16b";
  }

  let senderCosine = null;
  let senderSource = "none";
  let senderMatch = null;
  const probeVec = reconstructedVec || originalVec;
  if (probeVec && enrolledVec) {
    senderCosine = Math.round(cosineSimilarity(probeVec, enrolledVec) * 1000) / 1000;
    senderSource = "exact-256d";
    senderMatch = senderCosine >= thr;
  } else if (postcardDigest && enrolledDigest) {
    senderCosine = compareVoiceprintDigests(postcardDigest, enrolledDigest).estimatedCosine;
    senderSource = "seal-16b";
    senderMatch = senderCosine >= thr;
  }

  const fidelityOk = fidelityCosine != null ? fidelityCosine >= thr : null;
  return {
    fidelityCosine,
    fidelitySource,
    fidelityOk,
    senderCosine,
    senderSource,
    senderMatch,
    threshold: thr,
  };
}

// ── 5. Smart-Turn v3 Walkie-Talkie Semantic Gate ────────────────────────────

export function evaluateTurnGate(prob, threshold = DEFAULT_TURN_THRESHOLD) {
  if (prob == null || !Number.isFinite(Number(prob))) {
    return {
      state: "idle",
      complete: null,
      label: "TURN GATE STANDBY",
      shortLabel: "Standby",
      prob: null,
      threshold: clamp(threshold, 0.1, 0.95, DEFAULT_TURN_THRESHOLD),
    };
  }
  const p = clamp(prob, 0, 1, 0.5);
  const t = clamp(threshold, 0.1, 0.95, DEFAULT_TURN_THRESHOLD);
  const complete = p >= t;
  return {
    state: complete ? "ready" : "hold",
    complete,
    label: complete ? "READY TO TRANSMIT" : "MID-SENTENCE · HOLD",
    shortLabel: complete ? "END_OF_TURN" : "INCOMPLETE",
    prob: p,
    threshold: t,
  };
}

// ── 6. Pure-JS Audio Resampling, WAV Parser/Encoder & Signal Quality ────────

export function resampleLinear(samples, srcRate, dstRate) {
  const srIn = Number(srcRate);
  const srOut = Number(dstRate);
  if (!Number.isFinite(srIn) || srIn <= 0 || !Number.isFinite(srOut) || srOut <= 0) {
    throw new Error("Source and destination sample rates must be positive finite numbers.");
  }
  if (!samples || samples.length === 0) return new Float32Array(0);
  if (Math.abs(srIn - srOut) < 1e-6) {
    const out = new Float32Array(samples.length);
    for (let i = 0; i < samples.length; i++) {
      out[i] = Number.isFinite(samples[i]) ? samples[i] : 0;
    }
    return out;
  }
  const outLen = Math.max(1, Math.round((samples.length * srOut) / srIn));
  const out = new Float32Array(outLen);
  const ratio = srIn / srOut;
  const lastIdx = samples.length - 1;
  for (let i = 0; i < outLen; i++) {
    const pos = i * ratio;
    const lo = Math.floor(pos);
    const hi = Math.min(lastIdx, lo + 1);
    const frac = pos - lo;
    const a = Number.isFinite(samples[lo]) ? samples[lo] : 0;
    const b = Number.isFinite(samples[hi]) ? samples[hi] : 0;
    out[i] = a + (b - a) * frac;
  }
  return out;
}

/** Slice a mono PCM buffer to [startSec, endSec] with soft 8 ms raised-cosine edge tapers. */
export function sliceAudioWindow(samples, startSec, endSec, sampleRate = SNAC_SAMPLE_RATE) {
  if (!samples || samples.length === 0) return new Float32Array(0);
  const s0 = Math.max(0, Math.floor((Number(startSec) || 0) * sampleRate));
  const s1 = Math.min(samples.length, Math.max(s0 + 1, Math.ceil((Number(endSec) || samples.length / sampleRate) * sampleRate)));
  const out = new Float32Array(s1 - s0);
  out.set(samples.subarray(s0, s1));
  const fade = Math.min(Math.round(sampleRate * 0.008), Math.floor(out.length / 6));
  for (let i = 0; i < fade; i++) {
    const w = 0.5 * (1 - Math.cos((Math.PI * i) / fade));
    out[i] *= w;
    out[out.length - 1 - i] *= w;
  }
  return out;
}

/** Pure-JS RIFF/WAV decoder (8/16/24/32-bit PCM & IEEE float32) -> target sample rate mono Float32Array. */
export function parseWavToFloat32(arrayBuffer, targetSampleRate = SNAC_SAMPLE_RATE) {
  const bytes = arrayBuffer instanceof Uint8Array ? arrayBuffer : new Uint8Array(arrayBuffer || 0);
  if (bytes.byteLength < 44) return null;
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const tag = (off) =>
    String.fromCharCode(bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]);
  if (tag(0) !== "RIFF" || tag(8) !== "WAVE") return null;

  let fmt = null;
  let dataOffset = -1;
  let dataSize = 0;
  let pos = 12;

  while (pos + 8 <= bytes.byteLength) {
    const id = tag(pos);
    const size = dv.getUint32(pos + 4, true);
    const body = pos + 8;
    if (id === "fmt " && body + 16 <= bytes.byteLength) {
      fmt = {
        audioFormat: dv.getUint16(body, true),
        numChannels: dv.getUint16(body + 2, true),
        sampleRate: dv.getUint32(body + 4, true),
        bitsPerSample: dv.getUint16(body + 14, true),
      };
    } else if (id === "data") {
      dataOffset = body;
      dataSize = Math.min(size, bytes.byteLength - body);
      break;
    }
    pos = body + size + (size & 1);
  }

  if (!fmt || dataOffset < 0 || fmt.numChannels < 1 || fmt.sampleRate < 1000) return null;
  const bytesPerSample = fmt.bitsPerSample / 8;
  const frameSize = bytesPerSample * fmt.numChannels;
  if (!Number.isInteger(bytesPerSample) || frameSize <= 0) return null;

  const numFrames = Math.floor(dataSize / frameSize);
  const mono = new Float32Array(numFrames);
  for (let f = 0; f < numFrames; f++) {
    let acc = 0;
    for (let ch = 0; ch < fmt.numChannels; ch++) {
      const off = dataOffset + f * frameSize + ch * bytesPerSample;
      let s = 0;
      if (fmt.audioFormat === 3 && fmt.bitsPerSample === 32) {
        s = dv.getFloat32(off, true);
      } else if (fmt.audioFormat === 1 && fmt.bitsPerSample === 16) {
        s = dv.getInt16(off, true) / 32768;
      } else if (fmt.audioFormat === 1 && fmt.bitsPerSample === 8) {
        s = (bytes[off] - 128) / 128;
      } else if (fmt.audioFormat === 1 && fmt.bitsPerSample === 24) {
        let v = bytes[off] | (bytes[off + 1] << 8) | (bytes[off + 2] << 16);
        if (v & 0x800000) v |= ~0xffffff;
        s = v / 8388608;
      } else if (fmt.audioFormat === 1 && fmt.bitsPerSample === 32) {
        s = dv.getInt32(off, true) / 2147483648;
      } else {
        return null;
      }
      acc += Number.isFinite(s) ? s : 0;
    }
    mono[f] = acc / fmt.numChannels;
  }

  const pcm = targetSampleRate ? resampleLinear(mono, fmt.sampleRate, targetSampleRate) : mono;
  return {
    pcm,
    sampleRate: targetSampleRate || fmt.sampleRate,
    sourceSampleRate: fmt.sampleRate,
    durationSec: pcm.length / (targetSampleRate || fmt.sampleRate),
  };
}

/** Encode mono Float32Array PCM into a standard 44-byte header 16-bit signed LE RIFF/WAV buffer. */
export function encodeMonoWav(samples, sampleRate = SNAC_SAMPLE_RATE) {
  const sr = Math.max(1, Math.round(Number(sampleRate) || SNAC_SAMPLE_RATE));
  const len = samples?.length || 0;
  const buf = new ArrayBuffer(44 + len * 2);
  const view = new DataView(buf);
  const writeStr = (off, str) => {
    for (let i = 0; i < str.length; i++) view.setUint8(off + i, str.charCodeAt(i));
  };
  writeStr(0, "RIFF");
  view.setUint32(4, 36 + len * 2, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sr, true);
  view.setUint32(28, sr * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, "data");
  view.setUint32(40, len * 2, true);

  let off = 44;
  for (let i = 0; i < len; i++) {
    const raw = Number.isFinite(samples[i]) ? samples[i] : 0;
    const clamped = Math.max(-1, Math.min(1, raw));
    view.setInt16(off, clamped < 0 ? Math.round(clamped * 0x8000) : Math.round(clamped * 0x7fff), true);
    off += 2;
  }
  return buf;
}

/** Compute SNR (dB), 10 ms RMS amplitude-envelope correlation, and RMS/peak health metrics. */
export function computeSnrAndEnvelope(original, reconstructed, sampleRate = SNAC_SAMPLE_RATE) {
  const len = Math.min(original?.length || 0, reconstructed?.length || 0);
  if (len === 0) {
    return { samples: 0, snrDb: 0, envelopeCorr: 0, rmsOriginal: 0, rmsReconstructed: 0, nanCount: 0 };
  }
  let sigEnergy = 0;
  let recEnergy = 0;
  let errEnergy = 0;
  let nanCount = 0;
  for (let i = 0; i < len; i++) {
    const ox = original[i];
    const ry = reconstructed[i];
    if (!Number.isFinite(ox) || !Number.isFinite(ry)) nanCount += 1;
    const x = Number.isFinite(ox) ? ox : 0;
    const y = Number.isFinite(ry) ? ry : 0;
    const d = x - y;
    sigEnergy += x * x;
    recEnergy += y * y;
    errEnergy += d * d;
  }
  const eps = 1e-12;
  const snrDb = sigEnergy <= eps
    ? 0
    : errEnergy <= eps
      ? 96
      : clamp(10 * Math.log10(sigEnergy / errEnergy), -40, 96, 0);

  const hop = Math.max(1, Math.round(sampleRate * 0.01));
  const frames = Math.max(1, Math.floor(len / hop));
  const envX = new Float32Array(frames);
  const envY = new Float32Array(frames);
  let meanX = 0;
  let meanY = 0;
  for (let f = 0; f < frames; f++) {
    const s0 = f * hop;
    const s1 = Math.min(len, s0 + hop);
    let ex = 0;
    let ey = 0;
    for (let i = s0; i < s1; i++) {
      const vx = Number.isFinite(original[i]) ? original[i] : 0;
      const vy = Number.isFinite(reconstructed[i]) ? reconstructed[i] : 0;
      ex += vx * vx;
      ey += vy * vy;
    }
    const cnt = Math.max(1, s1 - s0);
    envX[f] = Math.sqrt(ex / cnt);
    envY[f] = Math.sqrt(ey / cnt);
    meanX += envX[f];
    meanY += envY[f];
  }
  meanX /= frames;
  meanY /= frames;
  let cov = 0;
  let vx = 0;
  let vy = 0;
  for (let f = 0; f < frames; f++) {
    const dx = envX[f] - meanX;
    const dy = envY[f] - meanY;
    cov += dx * dy;
    vx += dx * dx;
    vy += dy * dy;
  }
  const envelopeCorr = vx > eps && vy > eps ? clamp(cov / Math.sqrt(vx * vy), -1, 1, 0) : 0;

  return {
    samples: len,
    snrDb: Math.round(snrDb * 100) / 100,
    envelopeCorr: Math.round(envelopeCorr * 1000) / 1000,
    rmsOriginal: Math.round(Math.sqrt(sigEnergy / len) * 10000) / 10000,
    rmsReconstructed: Math.round(Math.sqrt(recEnergy / len) * 10000) / 10000,
    nanCount,
  };
}

export function computeAudioRms(samples) {
  if (!samples || samples.length === 0) return { rms: 0, peak: 0, nanCount: 0 };
  let sumSq = 0;
  let peak = 0;
  let nanCount = 0;
  for (let i = 0; i < samples.length; i++) {
    const v = samples[i];
    if (!Number.isFinite(v)) {
      nanCount += 1;
      continue;
    }
    const a = Math.abs(v);
    if (a > peak) peak = a;
    sumSq += v * v;
  }
  return {
    rms: Math.round(Math.sqrt(sumSq / samples.length) * 10000) / 10000,
    peak: Math.round(peak * 10000) / 10000,
    nanCount,
  };
}

export function computeWaveformBins(samples, numBins = 200) {
  const bins = Math.max(16, Math.min(600, Math.floor(Number(numBins) || 200)));
  if (!samples || samples.length === 0) {
    return Array.from({ length: bins }, () => ({ peak: 0, rms: 0 }));
  }
  const n = samples.length;
  const out = new Array(bins);
  const step = n / bins;
  for (let b = 0; b < bins; b++) {
    const start = Math.floor(b * step);
    const end = Math.min(n, Math.max(start + 1, Math.floor((b + 1) * step)));
    let peak = 0;
    let sumSq = 0;
    let count = 0;
    for (let i = start; i < end; i++) {
      const v = Number.isFinite(samples[i]) ? samples[i] : 0;
      const a = Math.abs(v);
      if (a > peak) peak = a;
      sumSq += v * v;
      count += 1;
    }
    out[b] = { peak, rms: count ? Math.sqrt(sumSq / count) : 0 };
  }
  return out;
}

// ── 7. Formula-Safe CSV & Telemetry JSON Exports ────────────────────────────

/** Guard spreadsheet formula-injection characters (=, +, -, @, tab, CR) and apply RFC 4180 quoting. */
export function csvSafeCell(value) {
  let text = value == null ? "" : String(value);
  if (/^[\t\r=+\-@]/.test(text)) {
    text = `'${text}`;
  }
  if (/[",\r\n]/.test(text)) {
    return `"${text.replace(/"/g, '""')}"`;
  }
  return text;
}

export function formatPostcardTelemetryCsv(rows) {
  const header = [
    "label",
    "duration_sec",
    "active_tiers",
    "realized_kbps",
    "postcard_bytes",
    "wav_bytes",
    "compression_x",
    "snr_db",
    "envelope_corr",
    "turn_gate",
    "turn_prob",
    "voiceprint_cosine",
    "voiceprint_seal",
  ];
  const lines = [header.join(",")];
  for (const r of rows || []) {
    lines.push(
      [
        r.label,
        r.durationSec != null ? Number(r.durationSec).toFixed(2) : "",
        r.activeTiers || "",
        r.realizedKbps != null ? Number(r.realizedKbps).toFixed(2) : "",
        r.frameBytes ?? "",
        r.wavBytes ?? "",
        r.frameCompressionRatio != null ? Number(r.frameCompressionRatio).toFixed(1) : "",
        r.snrDb != null ? Number(r.snrDb).toFixed(2) : "",
        r.envelopeCorr != null ? Number(r.envelopeCorr).toFixed(3) : "",
        r.turnLabel || "",
        r.turnProb != null ? Number(r.turnProb).toFixed(3) : "",
        r.voiceprintCosine != null ? Number(r.voiceprintCosine).toFixed(3) : "",
        r.voiceprintSeal || "",
      ]
        .map(csvSafeCell)
        .join(","),
    );
  }
  return `${lines.join("\r\n")}\r\n`;
}

export function formatPostcardTelemetryJson({
  exportedAt = new Date().toISOString(),
  sourceLabel = "",
  sourceAttribution = "",
  budget = null,
  quality = null,
  turnGate = null,
  voiceprint = null,
  voiceprintSealHex = null,
  timingsMs = {},
  postcardHash = "",
  codes = null,
}) {
  const payload = {
    schema: "webai.codec-radio.v1",
    exportedAt,
    source: {
      label: sourceLabel,
      attribution: sourceAttribution,
    },
    models: [
      { stage: "codec", repo: "onnx-community/snac_24khz-ONNX", dtype: "fp32", sizeMB: 80.3 },
      { stage: "turnGate", repo: "onnx-community/smart-turn-v3-ONNX", dtype: "q8", sizeMB: 8.6 },
      { stage: "voiceprint", repo: "onnx-community/wespeaker-voxceleb-resnet34-LM", dtype: "q8", sizeMB: 6.69 },
    ],
    postcard: {
      magic: POSTCARD_MAGIC,
      hash: postcardHash,
      budget,
      voiceprintSealHex,
    },
    quality,
    turnGate,
    voiceprint,
    timingsMs,
    codes: Array.isArray(codes) ? codes.map((c) => Array.from(c)) : null,
  };
  return JSON.stringify(payload, null, 2);
}
