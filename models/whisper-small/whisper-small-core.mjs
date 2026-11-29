// Pure, zero-DOM core utilities for OpenAI Whisper-Small Multilingual (Xenova/whisper-small).
// Shared across the Web Worker, all 5 ladder routes, and Node unit tests.
//
// Grounding:
//   HF ONNX ID     : Xenova/whisper-small (apache-2.0, q8 WASM)
//   Upstream HF ID : openai/whisper-small (MIT / HF card apache-2.0, 244M parameters,
//                    12 enc / 12 dec layers, d_model=768, 12 heads, ffn=3072, 80 mel bins)
//   Exact q8 bytes : 249,105,759 B (onnx/encoder_model_quantized.onnx 92,324,809 +
//                    onnx/decoder_model_merged_quantized.onnx 156,780,950) = 249.11 MB decimal
//                    (+ 2,769,557 B config/generation_config/preprocessor_config/tokenizer_config/
//                    tokenizer.json [2,480,466 B] = 251,875,316 B / 251.88 MB ~252 MB total)
//   Multilingual   : 99 <|lang|> tokens, <|transcribe|> (50359) vs <|translate|> (50358),
//                    <|startoftranscript|> (50258), <|notimestamps|> (50363), vocab_size = 51,865
//   Stage 2 (MM)   : Xenova/whisper-base (upstream openai/whisper-base, apache-2.0, ~74M / 72.6M
//                    params, 6+6 layers, d_model=512, 8 heads, q8 WASM, 76.91 MB ONNX / 79.68 MB total)

export const HF_MODEL_ID = "Xenova/whisper-small";
export const UPSTREAM_HF_ID = "openai/whisper-small";
export const MODEL_LICENSE = "apache-2.0";
export const MODEL_DTYPE = "q8";
export const MODEL_SIZE_BYTES = 249_105_759;
export const MODEL_SIZE_MB = 249.11;
export const MODEL_TOTAL_BYTES = 251_875_316;
export const MODEL_TOTAL_MB = 251.88;
export const MODEL_PARAMS = "244M";
export const ENCODER_LAYERS = 12;
export const DECODER_LAYERS = 12;
export const D_MODEL = 768;
export const ATTENTION_HEADS = 12;
export const FFN_DIM = 3072;
export const VOCAB_SIZE = 51865;
export const WHISPER_LANG_COUNT = 99;
export const WHISPER_SOT_TOKEN_ID = 50258;
export const WHISPER_TASK_TOKENS = Object.freeze({
  translate: 50358,
  transcribe: 50359,
});
export const WHISPER_NO_TIMESTAMPS_TOKEN_ID = 50363;

export const SAMPLE_RATE = 16000;
export const WHISPER_MEL_BINS = 80;
export const WHISPER_WINDOW_SEC = 30;
export const WHISPER_SAMPLES_30S = 480000;
export const WHISPER_MAX_FRAMES = 3000;
export const WHISPER_HOP_LENGTH = 160;
export const WHISPER_N_FFT = 400;

export const STAGE2_MODEL_ID = "Xenova/whisper-base";
export const STAGE2_UPSTREAM_ID = "openai/whisper-base";
export const STAGE2_LICENSE = "apache-2.0";
export const STAGE2_DTYPE = "q8";
export const STAGE2_SIZE_BYTES = 76_908_389;
export const STAGE2_SIZE_MB = 76.91;
export const STAGE2_TOTAL_MB = 79.68;
export const STAGE2_PARAMS = "72.6M";
export const COMBINED_SIZE_MB = 331.56; // 251.88 + 79.68 = 331.56 MB total (326.02 MB ONNX)

export const SCALING_DURATIONS = Object.freeze([2, 5, 8, 11]);

export const CHUNKING_PRESETS = Object.freeze([
  {
    id: "chunk-30-5",
    label: "30s window · 5s stride (default)",
    chunkLengthS: 30,
    strideLengthS: 5,
  },
  { id: "chunk-15-3", label: "15s chunk · 3s stride", chunkLengthS: 15, strideLengthS: 3 },
  { id: "chunk-8-2", label: "8s chunk · 2s stride", chunkLengthS: 8, strideLengthS: 2 },
  { id: "chunk-6-0", label: "6s chunk · 0s stride (hard cut)", chunkLengthS: 6, strideLengthS: 0 },
]);

export const LANGUAGE_OPTIONS = Object.freeze([
  { code: "auto", label: "Auto-detect (99 languages)", short: "Auto" },
  { code: "en", label: "English (en)", short: "English" },
  { code: "fr", label: "French (fr · Français)", short: "French" },
  { code: "de", label: "German (de · Deutsch)", short: "German" },
  { code: "es", label: "Spanish (es · Español)", short: "Spanish" },
  { code: "it", label: "Italian (it · Italiano)", short: "Italian" },
  { code: "pt", label: "Portuguese (pt · Português)", short: "Portuguese" },
  { code: "ja", label: "Japanese (ja · 日本語)", short: "Japanese" },
  { code: "zh", label: "Chinese (zh · 中文)", short: "Chinese" },
  { code: "ar", label: "Arabic (ar · العربية)", short: "Arabic" },
  { code: "ru", label: "Russian (ru · Русский)", short: "Russian" },
  { code: "ko", label: "Korean (ko · 한국어)", short: "Korean" },
  { code: "nl", label: "Dutch (nl · Nederlands)", short: "Dutch" },
]);

export const TASK_OPTIONS = Object.freeze([
  { id: "transcribe", label: "Transcribe (original language)" },
  { id: "translate", label: "Translate → English" },
]);

export const ABLATION_LANG_CODES = Object.freeze(["auto", "en", "fr", "es", "de", "ja"]);

// Full 99-language Whisper <|lang|> token list in canonical token order (50259..50357).
export const WHISPER_LANG_CODES_99 = Object.freeze([
  "en",
  "zh",
  "de",
  "es",
  "ru",
  "ko",
  "fr",
  "ja",
  "pt",
  "tr",
  "pl",
  "ca",
  "nl",
  "ar",
  "sv",
  "it",
  "id",
  "hi",
  "fi",
  "vi",
  "he",
  "uk",
  "el",
  "ms",
  "cs",
  "ro",
  "da",
  "hu",
  "ta",
  "no",
  "th",
  "ur",
  "hr",
  "bg",
  "lt",
  "la",
  "mi",
  "ml",
  "cy",
  "sk",
  "te",
  "fa",
  "lv",
  "bn",
  "sr",
  "az",
  "sl",
  "kn",
  "et",
  "mk",
  "br",
  "eu",
  "is",
  "hy",
  "ne",
  "mn",
  "bs",
  "kk",
  "sq",
  "sw",
  "gl",
  "mr",
  "pa",
  "si",
  "km",
  "sn",
  "yo",
  "so",
  "af",
  "oc",
  "ka",
  "be",
  "tg",
  "sd",
  "gu",
  "am",
  "yi",
  "lo",
  "uz",
  "fo",
  "ht",
  "ps",
  "tk",
  "nn",
  "mt",
  "sa",
  "lb",
  "my",
  "bo",
  "tl",
  "mg",
  "as",
  "tt",
  "haw",
  "ln",
  "ha",
  "ba",
  "jw",
  "su",
]);

export function languageDisplayName(code) {
  const clean = String(code || "").toLowerCase();
  const hit = LANGUAGE_OPTIONS.find((l) => l.code === clean);
  return hit ? hit.short : clean.toUpperCase() || "Unknown";
}

/** Build the exact 3–4 token Whisper multilingual decoder prompt prefix. */
export function buildWhisperPromptTokens({
  language = "en",
  task = "transcribe",
  returnTimestamps = true,
  langToId = null,
  sotId = WHISPER_SOT_TOKEN_ID,
  taskToId = WHISPER_TASK_TOKENS,
  noTimestampsId = WHISPER_NO_TIMESTAMPS_TOKEN_ID,
} = {}) {
  const langCode = String(language || "en").toLowerCase();
  const taskName = task === "translate" ? "translate" : "transcribe";
  const langTok = `<|${langCode}|>`;
  const fallbackIdx = WHISPER_LANG_CODES_99.indexOf(langCode);
  const langId = langToId?.[langTok] ?? (fallbackIdx >= 0 ? 50259 + fallbackIdx : null);
  const taskTok = `<|${taskName}|>`;
  const taskId = taskToId?.[taskName] ?? WHISPER_TASK_TOKENS[taskName];

  const tokens = [
    { token: "<|startoftranscript|>", id: sotId, role: "sot" },
    { token: langTok, id: langId, role: "lang" },
    { token: taskTok, id: taskId, role: "task" },
  ];
  if (!returnTimestamps) {
    tokens.push({ token: "<|notimestamps|>", id: noTimestampsId, role: "notimestamps" });
  }
  return tokens;
}

// Strictly reuse already-ledgered WAV assets in the repo plus deterministic 16 kHz Web Audio synths.
export const PRESET_CLIPS = Object.freeze([
  {
    id: "jfk",
    lang: "en",
    label: "English · JFK inaugural (11.0 s · Public domain)",
    shortLabel: "JFK inaugural (EN · 11.0 s)",
    url: new URL("../whisper-speech-to-text/jfk.wav", import.meta.url).href,
    sliceSec: null,
    durationHint: 11.0,
    attribution:
      "John F. Kennedy inaugural address (20 Jan 1961, public domain U.S. government work)",
    reference:
      "And so, my fellow Americans: ask not what your country can do for you, ask what you can do for your country.",
  },
  {
    id: "fra",
    lang: "fr",
    label: "French · Rimbaud ‘Illuminations’ (11.0 s · Public domain)",
    shortLabel: "Rimbaud French (FR · 11.0 s)",
    url: new URL("../french-xlsr-asr/sample-fra.wav", import.meta.url).href,
    sliceSec: null,
    durationHint: 11.0,
    attribution: "Arthur Rimbaud, Illuminations (LibriVox reading, Public domain)",
    reference: null,
  },
  {
    id: "spa",
    lang: "es",
    label: "Spanish · Bécquer ‘Rimas’ (12.0 s · Public domain)",
    shortLabel: "Bécquer Spanish (ES · 12.0 s)",
    url: new URL("../spanish-xlsr-asr/sample-spa.wav", import.meta.url).href,
    sliceSec: null,
    durationHint: 12.0,
    attribution: "Gustavo Adolfo Bécquer, Rimas (LibriVox reading, Public domain)",
    reference: null,
  },
  {
    id: "deu",
    lang: "de",
    label: "German · VoxPopuli Parliament (7.2 s · CC0)",
    shortLabel: "VoxPopuli German (DE · 7.2 s)",
    url: new URL("../german-voxpopuli-asr/sample-de.wav", import.meta.url).href,
    sliceSec: null,
    durationHint: 7.2,
    attribution: "VoxPopuli European Parliament speech (CC0)",
    reference: null,
  },
  {
    id: "ita",
    lang: "it",
    label: "Italian · Collodi ‘Pinocchio’ (12.0 s · Public domain)",
    shortLabel: "Pinocchio Italian (IT · 12.0 s)",
    url: new URL("../italian-xlsr-asr/sample-ita.wav", import.meta.url).href,
    sliceSec: null,
    durationHint: 12.0,
    attribution: "Carlo Collodi, Le avventure di Pinocchio (LibriVox reading, Public domain)",
    reference: null,
  },
  {
    id: "jpn",
    lang: "ja",
    label: "Japanese · FLEURS speech (12.1 s · CC BY 4.0)",
    shortLabel: "FLEURS Japanese (JA · 12.1 s)",
    url: new URL("../japanese-xlsr-asr/sample-jpn.wav", import.meta.url).href,
    sliceSec: null,
    durationHint: 12.1,
    attribution: "Google FLEURS Japanese speech sample (CC BY 4.0)",
    reference: null,
  },
  {
    id: "nld",
    lang: "nl",
    label: "Dutch · VoxPopuli Parliament (6.9 s · CC0)",
    shortLabel: "VoxPopuli Dutch (NL · 6.9 s)",
    url: new URL("../dutch-voxpopuli-asr/sample-nld.wav", import.meta.url).href,
    sliceSec: null,
    durationHint: 6.88,
    attribution: "VoxPopuli Dutch European Parliament speech (CC0)",
    reference: null,
  },
  {
    id: "libri",
    lang: "en",
    label: "English · LibriSpeech Robin Hood (4.9 s · CC BY 4.0)",
    shortLabel: "LibriSpeech (EN · 4.9 s)",
    url:
      new URL("../whisper-speech-to-text/libri-61-70968-0000-16k-mono.wav", import.meta.url).href,
    sliceSec: null,
    durationHint: 4.91,
    attribution:
      "LibriSpeech test-clean 61-70968-0000 (Paul-Gabriel Wiener; Panayotov et al., OpenSLR SLR12, CC BY 4.0)",
    reference:
      "He began a confused complaint against the wizard, who had vanished behind the curtain on the left.",
  },
  {
    id: "jfk-short",
    lang: "en",
    label: "English · JFK short slice (2.5 s)",
    shortLabel: "JFK slice (EN · 2.5 s)",
    url: new URL("../whisper-speech-to-text/jfk.wav", import.meta.url).href,
    sliceSec: 2.5,
    durationHint: 2.5,
    attribution: "Client-side 2.5 s slice of JFK inaugural address (public domain)",
    reference: "And so, my fellow Americans",
  },
  {
    id: "synth-formant",
    lang: "en",
    label: "Synth · 16 kHz Formant Sweep (3.0 s · Generated)",
    shortLabel: "Synth Formant Sweep (3.0 s)",
    sourceType: "synth",
    synthKind: "formant",
    durationHint: 3.0,
    attribution: "Deterministic client-side 16 kHz vowel-formant synthesis (no speech)",
    reference: "",
  },
  {
    id: "synth-silence",
    lang: "en",
    label: "Synth · -∞ Digital Silence (3.0 s · Trap)",
    shortLabel: "Synth Silence Trap (3.0 s)",
    sourceType: "synth",
    synthKind: "silence",
    durationHint: 3.0,
    attribution: "Deterministic client-side 16 kHz all-zero silence buffer",
    reference: "",
  },
]);

export const PERTURBATION_PRESETS = Object.freeze([
  {
    id: "clean",
    label: "Clean baseline",
    kind: "clean",
    param: null,
    isTrap: false,
    description: "Unmodified 16 kHz mono PCM baseline.",
  },
  {
    id: "snr10",
    label: "+10 dB white noise",
    kind: "noise",
    param: 10,
    isTrap: false,
    description: "Moderate additive white Gaussian noise calibrated to +10 dB SNR.",
  },
  {
    id: "snr0",
    label: "0 dB heavy noise",
    kind: "noise",
    param: 0,
    isTrap: false,
    description: "Severe additive white Gaussian noise calibrated to 0 dB SNR (equal power).",
  },
  {
    id: "reverb",
    label: "Reverberant room (RT60 ~0.55 s)",
    kind: "reverb",
    param: { rt60Sec: 0.55, wetMix: 0.42 },
    isTrap: false,
    description: "Deterministic early reflections + exponential room impulse convolution.",
  },
  {
    id: "bandpass",
    label: "Telephone (300–3400 Hz)",
    kind: "bandpass",
    param: { lowHz: 300, highHz: 3400 },
    isTrap: false,
    description: "Cascaded 2nd-order high-pass (300 Hz) + low-pass (3400 Hz) narrowband filter.",
  },
  {
    id: "clipping",
    label: "Hard clipping (+12 dB drive)",
    kind: "clipping",
    param: { driveDb: 12, ceiling: 0.35 },
    isTrap: false,
    description: "Overdriven +12 dB gain clipped to ±0.35 amplitude simulating mic saturation.",
  },
  {
    id: "quiet",
    label: "Quiet (-18 dB)",
    kind: "gain",
    param: -18,
    isTrap: false,
    description: "Attenuated signal (-18 dB gain, ~12.6% amplitude) simulating a distant mic.",
  },
  {
    id: "fast",
    label: "1.25× time-stretch",
    kind: "speed",
    param: 1.25,
    isTrap: false,
    description: "Time-compressed 1.25× playback (pitch-coupled resampling).",
  },
  {
    id: "silence",
    label: "Trap: -∞ digital silence (4 s)",
    kind: "silence",
    param: 4.0,
    isTrap: true,
    description:
      "Synthetic 4.0 s all-zero (-∞ dBFS) buffer to inspect Whisper silence hallucinations.",
  },
  {
    id: "tone",
    label: "Trap: -30 dB 440 Hz tone (4 s)",
    kind: "tone",
    param: { durationSec: 4.0, freqHz: 440, gainDb: -30 },
    isTrap: true,
    description: "Synthetic 4.0 s pure 440 Hz sine tone (-30 dB) with zero spoken content.",
  },
]);

/** Count genuine non-finite values in any numeric typed array or iterable. */
export function countNonFiniteSamples(samples) {
  if (!samples || typeof samples.length !== "number") return 0;
  let bad = 0;
  for (let i = 0; i < samples.length; i++) {
    if (!Number.isFinite(samples[i])) bad += 1;
  }
  return bad;
}

/** Sanitize a PCM array to finite Float32Array in [-1, 1], returning { pcm, nonFiniteCount }. */
export function sanitizePcm(samples) {
  if (!samples || !samples.length) return { pcm: new Float32Array(0), nonFiniteCount: 0 };
  const out = new Float32Array(samples.length);
  let nonFiniteCount = 0;
  for (let i = 0; i < samples.length; i++) {
    const v = samples[i];
    if (!Number.isFinite(v)) {
      nonFiniteCount += 1;
      out[i] = 0;
    } else {
      out[i] = v > 1 ? 1 : v < -1 ? -1 : v;
    }
  }
  return { pcm: out, nonFiniteCount };
}

/** Linear-interpolation resampler for mono Float32Array PCM. */
export function resampleLinear(pcm, fromRate, toRate = SAMPLE_RATE) {
  const srcRate = Number(fromRate);
  const dstRate = Number(toRate);
  if (!Number.isFinite(srcRate) || srcRate <= 0) {
    throw new Error(`Invalid source sample rate: ${fromRate}`);
  }
  if (!Number.isFinite(dstRate) || dstRate <= 0) {
    throw new Error(`Invalid target sample rate: ${toRate}`);
  }
  if (!pcm || !pcm.length) return new Float32Array(0);
  if (srcRate === dstRate) {
    return pcm instanceof Float32Array ? pcm.slice() : Float32Array.from(pcm);
  }
  const ratio = srcRate / dstRate;
  const outLen = Math.max(1, Math.round(pcm.length / ratio));
  const out = new Float32Array(outLen);
  const last = pcm.length - 1;
  for (let i = 0; i < outLen; i++) {
    const pos = i * ratio;
    const idx = Math.floor(pos);
    const frac = pos - idx;
    const s0 = idx <= last ? (Number.isFinite(pcm[idx]) ? pcm[idx] : 0) : 0;
    const s1 = idx + 1 <= last ? (Number.isFinite(pcm[idx + 1]) ? pcm[idx + 1] : 0) : s0;
    out[i] = s0 + (s1 - s0) * frac;
  }
  return out;
}

/**
 * Parse a RIFF/WAVE ArrayBuffer (8/16/24/32-bit integer PCM or 32-bit IEEE float, any channel count
 * or sample rate) into 16 kHz mono Float32Array PCM. Throws on non-WAV or compressed formats so
 * callers can cleanly fall back to AudioContext.decodeAudioData().
 */
export function parseWavToMono16k(arrayBuffer) {
  if (!arrayBuffer || arrayBuffer.byteLength < 44) {
    throw new Error("Audio buffer is too small to be a valid WAV file.");
  }
  const dv = new DataView(arrayBuffer);
  const tag = (off) =>
    String.fromCharCode(
      dv.getUint8(off),
      dv.getUint8(off + 1),
      dv.getUint8(off + 2),
      dv.getUint8(off + 3),
    );

  if (tag(0) !== "RIFF" || tag(8) !== "WAVE") {
    throw new Error("Not a RIFF/WAVE file.");
  }

  let audioFormat = 0;
  let numChannels = 0;
  let sampleRate = 0;
  let bitsPerSample = 0;
  let dataOffset = -1;
  let dataSize = 0;
  let foundFmt = false;

  let offset = 12;
  while (offset + 8 <= dv.byteLength) {
    const chunkId = tag(offset);
    const chunkSize = dv.getUint32(offset + 4, true);
    const payloadStart = offset + 8;
    const available = Math.max(0, dv.byteLength - payloadStart);
    const boundedSize = Math.min(chunkSize, available);

    if (chunkId === "fmt " && boundedSize >= 16) {
      foundFmt = true;
      audioFormat = dv.getUint16(payloadStart, true);
      numChannels = dv.getUint16(payloadStart + 2, true);
      sampleRate = dv.getUint32(payloadStart + 4, true);
      bitsPerSample = dv.getUint16(payloadStart + 14, true);
      if (audioFormat === 0xfffe && boundedSize >= 40) {
        audioFormat = dv.getUint16(payloadStart + 24, true);
      }
    } else if (chunkId === "data") {
      dataOffset = payloadStart;
      dataSize = boundedSize;
      break;
    }

    const padded = chunkSize + (chunkSize & 1);
    offset = payloadStart + padded;
  }

  if (!foundFmt || dataOffset < 0) {
    throw new Error("WAV header is missing required fmt or data chunks.");
  }
  if (numChannels < 1 || numChannels > 16 || sampleRate <= 0) {
    throw new Error(`Invalid WAV stream parameters (${numChannels} ch, ${sampleRate} Hz).`);
  }

  const isPcm = audioFormat === 1;
  const isFloat = audioFormat === 3;
  if (!isPcm && !isFloat) {
    throw new Error(
      `Compressed WAV format (${audioFormat}) requires browser AudioContext fallback.`,
    );
  }
  if (isPcm && ![8, 16, 24, 32].includes(bitsPerSample)) {
    throw new Error(`Unsupported WAV PCM bit depth: ${bitsPerSample}-bit.`);
  }
  if (isFloat && bitsPerSample !== 32) {
    throw new Error(`Unsupported WAV IEEE float bit depth: ${bitsPerSample}-bit.`);
  }

  const bytesPerSample = bitsPerSample / 8;
  const frameBytes = bytesPerSample * numChannels;
  const frameCount = Math.floor(dataSize / frameBytes);
  if (frameCount <= 0) {
    return new Float32Array(0);
  }

  const mono = new Float32Array(frameCount);
  for (let f = 0; f < frameCount; f++) {
    let acc = 0;
    const frameBase = dataOffset + f * frameBytes;
    for (let ch = 0; ch < numChannels; ch++) {
      const p = frameBase + ch * bytesPerSample;
      let sample = 0;
      if (isFloat) {
        sample = dv.getFloat32(p, true);
      } else if (bitsPerSample === 8) {
        sample = (dv.getUint8(p) - 128) / 128;
      } else if (bitsPerSample === 16) {
        sample = dv.getInt16(p, true) / 32768;
      } else if (bitsPerSample === 24) {
        const b0 = dv.getUint8(p);
        const b1 = dv.getUint8(p + 1);
        const b2 = dv.getUint8(p + 2);
        let val = b0 | (b1 << 8) | (b2 << 16);
        if (val & 0x800000) val |= ~0xffffff;
        sample = val / 8388608;
      } else if (bitsPerSample === 32) {
        sample = dv.getInt32(p, true) / 2147483648;
      }
      acc += Number.isFinite(sample) ? sample : 0;
    }
    mono[f] = acc / numChannels;
  }

  const resampled = resampleLinear(mono, sampleRate, SAMPLE_RATE);
  return sanitizePcm(resampled).pcm;
}

/** Encode mono PCM Float32Array as a standard 16-bit PCM RIFF/WAVE ArrayBuffer. */
export function encodeMonoWav(pcm, sampleRate = SAMPLE_RATE) {
  const { pcm: clean } = sanitizePcm(pcm);
  const dataLen = clean.length * 2;
  const buf = new ArrayBuffer(44 + dataLen);
  const dv = new DataView(buf);
  const writeStr = (off, str) => {
    for (let i = 0; i < str.length; i++) dv.setUint8(off + i, str.charCodeAt(i));
  };

  writeStr(0, "RIFF");
  dv.setUint32(4, 36 + dataLen, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  dv.setUint32(16, 16, true);
  dv.setUint16(20, 1, true);
  dv.setUint16(22, 1, true);
  dv.setUint32(24, sampleRate, true);
  dv.setUint32(28, sampleRate * 2, true);
  dv.setUint16(32, 2, true);
  dv.setUint16(34, 16, true);
  writeStr(36, "data");
  dv.setUint32(40, dataLen, true);

  for (let i = 0; i < clean.length; i++) {
    const s = Math.max(-1, Math.min(1, clean[i]));
    dv.setInt16(44 + i * 2, s < 0 ? Math.round(s * 32768) : Math.round(s * 32767), true);
  }
  return buf;
}

/** Compute real time-domain audio summary stats. */
export function computeAudioStats(pcm, sampleRate = SAMPLE_RATE) {
  if (!pcm || !pcm.length) {
    return {
      sampleCount: 0,
      durationSec: 0,
      rms: 0,
      peak: 0,
      zeroCrossings: 0,
      nonFiniteSamples: 0,
      allFinite: true,
    };
  }
  let sumSq = 0;
  let peak = 0;
  let zeroCrossings = 0;
  let nonFiniteSamples = 0;
  let prev = Number.isFinite(pcm[0]) ? pcm[0] : 0;

  for (let i = 0; i < pcm.length; i++) {
    const v = pcm[i];
    if (!Number.isFinite(v)) {
      nonFiniteSamples += 1;
      continue;
    }
    sumSq += v * v;
    const av = Math.abs(v);
    if (av > peak) peak = av;
    if (i > 0 && ((prev < 0 && v >= 0) || (prev >= 0 && v < 0))) {
      zeroCrossings += 1;
    }
    prev = v;
  }

  return {
    sampleCount: pcm.length,
    durationSec: pcm.length / sampleRate,
    rms: Math.sqrt(sumSq / pcm.length),
    peak,
    zeroCrossings,
    nonFiniteSamples,
    allFinite: nonFiniteSamples === 0,
  };
}

/** Downsample PCM into peak & RMS bins for crisp canvas waveform rendering. */
export function computeWaveformBins(pcm, numBins = 96) {
  const bins = Math.max(8, Math.floor(Number(numBins) || 96));
  const peaks = new Float32Array(bins);
  const rmsBins = new Float32Array(bins);
  if (!pcm || !pcm.length) return { peaks, rmsBins, maxPeak: 0 };

  let maxPeak = 0;
  const step = pcm.length / bins;
  for (let b = 0; b < bins; b++) {
    const start = Math.floor(b * step);
    const end = Math.max(start + 1, Math.min(pcm.length, Math.floor((b + 1) * step)));
    let p = 0;
    let sq = 0;
    for (let i = start; i < end; i++) {
      const v = Number.isFinite(pcm[i]) ? pcm[i] : 0;
      const av = Math.abs(v);
      if (av > p) p = av;
      sq += v * v;
    }
    peaks[b] = p;
    rmsBins[b] = Math.sqrt(sq / Math.max(1, end - start));
    if (p > maxPeak) maxPeak = p;
  }
  return { peaks, rmsBins, maxPeak };
}

/** Slice a sub-clip prefix up to `durationSec` seconds. */
export function sliceDurationSec(pcm, durationSec, sampleRate = SAMPLE_RATE) {
  if (!pcm || !pcm.length) return new Float32Array(0);
  const targetSamples = Math.max(
    Math.round(0.25 * sampleRate),
    Math.min(pcm.length, Math.round(Number(durationSec) * sampleRate)),
  );
  return pcm.slice(0, targetSamples);
}

/** Compute Whisper's fixed 30s (3000-frame, 480k-sample) zero-padding stats for a clip. */
export function estimatePaddingStats(durationSec) {
  const actualSec = Math.max(0.05, Number(durationSec) || 0.05);
  const clampedActiveSec = Math.min(actualSec, WHISPER_WINDOW_SEC);
  const actualSamples = Math.min(WHISPER_SAMPLES_30S, Math.round(clampedActiveSec * SAMPLE_RATE));
  const actualFrames = Math.min(
    WHISPER_MAX_FRAMES,
    Math.max(1, Math.round(clampedActiveSec * (SAMPLE_RATE / WHISPER_HOP_LENGTH))),
  );
  const padFrames = Math.max(0, WHISPER_MAX_FRAMES - actualFrames);
  return {
    actualSec,
    windowSec: WHISPER_WINDOW_SEC,
    actualSamples,
    paddedSamples: WHISPER_SAMPLES_30S,
    actualFrames,
    paddedFrames: WHISPER_MAX_FRAMES,
    padFrames,
    activeFraction: actualFrames / WHISPER_MAX_FRAMES,
    padFraction: padFrames / WHISPER_MAX_FRAMES,
  };
}

/** Summarize Whisper's near-constant 30s-window latency across multiple slice lengths. */
export function computeFlatLatencyStats(points) {
  const valid = (Array.isArray(points) ? points : []).filter(
    (p) => Number.isFinite(p?.durationSec) && Number.isFinite(p?.ms),
  );
  if (!valid.length) {
    return { count: 0, minMs: 0, maxMs: 0, meanMs: 0, spreadMs: 0, slopeMsPerSec: 0 };
  }
  let minMs = Infinity;
  let maxMs = -Infinity;
  let sumMs = 0;
  let sumX = 0;
  for (const p of valid) {
    if (p.ms < minMs) minMs = p.ms;
    if (p.ms > maxMs) maxMs = p.ms;
    sumMs += p.ms;
    sumX += p.durationSec;
  }
  const meanMs = sumMs / valid.length;
  const meanX = sumX / valid.length;
  let sxx = 0;
  let sxy = 0;
  for (const p of valid) {
    const dx = p.durationSec - meanX;
    sxx += dx * dx;
    sxy += dx * (p.ms - meanMs);
  }
  return {
    count: valid.length,
    minMs,
    maxMs,
    meanMs,
    spreadMs: maxMs - minMs,
    slopeMsPerSec: sxx > 1e-9 ? sxy / sxx : 0,
  };
}

// ── 80-Bin Log-Mel Spectrogram Preview (512-pt Radix-2 FFT + Mel Filterbank) ─

function hzToMel(hz) {
  return 2595 * Math.log10(1 + hz / 700);
}

function melToHz(mel) {
  return 700 * (Math.pow(10, mel / 2595) - 1);
}

let cachedMelFilterbank = null;
function getMelFilterbank(numBins = WHISPER_MEL_BINS, fftSize = 512, sampleRate = SAMPLE_RATE) {
  if (
    cachedMelFilterbank &&
    cachedMelFilterbank.numBins === numBins &&
    cachedMelFilterbank.fftSize === fftSize
  ) {
    return cachedMelFilterbank.filters;
  }
  const nFreqs = fftSize / 2 + 1;
  const melMin = hzToMel(0);
  const melMax = hzToMel(sampleRate / 2);
  const melPoints = new Float32Array(numBins + 2);
  for (let i = 0; i < numBins + 2; i++) {
    melPoints[i] = melMin + ((melMax - melMin) * i) / (numBins + 1);
  }
  const binIdx = new Int32Array(numBins + 2);
  for (let i = 0; i < numBins + 2; i++) {
    const hz = melToHz(melPoints[i]);
    binIdx[i] = Math.min(nFreqs - 1, Math.max(0, Math.floor(((fftSize + 1) * hz) / sampleRate)));
  }

  const filters = [];
  for (let m = 0; m < numBins; m++) {
    const left = binIdx[m];
    const center = Math.max(left + 1, binIdx[m + 1]);
    const right = Math.max(center + 1, binIdx[m + 2]);
    const row = new Float32Array(nFreqs);
    for (let k = left; k < center && k < nFreqs; k++) {
      row[k] = (k - left) / Math.max(1, center - left);
    }
    for (let k = center; k <= right && k < nFreqs; k++) {
      row[k] = Math.max(0, (right - k) / Math.max(1, right - center));
    }
    filters.push({ start: left, end: Math.min(nFreqs - 1, right), weights: row });
  }
  cachedMelFilterbank = { numBins, fftSize, filters };
  return filters;
}

function fft512MagSq(re, im, outMagSq) {
  const N = 512;
  let j = 0;
  for (let i = 0; i < N; i++) {
    if (i < j) {
      const tr = re[i];
      re[i] = re[j];
      re[j] = tr;
      const ti = im[i];
      im[i] = im[j];
      im[j] = ti;
    }
    let m = N >> 1;
    while (m >= 1 && j >= m) {
      j -= m;
      m >>= 1;
    }
    j += m;
  }
  for (let size = 2; size <= N; size <<= 1) {
    const half = size >> 1;
    const step = (-2 * Math.PI) / size;
    const wStepR = Math.cos(step);
    const wStepI = Math.sin(step);
    for (let start = 0; start < N; start += size) {
      let wr = 1;
      let wi = 0;
      for (let k = 0; k < half; k++) {
        const even = start + k;
        const odd = even + half;
        const tr = wr * re[odd] - wi * im[odd];
        const ti = wr * im[odd] + wi * re[odd];
        re[odd] = re[even] - tr;
        im[odd] = im[even] - ti;
        re[even] += tr;
        im[even] += ti;
        const nextWr = wr * wStepR - wi * wStepI;
        wi = wr * wStepI + wi * wStepR;
        wr = nextWr;
      }
    }
  }
  const nFreqs = N / 2 + 1;
  for (let k = 0; k < nFreqs; k++) {
    outMagSq[k] = re[k] * re[k] + im[k] * im[k];
  }
}

/**
 * Compute an 80-bin Log-Mel spectrogram preview across Whisper's fixed 30s (3000-frame) encoder
 * window (or active clip length when `padTo30s = false`). Returns normalized `[0, 1]` intensities
 * shaped `[cols * 80]` in column-major order (`data[col * 80 + melBin]`).
 */
export function computeLogMelPreview(pcm, { cols = 150, padTo30s = true } = {}) {
  const numCols = Math.max(16, Math.min(300, Math.floor(Number(cols) || 150)));
  const { pcm: clean } = sanitizePcm(pcm);
  const totalSamples = padTo30s ? WHISPER_SAMPLES_30S : Math.max(WHISPER_N_FFT, clean.length);
  const activeSamples = Math.min(clean.length, totalSamples);
  const activeFrames = Math.min(
    WHISPER_MAX_FRAMES,
    Math.round((activeSamples / SAMPLE_RATE) * (SAMPLE_RATE / WHISPER_HOP_LENGTH)),
  );
  const activeCols = clean.length > 0
    ? Math.min(numCols, Math.max(1, Math.round((activeSamples / totalSamples) * numCols)))
    : 0;

  const filters = getMelFilterbank(WHISPER_MEL_BINS, 512, SAMPLE_RATE);
  const hann = new Float32Array(WHISPER_N_FFT);
  for (let i = 0; i < WHISPER_N_FFT; i++) {
    hann[i] = 0.5 * (1 - Math.cos((2 * Math.PI * i) / (WHISPER_N_FFT - 1)));
  }

  const rawLog = new Float32Array(numCols * WHISPER_MEL_BINS);
  const re = new Float32Array(512);
  const im = new Float32Array(512);
  const magSq = new Float32Array(257);

  let maxVal = -Infinity;
  const floorVal = -10;

  for (let c = 0; c < numCols; c++) {
    const startSample = Math.floor((c / numCols) * Math.max(0, totalSamples - WHISPER_N_FFT));
    if (startSample >= activeSamples) {
      for (let m = 0; m < WHISPER_MEL_BINS; m++) {
        rawLog[c * WHISPER_MEL_BINS + m] = floorVal;
      }
      if (floorVal > maxVal) maxVal = floorVal;
      continue;
    }

    re.fill(0);
    im.fill(0);
    for (let i = 0; i < WHISPER_N_FFT; i++) {
      const idx = startSample + i;
      re[i] = idx < activeSamples ? clean[idx] * hann[i] : 0;
    }
    fft512MagSq(re, im, magSq);

    for (let m = 0; m < WHISPER_MEL_BINS; m++) {
      const f = filters[m];
      let energy = 1e-10;
      for (let k = f.start; k <= f.end; k++) {
        energy += magSq[k] * f.weights[k];
      }
      const lv = Math.log10(energy);
      rawLog[c * WHISPER_MEL_BINS + m] = lv;
      if (lv > maxVal) maxVal = lv;
    }
  }

  const clampMin = Number.isFinite(maxVal) ? maxVal - 8.0 : floorVal;
  const span = Math.max(1e-3, (Number.isFinite(maxVal) ? maxVal : 0) - clampMin);
  const data = new Float32Array(rawLog.length);
  for (let i = 0; i < rawLog.length; i++) {
    const clamped = Math.max(clampMin, rawLog[i]);
    data[i] = Math.max(0, Math.min(1, (clamped - clampMin) / span));
  }

  return {
    bins: WHISPER_MEL_BINS,
    cols: numCols,
    activeCols,
    activeFrames,
    paddedFrames: padTo30s ? WHISPER_MAX_FRAMES : activeFrames,
    data,
  };
}

/** Normalize Whisper `return_timestamps: true | "word"` chunk list and count non-finite timestamps. */
export function normalizeTimestampChunks(chunks, durationSec = 0) {
  const safeDur = Math.max(0, Number(durationSec) || 0);
  const out = [];
  let nanTimestamps = 0;
  for (const ch of Array.isArray(chunks) ? chunks : []) {
    const text = String(ch?.text || "").replace(/\s+/g, " ").trim();
    if (!text) continue;
    const rawStart = ch?.timestamp?.[0];
    const rawEnd = ch?.timestamp?.[1];
    const hasStart = rawStart != null && rawStart !== "";
    const hasEnd = rawEnd != null && rawEnd !== "";
    if (hasStart && !Number.isFinite(Number(rawStart))) nanTimestamps += 1;
    if (hasEnd && !Number.isFinite(Number(rawEnd))) nanTimestamps += 1;
    const rawStartVal = hasStart && Number.isFinite(Number(rawStart))
      ? Math.max(0, Number(rawStart))
      : 0;
    const start = safeDur > 0 ? Math.min(safeDur, rawStartVal) : rawStartVal;
    const endCandidate = hasEnd && Number.isFinite(Number(rawEnd))
      ? Math.max(start, Number(rawEnd))
      : Math.max(start + 0.2, safeDur || start + 1);
    const end = safeDur > 0 ? Math.min(safeDur, endCandidate) : endCandidate;
    out.push({ text, start, end });
  }
  return { chunks: out, nanTimestamps };
}

/** Deterministic PRNG (Mulberry32) for reproducible DSP perturbations. */
function createSeededRng(seed = 1337) {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Add calibrated Box-Muller white Gaussian noise at exact target SNR (in dB). */
export function addGaussianNoiseAtSnr(pcm, snrDb = 10, seed = 1337) {
  const { pcm: clean } = sanitizePcm(pcm);
  if (!clean.length) return new Float32Array(0);

  let sigPower = 0;
  for (let i = 0; i < clean.length; i++) sigPower += clean[i] * clean[i];
  sigPower /= clean.length;
  if (sigPower <= 1e-12) return clean.slice();

  const targetNoisePower = sigPower / Math.pow(10, Number(snrDb) / 10);
  const rand = createSeededRng(seed);
  const rawNoise = new Float32Array(clean.length);
  let rawNoisePower = 0;

  for (let i = 0; i < clean.length; i += 2) {
    const u1 = Math.max(1e-7, rand());
    const u2 = rand();
    const r = Math.sqrt(-2 * Math.log(u1));
    const theta = 2 * Math.PI * u2;
    const n0 = r * Math.cos(theta);
    const n1 = r * Math.sin(theta);
    rawNoise[i] = n0;
    rawNoisePower += n0 * n0;
    if (i + 1 < clean.length) {
      rawNoise[i + 1] = n1;
      rawNoisePower += n1 * n1;
    }
  }
  rawNoisePower /= clean.length;
  const scale = Math.sqrt(targetNoisePower / Math.max(1e-12, rawNoisePower));

  const out = new Float32Array(clean.length);
  for (let i = 0; i < clean.length; i++) {
    const v = clean[i] + rawNoise[i] * scale;
    out[i] = v > 1 ? 1 : v < -1 ? -1 : v;
  }
  return out;
}

/** Apply a 2nd-order Butterworth biquad filter (type: "highpass" | "lowpass"). */
function applyBiquad(pcm, type, cutoffHz, sampleRate = SAMPLE_RATE, q = Math.SQRT1_2) {
  const omega = (2 * Math.PI * Math.max(10, Math.min(sampleRate * 0.45, cutoffHz))) / sampleRate;
  const sinW = Math.sin(omega);
  const cosW = Math.cos(omega);
  const alpha = sinW / (2 * q);

  let b0 = 0;
  let b1 = 0;
  let b2 = 0;
  if (type === "highpass") {
    b0 = (1 + cosW) / 2;
    b1 = -(1 + cosW);
    b2 = (1 + cosW) / 2;
  } else {
    b0 = (1 - cosW) / 2;
    b1 = 1 - cosW;
    b2 = (1 - cosW) / 2;
  }
  const a0 = 1 + alpha;
  const a1 = -2 * cosW;
  const a2 = 1 - alpha;

  const nb0 = b0 / a0;
  const nb1 = b1 / a0;
  const nb2 = b2 / a0;
  const na1 = a1 / a0;
  const na2 = a2 / a0;

  const out = new Float32Array(pcm.length);
  let x1 = 0;
  let x2 = 0;
  let y1 = 0;
  let y2 = 0;
  for (let i = 0; i < pcm.length; i++) {
    const x0 = Number.isFinite(pcm[i]) ? pcm[i] : 0;
    const y0 = nb0 * x0 + nb1 * x1 + nb2 * x2 - na1 * y1 - na2 * y2;
    x2 = x1;
    x1 = x0;
    y2 = y1;
    y1 = y0;
    out[i] = y0 > 1 ? 1 : y0 < -1 ? -1 : y0;
  }
  return out;
}

/** Telephone-band narrowband filter (cascaded 300 Hz high-pass + 3400 Hz low-pass). */
export function applyBandpassFilter(pcm, lowHz = 300, highHz = 3400, sampleRate = SAMPLE_RATE) {
  const { pcm: clean } = sanitizePcm(pcm);
  if (!clean.length) return new Float32Array(0);
  const hp = applyBiquad(clean, "highpass", lowHz, sampleRate);
  return applyBiquad(hp, "lowpass", highHz, sampleRate);
}

/** Apply hard clipping distortion by driving gain (+driveDb) and clamping to ±ceiling. */
export function applyHardClipping(pcm, driveDb = 12, ceiling = 0.35) {
  const { pcm: clean } = sanitizePcm(pcm);
  if (!clean.length) return new Float32Array(0);
  const drive = Math.pow(10, Number(driveDb) / 20);
  const limit = Math.max(0.05, Math.min(1, Number(ceiling) || 0.35));
  const out = new Float32Array(clean.length);
  for (let i = 0; i < clean.length; i++) {
    const driven = clean[i] * drive;
    const clipped = driven > limit ? limit : driven < -limit ? -limit : driven;
    out[i] = clipped;
  }
  return out;
}

/**
 * Deterministic reverberant-room simulation using sparse early reflections + exponential late tail
 * taps (zero external impulse files).
 */
export function applyReverbRoom(
  pcm,
  { rt60Sec = 0.55, wetMix = 0.42 } = {},
  sampleRate = SAMPLE_RATE,
) {
  const { pcm: clean } = sanitizePcm(pcm);
  if (!clean.length) return new Float32Array(0);
  const rt60 = Math.max(0.15, Math.min(2.0, Number(rt60Sec) || 0.55));
  const wet = Math.max(0, Math.min(0.85, Number(wetMix) || 0.42));
  const dry = 1 - wet * 0.5;
  const tapDelaysMs = [17, 29, 43, 61, 89, 127, 173, 229, 307, 401];
  const taps = tapDelaysMs.map((ms, idx) => {
    const delaySamples = Math.max(1, Math.round((ms / 1000) * sampleRate));
    const decay = Math.pow(10, (-3 * (ms / 1000)) / rt60);
    const sign = idx % 2 === 0 ? 1 : -1;
    return { delaySamples, gain: sign * decay * 0.34 };
  });

  const out = new Float32Array(clean.length);
  for (let i = 0; i < clean.length; i++) {
    let acc = clean[i] * dry;
    for (let t = 0; t < taps.length; t++) {
      const idx = i - taps[t].delaySamples;
      if (idx >= 0) {
        acc += clean[idx] * taps[t].gain * wet;
      }
    }
    out[i] = acc > 1 ? 1 : acc < -1 ? -1 : acc;
  }
  return out;
}

/** Resample PCM playback speed (`factor > 1` -> faster/shorter; `factor < 1` -> slower/longer). */
export function resampleSpeed(pcm, factor = 1.0) {
  const speed = Number(factor);
  if (!Number.isFinite(speed) || speed <= 0) {
    throw new Error(`Invalid speed factor: ${factor}`);
  }
  const { pcm: clean } = sanitizePcm(pcm);
  if (!clean.length || Math.abs(speed - 1) < 1e-6) return clean.slice();
  const outLen = Math.max(1, Math.round(clean.length / speed));
  const out = new Float32Array(outLen);
  const last = clean.length - 1;
  for (let i = 0; i < outLen; i++) {
    const pos = i * speed;
    const idx = Math.floor(pos);
    const frac = pos - idx;
    const s0 = idx <= last ? clean[idx] : 0;
    const s1 = idx + 1 <= last ? clean[idx + 1] : s0;
    out[i] = s0 + (s1 - s0) * frac;
  }
  return out;
}

/** Apply dB gain attenuation/boost to PCM. */
export function applyGainDb(pcm, gainDb = -18) {
  const { pcm: clean } = sanitizePcm(pcm);
  if (!clean.length) return new Float32Array(0);
  const gain = Math.pow(10, Number(gainDb) / 20);
  const out = new Float32Array(clean.length);
  for (let i = 0; i < clean.length; i++) {
    const v = clean[i] * gain;
    out[i] = v > 1 ? 1 : v < -1 ? -1 : v;
  }
  return out;
}

/** Synthesize pure digital silence at runtime (0.0 samples). */
export function generateSilence(durationSec = 4.0, sampleRate = SAMPLE_RATE) {
  const len = Math.max(1, Math.round(Number(durationSec) * sampleRate));
  return new Float32Array(len);
}

/** Synthesize a pure sine tone at runtime for hallucination probing. */
export function generatePureTone(
  { durationSec = 4.0, freqHz = 440, gainDb = -30 } = {},
  sampleRate = SAMPLE_RATE,
) {
  const len = Math.max(1, Math.round(Number(durationSec) * sampleRate));
  const amp = Math.min(1, Math.pow(10, Number(gainDb) / 20));
  const out = new Float32Array(len);
  for (let i = 0; i < len; i++) {
    out[i] = amp * Math.sin((2 * Math.PI * Number(freqHz) * i) / sampleRate);
  }
  return out;
}

/** Deterministic 16 kHz vowel-formant cadence synthesis (zero bundled media required). */
export function generateFormantSweep(durationSec = 3.0, sampleRate = SAMPLE_RATE) {
  const len = Math.max(1, Math.round(Number(durationSec) * sampleRate));
  const out = new Float32Array(len);
  for (let i = 0; i < len; i++) {
    const t = i / sampleRate;
    const env = Math.pow(Math.sin(Math.PI * ((t * 1.4) % 1)), 2) * 0.25;
    const f0 = 135 + 35 * Math.sin(2 * Math.PI * 0.65 * t);
    const f1 = 520 + 180 * Math.sin(2 * Math.PI * 1.1 * t);
    const f2 = 1480 + 360 * Math.cos(2 * Math.PI * 0.8 * t);
    const val = env * (
      0.55 * Math.sin(2 * Math.PI * f0 * t) +
      0.3 * Math.sin(2 * Math.PI * f1 * t) +
      0.15 * Math.sin(2 * Math.PI * f2 * t)
    );
    out[i] = Math.max(-1, Math.min(1, val));
  }
  return out;
}

/** Synthesize a named client-side 16 kHz audio preset. */
export function synthesizePresetPcm(synthKind, durationSec = 3.0, sampleRate = SAMPLE_RATE) {
  if (synthKind === "silence") return generateSilence(durationSec, sampleRate);
  if (synthKind === "tone") return generatePureTone({ durationSec }, sampleRate);
  return generateFormantSweep(durationSec, sampleRate);
}

/** Apply a named perturbation/trap preset from PERTURBATION_PRESETS to clean 16 kHz mono PCM. */
export function applyPerturbation(pcm, presetId) {
  const preset = PERTURBATION_PRESETS.find((p) => p.id === presetId) || PERTURBATION_PRESETS[0];
  if (preset.kind === "noise") return addGaussianNoiseAtSnr(pcm, preset.param, 1337);
  if (preset.kind === "reverb") {
    return applyReverbRoom(pcm, preset.param);
  }
  if (preset.kind === "bandpass") {
    return applyBandpassFilter(pcm, preset.param.lowHz, preset.param.highHz);
  }
  if (preset.kind === "clipping") {
    return applyHardClipping(pcm, preset.param.driveDb, preset.param.ceiling);
  }
  if (preset.kind === "speed") return resampleSpeed(pcm, preset.param);
  if (preset.kind === "gain") return applyGainDb(pcm, preset.param);
  if (preset.kind === "silence") return generateSilence(preset.param);
  if (preset.kind === "tone") return generatePureTone(preset.param);
  return sanitizePcm(pcm).pcm;
}

/** Normalize text into lowercase Unicode letter/number/apostrophe words for multilingual WER. */
export function normalizeWordsForWer(text) {
  const clean = String(text ?? "")
    .toLowerCase()
    .replace(/[\u2018\u2019]/g, "'")
    .replace(/[^\p{L}\p{N}'\s]/gu, " ")
    .replace(/\s+/g, " ")
    .trim();
  return clean ? clean.split(" ") : [];
}

/**
 * Compute Word Error Rate (WER) and optimal Levenshtein word-level diff ops
 * between a reference transcript and a hypothesis transcript.
 */
export function computeWerAndDiff(referenceText, hypothesisText) {
  const ref = normalizeWordsForWer(referenceText);
  const hyp = normalizeWordsForWer(hypothesisText);
  const m = ref.length;
  const n = hyp.length;

  const dp = Array.from({ length: m + 1 }, () => new Int32Array(n + 1));
  const bt = Array.from({ length: m + 1 }, () => new Uint8Array(n + 1));
  for (let i = 1; i <= m; i++) {
    dp[i][0] = i;
    bt[i][0] = 2;
  }
  for (let j = 1; j <= n; j++) {
    dp[0][j] = j;
    bt[0][j] = 3;
  }

  for (let i = 1; i <= m; i++) {
    for (let j = 1; j <= n; j++) {
      if (ref[i - 1] === hyp[j - 1]) {
        dp[i][j] = dp[i - 1][j - 1];
        bt[i][j] = 0;
      } else {
        const subCost = dp[i - 1][j - 1] + 1;
        const delCost = dp[i - 1][j] + 1;
        const insCost = dp[i][j - 1] + 1;
        if (subCost <= delCost && subCost <= insCost) {
          dp[i][j] = subCost;
          bt[i][j] = 1;
        } else if (delCost <= insCost) {
          dp[i][j] = delCost;
          bt[i][j] = 2;
        } else {
          dp[i][j] = insCost;
          bt[i][j] = 3;
        }
      }
    }
  }

  const ops = [];
  let i = m;
  let j = n;
  let substitutions = 0;
  let deletions = 0;
  let insertions = 0;
  while (i > 0 || j > 0) {
    const code = bt[i][j];
    if (i > 0 && j > 0 && code === 0) {
      ops.push({ kind: "equal", ref: ref[i - 1], hyp: hyp[j - 1] });
      i -= 1;
      j -= 1;
    } else if (i > 0 && j > 0 && code === 1) {
      ops.push({ kind: "sub", ref: ref[i - 1], hyp: hyp[j - 1] });
      substitutions += 1;
      i -= 1;
      j -= 1;
    } else if (i > 0 && (j === 0 || code === 2)) {
      ops.push({ kind: "del", ref: ref[i - 1], hyp: null });
      deletions += 1;
      i -= 1;
    } else {
      ops.push({ kind: "ins", ref: null, hyp: hyp[j - 1] });
      insertions += 1;
      j -= 1;
    }
  }
  ops.reverse();

  const distance = dp[m][n];
  const wer = m > 0 ? distance / m : n > 0 ? 1 : 0;
  return {
    wer,
    accuracy: Math.max(0, 1 - wer),
    distance,
    substitutions,
    deletions,
    insertions,
    refCount: m,
    hypCount: n,
    ops,
  };
}

/**
 * Formula-safe RFC 4180 CSV cell escaping (OWASP CSV injection protection).
 * Prefixes `'` whenever a cell matches `/^[ \t\r\n]*[=+\-@\t\r]/`, then quotes if needed.
 */
export function escapeCsvCell(value) {
  let s = String(value ?? "").replace(/\r\n/g, "\n");
  if (/^[ \t\r\n]*[=+\-@\t\r]/.test(s)) {
    s = `'${s}`;
  }
  if (/[",\r\n]/.test(s)) {
    return `"${s.replace(/"/g, '""')}"`;
  }
  return s;
}

/** Format rows into formula-safe RFC 4180 CSV; always emits explicit headers even on 0 rows. */
export function formatCsvRows(rows, headers) {
  const cols = Array.isArray(headers) ? headers : [];
  const lines = [];
  if (cols.length) {
    lines.push(cols.map((h) => escapeCsvCell(h)).join(","));
  }
  for (const row of rows || []) {
    lines.push(cols.map((h) => escapeCsvCell(row?.[h] ?? "")).join(","));
  }
  return lines.join("\r\n") + (lines.length ? "\r\n" : "");
}

/** Sanitize transcript text for subtitle / Markdown export (strips control chars & arrow sequences). */
export function sanitizeExportText(
  text,
  { collapseBlankLines = false, flattenNewlines = false } = {},
) {
  let out = String(text ?? "")
    .replace(/[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]/g, "")
    .replace(/\r\n?/g, "\n")
    .replace(/-{2,}>/g, "->");
  if (collapseBlankLines) {
    out = out.split("\n").map((l) => l.trim()).filter(Boolean).join("\n");
  }
  if (flattenNewlines) {
    out = out.replace(/[\r\n]+/g, " ").replace(/\s+/g, " ");
  }
  return out.trim();
}

function escapeVttBody(text) {
  return sanitizeExportText(text, { collapseBlankLines: true })
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");
}

function escapeMarkdownField(text) {
  return sanitizeExportText(text, { flattenNewlines: true }).replace(/\|/g, "\\|");
}

function formatCueTime(sec, sep = ",") {
  const totalMs = Math.max(0, Math.round((Number(sec) || 0) * 1000));
  const hrs = Math.floor(totalMs / 3600000);
  const mins = Math.floor((totalMs % 3600000) / 60000);
  const secs = Math.floor((totalMs % 60000) / 1000);
  const ms = totalMs % 1000;
  return (
    String(hrs).padStart(2, "0") +
    ":" +
    String(mins).padStart(2, "0") +
    ":" +
    String(secs).padStart(2, "0") +
    sep +
    String(ms).padStart(3, "0")
  );
}

/** Format clip/chunk items into sanitized SubRip (.srt) cues. Returns "" when empty. */
export function formatSrt(items) {
  const cues = [];
  let cursor = 0;
  let idx = 1;
  for (const item of items || []) {
    const dur = Math.max(0.2, Number(item?.durationSec) || 1.0);
    const start = Number.isFinite(item?.startSec) ? item.startSec : cursor;
    const end = Number.isFinite(item?.endSec) ? item.endSec : start + dur;
    const body = sanitizeExportText(item?.text, {
      collapseBlankLines: true,
    }) || "(no speech detected)";
    cues.push(`${idx}\n${formatCueTime(start, ",")} --> ${formatCueTime(end, ",")}\n${body}`);
    cursor = end;
    idx += 1;
  }
  return cues.join("\n\n") + (cues.length ? "\n" : "");
}

/** Format clip/chunk items into sanitized WebVTT (.vtt) cues (escaped `&<>`). */
export function formatVtt(items) {
  const cues = ["WEBVTT"];
  let cursor = 0;
  for (const item of items || []) {
    const dur = Math.max(0.2, Number(item?.durationSec) || 1.0);
    const start = Number.isFinite(item?.startSec) ? item.startSec : cursor;
    const end = Number.isFinite(item?.endSec) ? item.endSec : start + dur;
    const body = escapeVttBody(item?.text) || "(no speech detected)";
    cues.push(`${formatCueTime(start, ".")} --> ${formatCueTime(end, ".")}\n${body}`);
    cursor = end;
  }
  return cues.join("\n\n") + "\n";
}

/** Format clip/batch items into sanitized Markdown notes. */
export function formatMarkdown(items, meta = {}) {
  const lines = [
    `# ${escapeMarkdownField(meta.title || "Whisper-Small Multilingual Transcript Export")}`,
    "",
    `- **HF ONNX model:** \`${HF_MODEL_ID}\` (${MODEL_DTYPE}, ${MODEL_SIZE_MB} MB ONNX / ${MODEL_TOTAL_MB} MB total WASM, ${MODEL_LICENSE})`,
    `- **Upstream checkpoint:** \`${UPSTREAM_HF_ID}\` (${MODEL_PARAMS}, ${ENCODER_LAYERS}+${DECODER_LAYERS} layers, d_model=${D_MODEL}, ${ATTENTION_HEADS} heads, ${WHISPER_LANG_COUNT} languages)`,
    "",
  ];
  let idx = 1;
  for (const item of items || []) {
    const label = escapeMarkdownField(item?.label || `Clip ${idx}`);
    const dur = Number(item?.durationSec || 0).toFixed(2);
    const ms = Number(item?.ms || 0);
    const langTag = item?.usedLanguage ? ` · ${escapeMarkdownField(item.usedLanguage)}` : "";
    const taskTag = item?.task ? ` · ${escapeMarkdownField(item.task)}` : "";
    const text = escapeMarkdownField(item?.text || "(no speech detected)");
    lines.push(`## ${idx}. ${label} (${dur} s · ${ms} ms${langTag}${taskTag})`, "", text, "");
    idx += 1;
  }
  return lines.join("\n");
}

/** Serialize structured export JSON with `upstreamModel` key (safe under stage literal scans). */
export function formatJsonExport(payload) {
  return JSON.stringify(
    {
      upstreamModel: UPSTREAM_HF_ID,
      onnxModel: HF_MODEL_ID,
      license: MODEL_LICENSE,
      dtype: MODEL_DTYPE,
      ...payload,
    },
    null,
    2,
  );
}
