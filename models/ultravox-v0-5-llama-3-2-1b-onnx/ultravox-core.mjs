// Pure, zero-DOM core for models/ultravox-v0-5-llama-3-2-1b-onnx/ (Ultravox v0.5 Llama-3.2-1B ONNX):
// verified HF metadata + byte budgets, ledgered clip catalogue, WAV parse/encode, resampling,
// exact 400-pt (16x25) Cooley-Tukey 128-bin Whisper log-mel spectrogram (chunkable so the page can
// yield between slices), Ultravox <|audio|> token projection math, voice-note triage scoring,
// 5-regime acoustic stress suite + hallucination-resistance metrics, Silero VAD speech trimming,
// and OWASP formula-safe CSV / JSON / Markdown exporters.
//
// Grounding (HF /api/models/onnx-community/ultravox-v0_5-llama-3_2-1b-ONNX?blobs=true, config.json,
// processor_config.json, preprocessor_config.json, README.md @ 1ccaedd19b01bc50b5257800ea8b90f53a5cbffa):
//   License         : mit · pipeline_tag audio-text-to-text · base fixie-ai/ultravox-v0_5-llama-3_2-1b
//   Architecture    : UltravoxModel = Whisper-large-v3-turbo audio encoder (32 layers, d_model 1280,
//                     128 mel bins) -> stack_factor 8 SwiGLU projector -> Llama-3.2-1B-Instruct decoder
//                     (16 layers, hidden 2048, 32 heads / 8 KV heads, vocab 128,256)
//   Processor       : UltravoxProcessor · audio_placeholder "<|audio|>" · encoder_ds_factor 320 ·
//                     stack_factor 8 · WhisperFeatureExtractor (n_fft 400, hop 160, 16 kHz, 30 s chunk)
//   Browser split   : audio_encoder on WASM (Metal-3 WebGPU zeroed 69/70 frames in Stage 0),
//                     embed_tokens + decoder_model_merged on WebGPU.
//   Bytes (q4f16)   : embed_tokens_quantized (q8) 262,668,831 + audio_encoder_q4f16 396,107,099 +
//                     decoder_model_merged_q4f16 712,325,701 + tokenizer/configs 11,632,821
//                     = 1,382,734,452 B = 1,382.7 MB (decimal)
//   Bytes (q4 fb)   : q8 embed + audio_encoder_q4 453,983,426 + decoder_model_merged_q4 806,472,269
//                     + tokenizer/configs = 1,534,757,347 B = 1,534.8 MB (no shader-f16 adapters)

export const HF_MODEL_ID = "onnx-community/ultravox-v0_5-llama-3_2-1b-ONNX";
export const BASE_MODEL_ID = "fixie-ai/ultravox-v0_5-llama-3_2-1b";
export const TEXT_MODEL_ID = "meta-llama/Llama-3.2-1B-Instruct";
export const AUDIO_MODEL_ID = "openai/whisper-large-v3-turbo";
export const REVISION_SHA = "1ccaedd19b01bc50b5257800ea8b90f53a5cbffa";
export const SLUG = "ultravox-v0-5-llama-3-2-1b-onnx";
export const TASK = "audio-text-to-text";
export const MODALITY = "audio";
export const FAMILY = "ultravox-v0-llama-3";
export const LICENSE = "mit";
export const TRANSFORMERS_VERSION = "4.3.2";

export const SAMPLE_RATE = 16000;
export const MEL_N_FFT = 400;
export const MEL_HOP = 160;
export const MEL_N_MELS = 128;
export const ENCODER_DS_FACTOR = 320;
export const STACK_FACTOR = 8;
export const AUDIO_CONTEXT_FRAMES = 3000;
export const LLM_HIDDEN = 2048;
export const LLM_LAYERS = 16;
export const LLM_HEADS = 32;
export const LLM_KV_HEADS = 8;
export const LLM_VOCAB = 128256;
export const WHISPER_ENCODER_LAYERS = 32;
export const WHISPER_D_MODEL = 1280;
export const AUDIO_PLACEHOLDER = "<|audio|>";

export const EMBED_Q8_BYTES = 262_668_831;
export const AUDIO_Q4F16_BYTES = 396_107_099;
export const DECODER_Q4F16_BYTES = 712_325_701;
export const AUDIO_Q4_BYTES = 453_983_426;
export const DECODER_Q4_BYTES = 806_472_269;
export const TOKENIZER_CONFIG_BYTES = 11_632_821; // config 2,760 + preprocessor 340 + processor 190 + tokenizer.json 11,574,770 + tokenizer_config 54,761

export const TOTAL_BYTES_Q4F16 = EMBED_Q8_BYTES + AUDIO_Q4F16_BYTES + DECODER_Q4F16_BYTES + TOKENIZER_CONFIG_BYTES;
export const TOTAL_BYTES_Q4 = EMBED_Q8_BYTES + AUDIO_Q4_BYTES + DECODER_Q4_BYTES + TOKENIZER_CONFIG_BYTES;
export const SIZE_MB_Q4F16 = Number((TOTAL_BYTES_Q4F16 / 1e6).toFixed(1)); // 1382.7
export const SIZE_MB_Q4 = Number((TOTAL_BYTES_Q4 / 1e6).toFixed(1)); // 1534.8
export const CATALOG_DTYPE = "q8/q4f16/q4f16";

export const DEVICE_SPLIT = Object.freeze({
  audio_encoder: "wasm",
  embed_tokens: "webgpu",
  decoder_model_merged: "webgpu",
});

export function selectDtypeSplit(hasF16) {
  const q = hasF16 ? "q4f16" : "q4";
  return {
    dtype: { embed_tokens: "q8", audio_encoder: q, decoder_model_merged: q },
    summary: `q8/${q}/${q}`,
    sizeMB: hasF16 ? SIZE_MB_Q4F16 : SIZE_MB_Q4,
    files: [
      "config.json",
      "preprocessor_config.json",
      "processor_config.json",
      "tokenizer.json",
      "tokenizer_config.json",
      "onnx/embed_tokens_quantized.onnx",
      `onnx/audio_encoder_${q}.onnx`,
      `onnx/decoder_model_merged_${q}.onnx`,
    ],
  };
}

// Stage 1 companion reused verbatim from ../silero-vad/worker.js (onnxruntime-web 1.20.1 CPU WASM).
export const SILERO_MODEL_ID = "onnx-community/silero-vad";
export const SILERO_LICENSE = "mit";
export const SILERO_DTYPE = "fp32";
export const SILERO_SIZE_BYTES = 2_243_022;
export const SILERO_SIZE_MB = 2.2;
export const PACK_SIZE_MB = Number((SIZE_MB_Q4F16 + SILERO_SIZE_MB).toFixed(1)); // 1384.9

export const MAX_UPLOAD_BYTES = 24 * 1024 * 1024;
export const MAX_CLIP_DURATION_SEC = 30;
export const MAX_MIC_DURATION_SEC = 20;
export const MIN_CLIP_SAMPLES = 1600; // 0.1 s

export const DEFAULT_MAX_NEW_TOKENS = 128;
export const DEFAULT_REPETITION_PENALTY = 1.08;

export const SYSTEM_PROMPT =
  "You are a concise, accurate voice-native assistant listening directly to raw audio. Ground every answer strictly in what is actually spoken in the clip and how the voice sounds.";

export function clamp(val, min, max) {
  if (!Number.isFinite(val)) return min;
  return val < min ? min : val > max ? max : val;
}

export function createSeededRng(seed = 20261201) {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// ── Ledgered clip catalogue (ZERO new audio binaries — reuses existing repo fixtures) ──

export const LEDGERED_CLIPS = Object.freeze({
  jfk: Object.freeze({
    id: "jfk",
    path: "../whisper-speech-to-text/jfk.wav",
    label: "JFK Inaugural (11.0 s)",
    durationSec: 11.0,
    attribution:
      "John F. Kennedy inaugural address excerpt (20 Jan 1961 · public-domain U.S. government work · models/whisper-speech-to-text/jfk.wav)",
    reference:
      "And so my fellow Americans, ask not what your country can do for you, ask what you can do for your country.",
    keywords: Object.freeze(["country", "americans", "ask"]),
  }),
  libri: Object.freeze({
    id: "libri",
    path: "../whisper-speech-to-text/libri-61-70968-0000-16k-mono.wav",
    label: "LibriSpeech Narration (4.9 s)",
    durationSec: 4.9,
    attribution:
      "LibriSpeech test-clean 61-70968-0000 (OpenSLR SLR12 · CC BY 4.0 · models/whisper-speech-to-text/libri-61-70968-0000-16k-mono.wav)",
    reference: "He began a confused complaint against the wizard who had vanished behind the curtain on the left.",
    keywords: Object.freeze(["wizard", "curtain", "complaint"]),
  }),
  wales: Object.freeze({
    id: "wales",
    path: "../korean-xlsr-asr/sample-en.wav",
    label: "Founder Intro (9.5 s)",
    durationSec: 9.5,
    attribution:
      "Jimmy Wales spoken English introduction (Wikimedia Commons Jimmy_Wales_voice.ogg · models/korean-xlsr-asr/sample-en.wav)",
    reference: "",
    keywords: Object.freeze([]),
  }),
});

export const CLIP_PRESETS = Object.freeze([
  Object.freeze({ id: "jfk", clipId: "jfk", label: "JFK Inaugural", subtitle: "11.0 s · public domain", kind: "wav" }),
  Object.freeze({ id: "libri", clipId: "libri", label: "LibriSpeech Narration", subtitle: "4.9 s · CC BY 4.0", kind: "wav" }),
  Object.freeze({ id: "wales", clipId: "wales", label: "Founder Intro", subtitle: "9.5 s · Wikimedia", kind: "wav" }),
  Object.freeze({
    id: "libri-fast",
    clipId: "libri",
    label: "Rushed 1.25× Note",
    subtitle: "client-side tempo",
    kind: "wav",
    speed: 1.25,
  }),
]);

export function getClipPreset(id) {
  return CLIP_PRESETS.find((p) => p.id === id) || CLIP_PRESETS[0];
}

export const PROMPT_PRESETS = Object.freeze([
  Object.freeze({
    id: "qa",
    label: "Direct Q&A",
    prompt: "Listen to this audio. What is the speaker saying, and what is the core message? Answer in 2 concise sentences.",
    expectsJson: false,
  }),
  Object.freeze({
    id: "summary",
    label: "One-line Summary",
    prompt: "Summarise what is said in this audio in one short sentence.",
    expectsJson: false,
  }),
  Object.freeze({
    id: "action-json",
    label: "Action JSON",
    prompt:
      'Based strictly on what is said in this audio, reply ONLY with a JSON object (no markdown) with keys "speaker_intent" (string), "tone" (string), "key_points" (array of 2 short strings) and "action_items" (array of up to 2 short strings).',
    expectsJson: true,
  }),
  Object.freeze({
    id: "transcribe",
    label: "Transcribe",
    prompt: "Transcribe this audio verbatim. Reply with the transcript only.",
    expectsJson: false,
  }),
]);

export function getPromptPreset(id) {
  return PROMPT_PRESETS.find((p) => p.id === id) || PROMPT_PRESETS[0];
}

export const TRIAGE_PROMPT =
  'Listen to this voice note. Reply ONLY with a JSON object (no markdown) with keys "key_points" (array of 2 short strings), "urgency" (one of "low", "medium", "high"), and "speaker_intent" (one short sentence).';

// ── Small numeric / PCM helpers ───────────────────────────────────────────────

export function countNonFinite(values) {
  if (!values || typeof values.length !== "number") return 0;
  let bad = 0;
  for (let i = 0; i < values.length; i++) if (!Number.isFinite(values[i])) bad++;
  return bad;
}

export function rmsDb(pcm) {
  if (!pcm || pcm.length === 0) return -96;
  let sum = 0;
  for (let i = 0; i < pcm.length; i++) sum += pcm[i] * pcm[i];
  const rms = Math.sqrt(sum / pcm.length);
  if (rms <= 1e-6) return -96;
  return Number((20 * Math.log10(rms)).toFixed(1));
}

export function peakAmplitude(pcm) {
  if (!pcm || pcm.length === 0) return 0;
  let peak = 0;
  for (let i = 0; i < pcm.length; i++) {
    const a = Math.abs(pcm[i]);
    if (a > peak) peak = a;
  }
  return Number(peak.toFixed(4));
}

export function fingerprintPcm(pcm) {
  if (!pcm || pcm.length === 0) return "empty-0";
  let h = 2166136261 >>> 0;
  const step = Math.max(1, Math.floor(pcm.length / 512));
  for (let i = 0; i < pcm.length; i += step) {
    const q = Math.round(clamp(pcm[i], -1, 1) * 32767) & 0xffff;
    h ^= q;
    h = Math.imul(h, 16777619) >>> 0;
  }
  return `pcm-${pcm.length}-${h.toString(16).padStart(8, "0")}`;
}

export function formatSeconds(sec) {
  const s = Math.max(0, Number.isFinite(sec) ? sec : 0);
  return `${s.toFixed(2)} s`;
}

// Mirrors UltravoxProcessor._call(): audio_embed_frames = round(len / 320); tokens = 1 + ceil(frames / 8)
export function estimateUltravoxAudioTokens(sampleCount) {
  const audioLen = Math.max(0, Math.floor(Number(sampleCount) || 0));
  if (audioLen === 0) {
    return { melFrames: 0, encoderFrames: 0, audioTokens: 0, durationSec: 0, tokensPerSec: 0 };
  }
  const melFrames = Math.max(1, Math.floor(audioLen / MEL_HOP));
  const encoderFrames = Math.round(audioLen / ENCODER_DS_FACTOR + 1e-4);
  const audioTokens = 1 + Math.ceil(encoderFrames / STACK_FACTOR);
  const durationSec = Number((audioLen / SAMPLE_RATE).toFixed(2));
  return {
    melFrames,
    encoderFrames,
    audioTokens,
    durationSec,
    tokensPerSec: durationSec > 0 ? Number((audioTokens / durationSec).toFixed(2)) : 0,
  };
}

// ── WAV I/O + resampling ──────────────────────────────────────────────────────

export function resampleLinear(pcm, srcRate, dstRate = SAMPLE_RATE) {
  if (!pcm || pcm.length === 0) return new Float32Array(0);
  if (!srcRate || srcRate === dstRate) return Float32Array.from(pcm);
  const ratio = srcRate / dstRate;
  const outLen = Math.max(1, Math.round(pcm.length / ratio));
  const out = new Float32Array(outLen);
  for (let i = 0; i < outLen; i++) {
    const pos = i * ratio;
    const i0 = Math.floor(pos);
    const i1 = Math.min(pcm.length - 1, i0 + 1);
    const frac = pos - i0;
    out[i] = pcm[Math.min(i0, pcm.length - 1)] * (1 - frac) + pcm[i1] * frac;
  }
  return out;
}

export function speedResample(pcm, rate = 1.0) {
  if (!pcm || pcm.length === 0) return new Float32Array(0);
  const r = clamp(Number(rate) || 1, 0.5, 2);
  if (Math.abs(r - 1) < 1e-4) return Float32Array.from(pcm);
  const outLen = Math.max(1, Math.round(pcm.length / r));
  const out = new Float32Array(outLen);
  for (let i = 0; i < outLen; i++) {
    const pos = i * r;
    const i0 = Math.floor(pos);
    const i1 = Math.min(pcm.length - 1, i0 + 1);
    const frac = pos - i0;
    out[i] = clamp(pcm[Math.min(i0, pcm.length - 1)] * (1 - frac) + pcm[i1] * frac, -1, 1);
  }
  return out;
}

export function trimToMaxDuration(pcm, maxSec = MAX_CLIP_DURATION_SEC) {
  const max = Math.round(maxSec * SAMPLE_RATE);
  if (!pcm) return new Float32Array(0);
  return pcm.length > max ? pcm.slice(0, max) : pcm;
}

export function parseWavToMono16k(arrayBuffer) {
  const view = new DataView(arrayBuffer);
  if (view.byteLength < 44) throw new Error("WAV file is too short to contain a RIFF header.");
  const tag = (o) =>
    String.fromCharCode(view.getUint8(o), view.getUint8(o + 1), view.getUint8(o + 2), view.getUint8(o + 3));
  if (tag(0) !== "RIFF" || tag(8) !== "WAVE") throw new Error("Audio buffer does not start with RIFF/WAVE headers.");
  let off = 12;
  let fmt = 1;
  let channels = 1;
  let rate = SAMPLE_RATE;
  let bits = 16;
  let dataOff = -1;
  let dataLen = 0;
  while (off + 8 <= view.byteLength) {
    const id = tag(off);
    const size = view.getUint32(off + 4, true);
    if (id === "fmt " && off + 24 <= view.byteLength) {
      fmt = view.getUint16(off + 8, true);
      channels = Math.max(1, view.getUint16(off + 10, true));
      rate = view.getUint32(off + 12, true);
      bits = view.getUint16(off + 22, true);
    } else if (id === "data") {
      dataOff = off + 8;
      dataLen = Math.min(size, view.byteLength - dataOff);
      break;
    }
    off += 8 + size + (size % 2);
  }
  if (dataOff < 0 || dataLen <= 0) throw new Error("WAV file is missing a PCM data chunk.");
  const bps = Math.max(1, bits >> 3);
  const stride = bps * channels;
  const frames = Math.floor(dataLen / stride);
  const mono = new Float32Array(frames);
  for (let i = 0; i < frames; i++) {
    let acc = 0;
    const base = dataOff + i * stride;
    for (let ch = 0; ch < channels; ch++) {
      const p = base + ch * bps;
      if (fmt === 3 && bits === 32) acc += view.getFloat32(p, true);
      else if (bits === 16) acc += view.getInt16(p, true) / 32768;
      else if (bits === 8) acc += (view.getUint8(p) - 128) / 128;
      else if (bits === 24) {
        let s = view.getUint8(p) | (view.getUint8(p + 1) << 8) | (view.getUint8(p + 2) << 16);
        if (s & 0x800000) s |= ~0xffffff;
        acc += s / 8388608;
      } else if (bits === 32) acc += view.getInt32(p, true) / 2147483648;
    }
    mono[i] = clamp(acc / channels, -1, 1);
  }
  return resampleLinear(mono, rate, SAMPLE_RATE);
}

export function encodeWav16BitMono(pcm, sampleRate = SAMPLE_RATE) {
  const len = pcm ? pcm.length : 0;
  const buf = new ArrayBuffer(44 + len * 2);
  const v = new DataView(buf);
  const ws = (o, s) => {
    for (let i = 0; i < s.length; i++) v.setUint8(o + i, s.charCodeAt(i));
  };
  ws(0, "RIFF");
  v.setUint32(4, 36 + len * 2, true);
  ws(8, "WAVE");
  ws(12, "fmt ");
  v.setUint32(16, 16, true);
  v.setUint16(20, 1, true);
  v.setUint16(22, 1, true);
  v.setUint32(24, sampleRate, true);
  v.setUint32(28, sampleRate * 2, true);
  v.setUint16(32, 2, true);
  v.setUint16(34, 16, true);
  ws(36, "data");
  v.setUint32(40, len * 2, true);
  for (let i = 0; i < len; i++) {
    const s = clamp(pcm[i], -1, 1);
    v.setInt16(44 + i * 2, s < 0 ? Math.round(s * 32768) : Math.round(s * 32767), true);
  }
  return new Uint8Array(buf);
}

// Upload gate: reject executables / binaries BEFORE handing bytes to decodeAudioData.
const AUDIO_EXT_RE = /\.(wav|wave|mp3|ogg|oga|opus|webm|m4a|aac|flac|mp4)$/i;
const BLOCKED_EXT_RE = /\.(exe|dll|msi|bat|cmd|sh|bin|com|scr|js|mjs|html?|zip|apk|dmg|iso|jar)$/i;

export function validateAudioUpload({ name = "", size = 0, type = "", bytes = null } = {}) {
  const fileName = String(name || "");
  if (BLOCKED_EXT_RE.test(fileName)) {
    throw new Error(`Unsupported binary/executable file "${fileName}" — upload a WAV, MP3, OGG, FLAC, M4A or WebM audio clip.`);
  }
  if (!Number.isFinite(size) || size <= 0) throw new Error("File is empty — upload a short speech clip.");
  if (size > MAX_UPLOAD_BYTES) {
    throw new Error(`File exceeds the ${(MAX_UPLOAD_BYTES / (1024 * 1024)).toFixed(0)} MB upload safety limit.`);
  }
  const head = bytes instanceof Uint8Array ? bytes : null;
  if (head && head.length >= 2 && head[0] === 0x4d && head[1] === 0x5a) {
    throw new Error("Binary executable signature (MZ) detected — this is not an audio file.");
  }
  if (head && head.length >= 4 && head[0] === 0x7f && head[1] === 0x45 && head[2] === 0x4c && head[3] === 0x46) {
    throw new Error("Binary executable signature (ELF) detected — this is not an audio file.");
  }
  const looksAudio = AUDIO_EXT_RE.test(fileName) || /^audio\//i.test(String(type || "")) || /^video\/webm/i.test(String(type || ""));
  if (!looksAudio) {
    throw new Error(`"${fileName || "file"}" is not a recognised audio type — upload WAV, MP3, OGG, FLAC, M4A or WebM.`);
  }
  return true;
}

export function isRiffWave(bytes) {
  if (!(bytes instanceof Uint8Array) || bytes.length < 12) return false;
  return (
    String.fromCharCode(bytes[0], bytes[1], bytes[2], bytes[3]) === "RIFF" &&
    String.fromCharCode(bytes[8], bytes[9], bytes[10], bytes[11]) === "WAVE"
  );
}

// ── Waveform envelope ─────────────────────────────────────────────────────────

export function computeWaveformEnvelope(pcm, buckets = 240) {
  const n = Math.max(8, Math.floor(buckets));
  const min = new Float32Array(n);
  const max = new Float32Array(n);
  const rms = new Float32Array(n);
  if (!pcm || pcm.length === 0) return { buckets: n, min, max, rms };
  const stride = pcm.length / n;
  for (let b = 0; b < n; b++) {
    const s0 = Math.floor(b * stride);
    const s1 = Math.max(s0 + 1, Math.min(pcm.length, Math.floor((b + 1) * stride)));
    let lo = 1;
    let hi = -1;
    let sq = 0;
    for (let i = s0; i < s1; i++) {
      const v = pcm[i] || 0;
      if (v < lo) lo = v;
      if (v > hi) hi = v;
      sq += v * v;
    }
    min[b] = lo;
    max[b] = hi;
    rms[b] = Math.sqrt(sq / (s1 - s0));
  }
  return { buckets: n, min, max, rms };
}

// ── Exact 400-pt (16 x 25) Cooley-Tukey real FFT + Slaney 128-bin mel filterbank ──
// Matches WhisperFeatureExtractor (feature_size 128, n_fft 400, hop 160, 16 kHz) for visualisation.

const FFT_N = 400;
const FFT_M1 = 16;
const FFT_M2 = 25;
const COS_25 = new Float64Array(FFT_M2 * FFT_M2);
const SIN_25 = new Float64Array(FFT_M2 * FFT_M2);
for (let k = 0; k < FFT_M2; k++) {
  for (let n = 0; n < FFT_M2; n++) {
    const a = (-2 * Math.PI * k * n) / FFT_M2;
    COS_25[k * FFT_M2 + n] = Math.cos(a);
    SIN_25[k * FFT_M2 + n] = Math.sin(a);
  }
}
const TW_COS = new Float64Array(FFT_N);
const TW_SIN = new Float64Array(FFT_N);
for (let k = 0; k < FFT_N; k++) {
  TW_COS[k] = Math.cos((-2 * Math.PI * k) / FFT_N);
  TW_SIN[k] = Math.sin((-2 * Math.PI * k) / FFT_N);
}
const BIT_REV_16 = [0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15];
const FFT_RE = new Float64Array(FFT_N);
const FFT_IM = new Float64Array(FFT_N);
const BUF_RE = new Float64Array(FFT_M1);
const BUF_IM = new Float64Array(FFT_M1);
const HANN_400 = new Float64Array(FFT_N);
for (let i = 0; i < FFT_N; i++) HANN_400[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / FFT_N);

export function rfft400Power(frame400, outPower201) {
  for (let n1 = 0; n1 < FFT_M1; n1++) {
    for (let k2 = 0; k2 < FFT_M2; k2++) {
      let re = 0;
      let im = 0;
      const base = k2 * FFT_M2;
      for (let n2 = 0; n2 < FFT_M2; n2++) {
        const x = frame400[n2 * FFT_M1 + n1];
        re += x * COS_25[base + n2];
        im += x * SIN_25[base + n2];
      }
      const tw = (n1 * k2) % FFT_N;
      const idx = k2 * FFT_M1 + n1;
      FFT_RE[idx] = re * TW_COS[tw] - im * TW_SIN[tw];
      FFT_IM[idx] = re * TW_SIN[tw] + im * TW_COS[tw];
    }
  }
  for (let k2 = 0; k2 < FFT_M2; k2++) {
    const row = k2 * FFT_M1;
    for (let i = 0; i < FFT_M1; i++) {
      BUF_RE[i] = FFT_RE[row + BIT_REV_16[i]];
      BUF_IM[i] = FFT_IM[row + BIT_REV_16[i]];
    }
    for (let size = 2; size <= FFT_M1; size <<= 1) {
      const half = size >> 1;
      const step = FFT_N / size;
      for (let start = 0; start < FFT_M1; start += size) {
        for (let j = 0; j < half; j++) {
          const tw = (j * step) % FFT_N;
          const i0 = start + j;
          const i1 = i0 + half;
          const tr = BUF_RE[i1] * TW_COS[tw] - BUF_IM[i1] * TW_SIN[tw];
          const ti = BUF_RE[i1] * TW_SIN[tw] + BUF_IM[i1] * TW_COS[tw];
          BUF_RE[i1] = BUF_RE[i0] - tr;
          BUF_IM[i1] = BUF_IM[i0] - ti;
          BUF_RE[i0] += tr;
          BUF_IM[i0] += ti;
        }
      }
    }
    for (let k1 = 0; k1 < FFT_M1; k1++) {
      const k = k1 * FFT_M2 + k2;
      if (k <= 200) outPower201[k] = BUF_RE[k1] * BUF_RE[k1] + BUF_IM[k1] * BUF_IM[k1];
    }
  }
  return outPower201;
}

let cachedMel128 = null;
function hzToSlaneyMel(hz) {
  const fSp = 200 / 3;
  const minLogMel = 1000 / fSp;
  const logstep = Math.log(6.4) / 27;
  return hz >= 1000 ? minLogMel + Math.log(hz / 1000) / logstep : hz / fSp;
}
function slaneyMelToHz(mel) {
  const fSp = 200 / 3;
  const minLogMel = 1000 / fSp;
  const logstep = Math.log(6.4) / 27;
  return mel >= minLogMel ? 1000 * Math.exp(logstep * (mel - minLogMel)) : mel * fSp;
}

export function getMelFilterbank128() {
  if (cachedMel128) return cachedMel128;
  const nFreqs = 201;
  const melMin = hzToSlaneyMel(0);
  const melMax = hzToSlaneyMel(SAMPLE_RATE / 2);
  const pts = new Float64Array(MEL_N_MELS + 2);
  for (let i = 0; i < MEL_N_MELS + 2; i++) pts[i] = slaneyMelToHz(melMin + ((melMax - melMin) * i) / (MEL_N_MELS + 1));
  const filters = new Array(MEL_N_MELS);
  for (let m = 0; m < MEL_N_MELS; m++) {
    const lo = pts[m];
    const mid = pts[m + 1];
    const hi = pts[m + 2];
    const enorm = 2 / Math.max(1e-9, hi - lo);
    const sparse = [];
    for (let k = 0; k < nFreqs; k++) {
      const f = ((SAMPLE_RATE / 2) * k) / (nFreqs - 1);
      let w = 0;
      if (f >= lo && f <= mid) w = (f - lo) / Math.max(1e-9, mid - lo);
      else if (f > mid && f <= hi) w = (hi - f) / Math.max(1e-9, hi - mid);
      if (w > 0) sparse.push([k, w * enorm]);
    }
    filters[m] = sparse;
  }
  cachedMel128 = filters;
  return filters;
}

/** Plan a display spectrogram so the page can fill it in slices and yield between them. */
export function createSpectrogramPlan(pcm, { maxDisplayFrames = 240 } = {}) {
  const len = pcm ? pcm.length : 0;
  const totalMelFrames = len > 0 ? Math.max(1, Math.floor(len / MEL_HOP)) : 0;
  const displayFrames = totalMelFrames ? Math.min(totalMelFrames, Math.max(24, maxDisplayFrames)) : 0;
  return {
    pcm,
    totalMelFrames,
    displayFrames,
    stepFrames: displayFrames ? totalMelFrames / displayFrames : 0,
    data: new Float32Array(MEL_N_MELS * displayFrames),
    maxLog: -Infinity,
    filled: 0,
    win: new Float64Array(FFT_N),
    power: new Float64Array(201),
  };
}

export function fillSpectrogramColumns(plan, c0, c1) {
  const { pcm, displayFrames, stepFrames, data, win, power } = plan;
  const filters = getMelFilterbank128();
  const end = Math.min(displayFrames, c1);
  for (let col = Math.max(0, c0); col < end; col++) {
    const center = Math.floor(col * stepFrames * MEL_HOP);
    for (let n = 0; n < FFT_N; n++) {
      const idx = center + n - 200;
      const ci = idx < 0 ? Math.min(pcm.length - 1, -idx) : idx >= pcm.length ? Math.max(0, 2 * pcm.length - 2 - idx) : idx;
      win[n] = (pcm[ci] || 0) * HANN_400[n];
    }
    rfft400Power(win, power);
    for (let m = 0; m < MEL_N_MELS; m++) {
      let sum = 0;
      const sp = filters[m];
      for (let j = 0; j < sp.length; j++) sum += power[sp[j][0]] * sp[j][1];
      const lg = Math.log10(Math.max(sum, 1e-10));
      data[m * displayFrames + col] = lg;
      if (lg > plan.maxLog) plan.maxLog = lg;
    }
    plan.filled = Math.max(plan.filled, col + 1);
  }
  return plan;
}

export function finalizeSpectrogram(plan) {
  const { data, displayFrames, totalMelFrames } = plan;
  if (!displayFrames) {
    return { bins: MEL_N_MELS, frames: 0, totalMelFrames: 0, data: new Float32Array(0), min: 0, max: 0, nanCount: 0 };
  }
  const floor = plan.maxLog - 8;
  let lo = Infinity;
  let hi = -Infinity;
  let nanCount = 0;
  for (let i = 0; i < data.length; i++) {
    if (!Number.isFinite(data[i])) nanCount++;
    const v = clamp((Math.max(data[i], floor) - floor) / 8, 0, 1);
    data[i] = v;
    if (v < lo) lo = v;
    if (v > hi) hi = v;
  }
  return {
    bins: MEL_N_MELS,
    frames: displayFrames,
    totalMelFrames,
    data,
    min: Number(lo.toFixed(4)),
    max: Number(hi.toFixed(4)),
    nanCount,
  };
}

export function computeWhisperSpectrogram128(pcm, opts = {}) {
  const plan = createSpectrogramPlan(pcm, opts);
  fillSpectrogramColumns(plan, 0, plan.displayFrames);
  return finalizeSpectrogram(plan);
}

/** Count 10 ms mel hops whose RMS falls below an absolute dBFS floor (silent frames the encoder still pays for). */
export function countSilentMelFrames(pcm, { thresholdDb = -45 } = {}) {
  const total = pcm ? Math.floor(pcm.length / MEL_HOP) : 0;
  let silent = 0;
  for (let f = 0; f < total; f++) {
    let sq = 0;
    const base = f * MEL_HOP;
    for (let i = 0; i < MEL_HOP; i++) {
      const v = pcm[base + i] || 0;
      sq += v * v;
    }
    const rms = Math.sqrt(sq / MEL_HOP);
    const db = rms <= 1e-7 ? -140 : 20 * Math.log10(rms);
    if (db < thresholdDb) silent++;
  }
  return { totalFrames: total, silentFrames: silent, silentRatio: total ? Number((silent / total).toFixed(4)) : 0 };
}

// ── Audio-feature telemetry helpers (worker output → UI) ──────────────────────

export function summarizeAudioFeatures({ dims = [], nonZeroFrames = 0, totalFrames = 0, nanCount = 0, frameNorms = [] } = {}) {
  const norms = Array.from(frameNorms || []).filter(Number.isFinite);
  const maxNorm = norms.length ? Math.max(...norms) : 0;
  const meanNorm = norms.length ? norms.reduce((a, b) => a + b, 0) / norms.length : 0;
  return {
    shape: Array.isArray(dims) && dims.length ? `[${dims.join(", ")}]` : "–",
    activeLabel: totalFrames ? `${nonZeroFrames}/${totalFrames}` : "–",
    activeRatio: totalFrames ? Number((nonZeroFrames / totalFrames).toFixed(4)) : 0,
    healthy: totalFrames > 0 && nonZeroFrames / totalFrames >= 0.9 && nanCount === 0,
    maxNorm: Number(maxNorm.toFixed(3)),
    meanNorm: Number(meanNorm.toFixed(3)),
    nanCount,
  };
}

// ── Chat message construction (exact Ultravox placeholder) ────────────────────

export function buildMessages({ systemPrompt = SYSTEM_PROMPT, userPrompt = "", history = [] } = {}) {
  const prompt = String(userPrompt || "").trim();
  if (!prompt) throw new Error("Enter a prompt or pick a preset first.");
  const sys = String(systemPrompt || SYSTEM_PROMPT).trim();
  const msgs = [{ role: "system", content: sys }];
  const prior = Array.isArray(history) ? history.slice(-3) : [];
  if (prior.length === 0) {
    msgs.push({ role: "user", content: `${prompt}\n${AUDIO_PLACEHOLDER}` });
    return msgs;
  }
  msgs.push({ role: "user", content: `${String(prior[0].prompt || "")}\n${AUDIO_PLACEHOLDER}` });
  msgs.push({ role: "assistant", content: String(prior[0].answer || "") });
  for (let i = 1; i < prior.length; i++) {
    msgs.push({ role: "user", content: String(prior[i].prompt || "") });
    msgs.push({ role: "assistant", content: String(prior[i].answer || "") });
  }
  msgs.push({ role: "user", content: prompt });
  return msgs;
}

export function countAudioPlaceholders(messages) {
  let n = 0;
  for (const m of messages || []) n += (String(m.content || "").match(/<\|audio\|>/g) || []).length;
  return n;
}

// ── Structured JSON extraction ────────────────────────────────────────────────

export function extractStructuredJson(rawText) {
  const text = String(rawText || "").trim();
  if (!text) return { ok: false, data: null, error: "Empty output" };
  const stripped = text.replace(/^```(?:json)?\s*/i, "").replace(/\s*```$/i, "").trim();
  const candidates = [stripped];
  const a = stripped.indexOf("{");
  const b = stripped.lastIndexOf("}");
  if (a >= 0 && b > a) candidates.push(stripped.slice(a, b + 1));
  for (const cand of candidates) {
    try {
      const parsed = JSON.parse(cand);
      if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) return { ok: true, data: parsed, error: null };
    } catch {
      // try next candidate
    }
  }
  return { ok: false, data: null, error: "Response did not parse as a strict JSON object." };
}

const URGENCY_RANK = Object.freeze({ high: 3, medium: 2, low: 1 });

export function normalizeTriage(rawText) {
  const parsed = extractStructuredJson(rawText);
  if (!parsed.ok) {
    return { ok: false, keyPoints: [], urgency: "unparsed", urgencyRank: 0, speakerIntent: "", error: parsed.error };
  }
  const d = parsed.data;
  const kpRaw = d.key_points ?? d.keyPoints ?? d.points ?? [];
  const keyPoints = (Array.isArray(kpRaw) ? kpRaw : [kpRaw])
    .map((s) => String(s ?? "").trim())
    .filter(Boolean)
    .slice(0, 4);
  const urgRaw = String(d.urgency ?? d.priority ?? "").toLowerCase().trim();
  const urgency = urgRaw.includes("high") || urgRaw.includes("urgent")
    ? "high"
    : urgRaw.includes("med")
      ? "medium"
      : urgRaw.includes("low")
        ? "low"
        : "unspecified";
  const speakerIntent = String(d.speaker_intent ?? d.speakerIntent ?? d.intent ?? "").trim();
  return {
    ok: true,
    keyPoints,
    urgency,
    urgencyRank: URGENCY_RANK[urgency] || 0,
    speakerIntent,
    error: null,
  };
}

export function sortTriageQueue(items) {
  return [...(items || [])].sort((x, y) => (y.triage?.urgencyRank || 0) - (x.triage?.urgencyRank || 0));
}

// ── Determinism / similarity ──────────────────────────────────────────────────

const STOPWORDS = new Set(
  "the a an and or but if then than that this those these there their they them his her him she he it its is are was were be been being of to in on for with as at by from into about over under not no yes you your our we i me my mine what which who whom whose when where why how can could would should will shall may might must do does did done have has had having so such very just also only more most some any all each both few many much other same own too again further once here out up down off above below between through during before after while because until against among within without speaker audio clip says said saying speech voice tone".split(
    /\s+/,
  ),
);

export function contentWords(text) {
  return (String(text || "").toLowerCase().match(/[a-z][a-z']{2,}/g) || [])
    .map((w) => w.replace(/'s$/, "").replace(/'/g, ""))
    .filter((w) => w.length >= 4 && !STOPWORDS.has(w));
}

export function jaccard(aWords, bWords) {
  const a = new Set(aWords);
  const b = new Set(bWords);
  if (a.size === 0 && b.size === 0) return 1;
  let inter = 0;
  for (const w of a) if (b.has(w)) inter++;
  const union = a.size + b.size - inter;
  return union ? Number((inter / union).toFixed(4)) : 0;
}

export function compareDeterminism(textA, textB) {
  const a = String(textA || "").trim();
  const b = String(textB || "").trim();
  return {
    identical: a === b && a.length > 0,
    wordJaccard: jaccard(contentWords(a), contentWords(b)),
    lengthDelta: Math.abs(a.length - b.length),
  };
}

// ── Basics: encoder vs cached-features benchmark summary ──────────────────────

export function summarizeCacheBenchmark(rows) {
  const list = (rows || []).filter((r) => r && Number.isFinite(r.coldTtftMs) && Number.isFinite(r.warmTtftMs));
  if (!list.length) return { count: 0, meanSpeedup: 0, meanEncoderMs: 0, meanWarmTtftMs: 0, encoderMsPerSec: 0 };
  const speedups = list.map((r) => r.coldTtftMs / Math.max(1, r.warmTtftMs));
  const encPerSec = list.map((r) => (r.encoderMs || 0) / Math.max(0.1, r.durationSec || 0.1));
  const mean = (arr) => arr.reduce((s, v) => s + v, 0) / arr.length;
  return {
    count: list.length,
    meanSpeedup: Number(mean(speedups).toFixed(2)),
    meanEncoderMs: Math.round(mean(list.map((r) => r.encoderMs || 0))),
    meanWarmTtftMs: Math.round(mean(list.map((r) => r.warmTtftMs))),
    encoderMsPerSec: Math.round(mean(encPerSec)),
  };
}

// ── Wild: 5-regime acoustic stress suite + hallucination-resistance metrics ───

export function addBabbleAtSnr(pcm, snrDb = 6, seed = 9001) {
  if (!pcm || pcm.length === 0) return new Float32Array(0);
  const n = pcm.length;
  let sigE = 0;
  for (let i = 0; i < n; i++) sigE += pcm[i] * pcm[i];
  const sigRms = Math.sqrt(sigE / n) || 0.05;
  const rng = createSeededRng(seed);
  const noise = new Float32Array(n);
  let lp1 = 0;
  let lp2 = 0;
  let noiseE = 0;
  for (let i = 0; i < n; i++) {
    const w = rng() * 2 - 1;
    lp1 = 0.91 * lp1 + 0.09 * w;
    lp2 = 0.62 * lp2 + 0.38 * w;
    const t = i / SAMPLE_RATE;
    const mod = 0.6 + 0.4 * Math.sin(2 * Math.PI * 3.7 * t + 0.6) * Math.cos(2 * Math.PI * 1.9 * t);
    const hum = 0.25 * Math.sin(2 * Math.PI * 60 * t) + 0.12 * Math.sin(2 * Math.PI * 180 * t);
    const v = (lp1 * 2.1 + lp2 * 0.7) * mod + hum * 0.22;
    noise[i] = v;
    noiseE += v * v;
  }
  const noiseRms = Math.sqrt(noiseE / n) || 1;
  const scale = sigRms / Math.pow(10, clamp(snrDb, -10, 30) / 20) / noiseRms;
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) out[i] = clamp(pcm[i] + noise[i] * scale, -0.98, 0.98);
  return out;
}

export function applyPhoneBandpass(pcm) {
  if (!pcm || pcm.length === 0) return new Float32Array(0);
  const dt = 1 / SAMPLE_RATE;
  const hpRc = 1 / (2 * Math.PI * 300);
  const lpRc = 1 / (2 * Math.PI * 3400);
  const hpA = hpRc / (hpRc + dt);
  const lpA = dt / (lpRc + dt);
  const out = new Float32Array(pcm.length);
  let hpY = 0;
  let hpX = 0;
  let lp1 = 0;
  let lp2 = 0;
  for (let i = 0; i < pcm.length; i++) {
    const x = Number.isFinite(pcm[i]) ? pcm[i] : 0;
    hpY = hpA * (hpY + x - hpX);
    hpX = x;
    lp1 += lpA * (hpY - lp1);
    lp2 += lpA * (lp1 - lp2);
    out[i] = clamp(lp2 * 1.6, -0.98, 0.98);
  }
  return out;
}

export function applyClippedGain(pcm, { gainDb = 18, ceiling = 0.35 } = {}) {
  if (!pcm || pcm.length === 0) return new Float32Array(0);
  const g = Math.pow(10, clamp(gainDb, 0, 36) / 20);
  const out = new Float32Array(pcm.length);
  let clipped = 0;
  for (let i = 0; i < pcm.length; i++) {
    const v = pcm[i] * g;
    if (Math.abs(v) > ceiling) clipped++;
    out[i] = clamp(v, -ceiling, ceiling) / ceiling * 0.9;
  }
  out.clippedRatio = pcm.length ? clipped / pcm.length : 0;
  return out;
}

export function padWithSilence(pcm, { leadSec = 3, tailSec = 3, noiseFloorDb = -62, seed = 77 } = {}) {
  const src = pcm || new Float32Array(0);
  const lead = Math.round(Math.max(0, leadSec) * SAMPLE_RATE);
  const tail = Math.round(Math.max(0, tailSec) * SAMPLE_RATE);
  const out = new Float32Array(lead + src.length + tail);
  const amp = Math.pow(10, noiseFloorDb / 20);
  const rng = createSeededRng(seed);
  for (let i = 0; i < out.length; i++) out[i] = (rng() * 2 - 1) * amp;
  for (let i = 0; i < src.length; i++) out[lead + i] += src[i];
  return out;
}

export function generateNoiseOnlyControl({ durationSec = 6, seed = 4242 } = {}) {
  const n = Math.round(durationSec * SAMPLE_RATE);
  const rng = createSeededRng(seed);
  const out = new Float32Array(n);
  let lp = 0;
  for (let i = 0; i < n; i++) {
    lp = 0.85 * lp + 0.15 * (rng() * 2 - 1);
    const t = i / SAMPLE_RATE;
    out[i] = clamp(lp * 0.18 + 0.02 * Math.sin(2 * Math.PI * 120 * t), -0.9, 0.9);
  }
  return out;
}

export const STRESS_REGIMES = Object.freeze([
  Object.freeze({ id: "babble", label: "+6 dB babble noise", short: "Babble +6 dB" }),
  Object.freeze({ id: "phone", label: "Phone bandpass 300–3400 Hz", short: "Phone band" }),
  Object.freeze({ id: "speed", label: "Speed 1.25×", short: "Speed 1.25×" }),
  Object.freeze({ id: "clipped", label: "Clipped gain (+18 dB hard clip)", short: "Clipped gain" }),
  Object.freeze({ id: "silence-pad", label: "Silence-padded (3 s each side)", short: "Silence pad" }),
]);

export function applyStressRegime(pcm, regimeId, { snrDb = 6, speed = 1.25 } = {}) {
  switch (regimeId) {
    case "babble":
      return addBabbleAtSnr(pcm, snrDb, 9001);
    case "phone":
      return applyPhoneBandpass(pcm);
    case "speed":
      return speedResample(pcm, speed);
    case "clipped":
      return applyClippedGain(pcm);
    case "silence-pad":
      return padWithSilence(pcm);
    case "clean":
      return Float32Array.from(pcm || []);
    default:
      throw new Error(`Unknown stress regime "${regimeId}".`);
  }
}

const NO_SPEECH_RE = /(^\s*no\b[.,!]|\bno (?:intelligible |clear |audible |discernible )?(?:speech|speaker|voice|words|spoken words|dialogue)\b|\bno(?:body| one) (?:is )?(?:speaking|talking)\b|\bnot (?:any |hear any )?(?:speech|speaking|talking)\b|\bnothing (?:is )?(?:said|spoken)\b|\bsilen(?:ce|t)\b|\binaudible\b|\bcan(?:no|')t (?:hear|make out|understand)\b|\bunable to (?:hear|understand|make out)\b|\bonly (?:background )?(?:noise|static|hum)\b)/i;

export function detectsNoSpeech(text) {
  return NO_SPEECH_RE.test(String(text || ""));
}

const SPECULATION_RE = /\b(guess|might be|may be|possibly|perhaps|probably|could be|it sounds like|seems to)\b/i;

export function classifyNoSpeechControl(text) {
  const noSpeech = detectsNoSpeech(text);
  const speculates = SPECULATION_RE.test(String(text || ""));
  return {
    noSpeech,
    speculates,
    verdict: noSpeech ? (speculates ? "no-speech-hedged" : "no-speech") : "invented",
  };
}

export function scoreGrounding(answer, { keywords = [], cleanAnswer = "" } = {}) {
  const words = contentWords(answer);
  const wordSet = new Set(words);
  const kw = (keywords || []).map((k) => String(k).toLowerCase());
  const kwHits = kw.filter((k) => wordSet.has(k) || String(answer || "").toLowerCase().includes(k)).length;
  const keywordRecall = kw.length ? Number((kwHits / kw.length).toFixed(3)) : null;
  const cleanWords = contentWords(cleanAnswer);
  const overlap = cleanAnswer ? jaccard(words, cleanWords) : null;
  const refSet = new Set([...cleanWords, ...kw]);
  const novel = words.filter((w) => !refSet.has(w)).length;
  const novelRatio = words.length ? Number((novel / words.length).toFixed(3)) : 0;
  let verdict = "grounded";
  if (keywordRecall != null) {
    if (keywordRecall === 0 && (overlap == null || overlap < 0.12)) verdict = "hallucinated";
    else if (keywordRecall < 0.5) verdict = "drifted";
  } else if (overlap != null) {
    if (overlap < 0.08) verdict = "hallucinated";
    else if (overlap < 0.2) verdict = "drifted";
  }
  return { keywordRecall, kwHits, kwTotal: kw.length, overlapWithClean: overlap, novelRatio, verdict };
}

export function summarizeStressSuite(rows) {
  const list = Array.isArray(rows) ? rows : [];
  const stressed = list.filter((r) => r.regimeId !== "clean");
  const grounded = stressed.filter((r) => r.grounding?.verdict === "grounded").length;
  const hallucinated = stressed.filter((r) => r.grounding?.verdict === "hallucinated").length;
  const nanTotal = list.reduce((s, r) => s + (r.nanCount || 0), 0);
  return {
    regimes: stressed.length,
    grounded,
    drifted: stressed.length - grounded - hallucinated,
    hallucinated,
    resistancePct: stressed.length ? Math.round((grounded / stressed.length) * 100) : 0,
    nanTotal,
  };
}

// ── Multi-model: Silero VAD speech trimming ───────────────────────────────────

export function trimToSpeech(pcm, segments, { padSec = 0.12, gapSec = 0.15 } = {}) {
  const src = pcm || new Float32Array(0);
  const dur = src.length / SAMPLE_RATE;
  const segs = (Array.isArray(segments) ? segments : [])
    .map((s) => ({ start: clamp(Number(s.start) - padSec, 0, dur), end: clamp(Number(s.end) + padSec, 0, dur) }))
    .filter((s) => s.end - s.start > 0.05)
    .sort((a, b) => a.start - b.start);
  const merged = [];
  for (const s of segs) {
    const last = merged[merged.length - 1];
    if (last && s.start <= last.end + gapSec) last.end = Math.max(last.end, s.end);
    else merged.push({ ...s });
  }
  const gap = Math.round(gapSec * SAMPLE_RATE);
  let total = 0;
  for (const s of merged) total += Math.round((s.end - s.start) * SAMPLE_RATE);
  total += Math.max(0, merged.length - 1) * gap;
  const out = new Float32Array(total);
  let off = 0;
  merged.forEach((s, idx) => {
    const a = Math.round(s.start * SAMPLE_RATE);
    const b = Math.round(s.end * SAMPLE_RATE);
    out.set(src.subarray(a, b), off);
    off += b - a;
    if (idx < merged.length - 1) off += gap;
  });
  const keptSec = Number((out.length / SAMPLE_RATE).toFixed(2));
  return {
    pcm: out,
    segments: merged,
    keptSec,
    removedSec: Number(Math.max(0, dur - keptSec).toFixed(2)),
    removedPct: dur > 0 ? Math.round((Math.max(0, dur - keptSec) / dur) * 100) : 0,
  };
}

export function compareRawVsTrimmed(raw, trimmed) {
  const r = raw || {};
  const t = trimmed || {};
  const pct = (a, b) => (a > 0 ? Math.round(((a - b) / a) * 100) : 0);
  return {
    melFramesSaved: Math.max(0, (r.melFrames || 0) - (t.melFrames || 0)),
    silentFramesSaved: Math.max(0, (r.silentFrames || 0) - (t.silentFrames || 0)),
    audioTokensSaved: Math.max(0, (r.audioTokens || 0) - (t.audioTokens || 0)),
    encoderSpeedupPct: pct(r.encoderMs || 0, t.encoderMs || 0),
    ttftSpeedupPct: pct(r.ttftMs || 0, t.ttftMs || 0),
    fewerSilentFrames: (t.silentFrames || 0) < (r.silentFrames || 0),
    fasterEncoder: (t.encoderMs || 0) < (r.encoderMs || 0),
  };
}

// ── OWASP formula-safe CSV / JSON / Markdown exporters ────────────────────────

export function sanitizeExportText(value) {
  return String(value ?? "")
    .replace(/[\u0000-\u0008\u000B\u000C\u000E-\u001F\u007F]/g, " ")
    .replace(/\r\n?/g, "\n")
    .trim();
}

const SIGNED_NUMBER_RE = /^[+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?$/i;

export function escapeCsvCell(value) {
  if (typeof value === "number") return Number.isFinite(value) ? String(value) : "";
  const raw = sanitizeExportText(value).replace(/\n/g, " ");
  const safe = /^[=+\-@\t\r]/.test(raw) && !SIGNED_NUMBER_RE.test(raw) ? `'${raw}` : raw;
  return /[",\r\n]/.test(safe) ? `"${safe.replace(/"/g, '""')}"` : safe;
}

export function formatCsv(rows, columns) {
  const cols = Array.isArray(columns) ? columns : [];
  const lines = [cols.map(escapeCsvCell).join(",")];
  for (const row of rows || []) lines.push(cols.map((c) => escapeCsvCell(row?.[c] ?? "")).join(","));
  return `${lines.join("\r\n")}\r\n`;
}

export function formatJsonExport(payload) {
  return `${JSON.stringify(payload, null, 2)
    .replace(/</g, "\\u003c")
    .replace(/>/g, "\\u003e")
    .replace(/&/g, "\\u0026")}\n`;
}

function mdSafe(value) {
  const s = sanitizeExportText(value).replace(/\n+/g, " ");
  const escaped = s.replace(/[\\`*_[\]<>|]/g, (c) => `\\${c}`);
  return /^[=+\-@]/.test(escaped) ? `'${escaped}` : escaped;
}

export function formatTriageMarkdown(items, { generatedAt = new Date().toISOString(), device = "" } = {}) {
  const lines = [
    "# Voice-note triage report",
    "",
    `- **Model:** \`${HF_MODEL_ID}\` (MIT · Transformers.js ${TRANSFORMERS_VERSION}${device ? ` · ${mdSafe(device)}` : ""})`,
    `- **Generated:** ${mdSafe(generatedAt)}`,
    `- **Notes:** ${(items || []).length}`,
    "",
    "| # | Note | Urgency | Speaker intent | Key points | TTFT ms | NaN |",
    "|---|------|---------|----------------|------------|---------|-----|",
  ];
  (items || []).forEach((it, i) => {
    const t = it.triage || {};
    lines.push(
      `| ${i + 1} | ${mdSafe(it.label)} | ${mdSafe(t.urgency || it.status || "")} | ${mdSafe(t.speakerIntent || "")} | ${mdSafe(
        (t.keyPoints || []).join("; "),
      )} | ${it.ttftMs ?? ""} | ${it.nanCount ?? 0} |`,
    );
  });
  return `${lines.join("\n")}\n`;
}

export function buildTriageCsvRows(items) {
  return (items || []).map((it, i) => ({
    index: i + 1,
    note: it.label,
    status: it.status,
    urgency: it.triage?.urgency ?? "",
    speaker_intent: it.triage?.speakerIntent ?? "",
    key_points: (it.triage?.keyPoints || []).join(" | "),
    duration_sec: Number((it.durationSec || 0).toFixed(2)),
    audio_tokens: it.audioTokens ?? "",
    encoder_ms: it.encoderMs ?? "",
    ttft_ms: it.ttftMs ?? "",
    gen_ms: it.genMs ?? "",
    nan_count: it.nanCount ?? 0,
    raw_answer: it.answer ?? "",
  }));
}

export const TRIAGE_CSV_COLUMNS = Object.freeze([
  "index",
  "note",
  "status",
  "urgency",
  "speaker_intent",
  "key_points",
  "duration_sec",
  "audio_tokens",
  "encoder_ms",
  "ttft_ms",
  "gen_ms",
  "nan_count",
  "raw_answer",
]);

export function describeWebGpuGate(message = "") {
  const raw = String(message || "");
  if (/needs-webgpu|navigator\.gpu|requestAdapter|WebGPU/i.test(raw)) {
    return "WebGPU is required for the Llama-3.2-1B decoder (embed_tokens + decoder_model_merged). The audio encoder runs on WASM, but the decoder cannot fall back to CPU at a usable speed in this build.";
  }
  if (/memory|OOM|allocation/i.test(raw)) {
    return "The device ran out of GPU/system memory loading ~1.38 GB of weights. Close heavy tabs and retry.";
  }
  return raw;
}

export function formatLoadError(message = "") {
  const raw = String(message || "");
  const text = describeWebGpuGate(raw);
  return /needs-webgpu|navigator\.gpu|requestAdapter|WebGPU/i.test(raw)
    ? `Unsupported on this device — ${text} Clip preview, waveform and spectrogram still run locally.`
    : `Model load error: ${text}`;
}
