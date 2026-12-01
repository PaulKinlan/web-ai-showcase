// Pure, zero-DOM DSP, 128-bin Whisper log-mel spectrogram extractor, Ultravox audio-token
// estimator, WAV I/O, Silero VAD speech-map summarizer, Direct Reasoning preset prompts,
// structured JSON extractor, and OWASP-safe Markdown/JSON exporters for
// /showcases/speech-llm/ (Signature Showcase #54: Speech-to-Text Conversational LLM, speechllm.webai.show).

export const SAMPLE_RATE = 16000;
export const MEL_N_FFT = 400;
export const MEL_HOP = 160;
export const MEL_N_MELS = 128;
export const ULTRAVOX_ENCODER_DS_FACTOR = 320;
export const ULTRAVOX_STACK_FACTOR = 8;

// Verified decimal MB (10^6 bytes) budgets from Hugging Face Hub API (?blobs=true)
export const ULTRAVOX_MODEL_ID = "onnx-community/ultravox-v0_5-llama-3_2-1b-ONNX";
export const ULTRAVOX_COMMIT = "1ccaedd19b01bc50b5257800ea8b90f53a5cbffa";
export const ULTRAVOX_EMBED_Q8_BYTES = 262_668_831;
export const ULTRAVOX_AUDIO_Q4F16_BYTES = 396_107_099;
export const ULTRAVOX_DECODER_Q4F16_BYTES = 712_325_701;
export const ULTRAVOX_AUDIO_Q4_BYTES = 453_983_426;
export const ULTRAVOX_DECODER_Q4_BYTES = 806_472_269;
export const ULTRAVOX_TOKENIZER_BYTES = 11_629_531;

export const ULTRAVOX_SIZE_MB_Q4F16 = Number(
  (
    (ULTRAVOX_EMBED_Q8_BYTES +
      ULTRAVOX_AUDIO_Q4F16_BYTES +
      ULTRAVOX_DECODER_Q4F16_BYTES +
      ULTRAVOX_TOKENIZER_BYTES) /
    1e6
  ).toFixed(1),
); // 1382.7 MB

export const ULTRAVOX_SIZE_MB_Q4 = Number(
  (
    (ULTRAVOX_EMBED_Q8_BYTES +
      ULTRAVOX_AUDIO_Q4_BYTES +
      ULTRAVOX_DECODER_Q4_BYTES +
      ULTRAVOX_TOKENIZER_BYTES) /
    1e6
  ).toFixed(1),
); // 1534.8 MB

// Audited & rejected in Stage 0 due to 2.73 GB payload + 2,065.3 MB single external-data blob timeout
export const VOXTRAL_AUDITED_MODEL_ID = "onnx-community/Voxtral-Mini-3B-2507-ONNX";
export const VOXTRAL_AUDITED_SIZE_MB = 2729.0;

// Optional CPU companion reused from ../../models/silero-vad/worker.js
export const SILERO_VAD_MODEL_ID = "onnx-community/silero-vad";
export const SILERO_VAD_SIZE_MB = 2.2;

export const FULL_PACK_SIZE_MB = Number((ULTRAVOX_SIZE_MB_Q4F16 + SILERO_VAD_SIZE_MB).toFixed(1)); // 1384.9 MB

export const MAX_UPLOAD_BYTES = 24 * 1024 * 1024;
export const MAX_CLIP_DURATION_SEC = 30;
export const MAX_MIC_DURATION_SEC = 20;

// Reuses strictly existing ledgered repo audio fixtures (ZERO new audio binaries committed).
export const LEDGERED_AUDIO_CLIPS = Object.freeze({
  jfk: Object.freeze({
    id: "jfk",
    path: "../../models/whisper-speech-to-text/jfk.wav",
    attribution:
      "John F. Kennedy inaugural address excerpt (20 Jan 1961 · Public domain U.S. government work via models/whisper-speech-to-text/jfk.wav)",
  }),
  libri: Object.freeze({
    id: "libri",
    path: "../../models/whisper-speech-to-text/libri-61-70968-0000-16k-mono.wav",
    attribution:
      "LibriSpeech test-clean 61-70968-0000 (Paul-Gabriel Wiener reading Robin Hood; OpenSLR SLR12 · CC BY 4.0 via models/whisper-speech-to-text/)",
  }),
  wales: Object.freeze({
    id: "wales",
    path: "../../models/korean-xlsr-asr/sample-en.wav",
    attribution:
      "Jimmy Wales spoken English introduction (Wikimedia Commons Jimmy_Wales_voice.ogg · CC0 via models/korean-xlsr-asr/sample-en.wav)",
  }),
});

export const CLIP_PRESETS = Object.freeze([
  Object.freeze({
    id: "jfk-keynote",
    label: "Keynote Address",
    subtitle: "JFK 1961 · 11.0s · Public Domain",
    clipKey: "jfk",
    speedRate: 1.0,
    contextNote:
      "Rhetorical public address ideal for Direct Q&A, vocal emphasis analysis, and structured civic action items.",
  }),
  Object.freeze({
    id: "libri-narration",
    label: "Calm Narration",
    subtitle: "LibriSpeech · 4.9s · CC BY 4.0",
    clipKey: "libri",
    speedRate: 1.0,
    contextNote:
      "Calm studio reading of a confused complaint about a vanished wizard — crisp test for Acoustic vs. Intent contrast.",
  }),
  Object.freeze({
    id: "wales-intro",
    label: "Founder Intro",
    subtitle: "Jimmy Wales · 9.5s · CC0",
    clipKey: "wales",
    speedRate: 1.0,
    contextNote:
      "Natural conversational speaker introduction with organic pauses and steady pacing.",
  }),
  Object.freeze({
    id: "libri-urgent",
    label: "Urgent 1.28× Drill",
    subtitle: "Client-Side Tempo · 3.8s",
    clipKey: "libri",
    speedRate: 1.28,
    contextNote:
      "Client-side 1.28× resampled tempo transform of LibriSpeech to test how faster delivery shifts acoustic perception.",
  }),
]);

export const SYSTEM_PROMPT_DIRECT =
  "You are a concise, accurate voice-native speech-language assistant listening directly to raw audio embeddings. Ground every answer strictly in what is actually spoken and how the voice sounds in the clip.";

export const REASONING_PRESETS = Object.freeze([
  Object.freeze({
    id: "direct-qa",
    label: "Direct Q&A from Audio",
    shortLabel: "Direct Q&A",
    badge: "No ASR step",
    prompt:
      "Listen directly to this audio and answer: What is the speaker saying or asking, and what is the core message? Reply in 2 concise sentences.",
    expectsJson: false,
  }),
  Object.freeze({
    id: "prosody-emotion",
    label: "Prosody / Emotion Read",
    shortLabel: "Prosody & Emotion",
    badge: "Acoustic read",
    prompt:
      "Listen closely to how the speaker delivers this audio. Describe the vocal tone, cadence, emphasis, and emotional energy in 2 concise sentences grounded in what is spoken.",
    expectsJson: false,
  }),
  Object.freeze({
    id: "action-json",
    label: "Action Items JSON",
    shortLabel: "Action JSON",
    badge: "Structured",
    prompt:
      'Based strictly on what the speaker says in this audio, reply ONLY with a valid JSON object (no markdown fences) containing keys "speaker_intent", "tone", "key_points" (array of 2 short strings), and "action_items" (array of 2 short strings).',
    expectsJson: true,
  }),
  Object.freeze({
    id: "acoustic-vs-intent",
    label: "Cross-Check Acoustic vs Intent",
    shortLabel: "Acoustic vs Intent",
    badge: "Subtext check",
    prompt:
      "Compare the literal situation or message spoken in this audio against how the speaker's voice actually sounds (calm, formal, urgent, or emotional). Reply in 2 concise sentences.",
    expectsJson: false,
  }),
]);

export function clamp(val, min, max) {
  return val < min ? min : val > max ? max : val;
}

export function getClipPreset(id) {
  return CLIP_PRESETS.find((p) => p.id === id) || CLIP_PRESETS[0];
}

export function getReasoningPreset(id) {
  return REASONING_PRESETS.find((p) => p.id === id) || REASONING_PRESETS[0];
}

export function formatTimeSec(sec) {
  const safe = Math.max(0, Number.isFinite(sec) ? sec : 0);
  const mins = Math.floor(safe / 60);
  const rem = safe - mins * 60;
  const whole = Math.floor(rem);
  const tenths = Math.floor((rem - whole) * 10);
  return `${mins}:${String(whole).padStart(2, "0")}.${tenths}`;
}

export function rmsDb(pcm) {
  if (!pcm || pcm.length === 0) return -96;
  let sum = 0;
  for (let i = 0; i < pcm.length; i++) {
    const v = pcm[i];
    sum += v * v;
  }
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
  const step = Math.max(1, Math.floor(pcm.length / 256));
  for (let i = 0; i < pcm.length; i += step) {
    const q = Math.round(clamp(pcm[i], -1, 1) * 32767) & 0xffff;
    h ^= q;
    h = Math.imul(h, 16777619) >>> 0;
  }
  return `pcm-${pcm.length}-${h.toString(16).padStart(8, "0")}`;
}

// Mirrors UltravoxProcessor._call() exact audio token projection math
export function estimateUltravoxAudioTokens(sampleCount) {
  const audioLen = Math.max(0, Math.floor(Number(sampleCount) || 0));
  if (audioLen === 0) {
    return {
      melFrames: 0,
      encoderFrames: 0,
      audioTokens: 0,
      durationSec: 0,
      tokensPerSec: 0,
    };
  }
  const melFrames = Math.max(1, Math.floor(audioLen / MEL_HOP));
  const encoderFrames = Math.round(audioLen / ULTRAVOX_ENCODER_DS_FACTOR + 1e-4);
  const audioTokens = 1 + Math.ceil(encoderFrames / ULTRAVOX_STACK_FACTOR);
  const durationSec = Number((audioLen / SAMPLE_RATE).toFixed(2));
  return {
    melFrames,
    encoderFrames,
    audioTokens,
    durationSec,
    tokensPerSec: durationSec > 0 ? Number((audioTokens / durationSec).toFixed(2)) : 0,
  };
}

// ── Pure-JS WAV Parser, Resampler & 16-bit PCM Encoder ───────────────────────

export function resampleTo16k(pcm, sourceRate) {
  if (!pcm || pcm.length === 0) return new Float32Array(0);
  if (!sourceRate || sourceRate === SAMPLE_RATE) return new Float32Array(pcm);
  const ratio = sourceRate / SAMPLE_RATE;
  const outLen = Math.max(1, Math.round(pcm.length / ratio));
  const out = new Float32Array(outLen);
  for (let i = 0; i < outLen; i++) {
    const pos = i * ratio;
    const i0 = Math.floor(pos);
    const i1 = Math.min(pcm.length - 1, i0 + 1);
    const frac = pos - i0;
    out[i] = pcm[i0] * (1 - frac) + pcm[i1] * frac;
  }
  return out;
}

export function speedResample(pcm, rate = 1.0) {
  if (!pcm || pcm.length === 0) return new Float32Array(0);
  const safeRate = clamp(Number(rate) || 1.0, 0.5, 2.0);
  if (Math.abs(safeRate - 1.0) < 1e-4) return new Float32Array(pcm);
  const outLen = Math.max(1, Math.round(pcm.length / safeRate));
  const out = new Float32Array(outLen);
  for (let i = 0; i < outLen; i++) {
    const pos = i * safeRate;
    const i0 = Math.floor(pos);
    const i1 = Math.min(pcm.length - 1, i0 + 1);
    const frac = pos - i0;
    out[i] = pcm[i0] * (1 - frac) + pcm[i1] * frac;
  }
  return out;
}

export function trimOrCapAudio(pcm, maxSec = MAX_CLIP_DURATION_SEC) {
  const maxSamples = Math.round(maxSec * SAMPLE_RATE);
  if (!pcm || pcm.length <= maxSamples) return pcm || new Float32Array(0);
  return pcm.slice(0, maxSamples);
}

export function parseWavToMono16k(arrayBuffer) {
  const view = new DataView(arrayBuffer);
  if (view.byteLength < 44) {
    throw new Error("WAV file is too short to contain a valid RIFF header.");
  }
  const riff = String.fromCharCode(
    view.getUint8(0),
    view.getUint8(1),
    view.getUint8(2),
    view.getUint8(3),
  );
  const wave = String.fromCharCode(
    view.getUint8(8),
    view.getUint8(9),
    view.getUint8(10),
    view.getUint8(11),
  );
  if (riff !== "RIFF" || wave !== "WAVE") {
    throw new Error("Audio buffer does not start with RIFF/WAVE headers.");
  }

  let off = 12;
  let audioFormat = 1;
  let numChannels = 1;
  let sampleRate = SAMPLE_RATE;
  let bitsPerSample = 16;
  let dataOffset = -1;
  let dataLength = 0;

  while (off + 8 <= view.byteLength) {
    const id = String.fromCharCode(
      view.getUint8(off),
      view.getUint8(off + 1),
      view.getUint8(off + 2),
      view.getUint8(off + 3),
    );
    const size = view.getUint32(off + 4, true);
    if (id === "fmt " && off + 24 <= view.byteLength) {
      audioFormat = view.getUint16(off + 8, true);
      numChannels = Math.max(1, view.getUint16(off + 10, true));
      sampleRate = view.getUint32(off + 12, true);
      bitsPerSample = view.getUint16(off + 22, true);
    } else if (id === "data") {
      dataOffset = off + 8;
      dataLength = Math.min(size, view.byteLength - dataOffset);
      break;
    }
    off += 8 + size + (size % 2);
  }

  if (dataOffset < 0 || dataLength <= 0) {
    throw new Error("WAV file is missing a PCM data chunk.");
  }
  const bytesPerSample = Math.max(1, bitsPerSample >> 3);
  const frameStride = bytesPerSample * numChannels;
  const frameCount = Math.floor(dataLength / frameStride);
  const mono = new Float32Array(frameCount);

  for (let i = 0; i < frameCount; i++) {
    let acc = 0;
    const base = dataOffset + i * frameStride;
    for (let ch = 0; ch < numChannels; ch++) {
      const p = base + ch * bytesPerSample;
      if (audioFormat === 3 && bitsPerSample === 32) {
        acc += view.getFloat32(p, true);
      } else if (bitsPerSample === 16) {
        acc += view.getInt16(p, true) / 32768;
      } else if (bitsPerSample === 8) {
        acc += (view.getUint8(p) - 128) / 128;
      } else if (bitsPerSample === 24) {
        const b0 = view.getUint8(p);
        const b1 = view.getUint8(p + 1);
        const b2 = view.getUint8(p + 2);
        let s = b0 | (b1 << 8) | (b2 << 16);
        if (s & 0x800000) s |= ~0xffffff;
        acc += s / 8388608;
      } else if (bitsPerSample === 32) {
        acc += view.getInt32(p, true) / 2147483648;
      }
    }
    mono[i] = clamp(acc / numChannels, -1, 1);
  }

  const pcm = resampleTo16k(mono, sampleRate);
  return {
    pcm,
    sampleRate: SAMPLE_RATE,
    sourceSampleRate: sampleRate,
    durationSec: Number((pcm.length / SAMPLE_RATE).toFixed(2)),
  };
}

export function encodeWav16BitMono(pcm, sampleRate = SAMPLE_RATE) {
  const len = pcm ? pcm.length : 0;
  const buf = new ArrayBuffer(44 + len * 2);
  const view = new DataView(buf);
  const writeStr = (o, s) => {
    for (let i = 0; i < s.length; i++) view.setUint8(o + i, s.charCodeAt(i));
  };
  writeStr(0, "RIFF");
  view.setUint32(4, 36 + len * 2, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, "data");
  view.setUint32(40, len * 2, true);
  for (let i = 0; i < len; i++) {
    const s = clamp(pcm[i], -1, 1);
    view.setInt16(44 + i * 2, s < 0 ? Math.round(s * 32768) : Math.round(s * 32767), true);
  }
  return new Uint8Array(buf);
}

// ── Waveform Envelope & Exact 400-pt 16×25 Cooley-Tukey 128-Mel Spectrogram ──

export function computeWaveformEnvelope(pcm, buckets = 160) {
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
      const v = pcm[i];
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

// Precomputed twiddle tables for exact 400-point (16 x 25) Cooley-Tukey real FFT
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
  const a = (-2 * Math.PI * k) / FFT_N;
  TW_COS[k] = Math.cos(a);
  TW_SIN[k] = Math.sin(a);
}

const BIT_REV_16 = [0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15];
const FFT_RE = new Float64Array(FFT_N);
const FFT_IM = new Float64Array(FFT_N);
const BUF16_RE = new Float64Array(FFT_M1);
const BUF16_IM = new Float64Array(FFT_M1);
const HANN_400 = new Float64Array(FFT_N);
for (let i = 0; i < FFT_N; i++) {
  HANN_400[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / FFT_N);
}

export function rfft400Power(frame400, outPower201) {
  // Stage 1: 16 rows of 25-pt real-input DFTs with twiddle factors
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
      const twIdx = (n1 * k2) % FFT_N;
      const c = TW_COS[twIdx];
      const s = TW_SIN[twIdx];
      const idx = k2 * FFT_M1 + n1;
      FFT_RE[idx] = re * c - im * s;
      FFT_IM[idx] = re * s + im * c;
    }
  }
  // Stage 2: 25 columns of 16-pt radix-2 FFT
  for (let k2 = 0; k2 < FFT_M2; k2++) {
    const row = k2 * FFT_M1;
    for (let i = 0; i < FFT_M1; i++) {
      const r = BIT_REV_16[i];
      BUF16_RE[i] = FFT_RE[row + r];
      BUF16_IM[i] = FFT_IM[row + r];
    }
    for (let size = 2; size <= FFT_M1; size <<= 1) {
      const half = size >> 1;
      const step = FFT_N / size;
      for (let start = 0; start < FFT_M1; start += size) {
        for (let j = 0; j < half; j++) {
          const tw = (j * step) % FFT_N;
          const wr = TW_COS[tw];
          const wi = TW_SIN[tw];
          const i0 = start + j;
          const i1 = i0 + half;
          const tr = BUF16_RE[i1] * wr - BUF16_IM[i1] * wi;
          const ti = BUF16_RE[i1] * wi + BUF16_IM[i1] * wr;
          BUF16_RE[i1] = BUF16_RE[i0] - tr;
          BUF16_IM[i1] = BUF16_IM[i0] - ti;
          BUF16_RE[i0] += tr;
          BUF16_IM[i0] += ti;
        }
      }
    }
    for (let k1 = 0; k1 < FFT_M1; k1++) {
      const k = k1 * FFT_M2 + k2;
      if (k <= 200) {
        outPower201[k] = BUF16_RE[k1] * BUF16_RE[k1] + BUF16_IM[k1] * BUF16_IM[k1];
      }
    }
  }
  return outPower201;
}

// Build Slaney 128-bin Mel filterbank matching WhisperFeatureExtractor (feature_size: 128, n_fft: 400, sr: 16000)
let cachedMel128 = null;
function hzToSlaneyMel(hz) {
  const fSp = 200.0 / 3.0;
  const minLogHz = 1000.0;
  const minLogMel = minLogHz / fSp;
  const logstep = Math.log(6.4) / 27.0;
  return hz >= minLogHz ? minLogMel + Math.log(hz / minLogHz) / logstep : hz / fSp;
}
function slaneyMelToHz(mel) {
  const fSp = 200.0 / 3.0;
  const minLogHz = 1000.0;
  const minLogMel = minLogHz / fSp;
  const logstep = Math.log(6.4) / 27.0;
  return mel >= minLogMel ? minLogHz * Math.exp(logstep * (mel - minLogMel)) : mel * fSp;
}

function getMelFilterbank128() {
  if (cachedMel128) return cachedMel128;
  const nFreqs = 201;
  const melMin = hzToSlaneyMel(0);
  const melMax = hzToSlaneyMel(SAMPLE_RATE / 2);
  const melPts = new Float64Array(MEL_N_MELS + 2);
  for (let i = 0; i < MEL_N_MELS + 2; i++) {
    melPts[i] = slaneyMelToHz(melMin + ((melMax - melMin) * i) / (MEL_N_MELS + 1));
  }
  const fftFreqs = new Float64Array(nFreqs);
  for (let k = 0; k < nFreqs; k++) fftFreqs[k] = ((SAMPLE_RATE / 2) * k) / (nFreqs - 1);

  const filters = new Array(MEL_N_MELS);
  for (let m = 0; m < MEL_N_MELS; m++) {
    const fLo = melPts[m];
    const fMid = melPts[m + 1];
    const fHi = melPts[m + 2];
    const enorm = 2.0 / Math.max(1e-9, fHi - fLo);
    const sparse = [];
    for (let k = 0; k < nFreqs; k++) {
      const f = fftFreqs[k];
      let w = 0;
      if (f >= fLo && f <= fMid) w = (f - fLo) / Math.max(1e-9, fMid - fLo);
      else if (f > fMid && f <= fHi) w = (fHi - f) / Math.max(1e-9, fHi - fMid);
      if (w > 0) sparse.push([k, w * enorm]);
    }
    filters[m] = sparse;
  }
  cachedMel128 = filters;
  return filters;
}

// Compute 128-bin Whisper-aligned log-mel spectrogram for visualization & acoustic inspection
export function computeWhisperSpectrogram128(pcm, { maxDisplayFrames = 220 } = {}) {
  if (!pcm || pcm.length === 0) {
    return { bins: MEL_N_MELS, frames: 0, totalMelFrames: 0, data: new Float32Array(0), min: 0, max: 0 };
  }
  const totalMelFrames = Math.max(1, Math.floor(pcm.length / MEL_HOP));
  const displayFrames = Math.min(totalMelFrames, Math.max(24, maxDisplayFrames));
  const stepFrames = totalMelFrames / displayFrames;
  const filters = getMelFilterbank128();
  const data = new Float32Array(MEL_N_MELS * displayFrames);
  const winBuf = new Float64Array(FFT_N);
  const power = new Float64Array(201);
  let maxLog = -Infinity;

  for (let col = 0; col < displayFrames; col++) {
    const center = Math.floor(col * stepFrames * MEL_HOP);
    for (let n = 0; n < FFT_N; n++) {
      const idx = center + n - 200;
      const clampedIdx = idx < 0 ? Math.min(pcm.length - 1, -idx) : idx >= pcm.length ? Math.max(0, 2 * pcm.length - 2 - idx) : idx;
      winBuf[n] = (pcm[clampedIdx] || 0) * HANN_400[n];
    }
    rfft400Power(winBuf, power);
    for (let m = 0; m < MEL_N_MELS; m++) {
      let sum = 0;
      const sparse = filters[m];
      for (let j = 0; j < sparse.length; j++) {
        sum += power[sparse[j][0]] * sparse[j][1];
      }
      const lg = Math.log10(Math.max(sum, 1e-10));
      data[m * displayFrames + col] = lg;
      if (lg > maxLog) maxLog = lg;
    }
  }

  // Whisper dynamic-range clamp [max - 8, max] normalized to [0, 1] for crisp visual contrast
  const floor = maxLog - 8.0;
  let minNorm = Infinity;
  let maxNorm = -Infinity;
  for (let i = 0; i < data.length; i++) {
    const v = clamp((Math.max(data[i], floor) - floor) / 8.0, 0, 1);
    data[i] = v;
    if (v < minNorm) minNorm = v;
    if (v > maxNorm) maxNorm = v;
  }
  return {
    bins: MEL_N_MELS,
    frames: displayFrames,
    totalMelFrames,
    data,
    min: Number(minNorm.toFixed(4)),
    max: Number(maxNorm.toFixed(4)),
  };
}

// ── Silero VAD Speech Segment & Pause Summary ────────────────────────────────

export function summarizeVadSegments(segments, durationSec, minPauseSec = 0.35) {
  const safeDur = Math.max(0.01, Number(durationSec) || 0.01);
  const clean = (Array.isArray(segments) ? segments : [])
    .map((s) => ({
      start: clamp(Number(s?.start) || 0, 0, safeDur),
      end: clamp(Number(s?.end) || 0, 0, safeDur),
    }))
    .filter((s) => s.end > s.start + 0.02)
    .sort((a, b) => a.start - b.start);

  let voicedSec = 0;
  for (const s of clean) voicedSec += s.end - s.start;
  const pauses = [];
  for (let i = 1; i < clean.length; i++) {
    const gap = clean[i].start - clean[i - 1].end;
    if (gap >= minPauseSec) {
      pauses.push({
        start: Number(clean[i - 1].end.toFixed(2)),
        end: Number(clean[i].start.toFixed(2)),
        durationSec: Number(gap.toFixed(2)),
      });
    }
  }
  return {
    segments: clean,
    segmentCount: clean.length,
    voicedSec: Number(voicedSec.toFixed(2)),
    speechRatio: Number(clamp(voicedSec / safeDur, 0, 1).toFixed(3)),
    pauses,
    pauseCount: pauses.length,
    longestPauseSec: pauses.reduce((m, p) => Math.max(m, p.durationSec), 0),
  };
}

// ── Structured JSON Extraction for Action Items JSON Preset ──────────────────

export function extractStructuredJson(rawText) {
  const text = String(rawText || "").trim();
  if (!text) return { ok: false, data: null, error: "Empty output" };
  const stripped = text.replace(/^```(?:json)?\s*/i, "").replace(/\s*```$/i, "").trim();
  const candidates = [stripped];
  const firstBrace = stripped.indexOf("{");
  const lastBrace = stripped.lastIndexOf("}");
  if (firstBrace >= 0 && lastBrace > firstBrace) {
    candidates.push(stripped.slice(firstBrace, lastBrace + 1));
  }
  for (const cand of candidates) {
    try {
      const parsed = JSON.parse(cand);
      if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
        return { ok: true, data: parsed, error: null };
      }
    } catch {
      // Try next candidate
    }
  }
  return { ok: false, data: null, error: "Response did not parse as a strict JSON object." };
}

// ── OWASP-Safe Export Sanitization, Markdown & JSON Session Builders ─────────

export function sanitizeExportText(value) {
  const cleaned = String(value ?? "")
    .replace(/\u0000/g, "")
    .replace(/\r\n?/g, "\n")
    .trim();
  if (!cleaned) return "";
  if (/^[=+\-@\t\r]/.test(cleaned)) {
    return `'${cleaned}`;
  }
  return cleaned;
}

export function buildSessionMarkdown({
  clipLabel = "Audio Clip",
  attribution = "",
  durationSec = 0,
  audioTokens = 0,
  melFrames = 0,
  deviceLabel = "WebGPU + WASM audio encoder",
  vadSummary = null,
  turns = [],
} = {}) {
  const lines = [
    "# Speech-to-Text Conversational LLM Session",
    "",
    `- **Audio Clip:** ${sanitizeExportText(clipLabel)}`,
    `- **Duration:** ${Number(durationSec || 0).toFixed(2)} s @ 16 kHz mono`,
    `- **Direct Audio Fusion:** ${melFrames} mel frames (128-bin) → ${audioTokens} \`<|audio|>\` embeddings (no separate ASR step)`,
    `- **Primary Model:** \`${ULTRAVOX_MODEL_ID}\` (MIT · Transformers.js 4.3.2 · ${sanitizeExportText(deviceLabel)})`,
  ];
  if (attribution) {
    lines.push(`- **Attribution:** ${sanitizeExportText(attribution)}`);
  }
  if (vadSummary && vadSummary.segmentCount > 0) {
    lines.push(
      `- **Optional CPU Silero VAD:** ${vadSummary.segmentCount} speech turns · ${Math.round(
        vadSummary.speechRatio * 100,
      )}% voiced · ${vadSummary.pauseCount} pauses`,
    );
  }
  lines.push("", "## Voice-Native Reasoning Turns", "");
  if (!turns.length) {
    lines.push("_No live reasoning turns recorded yet._");
  } else {
    turns.forEach((turn, idx) => {
      lines.push(`### Turn ${idx + 1} · ${sanitizeExportText(turn.presetLabel || "Custom Prompt")}`);
      lines.push("");
      lines.push(`**Prompt:** ${sanitizeExportText(turn.prompt)}`);
      lines.push("");
      lines.push(
        `**Telemetry:** TTFT ${turn.ttftMs ?? "—"} ms · Total ${turn.genMs ?? "—"} ms · Decode ${
          turn.decodeTokPerSec ?? "—"
        } tok/s · ${turn.newTokens ?? 0} tokens · ${turn.audioCacheHit ? "Audio features cached" : `Audio encode ${turn.audioEncoderMs ?? "—"} ms`} · ${
          turn.nanCount ?? 0
        } NaN`,
      );
      lines.push("");
      lines.push(sanitizeExportText(turn.answer));
      lines.push("");
    });
  }
  return lines.join("\n");
}

export function buildSessionJson({
  clipId = "",
  clipLabel = "Audio Clip",
  attribution = "",
  durationSec = 0,
  sampleCount = 0,
  audioTokens = 0,
  melFrames = 0,
  deviceLabel = "WebGPU + WASM audio encoder",
  dtype = "q8/q4f16/q4f16",
  vadSummary = null,
  turns = [],
} = {}) {
  const payload = {
    schema: "webai.speech-llm-session.v1",
    generatedAt: new Date().toISOString(),
    models: {
      primarySpeechLlm: {
        hfRepo: ULTRAVOX_MODEL_ID,
        revision: ULTRAVOX_COMMIT,
        license: "MIT",
        runtime: "Transformers.js 4.3.2 (local worker override)",
        executionProviders: {
          audio_encoder: "wasm",
          embed_tokens: "webgpu",
          decoder_model_merged: "webgpu",
        },
        dtype: sanitizeExportText(dtype),
        sizeMB: ULTRAVOX_SIZE_MB_Q4F16,
      },
      optionalCpuVad: {
        hfRepo: SILERO_VAD_MODEL_ID,
        license: "MIT",
        runtime: "onnxruntime-web 1.20.1 (reused ../../models/silero-vad/worker.js)",
        sizeMB: SILERO_VAD_SIZE_MB,
      },
    },
    clip: {
      id: sanitizeExportText(clipId),
      label: sanitizeExportText(clipLabel),
      attribution: sanitizeExportText(attribution),
      durationSec: Number(Number(durationSec || 0).toFixed(2)),
      sampleCount: Math.max(0, Math.floor(Number(sampleCount) || 0)),
      melFrames,
      audioTokens,
      device: sanitizeExportText(deviceLabel),
    },
    vad: vadSummary || null,
    turns: (Array.isArray(turns) ? turns : []).map((t, idx) => ({
      turn: idx + 1,
      presetId: sanitizeExportText(t.presetId || "custom"),
      presetLabel: sanitizeExportText(t.presetLabel || "Custom Prompt"),
      prompt: sanitizeExportText(t.prompt),
      answer: sanitizeExportText(t.answer),
      parsedJson: t.parsedJson || null,
      ttftMs: t.ttftMs ?? null,
      genMs: t.genMs ?? null,
      audioEncoderMs: t.audioEncoderMs ?? null,
      audioCacheHit: Boolean(t.audioCacheHit),
      newTokens: t.newTokens ?? 0,
      decodeTokPerSec: t.decodeTokPerSec ?? 0,
      e2eTokPerSec: t.e2eTokPerSec ?? 0,
      nanCount: t.nanCount ?? 0,
    })),
  };
  return JSON.stringify(payload, null, 2)
    .replace(/</g, "\\u003c")
    .replace(/>/g, "\\u003e")
    .replace(/&/g, "\\u0026");
}
