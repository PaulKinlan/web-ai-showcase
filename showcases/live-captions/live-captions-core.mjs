// Pure ESM audio DSP, Nemotron-3-Diarization 128-bin Slaney log-mel feature extraction,
// multi-speaker turn/overlap decoding, talk-time analytics, Horizon-Labs 88-language
// punctuation + truecasing post-processing, diff token alignment, and .SRT/.VTT/.MD/.JSON
// exporters for /showcases/live-captions/ (Signature Showcase #50: Live Diarizer & 88-Language
// Punctuator, standalone PWA: captions.webai.show).
//
// Zero DOM access so Node 22 unit tests can exercise every DSP, NLP, and export function directly.

export const SAMPLE_RATE = 16000;
export const NEMOTRON_N_FFT = 512;
export const NEMOTRON_WIN_LENGTH = 400;
export const NEMOTRON_HOP_LENGTH = 160; // 10 ms @ 16 kHz
export const NEMOTRON_NUM_MELS = 128;
export const NEMOTRON_PREEMPHASIS = 0.97;
export const NEMOTRON_SUBSAMPLING = 8; // 80 ms encoder frames
export const NEMOTRON_NUM_SPEAKERS = 8;
export const NEMOTRON_LOG_GUARD = Math.pow(2, -24);
export const MAX_UPLOAD_BYTES = 32 * 1024 * 1024;
export const MAX_AUDIO_DURATION_SEC = 27; // Single offline Nemotron chunk <= 340*8*10ms = 27.2s

// Verified decimal MB (10^6 bytes) budgets from Hugging Face Hub API (?blobs=true)
export const NEMOTRON_ONNX_SIZE_MB = 0.36; // 359,731 B
export const NEMOTRON_DATA_SIZE_MB = 82.77; // 82,768,000 B
export const NEMOTRON_SIZE_MB = Number((NEMOTRON_ONNX_SIZE_MB + NEMOTRON_DATA_SIZE_MB).toFixed(2)); // 83.13
export const PUNCTUATOR_ONNX_SIZE_MB = 268.43; // 268,432,863 B
export const PUNCTUATOR_TOK_SIZE_MB = 34.42; // tokenizer.json 34.36 MB + configs 0.05 MB
export const PUNCTUATOR_SIZE_MB = Number((PUNCTUATOR_ONNX_SIZE_MB + PUNCTUATOR_TOK_SIZE_MB).toFixed(2)); // 302.85
export const MOONSHINE_SIZE_MB = 28.2; // Reused built models/moonshine-tiny (q8 ONNX)
export const TOTAL_PACK_SIZE_MB = Number(
  (NEMOTRON_SIZE_MB + PUNCTUATOR_SIZE_MB + MOONSHINE_SIZE_MB).toFixed(2),
); // 414.18

// Existing ledgered repo audio assets ONLY (zero new audio files added to the repository)
export const LEDGERED_AUDIO_CLIPS = Object.freeze({
  jfk: Object.freeze({
    id: "jfk",
    label: "Speaker 1 · Historic Speech (11.0s)",
    path: "../../models/wav2vec2-asr/jfk.wav",
    attribution: "Ledgered repo fixture models/wav2vec2-asr/jfk.wav (16 kHz mono)",
  }),
  ted: Object.freeze({
    id: "ted",
    label: "Speaker 2 · Lecture Speaker (12.0s)",
    path: "../../models/wav2vec2-asr/ted.wav",
    attribution: "Ledgered repo fixture models/wav2vec2-asr/ted.wav (16 kHz mono)",
  }),
  libri: Object.freeze({
    id: "libri",
    label: "Speaker 3 · LibriSpeech Reader (4.9s)",
    path: "../../models/whisper-speech-to-text/libri-61-70968-0000-16k-mono.wav",
    attribution: "LibriSpeech dev-clean 61-70968-0000 (CC BY 4.0) via models/whisper-speech-to-text/",
  }),
});

export const STUDIO_CARTRIDGES = Object.freeze([
  Object.freeze({
    id: "executive-briefing",
    label: "3-Speaker Summit",
    subtitle: "3 voices · overlap · 12.0s",
    description:
      "Three distinct ledgered voices hand off turns with a 0.45s live crosstalk handoff (Speaker 1 -> Overlap -> Speaker 2 -> Speaker 3), testing arrival-order diarization, ASR, and punctuation diff.",
    durationSec: 12.0,
    defaultNames: Object.freeze(["Speaker 1", "Speaker 2", "Speaker 3"]),
  }),
  Object.freeze({
    id: "crosstalk-interview",
    label: "Interrupt & Return",
    subtitle: "2 voices · re-entry · 10.0s",
    description:
      "Speaker 1 opens, Speaker 2 interrupts with a 0.6s overlap, and Speaker 1 returns at 7.2s — verifying Nemotron-3-Diarization preserves arrival-order identity across non-contiguous turns.",
    durationSec: 10.0,
    defaultNames: Object.freeze(["Host", "Guest"]),
  }),
  Object.freeze({
    id: "dual-debate",
    label: "Broadcast Handoff",
    subtitle: "2 voices · long turns · 11.5s",
    description:
      "Extended multi-clause monologue handoff between Lecture Speaker and Historic Speech with a 0.55s overlapping transition to exercise multi-sentence punctuation and truecasing.",
    durationSec: 11.5,
    defaultNames: Object.freeze(["Panelist A", "Panelist B"]),
  }),
  Object.freeze({
    id: "polyglot-sandbox",
    label: "88-Lang Text Lab",
    subtitle: "Direct ModernBERT punctuator",
    description:
      "Jump straight to the 88-language ModernBERT punctuation and truecasing sandbox with English, German, Spanish, Chinese, Hindi, Arabic, and Russian unpunctuated ASR streams.",
    durationSec: 10.0,
    defaultNames: Object.freeze(["Host", "Guest"]),
    focusTab: "sandbox",
  }),
]);

export const MULTILINGUAL_SAMPLES = Object.freeze([
  Object.freeze({
    id: "en-meeting",
    lang: "English",
    code: "en",
    text: "hello world how are you today i went to london and met maria from the united nations about the budget for paris and new york does anyone want to add something",
  }),
  Object.freeze({
    id: "de-schedule",
    lang: "Deutsch",
    code: "de",
    text: "ich habe heute leider keine zeit aber morgen nachmittag können wir uns gerne in münchen treffen passt dir drei uhr",
  }),
  Object.freeze({
    id: "es-panel",
    lang: "Español",
    code: "es",
    text: "hola a todos gracias por venir hoy vamos a hablar del nuevo proyecto con la universidad de barcelona qué opinan ustedes",
  }),
  Object.freeze({
    id: "zh-plan",
    lang: "中文",
    code: "zh",
    text: "大家好今天我们来讨论一下明年的计划首先是预算问题其次是招聘你们有什么意见吗",
  }),
  Object.freeze({
    id: "hi-project",
    lang: "हिन्दी",
    code: "hi",
    text: "नमस्ते आज हम नए प्रोजेक्ट के बारे में बात करेंगे क्या आप सब तैयार हैं",
  }),
  Object.freeze({
    id: "ru-chat",
    lang: "Русский",
    code: "ru",
    text: "привет как дела я сегодня весь день работал в москве а вечером пойду в кино с анной хочешь со мной",
  }),
  Object.freeze({
    id: "ar-greeting",
    lang: "العربية",
    code: "ar",
    text: "مرحبا كيف حالك اليوم أنا بخير شكرا وأنت",
  }),
]);

export const PUNCT_MARKS = Object.freeze(["0", ".", ",", "?", "-", ":"]);
export const TRUECASE_CLASSES = Object.freeze(["lower", "Cap", "UPPER"]);

export const CJK_RE = /[\u3040-\u30ff\u4e00-\u9fff\uf900-\ufaff]/;
const FULLWIDTH_MARKS = Object.freeze({
  ".": "。",
  ",": "，",
  "?": "？",
  ":": "：",
  "-": "——",
});
const SCRIPT_MARKS = Object.freeze([
  [/[\u0900-\u09ff]/, Object.freeze({ ".": "।" })], // Devanagari / Bengali
  [/[\u0600-\u06ff\u0750-\u077f]/, Object.freeze({ ",": "،", "?": "؟" })], // Arabic
  [/[\u0370-\u03ff\u1f00-\u1fff]/, Object.freeze({ "?": ";" })], // Greek
  [/[\u1200-\u137f]/, Object.freeze({ ".": "።", ",": "፣" })], // Ethiopic
]);
const STRIP_MARKS_RE = /[.,;:!?。，、；：！？؟،¿¡…।॥۔።፣፧]/g;

export function clamp(val, min, max) {
  return val < min ? min : val > max ? max : val;
}

export function getCartridgeById(id) {
  return STUDIO_CARTRIDGES.find((c) => c.id === id) || STUDIO_CARTRIDGES[0];
}

export function formatTimeSec(sec) {
  const s = Math.max(0, Number.isFinite(sec) ? sec : 0);
  const mins = Math.floor(s / 60);
  const rem = (s % 60).toFixed(1).padStart(4, "0");
  return `${mins}:${rem}`;
}

export function countNonFinite(arr) {
  if (!arr || typeof arr.length !== "number") return 0;
  let bad = 0;
  for (let i = 0; i < arr.length; i++) {
    if (!Number.isFinite(arr[i])) bad += 1;
  }
  return bad;
}

// ── WAV Parsing, Resampling & Deterministic Cartridge Synthesis ──────────────

export function resampleTo16k(pcm, sourceSampleRate) {
  const input = pcm instanceof Float32Array ? pcm : new Float32Array(pcm || []);
  const sr = Number(sourceSampleRate) || SAMPLE_RATE;
  if (sr === SAMPLE_RATE || input.length === 0) return input.slice();
  const outLen = Math.max(1, Math.round((input.length * SAMPLE_RATE) / sr));
  const out = new Float32Array(outLen);
  const ratio = input.length / outLen;
  for (let i = 0; i < outLen; i++) {
    const pos = i * ratio;
    const i0 = Math.floor(pos);
    const i1 = Math.min(input.length - 1, i0 + 1);
    const frac = pos - i0;
    out[i] = input[i0] * (1 - frac) + input[i1] * frac;
  }
  return out;
}

export function parseWavBuffer(arrayBuffer) {
  if (!(arrayBuffer instanceof ArrayBuffer) || arrayBuffer.byteLength < 44) {
    throw new Error("Audio buffer is too small to be a valid WAV file.");
  }
  const dv = new DataView(arrayBuffer);
  const riff = String.fromCharCode(dv.getUint8(0), dv.getUint8(1), dv.getUint8(2), dv.getUint8(3));
  const wave = String.fromCharCode(dv.getUint8(8), dv.getUint8(9), dv.getUint8(10), dv.getUint8(11));
  if (riff !== "RIFF" || wave !== "WAVE") {
    throw new Error("Unsupported WAV header (expected RIFF/WAVE).");
  }

  let offset = 12;
  let audioFormat = 1;
  let numChannels = 1;
  let sampleRate = SAMPLE_RATE;
  let bitsPerSample = 16;
  let dataStart = -1;
  let dataLength = 0;

  while (offset + 8 <= arrayBuffer.byteLength) {
    const chunkId = String.fromCharCode(
      dv.getUint8(offset),
      dv.getUint8(offset + 1),
      dv.getUint8(offset + 2),
      dv.getUint8(offset + 3),
    );
    const chunkSize = dv.getUint32(offset + 4, true);
    const bodyStart = offset + 8;
    if (chunkId === "fmt " && bodyStart + 16 <= arrayBuffer.byteLength) {
      audioFormat = dv.getUint16(bodyStart, true);
      numChannels = Math.max(1, dv.getUint16(bodyStart + 2, true));
      sampleRate = dv.getUint32(bodyStart + 4, true) || SAMPLE_RATE;
      bitsPerSample = dv.getUint16(bodyStart + 14, true) || 16;
    } else if (chunkId === "data") {
      dataStart = bodyStart;
      dataLength = Math.min(chunkSize, arrayBuffer.byteLength - bodyStart);
      break;
    }
    offset = bodyStart + chunkSize + (chunkSize & 1);
  }

  if (dataStart < 0 || dataLength <= 0) {
    throw new Error("WAV file contains no PCM data chunk.");
  }
  const bytesPerSample = Math.max(1, bitsPerSample >> 3);
  const frameCount = Math.floor(dataLength / (bytesPerSample * numChannels));
  const mono = new Float32Array(frameCount);

  for (let i = 0; i < frameCount; i++) {
    let sum = 0;
    for (let ch = 0; ch < numChannels; ch++) {
      const pos = dataStart + (i * numChannels + ch) * bytesPerSample;
      if (audioFormat === 3 && bitsPerSample === 32) {
        sum += dv.getFloat32(pos, true);
      } else if (bitsPerSample === 16) {
        sum += dv.getInt16(pos, true) / 32768;
      } else if (bitsPerSample === 24) {
        const b0 = dv.getUint8(pos);
        const b1 = dv.getUint8(pos + 1);
        const b2 = dv.getInt8(pos + 2);
        sum += ((b2 << 16) | (b1 << 8) | b0) / 8388608;
      } else if (bitsPerSample === 8) {
        sum += (dv.getUint8(pos) - 128) / 128;
      }
    }
    mono[i] = clamp(sum / numChannels, -1, 1);
  }

  return {
    sampleRate,
    numChannels,
    bitsPerSample,
    pcm: resampleTo16k(mono, sampleRate),
  };
}

function addClipSlice(dest, destSec, src, srcSec, durSec, gain = 1.0, fadeSec = 0.04) {
  if (!src || src.length === 0) return;
  const d0 = Math.max(0, Math.round(destSec * SAMPLE_RATE));
  const s0 = Math.max(0, Math.round(srcSec * SAMPLE_RATE));
  const count = Math.min(
    Math.round(durSec * SAMPLE_RATE),
    Math.max(0, dest.length - d0),
    Math.max(0, src.length - s0),
  );
  const fade = Math.max(1, Math.min(Math.round(fadeSec * SAMPLE_RATE), count >> 2));
  for (let i = 0; i < count; i++) {
    let env = 1;
    if (i < fade) env = i / fade;
    else if (i >= count - fade) env = (count - 1 - i) / fade;
    dest[d0 + i] += src[s0 + i] * gain * env;
  }
}

function peakNormalize(pcm, targetPeak = 0.92) {
  let peak = 0;
  for (let i = 0; i < pcm.length; i++) {
    const a = Math.abs(pcm[i]);
    if (a > peak) peak = a;
  }
  if (peak <= 1e-6) return pcm;
  const scale = peak > targetPeak ? targetPeak / peak : 1;
  if (scale === 1) return pcm;
  for (let i = 0; i < pcm.length; i++) pcm[i] *= scale;
  return pcm;
}

export function buildCartridgeAudio(cartridgeId, clips) {
  const jfk = clips?.jfk || new Float32Array(0);
  const ted = clips?.ted || new Float32Array(0);
  const libri = clips?.libri || new Float32Array(0);
  const spec = getCartridgeById(cartridgeId);
  const id = spec.id === "polyglot-sandbox" ? "crosstalk-interview" : spec.id;

  if (id === "crosstalk-interview") {
    const pcm = new Float32Array(Math.round(10.0 * SAMPLE_RATE));
    addClipSlice(pcm, 0.0, jfk, 5.2, 3.1, 1.0);
    addClipSlice(pcm, 2.5, libri, 0.1, 4.45, 0.95);
    addClipSlice(pcm, 6.55, jfk, 7.0, 3.45, 1.0);
    return {
      id: spec.id,
      pcm: peakNormalize(pcm),
      durationSec: pcm.length / SAMPLE_RATE,
      expectedSpeakers: 2,
      attribution: `${LEDGERED_AUDIO_CLIPS.jfk.attribution} · ${LEDGERED_AUDIO_CLIPS.libri.attribution}`,
    };
  }

  if (id === "dual-debate") {
    const pcm = new Float32Array(Math.round(11.5 * SAMPLE_RATE));
    addClipSlice(pcm, 0.0, ted, 4.8, 5.65, 1.0);
    addClipSlice(pcm, 5.1, jfk, 5.2, 5.2, 0.95);
    return {
      id: spec.id,
      pcm: peakNormalize(pcm),
      durationSec: pcm.length / SAMPLE_RATE,
      expectedSpeakers: 2,
      attribution: `${LEDGERED_AUDIO_CLIPS.ted.attribution} · ${LEDGERED_AUDIO_CLIPS.jfk.attribution}`,
    };
  }

  // Default: executive-briefing (3 distinct continuous voices with crisp 0.55s crosstalk handoffs)
  const pcm = new Float32Array(Math.round(12.0 * SAMPLE_RATE));
  addClipSlice(pcm, 0.0, jfk, 5.2, 4.7, 1.0);
  addClipSlice(pcm, 4.15, libri, 0.1, 4.5, 0.95);
  addClipSlice(pcm, 8.1, ted, 6.85, 3.9, 0.95);
  return {
    id: spec.id,
    pcm: peakNormalize(pcm),
    durationSec: pcm.length / SAMPLE_RATE,
    expectedSpeakers: 3,
    attribution: `${LEDGERED_AUDIO_CLIPS.jfk.attribution} · ${LEDGERED_AUDIO_CLIPS.libri.attribution} · ${LEDGERED_AUDIO_CLIPS.ted.attribution}`,
  };
}

export function computeWaveformEnvelope(pcm, buckets = 360) {
  const n = Math.max(8, Math.floor(buckets));
  const peaks = new Float32Array(n);
  if (!pcm || pcm.length === 0) return { peaks, buckets: n };
  const stride = pcm.length / n;
  for (let b = 0; b < n; b++) {
    const i0 = Math.floor(b * stride);
    const i1 = Math.min(pcm.length, Math.max(i0 + 1, Math.floor((b + 1) * stride)));
    let maxAbs = 0;
    for (let i = i0; i < i1; i++) {
      const a = Math.abs(pcm[i]);
      if (a > maxAbs) maxAbs = a;
    }
    peaks[b] = maxAbs;
  }
  return { peaks, buckets: n };
}

// ── Exact NemotronAsrStreamingFeatureExtractor (128-bin Slaney Log-Mel) ──────

export function fftRadix2(re, im) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      let t = re[i];
      re[i] = re[j];
      re[j] = t;
      t = im[i];
      im[i] = im[j];
      im[j] = t;
    }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = (-2 * Math.PI) / len;
    const wRe = Math.cos(ang);
    const wIm = Math.sin(ang);
    const half = len >> 1;
    for (let i = 0; i < n; i += len) {
      let cRe = 1;
      let cIm = 0;
      for (let j = 0; j < half; j++) {
        const uRe = re[i + j];
        const uIm = im[i + j];
        const vRe = re[i + j + half] * cRe - im[i + j + half] * cIm;
        const vIm = re[i + j + half] * cIm + im[i + j + half] * cRe;
        re[i + j] = uRe + vRe;
        im[i + j] = uIm + vIm;
        re[i + j + half] = uRe - vRe;
        im[i + j + half] = uIm - vIm;
        const nextRe = cRe * wRe - cIm * wIm;
        cIm = cRe * wIm + cIm * wRe;
        cRe = nextRe;
      }
    }
  }
}

function hzToMelSlaney(f) {
  const fSp = 200.0 / 3.0;
  const minLogHz = 1000.0;
  const minLogMel = minLogHz / fSp;
  const logStep = Math.log(6.4) / 27.0;
  return f >= minLogHz ? minLogMel + Math.log(f / minLogHz) / logStep : f / fSp;
}

function melToHzSlaney(m) {
  const fSp = 200.0 / 3.0;
  const minLogHz = 1000.0;
  const minLogMel = minLogHz / fSp;
  const logStep = Math.log(6.4) / 27.0;
  return m >= minLogMel ? minLogHz * Math.exp(logStep * (m - minLogMel)) : fSp * m;
}

let cachedMelFilters = null;

export function buildSlaneyMelFilters(
  nFft = NEMOTRON_N_FFT,
  nMels = NEMOTRON_NUM_MELS,
  sr = SAMPLE_RATE,
) {
  if (
    cachedMelFilters &&
    nFft === NEMOTRON_N_FFT &&
    nMels === NEMOTRON_NUM_MELS &&
    sr === SAMPLE_RATE
  ) {
    return cachedMelFilters;
  }
  const nFreqs = (nFft >> 1) + 1;
  const melMin = hzToMelSlaney(0);
  const melMax = hzToMelSlaney(sr / 2);
  const pts = new Float64Array(nMels + 2);
  for (let i = 0; i < nMels + 2; i++) {
    pts[i] = melToHzSlaney(melMin + (melMax - melMin) * (i / (nMels + 1)));
  }
  const freqs = new Float64Array(nFreqs);
  for (let k = 0; k < nFreqs; k++) {
    freqs[k] = (sr / 2) * (k / (nFreqs - 1));
  }
  const filters = new Float32Array(nMels * nFreqs);
  for (let m = 0; m < nMels; m++) {
    const fl = pts[m];
    const fc = pts[m + 1];
    const fr = pts[m + 2];
    const enorm = 2.0 / (fr - fl);
    for (let k = 0; k < nFreqs; k++) {
      const f = freqs[k];
      let w = 0;
      if (f >= fl && f <= fc && fc > fl) w = (f - fl) / (fc - fl);
      else if (f > fc && f <= fr && fr > fc) w = (fr - f) / (fr - fc);
      filters[m * nFreqs + k] = w * enorm;
    }
  }
  if (nFft === NEMOTRON_N_FFT && nMels === NEMOTRON_NUM_MELS && sr === SAMPLE_RATE) {
    cachedMelFilters = filters;
  }
  return filters;
}

// Matches Hugging Face NemotronAsrStreamingFeatureExtractor (center=true, preemphasis=0.97,
// symmetric Hann win_length=400 centered in n_fft=512, hop=160, Slaney mel, log(mel+2^-24), NO norm).
export function extractNemotronMel(pcm) {
  const input = pcm instanceof Float32Array ? pcm : new Float32Array(pcm || []);
  const L = input.length;
  const nFft = NEMOTRON_N_FFT;
  const hop = NEMOTRON_HOP_LENGTH;
  const winLen = NEMOTRON_WIN_LENGTH;
  const nMels = NEMOTRON_NUM_MELS;
  const pad = nFft >> 1;

  const nFrames = Math.floor(L / hop);
  if (nFrames <= 0) {
    return { feats: new Float32Array(0), nFrames: 0, nMels };
  }

  const pre = new Float32Array(L);
  pre[0] = input[0];
  for (let i = 1; i < L; i++) {
    pre[i] = input[i] - NEMOTRON_PREEMPHASIS * input[i - 1];
  }

  const padded = new Float32Array(L + 2 * pad);
  padded.set(pre, pad);

  // Symmetric Hann window (periodic=False) centered inside 512 FFT frame
  const win = new Float32Array(nFft);
  const winOffset = (nFft - winLen) >> 1;
  for (let i = 0; i < winLen; i++) {
    win[winOffset + i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (winLen - 1));
  }

  const nFreqs = (nFft >> 1) + 1;
  const melFilters = buildSlaneyMelFilters(nFft, nMels, SAMPLE_RATE);
  const feats = new Float32Array(nFrames * nMels);
  const re = new Float32Array(nFft);
  const im = new Float32Array(nFft);
  const power = new Float32Array(nFreqs);

  for (let t = 0; t < nFrames; t++) {
    const start = t * hop;
    for (let i = 0; i < nFft; i++) {
      re[i] = padded[start + i] * win[i];
      im[i] = 0;
    }
    fftRadix2(re, im);
    for (let k = 0; k < nFreqs; k++) {
      power[k] = re[k] * re[k] + im[k] * im[k];
    }
    const base = t * nMels;
    for (let m = 0; m < nMels; m++) {
      let sum = 0;
      const fBase = m * nFreqs;
      for (let k = 0; k < nFreqs; k++) {
        sum += melFilters[fBase + k] * power[k];
      }
      feats[base + m] = Math.log(sum + NEMOTRON_LOG_GUARD);
    }
  }
  return { feats, nFrames, nMels };
}

// ── Diarization Turn Decoding, Overlap Detection & Talk-Time Analytics ───────

export function decodeDiarizationTurns(
  probs,
  numFrames,
  numSpeakers = NEMOTRON_NUM_SPEAKERS,
  {
    threshold = 0.45,
    minTurnSec = 0.35,
    mergeGapSec = 0.65,
    frameSec = 0.01,
  } = {},
) {
  if (!probs || numFrames <= 0) {
    return {
      turns: [],
      overlaps: [],
      activeSpeakers: [],
      durationSec: 0,
      analytics: {
        totalSpeechSec: 0,
        overlapSec: 0,
        overlapPct: 0,
        speakers: [],
      },
    };
  }

  const durationSec = Number((numFrames * frameSec).toFixed(2));
  const rawTurns = [];

  for (let s = 0; s < numSpeakers; s++) {
    let inSeg = false;
    let segStart = 0;
    let probSum = 0;
    let probPeak = 0;
    let count = 0;

    for (let f = 0; f <= numFrames; f++) {
      const p = f < numFrames ? probs[f * numSpeakers + s] : 0;
      const active = f < numFrames && p >= threshold;
      if (active) {
        if (!inSeg) {
          inSeg = true;
          segStart = f;
          probSum = 0;
          probPeak = 0;
          count = 0;
        }
        probSum += p;
        if (p > probPeak) probPeak = p;
        count += 1;
      } else if (inSeg) {
        inSeg = false;
        rawTurns.push({
          speaker: s,
          startFrame: segStart,
          endFrame: f,
          startSec: Number((segStart * frameSec).toFixed(2)),
          endSec: Number((f * frameSec).toFixed(2)),
          meanProb: count > 0 ? Number((probSum / count).toFixed(3)) : 0,
          peakProb: Number(probPeak.toFixed(3)),
        });
      }
    }
  }

  // Merge tiny same-speaker pauses (< mergeGapSec) and filter micro-blips (< minTurnSec)
  const mergedBySpeaker = [];
  for (let s = 0; s < numSpeakers; s++) {
    const mine = rawTurns.filter((t) => t.speaker === s).sort((a, b) => a.startSec - b.startSec);
    const out = [];
    for (const seg of mine) {
      const prev = out[out.length - 1];
      if (prev && seg.startSec - prev.endSec <= mergeGapSec) {
        const durA = Math.max(frameSec, prev.endSec - prev.startSec);
        const durB = Math.max(frameSec, seg.endSec - seg.startSec);
        prev.endFrame = seg.endFrame;
        prev.endSec = seg.endSec;
        prev.meanProb = Number(
          ((prev.meanProb * durA + seg.meanProb * durB) / (durA + durB)).toFixed(3),
        );
        prev.peakProb = Math.max(prev.peakProb, seg.peakProb);
      } else {
        out.push({ ...seg });
      }
    }
    for (const seg of out) {
      if (seg.endSec - seg.startSec >= minTurnSec) {
        mergedBySpeaker.push(seg);
      }
    }
  }

  mergedBySpeaker.sort((a, b) => a.startSec - b.startSec || a.speaker - b.speaker);

  // Detect overlap frames where >= 2 speakers are simultaneously active
  const overlaps = [];
  let inOv = false;
  let ovStart = 0;
  let ovSpeakers = new Set();
  let overlapFrames = 0;
  let anySpeechFrames = 0;

  for (let f = 0; f <= numFrames; f++) {
    const activeNow = [];
    if (f < numFrames) {
      for (let s = 0; s < numSpeakers; s++) {
        if (probs[f * numSpeakers + s] >= threshold) activeNow.push(s);
      }
    }
    if (activeNow.length >= 1) anySpeechFrames += 1;
    if (activeNow.length >= 2) {
      overlapFrames += 1;
      if (!inOv) {
        inOv = true;
        ovStart = f;
        ovSpeakers = new Set(activeNow);
      } else {
        for (const s of activeNow) ovSpeakers.add(s);
      }
    } else if (inOv) {
      inOv = false;
      const startSec = Number((ovStart * frameSec).toFixed(2));
      const endSec = Number((f * frameSec).toFixed(2));
      if (endSec - startSec >= 0.08) {
        overlaps.push({
          startSec,
          endSec,
          speakers: [...ovSpeakers].sort((a, b) => a - b),
        });
      }
    }
  }

  // Mark turns that intersect an overlap window
  const turns = mergedBySpeaker.map((t, idx) => {
    const overlapping = overlaps.some((ov) => ov.startSec < t.endSec && ov.endSec > t.startSec);
    return {
      id: `turn-${idx + 1}`,
      index: idx,
      speaker: t.speaker,
      startSec: t.startSec,
      endSec: t.endSec,
      durationSec: Number((t.endSec - t.startSec).toFixed(2)),
      meanProb: t.meanProb,
      peakProb: t.peakProb,
      hasOverlap: overlapping,
    };
  });

  // Compact active speaker indices sorted by arrival order
  const activeSpeakers = [...new Set(turns.map((t) => t.speaker))].sort((a, b) => a - b);
  const totalTurnSec = turns.reduce((acc, t) => acc + t.durationSec, 0);
  const totalSpeechSec = Number((anySpeechFrames * frameSec).toFixed(2));
  const overlapSec = Number((overlapFrames * frameSec).toFixed(2));
  const overlapPct = totalSpeechSec > 0 ? Number(((overlapSec / totalSpeechSec) * 100).toFixed(1)) : 0;

  const speakers = activeSpeakers.map((s) => {
    const myTurns = turns.filter((t) => t.speaker === s);
    const talkSec = Number(myTurns.reduce((acc, t) => acc + t.durationSec, 0).toFixed(2));
    const sharePct = totalTurnSec > 0 ? Number(((talkSec / totalTurnSec) * 100).toFixed(1)) : 0;
    const avgPeak =
      myTurns.length > 0
        ? Number((myTurns.reduce((acc, t) => acc + t.peakProb, 0) / myTurns.length).toFixed(3))
        : 0;
    return {
      speaker: s,
      talkSec,
      sharePct,
      turnCount: myTurns.length,
      avgPeakProb: avgPeak,
    };
  });

  return {
    turns,
    overlaps,
    activeSpeakers,
    durationSec,
    analytics: {
      totalSpeechSec,
      overlapSec,
      overlapPct,
      speakers,
    },
  };
}

// ── Horizon-Labs 88-Language Punctuation + Truecasing Post-Processing ────────

export function lowerKeepLen(text) {
  return Array.from(String(text || ""))
    .map((ch) => {
      const lo = ch.toLowerCase();
      return lo.length === ch.length ? lo : ch;
    })
    .join("");
}

export function stripPunctuationMarks(text) {
  const raw = String(text || "");
  return raw
    .replace(STRIP_MARKS_RE, (m, i) => {
      if (
        (m === "." || m === "," || m === ":") &&
        i > 0 &&
        i < raw.length - 1 &&
        /\d/.test(raw[i - 1]) &&
        /\d/.test(raw[i + 1])
      ) {
        return m;
      }
      return "";
    })
    .replace(/\s+/g, " ")
    .trim();
}

export function normalizeAsrToRawStream(text) {
  return lowerKeepLen(stripPunctuationMarks(text));
}

export function markForScript(mark, prevChar) {
  if (!mark || mark === "0") return "";
  if (prevChar && CJK_RE.test(prevChar)) return FULLWIDTH_MARKS[mark] || mark;
  if (prevChar) {
    for (const [rx, table] of SCRIPT_MARKS) {
      if (rx.test(prevChar)) {
        return table[mark] || (mark === "-" ? " -" : mark);
      }
    }
  }
  return mark === "-" ? " -" : mark;
}

export function applyTruecase(word, casing) {
  if (casing === "UPPER") {
    const up = word.toUpperCase();
    return up.length === word.length ? up : word;
  }
  if (casing === "Cap") {
    for (let i = 0; i < word.length; i++) {
      const ch = word[i];
      if (ch.toLowerCase() !== ch.toUpperCase()) {
        const up = ch.toUpperCase();
        return up.length === 1 ? word.slice(0, i) + up + word.slice(i + 1) : word;
      }
    }
  }
  return word;
}

// Exact Horizon-Labs boundary decoding (truecase.py / Space):
// wordProbs: [{ start, end, rawWord, probs: Float32Array(18), margin, top3 }]
// beta in (0, 1]: beta=1 is plain argmax; lower beta resolves comma+Cap conflicts into period/question or lowercase.
export function decodePunctuationFromProbs(normalizedText, wordEntries, id2label, { beta = 1.0 } = {}) {
  if (!normalizedText || !Array.isArray(wordEntries) || wordEntries.length === 0) {
    return {
      rawText: normalizedText || "",
      restoredText: normalizedText || "",
      tokens: [],
      punctEdits: 0,
      caseEdits: 0,
      avgConfidence: 0,
    };
  }

  const labelByIdx = [];
  for (let c = 0; c < 18; c++) {
    labelByIdx.push(String(id2label?.[c] ?? id2label?.[String(c)] ?? "0|lower"));
  }

  const pm = [];
  const pc = [];
  for (const entry of wordEntries) {
    const p = entry.probs;
    let best = 0;
    for (let c = 1; c < p.length; c++) {
      if (p[c] > p[best]) best = c;
    }
    const [mk, cs] = labelByIdx[best].split("|");
    pm.push(Math.max(0, PUNCT_MARKS.indexOf(mk)));
    pc.push(Math.max(0, TRUECASE_CLASSES.indexOf(cs)));
  }

  const bClamp = clamp(Number(beta) || 1.0, 0.1, 1.0);
  if (bClamp < 1.0) {
    for (let i = 0; i + 1 < wordEntries.length; i++) {
      if (pm[i] !== 2 || pc[i + 1] !== 1) continue;
      const Pi = wordEntries[i].probs;
      const Pn = wordEntries[i + 1].probs;
      const M = (k) => Pi[k * 3] + Pi[k * 3 + 1] + Pi[k * 3 + 2];
      const Cc = (c) =>
        Pn[c] + Pn[3 + c] + Pn[6 + c] + Pn[9 + c] + Pn[12 + c] + Pn[15 + c];
      const altMark = M(1) >= M(3) ? 1 : 3; // '.' vs '?'
      const z = M(2) * Cc(1) * bClamp;
      const x = M(altMark) * Cc(1);
      const y = M(2) * Cc(0);
      if (x >= z && x >= y) pm[i] = altMark;
      else if (y > z) pc[i + 1] = 0;
    }
  }

  let prev = 0;
  let restoredText = "";
  let punctEdits = 0;
  let caseEdits = 0;
  let confSum = 0;
  const tokens = [];

  for (let i = 0; i < wordEntries.length; i++) {
    const entry = wordEntries[i];
    const s0 = entry.start;
    const e0 = entry.end;
    const prefix = normalizedText.slice(prev, s0);
    const rawWord = entry.rawWord;
    const markKey = PUNCT_MARKS[pm[i]] || "0";
    const caseKey = TRUECASE_CLASSES[pc[i]] || "lower";
    const casedWord = applyTruecase(rawWord, caseKey);
    const prevChar = e0 > 0 ? normalizedText[e0 - 1] : "";
    const markStr = markKey === "0" ? "" : markForScript(markKey, prevChar);

    const caseChanged = casedWord !== rawWord;
    const punctAdded = markStr.length > 0;
    if (caseChanged) caseEdits += 1;
    if (punctAdded) punctEdits += 1;

    const chosenClassIdx = pm[i] * 3 + pc[i];
    const chosenProb = Number((entry.probs[chosenClassIdx] || 0).toFixed(3));
    confSum += chosenProb;

    restoredText += prefix + casedWord + markStr;
    tokens.push({
      index: i,
      prefix,
      rawWord,
      casedWord,
      markKey,
      markStr,
      caseKey,
      label: `${markKey}|${caseKey}`,
      caseChanged,
      punctAdded,
      prob: chosenProb,
      margin: entry.margin,
      top3: entry.top3,
    });
    prev = e0;
  }

  restoredText += normalizedText.slice(prev);
  const avgConfidence =
    tokens.length > 0 ? Number((confSum / tokens.length).toFixed(3)) : 0;

  return {
    rawText: normalizedText,
    restoredText,
    tokens,
    punctEdits,
    caseEdits,
    avgConfidence,
  };
}

// ── Subtitle & Structured Exporters (.SRT, .VTT, .MD, OWASP-safe .JSON) ──────

export function sanitizeFormulaCell(value) {
  const s = String(value ?? "").replace(/[\u0000-\u0008\u000B\u000C\u000E-\u001F\u007F]/g, "");
  return /^[=+\-@\t\r]/.test(s) ? `'${s}` : s;
}

export function formatSrtTimestamp(sec) {
  const msTotal = Math.max(0, Math.round((Number.isFinite(sec) ? sec : 0) * 1000));
  const hrs = Math.floor(msTotal / 3600000);
  const mins = Math.floor((msTotal % 3600000) / 60000);
  const secs = Math.floor((msTotal % 60000) / 1000);
  const ms = msTotal % 1000;
  return (
    `${String(hrs).padStart(2, "0")}:${String(mins).padStart(2, "0")}:` +
    `${String(secs).padStart(2, "0")},${String(ms).padStart(3, "0")}`
  );
}

export function formatVttTimestamp(sec) {
  return formatSrtTimestamp(sec).replace(",", ".");
}

export function exportCaptionsSrt(captions, speakerNames = {}) {
  const lines = [];
  let cueNo = 1;
  for (const cap of captions || []) {
    const text = String(cap.restoredText || cap.rawText || "").trim();
    if (!text) continue;
    const spk = speakerNames[cap.speaker] || `Speaker ${cap.speaker + 1}`;
    lines.push(String(cueNo++));
    lines.push(`${formatSrtTimestamp(cap.startSec)} --> ${formatSrtTimestamp(cap.endSec)}`);
    lines.push(`${spk}: ${text}`);
    lines.push("");
  }
  return lines.join("\n").trimEnd() + "\n";
}

export function exportCaptionsVtt(captions, speakerNames = {}) {
  const lines = ["WEBVTT", ""];
  for (const cap of captions || []) {
    const text = String(cap.restoredText || cap.rawText || "").trim();
    if (!text) continue;
    const spk = String(speakerNames[cap.speaker] || `Speaker ${cap.speaker + 1}`).replace(/[<>]/g, "");
    lines.push(`${formatVttTimestamp(cap.startSec)} --> ${formatVttTimestamp(cap.endSec)}`);
    lines.push(`<v ${spk}>${text}`);
    lines.push("");
  }
  return lines.join("\n").trimEnd() + "\n";
}

export function exportCaptionsMarkdown({
  title = "Live Diarizer & 88-Language Punctuator Transcript",
  captions = [],
  analytics = null,
  speakerNames = {},
}) {
  const lines = [`# ${title}`, ""];
  if (analytics && Array.isArray(analytics.speakers) && analytics.speakers.length > 0) {
    lines.push("## Speaker Talk-Time Analytics", "");
    lines.push("| Speaker | Talk Time | Share | Turns |");
    lines.push("| --- | ---: | ---: | ---: |");
    for (const sp of analytics.speakers) {
      const name = speakerNames[sp.speaker] || `Speaker ${sp.speaker + 1}`;
      lines.push(`| ${name} | ${sp.talkSec.toFixed(2)}s | ${sp.sharePct.toFixed(1)}% | ${sp.turnCount} |`);
    }
    lines.push("");
  }
  lines.push("## Speaker-Attributed Transcript", "");
  for (const cap of captions) {
    const spk = speakerNames[cap.speaker] || `Speaker ${cap.speaker + 1}`;
    const ov = cap.hasOverlap ? " [overlap]" : "";
    lines.push(
      `- **${spk}** (${formatTimeSec(cap.startSec)}–${formatTimeSec(cap.endSec)}${ov}): ${cap.restoredText || cap.rawText || ""}`,
    );
  }
  lines.push("");
  return lines.join("\n");
}

export function exportCaptionsJson({
  cartridgeId,
  sourceLabel,
  durationSec,
  threshold,
  beta,
  captions = [],
  overlaps = [],
  analytics = null,
  speakerNames = {},
  timings = {},
  sandboxResult = null,
}) {
  const safeNameMap = {};
  for (const [k, v] of Object.entries(speakerNames || {})) {
    safeNameMap[String(k)] = sanitizeFormulaCell(v);
  }
  const payload = {
    schema: "webai.live-captions.v1",
    generatedAt: new Date().toISOString(),
    source: {
      cartridgeId: sanitizeFormulaCell(cartridgeId || "custom"),
      label: sanitizeFormulaCell(sourceLabel || "Audio"),
      durationSec: Number((durationSec || 0).toFixed(2)),
    },
    controls: {
      diarizationThreshold: Number((threshold ?? 0.45).toFixed(2)),
      boundaryBeta: Number((beta ?? 1.0).toFixed(2)),
    },
    speakerNames: safeNameMap,
    analytics: analytics || null,
    overlaps,
    turns: (captions || []).map((c) => ({
      id: c.id,
      speaker: c.speaker,
      speakerName: safeNameMap[c.speaker] || `Speaker ${c.speaker + 1}`,
      startSec: c.startSec,
      endSec: c.endSec,
      hasOverlap: Boolean(c.hasOverlap),
      meanProb: c.meanProb,
      peakProb: c.peakProb,
      rawAsrText: sanitizeFormulaCell(c.rawText || ""),
      punctuatedText: sanitizeFormulaCell(c.restoredText || ""),
      punctEdits: c.punctEdits || 0,
      caseEdits: c.caseEdits || 0,
      avgConfidence: c.avgConfidence || 0,
    })),
    sandbox: sandboxResult
      ? {
        language: sanitizeFormulaCell(sandboxResult.lang || "Custom"),
        rawInput: sanitizeFormulaCell(sandboxResult.rawText || ""),
        restoredOutput: sanitizeFormulaCell(sandboxResult.restoredText || ""),
        punctEdits: sandboxResult.punctEdits || 0,
        caseEdits: sandboxResult.caseEdits || 0,
        avgConfidence: sandboxResult.avgConfidence || 0,
      }
      : null,
    models: {
      diarization: {
        repo: "onnx-community/Nemotron-3-Diarization-ONNX",
        dtype: "q4",
        sizeMB: NEMOTRON_SIZE_MB,
        license: "OpenMDW-1.1",
      },
      punctuation: {
        repo: "Horizon-Labs/multilingual-punctuation-truecase-small",
        dtype: "q8",
        sizeMB: PUNCTUATOR_SIZE_MB,
        license: "Apache-2.0",
      },
      asr: {
        repo: "onnx-community/moonshine-tiny-ONNX",
        dtype: "q8",
        sizeMB: MOONSHINE_SIZE_MB,
        license: "MIT",
      },
    },
    timings,
  };
  return JSON.stringify(payload, null, 2);
}
