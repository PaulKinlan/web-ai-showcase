// Pure grounded constants, deterministic 48 kHz audio synthesis, DSP transforms,
// CLAP cosine/softmax/entropy analytics, VAD window partitioning, and OWASP formula-safe
// CSV / JSON / Markdown export formatters for laion/larger_clap_music_and_speech.
// Zero DOM or network dependencies — fully testable in Node.

// ── 1. Grounded Model Card & HF ?blobs=true Metadata ─────────────────────────

export const UPSTREAM_MODEL = "laion/larger_clap_music_and_speech";
export const ONNX_REPO = "Xenova/larger_clap_music_and_speech";
export const ONNX_FILE = "onnx/model_quantized.onnx";
export const ONNX_REVISION = "e9fd5ac1dbf3280936a7fc3ec8a020453ff184db";
export const TASK = "zero-shot-audio-classification";
export const HF_PIPELINE_TAG = "zero-shot-audio-classification";
export const LICENSE = "apache-2.0";
export const LICENSE_SPDX = "Apache-2.0";

// Verified exact byte counts from https://huggingface.co/api/models/Xenova/larger_clap_music_and_speech?blobs=true
export const WASM_ONNX_BYTES = 204_941_195;
export const TOKENIZER_BYTES = 2_108_774;
export const CONFIG_BYTES = 596 + 541 + 1_392 + 964; // config + preprocessor + tokenizer_config + special_tokens_map
export const WASM_TOTAL_BYTES = WASM_ONNX_BYTES + TOKENIZER_BYTES + CONFIG_BYTES; // 207,053,462 B
export const WASM_SIZE_MB = 207.05; // decimal MB (10^6 bytes)
export const WASM_DTYPE = "q8";

// Verified config.json + preprocessor_config.json architecture parameters
export const MODEL_TYPE = "clap";
export const AUDIO_HIDDEN_SIZE = 1024;
export const AUDIO_PATCH_EMBED_DIM = 128;
export const AUDIO_DEPTHS = Object.freeze([2, 2, 12, 2]);
export const TEXT_HIDDEN_SIZE = 768;
export const TEXT_MAX_LENGTH = 512;
export const PROJECTION_DIM = 512;
export const PROJECTION_HIDDEN_ACT = "relu";
export const LOGIT_SCALE_INIT = 14.285714285714285;
export const FUSION_ENABLED = false;

export const SAMPLE_RATE = 48_000;
export const SILERO_SAMPLE_RATE = 16_000;
export const FEATURE_SIZE = 64;
export const N_FFT = 1024;
export const FFT_WINDOW_SIZE = 1024;
export const HOP_LENGTH = 480;
export const FREQUENCY_MIN = 50;
export const FREQUENCY_MAX = 14_000;
export const NB_FREQUENCY_BINS = 513;
export const NB_MAX_FRAMES = 1000;
export const MAX_LENGTH_S = 10;
export const NB_MAX_SAMPLES = 480_000;
export const PADDING_MODE = "repeatpad";
export const TRUNCATION_MODE = "rand_trunc";

export const ARCHITECTURE =
  "HTSAT-large audio encoder (depths [2,2,12,2], 1024-d hidden, 128 patch dim, unfused) + RoBERTa text encoder (768-d) -> shared 512-d projection";

// Multi-model Stage 1: onnx-community/silero-vad (reusing ../silero-vad/worker.js)
export const STAGE1_REPO = "onnx-community/silero-vad";
export const STAGE1_ONNX_BYTES = 2_243_022;
export const STAGE1_SIZE_MB = 2.24;
export const STAGE1_DTYPE = "fp32";
export const STAGE1_LICENSE = "MIT";
export const COMBINED_FIRST_VISIT_BYTES = WASM_TOTAL_BYTES + STAGE1_ONNX_BYTES; // 209,296,484 B
export const COMBINED_FIRST_VISIT_MB = Number((COMBINED_FIRST_VISIT_BYTES / 1e6).toFixed(2)); // 209.3

// ── 2. Vector, Cosine, Softmax, Entropy & Logit-Scale Math ───────────────────

export function countNonFinite(arr) {
  let bad = 0;
  if (!arr) return 0;
  for (let i = 0; i < arr.length; i++) {
    if (!Number.isFinite(arr[i])) bad += 1;
  }
  return bad;
}

export function l2Norm(vec) {
  let sum = 0;
  for (let i = 0; i < vec.length; i++) {
    const v = vec[i];
    sum += v * v;
  }
  return Math.sqrt(sum);
}

export function cosineSimilarity(a, b) {
  const n = Math.min(a.length, b.length);
  let dot = 0;
  let a2 = 0;
  let b2 = 0;
  for (let i = 0; i < n; i++) {
    dot += a[i] * b[i];
    a2 += a[i] * a[i];
    b2 += b[i] * b[i];
  }
  const denom = Math.sqrt(a2) * Math.sqrt(b2);
  return denom > 0 ? dot / denom : 0;
}

export function softmax(logits, temperature = 1.0) {
  if (!logits || logits.length === 0) return [];
  const temp = Number.isFinite(temperature) && temperature > 1e-4 ? temperature : 1.0;
  const scaled = new Array(logits.length);
  let max = -Infinity;
  for (let i = 0; i < logits.length; i++) {
    const v = logits[i] / temp;
    scaled[i] = v;
    if (v > max) max = v;
  }
  let sum = 0;
  const exps = new Array(logits.length);
  for (let i = 0; i < scaled.length; i++) {
    const e = Math.exp(scaled[i] - max);
    exps[i] = e;
    sum += e;
  }
  if (!(sum > 0)) return logits.map(() => 1 / logits.length);
  return exps.map((e) => e / sum);
}

export function shannonEntropy(probs) {
  let h = 0;
  for (let i = 0; i < probs.length; i++) {
    const p = probs[i];
    if (p > 1e-12) h -= p * Math.log2(p);
  }
  return h;
}

export function normalizedEntropy(probs) {
  if (!probs || probs.length <= 1) return 0;
  return shannonEntropy(probs) / Math.log2(probs.length);
}

export function rankScores(labels, probs, logits, cosines, tokenCounts = []) {
  const rows = labels.map((label, idx) => ({
    index: idx,
    label,
    score: probs[idx] ?? 0,
    logit: logits[idx] ?? 0,
    cosine: cosines[idx] ?? 0,
    tokens: tokenCounts[idx] ?? null,
  }));
  rows.sort((a, b) => b.score - a.score || b.logit - a.logit);
  return rows;
}

export function computeTopMargin(rankedRows) {
  if (!rankedRows || rankedRows.length === 0) return 0;
  if (rankedRows.length === 1) return rankedRows[0].score;
  return rankedRows[0].score - rankedRows[1].score;
}

export function computeEffectiveLogitScale(logits, cosines) {
  const ratios = [];
  const n = Math.min(logits?.length || 0, cosines?.length || 0);
  for (let i = 0; i < n; i++) {
    const c = cosines[i];
    const l = logits[i];
    if (Math.abs(c) > 0.015 && Number.isFinite(l) && Number.isFinite(c)) {
      const r = l / c;
      if (r > 0 && Number.isFinite(r)) ratios.push(r);
    }
  }
  if (!ratios.length) return LOGIT_SCALE_INIT;
  ratios.sort((a, b) => a - b);
  return ratios[Math.floor(ratios.length / 2)];
}

export function summarizeEmbedding(vec, bins = 16) {
  if (!vec || vec.length === 0) {
    return { dim: 0, min: 0, max: 0, mean: 0, std: 0, norm: 0, histogram: [] };
  }
  let min = Infinity;
  let max = -Infinity;
  let sum = 0;
  let sq = 0;
  for (let i = 0; i < vec.length; i++) {
    const v = vec[i];
    if (v < min) min = v;
    if (v > max) max = v;
    sum += v;
    sq += v * v;
  }
  const mean = sum / vec.length;
  const variance = Math.max(0, sq / vec.length - mean * mean);
  const std = Math.sqrt(variance);
  const norm = Math.sqrt(sq);
  const span = max - min || 1e-6;
  const histogram = new Array(bins).fill(0);
  for (let i = 0; i < vec.length; i++) {
    const idx = Math.min(bins - 1, Math.max(0, Math.floor(((vec[i] - min) / span) * bins)));
    histogram[idx] += 1;
  }
  return { dim: vec.length, min, max, mean, std, norm, histogram };
}

// ── 3. Prompt Parsing & Framing Templates ────────────────────────────────────

export function parseLabelList(raw) {
  const seen = new Set();
  const out = [];
  const parts = String(raw ?? "").split(/[\r\n,]+/);
  for (const part of parts) {
    const clean = part.trim();
    if (!clean) continue;
    const key = clean.toLowerCase();
    if (seen.has(key)) continue;
    seen.add(key);
    out.push(clean);
  }
  return out;
}

export const PROMPT_TEMPLATES = Object.freeze([
  { id: "bare", label: "Bare phrase", template: "{label}", example: "jazz piano" },
  {
    id: "sound-of",
    label: "Acoustic prefix",
    template: "a sound of {label}",
    example: "a sound of jazz piano",
  },
  {
    id: "studio",
    label: "Studio framing",
    template: "live studio recording of {label}",
    example: "live studio recording of jazz piano",
  },
]);

export function applyPromptTemplate(labels, template) {
  const tpl = String(template || "{label}");
  return labels.map((label) => tpl.replaceAll("{label}", label));
}

// ── 4. Deterministic 48 kHz Audio Synthesis & DSP Perturbations ──────────────

function mulberry32(seed) {
  let a = seed >>> 0;
  return function next() {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function gaussianRand(rng) {
  const u1 = Math.max(1e-7, rng());
  const u2 = rng();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

export function normalizePeak(pcm, targetPeak = 0.85) {
  let peak = 0;
  for (let i = 0; i < pcm.length; i++) {
    const a = Math.abs(pcm[i]);
    if (a > peak) peak = a;
  }
  if (peak < 1e-7) return pcm;
  const scale = targetPeak / peak;
  const out = new Float32Array(pcm.length);
  for (let i = 0; i < pcm.length; i++) out[i] = pcm[i] * scale;
  return out;
}

export function computeRms(pcm) {
  if (!pcm || pcm.length === 0) return 0;
  let sq = 0;
  for (let i = 0; i < pcm.length; i++) sq += pcm[i] * pcm[i];
  return Math.sqrt(sq / pcm.length);
}

/** Synthesize a warm Rhodes/electric-piano jazz ii-V-I chord progression @ 48 kHz. */
export function synthJazzPiano(durationSec = 4.5, sr = SAMPLE_RATE) {
  const n = Math.max(1, Math.round(durationSec * sr));
  const out = new Float32Array(n);
  const chords = [
    { start: 0.0, dur: 1.45, freqs: [146.83, 261.63, 329.63, 349.23, 440.0] }, // Dm9
    { start: 1.45, dur: 1.45, freqs: [196.0, 246.94, 329.63, 349.23, 440.0] }, // G13
    { start: 2.9, dur: 1.6, freqs: [130.81, 246.94, 293.66, 329.63, 392.0] }, // Cmaj9
  ];
  for (const chord of chords) {
    const s0 = Math.floor(chord.start * sr);
    const s1 = Math.min(n, Math.floor((chord.start + chord.dur) * sr));
    for (let i = s0; i < s1; i++) {
      const t = (i - s0) / sr;
      const attack = Math.min(1, t / 0.012);
      const decay = Math.exp(-t * 1.65);
      const env = attack * decay;
      let sample = 0;
      for (let k = 0; k < chord.freqs.length; k++) {
        const f = chord.freqs[k];
        const trem = 1 + 0.08 * Math.sin(2 * Math.PI * 4.5 * t);
        sample += (0.62 * Math.sin(2 * Math.PI * f * t) +
          0.25 * Math.sin(2 * Math.PI * 2 * f * t) * Math.exp(-t * 3.5) +
          0.09 * Math.sin(2 * Math.PI * 3 * f * t) * Math.exp(-t * 6.5)) *
          trem;
      }
      out[i] += (sample / chord.freqs.length) * env;
    }
  }
  return normalizePeak(out, 0.82);
}

/** Synthesize an energetic rock/funk drum beat (kick, snare, closed hi-hat @ 112 BPM). */
export function synthDrumGroove(durationSec = 4.5, sr = SAMPLE_RATE) {
  const n = Math.max(1, Math.round(durationSec * sr));
  const out = new Float32Array(n);
  const rng = mulberry32(48011);
  const eighthSec = 60 / 112 / 2;
  const totalSteps = Math.floor(durationSec / eighthSec);

  for (let step = 0; step < totalSteps; step++) {
    const startIdx = Math.floor(step * eighthSec * sr);
    const beatInBar = step % 8;

    // Kick on 0, 3, 4
    if (beatInBar === 0 || beatInBar === 3 || beatInBar === 4) {
      const len = Math.min(n - startIdx, Math.floor(0.22 * sr));
      let phase = 0;
      for (let i = 0; i < len; i++) {
        const t = i / sr;
        const freq = 52 + 120 * Math.exp(-t * 36);
        phase += (2 * Math.PI * freq) / sr;
        out[startIdx + i] += Math.sin(phase) * Math.exp(-t * 15) * 0.95;
      }
    }

    // Snare on 2, 6
    if (beatInBar === 2 || beatInBar === 6) {
      const len = Math.min(n - startIdx, Math.floor(0.18 * sr));
      let hp = 0;
      let prev = 0;
      for (let i = 0; i < len; i++) {
        const t = i / sr;
        const noise = rng() * 2 - 1;
        hp = 0.72 * (hp + noise - prev);
        prev = noise;
        const body = Math.sin(2 * Math.PI * 195 * t) * Math.exp(-t * 28);
        out[startIdx + i] += hp * Math.exp(-t * 22) * 0.65 + body * 0.45;
      }
    }

    // Closed hi-hat every eighth note
    {
      const len = Math.min(n - startIdx, Math.floor(0.055 * sr));
      let hp = 0;
      let prev = 0;
      const accent = beatInBar % 2 === 0 ? 0.34 : 0.2;
      for (let i = 0; i < len; i++) {
        const t = i / sr;
        const noise = rng() * 2 - 1;
        hp = 0.88 * (hp + noise - prev);
        prev = noise;
        out[startIdx + i] += hp * Math.exp(-t * 75) * accent;
      }
    }
  }
  return normalizePeak(out, 0.88);
}

/** Synthesize expressive bowed solo strings (cello + violin vibrato arpeggio) @ 48 kHz. */
export function synthSoloStrings(durationSec = 4.5, sr = SAMPLE_RATE) {
  const n = Math.max(1, Math.round(durationSec * sr));
  const out = new Float32Array(n);
  const notes = [
    { start: 0.0, dur: 1.1, freq: 220.0 }, // A3
    { start: 1.05, dur: 1.15, freq: 261.63 }, // C4
    { start: 2.15, dur: 1.15, freq: 329.63 }, // E4
    { start: 3.25, dur: 1.25, freq: 440.0 }, // A4
  ];
  for (const note of notes) {
    const s0 = Math.floor(note.start * sr);
    const s1 = Math.min(n, Math.floor((note.start + note.dur) * sr));
    let phase = 0;
    for (let i = s0; i < s1; i++) {
      const t = (i - s0) / sr;
      const env = Math.min(1, t / 0.14) * Math.min(1, (note.dur - t) / 0.18);
      const vib = 1 + 0.011 * Math.sin(2 * Math.PI * 5.6 * t);
      phase += (2 * Math.PI * note.freq * vib) / sr;
      let s = 0;
      for (let h = 1; h <= 6; h++) {
        s += (Math.sin(phase * h) / (h * Math.sqrt(h))) * (h % 2 === 0 ? 0.72 : 1.0);
      }
      out[i] += s * env * 0.55;
    }
  }
  return normalizePeak(out, 0.82);
}

/**
 * Synthesize formant-shaped voiced speech cadence with natural syllable pauses @ 48 kHz.
 * Uses glottal pulse harmonics shaped by vowel formant envelopes (F1/F2/F3).
 */
export function synthSpeechFormants(durationSec = 5.0, sr = SAMPLE_RATE) {
  const n = Math.max(1, Math.round(durationSec * sr));
  const out = new Float32Array(n);
  const rng = mulberry32(99103);
  const syllables = [
    { start: 0.25, dur: 0.28, f0: 138, f1: 720, f2: 1220, f3: 2550 },
    { start: 0.58, dur: 0.24, f0: 156, f1: 420, f2: 2100, f3: 2800 },
    { start: 0.88, dur: 0.34, f0: 148, f1: 540, f2: 1680, f3: 2480 },
    { start: 1.55, dur: 0.26, f0: 162, f1: 680, f2: 1180, f3: 2500 },
    { start: 1.86, dur: 0.32, f0: 145, f1: 380, f2: 920, f3: 2350 },
    { start: 2.25, dur: 0.28, f0: 132, f1: 580, f2: 1850, f3: 2620 },
    { start: 2.95, dur: 0.35, f0: 152, f1: 460, f2: 1980, f3: 2740 },
    { start: 3.36, dur: 0.25, f0: 144, f1: 700, f2: 1260, f3: 2520 },
    { start: 3.68, dur: 0.42, f0: 124, f1: 480, f2: 1420, f3: 2420 },
  ];
  for (const syl of syllables) {
    const s0 = Math.floor(syl.start * sr);
    const s1 = Math.min(n, Math.floor((syl.start + syl.dur) * sr));
    let phase = 0;
    for (let i = s0; i < s1; i++) {
      const t = (i - s0) / sr;
      const frac = t / syl.dur;
      const env = Math.sin(Math.PI * Math.min(1, Math.max(0, frac))) ** 0.75;
      const f0 = syl.f0 * (1 + 0.08 * Math.sin(Math.PI * frac) - 0.09 * frac);
      phase += (2 * Math.PI * f0) / sr;
      let sample = 0;
      const maxH = Math.min(20, Math.floor(3400 / f0));
      for (let h = 1; h <= maxH; h++) {
        const freq = f0 * h;
        const g1 = Math.exp(-(((freq - syl.f1) / 140) ** 2));
        const g2 = 0.75 * Math.exp(-(((freq - syl.f2) / 210) ** 2));
        const g3 = 0.35 * Math.exp(-(((freq - syl.f3) / 280) ** 2));
        const gain = (g1 + g2 + g3) / Math.sqrt(h);
        sample += Math.sin(phase * h) * gain;
      }
      // Subtle breath / consonant onset noise
      const breath = (rng() * 2 - 1) * (frac < 0.1 ? 0.14 : 0.02);
      out[i] += (sample * 0.42 + breath) * env;
    }
  }
  return normalizePeak(out, 0.8);
}

/** Synthesize a 6.4 s composite track: speech cadence -> pause -> jazz piano & drums. */
export function synthSpeechThenMusic(sr = SAMPLE_RATE) {
  const speech = synthSpeechFormants(2.6, sr);
  const musicA = synthJazzPiano(3.0, sr);
  const musicB = synthDrumGroove(3.0, sr);
  const gapSamples = Math.floor(0.8 * sr);
  const total = speech.length + gapSamples + musicA.length;
  const out = new Float32Array(total);
  out.set(speech, 0);
  const mOff = speech.length + gapSamples;
  for (let i = 0; i < musicA.length; i++) {
    out[mOff + i] = 0.62 * musicA[i] + 0.48 * musicB[i];
  }
  return normalizePeak(out, 0.85);
}

/** Slice a mono PCM array by start and duration seconds. */
export function sliceAudioWindow(pcm, sampleRate, startSec = 0, durationSec = 3.0) {
  if (!pcm || pcm.length === 0) return new Float32Array(0);
  const start = Math.max(0, Math.min(pcm.length, Math.floor(startSec * sampleRate)));
  const count = Math.max(1, Math.floor(durationSec * sampleRate));
  const end = Math.min(pcm.length, start + count);
  return pcm.slice(start, end);
}

/**
 * Downsample 48 kHz mono PCM to 16 kHz mono PCM (exact 3:1 ratio) with a 5-tap symmetric
 * anti-aliasing low-pass kernel ([0.1, 0.2, 0.4, 0.2, 0.1]) for Silero VAD Stage 1.
 */
export function downsample48kTo16k(pcm48k) {
  if (!pcm48k || pcm48k.length < 3) return new Float32Array(0);
  const outLen = Math.floor(pcm48k.length / 3);
  const out = new Float32Array(outLen);
  const n = pcm48k.length;
  for (let i = 0; i < outLen; i++) {
    const c = i * 3 + 1;
    const s0 = pcm48k[Math.max(0, c - 2)];
    const s1 = pcm48k[Math.max(0, c - 1)];
    const s2 = pcm48k[Math.min(n - 1, c)];
    const s3 = pcm48k[Math.min(n - 1, c + 1)];
    const s4 = pcm48k[Math.min(n - 1, c + 2)];
    out[i] = 0.1 * s0 + 0.2 * s1 + 0.4 * s2 + 0.2 * s3 + 0.1 * s4;
  }
  return out;
}

/** Linear resample arbitrary mono PCM from `fromRate` to `toRate`. */
export function resampleLinear(pcm, fromRate, toRate) {
  if (!pcm || pcm.length === 0) return new Float32Array(0);
  if (fromRate === toRate) return pcm.slice();
  const ratio = fromRate / toRate;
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

/** Inject deterministic white Gaussian noise at an exact target SNR (dB). */
export function injectGaussianNoiseSnr(pcm, targetSnrDb, seed = 2026) {
  if (!pcm || pcm.length === 0) return new Float32Array(0);
  const sigRms = Math.max(1e-5, computeRms(pcm));
  const noiseRms = sigRms / Math.pow(10, targetSnrDb / 20);
  const rng = mulberry32(seed);
  const out = new Float32Array(pcm.length);
  for (let i = 0; i < pcm.length; i++) {
    const v = pcm[i] + gaussianRand(rng) * noiseRms;
    out[i] = Math.max(-1, Math.min(1, v));
  }
  return out;
}

/** Resample pitch & tempo simultaneously (speedFactor > 1 = faster/higher, < 1 = slower/deeper). */
export function applyPitchTempoShift(pcm, speedFactor = 1.0) {
  if (!pcm || pcm.length === 0 || !Number.isFinite(speedFactor) || speedFactor <= 0.1) {
    return pcm ? pcm.slice() : new Float32Array(0);
  }
  if (Math.abs(speedFactor - 1.0) < 1e-4) return pcm.slice();
  const outLen = Math.max(1, Math.round(pcm.length / speedFactor));
  const out = new Float32Array(outLen);
  for (let i = 0; i < outLen; i++) {
    const pos = i * speedFactor;
    const i0 = Math.min(pcm.length - 1, Math.floor(pos));
    const i1 = Math.min(pcm.length - 1, i0 + 1);
    const frac = pos - i0;
    out[i] = pcm[i0] * (1 - frac) + pcm[i1] * frac;
  }
  return out;
}

/** Apply symmetric hard clipping distortion + makeup gain to probe overdriven recordings. */
export function applyHardClipping(pcm, threshold = 0.12) {
  if (!pcm || pcm.length === 0) return new Float32Array(0);
  const thr = Math.max(0.02, Math.min(1, threshold));
  const gain = 0.85 / thr;
  const out = new Float32Array(pcm.length);
  for (let i = 0; i < pcm.length; i++) {
    const clipped = Math.max(-thr, Math.min(thr, pcm[i]));
    out[i] = Math.max(-1, Math.min(1, clipped * gain));
  }
  return out;
}

/** Generate near-silence room-tone floor (-80 dBFS) for calibration stress probing. */
export function generateSilencePcm(durationSec = 2.5, sr = SAMPLE_RATE) {
  const n = Math.max(1, Math.round(durationSec * sr));
  const out = new Float32Array(n);
  const rng = mulberry32(7711);
  for (let i = 0; i < n; i++) out[i] = (rng() * 2 - 1) * 1e-4;
  return out;
}

/** Encode mono Float32 PCM into a standard 16-bit RIFF WAVE Uint8Array. */
export function encodeMonoWav(pcm, sampleRate = SAMPLE_RATE) {
  const len = pcm.length;
  const buf = new ArrayBuffer(44 + len * 2);
  const view = new DataView(buf);
  const writeStr = (off, s) => {
    for (let i = 0; i < s.length; i++) view.setUint8(off + i, s.charCodeAt(i));
  };
  writeStr(0, "RIFF");
  view.setUint32(4, 36 + len * 2, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true); // PCM
  view.setUint16(22, 1, true); // mono
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, "data");
  view.setUint32(40, len * 2, true);
  let off = 44;
  for (let i = 0; i < len; i++) {
    const s = Math.max(-1, Math.min(1, pcm[i]));
    view.setInt16(off, s < 0 ? s * 0x8000 : s * 0x7fff, true);
    off += 2;
  }
  return new Uint8Array(buf);
}

/** Compute binned min/max peak envelope for fast HiDPI waveform visualization. */
export function computeWaveformPeaks(pcm, bins = 180) {
  if (!pcm || pcm.length === 0) return [];
  const count = Math.max(8, Math.min(bins, pcm.length));
  const step = pcm.length / count;
  const peaks = new Array(count);
  for (let b = 0; b < count; b++) {
    const s0 = Math.floor(b * step);
    const s1 = Math.max(s0 + 1, Math.floor((b + 1) * step));
    let lo = 1;
    let hi = -1;
    for (let i = s0; i < s1 && i < pcm.length; i++) {
      const v = pcm[i];
      if (v < lo) lo = v;
      if (v > hi) hi = v;
    }
    peaks[b] = { min: lo, max: hi };
  }
  return peaks;
}

// ── 5. Multi-Model VAD Segment -> Larger-CLAP Window Builder ─────────────────

/**
 * Partition an audio clip into ordered Speech/Vocal (VAD-active) and Music/Non-Speech
 * windows from Silero VAD v5 output so Stage 2 Larger-CLAP classifies every active region.
 */
export function buildVadClapWindows(
  durationSec,
  vadSegments = [],
  vadProbs = null,
  frameSec = 512 / SILERO_SAMPLE_RATE,
  { minWindowSec = 0.45, maxWindows = 6 } = {},
) {
  const dur = Math.max(0.1, Number(durationSec) || 0);
  const cleanSegs = (vadSegments || [])
    .map((s) => ({
      start: Math.max(0, Math.min(dur, Number(s.start) || 0)),
      end: Math.max(0, Math.min(dur, Number(s.end) || 0)),
    }))
    .filter((s) => s.end - s.start >= 0.15)
    .sort((a, b) => a.start - b.start);

  // Merge overlapping or nearly touching (< 0.25 s gap) VAD segments.
  const merged = [];
  for (const seg of cleanSegs) {
    const prev = merged[merged.length - 1];
    if (prev && seg.start - prev.end < 0.25) {
      prev.end = Math.max(prev.end, seg.end);
    } else {
      merged.push({ ...seg });
    }
  }

  const meanProbInRange = (start, end) => {
    if (!vadProbs || !vadProbs.length || !(frameSec > 0)) return 0;
    const f0 = Math.max(0, Math.floor(start / frameSec));
    const f1 = Math.min(vadProbs.length, Math.max(f0 + 1, Math.ceil(end / frameSec)));
    let sum = 0;
    for (let i = f0; i < f1; i++) sum += vadProbs[i];
    return sum / (f1 - f0);
  };

  const windows = [];
  let cursor = 0;
  for (const seg of merged) {
    if (seg.start - cursor >= minWindowSec) {
      windows.push({
        kind: "music-or-ambient",
        start: cursor,
        end: seg.start,
        meanVadProb: meanProbInRange(cursor, seg.start),
      });
    }
    if (seg.end - seg.start >= minWindowSec) {
      windows.push({
        kind: "speech-or-vocal",
        start: seg.start,
        end: seg.end,
        meanVadProb: meanProbInRange(seg.start, seg.end),
      });
    }
    cursor = Math.max(cursor, seg.end);
  }
  if (merged.length > 0 && dur - cursor >= minWindowSec) {
    windows.push({
      kind: "music-or-ambient",
      start: cursor,
      end: dur,
      meanVadProb: meanProbInRange(cursor, dur),
    });
  }

  // Pure instrumental clip with zero VAD spans -> split into 1 or 2 musical windows.
  if (windows.length === 0) {
    if (dur > 4.0) {
      const half = dur / 2;
      windows.push(
        { kind: "music-or-ambient", start: 0, end: half, meanVadProb: meanProbInRange(0, half) },
        {
          kind: "music-or-ambient",
          start: half,
          end: dur,
          meanVadProb: meanProbInRange(half, dur),
        },
      );
    } else {
      windows.push({
        kind: "music-or-ambient",
        start: 0,
        end: dur,
        meanVadProb: meanProbInRange(0, dur),
      });
    }
  }

  // Cap window count while keeping chronological order.
  const capped = windows.slice(0, maxWindows);
  return capped.map((w, idx) => ({
    id: `W${idx + 1}`,
    kind: w.kind,
    start: Number(w.start.toFixed(2)),
    end: Number(w.end.toFixed(2)),
    duration: Number((w.end - w.start).toFixed(2)),
    meanVadProb: Number(w.meanVadProb.toFixed(4)),
  }));
}

// ── 6. Curated Sample Presets & Label Taxonomies ─────────────────────────────

export const AUDIO_SAMPLES = Object.freeze([
  {
    id: "cc-by-song",
    label: "The CC BY Song (Vocals + Guitar)",
    shortLabel: "The CC BY Song",
    sourceType: "asset",
    relPath: "../music-source-separation/song.mp3",
    maxSec: 10,
    credit:
      '"The CC BY Song" by loveshadow (additional lyrics by Victor Stone), CC BY 3.0, via ccMixter',
    expectedGroup: "acoustic guitar and male singing",
    defaultLabels: [
      "acoustic guitar and male singing",
      "spoken human speech",
      "solo piano music",
      "funk drum beat percussion",
      "classical bowed strings",
      "electronic synthesizer pad",
    ],
  },
  {
    id: "piano-chords",
    label: "Piano Chords (Basic Pitch WAV)",
    shortLabel: "Piano Chords",
    sourceType: "asset",
    relPath: "../basic-pitch-transcription/sample-chords.wav",
    maxSec: 10,
    credit:
      "Bundled polyphonic piano-chords fixture (models/basic-pitch-transcription/sample-chords.wav)",
    expectedGroup: "solo piano music",
    defaultLabels: [
      "solo piano music",
      "acoustic guitar and male singing",
      "spoken human speech",
      "funk drum beat percussion",
      "classical bowed strings",
      "electronic synthesizer pad",
    ],
  },
  {
    id: "synth-jazz-piano",
    label: "Synth: Jazz Electric Piano",
    shortLabel: "Jazz Electric Piano",
    sourceType: "synth",
    synthKind: "jazz-piano",
    credit: "On-device deterministic Web Audio synthesis (48 kHz Dm9-G13-Cmaj9 electric piano)",
    expectedGroup: "jazz electric piano chords",
    defaultLabels: [
      "jazz electric piano chords",
      "rock drum beat percussion",
      "spoken human voice",
      "classical cello and violin",
      "acoustic folk guitar singing",
      "quiet room silence",
    ],
  },
  {
    id: "synth-drum-groove",
    label: "Synth: Funk Drum Beat",
    shortLabel: "Funk Drum Beat",
    sourceType: "synth",
    synthKind: "drum-groove",
    credit: "On-device deterministic Web Audio synthesis (48 kHz 112 BPM kick, snare & hi-hat)",
    expectedGroup: "drum beat percussion",
    defaultLabels: [
      "drum beat percussion",
      "jazz electric piano chords",
      "spoken human voice",
      "classical violin strings",
      "acoustic guitar singing",
      "quiet ambient wind",
    ],
  },
  {
    id: "synth-speech-formants",
    label: "Synth: Formant Speech Cadence",
    shortLabel: "Formant Speech",
    sourceType: "synth",
    synthKind: "speech-formants",
    credit: "On-device deterministic Web Audio synthesis (48 kHz F1/F2/F3 vowel-formant syllables)",
    expectedGroup: "human voice speaking",
    defaultLabels: [
      "human voice speaking",
      "solo piano chords",
      "drum beat percussion",
      "classical violin melody",
      "electric guitar rock",
      "quiet silence",
    ],
  },
]);

export const MULTIMODEL_SAMPLES = Object.freeze([
  AUDIO_SAMPLES[0], // The CC BY Song (real singing vocals + acoustic guitar)
  {
    id: "synth-speech-then-music",
    label: "Synth: Speech -> Pause -> Music",
    shortLabel: "Speech + Music Mix",
    sourceType: "synth",
    synthKind: "speech-then-music",
    credit:
      "On-device deterministic synthesis (48 kHz formant speech -> 0.8 s pause -> jazz piano & drums)",
    expectedGroup: "mixed speech and music",
    defaultLabels: [
      "male singing with acoustic guitar",
      "spoken human voice",
      "jazz piano and drum groove",
      "solo piano chords",
      "classical bowed strings",
      "quiet background silence",
    ],
  },
  AUDIO_SAMPLES[1], // Piano Chords (pure instrumental)
  AUDIO_SAMPLES[4], // Formant Speech
]);

export const LABEL_TAXONOMIES = Object.freeze([
  {
    id: "music-speech",
    label: "Music & Speech Core",
    labels: [
      "acoustic guitar and male singing",
      "solo piano music",
      "drum beat percussion",
      "spoken human voice",
      "classical bowed strings",
      "jazz electric piano chords",
    ],
  },
  {
    id: "broadcast-triage",
    label: "Podcast / Broadcast Triage",
    labels: [
      "podcast host speaking",
      "singing vocals with band",
      "instrumental piano interlude",
      "percussive rhythm beat",
      "orchestral strings score",
      "silence or room tone",
    ],
  },
  {
    id: "mood-texture",
    label: "Mood & Texture",
    labels: [
      "upbeat acoustic country song",
      "calm mellow keyboard chords",
      "energetic rhythmic drums",
      "conversational narration",
      "expressive classical melody",
      "harsh distorted static noise",
    ],
  },
]);

export const WILD_DISTRACTORS = Object.freeze([
  "a cappella human singing",
  "heavy distorted metal guitar",
  "synthesized chiptune video game melody",
  "quiet room tone with faint static hum",
]);

export function synthesizeSampleByKind(kind, sr = SAMPLE_RATE) {
  switch (kind) {
    case "jazz-piano":
      return synthJazzPiano(4.5, sr);
    case "drum-groove":
      return synthDrumGroove(4.5, sr);
    case "solo-strings":
      return synthSoloStrings(4.5, sr);
    case "speech-formants":
      return synthSpeechFormants(5.0, sr);
    case "speech-then-music":
      return synthSpeechThenMusic(sr);
    default:
      return synthJazzPiano(4.0, sr);
  }
}

// ── 7. OWASP Formula-Safe CSV, JSON & Markdown Exports ───────────────────────

const FORMULA_LEAD = /^[\t\r\n ]*[=+\-@]/;

export function escapeCsvCell(value) {
  let str = value == null ? "" : String(value);
  if (FORMULA_LEAD.test(str) || str.startsWith("\t") || str.startsWith("\r")) {
    str = `'${str}`;
  }
  if (/[",\r\n]/.test(str)) {
    return `"${str.replaceAll('"', '""')}"`;
  }
  return str;
}

export function formatExportCsv(rows, columns) {
  const header = columns.map(escapeCsvCell).join(",");
  const body = rows.map((row) => columns.map((col) => escapeCsvCell(row[col])).join(","));
  return [header, ...body].join("\n") + "\n";
}

export function formatExportJson(payload) {
  return (
    JSON.stringify(
      {
        upstreamModel: UPSTREAM_MODEL,
        onnxRepo: ONNX_REPO,
        onnxFile: ONNX_FILE,
        task: TASK,
        dtype: WASM_DTYPE,
        sampleRate: SAMPLE_RATE,
        projectionDim: PROJECTION_DIM,
        license: LICENSE_SPDX,
        exportedAt: new Date().toISOString(),
        ...payload,
      },
      null,
      2,
    ) + "\n"
  );
}

export function formatExportMarkdown(title, metaLines, columns, rows) {
  const esc = (v) => String(v == null ? "" : v).replaceAll("|", "\\|").replaceAll("\n", " ");
  const lines = [`# ${title}`, ""];
  for (const m of metaLines || []) lines.push(`- ${m}`);
  lines.push("");
  lines.push(`| ${columns.map(esc).join(" | ")} |`);
  lines.push(`| ${columns.map(() => "---").join(" | ")} |`);
  for (const row of rows || []) {
    lines.push(`| ${columns.map((c) => esc(row[c])).join(" | ")} |`);
  }
  return lines.join("\n") + "\n";
}
