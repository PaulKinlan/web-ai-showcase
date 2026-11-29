// Pure grounded constants, deterministic 48 kHz general-acoustic audio synthesis, DSP
// transforms, CLAP cosine/softmax/entropy/repeatpad analytics, Stage 1 -> Stage 2 Whisper triage
// logic, and OWASP formula-safe CSV / JSON / Markdown export formatters for laion/larger_clap_general.
// Zero DOM or network dependencies — fully testable in Node.

// ── 1. Grounded Model Card & HF ?blobs=true Metadata ─────────────────────────

export const UPSTREAM_MODEL = "laion/larger_clap_general";
export const UPSTREAM_REVISION = "ada0c23a36c4e8582805bb38fec3905903f18b41";
export const ONNX_REPO = "Xenova/larger_clap_general";
export const ONNX_FILE = "onnx/model_quantized.onnx";
export const ONNX_REVISION = "d78c3994912c441f0151a5cc44d86f6b7bf4c861";
export const TASK = "zero-shot-audio-classification";
export const HF_PIPELINE_TAG = "feature-extraction";
export const LICENSE = "apache-2.0";
export const LICENSE_SPDX = "Apache-2.0";

// Verified exact byte counts from https://huggingface.co/api/models/Xenova/larger_clap_general?blobs=true
export const WASM_ONNX_BYTES = 204_941_195;
export const TOKENIZER_BYTES = 2_108_774;
export const CONFIG_BYTES = 587 + 541 + 1_392 + 964; // config + preprocessor + tokenizer_config + special_tokens_map = 3,484 B
export const WASM_TOTAL_BYTES = WASM_ONNX_BYTES + TOKENIZER_BYTES + CONFIG_BYTES; // 207,053,453 B
export const WASM_SIZE_MB = 207.05; // decimal MB (10^6 bytes)
export const WASM_DTYPE = "q8";
export const AUDIO_MODEL_Q8_BYTES = 78_155_433;
export const TEXT_MODEL_Q8_BYTES = 126_603_263;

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
export const WHISPER_SAMPLE_RATE = 16_000;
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

// Multi-model Stage 2: Xenova/whisper-tiny (reusing ../whisper-tiny/worker.js)
export const STAGE2_REPO = "Xenova/whisper-tiny";
export const STAGE2_UPSTREAM = "openai/whisper-tiny";
export const STAGE2_ONNX_BYTES = 40_852_675; // encoder_model_quantized (10,124,910) + decoder_model_merged_quantized (30,727,765)
export const STAGE2_SIZE_MB = 40.85;
export const STAGE2_DTYPE = "q8";
export const STAGE2_LICENSE = "Apache-2.0";
export const COMBINED_FIRST_VISIT_BYTES = WASM_TOTAL_BYTES + STAGE2_ONNX_BYTES; // 247,906,128 B
export const COMBINED_FIRST_VISIT_MB = Number((COMBINED_FIRST_VISIT_BYTES / 1e6).toFixed(2)); // 247.91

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

/** Simulate ClapFeatureExtractor 10-second repeatpad tiling vs zero-padding diagnostics. */
export function describeWindowPadding(sampleCount, sampleRate = SAMPLE_RATE) {
  const durationS = sampleCount / sampleRate;
  const repeats = durationS > 0 ? Math.max(1, Math.ceil(MAX_LENGTH_S / durationS)) : 1;
  const truncated = durationS > MAX_LENGTH_S;
  const activeFraction = Math.min(1, durationS / MAX_LENGTH_S);
  return {
    durationS: Number(durationS.toFixed(2)),
    targetSamples: NB_MAX_SAMPLES,
    repeats: truncated ? 1 : repeats,
    truncated,
    activeFraction: Number(activeFraction.toFixed(3)),
    strategy: truncated ? TRUNCATION_MODE : PADDING_MODE,
  };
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
  { id: "bare", label: "Bare tag", template: "{label}", example: "dog barking" },
  {
    id: "sound-of",
    label: "Acoustic prefix",
    template: "a sound of {label}",
    example: "a sound of dog barking",
  },
  {
    id: "field-rec",
    label: "Field recording",
    template: "an outdoor field recording of {label}",
    example: "an outdoor field recording of dog barking",
  },
]);

export function applyPromptTemplate(labels, template) {
  const tpl = String(template || "{label}");
  return labels.map((label) => tpl.replaceAll("{label}", label));
}

// ── 4. Deterministic 48 kHz General-Acoustic Audio Synthesis & DSP ───────────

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

/** Synthesize energetic double-bark canine bursts with formant resonance @ 48 kHz. */
export function synthDogBark(durationSec = 4.0, sr = SAMPLE_RATE) {
  const n = Math.max(1, Math.round(durationSec * sr));
  const out = new Float32Array(n);
  const rng = mulberry32(48101);
  const barks = [0.25, 0.72, 1.65, 2.12, 3.05, 3.45];
  for (const start of barks) {
    const dur = 0.19;
    const s0 = Math.floor(start * sr);
    const s1 = Math.min(n, Math.floor((start + dur) * sr));
    let phase = 0;
    for (let i = s0; i < s1; i++) {
      const t = (i - s0) / sr;
      const frac = t / dur;
      const env = Math.min(1, t / 0.015) * Math.exp(-t * 14);
      const f0 = 260 + 180 * Math.sin(Math.PI * frac) - 95 * frac;
      phase += (2 * Math.PI * f0) / sr;
      let s = 0;
      for (let h = 1; h <= 8; h++) {
        const freq = f0 * h;
        const form1 = Math.exp(-(((freq - 780) / 210) ** 2));
        const form2 = 0.65 * Math.exp(-(((freq - 1450) / 320) ** 2));
        s += Math.sin(phase * h) * (form1 + form2) / Math.sqrt(h);
      }
      const growl = (rng() * 2 - 1) * 0.16 * Math.exp(-t * 10);
      out[i] += (s * 0.6 + growl) * env;
    }
  }
  return normalizePeak(out, 0.86);
}

/** Synthesize outdoor songbird FM chirps & trills @ 48 kHz. */
export function synthBirdsChirping(durationSec = 4.0, sr = SAMPLE_RATE) {
  const n = Math.max(1, Math.round(durationSec * sr));
  const out = new Float32Array(n);
  const chirps = [
    { start: 0.2, dur: 0.16, fStart: 2400, fEnd: 4800 },
    { start: 0.42, dur: 0.12, fStart: 3200, fEnd: 5400 },
    { start: 0.62, dur: 0.18, fStart: 4200, fEnd: 2900 },
    { start: 1.25, dur: 0.14, fStart: 2800, fEnd: 5100 },
    { start: 1.44, dur: 0.14, fStart: 3100, fEnd: 5300 },
    { start: 1.65, dur: 0.22, fStart: 3600, fEnd: 4600 },
    { start: 2.45, dur: 0.15, fStart: 2700, fEnd: 4900 },
    { start: 2.7, dur: 0.2, fStart: 4700, fEnd: 3100 },
    { start: 3.35, dur: 0.16, fStart: 2900, fEnd: 5200 },
  ];
  for (const c of chirps) {
    const s0 = Math.floor(c.start * sr);
    const s1 = Math.min(n, Math.floor((c.start + c.dur) * sr));
    let phase = 0;
    for (let i = s0; i < s1; i++) {
      const t = (i - s0) / sr;
      const frac = t / c.dur;
      const env = Math.sin(Math.PI * frac) ** 0.85;
      const vibrato = 1 + 0.04 * Math.sin(2 * Math.PI * 38 * t);
      const freq = (c.fStart + (c.fEnd - c.fStart) * frac) * vibrato;
      phase += (2 * Math.PI * freq) / sr;
      out[i] += (0.8 * Math.sin(phase) + 0.2 * Math.sin(2 * phase)) * env * 0.7;
    }
  }
  return normalizePeak(out, 0.82);
}

/** Synthesize steady idling combustion engine & exhaust rumble @ 48 kHz. */
export function synthEngineRumble(durationSec = 4.0, sr = SAMPLE_RATE) {
  const n = Math.max(1, Math.round(durationSec * sr));
  const out = new Float32Array(n);
  const rng = mulberry32(48209);
  const baseHz = 32;
  let phase = 0;
  let lp = 0;
  for (let i = 0; i < n; i++) {
    const t = i / sr;
    const rev = baseHz + 5 * Math.sin(2 * Math.PI * 0.45 * t);
    phase += (2 * Math.PI * rev) / sr;
    let harm = 0;
    for (let h = 1; h <= 7; h++) {
      harm += Math.sin(phase * h) / (h * 0.9);
    }
    const rawNoise = rng() * 2 - 1;
    lp = 0.82 * lp + 0.18 * rawNoise;
    const env = Math.min(1, t / 0.15) * Math.min(1, (durationSec - t) / 0.15);
    out[i] = (harm * 0.35 + lp * 0.45) * env;
  }
  return normalizePeak(out, 0.82);
}

/** Synthesize crisp rhythmic footsteps on hard pavement @ 48 kHz. */
export function synthFootsteps(durationSec = 4.0, sr = SAMPLE_RATE) {
  const n = Math.max(1, Math.round(durationSec * sr));
  const out = new Float32Array(n);
  const rng = mulberry32(48331);
  const stepPeriod = 0.54;
  for (let stepStart = 0.2; stepStart < durationSec - 0.15; stepStart += stepPeriod) {
    const s0 = Math.floor(stepStart * sr);
    const len = Math.min(n - s0, Math.floor(0.11 * sr));
    let lp = 0;
    for (let i = 0; i < len; i++) {
      const t = i / sr;
      const heel = Math.sin(2 * Math.PI * (125 - 60 * (t / 0.08)) * t) * Math.exp(-t * 48);
      const scuff = (rng() * 2 - 1) * Math.exp(-t * 36);
      lp = 0.65 * lp + 0.35 * scuff;
      out[s0 + i] += heel * 0.65 + lp * 0.55;
    }
  }
  return normalizePeak(out, 0.85);
}

/** Synthesize warm electric-piano chords @ 48 kHz. */
export function synthJazzPiano(durationSec = 4.5, sr = SAMPLE_RATE) {
  const n = Math.max(1, Math.round(durationSec * sr));
  const out = new Float32Array(n);
  const chords = [
    { start: 0.0, dur: 1.45, freqs: [146.83, 261.63, 329.63, 349.23, 440.0] },
    { start: 1.45, dur: 1.45, freqs: [196.0, 246.94, 329.63, 349.23, 440.0] },
    { start: 2.9, dur: 1.6, freqs: [130.81, 246.94, 293.66, 329.63, 392.0] },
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

/** Synthesize pure dual-tone / sine test signal @ 48 kHz for calibration & stress testing. */
export function synthTestTone(durationSec = 3.5, sr = SAMPLE_RATE) {
  const n = Math.max(1, Math.round(durationSec * sr));
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const t = i / sr;
    const env = Math.min(1, t / 0.04) * Math.min(1, (durationSec - t) / 0.04);
    out[i] = (0.65 * Math.sin(2 * Math.PI * 440 * t) + 0.35 * Math.sin(2 * Math.PI * 880 * t)) *
      env;
  }
  return normalizePeak(out, 0.78);
}

/** Synthesize formant-shaped voiced speech cadence @ 48 kHz. */
export function synthSpeechFormants(durationSec = 4.5, sr = SAMPLE_RATE) {
  const n = Math.max(1, Math.round(durationSec * sr));
  const out = new Float32Array(n);
  const rng = mulberry32(99103);
  const syllables = [
    { start: 0.2, dur: 0.28, f0: 138, f1: 720, f2: 1220, f3: 2550 },
    { start: 0.54, dur: 0.24, f0: 156, f1: 420, f2: 2100, f3: 2800 },
    { start: 0.84, dur: 0.34, f0: 148, f1: 540, f2: 1680, f3: 2480 },
    { start: 1.5, dur: 0.26, f0: 162, f1: 680, f2: 1180, f3: 2500 },
    { start: 1.82, dur: 0.32, f0: 145, f1: 380, f2: 920, f3: 2350 },
    { start: 2.2, dur: 0.28, f0: 132, f1: 580, f2: 1850, f3: 2620 },
    { start: 2.85, dur: 0.35, f0: 152, f1: 460, f2: 1980, f3: 2740 },
    { start: 3.3, dur: 0.38, f0: 130, f1: 480, f2: 1420, f3: 2420 },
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
      const breath = (rng() * 2 - 1) * (frac < 0.1 ? 0.14 : 0.02);
      out[i] += (sample * 0.42 + breath) * env;
    }
  }
  return normalizePeak(out, 0.8);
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
 * anti-aliasing low-pass kernel ([0.1, 0.2, 0.4, 0.2, 0.1]) for Stage 2 Whisper-Tiny.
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
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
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

// ── 5. Multi-Model Stage 1 CLAP Acoustic Triage -> Stage 2 Whisper ASR Gate ──

export const TRIAGE_LABELS = Object.freeze([
  "speech",
  "singing vocals",
  "rain & thunder",
  "siren alarm",
  "piano music",
  "quiet room tone",
]);

/**
 * Evaluate Stage 1 Larger-CLAP General zero-shot scores to decide whether Stage 2 Whisper-Tiny
 * ASR should transcribe speech (returns { routeToWhisper, speechScore, topLabel, reason }).
 */
export function evaluateAcousticTriage(rankedRows, speechThreshold = 0.45) {
  const rows = Array.isArray(rankedRows) ? rankedRows : [];
  if (!rows.length) {
    return {
      routeToWhisper: false,
      speechScore: 0,
      topLabel: "–",
      topProb: 0,
      reason: "No CLAP triage scores available.",
    };
  }
  const top = rows[0];
  let speechScore = 0;
  for (const r of rows) {
    const lbl = String(r.label || "").toLowerCase();
    if (/(speech|talking|voice|spoken|narration|vocal|singing|podcast)/.test(lbl)) {
      speechScore += r.score;
    }
  }
  const topIsSpeech = /(speech|talking|voice|spoken|narration|vocal|singing|podcast)/.test(
    String(top.label || "").toLowerCase(),
  );
  const routeToWhisper = topIsSpeech || speechScore >= speechThreshold;
  const reason = routeToWhisper
    ? `Speech/vocal probability ${(speechScore * 100).toFixed(1)}% >= ${
      (speechThreshold * 100).toFixed(0)
    }% triage gate — routing 16 kHz audio to Stage 2 Whisper-Tiny.`
    : `Acoustic scene classified as "${top.label}" (${(top.score * 100).toFixed(1)}%, speech sum ${
      (speechScore * 100).toFixed(1)
    }%) — Whisper ASR skipped to avoid non-speech hallucination.`;
  return {
    routeToWhisper,
    speechScore: Number(speechScore.toFixed(4)),
    topLabel: top.label,
    topProb: Number(top.score.toFixed(4)),
    reason,
  };
}

// ── 6. Curated Sample Presets & Label Taxonomies ─────────────────────────────

export const GENERAL_LABELS_DEFAULT = Object.freeze([
  "speech",
  "music",
  "dog barking",
  "rain & thunder",
  "engine",
  "footsteps",
  "birds chirping",
  "applause",
]);

export const AUDIO_SAMPLES = Object.freeze([
  {
    id: "jfk-speech",
    label: "JFK 1961 Address (Speech WAV)",
    shortLabel: "JFK Address",
    sourceType: "asset",
    relPath: "../whisper-speech-to-text/jfk.wav",
    maxSec: 10,
    credit:
      "John F. Kennedy inaugural address excerpt (20 Jan 1961) — Public Domain (17 U.S.C. § 105), mirrored via Xenova/transformers.js-docs.",
    expectedGroup: "speech",
    defaultLabels: [...GENERAL_LABELS_DEFAULT],
  },
  {
    id: "rain-storm",
    label: "Rain & Storm (CLAP WAV)",
    shortLabel: "Rain & Storm",
    sourceType: "asset",
    relPath: "../clap-zero-shot-audio/sample-rain.wav",
    maxSec: 10,
    credit: "Bundled environmental rain fixture (models/clap-zero-shot-audio/sample-rain.wav).",
    expectedGroup: "rain & thunder",
    defaultLabels: [...GENERAL_LABELS_DEFAULT],
  },
  {
    id: "emergency-siren",
    label: "Emergency Siren (CLAP WAV)",
    shortLabel: "Emergency Siren",
    sourceType: "asset",
    relPath: "../clap-zero-shot-audio/sample-siren.wav",
    maxSec: 10,
    credit: "Bundled urban siren fixture (models/clap-zero-shot-audio/sample-siren.wav).",
    expectedGroup: "emergency siren alarm",
    defaultLabels: [
      "emergency siren alarm",
      "speech",
      "music",
      "dog barking",
      "rain & thunder",
      "engine",
      "footsteps",
      "birds chirping",
    ],
  },
  {
    id: "cc-by-song",
    label: "The CC BY Song (Music + Vocals)",
    shortLabel: "The CC BY Song",
    sourceType: "asset",
    relPath: "../music-source-separation/song.mp3",
    maxSec: 10,
    credit:
      '"The CC BY Song" by loveshadow (additional lyrics by Victor Stone), CC BY 3.0 via ccMixter.',
    expectedGroup: "music",
    defaultLabels: [...GENERAL_LABELS_DEFAULT],
  },
  {
    id: "piano-chords",
    label: "Piano Chords (Basic Pitch WAV)",
    shortLabel: "Piano Chords",
    sourceType: "asset",
    relPath: "../basic-pitch-transcription/sample-chords.wav",
    maxSec: 10,
    credit:
      "Bundled polyphonic piano chords fixture (models/basic-pitch-transcription/sample-chords.wav).",
    expectedGroup: "music",
    defaultLabels: [...GENERAL_LABELS_DEFAULT],
  },
  {
    id: "acoustic-guitar",
    label: "Acoustic Guitar (Instrument WAV)",
    shortLabel: "Acoustic Guitar",
    sourceType: "asset",
    relPath: "../instrument-classification/guitar.wav",
    maxSec: 10,
    credit: "Bundled guitar fixture (models/instrument-classification/guitar.wav).",
    expectedGroup: "music",
    defaultLabels: [...GENERAL_LABELS_DEFAULT],
  },
  {
    id: "synth-dog-bark",
    label: "Synth: Dog Barking Bursts",
    shortLabel: "Dog Barking",
    sourceType: "synth",
    synthKind: "dog-bark",
    credit: "On-device deterministic Web Audio synthesis (48 kHz dual-formant canine bark bursts).",
    expectedGroup: "dog barking",
    defaultLabels: [...GENERAL_LABELS_DEFAULT],
  },
  {
    id: "synth-birds",
    label: "Synth: Songbirds Chirping",
    shortLabel: "Birds Chirping",
    sourceType: "synth",
    synthKind: "birds-chirping",
    credit: "On-device deterministic Web Audio synthesis (48 kHz FM songbird chirps & trills).",
    expectedGroup: "birds chirping",
    defaultLabels: [...GENERAL_LABELS_DEFAULT],
  },
  {
    id: "synth-engine",
    label: "Synth: Idling Engine Rumble",
    shortLabel: "Engine Rumble",
    sourceType: "synth",
    synthKind: "engine-rumble",
    credit: "On-device deterministic Web Audio synthesis (48 kHz 32 Hz harmonic combustion idle).",
    expectedGroup: "engine",
    defaultLabels: [...GENERAL_LABELS_DEFAULT],
  },
  {
    id: "synth-footsteps",
    label: "Synth: Pavement Footsteps",
    shortLabel: "Footsteps",
    sourceType: "synth",
    synthKind: "footsteps",
    credit:
      "On-device deterministic Web Audio synthesis (48 kHz rhythmic heel-scuff transient steps).",
    expectedGroup: "footsteps",
    defaultLabels: [...GENERAL_LABELS_DEFAULT],
  },
]);

export const MULTIMODEL_SAMPLES = Object.freeze([
  {
    ...AUDIO_SAMPLES[0],
    defaultLabels: [...TRIAGE_LABELS],
  },
  {
    ...AUDIO_SAMPLES[3],
    defaultLabels: [...TRIAGE_LABELS],
  },
  {
    ...AUDIO_SAMPLES[1],
    defaultLabels: [...TRIAGE_LABELS],
  },
  {
    ...AUDIO_SAMPLES[2],
    defaultLabels: [...TRIAGE_LABELS],
  },
]);

export const LABEL_TAXONOMIES = Object.freeze([
  {
    id: "general-8",
    label: "General Acoustic 8",
    labels: [...GENERAL_LABELS_DEFAULT],
  },
  {
    id: "urban-safety",
    label: "Urban & Safety Triage",
    labels: [
      "emergency siren alarm",
      "dog barking",
      "car engine idling",
      "human speech talking",
      "rainstorm wind",
      "footsteps walking",
      "glass breaking",
      "quiet silence",
    ],
  },
  {
    id: "nature-home",
    label: "Nature, Music & Home",
    labels: [
      "birds chirping outdoors",
      "rain and thunder",
      "solo piano music",
      "acoustic guitar singing",
      "applause and cheering",
      "human speech narration",
      "synthesized electronic tone",
      "quiet room tone",
    ],
  },
]);

export const WILD_DISTRACTORS = Object.freeze([
  "crowd cheering and applause in a stadium",
  "heavy distorted electric guitar solo",
  "industrial jackhammer construction noise",
  "quiet room tone with faint 60 Hz hum",
]);

export const SYNONYM_PAIRS = Object.freeze([
  {
    id: "speech-syn",
    label: "Speech phrasings",
    variants: [
      "speech",
      "a person speaking clearly",
      "spoken human voice recording",
      "public address speech",
    ],
  },
  {
    id: "rain-syn",
    label: "Weather phrasings",
    variants: [
      "rain & thunder",
      "heavy rainstorm falling outdoors",
      "rainwater splashing on pavement",
      "ambient rainfall",
    ],
  },
]);

export function synthesizeSampleByKind(kind, sr = SAMPLE_RATE) {
  switch (kind) {
    case "dog-bark":
      return synthDogBark(4.0, sr);
    case "birds-chirping":
      return synthBirdsChirping(4.0, sr);
    case "engine-rumble":
      return synthEngineRumble(4.0, sr);
    case "footsteps":
      return synthFootsteps(4.0, sr);
    case "jazz-piano":
      return synthJazzPiano(4.5, sr);
    case "test-tone":
      return synthTestTone(3.5, sr);
    case "speech-formants":
      return synthSpeechFormants(4.5, sr);
    default:
      return synthBirdsChirping(4.0, sr);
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

// ── 8. Wild Stress Synonym-Normalized Held Counter ───────────────────────────

export function normalizeWildStressLabel(label, kind) {
  const s = String(label ?? "").trim();
  if (kind === "synonym") {
    return s.replace(/^an outdoor field recording of\s+/i, "").trim();
  }
  return s;
}

export function countHeldProbes(rows) {
  if (!Array.isArray(rows) || rows.length === 0) return { held: 0, total: 0 };
  const baseNorm = normalizeWildStressLabel(rows[0].topLabel, rows[0].kind);
  const comparable = rows.filter((r) => r.kind !== "silence" && r.kind !== "tone");
  const held = comparable.filter(
    (r) => normalizeWildStressLabel(r.topLabel, r.kind) === baseNorm,
  ).length;
  return { held, total: comparable.length };
}
