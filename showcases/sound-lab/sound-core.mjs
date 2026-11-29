// Pure, browser-free DSP, procedural acoustic scene synthesizer, stem separator, STFT spectrogram,
// VAD/foley profiler, and OWASP-safe exporters for /showcases/sound-lab/ ("Sound Lab", foley.webai.show).
//
// Zero DOM or browser globals: runs identically in Node unit tests, Web Workers, and browsers.

export const STAGE1_UPSTREAM = "Xiaobin-Rong/gtcrn";
export const STAGE1_REPO = "bitsydarel/gtcrn-onnx";
export const STAGE1_TASK = "audio-to-audio";
export const STAGE1_RUNTIME = "onnxruntime-web";
export const STAGE1_DTYPE = "fp32";
export const STAGE1_SIZE_MB = 1;
export const STAGE1_ARTIFACT_MB = 0.54;
export const STAGE1_LICENSE = "Apache-2.0";
export const STAGE1_RATE = 16000;

export const STAGE2_UPSTREAM = "snakers4/silero-vad";
export const STAGE2_REPO = "onnx-community/silero-vad";
export const STAGE2_TASK = "voice-activity-detection";
export const STAGE2_RUNTIME = "onnxruntime-web";
export const STAGE2_DTYPE = "fp32";
export const STAGE2_SIZE_MB = 2;
export const STAGE2_ARTIFACT_MB = 2.2;
export const STAGE2_LICENSE = "MIT";
export const STAGE2_RATE = 16000;
export const VAD_FRAME_SAMPLES = 512;

export const STAGE3_UPSTREAM = "laion/clap-htsat-unfused";
export const STAGE3_REPO = "Xenova/clap-htsat-unfused";
export const STAGE3_TASK = "zero-shot-audio-classification";
export const STAGE3_RUNTIME = "transformers.js";
export const STAGE3_DTYPE = "q8";
export const STAGE3_SIZE_MB = 160;
export const STAGE3_LICENSE = "Apache-2.0";
export const STAGE3_RATE = 48000;

export const TOTAL_PACK_SIZE_MB = STAGE1_SIZE_MB + STAGE2_SIZE_MB + STAGE3_SIZE_MB;
export const MAX_DURATION_SEC = 20;
export const MAX_UPLOAD_BYTES = 25 * 1024 * 1024;
export const DEFAULT_VAD_THRESHOLD = 0.45;
export const DEFAULT_SLICE_WINDOW_SEC = 2.0;
export const DEFAULT_SLICE_HOP_SEC = 2.0;
export const MAX_TAGS = 12;
export const MIN_TAGS = 2;
export const MAX_TAG_LEN = 48;

export const DEFAULT_CLAP_TAGS = Object.freeze([
  "human speech",
  "keyboard typing",
  "rain on window",
  "coffee shop chatter",
  "dog barking",
  "siren alarm",
  "acoustic chime",
  "silence or room tone",
]);

export const TAG_VOCAB_PRESETS = Object.freeze([
  Object.freeze({
    id: "foley-studio",
    label: "Foley & Studio",
    tags: DEFAULT_CLAP_TAGS,
  }),
  Object.freeze({
    id: "urban-safety",
    label: "Urban & Safety",
    tags: Object.freeze([
      "human speech",
      "siren alarm",
      "dog barking",
      "car horn traffic",
      "rain on pavement",
      "footsteps walking",
    ]),
  }),
  Object.freeze({
    id: "office-cafe",
    label: "Office & Café",
    tags: Object.freeze([
      "human speech",
      "keyboard typing",
      "mouse clicks",
      "coffee shop chatter",
      "ceramic cup clink",
      "air conditioner hum",
    ]),
  }),
]);

export const SOUND_PRESETS = Object.freeze([
  Object.freeze({
    id: "desk-keystrokes",
    label: "Desk Voice + Keystrokes & Rain",
    badge: "8.0 s · Speech + Typing + Rain",
    description:
      "Formant-synthesized voiceover interleaved with tactile mechanical keyboard typing bursts and steady window rain ambience.",
    durationSec: 8.0,
    seed: 20261129,
    speechIntervals: Object.freeze([
      Object.freeze({ start: 0.45, end: 2.35, pitchHz: 132 }),
      Object.freeze({ start: 4.55, end: 6.75, pitchHz: 146 }),
    ]),
    foleyLayers: Object.freeze([
      Object.freeze({ kind: "rain", start: 0.0, end: 8.0, level: 0.14 }),
      Object.freeze({ kind: "keyboard", start: 2.45, end: 4.45, level: 0.38 }),
      Object.freeze({ kind: "keyboard", start: 6.85, end: 7.8, level: 0.34 }),
    ]),
    suggestedTags: DEFAULT_CLAP_TAGS,
  }),
  Object.freeze({
    id: "street-siren",
    label: "Field Report + Siren & Dog Bark",
    badge: "8.0 s · Speech + Siren + Bark",
    description:
      "Outdoor narration competing with a sweeping emergency siren in the first half and rhythmic dog barks in the second half.",
    durationSec: 8.0,
    seed: 44109,
    speechIntervals: Object.freeze([
      Object.freeze({ start: 0.4, end: 2.6, pitchHz: 158 }),
      Object.freeze({ start: 4.7, end: 6.9, pitchHz: 152 }),
    ]),
    foleyLayers: Object.freeze([
      Object.freeze({ kind: "siren", start: 1.6, end: 4.35, level: 0.28 }),
      Object.freeze({ kind: "bark", start: 5.5, end: 7.75, level: 0.36 }),
      Object.freeze({ kind: "rain", start: 0.0, end: 8.0, level: 0.06 }),
    ]),
    suggestedTags: Object.freeze([
      "human speech",
      "siren alarm",
      "dog barking",
      "rain on window",
      "keyboard typing",
      "coffee shop chatter",
    ]),
  }),
  Object.freeze({
    id: "cafe-chatter",
    label: "Espresso Bar + Clinks & Chatter",
    badge: "8.0 s · Speech + Café + Clinks",
    description:
      "Conversational speech phrases layered over warm café room murmur, ceramic cup clinks, and low HVAC hum.",
    durationSec: 8.0,
    seed: 88317,
    speechIntervals: Object.freeze([
      Object.freeze({ start: 0.5, end: 2.8, pitchHz: 124 }),
      Object.freeze({ start: 4.2, end: 6.8, pitchHz: 138 }),
    ]),
    foleyLayers: Object.freeze([
      Object.freeze({ kind: "chatter", start: 0.0, end: 8.0, level: 0.16 }),
      Object.freeze({ kind: "clink", start: 2.85, end: 4.15, level: 0.34 }),
      Object.freeze({ kind: "clink", start: 6.85, end: 7.75, level: 0.30 }),
    ]),
    suggestedTags: Object.freeze([
      "human speech",
      "coffee shop chatter",
      "acoustic chime",
      "keyboard typing",
      "rain on window",
      "silence or room tone",
    ]),
  }),
  Object.freeze({
    id: "studio-chime",
    label: "Dialogue + Rain & Acoustic Chime",
    badge: "8.0 s · Speech + Rain + Chime",
    description:
      "Clean voiced phrases framing a 2-second acoustic chime and rain interlude for testing stem isolation and timeline slicing.",
    durationSec: 8.0,
    seed: 55103,
    speechIntervals: Object.freeze([
      Object.freeze({ start: 0.35, end: 2.35, pitchHz: 168 }),
      Object.freeze({ start: 5.15, end: 7.45, pitchHz: 162 }),
    ]),
    foleyLayers: Object.freeze([
      Object.freeze({ kind: "rain", start: 2.3, end: 5.2, level: 0.22 }),
      Object.freeze({ kind: "chime", start: 2.75, end: 4.85, level: 0.30 }),
    ]),
    suggestedTags: Object.freeze([
      "human speech",
      "acoustic chime",
      "rain on window",
      "siren alarm",
      "keyboard typing",
      "silence or room tone",
    ]),
  }),
]);

export function getPresetById(id) {
  return SOUND_PRESETS.find((p) => p.id === id) || null;
}

export function clampNumber(value, min, max, fallback = min) {
  const n = Number(value);
  if (!Number.isFinite(n)) return fallback;
  return Math.max(min, Math.min(max, n));
}

export function formatTimeSec(sec) {
  const s = clampNumber(sec, 0, 86400, 0);
  const mins = Math.floor(s / 60);
  const rem = s - mins * 60;
  return `${String(mins).padStart(2, "0")}:${rem.toFixed(2).padStart(5, "0")}`;
}

export function computeRms(samples, start = 0, end = samples?.length || 0) {
  if (!samples || !samples.length) return 0;
  const lo = Math.max(0, Math.floor(start));
  const hi = Math.min(samples.length, Math.floor(end));
  if (hi <= lo) return 0;
  let sum = 0;
  for (let i = lo; i < hi; i++) {
    const v = samples[i];
    if (Number.isFinite(v)) sum += v * v;
  }
  return Math.sqrt(sum / (hi - lo));
}

export function countNonFinite(samples) {
  if (!samples || !samples.length) return 0;
  let bad = 0;
  for (let i = 0; i < samples.length; i++) {
    if (!Number.isFinite(samples[i])) bad += 1;
  }
  return bad;
}

export function rmsToDb(rms) {
  return 20 * Math.log10(Math.max(rms, 1e-7));
}

export function computeNoiseFloorDb(samples, sampleRate = STAGE1_RATE) {
  if (!samples || !samples.length) return -120;
  const frameLen = Math.max(16, Math.floor(sampleRate * 0.02));
  const nFrames = Math.floor(samples.length / frameLen);
  if (nFrames < 4) return rmsToDb(computeRms(samples));
  const energies = [];
  for (let f = 0; f < nFrames; f++) {
    let s = 0;
    const off = f * frameLen;
    for (let i = 0; i < frameLen; i++) {
      const v = samples[off + i];
      s += v * v;
    }
    energies.push(Math.sqrt(s / frameLen));
  }
  energies.sort((a, b) => a - b);
  const take = Math.max(1, Math.floor(nFrames * 0.1));
  let sum = 0;
  for (let i = 0; i < take; i++) sum += energies[i];
  return rmsToDb(sum / take);
}

/**
 * Deterministic linear resampling between arbitrary sample rates (e.g., 48 kHz <-> 16 kHz).
 */
export function resampleLinear(samples, fromRate, toRate) {
  if (!samples || !samples.length) return new Float32Array(0);
  if (fromRate === toRate) return Float32Array.from(samples);
  const ratio = fromRate / toRate;
  const outLen = Math.max(1, Math.round(samples.length / ratio));
  const out = new Float32Array(outLen);
  const last = samples.length - 1;
  for (let i = 0; i < outLen; i++) {
    const pos = i * ratio;
    const i0 = Math.min(last, Math.floor(pos));
    const i1 = Math.min(last, i0 + 1);
    const frac = pos - i0;
    const a = samples[i0] ?? 0;
    const b = samples[i1] ?? a;
    out[i] = a + (b - a) * frac;
  }
  return out;
}

// ── Deterministic Procedural Multi-Event Acoustic Synthesizer (Zero Bundled Audio) ───────────────

function makeRng(seed) {
  let s = (seed >>> 0) || 1;
  return () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

function applyBiquadBandpass(x, sampleRate, freqHz, q) {
  const out = new Float32Array(x.length);
  const w0 = (2 * Math.PI * clampNumber(freqHz, 40, sampleRate * 0.45, 500)) / sampleRate;
  const alpha = Math.sin(w0) / (2 * Math.max(0.5, q));
  const b0 = alpha;
  const b1 = 0;
  const b2 = -alpha;
  const a0 = 1 + alpha;
  const a1 = -2 * Math.cos(w0);
  const a2 = 1 - alpha;
  let x1 = 0, x2 = 0, y1 = 0, y2 = 0;
  for (let i = 0; i < x.length; i++) {
    const x0 = x[i];
    const y0 = (b0 * x0 + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2) / a0;
    x2 = x1;
    x1 = x0;
    y2 = y1;
    y1 = y0;
    out[i] = y0;
  }
  return out;
}

function synthesizeSpeechPhrases(length, sampleRate, speechIntervals, rng) {
  const out = new Float32Array(length);
  const vowelTargets = [
    [730, 1090, 2440], // /a/
    [530, 1840, 2480], // /e/
    [270, 2290, 3010], // /i/
    [570, 840, 2410], // /o/
    [440, 1020, 2240], // /u/
  ];

  for (const iv of speechIntervals || []) {
    const startIdx = Math.max(0, Math.floor(iv.start * sampleRate));
    const endIdx = Math.min(length, Math.floor(iv.end * sampleRate));
    const spanLen = endIdx - startIdx;
    if (spanLen <= 0) continue;

    const raw = new Float32Array(spanLen);
    const baseF0 = iv.pitchHz || 140;
    let phase = 0;
    for (let i = 0; i < spanLen; i++) {
      const t = i / sampleRate;
      const rel = i / spanLen;
      // Natural syllable modulation (~3.8 Hz) + gentle micro-pauses
      const sylGate = Math.max(0, Math.sin(2 * Math.PI * 3.8 * t + 0.35));
      const env = Math.pow(sylGate, 0.55) * Math.sin(Math.PI * rel);
      const f0 = baseF0 * (1 + 0.08 * Math.sin(2 * Math.PI * 1.4 * t) - 0.12 * rel);
      phase = (phase + f0 / sampleRate) % 1;
      // Glottal pulse harmonics (rich sawtooth-like harmonic stack up to ~3.8 kHz)
      let glottal = 0;
      for (let h = 1; h <= 10; h++) {
        glottal += Math.sin(2 * Math.PI * h * phase) / (h * 0.85);
      }
      const aspiration = (rng() * 2 - 1) * 0.12;
      raw[i] = (glottal * 0.25 + aspiration) * env;
    }

    // Mix three vowel-formant resonances so spectral envelope mirrors real vocal tract formants
    const vIdx = Math.floor(rng() * vowelTargets.length);
    const [f1, f2, f3] = vowelTargets[vIdx];
    const b1 = applyBiquadBandpass(raw, sampleRate, f1, 4.5);
    const b2 = applyBiquadBandpass(raw, sampleRate, f2, 6.0);
    const b3 = applyBiquadBandpass(raw, sampleRate, f3, 7.5);
    for (let i = 0; i < spanLen; i++) {
      out[startIdx + i] += b1[i] * 0.95 + b2[i] * 0.65 + b3[i] * 0.32;
    }
  }

  // Normalize speech track cleanly to ~0.16 RMS
  const r = computeRms(out);
  if (r > 1e-5) {
    const g = 0.16 / r;
    for (let i = 0; i < out.length; i++) out[i] = clampNumber(out[i] * g, -0.88, 0.88, 0);
  }
  return out;
}

function addFoleyLayer(out, sampleRate, layer, rng) {
  const startIdx = Math.max(0, Math.floor(layer.start * sampleRate));
  const endIdx = Math.min(out.length, Math.floor(layer.end * sampleRate));
  const len = endIdx - startIdx;
  if (len <= 0) return;

  const level = clampNumber(layer.level, 0.01, 0.8, 0.2);

  if (layer.kind === "rain") {
    // Pink-filtered rain noise + random micro-droplet taps
    let b0 = 0, b1 = 0, b2 = 0;
    const raw = new Float32Array(len);
    for (let i = 0; i < len; i++) {
      const w = rng() * 2 - 1;
      b0 = 0.997 * b0 + w * 0.03;
      b1 = 0.985 * b1 + w * 0.06;
      b2 = 0.92 * b2 + w * 0.14;
      const drop = rng() < 0.0022 ? (rng() * 2 - 1) * 0.9 : 0;
      raw[i] = (b0 + b1 + b2 + w * 0.18 + drop) * 0.55;
    }
    const r = computeRms(raw) || 1;
    const g = level / r;
    for (let i = 0; i < len; i++) {
      const fade = Math.min(1, i / (sampleRate * 0.05), (len - 1 - i) / (sampleRate * 0.05));
      out[startIdx + i] += raw[i] * g * fade;
    }
  } else if (layer.kind === "keyboard") {
    // Mechanical switch clicks: crisp 1.8-4.2 kHz damped bursts + 180 Hz keycap bottom-out thock
    let cursor = Math.floor(sampleRate * 0.06);
    while (cursor < len - Math.floor(sampleRate * 0.05)) {
      const clickDur = Math.floor(sampleRate * 0.032);
      const resFreq = 1900 + rng() * 2100;
      for (let j = 0; j < clickDur && cursor + j < len; j++) {
        const t = j / sampleRate;
        const envFast = Math.exp(-t * 170);
        const envThock = Math.exp(-t * 95);
        const sig = Math.sin(2 * Math.PI * resFreq * t) * envFast * 0.7 +
          Math.sin(2 * Math.PI * 195 * t) * envThock * 0.55 +
          (rng() * 2 - 1) * envFast * 0.45;
        out[startIdx + cursor + j] += sig * level;
      }
      const gapSec = 0.075 + rng() * 0.125;
      cursor += Math.floor(sampleRate * gapSec);
    }
  } else if (layer.kind === "siren") {
    // Dual-harmonic FM emergency siren sweep (680 Hz <-> 1340 Hz)
    let phase = 0;
    for (let i = 0; i < len; i++) {
      const t = i / sampleRate;
      const sweep = 0.5 - 0.5 * Math.cos(2 * Math.PI * 0.9 * t);
      const freq = 680 + sweep * 660;
      phase += (2 * Math.PI * freq) / sampleRate;
      const env = Math.min(1, i / (sampleRate * 0.15), (len - 1 - i) / (sampleRate * 0.2));
      const sig = Math.sin(phase) * 0.7 + Math.sin(phase * 2) * 0.25 + Math.sin(phase * 3) * 0.1;
      out[startIdx + i] += sig * level * env;
    }
  } else if (layer.kind === "bark") {
    // Double-bark bursts every ~0.85 s with downward formant pitch glide
    let cursor = Math.floor(sampleRate * 0.05);
    while (cursor < len - Math.floor(sampleRate * 0.22)) {
      const barkDur = Math.floor(sampleRate * 0.18);
      let phase = 0;
      for (let j = 0; j < barkDur && cursor + j < len; j++) {
        const t = j / sampleRate;
        const rel = j / barkDur;
        const freq = 420 - 190 * rel;
        phase += (2 * Math.PI * freq) / sampleRate;
        const env = Math.sin(Math.PI * rel) * Math.exp(-rel * 1.4);
        const harmonic = Math.sin(phase) * 0.55 + Math.sin(phase * 2.02) * 0.35 +
          Math.sin(phase * 3.1) * 0.2 + (rng() * 2 - 1) * 0.18;
        out[startIdx + cursor + j] += harmonic * env * level;
      }
      cursor += Math.floor(sampleRate * (rng() < 0.5 ? 0.28 : 0.72));
    }
  } else if (layer.kind === "chatter") {
    // Warm multi-voice ambient murmur + 60 Hz café equipment hum
    const murmur = new Float32Array(len);
    let lp = 0;
    for (let i = 0; i < len; i++) {
      const t = i / sampleRate;
      const mod = 0.65 + 0.35 * Math.sin(2 * Math.PI * 2.3 * t) * Math.cos(2 * Math.PI * 1.1 * t);
      lp = 0.94 * lp + (rng() * 2 - 1) * 0.06;
      murmur[i] = lp * mod + Math.sin(2 * Math.PI * 60 * t) * 0.08 +
        Math.sin(2 * Math.PI * 120 * t) * 0.04;
    }
    const r = computeRms(murmur) || 1;
    const g = level / r;
    for (let i = 0; i < len; i++) out[startIdx + i] += murmur[i] * g;
  } else if (layer.kind === "clink" || layer.kind === "chime") {
    const freqs = layer.kind === "clink" ? [2860, 4190, 5620] : [523.25, 659.25, 783.99, 1046.5];
    const step = layer.kind === "clink" ? 0.42 : 0.55;
    let cursor = Math.floor(sampleRate * 0.08);
    let idx = 0;
    while (cursor < len - Math.floor(sampleRate * 0.25)) {
      const f = freqs[idx % freqs.length];
      idx += 1;
      const decay = layer.kind === "clink" ? 16 : 4.2;
      const ringDur = Math.floor(sampleRate * (layer.kind === "clink" ? 0.32 : 0.95));
      for (let j = 0; j < ringDur && cursor + j < len; j++) {
        const t = j / sampleRate;
        const env = Math.exp(-t * decay) * Math.min(1, j / 48);
        const tone = Math.sin(2 * Math.PI * f * t) * 0.65 +
          Math.sin(2 * Math.PI * f * 2.01 * t) * 0.25;
        out[startIdx + cursor + j] += tone * env * level;
      }
      cursor += Math.floor(sampleRate * step);
    }
  }
}

/**
 * Deterministically synthesize a complete 48 kHz + 16 kHz multi-event acoustic scene from a preset.
 * Returns { mix48k, mix16k, speechRef16k, foleyRef16k, durationSec, sampleRate48: 48000, sampleRate16: 16000 }.
 */
export function synthesizeSceneAudio(presetOrId) {
  const preset = typeof presetOrId === "string"
    ? (getPresetById(presetOrId) || SOUND_PRESETS[0])
    : (presetOrId || SOUND_PRESETS[0]);
  const sr48 = STAGE3_RATE;
  const durationSec = clampNumber(preset.durationSec, 1, MAX_DURATION_SEC, 8.0);
  const n48 = Math.round(durationSec * sr48);
  const rng = makeRng(preset.seed || 20261129);

  const speech48k = synthesizeSpeechPhrases(n48, sr48, preset.speechIntervals, rng);
  const foley48k = new Float32Array(n48);
  for (const layer of preset.foleyLayers || []) {
    addFoleyLayer(foley48k, sr48, layer, rng);
  }

  const mix48k = new Float32Array(n48);
  let peak = 0;
  for (let i = 0; i < n48; i++) {
    const v = speech48k[i] + foley48k[i];
    mix48k[i] = v;
    const a = Math.abs(v);
    if (a > peak) peak = a;
  }
  if (peak > 0.94) {
    const norm = 0.94 / peak;
    for (let i = 0; i < n48; i++) {
      mix48k[i] *= norm;
      speech48k[i] *= norm;
      foley48k[i] *= norm;
    }
  }

  const mix16k = resampleLinear(mix48k, sr48, STAGE1_RATE);
  const speechRef16k = resampleLinear(speech48k, sr48, STAGE1_RATE);
  const foleyRef16k = resampleLinear(foley48k, sr48, STAGE1_RATE);

  return {
    presetId: preset.id,
    durationSec,
    sampleRate48: sr48,
    sampleRate16: STAGE1_RATE,
    mix48k,
    mix16k,
    speechRef16k,
    foleyRef16k,
  };
}

// ── Stem Separation & Acoustic Speech-Noise Profiling ──────────────────────────────────────────

/**
 * Derive isolated Speech stem (GTCRN output) and Residual Foley/Ambience stem via Float32 subtraction,
 * plus 48 kHz versions for zero-shot CLAP audition & classification.
 */
export function computeStemSeparation({ noisy16k, enhanced16k, original48k = null }) {
  const n16 = Math.min(noisy16k?.length || 0, enhanced16k?.length || 0);
  const speech16k = new Float32Array(n16);
  const residual16k = new Float32Array(n16);
  for (let i = 0; i < n16; i++) {
    const s = Number.isFinite(enhanced16k[i]) ? clampNumber(enhanced16k[i], -1, 1, 0) : 0;
    const n = Number.isFinite(noisy16k[i]) ? clampNumber(noisy16k[i], -1, 1, 0) : 0;
    speech16k[i] = s;
    residual16k[i] = clampNumber(n - s, -1, 1, 0);
  }

  const speechUp48 = resampleLinear(speech16k, STAGE1_RATE, STAGE3_RATE);
  let residual48k;
  if (original48k && original48k.length > 0) {
    const n48 = Math.min(original48k.length, speechUp48.length);
    residual48k = new Float32Array(n48);
    for (let i = 0; i < n48; i++) {
      const o = Number.isFinite(original48k[i]) ? original48k[i] : 0;
      residual48k[i] = clampNumber(o - speechUp48[i], -1, 1, 0);
    }
  } else {
    residual48k = resampleLinear(residual16k, STAGE1_RATE, STAGE3_RATE);
  }

  return {
    speech16k,
    residual16k,
    speech48k: speechUp48,
    residual48k,
  };
}

export function computeAcousticProfile({
  noisy16k,
  speech16k = null,
  residual16k = null,
  speechRef16k = null,
}) {
  const inputRms = computeRms(noisy16k);
  const inputDb = rmsToDb(inputRms);
  const noiseFloorRawDb = computeNoiseFloorDb(noisy16k, STAGE1_RATE);
  const nanRaw = countNonFinite(noisy16k);

  if (!speech16k || !speech16k.length) {
    return {
      separated: false,
      inputRms,
      inputDb,
      noiseFloorRawDb,
      speechRms: null,
      speechDb: null,
      residualRms: null,
      residualDb: null,
      noiseFloorSpeechDb: null,
      noiseFloorDropDb: null,
      speechToFoleyRatioDb: null,
      residualEnergySharePct: null,
      snrGainVsRefDb: null,
      nanCount: nanRaw,
    };
  }

  const res = residual16k ||
    computeStemSeparation({ noisy16k, enhanced16k: speech16k }).residual16k;
  const speechRms = computeRms(speech16k);
  const residualRms = computeRms(res);
  const speechDb = rmsToDb(speechRms);
  const residualDb = rmsToDb(residualRms);
  const noiseFloorSpeechDb = computeNoiseFloorDb(speech16k, STAGE1_RATE);
  const noiseFloorDropDb = noiseFloorRawDb - noiseFloorSpeechDb;
  const speechToFoleyRatioDb = 20 *
    Math.log10(Math.max(speechRms, 1e-6) / Math.max(residualRms, 1e-6));
  const inputSq = inputRms * inputRms;
  const resSq = residualRms * residualRms;
  const residualEnergySharePct = inputSq > 1e-10
    ? clampNumber((resSq / inputSq) * 100, 0, 100, 0)
    : 0;

  let snrGainVsRefDb = null;
  if (speechRef16k && speechRef16k.length > 0) {
    const n = Math.min(speechRef16k.length, noisy16k.length, speech16k.length);
    let sig = 0, errIn = 0, errOut = 0;
    for (let i = 0; i < n; i++) {
      const c = speechRef16k[i];
      sig += c * c;
      const di = noisy16k[i] - c;
      const do_ = speech16k[i] - c;
      errIn += di * di;
      errOut += do_ * do_;
    }
    const snrIn = 10 * Math.log10((sig || 1e-12) / (errIn || 1e-12));
    const snrOut = 10 * Math.log10((sig || 1e-12) / (errOut || 1e-12));
    snrGainVsRefDb = snrOut - snrIn;
  }

  return {
    separated: true,
    inputRms,
    inputDb,
    noiseFloorRawDb,
    speechRms,
    speechDb,
    residualRms,
    residualDb,
    noiseFloorSpeechDb,
    noiseFloorDropDb,
    speechToFoleyRatioDb,
    residualEnergySharePct,
    snrGainVsRefDb,
    nanCount: nanRaw + countNonFinite(speech16k) + countNonFinite(res),
  };
}

// ── Waveform Envelope & Real Radix-2 STFT Spectrogram ──────────────────────────────────────────

export function computeWaveformEnvelope(pcm, bins = 320) {
  const nBins = Math.max(8, Math.floor(bins));
  const min = new Float32Array(nBins);
  const max = new Float32Array(nBins);
  const rms = new Float32Array(nBins);
  if (!pcm || !pcm.length) return { bins: nBins, min, max, rms };

  const step = pcm.length / nBins;
  for (let b = 0; b < nBins; b++) {
    const start = Math.floor(b * step);
    const end = Math.max(start + 1, Math.min(pcm.length, Math.floor((b + 1) * step)));
    let lo = 1, hi = -1, sq = 0;
    for (let i = start; i < end; i++) {
      const v = pcm[i];
      if (v < lo) lo = v;
      if (v > hi) hi = v;
      sq += v * v;
    }
    min[b] = lo;
    max[b] = hi;
    rms[b] = Math.sqrt(sq / (end - start));
  }
  return { bins: nBins, min, max, rms };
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
    const ang = (-2 * Math.PI) / len;
    const wr = Math.cos(ang);
    const wi = Math.sin(ang);
    const half = len >> 1;
    for (let i = 0; i < n; i += len) {
      let cr = 1, ci = 0;
      for (let k = 0; k < half; k++) {
        const a = i + k;
        const b = a + half;
        const vr = re[b] * cr - im[b] * ci;
        const vi = re[b] * ci + im[b] * cr;
        re[b] = re[a] - vr;
        im[b] = im[a] - vi;
        re[a] += vr;
        im[a] += vi;
        const ncr = cr * wr - ci * wi;
        ci = cr * wi + ci * wr;
        cr = ncr;
      }
    }
  }
}

/**
 * Compute a real radix-2 STFT log-magnitude spectrogram for canvas rendering (no worker round-trip required).
 */
export function computeStftSpectrogram(
  pcm,
  sampleRate = STAGE1_RATE,
  { fftSize = 512, maxFrames = 220 } = {},
) {
  const nFft = fftSize;
  const nBins = (nFft >> 1) + 1;
  if (!pcm || pcm.length < nFft) {
    return {
      data: new Float32Array(0),
      frames: 0,
      bins: nBins,
      minDb: -90,
      maxDb: -10,
      nyquistHz: sampleRate / 2,
    };
  }
  const frames = Math.max(
    1,
    Math.min(maxFrames, Math.floor((pcm.length - nFft) / (nFft >> 1)) + 1),
  );
  const hop = frames > 1 ? Math.max(1, Math.floor((pcm.length - nFft) / (frames - 1))) : nFft >> 1;
  const win = new Float32Array(nFft);
  for (let i = 0; i < nFft; i++) win[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (nFft - 1));

  const data = new Float32Array(frames * nBins);
  const re = new Float32Array(nFft);
  const im = new Float32Array(nFft);
  let minDb = Infinity;
  let maxDb = -Infinity;

  for (let f = 0; f < frames; f++) {
    const off = f * hop;
    re.fill(0);
    im.fill(0);
    for (let i = 0; i < nFft; i++) {
      re[i] = (pcm[off + i] ?? 0) * win[i];
    }
    fftInPlace(re, im);
    for (let k = 0; k < nBins; k++) {
      const mag = Math.sqrt(re[k] * re[k] + im[k] * im[k]) / (nFft * 0.5);
      const db = clampNumber(20 * Math.log10(Math.max(mag, 1e-5)), -96, 0, -96);
      data[f * nBins + k] = db;
      if (db < minDb) minDb = db;
      if (db > maxDb) maxDb = db;
    }
  }
  if (!Number.isFinite(minDb)) minDb = -90;
  if (!Number.isFinite(maxDb) || maxDb <= minDb + 4) maxDb = minDb + 40;
  return { data, frames, bins: nBins, minDb, maxDb, nyquistHz: sampleRate / 2 };
}

// ── Silero VAD Regions & Timeline Slicing ──────────────────────────────────────────────────────

export function deriveVadRegions(
  probs,
  frameSec = VAD_FRAME_SAMPLES / STAGE2_RATE,
  {
    threshold = DEFAULT_VAD_THRESHOLD,
    minSpeechMs = 200,
    minSilenceMs = 150,
    padMs = 30,
    durationSec = null,
  } = {},
) {
  const n = probs?.length || 0;
  const dur = durationSec != null ? durationSec : n * frameSec;
  if (!n || dur <= 0) {
    return {
      speechRegions: [],
      foleyRegions: dur > 0 ? [{ start: 0, end: dur }] : [],
      speechRatio: 0,
      speechSec: 0,
      gapSec: dur,
    };
  }

  const onT = clampNumber(threshold, 0.1, 0.95, DEFAULT_VAD_THRESHOLD);
  const offT = Math.max(0.1, onT - 0.15);
  const minSpeech = minSpeechMs / 1000;
  const minSilence = minSilenceMs / 1000;
  const pad = padMs / 1000;

  const raw = [];
  let inSpeech = false;
  let start = 0;
  let silenceRun = 0;
  for (let i = 0; i < n; i++) {
    const t = i * frameSec;
    if (!inSpeech) {
      if (probs[i] >= onT) {
        inSpeech = true;
        start = t;
        silenceRun = 0;
      }
    } else if (probs[i] < offT) {
      silenceRun += frameSec;
      if (silenceRun >= minSilence) {
        const end = Math.max(start, t - silenceRun + frameSec);
        if (end - start >= minSpeech) raw.push({ start, end });
        inSpeech = false;
        silenceRun = 0;
      }
    } else {
      silenceRun = 0;
    }
  }
  if (inSpeech) {
    const end = n * frameSec;
    if (end - start >= minSpeech) raw.push({ start, end });
  }

  const speechRegions = [];
  for (const r of raw) {
    const s = Math.max(0, r.start - pad);
    const e = Math.min(dur, r.end + pad);
    const prev = speechRegions[speechRegions.length - 1];
    if (prev && s <= prev.end + 0.05) prev.end = Math.max(prev.end, e);
    else speechRegions.push({ start: s, end: e });
  }

  const foleyRegions = [];
  let cursor = 0;
  for (const s of speechRegions) {
    if (s.start - cursor >= 0.25) foleyRegions.push({ start: cursor, end: s.start });
    cursor = Math.max(cursor, s.end);
  }
  if (dur - cursor >= 0.25) foleyRegions.push({ start: cursor, end: dur });

  const speechSec = speechRegions.reduce((acc, s) => acc + (s.end - s.start), 0);
  return {
    speechRegions,
    foleyRegions,
    speechRatio: dur > 0 ? clampNumber(speechSec / dur, 0, 1, 0) : 0,
    speechSec,
    gapSec: Math.max(0, dur - speechSec),
  };
}

export function speechOverlapRatio(startSec, endSec, speechRegions = []) {
  const dur = Math.max(0, endSec - startSec);
  if (dur <= 0 || !speechRegions.length) return 0;
  let overlap = 0;
  for (const s of speechRegions) {
    const lo = Math.max(startSec, s.start);
    const hi = Math.min(endSec, s.end);
    if (hi > lo) overlap += hi - lo;
  }
  return clampNumber(overlap / dur, 0, 1, 0);
}

export function buildTimelineSlices(
  durationSec,
  { windowSec = DEFAULT_SLICE_WINDOW_SEC, hopSec = DEFAULT_SLICE_HOP_SEC, minTailSec = 0.65 } = {},
) {
  const dur = Math.max(0, Number(durationSec) || 0);
  if (dur <= 0) return [];
  const win = clampNumber(windowSec, 0.5, 10, DEFAULT_SLICE_WINDOW_SEC);
  const hop = clampNumber(hopSec, 0.5, 10, DEFAULT_SLICE_HOP_SEC);
  if (dur <= win + 0.15) {
    return [{ id: "slice-1", index: 1, start: 0, end: dur }];
  }

  const slices = [];
  let t = 0;
  let idx = 1;
  while (t < dur - 0.05) {
    const end = Math.min(dur, t + win);
    if (end - t >= minTailSec || slices.length === 0) {
      slices.push({
        id: `slice-${idx}`,
        index: idx,
        start: Number(t.toFixed(3)),
        end: Number(end.toFixed(3)),
      });
      idx += 1;
    }
    if (end >= dur - 0.01) break;
    t += hop;
  }
  return slices;
}

export function clampSelectionRange(startSec, endSec, durationSec, minWidthSec = 0.25) {
  const dur = Math.max(minWidthSec, Number(durationSec) || minWidthSec);
  let a = clampNumber(Math.min(startSec, endSec), 0, dur, 0);
  let b = clampNumber(Math.max(startSec, endSec), 0, dur, dur);
  if (b - a < minWidthSec) {
    b = Math.min(dur, a + minWidthSec);
    if (b - a < minWidthSec) a = Math.max(0, b - minWidthSec);
  }
  return {
    start: Number(a.toFixed(3)),
    end: Number(b.toFixed(3)),
  };
}

export function sliceAudioForWindow(pcm, sampleRate, startSec, endSec, fadeMs = 5) {
  if (!pcm || !pcm.length) return new Float32Array(0);
  const sIdx = Math.max(0, Math.floor(startSec * sampleRate));
  const eIdx = Math.min(pcm.length, Math.max(sIdx + 1, Math.ceil(endSec * sampleRate)));
  const out = pcm.slice(sIdx, eIdx);
  const fade = Math.min(Math.floor((fadeMs / 1000) * sampleRate), Math.floor(out.length / 6));
  for (let i = 0; i < fade; i++) {
    const w = 0.5 * (1 - Math.cos((Math.PI * i) / fade));
    out[i] = i === 0 ? 0 : out[i] * w;
    const tail = out.length - 1 - i;
    out[tail] = i === 0 ? 0 : out[tail] * w;
  }
  return out;
}

// ── Zero-Shot Tag Normalization & CLAP Score Ranking ───────────────────────────────────────────

export function normalizeEventTags(input) {
  const rawList = Array.isArray(input) ? input : String(input || "").split(/[\n,]+/);
  const seen = new Set();
  const tags = [];
  for (const item of rawList) {
    const cleaned = String(item || "")
      .replace(/[\u0000-\u001f\u007f]/g, " ")
      .replace(/\s+/g, " ")
      .trim()
      .slice(0, MAX_TAG_LEN);
    if (!cleaned) continue;
    const key = cleaned.toLowerCase();
    if (seen.has(key)) continue;
    seen.add(key);
    tags.push(cleaned);
    if (tags.length >= MAX_TAGS) break;
  }
  return tags;
}

export function rankClapScores(clapResult) {
  const labels = Array.isArray(clapResult?.labels) ? clapResult.labels : [];
  const probs = Array.isArray(clapResult?.probs) ? clapResult.probs : [];
  const logits = Array.isArray(clapResult?.logits) ? clapResult.logits : [];
  const cosines = Array.isArray(clapResult?.cosines) ? clapResult.cosines : [];

  const rows = labels.map((label, i) => ({
    label: String(label),
    prob: Number.isFinite(probs[i]) ? probs[i] : 0,
    logit: Number.isFinite(logits[i]) ? logits[i] : 0,
    cosine: Number.isFinite(cosines[i]) ? cosines[i] : 0,
  }));
  rows.sort((a, b) => b.prob - a.prob);
  return rows;
}

// ── WAV 16-bit PCM Encoder & OWASP-Safe Exports ────────────────────────────────────────────────

export function encodeWav16BitMono(samples, sampleRate = STAGE1_RATE) {
  const n = samples?.length || 0;
  const buf = new ArrayBuffer(44 + n * 2);
  const dv = new DataView(buf);
  const writeStr = (off, str) => {
    for (let i = 0; i < str.length; i++) dv.setUint8(off + i, str.charCodeAt(i));
  };
  writeStr(0, "RIFF");
  dv.setUint32(4, 36 + n * 2, true);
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
  dv.setUint32(40, n * 2, true);
  let off = 44;
  for (let i = 0; i < n; i++) {
    const v = Number.isFinite(samples[i]) ? clampNumber(samples[i], -1, 1, 0) : 0;
    dv.setInt16(off, v < 0 ? v * 0x8000 : v * 0x7fff, true);
    off += 2;
  }
  return new Uint8Array(buf);
}

/**
 * OWASP formula-injection neutralization + RFC 4180 CSV quoting.
 * Checks formula starters (=, +, -, @, \t, \r, \n) even after leading whitespace.
 */
export function escapeCsvCell(value) {
  const raw = String(value ?? "");
  const trimmedStart = raw.replace(/^[ ]+/, "");
  const needsFormulaGuard = /^[=+\-@\t\r\n]/.test(raw) || /^[=+\-@\t\r\n]/.test(trimmedStart);
  const safe = needsFormulaGuard ? `'${raw}` : raw;
  if (/[",\r\n]/.test(safe)) {
    return `"${safe.replace(/"/g, '""')}"`;
  }
  return safe;
}

export const EXPORT_CSV_COLUMNS = Object.freeze([
  "Slice",
  "Start_Sec",
  "End_Sec",
  "Duration_Sec",
  "Stem",
  "VAD_Speech_Pct",
  "Top_Event",
  "Top_Prob_Pct",
  "Top_Cosine",
  "Runner_Up",
  "Runner_Up_Pct",
  "All_Scores",
]);

export function formatCueLedgerCsv(rows = []) {
  const lines = [EXPORT_CSV_COLUMNS.join(",")];
  for (const r of rows || []) {
    const ranked = Array.isArray(r.ranked) ? r.ranked : [];
    const top = ranked[0] ||
      { label: r.topEvent || "", prob: r.topProb || 0, cosine: r.topCosine || 0 };
    const runner = ranked[1] || { label: r.runnerUp || "", prob: r.runnerUpProb || 0 };
    const allSummary = ranked
      .map((x) => `${x.label}: ${(x.prob * 100).toFixed(1)}%`)
      .join(" | ");
    lines.push(
      [
        escapeCsvCell(r.label || `Slice ${r.index ?? 1}`),
        escapeCsvCell(Number(r.start ?? 0).toFixed(3)),
        escapeCsvCell(Number(r.end ?? 0).toFixed(3)),
        escapeCsvCell(Number((r.end ?? 0) - (r.start ?? 0)).toFixed(3)),
        escapeCsvCell(r.stem || "mix"),
        escapeCsvCell(Math.round((r.vadSpeechRatio ?? 0) * 100)),
        escapeCsvCell(top.label),
        escapeCsvCell((top.prob * 100).toFixed(1)),
        escapeCsvCell((top.cosine ?? 0).toFixed(4)),
        escapeCsvCell(runner.label),
        escapeCsvCell((runner.prob * 100).toFixed(1)),
        escapeCsvCell(allSummary),
      ].join(","),
    );
  }
  return `${lines.join("\r\n")}\r\n`;
}

export function formatAudacityLabelTrack(rows = []) {
  const lines = [];
  for (const r of rows || []) {
    const start = Number(r.start ?? 0).toFixed(6);
    const end = Number(r.end ?? 0).toFixed(6);
    const rawLabel = `${r.topEvent || "event"} [${((r.topProb ?? 0) * 100).toFixed(0)}%] (${
      r.stem || "mix"
    })`;
    const clean = rawLabel.replace(/[\t\r\n]+/g, " ").trim();
    lines.push(`${start}\t${end}\t${clean}`);
  }
  return `${lines.join("\n")}${lines.length ? "\n" : ""}`;
}

function formatSrtTime(sec) {
  const totalMs = Math.max(0, Math.round(sec * 1000));
  const ms = totalMs % 1000;
  const s = Math.floor(totalMs / 1000) % 60;
  const m = Math.floor(totalMs / 60000) % 60;
  const h = Math.floor(totalMs / 3600000);
  return `${String(h).padStart(2, "0")}:${String(m).padStart(2, "0")}:${
    String(s).padStart(2, "0")
  },${String(ms).padStart(3, "0")}`;
}

export function formatEventSrt(rows = []) {
  const blocks = [];
  (rows || []).forEach((r, idx) => {
    const start = formatSrtTime(r.start ?? 0);
    const end = formatSrtTime(Math.max((r.start ?? 0) + 0.1, r.end ?? 0));
    const speechPct = Math.round((r.vadSpeechRatio ?? 0) * 100);
    const line1 = `[${r.topEvent || "sound event"} · ${((r.topProb ?? 0) * 100).toFixed(0)}%]`;
    const line2 = `Stem: ${r.stem || "mix"} | Speech activity: ${speechPct}%`;
    blocks.push(`${idx + 1}\n${start} --> ${end}\n${line1}\n${line2}`);
  });
  return blocks.join("\n\n") + (blocks.length ? "\n" : "");
}

/**
 * JSON telemetry snapshot using `upstreamModel:` strictly (never bare `model:` key).
 */
export function formatSoundLabJson({
  sourceTitle = "Sound Lab Session",
  presetId = null,
  durationSec = 0,
  tags = [],
  vadThreshold = DEFAULT_VAD_THRESHOLD,
  acousticProfile = null,
  vadSummary = null,
  stemComparisons = null,
  timelineEvents = [],
  selectionResult = null,
  timings = {},
  stageInfo = {},
} = {}) {
  const payload = {
    schema: "webai.sound-lab.v1",
    exportedAt: new Date().toISOString(),
    sourceTitle,
    presetId,
    durationSec: Number(Number(durationSec || 0).toFixed(3)),
    vadThreshold,
    tags: [...(tags || [])],
    pipeline: {
      stage1: {
        role: "speech-denoiser-and-residual-separator",
        upstreamModel: STAGE1_UPSTREAM,
        onnxRepo: STAGE1_REPO,
        task: STAGE1_TASK,
        runtime: STAGE1_RUNTIME,
        dtype: STAGE1_DTYPE,
        sizeMB: STAGE1_SIZE_MB,
        license: STAGE1_LICENSE,
        device: stageInfo?.stage1?.device || "wasm",
        latencyMs: timings?.stage1Ms ?? null,
      },
      stage2: {
        role: "voice-activity-detector",
        upstreamModel: STAGE2_UPSTREAM,
        onnxRepo: STAGE2_REPO,
        task: STAGE2_TASK,
        runtime: STAGE2_RUNTIME,
        dtype: STAGE2_DTYPE,
        sizeMB: STAGE2_SIZE_MB,
        license: STAGE2_LICENSE,
        device: stageInfo?.stage2?.device || "wasm",
        latencyMs: timings?.stage2Ms ?? null,
      },
      stage3: {
        role: "zero-shot-audio-event-classifier",
        upstreamModel: STAGE3_UPSTREAM,
        onnxRepo: STAGE3_REPO,
        task: STAGE3_TASK,
        runtime: STAGE3_RUNTIME,
        dtype: STAGE3_DTYPE,
        sizeMB: STAGE3_SIZE_MB,
        license: STAGE3_LICENSE,
        device: stageInfo?.stage3?.device || "wasm",
        latencyMs: timings?.stage3Ms ?? null,
      },
    },
    acousticProfile,
    vadSummary,
    stemComparisons,
    selectionResult,
    timelineEvents,
  };
  return `${JSON.stringify(payload, null, 2)}\n`;
}
