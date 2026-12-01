// Pure, zero-DOM DSP, Whisper 8s Slaney log-mel feature extraction, WAV I/O,
// Pipecat Voice Reader calibration/RCS helpers, duration-sweep summaries,
// customer-call audit triage, 5-condition acoustic stress DSP, OWASP formula-safe
// CSV/JSON export, and 3-stage Silero VAD -> Voice Reader -> Moonshine Tiny fusion
// for models/voice-reader/.

export const HF_MODEL_ID = "pipecat-ai/voice-reader";
export const MODEL_REVISION = "268fea4e14ce57410f033f75f8026060e5cc3419";
export const MODEL_BASE_MODEL = "laion/whisper-tiny-base-emotion-voice-burst";
export const MODEL_VARIANT = "rc6-tiny";
export const MODEL_LICENSE = "bsd-2-clause";
export const MODEL_DTYPE = "fp32";
export const MODEL_RUNTIME = "onnxruntime-web";
export const MODEL_FILE = "voice-reader-tiny/model.onnx";
export const MODEL_SHA256 = "9c9f724faca010184af8eaee1b779aae6d3f239f0c378e60c4c616e2e80d0e19";
export const MODEL_SIZE_BYTES = 53_375_285;
export const MODEL_SIZE_MB = 53.38;
export const CATALOG_SIZE_MB = 53.4;
export const INT8_MODEL_FILE = "voice-reader-tiny/model.int8.onnx";
export const INT8_SIZE_BYTES = 14_150_616;
export const INT8_SIZE_MB = 14.15;

export const SAMPLE_RATE = 16000;
export const WINDOW_MAX_SEC = 8.0;
export const WINDOW_MAX_SAMPLES = Math.round(WINDOW_MAX_SEC * SAMPLE_RATE); // 128,000
export const MEL_N_FFT = 400;
export const MEL_HOP = 160;
export const MEL_N_MELS = 80;
export const MEL_FRAMES_FULL = 800;
export const READ_SECS = Object.freeze([4.0, 6.0, 8.0]);
export const READ_FRAMES = Object.freeze([400, 600, 800]);

export const TONE_LABELS = Object.freeze(["positive", "neutral", "sad", "frustrated"]);
export const OUTPUT_NAMES = Object.freeze([
  "tone",
  "sarcasm",
  "laughter",
  "sad",
  "upset",
  "arousal",
  "speech_rate",
]);

// Verified in-graph calibration parameters from voice-reader-tiny/config.json
export const SARCASM_THRESHOLD = 0.06787968330793281;
export const IN_GRAPH_CALIBRATION = Object.freeze({
  toneTemperature: 0.8544074839361352,
  toneBias: Object.freeze({ positive: 0.0, neutral: 0.0, sad: 0.5, frustrated: 0.5 }),
  sarcasmPlatt: Object.freeze({ a: 1.7371845419735623, b: 0.10459042487577375 }),
  laughterPlatt: Object.freeze({ a: 0.8887728966381938, b: 0.15142077705437346 }),
  parityVsInt8MaxAbsDiff: 1.3162388168286299e-7,
});

// Multi-model companion stage specs (reused existing workers — zero duplicate weights)
export const SILERO_MODEL_ID = "onnx-community/silero-vad";
export const SILERO_LICENSE = "mit";
export const SILERO_DTYPE = "fp32";
export const SILERO_SIZE_BYTES = 2_243_022;
export const SILERO_SIZE_MB = 2.2;

export const MOONSHINE_MODEL_ID = "onnx-community/moonshine-tiny-ONNX";
export const MOONSHINE_LICENSE = "mit";
export const MOONSHINE_DTYPE = "q8";
export const MOONSHINE_SIZE_BYTES = 28_180_947;
export const MOONSHINE_SIZE_MB = 28.2;

export const COMBINED_PACK_SIZE_MB = Number(
  (SILERO_SIZE_MB + CATALOG_SIZE_MB + MOONSHINE_SIZE_MB).toFixed(1),
); // 83.8 MB

export const MAX_UPLOAD_BYTES = 24 * 1024 * 1024;
export const MAX_CLIP_DURATION_SEC = 45;
export const MAX_MIC_DURATION_SEC = 16;

// Reuses ONLY existing ledgered repository WAV fixtures (zero new binary audio files committed).
export const LEDGERED_AUDIO_CLIPS = Object.freeze({
  jfk: Object.freeze({
    id: "jfk",
    relativePath: "../whisper-speech-to-text/jfk.wav",
    attribution:
      "John F. Kennedy inaugural address (20 Jan 1961 · Public domain U.S. government work via models/whisper-speech-to-text/jfk.wav)",
  }),
  libri: Object.freeze({
    id: "libri",
    relativePath: "../whisper-speech-to-text/libri-61-70968-0000-16k-mono.wav",
    attribution:
      "LibriSpeech test-clean 61-70968-0000 (Paul-Gabriel Wiener; Panayotov et al., OpenSLR SLR12 · CC BY 4.0 via models/whisper-speech-to-text/)",
  }),
  wales: Object.freeze({
    id: "wales",
    relativePath: "../korean-xlsr-asr/sample-en.wav",
    attribution:
      "Jimmy Wales spoken English sample (Wikimedia Commons Jimmy_Wales_voice.ogg · CC0 via models/korean-xlsr-asr/sample-en.wav)",
  }),
});

export const PRESET_CLIPS = Object.freeze([
  Object.freeze({
    id: "jfk-keynote",
    label: "Keynote Rhetoric (JFK · 11.0 s)",
    shortLabel: "JFK Keynote Rhetoric",
    style: "expressive",
    kind: "ledgered",
    clipKey: "jfk",
    speedRate: 1.0,
    note: "High-energy public address shifting from forceful framing to surging cadence.",
  }),
  Object.freeze({
    id: "wales-intro",
    label: "Conversational Intro (Wales · 9.5 s)",
    shortLabel: "Jimmy Wales Intro",
    style: "warm",
    kind: "ledgered",
    clipKey: "wales",
    speedRate: 1.0,
    note: "Natural conversational delivery with calm phrasing and measured pauses.",
  }),
  Object.freeze({
    id: "libri-neutral",
    label: "Studio Neutral (LibriSpeech · 4.9 s)",
    shortLabel: "LibriSpeech Neutral",
    style: "neutral",
    kind: "ledgered",
    clipKey: "libri",
    speedRate: 1.0,
    note: "Calm, flat studio narration ideal as a neutral low-arousal baseline.",
  }),
  Object.freeze({
    id: "libri-rushed",
    label: "Rushed Tension Drill (1.25× · 3.9 s)",
    shortLabel: "Rushed 1.25× Drill",
    style: "expressive",
    kind: "ledgered",
    clipKey: "libri",
    speedRate: 1.25,
    note: "Client-side 1.25× accelerated speech demonstrating rising vocal tension and syllable rate.",
  }),
  Object.freeze({
    id: "procedural-expressive",
    label: "Expressive Formant Probe (4.6 s)",
    shortLabel: "Expressive Formant Probe",
    style: "expressive",
    kind: "procedural-expressive",
    clipKey: null,
    speedRate: 1.0,
    note: "Deterministic high-variance F0 vocal-formant cadence synthesized in memory.",
  }),
  Object.freeze({
    id: "procedural-monotone",
    label: "Calm Monotone Probe (4.2 s)",
    shortLabel: "Calm Monotone Probe",
    style: "neutral",
    kind: "procedural-monotone",
    clipKey: null,
    speedRate: 1.0,
    note: "Deterministic flat-pitch formant cadence synthesized in memory for neutral baseline probing.",
  }),
]);

export const DURATION_SWEEP_SECS = Object.freeze([2.0, 4.0, 6.0, 8.0]);

export const STRESS_CONDITIONS = Object.freeze([
  Object.freeze({
    id: "clean",
    label: "Clean Baseline",
    shortLabel: "Clean",
    detail: "Unperturbed 16 kHz mono speech",
    perturbed: false,
  }),
  Object.freeze({
    id: "cafe-noise",
    label: "Café Noise (+6 dB SNR)",
    shortLabel: "+6 dB Café",
    detail: "Pink/babble-shaped background café noise mixed at target SNR",
    perturbed: true,
  }),
  Object.freeze({
    id: "pitch-shift",
    label: "Pitch Shift (+3 st)",
    shortLabel: "Pitch Shift",
    detail: "Duration-preserving overlap-add pitch shift",
    perturbed: true,
  }),
  Object.freeze({
    id: "time-stretch",
    label: "Time-Stretch (0.8× / 1.25×)",
    shortLabel: "Time-Stretch",
    detail: "Pitch-preserving OLA speaking-rate stretch",
    perturbed: true,
  }),
  Object.freeze({
    id: "phone-bandpass",
    label: "Phone Bandpass (300–3400 Hz)",
    shortLabel: "Phone Band",
    detail: "Narrowband PSTN telephony filter + soft limiter",
    perturbed: true,
  }),
  Object.freeze({
    id: "gain-attenuation",
    label: "Gain Attenuation (-18 dB)",
    shortLabel: "Gain -18 dB",
    detail: "Attenuated mic level + realistic -68 dBFS noise floor",
    perturbed: true,
  }),
]);

export const STARTER_AUDIT_CALLS = Object.freeze([
  Object.freeze({
    id: "CALL-101",
    label: "Executive Escalation Opening (JFK 0–4 s)",
    sourceKind: "slice",
    clipKey: "jfk",
    startSec: 0.0,
    endSec: 4.0,
    speedRate: 1.0,
    channel: "Support Escalation",
  }),
  Object.freeze({
    id: "CALL-102",
    label: "Keynote Climax Segment (JFK 4–11 s)",
    sourceKind: "slice",
    clipKey: "jfk",
    startSec: 4.0,
    endSec: 11.0,
    speedRate: 1.0,
    channel: "Townhall QA",
  }),
  Object.freeze({
    id: "CALL-103",
    label: "Warm Onboarding Welcome (Wales 0–5 s)",
    sourceKind: "slice",
    clipKey: "wales",
    startSec: 0.0,
    endSec: 5.0,
    speedRate: 1.0,
    channel: "Customer Success",
  }),
  Object.freeze({
    id: "CALL-104",
    label: "Routine Billing Readback (LibriSpeech 4.9 s)",
    sourceKind: "slice",
    clipKey: "libri",
    startSec: 0.0,
    endSec: 4.9,
    speedRate: 1.0,
    channel: "Billing Desk",
  }),
  Object.freeze({
    id: "CALL-105",
    label: "Hurried Issue Report (LibriSpeech 1.25×)",
    sourceKind: "slice",
    clipKey: "libri",
    startSec: 0.0,
    endSec: 4.9,
    speedRate: 1.25,
    channel: "Incident Hotline",
  }),
  Object.freeze({
    id: "CALL-106",
    label: "Conversational Follow-Up (Wales 4.5–9.5 s)",
    sourceKind: "slice",
    clipKey: "wales",
    startSec: 4.5,
    endSec: 9.5,
    speedRate: 1.0,
    channel: "Account Review",
  }),
]);

// ── Math & Formatting Utilities ───────────────────────────────────────────────

export function clamp(val, min, max) {
  return val < min ? min : val > max ? max : val;
}

export function formatTimeSec(sec) {
  const s = Math.max(0, Number.isFinite(sec) ? sec : 0);
  const totalTenths = Math.round(s * 10);
  const mins = Math.floor(totalTenths / 600);
  const whole = Math.floor((totalTenths % 600) / 10);
  const tenths = totalTenths % 10;
  return `${mins}:${String(whole).padStart(2, "0")}.${tenths}`;
}

export function formatPercent(prob, digits = 1) {
  const v = clamp(Number.isFinite(prob) ? prob : 0, 0, 1) * 100;
  return `${v.toFixed(digits)}%`;
}

export function probToLogOdds(p) {
  if (!Number.isFinite(p)) return Number.NaN;
  const c = clamp(p, 1e-6, 1 - 1e-6);
  return Math.log(c / (1 - c));
}

export function countNonFiniteSamples(arr) {
  if (!arr || typeof arr.length !== "number") return 0;
  let bad = 0;
  for (let i = 0; i < arr.length; i++) {
    if (!Number.isFinite(arr[i])) bad += 1;
  }
  return bad;
}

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

export function computeAudioStats(samples, sampleRate = SAMPLE_RATE) {
  const n = samples?.length || 0;
  if (!n) {
    return {
      samples: 0,
      durationSec: 0,
      rms: 0,
      rmsDb: -140,
      peak: 0,
      nonFiniteSamples: 0,
      allFinite: true,
    };
  }
  let sq = 0;
  let peak = 0;
  let nonFiniteSamples = 0;
  for (let i = 0; i < n; i++) {
    const v = samples[i];
    if (!Number.isFinite(v)) {
      nonFiniteSamples += 1;
      continue;
    }
    sq += v * v;
    const av = Math.abs(v);
    if (av > peak) peak = av;
  }
  const finiteCount = Math.max(1, n - nonFiniteSamples);
  const rmsVal = Math.sqrt(sq / finiteCount);
  const rmsDb = 20 * Math.log10(rmsVal + 1e-7);
  return {
    samples: n,
    durationSec: n / sampleRate,
    rms: rmsVal,
    rmsDb,
    peak,
    nonFiniteSamples,
    allFinite: nonFiniteSamples === 0,
  };
}

export function computeWaveformBins(pcm, buckets = 240) {
  const count = Math.max(16, Math.floor(buckets));
  const peaks = new Float32Array(count);
  const rmsArr = new Float32Array(count);
  if (!pcm || !pcm.length) return { buckets: count, peaks, rms: rmsArr, maxPeak: 0 };
  const step = pcm.length / count;
  let maxPeak = 0;
  for (let b = 0; b < count; b++) {
    const s0 = Math.floor(b * step);
    const s1 = Math.min(pcm.length, Math.max(s0 + 1, Math.floor((b + 1) * step)));
    let p = 0;
    let sq = 0;
    for (let i = s0; i < s1; i++) {
      const v = Number.isFinite(pcm[i]) ? pcm[i] : 0;
      const av = Math.abs(v);
      if (av > p) p = av;
      sq += v * v;
    }
    peaks[b] = p;
    rmsArr[b] = Math.sqrt(sq / Math.max(1, s1 - s0));
    if (p > maxPeak) maxPeak = p;
  }
  return { buckets: count, peaks, rms: rmsArr, maxPeak };
}

// ── WAV Codec, Resampling & Slicing ──────────────────────────────────────────

export function resampleLinear(pcm, srcRate, dstRate = SAMPLE_RATE) {
  if (!pcm || !pcm.length) return new Float32Array(0);
  const sr = Number(srcRate);
  const dr = Number(dstRate);
  if (!Number.isFinite(sr) || sr <= 0) throw new Error(`Invalid source sample rate: ${srcRate}`);
  if (!Number.isFinite(dr) || dr <= 0) throw new Error(`Invalid target sample rate: ${dstRate}`);
  if (sr === dr) return pcm instanceof Float32Array ? pcm.slice() : Float32Array.from(pcm);
  const ratio = sr / dr;
  const outLen = Math.max(1, Math.round(pcm.length / ratio));
  const out = new Float32Array(outLen);
  const last = pcm.length - 1;
  for (let i = 0; i < outLen; i++) {
    const pos = i * ratio;
    const idx = Math.floor(pos);
    const frac = pos - idx;
    const a = pcm[idx <= last ? idx : last];
    const b = pcm[idx + 1 <= last ? idx + 1 : last];
    out[i] = a + (b - a) * frac;
  }
  return out;
}

export function resampleSpeed(pcm, rate = 1.0) {
  if (!pcm || !pcm.length) return new Float32Array(0);
  const r = clamp(Number(rate) || 1.0, 0.5, 2.0);
  if (Math.abs(r - 1.0) < 1e-6) return pcm.slice();
  const outLen = Math.max(1, Math.round(pcm.length / r));
  const out = new Float32Array(outLen);
  const last = pcm.length - 1;
  for (let i = 0; i < outLen; i++) {
    const pos = i * r;
    const idx = Math.floor(pos);
    const frac = pos - idx;
    const a = pcm[idx <= last ? idx : last];
    const b = pcm[idx + 1 <= last ? idx + 1 : last];
    out[i] = a + (b - a) * frac;
  }
  return out;
}

export function sliceRangeSec(pcm, startSec, endSec, sampleRate = SAMPLE_RATE) {
  if (!pcm || !pcm.length) return new Float32Array(0);
  const s0 = clamp(Math.floor(Math.max(0, Number(startSec) || 0) * sampleRate), 0, pcm.length - 1);
  const s1 = clamp(Math.ceil(Math.max(0, Number(endSec) || pcm.length / sampleRate) * sampleRate), s0 + 1, pcm.length);
  return pcm.slice(s0, s1);
}

export function buildDurationSlice(pcm, durationSec, sampleRate = SAMPLE_RATE) {
  if (!pcm || !pcm.length) return new Float32Array(0);
  const targetSamples = Math.max(1600, Math.round(clamp(Number(durationSec) || 4.0, 0.5, WINDOW_MAX_SEC) * sampleRate));
  const len = Math.min(pcm.length, targetSamples);
  const out = pcm.slice(0, len);
  const fade = Math.min(160, Math.floor(len / 8));
  for (let i = 0; i < fade; i++) {
    const g = 0.5 * (1 - Math.cos((Math.PI * i) / fade));
    out[i] *= g;
    out[len - 1 - i] *= g;
  }
  return out;
}

/**
 * Parse RIFF/WAVE PCM (8/16/24/32-bit int or 32-bit float, mono/multi-channel, LIST/INFO chunks)
 * into a 16 kHz mono Float32Array.
 */
export function parseWavToMono16k(arrayBuffer) {
  if (!arrayBuffer || arrayBuffer.byteLength < 44) {
    throw new Error("Invalid WAV header: buffer is too small.");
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
    throw new Error("Invalid WAV header: missing RIFF/WAVE signature.");
  }

  let audioFormat = 0;
  let numChannels = 0;
  let sampleRate = 0;
  let bitsPerSample = 0;
  let dataOffset = -1;
  let dataSize = 0;

  let offset = 12;
  while (offset + 8 <= dv.byteLength) {
    const chunkId = tag(offset);
    const chunkSize = dv.getUint32(offset + 4, true);
    const payload = offset + 8;
    const avail = Math.max(0, dv.byteLength - payload);
    const bounded = Math.min(chunkSize, avail);
    if (chunkId === "fmt " && bounded >= 16) {
      audioFormat = dv.getUint16(payload, true);
      numChannels = dv.getUint16(payload + 2, true);
      sampleRate = dv.getUint32(payload + 4, true);
      bitsPerSample = dv.getUint16(payload + 14, true);
      if (audioFormat === 0xfffe && bounded >= 40) {
        audioFormat = dv.getUint16(payload + 24, true);
      }
    } else if (chunkId === "data") {
      dataOffset = payload;
      dataSize = bounded;
      break;
    }
    offset = payload + chunkSize + (chunkSize & 1);
  }

  if (dataOffset < 0 || numChannels < 1 || sampleRate <= 0) {
    throw new Error("Invalid WAV file: missing fmt or data chunk.");
  }

  const bytesPerSample = bitsPerSample / 8;
  if (![1, 2, 3, 4].includes(bytesPerSample)) {
    throw new Error(`Unsupported WAV bit depth: ${bitsPerSample}-bit.`);
  }
  const frameBytes = bytesPerSample * numChannels;
  const frameCount = Math.floor(dataSize / frameBytes);
  const mono = new Float32Array(frameCount);

  for (let i = 0; i < frameCount; i++) {
    let acc = 0;
    const base = dataOffset + i * frameBytes;
    for (let ch = 0; ch < numChannels; ch++) {
      const p = base + ch * bytesPerSample;
      let sample = 0;
      if (audioFormat === 3 && bitsPerSample === 32) {
        sample = dv.getFloat32(p, true);
      } else if (audioFormat === 1 && bitsPerSample === 16) {
        sample = dv.getInt16(p, true) / 32768;
      } else if (audioFormat === 1 && bitsPerSample === 8) {
        sample = (dv.getUint8(p) - 128) / 128;
      } else if (audioFormat === 1 && bitsPerSample === 24) {
        let v = dv.getUint8(p) | (dv.getUint8(p + 1) << 8) | (dv.getUint8(p + 2) << 16);
        if (v & 0x800000) v |= 0xff000000;
        sample = v / 8388608;
      } else if (audioFormat === 1 && bitsPerSample === 32) {
        sample = dv.getInt32(p, true) / 2147483648;
      } else {
        throw new Error(`Unsupported WAV encoding (format ${audioFormat}, ${bitsPerSample}-bit).`);
      }
      acc += Number.isFinite(sample) ? sample : 0;
    }
    mono[i] = clamp(acc / numChannels, -1, 1);
  }

  return resampleLinear(mono, sampleRate, SAMPLE_RATE);
}

export function encodeMonoWav(pcm, sampleRate = SAMPLE_RATE) {
  const n = pcm.length;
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
  for (let i = 0; i < n; i++) {
    const s = clamp(Number.isFinite(pcm[i]) ? pcm[i] : 0, -1, 1);
    dv.setInt16(44 + i * 2, s < 0 ? Math.round(s * 32768) : Math.round(s * 32767), true);
  }
  return buf;
}

// ── Deterministic Procedural In-Memory PCM Probes ────────────────────────────

export function synthesizeExpressiveProbe() {
  const durationSec = 4.6;
  const total = Math.round(durationSec * SAMPLE_RATE);
  const out = new Float32Array(total);
  const syllables = [
    { start: 0.16, dur: 0.22, f0Start: 140, f0End: 185, f1: 540, f2: 1480, amp: 0.48 },
    { start: 0.42, dur: 0.2, f0Start: 182, f0End: 230, f1: 700, f2: 1200, amp: 0.56 },
    { start: 0.68, dur: 0.26, f0Start: 225, f0End: 165, f1: 440, f2: 2040, amp: 0.52 },
    { start: 1.02, dur: 0.3, f0Start: 170, f0End: 138, f1: 620, f2: 1320, amp: 0.45 },
    { start: 1.88, dur: 0.2, f0Start: 190, f0End: 255, f1: 760, f2: 1280, amp: 0.64 },
    { start: 2.12, dur: 0.19, f0Start: 248, f0End: 275, f1: 560, f2: 1900, amp: 0.68 },
    { start: 2.36, dur: 0.24, f0Start: 268, f0End: 210, f1: 480, f2: 1650, amp: 0.62 },
    { start: 2.68, dur: 0.25, f0Start: 215, f0End: 175, f1: 670, f2: 1140, amp: 0.55 },
    { start: 3.04, dur: 0.34, f0Start: 180, f0End: 240, f1: 520, f2: 1520, amp: 0.58 },
    { start: 3.48, dur: 0.42, f0Start: 235, f0End: 148, f1: 430, f2: 1240, amp: 0.48 },
  ];
  for (const syl of syllables) {
    const i0 = Math.max(0, Math.round(syl.start * SAMPLE_RATE));
    const len = Math.max(1, Math.round(syl.dur * SAMPLE_RATE));
    const i1 = Math.min(total, i0 + len);
    let phase = 0;
    for (let i = i0; i < i1; i++) {
      const u = (i - i0) / len;
      const env = Math.sin(Math.PI * u) ** 0.72;
      const f0 = syl.f0Start + (syl.f0End - syl.f0Start) * u;
      phase += (2 * Math.PI * f0) / SAMPLE_RATE;
      let sig = 0;
      for (let h = 1; h <= 14; h++) {
        const fh = h * f0;
        const g1 = Math.exp(-0.5 * ((fh - syl.f1) / 110) ** 2);
        const g2 = 0.65 * Math.exp(-0.5 * ((fh - syl.f2) / 180) ** 2);
        sig += (0.14 / (h ** 0.65) + g1 + g2) * Math.sin(h * phase);
      }
      out[i] += syl.amp * env * (sig / 3.4);
    }
  }
  return out;
}

export function synthesizeNeutralMonotoneProbe() {
  const durationSec = 4.2;
  const total = Math.round(durationSec * SAMPLE_RATE);
  const out = new Float32Array(total);
  const syllables = [
    { start: 0.25, dur: 0.28, f0: 124, f1: 480, f2: 1360, amp: 0.26 },
    { start: 0.6, dur: 0.26, f0: 122, f1: 520, f2: 1280, amp: 0.25 },
    { start: 0.94, dur: 0.28, f0: 121, f1: 460, f2: 1420, amp: 0.25 },
    { start: 1.32, dur: 0.3, f0: 120, f1: 500, f2: 1340, amp: 0.24 },
    { start: 2.05, dur: 0.28, f0: 123, f1: 490, f2: 1380, amp: 0.26 },
    { start: 2.42, dur: 0.27, f0: 121, f1: 510, f2: 1310, amp: 0.25 },
    { start: 2.78, dur: 0.3, f0: 119, f1: 470, f2: 1390, amp: 0.24 },
    { start: 3.18, dur: 0.36, f0: 118, f1: 450, f2: 1300, amp: 0.22 },
  ];
  for (const syl of syllables) {
    const i0 = Math.max(0, Math.round(syl.start * SAMPLE_RATE));
    const len = Math.max(1, Math.round(syl.dur * SAMPLE_RATE));
    const i1 = Math.min(total, i0 + len);
    let phase = 0;
    for (let i = i0; i < i1; i++) {
      const u = (i - i0) / len;
      const env = Math.sin(Math.PI * u) ** 0.85;
      phase += (2 * Math.PI * syl.f0) / SAMPLE_RATE;
      let sig = 0;
      for (let h = 1; h <= 12; h++) {
        const fh = h * syl.f0;
        const g1 = Math.exp(-0.5 * ((fh - syl.f1) / 115) ** 2);
        const g2 = 0.55 * Math.exp(-0.5 * ((fh - syl.f2) / 185) ** 2);
        sig += (0.14 / (h ** 0.72) + g1 + g2) * Math.sin(h * phase);
      }
      out[i] += syl.amp * env * (sig / 3.6);
    }
  }
  return out;
}

// ── Exact Whisper 8s Slaney Log-Mel Feature Extractor ──────────────────────────

const MEL_FLOOR = 1e-10;
const NORM_VARIANCE_EPS = 1e-7;
const N_BINS = MEL_N_FFT / 2 + 1; // 201
const BIT_REV_16 = [0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15];

function hertzToMelSlaney(freq) {
  return freq >= 1000.0
    ? 15.0 + Math.log(freq / 1000.0) * (27.0 / Math.log(6.4))
    : (3.0 * freq) / 200.0;
}

function melToHertzSlaney(mel) {
  return mel >= 15.0
    ? 1000.0 * Math.exp((Math.log(6.4) / 27.0) * (mel - 15.0))
    : (200.0 * mel) / 3.0;
}

let cachedMelTables = null;

function getWhisperMelTables() {
  if (cachedMelTables) return cachedMelTables;

  const hann = new Float64Array(MEL_N_FFT);
  for (let i = 0; i < MEL_N_FFT; i++) {
    hann[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / MEL_N_FFT);
  }

  const melMin = hertzToMelSlaney(0.0);
  const melMax = hertzToMelSlaney(SAMPLE_RATE / 2.0);
  const filterFreqs = new Float64Array(MEL_N_MELS + 2);
  for (let i = 0; i < MEL_N_MELS + 2; i++) {
    const mel = melMin + ((melMax - melMin) * i) / (MEL_N_MELS + 1);
    filterFreqs[i] = melToHertzSlaney(mel);
  }
  const fftFreqs = new Float64Array(N_BINS);
  for (let b = 0; b < N_BINS; b++) {
    fftFreqs[b] = ((SAMPLE_RATE / 2.0) * b) / (N_BINS - 1);
  }
  const melFilters = new Float64Array(MEL_N_MELS * N_BINS);
  for (let m = 0; m < MEL_N_MELS; m++) {
    const fLeft = filterFreqs[m];
    const fCenter = filterFreqs[m + 1];
    const fRight = filterFreqs[m + 2];
    const enorm = 2.0 / (fRight - fLeft);
    const off = m * N_BINS;
    for (let b = 0; b < N_BINS; b++) {
      const f = fftFreqs[b];
      const down = (f - fLeft) / (fCenter - fLeft);
      const up = (fRight - f) / (fRight - fCenter);
      melFilters[off + b] = Math.max(0.0, Math.min(down, up)) * enorm;
    }
  }

  const cos25 = new Float64Array(13 * 25);
  const sin25 = new Float64Array(13 * 25);
  for (let k2 = 0; k2 <= 12; k2++) {
    for (let n2 = 0; n2 < 25; n2++) {
      const a = (-2 * Math.PI * k2 * n2) / 25;
      cos25[k2 * 25 + n2] = Math.cos(a);
      sin25[k2 * 25 + n2] = Math.sin(a);
    }
  }
  const twRe = new Float64Array(13 * 16);
  const twIm = new Float64Array(13 * 16);
  for (let k2 = 0; k2 <= 12; k2++) {
    for (let n1 = 0; n1 < 16; n1++) {
      const a = (-2 * Math.PI * n1 * k2) / 400;
      twRe[k2 * 16 + n1] = Math.cos(a);
      twIm[k2 * 16 + n1] = Math.sin(a);
    }
  }

  cachedMelTables = { hann, melFilters, cos25, sin25, twRe, twIm };
  return cachedMelTables;
}

function fft16InPlace(re, im) {
  for (let i = 0; i < 16; i++) {
    const j = BIT_REV_16[i];
    if (i < j) {
      let t = re[i];
      re[i] = re[j];
      re[j] = t;
      t = im[i];
      im[i] = im[j];
      im[j] = t;
    }
  }
  for (let size = 2; size <= 16; size <<= 1) {
    const half = size >> 1;
    const step = (-2 * Math.PI) / size;
    for (let i = 0; i < 16; i += size) {
      for (let j = 0; j < half; j++) {
        const ang = step * j;
        const wr = Math.cos(ang);
        const wi = Math.sin(ang);
        const uRe = re[i + j];
        const uIm = im[i + j];
        const vRe = re[i + j + half] * wr - im[i + j + half] * wi;
        const vIm = re[i + j + half] * wi + im[i + j + half] * wr;
        re[i + j] = uRe + vRe;
        im[i + j] = uIm + vIm;
        re[i + j + half] = uRe - vRe;
        im[i + j + half] = uIm - vIm;
      }
    }
  }
}

/**
 * Exact 400-point real-FFT power spectrum (|rfft(frame)|^2, 201 bins) using 16x25 Cooley-Tukey.
 */
export function rfft400Power(frame, outMag2) {
  const { cos25, sin25, twRe, twIm } = getWhisperMelTables();
  const re16 = new Float64Array(16);
  const im16 = new Float64Array(16);
  for (let k2 = 0; k2 <= 12; k2++) {
    const cOff = k2 * 25;
    const tOff = k2 * 16;
    for (let n1 = 0; n1 < 16; n1++) {
      let yr = 0;
      let yi = 0;
      for (let n2 = 0; n2 < 25; n2++) {
        const s = frame[n2 * 16 + n1];
        yr += s * cos25[cOff + n2];
        yi += s * sin25[cOff + n2];
      }
      const tr = twRe[tOff + n1];
      const ti = twIm[tOff + n1];
      re16[n1] = yr * tr - yi * ti;
      im16[n1] = yr * ti + yi * tr;
    }
    fft16InPlace(re16, im16);
    for (let k1 = 0; k1 < 16; k1++) {
      const m = k1 * 25 + k2;
      const p = re16[k1] * re16[k1] + im16[k1] * im16[k1];
      if (m <= 200) outMag2[m] = p;
      else if (k2 > 0) outMag2[400 - m] = p;
    }
  }
  return outMag2;
}

/**
 * Compute exact Pipecat Voice Reader Whisper-style log-mel features [1, 80, 400|600|800].
 * Mirrors Pipecat's clip-demean before trailing zero-pad, 8s unit-variance normalization,
 * 400-pt Hann STFT, 80 Slaney mel filters, dynamic-range clamp, and read_secs bucket slicing.
 */
export function computeVoiceReaderLogMel(pcmIn, readFramesOptions = READ_FRAMES) {
  const { hann, melFilters } = getWhisperMelTables();
  const { pcm } = sanitizePcm(pcmIn);
  const clip = pcm.length > WINDOW_MAX_SAMPLES
    ? pcm.subarray(pcm.length - WINDOW_MAX_SAMPLES)
    : pcm;

  const win = new Float32Array(WINDOW_MAX_SAMPLES);
  if (clip.length > 0) {
    let sum = 0;
    for (let i = 0; i < clip.length; i++) sum += clip[i];
    const clipMean = sum / clip.length;
    for (let i = 0; i < clip.length; i++) win[i] = clip[i] - clipMean;
  }

  let meanW = 0;
  for (let i = 0; i < WINDOW_MAX_SAMPLES; i++) meanW += win[i];
  meanW /= WINDOW_MAX_SAMPLES;

  let varW = 0;
  for (let i = 0; i < WINDOW_MAX_SAMPLES; i++) {
    const d = win[i] - meanW;
    varW += d * d;
  }
  varW /= WINDOW_MAX_SAMPLES;

  const invStd = 1.0 / Math.sqrt(varW + NORM_VARIANCE_EPS);
  const xNorm = new Float64Array(WINDOW_MAX_SAMPLES);
  for (let i = 0; i < WINDOW_MAX_SAMPLES; i++) {
    xNorm[i] = Math.fround((win[i] - meanW) * invStd);
  }

  const pad = MEL_N_FFT / 2; // 200
  const padded = new Float64Array(WINDOW_MAX_SAMPLES + 2 * pad);
  for (let i = 0; i < pad; i++) padded[pad - 1 - i] = xNorm[i + 1];
  padded.set(xNorm, pad);
  for (let i = 0; i < pad; i++) {
    padded[pad + WINDOW_MAX_SAMPLES + i] = xNorm[WINDOW_MAX_SAMPLES - 2 - i];
  }

  const logMel = new Float64Array(MEL_N_MELS * MEL_FRAMES_FULL);
  const frameBuf = new Float64Array(MEL_N_FFT);
  const mag2 = new Float64Array(N_BINS);
  let maxLog = -Infinity;

  for (let f = 0; f < MEL_FRAMES_FULL; f++) {
    const start = f * MEL_HOP;
    for (let i = 0; i < MEL_N_FFT; i++) frameBuf[i] = padded[start + i] * hann[i];
    rfft400Power(frameBuf, mag2);
    for (let mel = 0; mel < MEL_N_MELS; mel++) {
      const mOff = mel * N_BINS;
      let sum = 0;
      for (let b = 0; b < N_BINS; b++) sum += melFilters[mOff + b] * mag2[b];
      const v = Math.log10(sum > MEL_FLOOR ? sum : MEL_FLOOR);
      logMel[mel * MEL_FRAMES_FULL + f] = v;
      if (v > maxLog) maxLog = v;
    }
  }

  const minLog = maxLog - 8.0;
  const clipFrames = Math.max(Math.ceil(clip.length / MEL_HOP), 1);
  const buckets = Array.isArray(readFramesOptions) && readFramesOptions.length
    ? readFramesOptions
    : READ_FRAMES;
  const frames = buckets.find((n) => clipFrames <= n) ?? buckets[buckets.length - 1];
  const data = new Float32Array(MEL_N_MELS * frames);

  for (let mel = 0; mel < MEL_N_MELS; mel++) {
    const srcOff = mel * MEL_FRAMES_FULL;
    const dstOff = mel * frames;
    for (let f = 0; f < frames; f++) {
      let v = logMel[srcOff + f];
      if (v < minLog) v = minLog;
      data[dstOff + f] = (v + 4.0) / 4.0;
    }
  }
  return { data, frames, dims: [1, MEL_N_MELS, frames] };
}

// ── Sliding Windows, Calibration, Margin & RCS Formatting ────────────────────

export function buildSlidingWindows(
  durationSec,
  { stepSec = 1.5, windowSec = 4.0 } = {},
) {
  const dur = Math.max(0.1, Number(durationSec) || 0.1);
  const step = clamp(Number(stepSec) || 1.5, 0.75, 4.0);
  const reqWin = clamp(Number(windowSec) || 4.0, 2.0, WINDOW_MAX_SEC);

  if (dur <= 3.2) {
    return [{
      index: 0,
      startSec: 0,
      endSec: Number(dur.toFixed(2)),
      centerSec: Number((dur / 2).toFixed(2)),
    }];
  }

  const span = Math.min(reqWin, dur <= 5.2 ? 3.0 : reqWin);
  const windows = [];
  let cursor = 0;
  let idx = 0;
  while (cursor < dur - 0.3 && idx < 12) {
    const end = Math.min(dur, cursor + span);
    const start = Math.max(0, end - span);
    if (windows.length > 0 && Math.abs(windows[windows.length - 1].endSec - end) < 0.3) {
      break;
    }
    windows.push({
      index: idx,
      startSec: Number(start.toFixed(2)),
      endSec: Number(end.toFixed(2)),
      centerSec: Number(((start + end) / 2).toFixed(2)),
    });
    idx += 1;
    if (end >= dur - 0.05) break;
    cursor += step;
  }
  return windows;
}

export function getDominantTone(tone) {
  if (!tone || typeof tone !== "object") return { label: "neutral", score: 0 };
  let bestLabel = "neutral";
  let bestScore = -1;
  for (const key of TONE_LABELS) {
    const val = Number(tone[key]) || 0;
    if (val > bestScore) {
      bestScore = val;
      bestLabel = key;
    }
  }
  return { label: bestLabel, score: clamp(bestScore, 0, 1) };
}

export function computeToneMargin(tone) {
  const ranked = TONE_LABELS.map((label) => ({
    label,
    score: clamp(Number(tone?.[label]) || 0, 0, 1),
  })).sort((a, b) => b.score - a.score);
  const top1 = ranked[0] || { label: "neutral", score: 0 };
  const top2 = ranked[1] || { label: "positive", score: 0 };
  let entropy = 0;
  for (const r of ranked) {
    if (r.score > 1e-9) entropy -= r.score * Math.log2(r.score);
  }
  return {
    top1Label: top1.label,
    top1Score: top1.score,
    top2Label: top2.label,
    top2Score: top2.score,
    margin: Math.max(0, top1.score - top2.score),
    entropy,
    ranked,
  };
}

export function computeValence(tone) {
  if (!tone || typeof tone !== "object") return 0;
  const pos = Number(tone.positive) || 0;
  const frust = Number(tone.frustrated) || 0;
  const sad = Number(tone.sad) || 0;
  return clamp(pos - (frust + sad), -1, 1);
}

/**
 * Invert the in-graph temperature scaling (T = 0.8544) & bias to display zero-centered
 * pre-softmax relative tone logits alongside calibrated probabilities.
 */
export function derivePreTempToneLogits(tone) {
  const T = IN_GRAPH_CALIBRATION.toneTemperature;
  const bias = IN_GRAPH_CALIBRATION.toneBias;
  const raw = {};
  let mean = 0;
  for (const k of TONE_LABELS) {
    const p = clamp(Number(tone?.[k]) || 0, 1e-6, 1 - 1e-6);
    const val = T * Math.log(p) - (bias[k] || 0);
    raw[k] = val;
    mean += val;
  }
  mean /= TONE_LABELS.length;
  const centered = {};
  for (const k of TONE_LABELS) {
    centered[k] = Number((raw[k] - mean).toFixed(4));
  }
  return centered;
}

/**
 * Format Pipecat Real-Time Context Standard (RCS) perception header from a reading.
 */
export function formatRcsHeader(
  reading,
  { includeSad = true, includeUpset = false, sarcasmThreshold = SARCASM_THRESHOLD } = {},
) {
  if (!reading || !reading.tone) return "([tone neutral=0.00])";
  const ranked = computeToneMargin(reading.tone).ranked.slice(0, 2);
  const toneParts = ranked.map((r) => `${r.label}=${r.score.toFixed(2)}`).join(", ");
  const parts = [
    `[tone ${toneParts}]`,
    `[arousal value=${clamp(Number(reading.arousal) || 0, 0, 1).toFixed(2)}]`,
    `[laughter value=${clamp(Number(reading.laughter) || 0, 0, 1).toFixed(2)}]`,
    `[speech_rate value=${Math.max(0, Number(reading.speech_rate) || 0).toFixed(1)}]`,
    `[sarcasm_voice value=${clamp(Number(reading.sarcasm) || 0, 0, 1).toFixed(2)}${(Number(reading.sarcasm) || 0) >= sarcasmThreshold ? " flag=true" : ""}]`,
  ];
  if (includeSad) {
    parts.push(`[sad value=${clamp(Number(reading.sad) || 0, 0, 1).toFixed(2)}]`);
  }
  if (includeUpset) {
    parts.push(`[upset value=${clamp(Number(reading.upset) || 0, 0, 1).toFixed(2)}]`);
  }
  return `(${parts.join(",")})`;
}

export function summarizeContourReadings(readings, { sarcasmThreshold = SARCASM_THRESHOLD } = {}) {
  const list = Array.isArray(readings) ? readings : [];
  if (!list.length) {
    const emptyTone = { positive: 0, neutral: 1, sad: 0, frustrated: 0 };
    return {
      count: 0,
      meanTone: emptyTone,
      dominantTone: "neutral",
      dominantScore: 0,
      margin: computeToneMargin(emptyTone),
      valence: 0,
      meanArousal: 0,
      peakArousal: 0,
      peakSarcasm: 0,
      sarcasmFlagged: false,
      peakLaughter: 0,
      peakSad: 0,
      peakUpset: 0,
      meanSpeechRate: 0,
      rcsHeader: formatRcsHeader({ tone: emptyTone, arousal: 0, laughter: 0, speech_rate: 0, sarcasm: 0, sad: 0, upset: 0 }),
    };
  }

  const meanTone = { positive: 0, neutral: 0, sad: 0, frustrated: 0 };
  let sumArousal = 0;
  let peakArousal = 0;
  let peakSarcasm = 0;
  let peakLaughter = 0;
  let peakSad = 0;
  let peakUpset = 0;
  let sumRate = 0;

  for (const r of list) {
    for (const k of TONE_LABELS) meanTone[k] += Number(r.tone?.[k]) || 0;
    const ar = Number(r.arousal) || 0;
    const sa = Number(r.sarcasm) || 0;
    const la = Number(r.laughter) || 0;
    const sd = Number(r.sad) || 0;
    const up = Number(r.upset) || 0;
    const sr = Number(r.speech_rate) || 0;
    sumArousal += ar;
    if (ar > peakArousal) peakArousal = ar;
    if (sa > peakSarcasm) peakSarcasm = sa;
    if (la > peakLaughter) peakLaughter = la;
    if (sd > peakSad) peakSad = sd;
    if (up > peakUpset) peakUpset = up;
    sumRate += sr;
  }
  for (const k of TONE_LABELS) meanTone[k] = clamp(meanTone[k] / list.length, 0, 1);

  const dom = getDominantTone(meanTone);
  const margin = computeToneMargin(meanTone);
  const meanArousal = clamp(sumArousal / list.length, 0, 1);
  const meanSpeechRate = Math.max(0, sumRate / list.length);
  const representative = {
    tone: meanTone,
    arousal: meanArousal,
    laughter: peakLaughter,
    speech_rate: meanSpeechRate,
    sarcasm: peakSarcasm,
    sad: peakSad,
    upset: peakUpset,
  };

  return {
    count: list.length,
    meanTone,
    dominantTone: dom.label,
    dominantScore: dom.score,
    margin,
    valence: computeValence(meanTone),
    meanArousal,
    peakArousal,
    peakSarcasm,
    sarcasmFlagged: peakSarcasm >= sarcasmThreshold,
    peakLaughter,
    peakSad,
    peakUpset,
    meanSpeechRate,
    rcsHeader: formatRcsHeader(representative, { includeSad: true, includeUpset: true, sarcasmThreshold }),
  };
}

// ── Basics: Expressive vs Neutral Duration & Margin Calibration ──────────────

export function summarizeDurationCalibration(expressiveRows, neutralRows) {
  const exp = Array.isArray(expressiveRows) ? expressiveRows : [];
  const neu = Array.isArray(neutralRows) ? neutralRows : [];
  const avg = (arr, fn) => (arr.length ? arr.reduce((a, x) => a + fn(x), 0) / arr.length : 0);

  const expMeanArousal = avg(exp, (r) => r.arousal);
  const neuMeanArousal = avg(neu, (r) => r.arousal);
  const expMeanMargin = avg(exp, (r) => r.margin);
  const neuMeanMargin = avg(neu, (r) => r.margin);
  const arousalGap = expMeanArousal - neuMeanArousal;

  const expDomSet = new Set(exp.map((r) => r.dominantTone));
  const neuDomSet = new Set(neu.map((r) => r.dominantTone));

  return {
    expMeanArousal,
    neuMeanArousal,
    arousalGap,
    expMeanMargin,
    neuMeanMargin,
    expConsistentTone: expDomSet.size <= 1,
    neuConsistentTone: neuDomSet.size <= 1,
    expTones: [...expDomSet],
    neuTones: [...neuDomSet],
  };
}

// ── Practical: Customer-Call Voice-Tone Audit Triage ─────────────────────────

export function classifyAuditRow(
  reading,
  { frustrationThreshold = 0.45, sarcasmThreshold = SARCASM_THRESHOLD } = {},
) {
  const tone = reading?.tone || {};
  const dom = getDominantTone(tone);
  const frustrated = Number(tone.frustrated) || 0;
  const upset = Number(reading?.upset) || 0;
  const sarcasm = Number(reading?.sarcasm) || 0;
  const positive = Number(tone.positive) || 0;
  const sad = Number(tone.sad) || 0;

  if (frustrated >= frustrationThreshold || upset >= frustrationThreshold) {
    return {
      tag: "escalation",
      label: "Escalation Risk",
      toneClass: "is-bad",
      reason: `Frustrated ${(frustrated * 100).toFixed(0)}% / upset ${(upset * 100).toFixed(0)}% >= ${(frustrationThreshold * 100).toFixed(0)}% gate`,
    };
  }
  if (sarcasm >= sarcasmThreshold) {
    return {
      tag: "sarcasm",
      label: "Sarcasm Cue",
      toneClass: "is-warn",
      reason: `Sarcasm ${(sarcasm * 100).toFixed(1)}% >= ${(sarcasmThreshold * 100).toFixed(1)}% shipped threshold`,
    };
  }
  if (dom.label === "positive" || positive >= 0.45) {
    return {
      tag: "warm",
      label: "Warm / Positive",
      toneClass: "is-good",
      reason: `Positive vocal tone (${(positive * 100).toFixed(0)}%)`,
    };
  }
  if (dom.label === "sad" || sad >= 0.4) {
    return {
      tag: "sad",
      label: "Low Energy / Sad",
      toneClass: "is-warn",
      reason: `Sad tone cue (${(sad * 100).toFixed(0)}%)`,
    };
  }
  return {
    tag: "neutral",
    label: "Calm Neutral",
    toneClass: "is-good",
    reason: `Neutral delivery (${((Number(tone.neutral) || 0) * 100).toFixed(0)}%)`,
  };
}

// ── Wild: 5-Condition Acoustic Stress DSP & Flip Matrix ──────────────────────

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

/**
 * Mix deterministic pink/babble-shaped café background noise at a specified SNR (dB).
 */
export function addCafeNoiseAtSnr(pcm, snrDb = 6, seed = 4242) {
  if (!pcm || !pcm.length) return new Float32Array(0);
  const rand = mulberry32(seed);
  const noise = new Float32Array(pcm.length);
  // Paul Kellet pink-noise approximation + soft voice-band modulation (café murmur)
  let b0 = 0;
  let b1 = 0;
  let b2 = 0;
  let b3 = 0;
  let b4 = 0;
  let b5 = 0;
  let b6 = 0;
  for (let i = 0; i < pcm.length; i++) {
    const white = rand() * 2 - 1;
    b0 = 0.99886 * b0 + white * 0.0555179;
    b1 = 0.99332 * b1 + white * 0.0750759;
    b2 = 0.96900 * b2 + white * 0.1538520;
    b3 = 0.86650 * b3 + white * 0.3104856;
    b4 = 0.55000 * b4 + white * 0.5329522;
    b5 = -0.7616 * b5 - white * 0.0168980;
    const pink = (b0 + b1 + b2 + b3 + b4 + b5 + b6 + white * 0.5362) * 0.11;
    b6 = white * 0.115926;
    const mod = 0.72 + 0.28 * Math.sin((2 * Math.PI * 3.1 * i) / SAMPLE_RATE);
    noise[i] = pink * mod;
  }
  const sigRms = Math.max(1e-5, computeAudioStats(pcm).rms);
  const noiseRms = Math.max(1e-5, computeAudioStats(noise).rms);
  const targetNoiseRms = sigRms / (10 ** (snrDb / 20));
  const scale = targetNoiseRms / noiseRms;
  const out = new Float32Array(pcm.length);
  for (let i = 0; i < pcm.length; i++) {
    out[i] = clamp(pcm[i] + noise[i] * scale, -1, 1);
  }
  return out;
}

/**
 * Pitch-preserving Hann overlap-add (OLA) time-scale modification.
 * factor = 0.8 -> 0.8x slower (longer duration); factor = 1.25 -> 1.25x faster (shorter duration).
 */
export function timeStretchOla(pcm, factor = 0.8) {
  if (!pcm || !pcm.length) return new Float32Array(0);
  const f = clamp(Number(factor) || 1.0, 0.5, 2.0);
  if (Math.abs(f - 1.0) < 1e-4) return pcm.slice();
  const winLen = 512; // 32 ms @ 16 kHz
  const synthHop = 128; // 75% overlap for smooth Hann COLA
  const analysisHop = synthHop * f;
  const outLen = Math.max(winLen, Math.round(pcm.length / f));
  const out = new Float32Array(outLen);
  const norm = new Float32Array(outLen);
  const hann = new Float32Array(winLen);
  for (let i = 0; i < winLen; i++) {
    hann[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / winLen);
  }

  let inPos = 0;
  let outPos = 0;
  while (outPos < outLen && inPos < pcm.length) {
    const srcStart = Math.floor(inPos);
    for (let i = 0; i < winLen; i++) {
      const dst = outPos + i;
      if (dst >= outLen) break;
      const src = srcStart + i;
      const sample = src < pcm.length ? pcm[src] : 0;
      const w = hann[i];
      out[dst] += sample * w;
      norm[dst] += w;
    }
    inPos += analysisHop;
    outPos += synthHop;
  }

  for (let i = 0; i < outLen; i++) {
    out[i] = norm[i] > 1e-6 ? clamp(out[i] / norm[i], -1, 1) : 0;
  }
  return out;
}

/**
 * Duration-preserving pitch shift in semitones:
 * OLA time-stretch by (1 / ratio) followed by speed-resample by ratio.
 */
export function pitchShiftSemitones(pcm, semitones = 3) {
  if (!pcm || !pcm.length) return new Float32Array(0);
  const st = clamp(Number(semitones) || 0, -6, 6);
  if (Math.abs(st) < 1e-4) return pcm.slice();
  const ratio = 2 ** (st / 12);
  const stretched = timeStretchOla(pcm, 1 / ratio);
  const shifted = resampleSpeed(stretched, ratio);
  // Match exact original clip length cleanly
  const out = new Float32Array(pcm.length);
  const copyLen = Math.min(out.length, shifted.length);
  out.set(shifted.subarray(0, copyLen));
  return out;
}

function applyBiquad(pcm, b0, b1, b2, a1, a2) {
  const out = new Float32Array(pcm.length);
  let x1 = 0;
  let x2 = 0;
  let y1 = 0;
  let y2 = 0;
  for (let i = 0; i < pcm.length; i++) {
    const x0 = pcm[i];
    const y0 = b0 * x0 + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
    x2 = x1;
    x1 = x0;
    y2 = y1;
    y1 = y0;
    out[i] = y0;
  }
  return out;
}

/**
 * 300-3400 Hz telephony narrowband bandpass filter + gentle soft-clip.
 */
export function applyPhoneBandpass(pcm, { sampleRate = SAMPLE_RATE, driveDb = 4 } = {}) {
  if (!pcm || !pcm.length) return new Float32Array(0);
  const designFilter = (type, fc, q) => {
    const w0 = (2 * Math.PI * fc) / sampleRate;
    const cos = Math.cos(w0);
    const alpha = Math.sin(w0) / (2 * q);
    let b0;
    let b1;
    let b2;
    if (type === "hp") {
      b0 = (1 + cos) / 2;
      b1 = -(1 + cos);
      b2 = (1 + cos) / 2;
    } else {
      b0 = (1 - cos) / 2;
      b1 = 1 - cos;
      b2 = (1 - cos) / 2;
    }
    const a0 = 1 + alpha;
    return [b0 / a0, b1 / a0, b2 / a0, (-2 * cos) / a0, (1 - alpha) / a0];
  };
  const hp = designFilter("hp", 300, 0.707);
  const lp = designFilter("lp", 3400, 0.707);
  const filtered = applyBiquad(applyBiquad(pcm, ...hp), ...lp);
  const drive = 10 ** (driveDb / 20);
  const out = new Float32Array(filtered.length);
  for (let i = 0; i < filtered.length; i++) {
    out[i] = clamp(Math.tanh(filtered[i] * drive) / Math.tanh(drive), -1, 1);
  }
  return out;
}

/**
 * Gain attenuation (e.g., -18 dB) plus realistic -68 dBFS quiet microphone noise floor.
 */
export function applyGainAttenuation(pcm, attenDb = -18, seed = 9001) {
  if (!pcm || !pcm.length) return new Float32Array(0);
  const gain = 10 ** (clamp(Number(attenDb) || -18, -36, 0) / 20);
  const floorAmp = 10 ** (-68 / 20);
  const rand = mulberry32(seed);
  const out = new Float32Array(pcm.length);
  for (let i = 0; i < pcm.length; i++) {
    const dither = (rand() * 2 - 1) * floorAmp;
    out[i] = clamp(pcm[i] * gain + dither, -1, 1);
  }
  return out;
}

export function applyAcousticStress(pcm, conditionId, opts = {}) {
  switch (conditionId) {
    case "clean":
      return pcm.slice();
    case "cafe-noise":
      return addCafeNoiseAtSnr(pcm, opts.snrDb ?? 6);
    case "pitch-shift":
      return pitchShiftSemitones(pcm, opts.pitchSemitones ?? 3);
    case "time-stretch":
      return timeStretchOla(pcm, opts.stretchFactor ?? 0.8);
    case "phone-bandpass":
      return applyPhoneBandpass(pcm, { sampleRate: SAMPLE_RATE, driveDb: opts.driveDb ?? 4 });
    case "gain-attenuation":
      return applyGainAttenuation(pcm, opts.attenDb ?? -18);
    default:
      return pcm.slice();
  }
}

export function summarizeStressMatrix(rows) {
  const list = Array.isArray(rows) ? rows : [];
  const baseline = list.find((r) => r.conditionId === "clean") || list[0] || null;
  const perturbed = list.filter((r) => r.conditionId !== "clean");
  if (!baseline) {
    return {
      baselineTone: "neutral",
      baselineConfidence: 0,
      baselineArousal: 0,
      baselineSpeechRate: 0,
      perturbedCount: 0,
      flippedCount: 0,
      flipRatePct: 0,
      maxConfidenceDrift: 0,
      maxArousalDrift: 0,
      maxSpeechRateDrift: 0,
      totalNanCount: 0,
    };
  }
  let flippedCount = 0;
  let maxConfidenceDrift = 0;
  let maxArousalDrift = 0;
  let maxSpeechRateDrift = 0;
  let totalNanCount = Number(baseline.nanCount) || 0;

  for (const r of perturbed) {
    if (r.dominantTone !== baseline.dominantTone) flippedCount += 1;
    const baseProbInRow = Number(r.tone?.[baseline.dominantTone]) || 0;
    const confDrift = Math.abs(baseProbInRow - (Number(baseline.dominantScore) || 0));
    const arDrift = Math.abs((Number(r.arousal) || 0) - (Number(baseline.arousal) || 0));
    const srDrift = Math.abs((Number(r.speech_rate) || 0) - (Number(baseline.speech_rate) || 0));
    if (confDrift > maxConfidenceDrift) maxConfidenceDrift = confDrift;
    if (arDrift > maxArousalDrift) maxArousalDrift = arDrift;
    if (srDrift > maxSpeechRateDrift) maxSpeechRateDrift = srDrift;
    totalNanCount += Number(r.nanCount) || 0;
  }

  return {
    baselineTone: baseline.dominantTone,
    baselineConfidence: baseline.dominantScore,
    baselineArousal: baseline.arousal,
    baselineSpeechRate: baseline.speech_rate,
    perturbedCount: perturbed.length,
    flippedCount,
    flipRatePct: perturbed.length ? Number(((flippedCount / perturbed.length) * 100).toFixed(1)) : 0,
    maxConfidenceDrift: Number(maxConfidenceDrift.toFixed(4)),
    maxArousalDrift: Number(maxArousalDrift.toFixed(4)),
    maxSpeechRateDrift: Number(maxSpeechRateDrift.toFixed(2)),
    totalNanCount,
  };
}

// ── Multi-Model: Word-vs-Tone Assessment & 3-Stage Pipeline Fusion ───────────

const POSITIVE_WORDS = new Set([
  "great", "good", "happy", "love", "wonderful", "glad", "thank", "thanks", "welcome",
  "yes", "fine", "freedom", "together", "hope", "success", "pleased", "excellent", "amazing",
]);
const NEGATIVE_WORDS = new Set([
  "no", "not", "never", "wrong", "bad", "hate", "angry", "upset", "fail", "failed",
  "broken", "problem", "issue", "sorry", "sad", "hurt", "impossible", "worst", "terrible",
  "confused", "complain", "complaint", "stop", "wait", "cannot", "can't", "won't", "dont", "don't",
]);

export function assessWordVsTone(transcript, reading, { sarcasmThreshold = SARCASM_THRESHOLD } = {}) {
  const cleanText = String(transcript || "").trim();
  const words = cleanText
    .toLowerCase()
    .replace(/[^a-z0-9'\s-]/g, " ")
    .split(/\s+/)
    .filter(Boolean);
  let posHits = 0;
  let negHits = 0;
  for (const w of words) {
    if (POSITIVE_WORDS.has(w)) posHits += 1;
    if (NEGATIVE_WORDS.has(w)) negHits += 1;
  }
  const lexicalPolarity = posHits > negHits ? "positive" : negHits > posHits ? "negative" : "neutral";
  const dom = getDominantTone(reading?.tone);
  const arousal = Number(reading?.arousal) || 0;
  const sarcasm = Number(reading?.sarcasm) || 0;
  const frustrated = Number(reading?.tone?.frustrated) || 0;

  if (!cleanText) {
    return {
      lexicalPolarity: "none",
      status: "no-words",
      label: "Prosody Only (No ASR Words)",
      toneClass: "is-warn",
      summary: `Voice sounded ${dom.label} (${(dom.score * 100).toFixed(0)}%, arousal ${(arousal * 100).toFixed(0)}%) with no transcribed words.`,
    };
  }
  if (sarcasm >= sarcasmThreshold) {
    return {
      lexicalPolarity,
      status: "sarcasm-cue",
      label: "Sarcasm / Subtext Cue",
      toneClass: "is-warn",
      summary: `Words lean ${lexicalPolarity}, while Voice Reader flagged sarcasm ${(sarcasm * 100).toFixed(1)}% (threshold ${(sarcasmThreshold * 100).toFixed(1)}%).`,
    };
  }
  if ((lexicalPolarity === "positive" && (dom.label === "frustrated" || dom.label === "sad")) ||
      (lexicalPolarity === "neutral" && frustrated >= 0.55 && arousal >= 0.6)) {
    return {
      lexicalPolarity,
      status: "mismatch-tension",
      label: "Word-vs-Tone Tension",
      toneClass: "is-bad",
      summary: `Words read ${lexicalPolarity}, but vocal delivery sounded ${dom.label} (${(dom.score * 100).toFixed(0)}%, arousal ${(arousal * 100).toFixed(0)}%).`,
    };
  }
  if (lexicalPolarity === "negative" && dom.label === "neutral" && arousal < 0.35) {
    return {
      lexicalPolarity,
      status: "mismatch-deadpan",
      label: "Deadpan / Understated",
      toneClass: "is-warn",
      summary: `Negative/complaint wording delivered in flat neutral tone (${(dom.score * 100).toFixed(0)}%, arousal ${(arousal * 100).toFixed(0)}%).`,
    };
  }
  return {
    lexicalPolarity,
    status: "aligned",
    label: "Words & Tone Aligned",
    toneClass: "is-good",
    summary: `Words (${lexicalPolarity}) align with ${dom.label} delivery (${(dom.score * 100).toFixed(0)}%, ${(Number(reading?.speech_rate) || 0).toFixed(1)} syl/s).`,
  };
}

export function fuseThreeStagePipeline(vadRes, vrSegments, asrSegments, opts = {}) {
  const durationSec = Math.max(0.01, Number(opts.durationSec) || vadRes?.durationS || 0.01);
  const vadSegs = Array.isArray(vadRes?.segments) ? vadRes.segments : [];
  const voicedSec = vadSegs.reduce((acc, s) => acc + Math.max(0, (s.end || 0) - (s.start || 0)), 0);
  const skippedSilencePct = vadRes
    ? Number((clamp(1 - voicedSec / durationSec, 0, 1) * 100).toFixed(1))
    : 0;

  const vrList = Array.isArray(vrSegments) ? vrSegments : [];
  const asrList = Array.isArray(asrSegments) ? asrSegments : [];
  const count = Math.max(vrList.length, asrList.length, vadSegs.length);
  const aligned = [];
  let mismatchCount = 0;

  for (let i = 0; i < count; i++) {
    const vSeg = vadSegs[i] || null;
    const vr = vrList[i] || null;
    const asr = asrList[i] || null;
    const startSec = vr?.startSec ?? asr?.startSec ?? vSeg?.start ?? 0;
    const endSec = vr?.endSec ?? asr?.endSec ?? vSeg?.end ?? durationSec;
    const reading = vr?.reading || null;
    const transcript = asr?.text ?? "";
    const comparison = reading
      ? assessWordVsTone(transcript, reading, { sarcasmThreshold: opts.sarcasmThreshold ?? SARCASM_THRESHOLD })
      : {
          lexicalPolarity: "none",
          status: "pending",
          label: "Awaiting Stage 2",
          toneClass: "",
          summary: transcript ? `Transcript ready: "${transcript}"` : "Awaiting inference.",
        };
    if (comparison.status.startsWith("mismatch") || comparison.status === "sarcasm-cue") {
      mismatchCount += 1;
    }
    aligned.push({
      index: i + 1,
      startSec: Number(startSec.toFixed(2)),
      endSec: Number(endSec.toFixed(2)),
      transcript,
      asrMs: asr?.ms ?? 0,
      asrNan: asr?.nanCount ?? 0,
      reading,
      vrMs: vr?.inferMs ?? 0,
      vrNan: vr?.nanCount ?? 0,
      comparison,
    });
  }

  return {
    clipLabel: String(opts.clipLabel || "Audio clip"),
    durationSec: Number(durationSec.toFixed(2)),
    skippedSilencePct,
    mismatchCount,
    stage1Vad: {
      model: "onnx-community/silero-vad",
      ms: vadRes?.ms ?? 0,
      segments: vadSegs.length,
      speechRatio: vadRes?.speechRatio ?? 0,
      nanCount: vadRes?.nanCount ?? 0,
    },
    stage2VoiceReader: {
      model: "pipecat-ai/voice-reader",
      ms: vrList.reduce((a, x) => a + (x.totalMs ?? x.inferMs ?? 0), 0),
      segments: vrList.length,
      nanCount: vrList.reduce((a, x) => a + (x.nanCount ?? 0), 0),
    },
    stage3Moonshine: {
      model: "onnx-community/moonshine-tiny-ONNX",
      ms: asrList.reduce((a, x) => a + (x.ms ?? 0), 0),
      segments: asrList.length,
      nanCount: asrList.reduce((a, x) => a + (x.nanCount ?? 0), 0),
    },
    segments: aligned,
  };
}

// ── OWASP Formula-Safe RFC 4180 CSV & Structured JSON Exports ────────────────

export function sanitizeExportText(value) {
  return String(value ?? "")
    .replace(/[\u0000-\u0008\u000b\u000c\u000e-\u001f\u007f]/g, "")
    .replace(/\s+/g, " ")
    .trim();
}

export function escapeCsvCell(value) {
  let str = String(value ?? "").replace(/\r?\n/g, " ");
  // Neutralize OWASP CSV / spreadsheet formula injection (=, +, -, @, tab, CR) even after leading spaces
  if (/^\s*[=+\-@\t\r]/.test(str)) {
    str = `'${str}`;
  }
  if (/[",\r\n]/.test(str)) {
    return `"${str.replace(/"/g, '""')}"`;
  }
  return str;
}

export function formatCsvRows(rows, columns) {
  const cols = Array.isArray(columns) ? columns : [];
  const lines = [cols.map(escapeCsvCell).join(",")];
  for (const row of rows || []) {
    lines.push(cols.map((c) => escapeCsvCell(row?.[c] ?? "")).join(","));
  }
  return `${lines.join("\r\n")}\r\n`;
}

export function formatJsonExport(payload) {
  return `${JSON.stringify(payload, null, 2)}\n`;
}
