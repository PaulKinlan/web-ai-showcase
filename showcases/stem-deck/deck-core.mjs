// Pure browser-free DSP, mixer math, Basic Pitch MIDI decoding, SMF Type-0 binary encoder,
// 16-bit stereo WAV encoder, OWASP-safe CSV/JSON formatters, and synthetic multitrack generator
// for /showcases/stem-deck/ (Stem Deck).

export const DEMUCS_MODEL_ID = "MrCitron/demucs-v4-onnx";
export const DEMUCS_UPSTREAM = "facebook/htdemucs";
export const DEMUCS_SIZE_MB = 303;
export const DEMUCS_DTYPE = "fp32";
export const DEMUCS_RUNTIME = "onnxruntime-web";
export const DEMUCS_SR = 44100;
export const DEMUCS_SEG = 343980; // ~7.8 s @ 44.1 kHz

export const BASIC_PITCH_MODEL_ID = "spotify/basic-pitch";
export const BASIC_PITCH_UPSTREAM = "spotify/basic-pitch";
export const BASIC_PITCH_SIZE_MB = 0.3;
export const BASIC_PITCH_DTYPE = "fp32";
export const BASIC_PITCH_RUNTIME = "onnxruntime-web";
export const BASIC_PITCH_SR = 22050;

export const TOTAL_PACK_SIZE_MB = 303.3;
export const MAX_UPLOAD_BYTES = 25 * 1024 * 1024;
export const MAX_WINDOW_SEC = DEMUCS_SEG / DEMUCS_SR; // ~7.8 s

export const STEM_NAMES = Object.freeze(["drums", "bass", "other", "vocals"]);

export const CC_BY_SONG = Object.freeze({
  url: "../../models/music-source-separation/song.mp3",
  title: "The CC BY Song",
  artist: "loveshadow",
  contributors: "Victor Stone (additional lyrics)",
  license: "CC BY 3.0",
  licenseUrl: "https://creativecommons.org/licenses/by/3.0/",
  sourceUrl: "https://ccmixter.org/files/Loveshadow/29635",
  durationSec: 141.67,
  chorusOffsetSec: 15.5,
  openingOffsetSec: 0,
});

export const STEM_META = Object.freeze({
  drums: Object.freeze({
    id: "drums",
    label: "Drums",
    shortLabel: "Drums",
    role: "Kick, snare, hats & transient percussion",
    tokenKey: "warn",
  }),
  bass: Object.freeze({
    id: "bass",
    label: "Bass",
    shortLabel: "Bass",
    role: "Low-end bass guitar & sub foundation",
    tokenKey: "accent",
  }),
  other: Object.freeze({
    id: "other",
    label: "Other (Guitar / Keys)",
    shortLabel: "Other",
    role: "Guitars, keyboards, pads & non-vocal melody",
    tokenKey: "good",
  }),
  vocals: Object.freeze({
    id: "vocals",
    label: "Vocals",
    shortLabel: "Vocals",
    role: "Lead & harmony sung vocals",
    tokenKey: "bad",
  }),
});

export const MIXER_PRESETS = Object.freeze([
  Object.freeze({
    id: "full",
    label: "Full Mix",
    description: "All 4 stems at unity gain",
    channels: {
      drums: { gain: 1, mute: false, solo: false, pan: 0 },
      bass: { gain: 1, mute: false, solo: false, pan: 0 },
      other: { gain: 1, mute: false, solo: false, pan: 0 },
      vocals: { gain: 1, mute: false, solo: false, pan: 0 },
    },
  }),
  Object.freeze({
    id: "karaoke",
    label: "Karaoke (Mute Vocals)",
    description: "Mute vocals, keep full backing band",
    channels: {
      drums: { gain: 1.05, mute: false, solo: false, pan: 0 },
      bass: { gain: 1.05, mute: false, solo: false, pan: 0 },
      other: { gain: 1.05, mute: false, solo: false, pan: 0 },
      vocals: { gain: 1, mute: true, solo: false, pan: 0 },
    },
  }),
  Object.freeze({
    id: "acapella",
    label: "Acapella (Solo Vocals)",
    description: "Isolate sung vocals stem",
    channels: {
      drums: { gain: 1, mute: false, solo: false, pan: 0 },
      bass: { gain: 1, mute: false, solo: false, pan: 0 },
      other: { gain: 1, mute: false, solo: false, pan: 0 },
      vocals: { gain: 1.1, mute: false, solo: true, pan: 0 },
    },
  }),
  Object.freeze({
    id: "drum-bass",
    label: "Drum & Bass Pocket",
    description: "Solo rhythm section (Drums + Bass)",
    channels: {
      drums: { gain: 1.08, mute: false, solo: true, pan: 0 },
      bass: { gain: 1.08, mute: false, solo: true, pan: 0 },
      other: { gain: 1, mute: false, solo: false, pan: 0 },
      vocals: { gain: 1, mute: false, solo: false, pan: 0 },
    },
  }),
  Object.freeze({
    id: "instrumental",
    label: "Instrumental Backing",
    description: "Acoustic/synth backing at balanced gain",
    channels: {
      drums: { gain: 0.95, mute: false, solo: false, pan: -0.05 },
      bass: { gain: 1.0, mute: false, solo: false, pan: 0 },
      other: { gain: 1.1, mute: false, solo: false, pan: 0.08 },
      vocals: { gain: 1, mute: true, solo: false, pan: 0 },
    },
  }),
]);

export const DECK_SAMPLES = Object.freeze([
  Object.freeze({
    id: "ccby-chorus",
    label: "CC BY Song · Chorus",
    badge: "15.5–23.3s · Sung Vocals + Band",
    kind: "song",
    offsetSec: 15.5,
  }),
  Object.freeze({
    id: "ccby-opening",
    label: "CC BY Song · Opening",
    badge: "0.0–7.8s · Spoken Intro + Riff",
    kind: "song",
    offsetSec: 0,
  }),
  Object.freeze({
    id: "synth-groove",
    label: "Synth + Bass Groove",
    badge: "7.8s · Procedural 4-Stem Mix",
    kind: "synthetic",
    offsetSec: 0,
  }),
]);

export function clampNumber(value, min, max, fallback = min) {
  const n = Number(value);
  if (!Number.isFinite(n)) return fallback;
  return Math.max(min, Math.min(max, n));
}

export function formatTimeSec(seconds) {
  const s = Math.max(0, Number(seconds) || 0);
  const mins = Math.floor(s / 60);
  const rem = s - mins * 60;
  return `${String(mins).padStart(2, "0")}:${rem.toFixed(2).padStart(5, "0")}`;
}

export function gainToDbText(gainLinear) {
  const g = clampNumber(gainLinear, 0, 2, 1);
  if (g <= 0.0001) return "-∞ dB (0%)";
  const db = 20 * Math.log10(g);
  const sign = db > 0.05 ? "+" : "";
  return `${sign}${db.toFixed(1)} dB (${Math.round(g * 100)}%)`;
}

export function panToAriaText(pan) {
  const p = clampNumber(pan, -1, 1, 0);
  const pct = Math.round(Math.abs(p) * 100);
  if (pct < 2) return "Center";
  return p < 0 ? `${pct}% Left` : `${pct}% Right`;
}

export function createDefaultMixerState() {
  const channels = {};
  for (const name of STEM_NAMES) {
    channels[name] = { gain: 1, mute: false, solo: false, pan: 0 };
  }
  return {
    channels,
    eqLowDb: 0,
    eqMidDb: 0,
    eqHighDb: 0,
    masterGain: 1,
    playbackRate: 1,
  };
}

export function computeEffectiveStemGain(mixerState, stemName) {
  const ch = mixerState?.channels?.[stemName];
  if (!ch) return 0;
  const anySolo = STEM_NAMES.some((n) => Boolean(mixerState?.channels?.[n]?.solo));
  if (anySolo) {
    return ch.solo ? clampNumber(ch.gain, 0, 1.5, 1) : 0;
  }
  if (ch.mute) return 0;
  return clampNumber(ch.gain, 0, 1.5, 1);
}

export function applyPresetToMixer(mixerState, presetId) {
  const preset = MIXER_PRESETS.find((p) => p.id === presetId) || MIXER_PRESETS[0];
  for (const name of STEM_NAMES) {
    const src = preset.channels[name];
    mixerState.channels[name] = {
      gain: src.gain,
      mute: src.mute,
      solo: src.solo,
      pan: src.pan,
    };
  }
  return preset;
}

export function measureStereo(l, r) {
  const len = Math.min(l?.length || 0, r?.length || 0);
  if (!len) return { rms: 0, peak: 0, peakDb: "-∞", rmsDb: "-∞" };
  let sum = 0;
  let peak = 0;
  for (let i = 0; i < len; i++) {
    const lv = l[i];
    const rv = r[i];
    sum += lv * lv + rv * rv;
    const al = Math.abs(lv);
    const ar = Math.abs(rv);
    if (al > peak) peak = al;
    if (ar > peak) peak = ar;
  }
  const rms = Math.sqrt(sum / (2 * len));
  return {
    rms,
    peak,
    peakDb: peak > 1e-6 ? `${(20 * Math.log10(peak)).toFixed(1)} dBFS` : "-∞",
    rmsDb: rms > 1e-6 ? `${(20 * Math.log10(rms)).toFixed(1)} dBFS` : "-∞",
  };
}

export function computeStemAnalytics(stems, origL, origR, len) {
  const n = Math.min(len, origL?.length || 0, origR?.length || 0);
  const sumL = new Float32Array(n);
  const sumR = new Float32Array(n);
  const perStem = {};
  let totalRmsSq = 0;

  for (const s of stems || []) {
    const sl = s.l;
    const sr = s.r;
    const m = measureStereo(sl.subarray(0, n), sr.subarray(0, n));
    const rmsSq = m.rms * m.rms;
    totalRmsSq += rmsSq;
    perStem[s.name] = { ...m, rmsSq, sharePct: 0 };
    for (let i = 0; i < n; i++) {
      sumL[i] += sl[i];
      sumR[i] += sr[i];
    }
  }

  for (const name of Object.keys(perStem)) {
    perStem[name].sharePct = totalRmsSq > 1e-12
      ? Math.round((perStem[name].rmsSq / totalRmsSq) * 1000) / 10
      : 0;
  }

  // Reconstruction Pearson correlation + residual energy vs original mix
  let dot = 0;
  let normOrig = 0;
  let normSum = 0;
  let errSq = 0;
  for (let i = 0; i < n; i++) {
    const o = 0.5 * (origL[i] + origR[i]);
    const s = 0.5 * (sumL[i] + sumR[i]);
    const d = o - s;
    dot += o * s;
    normOrig += o * o;
    normSum += s * s;
    errSq += d * d;
  }
  const denom = Math.sqrt(normOrig * normSum);
  const correlation = denom > 1e-12 ? Math.max(-1, Math.min(1, dot / denom)) : 0;
  const residualRms = n > 0 ? Math.sqrt(errSq / n) : 0;
  const origRms = n > 0 ? Math.sqrt(normOrig / n) : 0;
  const reconSnrDb = residualRms > 1e-7 && origRms > 1e-7
    ? 20 * Math.log10(origRms / residualRms)
    : 40;

  return {
    perStem,
    correlation: Math.round(correlation * 10000) / 10000,
    reconSnrDb: Math.round(reconSnrDb * 10) / 10,
  };
}

export function computeWaveformEnvelope(l, r, bins = 240) {
  const n = Math.min(l?.length || 0, r?.length || 0);
  const count = Math.max(16, Math.min(2048, Math.floor(bins)));
  const min = new Float32Array(count);
  const max = new Float32Array(count);
  if (!n) return { min, max, bins: count };

  for (let b = 0; b < count; b++) {
    const s0 = Math.floor((b / count) * n);
    const s1 = Math.max(s0 + 1, Math.floor(((b + 1) / count) * n));
    let lo = 1;
    let hi = -1;
    const step = Math.max(1, Math.floor((s1 - s0) / 64));
    for (let i = s0; i < s1 && i < n; i += step) {
      const v = 0.5 * (l[i] + r[i]);
      if (v < lo) lo = v;
      if (v > hi) hi = v;
    }
    min[b] = lo > hi ? 0 : lo;
    max[b] = lo > hi ? 0 : hi;
  }
  return { min, max, bins: count };
}

export function renderMixedStereo(stems, mixerState, len) {
  const n = Math.max(0, Math.floor(len));
  const outL = new Float32Array(n);
  const outR = new Float32Array(n);
  const master = clampNumber(mixerState?.masterGain, 0, 1.5, 1);

  for (const stem of stems || []) {
    const g = computeEffectiveStemGain(mixerState, stem.name) * master;
    if (g <= 0.0001) continue;
    const pan = clampNumber(mixerState?.channels?.[stem.name]?.pan, -1, 1, 0);
    // Equal-power-friendly stereo balance
    const gainL = g * (pan <= 0 ? 1 : 1 - pan);
    const gainR = g * (pan >= 0 ? 1 : 1 + pan);
    const sl = stem.l;
    const sr = stem.r;
    const lim = Math.min(n, sl.length, sr.length);
    for (let i = 0; i < lim; i++) {
      outL[i] += sl[i] * gainL;
      outR[i] += sr[i] * gainR;
    }
  }

  for (let i = 0; i < n; i++) {
    outL[i] = Math.max(-1, Math.min(1, outL[i]));
    outR[i] = Math.max(-1, Math.min(1, outR[i]));
  }
  return { l: outL, r: outR };
}

export function resampleStereoToMono22k(l, r, fromSr = DEMUCS_SR, toSr = BASIC_PITCH_SR) {
  const n = Math.min(l?.length || 0, r?.length || 0);
  if (!n) return new Float32Array(0);
  if (fromSr === toSr) {
    const mono = new Float32Array(n);
    for (let i = 0; i < n; i++) mono[i] = 0.5 * (l[i] + r[i]);
    return mono;
  }
  const outLen = Math.max(1, Math.round((n * toSr) / fromSr));
  const out = new Float32Array(outLen);
  const ratio = fromSr / toSr;
  for (let i = 0; i < outLen; i++) {
    const pos = i * ratio;
    const idx = Math.floor(pos);
    const frac = pos - idx;
    const idx1 = Math.min(n - 1, idx + 1);
    const m0 = 0.5 * (l[idx] + r[idx]);
    const m1 = 0.5 * (l[idx1] + r[idx1]);
    out[i] = m0 + (m1 - m0) * frac;
  }
  return out;
}

export function peakNormalizeMono(mono, targetPeak = 0.88, minPeak = 0.005) {
  if (!mono || !mono.length) return new Float32Array(0);
  let peak = 0;
  for (let i = 0; i < mono.length; i++) {
    const a = Math.abs(mono[i]);
    if (a > peak) peak = a;
  }
  const out = new Float32Array(mono.length);
  if (peak <= minPeak) {
    out.set(mono);
    return out;
  }
  const gain = targetPeak / peak;
  for (let i = 0; i < mono.length; i++) {
    out[i] = Math.max(-1, Math.min(1, mono[i] * gain));
  }
  return out;
}

export function encodeWav16BitStereo(l, r, sr = DEMUCS_SR) {
  const n = Math.min(l?.length || 0, r?.length || 0);
  const dataBytes = n * 4; // 2 channels * 2 bytes/sample
  const buf = new ArrayBuffer(44 + dataBytes);
  const dv = new DataView(buf);
  const writeStr = (off, str) => {
    for (let i = 0; i < str.length; i++) dv.setUint8(off + i, str.charCodeAt(i));
  };
  writeStr(0, "RIFF");
  dv.setUint32(4, 36 + dataBytes, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  dv.setUint32(16, 16, true);
  dv.setUint16(20, 1, true); // PCM
  dv.setUint16(22, 2, true); // Stereo
  dv.setUint32(24, sr, true);
  dv.setUint32(28, sr * 4, true);
  dv.setUint16(32, 4, true);
  dv.setUint16(34, 16, true);
  writeStr(36, "data");
  dv.setUint32(40, dataBytes, true);

  let off = 44;
  for (let i = 0; i < n; i++) {
    const sl = Math.max(-1, Math.min(1, l[i]));
    const srVal = Math.max(-1, Math.min(1, r[i]));
    dv.setInt16(off, Math.round(sl * 32767), true);
    dv.setInt16(off + 2, Math.round(srVal * 32767), true);
    off += 4;
  }
  return new Uint8Array(buf);
}

// ── Synthetic 4-Stem Groove Generator (Zero extra audio assets) ─────────────

function mulberry32(seed) {
  let t = seed >>> 0;
  return () => {
    t += 0x6d2b79f5;
    let r = Math.imul(t ^ (t >>> 15), 1 | t);
    r ^= r + Math.imul(r ^ (r >>> 7), 61 | r);
    return ((r ^ (r >>> 14)) >>> 0) / 4294967296;
  };
}

export function midiToFreq(midi) {
  return 440 * Math.pow(2, (midi - 69) / 12);
}

const NOTE_PC = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];
const FLAT_PC = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"];

export function midiToName(m) {
  const idx = ((Math.round(m) % 12) + 12) % 12;
  return NOTE_PC[idx] + (Math.floor(Math.round(m) / 12) - 1);
}

export function synthesizeGrooveMultitrack(len = DEMUCS_SEG, sr = DEMUCS_SR) {
  const drumsL = new Float32Array(len);
  const drumsR = new Float32Array(len);
  const bassL = new Float32Array(len);
  const bassR = new Float32Array(len);
  const otherL = new Float32Array(len);
  const otherR = new Float32Array(len);
  const vocalsL = new Float32Array(len);
  const vocalsR = new Float32Array(len);

  const rand = mulberry32(20261129);
  const bpm = 116;
  const beatSec = 60 / bpm;

  // 1. Drums: Kick on beats 0, 2; Snare on 1, 3; 8th-note hi-hats
  const totalBeats = Math.floor((len / sr) / beatSec);
  for (let b = 0; b < totalBeats; b++) {
    const t0 = b * beatSec;
    const s0 = Math.floor(t0 * sr);
    if (b % 2 === 0) {
      // Kick drum pitch drop 135 Hz -> 46 Hz
      const kLen = Math.min(len - s0, Math.floor(0.22 * sr));
      for (let i = 0; i < kLen; i++) {
        const t = i / sr;
        const f = 46 + 92 * Math.exp(-t * 28);
        const env = Math.exp(-t * 14);
        const val = 0.55 * env * Math.sin(2 * Math.PI * f * t);
        drumsL[s0 + i] += val;
        drumsR[s0 + i] += val;
      }
    } else {
      // Snare burst
      const snLen = Math.min(len - s0, Math.floor(0.16 * sr));
      for (let i = 0; i < snLen; i++) {
        const t = i / sr;
        const env = Math.exp(-t * 22);
        const tone = 0.24 * Math.sin(2 * Math.PI * 190 * t);
        const noise = 0.28 * (rand() * 2 - 1);
        const val = env * (tone + noise);
        drumsL[s0 + i] += val * 0.95;
        drumsR[s0 + i] += val * 1.05;
      }
    }
    // Two 8th-note hats per beat
    for (let h = 0; h < 2; h++) {
      const hs = Math.floor((t0 + h * beatSec * 0.5) * sr);
      const hLen = Math.min(len - hs, Math.floor(0.055 * sr));
      for (let i = 0; i < hLen; i++) {
        const t = i / sr;
        const env = Math.exp(-t * 75);
        const n1 = rand() * 2 - 1;
        const hp = n1 * Math.sin(2 * Math.PI * 6800 * t);
        const val = 0.14 * env * hp;
        drumsL[hs + i] += val * 0.85;
        drumsR[hs + i] += val * 1.15;
      }
    }
  }

  // 2. Bass: C2 - G1 - A1 - F1 progression
  const bassNotes = [36, 36, 43, 36, 33, 33, 40, 33, 29, 29, 36, 29, 31, 31, 38, 31];
  const stepSec = beatSec;
  for (let idx = 0; idx < bassNotes.length; idx++) {
    const start = Math.floor(idx * stepSec * sr);
    if (start >= len) break;
    const durSamples = Math.min(len - start, Math.floor(stepSec * 0.88 * sr));
    const f = midiToFreq(bassNotes[idx]);
    for (let i = 0; i < durSamples; i++) {
      const t = i / sr;
      const env = Math.min(1, t / 0.012) * Math.exp(-t * 3.2);
      const sig = 0.34 * env *
        (Math.sin(2 * Math.PI * f * t) + 0.35 * Math.sin(4 * Math.PI * f * t));
      bassL[start + i] += sig;
      bassR[start + i] += sig;
    }
  }

  // 3. Other (Keys chords: Cmaj7 -> Am7 -> Fmaj7 -> G6)
  const chords = [
    [60, 64, 67, 71],
    [57, 60, 64, 67],
    [53, 57, 60, 64],
    [55, 59, 62, 64],
  ];
  const barSec = beatSec * 4;
  for (let c = 0; c < chords.length; c++) {
    const start = Math.floor(c * barSec * sr);
    if (start >= len) break;
    const durSamples = Math.min(len - start, Math.floor(barSec * 0.94 * sr));
    for (const midi of chords[c]) {
      const f = midiToFreq(midi);
      const pan = ((midi % 5) - 2) * 0.12;
      for (let i = 0; i < durSamples; i++) {
        const t = i / sr;
        const env = Math.min(1, t / 0.02) * Math.exp(-t * 1.4);
        const w = 0.1 * env * (Math.sin(2 * Math.PI * f * t) + 0.2 * Math.sin(4 * Math.PI * f * t));
        otherL[start + i] += w * (1 - Math.max(0, pan));
        otherR[start + i] += w * (1 + Math.min(0, pan));
      }
    }
  }

  // 4. Vocals-register melodic lead line (C5 -> E5 -> G5 -> E5 -> D5 -> C5)
  const melody = [
    [72, 0.25, 0.7],
    [76, 1.0, 0.65],
    [79, 1.75, 0.85],
    [76, 2.75, 0.6],
    [74, 3.5, 0.75],
    [72, 4.35, 0.95],
    [74, 5.4, 0.65],
    [76, 6.15, 0.95],
  ];
  for (const [midi, startSec, durSec] of melody) {
    const s0 = Math.floor(startSec * sr);
    const dLen = Math.min(len - s0, Math.floor(durSec * sr));
    const f0 = midiToFreq(midi);
    for (let i = 0; i < dLen; i++) {
      const t = i / sr;
      const vib = 1 + 0.0045 * Math.sin(2 * Math.PI * 5.4 * t);
      const env = Math.min(1, t / 0.025) * Math.min(1, (dLen - i) / (0.04 * sr)) *
        Math.exp(-t * 0.7);
      const val = 0.26 * env *
        (Math.sin(2 * Math.PI * f0 * vib * t) + 0.28 * Math.sin(4 * Math.PI * f0 * vib * t));
      vocalsL[s0 + i] += val;
      vocalsR[s0 + i] += val;
    }
  }

  const ch0 = new Float32Array(len);
  const ch1 = new Float32Array(len);
  let peak = 0;
  for (let i = 0; i < len; i++) {
    ch0[i] = drumsL[i] + bassL[i] + otherL[i] + vocalsL[i];
    ch1[i] = drumsR[i] + bassR[i] + otherR[i] + vocalsR[i];
    peak = Math.max(peak, Math.abs(ch0[i]), Math.abs(ch1[i]));
  }
  const scale = peak > 0.88 ? 0.88 / peak : 1;
  if (scale < 1) {
    for (let i = 0; i < len; i++) {
      ch0[i] *= scale;
      ch1[i] *= scale;
      drumsL[i] *= scale;
      drumsR[i] *= scale;
      bassL[i] *= scale;
      bassR[i] *= scale;
      otherL[i] *= scale;
      otherR[i] *= scale;
      vocalsL[i] *= scale;
      vocalsR[i] *= scale;
    }
  }

  return {
    ch0,
    ch1,
    len,
    durationSec: len / sr,
    refStems: [
      { name: "drums", l: drumsL, r: drumsR },
      { name: "bass", l: bassL, r: bassR },
      { name: "other", l: otherL, r: otherR },
      { name: "vocals", l: vocalsL, r: vocalsR },
    ],
  };
}

// ── Basic Pitch Note Decoding, Key/BPM Estimation & SMF Type-0 MIDI ─────────

export function pickMidiNotes(
  roll,
  { noteThresh = 0.3, onsetThresh = 0.45, minFrames = 3 } = {},
) {
  if (!roll || !roll.note || !roll.onset) return [];
  const { note, onset, frames, keys, midiLow, frameSec } = roll;
  const notes = [];
  for (let k = 0; k < keys; k++) {
    let active = false;
    let startF = 0;
    let peak = 0;
    let gap = 0;
    for (let f = 0; f < frames; f++) {
      const nv = note[f * keys + k];
      const ov = onset[f * keys + k];
      if (!active) {
        if (ov >= onsetThresh && nv >= noteThresh) {
          active = true;
          startF = f;
          peak = nv;
          gap = 0;
        }
      } else {
        peak = Math.max(peak, nv);
        if (nv < noteThresh) {
          gap += 1;
          if (gap >= 2) {
            const endF = f - gap;
            if (endF - startF >= minFrames) {
              const midi = midiLow + k;
              notes.push({
                midi,
                name: midiToName(midi),
                startSec: +(startF * frameSec).toFixed(3),
                durSec: +((endF - startF) * frameSec).toFixed(3),
                conf: +Math.min(1, peak).toFixed(2),
              });
            }
            active = false;
          }
        } else {
          gap = 0;
        }
      }
    }
    if (active && frames - startF >= minFrames) {
      const midi = midiLow + k;
      notes.push({
        midi,
        name: midiToName(midi),
        startSec: +(startF * frameSec).toFixed(3),
        durSec: +((frames - startF) * frameSec).toFixed(3),
        conf: +Math.min(1, peak).toFixed(2),
      });
    }
  }
  return notes.sort((a, b) => a.startSec - b.startSec || a.midi - b.midi);
}

const KS_MAJOR = [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88];
const KS_MINOR = [6.33, 2.68, 3.52, 5.38, 2.6, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17];

function pearson12(a, b) {
  let ma = 0;
  let mb = 0;
  for (let i = 0; i < 12; i++) {
    ma += a[i];
    mb += b[i];
  }
  ma /= 12;
  mb /= 12;
  let num = 0;
  let da = 0;
  let db = 0;
  for (let i = 0; i < 12; i++) {
    const xa = a[i] - ma;
    const xb = b[i] - mb;
    num += xa * xb;
    da += xa * xa;
    db += xb * xb;
  }
  return da > 0 && db > 0 ? num / Math.sqrt(da * db) : 0;
}

export function estimateKey(notes) {
  if (!notes || !notes.length) return { label: "Undetermined", score: 0 };
  const weights = new Float64Array(12);
  for (const n of notes) {
    weights[((n.midi % 12) + 12) % 12] += Math.max(0.05, n.durSec) * (n.conf || 0.7);
  }
  let best = { label: "C major", score: -2 };
  for (let root = 0; root < 12; root++) {
    const rot = new Float64Array(12);
    for (let i = 0; i < 12; i++) rot[i] = weights[(root + i) % 12];
    const maj = pearson12(rot, KS_MAJOR);
    const min = pearson12(rot, KS_MINOR);
    const majName = [1, 3, 5, 8, 10].includes(root) ? FLAT_PC[root] : NOTE_PC[root];
    const minName = [3, 8, 10].includes(root) ? FLAT_PC[root] : NOTE_PC[root];
    if (maj > best.score) best = { label: `${majName} major`, score: +maj.toFixed(2) };
    if (min > best.score) best = { label: `${minName} minor`, score: +min.toFixed(2) };
  }
  return best;
}

export function estimateTempo(notes, fallbackBpm = 116) {
  if (!notes || notes.length < 3) return { bpm: fallbackBpm, confidence: "low" };
  const starts = notes.map((n) => n.startSec).sort((a, b) => a - b);
  const attacks = [starts[0]];
  for (let i = 1; i < starts.length; i++) {
    if (starts[i] - attacks[attacks.length - 1] > 0.055) attacks.push(starts[i]);
  }
  if (attacks.length < 3) return { bpm: fallbackBpm, confidence: "low" };

  const hist = new Map();
  for (let i = 0; i < attacks.length - 1; i++) {
    for (let j = i + 1; j < Math.min(attacks.length, i + 4); j++) {
      const dt = attacks[j] - attacks[i];
      if (dt < 0.12 || dt > 1.8) continue;
      let bpm = 60 / dt;
      while (bpm < 72) bpm *= 2;
      while (bpm > 168) bpm /= 2;
      const bucket = Math.round(bpm / 2) * 2;
      hist.set(bucket, (hist.get(bucket) || 0) + (j === i + 1 ? 2 : 1));
    }
  }
  if (!hist.size) return { bpm: fallbackBpm, confidence: "low" };
  let bestBpm = fallbackBpm;
  let bestVotes = 0;
  let totalVotes = 0;
  for (const [b, v] of hist.entries()) {
    totalVotes += v;
    const smooth = v + (hist.get(b - 2) || 0) * 0.5 + (hist.get(b + 2) || 0) * 0.5;
    if (smooth > bestVotes) {
      bestVotes = smooth;
      bestBpm = b;
    }
  }
  return {
    bpm: Math.max(60, Math.min(180, Math.round(bestBpm))),
    confidence: bestVotes / Math.max(1, totalVotes) > 0.45 ? "medium" : "low",
  };
}

export function quantizeNotes(notes, { bpm = 120, grid = "off" } = {}) {
  if (!notes || !notes.length || grid === "off") {
    return (notes || []).map((n) => ({ ...n, endSec: +(n.startSec + n.durSec).toFixed(3) }));
  }
  const subdiv = grid === "1/4" ? 1 : grid === "1/16" ? 4 : 2;
  const stepSec = (60 / clampNumber(bpm, 40, 240, 120)) / subdiv;
  return notes.map((n) => {
    const qStart = Math.max(0, Math.round(n.startSec / stepSec) * stepSec);
    const qDur = Math.max(stepSec, Math.round(n.durSec / stepSec) * stepSec);
    return {
      ...n,
      startSec: +qStart.toFixed(3),
      durSec: +qDur.toFixed(3),
      endSec: +(qStart + qDur).toFixed(3),
    };
  });
}

function writeVLQ(out, val) {
  let v = Math.max(0, Math.floor(val));
  const bytes = [v & 0x7f];
  v >>= 7;
  while (v > 0) {
    bytes.push((v & 0x7f) | 0x80);
    v >>= 7;
  }
  for (let i = bytes.length - 1; i >= 0; i--) out.push(bytes[i]);
}

export function encodeSmfType0Midi(
  notes,
  { bpm = 120, trackName = "Stem Deck Transcription" } = {},
) {
  const tpq = 480;
  const safeBpm = clampNumber(bpm, 40, 240, 120);
  const usPerQuarter = Math.round(60_000_000 / safeBpm);
  const ticksPerSec = (tpq * safeBpm) / 60;
  const safeName = String(trackName || "Stem Deck").replace(/[^\x20-\x7e]/g, "").slice(0, 64);

  const track = [];
  // Track Name meta event
  writeVLQ(track, 0);
  track.push(0xff, 0x03, safeName.length);
  for (let i = 0; i < safeName.length; i++) track.push(safeName.charCodeAt(i) & 0x7f);
  // Set Tempo meta event
  writeVLQ(track, 0);
  track.push(
    0xff,
    0x51,
    0x03,
    (usPerQuarter >> 16) & 0xff,
    (usPerQuarter >> 8) & 0xff,
    usPerQuarter & 0xff,
  );
  // Program Change: Acoustic Grand Piano
  writeVLQ(track, 0);
  track.push(0xc0, 0x00);

  const events = [];
  for (const n of notes || []) {
    const pitch = Math.max(21, Math.min(108, Math.round(n.midi)));
    const vel = Math.max(40, Math.min(127, Math.round((n.conf || 0.75) * 120)));
    const onTick = Math.max(0, Math.round(n.startSec * ticksPerSec));
    const offTick = Math.max(
      onTick + Math.round(tpq / 8),
      Math.round((n.startSec + n.durSec) * ticksPerSec),
    );
    events.push({ tick: onTick, order: 1, status: 0x90, pitch, vel });
    events.push({ tick: offTick, order: 0, status: 0x80, pitch, vel: 0 });
  }
  events.sort((a, b) => a.tick - b.tick || a.order - b.order || a.pitch - b.pitch);

  let prevTick = 0;
  for (const ev of events) {
    writeVLQ(track, Math.max(0, ev.tick - prevTick));
    track.push(ev.status, ev.pitch, ev.vel);
    prevTick = ev.tick;
  }

  // End of Track
  writeVLQ(track, 0);
  track.push(0xff, 0x2f, 0x00);

  const out = [];
  const pushU16 = (v) => out.push((v >> 8) & 0xff, v & 0xff);
  const pushU32 = (v) => out.push((v >>> 24) & 0xff, (v >>> 16) & 0xff, (v >>> 8) & 0xff, v & 0xff);
  const pushAscii = (s) => {
    for (let i = 0; i < s.length; i++) out.push(s.charCodeAt(i) & 0x7f);
  };

  pushAscii("MThd");
  pushU32(6);
  pushU16(0);
  pushU16(1);
  pushU16(tpq);
  pushAscii("MTrk");
  pushU32(track.length);
  for (let i = 0; i < track.length; i++) out.push(track[i]);

  const bytes = new Uint8Array(out);
  return {
    bytes,
    eventCount: events.length,
    noteCount: (notes || []).length,
  };
}

// ── OWASP Formula-Safe CSV & Telemetry JSON Exports ──────────────────────────

export const EXPORT_CSV_COLUMNS = Object.freeze([
  "index",
  "stem",
  "midi",
  "note_name",
  "start_sec",
  "duration_sec",
  "confidence",
]);

export function escapeCsvCell(value) {
  let s = String(value ?? "");
  if (/^[\s\u0000-\u001f]*[=+\-@\t\r]/.test(s)) {
    s = `'${s}`;
  }
  if (/[",\r\n]/.test(s)) {
    return `"${s.replaceAll('"', '""')}"`;
  }
  return s;
}

export function formatNotesCsv(notes, { stem = "vocals" } = {}) {
  const lines = [EXPORT_CSV_COLUMNS.join(",")];
  (notes || []).forEach((n, idx) => {
    const row = [
      idx + 1,
      stem,
      n.midi,
      n.name,
      Number(n.startSec).toFixed(3),
      Number(n.durSec).toFixed(3),
      Number(n.conf).toFixed(2),
    ].map(escapeCsvCell);
    lines.push(row.join(","));
  });
  return `${lines.join("\r\n")}\r\n`;
}

export function formatStemDeckJson({
  sourceTitle,
  sampleId,
  offsetSec,
  durationSec,
  mixerState,
  analytics,
  transcribedStem,
  midiNotes,
  keyEstimate,
  tempoEstimate,
  timings,
}) {
  return JSON.stringify(
    {
      app: "Stem Deck — Stem Splitter & Karaoke Remix Deck",
      schemaVersion: 1,
      pipeline: {
        stage1: {
          upstreamModel: DEMUCS_MODEL_ID,
          baseArchitecture: DEMUCS_UPSTREAM,
          runtime: DEMUCS_RUNTIME,
          dtype: DEMUCS_DTYPE,
          sizeMB: DEMUCS_SIZE_MB,
          sampleRateHz: DEMUCS_SR,
        },
        stage2: {
          upstreamModel: BASIC_PITCH_MODEL_ID,
          baseArchitecture: BASIC_PITCH_UPSTREAM,
          runtime: BASIC_PITCH_RUNTIME,
          dtype: BASIC_PITCH_DTYPE,
          sizeMB: BASIC_PITCH_SIZE_MB,
          sampleRateHz: BASIC_PITCH_SR,
        },
        upstreamModel: `${DEMUCS_MODEL_ID} + ${BASIC_PITCH_MODEL_ID}`,
      },
      source: {
        title: sourceTitle || "",
        sampleId: sampleId || null,
        offsetSec: Number(offsetSec || 0),
        durationSec: Number(durationSec || 0),
      },
      mixerState,
      analytics,
      transcription: {
        stem: transcribedStem || null,
        key: keyEstimate || null,
        tempo: tempoEstimate || null,
        noteCount: (midiNotes || []).length,
        notes: midiNotes || [],
      },
      timings: timings || {},
    },
    null,
    2,
  );
}
