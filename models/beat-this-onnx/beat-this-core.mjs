// Pure DSP, procedural groove synthesis, Beat This! log-mel & chunking math,
// peak-picking refractory-window ablation, 5-perturbation rhythm stress suite,
// MIR +/-70 ms F-measure scoring, Basic Pitch MIDI quantization, and WAV/MID/CSV/JSON
// encoders for Beat This! ONNX (musetric/beat-this-onnx, MIT).
//
// Zero DOM or CDN dependencies — cleanly importable in browsers, Web Workers, and Node 22 tests.

export const SAMPLE_RATE = 22050;
export const N_FFT = 1024;
export const HOP_LENGTH = 441;
export const STFT_PAD = 512;
export const N_BINS = 513;
export const N_MELS = 128;
export const CHUNK_SIZE = 1500;
export const BORDER_SIZE = 6;
export const FPS = 50;
export const LOG_MULTIPLIER = 1000;

export const BEAT_THIS_ONNX_BYTES = 190649026;
export const MEL_FILTERBANK_BYTES = 262656;
export const MODEL_SIZE_BYTES = BEAT_THIS_ONNX_BYTES + MEL_FILTERBANK_BYTES; // 190,911,682 B
export const MODEL_SIZE_EXACT_MB = 190.91;
export const MODEL_SIZE_MB = 190.9;
export const MODEL_DTYPE = "fp32";

export const BASIC_PITCH_SIZE_MB = 0.3;
export const BASIC_PITCH_DTYPE = "fp32";
export const COMBINED_PACK_SIZE_MB = 191.2;

export const MAX_UPLOAD_BYTES = 45 * 1024 * 1024;
export const MAX_DURATION_SEC = 90;
export const MAX_MIC_SEC = 12;

export const GROOVE_PRESETS = Object.freeze([
  Object.freeze({
    id: "house-120",
    label: "120 BPM House (4/4)",
    shortLabel: "House 120 · 4/4",
    subtitle: "4/4 · 4 bars · Stereo drum-loop + C maj7 synth",
    bpm: 120,
    meter: 4,
    bars: 4,
    key: "C maj7",
    description:
      "Stereo four-on-the-floor kick, 2 & 4 snare, offbeat hi-hats, octave bass, and warm electric-piano chords at 120 BPM (mean-downmixed to 22.05 kHz mono).",
  }),
  Object.freeze({
    id: "funk-104",
    label: "104 BPM Funk Break (4/4)",
    shortLabel: "Funk 104 · 4/4",
    subtitle: "4/4 · 4 bars · Syncopated funk break + Rhodes",
    bpm: 104,
    meter: 4,
    bars: 4,
    key: "E min7",
    description:
      "Pocket funk drum break with syncopated kick pickups, snappy 2 & 4 snare, ghost notes, sixteenth hi-hats, slap bass, and E min7 Rhodes stabs at 104 BPM.",
  }),
  Object.freeze({
    id: "waltz-110",
    label: "110 BPM Waltz (3/4)",
    shortLabel: "Waltz 110 · 3/4",
    subtitle: "3/4 · 6 bars · Triple-meter OOM-PAH-PAH",
    bpm: 110,
    meter: 3,
    bars: 6,
    key: "C major",
    description:
      "Acoustic triple-meter 3/4 waltz: deep bass & kick accent on Beat 1 followed by crisp piano triads and brush hats on Beats 2 and 3.",
  }),
  Object.freeze({
    id: "odd-5-4-116",
    label: "116 BPM Odd-Meter (5/4)",
    shortLabel: "Odd-Meter 116 · 5/4",
    subtitle: "5/4 · 4 bars · 3+2 jazz groove + piano vamp",
    bpm: 116,
    meter: 5,
    bars: 4,
    key: "D min9",
    description:
      "Asymmetric 5/4 (3+2) groove with crash & low bass anchor on Beat 1, jazz ride & snare across Beats 2-3, secondary accent on Beat 4, and light Beat 5 turnaround.",
  }),
  Object.freeze({
    id: "breakbeat-138",
    label: "138 BPM Breakbeat (4/4)",
    shortLabel: "Breakbeat 138 · 4/4",
    subtitle: "4/4 · 4 bars · Fast Amen break + sub bass",
    bpm: 138,
    meter: 4,
    bars: 4,
    key: "A minor",
    description:
      "Fast syncopated 138 BPM breakbeat with double kicks, ghost snares, resonant sub bass, and staccato synth chords.",
  }),
]);

export const LEDGERED_AUDIO_PROBES = Object.freeze([
  Object.freeze({
    id: "basic-pitch-chords",
    label: "Piano Chords (WAV)",
    shortLabel: "Basic Pitch Chords",
    relFromModelRoot: "../basic-pitch-transcription/sample-chords.wav",
    relFromSubroute: "../../basic-pitch-transcription/sample-chords.wav",
    credit: "Reused from models/basic-pitch-transcription/sample-chords.wav (first-party synthesized chords)",
    description:
      "Drumless polyphonic piano chord progression reused from Basic Pitch — tests beat/downbeat tracking without percussion.",
  }),
  Object.freeze({
    id: "basic-pitch-duet",
    label: "Two-Hand Duet (WAV)",
    shortLabel: "Basic Pitch Duet",
    relFromModelRoot: "../basic-pitch-transcription/sample-duet.wav",
    relFromSubroute: "../../basic-pitch-transcription/sample-duet.wav",
    credit: "Reused from models/basic-pitch-transcription/sample-duet.wav (first-party synthesized duet)",
    description:
      "Polyphonic two-hand bass + melody duet reused from Basic Pitch — rich multi-voice harmonic test for Stage 2 MIDI quantization.",
  }),
  Object.freeze({
    id: "jfk-speech",
    label: "JFK Speech Cadence (WAV)",
    shortLabel: "JFK Speech Probe",
    relFromModelRoot: "../whisper-speech-to-text/jfk.wav",
    relFromSubroute: "../../whisper-speech-to-text/jfk.wav",
    credit: "Reused from models/whisper-speech-to-text/jfk.wav (20 Jan 1961 inaugural address, Public Domain)",
    description:
      "Unaccompanied speech-cadence negative/edge probe (public domain JFK excerpt) showing honest low/sparse beat activation when no musical pulse is present.",
  }),
]);

export const PERTURBATION_SPECS = Object.freeze([
  Object.freeze({
    id: "double-time-1-4x",
    label: "Double-Time (1.4×)",
    shortLabel: "1.4× Fast",
    description: "Time-compressed 1.4× faster playback speed (e.g. 120 → 168 BPM) testing fast tempo tracking and half-time octave stability.",
  }),
  Object.freeze({
    id: "half-time-0-65x",
    label: "Half-Time (0.65×)",
    shortLabel: "0.65× Slow",
    description: "Time-stretched 0.65× slower playback speed (e.g. 120 → 78 BPM) testing slow groove lock and double-time octave stability.",
  }),
  Object.freeze({
    id: "micro-swing-30ms",
    label: "±30 ms Micro-Swing",
    shortLabel: "±30 ms Jitter",
    description: "Deterministic ±30 ms beat-level rubato/swing timing warp testing neural tracker resilience to humanised groove drift.",
  }),
  Object.freeze({
    id: "kick-cut-12db",
    label: "-12 dB Kick Cut (Hi-Hat)",
    shortLabel: "-12 dB Kick",
    description: "320 Hz high-pass shelf suppressing sub-bass kick energy by -12 dB so tracking must rely on hi-hats, snares, and upper harmonics.",
  }),
  Object.freeze({
    id: "crowd-ambience-6db",
    label: "+6 dB Crowd Ambience",
    shortLabel: "+6 dB Crowd",
    description: "Pink-shaped venue chatter and crowd claps boosted by +6 dB simulating a noisy club or handheld field recording.",
  }),
]);

export const PEAK_ABLATION_PRESETS = Object.freeze([
  Object.freeze({
    id: "default",
    label: "Model Default (thr 0.0 · r=3 / 60 ms)",
    peakThreshold: 0.0,
    peakRadius: 3,
    deduplicateWidth: 1,
    note: "Exact musetric config.json defaults (peakKernel=7 -> radius=3 frames = 60 ms, threshold=0.0 -> p=0.50).",
  }),
  Object.freeze({
    id: "permissive",
    label: "Permissive / Short Refractory (thr -5.5 · r=1 / 20 ms)",
    peakThreshold: -5.5,
    peakRadius: 1,
    deduplicateWidth: 0,
    note: "Low logit bar + 20 ms refractory window admits inter-beat side-lobes and double-triggered peaks.",
  }),
  Object.freeze({
    id: "strict",
    label: "Strict / Wide Refractory (thr +6.5 · r=10 / 200 ms)",
    peakThreshold: 6.5,
    peakRadius: 10,
    deduplicateWidth: 2,
    note: "High logit bar (p >= 0.998) + 200 ms lockout drops softer beats and breaks bar grouping.",
  }),
]);

export function getPresetById(id) {
  return GROOVE_PRESETS.find((p) => p.id === id) || GROOVE_PRESETS[0];
}

export function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

export function formatTimeSec(sec) {
  const s = Math.max(0, Number.isFinite(sec) ? sec : 0);
  const m = Math.floor(s / 60);
  const rem = s - m * 60;
  return `${m}:${rem < 10 ? "0" : ""}${rem.toFixed(2)}`;
}

const NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];
export function midiToName(midi) {
  const m = Math.round(clamp(midi, 0, 127));
  return `${NOTE_NAMES[m % 12]}${Math.floor(m / 12) - 1}`;
}

export function rmsDb(pcm) {
  if (!pcm || pcm.length === 0) return -96;
  let sum = 0;
  for (let i = 0; i < pcm.length; i++) sum += pcm[i] * pcm[i];
  const rms = Math.sqrt(sum / pcm.length);
  return rms > 1e-6 ? +(20 * Math.log10(rms)).toFixed(1) : -96;
}

/** Arithmetic-mean channel downmix matching Beat This! Audio2Frames (`downmix: "mean"`). */
export function downmixMeanChannels(channels) {
  if (!Array.isArray(channels) || channels.length === 0) return new Float32Array(0);
  if (channels.length === 1) return Float32Array.from(channels[0]);
  const n = channels[0].length;
  const out = new Float32Array(n);
  const scale = 1 / channels.length;
  for (let c = 0; c < channels.length; c++) {
    const ch = channels[c];
    for (let i = 0; i < n; i++) out[i] += ch[i] * scale;
  }
  return out;
}

// ── 1. Deterministic Stereo Procedural Groove Synthesizer (Zero Audio Files) ─

export function synthesizeGroovePreset(presetId) {
  const preset = getPresetById(presetId);
  const { id, bpm, meter, bars } = preset;
  const sr = SAMPLE_RATE;
  const beatSec = 60 / bpm;
  const totalSec = bars * meter * beatSec;
  const n = Math.floor(totalSec * sr);
  const stereoL = new Float32Array(n);
  const stereoR = new Float32Array(n);

  const groundTruthBeats = [];
  const groundTruthDownbeats = [];
  for (let bar = 0; bar < bars; bar++) {
    for (let b = 0; b < meter; b++) {
      const t = +((bar * meter + b) * beatSec).toFixed(4);
      groundTruthBeats.push(t);
      if (b === 0) groundTruthDownbeats.push(t);
    }
  }

  let seed =
    id === "house-120"
      ? 1337
      : id === "funk-104"
        ? 5150
        : id === "waltz-110"
          ? 9001
          : id === "odd-5-4-116"
            ? 5454
            : 7331;
  const rand = () => {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    return (seed / 0xffffffff) * 2 - 1;
  };

  const mixSample = (idx, sample, pan = 0) => {
    const p = clamp(pan, -1, 1);
    const lGain = 0.5 * (1 - p * 0.45) * 2;
    const rGain = 0.5 * (1 + p * 0.45) * 2;
    stereoL[idx] += sample * lGain;
    stereoR[idx] += sample * rGain;
  };

  const addKick = (t0, amp, fStart = 155, fEnd = 46, decay = 13) => {
    const s0 = Math.floor(t0 * sr);
    const dur = Math.floor(0.22 * sr);
    let ph = 0;
    for (let i = 0; i < dur && s0 + i < n; i++) {
      if (s0 + i < 0) continue;
      const t = i / sr;
      const f = fEnd + (fStart - fEnd) * Math.exp(-t * 28);
      ph += (2 * Math.PI * f) / sr;
      const v = amp * (Math.exp(-t * decay) * Math.sin(ph) + 0.2 * Math.exp(-t * 95) * rand());
      mixSample(s0 + i, v, 0);
    }
  };

  const addSnare = (t0, amp, tone = 195, decay = 18, pan = 0.08) => {
    const s0 = Math.floor(t0 * sr);
    const dur = Math.floor(0.18 * sr);
    for (let i = 0; i < dur && s0 + i < n; i++) {
      if (s0 + i < 0) continue;
      const t = i / sr;
      const v =
        amp *
        (0.48 * Math.sin(2 * Math.PI * tone * t) * Math.exp(-t * 26) +
          0.65 * rand() * Math.exp(-t * decay));
      mixSample(s0 + i, v, pan);
    }
  };

  const addHat = (t0, amp, decay = 48, pan = -0.22) => {
    const s0 = Math.floor(t0 * sr);
    const dur = Math.floor(0.095 * sr);
    let prev = 0;
    for (let i = 0; i < dur && s0 + i < n; i++) {
      if (s0 + i < 0) continue;
      const t = i / sr;
      const r = rand();
      const hp = r - prev;
      prev = r;
      mixSample(s0 + i, amp * hp * Math.exp(-t * decay), pan);
    }
  };

  const addRide = (t0, amp, decay = 11, pan = 0.28) => {
    const s0 = Math.floor(t0 * sr);
    const dur = Math.floor(0.32 * sr);
    let prev = 0;
    for (let i = 0; i < dur && s0 + i < n; i++) {
      if (s0 + i < 0) continue;
      const t = i / sr;
      const r = rand();
      const hp = r - prev;
      prev = r;
      const bell = 0.35 * Math.sin(2 * Math.PI * 2640 * t) + 0.25 * Math.sin(2 * Math.PI * 4180 * t);
      mixSample(s0 + i, amp * (0.65 * hp + bell) * Math.exp(-t * decay), pan);
    }
  };

  const addCrash = (t0, amp, pan = 0.18) => {
    const s0 = Math.floor(t0 * sr);
    const dur = Math.floor(0.68 * sr);
    let prev = 0;
    for (let i = 0; i < dur && s0 + i < n; i++) {
      if (s0 + i < 0) continue;
      const t = i / sr;
      const r = rand();
      const hp = r - prev;
      prev = r;
      mixSample(s0 + i, amp * hp * Math.exp(-t * 4.2), pan);
    }
  };

  const addTone = (t0, freqs, durSec, amp, decay = 3.2, attack = 0.008, pan = 0.12) => {
    const s0 = Math.floor(t0 * sr);
    const dur = Math.floor(durSec * sr);
    for (let i = 0; i < dur && s0 + i < n; i++) {
      if (s0 + i < 0) continue;
      const t = i / sr;
      const env = Math.min(1, t / attack) * Math.exp(-t * decay);
      let s = 0;
      for (const f of freqs) {
        s +=
          Math.sin(2 * Math.PI * f * t) +
          0.28 * Math.sin(4 * Math.PI * f * t) +
          0.09 * Math.sin(6 * Math.PI * f * t);
      }
      mixSample(s0 + i, (amp / freqs.length) * env * s, pan);
    }
  };

  if (id === "house-120") {
    const chords = [
      [261.63, 329.63, 392.0, 493.88],
      [220.0, 261.63, 329.63, 392.0],
      [174.61, 220.0, 261.63, 329.63],
      [196.0, 246.94, 293.66, 392.0],
    ];
    const bass = [65.41, 55.0, 43.65, 49.0];
    for (let bar = 0; bar < bars; bar++) {
      const tBar = bar * 4 * beatSec;
      addCrash(tBar, 0.24, 0.2);
      addTone(tBar, chords[bar % 4], 3.7 * beatSec, 0.36, 1.8, 0.008, -0.15);
      for (let b = 0; b < 4; b++) {
        const bt = tBar + b * beatSec;
        addKick(bt, b === 0 ? 0.9 : 0.72);
        if (b === 1 || b === 3) addSnare(bt, 0.48, 210, 20, 0.08);
        addTone(bt + 0.5 * beatSec, [bass[bar % 4], bass[bar % 4] * 2], 0.42 * beatSec, 0.34, 5.0, 0.006, 0);
        addHat(bt, 0.14, 52, -0.25);
        addHat(bt + 0.5 * beatSec, 0.25, 22, 0.25);
      }
    }
  } else if (id === "funk-104") {
    const chords = [
      [329.63, 392.0, 493.88, 587.33],
      [293.66, 349.23, 440.0, 523.25],
      [261.63, 329.63, 392.0, 493.88],
      [246.94, 293.66, 369.99, 440.0],
    ];
    const bass = [82.41, 73.42, 65.41, 61.74];
    for (let bar = 0; bar < bars; bar++) {
      const tBar = bar * 4 * beatSec;
      addCrash(tBar, 0.2, 0.18);
      addKick(tBar + 0 * beatSec, 0.94, 145, 45, 12);
      addTone(tBar + 0 * beatSec, [bass[bar % 4], bass[bar % 4] * 2], 0.75 * beatSec, 0.42, 4.2, 0.006, 0);
      addTone(tBar + 0 * beatSec, chords[bar % 4], 0.65 * beatSec, 0.34, 4.8, 0.006, -0.2);
      addKick(tBar + 0.75 * beatSec, 0.56, 140, 46, 14);
      addSnare(tBar + 1 * beatSec, 0.76, 205, 17, 0.06);
      addTone(tBar + 1.5 * beatSec, chords[bar % 4], 0.45 * beatSec, 0.28, 6.2, 0.005, 0.22);
      addSnare(tBar + 1.75 * beatSec, 0.24, 215, 28, 0.08);
      addKick(tBar + 2.5 * beatSec, 0.78, 140, 46, 13);
      addTone(tBar + 2.5 * beatSec, [bass[bar % 4] * 1.189, bass[bar % 4] * 2.378], 0.55 * beatSec, 0.36, 4.6, 0.006, 0);
      addSnare(tBar + 3 * beatSec, 0.78, 200, 16, 0.06);
      addTone(tBar + 3.5 * beatSec, chords[bar % 4], 0.35 * beatSec, 0.25, 6.5, 0.005, -0.18);
      for (let s = 0; s < 16; s++) {
        const amp = s % 4 === 0 ? 0.22 : s % 2 === 0 ? 0.15 : 0.09;
        addHat(tBar + s * 0.25 * beatSec, amp, s % 4 === 2 ? 28 : 54, -0.26);
      }
    }
  } else if (id === "waltz-110") {
    const chords = [
      [261.63, 329.63, 392.0],
      [174.61, 220.0, 261.63],
      [196.0, 246.94, 293.66],
      [261.63, 329.63, 392.0],
      [220.0, 261.63, 329.63],
      [196.0, 246.94, 293.66],
    ];
    const bass = [65.41, 87.31, 98.0, 65.41, 55.0, 98.0];
    const melody = [523.25, 659.25, 587.33, 523.25, 440.0, 493.88];
    for (let bar = 0; bar < bars; bar++) {
      const tBar = bar * 3 * beatSec;
      const ch = chords[bar % chords.length];
      addKick(tBar, 0.84, 120, 46, 12);
      addTone(tBar, [bass[bar % bass.length], bass[bar % bass.length] * 2], 0.95 * beatSec, 0.48, 2.4, 0.012, 0);
      addTone(tBar, [melody[bar % melody.length]], 1.8 * beatSec, 0.26, 1.8, 0.014, 0.16);
      // Beat 2 (PAH): crisp acoustic triad + light brush hat
      addTone(tBar + 1 * beatSec, ch, 0.65 * beatSec, 0.36, 4.2, 0.012, -0.18);
      addHat(tBar + 1 * beatSec, 0.18, 26, -0.22);
      // Beat 3 (PAH): crisp acoustic triad + light brush hat
      addTone(tBar + 2 * beatSec, ch, 0.6 * beatSec, 0.32, 4.5, 0.012, 0.18);
      addHat(tBar + 2 * beatSec, 0.15, 28, 0.22);
    }
  } else if (id === "odd-5-4-116") {
    // Classic 5/4 (3 + 2) jazz-groove vamp: single unmistakable Bar-1 anchor every 5 beats
    const chords = [
      [293.66, 349.23, 440.0, 523.25], // Dm7
      [220.0, 261.63, 329.63, 392.0], // Am7
      [261.63, 329.63, 392.0, 493.88], // Cmaj7
      [196.0, 246.94, 293.66, 392.0], // G7
    ];
    const bass = [73.42, 55.0, 65.41, 49.0];
    const melody = [587.33, 523.25, 659.25, 587.33];
    for (let bar = 0; bar < bars; bar++) {
      const tBar = bar * 5 * beatSec;
      const ch = chords[bar % 4];
      // Beat 1: sole Bar-1 downbeat anchor (crash + resonant kick + low bass + sustained harmony)
      addCrash(tBar, 0.28, 0.24);
      addKick(tBar, 0.94, 130, 44, 11);
      addTone(tBar, [bass[bar % 4], bass[bar % 4] * 2], 1.7 * beatSec, 0.5, 2.1, 0.01, 0);
      addTone(tBar, [melody[bar % 4]], 2.2 * beatSec, 0.28, 1.8, 0.012, 0.16);
      // Beats 2..5: upper-register piano comping + jazz ride/brush pulse (no secondary low downbeat)
      addTone(tBar + 1 * beatSec, ch, 0.55 * beatSec, 0.3, 4.4, 0.01, -0.18);
      addRide(tBar + 1 * beatSec, 0.22, 13, 0.28);
      addTone(tBar + 2 * beatSec, ch, 0.55 * beatSec, 0.26, 4.8, 0.01, 0.18);
      addRide(tBar + 2 * beatSec, 0.24, 12, 0.28);
      addSnare(tBar + 2 * beatSec, 0.42, 205, 22, 0.06);
      addTone(tBar + 3 * beatSec, ch, 0.65 * beatSec, 0.32, 4.2, 0.01, -0.16);
      addRide(tBar + 3 * beatSec, 0.23, 13, 0.28);
      addHat(tBar + 3.5 * beatSec, 0.15, 38, -0.24);
      addTone(tBar + 4 * beatSec, ch, 0.5 * beatSec, 0.26, 4.8, 0.01, 0.18);
      addSnare(tBar + 4 * beatSec, 0.48, 198, 20, 0.08);
      addRide(tBar + 4 * beatSec, 0.2, 14, 0.28);
    }
  } else {
    // 138 BPM 4/4 Breakbeat
    const chords = [
      [220.0, 261.63, 329.63, 440.0],
      [196.0, 246.94, 293.66, 392.0],
      [174.61, 220.0, 261.63, 349.23],
      [164.81, 207.65, 246.94, 329.63],
    ];
    const bass = [55.0, 49.0, 43.65, 41.2];
    for (let bar = 0; bar < bars; bar++) {
      const tBar = bar * 4 * beatSec;
      addCrash(tBar, 0.26, 0.2);
      addTone(tBar, chords[bar % 4], 2.0 * beatSec, 0.34, 3.0, 0.008, -0.15);
      addTone(tBar + 2.5 * beatSec, chords[bar % 4], 1.2 * beatSec, 0.3, 3.5, 0.008, 0.18);
      addKick(tBar + 0 * beatSec, 0.92, 165, 50, 14);
      addTone(tBar + 0 * beatSec, [bass[bar % 4], bass[bar % 4] * 2], 0.8 * beatSec, 0.38, 3.8, 0.006, 0);
      addKick(tBar + 0.5 * beatSec, 0.68, 155, 50, 15);
      addSnare(tBar + 1 * beatSec, 0.72, 225, 19, 0.08);
      addSnare(tBar + 1.75 * beatSec, 0.3, 235, 26, 0.1);
      addKick(tBar + 2.5 * beatSec, 0.78, 160, 50, 14);
      addTone(tBar + 2.5 * beatSec, [bass[bar % 4] * 1.5, bass[bar % 4] * 3], 0.7 * beatSec, 0.34, 4.0, 0.006, 0);
      addSnare(tBar + 3 * beatSec, 0.76, 220, 18, 0.06);
      for (let e = 0; e < 8; e++) {
        addHat(tBar + e * 0.5 * beatSec, e % 2 === 0 ? 0.22 : 0.16, 46, -0.22);
      }
    }
  }

  // Normalize stereo channels together, then arithmetic-mean downmix matching Beat This! Audio2Frames
  let peak = 0;
  for (let i = 0; i < n; i++) {
    const aL = Math.abs(stereoL[i]);
    const aR = Math.abs(stereoR[i]);
    if (aL > peak) peak = aL;
    if (aR > peak) peak = aR;
  }
  if (peak > 0.92) {
    const gain = 0.92 / peak;
    for (let i = 0; i < n; i++) {
      stereoL[i] *= gain;
      stereoR[i] *= gain;
    }
  }

  const pcm = downmixMeanChannels([stereoL, stereoR]);
  return {
    pcm,
    sampleRate: sr,
    durationSec: n / sr,
    preset,
    groundTruthBeats,
    groundTruthDownbeats,
  };
}

// ── 2. Exact Beat This! STFT & Log-Mel Spectrogram (torchaudio LogMelSpect) ──

const PERIODIC_HANN_1024 = (() => {
  const w = new Float32Array(N_FFT);
  for (let i = 0; i < N_FFT; i++) {
    w[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / N_FFT);
  }
  return w;
})();

export function fftRadix2(re, im) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      let tmp = re[i];
      re[i] = re[j];
      re[j] = tmp;
      tmp = im[i];
      im[i] = im[j];
      im[j] = tmp;
    }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const half = len >> 1;
    const ang = (-2 * Math.PI) / len;
    const wRe = Math.cos(ang);
    const wIm = Math.sin(ang);
    for (let i = 0; i < n; i += len) {
      let curRe = 1;
      let curIm = 0;
      for (let j = 0; j < half; j++) {
        const uRe = re[i + j];
        const uIm = im[i + j];
        const vRe = re[i + j + half] * curRe - im[i + j + half] * curIm;
        const vIm = re[i + j + half] * curIm + im[i + j + half] * curRe;
        re[i + j] = uRe + vRe;
        im[i + j] = uIm + vIm;
        re[i + j + half] = uRe - vRe;
        im[i + j + half] = uIm - vIm;
        const nextRe = curRe * wRe - curIm * wIm;
        curIm = curRe * wIm + curIm * wRe;
        curRe = nextRe;
      }
    }
  }
}

export function reflectPad(x, pad) {
  const n = x.length;
  const out = new Float32Array(n + 2 * pad);
  if (n === 0) return out;
  out.set(x, pad);
  for (let i = 0; i < pad; i++) {
    const leftIdx = n > 1 ? Math.min(i + 1, n - 1) : 0;
    const rightIdx = n > 1 ? Math.max(0, n - 2 - i) : 0;
    out[pad - 1 - i] = x[leftIdx];
    out[pad + n + i] = x[rightIdx];
  }
  return out;
}

export function computeLogMelSpectrogram(pcm, melFilterbank) {
  if (!(melFilterbank instanceof Float32Array) || melFilterbank.length !== N_BINS * N_MELS) {
    throw new Error(
      `Expected mel-filterbank Float32Array of length ${N_BINS * N_MELS}, got ${melFilterbank?.length ?? 0}`,
    );
  }
  const padded = reflectPad(pcm, STFT_PAD);
  const nFrames = Math.max(1, 1 + Math.floor((padded.length - N_FFT) / HOP_LENGTH));
  const spect = new Float32Array(nFrames * N_MELS);
  const re = new Float32Array(N_FFT);
  const im = new Float32Array(N_FFT);
  const mag = new Float32Array(N_BINS);
  const invSqrtN = 1 / Math.sqrt(N_FFT); // 1 / 32 for n_fft = 1024

  for (let f = 0; f < nFrames; f++) {
    const start = f * HOP_LENGTH;
    for (let i = 0; i < N_FFT; i++) {
      re[i] = padded[start + i] * PERIODIC_HANN_1024[i];
      im[i] = 0;
    }
    fftRadix2(re, im);
    for (let k = 0; k < N_BINS; k++) {
      mag[k] = Math.hypot(re[k], im[k]) * invSqrtN;
    }
    const rowOffset = f * N_MELS;
    for (let m = 0; m < N_MELS; m++) {
      let sum = 0;
      for (let k = 0; k < N_BINS; k++) {
        sum += mag[k] * melFilterbank[k * N_MELS + m];
      }
      spect[rowOffset + m] = Math.log1p(LOG_MULTIPLIER * sum);
    }
  }
  return { spect, nFrames, nMels: N_MELS };
}

// ── 3. Beat This! 1500-Frame Chunking & Aggregation (keep_first) ─────────────

export function splitSpectrogramChunks(spect, nFrames, chunkSize = CHUNK_SIZE, borderSize = BORDER_SIZE) {
  const step = chunkSize - 2 * borderSize;
  const starts = [];
  for (let s = -borderSize; s < nFrames - borderSize; s += step) {
    starts.push(s);
  }
  if (starts.length === 0) starts.push(-borderSize);
  if (nFrames > step && starts.length > 1) {
    starts[starts.length - 1] = nFrames - (chunkSize - borderSize);
  }
  const chunks = starts.map((start) => {
    const win = new Float32Array(chunkSize * N_MELS);
    const srcStart = Math.max(0, start);
    const srcEnd = Math.min(nFrames, start + chunkSize);
    const dstStart = Math.max(0, -start);
    const count = Math.max(0, srcEnd - srcStart);
    if (count > 0) {
      win.set(spect.subarray(srcStart * N_MELS, (srcStart + count) * N_MELS), dstStart * N_MELS);
    }
    return win;
  });
  return { chunks, starts };
}

export function aggregateLogitChunks(chunkOutputs, starts, nFrames, chunkSize = CHUNK_SIZE, borderSize = BORDER_SIZE) {
  const beat = new Float32Array(nFrames).fill(-1000);
  const downbeat = new Float32Array(nFrames).fill(-1000);
  const validLen = chunkSize - 2 * borderSize;
  // Reverse order implements overlap_mode = "keep_first" (earlier chunks overwrite later overlaps)
  for (let idx = starts.length - 1; idx >= 0; idx--) {
    const start = starts[idx];
    const out = chunkOutputs[idx];
    const dstStart = start + borderSize;
    for (let i = 0; i < validLen; i++) {
      const dst = dstStart + i;
      if (dst >= 0 && dst < nFrames) {
        beat[dst] = out.beat[borderSize + i];
        downbeat[dst] = out.downbeat[borderSize + i];
      }
    }
  }
  return { beat, downbeat };
}

export function summarizeRawLogits(beatLogits, downbeatLogits, nFrames, windowCount = 1) {
  const len = Math.min(nFrames, beatLogits.length, downbeatLogits.length);
  let nanCount = 0;
  let beatMin = Infinity;
  let beatMax = -Infinity;
  let beatSum = 0;
  let downbeatMin = Infinity;
  let downbeatMax = -Infinity;
  let downbeatSum = 0;
  let positiveBeatFrames = 0;
  let positiveDownbeatFrames = 0;
  const candidates = [];

  for (let i = 0; i < len; i++) {
    const b = beatLogits[i];
    const d = downbeatLogits[i];
    if (!Number.isFinite(b) || !Number.isFinite(d)) {
      nanCount += 1;
      continue;
    }
    if (b < beatMin) beatMin = b;
    if (b > beatMax) beatMax = b;
    beatSum += b;
    if (d < downbeatMin) downbeatMin = d;
    if (d > downbeatMax) downbeatMax = d;
    downbeatSum += d;
    if (b > 0) positiveBeatFrames += 1;
    if (d > 0) positiveDownbeatFrames += 1;
    if (b > 0 || d > 0) {
      candidates.push({
        frame: i,
        timeSec: +(i / FPS).toFixed(3),
        beatLogit: +b.toFixed(3),
        beatProb: +(1 / (1 + Math.exp(-b))).toFixed(3),
        downbeatLogit: +d.toFixed(3),
        downbeatProb: +(1 / (1 + Math.exp(-d))).toFixed(3),
      });
    }
  }

  candidates.sort((a, b) => Math.max(b.beatLogit, b.downbeatLogit) - Math.max(a.beatLogit, a.downbeatLogit));
  const valid = Math.max(1, len - nanCount);
  return {
    tensorShape: [windowCount, CHUNK_SIZE],
    validFrames: len,
    windowCount,
    nanCount,
    beatMin: Number.isFinite(beatMin) ? +beatMin.toFixed(3) : 0,
    beatMax: Number.isFinite(beatMax) ? +beatMax.toFixed(3) : 0,
    beatMean: +(beatSum / valid).toFixed(3),
    downbeatMin: Number.isFinite(downbeatMin) ? +downbeatMin.toFixed(3) : 0,
    downbeatMax: Number.isFinite(downbeatMax) ? +downbeatMax.toFixed(3) : 0,
    downbeatMean: +(downbeatSum / valid).toFixed(3),
    positiveBeatFrames,
    positiveDownbeatFrames,
    topFrames: candidates.slice(0, 10),
  };
}

// ── 4. Peak Picking, Refractory-Window Ablation, BPM & Meter Estimation ──────

export function deduplicatePeaks(peaks, width = 1) {
  if (!peaks || peaks.length === 0) return [];
  if (width <= 0) return [...peaks];
  const result = [];
  let p = peaks[0];
  let count = 1;
  for (let i = 1; i < peaks.length; i++) {
    const p2 = peaks[i];
    if (p2 - p <= width) {
      count += 1;
      p += (p2 - p) / count;
    } else {
      result.push(p);
      p = p2;
      count = 1;
    }
  }
  result.push(p);
  return result;
}

export function postprocessBeatLogits(
  beatLogits,
  downbeatLogits,
  nFrames,
  {
    fps = FPS,
    peakRadius = 3,
    peakThreshold = 0.0,
    deduplicateWidth = 1,
    durationSec = nFrames / FPS,
    trimEndSec = 0.14,
  } = {},
) {
  const maxValidSec = Math.max(0.2, durationSec - trimEndSec);
  const safeRadius = Math.max(1, Math.round(peakRadius));

  const pickWithSubFrame = (logits) => {
    const raw = [];
    for (let i = 0; i < nFrames; i++) {
      const v = logits[i];
      if (!Number.isFinite(v) || !(v > peakThreshold)) continue;
      let isMax = true;
      const lo = Math.max(0, i - safeRadius);
      const hi = Math.min(nFrames - 1, i + safeRadius);
      for (let j = lo; j <= hi; j++) {
        if (logits[j] > v) {
          isMax = false;
          break;
        }
      }
      if (isMax) raw.push(i);
    }
    const merged = deduplicatePeaks(raw, deduplicateWidth);
    const times = [];
    const strengths = [];
    for (const f of merged) {
      const idx = Math.round(f);
      let refined = f;
      if (idx > 0 && idx < nFrames - 1 && Math.abs(f - idx) < 0.05) {
        const y0 = logits[idx - 1];
        const y1 = logits[idx];
        const y2 = logits[idx + 1];
        const denom = y0 - 2 * y1 + y2;
        if (Math.abs(denom) > 1e-6) {
          refined = idx + clamp((0.5 * (y0 - y2)) / denom, -0.45, 0.45);
        }
      }
      const t = Math.max(0, refined / fps);
      if (t <= maxValidSec) {
        times.push(+t.toFixed(4));
        strengths.push(+(1 / (1 + Math.exp(-logits[clamp(idx, 0, nFrames - 1)]))).toFixed(3));
      }
    }
    return { times, strengths, rawPeakCount: raw.length };
  };

  const pickedBeats = pickWithSubFrame(beatLogits);
  const pickedDownbeats = pickWithSubFrame(downbeatLogits);
  const beats = pickedBeats.times;
  const beatConfidences = pickedBeats.strengths;

  // Snap each downbeat to its nearest detected beat and deduplicate
  let downbeats = pickedDownbeats.times;
  if (beats.length > 0 && downbeats.length > 0) {
    const snapped = new Set();
    for (const d of downbeats) {
      let best = beats[0];
      let bestDist = Math.abs(beats[0] - d);
      for (const b of beats) {
        const dist = Math.abs(b - d);
        if (dist < bestDist) {
          bestDist = dist;
          best = b;
        }
      }
      if (bestDist <= 0.16) snapped.add(best);
    }
    downbeats = [...snapped].sort((a, b) => a - b);
  }

  // Estimate BPM from trimmed mean of inter-beat intervals
  let bpm = 0;
  let ibiJitterMs = 0;
  if (beats.length >= 2) {
    const diffs = [];
    for (let i = 1; i < beats.length; i++) {
      const dt = beats[i] - beats[i - 1];
      if (dt >= 0.2 && dt <= 1.5) diffs.push(dt);
    }
    if (diffs.length > 0) {
      diffs.sort((a, b) => a - b);
      const trim = Math.floor(diffs.length * 0.2);
      const core = diffs.slice(trim, Math.max(trim + 1, diffs.length - trim));
      const meanIbi = core.reduce((acc, x) => acc + x, 0) / core.length;
      bpm = meanIbi > 0 ? +(60 / meanIbi).toFixed(1) : 0;
      const variance = core.reduce((acc, x) => acc + (x - meanIbi) ** 2, 0) / core.length;
      ibiJitterMs = +(Math.sqrt(variance) * 1000).toFixed(1);
    }
  }

  // Estimate beats-per-bar (meter) and exact bar-grouping counts between consecutive downbeats
  const barCounts = [];
  if (downbeats.length >= 2 && beats.length >= 3) {
    for (let i = 1; i < downbeats.length; i++) {
      const a = downbeats[i - 1];
      const b = downbeats[i];
      const cnt = beats.filter((t) => t >= a - 0.02 && t < b - 0.02).length;
      if (cnt >= 2 && cnt <= 7) barCounts.push(cnt);
    }
  }
  let beatsPerBar = 4;
  if (barCounts.length > 0) {
    const sorted = [...barCounts].sort((a, b) => a - b);
    beatsPerBar = sorted[Math.floor(sorted.length / 2)];
  }

  const downbeatSet = new Set(downbeats);
  const beatEvents = beats.map((timeSec, idx) => ({
    index: idx,
    timeSec,
    isDownbeat: downbeatSet.has(timeSec),
    confidence: beatConfidences[idx] ?? 0.5,
  }));

  return {
    beats,
    downbeats,
    beatEvents,
    bpm,
    beatsPerBar,
    barCounts,
    meterLabel: downbeats.length >= 2 ? `${beatsPerBar}/4` : beats.length >= 2 ? "Free" : "None",
    bar1PhaseSec: downbeats.length > 0 ? downbeats[0] : beats.length > 0 ? beats[0] : 0,
    ibiJitterMs,
    peakThreshold,
    peakRadius: safeRadius,
    refractoryMs: Math.round((safeRadius * 1000) / fps),
    deduplicateWidth,
  };
}

export function runPeakPickingAblation(beatLogits, downbeatLogits, nFrames, durationSec, customOpts = null) {
  const configs = PEAK_ABLATION_PRESETS.map((p) => ({
    id: p.id,
    label: p.label,
    peakThreshold: p.peakThreshold,
    peakRadius: p.peakRadius,
    deduplicateWidth: p.deduplicateWidth,
    note: p.note,
  }));
  if (customOpts) {
    configs.push({
      id: "custom",
      label: `Custom Slider (thr ${Number(customOpts.peakThreshold).toFixed(1)} · r=${customOpts.peakRadius} / ${Math.round((customOpts.peakRadius * 1000) / FPS)} ms)`,
      peakThreshold: Number(customOpts.peakThreshold),
      peakRadius: Math.max(1, Math.round(Number(customOpts.peakRadius))),
      deduplicateWidth: Math.max(0, Math.round(Number(customOpts.deduplicateWidth ?? 1))),
      note: "Live interactive threshold & refractory-window setting.",
    });
  }
  return configs.map((cfg) => ({
    ...cfg,
    result: postprocessBeatLogits(beatLogits, downbeatLogits, nFrames, {
      durationSec,
      peakThreshold: cfg.peakThreshold,
      peakRadius: cfg.peakRadius,
      deduplicateWidth: cfg.deduplicateWidth,
    }),
  }));
}

// ── 5. Wild 5-Perturbation Rhythm Stress Suite & MIR +/-70 ms F-Measure ──────

export function resampleLinear(pcm, fromSr, toSr) {
  if (!pcm || pcm.length === 0) return new Float32Array(0);
  if (fromSr === toSr) return Float32Array.from(pcm);
  const ratio = fromSr / toSr;
  const outLen = Math.max(1, Math.round(pcm.length / ratio));
  const out = new Float32Array(outLen);
  for (let i = 0; i < outLen; i++) {
    const pos = i * ratio;
    const idx = Math.floor(pos);
    const frac = pos - idx;
    const a = pcm[Math.min(idx, pcm.length - 1)];
    const b = pcm[Math.min(idx + 1, pcm.length - 1)];
    out[i] = a + (b - a) * frac;
  }
  return out;
}

export function applyRhythmPerturbation(baseBuilt, pertId) {
  const { pcm, sampleRate, preset, groundTruthBeats, groundTruthDownbeats } = baseBuilt;
  const spec = PERTURBATION_SPECS.find((p) => p.id === pertId) || PERTURBATION_SPECS[0];
  const n = pcm.length;

  if (spec.id === "double-time-1-4x") {
    const speed = 1.4;
    const warped = resampleLinear(pcm, Math.round(sampleRate * speed), sampleRate);
    return {
      pertId: spec.id,
      label: spec.label,
      shortLabel: spec.shortLabel,
      description: spec.description,
      pcm: warped,
      sampleRate,
      durationSec: warped.length / sampleRate,
      expectedBpm: +(preset.bpm * speed).toFixed(1),
      expectedBeats: groundTruthBeats.map((t) => +(t / speed).toFixed(4)),
      expectedDownbeats: groundTruthDownbeats.map((t) => +(t / speed).toFixed(4)),
    };
  }

  if (spec.id === "half-time-0-65x") {
    const speed = 0.65;
    const warped = resampleLinear(pcm, Math.round(sampleRate * speed), sampleRate);
    return {
      pertId: spec.id,
      label: spec.label,
      shortLabel: spec.shortLabel,
      description: spec.description,
      pcm: warped,
      sampleRate,
      durationSec: warped.length / sampleRate,
      expectedBpm: +(preset.bpm * speed).toFixed(1),
      expectedBeats: groundTruthBeats.map((t) => +(t / speed).toFixed(4)),
      expectedDownbeats: groundTruthDownbeats.map((t) => +(t / speed).toFixed(4)),
    };
  }

  if (spec.id === "micro-swing-30ms") {
    // Deterministic per-beat piecewise-linear time warp with +/-30 ms micro-swing jitter
    const offsetsSec = [0, 0.028, -0.026, 0.03, -0.024, 0.027, -0.029, 0.022];
    const totalDur = n / sampleRate;
    const srcKnots = [...groundTruthBeats, totalDur];
    const dstKnots = srcKnots.map((t, idx) => {
      if (idx === 0 || idx === srcKnots.length - 1) return t;
      const shift = offsetsSec[idx % offsetsSec.length];
      return clamp(t + shift, srcKnots[idx - 1] + 0.12, srcKnots[idx + 1] - 0.12);
    });
    const out = new Float32Array(n);
    let seg = 0;
    for (let i = 0; i < n; i++) {
      const td = i / sampleRate;
      while (seg < dstKnots.length - 2 && td > dstKnots[seg + 1]) seg += 1;
      const d0 = dstKnots[seg];
      const d1 = dstKnots[seg + 1];
      const s0 = srcKnots[seg];
      const s1 = srcKnots[seg + 1];
      const u = d1 > d0 ? clamp((td - d0) / (d1 - d0), 0, 1) : 0;
      const srcPos = (s0 + u * (s1 - s0)) * sampleRate;
      const idx0 = Math.floor(srcPos);
      const frac = srcPos - idx0;
      const a = pcm[Math.min(idx0, n - 1)];
      const b = pcm[Math.min(idx0 + 1, n - 1)];
      out[i] = a + (b - a) * frac;
    }
    const warpedBeats = dstKnots.slice(0, groundTruthBeats.length).map((t) => +t.toFixed(4));
    const dbIdxSet = new Set(
      groundTruthDownbeats.map((d) => groundTruthBeats.findIndex((b) => Math.abs(b - d) < 1e-3)),
    );
    const warpedDownbeats = warpedBeats.filter((_, idx) => dbIdxSet.has(idx));
    return {
      pertId: spec.id,
      label: spec.label,
      shortLabel: spec.shortLabel,
      description: spec.description,
      pcm: out,
      sampleRate,
      durationSec: out.length / sampleRate,
      expectedBpm: preset.bpm,
      expectedBeats: warpedBeats,
      expectedDownbeats: warpedDownbeats,
    };
  }

  if (spec.id === "kick-cut-12db") {
    // 2nd-order Butterworth high-pass at fc = 320 Hz blended with 0.25x (-12 dB) low-end
    const fc = 320;
    const w0 = (2 * Math.PI * fc) / sampleRate;
    const cosW0 = Math.cos(w0);
    const alpha = Math.sin(w0) / Math.SQRT2;
    const a0 = 1 + alpha;
    const b0 = ((1 + cosW0) * 0.5) / a0;
    const b1 = -(1 + cosW0) / a0;
    const b2 = ((1 + cosW0) * 0.5) / a0;
    const a1 = (-2 * cosW0) / a0;
    const a2 = (1 - alpha) / a0;

    const out = new Float32Array(n);
    let x1 = 0;
    let x2 = 0;
    let y1 = 0;
    let y2 = 0;
    const lowShelfGain = Math.pow(10, -12 / 20); // 0.251 (-12 dB kick suppression)
    for (let i = 0; i < n; i++) {
      const x0 = pcm[i];
      const hp = b0 * x0 + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
      x2 = x1;
      x1 = x0;
      y2 = y1;
      y1 = hp;
      const low = x0 - hp;
      out[i] = clamp(hp * 1.15 + low * lowShelfGain, -0.98, 0.98);
    }
    return {
      pertId: spec.id,
      label: spec.label,
      shortLabel: spec.shortLabel,
      description: spec.description,
      pcm: out,
      sampleRate,
      durationSec: out.length / sampleRate,
      expectedBpm: preset.bpm,
      expectedBeats: [...groundTruthBeats],
      expectedDownbeats: [...groundTruthDownbeats],
    };
  }

  // +6 dB Crowd Ambience: deterministic pink-filtered venue murmur + irregular audience claps
  let seed = 88011;
  const rand = () => {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    return (seed / 0xffffffff) * 2 - 1;
  };
  let sigSumSq = 0;
  for (let i = 0; i < n; i++) sigSumSq += pcm[i] * pcm[i];
  const sigRms = Math.sqrt(sigSumSq / Math.max(1, n));

  const noise = new Float32Array(n);
  let p0 = 0;
  let p1 = 0;
  let p2 = 0;
  for (let i = 0; i < n; i++) {
    const w = rand();
    p0 = 0.997 * p0 + w * 0.029;
    p1 = 0.985 * p1 + w * 0.032;
    p2 = 0.95 * p2 + w * 0.048;
    const swell = 0.75 + 0.25 * Math.sin((2 * Math.PI * 0.37 * i) / sampleRate);
    noise[i] = (p0 + p1 + p2 + w * 0.04) * swell;
  }
  // Irregular non-musical crowd claps
  for (let k = 0; k < 14; k++) {
    const c0 = Math.floor(((k * 0.67 + 0.19) % (n / sampleRate)) * sampleRate);
    const len = Math.floor(0.05 * sampleRate);
    for (let i = 0; i < len && c0 + i < n; i++) {
      noise[c0 + i] += 0.32 * rand() * Math.exp((-i / sampleRate) * 48);
    }
  }
  let nSumSq = 0;
  for (let i = 0; i < n; i++) nSumSq += noise[i] * noise[i];
  const nRms = Math.sqrt(nSumSq / Math.max(1, n)) || 1;
  // +6 dB above a -12 dB reference floor => noise RMS = 0.5 * sigRms (challenging +6 dB venue roar)
  const targetNoiseRms = sigRms * 0.5;
  const gain = targetNoiseRms / nRms;

  const out = new Float32Array(n);
  let peak = 0;
  for (let i = 0; i < n; i++) {
    const v = pcm[i] + noise[i] * gain;
    out[i] = v;
    if (Math.abs(v) > peak) peak = Math.abs(v);
  }
  if (peak > 0.95) {
    const s = 0.95 / peak;
    for (let i = 0; i < n; i++) out[i] *= s;
  }
  return {
    pertId: spec.id,
    label: spec.label,
    shortLabel: spec.shortLabel,
    description: spec.description,
    pcm: out,
    sampleRate,
    durationSec: out.length / sampleRate,
    expectedBpm: preset.bpm,
    expectedBeats: [...groundTruthBeats],
    expectedDownbeats: [...groundTruthDownbeats],
  };
}

/** Standard MIR +/-70 ms tolerance 1-to-1 Beat / Downbeat F-measure scorer. */
export function scoreBeatFMeasure(detectedTimes, referenceTimes, toleranceSec = 0.07) {
  const det = [...(detectedTimes || [])].filter(Number.isFinite).sort((a, b) => a - b);
  const ref = [...(referenceTimes || [])].filter(Number.isFinite).sort((a, b) => a - b);
  if (ref.length === 0 && det.length === 0) {
    return { fMeasure: 1, precision: 1, recall: 1, tp: 0, fp: 0, fn: 0, meanAbsErrMs: 0 };
  }
  if (ref.length === 0 || det.length === 0) {
    return {
      fMeasure: 0,
      precision: 0,
      recall: 0,
      tp: 0,
      fp: det.length,
      fn: ref.length,
      meanAbsErrMs: 0,
    };
  }

  const usedDet = new Set();
  let tp = 0;
  let errSumSec = 0;
  for (const r of ref) {
    let bestIdx = -1;
    let bestDist = toleranceSec + 1e-9;
    for (let j = 0; j < det.length; j++) {
      if (usedDet.has(j)) continue;
      const d = Math.abs(det[j] - r);
      if (d < bestDist) {
        bestDist = d;
        bestIdx = j;
      }
    }
    if (bestIdx !== -1) {
      usedDet.add(bestIdx);
      tp += 1;
      errSumSec += bestDist;
    }
  }

  const fp = det.length - tp;
  const fn = ref.length - tp;
  const precision = det.length > 0 ? tp / det.length : 0;
  const recall = ref.length > 0 ? tp / ref.length : 0;
  const fMeasure = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;
  return {
    fMeasure: +fMeasure.toFixed(3),
    precision: +precision.toFixed(3),
    recall: +recall.toFixed(3),
    tp,
    fp,
    fn,
    meanAbsErrMs: tp > 0 ? +((errSumSec / tp) * 1000).toFixed(1) : 0,
  };
}

export function classifyOctaveError(detectedBpm, expectedBpm) {
  if (!Number.isFinite(detectedBpm) || detectedBpm <= 0 || !Number.isFinite(expectedBpm) || expectedBpm <= 0) {
    return { ratio: 0, bpmErrorPct: 100, category: "no-lock", octaveOk: false };
  }
  const ratio = +(detectedBpm / expectedBpm).toFixed(3);
  const bpmErrorPct = +((Math.abs(detectedBpm - expectedBpm) / expectedBpm) * 100).toFixed(1);
  if (Math.abs(ratio - 1.0) <= 0.04) {
    return { ratio, bpmErrorPct, category: "exact-1x", octaveOk: true };
  }
  if (Math.abs(ratio - 2.0) <= 0.08) {
    return { ratio, bpmErrorPct, category: "double-time-2x", octaveOk: false };
  }
  if (Math.abs(ratio - 0.5) <= 0.05) {
    return { ratio, bpmErrorPct, category: "half-time-0.5x", octaveOk: false };
  }
  if (Math.abs(ratio - 1.5) <= 0.07 || Math.abs(ratio - 0.667) <= 0.05) {
    return { ratio, bpmErrorPct, category: "hemiola-3:2", octaveOk: false };
  }
  return { ratio, bpmErrorPct, category: "off-tempo", octaveOk: false };
}

// ── 6. Multi-Model Basic Pitch Note Picking & Beat-Grid Quantization ─────────

export function pickBasicPitchNotes(
  roll,
  { onsetThresh = 0.42, noteThresh = 0.32, minFrames = 3, maxDurationSec = Infinity } = {},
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
        if (nv > peak) peak = nv;
        if (nv < noteThresh) {
          gap += 1;
          if (gap >= 2) {
            const lenF = f - gap - startF;
            const startSec = startF * frameSec;
            if (lenF >= minFrames && startSec < maxDurationSec) {
              notes.push({
                midi: midiLow + k,
                name: midiToName(midiLow + k),
                startSec: +startSec.toFixed(4),
                durSec: +Math.min(lenF * frameSec, Math.max(0.05, maxDurationSec - startSec)).toFixed(4),
                velocity: Math.round(clamp(peak * 115 + 12, 24, 127)),
                conf: +peak.toFixed(3),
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
      const startSec = startF * frameSec;
      if (startSec < maxDurationSec) {
        notes.push({
          midi: midiLow + k,
          name: midiToName(midiLow + k),
          startSec: +startSec.toFixed(4),
          durSec: +Math.min((frames - startF) * frameSec, Math.max(0.05, maxDurationSec - startSec)).toFixed(4),
          velocity: Math.round(clamp(peak * 115 + 12, 24, 127)),
          conf: +peak.toFixed(3),
        });
      }
    }
  }
  return notes.sort((a, b) => a.startSec - b.startSec || a.midi - b.midi);
}

export function quantizeNotesToBeatGrid(notes, beats, downbeats = [], division = 4) {
  if (!Array.isArray(notes) || notes.length === 0) return [];
  if (!division || division <= 0 || !Array.isArray(beats) || beats.length < 2) {
    return notes.map((n) => ({
      ...n,
      quantizedStartSec: n.startSec,
      quantizedDurSec: n.durSec,
      snapErrorMs: 0,
      barIndex: 1,
      beatPosition: "1.1",
      onDownbeat: false,
    }));
  }

  const grid = [];
  const lastIbi = beats[beats.length - 1] - beats[beats.length - 2];
  const extBeats = [...beats, beats[beats.length - 1] + lastIbi];
  for (let i = 0; i < extBeats.length - 1; i++) {
    const a = extBeats[i];
    const b = extBeats[i + 1];
    for (let s = 0; s < division; s++) {
      grid.push(a + ((b - a) * s) / division);
    }
  }
  grid.push(extBeats[extBeats.length - 1]);

  const snapToGrid = (t) => {
    let best = grid[0];
    let bestDist = Math.abs(grid[0] - t);
    for (let i = 1; i < grid.length; i++) {
      const d = Math.abs(grid[i] - t);
      if (d < bestDist) {
        bestDist = d;
        best = grid[i];
      }
    }
    return best;
  };

  const dbList = Array.isArray(downbeats) && downbeats.length > 0 ? downbeats : [beats[0]];
  const minStepSec = Math.max(0.05, lastIbi / division);

  return notes.map((n) => {
    const qStart = snapToGrid(n.startSec);
    const qEnd = snapToGrid(n.startSec + n.durSec);
    const qDur = Math.max(minStepSec, qEnd - qStart);

    let barIdx = 0;
    for (let d = 0; d < dbList.length; d++) {
      if (dbList[d] <= qStart + 0.025) barIdx = d;
    }
    const barStart = dbList[barIdx] ?? beats[0];
    const beatInBar = 1 + beats.filter((t) => t >= barStart - 0.025 && t < qStart - 0.025).length;
    const onDownbeat = dbList.some((d) => Math.abs(d - qStart) <= 0.025);

    return {
      ...n,
      quantizedStartSec: +qStart.toFixed(4),
      quantizedDurSec: +qDur.toFixed(4),
      snapErrorMs: +((qStart - n.startSec) * 1000).toFixed(1),
      barIndex: barIdx + 1,
      beatPosition: `${barIdx + 1}.${beatInBar}`,
      onDownbeat,
    };
  });
}

export function computeQuantizationMetrics(quantizedNotes) {
  if (!Array.isArray(quantizedNotes) || quantizedNotes.length === 0) {
    return {
      noteCount: 0,
      meanAbsSnapMs: 0,
      maxAbsSnapMs: 0,
      downbeatAlignedCount: 0,
      uniquePitches: 0,
    };
  }
  let absSum = 0;
  let maxAbs = 0;
  let dbCount = 0;
  const pitches = new Set();
  for (const n of quantizedNotes) {
    const a = Math.abs(n.snapErrorMs || 0);
    absSum += a;
    if (a > maxAbs) maxAbs = a;
    if (n.onDownbeat) dbCount += 1;
    pitches.add(n.midi);
  }
  return {
    noteCount: quantizedNotes.length,
    meanAbsSnapMs: +(absSum / quantizedNotes.length).toFixed(1),
    maxAbsSnapMs: +maxAbs.toFixed(1),
    downbeatAlignedCount: dbCount,
    uniquePitches: pitches.size,
  };
}

// ── 7. Waveform Envelope, WAV I/O, Standard MIDI File (.MID) & OWASP CSV ─────

export function computeWaveformEnvelope(pcm, buckets = 360) {
  const n = pcm ? pcm.length : 0;
  const mins = new Float32Array(buckets);
  const maxs = new Float32Array(buckets);
  if (n === 0) return { mins, maxs, buckets };
  const step = n / buckets;
  for (let b = 0; b < buckets; b++) {
    const s0 = Math.floor(b * step);
    const s1 = Math.max(s0 + 1, Math.min(n, Math.floor((b + 1) * step)));
    let lo = 1;
    let hi = -1;
    for (let i = s0; i < s1; i++) {
      const v = pcm[i];
      if (v < lo) lo = v;
      if (v > hi) hi = v;
    }
    mins[b] = lo > hi ? 0 : lo;
    maxs[b] = hi < lo ? 0 : hi;
  }
  return { mins, maxs, buckets };
}

/** Strict RIFF/WAVE parser with arithmetic-mean multi-channel downmix to 22.05 kHz mono. */
export function parseWavToMono22k(arrayBuffer, targetSr = SAMPLE_RATE) {
  const bytes = arrayBuffer instanceof Uint8Array ? arrayBuffer : new Uint8Array(arrayBuffer);
  if (bytes.byteLength < 44) {
    throw new Error("Audio file is too short to be a valid RIFF/WAVE recording.");
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const riff = String.fromCharCode(bytes[0], bytes[1], bytes[2], bytes[3]);
  const wave = String.fromCharCode(bytes[8], bytes[9], bytes[10], bytes[11]);
  if (riff !== "RIFF" || wave !== "WAVE") {
    throw new Error(`Unsupported file header "${riff}/${wave}" — expected RIFF/WAVE audio.`);
  }

  let audioFormat = 0;
  let numChannels = 0;
  let sampleRate = 0;
  let bitsPerSample = 0;
  let dataOffset = -1;
  let dataSize = 0;

  let pos = 12;
  while (pos + 8 <= bytes.byteLength) {
    const id = String.fromCharCode(bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]);
    const size = view.getUint32(pos + 4, true);
    pos += 8;
    if (id === "fmt " && size >= 16 && pos + size <= bytes.byteLength) {
      audioFormat = view.getUint16(pos, true);
      numChannels = view.getUint16(pos + 2, true);
      sampleRate = view.getUint32(pos + 4, true);
      bitsPerSample = view.getUint16(pos + 14, true);
    } else if (id === "data") {
      dataOffset = pos;
      dataSize = Math.min(size, bytes.byteLength - pos);
      break;
    }
    pos += size + (size & 1);
  }

  if (dataOffset < 0 || numChannels < 1 || sampleRate < 1000) {
    throw new Error("WAV file is missing a valid fmt/data chunk.");
  }
  const bytesPerSample = bitsPerSample / 8;
  if (![1, 2, 3, 4].includes(bytesPerSample)) {
    throw new Error(`Unsupported WAV bit depth: ${bitsPerSample}-bit.`);
  }
  const frameStride = numChannels * bytesPerSample;
  const totalFrames = Math.floor(dataSize / frameStride);
  if (totalFrames === 0) throw new Error("WAV data chunk contains zero audio samples.");

  const mono = new Float32Array(totalFrames);
  const invCh = 1 / numChannels; // arithmetic-mean downmix required by Beat This!
  for (let i = 0; i < totalFrames; i++) {
    let sum = 0;
    for (let c = 0; c < numChannels; c++) {
      const off = dataOffset + i * frameStride + c * bytesPerSample;
      let v = 0;
      if (audioFormat === 3 && bytesPerSample === 4) {
        v = view.getFloat32(off, true);
      } else if (bytesPerSample === 1) {
        v = (bytes[off] - 128) / 128;
      } else if (bytesPerSample === 2) {
        v = view.getInt16(off, true) / 32768;
      } else if (bytesPerSample === 3) {
        let s24 = bytes[off] | (bytes[off + 1] << 8) | (bytes[off + 2] << 16);
        if (s24 & 0x800000) s24 |= ~0xffffff;
        v = s24 / 8388608;
      } else if (bytesPerSample === 4) {
        v = view.getInt32(off, true) / 2147483648;
      }
      sum += v;
    }
    mono[i] = sum * invCh;
  }

  const resampled = resampleLinear(mono, sampleRate, targetSr);
  const maxSamples = Math.floor(MAX_DURATION_SEC * targetSr);
  const trimmed = resampled.length > maxSamples ? resampled.subarray(0, maxSamples) : resampled;
  return {
    pcm: trimmed,
    sampleRate: targetSr,
    sourceSampleRate: sampleRate,
    sourceChannels: numChannels,
    durationSec: trimmed.length / targetSr,
  };
}

export function encodeWav16BitMono(pcm, sampleRate = SAMPLE_RATE) {
  const n = pcm.length;
  const buf = new ArrayBuffer(44 + n * 2);
  const view = new DataView(buf);
  const writeStr = (off, s) => {
    for (let i = 0; i < s.length; i++) view.setUint8(off + i, s.charCodeAt(i));
  };
  writeStr(0, "RIFF");
  view.setUint32(4, 36 + n * 2, true);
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
  view.setUint32(40, n * 2, true);
  let off = 44;
  for (let i = 0; i < n; i++, off += 2) {
    const s = clamp(pcm[i], -1, 1);
    view.setInt16(off, s < 0 ? Math.round(s * 32768) : Math.round(s * 32767), true);
  }
  return new Uint8Array(buf);
}

function writeVarLen(arr, val) {
  let v = Math.max(0, Math.round(val));
  const stack = [v & 0x7f];
  v >>= 7;
  while (v > 0) {
    stack.push((v & 0x7f) | 0x80);
    v >>= 7;
  }
  for (let i = stack.length - 1; i >= 0; i--) arr.push(stack[i]);
}

function buildMidiFileFromEvents(events, { bpm = 120, beatsPerBar = 4, trackName = "Beat This! Grid" } = {}) {
  const ppq = 480;
  const safeBpm = clamp(Number.isFinite(bpm) && bpm > 20 ? bpm : 120, 30, 300);
  const tempoUs = Math.round(60_000_000 / safeBpm);
  const safeMeter = clamp(Math.round(beatsPerBar || 4), 2, 7);

  const track = [];
  // Track name meta event
  const nameBytes = Array.from(String(trackName).slice(0, 64), (ch) => ch.charCodeAt(0) & 0x7f);
  track.push(0x00, 0xff, 0x03, nameBytes.length, ...nameBytes);
  // Set Tempo meta event
  track.push(0x00, 0xff, 0x51, 0x03, (tempoUs >> 16) & 0xff, (tempoUs >> 8) & 0xff, tempoUs & 0xff);
  // Time Signature meta event (safeMeter / 4)
  track.push(0x00, 0xff, 0x58, 0x04, safeMeter, 0x02, 0x18, 0x08);

  const sorted = [...events].sort((a, b) => a.tick - b.tick || a.order - b.order);
  let lastTick = 0;
  for (const ev of sorted) {
    const delta = Math.max(0, ev.tick - lastTick);
    lastTick = ev.tick;
    writeVarLen(track, delta);
    track.push(...ev.bytes);
  }
  // End of track
  track.push(0x00, 0xff, 0x2f, 0x00);

  const out = new Uint8Array(14 + 8 + track.length);
  const view = new DataView(out.buffer);
  out.set([0x4d, 0x54, 0x68, 0x64], 0); // MThd
  view.setUint32(4, 6, false);
  view.setUint16(8, 0, false); // Format 0
  view.setUint16(10, 1, false); // 1 track
  view.setUint16(12, ppq, false);
  out.set([0x4d, 0x54, 0x72, 0x6b], 14); // MTrk
  view.setUint32(18, track.length, false);
  out.set(track, 22);
  return out;
}

/** Encode detected beats & Bar-1 downbeats as a DAW-importable Standard MIDI File Type 0 (.MID). */
export function encodeBeatGridMidi({ bpm = 120, beatsPerBar = 4, beats = [], downbeats = [], trackName = "Beat This! Grid" } = {}) {
  const ppq = 480;
  const safeBpm = clamp(Number.isFinite(bpm) && bpm > 20 ? bpm : 120, 30, 300);
  const secToTick = (sec) => Math.max(0, Math.round((sec * safeBpm * ppq) / 60));
  const dbSet = new Set(downbeats.map((d) => +Number(d).toFixed(3)));
  const events = [];
  for (const t of beats) {
    const isDb = dbSet.has(+Number(t).toFixed(3)) || downbeats.some((d) => Math.abs(d - t) <= 0.025);
    const note = isDb ? 76 : 77; // GM Ch10: 76 High Woodblock (Bar 1), 77 Low Woodblock (Beat)
    const vel = isDb ? 118 : 88;
    const tOn = secToTick(t);
    const tOff = tOn + 90;
    events.push({ tick: tOn, order: 1, bytes: [0x99, note, vel] });
    events.push({ tick: tOff, order: 0, bytes: [0x89, note, 0] });
  }
  return buildMidiFileFromEvents(events, { bpm: safeBpm, beatsPerBar, trackName });
}

/** Encode polyphonic Basic Pitch notes (raw or beat-quantized) + optional beat grid into .MID. */
export function encodeMelodicMidi({
  notes = [],
  bpm = 120,
  beatsPerBar = 4,
  useQuantized = true,
  trackName = "Beat This! + Basic Pitch MIDI",
} = {}) {
  const ppq = 480;
  const safeBpm = clamp(Number.isFinite(bpm) && bpm > 20 ? bpm : 120, 30, 300);
  const secToTick = (sec) => Math.max(0, Math.round((sec * safeBpm * ppq) / 60));
  const events = [];
  for (const n of notes) {
    const st = useQuantized && Number.isFinite(n.quantizedStartSec) ? n.quantizedStartSec : n.startSec;
    const dur = useQuantized && Number.isFinite(n.quantizedDurSec) ? n.quantizedDurSec : n.durSec;
    const pitch = clamp(Math.round(n.midi), 0, 127);
    const vel = clamp(Math.round(n.velocity || 96), 1, 127);
    const tOn = secToTick(st);
    const tOff = Math.max(tOn + 24, secToTick(st + Math.max(0.04, dur)));
    events.push({ tick: tOn, order: 1, bytes: [0x90, pitch, vel] });
    events.push({ tick: tOff, order: 0, bytes: [0x80, pitch, 0] });
  }
  return buildMidiFileFromEvents(events, { bpm: safeBpm, beatsPerBar, trackName });
}

const OWASP_FORMULA_PREFIX_RE = /^[\t\r\n ]*[=+\-@]/;

/** OWASP CSV formula-injection neutralization + RFC 4180 quoting. */
export function escapeCsvCell(value) {
  const clean = (value == null ? "" : String(value)).replace(/[\u0000-\u0008\u000b\u000c\u000e-\u001f\u007f]/g, "");
  const dangerous = OWASP_FORMULA_PREFIX_RE.test(clean) || /^[\t\r]/.test(clean);
  const safe = dangerous ? `'${clean}` : clean;
  if (/[",\r\n]/.test(safe)) {
    return `"${safe.replace(/"/g, '""')}"`;
  }
  return safe;
}

export function formatCsvRows(rows, columns) {
  const header = columns.map(escapeCsvCell).join(",");
  if (!Array.isArray(rows) || rows.length === 0) return `${header}\r\n`;
  const lines = [header];
  for (const row of rows) {
    lines.push(columns.map((col) => escapeCsvCell(row?.[col] ?? "")).join(","));
  }
  return `${lines.join("\r\n")}\r\n`;
}

export function formatJsonExport(payload) {
  return JSON.stringify(payload, null, 2) + "\n";
}
