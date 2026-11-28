// Pure domain logic, deterministic musical synthesis, polyphonic note extraction, CREPE pitch-bend
// fusion, Krumhansl-Schmuckler key detection, scale snapping, rhythmic quantization, chord analysis,
// 6-string guitar TAB mapping, genre-to-synth matching, Standard MIDI (.mid) & RIFF WAV encoders,
// and snapshot-aligned formula-safe CSV/JSON exporters for /showcases/melody-studio/.
//
// Zero DOM, Web Audio, or Web Worker dependencies so every function is deterministically unit-tested in Node.

export const BASIC_PITCH_MODEL_ID = "spotify/basic-pitch";
export const BASIC_PITCH_RUNTIME = "onnxruntime-web";
export const BASIC_PITCH_DTYPE = "fp32";
export const BASIC_PITCH_SIZE_MB = 0.3;
export const BASIC_PITCH_SR = 22050;

export const CREPE_MODEL_ID = "niobures/CREPE";
export const CREPE_RUNTIME = "onnxruntime-web";
export const CREPE_DTYPE = "fp32";
export const CREPE_SIZE_MB = 2;
export const CREPE_SR = 16000;

export const GENRE_MODEL_ID = "onnx-community/Musical-genres-Classification-Hubert-V1-ONNX";
export const GENRE_RUNTIME = "transformers.js";
export const GENRE_DTYPE = "q8";
export const GENRE_SIZE_MB = 24;
export const GENRE_SR = 16000;

export const TOTAL_CORE_SIZE_MB = 26.3;
export const MAX_CLIP_SECONDS = 24;

export const NOTE_NAMES_SHARP = Object.freeze([
  "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B",
]);
export const NOTE_NAMES_FLAT = Object.freeze([
  "C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B",
]);

export const EXTRACTION_PROFILES = Object.freeze({
  balanced: Object.freeze({ id: "balanced", label: "Balanced", onsetThresh: 0.36, noteThresh: 0.28, minFrames: 3 }),
  hum: Object.freeze({ id: "hum", label: "Sensitive Hum", onsetThresh: 0.24, noteThresh: 0.22, minFrames: 3 }),
  strict: Object.freeze({ id: "strict", label: "Strict Chords", onsetThresh: 0.48, noteThresh: 0.34, minFrames: 4 }),
});

export const SCALE_DEFINITIONS = Object.freeze([
  Object.freeze({ id: "chromatic", label: "Chromatic (Off)", intervals: Object.freeze([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]) }),
  Object.freeze({ id: "major", label: "Major (Ionian)", intervals: Object.freeze([0, 2, 4, 5, 7, 9, 11]) }),
  Object.freeze({ id: "minor", label: "Natural Minor (Aeolian)", intervals: Object.freeze([0, 2, 3, 5, 7, 8, 10]) }),
  Object.freeze({ id: "pentatonic-major", label: "Major Pentatonic", intervals: Object.freeze([0, 2, 4, 7, 9]) }),
  Object.freeze({ id: "pentatonic-minor", label: "Minor Pentatonic", intervals: Object.freeze([0, 3, 5, 7, 10]) }),
  Object.freeze({ id: "blues", label: "Blues Hexatonic", intervals: Object.freeze([0, 3, 5, 6, 7, 10]) }),
]);

export const QUANTIZE_GRIDS = Object.freeze([
  Object.freeze({ id: "off", label: "Off (Raw)", subdiv: 0 }),
  Object.freeze({ id: "1/16", label: "1/16 Grid", subdiv: 4 }),
  Object.freeze({ id: "1/8", label: "1/8 Grid", subdiv: 2 }),
  Object.freeze({ id: "1/4", label: "1/4 Grid", subdiv: 1 }),
]);

export const SYNTH_VOICES = Object.freeze([
  Object.freeze({
    id: "rhodes",
    label: "Warm Rhodes",
    gmProgram: 4, // Electric Piano 1
    description: "Bell-tine electric piano with warm midrange body",
    harmonics: Object.freeze([1.0, 0.34, 0.14, 0.08, 0.03]),
    attackSec: 0.008,
    decaySec: 1.05,
    filterHz: 2600,
    oscType: "triangle",
    detuneCents: 3,
  }),
  Object.freeze({
    id: "electric-piano",
    label: "Electric Piano",
    gmProgram: 0, // Acoustic Grand Piano
    description: "Crisp acoustic-electric grand with clear overtone decay",
    harmonics: Object.freeze([1.0, 0.42, 0.18, 0.09, 0.04]),
    attackSec: 0.006,
    decaySec: 0.92,
    filterHz: 4200,
    oscType: "triangle",
    detuneCents: 1.5,
  }),
  Object.freeze({
    id: "nylon-guitar",
    label: "Nylon Guitar",
    gmProgram: 24, // Acoustic Guitar (nylon)
    description: "Plucked nylon-string timbre with warm wooden resonance",
    harmonics: Object.freeze([1.0, 0.52, 0.28, 0.15, 0.07]),
    attackSec: 0.004,
    decaySec: 0.62,
    filterHz: 2900,
    oscType: "triangle",
    detuneCents: 2,
  }),
  Object.freeze({
    id: "saw-synth",
    label: "Saw Synth",
    gmProgram: 81, // Lead 2 (sawtooth)
    description: "Detuned dual-oscillator analog synth lead with low-pass sweep",
    harmonics: Object.freeze([1.0, 0.5, 0.33, 0.25, 0.18, 0.12]),
    attackSec: 0.012,
    decaySec: 1.3,
    filterHz: 2100,
    oscType: "sawtooth",
    detuneCents: 7,
  }),
]);

export const GENRE_TO_SYNTH_MAP = Object.freeze({
  jazz: "rhodes",
  reggae: "rhodes",
  disco: "rhodes",
  classical: "electric-piano",
  pop: "electric-piano",
  blues: "nylon-guitar",
  country: "nylon-guitar",
  rock: "nylon-guitar",
  hiphop: "saw-synth",
  metal: "saw-synth",
});

export const GTZAN_GENRE_LABELS = Object.freeze({
  blues: "Blues",
  classical: "Classical",
  country: "Country",
  disco: "Disco",
  hiphop: "Hip-hop",
  jazz: "Jazz",
  metal: "Metal",
  pop: "Pop",
  reggae: "Reggae",
  rock: "Rock",
});

// Standard 6-string guitar tuning (string 0 = high e4=64 down to string 5 = low E2=40)
export const GUITAR_STRINGS = Object.freeze([
  Object.freeze({ name: "e", fullName: "String 1 (High E4)", midi: 64 }),
  Object.freeze({ name: "B", fullName: "String 2 (B3)", midi: 59 }),
  Object.freeze({ name: "G", fullName: "String 3 (G3)", midi: 55 }),
  Object.freeze({ name: "D", fullName: "String 4 (D3)", midi: 50 }),
  Object.freeze({ name: "A", fullName: "String 5 (A2)", midi: 45 }),
  Object.freeze({ name: "E", fullName: "String 6 (Low E2)", midi: 40 }),
]);

// Curated preset bank: 4 deterministic pure-Float32Array musical loops + 2 reused tracked WAVs
// (strictly zero new audio files added to the repository).
export const STUDIO_PRESETS = Object.freeze([
  Object.freeze({
    id: "jazz-ii-v-i",
    label: "Jazz ii–V–I Piano",
    shortLabel: "Jazz ii–V–I",
    category: "Synth Loop · Polyphonic",
    kind: "synth",
    bpm: 108,
    durationSec: 3.4,
    defaultVoice: "rhodes",
    defaultScale: "chromatic",
    description: "Lush 4-voice Dm7 → G7 → Cmaj7 → A7 piano voicing with a lyrical top-line melody.",
  }),
  Object.freeze({
    id: "blues-guitar",
    label: "Blues Guitar Riff",
    shortLabel: "Blues Riff",
    category: "Synth Loop · Bends",
    kind: "synth",
    bpm: 94,
    durationSec: 3.4,
    defaultVoice: "nylon-guitar",
    defaultScale: "chromatic",
    description: "Swung E-minor blues riff with expressive +35¢ string bends and double-stop chords.",
  }),
  Object.freeze({
    id: "bach-cello",
    label: "Bach Cello Arpeggio",
    shortLabel: "Bach Cello",
    category: "Synth Loop · Arpeggio",
    kind: "synth",
    bpm: 96,
    durationSec: 3.4,
    defaultVoice: "electric-piano",
    defaultScale: "chromatic",
    description: "Flowing G-major baroque arpeggio with warm bowed harmonics and gentle vibrato.",
  }),
  Object.freeze({
    id: "synth-pop",
    label: "Synth Pop Melody",
    shortLabel: "Synth Pop",
    category: "Synth Loop · Hook",
    kind: "synth",
    bpm: 122,
    durationSec: 3.2,
    defaultVoice: "saw-synth",
    defaultScale: "chromatic",
    description: "Bright C-major / A-minor synth lead hook over warm fifth harmonies.",
  }),
  Object.freeze({
    id: "bundled-jazz",
    label: "Jazz Chords (WAV)",
    shortLabel: "Jazz WAV",
    category: "Tracked Sample · 8 s",
    kind: "wav",
    wavPath: "../../models/music-genre-classification/sample-jazz.wav",
    repoPath: "models/music-genre-classification/sample-jazz.wav",
    bpm: 112,
    durationSec: 8.0,
    defaultVoice: "rhodes",
    defaultScale: "chromatic",
    description: "Existing tracked first-party jazz chord progression WAV from music-genre-classification.",
  }),
  Object.freeze({
    id: "bundled-hiphop",
    label: "Hip-Hop Groove (WAV)",
    shortLabel: "Hip-Hop WAV",
    category: "Tracked Sample · 8 s",
    kind: "wav",
    wavPath: "../../models/music-genre-classification/sample-hiphop.wav",
    repoPath: "models/music-genre-classification/sample-hiphop.wav",
    bpm: 96,
    durationSec: 8.0,
    defaultVoice: "saw-synth",
    defaultScale: "chromatic",
    description: "Existing tracked first-party boom-bap groove WAV from music-genre-classification.",
  }),
]);

export function clampNumber(value, min, max, fallback = min) {
  const n = Number(value);
  if (!Number.isFinite(n)) return fallback;
  return Math.max(min, Math.min(max, n));
}

export function getPresetById(id) {
  return STUDIO_PRESETS.find((p) => p.id === id) || STUDIO_PRESETS[0];
}

export function getSynthVoiceById(id) {
  return SYNTH_VOICES.find((v) => v.id === id) || SYNTH_VOICES[0];
}

export function midiToFreq(midi) {
  return 440 * Math.pow(2, (Number(midi) - 69) / 12);
}

export function freqToMidiFloat(hz) {
  if (!Number.isFinite(hz) || hz <= 0) return null;
  return 69 + 12 * Math.log2(hz / 440);
}

export function midiToName(midi, { preferFlats = false } = {}) {
  const m = Math.round(Number(midi));
  if (!Number.isFinite(m)) return "—";
  const pc = ((m % 12) + 12) % 12;
  const oct = Math.floor(m / 12) - 1;
  const table = preferFlats ? NOTE_NAMES_FLAT : NOTE_NAMES_SHARP;
  return `${table[pc]}${oct}`;
}

export function freqToPitchInfo(hz, { preferFlats = false } = {}) {
  const midiFloat = freqToMidiFloat(hz);
  if (midiFloat === null) {
    return { hz: 0, midi: null, midiFloat: null, noteName: "—", pitchClass: "—", octave: null, cents: 0 };
  }
  const midi = Math.round(midiFloat);
  const cents = Math.round((midiFloat - midi) * 100);
  const pc = ((midi % 12) + 12) % 12;
  const octave = Math.floor(midi / 12) - 1;
  const table = preferFlats ? NOTE_NAMES_FLAT : NOTE_NAMES_SHARP;
  return {
    hz: +hz.toFixed(1),
    midi,
    midiFloat,
    noteName: `${table[pc]}${octave}`,
    pitchClass: table[pc],
    octave,
    cents: clampNumber(cents, -50, 50, 0),
  };
}

export function formatCents(cents) {
  if (!Number.isFinite(cents)) return "0¢";
  const rounded = Math.round(cents);
  if (rounded === 0) return "0¢";
  return `${rounded > 0 ? "+" : ""}${rounded}¢`;
}

export function matchSynthVoiceForGenre(labels) {
  if (!Array.isArray(labels) || labels.length === 0) {
    return {
      genreId: null,
      genreLabel: "Unclassified",
      score: 0,
      voice: SYNTH_VOICES[0],
      reason: "Default Warm Rhodes patch (Stage 3 genre classifier not yet run)",
    };
  }
  const sorted = [...labels].sort((a, b) => (Number(b.score) || 0) - (Number(a.score) || 0));
  const top = sorted[0];
  const genreId = String(top.label || "").toLowerCase().trim();
  const genreLabel = GTZAN_GENRE_LABELS[genreId] || top.label || "Unknown";
  const voiceId = GENRE_TO_SYNTH_MAP[genreId] || "electric-piano";
  const voice = getSynthVoiceById(voiceId);
  const pct = Math.round(clampNumber(top.score, 0, 1, 0) * 100);
  return {
    genreId,
    genreLabel,
    score: clampNumber(top.score, 0, 1, 0),
    voice,
    reason: `${genreLabel} (${pct}%) → ${voice.label}`,
  };
}

// ── 1. Deterministic Pure-Float32Array Musical Synthesis & Resampling ───────────────────────────

function addSynthVoice(
  buf,
  sr,
  {
    startSec,
    durSec,
    midi,
    vel = 0.85,
    harmonics = [1, 0.3, 0.12, 0.05],
    attackSec = 0.008,
    decaySec = 0.9,
    vibRateHz = 0,
    vibCents = 0,
    bendCents = 0,
    bendStartNorm = 0.25,
    bendPeakNorm = 0.65,
  },
) {
  const off = Math.max(0, Math.round(startSec * sr));
  const len = Math.max(1, Math.round(durSec * sr));
  const baseHz = midiToFreq(midi);
  const relSamples = Math.max(1, Math.round(0.025 * sr));
  let phase = 0;

  for (let i = 0; i < len; i++) {
    const idx = off + i;
    if (idx >= buf.length) break;
    const t = i / sr;
    const u = len > 1 ? i / (len - 1) : 0;
    const env =
      Math.min(1, t / Math.max(0.002, attackSec)) *
      Math.exp(-t / Math.max(0.08, decaySec)) *
      Math.min(1, (len - i) / relSamples);

    let centsDelta = 0;
    if (vibRateHz > 0 && vibCents !== 0) {
      const vibRamp = Math.min(1, u * 3.2);
      centsDelta += vibCents * vibRamp * Math.sin(2 * Math.PI * vibRateHz * t);
    }
    if (bendCents !== 0 && u >= bendStartNorm) {
      if (u <= bendPeakNorm) {
        const w = (u - bendStartNorm) / Math.max(0.05, bendPeakNorm - bendStartNorm);
        centsDelta += bendCents * Math.sin((w * Math.PI) / 2);
      } else {
        const w = (u - bendPeakNorm) / Math.max(0.05, 1 - bendPeakNorm);
        centsDelta += bendCents * (1 - 0.35 * w);
      }
    }

    const instHz = baseHz * Math.pow(2, centsDelta / 1200);
    phase += (2 * Math.PI * instHz) / sr;
    let sample = 0;
    for (let h = 0; h < harmonics.length; h++) {
      sample += harmonics[h] * Math.sin(phase * (h + 1));
    }
    buf[idx] += vel * env * sample;
  }
}

function normalizePcm(buf, peak = 0.88) {
  let maxAbs = 0;
  for (let i = 0; i < buf.length; i++) {
    const a = Math.abs(buf[i]);
    if (a > maxAbs) maxAbs = a;
  }
  if (maxAbs > 1e-6) {
    const gain = peak / maxAbs;
    for (let i = 0; i < buf.length; i++) buf[i] *= gain;
  }
  return buf;
}

export function resampleLinear(pcm, fromSr, toSr) {
  if (!pcm || pcm.length === 0) return new Float32Array(0);
  if (fromSr === toSr) return pcm.slice();
  const outLen = Math.max(1, Math.round((pcm.length / fromSr) * toSr));
  const out = new Float32Array(outLen);
  const ratio = fromSr / toSr;
  for (let i = 0; i < outLen; i++) {
    const pos = i * ratio;
    const i0 = Math.floor(pos);
    const i1 = Math.min(pcm.length - 1, i0 + 1);
    const frac = pos - i0;
    out[i] = pcm[i0] * (1 - frac) + pcm[i1] * frac;
  }
  return out;
}

export function synthPresetAudio(presetId) {
  const preset = getPresetById(presetId);
  const sr = BASIC_PITCH_SR;
  const totalSamples = Math.round(preset.durationSec * sr);
  const pcm22k = new Float32Array(totalSamples);

  if (preset.id === "blues-guitar") {
    const guitarHarm = [1.0, 0.48, 0.25, 0.14, 0.07];
    // Swung E-minor pentatonic blues riff with bent notes + low E/A power double stops
    const events = [
      { midi: 40, startSec: 0.06, durSec: 0.68, vel: 0.72 }, // E2 root
      { midi: 52, startSec: 0.08, durSec: 0.36, vel: 0.85 }, // E3
      { midi: 55, startSec: 0.46, durSec: 0.42, vel: 0.92, bendCents: 38 }, // G3 micro-bend!
      { midi: 57, startSec: 0.92, durSec: 0.34, vel: 0.9 }, // A3
      { midi: 58, startSec: 1.28, durSec: 0.28, vel: 0.86 }, // Bb3 blue note
      { midi: 59, startSec: 1.58, durSec: 0.48, vel: 0.95, bendCents: 34, vibRateHz: 5.4, vibCents: 12 }, // B3 bent
      { midi: 45, startSec: 1.58, durSec: 0.65, vel: 0.65 }, // A2 bass
      { midi: 55, startSec: 2.12, durSec: 0.34, vel: 0.88, bendCents: 28 }, // G3
      { midi: 52, startSec: 2.50, durSec: 0.75, vel: 0.94, vibRateHz: 5.0, vibCents: 10 }, // E3 resolve
      { midi: 40, startSec: 2.52, durSec: 0.75, vel: 0.74 }, // E2 resolve
      { midi: 47, startSec: 2.54, durSec: 0.72, vel: 0.68 }, // B2 power fifth
    ];
    for (const ev of events) {
      addSynthVoice(pcm22k, sr, { ...ev, harmonics: guitarHarm, attackSec: 0.005, decaySec: 0.62 });
    }
  } else if (preset.id === "bach-cello") {
    const celloHarm = [1.0, 0.56, 0.3, 0.16, 0.08];
    // Flowing G-major arpeggio inspired by Solo Cello Suite No. 1 (G3-D4-B4-A4-B4-D4-B4-D4...)
    const seq = [
      43, 50, 59, 57, 59, 50, 59, 50,
      43, 52, 60, 59, 60, 52, 60, 52,
    ];
    const step = 0.20;
    for (let i = 0; i < seq.length; i++) {
      addSynthVoice(pcm22k, sr, {
        midi: seq[i],
        startSec: 0.06 + i * step,
        durSec: step * 1.35,
        vel: i % 8 === 0 ? 0.94 : 0.82,
        harmonics: celloHarm,
        attackSec: 0.016,
        decaySec: 0.85,
        vibRateHz: 5.3,
        vibCents: 14,
      });
    }
  } else if (preset.id === "synth-pop") {
    const synthHarm = [1.0, 0.44, 0.28, 0.18, 0.1];
    const padHarm = [1.0, 0.24, 0.09];
    // Driving pop chords (C -> G -> Am -> F) + bright lead hook
    const pads = [
      { notes: [48, 55, 60], startSec: 0.06, durSec: 0.72 },
      { notes: [43, 50, 59], startSec: 0.82, durSec: 0.72 },
      { notes: [45, 52, 60], startSec: 1.58, durSec: 0.72 },
      { notes: [41, 48, 57], startSec: 2.34, durSec: 0.78 },
    ];
    for (const p of pads) {
      for (const m of p.notes) {
        addSynthVoice(pcm22k, sr, {
          midi: m,
          startSec: p.startSec,
          durSec: p.durSec,
          vel: 0.52,
          harmonics: padHarm,
          attackSec: 0.02,
          decaySec: 1.1,
        });
      }
    }
    const lead = [
      [64, 0.06, 0.34], [67, 0.42, 0.34], [72, 0.82, 0.36], [71, 1.20, 0.34],
      [69, 1.58, 0.36], [67, 1.96, 0.34], [65, 2.34, 0.36], [64, 2.72, 0.40],
    ];
    for (const [m, t, d] of lead) {
      addSynthVoice(pcm22k, sr, {
        midi: m,
        startSec: t,
        durSec: d,
        vel: 0.94,
        harmonics: synthHarm,
        attackSec: 0.008,
        decaySec: 0.55,
        vibRateHz: 5.5,
        vibCents: 9,
      });
    }
  } else {
    // Default: "jazz-ii-v-i" (Dm7 -> G7 -> Cmaj7 -> A7 with warm Rhodes harmony + top-line melody)
    const rhodesHarm = [1.0, 0.32, 0.13, 0.06, 0.02];
    const prog = [
      { chord: [50, 57, 60, 65], lead: [69, 67], startSec: 0.06, bar: 0.80 }, // Dm7
      { chord: [43, 53, 59, 62], lead: [65, 64], startSec: 0.88, bar: 0.80 }, // G7
      { chord: [48, 55, 60, 64, 71], lead: [72, 71], startSec: 1.70, bar: 0.80 }, // Cmaj7
      { chord: [45, 55, 61, 64], lead: [69, 67], startSec: 2.52, bar: 0.82 }, // A7
    ];
    for (const step of prog) {
      step.chord.forEach((m, k) => {
        addSynthVoice(pcm22k, sr, {
          midi: m,
          startSec: step.startSec + k * 0.015,
          durSec: step.bar * 0.9,
          vel: 0.64,
          harmonics: rhodesHarm,
          attackSec: 0.009,
          decaySec: 1.15,
        });
      });
      addSynthVoice(pcm22k, sr, {
        midi: step.lead[0],
        startSec: step.startSec + 0.03,
        durSec: 0.38,
        vel: 0.92,
        harmonics: rhodesHarm,
        attackSec: 0.01,
        decaySec: 0.9,
        vibRateHz: 4.8,
        vibCents: 11,
      });
      addSynthVoice(pcm22k, sr, {
        midi: step.lead[1],
        startSec: step.startSec + 0.43,
        durSec: 0.35,
        vel: 0.88,
        harmonics: rhodesHarm,
        attackSec: 0.01,
        decaySec: 0.8,
        vibRateHz: 4.8,
        vibCents: 10,
      });
    }
  }

  normalizePcm(pcm22k, 0.88);
  const pcm16k = resampleLinear(pcm22k, BASIC_PITCH_SR, CREPE_SR);
  return {
    preset,
    pcm22k,
    pcm16k,
    durationSec: pcm22k.length / BASIC_PITCH_SR,
  };
}

// ── 2. Polyphonic Note Extraction & CREPE Pitch-Bend Fusion ─────────────────────────────────────

/**
 * Extract polyphonic MIDI note events from Basic Pitch's raw [frames, 88] note and onset heads.
 * Returns sorted [{ id, midi, name, startSec, durSec, endSec, conf, velocity, source }].
 */
export function extractPolyphonicNotes(
  roll,
  { onsetThresh = 0.36, noteThresh = 0.28, minFrames = 3, maxDurationSec = null } = {},
) {
  if (!roll || !roll.note || !roll.onset || !roll.frames || !roll.keys) return [];
  const { note, onset, frames, keys, midiLow = 21, frameSec = 0.01156 } = roll;
  const maxFrames = maxDurationSec != null && maxDurationSec > 0
    ? Math.min(frames, Math.ceil(maxDurationSec / frameSec))
    : frames;
  const notes = [];

  for (let k = 0; k < keys; k++) {
    let active = false;
    let startF = 0;
    let peak = 0;
    let gap = 0;

    for (let f = 0; f < maxFrames; f++) {
      const idx = f * keys + k;
      const nv = note[idx];
      const ov = onset[idx];
      if (!active) {
        if ((ov >= onsetThresh && nv >= noteThresh) || nv >= Math.max(0.55, noteThresh + 0.22)) {
          active = true;
          startF = f;
          peak = Math.max(nv, ov);
          gap = 0;
        }
      } else {
        // Re-articulate repeated identical pitch only on a distinct new onset peak after onset dipped
        const prevOv = f > 0 ? onset[(f - 1) * keys + k] : 0;
        const nextOv = f + 1 < maxFrames ? onset[(f + 1) * keys + k] : 0;
        const isFreshOnsetPeak =
          ov >= onsetThresh + 0.16 &&
          prevOv < onsetThresh * 0.7 &&
          ov >= nextOv &&
          f - startF >= Math.max(8, minFrames);
        if (isFreshOnsetPeak) {
          notes.push({
            midi: midiLow + k,
            startSec: +(startF * frameSec).toFixed(3),
            durSec: +((f - startF) * frameSec).toFixed(3),
            conf: +clampNumber(peak, 0, 1, 0.7).toFixed(3),
          });
          startF = f;
          peak = Math.max(nv, ov);
          gap = 0;
          continue;
        }
        if (nv > peak) peak = nv;
        if (nv < noteThresh) {
          gap++;
          if (gap >= 3) {
            const endF = f - gap + 1;
            if (endF - startF >= minFrames) {
              notes.push({
                midi: midiLow + k,
                startSec: +(startF * frameSec).toFixed(3),
                durSec: +((endF - startF) * frameSec).toFixed(3),
                conf: +clampNumber(peak, 0, 1, 0.7).toFixed(3),
              });
            }
            active = false;
          }
        } else {
          gap = 0;
        }
      }
    }
    if (active && maxFrames - startF >= minFrames) {
      notes.push({
        midi: midiLow + k,
        startSec: +(startF * frameSec).toFixed(3),
        durSec: +((maxFrames - startF) * frameSec).toFixed(3),
        conf: +clampNumber(peak, 0, 1, 0.7).toFixed(3),
      });
    }
  }

  notes.sort((a, b) => a.startSec - b.startSec || a.midi - b.midi);
  return notes.map((n, idx) => ({
    id: `n-${idx + 1}`,
    midi: n.midi,
    name: midiToName(n.midi),
    startSec: n.startSec,
    durSec: Math.max(0.04, n.durSec),
    endSec: +(n.startSec + Math.max(0.04, n.durSec)).toFixed(3),
    conf: n.conf,
    velocity: Math.max(40, Math.min(127, Math.round(48 + n.conf * 78))),
    source: "basic-pitch",
    pitchBendPoints: [],
    meanCents: null,
    maxBendCents: 0,
  }));
}

/**
 * Fuse CREPE's cent-accurate 16 kHz pitch trajectory onto polyphonic MIDI notes.
 * Matches voiced CREPE frames overlapping each note within ±1.5 semitones (or exact pitch class),
 * attaching continuous pitch-bend curves (`pitchBendPoints`), `meanCents`, and `maxBendCents`.
 */
export function attachCrepePitchBends(
  notes,
  crepeResult,
  { confThreshold = 0.45, maxSemitoneSpan = 1.5 } = {},
) {
  const list = Array.isArray(notes) ? notes : [];
  if (!crepeResult || !crepeResult.f0 || !crepeResult.conf || !crepeResult.times) {
    return list.map((n) => ({
      ...n,
      pitchBendPoints: Array.isArray(n.pitchBendPoints) ? n.pitchBendPoints : [],
      meanCents: n.meanCents ?? null,
      maxBendCents: n.maxBendCents ?? 0,
    }));
  }

  const { f0, conf, times } = crepeResult;
  const nFrames = Math.min(f0.length, conf.length, times.length);
  const maxCents = Math.max(50, maxSemitoneSpan * 100);

  return list.map((note) => {
    const start = note.rawStartSec ?? note.startSec;
    const dur = note.rawDurSec ?? note.durSec;
    const end = start + dur;
    const points = [];
    let weightedSum = 0;
    let weightTotal = 0;
    let maxAbs = 0;

    for (let i = 0; i < nFrames; i++) {
      const t = times[i];
      if (t < start - 0.015) continue;
      if (t > end + 0.015) break;
      const c = conf[i];
      const hz = f0[i];
      if (c < confThreshold || !Number.isFinite(hz) || hz <= 20) continue;

      const midiFloat = freqToMidiFloat(hz);
      if (midiFloat === null) continue;
      const rawCents = (midiFloat - note.midi) * 100;
      if (Math.abs(rawCents) > maxCents) continue;

      const clampedCents = +clampNumber(rawCents, -200, 200, 0).toFixed(1);
      const tNorm = dur > 0 ? clampNumber((t - start) / dur, 0, 1, 0) : 0;
      points.push({ tNorm: +tNorm.toFixed(3), cents: clampedCents, conf: +c.toFixed(3) });
      weightedSum += clampedCents * c;
      weightTotal += c;
      if (Math.abs(clampedCents) > maxAbs) maxAbs = Math.abs(clampedCents);
    }

    // Downsample very dense bend tracks to <= 12 points for clean Canvas + MIDI serialization
    let compact = points;
    if (points.length > 12) {
      compact = [];
      for (let i = 0; i < 12; i++) {
        const idx = Math.round((i / 11) * (points.length - 1));
        compact.push(points[idx]);
      }
    }

    return {
      ...note,
      pitchBendPoints: compact,
      meanCents: weightTotal > 0 ? +(weightedSum / weightTotal).toFixed(1) : null,
      maxBendCents: +maxAbs.toFixed(1),
    };
  });
}

export function summarizeCrepeContour(crepeResult, { confThreshold = 0.45 } = {}) {
  if (!crepeResult || !crepeResult.f0 || !crepeResult.conf || !crepeResult.times) {
    return {
      totalFrames: 0,
      voicedFrames: 0,
      voicedPct: 0,
      medianHz: null,
      medianNote: "—",
      meanAbsCents: null,
      inTunePct: null,
      minMidi: null,
      maxMidi: null,
      peakConfidence: 0,
    };
  }
  const { f0, conf } = crepeResult;
  const n = Math.min(f0.length, conf.length);
  const voicedHz = [];
  const absCents = [];
  let inTune = 0;
  let peakConf = 0;
  let minMidi = Infinity;
  let maxMidi = -Infinity;

  for (let i = 0; i < n; i++) {
    const c = conf[i];
    if (c > peakConf) peakConf = c;
    if (c < confThreshold || !Number.isFinite(f0[i]) || f0[i] <= 20) continue;
    const info = freqToPitchInfo(f0[i]);
    if (info.midi == null) continue;
    voicedHz.push(f0[i]);
    const ac = Math.abs(info.cents);
    absCents.push(ac);
    if (ac <= 15) inTune++;
    if (info.midi < minMidi) minMidi = info.midi;
    if (info.midi > maxMidi) maxMidi = info.midi;
  }

  if (!voicedHz.length) {
    return {
      totalFrames: n,
      voicedFrames: 0,
      voicedPct: 0,
      medianHz: null,
      medianNote: "—",
      meanAbsCents: null,
      inTunePct: null,
      minMidi: null,
      maxMidi: null,
      peakConfidence: +peakConf.toFixed(2),
    };
  }

  voicedHz.sort((a, b) => a - b);
  const medianHz = voicedHz[voicedHz.length >> 1];
  const medianInfo = freqToPitchInfo(medianHz);
  const meanAbsCents = absCents.reduce((a, b) => a + b, 0) / absCents.length;
  return {
    totalFrames: n,
    voicedFrames: voicedHz.length,
    voicedPct: Math.round((voicedHz.length / Math.max(1, n)) * 100),
    medianHz: +medianHz.toFixed(1),
    medianNote: medianInfo.noteName,
    meanAbsCents: +meanAbsCents.toFixed(1),
    inTunePct: Math.round((inTune / voicedHz.length) * 100),
    minMidi,
    maxMidi,
    peakConfidence: +peakConf.toFixed(2),
  };
}

// ── 3. Music Theory: Key Estimation, Scale Snap, Tempo, Quantize, Chords & Guitar TAB ───────────

const KS_MAJOR = [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88];
const KS_MINOR = [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17];

function pearsonCorrelation(a, b) {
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
  if (!Array.isArray(notes) || notes.length === 0) {
    return {
      rootPc: 0,
      rootName: "C",
      mode: "major",
      label: "Undetermined",
      score: 0,
      scaleSet: new Set([0, 2, 4, 5, 7, 9, 11]),
    };
  }
  const pcWeights = new Float64Array(12);
  for (const n of notes) {
    const pc = ((Math.round(n.midi) % 12) + 12) % 12;
    pcWeights[pc] += Math.max(0.05, Number(n.durSec) || 0.1) * (Number(n.conf) || 0.7);
  }
  const candidates = [];
  for (let rootPc = 0; rootPc < 12; rootPc++) {
    const rot = new Float64Array(12);
    for (let i = 0; i < 12; i++) rot[i] = pcWeights[(rootPc + i) % 12];
    const maj = pearsonCorrelation(rot, KS_MAJOR);
    const min = pearsonCorrelation(rot, KS_MINOR);
    const majName = [1, 3, 5, 8, 10].includes(rootPc) ? NOTE_NAMES_FLAT[rootPc] : NOTE_NAMES_SHARP[rootPc];
    const minName = [3, 8, 10].includes(rootPc) ? NOTE_NAMES_FLAT[rootPc] : NOTE_NAMES_SHARP[rootPc];
    candidates.push({ rootPc, rootName: majName, mode: "major", label: `${majName} major`, score: maj });
    candidates.push({ rootPc, rootName: minName, mode: "minor", label: `${minName} minor`, score: min });
  }
  candidates.sort((a, b) => b.score - a.score);
  const best = candidates[0];
  const iv = best.mode === "major" ? [0, 2, 4, 5, 7, 9, 11] : [0, 2, 3, 5, 7, 8, 10];
  return {
    ...best,
    score: +best.score.toFixed(3),
    scaleSet: new Set(iv.map((x) => (best.rootPc + x) % 12)),
  };
}

export function estimateTempo(notes, fallbackBpm = 112) {
  if (!Array.isArray(notes) || notes.length < 3) {
    return { bpm: clampNumber(fallbackBpm, 60, 180, 112), confidence: "low" };
  }
  const starts = notes.map((n) => n.rawStartSec ?? n.startSec).sort((a, b) => a - b);
  const attacks = [starts[0]];
  for (let i = 1; i < starts.length; i++) {
    if (starts[i] - attacks[attacks.length - 1] > 0.055) attacks.push(starts[i]);
  }
  if (attacks.length < 3) {
    return { bpm: clampNumber(fallbackBpm, 60, 180, 112), confidence: "low" };
  }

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
  if (!hist.size) {
    return { bpm: clampNumber(fallbackBpm, 60, 180, 112), confidence: "low" };
  }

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

/**
 * Non-destructively snap notes onto a musical scale & rhythmic grid.
 * Preserves rawStartSec, rawDurSec, and rawMidi so toggling scale/grid back to Off restores originals.
 */
export function transformNotes(
  notes,
  { bpm = 112, grid = "off", rootPc = 0, scaleId = "chromatic" } = {},
) {
  const list = Array.isArray(notes) ? notes : [];
  const scale = SCALE_DEFINITIONS.find((s) => s.id === scaleId) || SCALE_DEFINITIONS[0];
  const allowedPcs = new Set(scale.intervals.map((iv) => (((rootPc % 12) + 12) % 12 + iv) % 12));
  const safeBpm = clampNumber(bpm, 40, 240, 112);
  const gridDef = QUANTIZE_GRIDS.find((g) => g.id === grid) || QUANTIZE_GRIDS[0];
  const stepSec = gridDef.subdiv > 0 ? (60 / safeBpm) / gridDef.subdiv : 0;

  return list.map((n) => {
    const rawMidi = Math.round(n.rawMidi ?? n.midi);
    const rawStartSec = n.rawStartSec ?? n.startSec;
    const rawDurSec = Math.max(0.04, n.rawDurSec ?? n.durSec);

    let snappedMidi = rawMidi;
    if (scale.id !== "chromatic") {
      const pc = ((rawMidi % 12) + 12) % 12;
      if (!allowedPcs.has(pc)) {
        for (let delta = 1; delta <= 6; delta++) {
          const down = rawMidi - delta;
          const up = rawMidi + delta;
          if (down >= 21 && allowedPcs.has(((down % 12) + 12) % 12)) {
            snappedMidi = down;
            break;
          }
          if (up <= 108 && allowedPcs.has(((up % 12) + 12) % 12)) {
            snappedMidi = up;
            break;
          }
        }
      }
    }

    let startSec = rawStartSec;
    let durSec = rawDurSec;
    if (stepSec > 0) {
      startSec = Math.max(0, Math.round(rawStartSec / stepSec) * stepSec);
      durSec = Math.max(stepSec, Math.round(rawDurSec / stepSec) * stepSec);
    }

    return {
      ...n,
      rawMidi,
      rawStartSec,
      rawDurSec,
      midi: snappedMidi,
      name: midiToName(snappedMidi),
      snappedFromMidi: snappedMidi !== rawMidi ? rawMidi : null,
      startSec: +startSec.toFixed(3),
      durSec: +durSec.toFixed(3),
      endSec: +(startSec + durSec).toFixed(3),
    };
  });
}

const CHORD_TEMPLATES = Object.freeze([
  { suffix: "", intervals: [0, 4, 7], quality: "major", bonus: 0.04 },
  { suffix: "m", intervals: [0, 3, 7], quality: "minor", bonus: 0.03 },
  { suffix: "7", intervals: [0, 4, 7, 10], quality: "dom 7", bonus: 0.025 },
  { suffix: "maj7", intervals: [0, 4, 7, 11], quality: "maj 7", bonus: 0.025 },
  { suffix: "m7", intervals: [0, 3, 7, 10], quality: "min 7", bonus: 0.025 },
  { suffix: "dim", intervals: [0, 3, 6], quality: "dim", bonus: 0 },
  { suffix: "sus4", intervals: [0, 5, 7], quality: "sus4", bonus: 0 },
]);

export function detectChordProgression(notes, { windowSec = 0.8 } = {}) {
  if (!Array.isArray(notes) || notes.length === 0) return [];
  const maxT = Math.max(...notes.map((n) => n.startSec + n.durSec));
  const step = Math.max(0.35, Number(windowSec) || 0.8);
  const slices = [];

  for (let t = 0; t < maxT - 0.08; t += step) {
    const tEnd = Math.min(maxT, t + step);
    const pc = new Float64Array(12);
    let lowestMidi = 999;
    let count = 0;

    for (const n of notes) {
      const ov = Math.min(tEnd, n.startSec + n.durSec) - Math.max(t, n.startSec);
      if (ov > 0.03) {
        const p = ((n.midi % 12) + 12) % 12;
        pc[p] += ov * (n.conf || 0.7);
        if (n.midi < lowestMidi) lowestMidi = n.midi;
        count++;
      }
    }
    const sum = pc.reduce((a, b) => a + b, 0);
    if (sum <= 0 || count === 0) continue;

    const activePcs = Array.from(pc).filter((v) => v > sum * 0.08).length;
    if (activePcs < 2) {
      let topPc = 0;
      for (let i = 1; i < 12; i++) if (pc[i] > pc[topPc]) topPc = i;
      slices.push({
        startSec: +t.toFixed(2),
        endSec: +tEnd.toFixed(2),
        chord: NOTE_NAMES_SHARP[topPc],
        quality: "melodic",
        confidence: 0.58,
      });
      continue;
    }

    let best = null;
    const bassPc = lowestMidi < 999 ? ((lowestMidi % 12) + 12) % 12 : -1;
    for (let root = 0; root < 12; root++) {
      for (const tmpl of CHORD_TEMPLATES) {
        const set = new Set(tmpl.intervals.map((iv) => (root + iv) % 12));
        let inSum = 0;
        let outSum = 0;
        let hits = 0;
        for (let p = 0; p < 12; p++) {
          if (set.has(p)) {
            inSum += pc[p];
            if (pc[p] > sum * 0.08) hits++;
          } else {
            outSum += pc[p];
          }
        }
        const coverage = hits / tmpl.intervals.length;
        const bassBonus = root === bassPc ? 0.14 : 0;
        const score = (inSum - outSum * 0.75) / sum + coverage * 0.35 + bassBonus + tmpl.bonus;
        if (!best || score > best.score) {
          best = {
            startSec: +t.toFixed(2),
            endSec: +tEnd.toFixed(2),
            chord: NOTE_NAMES_SHARP[root] + tmpl.suffix,
            quality: tmpl.quality,
            confidence: +clampNumber((inSum / sum) * (0.55 + 0.45 * coverage), 0, 0.99, 0.5).toFixed(2),
            score,
          };
        }
      }
    }
    if (best) {
      slices.push({
        startSec: best.startSec,
        endSec: best.endSec,
        chord: best.chord,
        quality: best.quality,
        confidence: best.confidence,
      });
    }
  }
  return slices;
}

/**
 * Map polyphonic MIDI notes onto standard 6-string guitar TAB (e B G D A E, frets 0–20)
 * using greedy hand-position smoothing and simultaneous-onset string collision avoidance.
 */
export function notesToGuitarTab(notes) {
  const sorted = [...(Array.isArray(notes) ? notes : [])].sort(
    (a, b) => a.startSec - b.startSec || b.midi - a.midi,
  );
  const mapped = [];
  const used = [];
  let prevFret = 3;
  let transposedCount = 0;

  for (const n of sorted) {
    let m = Math.round(n.midi);
    let transposedOctaves = 0;
    while (m < 40) {
      m += 12;
      transposedOctaves++;
    }
    while (m > 84) {
      m -= 12;
      transposedOctaves--;
    }
    if (transposedOctaves !== 0) transposedCount++;

    const busyStrings = new Set(
      used.filter((u) => Math.abs(u.startSec - n.startSec) < 0.06).map((u) => u.stringIdx),
    );

    let best = null;
    for (let s = 0; s < GUITAR_STRINGS.length; s++) {
      const fret = m - GUITAR_STRINGS[s].midi;
      if (fret < 0 || fret > 20) continue;
      const busyPenalty = busyStrings.has(s) ? 100 : 0;
      const openBonus = fret === 0 ? -1.4 : 0;
      const cost = Math.abs(fret - prevFret) + fret * 0.24 + busyPenalty + openBonus;
      if (!best || cost < best.cost) {
        best = { stringIdx: s, fret, cost };
      }
    }
    if (best) {
      if (best.fret > 0) prevFret = Math.round(prevFret * 0.5 + best.fret * 0.5);
      const item = {
        ...n,
        stringIdx: best.stringIdx,
        stringName: GUITAR_STRINGS[best.stringIdx].name,
        fret: best.fret,
        transposedOctaves,
      };
      mapped.push(item);
      used.push(item);
    }
  }
  return { tabNotes: mapped, transposedCount };
}

export function formatAsciiTab(tabNotes, totalSec = 3.4) {
  if (!Array.isArray(tabNotes) || tabNotes.length === 0) {
    return "e|------------------------------------------------|\nB|------------------------------------------------|\nG|------------------------------------------------|\nD|------------------------------------------------|\nA|------------------------------------------------|\nE|------------------------------------------------|";
  }
  const cols = Math.max(24, Math.min(54, Math.round(totalSec * 14)));
  const grid = GUITAR_STRINGS.map(() => Array(cols).fill("--"));
  const span = Math.max(0.5, totalSec);
  for (const n of tabNotes) {
    const col = Math.min(cols - 1, Math.max(0, Math.floor((n.startSec / span) * (cols - 1))));
    const s = String(n.fret);
    grid[n.stringIdx][col] = s.length === 1 ? `${s}-` : s.slice(0, 2);
  }
  return GUITAR_STRINGS.map((st, idx) => `${st.name}|-${grid[idx].join("")}|`).join("\n");
}

// ── 4. Binary Standard MIDI File (.mid, SMF Type 0) & RIFF WAV Encoders ─────────────────────────

function writeVlq(out, val) {
  let v = Math.max(0, Math.floor(val));
  const bytes = [v & 0x7f];
  v >>= 7;
  while (v > 0) {
    bytes.push((v & 0x7f) | 0x80);
    v >>= 7;
  }
  for (let i = bytes.length - 1; i >= 0; i--) out.push(bytes[i]);
}

function pushU16(out, v) {
  out.push((v >> 8) & 0xff, v & 0xff);
}

function pushU32(out, v) {
  out.push((v >>> 24) & 0xff, (v >>> 16) & 0xff, (v >>> 8) & 0xff, v & 0xff);
}

function pushAscii(out, str) {
  for (let i = 0; i < str.length; i++) out.push(str.charCodeAt(i) & 0x7f);
}

/**
 * Encode note events (+ optional CREPE pitch-bend curves) into a standards-compliant binary
 * Standard MIDI File (SMF Type 0, 480 TPQ) with valid MThd and MTrk chunks.
 */
export function encodeStandardMidiFile(
  notes,
  {
    bpm = 112,
    trackName = "WebAI Melody Studio",
    gmProgram = 4,
    includePitchBends = true,
  } = {},
) {
  const tpq = 480;
  const safeBpm = clampNumber(bpm, 40, 240, 112);
  const usPerQuarter = Math.round(60_000_000 / safeBpm);
  const ticksPerSec = (tpq * safeBpm) / 60;
  const safeName = String(trackName || "WebAI Melody Studio").replace(/[^\x20-\x7e]/g, "").slice(0, 64) || "Melody Studio";
  const program = Math.max(0, Math.min(127, Math.round(Number(gmProgram) || 0)));

  const track = [];
  // Meta: Track Name (0xFF 0x03)
  writeVlq(track, 0);
  track.push(0xff, 0x03, safeName.length);
  pushAscii(track, safeName);
  // Meta: Set Tempo (0xFF 0x51 0x03 tt tt tt)
  writeVlq(track, 0);
  track.push(0xff, 0x51, 0x03, (usPerQuarter >> 16) & 0xff, (usPerQuarter >> 8) & 0xff, usPerQuarter & 0xff);
  // Program Change (Channel 0)
  writeVlq(track, 0);
  track.push(0xc0, program);
  // RPN 0,0 -> Pitch Bend Sensitivity = ±2 semitones (Channel 0)
  writeVlq(track, 0);
  track.push(0xb0, 101, 0, 0, 0xb0, 100, 0, 0, 0xb0, 6, 2, 0, 0xb0, 38, 0);

  const events = [];
  let pitchBendCount = 0;

  for (const n of Array.isArray(notes) ? notes : []) {
    const pitch = Math.max(21, Math.min(108, Math.round(n.midi)));
    const vel = Math.max(40, Math.min(127, Math.round(n.velocity ?? (48 + (n.conf || 0.75) * 78))));
    const onTick = Math.max(0, Math.round(n.startSec * ticksPerSec));
    const offTick = Math.max(
      onTick + Math.round(tpq / 8),
      Math.round((n.startSec + Math.max(0.04, n.durSec)) * ticksPerSec),
    );
    events.push({ tick: onTick, order: 1, bytes: [0x90, pitch, vel] });
    events.push({ tick: offTick, order: 0, bytes: [0x80, pitch, 0] });

    if (includePitchBends && Array.isArray(n.pitchBendPoints) && n.pitchBendPoints.length > 0) {
      for (const pt of n.pitchBendPoints) {
        if (Math.abs(pt.cents) < 6) continue;
        const bendTick = Math.max(onTick, Math.min(offTick - 1, Math.round(onTick + pt.tNorm * (offTick - onTick))));
        // ±200 cents -> 0..16383 centered at 8192
        const raw14 = Math.max(0, Math.min(16383, Math.round(8192 + (pt.cents / 200) * 8191)));
        const lsb = raw14 & 0x7f;
        const msb = (raw14 >> 7) & 0x7f;
        events.push({ tick: bendTick, order: 2, bytes: [0xe0, lsb, msb] });
        pitchBendCount++;
      }
      // Re-center pitch wheel cleanly at note end
      events.push({ tick: offTick, order: 0, bytes: [0xe0, 0x00, 0x40] });
    }
  }

  events.sort((a, b) => a.tick - b.tick || a.order - b.order);

  let prevTick = 0;
  for (const ev of events) {
    const delta = Math.max(0, ev.tick - prevTick);
    writeVlq(track, delta);
    for (const b of ev.bytes) track.push(b);
    prevTick = ev.tick;
  }

  // Meta: End of Track (0xFF 0x2F 0x00)
  writeVlq(track, 0);
  track.push(0xff, 0x2f, 0x00);

  const out = [];
  pushAscii(out, "MThd");
  pushU32(out, 6);
  pushU16(out, 0); // SMF Format 0
  pushU16(out, 1); // 1 track
  pushU16(out, tpq);
  pushAscii(out, "MTrk");
  pushU32(out, track.length);
  for (let i = 0; i < track.length; i++) out.push(track[i]);

  const bytes = new Uint8Array(out);
  const hexHeader = Array.from(bytes.slice(0, Math.min(36, bytes.length)))
    .map((b) => b.toString(16).padStart(2, "0"))
    .join(" ");

  return {
    bytes,
    eventCount: events.length,
    noteCount: Array.isArray(notes) ? notes.length : 0,
    pitchBendCount,
    tpq,
    bpm: safeBpm,
    gmProgram: program,
    hexHeader,
  };
}

export function parseStandardMidiHeader(bytes) {
  if (!(bytes instanceof Uint8Array) || bytes.length < 22) {
    throw new Error("Invalid MIDI payload: fewer than 22 bytes");
  }
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const headerTag = String.fromCharCode(bytes[0], bytes[1], bytes[2], bytes[3]);
  const headerLen = dv.getUint32(4, false);
  const format = dv.getUint16(8, false);
  const tracks = dv.getUint16(10, false);
  const tpq = dv.getUint16(12, false);
  const trackTag = String.fromCharCode(bytes[14], bytes[15], bytes[16], bytes[17]);
  const trackLen = dv.getUint32(18, false);
  return {
    headerTag,
    headerLen,
    format,
    tracks,
    tpq,
    trackTag,
    trackLen,
    matchesSize: 22 + trackLen === bytes.length,
  };
}

/**
 * Pure deterministic polyphonic PCM synthesizer for instant offline .wav bounce (works in both
 * browser and Node without AudioContext quirks). Respects voice timbre, speed rate, and A-B loop.
 */
export function renderNotesToPcm(
  notes,
  {
    voiceId = "rhodes",
    rate = 1.0,
    sampleRate = BASIC_PITCH_SR,
    loopEnabled = false,
    loopStartSec = 0,
    loopEndSec = null,
  } = {},
) {
  const voice = getSynthVoiceById(voiceId);
  const safeRate = clampNumber(rate, 0.5, 1.5, 1.0);
  const list = Array.isArray(notes) ? notes : [];

  const loopActive = Boolean(loopEnabled && loopEndSec != null && loopEndSec > loopStartSec);
  const filtered = loopActive
    ? list.filter((n) => n.startSec < loopEndSec && n.endSec > loopStartSec)
    : list;

  if (filtered.length === 0) {
    return new Float32Array(Math.round(sampleRate * 0.25));
  }

  const originSec = loopActive
    ? loopStartSec
    : Math.min(...filtered.map((n) => n.startSec));
  const rawSpan = loopActive
    ? loopEndSec - loopStartSec
    : Math.max(...filtered.map((n) => n.endSec)) - originSec;

  const totalSec = Math.max(0.25, rawSpan / safeRate + 0.35);
  const buf = new Float32Array(Math.round(totalSec * sampleRate));

  for (const n of filtered) {
    const nEnd = Number.isFinite(n.endSec) ? n.endSec : n.startSec + n.durSec;
    const clippedStart = loopActive ? Math.max(n.startSec, loopStartSec) : n.startSec;
    const clippedEnd = loopActive ? Math.min(nEnd, loopEndSec) : nEnd;
    const startSec = Math.max(0, (clippedStart - originSec) / safeRate);
    const durSec = Math.max(0.06, Math.max(0, clippedEnd - clippedStart) / safeRate);
    const vel = clampNumber((n.velocity ?? 96) / 127, 0.25, 1.0, 0.78);
    const meanBend = Number.isFinite(n.meanCents) ? clampNumber(n.meanCents, -100, 100, 0) : 0;
    addSynthVoice(buf, sampleRate, {
      startSec,
      durSec,
      midi: n.midi,
      vel,
      harmonics: voice.harmonics,
      attackSec: voice.attackSec,
      decaySec: voice.decaySec,
      bendCents: Math.abs(meanBend) >= 8 ? meanBend : 0,
    });
  }
  return normalizePcm(buf, 0.88);
}

/** Encode mono Float32Array PCM into a 16-bit signed RIFF/WAVE Uint8Array. */
export function encodeWavPcm16(pcm, sampleRate = BASIC_PITCH_SR) {
  const n = pcm ? pcm.length : 0;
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
  dv.setUint16(20, 1, true); // PCM
  dv.setUint16(22, 1, true); // Mono
  dv.setUint32(24, sampleRate, true);
  dv.setUint32(28, sampleRate * 2, true);
  dv.setUint16(32, 2, true);
  dv.setUint16(34, 16, true);
  writeStr(36, "data");
  dv.setUint32(40, n * 2, true);
  for (let i = 0; i < n; i++) {
    const s = Math.max(-1, Math.min(1, pcm[i]));
    dv.setInt16(44 + i * 2, Math.round(s * 32767), true);
  }
  return new Uint8Array(buf);
}

// ── 5. Formula-Safe CSV & Snapshot-Aligned JSON Note Sheet Exporters ────────────────────────────

const CSV_FORMULA_PREFIX_RE = /^[\t\r\n ]*[=+\-@]|^[\t\r\n]/;

export function sanitizeCsvCell(value) {
  let str = value == null ? "" : String(value);
  if (CSV_FORMULA_PREFIX_RE.test(str)) {
    str = `'${str}`;
  }
  if (/[",\r\n]/.test(str) || str.startsWith("'")) {
    return `"${str.replace(/"/g, '""')}"`;
  }
  return str;
}

export function formatNoteSheetCsv(snapshot) {
  const s = snapshot || {};
  const headers = [
    "note_index",
    "note_id",
    "note_name",
    "midi",
    "freq_hz",
    "start_sec",
    "duration_sec",
    "end_sec",
    "velocity",
    "confidence",
    "crepe_mean_cents",
    "crepe_max_bend_cents",
    "guitar_string",
    "guitar_fret",
    "snapped_from_midi",
    "source_label",
    "detected_key",
    "top_genre",
    "synth_voice",
    "bpm",
    "quantize_grid",
    "scale_snap",
  ];
  const rows = [headers.join(",")];
  const notes = Array.isArray(s.notes) ? s.notes : [];
  const tabById = new Map((s.tabNotes || []).map((t) => [t.id, t]));

  notes.forEach((n, idx) => {
    const tab = tabById.get(n.id);
    const cells = [
      idx + 1,
      n.id || `n-${idx + 1}`,
      n.name || midiToName(n.midi),
      n.midi,
      midiToFreq(n.midi).toFixed(2),
      Number(n.startSec || 0).toFixed(3),
      Number(n.durSec || 0).toFixed(3),
      Number(n.endSec || (n.startSec + n.durSec)).toFixed(3),
      n.velocity ?? "",
      n.conf != null ? Number(n.conf).toFixed(3) : "",
      n.meanCents != null ? Number(n.meanCents).toFixed(1) : "",
      n.maxBendCents != null ? Number(n.maxBendCents).toFixed(1) : "",
      tab ? tab.stringName : "",
      tab ? tab.fret : "",
      n.snappedFromMidi ?? "",
      s.sourceLabel || "",
      s.key?.label || "",
      s.genreMatch?.genreLabel || "",
      s.voiceLabel || "",
      s.bpm ?? "",
      s.quantizeGrid || "off",
      s.scaleId || "chromatic",
    ];
    rows.push(cells.map(sanitizeCsvCell).join(","));
  });
  return `${rows.join("\n")}\n`;
}

export function formatNoteSheetJson(snapshot) {
  const s = snapshot || {};
  const payload = {
    schema: "webai.melody-studio.v1",
    exportedAt: s.exportedAt || new Date().toISOString(),
    source: {
      id: s.sourceId || "unknown",
      label: s.sourceLabel || "Untitled clip",
      kind: s.sourceKind || "synth",
      durationSec: +(Number(s.durationSec) || 0).toFixed(3),
    },
    models: {
      stage1Transcription: {
        modelId: BASIC_PITCH_MODEL_ID,
        runtime: BASIC_PITCH_RUNTIME,
        dtype: BASIC_PITCH_DTYPE,
        sizeMB: BASIC_PITCH_SIZE_MB,
        active: Boolean(s.stagesAvailable?.basicPitch),
        ms: s.timingsMs?.basicPitch ?? null,
      },
      stage2Pitch: {
        modelId: CREPE_MODEL_ID,
        runtime: CREPE_RUNTIME,
        dtype: CREPE_DTYPE,
        sizeMB: CREPE_SIZE_MB,
        active: Boolean(s.stagesAvailable?.crepe),
        ms: s.timingsMs?.crepe ?? null,
      },
      stage3Genre: {
        modelId: GENRE_MODEL_ID,
        runtime: GENRE_RUNTIME,
        dtype: GENRE_DTYPE,
        sizeMB: GENRE_SIZE_MB,
        active: Boolean(s.stagesAvailable?.genre),
        ms: s.timingsMs?.genre ?? null,
      },
    },
    musicalControls: {
      bpm: s.bpm ?? 112,
      estimatedBpm: s.estimatedBpm ?? null,
      playbackRate: s.playbackRate ?? 1.0,
      quantizeGrid: s.quantizeGrid || "off",
      scaleId: s.scaleId || "chromatic",
      keyRootPc: s.keyRootPc ?? null,
      loopEnabled: Boolean(s.loopEnabled),
      loopStartSec: +(Number(s.loopStartSec) || 0).toFixed(3),
      loopEndSec: +(Number(s.loopEndSec) || 0).toFixed(3),
      synthVoiceId: s.voiceId || "rhodes",
      synthVoiceLabel: s.voiceLabel || "Warm Rhodes",
    },
    analysis: {
      detectedKey: s.key?.label || "Undetermined",
      crepeSummary: s.crepeSummary || null,
      genreTopMatch: s.genreMatch
        ? {
            genreId: s.genreMatch.genreId,
            genreLabel: s.genreMatch.genreLabel,
            score: s.genreMatch.score,
            matchedVoice: s.genreMatch.voice?.id || null,
          }
        : null,
      genres: Array.isArray(s.genres) ? s.genres : [],
      chords: Array.isArray(s.chords) ? s.chords : [],
    },
    notes: Array.isArray(s.notes) ? s.notes : [],
    guitarTab: Array.isArray(s.tabNotes)
      ? s.tabNotes.map((t) => ({
          id: t.id,
          midi: t.midi,
          name: t.name,
          startSec: t.startSec,
          durSec: t.durSec,
          string: t.stringName,
          stringIndex: t.stringIdx,
          fret: t.fret,
          transposedOctaves: t.transposedOctaves,
        }))
      : [],
  };
  return `${JSON.stringify(payload, null, 2)}\n`;
}

// ── 6. Canvas Layout & Geometry Helpers (Pure Math for Crisp Mobile + Desktop Rendering) ────────

export function computePianoRollBounds(notes, crepeResult, { confThreshold = 0.45 } = {}) {
  let minMidi = Infinity;
  let maxMidi = -Infinity;
  for (const n of Array.isArray(notes) ? notes : []) {
    if (n.midi < minMidi) minMidi = n.midi;
    if (n.midi > maxMidi) maxMidi = n.midi;
  }
  if (crepeResult?.f0 && crepeResult?.conf) {
    const len = Math.min(crepeResult.f0.length, crepeResult.conf.length);
    for (let i = 0; i < len; i++) {
      if (crepeResult.conf[i] < confThreshold || crepeResult.f0[i] <= 20) continue;
      const mf = freqToMidiFloat(crepeResult.f0[i]);
      if (mf != null) {
        const m = Math.round(mf);
        if (m < minMidi) minMidi = m;
        if (m > maxMidi) maxMidi = m;
      }
    }
  }
  if (!Number.isFinite(minMidi) || !Number.isFinite(maxMidi)) {
    return { minMidi: 48, maxMidi: 76 };
  }
  const padLo = Math.max(21, minMidi - 3);
  const padHi = Math.min(108, maxMidi + 3);
  if (padHi - padLo < 16) {
    const mid = Math.round((padLo + padHi) / 2);
    return {
      minMidi: Math.max(21, mid - 8),
      maxMidi: Math.min(108, mid + 8),
    };
  }
  return { minMidi: padLo, maxMidi: padHi };
}

export function hitTestPianoRollNote(notes, x, y, layout) {
  if (!Array.isArray(notes) || !layout) return null;
  const { plotX, plotY, plotW, plotH, totalSec, minMidi, maxMidi } = layout;
  if (x < plotX || x > plotX + plotW || y < plotY || y > plotY + plotH) return null;
  const spanMidi = Math.max(1, maxMidi - minMidi + 1);
  const rowH = plotH / spanMidi;

  // Iterate reverse so top-rendered notes win tie-breakers
  for (let i = notes.length - 1; i >= 0; i--) {
    const n = notes[i];
    const nx = plotX + (n.startSec / Math.max(0.2, totalSec)) * plotW;
    const nw = Math.max(8, (n.durSec / Math.max(0.2, totalSec)) * plotW);
    const ny = plotY + (maxMidi - n.midi) * rowH;
    const padY = Math.max(2, rowH * 0.25);
    if (x >= nx - 3 && x <= nx + nw + 3 && y >= ny - padY && y <= ny + rowH + padY) {
      return n;
    }
  }
  return null;
}

export function canvasPointToNoteSlot(x, y, layout) {
  if (!layout) return null;
  const { plotX, plotY, plotW, plotH, totalSec, minMidi, maxMidi } = layout;
  if (x < plotX || x > plotX + plotW || y < plotY || y > plotY + plotH) return null;
  const tNorm = clampNumber((x - plotX) / Math.max(1, plotW), 0, 1, 0);
  const yNorm = clampNumber((y - plotY) / Math.max(1, plotH), 0, 1, 0);
  const spanMidi = Math.max(1, maxMidi - minMidi + 1);
  const midi = Math.max(21, Math.min(108, maxMidi - Math.floor(yNorm * spanMidi)));
  const startSec = +(tNorm * Math.max(0.2, totalSec)).toFixed(3);
  return { midi, startSec, name: midiToName(midi) };
}
