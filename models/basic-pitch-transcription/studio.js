// Shared client-side helpers for the Basic Pitch 4-rung use-case ladder.
//
// Everything here is pure JavaScript + Web Audio + Canvas (zero bundled media files, zero network calls):
// - Procedural polyphonic audio presets (22050 Hz Float32Array + WAV Blob for <audio> playback)
// - High-quality resampling to 16000 Hz for Stage 2 audio classifiers (multi-model rung)
// - Real-time Web Audio synth playback (Piano / Chiptune Square / Warm Pad) with playhead callbacks
// - Music theory post-processing over Basic Pitch's real extracted notes:
//     * Krumhansl-Schmuckler key & mode estimation
//     * Inter-onset interval (IOI) tempo estimation
//     * Beat-grid MIDI quantization (1/4, 1/8, 1/16)
//     * Standards-compliant binary Standard MIDI File (SMF Type 0 .mid) encoder
//     * Measure/slice chord progression detector (Major, Minor, 7, maj7, m7, dim, sus4)
//     * 6-string standard-tuning guitar TAB mapper + ASCII tab renderer
// - Theme-aware piano roll & guitar TAB canvas renderers using public/styles.css tokens only.

import { SR, midiToName } from "./transcribe.js";

export { SR, midiToName };

const NOTE_PC = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];
const FLAT_PC = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"];

/** Yield control back to the browser between chunks to keep INP responsive (modern-web-guidance). */
export async function yieldToMain() {
  if (typeof globalThis.scheduler?.yield === "function") {
    await globalThis.scheduler.yield();
  } else {
    await new Promise((resolve) => setTimeout(resolve, 0));
  }
}

export function midiToFreq(midi) {
  return 440 * Math.pow(2, (midi - 69) / 12);
}

export function escapeHTML(s) {
  return String(s).replace(/[&<>"']/g, (c) => (
    { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]
  ));
}

// ---------------------------------------------------------------------------
// 1. Procedural Polyphonic Audio Presets (22050 Hz mono, zero bundled WAVs)
// ---------------------------------------------------------------------------

const PIANO_HARM = [1, 0.28, 0.1, 0.04];
const GUITAR_HARM = [1, 0.45, 0.22, 0.12, 0.06];
const HUM_HARM = [1, 0.22, 0.07];

function addVoice(buf, startSec, durSec, midi, vel = 0.85, style = "piano") {
  const off = Math.max(0, Math.round(startSec * SR));
  const len = Math.max(1, Math.round(durSec * SR));
  const f0 = midiToFreq(midi);
  const harm = style === "guitar" ? GUITAR_HARM : style === "hum" ? HUM_HARM : PIANO_HARM;
  const attack = style === "hum" ? 0.014 : 0.006;
  const decay = style === "guitar" ? 0.65 : style === "hum" ? 1.8 : 0.9;
  const relSamples = Math.max(1, Math.round((style === "hum" ? 0.03 : 0.02) * SR));
  const vibRate = style === "hum" ? 5.2 : 0;
  const vibDepth = style === "hum" ? 0.004 : 0;

  for (let i = 0; i < len; i++) {
    const idx = off + i;
    if (idx >= buf.length) break;
    const s = i / SR;
    const env = Math.min(1, s / attack) * Math.exp(-s / decay) * Math.min(1, (len - i) / relSamples);
    const phaseScale = vibDepth ? 1 + vibDepth * Math.sin(2 * Math.PI * vibRate * s) : 1;
    let val = 0;
    for (let h = 0; h < harm.length; h++) {
      val += harm[h] * Math.sin(2 * Math.PI * f0 * phaseScale * (h + 1) * (idx / SR));
    }
    buf[idx] += vel * env * val;
  }
}

function normalizeAudio(buf, peak = 0.88) {
  let mx = 0;
  for (let i = 0; i < buf.length; i++) {
    const a = Math.abs(buf[i]);
    if (a > mx) mx = a;
  }
  if (mx > 0) {
    const k = peak / mx;
    for (let i = 0; i < buf.length; i++) buf[i] *= k;
  }
  return buf;
}

export const PRESETS = {
  "piano-arpeggio": {
    id: "piano-arpeggio",
    label: "Piano C-Major Arpeggio",
    shortLabel: "C-Major Arpeggio",
    bpm: 120,
    durationSec: 2.2,
    description: "Ascending & descending Cmaj7 arpeggio with sustained resonance",
    synth() {
      const buf = new Float32Array(Math.round(this.durationSec * SR));
      const seq = [60, 64, 67, 71, 72, 67, 64, 60];
      const step = 0.25;
      seq.forEach((m, i) => addVoice(buf, 0.06 + i * step, step * 1.65, m, 0.9, "piano"));
      return normalizeAudio(buf);
    },
  },
  "pop-chords": {
    id: "pop-chords",
    label: "Pop Chords (C – G – Am – F)",
    shortLabel: "Pop I–V–vi–IV",
    bpm: 120,
    durationSec: 3.2,
    description: "Four classic pop triads — C major, G major, A minor, F major",
    synth() {
      const buf = new Float32Array(Math.round(this.durationSec * SR));
      const prog = [
        [48, 60, 64, 67], // C
        [43, 59, 62, 67], // G
        [45, 60, 64, 69], // Am
        [41, 57, 60, 65], // F
      ];
      const bar = 0.76;
      prog.forEach((chord, i) => {
        chord.forEach((m, k) => addVoice(buf, 0.06 + i * bar + k * 0.012, bar * 0.92, m, 0.78, "piano"));
      });
      return normalizeAudio(buf);
    },
  },
  "jazz-ii-v-i": {
    id: "jazz-ii-v-i",
    label: "Jazz ii–V–I (Dm7 – G7 – Cmaj7)",
    shortLabel: "Jazz ii–V–I",
    bpm: 108,
    durationSec: 3.2,
    description: "Rich 4-voice jazz chord progression with seventh voicings",
    synth() {
      const buf = new Float32Array(Math.round(this.durationSec * SR));
      const prog = [
        [50, 60, 65, 69], // Dm7
        [43, 59, 62, 65], // G7
        [48, 60, 64, 67, 71], // Cmaj7
        [48, 60, 64, 69], // C6
      ];
      const bar = 0.76;
      prog.forEach((chord, i) => {
        chord.forEach((m, k) => addVoice(buf, 0.06 + i * bar + k * 0.018, bar * 0.9, m, 0.75, "piano"));
      });
      return normalizeAudio(buf);
    },
  },
  "bass-melody-duet": {
    id: "bass-melody-duet",
    label: "Bass + Melody Duet",
    shortLabel: "Bass + Melody",
    bpm: 120,
    durationSec: 2.6,
    description: "Left-hand C3/F2/G2/C3 bassline under a right-hand treble melody",
    synth() {
      const buf = new Float32Array(Math.round(this.durationSec * SR));
      const bass = [
        [48, 0.05, 0.6],
        [41, 0.68, 0.6],
        [43, 1.31, 0.6],
        [48, 1.94, 0.6],
      ];
      for (const [m, t, d] of bass) addVoice(buf, t, d, m, 0.8, "piano");
      const mel = [72, 74, 76, 77, 79, 76, 74, 72];
      mel.forEach((m, i) => addVoice(buf, 0.06 + i * 0.3, 0.36, m, 0.85, "piano"));
      return normalizeAudio(buf);
    },
  },
  "vocal-hum": {
    id: "vocal-hum",
    label: "Hummed Melody (Ode Motif)",
    shortLabel: "Hummed Melody",
    bpm: 120,
    durationSec: 2.8,
    description: "Warm vibrato vocal-style melody ideal for hum-to-MIDI quantization",
    synth() {
      const buf = new Float32Array(Math.round(this.durationSec * SR));
      const notes = [
        [64, 0.06, 0.31], // E4
        [64, 0.39, 0.31], // E4
        [65, 0.72, 0.31], // F4
        [67, 1.05, 0.31], // G4
        [67, 1.38, 0.31], // G4
        [65, 1.71, 0.31], // F4
        [64, 2.04, 0.31], // E4
        [62, 2.37, 0.36], // D4
      ];
      for (const [m, t, d] of notes) addVoice(buf, t, d, m, 0.92, "hum");
      return normalizeAudio(buf);
    },
  },
  "guitar-riff": {
    id: "guitar-riff",
    label: "Acoustic Guitar Riff (Em – G – D – C)",
    shortLabel: "Guitar Riff",
    bpm: 112,
    durationSec: 3.2,
    description: "Plucked 6-string guitar chord-melody riff in standard tuning",
    synth() {
      const buf = new Float32Array(Math.round(this.durationSec * SR));
      const events = [
        // Em
        [40, 0.06, 0.72], [47, 0.08, 0.7], [52, 0.1, 0.68], [55, 0.42, 0.36],
        // G
        [43, 0.84, 0.72], [47, 0.86, 0.7], [50, 0.88, 0.68], [59, 1.2, 0.36],
        // D
        [50, 1.62, 0.72], [57, 1.64, 0.7], [62, 1.66, 0.68], [66, 1.98, 0.36],
        // C
        [48, 2.4, 0.72], [52, 2.42, 0.7], [55, 2.44, 0.68], [60, 2.74, 0.4],
      ];
      for (const [m, t, d] of events) addVoice(buf, t, d, m, 0.82, "guitar");
      return normalizeAudio(buf);
    },
  },
};

export function synthPreset(id) {
  const p = PRESETS[id] || PRESETS["pop-chords"];
  return { preset: p, pcm22k: p.synth() };
}

/** Encode a mono Float32Array into an uncompressed 16-bit PCM WAV Blob (for <audio> playback). */
export function floatToWavBlob(pcm, sr = SR) {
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
  dv.setUint32(24, sr, true);
  dv.setUint32(28, sr * 2, true);
  dv.setUint16(32, 2, true);
  dv.setUint16(34, 16, true);
  writeStr(36, "data");
  dv.setUint32(40, n * 2, true);
  for (let i = 0; i < n; i++) {
    const s = Math.max(-1, Math.min(1, pcm[i]));
    dv.setInt16(44 + i * 2, Math.round(s * 32767), true);
  }
  return new Blob([buf], { type: "audio/wav" });
}

/** Resample mono Float32Array from `fromSr` to `toSr` via OfflineAudioContext (with linear fallback). */
export async function resampleMono(pcm, fromSr, toSr) {
  if (fromSr === toSr) return pcm.slice();
  const outLen = Math.max(1, Math.round((pcm.length / fromSr) * toSr));
  if (typeof OfflineAudioContext !== "undefined") {
    try {
      const off = new OfflineAudioContext(1, outLen, toSr);
      const abuf = off.createBuffer(1, pcm.length, fromSr);
      abuf.copyToChannel(pcm, 0);
      const src = off.createBufferSource();
      src.buffer = abuf;
      src.connect(off.destination);
      src.start(0);
      const rendered = await off.startRendering();
      return rendered.getChannelData(0).slice();
    } catch {
      // fall through to linear resampling
    }
  }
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

// ---------------------------------------------------------------------------
// 2. Web Audio MIDI Synth Playback (Piano / Chiptune / Warm Pad)
// ---------------------------------------------------------------------------

export class NotePlayer {
  constructor() {
    this.ctx = null;
    this.playing = false;
    this.nodes = [];
    this.rafId = 0;
    this.stopTimer = 0;
  }

  _ensureCtx() {
    if (!this.ctx) {
      const AC = globalThis.AudioContext || globalThis.webkitAudioContext;
      this.ctx = new AC();
    }
    if (this.ctx.state === "suspended") this.ctx.resume().catch(() => {});
    return this.ctx;
  }

  stop() {
    this.playing = false;
    cancelAnimationFrame(this.rafId);
    clearTimeout(this.stopTimer);
    for (const n of this.nodes) {
      try { n.stop?.(); } catch { /* already stopped */ }
      try { n.disconnect?.(); } catch { /* ignore */ }
    }
    this.nodes = [];
  }

  /**
   * Play extracted note events [{ midi, startSec, durSec, conf }].
   * @param {Array} notes
   * @param {{ timbre?: "piano"|"chiptune"|"pad", rate?: number, onTime?: (sec:number)=>void, onEnd?: ()=>void }} opts
   */
  play(notes, { timbre = "piano", rate = 1, onTime, onEnd } = {}) {
    this.stop();
    if (!notes || !notes.length) {
      onEnd?.();
      return;
    }
    const ctx = this._ensureCtx();
    const now = ctx.currentTime + 0.04;
    const master = ctx.createGain();
    master.gain.value = 0.28;
    master.connect(ctx.destination);
    this.nodes.push(master);

    const minStart = Math.min(...notes.map((n) => n.startSec));
    let maxEnd = 0;

    for (const n of notes) {
      const start = Math.max(0, (n.startSec - minStart) / rate);
      const dur = Math.max(0.08, n.durSec / rate);
      const t0 = now + start;
      const t1 = t0 + dur;
      maxEnd = Math.max(maxEnd, start + dur);

      const freq = midiToFreq(n.midi);
      const vel = Math.max(0.25, Math.min(1, n.conf || 0.75));
      const env = ctx.createGain();
      env.connect(master);
      this.nodes.push(env);

      if (timbre === "chiptune") {
        const osc = ctx.createOscillator();
        osc.type = "square";
        osc.frequency.setValueAtTime(freq, t0);
        const filt = ctx.createBiquadFilter();
        filt.type = "lowpass";
        filt.frequency.setValueAtTime(2800, t0);
        osc.connect(filt);
        filt.connect(env);
        env.gain.setValueAtTime(0.0001, t0);
        env.gain.linearRampToValueAtTime(0.32 * vel, t0 + 0.008);
        env.gain.setValueAtTime(0.24 * vel, Math.max(t0 + 0.012, t1 - 0.02));
        env.gain.exponentialRampToValueAtTime(0.0001, t1 + 0.03);
        osc.start(t0);
        osc.stop(t1 + 0.04);
        this.nodes.push(osc, filt);
      } else if (timbre === "pad") {
        const osc1 = ctx.createOscillator();
        const osc2 = ctx.createOscillator();
        osc1.type = "sawtooth";
        osc2.type = "triangle";
        osc1.frequency.setValueAtTime(freq, t0);
        osc2.frequency.setValueAtTime(freq * 1.004, t0);
        const filt = ctx.createBiquadFilter();
        filt.type = "lowpass";
        filt.frequency.setValueAtTime(1400, t0);
        osc1.connect(filt);
        osc2.connect(filt);
        filt.connect(env);
        const atk = Math.min(0.12, dur * 0.4);
        env.gain.setValueAtTime(0.0001, t0);
        env.gain.linearRampToValueAtTime(0.36 * vel, t0 + atk);
        env.gain.exponentialRampToValueAtTime(0.0001, t1 + 0.25);
        osc1.start(t0);
        osc2.start(t0);
        osc1.stop(t1 + 0.28);
        osc2.stop(t1 + 0.28);
        this.nodes.push(osc1, osc2, filt);
      } else {
        // Warm electric/acoustic piano-like dual oscillator
        const osc1 = ctx.createOscillator();
        const osc2 = ctx.createOscillator();
        osc1.type = "triangle";
        osc2.type = "sine";
        osc1.frequency.setValueAtTime(freq, t0);
        osc2.frequency.setValueAtTime(freq * 2, t0);
        const g2 = ctx.createGain();
        g2.gain.value = 0.22;
        const filt = ctx.createBiquadFilter();
        filt.type = "lowpass";
        filt.frequency.setValueAtTime(Math.min(5000, freq * 6), t0);
        osc1.connect(filt);
        osc2.connect(g2);
        g2.connect(filt);
        filt.connect(env);
        env.gain.setValueAtTime(0.0001, t0);
        env.gain.linearRampToValueAtTime(0.6 * vel, t0 + 0.01);
        env.gain.exponentialRampToValueAtTime(0.18 * vel, t0 + Math.min(0.45, dur));
        env.gain.exponentialRampToValueAtTime(0.0001, t1 + 0.12);
        osc1.start(t0);
        osc2.start(t0);
        osc1.stop(t1 + 0.14);
        osc2.stop(t1 + 0.14);
        this.nodes.push(osc1, osc2, g2, filt);
      }
    }

    this.playing = true;
    const tick = () => {
      if (!this.playing) return;
      const elapsed = (ctx.currentTime - now) * rate + minStart;
      onTime?.(Math.max(0, elapsed));
      if (ctx.currentTime < now + maxEnd + 0.18) {
        this.rafId = requestAnimationFrame(tick);
      } else {
        this.playing = false;
        onTime?.(-1);
        onEnd?.();
      }
    };
    this.rafId = requestAnimationFrame(tick);
    this.stopTimer = setTimeout(() => {
      if (this.playing) {
        this.stop();
        onTime?.(-1);
        onEnd?.();
      }
    }, Math.ceil((maxEnd + 0.35) * 1000));
  }
}

// ---------------------------------------------------------------------------
// 3. Music Theory Post-Processing (Key, Tempo, Quantize, Chords, Guitar TAB)
// ---------------------------------------------------------------------------

// Krumhansl-Schmuckler tonal hierarchy profiles
const KS_MAJOR = [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88];
const KS_MINOR = [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17];

function pearson(a, b) {
  let ma = 0, mb = 0;
  for (let i = 0; i < 12; i++) { ma += a[i]; mb += b[i]; }
  ma /= 12; mb /= 12;
  let num = 0, da = 0, db = 0;
  for (let i = 0; i < 12; i++) {
    const xa = a[i] - ma, xb = b[i] - mb;
    num += xa * xb; da += xa * xa; db += xb * xb;
  }
  return da > 0 && db > 0 ? num / Math.sqrt(da * db) : 0;
}

/** Estimate musical key & mode from real extracted notes using Krumhansl-Schmuckler correlation. */
export function estimateKey(notes) {
  if (!notes || !notes.length) {
    return { root: 0, mode: "major", label: "Undetermined", score: 0, scaleSet: new Set([0, 2, 4, 5, 7, 9, 11]), top3: [] };
  }
  const pcWeights = new Float64Array(12);
  for (const n of notes) {
    pcWeights[((n.midi % 12) + 12) % 12] += Math.max(0.05, n.durSec) * (n.conf || 0.7);
  }
  const candidates = [];
  for (let root = 0; root < 12; root++) {
    const rot = new Float64Array(12);
    for (let i = 0; i < 12; i++) rot[i] = pcWeights[(root + i) % 12];
    const maj = pearson(rot, KS_MAJOR);
    const min = pearson(rot, KS_MINOR);
    const majName = [1, 3, 5, 8, 10].includes(root) ? FLAT_PC[root] : NOTE_PC[root];
    const minName = [3, 8, 10].includes(root) ? FLAT_PC[root] : NOTE_PC[root];
    candidates.push({ root, mode: "major", label: `${majName} major`, score: maj });
    candidates.push({ root, mode: "minor", label: `${minName} minor`, score: min });
  }
  candidates.sort((a, b) => b.score - a.score);
  const best = candidates[0];
  const intervals = best.mode === "major" ? [0, 2, 4, 5, 7, 9, 11] : [0, 2, 3, 5, 7, 8, 10];
  const scaleSet = new Set(intervals.map((iv) => (best.root + iv) % 12));
  return { ...best, scaleSet, top3: candidates.slice(0, 3) };
}

/** Estimate tempo (BPM in 60–180) from inter-onset intervals of clustered note starts. */
export function estimateTempo(notes, fallbackBpm = 120) {
  if (!notes || notes.length < 3) return { bpm: fallbackBpm, confidence: "low" };
  // Cluster simultaneous chord onsets within 55 ms into single rhythmic attack times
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
  let bestBpm = fallbackBpm, bestVotes = 0, totalVotes = 0;
  for (const [b, v] of hist.entries()) {
    totalVotes += v;
    const smooth = v + (hist.get(b - 2) || 0) * 0.5 + (hist.get(b + 2) || 0) * 0.5;
    if (smooth > bestVotes) { bestVotes = smooth; bestBpm = b; }
  }
  return {
    bpm: Math.max(60, Math.min(180, Math.round(bestBpm))),
    confidence: bestVotes / Math.max(1, totalVotes) > 0.45 ? "medium" : "low",
  };
}

/** Snap notes to a musical beat grid ("off" | "1/4" | "1/8" | "1/16"). */
export function quantizeNotes(notes, { bpm = 120, grid = "1/8" } = {}) {
  if (!notes || !notes.length || grid === "off") {
    return (notes || []).map((n) => ({ ...n, endSec: +(n.startSec + n.durSec).toFixed(3) }));
  }
  const subdiv = grid === "1/4" ? 1 : grid === "1/16" ? 4 : 2;
  const stepSec = (60 / Math.max(40, Math.min(240, bpm))) / subdiv;
  return notes.map((n) => {
    const qStart = Math.max(0, Math.round(n.startSec / stepSec) * stepSec);
    const qDur = Math.max(stepSec, Math.round(n.durSec / stepSec) * stepSec);
    return {
      ...n,
      rawStartSec: n.startSec,
      rawDurSec: n.durSec,
      startSec: +qStart.toFixed(3),
      durSec: +qDur.toFixed(3),
      endSec: +(qStart + qDur).toFixed(3),
    };
  });
}

// ---------------------------------------------------------------------------
// 4. Real Standard MIDI File (SMF Type 0 .mid) Binary Encoder
// ---------------------------------------------------------------------------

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
 * Encode note events into a valid Standard MIDI File (SMF Type 0, 480 TPQ).
 * Returns { bytes: Uint8Array, blob: Blob, eventCount: number, hexHeader: string }.
 */
export function encodeMidiFile(notes, { bpm = 120, trackName = "Basic Pitch Transcription" } = {}) {
  const tpq = 480;
  const safeBpm = Math.max(40, Math.min(240, Number(bpm) || 120));
  const usPerQuarter = Math.round(60_000_000 / safeBpm);
  const ticksPerSec = (tpq * safeBpm) / 60;

  // Build track events
  const track = [];
  // Meta: Track Name (0xFF 0x03)
  writeVLQ(track, 0);
  track.push(0xff, 0x03, trackName.length);
  pushAscii(track, trackName);
  // Meta: Set Tempo (0xFF 0x51 0x03 tt tt tt)
  writeVLQ(track, 0);
  track.push(0xff, 0x51, 0x03, (usPerQuarter >> 16) & 0xff, (usPerQuarter >> 8) & 0xff, usPerQuarter & 0xff);
  // Program Change: Acoustic Grand Piano (channel 0, program 0)
  writeVLQ(track, 0);
  track.push(0xc0, 0x00);

  const events = [];
  for (const n of notes || []) {
    const pitch = Math.max(21, Math.min(108, Math.round(n.midi)));
    const vel = Math.max(42, Math.min(127, Math.round((n.conf || 0.75) * 120)));
    const onTick = Math.max(0, Math.round(n.startSec * ticksPerSec));
    const offTick = Math.max(onTick + Math.round(tpq / 8), Math.round((n.startSec + n.durSec) * ticksPerSec));
    events.push({ tick: onTick, order: 1, status: 0x90, pitch, vel });
    events.push({ tick: offTick, order: 0, status: 0x80, pitch, vel: 0 });
  }
  // Sort by tick, Note-Off before Note-On at same tick so re-struck pitches stay clean
  events.sort((a, b) => a.tick - b.tick || a.order - b.order || a.pitch - b.pitch);

  let prevTick = 0;
  for (const ev of events) {
    const delta = Math.max(0, ev.tick - prevTick);
    writeVLQ(track, delta);
    track.push(ev.status, ev.pitch, ev.vel);
    prevTick = ev.tick;
  }

  // Meta: End of Track
  writeVLQ(track, 0);
  track.push(0xff, 0x2f, 0x00);

  const out = [];
  // Header chunk: MThd
  pushAscii(out, "MThd");
  pushU32(out, 6);
  pushU16(out, 0); // Format 0 (single multi-channel track)
  pushU16(out, 1); // 1 track
  pushU16(out, tpq);
  // Track chunk: MTrk
  pushAscii(out, "MTrk");
  pushU32(out, track.length);
  for (let i = 0; i < track.length; i++) out.push(track[i]);

  const bytes = new Uint8Array(out);
  const hexHeader = Array.from(bytes.slice(0, Math.min(32, bytes.length)))
    .map((b) => b.toString(16).padStart(2, "0"))
    .join(" ");
  return {
    bytes,
    blob: new Blob([bytes], { type: "audio/midi" }),
    eventCount: events.length,
    hexHeader,
  };
}

// ---------------------------------------------------------------------------
// 5. Chord Progression Detector & 6-String Guitar TAB Mapper
// ---------------------------------------------------------------------------

const CHORD_TEMPLATES = [
  { suffix: "", intervals: [0, 4, 7], quality: "major", bonus: 0.04 },
  { suffix: "m", intervals: [0, 3, 7], quality: "minor", bonus: 0.03 },
  { suffix: "7", intervals: [0, 4, 7, 10], quality: "dominant 7th", bonus: 0.02 },
  { suffix: "maj7", intervals: [0, 4, 7, 11], quality: "major 7th", bonus: 0.02 },
  { suffix: "m7", intervals: [0, 3, 7, 10], quality: "minor 7th", bonus: 0.02 },
  { suffix: "dim", intervals: [0, 3, 6], quality: "diminished", bonus: 0 },
  { suffix: "sus4", intervals: [0, 5, 7], quality: "sus4", bonus: 0 },
];

/** Detect chord progression across fixed musical windows (e.g., per measure or half-measure). */
export function detectChords(notes, { windowSec = 0.75 } = {}) {
  if (!notes || !notes.length) return [];
  const maxT = Math.max(...notes.map((n) => n.startSec + n.durSec));
  const step = Math.max(0.35, windowSec);
  const slices = [];

  for (let t = 0; t < maxT - 0.08; t += step) {
    const tEnd = Math.min(maxT, t + step);
    const pc = new Float64Array(12);
    const active = [];
    let lowestMidi = 999;

    for (const n of notes) {
      const ov = Math.min(tEnd, n.startSec + n.durSec) - Math.max(t, n.startSec);
      if (ov > 0.03) {
        const p = ((n.midi % 12) + 12) % 12;
        pc[p] += ov * (n.conf || 0.7);
        active.push(n);
        if (n.midi < lowestMidi) lowestMidi = n.midi;
      }
    }
    const sum = pc.reduce((a, b) => a + b, 0);
    if (sum <= 0 || !active.length) continue;

    const distinctPcs = Array.from(pc).filter((v) => v > sum * 0.08).length;
    if (distinctPcs < 2) {
      const topPc = Array.from(pc).indexOf(Math.max(...pc));
      slices.push({
        startSec: +t.toFixed(2),
        endSec: +tEnd.toFixed(2),
        chord: NOTE_PC[topPc],
        quality: "single pitch",
        confidence: 0.55,
        pitchClasses: [NOTE_PC[topPc]],
      });
      continue;
    }

    let best = null;
    const bassPc = lowestMidi < 999 ? ((lowestMidi % 12) + 12) % 12 : -1;
    for (let root = 0; root < 12; root++) {
      for (const tmpl of CHORD_TEMPLATES) {
        const set = new Set(tmpl.intervals.map((iv) => (root + iv) % 12));
        let inSum = 0, outSum = 0, hits = 0;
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
            chord: NOTE_PC[root] + tmpl.suffix,
            quality: tmpl.quality,
            confidence: +Math.max(0, Math.min(0.99, (inSum / sum) * (0.55 + 0.45 * coverage))).toFixed(2),
            pitchClasses: [...set].map((p) => NOTE_PC[p]),
            score,
          };
        }
      }
    }
    if (best) slices.push(best);
  }
  return slices;
}

// Standard 6-string guitar tuning (index 0 = high e4=64 down to index 5 = low E2=40)
export const GUITAR_STRINGS = [
  { name: "e", midi: 64 },
  { name: "B", midi: 59 },
  { name: "G", midi: 55 },
  { name: "D", midi: 50 },
  { name: "A", midi: 45 },
  { name: "E", midi: 40 },
];

/** Map transcribed notes to playable 6-string guitar TAB (frets 0–20) with hand-position smoothing. */
export function notesToGuitarTab(notes) {
  const mapped = [];
  let prevFret = 3;
  let transposedCount = 0;

  // Group near-simultaneous notes so simultaneous pitches don't collide on one string
  const sorted = [...(notes || [])].sort((a, b) => a.startSec - b.startSec || b.midi - a.midi);
  const usedAtTime = [];

  for (const n of sorted) {
    let m = n.midi;
    let transposedOctaves = 0;
    while (m < 40) { m += 12; transposedOctaves++; }
    while (m > 84) { m -= 12; transposedOctaves--; }
    if (transposedOctaves !== 0) transposedCount++;

    // Find strings currently occupied at this onset
    const busyStrings = new Set(
      usedAtTime.filter((u) => Math.abs(u.startSec - n.startSec) < 0.06).map((u) => u.stringIdx),
    );

    let best = null;
    for (let s = 0; s < GUITAR_STRINGS.length; s++) {
      const fret = m - GUITAR_STRINGS[s].midi;
      if (fret < 0 || fret > 20) continue;
      const busyPenalty = busyStrings.has(s) ? 100 : 0;
      const openBonus = fret === 0 ? -1.5 : 0;
      const posCost = Math.abs(fret - prevFret) + fret * 0.25 + busyPenalty + openBonus;
      if (!best || posCost < best.cost) {
        best = { stringIdx: s, fret, cost: posCost };
      }
    }
    if (best) {
      if (best.fret > 0) prevFret = Math.round(prevFret * 0.5 + best.fret * 0.5);
      const item = { ...n, stringIdx: best.stringIdx, fret: best.fret, transposedOctaves };
      mapped.push(item);
      usedAtTime.push(item);
    }
  }
  return { tabNotes: mapped, transposedCount };
}

/** Build a clean copyable ASCII 6-string guitar TAB string from mapped TAB notes. */
export function formatAsciiTab(tabNotes, totalSec = 3.2) {
  if (!tabNotes || !tabNotes.length) return "No notes transcribed yet.";
  const cols = Math.max(24, Math.min(56, Math.round(totalSec * 14)));
  const grid = GUITAR_STRINGS.map(() => Array(cols).fill("--"));
  const span = Math.max(0.5, totalSec);
  for (const n of tabNotes) {
    const col = Math.min(cols - 1, Math.max(0, Math.floor((n.startSec / span) * (cols - 1))));
    const s = String(n.fret);
    grid[n.stringIdx][col] = s.length === 1 ? `${s}-` : s;
  }
  return GUITAR_STRINGS.map((st, idx) => `${st.name}|-${grid[idx].join("")}|`).join("\n");
}

// ---------------------------------------------------------------------------
// 6. Theme-Aware Canvas Renderers (Piano Roll & Guitar TAB)
// ---------------------------------------------------------------------------

function themeColors() {
  const cs = getComputedStyle(document.documentElement);
  return {
    bg: cs.getPropertyValue("--bg-raised").trim() || "#ffffff",
    bgAlt: cs.getPropertyValue("--bg-secondary").trim() || "#f2efe8",
    ink: cs.getPropertyValue("--color").trim() || "#191816",
    muted: cs.getPropertyValue("--muted").trim() || "#57534e",
    border: cs.getPropertyValue("--border").trim() || "#e2ddd3",
    accent: cs.getPropertyValue("--accent").trim() || "#3f35e8",
    good: cs.getPropertyValue("--good").trim() || "#156c32",
    warn: cs.getPropertyValue("--warn").trim() || "#8a5a00",
  };
}

/**
 * Draw Basic Pitch's raw activation heatmap + crisp picked MIDI note bars + pitch labels + playhead.
 */
export function drawRichPianoRoll(canvas, roll, notes, {
  threshold = 0.3,
  playheadSec = -1,
  bpm = 0,
  grid = "off",
} = {}) {
  const c = themeColors();
  const ctx = canvas.getContext("2d");
  const W = canvas.width, H = canvas.height;
  const padL = 44, padR = 12, padT = 14, padB = 22;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  ctx.fillStyle = c.bg;
  ctx.fillRect(0, 0, W, H);

  if (!roll || !roll.frames) {
    ctx.fillStyle = c.muted;
    ctx.font = "14px system-ui, sans-serif";
    ctx.fillText("Run transcription to visualize Basic Pitch note activations.", padL, H / 2);
    return;
  }

  const { note, onset, frames, keys, midiLow, frameSec } = roll;
  const totalSec = frames * frameSec;

  // Determine focused MIDI pitch window around active notes (with at least 24 semitones)
  let loMidi = 36, hiMidi = 84;
  if (notes && notes.length) {
    const minN = Math.min(...notes.map((n) => n.midi));
    const maxN = Math.max(...notes.map((n) => n.midi));
    loMidi = Math.max(midiLow, Math.min(loMidi, minN - 5));
    hiMidi = Math.min(midiLow + keys - 1, Math.max(hiMidi, maxN + 5));
    if (hiMidi - loMidi < 24) {
      loMidi = Math.max(midiLow, loMidi - 6);
      hiMidi = Math.min(midiLow + keys - 1, loMidi + 28);
    }
  }
  const spanMidi = Math.max(12, hiMidi - loMidi + 1);
  const rowH = plotH / spanMidi;

  // Alternating black-key rows + C octave labels
  for (let m = loMidi; m <= hiMidi; m++) {
    const y = padT + (hiMidi - m) * rowH;
    const pc = m % 12;
    const isBlack = pc === 1 || pc === 3 || pc === 6 || pc === 8 || pc === 10;
    if (isBlack) {
      ctx.fillStyle = c.bgAlt;
      ctx.fillRect(padL, y, plotW, rowH);
    }
    if (pc === 0) {
      ctx.strokeStyle = c.border;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(padL, y + rowH);
      ctx.lineTo(padL + plotW, y + rowH);
      ctx.stroke();
      ctx.fillStyle = c.muted;
      ctx.font = "11px ui-monospace, Menlo, monospace";
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      ctx.fillText(midiToName(m), padL - 6, y + rowH * 0.5);
    }
  }

  // Optional beat grid lines (Practical quantization rung)
  if (bpm > 0 && grid !== "off") {
    const subdiv = grid === "1/4" ? 1 : grid === "1/16" ? 4 : 2;
    const step = (60 / bpm) / subdiv;
    ctx.strokeStyle = c.border;
    ctx.lineWidth = 1;
    for (let t = 0, idx = 0; t <= totalSec; t += step, idx++) {
      const x = padL + (t / totalSec) * plotW;
      ctx.globalAlpha = idx % subdiv === 0 ? 0.65 : 0.25;
      ctx.beginPath();
      ctx.moveTo(x, padT);
      ctx.lineTo(x, padT + plotH);
      ctx.stroke();
    }
    ctx.globalAlpha = 1;
  }

  // Raw model activation heatmap
  const cellW = plotW / frames;
  for (let f = 0; f < frames; f++) {
    const x = padL + f * cellW;
    for (let m = loMidi; m <= hiMidi; m++) {
      const k = m - midiLow;
      const v = note[f * keys + k];
      if (v < threshold) continue;
      const o = onset[f * keys + k];
      const y = padT + (hiMidi - m) * rowH;
      ctx.fillStyle = o > 0.45 ? c.warn : c.accent;
      ctx.globalAlpha = 0.14 + Math.min(0.45, v * 0.45);
      ctx.fillRect(x, y, Math.max(1.2, cellW + 0.4), Math.max(1.5, rowH));
    }
  }
  ctx.globalAlpha = 1;

  // Picked discrete note rectangles
  for (const n of notes || []) {
    if (n.midi < loMidi || n.midi > hiMidi) continue;
    const x = padL + (n.startSec / totalSec) * plotW;
    const w = Math.max(4, (n.durSec / totalSec) * plotW);
    const y = padT + (hiMidi - n.midi) * rowH + 1;
    const h = Math.max(3, rowH - 2);
    const active = playheadSec >= n.startSec && playheadSec <= n.startSec + n.durSec;
    ctx.fillStyle = active ? c.good : c.accent;
    ctx.fillRect(x, y, w, h);
    ctx.strokeStyle = c.bg;
    ctx.lineWidth = 1;
    ctx.strokeRect(x, y, w, h);
  }

  // Time axis ticks
  ctx.fillStyle = c.muted;
  ctx.font = "11px ui-monospace, Menlo, monospace";
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  const tickStep = totalSec > 4 ? 1 : 0.5;
  for (let t = 0; t <= totalSec + 0.01; t += tickStep) {
    const x = padL + (Math.min(t, totalSec) / totalSec) * plotW;
    ctx.fillText(`${t.toFixed(1)}s`, x, padT + plotH + 5);
  }

  // Playhead cursor
  if (playheadSec >= 0 && playheadSec <= totalSec) {
    const px = padL + (playheadSec / totalSec) * plotW;
    ctx.strokeStyle = c.good;
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    ctx.moveTo(px, padT);
    ctx.lineTo(px, padT + plotH);
    ctx.stroke();
  }
}

/**
 * Draw an interactive 6-string Guitar TAB staff onto a canvas with fret markers and playhead.
 */
export function drawGuitarTab(canvas, tabNotes, totalSec, { playheadSec = -1 } = {}) {
  const c = themeColors();
  const ctx = canvas.getContext("2d");
  const W = canvas.width, H = canvas.height;
  const padL = 42, padR = 16, padT = 22, padB = 24;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;
  const gap = plotH / (GUITAR_STRINGS.length - 1);

  ctx.fillStyle = c.bg;
  ctx.fillRect(0, 0, W, H);

  // Draw 6 horizontal strings + labels
  for (let s = 0; s < GUITAR_STRINGS.length; s++) {
    const y = padT + s * gap;
    ctx.strokeStyle = c.border;
    ctx.lineWidth = 1 + s * 0.22; // thicker bass strings at bottom
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(padL + plotW, y);
    ctx.stroke();

    ctx.fillStyle = c.muted;
    ctx.font = "bold 12px ui-monospace, Menlo, monospace";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    ctx.fillText(GUITAR_STRINGS[s].name, padL - 10, y);
  }

  const span = Math.max(0.5, totalSec || 2.5);

  // Beat divider bars
  ctx.strokeStyle = c.border;
  ctx.lineWidth = 1;
  ctx.globalAlpha = 0.5;
  const bars = Math.max(2, Math.round(span / 0.75));
  for (let b = 0; b <= bars; b++) {
    const x = padL + (b / bars) * plotW;
    ctx.beginPath();
    ctx.moveTo(x, padT);
    ctx.lineTo(x, padT + plotH);
    ctx.stroke();
  }
  ctx.globalAlpha = 1;

  // Fret markers
  for (const n of tabNotes || []) {
    const x = padL + (n.startSec / span) * plotW;
    const y = padT + n.stringIdx * gap;
    const active = playheadSec >= n.startSec && playheadSec <= n.startSec + n.durSec;
    const r = active ? 13 : 11;
    ctx.fillStyle = active ? c.good : c.accent;
    ctx.beginPath();
    ctx.arc(x, y, r, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle = c.bg;
    ctx.font = "bold 11px ui-monospace, Menlo, monospace";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(String(n.fret), x, y + 0.5);
  }

  // Playhead
  if (playheadSec >= 0 && playheadSec <= span) {
    const px = padL + (playheadSec / span) * plotW;
    ctx.strokeStyle = c.good;
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    ctx.moveTo(px, padT - 8);
    ctx.lineTo(px, padT + plotH + 8);
    ctx.stroke();
  }
}

// ---------------------------------------------------------------------------
// 7. Shared Accessible Design-System CSS (zero raw hex, >= 44px touch targets)
// ---------------------------------------------------------------------------

export const STUDIO_CSS = `
  .ladder-nav {
    display: flex;
    flex-wrap: wrap;
    gap: 0.35rem;
    padding: 0.35rem;
    background: var(--bg-secondary);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    margin: 0 0 1.25rem;
  }
  .ladder-nav a {
    display: inline-flex;
    align-items: center;
    min-block-size: 44px;
    padding: 0.45rem 0.85rem;
    border-radius: calc(var(--radius) - 4px);
    font-size: 0.88rem;
    font-weight: 500;
    color: var(--muted);
    text-decoration: none;
  }
  .ladder-nav a:hover {
    color: var(--color);
    background: color-mix(in srgb, var(--bg-raised) 70%, transparent);
  }
  .ladder-nav a[aria-current="page"] {
    color: var(--color);
    background: var(--bg-raised);
    box-shadow: var(--shadow-sm);
    font-weight: 600;
  }
  .bp-toolbar {
    display: flex;
    flex-wrap: wrap;
    gap: 0.55rem;
    align-items: center;
    margin: 0.75rem 0;
  }
  .bp-chip {
    min-block-size: 44px;
    padding: 0.5rem 0.9rem;
    background: var(--bg-raised);
    color: var(--color);
    border: 1px solid var(--border);
    border-radius: var(--radius-sm);
    font-size: 0.88rem;
    font-weight: 500;
    cursor: pointer;
    box-shadow: var(--shadow-sm);
  }
  .bp-chip:hover:not(:disabled) {
    border-color: var(--accent);
    background: color-mix(in srgb, var(--accent) 8%, var(--bg-raised));
    color: var(--color);
  }
  .bp-chip[aria-pressed="true"] {
    background: var(--accent);
    color: var(--accent-ink);
    border-color: var(--accent);
  }
  .bp-drop {
    border: 2px dashed var(--border-strong);
    border-radius: var(--radius);
    background: var(--bg-raised);
    color: var(--color);
    padding: 1rem;
    text-align: center;
    cursor: pointer;
    min-block-size: 48px;
    display: flex;
    align-items: center;
    justify-content: center;
    margin: 0.75rem 0;
    transition: border-color 0.15s ease, background-color 0.15s ease;
  }
  .bp-drop.drag,
  .bp-drop:hover {
    border-color: var(--accent);
    background: color-mix(in srgb, var(--accent) 7%, var(--bg-raised));
  }
  .bp-sliders {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(min(100%, 210px), 1fr));
    gap: 0.85rem;
    margin: 0.85rem 0;
  }
  .bp-field {
    display: flex;
    flex-direction: column;
    gap: 0.3rem;
    background: var(--bg-raised);
    border: 1px solid var(--border);
    border-radius: var(--radius-sm);
    padding: 0.65rem 0.8rem;
    min-inline-size: 0;
  }
  .bp-field label {
    display: flex;
    justify-content: space-between;
    gap: 0.5rem;
    font-size: 0.84rem;
    font-weight: 600;
    color: var(--color);
  }
  .bp-field output,
  .bp-field .mono {
    font-family: var(--font-mono);
    font-size: 0.82rem;
    color: var(--accent);
  }
  .bp-field input[type="range"] {
    width: 100%;
    min-block-size: 44px;
    cursor: pointer;
  }
  .bp-field select,
  .bp-field input[type="number"] {
    min-block-size: 44px;
    width: 100%;
  }
  .bp-canvas-wrap {
    margin: 0.8rem 0;
    border: 1px solid var(--border);
    border-radius: var(--radius);
    background: var(--bg-raised);
    overflow: hidden;
  }
  .bp-canvas {
    display: block;
    width: 100%;
    height: auto;
    max-inline-size: 100%;
  }
  .bp-metrics {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(min(100%, 150px), 1fr));
    gap: 0.65rem;
    margin: 0.8rem 0;
  }
  .bp-metric {
    background: var(--bg-raised);
    border: 1px solid var(--border);
    border-radius: var(--radius-sm);
    padding: 0.7rem 0.85rem;
  }
  .bp-metric .k {
    display: block;
    font-family: var(--font-mono);
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--muted);
  }
  .bp-metric .v {
    display: block;
    font-family: var(--font-display);
    font-size: 1.25rem;
    color: var(--color);
    margin-top: 0.15rem;
  }
  .bp-table-wrap {
    max-block-size: 19rem;
    overflow: auto;
    border: 1px solid var(--border);
    border-radius: var(--radius-sm);
    background: var(--bg-raised);
  }
  .bp-table-wrap table {
    width: 100%;
  }
  .bp-chord-strip {
    display: flex;
    flex-wrap: wrap;
    gap: 0.55rem;
    margin: 0.75rem 0;
  }
  .bp-chord-card {
    background: var(--bg-raised);
    border: 1px solid var(--border);
    border-radius: var(--radius-sm);
    padding: 0.55rem 0.85rem;
    min-inline-size: 92px;
    transition: border-color 0.15s ease, background-color 0.15s ease;
  }
  .bp-chord-card.active {
    border-color: var(--good);
    background: color-mix(in srgb, var(--good) 12%, var(--bg-raised));
  }
  .bp-chord-name {
    font-family: var(--font-display);
    font-size: 1.25rem;
    color: var(--color);
    display: block;
  }
  .bp-chord-meta {
    font-family: var(--font-mono);
    font-size: 0.74rem;
    color: var(--muted);
    display: block;
  }
  .bp-audio-bar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.65rem;
    margin: 0.7rem 0;
  }
  .bp-audio-bar audio {
    max-inline-size: 100%;
    min-block-size: 44px;
    flex: 1 1 240px;
  }
  .bp-split {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(min(100%, 280px), 1fr));
    gap: 1rem;
    margin: 0.8rem 0;
  }
  .bp-bar-list {
    display: flex;
    flex-direction: column;
    gap: 0.45rem;
  }
  .bp-bar-row {
    display: grid;
    grid-template-columns: minmax(5.5rem, 7.5rem) 1fr 3.4rem;
    gap: 0.5rem;
    align-items: center;
    font-size: 0.86rem;
  }
  .bp-bar-track {
    block-size: 10px;
    border-radius: 999px;
    background: color-mix(in srgb, var(--color) 12%, transparent);
    overflow: hidden;
  }
  .bp-bar-fill {
    display: block;
    block-size: 100%;
    border-radius: 999px;
    background: var(--accent);
  }
  .bp-bar-row.top .bp-bar-fill {
    background: var(--good);
  }
  .bp-bar-pct {
    font-family: var(--font-mono);
    font-size: 0.78rem;
    text-align: end;
    color: var(--muted);
  }
  .bp-bar-row.top .bp-bar-pct,
  .bp-bar-row.top .bp-bar-name {
    color: var(--color);
    font-weight: 700;
  }
  .bp-summary-banner {
    background: var(--bg-raised);
    border: 1px solid color-mix(in srgb, var(--accent) 45%, var(--border));
    border-inline-start: 4px solid var(--accent);
    border-radius: var(--radius-sm);
    padding: 0.85rem 1rem;
    margin: 0.75rem 0;
  }
  button,
  .button {
    min-block-size: 44px;
  }
  @media (prefers-reduced-motion: reduce) {
    .bp-chord-card {
      transition: none;
    }
  }
`;
