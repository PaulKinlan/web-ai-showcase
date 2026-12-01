// Pure DSP, procedural groove synthesis, Beat This! log-mel & chunking math,
// MPC bar/beat loop slicing, Basic Pitch MIDI quantization, and WAV/MID/JSON encoders
// for Signature Showcase #39: Beat Grid & Loop Slicer (/showcases/beat-grid/).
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
export const BEAT_THIS_SIZE_MB = 190.91;
export const BASIC_PITCH_SIZE_MB = 0.3;
export const FULL_PACK_SIZE_MB = 191.21;
export const MAX_UPLOAD_BYTES = 45 * 1024 * 1024;
export const MAX_DURATION_SEC = 90;
export const MAX_MIC_SEC = 12;

export const GROOVE_PRESETS = Object.freeze([
  Object.freeze({
    id: "house-120",
    label: "120 BPM House",
    subtitle: "4/4 · 4 bars · Synth + 4-on-floor",
    bpm: 120,
    meter: 4,
    bars: 4,
    key: "C maj7",
    description: "Four-on-the-floor kick, crisp offbeat hi-hats, deep octave bass, and warm electric-piano chords at 120 BPM.",
  }),
  Object.freeze({
    id: "boombap-92",
    label: "92 BPM Boom-Bap",
    subtitle: "4/4 · 4 bars · Dusty hip-hop",
    bpm: 92,
    meter: 4,
    bars: 4,
    key: "D min7",
    description: "Syncopated boom-bap kick, punchy 2 & 4 snare, eighth-note hats, and minor-seventh Rhodes stabs at 92 BPM.",
  }),
  Object.freeze({
    id: "breakbeat-138",
    label: "138 BPM Breakbeat",
    subtitle: "4/4 · 4 bars · Amen break + bass",
    bpm: 138,
    meter: 4,
    bars: 4,
    key: "A minor",
    description: "Fast syncopated breakbeat drum pattern with ghost snares, resonant sub bass, and staccato synth chords at 138 BPM.",
  }),
  Object.freeze({
    id: "waltz-110",
    label: "110 BPM Waltz",
    subtitle: "3/4 · 6 bars · Triple meter",
    bpm: 110,
    meter: 3,
    bars: 6,
    key: "C major",
    description: "Triple-meter 3/4 acoustic waltz: resonant bass & kick on Beat 1 followed by crisp piano chords on Beats 2 and 3.",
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

// ── Deterministic Procedural Groove Synthesizer (Zero Committed Audio Files) ─

export function synthesizeGroovePreset(presetId) {
  const preset = getPresetById(presetId);
  const { id, bpm, meter, bars } = preset;
  const sr = SAMPLE_RATE;
  const beatSec = 60 / bpm;
  const totalSec = bars * meter * beatSec;
  const n = Math.floor(totalSec * sr);
  const pcm = new Float32Array(n);

  let seed = id === "house-120" ? 1337 : id === "boombap-92" ? 4242 : id === "breakbeat-138" ? 7331 : 9001;
  const rand = () => {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    return (seed / 0xffffffff) * 2 - 1;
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
      pcm[s0 + i] += amp * (Math.exp(-t * decay) * Math.sin(ph) + 0.2 * Math.exp(-t * 95) * rand());
    }
  };

  const addSnare = (t0, amp, tone = 195, decay = 18) => {
    const s0 = Math.floor(t0 * sr);
    const dur = Math.floor(0.18 * sr);
    for (let i = 0; i < dur && s0 + i < n; i++) {
      if (s0 + i < 0) continue;
      const t = i / sr;
      pcm[s0 + i] +=
        amp * (0.48 * Math.sin(2 * Math.PI * tone * t) * Math.exp(-t * 26) + 0.65 * rand() * Math.exp(-t * decay));
    }
  };

  const addHat = (t0, amp, decay = 48) => {
    const s0 = Math.floor(t0 * sr);
    const dur = Math.floor(0.09 * sr);
    let prev = 0;
    for (let i = 0; i < dur && s0 + i < n; i++) {
      if (s0 + i < 0) continue;
      const t = i / sr;
      const r = rand();
      const hp = r - prev;
      prev = r;
      pcm[s0 + i] += amp * hp * Math.exp(-t * decay);
    }
  };

  const addCrash = (t0, amp) => {
    const s0 = Math.floor(t0 * sr);
    const dur = Math.floor(0.68 * sr);
    let prev = 0;
    for (let i = 0; i < dur && s0 + i < n; i++) {
      if (s0 + i < 0) continue;
      const t = i / sr;
      const r = rand();
      const hp = r - prev;
      prev = r;
      pcm[s0 + i] += amp * hp * Math.exp(-t * 4.2);
    }
  };

  const addTone = (t0, freqs, durSec, amp, decay = 3.2, attack = 0.008) => {
    const s0 = Math.floor(t0 * sr);
    const dur = Math.floor(durSec * sr);
    for (let i = 0; i < dur && s0 + i < n; i++) {
      if (s0 + i < 0) continue;
      const t = i / sr;
      const env = Math.min(1, t / attack) * Math.exp(-t * decay);
      let s = 0;
      for (const f of freqs) {
        s += Math.sin(2 * Math.PI * f * t) + 0.28 * Math.sin(4 * Math.PI * f * t) + 0.09 * Math.sin(6 * Math.PI * f * t);
      }
      pcm[s0 + i] += (amp / freqs.length) * env * s;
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
      addCrash(tBar, 0.24);
      addTone(tBar, chords[bar % 4], 3.7 * beatSec, 0.36, 1.8);
      for (let b = 0; b < 4; b++) {
        const bt = tBar + b * beatSec;
        addKick(bt, b === 0 ? 0.9 : 0.7);
        if (b === 1 || b === 3) addSnare(bt, 0.48, 210, 20);
        addTone(bt + 0.5 * beatSec, [bass[bar % 4], bass[bar % 4] * 2], 0.42 * beatSec, 0.34, 5.0);
        addHat(bt, 0.14);
        addHat(bt + 0.5 * beatSec, 0.25, 22);
      }
    }
  } else if (id === "boombap-92") {
    const chords = [
      [293.66, 349.23, 440.0, 523.25],
      [246.94, 293.66, 349.23, 440.0],
      [261.63, 329.63, 392.0, 493.88],
      [220.0, 261.63, 329.63, 392.0],
    ];
    const bass = [73.42, 61.74, 65.41, 55.0];
    for (let bar = 0; bar < bars; bar++) {
      const tBar = bar * 4 * beatSec;
      addCrash(tBar, 0.18);
      addTone(tBar, chords[bar % 4], 1.8 * beatSec, 0.4, 2.4);
      addTone(tBar + 2 * beatSec, chords[bar % 4], 1.6 * beatSec, 0.3, 2.7);
      addKick(tBar + 0 * beatSec, 0.92, 130, 44, 11);
      addTone(tBar + 0 * beatSec, [bass[bar % 4], bass[bar % 4] * 2], 0.9 * beatSec, 0.4, 3.2);
      addSnare(tBar + 1 * beatSec, 0.65, 185, 16);
      addKick(tBar + 2 * beatSec, 0.75, 125, 44, 12);
      addKick(tBar + 2.5 * beatSec, 0.58, 125, 44, 14);
      addTone(tBar + 2 * beatSec, [bass[bar % 4] * 1.122, bass[bar % 4] * 2.244], 0.9 * beatSec, 0.34, 3.5);
      addSnare(tBar + 3 * beatSec, 0.68, 185, 15);
      for (let e = 0; e < 8; e++) {
        addHat(tBar + e * 0.5 * beatSec, e % 2 === 0 ? 0.22 : 0.14, 42);
      }
    }
  } else if (id === "breakbeat-138") {
    const chords = [
      [220.0, 261.63, 329.63, 440.0],
      [196.0, 246.94, 293.66, 392.0],
      [174.61, 220.0, 261.63, 349.23],
      [164.81, 207.65, 246.94, 329.63],
    ];
    const bass = [55.0, 49.0, 43.65, 41.2];
    for (let bar = 0; bar < bars; bar++) {
      const tBar = bar * 4 * beatSec;
      addCrash(tBar, 0.26);
      addTone(tBar, chords[bar % 4], 2.0 * beatSec, 0.34, 3.0);
      addTone(tBar + 2.5 * beatSec, chords[bar % 4], 1.2 * beatSec, 0.3, 3.5);
      addKick(tBar + 0 * beatSec, 0.92, 165, 50, 14);
      addTone(tBar + 0 * beatSec, [bass[bar % 4], bass[bar % 4] * 2], 0.8 * beatSec, 0.38, 3.8);
      addKick(tBar + 0.5 * beatSec, 0.68, 155, 50, 15);
      addSnare(tBar + 1 * beatSec, 0.72, 225, 19);
      addSnare(tBar + 1.75 * beatSec, 0.3, 235, 26);
      addKick(tBar + 2.5 * beatSec, 0.78, 160, 50, 14);
      addTone(tBar + 2.5 * beatSec, [bass[bar % 4] * 1.5, bass[bar % 4] * 3], 0.7 * beatSec, 0.34, 4.0);
      addSnare(tBar + 3 * beatSec, 0.76, 220, 18);
      for (let e = 0; e < 8; e++) {
        addHat(tBar + e * 0.5 * beatSec, e % 2 === 0 ? 0.22 : 0.16, 46);
      }
    }
  } else {
    // 110 BPM 3/4 Acoustic Waltz — unmistakable OOM (beat 1) - PAH (beat 2) - PAH (beat 3)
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
      // Beat 1 (OOM): deep bass + resonant kick + sustained melody
      addKick(tBar, 0.82, 120, 46, 12);
      addTone(tBar, [bass[bar % bass.length], bass[bar % bass.length] * 2], 0.95 * beatSec, 0.48, 2.4, 0.012);
      addTone(tBar, [melody[bar % melody.length]], 1.8 * beatSec, 0.26, 1.8, 0.014);
      // Beat 2 (PAH): crisp piano triad + gentle brush hat
      addTone(tBar + 1 * beatSec, ch, 0.65 * beatSec, 0.36, 4.2, 0.012);
      addHat(tBar + 1 * beatSec, 0.18, 26);
      // Beat 3 (PAH): crisp piano triad + gentle brush hat
      addTone(tBar + 2 * beatSec, ch, 0.6 * beatSec, 0.32, 4.5, 0.012);
      addHat(tBar + 2 * beatSec, 0.15, 28);
    }
  }

  let peak = 0;
  for (let i = 0; i < n; i++) {
    const a = Math.abs(pcm[i]);
    if (a > peak) peak = a;
  }
  if (peak > 0.92) {
    const gain = 0.92 / peak;
    for (let i = 0; i < n; i++) pcm[i] *= gain;
  }

  return {
    pcm,
    sampleRate: sr,
    durationSec: n / sr,
    preset,
  };
}

// ── Exact Beat This! STFT & Log-Mel Spectrogram (torchaudio LogMelSpect) ─────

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
    throw new Error(`Expected mel-filterbank Float32Array of length ${N_BINS * N_MELS}, got ${melFilterbank?.length ?? 0}`);
  }
  const padded = reflectPad(pcm, STFT_PAD);
  const nFrames = Math.max(1, 1 + Math.floor((padded.length - N_FFT) / HOP_LENGTH));
  const spect = new Float32Array(nFrames * N_MELS);
  const re = new Float32Array(N_FFT);
  const im = new Float32Array(N_FFT);
  const mag = new Float32Array(N_BINS);
  const invSqrtN = 1 / Math.sqrt(N_FFT);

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

// ── Beat This! 1500-Frame Chunking & Aggregation (keep_first) ────────────────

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

// ── Minimal Peak Picking, Sub-Frame Refinement, BPM & Meter Estimation ───────

export function deduplicatePeaks(peaks, width = 1) {
  if (!peaks || peaks.length === 0) return [];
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

  const pickWithSubFrame = (logits) => {
    const raw = [];
    for (let i = 0; i < nFrames; i++) {
      const v = logits[i];
      if (!Number.isFinite(v) || !(v > peakThreshold)) continue;
      let isMax = true;
      const lo = Math.max(0, i - peakRadius);
      const hi = Math.min(nFrames - 1, i + peakRadius);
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
    return { times, strengths };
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

  // Estimate BPM from trimmed mean of inter-beat intervals (resistant to edge outliers & 20ms quantization)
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

  // Estimate beats-per-bar (meter) from median beats between consecutive downbeats
  let beatsPerBar = 4;
  if (downbeats.length >= 2 && beats.length >= 3) {
    const counts = [];
    for (let i = 1; i < downbeats.length; i++) {
      const a = downbeats[i - 1];
      const b = downbeats[i];
      const cnt = beats.filter((t) => t >= a - 0.02 && t < b - 0.02).length;
      if (cnt >= 2 && cnt <= 7) counts.push(cnt);
    }
    if (counts.length > 0) {
      counts.sort((a, b) => a - b);
      beatsPerBar = counts[Math.floor(counts.length / 2)];
    }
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
    meterLabel: `${beatsPerBar}/4`,
    bar1PhaseSec: downbeats.length > 0 ? downbeats[0] : beats.length > 0 ? beats[0] : 0,
    ibiJitterMs,
  };
}

// ── MPC 4×4 Loop Pad Slicer & Beat-Quantized Basic Pitch MIDI ────────────────

export function buildLoopSlices(beats, downbeats, durationSec, mode = "beat", beatsPerBar = 4) {
  const safeDur = Math.max(0.1, Number.isFinite(durationSec) ? durationSec : 0);
  if (!Array.isArray(beats) || beats.length < 2) return [];

  const medianIbi = (() => {
    const diffs = [];
    for (let i = 1; i < beats.length; i++) diffs.push(beats[i] - beats[i - 1]);
    diffs.sort((a, b) => a - b);
    return diffs[Math.floor(diffs.length / 2)] || 0.5;
  })();

  const anchors = [];
  if (mode === "bar" && Array.isArray(downbeats) && downbeats.length >= 1) {
    for (let i = 0; i < downbeats.length; i++) {
      const startSec = downbeats[i];
      const nextSec = i + 1 < downbeats.length ? downbeats[i + 1] : Math.min(safeDur, startSec + beatsPerBar * medianIbi);
      if (nextSec - startSec >= 0.12) {
        anchors.push({
          padIndex: anchors.length,
          label: `Bar ${i + 1}`,
          code: `B${i + 1}`,
          barNumber: i + 1,
          beatInBar: 1,
          startSec: +startSec.toFixed(4),
          endSec: +Math.min(safeDur, nextSec).toFixed(4),
          isDownbeat: true,
        });
      }
    }
  } else {
    const step = mode === "half-bar" ? Math.max(1, Math.floor(beatsPerBar / 2)) : 1;
    const dbList = Array.isArray(downbeats) && downbeats.length > 0 ? downbeats : [beats[0]];
    for (let i = 0; i < beats.length && anchors.length < 16; i += step) {
      const startSec = beats[i];
      const endSec =
        i + step < beats.length ? beats[i + step] : Math.min(safeDur, startSec + step * medianIbi);
      if (endSec - startSec < 0.08) continue;
      let barIdx = 0;
      for (let d = 0; d < dbList.length; d++) {
        if (dbList[d] <= startSec + 0.02) barIdx = d;
      }
      const barStart = dbList[barIdx] ?? beats[0];
      const beatInBar =
        1 + beats.filter((t) => t >= barStart - 0.02 && t < startSec - 0.02).length;
      const isDownbeat = dbList.some((d) => Math.abs(d - startSec) <= 0.02);
      anchors.push({
        padIndex: anchors.length,
        label: `B${barIdx + 1}.${beatInBar}`,
        code: `${barIdx + 1}.${beatInBar}`,
        barNumber: barIdx + 1,
        beatInBar,
        startSec: +startSec.toFixed(4),
        endSec: +Math.min(safeDur, endSec).toFixed(4),
        isDownbeat,
      });
    }
  }

  return anchors.slice(0, 16);
}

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

export function quantizeNotesToBeatGrid(notes, beats, division = 4) {
  if (!Array.isArray(notes) || notes.length === 0) return [];
  if (!division || division <= 0 || !Array.isArray(beats) || beats.length < 2) {
    return notes.map((n) => ({ ...n, quantizedStartSec: n.startSec, quantizedDurSec: n.durSec, snapErrorMs: 0 }));
  }

  // Build sub-beat grid timestamps from AI-detected beat intervals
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

  const minStepSec = Math.max(0.05, lastIbi / division);
  return notes.map((n) => {
    const qStart = snapToGrid(n.startSec);
    const qEnd = snapToGrid(n.startSec + n.durSec);
    const qDur = Math.max(minStepSec, qEnd - qStart);
    return {
      ...n,
      quantizedStartSec: +qStart.toFixed(4),
      quantizedDurSec: +qDur.toFixed(4),
      snapErrorMs: +((qStart - n.startSec) * 1000).toFixed(1),
    };
  });
}

// ── Waveform Envelope, Display Spectrogram, Resampling & WAV I/O ─────────────

export function computeWaveformEnvelope(pcm, buckets = 320) {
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

export function computeDisplaySpectrogram(pcm, { fftSize = 512, maxCols = 220, bins = 48 } = {}) {
  const data = new Float32Array(maxCols * bins);
  if (!pcm || pcm.length < fftSize) return { data, cols: maxCols, bins };
  const hop = Math.max(1, Math.floor((pcm.length - fftSize) / Math.max(1, maxCols - 1)));
  const re = new Float32Array(fftSize);
  const im = new Float32Array(fftSize);
  const win = new Float32Array(fftSize);
  for (let i = 0; i < fftSize; i++) win[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / fftSize);
  const maxBin = Math.min(fftSize >> 1, 180);
  let peak = 1e-6;
  for (let c = 0; c < maxCols; c++) {
    const start = Math.min(pcm.length - fftSize, c * hop);
    for (let i = 0; i < fftSize; i++) {
      re[i] = pcm[start + i] * win[i];
      im[i] = 0;
    }
    fftRadix2(re, im);
    for (let b = 0; b < bins; b++) {
      const k0 = Math.floor((b / bins) * maxBin);
      const k1 = Math.max(k0 + 1, Math.floor(((b + 1) / bins) * maxBin));
      let acc = 0;
      for (let k = k0; k < k1; k++) acc += Math.hypot(re[k], im[k]);
      const val = Math.log1p((acc / (k1 - k0)) * 6);
      data[c * bins + b] = val;
      if (val > peak) peak = val;
    }
  }
  for (let i = 0; i < data.length; i++) data[i] /= peak;
  return { data, cols: maxCols, bins };
}

export function resampleLinear(pcm, fromRate, toRate = SAMPLE_RATE) {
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

export function sliceAudioWithFade(pcm, startSec, endSec, sr = SAMPLE_RATE, fadeMs = 4) {
  const s0 = clamp(Math.round(startSec * sr), 0, pcm.length);
  const s1 = clamp(Math.round(endSec * sr), s0, pcm.length);
  const out = pcm.slice(s0, s1);
  const fadeSamples = Math.min(Math.floor((fadeMs / 1000) * sr), Math.floor(out.length / 4));
  for (let i = 0; i < fadeSamples; i++) {
    const g = i / fadeSamples;
    out[i] *= g;
    out[out.length - 1 - i] *= g;
  }
  return out;
}

export function encodeWav16BitMono(pcm, sampleRate = SAMPLE_RATE) {
  const numSamples = pcm.length;
  const dataBytes = numSamples * 2;
  const buf = new ArrayBuffer(44 + dataBytes);
  const view = new DataView(buf);
  const writeStr = (off, s) => {
    for (let i = 0; i < s.length; i++) view.setUint8(off + i, s.charCodeAt(i));
  };
  writeStr(0, "RIFF");
  view.setUint32(4, 36 + dataBytes, true);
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
  view.setUint32(40, dataBytes, true);
  for (let i = 0; i < numSamples; i++) {
    const s = clamp(Number.isFinite(pcm[i]) ? pcm[i] : 0, -1, 1);
    view.setInt16(44 + i * 2, s < 0 ? Math.round(s * 0x8000) : Math.round(s * 0x7fff), true);
  }
  return new Uint8Array(buf);
}

export function parseWavBuffer(arrayBuffer) {
  const view = new DataView(arrayBuffer);
  if (arrayBuffer.byteLength < 44) throw new Error("WAV buffer too short");
  const tag = (off) =>
    String.fromCharCode(view.getUint8(off), view.getUint8(off + 1), view.getUint8(off + 2), view.getUint8(off + 3));
  if (tag(0) !== "RIFF" || tag(8) !== "WAVE") throw new Error("Not a valid RIFF/WAVE file");
  let offset = 12;
  let sampleRate = SAMPLE_RATE;
  let numChannels = 1;
  let bitsPerSample = 16;
  let audioFormat = 1;
  let dataOffset = -1;
  let dataSize = 0;
  while (offset + 8 <= arrayBuffer.byteLength) {
    const id = tag(offset);
    const size = view.getUint32(offset + 4, true);
    if (id === "fmt ") {
      audioFormat = view.getUint16(offset + 8, true);
      numChannels = view.getUint16(offset + 10, true);
      sampleRate = view.getUint32(offset + 12, true);
      bitsPerSample = view.getUint16(offset + 22, true);
    } else if (id === "data") {
      dataOffset = offset + 8;
      dataSize = Math.min(size, arrayBuffer.byteLength - dataOffset);
      break;
    }
    offset += 8 + size + (size % 2);
  }
  if (dataOffset < 0) throw new Error("WAV data chunk missing");
  const bytesPerSample = Math.max(1, bitsPerSample >> 3);
  const frameCount = Math.floor(dataSize / (numChannels * bytesPerSample));
  const pcm = new Float32Array(frameCount);
  for (let i = 0; i < frameCount; i++) {
    let sum = 0;
    for (let ch = 0; ch < numChannels; ch++) {
      const pos = dataOffset + (i * numChannels + ch) * bytesPerSample;
      let val = 0;
      if (audioFormat === 3 && bitsPerSample === 32) {
        val = view.getFloat32(pos, true);
      } else if (bitsPerSample === 16) {
        val = view.getInt16(pos, true) / 32768;
      } else if (bitsPerSample === 24) {
        const b0 = view.getUint8(pos);
        const b1 = view.getUint8(pos + 1);
        const b2 = view.getUint8(pos + 2);
        let raw = b0 | (b1 << 8) | (b2 << 16);
        if (raw & 0x800000) raw |= ~0xffffff;
        val = raw / 8388608;
      } else if (bitsPerSample === 8) {
        val = (view.getUint8(pos) - 128) / 128;
      }
      sum += val;
    }
    // Arithmetic mean downmix matching musetric/beat-this-onnx contract ("downmix": "mean")
    pcm[i] = sum / numChannels;
  }
  return { pcm, sampleRate, numChannels, bitsPerSample };
}

// ── Binary Standard MIDI File Format 0 Encoder (.mid) ────────────────────────

function writeVlq(value, out) {
  let v = Math.max(0, Math.floor(value));
  const bytes = [v & 0x7f];
  v >>= 7;
  while (v > 0) {
    bytes.push((v & 0x7f) | 0x80);
    v >>= 7;
  }
  for (let i = bytes.length - 1; i >= 0; i--) out.push(bytes[i]);
}

export function encodeStandardMidi(
  notes,
  { bpm = 120, meterNumerator = 4, meterDenominator = 4, startOffsetSec = 0, ppq = 480, trackName = "Beat Grid MIDI" } = {},
) {
  const safeBpm = clamp(Number.isFinite(bpm) && bpm > 20 ? bpm : 120, 30, 300);
  const usPerBeat = Math.round(60_000_000 / safeBpm);
  const ticksPerSec = (ppq * safeBpm) / 60;
  const denomPow = Math.max(0, Math.round(Math.log2(Math.max(1, meterDenominator))));

  const track = [];
  // Track Name meta event (FF 03)
  const cleanName = sanitizeLabelForExport(trackName).slice(0, 64);
  const nameBytes = Array.from(cleanName, (ch) => ch.charCodeAt(0) & 0x7f);
  track.push(0x00, 0xff, 0x03, nameBytes.length, ...nameBytes);
  // Set Tempo meta event (FF 51 03)
  track.push(0x00, 0xff, 0x51, 0x03, (usPerBeat >> 16) & 0xff, (usPerBeat >> 8) & 0xff, usPerBeat & 0xff);
  // Time Signature meta event (FF 58 04)
  track.push(0x00, 0xff, 0x58, 0x04, clamp(Math.round(meterNumerator), 1, 16), denomPow, 24, 8);

  const events = [];
  for (const n of notes || []) {
    const startSec = (n.quantizedStartSec ?? n.startSec ?? 0) - startOffsetSec;
    const durSec = Math.max(0.04, n.quantizedDurSec ?? n.durSec ?? 0.25);
    if (startSec < -0.02) continue;
    const onTick = Math.max(0, Math.round(startSec * ticksPerSec));
    const offTick = Math.max(onTick + 12, Math.round((startSec + durSec) * ticksPerSec));
    const pitch = clamp(Math.round(n.midi ?? 60), 0, 127);
    const vel = clamp(Math.round(n.velocity ?? 92), 1, 127);
    events.push({ tick: onTick, order: 1, bytes: [0x90, pitch, vel] });
    events.push({ tick: offTick, order: 0, bytes: [0x80, pitch, 0x00] });
  }
  events.sort((a, b) => a.tick - b.tick || a.order - b.order || a.bytes[1] - b.bytes[1]);

  let lastTick = 0;
  for (const ev of events) {
    writeVlq(ev.tick - lastTick, track);
    track.push(...ev.bytes);
    lastTick = ev.tick;
  }
  // End of Track meta event (FF 2F 00)
  track.push(0x00, 0xff, 0x2f, 0x00);

  const header = [
    0x4d, 0x54, 0x68, 0x64, // MThd
    0x00, 0x00, 0x00, 0x06, // header length = 6
    0x00, 0x00, // Format 0
    0x00, 0x01, // 1 track
    (ppq >> 8) & 0xff, ppq & 0xff,
    0x4d, 0x54, 0x72, 0x6b, // MTrk
    (track.length >>> 24) & 0xff,
    (track.length >>> 16) & 0xff,
    (track.length >>> 8) & 0xff,
    track.length & 0xff,
  ];
  return new Uint8Array([...header, ...track]);
}

// ── OWASP-Safe Label Sanitizer & Cue-Markers JSON Builder ────────────────────

export function sanitizeLabelForExport(raw) {
  const cleaned = String(raw ?? "")
    .replace(/[\u0000-\u001f\u007f]/g, " ")
    .trim();
  // Neutralize spreadsheet formula prefixes (OWASP CSV/JSON export hardening)
  return /^[=+\-@]/.test(cleaned) ? `'${cleaned}` : cleaned;
}

export function buildCueMarkersJson({
  sourceLabel,
  durationSec,
  analysis,
  sliceMode,
  slices,
  activeSlice,
  quantizeDivision,
  quantizedNotes,
  timings,
  backend,
}) {
  const payload = {
    schema: "webai.beat-grid.v1",
    generatedAt: new Date().toISOString(),
    source: sanitizeLabelForExport(sourceLabel || "Procedural Groove"),
    sampleRate: SAMPLE_RATE,
    durationSec: +(Number(durationSec) || 0).toFixed(4),
    models: {
      stage1: {
        repo: "musetric/beat-this-onnx",
        license: "MIT",
        sizeMB: BEAT_THIS_SIZE_MB,
        backend: sanitizeLabelForExport(backend || "wasm"),
      },
      stage2: {
        repo: "spotify/basic-pitch",
        license: "Apache-2.0",
        sizeMB: BASIC_PITCH_SIZE_MB,
        backend: "wasm",
      },
    },
    rhythm: analysis
      ? {
          bpm: analysis.bpm,
          meter: analysis.meterLabel,
          beatsPerBar: analysis.beatsPerBar,
          bar1PhaseSec: analysis.bar1PhaseSec,
          ibiJitterMs: analysis.ibiJitterMs,
          beatCount: analysis.beats.length,
          downbeatCount: analysis.downbeats.length,
          beats: analysis.beats,
          downbeats: analysis.downbeats,
        }
      : null,
    slicer: {
      mode: sanitizeLabelForExport(sliceMode),
      activeSlice: activeSlice
        ? {
            label: sanitizeLabelForExport(activeSlice.label),
            startSec: activeSlice.startSec,
            endSec: activeSlice.endSec,
            durationSec: +(activeSlice.endSec - activeSlice.startSec).toFixed(4),
          }
        : null,
      padCount: Array.isArray(slices) ? slices.length : 0,
      pads: (slices || []).map((s) => ({
        pad: s.padIndex + 1,
        label: sanitizeLabelForExport(s.label),
        startSec: s.startSec,
        endSec: s.endSec,
        isDownbeat: Boolean(s.isDownbeat),
      })),
    },
    midi: {
      quantizeDivision: quantizeDivision || 0,
      noteCount: Array.isArray(quantizedNotes) ? quantizedNotes.length : 0,
      notes: (quantizedNotes || []).slice(0, 256).map((n) => ({
        midi: n.midi,
        name: n.name,
        startSec: n.quantizedStartSec ?? n.startSec,
        durSec: n.quantizedDurSec ?? n.durSec,
        velocity: n.velocity,
        snapErrorMs: n.snapErrorMs ?? 0,
      })),
    },
    telemetry: timings || null,
  };
  return JSON.stringify(payload, null, 2);
}
