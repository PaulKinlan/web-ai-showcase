// Pure domain logic, GTZAN 10-genre taxonomy, acoustic descriptors, sliding-window slicer,
// deterministic 16 kHz music-loop synthesizer, RIFF WAV encoder, audio perturbation DSP rack,
// distribution shift metrics, and formula-safe exporters for the Music Genre Classification family.
// Zero DOM or Web Worker dependencies so every function is deterministically unit-testable in Node.

export const MODEL_ID = "onnx-community/Musical-genres-Classification-Hubert-V1-ONNX";
export const UPSTREAM_MODEL_ID = "SeyedAli/Musical-genres-Classification-Hubert-V1";
export const BASE_MODEL_ID = "ntu-spml/distilhubert";
export const TASK = "audio-classification";
export const MODEL_SAMPLE_RATE = 16000;

export const SNAC_MODEL_ID = "onnx-community/snac_24khz-ONNX";
export const SNAC_UPSTREAM_ID = "hubertsiuzdak/snac_24khz";
export const SNAC_SAMPLE_RATE = 24000;

export const GTZAN_GENRES = Object.freeze([
  Object.freeze({
    id: "blues",
    label: "Blues",
    emoji: "🎸",
    hue: 220,
    acousticCues: "Swung 12-bar triplet pulse, bent minor-pentatonic guitar/keys, warm midrange grit",
  }),
  Object.freeze({
    id: "classical",
    label: "Classical",
    emoji: "🎻",
    hue: 275,
    acousticCues: "Acoustic strings/piano overtones, wide dynamic range, legato phrasing, minimal drums",
  }),
  Object.freeze({
    id: "country",
    label: "Country",
    emoji: "🤠",
    hue: 35,
    acousticCues: "Bright twangy acoustic/steel guitar strums, steady two-step bass, clear vocal mids",
  }),
  Object.freeze({
    id: "disco",
    label: "Disco",
    emoji: "🕺",
    hue: 320,
    acousticCues: "Four-on-the-floor 115–130 BPM kick, syncopated octave bass, bright hi-hats & chord stabs",
  }),
  Object.freeze({
    id: "hiphop",
    label: "Hip-hop",
    emoji: "🎤",
    hue: 12,
    acousticCues: "Punchy kick/snare boom-bap transients, deep sub-bass pulse, rhythmic cadence around 85–105 BPM",
  }),
  Object.freeze({
    id: "jazz",
    label: "Jazz",
    emoji: "🎷",
    hue: 45,
    acousticCues: "Extended seventh/ninth harmonies, walking bass, warm brass/keys resonance, ride swing",
  }),
  Object.freeze({
    id: "metal",
    label: "Metal",
    emoji: "🤘",
    hue: 0,
    acousticCues: "High-gain harmonic saturation, dense mid-high distortion wall, rapid driving percussion",
  }),
  Object.freeze({
    id: "pop",
    label: "Pop",
    emoji: "🎧",
    hue: 300,
    acousticCues: "Polished compressed loudness, bright balanced spectrum, hook-driven synth/vocal blend",
  }),
  Object.freeze({
    id: "reggae",
    label: "Reggae",
    emoji: "🌴",
    hue: 130,
    acousticCues: "Laid-back 70–85 BPM one-drop groove, heavy sub-bass, choppy upbeat skank on beats 2 and 4",
  }),
  Object.freeze({
    id: "rock",
    label: "Rock",
    emoji: "🎹",
    hue: 190,
    acousticCues: "Driven electric guitar crunch, backbeat acoustic snare on 2 and 4, steady 4/4 energy",
  }),
]);

export const GENRE_ORDER = Object.freeze(GTZAN_GENRES.map((g) => g.id));

export const GENRE_META = Object.freeze(
  Object.fromEntries(GTZAN_GENRES.map((g) => [g.id, g])),
);

export const BUNDLED_CLIPS = Object.freeze([
  Object.freeze({
    id: "bundled-jazz",
    name: "Chord progression (Bundled WAV)",
    shortName: "Chord progression",
    file: "sample-jazz.wav",
    kind: "bundled-wav",
    durationSec: 8.0,
    description: "First-party procedural 16 kHz chord progression bundled in this model directory.",
  }),
  Object.freeze({
    id: "bundled-hiphop",
    name: "Drum beat (Bundled WAV)",
    shortName: "Drum beat",
    file: "sample-hiphop.wav",
    kind: "bundled-wav",
    durationSec: 8.0,
    description: "First-party procedural 16 kHz boom-bap drum beat bundled in this model directory.",
  }),
]);

export const SYNTH_PRESETS = Object.freeze([
  Object.freeze({
    id: "classical-piano",
    name: "Piano Arpeggio (Synth)",
    shortName: "Piano Arpeggio",
    emoji: "🎻",
    durationSec: 6.0,
    description: "Deterministic 16 kHz acoustic-style C-minor/Eb-major arpeggio with legato decay and zero drums.",
  }),
  Object.freeze({
    id: "disco-groove",
    name: "Four-on-the-Floor Groove (Synth)",
    shortName: "4/4 Groove",
    emoji: "🕺",
    durationSec: 6.0,
    description: "Deterministic 122 BPM four-on-the-floor kick, crisp off-beat hi-hat, octave bass, and chord stabs.",
  }),
  Object.freeze({
    id: "metal-riff",
    name: "Overdriven Power Riff (Synth)",
    shortName: "Power Riff",
    emoji: "🤘",
    durationSec: 6.0,
    description: "Deterministic high-gain asymmetric-clipped power chords with fast double-kick pulse.",
  }),
  Object.freeze({
    id: "blues-shuffle",
    name: "12-Bar Blues Shuffle (Synth)",
    shortName: "Blues Shuffle",
    emoji: "🎸",
    durationSec: 6.0,
    description: "Deterministic 92 BPM swung triplet walking bass with minor-pentatonic electric-keys voicings.",
  }),
  Object.freeze({
    id: "reggae-skank",
    name: "Off-Beat Dub Skank (Synth)",
    shortName: "Dub Skank",
    emoji: "🌴",
    durationSec: 6.0,
    description: "Deterministic 78 BPM deep sub-bass groove with choppy upbeat minor chord skanks.",
  }),
  Object.freeze({
    id: "ambient-drone",
    name: "Harmonic Drone Pad (Synth)",
    shortName: "Harmonic Drone",
    emoji: "🎹",
    durationSec: 6.0,
    description: "Deterministic slow-evolving fifth/ninth pad to probe ambiguous, beat-free confidence.",
  }),
]);

export const PERTURBATION_PRESETS = Object.freeze([
  Object.freeze({
    id: "clean",
    label: "Bypass (Clean)",
    description: "Identity transform — zero DSP modification.",
    params: Object.freeze({
      speedRatio: 1.0,
      lowPassHz: 8000,
      highPassHz: 20,
      overdrive: 0,
      bitcrushBits: 16,
      noiseLevel: 0,
    }),
  }),
  Object.freeze({
    id: "metal-fuzz",
    label: "Heavy Metal Overdrive",
    description: "Saturate harmonics with asymmetric soft-clipping, tighten lows, and push tempo +10%.",
    params: Object.freeze({
      speedRatio: 1.1,
      lowPassHz: 5600,
      highPassHz: 180,
      overdrive: 0.85,
      bitcrushBits: 16,
      noiseLevel: 0.01,
    }),
  }),
  Object.freeze({
    id: "chopped-screwed",
    label: "Chopped & Screwed (0.75×)",
    description: "Slow tempo and drop pitch 25% with a warm 2.0 kHz low-pass roll-off.",
    params: Object.freeze({
      speedRatio: 0.75,
      lowPassHz: 2000,
      highPassHz: 20,
      overdrive: 0.1,
      bitcrushBits: 16,
      noiseLevel: 0.02,
    }),
  }),
  Object.freeze({
    id: "telephone",
    label: "Telephone Band-Pass",
    description: "Strip sub-bass below 450 Hz and air above 2.6 kHz with light line hiss.",
    params: Object.freeze({
      speedRatio: 1.0,
      lowPassHz: 2600,
      highPassHz: 450,
      overdrive: 0.25,
      bitcrushBits: 10,
      noiseLevel: 0.03,
    }),
  }),
  Object.freeze({
    id: "vinyl-lofi",
    label: "Lo-Fi Vinyl & 6-Bit",
    description: "Slightly detuned 0.92× speed, 3.0 kHz roll-off, 6-bit sampler grit, and vinyl noise.",
    params: Object.freeze({
      speedRatio: 0.92,
      lowPassHz: 3000,
      highPassHz: 80,
      overdrive: 0.15,
      bitcrushBits: 6,
      noiseLevel: 0.08,
    }),
  }),
  Object.freeze({
    id: "nightcore",
    label: "Nightcore Fast (1.32×)",
    description: "Speed up tempo and pitch +32% with light low-end trim.",
    params: Object.freeze({
      speedRatio: 1.32,
      lowPassHz: 8000,
      highPassHz: 140,
      overdrive: 0,
      bitcrushBits: 16,
      noiseLevel: 0,
    }),
  }),
]);

export function normalizeGenreId(label) {
  const raw = String(label ?? "").trim().toLowerCase().replace(/[^a-z]/g, "");
  if (raw === "hiphop") return "hiphop";
  if (GENRE_META[raw]) return raw;
  return raw || "unknown";
}

export function prettyGenreLabel(label) {
  const id = normalizeGenreId(label);
  if (GENRE_META[id]) return GENRE_META[id].label;
  const s = String(label ?? "").trim();
  return s ? s.charAt(0).toUpperCase() + s.slice(1) : "Unknown";
}

export function genreEmoji(label) {
  const id = normalizeGenreId(label);
  return GENRE_META[id]?.emoji || "🎵";
}

export function genreHue(label) {
  const id = normalizeGenreId(label);
  const h = GENRE_META[id]?.hue;
  return h == null ? 210 : h;
}

/** Deterministic Mulberry32 PRNG for reproducible percussion noise and vinyl crackle. */
export function mulberry32(seed = 1337) {
  let a = (Number(seed) >>> 0) || 1;
  return function next() {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Normalize any raw pipeline output array into a complete 10-genre distribution sorted descending.
 * Missing GTZAN classes receive score 0 so comparisons and charts always align across all 10 labels.
 */
export function normalizeGenreDistribution(labels) {
  const byGenre = Object.fromEntries(GENRE_ORDER.map((g) => [g, 0]));
  for (const item of Array.isArray(labels) ? labels : []) {
    if (!item || item.label == null) continue;
    const id = normalizeGenreId(item.label);
    const score = Number.isFinite(Number(item.score)) ? Math.max(0, Number(item.score)) : 0;
    if (id in byGenre) {
      byGenre[id] = score;
    }
  }
  const sorted = GENRE_ORDER.map((id) => ({ label: id, score: byGenre[id] })).sort(
    (a, b) => b.score - a.score || GENRE_ORDER.indexOf(a.label) - GENRE_ORDER.indexOf(b.label),
  );
  const sum = sorted.reduce((acc, x) => acc + x.score, 0);
  return { sorted, byGenre, sum };
}

/**
 * Compute top-1/top-2 confidence margin, Shannon entropy (bits, max log2(10) ≈ 3.322),
 * normalized uncertainty [0, 1], and an honest confidence tier for a 10-genre softmax vector.
 */
export function computeDistributionMetrics(labels) {
  const { sorted, byGenre, sum } = normalizeGenreDistribution(labels);
  const top1 = sorted[0] || { label: "unknown", score: 0 };
  const top2 = sorted[1] || { label: "unknown", score: 0 };
  const margin = Math.max(0, top1.score - top2.score);
  const maxEntropyBits = Math.log2(GENRE_ORDER.length);
  const denom = sum > 1e-12 ? sum : 1;

  let entropyBits = 0;
  for (const item of sorted) {
    const p = item.score / denom;
    if (p > 1e-12) entropyBits -= p * Math.log2(p);
  }
  const normalizedEntropy = Math.max(0, Math.min(1, entropyBits / maxEntropyBits));

  let confidenceTier = "ambiguous";
  if (top1.score >= 0.65 && margin >= 0.25) confidenceTier = "high";
  else if (top1.score >= 0.4) confidenceTier = "moderate";

  return {
    sorted,
    byGenre,
    sum: Math.round(sum * 10000) / 10000,
    top1,
    top2,
    margin: Math.round(margin * 10000) / 10000,
    marginPp: Math.round(margin * 1000) / 10,
    entropyBits: Math.round(entropyBits * 1000) / 1000,
    maxEntropyBits: Math.round(maxEntropyBits * 1000) / 1000,
    normalizedEntropy: Math.round(normalizedEntropy * 1000) / 1000,
    confidenceTier,
  };
}

/**
 * Compare two 10-genre probability distributions (e.g. clean vs perturbed or uncompressed vs SNAC codec).
 * Computes top-1 preservation/flip, total variation distance, L1 distance, cosine similarity,
 * KL divergence (bits), and signed per-genre percentage-point shifts.
 */
export function compareGenreDistributions(beforeLabels, afterLabels) {
  const before = computeDistributionMetrics(beforeLabels);
  const after = computeDistributionMetrics(afterLabels);
  const eps = 1e-9;

  let l1 = 0;
  let dot = 0;
  let normA = 0;
  let normB = 0;
  let klBits = 0;
  const perGenreDeltas = [];

  for (const genre of GENRE_ORDER) {
    const p = before.byGenre[genre] ?? 0;
    const q = after.byGenre[genre] ?? 0;
    const delta = q - p;
    l1 += Math.abs(delta);
    dot += p * q;
    normA += p * p;
    normB += q * q;
    if (p > eps) {
      klBits += p * Math.log2((p + eps) / (q + eps));
    }
    perGenreDeltas.push({
      label: genre,
      before: p,
      after: q,
      delta,
      deltaPp: Math.round(delta * 1000) / 10,
    });
  }

  perGenreDeltas.sort(
    (a, b) => Math.abs(b.delta) - Math.abs(a.delta) || b.after - a.after,
  );

  const tvDistance = Math.max(0, Math.min(1, l1 * 0.5));
  const cosineSimilarity =
    normA > eps && normB > eps ? Math.max(0, Math.min(1, dot / (Math.sqrt(normA) * Math.sqrt(normB)))) : 0;

  const top1Preserved = before.top1.label === after.top1.label;
  const origWinnerAfter = after.byGenre[before.top1.label] ?? 0;
  const origWinnerDelta = origWinnerAfter - before.top1.score;

  let biggestGainer = perGenreDeltas[0] || { label: GENRE_ORDER[0], delta: 0, deltaPp: 0 };
  let biggestLoser = perGenreDeltas[0] || { label: GENRE_ORDER[0], delta: 0, deltaPp: 0 };
  for (const row of perGenreDeltas) {
    if (row.delta > biggestGainer.delta) biggestGainer = row;
    if (row.delta < biggestLoser.delta) biggestLoser = row;
  }

  let verdict = "flipped";
  if (top1Preserved) {
    verdict = tvDistance < 0.12 ? "preserved" : "shifted";
  }

  return {
    beforeTop: before.top1,
    afterTop: after.top1,
    top1Preserved,
    top1Flipped: !top1Preserved,
    origWinnerBefore: before.top1.score,
    origWinnerAfter,
    origWinnerDelta,
    origWinnerDeltaPp: Math.round(origWinnerDelta * 1000) / 10,
    l1Distance: Math.round(l1 * 10000) / 10000,
    tvDistance: Math.round(tvDistance * 10000) / 10000,
    cosineSimilarity: Math.round(cosineSimilarity * 10000) / 10000,
    klDivergenceBits: Math.round(Math.max(0, klBits) * 1000) / 1000,
    perGenreDeltas,
    biggestGainer,
    biggestLoser,
    verdict,
    beforeMetrics: before,
    afterMetrics: after,
  };
}

// Iterative in-place radix-2 Cooley-Tukey FFT for lightweight spectral descriptors.
function fftRadix2(re, im) {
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
      let cr = 1;
      let ci = 0;
      for (let k = 0; k < half; k++) {
        const uRe = re[i + k];
        const uIm = im[i + k];
        const vRe = re[i + k + half] * cr - im[i + k + half] * ci;
        const vIm = re[i + k + half] * ci + im[i + k + half] * cr;
        re[i + k] = uRe + vRe;
        im[i + k] = uIm + vIm;
        re[i + k + half] = uRe - vRe;
        im[i + k + half] = uIm - vIm;
        const ncr = cr * wr - ci * wi;
        ci = cr * wi + ci * wr;
        cr = ncr;
      }
    }
  }
}

/**
 * Compute lightweight acoustic descriptors directly from mono Float32 PCM:
 * RMS, dBFS, peak, crest factor, zero-crossing rate, Hann-windowed spectral centroid & 85% rolloff,
 * 3-band spectral energy ratios (<300 Hz, 300–2500 Hz, >2500 Hz), and clipping fraction.
 */
export function computeAudioDescriptors(pcm, sampleRate = MODEL_SAMPLE_RATE) {
  const sr = Math.max(1, Number(sampleRate) || MODEL_SAMPLE_RATE);
  const n = pcm?.length || 0;
  if (n === 0) {
    return {
      samples: 0,
      sampleRate: sr,
      durationSec: 0,
      rms: 0,
      rmsDb: -120,
      peak: 0,
      crestFactorDb: 0,
      zcrFraction: 0,
      zcrHz: 0,
      spectralCentroidHz: 0,
      spectralRolloff85Hz: 0,
      lowBandRatio: 0,
      midBandRatio: 0,
      highBandRatio: 0,
      clippedFraction: 0,
    };
  }

  let sumSq = 0;
  let peak = 0;
  let zc = 0;
  let clipped = 0;
  let prev = Number.isFinite(pcm[0]) ? pcm[0] : 0;

  for (let i = 0; i < n; i++) {
    const x = Number.isFinite(pcm[i]) ? pcm[i] : 0;
    sumSq += x * x;
    const ax = Math.abs(x);
    if (ax > peak) peak = ax;
    if (ax >= 0.99) clipped++;
    if (i > 0 && ((x >= 0 && prev < 0) || (x < 0 && prev >= 0))) zc++;
    prev = x;
  }

  const rms = Math.sqrt(sumSq / n);
  const rmsDb = rms > 1e-6 ? 20 * Math.log10(rms) : -120;
  const crestFactorDb = peak > 1e-6 && rms > 1e-6 ? 20 * Math.log10(peak / rms) : 0;
  const zcrFraction = n > 1 ? zc / (n - 1) : 0;
  const zcrHz = zcrFraction * sr;

  // Average magnitude spectrum across up to 16 evenly spaced 1024-sample Hann frames
  const nfft = 1024;
  const half = nfft >> 1;
  const frameCount = n >= nfft ? Math.min(16, Math.max(1, Math.floor(n / nfft))) : 1;
  const avgMag = new Float64Array(half + 1);
  const re = new Float64Array(nfft);
  const im = new Float64Array(nfft);

  for (let f = 0; f < frameCount; f++) {
    const start =
      frameCount === 1
        ? 0
        : Math.floor((f * Math.max(0, n - nfft)) / Math.max(1, frameCount - 1));
    re.fill(0);
    im.fill(0);
    for (let i = 0; i < nfft; i++) {
      const idx = start + i;
      const sample = idx < n && Number.isFinite(pcm[idx]) ? pcm[idx] : 0;
      const win = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (nfft - 1));
      re[i] = sample * win;
    }
    fftRadix2(re, im);
    for (let k = 0; k <= half; k++) {
      avgMag[k] += Math.hypot(re[k], im[k]);
    }
  }

  let magSum = 0;
  let weightedFreq = 0;
  let totalPower = 0;
  let lowPower = 0;
  let midPower = 0;
  let highPower = 0;
  const binHz = sr / nfft;

  for (let k = 1; k <= half; k++) {
    const m = avgMag[k] / frameCount;
    const fHz = k * binHz;
    const pwr = m * m;
    magSum += m;
    weightedFreq += fHz * m;
    totalPower += pwr;
    if (fHz < 300) lowPower += pwr;
    else if (fHz < 2500) midPower += pwr;
    else highPower += pwr;
  }

  const spectralCentroidHz = magSum > 1e-12 ? weightedFreq / magSum : 0;
  let rolloff85Hz = 0;
  if (totalPower > 1e-12) {
    let cum = 0;
    const target = totalPower * 0.85;
    for (let k = 1; k <= half; k++) {
      const m = avgMag[k] / frameCount;
      cum += m * m;
      if (cum >= target) {
        rolloff85Hz = k * binHz;
        break;
      }
    }
  }

  const invP = totalPower > 1e-12 ? 1 / totalPower : 0;
  return {
    samples: n,
    sampleRate: sr,
    durationSec: Math.round((n / sr) * 1000) / 1000,
    rms: Math.round(rms * 10000) / 10000,
    rmsDb: Math.round(rmsDb * 10) / 10,
    peak: Math.round(peak * 10000) / 10000,
    crestFactorDb: Math.round(crestFactorDb * 10) / 10,
    zcrFraction: Math.round(zcrFraction * 10000) / 10000,
    zcrHz: Math.round(zcrHz),
    spectralCentroidHz: Math.round(spectralCentroidHz),
    spectralRolloff85Hz: Math.round(rolloff85Hz),
    lowBandRatio: Math.round(lowPower * invP * 1000) / 1000,
    midBandRatio: Math.round(midPower * invP * 1000) / 1000,
    highBandRatio: Math.round(highPower * invP * 1000) / 1000,
    clippedFraction: Math.round((clipped / n) * 10000) / 10000,
  };
}

/** Downsample a mono PCM waveform into min/max/rms bins for crisp Canvas 2D rendering. */
export function computeWaveformBins(samples, numBins = 240) {
  const bins = Math.max(1, Math.floor(Number(numBins) || 240));
  if (!samples || samples.length === 0) {
    return Array.from({ length: bins }, () => ({ min: 0, max: 0, rms: 0 }));
  }
  const n = samples.length;
  const out = new Array(bins);
  const step = n / bins;
  for (let b = 0; b < bins; b++) {
    const start = Math.floor(b * step);
    const end = Math.min(n, Math.max(start + 1, Math.floor((b + 1) * step)));
    let min = 1;
    let max = -1;
    let sumSq = 0;
    let count = 0;
    for (let i = start; i < end; i++) {
      const v = Number.isFinite(samples[i]) ? samples[i] : 0;
      if (v < min) min = v;
      if (v > max) max = v;
      sumSq += v * v;
      count++;
    }
    out[b] = {
      min: count ? min : 0,
      max: count ? max : 0,
      rms: count ? Math.sqrt(sumSq / count) : 0,
    };
  }
  return out;
}

/**
 * Slice a mono Float32Array into overlapping sliding windows for temporal genre-timeline tracking.
 * Caps very long uploaded songs at maxWindows evenly distributed frames so inference stays snappy.
 */
export function sliceAudioWindows(
  pcm,
  { sampleRate = MODEL_SAMPLE_RATE, windowSec = 3.0, hopSec = 1.5, maxWindows = 12 } = {},
) {
  const sr = Math.max(1, Number(sampleRate) || MODEL_SAMPLE_RATE);
  const total = pcm?.length || 0;
  if (total === 0) return [];

  const winSamples = Math.max(Math.round(sr * 0.5), Math.round(sr * Math.max(0.5, Number(windowSec) || 3.0)));
  const hopSamples = Math.max(Math.round(sr * 0.25), Math.round(sr * Math.max(0.25, Number(hopSec) || 1.5)));
  const cap = Math.max(1, Math.min(32, Math.floor(Number(maxWindows) || 12)));

  if (total <= winSamples) {
    const slice = pcm instanceof Float32Array ? pcm.slice() : Float32Array.from(pcm);
    let sq = 0;
    for (let i = 0; i < slice.length; i++) sq += slice[i] * slice[i];
    return [
      {
        index: 0,
        startSample: 0,
        endSample: total,
        startSec: 0,
        endSec: Math.round((total / sr) * 100) / 100,
        durationSec: Math.round((total / sr) * 100) / 100,
        rms: Math.round(Math.sqrt(sq / Math.max(1, slice.length)) * 10000) / 10000,
        pcm: slice,
      },
    ];
  }

  const starts = [];
  for (let s = 0; s + winSamples <= total; s += hopSamples) {
    starts.push(s);
  }
  const lastStart = total - winSamples;
  if (starts.length === 0 || lastStart - starts[starts.length - 1] >= Math.round(sr * 0.5)) {
    starts.push(lastStart);
  }

  let selectedStarts = starts;
  if (starts.length > cap) {
    selectedStarts = [];
    for (let i = 0; i < cap; i++) {
      const idx = Math.round((i * (starts.length - 1)) / Math.max(1, cap - 1));
      selectedStarts.push(starts[idx]);
    }
  }

  return selectedStarts.map((startSample, index) => {
    const endSample = Math.min(total, startSample + winSamples);
    const slice =
      pcm instanceof Float32Array
        ? pcm.slice(startSample, endSample)
        : Float32Array.from(pcm.slice(startSample, endSample));
    let sq = 0;
    for (let i = 0; i < slice.length; i++) sq += slice[i] * slice[i];
    return {
      index,
      startSample,
      endSample,
      startSec: Math.round((startSample / sr) * 100) / 100,
      endSec: Math.round((endSample / sr) * 100) / 100,
      durationSec: Math.round(((endSample - startSample) / sr) * 100) / 100,
      rms: Math.round(Math.sqrt(sq / Math.max(1, slice.length)) * 10000) / 10000,
      pcm: slice,
    };
  });
}

/**
 * Aggregate per-window genre distributions into a mean consensus distribution,
 * window agreement rate, and number of top-1 genre transitions across the clip.
 */
export function aggregateWindowDistributions(windowResults) {
  const list = Array.isArray(windowResults) ? windowResults.filter((w) => w && Array.isArray(w.labels)) : [];
  if (!list.length) {
    return {
      count: 0,
      meanLabels: GENRE_ORDER.map((label) => ({ label, score: 0 })),
      consensusTop: { label: "unknown", score: 0 },
      agreementCount: 0,
      stabilityPct: 0,
      transitions: 0,
    };
  }

  const sums = Object.fromEntries(GENRE_ORDER.map((g) => [g, 0]));
  const tops = [];
  for (const w of list) {
    const norm = normalizeGenreDistribution(w.labels);
    tops.push(norm.sorted[0]?.label || "unknown");
    for (const g of GENRE_ORDER) {
      sums[g] += norm.byGenre[g] ?? 0;
    }
  }

  const meanLabels = GENRE_ORDER.map((label) => ({
    label,
    score: sums[label] / list.length,
  })).sort((a, b) => b.score - a.score || GENRE_ORDER.indexOf(a.label) - GENRE_ORDER.indexOf(b.label));

  const consensusTop = meanLabels[0];
  let agreementCount = 0;
  let transitions = 0;
  for (let i = 0; i < tops.length; i++) {
    if (tops[i] === consensusTop.label) agreementCount++;
    if (i > 0 && tops[i] !== tops[i - 1]) transitions++;
  }

  return {
    count: list.length,
    meanLabels,
    consensusTop,
    agreementCount,
    stabilityPct: Math.round((agreementCount / list.length) * 1000) / 10,
    transitions,
  };
}

/** Pure linear-interpolation PCM resampler (e.g. 16 kHz <-> 24 kHz or varispeed tempo/pitch shift). */
export function resampleLinear(samples, srcRate, dstRate) {
  const srIn = Number(srcRate);
  const srOut = Number(dstRate);
  if (!Number.isFinite(srIn) || srIn <= 0 || !Number.isFinite(srOut) || srOut <= 0) {
    throw new Error("Source and destination sample rates must be positive finite numbers.");
  }
  if (!samples || samples.length === 0) return new Float32Array(0);
  if (Math.abs(srIn - srOut) < 1e-9) {
    const out = new Float32Array(samples.length);
    for (let i = 0; i < samples.length; i++) {
      out[i] = Number.isFinite(samples[i]) ? samples[i] : 0;
    }
    return out;
  }
  const outLen = Math.max(1, Math.round((samples.length * srOut) / srIn));
  const out = new Float32Array(outLen);
  const ratio = srIn / srOut;
  const lastIdx = samples.length - 1;
  for (let i = 0; i < outLen; i++) {
    const pos = i * ratio;
    const lo = Math.floor(pos);
    const hi = Math.min(lastIdx, lo + 1);
    const frac = pos - lo;
    const a = Number.isFinite(samples[lo]) ? samples[lo] : 0;
    const b = Number.isFinite(samples[hi]) ? samples[hi] : 0;
    out[i] = a + (b - a) * frac;
  }
  return out;
}

/** Encode mono Float32 PCM into a standard 44-byte 16-bit signed little-endian RIFF WAV ArrayBuffer. */
export function encodeMonoWav(
  samples,
  sampleRate = MODEL_SAMPLE_RATE,
  { normalize = false, peak = 0.96 } = {},
) {
  const sr = Math.max(1, Math.round(Number(sampleRate) || MODEL_SAMPLE_RATE));
  const len = samples?.length || 0;
  let scale = 1;
  if (normalize && len > 0) {
    let maxAbs = 0;
    for (let i = 0; i < len; i++) {
      const v = Number.isFinite(samples[i]) ? Math.abs(samples[i]) : 0;
      if (v > maxAbs) maxAbs = v;
    }
    if (maxAbs > 1e-6) {
      const targetPeak = Math.max(0.05, Math.min(1, Number(peak) || 0.96));
      scale = targetPeak / maxAbs;
    }
  }

  const buffer = new ArrayBuffer(44 + len * 2);
  const view = new DataView(buffer);
  const writeStr = (offset, str) => {
    for (let i = 0; i < str.length; i++) view.setUint8(offset + i, str.charCodeAt(i));
  };
  writeStr(0, "RIFF");
  view.setUint32(4, 36 + len * 2, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true); // PCM
  view.setUint16(22, 1, true); // mono
  view.setUint32(24, sr, true);
  view.setUint32(28, sr * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, "data");
  view.setUint32(40, len * 2, true);

  let off = 44;
  for (let i = 0; i < len; i++) {
    const raw = Number.isFinite(samples[i]) ? samples[i] * scale : 0;
    const clamped = Math.max(-1, Math.min(1, raw));
    view.setInt16(off, clamped < 0 ? Math.round(clamped * 0x8000) : Math.round(clamped * 0x7fff), true);
    off += 2;
  }
  return buffer;
}

/**
 * Deterministic client-side PCM music-loop synthesizer (zero bundled audio files required).
 * Produces distinct, playable 16 kHz musical textures (classical piano arpeggio, 4/4 disco groove,
 * overdriven power-chord metal riff, 12-bar blues shuffle, reggae dub skank, harmonic drone pad).
 */
export function synthesizeTrack(
  presetId = "classical-piano",
  { durationSec = 6.0, sampleRate = MODEL_SAMPLE_RATE } = {},
) {
  const sr = Math.max(8000, Math.round(Number(sampleRate) || MODEL_SAMPLE_RATE));
  const dur = Math.max(1.0, Math.min(12.0, Number(durationSec) || 6.0));
  const n = Math.round(dur * sr);
  const out = new Float32Array(n);
  const rng = mulberry32(
    presetId.split("").reduce((acc, ch) => ((acc * 31) + ch.charCodeAt(0)) >>> 0, 2166136261),
  );
  const noiseBuf = new Float32Array(n);
  for (let i = 0; i < n; i++) noiseBuf[i] = rng() * 2 - 1;

  if (presetId === "classical-piano") {
    // Expressive C-minor -> Ab-major -> Eb-major -> G7 arpeggiated piano prelude (legato overtones)
    const chords = [
      [130.81, 196.0, 261.63, 311.13, 392.0, 523.25],
      [103.83, 155.56, 207.65, 261.63, 311.13, 415.3],
      [155.56, 233.08, 311.13, 392.0, 466.16, 622.25],
      [98.0, 146.83, 196.0, 246.94, 349.23, 493.88],
    ];
    const stepSec = 0.25;
    const steps = Math.ceil(dur / stepSec);
    for (let s = 0; s < steps; s++) {
      const chord = chords[Math.floor(s / 6) % chords.length];
      const f = chord[s % chord.length];
      const bass = chord[0];
      const start = Math.floor(s * stepSec * sr);
      const noteLen = Math.min(n - start, Math.floor(1.45 * sr));
      for (let j = 0; j < noteLen; j++) {
        const dt = j / sr;
        const atk = Math.min(1, dt / 0.012);
        const env = atk * Math.exp(-dt * 2.1);
        const sig =
          0.56 * Math.sin(2 * Math.PI * f * dt) +
          0.25 * Math.sin(2 * Math.PI * f * 2 * dt) * Math.exp(-dt * 1.4) +
          0.12 * Math.sin(2 * Math.PI * f * 3 * dt) * Math.exp(-dt * 2.5) +
          0.06 * Math.sin(2 * Math.PI * f * 4 * dt) * Math.exp(-dt * 3.8);
        const ped = s % 6 === 0 ? 0.32 * atk * Math.exp(-dt * 1.2) * Math.sin(2 * Math.PI * bass * dt) : 0;
        out[start + j] += env * sig * 0.42 + ped;
      }
    }
  } else if (presetId === "disco-groove") {
    // 122 BPM 4-on-the-floor kick, upbeat open hi-hat, syncopated octave bass, bright major-7 stabs
    const beatSec = 60 / 122;
    const bassRoot = [110.0, 110.0, 146.83, 130.81];
    let hpPrev = 0;
    let xPrev = 0;
    for (let i = 0; i < n; i++) {
      const t = i / sr;
      const beatPos = t / beatSec;
      const beatIdx = Math.floor(beatPos);
      const frac = beatPos - beatIdx;
      const dtBeat = frac * beatSec;

      // Punchy 4/4 kick
      const kickPitch = 52 + 125 * Math.exp(-dtBeat * 34);
      const kick = Math.sin(2 * Math.PI * kickPitch * dtBeat) * Math.exp(-dtBeat * 13) * 0.65;

      // Snare clap on 2 & 4
      const isBackbeat = beatIdx % 2 === 1;
      const snare = isBackbeat ? noiseBuf[i] * Math.exp(-dtBeat * 22) * 0.28 : 0;

      // Crisp off-beat hi-hat (high-passed noise)
      const hatDt = frac >= 0.5 ? (frac - 0.5) * beatSec : 1;
      const rawN = noiseBuf[i];
      const hp = 0.78 * (hpPrev + rawN - xPrev);
      hpPrev = hp;
      xPrev = rawN;
      const hat = hatDt < 0.14 ? hp * Math.exp(-hatDt * 32) * 0.24 : 0;

      // Octave disco bass
      const root = bassRoot[Math.floor(beatIdx / 4) % bassRoot.length];
      const bassF = frac < 0.5 ? root : root * 2;
      const bassDt = (frac % 0.5) * beatSec;
      const bassEnv = Math.min(1, bassDt / 0.008) * Math.exp(-bassDt * 7.5);
      const bass = (0.65 * Math.sin(2 * Math.PI * bassF * t) + 0.35 * Math.sin(4 * Math.PI * bassF * t)) * bassEnv * 0.35;

      // Bright chord stabs on beat 1 & upbeat of 2
      const stabGate = (beatIdx % 4 === 0 && frac < 0.32) || (beatIdx % 4 === 1 && frac > 0.5 && frac < 0.85);
      const stab = stabGate
        ? (Math.sin(2 * Math.PI * 440 * t) + Math.sin(2 * Math.PI * 554.37 * t) + Math.sin(2 * Math.PI * 659.25 * t) + Math.sin(2 * Math.PI * 830.61 * t)) * 0.075
        : 0;

      out[i] = kick + snare + hat + bass + stab;
    }
  } else if (presetId === "metal-riff") {
    // 148 BPM high-gain asymmetric power-chord chug + rapid double-kick + crash shimmer
    const sixteenth = 60 / 148 / 4;
    const riff = [82.41, 82.41, 98.0, 82.41, 110.0, 82.41, 103.83, 92.5];
    for (let i = 0; i < n; i++) {
      const t = i / sr;
      const stepPos = t / sixteenth;
      const stepIdx = Math.floor(stepPos);
      const dt = (stepPos - stepIdx) * sixteenth;
      const f = riff[Math.floor(stepIdx / 2) % riff.length];
      const f5 = f * 1.498; // fifth
      const f8 = f * 2.0; // octave

      // Saw-rich guitar tone driven hard into asymmetric soft clipping
      const saw = (freq) => 2 * ((t * freq) % 1) - 1;
      const rawGtr =
        0.5 * saw(f) + 0.35 * saw(f5) + 0.22 * saw(f8) + 0.12 * Math.sin(2 * Math.PI * f * 3 * t);
      const palmMute = stepIdx % 2 === 0 ? Math.exp(-dt * 12) : 0.72;
      const driven = Math.tanh(rawGtr * 7.5 + 0.35) - Math.tanh(0.35);

      // Fast double-kick on every sixteenth + snare on beats 2 & 4
      const kickPitch = 58 + 110 * Math.exp(-dt * 42);
      const kick = Math.sin(2 * Math.PI * kickPitch * dt) * Math.exp(-dt * 24) * 0.36;
      const snare = stepIdx % 8 === 4 ? noiseBuf[i] * Math.exp(-dt * 18) * 0.34 : 0;
      const cymbal = stepIdx % 4 === 0 ? noiseBuf[i] * Math.exp(-dt * 14) * 0.14 : 0;

      out[i] = driven * palmMute * 0.56 + kick + snare + cymbal;
    }
  } else if (presetId === "blues-shuffle") {
    // 92 BPM swung triplet shuffle (2:1 ratio) walking bass + blues seventh guitar chords
    const beatSec = 60 / 92;
    const barRoots = [110.0, 110.0, 146.83, 164.81]; // A, A, D, E
    const blueLead = [220, 261.63, 293.66, 311.13, 329.63, 392.0];
    for (let i = 0; i < n; i++) {
      const t = i / sr;
      const beatPos = t / beatSec;
      const beatIdx = Math.floor(beatPos);
      const frac = beatPos - beatIdx;
      const root = barRoots[Math.floor(beatIdx / 4) % barRoots.length];

      // Swung bass pulse on 0.0 and 0.667 of each beat
      const isSwingHit = frac >= 0.667;
      const dt = (isSwingHit ? frac - 0.667 : frac) * beatSec;
      const walkMult = [1, 1.25, 1.5, 1.682][beatIdx % 4];
      const bf = root * (isSwingHit ? 1.5 : walkMult);
      const bass = Math.sin(2 * Math.PI * bf * t) * Math.exp(-dt * 7) * 0.42;

      // Dominant 7th warm electric guitar comp with slight tube warmth
      const chord =
        Math.sin(2 * Math.PI * root * 2 * t) +
        0.75 * Math.sin(2 * Math.PI * root * 2.5 * t) +
        0.65 * Math.sin(2 * Math.PI * root * 3 * t) +
        0.55 * Math.sin(2 * Math.PI * root * 3.56 * t);
      const compEnv = Math.exp(-dt * 5.2);
      const leadF = blueLead[(beatIdx + (isSwingHit ? 2 : 0)) % blueLead.length];
      const vibrato = 1 + 0.012 * Math.sin(2 * Math.PI * 5.5 * t);
      const lead = Math.sin(2 * Math.PI * leadF * vibrato * t) * Math.exp(-dt * 4.5) * 0.22;

      const brush = noiseBuf[i] * Math.exp(-dt * 28) * 0.09;
      out[i] = Math.tanh((bass + chord * compEnv * 0.16 + lead) * 1.45) * 0.72 + brush;
    }
  } else if (presetId === "reggae-skank") {
    // 78 BPM deep sub-bass one-drop + choppy upbeat minor organ skank on off-beats
    const beatSec = 60 / 78;
    const bassLine = [73.42, 73.42, 87.31, 65.41]; // D2, D2, F2, C2
    for (let i = 0; i < n; i++) {
      const t = i / sr;
      const beatPos = t / beatSec;
      const beatIdx = Math.floor(beatPos);
      const frac = beatPos - beatIdx;
      const dt = frac * beatSec;

      const bf = bassLine[Math.floor(beatIdx / 2) % bassLine.length];
      const subGate = beatIdx % 2 === 0 || frac < 0.45;
      const sub = subGate ? Math.sin(2 * Math.PI * bf * t) * Math.exp(-dt * 2.6) * 0.56 : 0;

      // One-drop rimshot + kick on beat 3
      const oneDrop = beatIdx % 4 === 2 ? Math.exp(-dt * 18) * (Math.sin(2 * Math.PI * 68 * dt) * 0.45 + noiseBuf[i] * 0.2) : 0;

      // Choppy upbeat skank at frac 0.5..0.72 (D-minor organ chord)
      const skankDt = frac >= 0.5 ? (frac - 0.5) * beatSec : 1;
      const skankEnv = skankDt < 0.16 ? Math.min(1, skankDt / 0.008) * Math.exp(-skankDt * 18) : 0;
      const skank =
        (Math.sin(2 * Math.PI * 293.66 * t) +
          Math.sin(2 * Math.PI * 349.23 * t) +
          Math.sin(2 * Math.PI * 440.0 * t) +
          0.5 * Math.sin(2 * Math.PI * 587.33 * t)) *
        skankEnv *
        0.18;

      out[i] = sub + oneDrop + skank;
    }
  } else {
    // Harmonic Drone Pad (beat-free fifth + ninth chord with gentle LFO chorus)
    const freqs = [130.81, 196.0, 261.63, 293.66, 392.0];
    for (let i = 0; i < n; i++) {
      const t = i / sr;
      let s = 0;
      for (let k = 0; k < freqs.length; k++) {
        const lfo = 0.72 + 0.28 * Math.sin(2 * Math.PI * (0.22 + k * 0.07) * t + k);
        const detune = 1 + 0.003 * Math.sin(2 * Math.PI * 0.35 * t + k);
        s += lfo * Math.sin(2 * Math.PI * freqs[k] * detune * t);
      }
      out[i] = (s / freqs.length) * 0.72;
    }
  }

  // Smooth normalization + 25 ms fade-in/out to prevent clicks
  let maxAbs = 0;
  for (let i = 0; i < n; i++) {
    const a = Math.abs(out[i]);
    if (a > maxAbs) maxAbs = a;
  }
  const gain = maxAbs > 1e-6 ? 0.88 / maxAbs : 1;
  const fade = Math.min(Math.floor(sr * 0.025), Math.floor(n / 8));
  for (let i = 0; i < n; i++) {
    let g = gain;
    if (i < fade) g *= i / fade;
    else if (i >= n - fade) g *= (n - 1 - i) / fade;
    out[i] = Math.max(-1, Math.min(1, out[i] * g));
  }
  return out;
}

/**
 * Pure Float32Array DSP audio perturbation pipeline for the Wild Genre-Morphing Stress Lab:
 *   1) Varispeed tempo/pitch shift (0.70x..1.40x)
 *   2) Cascaded 2-stage 1-pole high-pass filter (20..2500 Hz)
 *   3) Cascaded 2-stage 1-pole low-pass filter (400..8000 Hz)
 *   4) Asymmetric soft-clipping overdrive (0..1)
 *   5) Bit-depth quantizer / lo-fi bitcrusher (3..16 bits)
 *   6) Deterministic vinyl noise & light crackle (0..0.35)
 */
export function applyAudioPerturbation(
  pcm,
  {
    speedRatio = 1.0,
    lowPassHz = 8000,
    highPassHz = 20,
    overdrive = 0,
    bitcrushBits = 16,
    noiseLevel = 0,
    seed = 2026,
  } = {},
  sampleRate = MODEL_SAMPLE_RATE,
) {
  const sr = Math.max(8000, Number(sampleRate) || MODEL_SAMPLE_RATE);
  const speed = Math.max(0.7, Math.min(1.4, Number(speedRatio) || 1.0));
  const lpfHz = Math.max(400, Math.min(sr * 0.5, Number(lowPassHz) || sr * 0.5));
  const hpfHz = Math.max(20, Math.min(2500, Number(highPassHz) || 20));
  const drive = Math.max(0, Math.min(1, Number(overdrive) || 0));
  const bits = Math.max(3, Math.min(16, Math.round(Number(bitcrushBits) || 16)));
  const noise = Math.max(0, Math.min(0.35, Number(noiseLevel) || 0));

  const params = {
    speedRatio: Math.round(speed * 100) / 100,
    lowPassHz: Math.round(lpfHz),
    highPassHz: Math.round(hpfHz),
    overdrive: Math.round(drive * 100) / 100,
    bitcrushBits: bits,
    noiseLevel: Math.round(noise * 1000) / 1000,
  };

  if (!pcm || pcm.length === 0) {
    return { pcm: new Float32Array(0), sampleRate: sr, durationSec: 0, params, activeEffects: [] };
  }

  // 1) Varispeed resampling: speedRatio > 1 compresses timeline (faster + higher pitch)
  let work =
    Math.abs(speed - 1.0) > 0.005
      ? resampleLinear(pcm, sr * speed, sr)
      : Float32Array.from(pcm, (v) => (Number.isFinite(v) ? v : 0));

  const n = work.length;
  const activeEffects = [];
  if (Math.abs(speed - 1.0) > 0.005) activeEffects.push(`speed ${params.speedRatio.toFixed(2)}×`);

  // Measure baseline RMS before nonlinear stages so overdrive preserves fair loudness
  let preSq = 0;
  for (let i = 0; i < n; i++) preSq += work[i] * work[i];
  const preRms = Math.sqrt(preSq / n);

  // 2) Cascaded 2-stage 1-pole high-pass filter
  if (hpfHz > 25) {
    activeEffects.push(`HPF ${params.highPassHz} Hz`);
    const rc = 1 / (2 * Math.PI * hpfHz);
    const dt = 1 / sr;
    const alpha = rc / (rc + dt);
    for (let stage = 0; stage < 2; stage++) {
      let yPrev = 0;
      let xPrev = 0;
      for (let i = 0; i < n; i++) {
        const x = work[i];
        const y = alpha * (yPrev + x - xPrev);
        work[i] = y;
        yPrev = y;
        xPrev = x;
      }
    }
  }

  // 3) Cascaded 2-stage 1-pole low-pass filter
  if (lpfHz < sr * 0.48) {
    activeEffects.push(`LPF ${params.lowPassHz} Hz`);
    const rc = 1 / (2 * Math.PI * lpfHz);
    const dt = 1 / sr;
    const alpha = dt / (rc + dt);
    for (let stage = 0; stage < 2; stage++) {
      let yPrev = 0;
      for (let i = 0; i < n; i++) {
        yPrev += alpha * (work[i] - yPrev);
        work[i] = yPrev;
      }
    }
  }

  // 4) Asymmetric soft-clipping overdrive
  if (drive > 0.005) {
    activeEffects.push(`overdrive ${Math.round(drive * 100)}%`);
    const gain = 1 + drive * 14;
    const bias = drive * 0.28;
    const dcOffset = Math.tanh(bias);
    let postSq = 0;
    for (let i = 0; i < n; i++) {
      const y = Math.tanh(work[i] * gain + bias) - dcOffset;
      work[i] = y;
      postSq += y * y;
    }
    const postRms = Math.sqrt(postSq / n);
    if (preRms > 1e-4 && postRms > 1e-4) {
      const comp = Math.min(1.6, preRms / postRms);
      for (let i = 0; i < n; i++) work[i] *= comp;
    }
  }

  // 5) Lo-fi bitcrusher quantization
  if (bits < 16) {
    activeEffects.push(`${bits}-bit`);
    const levels = Math.pow(2, bits - 1);
    for (let i = 0; i < n; i++) {
      work[i] = Math.round(work[i] * levels) / levels;
    }
  }

  // 6) Seeded pink-ish vinyl noise + sparse crackle impulses
  if (noise > 0.002) {
    activeEffects.push(`noise ${Math.round(noise * 100)}%`);
    const rng = mulberry32(seed);
    let lp = 0;
    for (let i = 0; i < n; i++) {
      const w = rng() * 2 - 1;
      lp = 0.85 * lp + 0.15 * w;
      const crackle = rng() < 0.00045 ? (rng() * 2 - 1) * 0.65 : 0;
      work[i] += (lp * 1.4 + w * 0.25 + crackle) * noise;
    }
  }

  // Final safety clamp
  for (let i = 0; i < n; i++) {
    work[i] = Math.max(-1, Math.min(1, work[i]));
  }

  return {
    pcm: work,
    sampleRate: sr,
    durationSec: Math.round((n / sr) * 1000) / 1000,
    params,
    activeEffects,
  };
}

// ── Formula-Safe Exporters (CSV, M3U8 Playlist, JSON) ───────────────────────────────────────────

const CSV_FORMULA_RE = /^[\t\r\n ]*[=+\-@]|^[\t\r\n]/;

/**
 * RFC 4180 CSV cell escaper with spreadsheet formula-injection neutralization
 * (matches leading whitespace/control chars followed by =, +, -, @ or leading tab/CR/LF).
 */
export function escapeCsvCell(value) {
  let str = String(value ?? "");
  if (CSV_FORMULA_RE.test(str)) {
    str = `'${str}`;
  }
  if (/[",\r\n]/.test(str)) {
    return `"${str.replace(/"/g, '""')}"`;
  }
  return str;
}

/** Format batch music library auto-tagger rows as a formula-safe CSV table. */
export function formatLibraryCsv(rows) {
  const header = [
    "track",
    "source",
    "duration_s",
    "status",
    "primary_genre",
    "primary_pct",
    "secondary_genre",
    "secondary_pct",
    "margin_pp",
    "entropy_bits",
    "rms_db",
    "centroid_hz",
    "zcr_hz",
    "device",
    "ms",
  ];
  const lines = [header.join(",")];
  for (const r of Array.isArray(rows) ? rows : []) {
    lines.push(
      [
        r.track,
        r.source,
        r.durationS,
        r.status,
        r.primaryGenre,
        r.primaryPct,
        r.secondaryGenre,
        r.secondaryPct,
        r.marginPp,
        r.entropyBits,
        r.rmsDb,
        r.centroidHz,
        r.zcrHz,
        r.device,
        r.ms,
      ]
        .map(escapeCsvCell)
        .join(","),
    );
  }
  return `${lines.join("\n")}\n`;
}

/** Format batch music library rows into a clean Extended M3U8 playlist grouped by primary genre. */
export function formatLibraryM3u8(rows, { groupByGenre = true } = {}) {
  const safeLine = (s) => String(s ?? "").replace(/[\r\n]+/g, " ").trim();
  const list = Array.isArray(rows) ? rows.slice() : [];
  if (groupByGenre) {
    list.sort(
      (a, b) =>
        String(a.primaryGenre || "").localeCompare(String(b.primaryGenre || "")) ||
        Number(b.primaryPct || 0) - Number(a.primaryPct || 0),
    );
  }
  const lines = ["#EXTM3U", "#PLAYLIST:Web AI Showcase — On-Device Music Genre Library"];
  let currentGroup = null;
  for (const r of list) {
    const genre = safeLine(r.primaryGenre || "unknown");
    if (groupByGenre && genre !== currentGroup) {
      currentGroup = genre;
      lines.push(`#EXTGRP:${genre}`);
    }
    const sec = Math.max(0, Math.round(Number(r.durationS) || 0));
    const title = safeLine(r.track || "untitled");
    const pct = Number.isFinite(Number(r.primaryPct)) ? `${Number(r.primaryPct).toFixed(1)}%` : "0.0%";
    const fileRef = safeLine(r.fileRef || r.track || "track.wav");
    lines.push(`#EXTINF:${sec},${title} [${genre} ${pct}]`);
    lines.push(fileRef);
  }
  return `${lines.join("\n")}\n`;
}

/** Format Multi-Model SNAC Codec -> Music Genre benchmark rows as formula-safe CSV. */
export function formatMultiModelCsv(rows) {
  const header = [
    "track",
    "duration_s",
    "codec_mode",
    "bitrate_kbps",
    "compression_x",
    "snr_db",
    "envelope_corr",
    "orig_genre",
    "orig_pct",
    "codec_genre",
    "codec_pct",
    "top1_preserved",
    "orig_winner_after_pct",
    "delta_pp",
    "tv_distance",
    "cosine_sim",
    "codec_ms",
    "genre_ms",
  ];
  const lines = [header.join(",")];
  for (const r of Array.isArray(rows) ? rows : []) {
    lines.push(
      [
        r.track,
        r.durationS,
        r.codecMode,
        r.bitrateKbps,
        r.compressionX,
        r.snrDb,
        r.envelopeCorr,
        r.origGenre,
        r.origPct,
        r.codecGenre,
        r.codecPct,
        r.top1Preserved,
        r.origWinnerAfterPct,
        r.deltaPp,
        r.tvDistance,
        r.cosineSim,
        r.codecMs,
        r.genreMs,
      ]
        .map(escapeCsvCell)
        .join(","),
    );
  }
  return `${lines.join("\n")}\n`;
}

export function formatJsonReport(payload) {
  return `${JSON.stringify(payload, null, 2)}\n`;
}
