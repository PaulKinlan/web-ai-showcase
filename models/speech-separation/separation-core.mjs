// Pure, zero-DOM DSP, evaluation metrics, spatial audio geometry, and WAV encoding helpers
// shared across all Speech Separation (ConvTasNet) ladder routes and Node unit tests.

export const SR = 16000;

/** Rights-cleared existing repo speech clips mixed client-side in JS (zero bundled audio here). */
export const CLIP_SOURCES = Object.freeze({
  jfk: Object.freeze({
    id: "jfk",
    label: "JFK Inaugural Address (1961)",
    shortLabel: "JFK (1961)",
    urlFromRung: "../../whisper-speech-to-text/jfk.wav",
    durationSec: 11.0,
    license: "Public Domain (U.S. government work, 17 U.S.C. § 105)",
    attribution:
      "John F. Kennedy inaugural address excerpt (20 Jan 1961), Public Domain, mirrored via Xenova/transformers.js-docs.",
    referenceExcerpt: "And so, my fellow Americans, ask not...",
  }),
  libri: Object.freeze({
    id: "libri",
    label: "LibriSpeech test-clean 61-70968-0000",
    shortLabel: "LibriSpeech (Robin Hood)",
    urlFromRung: "../../whisper-speech-to-text/libri-61-70968-0000-16k-mono.wav",
    durationSec: 4.905,
    license: "CC BY 4.0 (OpenSLR SLR12 — LibriSpeech)",
    attribution:
      "LibriSpeech test-clean 61-70968-0000 (Paul-Gabriel Wiener reading Robin Hood, ch. 4; Panayotov et al., OpenSLR SLR12), CC BY 4.0.",
    referenceExcerpt:
      "He began a confused complaint against the wizard, who had vanished behind the curtain on the left.",
  }),
});

/** Preset overlapping scenarios built client-side from rights-cleared clips or offline synthesis. */
export const MIX_PRESETS = Object.freeze([
  Object.freeze({
    id: "jfk-libri-balanced",
    label: "JFK + LibriSpeech (0 dB overlap)",
    description:
      "Equal-RMS cocktail-party overlap of JFK (Public Domain) and LibriSpeech 61-70968-0000 (CC BY 4.0), mixed client-side.",
    kind: "clips",
    snrDb: 0,
    offsetSec: 0,
    durationSec: 4.5,
  }),
  Object.freeze({
    id: "jfk-libri-crosstalk",
    label: "Cross-talk interruption (+0.6 s)",
    description:
      "JFK starts first; LibriSpeech interrupts at +0.6 s at −1 dB relative level — classic podcast cross-talk.",
    kind: "clips",
    snrDb: 1,
    offsetSec: 0.6,
    durationSec: 4.9,
  }),
  Object.freeze({
    id: "dual-formant-synth",
    label: "Synthesized 2-voice formants (offline)",
    description:
      "Instant zero-fetch dual-voice formant/harmonic mixture (135 Hz + 235 Hz syllabic contours) generated locally in JS.",
    kind: "synth",
    snrDb: 0,
    offsetSec: 0,
    durationSec: 3.0,
  }),
]);

/** Root-mean-square energy of a numeric sample buffer. Returns 0 for empty/invalid input. */
export function computeEnergyRms(buf) {
  if (!buf || !buf.length) return 0;
  let sum = 0;
  for (let i = 0; i < buf.length; i++) {
    const v = buf[i];
    if (Number.isFinite(v)) sum += v * v;
  }
  return Math.sqrt(sum / buf.length);
}

/** Convert linear RMS amplitude into dBFS (clamped at -120 dBFS floor). */
export function rmsToDb(rms) {
  if (!Number.isFinite(rms) || rms <= 1e-6) return -120;
  return 20 * Math.log10(rms);
}

/** Peak-normalize a mono buffer to target peak amplitude without amplifying silence. */
export function peakNormalize(samples, peak = 0.95) {
  const n = samples?.length ?? 0;
  const out = new Float32Array(n);
  if (n === 0) return out;
  let maxAbs = 0;
  for (let i = 0; i < n; i++) {
    const a = Math.abs(samples[i]);
    if (Number.isFinite(a) && a > maxAbs) maxAbs = a;
  }
  if (maxAbs < 1e-9) return out;
  const scale = peak / maxAbs;
  for (let i = 0; i < n; i++) {
    const v = samples[i];
    out[i] = Number.isFinite(v) ? v * scale : 0;
  }
  return out;
}

/**
 * Mix two mono Float32 signals cleanly at a configurable SNR (Track A relative to Track B in dB)
 * and time offset (positive delays Track B; negative delays Track A), with shared peak
 * normalization so `mix[i] === refA[i] + refB[i]` holds pointwise.
 */
export function mixSignals(
  sigA,
  sigB,
  { snrDb = 0, offsetSec = 0, sr = SR, durationSec = null, peak = 0.92 } = {},
) {
  const a = sigA ? Float32Array.from(sigA) : new Float32Array(0);
  const b = sigB ? Float32Array.from(sigB) : new Float32Array(0);
  const safeSr = Number.isFinite(sr) && sr > 0 ? sr : SR;
  const shiftSamples = Math.round((Number.isFinite(offsetSec) ? offsetSec : 0) * safeSr);
  const shiftA = shiftSamples < 0 ? -shiftSamples : 0;
  const shiftB = shiftSamples > 0 ? shiftSamples : 0;

  let length;
  if (durationSec != null && Number.isFinite(durationSec) && durationSec > 0) {
    length = Math.max(1, Math.round(durationSec * safeSr));
  } else {
    length = Math.max(a.length + shiftA, b.length + shiftB);
  }

  const alignedA = new Float32Array(length);
  const alignedB = new Float32Array(length);

  for (let i = 0; i < a.length && i + shiftA < length; i++) {
    alignedA[i + shiftA] = Number.isFinite(a[i]) ? a[i] : 0;
  }
  for (let i = 0; i < b.length && i + shiftB < length; i++) {
    alignedB[i + shiftB] = Number.isFinite(b[i]) ? b[i] : 0;
  }

  const rawRmsA = computeEnergyRms(alignedA);
  const rawRmsB = computeEnergyRms(alignedB);
  const targetRatio = Math.pow(10, (Number.isFinite(snrDb) ? snrDb : 0) / 20);

  let gainA = 1;
  let gainB = 1;
  if (rawRmsA > 1e-9 && rawRmsB > 1e-9) {
    gainB = rawRmsA / (rawRmsB * targetRatio);
  }

  const rawMix = new Float32Array(length);
  let maxAbs = 0;
  for (let i = 0; i < length; i++) {
    const va = alignedA[i] * gainA;
    const vb = alignedB[i] * gainB;
    const m = va + vb;
    rawMix[i] = m;
    const absM = Math.abs(m);
    if (absM > maxAbs) maxAbs = absM;
  }

  const targetPeak = Number.isFinite(peak) && peak > 0 ? Math.min(peak, 0.99) : 0.92;
  const norm = maxAbs > 1e-9 ? targetPeak / maxAbs : 1;

  const mix = new Float32Array(length);
  const refA = new Float32Array(length);
  const refB = new Float32Array(length);
  for (let i = 0; i < length; i++) {
    refA[i] = alignedA[i] * gainA * norm;
    refB[i] = alignedB[i] * gainB * norm;
    mix[i] = rawMix[i] * norm;
  }

  const rmsA = computeEnergyRms(refA);
  const rmsB = computeEnergyRms(refB);
  const rmsMix = computeEnergyRms(mix);
  const actualSnrDb = rmsA > 1e-9 && rmsB > 1e-9 ? 20 * Math.log10(rmsA / rmsB) : 0;

  return {
    mix,
    refA,
    refB,
    sr: safeSr,
    length,
    durationSec: length / safeSr,
    snrDb,
    offsetSec,
    actualSnrDb,
    rmsA,
    rmsB,
    rmsMix,
  };
}

/** Pearson correlation coefficient r in [-1, 1] between two waveforms. */
export function computeCorrelation(a, b) {
  const n = Math.min(a?.length ?? 0, b?.length ?? 0);
  if (n === 0) return 0;

  let meanA = 0;
  let meanB = 0;
  for (let i = 0; i < n; i++) {
    meanA += a[i];
    meanB += b[i];
  }
  meanA /= n;
  meanB /= n;

  let cov = 0;
  let varA = 0;
  let varB = 0;
  for (let i = 0; i < n; i++) {
    const da = a[i] - meanA;
    const db = b[i] - meanB;
    cov += da * db;
    varA += da * da;
    varB += db * db;
  }
  const denom = Math.sqrt(varA * varB);
  if (!Number.isFinite(denom) || denom <= 1e-18) return 0;
  return Math.max(-1, Math.min(1, cov / denom));
}

/**
 * Scale-Invariant Signal-to-Distortion Ratio (SI-SDR, Le Roux et al. 2019) in dB.
 * Zero-mean normalized, invariant to gain and polarity scaling of the estimate.
 * Clamped to finite [-60, 60] dB for clean UI telemetry.
 */
export function computeSiSdr(reference, estimate) {
  const n = Math.min(reference?.length ?? 0, estimate?.length ?? 0);
  if (n === 0) return -60;

  let meanRef = 0;
  let meanEst = 0;
  for (let i = 0; i < n; i++) {
    meanRef += reference[i];
    meanEst += estimate[i];
  }
  meanRef /= n;
  meanEst /= n;

  let refEnergy = 0;
  let estEnergy = 0;
  let dot = 0;
  for (let i = 0; i < n; i++) {
    const s = reference[i] - meanRef;
    const sh = estimate[i] - meanEst;
    refEnergy += s * s;
    estEnergy += sh * sh;
    dot += sh * s;
  }

  if (
    !Number.isFinite(refEnergy) ||
    !Number.isFinite(estEnergy) ||
    !Number.isFinite(dot) ||
    refEnergy <= 1e-18 ||
    estEnergy <= 1e-18
  ) {
    return -60;
  }

  const alpha = dot / refEnergy;
  let targetEnergy = 0;
  let noiseEnergy = 0;
  for (let i = 0; i < n; i++) {
    const s = reference[i] - meanRef;
    const sh = estimate[i] - meanEst;
    const st = alpha * s;
    const en = sh - st;
    targetEnergy += st * st;
    noiseEnergy += en * en;
  }

  if (!Number.isFinite(targetEnergy) || !Number.isFinite(noiseEnergy)) return -60;
  const eps = 1e-12 * estEnergy;
  if (targetEnergy <= eps) return -60;
  if (noiseEnergy <= eps) return 60;
  const db = 10 * Math.log10(targetEnergy / noiseEnergy);
  return Math.max(-60, Math.min(60, db));
}

/**
 * Permutation-invariant speaker assignment (PIT): ConvTasNet outputs `{ s1, s2 }` in arbitrary
 * speaker order. Evaluates `(s1↔A, s2↔B)` vs `(s1↔B, s2↔A)` using SI-SDR (with |r| tie-break)
 * and optionally computes SI-SDR improvement (SI-SDRi) relative to the raw mixture.
 */
export function matchPermutation(refA, refB, est1, est2, rawMix = null) {
  const s1ToA = computeSiSdr(refA, est1);
  const s2ToB = computeSiSdr(refB, est2);
  const straightMean = (s1ToA + s2ToB) / 2;

  const s2ToA = computeSiSdr(refA, est2);
  const s1ToB = computeSiSdr(refB, est1);
  const swappedMean = (s2ToA + s1ToB) / 2;

  const straightCorr =
    (Math.abs(computeCorrelation(refA, est1)) + Math.abs(computeCorrelation(refB, est2))) / 2;
  const swappedCorr =
    (Math.abs(computeCorrelation(refA, est2)) + Math.abs(computeCorrelation(refB, est1))) / 2;

  const swapped =
    swappedMean > straightMean + 1e-6 ||
    (Math.abs(swappedMean - straightMean) <= 1e-6 && swappedCorr > straightCorr);

  const matchedA = swapped ? est2 : est1;
  const matchedB = swapped ? est1 : est2;
  const siSdrA = swapped ? s2ToA : s1ToA;
  const siSdrB = swapped ? s1ToB : s2ToB;
  const corrA = computeCorrelation(refA, matchedA);
  const corrB = computeCorrelation(refB, matchedB);

  const mixSiSdrA = rawMix ? computeSiSdr(refA, rawMix) : null;
  const mixSiSdrB = rawMix ? computeSiSdr(refB, rawMix) : null;
  const siSdrImprovementA = mixSiSdrA != null ? siSdrA - mixSiSdrA : null;
  const siSdrImprovementB = mixSiSdrB != null ? siSdrB - mixSiSdrB : null;
  const meanSiSdrImprovement =
    siSdrImprovementA != null && siSdrImprovementB != null
      ? (siSdrImprovementA + siSdrImprovementB) / 2
      : null;

  return {
    swapped,
    assignment: swapped ? { A: "s2", B: "s1" } : { A: "s1", B: "s2" },
    matchedA,
    matchedB,
    corrA,
    corrB,
    absCorrA: Math.abs(corrA),
    absCorrB: Math.abs(corrB),
    siSdrA,
    siSdrB,
    meanSiSdr: (siSdrA + siSdrB) / 2,
    altMeanSiSdr: swapped ? straightMean : swappedMean,
    mixSiSdrA,
    mixSiSdrB,
    siSdrImprovementA,
    siSdrImprovementB,
    meanSiSdrImprovement,
  };
}

/**
 * Constant-power stereo panning & channel mixer for two mono speaker stems.
 * pan = -1 places signal 100% Left; pan = +1 places signal 100% Right; pan = 0 is equal power.
 */
export function mixStereoPan(
  s1,
  s2,
  {
    gain1 = 1,
    gain2 = 1,
    pan1 = -0.6,
    pan2 = 0.6,
    mute1 = false,
    mute2 = false,
    solo = null,
    normalize = false,
    peak = 0.96,
  } = {},
) {
  const n = Math.max(s1?.length ?? 0, s2?.length ?? 0);
  const left = new Float32Array(n);
  const right = new Float32Array(n);
  if (n === 0) return { left, right, length: 0 };

  const clampPan = (p) => Math.max(-1, Math.min(1, Number.isFinite(p) ? p : 0));
  const clampGain = (g) => Math.max(0, Math.min(2, Number.isFinite(g) ? g : 1));

  const active1 = !mute1 && (solo === null || solo === "s1");
  const active2 = !mute2 && (solo === null || solo === "s2");
  const g1 = active1 ? clampGain(gain1) : 0;
  const g2 = active2 ? clampGain(gain2) : 0;

  const theta1 = ((clampPan(pan1) + 1) / 2) * (Math.PI / 2);
  const theta2 = ((clampPan(pan2) + 1) / 2) * (Math.PI / 2);
  const l1 = Math.cos(theta1) * g1;
  const r1 = Math.sin(theta1) * g1;
  const l2 = Math.cos(theta2) * g2;
  const r2 = Math.sin(theta2) * g2;

  let maxAbs = 0;
  for (let i = 0; i < n; i++) {
    const v1 = i < (s1?.length ?? 0) ? s1[i] : 0;
    const v2 = i < (s2?.length ?? 0) ? s2[i] : 0;
    const lv = v1 * l1 + v2 * l2;
    const rv = v1 * r1 + v2 * r2;
    left[i] = lv;
    right[i] = rv;
    const m = Math.max(Math.abs(lv), Math.abs(rv));
    if (m > maxAbs) maxAbs = m;
  }

  if (normalize && maxAbs > 1e-9) {
    const scale = Math.min(0.99, peak) / maxAbs;
    for (let i = 0; i < n; i++) {
      left[i] *= scale;
      right[i] *= scale;
    }
  } else if (maxAbs > 1) {
    const scale = 0.99 / maxAbs;
    for (let i = 0; i < n; i++) {
      left[i] *= scale;
      right[i] *= scale;
    }
  }

  return { left, right, length: n };
}

function writeAscii(dv, offset, text) {
  for (let i = 0; i < text.length; i++) {
    dv.setUint8(offset + i, text.charCodeAt(i));
  }
}

/** Encode mono Float32 samples into a standard 16-bit PCM RIFF/WAVE Uint8Array. */
export function encodeMonoWav(samples, sr = SR, { normalize = true, peak = 0.96 } = {}) {
  const n = samples?.length ?? 0;
  const safeSr = Math.max(1, Math.round(Number.isFinite(sr) ? sr : SR));
  const dataBytes = n * 2;
  const buf = new ArrayBuffer(44 + dataBytes);
  const dv = new DataView(buf);

  writeAscii(dv, 0, "RIFF");
  dv.setUint32(4, 36 + dataBytes, true);
  writeAscii(dv, 8, "WAVE");
  writeAscii(dv, 12, "fmt ");
  dv.setUint32(16, 16, true); // PCM subchunk size
  dv.setUint16(20, 1, true); // AudioFormat = PCM
  dv.setUint16(22, 1, true); // NumChannels = 1
  dv.setUint32(24, safeSr, true); // SampleRate
  dv.setUint32(28, safeSr * 2, true); // ByteRate
  dv.setUint16(32, 2, true); // BlockAlign
  dv.setUint16(34, 16, true); // BitsPerSample
  writeAscii(dv, 36, "data");
  dv.setUint32(40, dataBytes, true);

  const src = normalize ? peakNormalize(samples, peak) : samples;
  for (let i = 0; i < n; i++) {
    const clamped = Math.max(-1, Math.min(1, src[i] || 0));
    dv.setInt16(44 + i * 2, Math.round(clamped * 32767), true);
  }
  return new Uint8Array(buf);
}

/**
 * Encode stereo (left, right) Float32 samples into an interleaved 16-bit PCM RIFF/WAVE Uint8Array.
 * When `normalize` is true, applies one shared peak factor across both channels to preserve pan balance.
 */
export function encodeStereoWav(left, right, sr = SR, { normalize = true, peak = 0.96 } = {}) {
  const n = Math.max(left?.length ?? 0, right?.length ?? 0);
  const safeSr = Math.max(1, Math.round(Number.isFinite(sr) ? sr : SR));
  const dataBytes = n * 4;
  const buf = new ArrayBuffer(44 + dataBytes);
  const dv = new DataView(buf);

  writeAscii(dv, 0, "RIFF");
  dv.setUint32(4, 36 + dataBytes, true);
  writeAscii(dv, 8, "WAVE");
  writeAscii(dv, 12, "fmt ");
  dv.setUint32(16, 16, true);
  dv.setUint16(20, 1, true); // PCM
  dv.setUint16(22, 2, true); // NumChannels = 2 (Stereo)
  dv.setUint32(24, safeSr, true);
  dv.setUint32(28, safeSr * 4, true); // ByteRate = sr * 2ch * 2bytes
  dv.setUint16(32, 4, true); // BlockAlign = 4
  dv.setUint16(34, 16, true);
  writeAscii(dv, 36, "data");
  dv.setUint32(40, dataBytes, true);

  let scale = 1;
  if (normalize && n > 0) {
    let maxAbs = 0;
    for (let i = 0; i < n; i++) {
      const a = Math.abs(left?.[i] || 0);
      const b = Math.abs(right?.[i] || 0);
      if (a > maxAbs) maxAbs = a;
      if (b > maxAbs) maxAbs = b;
    }
    if (maxAbs > 1e-9) scale = Math.min(0.99, peak) / maxAbs;
  }

  for (let i = 0; i < n; i++) {
    const l = Math.max(-1, Math.min(1, (left?.[i] || 0) * scale));
    const r = Math.max(-1, Math.min(1, (right?.[i] || 0) * scale));
    const off = 44 + i * 4;
    dv.setInt16(off, Math.round(l * 32767), true);
    dv.setInt16(off + 2, Math.round(r * 32767), true);
  }
  return new Uint8Array(buf);
}

/** Downsample a waveform into `binCount` envelope buckets `{ min, max, rms }`. */
export function computeWaveformBins(samples, binCount = 128) {
  const count = Math.max(1, Math.floor(Number.isFinite(binCount) ? binCount : 128));
  const n = samples?.length ?? 0;
  const bins = new Array(count);
  if (n === 0) {
    for (let b = 0; b < count; b++) bins[b] = { min: 0, max: 0, rms: 0 };
    return bins;
  }

  for (let b = 0; b < count; b++) {
    const start = Math.floor((b * n) / count);
    const end = Math.max(start + 1, Math.floor(((b + 1) * n) / count));
    let min = Infinity;
    let max = -Infinity;
    let sumSq = 0;
    let k = 0;
    for (let i = start; i < end && i < n; i++) {
      const v = Number.isFinite(samples[i]) ? samples[i] : 0;
      if (v < min) min = v;
      if (v > max) max = v;
      sumSq += v * v;
      k++;
    }
    bins[b] = k > 0
      ? { min, max, rms: Math.sqrt(sumSq / k) }
      : { min: 0, max: 0, rms: 0 };
  }
  return bins;
}

/**
 * Synthesize an instant offline two-voice formant/harmonic mixture (no audio files fetched).
 * Voice A uses a lower speech-register harmonic contour (~135 Hz); Voice B uses a higher contour
 * (~235 Hz) with contrasting vocal formants and offset syllabic rhythm.
 */
export function synthDualToneMix(sr = SR, durationSec = 3.0) {
  const safeSr = Number.isFinite(sr) && sr > 0 ? Math.round(sr) : SR;
  const safeDur = Number.isFinite(durationSec) && durationSec > 0 ? durationSec : 3.0;
  const n = Math.max(1, Math.round(safeSr * safeDur));
  const sigA = new Float32Array(n);
  const sigB = new Float32Array(n);

  let phaseA = 0;
  let phaseB = 0;
  const fadeSamples = Math.min(Math.round(safeSr * 0.04), Math.floor(n / 4));

  for (let i = 0; i < n; i++) {
    const t = i / safeSr;
    const edgeFade =
      fadeSamples > 0 ? Math.min(1, i / fadeSamples, (n - 1 - i) / fadeSamples) : 1;

    // Voice A: low vocal register (~135 Hz) with gentle pitch inflection & syllabic cadence (~3.2 Hz)
    const f0A = 135 + 14 * Math.sin(2 * Math.PI * 0.65 * t);
    phaseA += (2 * Math.PI * f0A) / safeSr;
    const envA = (0.35 + 0.65 * Math.pow(Math.max(0, Math.sin(2 * Math.PI * 1.6 * t + 0.2)), 1.5)) *
      edgeFade;
    const formA =
      Math.sin(phaseA) +
      0.55 * Math.sin(2 * phaseA + 0.4) +
      0.38 * Math.sin(3 * phaseA + 0.9) +
      0.22 * Math.sin(5 * phaseA) +
      0.12 * Math.sin(7 * phaseA);
    sigA[i] = formA * envA * 0.34;

    // Voice B: higher vocal register (~235 Hz) with contrasting inflection & offset syllables (~2.4 Hz)
    const f0B = 235 + 22 * Math.sin(2 * Math.PI * 0.9 * t + 1.1);
    phaseB += (2 * Math.PI * f0B) / safeSr;
    const envB = (0.35 + 0.65 * Math.pow(Math.max(0, Math.sin(2 * Math.PI * 2.1 * t + 1.7)), 1.4)) *
      edgeFade;
    const formB =
      Math.sin(phaseB) +
      0.48 * Math.sin(2 * phaseB + 1.0) +
      0.32 * Math.sin(4 * phaseB + 0.3) +
      0.18 * Math.sin(6 * phaseB);
    sigB[i] = formB * envB * 0.34;
  }

  const mixed = mixSignals(sigA, sigB, { snrDb: 0, offsetSec: 0, sr: safeSr, durationSec: safeDur });
  return {
    sigA: mixed.refA,
    sigB: mixed.refB,
    mix: mixed.mix,
    sr: safeSr,
    durationSec: mixed.durationSec,
    length: n,
  };
}

/**
 * Convert normalized 2D room coordinates (x in [-1, 1] left→right, y in [-1, 1] front(-1)→back(+1))
 * and listener head yaw angle (degrees, clockwise from front) into Web Audio spatial parameters.
 */
export function spatialCoordsToPanGain(
  x,
  y,
  { headAngleDeg = 0, roomRadiusMeters = 3.2, spotlightScale = 1 } = {},
) {
  const cx = Math.max(-1, Math.min(1, Number.isFinite(x) ? x : 0));
  const cy = Math.max(-1, Math.min(1, Number.isFinite(y) ? y : 0));
  const yawRad = ((Number.isFinite(headAngleDeg) ? headAngleDeg : 0) * Math.PI) / 180;

  // Rotate world speaker coordinates into listener's head-centric frame:
  // Listener facing yawRad clockwise from front (0, -1):
  // listener right vector = (cos(yaw), sin(yaw)); listener back vector = (-sin(yaw), cos(yaw))
  const cos = Math.cos(yawRad);
  const sin = Math.sin(yawRad);
  const relX = cx * cos + cy * sin;
  const relZ = -cx * sin + cy * cos; // negative Z = in front of listener in Web Audio 3D space

  const unitDist = Math.hypot(relX, relZ);
  const distanceMeters = Math.max(0.45, unitDist * roomRadiusMeters);
  const pan = unitDist > 1e-4 ? Math.max(-1, Math.min(1, relX / Math.max(0.55, unitDist))) : 0;

  // Gentle inverse-distance attenuation + subtle front/back presence cue + spotlight multiplier
  const distGain = 1 / (1 + 0.35 * Math.max(0, distanceMeters - 0.6));
  const backDamp = relZ > 0 ? 1 - 0.18 * Math.min(1, relZ) : 1;
  const gain = Math.max(0, Math.min(1.5, distGain * backDamp * spotlightScale));

  const rawAzimuth = unitDist > 1e-4 ? Math.round((Math.atan2(relX, -relZ) * 180) / Math.PI) : 0;
  const azimuthDeg = rawAzimuth === 0 ? 0 : rawAzimuth;

  return {
    x: cx,
    y: cy,
    pan,
    gain,
    distanceMeters,
    azimuthDeg,
    panner3D: {
      x: relX * roomRadiusMeters,
      y: 0,
      z: relZ * roomRadiusMeters,
    },
  };
}

/**
 * Format multi-model Cocktail-Party Transcriber output into clean Markdown or plain text.
 */
export function formatTranscriptExport(
  { rawText = "", s1Text = "", s2Text = "", meta = {} } = {},
  format = "md",
) {
  const clean = (s) => (String(s || "").trim() || "(no speech detected)");
  const stage1Ms = meta.stage1Ms != null ? `${meta.stage1Ms} ms` : "–";
  const stage2Ms = meta.stage2Ms != null ? `${meta.stage2Ms} ms` : "–";
  const dur = meta.durationSec != null ? `${Number(meta.durationSec).toFixed(2)} s` : "–";
  const source = meta.sourceLabel || "Two-speaker overlapping recording";
  const device = meta.asrDevice || "wasm";

  if (format === "txt") {
    return [
      "COCKTAIL-PARTY TRANSCRIPT (ConvTasNet -> Moonshine Base ASR)",
      `Source: ${source}`,
      `Duration: ${dur} | Stage 1 (ConvTasNet): ${stage1Ms} | Stage 2 (Moonshine ASR, ${device}): ${stage2Ms}`,
      "",
      "[Speaker 1 (separated)]",
      clean(s1Text),
      "",
      "[Speaker 2 (separated)]",
      clean(s2Text),
      "",
      "[Unseparated raw mixture (baseline)]",
      clean(rawText),
      "",
    ].join("\n");
  }

  return [
    "# Cocktail-Party Transcript",
    "",
    `- **Source:** ${source}`,
    `- **Clip length:** ${dur}`,
    `- **Stage 1 (ConvTasNet 16 kHz):** ${stage1Ms}`,
    `- **Stage 2 (Moonshine Base ASR, ${device}):** ${stage2Ms}`,
    "",
    "## Speaker 1 (separated)",
    "",
    clean(s1Text),
    "",
    "## Speaker 2 (separated)",
    "",
    clean(s2Text),
    "",
    "## Unseparated raw mixture (before separation)",
    "",
    clean(rawText),
    "",
  ].join("\n");
}
