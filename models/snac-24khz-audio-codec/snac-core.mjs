// Pure DSP, bitrate accounting, multi-scale token mutation, WAV encoding, packet serialization,
// and WER alignment helpers for SNAC 24kHz (hubertsiuzdak/snac_24khz via onnx-community/snac_24khz-ONNX).
// Zero DOM or Web Worker dependencies so every function is deterministically unit-testable in Node.

export const MODEL_ID = "onnx-community/snac_24khz-ONNX";
export const UPSTREAM_ID = "hubertsiuzdak/snac_24khz";
export const MODEL_REV = "f317cdff7efb7b2a63148c9e68bbb0320fe629a1";

export const SAMPLE_RATE = 24000;
export const ASR_SAMPLE_RATE = 16000;
export const ENCODER_HOP = 512; // encoder_rates [2, 4, 8, 8] -> 512 samples/frame
export const FRAME_HOP = 2048; // coarse vq_stride 4 * 512 = 2048 samples (~85.33 ms)
export const CODEBOOK_SIZE = 4096;
export const BITS_PER_TOKEN = 12; // log2(4096)
export const VQ_STRIDES = Object.freeze([4, 2, 1]);
export const RAW_PCM16_BPS = SAMPLE_RATE * 16; // 384,000 bps (384 kbps)

export const BLOB_SIZES_MB = Object.freeze({
  wasmFp32: Object.freeze({ encoder: 27.66, decoder: 52.6, total: 80.26 }),
  webgpuFp16: Object.freeze({ encoder: 13.88, decoder: 26.35, total: 40.23 }),
});

export const TIERS = Object.freeze([
  Object.freeze({
    index: 0,
    key: "coarse",
    name: "Tier 0 · Coarse",
    stride: 4,
    hopSamples: 2048,
    nominalHz: SAMPLE_RATE / 2048, // 11.71875 Hz (~12 Hz)
    labelHz: "12 Hz",
    role: "Global prosody, speech rhythm & speaker timbre envelope",
  }),
  Object.freeze({
    index: 1,
    key: "mid",
    name: "Tier 1 · Mid",
    stride: 2,
    hopSamples: 1024,
    nominalHz: SAMPLE_RATE / 1024, // 23.4375 Hz (~24 Hz)
    labelHz: "24 Hz",
    role: "Syllable cadence, vowel formants & pitch contour",
  }),
  Object.freeze({
    index: 2,
    key: "fine",
    name: "Tier 2 · Fine",
    stride: 1,
    hopSamples: 512,
    nominalHz: SAMPLE_RATE / 512, // 46.875 Hz (~48 Hz)
    labelHz: "48 Hz",
    role: "Consonant crispness, fricatives & high-frequency texture",
  }),
]);

export const REFERENCE_CLIPS = Object.freeze([
  Object.freeze({
    id: "jfk",
    name: "JFK Inaugural (Speech)",
    kind: "file",
    shortLabel: "JFK Speech",
    attribution:
      "John F. Kennedy Inaugural Address (Jan 20, 1961) — Public Domain (U.S. Government work), resampled client-side to 24 kHz.",
    referenceText:
      "And so my fellow Americans ask not what your country can do for you ask what you can do for your country",
  }),
  Object.freeze({
    id: "libri",
    name: "LibriSpeech Robin Hood (Speech)",
    kind: "file",
    shortLabel: "LibriSpeech",
    attribution:
      "LibriSpeech test-clean 61-70968-0000 — Paul-Gabriel Wiener reading Robin Hood (ch. 4); corpus by Vassil Panayotov et al. (OpenSLR SLR12), CC BY 4.0, resampled client-side to 24 kHz.",
    referenceText:
      "He began a confused complaint against the wizard who had vanished behind the curtain on the left",
  }),
  Object.freeze({
    id: "synth-formant",
    name: "Vowel Formant Buzz (Synth)",
    kind: "synth",
    synthKind: "formant",
    shortLabel: "Formant Buzz",
    attribution:
      "Synthesized 24 kHz voiced vowel sequence (/a/ -> /i/ -> /u/) generated locally via Web Audio math.",
    referenceText: "",
  }),
  Object.freeze({
    id: "synth-chord",
    name: "Harmonic Arpeggio (Synth)",
    kind: "synth",
    synthKind: "chord",
    shortLabel: "Chord Synth",
    attribution:
      "Synthesized 24 kHz Cmaj9 harmonic arpeggio generated locally to probe speech-codec behavior on musical tones.",
    referenceText: "",
  }),
  Object.freeze({
    id: "synth-sweep",
    name: "FM Frequency Sweep (Synth)",
    kind: "synth",
    synthKind: "sweep",
    shortLabel: "FM Sweep",
    attribution:
      "Synthesized 24 kHz logarithmic sweep (110 Hz to 4.4 kHz) generated locally to reveal bandwidth limits.",
    referenceText: "",
  }),
]);

/** Clamp any candidate codebook value (number or BigInt) into the valid 12-bit integer range [0, 4095]. */
export function clampCode(value) {
  const n = typeof value === "bigint" ? Number(value) : Number(value);
  if (!Number.isFinite(n)) return 0;
  const rounded = Math.round(n);
  if (rounded < 0) return 0;
  if (rounded >= CODEBOOK_SIZE) return CODEBOOK_SIZE - 1;
  return rounded;
}

/** Deterministic PRNG (Mulberry32) so packet-loss and glitch experiments are reproducible. */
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
 * Compute Shannon entropy (bits/token, max 12 bits) and codebook utilization for a single tier.
 */
export function computeTierEntropy(tierCodes) {
  const n = tierCodes?.length || 0;
  if (n === 0) {
    return { count: 0, unique: 0, utilizationPct: 0, entropyBits: 0, minCode: 0, maxCode: 0 };
  }
  const counts = new Map();
  let minCode = CODEBOOK_SIZE - 1;
  let maxCode = 0;
  for (let i = 0; i < n; i++) {
    const c = clampCode(tierCodes[i]);
    counts.set(c, (counts.get(c) || 0) + 1);
    if (c < minCode) minCode = c;
    if (c > maxCode) maxCode = c;
  }
  let entropy = 0;
  for (const freq of counts.values()) {
    const p = freq / n;
    entropy -= p * Math.log2(p);
  }
  return {
    count: n,
    unique: counts.size,
    utilizationPct: Math.round((counts.size / CODEBOOK_SIZE) * 10000) / 100,
    entropyBits: Math.round(entropy * 100) / 100,
    minCode,
    maxCode,
  };
}

/**
 * Compute exact compression ratio and bandwidth savings vs raw PCM.
 */
export function computeCompressionRatio(rawBitrateBps, encodedBitrateBps) {
  const raw = Number(rawBitrateBps);
  const enc = Number(encodedBitrateBps);
  if (!Number.isFinite(raw) || raw <= 0 || !Number.isFinite(enc) || enc <= 0) {
    return { ratio: 0, savingsPct: 0 };
  }
  const ratio = raw / enc;
  const savingsPct = Math.max(0, (1 - enc / raw) * 100);
  return {
    ratio: Math.round(ratio * 10) / 10,
    savingsPct: Math.round(savingsPct * 100) / 100,
  };
}

/**
 * Compute multi-scale token rates, realized bitrate (kbps), asymptotic bitrate (kbps),
 * compression ratio vs 384 kbps 16-bit 24 kHz PCM, and per-tier entropy/utilization.
 */
export function computeBitrateStats(codes, durationSec, activeTiers = [true, true, true]) {
  if (!Array.isArray(codes) || codes.length !== 3) {
    throw new Error("computeBitrateStats expects an array of 3 tier code sequences.");
  }
  const active = [0, 1, 2].map((i) => activeTiers[i] !== false);
  const dur = Number(durationSec);
  const paddedSamples = (codes[0]?.length || 0) * FRAME_HOP;
  const effectiveDur = Number.isFinite(dur) && dur > 0 ? dur : paddedSamples / SAMPLE_RATE;

  const tiers = TIERS.map((meta, i) => {
    const arr = codes[i] || [];
    const ent = computeTierEntropy(arr);
    const isActive = active[i];
    const activeCount = isActive ? arr.length : 0;
    const realizedHz = effectiveDur > 0 ? activeCount / effectiveDur : 0;
    const realizedBps = realizedHz * BITS_PER_TOKEN;
    const asymptoticBps = isActive ? meta.nominalHz * BITS_PER_TOKEN : 0;
    return {
      ...meta,
      active: isActive,
      tokens: arr.length,
      activeTokens: activeCount,
      realizedHz: Math.round(realizedHz * 100) / 100,
      realizedBps: Math.round(realizedBps * 10) / 10,
      realizedKbps: Math.round((realizedBps / 1000) * 1000) / 1000,
      asymptoticBps: Math.round(asymptoticBps * 10) / 10,
      asymptoticKbps: Math.round((asymptoticBps / 1000) * 1000) / 1000,
      unique: ent.unique,
      utilizationPct: ent.utilizationPct,
      entropyBits: ent.entropyBits,
      minCode: ent.minCode,
      maxCode: ent.maxCode,
    };
  });

  const totalTokens = tiers.reduce((s, t) => s + t.tokens, 0);
  const activeTokens = tiers.reduce((s, t) => s + t.activeTokens, 0);
  const totalBits = activeTokens * BITS_PER_TOKEN;
  const tokensPerSec = effectiveDur > 0 ? activeTokens / effectiveDur : 0;
  const realizedBps = effectiveDur > 0 ? totalBits / effectiveDur : 0;
  const asymptoticBps = tiers.reduce((s, t) => s + t.asymptoticBps, 0);
  const { ratio, savingsPct } = computeCompressionRatio(RAW_PCM16_BPS, realizedBps);
  const { ratio: asymptoticRatio } = computeCompressionRatio(RAW_PCM16_BPS, asymptoticBps);

  return {
    durationSec: Math.round(effectiveDur * 1000) / 1000,
    paddedSamples,
    totalTokens,
    activeTokens,
    totalBits,
    packedBytes: Math.ceil(totalBits / 8),
    tokensPerSec: Math.round(tokensPerSec * 100) / 100,
    realizedBps: Math.round(realizedBps * 10) / 10,
    realizedKbps: Math.round((realizedBps / 1000) * 100) / 100,
    asymptoticBps: Math.round(asymptoticBps * 10) / 10,
    asymptoticKbps: Math.round((asymptoticBps / 1000) * 100) / 100,
    rawPcmKbps: RAW_PCM16_BPS / 1000,
    compressionRatio: ratio,
    asymptoticCompressionRatio: asymptoticRatio,
    savingsPct,
    tiers,
  };
}

/**
 * Lightweight 3-band energy estimator (Low <500 Hz, Mid 500-3500 Hz, High >3500 Hz)
 * using first-order IIR crossover filters so tier ablation reports real band-level delta in dB.
 */
function computeThreeBandEnergies(samples, sampleRate = SAMPLE_RATE) {
  const n = samples.length;
  if (n === 0) return { low: 0, mid: 0, high: 0 };
  const alphaLow = (2 * Math.PI * 500) / (2 * Math.PI * 500 + sampleRate);
  const alphaMid = (2 * Math.PI * 3500) / (2 * Math.PI * 3500 + sampleRate);
  let lpLow = 0;
  let lpMid = 0;
  let eLow = 0;
  let eMid = 0;
  let eHigh = 0;
  for (let i = 0; i < n; i++) {
    const x = Number.isFinite(samples[i]) ? samples[i] : 0;
    lpLow += alphaLow * (x - lpLow);
    lpMid += alphaMid * (x - lpMid);
    const bandLow = lpLow;
    const bandMid = lpMid - lpLow;
    const bandHigh = x - lpMid;
    eLow += bandLow * bandLow;
    eMid += bandMid * bandMid;
    eHigh += bandHigh * bandHigh;
  }
  return { low: eLow / n, mid: eMid / n, high: eHigh / n };
}

/**
 * Compute residual waveform (original - reconstructed), SNR (dB), Scale-Invariant SDR (dB),
 * Pearson correlation, RMS/peak levels, and 3-band spectral delta (dB) over trimmed samples.
 */
export function computeSnrAndResidual(original, reconstructed, sampleRate = SAMPLE_RATE) {
  const len = Math.min(original?.length || 0, reconstructed?.length || 0);
  const residual = new Float32Array(len);
  if (len === 0) {
    return {
      samples: 0,
      residual,
      snrDb: 0,
      siSdrDb: 0,
      correlation: 0,
      envelopeCorr: 0,
      rmsOriginal: 0,
      rmsReconstructed: 0,
      rmsResidual: 0,
      peakOriginal: 0,
      peakReconstructed: 0,
      bandDeltaDb: { low: 0, mid: 0, high: 0 },
    };
  }

  let sigEnergy = 0;
  let recEnergy = 0;
  let errEnergy = 0;
  let dot = 0;
  let sumX = 0;
  let sumY = 0;
  let peakOrig = 0;
  let peakRec = 0;

  for (let i = 0; i < len; i++) {
    const x = Number.isFinite(original[i]) ? original[i] : 0;
    const y = Number.isFinite(reconstructed[i]) ? reconstructed[i] : 0;
    const r = x - y;
    residual[i] = r;
    sigEnergy += x * x;
    recEnergy += y * y;
    errEnergy += r * r;
    dot += x * y;
    sumX += x;
    sumY += y;
    const ax = Math.abs(x);
    const ay = Math.abs(y);
    if (ax > peakOrig) peakOrig = ax;
    if (ay > peakRec) peakRec = ay;
  }

  const eps = 1e-12;
  const snrDb =
    sigEnergy <= eps
      ? 0
      : errEnergy <= eps
        ? 96
        : Math.max(-40, Math.min(96, 10 * Math.log10(sigEnergy / errEnergy)));

  // Scale-Invariant SDR: invariant to slight global amplitude scaling
  let siSdrDb = 0;
  if (sigEnergy > eps) {
    const alpha = dot / sigEnergy;
    let targetEnergy = 0;
    let noiseEnergy = 0;
    for (let i = 0; i < len; i++) {
      const x = Number.isFinite(original[i]) ? original[i] : 0;
      const y = Number.isFinite(reconstructed[i]) ? reconstructed[i] : 0;
      const sTarget = alpha * x;
      const eNoise = y - sTarget;
      targetEnergy += sTarget * sTarget;
      noiseEnergy += eNoise * eNoise;
    }
    siSdrDb =
      targetEnergy <= eps
        ? -40
        : noiseEnergy <= eps
          ? 96
          : Math.max(-40, Math.min(96, 10 * Math.log10(targetEnergy / noiseEnergy)));
  }

  // Pearson correlation
  const meanX = sumX / len;
  const meanY = sumY / len;
  let cov = 0;
  let varX = 0;
  let varY = 0;
  for (let i = 0; i < len; i++) {
    const dx = (Number.isFinite(original[i]) ? original[i] : 0) - meanX;
    const dy = (Number.isFinite(reconstructed[i]) ? reconstructed[i] : 0) - meanY;
    cov += dx * dy;
    varX += dx * dx;
    varY += dy * dy;
  }
  const correlation =
    varX > eps && varY > eps ? Math.max(-1, Math.min(1, cov / Math.sqrt(varX * varY))) : 0;

  // 10 ms RMS amplitude-envelope correlation (phase-invariant fidelity metric for GAN audio codecs)
  const envHop = Math.max(1, Math.round(sampleRate * 0.01));
  const envFrames = Math.max(1, Math.floor(len / envHop));
  const envX = new Float32Array(envFrames);
  const envY = new Float32Array(envFrames);
  let sumEX = 0;
  let sumEY = 0;
  for (let f = 0; f < envFrames; f++) {
    const s0 = f * envHop;
    const s1 = Math.min(len, s0 + envHop);
    let ex = 0;
    let ey = 0;
    for (let i = s0; i < s1; i++) {
      const vx = Number.isFinite(original[i]) ? original[i] : 0;
      const vy = Number.isFinite(reconstructed[i]) ? reconstructed[i] : 0;
      ex += vx * vx;
      ey += vy * vy;
    }
    const cnt = Math.max(1, s1 - s0);
    envX[f] = Math.sqrt(ex / cnt);
    envY[f] = Math.sqrt(ey / cnt);
    sumEX += envX[f];
    sumEY += envY[f];
  }
  const meanEX = sumEX / envFrames;
  const meanEY = sumEY / envFrames;
  let covE = 0;
  let varEX = 0;
  let varEY = 0;
  for (let f = 0; f < envFrames; f++) {
    const dx = envX[f] - meanEX;
    const dy = envY[f] - meanEY;
    covE += dx * dy;
    varEX += dx * dx;
    varEY += dy * dy;
  }
  const envelopeCorr =
    varEX > eps && varEY > eps ? Math.max(-1, Math.min(1, covE / Math.sqrt(varEX * varEY))) : 0;

  const origBands = computeThreeBandEnergies(original.subarray ? original.subarray(0, len) : original.slice(0, len), sampleRate);
  const recBands = computeThreeBandEnergies(
    reconstructed.subarray ? reconstructed.subarray(0, len) : reconstructed.slice(0, len),
    sampleRate,
  );
  const ratioDb = (recE, origE) => {
    if (origE <= eps && recE <= eps) return 0;
    return Math.round(Math.max(-40, Math.min(40, 10 * Math.log10((recE + eps) / (origE + eps)))) * 10) / 10;
  };

  return {
    samples: len,
    residual,
    snrDb: Math.round(snrDb * 100) / 100,
    siSdrDb: Math.round(siSdrDb * 100) / 100,
    correlation: Math.round(correlation * 1000) / 1000,
    envelopeCorr: Math.round(envelopeCorr * 1000) / 1000,
    rmsOriginal: Math.round(Math.sqrt(sigEnergy / len) * 10000) / 10000,
    rmsReconstructed: Math.round(Math.sqrt(recEnergy / len) * 10000) / 10000,
    rmsResidual: Math.round(Math.sqrt(errEnergy / len) * 10000) / 10000,
    peakOriginal: Math.round(peakOrig * 10000) / 10000,
    peakReconstructed: Math.round(peakRec * 10000) / 10000,
    bandDeltaDb: {
      low: ratioDb(recBands.low, origBands.low),
      mid: ratioDb(recBands.mid, origBands.mid),
      high: ratioDb(recBands.high, origBands.high),
    },
  };
}

/** Downsample a waveform into min/max/rms bins for crisp Canvas 2D rendering. */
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

/** Pure linear-interpolation PCM resampler (e.g. 24 kHz -> 16 kHz for Moonshine ASR). */
export function resampleLinear(samples, srcRate, dstRate) {
  const srIn = Number(srcRate);
  const srOut = Number(dstRate);
  if (!Number.isFinite(srIn) || srIn <= 0 || !Number.isFinite(srOut) || srOut <= 0) {
    throw new Error("Source and destination sample rates must be positive finite numbers.");
  }
  if (!samples || samples.length === 0) return new Float32Array(0);
  if (srIn === srOut) {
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

/** Encode mono Float32 PCM into a standard 44-byte 16-bit signed little-endian WAV ArrayBuffer. */
export function encodeMonoWav(samples, sampleRate = SAMPLE_RATE, { normalize = false, peak = 0.98 } = {}) {
  const sr = Math.max(1, Math.round(Number(sampleRate) || SAMPLE_RATE));
  const len = samples?.length || 0;
  let scale = 1;
  if (normalize && len > 0) {
    let maxAbs = 0;
    for (let i = 0; i < len; i++) {
      const v = Number.isFinite(samples[i]) ? Math.abs(samples[i]) : 0;
      if (v > maxAbs) maxAbs = v;
    }
    if (maxAbs > 1e-6) {
      const targetPeak = Math.max(0.05, Math.min(1, Number(peak) || 0.98));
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
 * Generate deterministic, smooth 24 kHz mono test waveforms (zero external media files):
 *   - "formant": voiced speech-like vowel contour (/a/ -> /i/ -> /u/)
 *   - "chord": warm Cmaj9 harmonic arpeggio with overtones
 *   - "sweep": logarithmic 110 Hz -> 4.4 kHz FM frequency sweep
 */
export function synthTestSignal(kind = "formant", { durationSec = 2.5, sampleRate = SAMPLE_RATE } = {}) {
  const sr = Math.max(8000, Math.round(Number(sampleRate) || SAMPLE_RATE));
  const dur = Math.max(0.25, Math.min(10, Number(durationSec) || 2.5));
  const n = Math.round(dur * sr);
  const out = new Float32Array(n);
  const fadeSamples = Math.min(Math.floor(sr * 0.03), Math.floor(n / 6));

  if (kind === "chord") {
    // C4, E4, G4, B4, D5 staggered warm arpeggio
    const notes = [261.63, 329.63, 392.0, 493.88, 587.33];
    for (let i = 0; i < n; i++) {
      const t = i / sr;
      let val = 0;
      for (let k = 0; k < notes.length; k++) {
        const onset = k * 0.28;
        if (t < onset) continue;
        const dt = t - onset;
        const env = Math.min(1, dt / 0.025) * Math.exp(-dt * 1.15);
        const f = notes[k];
        val +=
          env *
          (0.62 * Math.sin(2 * Math.PI * f * dt) +
            0.26 * Math.sin(2 * Math.PI * f * 2 * dt) +
            0.12 * Math.sin(2 * Math.PI * f * 3 * dt));
      }
      out[i] = Math.tanh(val * 0.48) * 0.85;
    }
  } else if (kind === "sweep") {
    const f0 = 110;
    const f1 = 4400;
    const k = Math.log(f1 / f0) / dur;
    for (let i = 0; i < n; i++) {
      const t = i / sr;
      const phase = (2 * Math.PI * f0 * (Math.exp(k * t) - 1)) / k;
      const fm = 0.35 * Math.sin(2 * Math.PI * 6 * t);
      out[i] = 0.65 * Math.sin(phase + fm) + 0.15 * Math.sin(2 * phase);
    }
  } else {
    // Speech-like vowel formant contour: /a/ (730, 1090, 2440) -> /i/ (270, 2290, 3010) -> /u/ (300, 870, 2240)
    const vowels = [
      { f1: 730, f2: 1090, f3: 2440 },
      { f1: 270, f2: 2290, f3: 3010 },
      { f1: 300, f2: 870, f3: 2240 },
    ];
    let phase0 = 0;
    for (let i = 0; i < n; i++) {
      const t = i / sr;
      const u = t / dur;
      // Natural prosodic pitch arc (130 -> 168 -> 118 Hz)
      const f0 = 130 + 38 * Math.sin(Math.PI * u) - 12 * u;
      phase0 += (2 * Math.PI * f0) / sr;
      // Blend formants smoothly across 3 syllables
      const seg = Math.min(1.999, u * 2);
      const idx = Math.floor(seg);
      const frac = seg - idx;
      const va = vowels[idx];
      const vb = vowels[idx + 1];
      const f1 = va.f1 + (vb.f1 - va.f1) * frac;
      const f2 = va.f2 + (vb.f2 - va.f2) * frac;
      const f3 = va.f3 + (vb.f3 - va.f3) * frac;
      const syllEnv = 0.35 + 0.65 * Math.abs(Math.sin(Math.PI * u * 3));

      // Sum harmonics weighted by Gaussian formant peaks around F1, F2, F3
      let sig = 0;
      for (let h = 1; h <= 22; h++) {
        const fh = h * f0;
        const g1 = Math.exp(-0.5 * Math.pow((fh - f1) / 140, 2));
        const g2 = 0.72 * Math.exp(-0.5 * Math.pow((fh - f2) / 210, 2));
        const g3 = 0.38 * Math.exp(-0.5 * Math.pow((fh - f3) / 280, 2));
        sig += (g1 + g2 + g3) * Math.sin(h * phase0);
      }
      out[i] = Math.tanh(sig * 0.28) * syllEnv * 0.85;
    }
  }

  for (let i = 0; i < fadeSamples; i++) {
    const g = i / fadeSamples;
    out[i] *= g;
    out[n - 1 - i] *= g;
  }
  return out;
}

/**
 * Enforce strict SNAC 1 : 2 : 4 multi-scale tier lengths and clamp all tokens to [0, 4095].
 */
export function normalizeCodeTiers(codes) {
  if (!Array.isArray(codes) || codes.length !== 3) {
    throw new Error("SNAC codes must be an array of 3 codebook tiers [coarse, mid, fine].");
  }
  const c0 = codes[0];
  const c1 = codes[1];
  const c2 = codes[2];
  const len0 = Math.min(
    c0?.length || 0,
    Math.floor((c1?.length || 0) / 2),
    Math.floor((c2?.length || 0) / 4),
  );
  if (len0 <= 0) {
    throw new Error("SNAC code tiers must be non-empty and satisfy 1 : 2 : 4 alignment.");
  }
  const out0 = new Int32Array(len0);
  const out1 = new Int32Array(len0 * 2);
  const out2 = new Int32Array(len0 * 4);
  for (let i = 0; i < len0; i++) out0[i] = clampCode(c0[i]);
  for (let i = 0; i < len0 * 2; i++) out1[i] = clampCode(c1[i]);
  for (let i = 0; i < len0 * 4; i++) out2[i] = clampCode(c2[i]);
  return [out0, out1, out2];
}

/**
 * Mutate 3-tier SNAC discrete tokens safely in [0, 4095] while preserving exact 1 : 2 : 4 alignment:
 *   - activeTiers: mute disabled tiers (zero or hold constant token)
 *   - packetLossPct: drop coarse 85 ms frames + aligned child tokens (repeat conceal or zero)
 *   - reverseTiers: reverse temporal order per tier
 *   - stutterFactor: 1 | 2 | 4 block repetition in token space
 *   - quantizeStep: 1..512 codebook bit-crush step
 *   - shiftOffsets: [d0, d1, d2] circular index offset mod 4096
 */
export function mutateCodes(
  codes,
  {
    activeTiers = [true, true, true],
    ablationMode = "zero", // "zero" | "hold"
    packetLossPct = 0,
    concealMode = "repeat", // "repeat" | "zero"
    reverseTiers = [false, false, false],
    stutterFactor = 1,
    quantizeStep = 1,
    shiftOffsets = [0, 0, 0],
    seed = 42,
  } = {},
) {
  const base = normalizeCodeTiers(codes);
  const len0 = base[0].length;
  const active = [0, 1, 2].map((t) => activeTiers[t] !== false);
  const reverse = [0, 1, 2].map((t) => Boolean(reverseTiers[t]));
  const shifts = [0, 1, 2].map((t) => Math.trunc(Number(shiftOffsets[t]) || 0));
  const qStep = Math.max(1, Math.min(512, Math.round(Number(quantizeStep) || 1)));
  const stutter = stutterFactor === 4 ? 4 : stutterFactor === 2 ? 2 : 1;
  const lossRate = Math.max(0, Math.min(0.6, (Number(packetLossPct) || 0) / 100));

  let work = base.map((arr) => new Int32Array(arr));

  // 1) Stutter / freeze blocks (keeps exact 1 : 2 : 4 length invariant)
  if (stutter > 1) {
    for (let t = 0; t < 3; t++) {
      const mult = 1 << t;
      const block = stutter * mult;
      const arr = work[t];
      const next = new Int32Array(arr.length);
      for (let i = 0; i < arr.length; i++) {
        const blockStart = Math.floor(i / block) * block;
        const offsetInUnit = i % mult;
        next[i] = arr[Math.min(arr.length - 1, blockStart + offsetInUnit)];
      }
      work[t] = next;
    }
  }

  // 2) Per-tier temporal reversal
  for (let t = 0; t < 3; t++) {
    if (reverse[t]) {
      const arr = work[t];
      const rev = new Int32Array(arr.length);
      for (let i = 0; i < arr.length; i++) rev[i] = arr[arr.length - 1 - i];
      work[t] = rev;
    }
  }

  // 3) Codebook quantization + circular index shift
  for (let t = 0; t < 3; t++) {
    const arr = work[t];
    const shift = shifts[t];
    if (qStep > 1 || shift !== 0) {
      for (let i = 0; i < arr.length; i++) {
        let v = arr[i];
        if (qStep > 1) v = Math.floor(v / qStep) * qStep;
        if (shift !== 0) v = (((v + shift) % CODEBOOK_SIZE) + CODEBOOK_SIZE) % CODEBOOK_SIZE;
        arr[i] = clampCode(v);
      }
    }
  }

  // 4) Simulated 85 ms packet loss across aligned coarse + mid + fine frames
  const droppedMask = new Uint8Array(len0);
  let droppedFrames = 0;
  if (lossRate > 0) {
    const rng = mulberry32(seed);
    for (let f = 0; f < len0; f++) {
      if (rng() < lossRate) {
        droppedMask[f] = 1;
        droppedFrames++;
      }
    }
    if (droppedFrames > 0) {
      for (let t = 0; t < 3; t++) {
        const mult = 1 << t;
        const arr = work[t];
        for (let f = 0; f < len0; f++) {
          if (!droppedMask[f]) continue;
          const baseIdx = f * mult;
          for (let k = 0; k < mult; k++) {
            if (concealMode === "repeat" && f > 0) {
              arr[baseIdx + k] = arr[(f - 1) * mult + k];
            } else {
              arr[baseIdx + k] = 0;
            }
          }
        }
      }
    }
  }

  // 5) Codebook tier ablation (zero or hold constant token)
  for (let t = 0; t < 3; t++) {
    if (!active[t]) {
      const fill = ablationMode === "hold" ? work[t][0] : 0;
      work[t].fill(clampCode(fill));
    }
  }

  return {
    codes: work,
    activeTiers: active,
    droppedMask,
    droppedFrames,
    totalFrames: len0,
    actualLossPct: len0 > 0 ? Math.round((droppedFrames / len0) * 1000) / 10 : 0,
  };
}

/**
 * Cross-splice two encoded SNAC clips directly in multi-scale discrete token space.
 * Each tier route may be "A", "B", "half" (first splitRatio from A, rest from B), or "alternate".
 */
export function crossSpliceCodes(codesA, codesB, tierRoutes = ["A", "B", "B"], { splitRatio = 0.5 } = {}) {
  const a = normalizeCodeTiers(codesA);
  const b = normalizeCodeTiers(codesB);
  const len0 = Math.min(a[0].length, b[0].length);
  const ratio = Math.max(0.1, Math.min(0.9, Number(splitRatio) || 0.5));
  const splitCoarse = Math.max(1, Math.min(len0 - 1, Math.round(len0 * ratio)));

  const out = [new Int32Array(len0), new Int32Array(len0 * 2), new Int32Array(len0 * 4)];
  const sourceMap = [new Uint8Array(len0), new Uint8Array(len0 * 2), new Uint8Array(len0 * 4)];

  for (let t = 0; t < 3; t++) {
    const route = tierRoutes[t] || "A";
    const mult = 1 << t;
    const n = len0 * mult;
    for (let i = 0; i < n; i++) {
      const frameIdx = Math.floor(i / mult);
      let useB = false;
      if (route === "B") useB = true;
      else if (route === "half") useB = frameIdx >= splitCoarse;
      else if (route === "alternate") useB = frameIdx % 2 === 1;
      out[t][i] = clampCode(useB ? b[t][i] : a[t][i]);
      sourceMap[t][i] = useB ? 1 : 0;
    }
  }

  return {
    codes: out,
    sourceMap,
    coarseFrames: len0,
    outputSamples: len0 * FRAME_HOP,
    durationSec: (len0 * FRAME_HOP) / SAMPLE_RATE,
  };
}

/** Serialize 3-tier SNAC integer tokens into a portable JSON packet. */
export function serializeTokensJson(codes, meta = {}) {
  const norm = normalizeCodeTiers(codes);
  const inputSamples = Number.isFinite(Number(meta.inputSamples)) && Number(meta.inputSamples) > 0
    ? Math.round(Number(meta.inputSamples))
    : norm[0].length * FRAME_HOP;
  const payload = {
    format: "snac-24khz-tokens-v1",
    model: MODEL_ID,
    upstream: UPSTREAM_ID,
    sampleRate: SAMPLE_RATE,
    codebookSize: CODEBOOK_SIZE,
    strides: [...VQ_STRIDES],
    inputSamples,
    durationSec: Math.round((inputSamples / SAMPLE_RATE) * 1000) / 1000,
    ...(meta.label ? { label: String(meta.label) } : {}),
    tiers: {
      coarse: Array.from(norm[0]),
      mid: Array.from(norm[1]),
      fine: Array.from(norm[2]),
    },
  };
  return JSON.stringify(payload, null, 2);
}

export const MAX_PACKET_COARSE_FRAMES = 720; // ~61.4 s of 24 kHz audio (720 * 2048 samples)

/** Parse and strictly validate a SNAC token packet JSON string before passing to ONNX decode. */
export function parseTokensJson(rawText) {
  let obj;
  try {
    obj = typeof rawText === "string" ? JSON.parse(rawText) : rawText;
  } catch (err) {
    throw new Error(`Invalid JSON packet: ${err?.message || err}`);
  }
  if (!obj || typeof obj !== "object") {
    throw new Error("Token packet must be a JSON object.");
  }
  const src = obj.tiers && typeof obj.tiers === "object" ? obj.tiers : obj;
  const raw0 = src.coarse ?? (Array.isArray(obj.codes) ? obj.codes[0] : null);
  const raw1 = src.mid ?? (Array.isArray(obj.codes) ? obj.codes[1] : null);
  const raw2 = src.fine ?? (Array.isArray(obj.codes) ? obj.codes[2] : null);
  if (!Array.isArray(raw0) || !Array.isArray(raw1) || !Array.isArray(raw2)) {
    throw new Error("Token packet must contain arrays for tiers.coarse, tiers.mid, and tiers.fine.");
  }
  if (raw0.length === 0) {
    throw new Error("Token packet tiers cannot be empty.");
  }
  if (raw0.length > MAX_PACKET_COARSE_FRAMES) {
    throw new Error(
      `Token packet exceeds max length (${raw0.length} coarse frames > limit ${MAX_PACKET_COARSE_FRAMES}).`,
    );
  }
  if (raw1.length !== raw0.length * 2 || raw2.length !== raw0.length * 4) {
    throw new Error(
      `Invalid multi-scale tier lengths [${raw0.length}, ${raw1.length}, ${raw2.length}]: expected 1 : 2 : 4 ratio ([${raw0.length}, ${raw0.length * 2}, ${raw0.length * 4}]).`,
    );
  }
  const validateArr = (arr, name) => {
    const out = new Int32Array(arr.length);
    for (let i = 0; i < arr.length; i++) {
      const raw = arr[i];
      if (typeof raw !== "number" || !Number.isInteger(raw) || raw < 0 || raw >= CODEBOOK_SIZE) {
        throw new Error(
          `Token ${name}[${i}] = ${JSON.stringify(raw)} is not a valid integer in [0, ${CODEBOOK_SIZE - 1}].`,
        );
      }
      out[i] = raw;
    }
    return out;
  };
  const codes = [validateArr(raw0, "coarse"), validateArr(raw1, "mid"), validateArr(raw2, "fine")];
  const paddedSamples = codes[0].length * FRAME_HOP;
  const rawSamples = Number(obj.inputSamples);
  const inputSamples =
    Number.isFinite(rawSamples) && rawSamples > 0 && rawSamples <= paddedSamples
      ? Math.round(rawSamples)
      : paddedSamples;
  return {
    codes,
    inputSamples,
    durationSec: inputSamples / SAMPLE_RATE,
    label: typeof obj.label === "string" ? obj.label : "Imported token packet",
  };
}

/** Normalize English text into lowercase word arrays for Word Error Rate (WER) comparison. */
export function normalizeWords(text) {
  return String(text ?? "")
    .toLowerCase()
    .replace(/['’]/g, "")
    .replace(/[^a-z0-9\s]+/g, " ")
    .trim()
    .split(/\s+/)
    .filter(Boolean);
}

/**
 * Compute exact Word Error Rate (WER), match %, edit counts, and word-level alignment ops
 * (`eq`, `sub`, `del`, `ins`) for the Multi-model Codec -> ASR Intelligibility Benchmark.
 */
export function computeWer(referenceText, hypothesisText) {
  const ref = normalizeWords(referenceText);
  const hyp = normalizeWords(hypothesisText);
  const n = ref.length;
  const m = hyp.length;

  const dp = Array.from({ length: n + 1 }, () => new Uint32Array(m + 1));
  for (let i = 0; i <= n; i++) dp[i][0] = i;
  for (let j = 0; j <= m; j++) dp[0][j] = j;

  for (let i = 1; i <= n; i++) {
    for (let j = 1; j <= m; j++) {
      if (ref[i - 1] === hyp[j - 1]) {
        dp[i][j] = dp[i - 1][j - 1];
      } else {
        dp[i][j] = 1 + Math.min(dp[i - 1][j - 1], dp[i - 1][j], dp[i][j - 1]);
      }
    }
  }

  const ops = [];
  let i = n;
  let j = m;
  let subs = 0;
  let dels = 0;
  let ins = 0;
  let matches = 0;

  while (i > 0 || j > 0) {
    if (i > 0 && j > 0 && ref[i - 1] === hyp[j - 1] && dp[i][j] === dp[i - 1][j - 1]) {
      ops.push({ type: "eq", ref: ref[i - 1], hyp: hyp[j - 1] });
      matches++;
      i--;
      j--;
    } else if (i > 0 && j > 0 && dp[i][j] === dp[i - 1][j - 1] + 1) {
      ops.push({ type: "sub", ref: ref[i - 1], hyp: hyp[j - 1] });
      subs++;
      i--;
      j--;
    } else if (i > 0 && dp[i][j] === dp[i - 1][j] + 1) {
      ops.push({ type: "del", ref: ref[i - 1], hyp: "" });
      dels++;
      i--;
    } else {
      ops.push({ type: "ins", ref: "", hyp: hyp[j - 1] });
      ins++;
      j--;
    }
  }
  ops.reverse();

  const edits = dp[n][m];
  const wer = n > 0 ? edits / n : m > 0 ? 1 : 0;
  const matchPct = n > 0 ? Math.max(0, Math.round((1 - wer) * 1000) / 10) : m === 0 ? 100 : 0;

  return {
    wer: Math.round(wer * 10000) / 10000,
    matchPct,
    edits,
    matches,
    subs,
    dels,
    ins,
    refWords: n,
    hypWords: m,
    ops,
  };
}
