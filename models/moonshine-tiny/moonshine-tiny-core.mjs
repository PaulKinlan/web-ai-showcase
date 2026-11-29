// Pure, zero-DOM core utilities for Moonshine Tiny ASR (UsefulSensors/moonshine-tiny).
// Shared across the Web Worker, all 5 ladder routes, and Node unit tests.
//
// Grounding:
//   Upstream HF ID : UsefulSensors/moonshine-tiny (MIT, 27.1M parameters)
//   ONNX HF ID     : onnx-community/moonshine-tiny-ONNX (q8 WASM)
//   Exact q8 bytes : 28,180,947 B (encoder_model_quantized.onnx 7,937,661 +
//                    decoder_model_merged_quantized.onnx 20,243,286) = 28.18 MB decimal
//   Stage 2 (MM)   : nationaldesignstudio/rampart (CC-BY-4.0, q4 WASM, 14,693,379 B = 14.69 MB)

export const UPSTREAM_HF_ID = "UsefulSensors/moonshine-tiny";
export const ONNX_MODEL_ID = "onnx-community/moonshine-tiny-ONNX";
export const MODEL_LICENSE = "MIT";
export const MODEL_DTYPE = "q8";
export const MODEL_SIZE_BYTES = 28_180_947;
export const MODEL_SIZE_MB = 28.2; // 28.18 MB decimal (10^6 bytes)
export const MODEL_PARAMS = "27.1M";
export const SAMPLE_RATE = 16000;
export const MAX_CLIP_SECONDS = 30;
export const WHISPER_PAD_SECONDS = 30;

export const RAMPART_MODEL_ID = "nationaldesignstudio/rampart";
export const RAMPART_DTYPE = "q4";
export const RAMPART_SIZE_BYTES = 14_693_379;
export const RAMPART_SIZE_MB = 14.7; // 14.69 MB decimal
export const COMBINED_SIZE_MB = 42.9; // 28.18 + 14.69 = 42.87 -> 42.9 MB

export const SCALING_DURATIONS = Object.freeze([2, 4, 6, 8, 11]);

// Strictly reuse already-ledgered WAV assets in the repo (never bundle new audio files).
export const PRESET_CLIPS = Object.freeze([
  {
    id: "jfk",
    label: "JFK inaugural (11.0 s · Public domain)",
    shortLabel: "JFK inaugural (11.0 s)",
    url: "/web-ai-showcase/models/whisper-speech-to-text/jfk.wav",
    sliceSec: null,
    durationHint: 11.0,
    attribution:
      "John F. Kennedy inaugural address (20 Jan 1961, public domain U.S. government work)",
    reference:
      "And so, my fellow Americans: ask not what your country can do for you, ask what you can do for your country.",
  },
  {
    id: "libri",
    label: "LibriSpeech Robin Hood (4.9 s · CC BY 4.0)",
    shortLabel: "LibriSpeech (4.9 s)",
    url: "/web-ai-showcase/models/whisper-speech-to-text/libri-61-70968-0000-16k-mono.wav",
    sliceSec: null,
    durationHint: 4.91,
    attribution:
      "LibriSpeech test-clean 61-70968-0000 (Paul-Gabriel Wiener; Panayotov et al., OpenSLR SLR12, CC BY 4.0)",
    reference:
      "He began a confused complaint against the wizard, who had vanished behind the curtain on the left.",
  },
  {
    id: "jfk-short",
    label: "JFK short command slice (2.5 s)",
    shortLabel: "JFK slice (2.5 s)",
    url: "/web-ai-showcase/models/whisper-speech-to-text/jfk.wav",
    sliceSec: 2.5,
    durationHint: 2.5,
    attribution: "Client-side 2.5 s slice of JFK inaugural address (public domain)",
    reference: "And so, my fellow Americans",
  },
  {
    id: "libri-short",
    label: "LibriSpeech short clause (2.2 s)",
    shortLabel: "LibriSpeech slice (2.2 s)",
    url: "/web-ai-showcase/models/whisper-speech-to-text/libri-61-70968-0000-16k-mono.wav",
    sliceSec: 2.2,
    durationHint: 2.2,
    attribution: "Client-side 2.2 s slice of LibriSpeech 61-70968-0000 (CC BY 4.0)",
    reference: "He began a confused complaint against",
  },
]);

export const PERTURBATION_PRESETS = Object.freeze([
  {
    id: "clean",
    label: "Clean baseline (no perturbation)",
    kind: "clean",
    param: null,
    description: "Unmodified 16 kHz mono PCM baseline.",
  },
  {
    id: "snr20",
    label: "Room noise (SNR 20 dB)",
    kind: "noise",
    param: 20,
    description: "Mild additive white Gaussian noise calibrated to 20 dB SNR.",
  },
  {
    id: "snr10",
    label: "Busy cafe (SNR 10 dB)",
    kind: "noise",
    param: 10,
    description: "Moderate additive white Gaussian noise calibrated to 10 dB SNR.",
  },
  {
    id: "snr5",
    label: "Heavy static (SNR 5 dB)",
    kind: "noise",
    param: 5,
    description: "Harsh additive white Gaussian noise calibrated to 5 dB SNR.",
  },
  {
    id: "bandpass",
    label: "Telephone bandpass (300–3400 Hz)",
    kind: "bandpass",
    param: { lowHz: 300, highHz: 3400 },
    description: "Cascaded 2nd-order high-pass (300 Hz) + low-pass (3400 Hz) narrowband filter.",
  },
  {
    id: "slow",
    label: "Slow speech (0.85× speed)",
    kind: "speed",
    param: 0.85,
    description: "Time-stretched 0.85× playback (pitch-coupled resampling).",
  },
  {
    id: "fast",
    label: "Fast speech (1.25× speed)",
    kind: "speed",
    param: 1.25,
    description: "Time-compressed 1.25× playback (pitch-coupled resampling).",
  },
]);

/** Count genuine non-finite values in any numeric typed array or iterable. */
export function countNonFiniteSamples(samples) {
  if (!samples || typeof samples.length !== "number") return 0;
  let bad = 0;
  for (let i = 0; i < samples.length; i++) {
    if (!Number.isFinite(samples[i])) bad += 1;
  }
  return bad;
}

/** Sanitize a PCM array to finite Float32Array in [-1, 1], returning { pcm, nonFiniteCount }. */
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

/** Linear-interpolation resampler for mono Float32Array PCM. */
export function resampleLinear(pcm, fromRate, toRate = SAMPLE_RATE) {
  const srcRate = Number(fromRate);
  const dstRate = Number(toRate);
  if (!Number.isFinite(srcRate) || srcRate <= 0) {
    throw new Error(`Invalid source sample rate: ${fromRate}`);
  }
  if (!Number.isFinite(dstRate) || dstRate <= 0) {
    throw new Error(`Invalid target sample rate: ${toRate}`);
  }
  if (!pcm || !pcm.length) return new Float32Array(0);
  if (srcRate === dstRate) {
    return pcm instanceof Float32Array ? pcm.slice() : Float32Array.from(pcm);
  }
  const ratio = srcRate / dstRate;
  const outLen = Math.max(1, Math.round(pcm.length / ratio));
  const out = new Float32Array(outLen);
  const last = pcm.length - 1;
  for (let i = 0; i < outLen; i++) {
    const pos = i * ratio;
    const idx = Math.floor(pos);
    const frac = pos - idx;
    const s0 = idx <= last ? (Number.isFinite(pcm[idx]) ? pcm[idx] : 0) : 0;
    const s1 = idx + 1 <= last ? (Number.isFinite(pcm[idx + 1]) ? pcm[idx + 1] : 0) : s0;
    out[i] = s0 + (s1 - s0) * frac;
  }
  return out;
}

/**
 * Parse a RIFF/WAVE ArrayBuffer (8/16/24/32-bit integer PCM or 32-bit IEEE float, any channel count
 * or sample rate) into 16 kHz mono Float32Array PCM. Throws on non-WAV or compressed formats so
 * callers can cleanly fall back to AudioContext.decodeAudioData().
 */
export function parseWavToMono16k(arrayBuffer) {
  if (!arrayBuffer || arrayBuffer.byteLength < 44) {
    throw new Error("Audio buffer is too small to be a valid WAV file.");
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
    throw new Error("Not a RIFF/WAVE file.");
  }

  let audioFormat = 0;
  let numChannels = 0;
  let sampleRate = 0;
  let bitsPerSample = 0;
  let dataOffset = -1;
  let dataSize = 0;
  let foundFmt = false;

  let offset = 12;
  while (offset + 8 <= dv.byteLength) {
    const chunkId = tag(offset);
    const chunkSize = dv.getUint32(offset + 4, true);
    const payloadStart = offset + 8;
    const available = Math.max(0, dv.byteLength - payloadStart);
    const boundedSize = Math.min(chunkSize, available);

    if (chunkId === "fmt " && boundedSize >= 16) {
      foundFmt = true;
      audioFormat = dv.getUint16(payloadStart, true);
      numChannels = dv.getUint16(payloadStart + 2, true);
      sampleRate = dv.getUint32(payloadStart + 4, true);
      bitsPerSample = dv.getUint16(payloadStart + 14, true);
      if (audioFormat === 0xfffe && boundedSize >= 40) {
        // WAVE_FORMAT_EXTENSIBLE: check subformat Data1 (1 = PCM, 3 = IEEE float)
        audioFormat = dv.getUint16(payloadStart + 24, true);
      }
    } else if (chunkId === "data") {
      dataOffset = payloadStart;
      dataSize = boundedSize;
      break;
    }

    const padded = chunkSize + (chunkSize & 1);
    offset = payloadStart + padded;
  }

  if (!foundFmt || dataOffset < 0) {
    throw new Error("WAV header is missing required fmt or data chunks.");
  }
  if (numChannels < 1 || numChannels > 16 || sampleRate <= 0) {
    throw new Error(`Invalid WAV stream parameters (${numChannels} ch, ${sampleRate} Hz).`);
  }

  const isPcm = audioFormat === 1;
  const isFloat = audioFormat === 3;
  if (!isPcm && !isFloat) {
    throw new Error(
      `Compressed WAV format (${audioFormat}) requires browser AudioContext fallback.`,
    );
  }
  if (isPcm && ![8, 16, 24, 32].includes(bitsPerSample)) {
    throw new Error(`Unsupported WAV PCM bit depth: ${bitsPerSample}-bit.`);
  }
  if (isFloat && bitsPerSample !== 32) {
    throw new Error(`Unsupported WAV IEEE float bit depth: ${bitsPerSample}-bit.`);
  }

  const bytesPerSample = bitsPerSample / 8;
  const frameBytes = bytesPerSample * numChannels;
  const frameCount = Math.floor(dataSize / frameBytes);
  if (frameCount <= 0) {
    return new Float32Array(0);
  }

  const mono = new Float32Array(frameCount);
  for (let f = 0; f < frameCount; f++) {
    let acc = 0;
    const frameBase = dataOffset + f * frameBytes;
    for (let ch = 0; ch < numChannels; ch++) {
      const p = frameBase + ch * bytesPerSample;
      let sample = 0;
      if (isFloat) {
        sample = dv.getFloat32(p, true);
      } else if (bitsPerSample === 8) {
        sample = (dv.getUint8(p) - 128) / 128;
      } else if (bitsPerSample === 16) {
        sample = dv.getInt16(p, true) / 32768;
      } else if (bitsPerSample === 24) {
        const b0 = dv.getUint8(p);
        const b1 = dv.getUint8(p + 1);
        const b2 = dv.getUint8(p + 2);
        let val = b0 | (b1 << 8) | (b2 << 16);
        if (val & 0x800000) val |= ~0xffffff;
        sample = val / 8388608;
      } else if (bitsPerSample === 32) {
        sample = dv.getInt32(p, true) / 2147483648;
      }
      acc += Number.isFinite(sample) ? sample : 0;
    }
    mono[f] = acc / numChannels;
  }

  const resampled = resampleLinear(mono, sampleRate, SAMPLE_RATE);
  return sanitizePcm(resampled).pcm;
}

/** Encode mono PCM Float32Array as a standard 16-bit PCM RIFF/WAVE ArrayBuffer. */
export function encodeMonoWav(pcm, sampleRate = SAMPLE_RATE) {
  const { pcm: clean } = sanitizePcm(pcm);
  const dataLen = clean.length * 2;
  const buf = new ArrayBuffer(44 + dataLen);
  const dv = new DataView(buf);
  const writeStr = (off, str) => {
    for (let i = 0; i < str.length; i++) dv.setUint8(off + i, str.charCodeAt(i));
  };

  writeStr(0, "RIFF");
  dv.setUint32(4, 36 + dataLen, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  dv.setUint32(16, 16, true);
  dv.setUint16(20, 1, true); // PCM
  dv.setUint16(22, 1, true); // mono
  dv.setUint32(24, sampleRate, true);
  dv.setUint32(28, sampleRate * 2, true);
  dv.setUint16(32, 2, true);
  dv.setUint16(34, 16, true);
  writeStr(36, "data");
  dv.setUint32(40, dataLen, true);

  for (let i = 0; i < clean.length; i++) {
    const s = Math.max(-1, Math.min(1, clean[i]));
    dv.setInt16(44 + i * 2, s < 0 ? Math.round(s * 32768) : Math.round(s * 32767), true);
  }
  return buf;
}

/** Compute real time-domain audio summary stats. */
export function computeAudioStats(pcm, sampleRate = SAMPLE_RATE) {
  if (!pcm || !pcm.length) {
    return {
      sampleCount: 0,
      durationSec: 0,
      rms: 0,
      peak: 0,
      zeroCrossings: 0,
      nonFiniteSamples: 0,
      allFinite: true,
    };
  }
  let sumSq = 0;
  let peak = 0;
  let zeroCrossings = 0;
  let nonFiniteSamples = 0;
  let prev = Number.isFinite(pcm[0]) ? pcm[0] : 0;

  for (let i = 0; i < pcm.length; i++) {
    const v = pcm[i];
    if (!Number.isFinite(v)) {
      nonFiniteSamples += 1;
      continue;
    }
    sumSq += v * v;
    const av = Math.abs(v);
    if (av > peak) peak = av;
    if (i > 0 && ((prev < 0 && v >= 0) || (prev >= 0 && v < 0))) {
      zeroCrossings += 1;
    }
    prev = v;
  }

  return {
    sampleCount: pcm.length,
    durationSec: pcm.length / sampleRate,
    rms: Math.sqrt(sumSq / pcm.length),
    peak,
    zeroCrossings,
    nonFiniteSamples,
    allFinite: nonFiniteSamples === 0,
  };
}

/** Downsample PCM into peak & RMS bins for crisp canvas waveform rendering. */
export function computeWaveformBins(pcm, numBins = 96) {
  const bins = Math.max(8, Math.floor(Number(numBins) || 96));
  const peaks = new Float32Array(bins);
  const rmsBins = new Float32Array(bins);
  if (!pcm || !pcm.length) return { peaks, rmsBins, maxPeak: 0 };

  let maxPeak = 0;
  const step = pcm.length / bins;
  for (let b = 0; b < bins; b++) {
    const start = Math.floor(b * step);
    const end = Math.max(start + 1, Math.min(pcm.length, Math.floor((b + 1) * step)));
    let p = 0;
    let sq = 0;
    for (let i = start; i < end; i++) {
      const v = Number.isFinite(pcm[i]) ? pcm[i] : 0;
      const av = Math.abs(v);
      if (av > p) p = av;
      sq += v * v;
    }
    peaks[b] = p;
    rmsBins[b] = Math.sqrt(sq / Math.max(1, end - start));
    if (p > maxPeak) maxPeak = p;
  }
  return { peaks, rmsBins, maxPeak };
}

/** Slice a sub-clip prefix up to `durationSec` seconds. */
export function sliceDurationSec(pcm, durationSec, sampleRate = SAMPLE_RATE) {
  if (!pcm || !pcm.length) return new Float32Array(0);
  const targetSamples = Math.max(
    Math.round(0.25 * sampleRate),
    Math.min(pcm.length, Math.round(Number(durationSec) * sampleRate)),
  );
  return pcm.slice(0, targetSamples);
}

/** Compare variable-length Moonshine Tiny audio span vs Whisper's fixed 30 s zero-padded window. */
export function estimateWhisperPadComparison(durationSec) {
  const actualSec = Math.max(0.05, Number(durationSec) || 0.05);
  const whisperWindowSec = Math.max(actualSec, WHISPER_PAD_SECONDS);
  const padSeconds = Math.max(0, WHISPER_PAD_SECONDS - actualSec);
  const padRatio = whisperWindowSec / actualSec;
  const wastedFraction = padSeconds / whisperWindowSec;
  return {
    actualSec,
    whisperWindowSec,
    padSeconds,
    padRatio,
    wastedFraction,
  };
}

/** Fit ordinary least-squares linear scaling (ms = slope * durationSec + intercept). */
export function computeLinearScalingStats(points) {
  const valid = (Array.isArray(points) ? points : []).filter(
    (p) => Number.isFinite(p?.durationSec) && Number.isFinite(p?.ms),
  );
  if (valid.length === 0) {
    return { count: 0, slopeMsPerSec: 0, interceptMs: 0, rSquared: 0, minMs: 0, maxMs: 0 };
  }
  if (valid.length === 1) {
    return {
      count: 1,
      slopeMsPerSec: 0,
      interceptMs: valid[0].ms,
      rSquared: 1,
      minMs: valid[0].ms,
      maxMs: valid[0].ms,
    };
  }

  let sumX = 0;
  let sumY = 0;
  let minMs = Infinity;
  let maxMs = -Infinity;
  for (const p of valid) {
    sumX += p.durationSec;
    sumY += p.ms;
    if (p.ms < minMs) minMs = p.ms;
    if (p.ms > maxMs) maxMs = p.ms;
  }
  const meanX = sumX / valid.length;
  const meanY = sumY / valid.length;

  let sxx = 0;
  let sxy = 0;
  let syy = 0;
  for (const p of valid) {
    const dx = p.durationSec - meanX;
    const dy = p.ms - meanY;
    sxx += dx * dx;
    sxy += dx * dy;
    syy += dy * dy;
  }
  const slopeMsPerSec = sxx > 1e-9 ? sxy / sxx : 0;
  const interceptMs = meanY - slopeMsPerSec * meanX;
  let ssRes = 0;
  for (const p of valid) {
    const pred = slopeMsPerSec * p.durationSec + interceptMs;
    const diff = p.ms - pred;
    ssRes += diff * diff;
  }
  const rSquared = syy > 1e-9 ? Math.max(0, Math.min(1, 1 - ssRes / syy)) : 1;
  return { count: valid.length, slopeMsPerSec, interceptMs, rSquared, minMs, maxMs };
}

/** Deterministic PRNG (Mulberry32) for reproducible DSP perturbations. */
function createSeededRng(seed = 1337) {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Add calibrated Box-Muller white Gaussian noise at exact target SNR (in dB). */
export function addGaussianNoiseAtSnr(pcm, snrDb = 10, seed = 1337) {
  const { pcm: clean } = sanitizePcm(pcm);
  if (!clean.length) return new Float32Array(0);

  let sigPower = 0;
  for (let i = 0; i < clean.length; i++) sigPower += clean[i] * clean[i];
  sigPower /= clean.length;
  if (sigPower <= 1e-12) return clean.slice();

  const targetNoisePower = sigPower / Math.pow(10, Number(snrDb) / 10);
  const rand = createSeededRng(seed);
  const rawNoise = new Float32Array(clean.length);
  let rawNoisePower = 0;

  for (let i = 0; i < clean.length; i += 2) {
    const u1 = Math.max(1e-7, rand());
    const u2 = rand();
    const r = Math.sqrt(-2 * Math.log(u1));
    const theta = 2 * Math.PI * u2;
    const n0 = r * Math.cos(theta);
    const n1 = r * Math.sin(theta);
    rawNoise[i] = n0;
    rawNoisePower += n0 * n0;
    if (i + 1 < clean.length) {
      rawNoise[i + 1] = n1;
      rawNoisePower += n1 * n1;
    }
  }
  rawNoisePower /= clean.length;
  const scale = Math.sqrt(targetNoisePower / Math.max(1e-12, rawNoisePower));

  const out = new Float32Array(clean.length);
  for (let i = 0; i < clean.length; i++) {
    const v = clean[i] + rawNoise[i] * scale;
    out[i] = v > 1 ? 1 : v < -1 ? -1 : v;
  }
  return out;
}

/** Apply a 2nd-order Butterworth biquad filter (type: "highpass" | "lowpass"). */
function applyBiquad(pcm, type, cutoffHz, sampleRate = SAMPLE_RATE, q = Math.SQRT1_2) {
  const omega = (2 * Math.PI * Math.max(10, Math.min(sampleRate * 0.45, cutoffHz))) / sampleRate;
  const sinW = Math.sin(omega);
  const cosW = Math.cos(omega);
  const alpha = sinW / (2 * q);

  let b0 = 0;
  let b1 = 0;
  let b2 = 0;
  if (type === "highpass") {
    b0 = (1 + cosW) / 2;
    b1 = -(1 + cosW);
    b2 = (1 + cosW) / 2;
  } else {
    b0 = (1 - cosW) / 2;
    b1 = 1 - cosW;
    b2 = (1 - cosW) / 2;
  }
  const a0 = 1 + alpha;
  const a1 = -2 * cosW;
  const a2 = 1 - alpha;

  const nb0 = b0 / a0;
  const nb1 = b1 / a0;
  const nb2 = b2 / a0;
  const na1 = a1 / a0;
  const na2 = a2 / a0;

  const out = new Float32Array(pcm.length);
  let x1 = 0;
  let x2 = 0;
  let y1 = 0;
  let y2 = 0;
  for (let i = 0; i < pcm.length; i++) {
    const x0 = Number.isFinite(pcm[i]) ? pcm[i] : 0;
    const y0 = nb0 * x0 + nb1 * x1 + nb2 * x2 - na1 * y1 - na2 * y2;
    x2 = x1;
    x1 = x0;
    y2 = y1;
    y1 = y0;
    out[i] = y0 > 1 ? 1 : y0 < -1 ? -1 : y0;
  }
  return out;
}

/** Telephone-band narrowband filter (cascaded 300 Hz high-pass + 3400 Hz low-pass). */
export function applyBandpassFilter(pcm, lowHz = 300, highHz = 3400, sampleRate = SAMPLE_RATE) {
  const { pcm: clean } = sanitizePcm(pcm);
  if (!clean.length) return new Float32Array(0);
  const hp = applyBiquad(clean, "highpass", lowHz, sampleRate);
  return applyBiquad(hp, "lowpass", highHz, sampleRate);
}

/** Resample PCM playback speed (`factor > 1` -> faster/shorter; `factor < 1` -> slower/longer). */
export function resampleSpeed(pcm, factor = 1.0) {
  const speed = Number(factor);
  if (!Number.isFinite(speed) || speed <= 0) {
    throw new Error(`Invalid speed factor: ${factor}`);
  }
  const { pcm: clean } = sanitizePcm(pcm);
  if (!clean.length || Math.abs(speed - 1) < 1e-6) return clean.slice();
  const outLen = Math.max(1, Math.round(clean.length / speed));
  const out = new Float32Array(outLen);
  const last = clean.length - 1;
  for (let i = 0; i < outLen; i++) {
    const pos = i * speed;
    const idx = Math.floor(pos);
    const frac = pos - idx;
    const s0 = idx <= last ? clean[idx] : 0;
    const s1 = idx + 1 <= last ? clean[idx + 1] : s0;
    out[i] = s0 + (s1 - s0) * frac;
  }
  return out;
}

/** Apply a named perturbation preset from PERTURBATION_PRESETS to clean 16 kHz mono PCM. */
export function applyPerturbation(pcm, presetId) {
  const preset = PERTURBATION_PRESETS.find((p) => p.id === presetId) || PERTURBATION_PRESETS[0];
  if (preset.kind === "noise") return addGaussianNoiseAtSnr(pcm, preset.param, 1337);
  if (preset.kind === "bandpass") {
    return applyBandpassFilter(pcm, preset.param.lowHz, preset.param.highHz);
  }
  if (preset.kind === "speed") return resampleSpeed(pcm, preset.param);
  return sanitizePcm(pcm).pcm;
}

/** Normalize text into lowercase alphanumeric/apostrophe words for standard WER calculation. */
export function normalizeWordsForWer(text) {
  const clean = String(text ?? "")
    .toLowerCase()
    .replace(/[\u2018\u2019]/g, "'")
    .replace(/[^a-z0-9'\s]/g, " ")
    .replace(/\s+/g, " ")
    .trim();
  return clean ? clean.split(" ") : [];
}

/**
 * Compute Word Error Rate (WER) and optimal Levenshtein word-level diff ops
 * between a reference transcript and a hypothesis transcript.
 */
export function computeWerAndDiff(referenceText, hypothesisText) {
  const ref = normalizeWordsForWer(referenceText);
  const hyp = normalizeWordsForWer(hypothesisText);
  const m = ref.length;
  const n = hyp.length;

  const dp = Array.from({ length: m + 1 }, () => new Int32Array(n + 1));
  const bt = Array.from({ length: m + 1 }, () => new Uint8Array(n + 1));
  // bt codes: 0 = equal, 1 = sub, 2 = del (ref only), 3 = ins (hyp only)
  for (let i = 1; i <= m; i++) {
    dp[i][0] = i;
    bt[i][0] = 2;
  }
  for (let j = 1; j <= n; j++) {
    dp[0][j] = j;
    bt[0][j] = 3;
  }

  for (let i = 1; i <= m; i++) {
    for (let j = 1; j <= n; j++) {
      if (ref[i - 1] === hyp[j - 1]) {
        dp[i][j] = dp[i - 1][j - 1];
        bt[i][j] = 0;
      } else {
        const subCost = dp[i - 1][j - 1] + 1;
        const delCost = dp[i - 1][j] + 1;
        const insCost = dp[i][j - 1] + 1;
        if (subCost <= delCost && subCost <= insCost) {
          dp[i][j] = subCost;
          bt[i][j] = 1;
        } else if (delCost <= insCost) {
          dp[i][j] = delCost;
          bt[i][j] = 2;
        } else {
          dp[i][j] = insCost;
          bt[i][j] = 3;
        }
      }
    }
  }

  const ops = [];
  let i = m;
  let j = n;
  let substitutions = 0;
  let deletions = 0;
  let insertions = 0;
  while (i > 0 || j > 0) {
    const code = bt[i][j];
    if (i > 0 && j > 0 && code === 0) {
      ops.push({ kind: "equal", ref: ref[i - 1], hyp: hyp[j - 1] });
      i -= 1;
      j -= 1;
    } else if (i > 0 && j > 0 && code === 1) {
      ops.push({ kind: "sub", ref: ref[i - 1], hyp: hyp[j - 1] });
      substitutions += 1;
      i -= 1;
      j -= 1;
    } else if (i > 0 && (j === 0 || code === 2)) {
      ops.push({ kind: "del", ref: ref[i - 1], hyp: null });
      deletions += 1;
      i -= 1;
    } else {
      ops.push({ kind: "ins", ref: null, hyp: hyp[j - 1] });
      insertions += 1;
      j -= 1;
    }
  }
  ops.reverse();

  const distance = dp[m][n];
  const wer = m > 0 ? distance / m : n > 0 ? 1 : 0;
  return {
    wer,
    accuracy: Math.max(0, 1 - wer),
    distance,
    substitutions,
    deletions,
    insertions,
    refCount: m,
    hypCount: n,
    ops,
  };
}

/**
 * Formula-safe RFC 4180 CSV cell escaping (OWASP CSV injection protection).
 * Prefixes `'` whenever a cell matches `/^[\t\r\n ]*[=+\-@\t\r]/`, then quotes if needed.
 */
export function escapeCsvCell(value) {
  let s = String(value ?? "").replace(/\r\n/g, "\n");
  if (/^[\t\r\n ]*[=+\-@\t\r]/.test(s)) {
    s = `'${s}`;
  }
  if (/[",\r\n]/.test(s)) {
    return `"${s.replace(/"/g, '""')}"`;
  }
  return s;
}

/** Format rows into formula-safe RFC 4180 CSV; always emits explicit headers even on 0 rows. */
export function formatCsvRows(rows, headers) {
  const cols = Array.isArray(headers) ? headers : [];
  const lines = [];
  if (cols.length) {
    lines.push(cols.map((h) => escapeCsvCell(h)).join(","));
  }
  for (const row of rows || []) {
    lines.push(cols.map((h) => escapeCsvCell(row?.[h] ?? "")).join(","));
  }
  return lines.join("\r\n") + (lines.length ? "\r\n" : "");
}

/** Sanitize transcript text for subtitle / Markdown export (strips control chars & arrow sequences). */
export function sanitizeExportText(
  text,
  { collapseBlankLines = false, flattenNewlines = false } = {},
) {
  let out = String(text ?? "")
    .replace(/[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]/g, "")
    .replace(/\r\n?/g, "\n")
    .replace(/-{2,}>/g, "->");
  if (collapseBlankLines) {
    out = out.replace(/\n[ \t]*\n+/g, "\n");
  }
  if (flattenNewlines) {
    out = out.replace(/[\r\n]+/g, " ").replace(/\s+/g, " ");
  }
  return out.trim();
}

function escapeVttBody(text) {
  return sanitizeExportText(text, { collapseBlankLines: true })
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");
}

function escapeMarkdownField(text) {
  return sanitizeExportText(text, { flattenNewlines: true }).replace(/\|/g, "\\|");
}

function formatCueTime(sec, sep = ",") {
  const totalMs = Math.max(0, Math.round((Number(sec) || 0) * 1000));
  const hrs = Math.floor(totalMs / 3600000);
  const mins = Math.floor((totalMs % 3600000) / 60000);
  const secs = Math.floor((totalMs % 60000) / 1000);
  const ms = totalMs % 1000;
  return (
    String(hrs).padStart(2, "0") +
    ":" +
    String(mins).padStart(2, "0") +
    ":" +
    String(secs).padStart(2, "0") +
    sep +
    String(ms).padStart(3, "0")
  );
}

/** Format clip/batch items into sanitized SubRip (.srt) cues. */
export function formatSrt(items) {
  const cues = [];
  let cursor = 0;
  let idx = 1;
  for (const item of items || []) {
    const dur = Math.max(0.2, Number(item?.durationSec) || 1.0);
    const start = Number.isFinite(item?.startSec) ? item.startSec : cursor;
    const end = Number.isFinite(item?.endSec) ? item.endSec : start + dur;
    const body = sanitizeExportText(item?.text || "(no speech detected)", {
      collapseBlankLines: true,
    });
    cues.push(`${idx}\n${formatCueTime(start, ",")} --> ${formatCueTime(end, ",")}\n${body}`);
    cursor = end;
    idx += 1;
  }
  return cues.join("\n\n") + (cues.length ? "\n" : "");
}

/** Format clip/batch items into sanitized WebVTT (.vtt) cues. */
export function formatVtt(items) {
  const cues = ["WEBVTT"];
  let cursor = 0;
  for (const item of items || []) {
    const dur = Math.max(0.2, Number(item?.durationSec) || 1.0);
    const start = Number.isFinite(item?.startSec) ? item.startSec : cursor;
    const end = Number.isFinite(item?.endSec) ? item.endSec : start + dur;
    const body = escapeVttBody(item?.text || "(no speech detected)");
    cues.push(`${formatCueTime(start, ".")} --> ${formatCueTime(end, ".")}\n${body}`);
    cursor = end;
  }
  return cues.join("\n\n") + "\n";
}

/** Format clip/batch items into sanitized Markdown notes. */
export function formatMarkdown(items, meta = {}) {
  const lines = [
    `# ${escapeMarkdownField(meta.title || "Moonshine Tiny Transcript Export")}`,
    "",
    `- **Upstream model:** \`${UPSTREAM_HF_ID}\` (${MODEL_LICENSE})`,
    `- **ONNX artifact:** \`${ONNX_MODEL_ID}\` (${MODEL_DTYPE}, ${MODEL_SIZE_MB} MB WASM)`,
    "",
  ];
  let idx = 1;
  for (const item of items || []) {
    const label = escapeMarkdownField(item?.label || `Clip ${idx}`);
    const dur = Number(item?.durationSec || 0).toFixed(2);
    const ms = Number(item?.ms || 0);
    const text = escapeMarkdownField(item?.text || "(no speech detected)");
    lines.push(`## ${idx}. ${label} (${dur} s · ${ms} ms)`, "", text, "");
    idx += 1;
  }
  return lines.join("\n");
}

/** Serialize structured export JSON with upstreamModel key (safe under stage literal scans). */
export function formatJsonExport(payload) {
  return JSON.stringify(
    {
      upstreamModel: UPSTREAM_HF_ID,
      onnxModel: ONNX_MODEL_ID,
      license: MODEL_LICENSE,
      dtype: MODEL_DTYPE,
      ...payload,
    },
    null,
    2,
  );
}

/** Redact Rampart PII spans from a transcript using tag, block, or deterministic pseudonym mode. */
export function redactTranscript(text, spans = [], mode = "tag") {
  const src = String(text ?? "");
  const sorted = [...(Array.isArray(spans) ? spans : [])]
    .filter((s) => Number.isInteger(s?.start) && Number.isInteger(s?.end) && s.end > s.start)
    .sort((a, b) => a.start - b.start);

  const typeCounts = new Map();
  const valueMap = new Map();
  const replacements = [];
  let cursor = 0;
  let out = "";

  for (const sp of sorted) {
    if (sp.start < cursor) continue;
    out += src.slice(cursor, sp.start);
    const original = src.slice(sp.start, sp.end);
    const key = `${sp.type}::${original.toLowerCase()}`;
    let token = valueMap.get(key);
    if (!token) {
      const nextN = (typeCounts.get(sp.type) || 0) + 1;
      typeCounts.set(sp.type, nextN);
      if (mode === "block") {
        token = "█".repeat(Math.max(4, Math.min(18, original.length)));
      } else if (mode === "pseudonym") {
        token = `[REDACTED_${sp.type}_${nextN}]`;
      } else {
        token = `[${sp.type}_${nextN}]`;
      }
      valueMap.set(key, token);
    }
    out += token;
    replacements.push({
      type: sp.type,
      original,
      replacement: token,
      start: sp.start,
      end: sp.end,
      score: sp.score,
    });
    cursor = sp.end;
  }
  out += src.slice(cursor);
  return {
    redactedText: out,
    redactedCount: replacements.length,
    replacements,
  };
}
