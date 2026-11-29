// Pure, zero-DOM core utilities for Wav2Vec2-Base SUPERB Keyword Spotting
// (Xenova/wav2vec2-base-superb-ks / superb/wav2vec2-base-superb-ks).
// Shared across the Web Worker, all 5 ladder routes, and Node unit tests.
//
// Grounding (verified from HF ?blobs=true & config.json):
//   HF ONNX ID     : Xenova/wav2vec2-base-superb-ks (apache-2.0, q8 WASM)
//   Upstream HF ID : superb/wav2vec2-base-superb-ks (apache-2.0, Wav2Vec2-Base + weighted layer sum)
//   Exact q8 bytes : 95,885,969 B (onnx/model_quantized.onnx) = 95.89 MB decimal
//   12 Classes     : yes, no, up, down, left, right, on, off, stop, go, _unknown_, _silence_
//   Stage 2 (MM)   : Xenova/whisper-tiny.en (upstream openai/whisper-tiny.en, apache-2.0,
//                    40,852,295 B = 40.85 MB q8 WASM, combined 136.7 MB)

export const HF_MODEL_ID = "Xenova/wav2vec2-base-superb-ks";
export const UPSTREAM_HF_ID = "superb/wav2vec2-base-superb-ks";
export const MODEL_LICENSE = "apache-2.0";
export const MODEL_DTYPE = "q8";
export const MODEL_SIZE_BYTES = 95_885_969;
export const MODEL_SIZE_MB = 95.89;
export const MODEL_PARAMS = "94.6M";

export const SAMPLE_RATE = 16000;
export const CNN_RECEPTIVE_FIELD_SAMPLES = 400; // 25 ms @ 16 kHz (kernels 10,3,3,3,3,2,2)
export const CNN_HOP_SAMPLES = 320; // 20 ms @ 16 kHz (strides 5*2*2*2*2*2*2)
export const CNN_FRAME_RATE_HZ = SAMPLE_RATE / CNN_HOP_SAMPLES; // 50 Hz
export const NUM_TRANSFORMER_LAYERS = 12;
export const HIDDEN_SIZE = 768;
export const CLASSIFIER_PROJ_SIZE = 256;

export const COMMAND_LABELS = Object.freeze([
  "yes",
  "no",
  "up",
  "down",
  "left",
  "right",
  "on",
  "off",
  "stop",
  "go",
]);

export const SUPERB_KS_LABELS = Object.freeze([
  "yes",
  "no",
  "up",
  "down",
  "left",
  "right",
  "on",
  "off",
  "stop",
  "go",
  "_unknown_",
  "_silence_",
]);

export const WHISPER_MODEL_ID = "Xenova/whisper-tiny.en";
export const WHISPER_UPSTREAM_ID = "openai/whisper-tiny.en";
export const WHISPER_LICENSE = "apache-2.0";
export const WHISPER_DTYPE = "q8";
export const WHISPER_SIZE_BYTES = 40_852_295;
export const WHISPER_SIZE_MB = 40.85;
export const COMBINED_SIZE_MB = 136.7; // 95.89 + 40.85 = 136.74 -> 136.7 MB

export const WINDOW_SWEEP_DURATIONS = Object.freeze([0.3, 0.6, 1.0, 2.0]);

// Ledgered WAV fixtures + deterministic in-memory synthesized waveforms (no unledgered audio files).
export const PRESET_CLIPS = Object.freeze([
  {
    id: "jfk-1s",
    label: "JFK speech slice (1.0 s · Public domain)",
    shortLabel: "JFK slice (1.0 s)",
    kind: "wav",
    url: new URL("../whisper-speech-to-text/jfk.wav", import.meta.url).href,
    sliceSec: 1.0,
    durationHint: 1.0,
    attribution: "1.0 s slice of John F. Kennedy inaugural address (20 Jan 1961, public domain)",
    reference: "And so, my fellow",
  },
  {
    id: "jfk",
    label: "JFK inaugural (11.0 s · Public domain)",
    shortLabel: "JFK inaugural (11.0 s)",
    kind: "wav",
    url: new URL("../whisper-speech-to-text/jfk.wav", import.meta.url).href,
    sliceSec: null,
    durationHint: 11.0,
    attribution:
      "John F. Kennedy inaugural address (20 Jan 1961, public domain U.S. government work)",
    reference:
      "And so, my fellow Americans: ask not what your country can do for you, ask what you can do for your country.",
  },
  {
    id: "libri-1s",
    label: "LibriSpeech slice (1.0 s · CC BY 4.0)",
    shortLabel: "LibriSpeech (1.0 s)",
    kind: "wav",
    url:
      new URL("../whisper-speech-to-text/libri-61-70968-0000-16k-mono.wav", import.meta.url).href,
    sliceSec: 1.0,
    durationHint: 1.0,
    attribution:
      "1.0 s slice of LibriSpeech test-clean 61-70968-0000 (Paul-Gabriel Wiener, CC BY 4.0)",
    reference: "He began a confused",
  },
  {
    id: "libri",
    label: "LibriSpeech full (4.9 s · CC BY 4.0)",
    shortLabel: "LibriSpeech (4.9 s)",
    kind: "wav",
    url:
      new URL("../whisper-speech-to-text/libri-61-70968-0000-16k-mono.wav", import.meta.url).href,
    sliceSec: null,
    durationHint: 4.91,
    attribution:
      "LibriSpeech test-clean 61-70968-0000 (Paul-Gabriel Wiener; Panayotov et al., OpenSLR SLR12, CC BY 4.0)",
    reference:
      "He began a confused complaint against the wizard, who had vanished behind the curtain on the left.",
  },
  {
    id: "synth-formant",
    label: "Synthetic speech-band burst (1.0 s · JS PCM)",
    shortLabel: "Synthetic formant (1.0 s)",
    kind: "formant",
    url: null,
    sliceSec: null,
    durationHint: 1.0,
    attribution: "Deterministic in-memory Float32 formant + fricative synthesis (16 kHz mono)",
    reference: null,
  },
  {
    id: "synth-silence",
    label: "Synthetic digital silence (1.0 s · JS PCM)",
    shortLabel: "Digital silence (1.0 s)",
    kind: "silence",
    url: null,
    sliceSec: null,
    durationHint: 1.0,
    attribution: "Deterministic in-memory Float32 zero-amplitude PCM (16 kHz mono)",
    reference: null,
  },
]);

export const PERTURBATION_PRESETS = Object.freeze([
  {
    id: "clean",
    label: "Clean baseline",
    kind: "clean",
    param: null,
    isTrap: false,
    description: "Unmodified 16 kHz mono PCM baseline.",
  },
  {
    id: "snr10",
    label: "+10 dB white noise",
    kind: "noise",
    param: 10,
    isTrap: false,
    description: "Additive Box-Muller Gaussian white noise calibrated to +10 dB SNR.",
  },
  {
    id: "snr0",
    label: "0 dB heavy noise",
    kind: "noise",
    param: 0,
    isTrap: false,
    description:
      "Severe additive Gaussian white noise calibrated to 0 dB SNR (equal signal/noise power).",
  },
  {
    id: "bandpass",
    label: "Telephone (300–3400 Hz)",
    kind: "bandpass",
    param: { lowHz: 300, highHz: 3400 },
    isTrap: false,
    description: "Cascaded 2nd-order Butterworth 300 Hz high-pass + 3400 Hz low-pass filter.",
  },
  {
    id: "clip12",
    label: "+12 dB hard clipping",
    kind: "clip",
    param: 12,
    isTrap: false,
    description: "Overdriven +12 dB preamp gain saturated at [-1.0, +1.0].",
  },
  {
    id: "quiet",
    label: "Quiet (-18 dB)",
    kind: "gain",
    param: -18,
    isTrap: false,
    description: "Attenuated signal (-18 dB gain, ~12.6% amplitude) simulating a distant mic.",
  },
  {
    id: "slow",
    label: "0.85× slow stretch",
    kind: "speed",
    param: 0.85,
    isTrap: false,
    description: "Time-stretched 0.85× playback (pitch-coupled linear resampling).",
  },
  {
    id: "fast",
    label: "1.25× fast stretch",
    kind: "speed",
    param: 1.25,
    isTrap: false,
    description: "Time-compressed 1.25× playback (pitch-coupled linear resampling).",
  },
  {
    id: "silence",
    label: "Trap: -∞ digital silence (1.0 s)",
    kind: "silence",
    param: 1.0,
    isTrap: true,
    description: "Synthetic 1.0 s all-zero buffer probing the _silence_ class.",
  },
  {
    id: "tone",
    label: "Trap: -30 dB 440 Hz tone (1.0 s)",
    kind: "tone",
    param: { durationSec: 1.0, freqHz: 440, gainDb: -30 },
    isTrap: true,
    description: "Synthetic 1.0 s pure 440 Hz sine wave (-30 dB) probing _silence_ vs _unknown_.",
  },
]);

/** Count genuine non-finite values in any numeric array or iterable. */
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
 * callers fall back to AudioContext.decodeAudioData().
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
    const v = acc / numChannels;
    mono[f] = v > 1 ? 1 : v < -1 ? -1 : v;
  }

  return resampleLinear(mono, sampleRate, SAMPLE_RATE);
}

/** Encode mono Float32Array PCM into a standard 16-bit PCM RIFF/WAVE ArrayBuffer. */
export function encodeMonoWav(pcm, sampleRate = SAMPLE_RATE) {
  const { pcm: clean } = sanitizePcm(pcm);
  const sr = Math.max(8000, Math.round(Number(sampleRate) || SAMPLE_RATE));
  const dataBytes = clean.length * 2;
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
  dv.setUint16(20, 1, true);
  dv.setUint16(22, 1, true);
  dv.setUint32(24, sr, true);
  dv.setUint32(28, sr * 2, true);
  dv.setUint16(32, 2, true);
  dv.setUint16(34, 16, true);
  writeStr(36, "data");
  dv.setUint32(40, dataBytes, true);

  for (let i = 0; i < clean.length; i++) {
    const s = Math.max(-1, Math.min(1, clean[i]));
    dv.setInt16(44 + i * 2, s < 0 ? Math.round(s * 32768) : Math.round(s * 32767), true);
  }
  return buf;
}

/** Summarize PCM duration, RMS, peak, and finite-sample hygiene. */
export function computeAudioStats(pcm, sampleRate = SAMPLE_RATE) {
  const len = pcm?.length || 0;
  let sumSq = 0;
  let peak = 0;
  let nonFiniteSamples = 0;
  for (let i = 0; i < len; i++) {
    const v = pcm[i];
    if (!Number.isFinite(v)) {
      nonFiniteSamples += 1;
      continue;
    }
    const a = Math.abs(v);
    if (a > peak) peak = a;
    sumSq += v * v;
  }
  const finiteCount = Math.max(1, len - nonFiniteSamples);
  return {
    sampleCount: len,
    durationSec: len / sampleRate,
    rms: len ? Math.sqrt(sumSq / finiteCount) : 0,
    peak,
    nonFiniteSamples,
    allFinite: nonFiniteSamples === 0,
  };
}

/** Downsample PCM into peak amplitude bins for waveform Canvas 2D rendering. */
export function computeWaveformBins(pcm, numBins = 160) {
  const count = Math.max(16, Math.floor(Number(numBins) || 160));
  const peaks = new Float32Array(count);
  if (!pcm || !pcm.length) return { peaks, maxPeak: 0 };
  let maxPeak = 0;
  const step = pcm.length / count;
  for (let b = 0; b < count; b++) {
    const start = Math.floor(b * step);
    const end = Math.max(start + 1, Math.min(pcm.length, Math.floor((b + 1) * step)));
    let p = 0;
    for (let i = start; i < end; i++) {
      const v = Number.isFinite(pcm[i]) ? Math.abs(pcm[i]) : 0;
      if (v > p) p = v;
    }
    peaks[b] = p;
    if (p > maxPeak) maxPeak = p;
  }
  return { peaks, maxPeak };
}

/** Exact output frame count of Wav2Vec2's 7-layer CNN encoder (400-sample RF, 320-sample hop). */
export function estimateCnnFrames(sampleCount) {
  const n = Math.max(0, Math.floor(Number(sampleCount) || 0));
  if (n < CNN_RECEPTIVE_FIELD_SAMPLES) return 0;
  return Math.floor((n - CNN_RECEPTIVE_FIELD_SAMPLES) / CNN_HOP_SAMPLES) + 1;
}

/**
 * Compute per-frame (25 ms window, 20 ms / 320-sample hop) RMS energy & zero-crossing rate
 * matching Wav2Vec2's 50 Hz convolutional frame grid.
 */
export function computeCnnFrameEnvelope(pcm, sampleRate = SAMPLE_RATE) {
  const { pcm: clean, nonFiniteCount } = sanitizePcm(pcm);
  const frames = estimateCnnFrames(clean.length);
  if (frames === 0) {
    return {
      frames: 0,
      hopSamples: CNN_HOP_SAMPLES,
      windowSamples: CNN_RECEPTIVE_FIELD_SAMPLES,
      frameRateHz: sampleRate / CNN_HOP_SAMPLES,
      rms: new Float32Array(0),
      zcr: new Float32Array(0),
      maxRms: 0,
      nanCount: nonFiniteCount,
    };
  }
  const rms = new Float32Array(frames);
  const zcr = new Float32Array(frames);
  let maxRms = 0;
  for (let f = 0; f < frames; f++) {
    const off = f * CNN_HOP_SAMPLES;
    let sq = 0;
    let crossings = 0;
    let prev = clean[off];
    for (let k = 0; k < CNN_RECEPTIVE_FIELD_SAMPLES; k++) {
      const x = clean[off + k];
      sq += x * x;
      if (k > 0 && ((x >= 0 && prev < 0) || (x < 0 && prev >= 0))) crossings += 1;
      prev = x;
    }
    const r = Math.sqrt(sq / CNN_RECEPTIVE_FIELD_SAMPLES);
    rms[f] = r;
    zcr[f] = crossings / (CNN_RECEPTIVE_FIELD_SAMPLES - 1);
    if (r > maxRms) maxRms = r;
  }
  return {
    frames,
    hopSamples: CNN_HOP_SAMPLES,
    windowSamples: CNN_RECEPTIVE_FIELD_SAMPLES,
    frameRateHz: sampleRate / CNN_HOP_SAMPLES,
    rms,
    zcr,
    maxRms,
    nanCount: nonFiniteCount,
  };
}

/**
 * Extract a contiguous window from PCM for Basics cropping/padding sensitivity experiments.
 * Modes: "head" (from 0 s), "center" (middle), "tail" (final N s), "pad1s" (right-padded to 1.0 s).
 */
export function sliceWindowPcm(pcm, durationSec, mode = "head", sampleRate = SAMPLE_RATE) {
  const { pcm: clean } = sanitizePcm(pcm);
  const total = clean.length;
  if (!total) return { pcm: new Float32Array(0), startSec: 0, endSec: 0, paddedTo1s: false };
  const targetLen = Math.max(
    CNN_RECEPTIVE_FIELD_SAMPLES,
    Math.min(total, Math.round(Math.max(0.05, Number(durationSec) || 1.0) * sampleRate)),
  );
  let start = 0;
  if (mode === "center") {
    start = Math.max(0, Math.floor((total - targetLen) / 2));
  } else if (mode === "tail") {
    start = Math.max(0, total - targetLen);
  }
  const end = Math.min(total, start + targetLen);
  const slice = clean.slice(start, end);
  if (mode === "pad1s" && slice.length < sampleRate) {
    const padded = new Float32Array(sampleRate);
    padded.set(slice, 0);
    return {
      pcm: padded,
      startSec: start / sampleRate,
      endSec: end / sampleRate,
      activeSamples: slice.length,
      paddedTo1s: true,
    };
  }
  return {
    pcm: slice,
    startSec: start / sampleRate,
    endSec: end / sampleRate,
    activeSamples: slice.length,
    paddedTo1s: false,
  };
}

/** Slice PCM cleanly from 0 s to `durationSec`. */
export function sliceDurationSec(pcm, durationSec, sampleRate = SAMPLE_RATE) {
  return sliceWindowPcm(pcm, durationSec, "head", sampleRate).pcm;
}

/**
 * Normalize pipeline("audio-classification") output across all 12 SUPERB KS classes
 * and compute Shannon entropy, command mass, margin, and NaN count.
 */
export function normalizeKsScores(rawOutput) {
  const list = Array.isArray(rawOutput) ? rawOutput : rawOutput ? [rawOutput] : [];
  const byLabel = new Map();
  let nanCount = 0;

  for (const item of list) {
    const label = String(item?.label ?? "").trim();
    if (!label) continue;
    const rawScore = Number(item?.score);
    if (!Number.isFinite(rawScore)) {
      nanCount += 1;
      byLabel.set(label, 0);
    } else {
      byLabel.set(label, Math.max(0, Math.min(1, rawScore)));
    }
  }

  const allScores = SUPERB_KS_LABELS.map((label) => ({
    label,
    score: byLabel.get(label) ?? 0,
    isCommand: COMMAND_LABELS.includes(label),
  }));
  allScores.sort((a, b) => b.score - a.score);

  let entropyBits = 0;
  let commandMass = 0;
  for (const row of allScores) {
    if (row.score > 1e-12) entropyBits -= row.score * Math.log2(row.score);
    if (row.isCommand) commandMass += row.score;
  }
  const maxEntropyBits = Math.log2(SUPERB_KS_LABELS.length);
  const top = allScores[0] || { label: "_unknown_", score: 0, isCommand: false };
  const second = allScores[1] || { label: "_unknown_", score: 0, isCommand: false };
  const unknownScore = byLabel.get("_unknown_") ?? 0;
  const silenceScore = byLabel.get("_silence_") ?? 0;

  if (!Number.isFinite(entropyBits)) nanCount += 1;
  if (!Number.isFinite(commandMass)) nanCount += 1;

  return {
    scores: allScores,
    topLabel: top.label,
    topScore: top.score,
    secondLabel: second.label,
    secondScore: second.score,
    margin: Math.max(0, top.score - second.score),
    commandMass: Math.min(1, commandMass),
    unknownScore,
    silenceScore,
    entropyBits: Math.max(0, entropyBits),
    maxEntropyBits,
    nanCount,
  };
}

/** Evaluate whether a clip passes the practical confidence gate as an actionable command. */
export function evaluateCommandGate(summary, { threshold = 0.55, rejectSpecial = true } = {}) {
  const gate = Math.max(0, Math.min(1, Number(threshold) || 0.55));
  const label = summary?.topLabel || "_unknown_";
  const score = Number(summary?.topScore || 0);
  const isCommand = COMMAND_LABELS.includes(label);

  if (label === "_silence_" && (rejectSpecial || score >= gate)) {
    return {
      accepted: false,
      outcome: "silence",
      reason: `Rejected as _silence_ (${(score * 100).toFixed(1)}%)`,
    };
  }
  if (label === "_unknown_" && (rejectSpecial || score >= gate)) {
    return {
      accepted: false,
      outcome: "unknown",
      reason: `Rejected as _unknown_ (${(score * 100).toFixed(1)}%)`,
    };
  }
  if (!isCommand && rejectSpecial) {
    return {
      accepted: false,
      outcome: "rejected",
      reason: `Non-command class "${label}" (${(score * 100).toFixed(1)}%)`,
    };
  }
  if (score < gate) {
    return {
      accepted: false,
      outcome: "low-confidence",
      reason: `Below gate (${(score * 100).toFixed(1)}% < ${(gate * 100).toFixed(0)}%)`,
    };
  }
  return {
    accepted: true,
    outcome: "command",
    reason: `Accepted command "${label}" (${(score * 100).toFixed(1)}%)`,
  };
}

/**
 * Multi-model routing decision between Stage 1 (Wav2Vec2 SUPERB KS) and Stage 2 (Whisper-Tiny EN).
 * Fast-paths confident spoken commands, suppresses pure silence, and escalates _unknown_ or
 * low-confidence speech to full English transcription.
 */
export function routeMultiModelDecision(
  ksSummary,
  { threshold = 0.55, fallbackUnknown = true, alwaysAudit = false } = {},
) {
  const gate = evaluateCommandGate(ksSummary, { threshold, rejectSpecial: true });
  if (alwaysAudit) {
    return {
      runStage2: true,
      route: "whisper-audit",
      gate,
      headline: gate.accepted
        ? `Command "${ksSummary.topLabel}" matched + full Whisper audit enabled`
        : `${gate.reason} → escalated to Whisper audit`,
    };
  }
  if (gate.accepted) {
    return {
      runStage2: false,
      route: "command-fastpath",
      gate,
      headline: `Fast-path command "${ksSummary.topLabel}" (${
        (ksSummary.topScore * 100).toFixed(1)
      }%) — Whisper skipped`,
    };
  }
  if (gate.outcome === "silence") {
    return {
      runStage2: false,
      route: "silence-suppressed",
      gate,
      headline: `Silence detected (${
        (ksSummary.silenceScore * 100).toFixed(1)
      }%) — Whisper suppressed`,
    };
  }
  if (!fallbackUnknown) {
    return {
      runStage2: false,
      route: "gate-rejected",
      gate,
      headline: `${gate.reason} — fallback disabled`,
    };
  }
  return {
    runStage2: true,
    route: "whisper-escalation",
    gate,
    headline: `${gate.reason} → escalating to Stage 2 Whisper-Tiny EN`,
  };
}

// ── Deterministic In-Memory PCM Synthesis & DSP Perturbations ─────────────────

function createSeededRng(seed = 1337) {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Synthesize pure digital silence at runtime (all-zero Float32Array). */
export function generateSilence(durationSec = 1.0, sampleRate = SAMPLE_RATE) {
  const len = Math.max(1, Math.round(Number(durationSec) * sampleRate));
  return new Float32Array(len);
}

/** Synthesize a deterministic pure sine tone at runtime. */
export function generatePureTone(
  { durationSec = 1.0, freqHz = 440, gainDb = -30 } = {},
  sampleRate = SAMPLE_RATE,
) {
  const len = Math.max(1, Math.round(Number(durationSec) * sampleRate));
  const amp = Math.min(1, Math.pow(10, Number(gainDb) / 20));
  const out = new Float32Array(len);
  for (let i = 0; i < len; i++) {
    out[i] = amp * Math.sin((2 * Math.PI * Number(freqHz) * i) / sampleRate);
  }
  return out;
}

/**
 * Synthesize a deterministic 1.0 s speech-band formant + fricative burst (non-lexical acoustic
 * probe) in memory with zero external audio assets.
 */
export function generateFormantBurst(durationSec = 1.0, sampleRate = SAMPLE_RATE) {
  const len = Math.max(1, Math.round(Number(durationSec) * sampleRate));
  const out = new Float32Array(len);
  const rand = createSeededRng(2026);
  let phase0 = 0;
  let phase1 = 0;
  let phase2 = 0;
  for (let i = 0; i < len; i++) {
    const t = i / sampleRate;
    const normT = t / Math.max(0.05, durationSec);
    // Smooth utterance envelope inside [0.12, 0.85]
    const env = normT < 0.12 || normT > 0.85 ? 0.015 : Math.sin(Math.PI * ((normT - 0.12) / 0.73));
    const f0 = 135 + 30 * Math.sin(2 * Math.PI * 1.4 * normT);
    const f1 = 520 + 220 * normT;
    const f2 = 1650 - 450 * normT;
    phase0 += (2 * Math.PI * f0) / sampleRate;
    phase1 += (2 * Math.PI * f1) / sampleRate;
    phase2 += (2 * Math.PI * f2) / sampleRate;
    const glottal = 0.55 * Math.sin(phase0) + 0.25 * Math.sin(2 * phase0);
    const formants = 0.45 * Math.sin(phase1) + 0.22 * Math.sin(phase2);
    const fricative = normT > 0.68 && normT < 0.82 ? (rand() * 2 - 1) * 0.18 : 0;
    const v = env * (0.35 * glottal + 0.35 * formants) + fricative;
    out[i] = Math.max(-0.95, Math.min(0.95, v));
  }
  return out;
}

/** Add calibrated Box-Muller white Gaussian noise at exact target SNR (dB). */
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

/** Apply dB gain attenuation/boost with hard [-1, 1] clipping. */
export function applyGainDb(pcm, gainDb = -18) {
  const { pcm: clean } = sanitizePcm(pcm);
  if (!clean.length) return new Float32Array(0);
  const gain = Math.pow(10, Number(gainDb) / 20);
  const out = new Float32Array(clean.length);
  for (let i = 0; i < clean.length; i++) {
    const v = clean[i] * gain;
    out[i] = v > 1 ? 1 : v < -1 ? -1 : v;
  }
  return out;
}

/** Apply hard clipping distortion by boosting by +boostDb and clamping to [-1, 1]. */
export function applyHardClipDb(pcm, boostDb = 12) {
  return applyGainDb(pcm, boostDb);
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

/** Apply a named perturbation/trap preset from PERTURBATION_PRESETS to clean 16 kHz mono PCM. */
export function applyPerturbation(pcm, presetId) {
  const preset = PERTURBATION_PRESETS.find((p) => p.id === presetId) || PERTURBATION_PRESETS[0];
  if (preset.kind === "noise") return addGaussianNoiseAtSnr(pcm, preset.param, 1337);
  if (preset.kind === "bandpass") {
    return applyBandpassFilter(pcm, preset.param.lowHz, preset.param.highHz);
  }
  if (preset.kind === "clip") return applyHardClipDb(pcm, preset.param);
  if (preset.kind === "gain") return applyGainDb(pcm, preset.param);
  if (preset.kind === "speed") return resampleSpeed(pcm, preset.param);
  if (preset.kind === "silence") return generateSilence(preset.param);
  if (preset.kind === "tone") return generatePureTone(preset.param);
  return sanitizePcm(pcm).pcm;
}

// ── Formula-Safe CSV & Structured JSON Exporters ─────────────────────────────

/**
 * Formula-safe RFC 4180 CSV cell escaping (OWASP CSV injection protection).
 * Prefixes `'` whenever a cell matches `/^[ \t\r\n]*[=+\-@\t\r]/`, then quotes if needed.
 */
export function escapeCsvCell(value) {
  let s = String(value ?? "").replace(/\r\n/g, "\n");
  if (/^[ \t\r\n]*[=+\-@\t\r]/.test(s)) {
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

/** Strip control characters from exported text fields. */
export function sanitizeExportText(text) {
  return String(text ?? "")
    .replace(/[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]/g, "")
    .replace(/\r\n?/g, "\n")
    .trim();
}

/** Serialize structured export JSON with `upstreamModel` key (safe under stage literal scans). */
export function formatJsonExport(payload) {
  return JSON.stringify(
    {
      upstreamModel: UPSTREAM_HF_ID,
      onnxModel: HF_MODEL_ID,
      license: MODEL_LICENSE,
      dtype: MODEL_DTYPE,
      ...payload,
    },
    null,
    2,
  );
}
