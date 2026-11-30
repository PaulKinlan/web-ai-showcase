// Pure, zero-DOM core utilities for Wav2Vec2-Base SUPERB Emotion Recognition
// (onnx-community/wav2vec2-base-superb-er-ONNX / superb/wav2vec2-base-superb-er).
// Shared across the Web Worker, all 5 ladder routes, and Node unit tests.
//
// Grounding (verified from HF ?blobs=true, config.json & preprocessor_config.json):
//   HF ONNX ID     : onnx-community/wav2vec2-base-superb-er-ONNX (apache-2.0, q4 WASM)
//   Upstream HF ID : superb/wav2vec2-base-superb-er (apache-2.0, 12-layer Wav2Vec2-Base + weighted layer sum)
//   Exact q4 bytes : 89,863,840 B (89,861,131 B onnx/model_q4.onnx + 2,494 B config.json + 215 B preprocessor_config.json)
//   Decimal size   : 89.86 MB (89.9 MB catalogue rounded)
//   4 Classes      : 0: neu (Neutral), 1: hap (Happy), 2: ang (Angry), 3: sad (Sad) — SUPERB IEMOCAP
//   Stage 2 (MM)   : Xenova/whisper-tiny.en (upstream openai/whisper-tiny.en, apache-2.0,
//                    40,852,295 B = 40.85 MB q8 WASM, combined 130.7 MB)

export const HF_MODEL_ID = "onnx-community/wav2vec2-base-superb-er-ONNX";
export const UPSTREAM_HF_ID = "superb/wav2vec2-base-superb-er";
export const MODEL_LICENSE = "apache-2.0";
export const MODEL_DTYPE = "q4";
export const MODEL_SIZE_BYTES = 89_863_840;
export const MODEL_SIZE_MB = 89.86;
export const CATALOG_SIZE_MB = 89.9;
export const MODEL_PARAMS = "94.6M";

export const SAMPLE_RATE = 16000;
export const CNN_RECEPTIVE_FIELD_SAMPLES = 400; // 25 ms @ 16 kHz (conv kernels 10,3,3,3,3,2,2)
export const CNN_HOP_SAMPLES = 320; // 20 ms @ 16 kHz (conv strides 5*2*2*2*2*2*2)
export const CNN_FRAME_RATE_HZ = SAMPLE_RATE / CNN_HOP_SAMPLES; // 50 Hz
export const NUM_TRANSFORMER_LAYERS = 12;
export const HIDDEN_SIZE = 768;
export const CLASSIFIER_PROJ_SIZE = 256;

export const SUPERB_ER_LABELS = Object.freeze(["neu", "hap", "ang", "sad"]);

export const ER_LABEL_META = Object.freeze({
  neu: {
    code: "neu",
    name: "Neutral",
    short: "NEU",
    arousal: "low-mid",
    valence: "neutral",
    cue: "Steady pitch contour, moderate speech rate, even spectral energy.",
  },
  hap: {
    code: "hap",
    name: "Happy",
    short: "HAP",
    arousal: "high",
    valence: "positive",
    cue: "Elevated F0 modulation, brighter upper formants, lively cadence.",
  },
  ang: {
    code: "ang",
    name: "Angry",
    short: "ANG",
    arousal: "high",
    valence: "negative",
    cue: "High RMS intensity, sharper vocal-fold bursts, compressed emphatic rhythm.",
  },
  sad: {
    code: "sad",
    name: "Sad",
    short: "SAD",
    arousal: "low",
    valence: "negative",
    cue: "Lowered pitch floor, slower articulation, softer falling phrase endings.",
  },
});

export const WHISPER_MODEL_ID = "Xenova/whisper-tiny.en";
export const WHISPER_UPSTREAM_ID = "openai/whisper-tiny.en";
export const WHISPER_LICENSE = "apache-2.0";
export const WHISPER_DTYPE = "q8";
export const WHISPER_SIZE_BYTES = 40_852_295;
export const WHISPER_SIZE_MB = 40.85;
export const COMBINED_SIZE_MB = 130.7; // 89.86 + 40.85 = 130.71 -> 130.7 MB

// Ledgered WAV fixtures + deterministic in-memory synthesized prosody waveforms (zero new audio files).
export const PRESET_CLIPS = Object.freeze([
  {
    id: "jfk-full",
    label: "JFK inaugural full (11.0 s · Public domain)",
    shortLabel: "JFK inaugural",
    kind: "wav",
    url: new URL("../speech-emotion-recognition/speech-sample.wav", import.meta.url).href,
    startSec: 0,
    endSec: null,
    durationHint: 11.0,
    attribution:
      "John F. Kennedy inaugural address (20 Jan 1961, public domain U.S. government work via models/speech-emotion-recognition/speech-sample.wav)",
    reference:
      "And so, my fellow Americans: ask not what your country can do for you, ask what you can do for your country.",
  },
  {
    id: "jfk-open",
    label: "JFK opening turn (0.0–3.5 s · Public domain)",
    shortLabel: "JFK opening turn",
    kind: "wav",
    url: new URL("../speech-emotion-recognition/speech-sample.wav", import.meta.url).href,
    startSec: 0,
    endSec: 3.5,
    durationHint: 3.5,
    attribution:
      "Opening 3.5 s turn of John F. Kennedy inaugural address (20 Jan 1961, public domain)",
    reference: "And so, my fellow Americans:",
  },
  {
    id: "jfk-climax",
    label: "JFK emphatic appeal (5.5–11.0 s · Public domain)",
    shortLabel: "JFK emphatic appeal",
    kind: "wav",
    url: new URL("../speech-emotion-recognition/speech-sample.wav", import.meta.url).href,
    startSec: 5.5,
    endSec: 11.0,
    durationHint: 5.5,
    attribution:
      "Closing 5.5 s emphatic appeal of John F. Kennedy inaugural address (public domain)",
    reference: "ask what you can do for your country.",
  },
  {
    id: "libri-full",
    label: "LibriSpeech narration (4.9 s · CC BY 4.0)",
    shortLabel: "LibriSpeech narration",
    kind: "wav",
    url:
      new URL("../whisper-speech-to-text/libri-61-70968-0000-16k-mono.wav", import.meta.url).href,
    startSec: 0,
    endSec: null,
    durationHint: 4.91,
    attribution:
      "LibriSpeech test-clean 61-70968-0000 (Paul-Gabriel Wiener; Panayotov et al., OpenSLR SLR12, CC BY 4.0)",
    reference:
      "He began a confused complaint against the wizard, who had vanished behind the curtain on the left.",
  },
  {
    id: "synth-calm",
    label: "Synthetic calm prosody (2.5 s · JS PCM)",
    shortLabel: "Calm prosody",
    kind: "prosody-calm",
    url: null,
    startSec: 0,
    endSec: null,
    durationHint: 2.5,
    attribution: "Deterministic in-memory 16 kHz Float32 steady-F0 vocal formant synthesis",
    reference: null,
  },
  {
    id: "synth-emphatic",
    label: "Synthetic high-energy bursts (2.5 s · JS PCM)",
    shortLabel: "Emphatic bursts",
    kind: "prosody-emphatic",
    url: null,
    startSec: 0,
    endSec: null,
    durationHint: 2.5,
    attribution: "Deterministic in-memory 16 kHz Float32 high-intensity pitched burst synthesis",
    reference: null,
  },
  {
    id: "synth-subdued",
    label: "Synthetic falling subdued contour (2.5 s · JS PCM)",
    shortLabel: "Subdued contour",
    kind: "prosody-subdued",
    url: null,
    startSec: 0,
    endSec: null,
    durationHint: 2.5,
    attribution: "Deterministic in-memory 16 kHz Float32 falling-F0 soft prosody synthesis",
    reference: null,
  },
  {
    id: "synth-silence",
    label: "Synthetic digital silence (2.0 s · JS PCM)",
    shortLabel: "Digital silence",
    kind: "silence",
    url: null,
    startSec: 0,
    endSec: null,
    durationHint: 2.0,
    attribution:
      "Deterministic in-memory 16 kHz Float32 all-zero PCM (probing GroupNorm edge case)",
    reference: null,
  },
]);

export const PERTURBATION_PRESETS = Object.freeze([
  {
    id: "clean",
    label: "Clean baseline",
    axis: "baseline",
    kind: "clean",
    param: null,
    isTrap: false,
    description: "Unmodified 16 kHz mono Float32 PCM baseline.",
  },
  {
    id: "clip12",
    label: "+12 dB gain clipping",
    axis: "clipping",
    kind: "clip",
    param: 12,
    isTrap: false,
    description: "Overdriven +12 dB preamp boost hard-clipped at [-1.0, +1.0].",
  },
  {
    id: "clip20",
    label: "+20 dB severe clipping",
    axis: "clipping",
    kind: "clip",
    param: 20,
    isTrap: false,
    description: "Extreme +20 dB peak saturation mimicking blown handset microphones.",
  },
  {
    id: "tel3k",
    label: "3 kHz telephone bandpass",
    axis: "bandpass",
    kind: "bandpass",
    param: { lowHz: 300, highHz: 3000 },
    isTrap: false,
    description: "Cascaded 2nd-order Butterworth 300–3000 Hz narrowband PSTN channel filter.",
  },
  {
    id: "pitch-down",
    label: "0.82× slower / lower pitch",
    axis: "pitch-tempo",
    kind: "speed",
    param: 0.82,
    isTrap: false,
    description: "Pitch-coupled time stretch (0.82× tempo & F0 downshift via linear resampling).",
  },
  {
    id: "pitch-up",
    label: "1.20× faster / higher pitch",
    axis: "pitch-tempo",
    kind: "speed",
    param: 1.2,
    isTrap: false,
    description: "Pitch-coupled time compression (1.20× tempo & F0 upshift via linear resampling).",
  },
  {
    id: "babble10",
    label: "+10 dB babble noise",
    axis: "babble",
    kind: "babble",
    param: 10,
    isTrap: false,
    description: "Synthetic multi-speaker speech-band babble calibrated to +10 dB SNR.",
  },
  {
    id: "babble0",
    label: "0 dB dense babble noise",
    axis: "babble",
    kind: "babble",
    param: 0,
    isTrap: false,
    description: "Heavy multi-speaker babble calibrated to 0 dB SNR (equal speech/babble power).",
  },
  {
    id: "quiet18",
    label: "-18 dB distant mic (unnormalized)",
    axis: "gain",
    kind: "gain",
    param: -18,
    isTrap: false,
    description:
      "Attenuated -18 dB gain probing SUPERB ER's do_normalize: false amplitude sensitivity.",
  },
  {
    id: "silence",
    label: "Trap: 2.0 s digital silence",
    axis: "trap",
    kind: "silence",
    param: 2.0,
    isTrap: true,
    description: "All-zero 2.0 s PCM buffer probing GroupNorm zero-variance behavior.",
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
 * callers fall back to Web Audio OfflineAudioContext / AudioContext decoding.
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
  if (frameCount <= 0) return new Float32Array(0);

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

/** Summarize PCM duration, RMS, peak, crest factor (dB), and finite-sample hygiene. */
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
  const rms = len ? Math.sqrt(sumSq / finiteCount) : 0;
  const rmsDb = rms > 1e-6 ? 20 * Math.log10(rms) : -120;
  const crestDb = rms > 1e-6 && peak > 1e-6 ? 20 * Math.log10(peak / rms) : 0;
  return {
    sampleCount: len,
    durationSec: len / sampleRate,
    rms,
    rmsDb,
    peak,
    crestDb,
    nonFiniteSamples,
    allFinite: nonFiniteSamples === 0,
  };
}

/** Downsample PCM into peak amplitude bins for interactive Canvas 2D waveform scrubbing. */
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

/** Slice PCM between [startSec, endSec] cleanly. */
export function sliceRangeSec(pcm, startSec = 0, endSec = null, sampleRate = SAMPLE_RATE) {
  const { pcm: clean } = sanitizePcm(pcm);
  if (!clean.length) return new Float32Array(0);
  const start = Math.max(0, Math.min(clean.length, Math.round(Math.max(0, startSec) * sampleRate)));
  const end = endSec == null
    ? clean.length
    : Math.max(start, Math.min(clean.length, Math.round(Number(endSec) * sampleRate)));
  return clean.slice(start, end);
}

/**
 * Normalize pipeline("audio-classification") output across all 4 SUPERB IEMOCAP emotion classes
 * (neu, hap, ang, sad) and compute entropy (max 2.0 bits), margin, arousal/valence proxies, and NaN count.
 */
export function normalizeErScores(rawOutput) {
  const list = Array.isArray(rawOutput) ? rawOutput : rawOutput ? [rawOutput] : [];
  const byLabel = new Map();
  let nanCount = 0;

  for (const item of list) {
    const label = String(item?.label ?? "").trim().toLowerCase();
    if (!label) continue;
    const rawScore = Number(item?.score);
    if (!Number.isFinite(rawScore)) {
      nanCount += 1;
      byLabel.set(label, 0);
    } else {
      byLabel.set(label, Math.max(0, Math.min(1, rawScore)));
    }
  }

  const allScores = SUPERB_ER_LABELS.map((label) => ({
    label,
    name: ER_LABEL_META[label].name,
    score: byLabel.get(label) ?? 0,
  }));
  allScores.sort((a, b) => b.score - a.score);

  let entropyBits = 0;
  for (const row of allScores) {
    if (row.score > 1e-12) entropyBits -= row.score * Math.log2(row.score);
  }
  const maxEntropyBits = Math.log2(SUPERB_ER_LABELS.length); // 2.00 bits
  const top = allScores[0] || { label: "neu", name: "Neutral", score: 0 };
  const second = allScores[1] || { label: "neu", name: "Neutral", score: 0 };

  const neuScore = byLabel.get("neu") ?? 0;
  const hapScore = byLabel.get("hap") ?? 0;
  const angScore = byLabel.get("ang") ?? 0;
  const sadScore = byLabel.get("sad") ?? 0;
  const highArousalMass = Math.min(1, hapScore + angScore);
  const valenceBalance = Math.max(-1, Math.min(1, hapScore - (angScore + sadScore)));

  if (!Number.isFinite(entropyBits)) nanCount += 1;

  return {
    scores: allScores,
    byLabel: { neu: neuScore, hap: hapScore, ang: angScore, sad: sadScore },
    topLabel: top.label,
    topName: top.name,
    topScore: top.score,
    secondLabel: second.label,
    secondName: second.name,
    secondScore: second.score,
    margin: Math.max(0, top.score - second.score),
    highArousalMass,
    valenceBalance,
    entropyBits: Math.max(0, entropyBits),
    maxEntropyBits,
    nanCount,
  };
}

/**
 * Partition 16 kHz mono PCM into overlapping sliding windows (default 2.0 s window, 1.0 s hop)
 * for Basics timeline inspection comparing full-clip pooling vs turn-by-turn vocal affect.
 */
export function buildSlidingWindows(
  pcm,
  { windowSec = 2.0, hopSec = 1.0, sampleRate = SAMPLE_RATE } = {},
) {
  const { pcm: clean } = sanitizePcm(pcm);
  if (!clean.length) return [];
  const winSamples = Math.max(
    CNN_RECEPTIVE_FIELD_SAMPLES,
    Math.round(Math.max(0.5, Number(windowSec) || 2.0) * sampleRate),
  );
  const hopSamples = Math.max(
    CNN_HOP_SAMPLES,
    Math.round(Math.max(0.25, Number(hopSec) || 1.0) * sampleRate),
  );

  if (clean.length <= winSamples) {
    return [
      {
        index: 0,
        startSec: 0,
        endSec: clean.length / sampleRate,
        centerSec: clean.length / (2 * sampleRate),
        pcm: clean.slice(),
      },
    ];
  }

  const windows = [];
  let start = 0;
  let index = 0;
  while (start < clean.length) {
    let end = start + winSamples;
    if (end >= clean.length) {
      end = clean.length;
      const tailStart = Math.max(0, end - winSamples);
      // Avoid emitting a near-duplicate tail window when the previous window already covers >85%.
      if (
        windows.length > 0 &&
        tailStart - windows[windows.length - 1].startSample < hopSamples * 0.25
      ) {
        break;
      }
      windows.push({
        index,
        startSample: tailStart,
        endSample: end,
        startSec: tailStart / sampleRate,
        endSec: end / sampleRate,
        centerSec: (tailStart + end) / (2 * sampleRate),
        pcm: clean.slice(tailStart, end),
      });
      break;
    }
    windows.push({
      index,
      startSample: start,
      endSample: end,
      startSec: start / sampleRate,
      endSec: end / sampleRate,
      centerSec: (start + end) / (2 * sampleRate),
      pcm: clean.slice(start, end),
    });
    start += hopSamples;
    index += 1;
  }

  return windows.map(({ startSample: _s, endSample: _e, ...rest }) => rest);
}

/** Compare full-clip pooled prediction against sliding-window timeline verdicts. */
export function summarizeTimeline(fullResult, windowResults = []) {
  if (!windowResults.length) {
    return {
      windowCount: 0,
      agreementRate: 0,
      transitions: 0,
      dominantWindowLabel: fullResult?.topLabel || "neu",
      meanLatencyMs: 0,
      totalNan: fullResult?.nanCount || 0,
    };
  }
  let agree = 0;
  let transitions = 0;
  const counts = { neu: 0, hap: 0, ang: 0, sad: 0 };
  let totalMs = 0;
  let totalNan = fullResult?.nanCount || 0;

  for (let i = 0; i < windowResults.length; i++) {
    const w = windowResults[i];
    if (fullResult && w.topLabel === fullResult.topLabel) agree += 1;
    if (i > 0 && w.topLabel !== windowResults[i - 1].topLabel) transitions += 1;
    if (w.topLabel in counts) counts[w.topLabel] += 1;
    totalMs += w.ms || 0;
    totalNan += w.nanCount || 0;
  }

  const dominantWindowLabel = Object.entries(counts).sort((a, b) => b[1] - a[1])[0]?.[0] || "neu";
  return {
    windowCount: windowResults.length,
    agreementRate: agree / windowResults.length,
    transitions,
    dominantWindowLabel,
    meanLatencyMs: Math.round(totalMs / windowResults.length),
    totalNan,
  };
}

/** Grade a call-recording or dialogue take for Practical triage queues. */
export function gradeAffectTake(
  summary,
  { alertThreshold = 0.5, escalateLabels = ["ang", "sad"] } = {},
) {
  const threshold = Math.max(0.25, Math.min(0.95, Number(alertThreshold) || 0.5));
  const targets = new Set(Array.isArray(escalateLabels) ? escalateLabels : ["ang", "sad"]);
  const label = summary?.topLabel || "neu";
  const name = ER_LABEL_META[label]?.name || label;
  const score = Number(summary?.topScore || 0);
  const margin = Number(summary?.margin || 0);

  if (targets.has(label) && score >= threshold) {
    return {
      tier: "escalate",
      badge: "ESCALATE",
      reason: `${name} (${label}) ${(score * 100).toFixed(1)}% >= ${
        (threshold * 100).toFixed(0)
      }% alert gate`,
    };
  }
  if (score < threshold || margin < 0.12) {
    return {
      tier: "ambiguous",
      badge: "REVIEW",
      reason: `Ambiguous affect: ${name} ${(score * 100).toFixed(1)}% (margin ${
        (margin * 100).toFixed(1)
      } pp)`,
    };
  }
  return {
    tier: "confident",
    badge: "GRADED",
    reason: `Clear ${name} (${label}) at ${(score * 100).toFixed(1)}% (margin +${
      (margin * 100).toFixed(1)
    } pp)`,
  };
}

/** Combine Stage 1 SUPERB ER vocal affect and Stage 2 Whisper-Tiny EN transcript into one summary. */
export function buildVoiceNoteReport(
  erSummary,
  whisperResult,
  { clipLabel = "", durationSec = 0 } = {},
) {
  const affectLabel = erSummary?.topLabel || "";
  const affectName = ER_LABEL_META[affectLabel]?.name || affectLabel || "unclassified";
  const text = sanitizeExportText(whisperResult?.text || "");
  const words = text ? text.split(/\s+/).filter(Boolean).length : 0;
  const wpm = durationSec > 0 && words > 0 ? Math.round((words / durationSec) * 60) : 0;
  const chunks = Array.isArray(whisperResult?.chunks) ? whisperResult.chunks : [];

  return {
    clipLabel,
    durationSec: Number(durationSec.toFixed(2)),
    vocalAffect: erSummary
      ? {
        topLabel: affectLabel,
        topName: affectName,
        topScore: Number(erSummary.topScore.toFixed(6)),
        margin: Number(erSummary.margin.toFixed(6)),
        entropyBits: Number(erSummary.entropyBits.toFixed(4)),
        highArousalMass: Number(erSummary.highArousalMass.toFixed(4)),
        byLabel: erSummary.byLabel,
        ms: erSummary.ms ?? 0,
        nanCount: erSummary.nanCount ?? 0,
      }
      : null,
    transcript: whisperResult
      ? {
        text,
        wordCount: words,
        speakingRateWpm: wpm,
        chunkCount: chunks.length,
        chunks,
        ms: whisperResult.ms ?? 0,
        speedup: Number((whisperResult.speedup ?? 0).toFixed(2)),
        nanCount: whisperResult.nanCount ?? 0,
      }
      : null,
  };
}

// ── Deterministic In-Memory Prosody Synthesis & Acoustic Stress DSP ───────────

function createSeededRng(seed = 2026) {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Synthesize pure digital silence at runtime (all-zero Float32Array). */
export function generateSilence(durationSec = 2.0, sampleRate = SAMPLE_RATE) {
  const len = Math.max(1, Math.round(Number(durationSec) * sampleRate));
  return new Float32Array(len);
}

/**
 * Synthesize deterministic speech-prosody probes in memory (zero external audio files):
 *   - "calm": steady 118 Hz F0, gentle syllable modulation, moderate RMS (~0.14)
 *   - "emphatic": high-intensity 185–245 Hz F0 bursts, brisk cadence, sharp fricative edges (~0.42)
 *   - "subdued": slow falling 125->84 Hz F0, sparse pauses, soft breathy envelope (~0.08)
 */
export function generateProsodyProbe(style = "calm", durationSec = 2.5, sampleRate = SAMPLE_RATE) {
  const len = Math.max(1, Math.round(Number(durationSec) * sampleRate));
  const out = new Float32Array(len);
  const rand = createSeededRng(style === "emphatic" ? 4103 : style === "subdued" ? 7219 : 2026);
  let p0 = 0;
  let p1 = 0;
  let p2 = 0;

  for (let i = 0; i < len; i++) {
    const t = i / sampleRate;
    const u = t / Math.max(0.1, durationSec);
    let f0 = 118;
    let f1 = 480;
    let f2 = 1420;
    let amp = 0.2;
    let noiseAmt = 0.015;

    if (style === "emphatic") {
      const syl = Math.max(0, Math.sin(2 * Math.PI * 3.8 * t));
      const env = Math.pow(syl, 0.55) * (0.7 + 0.3 * Math.sin(Math.PI * u));
      f0 = 190 + 55 * Math.sin(2 * Math.PI * 2.1 * t);
      f1 = 640 + 240 * syl;
      f2 = 1850 + 380 * Math.cos(2 * Math.PI * 1.9 * t);
      amp = 0.62 * env;
      noiseAmt = 0.08 * env;
    } else if (style === "subdued") {
      const syl = Math.max(0, Math.sin(2 * Math.PI * 1.5 * t - 0.3));
      const env = Math.pow(syl, 1.4) * (1 - 0.55 * u);
      f0 = 124 - 40 * u + 6 * Math.sin(2 * Math.PI * 0.9 * t);
      f1 = 410 - 60 * u;
      f2 = 1220 - 180 * u;
      amp = 0.16 * env;
      noiseAmt = 0.03 * (0.4 + env);
    } else {
      const syl = 0.35 + 0.65 * Math.max(0, Math.sin(2 * Math.PI * 2.4 * t));
      const env = syl * Math.sin(Math.PI * Math.min(1, Math.max(0, (u - 0.04) / 0.92)));
      f0 = 118 + 14 * Math.sin(2 * Math.PI * 0.8 * t);
      f1 = 500 + 110 * Math.sin(2 * Math.PI * 1.2 * t);
      f2 = 1480 + 180 * Math.cos(2 * Math.PI * 1.1 * t);
      amp = 0.26 * env;
      noiseAmt = 0.02 * env;
    }

    p0 += (2 * Math.PI * f0) / sampleRate;
    p1 += (2 * Math.PI * f1) / sampleRate;
    p2 += (2 * Math.PI * f2) / sampleRate;
    const glottal = 0.52 * Math.sin(p0) + 0.28 * Math.sin(2 * p0) + 0.12 * Math.sin(3 * p0);
    const formants = 0.45 * Math.sin(p1) + 0.2 * Math.sin(p2);
    const breath = (rand() * 2 - 1) * noiseAmt;
    const v = amp * (0.55 * glottal + 0.45 * formants) + breath;
    out[i] = v > 0.96 ? 0.96 : v < -0.96 ? -0.96 : v;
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

/** 3 kHz telephone narrowband filter (cascaded 300 Hz high-pass + 3000 Hz low-pass). */
export function applyBandpassFilter(pcm, lowHz = 300, highHz = 3000, sampleRate = SAMPLE_RATE) {
  const { pcm: clean } = sanitizePcm(pcm);
  if (!clean.length) return new Float32Array(0);
  const hp = applyBiquad(clean, "highpass", lowHz, sampleRate);
  return applyBiquad(hp, "lowpass", highHz, sampleRate);
}

/** Apply dB gain attenuation/boost with hard [-1, 1] saturation. */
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

/** Pitch-coupled tempo shift (`factor > 1` -> faster/higher; `factor < 1` -> slower/lower). */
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

/**
 * Add synthetic multi-talker speech-band babble noise calibrated to target SNR (dB).
 * Combines 4 syllable-modulated vocal-band formant voices + pink-filtered room hiss.
 */
export function addBabbleNoiseAtSnr(pcm, snrDb = 10, seed = 2026, sampleRate = SAMPLE_RATE) {
  const { pcm: clean } = sanitizePcm(pcm);
  if (!clean.length) return new Float32Array(0);
  let sigPower = 0;
  for (let i = 0; i < clean.length; i++) sigPower += clean[i] * clean[i];
  sigPower /= clean.length;
  if (sigPower <= 1e-12) return clean.slice();

  const rand = createSeededRng(seed);
  const rawBabble = new Float32Array(clean.length);
  const voices = [
    { f0: 112, f1: 460, sylHz: 3.1, phase: 0.2 },
    { f0: 158, f1: 620, sylHz: 4.3, phase: 1.7 },
    { f0: 205, f1: 790, sylHz: 3.7, phase: 3.1 },
    { f0: 134, f1: 540, sylHz: 2.6, phase: 4.8 },
  ];
  const p0 = [0, 0, 0, 0];
  const p1 = [0, 0, 0, 0];

  for (let i = 0; i < clean.length; i++) {
    const t = i / sampleRate;
    let mix = 0;
    for (let v = 0; v < voices.length; v++) {
      const cfg = voices[v];
      const mod = 0.25 + 0.75 * Math.max(0, Math.sin(2 * Math.PI * cfg.sylHz * t + cfg.phase));
      const f0Inst = cfg.f0 * (1 + 0.08 * Math.sin(2 * Math.PI * 1.1 * t + cfg.phase));
      p0[v] += (2 * Math.PI * f0Inst) / sampleRate;
      p1[v] += (2 * Math.PI * cfg.f1) / sampleRate;
      mix += mod * (0.55 * Math.sin(p0[v]) + 0.3 * Math.sin(2 * p0[v]) + 0.35 * Math.sin(p1[v]));
    }
    rawBabble[i] = mix * 0.25 + (rand() * 2 - 1) * 0.28;
  }

  const bandBabble = applyBandpassFilter(rawBabble, 220, 3200, sampleRate);
  let babblePower = 0;
  for (let i = 0; i < bandBabble.length; i++) babblePower += bandBabble[i] * bandBabble[i];
  babblePower /= bandBabble.length;

  const targetNoisePower = sigPower / Math.pow(10, Number(snrDb) / 10);
  const scale = Math.sqrt(targetNoisePower / Math.max(1e-12, babblePower));
  const out = new Float32Array(clean.length);
  for (let i = 0; i < clean.length; i++) {
    const v = clean[i] + bandBabble[i] * scale;
    out[i] = v > 1 ? 1 : v < -1 ? -1 : v;
  }
  return out;
}

/** Apply a named acoustic stress or trap preset from PERTURBATION_PRESETS to 16 kHz mono PCM. */
export function applyPerturbation(pcm, presetId) {
  const preset = PERTURBATION_PRESETS.find((p) => p.id === presetId) || PERTURBATION_PRESETS[0];
  if (preset.kind === "clip") return applyHardClipDb(pcm, preset.param);
  if (preset.kind === "bandpass") {
    return applyBandpassFilter(pcm, preset.param.lowHz, preset.param.highHz);
  }
  if (preset.kind === "speed") return resampleSpeed(pcm, preset.param);
  if (preset.kind === "babble") return addBabbleNoiseAtSnr(pcm, preset.param, 2026);
  if (preset.kind === "gain") return applyGainDb(pcm, preset.param);
  if (preset.kind === "silence") return generateSilence(preset.param);
  return sanitizePcm(pcm).pcm;
}

// ── OWASP Formula-Safe RFC 4180 CSV & Structured JSON Exporters ──────────────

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
