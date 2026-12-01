// Pure, zero-DOM core utilities for VoxLock v2 Target-Speaker Voice Isolation
// (arbazsiddiqui/voxlock, Apache-2.0, CPU WASM fp16 via onnxruntime-web@1.21.0 ).
// Shared across the Web Worker, all 5 ladder routes, and Node 22 unit tests.
//
// Grounding (verified from HF ?blobs=true, README.md, config.yaml & LICENSE):
//   HF Repo        : arbazsiddiqui/voxlock (rev 1df3074af3359070ec1c08d9627f3a28d711b9b9)
//   License        : apache-2.0 (LICENSE 11,358 B, cardData.license: "apache-2.0")
//   Catalogue Task : audio-classification (upstream pipeline_tag: audio-to-audio voice isolation)
//   ONNX Artifacts : onnx/v2/enroll_fp16.onnx (10,893,975 B = 10.89 MB) +
//                    onnx/v2/chunk_fp16.onnx  (38,947,947 B = 38.95 MB)
//   Total Bytes    : 49,841,922 B = 49.84 MB decimal (49.8 MB catalogue rounded)
//   Architecture   : 27M causal Band-Split RNN (TSE_BSRNN_SPK, 6 layers, NB=32, HID=256)
//                    with WeSpeaker ECAPA-TDNN512 speaker encoder & TF-map cross-attention
//   Stage 2 (MM)   : onnx-community/moonshine-tiny-ONNX (UsefulSensors/moonshine-tiny, MIT,
//                    28,180,947 B = 28.18 MB q8 WASM, combined 78.0 MB)

export const HF_MODEL_ID = "arbazsiddiqui/voxlock";
export const MODEL_LICENSE = "apache-2.0";
export const MODEL_TASK = "audio-classification";
export const UPSTREAM_PIPELINE_TAG = "audio-to-audio";
export const MODEL_DTYPE = "fp16";
export const MODEL_RUNTIME = "onnxruntime-web";
export const MODEL_PARAMS = "27M";

export const ENROLL_SIZE_BYTES = 10_893_975;
export const CHUNK_SIZE_BYTES = 38_947_947;
export const MODEL_SIZE_BYTES = ENROLL_SIZE_BYTES + CHUNK_SIZE_BYTES; // 49,841,922
export const ENROLL_SIZE_MB = 10.89;
export const CHUNK_SIZE_MB = 38.95;
export const MODEL_SIZE_MB = 49.84;
export const CATALOG_SIZE_MB = 49.8;

export const MOONSHINE_MODEL_ID = "onnx-community/moonshine-tiny-ONNX";
export const MOONSHINE_UPSTREAM_ID = "UsefulSensors/moonshine-tiny";
export const MOONSHINE_LICENSE = "mit";
export const MOONSHINE_DTYPE = "q8";
export const MOONSHINE_SIZE_BYTES = 28_180_947;
export const MOONSHINE_SIZE_MB = 28.18;
export const COMBINED_SIZE_MB = 78.0; // 49.84 + 28.18 = 78.02 -> 78.0 MB

export const SAMPLE_RATE = 16000;
export const VOXLOCK_HOP = 128; // 8 ms @ 16 kHz (24 ms algorithmic latency)
export const VOXLOCK_NFFT = 512;
export const VOXLOCK_PAD = 256;
export const VOXLOCK_FRAMES_PER_CHUNK = 100;
export const VOXLOCK_NB = 32;
export const VOXLOCK_HID = 256;
export const VOXLOCK_LAYERS = 6;
export const VOXLOCK_GAIN = -0.5; // Scale-invariant SI-SDR outputs ~-2x inverted target; -0.5 restores polarity + level
export const VOXLOCK_ENROLL_SEC = 3.0;
export const VOXLOCK_ENROLL_SAMPLES = 48000; // Exact [1, 48000] input length for enroll_fp16.onnx
export const ENROLL_CAPTURE_SEC = 5.0;
export const ENROLL_CAPTURE_SAMPLES = 80000;
export const MAX_UPLOAD_BYTES = 32 * 1024 * 1024;
export const MAX_CLIP_SECONDS = 24;

// Strictly reuse already-ledgered repository WAV fixtures (ZERO new committed audio files).
export const SPEAKER_FIXTURES = Object.freeze({
  speakerA: {
    id: "speakerA",
    name: "Speaker A · JFK Inaugural (11.0 s)",
    shortName: "Speaker A (JFK)",
    url: new URL("../whisper-speech-to-text/jfk.wav", import.meta.url).href,
    durationSec: 11.0,
    license: "Public domain (U.S. Government work)",
    attribution:
      "John F. Kennedy inaugural address (20 Jan 1961, public domain U.S. government work via models/whisper-speech-to-text/jfk.wav)",
    referenceLate: "ask not what your country can do for you ask what you can do for your country",
  },
  speakerB: {
    id: "speakerB",
    name: "Speaker B · LibriSpeech Narrator (4.9 s)",
    shortName: "Speaker B (LibriSpeech)",
    url: new URL("../whisper-speech-to-text/libri-61-70968-0000-16k-mono.wav", import.meta.url).href,
    durationSec: 4.91,
    license: "CC BY 4.0",
    attribution:
      "LibriSpeech test-clean 61-70968-0000 (Paul-Gabriel Wiener; Panayotov et al., OpenSLR SLR12, CC BY 4.0 via models/whisper-speech-to-text/libri-61-70968-0000-16k-mono.wav)",
    referenceFull:
      "he began a confused complaint against the wizard who had vanished behind the curtain on the left",
  },
});

export const OVERVIEW_SCENARIOS = Object.freeze([
  {
    id: "cafe-crosstalk-a",
    label: "Café Crosstalk · Speaker A Target (5.2 s)",
    shortLabel: "Café Crosstalk (Speaker A)",
    targetSpeaker: "speakerA",
    interfererSpeaker: "speakerB",
    durationSec: 5.2,
    snrDb: 0,
    noiseLevel: 0.015,
    humLevel: 0.01,
    description:
      "Enrolls 5.0 s of Speaker A (JFK opening) and isolates Speaker A's later speech while Bystander B (LibriSpeech) talks across both the overlap and Speaker A's quiet pause.",
  },
  {
    id: "office-handoff-b",
    label: "Office Crosstalk · Speaker B Target (4.8 s)",
    shortLabel: "Office Crosstalk (Speaker B)",
    targetSpeaker: "speakerB",
    interfererSpeaker: "speakerA",
    durationSec: 4.8,
    snrDb: 0,
    noiseLevel: 0.012,
    humLevel: 0.008,
    description:
      "Enrolls Speaker B (LibriSpeech narrator) and strips louder overlapping Speaker A (JFK) crosstalk plus a bystander-only pause.",
  },
  {
    id: "hvac-stress-a",
    label: "HVAC + Loud Bystander · Speaker A (-2 dB)",
    shortLabel: "HVAC + Loud Bystander (-2 dB)",
    targetSpeaker: "speakerA",
    interfererSpeaker: "speakerB",
    durationSec: 5.0,
    snrDb: -2,
    noiseLevel: 0.036,
    humLevel: 0.022,
    description:
      "Harder cocktail-party mix: Speaker A sits 2 dB below Bystander B with 60/180 Hz HVAC hum and room hiss.",
  },
]);

export const ENROLL_WINDOWS_SEC = Object.freeze([1.0, 3.0, 5.0]);

export const SNR_MATRIX_CONDITIONS = Object.freeze([
  {
    id: "snr-pos12",
    label: "+12 dB Mild Bystander",
    shortLabel: "+12 dB",
    snrDb: 12,
    noiseLevel: 0.006,
    humLevel: 0.004,
    bystanderOnly: false,
    description: "Target caller sits 12 dB louder than a distant office talker.",
  },
  {
    id: "snr-pos6",
    label: "+6 dB Nearby Talker",
    shortLabel: "+6 dB",
    snrDb: 6,
    noiseLevel: 0.01,
    humLevel: 0.006,
    bystanderOnly: false,
    description: "Moderate room crosstalk with bystander 6 dB below target.",
  },
  {
    id: "snr-0",
    label: "0 dB Equal-Level Crosstalk",
    shortLabel: "0 dB",
    snrDb: 0,
    noiseLevel: 0.012,
    humLevel: 0.008,
    bystanderOnly: false,
    description: "Equal-energy cocktail-party interference: target and bystander matched at 0 dB SNR.",
  },
  {
    id: "snr-0-hvac",
    label: "0 dB + 60 Hz HVAC Hum",
    shortLabel: "0 dB + HVAC",
    snrDb: 0,
    noiseLevel: 0.032,
    humLevel: 0.024,
    bystanderOnly: false,
    description: "0 dB interfering talker compounded by broadband noise and 60/120/180 Hz HVAC hum.",
  },
  {
    id: "snr-neg3",
    label: "-3 dB Louder Bystander",
    shortLabel: "-3 dB",
    snrDb: -3,
    noiseLevel: 0.016,
    humLevel: 0.01,
    bystanderOnly: false,
    description: "Bystander is 3 dB louder than the enrolled caller.",
  },
  {
    id: "bystander-only",
    label: "Bystander-Only Gate (No Target)",
    shortLabel: "Bystander Only",
    snrDb: -24,
    noiseLevel: 0.01,
    humLevel: 0.006,
    bystanderOnly: true,
    description: "Zero target speech present — tests how completely VoxLock suppresses an unenrolled talker.",
  },
]);

export const PRACTICAL_STARTER_CLIPS = Object.freeze([
  {
    id: "clip-standup-a",
    title: "Stand-Up Update · Caller A + Cubicle Talker (0 dB)",
    targetSpeaker: "speakerA",
    interfererSpeaker: "speakerB",
    durationSec: 4.4,
    snrDb: 0,
    noiseLevel: 0.012,
    humLevel: 0.008,
  },
  {
    id: "clip-briefing-a",
    title: "Quiet Room Briefing · Caller A + Distant Talker (+6 dB)",
    targetSpeaker: "speakerA",
    interfererSpeaker: "speakerB",
    durationSec: 4.2,
    snrDb: 6,
    noiseLevel: 0.008,
    humLevel: 0.005,
  },
  {
    id: "clip-cafe-a",
    title: "Café Handoff · Caller A + Loud Neighbor (-2 dB + HVAC)",
    targetSpeaker: "speakerA",
    interfererSpeaker: "speakerB",
    durationSec: 4.4,
    snrDb: -2,
    noiseLevel: 0.03,
    humLevel: 0.02,
  },
  {
    id: "clip-review-b",
    title: "Design Review · Caller B + Overlapping Host (0 dB)",
    targetSpeaker: "speakerB",
    interfererSpeaker: "speakerA",
    durationSec: 4.2,
    snrDb: 0,
    noiseLevel: 0.012,
    humLevel: 0.008,
  },
]);

export function clamp(val, min, max) {
  return val < min ? min : val > max ? max : val;
}

/** Deterministic Mulberry32 PRNG for repeatable room-tone & SNR mixture synthesis. */
export function createSeededRng(seed = 20260791) {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Count non-finite values in any typed array or numeric list. */
export function countNonFiniteSamples(samples) {
  if (!samples || typeof samples.length !== "number") return 0;
  let bad = 0;
  for (let i = 0; i < samples.length; i++) {
    if (!Number.isFinite(samples[i])) bad += 1;
  }
  return bad;
}

/** Sanitize PCM into finite Float32Array clamped to [-1, 1], returning { pcm, nonFiniteCount }. */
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

export function rms(samples) {
  if (!samples || !samples.length) return 0;
  let sum = 0;
  for (let i = 0; i < samples.length; i++) {
    const v = Number.isFinite(samples[i]) ? samples[i] : 0;
    sum += v * v;
  }
  return Math.sqrt(sum / samples.length);
}

export function rmsDb(samples) {
  return 20 * Math.log10(rms(samples) + 1e-7);
}

export function normalizePeak(samples, targetPeak = 0.8) {
  const out = new Float32Array(samples.length);
  let peak = 0;
  for (let i = 0; i < samples.length; i++) {
    const a = Math.abs(Number.isFinite(samples[i]) ? samples[i] : 0);
    if (a > peak) peak = a;
  }
  const scale = peak > 1e-6 ? targetPeak / peak : 1;
  for (let i = 0; i < samples.length; i++) {
    const v = Number.isFinite(samples[i]) ? samples[i] : 0;
    out[i] = clamp(v * scale, -1, 1);
  }
  return out;
}

/** Cosine similarity between two equal-length vectors (returns 0 on zero-norm). */
export function cosineSimilarity(a, b) {
  if (!a || !b) return 0;
  const n = Math.min(a.length, b.length);
  if (n === 0) return 0;
  let sa = 0;
  let sb = 0;
  let sab = 0;
  for (let i = 0; i < n; i++) {
    const va = Number.isFinite(a[i]) ? a[i] : 0;
    const vb = Number.isFinite(b[i]) ? b[i] : 0;
    sa += va * va;
    sb += vb * vb;
    sab += va * vb;
  }
  const denom = Math.sqrt(sa * sb);
  return denom > 1e-12 ? sab / denom : 0;
}

export function waveformCorrelation(a, b) {
  return cosineSimilarity(a, b);
}

export function computeAudioStats(pcm, sampleRate = SAMPLE_RATE) {
  const n = pcm?.length || 0;
  let sumSq = 0;
  let peak = 0;
  let nonFiniteSamples = 0;
  for (let i = 0; i < n; i++) {
    const v = pcm[i];
    if (!Number.isFinite(v)) {
      nonFiniteSamples += 1;
      continue;
    }
    sumSq += v * v;
    const a = Math.abs(v);
    if (a > peak) peak = a;
  }
  const rmsVal = n > 0 ? Math.sqrt(sumSq / n) : 0;
  const rDb = 20 * Math.log10(rmsVal + 1e-7);
  const pDb = 20 * Math.log10(peak + 1e-7);
  return {
    sampleCount: n,
    durationSec: n / sampleRate,
    rms: rmsVal,
    peak,
    rmsDb: rDb,
    peakDb: pDb,
    crestDb: pDb - rDb,
    nonFiniteSamples,
    allFinite: nonFiniteSamples === 0,
  };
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
 * or sample rate, including LIST/JUNK chunks & WAVE_FORMAT_EXTENSIBLE) into 16 kHz mono Float32Array.
 */
export function parseWavToMono16k(arrayBuffer) {
  if (!arrayBuffer || arrayBuffer.byteLength < 44) {
    throw new Error("Audio buffer is too small to be a valid RIFF/WAVE file.");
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
    throw new Error("Unsupported file header (expected RIFF/WAVE).");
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

    offset = payloadStart + chunkSize + (chunkSize & 1);
  }

  if (!foundFmt || dataOffset < 0 || dataSize <= 0) {
    throw new Error("WAV file is missing required fmt or audio data chunks.");
  }
  if (numChannels < 1 || numChannels > 16 || sampleRate <= 0) {
    throw new Error(`Invalid WAV stream parameters (${numChannels} ch, ${sampleRate} Hz).`);
  }
  if (audioFormat !== 1 && audioFormat !== 3) {
    throw new Error(`Unsupported compressed WAV format code (${audioFormat}).`);
  }
  const bytesPerSample = bitsPerSample >> 3;
  if (![1, 2, 3, 4].includes(bytesPerSample)) {
    throw new Error(`Unsupported WAV bit depth (${bitsPerSample}-bit).`);
  }
  if (audioFormat === 3 && bytesPerSample !== 4) {
    throw new Error(`Unsupported IEEE float WAV bit depth (${bitsPerSample}-bit).`);
  }

  const frameSize = numChannels * bytesPerSample;
  const numFrames = Math.floor(dataSize / frameSize);
  const mono = new Float32Array(numFrames);

  for (let i = 0; i < numFrames; i++) {
    let acc = 0;
    const base = dataOffset + i * frameSize;
    for (let ch = 0; ch < numChannels; ch++) {
      const p = base + ch * bytesPerSample;
      let s = 0;
      if (audioFormat === 3 && bytesPerSample === 4) {
        s = dv.getFloat32(p, true);
      } else if (bytesPerSample === 1) {
        s = (dv.getUint8(p) - 128) / 128;
      } else if (bytesPerSample === 2) {
        s = dv.getInt16(p, true) / 32768;
      } else if (bytesPerSample === 3) {
        let iv = dv.getUint8(p) | (dv.getUint8(p + 1) << 8) | (dv.getUint8(p + 2) << 16);
        if (iv & 0x800000) iv |= 0xff000000;
        s = iv / 8388608;
      } else {
        s = dv.getInt32(p, true) / 2147483648;
      }
      acc += Number.isFinite(s) ? s : 0;
    }
    mono[i] = clamp(acc / numChannels, -1, 1);
  }

  return resampleLinear(mono, sampleRate, SAMPLE_RATE);
}

/** Encode mono Float32Array PCM into a standard 16-bit PCM RIFF/WAVE ArrayBuffer. */
export function encodeMonoWav(pcm, sampleRate = SAMPLE_RATE) {
  const n = pcm?.length || 0;
  const dataBytes = n * 2;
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
  dv.setUint32(24, sampleRate, true);
  dv.setUint32(28, sampleRate * 2, true);
  dv.setUint16(32, 2, true);
  dv.setUint16(34, 16, true);
  writeStr(36, "data");
  dv.setUint32(40, dataBytes, true);
  for (let i = 0; i < n; i++) {
    const s = clamp(Number.isFinite(pcm[i]) ? pcm[i] : 0, -1, 1);
    dv.setInt16(44 + i * 2, s < 0 ? Math.round(s * 32768) : Math.round(s * 32767), true);
  }
  return buf;
}

/**
 * Select the exact 3.0 s (48,000-sample) voiceprint window required by onnx/v2/enroll_fp16.onnx.
 * For captures >= 3.0 s (such as 5.0 s speaker enrollment), slides a 10 ms energy window to pick
 * the loudest 3.0 s voiced span (mirroring voxlock/core.py loud_sample). For shorter captures
 * (such as 1.0 s enrollment experiments), tiles smoothly with a short crossfade.
 */
export function fitVoxLockEnrollment(samplePcm) {
  const targetLen = VOXLOCK_ENROLL_SAMPLES;
  if (!samplePcm || samplePcm.length === 0) {
    return {
      enroll3s: new Float32Array(targetLen),
      startSample: 0,
      endSample: targetLen,
      inputDurationSec: 0,
      windowStartSec: 0,
      windowEndSec: 3.0,
      padded: true,
      rmsDb: -120,
    };
  }
  const { pcm } = sanitizePcm(samplePcm);
  if (pcm.length < targetLen) {
    const out = new Float32Array(targetLen);
    const fade = Math.min(320, Math.floor(pcm.length / 4));
    let dst = 0;
    while (dst < targetLen) {
      for (let i = 0; i < pcm.length && dst < targetLen; i++, dst++) {
        let g = 1;
        if (fade > 0 && i < fade && dst > fade) g = i / fade;
        out[dst] = pcm[i] * g;
      }
    }
    return {
      enroll3s: out,
      startSample: 0,
      endSample: pcm.length,
      inputDurationSec: +(pcm.length / SAMPLE_RATE).toFixed(2),
      windowStartSec: 0,
      windowEndSec: +(pcm.length / SAMPLE_RATE).toFixed(2),
      padded: true,
      rmsDb: +rmsDb(out).toFixed(1),
    };
  }

  const hop = 160; // 10 ms
  const maxFrames = Math.min(Math.floor(pcm.length / hop), 30 * 100);
  const winFrames = Math.floor(targetLen / hop); // 300 frames
  const frameE = new Float64Array(maxFrames);
  for (let f = 0; f < maxFrames; f++) {
    let e = 0;
    const off = f * hop;
    for (let j = 0; j < hop; j++) {
      const v = pcm[off + j];
      e += v * v;
    }
    frameE[f] = e / hop;
  }
  let cur = 0;
  for (let i = 0; i < winFrames; i++) cur += frameE[i];
  let best = cur;
  let bestIdx = 0;
  for (let i = 0; i + winFrames < maxFrames; i++) {
    cur += frameE[i + winFrames] - frameE[i];
    if (cur > best) {
      best = cur;
      bestIdx = i + 1;
    }
  }
  const startSample = bestIdx * hop;
  const enroll3s = pcm.slice(startSample, startSample + targetLen);
  return {
    enroll3s,
    startSample,
    endSample: startSample + targetLen,
    inputDurationSec: +(pcm.length / SAMPLE_RATE).toFixed(2),
    windowStartSec: +(startSample / SAMPLE_RATE).toFixed(2),
    windowEndSec: +((startSample + targetLen) / SAMPLE_RATE).toFixed(2),
    padded: false,
    rmsDb: +rmsDb(enroll3s).toFixed(1),
  };
}

/** Time-pool enroll_n [F=257, T=376] over T -> 257-dim normalized spectral voiceprint profile. */
export function poolEnrollSpectrogram(data, dims = [257, 376]) {
  const F = dims[0] || 257;
  const T = dims[1] || 376;
  const out = new Float32Array(F);
  if (!data || data.length < F * T) return out;
  for (let f = 0; f < F; f++) {
    let s = 0;
    const base = f * T;
    for (let t = 0; t < T; t++) {
      const v = data[base + t];
      if (Number.isFinite(v)) s += v;
    }
    out[f] = s / T;
  }
  return out;
}

/** Time-pool cross-attention keys k [32, 2, 64, 298] over T=298 -> 4096-dim voiceprint vector. */
export function poolCrossAttnKeys(data, dims = [32, 2, 64, 298]) {
  const B = dims[0] || 32;
  const H = dims[1] || 2;
  const D = dims[2] || 64;
  const T = dims[3] || 298;
  const channels = B * H * D;
  const out = new Float32Array(channels);
  if (!data || data.length < channels * T) return out;
  for (let c = 0; c < channels; c++) {
    let s = 0;
    const base = c * T;
    for (let t = 0; t < T; t++) {
      const v = data[base + t];
      if (Number.isFinite(v)) s += v;
    }
    out[c] = s / T;
  }
  return out;
}

/** Time-pool cross-attention values v [32, 2, 298, 64] over T=298 -> 4096-dim voiceprint vector. */
export function poolCrossAttnValues(data, dims = [32, 2, 298, 64]) {
  const B = dims[0] || 32;
  const H = dims[1] || 2;
  const T = dims[2] || 298;
  const D = dims[3] || 64;
  const out = new Float32Array(B * H * D);
  if (!data || data.length < B * H * T * D) return out;
  const bhCount = B * H;
  for (let bh = 0; bh < bhCount; bh++) {
    const baseBH = bh * T * D;
    const outBase = bh * D;
    for (let t = 0; t < T; t++) {
      const row = baseBH + t * D;
      for (let d = 0; d < D; d++) {
        const v = data[row + d];
        if (Number.isFinite(v)) out[outBase + d] += v;
      }
    }
    for (let d = 0; d < D; d++) out[outBase + d] /= T;
  }
  return out;
}

/** Summarize 32 band-level energies from a 4096-d pooled cross-attention vector (B=32, H=2, D=64). */
export function computeBandProfile32(pooled4096) {
  const bands = new Float32Array(VOXLOCK_NB);
  const stride = Math.floor((pooled4096?.length || 0) / VOXLOCK_NB);
  if (stride <= 0) return bands;
  for (let b = 0; b < VOXLOCK_NB; b++) {
    let sq = 0;
    const off = b * stride;
    for (let i = 0; i < stride; i++) {
      const v = pooled4096[off + i];
      sq += v * v;
    }
    bands[b] = Math.sqrt(sq / stride);
  }
  return bands;
}

/** Compute real numerical statistics and finite/NaN count for VoxLock enrollment tensors. */
export function summarizeVoiceprintTensors({ enrollN, k, v }) {
  function tensorStats(tensor) {
    const arr = tensor?.data || [];
    const dims = Array.from(tensor?.dims || []);
    let sum = 0;
    let sumSq = 0;
    let nanCount = 0;
    for (let i = 0; i < arr.length; i++) {
      const val = arr[i];
      if (!Number.isFinite(val)) {
        nanCount += 1;
        continue;
      }
      sum += val;
      sumSq += val * val;
    }
    const n = Math.max(1, arr.length - nanCount);
    const mean = sum / n;
    const variance = Math.max(0, sumSq / n - mean * mean);
    return {
      dims,
      elements: arr.length,
      l2Norm: +Math.sqrt(sumSq).toFixed(2),
      mean: +mean.toFixed(4),
      std: +Math.sqrt(variance).toFixed(4),
      nanCount,
    };
  }

  const enStats = tensorStats(enrollN);
  const kStats = tensorStats(k);
  const vStats = tensorStats(v);
  const enVec = poolEnrollSpectrogram(enrollN?.data, enStats.dims);
  const kVec = poolCrossAttnKeys(k?.data, kStats.dims);
  const vVec = poolCrossAttnValues(v?.data, vStats.dims);
  const bandEnergy = computeBandProfile32(vVec);

  return {
    enrollN: enStats,
    k: kStats,
    v: vStats,
    totalElements: enStats.elements + kStats.elements + vStats.elements,
    nanCount: enStats.nanCount + kStats.nanCount + vStats.nanCount,
    enVec,
    kVec,
    vVec,
    bandEnergy,
  };
}

/** Deterministic café / HVAC ambience generator (brownian noise + 60/120/180 Hz hum). */
export function synthesizeAmbience(length, { noiseLevel = 0.014, humLevel = 0.008, seed = 791 } = {}) {
  const out = new Float32Array(length);
  const rng = createSeededRng(seed);
  let lp = 0;
  let lp2 = 0;
  for (let i = 0; i < length; i++) {
    const white = rng() * 2 - 1;
    lp = 0.92 * lp + 0.08 * white;
    lp2 = 0.65 * lp2 + 0.35 * white;
    const t = i / SAMPLE_RATE;
    const hum =
      humLevel *
      (0.62 * Math.sin(2 * Math.PI * 60 * t) +
        0.26 * Math.sin(2 * Math.PI * 180 * t + 0.4) +
        0.12 * Math.sin(2 * Math.PI * 120 * t + 1.1));
    out[i] = clamp(noiseLevel * (0.75 * lp * 2.4 + 0.25 * lp2) + hum, -0.45, 0.45);
  }
  return out;
}

function placeFadedSegment(dest, src, srcOffset, dstStart, segLen, gain = 1.0) {
  if (!src || !src.length || segLen <= 0) return;
  const fade = Math.min(360, Math.floor(segLen / 5));
  for (let i = 0; i < segLen; i++) {
    const dstIdx = dstStart + i;
    if (dstIdx < 0 || dstIdx >= dest.length) continue;
    const srcIdx = ((srcOffset + i) % src.length + src.length) % src.length;
    let env = 1;
    if (fade > 0 && i < fade) env = i / fade;
    else if (fade > 0 && i > segLen - fade) env = (segLen - i) / fade;
    dest[dstIdx] += src[srcIdx] * gain * env;
  }
}

/**
 * Build a calibrated multi-talker SNR mixture from target & bystander clips with exact ground-truth
 * targetTrack, interfererTrack, ambience, and bystanderOnlyRanges (where target is silent while
 * bystander keeps talking) so SNR improvement and bystander suppression metrics are 100% honest.
 */
export function buildSnrMix(
  rawTarget,
  rawInterferer,
  {
    durationSec = 4.6,
    snrDb = 0,
    noiseLevel = 0.012,
    humLevel = 0.008,
    targetOffsetSec = 5.1,
    interfererOffsetSec = 0,
    bystanderOnly = false,
    seed = 202607,
  } = {},
) {
  const totalSamples = Math.max(SAMPLE_RATE, Math.round(durationSec * SAMPLE_RATE));
  const tgtNorm = normalizePeak(rawTarget, 0.72);
  const intNorm = normalizePeak(rawInterferer, 0.72);

  const targetTrack = new Float32Array(totalSamples);
  const interfererTrack = new Float32Array(totalSamples);
  const tOff = Math.round(targetOffsetSec * SAMPLE_RATE);
  const iOff = Math.round(interfererOffsetSec * SAMPLE_RATE);

  let bystanderOnlyRanges = [];
  if (bystanderOnly) {
    placeFadedSegment(
      interfererTrack,
      intNorm,
      iOff,
      Math.round(0.2 * SAMPLE_RATE),
      Math.round((durationSec - 0.4) * SAMPLE_RATE),
      0.72,
    );
    bystanderOnlyRanges = [[0.3, +(durationSec - 0.3).toFixed(2)]];
  } else {
    // Active target in first segment + brief tail; target pauses in [tGapStart..tGapEnd] while bystander keeps speaking
    const seg1Len = Math.round(durationSec * 0.48 * SAMPLE_RATE);
    const gapStartSec = +(0.15 + durationSec * 0.48).toFixed(2);
    const gapEndSec = +(durationSec - 0.85).toFixed(2);
    placeFadedSegment(targetTrack, tgtNorm, tOff, Math.round(0.15 * SAMPLE_RATE), seg1Len, 0.8);
    if (gapEndSec < durationSec - 0.25) {
      placeFadedSegment(
        targetTrack,
        tgtNorm,
        tOff + seg1Len + Math.round(0.3 * SAMPLE_RATE),
        Math.round(gapEndSec * SAMPLE_RATE),
        Math.round((durationSec - gapEndSec - 0.1) * SAMPLE_RATE),
        0.8,
      );
    }
    placeFadedSegment(
      interfererTrack,
      intNorm,
      iOff,
      Math.round(0.45 * SAMPLE_RATE),
      Math.round((durationSec - 0.75) * SAMPLE_RATE),
      0.8,
    );

    // Calibrate interferer gain strictly to target RMS over active target span for exact SNR (dB)
    const activeSlice = targetTrack.subarray(
      Math.round(0.2 * SAMPLE_RATE),
      Math.round(0.15 * SAMPLE_RATE) + seg1Len,
    );
    const intSlice = interfererTrack.subarray(
      Math.round(0.5 * SAMPLE_RATE),
      Math.min(totalSamples, Math.round(0.5 * SAMPLE_RATE) + seg1Len),
    );
    const tgtRms = rms(activeSlice);
    const intRms = rms(intSlice);
    if (tgtRms > 1e-6 && intRms > 1e-6) {
      const desiredIntRms = tgtRms / Math.pow(10, snrDb / 20);
      const scale = clamp(desiredIntRms / intRms, 0.05, 3.2);
      for (let i = 0; i < totalSamples; i++) interfererTrack[i] *= scale;
    }

    if (gapEndSec - gapStartSec >= 0.45) {
      bystanderOnlyRanges = [[+(gapStartSec + 0.1).toFixed(2), +(gapEndSec - 0.1).toFixed(2)]];
    }
  }

  const ambience = synthesizeAmbience(totalSamples, { noiseLevel, humLevel, seed });
  const mix = new Float32Array(totalSamples);
  let peak = 0;
  for (let i = 0; i < totalSamples; i++) {
    const v = targetTrack[i] + interfererTrack[i] + ambience[i];
    mix[i] = v;
    const a = Math.abs(v);
    if (a > peak) peak = a;
  }
  const headroom = peak > 0.96 ? 0.96 / peak : 1;
  if (headroom < 1) {
    for (let i = 0; i < totalSamples; i++) {
      mix[i] *= headroom;
      targetTrack[i] *= headroom;
      interfererTrack[i] *= headroom;
      ambience[i] *= headroom;
    }
  }

  return {
    mix,
    targetTrack,
    interfererTrack,
    ambience,
    durationSec: +(totalSamples / SAMPLE_RATE).toFixed(2),
    targetSnrDb: snrDb,
    bystanderOnlyRanges,
  };
}

/** Build one of the canonical Overview or Practical multi-talker scenarios from Speaker A & B. */
export function buildScenarioClip(scenario, rawSpeakerA, rawSpeakerB) {
  const isTargetA = scenario.targetSpeaker !== "speakerB";
  const targetRaw = isTargetA ? rawSpeakerA : rawSpeakerB;
  const interfRaw = isTargetA ? rawSpeakerB : rawSpeakerA;
  // Speaker A (JFK 11s): enroll [0..5s], conversation starts at 5.2s (completely disjoint words!)
  // Speaker B (LibriSpeech 4.91s): enroll full 4.91s, conversation plays full narrative
  const enrollClip = normalizePeak(
    targetRaw.slice(0, Math.min(ENROLL_CAPTURE_SAMPLES, targetRaw.length)),
    0.76,
  );
  const built = buildSnrMix(targetRaw, interfRaw, {
    durationSec: scenario.durationSec || 4.8,
    snrDb: scenario.snrDb ?? 0,
    noiseLevel: scenario.noiseLevel ?? 0.012,
    humLevel: scenario.humLevel ?? 0.008,
    targetOffsetSec: isTargetA ? 5.2 : 0,
    interfererOffsetSec: isTargetA ? 0 : 5.2,
    bystanderOnly: Boolean(scenario.bystanderOnly),
    seed: (scenario.id?.length || 7) * 1013 + (isTargetA ? 17 : 83),
  });
  return {
    ...built,
    enrollClip,
    targetSpeaker: scenario.targetSpeaker || "speakerA",
    targetLabel: isTargetA ? SPEAKER_FIXTURES.speakerA.shortName : SPEAKER_FIXTURES.speakerB.shortName,
    interfererLabel: isTargetA ? SPEAKER_FIXTURES.speakerB.shortName : SPEAKER_FIXTURES.speakerA.shortName,
    referenceText: isTargetA ? SPEAKER_FIXTURES.speakerA.referenceLate : SPEAKER_FIXTURES.speakerB.referenceFull,
  };
}

/**
 * Compute 50 ms frame energy telemetry comparing Room Mix vs VoxLock Isolated audio.
 */
export function computeFrameEnergyEnvelope(mixPcm, isoPcm, frameMs = 50) {
  const n = Math.min(mixPcm?.length || 0, isoPcm?.length || 0);
  const hop = Math.max(160, Math.round((frameMs / 1000) * SAMPLE_RATE));
  const frameCount = Math.floor(n / hop);
  const mixDb = new Float32Array(frameCount);
  const isoDb = new Float32Array(frameCount);
  const cutDb = new Float32Array(frameCount);
  let nanCount = 0;

  for (let f = 0; f < frameCount; f++) {
    let sm = 0;
    let si = 0;
    const off = f * hop;
    for (let j = 0; j < hop; j++) {
      const m = mixPcm[off + j];
      const v = isoPcm[off + j];
      if (!Number.isFinite(m) || !Number.isFinite(v)) {
        nanCount += 1;
        continue;
      }
      sm += m * m;
      si += v * v;
    }
    const dbM = 10 * Math.log10(sm / hop + 1e-10);
    const dbI = 10 * Math.log10(si / hop + 1e-10);
    mixDb[f] = dbM;
    isoDb[f] = dbI;
    cutDb[f] = dbM - dbI;
  }

  return {
    frameCount,
    frameMs,
    durationSec: +(n / SAMPLE_RATE).toFixed(2),
    mixDb,
    isoDb,
    cutDb,
    nanCount,
  };
}

/**
 * Measure honest acoustic isolation metrics: mix/isolated RMS, bystander-gap suppression (dB),
 * target waveform correlation, input/output SI-SNR (dB), and SNR improvement (delta dB).
 */
export function measureIsolationMetrics(
  roomMix,
  isolated,
  { targetTrack = null, bystanderOnlyRanges = [] } = {},
) {
  const n = Math.min(roomMix?.length || 0, isolated?.length || 0);
  let nans = 0;
  for (let i = 0; i < n; i++) {
    if (!Number.isFinite(isolated[i]) || !Number.isFinite(roomMix[i])) nans += 1;
  }

  const mixDb = rmsDb(roomMix);
  const isolatedDb = rmsDb(isolated);
  const targetCorr = targetTrack ? waveformCorrelation(isolated, targetTrack) : null;

  // Scale-invariant SNR (SI-SNR) against clean targetTrack when available and non-silent
  let inputSnrDb = null;
  let outputSnrDb = null;
  let snrImprovementDb = null;
  if (targetTrack && targetTrack.length >= n && rms(targetTrack) > 1e-4) {
    const computeSiSnr = (est, ref) => {
      let refE = 0;
      let dot = 0;
      for (let i = 0; i < n; i++) {
        refE += ref[i] * ref[i];
        dot += est[i] * ref[i];
      }
      if (refE < 1e-10) return null;
      const alpha = dot / refE;
      let sigE = 0;
      let errE = 0;
      for (let i = 0; i < n; i++) {
        const proj = alpha * ref[i];
        const err = est[i] - proj;
        sigE += proj * proj;
        errE += err * err;
      }
      return 10 * Math.log10((sigE + 1e-10) / (errE + 1e-10));
    };
    inputSnrDb = computeSiSnr(roomMix, targetTrack);
    outputSnrDb = computeSiSnr(isolated, targetTrack);
    if (inputSnrDb != null && outputSnrDb != null) {
      snrImprovementDb = +(outputSnrDb - inputSnrDb).toFixed(1);
      inputSnrDb = +inputSnrDb.toFixed(1);
      outputSnrDb = +outputSnrDb.toFixed(1);
    }
  }

  // Bystander suppression in ground-truth bystander-only intervals, or quietest 30% frames for uploads
  let bystanderCutDb = null;
  if (bystanderOnlyRanges && bystanderOnlyRanges.length > 0) {
    let sumM = 0;
    let sumI = 0;
    let count = 0;
    for (const [s0, s1] of bystanderOnlyRanges) {
      const i0 = clamp(Math.floor(s0 * SAMPLE_RATE), 0, n);
      const i1 = clamp(Math.floor(s1 * SAMPLE_RATE), i0, n);
      for (let i = i0; i < i1; i++) {
        sumM += roomMix[i] * roomMix[i];
        sumI += isolated[i] * isolated[i];
        count += 1;
      }
    }
    if (count > 0) {
      const dbM = 10 * Math.log10(sumM / count + 1e-12);
      const dbI = 10 * Math.log10(sumI / count + 1e-12);
      bystanderCutDb = +(dbM - dbI).toFixed(1);
    }
  } else if (n >= 1600) {
    const win = 800;
    const pairs = [];
    for (let off = 0; off + win <= n; off += win) {
      let em = 0;
      let ei = 0;
      for (let j = 0; j < win; j++) {
        em += roomMix[off + j] * roomMix[off + j];
        ei += isolated[off + j] * isolated[off + j];
      }
      pairs.push({ em: em / win, ei: ei / win });
    }
    pairs.sort((a, b) => a.ei - b.ei);
    const take = Math.max(1, Math.floor(pairs.length * 0.3));
    let sumM = 0;
    let sumI = 0;
    for (let i = 0; i < take; i++) {
      sumM += pairs[i].em;
      sumI += pairs[i].ei;
    }
    bystanderCutDb = +(
      10 * Math.log10(sumM / take + 1e-12) -
      10 * Math.log10(sumI / take + 1e-12)
    ).toFixed(1);
  }

  return {
    mixDb: +mixDb.toFixed(1),
    isolatedDb: +isolatedDb.toFixed(1),
    bystanderCutDb,
    targetCorr: targetCorr != null ? +targetCorr.toFixed(3) : null,
    inputSnrDb,
    outputSnrDb,
    snrImprovementDb,
    nans,
  };
}

/** Normalize English transcript text to lowercase word array for honest WER comparison. */
export function normalizeWords(text) {
  return String(text || "")
    .toLowerCase()
    .replace(/[^a-z0-9'\s]+/g, " ")
    .trim()
    .split(/\s+/)
    .filter(Boolean);
}

/** Word Error Rate (Levenshtein edit distance / reference word count) for Multi-Model Stage 2 ASR. */
export function computeWordErrorRate(referenceText, hypothesisText) {
  const ref = normalizeWords(referenceText);
  const hyp = normalizeWords(hypothesisText);
  if (ref.length === 0) {
    return { wer: hyp.length === 0 ? 0 : 1, edits: hyp.length, refWords: 0, hypWords: hyp.length };
  }
  const dp = Array.from({ length: ref.length + 1 }, () => new Uint16Array(hyp.length + 1));
  for (let i = 0; i <= ref.length; i++) dp[i][0] = i;
  for (let j = 0; j <= hyp.length; j++) dp[0][j] = j;
  for (let i = 1; i <= ref.length; i++) {
    for (let j = 1; j <= hyp.length; j++) {
      const cost = ref[i - 1] === hyp[j - 1] ? 0 : 1;
      dp[i][j] = Math.min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost);
    }
  }
  const edits = dp[ref.length][hyp.length];
  return {
    wer: +(edits / ref.length).toFixed(3),
    edits,
    refWords: ref.length,
    hypWords: hyp.length,
  };
}

/** Downsampled min/max/rms bins for crisp Canvas 2D waveform rendering. */
export function computeWaveformBins(pcm, numBins = 320) {
  const count = Math.max(16, Math.floor(numBins));
  const mins = new Float32Array(count);
  const maxs = new Float32Array(count);
  const peaks = new Float32Array(count);
  let maxPeak = 0;
  if (!pcm || !pcm.length) return { mins, maxs, peaks, maxPeak, count };
  const step = pcm.length / count;
  for (let b = 0; b < count; b++) {
    const i0 = Math.floor(b * step);
    const i1 = Math.max(i0 + 1, Math.min(pcm.length, Math.floor((b + 1) * step)));
    let lo = 1;
    let hi = -1;
    for (let i = i0; i < i1; i++) {
      const v = Number.isFinite(pcm[i]) ? pcm[i] : 0;
      if (v < lo) lo = v;
      if (v > hi) hi = v;
    }
    mins[b] = lo;
    maxs[b] = hi;
    const p = Math.max(Math.abs(lo), Math.abs(hi));
    peaks[b] = p;
    if (p > maxPeak) maxPeak = p;
  }
  return { mins, maxs, peaks, maxPeak, count };
}

/** Strip non-printable control characters while preserving tabs and normalized newlines. */
export function sanitizeExportText(value) {
  return String(value ?? "")
    .replace(/\r\n?/g, "\n")
    .replace(/[\u0000-\u0008\u000b\u000c\u000e-\u001f\u007f]/g, "");
}

/**
 * OWASP CSV formula-injection guard: neutralizes cells beginning with =, +, -, @, TAB, or CR
 * (including after leading whitespace) with a leading single quote, then applies RFC 4180 quoting.
 */
export function escapeCsvCell(value) {
  const clean = sanitizeExportText(value);
  const dangerous = /^[\t\r\n ]*[=+\-@]/.test(clean) || /^[\t\r]/.test(clean);
  const safe = dangerous ? `'${clean}` : clean;
  if (/[",\n\r]/.test(safe)) {
    return `"${safe.replace(/"/g, '""')}"`;
  }
  return safe;
}

/** Format rows into RFC 4180 CRLF CSV (always emits header row even for 0 rows). */
export function formatCsvRows(rows, columns) {
  const header = columns.map(escapeCsvCell).join(",");
  if (!Array.isArray(rows) || rows.length === 0) return `${header}\r\n`;
  const lines = [header];
  for (const row of rows) {
    lines.push(columns.map((col) => escapeCsvCell(row?.[col] ?? "")).join(","));
  }
  return `${lines.join("\r\n")}\r\n`;
}

/** Build structured JSON telemetry export with verified VoxLock model metadata. */
export function formatJsonExport(payload) {
  return JSON.stringify(
    {
      hfModel: HF_MODEL_ID,
      task: MODEL_TASK,
      upstreamPipelineTag: UPSTREAM_PIPELINE_TAG,
      runtime: MODEL_RUNTIME,
      dtype: MODEL_DTYPE,
      license: MODEL_LICENSE,
      sizeMB: MODEL_SIZE_MB,
      exportedAt: new Date().toISOString(),
      ...payload,
    },
    null,
    2,
  );
}

/**
 * Build a full-sentence crosstalk mix for Multi-Model Stage 1 -> Stage 2 ASR evaluation:
 * preserves the complete spoken sentence of the target speaker while overlapping an interfering
 * bystander across both the active speech and a trailing bystander-only tail so WER and leaked
 * background words are directly measurable before and after VoxLock isolation.
 */
export function buildFullSentenceCrosstalkClip(
  rawSpeakerA,
  rawSpeakerB,
  { targetSpeaker = "speakerB", snrDb = -2, noiseLevel = 0.012, humLevel = 0.008 } = {},
) {
  const isTargetA = targetSpeaker === "speakerA";
  const spkA = normalizePeak(rawSpeakerA, 0.72);
  const spkB = normalizePeak(rawSpeakerB, 0.72);

  // Target clip: Speaker B plays full 4.91s LibriSpeech sentence; Speaker A plays JFK climax [5.2..11.0s]
  const targetSpeech = isTargetA ? spkA.slice(Math.round(5.2 * SAMPLE_RATE)) : spkB;
  const interfSpeech = isTargetA ? spkB : spkA.slice(Math.round(5.2 * SAMPLE_RATE));
  const enrollClip = isTargetA
    ? spkA.slice(0, Math.min(ENROLL_CAPTURE_SAMPLES, spkA.length))
    : spkB.slice(0, Math.min(ENROLL_CAPTURE_SAMPLES, spkB.length));

  const leadPad = Math.round(0.15 * SAMPLE_RATE);
  const tailGap = Math.round(1.25 * SAMPLE_RATE);
  const totalSamples = leadPad + targetSpeech.length + tailGap;
  const targetTrack = new Float32Array(totalSamples);
  const interfererTrack = new Float32Array(totalSamples);

  placeFadedSegment(targetTrack, targetSpeech, 0, leadPad, targetSpeech.length, 0.8);
  placeFadedSegment(
    interfererTrack,
    interfSpeech,
    0,
    Math.round(0.3 * SAMPLE_RATE),
    totalSamples - Math.round(0.45 * SAMPLE_RATE),
    0.8,
  );

  const tgtRms = rms(targetTrack.subarray(leadPad, leadPad + targetSpeech.length));
  const intRms = rms(interfererTrack.subarray(leadPad, leadPad + targetSpeech.length));
  if (tgtRms > 1e-6 && intRms > 1e-6) {
    const scale = clamp((tgtRms / Math.pow(10, snrDb / 20)) / intRms, 0.05, 3.2);
    for (let i = 0; i < totalSamples; i++) interfererTrack[i] *= scale;
  }

  const ambience = synthesizeAmbience(totalSamples, {
    noiseLevel,
    humLevel,
    seed: isTargetA ? 20260791 : 20260792,
  });
  const mix = new Float32Array(totalSamples);
  let peak = 0;
  for (let i = 0; i < totalSamples; i++) {
    mix[i] = targetTrack[i] + interfererTrack[i] + ambience[i];
    const a = Math.abs(mix[i]);
    if (a > peak) peak = a;
  }
  const headroom = peak > 0.96 ? 0.96 / peak : 1;
  if (headroom < 1) {
    for (let i = 0; i < totalSamples; i++) {
      mix[i] *= headroom;
      targetTrack[i] *= headroom;
      interfererTrack[i] *= headroom;
    }
  }

  const gapStart = +((leadPad + targetSpeech.length + 0.1 * SAMPLE_RATE) / SAMPLE_RATE).toFixed(2);
  const gapEnd = +((totalSamples - 0.15 * SAMPLE_RATE) / SAMPLE_RATE).toFixed(2);
  return {
    mix,
    targetTrack,
    interfererTrack,
    enrollClip,
    durationSec: +(totalSamples / SAMPLE_RATE).toFixed(2),
    bystanderOnlyRanges: [[gapStart, gapEnd]],
    targetLabel: isTargetA ? SPEAKER_FIXTURES.speakerA.shortName : SPEAKER_FIXTURES.speakerB.shortName,
    interfererLabel: isTargetA ? SPEAKER_FIXTURES.speakerB.shortName : SPEAKER_FIXTURES.speakerA.shortName,
    referenceText: isTargetA ? SPEAKER_FIXTURES.speakerA.referenceLate : SPEAKER_FIXTURES.speakerB.referenceFull,
  };
}
