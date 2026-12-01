// Pure, zero-DOM core DSP, WAV I/O, bot_state tensor builder, turn-taking policy engine,
// duration/threshold tuner, acoustic stress perturbation suite, Silero VAD -> Pipecat fusion,
// and OWASP formula-safe CSV/JSON exporters for models/pipecat-backchannel-detector/.
//
// Grounding (verified from HF /api/models/pipecat-ai/backchannel-detector?blobs=true, README.md, model.json):
//   HF Repo ID    : pipecat-ai/backchannel-detector (revision 4896f4774cdf1a9c5b581b0cd4a0c4000e8bb854)
//   License       : bsd-2-clause (BSD-2-Clause)
//   Task          : audio-classification (streaming conversational turn-taking / backchannel detection)
//   ONNX Artifact : backchannel-fp32.onnx (3,869,783 B = 3.87 MB decimal, catalogue sizeMB 3.9)
//   Precision Note: backchannel-int8.onnx (2,330,269 B = 2.33 MB) emits ConvInteger(10) '/Conv_quant'
//                   unsupported by onnxruntime-web 1.21.0 WASM EP; fp32 loads cleanly in ~14 ms.
//   Architecture  : 734K params — causal 80-mel (n_fft=512, win=400, hop=160) + dilated Conv1D
//                   encoder (d_model=128, dilations [1,2,4,8]) -> 2-layer GRU (hidden=192) + 8-dim bot_state.
//   Chunking      : 40 ms chunks (640 samples @ 16 kHz) -> 2 x 20 ms frames per call.
//   Outputs       : intent [1,2,5] softmax (continuer, assessment, negative, floor_take, non_speech),
//                   vad [1,2] auxiliary voice activity, vap [1,2,8] future user/bot activity projection.
//   Multi-model   : Stage 1 Silero VAD v5 (onnx-community/silero-vad, 2,243,022 B = 2.24 MB fp32, MIT,
//                   reusing ../silero-vad/worker.js) -> Stage 2 Pipecat Backchannel Detector (3.87 MB fp32),
//                   combined 6.11 MB (~6.1 MB).

export const HF_MODEL_ID = "pipecat-ai/backchannel-detector";
export const MODEL_REVISION = "4896f4774cdf1a9c5b581b0cd4a0c4000e8bb854";
export const MODEL_LICENSE = "bsd-2-clause";
export const MODEL_DTYPE = "fp32";
export const MODEL_RUNTIME = "onnxruntime-web";
export const MODEL_SIZE_BYTES = 3_869_783;
export const MODEL_SIZE_MB = 3.87;
export const CATALOG_SIZE_MB = 3.9;
export const MODEL_PARAMS = "734K";

export const SILERO_MODEL_ID = "onnx-community/silero-vad";
export const SILERO_LICENSE = "mit";
export const SILERO_DTYPE = "fp32";
export const SILERO_SIZE_BYTES = 2_243_022;
export const SILERO_SIZE_MB = 2.24;
export const COMBINED_SIZE_MB = 6.1; // 3.87 + 2.24 = 6.11 MB -> 6.1 MB

export const SAMPLE_RATE = 16000;
export const CHUNK_SAMPLES = 640; // 40 ms @ 16 kHz
export const FRAMES_PER_CHUNK = 2; // 20 ms per frame
export const FRAME_MS = 20;
export const FRAME_SEC = FRAME_MS / 1000;
export const MAX_UPLOAD_BYTES = 32 * 1024 * 1024;
export const MAX_CLIP_DURATION_SEC = 25;

export const STATE_SHAPES = Object.freeze({
  audio_cache: [1, 240],
  stem_cache: [1, 80, 4],
  block0_cache: [1, 128, 4],
  block1_cache: [1, 128, 8],
  block2_cache: [1, 128, 16],
  block3_cache: [1, 128, 32],
  gru_state: [2, 1, 192],
});

export const INTENT_CLASSES = Object.freeze([
  {
    index: 0,
    key: "continuer",
    label: "Continuer",
    group: "backchannel",
    hint: "mm-hmm / uh-huh — user signals agent to continue",
  },
  {
    index: 1,
    key: "assessment",
    label: "Assessment",
    group: "backchannel",
    hint: "right / got it — brief appreciative acknowledgment",
  },
  {
    index: 2,
    key: "negative",
    label: "Negative",
    group: "barge-in",
    hint: "no / wait — user pushes back against agent",
  },
  {
    index: 3,
    key: "floor_take",
    label: "Floor Take",
    group: "barge-in",
    hint: "actually / hold on — sustained turn grab",
  },
  {
    index: 4,
    key: "non_speech",
    label: "Non-Speech",
    group: "silence",
    hint: "silence / pause / room tone",
  },
]);

export const VAP_HORIZONS = Object.freeze([
  { index: 0, speaker: "user", label: "User 0–0.2 s" },
  { index: 1, speaker: "user", label: "User 0.2–0.6 s" },
  { index: 2, speaker: "user", label: "User 0.6–1.2 s" },
  { index: 3, speaker: "user", label: "User 1.2–2.0 s" },
  { index: 4, speaker: "bot", label: "Bot 0–0.2 s" },
  { index: 5, speaker: "bot", label: "Bot 0.2–0.6 s" },
  { index: 6, speaker: "bot", label: "Bot 0.6–1.2 s" },
  { index: 7, speaker: "bot", label: "Bot 1.2–2.0 s" },
]);

export const VERDICT_META = Object.freeze({
  backchannel: {
    code: "backchannel",
    label: "Backchannel",
    action: "Keep Agent Talking",
    tone: "good",
    description: "Short conversational acknowledgment (continuer + assessment); do not abort TTS.",
  },
  "barge-in": {
    code: "barge-in",
    label: "Floor Barge-In",
    action: "Stop Agent & Yield Floor",
    tone: "bad",
    description: "Sustained turn grab or pushback (negative + floor_take); interrupt agent immediately.",
  },
  silence: {
    code: "silence",
    label: "Silence / Pause",
    action: "Listening · Hold State",
    tone: "muted",
    description: "No active speech intent above gate (non_speech dominant); keep listening.",
  },
});

// Existing ledgered repo audio assets ONLY (zero new binary audio files committed).
const LIBRI_WAV_URL = new URL(
  "../whisper-speech-to-text/libri-61-70968-0000-16k-mono.wav",
  import.meta.url,
).href;
const JFK_WAV_URL = new URL("../whisper-speech-to-text/jfk.wav", import.meta.url).href;

export const PRESET_CLIPS = Object.freeze([
  {
    id: "short-ack-350ms",
    label: "Short Ack Slice (350 ms · LibriSpeech)",
    shortLabel: "Short Ack (350 ms)",
    kind: "slice-wav",
    url: LIBRI_WAV_URL,
    speechOffsetSec: 0.42,
    speechDurationSec: 0.35,
    leadSilenceSec: 0.5,
    tailSilenceSec: 0.95,
    durationHint: 1.8,
    expectedRole: "Short 350 ms voiced acknowledgment inside a 1.8 s listening window.",
    attribution:
      "350 ms slice of LibriSpeech test-clean 61-70968-0000 (Paul-Gabriel Wiener, OpenSLR SLR12, CC BY 4.0) via models/whisper-speech-to-text/",
  },
  {
    id: "sustained-barge-1800ms",
    label: "Sustained Turn Grab (1.8 s · LibriSpeech)",
    shortLabel: "Turn Grab (1.8 s)",
    kind: "slice-wav",
    url: LIBRI_WAV_URL,
    speechOffsetSec: 0.2,
    speechDurationSec: 1.8,
    leadSilenceSec: 0.35,
    tailSilenceSec: 0.65,
    durationHint: 2.8,
    expectedRole: "Sustained 1.8 s continuous user utterance interrupting an active voice agent.",
    attribution:
      "1.8 s slice of LibriSpeech test-clean 61-70968-0000 (Paul-Gabriel Wiener, OpenSLR SLR12, CC BY 4.0)",
  },
  {
    id: "jfk-two-turn",
    label: "Two-Turn Speech + Pause (4.2 s · JFK)",
    shortLabel: "Two-Turn JFK (4.2 s)",
    kind: "slice-wav",
    url: JFK_WAV_URL,
    speechOffsetSec: 0.0,
    speechDurationSec: 4.2,
    leadSilenceSec: 0.0,
    tailSilenceSec: 0.0,
    durationHint: 4.2,
    expectedRole: "Spoken phrase followed by natural pause and continuation (tests pause vs floor grab).",
    attribution:
      "Excerpt of John F. Kennedy inaugural address (20 Jan 1961, public domain U.S. government work via models/whisper-speech-to-text/jfk.wav)",
  },
  {
    id: "libri-full",
    label: "Full Continuous Speech (4.9 s · LibriSpeech)",
    shortLabel: "LibriSpeech Full (4.9 s)",
    kind: "wav",
    url: LIBRI_WAV_URL,
    speechOffsetSec: 0.0,
    speechDurationSec: null,
    leadSilenceSec: 0.0,
    tailSilenceSec: 0.0,
    durationHint: 4.91,
    expectedRole: "Continuous full-sentence floor take with high speech density.",
    attribution:
      "LibriSpeech test-clean 61-70968-0000 (Paul-Gabriel Wiener, OpenSLR SLR12, CC BY 4.0)",
  },
  {
    id: "synth-ack-murmur",
    label: "Procedural Voiced Ack (350 ms · JS PCM)",
    shortLabel: "Procedural Ack (350 ms)",
    kind: "synth-ack",
    url: null,
    durationHint: 1.8,
    expectedRole: "Deterministic two-syllable soft voiced murmur ('mm-hmm' envelope) in memory.",
    attribution: "Deterministic in-memory 16 kHz Float32 nasal/formant backchannel probe",
  },
  {
    id: "quiet-pause",
    label: "Quiet Room Pause (1.6 s · JS PCM)",
    shortLabel: "Quiet Room Pause (1.6 s)",
    kind: "synth-silence",
    url: null,
    durationHint: 1.6,
    expectedRole: "Low-level -58 dBFS room floor verifying clean Silence / Pause detection.",
    attribution: "Deterministic in-memory 16 kHz Float32 quiet room-tone probe",
  },
]);

export const DURATION_LADDER_MS = Object.freeze([250, 350, 650, 1200, 1800]);

export const THRESHOLD_SWEEP_STEPS = Object.freeze([
  0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90,
]);

export const STRESS_CONDITIONS = Object.freeze([
  {
    id: "clean",
    label: "Clean Baseline",
    category: "baseline",
    detail: "Unmodified 16 kHz mono reference signal.",
  },
  {
    id: "babble-noise",
    label: "Background Noise (+6 dB SNR)",
    category: "noise",
    detail: "Speech-band café/office babble + 60/180 Hz HVAC hum mixed at configured SNR.",
  },
  {
    id: "speed-fast",
    label: "Fast Cadence (1.30× speed)",
    category: "speed",
    detail: "Time-compressed rapid delivery shortening voiced duration and shifting pitch up.",
  },
  {
    id: "speed-slow",
    label: "Slow Cadence (0.78× speed)",
    category: "speed",
    detail: "Time-stretched hesitant delivery elongating voiced syllables and lowering pitch.",
  },
  {
    id: "clip-overlap",
    label: "Clip Overlap (-3 dB Crosstalk)",
    category: "overlap",
    detail: "Overlapping second speaker bleed (JFK / LibriSpeech crosstalk) during the turn window.",
  },
  {
    id: "telephony-band",
    label: "Phone Bandpass + Soft Clip",
    category: "channel",
    detail: "300–3400 Hz narrowband telephony filter with +8 dB drive soft clipping.",
  },
]);

// ── Math & PRNG Utilities ─────────────────────────────────────────────────────

export function clamp(val, min, max) {
  if (!Number.isFinite(val)) return min;
  return val < min ? min : val > max ? max : val;
}

export function createSeededRng(seed = 20261201) {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Convert a probability p in [0, 1] into a finite log-odds logit ln(p / (1 - p)).
 * Useful for inspecting head separation alongside softmax probabilities.
 */
export function probToLogOdds(p, eps = 1e-6) {
  if (!Number.isFinite(p)) return Number.NaN;
  const c = clamp(p, eps, 1 - eps);
  return Math.log(c / (1 - c));
}

export function countNonFiniteSamples(samples) {
  if (!samples || typeof samples.length !== "number") return 0;
  let bad = 0;
  for (let i = 0; i < samples.length; i++) {
    if (!Number.isFinite(samples[i])) bad++;
  }
  return bad;
}

export function sanitizePcm(samples) {
  if (!samples || samples.length === 0) {
    return { pcm: new Float32Array(0), nonFiniteCount: 0 };
  }
  const out = new Float32Array(samples.length);
  let nonFiniteCount = 0;
  for (let i = 0; i < samples.length; i++) {
    const v = samples[i];
    if (!Number.isFinite(v)) {
      nonFiniteCount++;
      out[i] = 0;
    } else {
      out[i] = v < -1 ? -1 : v > 1 ? 1 : v;
    }
  }
  return { pcm: out, nonFiniteCount };
}

export function computeAudioStats(pcm, sampleRate = SAMPLE_RATE) {
  const n = pcm?.length || 0;
  const nonFiniteSamples = countNonFiniteSamples(pcm);
  let sumSq = 0;
  let peak = 0;
  let zcr = 0;
  let prev = 0;
  for (let i = 0; i < n; i++) {
    const v = Number.isFinite(pcm[i]) ? pcm[i] : 0;
    sumSq += v * v;
    const a = Math.abs(v);
    if (a > peak) peak = a;
    if (i > 0 && (v >= 0) !== (prev >= 0)) zcr++;
    prev = v;
  }
  const rmsVal = n > 0 ? Math.sqrt(sumSq / n) : 0;
  const rmsDb = 20 * Math.log10(rmsVal + 1e-7);
  const peakDb = 20 * Math.log10(peak + 1e-7);
  return {
    samples: n,
    durationSec: n / sampleRate,
    rms: +rmsVal.toFixed(5),
    peak: +peak.toFixed(5),
    rmsDb: +rmsDb.toFixed(1),
    peakDb: +peakDb.toFixed(1),
    crestDb: +(peakDb - rmsDb).toFixed(1),
    zcrHz: n > 1 ? +((zcr / (n / sampleRate)) * 0.5).toFixed(1) : 0,
    nonFiniteSamples,
    allFinite: nonFiniteSamples === 0,
  };
}

export function computeWaveformBins(pcm, numBins = 240) {
  const count = Math.max(16, Math.floor(numBins));
  const mins = new Float32Array(count);
  const maxs = new Float32Array(count);
  const peaks = new Float32Array(count);
  if (!pcm || pcm.length === 0) return { mins, maxs, peaks, maxPeak: 0 };
  const step = pcm.length / count;
  let maxPeak = 0;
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
  return { mins, maxs, peaks, maxPeak };
}

// ── Multi-Bit-Depth WAV Codec & Resampling ────────────────────────────────────

export function resampleLinear(pcm, srcRate, dstRate = SAMPLE_RATE) {
  if (!Number.isFinite(srcRate) || srcRate <= 0) {
    throw new Error(`Invalid source sample rate: ${srcRate}`);
  }
  if (!Number.isFinite(dstRate) || dstRate <= 0) {
    throw new Error(`Invalid target sample rate: ${dstRate}`);
  }
  if (!pcm || pcm.length === 0) return new Float32Array(0);
  if (srcRate === dstRate) {
    return pcm instanceof Float32Array ? pcm.slice() : Float32Array.from(pcm);
  }
  const ratio = srcRate / dstRate;
  const outLen = Math.max(1, Math.round(pcm.length / ratio));
  const out = new Float32Array(outLen);
  for (let i = 0; i < outLen; i++) {
    const pos = i * ratio;
    const idx = Math.floor(pos);
    const frac = pos - idx;
    const s0 = Number.isFinite(pcm[idx]) ? pcm[idx] : 0;
    const s1 = Number.isFinite(pcm[Math.min(idx + 1, pcm.length - 1)])
      ? pcm[Math.min(idx + 1, pcm.length - 1)]
      : 0;
    out[i] = clamp(s0 + (s1 - s0) * frac, -1, 1);
  }
  return out;
}

/**
 * Parse uncompressed 8/16/24/32-bit PCM or 32-bit IEEE float WAV into 16 kHz mono Float32Array.
 */
export function parseWavToMono16k(arrayBuffer) {
  if (!(arrayBuffer instanceof ArrayBuffer) || arrayBuffer.byteLength < 44) {
    throw new Error("Invalid WAV file (header shorter than 44 bytes).");
  }
  const dv = new DataView(arrayBuffer);
  const riff = String.fromCharCode(dv.getUint8(0), dv.getUint8(1), dv.getUint8(2), dv.getUint8(3));
  const wave = String.fromCharCode(dv.getUint8(8), dv.getUint8(9), dv.getUint8(10), dv.getUint8(11));
  if (riff !== "RIFF" || wave !== "WAVE") {
    throw new Error("Not a RIFF/WAVE audio file.");
  }

  let off = 12;
  let audioFormat = 1;
  let numChannels = 1;
  let sampleRate = SAMPLE_RATE;
  let bitsPerSample = 16;
  let dataOffset = -1;
  let dataLength = 0;

  while (off + 8 <= arrayBuffer.byteLength) {
    const chunkId = String.fromCharCode(
      dv.getUint8(off),
      dv.getUint8(off + 1),
      dv.getUint8(off + 2),
      dv.getUint8(off + 3),
    );
    const chunkSize = dv.getUint32(off + 4, true);
    if (chunkId === "fmt " && off + 8 + 16 <= arrayBuffer.byteLength) {
      audioFormat = dv.getUint16(off + 8, true);
      numChannels = dv.getUint16(off + 10, true);
      sampleRate = dv.getUint32(off + 12, true);
      bitsPerSample = dv.getUint16(off + 22, true);
    } else if (chunkId === "data") {
      dataOffset = off + 8;
      dataLength = Math.min(chunkSize, arrayBuffer.byteLength - dataOffset);
      break;
    }
    off += 8 + chunkSize + (chunkSize & 1);
  }

  if (dataOffset < 0 || dataLength <= 0) {
    throw new Error("WAV file contains no audio data chunk.");
  }
  if (audioFormat !== 1 && audioFormat !== 3) {
    throw new Error(`Unsupported WAV format code (${audioFormat}); expected PCM or IEEE float.`);
  }
  const bytesPerSample = bitsPerSample >> 3;
  if (![1, 2, 3, 4].includes(bytesPerSample)) {
    throw new Error(`Unsupported WAV bit depth (${bitsPerSample}-bit).`);
  }
  const channels = Math.max(1, numChannels);
  const frameStride = channels * bytesPerSample;
  const numFrames = Math.floor(dataLength / frameStride);
  const mono = new Float32Array(numFrames);

  for (let i = 0; i < numFrames; i++) {
    let sum = 0;
    const base = dataOffset + i * frameStride;
    for (let ch = 0; ch < channels; ch++) {
      const p = base + ch * bytesPerSample;
      let val = 0;
      if (audioFormat === 3 && bytesPerSample === 4) {
        val = dv.getFloat32(p, true);
      } else if (bytesPerSample === 1) {
        val = (dv.getUint8(p) - 128) / 128;
      } else if (bytesPerSample === 2) {
        val = dv.getInt16(p, true) / 32768;
      } else if (bytesPerSample === 3) {
        let iv = dv.getUint8(p) | (dv.getUint8(p + 1) << 8) | (dv.getUint8(p + 2) << 16);
        if (iv & 0x800000) iv |= 0xff000000;
        val = iv / 8388608;
      } else {
        val = dv.getInt32(p, true) / 2147483648;
      }
      sum += Number.isFinite(val) ? val : 0;
    }
    mono[i] = clamp(sum / channels, -1, 1);
  }

  return resampleLinear(mono, sampleRate, SAMPLE_RATE);
}

export function encodeMonoWav(pcm, sampleRate = SAMPLE_RATE) {
  const n = pcm?.length || 0;
  const dataBytes = n * 2;
  const buf = new ArrayBuffer(44 + dataBytes);
  const dv = new DataView(buf);
  const writeStr = (off, s) => {
    for (let i = 0; i < s.length; i++) dv.setUint8(off + i, s.charCodeAt(i));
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

// ── Speech Slicing & Procedural In-Memory Audio Probes ────────────────────────

export function sliceRangeSec(pcm, startSec, endSec, sampleRate = SAMPLE_RATE) {
  if (!pcm || pcm.length === 0) return new Float32Array(0);
  const i0 = clamp(Math.floor((startSec || 0) * sampleRate), 0, pcm.length);
  const i1 = endSec == null ? pcm.length : clamp(Math.floor(endSec * sampleRate), i0, pcm.length);
  return pcm.slice(i0, i1);
}

/**
 * Extract a clean speech window of `durationMs` from a source recording, padded with soft
 * room tone before and after, with short cosine edge ramps to avoid click transients.
 */
export function buildDurationSliceClip(
  sourcePcm,
  {
    durationMs = 350,
    speechOffsetSec = 0.42,
    leadSilenceSec = 0.45,
    tailSilenceSec = 0.85,
    roomFloor = 0.0012,
    seed = 701,
    sampleRate = SAMPLE_RATE,
  } = {},
) {
  const durSec = clamp(durationMs, 100, 10000) / 1000;
  const leadN = Math.round(Math.max(0, leadSilenceSec) * sampleRate);
  const segN = Math.round(durSec * sampleRate);
  const tailN = Math.round(Math.max(0, tailSilenceSec) * sampleRate);
  const totalN = leadN + segN + tailN;
  const out = new Float32Array(totalN);
  const rng = createSeededRng(seed + Math.round(durationMs));

  let lp = 0;
  for (let i = 0; i < totalN; i++) {
    const w = rng() * 2 - 1;
    lp = 0.88 * lp + 0.12 * w;
    out[i] = lp * roomFloor * 2.2;
  }

  if (sourcePcm && sourcePcm.length > 0) {
    const srcOff = clamp(Math.floor(speechOffsetSec * sampleRate), 0, Math.max(0, sourcePcm.length - 1));
    const fadeN = Math.min(240, Math.floor(segN / 5)); // 15 ms cosine fade
    for (let i = 0; i < segN; i++) {
      const s = sourcePcm[(srcOff + i) % sourcePcm.length];
      let env = 1;
      if (fadeN > 0 && i < fadeN) {
        env = 0.5 * (1 - Math.cos((Math.PI * i) / fadeN));
      } else if (fadeN > 0 && i >= segN - fadeN) {
        env = 0.5 * (1 - Math.cos((Math.PI * (segN - 1 - i)) / fadeN));
      }
      out[leadN + i] = clamp(out[leadN + i] + s * env, -0.98, 0.98);
    }
  }

  return out;
}

/**
 * Deterministic in-memory voiced two-syllable backchannel murmur ("mm-hmm" envelope, 350 ms)
 * inside a 1.8 s window, zero committed audio binaries.
 */
export function generateBackchannelProbe({
  totalSec = 1.8,
  ackStartSec = 0.52,
  ackDurSec = 0.35,
  sampleRate = SAMPLE_RATE,
  seed = 1337,
} = {}) {
  const n = Math.max(CHUNK_SAMPLES, Math.round(totalSec * sampleRate));
  const out = new Float32Array(n);
  const rng = createSeededRng(seed);
  let lp = 0;
  let phase1 = 0;
  let phase2 = 0;
  let phase3 = 0;

  for (let i = 0; i < n; i++) {
    const t = i / sampleRate;
    const w = rng() * 2 - 1;
    lp = 0.9 * lp + 0.1 * w;
    let sample = lp * 0.0014;

    if (t >= ackStartSec && t <= ackStartSec + ackDurSec) {
      const u = (t - ackStartSec) / ackDurSec; // 0..1 across two nasal syllables
      const syl1 = Math.exp(-Math.pow((u - 0.28) / 0.17, 2));
      const syl2 = 1.15 * Math.exp(-Math.pow((u - 0.72) / 0.21, 2));
      const env = Math.min(1, syl1 + syl2);
      // Rising-then-settling F0 typical of "mm-hmm" (142 Hz -> 182 Hz)
      const f0 = 142 + 40 * Math.pow(u, 1.3);
      phase1 += (2 * Math.PI * f0) / sampleRate;
      phase2 += (2 * Math.PI * (f0 * 2.0)) / sampleRate;
      phase3 += (2 * Math.PI * (f0 * 3.0)) / sampleRate;
      const formant1 = Math.sin(2 * Math.PI * 340 * t);
      const formant2 = Math.sin(2 * Math.PI * 1120 * t);
      const voiced =
        0.48 * Math.sin(phase1) +
        0.26 * Math.sin(phase2) +
        0.14 * Math.sin(phase3) +
        0.08 * formant1 * Math.sin(phase1) +
        0.04 * formant2 * Math.sin(phase2);
      sample += env * 0.32 * voiced;
    }
    out[i] = clamp(sample, -0.95, 0.95);
  }
  return out;
}

/**
 * Deterministic low-level quiet room floor (-58 dBFS) for Silence / Pause testing.
 */
export function generateQuietPause({ totalSec = 1.6, sampleRate = SAMPLE_RATE, seed = 4242 } = {}) {
  const n = Math.max(CHUNK_SAMPLES, Math.round(totalSec * sampleRate));
  const out = new Float32Array(n);
  const rng = createSeededRng(seed);
  let lp = 0;
  for (let i = 0; i < n; i++) {
    const w = rng() * 2 - 1;
    lp = 0.91 * lp + 0.09 * w;
    out[i] = clamp(lp * 0.0022, -0.02, 0.02);
  }
  return out;
}

// ── Bot-State Tensor Construction (Exact HF Model Card Contract) ──────────────

/**
 * Build the [1, 2, 8] bot_state Float32Array for chunk `chunkIndex` (40 ms chunks, 2 x 20 ms frames).
 * Per pipecat-ai/backchannel-detector README:
 *   [bot_speaking (0/1), s_since_onset/5, s_since_pause/5, s_since_stop/5, filler_playing (0/1), 0, 0, 0]
 */
export function buildBotStateTensorData(
  chunkIndex,
  { agentSpeaking = true, fillerPlaying = false, botOnsetOffsetSec = 0.8 } = {},
) {
  const data = new Float32Array(16); // [1, 2, 8]
  for (let sub = 0; sub < FRAMES_PER_CHUNK; sub++) {
    const tSec = Math.max(0, chunkIndex * 0.04 + sub * 0.02);
    const base = sub * 8;
    if (agentSpeaking) {
      const elapsed = Math.min(5.0, tSec + Math.max(0, botOnsetOffsetSec)) / 5.0;
      const sincePause = Math.min(5.0, tSec + 0.4) / 5.0;
      data[base + 0] = 1;
      data[base + 1] = elapsed;
      data[base + 2] = sincePause;
      data[base + 3] = 0;
      data[base + 4] = fillerPlaying ? 1 : 0;
    } else {
      const sinceStop = Math.min(5.0, tSec + 0.5) / 5.0;
      data[base + 0] = 0;
      data[base + 1] = 0;
      data[base + 2] = 0;
      data[base + 3] = sinceStop;
      data[base + 4] = 0;
    }
  }
  return data;
}

// ── 3-Way Turn-Taking Classifier & Telemetry Summarizer ───────────────────────

/**
 * Evaluate Pipecat backchannel vs floor barge-in vs silence/pause policy across 20 ms model frames.
 * Follows pipecat-ai/backchannel-detector model card:
 *   p(backchannel) = continuer + assessment
 *   p(floor)       = negative + floor_take
 *   p(silence)     = non_speech
 */
export function classifyTurnFrames(
  frames,
  {
    decisionThreshold = 0.70,
    backchannelThreshold = 0.35,
    vadThreshold = 0.50,
    minFloorHoldFrames = 3,
    minBackchannelFrames = 3,
  } = {},
) {
  const list = Array.isArray(frames) ? frames : [];
  const floorGate = clamp(decisionThreshold, 0.1, 0.98);
  const bcGate = clamp(backchannelThreshold, 0.05, 0.95);
  const vadGate = clamp(vadThreshold, 0.05, 0.95);

  const frameLabels = new Array(list.length);
  const events = [];

  let inSpeech = false;
  let segStart = 0;
  let segSpeechFrames = 0;
  let segPeakFloor = 0;
  let segPeakBc = 0;
  let segPeakVad = 0;
  let segSumFloor = 0;
  let segSumBc = 0;
  let segTrippedFloor = false;
  let floorStreak = 0;

  let bargeInCount = 0;
  let backchannelCount = 0;
  let activeSpeechFrames = 0;
  let bargeInFrames = 0;
  let backchannelFrames = 0;

  let peakContinuer = 0;
  let peakAssessment = 0;
  let peakNegative = 0;
  let peakFloorTake = 0;
  let peakNonSpeech = 0;
  let peakBackchannel = 0;
  let peakFloor = 0;
  let peakVad = 0;

  const meanIntent = [0, 0, 0, 0, 0];
  const activeIntent = [0, 0, 0, 0, 0];
  const meanVap = new Array(8).fill(0);
  let activeCount = 0;

  for (let i = 0; i < list.length; i++) {
    const f = list[i];
    const t = f.t ?? i * FRAME_SEC;
    const c = Number.isFinite(f.continuer) ? f.continuer : 0;
    const a = Number.isFinite(f.assessment) ? f.assessment : 0;
    const neg = Number.isFinite(f.negative) ? f.negative : 0;
    const ft = Number.isFinite(f.floorTake) ? f.floorTake : 0;
    const ns = Number.isFinite(f.nonSpeech) ? f.nonSpeech : 1;
    const pBc = Number.isFinite(f.pBackchannel) ? f.pBackchannel : c + a;
    const pFl = Number.isFinite(f.pFloor) ? f.pFloor : neg + ft;
    const vad = Number.isFinite(f.vad) ? f.vad : 0;

    meanIntent[0] += c;
    meanIntent[1] += a;
    meanIntent[2] += neg;
    meanIntent[3] += ft;
    meanIntent[4] += ns;

    if (Array.isArray(f.vap) && f.vap.length === 8) {
      for (let v = 0; v < 8; v++) {
        meanVap[v] += Number.isFinite(f.vap[v]) ? f.vap[v] : 0;
      }
    }

    if (c > peakContinuer) peakContinuer = c;
    if (a > peakAssessment) peakAssessment = a;
    if (neg > peakNegative) peakNegative = neg;
    if (ft > peakFloorTake) peakFloorTake = ft;
    if (ns > peakNonSpeech) peakNonSpeech = ns;
    if (vad > peakVad) peakVad = vad;

    const isActive = vad >= vadGate;
    if (isActive) {
      activeSpeechFrames++;
      activeCount++;
      activeIntent[0] += c;
      activeIntent[1] += a;
      activeIntent[2] += neg;
      activeIntent[3] += ft;
      activeIntent[4] += ns;
      if (pBc > peakBackchannel) peakBackchannel = pBc;
      if (pFl > peakFloor) peakFloor = pFl;

      if (!inSpeech) {
        inSpeech = true;
        segStart = t;
        segSpeechFrames = 1;
        segPeakFloor = pFl;
        segPeakBc = pBc;
        segPeakVad = vad;
        segSumFloor = pFl;
        segSumBc = pBc;
        segTrippedFloor = false;
        floorStreak = 0;
      } else {
        segSpeechFrames++;
        if (pFl > segPeakFloor) segPeakFloor = pFl;
        if (pBc > segPeakBc) segPeakBc = pBc;
        if (vad > segPeakVad) segPeakVad = vad;
        segSumFloor += pFl;
        segSumBc += pBc;
      }

      if (pFl >= floorGate) {
        floorStreak++;
        if (floorStreak >= minFloorHoldFrames) {
          bargeInFrames++;
          frameLabels[i] = "barge-in";
          if (!segTrippedFloor) {
            segTrippedFloor = true;
            bargeInCount++;
            events.push({
              decision: "barge-in",
              label: VERDICT_META["barge-in"].label,
              action: VERDICT_META["barge-in"].action,
              startSec: +segStart.toFixed(3),
              triggerSec: +t.toFixed(3),
              endSec: +(t + FRAME_SEC).toFixed(3),
              triggerLatencyMs: Math.round((t - segStart) * 1000),
              confidence: +pFl.toFixed(4),
              peakFloor: +segPeakFloor.toFixed(4),
              peakBackchannel: +segPeakBc.toFixed(4),
              peakVad: +segPeakVad.toFixed(4),
            });
          }
        } else {
          frameLabels[i] = pBc >= bcGate ? "backchannel" : "speech";
        }
      } else {
        floorStreak = 0;
        if (pBc >= bcGate && pBc >= pFl) {
          backchannelFrames++;
          frameLabels[i] = "backchannel";
        } else {
          frameLabels[i] = "speech";
        }
      }
    } else {
      floorStreak = 0;
      if (inSpeech) {
        if (!segTrippedFloor && segSpeechFrames >= minBackchannelFrames) {
          const meanBc = segSumBc / segSpeechFrames;
          const meanFl = segSumFloor / segSpeechFrames;
          if (segPeakBc >= bcGate || (meanBc >= meanFl && segPeakBc >= 0.15)) {
            backchannelCount++;
            events.push({
              decision: "backchannel",
              label: VERDICT_META.backchannel.label,
              action: VERDICT_META.backchannel.action,
              startSec: +segStart.toFixed(3),
              triggerSec: +t.toFixed(3),
              endSec: +t.toFixed(3),
              triggerLatencyMs: Math.round((t - segStart) * 1000),
              confidence: +segPeakBc.toFixed(4),
              peakFloor: +segPeakFloor.toFixed(4),
              peakBackchannel: +segPeakBc.toFixed(4),
              peakVad: +segPeakVad.toFixed(4),
            });
          }
        }
        inSpeech = false;
      }
      frameLabels[i] = "silence";
    }
  }

  // Close trailing open speech segment cleanly
  if (inSpeech && list.length > 0) {
    const endT = (list[list.length - 1].t ?? (list.length - 1) * FRAME_SEC) + FRAME_SEC;
    if (!segTrippedFloor && segSpeechFrames >= minBackchannelFrames) {
      const meanBc = segSumBc / segSpeechFrames;
      const meanFl = segSumFloor / segSpeechFrames;
      if (segPeakBc >= bcGate || (meanBc >= meanFl && segPeakBc >= 0.15)) {
        backchannelCount++;
        events.push({
          decision: "backchannel",
          label: VERDICT_META.backchannel.label,
          action: VERDICT_META.backchannel.action,
          startSec: +segStart.toFixed(3),
          triggerSec: +endT.toFixed(3),
          endSec: +endT.toFixed(3),
          triggerLatencyMs: Math.round((endT - segStart) * 1000),
          confidence: +segPeakBc.toFixed(4),
          peakFloor: +segPeakFloor.toFixed(4),
          peakBackchannel: +segPeakBc.toFixed(4),
          peakVad: +segPeakVad.toFixed(4),
        });
      }
    }
  }

  const totalFrames = Math.max(1, list.length);
  const intentMeanAll = meanIntent.map((s) => +(s / totalFrames).toFixed(4));
  const intentMeanActive =
    activeCount > 0 ? activeIntent.map((s) => +(s / activeCount).toFixed(4)) : intentMeanAll;
  const vapMean = meanVap.map((s) => +(s / totalFrames).toFixed(4));

  const meanBackchannelActive = +(intentMeanActive[0] + intentMeanActive[1]).toFixed(4);
  const meanFloorActive = +(intentMeanActive[2] + intentMeanActive[3]).toFixed(4);
  const meanNonSpeechAll = intentMeanAll[4];

  // Overall 3-way clip verdict: Floor Barge-In vs Backchannel vs Silence / Pause
  let verdict = "silence";
  let confidence = Math.max(meanNonSpeechAll, 1 - peakVad);
  if (bargeInCount > 0) {
    verdict = "barge-in";
    confidence = peakFloor;
  } else if (backchannelCount > 0 || (activeSpeechFrames >= minBackchannelFrames && peakBackchannel >= bcGate)) {
    verdict = "backchannel";
    confidence = Math.max(peakBackchannel, meanBackchannelActive);
  } else if (activeSpeechFrames >= minBackchannelFrames) {
    // Active speech present but below barge-in floor threshold -> classified by dominant intent head
    if (peakFloor >= floorGate) {
      verdict = "barge-in";
      confidence = peakFloor;
    } else {
      verdict = "backchannel";
      confidence = Math.max(peakBackchannel, 1 - peakFloor);
    }
  }

  const meta = VERDICT_META[verdict];
  const classSummary = INTENT_CLASSES.map((cls, idx) => {
    const probActive = intentMeanActive[idx];
    const probAll = intentMeanAll[idx];
    const peakProb =
      idx === 0
        ? peakContinuer
        : idx === 1
          ? peakAssessment
          : idx === 2
            ? peakNegative
            : idx === 3
              ? peakFloorTake
              : peakNonSpeech;
    return {
      ...cls,
      meanActiveProb: probActive,
      meanAllProb: probAll,
      peakProb: +peakProb.toFixed(4),
      logOddsActive: +probToLogOdds(probActive).toFixed(3),
      logOddsPeak: +probToLogOdds(peakProb).toFixed(3),
    };
  });

  const firstTriggerMs = events.length > 0 ? events[0].triggerLatencyMs : null;

  return {
    verdict,
    verdictLabel: meta.label,
    actionLabel: meta.action,
    verdictTone: meta.tone,
    confidence: +clamp(confidence, 0, 1).toFixed(4),
    decisionThreshold: floorGate,
    backchannelThreshold: bcGate,
    vadThreshold: vadGate,
    bargeInCount,
    backchannelCount,
    firstTriggerMs,
    activeSpeechFrames,
    activeSpeechSec: +(activeSpeechFrames * FRAME_SEC).toFixed(2),
    bargeInSec: +(bargeInFrames * FRAME_SEC).toFixed(2),
    backchannelSec: +(backchannelFrames * FRAME_SEC).toFixed(2),
    peakBackchannel: +peakBackchannel.toFixed(4),
    peakFloor: +peakFloor.toFixed(4),
    peakVad: +peakVad.toFixed(4),
    meanBackchannelActive,
    meanFloorActive,
    meanNonSpeechAll,
    classSummary,
    vapMean,
    events,
    frameLabels,
  };
}

// ── Basics: Decision Threshold Sweep Helper ───────────────────────────────────

/**
 * Evaluate two (or more) analyzed frame sets across decision thresholds [0.30..0.90]
 * to visualize where short 350 ms acks stay Backchannel while 1.8 s turn grabs flip to Barge-In.
 */
export function buildThresholdSweep(
  shortFrames,
  longFrames,
  { thresholds = THRESHOLD_SWEEP_STEPS, backchannelThreshold = 0.35, vadThreshold = 0.50 } = {},
) {
  const rows = [];
  let sweetSpotMin = null;
  let sweetSpotMax = null;

  for (const th of thresholds) {
    const shortRes = classifyTurnFrames(shortFrames, {
      decisionThreshold: th,
      backchannelThreshold,
      vadThreshold,
    });
    const longRes = classifyTurnFrames(longFrames, {
      decisionThreshold: th,
      backchannelThreshold,
      vadThreshold,
    });
    const separates = shortRes.verdict !== "barge-in" && longRes.verdict === "barge-in";
    if (separates) {
      if (sweetSpotMin === null) sweetSpotMin = th;
      sweetSpotMax = th;
    }
    rows.push({
      threshold: +th.toFixed(2),
      shortVerdict: shortRes.verdict,
      shortBargeIns: shortRes.bargeInCount,
      shortPeakFloor: shortRes.peakFloor,
      shortPeakBc: shortRes.peakBackchannel,
      longVerdict: longRes.verdict,
      longBargeIns: longRes.bargeInCount,
      longPeakFloor: longRes.peakFloor,
      longPeakBc: longRes.peakBackchannel,
      separates,
    });
  }

  return {
    rows,
    sweetSpotMin,
    sweetSpotMax,
    hasSeparationBand: sweetSpotMin !== null,
  };
}

// ── Wild: Acoustic Stress Perturbations & Flip-Rate Matrix ────────────────────

export function resampleSpeed(pcm, speedFactor) {
  if (!pcm || pcm.length === 0) return new Float32Array(0);
  const f = clamp(speedFactor, 0.5, 2.0);
  if (Math.abs(f - 1.0) < 1e-4) return pcm.slice();
  const outLen = Math.max(CHUNK_SAMPLES, Math.round(pcm.length / f));
  const out = new Float32Array(outLen);
  for (let i = 0; i < outLen; i++) {
    const pos = i * f;
    const idx = Math.floor(pos);
    const frac = pos - idx;
    const s0 = idx < pcm.length ? pcm[idx] : 0;
    const s1 = idx + 1 < pcm.length ? pcm[idx + 1] : 0;
    out[i] = clamp(s0 + (s1 - s0) * frac, -1, 1);
  }
  return out;
}

export function addCafeBabbleAtSnr(pcm, snrDb = 6, seed = 9001) {
  if (!pcm || pcm.length === 0) return new Float32Array(0);
  const n = pcm.length;
  let sigE = 0;
  for (let i = 0; i < n; i++) sigE += pcm[i] * pcm[i];
  const sigRms = Math.sqrt(sigE / n) || 0.05;

  const rng = createSeededRng(seed);
  const noise = new Float32Array(n);
  let lp1 = 0;
  let lp2 = 0;
  let noiseE = 0;
  for (let i = 0; i < n; i++) {
    const w = rng() * 2 - 1;
    lp1 = 0.91 * lp1 + 0.09 * w;
    lp2 = 0.62 * lp2 + 0.38 * w;
    const t = i / SAMPLE_RATE;
    const hum = 0.25 * Math.sin(2 * Math.PI * 60 * t) + 0.12 * Math.sin(2 * Math.PI * 180 * t);
    // Speech-band modulated babble envelope
    const mod = 0.6 + 0.4 * Math.sin(2 * Math.PI * 3.7 * t + 0.6) * Math.cos(2 * Math.PI * 1.9 * t);
    const v = (lp1 * 2.1 + lp2 * 0.7) * mod + hum * 0.22;
    noise[i] = v;
    noiseE += v * v;
  }
  const noiseRms = Math.sqrt(noiseE / n) || 1;
  const targetNoiseRms = sigRms / Math.pow(10, clamp(snrDb, -10, 30) / 20);
  const scale = targetNoiseRms / noiseRms;
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    out[i] = clamp(pcm[i] + noise[i] * scale, -0.98, 0.98);
  }
  return out;
}

export function mixClipOverlap(pcm, overlapPcm, { bleedDb = -3, offsetSec = 0.25 } = {}) {
  if (!pcm || pcm.length === 0) return new Float32Array(0);
  const n = pcm.length;
  const out = new Float32Array(n);
  const gain = Math.pow(10, clamp(bleedDb, -24, 6) / 20);
  const hasOther = overlapPcm && overlapPcm.length > 0;
  const srcOff = Math.round(Math.max(0, offsetSec) * SAMPLE_RATE);

  let sigE = 0;
  for (let i = 0; i < n; i++) sigE += pcm[i] * pcm[i];
  const sigRms = Math.sqrt(sigE / n) || 0.08;

  let ovE = 0;
  if (hasOther) {
    const checkLen = Math.min(n, overlapPcm.length);
    for (let i = 0; i < checkLen; i++) {
      const s = overlapPcm[(srcOff + i) % overlapPcm.length];
      ovE += s * s;
    }
  }
  const ovRms = hasOther ? Math.sqrt(ovE / Math.min(n, overlapPcm.length)) || 0.08 : 0.08;
  const norm = (sigRms / ovRms) * gain;

  for (let i = 0; i < n; i++) {
    let bleed = 0;
    if (hasOther) {
      bleed = overlapPcm[(srcOff + i) % overlapPcm.length] * norm;
    } else {
      const t = i / SAMPLE_RATE;
      bleed = sigRms * gain * 0.8 * Math.sin(2 * Math.PI * 215 * t) * (0.5 + 0.5 * Math.sin(2 * Math.PI * 4.2 * t));
    }
    out[i] = clamp(pcm[i] + bleed, -0.98, 0.98);
  }
  return out;
}

export function applyTelephonyBandpass(pcm, { driveDb = 8 } = {}) {
  if (!pcm || pcm.length === 0) return new Float32Array(0);
  // First-order HPF @ ~300 Hz + LPF @ ~3400 Hz @ 16 kHz + soft tanh drive
  const hpRc = 1 / (2 * Math.PI * 300);
  const lpRc = 1 / (2 * Math.PI * 3400);
  const dt = 1 / SAMPLE_RATE;
  const hpA = hpRc / (hpRc + dt);
  const lpA = dt / (lpRc + dt);
  const drive = Math.pow(10, clamp(driveDb, 0, 18) / 20);
  const normTanh = Math.tanh(drive);

  const out = new Float32Array(pcm.length);
  let hpY = 0;
  let hpPrevX = 0;
  let lpY = 0;
  for (let i = 0; i < pcm.length; i++) {
    const x = Number.isFinite(pcm[i]) ? pcm[i] : 0;
    hpY = hpA * (hpY + x - hpPrevX);
    hpPrevX = x;
    lpY = lpY + lpA * (hpY - lpY);
    out[i] = clamp(Math.tanh(lpY * drive) / normTanh, -0.98, 0.98);
  }
  return out;
}

export function applyAcousticStress(
  pcm,
  conditionId,
  { snrDb = 6, fastRate = 1.3, slowRate = 0.78, overlapPcm = null, bleedDb = -3 } = {},
) {
  if (conditionId === "babble-noise") return addCafeBabbleAtSnr(pcm, snrDb, 9001);
  if (conditionId === "speed-fast") return resampleSpeed(pcm, fastRate);
  if (conditionId === "speed-slow") return resampleSpeed(pcm, slowRate);
  if (conditionId === "clip-overlap") return mixClipOverlap(pcm, overlapPcm, { bleedDb });
  if (conditionId === "telephony-band") return applyTelephonyBandpass(pcm, { driveDb: 8 });
  return pcm instanceof Float32Array ? pcm.slice() : Float32Array.from(pcm || []);
}

export function summarizeStressFlips(rows) {
  const list = Array.isArray(rows) ? rows : [];
  const baseline = list.find((r) => r.conditionId === "clean") || list[0] || null;
  const perturbed = list.filter((r) => r.conditionId !== "clean");
  if (!baseline || perturbed.length === 0) {
    return {
      baselineVerdict: baseline?.verdict || null,
      perturbedCount: 0,
      flippedCount: 0,
      flipRatePct: 0,
      maxFloorDrift: 0,
      maxBackchannelDrift: 0,
      flippedIds: [],
    };
  }
  let flippedCount = 0;
  let maxFloorDrift = 0;
  let maxBackchannelDrift = 0;
  const flippedIds = [];
  for (const r of perturbed) {
    const flipped = r.verdict !== baseline.verdict;
    if (flipped) {
      flippedCount++;
      flippedIds.push(r.conditionId);
    }
    const df = Math.abs((r.peakFloor ?? 0) - (baseline.peakFloor ?? 0));
    const db = Math.abs((r.peakBackchannel ?? 0) - (baseline.peakBackchannel ?? 0));
    if (df > maxFloorDrift) maxFloorDrift = df;
    if (db > maxBackchannelDrift) maxBackchannelDrift = db;
  }
  return {
    baselineVerdict: baseline.verdict,
    perturbedCount: perturbed.length,
    flippedCount,
    flipRatePct: +((flippedCount / perturbed.length) * 100).toFixed(1),
    maxFloorDrift: +maxFloorDrift.toFixed(4),
    maxBackchannelDrift: +maxBackchannelDrift.toFixed(4),
    flippedIds,
  };
}

// ── Multi-Model: Stage 1 Silero VAD -> Stage 2 Pipecat Backchannel Fusion ─────

/**
 * Fuse Stage 1 Silero VAD speech segments with Stage 2 Pipecat Backchannel turn classifications.
 * Quantifies how much non-speech audio Stage 1 filtered out before Stage 2 ran.
 */
export function fuseVadAndBackchannel(
  vadResult,
  stage2Segments,
  { clipLabel = "", durationSec = 0, decisionThreshold = 0.65 } = {},
) {
  const segs = Array.isArray(stage2Segments) ? stage2Segments : [];
  const speechDurSec = segs.reduce((acc, s) => acc + Math.max(0, (s.endSec ?? 0) - (s.startSec ?? 0)), 0);
  const totalSec = Math.max(durationSec || vadResult?.durationS || 0, speechDurSec, 0.001);
  const skippedSilencePct = +clamp((1 - speechDurSec / totalSec) * 100, 0, 100).toFixed(1);

  let bargeInSegments = 0;
  let backchannelSegments = 0;
  let silenceSegments = 0;
  let totalStage2Ms = 0;
  let totalStage2Nans = 0;

  for (const s of segs) {
    if (s.verdict === "barge-in") bargeInSegments++;
    else if (s.verdict === "backchannel") backchannelSegments++;
    else silenceSegments++;
    totalStage2Ms += s.inferMs ?? 0;
    totalStage2Nans += s.nanCount ?? 0;
  }

  let overallVerdict = "silence";
  if (bargeInSegments > 0) overallVerdict = "barge-in";
  else if (backchannelSegments > 0) overallVerdict = "backchannel";

  return {
    schema: "webai.pipecat-backchannel.vad-pipeline.v1",
    clipLabel,
    durationSec: +totalSec.toFixed(3),
    decisionThreshold,
    overallVerdict,
    overallLabel: VERDICT_META[overallVerdict].label,
    overallAction: VERDICT_META[overallVerdict].action,
    stage1Vad: {
      repoId: SILERO_MODEL_ID,
      sizeMB: SILERO_SIZE_MB,
      ms: vadResult?.ms ?? 0,
      speechRatioPct: +((vadResult?.speechRatio ?? 0) * 100).toFixed(1),
      segmentCount: vadResult?.segments?.length ?? 0,
    },
    stage2Backchannel: {
      repoId: HF_MODEL_ID,
      sizeMB: MODEL_SIZE_MB,
      ms: totalStage2Ms,
      nanCount: totalStage2Nans,
      bargeInSegments,
      backchannelSegments,
      silenceSegments,
    },
    skippedSilencePct,
    segments: segs,
  };
}

// ── Practical: OWASP Formula-Safe RFC 4180 CSV & JSON Export Helpers ──────────

export function sanitizeExportText(value) {
  const s = String(value ?? "").replace(/[\u0000-\u0008\u000B\u000C\u000E-\u001F\u007F]/g, " ");
  return s.replace(/\s+/g, " ").trim();
}

const OWASP_FORMULA_PREFIX_RE = /^[\t\r\n ]*[=+\-@]/;

export function escapeCsvCell(value) {
  const raw = String(value ?? "");
  const safe = OWASP_FORMULA_PREFIX_RE.test(raw) ? `'${raw}` : raw;
  if (/[",\r\n]/.test(safe)) {
    return `"${safe.replace(/"/g, '""')}"`;
  }
  return safe;
}

export function formatCsvRows(rows, columns) {
  const cols = Array.isArray(columns) ? columns : [];
  const header = cols.map((c) => escapeCsvCell(c)).join(",");
  const lines = [header];
  for (const row of rows || []) {
    lines.push(cols.map((c) => escapeCsvCell(row?.[c] ?? "")).join(","));
  }
  return `${lines.join("\r\n")}\r\n`;
}

export function formatJsonExport(payload) {
  return `${JSON.stringify(payload, null, 2)}\n`;
}
