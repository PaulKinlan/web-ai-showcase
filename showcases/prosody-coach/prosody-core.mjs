// Pure, zero-DOM DSP, Whisper 8s log-mel feature extraction, WAV I/O, sliding-window
// scheduling, Silero VAD hesitation analysis, arousal/valence circumplex mapping,
// Word-vs-Tone mismatch coaching logic, and OWASP-safe Markdown/JSON export builders for
// /showcases/prosody-coach/ (Signature Showcase #44: Subtext & Prosody Coach, tone.webai.show).

export const SAMPLE_RATE = 16000;
export const WINDOW_MAX_SEC = 8.0;
export const WINDOW_MAX_SAMPLES = Math.round(WINDOW_MAX_SEC * SAMPLE_RATE); // 128,000
export const MEL_N_FFT = 400;
export const MEL_HOP = 160;
export const MEL_N_MELS = 80;
export const MEL_FRAMES_FULL = 800;
export const VOICE_READER_READ_FRAMES = Object.freeze([400, 600, 800]);
export const TONE_LABELS = Object.freeze(["positive", "neutral", "sad", "frustrated"]);

// Verified decimal MB (10^6 bytes) budgets from Hugging Face Hub API (?blobs=true)
export const VOICE_READER_MODEL_ID = "pipecat-ai/voice-reader";
export const VOICE_READER_COMMIT = "268fea4e14ce57410f033f75f8026060e5cc3419";
export const VOICE_READER_FILE = "voice-reader-tiny/model.onnx";
export const VOICE_READER_BYTES = 53_375_285;
export const VOICE_READER_SIZE_MB = 53.38;
export const VOICE_READER_SARCASM_THRESHOLD = 0.06787968330793281; // rc6-tiny config.json

export const SILERO_VAD_MODEL_ID = "onnx-community/silero-vad";
export const SILERO_VAD_SIZE_MB = 2.2;

export const MOONSHINE_MODEL_ID = "onnx-community/moonshine-tiny-ONNX";
export const MOONSHINE_SIZE_MB = 28.18;

export const FULL_PACK_SIZE_MB = Number(
  (VOICE_READER_SIZE_MB + SILERO_VAD_SIZE_MB + MOONSHINE_SIZE_MB).toFixed(2),
); // 83.76 MB

export const MAX_UPLOAD_BYTES = 24 * 1024 * 1024;
export const MAX_CLIP_DURATION_SEC = 45;
export const MAX_MIC_DURATION_SEC = 16;

// Reuses ONLY existing ledgered audio assets in the repo (zero new audio files committed).
export const LEDGERED_AUDIO_CLIPS = Object.freeze({
  jfk: Object.freeze({
    id: "jfk",
    path: "../../models/speech-emotion-recognition/speech-sample.wav",
    attribution:
      "John F. Kennedy inaugural address excerpt (20 Jan 1961 · Public domain U.S. government work via models/speech-emotion-recognition/speech-sample.wav)",
  }),
  wales: Object.freeze({
    id: "wales",
    path: "../../models/korean-xlsr-asr/sample-en.wav",
    attribution:
      "Jimmy Wales spoken English sample (Wikimedia Commons Jimmy_Wales_voice.ogg · CC0 via models/korean-xlsr-asr/sample-en.wav)",
  }),
  libri: Object.freeze({
    id: "libri",
    path: "../../models/whisper-speech-to-text/libri-61-70968-0000-16k-mono.wav",
    attribution:
      "LibriSpeech test-clean 61-70968-0000 (Paul-Gabriel Wiener; Panayotov et al., OpenSLR SLR12 · CC BY 4.0 via models/whisper-speech-to-text/)",
  }),
});

export const COACH_PRESETS = Object.freeze([
  Object.freeze({
    id: "jfk-keynote",
    label: "Keynote Rhetoric",
    subtitle: "JFK 1961 · 11.0s · Public Domain",
    kind: "ledgered",
    clipKey: "jfk",
    speedRate: 1.0,
    contextNote:
      "Public-address excerpt shifting from intense, clipped opening framing to surging inspirational climax.",
  }),
  Object.freeze({
    id: "wales-intro",
    label: "Conversational Intro",
    subtitle: "Jimmy Wales · 9.5s · CC0",
    kind: "ledgered",
    clipKey: "wales",
    speedRate: 1.0,
    contextNote:
      "Natural conversational cadence with mid-sentence breathing pauses and steady mid-range arousal.",
  }),
  Object.freeze({
    id: "libri-deadpan",
    label: "Deadpan Complaint",
    subtitle: "LibriSpeech · 4.9s · CC BY 4.0",
    kind: "ledgered",
    clipKey: "libri",
    speedRate: 1.0,
    contextNote:
      "Studio narration describing a confused complaint in calm, flat neutral delivery (word-vs-tone contrast).",
  }),
  Object.freeze({
    id: "libri-rushed",
    label: "Rushed Tension Drill",
    subtitle: "1.28× Tempo · 3.8s · Client-Side",
    kind: "ledgered",
    clipKey: "libri",
    speedRate: 1.28,
    contextNote:
      "Client-side 1.28× tempo transform of the LibriSpeech complaint demonstrating rising vocal tension and speech rate.",
  }),
  Object.freeze({
    id: "procedural-cadence",
    label: "Prosody Cadence Probe",
    subtitle: "4.6s · Web Audio Formant Drill",
    kind: "procedural",
    clipKey: null,
    speedRate: 1.0,
    contextNote:
      "Deterministic Web Audio formant-syllable drill with deliberate hesitation gaps to test VAD pause timing and acoustic energy.",
  }),
]);

export function clamp(val, min, max) {
  return val < min ? min : val > max ? max : val;
}

export function getPresetById(id) {
  return COACH_PRESETS.find((p) => p.id === id) || COACH_PRESETS[0];
}

export function formatTimeSec(sec) {
  const s = Math.max(0, Number.isFinite(sec) ? sec : 0);
  const totalTenths = Math.round(s * 10);
  const mins = Math.floor(totalTenths / 600);
  const whole = Math.floor((totalTenths % 600) / 10);
  const tenths = totalTenths % 10;
  return `${mins}:${String(whole).padStart(2, "0")}.${tenths}`;
}

export function formatPercent(prob, digits = 0) {
  const v = clamp(Number.isFinite(prob) ? prob : 0, 0, 1) * 100;
  return `${v.toFixed(digits)}%`;
}

export function rms(samples) {
  if (!samples || samples.length === 0) return 0;
  let sum = 0;
  for (let i = 0; i < samples.length; i++) {
    const v = samples[i];
    sum += v * v;
  }
  return Math.sqrt(sum / samples.length);
}

export function rmsDb(samples) {
  return 20 * Math.log10(rms(samples) + 1e-7);
}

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

export function resampleTo16k(pcm, inputRate) {
  if (!pcm || pcm.length === 0) return new Float32Array(0);
  const srcRate = Number(inputRate);
  if (!Number.isFinite(srcRate) || srcRate <= 0) {
    throw new Error(`Invalid input sample rate: ${inputRate}`);
  }
  if (srcRate === SAMPLE_RATE) {
    return pcm instanceof Float32Array ? pcm.slice() : Float32Array.from(pcm);
  }
  const ratio = srcRate / SAMPLE_RATE;
  const outLen = Math.max(1, Math.round(pcm.length / ratio));
  const out = new Float32Array(outLen);
  const last = pcm.length - 1;
  for (let i = 0; i < outLen; i++) {
    const pos = i * ratio;
    const idx = Math.floor(pos);
    const frac = pos - idx;
    const s0 = pcm[idx <= last ? idx : last];
    const s1 = pcm[idx + 1 <= last ? idx + 1 : last];
    out[i] = s0 + (s1 - s0) * frac;
  }
  return out;
}

export function speedResample(pcm, rate = 1.0) {
  if (!pcm || pcm.length === 0) return new Float32Array(0);
  const r = clamp(Number(rate) || 1.0, 0.5, 2.0);
  if (Math.abs(r - 1.0) < 1e-6) return pcm.slice();
  const outLen = Math.max(1, Math.round(pcm.length / r));
  const out = new Float32Array(outLen);
  const last = pcm.length - 1;
  for (let i = 0; i < outLen; i++) {
    const pos = i * r;
    const idx = Math.floor(pos);
    const frac = pos - idx;
    const a = pcm[idx <= last ? idx : last];
    const b = pcm[idx + 1 <= last ? idx + 1 : last];
    out[i] = a + (b - a) * frac;
  }
  return out;
}

/**
 * Parse RIFF/WAVE PCM (8/16/24/32-bit int or 32-bit float) into 16 kHz mono Float32Array.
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

  let offset = 12;
  while (offset + 8 <= dv.byteLength) {
    const chunkId = tag(offset);
    const chunkSize = dv.getUint32(offset + 4, true);
    const payload = offset + 8;
    const avail = Math.max(0, dv.byteLength - payload);
    const bounded = Math.min(chunkSize, avail);
    if (chunkId === "fmt " && bounded >= 16) {
      audioFormat = dv.getUint16(payload, true);
      numChannels = dv.getUint16(payload + 2, true);
      sampleRate = dv.getUint32(payload + 4, true);
      bitsPerSample = dv.getUint16(payload + 14, true);
      if (audioFormat === 0xfffe && bounded >= 40) {
        audioFormat = dv.getUint16(payload + 24, true);
      }
    } else if (chunkId === "data") {
      dataOffset = payload;
      dataSize = bounded;
      break;
    }
    offset = payload + chunkSize + (chunkSize & 1);
  }

  if (dataOffset < 0 || numChannels < 1 || sampleRate <= 0) {
    throw new Error("WAV file is missing valid fmt or data chunks.");
  }

  const bytesPerSample = bitsPerSample / 8;
  if (![1, 2, 3, 4].includes(bytesPerSample)) {
    throw new Error(`Unsupported WAV bit depth: ${bitsPerSample}-bit.`);
  }
  const frameBytes = bytesPerSample * numChannels;
  const frameCount = Math.floor(dataSize / frameBytes);
  const mono = new Float32Array(frameCount);

  for (let i = 0; i < frameCount; i++) {
    let acc = 0;
    const base = dataOffset + i * frameBytes;
    for (let ch = 0; ch < numChannels; ch++) {
      const p = base + ch * bytesPerSample;
      let sample = 0;
      if (audioFormat === 3 && bitsPerSample === 32) {
        sample = dv.getFloat32(p, true);
      } else if (audioFormat === 1 && bitsPerSample === 16) {
        sample = dv.getInt16(p, true) / 32768;
      } else if (audioFormat === 1 && bitsPerSample === 8) {
        sample = (dv.getUint8(p) - 128) / 128;
      } else if (audioFormat === 1 && bitsPerSample === 24) {
        let v = dv.getUint8(p) | (dv.getUint8(p + 1) << 8) | (dv.getUint8(p + 2) << 16);
        if (v & 0x800000) v |= 0xff000000;
        sample = v / 8388608;
      } else if (audioFormat === 1 && bitsPerSample === 32) {
        sample = dv.getInt32(p, true) / 2147483648;
      } else {
        throw new Error(`Unsupported WAV encoding (format ${audioFormat}, ${bitsPerSample}-bit).`);
      }
      acc += Number.isFinite(sample) ? sample : 0;
    }
    mono[i] = clamp(acc / numChannels, -1, 1);
  }

  const pcm = resampleTo16k(mono, sampleRate);
  return { pcm, sampleRate: SAMPLE_RATE, originalSampleRate: sampleRate, durationSec: pcm.length / SAMPLE_RATE };
}

export function encodeWav16BitMono(pcm, sampleRate = SAMPLE_RATE) {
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
  dv.setUint32(24, sampleRate, true);
  dv.setUint32(28, sampleRate * 2, true);
  dv.setUint16(32, 2, true);
  dv.setUint16(34, 16, true);
  writeStr(36, "data");
  dv.setUint32(40, n * 2, true);
  for (let i = 0; i < n; i++) {
    const s = clamp(Number.isFinite(pcm[i]) ? pcm[i] : 0, -1, 1);
    dv.setInt16(44 + i * 2, s < 0 ? Math.round(s * 32768) : Math.round(s * 32767), true);
  }
  return new Uint8Array(buf);
}

/**
 * Deterministic procedural formant-cadence probe (4.6 s @ 16 kHz) with two voiced phrase
 * bursts separated by a 0.65 s hesitation gap so users can probe VAD pause detection and
 * prosody sensitivity without uploading a file or enabling the microphone.
 */
export function synthesizeProsodyProbe() {
  const durationSec = 4.6;
  const total = Math.round(durationSec * SAMPLE_RATE);
  const out = new Float32Array(total);

  // Two multi-syllable vowel-formant bursts with rising/falling F0 contour + 0.65s hesitation gap
  const syllables = [
    { start: 0.18, dur: 0.24, f0Start: 132, f0End: 158, f1: 520, f2: 1450, amp: 0.42 },
    { start: 0.46, dur: 0.22, f0Start: 155, f0End: 174, f1: 680, f2: 1180, amp: 0.46 },
    { start: 0.74, dur: 0.28, f0Start: 170, f0End: 142, f1: 420, f2: 2050, amp: 0.44 },
    { start: 1.08, dur: 0.34, f0Start: 148, f0End: 126, f1: 620, f2: 1320, amp: 0.4 },
    // Deliberate 0.68 s hesitation pause (1.42s -> 2.10s)
    { start: 2.1, dur: 0.22, f0Start: 168, f0End: 215, f1: 740, f2: 1260, amp: 0.56 },
    { start: 2.36, dur: 0.2, f0Start: 212, f0End: 240, f1: 540, f2: 1850, amp: 0.6 },
    { start: 2.6, dur: 0.24, f0Start: 235, f0End: 196, f1: 460, f2: 1620, amp: 0.55 },
    { start: 2.9, dur: 0.26, f0Start: 194, f0End: 165, f1: 660, f2: 1120, amp: 0.5 },
    { start: 3.24, dur: 0.36, f0Start: 175, f0End: 138, f1: 510, f2: 1480, amp: 0.46 },
    { start: 3.68, dur: 0.44, f0Start: 145, f0End: 118, f1: 430, f2: 1220, amp: 0.38 },
  ];

  for (const syl of syllables) {
    const i0 = Math.max(0, Math.round(syl.start * SAMPLE_RATE));
    const len = Math.max(1, Math.round(syl.dur * SAMPLE_RATE));
    const i1 = Math.min(total, i0 + len);
    let phase = 0;
    for (let i = i0; i < i1; i++) {
      const u = (i - i0) / len;
      const env = Math.sin(Math.PI * u) ** 0.75;
      const f0 = syl.f0Start + (syl.f0End - syl.f0Start) * u;
      phase += (2 * Math.PI * f0) / SAMPLE_RATE;
      // Rich glottal-like harmonic sum shaped by two formant weights
      let sig = 0;
      for (let h = 1; h <= 14; h++) {
        const fh = h * f0;
        const g1 = Math.exp(-0.5 * ((fh - syl.f1) / 110) ** 2);
        const g2 = 0.65 * Math.exp(-0.5 * ((fh - syl.f2) / 180) ** 2);
        const tilt = 1 / (h ** 0.65);
        sig += (0.14 * tilt + g1 + g2) * Math.sin(h * phase);
      }
      out[i] += syl.amp * env * (sig / 3.4);
    }
  }
  return out;
}

export function computeWaveformEnvelope(pcm, buckets = 320) {
  const count = Math.max(16, Math.floor(buckets));
  const mins = new Float32Array(count);
  const maxs = new Float32Array(count);
  const rmsArr = new Float32Array(count);
  if (!pcm || pcm.length === 0) return { buckets: count, mins, maxs, rms: rmsArr };
  const step = pcm.length / count;
  for (let b = 0; b < count; b++) {
    const s0 = Math.floor(b * step);
    const s1 = Math.min(pcm.length, Math.max(s0 + 1, Math.floor((b + 1) * step)));
    let lo = 1;
    let hi = -1;
    let sq = 0;
    for (let i = s0; i < s1; i++) {
      const v = pcm[i];
      if (v < lo) lo = v;
      if (v > hi) hi = v;
      sq += v * v;
    }
    mins[b] = lo;
    maxs[b] = hi;
    rmsArr[b] = Math.sqrt(sq / Math.max(1, s1 - s0));
  }
  return { buckets: count, mins, maxs, rms: rmsArr };
}

// ── Exact Whisper 8s Log-Mel Extractor (matches pipecat _whisper_features.py) ─

const MEL_FLOOR = 1e-10;
const NORM_VARIANCE_EPS = 1e-7;
const N_BINS = MEL_N_FFT / 2 + 1; // 201

function hertzToMelSlaney(freq) {
  return freq >= 1000.0
    ? 15.0 + Math.log(freq / 1000.0) * (27.0 / Math.log(6.4))
    : (3.0 * freq) / 200.0;
}

function melToHertzSlaney(mel) {
  return mel >= 15.0
    ? 1000.0 * Math.exp((Math.log(6.4) / 27.0) * (mel - 15.0))
    : (200.0 * mel) / 3.0;
}

let cachedMelTables = null;

function getWhisperMelTables() {
  if (cachedMelTables) return cachedMelTables;

  // Periodic Hann window (length 400, matching torch.hann_window / np.hanning(401)[:-1])
  const hann = new Float64Array(MEL_N_FFT);
  for (let i = 0; i < MEL_N_FFT; i++) {
    hann[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / MEL_N_FFT);
  }

  // Slaney area-normalized triangular mel filterbank [80, 201]
  const melMin = hertzToMelSlaney(0.0);
  const melMax = hertzToMelSlaney(SAMPLE_RATE / 2.0);
  const filterFreqs = new Float64Array(MEL_N_MELS + 2);
  for (let i = 0; i < MEL_N_MELS + 2; i++) {
    const mel = melMin + ((melMax - melMin) * i) / (MEL_N_MELS + 1);
    filterFreqs[i] = melToHertzSlaney(mel);
  }
  const fftFreqs = new Float64Array(N_BINS);
  for (let b = 0; b < N_BINS; b++) {
    fftFreqs[b] = ((SAMPLE_RATE / 2.0) * b) / (N_BINS - 1);
  }
  const melFilters = new Float64Array(MEL_N_MELS * N_BINS);
  for (let m = 0; m < MEL_N_MELS; m++) {
    const fLeft = filterFreqs[m];
    const fCenter = filterFreqs[m + 1];
    const fRight = filterFreqs[m + 2];
    const enorm = 2.0 / (fRight - fLeft);
    const off = m * N_BINS;
    for (let b = 0; b < N_BINS; b++) {
      const f = fftFreqs[b];
      const down = (f - fLeft) / (fCenter - fLeft);
      const up = (fRight - f) / (fRight - fCenter);
      melFilters[off + b] = Math.max(0.0, Math.min(down, up)) * enorm;
    }
  }

  // Exact 400-pt Cooley-Tukey 16x25 real-FFT twiddle tables (k2 = 0..12 cover all 201 bins)
  const cos25 = new Float64Array(13 * 25);
  const sin25 = new Float64Array(13 * 25);
  for (let k2 = 0; k2 <= 12; k2++) {
    for (let n2 = 0; n2 < 25; n2++) {
      const a = (-2 * Math.PI * k2 * n2) / 25;
      cos25[k2 * 25 + n2] = Math.cos(a);
      sin25[k2 * 25 + n2] = Math.sin(a);
    }
  }
  const twRe = new Float64Array(13 * 16);
  const twIm = new Float64Array(13 * 16);
  for (let k2 = 0; k2 <= 12; k2++) {
    for (let n1 = 0; n1 < 16; n1++) {
      const a = (-2 * Math.PI * n1 * k2) / 400;
      twRe[k2 * 16 + n1] = Math.cos(a);
      twIm[k2 * 16 + n1] = Math.sin(a);
    }
  }

  cachedMelTables = { hann, melFilters, cos25, sin25, twRe, twIm };
  return cachedMelTables;
}

const BIT_REV_16 = [0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15];

function fft16InPlace(re, im) {
  for (let i = 0; i < 16; i++) {
    const j = BIT_REV_16[i];
    if (i < j) {
      let t = re[i];
      re[i] = re[j];
      re[j] = t;
      t = im[i];
      im[i] = im[j];
      im[j] = t;
    }
  }
  for (let size = 2; size <= 16; size <<= 1) {
    const half = size >> 1;
    const step = (-2 * Math.PI) / size;
    for (let i = 0; i < 16; i += size) {
      for (let j = 0; j < half; j++) {
        const ang = step * j;
        const wr = Math.cos(ang);
        const wi = Math.sin(ang);
        const uRe = re[i + j];
        const uIm = im[i + j];
        const vRe = re[i + j + half] * wr - im[i + j + half] * wi;
        const vIm = re[i + j + half] * wi + im[i + j + half] * wr;
        re[i + j] = uRe + vRe;
        im[i + j] = uIm + vIm;
        re[i + j + half] = uRe - vRe;
        im[i + j + half] = uIm - vIm;
      }
    }
  }
}

/**
 * Exact 400-point real-FFT power spectrum (|rfft(frame)|^2, 201 bins) using 16x25 Cooley-Tukey.
 */
export function rfft400Power(frame, outMag2) {
  const { cos25, sin25, twRe, twIm } = getWhisperMelTables();
  const re16 = new Float64Array(16);
  const im16 = new Float64Array(16);
  for (let k2 = 0; k2 <= 12; k2++) {
    const cOff = k2 * 25;
    const tOff = k2 * 16;
    for (let n1 = 0; n1 < 16; n1++) {
      let yr = 0;
      let yi = 0;
      for (let n2 = 0; n2 < 25; n2++) {
        const s = frame[n2 * 16 + n1];
        yr += s * cos25[cOff + n2];
        yi += s * sin25[cOff + n2];
      }
      const tr = twRe[tOff + n1];
      const ti = twIm[tOff + n1];
      re16[n1] = yr * tr - yi * ti;
      im16[n1] = yr * ti + yi * tr;
    }
    fft16InPlace(re16, im16);
    for (let k1 = 0; k1 < 16; k1++) {
      const m = k1 * 25 + k2;
      const p = re16[k1] * re16[k1] + im16[k1] * im16[k1];
      if (m <= 200) outMag2[m] = p;
      else if (k2 > 0) outMag2[400 - m] = p;
    }
  }
  return outMag2;
}

/**
 * Compute exact Pipecat Voice Reader Whisper-style log-mel features [1, 80, frames].
 * Mirrors PipecatVoiceReaderModel.read() + compute_whisper_log_mel_features(do_normalize=True):
 *   1. Keep up to the last 8.0 s (128,000 samples @ 16 kHz).
 *   2. Subtract the clip's own mean BEFORE placing it at index 0 of the 8s zero buffer
 *      so microphone DC offset does not create a step into trailing silence.
 *   3. Normalize the 8s buffer to zero-mean unit-variance in float32 (eps = 1e-7).
 *   4. Reflect-pad by 200 samples, compute 800-frame centered 400-pt STFT power spectrogram,
 *      project onto 80 Slaney mel filters, log10, clamp to [max - 8, max], scale (x + 4) / 4.
 *   5. Slice to shortest supported read_secs bucket (400 / 600 / 800 frames).
 */
export function computeVoiceReaderLogMel(pcmIn, readFramesOptions = VOICE_READER_READ_FRAMES) {
  const { hann, melFilters } = getWhisperMelTables();
  const { pcm } = sanitizePcm(pcmIn);
  const clip = pcm.length > WINDOW_MAX_SAMPLES
    ? pcm.subarray(pcm.length - WINDOW_MAX_SAMPLES)
    : pcm;

  const win = new Float32Array(WINDOW_MAX_SAMPLES);
  if (clip.length > 0) {
    let sum = 0;
    for (let i = 0; i < clip.length; i++) sum += clip[i];
    const clipMean = sum / clip.length;
    for (let i = 0; i < clip.length; i++) win[i] = clip[i] - clipMean;
  }

  let meanW = 0;
  for (let i = 0; i < WINDOW_MAX_SAMPLES; i++) meanW += win[i];
  meanW /= WINDOW_MAX_SAMPLES;

  let varW = 0;
  for (let i = 0; i < WINDOW_MAX_SAMPLES; i++) {
    const d = win[i] - meanW;
    varW += d * d;
  }
  varW /= WINDOW_MAX_SAMPLES;

  const invStd = 1.0 / Math.sqrt(varW + NORM_VARIANCE_EPS);
  const xNorm = new Float64Array(WINDOW_MAX_SAMPLES);
  for (let i = 0; i < WINDOW_MAX_SAMPLES; i++) {
    xNorm[i] = Math.fround((win[i] - meanW) * invStd);
  }

  const pad = MEL_N_FFT / 2; // 200
  const padded = new Float64Array(WINDOW_MAX_SAMPLES + 2 * pad);
  for (let i = 0; i < pad; i++) padded[pad - 1 - i] = xNorm[i + 1];
  padded.set(xNorm, pad);
  for (let i = 0; i < pad; i++) {
    padded[pad + WINDOW_MAX_SAMPLES + i] = xNorm[WINDOW_MAX_SAMPLES - 2 - i];
  }

  const logMel = new Float64Array(MEL_N_MELS * MEL_FRAMES_FULL);
  const frameBuf = new Float64Array(MEL_N_FFT);
  const mag2 = new Float64Array(N_BINS);
  let maxLog = -Infinity;

  for (let f = 0; f < MEL_FRAMES_FULL; f++) {
    const start = f * MEL_HOP;
    for (let i = 0; i < MEL_N_FFT; i++) frameBuf[i] = padded[start + i] * hann[i];
    rfft400Power(frameBuf, mag2);
    for (let mel = 0; mel < MEL_N_MELS; mel++) {
      const mOff = mel * N_BINS;
      let sum = 0;
      for (let b = 0; b < N_BINS; b++) sum += melFilters[mOff + b] * mag2[b];
      const v = Math.log10(sum > MEL_FLOOR ? sum : MEL_FLOOR);
      logMel[mel * MEL_FRAMES_FULL + f] = v;
      if (v > maxLog) maxLog = v;
    }
  }

  const minLog = maxLog - 8.0;
  const clipFrames = Math.max(Math.ceil(clip.length / MEL_HOP), 1);
  const frames = readFramesOptions.find((n) => clipFrames <= n) ??
    readFramesOptions[readFramesOptions.length - 1];
  const data = new Float32Array(MEL_N_MELS * frames);

  for (let mel = 0; mel < MEL_N_MELS; mel++) {
    const srcOff = mel * MEL_FRAMES_FULL;
    const dstOff = mel * frames;
    for (let f = 0; f < frames; f++) {
      let v = logMel[srcOff + f];
      if (v < minLog) v = minLog;
      data[dstOff + f] = (v + 4.0) / 4.0;
    }
  }
  return { data, frames, dims: [1, MEL_N_MELS, frames] };
}

// ── Sliding-Window Scheduler & Silero VAD Pause / Hesitation Analysis ────────

/**
 * Partition an audio clip into overlapping <= 8.0 s sliding windows so Pipecat Voice Reader
 * can chart prosody evolution over time (matching Pipecat's 4s / 6s / 8s receptive field).
 */
export function buildSlidingWindows(
  durationSec,
  { stepSec = 2.0, maxWindowSec = WINDOW_MAX_SEC } = {},
) {
  const dur = Math.max(0.1, Number(durationSec) || 0.1);
  const step = clamp(Number(stepSec) || 2.0, 1.0, 4.0);
  const maxWin = clamp(Number(maxWindowSec) || WINDOW_MAX_SEC, 2.0, WINDOW_MAX_SEC);

  // For short clips (<= 3.6 s), analyze as a single crisp window
  if (dur <= 3.6) {
    return [{ index: 0, startSec: 0, endSec: Number(dur.toFixed(2)), centerSec: Number((dur / 2).toFixed(2)) }];
  }

  // Choose an informative window span so clips between 3.6s and 8s still produce 2–4 sliding beats
  const span = dur <= 5.5 ? Math.min(3.0, dur) : dur <= 8.5 ? Math.min(4.0, dur) : Math.min(maxWin, 6.0);
  const windows = [];
  let cursor = 0;
  let idx = 0;
  while (cursor < dur - 0.35 && idx < 16) {
    const end = Math.min(dur, cursor + span);
    const start = Math.max(0, end - span);
    if (windows.length > 0 && Math.abs(windows[windows.length - 1].endSec - end) < 0.35) {
      break;
    }
    windows.push({
      index: idx,
      startSec: Number(start.toFixed(2)),
      endSec: Number(end.toFixed(2)),
      centerSec: Number(((start + end) / 2).toFixed(2)),
    });
    idx += 1;
    if (end >= dur - 0.05) break;
    cursor += step;
  }
  return windows;
}

/**
 * Derive inter-segment pauses and hesitation markers from Silero VAD speech segments.
 */
export function extractPausesFromVad(segments, durationSec, minGapSec = 0.4) {
  const dur = Math.max(0, Number(durationSec) || 0);
  const gapFloor = clamp(Number(minGapSec) || 0.4, 0.15, 2.0);
  const sorted = [...(segments || [])]
    .filter((s) => Number.isFinite(s?.start) && Number.isFinite(s?.end) && s.end > s.start)
    .sort((a, b) => a.start - b.start);

  const pauses = [];
  let voicedSec = 0;
  for (let i = 0; i < sorted.length; i++) {
    const seg = sorted[i];
    voicedSec += seg.end - seg.start;
    if (i > 0) {
      const gapStart = sorted[i - 1].end;
      const gapEnd = seg.start;
      const gapDur = gapEnd - gapStart;
      if (gapDur >= gapFloor) {
        pauses.push({
          startSec: Number(gapStart.toFixed(2)),
          endSec: Number(gapEnd.toFixed(2)),
          durationSec: Number(gapDur.toFixed(2)),
          kind: gapDur >= Math.max(0.75, gapFloor * 1.6) ? "long-pause" : "hesitation",
        });
      }
    }
  }

  const longestPauseSec = pauses.reduce((mx, p) => Math.max(mx, p.durationSec), 0);
  return {
    segments: sorted,
    pauses,
    pauseCount: pauses.length,
    hesitationCount: pauses.filter((p) => p.kind === "hesitation").length,
    longPauseCount: pauses.filter((p) => p.kind === "long-pause").length,
    voicedSec: Number(voicedSec.toFixed(2)),
    speechRatio: dur > 0 ? clamp(voicedSec / dur, 0, 1) : 0,
    longestPauseSec: Number(longestPauseSec.toFixed(2)),
  };
}

// ── Arousal/Valence Circumplex, Lexical Cue Scanner & Subtext Mismatch Coach ─

export function getDominantTone(tone) {
  if (!tone || typeof tone !== "object") return { label: "neutral", score: 0 };
  let bestLabel = "neutral";
  let bestScore = -1;
  for (const key of TONE_LABELS) {
    const val = Number(tone[key]) || 0;
    if (val > bestScore) {
      bestScore = val;
      bestLabel = key;
    }
  }
  return { label: bestLabel, score: clamp(bestScore, 0, 1) };
}

/**
 * Transparent continuous valence proxy [-1, +1] derived strictly from Pipecat's
 * 4-class calibrated tone probabilities: positive - (frustrated + sad).
 */
export function computeValence(tone) {
  if (!tone || typeof tone !== "object") return 0;
  const pos = Number(tone.positive) || 0;
  const frust = Number(tone.frustrated) || 0;
  const sad = Number(tone.sad) || 0;
  return clamp(pos - (frust + sad), -1, 1);
}

export function classifyQuadrant(valence, arousal) {
  const v = clamp(Number(valence) || 0, -1, 1);
  const a = clamp(Number(arousal) || 0, 0, 1);
  if (v >= 0 && a >= 0.5) return { id: "warm-energized", label: "Warm & Energized" };
  if (v >= 0 && a < 0.5) return { id: "calm-steady", label: "Calm & Steady" };
  if (v < 0 && a >= 0.5) return { id: "tense-charged", label: "Tense / Charged" };
  return { id: "flat-deflated", label: "Low-Energy / Deflated" };
}

export function classifySpeechRate(rate) {
  const r = Number(rate) || 0;
  if (r <= 0) return { id: "none", label: "No speech" };
  if (r < 2.8) return { id: "slow", label: "Deliberate / Slow" };
  if (r <= 4.8) return { id: "conversational", label: "Conversational" };
  return { id: "brisk", label: "Brisk / Rushed" };
}

const POSITIVE_POLITE_WORDS = new Set([
  "thank", "thanks", "please", "great", "good", "happy", "glad", "welcome", "wonderful",
  "awesome", "appreciate", "love", "proud", "fellow", "friends", "friend", "together",
  "country", "fine", "sure", "certainly", "helpful", "excited", "brilliant", "nice",
  "share", "support", "opportunity", "perfect", "fantastic",
]);

const CRITICAL_NEGATIVE_WORDS = new Set([
  "complaint", "confused", "vanished", "problem", "wrong", "never", "stop", "fail",
  "failed", "upset", "frustrated", "angry", "delay", "terrible", "broken", "sorry",
  "issue", "issues", "against", "blame", "bad", "worse", "worst", "hate", "annoying",
  "disappointed", "impossible", "mistake", "error", "cancel", "rejected",
]);

/**
 * Transparent lexical cue scanner over Moonshine Tiny transcript words.
 * Explicitly a lightweight word-polarity heuristic paired with neural vocal prosody.
 */
export function analyzeLexicalCues(text) {
  const cleaned = String(text || "").trim();
  if (!cleaned) {
    return {
      wordCount: 0,
      polarity: "empty",
      label: "No speech transcribed",
      positiveMatches: [],
      negativeMatches: [],
      score: 0,
    };
  }
  const tokens = cleaned.toLowerCase().match(/[a-z']+/g) || [];
  const positiveMatches = [];
  const negativeMatches = [];
  for (const tok of tokens) {
    if (POSITIVE_POLITE_WORDS.has(tok) && !positiveMatches.includes(tok)) positiveMatches.push(tok);
    if (CRITICAL_NEGATIVE_WORDS.has(tok) && !negativeMatches.includes(tok)) negativeMatches.push(tok);
  }
  const score = positiveMatches.length - negativeMatches.length;
  if (score > 0) {
    return {
      wordCount: tokens.length,
      polarity: "positive",
      label: "Polite / Positive Words",
      positiveMatches,
      negativeMatches,
      score,
    };
  }
  if (score < 0) {
    return {
      wordCount: tokens.length,
      polarity: "critical",
      label: "Critical / Complaint Words",
      positiveMatches,
      negativeMatches,
      score,
    };
  }
  return {
    wordCount: tokens.length,
    polarity: "neutral",
    label: "Neutral / Factual Words",
    positiveMatches,
    negativeMatches,
    score: 0,
  };
}

/**
 * Compare What You Said (Moonshine transcript lexical cues) against How You Sounded
 * (Pipecat Voice Reader tone, sarcasm, arousal, laughter, upset, speech_rate + VAD pauses).
 */
export function evaluateWindowCoaching(
  windowMeta,
  transcriptText,
  reading,
  pausesInWindow = [],
  { sarcasmThreshold = VOICE_READER_SARCASM_THRESHOLD } = {},
) {
  const lexical = analyzeLexicalCues(transcriptText);
  const dominant = getDominantTone(reading?.tone);
  const valence = computeValence(reading?.tone);
  const arousal = clamp(Number(reading?.arousal) || 0, 0, 1);
  const sarcasm = clamp(Number(reading?.sarcasm) || 0, 0, 1);
  const laughter = clamp(Number(reading?.laughter) || 0, 0, 1);
  const sad = clamp(Number(reading?.sad) || 0, 0, 1);
  const upset = clamp(Number(reading?.upset) || 0, 0, 1);
  const frustrated = clamp(Number(reading?.tone?.frustrated) || 0, 0, 1);
  const positive = clamp(Number(reading?.tone?.positive) || 0, 0, 1);
  const neutral = clamp(Number(reading?.tone?.neutral) || 0, 0, 1);
  const speechRate = Math.max(0, Number(reading?.speech_rate) || 0);

  const quadrant = classifyQuadrant(valence, arousal);
  const pace = classifySpeechRate(speechRate);
  const sarcasmGate = clamp(Number(sarcasmThreshold) || VOICE_READER_SARCASM_THRESHOLD, 0.02, 0.6);
  const sarcasmFlagged = sarcasm >= sarcasmGate;
  const pauseCount = pausesInWindow.length;

  let status = "aligned";
  let badge = "Aligned Delivery";
  let headline = "Words and vocal delivery reinforce each other cleanly.";
  const cues = [];

  // 1. Classic Word-vs-Tone Mismatches
  if (lexical.polarity === "positive" && (frustrated >= 0.35 || upset >= 0.24 || sarcasmFlagged)) {
    status = "mismatch";
    badge = "Word vs. Tone Mismatch";
    headline = sarcasmFlagged
      ? "Upbeat/polite wording paired with elevated sarcasm cues — listeners may hear irony or veiled pushback."
      : `Positive/inclusive words (${lexical.positiveMatches.slice(0, 3).join(", ")}) delivered with tense or forceful vocal tone (${formatPercent(frustrated)} frustrated, ${formatPercent(arousal)} arousal).`;
  } else if (lexical.polarity === "positive" && sad >= 0.22) {
    status = "mismatch";
    badge = "Word vs. Tone Mismatch";
    headline = "Reassuring wording delivered with low, deflated vocal tone — add warmth and slightly brighter pitch.";
  } else if (lexical.polarity === "critical" && (positive >= 0.35 || laughter >= 0.25)) {
    status = "mismatch";
    badge = "Word vs. Tone Mismatch";
    headline = "Critical words softened by bright or laughing delivery — listeners could miss the urgency.";
  } else if (lexical.polarity === "critical" && neutral >= 0.85 && arousal < 0.32) {
    status = "mismatch";
    badge = "Deadpan Contrast";
    headline = `Complaint words (${lexical.negativeMatches.slice(0, 3).join(", ")}) delivered in flat neutral tone (${formatPercent(neutral)} neutral, ${formatPercent(arousal)} arousal).`;
  } else if (sarcasmFlagged) {
    status = "sarcasm";
    badge = "Sarcasm Cue";
    headline = `Vocal sarcasm probability (${formatPercent(sarcasm, 1)}) crossed the ${formatPercent(sarcasmGate, 1)} gate — check phrasing for unintended edge.`;
  } else if (frustrated >= 0.45 && arousal >= 0.6) {
    status = "tension";
    badge = "High Vocal Intensity";
    headline = `Forceful delivery (${formatPercent(frustrated)} frustrated, ${formatPercent(arousal)} arousal) — soften consonant attack if aiming for calm authority.`;
  } else if (speechRate > 5.2 || pauseCount >= 2) {
    status = "pacing";
    badge = speechRate > 5.2 ? "Rushed Pace" : "Hesitation Pauses";
    headline = speechRate > 5.2
      ? `Speaking fast at ${speechRate.toFixed(1)} syl/s (conversational target is ~3.0–4.8 syl/s) — insert a deliberate breath.`
      : `${pauseCount} hesitation pauses detected by Silero VAD inside this window — rehearse transitions between clauses.`;
  }

  if (sarcasmFlagged) cues.push(`Sarcasm ${formatPercent(sarcasm, 1)}`);
  if (laughter >= 0.2) cues.push(`Laughter ${formatPercent(laughter)}`);
  if (upset >= 0.2) cues.push(`Upset ${formatPercent(upset)}`);
  if (sad >= 0.15) cues.push(`Sad ${formatPercent(sad)}`);
  if (pauseCount > 0) cues.push(`${pauseCount} pause${pauseCount > 1 ? "s" : ""}`);
  if (speechRate > 5.0) cues.push(`Fast ${speechRate.toFixed(1)} syl/s`);
  else if (speechRate > 0 && speechRate < 2.8) cues.push(`Slow ${speechRate.toFixed(1)} syl/s`);

  return {
    ...windowMeta,
    transcript: String(transcriptText || "").trim(),
    lexical,
    tone: reading.tone,
    dominantTone: dominant.label,
    dominantToneScore: dominant.score,
    valence: Number(valence.toFixed(4)),
    arousal: Number(arousal.toFixed(4)),
    sarcasm: Number(sarcasm.toFixed(4)),
    laughter: Number(laughter.toFixed(4)),
    sad: Number(sad.toFixed(4)),
    upset: Number(upset.toFixed(4)),
    speechRate: Number(speechRate.toFixed(2)),
    quadrant,
    pace,
    sarcasmFlagged,
    pauseCount,
    pauses: pausesInWindow,
    status,
    badge,
    headline,
    cues,
    frames: reading.frames,
    inferMs: reading.inferMs,
  };
}

export function summarizeSessionCoaching(turns, vadSummary) {
  if (!turns || turns.length === 0) {
    return {
      dominantTone: "neutral",
      mismatchCount: 0,
      sarcasmCount: 0,
      avgArousal: 0,
      avgValence: 0,
      avgSpeechRate: 0,
      takeaway: "Run Prosody Coach to inspect side-by-side transcripts, tone shifts, and coaching takeaways.",
    };
  }
  const mismatchCount = turns.filter((t) => t.status === "mismatch").length;
  const sarcasmCount = turns.filter((t) => t.sarcasmFlagged).length;
  const avgArousal = turns.reduce((a, t) => a + t.arousal, 0) / turns.length;
  const avgValence = turns.reduce((a, t) => a + t.valence, 0) / turns.length;
  const avgSpeechRate = turns.reduce((a, t) => a + t.speechRate, 0) / turns.length;

  const toneSums = { positive: 0, neutral: 0, sad: 0, frustrated: 0 };
  for (const t of turns) {
    for (const k of TONE_LABELS) toneSums[k] += Number(t.tone?.[k]) || 0;
  }
  const dominantTone = getDominantTone(toneSums).label;

  const parts = [];
  if (mismatchCount > 0) {
    parts.push(
      `Flagged ${mismatchCount} Word-vs-Tone mismatch${mismatchCount > 1 ? "es" : ""} across ${turns.length} windows.`,
    );
  } else {
    parts.push(`Delivery stayed broadly aligned with wording across ${turns.length} windows.`);
  }
  if (sarcasmCount > 0) {
    parts.push(`${sarcasmCount} window${sarcasmCount > 1 ? "s" : ""} crossed the sarcasm cue gate.`);
  }
  const pace = classifySpeechRate(avgSpeechRate);
  parts.push(`Average cadence is ${avgSpeechRate.toFixed(1)} syl/s (${pace.label.toLowerCase()}) with ${vadSummary?.pauseCount ?? 0} detected pauses.`);

  return {
    dominantTone,
    mismatchCount,
    sarcasmCount,
    avgArousal: Number(avgArousal.toFixed(3)),
    avgValence: Number(avgValence.toFixed(3)),
    avgSpeechRate: Number(avgSpeechRate.toFixed(2)),
    takeaway: parts.join(" "),
  };
}

// ── OWASP-Safe Export Sanitization & Report Builders (.md + .json) ───────────

/**
 * Strip ASCII control characters and guard spreadsheet/Markdown formula prefixes.
 */
export function sanitizeExportText(value, maxLen = 600) {
  const cleaned = String(value ?? "")
    .replace(/[\u0000-\u0008\u000b\u000c\u000e-\u001f\u007f]/g, " ")
    .replace(/\s+/g, " ")
    .trim()
    .slice(0, maxLen);
  return /^[=+\-@]/.test(cleaned) ? `'${cleaned}` : cleaned;
}

function escapeMdCell(value) {
  return sanitizeExportText(value, 240).replace(/\|/g, "\\|");
}

export function buildCoachingReportMarkdown({
  sourceLabel,
  durationSec,
  sarcasmThreshold,
  stepSec,
  minPauseGapSec,
  summary,
  vadSummary,
  turns,
  timings,
}) {
  const lines = [
    "# Subtext & Prosody Coaching Report",
    "",
    `- **Clip:** ${sanitizeExportText(sourceLabel, 140)}`,
    `- **Duration:** ${Number(durationSec || 0).toFixed(2)} s (16 kHz mono)`,
    `- **Pipeline:** Pipecat Voice Reader rc6-tiny (53.38 MB fp32) + Silero VAD v5 (2.2 MB) + Moonshine Tiny ASR (28.18 MB q8)`,
    `- **Settings:** Sliding window step ${Number(stepSec || 2).toFixed(1)} s · Sarcasm gate ${formatPercent(sarcasmThreshold, 1)} · Pause gap ${Number(minPauseGapSec || 0.4).toFixed(2)} s`,
    `- **Summary:** ${sanitizeExportText(summary?.takeaway || "", 400)}`,
    `- **Voiced Speech:** ${formatPercent(vadSummary?.speechRatio || 0)} (${vadSummary?.segments?.length || 0} VAD turns, ${vadSummary?.pauseCount || 0} pauses, longest ${Number(vadSummary?.longestPauseSec || 0).toFixed(2)} s)`,
    "",
    "## Side-by-Side Window Ledger (What You Said vs. How You Sounded)",
    "",
    "| Window | What You Said (Moonshine Tiny) | Dominant Tone | Arousal | Sarcasm | Rate (syl/s) | Subtext Flag |",
    "| --- | --- | --- | --- | --- | --- | --- |",
  ];

  for (const t of turns || []) {
    const span = `${formatTimeSec(t.startSec)}–${formatTimeSec(t.endSec)}`;
    const said = escapeMdCell(t.transcript || "(no speech detected)");
    const toneStr = `${t.dominantTone} (${formatPercent(t.dominantToneScore)})`;
    lines.push(
      `| ${span} | ${said} | ${toneStr} | ${formatPercent(t.arousal)} | ${formatPercent(t.sarcasm, 1)} | ${t.speechRate.toFixed(1)} | ${escapeMdCell(t.badge)} |`,
    );
  }

  lines.push("", "## Coaching Notes by Window", "");
  for (const t of turns || []) {
    const span = `${formatTimeSec(t.startSec)}–${formatTimeSec(t.endSec)}`;
    lines.push(`### ${span} — ${sanitizeExportText(t.badge, 80)}`);
    lines.push(`- **Transcript:** ${sanitizeExportText(t.transcript || "(no speech detected)", 400)}`);
    lines.push(
      `- **Prosody:** tone=${t.dominantTone} (${formatPercent(t.dominantToneScore)}), arousal=${formatPercent(t.arousal)}, valence=${(t.valence * 100).toFixed(0)}%, sarcasm=${formatPercent(t.sarcasm, 1)}, laughter=${formatPercent(t.laughter)}, upset=${formatPercent(t.upset)}, speech_rate=${t.speechRate.toFixed(1)} syl/s`,
    );
    lines.push(`- **Coaching Cue:** ${sanitizeExportText(t.headline, 360)}`);
    lines.push("");
  }

  lines.push(
    "## Runtime Telemetry & Honest Caveats",
    "",
    `- **Timings:** Voice Reader ${timings?.voiceReaderMs || 0} ms · Silero VAD ${timings?.vadMs || 0} ms · Moonshine Tiny ${timings?.moonshineMs || 0} ms · Numerical integrity: ${timings?.nanCount || 0} NaN`,
    "- **Calibration Note:** Pipecat Voice Reader outputs are experimental English-only prosodic cues trained on LLM-judged speech. Sarcasm and sadness scores are graded conversation cues, not clinical diagnoses or standalone verdicts.",
    "",
  );
  return lines.join("\n");
}

/**
 * OWASP-safe structured JSON telemetry export (neutralizes script-breaking chars & control bytes).
 */
export function buildCoachingReportJson({
  sourceLabel,
  presetId,
  durationSec,
  sarcasmThreshold,
  stepSec,
  minPauseGapSec,
  summary,
  vadSummary,
  turns,
  timings,
}) {
  const payload = {
    schema: "webai.prosody-coach.v1",
    generatedAt: new Date().toISOString(),
    source: {
      presetId: sanitizeExportText(presetId || "custom", 64),
      label: sanitizeExportText(sourceLabel || "Uploaded Audio", 140),
      durationSec: Number((Number(durationSec) || 0).toFixed(2)),
      sampleRate: SAMPLE_RATE,
    },
    models: {
      voiceReader: {
        modelId: "pipecat-ai/voice-reader",
        commit: VOICE_READER_COMMIT,
        file: VOICE_READER_FILE,
        dtype: "fp32",
        sizeMB: VOICE_READER_SIZE_MB,
        license: "BSD-2-Clause",
      },
      sileroVad: {
        modelId: "onnx-community/silero-vad",
        dtype: "fp32",
        sizeMB: SILERO_VAD_SIZE_MB,
        license: "MIT",
      },
      moonshineTiny: {
        modelId: "onnx-community/moonshine-tiny-ONNX",
        dtype: "q8",
        sizeMB: MOONSHINE_SIZE_MB,
        license: "MIT",
      },
    },
    settings: {
      stepSec: Number((Number(stepSec) || 2).toFixed(2)),
      sarcasmThreshold: Number((Number(sarcasmThreshold) || VOICE_READER_SARCASM_THRESHOLD).toFixed(4)),
      minPauseGapSec: Number((Number(minPauseGapSec) || 0.4).toFixed(2)),
    },
    summary: {
      dominantTone: summary?.dominantTone || "neutral",
      mismatchCount: Number(summary?.mismatchCount) || 0,
      sarcasmCount: Number(summary?.sarcasmCount) || 0,
      avgArousal: Number(summary?.avgArousal) || 0,
      avgValence: Number(summary?.avgValence) || 0,
      avgSpeechRate: Number(summary?.avgSpeechRate) || 0,
      takeaway: sanitizeExportText(summary?.takeaway || "", 400),
    },
    vad: {
      speechRatio: Number((Number(vadSummary?.speechRatio) || 0).toFixed(3)),
      voicedSec: Number((Number(vadSummary?.voicedSec) || 0).toFixed(2)),
      segmentCount: vadSummary?.segments?.length || 0,
      pauseCount: vadSummary?.pauseCount || 0,
      longestPauseSec: Number((Number(vadSummary?.longestPauseSec) || 0).toFixed(2)),
      pauses: (vadSummary?.pauses || []).map((p) => ({
        startSec: p.startSec,
        endSec: p.endSec,
        durationSec: p.durationSec,
        kind: p.kind,
      })),
    },
    windows: (turns || []).map((t) => ({
      index: t.index,
      startSec: t.startSec,
      endSec: t.endSec,
      transcript: sanitizeExportText(t.transcript || "", 400),
      lexicalPolarity: t.lexical?.polarity || "neutral",
      dominantTone: t.dominantTone,
      tone: t.tone,
      valence: t.valence,
      arousal: t.arousal,
      sarcasm: t.sarcasm,
      laughter: t.laughter,
      sad: t.sad,
      upset: t.upset,
      speechRate: t.speechRate,
      quadrant: t.quadrant?.id || "calm-steady",
      pauseCount: t.pauseCount,
      status: t.status,
      badge: sanitizeExportText(t.badge, 80),
      coachingCue: sanitizeExportText(t.headline, 360),
    })),
    timings: {
      voiceReaderMs: Number(timings?.voiceReaderMs) || 0,
      vadMs: Number(timings?.vadMs) || 0,
      moonshineMs: Number(timings?.moonshineMs) || 0,
      nanCount: Number(timings?.nanCount) || 0,
    },
  };

  return JSON.stringify(payload, null, 2)
    .replace(/</g, "\\u003c")
    .replace(/>/g, "\\u003e")
    .replace(/&/g, "\\u0026")
    .replace(/\u2028/g, "\\u2028")
    .replace(/\u2029/g, "\\u2029");
}
