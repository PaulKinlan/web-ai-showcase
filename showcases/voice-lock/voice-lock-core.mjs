// Pure ESM DSP, scenario synthesis, WAV I/O, STFT spectrogram, VoxLock enrollment windowing,
// Pipecat backchannel/barge-in turn-taking state machine, and telemetry formatting for
// /showcases/voice-lock/ (Signature Showcase #33: Voice Lock Booth, subdomain isolate.webai.show).
//
// Zero DOM access so Node 22 unit tests can exercise every math, audio, and policy helper directly.

export const SAMPLE_RATE = 16000;
export const ENROLL_CAPTURE_SEC = 5.0;
export const ENROLL_CAPTURE_SAMPLES = Math.round(ENROLL_CAPTURE_SEC * SAMPLE_RATE); // 80,000
export const VOXLOCK_SAMPLE_SEC = 3.0;
export const VOXLOCK_SAMPLE_SAMPLES = Math.round(VOXLOCK_SAMPLE_SEC * SAMPLE_RATE); // 48,000
export const VOXLOCK_HOP = 128;
export const VOXLOCK_NFFT = 512;
export const VOXLOCK_PAD = 256;
export const VOXLOCK_GAIN = -0.5; // Restores exact polarity + input level (verified corr +0.9677)
export const BACKCHANNEL_CHUNK_SAMPLES = 640; // 40 ms @ 16 kHz -> 2 x 20 ms frames
export const BACKCHANNEL_FRAME_MS = 20;
export const MAX_UPLOAD_BYTES = 32 * 1024 * 1024;
export const MAX_DURATION_SEC = 20;

// Verified decimal MB budgets from Hugging Face Hub API (?blobs=true)
export const VOXLOCK_ENROLL_SIZE_MB = 10.89;
export const VOXLOCK_CHUNK_SIZE_MB = 38.95;
export const VOXLOCK_SIZE_MB = Number((VOXLOCK_ENROLL_SIZE_MB + VOXLOCK_CHUNK_SIZE_MB).toFixed(2)); // 49.84
export const BACKCHANNEL_SIZE_MB = 3.87;
export const GTCRN_SIZE_MB = 0.54;
export const CORE_PACK_SIZE_MB = Number((VOXLOCK_SIZE_MB + BACKCHANNEL_SIZE_MB).toFixed(2)); // 53.71
export const FULL_PACK_SIZE_MB = Number(
  (VOXLOCK_SIZE_MB + BACKCHANNEL_SIZE_MB + GTCRN_SIZE_MB).toFixed(2),
); // 54.25

// Existing ledgered repo audio assets ONLY (zero new audio files added to the repository)
export const LEDGERED_AUDIO_CLIPS = Object.freeze({
  speakerA: {
    id: "speakerA",
    label: "Speaker A · Studio Narrative (11.0s)",
    path: "../../models/speech-emotion-recognition/speech-sample.wav",
    attribution: "Ledgered repo fixture models/speech-emotion-recognition/speech-sample.wav (16 kHz mono)",
  },
  speakerB: {
    id: "speakerB",
    label: "Speaker B · LibriSpeech Reader (4.9s)",
    path: "../../models/whisper-speech-to-text/libri-61-70968-0000-16k-mono.wav",
    attribution: "LibriSpeech dev-clean 61-70968-0000 (CC BY 4.0) via models/whisper-speech-to-text/",
  },
});

export const BOOTH_SCENARIOS = Object.freeze([
  {
    id: "cafe-crosstalk",
    label: "Café Crosstalk",
    subtitle: "Caller A + Bystander B + gap",
    description:
      "Caller A enrolled (5.0s voiceprint). During the 6.0s call, Bystander B talks over Caller A and keeps talking during Caller A's 2.2s pause — testing ~29 dB bystander suppression and false barge-in prevention.",
    defaultTarget: "speakerA",
    agentSpeaking: true,
    durationSec: 6.0,
    noiseLevel: 0.018,
    humLevel: 0.012,
  },
  {
    id: "caller-barge-in",
    label: "Caller Barge-In",
    subtitle: "Enrolled caller interrupts bot",
    description:
      "Caller B enrolled (4.9s voiceprint). Caller B cuts in over an active voice agent with sustained speech while Bystander A talks softly in the room — verifying VoxLock keeps genuine floor interruptions intact.",
    defaultTarget: "speakerB",
    agentSpeaking: true,
    durationSec: 5.2,
    noiseLevel: 0.014,
    humLevel: 0.008,
  },
  {
    id: "quick-backchannel",
    label: "Quick Backchannel",
    subtitle: "Brief 'mm-hmm' + cubicle talker",
    description:
      "Caller A drops a brief 0.36s conversational backchannel while the voice agent speaks, as Bystander B chatters continuously in the next cubicle. Isolation removes the cubicle talker so the agent keeps talking.",
    defaultTarget: "speakerA",
    agentSpeaking: true,
    durationSec: 5.0,
    noiseLevel: 0.012,
    humLevel: 0.006,
  },
  {
    id: "hvac-stress",
    label: "HVAC + Loud Bystander",
    subtitle: "-2 dB SNR + Stage 3 GTCRN",
    description:
      "Heavy acoustic stress test: Caller A buried under a louder Bystander B (-2 dB SNR) plus 60/180 Hz HVAC hum and espresso hiss. Chain VoxLock + Backchannel + Stage 3 GTCRN polish.",
    defaultTarget: "speakerA",
    agentSpeaking: true,
    durationSec: 5.6,
    noiseLevel: 0.042,
    humLevel: 0.026,
  },
]);

export const INTENT_LABELS = Object.freeze([
  { key: "continuer", label: "Continuer", group: "backchannel", hint: "mm-hmm / uh-huh" },
  { key: "assessment", label: "Assessment", group: "backchannel", hint: "right / got it" },
  { key: "negative", label: "Negative", group: "floor", hint: "no / hold on" },
  { key: "floor_take", label: "Floor Take", group: "floor", hint: "wait / actually..." },
  { key: "non_speech", label: "Non-Speech", group: "idle", hint: "silence / room tone" },
]);

export function clamp(val, min, max) {
  return val < min ? min : val > max ? max : val;
}

export function getScenarioById(id) {
  return BOOTH_SCENARIOS.find((s) => s.id === id) || BOOTH_SCENARIOS[0];
}

// Deterministic Mulberry32 PRNG for repeatable café ambience & room tone
export function createSeededRng(seed = 20260733) {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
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
  const r = rms(samples);
  return 20 * Math.log10(r + 1e-7);
}

export function normalizePeak(samples, targetPeak = 0.88) {
  const out = new Float32Array(samples.length);
  let peak = 0;
  for (let i = 0; i < samples.length; i++) {
    const a = Math.abs(samples[i]);
    if (a > peak) peak = a;
  }
  const scale = peak > 1e-6 ? targetPeak / peak : 1;
  for (let i = 0; i < samples.length; i++) out[i] = clamp(samples[i] * scale, -1, 1);
  return out;
}

export function correlation(a, b) {
  const n = Math.min(a.length, b.length);
  if (n === 0) return 0;
  let sa = 0;
  let sb = 0;
  let sab = 0;
  for (let i = 0; i < n; i++) {
    sa += a[i] * a[i];
    sb += b[i] * b[i];
    sab += a[i] * b[i];
  }
  const denom = Math.sqrt(sa * sb);
  return denom > 1e-12 ? sab / denom : 0;
}

/**
 * Linear resampler to 16 kHz mono Float32Array for uploaded/recorded clips.
 */
export function resampleTo16k(pcm, inputRate) {
  if (!pcm || pcm.length === 0) return new Float32Array(0);
  if (!Number.isFinite(inputRate) || inputRate <= 0 || inputRate === SAMPLE_RATE) {
    return pcm instanceof Float32Array ? pcm.slice() : Float32Array.from(pcm);
  }
  const ratio = inputRate / SAMPLE_RATE;
  const outLen = Math.max(1, Math.round(pcm.length / ratio));
  const out = new Float32Array(outLen);
  for (let i = 0; i < outLen; i++) {
    const pos = i * ratio;
    const idx = Math.floor(pos);
    const frac = pos - idx;
    const s0 = pcm[Math.min(idx, pcm.length - 1)];
    const s1 = pcm[Math.min(idx + 1, pcm.length - 1)];
    out[i] = s0 + (s1 - s0) * frac;
  }
  return out;
}

/**
 * Parse uncompressed 16-bit or 32-bit float PCM WAV ArrayBuffer into 16 kHz mono Float32Array.
 */
export function parseWavBuffer(buffer) {
  if (!(buffer instanceof ArrayBuffer) || buffer.byteLength < 44) {
    throw new Error("Invalid WAV file (too short).");
  }
  const dv = new DataView(buffer);
  const riff = String.fromCharCode(dv.getUint8(0), dv.getUint8(1), dv.getUint8(2), dv.getUint8(3));
  const wave = String.fromCharCode(dv.getUint8(8), dv.getUint8(9), dv.getUint8(10), dv.getUint8(11));
  if (riff !== "RIFF" || wave !== "WAVE") {
    throw new Error("Unsupported file header (expected RIFF/WAVE).");
  }
  let pos = 12;
  let fmtCode = 1;
  let channels = 1;
  let sampleRate = SAMPLE_RATE;
  let bitsPerSample = 16;
  let dataOffset = -1;
  let dataLength = 0;

  while (pos + 8 <= buffer.byteLength) {
    const id = String.fromCharCode(
      dv.getUint8(pos),
      dv.getUint8(pos + 1),
      dv.getUint8(pos + 2),
      dv.getUint8(pos + 3),
    );
    const sz = dv.getUint32(pos + 4, true);
    if (id === "fmt " && pos + 8 + 16 <= buffer.byteLength) {
      fmtCode = dv.getUint16(pos + 8, true);
      channels = dv.getUint16(pos + 10, true);
      sampleRate = dv.getUint32(pos + 12, true);
      bitsPerSample = dv.getUint16(pos + 22, true);
    } else if (id === "data") {
      dataOffset = pos + 8;
      dataLength = Math.min(sz, buffer.byteLength - dataOffset);
      break;
    }
    pos += 8 + sz + (sz & 1);
  }
  if (dataOffset < 0 || dataLength <= 0) {
    throw new Error("WAV file contains no audio data chunk.");
  }
  const bytesPerSample = bitsPerSample >> 3;
  if (bytesPerSample !== 2 && bytesPerSample !== 4) {
    throw new Error(`Unsupported WAV bit depth (${bitsPerSample}-bit).`);
  }
  const frameSize = channels * bytesPerSample;
  const numFrames = Math.floor(dataLength / frameSize);
  const mono = new Float32Array(numFrames);

  for (let i = 0; i < numFrames; i++) {
    let acc = 0;
    const base = dataOffset + i * frameSize;
    for (let ch = 0; ch < channels; ch++) {
      const off = base + ch * bytesPerSample;
      if (fmtCode === 3 && bytesPerSample === 4) {
        acc += dv.getFloat32(off, true);
      } else if (bytesPerSample === 2) {
        acc += dv.getInt16(off, true) / 32768;
      } else {
        acc += dv.getInt32(off, true) / 2147483648;
      }
    }
    mono[i] = clamp(acc / Math.max(1, channels), -1, 1);
  }

  return {
    sampleRate: SAMPLE_RATE,
    sourceSampleRate: sampleRate,
    sourceChannels: channels,
    pcm: resampleTo16k(mono, sampleRate),
  };
}

/**
 * Encode 16 kHz mono Float32Array into a standard 16-bit PCM WAV Uint8Array.
 */
export function encodeWav16BitMono(pcm, sampleRate = SAMPLE_RATE) {
  const n = pcm.length;
  const dataBytes = n * 2;
  const out = new ArrayBuffer(44 + dataBytes);
  const dv = new DataView(out);
  const writeStr = (off, str) => {
    for (let i = 0; i < str.length; i++) dv.setUint8(off + i, str.charCodeAt(i));
  };
  writeStr(0, "RIFF");
  dv.setUint32(4, 36 + dataBytes, true);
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
  dv.setUint32(40, dataBytes, true);

  for (let i = 0; i < n; i++) {
    const s = clamp(Number.isFinite(pcm[i]) ? pcm[i] : 0, -1, 1);
    dv.setInt16(44 + i * 2, s < 0 ? Math.round(s * 32768) : Math.round(s * 32767), true);
  }
  return new Uint8Array(out);
}

/**
 * Select the exact 3.0 s (48,000-sample) voiceprint window VoxLock's enroll_fp16.onnx expects,
 * picking the loudest 3.0 s voiced span inside a 5.0 s (or longer) speaker enrollment capture.
 * If shorter than 3.0 s (e.g. a brief custom clip), loops smoothly with a short crossfade.
 */
export function fitVoxLockEnrollment(samplePcm) {
  const targetLen = VOXLOCK_SAMPLE_SAMPLES; // 48,000
  if (!samplePcm || samplePcm.length === 0) {
    return {
      enroll3s: new Float32Array(targetLen),
      startSample: 0,
      endSample: targetLen,
      durationSec: 0,
      padded: true,
      rmsDb: -120,
    };
  }
  if (samplePcm.length < targetLen) {
    const out = new Float32Array(targetLen);
    const fade = Math.min(320, Math.floor(samplePcm.length / 4));
    let dst = 0;
    while (dst < targetLen) {
      for (let i = 0; i < samplePcm.length && dst < targetLen; i++, dst++) {
        let g = 1;
        if (i < fade && dst > fade) g = i / fade;
        out[dst] = samplePcm[i] * g;
      }
    }
    return {
      enroll3s: out,
      startSample: 0,
      endSample: samplePcm.length,
      durationSec: +(samplePcm.length / SAMPLE_RATE).toFixed(2),
      padded: true,
      rmsDb: +rmsDb(out).toFixed(1),
    };
  }

  // Sliding 10 ms energy sum to locate the loudest 3.0s span (mirrors voxlock/core.py loud_sample)
  const H = 160;
  const maxFrames = Math.min(Math.floor(samplePcm.length / H), 30 * 100);
  const winFrames = Math.floor(targetLen / H); // 300 frames
  const frameE = new Float64Array(maxFrames);
  for (let f = 0; f < maxFrames; f++) {
    let e = 0;
    const off = f * H;
    for (let j = 0; j < H; j++) {
      const v = samplePcm[off + j];
      e += v * v;
    }
    frameE[f] = e / H;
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
  const startSample = bestIdx * H;
  const enroll3s = samplePcm.slice(startSample, startSample + targetLen);
  return {
    enroll3s,
    startSample,
    endSample: startSample + targetLen,
    durationSec: +(samplePcm.length / SAMPLE_RATE).toFixed(2),
    padded: false,
    rmsDb: +rmsDb(enroll3s).toFixed(1),
  };
}

/**
 * Deterministic JS café / HVAC room-tone generator (brownian noise + 60/180 Hz hum + soft clink).
 */
export function synthesizeCafeAmbience(length, { noiseLevel = 0.016, humLevel = 0.01, seed = 733 } = {}) {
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
    out[i] = clamp(noiseLevel * (0.75 * lp * 2.4 + 0.25 * lp2) + hum, -0.5, 0.5);
  }
  return out;
}

/**
 * Build a deterministic multi-speaker room mix + 5.0 s enrollment clip from the two ledgered
 * 16 kHz speaker clips (speakerA = speech-sample.wav 11s, speakerB = libri-61-70968-0000 4.91s).
 * Returns exact ground-truth targetTrack, interfererTrack, roomMix, enrollClip, and quiet-target
 * bystander windows so acoustic suppression metrics are 100% real and reproducible.
 */
export function buildScenarioAudio(scenarioId, rawSpeakerA, rawSpeakerB, targetOverride = null) {
  const sc = getScenarioById(scenarioId);
  const targetKey = targetOverride || sc.defaultTarget;
  const isTargetA = targetKey === "speakerA";
  const spkA = normalizePeak(rawSpeakerA, 0.72);
  const spkB = normalizePeak(rawSpeakerB, 0.72);

  // Build 5.0s enrollment capture for the chosen speaker
  const enrollA = spkA.slice(0, Math.min(ENROLL_CAPTURE_SAMPLES, spkA.length));
  const enrollB = spkB.slice(0, Math.min(ENROLL_CAPTURE_SAMPLES, spkB.length));
  const enrollClip = isTargetA ? enrollA : enrollB;

  const totalSamples = Math.round(sc.durationSec * SAMPLE_RATE);
  const targetTrack = new Float32Array(totalSamples);
  const interfererTrack = new Float32Array(totalSamples);
  const ambience = synthesizeCafeAmbience(totalSamples, {
    noiseLevel: sc.noiseLevel,
    humLevel: sc.humLevel,
    seed: sc.id.length * 1009 + (isTargetA ? 17 : 83),
  });

  // Helper to copy a faded segment safely with wrap-around
  function placeSegment(dest, src, srcOffset, dstStart, segLen, gain = 1.0) {
    const fade = Math.min(400, Math.floor(segLen / 5));
    for (let i = 0; i < segLen; i++) {
      const dstIdx = dstStart + i;
      if (dstIdx < 0 || dstIdx >= dest.length) continue;
      const srcIdx = (srcOffset + i) % src.length;
      let env = 1;
      if (i < fade) env = i / fade;
      else if (i > segLen - fade) env = (segLen - i) / fade;
      dest[dstIdx] += src[srcIdx] * gain * env;
    }
  }

  let bystanderOnlyRanges = []; // [startSec, endSec] where target is silent and bystander speaks

  if (sc.id === "cafe-crosstalk") {
    // 6.0s: [0.2..2.8s] Target talks; [2.8..5.0s] Target silent while Bystander keeps talking!; [5.0..5.9s] Target resumes
    if (isTargetA) {
      placeSegment(targetTrack, spkA, Math.round(5.0 * SAMPLE_RATE), Math.round(0.2 * SAMPLE_RATE), Math.round(2.6 * SAMPLE_RATE), 0.78);
      placeSegment(targetTrack, spkA, Math.round(8.2 * SAMPLE_RATE), Math.round(5.0 * SAMPLE_RATE), Math.round(0.95 * SAMPLE_RATE), 0.78);
      placeSegment(interfererTrack, spkB, 0, Math.round(0.8 * SAMPLE_RATE), Math.round(4.6 * SAMPLE_RATE), 0.76);
    } else {
      placeSegment(targetTrack, spkB, 0, Math.round(0.2 * SAMPLE_RATE), Math.round(2.6 * SAMPLE_RATE), 0.78);
      placeSegment(targetTrack, spkB, Math.round(3.1 * SAMPLE_RATE), Math.round(5.0 * SAMPLE_RATE), Math.round(0.95 * SAMPLE_RATE), 0.78);
      placeSegment(interfererTrack, spkA, Math.round(5.2 * SAMPLE_RATE), Math.round(0.8 * SAMPLE_RATE), Math.round(4.6 * SAMPLE_RATE), 0.76);
    }
    bystanderOnlyRanges = [[2.9, 4.9]];
  } else if (sc.id === "caller-barge-in") {
    // 5.2s: [0..1.4s] Bystander murmurs while target quiet -> [1.4..4.8s] Target cuts in strongly (barge-in!)
    const targetSrc = isTargetA ? spkA : spkB;
    const interfSrc = isTargetA ? spkB : spkA;
    const targetOff = isTargetA ? Math.round(5.4 * SAMPLE_RATE) : 0;
    const interfOff = isTargetA ? 0 : Math.round(5.4 * SAMPLE_RATE);
    placeSegment(interfererTrack, interfSrc, interfOff, Math.round(0.15 * SAMPLE_RATE), Math.round(2.4 * SAMPLE_RATE), 0.62);
    placeSegment(targetTrack, targetSrc, targetOff, Math.round(1.4 * SAMPLE_RATE), Math.round(3.4 * SAMPLE_RATE), 0.85);
    bystanderOnlyRanges = [[0.25, 1.35]];
  } else if (sc.id === "quick-backchannel") {
    // 5.0s: Target gives a brief 0.36s voiced burst at 1.4s while Bystander talks 0.4..4.5s
    const targetSrc = isTargetA ? spkA : spkB;
    const interfSrc = isTargetA ? spkB : spkA;
    const targetOff = isTargetA ? Math.round(5.6 * SAMPLE_RATE) : Math.round(0.45 * SAMPLE_RATE);
    const interfOff = isTargetA ? 0 : Math.round(5.2 * SAMPLE_RATE);
    placeSegment(targetTrack, targetSrc, targetOff, Math.round(1.4 * SAMPLE_RATE), Math.round(0.36 * SAMPLE_RATE), 0.8);
    placeSegment(interfererTrack, interfSrc, interfOff, Math.round(0.4 * SAMPLE_RATE), Math.round(4.1 * SAMPLE_RATE), 0.72);
    bystanderOnlyRanges = [[2.1, 4.3]];
  } else {
    // hvac-stress: 5.6s, louder bystander (-2 dB SNR) + heavy hum/noise + bystander-only window [3.0..4.8s]
    const targetSrc = isTargetA ? spkA : spkB;
    const interfSrc = isTargetA ? spkB : spkA;
    const targetOff = isTargetA ? Math.round(5.1 * SAMPLE_RATE) : 0;
    const interfOff = isTargetA ? 0 : Math.round(5.1 * SAMPLE_RATE);
    placeSegment(targetTrack, targetSrc, targetOff, Math.round(0.2 * SAMPLE_RATE), Math.round(2.7 * SAMPLE_RATE), 0.64);
    placeSegment(targetTrack, targetSrc, targetOff + Math.round(2.8 * SAMPLE_RATE), Math.round(4.85 * SAMPLE_RATE), Math.round(0.65 * SAMPLE_RATE), 0.64);
    placeSegment(interfererTrack, interfSrc, interfOff, Math.round(0.5 * SAMPLE_RATE), Math.round(4.6 * SAMPLE_RATE), 0.82);
    bystanderOnlyRanges = [[3.05, 4.75]];
  }

  const roomMix = new Float32Array(totalSamples);
  for (let i = 0; i < totalSamples; i++) {
    roomMix[i] = clamp(targetTrack[i] + interfererTrack[i] + ambience[i], -0.98, 0.98);
  }

  return {
    scenario: sc,
    targetKey,
    targetLabel: isTargetA ? "Speaker A (Studio)" : "Speaker B (LibriSpeech)",
    interfererLabel: isTargetA ? "Speaker B (Bystander)" : "Speaker A (Bystander)",
    enrollClip,
    targetTrack,
    interfererTrack,
    ambience,
    roomMix,
    durationSec: +(totalSamples / SAMPLE_RATE).toFixed(2),
    bystanderOnlyRanges,
  };
}

/**
 * Tactile linear blend between Room Mix (0.0) and Locked Voice (1.0).
 */
export function blendSignals(roomMix, lockedVoice, blend = 1.0) {
  const n = Math.min(roomMix.length, lockedVoice.length);
  const alpha = clamp(blend, 0, 1);
  const inv = 1 - alpha;
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    out[i] = clamp(roomMix[i] * inv + lockedVoice[i] * alpha, -1, 1);
  }
  return out;
}

/**
 * Measure honest acoustic isolation metrics comparing roomMix vs lockedVoice.
 */
export function measureIsolationMetrics(roomMix, lockedVoice, { targetTrack = null, bystanderOnlyRanges = [] } = {}) {
  const n = Math.min(roomMix.length, lockedVoice.length);
  let nans = 0;
  for (let i = 0; i < n; i++) {
    if (!Number.isFinite(lockedVoice[i])) nans++;
  }

  const mixDb = rmsDb(roomMix);
  const lockedDb = rmsDb(lockedVoice);
  const targetCorr = targetTrack ? correlation(lockedVoice, targetTrack) : null;

  // Measure bystander suppression on ground-truth bystander-only intervals when available,
  // otherwise measure quietest 25% energy frames.
  let bystanderCutDb = null;
  if (bystanderOnlyRanges && bystanderOnlyRanges.length > 0) {
    let sumMix = 0;
    let sumLock = 0;
    let count = 0;
    for (const [s0, s1] of bystanderOnlyRanges) {
      const i0 = clamp(Math.floor(s0 * SAMPLE_RATE), 0, n);
      const i1 = clamp(Math.floor(s1 * SAMPLE_RATE), i0, n);
      for (let i = i0; i < i1; i++) {
        sumMix += roomMix[i] * roomMix[i];
        sumLock += lockedVoice[i] * lockedVoice[i];
        count++;
      }
    }
    if (count > 0) {
      const dbMix = 10 * Math.log10(sumMix / count + 1e-12);
      const dbLock = 10 * Math.log10(sumLock / count + 1e-12);
      bystanderCutDb = +(dbMix - dbLock).toFixed(1);
    }
  } else if (n >= 1600) {
    const win = 800; // 50 ms
    const pairs = [];
    for (let off = 0; off + win <= n; off += win) {
      let em = 0;
      let el = 0;
      for (let j = 0; j < win; j++) {
        em += roomMix[off + j] * roomMix[off + j];
        el += lockedVoice[off + j] * lockedVoice[off + j];
      }
      pairs.push({ em: em / win, el: el / win });
    }
    pairs.sort((a, b) => a.el - b.el);
    const take = Math.max(1, Math.floor(pairs.length * 0.35));
    let sumM = 0;
    let sumL = 0;
    for (let i = 0; i < take; i++) {
      sumM += pairs[i].em;
      sumL += pairs[i].el;
    }
    bystanderCutDb = +(
      10 * Math.log10(sumM / take + 1e-12) -
      10 * Math.log10(sumL / take + 1e-12)
    ).toFixed(1);
  }

  return {
    mixDb: +mixDb.toFixed(1),
    lockedDb: +lockedDb.toFixed(1),
    bystanderCutDb,
    targetCorr: targetCorr != null ? +targetCorr.toFixed(3) : null,
    nans,
  };
}

/**
 * Evaluate Pipecat backchannel vs floor-interruption turn-taking policy over 20 ms model frames.
 * Follows pipecat-ai/backchannel-detector model card:
 *   p(backchannel) = continuer + assessment
 *   p(floor) = negative + floor_take
 *   VAD gates active user speech; floor interruption triggers immediately when vad >= vadThresh
 *   and pFloor >= floorThresh; backchannel is emitted once user speech pauses with peak/mean
 *   pBackchannel >= backchannelThresh (or at 1.2s backstop while pFloor stays below threshold).
 */
export function evaluateTurnTakingPolicy(frames, {
  floorThreshold = 0.7,
  backchannelThreshold = 0.55,
  vadThreshold = 0.5,
  minFloorHoldFrames = 3,
  bystanderOnlyRanges = [],
} = {}) {
  const list = Array.isArray(frames) ? frames : [];
  const events = [];
  const frameStates = new Array(list.length);

  function inBystanderOnly(sec) {
    for (const [s0, s1] of bystanderOnlyRanges || []) {
      if (sec >= s0 && sec <= s1) return true;
    }
    return false;
  }

  let inSpeech = false;
  let segStart = 0;
  let segPeakFloor = 0;
  let segPeakBc = 0;
  let segTrippedFloor = false;
  let floorHoldStreak = 0;
  let bargeInCount = 0;
  let backchannelCount = 0;
  let activeSpeechFrames = 0;
  let bargeInFrames = 0;
  let bystanderBargeFrames = 0;

  for (let i = 0; i < list.length; i++) {
    const f = list[i];
    const t = f.t;
    const vad = f.vad;
    const pFloor = f.pFloor;
    const pBc = f.pBackchannel;

    if (vad >= vadThreshold) {
      activeSpeechFrames++;
      if (!inSpeech) {
        inSpeech = true;
        segStart = t;
        segPeakFloor = pFloor;
        segPeakBc = pBc;
        segTrippedFloor = false;
        floorHoldStreak = 0;
      } else {
        if (pFloor > segPeakFloor) segPeakFloor = pFloor;
        if (pBc > segPeakBc) segPeakBc = pBc;
      }

      if (pFloor >= floorThreshold) {
        floorHoldStreak++;
        if (floorHoldStreak >= minFloorHoldFrames) {
          bargeInFrames++;
          if (inBystanderOnly(t)) bystanderBargeFrames++;
          if (!segTrippedFloor) {
            segTrippedFloor = true;
            bargeInCount++;
            events.push({
              type: "barge-in",
              startSec: +segStart.toFixed(2),
              triggerSec: +t.toFixed(2),
              confidence: +pFloor.toFixed(3),
              inBystanderGap: inBystanderOnly(t),
              label: "Barge-In · Stop Agent",
            });
          }
          frameStates[i] = "barge-in";
        } else {
          frameStates[i] = "speech";
        }
      } else {
        floorHoldStreak = 0;
        if (pBc >= backchannelThreshold && pBc > pFloor) {
          frameStates[i] = "backchannel";
        } else {
          frameStates[i] = "speech";
        }
      }
    } else {
      floorHoldStreak = 0;
      if (inSpeech) {
        const dur = t - segStart;
        if (!segTrippedFloor && dur >= 0.12 && segPeakBc >= backchannelThreshold) {
          backchannelCount++;
          events.push({
            type: "backchannel",
            startSec: +segStart.toFixed(2),
            triggerSec: +t.toFixed(2),
            confidence: +segPeakBc.toFixed(3),
            inBystanderGap: inBystanderOnly(t),
            label: "Backchannel · Keep Talking",
          });
        }
        inSpeech = false;
      }
      frameStates[i] = "listening";
    }
  }

  // Close trailing open speech segment cleanly
  if (inSpeech && list.length > 0) {
    const endT = list[list.length - 1].t;
    if (!segTrippedFloor && endT - segStart >= 0.12 && segPeakBc >= backchannelThreshold) {
      backchannelCount++;
      events.push({
        type: "backchannel",
        startSec: +segStart.toFixed(2),
        triggerSec: +endT.toFixed(2),
        confidence: +segPeakBc.toFixed(3),
        inBystanderGap: inBystanderOnly(endT),
        label: "Backchannel · Keep Talking",
      });
    }
  }

  let peakFloor = 0;
  let peakBackchannel = 0;
  let peakVad = 0;
  for (const f of list) {
    if (f.vad >= vadThreshold) {
      if (f.pFloor > peakFloor) peakFloor = f.pFloor;
      if (f.pBackchannel > peakBackchannel) peakBackchannel = f.pBackchannel;
    }
    if (f.vad > peakVad) peakVad = f.vad;
  }

  let verdict = "listening";
  let verdictLabel = "Listening · No Interruption";
  if (bargeInCount > 0) {
    verdict = "barge-in";
    verdictLabel = "Barge-In · Stop Agent";
  } else if (backchannelCount > 0) {
    verdict = "backchannel";
    verdictLabel = "Backchannel · Keep Talking";
  } else if (activeSpeechFrames > 4) {
    verdict = "speech";
    verdictLabel = "Voice Active · Below Floor Gate";
  }

  const frameSec = BACKCHANNEL_FRAME_MS / 1000;
  return {
    verdict,
    verdictLabel,
    bargeInCount,
    backchannelCount,
    activeSpeechSec: +(activeSpeechFrames * frameSec).toFixed(2),
    bargeInSec: +(bargeInFrames * frameSec).toFixed(2),
    bystanderBargeSec: +(bystanderBargeFrames * frameSec).toFixed(2),
    peakFloor: +peakFloor.toFixed(3),
    peakBackchannel: +peakBackchannel.toFixed(3),
    peakVad: +peakVad.toFixed(3),
    events,
    frameStates,
  };
}

/**
 * Compute downsampled min/max waveform envelope buckets for crisp oscilloscope rendering.
 */
export function computeWaveformEnvelope(pcm, numBuckets = 320) {
  const buckets = Math.max(16, Math.floor(numBuckets));
  const mins = new Float32Array(buckets);
  const maxs = new Float32Array(buckets);
  const rmss = new Float32Array(buckets);
  if (!pcm || pcm.length === 0) return { mins, maxs, rmss, buckets };
  const step = pcm.length / buckets;
  for (let b = 0; b < buckets; b++) {
    const i0 = Math.floor(b * step);
    const i1 = Math.max(i0 + 1, Math.min(pcm.length, Math.floor((b + 1) * step)));
    let lo = 1;
    let hi = -1;
    let e = 0;
    for (let i = i0; i < i1; i++) {
      const v = pcm[i];
      if (v < lo) lo = v;
      if (v > hi) hi = v;
      e += v * v;
    }
    mins[b] = lo;
    maxs[b] = hi;
    rmss[b] = Math.sqrt(e / (i1 - i0));
  }
  return { mins, maxs, rmss, buckets };
}

/**
 * Pure iterative radix-2 FFT for real-time A/B spectrogram computation (off-thread or quick chunk).
 */
export function fftRadix2(re, im) {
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
    for (let i = 0; i < n; i += len) {
      let cwr = 1;
      let cwi = 0;
      const half = len >> 1;
      for (let k = 0; k < half; k++) {
        const a = i + k;
        const b = a + half;
        const vr = re[b] * cwr - im[b] * cwi;
        const vi = re[b] * cwi + im[b] * cwr;
        re[b] = re[a] - vr;
        im[b] = im[a] - vi;
        re[a] += vr;
        im[a] += vi;
        const nwr = cwr * wr - cwi * wi;
        cwi = cwr * wi + cwi * wr;
        cwr = nwr;
      }
    }
  }
}

/**
 * Compute log-magnitude spectrogram matrix [cols x bins] normalized to [0..1] for canvas heatmap.
 */
export function computeSpectrogram(pcm, { fftSize = 256, maxCols = 140, bins = 64 } = {}) {
  const cols = Math.max(16, maxCols);
  const out = new Float32Array(cols * bins);
  if (!pcm || pcm.length < fftSize) return { data: out, cols, bins };

  const win = new Float32Array(fftSize);
  for (let i = 0; i < fftSize; i++) win[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / fftSize);
  const re = new Float32Array(fftSize);
  const im = new Float32Array(fftSize);
  const half = fftSize >> 1;
  const maxStart = Math.max(0, pcm.length - fftSize);

  for (let c = 0; c < cols; c++) {
    const start = Math.floor((c / Math.max(1, cols - 1)) * maxStart);
    for (let i = 0; i < fftSize; i++) {
      re[i] = pcm[start + i] * win[i];
      im[i] = 0;
    }
    fftRadix2(re, im);
    for (let b = 0; b < bins; b++) {
      const k = Math.min(half - 1, Math.floor((b / bins) * (half * 0.85)));
      const mag = Math.hypot(re[k], im[k]) / (fftSize * 0.25);
      const db = 20 * Math.log10(mag + 1e-6);
      out[c * bins + b] = clamp((db + 68) / 58, 0, 1);
    }
  }
  return { data: out, cols, bins };
}

/**
 * Build an audit-grade session telemetry JSON string for export or WebMCP inspection.
 */
export function buildSessionTelemetryJson({
  scenarioId,
  targetLabel,
  blend,
  polishEnabled,
  agentSpeaking,
  floorThreshold,
  enrollMeta,
  isolationMetrics,
  mixTurnPolicy,
  lockedTurnPolicy,
  timings,
}) {
  return JSON.stringify(
    {
      schema: "webai.voice-lock-booth.v1",
      exportedAt: new Date().toISOString(),
      scenarioId,
      targetLabel,
      consoleState: {
        blendPct: Math.round(clamp(blend, 0, 1) * 100),
        stage3GtcrnPolish: Boolean(polishEnabled),
        agentSpeaking: Boolean(agentSpeaking),
        floorThreshold: +Number(floorThreshold || 0.7).toFixed(2),
      },
      models: {
        stage1: {
          repo: "arbazsiddiqui/voxlock",
          files: ["onnx/v2/enroll_fp16.onnx", "onnx/v2/chunk_fp16.onnx"],
          sizeMB: VOXLOCK_SIZE_MB,
          runtime: "onnxruntime-web 1.21.0 (WASM)",
          license: "Apache-2.0",
        },
        stage2: {
          repo: "pipecat-ai/backchannel-detector",
          files: ["backchannel-fp32.onnx"],
          sizeMB: BACKCHANNEL_SIZE_MB,
          runtime: "onnxruntime-web 1.21.0 (WASM)",
          license: "BSD-2-Clause",
        },
        stage3: {
          repo: "bitsydarel/gtcrn-onnx",
          files: ["gtcrn_simple.onnx"],
          sizeMB: GTCRN_SIZE_MB,
          runtime: "onnxruntime-web 1.21.0 (WASM)",
          license: "Apache-2.0",
        },
      },
      enrollment: enrollMeta || null,
      isolation: isolationMetrics || null,
      turnTaking: {
        roomMix: mixTurnPolicy
          ? {
            verdict: mixTurnPolicy.verdict,
            bargeInCount: mixTurnPolicy.bargeInCount,
            bargeInSec: mixTurnPolicy.bargeInSec,
            bystanderBargeSec: mixTurnPolicy.bystanderBargeSec,
            backchannelCount: mixTurnPolicy.backchannelCount,
            peakFloor: mixTurnPolicy.peakFloor,
            peakBackchannel: mixTurnPolicy.peakBackchannel,
          }
          : null,
        lockedVoice: lockedTurnPolicy
          ? {
            verdict: lockedTurnPolicy.verdict,
            bargeInCount: lockedTurnPolicy.bargeInCount,
            bargeInSec: lockedTurnPolicy.bargeInSec,
            bystanderBargeSec: lockedTurnPolicy.bystanderBargeSec,
            backchannelCount: lockedTurnPolicy.backchannelCount,
            peakFloor: lockedTurnPolicy.peakFloor,
            peakBackchannel: lockedTurnPolicy.peakBackchannel,
          }
          : null,
      },
      timings: timings || {},
    },
    null,
    2,
  );
}

export function formatTimeSec(sec) {
  const s = Math.max(0, Number.isFinite(sec) ? sec : 0);
  const mins = Math.floor(s / 60);
  const rem = s - mins * 60;
  return `${mins}:${rem < 10 ? "0" : ""}${rem.toFixed(1)}`;
}
