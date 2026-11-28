// Pure, browser-free DSP, preset synthesis, VAD+diarization fusion, silence-trim planning,
// OPFS draft serialization, and snapshot-stamped WAV/SRT/VTT/MD/CSV/JSON exporters for
// /showcases/podcast-studio/ ("Podcast & Meeting Cleaner + Subtitle Studio").
//
// Zero DOM or Web API globals so Node unit tests can import and verify every algorithm cleanly.

export const SAMPLE_RATE = 16000;
export const MAX_UPLOAD_DURATION_SEC = 90;

export const GTCRN_MODEL_ID = "bitsydarel/gtcrn-onnx";
export const GTCRN_SIZE_MB = 1;
export const SILERO_VAD_MODEL_ID = "onnx-community/silero-vad";
export const SILERO_VAD_SIZE_MB = 2;
export const PYANNOTE_MODEL_ID = "onnx-community/pyannote-segmentation-3.0";
export const PYANNOTE_SIZE_MB = 6;
export const MOONSHINE_MODEL_ID = "onnx-community/moonshine-base-ONNX";
export const MOONSHINE_DTYPE = "q8";
export const MOONSHINE_SIZE_MB = 65;
export const TOTAL_BUNDLE_SIZE_MB =
  GTCRN_SIZE_MB + SILERO_VAD_SIZE_MB + PYANNOTE_SIZE_MB + MOONSHINE_SIZE_MB;

// Existing tracked rights-cleared/attributed repo audio clips — ZERO new audio files on disk.
export const LICENSED_AUDIO_SOURCES = Object.freeze({
  jfk: Object.freeze({
    id: "jfk",
    path: "models/gtcrn-speech-enhancement/jfk.wav",
    speaker: "John F. Kennedy (1961 inaugural excerpt)",
    license: "Public domain (U.S. federal government work, 17 U.S.C. § 105)",
    ledgerHash: "627f0e49f927ffcd4120ed60a035ff2f8d448e2e7469452c7ecaffed06fe135b",
  }),
  libri: Object.freeze({
    id: "libri",
    path: "models/wav2vec2-large-xlsr-53-gender-recognition-librispeech/libri-61-70968-0000-16k-mono.wav",
    speaker: "Paul-Gabriel Wiener (LibriSpeech test-clean 61-70968-0000)",
    license: "CC BY 4.0 (OpenSLR SLR12 / LibriVox)",
    ledgerHash: "1fb553adb5a6389eef5b7ebdbf9ed2a6082518a646ce9bf872bf33b964eedc14",
  }),
});

export const SPEAKER_TOKEN_SLOTS = Object.freeze([
  Object.freeze({ id: "spk-0", defaultName: "Speaker A", token: "--accent" }),
  Object.freeze({ id: "spk-1", defaultName: "Speaker B", token: "--good" }),
  Object.freeze({ id: "spk-2", defaultName: "Speaker C", token: "--warn" }),
  Object.freeze({ id: "spk-3", defaultName: "Speaker D", token: "--bad" }),
]);

export const STUDIO_PRESETS = Object.freeze([
  Object.freeze({
    id: "cafe-interview",
    label: "Café Two-Speaker Interview",
    badge: "2 Speakers · 5.0 dB SNR · 3.4s pauses",
    description:
      "Two distinct voices alternating across café HVAC noise and deliberate dead-air gaps so GTCRN SNR gain, Silero silence cuts, Pyannote speaker turns, and Moonshine transcripts all stand out cleanly.",
    noiseProfile: "cafe-hvac",
    snrDb: 5.0,
    seed: 20261128,
    defaultSpeakerNames: Object.freeze({ "spk-0": "Host", "spk-1": "Guest", "spk-2": "Producer" }),
    timeline: Object.freeze([
      Object.freeze({ type: "silence", durationSec: 0.55 }),
      Object.freeze({ type: "clip", source: "jfk", startSec: 0.0, endSec: 2.25, label: "Host" }),
      Object.freeze({ type: "silence", durationSec: 1.25 }),
      Object.freeze({ type: "clip", source: "libri", startSec: 0.04, endSec: 4.86, label: "Guest" }),
      Object.freeze({ type: "silence", durationSec: 1.25 }),
      Object.freeze({ type: "clip", source: "jfk", startSec: 7.7, endSec: 10.95, label: "Host" }),
      Object.freeze({ type: "silence", durationSec: 0.55 }),
    ]),
  }),
  Object.freeze({
    id: "remote-standup",
    label: "Remote Standup + Mains Hum",
    badge: "2 Speakers · 5.5 dB SNR · 50 Hz hum",
    description:
      "Alternating standup check-in overlaid with 50 Hz electrical mains hum and laptop fan noise plus a 1.4 s mute pause.",
    noiseProfile: "mains-fan",
    snrDb: 5.5,
    seed: 91042,
    defaultSpeakerNames: Object.freeze({ "spk-0": "Lead", "spk-1": "Engineer", "spk-2": "PM" }),
    timeline: Object.freeze([
      Object.freeze({ type: "silence", durationSec: 0.4 }),
      Object.freeze({ type: "clip", source: "libri", startSec: 0.04, endSec: 4.86, label: "Lead" }),
      Object.freeze({ type: "silence", durationSec: 1.4 }),
      Object.freeze({ type: "clip", source: "jfk", startSec: 2.95, endSec: 7.55, label: "Engineer" }),
      Object.freeze({ type: "silence", durationSec: 0.55 }),
    ]),
  }),
  Object.freeze({
    id: "archival-keynote",
    label: "Archival Broadcast + Tape Hiss",
    badge: "1 Speaker · 8.5 dB SNR · Natural pauses",
    description:
      "Full 11-second archival speech excerpt under broadband analog tape hiss to benchmark noise-floor suppression and rhetorical pause trimming.",
    noiseProfile: "tape-hiss",
    snrDb: 8.5,
    seed: 7741,
    defaultSpeakerNames: Object.freeze({ "spk-0": "Keynote", "spk-1": "Speaker B", "spk-2": "Speaker C" }),
    timeline: Object.freeze([
      Object.freeze({ type: "silence", durationSec: 0.35 }),
      Object.freeze({ type: "clip", source: "jfk", startSec: 0.0, endSec: 10.95, label: "Keynote" }),
      Object.freeze({ type: "silence", durationSec: 0.45 }),
    ]),
  }),
]);

export function getPresetById(id) {
  return STUDIO_PRESETS.find((p) => p.id === id) || STUDIO_PRESETS[0];
}

export function clampNumber(value, min, max, fallback = min) {
  const n = Number(value);
  if (!Number.isFinite(n)) return fallback;
  return Math.max(min, Math.min(max, n));
}

export function computeRms(samples, start = 0, end = samples?.length || 0) {
  if (!samples || !samples.length) return 0;
  const lo = Math.max(0, Math.floor(start));
  const hi = Math.min(samples.length, Math.floor(end));
  if (hi <= lo) return 0;
  let sum = 0;
  for (let i = lo; i < hi; i++) {
    const v = samples[i];
    sum += v * v;
  }
  return Math.sqrt(sum / (hi - lo));
}

export function normalizeSpeechSegment(pcm, { targetRms = 0.14, maxPeak = 0.9, fadeSamples = 240 } = {}) {
  const out = new Float32Array(pcm.length);
  if (!pcm.length) return out;
  const r = computeRms(pcm);
  let gain = r > 1e-5 ? targetRms / r : 1;
  let peak = 0;
  for (let i = 0; i < pcm.length; i++) {
    const a = Math.abs(pcm[i] * gain);
    if (a > peak) peak = a;
  }
  if (peak > maxPeak) gain *= maxPeak / peak;
  const fade = Math.min(fadeSamples, Math.floor(pcm.length / 4));
  for (let i = 0; i < pcm.length; i++) {
    let w = 1;
    if (fade > 0 && i < fade) {
      w = 0.5 * (1 - Math.cos((Math.PI * i) / fade));
    } else if (fade > 0 && i >= pcm.length - fade) {
      const d = pcm.length - 1 - i;
      w = 0.5 * (1 - Math.cos((Math.PI * d) / fade));
    }
    out[i] = pcm[i] * gain * w;
  }
  return out;
}

/**
 * Deterministic PRNG + shaped realistic studio noise profiles (zero external audio files).
 * Profiles: "cafe-hvac" (pink room murmur + 60 Hz HVAC harmonics), "mains-fan" (50 Hz mains hum
 * + broadband fan hiss), "tape-hiss" (gentle warm broadband tape hiss).
 */
export function synthesizeStudioNoise(length, profile = "cafe-hvac", seed = 1337, sampleRate = SAMPLE_RATE) {
  const n = Math.max(0, Math.floor(length));
  const out = new Float32Array(n);
  if (!n) return out;
  let s = (seed >>> 0) || 1;
  const nextRand = () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return (s / 0xffffffff) * 2 - 1;
  };

  let b0 = 0, b1 = 0, b2 = 0, lp = 0;
  for (let i = 0; i < n; i++) {
    const white = nextRand();
    // Paul Kellet 3-pole pink approximation
    b0 = 0.99765 * b0 + white * 0.099046;
    b1 = 0.963 * b1 + white * 0.2965164;
    b2 = 0.57 * b2 + white * 1.0526913;
    const pink = (b0 + b1 + b2 + white * 0.1848) * 0.24;
    lp = 0.88 * lp + 0.12 * white;
    const t = i / sampleRate;

    if (profile === "mains-fan") {
      const hum =
        0.55 * Math.sin(2 * Math.PI * 50 * t) +
        0.3 * Math.sin(2 * Math.PI * 100 * t + 0.4) +
        0.18 * Math.sin(2 * Math.PI * 150 * t + 1.1) +
        0.1 * Math.sin(2 * Math.PI * 250 * t);
      out[i] = hum * 0.52 + pink * 0.55 + white * 0.22;
    } else if (profile === "tape-hiss") {
      out[i] = white * 0.58 + pink * 0.42;
    } else {
      // cafe-hvac: realistic room murmur + subtle 60 Hz HVAC drone + gentle modulation
      const mod = 0.85 + 0.15 * Math.sin(2 * Math.PI * 0.37 * t);
      const hvac = 0.28 * Math.sin(2 * Math.PI * 60 * t) + 0.14 * Math.sin(2 * Math.PI * 120 * t + 0.6);
      out[i] = (pink * 0.72 + lp * 0.48 + white * 0.16) * mod + hvac;
    }
  }
  return out;
}

/**
 * Assemble a curated multi-speaker noisy studio preset client-side from already-tracked
 * licensed repo speech buffers (`jfk`, `libri`), preserving the clean dry reference so
 * GTCRN SNR gain is directly measurable.
 */
export function buildPresetMix(preset, sourcePcms, { sampleRate = SAMPLE_RATE } = {}) {
  if (!preset || !Array.isArray(preset.timeline)) {
    throw new Error("Invalid studio preset specification.");
  }
  const chunks = [];
  let totalSamples = 0;
  let speechEnergySum = 0;
  let speechSampleCount = 0;

  for (const item of preset.timeline) {
    if (item.type === "silence") {
      const len = Math.max(0, Math.round(item.durationSec * sampleRate));
      chunks.push(new Float32Array(len));
      totalSamples += len;
    } else if (item.type === "clip") {
      const src = sourcePcms?.[item.source];
      if (!src || !src.length) {
        throw new Error(`Missing source PCM buffer for preset clip "${item.source}".`);
      }
      const startIdx = Math.max(0, Math.min(src.length, Math.round((item.startSec || 0) * sampleRate)));
      const endIdx = Math.max(
        startIdx,
        Math.min(src.length, Math.round((item.endSec || src.length / sampleRate) * sampleRate)),
      );
      const rawSlice = src.subarray(startIdx, endIdx);
      const normed = normalizeSpeechSegment(rawSlice, { targetRms: 0.145, maxPeak: 0.88, fadeSamples: 240 });
      for (let i = 0; i < normed.length; i++) speechEnergySum += normed[i] * normed[i];
      speechSampleCount += normed.length;
      chunks.push(normed);
      totalSamples += normed.length;
    }
  }

  const cleanRef = new Float32Array(totalSamples);
  let cursor = 0;
  for (const chunk of chunks) {
    cleanRef.set(chunk, cursor);
    cursor += chunk.length;
  }

  const noise = synthesizeStudioNoise(totalSamples, preset.noiseProfile, preset.seed, sampleRate);
  const activeSpeechRms = speechSampleCount > 0 ? Math.sqrt(speechEnergySum / speechSampleCount) : 0.14;
  const noiseRms = computeRms(noise) || 1e-6;
  const targetSnrDb = clampNumber(preset.snrDb, -6, 30, 5);
  const noiseGain = activeSpeechRms / (noiseRms * Math.pow(10, targetSnrDb / 20));

  const noisy = new Float32Array(totalSamples);
  let peak = 0;
  for (let i = 0; i < totalSamples; i++) {
    const v = cleanRef[i] + noise[i] * noiseGain;
    noisy[i] = v;
    const a = Math.abs(v);
    if (a > peak) peak = a;
  }
  const scale = peak > 0.96 ? 0.96 / peak : 1;
  if (scale < 1) {
    for (let i = 0; i < totalSamples; i++) {
      noisy[i] *= scale;
      cleanRef[i] *= scale;
    }
  }

  return {
    noisy,
    cleanRef,
    sampleRate,
    durationSec: totalSamples / sampleRate,
    targetSnrDb,
  };
}

/**
 * Downsample a mono PCM waveform into `binCount` envelope buckets { min, max, rms }
 * for zero-jank HiDPI canvas waveform rendering.
 */
export function computeWaveformEnvelope(pcm, binCount = 360) {
  const bins = Math.max(16, Math.min(2048, Math.floor(binCount)));
  const min = new Float32Array(bins);
  const max = new Float32Array(bins);
  const rms = new Float32Array(bins);
  if (!pcm || !pcm.length) return { min, max, rms, bins };

  const len = pcm.length;
  for (let b = 0; b < bins; b++) {
    const start = Math.floor((b * len) / bins);
    const end = Math.max(start + 1, Math.floor(((b + 1) * len) / bins));
    let lo = 1;
    let hi = -1;
    let sq = 0;
    let count = 0;
    for (let i = start; i < end && i < len; i++) {
      const v = pcm[i];
      if (v < lo) lo = v;
      if (v > hi) hi = v;
      sq += v * v;
      count++;
    }
    min[b] = count ? lo : 0;
    max[b] = count ? hi : 0;
    rms[b] = count ? Math.sqrt(sq / count) : 0;
  }
  return { min, max, rms, bins };
}

/**
 * Estimate audio noise floor (RMS of quietest 15% of 20 ms frames) — works with or without clean reference.
 */
export function estimateNoiseFloorRms(pcm, sampleRate = SAMPLE_RATE) {
  if (!pcm || !pcm.length) return 0;
  const frameLen = Math.max(64, Math.floor(sampleRate * 0.02));
  const frameCount = Math.floor(pcm.length / frameLen);
  if (frameCount < 4) return computeRms(pcm);
  const energies = new Float32Array(frameCount);
  for (let f = 0; f < frameCount; f++) {
    energies[f] = computeRms(pcm, f * frameLen, (f + 1) * frameLen);
  }
  energies.sort();
  const k = Math.max(1, Math.floor(frameCount * 0.15));
  let sum = 0;
  for (let i = 0; i < k; i++) sum += energies[i];
  return sum / k;
}

export function computeSnrVsCleanDb(signal, cleanRef) {
  if (!signal || !cleanRef) return null;
  const n = Math.min(signal.length, cleanRef.length);
  if (n < 64) return null;
  let sigPow = 0;
  let errPow = 0;
  for (let i = 0; i < n; i++) {
    const c = cleanRef[i];
    const d = signal[i] - c;
    sigPow += c * c;
    errPow += d * d;
  }
  if (sigPow <= 1e-12) return null;
  return 10 * Math.log10(sigPow / Math.max(1e-12, errPow));
}

export function measureDenoiseMetrics({ rawPcm, enhancedPcm, cleanRefPcm = null, sampleRate = SAMPLE_RATE }) {
  if (!rawPcm || !rawPcm.length) return null;
  const rawFloor = estimateNoiseFloorRms(rawPcm, sampleRate);
  const rawFloorDb = 20 * Math.log10(Math.max(1e-6, rawFloor));
  const rawRms = computeRms(rawPcm);
  const inputSnrDb = cleanRefPcm ? computeSnrVsCleanDb(rawPcm, cleanRefPcm) : null;

  if (!enhancedPcm || !enhancedPcm.length) {
    return {
      hasEnhanced: false,
      rawRms,
      enhancedRms: null,
      rawNoiseFloorDb: rawFloorDb,
      enhancedNoiseFloorDb: null,
      noiseFloorDropDb: null,
      inputSnrDb,
      outputSnrDb: null,
      snrGainDb: null,
    };
  }

  const enhFloor = estimateNoiseFloorRms(enhancedPcm, sampleRate);
  const enhFloorDb = 20 * Math.log10(Math.max(1e-6, enhFloor));
  const enhRms = computeRms(enhancedPcm);
  const outputSnrDb = cleanRefPcm ? computeSnrVsCleanDb(enhancedPcm, cleanRefPcm) : null;

  return {
    hasEnhanced: true,
    rawRms,
    enhancedRms: enhRms,
    rawNoiseFloorDb: rawFloorDb,
    enhancedNoiseFloorDb: enhFloorDb,
    noiseFloorDropDb: rawFloorDb - enhFloorDb,
    inputSnrDb,
    outputSnrDb,
    snrGainDb: inputSnrDb != null && outputSnrDb != null ? outputSnrDb - inputSnrDb : null,
  };
}

/**
 * Re-derive Silero VAD speech segments client-side from cached per-frame probabilities
 * for 0 ms live threshold & silence-cut tuning without re-running the worker.
 */
export function deriveVadSegmentsFromProbs(probs, frameSec = 512 / SAMPLE_RATE, opts = {}) {
  if (!probs || !probs.length) return [];
  const onT = clampNumber(opts.threshold, 0.05, 0.95, 0.45);
  const offT = clampNumber(opts.negThreshold ?? Math.max(0.12, onT - 0.15), 0.05, onT, Math.max(0.12, onT - 0.15));
  const minSpeech = clampNumber(opts.minSpeechMs, 50, 2000, 220) / 1000;
  const minSilence = clampNumber(opts.minSilenceMs, 40, 2000, 140) / 1000;
  const pad = clampNumber(opts.speechPadMs, 0, 400, 40) / 1000;

  const raw = [];
  let inSpeech = false;
  let start = 0;
  let silenceRun = 0;
  for (let i = 0; i < probs.length; i++) {
    const t = i * frameSec;
    if (!inSpeech) {
      if (probs[i] >= onT) {
        inSpeech = true;
        start = t;
        silenceRun = 0;
      }
    } else if (probs[i] < offT) {
      silenceRun += frameSec;
      if (silenceRun >= minSilence) {
        const end = t - silenceRun + frameSec;
        if (end - start >= minSpeech) raw.push({ start, end });
        inSpeech = false;
        silenceRun = 0;
      }
    } else {
      silenceRun = 0;
    }
  }
  const dur = probs.length * frameSec;
  if (inSpeech && dur - start >= minSpeech) {
    raw.push({ start, end: dur });
  }
  // Apply symmetric padding & merge overlapping padded regions
  const merged = [];
  for (const s of raw) {
    const pStart = Math.max(0, s.start - pad);
    const pEnd = Math.min(dur, s.end + pad);
    const prev = merged[merged.length - 1];
    if (prev && pStart <= prev.end + 0.02) {
      prev.end = Math.max(prev.end, pEnd);
    } else {
      merged.push({ start: pStart, end: pEnd });
    }
  }
  return merged;
}

/**
 * Fuse Silero VAD frame-accurate speech intervals with Pyannote Segmentation 3.0 speaker turns
 * into clean, monotonic, speaker-attributed turns ready for Moonshine Base ASR & editing.
 */
export function fuseVadAndDiarization({
  vadSegments = [],
  diarSegments = [],
  durationSec = 0,
  minTurnSec = 0.2,
  mergeGapSec = 0.35,
} = {}) {
  const dur = Math.max(0, Number(durationSec) || 0);
  const validVad = (vadSegments || [])
    .filter((s) => Number.isFinite(s?.start) && Number.isFinite(s?.end) && s.end > s.start)
    .map((s) => ({ start: Math.max(0, s.start), end: Math.min(dur || s.end, s.end) }))
    .sort((a, b) => a.start - b.start);

  const validDiar = (diarSegments || [])
    .filter((s) => Number.isFinite(s?.start) && Number.isFinite(s?.end) && s.end > s.start)
    .map((s) => ({
      rawId: Number.isFinite(s.id) ? s.id : 0,
      start: Math.max(0, s.start),
      end: Math.min(dur || s.end, s.end),
      confidence: clampNumber(s.confidence, 0, 1, 0.8),
    }))
    .sort((a, b) => a.start - b.start);

  // Remap raw Pyannote IDs (which can be e.g. 0, 2) deterministically by first appearance -> spk-0, spk-1, ...
  const rawToCanon = new Map();
  const canonKey = (rawId) => {
    if (!rawToCanon.has(rawId)) {
      const idx = rawToCanon.size;
      rawToCanon.set(rawId, `spk-${idx}`);
    }
    return rawToCanon.get(rawId);
  };

  let preliminary = [];

  if (validVad.length > 0 && validDiar.length > 0) {
    // Intersect every VAD speech span against Pyannote speaker intervals, falling back to dominant speaker
    for (const v of validVad) {
      const overlapping = validDiar
        .map((d) => {
          const s = Math.max(v.start, d.start);
          const e = Math.min(v.end, d.end);
          return e > s ? { start: s, end: e, rawId: d.rawId, confidence: d.confidence } : null;
        })
        .filter(Boolean);

      if (!overlapping.length) {
        // Pick nearest Pyannote segment by midpoint distance
        const mid = (v.start + v.end) / 2;
        let best = validDiar[0];
        let bestDist = Infinity;
        for (const d of validDiar) {
          const dist = Math.abs((d.start + d.end) / 2 - mid);
          if (dist < bestDist) {
            bestDist = dist;
            best = d;
          }
        }
        preliminary.push({
          speakerKey: canonKey(best.rawId),
          start: v.start,
          end: v.end,
          confidence: best.confidence,
          hasOverlap: false,
        });
      } else {
        // Compute speaker time inside this VAD span; split only if another speaker holds >= 0.65 s cleanly
        const bySpeaker = new Map();
        for (const ov of overlapping) {
          const k = canonKey(ov.rawId);
          bySpeaker.set(k, (bySpeaker.get(k) || 0) + (ov.end - ov.start));
        }
        const significant = [...bySpeaker.entries()]
          .filter(([, sec]) => sec >= Math.max(minTurnSec, 0.65))
          .sort((a, b) => b[1] - a[1]);

        if (significant.length <= 1) {
          const dominantKey = significant[0]?.[0] || [...bySpeaker.entries()].sort((a, b) => b[1] - a[1])[0]?.[0] || canonKey(overlapping[0].rawId);
          const avgConf = overlapping.reduce((acc, x) => acc + x.confidence, 0) / overlapping.length;
          preliminary.push({
            speakerKey: dominantKey,
            start: v.start,
            end: v.end,
            confidence: avgConf,
            hasOverlap: bySpeaker.size > 1,
          });
        } else {
          // Preserve chronological speaker sub-turns inside a continuous speech block
          const ordered = overlapping.sort((a, b) => a.start - b.start);
          for (const ov of ordered) {
            if (ov.end - ov.start < minTurnSec) continue;
            preliminary.push({
              speakerKey: canonKey(ov.rawId),
              start: ov.start,
              end: ov.end,
              confidence: ov.confidence,
              hasOverlap: true,
            });
          }
        }
      }
    }
  } else if (validDiar.length > 0) {
    for (const d of validDiar) {
      if (d.end - d.start < minTurnSec) continue;
      preliminary.push({
        speakerKey: canonKey(d.rawId),
        start: d.start,
        end: d.end,
        confidence: d.confidence,
        hasOverlap: false,
      });
    }
  } else if (validVad.length > 0) {
    for (const v of validVad) {
      if (v.end - v.start < minTurnSec) continue;
      preliminary.push({
        speakerKey: "spk-0",
        start: v.start,
        end: v.end,
        confidence: 1,
        hasOverlap: false,
      });
    }
  } else if (dur > 0) {
    preliminary.push({
      speakerKey: "spk-0",
      start: 0,
      end: dur,
      confidence: 1,
      hasOverlap: false,
    });
  }

  // Merge adjacent micro-turns from the same speaker separated by <= mergeGapSec, and absorb
  // tiny (< 0.50 s) onset/edge transients immediately abutting a longer turn (gap <= 0.22 s).
  preliminary.sort((a, b) => a.start - b.start);
  const merged = [];
  for (const seg of preliminary) {
    const prev = merged[merged.length - 1];
    if (prev && prev.speakerKey === seg.speakerKey && seg.start - prev.end <= mergeGapSec) {
      const prevDur = prev.end - prev.start;
      const segDur = seg.end - seg.start;
      prev.end = Math.max(prev.end, seg.end);
      prev.confidence = (prev.confidence * prevDur + seg.confidence * segDur) / Math.max(1e-6, prevDur + segDur);
      prev.hasOverlap = prev.hasOverlap || seg.hasOverlap;
    } else if (prev && seg.start - prev.end <= 0.22) {
      const prevDur = prev.end - prev.start;
      const segDur = seg.end - seg.start;
      if (prevDur < 0.5 && segDur >= prevDur * 1.6) {
        prev.speakerKey = seg.speakerKey;
        prev.end = Math.max(prev.end, seg.end);
        prev.confidence = seg.confidence;
        prev.hasOverlap = prev.hasOverlap || seg.hasOverlap;
      } else if (segDur < 0.5 && prevDur >= segDur * 1.6) {
        prev.end = Math.max(prev.end, seg.end);
        prev.hasOverlap = prev.hasOverlap || seg.hasOverlap;
      } else {
        merged.push({ ...seg });
      }
    } else {
      merged.push({ ...seg });
    }
  }

  // Re-canonicalize speaker keys sequentially by final first appearance (spk-0, spk-1, ...)
  const finalCanon = new Map();
  return merged.map((seg, i) => {
    if (!finalCanon.has(seg.speakerKey)) {
      finalCanon.set(seg.speakerKey, `spk-${finalCanon.size}`);
    }
    return {
      id: `turn-${i + 1}`,
      index: i + 1,
      speakerKey: finalCanon.get(seg.speakerKey),
      start: Number(seg.start.toFixed(3)),
      end: Number(seg.end.toFixed(3)),
      confidence: Number(clampNumber(seg.confidence, 0, 1, 1).toFixed(3)),
      hasOverlap: Boolean(seg.hasOverlap),
      text: "",
      asrMs: null,
      tokens: null,
    };
  });
}

/**
 * Plan dead-air silence compression from speech segments (Silero VAD or fused turns) and build a
 * monotonic raw-to-trimmed time remapper so WAV audio and SRT/VTT subtitles stay frame-locked.
 */
export function computeSilenceTrimPlan({
  durationSec = 0,
  speechSegments = [],
  enabled = true,
  minGapSec = 0.6,
  keepPauseSec = 0.18,
} = {}) {
  const dur = Math.max(0, Number(durationSec) || 0);
  const minGap = clampNumber(minGapSec, 0.25, 3.0, 0.6);
  const keepPause = clampNumber(keepPauseSec, 0.05, minGap * 0.8, 0.18);

  if (!enabled || !dur || !speechSegments.length) {
    const keptRanges = dur > 0 ? [{ rawStart: 0, rawEnd: dur, trimStart: 0, trimEnd: dur }] : [];
    return {
      enabled: Boolean(enabled),
      rawDurationSec: dur,
      trimmedDurationSec: dur,
      savedSec: 0,
      savedPct: 0,
      cuts: [],
      keptRanges,
      mapRawToTrimmedTime: (t) => clampNumber(t, 0, dur, 0),
    };
  }

  // Merge sorted speech intervals cleanly
  const speech = [...speechSegments]
    .filter((s) => Number.isFinite(s?.start) && Number.isFinite(s?.end) && s.end > s.start)
    .map((s) => ({ start: clampNumber(s.start, 0, dur, 0), end: clampNumber(s.end, 0, dur, dur) }))
    .sort((a, b) => a.start - b.start);

  const merged = [];
  for (const s of speech) {
    const prev = merged[merged.length - 1];
    if (prev && s.start <= prev.end) {
      prev.end = Math.max(prev.end, s.end);
    } else {
      merged.push({ ...s });
    }
  }

  const cuts = [];
  const halfKeep = keepPause / 2;

  // Leading dead air
  if (merged[0].start > minGap) {
    const cutEnd = Math.max(0, merged[0].start - halfKeep);
    if (cutEnd > 0.05) {
      cuts.push({ rawStart: 0, rawEnd: cutEnd, removedSec: cutEnd });
    }
  }

  // Interior dead-air gaps between speech spans
  for (let i = 0; i < merged.length - 1; i++) {
    const gapStart = merged[i].end;
    const gapEnd = merged[i + 1].start;
    const gapLen = gapEnd - gapStart;
    if (gapLen > minGap) {
      const cutStart = gapStart + halfKeep;
      const cutEnd = gapEnd - halfKeep;
      if (cutEnd - cutStart > 0.05) {
        cuts.push({ rawStart: cutStart, rawEnd: cutEnd, removedSec: cutEnd - cutStart });
      }
    }
  }

  // Trailing dead air
  const lastEnd = merged[merged.length - 1].end;
  if (dur - lastEnd > minGap) {
    const cutStart = Math.min(dur, lastEnd + halfKeep);
    if (dur - cutStart > 0.05) {
      cuts.push({ rawStart: cutStart, rawEnd: dur, removedSec: dur - cutStart });
    }
  }

  // Build complementary keptRanges with exact trimmed timeline offsets
  const keptRanges = [];
  let rawCursor = 0;
  let trimCursor = 0;
  for (const cut of cuts) {
    if (cut.rawStart > rawCursor) {
      const len = cut.rawStart - rawCursor;
      keptRanges.push({
        rawStart: rawCursor,
        rawEnd: cut.rawStart,
        trimStart: trimCursor,
        trimEnd: trimCursor + len,
      });
      trimCursor += len;
    }
    rawCursor = cut.rawEnd;
  }
  if (rawCursor < dur) {
    const len = dur - rawCursor;
    keptRanges.push({
      rawStart: rawCursor,
      rawEnd: dur,
      trimStart: trimCursor,
      trimEnd: trimCursor + len,
    });
    trimCursor += len;
  }

  const savedSec = Math.max(0, dur - trimCursor);
  const savedPct = dur > 0 ? (savedSec / dur) * 100 : 0;

  const mapRawToTrimmedTime = (rawTime) => {
    const t = clampNumber(rawTime, 0, dur, 0);
    let removed = 0;
    for (const c of cuts) {
      if (t >= c.rawEnd) {
        removed += c.rawEnd - c.rawStart;
      } else if (t > c.rawStart) {
        removed += t - c.rawStart;
        break;
      } else {
        break;
      }
    }
    return clampNumber(t - removed, 0, trimCursor, 0);
  };

  return {
    enabled: true,
    rawDurationSec: dur,
    trimmedDurationSec: trimCursor,
    savedSec,
    savedPct,
    cuts,
    keptRanges,
    mapRawToTrimmedTime,
  };
}

/**
 * Render a silence-trimmed Float32Array PCM track using 8 ms raised-cosine boundary crossfades
 * so splice points are click-free in both Web Audio audition and exported 16-bit WAV files.
 */
export function renderTrimmedPcm(pcm, sampleRate = SAMPLE_RATE, trimPlan = null) {
  if (!pcm || !pcm.length) return new Float32Array(0);
  if (!trimPlan || !trimPlan.enabled || !trimPlan.cuts?.length) {
    return pcm.slice();
  }
  const fadeLen = Math.min(128, Math.round(sampleRate * 0.008)); // 8 ms anti-click splice fade
  const slices = [];
  let total = 0;
  for (const r of trimPlan.keptRanges) {
    const s = Math.max(0, Math.min(pcm.length, Math.round(r.rawStart * sampleRate)));
    const e = Math.max(s, Math.min(pcm.length, Math.round(r.rawEnd * sampleRate)));
    if (e > s) {
      const seg = pcm.slice(s, e);
      const localFade = Math.min(fadeLen, Math.floor(seg.length / 4));
      if (localFade > 0) {
        for (let i = 0; i < localFade; i++) {
          const w = 0.5 * (1 - Math.cos((Math.PI * i) / localFade));
          seg[i] *= w;
          seg[seg.length - 1 - i] *= w;
        }
      }
      slices.push(seg);
      total += seg.length;
    }
  }
  const out = new Float32Array(total);
  let off = 0;
  for (const seg of slices) {
    out.set(seg, off);
    off += seg.length;
  }
  return out;
}

/**
 * Encode mono Float32Array PCM into a standard 44-byte header 16-bit signed little-endian RIFF WAV.
 */
export function encodeWav16BitMono(samples, sampleRate = SAMPLE_RATE) {
  const n = samples?.length || 0;
  const sr = Math.max(8000, Math.round(Number(sampleRate) || SAMPLE_RATE));
  const byteLength = 44 + n * 2;
  const buf = new ArrayBuffer(byteLength);
  const dv = new DataView(buf);
  const writeAscii = (offset, str) => {
    for (let i = 0; i < str.length; i++) dv.setUint8(offset + i, str.charCodeAt(i));
  };

  writeAscii(0, "RIFF");
  dv.setUint32(4, 36 + n * 2, true);
  writeAscii(8, "WAVE");
  writeAscii(12, "fmt ");
  dv.setUint32(16, 16, true); // PCM chunk size
  dv.setUint16(20, 1, true); // PCM format
  dv.setUint16(22, 1, true); // Mono
  dv.setUint32(24, sr, true);
  dv.setUint32(28, sr * 2, true); // Byte rate
  dv.setUint16(32, 2, true); // Block align
  dv.setUint16(34, 16, true); // Bits per sample
  writeAscii(36, "data");
  dv.setUint32(40, n * 2, true);

  let off = 44;
  for (let i = 0; i < n; i++) {
    const clamped = Math.max(-1, Math.min(1, samples[i] || 0));
    dv.setInt16(off, clamped < 0 ? Math.round(clamped * 0x8000) : Math.round(clamped * 0x7fff), true);
    off += 2;
  }
  return new Uint8Array(buf);
}

export function formatDisplayTime(seconds) {
  const s = Math.max(0, Number(seconds) || 0);
  const totalTenths = Math.round(s * 10);
  const mins = Math.floor(totalTenths / 600);
  const rem = (totalTenths % 600) / 10;
  return `${mins}:${rem.toFixed(1).padStart(4, "0")}`;
}

export function formatSubtitleTimestamp(seconds, separator = ",") {
  const totalMs = Math.max(0, Math.round((Number(seconds) || 0) * 1000));
  const hrs = Math.floor(totalMs / 3_600_000);
  const mins = Math.floor((totalMs % 3_600_000) / 60_000);
  const secs = Math.floor((totalMs % 60_000) / 1000);
  const ms = totalMs % 1000;
  return (
    `${String(hrs).padStart(2, "0")}:` +
    `${String(mins).padStart(2, "0")}:` +
    `${String(secs).padStart(2, "0")}${separator}` +
    `${String(ms).padStart(3, "0")}`
  );
}

export const VALID_SPEAKER_KEY_RE = /^spk-[0-3]$/;

/**
 * Strictly validate speaker keys and sanitize display names (blocks CSS selector injection,
 * control/newline characters, and unbounded strings from UI or WebMCP tool calls).
 */
export function validateSpeakerRename(speakerKey, rawName) {
  if (typeof speakerKey !== "string" || !VALID_SPEAKER_KEY_RE.test(speakerKey)) {
    throw new Error(`Invalid speakerKey "${String(speakerKey)}": expected spk-0 through spk-3.`);
  }
  const cleaned = String(rawName ?? "")
    .replace(/[\u0000-\u001f\u007f]+/g, " ")
    .replace(/\s+/g, " ")
    .trim()
    .slice(0, 24);
  return {
    speakerKey,
    name: cleaned || resolveSpeakerName(speakerKey, {}),
  };
}

export function resolveSpeakerName(speakerKey, speakerNames = {}) {
  const custom = speakerNames?.[speakerKey];
  if (typeof custom === "string" && custom.trim()) return custom.trim();
  const slot = SPEAKER_TOKEN_SLOTS.find((s) => s.id === speakerKey);
  if (slot) return slot.defaultName;
  const numMatch = String(speakerKey || "").match(/(\d+)$/);
  return numMatch ? `Speaker ${Number(numMatch[1]) + 1}` : "Speaker";
}

/**
 * Preserve existing ASR transcript text & timing across VAD-threshold re-segmentation by
 * assigning each previous transcribed turn to the new turn(s) with strongest temporal overlap.
 */
export function preserveTranscriptsByOverlap(prevTurns = [], nextTurns = []) {
  if (!Array.isArray(prevTurns) || !prevTurns.length || !Array.isArray(nextTurns) || !nextTurns.length) {
    return nextTurns;
  }
  const transcribed = prevTurns.filter((t) => typeof t?.text === "string" && t.text.trim().length > 0);
  if (!transcribed.length) return nextTurns;

  return nextTurns.map((nt) => {
    const overlaps = [];
    for (const pt of transcribed) {
      const ov = Math.min(nt.end, pt.end) - Math.max(nt.start, pt.start);
      if (ov > 0.05) overlaps.push({ pt, ov });
    }
    if (!overlaps.length) return nt;
    overlaps.sort((a, b) => a.pt.start - b.pt.start);
    const best = overlaps.reduce((a, b) => (b.ov > a.ov ? b : a), overlaps[0]).pt;
    const mergedText = overlaps.length === 1
      ? overlaps[0].pt.text
      : overlaps.map((o) => o.pt.text.trim()).filter(Boolean).join(" ");
    return {
      ...nt,
      text: mergedText,
      asrMs: best.asrMs ?? nt.asrMs,
      tokens: best.tokens ?? nt.tokens,
    };
  });
}

/**
 * Compute shared horizontal plot-axis geometry so Ruler, Dual A/B Waveform, Red Silence Cuts,
 * Silero VAD, Pyannote Speaker Lanes, Playhead, and pointer scrubbing align to the exact pixel.
 */
export function computeTimelinePlotArea(cssWidth) {
  const w = Math.max(280, Math.round(Number(cssWidth) || 900));
  const compact = w < 520;
  const padL = compact ? 8 : 14;
  const padR = compact ? 8 : 14;
  const gutterW = compact ? 58 : 88;
  const plotX = padL + gutterW + 6;
  const plotW = Math.max(120, w - plotX - padR);
  return { cssW: w, compact, padL, padR, gutterW, plotX, plotW };
}

function sanitizeSubtitleCueText(raw) {
  return String(raw ?? "")
    .replace(/\r\n?/g, "\n")
    .split("\n")
    .map((line) => line.trim())
    .filter(Boolean)
    .join("\n");
}

function mappedTurnTiming(turn, trimPlan) {
  const rawStart = Number(turn.start) || 0;
  const rawEnd = Math.max(rawStart + 0.05, Number(turn.end) || rawStart + 0.05);
  if (!trimPlan || !trimPlan.enabled || typeof trimPlan.mapRawToTrimmedTime !== "function") {
    return { start: rawStart, end: rawEnd };
  }
  const start = trimPlan.mapRawToTrimmedTime(rawStart);
  const end = Math.max(start + 0.05, trimPlan.mapRawToTrimmedTime(rawEnd));
  return { start, end };
}

export function formatSrt(turns = [], speakerNames = {}, { trimPlan = null } = {}) {
  const blocks = [];
  let cue = 0;
  for (const turn of turns) {
    const text = sanitizeSubtitleCueText(turn.text);
    if (!text) continue;
    cue++;
    const { start, end } = mappedTurnTiming(turn, trimPlan);
    const spk = resolveSpeakerName(turn.speakerKey, speakerNames);
    blocks.push(
      `${cue}\n${formatSubtitleTimestamp(start, ",")} --> ${formatSubtitleTimestamp(end, ",")}\n[${spk}] ${text}`,
    );
  }
  return blocks.length ? `${blocks.join("\n\n")}\n` : "";
}

function escapeVttText(str) {
  return String(str ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;");
}

export function formatVtt(turns = [], speakerNames = {}, { trimPlan = null } = {}) {
  const lines = ["WEBVTT", ""];
  for (const turn of turns) {
    const text = sanitizeSubtitleCueText(turn.text);
    if (!text) continue;
    const { start, end } = mappedTurnTiming(turn, trimPlan);
    const spk = escapeVttText(resolveSpeakerName(turn.speakerKey, speakerNames));
    lines.push(
      `${formatSubtitleTimestamp(start, ".")} --> ${formatSubtitleTimestamp(end, ".")}`,
      `<v ${spk}>${escapeVttText(text)}`,
      "",
    );
  }
  return `${lines.join("\n")}`;
}

/**
 * Neutralize spreadsheet formula injection (`=`, `+`, `-`, `@`, leading tab/CR/LF) before RFC-4180 CSV quoting.
 */
export function escapeCsvFormulaCell(value) {
  let s = String(value ?? "");
  if (/^[\t\r\n ]*[=+\-@]|^[\t\r\n]/.test(s)) {
    s = `'${s}`;
  }
  if (/[",\r\n]/.test(s)) {
    return `"${s.replaceAll('"', '""')}"`;
  }
  return s;
}

export function formatTranscriptCsv(turns = [], speakerNames = {}, { trimPlan = null } = {}) {
  const header = [
    "turn_index",
    "speaker",
    "start_sec",
    "end_sec",
    "duration_sec",
    "confidence",
    "transcript",
  ];
  const rows = [header.join(",")];
  for (let i = 0; i < turns.length; i++) {
    const turn = turns[i];
    const { start, end } = mappedTurnTiming(turn, trimPlan);
    const spk = resolveSpeakerName(turn.speakerKey, speakerNames);
    rows.push(
      [
        i + 1,
        spk,
        start.toFixed(3),
        end.toFixed(3),
        Math.max(0, end - start).toFixed(3),
        Number(turn.confidence ?? 1).toFixed(3),
        String(turn.text || "").trim(),
      ]
        .map(escapeCsvFormulaCell)
        .join(","),
    );
  }
  return `${rows.join("\n")}\n`;
}

export function computeSpeakerStats(turns = [], speakerNames = {}) {
  const bySpeaker = new Map();
  let totalSec = 0;
  for (const t of turns) {
    const dur = Math.max(0, (Number(t.end) || 0) - (Number(t.start) || 0));
    totalSec += dur;
    const prev = bySpeaker.get(t.speakerKey) || { speakerKey: t.speakerKey, turns: 0, talkSec: 0 };
    prev.turns += 1;
    prev.talkSec += dur;
    bySpeaker.set(t.speakerKey, prev);
  }
  return [...bySpeaker.values()].map((item) => ({
    ...item,
    name: resolveSpeakerName(item.speakerKey, speakerNames),
    sharePct: totalSec > 0 ? (item.talkSec / totalSec) * 100 : 0,
  }));
}

export function formatMeetingMarkdown(snapshot) {
  const title = String(snapshot?.title || "Podcast & Meeting Studio Notes").trim();
  const turns = snapshot?.turns || [];
  const speakerNames = snapshot?.speakerNames || {};
  const trimPlan = snapshot?.trimPlan || null;
  const denoise = snapshot?.denoiseMetrics || null;
  const stats = computeSpeakerStats(turns, speakerNames);

  const lines = [
    `# ${title}`,
    "",
    `- **Exported:** ${snapshot?.exportedAt || new Date().toISOString()}`,
    `- **Source:** ${snapshot?.sourceLabel || "Local audio"} (${formatDisplayTime(snapshot?.rawDurationSec || 0)})`,
    `- **Audio Pipeline:** GTCRN Denoiser + Silero VAD v5 + Pyannote Segmentation 3.0 + Moonshine Base ASR (100% local, 0 bytes uploaded)`,
  ];
  if (denoise?.hasEnhanced) {
    const drop = denoise.noiseFloorDropDb != null
      ? `${denoise.noiseFloorDropDb >= 0 ? "-" : "+"}${Math.abs(denoise.noiseFloorDropDb).toFixed(1)} dB floor`
      : "";
    const snr = denoise.snrGainDb != null
      ? `${drop ? ", " : ""}${denoise.snrGainDb >= 0 ? "+" : "-"}${Math.abs(denoise.snrGainDb).toFixed(1)} dB SNR`
      : "";
    lines.push(`- **Neural Denoise:** ${drop}${snr}`);
  }
  if (trimPlan?.enabled && trimPlan.savedSec > 0) {
    lines.push(
      `- **Silence Trim:** ${formatDisplayTime(trimPlan.trimmedDurationSec)} final (${trimPlan.savedSec.toFixed(2)} s / ${trimPlan.savedPct.toFixed(1)}% dead air removed)`,
    );
  }

  if (stats.length) {
    lines.push("", "## Speaker Breakdown", "", "| Speaker | Turns | Talk Time | Share |", "|---|---:|---:|---:|");
    for (const s of stats) {
      lines.push(`| ${s.name.replaceAll("|", "\\|")} | ${s.turns} | ${s.talkSec.toFixed(1)} s | ${s.sharePct.toFixed(0)}% |`);
    }
  }

  lines.push("", "## Timestamped Transcript", "");
  for (const turn of turns) {
    const { start, end } = mappedTurnTiming(turn, trimPlan);
    const spk = resolveSpeakerName(turn.speakerKey, speakerNames);
    const body = String(turn.text || "").trim() || "(transcribing / unedited)";
    lines.push(`- **[${formatDisplayTime(start)} – ${formatDisplayTime(end)}] ${spk}:** ${body}`);
  }
  return `${lines.join("\n")}\n`;
}

export function formatStudioJson(snapshot) {
  const trimPlan = snapshot?.trimPlan || null;
  const speakerNames = snapshot?.speakerNames || {};
  const payload = {
    schema: "webai.podcast-studio.v1",
    exportedAt: snapshot?.exportedAt || new Date().toISOString(),
    source: {
      id: snapshot?.sourceId || "audio",
      label: snapshot?.sourceLabel || "Local audio",
      isUpload: Boolean(snapshot?.isUpload),
      sampleRate: SAMPLE_RATE,
      rawDurationSec: Number((snapshot?.rawDurationSec || 0).toFixed(3)),
      trimmedDurationSec: Number((trimPlan?.trimmedDurationSec ?? snapshot?.rawDurationSec ?? 0).toFixed(3)),
    },
    models: {
      stage1Denoiser: { modelId: GTCRN_MODEL_ID, runtime: "onnxruntime-web", dtype: "fp32", sizeMB: GTCRN_SIZE_MB },
      stage2Vad: { modelId: SILERO_VAD_MODEL_ID, runtime: "onnxruntime-web", dtype: "fp32", sizeMB: SILERO_VAD_SIZE_MB },
      stage3Diarization: { modelId: PYANNOTE_MODEL_ID, runtime: "transformers.js", dtype: "fp32", sizeMB: PYANNOTE_SIZE_MB },
      stage4Asr: { modelId: MOONSHINE_MODEL_ID, runtime: "transformers.js", dtype: MOONSHINE_DTYPE, sizeMB: MOONSHINE_SIZE_MB },
    },
    stagesAvailable: snapshot?.stagesAvailable || {},
    timingsMs: snapshot?.timingsMs || {},
    denoiseMetrics: snapshot?.denoiseMetrics || null,
    silenceTrim: trimPlan
      ? {
          enabled: Boolean(trimPlan.enabled),
          savedSec: Number((trimPlan.savedSec || 0).toFixed(3)),
          savedPct: Number((trimPlan.savedPct || 0).toFixed(2)),
          cuts: (trimPlan.cuts || []).map((c) => ({
            rawStart: Number(c.rawStart.toFixed(3)),
            rawEnd: Number(c.rawEnd.toFixed(3)),
            removedSec: Number(c.removedSec.toFixed(3)),
          })),
        }
      : null,
    speakers: computeSpeakerStats(snapshot?.turns || [], speakerNames),
    turns: (snapshot?.turns || []).map((t, i) => {
      const mapped = mappedTurnTiming(t, trimPlan);
      return {
        index: i + 1,
        id: t.id,
        speakerKey: t.speakerKey,
        speakerName: resolveSpeakerName(t.speakerKey, speakerNames),
        rawStart: Number((t.start || 0).toFixed(3)),
        rawEnd: Number((t.end || 0).toFixed(3)),
        exportStart: Number(mapped.start.toFixed(3)),
        exportEnd: Number(mapped.end.toFixed(3)),
        confidence: t.confidence,
        hasOverlap: Boolean(t.hasOverlap),
        text: String(t.text || ""),
      };
    }),
  };
  return `${JSON.stringify(payload, null, 2)}\n`;
}

export function serializeProjectDraft({ sourceId, speakerNames = {}, turnEdits = {}, silenceTrim = {} }) {
  return JSON.stringify(
    {
      schema: "webai.podcast-studio.draft.v1",
      savedAt: new Date().toISOString(),
      sourceId: String(sourceId || "default"),
      speakerNames,
      turnEdits,
      silenceTrim: {
        enabled: Boolean(silenceTrim.enabled),
        minGapSec: clampNumber(silenceTrim.minGapSec, 0.25, 3.0, 0.6),
        keepPauseSec: clampNumber(silenceTrim.keepPauseSec, 0.05, 1.0, 0.18),
        vadThreshold: clampNumber(silenceTrim.vadThreshold, 0.15, 0.9, 0.45),
      },
    },
    null,
    2,
  );
}

export function parseProjectDraft(rawJson) {
  try {
    const parsed = JSON.parse(String(rawJson || ""));
    if (!parsed || parsed.schema !== "webai.podcast-studio.draft.v1") return null;
    return {
      sourceId: String(parsed.sourceId || "default"),
      savedAt: typeof parsed.savedAt === "string" ? parsed.savedAt : null,
      speakerNames: parsed.speakerNames && typeof parsed.speakerNames === "object" ? parsed.speakerNames : {},
      turnEdits: parsed.turnEdits && typeof parsed.turnEdits === "object" ? parsed.turnEdits : {},
      silenceTrim: parsed.silenceTrim && typeof parsed.silenceTrim === "object" ? parsed.silenceTrim : {},
    };
  } catch {
    return null;
  }
}
