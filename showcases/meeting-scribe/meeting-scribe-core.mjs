// Pure, browser-free domain logic for /showcases/meeting-scribe/ ("Meeting Scribe Studio").
// Covers multi-speaker preset stitching from ledgered repo WAVs, energy-based speech turn
// segmentation, agglomerative cosine speaker diarization, cross-turn Rampart PII redaction,
// Markdown / SRT / VTT / JSON exports, and calm pipeline status resolution.
//
// Zero DOM or Web Worker dependencies so Node unit tests verify every algorithm deterministically.

import {
  agglomerativeCluster,
  cosineMatrix,
  cosineSimilarity,
  DEFAULT_CLUSTER_THRESHOLD,
  EMBEDDING_DIM,
  l2Normalize,
} from "../../models/wespeaker-resnet34-lm/wespeaker-core.mjs";
import {
  DEFAULT_CONFIDENCE_THRESHOLD,
  ENTITY_TYPE_MAP,
  mergeBioSpans,
  redactText,
  summarizeComplianceRisk,
} from "../../models/rampart-pii/rampart-core.mjs";

export {
  agglomerativeCluster,
  cosineMatrix,
  cosineSimilarity,
  DEFAULT_CLUSTER_THRESHOLD,
  DEFAULT_CONFIDENCE_THRESHOLD,
  EMBEDDING_DIM,
  ENTITY_TYPE_MAP,
  l2Normalize,
  mergeBioSpans,
  redactText,
  summarizeComplianceRisk,
};

export const SAMPLE_RATE = 16000;
export const MAX_AUDIO_DURATION_SEC = 180;
export const DEFAULT_DIARIZATION_THRESHOLD = DEFAULT_CLUSTER_THRESHOLD; // 0.48
export const DEFAULT_PII_THRESHOLD = DEFAULT_CONFIDENCE_THRESHOLD; // 0.50

export const MOONSHINE_MODEL_ID = "onnx-community/moonshine-base-ONNX";
export const MOONSHINE_DTYPE = "q8";
export const MOONSHINE_SIZE_MB = 65;

export const WESPEAKER_MODEL_ID = "onnx-community/wespeaker-voxceleb-resnet34-LM";
export const WESPEAKER_DTYPE = "q8";
export const WESPEAKER_SIZE_MB = 6.69;

export const RAMPART_MODEL_ID = "nationaldesignstudio/rampart";
export const RAMPART_DTYPE = "q4";
export const RAMPART_SIZE_MB = 14.7;

export const TRANSCRIBE_PACK_MB = MOONSHINE_SIZE_MB; // 65 MB
export const FULL_STUDIO_MB = Number(
  (MOONSHINE_SIZE_MB + WESPEAKER_SIZE_MB + RAMPART_SIZE_MB).toFixed(1),
); // 86.4 MB

export const STAGE_IDS = Object.freeze(["moonshine", "wespeaker", "rampart"]);

export const STAGE_SPECS = Object.freeze([
  Object.freeze({
    id: "moonshine",
    order: 1,
    title: "Speech-to-Text ASR",
    shortLabel: "Moonshine Base",
    modelId: "onnx-community/moonshine-base-ONNX",
    upstream: "UsefulSensors/moonshine-base",
    runtime: "transformers.js",
    dtype: MOONSHINE_DTYPE,
    sizeMB: MOONSHINE_SIZE_MB,
    license: "MIT",
    role: "Transcribes each detected speech turn off-thread with zero 30 s padding overhead.",
  }),
  Object.freeze({
    id: "wespeaker",
    order: 2,
    title: "Speaker Voiceprints",
    shortLabel: "WeSpeaker ResNet34-LM",
    modelId: "onnx-community/wespeaker-voxceleb-resnet34-LM",
    upstream: "Wespeaker/wespeaker-voxceleb-resnet34-LM",
    runtime: "transformers.js",
    dtype: WESPEAKER_DTYPE,
    sizeMB: WESPEAKER_SIZE_MB,
    license: "CC-BY-4.0",
    role: "Extracts L2-normalized 256-d x-vectors per turn for agglomerative speaker clustering.",
  }),
  Object.freeze({
    id: "rampart",
    order: 3,
    title: "35-Label PII Scrub",
    shortLabel: "Rampart PII",
    modelId: "nationaldesignstudio/rampart",
    upstream: "nationaldesignstudio/rampart",
    runtime: "transformers.js",
    dtype: RAMPART_DTYPE,
    sizeMB: RAMPART_SIZE_MB,
    license: "CC-BY-4.0",
    role: "Detects 17 PII types across 7 languages and scrubs turns before minutes export.",
  }),
]);

export const STAGE_BY_ID = Object.freeze(
  Object.fromEntries(STAGE_SPECS.map((s) => [s.id, s])),
);

// Strictly token-backed speaker palette (no raw hex literals anywhere).
export const SPEAKER_SLOTS = Object.freeze([
  Object.freeze({
    index: 0,
    key: "spk-0",
    defaultName: "Speaker A",
    token: "--accent",
    letter: "A",
  }),
  Object.freeze({ index: 1, key: "spk-1", defaultName: "Speaker B", token: "--good", letter: "B" }),
  Object.freeze({ index: 2, key: "spk-2", defaultName: "Speaker C", token: "--warn", letter: "C" }),
  Object.freeze({ index: 3, key: "spk-3", defaultName: "Speaker D", token: "--bad", letter: "D" }),
  Object.freeze({
    index: 4,
    key: "spk-4",
    defaultName: "Speaker E",
    token: "--accent-hover",
    letter: "E",
  }),
  Object.freeze({
    index: 5,
    key: "spk-5",
    defaultName: "Speaker F",
    token: "--color",
    letter: "F",
  }),
]);

// Existing ledgered audio clips ONLY (audio-provenance/ledger.json) — zero new audio files, never ted.wav.
export const LICENSED_AUDIO_SOURCES = Object.freeze({
  jfk: Object.freeze({
    id: "jfk",
    sourcePath: "models/whisper-speech-to-text/jfk.wav",
    relPath: "../../models/whisper-speech-to-text/jfk.wav",
    speaker: "John F. Kennedy (1961 inaugural address)",
    license: "Public domain (U.S. federal government work, 17 U.S.C. § 105)",
    ledgerHash: "627f0e49f927ffcd4120ed60a035ff2f8d448e2e7469452c7ecaffed06fe135b",
  }),
  libri: Object.freeze({
    id: "libri",
    sourcePath: "models/whisper-speech-to-text/libri-61-70968-0000-16k-mono.wav",
    relPath: "../../models/whisper-speech-to-text/libri-61-70968-0000-16k-mono.wav",
    speaker: "Paul-Gabriel Wiener (LibriSpeech test-clean 61-70968-0000)",
    license: "CC BY 4.0 (OpenSLR SLR12 / LibriVox)",
    ledgerHash: "1fb553adb5a6389eef5b7ebdbf9ed2a6082518a646ce9bf872bf33b964eedc14",
  }),
});

export const MEETING_PRESETS = Object.freeze([
  Object.freeze({
    id: "board-briefing",
    title: "Executive Briefing",
    subtitle: "2 speakers · 14 s",
    description:
      "Alternates two distinct ledgered voices across clean dialogue pauses so Moonshine transcribes each turn and WeSpeaker separates Speaker A from Speaker B.",
    defaultSpeakerNames: Object.freeze({ "spk-0": "Speaker A", "spk-1": "Speaker B" }),
    noiseLevel: 0.002,
    seed: 20261129,
    timeline: Object.freeze([
      Object.freeze({ type: "silence", durationSec: 0.45 }),
      Object.freeze({ type: "clip", source: "jfk", startSec: 0.0, endSec: 3.65 }),
      Object.freeze({ type: "silence", durationSec: 0.72 }),
      Object.freeze({ type: "clip", source: "libri", startSec: 0.04, endSec: 4.86 }),
      Object.freeze({ type: "silence", durationSec: 0.72 }),
      Object.freeze({ type: "clip", source: "jfk", startSec: 7.1, endSec: 10.95 }),
      Object.freeze({ type: "silence", durationSec: 0.45 }),
    ]),
  }),
  Object.freeze({
    id: "standup-sync",
    title: "Engineering Sync",
    subtitle: "2 speakers · 11 s",
    description:
      "Two-speaker standup handoff stitched from LibriSpeech CC-BY-4.0 and Public-Domain archival speech with subtle room tone.",
    defaultSpeakerNames: Object.freeze({ "spk-0": "Speaker A", "spk-1": "Speaker B" }),
    noiseLevel: 0.0035,
    seed: 84210,
    timeline: Object.freeze([
      Object.freeze({ type: "silence", durationSec: 0.4 }),
      Object.freeze({ type: "clip", source: "libri", startSec: 0.04, endSec: 4.86 }),
      Object.freeze({ type: "silence", durationSec: 0.8 }),
      Object.freeze({ type: "clip", source: "jfk", startSec: 2.95, endSec: 7.55 }),
      Object.freeze({ type: "silence", durationSec: 0.45 }),
    ]),
  }),
  Object.freeze({
    id: "keynote-solo",
    title: "Keynote Monologue",
    subtitle: "1 speaker · 12 s",
    description:
      "Single speaker split across natural pauses — verifies WeSpeaker merges all turns into one speaker cluster at the default cosine threshold.",
    defaultSpeakerNames: Object.freeze({ "spk-0": "Speaker A" }),
    noiseLevel: 0.0015,
    seed: 55109,
    timeline: Object.freeze([
      Object.freeze({ type: "silence", durationSec: 0.35 }),
      Object.freeze({ type: "clip", source: "jfk", startSec: 0.0, endSec: 3.65 }),
      Object.freeze({ type: "silence", durationSec: 0.55 }),
      Object.freeze({ type: "clip", source: "jfk", startSec: 3.7, endSec: 7.05 }),
      Object.freeze({ type: "silence", durationSec: 0.55 }),
      Object.freeze({ type: "clip", source: "jfk", startSec: 7.1, endSec: 10.95 }),
      Object.freeze({ type: "silence", durationSec: 0.35 }),
    ]),
  }),
]);

export const SAMPLE_PII_TURN_TEXT =
  "Action item: please email the signed vendor agreement to Clara Bennett at clara.bennett@northwind.org or call +1-415-555-0192; billing ref SSN 472-81-0094.";

export const REDACTION_MODES = Object.freeze([
  Object.freeze({ id: "original", label: "Original" }),
  Object.freeze({ id: "tag", label: "Redact [TAG]" }),
  Object.freeze({ id: "block", label: "Block ███" }),
  Object.freeze({ id: "pseudonym", label: "Synthetic Surrogate" }),
]);

export function getPresetById(id) {
  return MEETING_PRESETS.find((p) => p.id === id) || MEETING_PRESETS[0];
}

export function clampNumber(value, min, max, fallback = min) {
  const n = Number(value);
  if (!Number.isFinite(n)) return fallback;
  return Math.max(min, Math.min(max, n));
}

export function sanitizeFileToken(name, fallback = "meeting-scribe") {
  const cleaned = String(name ?? "")
    .normalize("NFKD")
    .replace(/[\u0300-\u036f]/g, "")
    .toLowerCase()
    .replace(/[^a-z0-9_-]+/g, "-")
    .replace(/^-+|-+$/g, "")
    .slice(0, 64);
  return cleaned || fallback;
}

export function speakerSlotFor(clusterId) {
  const idx = Math.max(0, Math.floor(Number(clusterId) || 0));
  return SPEAKER_SLOTS[idx % SPEAKER_SLOTS.length];
}

export function defaultSpeakerLabel(clusterId) {
  const idx = Math.max(0, Math.floor(Number(clusterId) || 0));
  const alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZ";
  if (idx < alphabet.length) return `Speaker ${alphabet[idx]}`;
  return `Speaker ${idx + 1}`;
}

// ── 1. PCM Audio Helpers, WAV Codec & Multi-Speaker Preset Assembly ──────────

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

function normalizeSpeechSlice(pcm, { targetRms = 0.145, maxPeak = 0.88, fadeSamples = 200 } = {}) {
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
 * Parse a standard PCM 16-bit/float32 WAV ArrayBuffer into a 16 kHz mono Float32Array.
 */
export function parseWavToFloat32(arrayBuffer) {
  const view = new DataView(arrayBuffer);
  if (view.byteLength < 44) throw new Error("Invalid WAV: file too short.");
  const readStr = (off, len) => {
    let s = "";
    for (let i = 0; i < len; i++) s += String.fromCharCode(view.getUint8(off + i));
    return s;
  };
  if (readStr(0, 4) !== "RIFF" || readStr(8, 4) !== "WAVE") {
    throw new Error("Invalid WAV header.");
  }
  let offset = 12;
  let audioFormat = 1;
  let numChannels = 1;
  let sampleRate = SAMPLE_RATE;
  let bitsPerSample = 16;
  let dataOffset = -1;
  let dataLength = 0;

  while (offset + 8 <= view.byteLength) {
    const chunkId = readStr(offset, 4);
    const chunkSize = view.getUint32(offset + 4, true);
    const bodyStart = offset + 8;
    if (chunkId === "fmt ") {
      audioFormat = view.getUint16(bodyStart, true);
      numChannels = view.getUint16(bodyStart + 2, true);
      sampleRate = view.getUint32(bodyStart + 4, true);
      bitsPerSample = view.getUint16(bodyStart + 14, true);
    } else if (chunkId === "data") {
      dataOffset = bodyStart;
      dataLength = Math.min(chunkSize, view.byteLength - bodyStart);
      break;
    }
    offset = bodyStart + chunkSize + (chunkSize % 2);
  }
  if (dataOffset < 0 || dataLength <= 0) throw new Error("WAV file missing data chunk.");
  if (numChannels < 1 || sampleRate <= 0 || bitsPerSample <= 0) {
    throw new Error("Invalid WAV format metadata.");
  }

  const isIntPcm = audioFormat === 1 &&
    (bitsPerSample === 8 || bitsPerSample === 16 || bitsPerSample === 24 || bitsPerSample === 32);
  const isFloat32 = audioFormat === 3 && bitsPerSample === 32;
  if (!isIntPcm && !isFloat32) {
    throw new Error(`Unsupported WAV encoding (format=${audioFormat}, bits=${bitsPerSample}).`);
  }

  const bytesPerSample = bitsPerSample / 8;
  const frameCount = Math.floor(dataLength / (bytesPerSample * numChannels));
  const mono = new Float32Array(frameCount);
  for (let i = 0; i < frameCount; i++) {
    let sum = 0;
    for (let c = 0; c < numChannels; c++) {
      const pos = dataOffset + (i * numChannels + c) * bytesPerSample;
      if (isFloat32) {
        sum += view.getFloat32(pos, true);
      } else if (bitsPerSample === 32) {
        sum += view.getInt32(pos, true) / 2147483648;
      } else if (bitsPerSample === 24) {
        const b0 = view.getUint8(pos);
        const b1 = view.getUint8(pos + 1);
        const b2 = view.getUint8(pos + 2);
        let val = b0 | (b1 << 8) | (b2 << 16);
        if (val & 0x800000) val |= ~0xffffff;
        sum += val / 8388608;
      } else if (bitsPerSample === 16) {
        sum += view.getInt16(pos, true) / 32768;
      } else {
        sum += (view.getUint8(pos) - 128) / 128;
      }
    }
    mono[i] = sum / numChannels;
  }
  return { pcm: mono, sampleRate, durationSec: frameCount / sampleRate };
}

/** Encode a mono Float32Array as a 16-bit PCM WAV Blob/Uint8Array. */
export function encodeMonoWav(pcm, sampleRate = SAMPLE_RATE) {
  const n = pcm?.length || 0;
  const buf = new ArrayBuffer(44 + n * 2);
  const view = new DataView(buf);
  const writeStr = (off, s) => {
    for (let i = 0; i < s.length; i++) view.setUint8(off + i, s.charCodeAt(i));
  };
  writeStr(0, "RIFF");
  view.setUint32(4, 36 + n * 2, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, "data");
  view.setUint32(40, n * 2, true);
  for (let i = 0; i < n; i++) {
    const v = Math.max(-1, Math.min(1, pcm[i] || 0));
    view.setInt16(44 + i * 2, v < 0 ? v * 32768 : v * 32767, true);
  }
  return new Uint8Array(buf);
}

/**
 * Stitch a curated multi-speaker meeting preset client-side from existing ledgered repo WAVs.
 */
export function buildMeetingPresetAudio(preset, sourcePcms, { sampleRate = SAMPLE_RATE } = {}) {
  if (!preset || !Array.isArray(preset.timeline)) {
    throw new Error("Invalid meeting preset specification.");
  }
  const chunks = [];
  const expectedSegments = [];
  let totalSamples = 0;

  for (const item of preset.timeline) {
    if (item.type === "silence") {
      const len = Math.max(0, Math.round(item.durationSec * sampleRate));
      chunks.push(new Float32Array(len));
      totalSamples += len;
    } else if (item.type === "clip") {
      const src = sourcePcms?.[item.source];
      if (!src || !src.length) {
        throw new Error(`Missing source PCM for clip "${item.source}".`);
      }
      const startIdx = Math.max(
        0,
        Math.min(src.length, Math.round((item.startSec || 0) * sampleRate)),
      );
      const endIdx = Math.max(
        startIdx,
        Math.min(src.length, Math.round((item.endSec || src.length / sampleRate) * sampleRate)),
      );
      const rawSlice = src.subarray(startIdx, endIdx);
      const normed = normalizeSpeechSlice(rawSlice);
      const segStartSec = totalSamples / sampleRate;
      chunks.push(normed);
      totalSamples += normed.length;
      expectedSegments.push({
        source: item.source,
        startSec: segStartSec,
        endSec: totalSamples / sampleRate,
      });
    }
  }

  const pcm = new Float32Array(totalSamples);
  let cursor = 0;
  for (const ch of chunks) {
    pcm.set(ch, cursor);
    cursor += ch.length;
  }

  const noiseLevel = clampNumber(preset.noiseLevel, 0, 0.05, 0);
  if (noiseLevel > 0) {
    let s = (preset.seed >>> 0) || 1;
    let lp = 0;
    for (let i = 0; i < pcm.length; i++) {
      s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
      const w = (s / 0xffffffff) * 2 - 1;
      lp = 0.86 * lp + 0.14 * w;
      pcm[i] = Math.max(-0.98, Math.min(0.98, pcm[i] + lp * noiseLevel));
    }
  }

  return {
    pcm,
    sampleRate,
    durationSec: totalSamples / sampleRate,
    expectedSegments,
  };
}

/** Downsample mono PCM into `binCount` envelope buckets { min, max, rms } for HiDPI Canvas 2D. */
export function computeWaveformBins(pcm, binCount = 320) {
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
      count += 1;
    }
    min[b] = count ? lo : 0;
    max[b] = count ? hi : 0;
    rms[b] = count ? Math.sqrt(sq / count) : 0;
  }
  return { min, max, rms, bins };
}

// ── 2. Energy-Based Speech Turn Segmentation (VAD) ───────────────────────────

/**
 * Segment a 16 kHz mono Float32Array into active speech turns separated by silence gaps,
 * splitting oversized turns (> maxTurnSec) at local energy valleys so Moonshine and
 * WeSpeaker both operate on clean utterance chunks.
 */
export function segmentSpeechTurns(
  pcm,
  {
    sampleRate = SAMPLE_RATE,
    frameMs = 20,
    minSilenceMs = 480,
    minTurnMs = 450,
    maxTurnSec = 9.5,
    padMs = 100,
    energyRatio = 2.6,
    minThreshold = 0.012,
  } = {},
) {
  if (!pcm || pcm.length === 0) return [];
  const totalSec = pcm.length / sampleRate;
  const frameLen = Math.max(64, Math.round((frameMs / 1000) * sampleRate));
  const frameSec = frameLen / sampleRate;
  const frameCount = Math.floor(pcm.length / frameLen);

  if (frameCount < 4) {
    if (computeRms(pcm) < minThreshold * 0.5) return [];
    return [
      {
        turnIndex: 0,
        startSec: 0,
        endSec: totalSec,
        durationSec: totalSec,
        startSample: 0,
        endSample: pcm.length,
        rms: computeRms(pcm),
      },
    ];
  }

  const energies = new Float32Array(frameCount);
  for (let f = 0; f < frameCount; f++) {
    energies[f] = computeRms(pcm, f * frameLen, (f + 1) * frameLen);
  }
  const sorted = Float32Array.from(energies).sort();
  const noiseFloor = sorted[Math.floor(frameCount * 0.15)] || 0;
  const peakEnergy = sorted[frameCount - 1] || 0;
  if (peakEnergy < minThreshold * 0.45) return [];

  const onThresh = Math.max(minThreshold, Math.min(peakEnergy * 0.35, noiseFloor * energyRatio));
  const offThresh = onThresh * 0.68;
  const minSilFrames = Math.max(2, Math.round(minSilenceMs / frameMs));
  const minTurnFrames = Math.max(2, Math.round(minTurnMs / frameMs));

  const raw = [];
  let active = false;
  let startFrame = 0;
  let silenceRun = 0;
  for (let f = 0; f < frameCount; f++) {
    if (!active) {
      if (energies[f] >= onThresh) {
        active = true;
        startFrame = f;
        silenceRun = 0;
      }
    } else if (energies[f] < offThresh) {
      silenceRun += 1;
      if (silenceRun >= minSilFrames) {
        const endFrame = Math.max(startFrame + 1, f - silenceRun + 1);
        if (endFrame - startFrame >= minTurnFrames) {
          raw.push({ startFrame, endFrame });
        }
        active = false;
        silenceRun = 0;
      }
    } else {
      silenceRun = 0;
    }
  }
  if (active) {
    const endFrame = frameCount;
    if (endFrame - startFrame >= minTurnFrames) {
      raw.push({ startFrame, endFrame });
    }
  }

  // Fallback to whole clip if speech was detected globally but fragmented below minTurnFrames.
  if (raw.length === 0 && peakEnergy >= minThreshold) {
    raw.push({ startFrame: 0, endFrame: frameCount });
  }

  // Split any single turn exceeding maxTurnSec at its lowest-energy frame near the target boundary.
  const maxTurnFrames = Math.max(minTurnFrames * 2, Math.round(maxTurnSec / frameSec));
  const split = [];
  for (const seg of raw) {
    let curStart = seg.startFrame;
    while (seg.endFrame - curStart > maxTurnFrames) {
      const target = curStart + maxTurnFrames;
      const searchLo = Math.max(curStart + minTurnFrames, target - Math.round(1.5 / frameSec));
      const searchHi = Math.min(seg.endFrame - minTurnFrames, target + Math.round(0.4 / frameSec));
      let bestFrame = target;
      let bestVal = Infinity;
      for (let f = searchLo; f <= searchHi; f++) {
        if (energies[f] < bestVal) {
          bestVal = energies[f];
          bestFrame = f;
        }
      }
      split.push({ startFrame: curStart, endFrame: bestFrame });
      curStart = bestFrame;
    }
    if (seg.endFrame - curStart >= minTurnFrames || split.length === 0) {
      split.push({ startFrame: curStart, endFrame: seg.endFrame });
    }
  }

  // Pad boundaries cleanly without overlapping adjacent turns.
  const padSec = padMs / 1000;
  const turns = [];
  for (let i = 0; i < split.length; i++) {
    const rawStart = split[i].startFrame * frameSec;
    const rawEnd = Math.min(totalSec, split[i].endFrame * frameSec);
    const prevEnd = i > 0 ? turns[i - 1].endSec : 0;
    const nextStart = i + 1 < split.length ? split[i + 1].startFrame * frameSec : totalSec;
    const startSec = Math.max(prevEnd, rawStart - padSec);
    const endSec = Math.min(nextStart, rawEnd + padSec);
    const startSample = Math.max(0, Math.floor(startSec * sampleRate));
    const endSample = Math.min(
      pcm.length,
      Math.max(startSample + 1, Math.ceil(endSec * sampleRate)),
    );
    turns.push({
      turnIndex: i,
      startSec: startSample / sampleRate,
      endSec: endSample / sampleRate,
      durationSec: (endSample - startSample) / sampleRate,
      startSample,
      endSample,
      rms: computeRms(pcm, startSample, endSample),
    });
  }
  return turns;
}

// ── 3. Agglomerative Speaker Diarization & Talk-Time Breakdown ───────────────

/**
 * Cluster per-turn 256-d WeSpeaker voiceprints into speakers using cosine threshold,
 * preserving user-renamed speaker labels and computing per-speaker talk-time stats.
 */
export function buildDiarizedTimeline({
  turns = [],
  embeddings = [],
  threshold = DEFAULT_DIARIZATION_THRESHOLD,
  speakerNames = {},
  maxClusters = 6,
} = {}) {
  const turnList = Array.isArray(turns) ? turns : [];
  if (turnList.length === 0) {
    return {
      turns: [],
      speakers: [],
      similarityMatrix: [],
      intraClusterCosine: 0,
      diarized: false,
    };
  }

  // Separate audio-backed speech turns from appended manual/synthetic text-only notes.
  const audioIndices = [];
  const audioEmbeddings = [];
  for (let i = 0; i < turnList.length; i++) {
    const t = turnList[i];
    if (t?.isManual) continue;
    const emb = Array.isArray(embeddings) ? embeddings[i] : t?.embedding;
    if (emb && emb.length > 0) {
      audioIndices.push(i);
      audioEmbeddings.push(emb);
    }
  }
  const totalAudioTurns = turnList.filter((t) => !t?.isManual).length;
  const hasAudioEmbeddings = totalAudioTurns > 0 && audioIndices.length === totalAudioTurns;

  if (!hasAudioEmbeddings) {
    const fallbackTurns = turnList.map((t, idx) => {
      if (t?.isManual) {
        return {
          ...t,
          turnIndex: idx,
          clusterId: -1,
          speakerKey: "note",
          speakerLabel: speakerNames.note?.trim() || "Meeting Note",
          token: "--warn",
          centroidCosine: null,
        };
      }
      const slot = speakerSlotFor(0);
      const customName = speakerNames[slot.key];
      return {
        ...t,
        turnIndex: idx,
        clusterId: 0,
        speakerKey: slot.key,
        speakerLabel: customName?.trim() || slot.defaultName,
        token: slot.token,
        centroidCosine: 1,
      };
    });
    const audioTurns = fallbackTurns.filter((t) => !t.isManual);
    const totalDur = audioTurns.reduce((s, t) => s + (t.durationSec || 0), 0);
    const slot0 = speakerSlotFor(0);
    return {
      turns: fallbackTurns,
      speakers: audioTurns.length
        ? [
          {
            clusterId: 0,
            speakerKey: slot0.key,
            defaultName: slot0.defaultName,
            speakerLabel: speakerNames[slot0.key]?.trim() || slot0.defaultName,
            token: slot0.token,
            turnCount: audioTurns.length,
            totalDurationSec: totalDur,
            sharePct: totalDur > 0 ? 100 : 0,
            meanCentroidCosine: 1,
          },
        ]
        : [],
      similarityMatrix: [],
      intraClusterCosine: 1,
      diarized: false,
    };
  }

  const thr = clampNumber(threshold, 0.1, 0.95, DEFAULT_DIARIZATION_THRESHOLD);
  const clustering = agglomerativeCluster(audioEmbeddings, { threshold: thr, maxClusters });
  const simMatrix = cosineMatrix(audioEmbeddings);
  const clusterByTurn = new Map();
  const embedPosByTurn = new Map();
  for (let k = 0; k < audioIndices.length; k++) {
    clusterByTurn.set(audioIndices[k], clustering.labels[k] ?? 0);
    embedPosByTurn.set(audioIndices[k], k);
  }

  const annotatedTurns = turnList.map((t, idx) => {
    if (t?.isManual) {
      return {
        ...t,
        turnIndex: idx,
        clusterId: -1,
        speakerKey: "note",
        speakerLabel: speakerNames.note?.trim() || "Meeting Note",
        token: "--warn",
        centroidCosine: null,
      };
    }
    const clusterId = clusterByTurn.get(idx) ?? 0;
    const embPos = embedPosByTurn.get(idx) ?? 0;
    const slot = speakerSlotFor(clusterId);
    const speakerKey = `spk-${clusterId}`;
    const customName = speakerNames[speakerKey];
    const centroid = clustering.centroids[clusterId];
    const centroidCosine = centroid ? cosineSimilarity(audioEmbeddings[embPos], centroid) : 1;
    return {
      ...t,
      turnIndex: idx,
      clusterId,
      speakerKey,
      speakerLabel: customName?.trim() || defaultSpeakerLabel(clusterId),
      token: slot.token,
      centroidCosine,
    };
  });

  const audioAnnotated = annotatedTurns.filter((t) => !t.isManual);
  const totalSpeechSec = audioAnnotated.reduce((s, t) => s + (t.durationSec || 0), 0);
  const byCluster = new Map();
  for (const t of audioAnnotated) {
    if (!byCluster.has(t.clusterId)) {
      const slot = speakerSlotFor(t.clusterId);
      byCluster.set(t.clusterId, {
        clusterId: t.clusterId,
        speakerKey: t.speakerKey,
        defaultName: defaultSpeakerLabel(t.clusterId),
        speakerLabel: t.speakerLabel,
        token: slot.token,
        turnCount: 0,
        totalDurationSec: 0,
        _cosSum: 0,
      });
    }
    const entry = byCluster.get(t.clusterId);
    entry.turnCount += 1;
    entry.totalDurationSec += t.durationSec || 0;
    entry._cosSum += t.centroidCosine;
  }

  const speakers = [...byCluster.values()]
    .sort((a, b) => a.clusterId - b.clusterId)
    .map((s) => ({
      clusterId: s.clusterId,
      speakerKey: s.speakerKey,
      defaultName: s.defaultName,
      speakerLabel: s.speakerLabel,
      token: s.token,
      turnCount: s.turnCount,
      totalDurationSec: s.totalDurationSec,
      sharePct: totalSpeechSec > 0 ? (s.totalDurationSec / totalSpeechSec) * 100 : 0,
      meanCentroidCosine: s.turnCount > 0 ? s._cosSum / s.turnCount : 0,
    }));

  return {
    turns: annotatedTurns,
    speakers,
    similarityMatrix: simMatrix,
    intraClusterCosine: clustering.intraClusterCosine,
    diarized: true,
  };
}

// ── 4. Cross-Turn Rampart PII Filtering & Redaction ──────────────────────────

/**
 * Filter cached Rampart raw BIO tokens across turns at any `minScore`, apply deterministic
 * cross-turn redaction (`original` | `tag` | `block` | `pseudonym`), and return audit stats.
 */
export function scrubTranscriptTurns(
  turns,
  {
    mode = "tag",
    minScore = DEFAULT_PII_THRESHOLD,
    allowedTypes = null,
  } = {},
) {
  const list = Array.isArray(turns) ? turns : [];
  const thr = clampNumber(minScore, 0.1, 0.99, DEFAULT_PII_THRESHOLD);
  const valueMap = new Map();
  const typeCounters = new Map();

  const scrubbedTurns = [];
  const allSpans = [];
  const auditLog = [];
  let totalNanCount = 0;

  for (let i = 0; i < list.length; i++) {
    const t = list[i];
    const src = String(t?.text ?? "");
    const rawTokens = Array.isArray(t?.rawPiiTokens) ? t.rawPiiTokens : null;

    let spans = [];
    let nanCount = Number(t?.piiNanCount || 0);
    if (rawTokens) {
      const merged = mergeBioSpans(rawTokens, src, {
        minScore: thr,
        allowedTypes,
        bridgePunctuation: true,
        rescueSubwordTail: true,
      });
      spans = merged.spans;
      nanCount = Math.max(nanCount, merged.nanCount);
    } else if (Array.isArray(t?.piiSpans)) {
      spans = t.piiSpans.filter(
        (s) => s && s.score >= thr && (!allowedTypes || allowedTypes.has(s.type)),
      );
    }
    totalNanCount += nanCount;

    if (mode === "original" || spans.length === 0) {
      scrubbedTurns.push({
        ...t,
        spans,
        redactedText: src,
        replacements: [],
        displayText: src,
      });
      for (const s of spans) allSpans.push(s);
      continue;
    }

    // Apply consistent cross-turn entity indexing by sharing valueMap & typeCounters cleanly.
    const sortedSpans = spans
      .filter((s) => typeof s.start === "number" && typeof s.end === "number" && s.end > s.start)
      .slice()
      .sort((a, b) => a.start - b.start);

    let out = "";
    let cursor = 0;
    const replacements = [];

    for (const span of sortedSpans) {
      if (span.start < cursor) continue;
      out += src.slice(cursor, span.start);
      const original = src.slice(span.start, span.end);
      const normKey = `${span.type}\0${original.trim().toLowerCase()}`;
      let replacement = "";

      if (mode === "block") {
        const len = Math.max(4, Math.min(original.length, 32));
        replacement = "█".repeat(len);
      } else if (mode === "pseudonym") {
        if (valueMap.has(normKey)) {
          replacement = valueMap.get(normKey);
        } else {
          const nextIdx = (typeCounters.get(span.type) || 0) + 1;
          typeCounters.set(span.type, nextIdx);
          const meta = ENTITY_TYPE_MAP[span.type];
          const pool = meta?.pseudonyms || [`SAMPLE_${span.type}`];
          const base = pool[(nextIdx - 1) % pool.length];
          replacement = nextIdx > pool.length ? `${base}-${nextIdx}` : base;
          valueMap.set(normKey, replacement);
        }
      } else {
        if (valueMap.has(normKey)) {
          replacement = valueMap.get(normKey);
        } else {
          const nextIdx = (typeCounters.get(span.type) || 0) + 1;
          typeCounters.set(span.type, nextIdx);
          replacement = `[${span.type}_${nextIdx}]`;
          valueMap.set(normKey, replacement);
        }
      }

      const redactedStart = out.length;
      out += replacement;
      const redactedEnd = out.length;

      const rep = {
        turnIndex: i,
        speakerLabel: t.speakerLabel || "Speaker A",
        type: span.type,
        label: span.label || ENTITY_TYPE_MAP[span.type]?.label || span.type,
        group: span.group || ENTITY_TYPE_MAP[span.type]?.group || "identity",
        score: span.score,
        start: span.start,
        end: span.end,
        redactedStart,
        redactedEnd,
        original,
        replacement,
      };
      replacements.push(rep);
      auditLog.push(rep);
      cursor = span.end;
    }
    out += src.slice(cursor);

    for (const s of sortedSpans) allSpans.push(s);
    scrubbedTurns.push({
      ...t,
      spans: sortedSpans,
      redactedText: out,
      replacements,
      displayText: out,
    });
  }

  const risk = summarizeComplianceRisk(allSpans);
  return {
    mode,
    minScore: thr,
    turns: scrubbedTurns,
    totalSpans: allSpans.length,
    redactedCount: auditLog.length,
    auditLog,
    risk,
    nanCount: totalNanCount,
  };
}

// ── 5. Timestamps & Real File Exporters (.MD, .SRT, .VTT, .JSON) ─────────────

export function formatDisplayTime(seconds) {
  const s = Math.max(0, Number(seconds) || 0);
  const mins = Math.floor(s / 60);
  const secs = (s - mins * 60).toFixed(1).padStart(4, "0");
  return `${String(mins).padStart(2, "0")}:${secs}`;
}

export function formatSrtTime(seconds) {
  const msTotal = Math.max(0, Math.round((Number(seconds) || 0) * 1000));
  const hrs = Math.floor(msTotal / 3_600_000);
  const mins = Math.floor((msTotal % 3_600_000) / 60_000);
  const secs = Math.floor((msTotal % 60_000) / 1000);
  const ms = msTotal % 1000;
  return `${String(hrs).padStart(2, "0")}:${String(mins).padStart(2, "0")}:${
    String(secs).padStart(2, "0")
  },${String(ms).padStart(3, "0")}`;
}

export function formatVttTime(seconds) {
  const msTotal = Math.max(0, Math.round((Number(seconds) || 0) * 1000));
  const hrs = Math.floor(msTotal / 3_600_000);
  const mins = Math.floor((msTotal % 3_600_000) / 60_000);
  const secs = Math.floor((msTotal % 60_000) / 1000);
  const ms = msTotal % 1000;
  return `${String(hrs).padStart(2, "0")}:${String(mins).padStart(2, "0")}:${
    String(secs).padStart(2, "0")
  }.${String(ms).padStart(3, "0")}`;
}

function sanitizeSubtitleText(text) {
  return String(text ?? "")
    .replace(/\r?\n{2,}/g, "\n")
    .replace(/-->/g, "->")
    .trim();
}

function escapeVttText(text) {
  return sanitizeSubtitleText(text)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");
}

function sanitizeMarkdownSpeaker(name) {
  return String(name ?? "Speaker A")
    .replace(/[\r\n]+/g, " ")
    .replace(/\|/g, "\\|")
    .trim() || "Speaker A";
}

export function formatMeetingSrt(turns, { redacted = true } = {}) {
  const blocks = [];
  let cueNum = 1;
  for (const t of turns || []) {
    const rawBody = redacted ? (t.redactedText ?? t.text) : t.text;
    const body = sanitizeSubtitleText(rawBody);
    if (!body) continue;
    const speaker = String(t.speakerLabel || "Speaker A").replace(/[\r\n]+/g, " ").trim();
    const start = formatSrtTime(t.startSec);
    const end = formatSrtTime(Math.max((t.startSec || 0) + 0.2, t.endSec || 0));
    blocks.push(`${cueNum}\n${start} --> ${end}\n[${speaker}] ${body}`);
    cueNum += 1;
  }
  return blocks.join("\n\n") + (blocks.length ? "\n" : "");
}

export function formatMeetingVtt(turns, { redacted = true } = {}) {
  const blocks = ["WEBVTT"];
  let cueNum = 1;
  for (const t of turns || []) {
    const rawBody = redacted ? (t.redactedText ?? t.text) : t.text;
    const body = escapeVttText(rawBody);
    if (!body) continue;
    const speaker = String(t.speakerLabel || "Speaker A")
      .replace(/[\r\n]+/g, " ")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .trim();
    const start = formatVttTime(t.startSec);
    const end = formatVttTime(Math.max((t.startSec || 0) + 0.2, t.endSec || 0));
    blocks.push(`${cueNum}\n${start} --> ${end}\n<v ${speaker}>${body}</v>`);
    cueNum += 1;
  }
  return blocks.join("\n\n") + "\n";
}

export function formatMeetingMarkdown(snapshot, { redacted = true } = {}) {
  const s = snapshot || {};
  const turns = Array.isArray(s.turns) ? s.turns : [];
  const speakers = Array.isArray(s.speakers) ? s.speakers : [];
  const modeLabel = redacted ? (s.redactionMode || "tag") : "original";
  const lines = [
    `# Meeting Minutes — ${s.title || "Local Meeting Recording"}`,
    "",
    `- **Generated:** ${s.exportedAt || new Date().toISOString()} (100% on-device)`,
    `- **Duration:** ${
      (Number(s.durationSec) || 0).toFixed(2)
    } s · **Turns:** ${turns.length} · **Speakers:** ${speakers.length}`,
    `- **PII Redaction Mode:** \`${modeLabel}\` (${
      s.piiTotalSpans ?? 0
    } PII spans detected · Risk: ${s.piiRiskLevel || "Low"})`,
    `- **Models:** Moonshine Base (\`q8\`) · WeSpeaker ResNet34-LM (\`q8\`) · Rampart PII (\`q4\`)`,
    "",
    "## Speaker Breakdown",
    "",
  ];

  if (speakers.length === 0) {
    lines.push("_No speakers detected yet._");
  } else {
    lines.push("| Speaker | Turns | Talk Time | Share |");
    lines.push("| --- | ---: | ---: | ---: |");
    for (const sp of speakers) {
      lines.push(
        `| ${sanitizeMarkdownSpeaker(sp.speakerLabel)} | ${sp.turnCount} | ${
          sp.totalDurationSec.toFixed(2)
        } s | ${sp.sharePct.toFixed(1)}% |`,
      );
    }
  }

  lines.push("", "## Transcript", "");
  if (turns.length === 0) {
    lines.push("_No transcript turns available yet._");
  } else {
    for (const t of turns) {
      const body = String(redacted ? (t.redactedText ?? t.text) : t.text).trim() || "_(empty)_";
      const ts = `${formatDisplayTime(t.startSec)} – ${formatDisplayTime(t.endSec)}`;
      const piiCount = Number(t.piiCount ?? t.piiSpans?.length ?? t.spans?.length ?? 0);
      const piiTag = piiCount > 0 ? ` · _${piiCount} PII span(s)_` : "";
      lines.push(`### ${sanitizeMarkdownSpeaker(t.speakerLabel)} (\`${ts}\`${piiTag})`);
      lines.push("");
      lines.push(body);
      lines.push("");
    }
  }
  return lines.join("\n");
}

export function formatMeetingJson(snapshot) {
  return JSON.stringify(snapshot, null, 2) + "\n";
}

// ── 6. Calm Pipeline Status Resolver ─────────────────────────────────────────

/**
 * Compute calm top-level status banner text & tone without letting stage-ready refreshes
 * clobber genuine load/inference errors or emit .err during intentional Release.
 */
export function resolvePipelineStatus({
  stageStates = {},
  stageErrors = {},
  sourceError = null,
  busy = false,
  packing = false,
  readingSource = false,
  isDisposing = false,
  activeClipLabel = "",
  turnCount = 0,
  speakerCount = 0,
  piiSpanCount = 0,
} = {}) {
  if (isDisposing) {
    return {
      tone: "muted",
      text: "Releasing model workers from memory… cached files remain on your device.",
    };
  }
  const errMsgs = [];
  if (sourceError) errMsgs.push(String(sourceError));
  for (const [id, msg] of Object.entries(stageErrors || {})) {
    if (msg) errMsgs.push(`${STAGE_BY_ID[id]?.shortLabel || id}: ${msg}`);
  }
  if (errMsgs.length > 0) {
    return { tone: "err", text: errMsgs.join(" · ") };
  }
  if (readingSource) {
    return { tone: "muted", text: "Decoding and resampling audio to 16 kHz mono…" };
  }
  if (packing) {
    return { tone: "muted", text: "Initialising local Meeting Scribe model pack…" };
  }
  if (busy) {
    return {
      tone: "muted",
      text: `Running on-device transcription, speaker voiceprints & PII scrub on ${
        activeClipLabel || "audio"
      }…`,
    };
  }
  const readyCount = STAGE_IDS.filter((id) => stageStates[id] === "ready").length;
  if (readyCount === 0) {
    return {
      tone: "muted",
      text:
        "Runs 100% locally in CPU WebAssembly with zero uploads. Click Download & Transcribe (~86.4 MB) to build speaker-attributed minutes.",
    };
  }
  if (turnCount > 0) {
    const piiSummary = piiSpanCount > 0
      ? `${piiSpanCount} PII span(s) flagged`
      : stageStates.rampart === "ready"
      ? "0 PII spans found"
      : "load Rampart PII to scrub";
    const spkSummary = stageStates.wespeaker === "ready"
      ? `${speakerCount} speaker(s) clustered`
      : "load WeSpeaker to diarize";
    return {
      tone: "ok",
      text:
        `Ready (${readyCount}/3 models) · ${turnCount} turn(s) transcribed · ${spkSummary} · ${piiSummary}.`,
    };
  }
  return {
    tone: "ok",
    text:
      `${readyCount}/3 models ready locally — click Transcribe & Redact to generate speaker-attributed minutes.`,
  };
}

const ACTION_CUE_RE =
  /\b(?:please|email|call|send|confirm|schedule|review|follow\s+up|update|prepare|share|assign|deliver|check|finalize|draft|ask\s+not|ask\s+what|must|need\s+to|will\s+\w+|action\s+item)\b/i;

/**
 * Extract honest candidate action items & follow-ups from real transcribed turns.
 * Never fabricates items when no turns exist.
 */
export function extractMeetingActionItems(turns) {
  const list = Array.isArray(turns) ? turns : [];
  const items = [];
  for (let i = 0; i < list.length; i++) {
    const t = list[i];
    const body = String(t?.redactedText ?? t?.text ?? "").trim();
    if (!body) continue;
    const sentences = body
      .split(/(?<=[.!?])\s+/)
      .map((s) => s.trim())
      .filter((s) => s.length >= 12);
    for (const sentence of sentences) {
      if (ACTION_CUE_RE.test(sentence)) {
        items.push({
          id: `act-${i}-${items.length}`,
          turnIndex: i,
          speakerLabel: String(t?.speakerLabel || `Speaker ${i + 1}`),
          token: t?.token || "--accent",
          startSec: Number(t?.startSec || 0),
          isManual: Boolean(t?.isManual),
          text: sentence.length > 160 ? `${sentence.slice(0, 157).trimEnd()}…` : sentence,
        });
        break;
      }
    }
  }
  return items;
}
