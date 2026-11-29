// Pure testable audio, tape-physics, VAD-slicing, and transcript helpers for
// /showcases/voice-deck/ (Tactile Voice Memo Cassette Deck). Zero DOM/worker dependencies.

export const TARGET_ASR_RATE = 16000;

/**
 * Multi-utterance demo tape scripts synthesized on-device via Kokoro 82M TTS.
 * Each script uses two short utterances separated by a natural pause so Silero VAD
 * genuinely detects multiple speech bursts and trims dead air before Moonshine ASR.
 */
export const TAPE_PRESETS = {
  design: {
    id: "design",
    title: "Studio Note #04 · UI Review",
    label: "Side A · Design Memo",
    voice: "af_heart",
    pauseSec: 0.85,
    utterances: [
      "Note to self: move the cassette reels closer to the level meter.",
      "Also ship the offline transcript export before Friday afternoon.",
    ],
  },
  field: {
    id: "field",
    title: "Field Log #12 · Bug Triage",
    label: "Side A · Field Report",
    voice: "am_michael",
    pauseSec: 0.9,
    utterances: [
      "The cache check passed in nine milliseconds on mobile Safari.",
      "Zero audio bytes left the device during local transcription.",
    ],
  },
  errands: {
    id: "errands",
    title: "Quick Memo #09 · Errands",
    label: "Side A · Voice Reminder",
    voice: "bf_emma",
    pauseSec: 0.8,
    utterances: [
      "Pick up fresh sourdough bread and roasted coffee beans on the way home.",
      "Remember to charge the spare camera battery tonight.",
    ],
  },
};

/**
 * Conservation-of-area cassette reel radius physics.
 * As tape unwinds from the left supply reel onto the right take-up reel (progress 0..1),
 * total cross-sectional tape area (rL^2 + rR^2) stays physically constant.
 */
export function computeSpoolRadii(progress, minR = 16, maxR = 46) {
  const p = Math.max(0, Math.min(1, Number(progress) || 0));
  const min2 = minR * minR;
  const max2 = maxR * maxR;
  const span = max2 - min2;
  return {
    left: Math.sqrt(Math.max(min2, max2 - p * span)),
    right: Math.sqrt(Math.max(min2, min2 + p * span)),
  };
}

/**
 * Pure linear resampler from arbitrary sample rate (e.g. Kokoro 24 kHz or mic 48 kHz)
 * to 16 kHz mono Float32Array required by Silero VAD v5 and Moonshine Base ASR.
 */
export function resampleLinear(samples, srcRate, dstRate = TARGET_ASR_RATE) {
  if (!samples || !samples.length) return new Float32Array(0);
  if (srcRate === dstRate) return Float32Array.from(samples);
  const ratio = srcRate / dstRate;
  const outLen = Math.max(1, Math.round(samples.length / ratio));
  const out = new Float32Array(outLen);
  const last = samples.length - 1;
  for (let i = 0; i < outLen; i++) {
    const pos = i * ratio;
    const i0 = Math.floor(pos);
    const i1 = Math.min(last, i0 + 1);
    const frac = pos - i0;
    out[i] = samples[i0] * (1 - frac) + samples[i1] * frac;
  }
  return out;
}

/**
 * Concatenate Float32Array speech chunks with leading, inter-chunk, and trailing silence
 * so VAD can cleanly segment speech bursts vs silence.
 */
export function concatPcmWithPause(chunks, sampleRate, pauseSec = 0.85, edgePadSec = 0.35) {
  const valid = (chunks || []).filter((c) => c && c.length > 0);
  if (!valid.length) return new Float32Array(0);
  const pad = Math.max(0, Math.round(edgePadSec * sampleRate));
  const gap = Math.max(0, Math.round(pauseSec * sampleRate));
  let total = pad * 2;
  for (let i = 0; i < valid.length; i++) {
    total += valid[i].length;
    if (i < valid.length - 1) total += gap;
  }
  const out = new Float32Array(total);
  let off = pad;
  for (let i = 0; i < valid.length; i++) {
    out.set(valid[i], off);
    off += valid[i].length;
    if (i < valid.length - 1) off += gap;
  }
  return out;
}

/** Encode mono Float32Array PCM [-1..1] into a standard 16-bit RIFF WAVE ArrayBuffer. */
export function encodeMonoWav(samples, sampleRate) {
  const n = samples.length;
  const buf = new ArrayBuffer(44 + n * 2);
  const dv = new DataView(buf);
  const writeStr = (offset, str) => {
    for (let i = 0; i < str.length; i++) dv.setUint8(offset + i, str.charCodeAt(i));
  };
  writeStr(0, "RIFF");
  dv.setUint32(4, 36 + n * 2, true);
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
  dv.setUint32(40, n * 2, true);
  let off = 44;
  for (let i = 0; i < n; i++) {
    const clamped = Math.max(-1, Math.min(1, samples[i]));
    dv.setInt16(
      off,
      clamped < 0 ? Math.round(clamped * 0x8000) : Math.round(clamped * 0x7fff),
      true,
    );
    off += 2;
  }
  return buf;
}

/** Downsample PCM samples into `buckets` peak amplitudes [0..1] for waveform visualization. */
export function computeWaveformPeaks(samples, buckets = 140) {
  const n = Math.max(1, Math.floor(buckets));
  const peaks = new Float32Array(n);
  if (!samples || !samples.length) return peaks;
  const step = samples.length / n;
  let maxPeak = 0;
  for (let b = 0; b < n; b++) {
    const start = Math.floor(b * step);
    const end = Math.min(samples.length, Math.max(start + 1, Math.floor((b + 1) * step)));
    let p = 0;
    for (let i = start; i < end; i++) {
      const a = Math.abs(samples[i]);
      if (a > p) p = a;
    }
    peaks[b] = p;
    if (p > maxPeak) maxPeak = p;
  }
  if (maxPeak > 1e-4) {
    for (let b = 0; b < n; b++) peaks[b] /= maxPeak;
  }
  return peaks;
}

/**
 * Slice 16 kHz mono PCM according to Silero VAD speech segments (`{ start, end }` in seconds),
 * merging micro-gaps smaller than `mergeGapSec` and adding gentle padding for clean ASR onset.
 */
export function sliceVadSegments(
  pcm16k,
  segments,
  { padSec = 0.12, mergeGapSec = 0.25, rate = TARGET_ASR_RATE } = {},
) {
  if (!pcm16k || !pcm16k.length) return [];
  const durationSec = pcm16k.length / rate;
  const clean = (segments || [])
    .map((s) => ({
      start: Math.max(0, Number(s.start) || 0),
      end: Math.min(durationSec, Number(s.end) || 0),
    }))
    .filter((s) => s.end > s.start + 0.08)
    .sort((a, b) => a.start - b.start);

  const merged = [];
  for (const seg of clean) {
    const prev = merged[merged.length - 1];
    if (prev && seg.start - prev.end <= mergeGapSec) {
      prev.end = Math.max(prev.end, seg.end);
    } else {
      merged.push({ ...seg });
    }
  }

  return merged.map((seg, index) => {
    const paddedStart = Math.max(0, seg.start - padSec);
    const paddedEnd = Math.min(durationSec, seg.end + padSec);
    const i0 = Math.floor(paddedStart * rate);
    const i1 = Math.min(pcm16k.length, Math.ceil(paddedEnd * rate));
    return {
      index: index + 1,
      start: seg.start,
      end: seg.end,
      durationSec: Math.max(0.01, seg.end - seg.start),
      pcm: pcm16k.slice(i0, i1),
    };
  });
}

/** Format seconds into classic cassette counter timecode `MM:SS.d`. */
export function formatTimecode(sec) {
  const s = Math.max(0, Number(sec) || 0);
  const mins = Math.floor(s / 60);
  const rem = s - mins * 60;
  const whole = Math.floor(rem);
  const tenths = Math.floor((rem - whole) * 10);
  return `${String(mins).padStart(2, "0")}:${String(whole).padStart(2, "0")}.${tenths}`;
}

/** Convert VAD + Moonshine segment transcripts into clean Markdown notes for export/copy. */
export function formatTranscriptMarkdown(title, entries, stats = {}) {
  const lines = [`# ${title || "Voice Memo Transcript"}`, ""];
  if (stats.durationSec != null) {
    const pct = stats.speechRatio != null
      ? ` · ${Math.round(stats.speechRatio * 100)}% speech`
      : "";
    lines.push(
      `> Duration: ${
        formatTimecode(stats.durationSec)
      }${pct} · 100% local (Silero VAD + Moonshine Base)`,
      "",
    );
  }
  for (const e of entries || []) {
    lines.push(
      `- **[${formatTimecode(e.start)} – ${formatTimecode(e.end)}]** ${
        String(e.text || "").trim()
      }`,
    );
  }
  return lines.join("\n").trim() + "\n";
}

export const VAD_MODEL_ID = "onnx-community/silero-vad";
export const VAD_SIZE_MB = 2.2;
export const ASR_MODEL_ID = "onnx-community/moonshine-base-ONNX";
export const ASR_SIZE_MB = 68;
export const TTS_MODEL_ID = "onnx-community/Kokoro-82M-v1.0-ONNX";
export const TTS_SIZE_MB = 92;
export const TOTAL_DECK_SIZE_MB = 162;

export const CASTING_VOICES = Object.freeze([
  { id: "af_heart", label: "Heart · Warm Studio (US)" },
  { id: "am_michael", label: "Michael · Deep Narrator (US)" },
  { id: "bf_emma", label: "Emma · Crisp Editorial (UK)" },
  { id: "af_bella", label: "Bella · Documentary (US)" },
  { id: "bm_george", label: "George · Broadcast (UK)" },
  { id: "af_sky", label: "Sky · Bright Promo (US)" },
]);

export const TONE_PRESETS = Object.freeze([
  { id: "studio", label: "Warm Studio", speed: 1.0, pauseSec: 0.75 },
  { id: "broadcast", label: "Crisp Broadcast", speed: 1.1, pauseSec: 0.55 },
  { id: "documentary", label: "Calm Documentary", speed: 0.9, pauseSec: 0.95 },
  { id: "promo", label: "Energetic Promo", speed: 1.2, pauseSec: 0.45 },
]);

export function parseScreenplayLines(rawText) {
  return String(rawText || "")
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter(Boolean);
}
