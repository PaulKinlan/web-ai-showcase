// Pure testable helpers for Moonshine Streaming Small
// (UsefulSensors/moonshine-streaming-small via Workmind/moonshine-streaming-small-ONNX).
// Zero DOM or Web Worker dependencies.

export const CANONICAL_MODEL_ID = "UsefulSensors/moonshine-streaming-small";
export const MODEL_REPO = "Workmind/moonshine-streaming-small-ONNX";
export const MODEL_SHA = "bfd8beba2893ce694f67ce7c7424843ba3ae91eb";
export const MODEL_SIZE_MB = 169.5;
export const SAMPLE_RATE = 16000;
export const FRAME_ALIGNMENT = 80; // 5 ms at 16 kHz; encoder reshape requires audio.length % 80 === 0

export const SAMPLE_CLIPS = [
  {
    id: "jfk",
    label: "JFK inaugural (11s)",
    url: "/web-ai-showcase/models/moonshine-asr/jfk.wav",
    durationHint: 11.0,
    isJfk: true,
  },
  {
    id: "ted",
    label: "Talk excerpt (12s)",
    url: "/web-ai-showcase/models/moonshine-asr/ted.wav",
    durationHint: 12.0,
    isJfk: false,
  },
  {
    id: "speech",
    label: "Speech with pauses (11s)",
    url: "/web-ai-showcase/models/silero-vad/speech.wav",
    durationHint: 11.0,
    isJfk: true,
  },
];

/**
 * Pad a 16 kHz mono Float32Array with trailing zeros so its length is an exact multiple of
 * `multiple` (80 samples = 5 ms for Moonshine Streaming Small's encoder reshape).
 */
export function padToFrameMultiple(pcm, multiple = FRAME_ALIGNMENT) {
  const m = Math.max(1, Math.floor(Number(multiple) || FRAME_ALIGNMENT));
  if (!pcm || !pcm.length) return new Float32Array(0);
  const src = pcm instanceof Float32Array ? pcm : Float32Array.from(pcm);
  const rem = src.length % m;
  if (rem === 0) return src;
  const pad = m - rem;
  const out = new Float32Array(src.length + pad);
  out.set(src, 0);
  return out;
}

/**
 * Inspect whether a sample count satisfies the 80-sample alignment requirement and how many
 * trailing zero samples must be appended.
 */
export function inspectFrameAlignment(sampleCount, multiple = FRAME_ALIGNMENT, rate = SAMPLE_RATE) {
  const n = Math.max(0, Math.floor(Number(sampleCount) || 0));
  const m = Math.max(1, Math.floor(Number(multiple) || FRAME_ALIGNMENT));
  const rem = n % m;
  const padSamples = n === 0 || rem === 0 ? 0 : m - rem;
  const alignedSamples = n + padSamples;
  return {
    originalSamples: n,
    remainder: rem,
    padSamples,
    alignedSamples,
    wasAligned: padSamples === 0,
    padMs: Math.round((padSamples / rate) * 1000 * 100) / 100,
    frameMs: Math.round((m / rate) * 1000 * 100) / 100,
  };
}

/**
 * Slice a 16 kHz mono Float32Array into fixed or overlapping streaming windows, ensuring every
 * window is 80-sample aligned for Moonshine Streaming Small.
 */
export function sliceStreamingChunks(
  pcm,
  chunkSec = 3,
  hopSec = chunkSec,
  rate = SAMPLE_RATE,
) {
  if (!pcm || !pcm.length) return [];
  const src = pcm instanceof Float32Array ? pcm : Float32Array.from(pcm);
  const sr = Math.max(1000, Math.round(Number(rate) || SAMPLE_RATE));
  const cSec = Math.max(0.25, Number(chunkSec) || 3);
  const hSec = Math.max(0.25, Number(hopSec) || cSec);
  const chunkSamples = Math.max(FRAME_ALIGNMENT, Math.round(cSec * sr));
  const hopSamples = Math.max(FRAME_ALIGNMENT, Math.round(hSec * sr));

  const chunks = [];
  let start = 0;
  let index = 0;
  while (start < src.length) {
    const end = Math.min(src.length, start + chunkSamples);
    const raw = src.slice(start, end);
    const padded = padToFrameMultiple(raw, FRAME_ALIGNMENT);
    chunks.push({
      index,
      startSample: start,
      endSample: end,
      startSec: start / sr,
      endSec: end / sr,
      durSec: (end - start) / sr,
      originalSamples: raw.length,
      paddedSamples: padded.length,
      padSamples: padded.length - raw.length,
      pcm: padded,
    });
    if (end >= src.length) break;
    start += hopSamples;
    index++;
  }
  return chunks;
}

/**
 * Build progressive sliding windows simulating real-time audio arrival at `stepSec` ticks,
 * capped at `maxWindowSec` lookback.
 */
export function sliceProgressiveWindows(
  pcm,
  stepSec = 1.5,
  maxWindowSec = 6.0,
  rate = SAMPLE_RATE,
) {
  if (!pcm || !pcm.length) return [];
  const src = pcm instanceof Float32Array ? pcm : Float32Array.from(pcm);
  const sr = Math.max(1000, Math.round(Number(rate) || SAMPLE_RATE));
  const stepSamples = Math.max(FRAME_ALIGNMENT, Math.round(Math.max(0.5, Number(stepSec) || 1.5) * sr));
  const winSamples = Math.max(stepSamples, Math.round(Math.max(1.0, Number(maxWindowSec) || 6.0) * sr));

  const ticks = [];
  let end = Math.min(src.length, stepSamples);
  let tick = 0;
  while (end <= src.length) {
    const start = Math.max(0, end - winSamples);
    const raw = src.slice(start, end);
    const padded = padToFrameMultiple(raw, FRAME_ALIGNMENT);
    ticks.push({
      tick,
      startSample: start,
      endSample: end,
      startSec: start / sr,
      endSec: end / sr,
      durSec: (end - start) / sr,
      progress: end / src.length,
      originalSamples: raw.length,
      paddedSamples: padded.length,
      padSamples: padded.length - raw.length,
      pcm: padded,
    });
    if (end >= src.length) break;
    end = Math.min(src.length, end + stepSamples);
    tick++;
  }
  return ticks;
}

function normWord(w) {
  return String(w || "")
    .toLowerCase()
    .replace(/^[^a-z0-9']+|[^a-z0-9']+$/g, "");
}

/**
 * Merge transcripts from consecutive or overlapping streaming chunks, deduplicating repeated
 * boundary phrases where a chunk's prefix matches the preceding output's suffix.
 */
export function mergeStreamingTranscript(chunks) {
  if (!Array.isArray(chunks) || !chunks.length) return "";
  const mergedWords = [];

  for (const item of chunks) {
    const raw = typeof item === "string" ? item : item?.text;
    const cleaned = String(raw || "").replace(/\s+/g, " ").trim();
    if (!cleaned) continue;
    const nextWords = cleaned.split(" ");

    if (!mergedWords.length) {
      mergedWords.push(...nextWords);
      continue;
    }

    const maxOverlap = Math.min(12, mergedWords.length, nextWords.length);
    let overlap = 0;
    for (let k = maxOverlap; k >= 1; k--) {
      let match = true;
      for (let i = 0; i < k; i++) {
        const a = normWord(mergedWords[mergedWords.length - k + i]);
        const b = normWord(nextWords[i]);
        if (!a || a !== b) {
          match = false;
          break;
        }
      }
      if (match) {
        overlap = k;
        break;
      }
    }

    // Prefer the newer chunk's punctuation on the overlapping boundary words when replacing,
    // and append the non-overlapping tail.
    if (overlap > 0) {
      for (let i = 0; i < overlap; i++) {
        mergedWords[mergedWords.length - overlap + i] = nextWords[i];
      }
      mergedWords.push(...nextWords.slice(overlap));
    } else {
      mergedWords.push(...nextWords);
    }
  }

  return mergedWords.join(" ").replace(/\s+/g, " ").trim();
}

function formatTimestamp(sec, decimalSep) {
  const clamped = Math.max(0, Number.isFinite(Number(sec)) ? Number(sec) : 0);
  const totalMs = Math.round(clamped * 1000);
  const hours = Math.floor(totalMs / 3600000);
  const mins = Math.floor((totalMs % 3600000) / 60000);
  const secs = Math.floor((totalMs % 60000) / 1000);
  const ms = totalMs % 1000;
  return (
    String(hours).padStart(2, "0") +
    ":" +
    String(mins).padStart(2, "0") +
    ":" +
    String(secs).padStart(2, "0") +
    decimalSep +
    String(ms).padStart(3, "0")
  );
}

function normalizeEntries(entries) {
  if (!Array.isArray(entries)) return [];
  const out = [];
  for (const e of entries) {
    if (!e) continue;
    const text = String(e.text ?? "").replace(/\r?\n+/g, " ").replace(/\s+/g, " ").trim();
    if (!text) continue;
    const startSec = Math.max(0, Number(e.startSec ?? e.start ?? 0) || 0);
    const rawEnd = Number(e.endSec ?? e.end ?? startSec);
    const endSec = Math.max(startSec, Number.isFinite(rawEnd) ? rawEnd : startSec);
    out.push({ startSec, endSec, text });
  }
  return out;
}

/** Format timestamped transcript entries as SubRip (.srt). */
export function formatSrt(entries) {
  const list = normalizeEntries(entries);
  if (!list.length) return "";
  return (
    list
      .map(
        (e, i) =>
          `${i + 1}\n${formatTimestamp(e.startSec, ",")} --> ${formatTimestamp(e.endSec, ",")}\n${e.text}`,
      )
      .join("\n\n") + "\n"
  );
}

/** Format timestamped transcript entries as WebVTT (.vtt). */
export function formatVtt(entries) {
  const list = normalizeEntries(entries);
  if (!list.length) return "WEBVTT\n";
  return (
    "WEBVTT\n\n" +
    list
      .map(
        (e) =>
          `${formatTimestamp(e.startSec, ".")} --> ${formatTimestamp(e.endSec, ".")}\n${e.text}`,
      )
      .join("\n\n") +
    "\n"
  );
}

/** Format timestamped transcript entries as clean Markdown meeting notes (.md). */
export function formatMarkdownNotes(entries, { title = "Transcript Notes", clipLabel = "" } = {}) {
  const list = normalizeEntries(entries);
  const header = [`# ${String(title || "Transcript Notes").trim()}`];
  if (clipLabel) header.push(`_Source: ${clipLabel} · Transcribed locally with Moonshine Streaming Small_`);
  if (!list.length) return header.join("\n\n") + "\n";
  const body = list.map((e) => {
    const start = formatTimestamp(e.startSec, ".").slice(3, 11);
    const end = formatTimestamp(e.endSec, ".").slice(3, 11);
    return `- **[${start} – ${end}]** ${e.text}`;
  });
  return `${header.join("\n\n")}\n\n${body.join("\n")}\n`;
}

/** Compute real-time factor (processing seconds / audio seconds). Values < 1 are faster than real time. */
export function computeRtf(ms, durSec) {
  const m = Number(ms);
  const d = Number(durSec);
  if (!Number.isFinite(m) || !Number.isFinite(d) || d <= 0 || m < 0) return 0;
  return Math.round(((m / 1000) / d) * 1000) / 1000;
}

/** Summarize latency distribution (min, median, p95, max) in milliseconds. */
export function summarizeLatencies(values) {
  const nums = (Array.isArray(values) ? values : [])
    .map(Number)
    .filter((n) => Number.isFinite(n) && n >= 0)
    .sort((a, b) => a - b);
  if (!nums.length) return { count: 0, min: 0, median: 0, p95: 0, max: 0, mean: 0 };
  const mid = Math.floor(nums.length / 2);
  const median = nums.length % 2 ? nums[mid] : Math.round((nums[mid - 1] + nums[mid]) / 2);
  const p95Idx = Math.min(nums.length - 1, Math.ceil(nums.length * 0.95) - 1);
  const sum = nums.reduce((a, b) => a + b, 0);
  return {
    count: nums.length,
    min: nums[0],
    median,
    p95: nums[p95Idx],
    max: nums[nums.length - 1],
    mean: Math.round(sum / nums.length),
  };
}
