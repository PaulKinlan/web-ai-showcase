// Pure, DOM-free core helpers for NVIDIA Parakeet CTC 0.6B (FastConformer-CTC).
// Tested directly under Node (`test/parakeet-ctc-0-6b.test.mjs`) and shared by worker + pages.

export const CANONICAL_MODEL = "nvidia/parakeet-ctc-0.6b";
export const MODEL_REPO = "onnx-community/parakeet-ctc-0.6b-ONNX";
export const MODEL_REVISION = "7df2cab7aed886b8b7f80d68a8214007e4847601";
export const MODEL_LICENSE = "cc-by-4.0";
export const SAMPLE_RATE = 16000;
export const WASM_SIZE_MB = 612.7;
export const WEBGPU_SIZE_MB = 455.4;

// Reused ledgered audio clips already tracked in audio-provenance/ledger.json (zero new audio files).
export const SAMPLE_CLIPS = Object.freeze([
  Object.freeze({
    id: "jfk",
    label: "JFK inaugural (11.0 s)",
    shortLabel: "JFK inaugural",
    url: "/web-ai-showcase/models/moonshine-asr/jfk.wav",
    durationHintSec: 11.0,
    attribution:
      "John F. Kennedy inaugural address excerpt (20 January 1961) — public domain, U.S. government work.",
  }),
  Object.freeze({
    id: "ted",
    label: "TED talk excerpt (12.0 s)",
    shortLabel: "TED talk clip",
    url: "/web-ai-showcase/models/moonshine-asr/ted.wav",
    durationHintSec: 12.0,
    attribution: "TED talk speech excerpt (16 kHz mono WAV).",
  }),
  Object.freeze({
    id: "speech",
    label: "VAD speech clip (11.0 s)",
    shortLabel: "VAD speech clip",
    url: "/web-ai-showcase/models/silero-vad/speech.wav",
    durationHintSec: 11.0,
    attribution: "16 kHz mono reference speech clip (public domain, U.S. government work).",
  }),
]);

export function escapeHTML(str) {
  return String(str ?? "").replace(/[&<>"']/g, (ch) => (
    { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[ch]
  ));
}

/**
 * Guard against an upstream ParakeetFeatureExtractor / 8x FastConformer subsampling mask bug in
 * @huggingface/transformers@4.3.0: when floor(samples / 160) % 8 === 0 (e.g. exact even-second
 * 16 kHz clips like 12.0 s ted.wav or 8.80 s at 1.25x), centered STFT produces num_frames = 8k + 1
 * while features_length = 8k, causing a 1-frame post-subsampling attention-mask mismatch that
 * collapses CTC logits to empty. Appending 1 hop (160 samples = 10 ms) of silence aligns both
 * lengths cleanly without altering the spoken audio.
 */
export function padForFastConformerSubsampling(pcm) {
  if (!pcm || pcm.length === 0) return new Float32Array(0);
  const src = pcm instanceof Float32Array ? pcm : Float32Array.from(pcm);
  const frames = Math.floor(src.length / 160);
  if (frames > 0 && frames % 8 === 0) {
    const padded = new Float32Array(src.length + 160);
    padded.set(src);
    return padded;
  }
  return src;
}

/**
 * Pure linear-interpolation playback-rate resampler (no Web Audio required).
 * speedFactor > 1 speeds up and shortens the waveform (e.g. 1.5 -> 2/3 length);
 * speedFactor < 1 slows down and lengthens the waveform (e.g. 0.75 -> 4/3 length).
 */
export function resampleRateStretch(pcm, speedFactor = 1.0) {
  if (!pcm || pcm.length === 0) return new Float32Array(0);
  const src = pcm instanceof Float32Array ? pcm : Float32Array.from(pcm);
  const raw = Number(speedFactor);
  const factor = Number.isFinite(raw) ? Math.min(4.0, Math.max(0.25, raw)) : 1.0;

  if (Math.abs(factor - 1.0) < 1e-6) {
    return new Float32Array(src);
  }

  const outLen = Math.max(1, Math.round(src.length / factor));
  const out = new Float32Array(outLen);
  const lastIdx = src.length - 1;

  for (let i = 0; i < outLen; i++) {
    const pos = i * factor;
    const i0 = Math.min(lastIdx, Math.floor(pos));
    const i1 = Math.min(lastIdx, i0 + 1);
    const frac = pos - i0;
    out[i] = src[i0] * (1 - frac) + src[i1] * frac;
  }
  return out;
}

/**
 * Compute transcript volume and throughput metrics from wall-clock inference ms and audio duration.
 */
export function computeWordStats(text, ms, durSec) {
  const cleaned = String(text ?? "").trim();
  const words = cleaned ? cleaned.split(/\s+/).filter(Boolean).length : 0;
  const chars = cleaned.length;
  const safeMs = Number.isFinite(Number(ms)) ? Math.max(0, Math.round(Number(ms))) : 0;
  const safeDur = Number.isFinite(Number(durSec)) ? Math.max(0, Number(durSec)) : 0;
  const sec = safeMs / 1000;

  const rtf = safeDur > 0 && safeMs > 0 ? Math.round((sec / safeDur) * 1000) / 1000 : 0;
  const speedup = safeDur > 0 && safeMs > 0 ? Math.round((safeDur / sec) * 100) / 100 : 0;
  const wordsPerSec = sec > 0 ? Math.round((words / sec) * 10) / 10 : 0;
  const charsPerSec = sec > 0 ? Math.round((chars / sec) * 10) / 10 : 0;

  return {
    words,
    chars,
    ms: safeMs,
    durSec: Math.round(safeDur * 100) / 100,
    rtf,
    speedup,
    wordsPerSec,
    charsPerSec,
  };
}

function normalizeWords(text) {
  return String(text ?? "")
    .toLowerCase()
    .replace(/[^a-z0-9'\s]/g, " ")
    .replace(/\s+/g, " ")
    .trim()
    .split(" ")
    .filter(Boolean);
}

/**
 * Compute Word Error Rate (WER) via word-level Levenshtein distance between reference and hypothesis.
 */
export function computeWer(ref, hyp) {
  const r = normalizeWords(ref);
  const h = normalizeWords(hyp);
  const n = r.length;
  const m = h.length;

  if (n === 0 && m === 0) {
    return {
      wer: 0,
      matchPct: 100,
      edits: 0,
      refWords: 0,
      hypWords: 0,
      substitutions: 0,
      insertions: 0,
      deletions: 0,
    };
  }
  if (n === 0) {
    return {
      wer: 1,
      matchPct: 0,
      edits: m,
      refWords: 0,
      hypWords: m,
      substitutions: 0,
      insertions: m,
      deletions: 0,
    };
  }

  const dp = Array.from({ length: n + 1 }, () => new Uint32Array(m + 1));
  for (let i = 0; i <= n; i++) dp[i][0] = i;
  for (let j = 0; j <= m; j++) dp[0][j] = j;

  for (let i = 1; i <= n; i++) {
    for (let j = 1; j <= m; j++) {
      const cost = r[i - 1] === h[j - 1] ? 0 : 1;
      dp[i][j] = Math.min(
        dp[i - 1][j] + 1,
        dp[i][j - 1] + 1,
        dp[i - 1][j - 1] + cost,
      );
    }
  }

  // Backtrace for exact S/I/D breakdown.
  let i = n;
  let j = m;
  let substitutions = 0;
  let insertions = 0;
  let deletions = 0;
  while (i > 0 || j > 0) {
    if (i > 0 && j > 0 && r[i - 1] === h[j - 1] && dp[i][j] === dp[i - 1][j - 1]) {
      i--;
      j--;
    } else if (i > 0 && j > 0 && dp[i][j] === dp[i - 1][j - 1] + 1) {
      substitutions++;
      i--;
      j--;
    } else if (i > 0 && dp[i][j] === dp[i - 1][j] + 1) {
      deletions++;
      i--;
    } else {
      insertions++;
      j--;
    }
  }

  const edits = dp[n][m];
  const wer = Math.round((edits / n) * 1000) / 1000;
  const matchPct = Math.max(0, Math.min(100, Math.round((1 - edits / n) * 1000) / 10));

  return {
    wer,
    matchPct,
    edits,
    refWords: n,
    hypWords: m,
    substitutions,
    insertions,
    deletions,
  };
}

/**
 * Format an array of transcript items into plain text ("txt"), Markdown ("md"), or JSON ("json").
 */
export function formatTranscriptExport(items, format = "txt") {
  const list = Array.isArray(items) ? items : [];
  const fmt = String(format || "txt").toLowerCase().trim();

  if (fmt === "json") {
    return JSON.stringify(
      {
        model: CANONICAL_MODEL,
        onnxRepo: MODEL_REPO,
        count: list.length,
        transcripts: list.map((item, idx) => ({
          index: idx + 1,
          label: String(item?.label || `Clip ${idx + 1}`),
          durSec: Number(item?.durSec ?? 0),
          ms: Number(item?.ms ?? 0),
          rtf: Number(item?.rtf ?? 0),
          words: Number(item?.words ?? 0),
          device: item?.device || "wasm",
          dtype: item?.dtype || "int8",
          text: String(item?.text ?? ""),
        })),
      },
      null,
      2,
    );
  }

  if (fmt === "md" || fmt === "markdown") {
    const lines = [
      "# Parakeet CTC 0.6B — Batch Transcripts",
      "",
      `- **Model:** \`${CANONICAL_MODEL}\` (\`${MODEL_REPO}\`)`,
      `- **Clips:** ${list.length}`,
      "",
    ];
    for (let i = 0; i < list.length; i++) {
      const it = list[i] || {};
      const label = String(it.label || `Clip ${i + 1}`);
      const dur = Number(it.durSec ?? 0).toFixed(2);
      const ms = Math.round(Number(it.ms ?? 0));
      const rtf = Number(it.rtf ?? 0).toFixed(2);
      const dev = `${it.device || "wasm"} ${it.dtype || "int8"}`;
      lines.push(`## ${i + 1}. ${label}`);
      lines.push("");
      lines.push(`*${dur} s audio · ${ms} ms · ${rtf}× RTF · ${dev}*`);
      lines.push("");
      lines.push(String(it.text ?? "").trim() || "_(empty transcript)_");
      lines.push("");
    }
    return lines.join("\n");
  }

  // Default: plain text ("txt")
  if (list.length === 0) return "";
  return list
    .map((it, i) => {
      const label = String(it?.label || `Clip ${i + 1}`);
      const dur = Number(it?.durSec ?? 0).toFixed(2);
      const ms = Math.round(Number(it?.ms ?? 0));
      const rtf = Number(it?.rtf ?? 0).toFixed(2);
      const text = String(it?.text ?? "").trim() || "(empty transcript)";
      return `=== ${i + 1}. ${label} (${dur}s · ${ms} ms · ${rtf}x RTF) ===\n${text}`;
    })
    .join("\n\n");
}

function escapeRegExp(s) {
  return s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

/**
 * Safely escape HTML and wrap case-insensitive matches of query terms in `<mark class="pk-hl">`.
 * Returns `{ html, count, terms }`.
 */
export function highlightKeywords(text, query) {
  const rawText = String(text ?? "");
  const q = String(query ?? "").trim();
  if (!q) {
    return { html: escapeHTML(rawText), count: 0, terms: [] };
  }

  const terms = [...new Set(q.split(/\s+/).filter(Boolean))].sort((a, b) => b.length - a.length);
  if (!terms.length) {
    return { html: escapeHTML(rawText), count: 0, terms: [] };
  }

  const rx = new RegExp(`(${terms.map(escapeRegExp).join("|")})`, "gi");
  let count = 0;
  let lastIndex = 0;
  let html = "";

  for (const match of rawText.matchAll(rx)) {
    const idx = match.index ?? 0;
    if (idx > lastIndex) {
      html += escapeHTML(rawText.slice(lastIndex, idx));
    }
    html += `<mark class="pk-hl">${escapeHTML(match[0])}</mark>`;
    count++;
    lastIndex = idx + match[0].length;
  }
  if (lastIndex < rawText.length) {
    html += escapeHTML(rawText.slice(lastIndex));
  }

  return { html, count, terms };
}

/**
 * Encode mono Float32 PCM [-1, 1] into a standard 16-bit PCM RIFF WAVE ArrayBuffer.
 */
export function encodeMonoWav(pcm, sampleRate = SAMPLE_RATE) {
  const samples = pcm instanceof Float32Array ? pcm : Float32Array.from(pcm || []);
  const numFrames = samples.length;
  const dataBytes = numFrames * 2;
  const buf = new ArrayBuffer(44 + dataBytes);
  const view = new DataView(buf);

  const writeStr = (offset, s) => {
    for (let i = 0; i < s.length; i++) view.setUint8(offset + i, s.charCodeAt(i));
  };

  writeStr(0, "RIFF");
  view.setUint32(4, 36 + dataBytes, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true); // PCM
  view.setUint16(22, 1, true); // mono
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, "data");
  view.setUint32(40, dataBytes, true);

  let offset = 44;
  for (let i = 0; i < numFrames; i++) {
    const s = Math.max(-1, Math.min(1, samples[i] || 0));
    view.setInt16(offset, s < 0 ? Math.round(s * 0x8000) : Math.round(s * 0x7fff), true);
    offset += 2;
  }
  return buf;
}
