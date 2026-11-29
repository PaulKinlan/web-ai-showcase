// Pure, zero-DOM core logic for Meta MMS-TTS Akan (facebook/mms-tts-aka → onnx-community/mms-tts-aka-ONNX):
//   - Canonical model metadata (onnx/model_q4.onnx 111,298,078 B + config/vocab 2,702 B = 111.30 MB q4 WASM)
//   - Multi-model Stage 2 metadata (onnx-community/silero-vad, 2,243,022 B = 2.24 MB fp32 ORT-Web WASM, MIT)
//   - Faithful 30-symbol Akan/Twi VitsTokenizer (is_uroman:false, add_blank:true, pad_token:"a" = id 0)
//   - Akan diacritic stripping (ɛ→e, ɔ→o, á→a), orthography inspection, & OOV character breakdown
//   - Real 16 kHz Float32 audio metrics (duration, RMS, peak, ZCR, NaN count, RTF), 16-bit PCM WAV encoding,
//     multi-clip WAV stitching, and pitch-preserving WSOLA time-scaling
//   - Silero VAD Stage 2 speech-ratio & pause-bounds audit computation
//   - Ragged-safe RFC 4180 CSV/TSV parser (with Akan-column auto-detection), OWASP formula-safe CSV export,
//     and snapshot-aligned JSON exports (using upstreamModel:, never bare model:)
//   - Curated presets across all 5 routes (Overview, Basics, Practical, Wild, Multi-model)

export const SLUG = "mms-tts-akan";
export const UPSTREAM_MODEL = "facebook/mms-tts-aka";
export const ONNX_REPO = "onnx-community/mms-tts-aka-ONNX";
export const TASK = "text-to-speech";
export const DTYPE = "q4";
export const DEVICE = "wasm";
export const RUNTIME = "transformers.js";
export const LICENSE_NAME = "CC-BY-NC-4.0";
export const LICENSE_URL = "https://creativecommons.org/licenses/by-nc/4.0/";

export const MODEL_FILE = "onnx/model_q4.onnx";
export const MODEL_BYTES = 111298078; // 111.30 MB (verified via HF ?blobs=true)
export const CONFIG_AND_VOCAB_BYTES = 2702; // config.json (1630) + vocab.json (327) + tokenizer_config.json (680) + added_tokens.json (18) + special_tokens_map.json (47)
export const MODEL_TOTAL_BYTES = MODEL_BYTES + CONFIG_AND_VOCAB_BYTES; // 111,300,780 B
export const MODEL_SIZE_MB = Number((MODEL_TOTAL_BYTES / 1e6).toFixed(2)); // 111.3
export const MODEL_FP32_BYTES = 114280467; // 114.28 MB
export const SAMPLING_RATE = 16000;
export const MODEL_VOCAB_SIZE = 30;
export const IS_UROMAN = false;
export const ADD_BLANK = true;
export const BAKED_SPEAKING_RATE = 1.0;
export const BAKED_NOISE_SCALE = 0.667;
export const BAKED_NOISE_SCALE_DURATION = 0.8;

export const STAGE2_UPSTREAM_MODEL = "snakers4/silero-vad";
export const STAGE2_ONNX_REPO = "onnx-community/silero-vad";
export const STAGE2_TASK = "voice-activity-detection";
export const STAGE2_BYTES = 2243022; // 2.24 MB (onnx/model.onnx verified via HF ?blobs=true)
export const STAGE2_SIZE_MB = Number((STAGE2_BYTES / 1e6).toFixed(2)); // 2.24
export const STAGE2_LICENSE = "MIT";
export const STAGE2_LICENSE_URL = "https://opensource.org/licenses/MIT";
export const COMBINED_MULTI_MB = Number(((MODEL_TOTAL_BYTES + STAGE2_BYTES) / 1e6).toFixed(2)); // 113.54

/** Exact 30-symbol Akan (aka) vocabulary from onnx-community/mms-tts-aka-ONNX/vocab.json. */
export const AKAN_VOCAB = Object.freeze({
  " ": 8,
  "'": 5,
  "-": 3,
  "2": 23,
  "3": 7,
  "_": 6,
  "a": 0,
  "b": 29,
  "d": 28,
  "e": 24,
  "f": 15,
  "g": 17,
  "h": 20,
  "i": 26,
  "k": 19,
  "l": 21,
  "m": 10,
  "n": 4,
  "o": 16,
  "p": 9,
  "r": 25,
  "s": 22,
  "t": 2,
  "u": 18,
  "w": 12,
  "y": 13,
  "á": 11,
  "ɔ": 27,
  "ɛ": 14,
  "ʼ": 1,
});

export const AKAN_QUICK_PILLS = Object.freeze([
  { char: "ɛ", label: "ɛ (open e)" },
  { char: "ɔ", label: "ɔ (open o)" },
  { char: "Ɛ", label: "Ɛ (cap)" },
  { char: "Ɔ", label: "Ɔ (cap)" },
  { char: "á", label: "á (high tone)" },
  { char: "ʼ", label: "ʼ (glottal/apos)" },
]);

/**
 * Faithful mms-tts-aka VitsTokenizer (is_uroman:false, add_blank:true, pad_token:"a" = id 0).
 * Normalizes via NFC + lowercase, keeps in-vocab symbols, records exact dropped OOV characters,
 * and interleaves blank id 0 to produce [0, id0, 0, id1, 0, ...].
 */
export function tokenizeAkan(rawText, vocab = AKAN_VOCAB) {
  const normalized = String(rawText ?? "").normalize("NFC").toLowerCase();
  const kept = [];
  const dropped = [];
  let idx = 0;

  for (const ch of normalized) {
    if (Object.prototype.hasOwnProperty.call(vocab, ch)) {
      kept.push({ ch, id: vocab[ch], index: idx });
    } else {
      const cp = ch.codePointAt(0);
      const hex = cp != null ? `U+${cp.toString(16).toUpperCase().padStart(4, "0")}` : "";
      let reason = "OOV symbol";
      if (/\p{P}/u.test(ch)) reason = "Punctuation not in vocab";
      else if (/[0-9]/.test(ch)) reason = "Digit not in vocab";
      else if (/[cjqvxz]/.test(ch)) reason = "Non-Akan Latin letter";
      else if (/\s/.test(ch)) reason = "Non-space whitespace";
      dropped.push({ ch, codePoint: hex, reason, index: idx });
    }
    idx += 1;
  }

  const inputIds = [0];
  for (const k of kept) {
    inputIds.push(k.id, 0);
  }

  const totalChars = kept.length + dropped.length;
  const vocabCoveragePct = totalChars > 0 ? Math.round((kept.length / totalChars) * 1000) / 10 : 0;

  return {
    normalized,
    inputIds,
    tokenCount: inputIds.length,
    kept,
    dropped,
    keptCount: kept.length,
    droppedCount: dropped.length,
    blankCount: kept.length + 1,
    vocabCoveragePct,
  };
}

/** Strip Akan-specific letters & tone marks to plain ASCII equivalents for diacritic contrast probes. */
export function stripAkanDiacritics(rawText) {
  return String(rawText ?? "")
    .normalize("NFC")
    .replaceAll("ɛ", "e")
    .replaceAll("Ɛ", "E")
    .replaceAll("ɔ", "o")
    .replaceAll("Ɔ", "O")
    .replaceAll("á", "a")
    .replaceAll("Á", "A")
    .replaceAll("ʼ", "'");
}

const UTF8_ENCODER = new TextEncoder();

export function utf8ByteLength(text) {
  return UTF8_ENCODER.encode(String(text ?? "")).length;
}

/** Analyze Akan orthography, UTF-8 bytes, and vocabulary coverage before synthesis. */
export function analyzeAkanText(rawText, vocab = AKAN_VOCAB) {
  const text = String(rawText ?? "");
  const chars = [...text];
  const words = text.trim() ? text.trim().split(/\s+/).filter(Boolean) : [];
  let openECount = 0;
  let openOCount = 0;
  let highToneACount = 0;
  let asciiLatinCount = 0;
  let digitCount = 0;

  for (const ch of text) {
    if (ch === "ɛ" || ch === "Ɛ") openECount += 1;
    else if (ch === "ɔ" || ch === "Ɔ") openOCount += 1;
    else if (ch === "á" || ch === "Á") highToneACount += 1;
    else if (/[A-Za-z]/.test(ch)) asciiLatinCount += 1;
    else if (/[0-9]/.test(ch)) digitCount += 1;
  }

  const tok = tokenizeAkan(text, vocab);
  const diacriticCount = openECount + openOCount + highToneACount;

  let scriptHint = "No text detected";
  if (diacriticCount > 0) scriptHint = "Akan / Twi (ɛ / ɔ / á)";
  else if (asciiLatinCount > 0) scriptHint = "Latin script (ASCII)";
  else if (digitCount > 0) scriptHint = "Numeric / Symbols";

  return {
    totalChars: chars.length,
    utf8Bytes: utf8ByteLength(text),
    wordCount: words.length,
    openECount,
    openOCount,
    highToneACount,
    diacriticCount,
    asciiLatinCount,
    digitCount,
    keptCount: tok.keptCount,
    droppedCount: tok.droppedCount,
    tokenCount: tok.tokenCount,
    vocabCoveragePct: tok.vocabCoveragePct,
    scriptHint,
  };
}

/**
 * Compute real Float32 audio telemetry: duration, RMS loudness, peak amplitude,
 * zero-crossing rate (Hz), real non-finite NaN count, and real-time factor (RTF).
 */
export function computeAudioMetrics(pcm, samplingRate = SAMPLING_RATE, ms = 0) {
  const samples = pcm && typeof pcm.length === "number" ? pcm : new Float32Array(0);
  const n = samples.length;
  const rate = Number.isFinite(samplingRate) && samplingRate > 0 ? samplingRate : SAMPLING_RATE;

  let sumSq = 0;
  let peak = 0;
  let zeroCrossings = 0;
  let nanCount = 0;
  let prevFinite = 0;
  let hasPrev = false;

  if (!Number.isFinite(ms) || ms < 0) nanCount += 1;
  if (!Number.isFinite(samplingRate) || samplingRate <= 0) nanCount += 1;

  for (let i = 0; i < n; i++) {
    const v = samples[i];
    if (!Number.isFinite(v)) {
      nanCount += 1;
      continue;
    }
    sumSq += v * v;
    const abs = Math.abs(v);
    if (abs > peak) peak = abs;
    if (hasPrev && ((prevFinite >= 0 && v < 0) || (prevFinite < 0 && v >= 0))) {
      zeroCrossings += 1;
    }
    prevFinite = v;
    hasPrev = true;
  }

  const validCount = Math.max(0, n - nanCount);
  const finiteCount = n > 0
    ? (() => {
      let c = 0;
      for (let i = 0; i < n; i++) if (Number.isFinite(samples[i])) c += 1;
      return c;
    })()
    : 0;

  const durationS = n > 0 ? n / rate : 0;
  const rms = finiteCount > 0 ? Math.sqrt(sumSq / finiteCount) : 0;
  const zcrHz = durationS > 0 ? zeroCrossings / durationS : 0;
  const genSec = Number.isFinite(ms) && ms > 0 ? ms / 1000 : 0;
  const rtf = durationS > 0 && genSec > 0 ? genSec / durationS : 0;

  return {
    samples: n,
    validSamples: validCount,
    finiteSamples: finiteCount,
    samplingRate: rate,
    durationS: Math.round(durationS * 1000) / 1000,
    rms: Math.round(rms * 10000) / 10000,
    peak: Math.round(peak * 10000) / 10000,
    zeroCrossings,
    zcrHz: Math.round(zcrHz * 10) / 10,
    rtf: Math.round(rtf * 100) / 100,
    ms: Number.isFinite(ms) ? Math.round(ms) : 0,
    nanCount,
  };
}

/** Encode mono Float32 PCM [-1..1] into a 16-bit PCM RIFF/WAVE Uint8Array. */
export function encodeWavBytes(samples, rate = SAMPLING_RATE) {
  const pcm = samples && typeof samples.length === "number" ? samples : new Float32Array(0);
  const n = pcm.length;
  const safeRate = Number.isFinite(rate) && rate > 0 ? Math.round(rate) : SAMPLING_RATE;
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
  dv.setUint16(20, 1, true);
  dv.setUint16(22, 1, true);
  dv.setUint32(24, safeRate, true);
  dv.setUint32(28, safeRate * 2, true);
  dv.setUint16(32, 2, true);
  dv.setUint16(34, 16, true);
  writeStr(36, "data");
  dv.setUint32(40, n * 2, true);

  let offset = 44;
  for (let i = 0; i < n; i++) {
    const raw = pcm[i];
    const clamped = Number.isFinite(raw) ? Math.max(-1, Math.min(1, raw)) : 0;
    dv.setInt16(offset, clamped < 0 ? clamped * 0x8000 : clamped * 0x7fff, true);
    offset += 2;
  }
  return new Uint8Array(buf);
}

/** Stitch multiple Float32Array clips into one Float32Array separated by real silence gaps. */
export function stitchWavClips(clips, { pauseMs = 350, rate = SAMPLING_RATE } = {}) {
  const list = Array.isArray(clips) ? clips.filter((c) => c && c.length > 0) : [];
  if (list.length === 0) return new Float32Array(0);
  const gapSamples = Math.max(0, Math.round((Math.max(0, Number(pauseMs) || 0) / 1000) * rate));
  const totalSamples = list.reduce((sum, c) => sum + c.length, 0) +
    gapSamples * Math.max(0, list.length - 1);
  const out = new Float32Array(totalSamples);
  let cursor = 0;
  list.forEach((clip, idx) => {
    out.set(clip, cursor);
    cursor += clip.length;
    if (idx < list.length - 1) cursor += gapSamples;
  });
  return out;
}

/**
 * Pitch-preserving WSOLA (Waveform Similarity Overlap-Add) time-scale modifier in pure JS.
 * Used for interactive speaking_rate (0.65x–1.50x) on the real 16 kHz VITS waveform, since
 * onnx-community/mms-tts-aka-ONNX bakes speaking_rate=1.0 into its static ONNX graph.
 */
export function timeScaleWsola(pcm, rateFactor = 1.0, sampleRate = SAMPLING_RATE) {
  const input = pcm instanceof Float32Array ? pcm : Float32Array.from(pcm || []);
  const rate = Math.max(0.5, Math.min(2.0, Number(rateFactor) || 1.0));
  if (input.length === 0 || Math.abs(rate - 1.0) < 0.005) {
    return input.slice();
  }

  const winLen = Math.max(256, Math.round(0.04 * sampleRate)); // 40 ms Hann window (640 @ 16k)
  const ha = Math.round(winLen / 4); // 10 ms analysis hop
  const hs = Math.max(32, Math.round(ha * rate)); // synthesis hop
  const maxSearch = Math.round(ha * 0.75);

  const hann = new Float32Array(winLen);
  for (let i = 0; i < winLen; i++) {
    hann[i] = 0.5 * (1 - Math.cos((2 * Math.PI * i) / (winLen - 1)));
  }

  const outLen = Math.max(winLen, Math.round(input.length / rate));
  const out = new Float32Array(outLen + winLen);
  const norm = new Float32Array(outLen + winLen);

  // Copy initial frame
  const initCopy = Math.min(winLen, input.length);
  for (let i = 0; i < initCopy; i++) {
    out[i] += input[i] * hann[i];
    norm[i] += hann[i];
  }

  let outPos = ha;
  while (outPos < outLen) {
    const targetIn = Math.round(outPos * rate);
    if (targetIn + winLen >= input.length) break;

    const searchStart = Math.max(0, targetIn - maxSearch);
    const searchEnd = Math.min(input.length - winLen - 1, targetIn + maxSearch);
    let bestOffset = targetIn;
    let bestScore = -Infinity;

    // Cross-correlate overlap tail against candidate input window
    const overlapLen = Math.min(ha, outLen - outPos, winLen);
    for (let cand = searchStart; cand <= searchEnd; cand += 4) {
      let corr = 0;
      let energy = 1e-8;
      for (let k = 0; k < overlapLen; k += 2) {
        const a = out[outPos + k];
        const b = input[cand + k];
        corr += a * b;
        energy += b * b;
      }
      const score = corr / Math.sqrt(energy);
      if (score > bestScore) {
        bestScore = score;
        bestOffset = cand;
      }
    }

    for (let i = 0; i < winLen; i++) {
      const s = input[bestOffset + i] * hann[i];
      out[outPos + i] += s;
      norm[outPos + i] += hann[i];
    }
    outPos += ha;
  }

  const finalLen = Math.min(outLen, outPos + ha);
  const trimmed = new Float32Array(finalLen);
  for (let i = 0; i < finalLen; i++) {
    trimmed[i] = norm[i] > 1e-5 ? out[i] / norm[i] : out[i];
  }
  return trimmed;
}

/** Compute Silero VAD Stage 2 intelligibility & pause-bounds audit from real Stage 1 + Stage 2 outputs. */
export function summarizeVadAudit(ttsMetrics, vadResult, { threshold = 0.5 } = {}) {
  const probs = vadResult?.probs instanceof Float32Array
    ? vadResult.probs
    : Float32Array.from(vadResult?.probs || []);
  const frameSec = Number(vadResult?.frameSec) || 512 / SAMPLING_RATE;
  const durationS = Number(vadResult?.durationS) || Number(ttsMetrics?.durationS) || 0;
  const segs = Array.isArray(vadResult?.segments) ? vadResult.segments : [];

  let speechFrames = 0;
  let sumProb = 0;
  let peakProb = 0;
  let nanCount = Number(ttsMetrics?.nanCount) || 0;

  for (let i = 0; i < probs.length; i++) {
    const p = probs[i];
    if (!Number.isFinite(p)) {
      nanCount += 1;
      continue;
    }
    sumProb += p;
    if (p > peakProb) peakProb = p;
    if (p >= threshold) speechFrames += 1;
  }

  const speechRatio = probs.length > 0 ? speechFrames / probs.length : 0;
  const speechRatioPct = Math.round(speechRatio * 1000) / 10;
  const silenceRatioPct = Math.round((100 - speechRatioPct) * 10) / 10;
  const speechSec = Math.round(speechFrames * frameSec * 1000) / 1000;
  const pauseSec = Math.max(0, Math.round((durationS - speechSec) * 1000) / 1000);
  const meanProb = probs.length > 0 ? Math.round((sumProb / probs.length) * 1000) / 1000 : 0;

  let pacingVerdict = "No speech frames";
  let verdictTier = "bad";
  if (segs.length >= 1 && speechRatioPct >= 55 && speechRatioPct <= 96) {
    pacingVerdict = "Balanced speech & natural breath pauses";
    verdictTier = "good";
  } else if (segs.length >= 1 && speechRatioPct > 96) {
    pacingVerdict = "Dense continuous speech (minimal pause)";
    verdictTier = "warn";
  } else if (segs.length >= 1 && speechRatioPct >= 25) {
    pacingVerdict = "Extended pauses between phrases";
    verdictTier = "warn";
  } else if (segs.length === 0 && peakProb >= threshold) {
    pacingVerdict = "Brief transient voice onset (<250 ms)";
    verdictTier = "warn";
  }

  return {
    frameCount: probs.length,
    speechFrames,
    speechRatioPct,
    silenceRatioPct,
    speechSec,
    pauseSec,
    segmentCount: segs.length,
    meanProb,
    peakProb: Math.round(peakProb * 1000) / 1000,
    pacingVerdict,
    verdictTier,
    nanCount,
  };
}

// ── Ragged-Safe RFC 4180 CSV/TSV & Batch Parsers ─────────────────────────────

export function parseCsv(rawText) {
  const text = String(rawText ?? "").replace(/^\uFEFF/, "").replace(/\r\n?/g, "\n").trim();
  if (!text) throw new Error("CSV input is empty.");

  const firstLine = text.split("\n")[0] || "";
  const delimiter = firstLine.includes("\t") && !firstLine.includes(",") ? "\t" : ",";

  const rowsRaw = [];
  let row = [];
  let cell = "";
  let inQuotes = false;

  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (inQuotes) {
      if (ch === '"') {
        if (text[i + 1] === '"') {
          cell += '"';
          i += 1;
        } else {
          inQuotes = false;
        }
      } else {
        cell += ch;
      }
    } else if (ch === '"') {
      inQuotes = true;
    } else if (ch === delimiter) {
      row.push(cell);
      cell = "";
    } else if (ch === "\n") {
      row.push(cell);
      rowsRaw.push(row);
      row = [];
      cell = "";
    } else {
      cell += ch;
    }
  }
  row.push(cell);
  rowsRaw.push(row);

  const nonEmpty = rowsRaw.filter((r) => r.some((c) => c.trim().length > 0));
  if (nonEmpty.length < 2) {
    throw new Error("CSV needs a header row and at least 1 data row.");
  }

  const maxCols = Math.max(...nonEmpty.map((r) => r.length));
  const headers = Array.from({ length: maxCols }, (_, idx) => {
    const raw = (nonEmpty[0][idx] ?? "").trim();
    return raw || `col_${idx + 1}`;
  });

  const seenHeaders = new Map();
  const uniqueHeaders = headers.map((h) => {
    const count = seenHeaders.get(h) || 0;
    seenHeaders.set(h, count + 1);
    return count === 0 ? h : `${h}_${count + 1}`;
  });

  const rows = nonEmpty.slice(1).map((r) => {
    const obj = {};
    for (let i = 0; i < uniqueHeaders.length; i++) {
      obj[uniqueHeaders[i]] = (r[i] ?? "").trim();
    }
    return obj;
  });

  // Auto-detect Akan/Twi prose column (strong boost for Akan ɛ/ɔ/á & Akan column names).
  let defaultTextCol = uniqueHeaders[0];
  let bestScore = -Infinity;
  for (const h of uniqueHeaders) {
    let diacritics = 0;
    let letters = 0;
    let spaces = 0;
    let digits = 0;
    for (const r of rows) {
      const val = r[h] || "";
      const info = analyzeAkanText(val);
      diacritics += info.diacriticCount;
      letters += info.keptCount;
      digits += info.digitCount;
      spaces += (val.match(/\s+/g) || []).length;
    }
    let headerBonus = 0;
    if (
      /(?:^|_)(?:aka|akan|twi|prompt|text|script|line|phrase|message|announcement|copy)(?:$|_)/i
        .test(h)
    ) {
      headerBonus += 50;
    }
    if (/^(?:id|key|code|channel|category|status|priority|lang|duration)$/i.test(h)) {
      headerBonus -= 35;
    }
    const score = diacritics * 14 + letters + spaces * 8 - digits * 2 + headerBonus;
    if (score > bestScore) {
      bestScore = score;
      defaultTextCol = h;
    }
  }

  return { headers: uniqueHeaders, rows, delimiter, defaultTextCol };
}

export function parseBatchText(rawText) {
  const text = String(rawText ?? "").replace(/^\uFEFF/, "").replace(/\r\n?/g, "\n").trim();
  if (!text) throw new Error("Prompt batch input is empty.");

  if (text.startsWith("[") || text.startsWith("{")) {
    try {
      const parsed = JSON.parse(text);
      const arr = Array.isArray(parsed)
        ? parsed
        : Array.isArray(parsed?.items)
        ? parsed.items
        : Array.isArray(parsed?.prompts)
        ? parsed.prompts
        : null;
      if (arr) {
        const items = arr
          .map((item, idx) => {
            if (typeof item === "string") {
              return {
                index: String(idx + 1),
                label: `Prompt ${idx + 1}`,
                sourceText: item.trim(),
              };
            }
            if (item && typeof item === "object") {
              const body = String(
                item.akan ?? item.twi ?? item.text ?? item.prompt ?? item.line ?? "",
              ).trim();
              const label = String(item.id ?? item.label ?? item.title ?? `Prompt ${idx + 1}`)
                .trim();
              return { index: String(idx + 1), label, sourceText: body };
            }
            return null;
          })
          .filter((x) => x && x.sourceText.length > 0);
        if (items.length > 0) return items;
      }
    } catch {
      // Fall through to line-by-line parsing if malformed JSON.
    }
  }

  const lines = text
    .split("\n")
    .map((l) => l.trim())
    .filter((l) => l.length > 0 && !l.startsWith("#"));
  if (lines.length === 0) throw new Error("No non-empty Akan lines found to synthesize.");
  return lines.map((line, idx) => ({
    index: String(idx + 1),
    label: `Line ${idx + 1}`,
    sourceText: line,
  }));
}

/**
 * OWASP formula-injection-safe RFC 4180 CSV cell escaping.
 * Neutralizes any string matching /^[ \t\r\n]*[=+\-@\t\r]/ by prepending `'`.
 */
export function escapeCsvCell(value) {
  let s = String(value ?? "");
  if (/^[ \t\r\n]*[=+\-@\t\r]/.test(s)) {
    s = `'${s}`;
  }
  if (/[",\r\n]/.test(s)) {
    return `"${s.replace(/"/g, '""')}"`;
  }
  return s;
}

/**
 * Format synthesized batch results into OWASP formula-safe RFC 4180 CSV.
 * Always emits explicit headers even when items.length === 0.
 */
export function formatBatchCsv(mode, items = [], headers = []) {
  const list = Array.isArray(items) ? items : [];
  if (mode === "csv") {
    const safeHeaders = Array.isArray(headers) && headers.length > 0 ? headers : ["akan_text"];
    const outHeaders = [
      ...safeHeaders,
      "token_count",
      "kept_chars",
      "dropped_oov",
      "duration_s",
      "rms",
      "zcr_hz",
      "gen_ms",
      "nan_count",
    ];
    const lines = [outHeaders.map(escapeCsvCell).join(",")];
    for (const it of list) {
      const vals = safeHeaders.map((h) => it.row?.[h] ?? "");
      vals.push(
        it.tokenCount ?? "",
        it.keptCount ?? "",
        it.droppedCount ?? "",
        it.durationS ?? "",
        it.rms ?? "",
        it.zcrHz ?? "",
        it.ms ?? "",
        it.nanCount ?? "",
      );
      lines.push(vals.map(escapeCsvCell).join(","));
    }
    return lines.join("\r\n") + "\r\n";
  }

  const cols = [
    "file_name",
    "item_index",
    "label",
    "akan_text",
    "token_count",
    "kept_chars",
    "dropped_oov",
    "duration_s",
    "rms",
    "zcr_hz",
    "gen_ms",
    "nan_count",
  ];
  const lines = [cols.map(escapeCsvCell).join(",")];
  for (const it of list) {
    lines.push(
      [
        it.fileName ?? "",
        it.index ?? "",
        it.label ?? "",
        it.sourceText ?? "",
        it.tokenCount ?? "",
        it.keptCount ?? "",
        it.droppedCount ?? "",
        it.durationS ?? "",
        it.rms ?? "",
        it.zcrHz ?? "",
        it.ms ?? "",
        it.nanCount ?? "",
      ]
        .map(escapeCsvCell)
        .join(","),
    );
  }
  return lines.join("\r\n") + "\r\n";
}

export function formatOverviewJson({
  route = "models/mms-tts-akan/",
  mode = "overview",
  text = "",
  tokenInfo = {},
  audioStats = {},
  speakingRate = 1.0,
}) {
  return JSON.stringify(
    {
      schemaVersion: 1,
      exportedAt: new Date().toISOString(),
      route,
      mode,
      upstreamModel: UPSTREAM_MODEL,
      onnxRepo: ONNX_REPO,
      license: LICENSE_NAME,
      licenseUrl: LICENSE_URL,
      runtime: "@huggingface/transformers@3.7.5 (WASM q4)",
      params: {
        samplingRate: SAMPLING_RATE,
        speakingRateApplied: speakingRate,
        bakedOnnxDefaults: {
          speaking_rate: BAKED_SPEAKING_RATE,
          noise_scale: BAKED_NOISE_SCALE,
          noise_scale_duration: BAKED_NOISE_SCALE_DURATION,
        },
      },
      text,
      tokenization: tokenInfo,
      audioStats,
    },
    null,
    2,
  );
}

export function formatBatchJson({ route = "models/mms-tts-akan/practical/", mode, items, stats }) {
  return JSON.stringify(
    {
      schemaVersion: 1,
      exportedAt: new Date().toISOString(),
      route,
      mode,
      upstreamModel: UPSTREAM_MODEL,
      onnxRepo: ONNX_REPO,
      license: LICENSE_NAME,
      licenseUrl: LICENSE_URL,
      runtime: "@huggingface/transformers@3.7.5 (WASM q4)",
      samplingRate: SAMPLING_RATE,
      stats,
      items,
    },
    null,
    2,
  );
}

export function formatVadAuditCsv(items = []) {
  const list = Array.isArray(items) ? items : [];
  const cols = [
    "probe_id",
    "akan_text",
    "duration_s",
    "speech_ratio_pct",
    "silence_ratio_pct",
    "speech_segments",
    "mean_vad_prob",
    "peak_vad_prob",
    "verdict",
    "stage1_ms",
    "stage2_ms",
    "nan_count",
  ];
  const lines = [cols.map(escapeCsvCell).join(",")];
  for (const it of list) {
    lines.push(
      [
        it.probeId ?? "",
        it.sourceText ?? "",
        it.durationS ?? "",
        it.speechRatioPct ?? "",
        it.silenceRatioPct ?? "",
        it.segmentCount ?? "",
        it.meanProb ?? "",
        it.peakProb ?? "",
        it.pacingVerdict ?? "",
        it.stage1Ms ?? "",
        it.stage2Ms ?? "",
        it.nanCount ?? "",
      ]
        .map(escapeCsvCell)
        .join(","),
    );
  }
  return lines.join("\r\n") + "\r\n";
}

export function formatVadAuditJson(snapshot) {
  return JSON.stringify(
    {
      schemaVersion: 1,
      exportedAt: new Date().toISOString(),
      route: "models/mms-tts-akan/multi-model/",
      probeId: snapshot?.probeId ?? "AUDIT-01",
      sourceText: snapshot?.sourceText ?? "",
      stage1Synthesis: {
        upstreamModel: UPSTREAM_MODEL,
        onnxRepo: ONNX_REPO,
        license: LICENSE_NAME,
        samplingRate: SAMPLING_RATE,
        ...(snapshot?.stage1Stats || {}),
      },
      stage2Vad: {
        upstreamModel: STAGE2_UPSTREAM_MODEL,
        onnxRepo: STAGE2_ONNX_REPO,
        license: STAGE2_LICENSE,
        ...(snapshot?.stage2Stats || {}),
      },
      audit: snapshot?.audit || {},
    },
    null,
    2,
  );
}

// ── Curated 5-Route Akan / Twi Presets ───────────────────────────────────────

export const OVERVIEW_PRESETS = Object.freeze([
  {
    id: "akwaaba",
    title: "Akwaaba (Welcome)",
    sub: "Akan greeting · ɛ / ɔ",
    text: "Akwaaba! Me ma wo akye. Wo ho te sɛn? Mɛkasa Twi wɔ wo browser mu.",
    gloss: "Welcome! Good morning. How are you? I will speak Twi right inside your browser.",
  },
  {
    id: "greetings",
    title: "Evening Greeting",
    sub: "Twi polite exchange",
    text: "Maadwo, me nua. Yɛda Onyankopɔn ase sɛ yɛahyia bio nnɛ.",
    gloss: "Good evening, my sibling. We thank God that we have met again today.",
  },
  {
    id: "proverb",
    title: "Akan Proverb (Ɛbɛ)",
    sub: "Wisdom · ɛ & ɔ contrast",
    text: "Ɔba nyansafo yɛbu no bɛ, yɛnka no asɛm. Sɛ wo werɛ fi na wosankɔfa a, yɛnkyiri.",
    gloss:
      "A wise child is spoken to in proverbs, not plain lectures. It is never wrong to go back for what you forgot.",
  },
  {
    id: "weather",
    title: "Weather Alert",
    sub: "Accra / Kumasi forecast",
    text: "Osuo kɛse bɛtɔ nnɛ anwummerɛ wɔ Kumasi ne Nkran. Yɛn nyinaa nhwɛ yiye.",
    gloss: "Heavy rain will fall this evening in Kumasi and Accra. Let us all take care.",
  },
  {
    id: "market",
    title: "Market Dialogue",
    sub: "Makola / Kejetia stall",
    text: "Mepa wo kyɛw, brɔde ne nkateɛ yi yɛ sɛn? Ma me kakra na mɛtua ka.",
    gloss: "Please, how much are these plantains and groundnuts? Give me some and I will pay.",
  },
]);

export const BASICS_PRESETS = Object.freeze([
  {
    id: "b-welcome",
    title: "Akwaaba & Browser Intro",
    sub: "Balanced vowels · ~3s",
    text: "Akwaaba! Yɛreyɛ Akan kasa yi wɔ wo fon anaa kɔmputa so a internet nni hɔ.",
  },
  {
    id: "b-health",
    title: "Clinic Reminder",
    sub: "Clear imperative pacing",
    text: "Mepa wo kyɛw, nom wo aduro anɔpa ne anwummerɛ da biara.",
  },
  {
    id: "b-proverb",
    title: "Nsɛm a ɛwɔ mu",
    sub: "Repeated ɛ / ɔ open vowels",
    text: "Kɔtɔ nwo anoma, na dua koro nnye mframa.",
  },
  {
    id: "b-radio",
    title: "Community Radio Cue",
    sub: "Multi-clause announcement",
    text: "Atiefo, nnɛ anɔpa yi yɛbɛka akwahosan ho nsɛm wɔ kuro yi mu.",
  },
]);

export const PRACTICAL_TXT_SAMPLE = [
  "Akwaaba ba Ghana Radio kasa dwumadie so.",
  "Mepa wo kyɛw, kɔ ayaresabea hɔ ntɛm sɛ wo ho nyɛ wo dɛ a.",
  "Sɛ wopɛ sɛ wotie Twi kasa a, mia baabi a wɔakyerɛw baako.",
  "Nnɛ anwummerɛ bɔɔl bɛsi wɔ Nkran, obiara ntumi nkɔhwɛ bi.",
  "Yɛda mo nyinaa ase sɛ motiee yɛn dwumadie nnɛ.",
].join("\n");

export const PRACTICAL_CSV_SAMPLE = [
  "prompt_id,channel,twi_script,english_gloss",
  'IVR-01,ivr,"Akwaaba! Mia baako ma Twi, anaa mia mmienu ma Ga.","Welcome! Press one for Twi or two for Ga."',
  'HLT-02,health,"Mepa wo kyɛw, hohoro wo nsa ne nsuo ne samina da biara.","Please wash your hands with water and soap daily."',
  'RAD-03,radio,"Osuo bɛtɔ anwummerɛ yi, enti fa wo kyiniiɛ kɔ adwuma.","Rain will fall this evening, so take your umbrella to work."',
  'AGR-04,agri,"Kuayɛfoɔ, mframa pa reba, momfa nsuo ngu mo afuo mu.","Farmers, good weather is coming, irrigate your crops."',
  'TRN-05,transit,"Bɔs a ɛrekɔ Kumasi no bɛtu anɔpa nnɔnwɔtwe pɛpɛɛpɛ.","The bus to Kumasi will depart at eight in the morning sharp."',
].join("\n");

export const PRACTICAL_JSON_SAMPLE = JSON.stringify(
  [
    { id: "ANN-01", akan: "Atiefo, monhwɛ yiye wɔ kwan so nnɛ anɔpa." },
    { id: "ANN-02", akan: "Dwa kɛse no bɛbue anɔpa nnɔnsia." },
    { id: "ANN-03", akan: "Yɛma mo nyinaa akwaaba bio." },
  ],
  null,
  2,
);

export const WILD_PROBES = Object.freeze([
  {
    id: "diacritic-strip",
    title: "Diacritic Strip (ɛ→e / ɔ→o)",
    sub: "Open vs close mid vowels",
    textA: "Mepa wo kyɛw, kɔ tɔ brɔde ne nkosua wɔ dwa so nnɛ.",
    textB: "Mepa wo kyew, ko to brode ne nkosua wo dwa so nne.",
    note:
      "Akan distinguishes ɛ/e and ɔ/o lexically. Both sets exist in the 30-char vocab, so stripping shifts acoustic vowel formants rather than dropping characters.",
  },
  {
    id: "loanwords",
    title: "English Loanwords (OOV c/j/q/v/x/z)",
    sub: "Dropped non-Akan letters",
    textA: "Kɔmputa ne fɔn dwumadie yɛ adwuma yiye wɔ wo nsam.",
    textB: "Computer, browser, video, quiz ne taxi yɛ adwuma offline.",
    note:
      "The 30-symbol Akan vocab lacks c, j, q, v, x, z — those letters are silently dropped by VitsTokenizer while Akan spellings (kɔmputa, fɔn) stay 100% intact.",
  },
  {
    id: "numerals",
    title: "Arabic Digits vs Akan Words",
    sub: "2 & 3 kept, 0/1/4–9 dropped!",
    textA: "Nnipa ahanan aduonum bɛba Ghana afe mpem mmienu ne aduonu nsia.",
    textB: "Nnipa 450 bɛba Ghana afe 2026.",
    note:
      "Inspect vocab.json closely: '2' (id 23) and '3' (id 7) exist in the Akan corpus vocab, whereas 0, 1, 4, 5, 6, 7, 8, 9 are OOV and dropped!",
  },
  {
    id: "punctuation",
    title: "Punctuation Pause Timing",
    sub: "Dropped .,!?;: vs space boundaries",
    textA: "Bra ntɛm kɔ fie na da anɔpa.",
    textB: "Bra! Bra... Kɔ fie? Daabi, twɛn!",
    note:
      "Standard punctuation (.,!?;:) is absent from the 30-symbol vocab. Only space (id 8), hyphen (-), underscore (_), and apostrophe (' / ʼ) survive.",
  },
  {
    id: "reduplication",
    title: "Reduplicated Emphasis",
    sub: "Tonal & rhythmic repetition",
    textA: "Kɛse yɛ fɛ, nanso ntɛm yɛ ade pa.",
    textB: "Kɛse kɛse pa ara, ntɛm ntɛm, fɛfɛɛfɛ!",
    note:
      "Akan uses full and partial reduplication for intensity. Compare duration scaling and stochastic envelope across repeated syllables.",
  },
  {
    id: "all-oov",
    title: "All-OOV Symbol Handling",
    sub: "Spaces kept vs 0-token guard",
    textA: "Akwaaba Ghana!",
    textB: "456 789 !?!",
    note:
      "Even when every digit and punctuation mark is dropped, remaining spaces (id 8) still form [0, 8, 0, ...] tokens — whereas inputs with zero vocab symbols are cleanly rejected.",
  },
]);

export const MULTIMODAL_PRESETS = Object.freeze([
  {
    probeId: "VAD-01",
    id: "vad-greeting",
    title: "Akwaaba Broadcast Intro",
    sub: "Balanced speech + clause pause",
    text: "Akwaaba! Me ma wo akye. Nnɛ yɛrebɛka Twi kasa wɔ wo browser mu.",
  },
  {
    probeId: "VAD-02",
    id: "vad-health",
    title: "Clinic Water Advisory",
    sub: "Clear multi-phrase spacing",
    text: "Mepa wo kyɛw, noa wo nsuo ansa na woanom na woanya apɔmuden.",
  },
  {
    probeId: "VAD-03",
    id: "vad-proverb",
    title: "Akan Proverb Cadence",
    sub: "Short rhythmically dense utterance",
    text: "Ɔba nyansafo yɛbu no bɛ, yɛnka no asɛm.",
  },
  {
    probeId: "VAD-04",
    id: "vad-weather",
    title: "Kumasi Rain Warning",
    sub: "Longer weather bulletin",
    text: "Osuo kɛse bɛtɔ nnɛ anwummerɛ wɔ Kumasi ne Nkran, enti obiara nhwɛ yiye.",
  },
  {
    probeId: "VAD-05",
    id: "vad-single",
    title: "Short Single Phrase",
    sub: "Minimal duration boundary check",
    text: "Yɛda mo ase pa ara.",
  },
]);
