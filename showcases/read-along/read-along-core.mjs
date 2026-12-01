// Read-Along & Karaoke TTS Studio — Pure Deterministic Core (zero DOM, zero CDN imports)
// Grounded in verified Hugging Face metadata and Stage 0 headless Chrome probes:
//   Engine 1: onnx-community/phonon-31m-en-ONNX (Apache-2.0, commit f0f522a750bf515227cb478abb97b2ffca7e6d8c)
//             31M streaming Mimi neural codec TTS via isolated Transformers.js 4.3.2 in worker-phonon.js.
//             WebGPU q4f16 = 35.0 MB (0.29x RTF), CPU WASM int8 = 64.4 MB (0.29x RTF), CPU WASM q4 = 51.7 MB (0.79x RTF).
//   Engine 2: onnx-community/Kokoro-82M-v1.0-ONNX-timestamped (Apache-2.0, commit dd4401a9add81ac692d20e240d22ec9dda82cc29)
//             82M StyleTTS2 via kokoro-js 1.2.1 in worker-kokoro.js, CPU WASM q8 = 92.9 MB,
//             exposing native ONNX outputs ["waveform", "durations"] (~600 samples / 25 ms per duration frame).

export const SAMPLE_RATE = 24000;
export const MAX_UPLOAD_BYTES = 262_144; // 256 KB safe text/markdown/json cap
export const MAX_PASSAGE_CHARS = 8_000;
export const DEFAULT_SENTENCE_GAP_SEC = 0.22;
export const DEFAULT_SPEED = 1.0;
export const MIN_SPEED = 0.75;
export const MAX_SPEED = 1.5;

export const PHONON_MODEL_ID = "onnx-community/phonon-31m-en-ONNX";
export const PHONON_REVISION = "f0f522a750bf515227cb478abb97b2ffca7e6d8c";
export const PHONON_LICENSE = "Apache-2.0";
export const PHONON_RUNTIME = "Transformers.js 4.3.2 (worker-local)";
export const PHONON_WEBGPU_SIZE_MB = 35.0; // model_q4f16 (21.67 MB) + mimi_decoder_q4f16 (12.93 MB) + tokenizer (0.17 MB) + voice (0.26 MB)
export const PHONON_WASM_INT8_SIZE_MB = 64.4; // model_int8 (39.09 MB) + mimi_decoder_int8 (24.89 MB) + tokenizer (0.17 MB) + voice (0.26 MB)
export const PHONON_WASM_Q4_SIZE_MB = 51.7; // model_q4 (28.71 MB) + mimi_decoder_q4 (22.57 MB) + tokenizer (0.17 MB) + voice (0.26 MB)

export const KOKORO_TS_MODEL_ID = "onnx-community/Kokoro-82M-v1.0-ONNX-timestamped";
export const KOKORO_TS_REVISION = "dd4401a9add81ac692d20e240d22ec9dda82cc29";
export const KOKORO_TS_LICENSE = "Apache-2.0";
export const KOKORO_TS_RUNTIME = "kokoro-js 1.2.1 (WASM q8)";
export const KOKORO_TS_DTYPE = "q8";
export const KOKORO_TS_SIZE_MB = 92.9; // model_quantized.onnx (92.36 MB) + voice .bin (0.52 MB) + tokenizer/config

export const COMBINED_WEBGPU_PACK_MB = Number((PHONON_WEBGPU_SIZE_MB + KOKORO_TS_SIZE_MB).toFixed(1));
export const COMBINED_WASM_PACK_MB = Number((PHONON_WASM_INT8_SIZE_MB + KOKORO_TS_SIZE_MB).toFixed(1));

// Curated subset of verified voices from gradium/phonon-voices (Apache-2.0, 102 total in voices/voices.jsonl)
export const PHONON_VOICES = Object.freeze([
  Object.freeze({
    id: "LMDIYE0Oa377Qh6Z",
    name: "Easton",
    locale: "en-us",
    accent: "US English",
    gender: "Male",
    description: "Punchy and close in, with crisp consonant attack and lively lift across each line.",
  }),
  Object.freeze({
    id: "4SZHfMpw-p46Ywgs",
    name: "Harper",
    locale: "en-us",
    accent: "US English",
    gender: "Female",
    description: "Modern, confident, and friendly American voice well suited to technical explainers.",
  }),
  Object.freeze({
    id: "NIWIOv5vTi5eRMj8",
    name: "Juniper",
    locale: "en-us",
    accent: "US English",
    gender: "Female",
    description: "Cheerful presence with warm resonance that settles smoothly into long-form narrative.",
  }),
  Object.freeze({
    id: "bXwrkHhURL1VFJdG",
    name: "Hadley",
    locale: "en-us",
    accent: "US English",
    gender: "Female",
    description: "Settled, even-toned, and genuinely kind with crisp consonant intelligibility.",
  }),
  Object.freeze({
    id: "d9XCyhjo4JhkHF1d",
    name: "Miles",
    locale: "en-us",
    accent: "US English",
    gender: "Male",
    description: "Resonant and decisive with natural dynamic range across explanatory and story prose.",
  }),
  Object.freeze({
    id: "qIxlZ7Ei8KvWlyQH",
    name: "Preston",
    locale: "en-us",
    accent: "US English",
    gender: "Male",
    description: "Trim, focused delivery with steady pacing ideal for legal and policy text.",
  }),
  Object.freeze({
    id: "NbpkqMVS3CJeq2j8",
    name: "Zoey",
    locale: "en-us",
    accent: "US English",
    gender: "Female",
    description: "Upbeat, expressive American voice with crisp tempo for interactive study passages.",
  }),
  Object.freeze({
    id: "6PWnV0Nq4wu7RVBT",
    name: "Maeve",
    locale: "en-gb",
    accent: "UK English",
    gender: "Female",
    description: "Sparky, attentive British English voice with clean diction.",
  }),
  Object.freeze({
    id: "X6NceqF285Gr04gb",
    name: "Alfie",
    locale: "en-gb",
    accent: "UK English",
    gender: "Male",
    description: "Forward British voice with sharp consonant articulation and clear phrasing.",
  }),
  Object.freeze({
    id: "YyKcxPG7iIgS3jsK",
    name: "Hugh",
    locale: "en-gb",
    accent: "UK English",
    gender: "Male",
    description: "Soft, close, and airy British narration suited to quiet micro-fiction.",
  }),
  Object.freeze({
    id: "uem82D50GRv2Dwma",
    name: "Pippa",
    locale: "en-gb",
    accent: "UK English",
    gender: "Female",
    description: "Confident, upbeat British English voice with warm editorial clarity.",
  }),
  Object.freeze({
    id: "JOW0vchyswkQUMDS",
    name: "Spencer",
    locale: "en-gb",
    accent: "UK English",
    gender: "Male",
    description: "Light, patient British delivery that gives dense clauses room to breathe.",
  }),
]);

// Curated verified voices shipped in onnx-community/Kokoro-82M-v1.0-ONNX-timestamped
export const KOKORO_VOICES = Object.freeze([
  Object.freeze({
    id: "af_heart",
    name: "Heart",
    locale: "en-us",
    accent: "US English",
    gender: "Female",
    grade: "A",
    description: "Kokoro flagship voice (Grade A) — warm, natural prosody with crisp phoneme timing.",
  }),
  Object.freeze({
    id: "af_bella",
    name: "Bella",
    locale: "en-us",
    accent: "US English",
    gender: "Female",
    grade: "A-",
    description: "Expressive American narration (Grade A-) with smooth sentence cadence.",
  }),
  Object.freeze({
    id: "af_nicole",
    name: "Nicole",
    locale: "en-us",
    accent: "US English",
    gender: "Female",
    grade: "B-",
    description: "Close-mic studio tone well suited to quiet read-along study sessions.",
  }),
  Object.freeze({
    id: "af_sarah",
    name: "Sarah",
    locale: "en-us",
    accent: "US English",
    gender: "Female",
    grade: "C+",
    description: "Clear, neutral American voice for technical documentation and notes.",
  }),
  Object.freeze({
    id: "am_michael",
    name: "Michael",
    locale: "en-us",
    accent: "US English",
    gender: "Male",
    grade: "C+",
    description: "Steady mid-range American baritone for explainers and contract review.",
  }),
  Object.freeze({
    id: "am_fenrir",
    name: "Fenrir",
    locale: "en-us",
    accent: "US English",
    gender: "Male",
    grade: "C+",
    description: "Grounded American storyteller timbre with strong consonant presence.",
  }),
  Object.freeze({
    id: "bf_emma",
    name: "Emma",
    locale: "en-gb",
    accent: "UK English",
    gender: "Female",
    grade: "B-",
    description: "Crisp British English voice (Grade B-) for essays and editorial prose.",
  }),
  Object.freeze({
    id: "bm_george",
    name: "George",
    locale: "en-gb",
    accent: "UK English",
    gender: "Male",
    grade: "C",
    description: "Measured British reading voice ideal for structured legal and reference text.",
  }),
]);

export const PASSAGE_PRESETS = Object.freeze([
  Object.freeze({
    id: "technical-explainer",
    label: "Technical Explainer",
    kicker: "SYSTEMS ARCHITECTURE · 01",
    title: "How Browser Neural Codecs Stream Speech",
    subtitle: "Mimi codec & highlights",
    recommendedPhononVoice: "LMDIYE0Oa377Qh6Z",
    recommendedKokoroVoice: "af_heart",
    recommendedRuler: false,
    recommendedDyslexia: false,
    recommendedBionic: false,
    text:
      "Modern browser speech models no longer wait for a remote cloud server. Phonon compresses vocal acoustics into thirty-two compact latent dimensions at twelve frames per second, then decodes crisp twenty-four kilohertz audio right inside a local Web Worker.\n\nMeanwhile, the CSS Custom Highlight API paints every active word straight onto live text ranges without mutating the document tree. Click any word on this sheet to scrub the audio playhead directly to that timestamp.",
  }),
  Object.freeze({
    id: "micro-fiction",
    label: "Micro-Fiction",
    kicker: "SHORT FICTION · 02",
    title: "The Watchmaker's Meridian",
    subtitle: "Literary cadence",
    recommendedPhononVoice: "YyKcxPG7iIgS3jsK",
    recommendedKokoroVoice: "af_bella",
    recommendedRuler: true,
    recommendedDyslexia: false,
    recommendedBionic: false,
    text:
      "Every autumn before the harbor fog rolled in, Clara wound the brass meridian clock behind the counter. Its pendulum swung with a patient metallic hush that outlasted every ferry horn on the pier.\n\nTonight a stranger laid a salt-stained pocket chronometer beside her loupe. Inside the hinged case, someone had engraved a single latitude line and left the minute hand frozen twelve seconds past midnight.",
  }),
  Object.freeze({
    id: "legal-terms",
    label: "Legal Terms",
    kicker: "LICENSE CLAUSE · 03",
    title: "Plain-Language Open Source Grant",
    subtitle: "Clause pacing",
    recommendedPhononVoice: "qIxlZ7Ei8KvWlyQH",
    recommendedKokoroVoice: "bm_george",
    recommendedRuler: true,
    recommendedDyslexia: false,
    recommendedBionic: false,
    text:
      "Subject to the terms and conditions of this license, each contributor hereby grants you a perpetual, worldwide, non-exclusive, royalty-free copyright license to reproduce, prepare derivative works of, publicly display, and distribute the work in source or object form.\n\nYou may redistribute modified copies provided that you retain all original copyright notices, include a readable copy of this license, and mark any changed files with clear modification notes.",
  }),
  Object.freeze({
    id: "bionic-study",
    label: "Bionic Study Passage",
    kicker: "READING SCIENCE · 04",
    title: "Working Memory & Auditory Anchoring",
    subtitle: "Ruler & spacing",
    recommendedPhononVoice: "4SZHfMpw-p46Ywgs",
    recommendedKokoroVoice: "af_nicole",
    recommendedRuler: true,
    recommendedDyslexia: true,
    recommendedBionic: true,
    text:
      "Dual-channel reading pairs visual word tracking with synchronized spoken prosody. When your eyes follow a steady highlight sweep while your ears hear natural phrasing, cognitive load drops on dense technical vocabulary.\n\nGenerous letter spacing, wider line rhythm, and a movable reading ruler reduce visual crowding across adjacent rows. Adjust the playback speed slider or click any tricky term to replay it immediately at your own pace.",
  }),
]);

export function clamp(value, min, max) {
  const n = Number(value);
  if (!Number.isFinite(n)) return min;
  return Math.min(max, Math.max(min, n));
}

export function getPassagePreset(id) {
  const key = String(id || "").trim().toLowerCase();
  return PASSAGE_PRESETS.find((p) => p.id === key) || PASSAGE_PRESETS[0];
}

export function getVoiceById(engine, id) {
  const list = engine === "kokoro" ? KOKORO_VOICES : PHONON_VOICES;
  const key = String(id || "").trim();
  return list.find((v) => v.id === key) || list[0];
}

// ── Document Cleaning, Normalization & Exact Offset Tokenization ────────────

export function normalizePassageText(rawText) {
  let s = String(rawText ?? "");
  s = s.replace(/\r\n?/g, "\n").replace(/\u00a0/g, " ");
  // Trim trailing whitespace per line and collapse 3+ blank lines into paragraph breaks
  s = s
    .split("\n")
    .map((line) => line.replace(/[ \t]+/g, " ").trim())
    .join("\n")
    .replace(/\n{3,}/g, "\n\n")
    .trim();
  if (s.length > MAX_PASSAGE_CHARS) {
    s = s.slice(0, MAX_PASSAGE_CHARS).trim();
  }
  return s;
}

/**
 * Deterministically parse uploaded .txt, .md, .markdown, or .json files with zero innerHTML.
 */
export function parseUploadedDocument(rawText, filename = "passage.txt") {
  const raw = String(rawText ?? "");
  const lower = String(filename || "").toLowerCase();

  if (lower.endsWith(".json")) {
    try {
      const parsed = JSON.parse(raw);
      if (typeof parsed === "string") return normalizePassageText(parsed);
      if (Array.isArray(parsed)) {
        const lines = parsed
          .map((item) => (typeof item === "string" ? item : item?.text || item?.content || ""))
          .filter(Boolean);
        if (lines.length) return normalizePassageText(lines.join("\n\n"));
      }
      if (parsed && typeof parsed === "object") {
        if (typeof parsed.text === "string") return normalizePassageText(parsed.text);
        if (typeof parsed.content === "string") return normalizePassageText(parsed.content);
        if (Array.isArray(parsed.paragraphs)) {
          return normalizePassageText(parsed.paragraphs.map(String).join("\n\n"));
        }
        if (Array.isArray(parsed.words)) {
          return normalizePassageText(parsed.words.map((w) => w?.text || "").filter(Boolean).join(" "));
        }
      }
    } catch {
      // Fall through to plain text normalization
    }
  }

  let s = raw.replace(/\r\n?/g, "\n");
  // Strip YAML frontmatter if present at top of Markdown
  if (s.startsWith("---\n")) {
    const endIdx = s.indexOf("\n---\n", 4);
    if (endIdx !== -1 && endIdx < 2000) {
      s = s.slice(endIdx + 5);
    }
  }
  if (lower.endsWith(".md") || lower.endsWith(".markdown")) {
    // Strip fenced code blocks (keep readable prose), heading hashes, link URLs, bold/italic markers
    s = s
      .replace(/```[\s\S]*?```/g, "")
      .replace(/^#{1,6}\s+/gm, "")
      .replace(/!\[([^\]]*)\]\([^)]+\)/g, "$1")
      .replace(/\[([^\]]+)\]\([^)]+\)/g, "$1")
      .replace(/[*_`~]+/g, "")
      .replace(/^>\s?/gm, "");
  }
  return normalizePassageText(s);
}

const ABBREVIATIONS = new Set([
  "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "mt", "vs", "etc",
  "fig", "no", "vol", "rev", "jan", "feb", "mar", "apr", "jun", "jul",
  "aug", "sep", "sept", "oct", "nov", "dec", "inc", "ltd", "co", "corp",
]);

function isAbbreviationBeforeDot(text, dotIdx) {
  let start = dotIdx - 1;
  while (start >= 0 && /[A-Za-z]/.test(text[start])) start--;
  const word = text.slice(start + 1, dotIdx).toLowerCase();
  if (!word) return false;
  if (word.length === 1) return true; // initials like U.S. or J.
  return ABBREVIATIONS.has(word);
}

/**
 * Split a normalized document into paragraphs, sentence chunks (capped for responsive streaming),
 * and exact word tokens carrying character offsets inside each paragraph's plain text node.
 */
export function tokenizeDocument(rawText, maxWordsPerChunk = 28) {
  const normalized = normalizePassageText(rawText);
  if (!normalized) {
    return { text: "", paragraphs: [], sentences: [], words: [] };
  }

  const rawParagraphs = normalized.split(/\n\n+/).map((p) => p.replace(/\n+/g, " ").replace(/\s+/g, " ").trim()).filter(Boolean);
  const paragraphs = [];
  const sentences = [];
  const words = [];

  for (let pIdx = 0; pIdx < rawParagraphs.length; pIdx++) {
    const pText = rawParagraphs[pIdx];
    const pWordStart = words.length;
    const pSentenceStart = sentences.length;

    // Step 1: split paragraph into natural sentences with exact [start, end] offsets
    const rawSents = [];
    let segStart = 0;
    for (let i = 0; i < pText.length; i++) {
      const ch = pText[i];
      if (ch === "." || ch === "!" || ch === "?") {
        // Avoid splitting decimal numbers like 3.14 or known abbreviations like Dr.
        if (ch === ".") {
          if (i > 0 && /\d/.test(pText[i - 1]) && i + 1 < pText.length && /\d/.test(pText[i + 1])) continue;
          if (isAbbreviationBeforeDot(pText, i)) continue;
        }
        let end = i + 1;
        while (end < pText.length && /[.!?"'”’)\]]/.test(pText[end])) end++;
        if (end >= pText.length || /\s/.test(pText[end])) {
          const piece = pText.slice(segStart, end).trim();
          if (piece) {
            const lead = pText.indexOf(piece, segStart);
            rawSents.push({ start: lead, end: lead + piece.length, text: piece });
          }
          segStart = end;
          while (segStart < pText.length && /\s/.test(pText[segStart])) segStart++;
          i = Math.max(i, segStart - 1);
        }
      }
    }
    if (segStart < pText.length) {
      const tail = pText.slice(segStart).trim();
      if (tail) {
        const lead = pText.indexOf(tail, segStart);
        rawSents.push({ start: lead, end: lead + tail.length, text: tail });
      }
    }

    // Step 2: further split very long sentences on clause boundaries so streaming chunks stay snappy
    const chunkedSents = [];
    for (const s of rawSents) {
      const sWordMatches = [...s.text.matchAll(/\S+/g)];
      if (sWordMatches.length <= maxWordsPerChunk) {
        chunkedSents.push(s);
        continue;
      }
      let sliceIdx = 0;
      while (sliceIdx < sWordMatches.length) {
        let cut = Math.min(sliceIdx + maxWordsPerChunk, sWordMatches.length);
        if (cut < sWordMatches.length) {
          // Prefer cutting right after a comma, semicolon, colon, or em-dash near the budget
          let bestClause = -1;
          for (let j = cut - 1; j >= sliceIdx + Math.floor(maxWordsPerChunk * 0.45); j--) {
            if (/[,;:—–]$/.test(sWordMatches[j][0])) {
              bestClause = j + 1;
              break;
            }
          }
          if (bestClause !== -1) cut = bestClause;
        }
        const firstM = sWordMatches[sliceIdx];
        const lastM = sWordMatches[cut - 1];
        const subStart = s.start + firstM.index;
        const subEnd = s.start + lastM.index + lastM[0].length;
        chunkedSents.push({
          start: subStart,
          end: subEnd,
          text: pText.slice(subStart, subEnd),
        });
        sliceIdx = cut;
      }
    }

    // Step 3: build indexed sentence and word records with exact paragraph char offsets
    for (const s of chunkedSents) {
      const sentenceIndex = sentences.length;
      const sWordStart = words.length;
      for (const m of s.text.matchAll(/\S+/g)) {
        const rawTok = m[0];
        const charStart = s.start + m.index;
        const charEnd = charStart + rawTok.length;
        // Identify core alphanumeric span for crisp bionic-reading prefix calculation
        const coreMatch = rawTok.match(/[A-Za-z0-9][A-Za-z0-9'’-]*/);
        const coreStart = coreMatch ? charStart + coreMatch.index : charStart;
        const coreLen = coreMatch ? coreMatch[0].length : rawTok.length;
        const bionicLen = coreLen <= 1 ? coreLen : coreLen <= 3 ? 1 : Math.ceil(coreLen * 0.45);

        words.push({
          wordIndex: words.length,
          paragraphIndex: pIdx,
          sentenceIndex,
          text: rawTok,
          charStart,
          charEnd,
          bionicStart: coreStart,
          bionicEnd: Math.min(charEnd, coreStart + bionicLen),
          startSec: null,
          endSec: null,
          ipa: "",
          alignmentSource: null,
        });
      }
      sentences.push({
        sentenceIndex,
        paragraphIndex: pIdx,
        text: s.text,
        charStart: s.start,
        charEnd: s.end,
        wordStart: sWordStart,
        wordEnd: words.length,
        startSec: null,
        endSec: null,
      });
    }

    paragraphs.push({
      paragraphIndex: pIdx,
      text: pText,
      wordStart: pWordStart,
      wordEnd: words.length,
      sentenceStart: pSentenceStart,
      sentenceEnd: sentences.length,
    });
  }

  return {
    text: rawParagraphs.join("\n\n"),
    paragraphs,
    sentences,
    words,
  };
}

// ── Syllable & Phonetic Weight Estimator (for Acoustic Alignment & Fallback) ─

export function estimateWordSyllables(rawWord) {
  const clean = String(rawWord || "")
    .toLowerCase()
    .replace(/[^a-z0-9'-]/g, "");
  if (!clean) return 1;
  // Numbers spoken aloud carry ~1.3 syllables per digit
  if (/^\d+$/.test(clean)) return Math.max(1, Math.round(clean.length * 1.35));
  const parts = clean.split(/[-']+/).filter(Boolean);
  let total = 0;
  for (const part of parts) {
    if (part.length <= 3) {
      total += 1;
      continue;
    }
    let w = part.replace(/(?:[^laeiouy]es|ed|[^laeiouy]e)$/, "").replace(/^y/, "");
    const groups = w.match(/[aeiouy]{1,2}/g);
    total += Math.max(1, groups ? groups.length : 1);
  }
  return Math.max(1, total);
}

function punctuationPauseWeight(rawWord) {
  if (/[.!?]["'”’)\]]*$/.test(rawWord)) return 0.9;
  if (/[;:]["'”’)\]]*$/.test(rawWord)) return 0.65;
  if (/[,—–]["'”’)\]]*$/.test(rawWord)) return 0.45;
  return 0;
}

// ── Engine 1 Alignment: Phonon-31M Acoustic Envelope + Syllable Alignment ───

/**
 * Compute short-time RMS energy envelope in 10 ms frames from real 24 kHz mono PCM.
 */
export function computeEnergyEnvelope(pcm, sampleRate = SAMPLE_RATE, hopMs = 10) {
  const hop = Math.max(1, Math.round((sampleRate * hopMs) / 1000));
  if (!pcm || pcm.length === 0) return { frames: new Float32Array(0), hopSec: hop / sampleRate, peakRms: 0 };
  const nFrames = Math.max(1, Math.ceil(pcm.length / hop));
  const frames = new Float32Array(nFrames);
  let peakRms = 0;
  for (let f = 0; f < nFrames; f++) {
    const start = f * hop;
    const end = Math.min(pcm.length, start + hop);
    let sumSq = 0;
    for (let i = start; i < end; i++) {
      const v = pcm[i];
      if (Number.isFinite(v)) sumSq += v * v;
    }
    const rms = Math.sqrt(sumSq / Math.max(1, end - start));
    frames[f] = rms;
    if (rms > peakRms) peakRms = rms;
  }
  return { frames, hopSec: hop / sampleRate, peakRms };
}

/**
 * Align a sentence chunk's words onto Phonon's real synthesized 24 kHz audio waveform:
 * 1. Measures true speech onset/offset from the 10 ms RMS energy envelope (trimming leading/trailing silence).
 * 2. Allocates duration across words by syllable + character + punctuation pause weight.
 * 3. Snaps internal word boundaries toward local energy valleys within +-60 ms when audible pauses exist.
 */
export function alignPhononAcousticToWords(chunkWords, pcm, sampleRate = SAMPLE_RATE, chunkStartSec = 0) {
  const durSec = pcm && pcm.length ? pcm.length / sampleRate : 0;
  if (!chunkWords || chunkWords.length === 0) return [];
  if (durSec <= 0) {
    return chunkWords.map((w) => ({
      ...w,
      startSec: chunkStartSec,
      endSec: chunkStartSec,
      alignmentSource: "phonon-acoustic-envelope",
    }));
  }

  const { frames, hopSec, peakRms } = computeEnergyEnvelope(pcm, sampleRate, 10);
  const floor = Math.max(0.004, peakRms * 0.08);
  let firstSpeech = 0;
  let lastSpeech = Math.max(0, frames.length - 1);
  while (firstSpeech < frames.length - 1 && frames[firstSpeech] < floor) firstSpeech++;
  while (lastSpeech > firstSpeech && frames[lastSpeech] < floor) lastSpeech--;

  const speechStart = clamp(firstSpeech * hopSec, 0, durSec * 0.35);
  const speechEnd = clamp((lastSpeech + 1) * hopSec, Math.min(durSec, speechStart + 0.08), durSec);
  const activeSpan = Math.max(0.04, speechEnd - speechStart);

  const weights = chunkWords.map((w, idx) => {
    const syl = estimateWordSyllables(w.text);
    const charBonus = Math.min(2.2, w.text.replace(/[^A-Za-z0-9]/g, "").length * 0.14);
    const pause = idx < chunkWords.length - 1 ? punctuationPauseWeight(w.text) : 0;
    return Math.max(0.45, syl * 0.92 + charBonus + pause);
  });
  const totalWeight = weights.reduce((a, b) => a + b, 0) || 1;

  // Build cumulative target boundaries, then gently refine internal splits to nearest energy valley (+-60ms)
  const bounds = [speechStart];
  let acc = 0;
  for (let i = 0; i < chunkWords.length - 1; i++) {
    acc += weights[i];
    const targetSec = speechStart + (acc / totalWeight) * activeSpan;
    const minSec = bounds[i] + 0.035;
    const maxSec = speechEnd - 0.035 * (chunkWords.length - 1 - i);
    let snapped = clamp(targetSec, minSec, Math.max(minSec, maxSec));

    if (frames.length > 4 && peakRms > 0.008) {
      const centerIdx = Math.round(snapped / hopSec);
      const radius = Math.min(6, Math.floor((maxSec - minSec) / (2 * hopSec)));
      if (radius >= 1) {
        let bestIdx = centerIdx;
        let bestScore = Infinity;
        for (let k = Math.max(0, centerIdx - radius); k <= Math.min(frames.length - 1, centerIdx + radius); k++) {
          // Mild quadratic distance prior keeps snapped boundary faithful to phonetic timing
          const distPenalty = Math.abs(k - centerIdx) * 0.018 * peakRms;
          const score = frames[k] + distPenalty;
          if (score < bestScore) {
            bestScore = score;
            bestIdx = k;
          }
        }
        const candSec = bestIdx * hopSec;
        if (candSec >= minSec && candSec <= maxSec) snapped = candSec;
      }
    }
    bounds.push(snapped);
  }
  bounds.push(speechEnd);

  return chunkWords.map((w, i) => ({
    ...w,
    startSec: Number((chunkStartSec + bounds[i]).toFixed(3)),
    endSec: Number((chunkStartSec + bounds[i + 1]).toFixed(3)),
    syllables: estimateWordSyllables(w.text),
    alignmentSource: "phonon-acoustic-envelope",
  }));
}

// ── Engine 2 Alignment: Kokoro-82M-Timestamped Native Neural Durations ──────

/**
 * Group Kokoro-82M-v1.0-ONNX-timestamped native per-token `durations` into spoken IPA word groups.
 * Token ID 0 is pad ($), space (" ") separates spoken words. Trailing punctuation inherits cleanly.
 */
export function groupKokoroTokenDurations(inputIds, durations, tokenLabels, chunkStartSec = 0, chunkDurSec = 0) {
  const n = Math.min(inputIds?.length || 0, durations?.length || 0);
  if (n === 0 || chunkDurSec <= 0) return [];

  let totalFrames = 0;
  for (let i = 0; i < n; i++) {
    const d = Number(durations[i]);
    if (Number.isFinite(d) && d > 0) totalFrames += d;
  }
  if (totalFrames <= 0) return [];

  const groups = [];
  let cur = null;
  let frameCursor = 0;

  for (let i = 0; i < n; i++) {
    const id = Number(inputIds[i]);
    const dur = Math.max(0, Number(durations[i]) || 0);
    const tok = String(tokenLabels?.[i] ?? "");
    const isPadOrSpace = id === 0 || tok === "$" || tok === "" || /^\s+$/.test(tok);

    if (isPadOrSpace) {
      if (cur && cur.ipa.length > 0) {
        groups.push(cur);
        cur = null;
      }
      frameCursor += dur;
      continue;
    }

    // Standalone punctuation tokens attach to the previous group if present
    if (/^[;:,.!?—…"«»“”(){}\[\]]+$/.test(tok) && !cur && groups.length > 0) {
      const prev = groups[groups.length - 1];
      prev.ipa += tok;
      prev.endFrame = frameCursor + dur;
      prev.frames += dur;
      frameCursor += dur;
      continue;
    }

    if (!cur) {
      cur = { ipa: tok, startFrame: frameCursor, endFrame: frameCursor + dur, frames: dur };
    } else {
      cur.ipa += tok;
      cur.endFrame = frameCursor + dur;
      cur.frames += dur;
    }
    frameCursor += dur;
  }
  if (cur && cur.ipa.length > 0) groups.push(cur);

  return groups.map((g) => ({
    ipa: g.ipa,
    frames: Number(g.frames.toFixed(2)),
    startSec: Number((chunkStartSec + (g.startFrame / totalFrames) * chunkDurSec).toFixed(3)),
    endSec: Number((chunkStartSec + (g.endFrame / totalFrames) * chunkDurSec).toFixed(3)),
  }));
}

/**
 * Align Kokoro-82M-timestamped native neural IPA word-group timings onto source words.
 * Uses exact 1-to-1 alignment when spoken IPA groups match word count (the common case),
 * and monotonic syllable-weighted alignment when numbers/abbreviations expand to multiple spoken tokens.
 */
export function alignKokoroDurationsToWords(
  chunkWords,
  { inputIds, durations, tokenLabels, chunkStartSec = 0, chunkDurSec = 0 },
) {
  if (!chunkWords || chunkWords.length === 0) return [];
  const groups = groupKokoroTokenDurations(inputIds, durations, tokenLabels, chunkStartSec, chunkDurSec);

  if (groups.length === 0) {
    // Graceful fallback if an empty/punctuation-only chunk returned 0 active phoneme groups
    const step = chunkDurSec / chunkWords.length;
    return chunkWords.map((w, i) => ({
      ...w,
      startSec: Number((chunkStartSec + i * step).toFixed(3)),
      endSec: Number((chunkStartSec + (i + 1) * step).toFixed(3)),
      ipa: "",
      alignmentSource: "kokoro-neural-durations",
    }));
  }

  // Exact 1-to-1 neural phoneme word mapping
  if (groups.length === chunkWords.length) {
    return chunkWords.map((w, i) => ({
      ...w,
      startSec: groups[i].startSec,
      endSec: Math.max(groups[i].startSec + 0.02, groups[i].endSec),
      ipa: groups[i].ipa,
      frames: groups[i].frames,
      alignmentSource: "kokoro-neural-durations",
    }));
  }

  // Monotonic span mapping when numbers/acronyms expand (e.g. "24" -> "twenty four") or merge
  const firstStart = groups[0].startSec;
  const lastEnd = groups[groups.length - 1].endSec;
  const weights = chunkWords.map((w) => Math.max(0.5, estimateWordSyllables(w.text)));
  const totalWeight = weights.reduce((a, b) => a + b, 0) || 1;
  const totalSpan = Math.max(0.04, lastEnd - firstStart);

  // Build cumulative group boundaries so words snap onto real neural group edges when groups > words
  if (groups.length > chunkWords.length) {
    const out = [];
    let gCursor = 0;
    let remWeight = totalWeight;
    for (let i = 0; i < chunkWords.length; i++) {
      const remWords = chunkWords.length - i;
      const remGroups = groups.length - gCursor;
      let take = 1;
      if (i === chunkWords.length - 1) {
        take = remGroups;
      } else {
        const ideal = Math.round((weights[i] / Math.max(0.01, remWeight)) * remGroups);
        take = clamp(ideal, 1, Math.max(1, remGroups - (remWords - 1)));
      }
      const slice = groups.slice(gCursor, gCursor + take);
      gCursor += take;
      remWeight -= weights[i];
      out.push({
        ...chunkWords[i],
        startSec: slice[0].startSec,
        endSec: slice[slice.length - 1].endSec,
        ipa: slice.map((g) => g.ipa).join(" "),
        frames: Number(slice.reduce((s, g) => s + g.frames, 0).toFixed(2)),
        alignmentSource: "kokoro-neural-durations",
      });
    }
    return out;
  }

  // Fewer IPA groups than source words (e.g., hyphenated or compound words merged by espeak)
  let cursor = firstStart;
  return chunkWords.map((w, i) => {
    const segDur = (weights[i] / totalWeight) * totalSpan;
    const startSec = Number(cursor.toFixed(3));
    const endSec = Number(Math.min(lastEnd, cursor + segDur).toFixed(3));
    cursor += segDur;
    const gIdx = Math.min(groups.length - 1, Math.floor((i / chunkWords.length) * groups.length));
    return {
      ...w,
      startSec,
      endSec: Math.max(startSec + 0.02, endSec),
      ipa: groups[gIdx].ipa,
      frames: groups[gIdx].frames,
      alignmentSource: "kokoro-neural-durations",
    };
  });
}

// ── Timeline Search, Stitching, Waveform Peaks & 16-bit PCM WAV Encoder ─────

export function findWordIndexAtTime(words, timeSec) {
  if (!Array.isArray(words) || words.length === 0 || !Number.isFinite(timeSec)) return -1;
  let lo = 0;
  let hi = words.length - 1;
  let best = -1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    const w = words[mid];
    if (w.startSec == null || w.endSec == null) {
      hi = mid - 1;
      continue;
    }
    if (timeSec >= w.startSec && timeSec <= w.endSec) return mid;
    if (timeSec < w.startSec) {
      hi = mid - 1;
    } else {
      best = mid;
      lo = mid + 1;
    }
  }
  // If playback is in a tiny inter-word gap, keep the most recently spoken word active until the next starts
  if (best >= 0) {
    const next = words[best + 1];
    if (!next || next.startSec == null || timeSec < next.startSec) return best;
  }
  if (words[0]?.startSec != null && timeSec >= 0 && timeSec < words[0].startSec) return 0;
  return -1;
}

export function computeAudioStats(pcm) {
  if (!pcm || !pcm.length) return { length: 0, nan: 0, finite: false, rms: 0, peak: 0 };
  let nan = 0;
  let sumSq = 0;
  let peak = 0;
  for (let i = 0; i < pcm.length; i++) {
    const v = pcm[i];
    if (!Number.isFinite(v)) {
      nan += 1;
      continue;
    }
    sumSq += v * v;
    const a = Math.abs(v);
    if (a > peak) peak = a;
  }
  return {
    length: pcm.length,
    nan,
    finite: nan === 0 && pcm.length > 0,
    rms: Number(Math.sqrt(sumSq / pcm.length).toFixed(5)),
    peak: Number(peak.toFixed(5)),
  };
}

export function computeWaveformPeaks(pcm, bins = 120) {
  const count = Math.max(8, Math.min(512, Math.trunc(bins)));
  const out = new Float32Array(count);
  if (!pcm || pcm.length === 0) return out;
  const stride = pcm.length / count;
  for (let b = 0; b < count; b++) {
    const start = Math.floor(b * stride);
    const end = Math.min(pcm.length, Math.max(start + 1, Math.floor((b + 1) * stride)));
    let maxVal = 0;
    for (let i = start; i < end; i++) {
      const a = Math.abs(pcm[i]);
      if (Number.isFinite(a) && a > maxVal) maxVal = a;
    }
    out[b] = Math.min(1, maxVal);
  }
  return out;
}

export function stitchAudioChunks(chunks, sampleRate = SAMPLE_RATE, gapSec = DEFAULT_SENTENCE_GAP_SEC) {
  const valid = (chunks || []).filter((c) => c && c.pcm && c.pcm.length > 0);
  if (valid.length === 0) {
    return { pcm: new Float32Array(0), durationSec: 0, offsetsSec: [] };
  }
  const gapSamples = Math.max(0, Math.round(clamp(gapSec, 0, 1.0) * sampleRate));
  const totalSamples =
    valid.reduce((acc, c) => acc + c.pcm.length, 0) + gapSamples * Math.max(0, valid.length - 1);
  const pcm = new Float32Array(totalSamples);
  const offsetsSec = [];
  let cursor = 0;
  for (let i = 0; i < valid.length; i++) {
    offsetsSec.push(Number((cursor / sampleRate).toFixed(3)));
    pcm.set(valid[i].pcm, cursor);
    cursor += valid[i].pcm.length;
    if (i < valid.length - 1) cursor += gapSamples;
  }
  return {
    pcm,
    durationSec: Number((totalSamples / sampleRate).toFixed(3)),
    offsetsSec,
  };
}

export function encodeWavPcm16(samples, sampleRate = SAMPLE_RATE) {
  const n = samples ? samples.length : 0;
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
  let o = 44;
  for (let i = 0; i < n; i++) {
    const raw = Number.isFinite(samples[i]) ? samples[i] : 0;
    const s = Math.max(-1, Math.min(1, raw));
    dv.setInt16(o, s < 0 ? s * 0x8000 : s * 0x7fff, true);
    o += 2;
  }
  return buf;
}

// ── Timecodes, WebVTT Karaoke Captions & OWASP-Safe JSON Export ─────────────

export function formatTimecode(sec) {
  const s = Math.max(0, Number(sec) || 0);
  const mins = Math.floor(s / 60);
  const rem = s - mins * 60;
  return `${String(mins).padStart(2, "0")}:${rem.toFixed(1).padStart(4, "0")}`;
}

export function formatVttTimestamp(sec) {
  const totalMs = Math.max(0, Math.round((Number(sec) || 0) * 1000));
  const hrs = Math.floor(totalMs / 3_600_000);
  const mins = Math.floor((totalMs % 3_600_000) / 60_000);
  const secs = Math.floor((totalMs % 60_000) / 1000);
  const ms = totalMs % 1000;
  return `${String(hrs).padStart(2, "0")}:${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}.${String(ms).padStart(3, "0")}`;
}

/** Neutralize leading spreadsheet formula characters (=, +, -, @, tab, CR) per OWASP guidance. */
export function sanitizeReportText(value) {
  const str = String(value ?? "");
  return /^[=+\-@\t\r]/.test(str) ? `'${str}` : str;
}

/**
 * Build W3C WebVTT karaoke captions with inline <HH:MM:SS.mmm> word cue timestamps per sentence.
 */
export function buildKaraokeVtt(words, sentences) {
  const syncedWords = (words || []).filter((w) => w && w.startSec != null && w.endSec != null);
  const lines = ["WEBVTT", "Kind: captions", "Language: en", ""];
  if (syncedWords.length === 0) return `${lines.join("\n")}`;

  const bySentence = new Map();
  for (const w of syncedWords) {
    const key = w.sentenceIndex ?? 0;
    if (!bySentence.has(key)) bySentence.set(key, []);
    bySentence.get(key).push(w);
  }

  let cueNum = 1;
  const orderedKeys = [...bySentence.keys()].sort((a, b) => a - b);
  for (const sIdx of orderedKeys) {
    const group = bySentence.get(sIdx);
    const cueStart = group[0].startSec;
    const cueEnd = Math.max(cueStart + 0.05, group[group.length - 1].endSec);
    // W3C WebVTT karaoke syntax: first word starts at cueStart; subsequent words get <HH:MM:SS.mmm> inline tags
    const karaokeLine = group
      .map((w, idx) => {
        const cleanWord = String(w.text).replace(/[<>]/g, "");
        if (idx === 0) return `<c>${cleanWord}</c>`;
        return `<${formatVttTimestamp(w.startSec)}><c>${cleanWord}</c>`;
      })
      .join(" ");
    lines.push(String(cueNum));
    lines.push(`${formatVttTimestamp(cueStart)} --> ${formatVttTimestamp(cueEnd)}`);
    lines.push(karaokeLine);
    lines.push("");
    cueNum += 1;
  }

  return lines.join("\n");
}

export function buildTimestampsJson({
  title,
  presetId,
  engine,
  voice,
  speed = DEFAULT_SPEED,
  sampleRate = SAMPLE_RATE,
  durationSec = 0,
  alignmentMode = "",
  words = [],
  sentences = [],
  diagnostics = {},
}) {
  const syncedWords = words.filter((w) => w.startSec != null && w.endSec != null);
  const payload = {
    schema: "webai.read-along-timestamps.v1",
    generatedAt: new Date().toISOString(),
    passage: {
      title: sanitizeReportText(title || "Untitled Passage"),
      presetId: sanitizeReportText(presetId || "custom"),
      wordCount: words.length,
      syncedWordCount: syncedWords.length,
      sentenceCount: sentences.length,
    },
    synthesis: {
      engine: engine === "kokoro" ? "kokoro-timestamped" : "phonon-31m",
      repoId: engine === "kokoro" ? KOKORO_TS_MODEL_ID : PHONON_MODEL_ID,
      revision: engine === "kokoro" ? KOKORO_TS_REVISION : PHONON_REVISION,
      license: engine === "kokoro" ? KOKORO_TS_LICENSE : PHONON_LICENSE,
      voiceId: sanitizeReportText(voice?.id || ""),
      voiceName: sanitizeReportText(voice?.name || ""),
      playbackSpeed: Number(clamp(speed, MIN_SPEED, MAX_SPEED).toFixed(2)),
      sampleRate,
      durationSec: Number((Number(durationSec) || 0).toFixed(3)),
      alignmentMode: alignmentMode || (engine === "kokoro" ? "neural-phoneme-durations" : "chunk-acoustic-syllable"),
    },
    diagnostics: {
      backend: sanitizeReportText(diagnostics.backend || ""),
      dtype: sanitizeReportText(diagnostics.dtype || ""),
      synthMs: diagnostics.synthMs ?? null,
      rtf: diagnostics.rtf ?? null,
      nanCount: diagnostics.nanCount ?? 0,
    },
    words: syncedWords.map((w) => ({
      index: w.wordIndex,
      text: sanitizeReportText(w.text),
      paragraphIndex: w.paragraphIndex,
      sentenceIndex: w.sentenceIndex,
      charStart: w.charStart,
      charEnd: w.charEnd,
      startSec: w.startSec,
      endSec: w.endSec,
      ...(w.ipa ? { ipa: w.ipa } : {}),
      source: w.alignmentSource || alignmentMode,
    })),
  };
  return JSON.stringify(payload, null, 2);
}
