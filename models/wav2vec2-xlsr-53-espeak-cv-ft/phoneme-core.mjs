// Pure core utilities for wav2vec2-xlsr-53-espeak-cv-ft (air-air/xlsr-53-espeak-student-ONNX).
// Zero DOM / browser-global dependencies so every algorithm is unit-tested in Node.

export const MODEL_ID = "air-air/xlsr-53-espeak-student-ONNX";
export const UPSTREAM_ID = "facebook/wav2vec2-xlsr-53-espeak-cv-ft";
export const G2P_MODEL_ID = "Santyyy/g2p_multilingual_byT5_tiny_16_layers_100-onnx";

export const MODEL_SIZE_MB = 76.8;
export const MODEL_EXACT_BYTES = 76_807_560; // 76.81 MB decimal (model_q4.onnx + vocab/configs)
export const G2P_SIZE_MB = 84;
export const MODEL_DTYPE = "q4";
export const MODEL_DEVICE = "wasm";
export const SAMPLE_RATE = 16000;
export const VOCAB_SIZE = 392;
export const BLANK_ID = 0;
export const SPECIAL_TOKEN_IDS = new Set([0, 1, 2, 3]);
export const MIN_AUDIO_SAMPLES = 800; // 50 ms at 16 kHz (exceeds 7-layer CNN receptive field)

export const VOCAB_URL = `https://huggingface.co/${MODEL_ID}/resolve/main/vocab.json`;

// Rights-cleared audio presets derived strictly from the single reconciled public-domain
// audio asset in audio-provenance/ledger.json (models/wav2vec2-asr/jfk.wav — JFK 1961 inaugural
// address excerpt, U.S. federal government work, 17 U.S.C. § 105). ZERO new audio files bundled.
export const JFK_ATTRIBUTION =
  "John F. Kennedy inaugural address excerpt (20 January 1961) — public domain, U.S. federal government work (17 U.S.C. § 105), reused from models/wav2vec2-asr/jfk.wav.";

export const AUDIO_PRESETS = Object.freeze([
  {
    id: "jfk-fellow",
    label: "Clause 1: Fellow Americans (3.3 s)",
    shortLabel: "Fellow Americans (3.3 s)",
    startSec: 0.0,
    endSec: 3.3,
    referenceText: "And so my fellow Americans",
    langCode: "eng-us",
    note: "Opening clause of the 1961 JFK inaugural address excerpt (0.0–3.3 s).",
  },
  {
    id: "jfk-ask-not",
    label: "Clause 2: Ask not (3.8 s)",
    shortLabel: "Ask not (3.8 s)",
    startSec: 3.3,
    endSec: 7.1,
    referenceText: "ask not what your country can do for you",
    langCode: "eng-us",
    note: "Middle clause with clear alveolar stops and velar plosives (3.3–7.1 s).",
  },
  {
    id: "jfk-ask-what",
    label: "Clause 3: Do for your country (3.9 s)",
    shortLabel: "Do for your country (3.9 s)",
    startSec: 7.1,
    endSec: 11.0,
    referenceText: "ask what you can do for your country",
    langCode: "eng-us",
    note: "Closing clause with rhotic vowels and affricate/stop contrast (7.1–11.0 s).",
  },
  {
    id: "jfk-full",
    label: "Full JFK Excerpt (11.0 s)",
    shortLabel: "Full JFK (11.0 s)",
    startSec: 0.0,
    endSec: 11.0,
    referenceText:
      "And so my fellow Americans ask not what your country can do for you ask what you can do for your country",
    langCode: "eng-us",
    note: "Complete 11.0 s public-domain 16 kHz mono WAV excerpt.",
  },
]);

export const G2P_LANGUAGES = Object.freeze([
  { code: "eng-us", label: "English (US)" },
  { code: "eng-uk", label: "English (UK)" },
  { code: "fra", label: "French" },
  { code: "ger", label: "German" },
  { code: "spa", label: "Spanish" },
  { code: "ita", label: "Italian" },
  { code: "por-bz", label: "Portuguese (BR)" },
  { code: "rus", label: "Russian" },
  { code: "pol", label: "Polish" },
  { code: "swe", label: "Swedish" },
]);

export const PERTURBATION_PRESETS = Object.freeze([
  {
    id: "clean",
    label: "Clean baseline",
    shortLabel: "Clean",
    description: "Unmodified 16 kHz mono speech reference.",
  },
  {
    id: "noise-12db",
    label: "White noise (12 dB SNR)",
    shortLabel: "Noise 12 dB",
    description: "Deterministic broadband noise inside the student's 10–40 dB training band.",
  },
  {
    id: "telephone-lp",
    label: "Telephone band-limit (~3.4 kHz)",
    shortLabel: "Telephone LP",
    description: "Heavy low-pass smoothing simulating narrowband voice codecs (mutes high fricatives).",
  },
  {
    id: "quiet-18db",
    label: "Quiet gain (-18 dB)",
    shortLabel: "Quiet -18 dB",
    description: "Attenuates amplitude by 8× to test Wav2Vec2FeatureExtractor zero-mean unit-variance norm.",
  },
  {
    id: "tempo-fast",
    label: "Fast speaking rate (1.25×)",
    shortLabel: "Fast 1.25×",
    description: "Resamples 25% faster, compressing phoneme durations across 20 ms CTC frames.",
  },
  {
    id: "pad-silence",
    label: "Silence margins (+250 ms)",
    shortLabel: "+250 ms pad",
    description: "Adds 250 ms leading and trailing silence to probe CTC blank emission stability.",
  },
]);

export const ARTICULATORY_CATEGORIES = Object.freeze([
  { id: "vowel", label: "Monophthong vowels" },
  { id: "diphthong", label: "Diphthongs & rhotics" },
  { id: "plosive", label: "Plosives / stops" },
  { id: "fricative", label: "Fricatives" },
  { id: "affricate", label: "Affricates" },
  { id: "nasal", label: "Nasals" },
  { id: "approximant", label: "Approximants & liquids" },
  { id: "other", label: "Other / diacritic" },
]);

export function clamp(val, min, max) {
  const n = Number(val);
  if (!Number.isFinite(n)) return min;
  return Math.min(max, Math.max(min, n));
}

/**
 * Validate and invert Hugging Face vocab.json ({ symbol: id }) into a dense idToToken array.
 */
export function parseVocabJson(vocabObj) {
  if (!vocabObj || typeof vocabObj !== "object" || Array.isArray(vocabObj)) {
    throw new Error("Invalid vocab.json: expected a symbol-to-id object");
  }
  const entries = Object.entries(vocabObj);
  if (entries.length === 0) {
    throw new Error("Invalid vocab.json: vocabulary is empty");
  }
  let maxId = -1;
  for (const [, rawId] of entries) {
    const id = Number(rawId);
    if (!Number.isInteger(id) || id < 0) {
      throw new Error(`Invalid token id in vocab.json: ${rawId}`);
    }
    if (id > maxId) maxId = id;
  }
  const idToToken = new Array(maxId + 1).fill("");
  for (const [sym, rawId] of entries) {
    idToToken[Number(rawId)] = sym;
  }
  if (idToToken[BLANK_ID] !== "<pad>") {
    throw new Error(`Unexpected CTC blank token at id 0: "${idToToken[BLANK_ID]}"`);
  }
  return idToToken;
}

const VOWEL_CHARS = /[aeiouyəɛɪʊʌæɔɑɜɐœøɨɯʉɵɒᵻɚä]/;
const PLOSIVE_RE = /^(?:p|b|t|d|k|ɡ|g|q|ʔ|ʈ|ɖ|c|ɟ)(?:[hʰʲː̪ˤ\[]|$)/;
const FRICATIVE_RE = /^(?:f|v|θ|ð|s|z|ʃ|ʒ|h|x|ɣ|ç|ɕ|ʑ|ʁ|β|ʂ|ʐ|χ|ħ|ʕ|ɬ|ʝ|S)(?:[ʲː̪\.\^]|$)/;
const AFFRICATE_RE = /^(?:tʃ|dʒ|ts|tɕ|dʑ|pf|dZ|tS)/;
const NASAL_RE = /^(?:m|n|ŋ|ɲ|ɳ)(?:[ʲ̩ː]|$)/;
const APPROXIMANT_RE = /^(?:l|ɹ|r|ɾ|w|j|ʋ|ʎ|ɭ|ɫ|ɽ)(?:[ʲː̝̊]|$)/;

/**
 * Classify an IPA phoneme symbol from the 392-token eSpeak vocabulary into an articulatory class.
 */
export function classifyIpaPhone(symbol) {
  const s = String(symbol ?? "").trim();
  if (!s || s === "<pad>" || s === "<s>" || s === "</s>" || s === "<unk>" || s === "??") {
    return "other";
  }
  if (AFFRICATE_RE.test(s)) return "affricate";
  if (PLOSIVE_RE.test(s)) return "plosive";
  if (FRICATIVE_RE.test(s)) return "fricative";
  if (NASAL_RE.test(s)) return "nasal";
  if (APPROXIMANT_RE.test(s)) {
    // Syllabic liquid like "əl" starts with vowel; handle pure approximants here.
    if (!VOWEL_CHARS.test(s)) return "approximant";
    // Glide + vowel like "ja", "ju" -> diphthong/glide-vowel cluster
    return "diphthong";
  }
  if (VOWEL_CHARS.test(s)) {
    const cleaned = s.replace(/[ː̞̃̈\.\d]/g, "");
    const vowelMatches = cleaned.match(/[aeiouyəɛɪʊʌæɔɑɜɐœøɨɯʉɵɒᵻɚä]/g) || [];
    if (vowelMatches.length >= 2 || /[ɹl]/.test(cleaned)) {
      return "diphthong";
    }
    return "vowel";
  }
  return "other";
}

/**
 * Decode raw CTC logits [1, numFrames, vocabSize] into:
 * - greedy collapsed IPA phoneme sequence with exact frame/second timings & confidence
 * - per-frame argmax + top-K competing candidates + Shannon entropy (bits)
 * - numerical integrity stats (nanCount, blankRatio, frameMs)
 *
 * Pure function: supports re-decoding cached logits on UI slider/toggle changes without
 * re-running neural inference.
 */
export function decodeCtcLogits(
  logitsData,
  numFrames,
  vocabSize,
  idToToken,
  audioSec,
  {
    confidenceThreshold = 0.0,
    mergeDuplicates = true,
    topK = 3,
    blankId = BLANK_ID,
  } = {},
) {
  const T = Math.max(0, Math.floor(Number(numFrames) || 0));
  const V = Math.max(0, Math.floor(Number(vocabSize) || 0));
  if (!logitsData || logitsData.length < T * V || T === 0 || V === 0) {
    throw new Error(`Invalid CTC logits shape [${T}, ${V}] for buffer length ${logitsData?.length ?? 0}`);
  }
  const thresh = clamp(confidenceThreshold, 0, 0.99);
  const kLimit = Math.max(1, Math.min(5, Math.floor(Number(topK) || 3)));
  const dur = Number.isFinite(audioSec) && audioSec > 0 ? audioSec : (T * 0.02);
  const frameSec = dur / T;

  let nanCount = 0;
  let blankFrames = 0;
  let totalEntropy = 0;
  const frames = new Array(T);

  for (let t = 0; t < T; t++) {
    const base = t * V;
    let maxVal = -Infinity;
    let argmax = blankId;
    for (let v = 0; v < V; v++) {
      const val = logitsData[base + v];
      if (!Number.isFinite(val)) {
        nanCount += 1;
        continue;
      }
      if (val > maxVal) {
        maxVal = val;
        argmax = v;
      }
    }

    // Numerically stable softmax + Shannon entropy (bits) + top-K tracking
    let sumExp = 0;
    const topIds = [];
    const topVals = [];
    for (let v = 0; v < V; v++) {
      const val = logitsData[base + v];
      if (!Number.isFinite(val)) continue;
      const e = Math.exp(val - maxVal);
      sumExp += e;
      if (topVals.length < kLimit || val > topVals[topVals.length - 1]) {
        let pos = topVals.length;
        while (pos > 0 && val > topVals[pos - 1]) pos--;
        topVals.splice(pos, 0, val);
        topIds.splice(pos, 0, v);
        if (topVals.length > kLimit) {
          topVals.pop();
          topIds.pop();
        }
      }
    }

    const invSum = sumExp > 0 ? 1 / sumExp : 0;
    let entropy = 0;
    if (invSum > 0) {
      for (let v = 0; v < V; v++) {
        const val = logitsData[base + v];
        if (!Number.isFinite(val)) continue;
        const p = Math.exp(val - maxVal) * invSum;
        if (p > 1e-12) entropy -= p * Math.log2(p);
      }
    }
    totalEntropy += entropy;

    const topCandidates = topIds.map((id, idx) => ({
      id,
      symbol: idToToken[id] ?? "",
      isBlank: id === blankId,
      prob: invSum > 0 ? Math.exp(topVals[idx] - maxVal) * invSum : 0,
    }));

    const prob = topCandidates[0]?.prob ?? 0;
    const isBlank = argmax === blankId;
    if (isBlank) blankFrames += 1;

    frames[t] = {
      t,
      id: argmax,
      symbol: idToToken[argmax] ?? "",
      isBlank,
      prob,
      entropy,
      startSec: t * frameSec,
      endSec: (t + 1) * frameSec,
      topCandidates,
    };
  }

  // CTC greedy decoding: collapse consecutive identical IDs (when mergeDuplicates=true),
  // drop blank (ID 0) and special tokens (1,2,3), and apply optional confidence threshold.
  const phonemes = [];
  let prevId = -1;
  let activeSeg = null;

  for (let t = 0; t < T; t++) {
    const f = frames[t];
    const id = f.id;
    const isSpecial = id === blankId || SPECIAL_TOKEN_IDS.has(id);

    if (mergeDuplicates && id === prevId) {
      if (activeSeg && !isSpecial) {
        activeSeg.endFrame = t;
        activeSeg.endSec = (t + 1) * frameSec;
        activeSeg.frameCount += 1;
        activeSeg._probSum += f.prob;
        activeSeg._entSum += f.entropy;
        if (f.prob > activeSeg._peakProb) {
          activeSeg._peakProb = f.prob;
          activeSeg.topAlternatives = f.topCandidates.filter((c) => c.id !== id).slice(0, 2);
        }
      }
      continue;
    }

    if (activeSeg) {
      phonemes.push(finalizeSegment(activeSeg));
      activeSeg = null;
    }

    prevId = id;
    if (isSpecial) continue;
    if (f.prob < thresh) continue;

    const sym = f.symbol;
    if (!sym) continue;
    activeSeg = {
      symbol: sym,
      id,
      category: classifyIpaPhone(sym),
      startFrame: t,
      endFrame: t,
      frameCount: 1,
      startSec: t * frameSec,
      endSec: (t + 1) * frameSec,
      _probSum: f.prob,
      _entSum: f.entropy,
      _peakProb: f.prob,
      topAlternatives: f.topCandidates.filter((c) => c.id !== id).slice(0, 2),
    };
  }
  if (activeSeg) {
    phonemes.push(finalizeSegment(activeSeg));
  }

  const ipa = phonemes.map((p) => p.symbol).join(" ");
  const meanConfidence =
    phonemes.length > 0
      ? phonemes.reduce((acc, p) => acc + p.confidence, 0) / phonemes.length
      : 0;
  const meanEntropy = T > 0 ? totalEntropy / T : 0;

  return {
    ipa,
    phonemes,
    frames,
    stats: {
      numFrames: T,
      vocabSize: V,
      audioSec: dur,
      frameMs: frameSec * 1000,
      blankFrames,
      blankRatio: T > 0 ? blankFrames / T : 0,
      emittedCount: phonemes.length,
      phonesPerSec: dur > 0 ? phonemes.length / dur : 0,
      meanConfidence,
      meanEntropy,
      nanCount,
    },
  };
}

function finalizeSegment(seg) {
  return {
    symbol: seg.symbol,
    id: seg.id,
    category: seg.category,
    startFrame: seg.startFrame,
    endFrame: seg.endFrame,
    frameCount: seg.frameCount,
    startSec: seg.startSec,
    endSec: seg.endSec,
    confidence: seg._probSum / seg.frameCount,
    peakConfidence: seg._peakProb,
    meanEntropy: seg._entSum / seg.frameCount,
    topAlternatives: seg.topAlternatives,
  };
}

/**
 * Re-decode compact per-frame summaries (from worker result) with new threshold/merge settings
 * so Basics controls respond instantaneously without re-running ONNX inference.
 */
export function redecodeFrames(frames, audioSec, { confidenceThreshold = 0.0, mergeDuplicates = true } = {}) {
  const list = Array.isArray(frames) ? frames : [];
  const T = list.length;
  const dur = Number.isFinite(audioSec) && audioSec > 0 ? audioSec : T * 0.02;
  const frameSec = T > 0 ? dur / T : 0.02;
  const thresh = clamp(confidenceThreshold, 0, 0.99);

  const phonemes = [];
  let prevId = -1;
  let activeSeg = null;

  for (let t = 0; t < T; t++) {
    const f = list[t];
    const id = f.id;
    const isSpecial = f.isBlank || SPECIAL_TOKEN_IDS.has(id);

    if (mergeDuplicates && id === prevId) {
      if (activeSeg && !isSpecial) {
        activeSeg.endFrame = t;
        activeSeg.endSec = (t + 1) * frameSec;
        activeSeg.frameCount += 1;
        activeSeg._probSum += f.prob;
        activeSeg._entSum += f.entropy;
        if (f.prob > activeSeg._peakProb) {
          activeSeg._peakProb = f.prob;
          activeSeg.topAlternatives = (f.topCandidates || []).filter((c) => c.id !== id).slice(0, 2);
        }
      }
      continue;
    }

    if (activeSeg) {
      phonemes.push(finalizeSegment(activeSeg));
      activeSeg = null;
    }

    prevId = id;
    if (isSpecial) continue;
    if (f.prob < thresh) continue;
    if (!f.symbol) continue;

    activeSeg = {
      symbol: f.symbol,
      id,
      category: classifyIpaPhone(f.symbol),
      startFrame: t,
      endFrame: t,
      frameCount: 1,
      startSec: t * frameSec,
      endSec: (t + 1) * frameSec,
      _probSum: f.prob,
      _entSum: f.entropy,
      _peakProb: f.prob,
      topAlternatives: (f.topCandidates || []).filter((c) => c.id !== id).slice(0, 2),
    };
  }
  if (activeSeg) phonemes.push(finalizeSegment(activeSeg));

  const meanConfidence =
    phonemes.length > 0
      ? phonemes.reduce((acc, p) => acc + p.confidence, 0) / phonemes.length
      : 0;

  return {
    ipa: phonemes.map((p) => p.symbol).join(" "),
    phonemes,
    emittedCount: phonemes.length,
    phonesPerSec: dur > 0 ? phonemes.length / dur : 0,
    meanConfidence,
  };
}

/**
 * Count articulatory categories across an array of decoded phoneme segments.
 */
export function summarizeArticulatoryInventory(phonemes) {
  const counts = Object.create(null);
  for (const cat of ARTICULATORY_CATEGORIES) counts[cat.id] = 0;
  const list = Array.isArray(phonemes) ? phonemes : [];
  for (const p of list) {
    const cat = p.category || classifyIpaPhone(p.symbol);
    counts[cat] = (counts[cat] || 0) + 1;
  }
  const total = list.length;
  return ARTICULATORY_CATEGORIES.map((cat) => ({
    id: cat.id,
    label: cat.label,
    count: counts[cat.id] || 0,
    share: total > 0 ? (counts[cat.id] || 0) / total : 0,
  }));
}

/**
 * Slice a 16 kHz mono Float32Array to [startSec, endSec], clamped cleanly to bounds.
 */
export function slicePcmWindow(pcm, sampleRate = SAMPLE_RATE, startSec = 0, endSec = null) {
  if (!(pcm instanceof Float32Array) || pcm.length === 0) {
    return new Float32Array(0);
  }
  const sr = Number(sampleRate) || SAMPLE_RATE;
  const sIdx = Math.max(0, Math.min(pcm.length, Math.floor(Math.max(0, startSec) * sr)));
  const eIdx =
    endSec == null
      ? pcm.length
      : Math.max(sIdx, Math.min(pcm.length, Math.ceil(Math.max(0, endSec) * sr)));
  return pcm.slice(sIdx, eIdx);
}

// Deterministic Mulberry32 PRNG so Wild perturbation suites are 100% reproducible.
function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Apply a deterministic acoustic perturbation to 16 kHz mono PCM for the Wild robustness lab.
 */
export function applyAudioPerturbation(pcm, sampleRate = SAMPLE_RATE, presetId = "clean") {
  if (!(pcm instanceof Float32Array) || pcm.length === 0) {
    return new Float32Array(0);
  }
  const n = pcm.length;

  if (presetId === "clean") {
    return new Float32Array(pcm);
  }

  if (presetId === "noise-12db") {
    let sumSq = 0;
    for (let i = 0; i < n; i++) sumSq += pcm[i] * pcm[i];
    const sigRms = Math.sqrt(sumSq / n) || 0.05;
    const noiseRms = sigRms / Math.pow(10, 12 / 20);
    const rng = mulberry32(20261129);
    const out = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      // Box-Muller approximate Gaussian using sum of 3 uniforms (variance 1/4 -> scale by 2)
      const g = (rng() + rng() + rng() - 1.5) * 2;
      out[i] = clamp(pcm[i] + g * noiseRms, -1, 1);
    }
    return out;
  }

  if (presetId === "telephone-lp") {
    // 2-pass simple 1-pole low-pass + high-pass (300 Hz - 3.4 kHz telephone band approximation)
    const sr = Number(sampleRate) || SAMPLE_RATE;
    const rcLp = 1 / (2 * Math.PI * 3000);
    const dt = 1 / sr;
    const alphaLp = dt / (rcLp + dt);
    const rcHp = 1 / (2 * Math.PI * 300);
    const alphaHp = rcHp / (rcHp + dt);

    const tmp = new Float32Array(n);
    let yLp = 0;
    for (let i = 0; i < n; i++) {
      yLp = yLp + alphaLp * (pcm[i] - yLp);
      tmp[i] = yLp;
    }
    // Second low-pass pass for steeper roll-off
    yLp = 0;
    for (let i = 0; i < n; i++) {
      yLp = yLp + alphaLp * (tmp[i] - yLp);
      tmp[i] = yLp;
    }
    // High-pass at 300 Hz
    const out = new Float32Array(n);
    let prevIn = 0;
    let prevOut = 0;
    for (let i = 0; i < n; i++) {
      const y = alphaHp * (prevOut + tmp[i] - prevIn);
      prevIn = tmp[i];
      prevOut = y;
      out[i] = clamp(y, -1, 1);
    }
    return out;
  }

  if (presetId === "quiet-18db") {
    const gain = Math.pow(10, -18 / 20); // ~0.1259
    const out = new Float32Array(n);
    for (let i = 0; i < n; i++) out[i] = pcm[i] * gain;
    return out;
  }

  if (presetId === "tempo-fast") {
    const speed = 1.25;
    const outLen = Math.max(MIN_AUDIO_SAMPLES, Math.floor(n / speed));
    const out = new Float32Array(outLen);
    for (let i = 0; i < outLen; i++) {
      const src = i * speed;
      const i0 = Math.floor(src);
      const i1 = Math.min(n - 1, i0 + 1);
      const frac = src - i0;
      out[i] = pcm[i0] * (1 - frac) + pcm[i1] * frac;
    }
    return out;
  }

  if (presetId === "pad-silence") {
    const sr = Number(sampleRate) || SAMPLE_RATE;
    const pad = Math.round(0.25 * sr);
    const out = new Float32Array(n + pad * 2);
    out.set(pcm, pad);
    return out;
  }

  return new Float32Array(pcm);
}

// Multi-character IPA clusters we preserve as single comparison units when tokenizing unspaced G2P IPA.
const MULTI_CHAR_IPA = [
  "ɑːɹ",
  "ɔːɹ",
  "oːɹ",
  "aɪɚ",
  "aɪə",
  "tʃ",
  "dʒ",
  "ts",
  "tɕ",
  "dʑ",
  "aɪ",
  "eɪ",
  "oʊ",
  "aʊ",
  "ɔɪ",
  "əʊ",
  "iə",
  "ɛɹ",
  "ɪɹ",
  "ʊɹ",
  "iː",
  "uː",
  "ɑː",
  "ɔː",
  "ɜː",
  "eː",
  "oː",
  "aː",
  "yː",
  "ɛː",
  "øː",
  "əl",
];

/**
 * Normalize an IPA string (either space-separated XLSR output or continuous CharsiuG2P output)
 * into a clean array of comparable phoneme units.
 */
export function normalizeIpaForComparison(
  ipaString,
  { stripStress = true, stripLength = false, broadAllophones = true } = {},
) {
  let s = String(ipaString ?? "").trim();
  if (!s) return [];
  if (stripStress) {
    s = s.replace(/[ˈˌ.]/g, "");
  }
  if (stripLength) {
    s = s.replace(/ː/g, "");
  }
  if (broadAllophones) {
    // Normalize common cross-system allophone spelling differences between CharsiuG2P and eSpeak XLSR:
    // dark-L ɫ -> l, g -> ɡ, ɹ/ɾ -> ɹ, ɐ -> ə, ᵻ -> ɪ
    s = s.replace(/ɫ/g, "l").replace(/g/g, "ɡ").replace(/ᵻ/g, "ɪ");
  }

  const rawWords = s.split(/\s+/).filter(Boolean);
  const tokens = [];

  for (const chunk of rawWords) {
    // If chunk is already a single XLSR token (<= 3 chars and matches directly), keep or split cleanly
    let i = 0;
    while (i < chunk.length) {
      let matched = null;
      for (const multi of MULTI_CHAR_IPA) {
        if (chunk.startsWith(multi, i)) {
          matched = multi;
          break;
        }
      }
      if (matched) {
        tokens.push(matched);
        i += matched.length;
      } else {
        const ch = chunk[i];
        // Attach combining diacritics (nasalization, palatalization, syllabic) to preceding phone
        if (/[\u0300-\u036fʲʰː]/.test(ch) && tokens.length > 0) {
          tokens[tokens.length - 1] += ch;
        } else if (!/[\s/[\]()\-_,;!?]/.test(ch)) {
          tokens.push(ch);
        }
        i += 1;
      }
    }
  }
  return tokens;
}

/**
 * Exact Levenshtein dynamic programming alignment between reference IPA phones and hypothesis IPA phones.
 * Returns Phoneme Error Rate (PER), agreement score, edit counts, and ordered alignment operations.
 */
export function computePhonemeDiff(refPhones, hypPhones) {
  const ref = Array.isArray(refPhones) ? refPhones.filter(Boolean) : [];
  const hyp = Array.isArray(hypPhones) ? hypPhones.filter(Boolean) : [];
  const m = ref.length;
  const n = hyp.length;

  const dp = Array.from({ length: m + 1 }, () => new Uint16Array(n + 1));
  const bt = Array.from({ length: m + 1 }, () => new Uint8Array(n + 1));
  // Backtrace codes: 0=match, 1=sub, 2=del (from ref), 3=ins (into hyp)
  for (let i = 1; i <= m; i++) {
    dp[i][0] = i;
    bt[i][0] = 2;
  }
  for (let j = 1; j <= n; j++) {
    dp[0][j] = j;
    bt[0][j] = 3;
  }

  for (let i = 1; i <= m; i++) {
    for (let j = 1; j <= n; j++) {
      if (ref[i - 1] === hyp[j - 1]) {
        dp[i][j] = dp[i - 1][j - 1];
        bt[i][j] = 0;
      } else {
        const sub = dp[i - 1][j - 1] + 1;
        const del = dp[i - 1][j] + 1;
        const ins = dp[i][j - 1] + 1;
        if (sub <= del && sub <= ins) {
          dp[i][j] = sub;
          bt[i][j] = 1;
        } else if (del <= ins) {
          dp[i][j] = del;
          bt[i][j] = 2;
        } else {
          dp[i][j] = ins;
          bt[i][j] = 3;
        }
      }
    }
  }

  const ops = [];
  let i = m;
  let j = n;
  let matches = 0;
  let substitutions = 0;
  let deletions = 0;
  let insertions = 0;

  while (i > 0 || j > 0) {
    const code = bt[i][j];
    if (i > 0 && j > 0 && code === 0) {
      matches += 1;
      ops.push({
        op: "match",
        ref: ref[i - 1],
        hyp: hyp[j - 1],
        refCategory: classifyIpaPhone(ref[i - 1]),
        hypCategory: classifyIpaPhone(hyp[j - 1]),
      });
      i -= 1;
      j -= 1;
    } else if (i > 0 && j > 0 && code === 1) {
      substitutions += 1;
      ops.push({
        op: "sub",
        ref: ref[i - 1],
        hyp: hyp[j - 1],
        refCategory: classifyIpaPhone(ref[i - 1]),
        hypCategory: classifyIpaPhone(hyp[j - 1]),
      });
      i -= 1;
      j -= 1;
    } else if (i > 0 && (j === 0 || code === 2)) {
      deletions += 1;
      ops.push({
        op: "del",
        ref: ref[i - 1],
        hyp: "",
        refCategory: classifyIpaPhone(ref[i - 1]),
        hypCategory: "",
      });
      i -= 1;
    } else {
      insertions += 1;
      ops.push({
        op: "ins",
        ref: "",
        hyp: hyp[j - 1],
        refCategory: "",
        hypCategory: classifyIpaPhone(hyp[j - 1]),
      });
      j -= 1;
    }
  }
  ops.reverse();

  const distance = substitutions + deletions + insertions;
  const per = m > 0 ? distance / m : n > 0 ? 1 : 0;
  const accuracy = Math.max(0, 1 - per);

  return {
    distance,
    per,
    accuracy,
    matches,
    substitutions,
    deletions,
    insertions,
    refLength: m,
    hypLength: n,
    ops,
  };
}

/**
 * OWASP-safe CSV cell escaper: neutralizes spreadsheet formula-injection prefixes
 * (=, +, -, @, \t, \r) before RFC 4180 quoting.
 */
export function escapeCsvCell(value) {
  let s = String(value ?? "");
  if (/^[=+\-@\t\r]/.test(s)) {
    s = "'" + s;
  }
  if (/[",\r\n]/.test(s)) {
    return `"${s.replace(/"/g, '""')}"`;
  }
  return s;
}

/**
 * Format decoded phoneme segments into an OWASP-safe CSV table.
 */
export function formatPhonemeCsv(phonemes, meta = {}) {
  const header = [
    "clip",
    "index",
    "symbol",
    "category",
    "start_sec",
    "end_sec",
    "duration_ms",
    "confidence",
    "entropy_bits",
    "top_alternative",
  ].join(",");
  const clipName = meta.clipLabel || "audio";
  const rows = (Array.isArray(phonemes) ? phonemes : []).map((p, idx) => {
    const durMs = Math.round((p.endSec - p.startSec) * 1000);
    const alt = p.topAlternatives?.[0]
      ? `${p.topAlternatives[0].symbol} (${(p.topAlternatives[0].prob * 100).toFixed(1)}%)`
      : "";
    return [
      escapeCsvCell(clipName),
      idx + 1,
      escapeCsvCell(p.symbol),
      escapeCsvCell(p.category || classifyIpaPhone(p.symbol)),
      p.startSec.toFixed(3),
      p.endSec.toFixed(3),
      durMs,
      p.confidence.toFixed(4),
      p.meanEntropy.toFixed(3),
      escapeCsvCell(alt),
    ].join(",");
  });
  return [header, ...rows].join("\n") + "\n";
}

/**
 * Format an OWASP-safe Praat TextGrid (ooTextFile) interval tier with contiguous [0, audioSec] spans.
 */
export function formatPraatTextGrid(phonemes, audioSec, tierName = "IPA") {
  const xmax = Math.max(0.02, Number(audioSec) || 0.02);
  const safeTier = String(tierName || "IPA").replace(/"/g, '""').replace(/[\r\n]/g, " ");
  const list = Array.isArray(phonemes) ? phonemes : [];

  const intervals = [];
  let cursor = 0;

  for (const p of list) {
    const s = clamp(p.startSec, cursor, xmax);
    const e = clamp(p.endSec, s, xmax);
    if (s > cursor + 0.0005) {
      intervals.push({ xmin: cursor, xmax: s, text: "" });
    }
    if (e > s + 0.0001) {
      const safeSym = String(p.symbol ?? "").replace(/"/g, '""').replace(/[\r\n]/g, " ");
      intervals.push({ xmin: s, xmax: e, text: safeSym });
      cursor = e;
    }
  }
  if (cursor < xmax - 0.0005 || intervals.length === 0) {
    intervals.push({ xmin: cursor, xmax, text: "" });
  }

  const lines = [
    'File type = "ooTextFile"',
    'Object class = "TextGrid"',
    "",
    "xmin = 0",
    `xmax = ${xmax.toFixed(4)}`,
    "tiers? <exists>",
    "size = 1",
    "item []:",
    "    item [1]:",
    '        class = "IntervalTier"',
    `        name = "${safeTier}"`,
    "        xmin = 0",
    `        xmax = ${xmax.toFixed(4)}`,
    `        intervals: size = ${intervals.length}`,
  ];

  intervals.forEach((iv, i) => {
    lines.push(`        intervals [${i + 1}]:`);
    lines.push(`            xmin = ${iv.xmin.toFixed(4)}`);
    lines.push(`            xmax = ${iv.xmax.toFixed(4)}`);
    lines.push(`            text = "${iv.text}"`);
  });

  return lines.join("\n") + "\n";
}

/**
 * Format Levenshtein pronunciation alignment operations into an OWASP-safe CSV table.
 */
export function formatPronunciationDiffCsv(diff, meta = {}) {
  const header = [
    "step",
    "operation",
    "reference_ipa",
    "observed_ipa",
    "ref_category",
    "obs_category",
    "reference_text",
  ].join(",");
  const refText = meta.referenceText || "";
  const ops = Array.isArray(diff?.ops) ? diff.ops : [];
  const rows = ops.map((op, idx) =>
    [
      idx + 1,
      escapeCsvCell(op.op),
      escapeCsvCell(op.ref),
      escapeCsvCell(op.hyp),
      escapeCsvCell(op.refCategory),
      escapeCsvCell(op.hypCategory),
      escapeCsvCell(idx === 0 ? refText : ""),
    ].join(","),
  );
  return [header, ...rows].join("\n") + "\n";
}

/**
 * Format structured JSON export payload with explicit model provenance.
 */
export function formatPhonemeJson(payload) {
  return (
    JSON.stringify(
      {
        model: "air-air/xlsr-53-espeak-student-ONNX",
        upstream: UPSTREAM_ID,
        dtype: MODEL_DTYPE,
        backend: MODEL_DEVICE,
        vocabSize: VOCAB_SIZE,
        generatedAt: new Date().toISOString(),
        ...payload,
      },
      null,
      2,
    ) + "\n"
  );
}
