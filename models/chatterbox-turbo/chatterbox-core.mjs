// Pure, zero-DOM DSP, paralinguistic tag helpers, spectrogram/FFT analysis, perturbation engine,
// timeline stitching, WAV/SRT/CSV/JSON exports, and WER/CER alignment utilities for
// ResembleAI Chatterbox Turbo (models/chatterbox-turbo/).
//
// Grounding (verified from HF /api/models/ResembleAI/chatterbox-turbo-ONNX?blobs=true):
//   Upstream HF ID : ResembleAI/chatterbox-turbo (MIT, 350M params, 24-layer GPT-2 LM + 1-step S3Gen)
//   Browser ONNX   : ResembleAI/chatterbox-turbo-ONNX (commit d21799bd0354adb85e348b8a0442a8405110a2cf)
//   q4f16 Graphs   : 561,806,478 B = 561.81 MB decimal across 4 ONNX graphs + external data:
//                      embed_tokens_q4f16        33,651,236 B ( 33.65 MB)
//                      speech_encoder_q4f16     178,506,663 B (178.51 MB)
//                      language_model_q4f16     184,258,233 B (184.26 MB)
//                      conditional_decoder_q4f16 165,390,346 B (165.39 MB)
//                    + tokenizer & configs 3,564,059 B (3.56 MB) = 565,370,537 B (565.37 MB)
//   q4 Fallback    : 721,357,236 B graphs (721.36 MB) + 3.56 MB configs = 724.92 MB
//   Multi-model    : Stage 1 onnx-community/silero-vad (2.2 MB fp32 CPU WASM)
//                  + Stage 2 ResembleAI/chatterbox-turbo-ONNX (561.8 MB q4f16 WebGPU)
//                  + Stage 3 onnx-community/moonshine-tiny-ONNX (28.2 MB q8 CPU WASM)
//                  = 592.2 MB combined 3-stage pipeline

export const SLUG = "chatterbox-turbo";
export const NAME = "chatterbox-turbo";
export const UPSTREAM_MODEL = "ResembleAI/chatterbox-turbo";
export const ONNX_REPO = "ResembleAI/chatterbox-turbo-ONNX";
export const MODEL_COMMIT = "d21799bd0354adb85e348b8a0442a8405110a2cf";
export const TASK = "text-to-speech";
export const ARCHITECTURE = "ChatterboxModel";
export const MODEL_TYPE = "chatterbox";
export const LICENSE_NAME = "MIT";
export const NUM_PARAMS_M = 350;
export const NUM_LAYERS = 24;
export const NUM_HEADS = 16;
export const HIDDEN_SIZE = 1024;
export const SPEECH_VOCAB_SIZE = 6563;
export const EOS_TOKEN_ID = 6562;
export const SAMPLE_RATE = 24000;
export const VAD_SAMPLE_RATE = 16000;
export const ASR_SAMPLE_RATE = 16000;
export const MAX_REF_SECONDS = 8.0;
export const MIN_REF_SECONDS = 1.0;
export const MAX_UPLOAD_BYTES = 24 * 1024 * 1024;

export const Q4F16_GRAPH_BYTES = 561_806_478;
export const Q4F16_CONFIG_BYTES = 3_564_059;
export const Q4F16_TOTAL_BYTES = Q4F16_GRAPH_BYTES + Q4F16_CONFIG_BYTES;
export const Q4F16_SIZE_MB = 561.81;
export const Q4F16_FULL_TRANSFER_MB = 565.37;
export const CATALOGUE_SIZE_MB = 561.8;
export const Q4_GRAPH_BYTES = 721_357_236;
export const Q4_SIZE_MB = 721.36;
export const Q4_FULL_TRANSFER_MB = 724.92;

export const GRAPH_BREAKDOWN = Object.freeze([
  Object.freeze({
    id: "embed_tokens",
    label: "embed_tokens",
    role: "Text & paralinguistic token embeddings (GPT-2 BPE + special cues)",
    q4f16Bytes: 33_651_236,
    q4f16MB: 33.65,
    q4MB: 37.29,
  }),
  Object.freeze({
    id: "speech_encoder",
    label: "speech_encoder",
    role: "Zero-shot speaker encoder (caches 4 conditioning tensors per voice)",
    q4f16Bytes: 178_506_663,
    q4f16MB: 178.51,
    q4MB: 230.76,
  }),
  Object.freeze({
    id: "language_model",
    label: "language_model",
    role: "24-layer 16-head 1024-d autoregressive GPT-2 speech-token generator",
    q4f16Bytes: 184_258_233,
    q4f16MB: 184.26,
    q4MB: 204.73,
  }),
  Object.freeze({
    id: "conditional_decoder",
    label: "conditional_decoder",
    role: "Single-step distilled S3Gen mel-to-waveform vocoder (24 kHz mono)",
    q4f16Bytes: 165_390_346,
    q4f16MB: 165.39,
    q4MB: 248.58,
  }),
]);

export const SILERO_VAD_REPO = "onnx-community/silero-vad";
export const SILERO_VAD_SIZE_MB = 2.2;
export const MOONSHINE_TINY_UPSTREAM = "UsefulSensors/moonshine-tiny";
export const MOONSHINE_TINY_REPO = "onnx-community/moonshine-tiny-ONNX";
export const MOONSHINE_TINY_SIZE_MB = 28.2;
export const COMBINED_PIPELINE_MB = Number(
  (SILERO_VAD_SIZE_MB + CATALOGUE_SIZE_MB + MOONSHINE_TINY_SIZE_MB).toFixed(1),
);

export const PARALINGUISTIC_TAGS = Object.freeze([
  Object.freeze({ tag: "[sigh]", label: "Sigh", tokenId: 50268, category: "breath" }),
  Object.freeze({ tag: "[chuckle]", label: "Chuckle", tokenId: 50274, category: "laughter" }),
  Object.freeze({ tag: "[laugh]", label: "Laugh", tokenId: 50275, category: "laughter" }),
  Object.freeze({ tag: "[cough]", label: "Cough", tokenId: 50270, category: "vocal" }),
  Object.freeze({ tag: "[gasp]", label: "Gasp", tokenId: 50273, category: "breath" }),
  Object.freeze({ tag: "[clear throat]", label: "Clear Throat", tokenId: 50267, category: "vocal" }),
  Object.freeze({ tag: "[whispering]", label: "Whispering", tokenId: 50260, category: "style" }),
  Object.freeze({ tag: "[dramatic]", label: "Dramatic", tokenId: 50262, category: "style" }),
]);

const KNOWN_TAG_SET = new Set([
  "[angry]", "[fear]", "[surprised]", "[whispering]", "[advertisement]", "[dramatic]",
  "[narration]", "[crying]", "[happy]", "[sarcastic]", "[clear throat]", "[sigh]",
  "[shush]", "[cough]", "[groan]", "[sniff]", "[gasp]", "[chuckle]", "[laugh]",
]);

// Strictly reuse ONLY existing ledgered audio assets under models/ (zero new audio files committed).
export const REFERENCE_CLIPS = Object.freeze([
  Object.freeze({
    id: "libri-narrator",
    label: "LibriSpeech Narrator",
    shortLabel: "LibriSpeech (4.9 s)",
    meta: "4.9 s · Clean studio read · CC BY 4.0",
    relPath: "../whisper-speech-to-text/libri-61-70968-0000-16k-mono.wav",
    durationHint: 4.91,
    defaultStartSec: 0,
    defaultEndSec: 4.91,
    attribution:
      "LibriSpeech test-clean 61-70968-0000 (Paul-Gabriel Wiener; Panayotov et al., OpenSLR SLR12, CC BY 4.0)",
  }),
  Object.freeze({
    id: "jfk-oration",
    label: "JFK Inaugural",
    shortLabel: "JFK Inaugural (11.0 s)",
    meta: "11.0 s · Public domain historic speech · US Gov",
    relPath: "../whisper-speech-to-text/jfk.wav",
    durationHint: 11.0,
    defaultStartSec: 0,
    defaultEndSec: 5.5,
    attribution:
      "John F. Kennedy inaugural address excerpt (20 Jan 1961) — public domain US federal government work",
  }),
  Object.freeze({
    id: "talk-excerpt",
    label: "Stage Talk Excerpt",
    shortLabel: "Stage Talk (12.0 s)",
    meta: "12.0 s · Live room pauses · Repo ledgered",
    relPath: "../silero-vad/ted.wav",
    durationHint: 12.0,
    defaultStartSec: 0.4,
    defaultEndSec: 5.4,
    attribution: "Existing ledgered talk excerpt (models/silero-vad/ted.wav)",
  }),
]);

export const OVERVIEW_PROMPTS = Object.freeze([
  Object.freeze({
    id: "warm-intro",
    label: "Studio Welcome + Chuckle",
    text: "Welcome to the browser voice lab. [chuckle] Everything you hear right now was cloned locally on your GPU.",
  }),
  Object.freeze({
    id: "harbor-sigh",
    label: "Noir Narration + Sigh",
    text: "Lights up on the harbor at dawn. [sigh] Nobody heard the fog bell ring twice.",
  }),
  Object.freeze({
    id: "whisper-twist",
    label: "Stage Whisper + Gasp",
    text: "[gasp] Wait a second. [whispering] Keep your voice down until the ferry clears the breakwater.",
  }),
]);

export const EXPRESSIVENESS_PRESETS = Object.freeze([
  Object.freeze({
    id: "clean-baseline",
    label: "Clean Neutral Read",
    tags: [],
    temperature: 0.62,
    doSample: false,
    text: "Local neural speech models can now run right inside your browser tab with zero server upload.",
  }),
  Object.freeze({
    id: "warm-chuckle",
    label: "Warm Chuckle",
    tags: ["[chuckle]"],
    temperature: 0.8,
    doSample: true,
    text: "Honestly, [chuckle] I never expected a 350 million parameter voice model to run right in my browser.",
  }),
  Object.freeze({
    id: "quiet-sigh",
    label: "Reflective Sigh",
    tags: ["[sigh]"],
    temperature: 0.74,
    doSample: true,
    text: "By October, the clockmaker's ledger held more apologies than repairs. [sigh] Still, he kept winding every spring.",
  }),
  Object.freeze({
    id: "surprised-gasp",
    label: "Surprised Gasp",
    tags: ["[gasp]"],
    temperature: 0.84,
    doSample: true,
    text: "[gasp] Hold everything, the observatory telescope just picked up a second pulse on channel four.",
  }),
  Object.freeze({
    id: "whispered-aside",
    label: "Whispered Aside",
    tags: ["[whispering]"],
    temperature: 0.76,
    doSample: true,
    text: "[whispering] Check the shipping manifest quietly before the harbor master locks the gate.",
  }),
  Object.freeze({
    id: "dramatic-reveal",
    label: "Dramatic Reveal",
    tags: ["[clear throat]", "[dramatic]"],
    temperature: 0.82,
    doSample: true,
    text: "[clear throat] [dramatic] Every single brass gear inside the compass was engraved with tomorrow's date.",
  }),
]);

export const SCRIPT_PRESETS = Object.freeze([
  Object.freeze({
    id: "podcast-launch",
    title: "Local AI Podcast Cold Open",
    subtitle: "4 cues · Tech podcast narration",
    gapSec: 0.35,
    lines: Object.freeze([
      Object.freeze({
        id: "line-1",
        speaker: "HOST",
        text: "[clear throat] Good morning builders, and welcome back to Local First Radio.",
        temperature: 0.74,
      }),
      Object.freeze({
        id: "line-2",
        speaker: "HOST",
        text: "Today we are testing zero-shot voice cloning that runs completely inside WebGPU.",
        temperature: 0.76,
      }),
      Object.freeze({
        id: "line-3",
        speaker: "HOST",
        text: "Best part? [chuckle] Not a single millisecond of your reference voice leaves your laptop.",
        temperature: 0.82,
      }),
      Object.freeze({
        id: "line-4",
        speaker: "HOST",
        text: "[sigh] Let us inspect the speaker cache timings and hear how the full stitched export sounds.",
        temperature: 0.74,
      }),
    ]),
  }),
  Object.freeze({
    id: "harbor-audiobook",
    title: "Harbor Mystery Chapter",
    subtitle: "4 cues · Literary audiobook",
    gapSec: 0.45,
    lines: Object.freeze([
      Object.freeze({
        id: "line-1",
        speaker: "NARRATOR",
        text: "Rain tapped softly against the glass of the lighthouse desk. [sigh]",
        temperature: 0.72,
      }),
      Object.freeze({
        id: "line-2",
        speaker: "DETECTIVE",
        text: "[dramatic] Somebody left the signal lantern burning on Pier Four before midnight.",
        temperature: 0.8,
      }),
      Object.freeze({
        id: "line-3",
        speaker: "CLERK",
        text: "[whispering] The logbook says the last ferry departed two hours early.",
        temperature: 0.76,
      }),
      Object.freeze({
        id: "line-4",
        speaker: "DETECTIVE",
        text: "Well then, [chuckle] we have a very punctual ghost on our hands.",
        temperature: 0.84,
      }),
    ]),
  }),
  Object.freeze({
    id: "product-walkthrough",
    title: "Tutorial Voiceover",
    subtitle: "4 cues · Crisp documentation",
    gapSec: 0.3,
    lines: Object.freeze([
      Object.freeze({
        id: "line-1",
        speaker: "GUIDE",
        text: "Step one: pick a clean five second reference recording with minimal background hiss.",
        temperature: 0.68,
      }),
      Object.freeze({
        id: "line-2",
        speaker: "GUIDE",
        text: "Step two: encode the speaker once so every subsequent line reuses the cached tensors.",
        temperature: 0.7,
      }),
      Object.freeze({
        id: "line-3",
        speaker: "GUIDE",
        text: "Step three: sprinkle paralinguistic cues like [chuckle] or [sigh] where pacing needs warmth.",
        temperature: 0.78,
      }),
      Object.freeze({
        id: "line-4",
        speaker: "GUIDE",
        text: "Finally, stitch every rendered take into a twenty-four kilohertz WAV and matching SRT file.",
        temperature: 0.72,
      }),
    ]),
  }),
]);

export const WILD_STRESS_CASES = Object.freeze([
  Object.freeze({
    id: "dur-5s-clean",
    label: "5.0 s Clean Ref (Baseline)",
    axis: "Duration",
    refDurSec: 5.0,
    noiseSnrDb: null,
    bandpass: false,
    tagMode: "clean",
    description: "Full 5.0 s clean speaker window (baseline timbre & encoder benchmark).",
  }),
  Object.freeze({
    id: "dur-3s-clean",
    label: "3.0 s Ref Slice",
    axis: "Duration",
    refDurSec: 3.0,
    noiseSnrDb: null,
    bandpass: false,
    tagMode: "clean",
    description: "Mid-length 3.0 s reference window testing speaker identity retention.",
  }),
  Object.freeze({
    id: "dur-1s-clean",
    label: "1.0 s Ultra-Short Ref",
    axis: "Duration",
    refDurSec: 1.0,
    noiseSnrDb: null,
    bandpass: false,
    tagMode: "clean",
    description: "Extreme 1.0 s minimal reference snippet pushing zero-shot conditioning limits.",
  }),
  Object.freeze({
    id: "noisy-ref",
    label: "Noisy Reference (SNR 10 dB)",
    axis: "Noise",
    refDurSec: 5.0,
    noiseSnrDb: 10,
    bandpass: false,
    tagMode: "clean",
    description: "Deterministic additive white noise at calibrated SNR dB mixed into reference clip.",
  }),
  Object.freeze({
    id: "tag-burst",
    label: "Paralinguistic Tag Stress",
    axis: "Tag Density",
    refDurSec: 5.0,
    noiseSnrDb: null,
    bandpass: false,
    tagMode: "burst",
    description: "Dense multi-tag stress prompt stacking [clear throat], [sigh], [chuckle], and [gasp].",
  }),
]);

export const WILD_BASE_PROMPT =
  "The automated weather station reported clear skies and steady coastal winds across the bay.";

export const WILD_TAG_BURST_PROMPT =
  "[clear throat] Wait a moment. [sigh] The automated weather station, [chuckle] believe it or not, [gasp] reported clear skies and steady coastal winds across the bay.";

export const MULTIMODEL_SCRIPTS = Object.freeze([
  Object.freeze({
    id: "clear-broadcast",
    label: "Broadcast Weather Check",
    text: "The coastal weather station reports clear skies and calm winds across the northern harbor tonight.",
  }),
  Object.freeze({
    id: "expressive-chuckle",
    label: "Expressive Line with [chuckle]",
    text: "Welcome back to the voice lab, [chuckle] where every word is cloned and verified locally in your browser.",
  }),
  Object.freeze({
    id: "numbers-precision",
    label: "Digits & Proper Nouns",
    text: "Flight forty two from London will arrive at gate seven in fifteen minutes with clear autumn visibility.",
  }),
]);

// ── General Math & Tag Helpers ───────────────────────────────────────────────

export function clamp(value, min, max) {
  const n = Number(value);
  if (!Number.isFinite(n)) return min;
  return Math.max(min, Math.min(max, n));
}

export function getReferenceClip(id) {
  return REFERENCE_CLIPS.find((c) => c.id === id) || REFERENCE_CLIPS[0];
}

export function getScriptPreset(id) {
  return SCRIPT_PRESETS.find((s) => s.id === id) || SCRIPT_PRESETS[0];
}

export function extractParalinguisticTags(text) {
  const matches = String(text ?? "").match(/\[[a-zA-Z ]+\]/g) || [];
  return matches
    .map((m) => m.toLowerCase())
    .filter((m) => KNOWN_TAG_SET.has(m));
}

export function stripParalinguisticTags(text) {
  return String(text ?? "")
    .replace(/\[[a-zA-Z ]+\]/g, (hit) => (KNOWN_TAG_SET.has(hit.toLowerCase()) ? " " : hit))
    .replace(/\s+([,.;:!?])/g, "$1")
    .replace(/\s+/g, " ")
    .trim();
}

export function insertTagAtCursor(text, tag, selStart = null, selEnd = null) {
  const src = String(text ?? "");
  const cleanTag = String(tag ?? "").trim();
  if (!cleanTag) return { text: src, cursor: src.length };
  const start = selStart == null ? src.length : clamp(Math.trunc(selStart), 0, src.length);
  const end = selEnd == null ? start : clamp(Math.trunc(selEnd), start, src.length);
  const before = src.slice(0, start);
  const after = src.slice(end);
  const needLeadSpace = before.length > 0 && !/\s$/.test(before);
  const needTrailSpace = after.length > 0 && !/^[\s,.;:!?]/.test(after);
  const insert = `${needLeadSpace ? " " : ""}${cleanTag}${needTrailSpace ? " " : ""}`;
  return {
    text: `${before}${insert}${after}`,
    cursor: before.length + insert.length,
  };
}

// ── Audio DSP, WAV Codec, Resampling & Perturbations ─────────────────────────

export function countNonFinite(samples) {
  if (!samples || typeof samples.length !== "number") return 0;
  let bad = 0;
  for (let i = 0; i < samples.length; i++) {
    if (!Number.isFinite(samples[i])) bad += 1;
  }
  return bad;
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

export function resampleLinear(samples, srcRate, dstRate) {
  const from = Number(srcRate);
  const to = Number(dstRate);
  if (!Number.isFinite(from) || from <= 0 || !Number.isFinite(to) || to <= 0) {
    throw new Error(`Sample rates must be positive (got ${srcRate} -> ${dstRate}).`);
  }
  if (!samples || !samples.length) return new Float32Array(0);
  if (from === to) return Float32Array.from(samples);
  const ratio = from / to;
  const outLen = Math.max(1, Math.round(samples.length / ratio));
  const out = new Float32Array(outLen);
  const last = samples.length - 1;
  for (let i = 0; i < outLen; i++) {
    const pos = i * ratio;
    const i0 = Math.min(last, Math.floor(pos));
    const i1 = Math.min(last, i0 + 1);
    const frac = pos - i0;
    const s0 = Number.isFinite(samples[i0]) ? samples[i0] : 0;
    const s1 = Number.isFinite(samples[i1]) ? samples[i1] : s0;
    out[i] = s0 + (s1 - s0) * frac;
  }
  return out;
}

export function trimAudioWindow(samples, sampleRate, startSec, endSec) {
  if (!samples || !samples.length) return new Float32Array(0);
  const dur = samples.length / sampleRate;
  const s = clamp(startSec, 0, Math.max(0, dur - 0.1));
  const e = clamp(endSec, s + 0.1, dur);
  const i0 = Math.floor(s * sampleRate);
  const i1 = Math.min(samples.length, Math.ceil(e * sampleRate));
  return Float32Array.from(samples.subarray(i0, i1));
}

export function deriveCleanSpeechWindow(segments, durationSec, maxSec = 5.5) {
  const dur = Math.max(0.1, Number(durationSec) || 0.1);
  const cap = clamp(maxSec, MIN_REF_SECONDS, MAX_REF_SECONDS);
  const valid = (segments || []).filter(
    (s) => Number.isFinite(s?.start) && Number.isFinite(s?.end) && s.end > s.start,
  );
  if (!valid.length) {
    return {
      startSec: 0,
      endSec: Math.round(Math.min(dur, cap) * 100) / 100,
      speechSec: 0,
      speechCount: 0,
    };
  }
  const firstStart = clamp(valid[0].start, 0, dur);
  let chosenEnd = clamp(valid[valid.length - 1].end, firstStart + 0.2, dur);
  if (chosenEnd - firstStart > cap) {
    // Prefer the end of the last segment fitting inside [firstStart, firstStart + cap].
    let fitEnd = firstStart + cap;
    for (const seg of valid) {
      if (seg.start >= firstStart && seg.end <= firstStart + cap) {
        fitEnd = seg.end;
      }
    }
    chosenEnd = clamp(fitEnd, Math.min(dur, firstStart + MIN_REF_SECONDS), Math.min(dur, firstStart + cap));
  }
  if (chosenEnd - firstStart < MIN_REF_SECONDS && dur >= MIN_REF_SECONDS) {
    chosenEnd = Math.min(dur, firstStart + MIN_REF_SECONDS);
  }
  const speechSec = valid.reduce((acc, s) => acc + Math.max(0, s.end - s.start), 0);
  return {
    startSec: Math.round(firstStart * 100) / 100,
    endSec: Math.round(chosenEnd * 100) / 100,
    speechSec: Math.round(speechSec * 100) / 100,
    speechCount: valid.length,
  };
}

export function computeAudioStats(samples, sampleRate = SAMPLE_RATE) {
  if (!samples || !samples.length) {
    return {
      sampleCount: 0,
      durationSec: 0,
      rms: 0,
      peak: 0,
      rmsDbfs: -Infinity,
      peakDbfs: -Infinity,
      nan: 0,
      finite: true,
    };
  }
  let sumSq = 0;
  let peak = 0;
  let nan = 0;
  for (let i = 0; i < samples.length; i++) {
    const v = samples[i];
    if (!Number.isFinite(v)) {
      nan += 1;
      continue;
    }
    sumSq += v * v;
    const a = Math.abs(v);
    if (a > peak) peak = a;
  }
  const rms = Math.sqrt(sumSq / samples.length);
  const rmsDbfs = rms > 1e-8 ? Math.round(20 * Math.log10(rms) * 10) / 10 : -80;
  const peakDbfs = peak > 1e-8 ? Math.round(20 * Math.log10(peak) * 10) / 10 : -80;
  return {
    sampleCount: samples.length,
    durationSec: Math.round((samples.length / sampleRate) * 1000) / 1000,
    rms: Math.round(rms * 10000) / 10000,
    peak: Math.round(peak * 10000) / 10000,
    rmsDbfs,
    peakDbfs,
    nan,
    finite: nan === 0,
  };
}

export function computeWaveformPeaks(samples, bucketCount = 128) {
  const n = Math.max(1, Math.trunc(bucketCount));
  const peaks = new Float32Array(n);
  if (!samples || !samples.length) return peaks;
  const step = samples.length / n;
  for (let b = 0; b < n; b++) {
    const s = Math.floor(b * step);
    const e = Math.min(samples.length, Math.max(s + 1, Math.floor((b + 1) * step)));
    let maxVal = 0;
    for (let i = s; i < e; i++) {
      const a = Math.abs(samples[i]);
      if (Number.isFinite(a) && a > maxVal) maxVal = a;
    }
    peaks[b] = maxVal;
  }
  return peaks;
}

/** Deterministic Mulberry32 PRNG for repeatable acoustic noise stress tests. */
export function mulberry32(seed = 1337) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Mix deterministic white Gaussian noise into mono PCM calibrated to target SNR (dB). */
export function addGaussianNoiseSnr(samples, snrDb = 10, seed = 2026) {
  if (!samples || !samples.length) return new Float32Array(0);
  const stats = computeAudioStats(samples);
  const sigRms = Math.max(stats.rms, 1e-4);
  const targetNoiseRms = sigRms / Math.pow(10, clamp(snrDb, -5, 45) / 20);
  const rng = mulberry32(seed);
  const out = new Float32Array(samples.length);
  for (let i = 0; i < samples.length; i += 2) {
    const u1 = Math.max(1e-7, rng());
    const u2 = rng();
    const mag = Math.sqrt(-2 * Math.log(u1));
    const z0 = mag * Math.cos(2 * Math.PI * u2);
    const z1 = mag * Math.sin(2 * Math.PI * u2);
    out[i] = clamp(samples[i] + z0 * targetNoiseRms, -1, 1);
    if (i + 1 < samples.length) {
      out[i + 1] = clamp(samples[i + 1] + z1 * targetNoiseRms, -1, 1);
    }
  }
  return out;
}

/** Simple 1st-order cascaded telephone bandpass (300–3400 Hz) for noisy/channel stress tests. */
export function applyTelephoneBandpass(samples, sampleRate = SAMPLE_RATE) {
  if (!samples || !samples.length) return new Float32Array(0);
  const dt = 1 / sampleRate;
  const hpRc = 1 / (2 * Math.PI * 300);
  const hpAlpha = hpRc / (hpRc + dt);
  const lpRc = 1 / (2 * Math.PI * 3400);
  const lpAlpha = dt / (lpRc + dt);

  const hp = new Float32Array(samples.length);
  let prevIn = 0;
  let prevHp = 0;
  for (let i = 0; i < samples.length; i++) {
    const x = Number.isFinite(samples[i]) ? samples[i] : 0;
    const y = hpAlpha * (prevHp + x - prevIn);
    hp[i] = y;
    prevIn = x;
    prevHp = y;
  }
  const out = new Float32Array(samples.length);
  let prevLp = 0;
  for (let i = 0; i < hp.length; i++) {
    prevLp = prevLp + lpAlpha * (hp[i] - prevLp);
    out[i] = clamp(prevLp, -1, 1);
  }
  return out;
}

/** In-place iterative radix-2 Cooley-Tukey FFT (power-of-2 length). */
export function fftRadix2(re, im) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      let tmp = re[i];
      re[i] = re[j];
      re[j] = tmp;
      tmp = im[i];
      im[i] = im[j];
      im[j] = tmp;
    }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = (-2 * Math.PI) / len;
    const wLenRe = Math.cos(ang);
    const wLenIm = Math.sin(ang);
    const half = len >> 1;
    for (let i = 0; i < n; i += len) {
      let wRe = 1;
      let wIm = 0;
      for (let j = 0; j < half; j++) {
        const uRe = re[i + j];
        const uIm = im[i + j];
        const vRe = re[i + j + half] * wRe - im[i + j + half] * wIm;
        const vIm = re[i + j + half] * wIm + im[i + j + half] * wRe;
        re[i + j] = uRe + vRe;
        im[i + j] = uIm + vIm;
        re[i + j + half] = uRe - vRe;
        im[i + j + half] = uIm - vIm;
        const nextRe = wRe * wLenRe - wIm * wLenIm;
        wIm = wRe * wLenIm + wIm * wLenRe;
        wRe = nextRe;
      }
    }
  }
}

/**
 * Compute a normalized log-magnitude STFT spectrogram and mean spectral centroid (Hz)
 * directly from real 24 kHz mono PCM output (zero external dependencies).
 */
export function computeLogSpectrogram(
  samples,
  { sampleRate = SAMPLE_RATE, fftSize = 512, maxFrames = 96, maxBins = 64 } = {},
) {
  const nBins = Math.min(fftSize >> 1, Math.max(8, Math.trunc(maxBins)));
  if (!samples || samples.length < fftSize) {
    return {
      frames: 0,
      bins: nBins,
      data: new Float32Array(0),
      centroidHz: 0,
      nyquistHz: sampleRate / 2,
      maxDisplayedHz: Math.round((nBins / (fftSize >> 1)) * (sampleRate / 2)),
    };
  }
  const nFrames = Math.max(1, Math.min(maxFrames, Math.floor((samples.length - fftSize) / (fftSize >> 2)) + 1));
  const hop = nFrames > 1 ? Math.max(1, Math.floor((samples.length - fftSize) / (nFrames - 1))) : 1;
  const win = new Float32Array(fftSize);
  for (let i = 0; i < fftSize; i++) {
    win[i] = 0.5 * (1 - Math.cos((2 * Math.PI * i) / (fftSize - 1)));
  }

  const re = new Float32Array(fftSize);
  const im = new Float32Array(fftSize);
  const rawDb = new Float32Array(nFrames * nBins);
  let maxDb = -120;
  let weightedFreqSum = 0;
  let magSum = 0;
  const binHz = sampleRate / fftSize;

  for (let f = 0; f < nFrames; f++) {
    const start = f * hop;
    for (let i = 0; i < fftSize; i++) {
      const s = samples[start + i];
      re[i] = (Number.isFinite(s) ? s : 0) * win[i];
      im[i] = 0;
    }
    fftRadix2(re, im);
    const base = f * nBins;
    for (let b = 0; b < nBins; b++) {
      const mag = Math.hypot(re[b], im[b]) / fftSize;
      const db = 20 * Math.log10(mag + 1e-6);
      rawDb[base + b] = db;
      if (db > maxDb) maxDb = db;
      if (b > 0) {
        weightedFreqSum += mag * (b * binHz);
        magSum += mag;
      }
    }
  }

  const floorDb = maxDb - 65;
  const data = new Float32Array(rawDb.length);
  for (let i = 0; i < rawDb.length; i++) {
    data[i] = clamp((rawDb[i] - floorDb) / 65, 0, 1);
  }
  const centroidHz = magSum > 1e-9 ? Math.round(weightedFreqSum / magSum) : 0;

  return {
    frames: nFrames,
    bins: nBins,
    data,
    centroidHz,
    nyquistHz: sampleRate / 2,
    maxDisplayedHz: Math.round(nBins * binHz),
  };
}

/** Parse RIFF/WAVE PCM (8/16/24/32-bit int or 32-bit IEEE float) to mono Float32Array at targetRate. */
export function parseWavToMono(arrayBuffer, targetRate = SAMPLE_RATE) {
  if (!arrayBuffer || arrayBuffer.byteLength < 44) {
    throw new Error("Audio file is too small to be a valid WAV container.");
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
  let fmt = 0;
  let channels = 0;
  let sampleRate = 0;
  let bits = 0;
  let dataOff = -1;
  let dataSize = 0;
  let off = 12;
  while (off + 8 <= dv.byteLength) {
    const id = tag(off);
    const sz = dv.getUint32(off + 4, true);
    const pStart = off + 8;
    const avail = Math.max(0, dv.byteLength - pStart);
    const bounded = Math.min(sz, avail);
    if (id === "fmt " && bounded >= 16) {
      fmt = dv.getUint16(pStart, true);
      channels = dv.getUint16(pStart + 2, true);
      sampleRate = dv.getUint32(pStart + 4, true);
      bits = dv.getUint16(pStart + 14, true);
      if (fmt === 0xfffe && bounded >= 40) {
        fmt = dv.getUint16(pStart + 24, true);
      }
    } else if (id === "data") {
      dataOff = pStart;
      dataSize = bounded;
      break;
    }
    off = pStart + sz + (sz & 1);
  }
  if (!channels || !sampleRate || dataOff < 0) {
    throw new Error("WAV header is missing fmt or data chunks.");
  }
  const isPcm = fmt === 1;
  const isFloat = fmt === 3;
  if (!isPcm && !isFloat) {
    throw new Error(`Compressed WAV format (${fmt}) requires browser AudioContext decoding.`);
  }
  if (isPcm && ![8, 16, 24, 32].includes(bits)) {
    throw new Error(`Unsupported WAV PCM bit depth (${bits}-bit).`);
  }
  if (isFloat && bits !== 32) {
    throw new Error(`Unsupported WAV float bit depth (${bits}-bit).`);
  }
  const bps = bits / 8;
  const frameBytes = bps * channels;
  const frames = Math.floor(dataSize / frameBytes);
  const mono = new Float32Array(frames);
  for (let f = 0; f < frames; f++) {
    let acc = 0;
    const base = dataOff + f * frameBytes;
    for (let ch = 0; ch < channels; ch++) {
      const p = base + ch * bps;
      let s = 0;
      if (isFloat) s = dv.getFloat32(p, true);
      else if (bits === 8) s = (dv.getUint8(p) - 128) / 128;
      else if (bits === 16) s = dv.getInt16(p, true) / 32768;
      else if (bits === 24) {
        let v = dv.getUint8(p) | (dv.getUint8(p + 1) << 8) | (dv.getUint8(p + 2) << 16);
        if (v & 0x800000) v |= ~0xffffff;
        s = v / 8388608;
      } else if (bits === 32) {
        s = dv.getInt32(p, true) / 2147483648;
      }
      acc += Number.isFinite(s) ? s : 0;
    }
    mono[f] = acc / channels;
  }
  const pcm = targetRate === sampleRate ? mono : resampleLinear(mono, sampleRate, targetRate);
  return {
    pcm: sanitizePcm(pcm).pcm,
    sourceSampleRate: sampleRate,
    sampleRate: targetRate,
    durationSec: Math.round((pcm.length / targetRate) * 1000) / 1000,
  };
}

export function encodeWavPcm16(samples, sampleRate = SAMPLE_RATE) {
  const n = samples?.length || 0;
  const buf = new ArrayBuffer(44 + n * 2);
  const dv = new DataView(buf);
  const writeAscii = (off, str) => {
    for (let i = 0; i < str.length; i++) dv.setUint8(off + i, str.charCodeAt(i));
  };
  writeAscii(0, "RIFF");
  dv.setUint32(4, 36 + n * 2, true);
  writeAscii(8, "WAVE");
  writeAscii(12, "fmt ");
  dv.setUint32(16, 16, true);
  dv.setUint16(20, 1, true);
  dv.setUint16(22, 1, true);
  dv.setUint32(24, sampleRate, true);
  dv.setUint32(28, sampleRate * 2, true);
  dv.setUint16(32, 2, true);
  dv.setUint16(34, 16, true);
  writeAscii(36, "data");
  dv.setUint32(40, n * 2, true);
  let off = 44;
  for (let i = 0; i < n; i++) {
    const v = Number.isFinite(samples[i]) ? clamp(samples[i], -1, 1) : 0;
    dv.setInt16(off, v < 0 ? Math.round(v * 0x8000) : Math.round(v * 0x7fff), true);
    off += 2;
  }
  return buf;
}

// ── Timeline Stitching & SRT Subtitles ───────────────────────────────────────

export function stitchScriptTakes(takes, sampleRate = SAMPLE_RATE, gapSec = 0.35) {
  const ready = (takes || []).filter((t) => t?.pcm && t.pcm.length > 0);
  if (!ready.length) {
    return { pcm: new Float32Array(0), sampleRate, durationSec: 0, segments: [] };
  }
  const gapSamples = Math.max(0, Math.round(clamp(gapSec, 0, 2.0) * sampleRate));
  let total = 0;
  for (let i = 0; i < ready.length; i++) {
    total += ready[i].pcm.length + (i < ready.length - 1 ? gapSamples : 0);
  }
  const pcm = new Float32Array(total);
  const segments = [];
  let off = 0;
  for (let i = 0; i < ready.length; i++) {
    const t = ready[i];
    pcm.set(t.pcm, off);
    const startSec = off / sampleRate;
    const endSec = (off + t.pcm.length) / sampleRate;
    segments.push({
      lineId: t.lineId || t.id || `line-${i + 1}`,
      index: i + 1,
      speaker: t.speaker || `LINE ${i + 1}`,
      text: t.text || "",
      startSec,
      endSec,
      durationSec: endSec - startSec,
      rtf: Number(t.rtf) || 0,
      cachedSpeaker: Boolean(t.cachedSpeaker),
    });
    off += t.pcm.length + (i < ready.length - 1 ? gapSamples : 0);
  }
  return {
    pcm,
    sampleRate,
    durationSec: total / sampleRate,
    segments,
  };
}

export function formatTimecode(sec) {
  const s = Math.max(0, Number(sec) || 0);
  const mins = Math.floor(s / 60);
  const rem = s - mins * 60;
  return `${String(mins).padStart(2, "0")}:${rem.toFixed(1).padStart(4, "0")}`;
}

export function formatSrtTimestamp(sec) {
  const totalMs = Math.max(0, Math.round((Number(sec) || 0) * 1000));
  const hrs = Math.floor(totalMs / 3600000);
  const mins = Math.floor((totalMs % 3600000) / 60000);
  const secs = Math.floor((totalMs % 60000) / 1000);
  const ms = totalMs % 1000;
  return `${String(hrs).padStart(2, "0")}:${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")},${String(ms).padStart(3, "0")}`;
}

export function buildSrtFromSegments(segments) {
  if (!Array.isArray(segments) || !segments.length) return "";
  return segments
    .map((seg, idx) => {
      const cleanLine = stripParalinguisticTags(seg.text || "") || String(seg.text || "").trim();
      const speaker = String(seg.speaker || "").trim();
      const caption = speaker ? `${speaker}: ${cleanLine}` : cleanLine;
      return `${idx + 1}\n${formatSrtTimestamp(seg.startSec)} --> ${formatSrtTimestamp(seg.endSec)}\n${caption}\n`;
    })
    .join("\n");
}

// ── Round-Trip Intelligibility WER / CER Alignment (Multi-Model) ─────────────

export function normalizeWordsForWer(text) {
  const stripped = stripParalinguisticTags(text)
    .normalize("NFKC")
    .toLowerCase()
    .replace(/['\u2019](?=[a-z])/g, "'")
    .replace(/[^a-z0-9'\s]/g, " ")
    .replace(/\s+/g, " ")
    .trim();
  return stripped ? stripped.split(" ") : [];
}

/**
 * Compute exact Word Error Rate (WER), Character Error Rate (CER), and token alignment ops
 * between target script text (tags stripped) and Moonshine Tiny round-trip ASR transcript.
 */
export function computeRoundTripWer(referenceText, hypothesisText) {
  const refWords = normalizeWordsForWer(referenceText);
  const hypWords = normalizeWordsForWer(hypothesisText);
  const m = refWords.length;
  const n = hypWords.length;

  const dp = Array.from({ length: m + 1 }, () => new Int32Array(n + 1));
  const bt = Array.from({ length: m + 1 }, () => new Uint8Array(n + 1)); // 0=ok,1=sub,2=del,3=ins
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
      if (refWords[i - 1] === hypWords[j - 1]) {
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

  const alignment = [];
  let i = m;
  let j = n;
  let matches = 0;
  let substitutions = 0;
  let deletions = 0;
  let insertions = 0;
  while (i > 0 || j > 0) {
    const op = bt[i][j];
    if (i > 0 && j > 0 && op === 0) {
      alignment.push({ op: "match", ref: refWords[i - 1], hyp: hypWords[j - 1] });
      matches += 1;
      i -= 1;
      j -= 1;
    } else if (i > 0 && j > 0 && op === 1) {
      alignment.push({ op: "sub", ref: refWords[i - 1], hyp: hypWords[j - 1] });
      substitutions += 1;
      i -= 1;
      j -= 1;
    } else if (i > 0 && (j === 0 || op === 2)) {
      alignment.push({ op: "del", ref: refWords[i - 1], hyp: "" });
      deletions += 1;
      i -= 1;
    } else {
      alignment.push({ op: "ins", ref: "", hyp: hypWords[j - 1] });
      insertions += 1;
      j -= 1;
    }
  }
  alignment.reverse();

  const edits = dp[m][n];
  const wer = m > 0 ? edits / m : n > 0 ? 1 : 0;
  const wordAccuracy = Math.max(0, 1 - wer);

  // Character Error Rate over normalized strings
  const refChars = refWords.join(" ");
  const hypChars = hypWords.join(" ");
  const cm = refChars.length;
  const cn = hypChars.length;
  let prevRow = new Int32Array(cn + 1);
  let curRow = new Int32Array(cn + 1);
  for (let c = 0; c <= cn; c++) prevRow[c] = c;
  for (let r = 1; r <= cm; r++) {
    curRow[0] = r;
    for (let c = 1; c <= cn; c++) {
      const cost = refChars[r - 1] === hypChars[c - 1] ? 0 : 1;
      curRow[c] = Math.min(prevRow[c] + 1, curRow[c - 1] + 1, prevRow[c - 1] + cost);
    }
    const tmp = prevRow;
    prevRow = curRow;
    curRow = tmp;
  }
  const cer = cm > 0 ? prevRow[cn] / cm : cn > 0 ? 1 : 0;

  return {
    refWords,
    hypWords,
    refWordCount: m,
    hypWordCount: n,
    matches,
    substitutions,
    deletions,
    insertions,
    edits,
    wer: Math.round(wer * 10000) / 10000,
    werPct: Math.round(wer * 1000) / 10,
    cer: Math.round(cer * 10000) / 10000,
    cerPct: Math.round(cer * 1000) / 10,
    wordAccuracyPct: Math.round(wordAccuracy * 1000) / 10,
    alignment,
  };
}

// ── OWASP Formula-Safe RFC 4180 CSV & JSON Exporters ─────────────────────────

export function escapeCsvCell(value) {
  let s = String(value ?? "");
  if (/^[\s]*[=+\-@\t\r]/.test(s)) {
    s = `'${s}`;
  }
  if (/[",\r\n]/.test(s)) {
    return `"${s.replace(/"/g, '""')}"`;
  }
  return s;
}

export function formatExportCsv(rows, columns) {
  const cols = Array.isArray(columns) ? columns : [];
  const header = cols.map(escapeCsvCell).join(",");
  const body = (rows || []).map((row) => cols.map((c) => escapeCsvCell(row?.[c])).join(","));
  return `${[header, ...body].join("\r\n")}\r\n`;
}

export function formatExportJson(payload) {
  return JSON.stringify(
    {
      schema: "webai.chatterbox-turbo-telemetry.v1",
      generatedAt: new Date().toISOString(),
      upstreamModel: UPSTREAM_MODEL,
      onnxRepo: ONNX_REPO,
      commit: MODEL_COMMIT,
      license: LICENSE_NAME,
      sampleRate: SAMPLE_RATE,
      ...payload,
    },
    null,
    2,
  );
}
