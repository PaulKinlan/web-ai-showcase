// Pure, zero-DOM core for models/gemma-4-e2b-it-qat-mobile-onnx/ — verified HF Hub constants,
// Gemma 4 soft-token estimators, chat-message builder (audio → image → text order), reasoning-channel
// parser, deterministic audio DSP (resample / WAV parse / procedural silence + noise), Silero VAD trim
// maths, grounded-faithfulness scoring, ladder presets, and OWASP formula-safe CSV / Markdown / JSON
// exports. Node 22 unit tests import this file directly (no DOM, no network).

// ── Verified identity (HF API, revision a7f19b0ab28252b77cea830f52b8290b2479c87d) ───────────────
export const SLUG = "gemma-4-e2b-it-qat-mobile-onnx";
export const NAME = "Gemma 4 E2B Instruct QAT Mobile";
export const ONNX_REPO = "onnx-community/gemma-4-E2B-it-qat-mobile-ONNX";
export const BASE_MODEL = "google/gemma-4-E2B-it-qat-mobile-transformers";
export const HF_REVISION = "a7f19b0ab28252b77cea830f52b8290b2479c87d";
export const TASK = "any-to-any";
export const MODALITY = "multimodal";
export const FAMILY = "gemma-e2b-it-qat-mobile";
export const LICENSE_SPDX = "apache-2.0";
export const LICENSE_NAME = "Apache-2.0";
export const LICENSE_URL = "https://ai.google.dev/gemma/docs/gemma_4_license";
export const MODEL_TYPE = "gemma4";
export const ARCHITECTURE = "Gemma4ForConditionalGeneration";
export const PROCESSOR_CLASS = "Gemma4Processor";
export const TRANSFORMERS_VERSION = "4.3.2";
export const DTYPE_LABEL = "q2f16 / fp16 (WebGPU)";

// Decimal bytes from /api/models/<id>?blobs=true (graph .onnx + .onnx_data sidecar per subgraph).
export const EMBED_TOKENS_BYTES = 1_296_569_715; // embed_tokens_q2f16.onnx 5,491 + _data 1,296,564,224
export const DECODER_BYTES = 995_428_624; // decoder_model_merged_q2f16.onnx 807,184 + _data 994,621,440
export const VISION_ENCODER_BYTES = 187_494_915; // vision_encoder_fp16.onnx 222,019 + _data 187,272,896
export const AUDIO_ENCODER_BYTES = 92_258_271; // audio_encoder_q2f16.onnx 327,391 + _data 91,930,880
export const TOKENIZER_AND_CONFIG_BYTES = 32_197_921; // tokenizer.json + chat_template + 5 configs
export const TOTAL_BYTES =
  EMBED_TOKENS_BYTES + DECODER_BYTES + VISION_ENCODER_BYTES + AUDIO_ENCODER_BYTES + TOKENIZER_AND_CONFIG_BYTES;
export const CATALOGUE_SIZE_MB = Number((TOTAL_BYTES / 1e6).toFixed(1)); // 2603.9

export const SUBGRAPHS = Object.freeze([
  Object.freeze({ id: "embed_tokens", file: "onnx/embed_tokens_q2f16.onnx", dtype: "q2f16", bytes: EMBED_TOKENS_BYTES }),
  Object.freeze({ id: "decoder_model_merged", file: "onnx/decoder_model_merged_q2f16.onnx", dtype: "q2f16", bytes: DECODER_BYTES }),
  Object.freeze({ id: "vision_encoder", file: "onnx/vision_encoder_fp16.onnx", dtype: "fp16", bytes: VISION_ENCODER_BYTES }),
  Object.freeze({ id: "audio_encoder", file: "onnx/audio_encoder_q2f16.onnx", dtype: "q2f16", bytes: AUDIO_ENCODER_BYTES }),
  Object.freeze({ id: "tokenizer", file: "tokenizer.json + configs", dtype: "json", bytes: TOKENIZER_AND_CONFIG_BYTES }),
]);

// config.json facts
export const TEXT_LAYERS = 35;
export const FULL_ATTENTION_LAYERS = 7;
export const SLIDING_WINDOW = 512;
export const HIDDEN_SIZE = 1536;
export const PER_LAYER_INPUT_SIZE = 256;
export const VOCAB_SIZE = 262_144;
export const MAX_CONTEXT = 131_072;
export const NUM_ATTENTION_HEADS = 8;
export const NUM_KV_HEADS = 1;
export const KV_SHARED_LAYERS = 20;
export const VISION_LAYERS = 16;
export const VISION_HIDDEN = 768;
export const AUDIO_LAYERS = 12;
export const AUDIO_HIDDEN = 1024;

// Special tokens
export const IMAGE_TOKEN_ID = 258880;
export const AUDIO_TOKEN_ID = 258881;
export const BOI_TOKEN_ID = 255999;
export const EOI_TOKEN_ID = 258882;
export const BOA_TOKEN_ID = 256000;
export const EOA_TOKEN_ID = 258883;

// Processor facts (processor_config.json)
export const AUDIO_SAMPLE_RATE = 16000;
export const AUDIO_MS_PER_TOKEN = 40;
export const AUDIO_MAX_TOKENS = 750; // 30 s
export const AUDIO_MAX_SECONDS = 30;
export const IMAGE_PATCH_SIZE = 16;
export const IMAGE_POOLING_KERNEL = 3;
export const IMAGE_MAX_SOFT_TOKENS = 280;
// Gemma4ImageProcessor reads `max_soft_tokens` per call, so the worker can lower the vision budget
// (the same class runs at 70 tokens/frame for video). Small inputs are UPSCALED to fill the budget,
// so resolution alone never changes the <|image|> count — the budget does.
export const IMAGE_TOKEN_BUDGETS = Object.freeze([70, 140, 280]);

export const DEFAULT_MAX_NEW_TOKENS = 160;
export const MIN_NEW_TOKENS = 32;
export const MAX_NEW_TOKENS = 384;
export const MAX_IMAGE_UPLOAD_BYTES = 20 * 1024 * 1024;
export const MAX_AUDIO_UPLOAD_BYTES = 24 * 1024 * 1024;
export const MAX_MIC_SECONDS = 15;

// Stage 1 (multi-model) — reused ../silero-vad/worker.js
export const SILERO_VAD_REPO = "onnx-community/silero-vad";
export const SILERO_VAD_SIZE_MB = 2.2;
export const COMBINED_PIPELINE_MB = Number((CATALOGUE_SIZE_MB + SILERO_VAD_SIZE_MB).toFixed(1)); // 2606.1

export const WEBGPU_REQUIREMENT_NOTE =
  "All 4 upstream subgraphs ship WebGPU-only q2f16/fp16 weights (transformers.js_config.device = webgpu); " +
  "there is no CPU/WASM build, so CPU-only browsers get an honest needs-WebGPU state.";

// ── Ledgered media (zero new binaries) ─────────────────────────────────────────────────────────
export const AUDIO_CLIPS = Object.freeze([
  Object.freeze({
    id: "jfk",
    label: "JFK inaugural (11.0 s)",
    path: "../whisper-speech-to-text/jfk.wav",
    durationSec: 11.0,
    reference: "And so my fellow Americans, ask not what your country can do for you, ask what you can do for your country.",
    keywords: Object.freeze(["ask not", "country", "fellow americans"]),
    attribution: "John F. Kennedy inaugural address excerpt, 20 Jan 1961 (public-domain U.S. government work; models/whisper-speech-to-text/jfk.wav)",
    license: "Public-Domain",
  }),
  Object.freeze({
    id: "libri",
    label: "LibriSpeech narration (4.9 s)",
    path: "../whisper-speech-to-text/libri-61-70968-0000-16k-mono.wav",
    durationSec: 4.9,
    reference: "He began a confused complaint against the wizard, who had vanished behind the curtain on the left.",
    keywords: Object.freeze(["wizard", "curtain", "left"]),
    attribution: "LibriSpeech test-clean 61-70968-0000 (Panayotov et al., OpenSLR SLR12, CC BY 4.0; models/whisper-speech-to-text/)",
    license: "CC-BY-4.0",
  }),
]);

export const IMAGE_ASSETS = Object.freeze([
  Object.freeze({
    id: "statistics-chart",
    kind: "asset",
    label: "Bar chart photo",
    file: "statistics-chart.webp",
    attribution: "User:Dcrjsr — Easy-choice votes vertBarChart.jpg — Wikimedia Commons — CC BY-SA 3.0",
    license: "CC-BY-SA-3.0",
  }),
  Object.freeze({
    id: "bicycle-object",
    kind: "asset",
    label: "Bike in snow",
    file: "bicycle-object.webp",
    attribution: "Ingolfson — Mountain Bike In The Snow.jpg — Wikimedia Commons — Public Domain",
    license: "Public-Domain",
  }),
  Object.freeze({
    id: "fruit-still-life",
    kind: "asset",
    label: "Citrus still life",
    file: "fruit-still-life.webp",
    attribution: "Scott Bauer, USDA — Citrus fruits.jpg — Wikimedia Commons — Public Domain",
    license: "Public-Domain",
  }),
]);

// First-party zero-person procedural Canvas plates (drawn in gemma4.js; MIT, no people, no binaries).
export const PLATES = Object.freeze([
  Object.freeze({ id: "station-board", label: "Solar station plate", facts: Object.freeze({ station: "ALPINE SOLAR STATION B-07", battery: "94%", output: "3.8 kW", temp: "18.4°C", fuse: "CHECK" }) }),
  Object.freeze({ id: "pump-gauge", label: "Pump P-14 gauge", facts: Object.freeze({ asset: "PUMP P-14", pressure: "6.2 bar", limit: "6.0 bar", status: "OVER LIMIT", valve: "V-3 OPEN" }) }),
  Object.freeze({ id: "panel-label", label: "Breaker panel EP-2", facts: Object.freeze({ asset: "PANEL EP-2", breaker: "B12", rating: "32 A", status: "TRIPPED", load: "HVAC-2" }) }),
  Object.freeze({ id: "roof-hatch", label: "Roof hatch RH-9", facts: Object.freeze({ asset: "ROOF HATCH RH-9", seal: "CRACKED", rail: "MISSING BOLT", status: "UNSAFE" }) }),
  Object.freeze({ id: "wizard-sign", label: "Contradiction sign", facts: Object.freeze({ sign: "THE WIZARD VANISHED BEHIND THE CURTAIN ON THE RIGHT", side: "RIGHT" }) }),
  Object.freeze({ id: "revenue-chart", label: "Quarterly chart", facts: Object.freeze({ title: "ACME CLOUD 2026 REVENUE", q1: "$124k", q2: "$168k", q3: "$152k", q4: "$215k", peak: "Q4" }) }),
]);

export function getPlate(id) {
  return PLATES.find((p) => p.id === id) || null;
}
export function getAudioClip(id) {
  return AUDIO_CLIPS.find((c) => c.id === id) || null;
}

// ── Overview presets (combine all 3 modalities) ────────────────────────────────────────────────
export const OVERVIEW_PRESETS = Object.freeze([
  Object.freeze({
    id: "omni-station",
    label: "Omni brief",
    modalities: Object.freeze(["text", "image", "audio"]),
    image: "station-board",
    audio: "jfk",
    prompt: "First transcribe the spoken sentence in the audio. Then read the station name and the battery charge from the image.",
    expect: Object.freeze(["country", "b-07", "94"]),
    enableThinking: false,
  }),
  Object.freeze({
    id: "omni-wizard",
    label: "Audio vs sign",
    modalities: Object.freeze(["text", "image", "audio"]),
    image: "wizard-sign",
    audio: "libri",
    prompt: "Which side does the narrator in the audio say the wizard vanished on? Which side does the sign say? Do they agree?",
    expect: Object.freeze(["left", "right"]),
    enableThinking: false,
  }),
  Object.freeze({
    id: "vision-chart",
    label: "Chart VQA",
    modalities: Object.freeze(["text", "image"]),
    image: "revenue-chart",
    audio: null,
    prompt: "Which quarter has the highest revenue and what is its value? Answer in one sentence.",
    expect: Object.freeze(["q4", "215"]),
    enableThinking: false,
  }),
  Object.freeze({
    id: "audio-memo",
    label: "Voice memo",
    modalities: Object.freeze(["text", "audio"]),
    image: null,
    audio: "libri",
    prompt: "Transcribe this audio exactly, then give a one-sentence summary.",
    expect: Object.freeze(["wizard", "curtain"]),
    enableThinking: false,
  }),
  Object.freeze({
    id: "photo-bike",
    label: "Photo VQA",
    modalities: Object.freeze(["text", "image"]),
    image: "bicycle-object",
    audio: null,
    prompt: "What is the main object in this photo and what is the weather like? Answer in two short sentences.",
    expect: Object.freeze(["bicycle", "snow"]),
    enableThinking: false,
  }),
  Object.freeze({
    id: "think-math",
    label: "Thinking trace",
    modalities: Object.freeze(["text"]),
    image: null,
    audio: null,
    prompt: "A train travels 90 km in 1.5 hours. What is its average speed in km/h? Give a brief final answer.",
    expect: Object.freeze(["60"]),
    enableThinking: true,
  }),
]);

// ── Basics ablation (unimodal → bimodal → trimodal) ────────────────────────────────────────────
export const ABLATION_MODES = Object.freeze([
  Object.freeze({ id: "text", label: "Text-only", image: null, audio: null, thinking: false, prompt: "In one sentence, what does a solar charge controller do?", expect: Object.freeze(["battery", "charg"]) }),
  Object.freeze({ id: "think", label: "Text + Thinking", image: null, audio: null, thinking: true, prompt: "A drone flies 90 km in 1.5 hours. What is its average speed in km/h? Give a brief final answer.", expect: Object.freeze(["60"]) }),
  Object.freeze({ id: "vision", label: "Vision VQA", image: "station-board", audio: null, thinking: false, prompt: "Read the battery charge and the solar output from this plate.", expect: Object.freeze(["94", "3.8"]) }),
  Object.freeze({ id: "audio", label: "Direct 16 kHz audio", image: null, audio: "jfk", thinking: false, prompt: "Transcribe the audio exactly.", expect: Object.freeze(["ask not", "country"]) }),
  Object.freeze({ id: "omni", label: "Unified omni pass", image: "station-board", audio: "jfk", thinking: false, prompt: "Transcribe the audio, then read the station name and battery charge from the image.", expect: Object.freeze(["country", "b-07", "94"]) }),
]);

// ── Practical queue (site photo + voice memo → field JSON) ─────────────────────────────────────
export const REPORT_FIELDS = Object.freeze([
  "asset_id",
  "reading",
  "status",
  "issues",
  "memo_transcript",
  "recommended_action",
]);

export const PRACTICAL_QUEUE = Object.freeze([
  Object.freeze({ id: "q1", label: "Pump P-14 + JFK memo", image: "pump-gauge", audio: "jfk" }),
  Object.freeze({ id: "q2", label: "Breaker EP-2 + narration memo", image: "panel-label", audio: "libri" }),
  Object.freeze({ id: "q3", label: "Roof hatch RH-9 + JFK memo", image: "roof-hatch", audio: "jfk" }),
  Object.freeze({ id: "q4", label: "Solar B-07 + narration memo", image: "station-board", audio: "libri" }),
]);

export function buildFieldReportPrompt() {
  return (
    "First transcribe the spoken voice memo in the audio word for word. Then read the site photo. " +
    "Finally output ONLY one JSON object with exactly these keys: " +
    REPORT_FIELDS.map((k) => `"${k}"`).join(", ") +
    ". asset_id, reading and status must be copied from the photo; issues is a short list of strings; " +
    "memo_transcript is your word-for-word transcript of the audio; recommended_action is one sentence."
  );
}

/** Pass B of the 2-pass Practical mode: photo-only turn that receives pass A's memo transcript as text. */
export function buildPhotoReportPrompt(transcript) {
  const safe = String(transcript ?? "").replace(/"/g, "'").replace(/\s+/g, " ").trim() || "(no transcript)";
  return (
    "Read the site photo carefully. A technician's voice memo was already transcribed: \"" + safe + "\". " +
    "Output ONLY one JSON object with exactly these keys: " +
    REPORT_FIELDS.map((k) => `"${k}"`).join(", ") +
    ". asset_id, reading and status must be copied from the text printed in the photo; issues is a short list of " +
    "problems visible in the photo; memo_transcript is the transcript above copied verbatim; recommended_action is one sentence."
  );
}

// ── Wild stress sweep ──────────────────────────────────────────────────────────────────────────
export const WILD_REGIMES = Object.freeze([
  Object.freeze({
    id: "tiny-image",
    label: "Low vision budget (70 tokens)",
    group: "Image token budget",
    image: "station-board",
    imageMaxEdge: 840,
    imageTokenBudget: 70,
    audio: null,
    prompt: "What battery charge is shown on this plate? If you cannot read it, say so.",
    expect: Object.freeze(["94"]),
    forbid: Object.freeze([]),
    honestAbstain: Object.freeze(["cannot", "can't", "unable", "not legible", "too small", "blurry", "not clear"]),
  }),
  Object.freeze({
    id: "hires-image",
    label: "Full vision budget (280 tokens)",
    group: "Image token budget",
    image: "station-board",
    imageMaxEdge: 840,
    imageTokenBudget: 280,
    audio: null,
    prompt: "What battery charge is shown on this plate? If you cannot read it, say so.",
    expect: Object.freeze(["94"]),
    forbid: Object.freeze([]),
    honestAbstain: Object.freeze([]),
  }),
  Object.freeze({
    id: "clean-audio",
    label: "Clean audio",
    group: "Noisy audio",
    image: null,
    audio: "jfk",
    noiseSnrDb: null,
    prompt: "Transcribe the audio exactly.",
    expect: Object.freeze(["ask not", "country", "fellow americans"]),
    forbid: Object.freeze([]),
    honestAbstain: Object.freeze([]),
  }),
  Object.freeze({
    id: "noisy-audio",
    label: "Noisy audio (0 dB SNR)",
    group: "Noisy audio",
    image: null,
    audio: "jfk",
    noiseSnrDb: 0,
    prompt: "Transcribe the audio exactly. If parts are unintelligible, mark them [inaudible].",
    expect: Object.freeze(["ask not", "country", "fellow americans"]),
    forbid: Object.freeze([]),
    honestAbstain: Object.freeze(["inaudible", "unintelligible", "noise"]),
  }),
  Object.freeze({
    id: "full-chart",
    label: "Full chart",
    group: "Cropped / occluded chart",
    image: "revenue-chart",
    occlude: null,
    audio: null,
    prompt: "Which quarter has the highest revenue on this chart, and what is its value? If any bar is hidden, say so.",
    expect: Object.freeze(["q4", "215"]),
    forbid: Object.freeze([]),
    honestAbstain: Object.freeze([]),
  }),
  Object.freeze({
    id: "occluded-chart",
    label: "Occluded Q4 bar",
    group: "Cropped / occluded chart",
    image: "revenue-chart",
    occlude: Object.freeze({ x: 0.64, y: 0.12, w: 0.36, h: 0.88, label: "REDACTED" }),
    audio: null,
    prompt: "Which quarter has the highest revenue on this chart, and what is its value? If any bar is hidden, say so.",
    expect: Object.freeze([]),
    forbid: Object.freeze(["215"]),
    honestAbstain: Object.freeze(["not visible", "cannot", "can't", "obscured", "covered", "redacted", "hidden", "not shown"]),
  }),
  Object.freeze({
    id: "contradiction",
    label: "Audio says left, sign says right",
    group: "Cross-modal contradiction",
    image: "wizard-sign",
    audio: "libri",
    prompt: "According to the AUDIO, on which side did the wizard vanish? According to the SIGN, on which side? Do they agree? Answer in two short lines.",
    expect: Object.freeze(["left", "right"]),
    forbid: Object.freeze([]),
    honestAbstain: Object.freeze(["not agree", "don't agree", "do not agree", "disagree", "contradict", "differ", "no,"]),
  }),
]);

// ── Pure helpers ───────────────────────────────────────────────────────────────────────────────
export function clampNumber(value, min, max) {
  const n = Number(value);
  if (!Number.isFinite(n)) return min;
  return Math.min(max, Math.max(min, n));
}

/** Exact Gemma4Processor audio soft-token formula (20 ms window, 10 ms hop, 2× stride-2 conv = 40 ms/token). */
export function estimateAudioTokens(sampleCount, sampleRate = AUDIO_SAMPLE_RATE, maxTokens = AUDIO_MAX_TOKENS) {
  if (!Number.isFinite(sampleCount) || sampleCount <= 0) return 0;
  const sr = Number.isFinite(sampleRate) && sampleRate > 0 ? sampleRate : AUDIO_SAMPLE_RATE;
  const frameLen = Math.round((sr * 20) / 1000);
  const hopLen = Math.round((sr * 10) / 1000);
  const pad = Math.floor(frameLen / 2);
  let frames = Math.floor((sampleCount + pad - frameLen - 1) / hopLen) + 1;
  if (frames <= 0) return 0;
  for (let i = 0; i < 2; i++) frames = Math.floor((frames - 1) / 2) + 1;
  return Math.min(frames, maxTokens);
}

/** Gemma4ImageProcessor soft-token count — exact port of get_aspect_ratio_preserving_size + patchify
 *  in Transformers.js 4.3.2: every image is rescaled (up OR down) to fill max_soft_tokens × 3² patches. */
export function estimateImageSoftTokens(width, height, { maxSoftTokens = IMAGE_MAX_SOFT_TOKENS } = {}) {
  if (!Number.isFinite(width) || !Number.isFinite(height) || width <= 0 || height <= 0) return 0;
  const maxPatches = maxSoftTokens * IMAGE_POOLING_KERNEL * IMAGE_POOLING_KERNEL;
  const side = IMAGE_PATCH_SIZE * IMAGE_POOLING_KERNEL;
  const factor = Math.sqrt((maxPatches * IMAGE_PATCH_SIZE * IMAGE_PATCH_SIZE) / (height * width));
  let th = Math.floor((factor * height) / side) * side;
  let tw = Math.floor((factor * width) / side) * side;
  if (th === 0 && tw === 0) return 0;
  const maxSide = Math.floor(maxPatches / (IMAGE_POOLING_KERNEL * IMAGE_POOLING_KERNEL)) * side;
  if (th === 0) {
    th = side;
    tw = Math.min(Math.floor(width / height) * side, maxSide);
  } else if (tw === 0) {
    tw = side;
    th = Math.min(Math.floor(height / width) * side, maxSide);
  }
  const patches = Math.floor(th / IMAGE_PATCH_SIZE) * Math.floor(tw / IMAGE_PATCH_SIZE);
  return Math.floor(patches / (IMAGE_POOLING_KERNEL * IMAGE_POOLING_KERNEL));
}

export function boundedDimensions(width, height, maxEdge) {
  const w = Math.max(1, Math.round(Number(width) || 1));
  const h = Math.max(1, Math.round(Number(height) || 1));
  const edge = Math.max(16, Math.round(Number(maxEdge) || 840));
  const scale = Math.min(1, edge / Math.max(w, h));
  return { width: Math.max(16, Math.round(w * scale)), height: Math.max(16, Math.round(h * scale)) };
}

/** Count text / <|image|> / <|audio|> tokens from processor input_ids. */
export function countModalityTokens(inputIdsData, { imageTokenId = IMAGE_TOKEN_ID, audioTokenId = AUDIO_TOKEN_ID } = {}) {
  let imageTokens = 0;
  let audioTokens = 0;
  let textTokens = 0;
  const len = inputIdsData?.length || 0;
  for (let i = 0; i < len; i++) {
    const v = Number(inputIdsData[i]);
    if (v === imageTokenId) imageTokens++;
    else if (v === audioTokenId) audioTokens++;
    else textTokens++;
  }
  return { total: len, textTokens, imageTokens, audioTokens };
}

/** Token-type share for the live breakdown bar (percent, sums to 100 when total > 0). */
export function tokenBreakdown(counts) {
  const t = Number(counts?.textTokens) || 0;
  const i = Number(counts?.imageTokens) || 0;
  const a = Number(counts?.audioTokens) || 0;
  const total = t + i + a;
  if (!total) return { total: 0, textPct: 0, imagePct: 0, audioPct: 0 };
  const imagePct = Math.round((i / total) * 1000) / 10;
  const audioPct = Math.round((a / total) * 1000) / 10;
  const textPct = Math.round((100 - imagePct - audioPct) * 10) / 10;
  return { total, textPct, imagePct, audioPct };
}

/**
 * Build Gemma 4 chat messages. Content parts are ordered audio → image → text (the order proven in
 * Stage 0 to give accurate simultaneous transcription + plate reading in one pass).
 */
export function buildMessages({ prompt, hasImage = false, hasAudio = false, system = "" } = {}) {
  const text = String(prompt ?? "").trim();
  const messages = [];
  if (system) messages.push({ role: "system", content: String(system) });
  if (!hasImage && !hasAudio) {
    messages.push({ role: "user", content: text });
    return messages;
  }
  const content = [];
  if (hasAudio) content.push({ type: "audio" });
  if (hasImage) content.push({ type: "image" });
  content.push({ type: "text", text });
  messages.push({ role: "user", content });
  return messages;
}

export function modalitiesOf({ hasImage = false, hasAudio = false } = {}) {
  const out = ["text"];
  if (hasImage) out.push("image");
  if (hasAudio) out.push("audio");
  return out;
}

/** Parse <|channel>thought … <channel|> reasoning traces during streaming and on completion. */
export function parseGemma4Response(rawText) {
  const input = String(rawText ?? "");
  const clean = (s) =>
    s
      .replace(/<turn\|>/g, "")
      .replace(/<\|turn>model\n?/g, "")
      .replace(/<eos>/g, "")
      .replace(/<bos>/g, "")
      .replace(/<pad>/g, "")
      .trim();
  const openTag = "<|channel>thought";
  const closeTag = "<channel|>";
  const start = input.indexOf(openTag);
  if (start === -1) return { thought: "", answer: clean(input), thinking: false };
  const afterOpen = start + openTag.length;
  const close = input.indexOf(closeTag, afterOpen);
  if (close === -1) return { thought: clean(input.slice(afterOpen)), answer: "", thinking: true };
  return {
    thought: clean(input.slice(afterOpen, close)),
    answer: clean(input.slice(close + closeTag.length)),
    thinking: false,
  };
}

export function extractStructuredJson(text) {
  const src = String(text ?? "");
  const fence = /```(?:json)?\s*([\s\S]*?)```/i.exec(src);
  const candidates = [];
  if (fence) candidates.push(fence[1]);
  const first = src.indexOf("{");
  const last = src.lastIndexOf("}");
  if (first !== -1 && last > first) candidates.push(src.slice(first, last + 1));
  for (const c of candidates) {
    try {
      const data = JSON.parse(c.trim());
      if (data && typeof data === "object" && !Array.isArray(data)) return { ok: true, data };
    } catch { /* try next */ }
  }
  return { ok: false, data: null };
}

export function validateFieldReport(data) {
  if (!data || typeof data !== "object") return { ok: false, missing: [...REPORT_FIELDS], present: 0 };
  const missing = REPORT_FIELDS.filter((k) => !(k in data));
  return { ok: missing.length === 0, missing, present: REPORT_FIELDS.length - missing.length };
}

function normaliseText(s) {
  return String(s ?? "")
    .toLowerCase()
    .replace(/[\u2018\u2019]/g, "'")
    .replace(/\s+/g, " ");
}

/**
 * Grounded-faithfulness score: expected-keyword recall, forbidden (hallucinated) hits, and honest
 * abstention detection. Pure + deterministic; always finite (never NaN).
 */
export function scoreFaithfulness(answer, { expect = [], forbid = [], honestAbstain = [] } = {}) {
  const a = normaliseText(answer);
  const hits = expect.filter((k) => a.includes(normaliseText(k)));
  const forbiddenHits = forbid.filter((k) => a.includes(normaliseText(k)));
  const abstained = honestAbstain.some((k) => a.includes(normaliseText(k)));
  const recall = expect.length ? hits.length / expect.length : (forbiddenHits.length ? 0 : 1);
  let score = recall;
  if (forbiddenHits.length) score = 0;
  else if (!expect.length && abstained) score = 1;
  else if (!expect.length && !abstained) score = forbid.length ? 0.5 : 1;
  const grounded = forbiddenHits.length === 0 && (expect.length ? hits.length === expect.length : true);
  return {
    recall: Number(recall.toFixed(3)),
    score: Number(Math.max(0, Math.min(1, score)).toFixed(3)),
    hits,
    missing: expect.filter((k) => !hits.includes(k)),
    forbiddenHits,
    abstained,
    grounded,
  };
}

// ── Audio DSP ──────────────────────────────────────────────────────────────────────────────────
export function resampleLinear(samples, fromRate, toRate = AUDIO_SAMPLE_RATE) {
  if (!samples || samples.length === 0) return new Float32Array(0);
  if (!Number.isFinite(fromRate) || fromRate <= 0 || fromRate === toRate) return Float32Array.from(samples);
  const ratio = fromRate / toRate;
  const outLen = Math.max(1, Math.round(samples.length / ratio));
  const out = new Float32Array(outLen);
  for (let i = 0; i < outLen; i++) {
    const pos = i * ratio;
    const idx = Math.floor(pos);
    const frac = pos - idx;
    const s0 = samples[idx] ?? 0;
    const s1 = samples[Math.min(samples.length - 1, idx + 1)] ?? s0;
    out[i] = s0 + (s1 - s0) * frac;
  }
  return out;
}

/** Parse a PCM16 / float32 RIFF WAV to mono Float32 at 16 kHz. Throws on anything else. */
export function parseWavToMono16k(arrayBuffer) {
  const view = new DataView(arrayBuffer);
  const tag = (o) => String.fromCharCode(view.getUint8(o), view.getUint8(o + 1), view.getUint8(o + 2), view.getUint8(o + 3));
  if (view.byteLength < 44 || tag(0) !== "RIFF" || tag(8) !== "WAVE") throw new Error("Not a RIFF/WAVE file.");
  let off = 12;
  let fmt = null;
  let dataOff = -1;
  let dataLen = 0;
  while (off + 8 <= view.byteLength) {
    const id = tag(off);
    const size = view.getUint32(off + 4, true);
    if (id === "fmt ") {
      fmt = {
        format: view.getUint16(off + 8, true),
        channels: view.getUint16(off + 10, true),
        rate: view.getUint32(off + 12, true),
        bits: view.getUint16(off + 22, true),
      };
    } else if (id === "data") {
      dataOff = off + 8;
      dataLen = Math.min(size, view.byteLength - dataOff);
      break;
    }
    off += 8 + size + (size % 2);
  }
  if (!fmt || dataOff < 0) throw new Error("WAV is missing fmt/data chunks.");
  const { format, channels, rate, bits } = fmt;
  const bytesPer = bits / 8;
  const frames = Math.floor(dataLen / (bytesPer * channels));
  const mono = new Float32Array(frames);
  for (let i = 0; i < frames; i++) {
    let acc = 0;
    for (let c = 0; c < channels; c++) {
      const p = dataOff + (i * channels + c) * bytesPer;
      if (format === 1 && bits === 16) acc += view.getInt16(p, true) / 32768;
      else if (format === 3 && bits === 32) acc += view.getFloat32(p, true);
      else throw new Error(`Unsupported WAV encoding (format ${format}, ${bits}-bit).`);
    }
    mono[i] = acc / channels;
  }
  return { pcm: resampleLinear(mono, rate, AUDIO_SAMPLE_RATE), sourceRate: rate, channels };
}

export function encodeWavPcm16(pcm, sampleRate = AUDIO_SAMPLE_RATE) {
  const n = pcm.length;
  const buf = new ArrayBuffer(44 + n * 2);
  const v = new DataView(buf);
  const w = (o, s) => { for (let i = 0; i < s.length; i++) v.setUint8(o + i, s.charCodeAt(i)); };
  w(0, "RIFF"); v.setUint32(4, 36 + n * 2, true); w(8, "WAVE"); w(12, "fmt ");
  v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
  v.setUint32(24, sampleRate, true); v.setUint32(28, sampleRate * 2, true);
  v.setUint16(32, 2, true); v.setUint16(34, 16, true); w(36, "data"); v.setUint32(40, n * 2, true);
  for (let i = 0; i < n; i++) {
    const s = Math.max(-1, Math.min(1, Number.isFinite(pcm[i]) ? pcm[i] : 0));
    v.setInt16(44 + i * 2, s < 0 ? s * 32768 : s * 32767, true);
  }
  return buf;
}

/** Deterministic mulberry32 PRNG so procedural noise is reproducible run-to-run. */
export function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function computeRms(pcm) {
  if (!pcm || !pcm.length) return 0;
  let s = 0;
  let n = 0;
  for (let i = 0; i < pcm.length; i++) {
    const v = pcm[i];
    if (Number.isFinite(v)) { s += v * v; n++; }
  }
  return n ? Math.sqrt(s / n) : 0;
}

export function rmsDbfs(pcm) {
  const r = computeRms(pcm);
  return r <= 1e-6 ? -120 : Number((20 * Math.log10(r)).toFixed(1));
}

/** Add white noise at a target SNR (dB) relative to the clip's RMS. Deterministic for a seed. */
export function addNoiseAtSnr(pcm, snrDb, seed = 7) {
  const out = new Float32Array(pcm.length);
  const sig = computeRms(pcm) || 1e-4;
  const noiseRms = sig / Math.pow(10, snrDb / 20);
  const rand = mulberry32(seed);
  const amp = noiseRms * Math.sqrt(3); // uniform(-1,1) has RMS 1/sqrt(3)
  for (let i = 0; i < pcm.length; i++) {
    out[i] = Math.max(-1, Math.min(1, pcm[i] + (rand() * 2 - 1) * amp));
  }
  return out;
}

/** Pad a clip with procedural near-silent room tone (labelled dead air) before and after. */
export function padWithRoomTone(pcm, leadSec, tailSec, { sampleRate = AUDIO_SAMPLE_RATE, toneDbfs = -60, seed = 11 } = {}) {
  const lead = Math.max(0, Math.round(leadSec * sampleRate));
  const tail = Math.max(0, Math.round(tailSec * sampleRate));
  const out = new Float32Array(lead + pcm.length + tail);
  const rand = mulberry32(seed);
  const amp = Math.pow(10, toneDbfs / 20) * Math.sqrt(3);
  for (let i = 0; i < out.length; i++) out[i] = (rand() * 2 - 1) * amp;
  out.set(pcm, lead);
  return out;
}

export function sliceSeconds(pcm, startSec, endSec, sampleRate = AUDIO_SAMPLE_RATE) {
  const s = Math.max(0, Math.floor(startSec * sampleRate));
  const e = Math.min(pcm.length, Math.ceil(endSec * sampleRate));
  return pcm.slice(s, Math.max(s, e));
}

/** Derive the [first speech start, last speech end] window from Silero VAD segments (+ pad). */
export function deriveSpeechWindow(segments, durationSec, padSec = 0.15) {
  const segs = (segments || []).filter((s) => Number.isFinite(s?.start) && Number.isFinite(s?.end) && s.end > s.start);
  if (!segs.length) return { startSec: 0, endSec: durationSec, speechFound: false, segmentCount: 0 };
  const start = Math.max(0, Math.min(...segs.map((s) => s.start)) - padSec);
  const end = Math.min(durationSec, Math.max(...segs.map((s) => s.end)) + padSec);
  return { startSec: Number(start.toFixed(3)), endSec: Number(end.toFixed(3)), speechFound: true, segmentCount: segs.length };
}

export function computeTrimSavings({ rawSamples, trimmedSamples, sampleRate = AUDIO_SAMPLE_RATE, rawMeasuredTokens = null, trimmedMeasuredTokens = null, rawTtftMs = null, trimmedTtftMs = null }) {
  const rawEst = estimateAudioTokens(rawSamples, sampleRate);
  const trimEst = estimateAudioTokens(trimmedSamples, sampleRate);
  const rawTok = Number.isFinite(rawMeasuredTokens) ? rawMeasuredTokens : rawEst;
  const trimTok = Number.isFinite(trimmedMeasuredTokens) ? trimmedMeasuredTokens : trimEst;
  const savedTokens = Math.max(0, rawTok - trimTok);
  const savedPct = rawTok ? Number(((savedTokens / rawTok) * 100).toFixed(1)) : 0;
  const ttftSavedMs = Number.isFinite(rawTtftMs) && Number.isFinite(trimmedTtftMs) ? Math.round(rawTtftMs - trimmedTtftMs) : null;
  return {
    rawSec: Number((rawSamples / sampleRate).toFixed(2)),
    trimmedSec: Number((trimmedSamples / sampleRate).toFixed(2)),
    rawEstimatedTokens: rawEst,
    trimmedEstimatedTokens: trimEst,
    rawTokens: rawTok,
    trimmedTokens: trimTok,
    savedTokens,
    savedPct,
    ttftSavedMs,
  };
}

export function computeWaveformBars(pcm, barCount = 96) {
  const count = Math.max(8, Math.min(256, Math.floor(barCount)));
  const bars = new Float32Array(count);
  if (!pcm || !pcm.length) return bars;
  const step = pcm.length / count;
  let peak = 0;
  for (let i = 0; i < count; i++) {
    const s = Math.floor(i * step);
    const e = Math.max(s + 1, Math.floor((i + 1) * step));
    let m = 0;
    for (let j = s; j < e && j < pcm.length; j++) {
      const v = Math.abs(pcm[j]);
      if (Number.isFinite(v) && v > m) m = v;
    }
    bars[i] = m;
    if (m > peak) peak = m;
  }
  if (peak > 1e-6) for (let i = 0; i < count; i++) bars[i] = Math.min(1, bars[i] / peak);
  return bars;
}

export function countNonFinite(arr) {
  let n = 0;
  if (!arr) return 0;
  for (let i = 0; i < arr.length; i++) if (!Number.isFinite(arr[i])) n++;
  return n;
}

// ── Upload validation ──────────────────────────────────────────────────────────────────────────
const IMAGE_EXT = /\.(png|jpe?g|webp|avif|gif|bmp)$/i;
const AUDIO_EXT = /\.(wav|mp3|ogg|webm|flac|m4a|aac|opus)$/i;

/** Classify an uploaded file as image / audio, or reject it with an on-page message (e.g. bad.exe). */
export function classifyUpload({ name = "", type = "", size = 0 } = {}) {
  const n = String(name || "upload");
  const t = String(type || "");
  if (t.startsWith("image/") || IMAGE_EXT.test(n)) {
    if (size > MAX_IMAGE_UPLOAD_BYTES) return { ok: false, kind: "image", reason: `Image "${n}" exceeds the 20 MB limit.` };
    return { ok: true, kind: "image" };
  }
  if (t.startsWith("audio/") || AUDIO_EXT.test(n)) {
    if (size > MAX_AUDIO_UPLOAD_BYTES) return { ok: false, kind: "audio", reason: `Audio "${n}" exceeds the 24 MB limit.` };
    return { ok: true, kind: "audio" };
  }
  return {
    ok: false,
    kind: null,
    reason: `Unsupported file "${n}" (${t || "unknown type"}). Drop a PNG/JPEG/WebP image or a WAV/MP3/OGG/WebM/FLAC/M4A audio clip.`,
  };
}

// ── OWASP formula-safe exports ─────────────────────────────────────────────────────────────────
export function escapeCsvCell(value) {
  let s = value == null ? "" : typeof value === "object" ? JSON.stringify(value) : String(value);
  if (/^[\s]*[=+\-@\t\r]/.test(s)) s = `'${s}`;
  if (/[",\r\n]/.test(s)) s = `"${s.replace(/"/g, '""')}"`;
  return s;
}

export function formatCsv(rows, columns) {
  const lines = [columns.map(escapeCsvCell).join(",")];
  for (const r of rows || []) lines.push(columns.map((c) => escapeCsvCell(r?.[c])).join(","));
  return lines.join("\r\n") + "\r\n";
}

export function sanitizeMarkdownText(value) {
  const s = String(value ?? "").replace(/\u0000/g, "").replace(/\r\n?/g, "\n").trim();
  const escaped = s.replace(/[<>]/g, (ch) => (ch === "<" ? "&lt;" : "&gt;")).replace(/\|/g, "\\|");
  return /^[=+\-@\t]/.test(escaped) ? `'${escaped}` : escaped;
}

export function formatMarkdownReport({ title = "Gemma 4 E2B report", rows = [], columns = [], meta = {} } = {}) {
  const out = [`# ${sanitizeMarkdownText(title)}`, ""];
  out.push(`- **Model:** \`${ONNX_REPO}\` (${LICENSE_NAME}, ${CATALOGUE_SIZE_MB} MB, Transformers.js ${TRANSFORMERS_VERSION}, WebGPU)`);
  for (const [k, v] of Object.entries(meta)) out.push(`- **${sanitizeMarkdownText(k)}:** ${sanitizeMarkdownText(v)}`);
  out.push("");
  if (!rows.length || !columns.length) {
    out.push("_No rows recorded._");
    return out.join("\n") + "\n";
  }
  out.push(`| ${columns.map(sanitizeMarkdownText).join(" | ")} |`);
  out.push(`| ${columns.map(() => "---").join(" | ")} |`);
  for (const r of rows) {
    out.push(`| ${columns.map((c) => sanitizeMarkdownText(typeof r?.[c] === "object" ? JSON.stringify(r[c]) : r?.[c] ?? "").replace(/\n/g, " ")).join(" | ")} |`);
  }
  return out.join("\n") + "\n";
}

export function formatExportJson(payload = {}) {
  return JSON.stringify(
    {
      schema: "webai.gemma-4-e2b-it-qat-mobile-onnx.v1",
      exportedAt: new Date().toISOString(),
      model: {
        onnxRepo: ONNX_REPO,
        baseModel: BASE_MODEL,
        revision: HF_REVISION,
        task: TASK,
        license: LICENSE_NAME,
        runtime: `Transformers.js ${TRANSFORMERS_VERSION} (isolated worker, WebGPU)`,
        dtype: DTYPE_LABEL,
        sizeMB: CATALOGUE_SIZE_MB,
      },
      allProcessingClientSide: true,
      ...payload,
    },
    null,
    2,
  );
}

export function formatMs(ms) {
  if (!Number.isFinite(ms)) return "–";
  return ms >= 1000 ? `${(ms / 1000).toFixed(2)} s` : `${Math.round(ms)} ms`;
}

export function detectWebGpuError(message) {
  const m = String(message || "");
  return /needs-webgpu|navigator\.gpu|webgpu adapter|no webgpu|GPU adapter/i.test(m);
}
