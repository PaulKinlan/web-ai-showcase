// Pure, zero-DOM multimodal math, processor token budget estimators, Gemma 4 reasoning channel
// parser, safe Markdown block tokenizer, audio DSP helpers, and OWASP-safe export builders for
// /showcases/omni-desk/ (Wave 30 Signature Showcase #53: Multimodal Omni Desk, omni.webai.show).

export const GEMMA4_MODEL_ID = "onnx-community/gemma-4-E2B-it-qat-mobile-ONNX";
export const GEMMA4_BASE_MODEL_ID = "google/gemma-4-E2B-it-qat-mobile-transformers";
export const GEMMA4_TRANSFORMERS_VERSION = "4.3.2";
export const GEMMA4_LICENSE = "Apache-2.0";
export const GEMMA4_LICENSE_URL = "https://ai.google.dev/gemma/docs/gemma_4_license";
export const GEMMA4_DTYPE_LABEL = "q2f16 / fp16 (WebGPU)";

// Verified decimal MB (10^6 bytes) from Hugging Face Hub API (?blobs=true)
export const GEMMA4_EMBED_BYTES = 1_296_569_715; // embed_tokens_q2f16.onnx + _data
export const GEMMA4_DECODER_BYTES = 995_428_624; // decoder_model_merged_q2f16.onnx + _data
export const GEMMA4_VISION_BYTES = 187_494_915;  // vision_encoder_fp16.onnx + _data
export const GEMMA4_AUDIO_BYTES = 92_258_271;    // audio_encoder_q2f16.onnx + _data
export const GEMMA4_TOKENIZER_BYTES = 32_198_120; // tokenizer.json + configs + chat_template
export const GEMMA4_TOTAL_BYTES =
  GEMMA4_EMBED_BYTES +
  GEMMA4_DECODER_BYTES +
  GEMMA4_VISION_BYTES +
  GEMMA4_AUDIO_BYTES +
  GEMMA4_TOKENIZER_BYTES;
export const GEMMA4_TOTAL_SIZE_MB = Number((GEMMA4_TOTAL_BYTES / 1e6).toFixed(1)); // 2603.9 MB

// Special token IDs from onnx-community/gemma-4-E2B-it-qat-mobile-ONNX config.json
export const GEMMA4_IMAGE_TOKEN_ID = 258880;
export const GEMMA4_AUDIO_TOKEN_ID = 258881;
export const GEMMA4_BOI_TOKEN_ID = 255999;
export const GEMMA4_EOI_TOKEN_ID = 258882;
export const GEMMA4_BOA_TOKEN_ID = 256000;
export const GEMMA4_EOA_TOKEN_ID = 258883;

export const AUDIO_SAMPLE_RATE = 16000;
export const AUDIO_MAX_SECONDS = 30;
export const AUDIO_MAX_TOKENS = 750; // 30s at 40 ms/token
export const IMAGE_PATCH_SIZE = 16;
export const IMAGE_POOLING_KERNEL = 3;
export const IMAGE_MAX_SOFT_TOKENS = 280;

export const MAX_IMAGE_UPLOAD_BYTES = 20 * 1024 * 1024;
export const MAX_AUDIO_UPLOAD_BYTES = 24 * 1024 * 1024;
export const MAX_MIC_DURATION_SEC = 15;
export const DEFAULT_MAX_NEW_TOKENS = 160;
export const MIN_NEW_TOKENS = 32;
export const MAX_NEW_TOKENS = 384;

// Zero-person curated multimodal starters reusing ONLY first-party procedural Canvas plates,
// rights-cleared ../../media/assets/* images, and existing ledgered repo ../../models/*/*.wav audio.
export const OMNI_STARTERS = Object.freeze([
  Object.freeze({
    id: "field-station-omni",
    label: "Omni Brief",
    subtitle: "Plate + Audio",
    modalities: Object.freeze(["text", "image", "audio"]),
    depictsPeople: false,
    depictsIdentifiablePerson: false,
    image: Object.freeze({
      kind: "procedural",
      plateId: "station-board",
      title: "Alpine Solar Station B-07 Field Plate",
      attribution: "First-party procedural Canvas inspection plate (web-ai-showcase · MIT · zero people)",
      license: "MIT",
      sourceUrl: "https://webai.show/showcases/omni-desk/",
    }),
    audio: Object.freeze({
      path: "../../models/speech-emotion-recognition/speech-sample.wav",
      title: "JFK 1961 Inaugural Excerpt (11.0s)",
      attribution: "John F. Kennedy inaugural address excerpt (20 Jan 1961 · Public Domain U.S. government work via models/speech-emotion-recognition/speech-sample.wav)",
      license: "Public-Domain",
    }),
    prompt:
      "First, transcribe the spoken sentence from the audio. Second, read the station name and battery charge from the image.",
    enableThinking: false,
    recommendedMaxTokens: 160,
  }),
  Object.freeze({
    id: "chart-audit",
    label: "Chart Audit",
    subtitle: "Bar Chart VQA",
    modalities: Object.freeze(["text", "image"]),
    depictsPeople: false,
    depictsIdentifiablePerson: false,
    image: Object.freeze({
      kind: "asset",
      src: "../../media/assets/statistics-chart.webp",
      fallbackSrc: "../../media/assets/statistics-chart.jpg",
      title: "Easy-Choice Votes Vertical Bar Chart",
      attribution: "User:Dcrjsr — Easy-choice votes vertBarChart.jpg — via Wikimedia Commons — CC BY-SA 3.0",
      license: "CC-BY-SA-3.0",
      sourceUrl: "https://commons.wikimedia.org/wiki/File%3AEasy-choice_votes_vertBarChart.jpg",
    }),
    audio: null,
    prompt:
      "Read the chart title, axes, and key bar values in this image. Summarize the main takeaway in three short bullets.",
    enableThinking: false,
  }),
  Object.freeze({
    id: "citrus-audio-brief",
    label: "Produce + Voice",
    subtitle: "Citrus + Speech",
    modalities: Object.freeze(["text", "image", "audio"]),
    depictsPeople: false,
    depictsIdentifiablePerson: false,
    image: Object.freeze({
      kind: "asset",
      src: "../../media/assets/fruit-still-life.webp",
      fallbackSrc: "../../media/assets/fruit-still-life.jpg",
      title: "USDA Citrus Fruits Still Life",
      attribution: "Scott Bauer, USDA — Citrus fruits.jpg — via Wikimedia Commons — Public Domain",
      license: "Public-Domain",
      sourceUrl: "https://commons.wikimedia.org/wiki/File%3ACitrus_fruits.jpg",
    }),
    audio: Object.freeze({
      path: "../../models/whisper-speech-to-text/libri-61-70968-0000-16k-mono.wav",
      title: "LibriSpeech Narration Clip (4.9s)",
      attribution: "LibriSpeech test-clean 61-70968-0000 (Panayotov et al., OpenSLR SLR12 · CC BY 4.0 via models/whisper-speech-to-text/)",
      license: "CC-BY-4.0",
    }),
    prompt:
      "First transcribe what the narrator says in the audio clip, then list the citrus fruits visible in the photo.",
    enableThinking: false,
  }),
  Object.freeze({
    id: "voice-memo-action",
    label: "Voice Memo",
    subtitle: "Native Audio",
    modalities: Object.freeze(["text", "audio"]),
    depictsPeople: false,
    depictsIdentifiablePerson: false,
    image: null,
    audio: Object.freeze({
      path: "../../models/korean-xlsr-asr/sample-en.wav",
      title: "Spoken English Intro Clip (9.5s)",
      attribution: "Jimmy Wales spoken English sample (Wikimedia Commons Jimmy_Wales_voice.ogg · CC0 via models/korean-xlsr-asr/sample-en.wav)",
      license: "CC0-1.0",
    }),
    prompt:
      "Listen directly to the audio clip without external ASR: provide an accurate transcript and a one-sentence summary of the speaker's topic.",
    enableThinking: false,
  }),
  Object.freeze({
    id: "bike-hardware-vqa",
    label: "Cycle VQA",
    subtitle: "Photo + Sketch",
    modalities: Object.freeze(["text", "image"]),
    depictsPeople: false,
    depictsIdentifiablePerson: false,
    image: Object.freeze({
      kind: "asset",
      src: "../../media/assets/bicycle-object.webp",
      fallbackSrc: "../../media/assets/bicycle-object.jpg",
      title: "Mountain Bike in the Snow",
      attribution: "Ingolfson — Mountain Bike In The Snow.jpg — via Wikimedia Commons — Public Domain",
      license: "Public-Domain",
      sourceUrl: "https://commons.wikimedia.org/wiki/File%3AMountain_Bike_In_The_Snow.jpg",
    }),
    audio: null,
    prompt:
      "Describe the main object, weather conditions, and three visible hardware components in this photo in concise bullet points.",
    enableThinking: false,
  }),
  Object.freeze({
    id: "thinking-reasoning",
    label: "Thinking Trace",
    subtitle: "Gemma 4 <|think|>",
    modalities: Object.freeze(["text"]),
    depictsPeople: false,
    depictsIdentifiablePerson: false,
    image: null,
    audio: null,
    prompt:
      "A train travels 90 km in 1.5 hours. What is its average speed in km/h? Give a brief final answer.",
    enableThinking: true,
    recommendedMaxTokens: 320,
  }),
]);

export function getOmniStarter(id) {
  return OMNI_STARTERS.find((s) => s.id === id) || OMNI_STARTERS[0];
}

export function clampNumber(value, min, max) {
  const n = Number(value);
  if (!Number.isFinite(n)) return min;
  return Math.min(max, Math.max(min, n));
}

/**
 * Exact Gemma 4 audio soft-token formula matching Gemma4Processor._compute_audio_num_tokens()
 * in @huggingface/transformers 4.3.2 (20ms window, 10ms hop, 2x Conv2d stride-2 subsampling = 40ms/token).
 */
export function estimateAudioTokens(sampleCount, sampleRate = AUDIO_SAMPLE_RATE, maxTokens = AUDIO_MAX_TOKENS) {
  if (!Number.isFinite(sampleCount) || sampleCount <= 0) return 0;
  const sr = Number.isFinite(sampleRate) && sampleRate > 0 ? sampleRate : AUDIO_SAMPLE_RATE;
  const frameLen = Math.round((sr * 20) / 1000);
  const hopLen = Math.round((sr * 10) / 1000);
  const pad = Math.floor(frameLen / 2);
  let frames = Math.floor((sampleCount + pad - frameLen - 1) / hopLen) + 1;
  if (frames <= 0) return 0;
  for (let i = 0; i < 2; i++) {
    frames = Math.floor((frames - 1) / 2) + 1;
  }
  return Math.min(frames, maxTokens);
}

/**
 * Estimate Gemma 4 variable-aspect-ratio vision soft-token count matching Gemma4ImageProcessor
 * (patch_size=16, pooling_kernel_size=3, max_soft_tokens=280 -> max 2,520 patches).
 */
export function estimateImageSoftTokens(
  width,
  height,
  {
    patchSize = IMAGE_PATCH_SIZE,
    poolingKernel = IMAGE_POOLING_KERNEL,
    maxSoftTokens = IMAGE_MAX_SOFT_TOKENS,
  } = {},
) {
  if (!Number.isFinite(width) || !Number.isFinite(height) || width <= 0 || height <= 0) return 0;
  const maxPatches = maxSoftTokens * poolingKernel * poolingKernel;
  const factor = patchSize * poolingKernel;
  let targetH = height;
  let targetW = width;
  const currentPatches = (height / patchSize) * (width / patchSize);
  if (currentPatches > maxPatches) {
    const scale = Math.sqrt(maxPatches / currentPatches);
    targetH = Math.max(factor, Math.floor((height * scale) / factor) * factor);
    targetW = Math.max(factor, Math.floor((width * scale) / factor) * factor);
  } else {
    targetH = Math.max(factor, Math.round(height / factor) * factor);
    targetW = Math.max(factor, Math.round(width / factor) * factor);
  }
  const softH = Math.max(1, Math.floor(targetH / factor));
  const softW = Math.max(1, Math.floor(targetW / factor));
  return Math.min(maxSoftTokens, softH * softW);
}

/**
 * Count exact text, <|image|> (258880), and <|audio|> (258881) tokens from Gemma4Processor input_ids.
 */
export function countModalityTokens(
  inputIdsData,
  { imageTokenId = GEMMA4_IMAGE_TOKEN_ID, audioTokenId = GEMMA4_AUDIO_TOKEN_ID } = {},
) {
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

/**
 * Parse Gemma 4 raw output text containing optional <|channel>thought ... <channel|> blocks
 * cleanly during both live token streaming (unclosed thought channel) and completed turns.
 */
export function parseGemma4Response(rawText) {
  const input = String(rawText ?? "");
  const cleanSpecials = (s) =>
    s
      .replace(/<turn\|>/g, "")
      .replace(/<eos>/g, "")
      .replace(/<bos>/g, "")
      .replace(/<pad>/g, "")
      .replace(/<\|turn>model\n?/g, "")
      .trim();

  const openTag = "<|channel>thought";
  const closeTag = "<channel|>";
  const startIdx = input.indexOf(openTag);
  if (startIdx === -1) {
    return { thought: "", answer: cleanSpecials(input), isThinkingInProgress: false };
  }
  const afterOpen = startIdx + openTag.length;
  const closeIdx = input.indexOf(closeTag, afterOpen);
  if (closeIdx === -1) {
    return {
      thought: cleanSpecials(input.slice(afterOpen)),
      answer: "",
      isThinkingInProgress: true,
    };
  }
  const thought = cleanSpecials(input.slice(afterOpen, closeIdx));
  const answer = cleanSpecials(input.slice(closeIdx + closeTag.length));
  return { thought, answer, isThinkingInProgress: false };
}

/**
 * Safe, deterministic Markdown block parser (paragraphs, headings, unordered/ordered lists,
 * fenced code blocks) + inline code/bold spans. Consumers build real DOM nodes via textContent
 * with pure element construction and zero unsafe HTML string sinks.
 */
export function parseInlineSpans(text) {
  const src = String(text ?? "");
  const tokens = [];
  const re = /(`[^`]+`|\*\*[^*]+\*\*)/g;
  let last = 0;
  for (const m of src.matchAll(re)) {
    if (m.index > last) {
      tokens.push({ type: "text", text: src.slice(last, m.index) });
    }
    const raw = m[0];
    if (raw.startsWith("`") && raw.endsWith("`")) {
      tokens.push({ type: "code", text: raw.slice(1, -1) });
    } else if (raw.startsWith("**") && raw.endsWith("**")) {
      tokens.push({ type: "strong", text: raw.slice(2, -2) });
    } else {
      tokens.push({ type: "text", text: raw });
    }
    last = m.index + raw.length;
  }
  if (last < src.length) {
    tokens.push({ type: "text", text: src.slice(last) });
  }
  return tokens.length ? tokens : [{ type: "text", text: "" }];
}

export function parseMarkdownBlocks(markdown) {
  const lines = String(markdown ?? "").replace(/\r\n?/g, "\n").split("\n");
  const blocks = [];
  let i = 0;
  while (i < lines.length) {
    const line = lines[i];
    const trimmed = line.trim();
    if (!trimmed) {
      i++;
      continue;
    }
    if (trimmed.startsWith("```")) {
      const lang = trimmed.slice(3).trim();
      const codeLines = [];
      i++;
      while (i < lines.length && !lines[i].trim().startsWith("```")) {
        codeLines.push(lines[i]);
        i++;
      }
      if (i < lines.length) i++;
      blocks.push({ type: "code", lang, text: codeLines.join("\n") });
      continue;
    }
    const hMatch = /^(#{1,4})\s+(.+)$/.exec(trimmed);
    if (hMatch) {
      blocks.push({ type: "heading", level: hMatch[1].length, spans: parseInlineSpans(hMatch[2]) });
      i++;
      continue;
    }
    if (/^[-*+]\s+/.test(trimmed)) {
      const items = [];
      while (i < lines.length && /^[-*+]\s+/.test(lines[i].trim())) {
        items.push(parseInlineSpans(lines[i].trim().replace(/^[-*+]\s+/, "")));
        i++;
      }
      blocks.push({ type: "ul", items });
      continue;
    }
    if (/^\d+[.)]\s+/.test(trimmed)) {
      const items = [];
      while (i < lines.length && /^\d+[.)]\s+/.test(lines[i].trim())) {
        items.push(parseInlineSpans(lines[i].trim().replace(/^\d+[.)]\s+/, "")));
        i++;
      }
      blocks.push({ type: "ol", items });
      continue;
    }
    const paraLines = [];
    while (
      i < lines.length &&
      lines[i].trim() &&
      !lines[i].trim().startsWith("```") &&
      !/^(#{1,4})\s+/.test(lines[i].trim()) &&
      !/^[-*+]\s+/.test(lines[i].trim()) &&
      !/^\d+[.)]\s+/.test(lines[i].trim())
    ) {
      paraLines.push(lines[i].trim());
      i++;
    }
    blocks.push({ type: "paragraph", spans: parseInlineSpans(paraLines.join(" ")) });
  }
  return blocks;
}

// ── Audio DSP Helpers (16 kHz Mono PCM, Waveform Bars, dBFS) ────────────────

export function resampleLinearTo16k(samples, sourceRate) {
  if (!samples || samples.length === 0) return new Float32Array(0);
  if (!Number.isFinite(sourceRate) || sourceRate <= 0 || sourceRate === AUDIO_SAMPLE_RATE) {
    return samples instanceof Float32Array ? new Float32Array(samples) : Float32Array.from(samples);
  }
  const ratio = sourceRate / AUDIO_SAMPLE_RATE;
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

export function sliceAudioMaxDuration(pcm, sampleRate = AUDIO_SAMPLE_RATE, maxSec = AUDIO_MAX_SECONDS) {
  const maxSamples = Math.max(1, Math.round(sampleRate * maxSec));
  if (!pcm || pcm.length <= maxSamples) return pcm || new Float32Array(0);
  return pcm.slice(0, maxSamples);
}

export function computeWaveformBars(pcm, barCount = 72) {
  const count = Math.max(8, Math.min(256, Math.floor(barCount)));
  const bars = new Float32Array(count);
  if (!pcm || pcm.length === 0) return bars;
  const step = pcm.length / count;
  let peak = 0;
  for (let i = 0; i < count; i++) {
    const start = Math.floor(i * step);
    const end = Math.max(start + 1, Math.floor((i + 1) * step));
    let sumSq = 0;
    let n = 0;
    for (let j = start; j < end && j < pcm.length; j++) {
      const v = pcm[j];
      if (Number.isFinite(v)) {
        sumSq += v * v;
        n++;
      }
    }
    const rms = n > 0 ? Math.sqrt(sumSq / n) : 0;
    bars[i] = rms;
    if (rms > peak) peak = rms;
  }
  if (peak > 1e-6) {
    for (let i = 0; i < count; i++) {
      bars[i] = Math.min(1, Math.max(0.06, bars[i] / peak));
    }
  }
  return bars;
}

export function computeRmsDb(samples) {
  if (!samples || samples.length === 0) return -60;
  let sumSq = 0;
  for (let i = 0; i < samples.length; i++) {
    const v = samples[i];
    if (Number.isFinite(v)) sumSq += v * v;
  }
  const rms = Math.sqrt(sumSq / samples.length);
  if (rms <= 1e-6) return -60;
  return Math.max(-60, Math.min(0, 20 * Math.log10(rms)));
}

// ── OWASP-Safe Session Markdown & JSON Exports ───────────────────────────────

export function sanitizeExportText(value) {
  const cleaned = String(value ?? "")
    .replace(/\u0000/g, "")
    .replace(/\r\n?/g, "\n")
    .trim();
  if (/^[=+\-@\t\r]/.test(cleaned)) {
    return `'${cleaned}`;
  }
  return cleaned;
}

export function buildSessionJson({
  starterId,
  device = "webgpu",
  dtype = GEMMA4_DTYPE_LABEL,
  adapterLabel = "",
  turns = [],
  nanCount = 0,
  exportedAt = new Date().toISOString(),
}) {
  const safeTurns = (turns || []).map((t, index) => ({
    index: index + 1,
    timestamp: String(t.timestamp || exportedAt),
    modalities: Array.isArray(t.modalities) ? [...t.modalities] : ["text"],
    prompt: sanitizeExportText(t.prompt || ""),
    imageTitle: t.imageTitle ? sanitizeExportText(t.imageTitle) : null,
    audioTitle: t.audioTitle ? sanitizeExportText(t.audioTitle) : null,
    enableThinking: Boolean(t.enableThinking),
    thought: t.thought ? sanitizeExportText(t.thought) : "",
    answer: sanitizeExportText(t.answer || ""),
    telemetry: {
      textTokens: Number(t.telemetry?.textTokens ?? 0),
      imageTokens: Number(t.telemetry?.imageTokens ?? 0),
      audioTokens: Number(t.telemetry?.audioTokens ?? 0),
      outputTokens: Number(t.telemetry?.outputTokens ?? 0),
      ttftMs: Number.isFinite(t.telemetry?.ttftMs) ? Math.round(t.telemetry.ttftMs) : null,
      genMs: Number.isFinite(t.telemetry?.genMs) ? Math.round(t.telemetry.genMs) : null,
      tokPerSec: Number.isFinite(t.telemetry?.tokPerSec) ? Number(t.telemetry.tokPerSec) : null,
    },
  }));

  return JSON.stringify(
    {
      schema: "webai.omni-desk-session.v1",
      exportedAt,
      app: {
        slug: "omni-desk",
        canonicalUrl: "https://webai.show/showcases/omni-desk/",
        subdomain: "omni.webai.show",
      },
      model: {
        id: GEMMA4_MODEL_ID,
        baseModel: GEMMA4_BASE_MODEL_ID,
        license: GEMMA4_LICENSE,
        runtime: `Transformers.js ${GEMMA4_TRANSFORMERS_VERSION} (WebGPU isolated worker)`,
        device,
        dtype,
        adapter: sanitizeExportText(adapterLabel || "WebGPU"),
        sizeMB: GEMMA4_TOTAL_SIZE_MB,
      },
      starterId: sanitizeExportText(starterId || "field-station-omni"),
      integrity: {
        nanCount: Number(nanCount) || 0,
        allProcessingClientSide: true,
      },
      turnCount: safeTurns.length,
      turns: safeTurns,
    },
    null,
    2,
  );
}

export function buildSessionMarkdown({
  starterId,
  device = "webgpu",
  dtype = GEMMA4_DTYPE_LABEL,
  turns = [],
  nanCount = 0,
  exportedAt = new Date().toISOString(),
}) {
  const lines = [
    "# Multimodal Omni Desk — Local Gemma 4 E2B Session",
    "",
    `- **Exported:** ${exportedAt}`,
    `- **Model:** \`${GEMMA4_MODEL_ID}\` (${GEMMA4_LICENSE}, ~${GEMMA4_TOTAL_SIZE_MB} MB)`,
    `- **Runtime:** Transformers.js ${GEMMA4_TRANSFORMERS_VERSION} · ${device} · ${dtype}`,
    `- **Active Starter:** ${sanitizeExportText(starterId || "field-station-omni")}`,
    `- **Numeric Integrity:** ${Number(nanCount) || 0} NaN · 100% client-side`,
    "",
  ];

  if (!turns || turns.length === 0) {
    lines.push("_No inference turns recorded yet._");
    return lines.join("\n");
  }

  turns.forEach((t, idx) => {
    const mods = (t.modalities || ["text"]).join(" + ");
    lines.push(`## Turn ${idx + 1} (${mods})`);
    lines.push("");
    if (t.imageTitle) lines.push(`- **Image:** ${sanitizeExportText(t.imageTitle)}`);
    if (t.audioTitle) lines.push(`- **Audio:** ${sanitizeExportText(t.audioTitle)}`);
    lines.push(`- **Prompt:** ${sanitizeExportText(t.prompt || "")}`);
    if (t.telemetry) {
      lines.push(
        `- **Telemetry:** ${t.telemetry.textTokens ?? 0} text · ${t.telemetry.imageTokens ?? 0} image · ` +
          `${t.telemetry.audioTokens ?? 0} audio tokens -> ${t.telemetry.outputTokens ?? 0} out ` +
          `(${t.telemetry.ttftMs ?? "–"} ms TTFT, ${t.telemetry.tokPerSec ?? "–"} tok/s)`,
      );
    }
    lines.push("");
    if (t.thought) {
      lines.push("<details><summary>Gemma 4 Reasoning Trace</summary>");
      lines.push("");
      lines.push(sanitizeExportText(t.thought));
      lines.push("");
      lines.push("</details>");
      lines.push("");
    }
    lines.push(sanitizeExportText(t.answer || "(no output)"));
    lines.push("");
  });

  return lines.join("\n");
}
