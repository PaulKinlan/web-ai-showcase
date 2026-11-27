// Pure, browser-free core helpers for LiquidAI LFM2.5-VL-450M (/models/lfm2-5-vl-450m/).
// Zero DOM/browser globals so every function is directly unit-tested under Node --test.

export const UPSTREAM_MODEL = "LiquidAI/LFM2.5-VL-450M";
export const ONNX_REPO = "onnx-community/LFM2.5-VL-450M-ONNX";
export const UPSTREAM_REVISION = "24e63007ff1aaafbde27c89eb01a0513f4f61482";
export const LICENSE = "lfm1.0";
export const ARCHITECTURE = "Lfm2VlForConditionalGeneration";
export const TASK = "image-text-to-text";

export const WASM_SIZE_MB = 642.1;
export const WEBGPU_SIZE_MB = 319.2;

export const WASM_DTYPE = Object.freeze({
  embed_tokens: "fp32",
  vision_encoder: "q8",
  decoder_model_merged: "q4",
});

export const WEBGPU_DTYPE = "q4f16";

export const WASM_FILE_BREAKDOWN = Object.freeze([
  {
    component: "embed_tokens (fp32)",
    file: "onnx/embed_tokens.onnx_data",
    sizeMB: 268.44,
    note: "Required fp32 on CPU WASM — q4/q8 triggers GatherBlockQuantized crash",
  },
  {
    component: "vision_encoder (q8)",
    file: "onnx/vision_encoder_quantized.onnx_data",
    sizeMB: 110.06,
    note: "SigLIP2 NaFlex 86M shape-optimized vision encoder",
  },
  {
    component: "decoder_model_merged (q4)",
    file: "onnx/decoder_model_merged_q4.onnx_data",
    sizeMB: 260.27,
    note: "LFM2.5-350M hybrid gated-conv + GQA decoder",
  },
  {
    component: "tokenizer & configs",
    file: "tokenizer.json + config/processor JSONs",
    sizeMB: 3.31,
    note: "65,536-token vocab + ChatML template + Lfm2VlProcessor",
  },
]);

export const WEBGPU_FILE_BREAKDOWN = Object.freeze([
  {
    component: "embed_tokens (q4f16)",
    file: "onnx/embed_tokens_q4f16.onnx_data",
    sizeMB: 38.8,
    note: "4-bit weights with FP16 shader compute",
  },
  {
    component: "vision_encoder (q4f16)",
    file: "onnx/vision_encoder_q4f16.onnx_data",
    sizeMB: 55.52,
    note: "SigLIP2 NaFlex 86M vision encoder",
  },
  {
    component: "decoder_model_merged (q4f16)",
    file: "onnx/decoder_model_merged_q4f16.onnx_data",
    sizeMB: 221.6,
    note: "LFM2.5-350M hybrid decoder (requires shader-f16)",
  },
  {
    component: "tokenizer & configs",
    file: "tokenizer.json + config/processor JSONs",
    sizeMB: 3.31,
    note: "65,536-token vocab + ChatML template + Lfm2VlProcessor",
  },
]);

// Exact 16-layer hybrid layout from onnx-community/LFM2.5-VL-450M-ONNX config.json
export const DECODER_LAYER_TYPES = Object.freeze([
  "conv",
  "conv",
  "full_attention",
  "conv",
  "conv",
  "full_attention",
  "conv",
  "conv",
  "full_attention",
  "conv",
  "full_attention",
  "conv",
  "full_attention",
  "conv",
  "full_attention",
  "conv",
]);

export const LICENSED_SAMPLES = Object.freeze([
  {
    id: "city-street",
    label: "Évora Street",
    alt: "Narrow sunlit cobblestone street lined with whitewashed buildings and terracotta roofs in Évora",
    path: "media/assets/city-street.jpg",
    creator: "Ken & Nyetta",
    license: "CC BY 2.0",
    defaultPrompt: "Describe this street scene in two concise sentences, including architecture and lighting.",
  },
  {
    id: "obj-cat",
    label: "Domestic Cat",
    alt: "A black-and-white domestic cat sitting on a textured sofa indoors",
    path: "media/assets/obj-cat.jpg",
    creator: "Smirkybec",
    license: "CC BY-SA 4.0",
    defaultPrompt: "Describe the animal, its coat markings, and where it is sitting.",
  },
  {
    id: "food-pizza",
    label: "Pizza on Plate",
    alt: "A cooked round pizza served on a ceramic plate with a metal fork beside it",
    path: "media/assets/food-pizza.jpg",
    creator: "JIP",
    license: "CC BY-SA 4.0",
    defaultPrompt: "What food and tableware are visible in this image? List the toppings you see.",
  },
  {
    id: "bicycle-object",
    label: "Bike in Snow",
    alt: "A dark mountain bicycle leaning against a stone wall beside light snow",
    path: "media/assets/bicycle-object.jpg",
    creator: "Ingolfson",
    license: "Public domain",
    defaultPrompt: "Describe the main object, its environment, and the weather conditions shown.",
  },
  {
    id: "obj-river",
    label: "Yosemite River",
    alt: "Calm river reflecting pine trees and granite cliffs in Yosemite Valley under a bright sky",
    path: "media/assets/obj-river.jpg",
    creator: "King of Hearts",
    license: "CC BY-SA 3.0",
    defaultPrompt: "Describe the landscape features, water reflections, and sky in this photograph.",
  },
  {
    id: "statistics-chart",
    label: "Survey Bar Chart",
    alt: "Vertical bar chart showing percentage survey responses for an image filter vote",
    path: "media/assets/statistics-chart.jpg",
    creator: "User:Dcrjsr",
    license: "CC BY-SA 3.0",
    defaultPrompt: "Summarize the chart title, axes, and the main trend shown by the bars.",
  },
]);

export const PROMPT_PRESETS = Object.freeze({
  caption: {
    id: "caption",
    label: "Scene Caption",
    prompt: "Describe this image clearly in two concise sentences.",
    maxNewTokens: 96,
  },
  ocr: {
    id: "ocr",
    label: "OCR / Text Readout",
    prompt: "Read and transcribe all visible text, signs, numbers, and labels in this image verbatim. If no text is visible, say 'No visible text.'",
    maxNewTokens: 128,
  },
  json: {
    id: "json",
    label: "Structured JSON",
    prompt: 'Analyze this image and reply ONLY with a valid JSON object using keys: "subject", "setting", "objects" (array of strings), "visible_text" (string or null), and "mood".',
    maxNewTokens: 160,
  },
  alt_text: {
    id: "alt_text",
    label: "WCAG Alt-Text Audit",
    prompt:
      "Write accessible web alt text for this image. Reply strictly in three labeled lines:\nALT: <concise alt text under 125 characters, no 'Image of' prefix>\nLONG: <one detailed sentence for screen readers>\nTEXT: <any visible text in the image, or None>",
    maxNewTokens: 140,
  },
  audio_describe: {
    id: "audio_describe",
    label: "Audio Description (TTS)",
    prompt:
      "Write a vivid, natural 2-sentence spoken audio description of this image for a listener who cannot see it. Use plain spoken prose with no markdown, no bullet points, and no prefixes.",
    maxNewTokens: 96,
  },
  custom: {
    id: "custom",
    label: "Custom Question",
    prompt: "What is the most noticeable detail in this image?",
    maxNewTokens: 128,
  },
});

export const PROCEDURAL_SCENES = Object.freeze({
  "road-sign": {
    id: "road-sign",
    label: "Highway Road Sign",
    defaultQuestion: "What destination, distance, exit number, and speed limit are shown on the sign?",
    defaults: {
      route: "I-95 NORTH",
      destination: "BOSTON HARBOR",
      distance: "14 MILES",
      exit: "EXIT 24B",
      speedLimit: "55",
    },
  },
  "cafe-receipt": {
    id: "cafe-receipt",
    label: "Café Receipt",
    defaultQuestion: "What is the café name, what items were ordered, and what is the total due?",
    defaults: {
      shop: "HARBOR ROASTERS",
      date: "2026-11-27",
      item1: "Oat Flat White",
      price1: "$5.50",
      item2: "Almond Croissant",
      price2: "$4.25",
      total: "$10.53",
    },
  },
  "bar-chart": {
    id: "bar-chart",
    label: "Quarterly Bar Chart",
    defaultQuestion: "Which quarter has the highest value in this chart, and what are the four values?",
    defaults: {
      title: "Edge AI Inference Speed (tok/s)",
      label1: "Q1",
      val1: 28,
      label2: "Q2",
      val2: 42,
      label3: "Q3",
      val3: 65,
      label4: "Q4",
      val4: 84,
    },
  },
  "ui-alert": {
    id: "ui-alert",
    label: "UI Status Card",
    defaultQuestion: "What status badge, metric, and button label appear in this interface card?",
    defaults: {
      title: "Local Cache Verification",
      badge: "VERIFIED",
      metricLabel: "Cached Weights",
      metricValue: "642.1 MB",
      buttonText: "Run Offline",
    },
  },
});

export function escapeHTML(s) {
  return String(s ?? "").replace(/[&<>"']/g, (c) => (
    { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]
  ));
}

/**
 * Select the empirically verified backend + dtype configuration for LFM2.5-VL-450M.
 *
 * CRITICAL EMPIRICAL INVARIANT:
 * - WebGPU uses dtype "q4f16" (319.2 MB) ONLY when a real GPUAdapter exists AND supports "shader-f16".
 * - CPU WASM MUST use { embed_tokens: "fp32", vision_encoder: "q8", decoder_model_merged: "q4" }
 *   (642.1 MB) because embed_tokens q4/q8 crashes with GatherBlockQuantized on WASM.
 */
export function selectBackendConfig({
  preferredBackend = "auto",
  hasWebGPU = false,
  hasShaderF16 = false,
} = {}) {
  const pref = String(preferredBackend || "auto").toLowerCase();
  if (pref === "wasm") {
    return {
      device: "wasm",
      dtype: { ...WASM_DTYPE },
      dtypeLabel: "embed:fp32 · vision:q8 · decoder:q4",
      sizeMB: WASM_SIZE_MB,
      reason: "forced-wasm",
      doImageSplittingDefault: false,
    };
  }
  if (hasWebGPU && hasShaderF16) {
    return {
      device: "webgpu",
      dtype: WEBGPU_DTYPE,
      dtypeLabel: "q4f16",
      sizeMB: WEBGPU_SIZE_MB,
      reason: "webgpu-shader-f16",
      doImageSplittingDefault: true,
    };
  }
  const reason = !hasWebGPU ? "no-webgpu-adapter" : "missing-shader-f16";
  return {
    device: "wasm",
    dtype: { ...WASM_DTYPE },
    dtypeLabel: "embed:fp32 · vision:q8 · decoder:q4",
    sizeMB: WASM_SIZE_MB,
    reason,
    doImageSplittingDefault: false,
  };
}

/**
 * Build a canonical LFM2.5-VL message array for single-turn or multi-turn visual Q&A.
 * Attaches `{ type: "image" }` exactly once to the first user message when `includeImage` is true.
 */
export function buildChatMessages({
  prompt,
  systemPrompt = "",
  history = [],
  includeImage = true,
} = {}) {
  const messages = [];
  const sys = String(systemPrompt || "").trim();
  if (sys) {
    messages.push({ role: "system", content: sys });
  }

  let imagePlaced = false;
  for (const turn of Array.isArray(history) ? history : []) {
    if (!turn || !turn.role) continue;
    const role = turn.role === "assistant" ? "assistant" : "user";
    const text = String(turn.text ?? turn.content ?? "").trim();
    if (!text) continue;
    if (role === "user" && includeImage && !imagePlaced) {
      messages.push({
        role: "user",
        content: [{ type: "image" }, { type: "text", text }],
      });
      imagePlaced = true;
    } else {
      messages.push({ role, content: text });
    }
  }

  const userText = String(prompt ?? "").trim() || "Describe this image.";
  if (includeImage && !imagePlaced) {
    messages.push({
      role: "user",
      content: [{ type: "image" }, { type: "text", text: userText }],
    });
  } else {
    messages.push({ role: "user", content: userText });
  }

  return messages;
}

/**
 * Render an exact preview of LFM2.5-VL's ChatML prompt template (matches chat_template.jinja).
 */
export function formatPromptPreview(messages, { addGenerationPrompt = true } = {}) {
  const parts = ["<|startoftext|>"];
  for (const msg of Array.isArray(messages) ? messages : []) {
    if (!msg || !msg.role) continue;
    let body = "";
    if (typeof msg.content === "string") {
      body = msg.content;
    } else if (Array.isArray(msg.content)) {
      body = msg.content
        .map((item) => {
          if (item?.type === "image") return "<image>";
          if (item?.type === "text") return String(item.text ?? "");
          return JSON.stringify(item);
        })
        .join("");
    }
    parts.push(`<|im_start|>${msg.role}\n${body}<|im_end|>\n`);
  }
  if (addGenerationPrompt) {
    parts.push("<|im_start|>assistant\n");
  }
  return parts.join("");
}

/**
 * Clean special tokens and stray whitespace from LFM2.5-VL streamed or decoded output.
 */
export function cleanGeneratedText(raw) {
  return String(raw ?? "")
    .replace(/<\|startoftext\|>/g, "")
    .replace(/<\|im_start\|>(?:assistant|user|system)?\n?/g, "")
    .replace(/<\|im_end\|>/g, "")
    .replace(/<\|endoftext\|>/g, "")
    .replace(/<image>/g, "")
    .replace(/\r\n?/g, "\n")
    .trim();
}

/**
 * Compute streaming throughput metrics and inter-token latencies from generation timings.
 */
export function computeStreamingStats({
  tokenCount = 0,
  ttftMs = null,
  totalMs = 0,
  tokenTimestamps = [],
} = {}) {
  const tokens = Math.max(0, Math.round(Number(tokenCount) || 0));
  const total = Math.max(0, Number(totalMs) || 0);
  const ttft = ttftMs != null && Number.isFinite(Number(ttftMs))
    ? Math.max(0, Math.round(Number(ttftMs)))
    : null;
  const decodeMs = ttft != null ? Math.max(0, total - ttft) : total;
  const tokensPerSec = total > 0 && tokens > 0 ? Number(((tokens * 1000) / total).toFixed(2)) : 0;
  const decodeTokensPerSec = decodeMs > 0 && tokens > 1
    ? Number((((tokens - 1) * 1000) / decodeMs).toFixed(2))
    : tokensPerSec;

  const ts = Array.isArray(tokenTimestamps)
    ? tokenTimestamps.map(Number).filter((n) => Number.isFinite(n) && n >= 0)
    : [];
  const interTokenLatencies = [];
  for (let i = 1; i < ts.length; i++) {
    interTokenLatencies.push(Math.max(0, Math.round(ts[i] - ts[i - 1])));
  }
  let medianItlMs = null;
  if (interTokenLatencies.length > 0) {
    const sorted = [...interTokenLatencies].sort((a, b) => a - b);
    const mid = Math.floor(sorted.length / 2);
    medianItlMs = sorted.length % 2 === 1
      ? sorted[mid]
      : Math.round((sorted[mid - 1] + sorted[mid]) / 2);
  }

  return {
    tokens,
    ttftMs: ttft,
    totalMs: Math.round(total),
    decodeMs: Math.round(decodeMs),
    tokensPerSec,
    decodeTokensPerSec,
    interTokenLatencies,
    medianItlMs,
  };
}

/**
 * Extract and validate a JSON object from VLM output (handles markdown ```json fences or inline JSON).
 */
export function parseStructuredJson(rawText) {
  const cleaned = cleanGeneratedText(rawText);
  if (!cleaned) {
    return { ok: false, data: null, raw: cleaned, error: "Empty model output" };
  }
  const fenceMatch = cleaned.match(/```(?:json)?\s*([\s\S]*?)```/i);
  const candidate = fenceMatch ? fenceMatch[1].trim() : cleaned;
  const firstBrace = candidate.indexOf("{");
  const lastBrace = candidate.lastIndexOf("}");
  const slice = firstBrace >= 0 && lastBrace > firstBrace
    ? candidate.slice(firstBrace, lastBrace + 1)
    : candidate;
  try {
    const parsed = JSON.parse(slice);
    if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
      return { ok: true, data: parsed, raw: slice, error: null };
    }
    return { ok: false, data: null, raw: slice, error: "Parsed JSON is not an object" };
  } catch (err) {
    return { ok: false, data: null, raw: cleaned, error: String(err?.message || err) };
  }
}

/**
 * Parse and audit WCAG accessibility alt-text output from LFM2.5-VL.
 */
export function evaluateAltText(rawText, { maxAltChars = 125 } = {}) {
  const cleaned = cleanGeneratedText(rawText);
  const limit = Math.max(40, Math.min(240, Number(maxAltChars) || 125));

  let alt = "";
  let longDesc = "";
  let visibleText = "";

  const altMatch = cleaned.match(/^\s*ALT\s*:[ \t]*(.*)$/im);
  const longMatch = cleaned.match(/^\s*LONG\s*:[ \t]*(.*)$/im);
  const textMatch = cleaned.match(/^\s*TEXT\s*:[ \t]*(.*)$/im);

  if (altMatch) {
    alt = altMatch[1].trim().replace(/^["']|["']$/g, "");
    longDesc = longMatch ? longMatch[1].trim() : "";
    visibleText = textMatch ? textMatch[1].trim() : "";
  } else {
    const sentences = cleaned.split(/(?<=[.!?])\s+/).filter(Boolean);
    alt = (sentences[0] || cleaned).replace(/^["']|["']$/g, "").trim();
    longDesc = sentences.length > 1 ? sentences.join(" ").trim() : cleaned;
    visibleText = "Not explicitly separated";
  }

  const warnings = [];
  if (!alt) warnings.push("Alt text is empty.");
  if (alt.length > limit) {
    warnings.push(`Alt text is ${alt.length} chars (exceeds ${limit}-char WCAG brevity target).`);
  }
  if (/^(?:an?\s+)?(?:image|photo|photograph|picture|graphic)\s+of\b/i.test(alt)) {
    warnings.push("Starts with redundant 'Image/Photo of' prefix (screen readers already announce images).");
  }
  if (alt.length > 0 && alt.length < 12) {
    warnings.push("Alt text is very short (<12 chars) — verify it conveys meaningful subject context.");
  }

  return {
    alt,
    longDesc: longDesc || alt,
    visibleText: visibleText || "None",
    altChars: alt.length,
    limit,
    withinLimit: alt.length > 0 && alt.length <= limit,
    warnings,
    pass: alt.length > 0 && warnings.length === 0,
  };
}

/**
 * Format WCAG alt-text audit batch results as Markdown or JSON.
 */
export function formatAltTextReport(entries, format = "md") {
  const items = Array.isArray(entries) ? entries : [];
  if (format === "json") {
    return JSON.stringify(
      {
        upstreamModel: UPSTREAM_MODEL,
        onnxRepo: ONNX_REPO,
        task: TASK,
        count: items.length,
        items: items.map((item) => ({
          id: item.id,
          label: item.label,
          alt: item.alt,
          altChars: item.alt?.length ?? 0,
          withinLimit: Boolean(item.withinLimit),
          longDesc: item.longDesc,
          visibleText: item.visibleText,
          warnings: item.warnings || [],
          ms: item.ms ?? null,
          device: item.device || null,
          credit: item.credit || null,
        })),
      },
      null,
      2,
    );
  }

  const lines = [
    `# LFM2.5-VL-450M WCAG Alt-Text Audit Report`,
    "",
    `- Upstream model: \`${UPSTREAM_MODEL}\` (\`${LICENSE}\`)`,
    `- Browser ONNX: \`${ONNX_REPO}\``,
    `- Audited images: ${items.length}`,
    "",
    "| Image | Alt Chars | Status | Concise `alt` |",
    "| --- | ---: | --- | --- |",
  ];

  for (const item of items) {
    const safeAlt = String(item.alt || "").replace(/\|/g, "\\|").replace(/\n+/g, " ");
    const safeLabel = String(item.label || item.id || "").replace(/\|/g, "\\|");
    const status = item.pass ? "PASS" : item.withinLimit ? "REVIEW" : "OVER LIMIT";
    lines.push(`| ${safeLabel} | ${String(item.alt || "").length} | ${status} | ${safeAlt} |`);
  }

  for (let i = 0; i < items.length; i++) {
    const item = items[i];
    const escapedAttr = String(item.alt || "").replace(/"/g, "&quot;");
    lines.push(
      "",
      `## ${i + 1}. ${item.label || item.id}`,
      "",
      `- **HTML snippet:** \`<img src="${item.src || item.id}" alt="${escapedAttr}" />\``,
      `- **Long description:** ${item.longDesc || "–"}`,
      `- **Visible text notes:** ${item.visibleText || "None"}`,
      `- **Inference:** ${item.ms != null ? `${item.ms} ms` : "–"} (${item.device || "local"})`,
    );
    if (item.credit) lines.push(`- **Photo credit:** ${item.credit}`);
    if (item.warnings?.length) {
      lines.push(`- **Audit notes:** ${item.warnings.join(" ")}`);
    }
  }

  return lines.join("\n") + "\n";
}
