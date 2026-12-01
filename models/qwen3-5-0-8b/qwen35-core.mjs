// Pure, browser-free domain logic, verified HF Hub constants, hybrid-attention topology metadata,
// ChatML prompt builders, vision-token budget estimators, JSON extraction, OCR-grounded cross-check
// metrics, and OWASP formula-safe CSV/JSON/Markdown exporters for Qwen3.5-0.8B.

export const SLUG = "qwen3-5-0-8b";
export const NAME = "Qwen3.5-0.8B";
export const UPSTREAM_MODEL = "Qwen/Qwen3.5-0.8B";
export const ONNX_REPO = "onnx-community/Qwen3.5-0.8B-ONNX";
export const TASK = "image-text-to-text";
export const ARCHITECTURE = "Qwen3_5ForConditionalGeneration";
export const MODEL_TYPE = "qwen3_5";
export const TEXT_MODEL_TYPE = "qwen3_5_text";
export const LICENSE_NAME = "Apache-2.0";
export const RUNTIME_NAME = "transformers.js";
export const RUNTIME_VERSION_LABEL = "Transformers.js 4.3.2";

// Exact HF Hub blob sizes verified from /api/models/onnx-community/Qwen3.5-0.8B-ONNX?blobs=true
export const CONFIG_JSON_BYTES = 2849;
export const GENERATION_CONFIG_BYTES = 248;
export const PREPROCESSOR_CONFIG_BYTES = 336;
export const PROCESSOR_CONFIG_BYTES = 1300;
export const TOKENIZER_CONFIG_BYTES = 10069;
export const TOKENIZER_JSON_BYTES = 19226111;
export const CONFIG_AND_TOKENIZER_BYTES =
  CONFIG_JSON_BYTES +
  GENERATION_CONFIG_BYTES +
  PREPROCESSOR_CONFIG_BYTES +
  PROCESSOR_CONFIG_BYTES +
  TOKENIZER_CONFIG_BYTES +
  TOKENIZER_JSON_BYTES; // 19,240,913 B

export const Q4F16_VISION_BYTES = 212694 + 61919744; // 62,132,438 B
export const Q4F16_EMBED_BYTES = 1064 + 147005440; // 147,006,504 B
export const Q4F16_DECODER_BYTES = 1036898 + 436662272; // 437,699,170 B
export const Q4F16_TOTAL_BYTES =
  CONFIG_AND_TOKENIZER_BYTES + Q4F16_VISION_BYTES + Q4F16_EMBED_BYTES + Q4F16_DECODER_BYTES; // 666,079,025 B
export const Q4F16_SIZE_MB = 666.1; // decimal MB (666.08 MB)
export const CATALOGUE_SIZE_MB = 666.1;

export const Q4_VISION_BYTES = 184854 + 68267008;
export const Q4_EMBED_BYTES = 857 + 162897920;
export const Q4_DECODER_BYTES = 876359 + 485425152;
export const Q4_TOTAL_BYTES =
  CONFIG_AND_TOKENIZER_BYTES + Q4_VISION_BYTES + Q4_EMBED_BYTES + Q4_DECODER_BYTES; // 736,893,063 B
export const Q4_SIZE_MB = 736.9; // decimal MB (736.89 MB)
export const Q8_SIZE_MB = 1310.25;
export const FP16_SIZE_MB = 2239.5;
export const FP32_SIZE_MB = 4451.0;

// Stage 1 multi-model OCR companion (Apache-2.0, CPU WASM)
export const PP_OCR_DET_REPO = "PaddlePaddle/PP-OCRv5_mobile_det_onnx";
export const PP_OCR_REC_REPO = "PaddlePaddle/PP-OCRv5_mobile_rec_onnx";
export const PP_OCR_SIZE_MB = 21.5;
export const COMBINED_PIPELINE_MB = 687.6;

// Verified config.json architectural hyperparameters
export const HIDDEN_SIZE = 1024;
export const NUM_LAYERS = 24;
export const FULL_ATTENTION_INTERVAL = 4;
export const NUM_ATTENTION_HEADS = 8;
export const NUM_KEY_VALUE_HEADS = 2;
export const HEAD_DIM = 256;
export const VOCAB_SIZE = 248320;
export const MAX_POSITION_EMBEDDINGS = 262144;
export const LINEAR_CONV_KERNEL_DIM = 4;
export const LINEAR_NUM_KEY_HEADS = 16;
export const LINEAR_NUM_VALUE_HEADS = 16;
export const LINEAR_KEY_HEAD_DIM = 128;
export const LINEAR_VALUE_HEAD_DIM = 128;

export const VISION_DEPTH = 12;
export const VISION_HIDDEN_SIZE = 768;
export const VISION_NUM_HEADS = 12;
export const VISION_PATCH_SIZE = 16;
export const VISION_SPATIAL_MERGE_SIZE = 2;
export const VISION_OUT_HIDDEN_SIZE = 1024;
export const VISION_STRIDE_PX = VISION_PATCH_SIZE * VISION_SPATIAL_MERGE_SIZE; // 32 px per merged vision token

export const DEFAULT_REPETITION_PENALTY = 1.15;
export const DEFAULT_MAX_NEW_TOKENS = 192;
export const DEFAULT_MAX_IMAGE_EDGE = 384;

export const LAYER_TYPES = Object.freeze(
  Array.from({ length: NUM_LAYERS }, (_, i) =>
    (i + 1) % FULL_ATTENTION_INTERVAL === 0 ? "full_attention" : "linear_attention"
  ),
);

export const WEBGPU_CONSTRAINT_NOTE =
  "Quantized Qwen3.5-0.8B (q4f16 666.1 MB / q4 736.9 MB) requires WebGPU because ONNX Runtime Web's " +
  "WASM execution provider lacks a CPU kernel for com.microsoft.GatherBlockQuantized(1) on embed_tokens " +
  "and vision_encoder pos_embed, while fp32 (4.45 GB) exceeds browser wasm32 memory limits.";

// Rights-cleared zero-person starter scenes (reusing existing media/assets/*.webp + procedural plates)
export const SCENE_CATALOG = Object.freeze([
  {
    id: "statistics-chart",
    label: "Survey Bar Chart",
    category: "Chart",
    kind: "asset",
    assetFile: "statistics-chart.webp",
    alt: "Vertical bar chart displaying image filter survey vote responses across categories",
    attribution: "User:Dcrjsr — Easy-choice votes vertBarChart.jpg — Wikimedia Commons (CC BY-SA 3.0)",
    defaultPrompt:
      "Read this bar chart carefully. Identify the chart topic, list the highest and lowest bars with approximate values, and summarize the main takeaway in 3 concise bullets.",
    expectedKeywords: ["chart", "bar", "vote", "question", "highest", "lowest"],
  },
  {
    id: "city-street",
    label: "Evora Street",
    category: "Street",
    kind: "asset",
    assetFile: "city-street.webp",
    alt: "Narrow historic European street in Evora with whitewashed buildings, tiled roofs, and parked cars",
    attribution: "Ken & Nyetta — Evora Street Scene - Apr 2011.jpg — Wikimedia Commons (CC BY 2.0)",
    defaultPrompt:
      "Describe the architectural features, street layout, lighting, and visible vehicles in this street scene in 3 concise sentences.",
    expectedKeywords: ["street", "building", "car", "narrow", "roof", "wall"],
  },
  {
    id: "bicycle-object",
    label: "Snow Bicycle",
    category: "Object",
    kind: "asset",
    assetFile: "bicycle-object.webp",
    alt: "Mountain bicycle leaning against a weathered wall outdoors in snow",
    attribution: "Ingolfson — Mountain Bike In The Snow.jpg — Wikimedia Commons (Public Domain)",
    defaultPrompt:
      "Inspect this object photo. Identify the primary object, its physical condition and environment, and 3 visible component details.",
    expectedKeywords: ["bicycle", "bike", "snow", "wheel", "wall", "frame"],
  },
  {
    id: "obj-river",
    label: "Yosemite River",
    category: "Landscape",
    kind: "asset",
    assetFile: "obj-river.webp",
    alt: "River reflecting steep granite cliffs and pine forest in Yosemite Valley",
    attribution: "King of Hearts — Valley View Yosemite August 2013 002.jpg — Wikimedia Commons (CC BY-SA 3.0)",
    defaultPrompt:
      "Analyze this landscape photograph: describe the foreground, midground, and background elements, plus the lighting and water reflection.",
    expectedKeywords: ["river", "water", "mountain", "cliff", "tree", "reflection"],
  },
  {
    id: "coffee-receipt",
    label: "Coffee Receipt",
    category: "Procedural Doc",
    kind: "procedural",
    alt: "Procedural coffee shop receipt for Northside Coffee Roasters totaling $15.50",
    attribution: "First-party procedural Canvas 2D receipt plate (MIT)",
    defaultPrompt:
      "Extract merchant, date, order number, line items with prices, tax, and total from this receipt as concise JSON.",
    expectedKeywords: ["Northside", "15.50", "4821", "4.20", "4.75", "5.40"],
  },
  {
    id: "quarterly-chart",
    label: "Q1-Q4 Revenue",
    category: "Procedural Chart",
    kind: "procedural",
    alt: "Procedural quarterly revenue bar chart showing Q1 $124k, Q2 $168k, Q3 $152k, and Q4 $215k",
    attribution: "First-party procedural Canvas 2D revenue chart plate (MIT)",
    defaultPrompt:
      "Read every quarter's bar value from this chart, calculate which quarter peaked, and return a brief JSON summary.",
    expectedKeywords: ["Q1", "Q2", "Q3", "Q4", "124", "168", "152", "215"],
  },
  {
    id: "invoice-slip",
    label: "Robotics Invoice",
    category: "Procedural Doc",
    kind: "procedural",
    alt: "Procedural business invoice INV-2026-0842 for Harbor Robotics Studio totaling $2,480.00",
    attribution: "First-party procedural Canvas 2D invoice plate (MIT)",
    defaultPrompt:
      "Extract the invoice number, client name, due date, billing email, and total amount due from this invoice as strict JSON.",
    expectedKeywords: ["INV-2026-0842", "Harbor", "2026-12-15", "2,480", "billing"],
  },
  {
    id: "hybrid-diagram",
    label: "Hybrid Block Diagram",
    category: "Procedural Diagram",
    kind: "procedural",
    alt: "Procedural architecture block diagram of a 3:1 Linear Attention to Full Attention pipeline",
    attribution: "First-party procedural Canvas 2D architecture diagram plate (MIT)",
    defaultPrompt:
      "Explain the stages shown in this system diagram from left to right and identify the ratio of Linear to Full Attention blocks.",
    expectedKeywords: ["Linear", "Full", "ViT", "18", "6", "WebGPU"],
  },
]);

export const OVERVIEW_PRESET_PROMPTS = Object.freeze([
  {
    id: "describe",
    label: "Concise Scene Analysis",
    prompt:
      "Describe the main subject, layout, colors, and 3 concrete visual details in this image in 3 concise sentences.",
  },
  {
    id: "extract-json",
    label: "Structured JSON Extract",
    prompt:
      'Return ONLY a compact JSON object with keys "subject", "category", "visible_text", and "key_details" (array of 3 short strings) describing this image.',
  },
  {
    id: "count-inventory",
    label: "Spatial Inventory",
    prompt:
      "List the major visible objects or regions from foreground to background with their approximate position (left, center, right) in 4 brief bullets.",
  },
  {
    id: "chart-doc-read",
    label: "Read Text & Numbers",
    prompt:
      "Read all visible headings, labels, numbers, and totals in this image verbatim, then write a 1-sentence summary.",
  },
]);

export const TEXT_ONLY_STARTERS = Object.freeze([
  {
    id: "hybrid-explain",
    label: "Explain Hybrid Attention",
    prompt:
      "In 3 concise bullet points, explain why alternating 3 linear-attention layers with 1 full-attention layer lowers KV-cache memory during long-context generation.",
  },
  {
    id: "json-normalize",
    label: "Parse Messy Note → JSON",
    prompt:
      'Convert this note into strict JSON with keys vendor, date, total_usd, items: "Order from Cedar Bakery on 2026-11-18: 2 sourdough loaves ($6.50 each) and 1 espresso ($3.75), total $16.75."',
  },
  {
    id: "js-function",
    label: "Write Small JS Helper",
    prompt:
      "Write a 10-line pure JavaScript function `clampResize(w, h, maxEdge)` that preserves aspect ratio and rounds dimensions to multiples of 32.",
  },
]);

export const PRACTICAL_SCHEMAS = Object.freeze([
  {
    id: "triage-json",
    label: "Universal Triage JSON",
    prompt:
      'Classify this image and return ONLY valid JSON with keys: "doc_type" (receipt|chart|invoice|street|object|landscape|diagram), "summary" (max 18 words), "key_values" (array of up to 4 short strings), "needs_review" (boolean).',
  },
  {
    id: "receipt-ledger",
    label: "Receipt / Invoice Ledger",
    prompt:
      'Extract document fields as strict JSON with keys: "vendor_or_title", "reference_id", "date", "total_or_peak", "notes". Use null for fields not visible.',
  },
  {
    id: "alt-text-seo",
    label: "Accessible Alt-Text + Tags",
    prompt:
      'Return ONLY valid JSON with keys: "alt_text" (one accurate accessible description under 24 words), "tags" (array of 4 lowercase tags), "contains_text" (boolean).',
  },
]);

export function classifyLayerTopology(layerTypes = LAYER_TYPES) {
  const list = Array.isArray(layerTypes) && layerTypes.length ? layerTypes : LAYER_TYPES;
  let linearCount = 0;
  let fullCount = 0;
  const layers = list.map((kind, idx) => {
    const isFull = kind === "full_attention";
    if (isFull) fullCount += 1;
    else linearCount += 1;
    return {
      index: idx + 1,
      kind: isFull ? "full_attention" : "linear_attention",
      shortLabel: isFull ? `L${idx + 1} Full` : `L${idx + 1} Lin`,
      kvType: isFull ? "GQA 8:2 KV-cache" : "Constant conv+recurrent state",
    };
  });
  const total = layers.length;
  const linearPct = total ? Number(((linearCount / total) * 100).toFixed(1)) : 0;
  const fullPct = total ? Number(((fullCount / total) * 100).toFixed(1)) : 0;
  const kvCacheReductionRatio = total && fullCount ? Number((total / fullCount).toFixed(1)) : 1;
  return {
    total,
    linearCount,
    fullCount,
    linearPct,
    fullPct,
    kvCacheReductionRatio,
    layers,
  };
}

export function splitThinkingOutput(rawText) {
  const text = String(rawText ?? "");
  const closeIdx = text.indexOf("</think>");
  if (closeIdx !== -1) {
    const thinking = text.slice(0, closeIdx).replace(/^<think>\s*/i, "").trim();
    const answer = text.slice(closeIdx + "</think>".length).trim();
    return { thinking, answer, inThinkingBlock: false };
  }
  if (/^\s*<think>/i.test(text)) {
    return {
      thinking: text.replace(/^\s*<think>\s*/i, "").trim(),
      answer: "",
      inThinkingBlock: true,
    };
  }
  return { thinking: "", answer: text.trim(), inThinkingBlock: false };
}

export function validateImageDimensions(width, height) {
  const w = Number(width);
  const h = Number(height);
  if (!Number.isFinite(w) || !Number.isFinite(h) || w <= 0 || h <= 0) {
    return { ok: false, reason: "Image has invalid or zero dimensions." };
  }
  if (w > 16384 || h > 16384) {
    return { ok: false, reason: `Image dimensions ${w}×${h} exceed the 16384 px browser safety limit.` };
  }
  return { ok: true, width: Math.round(w), height: Math.round(h) };
}

export function computeBoundedDimensions(
  width,
  height,
  maxEdge = DEFAULT_MAX_IMAGE_EDGE,
  stride = VISION_STRIDE_PX,
) {
  const check = validateImageDimensions(width, height);
  if (!check.ok) {
    throw new Error(check.reason);
  }
  const safeMax = Math.max(stride * 2, Math.min(1024, Math.round(Number(maxEdge) || DEFAULT_MAX_IMAGE_EDGE)));
  const longest = Math.max(check.width, check.height);
  const scale = longest > safeMax ? safeMax / longest : 1;
  const rawW = Math.max(stride, Math.round(check.width * scale));
  const rawH = Math.max(stride, Math.round(check.height * scale));
  const alignedW = Math.max(stride, Math.round(rawW / stride) * stride);
  const alignedH = Math.max(stride, Math.round(rawH / stride) * stride);
  return {
    width: alignedW,
    height: alignedH,
    scale: Number(scale.toFixed(4)),
  };
}

export function computeVisionTokenBudget(
  width,
  height,
  { patchSize = VISION_PATCH_SIZE, mergeSize = VISION_SPATIAL_MERGE_SIZE } = {},
) {
  const stride = patchSize * mergeSize;
  const gridW = Math.max(mergeSize, Math.round(Number(width || stride) / patchSize));
  const gridH = Math.max(mergeSize, Math.round(Number(height || stride) / patchSize));
  const mergedW = Math.max(1, Math.floor(gridW / mergeSize));
  const mergedH = Math.max(1, Math.floor(gridH / mergeSize));
  return {
    patchSize,
    mergeSize,
    stridePx: stride,
    gridH,
    gridW,
    rawPatches: gridH * gridW,
    mergedH,
    mergedW,
    visionTokens: mergedH * mergedW,
  };
}

export function buildChatMessages({
  systemPrompt = "",
  userPrompt = "",
  history = [],
  hasImage = false,
} = {}) {
  const messages = [];
  const cleanSys = String(systemPrompt || "").trim();
  if (cleanSys) {
    messages.push({ role: "system", content: cleanSys });
  }

  let imageAttachedInHistory = false;
  for (const turn of Array.isArray(history) ? history : []) {
    if (!turn || (turn.role !== "user" && turn.role !== "assistant")) continue;
    const text = String(turn.text ?? turn.content ?? "").trim();
    if (!text) continue;
    if (turn.role === "user" && turn.hasImage && hasImage && !imageAttachedInHistory) {
      imageAttachedInHistory = true;
      messages.push({
        role: "user",
        content: [
          { type: "image" },
          { type: "text", text },
        ],
      });
    } else {
      messages.push({ role: turn.role, content: text });
    }
  }

  const cleanUser = String(userPrompt || "").trim();
  if (cleanUser) {
    if (hasImage && !imageAttachedInHistory) {
      messages.push({
        role: "user",
        content: [
          { type: "image" },
          { type: "text", text: cleanUser },
        ],
      });
    } else {
      messages.push({ role: "user", content: cleanUser });
    }
  }
  return messages;
}

export function extractStructuredJson(rawText) {
  const text = String(rawText ?? "").trim();
  if (!text) return { ok: false, data: null, error: "Empty model output" };

  const candidates = [];
  const fenceMatch = text.match(/```(?:json)?\s*([\s\S]*?)```/i);
  if (fenceMatch && fenceMatch[1]) {
    candidates.push(fenceMatch[1].trim());
  }
  candidates.push(text);

  const firstBrace = text.indexOf("{");
  const lastBrace = text.lastIndexOf("}");
  if (firstBrace !== -1 && lastBrace > firstBrace) {
    candidates.push(text.slice(firstBrace, lastBrace + 1));
  }

  const firstBracket = text.indexOf("[");
  const lastBracket = text.lastIndexOf("]");
  if (firstBracket !== -1 && lastBracket > firstBracket) {
    candidates.push(text.slice(firstBracket, lastBracket + 1));
  }

  for (const cand of candidates) {
    try {
      const parsed = JSON.parse(cand);
      if (parsed && typeof parsed === "object") {
        return { ok: true, data: parsed, rawJson: cand, error: null };
      }
    } catch {
      // Try next candidate
    }
  }
  return { ok: false, data: null, error: "Output did not contain valid JSON" };
}

function tokenizeNormalizedWords(text) {
  return String(text ?? "")
    .toLowerCase()
    .replace(/[^a-z0-9.$%/-]+/g, " ")
    .trim()
    .split(/\s+/)
    .filter(Boolean);
}

export function computeRepetitionStats(text) {
  const words = tokenizeNormalizedWords(text);
  if (words.length < 3) {
    return { wordCount: words.length, uniqueTrigramRatio: 1, repeatedTrigrams: 0 };
  }
  const seen = new Set();
  let total = 0;
  let repeated = 0;
  for (let i = 0; i <= words.length - 3; i++) {
    const tri = `${words[i]} ${words[i + 1]} ${words[i + 2]}`;
    total += 1;
    if (seen.has(tri)) repeated += 1;
    else seen.add(tri);
  }
  return {
    wordCount: words.length,
    uniqueTrigramRatio: total ? Number((seen.size / total).toFixed(4)) : 1,
    repeatedTrigrams: repeated,
  };
}

export function computeTextOverlapMetrics(textA, textB) {
  const wordsA = tokenizeNormalizedWords(textA);
  const wordsB = tokenizeNormalizedWords(textB);
  const setA = new Set(wordsA);
  const setB = new Set(wordsB);

  let intersection = 0;
  for (const w of setA) {
    if (setB.has(w)) intersection += 1;
  }
  const union = new Set([...setA, ...setB]).size;
  const jaccard = union ? Number((intersection / union).toFixed(4)) : 1;
  const exactMatch = String(textA ?? "").trim() === String(textB ?? "").trim();
  const repA = computeRepetitionStats(textA);
  const repB = computeRepetitionStats(textB);

  return {
    jaccard,
    divergence: Number((1 - jaccard).toFixed(4)),
    exactMatch,
    sharedUniqueWords: intersection,
    wordsA: wordsA.length,
    wordsB: wordsB.length,
    repA,
    repB,
  };
}

export function buildOcrGroundedPrompt(ocrLines, taskInstruction = "") {
  const safeLines = Array.isArray(ocrLines) ? ocrLines : [];
  const instruction =
    String(taskInstruction || "").trim() ||
    'Using the image and the verified OCR text lines below, extract ALL items, totals, dates, order/invoice numbers, and contact info into ONLY valid JSON with keys "document_title", "reference_id", "date", "line_items" (array of {label, value}), "subtotal_tax_total", and "contact".';

  const formattedLines = safeLines.length
    ? safeLines
      .slice(0, 32)
      .map((line, i) => {
        const clean = String(line.text || "").trim();
        const pct = Number.isFinite(line.recScore) ? Math.round(line.recScore * 100) : 0;
        return `${i + 1}. ${clean} (${pct}%)`;
      })
      .join("\n")
    : "(No text lines detected by OCR.)";

  return `${instruction}\n\nVerified OCR lines:\n${formattedLines}`;
}

export function compareRawVsGroundedExtraction({ rawText = "", groundedText = "", ocrLines = [] } = {}) {
  const anchorTokens = new Set();
  for (const line of Array.isArray(ocrLines) ? ocrLines : []) {
    for (const tok of tokenizeNormalizedWords(line?.text || "")) {
      if (tok.length >= 2 && (/\d/.test(tok) || tok.length >= 4)) {
        anchorTokens.add(tok);
      }
    }
  }

  const scoreAgainstAnchors = (txt) => {
    const lower = String(txt || "").toLowerCase();
    const matched = [];
    const missed = [];
    for (const tok of anchorTokens) {
      if (lower.includes(tok)) matched.push(tok);
      else missed.push(tok);
    }
    const recall = anchorTokens.size ? Number((matched.length / anchorTokens.size).toFixed(4)) : 1;
    return { matched, missed, recall };
  };

  const rawScore = scoreAgainstAnchors(rawText);
  const groundedScore = scoreAgainstAnchors(groundedText);
  const rawJson = extractStructuredJson(rawText);
  const groundedJson = extractStructuredJson(groundedText);

  return {
    anchorCount: anchorTokens.size,
    rawRecall: rawScore.recall,
    groundedRecall: groundedScore.recall,
    recallDelta: Number((groundedScore.recall - rawScore.recall).toFixed(4)),
    rawMatched: rawScore.matched,
    rawMissed: rawScore.missed,
    groundedMatched: groundedScore.matched,
    groundedMissed: groundedScore.missed,
    rawJsonValid: rawJson.ok,
    groundedJsonValid: groundedJson.ok,
    rawJsonData: rawJson.data,
    groundedJsonData: groundedJson.data,
  };
}

export function detectWebGpuRequirementNote(errorMessage = "") {
  const msg = String(errorMessage || "");
  const isGatherBlock = /GatherBlockQuantized/i.test(msg);
  const isNoAdapter = /needs-webgpu|requestAdapter|WebGPU|navigator\.gpu|adapter/i.test(msg);
  return {
    requiresWebGPU: true,
    isGatherBlock,
    isNoAdapter,
    summary: isGatherBlock
      ? "CPU WASM blocked by GatherBlockQuantized(1): open in a WebGPU-enabled browser."
      : "WebGPU adapter required for Qwen3.5-0.8B (q4f16 666.1 MB / q4 736.9 MB).",
    detail: WEBGPU_CONSTRAINT_NOTE,
  };
}

// OWASP formula-injection-safe RFC 4180 CSV cell escaping
export function escapeCsvCell(value) {
  let str = value == null ? "" : String(value);
  if (/^[\s]*[=+\-@\t\r]/.test(str)) {
    str = `'${str}`;
  }
  if (/[",\r\n]/.test(str)) {
    return `"${str.replace(/"/g, '""')}"`;
  }
  return str;
}

export function formatExportCsv(rows, columns) {
  const cols = Array.isArray(columns) ? columns : [];
  const header = cols.map((c) => escapeCsvCell(c)).join(",");
  const lines = [header];
  for (const row of Array.isArray(rows) ? rows : []) {
    lines.push(cols.map((c) => escapeCsvCell(row?.[c])).join(","));
  }
  return `${lines.join("\r\n")}\r\n`;
}

export function formatExportJson(payload = {}) {
  return JSON.stringify(
    {
      modelName: NAME,
      slug: SLUG,
      upstreamModel: UPSTREAM_MODEL,
      onnxRepo: ONNX_REPO,
      task: TASK,
      architecture: ARCHITECTURE,
      license: LICENSE_NAME,
      runtime: RUNTIME_VERSION_LABEL,
      exportedAt: new Date().toISOString(),
      ...payload,
    },
    null,
    2,
  );
}

export function formatExportMarkdown(records, { title = "Qwen3.5-0.8B Export", subtitle = "" } = {}) {
  const lines = [
    `# ${title}`,
    "",
    `- **Model:** ${UPSTREAM_MODEL} (${ONNX_REPO}, ${LICENSE_NAME})`,
    `- **Runtime:** ${RUNTIME_VERSION_LABEL} (WebGPU q4f16 / q4)`,
  ];
  if (subtitle) lines.push(`- **Context:** ${subtitle}`);
  lines.push("");

  for (const rec of Array.isArray(records) ? records : []) {
    lines.push(`## ${rec.label || rec.id || "Item"}`);
    if (rec.meta) lines.push(`> ${rec.meta}`);
    lines.push("");
    if (rec.prompt) {
      lines.push(`**Prompt:** ${rec.prompt}`);
      lines.push("");
    }
    if (rec.thinking) {
      lines.push("<details><summary>Thinking trace</summary>");
      lines.push("");
      lines.push(rec.thinking);
      lines.push("");
      lines.push("</details>");
      lines.push("");
    }
    lines.push(String(rec.output || rec.answer || "(no output)").trim());
    lines.push("");
  }
  return `${lines.join("\n")}\n`;
}
