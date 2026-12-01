// Pure, browser-free core for models/glm-ocr/ (Zhipu AI GLM-OCR 0.9B VLM + BGE-Small-en-v1.5).
//
// Zero DOM dependencies, zero raw hex literals, zero external CDN dependencies:
//   - Verified HF Hub metadata & decimal-MB byte totals (onnx-community/GLM-OCR-ONNX + Xenova/bge-small-en-v1.5)
//   - 6 first-party procedural Canvas 2D document/formula/table/receipt plates (zero raster binaries)
//   - Crop geometry normalization & pixel mapping
//   - Structured Markdown / LaTeX / HTML-table / pipe-table document parser
//   - Pure-JS LaTeX-to-Math-AST engine & accessible plain-text serializer
//   - Perturbation & prompt-ablation legibility metrics (CER, token Jaccard, normalized stability)
//   - Semantic section chunking & BGE-Small-en-v1.5 CLS cosine retrieval ranker
//   - OWASP formula-safe RFC 4180 CSV, Markdown, and JSON exporters

export const SLUG = "glm-ocr";
export const NAME = "GLM-OCR";
export const UPSTREAM_MODEL = "zai-org/GLM-OCR";
export const ONNX_REPO = "onnx-community/GLM-OCR-ONNX";
export const TASK = "image-text-to-text";
export const ARCHITECTURE = "GlmOcrForConditionalGeneration";
export const MODEL_TYPE = "glm_ocr";
export const PROCESSOR_CLASS = "Glm46VProcessor";
export const IMAGE_PROCESSOR_CLASS = "Glm46VImageProcessor";
export const LICENSE_NAME = "MIT";

export const VISION_LAYERS = 24;
export const VISION_HIDDEN_SIZE = 1024;
export const VISION_OUT_HIDDEN_SIZE = 1536;
export const VISION_PATCH_SIZE = 14;
export const VISION_MERGE_SIZE = 2;
export const DECODER_LAYERS = 16;
export const DECODER_HIDDEN_SIZE = 1536;
export const DECODER_ATTN_HEADS = 16;
export const DECODER_KV_HEADS = 8;
export const VOCAB_SIZE = 59392;
export const MAX_POSITION_EMBEDDINGS = 131072;
export const IMAGE_START_TOKEN_ID = 59256;
export const IMAGE_END_TOKEN_ID = 59257;
export const IMAGE_TOKEN_ID = 59280;

// Exact HF Hub ?blobs=true verified byte sizes for onnx-community/GLM-OCR-ONNX
export const CONFIG_AND_TOKENIZER_BYTES = 2022 + 166 + 366 + 1495 + 5420559 + 5855; // 5,430,463 B
export const Q4F16_VISION_BYTES = 474559 + 262272000; // 262,746,559 B
export const Q4F16_EMBED_BYTES = 1060 + 52740096; // 52,741,156 B
export const Q4F16_DECODER_BYTES = 377830 + 336844800; // 337,222,630 B
export const Q4F16_TOTAL_BYTES =
  CONFIG_AND_TOKENIZER_BYTES + Q4F16_VISION_BYTES + Q4F16_EMBED_BYTES + Q4F16_DECODER_BYTES; // 658,140,808 B
export const Q4F16_SIZE_MB = 658.14;
export const CATALOGUE_SIZE_MB = 658.1;

export const Q4_VISION_BYTES = 424697 + 304547840; // 304,972,537 B
export const Q4_EMBED_BYTES = 854 + 58441728; // 58,442,582 B
export const Q4_DECODER_BYTES = 313836 + 373217280; // 373,531,116 B
export const Q4_TOTAL_BYTES =
  CONFIG_AND_TOKENIZER_BYTES + Q4_VISION_BYTES + Q4_EMBED_BYTES + Q4_DECODER_BYTES; // 742,376,698 B
export const Q4_SIZE_MB = 742.38;
export const Q4_CATALOGUE_SIZE_MB = 742.4;

export const SESSION_BREAKDOWN_Q4F16 = Object.freeze([
  Object.freeze({
    id: "vision_encoder",
    label: "vision_encoder_q4f16",
    role: "24-layer ViT patch-14 vision encoder + 2x2 spatial merger (1024 -> 1536)",
    bytes: Q4F16_VISION_BYTES,
    sizeMB: Number((Q4F16_VISION_BYTES / 1e6).toFixed(1)),
  }),
  Object.freeze({
    id: "embed_tokens",
    label: "embed_tokens_q4f16",
    role: "59,392-vocab token embedding lookup (GatherBlockQuantized on WebGPU)",
    bytes: Q4F16_EMBED_BYTES,
    sizeMB: Number((Q4F16_EMBED_BYTES / 1e6).toFixed(1)),
  }),
  Object.freeze({
    id: "decoder_model_merged",
    label: "decoder_model_merged_q4f16",
    role: "16-layer GQA mRoPE causal decoder with FP16 KV cache",
    bytes: Q4F16_DECODER_BYTES,
    sizeMB: Number((Q4F16_DECODER_BYTES / 1e6).toFixed(1)),
  }),
  Object.freeze({
    id: "configs_tokenizer",
    label: "tokenizer + processor configs",
    role: "Glm46VProcessor + 59.4k BPE tokenizer.json + generation config",
    bytes: CONFIG_AND_TOKENIZER_BYTES,
    sizeMB: Number((CONFIG_AND_TOKENIZER_BYTES / 1e6).toFixed(1)),
  }),
]);

// Stage 2 paired model for Multi-Model semantic document search
export const BGE_UPSTREAM_MODEL = "BAAI/bge-small-en-v1.5";
export const BGE_ONNX_REPO = "Xenova/bge-small-en-v1.5";
export const BGE_TASK = "feature-extraction";
export const BGE_DIM = 384;
export const BGE_DTYPE = "q8";
export const BGE_DEVICE = "wasm";
export const BGE_LICENSE = "MIT";
export const BGE_WASM_TOTAL_BYTES = 34014426 + 683 + 674 + 125 + 711396 + 366; // 34,727,670 B
export const BGE_SIZE_MB = 34.7;
export const BGE_EXACT_SIZE_MB = 34.73;
export const COMBINED_PIPELINE_MB = Number((CATALOGUE_SIZE_MB + BGE_SIZE_MB).toFixed(1)); // 692.8 MB
export const BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: ";

export const PLATE_WIDTH = 960;
export const PLATE_HEIGHT = 640;
export const MAX_UPLOAD_BYTES = 20 * 1024 * 1024;
export const MAX_UPLOAD_SIDE = 1600;

export const TASK_PREFIXES = Object.freeze([
  Object.freeze({
    id: "text",
    label: "Text Recognition:",
    shortLabel: "Text",
    prompt: "Text Recognition:",
    hint: "Extracts full page headings, body paragraphs, inline symbols, and display equations as structured Markdown.",
  }),
  Object.freeze({
    id: "formula",
    label: "Formula Recognition:",
    shortLabel: "Formula",
    prompt: "Formula Recognition:",
    hint: "Focuses GLM-OCR on a display equation region to emit clean LaTeX math.",
  }),
  Object.freeze({
    id: "table",
    label: "Table Recognition:",
    shortLabel: "Table",
    prompt: "Table Recognition:",
    hint: "Reconstructs bordered or grid tables into structured HTML/Markdown columns and rows.",
  }),
]);

export const DOCUMENT_PLATES = Object.freeze([
  Object.freeze({
    id: "arxiv-theorem",
    label: "Quadratic & Energy Theorem",
    shortLabel: "Theorem",
    category: "Paper + Formula",
    defaultTask: "text",
    defaultCrop: Object.freeze({ x: 0.12, y: 0.30, w: 0.76, h: 0.28 }),
    summary: "Journal preprint page featuring the quadratic root fraction, discriminant note, and E = mc².",
    sampleQuestions: Object.freeze([
      "How does the discriminant determine real or complex roots?",
      "What is the relativistic rest-mass energy equation and speed of light?",
    ]),
  }),
  Object.freeze({
    id: "attention-table",
    label: "Transformer Complexity Table",
    shortLabel: "ML Table",
    category: "Paper + Table",
    defaultTask: "table",
    defaultCrop: Object.freeze({ x: 0.05, y: 0.44, w: 0.90, h: 0.44 }),
    summary: "Machine learning handout pairing Scaled Dot-Product Attention with a 3-layer complexity comparison table.",
    sampleQuestions: Object.freeze([
      "Which layer type has O(n^2 d) complexity per layer and O(1) path length?",
      "How is scaled dot-product attention computed from Q, K, and V?",
    ]),
  }),
  Object.freeze({
    id: "lab-receipt",
    label: "Field Lab Equipment Receipt",
    shortLabel: "Receipt",
    category: "Receipt + Totals",
    defaultTask: "table",
    defaultCrop: Object.freeze({ x: 0.06, y: 0.28, w: 0.88, h: 0.56 }),
    summary: "Synthetic hardware lab procurement receipt with SKU lines, unit prices, subtotal, tax, and invoice total.",
    sampleQuestions: Object.freeze([
      "What is the total amount due including tax on invoice INV-2026-408?",
      "How much did the optical calibration target cost per unit?",
    ]),
  }),
  Object.freeze({
    id: "gaussian-notes",
    label: "Gaussian & Euler Notes",
    shortLabel: "Formulas",
    category: "Calculus + Math",
    defaultTask: "formula",
    defaultCrop: Object.freeze({ x: 0.10, y: 0.27, w: 0.80, h: 0.23 }),
    summary: "Seminar math notes presenting the Gaussian integral ∫ e^(-x²) dx = √π, normal density, and Euler's identity.",
    sampleQuestions: Object.freeze([
      "What value does the improper Gaussian integral equal?",
      "What constants are linked by Euler's identity?",
    ]),
  }),
  Object.freeze({
    id: "api-spec-memo",
    label: "Edge Inference SLA Spec",
    shortLabel: "Tech Memo",
    category: "Multi-Section Doc",
    defaultTask: "text",
    defaultCrop: Object.freeze({ x: 0.04, y: 0.14, w: 0.92, h: 0.78 }),
    summary: "Multi-section engineering specification covering WebGPU latency budgets, Cache Storage policy, and offline privacy guarantees.",
    sampleQuestions: Object.freeze([
      "What is the memory budget and cache policy for browser weights?",
      "How does the system guarantee zero server egress during OCR?",
      "What target decoding speed is required on Apple Silicon WebGPU?",
    ]),
  }),
  Object.freeze({
    id: "quarterly-metrics",
    label: "Q4 Telemetry Ledger",
    shortLabel: "Q4 Ledger",
    category: "Dense Grid",
    defaultTask: "table",
    defaultCrop: Object.freeze({ x: 0.05, y: 0.24, w: 0.90, h: 0.56 }),
    summary: "Dense 4-region Q4 reliability and throughput ledger table for multi-page batch digitization and stress audits.",
    sampleQuestions: Object.freeze([
      "Which region achieved the highest uptime percentage in Q4?",
      "What was the p95 latency in EU-West during Q4?",
    ]),
  }),
]);

export const CORE_OVERVIEW_PLATE_IDS = Object.freeze([
  "arxiv-theorem",
  "attention-table",
  "lab-receipt",
  "gaussian-notes",
]);

export const PRACTICAL_STARTER_IDS = Object.freeze([
  "arxiv-theorem",
  "attention-table",
  "lab-receipt",
  "api-spec-memo",
]);

export const PRACTICAL_EXTRA_IDS = Object.freeze([
  "gaussian-notes",
  "quarterly-metrics",
]);

export const PERTURBATION_SPECS = Object.freeze([
  Object.freeze({
    id: "baseline",
    label: "Clean Baseline",
    shortLabel: "Baseline",
    taskMode: "text",
    kind: "clean",
    description: "Unmodified 960×640 procedural document plate with Text Recognition: prompt.",
  }),
  Object.freeze({
    id: "rotate-skew",
    label: "Rotated Scan",
    shortLabel: "Skew",
    taskMode: "text",
    kind: "rotate",
    description: "Simulates handheld phone capture tilted off-axis before deskewing.",
  }),
  Object.freeze({
    id: "low-contrast",
    label: "Low-Contrast Fade",
    shortLabel: "Faded",
    taskMode: "text",
    kind: "fade",
    description: "Washed-out photocopy ink + warm yellowed paper background.",
  }),
  Object.freeze({
    id: "dense-grid",
    label: "Ruled Grid + Speckles",
    shortLabel: "Grid Noise",
    taskMode: "text",
    kind: "grid",
    description: "Engineering notebook ruling lines and scan dust overlaid across glyphs.",
  }),
  Object.freeze({
    id: "prompt-ablation",
    label: "Prompt-Task Ablation",
    shortLabel: "Alt Prompt",
    taskMode: "table",
    kind: "ablation",
    description: "Same clean pixels probed with an alternate GLM-OCR task prefix to measure prompt steering.",
  }),
]);

export const DEFAULT_SEARCH_QUERIES = Object.freeze([
  "What is the memory budget and cache policy for browser weights?",
  "How does the system guarantee zero server egress during OCR?",
  "What target decoding speed is required on Apple Silicon WebGPU?",
  "Which layer type has O(n^2 d) complexity per layer?",
]);

export function getTaskPrefix(id) {
  return TASK_PREFIXES.find((t) => t.id === id) || TASK_PREFIXES[0];
}

export function getDocumentPlate(id) {
  return DOCUMENT_PLATES.find((p) => p.id === id) || DOCUMENT_PLATES[0];
}

export function clamp(v, min, max) {
  return Math.max(min, Math.min(max, v));
}

// ── 1. Procedural Canvas 2D Document / Formula / Table / Receipt Plates ──────
// Strictly rgb(...) colors (zero raw hex, zero external raster images).

function drawPageChrome(ctx, W, H, headerLeft, headerRight) {
  ctx.fillStyle = "rgb(255 255 255)";
  ctx.fillRect(0, 0, W, H);
  ctx.fillStyle = "rgb(248 247 243)";
  ctx.fillRect(0, 0, W, 54);
  ctx.strokeStyle = "rgb(212 208 198)";
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.moveTo(42, 54);
  ctx.lineTo(W - 42, 54);
  ctx.stroke();

  ctx.fillStyle = "rgb(78 74 68)";
  ctx.font = "600 15px Georgia, serif";
  ctx.textAlign = "left";
  ctx.fillText(headerLeft, 42, 34);
  ctx.textAlign = "right";
  ctx.fillText(headerRight, W - 42, 34);
  ctx.textAlign = "left";
}

function drawCanvasFraction(ctx, { cx, barY, num, den, numFont, denFont, minBarW = 110, padX = 18 }) {
  ctx.save();
  ctx.textAlign = "center";
  ctx.fillStyle = "rgb(18 18 18)";
  ctx.font = numFont || "32px Georgia, serif";
  const numW = ctx.measureText(num).width;
  ctx.font = denFont || numFont || "32px Georgia, serif";
  const denW = ctx.measureText(den).width;
  const barW = Math.max(minBarW, Math.max(numW, denW) + padX * 2);

  ctx.font = numFont || "32px Georgia, serif";
  ctx.fillText(num, cx, barY - 14);
  ctx.fillRect(cx - barW / 2, barY, barW, 2.5);
  ctx.font = denFont || numFont || "32px Georgia, serif";
  ctx.fillText(den, cx, barY + 38);
  ctx.restore();
  return barW;
}

function drawArxivTheoremPlate(ctx, W, H) {
  drawPageChrome(ctx, W, H, "JOURNAL OF FOUNDATIONAL ANALYSIS · PREPRINT", "p. 14");

  ctx.fillStyle = "rgb(18 18 18)";
  ctx.font = "bold 29px Georgia, serif";
  ctx.fillText("Theorem 1 (Quadratic Roots & Relativistic Energy).", 46, 110);

  ctx.font = "22px Georgia, serif";
  ctx.fillText("For any real coefficients with a ≠ 0, the roots of ax² + bx + c = 0 satisfy:", 46, 162);

  ctx.fillStyle = "rgb(250 250 248)";
  ctx.fillRect(88, 198, W - 176, 146);
  ctx.strokeStyle = "rgb(218 214 204)";
  ctx.lineWidth = 1.2;
  ctx.strokeRect(88, 198, W - 176, 146);

  ctx.fillStyle = "rgb(18 18 18)";
  ctx.font = "italic 38px Georgia, serif";
  ctx.fillText("x =", 242, 282);
  drawCanvasFraction(ctx, {
    cx: 492,
    barY: 269,
    num: "−b ± √(b² − 4ac)",
    den: "2a",
    numFont: "35px Georgia, serif",
    denFont: "35px Georgia, serif",
    minBarW: 310,
  });
  ctx.font = "20px Georgia, serif";
  ctx.fillStyle = "rgb(72 68 62)";
  ctx.textAlign = "right";
  ctx.fillText("(1)", W - 110, 278);
  ctx.textAlign = "left";

  ctx.fillStyle = "rgb(18 18 18)";
  ctx.font = "22px Georgia, serif";
  ctx.fillText("The discriminant Δ = b² − 4ac determines whether roots are real or complex.", 46, 404);
  ctx.fillText("In relativistic kinematics, total rest-mass energy satisfies the invariant:", 46, 456);

  ctx.font = "italic 35px Georgia, serif";
  ctx.textAlign = "center";
  ctx.fillText("E = mc²   (c = 2.998 × 10⁸ m/s)", W / 2, 526);
  ctx.textAlign = "left";

  ctx.fillStyle = "rgb(88 84 78)";
  ctx.font = "18px Georgia, serif";
  ctx.fillText("Remark: Evaluate Δ before taking the square root to preserve numerical stability.", 46, 588);
}

function drawAttentionTablePlate(ctx, W, H) {
  drawPageChrome(ctx, W, H, "NEURAL SEQUENCE ARCHITECTURES · TECHNICAL REPORT", "Section 3.2");

  ctx.fillStyle = "rgb(18 18 18)";
  ctx.font = "bold 27px Georgia, serif";
  ctx.fillText("3.2 Scaled Dot-Product Attention & Layer Complexity", 46, 104);

  ctx.font = "21px Georgia, serif";
  ctx.fillText("Given queries Q, keys K of dimension d_k, and values V, attention weights are:", 46, 148);

  ctx.fillStyle = "rgb(250 250 248)";
  ctx.fillRect(68, 170, W - 136, 102);
  ctx.strokeStyle = "rgb(218 214 204)";
  ctx.lineWidth = 1.2;
  ctx.strokeRect(68, 170, W - 136, 102);

  ctx.fillStyle = "rgb(18 18 18)";
  ctx.font = "27px Georgia, serif";
  ctx.fillText("Attention(Q, K, V) = softmax(", 102, 232);
  drawCanvasFraction(ctx, {
    cx: 562,
    barY: 221,
    num: "Q Kᵀ",
    den: "√d_k",
    numFont: "28px Georgia, serif",
    denFont: "28px Georgia, serif",
    minBarW: 118,
  });
  ctx.font = "27px Georgia, serif";
  ctx.fillText(") V", 642, 232);

  ctx.font = "bold 20px Georgia, serif";
  ctx.fillText("Table 1: Complexity per layer, sequential operations, and path length.", 46, 314);

  const tx = 48;
  const ty = 334;
  const colW = [228, 224, 214, 198];
  const rowH = 58;
  const headers = ["Layer Type", "Complexity / Layer", "Sequential Ops", "Max Path Length"];
  const rows = [
    ["Self-Attention", "O(n² · d)", "O(1)", "O(1)"],
    ["Recurrent", "O(n · d²)", "O(n)", "O(n)"],
    ["Convolutional", "O(k · n · d²)", "O(1)", "O(log_k(n))"],
  ];

  let cx = tx;
  ctx.fillStyle = "rgb(238 236 228)";
  ctx.fillRect(tx, ty, colW.reduce((a, b) => a + b, 0), rowH);
  ctx.strokeStyle = "rgb(90 86 80)";
  ctx.lineWidth = 1.5;
  ctx.strokeRect(tx, ty, colW.reduce((a, b) => a + b, 0), rowH * (rows.length + 1));

  ctx.fillStyle = "rgb(18 18 18)";
  ctx.font = "bold 18px Georgia, serif";
  for (let i = 0; i < headers.length; i++) {
    ctx.fillText(headers[i], cx + 12, ty + 35);
    if (i > 0) {
      ctx.beginPath();
      ctx.moveTo(cx, ty);
      ctx.lineTo(cx, ty + rowH * (rows.length + 1));
      ctx.stroke();
    }
    cx += colW[i];
  }

  ctx.font = "19px Georgia, serif";
  for (let r = 0; r < rows.length; r++) {
    const ry = ty + rowH * (r + 1);
    ctx.beginPath();
    ctx.moveTo(tx, ry);
    ctx.lineTo(tx + colW.reduce((a, b) => a + b, 0), ry);
    ctx.stroke();
    let rx = tx;
    for (let c = 0; c < rows[r].length; c++) {
      ctx.fillText(rows[r][c], rx + 12, ry + 36);
      rx += colW[c];
    }
  }
}

function drawLabReceiptPlate(ctx, W, H) {
  drawPageChrome(ctx, W, H, "NORTHFIELD OPTICS & BENCH SUPPLIES · RECEIPT", "INV-2026-408");

  ctx.fillStyle = "rgb(18 18 18)";
  ctx.font = "bold 26px Georgia, serif";
  ctx.fillText("Procurement Receipt — Research Lab Bench #4", 46, 102);

  ctx.font = "19px monospace";
  ctx.fillStyle = "rgb(52 48 44)";
  ctx.fillText("Date: 2026-11-18   PO Ref: LAB-8821   Terms: Paid on Delivery", 46, 138);

  const tx = 48;
  const ty = 166;
  const colW = [148, 344, 96, 136, 140];
  const totalW = colW.reduce((a, b) => a + b, 0);
  const rowH = 54;
  const headers = ["SKU", "Item Description", "Qty", "Unit USD", "Line Total"];
  const rows = [
    ["OPT-104", "Optical Calibration Target (A4)", "2", "$48.00", "$96.00"],
    ["LED-220", "5600K Diffused Document Lamp", "1", "$134.50", "$134.50"],
    ["STD-091", "Anodized Overhead Copy Stand", "1", "$89.00", "$89.00"],
    ["CBL-018", "Shielded USB-C Capture Cable", "3", "$14.00", "$42.00"],
  ];

  ctx.fillStyle = "rgb(240 238 232)";
  ctx.fillRect(tx, ty, totalW, rowH);
  ctx.strokeStyle = "rgb(84 80 74)";
  ctx.lineWidth = 1.4;
  ctx.strokeRect(tx, ty, totalW, rowH * (rows.length + 1));

  ctx.fillStyle = "rgb(18 18 18)";
  ctx.font = "bold 17px monospace";
  let cx = tx;
  for (let i = 0; i < headers.length; i++) {
    ctx.fillText(headers[i], cx + 10, ty + 33);
    if (i > 0) {
      ctx.beginPath();
      ctx.moveTo(cx, ty);
      ctx.lineTo(cx, ty + rowH * (rows.length + 1));
      ctx.stroke();
    }
    cx += colW[i];
  }

  ctx.font = "17px monospace";
  for (let r = 0; r < rows.length; r++) {
    const ry = ty + rowH * (r + 1);
    ctx.beginPath();
    ctx.moveTo(tx, ry);
    ctx.lineTo(tx + totalW, ry);
    ctx.stroke();
    let rx = tx;
    for (let c = 0; c < rows[r].length; c++) {
      ctx.fillText(rows[r][c], rx + 10, ry + 34);
      rx += colW[c];
    }
  }

  const footY = ty + rowH * (rows.length + 1) + 46;
  ctx.font = "20px monospace";
  ctx.fillStyle = "rgb(30 28 26)";
  ctx.fillText("Subtotal: $361.50", 560, footY);
  ctx.fillText("Sales Tax (8.0%): $28.92", 560, footY + 34);
  ctx.font = "bold 24px monospace";
  ctx.fillText("Total Due: $390.42", 560, footY + 74);

  ctx.font = "16px Georgia, serif";
  ctx.fillStyle = "rgb(82 78 72)";
  ctx.fillText("Synthetic procedural receipt plate — zero real customer PII.", 48, footY + 72);
}

function drawGaussianNotesPlate(ctx, W, H) {
  drawPageChrome(ctx, W, H, "SEMINAR NOTES IN PROBABILITY & COMPLEX ANALYSIS", "Lecture 4");

  ctx.fillStyle = "rgb(18 18 18)";
  ctx.font = "bold 28px Georgia, serif";
  ctx.fillText("2. The Gaussian Integral & Normal Density", 46, 108);

  ctx.font = "21px Georgia, serif";
  ctx.fillText("Evaluating the polar Jacobian gives the fundamental improper integral:", 46, 152);

  ctx.fillStyle = "rgb(250 250 248)";
  ctx.fillRect(88, 178, W - 176, 118);
  ctx.strokeStyle = "rgb(218 214 204)";
  ctx.lineWidth = 1.2;
  ctx.strokeRect(88, 178, W - 176, 118);

  ctx.fillStyle = "rgb(18 18 18)";
  ctx.font = "52px Georgia, serif";
  ctx.fillText("∫", 242, 254);
  ctx.font = "18px Georgia, serif";
  ctx.fillText("∞", 272, 210);
  ctx.fillText("−∞", 268, 280);
  ctx.font = "italic 35px Georgia, serif";
  ctx.fillText("e", 316, 248);
  ctx.font = "23px Georgia, serif";
  ctx.fillText("−x²", 336, 226);
  ctx.font = "italic 35px Georgia, serif";
  ctx.fillText("dx = √π", 392, 248);
  ctx.font = "20px Georgia, serif";
  ctx.fillStyle = "rgb(72 68 62)";
  ctx.textAlign = "right";
  ctx.fillText("(2.1)", W - 110, 246);
  ctx.textAlign = "left";

  ctx.fillStyle = "rgb(18 18 18)";
  ctx.font = "21px Georgia, serif";
  ctx.fillText("Standard normal probability density with mean μ and variance σ²:", 46, 352);

  ctx.font = "italic 32px Georgia, serif";
  ctx.fillText("f(x) =", 148, 444);
  drawCanvasFraction(ctx, {
    cx: 334,
    barY: 432,
    num: "1",
    den: "σ √(2π)",
    numFont: "30px Georgia, serif",
    denFont: "30px Georgia, serif",
    minBarW: 150,
  });
  ctx.font = "italic 32px Georgia, serif";
  ctx.fillText("exp( −(x − μ)² / 2σ² )", 436, 444);

  ctx.fillStyle = "rgb(42 38 34)";
  ctx.font = "23px Georgia, serif";
  ctx.fillText("Euler's Identity:   e^(iπ) + 1 = 0", 46, 548);
  ctx.fillStyle = "rgb(88 84 78)";
  ctx.font = "17px Georgia, serif";
  ctx.fillText("Connects five fundamental mathematical constants in one relation.", 46, 588);
}

function drawApiSpecMemoPlate(ctx, W, H) {
  drawPageChrome(ctx, W, H, "EDGE INFERENCE ARCHITECTURE SPEC · RFC-042", "Rev 2.1");

  ctx.fillStyle = "rgb(18 18 18)";
  ctx.font = "bold 27px Georgia, serif";
  ctx.fillText("Browser-Local Document OCR & Search SLA", 46, 102);

  ctx.font = "bold 21px Georgia, serif";
  ctx.fillText("1. Zero-Egress OCR Privacy Boundary", 46, 154);
  ctx.font = "19px Georgia, serif";
  ctx.fillText("During local browser OCR, all uploaded scans, cropped equations, and Markdown stay", 46, 186);
  ctx.fillText("strictly inside your browser tab with zero server egress or external network upload.", 46, 214);

  ctx.font = "bold 21px Georgia, serif";
  ctx.fillText("2. WebGPU Memory Budget & Cache Storage Policy", 46, 272);
  ctx.font = "19px Georgia, serif";
  ctx.fillText("Quantized q4f16 ONNX weights (658.1 MB total across vision, embed, and decoder)", 46, 304);
  ctx.fillText("are cached once in Cache Storage and auto-initialised on return visits without re-fetching.", 46, 332);

  ctx.font = "bold 21px Georgia, serif";
  ctx.fillText("3. Streaming Decode & Latency Targets", 46, 390);
  ctx.font = "19px Georgia, serif";
  ctx.fillText("On Apple Silicon Metal WebGPU, GLM-OCR targets at least 40 tok/s with incremental", 46, 422);
  ctx.fillText("TextStreamer callbacks emitted off the main thread every 45 ms to protect INP.", 46, 450);

  ctx.font = "bold 21px Georgia, serif";
  ctx.fillText("4. Dense Semantic Retrieval Stage", 46, 508);
  ctx.font = "19px Georgia, serif";
  ctx.fillText("Extracted Markdown blocks are embedded locally on CPU WASM using bge-small-en-v1.5", 46, 540);
  ctx.fillText("(34.7 MB, 384-d CLS pooling) for instant offline semantic passage search.", 46, 568);
}

function drawQuarterlyMetricsPlate(ctx, W, H) {
  drawPageChrome(ctx, W, H, "GLOBAL EDGE TELEMETRY LEDGER · Q4 SUMMARY", "Sheet 2 of 2");

  ctx.fillStyle = "rgb(18 18 18)";
  ctx.font = "bold 26px Georgia, serif";
  ctx.fillText("Q4 Regional Availability & Inference Throughput", 46, 102);

  const tx = 48;
  const ty = 136;
  const colW = [184, 166, 168, 174, 172];
  const totalW = colW.reduce((a, b) => a + b, 0);
  const rowH = 60;
  const headers = ["Region", "Uptime (%)", "p95 Latency", "Mean tok/s", "Cache Hit"];
  const rows = [
    ["US-East", "99.97%", "184 ms", "54.2 tok/s", "94.8%"],
    ["EU-West", "99.99%", "162 ms", "58.6 tok/s", "96.2%"],
    ["AP-Tokyo", "99.95%", "196 ms", "51.4 tok/s", "93.1%"],
    ["SA-East", "99.92%", "228 ms", "47.9 tok/s", "91.5%"],
  ];

  ctx.fillStyle = "rgb(238 236 228)";
  ctx.fillRect(tx, ty, totalW, rowH);
  ctx.strokeStyle = "rgb(82 78 72)";
  ctx.lineWidth = 1.5;
  ctx.strokeRect(tx, ty, totalW, rowH * (rows.length + 1));

  ctx.fillStyle = "rgb(18 18 18)";
  ctx.font = "bold 18px Georgia, serif";
  let cx = tx;
  for (let i = 0; i < headers.length; i++) {
    ctx.fillText(headers[i], cx + 12, ty + 37);
    if (i > 0) {
      ctx.beginPath();
      ctx.moveTo(cx, ty);
      ctx.lineTo(cx, ty + rowH * (rows.length + 1));
      ctx.stroke();
    }
    cx += colW[i];
  }

  ctx.font = "19px monospace";
  for (let r = 0; r < rows.length; r++) {
    const ry = ty + rowH * (r + 1);
    ctx.beginPath();
    ctx.moveTo(tx, ry);
    ctx.lineTo(tx + totalW, ry);
    ctx.stroke();
    let rx = tx;
    for (let c = 0; c < rows[r].length; c++) {
      ctx.fillText(rows[r][c], rx + 12, ry + 37);
      rx += colW[c];
    }
  }

  ctx.font = "18px Georgia, serif";
  ctx.fillStyle = "rgb(60 56 52)";
  ctx.fillText("Summary: EU-West led Q4 reliability at 99.99% uptime and 58.6 tok/s mean decode.", 48, 504);
  ctx.fillText("All metrics computed from synthetic procedural benchmark data.", 48, 540);
}

export function renderDocumentPlate(ctx, plateId, width = PLATE_WIDTH, height = PLATE_HEIGHT) {
  ctx.save();
  if (plateId === "attention-table") {
    drawAttentionTablePlate(ctx, width, height);
  } else if (plateId === "lab-receipt") {
    drawLabReceiptPlate(ctx, width, height);
  } else if (plateId === "gaussian-notes") {
    drawGaussianNotesPlate(ctx, width, height);
  } else if (plateId === "api-spec-memo") {
    drawApiSpecMemoPlate(ctx, width, height);
  } else if (plateId === "quarterly-metrics") {
    drawQuarterlyMetricsPlate(ctx, width, height);
  } else {
    drawArxivTheoremPlate(ctx, width, height);
  }
  ctx.restore();
  return getDocumentPlate(plateId);
}

// ── 2. Crop Region Geometry & Image Dimension Guards ─────────────────────────

export function validateImageDimensions(width, height) {
  const w = Number(width);
  const h = Number(height);
  if (!Number.isFinite(w) || !Number.isFinite(h) || w <= 0 || h <= 0) {
    return { ok: false, reason: "Image has invalid or zero dimensions." };
  }
  if (w > 16384 || h > 16384) {
    return { ok: false, reason: `Image dimensions (${w}×${h}) exceed safe browser canvas bounds.` };
  }
  return { ok: true, width: Math.round(w), height: Math.round(h) };
}

export function computeBoundedDimensions(width, height, maxSide = MAX_UPLOAD_SIDE) {
  const w = Math.max(1, Math.round(Number(width) || 1));
  const h = Math.max(1, Math.round(Number(height) || 1));
  const longest = Math.max(w, h);
  if (longest <= maxSide) return { width: w, height: h, scale: 1 };
  const scale = maxSide / longest;
  return {
    width: Math.max(1, Math.round(w * scale)),
    height: Math.max(1, Math.round(h * scale)),
    scale,
  };
}

export function normalizeCropRect(rect, minSpan = 0.08) {
  if (!rect) return null;
  let x = Number(rect.x);
  let y = Number(rect.y);
  let w = Number(rect.w);
  let h = Number(rect.h);
  if (![x, y, w, h].every(Number.isFinite)) return null;
  if (w < 0) {
    x += w;
    w = -w;
  }
  if (h < 0) {
    y += h;
    h = -h;
  }
  x = clamp(x, 0, 1 - minSpan);
  y = clamp(y, 0, 1 - minSpan);
  w = clamp(w, minSpan, 1 - x);
  h = clamp(h, minSpan, 1 - y);
  return {
    x: Number(x.toFixed(4)),
    y: Number(y.toFixed(4)),
    w: Number(w.toFixed(4)),
    h: Number(h.toFixed(4)),
  };
}

export function cropRectToPixels(normRect, imgW, imgH) {
  const r = normalizeCropRect(normRect);
  if (!r) return { sx: 0, sy: 0, sw: imgW, sh: imgH };
  const sx = Math.max(0, Math.floor(r.x * imgW));
  const sy = Math.max(0, Math.floor(r.y * imgH));
  const sw = Math.max(24, Math.min(imgW - sx, Math.round(r.w * imgW)));
  const sh = Math.max(24, Math.min(imgH - sy, Math.round(r.h * imgH)));
  return { sx, sy, sw, sh };
}

// ── 3. Structured Markdown / LaTeX / HTML-Table Document Parser ──────────────

function stripHtmlTags(s) {
  return String(s || "")
    .replace(/<br\s*\/?>/gi, " ")
    .replace(/<[^>]+>/g, "")
    .replace(/&amp;/g, "&")
    .replace(/&lt;/g, "<")
    .replace(/&gt;/g, ">")
    .replace(/&quot;/g, '"')
    .replace(/&#39;/g, "'")
    .replace(/\s+/g, " ")
    .trim();
}

export function parseHtmlTableBlock(htmlText) {
  const rows = [];
  const trMatches = [...String(htmlText || "").matchAll(/<tr\b[^>]*>([\s\S]*?)<\/tr>/gi)];
  for (const m of trMatches) {
    const cells = [...m[1].matchAll(/<(t[hd])\b[^>]*>([\s\S]*?)<\/\1>/gi)].map((c) => ({
      isHeader: c[1].toLowerCase() === "th",
      text: stripHtmlTags(c[2]),
    }));
    if (cells.length > 0) rows.push(cells);
  }
  if (rows.length === 0) return null;
  const firstIsHeader = rows[0].every((c) => c.isHeader) || rows.length > 1;
  const headers = firstIsHeader ? rows[0].map((c) => c.text) : [];
  const bodyRows = firstIsHeader
    ? rows.slice(1).map((r) => r.map((c) => c.text))
    : rows.map((r) => r.map((c) => c.text));
  return { headers, rows: bodyRows };
}

function parsePipeRow(line) {
  let trimmed = line.trim();
  if (trimmed.startsWith("|")) trimmed = trimmed.slice(1);
  if (trimmed.endsWith("|")) trimmed = trimmed.slice(0, -1);
  return trimmed.split("|").map((cell) => cell.trim());
}

function isPipeSeparator(line) {
  const cells = parsePipeRow(line);
  return cells.length >= 2 && cells.every((c) => /^:?-{2,}:?$/.test(c));
}

export function formatTableAsMarkdown(headers, rows) {
  const cols = Math.max(headers?.length || 0, ...(rows || []).map((r) => r.length));
  if (cols === 0) return "";
  const padRow = (arr) =>
    Array.from({ length: cols }, (_, i) => String(arr?.[i] ?? "").replace(/\|/g, "\\|").trim());
  const h = padRow(
    headers && headers.length ? headers : Array.from({ length: cols }, (_, i) => `Col ${i + 1}`),
  );
  const sep = Array.from({ length: cols }, () => "---");
  const lines = [`| ${h.join(" | ")} |`, `| ${sep.join(" | ")} |`];
  for (const r of rows || []) {
    lines.push(`| ${padRow(r).join(" | ")} |`);
  }
  return lines.join("\n");
}

export function extractInlineSegments(text) {
  const src = String(text || "");
  const segments = [];
  const re = /\$([^$\n]+?)\$|\\\(([\s\S]+?)\\\)/g;
  let last = 0;
  let m;
  while ((m = re.exec(src)) !== null) {
    if (m.index > last) {
      segments.push({ type: "text", value: src.slice(last, m.index) });
    }
    const latex = (m[1] ?? m[2] ?? "").trim();
    if (latex) {
      segments.push({ type: "math", value: latex });
    }
    last = m.index + m[0].length;
  }
  if (last < src.length) {
    segments.push({ type: "text", value: src.slice(last) });
  }
  return segments;
}

export function parseOcrDocument(rawMarkdown) {
  const normalized = String(rawMarkdown || "").replace(/\r\n?/g, "\n").trim();
  if (!normalized) {
    return { blocks: [], equations: [], tables: [], headings: [], raw: "" };
  }

  const blocks = [];
  const lines = normalized.split("\n");
  let idx = 0;
  let blockSeq = 0;

  const pushBlock = (b) => {
    blockSeq += 1;
    blocks.push({ id: `blk-${blockSeq}`, ...b });
  };

  while (idx < lines.length) {
    const line = lines[idx];
    const trimmed = line.trim();
    if (!trimmed) {
      idx += 1;
      continue;
    }

    if (/^<table\b/i.test(trimmed)) {
      const buf = [line];
      idx += 1;
      while (idx < lines.length && !/<\/table>/i.test(buf[buf.length - 1])) {
        buf.push(lines[idx]);
        idx += 1;
      }
      const rawHtml = buf.join("\n");
      const parsed = parseHtmlTableBlock(rawHtml);
      if (parsed) {
        pushBlock({
          kind: "table",
          headers: parsed.headers,
          rows: parsed.rows,
          raw: formatTableAsMarkdown(parsed.headers, parsed.rows),
        });
      } else {
        const plain = stripHtmlTags(rawHtml);
        pushBlock({ kind: "paragraph", raw: plain, segments: extractInlineSegments(plain) });
      }
      continue;
    }

    if (trimmed.startsWith("$$") || trimmed.startsWith("\\[")) {
      const isDollar = trimmed.startsWith("$$");
      const openTok = isDollar ? "$$" : "\\[";
      const closeTok = isDollar ? "$$" : "\\]";
      const afterOpen = trimmed.slice(openTok.length);
      if (afterOpen.includes(closeTok)) {
        const endPos = afterOpen.indexOf(closeTok);
        const latex = afterOpen.slice(0, endPos).trim();
        if (latex) {
          pushBlock({ kind: "equation", latex, raw: `$$${latex}$$`, display: true });
        }
        idx += 1;
        continue;
      }
      const buf = [afterOpen];
      idx += 1;
      while (idx < lines.length) {
        const cur = lines[idx];
        const closePos = cur.indexOf(closeTok);
        if (closePos !== -1) {
          buf.push(cur.slice(0, closePos));
          idx += 1;
          break;
        }
        buf.push(cur);
        idx += 1;
      }
      const latex = buf.join("\n").trim();
      if (latex) {
        pushBlock({ kind: "equation", latex, raw: `$$\n${latex}\n$$`, display: true });
      }
      continue;
    }

    if (trimmed.includes("|") && idx + 1 < lines.length && isPipeSeparator(lines[idx + 1])) {
      const headers = parsePipeRow(trimmed);
      idx += 2;
      const rows = [];
      while (idx < lines.length && lines[idx].trim().includes("|")) {
        rows.push(parsePipeRow(lines[idx]));
        idx += 1;
      }
      pushBlock({
        kind: "table",
        headers,
        rows,
        raw: formatTableAsMarkdown(headers, rows),
      });
      continue;
    }

    const headingMatch = trimmed.match(/^(#{1,4})\s+(.+)$/);
    if (headingMatch) {
      const level = headingMatch[1].length;
      const text = headingMatch[2].trim();
      pushBlock({
        kind: "heading",
        level,
        raw: text,
        segments: extractInlineSegments(text),
      });
      idx += 1;
      continue;
    }

    const paraLines = [trimmed];
    idx += 1;
    while (idx < lines.length) {
      const next = lines[idx].trim();
      if (
        !next ||
        next.startsWith("$$") ||
        next.startsWith("\\[") ||
        /^<table\b/i.test(next) ||
        /^#{1,4}\s+/.test(next) ||
        (next.includes("|") && idx + 1 < lines.length && isPipeSeparator(lines[idx + 1]))
      ) {
        break;
      }
      paraLines.push(next);
      idx += 1;
    }
    const paraText = paraLines.join(" ");
    const segments = extractInlineSegments(paraText);
    const inlineEquations = segments.filter((s) => s.type === "math").map((s) => s.value);
    pushBlock({
      kind: "paragraph",
      raw: paraText,
      segments,
      inlineEquations,
    });
  }

  const equations = [];
  const tables = [];
  const headings = [];
  for (const blk of blocks) {
    if (blk.kind === "equation") equations.push(blk);
    else if (blk.kind === "table") tables.push(blk);
    else if (blk.kind === "heading") headings.push(blk);
    else if (blk.kind === "paragraph" && blk.inlineEquations?.length) {
      for (const latex of blk.inlineEquations) {
        if (latex.length >= 3 && /[=+\-*/^_]/.test(latex)) {
          equations.push({ id: `${blk.id}-inline`, kind: "inline-equation", latex, raw: `$${latex}$` });
        }
      }
    }
  }

  return { blocks, equations, tables, headings, raw: normalized };
}

// ── 4. Pure-JS Safe LaTeX-to-Math-AST Parser (Zero CDN KaTeX/MathJax) ────────

const GREEK_AND_SYMBOLS = Object.freeze({
  alpha: "α",
  beta: "β",
  gamma: "γ",
  delta: "δ",
  epsilon: "ε",
  varepsilon: "ε",
  zeta: "ζ",
  eta: "η",
  theta: "θ",
  iota: "ι",
  kappa: "κ",
  lambda: "λ",
  mu: "μ",
  nu: "ν",
  xi: "ξ",
  pi: "π",
  rho: "ρ",
  sigma: "σ",
  tau: "τ",
  upsilon: "υ",
  phi: "φ",
  varphi: "φ",
  chi: "χ",
  psi: "ψ",
  omega: "ω",
  Gamma: "Γ",
  Delta: "Δ",
  Theta: "Θ",
  Lambda: "Λ",
  Xi: "Ξ",
  Pi: "Π",
  Sigma: "Σ",
  Phi: "Φ",
  Psi: "Ψ",
  Omega: "Ω",
  pm: "±",
  mp: "∓",
  times: "×",
  cdot: "·",
  div: "÷",
  neq: "≠",
  ne: "≠",
  leq: "≤",
  le: "≤",
  geq: "≥",
  ge: "≥",
  approx: "≈",
  equiv: "≡",
  infty: "∞",
  partial: "∂",
  nabla: "∇",
  to: "→",
  rightarrow: "→",
  leftarrow: "←",
  Rightarrow: "⇒",
  in: "∈",
  ldots: "…",
  cdots: "⋯",
  top: "ᵀ",
  prime: "′",
  degree: "°",
  ",": "\u2009",
  ";": "\u2005",
  ":": "\u2005",
  "!": "",
  quad: "\u2001",
  qquad: "\u2001\u2001",
  " ": " ",
  "{": "{",
  "}": "}",
  "%": "%",
  "_": "_",
});

const BIG_OPERATORS = Object.freeze({
  int: "∫",
  iint: "∬",
  oint: "∮",
  sum: "∑",
  prod: "∏",
  lim: "lim",
});

const NAMED_FUNCTIONS = new Set([
  "sin",
  "cos",
  "tan",
  "exp",
  "log",
  "ln",
  "det",
  "softmax",
  "sigmoid",
]);

function tokenizeLatex(src) {
  const tokens = [];
  const s = String(src || "");
  let i = 0;
  while (i < s.length) {
    const ch = s[i];
    if (/\s/.test(ch)) {
      i += 1;
      continue;
    }
    if (ch === "\\") {
      let j = i + 1;
      if (j < s.length && /[a-zA-Z]/.test(s[j])) {
        while (j < s.length && /[a-zA-Z]/.test(s[j])) j += 1;
        tokens.push({ type: "cmd", value: s.slice(i + 1, j) });
        i = j;
      } else if (j < s.length) {
        tokens.push({ type: "cmd", value: s[j] });
        i = j + 1;
      } else {
        i += 1;
      }
      continue;
    }
    if (ch === "{" || ch === "}" || ch === "[" || ch === "]" || ch === "^" || ch === "_") {
      tokens.push({ type: ch, value: ch });
      i += 1;
      continue;
    }
    if (/[0-9]/.test(ch)) {
      let j = i + 1;
      while (j < s.length && /[0-9.]/.test(s[j])) j += 1;
      tokens.push({ type: "num", value: s.slice(i, j) });
      i = j;
      continue;
    }
    if (/[a-zA-Z]/.test(ch)) {
      tokens.push({ type: "ident", value: ch });
      i += 1;
      continue;
    }
    tokens.push({ type: "sym", value: ch });
    i += 1;
  }
  return tokens;
}

export function parseLatexToAst(latex) {
  const cleaned = String(latex || "")
    .trim()
    .replace(/^\$\$\s*|\s*\$\$$/g, "")
    .replace(/^\$\s*|\s*\$$/g, "")
    .replace(/^\\\[\s*|\s*\\\]$/g, "")
    .trim();
  const tokens = tokenizeLatex(cleaned);
  let pos = 0;

  const peek = () => tokens[pos] || null;
  const next = () => tokens[pos++] || null;

  function parseGroupOrAtom() {
    const t = peek();
    if (!t) return { type: "row", children: [] };
    if (t.type === "{") {
      next();
      const children = [];
      while (peek() && peek().type !== "}") {
        const node = parseExpressionUnit();
        if (node) children.push(node);
      }
      if (peek()?.type === "}") next();
      return children.length === 1 ? children[0] : { type: "row", children };
    }
    return parseAtom();
  }

  function parseOptionalBracketGroup() {
    if (peek()?.type !== "[") return null;
    next();
    const children = [];
    while (peek() && peek().type !== "]") {
      const node = parseExpressionUnit();
      if (node) children.push(node);
    }
    if (peek()?.type === "]") next();
    return children.length === 1 ? children[0] : { type: "row", children };
  }

  function readRawTextArg() {
    if (peek()?.type !== "{") {
      const t = next();
      return t ? t.value : "";
    }
    next();
    let depth = 1;
    const parts = [];
    while (peek() && depth > 0) {
      const t = next();
      if (t.type === "{") depth += 1;
      else if (t.type === "}") {
        depth -= 1;
        if (depth === 0) break;
      } else if (t.type === "cmd") {
        parts.push(GREEK_AND_SYMBOLS[t.value] ?? t.value);
      } else {
        parts.push(t.value);
      }
    }
    return parts.join("");
  }

  function parseAtom() {
    const t = next();
    if (!t) return null;
    if (t.type === "num") return { type: "num", value: t.value };
    if (t.type === "ident") return { type: "ident", value: t.value };
    if (t.type === "sym") {
      if (t.value === "-") return { type: "op", value: "−" };
      if ("=+<>|,".includes(t.value)) return { type: "op", value: t.value };
      if ("()".includes(t.value)) return { type: "delim", value: t.value };
      return { type: "sym", value: t.value };
    }
    if (t.type === "[" || t.type === "]") return { type: "delim", value: t.value };

    if (t.type === "cmd") {
      const cmd = t.value;
      if (cmd === "frac" || cmd === "dfrac" || cmd === "tfrac") {
        return { type: "frac", num: parseGroupOrAtom(), den: parseGroupOrAtom() };
      }
      if (cmd === "sqrt") {
        return { type: "sqrt", index: parseOptionalBracketGroup(), body: parseGroupOrAtom() };
      }
      if (cmd === "left" || cmd === "right" || cmd === "big" || cmd === "Big" || cmd === "bigl" || cmd === "bigr") {
        const d = next();
        if (!d || d.value === ".") return null;
        const val = d.type === "cmd" ? (GREEK_AND_SYMBOLS[d.value] ?? d.value) : d.value;
        return { type: "delim", value: val };
      }
      if (cmd === "text" || cmd === "mathrm" || cmd === "operatorname" || cmd === "mathbf" || cmd === "boldsymbol") {
        const val = readRawTextArg();
        return { type: cmd === "mathbf" || cmd === "boldsymbol" ? "bold" : "text", value: val };
      }
      if (cmd === "hat" || cmd === "bar" || cmd === "vec" || cmd === "tilde" || cmd === "overline") {
        return { type: "accent", accent: cmd, body: parseGroupOrAtom() };
      }
      if (BIG_OPERATORS[cmd]) return { type: "bigop", value: BIG_OPERATORS[cmd], cmd };
      if (NAMED_FUNCTIONS.has(cmd)) return { type: "func", value: cmd };
      if (cmd in GREEK_AND_SYMBOLS) {
        const mapped = GREEK_AND_SYMBOLS[cmd];
        if (!mapped) return null;
        const isGreek = /^[α-ωΑ-Ω]$/.test(mapped);
        return { type: isGreek ? "ident" : "op", value: mapped };
      }
      return { type: "text", value: cmd };
    }

    if (t.type === "{") {
      const children = [];
      while (peek() && peek().type !== "}") {
        const node = parseExpressionUnit();
        if (node) children.push(node);
      }
      if (peek()?.type === "}") next();
      return children.length === 1 ? children[0] : { type: "row", children };
    }
    return null;
  }

  function parseExpressionUnit() {
    const base = parseAtom();
    if (!base) return null;
    let sub = null;
    let sup = null;
    while (peek() && (peek().type === "_" || peek().type === "^")) {
      const op = next().type;
      const arg = parseGroupOrAtom();
      if (op === "_") sub = arg;
      else sup = arg;
    }
    if (sub && sup) return { type: "subsup", base, sub, sup };
    if (sup) return { type: "sup", base, sup };
    if (sub) return { type: "sub", base, sub };
    return base;
  }

  const children = [];
  while (peek()) {
    if (peek().type === "}") {
      next();
      continue;
    }
    const unit = parseExpressionUnit();
    if (unit) children.push(unit);
  }
  return { type: "row", children };
}

export function formatMathPlainText(node) {
  if (!node) return "";
  switch (node.type) {
    case "row":
      return node.children.map(formatMathPlainText).join(" ").replace(/\s+/g, " ").trim();
    case "frac":
      return `(${formatMathPlainText(node.num)}) / (${formatMathPlainText(node.den)})`;
    case "sqrt":
      return node.index
        ? `${formatMathPlainText(node.index)}-root(${formatMathPlainText(node.body)})`
        : `√(${formatMathPlainText(node.body)})`;
    case "sup":
      return `${formatMathPlainText(node.base)}^(${formatMathPlainText(node.sup)})`;
    case "sub":
      return `${formatMathPlainText(node.base)}_${formatMathPlainText(node.sub)}`;
    case "subsup":
      return `${formatMathPlainText(node.base)}_${formatMathPlainText(node.sub)}^(${formatMathPlainText(node.sup)})`;
    case "accent":
      return `${node.accent}(${formatMathPlainText(node.body)})`;
    default:
      return String(node.value || "");
  }
}

// ── 5. Perturbation & Prompt-Ablation Legibility Metrics ─────────────────────

export function normalizeComparableText(text) {
  return String(text || "")
    .replace(/\r\n?/g, "\n")
    .replace(/\s+/g, " ")
    .trim();
}

export function computeCharacterErrorRate(referenceText, hypothesisText) {
  const ref = normalizeComparableText(referenceText);
  const hyp = normalizeComparableText(hypothesisText);
  if (!ref && !hyp) return { cer: 0, stability: 1, editDistance: 0, refChars: 0, hypChars: 0 };
  if (!ref) return { cer: 1, stability: 0, editDistance: hyp.length, refChars: 0, hypChars: hyp.length };

  // Cap edit-distance matrix length so pathological outputs never stall the main thread.
  const a = ref.slice(0, 1400);
  const b = hyp.slice(0, 1400);
  const m = a.length;
  const n = b.length;
  let prev = new Uint32Array(n + 1);
  let curr = new Uint32Array(n + 1);
  for (let j = 0; j <= n; j++) prev[j] = j;

  for (let i = 1; i <= m; i++) {
    curr[0] = i;
    const chA = a.charCodeAt(i - 1);
    for (let j = 1; j <= n; j++) {
      const cost = chA === b.charCodeAt(j - 1) ? 0 : 1;
      const del = prev[j] + 1;
      const ins = curr[j - 1] + 1;
      const sub = prev[j - 1] + cost;
      curr[j] = del < ins ? (del < sub ? del : sub) : (ins < sub ? ins : sub);
    }
    const tmp = prev;
    prev = curr;
    curr = tmp;
  }

  const dist = prev[n];
  const cer = Number((dist / Math.max(1, m)).toFixed(4));
  const stability = Number(clamp(1 - dist / Math.max(m, n, 1), 0, 1).toFixed(4));
  return {
    cer,
    stability,
    editDistance: dist,
    refChars: ref.length,
    hypChars: hyp.length,
  };
}

export function computeTokenJaccard(referenceText, hypothesisText) {
  const tokenize = (s) =>
    normalizeComparableText(s)
      .toLowerCase()
      .split(/[^a-z0-9α-ωπσμδΔ√=+\-*/^.$%]+/i)
      .filter((tok) => tok.length >= 1);
  const setA = new Set(tokenize(referenceText));
  const setB = new Set(tokenize(hypothesisText));
  if (setA.size === 0 && setB.size === 0) return 1;
  if (setA.size === 0 || setB.size === 0) return 0;
  let inter = 0;
  for (const tok of setA) {
    if (setB.has(tok)) inter += 1;
  }
  const union = setA.size + setB.size - inter;
  return Number((inter / Math.max(1, union)).toFixed(4));
}

export function evaluateLegibilityAuditRow(baselineText, candidate) {
  const cerStats = computeCharacterErrorRate(baselineText, candidate.text || "");
  const jaccard = computeTokenJaccard(baselineText, candidate.text || "");
  const parsed = parseOcrDocument(candidate.text || "");
  return {
    id: candidate.id,
    label: candidate.label,
    taskMode: candidate.taskMode || "text",
    ms: Number(candidate.ms) || 0,
    tokPerSec: Number(candidate.tokPerSec) || 0,
    generatedTokens: Number(candidate.generatedTokens) || 0,
    nanCount: Number(candidate.nanCount) || 0,
    cer: cerStats.cer,
    stability: cerStats.stability,
    tokenJaccard: jaccard,
    charCount: cerStats.hypChars,
    blockCount: parsed.blocks.length,
    equationCount: parsed.equations.length,
    tableCount: parsed.tables.length,
    text: candidate.text || "",
  };
}

// ── 6. Semantic Chunking & BGE-Small-en-v1.5 Cosine Search Ranker ────────────

export function chunkOcrDocumentForSearch(rawMarkdown, { docLabel = "Extracted Document" } = {}) {
  const parsed = parseOcrDocument(rawMarkdown);
  const chunks = [];
  let activeHeading = docLabel;
  let seq = 0;

  for (const blk of parsed.blocks) {
    if (blk.kind === "heading") {
      activeHeading = blk.raw;
      continue;
    }
    seq += 1;
    if (blk.kind === "table") {
      const headerSummary = blk.headers.length ? blk.headers.join(" | ") : "Table";
      const rowLines = blk.rows.map((r) => r.join(" · "));
      const text = `${activeHeading}: ${headerSummary} — ${rowLines.join("; ")}`;
      chunks.push({
        id: `chunk-${seq}`,
        kind: "table",
        heading: activeHeading,
        text: text.trim(),
        markdown: blk.raw,
        wordCount: text.trim().split(/\s+/).filter(Boolean).length,
      });
    } else if (blk.kind === "equation") {
      const plain = formatMathPlainText(parseLatexToAst(blk.latex));
      const text = `${activeHeading} equation: ${plain || blk.latex} (${blk.latex})`;
      chunks.push({
        id: `chunk-${seq}`,
        kind: "equation",
        heading: activeHeading,
        text: text.trim(),
        markdown: blk.raw,
        wordCount: text.trim().split(/\s+/).filter(Boolean).length,
      });
    } else {
      const secMatch = blk.raw.match(/^(?:\*\*)?(\d+\.\s+[A-Z][^\n.:]{2,54})(?:\*\*)?\s+(.+)$/);
      const chunkHeading = secMatch ? secMatch[1].trim() : activeHeading;
      const bodyRaw = secMatch ? secMatch[2].trim() : blk.raw;
      const text = chunkHeading && chunkHeading !== docLabel
        ? `${chunkHeading}: ${bodyRaw}`
        : bodyRaw;
      chunks.push({
        id: `chunk-${seq}`,
        kind: "paragraph",
        heading: chunkHeading,
        text: text.trim(),
        markdown: blk.raw,
        wordCount: text.trim().split(/\s+/).filter(Boolean).length,
      });
    }
  }

  // Fallback when OCR emitted only headings or a single unsegmented line
  if (chunks.length === 0 && parsed.raw) {
    chunks.push({
      id: "chunk-1",
      kind: "paragraph",
      heading: docLabel,
      text: parsed.raw,
      markdown: parsed.raw,
      wordCount: parsed.raw.split(/\s+/).filter(Boolean).length,
    });
  }
  return chunks;
}

export function l2Norm(vec) {
  let sum = 0;
  for (let i = 0; i < vec.length; i++) {
    const v = Number(vec[i]) || 0;
    sum += v * v;
  }
  return Math.sqrt(sum);
}

export function dotCosine(a, b) {
  const len = Math.min(a?.length || 0, b?.length || 0);
  if (len === 0) return 0;
  let dot = 0;
  for (let i = 0; i < len; i++) {
    dot += (Number(a[i]) || 0) * (Number(b[i]) || 0);
  }
  return clamp(dot, -1, 1);
}

export function rankSemanticChunks(queryUnitVec, indexedChunks) {
  const ranked = (indexedChunks || []).map((chunk) => {
    const score = dotCosine(queryUnitVec, chunk.embedding);
    return {
      ...chunk,
      score: Number(score.toFixed(4)),
    };
  });
  ranked.sort((a, b) => b.score - a.score);
  return ranked.map((item, idx) => ({ ...item, rank: idx + 1 }));
}

// ── 7. OWASP Formula-Safe RFC 4180 CSV, Markdown, and JSON Exporters ─────────

export function escapeCsvCell(value) {
  let str = String(value ?? "");
  if (/^[\s\t\r\n]*[=+\-@]/.test(str)) {
    str = `'${str}`;
  }
  if (/[",\r\n]/.test(str)) {
    return `"${str.replace(/"/g, '""')}"`;
  }
  return str;
}

export function formatExportCsv(rows, columns) {
  const cols = Array.isArray(columns) ? columns : [];
  const headerLine = cols.map(escapeCsvCell).join(",");
  const lines = [headerLine];
  for (const row of rows || []) {
    lines.push(cols.map((c) => escapeCsvCell(row?.[c] ?? "")).join(","));
  }
  return `${lines.join("\r\n")}\r\n`;
}

export function formatTableAsCsv(headers, rows) {
  const cols = Math.max(headers?.length || 0, ...(rows || []).map((r) => r.length));
  if (cols === 0) return "";
  const hdr = headers && headers.length
    ? headers
    : Array.from({ length: cols }, (_, i) => `Column ${i + 1}`);
  const lines = [hdr.map(escapeCsvCell).join(",")];
  for (const r of rows || []) {
    const cells = Array.from({ length: cols }, (_, i) => escapeCsvCell(r?.[i] ?? ""));
    lines.push(cells.join(","));
  }
  return `${lines.join("\r\n")}\r\n`;
}

export function formatExportMarkdown({ title, pages = [] }) {
  const out = [
    `# ${String(title || "GLM-OCR Export")}`,
    "",
    `> Extracted locally in-browser with ${ONNX_REPO} (${LICENSE_NAME}, zero server egress).`,
    "",
  ];
  for (const p of pages) {
    out.push(`## ${p.label || "Page"} (${p.promptText || "Text Recognition:"})`);
    out.push("");
    out.push(String(p.text || "").trim() || "_No text extracted._");
    out.push("");
  }
  return out.join("\n");
}

export function formatExportJson(payload) {
  return `${JSON.stringify(
    {
      exportedAt: new Date().toISOString(),
      upstreamModel: UPSTREAM_MODEL,
      onnxRepo: ONNX_REPO,
      license: LICENSE_NAME,
      architecture: ARCHITECTURE,
      ...payload,
    },
    null,
    2,
  )}\n`;
}
