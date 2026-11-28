#!/usr/bin/env node
// Generate workflows/workflows.json by scanning every built models/<slug>/multi-model/index.html
// paired with its catalogue record in models.json.
//
// Usage: node scripts/generate-workflows-index.mjs

import { existsSync, mkdirSync, readdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const DEFAULT_ROOT = resolve(dirname(fileURLToPath(import.meta.url)), "..");

export const WORKFLOW_CATEGORIES = [
  "Voice & Audio Pipelines",
  "Vision & Camera Intelligence",
  "Document & OCR Workflows",
  "Search & Retrieval / RAG",
  "Text & Safety / Moderation",
  "Creative & Code",
];

export const FEATURED_WORKFLOW_SLUGS = [
  "ast-audio-classification",
  "detr-object-detection",
  "craft-text-detection",
  "arctic-embed",
  "ai-text-detection",
  "animegan-cartoonization",
];

const NAMED_ENTITIES = {
  amp: "&",
  lt: "<",
  gt: ">",
  quot: '"',
  apos: "'",
  nbsp: " ",
  mdash: "—",
  ndash: "–",
  rarr: "→",
  larr: "←",
  times: "×",
  middot: "·",
  hellip: "…",
  rsquo: "’",
  lsquo: "‘",
  rdquo: "”",
  ldquo: "“",
};

export function decodeHtmlEntities(str = "") {
  return String(str).replace(/&(#x[0-9a-f]+|#\d+|[a-z]+);/gi, (match, ent) => {
    if (ent.startsWith("#x") || ent.startsWith("#X")) {
      const code = Number.parseInt(ent.slice(2), 16);
      return Number.isFinite(code) ? String.fromCodePoint(code) : match;
    }
    if (ent.startsWith("#")) {
      const code = Number.parseInt(ent.slice(1), 10);
      return Number.isFinite(code) ? String.fromCodePoint(code) : match;
    }
    const named = NAMED_ENTITIES[ent.toLowerCase()];
    return named !== undefined ? named : match;
  });
}

function stripTags(html = "") {
  return decodeHtmlEntities(String(html).replace(/<[^>]+>/g, " "))
    .replace(/\s+/g, " ")
    .trim();
}

export function cleanWorkflowTitle(rawTitle = "", fallbackName = "") {
  const cleaned = String(rawTitle)
    .replace(/\s*[·|]\s*Web AI Showcase\s*$/i, "")
    .replace(/^Multi-model\s*[:—–-]\s*/i, "")
    .replace(/\s+/g, " ")
    .trim();
  if (!cleaned) return fallbackName;
  return cleaned.charAt(0).toUpperCase() + cleaned.slice(1);
}

export function extractWorkflowMeta(html, fallbackName = "") {
  const h1Raw = html.match(/<h1[^>]*>([\s\S]*?)<\/h1>/i)?.[1] || "";
  const titleTagRaw = html.match(/<title[^>]*>([\s\S]*?)<\/title>/i)?.[1] || "";
  const metaDescRaw =
    html.match(/<meta[^>]*name=["']description["'][^>]*content=["']([^"']+)["']/i)?.[1] ||
    html.match(/<meta[^>]*content=["']([^"']+)["'][^>]*name=["']description["']/i)?.[1] ||
    "";
  const ledeRaw = html.match(/<p[^>]*class=["'][^"']*\blede\b[^"']*["'][^>]*>([\s\S]*?)<\/p>/i)?.[1] || "";

  const h1 = stripTags(h1Raw);
  const titleTag = stripTags(titleTagRaw);
  const metaDesc = decodeHtmlEntities(metaDescRaw).replace(/\s+/g, " ").trim();
  const lede = stripTags(ledeRaw);

  const title = cleanWorkflowTitle(h1 || titleTag, fallbackName);
  const description = metaDesc || lede || "";
  return { title, description };
}

export function classifyWorkflowCategory({ slug = "", modelName = "", task = "", modality = "", title = "", description = "" }) {
  const slugLower = String(slug).toLowerCase();
  const mod = String(modality).toLowerCase();
  const taskLower = String(task).toLowerCase();
  const text = `${slugLower} ${modelName} ${taskLower} ${title} ${description}`.toLowerCase();

  // 1. Document & OCR Workflows (explicit OCR, document parsing, DocVQA, text detection)
  if (
    taskLower === "document-question-answering" ||
    /\b(ocr|trocr|nougat|donut|docvqa|docling|smoldocling|dewarp|invoice|receipt|handwrit|scene-text|craft-text|nuextract|read the page|read then reason|read then summarise|hidden text)\b/.test(
      text,
    )
  ) {
    return "Document & OCR Workflows";
  }

  // 2. Voice & Audio Pipelines
  if (
    mod === "audio" ||
    mod === "audio-language" ||
    [
      "automatic-speech-recognition",
      "text-to-speech",
      "text-to-audio",
      "audio-classification",
      "zero-shot-audio-classification",
      "audio-to-audio",
      "audio-feature-extraction",
      "pitch-estimation",
      "voice-activity-detection",
      "audio-frame-classification",
    ].includes(taskLower)
  ) {
    return "Voice & Audio Pipelines";
  }

  // 3. Explicit Code & Creative visual/generation workflows
  if (
    mod === "code" ||
    /^(code|sql|deepseek-r1|qwen2\.?5?-?coder)/.test(slugLower) ||
    /\b(codebert|codeberta|animegan|cartoon|stylize|style-transfer|coloriz|super-resolution|esrgan|swin2sr|recolor|sticker|deblur|dehaze|denoise|inpaint|upscal|face-restoration|musicgen)\b/.test(
      `${slugLower} ${title.toLowerCase()}`,
    )
  ) {
    return "Creative & Code";
  }

  // 4. Search & Retrieval / RAG
  if (
    ["feature-extraction", "sentence-similarity", "image-feature-extraction", "question-answering"].includes(
      taskLower,
    ) ||
    /\b(rag|retrieval|retrieve|rerank|reranker|cross-encoder|colbert|semantic search|shortlist|embedding)\b/.test(
      text,
    )
  ) {
    return "Search & Retrieval / RAG";
  }

  // 5. Vision & Camera Intelligence
  if (
    mod === "vision" ||
    mod === "vision-language" ||
    [
      "image-segmentation",
      "image-to-image",
      "image-to-text",
      "image-text-to-text",
      "object-detection",
      "zero-shot-object-detection",
      "zero-shot-image-classification",
      "depth-estimation",
      "face-detection",
      "face-landmark-detection",
      "gesture-recognition",
      "hand-landmark-detection",
      "pose-landmark-detection",
      "keypoint-detection",
      "mask-generation",
    ].includes(taskLower)
  ) {
    return "Vision & Camera Intelligence";
  }

  // 6. Text & Safety / Moderation
  return "Text & Safety / Moderation";
}

export function extractScriptBlocks(html = "") {
  const blocks = [];
  for (const m of String(html).matchAll(/<script\b([^>]*)>([\s\S]*?)<\/script>/gi)) {
    const attrs = m[1] || "";
    if (/\bsrc\s*=/i.test(attrs)) continue;
    if (m[2] && m[2].trim()) blocks.push(m[2]);
  }
  return blocks.join("\n;\n");
}

const REGEX_PREV_KEYWORDS = new Set([
  "return",
  "case",
  "in",
  "of",
  "typeof",
  "void",
  "delete",
  "throw",
  "new",
  "else",
  "yield",
  "await",
]);

function canStartRegexLiteral(src, slashIdx) {
  let j = slashIdx - 1;
  while (j >= 0 && /\s/.test(src[j])) j--;
  if (j < 0) return true;
  const prev = src[j];
  if ("([{:;,=!&|?+-*%^~<>".includes(prev)) return true;
  if (/[A-Za-z0-9_$]/.test(prev)) {
    let start = j;
    while (start > 0 && /[A-Za-z0-9_$]/.test(src[start - 1])) start--;
    const word = src.slice(start, j + 1);
    return REGEX_PREV_KEYWORDS.has(word);
  }
  return false;
}

function scanRegexLiteralEnd(src, slashIdx) {
  let i = slashIdx + 1;
  let inClass = false;
  while (i < src.length) {
    const ch = src[i];
    if (ch === "\n" || ch === "\r") return -1;
    if (ch === "\\" && i + 1 < src.length) {
      i += 2;
      continue;
    }
    if (ch === "[") inClass = true;
    else if (ch === "]") inClass = false;
    else if (ch === "/" && !inClass) {
      i++;
      while (i < src.length && /[a-z]/i.test(src[i])) i++;
      return i;
    }
    i++;
  }
  return -1;
}

export function stripJsComments(code = "") {
  const src = String(code);
  let out = "";
  let i = 0;
  let quote = null;
  while (i < src.length) {
    const ch = src[i];
    const next = src[i + 1];
    if (quote) {
      out += ch;
      if (ch === "\\" && i + 1 < src.length) {
        out += next;
        i += 2;
        continue;
      }
      if (ch === quote) quote = null;
      i++;
      continue;
    }
    if (ch === '"' || ch === "'" || ch === "`") {
      quote = ch;
      out += ch;
      i++;
      continue;
    }
    if (ch === "/" && next === "/") {
      while (i < src.length && src[i] !== "\n") i++;
      continue;
    }
    if (ch === "/" && next === "*") {
      i += 2;
      while (i < src.length && !(src[i] === "*" && src[i + 1] === "/")) i++;
      i += 2;
      out += " ";
      continue;
    }
    if (ch === "/" && canStartRegexLiteral(src, i)) {
      const end = scanRegexLiteralEnd(src, i);
      if (end > i) {
        out += src.slice(i, end);
        i = end;
        continue;
      }
    }
    out += ch;
    i++;
  }
  return out;
}

function extractBalanced(src, openIdx, openCh = "{", closeCh = "}") {
  let depth = 0;
  let quote = null;
  for (let i = openIdx; i < src.length; i++) {
    const ch = src[i];
    if (quote) {
      if (ch === "\\" && i + 1 < src.length) {
        i++;
        continue;
      }
      if (ch === quote) quote = null;
      continue;
    }
    if (ch === '"' || ch === "'" || ch === "`") {
      quote = ch;
      continue;
    }
    if (ch === "/" && canStartRegexLiteral(src, i)) {
      const end = scanRegexLiteralEnd(src, i);
      if (end > i) {
        i = end - 1;
        continue;
      }
    }
    if (ch === openCh) depth++;
    else if (ch === closeCh) {
      depth--;
      if (depth === 0) return { text: src.slice(openIdx, i + 1), end: i + 1 };
    }
  }
  return null;
}

function parseSimpleConsts(code) {
  const map = new Map();
  // Primitive constants: export const FOO = "str" | 44.3 | true | false
  for (const m of code.matchAll(
    /(?:export\s+)?(?:const|let|var)\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*=\s*(?:"([^"\n]+)"|'([^'\n]+)'|`([^`\n$]+)`|(-?\d+(?:\.\d+)?)|(\btrue\b|\bfalse\b))/g,
  )) {
    const name = m[1];
    if (m[2] !== undefined) map.set(name, m[2]);
    else if (m[3] !== undefined) map.set(name, m[3]);
    else if (m[4] !== undefined) map.set(name, m[4]);
    else if (m[5] !== undefined) map.set(name, Number(m[5]));
    else if (m[6] !== undefined) map.set(name, m[6] === "true");
  }
  // Object constants carrying modelId (e.g. export const MODEL_INFO = { modelId: "...", sizeMB: 21.5 })
  for (const m of code.matchAll(/(?:export\s+)?(?:const|let|var)\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*=\s*\{/g)) {
    const braceIdx = m.index + m[0].length - 1;
    const bal = extractBalanced(code, braceIdx, "{", "}");
    if (bal && /\bmodelId\s*:/.test(bal.text)) {
      map.set(m[1], { __objText: bal.text });
    }
  }
  return map;
}

function resolveLocalModule(specifier, fromFile, rootDir) {
  if (!specifier || !rootDir) return null;
  let target = null;
  if (specifier.startsWith("/web-ai-showcase/")) {
    target = join(rootDir, specifier.slice("/web-ai-showcase/".length));
  } else if (specifier.startsWith("./") || specifier.startsWith("../")) {
    if (!fromFile) return null;
    target = resolve(dirname(fromFile), specifier);
  }
  const resolvedRoot = resolve(rootDir);
  if (!target) return null;
  const resolvedTarget = resolve(target);
  if (!resolvedTarget.startsWith(resolvedRoot + "/") && resolvedTarget !== resolvedRoot) return null;
  if (existsSync(resolvedTarget) && statSync(resolvedTarget).isFile()) return resolvedTarget;
  return null;
}

function resolveSymbolTable(code, filePath, rootDir) {
  const table = parseSimpleConsts(code);
  if (!rootDir) return table;
  for (const m of code.matchAll(/import\s*\{([^}]+)\}\s*from\s*["']([^"']+)["']/g)) {
    const modPath = resolveLocalModule(m[2], filePath, rootDir);
    if (!modPath) continue;
    const modCode = stripJsComments(readFileSync(modPath, "utf8"));
    const modTable = parseSimpleConsts(modCode);
    for (const part of m[1].split(",")) {
      const p = part.trim();
      if (!p) continue;
      const asMatch = p.match(/^([A-Za-z_$][\w$]*)\s+as\s+([A-Za-z_$][\w$]*)$/);
      const orig = asMatch ? asMatch[1] : p;
      const local = asMatch ? asMatch[2] : p;
      if (modTable.has(orig) && !table.has(local)) {
        table.set(local, modTable.get(orig));
      }
    }
  }
  return table;
}

function parseFieldValue(raw, symTable) {
  if (raw == null) return undefined;
  const s = raw.trim();
  const strM = s.match(/^(?:"([^"]+)"|'([^']+)'|`([^`$]+)`)$/);
  if (strM) return strM[1] ?? strM[2] ?? strM[3];
  if (/^-?\d+(?:\.\d+)?$/.test(s)) return Number(s);
  if (s === "true") return true;
  if (s === "false") return false;
  if (/^[A-Za-z_$][\w$]*$/.test(s) && symTable.has(s)) {
    const v = symTable.get(s);
    if (v && typeof v === "object" && "__objText" in v) return undefined;
    return v;
  }
  const propM = s.match(/^([A-Za-z_$][\w$]*)\.([A-Za-z_$][\w$]*)$/);
  if (propM && symTable.has(propM[1])) {
    const obj = symTable.get(propM[1]);
    if (obj && typeof obj === "object" && obj.__objText) {
      return extractFieldFromObject(obj.__objText, propM[2], symTable);
    }
  }
  return undefined;
}

function extractFieldFromObject(objText, fieldName, symTable) {
  const re = new RegExp(`(?:^|[,{\\s])${fieldName}\\s*:\\s*([^,}\\n]+)`);
  const m = objText.match(re);
  if (!m) return undefined;
  return parseFieldValue(m[1], symTable);
}

function roundMB(val) {
  const n = Number(val);
  if (!Number.isFinite(n) || n <= 0) return null;
  return Math.round(n * 10) / 10;
}

/**
 * Statically parse every `createModelLoader({ ... })` config in JS or HTML source,
 * resolving string/number/boolean literals as well as local/imported constant bindings.
 */
export function extractCreateModelLoaders(source = "", { filePath = null, rootDir = null, isHtml = false } = {}) {
  const rawJs = isHtml ? extractScriptBlocks(source) : String(source);
  if (!rawJs.trim()) return [];
  const code = stripJsComments(rawJs);
  const symTable = resolveSymbolTable(code, filePath, rootDir);
  const found = [];

  for (const m of code.matchAll(/\bcreateModelLoader\s*\(/g)) {
    const callStart = m.index + m[0].length - 1;
    const callBal = extractBalanced(code, callStart, "(", ")");
    if (!callBal) continue;
    const body = callBal.text;

    let objText = null;
    const modelObjMatch = body.match(/\bmodel\s*:\s*\{/);
    if (modelObjMatch) {
      const bal = extractBalanced(body, modelObjMatch.index + modelObjMatch[0].length - 1, "{", "}");
      if (bal) objText = bal.text;
    } else {
      const modelIdentMatch = body.match(/\bmodel\s*:\s*([A-Za-z_$][\w$]*)/);
      if (modelIdentMatch) {
        const ref = symTable.get(modelIdentMatch[1]);
        if (ref && typeof ref === "object" && ref.__objText) objText = ref.__objText;
      }
    }
    if (!objText) continue;

    const modelId = extractFieldFromObject(objText, "modelId", symTable);
    const sizeMB = extractFieldFromObject(objText, "sizeMB", symTable);
    const dtype = extractFieldFromObject(objText, "dtype", symTable);
    const requiresWebGPU = extractFieldFromObject(objText, "requiresWebGPU", symTable);

    if (typeof modelId === "string" && modelId.trim()) {
      found.push({
        modelId: modelId.trim(),
        sizeMB: roundMB(sizeMB),
        dtype: typeof dtype === "string" ? dtype.trim() : null,
        requiresWebGPU: typeof requiresWebGPU === "boolean" ? requiresWebGPU : null,
      });
    }
  }
  return found;
}

const KNOWN_STAGE_LABELS = new Map([
  ["onnx-community/ormbg-onnx", "ORMBG"],
  ["xenova/modnet", "MODNet"],
  ["paddlepaddle/pp-ocrv5_mobile_det_onnx", "PP-OCRv5"],
  ["paddlepaddle/pp-ocrv5_mobile_rec_onnx", "PP-OCRv5 Rec"],
  ["phatvo/deberta_finetuned_pii-onnx", "DeBERTa-v3 PII"],
  ["xenova/all-minilm-l6-v2", "MiniLM-L6"],
  ["xenova/ms-marco-minilm-l-6-v2", "MS MARCO MiniLM"],
  ["onnx-community/depth-anything-v2-small", "Depth Anything v2"],
  ["onnx-community/silero-vad", "Silero VAD"],
  ["onnx-community/moonshine-base-onnx", "Moonshine Base"],
  ["onnx-community/kokoro-82m-v1.0-onnx", "Kokoro-82M"],
  ["xenova/yolos-tiny", "YOLOS-Tiny"],
  ["xenova/table-transformer-structure-recognition-v1.1-all", "Table Transformer"],
  ["xenova/table-transformer-detection", "Table Detector"],
  ["xenova/slimsam-77-uniform", "SlimSAM"],
  ["xenova/detr-resnet-50", "DETR ResNet-50"],
  ["xenova/distilbart-cnn-6-6", "DistilBART CNN"],
  ["xenova/distilbert-base-uncased-finetuned-sst-2-english", "DistilBERT SST-2"],
  ["xenova/clip-vit-base-patch16", "CLIP ViT-B/16"],
  ["xenova/vit-base-patch16-224", "ViT-Base"],
  ["xenova/trocr-small-printed", "TrOCR Printed"],
  ["xenova/trocr-small-handwritten", "TrOCR Handwritten"],
  ["xenova/ast-finetuned-audioset-10-10-0.4593", "AST Audio"],
  ["onnx-community/whisper-base_timestamped", "Whisper Base"],
  ["breezedeus/cnstd-ppocr-en_pp-ocrv3_det", "DBNet OCR"],
  ["inference4j/craft-mlt-25k", "CRAFT Text"],
  ["briaai/rmbg-1.4", "RMBG-1.4"],
  ["kittenml/kitten-tts-nano-0.8-int8", "Kitten TTS"],
  ["interactive_segmenter/magic_touch/float32/1", "MagicTouch"],
  ["xenova/mobilevit-small", "MobileViT"],
]);

/** Derive a concise, clean human-readable stage label from a literal modelId + catalogue index. */
export function formatStageLabel(modelId = "", byHfId = null) {
  const raw = String(modelId || "").trim();
  if (!raw) return "Model";
  const lower = raw.toLowerCase();

  if (KNOWN_STAGE_LABELS.has(lower)) return KNOWN_STAGE_LABELS.get(lower);

  // MediaPipe GCS task URLs
  if (lower.includes("mediapipe-models/") || lower.endsWith(".tflite") || lower.endsWith(".task")) {
    if (lower.includes("blaze_face")) return "BlazeFace";
    if (lower.includes("face_landmarker")) return "Face Landmarker";
    if (lower.includes("hand_landmarker")) return "Hand Landmarker";
    if (lower.includes("pose_landmarker")) return "Pose Landmarker";
    if (lower.includes("gesture_recognizer")) return "Gesture Recognizer";
    if (lower.includes("magic_touch")) return "MagicTouch";
    const file = raw.split("/").pop()?.replace(/\.(tflite|task)$/i, "") || raw;
    return file.replace(/[_-]+/g, " ").replace(/\b\w/g, (c) => c.toUpperCase()).slice(0, 28);
  }

  // Catalogue match
  const cat = byHfId?.get?.(lower);
  if (cat?.name) {
    let name = String(cat.name)
      .replace(/\s*\([^)]*\)\s*$/g, "")
      .replace(/\s+on the CPU$/i, "")
      .replace(/\s+Background Removal$/i, "")
      .replace(/\s+language identification$/i, " Lang-ID")
      .trim();
    if (name.toLowerCase() === "modnet") return "MODNet";
    if (name.length > 28) {
      const shortened = name.split(/\s+[—–-]\s+/)[0].trim();
      name = shortened.length >= 4 ? shortened : name;
    }
    if (name.length > 30) name = `${name.slice(0, 27).trimEnd()}…`;
    if (name) return name;
  }

  // Fallback: clean repo basename
  const repo = raw.includes("/") ? raw.split("/").slice(1).join("/") : raw;
  const opus = repo.match(/^opus-mt-([a-z0-9]+)-([a-z0-9]+)$/i);
  if (opus) return `OPUS-MT ${opus[1]}→${opus[2]}`;

  let clean = repo
    .replace(/[-_](?:onnx|web|int8|fp16|fp32|q4|q8|quantized)+$/gi, "")
    .replace(/[-_](?:onnx|web)$/gi, "")
    .replace(/_/g, " ")
    .trim();
  if (clean.length > 30) clean = `${clean.slice(0, 27).trimEnd()}…`;
  return clean || raw;
}

function hasMultiStageHint(title = "", description = "") {
  const text = `${title} ${description}`.toLowerCase();
  return (
    /[→×+]/.test(text) ||
    /\b(then|chain|chains|chaining|two-stage|two models|three models|multi-model|stage 2|pipeline|retrieve.*rerank|detect.*read|transcribe.*summari|caption.*translat|denoise.*transcribe|pose.*clip|vad.*embed)\b/.test(
      text,
    )
  );
}

function lookupMediaPipeSizeMB(url, bySlug) {
  const low = String(url || "").toLowerCase();
  if (low.includes("blaze_face")) return roundMB(bySlug.get("face-detector")?.sizeMB);
  if (low.includes("face_landmarker")) return roundMB(bySlug.get("face-landmarker")?.sizeMB);
  if (low.includes("hand_landmarker")) return roundMB(bySlug.get("hand-landmarker")?.sizeMB);
  if (low.includes("pose_landmarker")) return roundMB(bySlug.get("pose-landmarker")?.sizeMB);
  if (low.includes("gesture_recognizer")) return roundMB(bySlug.get("gesture-recognizer")?.sizeMB);
  if (low.includes("magic_touch")) return roundMB(bySlug.get("interactive-segmenter")?.sizeMB);
  return null;
}

/**
 * Scan secondary model references for single-loader workflows (e.g. pipeline-worker.js,
 * imported /models/<other-slug>/ modules, new Worker(...) targets, sibling workers,
 * MediaPipe GCS task URLs, or inline secondary pipeline calls).
 */
function findSecondaryStageCandidates({ rootDir, slug, mmDir, htmlPath, html, primaryIds, bySlug, byHfId }) {
  const candidates = [];
  const seen = new Set(primaryIds.map((id) => id.toLowerCase()));
  let sawOpus = false;

  const pushCandidate = (modelId, explicitSize = null) => {
    if (!modelId || typeof modelId !== "string") return;
    const trimmed = modelId.trim();
    const low = trimmed.toLowerCase();
    if (!trimmed || seen.has(low)) return;
    if (/\/opus-mt-/i.test(trimmed)) {
      if (sawOpus) return; // Avoid counting 3-7 optional language-dropdown models simultaneously
      sawOpus = true;
    }
    seen.add(low);
    const cat = byHfId.get(low);
    candidates.push({
      modelId: trimmed,
      sizeMB: roundMB(explicitSize ?? cat?.sizeMB),
    });
  };

  // 1. Check sibling JS/MJS files inside multi-model/ (e.g., pipeline-worker.js)
  const mmFiles = readdirSync(mmDir)
    .filter((f) => /\.(?:m?js)$/.test(f))
    .sort((a, b) => a.localeCompare(b));
  const sourcesToScan = [extractScriptBlocks(html)];
  for (const f of mmFiles) {
    sourcesToScan.push(readFileSync(join(mmDir, f), "utf8"));
  }

  // 2. Check imported /models/<other-slug>/ modules, ../mm.js, and new Worker(...) targets
  const scriptCode = stripJsComments(sourcesToScan[0]);
  const scannedWorkerPaths = new Set();

  const inspectLocalModulePath = (spec) => {
    if (!spec) return;
    const otherMatch =
      spec.match(/\/models\/([a-z0-9._-]+)\//i) || spec.match(/^\.\.\/\.\.\/([a-z0-9._-]+)\//i);
    if (otherMatch && otherMatch[1] !== slug) {
      const otherEntry = bySlug.get(otherMatch[1]);
      if (otherEntry && (otherEntry.loadedId || otherEntry.hfId)) {
        pushCandidate(otherEntry.loadedId || otherEntry.hfId, otherEntry.sizeMB);
      }
      return;
    }
    // Same-model worker or ../mm.js -> ../mm-worker.js
    const resolvedPath = /^\.\.\/mm\.m?js$/i.test(spec)
      ? resolve(dirname(htmlPath), "../mm-worker.js")
      : resolveLocalModule(spec, htmlPath, rootDir);
    if (
      resolvedPath &&
      !scannedWorkerPaths.has(resolvedPath) &&
      existsSync(resolvedPath) &&
      /worker\.m?js$/i.test(resolvedPath)
    ) {
      scannedWorkerPaths.add(resolvedPath);
      sourcesToScan.push(readFileSync(resolvedPath, "utf8"));
    }
  };

  for (const m of scriptCode.matchAll(/from\s*["']([^"']+)["']/g)) {
    inspectLocalModulePath(m[1]);
  }
  for (const m of scriptCode.matchAll(/new\s+Worker\s*\(\s*["']([^"']+)["']/g)) {
    inspectLocalModulePath(m[1]);
  }

  // 3. Scan literal known HF modelIds and MediaPipe GCS URLs referenced across scripts & workers
  const KNOWN_ORG_RE =
    /["']((?:Xenova|onnx-community|HuggingFaceTB|HuggingFaceM4|Snowflake|BAAI|Alibaba-NLP|jinaai|Mozilla|microsoft|google|facebook|openai|distil-whisper|PaddlePaddle|phatvo|mixedbread-ai|intfloat|sentence-transformers|ProtectAI|MoritzLaurer|ProsusAI|SamLowe|cardiffnlp|dslim|bhadresh-savani|s-nlp|KoalaAI|tomaarsen|TaylorAI|Supabase|nomic-ai|WhereIsAI|llava-hf|vikhyatk|stepfun-ai|Qdrant|inference4j|bukuroo|astaileyyoung|Deepchecks|bitsydarel|thomas-sounack|naklitechie|qualcomm|webml-community|cross-encoder|briaai|vumichien|breezedeus|madhurjindal|patrickjohncyh|Santyyy|KittenML|Workmind|Felladrin)\/[A-Za-z0-9_.-]+)["']/g;
  const MEDIAPIPE_URL_RE =
    /["'](https:\/\/storage\.googleapis\.com\/mediapipe-models\/[^"'\s]+\.(?:tflite|task))["']/gi;
  const ANY_HF_ID_RE = /["']([A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+)["']/g;

  const scanSourceForIds = (rawSrc) => {
    const code = stripJsComments(rawSrc);
    for (const m of code.matchAll(MEDIAPIPE_URL_RE)) {
      pushCandidate(m[1], lookupMediaPipeSizeMB(m[1], bySlug));
    }
    for (const m of code.matchAll(KNOWN_ORG_RE)) {
      pushCandidate(m[1]);
    }
    for (const m of code.matchAll(ANY_HF_ID_RE)) {
      if (byHfId.has(m[1].toLowerCase())) pushCandidate(m[1]);
    }
  };

  for (const rawSrc of sourcesToScan) {
    scanSourceForIds(rawSrc);
  }

  // 4. If still empty, check same-model ../worker.js (e.g. bart-zero-shot contrast mode) and <option value="...">
  if (candidates.length === 0) {
    const parentWorker = resolve(dirname(htmlPath), "../worker.js");
    if (existsSync(parentWorker) && !scannedWorkerPaths.has(parentWorker)) {
      scanSourceForIds(readFileSync(parentWorker, "utf8"));
    }
  }
  if (candidates.length === 0 && typeof html === "string") {
    for (const m of html.matchAll(/<option[^>]*\bvalue=["']([^"']+)["']/gi)) {
      const val = m[1].trim();
      if (byHfId.has(val.toLowerCase()) || /^(?:Xenova|onnx-community)\/[A-Za-z0-9_.-]+$/i.test(val)) {
        pushCandidate(val);
      }
    }
  }

  return candidates;
}

export function extractWorkflowStages(rootDir, slug, entry, { bySlug, byHfId, html, title = "", description = "" }) {
  const mmDir = join(rootDir, "models", slug, "multi-model");
  const htmlPath = join(mmDir, "index.html");
  const files = existsSync(mmDir)
    ? readdirSync(mmDir)
        .filter((f) => /\.(?:html|m?js)$/.test(f))
        .sort((a, b) => (a === "index.html" ? -1 : b === "index.html" ? 1 : a.localeCompare(b)))
    : [];

  let rawLoaders = [];
  let unresolvedDynamicLoaders = 0;
  for (const f of files) {
    const fp = join(mmDir, f);
    const src = f === "index.html" && typeof html === "string" ? html : readFileSync(fp, "utf8");
    const parsed = extractCreateModelLoaders(src, { filePath: fp, rootDir, isHtml: f.endsWith(".html") });
    rawLoaders.push(...parsed);
    const jsOnly = f.endsWith(".html") ? extractScriptBlocks(src) : src;
    const totalCalls = (stripJsComments(jsOnly).match(/\bcreateModelLoader\s*\(/g) || []).length;
    if (totalCalls > parsed.length) unresolvedDynamicLoaders += totalCalls - parsed.length;
  }

  // Delegated multi-model scripts (e.g. ../app.js, ../demo.js -> ../fashion.js)
  if (rawLoaders.length === 0 && typeof html === "string") {
    const scriptSrcRefs = [...html.matchAll(/<script[^>]*\bsrc=["']([^"']+)["']/gi)].map((m) => m[1]);
    const importRefs = [...extractScriptBlocks(html).matchAll(/from\s*["']([^"']+)["']/g)].map((m) => m[1]);
    for (const ref of [...scriptSrcRefs, ...importRefs]) {
      const modPath = resolveLocalModule(ref, htmlPath, rootDir);
      if (!modPath || modPath.includes("/public/") || modPath.includes("/lib/")) continue;
      const modSrc = readFileSync(modPath, "utf8");
      rawLoaders.push(...extractCreateModelLoaders(modSrc, { filePath: modPath, rootDir, isHtml: false }));
      if (rawLoaders.length === 0) {
        for (const im of stripJsComments(modSrc).matchAll(/from\s*["']([^"']+)["']/g)) {
          const deeper = resolveLocalModule(im[1], modPath, rootDir);
          if (!deeper || deeper.includes("/public/") || deeper.includes("/lib/")) continue;
          const deepSrc = readFileSync(deeper, "utf8");
          const deepLoaders = extractCreateModelLoaders(deepSrc, {
            filePath: deeper,
            rootDir,
            isHtml: false,
          });
          if (deepLoaders.length > 0) {
            rawLoaders.push(...deepLoaders);
          } else {
            const sym = parseSimpleConsts(stripJsComments(deepSrc));
            for (const val of sym.values()) {
              if (val && typeof val === "object" && val.__objText) {
                const mid = extractFieldFromObject(val.__objText, "modelId", sym);
                const sz = extractFieldFromObject(val.__objText, "sizeMB", sym);
                if (typeof mid === "string" && mid.trim()) {
                  rawLoaders.push({ modelId: mid.trim(), sizeMB: roundMB(sz), dtype: null, requiresWebGPU: null });
                }
              }
            }
          }
        }
      }
    }
  }

  // Deduplicate loaders by modelId preserving pipeline order
  const dedupLoaders = [];
  const seenIds = new Set();
  for (const l of rawLoaders) {
    const key = l.modelId.toLowerCase();
    if (seenIds.has(key)) continue;
    seenIds.add(key);
    dedupLoaders.push(l);
  }

  const primaryCatSize = roundMB(entry?.sizeMB);
  const primaryCatId = entry?.loadedId || entry?.hfId || slug;
  const primaryCatIdLower = String(primaryCatId).toLowerCase();
  let bundledSingleLoaderBudget = null;

  // Recover the primary workflow model when a dynamic createModelLoader({ model: fnSpec }) could
  // not be resolved statically, or when a single-loader bundled workflow only named its stage-2 id.
  if (dedupLoaders.length === 1 && primaryCatId && !seenIds.has(primaryCatIdLower)) {
    const onlyLoader = dedupLoaders[0];
    const primaryStage = { modelId: primaryCatId, sizeMB: primaryCatSize };
    if (unresolvedDynamicLoaders > 0) {
      dedupLoaders.push(primaryStage);
    } else {
      const onlyCatSize = roundMB(byHfId.get(onlyLoader.modelId.toLowerCase())?.sizeMB);
      if (onlyLoader.sizeMB != null && onlyCatSize != null && onlyLoader.sizeMB > onlyCatSize * 1.15) {
        bundledSingleLoaderBudget = onlyLoader.sizeMB;
        onlyLoader.sizeMB = onlyCatSize;
      }
      dedupLoaders.unshift(primaryStage);
    }
    seenIds.add(primaryCatIdLower);
  }

  // If still exactly 1 loader was extracted, inspect sibling workers / cross-model imports for stage 2
  if (dedupLoaders.length === 1 && existsSync(mmDir)) {
    const onlyLoader = dedupLoaders[0];
    const secondary = findSecondaryStageCandidates({
      rootDir,
      slug,
      mmDir,
      htmlPath,
      html: html || "",
      primaryIds: [onlyLoader.modelId],
      bySlug,
      byHfId,
    });
    if (secondary.length > 0) {
      // Detect whether the single loader's declared sizeMB already represents the combined bundle
      // (e.g. bge-reranker 360 MB vs 270 MB primary; yolov8-pose 350 MB vs 90 MB CLIP).
      const onlyCatSize = roundMB(byHfId.get(onlyLoader.modelId.toLowerCase())?.sizeMB ?? primaryCatSize);
      if (
        onlyLoader.sizeMB != null &&
        onlyCatSize != null &&
        onlyLoader.sizeMB > onlyCatSize * 1.15
      ) {
        bundledSingleLoaderBudget = onlyLoader.sizeMB;
        onlyLoader.sizeMB = onlyCatSize;
      }
      for (const sec of secondary) {
        if (!seenIds.has(sec.modelId.toLowerCase())) {
          seenIds.add(sec.modelId.toLowerCase());
          dedupLoaders.push(sec);
        }
      }
    }
  }

  // Defensive fallback to primary catalogue entry if no loader could be parsed
  if (dedupLoaders.length === 0) {
    dedupLoaders.push({
      modelId: primaryCatId,
      sizeMB: primaryCatSize,
    });
  }

  const stages = dedupLoaders.map((l) => {
    const cat = byHfId.get(l.modelId.toLowerCase());
    const sizeMB =
      l.sizeMB ??
      roundMB(cat?.sizeMB) ??
      (l.modelId.toLowerCase() === String(primaryCatId).toLowerCase() ? primaryCatSize : null);
    return {
      modelId: l.modelId,
      label: formatStageLabel(l.modelId, byHfId),
      sizeMB,
    };
  });

  const modelIds = [...new Set(stages.map((s) => s.modelId).filter(Boolean))];
  const knownSizes = stages.map((s) => s.sizeMB).filter((n) => typeof n === "number" && Number.isFinite(n));
  let totalSizeMB = null;
  if (bundledSingleLoaderBudget != null) {
    totalSizeMB = bundledSingleLoaderBudget;
  } else if (knownSizes.length > 0) {
    const summed = Math.round(knownSizes.reduce((acc, n) => acc + n, 0) * 10) / 10;
    totalSizeMB = summed;
  } else {
    totalSizeMB = primaryCatSize;
  }

  const stageCount =
    stages.length >= 2 ? stages.length : hasMultiStageHint(title, description) ? 2 : Math.max(1, stages.length);
  const allStagesSized = stages.length >= stageCount && knownSizes.length === stages.length;
  const totalSizeComplete = Boolean(bundledSingleLoaderBudget != null || allStagesSized);

  return {
    stages,
    stageCount,
    totalSizeMB,
    totalSizeComplete,
    modelIds,
  };
}

export function buildWorkflowsIndex(rootDir = DEFAULT_ROOT) {
  const modelsPath = join(rootDir, "models.json");
  const rawModels = JSON.parse(readFileSync(modelsPath, "utf8"));
  const list = Array.isArray(rawModels) ? rawModels : rawModels.models || [];
  const bySlug = new Map(list.map((m) => [m.slug, m]));
  const byHfId = new Map();
  for (const m of list) {
    if (m.hfId) byHfId.set(String(m.hfId).toLowerCase(), m);
    if (m.loadedId) byHfId.set(String(m.loadedId).toLowerCase(), m);
  }

  const modelsDir = join(rootDir, "models");
  const slugs = readdirSync(modelsDir)
    .filter((slug) => existsSync(join(modelsDir, slug, "multi-model", "index.html")))
    .sort((a, b) => a.localeCompare(b));

  const featuredSet = new Set(FEATURED_WORKFLOW_SLUGS);
  const workflows = [];

  for (const slug of slugs) {
    const entry = bySlug.get(slug);
    if (!entry || entry.status !== "built") continue;
    const htmlPath = join(modelsDir, slug, "multi-model", "index.html");
    const html = readFileSync(htmlPath, "utf8");
    const { title, description } = extractWorkflowMeta(html, entry.name || slug);
    const category = classifyWorkflowCategory({
      slug,
      modelName: entry.name || slug,
      task: entry.task || "",
      modality: entry.modality || "",
      title,
      description,
    });
    const sizeMB = Number.isFinite(Number(entry.sizeMB)) ? Math.round(Number(entry.sizeMB) * 10) / 10 : null;
    const { stages, stageCount, totalSizeMB, totalSizeComplete, modelIds } = extractWorkflowStages(
      rootDir,
      slug,
      entry,
      {
        bySlug,
        byHfId,
        html,
        title,
        description,
      },
    );
    workflows.push({
      slug,
      modelName: entry.name || slug,
      title,
      description: description || entry.blurb || "",
      category,
      modality: entry.modality || "text",
      task: entry.task || "",
      backend: entry.backend || "wasm",
      sizeMB,
      totalSizeMB,
      totalSizeComplete,
      stageCount,
      stages,
      modelIds,
      featured: featuredSet.has(slug),
      href: `../models/${slug}/multi-model/`,
      modelHref: `../models/${slug}/`,
    });
  }

  const categoryCounts = Object.fromEntries(WORKFLOW_CATEGORIES.map((c) => [c, 0]));
  for (const wf of workflows) {
    categoryCounts[wf.category] = (categoryCounts[wf.category] || 0) + 1;
  }

  return {
    schemaVersion: 1,
    total: workflows.length,
    categories: WORKFLOW_CATEGORIES.map((name) => ({ name, count: categoryCounts[name] || 0 })),
    featuredSlugs: FEATURED_WORKFLOW_SLUGS.filter((s) => workflows.some((w) => w.slug === s)),
    workflows,
  };
}

function main() {
  const outPath = join(DEFAULT_ROOT, "workflows", "workflows.json");
  const data = buildWorkflowsIndex(DEFAULT_ROOT);
  mkdirSync(dirname(outPath), { recursive: true });
  writeFileSync(outPath, JSON.stringify(data, null, 2) + "\n", "utf8");
  console.log(
    `Generated workflows/workflows.json: ${data.total} multi-model workflows across ${data.categories.length} categories.`,
  );
  for (const c of data.categories) {
    console.log(`  - ${c.name}: ${c.count}`);
  }
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  main();
}
