#!/usr/bin/env node
// Generate workflows/workflows.json by scanning every built models/<slug>/multi-model/index.html
// paired with its catalogue record in models.json.
//
// Usage: node scripts/generate-workflows-index.mjs

import { existsSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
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

export function buildWorkflowsIndex(rootDir = DEFAULT_ROOT) {
  const modelsPath = join(rootDir, "models.json");
  const rawModels = JSON.parse(readFileSync(modelsPath, "utf8"));
  const list = Array.isArray(rawModels) ? rawModels : rawModels.models || [];
  const bySlug = new Map(list.map((m) => [m.slug, m]));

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
