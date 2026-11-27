import test from "node:test";
import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import {
  buildWorkflowsIndex,
  classifyWorkflowCategory,
  cleanWorkflowTitle,
  decodeHtmlEntities,
  extractWorkflowMeta,
  WORKFLOW_CATEGORIES,
} from "../scripts/generate-workflows-index.mjs";
import {
  filterWorkflows,
  formatSizeMB,
  isSafeWorkflowHref,
  normalizeBackend,
  sanitizeUrlState,
  sortWorkflows,
} from "../workflows/workflows.js";
import {
  ARENA_MATCHUPS,
  cosineSimilarity,
  formatSpeedSummary,
  normalizeSentimentVerdict,
  parseLabels,
  resolveCurrentDiffPair,
  summarizeComparison,
} from "../compare/compare.js";

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), "..");

test("generate-workflows-index: HTML entity decoding and title cleaning", () => {
  assert.equal(decodeHtmlEntities("AST &times; Whisper &rarr; summary &amp; notes"), "AST × Whisper → summary & notes");
  assert.equal(decodeHtmlEntities("&#x2014; &#8594;"), "— →");
  assert.equal(
    cleanWorkflowTitle("Multi-model: ALBERT proposes, MiniLM ranks · Web AI Showcase", "ALBERT"),
    "ALBERT proposes, MiniLM ranks",
  );
  assert.equal(cleanWorkflowTitle("Multi-model — read then reason", "Florence-2"), "Read then reason");
});

test("generate-workflows-index: extractWorkflowMeta prefers H1 and meta description", () => {
  const html = `<!doctype html><html><head>
    <title>Fallback Title · Web AI Showcase</title>
    <meta name="description" content="Two local models: detect &amp; read text." />
  </head><body><h1>Multi-model: Detect &rarr; Read</h1><p class="lede">Lede text.</p></body></html>`;
  const meta = extractWorkflowMeta(html, "Fallback");
  assert.equal(meta.title, "Detect → Read");
  assert.equal(meta.description, "Two local models: detect & read text.");
});

test("generate-workflows-index: classifyWorkflowCategory covers all 6 domains cleanly", () => {
  assert.equal(
    classifyWorkflowCategory({ slug: "donut-docvqa", task: "document-question-answering", modality: "vision-language" }),
    "Document & OCR Workflows",
  );
  assert.equal(
    classifyWorkflowCategory({ slug: "distil-whisper-asr", task: "automatic-speech-recognition", modality: "audio" }),
    "Voice & Audio Pipelines",
  );
  assert.equal(
    classifyWorkflowCategory({ slug: "animegan-cartoonization", task: "image-to-image", modality: "vision", title: "Anime sticker: stylize, then cut out" }),
    "Creative & Code",
  );
  assert.equal(
    classifyWorkflowCategory({ slug: "arctic-embed", task: "feature-extraction", modality: "text", title: "Retrieve then rerank" }),
    "Search & Retrieval / RAG",
  );
  assert.equal(
    classifyWorkflowCategory({ slug: "detr-object-detection", task: "object-detection", modality: "vision" }),
    "Vision & Camera Intelligence",
  );
  // Regression guard: fill-mask must NOT be misclassified as vision mask-generation
  assert.equal(
    classifyWorkflowCategory({ slug: "bert-fill-mask", task: "fill-mask", modality: "text", title: "BERT fills blanks" }),
    "Text & Safety / Moderation",
  );
  // Regression guard: reranker mentioning code in prose must stay in Search & Retrieval / RAG
  assert.equal(
    classifyWorkflowCategory({
      slug: "jina-reranker-v2",
      task: "text-classification",
      modality: "text",
      title: "Multilingual E5 retrieves, jina-v2 reranks",
      description: "Works across docs and code snippets",
    }),
    "Search & Retrieval / RAG",
  );
});

test("workflows/workflows.json matches fresh build and every link exists on disk", () => {
  const committedPath = join(ROOT, "workflows", "workflows.json");
  assert.ok(existsSync(committedPath), "workflows/workflows.json must exist");
  const committed = JSON.parse(readFileSync(committedPath, "utf8"));
  const fresh = buildWorkflowsIndex(ROOT);

  assert.deepEqual(committed, fresh, "workflows/workflows.json must match generate-workflows-index.mjs output");
  assert.ok(committed.total >= 250, `expected >= 250 workflows, got ${committed.total}`);
  assert.equal(committed.workflows.length, committed.total);
  assert.ok(committed.featuredSlugs.length >= 6, "expected at least 6 featured workflows");

  const validCats = new Set(WORKFLOW_CATEGORIES);
  const seenSlugs = new Set();
  for (const wf of committed.workflows) {
    assert.ok(!seenSlugs.has(wf.slug), `duplicate workflow slug: ${wf.slug}`);
    seenSlugs.add(wf.slug);
    assert.ok(wf.title.length > 0, `empty title for ${wf.slug}`);
    assert.ok(wf.description.length > 0, `empty description for ${wf.slug}`);
    assert.ok(validCats.has(wf.category), `invalid category '${wf.category}' for ${wf.slug}`);
    assert.equal(wf.href, `../models/${wf.slug}/multi-model/`);
    assert.ok(
      existsSync(join(ROOT, "models", wf.slug, "multi-model", "index.html")),
      `broken workflow link for ${wf.slug}`,
    );
    assert.ok(
      existsSync(join(ROOT, "models", wf.slug, "index.html")),
      `broken model link for ${wf.slug}`,
    );
  }
});

test("workflows.js: pure filterWorkflows, sortWorkflows, and formatSizeMB", () => {
  const sample = [
    {
      slug: "arctic-embed",
      modelName: "Arctic Embed",
      title: "Retrieve with Arctic, then rerank",
      description: "Two-stage semantic search",
      category: "Search & Retrieval / RAG",
      modality: "text",
      task: "feature-extraction",
      backend: "wasm",
      sizeMB: 34,
      featured: true,
    },
    {
      slug: "smollm2-chat",
      modelName: "SmolLM2",
      title: "Retrieval-augmented chat",
      description: "Local RAG over notes",
      category: "Search & Retrieval / RAG",
      modality: "text",
      task: "text-generation",
      backend: "webgpu",
      sizeMB: 360,
      featured: false,
    },
    {
      slug: "animegan-cartoonization",
      modelName: "AnimeGANv2",
      title: "Anime sticker: stylize, then cut out",
      description: "Chain stylization with matting",
      category: "Creative & Code",
      modality: "vision",
      task: "image-to-image",
      backend: "wasm",
      sizeMB: 8,
      featured: true,
    },
  ];

  assert.equal(filterWorkflows(sample, { maxSizeMB: 100 }).length, 2);
  assert.equal(filterWorkflows(sample, { backend: "webgpu" }).length, 1);
  assert.equal(filterWorkflows(sample, { backend: "wasm", category: "Creative & Code" }).length, 1);
  assert.equal(filterWorkflows(sample, { q: "arctic rerank" }).length, 1);
  assert.equal(filterWorkflows(sample, { q: "nonexistent-term-xyz" }).length, 0);

  const bySize = sortWorkflows(sample, "size-asc");
  assert.deepEqual(
    bySize.map((w) => w.slug),
    ["animegan-cartoonization", "arctic-embed", "smollm2-chat"],
  );
  const byFeatured = sortWorkflows(sample, "featured");
  assert.equal(byFeatured[2].slug, "smollm2-chat");

  assert.equal(normalizeBackend("WebGPU"), "webgpu");
  assert.equal(normalizeBackend("wasm"), "wasm");
  assert.equal(formatSizeMB(8), "8 MB");
  assert.equal(formatSizeMB(1250), "1.3 GB");
});

test("compare.js: ARENA_MATCHUPS reference real built models in models.json", () => {
  const rawModels = JSON.parse(readFileSync(join(ROOT, "models.json"), "utf8"));
  const list = Array.isArray(rawModels) ? rawModels : rawModels.models || [];
  const bySlug = new Map(list.map((m) => [m.slug, m]));

  assert.equal(ARENA_MATCHUPS.length, 3);
  for (const matchup of ARENA_MATCHUPS) {
    assert.equal(matchup.models.length, 2, `${matchup.id} must have exactly 2 models`);
    assert.ok(matchup.presets.length >= 2, `${matchup.id} must have >= 2 presets`);
    for (const m of matchup.models) {
      const cat = bySlug.get(m.slug);
      assert.ok(cat, `Arena model slug '${m.slug}' must exist in models.json`);
      assert.equal(cat.status, "built", `Arena model '${m.slug}' must be built`);
      assert.ok(existsSync(join(ROOT, "models", m.slug, "index.html")), `missing demo page for ${m.slug}`);
      assert.ok(m.modelId.includes("/"), `valid HF id expected for ${m.slug}`);
    }
  }
});

test("compare.js: pure math, label parsing, and comparison summaries", () => {
  assert.ok(Math.abs(cosineSimilarity([1, 0], [1, 0]) - 1) < 1e-9);
  assert.ok(Math.abs(cosineSimilarity([1, 0], [0, 1]) - 0) < 1e-9);
  assert.equal(cosineSimilarity([], []), 0);

  assert.deepEqual(parseLabels("bug report, billing, bug report, , feature request\nsecurity"), [
    "bug report",
    "billing",
    "feature request",
    "security",
  ]);
  assert.equal(normalizeSentimentVerdict("POSITIVE"), "positive");
  assert.equal(normalizeSentimentVerdict("negative"), "negative");
  assert.equal(normalizeSentimentVerdict("Neutral"), "neutral");

  assert.match(formatSpeedSummary("A", 20, "B", 60), /A was 3\.0× faster/);
  assert.match(formatSpeedSummary("A", 40, "B", 40), /Tied latency/);

  // Embeddings agreement
  const embMatchup = ARENA_MATCHUPS.find((m) => m.id === "embeddings");
  const embSummary = summarizeComparison(
    embMatchup,
    {
      ms: 25,
      scores: [
        { index: 0, label: "Passage 1", score: 0.72 },
        { index: 1, label: "Passage 2", score: 0.21 },
      ],
      byIndex: [
        { index: 0, label: "Passage 1", score: 0.72 },
        { index: 1, label: "Passage 2", score: 0.21 },
      ],
    },
    {
      ms: 50,
      scores: [
        { index: 0, label: "Passage 1", score: 0.84 },
        { index: 1, label: "Passage 2", score: 0.55 },
      ],
      byIndex: [
        { index: 0, label: "Passage 1", score: 0.84 },
        { index: 1, label: "Passage 2", score: 0.55 },
      ],
    },
  );
  assert.equal(embSummary.agreement, true);
  assert.equal(embSummary.rows.length, 2);
  assert.ok(Math.abs(embSummary.rows[0].delta - 0.12) < 1e-9);

  // Sentiment divergence (DistilBERT POSITIVE vs FinBERT neutral)
  const sentMatchup = ARENA_MATCHUPS.find((m) => m.id === "sentiment");
  const sentSummary = summarizeComparison(
    sentMatchup,
    {
      ms: 40,
      topLabel: "POSITIVE",
      topScore: 0.91,
      scores: [
        { label: "POSITIVE", score: 0.91 },
        { label: "NEGATIVE", score: 0.09 },
      ],
    },
    {
      ms: 80,
      topLabel: "neutral",
      topScore: 0.88,
      scores: [
        { label: "neutral", score: 0.88 },
        { label: "positive", score: 0.08 },
        { label: "negative", score: 0.04 },
      ],
    },
  );
  assert.equal(sentSummary.agreement, false);
  assert.match(sentSummary.verdict, /Verdict split/);

  // Zero-shot agreement
  const zsMatchup = ARENA_MATCHUPS.find((m) => m.id === "zero-shot");
  const zsSummary = summarizeComparison(
    zsMatchup,
    { ms: 30, scores: [{ label: "bug report", score: 0.8 }, { label: "billing", score: 0.2 }] },
    { ms: 60, scores: [{ label: "bug report", score: 0.92 }, { label: "billing", score: 0.08 }] },
  );
  assert.equal(zsSummary.agreement, true);
  assert.equal(zsSummary.rows.length, 2);
});

test("workflows.js: URL query param sanitization and href validation", () => {
  assert.deepEqual(sanitizeUrlState("?q=whisper&cat=Voice&maxMB=100&backend=WASM&sort=size-asc"), {
    q: "whisper",
    category: "Voice",
    maxSizeMB: 100,
    backend: "wasm",
    sort: "size-asc",
  });
  // Invalid values must degrade safely to defaults
  assert.deepEqual(sanitizeUrlState("?maxMB=NaN&backend=cuda&sort=evil"), {
    q: "",
    category: "all",
    maxSizeMB: null,
    backend: "all",
    sort: "featured",
  });
  assert.equal(sanitizeUrlState("?maxMB=-50").maxSizeMB, null);
  assert.equal(sanitizeUrlState("?maxMB=0").maxSizeMB, null);

  assert.equal(isSafeWorkflowHref("../models/arctic-embed/multi-model/"), true);
  assert.equal(isSafeWorkflowHref("../models/arctic-embed/"), true);
  assert.equal(isSafeWorkflowHref("javascript:alert(1)"), false);
  assert.equal(isSafeWorkflowHref("https://evil.example/models/x/"), false);
  assert.equal(isSafeWorkflowHref("../models/../secrets/"), false);
});

test("compare.js: stale-diff guard requires both current-run results", () => {
  const a = { ms: 20, scores: [] };
  const b = { ms: 30, scores: [] };
  assert.deepEqual(resolveCurrentDiffPair(a, b), { resA: a, resB: b });
  assert.equal(resolveCurrentDiffPair(a, null), null);
  assert.equal(resolveCurrentDiffPair(null, b), null);
  assert.equal(resolveCurrentDiffPair(null, null), null);
});

test("static invariants: design system, shared loader, contrast, reduced-motion, and 44px touch targets", () => {
  const wfHtml = readFileSync(join(ROOT, "workflows", "index.html"), "utf8");
  const cmpHtml = readFileSync(join(ROOT, "compare", "index.html"), "utf8");
  const cmpJs = readFileSync(join(ROOT, "compare", "compare.js"), "utf8");
  const cmpWorker = readFileSync(join(ROOT, "compare", "worker.js"), "utf8");

  assert.match(wfHtml, /href="\.\.\/public\/styles\.css"/);
  assert.match(cmpHtml, /href="\.\.\/public\/styles\.css"/);
  assert.match(cmpJs, /import\(["']\.\.\/lib\/model-loader\.js["']\)/);
  assert.match(cmpJs, /createModelLoader\(/);
  assert.match(cmpWorker, /from "\.\.\/lib\/webai\.js"/);

  // Stale-diff guard in runComparison(): must never fall back to lastResults.A / lastResults.B
  assert.doesNotMatch(cmpJs, /resA\s*\|\|\s*lastResults\.A/);
  assert.doesNotMatch(cmpJs, /resB\s*\|\|\s*lastResults\.B/);

  // Extract <style> blocks and verify design-system invariants
  for (const [name, html] of [
    ["workflows/index.html", wfHtml],
    ["compare/index.html", cmpHtml],
  ]) {
    const style = html.match(/<style>([\s\S]*?)<\/style>/i)?.[1] || "";
    assert.doesNotMatch(style, /#[0-9a-fA-F]{3,8}\b/, `${name} must use design-system CSS vars, no raw hex`);
    assert.match(style, /prefers-reduced-motion:\s*reduce/, `${name} must honor prefers-reduced-motion`);
    assert.doesNotMatch(style, /min-block-size:\s*(?:2\.[0-6]\d*|1\.\d+)rem/, `${name} interactive targets must be >= 2.75rem (44px)`);
  }

  // .diff-agree and .diff-split must not override text color away from var(--color)
  const cmpStyle = cmpHtml.match(/<style>([\s\S]*?)<\/style>/i)?.[1] || "";
  const agreeBlock = cmpStyle.match(/\.diff-agree\s*\{([^}]*)\}/)?.[1] || "";
  const splitBlock = cmpStyle.match(/\.diff-split\s*\{([^}]*)\}/)?.[1] || "";
  assert.doesNotMatch(agreeBlock, /(^|[;\s])color\s*:/);
  assert.doesNotMatch(splitBlock, /(^|[;\s])color\s*:/);
});
