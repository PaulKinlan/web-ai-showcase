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
  extractCreateModelLoaders,
  extractWorkflowMeta,
  formatStageLabel,
  WORKFLOW_CATEGORIES,
} from "../scripts/generate-workflows-index.mjs";
import {
  classifyCacheReadiness,
  filterWorkflows,
  formatSizeMB,
  getWorkflowTotalSizeMB,
  isSafeShowcaseHref,
  isSafeWorkflowHref,
  normalizeBackend,
  normalizeCachedModelSet,
  PINNACLE_SHOWCASES,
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
  assert.equal(isSafeWorkflowHref("../models/../"), false);
  assert.equal(isSafeWorkflowHref("../models/./"), false);
  assert.equal(isSafeWorkflowHref("../models/.hidden/"), false);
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

test("generate-workflows-index: extractCreateModelLoaders parses literal configs, local constants, and ignores prose apostrophes", () => {
  const html = `<!doctype html><html><body>
    <p>It's a chained workflow that doesn't upload anything.</p>
    <script type="module">
      const STAGE1_SIZE = 44.3;
      const STAGE2_ID = "Xenova/modnet";
      // createModelLoader({ model: { modelId: "commented/out", sizeMB: 999 } });
      createModelLoader({
        mount: document.getElementById("a"),
        model: {
          modelId: "onnx-community/ormbg-ONNX",
          dtype: "q8",
          sizeMB: STAGE1_SIZE,
          requiresWebGPU: false,
        },
        load: () => {},
      });
      createModelLoader({
        mount: document.getElementById("b"),
        model: {
          modelId: STAGE2_ID,
          dtype: "fp16",
          sizeMB: 26,
          requiresWebGPU: true,
        },
        load: () => {},
      });
    </script>
  </body></html>`;

  const parsed = extractCreateModelLoaders(html, { isHtml: true });
  assert.deepEqual(parsed, [
    { modelId: "onnx-community/ormbg-ONNX", sizeMB: 44.3, dtype: "q8", requiresWebGPU: false },
    { modelId: "Xenova/modnet", sizeMB: 26, dtype: "fp16", requiresWebGPU: true },
  ]);

  assert.equal(formatStageLabel("onnx-community/ormbg-ONNX"), "ORMBG");
  assert.equal(formatStageLabel("Xenova/modnet"), "MODNet");
  assert.equal(formatStageLabel("PaddlePaddle/PP-OCRv5_mobile_det_onnx"), "PP-OCRv5");
  assert.equal(formatStageLabel("Xenova/opus-mt-en-fr"), "OPUS-MT en→fr");
  assert.equal(
    formatStageLabel(
      "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite",
    ),
    "BlazeFace",
  );
});

test("workflows/workflows.json includes honest stages, stageCount, totalSizeMB, and deduplicated modelIds", () => {
  const committed = JSON.parse(readFileSync(join(ROOT, "workflows", "workflows.json"), "utf8"));
  const bySlug = new Map(committed.workflows.map((w) => [w.slug, w]));

  for (const wf of committed.workflows) {
    assert.ok(Array.isArray(wf.stages) && wf.stages.length >= 1, `${wf.slug} must have >= 1 stage`);
    assert.ok(Number.isInteger(wf.stageCount) && wf.stageCount >= 2, `${wf.slug} stageCount must be >= 2`);
    assert.ok(
      typeof wf.totalSizeMB === "number" && Number.isFinite(wf.totalSizeMB) && wf.totalSizeMB > 0,
      `${wf.slug} must have positive totalSizeMB`,
    );
    assert.ok(Array.isArray(wf.modelIds) && wf.modelIds.length >= 1, `${wf.slug} must have >= 1 modelId`);
    assert.equal(new Set(wf.modelIds).size, wf.modelIds.length, `${wf.slug} modelIds must be deduplicated`);
    for (const st of wf.stages) {
      assert.ok(typeof st.modelId === "string" && st.modelId.length > 0, `${wf.slug} stage missing modelId`);
      assert.ok(typeof st.label === "string" && st.label.length > 0, `${wf.slug} stage missing label`);
      assert.ok(st.sizeMB === null || (typeof st.sizeMB === "number" && st.sizeMB > 0), `${wf.slug} invalid stage sizeMB`);
    }
  }

  // Spot-check key multi-model workflows (literal + imported constants + dynamic recovery + delegated scripts)
  const ormbg = bySlug.get("ormbg-background-removal");
  assert.deepEqual(ormbg.modelIds, ["onnx-community/ormbg-ONNX", "Xenova/modnet"]);
  assert.equal(ormbg.totalSizeMB, 70.3);
  assert.equal(ormbg.stageCount, 2);

  const fnGemma = bySlug.get("functiongemma-270m");
  assert.equal(fnGemma.stages.length, 2);
  assert.ok(fnGemma.totalSizeMB > 500, "FunctionGemma workflow must reflect combined budget including 270M model");

  const fashion = bySlug.get("fashion-clip");
  assert.equal(fashion.stages.length, 2);
  assert.equal(fashion.totalSizeMB, 723);

  const ppOcr = bySlug.get("pp-ocrv5-mobile");
  assert.equal(ppOcr.stages.length, 2);
  assert.equal(ppOcr.totalSizeMB, 49.5);
});

test("workflows.js: classifyCacheReadiness handles ready, partial, none, and remaining MB math", () => {
  const wf = {
    slug: "ormbg-background-removal",
    title: "ORMBG × MODNet",
    stageCount: 2,
    totalSizeMB: 70.3,
    stages: [
      { modelId: "onnx-community/ormbg-ONNX", label: "ORMBG", sizeMB: 44.3 },
      { modelId: "Xenova/modnet", label: "MODNet", sizeMB: 26 },
    ],
    modelIds: ["onnx-community/ormbg-ONNX", "Xenova/modnet"],
  };

  // None cached
  const none = classifyCacheReadiness(wf, new Set());
  assert.equal(none.status, "none");
  assert.equal(none.cachedStages, 0);
  assert.equal(none.remainingMB, 70.3);
  assert.equal(none.badgeText, "2 models · ~70 MB total");

  // Partially cached (case-insensitive match on stage 1 -> 26 MB left)
  const partial = classifyCacheReadiness(wf, new Set(["ONNX-COMMUNITY/ORMBG-ONNX"]));
  assert.equal(partial.status, "partial");
  assert.equal(partial.cachedStages, 1);
  assert.equal(partial.totalStages, 2);
  assert.equal(partial.remainingMB, 26);
  assert.equal(partial.ratio, 0.5);
  assert.equal(partial.badgeText, "1 of 2 cached · ~26 MB left");

  // All cached -> Ready on device (0 B)
  const ready = classifyCacheReadiness(wf, ["onnx-community/ormbg-ONNX", "Xenova/modnet"]);
  assert.equal(ready.status, "ready");
  assert.equal(ready.cachedStages, 2);
  assert.equal(ready.remainingMB, 0);
  assert.equal(ready.ratio, 1);
  assert.equal(ready.badgeText, "✓ Ready on device (0 B)");

  // 3-stage partial (2 of 3 cached -> exact remaining stage MB)
  const threeStage = PINNACLE_SHOWCASES.find((s) => s.slug === "voice-deck");
  const voicePartial = classifyCacheReadiness(threeStage, [
    "onnx-community/silero-vad",
    "onnx-community/moonshine-base-ONNX",
  ]);
  assert.equal(voicePartial.status, "partial");
  assert.equal(voicePartial.cachedStages, 2);
  assert.equal(voicePartial.totalStages, 3);
  assert.equal(voicePartial.remainingMB, 92);
  assert.equal(voicePartial.badgeText, "2 of 3 cached · ~92 MB left");
});

test("workflows.js: Ready on device filtering, Instant (< 50 MB) filtering, stage search, and Most cached first sorting", () => {
  const sample = [
    {
      slug: "wf-none-small",
      modelName: "TinyModel",
      title: "Alpha tiny chain",
      description: "Fast 2-stage flow",
      category: "Vision & Camera Intelligence",
      modality: "vision",
      task: "image-segmentation",
      backend: "wasm",
      sizeMB: 20,
      totalSizeMB: 35,
      stageCount: 2,
      stages: [
        { modelId: "org/tiny-a", label: "TinyA", sizeMB: 20 },
        { modelId: "org/tiny-b", label: "TinyB", sizeMB: 15 },
      ],
      modelIds: ["org/tiny-a", "org/tiny-b"],
      featured: true,
    },
    {
      slug: "wf-partial-mid",
      modelName: "ORMBG",
      title: "Beta cutout chain",
      description: "Cutout then refine",
      category: "Vision & Camera Intelligence",
      modality: "vision",
      task: "image-segmentation",
      backend: "wasm",
      sizeMB: 44.3,
      totalSizeMB: 70.3,
      stageCount: 2,
      stages: [
        { modelId: "onnx-community/ormbg-ONNX", label: "ORMBG", sizeMB: 44.3 },
        { modelId: "Xenova/modnet", label: "MODNet", sizeMB: 26 },
      ],
      modelIds: ["onnx-community/ormbg-ONNX", "Xenova/modnet"],
      featured: false,
    },
    {
      slug: "wf-ready-large",
      modelName: "PP-OCRv5",
      title: "Gamma OCR chain",
      description: "OCR then redact",
      category: "Document & OCR Workflows",
      modality: "vision-language",
      task: "image-to-text",
      backend: "wasm",
      sizeMB: 21.5,
      totalSizeMB: 164.5,
      stageCount: 2,
      stages: [
        { modelId: "PaddlePaddle/PP-OCRv5_mobile_det_onnx", label: "PP-OCRv5", sizeMB: 21.5 },
        { modelId: "phatvo/deberta_finetuned_pii-ONNX", label: "DeBERTa-v3 PII", sizeMB: 143 },
      ],
      modelIds: ["PaddlePaddle/PP-OCRv5_mobile_det_onnx", "phatvo/deberta_finetuned_pii-ONNX"],
      featured: false,
    },
  ];

  const cached = new Set([
    "onnx-community/ormbg-onnx",
    "paddlepaddle/pp-ocrv5_mobile_det_onnx",
    "phatvo/deberta_finetuned_pii-onnx",
  ]);

  // Ready on device filter keeps both ready and partial, excludes none
  const readyFiltered = filterWorkflows(sample, { readyOnly: true }, cached);
  assert.deepEqual(
    readyFiltered.map((w) => w.slug),
    ["wf-partial-mid", "wf-ready-large"],
  );
  assert.equal(filterWorkflows(sample, { readyOnly: true }, new Set()).length, 0);

  // Instant (< 50 MB) uses totalSizeMB
  assert.deepEqual(
    filterWorkflows(sample, { maxSizeMB: 50 }).map((w) => w.slug),
    ["wf-none-small"],
  );
  assert.deepEqual(
    filterWorkflows(sample, { maxSizeMB: 100 }).map((w) => w.slug),
    ["wf-none-small", "wf-partial-mid"],
  );

  // Search matches stage labels and literal modelIds
  assert.deepEqual(
    filterWorkflows(sample, { q: "modnet" }).map((w) => w.slug),
    ["wf-partial-mid"],
  );
  assert.deepEqual(
    filterWorkflows(sample, { q: "deberta_finetuned_pii" }).map((w) => w.slug),
    ["wf-ready-large"],
  );

  // Most cached first: ready -> partial -> none
  const byCached = sortWorkflows(sample, "cached-first", cached);
  assert.deepEqual(
    byCached.map((w) => w.slug),
    ["wf-ready-large", "wf-partial-mid", "wf-none-small"],
  );

  // Smallest total sorts by totalSizeMB ascending
  const byTotal = sortWorkflows(sample, "size-asc");
  assert.deepEqual(
    byTotal.map((w) => w.slug),
    ["wf-none-small", "wf-partial-mid", "wf-ready-large"],
  );
  assert.equal(getWorkflowTotalSizeMB(sample[1]), 70.3);

  // URL state supports ready=1 and cached-first
  assert.deepEqual(sanitizeUrlState("?ready=1&maxMB=50&sort=cached-first"), {
    q: "",
    category: "all",
    maxSizeMB: 50,
    backend: "all",
    sort: "cached-first",
    readyOnly: true,
  });
});

test("workflows hub: PINNACLE_SHOWCASES resolve on disk and static security/shell invariants hold", () => {
  assert.equal(PINNACLE_SHOWCASES.length, 6);
  for (const app of PINNACLE_SHOWCASES) {
    assert.equal(isSafeShowcaseHref(app.href), true, `unsafe showcase href: ${app.href}`);
    assert.ok(existsSync(join(ROOT, "showcases", app.slug, "index.html")), `missing showcase page: ${app.slug}`);
    assert.ok(existsSync(join(ROOT, "showcases", "thumbs", `${app.slug}.webp`)), `missing showcase thumb: ${app.slug}`);
    assert.ok(app.stages.length >= 2 && app.totalSizeMB > 0);
  }
  assert.equal(isSafeShowcaseHref("javascript:alert(1)"), false);
  assert.equal(isSafeShowcaseHref("../showcases/../secrets/"), false);

  const wfHtml = readFileSync(join(ROOT, "workflows", "index.html"), "utf8");
  const wfJs = readFileSync(join(ROOT, "workflows", "workflows.js"), "utf8");

  assert.doesNotMatch(wfJs, /\.innerHTML\b/, "workflows/workflows.js must contain ZERO .innerHTML");
  assert.match(wfJs, /mountSiteShell\(/, "workflows/workflows.js must mount unified site shell");
  assert.match(wfJs, /from\s+["']\.\.\/lib\/model-cache\.js["']/, "workflows/workflows.js must inspect local cache via lib/model-cache.js");
  assert.match(wfHtml, /data-site-shell/, "workflows/index.html must include unified site shell container");
  assert.match(wfHtml, /<main[\s>]/, "workflows/index.html must contain <main>");

  // Backwards-compatible IDs + new quick-start controls must all exist
  for (const id of [
    "wf-search",
    "wf-categories",
    "filter-ready",
    "filter-instant",
    "filter-small",
    "filter-webgpu",
    "filter-wasm",
    "wf-sort",
    "wf-clear",
    "wf-count",
    "wf-grid",
    "wf-featured-grid",
    "wf-pinnacle-grid",
  ]) {
    assert.match(wfHtml, new RegExp(`id="${id}"`), `workflows/index.html missing required element #${id}`);
  }
});

test("review regression guards: regex literals with quotes, malformed loader inputs, incomplete sizes, partial-stage honesty, and dot-segment hrefs", () => {
  // 1. Regex literal containing quotes before createModelLoader must NOT corrupt lexing
  const withRegex = `
    function esc(s) { return String(s).replace(/[&<>"']/g, (c) => c); }
    createModelLoader({
      mount: el,
      model: { modelId: "onnx-community/ormbg-ONNX", sizeMB: 44.3, dtype: "q8", requiresWebGPU: false },
      load: () => esc("a'b\\"c")
    });
  `;
  const parsedRegex = extractCreateModelLoaders(withRegex);
  assert.equal(parsedRegex.length, 1);
  assert.equal(parsedRegex[0].modelId, "onnx-community/ormbg-ONNX");
  assert.equal(parsedRegex[0].sizeMB, 44.3);

  // 2. Malformed / unclosed createModelLoader inputs must never throw or hang
  assert.deepEqual(extractCreateModelLoaders("createModelLoader({ model: { modelId: 'unclosed"), []);
  assert.deepEqual(extractCreateModelLoaders("createModelLoader("), []);
  assert.deepEqual(extractCreateModelLoaders("createModelLoader({ model: { } })"), []);

  // 3. Every workflow in workflows.json has >= 2 extracted stages & explicit totalSizeComplete flag
  const committed = JSON.parse(readFileSync(join(ROOT, "workflows", "workflows.json"), "utf8"));
  const bySlug = new Map(committed.workflows.map((w) => [w.slug, w]));
  for (const wf of committed.workflows) {
    assert.ok(wf.stages.length >= 2, `${wf.slug} must extract >= 2 stages`);
    assert.equal(typeof wf.totalSizeComplete, "boolean", `${wf.slug} must declare boolean totalSizeComplete`);
  }
  for (const slug of ["bart-zero-shot", "code-embeddings", "face-embedding", "formality-detection", "outetts", "paligemma"]) {
    const wf = bySlug.get(slug);
    assert.ok(wf && wf.stages.length >= 2, `${slug} must resolve Stage 2 cleanly`);
  }
  // Incomplete-size workflows (totalSizeComplete: false) must NEVER appear in Instant (< 50 MB) or < 100 MB
  const incompleteSmall = {
    slug: "synthetic-incomplete-small",
    title: "Incomplete small workflow",
    description: "Stage 1 is 28 MB, Stage 2 size unknown.",
    category: "Text & Safety / Moderation",
    modality: "text",
    task: "text-classification",
    backend: "wasm",
    totalSizeMB: 28,
    totalSizeComplete: false,
    stageCount: 2,
    stages: [
      { modelId: "org/stage-1", label: "Stage 1", sizeMB: 28 },
      { modelId: "org/stage-2", label: "Stage 2", sizeMB: null },
    ],
    modelIds: ["org/stage-1", "org/stage-2"],
  };
  assert.equal(filterWorkflows([incompleteSmall], { maxSizeMB: 50 }).length, 0);
  assert.equal(filterWorkflows([incompleteSmall], { maxSizeMB: 100 }).length, 0);
  // mbert-language-detection (28 MB + 107.5 MB OPUS-MT FR-EN = 135.5 MB) is also excluded from < 50 / < 100 MB
  const mbert = bySlug.get("mbert-language-detection");
  assert.ok(mbert && mbert.totalSizeMB > 100);
  assert.equal(filterWorkflows([mbert], { maxSizeMB: 50 }).length, 0);
  assert.equal(filterWorkflows([mbert], { maxSizeMB: 100 }).length, 0);

  // 4. classifyCacheReadiness must NEVER report "ready" when stages.length < stageCount
  const partialStagesWf = {
    slug: "partial-stage-meta",
    stageCount: 2,
    totalSizeMB: 80,
    totalSizeComplete: false,
    stages: [{ modelId: "org/stage-1", label: "Stage 1", sizeMB: 80 }],
    modelIds: ["org/stage-1"],
  };
  const partialFromMissingStage = classifyCacheReadiness(partialStagesWf, new Set(["org/stage-1"]));
  assert.equal(partialFromMissingStage.status, "partial");
  assert.equal(partialFromMissingStage.totalStages, 2);
  assert.equal(partialFromMissingStage.ratio, 0.5);
  assert.equal(partialFromMissingStage.remainingMB, null);
  assert.equal(partialFromMissingStage.badgeText, "1 of 2 cached");

  // 5. classifyCacheReadiness must NEVER emit "~0 MB left" when an uncached stage has sizeMB: null
  const nullUncachedWf = {
    slug: "null-uncached-size",
    stageCount: 2,
    totalSizeMB: 28,
    totalSizeComplete: false,
    stages: [
      { modelId: "org/det", label: "Det", sizeMB: 28 },
      { modelId: "Xenova/opus-mt-fr-en", label: "OPUS-MT fr→en", sizeMB: null },
    ],
    modelIds: ["org/det", "Xenova/opus-mt-fr-en"],
  };
  const partialNull = classifyCacheReadiness(nullUncachedWf, ["org/det"]);
  assert.equal(partialNull.status, "partial");
  assert.equal(partialNull.remainingMB, null);
  assert.equal(partialNull.badgeText, "1 of 2 cached");
  assert.doesNotMatch(partialNull.badgeText, /0\s*MB/i);

  // 6. normalizeCachedModelSet handles non-iterables & strings without throwing
  assert.equal(normalizeCachedModelSet(null).size, 0);
  assert.equal(normalizeCachedModelSet(42).size, 0);
  assert.equal(normalizeCachedModelSet({ a: 1 }).size, 0);
  assert.equal(normalizeCachedModelSet("org/model").size, 0);

  // 7. Dot-segment path traversal rejected on showcase hrefs too
  assert.equal(isSafeShowcaseHref("../showcases/../"), false);
  assert.equal(isSafeShowcaseHref("../showcases/./"), false);
  assert.equal(isSafeShowcaseHref("../showcases/.hidden/"), false);
});
