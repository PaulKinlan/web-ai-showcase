// Browser-free, network-free unit, lifecycle, static-contract, vm.Script show-code,
// and conformance/critique tests for models/redpen-slop-11m/ (dempfi/redpen-slop-11m).

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";

import {
  alignWordPieceTokens,
  applyStyleRewrite,
  ARCHITECTURE_SPEC,
  buildAnnotatedSegments,
  classifySlopSeverity,
  COMBINED_MULTI_SIZE_MB,
  computeDocumentMetrics,
  computeReadabilityStats,
  computeRewriteDelta,
  computeThresholdSweep,
  DEFAULT_THRESHOLD,
  DEVICE,
  DTYPE,
  escapeCsvCell,
  extractSlopSpans,
  formatMultiModelCsv,
  formatSlopCsv,
  formatSlopJson,
  formatSlopMarkdown,
  fuseSlopAndTone,
  HF_ID,
  HF_PIPELINE_TAG,
  ID2LABEL,
  LICENSE,
  MAX_TOKENS,
  ONNX_BYTES,
  ONNX_SIZE_MB,
  OVERVIEW_PRESETS,
  parseBatchInput,
  parseRfc4180Csv,
  PRACTICAL_CORPORA,
  REVISION,
  RUNTIME,
  sanitizeReportText,
  SIZE_MB,
  SLUG,
  splitSentencesWithOffsets,
  STAGE2_MODEL_ID,
  STAGE2_SIZE_MB,
  STYLE_COMPARATOR_PRESETS,
  STYLE_REWRITE_TRANSFORMS,
  TASK,
  THRESHOLD_PRESETS,
  TOKENIZER_CONFIG_BYTES,
  VERIFIED_TOTAL_BYTES,
} from "../models/redpen-slop-11m/redpen-core.mjs";

import {
  isDisposedError,
  RedpenEngine,
  Sst2ToneStageClient,
} from "../models/redpen-slop-11m/redpen.js";

import { computeSuiteHash, validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");
const MODEL_DIR = path.join(ROOT, "models", SLUG);
const ROUTES = [
  "index.html",
  "basics/index.html",
  "practical/index.html",
  "wild/index.html",
  "multi-model/index.html",
];

function createFakeWorker() {
  const listeners = new Map();
  const posted = [];
  let terminated = false;
  return {
    posted,
    get terminated() {
      return terminated;
    },
    addEventListener(type, fn) {
      if (!listeners.has(type)) listeners.set(type, new Set());
      listeners.get(type).add(fn);
    },
    postMessage(msg) {
      if (terminated) throw new Error("Worker already terminated");
      posted.push(msg);
    },
    terminate() {
      terminated = true;
    },
    emit(type, payload) {
      for (const fn of listeners.get(type) || []) {
        fn(type === "message" ? { data: payload } : payload);
      }
    },
  };
}

test("verified model metadata, license, exact byte counts, and benchmarks match HF card", () => {
  assert.equal(SLUG, "redpen-slop-11m");
  assert.equal(HF_ID, "dempfi/redpen-slop-11m");
  assert.equal(REVISION, "6e272b5611be78135b2b932682a4d701eb50eaae");
  assert.equal(TASK, "text-classification");
  assert.equal(HF_PIPELINE_TAG, "token-classification");
  assert.equal(DEVICE, "wasm");
  assert.equal(DTYPE, "fp32");
  assert.equal(RUNTIME, "transformers.js");
  assert.equal(LICENSE, "cc-by-nc-4.0");
  assert.equal(ONNX_BYTES, 44_516_835);
  assert.equal(TOKENIZER_CONFIG_BYTES, 712_487);
  assert.equal(VERIFIED_TOTAL_BYTES, 45_229_322);
  assert.equal(ONNX_SIZE_MB, 44.52);
  assert.equal(SIZE_MB, 45.2);
  assert.equal(MAX_TOKENS, 128);
  assert.equal(DEFAULT_THRESHOLD, 0.7);
  assert.equal(STAGE2_MODEL_ID, "Xenova/distilbert-base-uncased-finetuned-sst-2-english");
  assert.equal(STAGE2_SIZE_MB, 68.3);
  assert.equal(COMBINED_MULTI_SIZE_MB, 113.5);

  assert.equal(ARCHITECTURE_SPEC.numHiddenLayers, 4);
  assert.equal(ARCHITECTURE_SPEC.numAttentionHeads, 4);
  assert.equal(ARCHITECTURE_SPEC.hiddenSize, 256);
  assert.equal(ARCHITECTURE_SPEC.vocabSize, 30_522);
  assert.deepEqual(ID2LABEL, { 0: "clean", 1: "slop" });

  assert.equal(THRESHOLD_PRESETS.length, 5);
  assert.equal(OVERVIEW_PRESETS.length, 5);
  assert.equal(STYLE_COMPARATOR_PRESETS.length, 3);
  assert.equal(PRACTICAL_CORPORA.length, 3);
  assert.equal(STYLE_REWRITE_TRANSFORMS.length, 5);
  assert.equal(classifySlopSeverity(0.995), "strict");
  assert.equal(classifySlopSeverity(0.96), "high");
  assert.equal(classifySlopSeverity(0.75), "default");
  assert.equal(classifySlopSeverity(0.55), "wide");
});

test("sentence splitting, WordPiece alignment, slop span extraction, and threshold sweep stay exact", () => {
  const doc = "Dr. Mara sets the cup down, jaw tight. He sets the cup down and opens the window.";
  const sents = splitSentencesWithOffsets(doc);
  assert.equal(sents.length, 2);
  assert.equal(doc.slice(sents[0].start, sents[0].end), "Dr. Mara sets the cup down, jaw tight.");
  assert.equal(doc.slice(sents[1].start, sents[1].end), "He sets the cup down and opens the window.");

  const rawS0 = [
    { tok: "dr", pSlop: 0.01, l0: 2.4, l1: -2.2 },
    { tok: ".", pSlop: 0.01, l0: 2.1, l1: -2.0 },
    { tok: "mara", pSlop: 0.02, l0: 2.0, l1: -1.9 },
    { tok: "sets", pSlop: 0.05, l0: 1.5, l1: -1.4 },
    { tok: "the", pSlop: 0.03, l0: 1.8, l1: -1.6 },
    { tok: "cup", pSlop: 0.04, l0: 1.7, l1: -1.5 },
    { tok: "down", pSlop: 0.08, l0: 1.2, l1: -1.2 },
    { tok: ",", pSlop: 0.81, l0: -0.6, l1: 0.85 },
    { tok: "jaw", pSlop: 0.94, l0: -1.4, l1: 1.35 },
    { tok: "ti", pSlop: 0.88, l0: -0.9, l1: 1.1 },
    { tok: "##ght", pSlop: 0.96, l0: -1.6, l1: 1.58 },
    { tok: ".", pSlop: 0.05, l0: 1.5, l1: -1.4 },
  ];
  const aligned0 = alignWordPieceTokens(sents[0].text, rawS0, sents[0].start);
  const tightTok = aligned0.find((t) => t.text === "tight");
  assert.ok(tightTok, "subwords ti + ##ght must merge into tight");
  assert.equal(tightTok.pSlop, 0.96);
  assert.equal(tightTok.subtokens.length, 2);

  const aligned1 = alignWordPieceTokens(
    sents[1].text,
    [
      { tok: "he", pSlop: 0.01, l0: 2.3, l1: -2.2 },
      { tok: "sets", pSlop: 0.01, l0: 2.2, l1: -2.1 },
      { tok: "the", pSlop: 0.01, l0: 2.4, l1: -2.3 },
      { tok: "cup", pSlop: 0.01, l0: 2.2, l1: -2.1 },
      { tok: "down", pSlop: 0.01, l0: 2.1, l1: -2.0 },
    ],
    sents[1].start,
  );

  const analyses = [
    { ...sents[0], maxSlopProb: 0.96, tokens: aligned0 },
    { ...sents[1], maxSlopProb: 0.01, tokens: aligned1 },
  ];

  const spans = extractSlopSpans(doc, analyses, 0.7);
  assert.equal(spans.length, 1);
  assert.equal(spans[0].text, ", jaw tight");
  assert.equal(spans[0].severity, "high");

  // Verbatim segment coverage
  const segs = buildAnnotatedSegments(doc, spans);
  assert.equal(segs.map((s) => s.text).join(""), doc);

  const metrics = computeDocumentMetrics(doc, analyses, 0.7);
  assert.equal(metrics.flaggedSentences, 1);
  assert.equal(metrics.totalSentences, 2);
  assert.ok(metrics.humanVoicePct > 50 && metrics.humanVoicePct < 100);

  const sweep = computeThresholdSweep(doc, analyses);
  assert.equal(sweep.length, 5);
  assert.equal(sweep.find((r) => r.threshold === 0.99).spanCount, 0);
  assert.equal(sweep.find((r) => r.threshold === 0.7).spanCount, 1);
});

test("5 adversarial style rewrites and delta computations work deterministically", () => {
  const base =
    "He lets out a breath he didn't know he was holding — a shiver runs down her spine. A smirk plays on his lips, and his voice drops to a whisper.";
  const syn = applyStyleRewrite(base, "synonym-swap");
  assert.match(syn, /tremor/);
  assert.match(syn, /wry grin/);
  assert.match(syn, /low murmur/);

  const md = applyStyleRewrite(base, "markdown-bullets");
  assert.match(md, /^## Scene Beats/m);
  assert.match(md, /^- \*\*Beat 1:\*\*/m);

  const noDash = applyStyleRewrite(base, "em-dash-removal");
  assert.ok(!noDash.includes("—"));

  const passive = applyStyleRewrite(base, "passive-voice");
  assert.match(passive, /is let out by him/i);

  const codeMix = applyStyleRewrite(base, "code-prose-mix");
  assert.match(codeMix, /`render_scene\(\)`/);

  const evaded = computeRewriteDelta(
    { peakSlopProb: 0.99, spanCount: 2, slopDensityPct: 30 },
    { peakSlopProb: 0.35, spanCount: 0, slopDensityPct: 0 },
    0.7,
  );
  assert.equal(evaded.status, "Evaded Threshold");
  assert.equal(evaded.peakDelta, -0.64);
});

test("RFC 4180 CSV/JSONL parsing and OWASP formula-safe MD/CSV/JSON exports neutralize payloads", () => {
  assert.equal(escapeCsvCell("=CMD|' /C calc'!A0"), "'=CMD|' /C calc'!A0");
  assert.equal(escapeCsvCell("  =SUM(A1:A2)"), "'  =SUM(A1:A2)");
  assert.equal(escapeCsvCell("+1+1"), "'+1+1");
  assert.equal(escapeCsvCell("-2+3"), "'-2+3");
  assert.equal(escapeCsvCell("@HYPERLINK(1)"), "'@HYPERLINK(1)");
  assert.equal(sanitizeReportText("=SUM(A1:A2)"), "'=SUM(A1:A2)");

  const csvRaw = PRACTICAL_CORPORA[1].text;
  const rows = parseRfc4180Csv(csvRaw);
  assert.equal(rows.length, 7);
  const parsedCsv = parseBatchInput(csvRaw, "csv");
  assert.equal(parsedCsv.selectedCol, 3);
  assert.equal(parsedCsv.records.length, 6);
  assert.equal(parsedCsv.records[2].id, "SUB-103");

  const parsedJsonl = parseBatchInput(PRACTICAL_CORPORA[2].text, "jsonl");
  assert.equal(parsedJsonl.records.length, 5);

  const sampleRec = [
    {
      id: "SUB-103",
      verdict: "Heavy AI Slop",
      humanVoicePct: 55.0,
      slopDensityPct: 45.0,
      peakSlopProb: 0.996,
      spanCount: 1,
      flaggedSentences: 1,
      totalSentences: 1,
      inferMs: 12,
      nanCount: 0,
      text: "=SUM(A1:A2) Her breath hitches.",
      spans: [{ text: "=Her breath hitches", maxScore: 0.996, severity: "strict" }],
    },
  ];
  const csvOut = formatSlopCsv(sampleRec, { threshold: 0.7 });
  assert.match(csvOut, /'=Her breath hitches/);
  assert.match(csvOut, /'=SUM\(A1:A2\)/);

  const mdOut = formatSlopMarkdown(sampleRec, { threshold: 0.7 });
  assert.match(mdOut, /dempfi\/redpen-slop-11m/);
  assert.match(mdOut, /'=Her breath hitches/);

  const jsonOut = JSON.parse(formatSlopJson(sampleRec, { threshold: 0.7 }));
  assert.equal(jsonOut.model.hfId, HF_ID);
  assert.equal(jsonOut.model.license, "cc-by-nc-4.0");
  assert.equal(jsonOut.documents[0].spans[0].text, "'=Her breath hitches");
});

test("fuseSlopAndTone combines Stage 1 slop spans with Stage 2 SST-2 sentiment & readability", () => {
  const sents = [
    {
      id: "s-0",
      paragraphIndex: 0,
      start: 0,
      end: 50,
      text: "A cold dread settles in the pit of his stomach.",
      maxSlopProb: 0.99,
      tokens: [
        { token: "cold", text: "cold", start: 2, end: 6, localStart: 2, localEnd: 6, pSlop: 0.99 },
        { token: "dread", text: "dread", start: 7, end: 12, localStart: 7, localEnd: 12, pSlop: 0.99 },
      ],
    },
    {
      id: "s-1",
      paragraphIndex: 1,
      start: 51,
      end: 94,
      text: "He sets the cup down and opens the window.",
      maxSlopProb: 0.01,
      tokens: [{ token: "he", text: "He", start: 51, end: 53, localStart: 0, localEnd: 2, pSlop: 0.01 }],
    },
  ];
  const sst2 = [
    {
      sentenceId: "s-0",
      topLabel: "NEGATIVE",
      topScore: 0.992,
      byLabel: { POSITIVE: 0.008, NEGATIVE: 0.992 },
      netPolarity: -0.984,
      entropyBits: 0.06,
      logitMargin: 4.82,
      lowMarginAmbiguous: false,
      nanCount: 0,
    },
    {
      sentenceId: "s-1",
      topLabel: "POSITIVE",
      topScore: 0.62,
      byLabel: { POSITIVE: 0.62, NEGATIVE: 0.38 },
      netPolarity: 0.24,
      entropyBits: 0.95,
      logitMargin: 0.49,
      lowMarginAmbiguous: true,
      nanCount: 0,
    },
  ];

  const fused = fuseSlopAndTone(sents, sst2, 0.7);
  assert.equal(fused[0].diagnosis, "Melodramatic Dread Slop");
  assert.equal(fused[1].diagnosis, "Restrained Neutral Craft");
  assert.ok(computeReadabilityStats(sents[1].text).fleschEase > 60);

  const csv = formatMultiModelCsv(fused, { threshold: 0.7 });
  assert.match(csv, /Melodramatic Dread Slop/);
  assert.match(csv, /Restrained Neutral Craft/);
});

test("RedpenEngine and Sst2ToneStageClient enforce coalesced load, FIFO queue, crash recovery, and clean dispose", async () => {
  const s1Workers = [];
  const engine = new RedpenEngine({
    workerFactory: () => {
      const w = createFakeWorker();
      s1Workers.push(w);
      return w;
    },
  });

  const p1 = engine.load();
  const p2 = engine.load();
  assert.equal(s1Workers.length, 1);
  assert.equal(s1Workers[0].posted.length, 1);
  assert.equal(s1Workers[0].posted[0].type, "load");

  s1Workers[0].emit("message", { type: "ready", device: "wasm", dtype: "fp32", sizeMB: 45.2 });
  const [r1, r2] = await Promise.all([p1, p2]);
  assert.equal(r1.dtype, "fp32");
  assert.equal(r2.sizeMB, 45.2);

  // Strict FIFO serialization
  const a1 = engine.analyze("First sentence.");
  const a2 = engine.analyze("Second sentence.");
  assert.equal(s1Workers[0].posted.length, 2);
  const id1 = s1Workers[0].posted[1].id;
  s1Workers[0].emit("message", { type: "result", id: id1, sentences: [], rawFrames: [], inferMs: 8, nanCount: 0 });
  await a1;
  assert.equal(s1Workers[0].posted.length, 3);
  const id2 = s1Workers[0].posted[2].id;
  s1Workers[0].emit("message", { type: "result", id: id2, sentences: [], rawFrames: [], inferMs: 7, nanCount: 0 });
  await a2;

  // Immediate-reject dispose tagged isDisposed=true
  const a3 = engine.analyze("In flight.");
  engine.dispose("user release");
  await assert.rejects(a3, (err) => isDisposedError(err) === true);
  assert.equal(s1Workers[0].terminated, true);

  // Stage 2 Sst2ToneStageClient crash recovery & independent lifecycle
  const s2Workers = [];
  const s2 = new Sst2ToneStageClient({
    workerFactory: () => {
      const w = createFakeWorker();
      s2Workers.push(w);
      return w;
    },
  });
  const failLoad = s2.load();
  s2Workers[0].emit("error", { message: "boom" });
  await assert.rejects(failLoad, /boom/);
  assert.equal(s2Workers[0].terminated, true);

  const retryLoad = s2.load();
  assert.equal(s2Workers.length, 2);
  s2Workers[1].emit("message", { type: "ready", device: "wasm" });
  await retryLoad;

  const bReq = s2.classifyBatch([{ sentenceId: "s-0", text: "Hello." }]);
  const bid = s2Workers[1].posted[1].id;
  s2Workers[1].emit("message", { type: "batchResult", id: bid, results: [], totalNanCount: 0, ms: 25 });
  const bOut = await bReq;
  assert.equal(bOut.ms, 25);
  s2.dispose();
  assert.equal(s2Workers[1].terminated, true);
});

test("static contracts across all 5 routes, worker, JS, CSS, NON_LITERAL_STAGE_PATTERNS, and vm.Script show-code", () => {
  const css = fs.readFileSync(path.join(MODEL_DIR, "redpen.css"), "utf8");
  assert.doesNotMatch(css, /#[0-9a-fA-F]{3,8}\b/, "redpen.css must contain zero raw hex colors");
  assert.doesNotMatch(css, /999px/, "redpen.css must contain zero 999px pill soup");
  assert.doesNotMatch(css, /border[^;]*dashed/i, "redpen.css must contain zero dashed borders");
  assert.doesNotMatch(css, /var\(--(?:ok|err)\)/, "redpen.css must not use --ok or --err");
  assert.match(
    css,
    /\[hidden\]\s*\{[^}]*display:\s*none\s*!important/i,
    "redpen.css must enforce [hidden] { display: none !important; }",
  );

  const NON_LITERAL_STAGE_PATTERNS = [
    /\bpipeline\s*\(\s*["'`][^"'`]*["'`]\s*,\s*(?!["'`)\s])/g,
    /(?<![\w$-])modelId\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
    /(?<![\w$-])model\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
    /\bfrom_?pretrained\s*\(\s*(?!["'`)\s])/gi,
  ];

  const jsFiles = ["worker.js", "redpen-core.mjs", "redpen.js"];
  for (const rel of [...ROUTES, ...jsFiles]) {
    const raw = fs.readFileSync(path.join(MODEL_DIR, rel), "utf8");
    assert.doesNotMatch(raw, /\.(?:innerHTML|outerHTML)\b|insertAdjacentHTML\b/, `${rel} must not use unsafe HTML APIs`);
    assert.doesNotMatch(raw, /@\d+\.\d+\.\d+/, `${rel} must not contain @version strings or @version: prose punctuation`);
    const noSvg = raw.replace(/<svg[\s\S]*?<\/svg>/gi, "");
    assert.doesNotMatch(noSvg, /#[0-9a-fA-F]{6}\b/, `${rel} must not contain raw 6-digit hex outside SVG`);

    const codeOnly = rel.endsWith(".html")
      ? [...raw.matchAll(/<script\b[^>]*>([\s\S]*?)<\/script>/gi)].map((m) => m[1]).join("\n")
      : raw;
    const scanTarget = codeOnly.replace(/\/\*[\s\S]*?\*\//g, " ").replace(/\/\/[^\n]*/g, " ");
    for (const re of NON_LITERAL_STAGE_PATTERNS) {
      re.lastIndex = 0;
      const hit = re.exec(scanTarget);
      assert.equal(
        hit,
        null,
        `NON_LITERAL_STAGE_PATTERNS hit in ${rel}: ${hit ? scanTarget.slice(hit.index, hit.index + 60) : ""}`,
      );
    }
  }

  let showCodeCount = 0;
  for (const rel of ROUTES) {
    const htmlPath = path.join(MODEL_DIR, rel);
    const html = fs.readFileSync(htmlPath, "utf8");
    assert.match(html, /createModelLoader\(/, `${rel} must adopt createModelLoader`);
    assert.match(html, /"dempfi\/redpen-slop-11m"/, `${rel} must quote literal HF modelId`);
    assert.match(html, /dispose:\s*async/, `${rel} must wire genuine dispose callback`);
    assert.match(html, /lib\/show-code\.js/, `${rel} must load show-code.js`);
    assert.match(html, /<main id="content" tabindex="-1">/, `${rel} must expose skip target`);
    assert.match(html, /role="status"[^>]*aria-live="polite"/, `${rel} must expose live status region`);

    for (
      const m of html.matchAll(
        /<details[^>]*class="show-code"[^>]*data-src="([^"]+)"[^>]*data-lines="(\d+)-(\d+)"/g,
      )
    ) {
      const [, srcRel, startStr, endStr] = m;
      const start = Number(startStr);
      const end = Number(endStr);
      const targetPath = path.resolve(path.dirname(htmlPath), srcRel);
      const lines = fs.readFileSync(targetPath, "utf8").split("\n");
      assert.ok(start >= 1 && end <= lines.length && start < end, `${rel} invalid show-code range ${start}-${end}`);
      const slice = lines.slice(start - 1, end).join("\n");
      assert.doesNotThrow(() => new vm.Script(slice), `${rel} show-code ${srcRel}:${start}-${end} must parse in vm.Script`);
      showCodeCount += 1;
    }
  }
  assert.equal(showCodeCount, 7, "expected 7 vm.Script-valid show-code slices across all 5 routes");

  // Overview At-a-glance checks
  const ovHtml = fs.readFileSync(path.join(MODEL_DIR, "index.html"), "utf8");
  assert.match(ovHtml, /dempfi\/redpen-slop-11m/);
  assert.match(ovHtml, /text-classification/);
  assert.match(ovHtml, /fp32/);
  assert.match(ovHtml, /CC-BY-NC-4\.0/);

  // Multi-model Pack Bar & Stage 2 checks
  const mmHtml = fs.readFileSync(path.join(MODEL_DIR, "multi-model/index.html"), "utf8");
  const packIdx = mmHtml.indexOf("<div data-model-pack></div>");
  const cardsIdx = mmHtml.indexOf('class="stage-cards"');
  assert.ok(packIdx > 0 && cardsIdx > packIdx, "multi-model/ must place <div data-model-pack></div> before .stage-cards");
  assert.match(mmHtml, /tuckIndividual:\s*true/, "multi-model/ must pass tuckIndividual: true");
  assert.match(mmHtml, /"Xenova\/distilbert-base-uncased-finetuned-sst-2-english"/, "multi-model/ must quote Stage 2 literal modelId");

  // Worker checks
  const workerSrc = fs.readFileSync(path.join(MODEL_DIR, "worker.js"), "utf8");
  assert.match(workerSrc, /from "\.\.\/\.\.\/lib\/webai\.js"/, "worker.js must use shared Transformers.js pin");
  assert.match(workerSrc, /from_pretrained\("dempfi\/redpen-slop-11m"/, "worker.js must pass literal model ID");
  assert.match(workerSrc, /mdl\.dispose\?\.\(\)|typeof mdl\.dispose === "function"/, "worker.js must genuinely dispose session");
});

test("conformance.json validateSuite/suiteHash and _questions.json validateCritique pass with zero errors", () => {
  const confPath = path.join(MODEL_DIR, "conformance.json");
  assert.ok(fs.existsSync(confPath), "conformance.json must exist");
  const conf = JSON.parse(fs.readFileSync(confPath, "utf8"));
  assert.equal(conf.id, SLUG);
  assert.equal(conf.identity.hfId, HF_ID);
  assert.equal(conf.identity.task, TASK);
  assert.equal(conf.identity.backend, DEVICE);
  assert.equal(conf.suiteHash, computeSuiteHash(conf.assertions));
  assert.deepEqual(validateSuite(conf), [], "validateSuite must return []");

  const qPath = path.join(MODEL_DIR, "_questions.json");
  assert.ok(fs.existsSync(qPath), "_questions.json must exist");
  const critique = JSON.parse(fs.readFileSync(qPath, "utf8"));
  assert.deepEqual(validateCritique(critique), [], "validateCritique must return []");
});
