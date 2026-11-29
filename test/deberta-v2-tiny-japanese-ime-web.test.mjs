// Unit, Intl.Segmenter("ja") wakati-gaki, SentencePiece 32K chips, distribution
// entropy & nanCount, finite IME candidate scoring, RFC 4180 ragged CSV + auto-column
// picker, OWASP formula-safe CSV/Markdown/JSON exports, Japanese perturbations,
// Stage 2 Multilingual E5-Small cosine reranking, mocked worker FIFO/dispose/identity
// lifecycle, NON_LITERAL_STAGE_PATTERNS, Show-the-code vm.Script balance, calm UI
// invariants, and validateCritique tests for models/deberta-v2-tiny-japanese-ime-web/.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";
import { fileURLToPath } from "node:url";

import {
  analyzeWakatiDelta,
  applyFillMaskSlot,
  applyFillMaskSlots,
  applyWildPerturbation,
  ARCHITECTURE_STAGES,
  BASICS_HOMOPHONE_PROBES,
  BASICS_WAKATI_PRESETS,
  buildSubwordChips,
  classifySemanticAlignment,
  COMBINED_SIZE_MB,
  computeDistributionMetrics,
  cosineSimilarity,
  countMaskTokens,
  csvCell,
  formatBatchMarkdownReport,
  formatExportCsv,
  formatExportJson,
  formatSentencePieceDisplay,
  HIDDEN_SIZE,
  inspectCsvTable,
  INTERMEDIATE_SIZE,
  MASK_TOKEN,
  MASK_TOKEN_ID,
  MAX_SEQ_LEN,
  MODEL_LICENSE,
  MULTI_MODEL_PRESETS,
  normalizeCsvRow,
  normalizeFiniteCandidateScores,
  NUM_HEADS,
  NUM_LAYERS,
  ONNX_MODEL_ID,
  ONNX_SIZE_BYTES,
  OVERVIEW_PRESETS,
  parseBatchInput,
  parseCandidateList,
  parseCsvRows,
  PIPELINE_TASK,
  PRACTICAL_PRESETS,
  rankClozeSemanticQuality,
  RUNTIME_PIN,
  segmentJapaneseWakati,
  STAGE2_DIM,
  STAGE2_DTYPE,
  STAGE2_LICENSE,
  STAGE2_MODEL_ID,
  STAGE2_SIZE_MB,
  STAGE2_UPSTREAM_ID,
  summarizeBatchResults,
  TOKENIZER_SIZE_BYTES,
  TOTAL_SIZE_BYTES,
  unsegmentJapanese,
  UPSTREAM_MODEL_ID,
  validateClozeText,
  VOCAB_SIZE,
  WASM_DTYPE,
  WASM_SIZE_MB,
  WILD_PERTURBATION_MODES,
  WILD_STRESS_GROUPS,
} from "../models/deberta-v2-tiny-japanese-ime-web/deberta-ja-core.mjs";
import {
  DebertaJaEngine,
  isDisposedError,
  MultilingualE5Client,
} from "../models/deberta-v2-tiny-japanese-ime-web/deberta-ja-client.js";
import { validateCritique } from "../scripts/conformance-lib.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..");
const MODEL_DIR = path.join(ROOT, "models", "deberta-v2-tiny-japanese-ime-web");

// Exact NON_LITERAL_STAGE_PATTERNS from scripts/check-portfolio-acceptance.mjs
const NON_LITERAL_STAGE_PATTERNS = [
  /\bpipeline\s*\(\s*["'`][^"'`]*["'`]\s*,\s*(?!["'`)\s])/g,
  /(?<![\w$-])modelId\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
  /(?<![\w$-])model\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
  /\bfrom_?pretrained\s*\(\s*(?!["'`)\s])/gi,
];

// ── 1. Grounded Model Metadata & ?blobs=true Artifact Sizes ──────────────────

test("model metadata and ?blobs=true sizes match limoXD/deberta-v2-tiny-japanese-ime-web", () => {
  assert.equal(UPSTREAM_MODEL_ID, "ku-nlp/deberta-v2-tiny-japanese");
  assert.equal(ONNX_MODEL_ID, "limoXD/deberta-v2-tiny-japanese-ime-web");
  assert.equal(MODEL_LICENSE, "CC BY-SA 4.0");
  assert.equal(PIPELINE_TASK, "fill-mask");
  assert.equal(RUNTIME_PIN, "4.3.0");
  assert.equal(WASM_DTYPE, "q8");
  assert.equal(ONNX_SIZE_BYTES, 15_601_952);
  assert.equal(TOKENIZER_SIZE_BYTES, 2_407_023);
  assert.equal(TOTAL_SIZE_BYTES, 18_013_109);
  assert.equal(WASM_SIZE_MB, 18.01);
  assert.equal(NUM_LAYERS, 3);
  assert.equal(HIDDEN_SIZE, 192);
  assert.equal(NUM_HEADS, 3);
  assert.equal(INTERMEDIATE_SIZE, 768);
  assert.equal(VOCAB_SIZE, 32_000);
  assert.equal(MAX_SEQ_LEN, 512);
  assert.equal(MASK_TOKEN, "[MASK]");
  assert.equal(MASK_TOKEN_ID, 4);
  assert.equal(STAGE2_UPSTREAM_ID, "intfloat/multilingual-e5-small");
  assert.equal(STAGE2_MODEL_ID, "Xenova/multilingual-e5-small");
  assert.equal(STAGE2_LICENSE, "MIT");
  assert.equal(STAGE2_DTYPE, "q8");
  assert.equal(STAGE2_SIZE_MB, 118);
  assert.equal(STAGE2_DIM, 384);
  assert.equal(COMBINED_SIZE_MB, 136.01);
  assert.equal(ARCHITECTURE_STAGES.length, 4);
  assert.equal(OVERVIEW_PRESETS.length, 6);
  assert.equal(BASICS_WAKATI_PRESETS.length, 4);
  assert.equal(BASICS_HOMOPHONE_PROBES.length, 4);
  assert.equal(PRACTICAL_PRESETS.length, 3);
  assert.equal(WILD_STRESS_GROUPS.length, 4);
  assert.equal(WILD_PERTURBATION_MODES.length, 5);
  assert.equal(MULTI_MODEL_PRESETS.length, 5);
});

// ── 2. Intl.Segmenter("ja") Wakati-gaki & Unsegmentation ─────────────────────

test("segmentJapaneseWakati preserves [MASK] intact and inserts wakati-gaki spaces", () => {
  const kyoto = segmentJapaneseWakati("京都大学で自然言語処理を[MASK]する。", { enabled: true });
  assert.equal(kyoto.usedSegmenter, true);
  assert.equal(kyoto.changed, true);
  assert.ok(kyoto.segmented.includes("[MASK]"));
  assert.equal(countMaskTokens(kyoto.segmented), 1);
  assert.ok(kyoto.segmented.includes("京都"));
  assert.ok(kyoto.segmented.includes("大学"));
  assert.ok(kyoto.segmented.includes(" "));

  const weather = segmentJapaneseWakati("今日は天気が[MASK]ですね。", { enabled: true });
  assert.equal(countMaskTokens(weather.segmented), 1);
  assert.ok(weather.segmented.includes("天気"));

  const multi = segmentJapaneseWakati("今日は[MASK]が良くて気分も[MASK]です。", { enabled: true });
  assert.equal(countMaskTokens(multi.segmented), 2);
  assert.ok(multi.segmented.includes("[MASK]"));

  const raw = segmentJapaneseWakati("京都大学で自然言語処理を[MASK]する。", { enabled: false });
  assert.equal(raw.usedSegmenter, false);
  assert.equal(raw.segmented, "京都大学で自然言語処理を[MASK]する。");

  const empty = segmentJapaneseWakati("   ", { enabled: true });
  assert.equal(empty.segmented, "");
  assert.equal(empty.segmentCount, 0);

  assert.equal(
    unsegmentJapanese("京都 大学 で 自然 言語 処理 を 専攻 する 。"),
    "京都大学で自然言語処理を専攻する。",
  );
  assert.equal(
    unsegmentJapanese("WebAssembly を 使う Hello World"),
    "WebAssemblyを使うHello World",
  );
});

// ── 3. Mask Validation, SentencePiece Chips & Distribution Metrics ───────────

test("mask validation, SentencePiece chips, distribution metrics, and IME candidate normalization work", () => {
  assert.equal(countMaskTokens("今日は天気が[MASK]ですね。"), 1);
  assert.equal(countMaskTokens("今日は[MASK]が良くて[MASK]です。"), 2);
  assert.equal(validateClozeText("").ok, false);
  assert.equal(validateClozeText("マスクなし").ok, false);
  assert.equal(validateClozeText("二つ[MASK]と[MASK]", { requireSingle: true }).ok, false);
  assert.equal(validateClozeText("二つ[MASK]と[MASK]", { requireSingle: false }).ok, true);
  assert.equal(validateClozeText("一つ[MASK]だけ", { requireSingle: true }).ok, true);

  assert.equal(applyFillMaskSlot("天気 が [MASK] です", "いい"), "天気 が いい です");
  assert.equal(applyFillMaskSlots("[MASK] と [MASK]", ["東京", "京都"]), "東京 と 京都");

  const wordTok = formatSentencePieceDisplay("専攻", "\u2581専攻");
  assert.equal(wordTok.display, "専攻");
  assert.equal(wordTok.isWordStart, true);
  assert.equal(wordTok.isSpecial, false);

  const maskTok = formatSentencePieceDisplay("[MASK]", "[MASK]");
  assert.equal(maskTok.isMask, true);
  assert.equal(maskTok.isSpecial, true);

  const chips = buildSubwordChips([
    { id: 1, piece: "[CLS]" },
    { id: 100, piece: "\u2581京都" },
    { id: 4, piece: "[MASK]" },
    { id: 55, piece: "する" },
    { id: 2, piece: "[SEP]" },
  ]);
  assert.equal(chips[0].isSpecial, true);
  assert.equal(chips[1].isWordStart, true);
  assert.equal(chips[2].isMask, true);
  assert.equal(chips[3].isContinuation, true);

  const metrics = computeDistributionMetrics(
    [
      { token: 12, token_str: "いい", rawPiece: "\u2581いい", prob: 0.4, rawLogit: 8.5 },
      { token: 15, token_str: "良い", rawPiece: "\u2581良い", prob: 0.2, rawLogit: 7.8 },
    ],
    4.12,
  );
  assert.equal(metrics.topToken, "いい");
  assert.equal(metrics.topProb, 0.4);
  assert.equal(metrics.entropyBits, 4.12);
  assert.ok(Math.abs(metrics.topkMass - 0.6) < 1e-9);
  assert.equal(metrics.nanCount, 0);

  const badMetrics = computeDistributionMetrics([
    { token: 1, token_str: "x", prob: Number.NaN, rawLogit: Number.NaN },
  ]);
  assert.equal(badMetrics.nanCount, 2);

  const ime = normalizeFiniteCandidateScores([
    { text: "汽車", tokenId: 20, rawPiece: "\u2581汽車", rawLogit: 2.0, vocabProb: 0.001 },
    { text: "記者", tokenId: 10, rawPiece: "\u2581記者", rawLogit: 7.0, vocabProb: 0.25 },
    { text: "OOV", tokenId: null, rawPiece: "", rawLogit: null, vocabProb: null },
  ]);
  assert.equal(ime[0].text, "記者");
  assert.equal(ime[0].rank, 1);
  assert.ok(ime[0].relativeProb > 0.99);
  assert.equal(ime[2].foundInVocab, false);

  assert.deepEqual(parseCandidateList("記者、汽車, 貴社，記者"), ["記者", "汽車", "貴社"]);
});

// ── 4. Wakati Delta, Perturbations, Ragged CSV & OWASP Formula-Safe Exports ──

test("wakati delta, wild perturbations, ragged CSV, and OWASP formula-safe exports work", () => {
  const delta = analyzeWakatiDelta(
    { topToken: "研究", topProb: 0.1, entropyBits: 6.2, tokenCount: 11, nanCount: 0 },
    { topToken: "専攻", topProb: 0.15, entropyBits: 5.1, tokenCount: 13, nanCount: 0 },
  );
  assert.equal(delta.topChanged, true);
  assert.ok(Math.abs(delta.probDeltaPts - 5.0) < 1e-6);
  assert.ok(Math.abs(delta.entropyDeltaBits - (-1.1)) < 1e-6);
  assert.equal(delta.tokenDelta, 2);

  assert.equal(applyWildPerturbation("京都 大学 で [MASK] する 。", "strip-spaces"), "京都大学で[MASK]する。");
  assert.equal(applyWildPerturbation("明日[MASK]?", "fullwidth-punct"), "明日[MASK]？");
  assert.equal(applyWildPerturbation("京都[MASK]。", "drop-period"), "京都[MASK]");
  assert.ok(applyWildPerturbation("京都[MASK]。", "inject-emoji").startsWith("✨ "));

  const raggedCsv = [
    "id,masked_ja,notes",
    "1,\"今日は[MASK]です。\"",
    "2,\"東京で[MASK]を食べた。\",ok,extra",
  ].join("\n");
  const rows = parseCsvRows(raggedCsv);
  assert.equal(rows.length, 3);
  assert.deepEqual(normalizeCsvRow(["a"], 3), ["a", "", ""]);
  const tbl = inspectCsvTable(raggedCsv);
  assert.equal(tbl.recommendedCol, 1);
  assert.equal(tbl.raggedRows, 2);

  const parsedCsv = parseBatchInput(raggedCsv, { format: "csv" });
  assert.equal(parsedCsv.error, null);
  assert.equal(parsedCsv.items.length, 2);
  assert.equal(parsedCsv.items[0].text, "今日は[MASK]です。");

  const parsedJson = parseBatchInput(JSON.stringify([{ id: "a", text: "東京[MASK]。" }]), { format: "json" });
  assert.equal(parsedJson.error, null);
  assert.equal(parsedJson.items.length, 1);

  assert.equal(parseBatchInput("{bad json", { format: "json" }).error?.startsWith("Invalid JSON"), true);

  // OWASP formula neutralization
  assert.equal(csvCell("=CMD|' /C calc'!A0"), "'=CMD|' /C calc'!A0");
  assert.equal(csvCell("  +1+1"), "'  +1+1");
  assert.equal(csvCell("-SUM(A1:A2)"), "'-SUM(A1:A2)");
  assert.equal(csvCell("@risk"), "'@risk");
  assert.equal(csvCell("normal,text"), '"normal,text"');

  const emptyCsv = formatExportCsv(["a", "b"], []);
  assert.equal(emptyCsv, "a,b\r\n");

  const summary = summarizeBatchResults([
    { index: 1, source: "s1", status: "filled", topToken: "いい", topProb: 0.4, entropyBits: 3.5, ms: 40, nanCount: 0, naturalCompleted: "天気いい" },
    { index: 2, source: "s2", status: "skipped", topToken: "–", topProb: 0, entropyBits: 0, ms: 0, nanCount: 0, naturalCompleted: "なし" },
  ]);
  assert.equal(summary.filledCount, 1);
  assert.equal(summary.skippedCount, 1);
  const md = formatBatchMarkdownReport(summary, [
    { index: 1, source: "s1", status: "filled", topToken: "いい", topProb: 0.4, entropyBits: 3.5, naturalCompleted: "天気いい" },
  ]);
  assert.ok(md.includes(UPSTREAM_MODEL_ID));
  assert.ok(md.includes("天気いい"));
  assert.ok(formatExportJson({ ok: true }).endsWith("\n"));
});

// ── 5. Stage 2 Cosine Similarity & Semantic Reranking ────────────────────────

test("Stage 2 cosine similarity and rankClozeSemanticQuality rerank candidates honestly", () => {
  assert.ok(Math.abs(cosineSimilarity([1, 0], [1, 0]) - 1) < 1e-9);
  assert.ok(Math.abs(cosineSimilarity([1, 0], [0, 1])) < 1e-9);
  assert.equal(Number.isNaN(cosineSimilarity([Number.NaN, 1], [1, 0])), true);
  assert.equal(classifySemanticAlignment(0.9).label, "Strong match");
  assert.equal(classifySemanticAlignment(0.8).label, "Plausible");
  assert.equal(classifySemanticAlignment(0.72).label, "Loose fit");
  assert.equal(classifySemanticAlignment(0.5).label, "Semantic drift");

  const ranked = rankClozeSemanticQuality(
    [
      { token_str: "もの", prob: 0.3, naturalSentence: "東京で美味しいものを食べました。" },
      { token_str: "ラーメン", prob: 0.12, naturalSentence: "東京で美味しいラーメンを食べました。" },
    ],
    [0.79, 0.91],
  );
  assert.equal(ranked[0].token_str, "ラーメン");
  assert.equal(ranked[0].s1Rank, 2);
  assert.equal(ranked[0].s2Rank, 1);
  assert.equal(ranked[0].rankDelta, 1);
  assert.equal(ranked[1].token_str, "もの");
  assert.equal(ranked[1].rankDelta, -1);
});

// ── 6. Mocked Worker FIFO, Identity Guard, Fatal Teardown & Dispose ──────────

function createMockWorkerClass() {
  const instances = [];
  class MockWorker {
    constructor(url) {
      this.url = url;
      this.posted = [];
      this.terminated = false;
      this.listeners = new Map();
      instances.push(this);
    }
    addEventListener(type, fn) {
      if (!this.listeners.has(type)) this.listeners.set(type, []);
      this.listeners.get(type).push(fn);
    }
    postMessage(msg) {
      this.posted.push(msg);
    }
    terminate() {
      this.terminated = true;
    }
    emit(type, payload) {
      for (const fn of this.listeners.get(type) || []) fn(payload);
    }
  }
  return { MockWorker, instances };
}

test("DebertaJaEngine enforces coalesced load, strict FIFO queue, worker identity, and isDisposed", async () => {
  const { MockWorker, instances } = createMockWorkerClass();
  const engine = new DebertaJaEngine({ workerFactory: (url) => new MockWorker(url) });

  const p1 = engine.load();
  const p2 = engine.load();
  assert.equal(instances.length, 1);
  const w1 = instances[0];
  assert.equal(w1.posted.filter((m) => m.type === "load").length, 1);

  w1.emit("message", { data: { type: "ready", device: "wasm", dtype: "q8", sizeMB: 18.01 } });
  const [info1, info2] = await Promise.all([p1, p2]);
  assert.equal(info1.sizeMB, 18.01);
  assert.equal(info2.device, "wasm");

  // Strict FIFO: second fill stays queued until first resolves.
  const f1 = engine.fill("京都[MASK]。", { topk: 5 });
  const f2 = engine.fill("天気[MASK]。", { topk: 5 });
  const fillMsgs1 = w1.posted.filter((m) => m.type === "fill");
  assert.equal(fillMsgs1.length, 1);

  w1.emit("message", { data: { type: "result", id: fillMsgs1[0].id, topToken: "専攻" } });
  const r1 = await f1;
  assert.equal(r1.topToken, "専攻");

  const fillMsgs2 = w1.posted.filter((m) => m.type === "fill");
  assert.equal(fillMsgs2.length, 2);

  // Dispose immediately rejects in-flight promise with err.isDisposed === true
  engine.dispose("user release");
  assert.equal(w1.terminated, true);
  await assert.rejects(f2, (err) => isDisposedError(err));

  // Late message from terminated worker is ignored cleanly
  w1.emit("message", { data: { type: "ready", device: "wasm" } });
  assert.equal(engine.ready, false);

  // Fatal worker error triggers teardown and allows fresh retry
  const retryP = engine.load();
  assert.equal(instances.length, 2);
  instances[1].emit("error", { message: "boom" });
  await assert.rejects(retryP, /boom/);
  assert.equal(instances[1].terminated, true);
});

test("MultilingualE5Client enforces coalesced load, FIFO queue, and isDisposed", async () => {
  const { MockWorker, instances } = createMockWorkerClass();
  const client = new MultilingualE5Client({ workerFactory: (url) => new MockWorker(url) });

  const lp = client.load();
  const w1 = instances[0];
  w1.emit("message", { data: { type: "ready", device: "wasm", dtype: "q8", sizeMB: 118, dim: 384 } });
  const info = await lp;
  assert.equal(info.dim, 384);

  const s1 = client.score("ref", ["cand1"]);
  const s2 = client.score("ref", ["cand2"]);
  const msgs = w1.posted.filter((m) => m.type === "score");
  assert.equal(msgs.length, 1);

  w1.emit("message", { data: { type: "scored", id: msgs[0].id, cosines: [0.91], dim: 384, nanCount: 0, ms: 12 } });
  const r1 = await s1;
  assert.deepEqual(r1.cosines, [0.91]);

  client.dispose("stage2 release");
  await assert.rejects(s2, (err) => isDisposedError(err));
});

// ── 7. Static Contracts, Calm UI, Local 4.3.0 Pin, Show-the-Code & Critique ──

test("all 5 routes, workers, CSS, Show-the-code bounds, NON_LITERAL_STAGE_PATTERNS, and critique pass", () => {
  const htmlRelPaths = [
    "index.html",
    "basics/index.html",
    "practical/index.html",
    "wild/index.html",
    "multi-model/index.html",
  ];
  const jsRelPaths = ["worker.js", "e5-worker.js", "deberta-ja-core.mjs", "deberta-ja-client.js"];

  // 1. Worker runtime pin hygiene: local 4.3.0 ONLY in worker.js; e5-worker.js uses shared ../../lib/webai.js
  const workerSrc = fs.readFileSync(path.join(MODEL_DIR, "worker.js"), "utf8");
  assert.ok(
    workerSrc.includes('const TRANSFORMERS_URL = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.0";'),
    "worker.js must locally pin @huggingface/transformers@4.3.0",
  );
  assert.ok(
    workerSrc.includes('"limoXD/deberta-v2-tiny-japanese-ime-web"'),
    "worker.js must use literal quoted model ID",
  );

  const e5WorkerSrc = fs.readFileSync(path.join(MODEL_DIR, "e5-worker.js"), "utf8");
  assert.ok(
    e5WorkerSrc.includes('import { TRANSFORMERS_URL } from "../../lib/webai.js";'),
    "e5-worker.js must use shared ../../lib/webai.js pin",
  );
  assert.equal(
    /@huggingface\/transformers@/.test(e5WorkerSrc),
    false,
    "e5-worker.js must NOT carry a hardcoded transformers CDN pin",
  );

  // 2. CSS calm UI invariants: zero raw hex, zero --ok/--err, zero dashed borders, explicit [hidden]
  const cssSrc = fs.readFileSync(path.join(MODEL_DIR, "deberta-ja.css"), "utf8");
  const cssCodeOnly = cssSrc.replace(/\/\*[\s\S]*?\*\//g, "");
  assert.equal(/#[0-9a-fA-F]{3,8}\b/.test(cssCodeOnly), false, "deberta-ja.css must have zero raw hex colors");
  assert.equal(/var\(--(?:ok|err)\b/.test(cssCodeOnly), false, "deberta-ja.css must not use --ok/--err tokens");
  assert.equal(/\bdashed\b/i.test(cssCodeOnly), false, "deberta-ja.css must have zero dashed borders");
  assert.ok(cssCodeOnly.includes("[hidden]") && cssCodeOnly.includes("display: none !important"), "deberta-ja.css must enforce [hidden]");

  // 3. Zero .innerHTML across JS and HTML + NON_LITERAL_STAGE_PATTERNS = 0
  for (const rel of [...htmlRelPaths, ...jsRelPaths]) {
    const abs = path.join(MODEL_DIR, rel);
    assert.ok(fs.existsSync(abs), `Missing expected file: ${rel}`);
    const src = fs.readFileSync(abs, "utf8");
    assert.equal(/\.\s*(?:innerHTML|outerHTML)\s*=|insertAdjacentHTML\s*\(/.test(src), false, `Disallowed HTML sink in ${rel}`);

    // Scan script content for NON_LITERAL_STAGE_PATTERNS
    const scriptChunks = rel.endsWith(".html")
      ? [...src.matchAll(/<script[^>]*>([\s\S]*?)<\/script>/gi)].map((m) => m[1])
      : [src];
    for (const chunk of scriptChunks) {
      for (const re of NON_LITERAL_STAGE_PATTERNS) {
        re.lastIndex = 0;
        const hit = re.exec(chunk);
        assert.equal(hit, null, `NON_LITERAL_STAGE_PATTERNS hit in ${rel}: ${hit?.[0]}`);
      }
    }
  }

  // 4. Multi-model pack contract: <div data-model-pack></div> before .stage-cards + tuckIndividual: true
  const mmHtml = fs.readFileSync(path.join(MODEL_DIR, "multi-model/index.html"), "utf8");
  const packIdx = mmHtml.indexOf("<div data-model-pack></div>");
  const stageIdx = mmHtml.indexOf('<div class="stage-cards">');
  assert.ok(packIdx > 0 && stageIdx > packIdx, "multi-model must place <div data-model-pack></div> before .stage-cards");
  assert.ok(mmHtml.includes("tuckIndividual: true"), "multi-model must enable tuckIndividual: true");
  assert.ok(mmHtml.includes("group: false"), "multi-model stage loaders must set group: false");

  // 5. Show-the-code data-lines exist & parse cleanly via vm.Script
  for (const rel of htmlRelPaths) {
    const abs = path.join(MODEL_DIR, rel);
    const html = fs.readFileSync(abs, "utf8");
    const matches = [...html.matchAll(/data-src="([^"]+)"\s+data-lines="(\d+)-(\d+)"/g)];
    assert.ok(matches.length >= 2, `${rel} should expose at least 2 Show the code blocks`);
    for (const [, srcRel, startStr, endStr] of matches) {
      const target = path.resolve(path.dirname(abs), srcRel);
      assert.ok(fs.existsSync(target), `Show-the-code target missing: ${srcRel} from ${rel}`);
      const lines = fs.readFileSync(target, "utf8").split("\n");
      const start = Number(startStr);
      const end = Number(endStr);
      assert.ok(start >= 1 && end <= lines.length && end >= start, `Out-of-bounds data-lines ${start}-${end} in ${rel}`);
      const snippet = lines.slice(start - 1, end).join("\n").replace(/^\s*export\s+/gm, "");
      assert.doesNotThrow(() => new vm.Script(snippet), `Unbalanced Show-the-code snippet ${srcRel}:${start}-${end} in ${rel}`);
    }
  }

  // 6. _questions.json passes validateCritique with []
  const critiquePath = path.join(MODEL_DIR, "_questions.json");
  const critique = JSON.parse(fs.readFileSync(critiquePath, "utf8"));
  assert.deepEqual(validateCritique(critique), []);
});
