// Unit, retrieval, MMR, Recall/MRR, PCA, lifecycle/FIFO, canvas-layout, NON_LITERAL_STAGE_PATTERNS,
// pin-hygiene, Show-the-code boundary, and static-contract tests for models/snowflake-arctic-embed-xs/.
// Browser-free, network-free.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  ABLATION_PRESETS,
  ARCHITECTURE,
  computeAblationMargin,
  computeRankShifts,
  cosineMatrix,
  cosineSimilarity,
  countNonFinite,
  EMBEDDING_DIM,
  escapeCsvCell,
  evaluateBatchRecall,
  fitPca2D,
  formatExportCsv,
  formatExportJson,
  formatQuery,
  l2Norm,
  l2Normalize,
  LICENSE,
  MAX_CONTEXT_TOKENS,
  MTEB_RETRIEVAL_NDCG10,
  MULTIMODEL_PRESETS,
  ONNX_REPO,
  OVERVIEW_PRESETS,
  PARAMS_MILLIONS,
  parseCorpusText,
  POOLING,
  PRACTICAL_PRESET,
  projectPca2D,
  QUERY_PREFIX,
  rankByMMR,
  rankByQuery,
  RERANK_MODEL,
  RERANK_SIZE_MB,
  summarizeVector,
  TASK,
  UPSTREAM_MODEL,
  WASM_DTYPE,
  WASM_SIZE_MB,
  WILD_CONSTELLATION,
  WILD_QUERY_CHIPS,
} from "../models/snowflake-arctic-embed-xs/arctic-core.mjs";
import {
  ArcticEngine,
  computeLabelBoxes,
  drawSparklineAxisLegend,
  isDisposedError,
  RerankStageClient,
  truncateTextToFit,
} from "../models/snowflake-arctic-embed-xs/arctic.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");
const MODEL_DIR = path.join(ROOT, "models/snowflake-arctic-embed-xs");

// Exact NON_LITERAL_STAGE_PATTERNS from scripts/check-portfolio-acceptance.mjs
const NON_LITERAL_STAGE_PATTERNS = [
  /\bpipeline\s*\(\s*["'`][^"'`]*["'`]\s*,\s*(?!["'`)\s])/g,
  /(?<![\w$-])modelId\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
  /(?<![\w$-])model\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
  /\bfrom_?pretrained\s*\(\s*(?!["'`)\s])/gi,
];

test("vector math, prefix formatting, countNonFinite, and summarizeVector are numerically exact", () => {
  assert.equal(
    formatQuery("What is CLS pooling?", true),
    "Represent this sentence for searching relevant passages: What is CLS pooling?",
  );
  assert.equal(
    formatQuery("Represent this sentence for searching relevant passages: already prefixed", true),
    "Represent this sentence for searching relevant passages: already prefixed",
  );
  assert.equal(formatQuery("What is CLS pooling?", false), "What is CLS pooling?");

  assert.ok(Math.abs(l2Norm([3, 4]) - 5) < 1e-12);
  const { vector, norm } = l2Normalize([3, 4]);
  assert.ok(Math.abs(norm - 5) < 1e-12);
  assert.ok(Math.abs(vector[0] - 0.6) < 1e-6);
  assert.ok(Math.abs(vector[1] - 0.8) < 1e-6);
  assert.ok(Math.abs(l2Norm(vector) - 1) < 1e-6);

  const zero = l2Normalize([0, 0, 0]);
  assert.equal(zero.norm, 0);
  assert.deepEqual(Array.from(zero.vector), [0, 0, 0]);

  assert.equal(countNonFinite([[1, 2], [3, 4]]), 0);
  assert.equal(countNonFinite([[1, NaN], [Infinity, 0]]), 2);

  assert.ok(Math.abs(cosineSimilarity([1, 0], [1, 0]) - 1) < 1e-12);
  assert.ok(Math.abs(cosineSimilarity([1, 0], [0, 1])) < 1e-12);
  assert.ok(Math.abs(cosineSimilarity([1, 0], [-1, 0]) + 1) < 1e-12);

  const mat = cosineMatrix([[1, 0], [0, 1], [1, 1]]);
  assert.equal(mat.length, 3);
  assert.equal(mat[0][0], 1);
  assert.ok(Math.abs(mat[0][2] - Math.SQRT1_2) < 1e-12);
  assert.equal(mat[0][2], mat[2][0]);

  const stats = summarizeVector([0.6, -0.8, 0.001, 0]);
  assert.equal(stats.dim, 4);
  assert.equal(stats.topDims[0].index, 1);
  assert.equal(stats.nearZeroPct, 50);
});

test("computeAblationMargin handles 2-passage edge case safely and computes exact margins", () => {
  const q = [1, 0, 0];
  // 2-passage edge case: relIndices defaults to [0]
  const m2 = computeAblationMargin(q, [[0.9, 0.435, 0], [0, 1, 0]]);
  assert.deepEqual(m2.relIndices, [0]);
  assert.equal(m2.topHitRelevant, true);
  assert.ok(m2.margin > 0.8);

  // >=3 passages: relIndices defaults to [0, 1]
  const m4 = computeAblationMargin(q, [[1, 0, 0], [0.8, 0.6, 0], [0, 1, 0], [0, 0, 1]]);
  assert.deepEqual(m4.relIndices, [0, 1]);
  assert.ok(Math.abs(m4.meanRel - 0.9) < 1e-6);
  assert.ok(Math.abs(m4.meanNonRel - 0) < 1e-6);
  assert.ok(Math.abs(m4.margin - 0.9) < 1e-6);
});

test("rankByMMR diversifies near-duplicates while evaluateBatchRecall and computeRankShifts score accurately", () => {
  const q = [1, 0, 0];
  const docs = [{ id: "D1" }, { id: "D2" }, { id: "D3" }];
  // D1 and D2 are identical top matches; D3 is slightly less similar to q but orthogonal to D1
  const vecs = [
    [0.98, 0.199, 0],
    [0.97, 0.243, 0],
    [0.75, 0, 0.661],
  ];
  const pure = rankByQuery(q, vecs, docs);
  assert.deepEqual(pure.map((r) => r.item.id), ["D1", "D2", "D3"]);

  const diverse = rankByMMR(q, vecs, docs, { lambda: 0.45 });
  assert.deepEqual(diverse.map((r) => r.item.id), ["D1", "D3", "D2"]);

  const evalRes = evaluateBatchRecall(
    [
      { query: "q1", expectedIndex: 0 },
      { query: "q2", expectedIndex: 2 },
    ],
    [[1, 0, 0], [0, 0, 1]],
    [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
    docs,
  );
  assert.equal(evalRes.recallAt1, 1);
  assert.equal(evalRes.mrr, 1);

  const shifts = computeRankShifts(pure, [
    { idx: 2, passage: "p3", logit: 8.5, prob: 0.99, lexical: 0.2 },
    { idx: 0, passage: "p1", logit: 2.1, prob: 0.89, lexical: 0.6 },
    { idx: 1, passage: "p2", logit: -1.4, prob: 0.2, lexical: 0.5 },
  ]);
  const promoted = shifts.find((r) => r.id === "D3");
  assert.equal(promoted.stage1Rank, 3);
  assert.equal(promoted.stage2Rank, 1);
  assert.equal(promoted.delta, 2);
});

test("fitPca2D is deterministic, orthonormal, and coordinate-consistent with projectPca2D", () => {
  const vecs = [
    [1.0, 0.2, 0.0, 0.0],
    [0.9, -0.1, 0.1, 0.0],
    [-0.9, 0.3, 0.0, 0.1],
    [-1.0, -0.2, -0.1, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, -1.0, 0.0, 0.0],
  ];
  const pcaA = fitPca2D(vecs);
  const pcaB = fitPca2D(vecs);

  assert.equal(pcaA.points.length, vecs.length);
  assert.ok(pcaA.explained > 0.9);
  assert.ok(Math.abs(l2Norm(pcaA.pc1) - 1) < 1e-5);
  assert.ok(Math.abs(l2Norm(pcaA.pc2) - 1) < 1e-5);
  assert.ok(Math.abs(cosineSimilarity(pcaA.pc1, pcaA.pc2)) < 1e-5);

  for (let i = 0; i < vecs.length; i++) {
    assert.ok(Math.abs(pcaA.points[i].x - pcaB.points[i].x) < 1e-6);
    const proj = projectPca2D(vecs[i], pcaA);
    assert.ok(Math.abs(proj.x - pcaA.points[i].x) < 1e-5);
    assert.ok(Math.abs(proj.y - pcaA.points[i].y) < 1e-5);
  }
});

test("formula-safe CSV, JSON exports, corpus parsing, and metadata presets are valid", () => {
  assert.equal(escapeCsvCell("=cmd|' /C calc'!A0"), "'=cmd|' /C calc'!A0");
  assert.equal(escapeCsvCell(" =1+1"), "' =1+1");
  assert.equal(escapeCsvCell("\t+2+3"), "'\t+2+3");
  assert.equal(escapeCsvCell("-SUM(A1:A2)"), "'-SUM(A1:A2)");
  assert.equal(escapeCsvCell("@evil"), "'@evil");
  assert.equal(escapeCsvCell("\nleading"), "\"'\nleading\"");
  assert.equal(escapeCsvCell("\rleading"), "\"'\rleading\"");
  assert.equal(escapeCsvCell('quoted "a", b'), '"quoted ""a"", b"');

  const csv = formatExportCsv([{ a: " =1+2", b: "ok, fine" }], ["a", "b"]);
  assert.match(csv, /^a,b\r\n' =1\+2,"ok, fine"\r\n$/);

  const json = JSON.parse(formatExportJson({ route: "test" }));
  assert.equal(json.upstreamModel, "Snowflake/snowflake-arctic-embed-xs");
  assert.equal(json.license, "Apache-2.0");
  assert.equal(json.pooling, "cls");
  assert.equal(json.embeddingDim, 384);

  assert.equal(parseCorpusText("a\n\nb\n\nc").length, 3);
  assert.equal(parseCorpusText('["doc1", "doc2"]').length, 2);
  assert.equal(parseCorpusText('{"passages":[{"id":"X1","text":"hello"}]}')[0].id, "X1");

  assert.equal(UPSTREAM_MODEL, "Snowflake/snowflake-arctic-embed-xs");
  assert.equal(ONNX_REPO, "Snowflake/snowflake-arctic-embed-xs");
  assert.equal(RERANK_MODEL, "Xenova/ms-marco-MiniLM-L-6-v2");
  assert.equal(TASK, "feature-extraction");
  assert.equal(LICENSE, "Apache-2.0");
  assert.equal(ARCHITECTURE, "BertModel");
  assert.equal(PARAMS_MILLIONS, 22);
  assert.equal(EMBEDDING_DIM, 384);
  assert.equal(MAX_CONTEXT_TOKENS, 512);
  assert.equal(POOLING, "cls");
  assert.equal(WASM_DTYPE, "q8");
  assert.equal(WASM_SIZE_MB, 22.97);
  assert.equal(RERANK_SIZE_MB, 23.1);
  assert.equal(MTEB_RETRIEVAL_NDCG10, 50.15);
  assert.equal(QUERY_PREFIX, "Represent this sentence for searching relevant passages: ");

  assert.ok(OVERVIEW_PRESETS.length >= 3);
  assert.ok(ABLATION_PRESETS.length >= 3);
  assert.equal(PRACTICAL_PRESET.docs.length, 10);
  assert.equal(PRACTICAL_PRESET.queries.length, 6);
  assert.equal(WILD_CONSTELLATION.length, 18);
  assert.ok(WILD_QUERY_CHIPS.length >= 4);
  assert.ok(MULTIMODEL_PRESETS.length >= 3);
});

test("computeLabelBoxes and truncateTextToFit keep 360px narrow canvases collision-free", () => {
  const items = [
    { px: 120, py: 120, w: 72, h: 17 },
    { px: 124, py: 122, w: 72, h: 17 },
    { px: 128, py: 124, w: 72, h: 17 },
    { px: 280, py: 40, w: 80, h: 17 },
    { px: 40, py: 240, w: 78, h: 17 },
    { px: 290, py: 245, w: 76, h: 17 },
  ];
  const boxes = computeLabelBoxes(items, 328, 280, { pad: 6 });
  assert.equal(boxes.length, items.length);
  for (let i = 0; i < boxes.length; i++) {
    const a = boxes[i];
    assert.ok(a.x >= 6 && a.x + a.w <= 322, `Box ${i} clipped horizontally`);
    assert.ok(a.y >= 6 && a.y + a.h <= 274, `Box ${i} clipped vertically`);
    for (let j = i + 1; j < boxes.length; j++) {
      const b = boxes[j];
      const overlaps = !(a.x + a.w <= b.x || b.x + b.w <= a.x || a.y + a.h <= b.y || b.y + b.h <= a.y);
      assert.equal(overlaps, false, `Boxes ${i} and ${j} overlap on 360px canvas`);
    }
  }

  const fakeCtx = { measureText: (s) => ({ width: s.length * 7 }) };
  assert.equal(truncateTextToFit(fakeCtx, "S1: ARCTIC", 120), "S1: ARCTIC");
  const clipped = truncateTextToFit(fakeCtx, "STAGE 1: ARCTIC XS VERY LONG HEADER", 70);
  assert.ok(clipped.endsWith("…"));
  assert.ok(clipped.length * 7 <= 70);
});

test("computeLabelBoxes honours topPad so constellation pills never overlap the chart header", () => {
  const topPad = 32; // topHeader (28) + 4
  const items = [
    { px: 40, py: 6, w: 80, h: 17 },
    { px: 120, py: 10, w: 80, h: 17 },
    { px: 200, py: 30, w: 80, h: 17 },
    { px: 60, py: 34, w: 80, h: 17 },
    { px: 300, py: 2, w: 60, h: 18 },
  ];
  const boxes = computeLabelBoxes(items, 326, 340, { pad: 6, topPad });
  for (let i = 0; i < boxes.length; i++) {
    const a = boxes[i];
    assert.ok(a.y >= topPad, `Box ${i} y=${a.y} intrudes into the ${topPad}px header band`);
    assert.ok(a.x >= 6 && a.x + a.w <= 320, `Box ${i} clipped horizontally`);
    for (let j = i + 1; j < boxes.length; j++) {
      const b = boxes[j];
      const overlaps = !(a.x + a.w <= b.x || b.x + b.w <= a.x || a.y + a.h <= b.y || b.y + b.h <= a.y);
      assert.equal(overlaps, false, `Boxes ${i} and ${j} overlap`);
    }
  }
  // Without topPad the same items are allowed up to the plain pad.
  const loose = computeLabelBoxes(items, 326, 340, { pad: 6 });
  assert.ok(loose.some((b) => b.y < topPad));
});

test("drawSparklineAxisLegend fits between d[0] and d[383] on 326-356px mobile canvases", () => {
  const theme = { muted: "x", monoFont: "monospace" };
  const fakeCtx = {
    font: "",
    textAlign: "left",
    textBaseline: "alphabetic",
    fillStyle: "",
    measureText: (str) => ({ width: String(str).length * 6.2 }),
    fillText() {},
  };
  for (const cssW of [326, 340, 356, 1100]) {
    const r = drawSparklineAxisLegend(fakeCtx, theme, { cssW, cssH: 148, padX: 14, lastIndex: 383, maxAbs: 0.1234 });
    assert.ok(r.legend.text.length > 0, `legend empty at ${cssW}px`);
    assert.ok(r.left.x + r.left.w < r.legend.x, `legend collides with d[0] at ${cssW}px`);
    assert.ok(r.legend.x + r.legend.w < r.right.x, `legend collides with d[383] at ${cssW}px`);
    assert.ok(r.right.x + r.right.w <= cssW - 14 + 1e-9, `d[383] clipped at ${cssW}px`);
  }
  const wide = drawSparklineAxisLegend(fakeCtx, theme, { cssW: 1100, cssH: 148, padX: 14, lastIndex: 383, maxAbs: 0.1234 });
  assert.match(wide.legend.text, /^positive \(accent\)/);
  const narrow = drawSparklineAxisLegend(fakeCtx, theme, { cssW: 326, cssH: 148, padX: 14, lastIndex: 383, maxAbs: 0.1234 });
  assert.doesNotMatch(narrow.legend.text, /^positive \(accent\)/);
});

test("route concurrency contracts: Stage 1/Stage 2 clearing, stage1Busy guard, upload locks, input epochs, eval clearing", () => {
  const multi = fs.readFileSync(path.join(MODEL_DIR, "multi-model/index.html"), "utf8");
  assert.match(multi, /function clearStage2View\(\) \{\s*stage2Snapshot = null;\s*stage2List\.replaceChildren\(\);/);
  assert.match(multi, /mRelTop2\.textContent = "–";[\s\S]*?drawRankShiftBumpChart\(bumpCanvas, \[\]\);/);
  assert.match(multi, /stage1Snapshot = \{[\s\S]*?\};\s*\/\/ A new Stage 1 shortlist invalidates any previous Stage 2 rerank\.\s*clearStage2View\(\);/);
  assert.match(multi, /function applyPreset\(preset\) \{[\s\S]*?clearStage1View\(\);\s*clearStage2View\(\);/);
  assert.match(multi, /runStage2Btn\.disabled = !stage2Ready \|\| anyBusy \|\| !isS1Aligned\(\);/);
  assert.match(multi, /if \(!stage2Ready \|\| stage2Busy \|\| stage1Busy \|\| !s1Snap\) return null;/);
  assert.match(multi, /if \(!stage1Ready \|\| stage1Busy \|\| stage2Busy\) return null;/);
  assert.match(multi, /if \(s1 && stage2Ready && isS1Aligned\(\) && stage1Snapshot\?\.id === s1\.id\)/);
  assert.match(multi, /stage2Snapshot\.s1Id === stage1Snapshot\.id/);
  // Independent per-stage dispose must NOT clear the other stage's rendered lists.
  const stage1Dispose = multi.match(/dispose: async \(\) => \{\s*stage1Seq \+= 1;[\s\S]*?\n        \},/)[0];
  assert.doesNotMatch(stage1Dispose, /clearStage2View|stage2List/);

  for (const rel of ["index.html", "practical/index.html"]) {
    const html = fs.readFileSync(path.join(MODEL_DIR, rel), "utf8");
    assert.match(html, /let uploading = false;/, `${rel} must track uploading`);
    assert.match(html, /uploading = true;\s*syncControls\(\);\s*let text = null;\s*try \{\s*text = await file\.text\(\);/, `${rel} must lock across await file.text()`);
    assert.match(html, /const locked = busy \|\| uploading;/, `${rel} must disable controls while uploading`);
  }
  for (const rel of ["index.html", "basics/index.html"]) {
    const html = fs.readFileSync(path.join(MODEL_DIR, rel), "utf8");
    assert.match(html, /const myInputEpoch = inputEpoch;/, `${rel} must capture inputEpoch per run`);
    assert.match(html, /if \(myInputEpoch !== inputEpoch\) \{/, `${rel} must drop pre-edit results`);
    assert.equal((html.match(/inputEpoch \+= 1;/g) || []).length >= 3, true, `${rel} must bump inputEpoch on preset + both inputs`);
  }
  const practical = fs.readFileSync(path.join(MODEL_DIR, "practical/index.html"), "utf8");
  assert.match(practical, /function clearEvalView\(\) \{\s*evalSnapshot = null;\s*evalTableBody\.replaceChildren\(\);/);
  assert.match(practical, /if \(isDefaultPresetCorpus\) clearEvalView\(\);/);
  assert.match(practical, /Enter a search query first/);
  assert.match(practical, /const rawText = corpusInput\.value;/);
  for (const rel of ["index.html", "basics/index.html", "practical/index.html", "wild/index.html", "multi-model/index.html"]) {
    const html = fs.readFileSync(path.join(MODEL_DIR, rel), "utf8");
    assert.match(html, /<p class="lede">/, `${rel} must use .lede`);
    assert.doesNotMatch(html, /Initialise/, `${rel} must reference the real loader button text`);
  }
});

// ── Fake worker helper for FIFO + lifecycle tests ────────────────────────────

function createFakeWorker() {
  const listeners = new Map();
  const posted = [];
  let terminated = false;
  return {
    posted,
    get terminated() { return terminated; },
    addEventListener(type, fn) {
      if (!listeners.has(type)) listeners.set(type, []);
      listeners.get(type).push(fn);
    },
    postMessage(msg) {
      posted.push(msg);
    },
    terminate() {
      terminated = true;
    },
    emit(type, payload) {
      for (const fn of listeners.get(type) || []) fn(payload);
    },
  };
}

test("ArcticEngine enforces FIFO serialization, coalesced load, fatal teardown, and isDisposed-tagged dispose()", async () => {
  const spawned = [];
  const engine = new ArcticEngine({
    workerFactory: () => {
      const w = createFakeWorker();
      spawned.push(w);
      return w;
    },
  });

  const l1 = engine.load();
  const l2 = engine.load();
  assert.equal(spawned.length, 1);
  assert.equal(spawned[0].posted.filter((m) => m.type === "load").length, 1);

  // Load-phase error tears down worker cleanly so Retry spawns worker #2
  spawned[0].emit("message", { data: { type: "error", id: null, message: "ONNX fetch failed" } });
  await assert.rejects(l1, /ONNX fetch failed/);
  await assert.rejects(l2, /ONNX fetch failed/);
  assert.equal(spawned[0].terminated, true);
  assert.equal(engine.worker, null);

  const retryP = engine.load();
  assert.equal(spawned.length, 2);
  spawned[1].emit("message", {
    data: { type: "ready", device: "wasm", dtype: "q8", sizeMB: 22.97, pooling: "cls", dim: 384, maxContextTokens: 512 },
  });
  const info = await retryP;
  assert.equal(info.pooling, "cls");
  assert.equal(info.sizeMB, 22.97);

  // Stale error from worker #1 ignored
  spawned[0].emit("error", { message: "stale crash" });
  assert.equal(engine.ready, true);

  // Strict FIFO: queue 2 embed calls; ONLY #1 posted until #1 finishes
  const e1 = engine.embed(["alpha"], { pooling: "cls" });
  const e2 = engine.embed(["beta"], { pooling: "mean" });
  const sent1 = spawned[1].posted.filter((m) => m.type === "embed");
  assert.equal(sent1.length, 1);
  assert.equal(sent1[0].pooling, "cls");

  spawned[1].emit("message", {
    data: { type: "result", id: sent1[0].id, texts: ["alpha"], embeddings: [[1, 0]], postNorms: [1], nanCount: 0, dim: 2, ms: 49, pooling: "cls" },
  });
  const r1 = await e1;
  assert.equal(r1.ms, 49);
  assert.equal(r1.nanCount, 0);

  const sent2 = spawned[1].posted.filter((m) => m.type === "embed");
  assert.equal(sent2.length, 2);
  assert.equal(sent2[1].pooling, "mean");

  // Dispose immediately rejects in-flight + queued with err.isDisposed = true
  const e3 = engine.embed(["gamma"]);
  engine.dispose("User released Arctic XS");
  let caught2 = null;
  let caught3 = null;
  await e2.catch((err) => { caught2 = err; });
  await e3.catch((err) => { caught3 = err; });
  assert.equal(isDisposedError(caught2), true);
  assert.equal(isDisposedError(caught3), true);
  assert.equal(spawned[1].terminated, true);
  assert.equal(engine.ready, false);

  // messageerror during load tears down cleanly
  const l3 = engine.load();
  spawned[2].emit("messageerror", {});
  await assert.rejects(l3, /unreadable message/);
  assert.equal(spawned[2].terminated, true);
});

test("RerankStageClient enforces FIFO serialization, coalesced load, error teardown, and isDisposed-tagged dispose()", async () => {
  const spawned = [];
  const client = new RerankStageClient({
    workerFactory: () => {
      const w = createFakeWorker();
      spawned.push(w);
      return w;
    },
  });

  const l1 = client.load();
  const l2 = client.load();
  assert.equal(spawned.length, 1);
  assert.equal(spawned[0].posted.filter((m) => m.type === "load").length, 1);

  spawned[0].emit("error", { message: "MS MARCO worker error" });
  await assert.rejects(l1, /MS MARCO worker error/);
  await assert.rejects(l2, /MS MARCO worker error/);
  assert.equal(spawned[0].terminated, true);

  const retry = client.load();
  spawned[1].emit("message", { data: { type: "ready", device: "wasm" } });
  const readyInfo = await retry;
  assert.equal(readyInfo.device, "wasm");

  const r1 = client.rerank("q1", ["p1", "p2"]);
  const r2 = client.rerank("q2", ["p3", "p4"]);
  const sent1 = spawned[1].posted.filter((m) => m.type === "run");
  assert.equal(sent1.length, 1);
  assert.equal(sent1[0].query, "q1");

  spawned[1].emit("message", {
    data: { type: "result", id: sent1[0].id, query: "q1", results: [{ idx: 1, logit: 5.2, prob: 0.99 }], ms: 34, device: "wasm" },
  });
  const res1 = await r1;
  assert.equal(res1.ms, 34);

  const sent2 = spawned[1].posted.filter((m) => m.type === "run");
  assert.equal(sent2.length, 2);
  assert.equal(sent2[1].query, "q2");

  client.dispose("Stage 2 released");
  let caught2 = null;
  await r2.catch((err) => { caught2 = err; });
  assert.equal(isDisposedError(caught2), true);
  assert.equal(spawned[1].terminated, true);
  assert.equal(client.ready, false);
});

// ── Static Contracts, Pin Hygiene, NON_LITERAL_STAGE_PATTERNS, Show-the-Code & Schemas ──

test("all 5 routes, worker, client, core, and metadata satisfy strict static contracts", () => {
  const walkFiles = (d) => {
    const out = [];
    for (const ent of fs.readdirSync(d, { withFileTypes: true })) {
      const full = path.join(d, ent.name);
      if (ent.isDirectory()) out.push(...walkFiles(full));
      else out.push(full);
    }
    return out;
  };
  const allFiles = walkFiles(MODEL_DIR);

  // Zero bundled raster/audio files and no acceptance.json
  const mediaExt = /\.(png|jpe?g|webp|avif|gif|bmp|wav|mp3|ogg|flac|m4a|webm|opus|aac|mp4)$/i;
  assert.deepEqual(allFiles.filter((f) => mediaExt.test(f)), [], "Zero bundled raster/audio files allowed");
  assert.equal(fs.existsSync(path.join(MODEL_DIR, "acceptance.json")), false, "Must not create acceptance.json");

  // Scan ALL files (including _questions.json!) for zero .innerHTML, zero --ok/--err tokens,
  // and exact strict runtime pin semver regex ([^/ \t"'<>`\n]+)
  const pinRe = /(?:@huggingface\/transformers|onnxruntime-web)@([^/ \t"'<>`\n]+)/g;
  for (const f of allFiles) {
    const rel = path.relative(ROOT, f);
    const src = fs.readFileSync(f, "utf8");
    assert.doesNotMatch(src, /\.innerHTML\b/, `${rel} must not use .innerHTML`);
    assert.doesNotMatch(src, /var\(--(?:ok|err)\b/, `${rel} must use --good/--bad (never --ok/--err)`);
    for (const m of src.matchAll(pinRe)) {
      assert.match(m[1], /^[0-9]+\.[0-9]+\.[0-9]+$/, `Invalid/punctuated runtime pin "${m[0]}" in ${rel}`);
    }

    // NON_LITERAL_STAGE_PATTERNS scan on JS/MJS and inline <script> blocks
    if (f.endsWith(".js") || f.endsWith(".mjs")) {
      for (const re of NON_LITERAL_STAGE_PATTERNS) {
        re.lastIndex = 0;
        const hit = re.exec(src);
        assert.equal(hit, null, `NON_LITERAL_STAGE_PATTERNS hit in ${rel}: ${hit?.[0]}`);
      }
    } else if (f.endsWith(".html")) {
      for (const sm of src.matchAll(/<script[^>]*>([\s\S]*?)<\/script>/g)) {
        for (const re of NON_LITERAL_STAGE_PATTERNS) {
          re.lastIndex = 0;
          const hit = re.exec(sm[1]);
          assert.equal(hit, null, `NON_LITERAL_STAGE_PATTERNS hit in ${rel} <script>: ${hit?.[0]}`);
        }
      }
    }
  }

  // Zero raw hex in arctic.js
  const clientSrc = fs.readFileSync(path.join(MODEL_DIR, "arctic.js"), "utf8");
  assert.doesNotMatch(clientSrc, /#[0-9a-fA-F]{3,8}\b/, "arctic.js must contain zero raw hex colors");

  // Worker static invariants
  const workerSrc = fs.readFileSync(path.join(MODEL_DIR, "worker.js"), "utf8");
  assert.match(workerSrc, /from\s+"\.\.\/\.\.\/lib\/webai\.js"/, "worker.js must use shared ../../lib/webai.js");
  assert.match(workerSrc, /model:\s*"Snowflake\/snowflake-arctic-embed-xs"/, "worker.js must pass literal model ID");
  assert.match(workerSrc, /dtype:\s*"q8"/, "worker.js must load q8");
  assert.match(workerSrc, /pooling:\s*activePooling/, "worker.js must pass activePooling (default cls)");
  assert.match(workerSrc, /normalize:\s*true/, "worker.js must L2-normalize");
  assert.match(workerSrc, /const reqDisposeEpoch = disposeEpoch;/, "worker.js must capture reqDisposeEpoch synchronously pre-enqueueOp");
  assert.match(workerSrc, /const myLoadEpoch = loadEpoch;/, "worker.js must guard myLoadEpoch post-ensureLoaded");
  assert.match(workerSrc, /let opQueue = Promise\.resolve\(\)/, "worker.js must serialize via FIFO opQueue");
  assert.match(workerSrc, /loadingPromise/, "worker.js must coalesce concurrent loads");
  assert.match(workerSrc, /dispose\?\.\(\)/, "worker.js must call genuine pipe.dispose?.()");
  assert.match(workerSrc, /cancelledByEpoch/, "worker.js must suppress cancelledByEpoch errors");

  // All 5 HTML routes structural checks
  const routes = [
    { rel: "models/snowflake-arctic-embed-xs/index.html", canonical: "https://webai.show/models/snowflake-arctic-embed-xs/" },
    { rel: "models/snowflake-arctic-embed-xs/basics/index.html", canonical: "https://webai.show/models/snowflake-arctic-embed-xs/basics/" },
    { rel: "models/snowflake-arctic-embed-xs/practical/index.html", canonical: "https://webai.show/models/snowflake-arctic-embed-xs/practical/" },
    { rel: "models/snowflake-arctic-embed-xs/wild/index.html", canonical: "https://webai.show/models/snowflake-arctic-embed-xs/wild/" },
    { rel: "models/snowflake-arctic-embed-xs/multi-model/index.html", canonical: "https://webai.show/models/snowflake-arctic-embed-xs/multi-model/" },
  ];

  const workerLines = workerSrc.split("\n");
  const coreLines = fs.readFileSync(path.join(MODEL_DIR, "arctic-core.mjs"), "utf8").split("\n");

  for (const { rel, canonical } of routes) {
    const html = fs.readFileSync(path.join(ROOT, rel), "utf8");
    assert.ok(html.includes(`rel="canonical" href="${canonical}"`), `${rel} missing canonical URL`);
    assert.match(html, /<main[\s>]/, `${rel} missing <main> landmark`);
    assert.match(html, /class="ladder-nav"/, `${rel} missing .ladder-nav`);
    assert.match(html, /<nav class="crumbs"/, `${rel} missing <nav class="crumbs">`);
    assert.match(html, /createModelLoader\(/, `${rel} must use shared createModelLoader`);
    assert.match(html, /modelId:\s*"Snowflake\/snowflake-arctic-embed-xs"/, `${rel} must pass literal Arctic XS modelId`);
    assert.match(html, /public\/styles\.css/, `${rel} must link public/styles.css`);
    assert.match(html, /classList\.toggle\("err"/, `${rel} must toggle .status.err visibly`);
    assert.match(html, /isDisposedError\(/, `${rel} must suppress disposed errors on Release`);
    assert.match(html, /onDispose:/, `${rel} must wire onDispose`);
    assert.match(html, /pagehide/, `${rel} must clean up on pagehide`);
    assert.match(html, /min-block-size:\s*44px/, `${rel} must enforce >=44px tap targets`);
    assert.match(html, /min-inline-size:\s*44px/, `${rel} must enforce >=44px tap width`);

    for (const m of html.matchAll(/<style>([\s\S]*?)<\/style>/g)) {
      assert.doesNotMatch(m[1], /#[0-9a-fA-F]{3,8}\b/, `${rel} <style> must contain zero raw hex colors`);
    }

    // Verify exact Show the code data-lines boundaries on every panel in every route
    const panels = [...html.matchAll(/data-src="([^"]+)"\s+data-lines="(\d+)-(\d+)"/g)];
    assert.ok(panels.length >= 1, `${rel} must include at least one Show the code panel with data-lines`);
    const baseDir = path.dirname(path.join(ROOT, rel));
    for (const m of panels) {
      const targetFile = path.resolve(baseDir, m[1]);
      const lines = targetFile.endsWith("worker.js") ? workerLines : coreLines;
      const start = Number(m[2]);
      const end = Number(m[3]);
      assert.match(
        lines[start - 1],
        /^(?:export\s+)?(?:async\s+)?function\s+\w+\(/,
        `${rel} data-lines="${start}-${end}" start must open a function declaration`,
      );
      assert.equal(lines[end - 1].trim(), "}", `${rel} data-lines="${start}-${end}" end must close with '}'`);
    }
  }

  // Overview + Practical full-hitbox accessible file upload checks
  for (const rel of [
    "models/snowflake-arctic-embed-xs/index.html",
    "models/snowflake-arctic-embed-xs/practical/index.html",
  ]) {
    const html = fs.readFileSync(path.join(ROOT, rel), "utf8");
    assert.match(html, /\.ax-upload-label:focus-within,\s*\.ax-upload-label:has\(input:focus-visible\)/);
    assert.doesNotMatch(html, /id="fileUpload"[^>]*class="ax-sr-only"/);
  }

  // Multi-model dual loader, stage2Seq guard, literal Stage 2 modelId, and compact bump chart headers
  const multiHtml = fs.readFileSync(path.join(MODEL_DIR, "multi-model/index.html"), "utf8");
  assert.equal([...multiHtml.matchAll(/createModelLoader\(/g)].length, 2);
  assert.match(multiHtml, /modelId:\s*"Xenova\/ms-marco-MiniLM-L-6-v2"/);
  assert.match(multiHtml, /stage1Seq/);
  assert.match(multiHtml, /stage2Seq/);
  assert.match(clientSrc, /"S1: ARCTIC"/);
  assert.match(clientSrc, /"S2: RERANK"/);

  // Validate conformance.json and _questions.json (when present)
  const conf = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(conf), [], "conformance.json must pass validateSuite");

  const qPath = path.join(MODEL_DIR, "_questions.json");
  if (fs.existsSync(qPath)) {
    const q = JSON.parse(fs.readFileSync(qPath, "utf8"));
    assert.deepEqual(validateCritique(q), [], "_questions.json must pass validateCritique");
    for (const fg of q.followUpGoals || []) {
      assert.equal(typeof fg.goal, "string");
      assert.ok(
        ["additive-demo", "targeted-fix"].includes(fg.kind),
        `followUpGoals[].kind must be additive-demo or targeted-fix, got "${fg.kind}"`,
      );
      assert.ok(["low", "medium", "high"].includes(fg.priority));
    }
  }
});
