import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  build2DContourGrid,
  buildTabularDecisionBrief,
  computeFeatureAblationRank,
  decodeLogits,
  escapeCsvCell,
  evaluateClassification,
  formatEvaluationJson,
  formatPredictionsCsv,
  getPresetById,
  inferColumnTypes,
  LICENSE_NAME,
  LOGIT_WIDTH,
  make2DPatternPreset,
  MAX_CLASSES,
  MODEL_DATA_BYTES,
  MODEL_ONNX_BYTES,
  MODEL_REPO,
  MODEL_TOTAL_BYTES,
  parseTabularText,
  prepareKumoTensors,
  resolveNliProbs,
  stratifiedSplit,
  subsetContextStratified,
  TABULAR_PRESETS,
  UPSTREAM_REPO,
} from "../models/kumo-tabular-classifier/kumo-core.mjs";
import { KumoEngine, ZeroShotRiskStageClient } from "../models/kumo-tabular-classifier/kumo.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");

test("prepareKumoTensors enforces context-only standardization, constant-column drop, sigma-clip [-4,4], and sorted categorical coding", () => {
  assert.equal(UPSTREAM_REPO, "nvidia/Kumo-Tabular");
  assert.equal(MODEL_REPO, "onnx-community/kumo-tabular-small-classifier-ONNX");
  assert.equal(MODEL_TOTAL_BYTES, MODEL_ONNX_BYTES + MODEL_DATA_BYTES);
  assert.equal(LICENSE_NAME, "OpenMDW-1.1");
  assert.equal(MAX_CLASSES, 10);
  assert.equal(LOGIT_WIDTH, 10);

  const contextRows = [
    { num: 10, constant_col: 7, cat: "beta", huge: 1 },
    { num: 20, constant_col: 7, cat: "alpha", huge: 2 },
    { num: 30, constant_col: 7, cat: "gamma", huge: 3 },
    { num: 40, constant_col: 7, cat: "alpha", huge: 4 },
    { num: null, constant_col: 7, cat: "beta", huge: 5 },
  ];
  const yContextLabels = ["c1", "c0", "c2", "c0", "c1"];
  // Extreme query outlier (1e6) must NOT affect context standardization and must be sigma-clipped to <= 4
  const queryRows = [
    { num: 1_000_000, constant_col: 999, cat: "gamma", huge: -1_000_000 },
    { num: 25, constant_col: 7, cat: "unseen_cat", huge: 3 },
  ];

  const prep = prepareKumoTensors({
    contextRows,
    yContextLabels,
    queryRows,
    featureColumns: ["num", "constant_col", "cat", "huge"],
  });

  // constant_col dropped strictly based on context rows (even though query had 999)
  assert.deepEqual(prep.keptColumns, ["num", "cat", "huge"]);
  assert.equal(prep.droppedColumns.length, 1);
  assert.equal(prep.droppedColumns[0].name, "constant_col");
  assert.equal(prep.droppedColumns[0].reason, "constant");

  // Shapes & dtypes
  assert.equal(prep.contextCount, 5);
  assert.equal(prep.queryCount, 2);
  assert.equal(prep.totalRows, 7);
  assert.equal(prep.numFeatures, 3);
  assert.equal(prep.x.length, 7 * 3);
  assert.equal(prep.yContext.length, 5);
  assert.equal(prep.categoricalMask.length, 3);
  assert.deepEqual(Array.from(prep.categoricalMask), [0, 1, 0]);

  // Sorted class encoding: c0 -> 0, c1 -> 1, c2 -> 2
  assert.deepEqual(prep.classes, ["c0", "c1", "c2"]);
  assert.deepEqual(Array.from(prep.yContext), [1, 0, 2, 0, 1]);

  // Context mean for `num` is (10+20+30+40)/4 = 25; missing context row 4 imputes to 0.0 standardized
  assert.ok(Math.abs(prep.columnStats[0].mean - 25) < 1e-6);
  assert.equal(prep.x[4 * 3 + 0], 0);
  // Query row 1 (num=25) equals exact context mean -> 0.0 standardized
  assert.ok(Math.abs(prep.x[6 * 3 + 0]) < 1e-5);
  // Query row 0 extreme outliers clipped within [-4, 4]
  assert.ok(prep.x[5 * 3 + 0] <= 4.0001 && prep.x[5 * 3 + 0] >= 3.5);
  assert.ok(prep.x[5 * 3 + 2] >= -4.0001 && prep.x[5 * 3 + 2] <= -3.5);
  // Unseen categorical in query row 1 maps cleanly to finite 0.0 (no NaN)
  assert.ok(Number.isFinite(prep.x[6 * 3 + 1]));

  // Error boundaries
  assert.throws(
    () => prepareKumoTensors({ contextRows: contextRows.slice(0, 1), yContextLabels: ["a"], queryRows }),
    /at least 2/,
  );
  assert.throws(
    () =>
      prepareKumoTensors({
        contextRows: contextRows.slice(0, 2),
        yContextLabels: ["a", "b"],
        queryRows: queryRows.slice(0, 1),
      }),
    /at least 4/,
  );
  const elevenRows = Array.from({ length: 11 }, (_, i) => ({ v: i }));
  const elevenY = elevenRows.map((_, i) => `cls_${i}`);
  assert.throws(
    () => prepareKumoTensors({ contextRows: elevenRows, yContextLabels: elevenY, queryRows: [{ v: 1 }] }),
    /at most 10/,
  );
});

test("decodeLogits slices ONLY logits[:, :K], ignores unused K..9 slots, rejects NaNs, and computes confusion matrix, Macro-F1 & ablation rank", () => {
  // 3 query rows x 10 logit slots, K=3 active classes; fill unused slots 3..9 with huge 9999 to prove slicing!
  const raw = new Float32Array(3 * 10);
  raw.fill(9999);
  // Query 0: strongly class 0
  raw[0] = 4.0; raw[1] = 0.0; raw[2] = -2.0;
  // Query 1: strongly class 1
  raw[10] = -1.0; raw[11] = 5.0; raw[12] = 0.0;
  // Query 2: tie/ambiguous between class 1 and 2 (class 2 slightly higher)
  raw[20] = -2.0; raw[21] = 1.0; raw[22] = 1.2;

  const classes = ["setosa", "versicolor", "virginica"];
  const decoded = decodeLogits(raw, 3, classes);
  assert.equal(decoded.nanCount, 0);
  assert.equal(decoded.predictions.length, 3);
  assert.equal(decoded.predictions[0].predLabel, "setosa");
  assert.equal(decoded.predictions[1].predLabel, "versicolor");
  assert.equal(decoded.predictions[2].predLabel, "virginica");
  // Probabilities over active K=3 sum to 1.0 despite 9999 in unused columns
  for (const p of decoded.predictions) {
    assert.equal(p.probs.length, 3);
    const sum = p.probs.reduce((a, b) => a + b, 0);
    assert.ok(Math.abs(sum - 1) < 1e-6);
    assert.equal(p.unusedLogits.length, 7);
  }
  // Query 2 is more uncertain than Query 1
  assert.ok(decoded.predictions[2].entropy > decoded.predictions[1].entropy);

  // NaN in active slice throws cleanly
  const bad = raw.slice();
  bad[11] = Number.NaN;
  assert.throws(() => decodeLogits(bad, 3, classes), /NaN/);

  // Confusion matrix & Macro-F1
  const ev = evaluateClassification(["setosa", "versicolor", "versicolor"], decoded.predictions, classes);
  assert.equal(ev.evaluated, 3);
  assert.equal(ev.correct, 2);
  assert.ok(Math.abs(ev.accuracy - 2 / 3) < 1e-6);
  assert.deepEqual(ev.confusionMatrix, [
    [1, 0, 0],
    [0, 1, 1],
    [0, 0, 0],
  ]);
  assert.ok(ev.macroF1 > 0.7 && ev.macroF1 < 0.9);

  // Dynamic classNames-driven NLI 3-way column mapping (DeBERTa-v3 id2label is 0:contradiction, 1:entailment, 2:neutral!)
  const debertaMapped = resolveNliProbs([0.02, 0.91, 0.07], ["contradiction", "entailment", "neutral"]);
  assert.equal(debertaMapped.contradiction, 0.02);
  assert.equal(debertaMapped.entailment, 0.91);
  assert.equal(debertaMapped.neutral, 0.07);

  const standardMapped = resolveNliProbs([0.10, 0.25, 0.65], ["contradiction", "neutral", "entailment"]);
  assert.equal(standardMapped.contradiction, 0.10);
  assert.equal(standardMapped.neutral, 0.25);
  assert.equal(standardMapped.entailment, 0.65);

  const fallbackMapped = resolveNliProbs([0.05, 0.85, 0.10], []);
  assert.equal(fallbackMapped.contradiction, 0.05);
  assert.equal(fallbackMapped.entailment, 0.85);
  assert.equal(fallbackMapped.neutral, 0.10);

  // Feature ablation ranking
  const rank = computeFeatureAblationRank(decoded.predictions[0], [
    { column: "weak_col", value: 1, prediction: { predIndex: 0, predLabel: "setosa", confidence: 0.95, probs: [0.95, 0.04, 0.01] }, inferMs: 40 },
    { column: "critical_col", value: 9, prediction: { predIndex: 2, predLabel: "virginica", confidence: 0.80, probs: [0.10, 0.10, 0.80] }, inferMs: 42 },
  ]);
  assert.equal(rank[0].column, "critical_col");
  assert.equal(rank[0].flipped, true);
  assert.ok(rank[0].tvDistance > rank[1].tvDistance);
});

test("Presets, stratifiedSplit, subsetContextStratified, CSV parser, 2D contour builder, and formula-safe exporters work cleanly", () => {
  assert.equal(TABULAR_PRESETS.length, 4);
  const credit = getPresetById("credit-risk");
  const split = stratifiedSplit(credit.rows, credit.targetCol, 0.67, 42);
  assert.equal(split.classes.length, 3);
  assert.ok(split.contextRows.length >= 60);
  assert.ok(split.queryRows.length >= 25);

  const sub15 = subsetContextStratified(split.contextRows, credit.targetCol, 15, 7);
  assert.equal(sub15.length, 15);
  assert.equal(new Set(sub15.map((r) => r[credit.targetCol])).size, 3);

  const inferred = inferColumnTypes(credit.rows, credit.featureColumns);
  assert.equal(inferred.annual_income_k, "numerical");
  assert.equal(inferred.employment_tier, "categorical");

  // CSV / TSV parsing including quoted commas
  const csv = [
    'name,score,"tier, group",outcome',
    'a,90,"tier, 1",pass',
    'b,88,"tier, 1",pass',
    'c,42,"tier, 2",fail',
    'd,38,"tier, 2",fail',
    'e,75,"tier, 1",pass',
  ].join("\n");
  const parsed = parseTabularText(csv);
  assert.equal(parsed.headers.length, 4);
  assert.equal(parsed.rows.length, 5);
  assert.equal(parsed.rows[0]["tier, group"], "tier, 1");
  assert.equal(parsed.defaultTarget, "outcome");
  assert.throws(() => parseTabularText(""), /empty/i);

  // 2D contour grid & pattern presets
  const grid = build2DContourGrid({ gridSize: 20 });
  assert.equal(grid.queryRows.length, 400);
  const rings = make2DPatternPreset("concentric-rings");
  assert.equal(rings.classes.length, 3);
  assert.ok(rings.points.length >= 30);

  // Formula-safe RFC 4180 CSV escaping (OWASP CSV injection defense)
  assert.equal(escapeCsvCell("=SUM(A1:A5)"), "'=SUM(A1:A5)");
  assert.equal(escapeCsvCell("+1+1"), "'+1+1");
  assert.equal(escapeCsvCell("-cmd|' /C calc'!A0"), "'-cmd|' /C calc'!A0");
  assert.equal(escapeCsvCell('@HYPERLINK("http://x")'), "\"'@HYPERLINK(\"\"http://x\"\")\"");
  assert.equal(escapeCsvCell("  =cmd"), "'  =cmd");
  assert.equal(escapeCsvCell("\t=1+1"), "'\t=1+1");
  assert.equal(escapeCsvCell("\r\nplain"), "\"'\r\nplain\"");
  assert.equal(escapeCsvCell('plain, with "quotes"'), '"plain, with ""quotes"""');

  const predObj = {
    rowIndex: 0,
    predIndex: 0,
    predLabel: "=EVIL",
    confidence: 0.91,
    margin: 0.82,
    entropy: 0.43,
    probs: [0.91, 0.09],
  };
  const outCsv = formatPredictionsCsv({
    queryRows: [{ f1: "=1+1", target: "ok" }],
    predictions: [predObj],
    classes: ["=EVIL", "safe"],
    targetCol: "target",
    featureColumns: ["f1"],
  });
  const csvLines = outCsv.trim().split("\r\n");
  assert.equal(csvLines.length, 2);
  assert.match(csvLines[1], /'=1\+1/);
  assert.match(csvLines[1], /'=EVIL/);

  const outJson = JSON.parse(
    formatEvaluationJson({
      datasetTitle: "Credit",
      targetCol: "risk_tier",
      classes: ["approved", "high_risk"],
      contextCount: 60,
      queryCount: 30,
      predictions: [predObj],
      latencyMs: 145,
      inferMs: 140,
      nanCount: 0,
    }),
  );
  assert.equal(outJson.upstreamModel, UPSTREAM_REPO);
  assert.equal(outJson.onnxRepo, MODEL_REPO);
  assert.match(outJson.license, /OpenMDW-1\.1/);
  assert.equal(outJson.runtime, "onnxruntime-web@1.21.0");

  const brief = buildTabularDecisionBrief({
    datasetTitle: "Consumer Credit Risk",
    targetCol: "risk_tier",
    caseLabel: "Test Case",
    queryRow: { annual_income_k: 32, debt_to_income: 0.65 },
    prediction: { predLabel: "high_risk", confidence: 0.96, margin: 0.93, entropy: 0.24, probs: [0.02, 0.96, 0.02] },
    classes: ["approved", "high_risk", "manual_review"],
    ablationRanking: [{ column: "debt_to_income", value: 0.65, tvDistance: 0.34, flipped: true, ablatedLabel: "manual_review" }],
    contextCount: 64,
  });
  assert.match(brief, /Kumo Tabular/);
  assert.match(brief, /debt_to_income/);
  assert.match(brief, /flips decision/);
});

test("KumoEngine enforces coalesced load(), FIFO serialization, error/Retry teardown, cancelBatch, and dispose(isDisposed)", async () => {
  const workers = [];
  class FakeWorker {
    constructor(url) {
      this.url = url;
      this.listeners = new Map();
      this.posted = [];
      this.terminated = false;
      workers.push(this);
    }
    addEventListener(ev, fn) {
      this.listeners.set(ev, fn);
    }
    emit(ev, payload) {
      this.listeners.get(ev)?.(payload);
    }
    postMessage(msg) {
      this.posted.push(msg);
    }
    terminate() {
      this.terminated = true;
    }
  }

  const engine = new KumoEngine({ workerFactory: (url) => new FakeWorker(url) });

  // 1) Coalesced load
  const l1 = engine.load();
  const l2 = engine.load();
  assert.equal(workers.length, 1);
  assert.equal(workers[0].posted.filter((m) => m.type === "load").length, 1);

  // 2) Load-phase error tears down cleanly
  workers[0].emit("message", { data: { type: "error", message: "externalData 404" } });
  await assert.rejects(l1, /externalData 404/);
  await assert.rejects(l2, /externalData 404/);
  assert.equal(workers[0].terminated, true);
  assert.equal(engine.worker, null);

  // 3) error & messageerror events tear down cleanly
  const l3 = engine.load();
  workers[1].emit("error", { message: "WASM OOM" });
  await assert.rejects(l3, /WASM OOM/);
  assert.equal(workers[1].terminated, true);

  const l4 = engine.load();
  workers[2].emit("messageerror", {});
  await assert.rejects(l4, /deserialization failed/i);
  assert.equal(workers[2].terminated, true);

  // 4) Retry spawns fresh worker and resolves ready
  const l5 = engine.load();
  assert.equal(workers.length, 4);
  workers[3].emit("message", { data: { type: "ready", device: "wasm" } });
  await l5;
  assert.equal(engine.ready, true);

  // 5) Strict FIFO outbound serialization
  const c1 = engine.classify({ contextRows: [], yContextLabels: [], queryRows: [] });
  const c2 = engine.classify({ contextRows: [], yContextLabels: [], queryRows: [] });
  const postedRuns = () => workers[3].posted.filter((m) => m.type === "classify");
  assert.equal(postedRuns().length, 1);
  const firstId = postedRuns()[0].id;

  // Stale ID ignored
  workers[3].emit("message", { data: { type: "result", id: 99999, inferMs: 1 } });
  assert.equal(postedRuns().length, 1);

  workers[3].emit("message", { data: { type: "result", id: firstId, inferMs: 142 } });
  assert.equal((await c1).inferMs, 142);
  assert.equal(postedRuns().length, 2);
  const secondId = postedRuns()[1].id;
  workers[3].emit("message", { data: { type: "result", id: secondId, inferMs: 138 } });
  assert.equal((await c2).inferMs, 138);

  // 6) ablate + cancelBatch + dispose(isDisposed = true)
  const a1 = engine.ablate({});
  const a2 = engine.ablate({});
  engine.cancelBatch(a2.jobId);
  assert.equal((await a2.promise).cancelled, true);

  engine.cancelBatch(a1.jobId);
  assert.ok(workers[3].posted.some((m) => m.type === "cancel" && m.id === a1.jobId));

  engine.dispose("Released mid-ablation");
  await assert.rejects(a1.promise, (err) => err.isDisposed === true && /Released mid-ablation/.test(err.message));
  assert.equal(workers[3].terminated, true);
  assert.equal(engine.worker, null);
  assert.equal(engine.ready, false);
});

test("ZeroShotRiskStageClient enforces coalesced load(), FIFO serialization, error teardown, and dispose(isDisposed)", async () => {
  const workers = [];
  class FakeWorker {
    constructor(url) {
      this.url = url;
      this.listeners = new Map();
      this.posted = [];
      this.terminated = false;
      workers.push(this);
    }
    addEventListener(ev, fn) {
      this.listeners.set(ev, fn);
    }
    emit(ev, payload) {
      this.listeners.get(ev)?.(payload);
    }
    postMessage(msg) {
      this.posted.push(msg);
    }
    terminate() {
      this.terminated = true;
    }
  }

  const client = new ZeroShotRiskStageClient({ workerFactory: (url) => new FakeWorker(url) });
  const l1 = client.load();
  const l2 = client.load();
  assert.equal(workers.length, 1);
  assert.match(String(workers[0].url), /\/models\/zero-shot-text\/worker\.js$/);
  assert.equal(workers[0].posted.filter((m) => m.type === "load").length, 1);

  workers[0].emit("message", { data: { type: "error", message: "Network offline" } });
  await assert.rejects(l1, /Network offline/);
  await assert.rejects(l2, /Network offline/);
  assert.equal(workers[0].terminated, true);

  const l3 = client.load();
  workers[1].emit("message", { data: { type: "ready", device: "wasm" } });
  await l3;

  const r1 = client.classify("Brief 1", ["high risk", "low risk"]);
  const r2 = client.classify("Brief 2", ["high risk", "low risk"]);
  const runs = () => workers[1].posted.filter((m) => m.type === "run");
  assert.equal(runs().length, 1);

  workers[1].emit("message", { data: { type: "result", id: runs()[0].id, scored: [{ label: "high risk", score: 0.94 }], ms: 150 } });
  assert.equal((await r1).scored[0].label, "high risk");
  assert.equal(runs().length, 2);

  client.dispose("Stage 2 released");
  await assert.rejects(r2, (err) => err.isDisposed === true && /Stage 2 released/.test(err.message));
  assert.equal(workers[1].terminated, true);
  assert.equal(client.worker, null);
});

test("All 5 Kumo Tabular Small routes pass pin hygiene, literal modelId, OpenMDW-1.1 disclosure, zero hex, zero innerHTML, Show-the-code bounds, and valid schemas", () => {
  const dir = path.join(ROOT, "models/kumo-tabular-classifier");
  const allFiles = [];
  const walk = (d) => {
    for (const ent of fs.readdirSync(d, { withFileTypes: true })) {
      const p = path.join(d, ent.name);
      if (ent.isDirectory()) walk(p);
      else allFiles.push(p);
    }
  };
  walk(dir);

  // Strict 10 files inside models/kumo-tabular-classifier/ (no dangling acceptance.json or media)
  assert.equal(fs.existsSync(path.join(dir, "acceptance.json")), false, "Must not create dangling acceptance.json");

  for (const f of allFiles) {
    assert.doesNotMatch(
      f,
      /\.(wav|mp3|ogg|flac|m4a|webm|mp4|png|jpe?g|webp|gif|bmp)$/i,
      `Unexpected bundled media file: ${f}`,
    );
    const content = fs.readFileSync(f, "utf8");

    // Strict pin hygiene: onnxruntime-web@1.21.0 with ZERO trailing punctuation; ZERO non-semver @ markers
    for (const m of content.matchAll(/onnxruntime-web@([^\s"'<>`]+)/g)) {
      const token = m[1].split("/")[0];
      assert.equal(token, "1.21.0", `Invalid ORT version token "${m[1]}" in ${f}`);
    }
    assert.doesNotMatch(
      content,
      /@huggingface\/transformers@(?![0-9]+\.[0-9]+\.[0-9]+(?:\/|[\s"'<>`]|$))/,
      `Non-semver @huggingface/transformers@ marker in ${f}`,
    );

    if (/\.(html|js|mjs)$/.test(f)) {
      assert.doesNotMatch(content, /\.innerHTML\b/, `Disallowed .innerHTML usage in ${f}`);
      // Exact NON_LITERAL_STAGE_PATTERNS from scripts/check-portfolio-acceptance.mjs
      for (const re of [
        /\bpipeline\s*\(\s*["'`][^"'`]*["'`]\s*,\s*(?!["'`)\s])/,
        /(?<![\w$-])modelId\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/,
        /(?<![\w$-])model\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/,
        /\bfrom_?pretrained\s*\(\s*(?!["'`)\s])/i,
      ]) {
        assert.doesNotMatch(content, re, `Non-literal stage pattern (${re}) in ${f}`);
      }
    }
  }

  // Zero raw hex in kumo.js
  const controllerJs = fs.readFileSync(path.join(dir, "kumo.js"), "utf8");
  assert.doesNotMatch(controllerJs, /#[0-9a-fA-F]{3,8}\b/, "kumo.js must use CSS tokens only (no raw hex)");

  // Worker checks: ORT 1.21.0 WASM + externalData, literal modelId, loadEpoch, disposeEpoch, cancelledByEpoch, opQueue, release, tensor dispose
  const worker = fs.readFileSync(path.join(dir, "worker.js"), "utf8");
  assert.match(worker, /onnxruntime-web@1\.21\.0\/dist\/ort\.wasm\.min\.mjs/);
  assert.doesNotMatch(worker, /ort\.webgpu\.min\.mjs/);
  assert.match(worker, /const MODEL_ID = "onnx-community\/kumo-tabular-small-classifier-ONNX"/);
  assert.match(worker, /externalData:\s*\[\{\s*path:\s*"model\.onnx_data"/);
  assert.match(worker, /loadEpoch/);
  assert.match(worker, /disposeEpoch/);
  assert.match(worker, /cancelledByEpoch/);
  assert.match(worker, /opQueue/);
  assert.match(worker, /release\?\.\(\)/);
  assert.match(worker, /dispose\?\.\(\)/);

  const routes = [
    "models/kumo-tabular-classifier/index.html",
    "models/kumo-tabular-classifier/basics/index.html",
    "models/kumo-tabular-classifier/practical/index.html",
    "models/kumo-tabular-classifier/wild/index.html",
    "models/kumo-tabular-classifier/multi-model/index.html",
  ];
  for (const rel of routes) {
    const html = fs.readFileSync(path.join(ROOT, rel), "utf8");
    assert.match(html, /rel="canonical" href="https:\/\/webai\.show\/models\/kumo-tabular-classifier\//);
    assert.match(html, /public\/styles\.css/);
    assert.match(html, /<main>/);
    assert.match(html, /class="ladder-nav"/);
    assert.match(html, /createModelLoader/);
    assert.match(html, /modelId:\s*"onnx-community\/kumo-tabular-small-classifier-ONNX"/);
    assert.match(html, /onDispose:/);
    assert.match(html, /min-block-size:\s*44px/);
    // Prominent OpenMDW-1.1 license disclosure on every route
    assert.match(html, /OpenMDW-1\.1/);
    for (const m of html.matchAll(/<style>([\s\S]*?)<\/style>/g)) {
      assert.doesNotMatch(
        m[1],
        /#[0-9a-fA-F]{3,8}\b/,
        `${rel} <style> must use design-system tokens only (no raw hex)`,
      );
    }
  }

  // Practical file input nested full-hitbox inside label + visible keyboard focus ring
  const practicalHtml = fs.readFileSync(path.join(dir, "practical/index.html"), "utf8");
  assert.match(practicalHtml, /<label class="km-file-label">[\s\S]*?<input[\s\S]*?type="file"[\s\S]*?<\/label>/);
  assert.match(practicalHtml, /\.km-file-label input\[type="file"\][\s\S]*?inset:\s*0/);
  assert.match(practicalHtml, /\.km-file-label:has\(input:focus-visible\)/);
  assert.match(practicalHtml, /\.km-file-label:focus-within/);

  // Multi-model per-stage decoupling + Promise.allSettled + drainQueuedRun + isDisposed suppression + dynamic classNames NLI mapping
  const multiHtml = fs.readFileSync(path.join(dir, "multi-model/index.html"), "utf8");
  assert.match(multiHtml, /let kumoSeq = 0;/);
  assert.match(multiHtml, /let nliSeq = 0;/);
  assert.match(multiHtml, /function drainQueuedRun\(/);
  assert.match(multiHtml, /Promise\.allSettled/);
  assert.match(multiHtml, /!err\?\.isDisposed/);
  assert.match(multiHtml, /modelId:\s*"Xenova\/nli-deberta-v3-xsmall"/);
  assert.match(multiHtml, /resolveNliProbs\(/);
  assert.match(multiHtml, /res\.classNames/);

  // Verify basics/ Show the code data-lines match exact complete function boundaries
  const basicsHtml = fs.readFileSync(path.join(dir, "basics/index.html"), "utf8");
  const coreLines = fs.readFileSync(path.join(dir, "kumo-core.mjs"), "utf8").split("\n");
  const workerLines = worker.split("\n");

  const coreMatch = basicsHtml.match(
    /data-src="\/web-ai-showcase\/models\/kumo-tabular-classifier\/kumo-core\.mjs"[\s\S]*?data-lines="(\d+)-(\d+)"/,
  );
  assert.ok(coreMatch, "basics/index.html must include Show the code for kumo-core.mjs");
  const coreSlice = coreLines.slice(Number(coreMatch[1]) - 1, Number(coreMatch[2])).join("\n");
  assert.match(coreSlice, /^export function prepareKumoTensors/);
  assert.equal(coreSlice.trimEnd().endsWith("}"), true, "kumo-core.mjs slice must end on a complete function boundary");

  const workerMatch = basicsHtml.match(
    /data-src="\/web-ai-showcase\/models\/kumo-tabular-classifier\/worker\.js"[\s\S]*?data-lines="(\d+)-(\d+)"/,
  );
  assert.ok(workerMatch, "basics/index.html must include Show the code for worker.js");
  const workerSlice = workerLines.slice(Number(workerMatch[1]) - 1, Number(workerMatch[2])).join("\n");
  assert.match(workerSlice, /^async function runClassify/);
  assert.match(workerSlice, /session\.run/);
  assert.equal(workerSlice.trimEnd().endsWith("}"), true, "worker.js slice must end on a complete function boundary");

  // Validate conformance.json and _questions.json (including strict followUpGoals enum!)
  const suite = JSON.parse(fs.readFileSync(path.join(dir, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(suite), []);

  const critique = JSON.parse(fs.readFileSync(path.join(dir, "_questions.json"), "utf8"));
  assert.deepEqual(validateCritique(critique), []);
  assert.ok(Array.isArray(critique.followUpGoals) && critique.followUpGoals.length >= 1);
  for (const g of critique.followUpGoals) {
    assert.equal(typeof g.goal, "string");
    assert.ok(["additive-demo", "targeted-fix"].includes(g.kind), `Invalid followUpGoals kind: ${g.kind}`);
    assert.ok(["low", "medium", "high"].includes(g.priority), `Invalid followUpGoals priority: ${g.priority}`);
  }
});
