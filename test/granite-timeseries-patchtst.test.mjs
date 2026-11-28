import test from "node:test";
import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

import {
  applyChannelShock,
  buildRollingWindows,
  computeBasicStats,
  computeEnsembleComparison,
  computePatchTokens,
  CONTEXT_LENGTH,
  detectResidualAnomalies,
  escapeCsvCell,
  evaluateChannelMetrics,
  evaluateMultivariateMetrics,
  fitChannelLength,
  formatEnsembleCsv,
  formatMultivariateForecastCsv,
  getScenarioById,
  imputeChannelLinear,
  measureChannelIndependence,
  NUM_CHANNELS,
  NUM_PATCHES,
  NUM_TOKENS,
  packPastValues,
  parseMultivariateInput,
  PATCH_LENGTH,
  PATCH_STRIDE,
  PREDICTION_LENGTH,
  SCENARIOS,
  seasonalNaiveForecast,
  splitScenarioWindow,
  TIMESTRAL_HORIZON,
  TIMESTRAL_NQ,
  TIMESTRAL_Q_IDX,
  unpackPredictions,
} from "../models/granite-timeseries-patchtst/patchtst-core.mjs";
import {
  PatchTSTEngine,
  TimestralStageClient,
} from "../models/granite-timeseries-patchtst/patchtst.js";

const __dirname = dirname(fileURLToPath(import.meta.url));
const ROOT = join(__dirname, "..");
const MODEL_DIR = join(ROOT, "models", "granite-timeseries-patchtst");

// ── Mock Worker for lifecycle & FIFO unit tests ──

class FakeWorker {
  constructor() {
    this.listeners = new Map();
    this.posted = [];
    this.terminated = false;
  }
  addEventListener(type, fn) {
    if (!this.listeners.has(type)) this.listeners.set(type, new Set());
    this.listeners.get(type).add(fn);
  }
  postMessage(data, transfer = []) {
    this.posted.push({ data, transfer });
  }
  emit(type, payload) {
    for (const fn of this.listeners.get(type) || []) fn(payload);
  }
  terminate() {
    this.terminated = true;
  }
}

test("config constants match live ibm-granite/granite-timeseries-patchtst config.json", () => {
  assert.equal(CONTEXT_LENGTH, 512);
  assert.equal(PREDICTION_LENGTH, 96);
  assert.equal(NUM_CHANNELS, 7);
  assert.equal(PATCH_LENGTH, 12);
  assert.equal(PATCH_STRIDE, 12);
  assert.equal(NUM_PATCHES, 42);
  assert.equal(NUM_TOKENS, 43);
});

test("all 4 deterministic 7-channel scenarios are finite and split cleanly", () => {
  assert.equal(SCENARIOS.length, 4);
  for (const sc of SCENARIOS) {
    assert.equal(sc.channels.length, 7);
    const split = splitScenarioWindow(sc);
    assert.equal(split.horizon, 96);
    assert.equal(split.contextByChannel.length, 7);
    assert.equal(split.holdoutByChannel.length, 7);
    for (let c = 0; c < 7; c++) {
      assert.equal(split.contextByChannel[c].length, 512);
      assert.equal(split.holdoutByChannel[c].length, 96);
      assert.ok(split.contextByChannel[c].every(Number.isFinite));
      assert.ok(split.holdoutByChannel[c].every(Number.isFinite));
    }
  }
  assert.equal(getScenarioById("unknown").id, SCENARIOS[0].id);
});

test("imputeChannelLinear and fitChannelLength handle gaps and short inputs cleanly", () => {
  const { values, imputedCount } = imputeChannelLinear([Number.NaN, 10, Number.NaN, 20, Number.NaN]);
  assert.equal(imputedCount, 3);
  assert.deepEqual(Array.from(values), [10, 10, 15, 20, 20]);

  const short = Float64Array.from({ length: 120 }, (_, i) => Math.sin(i / 6));
  const { values: fitted, paddedSteps } = fitChannelLength(short, 512);
  assert.equal(fitted.length, 512);
  assert.equal(paddedSteps, 392);
  // Tail of fitted must match original short input exactly
  for (let i = 0; i < 120; i++) {
    assert.equal(fitted[392 + i], short[i]);
  }
});

test("packPastValues handles 1-to-7 channels, discloses padding, and unpackPredictions round-trips", () => {
  const ch0 = Float64Array.from({ length: 512 }, (_, t) => 100 + t * 0.1);
  const ch1 = Float64Array.from({ length: 512 }, (_, t) => 50 - t * 0.05);
  const packed = packPastValues([ch0, ch1]);
  assert.deepEqual(packed.dims, [1, 512, 7]);
  assert.equal(packed.pastValues.length, 512 * 7);
  assert.equal(packed.activeChannelCount, 2);
  assert.deepEqual(packed.paddedChannelIndices, [2, 3, 4, 5, 6]);
  assert.equal(packed.paddedSteps, 0);
  // Row-major [1, 512, 7]: index = t * 7 + c
  assert.ok(Math.abs(packed.pastValues[10 * 7 + 0] - ch0[10]) < 1e-4);
  assert.ok(Math.abs(packed.pastValues[10 * 7 + 1] - ch1[10]) < 1e-4);

  // Round-trip unpackPredictions
  const flatPred = new Float32Array(96 * 7);
  for (let h = 0; h < 96; h++) {
    for (let c = 0; c < 7; c++) flatPred[h * 7 + c] = c * 100 + h;
  }
  const { byChannel, nanCount } = unpackPredictions(flatPred);
  assert.equal(nanCount, 0);
  assert.equal(byChannel.length, 7);
  assert.equal(byChannel[3][42], 342);
});

test("computePatchTokens produces 42 patches + 1 CLS token with exact 8-step remainder", () => {
  const ch = Float64Array.from({ length: 512 }, (_, t) => 20 + 5 * Math.sin((2 * Math.PI * t) / 24));
  const info = computePatchTokens(ch);
  assert.equal(info.numPatches, 42);
  assert.equal(info.numTokensWithCls, 43);
  assert.equal(info.unusedTailSteps, 8);
  assert.equal(info.patches.length, 42);
  assert.equal(info.patches[0].start, 0);
  assert.equal(info.patches[0].end, 11);
  assert.equal(info.patches[41].start, 492);
  assert.equal(info.patches[41].end, 503);
});

test("seasonalNaiveForecast, evaluateMultivariateMetrics, and measureChannelIndependence compute accurate metrics", () => {
  const sc = getScenarioById("ett-grid");
  const split = splitScenarioWindow(sc);
  const packed = packPastValues(split.contextByChannel);
  const naive = seasonalNaiveForecast(packed.context7, 96, 24);
  assert.equal(naive.length, 7);
  assert.equal(naive[0].length, 96);

  // Perfect forecast has MAE = 0
  const perfect = evaluateChannelMetrics(split.holdoutByChannel[0], split.holdoutByChannel[0], naive[0]);
  assert.equal(perfect.mae, 0);
  assert.equal(perfect.rmse, 0);

  // Shock + channel independence check
  const shocked = applyChannelShock(packed.pastValues, 0, {
    kind: "spike",
    sigma: 3.0,
    channelStd: packed.channelStats[0].std,
    startStep: 464,
    endStep: 511,
  });
  let diffCh0 = 0;
  let diffCh1 = 0;
  for (let t = 0; t < 512; t++) {
    diffCh0 = Math.max(diffCh0, Math.abs(shocked[t * 7 + 0] - packed.pastValues[t * 7 + 0]));
    diffCh1 = Math.max(diffCh1, Math.abs(shocked[t * 7 + 1] - packed.pastValues[t * 7 + 1]));
  }
  assert.ok(diffCh0 > 1);
  assert.equal(diffCh1, 0);

  // Simulate perturbed predictions where only ch 0 moved
  const baseByCh = split.holdoutByChannel.map((a) => Float32Array.from(a));
  const pertByCh = baseByCh.map((a, idx) =>
    idx === 0 ? Float32Array.from(a, (v) => v + 10) : Float32Array.from(a),
  );
  const ind = measureChannelIndependence(baseByCh, pertByCh, 0, packed.channelStats);
  assert.ok(ind.targetMaxDelta > 9.9);
  assert.equal(ind.maxOtherNormPct, 0);

  const mv = evaluateMultivariateMetrics(split.holdoutByChannel, baseByCh, naive, 7);
  assert.equal(mv.activeCount, 7);
  assert.ok(mv.meanSmape < 1e-4);
});

test("detectResidualAnomalies flags strong positive and negative shocks", () => {
  const pred = Float64Array.from({ length: 96 }, () => 50);
  const actual = Float64Array.from({ length: 96 }, (_, i) => (i === 20 ? 90 : (i === 40 ? 15 : 50.2)));
  const det = detectResidualAnomalies(actual, pred, 5.0, { warnZ: 2.0, critZ: 3.0 });
  assert.ok(det.critCount >= 2);
  assert.equal(det.anomalies[0].step, 21);
  assert.equal(det.anomalies[0].severity, "critical");
});

test("computeEnsembleComparison aligns PatchTST with Timestral-5M 21 quantiles", () => {
  const actual = Float64Array.from({ length: 32 }, (_, i) => 100 + i * 0.5);
  const ptPred = Float32Array.from({ length: 96 }, (_, i) => 101 + i * 0.5);
  const tmQ = new Float32Array(TIMESTRAL_HORIZON * TIMESTRAL_NQ);
  for (let i = 0; i < TIMESTRAL_HORIZON; i++) {
    const base = i * TIMESTRAL_NQ;
    const mid = 99 + i * 0.5;
    tmQ[base + TIMESTRAL_Q_IDX.p05] = mid - 6;
    tmQ[base + TIMESTRAL_Q_IDX.p10] = mid - 4;
    tmQ[base + TIMESTRAL_Q_IDX.p50] = mid;
    tmQ[base + TIMESTRAL_Q_IDX.p90] = mid + 4;
    tmQ[base + TIMESTRAL_Q_IDX.p95] = mid + 6;
  }
  const cmp = computeEnsembleComparison(ptPred, tmQ, actual, 32);
  assert.equal(cmp.horizon, 32);
  assert.equal(cmp.meanAbsDivergence, 2);
  assert.equal(cmp.inside80Rate, 1);
  assert.equal(cmp.inside95Rate, 1);
  // 50/50 average of (actual + 1) and (actual - 1) hits actual with 0 MAE!
  assert.ok(cmp.ensembleMetrics.mae < 1e-6);
});

test("parseMultivariateInput parses CSV with timestamps, TSV, and JSON shapes", () => {
  const csvLines = ["timestamp,cpu,mem,lat"];
  for (let i = 0; i < 24; i++) {
    csvLines.push(`2026-01-01T${String(i).padStart(2, "0")}:00Z,${30 + i},${50 + i * 0.5},${12 + i * 0.2}`);
  }
  const res = parseMultivariateInput(csvLines.join("\n"));
  assert.equal(res.rowCount, 24);
  assert.equal(res.activeChannelCount, 3);
  assert.deepEqual(res.channels.map((c) => c.name), ["cpu", "mem", "lat"]);

  const jsonObj = Array.from({ length: 20 }, (_, i) => ({ ts: `t${i}`, a: i * 2, b: i * 3 }));
  const jRes = parseMultivariateInput(JSON.stringify(jsonObj));
  assert.equal(jRes.activeChannelCount, 2);
  assert.equal(jRes.rowCount, 20);

  assert.throws(() => parseMultivariateInput(""), /empty/i);
  assert.throws(() => parseMultivariateInput("a,b\n1,2\n3,4"), /at least 16/i);
});

test("CSV exporters neutralize OWASP formula injection while preserving signed numbers", () => {
  assert.equal(escapeCsvCell("=CMD|' /C calc'!A0"), "'=CMD|' /C calc'!A0");
  assert.equal(escapeCsvCell("+SUM(A1:A2)"), "'+SUM(A1:A2)");
  assert.equal(escapeCsvCell("@HYPERLINK(\"x\")"), "\"'@HYPERLINK(\"\"x\"\")\"");
  assert.equal(escapeCsvCell("-12.34"), "-12.34");
  assert.equal(escapeCsvCell(-42.5), "-42.5");

  const csv = formatMultivariateForecastCsv({
    channelNames: ["=EVIL", "OT"],
    predByChannel: [new Float32Array([1.2, 2.3]), new Float32Array([25.1, 25.4])],
    actualByChannel: [new Float32Array([1.0, 2.0]), new Float32Array([25.0, 25.5])],
    horizon: 2,
    activeCount: 2,
    scenarioTitle: "+FormulaName",
  });
  assert.ok(csv.includes("'=EVIL_forecast"));
  assert.ok(csv.includes("'+FormulaName"));

  const ensCsv = formatEnsembleCsv({
    steps: [{
      step: 1,
      actual: 10,
      patchtst: 10.5,
      timestralP50: 9.8,
      ensemble: 10.15,
      timestralP10: 8.5,
      timestralP90: 11.2,
      timestralP05: 8.0,
      timestralP95: 11.8,
      divergence: 0.7,
      inside80: true,
    }],
  }, { datasetTitle: "=Inject", channelLabel: "OT" });
  assert.ok(ensCsv.includes("'=Inject"));
});

test("PatchTSTEngine enforces FIFO serialization, coalesced load, error teardown, and err.isDisposed on dispose", async () => {
  const workers = [];
  const engine = new PatchTSTEngine({
    workerFactory: () => {
      const w = new FakeWorker();
      workers.push(w);
      return w;
    },
  });

  // Coalesced load()
  const pLoad1 = engine.load();
  const pLoad2 = engine.load();
  assert.equal(workers.length, 1);
  assert.equal(workers[0].posted.filter((m) => m.data.type === "load").length, 1);

  workers[0].emit("message", { data: { type: "ready", device: "wasm", dtype: "q8" } });
  await Promise.all([pLoad1, pLoad2]);
  assert.equal(engine.ready, true);

  // FIFO: two concurrent forecast calls must only dispatch one until first resolves
  const past = new Float32Array(512 * 7);
  const f1 = engine.forecast(past);
  const f2 = engine.forecast(past);
  const forecastMsgs1 = workers[0].posted.filter((m) => m.data.type === "forecast");
  assert.equal(forecastMsgs1.length, 1);

  const firstId = forecastMsgs1[0].data.id;
  // Stale ID is ignored
  workers[0].emit("message", {
    data: { type: "result", mode: "forecast", id: 9999, predictions: new Float32Array(96 * 7) },
  });
  // Resolve first -> dispatches second
  workers[0].emit("message", {
    data: { type: "result", mode: "forecast", id: firstId, predictions: new Float32Array(96 * 7), inferMs: 11 },
  });
  const r1 = await f1;
  assert.equal(r1.byChannel.length, 7);
  const forecastMsgs2 = workers[0].posted.filter((m) => m.data.type === "forecast");
  assert.equal(forecastMsgs2.length, 2);

  // Dispose immediately rejects in-flight f2 with err.isDisposed = true and terminates worker
  engine.dispose("user release");
  await assert.rejects(f2, (err) => err?.isDisposed === true);
  assert.equal(workers[0].terminated, true);

  // Retry after fatal error spawns a fresh worker
  const pRetry = engine.load();
  assert.equal(workers.length, 2);
  workers[1].emit("error", { message: "boom" });
  await assert.rejects(pRetry, /boom/);
  assert.equal(workers[1].terminated, true);
});

test("TimestralStageClient enforces FIFO serialization and clean dispose", async () => {
  const workers = [];
  const client = new TimestralStageClient({
    workerFactory: () => {
      const w = new FakeWorker();
      workers.push(w);
      return w;
    },
  });
  const pL = client.load();
  workers[0].emit("message", { data: { type: "ready", device: "wasm" } });
  await pL;

  const f1 = client.forecast([1, 2, 3, 4]);
  const f2 = client.forecast([5, 6, 7, 8]);
  assert.equal(workers[0].posted.filter((m) => m.data.type === "forecast").length, 1);

  client.dispose("stage 2 released");
  await assert.rejects(f1, (err) => err?.isDisposed === true);
  await assert.rejects(f2, (err) => err?.isDisposed === true);
  assert.equal(workers[0].terminated, true);
});

test("source hygiene across all 5 routes & modules (zero innerHTML, zero raw hex, literal modelIds, design tokens)", () => {
  const routes = [
    "index.html",
    "basics/index.html",
    "practical/index.html",
    "wild/index.html",
    "multi-model/index.html",
  ];
  const allFiles = [...routes, "worker.js", "patchtst.js", "patchtst-core.mjs"];

  for (const rel of allFiles) {
    const src = readFileSync(join(MODEL_DIR, rel), "utf8");
    assert.equal(/\.\s*innerHTML\b/.test(src), false, `${rel} must never use .innerHTML`);
    assert.equal(/var\(--(?:ok|err)\)/.test(src), false, `${rel} must use --good/--bad, never --ok/--err`);
    assert.equal(/@(?:latest|main|next|canary)\b/.test(src), false, `${rel} must have zero non-semver @ markers`);
  }

  for (const rel of routes) {
    const html = readFileSync(join(MODEL_DIR, rel), "utf8");
    assert.match(html, /<main[\s>]/, `${rel} missing <main>`);
    assert.match(html, /class="crumbs"/, `${rel} missing <nav class="crumbs">`);
    assert.match(html, /class="ladder-nav"/, `${rel} missing .ladder-nav`);
    assert.match(html, /createModelLoader\s*\(/, `${rel} missing createModelLoader`);
    assert.match(html, /modelId:\s*"onnx-community\/granite-timeseries-patchtst"/, `${rel} must use literal modelId`);
    assert.match(html, /min-block-size:\s*44px/, `${rel} must enforce 44px tap targets`);

    // Check zero raw hex inside <style> blocks
    const styleMatch = html.match(/<style>([\s\S]*?)<\/style>/);
    if (styleMatch) {
      assert.equal(/#[0-9a-fA-F]{3,8}\b/.test(styleMatch[1]), false, `${rel} <style> must use design tokens, zero raw hex`);
    }
    if (html.includes('type="file"')) {
      assert.match(html, /:focus-within/, `${rel} file input label must have :focus-within ring`);
      assert.match(html, /:has\(:focus-visible\)/, `${rel} file input label must have :has(:focus-visible) ring`);
    }
  }

  // Multi-model must reuse ../timestral-5m/worker.js and literal Timestral-5M modelId
  const mmHtml = readFileSync(join(MODEL_DIR, "multi-model/index.html"), "utf8");
  assert.match(mmHtml, /modelId:\s*"onnx-community\/Timestral-5M-ONNX"/);
  const ptJs = readFileSync(join(MODEL_DIR, "patchtst.js"), "utf8");
  assert.match(ptJs, /\.\.\/timestral-5m\/worker\.js/);

  // Worker must use literal from_pretrained("onnx-community/granite-timeseries-patchtst") and shared TRANSFORMERS_URL
  const workerSrc = readFileSync(join(MODEL_DIR, "worker.js"), "utf8");
  assert.match(workerSrc, /from\s+"\.\.\/\.\.\/lib\/webai\.js"/);
  assert.match(workerSrc, /from_pretrained\s*\(\s*"onnx-community\/granite-timeseries-patchtst"/);
  assert.match(workerSrc, /cancelledByEpoch/);
  assert.match(workerSrc, /\.dispose\?\.\(\)/);
});

test("conformance.json and _questions.json are schema-valid and no acceptance.json is committed", () => {
  const suite = JSON.parse(readFileSync(join(MODEL_DIR, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(suite), []);

  const critique = JSON.parse(readFileSync(join(MODEL_DIR, "_questions.json"), "utf8"));
  assert.deepEqual(validateCritique(critique), []);
  for (const g of critique.followUpGoals) {
    assert.ok(["additive-demo", "targeted-fix"].includes(g.kind), `Invalid followUpGoal kind: ${g.kind}`);
  }
  assert.equal(existsSync(join(MODEL_DIR, "acceptance.json")), false);
});

test("evaluateMultivariateMetrics returns null meanSmape on empty holdouts and buildRollingWindows clamps short 16-40 row CSVs", () => {
  const emptyMv = evaluateMultivariateMetrics([[], []], [new Float32Array(96), new Float32Array(96)], null, 2);
  assert.equal(emptyMv.meanSmape, null);
  assert.equal(emptyMv.meanSkillGain, null);

  for (const totalLen of [16, 20, 40, 240, 720]) {
    const wins = buildRollingWindows(totalLen);
    assert.ok(wins.length >= 1 && wins.length <= 3, `expected 1..3 windows for len=${totalLen}`);
    for (const w of wins) {
      assert.ok(w.splitIndex > 0 && w.splitIndex < totalLen, `splitIndex=${w.splitIndex} out of bounds for len=${totalLen}`);
      assert.ok(w.horizon >= 1 && w.splitIndex + w.horizon <= totalLen, `holdout out of bounds for len=${totalLen}`);
    }
  }
});

test("version-pin hygiene across all files including _questions.json and exact Show the code line boundaries", () => {
  const files = [
    "index.html",
    "basics/index.html",
    "practical/index.html",
    "wild/index.html",
    "multi-model/index.html",
    "worker.js",
    "patchtst.js",
    "patchtst-core.mjs",
    "conformance.json",
    "_questions.json",
  ];
  // Match audit-model-currency.mjs exact token class: [^/ \t"'<>`]+
  const pinRe = /@huggingface\/transformers@([^/\s"'<>`]+)/g;
  for (const rel of files) {
    const src = readFileSync(join(MODEL_DIR, rel), "utf8");
    for (const m of src.matchAll(pinRe)) {
      assert.equal(m[1], "3.7.5", `${rel} captured unexpected transformers pin "${m[1]}"`);
    }
  }

  // Verify every Show the code data-lines slice starts cleanly and ends on a closing brace (no trailing /** spillover)
  const scRoutes = ["index.html", "basics/index.html"];
  for (const rel of scRoutes) {
    const html = readFileSync(join(MODEL_DIR, rel), "utf8");
    const detailsRe = /<details[^>]*class="show-code"[^>]*data-src="([^"]+)"[^>]*data-lines="(\d+)-(\d+)"/g;
    for (const m of html.matchAll(detailsRe)) {
      const targetRel = m[1].replace(/^\/web-ai-showcase\//, "");
      const targetLines = readFileSync(join(ROOT, targetRel), "utf8").split(/\r?\n/);
      const start = Number(m[2]);
      const end = Number(m[3]);
      const firstLine = (targetLines[start - 1] || "").trim();
      const lastLine = (targetLines[end - 1] || "").trim();
      assert.ok(firstLine.length > 0 && !firstLine.startsWith("*"), `${rel} ${targetRel}:${start}-${end} bad start: "${firstLine}"`);
      assert.equal(lastLine, "}", `${rel} ${targetRel}:${start}-${end} should end cleanly on "}", got "${lastLine}"`);
    }
  }
});
