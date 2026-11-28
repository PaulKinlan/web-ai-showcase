import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  applyMissingDropout,
  buildExecutiveTelemetryBrief,
  CONTEXT,
  detectQuantileAnomalies,
  escapeCsvCell,
  evaluateBacktest,
  extractHorizonSummary,
  finishForecast,
  finishForecastDetailed,
  formatForecastCsv,
  formatForecastJson,
  getPresetById,
  HORIZON,
  LICENSE_ATTRIBUTION,
  LICENSE_NAME,
  MODEL_REPO,
  NP,
  NQ,
  padContext,
  parseSeriesInput,
  prepareRows,
  QUANTILE_INDEX,
  QUANTILE_KNOTS,
  scoreUnpredictabilityGame,
  SIGNAL_PRESETS,
  TOKENS,
  UPSTREAM_REPO,
} from "../models/timestral-5m/timestral-core.mjs";
import { TimestralEngine, ZeroShotRiskStageClient } from "../models/timestral-5m/timestral.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");

test("prepareRows reproduces exact Timestral causal float64 Welford + asinh normalization, missing masks, and R=2 sign-flip layout", () => {
  assert.equal(CONTEXT, 512);
  assert.equal(HORIZON, 32);
  assert.equal(NP, 16);
  assert.equal(TOKENS, 17);
  assert.equal(NQ, 21);
  assert.equal(QUANTILE_KNOTS.length, 21);
  assert.equal(QUANTILE_KNOTS[0], 0.01);
  assert.equal(QUANTILE_KNOTS[10], 0.5);
  assert.equal(QUANTILE_KNOTS[20], 0.99);

  // Right-alignment & NaN preservation in padContext (including null and "" never coercing to 0!)
  const short = [10, null, "", 20, Number.NaN, 40];
  const padded = padContext(short);
  assert.equal(padded.length, CONTEXT);
  assert.ok(Number.isNaN(padded[0]));
  assert.ok(Number.isNaN(padded[CONTEXT - 7]));
  assert.equal(padded[CONTEXT - 6], 10);
  assert.ok(Number.isNaN(padded[CONTEXT - 5]));
  assert.ok(Number.isNaN(padded[CONTEXT - 4]));
  assert.equal(padded[CONTEXT - 3], 20);
  assert.ok(Number.isNaN(padded[CONTEXT - 2]));
  assert.equal(padded[CONTEXT - 1], 40);

  // applyMissingDropout also preserves null/"" as NaN instead of coercing to 0
  const dropNone = applyMissingDropout([10, null, "", 40], "none");
  assert.equal(dropNone[0], 10);
  assert.ok(Number.isNaN(dropNone[1]));
  assert.ok(Number.isNaN(dropNone[2]));
  assert.equal(dropNone[3], 40);

  const prep = prepareRows(short);
  assert.equal(prep.scaled.length, 2 * CONTEXT);
  assert.equal(prep.missing.length, 2 * CONTEXT);
  assert.equal(prep.timeMask.length, 2 * TOKENS * TOKENS);
  assert.equal(prep.variateMask.length, TOKENS * 4);
  assert.equal(prep.positions.length, 2 * TOKENS);
  assert.equal(prep.observedCount, 3);
  assert.equal(prep.missingCount, CONTEXT - 3);
  assert.equal(prep.nonnegative, true);
  assert.equal(prep.validPatchCount, 1);
  assert.equal(prep.firstObservedPatch, 15);

  // Symmetric sign-flip invariant: row 1 loc = -row 0 loc, same scale, scaled[1, t] == -scaled[0, t]
  assert.ok(Math.abs(prep.loc[0] + prep.loc[1]) < 1e-5);
  assert.ok(Math.abs(prep.scale[0] - prep.scale[1]) < 1e-5);
  for (let t = 0; t < CONTEXT; t++) {
    assert.equal(prep.missing[t], prep.missing[CONTEXT + t]);
    assert.ok(Math.abs(prep.scaled[t] + prep.scaled[CONTEXT + t]) < 1e-5);
    if (prep.missing[t] === 1) {
      assert.equal(prep.scaled[t], 0);
      assert.equal(prep.scaled[CONTEXT + t], 0);
    }
  }

  // Exact positions: token index minus firstObservedPatch (15)
  assert.equal(prep.positions[0], -15n);
  assert.equal(prep.positions[15], 0n);
  assert.equal(prep.positions[16], 1n);

  // Forecast token (q=16) attends to keyValid patch 15 and itself (16), not empty left-pad patches (0..14)
  assert.equal(prep.timeMask[16 * TOKENS + 0], 0);
  assert.equal(prep.timeMask[16 * TOKENS + 15], 1);
  assert.equal(prep.timeMask[16 * TOKENS + 16], 1);

  // variateMask is 2x2 identity [1,0,0,1] for every token
  for (let s = 0; s < TOKENS; s++) {
    assert.deepEqual(Array.from(prep.variateMask.subarray(s * 4, s * 4 + 4)), [1, 0, 0, 1]);
  }
});

test("finishForecastDetailed and finishForecast accurately denormalize sinh, average symmetric [+x, -x], clip nonnegative, and reject NaNs", () => {
  const ctx = Array.from({ length: 64 }, (_, i) => 100 + i * 0.5);
  const prep = prepareRows(ctx);

  // Construct synthetic normalized predictions where row 0 = +z and row 1 = -z (mirrored)
  const preds = new Float32Array(2 * HORIZON * NQ);
  for (let h = 0; h < HORIZON; h++) {
    for (let j = 0; j < NQ; j++) {
      const z = (j - 10) * 0.05 + h * 0.01;
      preds[(0 * HORIZON + h) * NQ + j] = z;
      // Slightly perturbed mirrored negative row to test real averaging & divergence stats
      preds[(1 * HORIZON + h) * NQ + (NQ - 1 - j)] = -(z + 0.02);
    }
  }

  const detailed = finishForecastDetailed(preds, prep, { symmetric: true, clipNonnegative: true });
  assert.equal(detailed.quantiles.length, HORIZON * NQ);
  assert.ok(detailed.signFlipDivergence.meanAbsMedianDiff > 0);
  // Symmetric median should lie strictly between +x and mirrored -x branches
  const p50Sym = detailed.quantiles[QUANTILE_INDEX.p50];
  const p50Pos = detailed.posQuantiles[QUANTILE_INDEX.p50];
  const p50Neg = detailed.negQuantiles[QUANTILE_INDEX.p50];
  assert.ok(Math.abs(p50Sym - 0.5 * (p50Pos + p50Neg)) < 1e-6);

  // Non-negative clipping triggers when context is non-negative and raw prediction dips below 0
  const negPreds = new Float32Array(2 * HORIZON * NQ);
  negPreds.fill(-20);
  const clipped = finishForecast(negPreds, prep, { symmetric: false, clipNonnegative: true });
  assert.equal(clipped[0], 0);

  // Degenerate NaN in ONNX output throws cleanly
  const badPreds = preds.slice();
  badPreds[15] = Number.NaN;
  assert.throws(() => finishForecast(badPreds, prep), /NaN/);
});

test("extractHorizonSummary, evaluateBacktest, detectQuantileAnomalies, scoreUnpredictabilityGame, and buildExecutiveTelemetryBrief compute accurate metrics", () => {
  const q = new Float64Array(HORIZON * NQ);
  for (let h = 0; h < HORIZON; h++) {
    const center = 100 + h;
    for (let j = 0; j < NQ; j++) {
      // Spread +/- 10 across p01..p99; p10 = center - 8, p90 = center + 8
      q[h * NQ + j] = center + (QUANTILE_KNOTS[j] - 0.5) * 20;
    }
  }

  const summary = extractHorizonSummary(q, { horizon: 24 });
  assert.equal(summary.horizon, 24);
  assert.equal(summary.nanCount, 0);
  assert.equal(summary.startMedian, 100);
  assert.equal(summary.endMedian, 123);
  assert.equal(summary.delta, 23);
  assert.ok(Math.abs(summary.meanWidth80 - 16) < 1e-6);

  // Ground truth closely matching p50 except two injected shocks (+25 at step 5, -30 at step 12)
  const actual = Array.from({ length: 24 }, (_, h) => 100 + h);
  actual[4] += 25;
  actual[11] -= 30;

  const bt = evaluateBacktest(actual, q, 99);
  assert.equal(bt.evaluatedSteps, 24);
  assert.ok(bt.mae > 2 && bt.mae < 3);
  assert.ok(bt.naiveMae > bt.mae);
  assert.ok(bt.skillMultiplier > 3);
  assert.ok(bt.crps > 0);
  assert.ok(Math.abs(bt.coverage80 - 22 / 24) < 1e-6);

  const anom = detectQuantileAnomalies(actual, q);
  assert.equal(anom.breaches80, 2);
  assert.equal(anom.breaches95, 2);
  assert.ok(anom.maxAbsZ > 4);
  assert.equal(anom.anomalies.length, 2);
  assert.equal(anom.anomalies[0].step, 5);
  assert.equal(anom.anomalies[0].severity, "critical-95");

  // Unpredictability game: completely wild future beats 80% & 95% bands -> high score
  const wildFuture = Array.from({ length: 32 }, (_, h) => 100 + h + (h % 2 === 0 ? 40 : -40));
  const gameWild = scoreUnpredictabilityGame(wildFuture, q);
  assert.equal(gameWild.escaped80, 32);
  assert.equal(gameWild.escaped95, 32);
  assert.ok(gameWild.score >= 82);
  assert.equal(gameWild.rank, "Uncatchable");

  // Predictable future staying on p50 -> low score
  const tameFuture = Array.from({ length: 32 }, (_, h) => 100 + h);
  const gameTame = scoreUnpredictabilityGame(tameFuture, q);
  assert.equal(gameTame.escaped80, 0);
  assert.equal(gameTame.score, 0);
  assert.equal(gameTame.rank, "Clockwork");

  const brief = buildExecutiveTelemetryBrief({
    presetLabel: "Web Traffic",
    unit: "req/s",
    context: [95, 98, 99],
    summary,
    anomalyInfo: anom,
    backtest: bt,
  });
  assert.match(brief, /Web Traffic/);
  assert.match(brief, /critical 95%-band shock breaches/);
  assert.match(brief, /MAE/);
});

test("SIGNAL_PRESETS, applyMissingDropout, parseSeriesInput, and formula-safe RFC 4180 CSV/JSON export handle edge cases", () => {
  assert.equal(SIGNAL_PRESETS.length, 5);
  const grid = getPresetById("grid-energy");
  assert.equal(grid.context.length, 256);
  assert.equal(grid.truth.length, 32);

  const missingPreset = getPresetById("missing-gap");
  assert.ok(missingPreset.context.some((v) => Number.isNaN(v)));

  const drop30 = applyMissingDropout(grid.context, "random-30", 1337);
  const dropCount = drop30.filter((v) => Number.isNaN(v)).length;
  assert.ok(dropCount > 40 && dropCount < 120);
  assert.ok(drop30.some(Number.isFinite));

  const dropBlock = applyMissingDropout(grid.context, "block-32", 1337);
  assert.equal(dropBlock.filter((v) => Number.isNaN(v)).length, 32);

  // CSV with timestamp + missing cells
  const csvInput = [
    "timestamp,demand_mw",
    "2026-01-01,100.5",
    "2026-01-02,102.1",
    "2026-01-03,NaN",
    "2026-01-04,104.0",
    "2026-01-05,105.2",
    "2026-01-06,",
    "2026-01-07,108.4",
    "2026-01-08,109.1",
    "2026-01-09,110.0",
    "2026-01-10,111.5",
  ].join("\n");
  const parsedCsv = parseSeriesInput(csvInput);
  assert.equal(parsedCsv.label, "demand_mw");
  assert.equal(parsedCsv.values.length, 10);
  assert.equal(parsedCsv.missingCount, 2);
  assert.ok(Number.isNaN(parsedCsv.values[2]));
  assert.ok(Number.isNaN(parsedCsv.values[5]));

  // JSON array with nulls
  const parsedJson = parseSeriesInput("[10, 12, null, 15, 16, 18, 20, 22, 24]");
  assert.equal(parsedJson.values.length, 9);
  assert.equal(parsedJson.missingCount, 1);

  assert.throws(() => parseSeriesInput(""), /empty/i);
  assert.throws(() => parseSeriesInput("1,2,3"), /at least 8/i);

  // Formula-safe RFC 4180 CSV escaping (OWASP CSV injection defense)
  assert.equal(escapeCsvCell("=SUM(A1:A5)"), "'=SUM(A1:A5)");
  assert.equal(escapeCsvCell("+1+1"), "'+1+1");
  assert.equal(escapeCsvCell("-cmd|' /C calc'!A0"), "'-cmd|' /C calc'!A0");
  assert.equal(escapeCsvCell('@HYPERLINK("http://x")'), "\"'@HYPERLINK(\"\"http://x\"\")\"");
  assert.equal(escapeCsvCell("  =cmd"), "'  =cmd");
  assert.equal(escapeCsvCell("\t=1+1"), "'\t=1+1");
  assert.equal(escapeCsvCell("\r\nplain"), "\"'\r\nplain\"");
  assert.equal(escapeCsvCell('plain, with "quotes"'), '"plain, with ""quotes"""');

  const q = new Float64Array(HORIZON * NQ).fill(42);
  const summary = extractHorizonSummary(q, { horizon: 4 });
  const csvOut = formatForecastCsv(summary.steps, { seriesLabel: '=HYPERLINK("evil")', actual: [41, 42, 43, 44] });
  const lines = csvOut.trim().split("\r\n");
  assert.equal(lines.length, 5);
  assert.match(lines[0], /^step,series,actual,p01,p05,p10,p25,p50,p75,p90,p95,p99,width_80,width_95$/);
  assert.match(lines[1], /"'=HYPERLINK\(""evil""\)"/);

  const jsonOut = JSON.parse(formatForecastJson({ seriesLabel: "Grid", unit: "MW", summary, latencyMs: 23 }));
  assert.equal(jsonOut.upstreamModel, UPSTREAM_REPO);
  assert.equal(jsonOut.model, "onnx-community/Timestral-5M-ONNX");
  assert.equal(jsonOut.onnxRepo, MODEL_REPO);
  assert.match(jsonOut.license, /Mistral Modified MIT/);
  assert.match(jsonOut.license, /\$20 million\/month/);
  assert.equal(jsonOut.runtime, "onnxruntime-web@1.21.0");
});

test("TimestralEngine enforces coalesced load(), strict FIFO serialization, stale-id safety, error/Retry teardown, cancelBatch, and dispose(isDisposed)", async () => {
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

  const engine = new TimestralEngine({ workerFactory: (url) => new FakeWorker(url) });

  // 1) Coalesced load()
  const l1 = engine.load();
  const l2 = engine.load();
  assert.equal(workers.length, 1);
  assert.equal(workers[0].posted.filter((m) => m.type === "load").length, 1);

  // 2) Load-phase error terminates & clears worker so Retry spawns fresh worker
  workers[0].emit("message", { data: { type: "error", message: "HF CDN offline" } });
  await assert.rejects(l1, /HF CDN offline/);
  await assert.rejects(l2, /HF CDN offline/);
  assert.equal(workers[0].terminated, true);
  assert.equal(engine.worker, null);

  // 3) Worker "error" & "messageerror" events also tear down cleanly
  const l3 = engine.load();
  workers[1].emit("error", { message: "WASM instantiate failed" });
  await assert.rejects(l3, /WASM instantiate failed/);
  assert.equal(workers[1].terminated, true);

  const l4 = engine.load();
  workers[2].emit("messageerror", {});
  await assert.rejects(l4, /deserialization failed/i);
  assert.equal(workers[2].terminated, true);

  // 4) Retry spawns worker #4 and resolves ready
  const l5 = engine.load();
  assert.equal(workers.length, 4);
  workers[3].emit("message", { data: { type: "ready", device: "wasm" } });
  await l5;
  assert.equal(engine.ready, true);

  // 5) Strict FIFO outbound serialization
  const f1 = engine.forecast([1, 2, 3, 4]);
  const f2 = engine.forecast([5, 6, 7, 8]);
  const postedForecasts = () => workers[3].posted.filter((m) => m.type === "forecast");
  assert.equal(postedForecasts().length, 1);
  const firstId = postedForecasts()[0].id;

  // Stale ID ignored cleanly
  workers[3].emit("message", { data: { type: "result", id: 99999, inferMs: 1 } });
  assert.equal(postedForecasts().length, 1);

  workers[3].emit("message", { data: { type: "result", id: firstId, inferMs: 22 } });
  assert.equal((await f1).inferMs, 22);
  assert.equal(postedForecasts().length, 2);
  const secondId = postedForecasts()[1].id;
  workers[3].emit("message", { data: { type: "result", id: secondId, inferMs: 24 } });
  assert.equal((await f2).inferMs, 24);

  // 6) rollingBacktest + cancelBatch + dispose() tags isDisposed = true
  const b1 = engine.rollingBacktest([1, 2, 3, 4], [{ splitIndex: 2, horizon: 2 }]);
  const b2 = engine.rollingBacktest([1, 2, 3, 4], [{ splitIndex: 2, horizon: 2 }]);
  engine.cancelBatch(b2.jobId);
  assert.equal((await b2.promise).cancelled, true);

  engine.cancelBatch(b1.jobId);
  assert.ok(workers[3].posted.some((m) => m.type === "cancel" && m.id === b1.jobId));

  engine.dispose("Released mid-batch");
  await assert.rejects(b1.promise, (err) => err.isDisposed === true && /Released mid-batch/.test(err.message));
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

  workers[0].emit("message", { data: { type: "error", message: "Network failed" } });
  await assert.rejects(l1, /Network failed/);
  await assert.rejects(l2, /Network failed/);
  assert.equal(workers[0].terminated, true);

  const l3 = client.load();
  workers[1].emit("message", { data: { type: "ready", device: "wasm" } });
  await l3;

  const c1 = client.classify("Brief 1", ["surge", "steady"]);
  const c2 = client.classify("Brief 2", ["surge", "steady"]);
  const runs = () => workers[1].posted.filter((m) => m.type === "run");
  assert.equal(runs().length, 1);

  workers[1].emit("message", { data: { type: "result", id: runs()[0].id, scored: [{ label: "surge", score: 0.9 }], ms: 120 } });
  assert.equal((await c1).scored[0].label, "surge");
  assert.equal(runs().length, 2);

  client.dispose("Stage 2 released");
  await assert.rejects(c2, (err) => err.isDisposed === true && /Stage 2 released/.test(err.message));
  assert.equal(workers[1].terminated, true);
  assert.equal(client.worker, null);
});

test("All 5 Timestral-5M routes pass pin hygiene, literal modelId, license disclosure, zero hex, zero innerHTML, exact Show the code bounds, and valid metadata", () => {
  const dir = path.join(ROOT, "models/timestral-5m");
  const allFiles = [];
  const walk = (d) => {
    for (const ent of fs.readdirSync(d, { withFileTypes: true })) {
      const p = path.join(d, ent.name);
      if (ent.isDirectory()) walk(p);
      else allFiles.push(p);
    }
  };
  walk(dir);

  // No dangling acceptance.json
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

  // Zero raw hex in timestral.js
  const controllerJs = fs.readFileSync(path.join(dir, "timestral.js"), "utf8");
  assert.doesNotMatch(controllerJs, /#[0-9a-fA-F]{3,8}\b/, "timestral.js must use CSS tokens only (no raw hex)");

  // Worker checks: exact ORT 1.21.0 WASM ONLY (no WebGPU), literal modelId, loadEpoch, disposeEpoch, cancelledByEpoch, opQueue, session.release
  const worker = fs.readFileSync(path.join(dir, "worker.js"), "utf8");
  assert.match(worker, /onnxruntime-web@1\.21\.0\/dist\/ort\.wasm\.min\.mjs/);
  assert.doesNotMatch(worker, /ort\.webgpu\.min\.mjs/);
  assert.match(worker, /const MODEL_ID = "onnx-community\/Timestral-5M-ONNX"/);
  assert.match(worker, /loadEpoch/);
  assert.match(worker, /disposeEpoch/);
  assert.match(worker, /cancelledByEpoch/);
  assert.match(worker, /opQueue/);
  assert.match(worker, /release\?\.\(\)/);

  const routes = [
    "models/timestral-5m/index.html",
    "models/timestral-5m/basics/index.html",
    "models/timestral-5m/practical/index.html",
    "models/timestral-5m/wild/index.html",
    "models/timestral-5m/multi-model/index.html",
  ];
  for (const rel of routes) {
    const html = fs.readFileSync(path.join(ROOT, rel), "utf8");
    assert.match(html, /rel="canonical" href="https:\/\/webai\.show\/models\/timestral-5m\//);
    assert.match(html, /public\/styles\.css/);
    assert.match(html, /<main>/);
    assert.match(html, /class="ladder-nav"/);
    assert.match(html, /createModelLoader/);
    // Literal modelId at every createModelLoader call site
    assert.match(html, /modelId:\s*"onnx-community\/Timestral-5M-ONNX"/);
    assert.match(html, /onDispose:/);
    assert.match(html, /min-block-size:\s*44px/);
    // Prominent Mistral Modified MIT license disclosure on every route
    assert.match(html, /Mistral Modified MIT/);
    assert.match(html, /\$20\s*(?:M|million)/i);
    assert.match(html, /2026 - Mistral AI/);
    for (const m of html.matchAll(/<style>([\s\S]*?)<\/style>/g)) {
      assert.doesNotMatch(
        m[1],
        /#[0-9a-fA-F]{3,8}\b/,
        `${rel} <style> must use design-system tokens only (no raw hex)`,
      );
    }
  }

  // Multi-model per-stage decoupling + Promise.allSettled + drainQueuedRun + isDisposed suppression
  const multiHtml = fs.readFileSync(path.join(dir, "multi-model/index.html"), "utf8");
  assert.match(multiHtml, /let forecastSeq = 0;/);
  assert.match(multiHtml, /let nliSeq = 0;/);
  assert.match(multiHtml, /function drainQueuedRun\(/);
  assert.match(multiHtml, /Promise\.allSettled/);
  assert.match(multiHtml, /!err\?\.isDisposed/);
  assert.match(multiHtml, /modelId:\s*"Xenova\/nli-deberta-v3-xsmall"/);

  // Verify basics/ Show the code data-lines match exact complete function boundaries
  const basicsHtml = fs.readFileSync(path.join(dir, "basics/index.html"), "utf8");
  const coreLines = fs.readFileSync(path.join(dir, "timestral-core.mjs"), "utf8").split("\n");
  const workerLines = worker.split("\n");

  const coreMatch = basicsHtml.match(
    /data-src="\/web-ai-showcase\/models\/timestral-5m\/timestral-core\.mjs"[\s\S]*?data-lines="(\d+)-(\d+)"/,
  );
  assert.ok(coreMatch, "basics/index.html must include Show the code for timestral-core.mjs");
  const coreSlice = coreLines.slice(Number(coreMatch[1]) - 1, Number(coreMatch[2])).join("\n");
  assert.match(coreSlice, /^export function prepareRows/);
  assert.equal(coreSlice.trimEnd().endsWith("}"), true, "timestral-core.mjs slice must end on a complete function boundary");

  const workerMatch = basicsHtml.match(
    /data-src="\/web-ai-showcase\/models\/timestral-5m\/worker\.js"[\s\S]*?data-lines="(\d+)-(\d+)"/,
  );
  assert.ok(workerMatch, "basics/index.html must include Show the code for worker.js");
  const workerSlice = workerLines.slice(Number(workerMatch[1]) - 1, Number(workerMatch[2])).join("\n");
  assert.match(workerSlice, /^async function runForecast/);
  assert.match(workerSlice, /session\.run/);
  assert.equal(workerSlice.trimEnd().endsWith("}"), true, "worker.js slice must end on a complete function boundary");

  // Validate conformance.json and _questions.json (including valid followUpGoals schema)
  const suite = JSON.parse(fs.readFileSync(path.join(dir, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(suite), []);

  const critique = JSON.parse(fs.readFileSync(path.join(dir, "_questions.json"), "utf8"));
  assert.deepEqual(validateCritique(critique), []);
  assert.ok(Array.isArray(critique.followUpGoals) && critique.followUpGoals.length >= 1);
  for (const g of critique.followUpGoals) {
    assert.equal(typeof g.goal, "string");
    assert.equal(typeof g.kind, "string");
    assert.equal(typeof g.priority, "string");
  }
});
