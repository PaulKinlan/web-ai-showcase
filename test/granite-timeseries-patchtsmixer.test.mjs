// Comprehensive Node 22 unit, worker FIFO/epoch/dispose, OWASP CSV export, static hygiene,
// NON_LITERAL_STAGE_PATTERNS, vm.Script-balanced Show-the-code, and conformance/critique tests
// for models/granite-timeseries-patchtsmixer/.

import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, it } from "node:test";
import { fileURLToPath } from "node:url";
import vm from "node:vm";

import {
  applyExogenousAblation,
  applyStressRegime,
  BATCH_ASSETS,
  COMBINED_MULTI_SIZE_MB,
  computeBasicStats,
  computeModelComparison,
  computePatch16Tokens,
  CONFIG_BYTES,
  CONTEXT_LENGTH,
  D_MODEL,
  detectResidualAnomalies,
  DTYPE,
  escapeCsvCell,
  evaluateChannelMetrics,
  evaluateMultivariateMetrics,
  evaluateStressDelta,
  EXPANSION_FACTOR,
  FAMILY,
  fitChannelLength,
  formatBatchQueueCsv,
  formatMultiModelCsv,
  formatOverviewForecastCsv,
  formatStressAuditCsv,
  GATED_ATTN,
  getAssetById,
  getPresetById,
  HF_MODEL_ID,
  imputeChannelLinear,
  LICENSE,
  measureAblationShift,
  MIXER_MODE,
  MODALITY,
  MODEL_FILE,
  MODEL_SIZE_MB,
  NUM_CHANNELS,
  NUM_LAYERS,
  NUM_PATCHES,
  packPastValues,
  parseMultivariateInput,
  PATCH_LENGTH,
  PATCH_STRIDE,
  PREDICTION_LENGTH,
  PRESETS,
  REMAINDER_STEPS,
  REVISION_SHA,
  seasonalNaiveForecast,
  selectExogenousIndices,
  splitSeriesWindow,
  STAGE2_DTYPE,
  STAGE2_HF_ID,
  STAGE2_SIZE_MB,
  STRESS_REGIMES,
  TASK,
  TOTAL_BYTES,
  unpackPredictions,
  UPSTREAM_MODEL_ID,
  validateUploadFile,
  WEIGHTS_BYTES,
} from "../models/granite-timeseries-patchtsmixer/patchtsmixer-core.mjs";
import {
  PatchTSMixerEngine,
  PatchTSTStageClient,
} from "../models/granite-timeseries-patchtsmixer/patchtsmixer.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const REPO_ROOT = fileURLToPath(new URL("..", import.meta.url));
const MODEL_DIR = join(REPO_ROOT, "models", "granite-timeseries-patchtsmixer");

const ROUTE_FILES = [
  "index.html",
  "basics/index.html",
  "practical/index.html",
  "wild/index.html",
  "multi-model/index.html",
];

function createMockWorker() {
  const listeners = { message: [], error: [], messageerror: [] };
  const posted = [];
  let terminated = false;
  return {
    posted,
    get terminated() {
      return terminated;
    },
    addEventListener(type, fn) {
      listeners[type]?.push(fn);
    },
    postMessage(msg, transfer = []) {
      posted.push({ msg, transfer });
    },
    terminate() {
      terminated = true;
    },
    emit(type, payload) {
      for (const fn of [...(listeners[type] || [])]) {
        fn(type === "message" ? { data: payload } : payload);
      }
    },
  };
}

describe("granite-timeseries-patchtsmixer core config, presets, tensor packing & math", () => {
  it("matches live Hugging Face onnx-community/granite-timeseries-patchtsmixer config.json & blobs", () => {
    assert.equal(HF_MODEL_ID, "onnx-community/granite-timeseries-patchtsmixer");
    assert.equal(UPSTREAM_MODEL_ID, "ibm-granite/granite-timeseries-patchtsmixer");
    assert.equal(REVISION_SHA, "598e9a6739ec5fa8b3134e82102d000ad8171bc5");
    assert.equal(TASK, "time-series-forecasting");
    assert.equal(MODALITY, "tabular");
    assert.equal(FAMILY, "granite-timeseries-patchtsmixer");
    assert.equal(LICENSE, "apache-2.0");
    assert.equal(DTYPE, "int8");
    assert.equal(MODEL_FILE, "onnx/model_int8.onnx");
    assert.equal(WEIGHTS_BYTES, 293870);
    assert.equal(CONFIG_BYTES, 1229);
    assert.equal(TOTAL_BYTES, 295099);
    assert.equal(MODEL_SIZE_MB, 0.29);

    assert.equal(CONTEXT_LENGTH, 512);
    assert.equal(PREDICTION_LENGTH, 96);
    assert.equal(NUM_CHANNELS, 7);
    assert.equal(PATCH_LENGTH, 16);
    assert.equal(PATCH_STRIDE, 16);
    assert.equal(NUM_PATCHES, 32);
    assert.equal(REMAINDER_STEPS, 0);
    assert.equal(D_MODEL, 48);
    assert.equal(EXPANSION_FACTOR, 3);
    assert.equal(NUM_LAYERS, 2);
    assert.equal(GATED_ATTN, true);
    assert.equal(MIXER_MODE, "common_channel");

    assert.equal(STAGE2_HF_ID, "onnx-community/granite-timeseries-patchtst");
    assert.equal(STAGE2_DTYPE, "q8");
    assert.equal(STAGE2_SIZE_MB, 0.77);
    assert.equal(COMBINED_MULTI_SIZE_MB, 1.06);
  });

  it("provides 4 deterministic overview presets and 6 batch assets with finite 512+96 splits", () => {
    assert.equal(PRESETS.length, 4);
    assert.equal(BATCH_ASSETS.length, 6);
    assert.equal(getPresetById("missing").id, PRESETS[0].id);
    assert.equal(getAssetById("missing").id, BATCH_ASSETS[0].id);

    for (const asset of BATCH_ASSETS) {
      assert.equal(asset.channels.length, 7);
      const split = splitSeriesWindow(asset);
      assert.equal(split.horizon, 96);
      for (let c = 0; c < 7; c++) {
        assert.equal(split.contextByChannel[c].length, 512);
        assert.equal(split.holdoutByChannel[c].length, 96);
        assert.ok(split.contextByChannel[c].every(Number.isFinite));
        assert.ok(split.holdoutByChannel[c].every(Number.isFinite));
      }
    }
  });

  it("imputes gaps, fits short windows, packs [1, 512, 7] with padding disclosure, and unpacks [1, 96, 7]", () => {
    const imp = imputeChannelLinear([Number.NaN, 12, Number.NaN, 24, Number.NaN]);
    assert.equal(imp.imputedCount, 3);
    assert.deepEqual(Array.from(imp.values), [12, 12, 18, 24, 24]);

    const short = Float64Array.from({ length: 100 }, (_, i) => 10 + i * 0.5);
    const fit = fitChannelLength(short, 512);
    assert.equal(fit.values.length, 512);
    assert.equal(fit.paddedSteps, 412);
    assert.equal(fit.values[511], short[99]);

    const ch0 = Float64Array.from({ length: 512 }, (_, t) => 50 + t * 0.1);
    const ch1 = Float64Array.from({ length: 512 }, (_, t) => 20 - t * 0.02);
    const packed = packPastValues([ch0, ch1]);
    assert.deepEqual(packed.dims, [1, 512, 7]);
    assert.equal(packed.pastValues.length, 512 * 7);
    assert.equal(packed.activeChannelCount, 2);
    assert.deepEqual(packed.paddedChannelIndices, [2, 3, 4, 5, 6]);
    assert.ok(Math.abs(packed.pastValues[15 * 7 + 0] - ch0[15]) < 1e-4);
    assert.ok(Math.abs(packed.pastValues[15 * 7 + 1] - ch1[15]) < 1e-4);

    const flat = new Float32Array(96 * 7);
    for (let h = 0; h < 96; h++) {
      for (let c = 0; c < 7; c++) flat[h * 7 + c] = c * 1000 + h;
    }
    const unpacked = unpackPredictions(flat);
    assert.equal(unpacked.nanCount, 0);
    assert.equal(unpacked.byChannel.length, 7);
    assert.equal(unpacked.byChannel[5][42], 5042);
  });

  it("computes exact 32 Patch-16 context tokens with 0 remainder and measures 1-vs-3 exogenous ablation", () => {
    const sc = getPresetById("ett-grid");
    const split = splitSeriesWindow(sc);
    const packed = packPastValues(split.contextByChannel);

    const tok = computePatch16Tokens(packed.context7[6]);
    assert.equal(tok.numPatches, 32);
    assert.equal(tok.patchLength, 16);
    assert.equal(tok.remainderSteps, 0);
    assert.equal(tok.patches[0].start, 0);
    assert.equal(tok.patches[0].end, 15);
    assert.equal(tok.patches[31].start, 496);
    assert.equal(tok.patches[31].end, 511);

    const exog1 = selectExogenousIndices(6, 1);
    const exog3 = selectExogenousIndices(6, 3);
    assert.deepEqual(exog1, [0]);
    assert.deepEqual(exog3, [0, 1, 2]);

    const flat3 = applyExogenousAblation(packed.pastValues, exog3, packed.channelStats, { mode: "flat" });
    for (const c of exog3) {
      const m = packed.channelStats[c].mean;
      assert.ok(Math.abs(flat3[100 * 7 + c] - m) < 1e-4);
    }
    // Target channel 6 remains untouched in input tensor
    assert.equal(flat3[100 * 7 + 6], packed.pastValues[100 * 7 + 6]);

    const baseByCh = split.holdoutByChannel.map((a) => Float32Array.from(a));
    const pertByCh = baseByCh.map((a, idx) =>
      idx === 0 ? Float32Array.from(a, (v) => v + 5) : Float32Array.from(a),
    );
    const shift = measureAblationShift(baseByCh, pertByCh, [0], 6, packed.channelStats);
    assert.ok(shift.maxExogDelta >= 4.99);
    assert.equal(shift.targetMaxDelta, 0);
  });

  it("applies all 5 Wild stress regimes cleanly with 0 NaNs and computes MAE/RMSE deltas", () => {
    assert.equal(STRESS_REGIMES.length, 5);
    const sc = getPresetById("ett-grid");
    const split = splitSeriesWindow(sc);
    const packed = packPastValues(split.contextByChannel);
    const naive = seasonalNaiveForecast(packed.context7, 96, 24);
    assert.equal(naive.length, 7);

    for (const reg of STRESS_REGIMES) {
      const stressed = applyStressRegime(packed.pastValues, packed.channelStats, reg.id, { intensity: 1.0 });
      assert.equal(stressed.length, 512 * 7);
      assert.ok(stressed.every(Number.isFinite), `${reg.id} must yield finite values`);
    }
    assert.throws(() => applyStressRegime(packed.pastValues, packed.channelStats, "unknown"), /Unknown stress regime/);

    const basePred = split.holdoutByChannel.map((a) => Float32Array.from(a, (v) => v + 1));
    const stressPred = split.holdoutByChannel.map((a) => Float32Array.from(a, (v) => v + 3));
    const delta = evaluateStressDelta(basePred, stressPred, split.holdoutByChannel, 6);
    assert.ok(Math.abs(delta.baseChannelMae - 1) < 1e-4);
    assert.ok(Math.abs(delta.channelMae - 3) < 1e-4);
    assert.ok(Math.abs(delta.deltaMae - 2) < 1e-4);
    assert.ok(Math.abs(delta.maxShift - 2) < 1e-4);
  });

  it("detects anomalies, compares Stage 1 PatchTSMixer vs Stage 2 PatchTST + 50/50 ensemble", () => {
    const pred = Float64Array.from({ length: 96 }, () => 40);
    const actual = Float64Array.from({ length: 96 }, (_, i) => (i === 15 ? 70 : i === 45 ? 10 : 40.2));
    const det = detectResidualAnomalies(actual, pred, 5.0, { warnZ: 1.6, critZ: 2.4 });
    assert.equal(det.tier, "critical");
    assert.equal(det.critCount, 2);

    const holdout = Array.from({ length: 7 }, () => Float64Array.from({ length: 96 }, (_, h) => 100 + h));
    const tsm = Array.from({ length: 7 }, () => Float32Array.from({ length: 96 }, (_, h) => 102 + h));
    const tst = Array.from({ length: 7 }, () => Float32Array.from({ length: 96 }, (_, h) => 98 + h));
    const cmp = computeModelComparison(tsm, tst, holdout, 6);
    assert.equal(cmp.steps.length, 96);
    assert.ok(Math.abs(cmp.meanAbsDivergence - 4) < 1e-5);
    assert.ok(cmp.focusedEns.mae < 1e-5, "50/50 ensemble of +2 and -2 cancels error to 0");
    assert.equal(cmp.perChannelWinners[6].winner, "50/50 Ensemble");

    const mv = evaluateMultivariateMetrics(holdout, tsm, null, 7);
    assert.equal(mv.activeCount, 7);
    assert.ok(Math.abs(mv.meanMae - 2) < 1e-4);
    assert.equal(computeBasicStats([]).count, 0);
    assert.equal(evaluateChannelMetrics([], []).mae, null);
  });

  it("rejects .exe / binary / corrupt uploads and parses valid CSV, TSV, and JSON files", () => {
    assert.throws(
      () => validateUploadFile({ name: "payload.exe", size: 64, bytes: new Uint8Array([0x4d, 0x5a, 0x90, 0x00]) }),
      /Unsupported binary\/executable/i,
    );
    assert.throws(
      () => validateUploadFile({ name: "fake.csv", size: 64, bytes: new Uint8Array([0x4d, 0x5a, 0x90, 0x01]) }),
      /Binary executable signature/i,
    );
    assert.throws(
      () => validateUploadFile({ name: "nul.csv", size: 16, bytes: new Uint8Array([0x31, 0x2c, 0x00, 0x32]) }),
      /Binary NUL byte/i,
    );

    const lines = ["timestamp,cpu,mem,net"];
    for (let i = 0; i < 24; i++) lines.push(`2026-12-01T${String(i).padStart(2, "0")}:00Z,${20 + i},${40 + i},${100 + i * 2}`);
    const parsed = parseMultivariateInput(lines.join("\n"));
    assert.equal(parsed.rowCount, 24);
    assert.equal(parsed.activeChannelCount, 3);
    assert.deepEqual(parsed.channels.map((c) => c.name), ["cpu", "mem", "net"]);

    const jsonRows = Array.from({ length: 20 }, (_, i) => ({ ts: `t${i}`, a: i * 1.5, b: i * 2.5 }));
    const parsedJson = parseMultivariateInput(JSON.stringify(jsonRows));
    assert.equal(parsedJson.activeChannelCount, 2);
    assert.equal(parsedJson.rowCount, 20);
    assert.throws(() => parseMultivariateInput(""), /empty/i);
    assert.throws(() => parseMultivariateInput("a,b\n1,2\n3,4"), /at least 16/i);
  });

  it("neutralizes OWASP CSV formula injection across all exporters while preserving signed numbers", () => {
    assert.equal(escapeCsvCell("=CMD()"), "'=CMD()");
    assert.equal(escapeCsvCell("+SUM(A1:A2)"), "'+SUM(A1:A2)");
    assert.equal(escapeCsvCell("@HYPERLINK(\"x\")"), "\"'@HYPERLINK(\"\"x\"\")\"");
    assert.equal(escapeCsvCell("-18.42"), "-18.42");
    assert.equal(escapeCsvCell(-18.42), "-18.42");

    const ovCsv = formatOverviewForecastCsv({
      scenarioTitle: "=Inject",
      channelNames: ["+BadCol", "OT"],
      predByChannel: [new Float32Array([1.1, 2.2]), new Float32Array([25.0, 26.0])],
      actualByChannel: [new Float32Array([1.0, 2.0]), new Float32Array([25.1, 25.9])],
      activeCount: 2,
      horizon: 2,
    });
    assert.ok(ovCsv.includes("'+BadCol_forecast"));
    assert.ok(ovCsv.includes("'=Inject"));

    const batchCsv = formatBatchQueueCsv([
      { id: "a1", title: "@EvilAsset", assetGroup: "G1", status: "done", focusChannelName: "CPU", inferMs: 2.4, mae: 1.2, rmse: 1.5, smape: 4.1, anomaly: { tier: "critical", critCount: 2, warnCount: 1, maxZ: 3.4 }, nanCount: 0 },
    ]);
    assert.ok(batchCsv.includes("'@EvilAsset"));

    const stressCsv = formatStressAuditCsv(
      [{ id: "step-shock", label: "Step Shock", inferMs: 2.5, baseChannelMae: 1.1, channelMae: 4.2, deltaMae: 3.1, baseChannelRmse: 1.3, channelRmse: 4.9, deltaRmse: 3.6, maxShift: 6.5, nanCount: 0 }],
      { scenarioTitle: "=Stress", channelName: "OT", intensity: 1.0 },
    );
    assert.ok(stressCsv.includes("'=Stress"));

    const mmCsv = formatMultiModelCsv(
      { steps: [{ step: 1, actual: 10, patchtsmixer: 10.2, patchtst: 9.8, ensemble: 10.0, divergence: 0.4 }] },
      { scenarioTitle: "+Ensemble", channelName: "OT" },
    );
    assert.ok(mmCsv.includes("'+Ensemble"));
  });
});

describe("granite-timeseries-patchtsmixer worker client FIFO & dispose invariants", () => {
  it("PatchTSMixerEngine coalesces load(), serializes FIFO forecast(), rejects dispose with isDisposed, and recovers on Retry", async () => {
    const mocks = [];
    const engine = new PatchTSMixerEngine({
      workerFactory: () => {
        const w = createMockWorker();
        mocks.push(w);
        return w;
      },
    });

    const p1 = engine.load();
    const p2 = engine.load();
    assert.equal(mocks.length, 1);
    assert.equal(mocks[0].posted.filter((m) => m.msg.type === "load").length, 1);

    mocks[0].emit("message", { type: "ready", device: "wasm", dtype: "int8" });
    await Promise.all([p1, p2]);
    assert.equal(engine.ready, true);

    const past = new Float32Array(512 * 7);
    const f1 = engine.forecast(past);
    const f2 = engine.forecast(past);
    assert.equal(mocks[0].posted.filter((m) => m.msg.type === "forecast").length, 1);

    const id1 = mocks[0].posted[1].msg.id;
    mocks[0].emit("message", { type: "result", mode: "forecast", id: 99999, predictions: new Float32Array(96 * 7) });
    mocks[0].emit("message", { type: "result", mode: "forecast", id: id1, predictions: new Float32Array(96 * 7), inferMs: 2.4, nanCount: 0 });
    const r1 = await f1;
    assert.equal(r1.byChannel.length, 7);
    assert.equal(mocks[0].posted.filter((m) => m.msg.type === "forecast").length, 2);

    engine.dispose("user release");
    await assert.rejects(f2, (err) => err?.isDisposed === true && err?.cancelledByEpoch === true);
    assert.equal(mocks[0].terminated, true);

    const pCrash = engine.load();
    assert.equal(mocks.length, 2);
    mocks[1].emit("error", { message: "simulated crash" });
    await assert.rejects(pCrash, /simulated crash/);
    assert.equal(mocks[1].terminated, true);

    const pRetry = engine.load();
    assert.equal(mocks.length, 3);
    mocks[2].emit("message", { type: "ready", device: "wasm", dtype: "int8" });
    await pRetry;
    assert.equal(engine.ready, true);
  });

  it("PatchTSTStageClient reuses ../granite-timeseries-patchtst/worker.js with independent FIFO and dispose", async () => {
    const mocks = [];
    const urls = [];
    const client = new PatchTSTStageClient({
      workerFactory: (url) => {
        urls.push(String(url));
        const w = createMockWorker();
        mocks.push(w);
        return w;
      },
    });
    const pL = client.load();
    assert.ok(urls[0].endsWith("/models/granite-timeseries-patchtst/worker.js"));
    mocks[0].emit("message", { type: "ready", device: "wasm", dtype: "q8" });
    await pL;

    const f1 = client.forecast(new Float32Array(512 * 7));
    const f2 = client.forecast(new Float32Array(512 * 7));
    assert.equal(mocks[0].posted.filter((m) => m.msg.type === "forecast").length, 1);

    client.dispose("stage 2 released");
    await assert.rejects(f1, (err) => err?.isDisposed === true);
    await assert.rejects(f2, (err) => err?.isDisposed === true);
    assert.equal(mocks[0].terminated, true);
  });
});

describe("granite-timeseries-patchtsmixer static hygiene, NON_LITERAL_STAGE_PATTERNS, show-code & schemas", () => {
  it("enforces zero innerHTML, zero raw hex, zero 999px pills, zero dashed borders, [hidden], zero --ok/--err, and pin hygiene", () => {
    const css = readFileSync(join(MODEL_DIR, "patchtsmixer.css"), "utf8");
    assert.ok(/\[hidden\]\s*\{\s*display:\s*none\s*!important;?\s*\}/.test(css), "CSS must declare [hidden]{display:none !important}");
    assert.equal(/#[0-9a-fA-F]{3,8}\b/.test(css), false, "CSS must have zero raw hex");
    assert.equal(/border[^;]*dashed/i.test(css), false, "CSS must have zero dashed borders");
    assert.equal(/999px|9999px/.test(css), false, "CSS must have zero 999px pills");
    assert.equal(/var\(--(?:ok|err)\)/.test(css), false, "CSS must never use --ok or --err");

    const codeFiles = [...ROUTE_FILES, "worker.js", "patchtsmixer.js", "patchtsmixer-core.mjs"];
    const pinRe = /@huggingface\/transformers@([^/\s"'<>`]+)/g;

    for (const rel of codeFiles) {
      const src = readFileSync(join(MODEL_DIR, rel), "utf8");
      assert.equal(/\.\s*innerHTML\b|\.\s*outerHTML\b|insertAdjacentHTML/.test(src), false, `${rel} must never use .innerHTML`);
      assert.equal(/var\(--(?:ok|err)\)/.test(src), false, `${rel} must never use --ok/--err`);
      assert.equal(/@(?:latest|main|next|canary)\b/.test(src), false, `${rel} must have zero non-semver @ markers`);
      for (const m of src.matchAll(pinRe)) {
        assert.equal(m[1], "3.7.5", `${rel} captured bad transformers pin "${m[1]}" (trailing punctuation?)`);
      }
      const stripped = rel.endsWith(".html") ? src.replace(/href="data:image\/svg\+xml,[^"]*"/g, "") : src;
      assert.equal(/["']#[0-9a-fA-F]{3,8}["']/.test(stripped), false, `${rel} must have zero raw hex strings`);
    }

    for (const rel of ROUTE_FILES) {
      const html = readFileSync(join(MODEL_DIR, rel), "utf8");
      assert.match(html, /<main[\s>]/, `${rel} missing <main>`);
      assert.match(html, /class="crumbs"/, `${rel} missing breadcrumbs`);
      assert.match(html, /class="ladder-nav"/, `${rel} missing ladder-nav`);
      assert.match(html, /createModelLoader\s*\(/, `${rel} missing createModelLoader`);
      assert.match(html, /modelId:\s*"onnx-community\/granite-timeseries-patchtsmixer"/, `${rel} missing literal Stage 1 modelId`);
      assert.match(html, /lib\/show-code\.js/, `${rel} missing lib/show-code.js`);
      assert.match(html, /color-scheme" content="light dark"/, `${rel} missing color-scheme meta`);
      assert.equal(/999px|9999px/.test(html), false, `${rel} must have zero 999px pills`);
      const htmlNoSvg = html.replace(/href="data:image\/svg\+xml,[^"]*"/g, "");
      assert.equal(/#[0-9a-fA-F]{3,8}\b/.test(htmlNoSvg), false, `${rel} must have zero raw hex outside SVG`);
    }

    const mmHtml = readFileSync(join(MODEL_DIR, "multi-model/index.html"), "utf8");
    assert.match(mmHtml, /createModelPack\s*\(/);
    assert.match(mmHtml, /tuckIndividual:\s*true/);
    assert.match(mmHtml, /modelId:\s*"onnx-community\/granite-timeseries-patchtst"/);
    assert.ok(mmHtml.indexOf("data-model-pack") > 0 && mmHtml.indexOf("pm-stage-grid") > mmHtml.indexOf("data-model-pack"));

    const workerSrc = readFileSync(join(MODEL_DIR, "worker.js"), "utf8");
    assert.match(workerSrc, /from\s+"\.\.\/\.\.\/lib\/webai\.js"/);
    assert.match(workerSrc, /from_pretrained\s*\(\s*"onnx-community\/granite-timeseries-patchtsmixer"/);
    assert.match(workerSrc, /cancelledByEpoch/);
    assert.match(workerSrc, /\.dispose\?\.\(\)/);
  });

  it("ensures every show-code data-lines range is brace-balanced and vm.Script-valid", () => {
    let checked = 0;
    for (const rel of ROUTE_FILES) {
      const routePath = join(MODEL_DIR, rel);
      const html = readFileSync(routePath, "utf8");
      const re = /data-src="([^"]+)"\s+data-lines="(\d+)-(\d+)"/g;
      for (const m of html.matchAll(re)) {
        const [, srcRel, sStr, eStr] = m;
        const start = Number(sStr);
        const end = Number(eStr);
        const resolved = join(routePath, "..", srcRel);
        const lines = readFileSync(resolved, "utf8").split("\n");
        assert.ok(start >= 1 && end <= lines.length && end > start, `${rel} invalid range ${start}-${end}`);
        const slice = lines.slice(start - 1, end).join("\n");
        const opens = (slice.match(/\{/g) || []).length;
        const closes = (slice.match(/\}/g) || []).length;
        assert.equal(opens, closes, `${rel} ${srcRel}:${start}-${end} unbalanced braces`);
        assert.equal(lines[end - 1].trim(), "}", `${rel} ${srcRel}:${start}-${end} must end on "}"`);
        const parseable = slice.replace(/^export\s+/gm, "");
        assert.doesNotThrow(() => new vm.Script(parseable), `${rel} ${srcRel}:${start}-${end} must parse in vm.Script`);
        checked++;
      }
    }
    assert.equal(checked, 6, "expected 6 show-code blocks across all 5 routes");
  });

  it("passes NON_LITERAL_STAGE_PATTERNS static stage-extraction guard across all files", () => {
    const NON_LITERAL_STAGE_PATTERNS = [
      /\bpipeline\s*\(\s*["'`][^"'`]*["'`]\s*,\s*(?!["'`)\s])/g,
      /(?<![\w$-])modelId\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
      /(?<![\w$-])model\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
      /\bfrom_?pretrained\s*\(\s*(?!["'`)\s])/gi,
    ];
    const blankStringsAndComments = (src) => {
      const out = src.split("");
      for (let i = 0; i < src.length; ) {
        const ch = src[i];
        if (ch === "/" && src[i + 1] === "/") {
          while (i < src.length && src[i] !== "\n") out[i++] = " ";
        } else if (ch === "/" && src[i + 1] === "*") {
          while (i < src.length && !(src[i] === "*" && src[i + 1] === "/")) {
            if (src[i] !== "\n") out[i] = " ";
            i++;
          }
          for (let k = 0; k < 2 && i < src.length; k++, i++) if (src[i] !== "\n") out[i] = " ";
        } else if (ch === '"' || ch === "'" || ch === "`") {
          const q = ch;
          i++;
          while (i < src.length && src[i] !== q) {
            if (q !== "`" && src[i] === "\n") break;
            if (src[i] !== "\n") out[i] = " ";
            i++;
            if (src[i - 1] === "\\" && i < src.length) {
              if (src[i] !== "\n") out[i] = " ";
              i++;
            }
          }
          i++;
        } else {
          i++;
        }
      }
      return out.join("");
    };
    const blankNonScript = (html) => {
      const out = html.split("").map((c) => (c === "\n" ? "\n" : " "));
      for (const m of html.matchAll(/<script\b[^>]*>([\s\S]*?)<\/script>/gi)) {
        const bodyStart = m.index + m[0].indexOf(">") + 1;
        for (let i = 0; i < m[1].length; i++) out[bodyStart + i] = m[1][i];
      }
      return out.join("");
    };

    const files = [...ROUTE_FILES, "worker.js", "patchtsmixer.js", "patchtsmixer-core.mjs"];
    const hits = [];
    for (const rel of files) {
      const src = readFileSync(join(MODEL_DIR, rel), "utf8");
      const scan = blankStringsAndComments(rel.endsWith(".html") ? blankNonScript(src) : src);
      for (const re of NON_LITERAL_STAGE_PATTERNS) {
        re.lastIndex = 0;
        let m;
        while ((m = re.exec(scan))) {
          hits.push(`${rel}: ${src.slice(m.index, m.index + 60).replace(/\s+/g, " ")}`);
          if (re.lastIndex === m.index) re.lastIndex++;
        }
      }
    }
    assert.deepEqual(hits, [], `Found non-literal model id call sites: ${hits.join("; ")}`);
  });

  it("validates conformance.json and _questions.json schemas cleanly with no acceptance.json", () => {
    const confPath = join(MODEL_DIR, "conformance.json");
    assert.ok(existsSync(confPath), "conformance.json must exist");
    const suite = JSON.parse(readFileSync(confPath, "utf8"));
    assert.deepEqual(validateSuite(suite), []);
    assert.equal(suite.id, "granite-timeseries-patchtsmixer");
    assert.equal(suite.identity.hfId, "onnx-community/granite-timeseries-patchtsmixer");
    assert.equal(suite.identity.task, "time-series-forecasting");
    assert.equal(suite.identity.backend, "wasm");

    const qPath = join(MODEL_DIR, "_questions.json");
    assert.ok(existsSync(qPath), "_questions.json must exist");
    const critique = JSON.parse(readFileSync(qPath, "utf8"));
    assert.deepEqual(validateCritique(critique), []);
    assert.ok(critique.guidanceConsulted.length >= 3);
    assert.equal(existsSync(join(MODEL_DIR, "acceptance.json")), false);
  });
});
