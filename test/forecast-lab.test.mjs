// Comprehensive browser-free unit, perturbation, RFC 4180 CSV, OWASP exporter, vm.Script show-code,
// and structural contract tests for /showcases/forecast-lab/ (Signature Showcase #40: Time-Series Forecast Lab).

import { test } from "node:test";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { existsSync, readFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import vm from "node:vm";

import {
  applyDropoutMask,
  applyPointEdit,
  applyShockPulse,
  applyTrendShift,
  buildBenchmarkReportJson,
  buildDatasetSplit,
  buildForecastCsv,
  buildLeaderboard,
  buildStandaloneSvg,
  COMBINED_PACK_SIZE_MB,
  computeConsensusForecast,
  computeSeasonalNaive,
  computeSeriesStats,
  CONTEXT_LENGTH,
  detectForecastAnomalies,
  evaluateForecastMetrics,
  FORECAST_PRESETS,
  getPresetById,
  imputeLinear,
  NUM_CHANNELS,
  packGranitePastValues,
  parseCsvRfc4180,
  parseTimeSeriesText,
  PATCHTSMIXER_MODEL_ID,
  PATCHTSMIXER_SIZE_MB,
  PATCHTST_MODEL_ID,
  PATCHTST_SIZE_MB,
  PREDICTION_LENGTH,
  sanitizeCsvCell,
  sanitizeReportText,
  stitchTimestralChunks,
  TIMESTRAL_CHUNK,
  TIMESTRAL_MODEL_ID,
  TIMESTRAL_NQ,
  TIMESTRAL_SIZE_MB,
  unpackGranitePredictions,
} from "../showcases/forecast-lab/forecast-core.mjs";
import {
  isDisposedError,
  registerForecastLabWebMcpTools,
  StageWorkerClient,
  WORKER_URLS,
  yieldToMain,
} from "../showcases/forecast-lab/app.js";
import { validateCritique } from "../scripts/conformance-lib.mjs";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");
const DIR = join(ROOT, "showcases/forecast-lab");
const read = (rel) => readFileSync(join(ROOT, rel), "utf8");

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
      if (!listeners.has(type)) listeners.set(type, []);
      listeners.get(type).push(fn);
    },
    postMessage(msg) {
      posted.push(msg);
    },
    terminate() {
      terminated = true;
    },
    emit(data) {
      for (const fn of [...(listeners.get("message") || [])]) fn({ data });
    },
  };
}

// ── 1. Grounded Model Budgets & 4 Domain Presets ─────────────────────────────

test("grounded 3-model CPU WASM budgets and 4 domain presets with 512 -> 96 + walk-forward splits", () => {
  assert.equal(TIMESTRAL_MODEL_ID, "onnx-community/Timestral-5M-ONNX");
  assert.equal(PATCHTST_MODEL_ID, "onnx-community/granite-timeseries-patchtst");
  assert.equal(PATCHTSMIXER_MODEL_ID, "onnx-community/granite-timeseries-patchtsmixer");
  assert.equal(CONTEXT_LENGTH, 512);
  assert.equal(PREDICTION_LENGTH, 96);
  assert.equal(NUM_CHANNELS, 7);
  assert.equal(
    COMBINED_PACK_SIZE_MB,
    Number((TIMESTRAL_SIZE_MB + PATCHTST_SIZE_MB + PATCHTSMIXER_SIZE_MB).toFixed(2)),
  );
  assert.equal(COMBINED_PACK_SIZE_MB, 22.26);

  assert.equal(FORECAST_PRESETS.length, 4);
  assert.deepEqual(
    FORECAST_PRESETS.map((p) => p.id),
    ["web-traffic", "api-latency", "solar-mw", "retail-demand"],
  );
  assert.equal(getPresetById("missing-id").id, "web-traffic");

  for (const preset of FORECAST_PRESETS) {
    assert.equal(preset.channels.length, 7, `${preset.id} must have 7 channels`);
    const split = buildDatasetSplit(preset.channels, { horizon: 96 });
    assert.equal(split.contextByChannel[0].length, 512);
    assert.equal(split.holdoutByChannel[0].length, 96);
    assert.equal(split.walkForwardOrigins.length, 3, `${preset.id} should support 3 walk-forward origins`);
  }
});

// ── 2. Granite Tensor Packing, Imputation Disclosure & Timestral 3x32 Stitch ─

test("packGranitePastValues imputes NaN honestly, unpacks [1, 96, 7], and stitchTimestralChunks enforces monotone quantiles", () => {
  const ch0 = Float64Array.from({ length: 120 }, (_, i) => 50 + 10 * Math.sin(i / 4));
  ch0[30] = Number.NaN;
  ch0[31] = Number.NaN;
  const imp = imputeLinear(ch0);
  assert.equal(imp.imputedCount, 2);
  assert.ok(Number.isFinite(imp.values[30]) && Number.isFinite(imp.values[31]));

  const packed = packGranitePastValues([ch0]);
  assert.deepEqual(packed.dims, [1, 512, 7]);
  assert.equal(packed.pastValues.length, 512 * 7);
  assert.equal(packed.imputedCount, 2);
  assert.equal(packed.paddedSteps, 512 - 120);
  assert.equal(packed.activeChannelCount, 1);

  const rawOut = new Float32Array(96 * 7);
  for (let h = 0; h < 96; h++) {
    for (let c = 0; c < 7; c++) rawOut[h * 7 + c] = h + c * 0.1;
  }
  const unpacked = unpackGranitePredictions(rawOut);
  assert.equal(unpacked.nanCount, 0);
  assert.equal(unpacked.byChannel.length, 7);
  assert.equal(unpacked.byChannel[0].length, 96);
  assert.ok(Math.abs(unpacked.byChannel[2][10] - 10.2) < 1e-4);

  // Stitch 3 x 32 Timestral chunks into 96-step quantile bands with crossing repair
  const makeChunk = (offset) => {
    const arr = new Float64Array(TIMESTRAL_CHUNK * TIMESTRAL_NQ);
    for (let s = 0; s < TIMESTRAL_CHUNK; s++) {
      for (let q = 0; q < TIMESTRAL_NQ; q++) {
        arr[s * TIMESTRAL_NQ + q] = offset + s + q * 0.5;
      }
      // Deliberate inversion at knot 3 to verify non-crossing repair
      arr[s * TIMESTRAL_NQ + 3] = arr[s * TIMESTRAL_NQ + 2] - 2;
    }
    return arr;
  };
  const stitched = stitchTimestralChunks([makeChunk(0), makeChunk(32), makeChunk(64)], 96);
  assert.equal(stitched.horizon, 96);
  assert.equal(stitched.directSteps, 32);
  assert.equal(stitched.rolledSteps, 64);
  assert.equal(stitched.nanCount, 0);
  for (let h = 0; h < 96; h++) {
    assert.ok(stitched.p05[h] <= stitched.p10[h]);
    assert.ok(stitched.p10[h] <= stitched.p50[h]);
    assert.ok(stitched.p50[h] <= stitched.p90[h]);
    assert.ok(stitched.p90[h] <= stitched.p95[h]);
  }
});

// ── 3. Direct-Manipulation Perturbations (Drag, Shock, Trend, NaN Dropout) ───

test("direct-manipulation perturbations mutate immutably and guard minimum finite points", () => {
  const base = Float64Array.from({ length: 128 }, (_, i) => 100 + 10 * Math.sin(i / 6));

  const dragged = applyPointEdit(base, 100, 150, { radius: 2, nonnegative: true });
  assert.notEqual(dragged, base);
  assert.ok(dragged[100] > base[100] + 30);
  assert.ok(dragged[99] > base[99]);
  assert.equal(dragged[20], base[20]);

  const shocked = applyShockPulse(base, 80, { sigma: 3.0, width: 12, direction: 1, nonnegative: true });
  assert.ok(shocked[80] > base[80] + 15);
  assert.equal(shocked[10], base[10]);

  const shifted = applyTrendShift(base, 90, { sigma: 1.5, rampSteps: 10, direction: 1, nonnegative: true });
  assert.equal(shifted[80], base[80]);
  assert.ok(shifted[127] > base[127] + 8);

  const dropped = applyDropoutMask(base, 50, { length: 16 });
  assert.equal(computeSeriesStats(dropped).missing, 16);
  assert.ok(Number.isNaN(dropped[55]));

  // Even a huge dropout request preserves at least 8 finite observations
  const extreme = applyDropoutMask(base, 0, { length: 200 });
  assert.ok(computeSeriesStats(extreme).count >= 8);
});

// ── 4. Walk-Forward Leaderboard & Anomaly Residual Flags ─────────────────────

test("evaluateForecastMetrics, buildLeaderboard, and detectForecastAnomalies score and flag breaches accurately", () => {
  const ctx = Float64Array.from({ length: 128 }, (_, i) => 100 + 15 * Math.sin((2 * Math.PI * i) / 24));
  const actual = Float64Array.from({ length: 48 }, (_, h) => 100 + 15 * Math.sin((2 * Math.PI * (128 + h)) / 24));
  // Inject a sharp anomaly at step +15 (index 14)
  actual[14] += 55;

  const predGood = Float64Array.from({ length: 48 }, (_, h) => 100 + 15 * Math.sin((2 * Math.PI * (128 + h)) / 24) + 0.8);
  const predWeak = Float64Array.from({ length: 48 }, () => 100);
  const naive = computeSeasonalNaive(ctx, 48, 24);
  const consensus = computeConsensusForecast({ timestralP50: predGood, patchtst: predGood, patchtsmixer: predWeak, horizon: 48 });

  const tmBands = {
    p05: Float64Array.from(predGood, (v) => v - 6),
    p10: Float64Array.from(predGood, (v) => v - 4),
    p50: predGood,
    p90: Float64Array.from(predGood, (v) => v + 4),
    p95: Float64Array.from(predGood, (v) => v + 6),
  };

  const mGood = evaluateForecastMetrics(actual, predGood, { naivePred: naive, quantiles: tmBands });
  const mWeak = evaluateForecastMetrics(actual, predWeak, { naivePred: naive });
  assert.ok(mGood.mae < mWeak.mae);
  assert.ok(mGood.coverage80 > 0.9);

  const board = buildLeaderboard([
    { id: "weak", name: "Weak", architecture: "test", metrics: mWeak, inferMs: 10 },
    { id: "good", name: "Good", architecture: "test", metrics: mGood, inferMs: 12 },
  ]);
  assert.equal(board[0].id, "good");
  assert.equal(board[0].rank, 1);
  assert.equal(board[1].rank, 2);

  const anomalies = detectForecastAnomalies({
    actual,
    consensus,
    timestral: tmBands,
    contextStd: computeSeriesStats(ctx).std,
  });
  assert.ok(anomalies.critCount >= 1);
  assert.equal(anomalies.flags[0].step, 15);
  assert.equal(anomalies.flags[0].severity, "critical");
  assert.equal(anomalies.flags[0].direction, "high");
});

// ── 5. RFC 4180 CSV / JSON Parser & OWASP Formula-Safe Exporters ─────────────

test("RFC 4180 CSV/JSON parser handles quoted fields, NaNs, and OWASP formula-safe CSV/SVG/JSON exports", () => {
  const csvRows = parseCsvRfc4180('"timestamp","metric, ""rps""","lat"\r\n"2026-01-01",120.5,42\r\n"2026-01-02",,44\r\n');
  assert.equal(csvRows.length, 3);
  assert.equal(csvRows[0][1], 'metric, "rps"');
  assert.equal(csvRows[2][1], "");

  const bigCsvLines = ['"ts","load","temp"'];
  for (let i = 0; i < 40; i++) {
    bigCsvLines.push(`"2026-01-${String((i % 28) + 1).padStart(2, "0")}",${i === 10 ? "NaN" : (100 + i).toFixed(1)},${(20 + i * 0.2).toFixed(2)}`);
  }
  const parsedCsv = parseTimeSeriesText(bigCsvLines.join("\r\n"), "sensor.csv");
  assert.equal(parsedCsv.channels.length, 2);
  assert.equal(parsedCsv.channels[0].label, "load");
  assert.ok(Number.isNaN(parsedCsv.channels[0].values[10]));

  const parsedJson = parseTimeSeriesText(JSON.stringify(Array.from({ length: 48 }, (_, i) => i * 2 + 10)), "arr.json");
  assert.equal(parsedJson.channels.length, 1);
  assert.equal(parsedJson.channels[0].values.length, 48);

  assert.throws(() => parseTimeSeriesText("", "empty.csv"), /empty/i);
  assert.throws(() => parseTimeSeriesText("[1,2,3]", "short.json"), /at least 24/i);

  // OWASP spreadsheet formula neutralization
  assert.equal(sanitizeReportText('=CMD("calc")'), '\'=CMD("calc")');
  assert.equal(sanitizeReportText("+SUM(A1:A2)"), "'+SUM(A1:A2)");
  assert.equal(sanitizeReportText("@SUM(1,2)"), "'@SUM(1,2)");
  assert.equal(sanitizeReportText("-1+1"), "'-1+1");
  assert.equal(sanitizeReportText("-4.25"), "-4.25");
  assert.equal(sanitizeCsvCell('=1+1,2'), `"'=1+1,2"`);

  const csvOut = buildForecastCsv({
    datasetTitle: "=InjectedTitle",
    channelLabel: "+BadChan",
    unit: "req/s",
    horizon: 4,
    actual: [10, 12, 14, 16],
    patchtst: [10.1, 11.9, 13.8, 16.2],
    patchtsmixer: [9.9, 12.1, 14.1, 15.9],
    consensus: [10.0, 12.0, 13.95, 16.05],
    naive: [9, 11, 13, 15],
  });
  assert.ok(csvOut.includes("'=InjectedTitle"));
  assert.ok(csvOut.includes("'+BadChan"));

  const svgOut = buildStandaloneSvg({
    title: "Web Traffic <Live> & \"Safe\"",
    channelLabel: "RPS",
    unit: "req/s",
    context: Array.from({ length: 64 }, (_, i) => 100 + i),
    holdout: Array.from({ length: 16 }, (_, i) => 164 + i),
    patchtst: Array.from({ length: 16 }, (_, i) => 165 + i),
    horizon: 16,
  });
  assert.match(svgOut, /^<svg\b/);
  assert.match(svgOut, /Web Traffic &lt;Live&gt; &amp; &quot;Safe&quot;/);
  assert.doesNotMatch(svgOut, /#[0-9a-fA-F]{3,8}\b/, "standalone SVG uses rgb() tokens, zero raw hex");

  const report = JSON.parse(
    buildBenchmarkReportJson({
      presetId: "=evil",
      datasetTitle: "Web Traffic RPS",
      channelLabel: "RPS",
      unit: "req/s",
      horizon: 96,
      editCount: 2,
      missingCount: 14,
      leaderboard: [],
      anomalies: { critCount: 1, warnCount: 2, breach80Count: 3, breach95Count: 1, flags: [] },
      diagnostics: { timestralMs: 62.4, timestralNan: 0, patchtstMs: 11.5, patchtstNan: 0, patchtsmixerMs: 3.2, patchtsmixerNan: 0 },
    }),
  );
  assert.equal(report.schema, "webai.forecast-lab-report.v1");
  assert.equal(report.sourcePreset, "'=evil");
  assert.equal(report.models.granitePatchTSMixer.id, PATCHTSMIXER_MODEL_ID);
});

// ── 6. FIFO StageWorkerClient Lifecycle & WebMCP Tool Registration ───────────

test("StageWorkerClient coalesces loads, serializes FIFO ops, disposes cleanly, and WebMCP registers 3 tools", async () => {
  for (const [key, url] of Object.entries(WORKER_URLS)) {
    assert.ok(existsSync(fileURLToPath(url)), `missing worker for ${key}: ${url.href}`);
  }

  const fakeWorker = createFakeWorker();
  const client = new StageWorkerClient({
    label: "TestPatchTSMixer",
    workerUrl: WORKER_URLS.patchtsmixer,
    workerFactory: () => fakeWorker,
    resultTypes: ["result"],
    supportsDispose: true,
  });

  const p1 = client.load();
  const p2 = client.load();
  assert.equal(fakeWorker.posted.length, 1, "concurrent load() calls must coalesce");
  fakeWorker.emit({ type: "ready", device: "wasm", dtype: "int8" });
  const [r1, r2] = await Promise.all([p1, p2]);
  assert.equal(r1.device, "wasm");
  assert.equal(r2.dtype, "int8");

  const req1 = client.request({ type: "forecast", pastValues: new Float32Array(4) });
  const req2 = client.request({ type: "forecast", pastValues: new Float32Array(4) });
  assert.equal(fakeWorker.posted.length, 2, "second request stays queued while first runs");
  fakeWorker.emit({ type: "result", id: fakeWorker.posted[1].id, predictions: new Float32Array(4) });
  await req1;
  assert.equal(fakeWorker.posted.length, 3, "second request dispatches once first settles");

  const disposeP = client.dispose("released");
  await assert.rejects(req2, (err) => isDisposedError(err));
  await disposeP;
  assert.equal(fakeWorker.terminated, true);
  await yieldToMain();

  const tools = new Map();
  let aborted = false;
  const fakeContext = {
    registerTool(def, { signal }) {
      tools.set(def.name, def);
      signal.addEventListener("abort", () => {
        aborted = true;
      });
    },
  };
  const reg = registerForecastLabWebMcpTools(
    {
      getState: () => ({
        dataset: FORECAST_PRESETS[0],
        channelIdx: 0,
        horizon: 96,
        editCount: 1,
        ready: { timestral: true, patchtst: true, patchtsmixer: true },
        walkForwardMode: "single-origin",
        leaderboard: [],
        anomalies: { critCount: 1, warnCount: 0 },
      }),
      applyWebMcpPerturbation: ({ action }) => ({ ok: true, action }),
      exportBundle: () => ({ csv: "a,b\n", svg: "<svg></svg>", json: "{}" }),
    },
    fakeContext,
  );
  assert.deepEqual(reg.registered, [
    "inspect_forecast_lab",
    "inject_series_perturbation",
    "export_forecast_benchmark",
  ]);
  const info = await tools.get("inspect_forecast_lab").execute();
  assert.equal(info.datasetId, "web-traffic");
  assert.equal(info.ready.patchtsmixer, true);
  reg.cleanup();
  assert.equal(aborted, true);
});

// ── 7. Static Guardrails, vm.Script-Balanced Show-Code, Thumb, Wiring & Critique ─

test("showcases/forecast-lab static invariants: zero hex, zero .innerHTML, vm.Script show-code, thumb, wiring & critique", () => {
  const html = read("showcases/forecast-lab/index.html");
  const css = read("showcases/forecast-lab/styles.css");
  const appJs = read("showcases/forecast-lab/app.js");
  const coreJs = read("showcases/forecast-lab/forecast-core.mjs");
  const workerJs = read("showcases/forecast-lab/patchtsmixer-worker.js");
  const manifest = read("showcases/forecast-lab/manifest.webmanifest");
  const iconSvg = read("showcases/forecast-lab/icon.svg");

  // App-first ordering
  const wsPos = html.indexOf('id="workspaceFrame"');
  const engPos = html.indexOf('id="engine-models"');
  const aboutPos = html.indexOf('id="about-code"');
  assert.ok(wsPos > 0 && engPos > wsPos && aboutPos > engPos);

  // Canonical URL, standalone popover, ?standalone=1, shared libraries, dialog, HTML-in-Canvas layoutsubtree
  assert.match(html, /rel="canonical" href="https:\/\/webai\.show\/showcases\/forecast-lab\/"/);
  assert.match(html, /id="studio-app-popover"/);
  assert.match(html, /href="https:\/\/forecast\.webai\.show"/);
  assert.match(html, /get\("standalone"\) === "1"/);
  assert.match(html, /createModelLoader/);
  assert.match(html, /createModelPack/);
  assert.match(html, /initStudioBar/);
  assert.match(html, /hydrateShowCode/);
  assert.match(html, /data-no-media-enhance/);
  assert.match(html, /id="exportDialog"[^>]*closedby="any"/);
  assert.match(html, /<canvas[^>]*id="forecastCanvas"[^>]*layoutsubtree/);
  assert.match(html, /modern-web-guidance consulted/);

  // Zero hardcoded CDN URLs, zero .innerHTML, zero @version: prose punctuation
  for (const [name, src] of [
    ["index.html", html],
    ["app.js", appJs],
    ["forecast-core.mjs", coreJs],
    ["patchtsmixer-worker.js", workerJs],
  ]) {
    assert.doesNotMatch(src, /cdn\.jsdelivr\.net|unpkg\.com|esm\.sh/, `${name} must not hardcode CDN URLs`);
    assert.doesNotMatch(src, /\.innerHTML\b/, `${name} must not use .innerHTML`);
    assert.doesNotMatch(src, /@[0-9a-zA-Z._-]+:/, `${name} must not contain @version: prose punctuation`);
  }
  assert.match(appJs, /tuckIndividual:\s*true/);
  assert.match(appJs, /triggerPrimaryAction\(\)/);

  // NON_LITERAL_STAGE_PATTERNS compliance
  const NON_LITERAL_STAGE_PATTERNS = [
    /\bpipeline\s*\(\s*["'`][^"'`]*["'`]\s*,\s*(?!["'`)\s])/g,
    /(?<![\w$-])modelId\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
    /(?<![\w$-])model\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
    /\bfrom_?pretrained\s*\(\s*(?!["'`)\s])/gi,
  ];
  for (const [name, src] of [
    ["app.js", appJs],
    ["forecast-core.mjs", coreJs],
    ["patchtsmixer-worker.js", workerJs],
  ]) {
    for (const re of NON_LITERAL_STAGE_PATTERNS) {
      re.lastIndex = 0;
      const m = re.exec(src);
      assert.equal(m, null, `non-literal stage load in ${name}: ${m?.[0] || ""}`);
    }
  }

  // Zero raw hex literals anywhere in CSS, HTML, manifest, icon, or JS
  for (const [name, src] of [
    ["styles.css", css],
    ["index.html", html],
    ["manifest.webmanifest", manifest],
    ["icon.svg", iconSvg],
    ["app.js", appJs],
    ["forecast-core.mjs", coreJs],
    ["patchtsmixer-worker.js", workerJs],
  ]) {
    assert.doesNotMatch(src, /#[0-9a-fA-F]{3,8}\b/, `${name} must not contain raw hex literals`);
  }

  // CSS guardrails
  assert.doesNotMatch(css, /\bdashed\b/i, "styles.css must not use dashed borders");
  assert.doesNotMatch(css, /\b999px\b/, "styles.css must not use 999px pill bloat");
  assert.doesNotMatch(css, /var\(--(?:ok|err)\)/, "styles.css must use --good/--bad tokens");
  assert.match(css, /\[hidden\]\s*\{\s*display:\s*none\s*!important;/);
  assert.match(css, /input\[type="range"\][\s\S]*?min-block-size:\s*44px/);

  // Manifest & icon
  const parsedManifest = JSON.parse(manifest);
  assert.equal(parsedManifest.display, "standalone");
  assert.equal(parsedManifest.short_name, "Forecast Lab");
  assert.ok(parsedManifest.file_handlers?.[0]?.accept?.["text/csv"]);
  assert.ok(parsedManifest.file_handlers?.[0]?.accept?.["application/json"]);
  assert.match(iconSvg, /<svg\b/);

  // 5-6 vm.Script-balanced show-code panels
  const panels = [
    ...html.matchAll(/<details\b[^>]*class="show-code"[^>]*data-src="([^"]+)"[^>]*data-lines="(\d+)-(\d+)"/g),
  ];
  assert.ok(panels.length >= 5 && panels.length <= 6, `expected 5-6 show-code panels, got ${panels.length}`);
  for (const [, src, startStr, endStr] of panels) {
    const abs = resolve(DIR, src);
    assert.ok(existsSync(abs), `show-code data-src missing: ${src}`);
    const lines = readFileSync(abs, "utf8").split("\n");
    const start = Number(startStr);
    const end = Number(endStr);
    assert.ok(start >= 1 && end >= start && end <= lines.length, `invalid data-lines ${start}-${end} for ${src}`);
    const slice = lines.slice(start - 1, end).join("\n");
    assert.doesNotThrow(
      () => new vm.Script(slice.replace(/^\s*export\s+(default\s+)?/gm, "")),
      `vm.Script failed to parse show-code slice ${src}:${start}-${end}`,
    );
  }

  // Live-captured 1080x720 WebP thumbnail + wiring report consistency
  const thumbPath = join(ROOT, "showcases/thumbs/forecast-lab.webp");
  assert.ok(existsSync(thumbPath), "showcases/thumbs/forecast-lab.webp must exist");
  const thumbBytes = readFileSync(thumbPath);
  assert.ok(thumbBytes.byteLength > 5000, "forecast-lab.webp must be a real captured image");
  assert.equal(thumbBytes.subarray(0, 4).toString("ascii"), "RIFF");
  assert.equal(thumbBytes.subarray(8, 12).toString("ascii"), "WEBP");

  const wiringPath = join(ROOT, "reports/w28-forecast-lab-wiring.json");
  assert.ok(existsSync(wiringPath), "reports/w28-forecast-lab-wiring.json must exist");
  const wiringRaw = readFileSync(wiringPath, "utf8");
  assert.doesNotMatch(wiringRaw, /@[0-9a-zA-Z._-]+:/, "wiring report must not contain @version: prose punctuation");
  const wiring = JSON.parse(wiringRaw);
  const expectedHash = createHash("sha256").update(thumbBytes).digest("hex");
  assert.equal(wiring.usesTransformers432, false);
  assert.equal(wiring.imageProvenanceLedgerEntry.hash, expectedHash);
  assert.equal(wiring.imageProvenanceLedgerEntry.bytes, thumbBytes.byteLength);
  assert.equal(wiring.imageProvenanceLedgerEntry.depictsPeople, false);
  assert.equal(wiring.imageProvenanceLedgerEntry.depictsIdentifiablePerson, false);
  assert.equal(wiring.imageProvenanceLedgerEntry.provenance.kind, "first-party");
  assert.equal(wiring.imageProvenanceLedgerEntry.rightsCleared, true);
  assert.equal(wiring.wranglerRoute.pattern, "forecast.webai.show");
  assert.equal(wiring.workerSubdomainEntry.host, "forecast.webai.show");
  assert.equal(wiring.workerSubdomainEntry.permissionsPolicy, "camera=(), microphone=(), geolocation=()");
  assert.equal(wiring.workerSubdomainEntry.fileHandlersConst, "TABULAR_FILE_HANDLERS");
  assert.match(wiring.showcasesIndexCardHtml, /data-cat="workflows"/);
  assert.match(wiring.showcasesIndexCardHtml, /loading="lazy"/);
  assert.match(wiring.showcasesIndexCardHtml, /thumbs\/forecast-lab\.webp/);
  assert.equal(wiring.commandPaletteEntry.id, "showcase:forecast-lab");
  assert.ok(Array.isArray(wiring.guidanceConsulted) && wiring.guidanceConsulted.length >= 7);

  // Critique passes validateCritique with zero errors
  const critique = JSON.parse(read("showcases/forecast-lab/_questions.json"));
  assert.deepEqual(validateCritique(critique), [], "_questions.json must pass validateCritique");
});
