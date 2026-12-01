// Comprehensive browser-free Node 22 unit & structural contract tests for
// /showcases/chart-digitizer/ (Wave 31 Signature Showcase #59: Chart-to-CSV & Live SVG Re-Plotter).

import { test } from "node:test";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { existsSync, readFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import vm from "node:vm";

import {
  buildChartVlmPrompt,
  buildCsvExport,
  buildJsonExport,
  buildStandaloneSvgString,
  COMBINED_PACK_SIZE_MB,
  computeBoundedVlmDimensions,
  computeDatasetDiagnostics,
  escapeCsvCell,
  extractChartFromOcrAndPixels,
  extractJsonFromVlmOutput,
  extractUnitFromTitle,
  fitAxisCalibration,
  normalizeDataset,
  parseNumericTick,
  parseVlmChartDataset,
  PP_OCRV5_SIZE_MB,
  QWEN35_SIZE_MB_Q4,
  QWEN35_SIZE_MB_Q4F16,
  REPLOT_MODES,
  sanitizeFormulaCell,
  SORT_MODES,
  transformDatasetForPlot,
} from "../showcases/chart-digitizer/chart-core.mjs";
import {
  CHART_HEIGHT,
  CHART_PRESETS,
  CHART_WIDTH,
  getChartPreset,
  renderChartPreset,
} from "../showcases/chart-digitizer/procedural-charts.mjs";
import {
  drawOverlayOnContext,
  isDisposedError,
  registerChartDigitizerWebMcpTools,
  renderSvgChartToElement,
  StageWorkerClient,
  WORKER_URLS,
  yieldToMain,
} from "../showcases/chart-digitizer/app.js";
import { validateCritique } from "../scripts/conformance-lib.mjs";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");
const DIR = join(ROOT, "showcases/chart-digitizer");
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

function createFakeCanvasCtx() {
  const ops = [];
  return {
    ops,
    fillStyle: "",
    strokeStyle: "",
    lineWidth: 1,
    lineJoin: "miter",
    lineCap: "butt",
    font: "",
    textAlign: "left",
    textBaseline: "alphabetic",
    save: () => ops.push("save"),
    restore: () => ops.push("restore"),
    scale: (...a) => ops.push(["scale", ...a]),
    fillRect: (...a) => ops.push(["fillRect", ...a]),
    strokeRect: (...a) => ops.push(["strokeRect", ...a]),
    fillText: (...a) => ops.push(["fillText", ...a]),
    beginPath: () => ops.push("beginPath"),
    closePath: () => ops.push("closePath"),
    moveTo: () => {},
    lineTo: () => {},
    arc: (...a) => ops.push(["arc", ...a]),
    fill: () => ops.push("fill"),
    stroke: () => ops.push("stroke"),
  };
}

function createMinimalSvgDoc() {
  const makeNode = (tag) => ({
    tag,
    textContent: "",
    attrs: {},
    children: [],
    listeners: {},
    setAttribute(k, v) {
      this.attrs[k] = String(v);
    },
    addEventListener(ev, fn) {
      this.listeners[ev] = fn;
    },
    append(...list) {
      for (const c of list) this.children.push(c);
    },
    replaceChildren(...list) {
      this.children = [...list];
    },
  });
  return {
    createElementNS: (_ns, tag) => makeNode(tag),
  };
}

function createRasterBuffer(w, h) {
  const rgba = new Uint8ClampedArray(w * h * 4);
  for (let i = 0; i < w * h; i++) {
    rgba[i * 4] = 255;
    rgba[i * 4 + 1] = 255;
    rgba[i * 4 + 2] = 255;
    rgba[i * 4 + 3] = 255;
  }
  const fillRect = (x0, y0, rw, rh, rgb) => {
    for (let y = Math.max(0, y0); y < Math.min(h, y0 + rh); y++) {
      for (let x = Math.max(0, x0); x < Math.min(w, x0 + rw); x++) {
        const i = (y * w + x) * 4;
        rgba[i] = rgb[0];
        rgba[i + 1] = rgb[1];
        rgba[i + 2] = rgb[2];
        rgba[i + 3] = 255;
      }
    }
  };
  return { rgba, fillRect };
}

// ── 1. Grounded Budgets & 4 Procedural Zero-Person Chart Presets ─────────────

test("grounded Apache-2.0 budgets and 4 procedural zero-person Canvas chart presets", () => {
  assert.equal(PP_OCRV5_SIZE_MB, 21.5);
  assert.equal(QWEN35_SIZE_MB_Q4F16, 666.1);
  assert.equal(QWEN35_SIZE_MB_Q4, 736.9);
  assert.equal(COMBINED_PACK_SIZE_MB, 687.6);
  assert.equal(CHART_PRESETS.length, 4);
  assert.equal(getChartPreset("nonexistent").id, "cloud-latency");

  for (const preset of CHART_PRESETS) {
    const ctx = createFakeCanvasCtx();
    const out = renderChartPreset(ctx, preset.id, CHART_WIDTH, CHART_HEIGHT);
    assert.equal(out.id, preset.id);
    const texts = ctx.ops.filter((o) => Array.isArray(o) && o[0] === "fillText");
    assert.ok(texts.length >= 6, `preset ${preset.id} must draw crisp readable labels`);
  }
});

// ── 2. Stage 1 Axis Calibration & Deterministic Pixel Geometry Prober ────────

test("parseNumericTick, fitAxisCalibration, and extractChartFromOcrAndPixels recover calibrated bar & donut geometry", () => {
  assert.deepEqual(parseNumericTick("160"), { value: 160, unit: "" });
  assert.deepEqual(parseNumericTick("$25k"), { value: 25000, unit: "" });
  assert.deepEqual(parseNumericTick("40%"), { value: 40, unit: "%" });
  assert.equal(parseNumericTick("Q1"), null);
  assert.equal(extractUnitFromTitle("Quarterly Cloud Latency (ms)"), "ms");
  assert.equal(extractUnitFromTitle("Edge AI Runtime Share (%)"), "%");

  // Collinear regression + outlier filtering
  const cal = fitAxisCalibration([
    { cy: 100, value: 100, unit: "" },
    { cy: 200, value: 50, unit: "" },
    { cy: 300, value: 0, unit: "" },
    { cy: 250, value: 999, unit: "" }, // outlier
  ]);
  assert.ok(cal);
  assert.equal(cal.tickCount, 3);
  assert.equal(cal.rSquared, 1);
  assert.equal(cal.minVal, 0);
  assert.equal(cal.maxVal, 100);

  // Synthetic grouped bar raster buffer (400x300)
  const W = 400;
  const H = 300;
  const { rgba, fillRect } = createRasterBuffer(W, H);
  // Axes: spine at x=60 (y=60..240), baseline at y=240 (x=60..360)
  fillRect(60, 60, 2, 182, [40, 40, 40]);
  fillRect(60, 240, 300, 2, [40, 40, 40]);
  // Legend swatches left of text boxes
  fillRect(50, 32, 14, 10, [63, 53, 232]);
  fillRect(190, 32, 14, 10, [19, 122, 99]);
  // Group A (x~140): WebGPU=75 (y=105..240), CPU=25 (y=195..240)
  fillRect(116, 105, 22, 135, [63, 53, 232]);
  fillRect(142, 195, 22, 45, [19, 122, 99]);
  // Group B (x~260): WebGPU=50 (y=150..240), CPU=50 (y=150..240)
  fillRect(236, 150, 22, 90, [63, 53, 232]);
  fillRect(262, 150, 22, 90, [19, 122, 99]);

  const ocrLines = [
    { text: "Throughput (tok/s)", box: { x0: 40, y0: 4, x1: 220, y1: 22 } },
    { text: "WebGPU", box: { x0: 76, y0: 30, x1: 140, y1: 44 } },
    { text: "CPU", box: { x0: 216, y0: 30, x1: 260, y1: 44 } },
    { text: "100", box: { x0: 24, y0: 54, x1: 52, y1: 66 } },
    { text: "50", box: { x0: 30, y0: 144, x1: 52, y1: 156 } },
    { text: "0", box: { x0: 38, y0: 234, x1: 52, y1: 246 } },
    { text: "ModelA", box: { x0: 118, y0: 252, x1: 164, y1: 268 } },
    { text: "ModelB", box: { x0: 238, y0: 252, x1: 284, y1: 268 } },
  ];

  const extracted = extractChartFromOcrAndPixels({ rgba, width: W, height: H, ocrLines });
  assert.equal(extracted.chartType, "grouped-bar");
  assert.equal(extracted.unit, "tok/s");
  assert.deepEqual(extracted.categories, ["ModelA", "ModelB"]);
  assert.equal(extracted.series.length, 2);
  assert.deepEqual(extracted.series[0].values, [75, 50]);
  assert.deepEqual(extracted.series[1].values, [25, 50]);
  assert.equal(extracted.nanCount, 0);

  // Overlay drawer sanity check
  const overlayCtx = createFakeCanvasCtx();
  drawOverlayOnContext(overlayCtx, extracted.overlays, "all");
  assert.ok(overlayCtx.ops.some((o) => Array.isArray(o) && o[0] === "strokeRect"));
});

test("single-series uploaded chart with anti-aliased bar edges never spawns phantom zero series", () => {
  // Exact 800x520 reproduction: values 37/81/55/22, y ticks 0..100, single bar color + AA blend edges toward white
  const W = 800;
  const H = 520;
  const { rgba, fillRect } = createRasterBuffer(W, H);
  const plotLeft = 100;
  const plotTop = 80;
  const plotBottom = 420; // height = 340 px => 3.4 px per unit
  const barRgb = [37, 99, 235];
  const aaMid = [124, 161, 243]; // ~40% blend toward white (distant enough from barRgb to form its own cluster)
  const aaLight = [189, 208, 249]; // ~70% blend toward white

  // Axes & horizontal gridlines
  fillRect(plotLeft, plotTop, 2, plotBottom - plotTop + 2, [42, 42, 42]);
  fillRect(plotLeft, plotBottom, 640, 2, [42, 42, 42]);
  for (const t of [25, 50, 75, 100]) {
    const gy = Math.round(plotBottom - (t / 100) * (plotBottom - plotTop));
    fillRect(plotLeft + 2, gy, 638, 1, [225, 225, 225]);
  }

  const values = [37, 81, 55, 22];
  const xs = [190, 340, 490, 640];
  for (let i = 0; i < values.length; i++) {
    const bh = Math.round((values[i] / 100) * (plotBottom - plotTop));
    const y0 = plotBottom - bh;
    const x0 = xs[i] - 32;
    // Left & right anti-aliased edge strips (2px each of mid & light white-blended tints)
    fillRect(x0 - 4, y0, 2, bh, aaLight);
    fillRect(x0 - 2, y0, 2, bh, aaMid);
    fillRect(x0, y0, 64, bh, barRgb);
    fillRect(x0 + 64, y0, 2, bh, aaMid);
    fillRect(x0 + 66, y0, 2, bh, aaLight);
  }

  const ocrLines = [
    { text: "Regional Latency (ms)", box: { x0: 80, y0: 14, x1: 360, y1: 42 } },
    ...[0, 25, 50, 75, 100].map((v) => {
      const cy = Math.round(plotBottom - (v / 100) * (plotBottom - plotTop));
      return { text: String(v), box: { x0: 44, y0: cy - 8, x1: 84, y1: cy + 8 } };
    }),
    ...["North", "South", "East", "West"].map((lbl, idx) => ({
      text: lbl,
      box: { x0: xs[idx] - 28, y0: plotBottom + 14, x1: xs[idx] + 28, y1: plotBottom + 34 },
    })),
  ];

  const res = extractChartFromOcrAndPixels({ rgba, width: W, height: H, ocrLines });
  assert.equal(res.chartType, "bar", "single-series chart must not become grouped-bar");
  assert.equal(res.series.length, 1, `expected 1 series, got ${res.series.length}`);
  assert.deepEqual(res.categories, ["North", "South", "East", "West"]);
  assert.deepEqual(res.series[0].values, [37, 81, 55, 22]);
  assert.equal(res.nanCount, 0);
});

test("value labels above bars never corrupt y-ticks or drop leftmost bar, and missing x-labels fall back to Item n with warning", () => {
  // Exact 800x520 red bar chart (North=37, South=81, East=55, West=22) with dark 20px value callouts 4px above each bar
  const W = 800;
  const H = 520;
  const { rgba, fillRect } = createRasterBuffer(W, H);
  const plotLeft = 100;
  const plotTop = 80;
  const plotBottom = 420;
  const barRgb = [214, 48, 49];

  fillRect(plotLeft, plotTop, 2, plotBottom - plotTop + 2, [35, 35, 35]);
  fillRect(plotLeft, plotBottom, 640, 2, [35, 35, 35]);

  const values = [37, 81, 55, 22];
  const labels = ["North", "South", "East", "West"];
  const xs = [180, 330, 480, 630];
  const calloutBoxes = [];

  for (let i = 0; i < values.length; i++) {
    const bh = Math.round((values[i] / 100) * (plotBottom - plotTop));
    const y0 = plotBottom - bh;
    fillRect(xs[i] - 32, y0, 64, bh, barRgb);
    // Value callout 4px above bar top — leftmost "37" sits at x=166..194 (within 28% width!)
    calloutBoxes.push({
      text: String(values[i]),
      box: { x0: xs[i] - 14, y0: y0 - 24, x1: xs[i] + 14, y1: y0 - 4 },
    });
  }

  const baseOcr = [
    { text: "Quarterly Errors", box: { x0: 80, y0: 14, x1: 310, y1: 42 } },
    ...[0, 25, 50, 75, 100].map((v) => {
      const cy = Math.round(plotBottom - (v / 100) * (plotBottom - plotTop));
      return { text: String(v), box: { x0: 44, y0: cy - 8, x1: 84, y1: cy + 8 } };
    }),
    ...calloutBoxes,
  ];

  // Case A: All 4 X-labels + 4 above-bar value callouts -> strictly 4 bars, North/37 preserved, callouts kept out of y-ticks!
  const withAllX = [
    ...baseOcr,
    ...labels.map((lbl, idx) => ({
      text: lbl,
      box: { x0: xs[idx] - 28, y0: plotBottom + 14, x1: xs[idx] + 28, y1: plotBottom + 34 },
    })),
  ];
  const resAll = extractChartFromOcrAndPixels({ rgba, width: W, height: H, ocrLines: withAllX });
  assert.equal(resAll.chartType, "bar");
  assert.equal(resAll.series.length, 1);
  assert.deepEqual(resAll.categories, ["North", "South", "East", "West"]);
  assert.deepEqual(resAll.series[0].values, [37, 81, 55, 22]);
  assert.equal(resAll.warnings.length, 0);
  const northCallout = resAll.overlays.ocrBoxes.find((b) => b.text === "37");
  assert.equal(northCallout?.role, "callout", "above-bar value label must be classified as callout, never y-tick");

  // Case B: Missing leftmost X-label (only 3 X-labels for 4 rendered bars) -> never drops bar 1; falls back to "Item 1" + warning!
  const withMissingX = [
    ...baseOcr,
    ...labels.slice(1).map((lbl, idx) => ({
      text: lbl,
      box: { x0: xs[idx + 1] - 28, y0: plotBottom + 14, x1: xs[idx + 1] + 28, y1: plotBottom + 34 },
    })),
  ];
  const resMissing = extractChartFromOcrAndPixels({ rgba, width: W, height: H, ocrLines: withMissingX });
  assert.equal(resMissing.series.length, 1);
  assert.deepEqual(resMissing.categories, ["Item 1", "South", "East", "West"]);
  assert.deepEqual(resMissing.series[0].values, [37, 81, 55, 22]);
  assert.ok(resMissing.warnings.length >= 1, "must warn when fewer x-labels than measured bar columns");
});

// ── 3. Stage 2 VLM Parsing, Residuals, 4 SVG Modes, Sort & OWASP Exports ─────

test("Stage 2 VLM JSON fusion, residual checks, 4-mode SVG re-plotting, sorting, and OWASP formula-safe exports", () => {
  const s1 = normalizeDataset({
    title: "Latency",
    unit: "ms",
    chartType: "bar",
    categories: ["Q1", "Q2", "Q3"],
    series: [{ name: "p95", values: [144, 116, 92] }],
  });

  const prompt = buildChartVlmPrompt({
    ocrLines: [{ text: "Q1" }, { text: "144" }],
    stage1Dataset: s1,
  });
  assert.match(prompt, /strict JSON ONLY/);
  assert.match(prompt, /Stage 1 geometry table/);

  const dims = computeBoundedVlmDimensions(860, 560);
  assert.equal(dims.width % 32, 0);
  assert.equal(dims.height % 32, 0);

  const rawVlm =
    '```json\n{"title":"Quarterly Latency","chartType":"bar","unit":"ms","categories":["Q1","Q2","Q3"],"series":[{"name":"p95","values":[144,118,92]}]}\n```';
  assert.equal(extractJsonFromVlmOutput(rawVlm).ok, true);
  const parsed = parseVlmChartDataset(rawVlm, s1);
  assert.equal(parsed.ok, true);
  assert.deepEqual(parsed.dataset.series[0].values, [144, 118, 92]);

  const diag = computeDatasetDiagnostics(parsed.dataset, s1);
  assert.equal(diag.nanCount, 0);
  assert.equal(diag.residual.maxDelta, 2);
  assert.equal(diag.residual.mae, 0.67);

  // Sorting & Normalized %
  const asc = transformDatasetForPlot(parsed.dataset, { mode: "vertical-bar", sortMode: "asc" });
  assert.deepEqual(asc.categories, ["Q3", "Q2", "Q1"]);
  const desc = transformDatasetForPlot(parsed.dataset, { mode: "vertical-bar", sortMode: "desc" });
  assert.deepEqual(desc.categories, ["Q1", "Q2", "Q3"]);
  const norm = transformDatasetForPlot(parsed.dataset, { mode: "normalized-pct", sortMode: "original" });
  assert.equal(norm.unit, "%");
  const normSum = norm.series[0].values.reduce((a, b) => a + b, 0);
  assert.ok(Math.abs(normSum - 100) <= 0.2);

  // All 4 SVG modes render cleanly in pure DOM AND standalone XML string
  for (const mode of REPLOT_MODES) {
    const svgDoc = createMinimalSvgDoc();
    const svgEl = svgDoc.createElementNS("http://www.w3.org/2000/svg", "svg");
    renderSvgChartToElement(svgDoc, svgEl, parsed.dataset, { mode, sortMode: SORT_MODES[0] });
    assert.ok(svgEl.children.length > 6, `SVG mode ${mode} must append vector elements`);

    const xml = buildStandaloneSvgString(parsed.dataset, { mode });
    assert.match(xml, /^<svg xmlns="http:\/\/www\.w3\.org\/2000\/svg"/);
    assert.match(xml, /<\/svg>\n$/);
  }

  // OWASP formula-injection neutralization
  assert.equal(sanitizeFormulaCell('=HYPERLINK("http://evil")'), '\'=HYPERLINK("http://evil")');
  assert.equal(escapeCsvCell("+CMD|'/C calc'!A0"), "'+CMD|'/C calc'!A0");
  const hostile = normalizeDataset({
    title: "=EvilTitle",
    unit: "ms",
    categories: ["=SUM(A1)", "Normal"],
    series: [{ name: "@Inject", values: [10, 20] }],
  });
  const csv = buildCsvExport(hostile);
  assert.match(csv, /^Category,'@Inject \(ms\)/);
  assert.match(csv, /'=SUM\(A1\),10/);

  const json = JSON.parse(buildJsonExport({ dataset: hostile, sourceName: "+Malicious" }));
  assert.equal(json.schema, "webai.chart-digitizer.v1");
  assert.equal(json.source.name, "'+Malicious");
  assert.equal(json.chart.title, "'=EvilTitle");
  assert.equal(json.models.stage1OcrDetector.hfRepo, "PaddlePaddle/PP-OCRv5_mobile_det_onnx");
  assert.equal(json.models.stage2ChartVlm.hfRepo, "onnx-community/Qwen3.5-0.8B-ONNX");
});

// ── 4. StageWorkerClient FIFO, Token Streaming, Dispose & WebMCP ─────────────

test("StageWorkerClient coalesces loads, serializes FIFO requests, streams tokens, disposes cleanly, and registers WebMCP", async () => {
  for (const [key, url] of Object.entries(WORKER_URLS)) {
    assert.ok(existsSync(fileURLToPath(url)), `missing worker file for ${key}: ${url.href}`);
  }

  const fakeWorker = createFakeWorker();
  const client = new StageWorkerClient({
    label: "Qwen3.5-0.8B VLM",
    workerUrl: WORKER_URLS.qwenVlm,
    workerFactory: () => fakeWorker,
  });

  const p1 = client.load();
  const p2 = client.load();
  assert.equal(fakeWorker.posted.length, 1);

  fakeWorker.emit({ type: "ready", device: "webgpu", dtype: "q4f16" });
  const [r1, r2] = await Promise.all([p1, p2]);
  assert.equal(r1.dtype, "q4f16");
  assert.equal(r2.device, "webgpu");

  const tokens = [];
  const req1 = client.request({ type: "extract" }, { onToken: (t) => tokens.push(t.chunk) });
  const req2 = client.request({ type: "extract" });
  assert.equal(fakeWorker.posted.length, 2);

  fakeWorker.emit({ type: "token", id: fakeWorker.posted[1].id, chunk: '{"title":' });
  assert.deepEqual(tokens, ['{"title":']);

  fakeWorker.emit({ type: "result", id: fakeWorker.posted[1].id, text: '{"title":"ok"}' });
  assert.equal((await req1).text, '{"title":"ok"}');
  assert.equal(fakeWorker.posted.length, 3);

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
  const reg = registerChartDigitizerWebMcpTools(
    {
      getState: () => ({ presetId: "gpu-wasm-throughput", replotMode: "vertical-bar" }),
      selectAndConfigure: (args) => ({ ok: true, ...args }),
      exportData: (fmt) => `exported:${fmt}`,
    },
    fakeContext,
  );
  assert.deepEqual(reg.registered, [
    "inspect_chart_digitizer_state",
    "select_chart_preset_or_view",
    "export_chart_digitizer_data",
  ]);
  assert.equal((await tools.get("inspect_chart_digitizer_state").execute()).presetId, "gpu-wasm-throughput");
  assert.equal((await tools.get("export_chart_digitizer_data").execute({ format: "svg" })), "exported:svg");
  reg.cleanup();
  assert.equal(aborted, true);
});

// ── 5. Static Design-System, Pin Isolation, Show-Code, Thumb & Wiring Gates ──

test("showcases/chart-digitizer static invariants: zero hex, zero innerHTML, local pin, balanced show-code, thumb & wiring", () => {
  const html = read("showcases/chart-digitizer/index.html");
  const css = read("showcases/chart-digitizer/styles.css");
  const appJs = read("showcases/chart-digitizer/app.js");
  const coreJs = read("showcases/chart-digitizer/chart-core.mjs");
  const procJs = read("showcases/chart-digitizer/procedural-charts.mjs");
  const vlmWorker = read("showcases/chart-digitizer/chart-vlm-worker.js");
  const manifest = read("showcases/chart-digitizer/manifest.webmanifest");
  const iconSvg = read("showcases/chart-digitizer/icon.svg");

  // App-first layout order
  const wsPos = html.indexOf('id="workspaceFrame"');
  const engPos = html.indexOf('id="engine-models"');
  const aboutPos = html.indexOf('id="about-code"');
  assert.ok(wsPos > 0 && engPos > wsPos && aboutPos > engPos);

  // Canonical URL, standalone popover -> charts.webai.show, ?standalone=1, shared loaders, dialog
  assert.match(html, /rel="canonical" href="https:\/\/webai\.show\/showcases\/chart-digitizer\/"/);
  assert.match(html, /id="studio-app-popover"/);
  assert.match(html, /href="https:\/\/charts\.webai\.show"/);
  assert.match(html, /get\("standalone"\) === "1"/);
  assert.match(html, /createModelLoader/);
  assert.match(html, /createModelPack/);
  assert.match(html, /initStudioBar/);
  assert.match(html, /hydrateShowCode/);
  assert.match(html, /data-no-media-enhance/);
  assert.match(html, /id="exportDialog"[^>]*closedby="any"/);
  assert.match(html, /id="vlmRawDetails"/);
  assert.match(html, /id="vlmRawPre"/);
  assert.match(appJs, /tuckIndividual:\s*true/);
  assert.match(appJs, /triggerPrimaryAction\(\)/);
  assert.match(appJs, /vlmRawPre\.textContent\s*=/);
  assert.match(appJs, /vlmHitTokenLimit/);
  assert.match(appJs, /vlmMaxTokens\s*=\s*448/);

  // Zero camera/mic/geolocation APIs
  for (const [name, src] of [
    ["index.html", html],
    ["app.js", appJs],
    ["chart-core.mjs", coreJs],
    ["procedural-charts.mjs", procJs],
  ]) {
    assert.doesNotMatch(
      src,
      /getUserMedia|MediaRecorder|AudioWorklet|navigator\.geolocation/i,
      `${name} must stay zero camera/mic/geo`,
    );
  }

  // Isolated runtime pin strictly inside chart-vlm-worker.js ONLY
  assert.ok(
    vlmWorker.includes('const TRANSFORMERS_URL = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2";'),
    "chart-vlm-worker.js must pin @huggingface/transformers@4.3.2 locally",
  );
  for (const [name, src] of [
    ["index.html", html],
    ["app.js", appJs],
    ["chart-core.mjs", coreJs],
    ["procedural-charts.mjs", procJs],
  ]) {
    assert.doesNotMatch(src, /cdn\.jsdelivr\.net|unpkg\.com|esm\.sh/, `${name} must not embed CDN URLs`);
    assert.doesNotMatch(src, /@\d+\.\d+\.\d+[:.,;!?]/, `${name} must not have trailing punctuation after @version`);
  }

  // NON_LITERAL_STAGE_PATTERNS compliance across all HTML + JS/MJS files
  const NON_LITERAL_STAGE_PATTERNS = [
    /\bpipeline\s*\(\s*["'`][^"'`]*["'`]\s*,\s*(?!["'`)\s])/g,
    /(?<![\w$-])modelId\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
    /(?<![\w$-])model\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
    /\bfrom_?pretrained\s*\(\s*(?!["'`)\s])/gi,
  ];
  for (const [name, src] of [
    ["index.html", html],
    ["app.js", appJs],
    ["chart-core.mjs", coreJs],
    ["procedural-charts.mjs", procJs],
    ["chart-vlm-worker.js", vlmWorker],
  ]) {
    for (const re of NON_LITERAL_STAGE_PATTERNS) {
      re.lastIndex = 0;
      const m = re.exec(src);
      assert.equal(m, null, `non-literal stage load in ${name}: ${m?.[0] || ""}`);
    }
  }

  // Zero .innerHTML and zero raw hex literals across all owned showcase files
  for (const [name, src] of [
    ["index.html", html],
    ["styles.css", css],
    ["app.js", appJs],
    ["chart-core.mjs", coreJs],
    ["procedural-charts.mjs", procJs],
    ["chart-vlm-worker.js", vlmWorker],
    ["manifest.webmanifest", manifest],
    ["icon.svg", iconSvg],
  ]) {
    assert.doesNotMatch(src, /\.innerHTML\b/, `${name} must not use .innerHTML`);
    assert.doesNotMatch(src, /#[0-9a-fA-F]{3,8}\b/, `${name} must not contain raw hex literals`);
  }

  // Strict CSS design-system rules
  assert.doesNotMatch(css, /\bdashed\b/i, "styles.css must not use dashed borders");
  assert.doesNotMatch(css, /\b999px\b/, "styles.css must not use 999px pill bloat");
  assert.doesNotMatch(css, /var\(--(?:ok|err)\)/, "styles.css must use --good/--bad tokens");
  assert.match(css, /\[hidden\]\s*\{\s*display:\s*none\s*!important;/);

  // Valid PWA manifest matching MAGIC_CANVAS_FILE_HANDLERS & local icon.svg
  const parsedManifest = JSON.parse(manifest);
  assert.equal(parsedManifest.display, "standalone");
  assert.equal(parsedManifest.short_name, "Chart Digitizer");
  assert.ok(Array.isArray(parsedManifest.file_handlers) && parsedManifest.file_handlers.length === 1);
  assert.ok(parsedManifest.file_handlers[0].accept["image/*"]);
  assert.match(iconSvg, /<svg\b/);

  // Every show-code panel points to a real file, valid bounds, AND parses cleanly in vm.Script
  const panels = [
    ...html.matchAll(
      /<details\b[^>]*class="show-code"[^>]*data-src="([^"]+)"[^>]*data-lines="(\d+)-(\d+)"/g,
    ),
  ];
  assert.equal(panels.length, 6, `expected 6 show-code panels, got ${panels.length}`);
  for (const [, src, startStr, endStr] of panels) {
    const abs = resolve(DIR, src);
    assert.ok(existsSync(abs), `show-code data-src missing: ${src}`);
    const lines = readFileSync(abs, "utf8").split("\n");
    const start = Number(startStr);
    const end = Number(endStr);
    assert.ok(start >= 1 && end >= start && end <= lines.length, `invalid bounds ${start}-${end} for ${src}`);
    const slice = lines.slice(start - 1, end).join("\n").replace(/^export\s+/gm, "");
    assert.doesNotThrow(
      () => new vm.Script(slice),
      `show-code slice ${src}:${start}-${end} must be syntactically balanced`,
    );
  }

  // Live-captured 1080x720 VP8X WebP thumbnail matches reports/w31-chart-digitizer-wiring.json sha256/bytes
  const thumbPath = join(ROOT, "showcases/thumbs/chart-digitizer.webp");
  assert.ok(existsSync(thumbPath), "showcases/thumbs/chart-digitizer.webp must exist");
  const thumbBytes = readFileSync(thumbPath);
  assert.ok(thumbBytes.byteLength > 10000, "chart-digitizer.webp must be a real captured image");
  assert.equal(thumbBytes.subarray(0, 4).toString("ascii"), "RIFF");
  assert.equal(thumbBytes.subarray(8, 12).toString("ascii"), "WEBP");
  assert.equal(thumbBytes.subarray(12, 16).toString("ascii"), "VP8X");
  const w = 1 + (thumbBytes[24] | (thumbBytes[25] << 8) | (thumbBytes[26] << 16));
  const h = 1 + (thumbBytes[27] | (thumbBytes[28] << 8) | (thumbBytes[29] << 16));
  assert.equal(w, 1080);
  assert.equal(h, 720);

  const wiringPath = join(ROOT, "reports/w31-chart-digitizer-wiring.json");
  assert.ok(existsSync(wiringPath), "reports/w31-chart-digitizer-wiring.json must exist");
  const wiring = JSON.parse(readFileSync(wiringPath, "utf8"));
  const expectedHash = createHash("sha256").update(thumbBytes).digest("hex");
  assert.equal(wiring.imageProvenanceLedgerEntry.hash, expectedHash);
  assert.equal(wiring.imageProvenanceLedgerEntry.bytes, thumbBytes.byteLength);
  assert.equal(wiring.imageProvenanceLedgerEntry.depictsPeople, false);
  assert.equal(wiring.imageProvenanceLedgerEntry.depictsIdentifiablePerson, false);
  assert.equal(wiring.imageProvenanceLedgerEntry.rightsCleared, true);
  assert.equal(wiring.imageProvenanceLedgerEntry.provenance.kind, "first-party");
  assert.equal(
    wiring.imageProvenanceLedgerEntry.provenance.sourceUrl,
    "https://webai.show/showcases/chart-digitizer/",
  );
  assert.equal(wiring.usesTransformers432, true);
  assert.equal(wiring.runtimePinAllowlistEntry.version, "4.3.2");
  assert.equal(wiring.workerSubdomainEntry.host, "charts.webai.show");
  assert.equal(wiring.workerSubdomainEntry.themeColor, "#3f35e8");
  assert.equal(wiring.workerSubdomainEntry.backgroundColor, "#f9f8f4");
  assert.equal(wiring.workerSubdomainEntry.permissionsPolicy, "camera=(), microphone=(), geolocation=()");
  assert.equal(wiring.workerSubdomainEntry.fileHandlersConst, "MAGIC_CANVAS_FILE_HANDLERS");
  assert.equal(wiring.wranglerRoute.pattern, "charts.webai.show");
  assert.match(wiring.showcasesIndexCardHtml, /thumbs\/chart-digitizer\.webp/);
  assert.match(wiring.showcasesIndexCardHtml, /data-cat="vision"/);
  assert.match(wiring.showcasesIndexCardHtml, /loading="lazy"/);
  assert.equal(wiring.commandPaletteEntry.id, "showcase:chart-digitizer");
  assert.ok(Array.isArray(wiring.guidanceConsulted) && wiring.guidanceConsulted.length >= 7);

  // Critique artifact passes validateCritique with zero errors
  const critique = JSON.parse(read("showcases/chart-digitizer/_questions.json"));
  assert.deepEqual(validateCritique(critique), [], "_questions.json must pass validateCritique");
});
