// Comprehensive browser-free unit & structural contract tests for
// /showcases/upscale-lab/ (Wave 29 Signature Showcase #48: 4× Upscale, Deblur & Rescue Darkroom).

import { test } from "node:test";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { existsSync, readFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import vm from "node:vm";

import {
  APISR_DTYPE,
  APISR_LICENSE,
  APISR_MODEL_ID,
  APISR_REVISION,
  APISR_SIZE_MB,
  blitTileCore,
  buildBenchmarkReportJson,
  buildDegradedInputRgba,
  clampSplitPct,
  COMPARE_SR_SIZE_MB,
  computeDetailGainRgba,
  computeLoupeGeometry,
  computePendingDownloadMB,
  computePsnrRgba,
  computeRequiredModels,
  computeRestorationMetrics,
  computeSharpnessRgba,
  computeSsimRgba,
  computeWorkingInputDims,
  DEGRADATION_PRESETS,
  ESRGAN_LICENSE,
  ESRGAN_MODEL_ID,
  ESRGAN_SIZE_MB,
  FAST_SR_SIZE_MB,
  FULL_PACK_SIZE_MB,
  getDegradationPreset,
  getPreStage,
  getSamplePlate,
  getUpscalerMode,
  NAFNET_LICENSE,
  NAFNET_MODEL_ID,
  NAFNET_SIZE_MB,
  planTiles,
  PRE_STAGES,
  resampleRgbaBilinear,
  SAMPLE_PLATES,
  sanitizeReportText,
  SCALE_FACTOR,
  SCUNET_LICENSE,
  SCUNET_MODEL_ID,
  SCUNET_SIZE_MB,
  simulateJpegBlockyRgba,
  simulateMotionBlurRgba,
  simulateSensorGrainRgba,
  SPLIT_MAX_PCT,
  SPLIT_MIN_PCT,
  UPSCALER_MODES,
} from "../showcases/upscale-lab/upscale-core.mjs";
import {
  isDisposedError,
  registerUpscaleLabWebMcpTools,
  StageWorkerClient,
  WORKER_URLS,
  yieldToMain,
} from "../showcases/upscale-lab/app.js";
import { validateCritique } from "../scripts/conformance-lib.mjs";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");
const DIR = join(ROOT, "showcases/upscale-lab");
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

// ── 1. Grounded Model Budgets, Licenses & Zero-Person Media Presets ──────────

test("grounded CPU WASM model metadata, GPL-3.0 primary license, and 4 zero-person media/assets plates", () => {
  assert.equal(APISR_MODEL_ID, "Xenova/4x_APISR_GRL_GAN_generator-onnx");
  assert.equal(APISR_REVISION, "5e55535f4fce1f4b3e4ab1c24835b86f08e7ba8f");
  assert.equal(APISR_DTYPE, "fp32");
  assert.equal(APISR_LICENSE, "GPL-3.0");
  assert.equal(APISR_SIZE_MB, 6.5);

  assert.equal(ESRGAN_MODEL_ID, "SceneWorks/real-esrgan-onnx");
  assert.equal(ESRGAN_LICENSE, "BSD-3-Clause");
  assert.equal(ESRGAN_SIZE_MB, 67);

  assert.equal(NAFNET_MODEL_ID, "opencv/deblurring_nafnet");
  assert.equal(NAFNET_LICENSE, "MIT");
  assert.equal(NAFNET_SIZE_MB, 92);

  assert.equal(SCUNET_MODEL_ID, "Heliosoph/scunet-onnx");
  assert.equal(SCUNET_LICENSE, "Apache-2.0");
  assert.equal(SCUNET_SIZE_MB, 75);

  assert.equal(FAST_SR_SIZE_MB, 6.5);
  assert.equal(COMPARE_SR_SIZE_MB, 73.5);
  assert.equal(FULL_PACK_SIZE_MB, 240.5);
  assert.equal(SCALE_FACTOR, 4);

  // All 4 zero-person rights-cleared media/assets/* plates exist locally with Wikimedia Commons attribution
  assert.equal(SAMPLE_PLATES.length, 4);
  assert.deepEqual(
    SAMPLE_PLATES.map((p) => p.id),
    ["bicycle-object", "city-street", "mountain-landscape", "obj-cat"],
  );
  for (const plate of SAMPLE_PLATES) {
    assert.ok(plate.src.startsWith("../../media/assets/"), `must reuse media/assets: ${plate.src}`);
    assert.ok(existsSync(resolve(DIR, plate.src)), `missing webp asset: ${plate.src}`);
    assert.ok(existsSync(resolve(DIR, plate.fallbackSrc)), `missing jpg fallback: ${plate.fallbackSrc}`);
    assert.doesNotMatch(plate.id, /person|people|face|portrait|crowd/i);
    assert.ok(plate.attribution.length > 10);
    assert.ok(plate.sourceUrl.startsWith("https://commons.wikimedia.org/"));
  }
  assert.equal(getSamplePlate("unknown").id, "bicycle-object");
  assert.equal(getDegradationPreset("unknown").id, "jpeg-blocky");
  assert.equal(getPreStage("unknown").id, "none");
  assert.equal(getUpscalerMode("unknown").id, "apisr");
});

// ── 2. Exact 4x Tiling Geometry, pad_size=4 Cropping & Pipeline Planner ─────

test("overlapping 4x tile planner and blitTileCore handle arbitrary non-multiple-of-4 inputs with exact 4x output", () => {
  const dims = computeWorkingInputDims(1600, 1200, 128);
  assert.deepEqual(dims, { inW: 128, inH: 96, outW: 512, outH: 384 });

  // Non-multiple-of-4 input: 97x73 -> exact 388x292 output even when Swin2SR pad_size=4 emits wider tiles
  const plan = planTiles(97, 73, 64, 8);
  assert.equal(plan.outW, 97 * 4);
  assert.equal(plan.outH, 73 * 4);
  assert.equal(plan.cols, 2);
  assert.equal(plan.rows, 2);
  assert.equal(plan.tiles.length, 4);

  const dst = new Uint8ClampedArray(plan.outW * plan.outH * 4);
  let coveredPixels = 0;
  for (const tile of plan.tiles) {
    // Simulate Swin2SR pad_size=4 extra right/bottom padding on the upscaled tile
    const paddedW = Math.ceil(tile.tw / 4) * 4 * 4;
    const paddedH = Math.ceil(tile.th / 4) * 4 * 4;
    const srcRgb = new Uint8Array(paddedW * paddedH * 3).fill(180);
    const nans = blitTileCore(dst, plan.outW, srcRgb, paddedW, 3, tile);
    assert.equal(nans, 0);
    coveredPixels += tile.validW * tile.validH;
  }
  assert.equal(coveredPixels, plan.outW * plan.outH, "tiles must cover exact 4W x 4H output without gaps");
  assert.equal(dst[0], 180);
  assert.equal(dst[dst.length - 1], 255);

  // Required model & pending MB calculations
  assert.deepEqual(computeRequiredModels({ preStage: "none", upscaler: "apisr" }), ["apisr"]);
  assert.deepEqual(computeRequiredModels({ preStage: "nafnet", upscaler: "apisr" }), ["nafnet", "apisr"]);
  assert.deepEqual(computeRequiredModels({ preStage: "scunet", upscaler: "compare" }), ["scunet", "apisr", "esrgan"]);
  assert.equal(computePendingDownloadMB({ preStage: "none", upscaler: "apisr" }, {}), 6.5);
  assert.equal(computePendingDownloadMB({ preStage: "nafnet", upscaler: "apisr" }, { apisr: true }), 92);
  assert.equal(computePendingDownloadMB({ preStage: "scunet", upscaler: "compare" }, { apisr: true, esrgan: true, scunet: true }), 0);

  // Split-wipe range clamping (25%..75%) & loupe geometry bounds
  assert.equal(clampSplitPct(10), SPLIT_MIN_PCT);
  assert.equal(clampSplitPct(95), SPLIT_MAX_PCT);
  assert.equal(clampSplitPct(50), 50);
  const loupe = computeLoupeGeometry({ normX: 0.5, normY: 0.5, imgW: 512, imgH: 384, stageW: 640, stageH: 480, magnification: 4 });
  assert.equal(loupe.magnification, 4);
  assert.ok(loupe.sx >= 0 && loupe.sy >= 0 && loupe.sx + loupe.sw <= 512 && loupe.sy + loupe.sh <= 384);
});

// ── 3. Deterministic Degradation Simulator & Live Quality Metrics ────────────

test("degradation simulator (JPEG blocky, motion blur, sensor grain, raw crop) and sharpness/PSNR/SSIM/detail-gain metrics", () => {
  const W = 64;
  const H = 64;
  // Synthetic crisp high-contrast checkerboard/stripe pattern
  const clean = new Uint8ClampedArray(W * H * 4);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const o = (y * W + x) * 4;
      const v = ((x >> 2) + (y >> 2)) % 2 === 0 ? 225 : 35;
      clean[o] = v;
      clean[o + 1] = Math.min(255, v + 10);
      clean[o + 2] = Math.max(0, v - 10);
      clean[o + 3] = 255;
    }
  }

  const sharpClean = computeSharpnessRgba(clean, W, H);
  assert.ok(sharpClean > 500, `clean high-contrast pattern should have high sharpness, got ${sharpClean}`);

  // Motion blur reduces sharpness cleanly
  const blurred = simulateMotionBlurRgba(clean, W, H, 0.85, 0);
  assert.ok(computeSharpnessRgba(blurred, W, H) < sharpClean, "motion blur must reduce Laplacian sharpness");

  // Sensor grain is deterministic for same seed and lowers PSNR
  const grainA = simulateSensorGrainRgba(clean, W, H, 0.7, 1337);
  const grainB = simulateSensorGrainRgba(clean, W, H, 0.7, 1337);
  assert.deepEqual(grainA, grainB, "sensor grain simulator must be deterministic");
  assert.ok(computePsnrRgba(clean, grainA, W, H) < 35);

  // JPEG blocky corrupts blocks cleanly
  const blocky = simulateJpegBlockyRgba(clean, W, H, 0.8);
  assert.ok(computePsnrRgba(clean, blocky, W, H) < 35);

  // Raw crop skips synthetic corruption
  const rawSmall = buildDegradedInputRgba(clean, W, H, 16, 16, { mode: "raw-crop", strength: 0.9 });
  const directSmall = resampleRgbaBilinear(clean, W, H, 16, 16);
  assert.deepEqual(rawSmall, directSmall, "raw-crop mode must bypass synthetic corruption");

  // Exact PSNR & SSIM sanity checks
  assert.equal(computePsnrRgba(clean, clean, W, H), 99.99);
  assert.equal(computeSsimRgba(clean, clean, W, H), 1);
  const ssimBlur = computeSsimRgba(clean, blurred, W, H);
  assert.ok(ssimBlur > 0 && ssimBlur < 0.99, `blurred SSIM should drop below 1, got ${ssimBlur}`);

  // Detail-gain & composite restoration metrics + benchmark JSON OWASP sanitization
  const detail = computeDetailGainRgba(blurred, clean, W, H);
  assert.equal(detail.rgba.length, W * H * 4);
  assert.ok(detail.meanAbsDelta > 5);

  const m = computeRestorationMetrics({ bicubicRgba: blurred, neuralRgba: clean, refRgba: clean, width: W, height: H });
  assert.equal(m.nanCount, 0);
  assert.equal(m.hasReference, true);
  assert.ok(m.sharpnessRatio > 1.5);
  assert.equal(m.ssimNeural, 1);

  assert.equal(sanitizeReportText('=HYPERLINK("x")'), '\'=HYPERLINK("x")');
  const json = JSON.parse(
    buildBenchmarkReportJson({
      sourceLabel: "=formula.png",
      metrics: m,
      timings: { apisrMs: 810, totalMs: 850, tilesCompleted: 2 },
    }),
  );
  assert.equal(json.schema, "webai.upscale-lab-benchmark.v1");
  assert.equal(json.source, "'=formula.png");
  assert.equal(json.licenses.apisr.license, "GPL-3.0");
  assert.equal(json.dimensions.exact4x, true);
  assert.equal(json.integrity.nanCount, 0);
});

// ── 4. StageWorkerClient FIFO Lifecycle, Tile Streaming, Cancel & WebMCP ────

test("StageWorkerClient handles load coalescing, tiled streaming progress, cancel, dispose, and WebMCP", async () => {
  for (const [key, url] of Object.entries(WORKER_URLS)) {
    assert.ok(existsSync(fileURLToPath(url)), `missing worker file for ${key}: ${url.href}`);
  }

  const fakeWorker = createFakeWorker();
  const client = new StageWorkerClient({
    label: "4× APISR",
    workerUrl: WORKER_URLS.apisr,
    workerFactory: () => fakeWorker,
  });

  const p1 = client.load();
  const p2 = client.load();
  assert.equal(fakeWorker.posted.length, 1, "concurrent load calls must coalesce");
  fakeWorker.emit({ type: "ready", device: "wasm", dtype: "fp32" });
  const [r1, r2] = await Promise.all([p1, p2]);
  assert.equal(r1.dtype, "fp32");
  assert.equal(r2.device, "wasm");

  const tileUpdates = [];
  client.onStream = (ev) => tileUpdates.push(`${ev.done}/${ev.total}`);
  const req1 = client.request({ type: "run" });
  const req2 = client.request({ type: "run" });
  assert.equal(fakeWorker.posted.length, 2, "second request must wait in FIFO queue");

  fakeWorker.emit({ type: "tileProgress", id: fakeWorker.posted[1].id, done: 1, total: 2 });
  fakeWorker.emit({ type: "tileProgress", id: fakeWorker.posted[1].id, done: 2, total: 2 });
  assert.deepEqual(tileUpdates, ["1/2", "2/2"]);

  fakeWorker.emit({ type: "result", id: fakeWorker.posted[1].id, outW: 512, outH: 384 });
  const res1 = await req1;
  assert.equal(res1.outW, 512);
  assert.equal(fakeWorker.posted.length, 3, "queued request dispatches after first resolves");

  client.cancel();
  fakeWorker.emit({ type: "cancelled", id: fakeWorker.posted[2].id });
  await assert.rejects(req2, (err) => isDisposedError(err));

  await client.dispose("released");
  assert.equal(fakeWorker.terminated, true);
  await yieldToMain();

  // WebMCP registration & AbortController cleanup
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
  const reg = registerUpscaleLabWebMcpTools(
    {
      getSnapshot: () => ({ upscaler: "apisr", splitPct: 50 }),
      applySettings: ({ splitPct }) => ({ ok: true, splitPct }),
      exportBenchmark: () => ({ reportJson: "{}" }),
    },
    fakeContext,
  );
  assert.deepEqual(reg.registered, [
    "inspect_upscale_darkroom_state",
    "configure_rescue_pipeline",
    "export_restoration_benchmark_json",
  ]);
  assert.equal((await tools.get("configure_rescue_pipeline").execute({ splitPct: 60 })).splitPct, 60);
  reg.cleanup();
  assert.equal(aborted, true);
});

// ── 5. Static Design-System, GPL-3.0, Show-Code vm.Script, Thumb & Wiring ──

test("showcases/upscale-lab static invariants: zero raw hex, zero innerHTML, GPL-3.0, vm.Script show-code, thumb & wiring", () => {
  const html = read("showcases/upscale-lab/index.html");
  const css = read("showcases/upscale-lab/styles.css");
  const appJs = read("showcases/upscale-lab/app.js");
  const coreJs = read("showcases/upscale-lab/upscale-core.mjs");
  const workerJs = read("showcases/upscale-lab/apisr-worker.js");
  const manifest = read("showcases/upscale-lab/manifest.webmanifest");
  const iconSvg = read("showcases/upscale-lab/icon.svg");

  // App-first ordering: workspace precedes tucked #engine-models and #about-code
  const wsPos = html.indexOf('id="workspaceFrame"');
  const engPos = html.indexOf('id="engine-models"');
  const aboutPos = html.indexOf('id="about-code"');
  assert.ok(wsPos > 0 && engPos > wsPos && aboutPos > engPos);

  // Canonical route, standalone subdomain, popover, export dialog, prominent GPL-3.0 notice
  assert.match(html, /rel="canonical" href="https:\/\/webai\.show\/showcases\/upscale-lab\/"/);
  assert.match(html, /id="studio-app-popover"/);
  assert.match(html, /href="https:\/\/upscale\.webai\.show"/);
  assert.match(html, /get\("standalone"\) === "1"/);
  assert.match(html, /createModelLoader/);
  assert.match(html, /createModelPack/);
  assert.match(html, /initStudioBar/);
  assert.match(html, /hydrateShowCode/);
  assert.match(html, /data-no-media-enhance/);
  assert.match(html, /id="exportDialog"[^>]*closedby="any"/);
  assert.match(html, /GPL-3\.0/);
  assert.match(html, /Kiteretsu77\/APISR/);

  // Zero camera/mic APIs
  for (const [name, src] of [
    ["index.html", html],
    ["app.js", appJs],
    ["upscale-core.mjs", coreJs],
    ["apisr-worker.js", workerJs],
  ]) {
    assert.doesNotMatch(src, /getUserMedia|MediaRecorder|AudioWorklet/i, `${name} must stay zero camera/mic`);
  }

  // Shared 3.7.5 Transformers.js via ../../lib/webai.js only (zero hardcoded CDN URLs!)
  assert.match(workerJs, /import\s*\{\s*TRANSFORMERS_URL\s*\}\s*from\s*"\.\.\/\.\.\/lib\/webai\.js";/);
  for (const [name, src] of [
    ["app.js", appJs],
    ["upscale-core.mjs", coreJs],
    ["apisr-worker.js", workerJs],
  ]) {
    assert.doesNotMatch(src, /cdn\.jsdelivr\.net|unpkg\.com|esm\.sh/, `${name} must not hardcode CDN URLs`);
    assert.doesNotMatch(src, /@\d+\.\d+\.\d+:/, `${name} must not contain prose @version: tokens`);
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
    ["upscale-core.mjs", coreJs],
    ["apisr-worker.js", workerJs],
  ]) {
    for (const re of NON_LITERAL_STAGE_PATTERNS) {
      re.lastIndex = 0;
      const m = re.exec(src);
      assert.equal(m, null, `non-literal stage load in ${name}: ${m?.[0] || ""}`);
    }
  }

  // Zero .innerHTML anywhere
  for (const [name, src] of [
    ["index.html", html],
    ["app.js", appJs],
    ["upscale-core.mjs", coreJs],
    ["apisr-worker.js", workerJs],
  ]) {
    assert.doesNotMatch(src, /\.innerHTML\b/, `${name} must not use .innerHTML`);
  }

  // Zero raw hex literals anywhere across CSS, HTML, manifest, icon.svg, and JS
  for (const [name, src] of [
    ["styles.css", css],
    ["index.html", html],
    ["manifest.webmanifest", manifest],
    ["icon.svg", iconSvg],
    ["app.js", appJs],
    ["upscale-core.mjs", coreJs],
    ["apisr-worker.js", workerJs],
  ]) {
    assert.doesNotMatch(src, /#[0-9a-fA-F]{3,8}\b/, `${name} must not contain raw hex literals`);
  }

  // Zero dashed borders, zero 999px pills, zero --ok/--err, mandatory [hidden] rule & 44px range rule
  assert.doesNotMatch(css, /\bdashed\b/i, "styles.css must not use dashed borders");
  assert.doesNotMatch(css, /\b999px\b/, "styles.css must not use 999px pill soup");
  assert.doesNotMatch(css, /var\(--(?:ok|err)\)/, "styles.css must use --good/--bad tokens");
  assert.match(css, /\[hidden\]\s*\{\s*display:\s*none\s*!important;/);
  assert.match(css, /input\[type="range"\][\s\S]*min-block-size:\s*44px/);

  // Valid PWA manifest with image/* file_handlers & SVG icon
  const parsedManifest = JSON.parse(manifest);
  assert.equal(parsedManifest.display, "standalone");
  assert.equal(parsedManifest.short_name, "4× Upscale Lab");
  assert.ok(Array.isArray(parsedManifest.file_handlers) && parsedManifest.file_handlers.length === 1);
  assert.ok(parsedManifest.file_handlers[0].accept["image/png"]);
  assert.match(iconSvg, /<svg\b/);

  // Every show-code panel points to a real file with valid data-lines bounds & vm.Script-balanced JS
  const panels = [
    ...html.matchAll(
      /<details\b[^>]*class="show-code"[^>]*data-src="([^"]+)"[^>]*data-lines="(\d+)-(\d+)"/g,
    ),
  ];
  assert.ok(panels.length >= 5, `expected >= 5 show-code panels, got ${panels.length}`);
  for (const [, src, startStr, endStr] of panels) {
    const abs = resolve(DIR, src);
    assert.ok(existsSync(abs), `show-code data-src missing: ${src}`);
    const lines = readFileSync(abs, "utf8").split("\n");
    const totalLines = lines.length;
    const start = Number(startStr);
    const end = Number(endStr);
    assert.ok(
      start >= 1 && end >= start && end <= totalLines,
      `invalid data-lines ${start}-${end} for ${src} (${totalLines} lines)`,
    );
    const snippet = lines.slice(start - 1, end).join("\n").replace(/^\s*export\s+/, "");
    assert.doesNotThrow(
      () => new vm.Script(snippet),
      `show-code snippet ${src}:${start}-${end} must be syntactically balanced`,
    );
  }

  // Live-captured 1080x720 WebP thumbnail exists & matches reports/w29-upscale-wiring.json sha256/bytes
  const thumbPath = join(ROOT, "showcases/thumbs/upscale-lab.webp");
  assert.ok(existsSync(thumbPath), "showcases/thumbs/upscale-lab.webp must exist");
  const thumbBytes = readFileSync(thumbPath);
  assert.ok(thumbBytes.byteLength > 5000, "upscale-lab.webp must be a real captured image");
  assert.equal(thumbBytes.subarray(0, 4).toString("ascii"), "RIFF");
  assert.equal(thumbBytes.subarray(8, 12).toString("ascii"), "WEBP");

  const wiringPath = join(ROOT, "reports/w29-upscale-wiring.json");
  assert.ok(existsSync(wiringPath), "reports/w29-upscale-wiring.json must exist");
  const wiring = JSON.parse(readFileSync(wiringPath, "utf8"));
  const expectedHash = createHash("sha256").update(thumbBytes).digest("hex");
  assert.equal(wiring.imageProvenanceLedgerEntry.hash, expectedHash);
  assert.equal(wiring.imageProvenanceLedgerEntry.bytes, thumbBytes.byteLength);
  assert.equal(wiring.imageProvenanceLedgerEntry.depictsPeople, false);
  assert.equal(wiring.imageProvenanceLedgerEntry.depictsIdentifiablePerson, false);
  assert.equal(wiring.imageProvenanceLedgerEntry.rightsCleared, true);
  assert.equal(wiring.imageProvenanceLedgerEntry.provenance.kind, "first-party");
  assert.match(wiring.imageProvenanceLedgerEntry.provenance.attribution, /Wikimedia Commons/);
  assert.equal(wiring.licenseNotice.primaryModelWeights.license, "GPL-3.0");
  assert.ok(Array.isArray(wiring.guidanceConsulted) && wiring.guidanceConsulted.length >= 6);
  assert.equal(
    wiring.workerSubdomainEntry.permissionsPolicy,
    "camera=(), microphone=(), geolocation=()",
  );
  assert.equal(wiring.workerSubdomainEntry.fileHandlersConst, "MAGIC_CANVAS_FILE_HANDLERS");
  assert.equal(wiring.wranglerRoute.pattern, "upscale.webai.show");
  assert.match(wiring.showcasesIndexCardHtml, /data-cat="vision"/);
  assert.match(wiring.showcasesIndexCardHtml, /loading="lazy"/);
  assert.match(wiring.showcasesIndexCardHtml, /thumbs\/upscale-lab\.webp/);
  assert.equal(wiring.commandPaletteEntry.id, "showcase:upscale-lab");

  // Critique artifact passes validateCritique with zero errors
  const critique = JSON.parse(read("showcases/upscale-lab/_questions.json"));
  assert.deepEqual(validateCritique(critique), [], "_questions.json must pass validateCritique");
});
