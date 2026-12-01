// Comprehensive browser-free unit & structural contract tests for
// /showcases/pano-stitch/ (Signature Showcase #41: Panorama & Stitch Studio).

import { test } from "node:test";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { existsSync, readFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import vm from "node:vm";

import {
  ALIKED_MODEL_ID,
  ALIKED_SIZE_MB,
  applyHomography,
  buildHomographyExportJson,
  buildWarpedMeshOverlayData,
  chainPanoramaHomographies,
  compositePanoramaBuffers,
  computeAdaptiveIatBlend,
  computeInnerCropRect,
  computeShotLuminance,
  CORE_PACK_SIZE_MB,
  decomposeHomography,
  estimateHomographyRansac,
  fitHomographyDLT,
  getPanoPreset,
  getSeamMode,
  IAT_MODEL_ID,
  IAT_SIZE_MB,
  invert3x3,
  mul3x3,
  PANO_PRESETS,
  sanitizeReportText,
  SEAM_MODES,
  selectShotsForIatLeveling,
} from "../showcases/pano-stitch/pano-core.mjs";
import {
  isDisposedError,
  registerPanoStitchWebMcpTools,
  StageWorkerClient,
  WORKER_URLS,
  yieldToMain,
} from "../showcases/pano-stitch/app.js";
import { validateCritique } from "../scripts/conformance-lib.mjs";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");
const DIR = join(ROOT, "showcases/pano-stitch");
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
    fail(message) {
      for (const fn of [...(listeners.get("error") || [])]) fn({ message });
    },
  };
}

// ── 1. Grounded Budgets, Presets & Seam Modes ────────────────────────────────

test("grounded Tier 1 CPU WASM budgets (51.42 MB pack), 4 curated presets, and 4 seam modes", () => {
  assert.equal(ALIKED_MODEL_ID, "bukuroo/ALIKED-LightGlue-ONNX");
  assert.equal(ALIKED_SIZE_MB, 51);
  assert.equal(IAT_MODEL_ID, "Pezhgorski/IAT-ONNX");
  assert.equal(IAT_SIZE_MB, 0.42);
  assert.equal(CORE_PACK_SIZE_MB, 51.42);

  assert.equal(PANO_PRESETS.length, 4);
  for (const preset of PANO_PRESETS) {
    assert.ok(preset.src.startsWith("../../media/assets/"), `must reuse media/assets: ${preset.src}`);
    assert.ok(existsSync(resolve(DIR, preset.src)), `missing preset webp: ${preset.src}`);
    assert.ok(existsSync(resolve(DIR, preset.fallbackSrc)), `missing preset jpg: ${preset.fallbackSrc}`);
    assert.ok(preset.shots.length >= 2 && preset.shots.length <= 4);
    assert.ok(preset.attribution.length > 10);
    assert.ok(preset.sourceUrl.startsWith("https://commons.wikimedia.org/"));
  }
  assert.equal(getPanoPreset("unknown").id, PANO_PRESETS[0].id);
  assert.equal(PANO_PRESETS[0].depictsPeople, false);

  assert.deepEqual(
    SEAM_MODES.map((m) => m.id),
    ["feather", "wipe", "diff", "mesh"],
  );
  assert.equal(getSeamMode("unknown").id, "feather");
});

// ── 2. Exact 8-DOF Projective DLT & Deterministic RANSAC Outlier Rejection ───

test("fitHomographyDLT recovers exact 8-DOF projective warp and RANSAC rejects 30% gross outliers", () => {
  const theta = (6.5 * Math.PI) / 180;
  const s = 0.96;
  const Htrue = new Float64Array([
    s * Math.cos(theta),
    -s * Math.sin(theta),
    185.0,
    s * Math.sin(theta),
    s * Math.cos(theta),
    -24.0,
    0.00014,
    -0.00009,
    1.0,
  ]);

  const inv = invert3x3(Htrue);
  assert.ok(inv, "Htrue must be invertible");
  const prod = mul3x3(Htrue, inv);
  const sProd = prod[8];
  assert.ok(
    Math.abs(prod[0] / sProd - 1) < 1e-6 &&
      Math.abs(prod[4] / sProd - 1) < 1e-6 &&
      Math.abs(prod[2] / sProd) < 1e-5,
  );

  const srcPts = [];
  const dstPts = [];
  for (let gy = 0; gy < 6; gy++) {
    for (let gx = 0; gx < 6; gx++) {
      const p = [60 + gx * 95, 50 + gy * 85];
      srcPts.push(p);
      dstPts.push(applyHomography(Htrue, p));
    }
  }
  const Hfit = fitHomographyDLT(srcPts, dstPts);
  assert.ok(Hfit, "DLT fit must succeed");
  for (let i = 0; i < srcPts.length; i++) {
    const q = applyHomography(Hfit, srcPts[i]);
    const err = Math.hypot(q[0] - dstPts[i][0], q[1] - dstPts[i][1]);
    assert.ok(err < 1e-4, `expected sub-1e-4 projective fit error, got ${err}`);
  }

  // Inject 30% gross outliers + low-confidence noise pairs
  const pairs = srcPts.map((a, i) => ({
    a,
    b: [dstPts[i][0] + ((i % 3) - 1) * 0.15, dstPts[i][1] + (((i + 1) % 3) - 1) * 0.15],
    score: 0.72 + (i % 5) * 0.05,
  }));
  for (let k = 0; k < 15; k++) {
    pairs.push({
      a: [100 + k * 25, 120 + (k % 4) * 70],
      b: [500 - k * 19, 30 + k * 28],
      score: 0.65,
    });
  }
  for (let k = 0; k < 8; k++) {
    pairs.push({ a: [20, 20], b: [400, 400], score: 0.12 });
  }

  const r1 = estimateHomographyRansac(pairs, { minConfidence: 0.35, ransacThreshPx: 2.5, seed: 42 });
  const r2 = estimateHomographyRansac(pairs, { minConfidence: 0.35, ransacThreshPx: 2.5, seed: 42 });
  assert.equal(r1.ok, true);
  assert.equal(r1.inlierCount, 36, "should recover all 36 true projective inliers");
  assert.equal(r1.outlierCount, 15, "should reject all 15 gross outliers");
  assert.ok(r1.rmsPx < 0.35, `expected tight RMS < 0.35px, got ${r1.rmsPx}`);
  assert.deepEqual([...r1.H], [...r2.H], "RANSAC must be deterministic for fixed seed");

  const dec = decomposeHomography(r1.H);
  assert.ok(Math.abs(dec.rotationDeg - 6.5) < 0.3);
  assert.ok(Math.abs(dec.scale - 0.96) < 0.03);

  // Graceful failure when fewer than 4 pairs survive confidence cut
  const tooFew = estimateHomographyRansac(pairs.slice(0, 3), { minConfidence: 0.35 });
  assert.equal(tooFew.ok, false);
});

// ── 3. Multi-Shot Chaining, 4-Mode Compositor, Yielding & IAT Luminance ──────

test("3-shot horizontal + 2-shot vertical chaining, 4 seam modes, gain match, inner crop, and IAT blend", async () => {
  const shotSizes = [
    { width: 120, height: 90 },
    { width: 120, height: 90 },
    { width: 120, height: 90 },
  ];
  // Pair 0->1: shift X by -60 (Shot 0 is 60px left of Shot 1)
  // Pair 1->2: shift X by -60 (Shot 1 is 60px left of Shot 2)
  const pairFits = [
    { ok: true, H: new Float64Array([1, 0, -60, 0, 1, 0, 0, 0, 1]) },
    { ok: true, H: new Float64Array([1, 0, -60, 0, 1, 0, 0, 0, 1]) },
  ];

  const layout = chainPanoramaHomographies(shotSizes, pairFits, { maxOutSide: 600 });
  assert.equal(layout.ok, true);
  assert.equal(layout.refIdx, 1, "center shot must anchor 3-shot panorama");
  assert.equal(layout.axis, "horizontal");
  assert.equal(layout.outWidth, 240);
  assert.equal(layout.outHeight, 90);

  // Build synthetic 3-shot RGBA buffers (middle shot dimmed by 0.65x to verify overlap gain compensation)
  function makePatternShot(xOffset, brightness) {
    const w = 120;
    const h = 90;
    const rgba = new Uint8ClampedArray(w * h * 4);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const gx = x + xOffset;
        const off = (y * w + x) * 4;
        rgba[off] = Math.round(((gx * 0.8 + 40) % 210) * brightness);
        rgba[off + 1] = Math.round(((y * 1.9 + 55) % 220) * brightness);
        rgba[off + 2] = Math.round(((gx * 0.4 + y * 0.9 + 50) % 200) * brightness);
        rgba[off + 3] = 255;
      }
    }
    return { width: w, height: h, rgba };
  }

  const shots = [makePatternShot(0, 1.0), makePatternShot(60, 0.65), makePatternShot(120, 1.0)];

  let yieldCount = 0;
  const noGain = await compositePanoramaBuffers(shots, layout, {
    seamMode: "feather",
    gainCompensation: false,
    yieldFn: async () => {
      yieldCount++;
    },
    yieldEveryRows: 30,
  });
  assert.ok(yieldCount >= 2, "chunked compositor must yield periodically");
  assert.ok(noGain.stats.overlapPixels > 4000);

  const withGain = await compositePanoramaBuffers(shots, layout, {
    seamMode: "feather",
    gainCompensation: true,
  });
  assert.ok(
    withGain.stats.meanOverlapDiffRgb < noGain.stats.meanOverlapDiffRgb,
    `gain compensation should reduce overlap RGB diff (${withGain.stats.meanOverlapDiffRgb} vs ${noGain.stats.meanOverlapDiffRgb})`,
  );

  for (const mode of ["wipe", "diff", "mesh"]) {
    const res = await compositePanoramaBuffers(shots, layout, { seamMode: mode, wipeRatio: 0.45 });
    assert.equal(res.width, 240);
    assert.equal(res.height, 90);
    assert.ok(res.stats.validPixels > 18000);
  }

  const crop = computeInnerCropRect(withGain.validMask, withGain.width, withGain.height);
  assert.ok(crop.width >= 230 && crop.height >= 85);

  const meshes = buildWarpedMeshOverlayData(shotSizes, layout, 4);
  assert.equal(meshes.length, 3);
  assert.equal(meshes[1].isRef, true);
  assert.equal(meshes[0].lines.length, 10);

  // 2-shot vertical tilt layout check
  const vertLayout = chainPanoramaHomographies(
    [
      { width: 100, height: 120 },
      { width: 100, height: 120 },
    ],
    [{ ok: true, H: new Float64Array([1, 0, 0, 0, 1, -60, 0, 0, 1]) }],
  );
  assert.equal(vertLayout.ok, true);
  assert.equal(vertLayout.axis, "vertical");

  // Horizon guard rejects degenerate projective blow-up (inv(H) crosses w <= 0.15 at x=400)
  const badLayout = chainPanoramaHomographies(
    [
      { width: 400, height: 300 },
      { width: 400, height: 300 },
    ],
    [{ ok: true, H: new Float64Array([1, 0, 0, 0, 1, 0, 0.004, 0, 1]) }],
  );
  assert.equal(badLayout.ok, false);

  // IAT luminance selection + adaptive blend
  const lumaDark = computeShotLuminance(shots[1].rgba, shots[1].width, shots[1].height);
  const lumaBright = computeShotLuminance(shots[0].rgba, shots[0].width, shots[0].height);
  assert.ok(lumaDark.meanLuma < lumaBright.meanLuma);

  const pick = selectShotsForIatLeveling([0.42, 0.14, 0.41]);
  assert.deepEqual(pick.indices, [1]);
  assert.equal(computeAdaptiveIatBlend(0.14, 0.30, 0.42), 1.0);
  const mildBlend = computeAdaptiveIatBlend(0.31, 0.56, 0.38);
  assert.ok(mildBlend >= 0.28 && mildBlend < 0.5);
});

// ── 4. OWASP Neutralization & Homography Export JSON ─────────────────────────

test("OWASP formula neutralization and Homography JSON export schema", () => {
  assert.equal(sanitizeReportText('=CMD("calc")'), '\'=CMD("calc")');
  assert.equal(sanitizeReportText("+SUM(A1:A2)"), "'+SUM(A1:A2)");
  assert.equal(sanitizeReportText("Alpine Valley"), "Alpine Valley");

  const layout = chainPanoramaHomographies(
    [
      { width: 640, height: 480 },
      { width: 640, height: 480 },
    ],
    [{ ok: true, H: new Float64Array([1, 0, -240, 0, 1, 4, 0, 0, 1]) }],
  );
  const json = JSON.parse(
    buildHomographyExportJson({
      presetId: "alpine-valley",
      presetLabel: "=FormulaShot",
      shotCount: 2,
      shotLabels: ["Shot 1", "+Shot 2"],
      shotSizes: [
        { width: 640, height: 480 },
        { width: 640, height: 480 },
      ],
      settings: { minConfidence: 0.35, ransacThreshPx: 3.0, seamMode: "feather", iatExposureMatch: true },
      pairResults: [
        {
          rawCount: 340,
          filteredCount: 340,
          inlierCount: 338,
          outlierCount: 2,
          inlierRatio: 338 / 340,
          rmsPx: 0.34,
          medianScore: 0.91,
          H: new Float64Array([1, 0, -240, 0, 1, 4, 0, 0, 1]),
        },
      ],
      layout,
      compositeStats: { overlapRatio: 0.35, meanOverlapDiffRgb: 4.2 },
      iatReport: { enabled: true, enhancedShots: [{ shotIndex: 1, inLuma: 0.14, outLuma: 0.28 }] },
      timingsMs: { alikedTotalMs: 2890, iatTotalMs: 610, compositeMs: 95 },
    }),
  );
  assert.equal(json.schema, "webai.pano-stitch-homography.v1");
  assert.equal(json.source.label, "'=FormulaShot");
  assert.equal(json.panorama.shotsToReference[1].label, "'+Shot 2");
  assert.equal(json.models.stage1Matcher.id, ALIKED_MODEL_ID);
  assert.equal(json.models.stage2Exposure.id, IAT_MODEL_ID);
  assert.equal(json.pairs[0].inliers, 338);
});

// ── 5. StageWorkerClient FIFO, Dispose & WebMCP 2-Arg Registration ───────────

test("StageWorkerClient FIFO coalescing/dispose and WebMCP 2-arg tool registration", async () => {
  for (const [key, url] of Object.entries(WORKER_URLS)) {
    assert.ok(existsSync(fileURLToPath(url)), `missing worker for ${key}: ${url.href}`);
  }

  const fakeWorker = createFakeWorker();
  const client = new StageWorkerClient({
    label: "ALIKED + LightGlue",
    workerUrl: WORKER_URLS.aliked,
    workerFactory: () => fakeWorker,
  });

  const l1 = client.load();
  const l2 = client.load();
  assert.equal(fakeWorker.posted.length, 1, "concurrent load calls must coalesce");
  fakeWorker.emit({ type: "ready", device: "wasm" });
  const [r1, r2] = await Promise.all([l1, l2]);
  assert.equal(r1.device, "wasm");
  assert.equal(r2.device, "wasm");

  const q1 = client.request({ type: "run" });
  const q2 = client.request({ type: "run" });
  assert.equal(fakeWorker.posted.length, 2, "second request must wait in FIFO queue");

  fakeWorker.emit({ type: "result", id: fakeWorker.posted[1].id, pairs: [] });
  await q1;
  assert.equal(fakeWorker.posted.length, 3, "queued request dispatches after first resolves");

  const disposeP = client.dispose("released");
  await assert.rejects(q2, (err) => isDisposedError(err));
  await disposeP;
  assert.equal(fakeWorker.terminated, true);
  await yieldToMain();

  // WebMCP 2-arg registerTool + AbortController cleanup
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
  const reg = registerPanoStitchWebMcpTools(
    {
      getSnapshot: () => ({ presetId: "alpine-valley", shotCount: 3 }),
      applySettings: (input) => ({ ok: true, settings: input }),
      exportHomographyJson: () => ({ json: "{}" }),
    },
    fakeContext,
  );
  assert.deepEqual(reg.registered, [
    "inspect_pano_stitch_state",
    "configure_pano_stitch_workbench",
    "export_pano_homography_json",
  ]);
  assert.equal((await tools.get("configure_pano_stitch_workbench").execute({ seamMode: "mesh" })).ok, true);
  reg.cleanup();
  assert.equal(aborted, true);
});

// ── 6. Static Guardrails, vm.Script-Balanced Show-Code, Thumb & Wiring Gates ─

test("showcases/pano-stitch static invariants: tokens, zero raw hex, zero innerHTML, vm.Script show-code, thumb, wiring, critique", () => {
  const html = read("showcases/pano-stitch/index.html");
  const css = read("showcases/pano-stitch/styles.css");
  const appJs = read("showcases/pano-stitch/app.js");
  const coreJs = read("showcases/pano-stitch/pano-core.mjs");
  const manifest = read("showcases/pano-stitch/manifest.webmanifest");
  const iconSvg = read("showcases/pano-stitch/icon.svg");

  // App-first ordering
  const wsPos = html.indexOf('id="workspaceFrame"');
  const engPos = html.indexOf('id="engine-models"');
  const aboutPos = html.indexOf('id="about-code"');
  assert.ok(wsPos > 0 && engPos > wsPos && aboutPos > engPos);

  // Canonical URL, standalone popover, ?standalone=1, declarative dialog, shared libs
  assert.match(html, /rel="canonical" href="https:\/\/webai\.show\/showcases\/pano-stitch\/"/);
  assert.match(html, /id="studio-app-popover"/);
  assert.match(html, /href="https:\/\/stitch\.webai\.show"/);
  assert.match(html, /get\("standalone"\) === "1"/);
  assert.match(html, /createModelLoader/);
  assert.match(html, /createModelPack/);
  assert.match(html, /initStudioBar/);
  assert.match(html, /hydrateShowCode/);
  assert.match(html, /data-no-media-enhance/);
  assert.match(html, /id="exportDialog"[^>]*closedby="any"/);

  // Zero camera/mic APIs
  for (const [name, src] of [
    ["index.html", html],
    ["app.js", appJs],
    ["pano-core.mjs", coreJs],
  ]) {
    assert.doesNotMatch(src, /getUserMedia|MediaRecorder|AudioWorklet/i, `${name} must stay zero camera/mic`);
    assert.doesNotMatch(src, /cdn\.jsdelivr\.net|unpkg\.com|esm\.sh/, `${name} must not duplicate CDN URLs`);
    assert.doesNotMatch(src, /@\d+\.\d+\.\d+:/, `${name} must not contain prose @version: tokens`);
    assert.doesNotMatch(src, /\.innerHTML\b/, `${name} must not use .innerHTML`);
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
    ["pano-core.mjs", coreJs],
  ]) {
    for (const re of NON_LITERAL_STAGE_PATTERNS) {
      re.lastIndex = 0;
      const m = re.exec(src);
      assert.equal(m, null, `non-literal stage load in ${name}: ${m?.[0] || ""}`);
    }
  }

  // Zero raw hex literals across CSS, HTML, manifest, SVG, JS
  for (const [name, src] of [
    ["styles.css", css],
    ["index.html", html],
    ["manifest.webmanifest", manifest],
    ["icon.svg", iconSvg],
    ["app.js", appJs],
    ["pano-core.mjs", coreJs],
  ]) {
    assert.doesNotMatch(src, /#[0-9a-fA-F]{3,8}\b/, `${name} must not contain raw hex literals`);
  }

  // Zero dashed borders, zero 999px pills, zero --ok/--err, mandatory [hidden] rule & 44px ranges
  assert.doesNotMatch(css, /\bdashed\b/i, "styles.css must not use dashed borders");
  assert.doesNotMatch(css, /\b999px\b/, "styles.css must not use 999px pill soup");
  assert.doesNotMatch(css, /var\(--(?:ok|err)\)/, "styles.css must use --good/--bad tokens");
  assert.match(css, /\[hidden\]\s*\{\s*display:\s*none\s*!important;/);
  assert.match(css, /input\[type="range"\][\s\S]*min-block-size:\s*44px/);

  // Valid PWA manifest with image/* file_handlers & SVG icon
  const parsedManifest = JSON.parse(manifest);
  assert.equal(parsedManifest.display, "standalone");
  assert.equal(parsedManifest.short_name, "Pano Stitch");
  assert.ok(Array.isArray(parsedManifest.file_handlers) && parsedManifest.file_handlers.length === 1);
  assert.ok(parsedManifest.file_handlers[0].accept["image/png"]);
  assert.match(iconSvg, /<svg\b/);

  // Every show-code panel points to a real file with exact vm.Script-balanced data-lines bounds
  const panels = [
    ...html.matchAll(
      /<details\b[^>]*class="show-code"[^>]*data-src="([^"]+)"[^>]*data-lines="(\d+)-(\d+)"/g,
    ),
  ];
  assert.ok(panels.length >= 6, `expected >= 6 show-code panels, got ${panels.length}`);
  for (const [, src, startStr, endStr] of panels) {
    const abs = resolve(DIR, src);
    assert.ok(existsSync(abs), `show-code data-src missing: ${src}`);
    const lines = readFileSync(abs, "utf8").split("\n");
    const start = Number(startStr);
    const end = Number(endStr);
    assert.ok(start >= 1 && end >= start && end <= lines.length, `invalid bounds ${start}-${end} for ${src}`);
    const slice = lines.slice(start - 1, end).join("\n");
    assert.doesNotThrow(
      () => new vm.Script(slice.replace(/^\s*export\s+(default\s+)?/gm, "")),
      `vm.Script failed to parse show-code slice ${src}:${start}-${end}`,
    );
  }

  // Live-captured 1080x720 WebP thumbnail & wiring JSON match
  const thumbPath = join(ROOT, "showcases/thumbs/pano-stitch.webp");
  assert.ok(existsSync(thumbPath), "showcases/thumbs/pano-stitch.webp must exist");
  const thumbBytes = readFileSync(thumbPath);
  assert.ok(thumbBytes.byteLength > 8000, "pano-stitch.webp must be a real live capture");
  assert.equal(thumbBytes.subarray(0, 4).toString("ascii"), "RIFF");
  assert.equal(thumbBytes.subarray(8, 12).toString("ascii"), "WEBP");

  const wiringPath = join(ROOT, "reports/w28-pano-stitch-wiring.json");
  assert.ok(existsSync(wiringPath), "reports/w28-pano-stitch-wiring.json must exist");
  const wiring = JSON.parse(readFileSync(wiringPath, "utf8"));
  const expectedHash = createHash("sha256").update(thumbBytes).digest("hex");
  assert.equal(wiring.imageProvenanceLedgerEntry.hash, expectedHash);
  assert.equal(wiring.imageProvenanceLedgerEntry.bytes, thumbBytes.byteLength);
  assert.equal(wiring.imageProvenanceLedgerEntry.depictsPeople, false);
  assert.equal(wiring.imageProvenanceLedgerEntry.depictsIdentifiablePerson, false);
  assert.equal(wiring.imageProvenanceLedgerEntry.rightsCleared, true);
  assert.equal(wiring.imageProvenanceLedgerEntry.provenance.kind, "first-party");
  assert.ok(Array.isArray(wiring.guidanceConsulted) && wiring.guidanceConsulted.length >= 7);
  assert.equal(
    wiring.workerSubdomainEntry.permissionsPolicy,
    "camera=(), microphone=(), geolocation=()",
  );
  assert.equal(wiring.workerSubdomainEntry.fileHandlersConst, "MAGIC_CANVAS_FILE_HANDLERS");
  assert.equal(wiring.wranglerRoute.pattern, "stitch.webai.show");
  assert.match(wiring.showcasesIndexCardHtml, /thumbs\/pano-stitch\.webp/);
  assert.match(wiring.showcasesIndexCardHtml, /data-cat="vision"/);
  assert.match(wiring.showcasesIndexCardHtml, /loading="lazy"/);
  assert.equal(wiring.commandPaletteEntry.id, "showcase:pano-stitch");

  // Critique artifact passes validateCritique with zero errors
  const critique = JSON.parse(read("showcases/pano-stitch/_questions.json"));
  assert.deepEqual(validateCritique(critique), [], "_questions.json must pass validateCritique");
});
