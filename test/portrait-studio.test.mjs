// Comprehensive browser-free unit & structural contract tests for
// /showcases/portrait-studio/ (Signature Showcase #30: Portrait Studio — Hair-Strand Matting & ICAO Lab).

import { test } from "node:test";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { existsSync, readFileSync, statSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import {
  BACKDROP_SWATCHES,
  BASE_PACK_SIZE_MB,
  bilinearUpsampleSaliency,
  buildAlphaVisualRgba,
  buildComplianceReportJson,
  buildTrimapFromSaliency,
  buildTrimapVisualRgba,
  classifyBiometricQuality,
  compositePortraitMatte,
  computeAlignedFaceCropTransform,
  computePortraitFraming,
  computePrintSheetLayout,
  computeU2NetLayout,
  computeYuNetInputLayout,
  DOCUMENT_PRESETS,
  EDIFFIQA_BINARY_SIZE_MB,
  EDIFFIQA_MODEL_ID,
  euclideanDistanceToSet,
  evaluateIcaoCompliance,
  featherAlphaMatte,
  FULL_AUDIT_PACK_SIZE_MB,
  getBackdropSwatch,
  getDocumentPreset,
  paintTrimapStroke,
  PORTRAIT_PRESETS,
  PRINT_SHEET_DPI,
  PRINT_SHEET_HEIGHT_PX,
  PRINT_SHEET_WIDTH_PX,
  renderPrintSheet,
  rgbaToRgbUint8,
  rgbCss,
  sanitizeReportText,
  selectPrimaryFace,
  summarizeTrimap,
  TRIMAP_BG,
  TRIMAP_FG,
  TRIMAP_UNKNOWN,
  U2NETP_MODEL_ID,
  U2NETP_SIZE_MB,
  VITMATTE_MODEL_ID,
  VITMATTE_SIZE_MB,
  YUNET_MODEL_ID,
  YUNET_SIZE_MB,
} from "../showcases/portrait-studio/portrait-core.mjs";
import {
  isDisposedError,
  registerPortraitWebMcpTools,
  StageWorkerClient,
  WORKER_URLS,
  yieldToMain,
} from "../showcases/portrait-studio/app.js";
import { validateCritique } from "../scripts/conformance-lib.mjs";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");
const DIR = join(ROOT, "showcases/portrait-studio");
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

// ── 1. Tier 1 Model Budgets, Rights-Cleared Presets & Studio Backdrops ──────

test("grounded Tier 1 CPU WASM budgets (32.30 MB base / 39.57 MB w/ Stage 1b) and verified media/assets presets", () => {
  assert.equal(YUNET_MODEL_ID, "opencv/face_detection_yunet");
  assert.equal(EDIFFIQA_MODEL_ID, "opencv/face_image_quality_assessment_ediffiqa");
  assert.equal(U2NETP_MODEL_ID, "BritishWerewolf/U-2-Netp");
  assert.equal(VITMATTE_MODEL_ID, "Xenova/vitmatte-small-distinctions-646");

  assert.equal(BASE_PACK_SIZE_MB, Number((YUNET_SIZE_MB + U2NETP_SIZE_MB + VITMATTE_SIZE_MB).toFixed(2)));
  assert.equal(BASE_PACK_SIZE_MB, 32.3);
  assert.equal(
    FULL_AUDIT_PACK_SIZE_MB,
    Number((BASE_PACK_SIZE_MB + EDIFFIQA_BINARY_SIZE_MB).toFixed(2)),
  );
  assert.equal(FULL_AUDIT_PACK_SIZE_MB, 39.57);

  // All 5 presets reference existing ledgered assets under media/assets/ (zero new raster photos)
  assert.equal(PORTRAIT_PRESETS.length, 5);
  for (const p of PORTRAIT_PRESETS) {
    assert.ok(p.src.startsWith("../../media/assets/"), `preset must reuse media/assets: ${p.src}`);
    assert.ok(existsSync(resolve(DIR, p.src)), `missing preset webp: ${p.src}`);
    assert.ok(existsSync(resolve(DIR, p.fallbackSrc)), `missing preset jpg: ${p.fallbackSrc}`);
    assert.ok(p.attribution.length > 10, `missing attribution for ${p.id}`);
    assert.ok(p.sourceUrl.startsWith("https://commons.wikimedia.org/"), `missing Commons URL for ${p.id}`);
  }

  // Exact 5 studio backdrop swatches
  assert.deepEqual(
    BACKDROP_SWATCHES.map((s) => s.label),
    ["Pure White", "Studio Neutral", "Passport Cream", "Editorial Slate", "Alpha"],
  );
  for (const sw of BACKDROP_SWATCHES) {
    assert.match(rgbCss(sw.rgb), /^rgb\(\d+ \d+ \d+\)$/);
  }
  assert.equal(getBackdropSwatch("unknown").id, "pure-white");
  assert.equal(getDocumentPreset("unknown").id, "us-passport");
});

// ── 2. YuNet Eye-Leveling, ICAO Compliance & eDifFIQA Grading ────────────────

test("YuNet primary face selection, eye-line roll auto-leveling, ICAO compliance, and eDifFIQA grading", () => {
  const yunetLayout = computeYuNetInputLayout(1280, 850, 640);
  assert.equal(yunetLayout.padW, 640);
  assert.equal(yunetLayout.padH, 640);
  assert.equal(yunetLayout.scaledW, 640);
  assert.equal(yunetLayout.scaledH, 425);

  const u2Layout = computeU2NetLayout(398, 512, 320);
  assert.equal(u2Layout.targetSize, 320);
  assert.equal(u2Layout.drawH, 320);
  assert.ok(u2Layout.drawW < 320 && u2Layout.padRight > 0);

  // Tilted face (~5.71 deg roll) in 1000x1000 portrait
  const tiltedFace = {
    score: 0.96,
    box: { x: 350, y: 200, w: 300, h: 360 },
    landmarks: [
      { key: "rightEye", x: 430, y: 330 },
      { key: "leftEye", x: 570, y: 344 }, // dy = +14, dx = 140 -> atan2(14,140) = +5.71 deg
      { key: "nose", x: 500, y: 405 },
      { key: "rightMouth", x: 450, y: 465 },
      { key: "leftMouth", x: 550, y: 475 },
    ],
  };
  const smallBgFace = {
    score: 0.72,
    box: { x: 40, y: 40, w: 60, h: 70 },
    landmarks: tiltedFace.landmarks,
  };
  assert.equal(selectPrimaryFace([smallBgFace, tiltedFace], 1000, 1000), tiltedFace);

  // Auto-level enabled removes detected +5.71 deg roll to 0.0 deg residual
  const leveled = computePortraitFraming(tiltedFace, 1000, 1000, "us-passport", {
    autoLevel: true,
    manualRollDeg: 0,
    zoom: 1.0,
  });
  assert.equal(leveled.hasFace, true);
  assert.ok(leveled.detectedRollDeg > 5.5 && leveled.detectedRollDeg < 6.0);
  assert.ok(Math.abs(leveled.residualRollDeg) < 0.05, "autoLevel must zero residual roll");
  assert.ok(Math.abs(leveled.projected.eyeLineRatio - 0.39) < 0.01);

  const compPass = evaluateIcaoCompliance(leveled, "us-passport", "pure-white", 0.51);
  assert.equal(compPass.overall, "pass");
  assert.equal(compPass.totalChecks, 7);
  assert.equal(compPass.passCount, 7);

  // Auto-level disabled keeps 5.71 deg roll -> roll check fails + dark slate backdrop warns
  const unleveled = computePortraitFraming(tiltedFace, 1000, 1000, "us-passport", {
    autoLevel: false,
    manualRollDeg: 0,
  });
  const compFail = evaluateIcaoCompliance(unleveled, "us-passport", "editorial-slate", null);
  assert.equal(compFail.overall, "fail");
  assert.equal(compFail.checks.find((c) => c.id === "roll").status, "fail");
  assert.equal(compFail.checks.find((c) => c.id === "backdrop").status, "warn");

  // Aligned 112x112 face crop transform & biometric quality tiers
  const cropXf = computeAlignedFaceCropTransform(tiltedFace, 112);
  assert.equal(cropXf.outputSize, 112);
  assert.ok(cropXf.scale > 0);
  assert.equal(classifyBiometricQuality(0.55).tone, "good");
  assert.equal(classifyBiometricQuality(0.32).tone, "accent");
  assert.equal(classifyBiometricQuality(0.18).tone, "warn");
  assert.equal(classifyBiometricQuality(0.08).tone, "bad");
  assert.equal(classifyBiometricQuality(null).tier, "Not Run");
});

// ── 3. Euclidean Distance Transform Trimap, Brush Painting & Matte Compositing ──

test("bilinear saliency upsampling, exact O(W*H) EDT trimap, capsule brush, feather, and backdrop composite", () => {
  // Synthetic 16x16 saliency map with a centered 8x8 foreground square inside 12x12 active region
  const maskSide = 16;
  const mask = new Float32Array(maskSide * maskSide);
  for (let y = 3; y <= 9; y++) {
    for (let x = 3; x <= 9; x++) mask[y * maskSide + x] = 1.0;
  }
  const upsampled = bilinearUpsampleSaliency(mask, maskSide, 12, 12, 32, 32);
  assert.equal(upsampled.length, 32 * 32);
  assert.equal(upsampled[16 * 32 + 16], 255, "center pixel should be definite foreground");
  assert.equal(upsampled[0], 0, "corner pixel should be background");

  // Exact Euclidean distance transform sanity on 9x9 grid with single center pixel
  const bin = new Uint8Array(81);
  bin[4 * 9 + 4] = 1;
  const dist = euclideanDistanceToSet(bin, 9, 9, true);
  assert.equal(dist[4 * 9 + 4], 0);
  assert.ok(Math.abs(dist[4 * 9 + 7] - 3) < 1e-5);
  assert.ok(Math.abs(dist[0] - Math.hypot(4, 4)) < 1e-4);

  // Trimap synthesis yields strictly {0, 128, 255} with all 3 zones present
  const trimap = buildTrimapFromSaliency(upsampled, 32, 32, {
    threshold: 128,
    unknownBandPx: 6,
  });
  for (let i = 0; i < trimap.length; i++) {
    assert.ok(
      trimap[i] === TRIMAP_BG || trimap[i] === TRIMAP_UNKNOWN || trimap[i] === TRIMAP_FG,
      `unexpected trimap value ${trimap[i]}`,
    );
  }
  const stats = summarizeTrimap(trimap);
  assert.ok(stats.fgPct > 0 && stats.unknownPct > 0 && stats.bgPct > 0);

  // Capsule brush paints FG (255) onto top-left corner
  const changed = paintTrimapStroke(trimap, 32, 32, 2, 2, 6, 2, 2, TRIMAP_FG);
  assert.ok(changed > 0);
  assert.equal(trimap[2 * 32 + 2], TRIMAP_FG);

  // White-flatten RGBA -> RGB + feather + backdrop compositing + visualizers
  const srcRgba = new Uint8ClampedArray(32 * 32 * 4);
  const alpha = new Uint8Array(32 * 32);
  for (let i = 0; i < 32 * 32; i++) {
    srcRgba[i * 4] = 200;
    srcRgba[i * 4 + 1] = 80;
    srcRgba[i * 4 + 2] = 60;
    srcRgba[i * 4 + 3] = 255;
    alpha[i] = i < 32 * 16 ? 255 : 0;
  }
  const rgb = rgbaToRgbUint8(srcRgba, 32, 32);
  assert.equal(rgb.length, 32 * 32 * 3);
  assert.deepEqual([...rgb.slice(0, 3)], [200, 80, 60]);

  const feathered = featherAlphaMatte(alpha, 32, 32, 1);
  assert.equal(feathered[0], 255, "core FG stays opaque");
  assert.equal(feathered[32 * 31], 0, "far BG stays transparent");

  const compWhite = compositePortraitMatte(srcRgba, alpha, 32, 32, {
    backdropId: "pure-white",
    featherPx: 0,
  });
  assert.deepEqual([...compWhite.displayRgba.slice(0, 4)], [200, 80, 60, 255]);
  assert.deepEqual([...compWhite.displayRgba.slice(32 * 31 * 4, 32 * 31 * 4 + 4)], [255, 255, 255, 255]);
  assert.equal(compWhite.transparentRgba[32 * 31 * 4 + 3], 0);

  const compAlpha = compositePortraitMatte(srcRgba, alpha, 32, 32, { backdropId: "alpha" });
  assert.equal(compAlpha.displayRgba[32 * 31 * 4 + 3], 255, "checkerboard preview is opaque");

  assert.equal(buildTrimapVisualRgba(srcRgba, trimap, 32, 32).length, srcRgba.length);
  assert.equal(buildAlphaVisualRgba(alpha, 32, 32).length, srcRgba.length);
});

// ── 4. 4x6" (1200x1800 px @ 300 DPI) Print Sheet Math & OWASP-Safe JSON ─────

test("4x6 inch 300 DPI multi-tile print sheet layout, canvas draw ops, and OWASP-safe report JSON", () => {
  for (const preset of DOCUMENT_PRESETS) {
    const layout = computePrintSheetLayout(preset.id);
    assert.equal(layout.sheetW, PRINT_SHEET_WIDTH_PX);
    assert.equal(layout.sheetH, PRINT_SHEET_HEIGHT_PX);
    assert.equal(layout.dpi, PRINT_SHEET_DPI);
    assert.ok(layout.tileCount >= 4 && layout.tileCount <= 6);
    for (const tile of layout.tiles) {
      assert.ok(tile.x >= 16 && tile.x + tile.w <= layout.sheetW - 16);
      assert.ok(tile.y >= 20 && tile.y + tile.h <= layout.footerY);
    }
  }

  // Verify renderPrintSheet emits crisp paper fill, tiles, corner cut guides, and footer
  const ops = [];
  const fakeCtx = {
    save: () => ops.push("save"),
    restore: () => ops.push("restore"),
    fillRect: (...a) => ops.push(["fillRect", ...a]),
    strokeRect: (...a) => ops.push(["strokeRect", ...a]),
    drawImage: (...a) => ops.push(["drawImage", ...a]),
    beginPath: () => ops.push("beginPath"),
    moveTo: () => {},
    lineTo: () => {},
    stroke: () => ops.push("stroke"),
    fillText: (...a) => ops.push(["fillText", ...a]),
  };
  const rendered = renderPrintSheet(fakeCtx, { fake: true }, "eu-icao", {
    backdropLabel: "Pure White",
  });
  assert.equal(rendered.tileCount, 6);
  assert.equal(ops.filter((o) => Array.isArray(o) && o[0] === "drawImage").length, 6);
  assert.ok(ops.some((o) => Array.isArray(o) && o[0] === "fillText" && o[1].includes("1200×1800 PX @ 300 DPI")));

  // OWASP formula neutralization & control-char stripping
  assert.equal(sanitizeReportText('=CMD("calc")'), '\'=CMD("calc")');
  assert.equal(sanitizeReportText("+SUM(A1:A2)"), "'+SUM(A1:A2)");
  assert.equal(sanitizeReportText("Alice\u0000\nSmith"), "Alice Smith");

  const json = JSON.parse(
    buildComplianceReportJson({
      portraitName: "=InjectedName",
      docPresetId: "eu-icao",
      backdropId: "passport-cream",
      ediffiqaScore: 0.482,
      diagnostics: { yunetMs: 42, u2netMs: 880, trimapMs: 18, vitmatteMs: 2100, nanCount: 0 },
    }),
  );
  assert.equal(json.schema, "webai.portrait-studio-report.v1");
  assert.equal(json.portrait.name, "'=InjectedName");
  assert.equal(json.portrait.printSheetDimensions, "1200x1800@300dpi");
  assert.equal(json.models.stage1FaceLandmarks.id, YUNET_MODEL_ID);
  assert.equal(json.models.stage3HairStrandMatting.id, VITMATTE_MODEL_ID);
  assert.equal(json.models.stage1bOptionalBiometricAudit.score, 0.482);
});

// ── 5. StageWorkerClient FIFO Lifecycle & WebMCP Tool Registration ──────────

test("StageWorkerClient coalesces load, serializes FIFO requests, handles dispose, and WebMCP registers cleanly", async () => {
  // Verify WORKER_URLS point to real sibling model workers + local trimap-worker.js
  for (const [key, url] of Object.entries(WORKER_URLS)) {
    assert.ok(existsSync(fileURLToPath(url)), `missing worker for ${key}: ${url.href}`);
  }

  const fakeWorker = createFakeWorker();
  const client = new StageWorkerClient({
    label: "TestStage",
    workerUrl: WORKER_URLS.yunet,
    workerFactory: () => fakeWorker,
    resultTypes: ["result", "quality"],
    supportsDispose: true,
  });

  const progress = [];
  const p1 = client.load((ev) => progress.push(ev));
  const p2 = client.load();
  assert.equal(fakeWorker.posted.length, 1, "concurrent load calls must coalesce");

  fakeWorker.emit({ type: "progress", p: { progress: 50 } });
  assert.equal(progress.length, 1);

  fakeWorker.emit({ type: "ready", device: "wasm" });
  const [r1, r2] = await Promise.all([p1, p2]);
  assert.equal(r1.device, "wasm");
  assert.equal(r2.device, "wasm");

  // FIFO queuing: second request waits until first resolves
  const req1 = client.request({ type: "detect" });
  const req2 = client.request({ type: "detect" });
  assert.equal(fakeWorker.posted.length, 2, "second request must stay queued while first is in-flight");
  fakeWorker.emit({ type: "result", id: fakeWorker.posted[1].id, faces: [1] });
  assert.deepEqual((await req1).faces, [1]);
  assert.equal(fakeWorker.posted.length, 3, "second request dispatches once first finishes");

  // Dispose rejects pending request with disposed error and terminates worker
  const disposeP = client.dispose("released");
  await assert.rejects(req2, (err) => isDisposedError(err));
  await disposeP;
  assert.equal(fakeWorker.terminated, true);

  await yieldToMain();

  // WebMCP tool registration + AbortController teardown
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
  const reg = registerPortraitWebMcpTools(
    {
      getState: () => ({
        portraitName: "Daylight Headshot",
        docPresetId: "us-passport",
        backdropId: "pure-white",
        framing: { hasFace: true, detectedRollDeg: 2.4, residualRollDeg: 0 },
        alphaU8: new Uint8Array(4),
        ediffiqaScore: 0.55,
        compliance: { overall: "pass", passCount: 7, totalChecks: 7 },
      }),
      applyPresetAndBackdrop: ({ docPresetId, backdropId }) => ({ ok: true, docPresetId, backdropId }),
      exportReport: () => '{"schema":"webai.portrait-studio-report.v1"}',
    },
    fakeContext,
  );
  assert.deepEqual(reg.registered, [
    "inspect_portrait_compliance",
    "set_portrait_preset_and_backdrop",
    "export_compliance_report",
  ]);
  const info = await tools.get("inspect_portrait_compliance").execute();
  assert.equal(info.hasFace, true);
  assert.equal(info.ediffiqaScore, 0.55);
  const changed = await tools.get("set_portrait_preset_and_backdrop").execute({
    docPresetId: "eu-icao",
    backdropId: "passport-cream",
  });
  assert.equal(changed.ok, true);
  reg.cleanup();
  assert.equal(aborted, true);
});

// ── 6. Static Design-System, Provenance, Show-Code, Thumbnail & Wiring Gates ─

test("showcases/portrait-studio static invariants: app-first layout, zero .innerHTML, zero hex, zero 999px, zero dashed, exact show-code, thumb & wiring", () => {
  const html = read("showcases/portrait-studio/index.html");
  const css = read("showcases/portrait-studio/styles.css");
  const appJs = read("showcases/portrait-studio/app.js");
  const coreJs = read("showcases/portrait-studio/portrait-core.mjs");
  const trimapJs = read("showcases/portrait-studio/trimap-worker.js");
  const manifest = read("showcases/portrait-studio/manifest.webmanifest");
  const iconSvg = read("showcases/portrait-studio/icon.svg");

  // App-first ordering: workspace precedes tucked #engine-models and #about-code
  const wsPos = html.indexOf('id="workspaceFrame"');
  const engPos = html.indexOf('id="engine-models"');
  const aboutPos = html.indexOf('id="about-code"');
  assert.ok(wsPos > 0 && engPos > wsPos && aboutPos > engPos);

  // Canonical URL, standalone popover & ?standalone=1 host-mode adaptation
  assert.match(html, /rel="canonical" href="https:\/\/webai\.show\/showcases\/portrait-studio\/"/);
  assert.match(html, /id="studio-app-popover"/);
  assert.match(html, /href="https:\/\/portrait\.webai\.show"/);
  assert.match(html, /get\("standalone"\) === "1"/);
  assert.match(html, /createModelLoader/);
  assert.match(html, /createModelPack/);
  assert.match(html, /initStudioBar/);
  assert.match(html, /hydrateShowCode/);
  assert.match(html, /data-no-media-enhance/);
  assert.match(html, /id="printSheetDialog"[^>]*closedby="any"/);

  // Zero camera/mic APIs in showcase code
  for (const [name, src] of [["index.html", html], ["app.js", appJs], ["portrait-core.mjs", coreJs]]) {
    assert.doesNotMatch(src, /getUserMedia|MediaRecorder|AudioWorklet/i, `${name} must stay zero camera/mic`);
  }

  // Zero CDN URLs inside showcase files (reuses audited sibling model workers directly)
  for (const [name, src] of [["app.js", appJs], ["portrait-core.mjs", coreJs], ["trimap-worker.js", trimapJs]]) {
    assert.doesNotMatch(src, /cdn\.jsdelivr\.net|unpkg\.com|esm\.sh/, `${name} must not template/duplicate CDN URLs`);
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
  for (const [name, src] of [["app.js", appJs], ["portrait-core.mjs", coreJs], ["trimap-worker.js", trimapJs]]) {
    for (const re of NON_LITERAL_STAGE_PATTERNS) {
      re.lastIndex = 0;
      const m = re.exec(src);
      assert.equal(m, null, `non-literal stage load in ${name}: ${m?.[0] || ""}`);
    }
  }

  // Zero .innerHTML anywhere
  for (const [name, src] of [["index.html", html], ["app.js", appJs], ["portrait-core.mjs", coreJs], ["trimap-worker.js", trimapJs]]) {
    assert.doesNotMatch(src, /\.innerHTML\b/, `${name} must not use .innerHTML`);
  }

  // Zero raw hex literals anywhere in CSS, HTML, manifest, SVG, or JS
  for (
    const [name, src] of [
      ["styles.css", css],
      ["index.html", html],
      ["manifest.webmanifest", manifest],
      ["icon.svg", iconSvg],
      ["app.js", appJs],
      ["portrait-core.mjs", coreJs],
      ["trimap-worker.js", trimapJs],
    ]
  ) {
    assert.doesNotMatch(src, /#[0-9a-fA-F]{3,8}\b/, `${name} must not contain raw hex literals`);
  }

  // Zero dashed borders, zero 999px pill soup, zero --ok/--err, mandatory [hidden] rule
  assert.doesNotMatch(css, /\bdashed\b/i, "styles.css must not use dashed borders");
  assert.doesNotMatch(css, /\b999px\b/, "styles.css must not use 999px pill soup");
  assert.doesNotMatch(css, /var\(--(?:ok|err)\)/, "styles.css must use --good/--bad tokens");
  assert.match(css, /\[hidden\]\s*\{\s*display:\s*none\s*!important;/);

  // Valid PWA manifest with image/* file_handlers & SVG icon
  const parsedManifest = JSON.parse(manifest);
  assert.equal(parsedManifest.display, "standalone");
  assert.equal(parsedManifest.short_name, "Portrait Studio");
  assert.ok(Array.isArray(parsedManifest.file_handlers) && parsedManifest.file_handlers.length === 1);
  assert.ok(parsedManifest.file_handlers[0].accept["image/png"]);
  assert.match(iconSvg, /<svg\b/);

  // Every show-code panel points to a real file with valid data-lines bounds
  const panels = [
    ...html.matchAll(
      /<details\b[^>]*class="show-code"[^>]*data-src="([^"]+)"[^>]*data-lines="(\d+)-(\d+)"/g,
    ),
  ];
  assert.ok(panels.length >= 4, `expected >= 4 show-code panels, got ${panels.length}`);
  for (const [, src, startStr, endStr] of panels) {
    const abs = resolve(DIR, src);
    assert.ok(existsSync(abs), `show-code data-src missing: ${src}`);
    const totalLines = readFileSync(abs, "utf8").split("\n").length;
    const start = Number(startStr);
    const end = Number(endStr);
    assert.ok(
      start >= 1 && end >= start && end <= totalLines,
      `invalid data-lines ${start}-${end} for ${src} (${totalLines} lines)`,
    );
  }

  // Live-captured 1080x720 WebP thumbnail exists & matches reports/w26-portrait-wiring.json sha256/bytes
  const thumbPath = join(ROOT, "showcases/thumbs/portrait-studio.webp");
  assert.ok(existsSync(thumbPath), "showcases/thumbs/portrait-studio.webp must exist");
  const thumbBytes = readFileSync(thumbPath);
  assert.ok(thumbBytes.byteLength > 5000, "portrait-studio.webp must be a real captured image");
  assert.equal(thumbBytes.subarray(0, 4).toString("ascii"), "RIFF");
  assert.equal(thumbBytes.subarray(8, 12).toString("ascii"), "WEBP");

  const wiringPath = join(ROOT, "reports/w26-portrait-wiring.json");
  assert.ok(existsSync(wiringPath), "reports/w26-portrait-wiring.json must exist");
  const wiring = JSON.parse(readFileSync(wiringPath, "utf8"));
  const expectedHash = createHash("sha256").update(thumbBytes).digest("hex");
  assert.equal(wiring.imageProvenanceLedgerEntry.hash, expectedHash);
  assert.equal(wiring.imageProvenanceLedgerEntry.bytes, thumbBytes.byteLength);
  assert.equal(wiring.imageProvenanceLedgerEntry.depictsPeople, true);
  assert.equal(wiring.imageProvenanceLedgerEntry.depictsIdentifiablePerson, true);
  assert.equal(wiring.imageProvenanceLedgerEntry.rightsCleared, true);
  assert.equal(wiring.imageProvenanceLedgerEntry.provenance.kind, "licensed");
  assert.equal(
    wiring.workerSubdomainEntry.permissionsPolicy,
    "camera=(), microphone=(), geolocation=()",
  );
  assert.equal(wiring.wranglerRoute.pattern, "portrait.webai.show");
  assert.match(wiring.showcasesIndexCardHtml, /thumbs\/portrait-studio\.webp/);
  assert.equal(wiring.commandPaletteEntry.id, "showcase:portrait-studio");

  // Critique artifact passes validateCritique with zero errors
  const critique = JSON.parse(read("showcases/portrait-studio/_questions.json"));
  assert.deepEqual(validateCritique(critique), [], "_questions.json must pass validateCritique");
});
