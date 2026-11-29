// Unit and static-contract tests for models/vitmatte-small-distinctions-646/ (ViTMatte-Small).
// Browser-free, network-free.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  analyzeAlphaMatte,
  analyzeTrimap,
  ARCHITECTURE_SPEC,
  BACKDROP_PRESETS,
  calibrateAlphaMatte,
  compareAlphaMattes,
  compositeAlphaRgba,
  computeAlphaBoundingBox,
  computeBoundedDims,
  computePaddedDims,
  DEVICE,
  DTYPE,
  escapeCsvCell,
  euclideanDistanceToSet,
  EXACT_Q8_BYTES,
  formatBatchCsv,
  formatBatchJson,
  formatComparisonJson,
  generateAutoTrimap,
  generateTrimapFromMask,
  LICENSE,
  MODEL_CLASS,
  ONNX_ARTIFACTS,
  ONNX_REPO,
  paintTrimapStroke,
  perturbTrimap,
  PROCESSOR_CLASS,
  SAMPLE_PHOTOS,
  SIZE_DIVISIBILITY,
  SIZE_MB,
  SLUG,
  STAGE1_ORMBG_REPO,
  STAGE1_ORMBG_SIZE_MB,
  TASK,
  TRIMAP_BG,
  TRIMAP_FG,
  TRIMAP_UNKNOWN,
  UPSTREAM_MODEL,
  validateImageDimensions,
} from "../models/vitmatte-small-distinctions-646/vitmatte-core.mjs";

import { validateCritique } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");
const MODEL_DIR = path.join(ROOT, "models", SLUG);
const ROUTES = [
  "index.html",
  "basics/index.html",
  "practical/index.html",
  "wild/index.html",
  "multi-model/index.html",
];

test("verified model metadata matches hustvl/vitmatte-small-distinctions-646 and Xenova ONNX export", () => {
  assert.equal(SLUG, "vitmatte-small-distinctions-646");
  assert.equal(UPSTREAM_MODEL, "hustvl/vitmatte-small-distinctions-646");
  assert.equal(ONNX_REPO, "Xenova/vitmatte-small-distinctions-646");
  assert.equal(STAGE1_ORMBG_REPO, "onnx-community/ormbg-ONNX");
  assert.equal(TASK, "image-segmentation");
  assert.equal(MODEL_CLASS, "VitMatteForImageMatting");
  assert.equal(PROCESSOR_CLASS, "VitMatteImageProcessor");
  assert.equal(LICENSE, "apache-2.0");
  assert.equal(DEVICE, "wasm");
  assert.equal(DTYPE, "q8");
  assert.equal(SIZE_MB, 27.5);
  assert.equal(EXACT_Q8_BYTES, 27501604);
  assert.equal(ONNX_ARTIFACTS.q8.bytes, 27499369);
  assert.equal(STAGE1_ORMBG_SIZE_MB, 44.3);
  assert.equal(SIZE_DIVISIBILITY, 32);
  assert.equal(ARCHITECTURE_SPEC.backbone.numChannels, 4);
  assert.equal(ARCHITECTURE_SPEC.backbone.hiddenSize, 384);
  assert.deepEqual(ARCHITECTURE_SPEC.convstreamHiddenSizes, [48, 96, 192]);
  assert.deepEqual(ARCHITECTURE_SPEC.fusionHiddenSizes, [256, 128, 64, 32]);
});

test("computeBoundedDims and computePaddedDims preserve aspect ratio and pad to multiples of 32", () => {
  assert.throws(() => validateImageDimensions(4, 4), RangeError);
  assert.throws(() => validateImageDimensions(9000, 100), RangeError);

  const bounded = computeBoundedDims(1200, 1600, 512);
  assert.equal(bounded.width, 384);
  assert.equal(bounded.height, 512);

  const pad1 = computePaddedDims(384, 512, 32);
  assert.equal(pad1.padWidth, 384);
  assert.equal(pad1.padHeight, 512);
  assert.equal(pad1.padRight, 0);
  assert.equal(pad1.padBottom, 0);

  const pad2 = computePaddedDims(512, 341, 32);
  assert.equal(pad2.padWidth, 512);
  assert.equal(pad2.padHeight, 352);
  assert.equal(pad2.padBottom, 11);
});

test("euclideanDistanceToSet and generateTrimapFromMask produce exact isotropic erode/dilate bands", () => {
  const W = 41;
  const H = 41;
  const mask = new Uint8Array(W * H);
  // 21x21 solid square centered at (20, 20): x in [10..30], y in [10..30]
  for (let y = 10; y <= 30; y++) {
    for (let x = 10; x <= 30; x++) {
      mask[y * W + x] = 255;
    }
  }

  const dist = euclideanDistanceToSet(mask, W, H, true);
  assert.equal(dist[20 * W + 20], 0);
  assert.ok(Math.abs(dist[20 * W + 35] - 5) < 1e-5);
  assert.ok(Math.abs(dist[5 * W + 5] - Math.hypot(5, 5)) < 1e-4);

  const trimap = generateTrimapFromMask(mask, W, H, {
    threshold: 128,
    erodeRadius: 3,
    dilateRadius: 4,
  });
  // Deep interior stays Definite FG (255)
  assert.equal(trimap[20 * W + 20], TRIMAP_FG);
  // Boundary pixel becomes Unknown (128)
  assert.equal(trimap[20 * W + 30], TRIMAP_UNKNOWN);
  // 2px outside boundary becomes Unknown (128)
  assert.equal(trimap[20 * W + 32], TRIMAP_UNKNOWN);
  // Far corner stays Definite BG (0)
  assert.equal(trimap[0], TRIMAP_BG);

  const stats = analyzeTrimap(trimap);
  assert.equal(stats.fgPixels + stats.unknownPixels + stats.bgPixels, W * H);
  assert.ok(stats.fgPixels > 0 && stats.unknownPixels > 0 && stats.bgPixels > 0);
});

test("generateAutoTrimap produces balanced 3-class trimap on synthetic subject over uniform background", () => {
  const W = 64;
  const H = 64;
  const rgba = new Uint8ClampedArray(W * H * 4);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const o = (y * W + x) * 4;
      const inSubject = Math.hypot(x - 32, y - 32) <= 16;
      rgba[o] = inSubject ? 30 : 240;
      rgba[o + 1] = inSubject ? 40 : 240;
      rgba[o + 2] = inSubject ? 55 : 235;
      rgba[o + 3] = 255;
    }
  }
  const trimap = generateAutoTrimap(rgba, W, H, { bandWidth: 10 });
  const stats = analyzeTrimap(trimap);
  assert.equal(trimap[32 * W + 32], TRIMAP_FG);
  assert.equal(trimap[0], TRIMAP_BG);
  assert.ok(stats.fgPct > 5, `expected FG > 5%, got ${stats.fgPct}`);
  assert.ok(stats.unknownPct > 5, `expected Unknown > 5%, got ${stats.unknownPct}`);
  assert.ok(stats.bgPct > 20, `expected BG > 20%, got ${stats.bgPct}`);
});

test("paintTrimapStroke rasterizes capsule strokes and perturbTrimap produces distinct perturbations", () => {
  const W = 40;
  const H = 40;
  const tri = new Uint8Array(W * H).fill(TRIMAP_BG);
  const touched = paintTrimapStroke(tri, W, H, 10, 20, 30, 20, 4, TRIMAP_FG);
  assert.ok(touched > 60);
  assert.equal(tri[20 * W + 20], TRIMAP_FG);
  assert.equal(tri[0], TRIMAP_BG);

  // Add unknown halo around FG
  const base = generateTrimapFromMask(tri, W, H, {
    threshold: 128,
    erodeRadius: 2,
    dilateRadius: 4,
  });
  const wide = perturbTrimap(base, W, H, "wide-band", 1);
  const tight = perturbTrimap(base, W, H, "tight-band", 1);
  const shifted = perturbTrimap(base, W, H, "shift-offset", 1);
  const bgLeak = perturbTrimap(base, W, H, "bg-leak", 1);
  const fgLeak = perturbTrimap(base, W, H, "fg-leak", 1);

  assert.ok(analyzeTrimap(wide).unknownPixels > analyzeTrimap(tight).unknownPixels);
  assert.ok(analyzeTrimap(bgLeak).fgPixels >= analyzeTrimap(base).fgPixels);
  assert.ok(analyzeTrimap(fgLeak).bgPixels >= analyzeTrimap(base).bgPixels);
  assert.notDeepEqual(Array.from(shifted), Array.from(base));
});

test("analyzeAlphaMatte, calibrateAlphaMatte, compareAlphaMattes, and compositeAlphaRgba compute exact metrics", () => {
  const alpha = new Uint8Array([
    0,
    0,
    0,
    0,
    0,
    80,
    255,
    0,
    0,
    255,
    190,
    0,
    0,
    0,
    5,
    0,
  ]);
  const tri = new Uint8Array([
    0,
    0,
    0,
    0,
    0,
    128,
    255,
    0,
    0,
    255,
    128,
    0,
    0,
    0,
    0,
    0,
  ]);

  const m = analyzeAlphaMatte(alpha, 4, 4, tri);
  assert.equal(m.solidFgPixels, 2);
  assert.equal(m.softEdgePixels, 2);
  assert.equal(m.solidBgPixels, 12);
  assert.equal(m.unknownPixels, 2);
  assert.equal(m.unknownSoftPixels, 2);
  assert.equal(m.hist.reduce((a, b) => a + b, 0), 16);
  assert.equal(m.bbox.empty, false);
  assert.equal(computeAlphaBoundingBox(new Uint8Array(16), 4, 4).empty, true);

  // Identity calibration preserves exact alpha
  const idCal = calibrateAlphaMatte(alpha, {
    lowClip: 0,
    highClip: 1,
    gamma: 1,
    clampToTrimap: false,
  });
  assert.deepEqual(Array.from(idCal), Array.from(alpha));

  // Strict trimap clamping forces Definite BG=0 and Definite FG=255 while keeping Unknown soft
  const noisy = new Uint8Array(alpha);
  noisy[0] = 42;
  const clamped = calibrateAlphaMatte(noisy, { clampToTrimap: true, trimap: tri });
  assert.equal(clamped[0], 0);
  assert.equal(clamped[6], 255);
  assert.equal(clamped[5], 80);

  // Comparison between identical mattes = 0% MAD, 100% IoU
  const selfDiff = compareAlphaMattes(alpha, alpha, tri);
  assert.equal(selfDiff.madPct, 0);
  assert.equal(selfDiff.binaryIoUPct, 100);
  assert.equal(selfDiff.dicePct, 100);

  // Compositing over paper vs transparent vs alpha mode
  const src = new Uint8ClampedArray(16 * 4).fill(100);
  const alphaImg = compositeAlphaRgba(src, alpha, 4, 4, BACKDROP_PRESETS[6]);
  assert.equal(alphaImg[6 * 4], 255);
  assert.equal(alphaImg[6 * 4 + 3], 255);
  const transp = compositeAlphaRgba(src, alpha, 4, 4, { kind: "transparent" });
  assert.equal(transp[5 * 4 + 3], 80);
});

test("OWASP CSV escaping neutralizes formula prefixes and JSON exporters include model metadata", () => {
  assert.equal(escapeCsvCell("=CMD|' /C calc'!A0"), "'=CMD|' /C calc'!A0");
  assert.equal(escapeCsvCell("+1+1"), "'+1+1");
  assert.equal(escapeCsvCell("-2+3"), "'-2+3");
  assert.equal(escapeCsvCell("@SUM(A1:A2)"), "'@SUM(A1:A2)");
  assert.equal(escapeCsvCell('a,"b"'), '"a,""b"""');

  const csv = formatBatchCsv([
    {
      id: "item-1",
      name: "=danger",
      width: 384,
      height: 512,
      paddedDims: "[1, 4, 512, 384]",
      bandWidth: 22,
      inferMs: 2500,
      solidFgPct: 32.1,
      softEdgePct: 6.4,
      unknownPct: 18.2,
      meanAlpha: 0.3512,
      status: "done",
    },
  ]);
  assert.match(csv, /'=danger/);

  const batchJson = JSON.parse(formatBatchJson([], { bandWidth: 22 }));
  assert.equal(batchJson.upstreamModel, UPSTREAM_MODEL);
  assert.equal(batchJson.onnxRepo, ONNX_REPO);

  const cmpJson = JSON.parse(formatComparisonJson({ image: "obj-cat" }));
  assert.equal(cmpJson.stage1Model, STAGE1_ORMBG_REPO);
});

test("static contract: zero .innerHTML, zero raw hex in CSS, [hidden] rule, createModelLoader, and multi-model pack ordering", () => {
  const css = fs.readFileSync(path.join(MODEL_DIR, "vitmatte.css"), "utf8");
  assert.doesNotMatch(css, /#[0-9a-fA-F]{3,8}\b/, "vitmatte.css must contain zero raw hex colors");
  assert.match(
    css,
    /\[hidden\]\s*\{[^}]*display:\s*none\s*!important/i,
    "vitmatte.css must enforce [hidden] { display: none !important; }",
  );

  const manifest = JSON.parse(fs.readFileSync(path.join(ROOT, "media", "manifest.json"), "utf8"));
  const validAssets = new Set(
    manifest.assets.flatMap((a) => Object.values(a.formats || {}).map((f) => f.path)),
  );
  for (const s of SAMPLE_PHOTOS) {
    assert.ok(
      validAssets.has(s.asset),
      `sample asset ${s.asset} must exist in media/manifest.json`,
    );
  }

  for (const rel of [...ROUTES, "worker.js", "vitmatte-core.mjs", "vitmatte-client.js"]) {
    const src = fs.readFileSync(path.join(MODEL_DIR, rel), "utf8");
    assert.doesNotMatch(src, /\.innerHTML\b/, `${rel} must not use .innerHTML`);
  }

  for (const rel of ROUTES) {
    const html = fs.readFileSync(path.join(MODEL_DIR, rel), "utf8");
    assert.match(html, /createModelLoader\(/, `${rel} must use createModelLoader`);
    assert.match(
      html,
      /"Xenova\/vitmatte-small-distinctions-646"/,
      `${rel} must quote literal modelId`,
    );
    assert.match(
      html,
      /dispose:\s*async/,
      `${rel} must provide genuine memory release dispose callback`,
    );
    assert.match(html, /public\/image-credit\.js/, `${rel} must include image-credit.js`);
    assert.match(html, /lib\/show-code\.js/, `${rel} must include show-code.js`);
    assert.match(
      html,
      /<main id="content" tabindex="-1">/,
      `${rel} must provide focusable skip target`,
    );
    assert.match(
      html,
      /role="status"[^>]*aria-live="polite"/,
      `${rel} must expose accessible live status`,
    );
  }

  const mmHtml = fs.readFileSync(path.join(MODEL_DIR, "multi-model/index.html"), "utf8");
  const packIdx = mmHtml.indexOf("<div data-model-pack></div>");
  const stripIdx = mmHtml.indexOf('class="loaders-strip"');
  assert.ok(
    packIdx > 0 && stripIdx > packIdx,
    "multi-model/ must place <div data-model-pack></div> before .loaders-strip",
  );
  assert.match(mmHtml, /tuckIndividual:\s*true/, "multi-model/ must set tuckIndividual: true");
  assert.match(
    mmHtml,
    /"onnx-community\/ormbg-ONNX"/,
    "multi-model/ must quote Stage 1 ORMBG modelId",
  );

  const workerSrc = fs.readFileSync(path.join(MODEL_DIR, "worker.js"), "utf8");
  assert.match(
    workerSrc,
    /from "\.\.\/\.\.\/lib\/webai\.js"/,
    "worker.js must import shared TRANSFORMERS_URL",
  );
  assert.match(
    workerSrc,
    /VitMatteForImageMatting\.from_pretrained\(\s*"Xenova\/vitmatte-small-distinctions-646"/,
  );
  assert.match(
    workerSrc,
    /AutoProcessor\.from_pretrained\(\s*"Xenova\/vitmatte-small-distinctions-646"/,
  );
});

test("critique artifact _questions.json passes validateCritique with zero errors", () => {
  const qPath = path.join(MODEL_DIR, "_questions.json");
  assert.ok(fs.existsSync(qPath), "_questions.json must exist");
  const critique = JSON.parse(fs.readFileSync(qPath, "utf8"));
  const errs = validateCritique(critique);
  assert.deepEqual(errs, [], `validateCritique errors: ${errs.join("; ")}`);
});

test("NON_LITERAL_STAGE_PATTERNS and exact show-code data-lines boundaries pass across all routes", () => {
  const NON_LITERAL_STAGE_PATTERNS = [
    /\bpipeline\s*\(\s*["'`][^"'`]*["'`]\s*,\s*(?!["'`)\s])/g,
    /(?<![\w$-])modelId\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
    /(?<![\w$-])model\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
    /\bfrom_?pretrained\s*\(\s*(?!["'`)\s])/gi,
  ];

  const filesToScan = [...ROUTES, "worker.js", "vitmatte-core.mjs", "vitmatte-client.js"];
  for (const rel of filesToScan) {
    const raw = fs.readFileSync(path.join(MODEL_DIR, rel), "utf8");
    const codeOnly = rel.endsWith(".html")
      ? [...raw.matchAll(/<script\b[^>]*>([\s\S]*?)<\/script>/gi)].map((m) => m[1]).join("\n")
      : raw;
    // Strip JS block and line comments identically to check-portfolio-acceptance.mjs blankStringsAndComments
    const scanTarget = codeOnly.replace(/\/\*[\s\S]*?\*\//g, " ").replace(/\/\/[^\n]*/g, " ");
    for (const re of NON_LITERAL_STAGE_PATTERNS) {
      re.lastIndex = 0;
      const hit = re.exec(scanTarget);
      assert.equal(
        hit,
        null,
        `NON_LITERAL_STAGE_PATTERNS hit in ${rel}: ${
          hit ? scanTarget.slice(hit.index, hit.index + 60) : ""
        }`,
      );
    }
  }

  // Verify every <details class="show-code" data-src="..." data-lines="start-end"> aligns to exact function bounds
  let checkedCount = 0;
  for (const rel of ROUTES) {
    const htmlPath = path.join(MODEL_DIR, rel);
    const html = fs.readFileSync(htmlPath, "utf8");
    for (
      const m of html.matchAll(
        /<details[^>]*class="show-code"[^>]*data-src="([^"]+)"[^>]*data-lines="(\d+)-(\d+)"/g,
      )
    ) {
      const [, srcRel, startStr, endStr] = m;
      const start = Number(startStr);
      const end = Number(endStr);
      const targetPath = path.resolve(path.dirname(htmlPath), srcRel);
      const lines = fs.readFileSync(targetPath, "utf8").split("\n");
      assert.ok(
        start >= 1 && end <= lines.length && start < end,
        `${rel} invalid range ${start}-${end}`,
      );
      const firstLine = lines[start - 1].trim();
      const lastLine = lines[end - 1].trim();
      assert.match(
        firstLine,
        /^(?:export\s+)?(?:async\s+)?function\s+\w+/,
        `${rel} slice must start on a function declaration (got: ${firstLine})`,
      );
      assert.equal(
        lastLine,
        "}",
        `${rel} slice must end on exact closing brace '}' (got: ${lastLine})`,
      );
      checkedCount += 1;
    }
  }
  assert.equal(checkedCount, 6, "expected 6 show-code slices across the 5 routes");
});
