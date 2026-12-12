import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  BACKEND,
  classifyDepthZone,
  compareTwoPoints,
  computeBoxMetricDistances,
  computeEncoderStageShapes,
  computeGlpnGrid,
  computeMetricStats,
  CONFIG_BYTES,
  DECODER_SPEC,
  DTYPE,
  ENCODER_STAGES,
  escapeCsvCell,
  extractScanlineProfile,
  FAMILY,
  formatRadarCsv,
  formatScanlineCsv,
  getColormapLut,
  getSceneById,
  INDOOR_SCENES,
  LICENSE,
  MAX_DEPTH_M,
  metricDepthToRgba,
  MODEL_ID,
  MODEL_REVISION,
  ONNX_BYTES,
  PREPROCESSOR_BYTES,
  RUNTIME,
  sampleDepthPatch,
  SHARED_PIN,
  SIZE_DIVISOR,
  SIZE_MB,
  STAGE1_DTYPE,
  STAGE1_MODEL_ID,
  STAGE1_SIZE_MB,
  synthesizeMetricBokeh,
  synthesizeStereoAnaglyph,
  TASK,
  TOTAL_BYTES,
  UPSTREAM_ID,
  validateImageDimensions,
  validateUploadMeta,
} from "../models/glpn-nyu/glpn-core.mjs";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");

test("glpn-core verified HF artifact contract and decimal sizeMB", () => {
  assert.equal(MODEL_ID, "Xenova/glpn-nyu");
  assert.equal(UPSTREAM_ID, "vinvino02/glpn-nyu");
  assert.equal(MODEL_REVISION, "12ed5d2c6082d13e56f8f64c236a4872ff5ea0bb");
  assert.equal(TASK, "depth-estimation");
  assert.equal(FAMILY, "glpn-nyu");
  assert.equal(LICENSE, "Apache-2.0");
  assert.equal(RUNTIME, "transformers.js");
  assert.equal(SHARED_PIN, "3.7.5");
  assert.equal(DTYPE, "q8");
  assert.equal(BACKEND, "wasm");
  assert.equal(ONNX_BYTES, 64_785_689);
  assert.equal(CONFIG_BYTES, 933);
  assert.equal(PREPROCESSOR_BYTES, 187);
  assert.equal(TOTAL_BYTES, 64_786_809);
  assert.equal(SIZE_MB, 64.8);
  assert.equal(MAX_DEPTH_M, 10);
  assert.equal(SIZE_DIVISOR, 32);
  assert.equal(STAGE1_MODEL_ID, "onnx-community/rtdetr_v2_r18vd-ONNX");
  assert.equal(STAGE1_DTYPE, "q8");
  assert.equal(STAGE1_SIZE_MB, 21);
  assert.equal(ENCODER_STAGES.length, 4);
  assert.equal(DECODER_SPEC.hiddenSize, 64);
});

test("glpn-core grid snapping, upload validation, and encoder stage shapes", () => {
  assert.deepEqual(computeGlpnGrid(1280, 854, 384), { width: 384, height: 256 });
  assert.deepEqual(computeGlpnGrid(1200, 1600, 384), { width: 288, height: 384 });
  assert.deepEqual(computeGlpnGrid(1000, 722, 320), { width: 320, height: 224 });
  const g = computeGlpnGrid(777, 555, 384);
  assert.equal(g.width % 32, 0);
  assert.equal(g.height % 32, 0);

  assert.throws(() => validateImageDimensions(0, 100), /Invalid image dimensions/);
  assert.throws(() => validateImageDimensions(100, Number.NaN), /Invalid image dimensions/);

  assert.throws(() => validateUploadMeta({ name: "bad.exe", type: "application/x-msdownload", size: 120 }), /Unsupported file/);
  assert.throws(() => validateUploadMeta({ name: "empty.png", type: "image/png", size: 0 }), /empty/);
  assert.throws(() => validateUploadMeta({ name: "huge.png", type: "image/png", size: 30_000_000 }), /maximum supported upload/);
  assert.equal(validateUploadMeta({ name: "room.webp", type: "image/webp", size: 1024 }).name, "room.webp");

  const stages = computeEncoderStageShapes(384, 256);
  assert.deepEqual(
    stages.map((s) => [s.featW, s.featH]),
    [[96, 64], [48, 32], [24, 16], [12, 8]],
  );
});

test("glpn-core metric stats, near/mid/far room bands, and colormaps", () => {
  // 100 pixels: 30 near (1.2 m), 50 mid (3.4 m), 20 far (6.8 m)
  const depth = new Float32Array(100);
  depth.fill(1.2, 0, 30);
  depth.fill(3.4, 30, 80);
  depth.fill(6.8, 80, 100);

  const st = computeMetricStats(depth);
  assert.equal(st.nanCount, 0);
  assert.equal(st.finiteCount, 100);
  assert.ok(Math.abs(st.min - 1.2) < 1e-5);
  assert.ok(Math.abs(st.max - 6.8) < 1e-5);
  assert.equal(st.nearPct, 30);
  assert.equal(st.midPct, 50);
  assert.equal(st.farPct, 20);
  assert.equal(st.histogram.reduce((a, b) => a + b, 0), 100);

  assert.equal(classifyDepthZone(1.2), "Near (<2 m)");
  assert.equal(classifyDepthZone(3.4), "Mid (2–5 m)");
  assert.equal(classifyDepthZone(6.8), "Far (≥5 m)");

  for (const name of ["turbo", "magma", "viridis", "plasma", "grayscale"]) {
    const lut = getColormapLut(name);
    assert.equal(lut.length, 256 * 3);
  }

  const rgba = metricDepthToRgba(depth, 10, 10, { palette: "grayscale", minM: 1.0, maxM: 7.0, invertNearWarm: true });
  assert.equal(rgba.length, 400);
  // Near pixel (index 0, 1.2m) should be brighter than far pixel (index 99, 6.8m) when invertNearWarm=true
  assert.ok(rgba[0] > rgba[99 * 4], `Expected near (${rgba[0]}) > far (${rgba[99 * 4]})`);
});

test("glpn-core two-point metric probe and horizontal scanline clearance estimator", () => {
  const w = 64;
  const h = 32;
  const depth = new Float32Array(w * h);
  // Left third near (1.5 m), middle doorway open (4.5 m), right third wall (1.8 m)
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      depth[y * w + x] = x < 20 ? 1.5 : x < 44 ? 4.5 : 1.8;
    }
  }

  const p = sampleDepthPatch(depth, w, h, 10, 16, 2);
  assert.ok(Math.abs(p.medianM - 1.5) < 1e-5);

  const cmp = compareTwoPoints(depth, w, h, { x: 10, y: 16 }, { x: 32, y: 16 });
  assert.ok(Math.abs(cmp.a.medianM - 1.5) < 1e-5);
  assert.ok(Math.abs(cmp.b.medianM - 4.5) < 1e-5);
  assert.ok(Math.abs(cmp.deltaZ - 3.0) < 1e-5);
  assert.equal(cmp.closer, "Point A is closer");
  assert.ok(cmp.approx3dDistM >= 3.0);

  const prof = extractScanlineProfile(depth, w, h, { yNorm: 0.5, clearanceThresholdM: 3.0, hfovDeg: 58 });
  assert.equal(prof.spans.length, 1);
  assert.equal(prof.spans[0].startU, 20);
  assert.equal(prof.spans[0].endU, 43);
  assert.ok(prof.maxOpenWidthM > 1.0 && prof.maxOpenWidthM < 3.0);
  assert.ok(Math.abs(prof.minObstacleM - 1.5) < 1e-5);

  const csv = formatScanlineCsv(prof, "=cmd|' /C calc'!A0");
  assert.ok(csv.includes("'=cmd"), "OWASP CSV injection prefix must escape formula-like scene names");
  assert.ok(csv.includes(",-"), "Negative numeric coordinates stay unprefixed numeric values");
  assert.equal(escapeCsvCell("+SUM(A1)"), "'+SUM(A1)");
  assert.equal(escapeCsvCell("-1.2500"), "-1.2500");
});

test("glpn-core optical bokeh, red/cyan stereo anaglyph, and multi-model box depth fusion", () => {
  const w = 32;
  const h = 32;
  const src = new Uint8ClampedArray(w * h * 4);
  const depth = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = y * w + x;
      const o = i * 4;
      // High-contrast vertical stripe pattern
      const stripe = (x % 2 === 0) ? 240 : 20;
      src[o] = stripe;
      src[o + 1] = stripe;
      src[o + 2] = stripe;
      src[o + 3] = 255;
      depth[i] = x < 16 ? 1.5 : 6.0;
    }
  }

  // Focus on left side (1.5 m): left stays high contrast, right side (6.0 m) blurs toward gray (~130)
  const bokeh = synthesizeMetricBokeh(src, depth, w, h, { focusM: 1.5, aperture: 6.0, maxRadiusPx: 6 });
  const leftDiff = Math.abs(bokeh[(16 * w + 6) * 4] - bokeh[(16 * w + 7) * 4]);
  const rightDiff = Math.abs(bokeh[(16 * w + 24) * 4] - bokeh[(16 * w + 25) * 4]);
  assert.ok(leftDiff > 180, `In-focus side should stay crisp (${leftDiff})`);
  assert.ok(rightDiff < leftDiff * 0.5, `Out-of-focus side should blur (${rightDiff} vs ${leftDiff})`);

  // Stereo anaglyph on a step-edge pattern: focused at 1.5 m -> right side (6.0 m) has clear red/cyan channel separation
  const edgeSrc = new Uint8ClampedArray(w * h * 4);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const o = (y * w + x) * 4;
      const v = x < 24 ? 240 : 20;
      edgeSrc[o] = v;
      edgeSrc[o + 1] = v;
      edgeSrc[o + 2] = v;
      edgeSrc[o + 3] = 255;
    }
  }
  const stereo = synthesizeStereoAnaglyph(edgeSrc, depth, w, h, { focusM: 1.5, baselinePx: 12, mode: "classic" });
  let maxChDiff = 0;
  for (let x = 18; x < 30; x++) {
    const o = (16 * w + x) * 4;
    maxChDiff = Math.max(maxChDiff, Math.abs(stereo[o] - stereo[o + 2]));
  }
  assert.ok(maxChDiff > 100, `Expected stereo red/cyan channel shift on out-of-convergence edge (${maxChDiff})`);

  // Multi-model box metric fusion
  const dets = [
    { label: "bed", score: 0.85, box: { xmin: 18, ymin: 4, xmax: 30, ymax: 28 } },
    { label: "cat", score: 0.94, box: { xmin: 2, ymin: 4, xmax: 14, ymax: 28 } },
    { label: "noise", score: 0.12, box: { xmin: 0, ymin: 0, xmax: 8, ymax: 8 } },
  ];
  const items = computeBoxMetricDistances(dets, depth, w, h, w, h, { scoreThreshold: 0.35 });
  assert.equal(items.length, 2);
  assert.equal(items[0].label, "cat");
  assert.ok(Math.abs(items[0].medianM - 1.5) < 1e-5);
  assert.equal(items[1].label, "bed");
  assert.ok(Math.abs(items[1].medianM - 6.0) < 1e-5);

  const rcsv = formatRadarCsv(items, "bedroom");
  assert.ok(rcsv.includes("cat,94.0,1.500"));
  assert.ok(rcsv.includes("bed,85.0,6.000"));
});

test("glpn-nyu route files, design-system tokens, provenanced media, and conformance/critique artifacts", () => {
  const dir = path.join(ROOT, "models", "glpn-nyu");
  const expectedRoutes = [
    "index.html",
    "basics/index.html",
    "practical/index.html",
    "wild/index.html",
    "multi-model/index.html",
  ];
  for (const rel of expectedRoutes) {
    assert.ok(fs.existsSync(path.join(dir, rel)), `Missing route: models/glpn-nyu/${rel}`);
  }

  // Zero raw hex colors in glpn.css and glpn-core.mjs
  const css = fs.readFileSync(path.join(dir, "glpn.css"), "utf8");
  const core = fs.readFileSync(path.join(dir, "glpn-core.mjs"), "utf8");
  assert.equal(/#[0-9a-f]{3,8}\b/i.test(css), false, "glpn.css must use public/styles.css tokens only (0 raw hex)");
  assert.equal(/#[0-9a-f]{3,8}\b/i.test(core), false, "glpn-core.mjs must contain 0 raw hex strings");

  // No raster files inside models/glpn-nyu/ (must reuse ledgered media/assets/)
  const walk = (d) => {
    for (const ent of fs.readdirSync(d, { withFileTypes: true })) {
      const p = path.join(d, ent.name);
      if (ent.isDirectory()) walk(p);
      else assert.equal(/\.(png|jpe?g|webp|avif|gif|bmp)$/i.test(ent.name), false, `Unexpected raster inside models/glpn-nyu/: ${p}`);
    }
  };
  walk(dir);

  // Every starter scene points to an existing provenanced asset in media/assets/
  for (const sc of INDOOR_SCENES) {
    assert.ok(fs.existsSync(path.join(ROOT, sc.file)), `Missing media asset: ${sc.file}`);
    assert.equal(getSceneById(sc.id).id, sc.id);
  }

  // Shared 3.7.5 pin (no local Transformers.js v4 override in workers)
  const w1 = fs.readFileSync(path.join(dir, "worker.js"), "utf8");
  const w2 = fs.readFileSync(path.join(dir, "detector-worker.js"), "utf8");
  assert.ok(w1.includes('model: "Xenova/glpn-nyu"'));
  assert.ok(w2.includes('model: "onnx-community/rtdetr_v2_r18vd-ONNX"'));
  assert.equal(/@huggingface\/transformers@4\./.test(w1 + w2), false, "Workers must use shared 3.7.5 pin from lib/webai.js");

  // Conformance suite & critique schema validation
  const suite = JSON.parse(fs.readFileSync(path.join(dir, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(suite), []);
  const critique = JSON.parse(fs.readFileSync(path.join(dir, "_questions.json"), "utf8"));
  assert.deepEqual(validateCritique(critique), []);
  assert.ok(Array.isArray(critique.guidanceConsulted) && critique.guidanceConsulted.length >= 5);
});
