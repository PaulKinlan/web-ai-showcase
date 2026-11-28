import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  buildCameraFrustumSegments,
  computeFieldStats,
  computeRelativePose,
  computeTargetGrid,
  confidenceToColormapRgba,
  DEFAULT_RES,
  depthToColormapRgba,
  DETAIL_RES,
  escapeCsvCell,
  extractExtrinsicsPose,
  extractIntrinsicsInfo,
  formatGeometryCsv,
  formatGeometryJson,
  formatPointCloudPly,
  getPresetById,
  getStereoPairById,
  IMAGE_PRESETS,
  IMAGENET_MEAN,
  IMAGENET_STD,
  LICENSE_SPDX,
  mergePointClouds,
  MODEL_DATA_BYTES,
  MODEL_DATA_FILE,
  MODEL_GRAPH_BYTES,
  MODEL_GRAPH_FILE,
  MODEL_REPO,
  PATCH_SIZE,
  preprocessRgbaViewsTo5D,
  resampleAlphaMask,
  roundToPatchMultiple,
  STEREO_PAIR_PRESETS,
  TOTAL_SIZE_MB,
  unprojectDepthToPointCloud,
  UPSTREAM_REPO,
  validateImageDimensions,
} from "../models/depth-anything-v3-small/da3-core.mjs";
import { Da3Engine, mapPointerToCanvasPixel, OrmbgStageClient } from "../models/depth-anything-v3-small/da3.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");

test("da3-core preprocessing enforces multiple-of-14 sizing, 0x0 guard, and exact 5D [1, S, 3, H, W] ImageNet normalization", () => {
  assert.equal(PATCH_SIZE, 14);
  assert.equal(DEFAULT_RES, 280);
  assert.equal(DETAIL_RES, 392);
  assert.equal(MODEL_GRAPH_FILE, "onnx/model.onnx");
  assert.equal(MODEL_DATA_FILE, "onnx/model.onnx_data");
  assert.equal(MODEL_GRAPH_BYTES + MODEL_DATA_BYTES, 105_343_155);
  assert.equal(TOTAL_SIZE_MB, 105.3);
  assert.equal(LICENSE_SPDX, "Apache-2.0");

  assert.equal(roundToPatchMultiple(280), 280);
  assert.equal(roundToPatchMultiple(390), 392);
  assert.deepEqual(computeTargetGrid(1200, 1600, 280), { width: 280, height: 280 });
  assert.deepEqual(computeTargetGrid(1200, 1600, 280, { preserveAspect: true }), { width: 210, height: 280 });

  assert.throws(() => validateImageDimensions(0, 100), /Invalid image dimensions/);
  assert.throws(() => validateImageDimensions(100, 0), /Invalid image dimensions/);
  assert.throws(() => validateImageDimensions(Number.NaN, 100), /Invalid image dimensions/);

  // 2 views of 14x14 pixels
  const w = 14;
  const h = 14;
  const hw = w * h;
  const rgba0 = new Uint8ClampedArray(hw * 4);
  const rgba1 = new Uint8ClampedArray(hw * 4);
  for (let i = 0; i < hw; i++) {
    rgba0[i * 4] = 255;
    rgba0[i * 4 + 1] = 0;
    rgba0[i * 4 + 2] = 128;
    rgba0[i * 4 + 3] = 255;

    rgba1[i * 4] = 0;
    rgba1[i * 4 + 1] = 255;
    rgba1[i * 4 + 2] = 0;
    rgba1[i * 4 + 3] = 255;
  }

  const out = preprocessRgbaViewsTo5D(
    [
      { rgba: rgba0, width: w, height: h },
      { rgba: rgba1, width: w, height: h },
    ],
    w,
    h,
  );
  assert.deepEqual(out.dims, [1, 2, 3, 14, 14]);
  assert.equal(out.data.length, 2 * 3 * hw);

  // Verify exact ImageNet normalization values in view 0 and view 1
  const expR0 = (1 - IMAGENET_MEAN[0]) / IMAGENET_STD[0];
  const expG0 = (0 - IMAGENET_MEAN[1]) / IMAGENET_STD[1];
  const expB0 = (128 / 255 - IMAGENET_MEAN[2]) / IMAGENET_STD[2];
  assert.ok(Math.abs(out.data[0] - expR0) < 1e-5);
  assert.ok(Math.abs(out.data[hw] - expG0) < 1e-5);
  assert.ok(Math.abs(out.data[2 * hw] - expB0) < 1e-5);

  const expG1 = (1 - IMAGENET_MEAN[1]) / IMAGENET_STD[1];
  assert.ok(Math.abs(out.data[3 * hw + hw] - expG1) < 1e-5);

  // Non-multiple-of-14 rejected
  assert.throws(() => preprocessRgbaViewsTo5D([{ rgba: rgba0, width: 15, height: 14 }], 15, 14), /multiple of 14/);
});

test("da3-core extracts intrinsics FoV, live-verified 8.31 deg camera yaw, 3D unprojection, frustums, and valid ASCII PLY 1.0", () => {
  const K = new Float32Array([340.04, 0, 140, 0, 405.04, 140, 0, 0, 1]);
  const info = extractIntrinsicsInfo(K, 280, 280);
  assert.ok(Math.abs(info.fx - 340.04) < 1e-2);
  assert.ok(info.hfovDeg > 40 && info.hfovDeg < 50);
  assert.ok(info.vfovDeg > 35 && info.vfovDeg < 45);
  assert.ok(info.focal35mmEq > 40 && info.focal35mmEq < 50);

  // Exact live Chrome 2-view city-street extrinsics matrix from wave8-scout-report.md
  const ext0 = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0]);
  const ext1 = new Float32Array([
    0.9895, 0.0054, -0.1446, -0.12,
    -0.0053, 1.0, 0.0012, 0.01,
    0.1446, -0.0005, 0.9895, 0.02,
  ]);
  const pose0 = extractExtrinsicsPose(ext0);
  assert.ok(Math.abs(pose0.yawDeg) < 1e-4);
  assert.ok(Math.abs(pose0.rotationAngleDeg) < 1e-4);

  const rel = computeRelativePose(ext0, ext1);
  assert.ok(Math.abs(rel.yawDeg - 8.31) < 0.1, `Expected ~8.31 deg yaw, got ${rel.yawDeg}`);
  assert.ok(Math.abs(rel.rotationAngleDeg - 8.31) < 0.15);
  assert.ok(rel.baseline > 0.11 && rel.baseline < 0.13);

  // Combined non-zero (yaw, pitch, roll) round-trip test under R = R_z(roll) * R_y(-yaw) * R_x(-pitch)
  const mul3 = (A, B) => {
    const C = [
      [0, 0, 0],
      [0, 0, 0],
      [0, 0, 0],
    ];
    for (let i = 0; i < 3; i++) {
      for (let j = 0; j < 3; j++) {
        for (let k = 0; k < 3; k++) C[i][j] += A[i][k] * B[k][j];
      }
    }
    return C;
  };
  const deg = Math.PI / 180;
  for (const [yDeg, pDeg, rDeg] of [
    [35, 22, -15],
    [-40, -18, 25],
    [18.5, -27.25, 11.75],
  ]) {
    const cy = Math.cos(yDeg * deg), sy = Math.sin(yDeg * deg);
    const cp = Math.cos(pDeg * deg), sp = Math.sin(pDeg * deg);
    const cr = Math.cos(rDeg * deg), sr = Math.sin(rDeg * deg);
    const Rx = [
      [1, 0, 0],
      [0, cp, sp],
      [0, -sp, cp],
    ];
    const Ry = [
      [cy, 0, -sy],
      [0, 1, 0],
      [sy, 0, cy],
    ];
    const Rz = [
      [cr, -sr, 0],
      [sr, cr, 0],
      [0, 0, 1],
    ];
    const R = mul3(mul3(Rz, Ry), Rx);
    const mat12 = new Float32Array([
      R[0][0], R[0][1], R[0][2], 0.1,
      R[1][0], R[1][1], R[1][2], -0.2,
      R[2][0], R[2][1], R[2][2], 0.3,
    ]);
    const pose = extractExtrinsicsPose(mat12);
    assert.ok(Math.abs(pose.yawDeg - yDeg) < 1e-4, `yaw mismatch: ${pose.yawDeg} vs ${yDeg}`);
    assert.ok(Math.abs(pose.pitchDeg - pDeg) < 1e-4, `pitch mismatch: ${pose.pitchDeg} vs ${pDeg}`);
    assert.ok(Math.abs(pose.rollDeg - rDeg) < 1e-4, `roll mismatch: ${pose.rollDeg} vs ${rDeg}`);
  }

  // Border-compensated mapPointerToCanvasPixel
  const fakeCanvas = {
    width: 280,
    height: 280,
    clientLeft: 2,
    clientTop: 2,
    clientWidth: 280,
    clientHeight: 280,
    getBoundingClientRect: () => ({ left: 10, top: 20, width: 284, height: 284 }),
  };
  assert.deepEqual(mapPointerToCanvasPixel({ clientX: 12, clientY: 22 }, fakeCanvas), { x: 0, y: 0 });
  assert.deepEqual(mapPointerToCanvasPixel({ clientX: 152, clientY: 162 }, fakeCanvas), { x: 140, y: 140 });

  // Depth stats + colormaps
  const w = 14;
  const h = 14;
  const depth = new Float32Array(w * h);
  const conf = new Float32Array(w * h);
  const rgba = new Uint8ClampedArray(w * h * 4);
  const alpha = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = y * w + x;
      depth[i] = 0.8 + (y / h) * 1.6;
      conf[i] = x < 7 ? 0.2 : 0.95;
      rgba[i * 4] = 120;
      rgba[i * 4 + 1] = 180;
      rgba[i * 4 + 2] = 240;
      rgba[i * 4 + 3] = 255;
      alpha[i] = y >= 4 && y <= 10 ? 255 : 0;
    }
  }
  const stats = computeFieldStats(depth);
  assert.equal(stats.nanCount, 0);
  assert.ok(stats.max > stats.min);

  const depRgb = depthToColormapRgba(depth, w, h, { palette: "turbo", invert: true });
  const confRgb = confidenceToColormapRgba(conf, w, h);
  assert.equal(depRgb.length, w * h * 4);
  assert.equal(confRgb.length, w * h * 4);

  // Unproject with confidence filter + ORMBG alpha mask
  const cloud = unprojectDepthToPointCloud({
    depth,
    confidence: conf,
    rgba,
    width: w,
    height: h,
    intrinsics: K,
    extrinsics: ext0,
    maskAlpha: alpha,
    minAlpha: 128,
    minConfidence: 0.5,
    stride: 1,
    viewIndex: 0,
  });
  assert.equal(cloud.count, 7 * 7); // rows 4..10 (7 rows) x cols 7..13 (7 cols)
  assert.ok(cloud.droppedByMask > 0);
  assert.ok(cloud.droppedByConfidence > 0);

  // Merge two clouds & build camera frustum
  const cloud1 = unprojectDepthToPointCloud({
    depth,
    confidence: conf,
    rgba,
    width: w,
    height: h,
    intrinsics: K,
    extrinsics: ext1,
    minConfidence: 0.5,
    stride: 2,
    viewIndex: 1,
  });
  const merged = mergePointClouds([cloud, cloud1]);
  assert.equal(merged.count, cloud.count + cloud1.count);

  const frustum = buildCameraFrustumSegments(K, ext1, w, h, 0.3);
  assert.equal(frustum.corners.length, 4);
  assert.equal(frustum.edges.length, 8);

  // Resample alpha mask cleanly
  const resampled = resampleAlphaMask(alpha, w, h, 28, 28);
  assert.equal(resampled.length, 28 * 28);
  assert.equal(resampled[0], 0);
  assert.equal(resampled[14 * 28 + 14], 255);

  // Valid ASCII PLY 1.0 format
  const ply = formatPointCloudPly(cloud, { comment: "Test scan" });
  assert.match(ply, /^ply\nformat ascii 1\.0\n/);
  assert.match(ply, new RegExp(`element vertex ${cloud.count}\\n`));
  assert.match(ply, /property float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n/);
  const bodyLines = ply.split("end_header\n")[1].trim().split("\n");
  assert.equal(bodyLines.length, cloud.count);
  assert.equal(bodyLines[0].split(" ").length, 6);
});

test("da3-core formula-safe RFC 4180 CSV/JSON exports and verified media/assets presets pass all checks", () => {
  // OWASP CSV formula injection defense
  assert.equal(escapeCsvCell("=SUM(A1:A5)"), "'=SUM(A1:A5)");
  assert.equal(escapeCsvCell("+1+1"), "'+1+1");
  assert.equal(escapeCsvCell("-cmd|' /C calc'!A0"), "'-cmd|' /C calc'!A0");
  assert.equal(escapeCsvCell('@HYPERLINK("http://x")'), "\"'@HYPERLINK(\"\"http://x\"\")\"");
  assert.equal(escapeCsvCell("  =cmd"), "'  =cmd");
  assert.equal(escapeCsvCell("\t=1+1"), "'\t=1+1");
  assert.equal(escapeCsvCell("\r\nplain"), "\"'\r\nplain\"");
  assert.equal(escapeCsvCell('scene, "quote"'), '"scene, ""quote"""');

  const tinyCloud = {
    count: 2,
    positions: new Float32Array([0.1, -0.2, 1.5, -0.3, 0.4, 2.0]),
    colors: new Uint8Array([255, 128, 64, 10, 20, 30]),
    depths: new Float32Array([1.5, 2.0]),
    confidences: new Float32Array([0.9, 0.8]),
    viewIndices: new Uint8Array([0, 1]),
  };
  const csv = formatGeometryCsv(tinyCloud, { sceneLabel: '=HYPERLINK("evil")' });
  const lines = csv.trim().split("\r\n");
  assert.equal(lines.length, 3);
  assert.match(lines[0], /^point_index,scene,view,x,y_up,z_back,depth,confidence,r,g,b$/);
  assert.match(lines[1], /"'=HYPERLINK\(""evil""\)"/);

  const json = JSON.parse(formatGeometryJson({ scene: "Test" }));
  assert.equal(json.upstreamModel, UPSTREAM_REPO);
  assert.equal(json.model, "onnx-community/depth-anything-v3-small");
  assert.equal(json.onnxRepo, MODEL_REPO);
  assert.equal(json.license, "Apache-2.0");
  assert.equal(json.runtime, "onnxruntime-web@1.21.0");

  // Every preset image exists locally in media/assets/
  assert.ok(IMAGE_PRESETS.length >= 6);
  for (const preset of IMAGE_PRESETS) {
    const abs = path.join(ROOT, preset.path);
    assert.equal(fs.existsSync(abs), true, `Missing local preset asset: ${preset.path}`);
  }
  assert.equal(getPresetById("obj-cat").id, "obj-cat");
  assert.ok(STEREO_PAIR_PRESETS.length >= 4);
  assert.equal(getStereoPairById("street-yaw").presetId, "city-street");
});

test("Da3Engine and OrmbgStageClient enforce coalesced load(), FIFO serialization, error/messageerror teardown, and immediate-reject dispose(isDisposed)", async () => {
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

  // --- Da3Engine ---
  const engine = new Da3Engine({ workerFactory: (url) => new FakeWorker(url) });
  const l1 = engine.load();
  const l2 = engine.load();
  assert.equal(workers.length, 1);
  assert.equal(workers[0].posted.filter((m) => m.type === "load").length, 1);

  // Load-phase error tears down worker for Retry
  workers[0].emit("message", { data: { type: "error", message: "HF CDN unavailable" } });
  await assert.rejects(l1, /HF CDN unavailable/);
  await assert.rejects(l2, /HF CDN unavailable/);
  assert.equal(workers[0].terminated, true);
  assert.equal(engine.worker, null);

  // error & messageerror events tear down cleanly
  const l3 = engine.load();
  workers[1].emit("error", { message: "WASM OOM" });
  await assert.rejects(l3, /WASM OOM/);
  assert.equal(workers[1].terminated, true);

  const l4 = engine.load();
  workers[2].emit("messageerror", {});
  await assert.rejects(l4, /deserialization failed/i);
  assert.equal(workers[2].terminated, true);

  // Retry succeeds
  const l5 = engine.load();
  workers[3].emit("message", { data: { type: "ready", device: "wasm", dtype: "fp32" } });
  await l5;
  assert.equal(engine.ready, true);

  // Strict FIFO outbound serialization + stale ID ignored
  const dummyView = { rgba: new Uint8ClampedArray(14 * 14 * 4), width: 14, height: 14 };
  const r1 = engine.inferViews([dummyView], { width: 14, height: 14 });
  const r2 = engine.inferViews([dummyView], { width: 14, height: 14 });
  const infers = () => workers[3].posted.filter((m) => m.type === "infer");
  assert.equal(infers().length, 1);
  const firstId = infers()[0].id;

  workers[3].emit("message", { data: { type: "result", id: 999999, inferMs: 1 } });
  assert.equal(infers().length, 1);

  workers[3].emit("message", { data: { type: "result", id: firstId, inferMs: 615 } });
  assert.equal((await r1).inferMs, 615);
  assert.equal(infers().length, 2);

  engine.dispose("DA3 released mid-run");
  await assert.rejects(r2, (err) => err.isDisposed === true && /DA3 released mid-run/.test(err.message));
  assert.equal(workers[3].terminated, true);
  assert.equal(engine.worker, null);
  assert.equal(engine.ready, false);

  // --- OrmbgStageClient ---
  const ormbgWorkers = [];
  const ormbg = new OrmbgStageClient({
    workerFactory: (url) => {
      const fw = new FakeWorker(url);
      ormbgWorkers.push(fw);
      return fw;
    },
  });
  const ol1 = ormbg.load();
  const ol2 = ormbg.load();
  assert.equal(ormbgWorkers.length, 1);
  assert.match(String(ormbgWorkers[0].url), /\/models\/ormbg-background-removal\/worker\.js$/);
  assert.equal(ormbgWorkers[0].posted.filter((m) => m.type === "load").length, 1);

  ormbgWorkers[0].emit("message", { data: { type: "error", message: "ORMBG load failed" } });
  await assert.rejects(ol1, /ORMBG load failed/);
  await assert.rejects(ol2, /ORMBG load failed/);
  assert.equal(ormbgWorkers[0].terminated, true);

  const ol3 = ormbg.load();
  ormbgWorkers[1].emit("message", { data: { type: "ready", device: "wasm", dtype: "q8" } });
  await ol3;

  const s1 = ormbg.segment("data:image/jpeg;base64,AAA");
  const s2 = ormbg.segment("data:image/jpeg;base64,BBB");
  const segs = () => ormbgWorkers[1].posted.filter((m) => m.type === "segment");
  assert.equal(segs().length, 1);
  ormbgWorkers[1].emit("message", { data: { type: "result", id: segs()[0].id, ms: 420 } });
  assert.equal((await s1).ms, 420);
  assert.equal(segs().length, 2);

  ormbg.dispose("ORMBG released");
  await assert.rejects(s2, (err) => err.isDisposed === true && /ORMBG released/.test(err.message));
  assert.equal(ormbgWorkers[1].terminated, true);
});

test("All 5 Depth Anything V3 Small routes pass pin hygiene, literal modelIds, zero hex, zero innerHTML, exact Show the code bounds, and schema validation", () => {
  const dir = path.join(ROOT, "models/depth-anything-v3-small");
  const allFiles = [];
  const walk = (d) => {
    for (const ent of fs.readdirSync(d, { withFileTypes: true })) {
      const p = path.join(d, ent.name);
      if (ent.isDirectory()) walk(p);
      else allFiles.push(p);
    }
  };
  walk(dir);

  assert.equal(fs.existsSync(path.join(dir, "acceptance.json")), false, "Must not create dangling acceptance.json");

  for (const f of allFiles) {
    assert.doesNotMatch(
      f,
      /\.(wav|mp3|ogg|flac|m4a|webm|mp4|png|jpe?g|webp|gif|bmp)$/i,
      `Unexpected bundled media file: ${f}`,
    );
    const content = fs.readFileSync(f, "utf8");

    // Strict pin hygiene: onnxruntime-web@1.21.0 with zero trailing punctuation; zero non-semver @ markers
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

  // Zero raw hex in da3.js and da3-core.mjs
  for (const jsName of ["da3.js", "da3-core.mjs"]) {
    const src = fs.readFileSync(path.join(dir, jsName), "utf8");
    assert.doesNotMatch(src, /#[0-9a-fA-F]{3,8}\b/, `${jsName} must not contain raw hex color literals`);
  }

  // Worker invariants
  const worker = fs.readFileSync(path.join(dir, "worker.js"), "utf8");
  assert.match(worker, /onnxruntime-web@1\.21\.0\/dist\/ort\.wasm\.min\.mjs/);
  assert.doesNotMatch(worker, /ort\.webgpu\.min\.mjs/);
  assert.match(worker, /const MODEL_ID = "onnx-community\/depth-anything-v3-small"/);
  assert.match(worker, /externalData:\s*\[\{\s*path:\s*"model\.onnx_data"/);
  assert.match(worker, /loadEpoch/);
  assert.match(worker, /disposeEpoch/);
  assert.match(worker, /const reqDisposeEpoch = disposeEpoch;/);
  assert.match(worker, /cancelledByEpoch/);
  assert.match(worker, /opQueue/);
  assert.match(worker, /release\?\.\(\)/);
  assert.match(worker, /inputTensor\?\.dispose\?\.\(\)/);

  const routes = [
    "models/depth-anything-v3-small/index.html",
    "models/depth-anything-v3-small/basics/index.html",
    "models/depth-anything-v3-small/practical/index.html",
    "models/depth-anything-v3-small/wild/index.html",
    "models/depth-anything-v3-small/multi-model/index.html",
  ];
  for (const rel of routes) {
    const html = fs.readFileSync(path.join(ROOT, rel), "utf8");
    assert.match(html, /rel="canonical" href="https:\/\/webai\.show\/models\/depth-anything-v3-small\//);
    assert.match(html, /public\/styles\.css/);
    assert.match(html, /public\/image-credit\.js/);
    assert.match(html, /<main>/);
    assert.match(html, /class="ladder-nav"/);
    assert.match(html, /createModelLoader/);
    assert.match(html, /modelId:\s*"onnx-community\/depth-anything-v3-small"/);
    assert.match(html, /onDispose:/);
    assert.match(html, /min-block-size:\s*44px/);
    assert.match(html, /Apache-2\.0/);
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
  assert.match(multiHtml, /let ormbgSeq = 0;/);
  assert.match(multiHtml, /let da3Seq = 0;/);
  assert.match(multiHtml, /function drainQueuedRun\(/);
  assert.match(multiHtml, /Promise\.allSettled/);
  assert.match(multiHtml, /!err\?\.isDisposed/);
  assert.match(multiHtml, /modelId:\s*"onnx-community\/ormbg-ONNX"/);

  // Basics Show the code exact complete function boundaries
  const basicsHtml = fs.readFileSync(path.join(dir, "basics/index.html"), "utf8");
  const coreLines = fs.readFileSync(path.join(dir, "da3-core.mjs"), "utf8").split("\n");
  const workerLines = worker.split("\n");

  const prepMatch = basicsHtml.match(/data-src="\.\.\/da3-core\.mjs"[\s\S]*?data-lines="(\d+)-(\d+)"/);
  assert.ok(prepMatch, "basics/index.html must include Show the code for da3-core.mjs preprocessRgbaViewsTo5D");
  const prepSlice = coreLines.slice(Number(prepMatch[1]) - 1, Number(prepMatch[2])).join("\n");
  assert.match(prepSlice, /^export function preprocessRgbaViewsTo5D/);
  assert.equal(prepSlice.trimEnd().endsWith("}"), true);

  const workerMatch = basicsHtml.match(/data-src="\.\.\/worker\.js"[\s\S]*?data-lines="(\d+)-(\d+)"/);
  assert.ok(workerMatch, "basics/index.html must include Show the code for worker.js runInference");
  const workerSlice = workerLines.slice(Number(workerMatch[1]) - 1, Number(workerMatch[2])).join("\n");
  assert.match(workerSlice, /^async function runInference/);
  assert.match(workerSlice, /session\.run/);
  assert.equal(workerSlice.trimEnd().endsWith("}"), true);

  // Validate conformance.json and _questions.json
  const suite = JSON.parse(fs.readFileSync(path.join(dir, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(suite), []);

  const critique = JSON.parse(fs.readFileSync(path.join(dir, "_questions.json"), "utf8"));
  assert.deepEqual(validateCritique(critique), []);
  assert.ok(Array.isArray(critique.followUpGoals) && critique.followUpGoals.length >= 1);
  for (const g of critique.followUpGoals) {
    assert.ok(["additive-demo", "targeted-fix"].includes(g.kind), `Invalid followUpGoals kind: ${g.kind}`);
  }
});
