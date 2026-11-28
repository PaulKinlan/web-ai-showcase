// Unit, lifecycle, and static-contract tests for models/dinov3-vits16/
// (Meta DINOv3 ViT-S/16 + paired Meta DINOv2 Small). Browser-free, network-free.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  ARCHITECTURE,
  buildForegroundMask,
  buildSimilarityMatrixCsv,
  clusterNearDuplicates,
  computeBoundedDimensions,
  computeNormDiagnostics,
  computePatchCorrespondence,
  computePatchPcaRgb,
  computeSimilarityMatrix,
  CORRESPONDENCE_PAIRS,
  cosineSimilarity,
  DINOV2_ARCHITECTURE,
  DINOV2_GRID_SIZE,
  DINOV2_NUM_PATCHES,
  DINOV2_NUM_REGISTERS,
  DINOV2_ONNX_REPO,
  DINOV2_TOTAL_TOKENS,
  DINOV2_UPSTREAM_MODEL,
  DINOV2_WASM_DTYPE,
  DINOV2_WASM_SIZE_MB,
  escapeCsvCell,
  findMutualCorrespondences,
  flattenRgbaToWhiteRgb,
  formatExportCsv,
  formatExportJson,
  FP32_SIZE_MB,
  GRID_SIZE,
  HIDDEN_SIZE,
  IMAGE_SIZE,
  l2Norm,
  l2Normalize,
  LICENSE_NAME,
  LICENSE_URL,
  MODEL_TYPE,
  MULTIMODEL_PAIRS,
  NUM_HEADS,
  NUM_LAYERS,
  NUM_PATCHES,
  NUM_REGISTERS,
  ONNX_REPO,
  PATCH_SIZE,
  PRESET_IMAGES,
  rankNearestNeighbors,
  selectBackendConfig,
  TASK,
  TOTAL_TOKENS,
  unpackHiddenState,
  UPSTREAM_MODEL,
  validateImageDimensions,
  WASM_DTYPE,
  WASM_SIZE_MB,
  WEBGPU_DTYPE,
  WEBGPU_SIZE_MB,
} from "../models/dinov3-vits16/dinov3-core.mjs";
import { DinoV2Engine, DinoV3Engine } from "../models/dinov3-vits16/dinov3.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");
const MODEL_DIR = path.join(ROOT, "models/dinov3-vits16");

test("selectBackendConfig selects CPU WASM q8 (21.94 MB) and WebGPU q4 (14.83 MB) cleanly", () => {
  const autoGpu = selectBackendConfig({ hasWebGPU: true, preferredBackend: "auto" });
  assert.equal(autoGpu.device, "webgpu");
  assert.equal(autoGpu.dtype, WEBGPU_DTYPE);
  assert.equal(autoGpu.sizeMB, WEBGPU_SIZE_MB);
  assert.equal(autoGpu.unsupported, false);

  const autoCpu = selectBackendConfig({ hasWebGPU: false, preferredBackend: "auto" });
  assert.equal(autoCpu.device, "wasm");
  assert.equal(autoCpu.dtype, WASM_DTYPE);
  assert.equal(autoCpu.sizeMB, WASM_SIZE_MB);
  assert.equal(autoCpu.unsupported, false);

  const forcedWasm = selectBackendConfig(true, "wasm");
  assert.equal(forcedWasm.device, "wasm");
  assert.equal(forcedWasm.dtype, "q8");
  assert.equal(forcedWasm.sizeMB, 21.94);

  const forcedGpuMissing = selectBackendConfig({ hasWebGPU: false, preferredBackend: "webgpu" });
  assert.equal(forcedGpuMissing.device, "webgpu");
  assert.equal(forcedGpuMissing.unsupported, true);
  assert.equal(forcedGpuMissing.reason, "webgpu-unavailable");
});

test("unpackHiddenState unpacks [1, 201, 384] skipping register indices 1..4 before 14x14 spatial patches", () => {
  const seqLen = 201;
  const hidden = 384;
  const buf = new Float32Array(seqLen * hidden);

  // Token 0 ([CLS]): unit along dim 0 with norm 10
  buf[0] = 10;

  // Tokens 1..4 (4 registers): distinct large norms along dims 1..4 so any failure to skip them is caught!
  for (let r = 0; r < 4; r++) {
    buf[(1 + r) * hidden + (r + 1)] = 50 + r * 10; // norms 50, 60, 70, 80
  }

  // Tokens 5..200 (196 spatial patches): unique norm = 5 + patchIndex * 0.01 along dim 10
  for (let p = 0; p < 196; p++) {
    buf[(5 + p) * hidden + 10] = 5 + p * 0.01;
  }

  const unpacked = unpackHiddenState(buf, [1, 201, 384], { numRegisters: 4 });
  assert.deepEqual(unpacked.dims, [1, 201, 384]);
  assert.equal(unpacked.patchStart, 5);
  assert.equal(unpacked.numRegisters, 4);
  assert.equal(unpacked.gridSize, 14);
  assert.equal(unpacked.numPatches, 196);
  assert.ok(Math.abs(unpacked.clsNorm - 10) < 1e-5);
  assert.ok(Math.abs(unpacked.clsUnit[0] - 1) < 1e-5);

  // Registers 1..4 accurately captured
  assert.equal(unpacked.registerNorms.length, 4);
  assert.ok(Math.abs(unpacked.registerNorms[0] - 50) < 1e-4);
  assert.ok(Math.abs(unpacked.registerNorms[3] - 80) < 1e-4);

  // Spatial patch 0 MUST come from token index 5 (norm 5.00), NOT register index 1 (norm 50)!
  assert.ok(Math.abs(unpacked.patchNorms[0] - 5.0) < 1e-4);
  assert.ok(Math.abs(unpacked.patchNorms[195] - (5 + 195 * 0.01)) < 1e-4);
  assert.ok(Math.abs(unpacked.patchUnitFlat[10] - 1.0) < 1e-5);
  assert.equal(unpacked.patchUnitFlat[1], 0);

  // DINOv2 layout [1, 257, 384] with 0 registers
  const v2Buf = new Float32Array(257 * 384);
  v2Buf[0] = 20;
  for (let p = 0; p < 256; p++) v2Buf[(1 + p) * 384 + 2] = 40;
  const v2 = unpackHiddenState(v2Buf, [1, 257, 384], { numRegisters: 0 });
  assert.equal(v2.patchStart, 1);
  assert.equal(v2.numRegisters, 0);
  assert.equal(v2.gridSize, 16);
  assert.equal(v2.numPatches, 256);
  assert.ok(Math.abs(v2.patchNorms[0] - 40) < 1e-4);
});

test("computePatchPcaRgb and buildForegroundMask separate clusters deterministically", () => {
  // 4x4 = 16 patches in 8-d space: center 2x2 has strong dim 0/1/2 signal; border has opposite dim 0
  const g = 4;
  const n = g * g;
  const d = 8;
  const flat = new Float32Array(n * d);
  for (let r = 0; r < g; r++) {
    for (let c = 0; c < g; c++) {
      const idx = r * g + c;
      const isCenter = r >= 1 && r <= 2 && c >= 1 && c <= 2;
      flat[idx * d + 0] = isCenter ? 3.0 : -3.0;
      flat[idx * d + 1] = r - 1.5;
      flat[idx * d + 2] = c - 1.5;
      flat[idx * d + 3] = 0.05 * idx;
    }
  }

  const pca1 = computePatchPcaRgb(flat, n, d);
  const pca2 = computePatchPcaRgb(flat, n, d);
  assert.equal(pca1.rgb.length, n * 3);
  assert.deepEqual(Array.from(pca1.rgb), Array.from(pca2.rgb), "PCA must be deterministic");
  const totalVar = pca1.explainedVarianceRatios.reduce((a, b) => a + b, 0);
  assert.ok(totalVar > 0.9 && totalVar <= 1.0001);

  const fg = buildForegroundMask(pca1.pc1, g, 0.5);
  assert.equal(fg.foregroundCount, 4, "Center 2x2 cluster should isolate cleanly as foreground");
  assert.equal(fg.mask[1 * g + 1], 1);
  assert.equal(fg.mask[0], 0);
});

test("computePatchCorrespondence and findMutualCorrespondences locate exact semantic argmax and cycle consistency", () => {
  const g = 4;
  const d = 4;
  const n = g * g;
  const A = new Float32Array(n * d);
  const B = new Float32Array(n * d);

  // Fill orthogonal-ish background
  for (let i = 0; i < n; i++) {
    A[i * d + 3] = 1;
    B[i * d + 3] = 1;
  }
  // Place unique semantic part #1 at A(1, 2) -> B(2, 1)
  const idxA = 1 * g + 2;
  const idxB = 2 * g + 1;
  A.set([1, 0, 0, 0], idxA * d);
  B.set([1, 0, 0, 0], idxB * d);

  // Place unique semantic part #2 at A(3, 0) -> B(0, 3)
  A.set([0, 1, 0, 0], (3 * g + 0) * d);
  B.set([0, 1, 0, 0], (0 * g + 3) * d);

  const corr = computePatchCorrespondence({
    patchUnitFlatA: A,
    gridSizeA: g,
    patchUnitFlatB: B,
    gridSizeB: g,
    dim: d,
    queryRow: 1,
    queryCol: 2,
    topK: 3,
  });
  assert.equal(corr.bestRow, 2);
  assert.equal(corr.bestCol, 1);
  assert.ok(Math.abs(corr.bestScore - 1.0) < 1e-6);
  assert.equal(corr.cycleConsistent, true);
  assert.equal(corr.cycleDistancePatches, 0);

  const mutual = findMutualCorrespondences({
    patchUnitFlatA: A,
    gridSizeA: g,
    patchUnitFlatB: B,
    gridSizeB: g,
    dim: d,
    maxPairs: 5,
    minSpatialGap: 1.5,
  });
  assert.ok(mutual.totalMutualCount >= 2);
  assert.equal(mutual.pairs.length >= 2, true);
});

test("computeNormDiagnostics distinguishes flat DINOv3 patches + registers from spiked patches", () => {
  const flatPatches = new Float32Array(196).fill(7.7);
  flatPatches[0] = 8.4;
  const d3 = computeNormDiagnostics({
    clsNorm: 9.2,
    registerNorms: [12.1, 10.6, 9.5, 7.7],
    patchNorms: flatPatches,
    gridSize: 14,
  });
  assert.equal(d3.numRegisters, 4);
  assert.equal(d3.outlierCount, 0);
  assert.ok(d3.registerToPatchMedianRatio > 1.2);
  assert.ok(d3.maxToMedianRatio < 1.2);

  const spiked = new Float32Array(256).fill(45.0);
  spiked[17] = 140.0; // > 2x median outlier spike
  spiked[99] = 120.0;
  const d2 = computeNormDiagnostics({
    clsNorm: 50.0,
    registerNorms: [],
    patchNorms: spiked,
    gridSize: 16,
  });
  assert.equal(d2.numRegisters, 0);
  assert.equal(d2.registerToPatchMedianRatio, null);
  assert.equal(d2.outlierCount, 2);
  assert.equal(d2.topOutliers[0].index, 17);
  assert.ok(d2.maxToMedianRatio > 3.0);
});

test("visual search similarity matrix, ranking, and near-duplicate clustering work accurately", () => {
  const items = [
    { id: "cupA", label: "Cup A", category: "Portrait", embedding: l2Normalize([1, 0.1, 0]) },
    { id: "cupB", label: "Cup B", category: "Portrait", embedding: l2Normalize([0.98, 0.15, 0]) },
    { id: "pizza", label: "Pizza", category: "Food", embedding: l2Normalize([0, 0, 1]) },
  ];
  const mat = computeSimilarityMatrix(items);
  assert.ok(mat[0][1] > 0.99);
  assert.ok(Math.abs(mat[0][2]) < 1e-6);

  const ranked = rankNearestNeighbors(items[0].embedding, items, { excludeId: "cupA" });
  assert.equal(ranked[0].id, "cupB");
  assert.equal(ranked[1].id, "pizza");

  const { clusters } = clusterNearDuplicates(items, 0.8);
  assert.equal(clusters.length, 2);
  assert.equal(clusters[0].isDuplicateGroup, true);
  assert.equal(clusters[0].size, 2);
  assert.equal(clusters[1].isDuplicateGroup, false);
});

test("0x0 guard, white-flatten alpha compositing, formula-safe CSV neutralization, and custom license exports", () => {
  assert.equal(validateImageDimensions(0, 0).ok, false);
  assert.equal(validateImageDimensions(100, 0).ok, false);
  assert.equal(validateImageDimensions(-5, 100).ok, false);
  assert.equal(validateImageDimensions(NaN, 100).ok, false);
  assert.equal(validateImageDimensions(800, 600).ok, true);

  const bounded = computeBoundedDimensions(1600, 800, 400);
  assert.deepEqual({ w: bounded.width, h: bounded.height }, { w: 400, h: 200 });

  // Transparent pixel (0,0,0,0) flattens cleanly to white (255,255,255); 50% red flattens to ~(255, 127, 127)
  const rgba = new Uint8ClampedArray([
    0, 0, 0, 0,
    255, 0, 0, 128,
  ]);
  const rgb = flattenRgbaToWhiteRgb(rgba, 2, 1);
  assert.deepEqual(Array.from(rgb.slice(0, 3)), [255, 255, 255]);
  assert.equal(rgb[3], 255);
  assert.ok(rgb[4] >= 126 && rgb[4] <= 128);
  assert.ok(rgb[5] >= 126 && rgb[5] <= 128);

  // Formula-safe RFC 4180 CSV neutralization
  assert.equal(escapeCsvCell("=SUM(A1:A2)"), "'=SUM(A1:A2)");
  assert.equal(escapeCsvCell("  +1+2"), "'  +1+2");
  assert.equal(escapeCsvCell("-evil"), "'-evil");
  assert.equal(escapeCsvCell("@cmd"), "'@cmd");
  assert.equal(escapeCsvCell("\t=1"), "'\t=1");
  assert.equal(escapeCsvCell("\n=1"), "\"'\n=1\"");
  assert.equal(escapeCsvCell('a,"b"'), '"a,""b"""');

  const csv = formatExportCsv([{ a: "=1+1", b: "ok, fine" }], ["a", "b"]);
  assert.match(csv, /^a,b\r\n'=1\+1,"ok, fine"\r\n$/);

  // Collision-proof pairwise similarity matrix CSV: "photo", "category", formula name, duplicate names
  const advItems = [
    { label: "photo", category: "Uploaded" },
    { label: "category", category: "Uploaded" },
    { label: "=SUM(A1)", category: "Uploaded" },
    { label: "dup.png", category: "Uploaded" },
    { label: "dup.png", category: "Uploaded" },
  ];
  const advMat = advItems.map((_, r) => advItems.map((__, c) => (r === c ? 1 : 0.25)));
  const matCsv = buildSimilarityMatrixCsv(advItems, advMat);
  const matLines = matCsv.trim().split("\r\n");
  assert.equal(matLines.length, 6, "Header + 5 photo rows");
  assert.equal(
    matLines[0],
    "photo,category,photo (sim),category (sim),'=SUM(A1),dup.png,dup.png (#2)",
    "Reserved & duplicate column headers must be disambiguated and formula-neutralized",
  );
  assert.equal(matLines[1], "photo,Uploaded,1,0.25,0.25,0.25,0.25");
  assert.equal(matLines[2], "category,Uploaded,0.25,1,0.25,0.25,0.25");
  assert.equal(matLines[3], "'=SUM(A1),Uploaded,0.25,0.25,1,0.25,0.25");

  const json = JSON.parse(formatExportJson({ sample: true }));
  assert.equal(json.upstreamModel, UPSTREAM_MODEL);
  assert.equal(json.onnxRepo, ONNX_REPO);
  assert.equal(json.license, "DINOv3 License");
  assert.equal(json.licenseUrl, LICENSE_URL);
});

test("model metadata constants and preset manifest are accurate and rights-verified on disk", () => {
  assert.equal(UPSTREAM_MODEL, "facebook/dinov3-vits16-pretrain-lvd1689m");
  assert.equal(ONNX_REPO, "onnx-community/dinov3-vits16-pretrain-lvd1689m-ONNX");
  assert.equal(DINOV2_UPSTREAM_MODEL, "facebook/dinov2-small");
  assert.equal(DINOV2_ONNX_REPO, "Xenova/dinov2-small");
  assert.equal(TASK, "image-feature-extraction");
  assert.equal(ARCHITECTURE, "DINOv3ViTModel");
  assert.equal(MODEL_TYPE, "dinov3_vit");
  assert.equal(DINOV2_ARCHITECTURE, "Dinov2Model");
  assert.equal(LICENSE_NAME, "DINOv3 License");
  assert.doesNotMatch(LICENSE_NAME, /apache|mit/i);
  assert.equal(HIDDEN_SIZE, 384);
  assert.equal(NUM_LAYERS, 12);
  assert.equal(NUM_HEADS, 6);
  assert.equal(PATCH_SIZE, 16);
  assert.equal(IMAGE_SIZE, 224);
  assert.equal(GRID_SIZE, 14);
  assert.equal(NUM_PATCHES, 196);
  assert.equal(NUM_REGISTERS, 4);
  assert.equal(TOTAL_TOKENS, 201);
  assert.equal(WASM_SIZE_MB, 21.94);
  assert.equal(WEBGPU_SIZE_MB, 14.83);
  assert.equal(FP32_SIZE_MB, 86.49);
  assert.equal(DINOV2_GRID_SIZE, 16);
  assert.equal(DINOV2_NUM_PATCHES, 256);
  assert.equal(DINOV2_NUM_REGISTERS, 0);
  assert.equal(DINOV2_TOTAL_TOKENS, 257);
  assert.equal(DINOV2_WASM_DTYPE, "q8");
  assert.equal(DINOV2_WASM_SIZE_MB, 24.45);

  assert.ok(PRESET_IMAGES.length >= 10);
  for (const p of PRESET_IMAGES) {
    assert.match(p.repoPath, /^media\/assets\/[a-z0-9-]+\.jpg$/);
    assert.equal(fs.existsSync(path.join(ROOT, p.repoPath)), true, `Missing verified asset: ${p.repoPath}`);
  }
  assert.ok(CORRESPONDENCE_PAIRS.length >= 4);
  assert.ok(MULTIMODEL_PAIRS.length >= 4);
});

// ── Fake worker helper for FIFO + lifecycle tests ────────────────────────────

function createFakeWorker() {
  const listeners = new Map();
  const posted = [];
  let terminated = false;
  return {
    posted,
    get terminated() { return terminated; },
    addEventListener(type, fn) {
      if (!listeners.has(type)) listeners.set(type, []);
      listeners.get(type).push(fn);
    },
    postMessage(msg, transfer) {
      posted.push({ msg, transfer });
    },
    terminate() {
      terminated = true;
    },
    emit(type, payload) {
      for (const fn of listeners.get(type) || []) fn(payload);
    },
  };
}

test("DinoV3Engine enforces FIFO serialization, buffer cloning, coalesced load(), error teardown, and immediate-reject dispose()", async () => {
  const spawned = [];
  const engine = new DinoV3Engine({
    workerFactory: () => {
      const w = createFakeWorker();
      spawned.push(w);
      return w;
    },
  });

  // Coalesced concurrent load()
  const l1 = engine.load(null, { backend: "auto" });
  const l2 = engine.load(null, { backend: "auto" });
  assert.equal(spawned.length, 1);
  assert.equal(spawned[0].posted.filter((x) => x.msg.type === "load").length, 1);

  // Load-phase worker error (id: null) tears down worker so Retry spawns a clean worker
  spawned[0].emit("message", { data: { type: "error", id: null, message: "ONNX sidecar 404" } });
  await assert.rejects(l1, /ONNX sidecar 404/);
  await assert.rejects(l2, /ONNX sidecar 404/);
  assert.equal(spawned[0].terminated, true);
  assert.equal(engine.worker, null);

  // Retry spawns worker #2 and resolves cleanly
  const retryP = engine.load(null, { backend: "auto" });
  assert.equal(spawned.length, 2);
  spawned[1].emit("message", {
    data: { type: "ready", device: "wasm", dtype: "q8", dtypeLabel: "q8 (WASM)", sizeMB: 21.94 },
  });
  const info = await retryP;
  assert.equal(info.device, "wasm");
  assert.equal(info.dtype, "q8");

  // Stale old worker event is ignored
  spawned[0].emit("error", { message: "stale worker crash" });
  assert.equal(engine.ready, true);
  assert.equal(engine.worker, spawned[1]);

  // FIFO outbound queue + caller buffer cloning (never detaches caller's ArrayBuffer)
  const callerRgb = new Uint8ClampedArray([255, 0, 0, 0, 255, 0]);
  const e1 = engine.extract({ rgb: callerRgb, width: 2, height: 1, includePatches: true });
  const e2 = engine.extract({ rgb: callerRgb, width: 2, height: 1, includePatches: false });

  const sent1 = spawned[1].posted.filter((x) => x.msg.type === "extract");
  assert.equal(sent1.length, 1, "Only 1 in-flight op allowed until resolved");
  assert.notEqual(sent1[0].msg.rgb.buffer, callerRgb.buffer, "Outbound transfer buffer must be cloned");

  spawned[1].emit("message", {
    data: { type: "features", id: sent1[0].msg.id, dims: [1, 201, 384], ms: 210 },
  });
  const r1 = await e1;
  assert.deepEqual(r1.dims, [1, 201, 384]);

  const sent2 = spawned[1].posted.filter((x) => x.msg.type === "extract");
  assert.equal(sent2.length, 2, "Second queued extract pumps automatically after first resolves");

  // Backend switching marks engine not-ready synchronously
  const switchP = engine.load(null, { backend: "webgpu" });
  assert.equal(engine.ready, false);
  await assert.rejects(engine.extract({ rgb: callerRgb, width: 2, height: 1 }), /not initialised/);
  spawned[1].emit("message", {
    data: { type: "ready", device: "webgpu", dtype: "q4", dtypeLabel: "q4 (WebGPU)", sizeMB: 14.83 },
  });
  const sw = await switchP;
  assert.equal(sw.device, "webgpu");

  // Enqueue e3 behind in-flight e2, then dispose() -> BOTH reject immediately + terminate!
  const e3 = engine.extract({ rgb: callerRgb, width: 2, height: 1 });
  engine.dispose("Manual release");
  await assert.rejects(e2, /Manual release/);
  await assert.rejects(e3, /Manual release/);
  assert.equal(spawned[1].terminated, true);
  assert.equal(engine.worker, null);

  // Worker messageerror during load tears down cleanly
  const l3 = engine.load(null, { backend: "wasm" });
  assert.equal(spawned.length, 3);
  spawned[2].emit("messageerror", {});
  await assert.rejects(l3, /unreadable message/);
  assert.equal(spawned[2].terminated, true);

  // Concurrent DIFFERENT-backend load() supersedes earlier waiter & ignores stale ready with old loadId
  const slowWasm = engine.load(null, { backend: "wasm" });
  assert.equal(spawned.length, 4);
  const firstLoadMsg = spawned[3].posted.find((x) => x.msg.type === "load");
  const fastGpu = engine.load(null, { backend: "webgpu" });
  await assert.rejects(slowWasm, /superseded/i);
  const secondLoadMsg = spawned[3].posted.filter((x) => x.msg.type === "load")[1];
  assert.notEqual(firstLoadMsg.msg.loadId, secondLoadMsg.msg.loadId);

  // Stale ready for old loadId must be IGNORED (must not resolve fastGpu with wasm!)
  spawned[3].emit("message", {
    data: { type: "ready", device: "wasm", dtype: "q8", loadId: firstLoadMsg.msg.loadId },
  });
  assert.equal(engine.ready, false, "Stale ready from superseded loadId must be ignored");

  // Matching ready for new loadId resolves fastGpu with webgpu
  spawned[3].emit("message", {
    data: { type: "ready", device: "webgpu", dtype: "q4", loadId: secondLoadMsg.msg.loadId },
  });
  const gpuRes = await fastGpu;
  assert.equal(gpuRes.device, "webgpu");
  assert.equal(engine.ready, true);

  // Failed backend switch (e.g. WebGPU unavailable on CPU) followed by switch back to WASM recovers cleanly
  const failGpu = engine.load(null, { backend: "webgpu" }); // already webgpu -> immediate; test wasm -> failed webgpu -> wasm
  await failGpu;
  const toWasm = engine.load(null, { backend: "wasm" });
  const wasmLoadMsg = spawned[3].posted.filter((x) => x.msg.type === "load").at(-1);
  spawned[3].emit("message", {
    data: { type: "ready", device: "wasm", dtype: "q8", loadId: wasmLoadMsg.msg.loadId },
  });
  await toWasm;
  const badGpu = engine.load(null, { backend: "webgpu" });
  spawned[3].emit("message", {
    data: { type: "error", id: null, message: "WebGPU q4 requested, but No WebGPU adapter returned." },
  });
  await assert.rejects(badGpu, /No WebGPU adapter/);
  assert.equal(engine.ready, false);
  assert.equal(engine.worker, null);

  // Recovery switch back to WASM spawns a fresh worker (#5) and succeeds cleanly
  const recoverWasm = engine.load(null, { backend: "wasm" });
  assert.equal(spawned.length, 5);
  const recLoadMsg = spawned[4].posted.find((x) => x.msg.type === "load");
  spawned[4].emit("message", {
    data: { type: "ready", device: "wasm", dtype: "q8", sizeMB: 21.94, loadId: recLoadMsg.msg.loadId },
  });
  const recInfo = await recoverWasm;
  assert.equal(recInfo.device, "wasm");
  assert.equal(engine.ready, true);
});

test("DinoV2Engine enforces FIFO serialization, coalesced load(), error recovery, and immediate-reject dispose()", async () => {
  const spawned = [];
  const v2 = new DinoV2Engine({
    workerFactory: () => {
      const w = createFakeWorker();
      spawned.push(w);
      return w;
    },
  });

  const a = v2.load();
  const b = v2.load();
  assert.equal(spawned.length, 1);
  assert.equal(spawned[0].posted.filter((x) => x.msg.type === "load").length, 1);

  spawned[0].emit("error", { message: "DINOv2 init boom" });
  await assert.rejects(a, /DINOv2 init boom/);
  await assert.rejects(b, /DINOv2 init boom/);
  assert.equal(spawned[0].terminated, true);

  const retry = v2.load();
  assert.equal(spawned.length, 2);
  spawned[1].emit("message", { data: { type: "ready", device: "wasm", dtype: "q8", sizeMB: 24.45 } });
  const info = await retry;
  assert.equal(info.dtype, "q8");

  const rgb = new Uint8ClampedArray([10, 20, 30]);
  const f1 = v2.extract({ rgb, width: 1, height: 1 });
  const f2 = v2.extract({ rgb, width: 1, height: 1 });
  assert.equal(spawned[1].posted.filter((x) => x.msg.type === "extract").length, 1);

  spawned[1].emit("message", {
    data: { type: "features", id: spawned[1].posted[1].msg.id, dims: [1, 257, 384], ms: 250 },
  });
  const res1 = await f1;
  assert.deepEqual(res1.dims, [1, 257, 384]);
  assert.equal(spawned[1].posted.filter((x) => x.msg.type === "extract").length, 2);

  v2.dispose("Stage 2 released");
  await assert.rejects(f2, /Stage 2 released/);
  assert.equal(spawned[1].terminated, true);
  assert.equal(v2.ready, false);
});

test("all 5 routes and workers satisfy pin hygiene, literal repo IDs, custom license, zero .innerHTML, zero raw hex, no 3/2 canvas lock, >=44px, Show the code, and metadata schemas", () => {
  const walkFiles = (d) => {
    const out = [];
    for (const ent of fs.readdirSync(d, { withFileTypes: true })) {
      const full = path.join(d, ent.name);
      if (ent.isDirectory()) out.push(...walkFiles(full));
      else out.push(full);
    }
    return out;
  };
  const allFiles = walkFiles(MODEL_DIR);

  // Zero bundled raster images or audio files
  const mediaExt = /\.(png|jpe?g|webp|avif|gif|bmp|wav|mp3|ogg|flac|m4a|webm|opus|aac|mp4)$/i;
  assert.deepEqual(allFiles.filter((f) => mediaExt.test(f)), [], "Zero bundled raster/audio files allowed");

  // No dangling acceptance.json
  assert.equal(fs.existsSync(path.join(MODEL_DIR, "acceptance.json")), false, "Must omit acceptance.json");

  // Strict pin hygiene & zero .innerHTML across every file
  const pinRe = /@huggingface\/transformers@([0-9]+\.[0-9]+\.[0-9]+[^/ \t"'<>`\n]*)/g;
  for (const f of allFiles) {
    const src = fs.readFileSync(f, "utf8");
    assert.doesNotMatch(src, /\.innerHTML\b/, `${path.relative(ROOT, f)} must not use .innerHTML`);
    for (const m of src.matchAll(pinRe)) {
      assert.equal(m[1], "4.3.0", `Invalid transformers pin token "${m[1]}" in ${path.relative(ROOT, f)}`);
    }
  }

  // Worker lifecycle & literal quoted repo IDs at every from_pretrained call site
  const workerSrc = fs.readFileSync(path.join(MODEL_DIR, "worker.js"), "utf8");
  assert.match(workerSrc, /let opQueue = Promise\.resolve\(\)/);
  assert.match(workerSrc, /loadingPromise/);
  assert.match(workerSrc, /loadEpoch/);
  assert.match(workerSrc, /cancelledByEpoch/);
  assert.match(
    workerSrc,
    /AutoImageProcessor\.from_pretrained\(\s*"onnx-community\/dinov3-vits16-pretrain-lvd1689m-ONNX"/,
    "worker.js must pass literal repo ID to AutoImageProcessor.from_pretrained",
  );
  const v3ModelCalls = [
    ...workerSrc.matchAll(/AutoModel\.from_pretrained\(\s*"onnx-community\/dinov3-vits16-pretrain-lvd1689m-ONNX"/g),
  ];
  assert.equal(v3ModelCalls.length, 2, "worker.js must pass literal repo ID to both AutoModel.from_pretrained call sites");

  const v2WorkerSrc = fs.readFileSync(path.join(MODEL_DIR, "dinov2-worker.js"), "utf8");
  assert.match(v2WorkerSrc, /let opQueue = Promise\.resolve\(\)/);
  assert.match(v2WorkerSrc, /loadingPromise/);
  assert.match(v2WorkerSrc, /loadEpoch/);
  assert.match(v2WorkerSrc, /cancelledByEpoch/);
  assert.match(
    v2WorkerSrc,
    /AutoImageProcessor\.from_pretrained\(\s*"Xenova\/dinov2-small"/,
    "dinov2-worker.js must pass literal repo ID to AutoImageProcessor.from_pretrained",
  );
  assert.match(
    v2WorkerSrc,
    /AutoModel\.from_pretrained\(\s*"Xenova\/dinov2-small"/,
    "dinov2-worker.js must pass literal repo ID to AutoModel.from_pretrained",
  );

  // All 5 routes structural checks
  const routes = [
    { rel: "models/dinov3-vits16/index.html", canonical: "https://webai.show/models/dinov3-vits16/" },
    { rel: "models/dinov3-vits16/basics/index.html", canonical: "https://webai.show/models/dinov3-vits16/basics/" },
    { rel: "models/dinov3-vits16/practical/index.html", canonical: "https://webai.show/models/dinov3-vits16/practical/" },
    { rel: "models/dinov3-vits16/wild/index.html", canonical: "https://webai.show/models/dinov3-vits16/wild/" },
    { rel: "models/dinov3-vits16/multi-model/index.html", canonical: "https://webai.show/models/dinov3-vits16/multi-model/" },
  ];

  for (const { rel, canonical } of routes) {
    const html = fs.readFileSync(path.join(ROOT, rel), "utf8");
    assert.ok(html.includes(`rel="canonical" href="${canonical}"`), `${rel} missing canonical URL`);
    assert.match(html, /<main[\s>]/, `${rel} missing <main> landmark`);
    assert.match(html, /class="ladder-nav"/, `${rel} missing .ladder-nav`);
    assert.match(html, /createModelLoader\(/, `${rel} must use shared createModelLoader`);
    assert.match(html, /modelId:\s*"onnx-community\/dinov3-vits16-pretrain-lvd1689m-ONNX"/, `${rel} must use literal DINOv3 modelId`);
    assert.match(html, /public\/styles\.css/, `${rel} must link public/styles.css`);
    assert.match(html, /public\/image-credit\.js/, `${rel} must include public/image-credit.js once`);
    assert.equal(
      [...html.matchAll(/<script[^>]+public\/image-credit\.js/g)].length,
      1,
      `${rel} must include image-credit.js script tag exactly once`,
    );
    assert.match(html, /classList\.toggle\("err"/, `${rel} must surface errors via .status.err`);
    assert.match(html, /onDispose:/, `${rel} must wire onDispose`);
    assert.match(html, /pagehide/, `${rel} must clean up on pagehide`);
    assert.match(html, /min-block-size:\s*44px/, `${rel} must enforce >=44px tap targets`);
    assert.match(html, /DINOv3 License/, `${rel} must cite custom DINOv3 License`);
    assert.doesNotMatch(html, /aspect-ratio:\s*3\s*\/\s*2/i, `${rel} must never hardcode aspect-ratio: 3 / 2 on canvases`);
    for (const m of html.matchAll(/<style>([\s\S]*?)<\/style>/g)) {
      assert.doesNotMatch(m[1], /#[0-9a-fA-F]{3,8}\b/, `${rel} <style> must contain zero raw hex colors`);
    }
  }

  // Overview prominent custom license disclosure & backend-switch recovery / busy upload / focus guards
  const overviewHtml = fs.readFileSync(path.join(MODEL_DIR, "index.html"), "utf8");
  assert.ok(overviewHtml.includes("https://ai.meta.com/resources/models-and-libraries/dinov3-license"));
  assert.ok(overviewHtml.includes("facebook/dinov3-vits16-pretrain-lvd1689m"));
  assert.match(overviewHtml, /let loaderLoaded = false/);
  assert.match(overviewHtml, /if \(\(!modelReady && !loaderLoaded\) \|\| busy\) return;/);
  assert.match(overviewHtml, /backendSelect\.addEventListener\("change"[\s\S]*?const mySeq = \+\+runSeq;/);
  assert.match(overviewHtml, /fileInput\.disabled = busy/);
  assert.match(overviewHtml, /\.dv-upload-btn:has\(:focus-visible\)/);
  assert.match(overviewHtml, /\.dv-upload-btn:has\(:disabled\)/);

  // Worker synchronous epoch bump on different-backend load
  assert.match(workerSrc, /if \(loadingPromise && loadingBackend !== reqBackend\)\s*\{\s*loadEpoch \+= 1;\s*\}/);

  // Basics Show the code exact complete-function data-lines check + upload gating & focus CSS
  const basicsHtml = fs.readFileSync(path.join(MODEL_DIR, "basics/index.html"), "utf8");
  assert.match(basicsHtml, /lib\/show-code\.js/);
  assert.match(basicsHtml, /fileInput\.disabled = busy/);
  assert.match(basicsHtml, /\.b-upload-btn:has\(:focus-visible\)/);
  const dataLineMatches = [...basicsHtml.matchAll(/data-lines="(\d+)-(\d+)"/g)];
  assert.ok(dataLineMatches.length >= 2, "basics/index.html must expose Show the code panels with data-lines");
  const workerLines = workerSrc.split("\n");
  for (const m of dataLineMatches) {
    const start = Number(m[1]);
    const end = Number(m[2]);
    assert.match(workerLines[start - 1], /^async function (ensureLoaded|extractFeatures)\(/, `Line ${start} must start function`);
    assert.equal(workerLines[end - 1].trim(), "}", `Line ${end} must end function with '}'`);
  }

  // Practical collision-proof CSV export & upload focus CSS
  const practicalHtml = fs.readFileSync(path.join(MODEL_DIR, "practical/index.html"), "utf8");
  assert.match(practicalHtml, /buildSimilarityMatrixCsv\(items, matrix\)/);
  assert.match(practicalHtml, /\.p-upload-btn:has\(:focus-visible\)/);

  // Wild upload gating, preset ObjectURL revocation, & upload focus CSS
  const wildHtml = fs.readFileSync(path.join(MODEL_DIR, "wild/index.html"), "utf8");
  assert.match(wildHtml, /uploadA\.disabled = busy/);
  assert.match(wildHtml, /uploadB\.disabled = busy/);
  assert.match(wildHtml, /async function handleUpload\(input, side\)\s*\{\s*if \(busy\)/);
  assert.match(wildHtml, /URL\.revokeObjectURL\(uploadUrlA\)/);
  assert.match(wildHtml, /\.w-upload-btn:has\(:focus-visible\)/);

  // Multi-model dual loader, per-stage isolation, onReady !anyBusy guard, & release status else branches
  const multiHtml = fs.readFileSync(path.join(MODEL_DIR, "multi-model/index.html"), "utf8");
  assert.equal([...multiHtml.matchAll(/createModelLoader\(/g)].length, 2);
  assert.match(multiHtml, /modelId:\s*"Xenova\/dinov2-small"/);
  assert.match(multiHtml, /v3Busy/);
  assert.match(multiHtml, /v2Busy/);
  assert.match(multiHtml, /Promise\.allSettled/);
  assert.match(multiHtml, /revokePendingDownloads/);
  assert.equal([...multiHtml.matchAll(/if \(v3Ready && v2Ready && !anyBusy\(\)\)/g)].length, 2);
  assert.match(multiHtml, /Head-to-head cancelled — both stages released from memory\./);
  assert.match(multiHtml, /Stage 1 \(DINOv3\) released from memory\./);
  assert.match(multiHtml, /Stage 2 \(DINOv2\) released from memory\./);

  // Validate conformance.json and _questions.json (when present)
  const conf = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(conf), [], "conformance.json must pass validateSuite");

  const qPath = path.join(MODEL_DIR, "_questions.json");
  if (fs.existsSync(qPath)) {
    const q = JSON.parse(fs.readFileSync(qPath, "utf8"));
    assert.deepEqual(validateCritique(q), [], "_questions.json must pass validateCritique");
  }
});
