// Unit, lifecycle, and static-contract tests for models/edgetam-segmentation/
// (Meta EdgeTAM + paired Roboflow RF-DETR Nano). Browser-free, network-free.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  ARCHITECTURE,
  buildPanZoomFrames,
  computeBoundedDimensions,
  computeMaskIoU,
  computeMaskMetrics,
  escapeCsvCell,
  FAMILY,
  flattenRgbaToWhiteRgb,
  formatExportCsv,
  formatExportJson,
  FP32_SIZE_MB,
  INPUT_SIZE,
  LICENSE_NAME,
  MODEL_TYPE,
  MOTION_PRESETS,
  normalizeBoxPrompt,
  normalizePointPrompts,
  NUM_AMBIGUITY_MASKS,
  ONNX_REPO,
  pixelBoxToNormalized,
  PRESET_IMAGES,
  propagateTrackingPrompt,
  rankAmbiguityMasks,
  RFDETR_ONNX_REPO,
  RFDETR_SIZE_MB,
  selectBackendConfig,
  SLUG,
  TASK,
  UPSTREAM_MODEL,
  validateImageDimensions,
  WASM_DTYPE,
  WASM_SIZE_MB,
  WEBGPU_DTYPE,
  WEBGPU_SIZE_MB,
} from "../models/edgetam-segmentation/edgetam-core.mjs";
import {
  EdgeTamEngine,
  eventToNorm,
  RfDetrStageClient,
} from "../models/edgetam-segmentation/edgetam.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");
const MODEL_DIR = path.join(ROOT, "models/edgetam-segmentation");

test("selectBackendConfig picks WebGPU fp16 (20.59 MB) and WASM fp16+fp32 (31.08 MB) and NEVER q8", () => {
  const autoGpu = selectBackendConfig({ hasWebGPU: true, preferredBackend: "auto" });
  assert.equal(autoGpu.device, "webgpu");
  assert.equal(autoGpu.dtype, "fp16");
  assert.equal(autoGpu.sizeMB, 20.59);
  assert.equal(autoGpu.unsupported, false);

  const autoCpu = selectBackendConfig({ hasWebGPU: false, preferredBackend: "auto" });
  assert.equal(autoCpu.device, "wasm");
  assert.deepEqual(autoCpu.dtype, { vision_encoder: "fp16", prompt_encoder_mask_decoder: "fp32" });
  assert.equal(autoCpu.sizeMB, 31.08);
  assert.equal(autoCpu.unsupported, false);

  const forcedWasm = selectBackendConfig(true, "wasm");
  assert.equal(forcedWasm.device, "wasm");
  assert.deepEqual(forcedWasm.dtype, WASM_DTYPE);
  assert.equal(forcedWasm.sizeMB, WASM_SIZE_MB);

  const forcedGpuMissing = selectBackendConfig({ hasWebGPU: false, preferredBackend: "webgpu" });
  assert.equal(forcedGpuMissing.device, "webgpu");
  assert.equal(forcedGpuMissing.dtype, WEBGPU_DTYPE);
  assert.equal(forcedGpuMissing.sizeMB, WEBGPU_SIZE_MB);
  assert.equal(forcedGpuMissing.unsupported, true);
  assert.equal(forcedGpuMissing.reason, "webgpu-unavailable");

  // Ensure q8 / int8 / uint8 are never produced
  for (const cfg of [autoGpu, autoCpu, forcedWasm, forcedGpuMissing]) {
    assert.doesNotMatch(JSON.stringify(cfg.dtype), /q8|int8|uint8/i);
  }
});

test("point/box prompt clamping & pixelBoxToNormalized handle out-of-range and reversed boxes cleanly", () => {
  const pts = normalizePointPrompts([
    { x: -0.2, y: 1.5, label: 1 },
    { x: 0.4, y: 0.6, label: 0 },
    { x: NaN, y: 0.5, label: 1 },
  ]);
  assert.deepEqual(pts, [
    { x: 0, y: 1, label: 1 },
    { x: 0.4, y: 0.6, label: 0 },
  ]);

  assert.deepEqual(normalizeBoxPrompt([0.8, 0.7, 0.2, 0.1]), [0.2, 0.1, 0.8, 0.7]);
  assert.equal(normalizeBoxPrompt([0.5, 0.5, 0.501, 0.501], { minSpan: 0.01 }), null);

  const nb = pixelBoxToNormalized({ xmin: -20, ymin: 50, xmax: 520, ymax: 250 }, 500, 200);
  assert.deepEqual(nb, [0, 0.25, 1, 1]);
});

test("eventToNorm projects pointer coordinates accurately on matched, pillarboxed portrait, and letterboxed landscape canvases", () => {
  // Exact-aspect portrait canvas (300x400 CSS box matching 1200x1600 canvas)
  const exactCanvas = {
    width: 1200,
    height: 1600,
    getBoundingClientRect: () => ({ left: 100, top: 50, width: 300, height: 400 }),
  };
  const pExact = eventToNorm(exactCanvas, { clientX: 250, clientY: 250 });
  assert.ok(Math.abs(pExact.x - 0.5) < 1e-6);
  assert.ok(Math.abs(pExact.y - 0.5) < 1e-6);

  // Pillarboxed portrait canvas (1200x1600 = 0.75 aspect inside wider 600x400 box -> content is 300x400 centered at x=[150, 450])
  const pillarCanvas = {
    width: 1200,
    height: 1600,
    getBoundingClientRect: () => ({ left: 0, top: 0, width: 600, height: 400 }),
  };
  const pLeftEdge = eventToNorm(pillarCanvas, { clientX: 150, clientY: 100 });
  assert.ok(Math.abs(pLeftEdge.x - 0) < 1e-6, "Left edge of portrait content maps to 0.0, not 0.25");
  assert.ok(Math.abs(pLeftEdge.y - 0.25) < 1e-6);
  const pMidRight = eventToNorm(pillarCanvas, { clientX: 375, clientY: 300 });
  assert.ok(Math.abs(pMidRight.x - 0.75) < 1e-6);
  assert.ok(Math.abs(pMidRight.y - 0.75) < 1e-6);

  // Letterboxed landscape canvas (1600x800 = 2.0 aspect inside 400x400 box -> content is 400x200 centered at y=[100, 300])
  const letterCanvas = {
    width: 1600,
    height: 800,
    getBoundingClientRect: () => ({ left: 20, top: 10, width: 400, height: 400 }),
  };
  const pTopEdge = eventToNorm(letterCanvas, { clientX: 220, clientY: 110 });
  assert.ok(Math.abs(pTopEdge.x - 0.5) < 1e-6);
  assert.ok(Math.abs(pTopEdge.y - 0) < 1e-6);
});

test("rankAmbiguityMasks, computeMaskMetrics, and computeMaskIoU compute exact mask analytics", () => {
  // 4x4 grid with a 2x2 centered square foreground mask
  const planeA = new Uint8Array([
    0, 0, 0, 0,
    0, 1, 1, 0,
    0, 1, 1, 0,
    0, 0, 0, 0,
  ]);
  const planeB = new Uint8Array([
    0, 0, 0, 0,
    0, 1, 1, 0,
    0, 1, 0, 0,
    0, 0, 0, 0,
  ]);

  const m = computeMaskMetrics(planeA, 4, 4);
  assert.equal(m.areaPx, 4);
  assert.equal(m.totalPx, 16);
  assert.equal(m.coveragePct, 25);
  assert.equal(m.perimeterPx, 4);
  assert.deepEqual(m.bboxPx, { x1: 1, y1: 1, x2: 3, y2: 3, w: 2, h: 2 });
  assert.deepEqual(m.bboxNorm, [0.25, 0.25, 0.75, 0.75]);
  assert.ok(Math.abs(m.centroid.x - 0.5) < 1e-6);
  assert.ok(Math.abs(m.centroid.y - 0.5) < 1e-6);
  assert.ok(m.compactness > 0.7 && m.compactness <= 1);

  // Intersection = 3, Union = 4 -> IoU = 0.75
  assert.ok(Math.abs(computeMaskIoU(planeA, planeB) - 0.75) < 1e-6);
  assert.equal(computeMaskIoU(planeA, planeA), 1);

  const ranked = rankAmbiguityMasks([0.62, 0.9316, 0.31], [120, 450, 900], 100, 100);
  assert.equal(ranked.bestIndex, 1);
  assert.equal(ranked.candidates[1].isBest, true);
  assert.equal(ranked.candidates[0].scaleLabel, "Sub-part");
  assert.equal(ranked.candidates[1].scaleLabel, "Object");
  assert.equal(ranked.candidates[2].scaleLabel, "Whole");
  assert.equal(ranked.ranked[0].index, 1);
});

test("buildPanZoomFrames and propagateTrackingPrompt project object prompts accurately across camera motion", () => {
  const frames = buildPanZoomFrames(4, MOTION_PRESETS[0]);
  assert.equal(frames.length, 4);
  assert.ok(frames[3].x > frames[0].x, "Pan right should advance crop x");
  for (const f of frames) {
    assert.ok(f.x >= 0 && f.y >= 0 && f.x + f.w <= 1.0001 && f.y + f.h <= 1.0001);
  }

  // Object centered at world (0.5, 0.5) in frame 0 moves left in frame 1 when camera pans right
  const prevMetrics = {
    centroid: { x: 0.5, y: 0.5 },
    bboxNorm: [0.35, 0.35, 0.65, 0.65],
  };
  const nextPrompt = propagateTrackingPrompt(prevMetrics, frames[0], frames[1], { padRatio: 0.05 });
  assert.ok(nextPrompt.point.x < 0.5, "Camera pan right shifts stationary object left in next viewport");
  assert.equal(nextPrompt.point.label, 1);
  assert.ok(Array.isArray(nextPrompt.box) && nextPrompt.box.length === 4);
});

test("0x0 guard, white-flatten alpha compositing, formula-safe CSV, and Apache-2.0 JSON exports", () => {
  assert.equal(validateImageDimensions(0, 0).ok, false);
  assert.equal(validateImageDimensions(120, 0).ok, false);
  assert.equal(validateImageDimensions(-1, 50).ok, false);
  assert.equal(validateImageDimensions(1200, 1600).ok, true);

  const bounded = computeBoundedDimensions(2048, 1024, 1024);
  assert.deepEqual({ w: bounded.width, h: bounded.height }, { w: 1024, h: 512 });

  const rgba = new Uint8ClampedArray([
    0, 0, 0, 0,
    255, 0, 0, 128,
  ]);
  const rgb = flattenRgbaToWhiteRgb(rgba, 2, 1);
  assert.deepEqual(Array.from(rgb.slice(0, 3)), [255, 255, 255]);
  assert.equal(rgb[3], 255);
  assert.ok(rgb[4] >= 126 && rgb[4] <= 128);
  assert.ok(rgb[5] >= 126 && rgb[5] <= 128);

  // Formula-injection neutralization (/^[\t\r\n ]*[=+\-@]|^[\t\r\n]/)
  assert.equal(escapeCsvCell("=CMD()"), "'=CMD()");
  assert.equal(escapeCsvCell(" +1+2"), "' +1+2");
  assert.equal(escapeCsvCell("-10"), "'-10");
  assert.equal(escapeCsvCell("@evil"), "'@evil");
  assert.equal(escapeCsvCell("\t=SUM(A1)"), "'\t=SUM(A1)");
  assert.equal(escapeCsvCell("\n=1"), "\"'\n=1\"");
  assert.equal(escapeCsvCell('a,"b"'), '"a,""b"""');

  const csv = formatExportCsv([{ name: "=1+1", note: "safe, text" }], ["name", "note"]);
  assert.match(csv, /^name,note\r\n'=1\+1,"safe, text"\r\n$/);

  const json = JSON.parse(formatExportJson({ iou: 0.9316 }));
  assert.equal(json.model, SLUG);
  assert.equal(json.upstreamModel, UPSTREAM_MODEL);
  assert.equal(json.onnxRepo, ONNX_REPO);
  assert.equal(json.license, "Apache-2.0");
  assert.equal(json.iou, 0.9316);
});

test("model metadata constants and verified media/assets preset manifest exist on disk", () => {
  assert.equal(SLUG, "edgetam-segmentation");
  assert.equal(UPSTREAM_MODEL, "facebook/EdgeTAM");
  assert.equal(ONNX_REPO, "onnx-community/EdgeTAM-ONNX");
  assert.equal(RFDETR_ONNX_REPO, "onnx-community/rfdetr_nano-ONNX");
  assert.equal(TASK, "mask-generation");
  assert.equal(FAMILY, "edgetam");
  assert.equal(ARCHITECTURE, "EdgeTamModel");
  assert.equal(MODEL_TYPE, "edgetam");
  assert.equal(LICENSE_NAME, "Apache-2.0");
  assert.equal(INPUT_SIZE, 1024);
  assert.equal(NUM_AMBIGUITY_MASKS, 3);
  assert.equal(WEBGPU_SIZE_MB, 20.59);
  assert.equal(WASM_SIZE_MB, 31.08);
  assert.equal(FP32_SIZE_MB, 40.9);
  assert.equal(RFDETR_SIZE_MB, 28.83);

  assert.ok(PRESET_IMAGES.length >= 8);
  for (const p of PRESET_IMAGES) {
    assert.match(p.repoPath, /^media\/assets\/[a-z0-9-]+\.jpg$/);
    assert.equal(fs.existsSync(path.join(ROOT, p.repoPath)), true, `Missing asset: ${p.repoPath}`);
    assert.equal(p.refinementSteps.length, 3);
  }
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

test("EdgeTamEngine enforces FIFO embed/segment, buffer cloning, coalesced load(), loadId correlation, WebGPU->Auto recovery, and immediate-reject dispose()", async () => {
  const spawned = [];
  const engine = new EdgeTamEngine({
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

  // Load-phase error tears down worker so Retry spawns a clean worker
  spawned[0].emit("message", { data: { type: "error", id: null, message: "EdgeTAM ONNX 502" } });
  await assert.rejects(l1, /EdgeTAM ONNX 502/);
  await assert.rejects(l2, /EdgeTAM ONNX 502/);
  assert.equal(spawned[0].terminated, true);
  assert.equal(engine.worker, null);

  // Retry spawns worker #2 and resolves cleanly
  const retryP = engine.load(null, { backend: "auto" });
  assert.equal(spawned.length, 2);
  spawned[1].emit("message", {
    data: { type: "ready", device: "wasm", dtype: WASM_DTYPE, sizeMB: WASM_SIZE_MB },
  });
  const info = await retryP;
  assert.equal(info.device, "wasm");
  assert.equal(info.sizeMB, 31.08);

  // Stale error from terminated worker #1 is ignored
  spawned[0].emit("error", { message: "stale crash" });
  assert.equal(engine.ready, true);
  assert.equal(engine.worker, spawned[1]);

  // FIFO outbound queue (embed followed by segment) + RGB buffer cloning
  const callerRgb = new Uint8ClampedArray([10, 20, 30, 40, 50, 60]);
  const embP = engine.embed({ imageKey: "cat", rgb: callerRgb, width: 2, height: 1 });
  const segP = engine.segment({ points: [{ x: 0.5, y: 0.5, label: 1 }] });

  const ops1 = spawned[1].posted.filter((x) => x.msg.type === "embed" || x.msg.type === "segment");
  assert.equal(ops1.length, 1, "Only 1 in-flight op allowed until resolved");
  assert.equal(ops1[0].msg.type, "embed");
  assert.notEqual(ops1[0].msg.rgb.buffer, callerRgb.buffer, "RGB buffer must be cloned before transfer");

  spawned[1].emit("message", {
    data: { type: "embedded", id: ops1[0].msg.id, imageKey: "cat", ms: 282, embeddingLevels: 3 },
  });
  const embRes = await embP;
  assert.equal(embRes.ms, 282);

  const ops2 = spawned[1].posted.filter((x) => x.msg.type === "embed" || x.msg.type === "segment");
  assert.equal(ops2.length, 2, "Queued segment pumps automatically after embed resolves");
  assert.equal(ops2[1].msg.type, "segment");

  spawned[1].emit("message", {
    data: {
      type: "result",
      id: ops2[1].msg.id,
      width: 2,
      height: 1,
      masks: [new Uint8Array([1, 0])],
      overlays: [],
      areas: [1],
      scores: [0.9316],
      bestIndex: 0,
      ms: 145,
    },
  });
  const segRes = await segP;
  assert.equal(segRes.ms, 145);
  assert.equal(segRes.scores[0], 0.9316);

  // CPU-only WebGPU switch failure -> recovers cleanly on switch back to Auto/WASM!
  const badGpu = engine.load(null, { backend: "webgpu" });
  assert.equal(engine.ready, false);
  spawned[1].emit("message", {
    data: { type: "error", id: null, message: "WebGPU fp16 requested, but No WebGPU adapter returned." },
  });
  await assert.rejects(badGpu, /No WebGPU adapter/);
  assert.equal(engine.worker, null);

  const recAuto = engine.load(null, { backend: "auto" });
  assert.equal(spawned.length, 3);
  const recLoadMsg = spawned[2].posted.find((x) => x.msg.type === "load");
  spawned[2].emit("message", {
    data: { type: "ready", device: "wasm", dtype: WASM_DTYPE, sizeMB: WASM_SIZE_MB, loadId: recLoadMsg.msg.loadId },
  });
  const recInfo = await recAuto;
  assert.equal(recInfo.device, "wasm");

  // Superseding different-backend load ignores stale loadId ready
  const slowWasm = engine.load(null, { backend: "wasm" }); // already wasm -> resolves immediately
  await slowWasm;
  const toGpu = engine.load(null, { backend: "webgpu" });
  const firstId = spawned[2].posted.filter((x) => x.msg.type === "load").at(-1).msg.loadId;
  const toAuto = engine.load(null, { backend: "auto" });
  await assert.rejects(toGpu, /superseded/i);
  const secondId = spawned[2].posted.filter((x) => x.msg.type === "load").at(-1).msg.loadId;
  assert.notEqual(firstId, secondId);

  // Stale load-phase error from superseded loadId must ALSO be ignored (must not tear down active load!)
  spawned[2].emit("message", {
    data: { type: "error", id: null, loadId: firstId, message: "stale superseded error" },
  });
  assert.equal(spawned[2].terminated, false, "Stale error from superseded loadId must not terminate worker");
  assert.equal(engine.worker, spawned[2]);

  spawned[2].emit("message", { data: { type: "ready", device: "webgpu", loadId: firstId } });
  assert.equal(engine.ready, false, "Stale ready from superseded loadId must be ignored");
  spawned[2].emit("message", { data: { type: "ready", device: "wasm", loadId: secondId } });
  await toAuto;
  assert.equal(engine.ready, true);

  // Enqueue two ops, then dispose() -> BOTH reject immediately + terminate!
  const q1 = engine.embed({ imageKey: "a", rgb: callerRgb, width: 2, height: 1 });
  const q2 = engine.segment({ points: [{ x: 0.5, y: 0.5, label: 1 }] });
  engine.dispose("Manual release");
  await assert.rejects(q1, /Manual release/);
  await assert.rejects(q2, /Manual release/);
  assert.equal(spawned[2].terminated, true);
  assert.equal(engine.worker, null);

  // messageerror during load tears down cleanly
  const l3 = engine.load(null, { backend: "wasm" });
  spawned[3].emit("messageerror", {});
  await assert.rejects(l3, /unreadable message/);
  assert.equal(spawned[3].terminated, true);
});

test("RfDetrStageClient enforces FIFO serialization, coalesced load(), box clamping, and immediate-reject dispose()", async () => {
  const spawned = [];
  const client = new RfDetrStageClient({
    workerFactory: () => {
      const w = createFakeWorker();
      spawned.push(w);
      return w;
    },
  });

  const a = client.load();
  const b = client.load();
  assert.equal(spawned.length, 1);
  assert.equal(spawned[0].posted.filter((x) => x.msg.type === "load").length, 1);

  spawned[0].emit("error", { message: "RF-DETR init error" });
  await assert.rejects(a, /RF-DETR init error/);
  await assert.rejects(b, /RF-DETR init error/);
  assert.equal(spawned[0].terminated, true);

  const retry = client.load();
  assert.equal(spawned.length, 2);
  spawned[1].emit("message", { data: { type: "ready", device: "wasm", dtype: "q8" } });
  const info = await retry;
  assert.equal(info.dtype, "q8");

  const d1 = client.detect("data:image/jpeg;base64,abc", { threshold: 0.2, width: 400, height: 200 });
  const d2 = client.detect("data:image/jpeg;base64,def", { threshold: 0.2, width: 400, height: 200 });
  assert.equal(spawned[1].posted.filter((x) => x.msg.type === "detect").length, 1);

  const detId = spawned[1].posted.find((x) => x.msg.type === "detect").msg.id;
  spawned[1].emit("message", {
    data: {
      type: "result",
      id: detId,
      ms: 190,
      detections: [
        { label: "cat", score: 0.94, box: { xmin: -10, ymin: 20, xmax: 420, ymax: 180 } },
      ],
    },
  });
  const res1 = await d1;
  assert.equal(res1.detections.length, 1);
  assert.deepEqual(res1.detections[0].normBox, [0, 0.1, 1, 0.9]);
  assert.equal(spawned[1].posted.filter((x) => x.msg.type === "detect").length, 2);

  client.dispose("Stage 1 released");
  await assert.rejects(d2, /Stage 1 released/);
  assert.equal(spawned[1].terminated, true);
  assert.equal(client.ready, false);
});

test("all 5 routes and worker satisfy strict 4.3.0 pin hygiene, literal repo IDs, zero .innerHTML, zero raw hex, no 3/2 canvas lock, >=44px, Show the code, snapshot PNG, and schemas", () => {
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

  // Zero bundled raster/audio files & no acceptance.json
  const mediaExt = /\.(png|jpe?g|webp|avif|gif|bmp|wav|mp3|ogg|flac|m4a|webm|opus|aac|mp4)$/i;
  assert.deepEqual(allFiles.filter((f) => mediaExt.test(f)), [], "Zero bundled raster/audio files allowed");
  assert.equal(fs.existsSync(path.join(MODEL_DIR, "acceptance.json")), false, "Must omit acceptance.json");

  // Strict pin hygiene (ZERO trailing punctuation & ZERO non-semver @huggingface/transformers@ markers!)
  const anyTjsAtRe = /@huggingface\/transformers@([^\s"'<>`]*)/g;
  for (const f of allFiles) {
    const src = fs.readFileSync(f, "utf8");
    assert.doesNotMatch(src, /\.innerHTML\b/, `${path.relative(ROOT, f)} must not use .innerHTML`);
    for (const m of src.matchAll(anyTjsAtRe)) {
      assert.equal(
        m[1],
        "4.3.0",
        `Invalid transformers pin token "${m[1]}" in ${path.relative(ROOT, f)} — must be exact "4.3.0" with zero trailing punctuation`,
      );
    }
  }

  // Worker lifecycle & literal quoted repo IDs at every from_pretrained call site
  const workerSrc = fs.readFileSync(path.join(MODEL_DIR, "worker.js"), "utf8");
  assert.match(workerSrc, /let opQueue = Promise\.resolve\(\)/);
  assert.match(workerSrc, /loadingPromise/);
  assert.match(workerSrc, /loadEpoch/);
  assert.match(workerSrc, /disposeEpoch/);
  assert.match(workerSrc, /cancelledByEpoch/);
  assert.match(
    workerSrc,
    /ProcessorClass\.from_pretrained\(\s*"onnx-community\/EdgeTAM-ONNX"/,
    "worker.js must pass literal repo ID to ProcessorClass.from_pretrained",
  );
  const modelCalls = [
    ...workerSrc.matchAll(/ModelClass\.from_pretrained\(\s*"onnx-community\/EdgeTAM-ONNX"/g),
  ];
  assert.equal(modelCalls.length, 2, "worker.js must pass literal repo ID to both ModelClass.from_pretrained call sites");
  assert.match(workerSrc, /if \(loadingPromise && loadingBackend !== reqBackend\)\s*\{\s*loadEpoch \+= 1;\s*\}/);
  assert.match(workerSrc, /loadId:\s*data\.loadId \?\? null/);

  // All 5 routes structural checks
  const routes = [
    { rel: "models/edgetam-segmentation/index.html", canonical: "https://webai.show/models/edgetam-segmentation/" },
    { rel: "models/edgetam-segmentation/basics/index.html", canonical: "https://webai.show/models/edgetam-segmentation/basics/" },
    { rel: "models/edgetam-segmentation/practical/index.html", canonical: "https://webai.show/models/edgetam-segmentation/practical/" },
    { rel: "models/edgetam-segmentation/wild/index.html", canonical: "https://webai.show/models/edgetam-segmentation/wild/" },
    { rel: "models/edgetam-segmentation/multi-model/index.html", canonical: "https://webai.show/models/edgetam-segmentation/multi-model/" },
  ];

  for (const { rel, canonical } of routes) {
    const html = fs.readFileSync(path.join(ROOT, rel), "utf8");
    assert.ok(html.includes(`rel="canonical" href="${canonical}"`), `${rel} missing canonical URL`);
    assert.match(html, /<nav class="crumbs"/, `${rel} must use shared .crumbs breadcrumb class`);
    assert.match(html, /<main[\s>]/, `${rel} missing <main> landmark`);
    assert.match(html, /class="ladder-nav"/, `${rel} missing .ladder-nav`);
    assert.match(html, /createModelLoader\(/, `${rel} must use shared createModelLoader`);
    assert.match(html, /modelId:\s*"onnx-community\/EdgeTAM-ONNX"/, `${rel} must use literal EdgeTAM modelId`);
    assert.match(html, /public\/styles\.css/, `${rel} must link public/styles.css`);
    assert.equal(
      [...html.matchAll(/<script[^>]+public\/image-credit\.js/g)].length,
      1,
      `${rel} must include image-credit.js script tag exactly once`,
    );
    assert.match(html, /classList\.toggle\("err"/, `${rel} must surface errors via .status.err`);
    assert.match(html, /onDispose:/, `${rel} must wire onDispose`);
    assert.match(html, /pagehide/, `${rel} must clean up on pagehide`);
    assert.match(html, /let imgSeq = 0/, `${rel} must guard async image loads with monotonic imgSeq`);
    assert.match(html, /min-block-size:\s*44px/, `${rel} must enforce >=44px tap targets`);
    assert.match(html, /Apache-2\.0/, `${rel} must cite Apache-2.0 license`);
    assert.doesNotMatch(html, /aspect-ratio:\s*3\s*\/\s*2/i, `${rel} must never hardcode aspect-ratio: 3 / 2`);
    assert.doesNotMatch(html, /canvas\s*\{[^}]*object-fit:\s*contain/i, `${rel} must not letterbox interactive canvases via object-fit: contain`);
    assert.match(html, /fileInput\.disabled = (?:busy|anyBusy\(\))/, `${rel} must disable fileInput while busy`);
    for (const m of html.matchAll(/<style>([\s\S]*?)<\/style>/g)) {
      assert.doesNotMatch(m[1], /#[0-9a-fA-F]{3,8}\b/, `${rel} <style> must contain zero raw hex colors`);
    }
  }

  // Overview backend recovery, >=44px kb button width, & focus CSS
  const overviewHtml = fs.readFileSync(path.join(MODEL_DIR, "index.html"), "utf8");
  assert.ok(overviewHtml.includes("facebook/EdgeTAM"));
  assert.match(overviewHtml, /let loaderLoaded = false/);
  assert.match(overviewHtml, /if \(\(!modelReady && !loaderLoaded\) \|\| busy\) return;/);
  assert.match(overviewHtml, /backendSelect\.addEventListener\("change"[\s\S]*?const mySeq = \+\+runSeq;/);
  assert.match(overviewHtml, /\.et-kb-pad button\s*\{[^}]*min-inline-size:\s*44px/);
  assert.match(overviewHtml, /\.et-upload-btn:has\(:focus-visible\)/);
  assert.match(overviewHtml, /\.et-upload-btn:has\(:disabled\)/);

  // Verify ALL Show the code data-lines across Overview, Basics, Wild match exact complete function boundaries!
  const workerLines = workerSrc.split("\n");
  const coreLines = fs.readFileSync(path.join(MODEL_DIR, "edgetam-core.mjs"), "utf8").split("\n");
  for (const rel of [
    "models/edgetam-segmentation/index.html",
    "models/edgetam-segmentation/basics/index.html",
    "models/edgetam-segmentation/wild/index.html",
  ]) {
    const html = fs.readFileSync(path.join(ROOT, rel), "utf8");
    const matches = [...html.matchAll(/data-src="([^"]+)"\s+data-lines="(\d+)-(\d+)"/g)];
    assert.ok(matches.length >= 1, `${rel} must include Show the code panels`);
    for (const m of matches) {
      const targetFile = m[1];
      const start = Number(m[2]);
      const end = Number(m[3]);
      const lines = targetFile.endsWith("worker.js") ? workerLines : coreLines;
      assert.match(
        lines[start - 1],
        /^(?:export\s+)?(?:async\s+)?function\s+\w+\(/,
        `${rel} ${targetFile} line ${start} must start a function`,
      );
      assert.equal(lines[end - 1].trim(), "}", `${rel} ${targetFile} line ${end} must end with '}'`);
    }
  }

  // Practical snapshot-safe PNG export & pointercancel cleanup checks
  const practicalHtml = fs.readFileSync(path.join(MODEL_DIR, "practical/index.html"), "utf8");
  assert.match(
    practicalHtml,
    /const snapSeq = runSeq;[\s\S]*?const snapKey = currentImageKey;[\s\S]*?const snapDisplayLabel = currentLabel;[\s\S]*?await canvasToPngBlob\(outputCanvas\)/,
  );
  assert.match(practicalHtml, /if \(snapSeq !== runSeq \|\| snapKey !== currentImageKey\) return;/);
  assert.match(practicalHtml, /promptCanvas\.addEventListener\("pointercancel"/);
  assert.match(practicalHtml, /\.p-upload-btn:has\(:focus-visible\)/);

  // Multi-model dual loader, decoupled stages, Promise.allSettled, >=44px row btn width, snapshot PNG export
  const multiHtml = fs.readFileSync(path.join(MODEL_DIR, "multi-model/index.html"), "utf8");
  assert.equal([...multiHtml.matchAll(/createModelLoader\(/g)].length, 2);
  assert.match(multiHtml, /modelId:\s*"onnx-community\/rfdetr_nano-ONNX"/);
  assert.match(multiHtml, /detBusy/);
  assert.match(multiHtml, /segBusy/);
  assert.match(multiHtml, /Promise\.allSettled/);
  assert.match(multiHtml, /revokePendingDownloads/);
  assert.equal([...multiHtml.matchAll(/if \(detReady && segReady && !anyBusy\(\)\)/g)].length, 2);
  assert.match(multiHtml, /\.mm-row-btn\s*\{[^}]*min-inline-size:\s*44px/);
  assert.match(multiHtml, /const snapKey = currentImageKey;[\s\S]*?await canvasToPngBlob\(stageCanvas\)/);
  assert.match(multiHtml, /\.mm-upload-btn:has\(:focus-visible\)/);

  // Validate conformance.json and _questions.json (when present)
  const conf = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(conf), [], "conformance.json must pass validateSuite");

  const qPath = path.join(MODEL_DIR, "_questions.json");
  if (fs.existsSync(qPath)) {
    const q = JSON.parse(fs.readFileSync(qPath, "utf8"));
    assert.deepEqual(validateCritique(q), [], "_questions.json must pass validateCritique");
    for (const fg of q.followUpGoals || []) {
      assert.equal(typeof fg.goal, "string");
      assert.ok(
        ["additive-demo", "targeted-fix"].includes(fg.kind),
        `Invalid followUpGoals kind "${fg.kind}"`,
      );
      assert.ok(
        ["low", "medium", "high"].includes(fg.priority),
        `Invalid followUpGoals priority "${fg.priority}"`,
      );
    }
  }
});
