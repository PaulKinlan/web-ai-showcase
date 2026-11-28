// Comprehensive unit, lifecycle, and static-invariant tests for the
// models/face-image-quality/ 5-route ladder (Overview + Basics + Practical + Wild + Multi-model).
// Browser-free, network-free.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  applyDegradationPipeline,
  applyDeterministicNoise,
  applyExposureAndContrast,
  applyMotionBlur,
  applySeparableBoxBlur,
  ARCHIVAL_SAMPLES,
  centerSquareCropRect,
  checkMonotonicDrop,
  clampCropRect,
  compareFullFrameVsFaceCrop,
  computeCropSignalStats,
  DEFAULT_DETECTOR_THRESHOLD,
  DEFAULT_GATE_THRESHOLD,
  DETECTOR_DISPLAY_ID,
  DETECTOR_LICENSE,
  DETECTOR_MODEL_ID,
  DETECTOR_RUNTIME,
  DETECTOR_SIZE_MB,
  DEVICE,
  DTYPE,
  escapeCsvCell,
  EXACT_SIZE_MB,
  filterFaceDetections,
  flattenRgbaOnWhite,
  formatBurstAuditCsv,
  formatBurstAuditJson,
  formatPipelineCsv,
  formatPipelineJson,
  gradeQualityScore,
  INPUT_SIZE,
  LICENSE,
  mediapipeBoxToCropRect,
  MODEL_ID,
  MODEL_NAME,
  ORT_VERSION,
  packRgbaToChwFloat32,
  PORTRAIT_SAMPLES,
  rankBurstShots,
  RUNTIME,
  sampleRelativeUrl,
  SCENE_SAMPLES,
  SCORE_DISPLAY_SCALE,
  scoreToBarPercent,
  SIZE_MB,
  TASK,
  validateImageDimensions,
} from "../models/face-image-quality/iqa-core.mjs";

import {
  FaceDetectorClient,
  IN,
  IQA_CSS,
  IqaEngine,
  loadImageElement,
  loadUploadedImage,
} from "../models/face-image-quality/iqa.js";

import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");

test("model metadata and curated portrait/archival/scene presets align with image-provenance/ledger.json", () => {
  assert.equal(MODEL_ID, "opencv/face_image_quality_assessment_ediffiqa");
  assert.equal(MODEL_NAME, "eDifFIQA(T)");
  assert.equal(TASK, "face-image-quality");
  assert.equal(RUNTIME, "onnxruntime-web");
  assert.equal(ORT_VERSION, "1.21.0");
  assert.equal(DTYPE, "fp32");
  assert.equal(DEVICE, "wasm");
  assert.equal(SIZE_MB, 7);
  assert.equal(EXACT_SIZE_MB, 7.3);
  assert.equal(LICENSE, "Apache-2.0");
  assert.equal(INPUT_SIZE, 112);
  assert.equal(IN, 112);
  assert.equal(SCORE_DISPLAY_SCALE, 0.5);
  assert.equal(DEFAULT_GATE_THRESHOLD, 0.3);

  assert.equal(DETECTOR_DISPLAY_ID, "mediapipe/face-detector");
  assert.equal(DETECTOR_RUNTIME, "mediapipe");
  assert.equal(DETECTOR_SIZE_MB, 0.23);
  assert.equal(DETECTOR_LICENSE, "Apache-2.0");
  assert.equal(DEFAULT_DETECTOR_THRESHOLD, 0.45);
  assert.match(DETECTOR_MODEL_ID, /blaze_face_short_range\.tflite$/);

  assert.ok(PORTRAIT_SAMPLES.length >= 6);
  assert.ok(ARCHIVAL_SAMPLES.length >= 2);
  assert.ok(SCENE_SAMPLES.length >= 5);

  const ledger = JSON.parse(fs.readFileSync(path.join(ROOT, "image-provenance/ledger.json"), "utf8"));
  for (const s of [...PORTRAIT_SAMPLES, ...ARCHIVAL_SAMPLES, ...SCENE_SAMPLES]) {
    assert.ok(s.repoPath.startsWith("media/assets/"), `preset must strictly reference media/assets/: ${s.repoPath}`);
    assert.ok(fs.existsSync(path.join(ROOT, s.repoPath)), `missing sample on disk: ${s.repoPath}`);
    assert.ok(
      ledger.entries.some((e) => e.paths.includes(s.repoPath) && e.provenance?.kind === "licensed"),
      `${s.repoPath} must map to a licensed entry in image-provenance/ledger.json`,
    );
  }

  assert.equal(sampleRelativeUrl(PORTRAIT_SAMPLES[0], 0), "../../media/assets/face-young-woman.jpg");
  assert.equal(sampleRelativeUrl(PORTRAIT_SAMPLES[0], 1), "../../../media/assets/face-young-woman.jpg");
});

test("gradeQualityScore, scoreToBarPercent, validateImageDimensions, and flattenRgbaOnWhite behave cleanly", () => {
  const studio = gradeQualityScore(0.41, { gateThreshold: 0.3 });
  assert.equal(studio.tier, "studio-ready");
  assert.equal(studio.label, "Studio Ready");
  assert.equal(studio.tone, "good");
  assert.equal(studio.passesGate, true);

  const usable = gradeQualityScore(0.31, { gateThreshold: 0.3 });
  assert.equal(usable.tier, "usable");
  assert.equal(usable.label, "Usable");
  assert.equal(usable.passesGate, true);

  const borderline = gradeQualityScore(0.22, { gateThreshold: 0.3 });
  assert.equal(borderline.tier, "borderline");
  assert.equal(borderline.label, "Borderline");
  assert.equal(borderline.tone, "warn");
  assert.equal(borderline.passesGate, false);

  const reject = gradeQualityScore(0.11, { gateThreshold: 0.3 });
  assert.equal(reject.tier, "reject");
  assert.equal(reject.label, "Reject — Re-capture");
  assert.equal(reject.tone, "bad");
  assert.equal(reject.passesGate, false);

  // NaN / negative safe handling
  assert.equal(gradeQualityScore(NaN).tier, "reject");
  assert.equal(gradeQualityScore(-2).score, 0);
  assert.equal(scoreToBarPercent(0.25), 50);
  assert.equal(scoreToBarPercent(2.0), 100);
  assert.equal(scoreToBarPercent(-1), 2);

  // 0x0 guard
  assert.deepEqual(validateImageDimensions(640, 480), { width: 640, height: 480 });
  assert.throws(() => validateImageDimensions(0, 100), /zero or invalid/i);
  assert.throws(() => validateImageDimensions(100, 0), /zero or invalid/i);
  assert.throws(() => validateImageDimensions(NaN, 100), /zero or invalid/i);

  // Transparent pixel compositing over opaque white
  const alphaRgba = new Uint8ClampedArray([
    0, 0, 0, 0, // fully transparent black -> pure white (255,255,255,255)
    0, 0, 0, 128, // ~50% opaque black -> ~127 grey
    100, 150, 200, 255, // opaque pixel preserved
  ]);
  const flat = flattenRgbaOnWhite(alphaRgba);
  assert.deepEqual([...flat.slice(0, 4)], [255, 255, 255, 255]);
  assert.ok(flat[4] >= 126 && flat[4] <= 128);
  assert.equal(flat[7], 255);
  assert.deepEqual([...flat.slice(8, 12)], [100, 150, 200, 255]);
});

test("pure RGBA degradation transforms, tensor packing, signal stats, and monotonic curve checking work accurately", () => {
  // Build a crisp 32x32 checkerboard test pattern with high sharpness & contrast
  const W = 32;
  const H = 32;
  const sharp = new Uint8ClampedArray(W * H * 4);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const idx = (y * W + x) * 4;
      const v = ((x >> 1) + (y >> 1)) % 2 === 0 ? 220 : 40;
      sharp[idx] = v;
      sharp[idx + 1] = v;
      sharp[idx + 2] = v;
      sharp[idx + 3] = 255;
    }
  }

  const sharpStats = computeCropSignalStats(sharp, W, H);
  assert.ok(sharpStats.laplacianSharpness > 50, "checkerboard has high Laplacian focus");
  assert.ok(sharpStats.stdContrast > 0.25);

  // Separable blur reduces sharpness dramatically without mutating input
  const blurred = applySeparableBoxBlur(sharp, W, H, 3, 2);
  const blurStats = computeCropSignalStats(blurred, W, H);
  assert.ok(blurStats.laplacianSharpness < sharpStats.laplacianSharpness * 0.2);
  assert.equal(sharp[0], 220, "input buffer is never mutated");

  // Motion blur reduces sharpness
  const motioned = applyMotionBlur(sharp, W, H, 6, 0);
  assert.ok(computeCropSignalStats(motioned, W, H).laplacianSharpness < sharpStats.laplacianSharpness * 0.6);

  // Exposure shift darkens and brightens reliably
  const darkened = applyExposureAndContrast(sharp, W, H, { exposure: -0.6, contrast: 1 });
  const brightened = applyExposureAndContrast(sharp, W, H, { exposure: 0.5, contrast: 1 });
  assert.ok(computeCropSignalStats(darkened, W, H).meanLuma < sharpStats.meanLuma * 0.5);
  assert.ok(computeCropSignalStats(brightened, W, H).meanLuma > sharpStats.meanLuma * 1.4);

  // Deterministic sensor noise is reproducible for identical seed
  const n1 = applyDeterministicNoise(sharp, W, H, 35, 4242);
  const n2 = applyDeterministicNoise(sharp, W, H, 35, 4242);
  assert.deepEqual(n1, n2);
  assert.notDeepEqual(n1, sharp);

  // Composable pipeline handles legacy dark + combined params
  const combo = applyDegradationPipeline(sharp, W, H, { blur: 2, dark: 0.4, noise: 15 });
  assert.equal(combo.length, sharp.length);
  assert.ok(computeCropSignalStats(combo, W, H).meanLuma < sharpStats.meanLuma);

  // CHW float32 tensor packing matches [1, 3, size, size] RGB order
  const tiny = new Uint8ClampedArray([255, 0, 128, 255, 0, 255, 64, 255, 0, 0, 0, 255, 255, 255, 255, 255]);
  const chw = packRgbaToChwFloat32(tiny, 2);
  assert.equal(chw.length, 12);
  assert.equal(chw[0], 1); // R0
  assert.equal(chw[4], 0); // G0
  assert.equal(chw[5], 1); // G1
  assert.ok(Math.abs(chw[8] - 128 / 255) < 1e-6); // B0

  // Monotonic curve drop analysis
  const mono = checkMonotonicDrop([
    { label: "0 px", score: 0.42 },
    { label: "2 px", score: 0.29 },
    { label: "5 px", score: 0.16 },
    { label: "8 px", score: 0.09 },
  ]);
  assert.equal(mono.isMonotonicNonIncreasing, true);
  assert.equal(mono.inversionCount, 0);
  assert.ok(mono.totalDrop > 0.3);

  const nonMono = checkMonotonicDrop([
    { label: "0", score: 0.4 },
    { label: "1", score: 0.25 },
    { label: "2", score: 0.35 },
  ]);
  assert.equal(nonMono.isMonotonicNonIncreasing, false);
  assert.equal(nonMono.inversionCount, 1);
});

test("crop clamping, interactive framing, MediaPipe box conversion, burst ranking, and full-vs-crop comparison work accurately", () => {
  const c1 = clampCropRect({ x: -30, y: -20, w: 1200, h: 900 }, 1000, 800);
  assert.equal(c1.x, 0);
  assert.equal(c1.y, 0);
  assert.equal(c1.w, 1000);
  assert.equal(c1.h, 800);
  assert.equal(c1.wasClamped, true);

  const cInv = clampCropRect({ x: 200, y: 150, w: -80, h: -60 }, 500, 500);
  assert.equal(cInv.x, 120);
  assert.equal(cInv.y, 90);
  assert.equal(cInv.w, 80);
  assert.equal(cInv.h, 60);

  const framed = centerSquareCropRect(1280, 850, { zoom: 1.5, panX: 0.45, panY: -0.45 });
  assert.equal(framed.w, framed.h);
  assert.ok(framed.x >= 0 && framed.x + framed.w <= 1280);
  assert.ok(framed.y >= 0 && framed.y + framed.h <= 850);

  const mpCrop = mediapipeBoxToCropRect(
    { originX: 200, originY: 100, width: 100, height: 120 },
    1000,
    800,
    { paddingRatio: 0.2, square: true, minSize: 24 },
  );
  assert.equal(mpCrop.w, mpCrop.h);
  assert.equal(mpCrop.w, 168); // 120 * 1.4

  const filtered = filterFaceDetections(
    [
      { boundingBox: { originX: 10, originY: 10, width: 80, height: 80 }, categories: [{ score: 0.31 }], keypoints: [] },
      { boundingBox: { originX: 200, originY: 50, width: 120, height: 120 }, categories: [{ score: 0.94 }], keypoints: [{ x: 0.25, y: 0.1 }] },
      { boundingBox: { originX: 400, originY: 60, width: 110, height: 110 }, categories: [{ score: 0.82 }], keypoints: [] },
    ],
    { threshold: 0.45, width: 1000, height: 800 },
  );
  assert.equal(filtered.length, 2);
  assert.equal(filtered[0].id, "face-1");
  assert.equal(filtered[0].score, 0.94);

  const burst = rankBurstShots(
    [
      { id: "f1", name: "Blurry", score: 0.14, ms: 12 },
      { id: "f2", name: "Sharp Studio", score: 0.43, ms: 14 },
      { id: "f3", name: "Okay", score: 0.32, ms: 13 },
    ],
    { gateThreshold: 0.3 },
  );
  assert.equal(burst.bestShot.id, "f2");
  assert.equal(burst.bestShot.isBestShot, true);
  assert.equal(burst.bestShot.rank, 1);
  assert.equal(burst.passCount, 2);
  assert.equal(burst.rejectCount, 1);
  assert.equal(burst.ranked[2].passesGate, false);

  const improved = compareFullFrameVsFaceCrop(0.18, 0.41);
  assert.equal(improved.verdict, "improved");
  assert.ok(improved.delta > 0.2);

  const dropped = compareFullFrameVsFaceCrop(0.38, 0.21);
  assert.equal(dropped.verdict, "dropped");
});

test("formula-safe escapeCsvCell and CSV/JSON audit exporters neutralize spreadsheet formula injections", () => {
  // Exact formula injection regex /^[\t\r\n ]*[=+\-@]|^[\t\r\n]/
  assert.equal(escapeCsvCell("=SUM(A1)"), "'=SUM(A1)");
  assert.equal(escapeCsvCell("+123"), "'+123");
  assert.equal(escapeCsvCell("-42"), "'-42");
  assert.equal(escapeCsvCell("@evil"), "'@evil");
  assert.equal(escapeCsvCell("\t=CMD()"), "'\t=CMD()");
  assert.equal(escapeCsvCell("\nhello"), "\"'\nhello\"");
  assert.equal(escapeCsvCell("\r=1+1"), "\"'\r=1+1\"");
  assert.equal(escapeCsvCell("  =1+1,2"), "\"'  =1+1,2\"");
  assert.equal(escapeCsvCell('a,"b"\nc'), '"a,""b""\nc"');

  const frames = [
    { id: "f1", name: "=evil,shot.jpg", fileName: "=evil,shot.jpg", variant: "clean", score: 0.412, ms: 15, width: 1280, height: 850 },
    { id: "f2", name: "@dim.jpg", fileName: "@dim.jpg", variant: "dark 65%", score: 0.145, ms: 14, width: 1280, height: 850 },
  ];
  const csv = formatBurstAuditCsv(frames, { gateThreshold: 0.3 });
  const lines = csv.split("\n");
  assert.equal(lines.length, 3);
  assert.ok(lines[1].includes("\"'=evil,shot.jpg\""), "formula + comma filename escaped safely");
  assert.ok(lines[1].includes("BEST_SHOT"));
  assert.ok(lines[2].includes("'@dim.jpg"), "@ filename neutralized");

  const json = JSON.parse(formatBurstAuditJson(frames, { gateThreshold: 0.3, generatedAt: "2026-11-28T22:00:00Z" }));
  assert.equal(json.schema, "face-iqa-burst-audit-v1");
  assert.equal(json.model.id, MODEL_ID);
  assert.equal(json.summary.passCount, 1);
  assert.equal(json.summary.rejectCount, 1);
  assert.equal(json.frames[0].isBestShot, true);

  const pipeSnap = {
    sceneName: "@Group,Scene.jpg",
    width: 1280,
    height: 853,
    detectorThreshold: 0.45,
    paddingRatio: 0.2,
    gateThreshold: 0.3,
    stage1Ms: 28,
    totalStage2Ms: 42,
    fullFrame: { score: 0.19, ms: 14 },
    faceCrops: [
      {
        id: "face-1",
        index: 0,
        detectorScore: 0.96,
        cropRect: { x: 100, y: 80, w: 220, h: 220, areaPct: 4.4 },
        score: 0.42,
        passesGate: true,
        ms: 14,
      },
    ],
  };
  const pipeCsv = formatPipelineCsv(pipeSnap);
  assert.equal(pipeCsv.split("\n").length, 3);
  assert.ok(pipeCsv.includes("\"'@Group,Scene.jpg\""));
  const pipeJson = JSON.parse(formatPipelineJson(pipeSnap));
  assert.equal(pipeJson.schema, "biometric-two-stage-gatekeeper-v1");
  assert.equal(pipeJson.stage1Model.id, DETECTOR_DISPLAY_ID);
  assert.equal(pipeJson.stage2Model.id, MODEL_ID);
  assert.equal(pipeJson.detectedFaces[0].gateDecision, "PASS");

  // Raising gateThreshold dynamically recomputes JSON gateDecision & tier even if f.passesGate was stale true
  const tightPipeJson = JSON.parse(formatPipelineJson({ ...pipeSnap, gateThreshold: 0.45 }));
  assert.equal(tightPipeJson.detectedFaces[0].gateDecision, "REJECT");
  assert.equal(tightPipeJson.detectedFaces[0].tier, "studio-ready");
});

test("IqaEngine and FaceDetectorClient enforce coalesced load, FIFO serialization, worker-identity guards, error/messageerror + load-error teardown, postMessage throw recovery, and immediate-reject dispose", async () => {
  class MockWorker {
    constructor(url, opts) {
      this.url = String(url);
      this.opts = opts;
      this.listeners = new Map();
      this.posted = [];
      this.terminated = 0;
      this.throwNextInfer = false;
    }
    addEventListener(type, fn) {
      this.listeners.set(type, fn);
    }
    postMessage(msg, transfer) {
      if ((msg.type === "assess" || msg.kind === "request") && this.throwNextInfer) {
        this.throwNextInfer = false;
        throw new Error("DataCloneError: uncloneable buffer");
      }
      this.posted.push({ msg, transfer });
    }
    terminate() {
      this.terminated += 1;
    }
    emit(type, evt) {
      this.listeners.get(type)?.(evt);
    }
  }

  // --- 1) IqaEngine ---
  const iqaWorkers = [];
  const engine = new IqaEngine({
    workerFactory: (url) => {
      const w = new MockWorker(url);
      iqaWorkers.push(w);
      return w;
    },
  });

  // Coalesced concurrent load()
  const l1 = engine.load();
  const l2 = engine.load();
  assert.equal(iqaWorkers.length, 1);
  assert.equal(iqaWorkers[0].posted.filter((p) => p.msg.type === "load").length, 1);

  // Load-phase worker error tears down & nulls worker for clean Retry
  iqaWorkers[0].emit("message", { data: { type: "error", message: "HTTP 503 fetching ONNX" } });
  await assert.rejects(l1, /HTTP 503/);
  await assert.rejects(l2, /HTTP 503/);
  assert.equal(iqaWorkers[0].terminated, 1);
  assert.equal(engine.worker, null);

  // Retry spawns worker #2; stale ready from worker #0 ignored
  const lRetry = engine.load();
  assert.equal(iqaWorkers.length, 2);
  iqaWorkers[0].emit("message", { data: { type: "ready", device: "stale" } });
  assert.equal(engine.ready, false);

  iqaWorkers[1].emit("message", { data: { type: "ready", device: "wasm" } });
  assert.equal(await lRetry, "wasm");
  assert.equal(engine.ready, true);

  const validCrop = { data: new Uint8ClampedArray(112 * 112 * 4), width: 112, height: 112 };

  // FIFO outbound queue + sync postMessage throw recovery + unmatched id isolation
  iqaWorkers[1].throwNextInfer = true;
  const aBad = engine.assess(validCrop);
  const a1 = engine.assess(validCrop);
  const a2 = engine.assess(validCrop);
  await assert.rejects(aBad, /DataCloneError/);

  const posts1 = iqaWorkers[1].posted.filter((p) => p.msg.type === "assess");
  assert.equal(posts1.length, 1, "strictly 1 assess in flight after sync throw recovery");

  // Unmatched quality/error ids must not advance queue
  iqaWorkers[1].emit("message", { data: { type: "quality", id: 99999, score: 0.9, ms: 1 } });
  iqaWorkers[1].emit("message", { data: { type: "error", id: 88888, message: "stale" } });
  assert.equal(iqaWorkers[1].posted.filter((p) => p.msg.type === "assess").length, 1);

  iqaWorkers[1].emit("message", { data: { type: "quality", id: posts1[0].msg.id, score: 0.412, ms: 14 } });
  const r1 = await a1;
  assert.equal(r1.score, 0.412);
  assert.equal(iqaWorkers[1].posted.filter((p) => p.msg.type === "assess").length, 2);

  // Immediate-reject dispose()
  engine.dispose("Released mid-batch");
  await assert.rejects(a2, /Released mid-batch/);
  assert.equal(iqaWorkers[1].terminated, 1);
  assert.equal(engine.worker, null);
  assert.ok(iqaWorkers[1].posted.some((p) => p.msg.type === "dispose"));

  // Fatal "error" & "messageerror" events also tear down cleanly
  const lErr = engine.load();
  iqaWorkers[2].emit("error", { message: "WASM trap" });
  await assert.rejects(lErr, /WASM trap/);
  assert.equal(iqaWorkers[2].terminated, 1);

  const lMsgErr = engine.load();
  iqaWorkers[3].emit("message", { data: { type: "ready", device: "wasm" } });
  await lMsgErr;
  const aMsgErr = engine.assess(validCrop);
  iqaWorkers[3].emit("messageerror", {});
  await assert.rejects(aMsgErr, /deserialization/i);
  assert.equal(iqaWorkers[3].terminated, 1);

  // --- 2) FaceDetectorClient (reuses models/face-detector/worker.js) ---
  const detWorkers = [];
  const createdBitmaps = [];
  const det = new FaceDetectorClient({
    workerFactory: (url, opts) => {
      const w = new MockWorker(url, opts);
      detWorkers.push(w);
      return w;
    },
    createBitmap: async (src) => {
      const bmp = { src, closed: false, close() { this.closed = true; } };
      createdBitmaps.push(bmp);
      return bmp;
    },
  });

  const dl1 = det.load();
  const dl2 = det.load();
  assert.equal(detWorkers.length, 1);
  assert.match(detWorkers[0].url, /face-detector\/worker\.js$/);
  assert.equal(detWorkers[0].opts.type, "classic");

  detWorkers[0].emit("message", { data: { p: 1, kind: "error", error: { message: "TFLite load failed" } } });
  await assert.rejects(dl1, /TFLite load failed/);
  await assert.rejects(dl2, /TFLite load failed/);
  assert.equal(detWorkers[0].terminated, 1);

  const dlRetry = det.load();
  detWorkers[1].emit("message", { data: { p: 1, kind: "ready" } });
  // Client immediately queries worker "info" to learn GPU/CPU delegate before resolving load()
  const infoReq = detWorkers[1].posted.find((p) => p.msg.kind === "request" && p.msg.method === "info");
  assert.ok(infoReq, "FaceDetectorClient queries worker info on ready");
  detWorkers[1].emit("message", {
    data: { p: 1, kind: "response", id: infoReq.msg.id, result: { delegate: "GPU" } },
  });
  const loadInfo = await dlRetry;
  assert.equal(loadInfo.delegate, "GPU");
  assert.equal(det.delegate, "GPU");
  assert.equal(det.ready, true);

  // Sync postMessage throw closes bitmap & advances queue cleanly
  detWorkers[1].throwNextInfer = true;
  const dBad = det.detectImage("bad-frame");
  const d1 = det.detectImage("frame-1");
  const d2 = det.detectImage("frame-2");
  await assert.rejects(dBad, /DataCloneError/);
  assert.equal(createdBitmaps[0].closed, true, "failed transfer closes bitmap");

  const dPosts = detWorkers[1].posted.filter((p) => p.msg.kind === "request" && p.msg.method === "detect");
  assert.equal(dPosts.length, 1, "strictly 1 detect request in flight");

  detWorkers[1].emit("message", {
    data: {
      p: 1,
      kind: "response",
      id: dPosts[0].msg.id,
      result: {
        detections: [{ boundingBox: { originX: 50, originY: 40, width: 120, height: 120 }, categories: [{ score: 0.95 }] }],
        delegate: "GPU",
        ms: 21,
      },
    },
  });
  const dRes1 = await d1;
  assert.equal(dRes1.detections.length, 1);
  assert.equal(detWorkers[1].posted.filter((p) => p.msg.kind === "request" && p.msg.method === "detect").length, 2);

  det.dispose("Stage 1 released");
  await assert.rejects(d2, /Stage 1 released/);
  assert.equal(detWorkers[1].terminated, 1);
  assert.equal(det.worker, null);
  assert.ok(detWorkers[1].posted.some((p) => p.msg.kind === "dispose"));
});

test("loadImageElement rejects 0x0 images and loadUploadedImage white-flattens alpha onto opaque white", async () => {
  class ZeroDimImage {
    set src(_v) {
      this.naturalWidth = 0;
      this.naturalHeight = 0;
      queueMicrotask(() => this.onload?.());
    }
  }
  await assert.rejects(
    loadImageElement("data:image/svg+xml,<svg/>", { ImageCtor: ZeroDimImage }),
    /zero or invalid intrinsic dimensions/i,
  );

  const ops = [];
  const fakeCanvas = {
    width: 0,
    height: 0,
    getContext() {
      return {
        set fillStyle(v) {
          ops.push(["fillStyle", v]);
        },
        fillRect(x, y, w, h) {
          ops.push(["fillRect", x, y, w, h]);
        },
        drawImage(_img, ...args) {
          ops.push(["drawImage", ...args]);
        },
      };
    },
    toDataURL(mime) {
      ops.push(["toDataURL", mime]);
      return "data:image/png;base64,OPAQUE_WHITE";
    },
  };

  const res = await loadUploadedImage(
    { name: "transparent-face.png" },
    {
      readDataUrl: async () => "data:image/png;base64,RAW_ALPHA",
      decodeImage: async (url) => ({ naturalWidth: 320, naturalHeight: 240, src: url }),
      createCanvas: () => fakeCanvas,
    },
  );
  assert.equal(res.width, 320);
  assert.equal(res.height, 240);
  assert.equal(res.dataUrl, "data:image/png;base64,OPAQUE_WHITE");
  assert.deepEqual(ops, [
    ["fillStyle", "rgb(255 255 255)"],
    ["fillRect", 0, 0, 320, 240],
    ["drawImage", 0, 0, 320, 240],
    ["toDataURL", "image/png"],
  ]);
});

test("all 5 Face Image Quality routes enforce pin hygiene, literal model ID, design tokens, zero hex, zero innerHTML, zero aspect-ratio 3/2, exact Show-the-code bounds, >=44px targets, and worker/lifecycle invariants", () => {
  const dir = path.join(ROOT, "models/face-image-quality");
  const walk = (d) => {
    const out = [];
    for (const ent of fs.readdirSync(d, { withFileTypes: true })) {
      const full = path.join(d, ent.name);
      if (ent.isDirectory()) out.push(...walk(full));
      else out.push(full);
    }
    return out;
  };
  const allFiles = walk(dir);

  // ZERO raster files under models/face-image-quality/ — all portraits come from ledgered media/assets/
  const mediaFiles = allFiles.filter((f) =>
    /\.(png|jpe?g|webp|avif|gif|bmp|wav|mp3|ogg|flac|m4a|webm|opus|aac|mp4)$/i.test(f),
  );
  assert.deepEqual(mediaFiles, [], "must not add any unledgered raster or audio files under models/face-image-quality/");

  // Must NOT create acceptance.json
  assert.equal(fs.existsSync(path.join(dir, "acceptance.json")), false, "must not create acceptance.json");

  // Exact onnxruntime-web@1.21.0 pin hygiene across EVERY text file (zero trailing punctuation or non-semver markers!)
  const ortPinRe = /onnxruntime-web@([^/\s"'<>`]*)/g;
  const tfPinRe = /@huggingface\/transformers@([^/\s"'<>`]*)/g;
  for (const f of allFiles) {
    const src = fs.readFileSync(f, "utf8");
    for (const m of src.matchAll(ortPinRe)) {
      assert.equal(
        m[1],
        "1.21.0",
        `Invalid non-semver ORT pin token "onnxruntime-web@${m[1]}" in ${path.relative(ROOT, f)}`,
      );
    }
    for (const m of src.matchAll(tfPinRe)) {
      assert.fail(`Unexpected transformers pin token "@huggingface/transformers@${m[1]}" in ${path.relative(ROOT, f)}`);
    }
  }

  // Zero raw hex & zero innerHTML in IQA_CSS, iqa.js, iqa-core.mjs
  assert.doesNotMatch(IQA_CSS, /#[0-9a-fA-F]{3,8}\b/, "IQA_CSS must use tokens only (zero raw hex)");
  assert.doesNotMatch(IQA_CSS, /aspect-ratio\s*:\s*3\s*\/\s*2/);
  const iqaJs = fs.readFileSync(path.join(dir, "iqa.js"), "utf8");
  assert.doesNotMatch(iqaJs, /\.innerHTML\s*=/, "iqa.js must never assign innerHTML");
  assert.doesNotMatch(iqaJs, /#[0-9a-fA-F]{3,8}\b/, "iqa.js must contain zero raw hex");
  const iqaCore = fs.readFileSync(path.join(dir, "iqa-core.mjs"), "utf8");
  assert.doesNotMatch(iqaCore, /#[0-9a-fA-F]{3,8}\b/, "iqa-core.mjs must contain zero raw hex");

  // Worker checks: exact onnxruntime-web@1.21.0, literal model ID, FIFO opQueue, separate loadEpoch/disposeEpoch, single disposeEpoch increment, try/finally tensor disposal, session.release?.(), cancelledByEpoch
  const workerJs = fs.readFileSync(path.join(dir, "worker.js"), "utf8");
  assert.ok(workerJs.includes('"opencv/face_image_quality_assessment_ediffiqa"'), "worker preserves literal model ID");
  assert.ok(workerJs.includes("onnxruntime-web@1.21.0/dist/ort.wasm.min.mjs"));
  assert.match(workerJs, /let opQueue = Promise\.resolve\(\);/);
  assert.match(workerJs, /enqueueOp\(/);
  assert.match(workerJs, /let loadEpoch = 0;/);
  assert.match(workerJs, /let disposeEpoch = 0;/);
  assert.equal(
    [...workerJs.matchAll(/disposeEpoch\s*\+=\s*1/g)].length,
    1,
    "worker.js must increment disposeEpoch exactly once (synchronously in dispose handler, not duplicated in disposeLoaded)",
  );
  assert.match(workerJs, /try\s*\{\s*const res = await session\.run\([\s\S]*?\}\s*finally\s*\{[\s\S]*?inputTensor\.dispose\?\.\(\)/);
  assert.match(workerJs, /reqDisposeEpoch !== disposeEpoch/);
  assert.match(workerJs, /release\?\.\(\)/);
  assert.match(workerJs, /cancelledByEpoch/);

  // >=44px tap targets enforced in shared IQA_CSS
  assert.match(IQA_CSS, /\.model-loader button\s*\{\s*min-block-size:\s*44px;/);
  assert.match(IQA_CSS, /\.iqa-btn\s*\{[^}]*min-block-size:\s*44px;/);
  assert.match(IQA_CSS, /\.iqa-chip\s*\{[^}]*min-block-size:\s*44px;/);
  assert.match(IQA_CSS, /\.sample-btn\s*\{[^}]*min-block-size:\s*44px;/);

  const routes = [
    { rel: "models/face-image-quality/index.html", rung: null },
    { rel: "models/face-image-quality/basics/index.html", rung: "basics" },
    { rel: "models/face-image-quality/practical/index.html", rung: "practical" },
    { rel: "models/face-image-quality/wild/index.html", rung: "wild" },
    { rel: "models/face-image-quality/multi-model/index.html", rung: "multi-model" },
  ];

  for (const { rel, rung } of routes) {
    const html = fs.readFileSync(path.join(ROOT, rel), "utf8");
    assert.match(html, /\/web-ai-showcase\/public\/styles\.css/, `${rel} links styles.css`);
    assert.match(html, /\/web-ai-showcase\/public\/image-credit\.js/, `${rel} includes image-credit.js`);
    assert.equal(
      [...html.matchAll(/public\/image-credit\.js/g)].length,
      1,
      `${rel} must include public/image-credit.js exactly once`,
    );
    assert.match(html, /createModelLoader/, `${rel} uses createModelLoader`);
    assert.ok(html.includes('"opencv/face_image_quality_assessment_ediffiqa"'), `${rel} preserves literal modelId`);
    // NON_LITERAL_STAGE_PATTERNS (exact match to scripts/check-portfolio-acceptance.mjs)
    const NON_LITERAL_STAGE_PATTERNS = [
      /\bpipeline\s*\(\s*["'`][^"'`]*["'`]\s*,\s*(?!["'`)\s])/,
      /(?<![\w$-])modelId\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/,
      /(?<![\w$-])model\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/,
      /\bfrom_?pretrained\s*\(\s*(?!["'`)\s])/i,
    ];
    for (const pat of NON_LITERAL_STAGE_PATTERNS) {
      assert.doesNotMatch(html, pat, `${rel} must use literal quoted strings for modelId/model (matched ${pat})`);
    }
    assert.match(html, /<main[\s>][\s\S]*<\/main>/, `${rel} includes <main> landmark`);
    assert.match(html, /class="ladder-nav"/, `${rel} includes .ladder-nav`);
    assert.match(html, /role="status"/, `${rel} exposes polite status live region`);
    assert.match(html, /class="status err"/, `${rel} exposes visible .status.err`);
    assert.match(html, /pagehide/, `${rel} disposes worker on pagehide`);
    assert.match(html, /onDispose:/, `${rel} hooks createModelLoader onDispose`);
    assert.doesNotMatch(html, /\.innerHTML\s*=/, `${rel} must never assign innerHTML`);
    assert.doesNotMatch(html, /aspect-ratio\s*:\s*3\s*\/\s*2/, `${rel} must never hardcode aspect-ratio: 3 / 2`);

    for (const m of html.matchAll(/<style>([\s\S]*?)<\/style>/g)) {
      assert.doesNotMatch(
        m[1],
        /#[0-9a-fA-F]{3,8}\b/,
        `${rel} <style> must use design-system tokens only (zero raw hex)`,
      );
      assert.doesNotMatch(m[1], /aspect-ratio\s*:/, `${rel} <style> must not distort portrait images with aspect-ratio`);
    }

    if (rung) {
      assert.match(
        html,
        new RegExp(`<link rel="canonical" href="https://webai\\.show/models/face-image-quality/${rung}/" />`),
        `${rel} declares canonical URL`,
      );
      assert.ok(html.includes('href="../"'), `${rel} .ladder-nav links overview`);
      assert.match(html, /loadUploadedImage\(/, `${rel} uses loadUploadedImage for alpha white-flattening + 0x0 guard`);
      assert.match(html, /file-input"\)\.disabled\s*=/, `${rel} disables file input while busy`);
    } else {
      // Overview preserves durable IDs, <p class="crumbs">, & links all 4 rungs
      assert.match(html, /<p class="crumbs">/, "overview preserves <p class='crumbs'>");
      for (const id of [
        "glance-h",
        "run-h",
        "model-loader",
        "gallery",
        "who",
        "blur",
        "blurv",
        "dark",
        "darkv",
        "preview",
        "result",
      ]) {
        assert.match(html, new RegExp(`id="${id}"`), `overview preserves id="${id}"`);
      }
      for (const href of ["./basics/", "./practical/", "./wild/", "./multi-model/"]) {
        assert.ok(html.includes(`href="${href}"`), `overview links ${href}`);
      }
      assert.doesNotMatch(html, /#7772/, "overview removed raw hex inline background");
      assert.match(html, /let gallerySeq = 0;/, "overview separates gallerySeq from previewSeq");
      assert.match(html, /let previewSeq = 0;/, "overview separates previewSeq from gallerySeq");
    }
  }

  // Exact complete-function Show-the-code line ranges in basics/index.html
  const basicsHtml = fs.readFileSync(path.join(dir, "basics/index.html"), "utf8");
  assert.match(basicsHtml, /lib\/show-code\.js/);
  const showCodeMatches = [
    ...basicsHtml.matchAll(/data-src="([^"]+)"\s+data-lines="(\d+)-(\d+)"/g),
  ];
  assert.ok(showCodeMatches.length >= 2, "basics/ includes >= 2 Show the code panels");
  for (const [, src, sStr, eStr] of showCodeMatches) {
    const start = Number(sStr);
    const end = Number(eStr);
    const resolved = path.resolve(dir, "basics", src);
    const lines = fs.readFileSync(resolved, "utf8").split("\n");
    assert.ok(start >= 1 && end >= start && end <= lines.length, `${src} ${start}-${end} within bounds`);
    assert.match(
      lines[start - 1],
      /^(export\s+)?(async\s+)?function\s+\w+/,
      `${src}:${start} must start at exact function header: ${lines[start - 1]}`,
    );
    assert.equal(lines[end - 1], "}", `${src}:${end} must end at exact closing brace: ${lines[end - 1]}`);
  }

  // Practical + Wild + Multi-model blob download cleanup
  for (const sub of ["practical/index.html", "wild/index.html", "multi-model/index.html"]) {
    const html = fs.readFileSync(path.join(dir, sub), "utf8");
    assert.match(html, /revokePendingDownloads\(\)/, `${sub} revokes download URLs on pagehide`);
  }

  // Multi-model decoupled per-stage seqs, Promise.allSettled, shared FaceDetector worker reuse,
  // and Stage 1 dispose must not abort an active Stage 2 run
  const multiHtml = fs.readFileSync(path.join(dir, "multi-model/index.html"), "utf8");
  assert.equal([...multiHtml.matchAll(/createModelLoader\(/g)].length, 2);
  assert.match(multiHtml, /let detSeq = 0;/);
  assert.match(multiHtml, /let iqaSeq = 0;/);
  assert.match(multiHtml, /let pipeSeq = 0;/);
  assert.match(multiHtml, /const wasDetBusy = detBusy;/);
  assert.match(multiHtml, /if \(pipeBusy && wasDetBusy\)/);
  assert.match(multiHtml, /Promise\.allSettled\(/);
  assert.match(iqaJs, /face-detector\/worker\.js/);
  assert.match(multiHtml, /face-detector\/worker\.js/);

  // Practical rollSeq guards async reset/add/upload against concurrent Clear
  const practicalHtml = fs.readFileSync(path.join(dir, "practical/index.html"), "utf8");
  assert.match(practicalHtml, /let rollSeq = 0;/);
  assert.match(practicalHtml, /myRollSeq !== rollSeq/);
});

test("immutable conformance.json and updated _questions.json validate against repo schemas", () => {
  const dir = path.join(ROOT, "models/face-image-quality");
  const suite = JSON.parse(fs.readFileSync(path.join(dir, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(suite), [], "conformance.json must remain valid and untouched");

  const critique = JSON.parse(fs.readFileSync(path.join(dir, "_questions.json"), "utf8"));
  assert.deepEqual(validateCritique(critique), [], "_questions.json must pass validateCritique");
  assert.ok(Array.isArray(critique.followUpGoals) && critique.followUpGoals.length >= 1);
  for (const g of critique.followUpGoals) {
    assert.equal(typeof g, "object", "followUpGoals items must be structured objects");
    assert.equal(typeof g.goal, "string");
    assert.ok(["additive-demo", "targeted-fix"].includes(g.kind));
    assert.ok(["low", "medium", "high"].includes(g.priority));
  }
});
