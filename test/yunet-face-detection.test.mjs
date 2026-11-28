// Unit, BGR preprocessing, stride-8/16/32 decoder + NMS, cam-guard, worker lifecycle,
// NON_LITERAL_STAGE_PATTERNS, and static invariant tests for models/yunet-face-detection/
// (OpenCV YuNet 230 KB MIT + paired OpenCV eDifFIQA 7.3 MB Apache-2.0). Browser-free, network-free.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  ARCHITECTURE,
  classifyFaceQuality,
  COMBINED_SIZE_MB,
  computeBoxIoU,
  computeEyeAlignedTransform,
  computeFaceGeometry,
  computePaddedInputSize,
  decodeYuNetHeads,
  EDIFFIQA_MODEL_ID,
  EDIFFIQA_SIZE_MB,
  escapeCsvCell,
  FAMILY,
  flattenRgbaToWhiteRgb,
  formatExportCsv,
  formatExportJson,
  LICENSE_NAME,
  MODEL_BYTES,
  MODEL_FILE,
  MODEL_SIZE_MB,
  ONNX_REPO,
  PRESET_IMAGES,
  rgbaToBgrFloat32CHW,
  SLUG,
  STRIDES,
  TASK,
  UPSTREAM_MODEL,
  validateImageDimensions,
} from "../models/yunet-face-detection/yunet-core.mjs";
import {
  createCamGuard,
  EdiffiqaStageClient,
  eventToImageCoords,
  hitTestFaces,
  YuNetEngine,
} from "../models/yunet-face-detection/yunet.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");
const MODEL_DIR = path.join(ROOT, "models/yunet-face-detection");

test("BGR 0..255 unnormalized preprocessing, white-flatten alpha, 32-divisible padding, and 0x0 guard", () => {
  assert.equal(validateImageDimensions(0, 0).ok, false);
  assert.equal(validateImageDimensions(640, 0).ok, false);
  assert.equal(validateImageDimensions(-10, 100).ok, false);
  assert.equal(validateImageDimensions(1000, 722).ok, true);

  const padded = computePaddedInputSize(1000, 722, 640);
  assert.equal(padded.scaledW, 640);
  assert.equal(padded.scaledH, 462);
  assert.equal(padded.padW, 640);
  assert.equal(padded.padH, 640);
  assert.equal(padded.padW % 32, 0);
  assert.equal(padded.padH % 32, 0);

  // 2x1 RGBA: pixel 0 = pure red (255, 10, 20, 255), pixel 1 = transparent black (0, 0, 0, 0) -> white (255,255,255)
  const rgba = new Uint8ClampedArray([
    255, 10, 20, 255,
    0, 0, 0, 0,
  ]);
  const rgb = flattenRgbaToWhiteRgb(rgba, 2, 1);
  assert.deepEqual(Array.from(rgb), [255, 10, 20, 255, 255, 255]);

  // Pad to 32x32 NCHW BGR float32 in 0..255!
  const bgr = rgbaToBgrFloat32CHW(rgba, 2, 1, { padW: 32, padH: 32, flattenAlphaWhite: true });
  const plane = 32 * 32;
  assert.equal(bgr.length, 3 * plane);
  // Pixel (0,0): B=20, G=10, R=255 (exact unnormalized 0..255!)
  assert.equal(bgr[0], 20);
  assert.equal(bgr[plane + 0], 10);
  assert.equal(bgr[2 * plane + 0], 255);
  // Pixel (1,0): transparent flattened onto white -> B=255, G=255, R=255
  assert.equal(bgr[1], 255);
  assert.equal(bgr[plane + 1], 255);
  assert.equal(bgr[2 * plane + 1], 255);
  // Padded pixel (2,0) must stay 0.0
  assert.equal(bgr[2], 0);
  assert.equal(bgr[plane + 2], 0);
  assert.equal(bgr[2 * plane + 2], 0);
});

test("decodeYuNetHeads decodes stride 8/16/32 boxes + 5 landmarks, applies greedy IoU NMS, and computes geometry", () => {
  const padW = 64;
  const padH = 64;

  // Build synthetic heads for strides 8 (8x8=64), 16 (4x4=16), 32 (2x2=4)
  const makeHead = (s) => {
    const n = (padW / s) * (padH / s);
    return {
      cls: new Float32Array(n),
      obj: new Float32Array(n),
      bbox: new Float32Array(n * 4),
      kps: new Float32Array(n * 10),
    };
  };
  const h8 = makeHead(8);
  const h16 = makeHead(16);
  const h32 = makeHead(32);

  // Stride 16 cell (r=1, c=1, idx=5): strong face centered at (24, 24), size 16x16 (exp(0)*16)
  const idxA = 1 * 4 + 1;
  h16.cls[idxA] = 0.81;
  h16.obj[idxA] = 0.81; // score = sqrt(0.81 * 0.81) = 0.81
  h16.bbox.set([0.5, 0.5, 0.0, 0.0], idxA * 4);
  // Landmarks: right eye (20, 22), left eye (28, 22), nose (24, 25), right mouth (21, 28), left mouth (27, 28)
  h16.kps.set([
    (20 / 16) - 1, (22 / 16) - 1,
    (28 / 16) - 1, (22 / 16) - 1,
    (24 / 16) - 1, (25 / 16) - 1,
    (21 / 16) - 1, (28 / 16) - 1,
    (27 / 16) - 1, (28 / 16) - 1,
  ], idxA * 10);

  // Overlapping duplicate on stride 8 cell (r=3, c=3, idx=27) with slightly lower score -> should be suppressed by NMS!
  const idxDup = 3 * 8 + 3;
  h8.cls[idxDup] = 0.64;
  h8.obj[idxDup] = 0.64; // score = 0.64
  h8.bbox.set([0.0, 0.0, Math.log(2), Math.log(2)], idxDup * 4); // cx=24, cy=24, w=16, h=16 -> IoU = 1.0!
  h8.kps.set([0, 0, 1, 0, 0.5, 0.5, 0.2, 0.8, 0.8, 0.8], idxDup * 10);

  // Second non-overlapping face on stride 32 cell (r=1, c=1, idx=3)
  const idxB = 3;
  h32.cls[idxB] = 0.9;
  h32.obj[idxB] = 0.9; // score = 0.90
  h32.bbox.set([0.5, 0.5, -0.5, -0.5], idxB * 4); // cx=48, cy=48, w~19.4, h~19.4
  h32.kps.set([0.3, 0.35, 0.7, 0.45, 0.5, 0.55, 0.35, 0.72, 0.65, 0.78], idxB * 10);

  const outputs = {
    cls_8: h8.cls, obj_8: h8.obj, bbox_8: h8.bbox, kps_8: h8.kps,
    cls_16: h16.cls, obj_16: h16.obj, bbox_16: h16.bbox, kps_16: h16.kps,
    cls_32: h32.cls, obj_32: h32.obj, bbox_32: h32.bbox, kps_32: h32.kps,
  };

  const decoded = decodeYuNetHeads(outputs, {
    padW,
    padH,
    scaleX: 0.5,
    scaleY: 0.5,
    origW: 128,
    origH: 128,
    scoreThreshold: 0.5,
    nmsThreshold: 0.3,
  });

  assert.equal(decoded.rawCandidateCount, 3);
  assert.equal(decoded.nmsSuppressedCount, 1);
  assert.equal(decoded.faces.length, 2);
  assert.equal(decoded.strideStats[8].keptCount, 0);
  assert.equal(decoded.strideStats[16].keptCount, 1);
  assert.equal(decoded.strideStats[32].keptCount, 1);

  // Highest score face is stride 32 (score 0.90)
  assert.equal(decoded.faces[0].stride, 32);
  assert.ok(Math.abs(decoded.faces[0].score - 0.9) < 1e-4);

  // Second kept face is stride 16 (score 0.81), scaled 2x back to 128x128: box [32, 32, 32, 32]
  const f1 = decoded.faces[1];
  assert.equal(f1.stride, 16);
  assert.ok(Math.abs(f1.score - 0.81) < 1e-4);
  assert.ok(Math.abs(f1.box.x - 32) < 1e-3);
  assert.ok(Math.abs(f1.box.y - 32) < 1e-3);
  assert.ok(Math.abs(f1.box.w - 32) < 1e-3);
  assert.ok(Math.abs(f1.box.h - 32) < 1e-3);
  // Eyes are horizontal -> rollDeg == 0, interOcularPx == 16
  assert.ok(Math.abs(f1.geometry.rollDeg) < 1e-4);
  assert.ok(Math.abs(f1.geometry.interOcularPx - 16) < 1e-3);
  assert.equal(f1.geometry.poseLabel, "Frontal");

  // Eye-aligned crop math
  const tr = computeEyeAlignedTransform(f1, { outputSize: 256, eyeYRatio: 0.38, eyeSpanRatio: 0.34 });
  assert.equal(tr.outputSize, 256);
  assert.ok(Math.abs(tr.angleRad) < 1e-5);
  assert.ok(tr.scale > 5 && tr.scale < 6);
  assert.equal(computeBoxIoU({ x: 0, y: 0, w: 10, h: 10 }, { x: 0, y: 0, w: 10, h: 10 }), 1);
  assert.equal(computeBoxIoU({ x: 0, y: 0, w: 10, h: 10 }, { x: 20, y: 20, w: 10, h: 10 }), 0);

  // Tilted face roll calculation (+45 deg)
  const tiltedGeom = computeFaceGeometry([
    { x: 100, y: 100 },
    { x: 140, y: 140 },
    { x: 115, y: 135 },
    { x: 95, y: 155 },
    { x: 125, y: 175 },
  ]);
  assert.ok(Math.abs(tiltedGeom.rollDeg - 45) < 1e-4);

  // Quality tiers
  assert.equal(classifyFaceQuality(0.48).tier, "High");
  assert.equal(classifyFaceQuality(0.31).tier, "Usable");
  assert.equal(classifyFaceQuality(0.18).tier, "Marginal");
  assert.equal(classifyFaceQuality(0.08).tier, "Low");
});

test("fitted-rect eventToImageCoords and hitTestFaces map clicks accurately without object-fit offset", () => {
  // Pillarboxed portrait canvas (1000x1600 inside 800x400 CSS box -> content is 250x400 at x=[275, 525])
  const pillarCanvas = {
    width: 1000,
    height: 1600,
    getBoundingClientRect: () => ({ left: 0, top: 0, width: 800, height: 400 }),
  };
  const leftEdge = eventToImageCoords(pillarCanvas, { clientX: 275, clientY: 200 }, 1000, 1600);
  assert.equal(leftEdge.inside, true);
  assert.ok(Math.abs(leftEdge.x - 0) < 1e-4);
  assert.ok(Math.abs(leftEdge.y - 800) < 1e-4);

  const outsideClick = eventToImageCoords(pillarCanvas, { clientX: 50, clientY: 200 }, 1000, 1600);
  assert.equal(outsideClick.inside, false);

  const faces = [
    { id: 1, box: { x: 100, y: 100, w: 200, h: 200 } },
    { id: 2, box: { x: 150, y: 150, w: 50, h: 50 } },
  ];
  assert.equal(hitTestFaces(faces, 175, 175), 1, "Smallest containing face box wins");
  assert.equal(hitTestFaces(faces, 110, 110), 0);
  assert.equal(hitTestFaces(faces, 10, 10), -1);
});

test("formula-safe CSV (/^[\\t\\r\\n ]*[=+\\-@]|^[\\t\\r\\n]/) and MIT JSON exporters", () => {
  assert.equal(escapeCsvCell("=CMD()"), "'=CMD()");
  assert.equal(escapeCsvCell(" +1+2"), "' +1+2");
  assert.equal(escapeCsvCell("-10"), "'-10");
  assert.equal(escapeCsvCell("@evil"), "'@evil");
  assert.equal(escapeCsvCell("\t=SUM(A1)"), "'\t=SUM(A1)");
  assert.equal(escapeCsvCell("\n=1"), "\"'\n=1\"");
  assert.equal(escapeCsvCell('a,"b"'), '"a,""b"""');

  const csv = formatExportCsv([{ face: "=1+1", note: "safe, text" }], ["face", "note"]);
  assert.match(csv, /^face,note\r\n'=1\+1,"safe, text"\r\n$/);

  const json = JSON.parse(formatExportJson({ facesFound: 1 }));
  assert.equal(json.model, SLUG);
  assert.equal(json.upstreamModel, UPSTREAM_MODEL);
  assert.equal(json.onnxRepo, ONNX_REPO);
  assert.equal(json.license, "MIT");
  assert.equal(json.facesFound, 1);
});

test("createCamGuard aborts pending getUserMedia on stop/pagehide and releases every track", async () => {
  let resolveGum;
  const trackStops = [];
  const makeStream = (label) => ({
    getTracks: () => [{ stop: () => trackStops.push(label) }],
  });

  const fakeWinListeners = new Map();
  const fakeWin = {
    addEventListener(type, fn) {
      fakeWinListeners.set(type, fn);
    },
    removeEventListener(type) {
      fakeWinListeners.delete(type);
    },
  };

  const guard = createCamGuard({
    getUserMedia: () => new Promise((resolve) => { resolveGum = resolve; }),
  });
  guard.bindPagehide(fakeWin);

  // Start camera, then stop BEFORE getUserMedia resolves!
  const pendingStart = guard.start();
  assert.equal(guard.pending, true);
  guard.stop();
  resolveGum(makeStream("late-stream"));
  const result = await pendingStart;
  assert.equal(result, null, "Aborted start must return null");
  assert.deepEqual(trackStops, ["late-stream"], "Late-arriving MediaStream track must be stopped immediately");
  assert.equal(guard.active, false);

  // Normal start -> pagehide stops tracks!
  let resolveGum2;
  const guard2 = createCamGuard({
    getUserMedia: () => new Promise((resolve) => { resolveGum2 = resolve; }),
  });
  guard2.bindPagehide(fakeWin);
  const start2 = guard2.start();
  resolveGum2(makeStream("active-stream"));
  await start2;
  assert.equal(guard2.active, true);
  fakeWinListeners.get("pagehide")();
  assert.equal(guard2.active, false);
  assert.deepEqual(trackStops, ["late-stream", "active-stream"]);

  // videoEl.play() rejection must immediately stop every stream track and clear srcObject!
  const fakeVideo = {
    srcObject: null,
    paused: false,
    pause() { this.paused = true; },
    play() { return Promise.reject(new Error("Autoplay blocked")); },
  };
  const guard3 = createCamGuard({
    videoEl: fakeVideo,
    getUserMedia: () => Promise.resolve(makeStream("play-fail-stream")),
  });
  await assert.rejects(guard3.start(), /Autoplay blocked/);
  assert.equal(guard3.active, false);
  assert.equal(guard3.stream, null);
  assert.equal(fakeVideo.srcObject, null);
  assert.deepEqual(trackStops, ["late-stream", "active-stream", "play-fail-stream"]);
});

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

test("YuNetEngine & EdiffiqaStageClient enforce FIFO serialization, coalesced load(), crash teardown, and immediate-reject dispose()", async () => {
  const spawned = [];
  const engine = new YuNetEngine({
    workerFactory: () => {
      const w = createFakeWorker();
      spawned.push(w);
      return w;
    },
  });

  // Coalesced load
  const l1 = engine.load();
  const l2 = engine.load();
  assert.equal(spawned.length, 1);
  assert.equal(spawned[0].posted.filter((x) => x.msg.type === "load").length, 1);

  // Load error tears down worker so Retry spawns a clean worker
  spawned[0].emit("message", { data: { type: "error", id: null, message: "ONNX 502" } });
  await assert.rejects(l1, /ONNX 502/);
  await assert.rejects(l2, /ONNX 502/);
  assert.equal(spawned[0].terminated, true);

  // Retry succeeds
  const retryP = engine.load();
  assert.equal(spawned.length, 2);
  spawned[1].emit("message", { data: { type: "ready", device: "wasm", dtype: "fp32", sizeMB: 0.23 } });
  const info = await retryP;
  assert.equal(info.sizeMB, 0.23);

  // Stale crash from worker 0 ignored
  spawned[0].emit("error", { message: "stale crash" });
  assert.equal(engine.ready, true);

  // FIFO detect queue + buffer cloning
  const callerRgba = new Uint8ClampedArray(32 * 32 * 4);
  const d1 = engine.detect({
    rgba: callerRgba,
    scaledW: 32,
    scaledH: 32,
    padW: 32,
    padH: 32,
    origW: 32,
    origH: 32,
    scaleX: 1,
    scaleY: 1,
  });
  const d2 = engine.detect({
    rgba: callerRgba,
    scaledW: 32,
    scaledH: 32,
    padW: 32,
    padH: 32,
    origW: 32,
    origH: 32,
    scaleX: 1,
    scaleY: 1,
  });
  const detMsgs = spawned[1].posted.filter((x) => x.msg.type === "detect");
  assert.equal(detMsgs.length, 1, "Only 1 in-flight detect allowed");
  assert.notEqual(detMsgs[0].msg.rgba.buffer, callerRgba.buffer, "Caller RGBA buffer must be cloned before transfer");

  spawned[1].emit("message", { data: { type: "result", id: detMsgs[0].msg.id, faces: [], inferMs: 35 } });
  const r1 = await d1;
  assert.equal(r1.inferMs, 35);
  assert.equal(spawned[1].posted.filter((x) => x.msg.type === "detect").length, 2);

  // Immediate-reject dispose()
  engine.dispose("Manual release");
  await assert.rejects(d2, /Manual release/);
  assert.equal(spawned[1].terminated, true);

  // EdiffiqaStageClient FIFO + dispose
  const qWorkers = [];
  const qual = new EdiffiqaStageClient({
    workerFactory: () => {
      const w = createFakeWorker();
      qWorkers.push(w);
      return w;
    },
  });
  const ql = qual.load();
  qWorkers[0].emit("message", { data: { type: "ready", device: "wasm" } });
  await ql;

  const crop = new Uint8ClampedArray(112 * 112 * 4);
  const a1 = qual.assess(crop);
  const a2 = qual.assess(crop);
  const assessMsgs = qWorkers[0].posted.filter((x) => x.msg.type === "assess");
  assert.equal(assessMsgs.length, 1);
  qWorkers[0].emit("message", { data: { type: "quality", id: assessMsgs[0].msg.id, score: 0.431, ms: 24 } });
  const qr = await a1;
  assert.equal(qr.tier, "High");
  qual.dispose("Stage 2 released");
  await assert.rejects(a2, /Stage 2 released/);
  assert.equal(qWorkers[0].terminated, true);
});

test("metadata constants, verified media/assets presets, strict ORT 1.21.0 pin, NON_LITERAL_STAGE_PATTERNS, zero .innerHTML, zero raw hex, Show the code, and schemas", () => {
  assert.equal(SLUG, "yunet-face-detection");
  assert.equal(UPSTREAM_MODEL, "opencv/face_detection_yunet");
  assert.equal(ONNX_REPO, "opencv/face_detection_yunet");
  assert.equal(MODEL_FILE, "face_detection_yunet_2023mar.onnx");
  assert.equal(MODEL_BYTES, 232589);
  assert.equal(MODEL_SIZE_MB, 0.23);
  assert.equal(EDIFFIQA_MODEL_ID, "opencv/face_image_quality_assessment_ediffiqa");
  assert.equal(EDIFFIQA_SIZE_MB, 7.3);
  assert.equal(COMBINED_SIZE_MB, 7.53);
  assert.equal(TASK, "face-detection");
  assert.equal(FAMILY, "yunet");
  assert.equal(LICENSE_NAME, "MIT");
  assert.deepEqual(STRIDES, [8, 16, 32]);
  assert.ok(ARCHITECTURE.includes("YuNet"));

  for (const p of PRESET_IMAGES) {
    assert.match(p.repoPath, /^media\/assets\/[a-z0-9-]+\.jpg$/);
    assert.equal(fs.existsSync(path.join(ROOT, p.repoPath)), true, `Missing asset: ${p.repoPath}`);
  }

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

  // Zero bundled raster/audio files
  const mediaExt = /\.(png|jpe?g|webp|avif|gif|bmp|wav|mp3|ogg|flac|m4a|webm|opus|aac|mp4)$/i;
  assert.deepEqual(allFiles.filter((f) => mediaExt.test(f)), []);

  // Exact NON_LITERAL_STAGE_PATTERNS + strict ORT 1.21.0 pin + zero non-semver @ markers + zero .innerHTML
  const NON_LITERAL_STAGE_PATTERNS = [
    /\bpipeline\s*\(\s*["'`][^"'`]*["'`]\s*,\s*(?!["'`)\s])/,
    /(?<![\w$-])modelId\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/,
    /(?<![\w$-])model\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/,
    /\bfrom_?pretrained\s*\(\s*(?!["'`)\s])/i,
  ];

  for (const f of allFiles) {
    const src = fs.readFileSync(f, "utf8");
    for (const m of src.matchAll(/onnxruntime-web@([^\s"'<>`]+)/g)) {
      const token = m[1].split("/")[0];
      assert.equal(token, "1.21.0", `Invalid ORT version token "${m[1]}" in ${path.relative(ROOT, f)}`);
    }
    assert.doesNotMatch(
      src,
      /@huggingface\/transformers@(?![0-9]+\.[0-9]+\.[0-9]+(?:\/|[\s"'<>`]|$))/,
      `Non-semver transformers pin marker in ${path.relative(ROOT, f)}`,
    );
    if (/\.(html|js|mjs)$/.test(f)) {
      assert.doesNotMatch(src, /\.innerHTML\b/, `${path.relative(ROOT, f)} must not use .innerHTML`);
      for (const re of NON_LITERAL_STAGE_PATTERNS) {
        assert.doesNotMatch(src, re, `Non-literal stage pattern (${re}) in ${path.relative(ROOT, f)}`);
      }
    }
  }

  // Zero raw hex in yunet.js + valid design-system tokens (--good/--bad, never undefined --ok/--err)
  const controllerSrc = fs.readFileSync(path.join(MODEL_DIR, "yunet.js"), "utf8");
  assert.doesNotMatch(controllerSrc, /#[0-9a-fA-F]{3,8}\b/, "yunet.js must contain zero raw hex colors");
  assert.doesNotMatch(controllerSrc, /--(?:ok|err)\b/, "yunet.js must use --good/--bad tokens, not undefined --ok/--err");

  // Worker invariants (including synchronous disposeEpoch capture before enqueueOp!)
  const workerSrc = fs.readFileSync(path.join(MODEL_DIR, "worker.js"), "utf8");
  assert.match(workerSrc, /onnxruntime-web@1\.21\.0\/dist\/ort\.wasm\.min\.mjs/);
  assert.match(workerSrc, /const MODEL_ID = "opencv\/face_detection_yunet"/);
  assert.match(workerSrc, /let opQueue = Promise\.resolve\(\)/);
  assert.match(workerSrc, /loadEpoch/);
  assert.match(workerSrc, /disposeEpoch/);
  assert.match(workerSrc, /if \(type === "load"\)\s*\{\s*const myDisposeEpoch = disposeEpoch;\s*await enqueueOp/);
  assert.match(workerSrc, /else if \(type === "detect"\)\s*\{\s*const myDisposeEpoch = disposeEpoch;\s*await enqueueOp/);
  assert.match(workerSrc, /cancelledByEpoch/);
  assert.match(workerSrc, /release\?\.\(\)/);
  assert.match(workerSrc, /inputTensor\?\.dispose\?\.\(\)/);

  // All 5 routes structural checks
  const routes = [
    { rel: "models/yunet-face-detection/index.html", canonical: "https://webai.show/models/yunet-face-detection/" },
    { rel: "models/yunet-face-detection/basics/index.html", canonical: "https://webai.show/models/yunet-face-detection/basics/" },
    { rel: "models/yunet-face-detection/practical/index.html", canonical: "https://webai.show/models/yunet-face-detection/practical/" },
    { rel: "models/yunet-face-detection/wild/index.html", canonical: "https://webai.show/models/yunet-face-detection/wild/" },
    { rel: "models/yunet-face-detection/multi-model/index.html", canonical: "https://webai.show/models/yunet-face-detection/multi-model/" },
  ];

  for (const { rel, canonical } of routes) {
    const html = fs.readFileSync(path.join(ROOT, rel), "utf8");
    assert.ok(html.includes(`rel="canonical" href="${canonical}"`), `${rel} missing canonical URL`);
    assert.match(html, /<nav class="crumbs"/);
    assert.match(html, /<main[\s>]/);
    assert.match(html, /class="ladder-nav"/);
    assert.match(html, /createModelLoader\(/);
    assert.match(html, /modelId:\s*"opencv\/face_detection_yunet"/);
    assert.match(html, /public\/styles\.css/);
    assert.equal([...html.matchAll(/<script[^>]+public\/image-credit\.js/g)].length, 1);
    assert.match(html, /classList\.toggle\("err"/);
    assert.match(html, /onDispose:/);
    assert.match(html, /pagehide/);
    assert.match(html, /let imgSeq = 0/);
    assert.match(html, /min-block-size:\s*44px/);
    assert.match(html, /input\[type="file"\]\s*\{[\s\S]*?inset:\s*0/);
    assert.match(html, /MIT/);
    assert.doesNotMatch(html, /aspect-ratio:\s*3\s*\/\s*2/i);
    assert.doesNotMatch(html, /canvas\s*\{[^}]*object-fit:\s*contain/i);
    for (const m of html.matchAll(/<style>([\s\S]*?)<\/style>/g)) {
      assert.doesNotMatch(m[1], /#[0-9a-fA-F]{3,8}\b/, `${rel} <style> must contain zero raw hex colors`);
      assert.doesNotMatch(m[1], /var\(--(?:ok|err)\)/, `${rel} <style> must use var(--good)/var(--bad), not undefined var(--ok)/var(--err)`);
    }
  }

  // Multi-model checks
  const multiHtml = fs.readFileSync(path.join(MODEL_DIR, "multi-model/index.html"), "utf8");
  assert.equal([...multiHtml.matchAll(/createModelLoader\(/g)].length, 2);
  assert.match(multiHtml, /modelId:\s*"opencv\/face_image_quality_assessment_ediffiqa"/);
  assert.match(multiHtml, /Promise\.allSettled/);
  assert.match(multiHtml, /let detSeq = 0/);
  assert.match(multiHtml, /let qualSeq = 0/);

  // Show the code exact function boundary checks
  const workerLines = workerSrc.split("\n");
  const coreLines = fs.readFileSync(path.join(MODEL_DIR, "yunet-core.mjs"), "utf8").split("\n");
  const yunetLines = controllerSrc.split("\n");
  for (const rel of [
    "models/yunet-face-detection/index.html",
    "models/yunet-face-detection/basics/index.html",
    "models/yunet-face-detection/practical/index.html",
    "models/yunet-face-detection/wild/index.html",
  ]) {
    const html = fs.readFileSync(path.join(ROOT, rel), "utf8");
    const matches = [...html.matchAll(/data-src="([^"]+)"\s+data-lines="(\d+)-(\d+)"/g)];
    assert.ok(matches.length >= 1, `${rel} must include Show the code panels`);
    for (const m of matches) {
      const target = m[1];
      const start = Number(m[2]);
      const end = Number(m[3]);
      const lines = target.endsWith("worker.js")
        ? workerLines
        : target.endsWith("yunet.js")
          ? yunetLines
          : coreLines;
      assert.match(
        lines[start - 1],
        /^(?:export\s+)?(?:async\s+)?function\s+\w+\(/,
        `${rel} ${target} line ${start} must start a function`,
      );
      assert.equal(lines[end - 1].trim(), "}", `${rel} ${target} line ${end} must end with '}'`);
    }
  }

  // Validate conformance.json and _questions.json (when present)
  const conf = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(conf), [], "conformance.json must pass validateSuite");

  const qPath = path.join(MODEL_DIR, "_questions.json");
  if (fs.existsSync(qPath)) {
    const q = JSON.parse(fs.readFileSync(qPath, "utf8"));
    assert.deepEqual(validateCritique(q), [], "_questions.json must pass validateCritique");
    for (const fg of q.followUpGoals || []) {
      assert.ok(["additive-demo", "targeted-fix"].includes(fg.kind));
      assert.ok(["low", "medium", "high"].includes(fg.priority));
    }
  }
});
