// Unit, post-processing, zone-tripwire, cam-guard, worker-lifecycle, and static-invariant
// tests for models/yolo26n-detection/ (Ultralytics YOLO26 Nano + paired Meta EdgeTAM).
// Browser-free, network-free.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  aggregateBatchInventory,
  aggregateClassCounts,
  ARCHITECTURE,
  boxIntersectsPolygon,
  boxIntersectsRect,
  clampBox,
  computeBoundedDimensions,
  computeBoxIoU,
  computeMaskMetrics,
  dedupSameClassDetections,
  DEFAULT_DEDUP_IOU,
  DEFAULT_THRESHOLD,
  DETECTION_FLOOR,
  DEVICE,
  DTYPE,
  EDGETAM_ONNX_REPO,
  EDGETAM_WASM_SIZE_MB,
  EDGETAM_WEBGPU_SIZE_MB,
  escapeCsvCell,
  evaluateTripwireZone,
  FAMILY,
  flattenRgbaToWhiteRgb,
  formatExportCsv,
  formatExportJson,
  FP16_SIZE_MB,
  FP32_SIZE_MB,
  INPUT_SIZE,
  LICENSE_NAME,
  normalizeZoneRect,
  NUM_CLASSES,
  NUM_QUERIES,
  ONNX_REPO,
  pointInPolygon,
  postProcessDetections,
  PRESET_IMAGES,
  Q8_BYTES,
  Q8_SIZE_MB,
  SLUG,
  TASK,
  UPSTREAM_MODEL,
  validateImageDimensions,
  ZONE_PRESETS,
} from "../models/yolo26n-detection/yolo26-core.mjs";
import {
  createCamGuard,
  EdgeTamStageClient,
  eventToNorm,
  Yolo26Engine,
} from "../models/yolo26n-detection/yolo26.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");
const MODEL_DIR = path.join(ROOT, "models/yolo26n-detection");

// Exact NON_LITERAL_STAGE_PATTERNS from scripts/check-portfolio-acceptance.mjs
const NON_LITERAL_STAGE_PATTERNS = [
  /\bpipeline\s*\(\s*["'`][^"'`]*["'`]\s*,\s*(?!["'`)\s])/g,
  /(?<![\w$-])modelId\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
  /(?<![\w$-])model\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
  /\bfrom_?pretrained\s*\(\s*(?!["'`)\s])/gi,
];

test("model metadata constants and verified media/assets presets match ground-truth contract", () => {
  assert.equal(SLUG, "yolo26n-detection");
  assert.equal(UPSTREAM_MODEL, "Ultralytics/YOLO26");
  assert.equal(ONNX_REPO, "onnx-community/yolo26n-ONNX");
  assert.equal(EDGETAM_ONNX_REPO, "onnx-community/EdgeTAM-ONNX");
  assert.equal(TASK, "object-detection");
  assert.equal(FAMILY, "yolo26");
  assert.equal(ARCHITECTURE, "YolosForObjectDetection");
  assert.equal(LICENSE_NAME, "AGPL-3.0");
  assert.equal(DEVICE, "wasm");
  assert.equal(DTYPE, "q8");
  assert.equal(INPUT_SIZE, 640);
  assert.equal(NUM_QUERIES, 300);
  assert.equal(NUM_CLASSES, 80);
  assert.equal(Q8_SIZE_MB, 2.85);
  assert.equal(Q8_BYTES, 2851929);
  assert.equal(FP16_SIZE_MB, 4.98);
  assert.equal(FP32_SIZE_MB, 9.89);
  assert.equal(EDGETAM_WEBGPU_SIZE_MB, 20.59);
  assert.equal(EDGETAM_WASM_SIZE_MB, 31.08);
  assert.equal(DETECTION_FLOOR, 0.15);
  assert.equal(DEFAULT_THRESHOLD, 0.35);
  assert.equal(DEFAULT_DEDUP_IOU, 0.65);

  assert.ok(PRESET_IMAGES.length >= 6);
  const manifest = JSON.parse(fs.readFileSync(path.join(ROOT, "media/manifest.json"), "utf8"));
  const manifestById = new Map(manifest.assets.map((a) => [a.id, a]));
  for (const p of PRESET_IMAGES) {
    assert.match(p.repoPath, /^media\/assets\/[a-z0-9-]+\.jpg$/);
    assert.equal(fs.existsSync(path.join(ROOT, p.repoPath)), true, `Missing asset ${p.repoPath}`);
    const m = manifestById.get(p.id);
    assert.ok(m, `Preset ${p.id} must exist in media/manifest.json`);
    assert.equal(p.width, m.width);
    assert.equal(p.height, m.height);
    assert.equal(p.license, m.licenseName);
  }
});

test("clampBox clamps negative and out-of-frame YolosForObjectDetection boxes cleanly", () => {
  // Real-world YOLO26n gotcha: wide 'bed' box returning xmin: -24 on 1200x1600 photo
  const clamped = clampBox({ xmin: -24, ymin: 410, xmax: 1230, ymax: 1620 }, 1200, 1600);
  assert.ok(clamped);
  assert.equal(clamped.wasClamped, true);
  assert.deepEqual(clamped.box, { xmin: 0, ymin: 410, xmax: 1200, ymax: 1600 });
  assert.deepEqual(clamped.rawBox, { xmin: -24, ymin: 410, xmax: 1230, ymax: 1620 });
  assert.deepEqual(clamped.normBox, [0, 410 / 1600, 1, 1]);

  // Inverted coordinates still normalize cleanly
  const inv = clampBox({ xmin: 300, ymin: 400, xmax: 100, ymax: 200 }, 500, 500);
  assert.ok(inv);
  assert.equal(inv.wasClamped, false);
  assert.deepEqual(inv.box, { xmin: 100, ymin: 200, xmax: 300, ymax: 400 });

  // Zero-width or completely out-of-frame returns null
  assert.equal(clampBox({ xmin: -50, ymin: 10, xmax: -5, ymax: 100 }, 500, 500), null);
  assert.equal(clampBox({ xmin: 10, ymin: 10, xmax: 10, ymax: 100 }, 500, 500), null);
  assert.equal(clampBox({ xmin: 0, ymin: 0, xmax: 50, ymax: 50 }, 0, 500), null);
});

test("same-class IoU dedup suppresses overlapping duplicates while preserving distinct classes", () => {
  const a = { xmin: 60, ymin: 90, xmax: 1080, ymax: 1450 };
  const b = { xmin: 65, ymin: 95, xmax: 1075, ymax: 1445 };
  assert.ok(computeBoxIoU(a, b) > 0.95);

  const raw = [
    { label: "cat", score: 0.9998, box: { xmin: 63, ymin: 94, xmax: 1079, ymax: 1452 } },
    { label: "cat", score: 0.9996, box: { xmin: 66, ymin: 96, xmax: 1076, ymax: 1448 } }, // duplicate fp16 cat
    { label: "bed", score: 0.8797, box: { xmin: -24, ymin: 400, xmax: 1215, ymax: 1600 } }, // out-of-bounds bed
    { label: "dog", score: 0.55, box: { xmin: 63, ymin: 94, xmax: 1079, ymax: 1452 } }, // different class same box
    { label: "cup", score: 0.20, box: { xmin: 10, ymin: 10, xmax: 80, ymax: 90 } }, // below threshold
  ];

  const withDedup = postProcessDetections(raw, 1200, 1600, {
    threshold: 0.35,
    dedupIou: 0.65,
    enableDedup: true,
  });
  assert.equal(withDedup.rawCount, 5);
  assert.equal(withDedup.clampedCount, 1);
  assert.equal(withDedup.clampedAboveThreshold, 1);
  assert.equal(withDedup.detections.length, 3);
  assert.equal(withDedup.suppressed.length, 1);
  assert.equal(withDedup.detections[0].label, "cat");
  assert.equal(withDedup.detections[1].label, "bed");
  assert.equal(withDedup.detections[1].box.xmin, 0);
  assert.equal(withDedup.detections[2].label, "dog");

  // With dedup disabled, both overlapping 'cat' boxes survive
  const withoutDedup = postProcessDetections(raw, 1200, 1600, {
    threshold: 0.35,
    enableDedup: false,
  });
  assert.equal(withoutDedup.detections.length, 4);
  assert.equal(withoutDedup.suppressed.length, 0);

  // Direct dedupSameClassDetections unit check
  const direct = dedupSameClassDetections(
    [
      { label: "pizza", score: 0.99, box: { xmin: 100, ymin: 100, xmax: 500, ymax: 400 } },
      { label: "pizza", score: 0.92, box: { xmin: 105, ymin: 102, xmax: 498, ymax: 398 } },
    ],
    { iouThreshold: 0.65 },
  );
  assert.equal(direct.kept.length, 1);
  assert.equal(direct.suppressed.length, 1);
});

test("COCO class histogram and batch inventory aggregation summarize multi-photo rolls accurately", () => {
  const counts = aggregateClassCounts([
    { label: "person", score: 0.9 },
    { label: "person", score: 0.7 },
    { label: "bicycle", score: 0.85 },
  ]);
  assert.equal(counts[0].label, "person");
  assert.equal(counts[0].count, 2);
  assert.ok(Math.abs(counts[0].avgScore - 0.8) < 1e-6);
  assert.equal(counts[1].label, "bicycle");

  const inv = aggregateBatchInventory([
    {
      id: "obj-cat",
      name: "Cat on Sofa",
      width: 1200,
      height: 1600,
      ms: 210,
      detections: [
        { label: "cat", score: 0.9998, wasClamped: false },
        { label: "bed", score: 0.8797, wasClamped: true },
      ],
    },
    {
      id: "food-pizza",
      name: "Pizza Plate",
      width: 1280,
      height: 960,
      ms: 151,
      detections: [
        { label: "pizza", score: 0.99, wasClamped: false },
        { label: "dining table", score: 0.995, wasClamped: true },
      ],
    },
  ]);
  assert.equal(inv.totalPhotos, 2);
  assert.equal(inv.totalDetections, 4);
  assert.equal(inv.uniqueClasses, 4);
  assert.equal(inv.photoRows[0].clampedCount, 1);
  assert.equal(inv.photoRows[1].ms, 151);
});

test("tripwire rect & polygon intersection logic flags entering objects accurately", () => {
  const rect = normalizeZoneRect({ x1: 0.8, y1: 0.7, x2: 0.2, y2: 0.2 });
  assert.deepEqual(rect, { type: "rect", x1: 0.2, y1: 0.2, x2: 0.8, y2: 0.7 });
  assert.equal(normalizeZoneRect({ x1: 0.5, y1: 0.5, x2: 0.51, y2: 0.51 }), null);

  const inRect = boxIntersectsRect([0.3, 0.3, 0.6, 0.6], rect);
  assert.equal(inRect.intersects, true);
  assert.equal(inRect.centroidInside, true);
  assert.equal(inRect.overlapRatio, 1);

  const outRect = boxIntersectsRect([0.01, 0.01, 0.1, 0.1], rect);
  assert.equal(outRect.intersects, false);

  const diamond = ZONE_PRESETS.find((z) => z.type === "polygon");
  assert.equal(pointInPolygon({ x: 0.5, y: 0.5 }, diamond.points), true);
  assert.equal(pointInPolygon({ x: 0.05, y: 0.05 }, diamond.points), false);

  const inPoly = boxIntersectsPolygon([0.4, 0.4, 0.6, 0.6], diamond.points);
  assert.equal(inPoly.intersects, true);
  assert.equal(inPoly.centroidInside, true);

  const outPoly = boxIntersectsPolygon([0.0, 0.0, 0.1, 0.1], diamond.points);
  assert.equal(outPoly.intersects, false);

  const dets = [
    { label: "cat", score: 0.99, normBox: [0.3, 0.3, 0.6, 0.6] },
    { label: "cup", score: 0.7, normBox: [0.01, 0.01, 0.1, 0.1] },
  ];
  const resAll = evaluateTripwireZone(dets, rect, { triggerMode: "overlap", minOverlap: 0.05 });
  assert.equal(resAll.triggered, true);
  assert.equal(resAll.hitCount, 1);
  assert.equal(resAll.hits[0].label, "cat");

  const resWatchDog = evaluateTripwireZone(dets, rect, { watchClasses: ["dog"] });
  assert.equal(resWatchDog.triggered, false);
  assert.equal(resWatchDog.hitCount, 0);
});

test("eventToNorm maps fitted-rect canvas coordinates without object-fit offset", () => {
  // Exact aspect
  const exact = {
    width: 1200,
    height: 1600,
    getBoundingClientRect: () => ({ left: 100, top: 50, width: 300, height: 400 }),
  };
  const pe = eventToNorm(exact, { clientX: 250, clientY: 250 });
  assert.ok(Math.abs(pe.x - 0.5) < 1e-6);
  assert.ok(Math.abs(pe.y - 0.5) < 1e-6);

  // Pillarboxed portrait inside wider box (content is 300x400 centered at x=[150, 450])
  const pillar = {
    width: 1200,
    height: 1600,
    getBoundingClientRect: () => ({ left: 0, top: 0, width: 600, height: 400 }),
  };
  const pl = eventToNorm(pillar, { clientX: 150, clientY: 200 });
  assert.ok(Math.abs(pl.x - 0) < 1e-6);
  assert.ok(Math.abs(pl.y - 0.5) < 1e-6);

  // Letterboxed landscape inside square box (content is 400x200 centered at y=[100, 300])
  const letter = {
    width: 1600,
    height: 800,
    getBoundingClientRect: () => ({ left: 10, top: 20, width: 400, height: 400 }),
  };
  const pt = eventToNorm(letter, { clientX: 210, clientY: 120 });
  assert.ok(Math.abs(pt.x - 0.5) < 1e-6);
  assert.ok(Math.abs(pt.y - 0) < 1e-6);
});

test("createCamGuard aborts stale getUserMedia via _startGen and stops tracks on pagehide", async () => {
  const listeners = new Map();
  const fakeWin = {
    addEventListener(type, fn) { listeners.set(type, fn); },
    removeEventListener(type) { listeners.delete(type); },
    fire(type) { listeners.get(type)?.(); },
  };

  let resolveFirst;
  let callCount = 0;
  const stoppedTracks = [];
  const makeStream = (id) => {
    let stopped = false;
    return {
      id,
      getTracks: () => [
        {
          stop() {
            if (!stopped) {
              stopped = true;
              stoppedTracks.push(id);
            }
          },
        },
      ],
    };
  };

  const guard = createCamGuard({
    win: fakeWin,
    getUserMedia: () => {
      callCount += 1;
      const sid = `stream-${callCount}`;
      if (callCount === 1) {
        return new Promise((r) => {
          resolveFirst = () => r(makeStream(sid));
        });
      }
      return Promise.resolve(makeStream(sid));
    },
  });

  const fakeVideo = { srcObject: null, paused: false, pause() { this.paused = true; }, async play() {} };

  // Start #1 pending, then stop() before it resolves -> late stream-1 must be aborted & tracks stopped!
  const p1 = guard.start(fakeVideo);
  guard.stop();
  resolveFirst();
  const r1 = await p1;
  assert.equal(r1.aborted, true);
  assert.deepEqual(stoppedTracks, ["stream-1"]);
  assert.equal(fakeVideo.srcObject, null);

  // Start #2 succeeds, then pagehide stops tracks & detaches srcObject
  const r2 = await guard.start(fakeVideo);
  assert.equal(r2.aborted, false);
  assert.equal(guard.isActive, true);
  assert.equal(fakeVideo.srcObject.id, "stream-2");

  fakeWin.fire("pagehide");
  assert.equal(guard.isActive, false);
  assert.deepEqual(stoppedTracks, ["stream-1", "stream-2"]);
  assert.equal(fakeVideo.srcObject, null);

  // Start #3: videoEl.play() rejects -> tracks stopped, activeStream/srcObject cleared, error rethrown
  const failingVideo = {
    srcObject: null,
    pause() {},
    async play() {
      throw new Error("NotAllowedError: play blocked");
    },
  };
  await assert.rejects(guard.start(failingVideo), /NotAllowedError/);
  assert.equal(guard.isActive, false);
  assert.equal(failingVideo.srcObject, null);
  assert.equal(stoppedTracks.length, 3);

  // Start #4: stop() called while videoEl.play() is pending and then rejects -> aborted cleanly & tracks stopped
  let rejectPlay;
  const abortPlayVideo = {
    srcObject: null,
    pause() {},
    play() {
      return new Promise((_, rej) => {
        rejectPlay = () => rej(new Error("AbortError"));
      });
    },
  };
  const p4 = guard.start(abortPlayVideo);
  await Promise.resolve();
  guard.stop();
  rejectPlay();
  const r4 = await p4;
  assert.equal(r4.aborted, true);
  assert.equal(guard.isActive, false);
  assert.equal(abortPlayVideo.srcObject, null);
  assert.equal(stoppedTracks.length, 4);

  guard.destroy();
});

test("0x0 guard, alpha white-flatten, mask metrics, formula-safe CSV, and AGPL-3.0 JSON exports", () => {
  assert.equal(validateImageDimensions(0, 0).ok, false);
  assert.equal(validateImageDimensions(640, 0).ok, false);
  assert.equal(validateImageDimensions(640, 480).ok, true);

  const bounded = computeBoundedDimensions(1600, 800, 640);
  assert.deepEqual({ w: bounded.width, h: bounded.height }, { w: 640, h: 320 });

  const rgb = flattenRgbaToWhiteRgb(new Uint8ClampedArray([0, 0, 0, 0, 255, 0, 0, 128]), 2, 1);
  assert.deepEqual(Array.from(rgb.slice(0, 3)), [255, 255, 255]);
  assert.equal(rgb[3], 255);
  assert.ok(rgb[4] >= 126 && rgb[4] <= 128);

  const m = computeMaskMetrics(new Uint8Array([0, 1, 1, 0]), 2, 2);
  assert.equal(m.areaPx, 2);
  assert.equal(m.coveragePct, 50);

  // Formula-injection neutralization (/^[\t\r\n ]*[=+\-@]|^[\t\r\n]/)
  assert.equal(escapeCsvCell("=SUM(A1)"), "'=SUM(A1)");
  assert.equal(escapeCsvCell(" +cmd"), "' +cmd");
  assert.equal(escapeCsvCell("-10"), "'-10");
  assert.equal(escapeCsvCell("@evil"), "'@evil");
  assert.equal(escapeCsvCell("\t=1"), "'\t=1");
  assert.equal(escapeCsvCell("\r\n=1"), "\"'\r\n=1\"");
  assert.equal(escapeCsvCell('a,"b"'), '"a,""b"""');

  const csv = formatExportCsv([{ name: "=1+1", count: 3 }], ["name", "count"]);
  assert.equal(csv, "name,count\r\n'=1+1,3\r\n");

  const json = JSON.parse(formatExportJson({ totalObjects: 4 }));
  assert.equal(json.model, "yolo26n-detection");
  assert.equal(json.upstreamModel, "Ultralytics/YOLO26");
  assert.equal(json.onnxRepo, "onnx-community/yolo26n-ONNX");
  assert.equal(json.license, "AGPL-3.0");
  assert.equal(json.totalObjects, 4);
});

// ── Fake Worker for FIFO & Lifecycle Tests ───────────────────────────────────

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

test("Yolo26Engine enforces FIFO detect, buffer cloning, coalesced load, error teardown, and immediate-reject dispose", async () => {
  const spawned = [];
  const engine = new Yolo26Engine({
    workerFactory: () => {
      const w = createFakeWorker();
      spawned.push(w);
      return w;
    },
  });

  // Coalesced load
  const l1 = engine.load(null, { dtype: "q8" });
  const l2 = engine.load(null, { dtype: "q8" });
  assert.equal(spawned.length, 1);
  assert.equal(spawned[0].posted.filter((x) => x.msg.type === "load").length, 1);

  // Load-phase error tears down worker cleanly
  spawned[0].emit("message", { data: { type: "error", id: null, message: "ONNX fetch 503" } });
  await assert.rejects(l1, /ONNX fetch 503/);
  await assert.rejects(l2, /ONNX fetch 503/);
  assert.equal(spawned[0].terminated, true);
  assert.equal(engine.worker, null);

  // Retry spawns fresh worker #2
  const retry = engine.load(null, { dtype: "q8" });
  assert.equal(spawned.length, 2);
  const loadId = spawned[1].posted[0].msg.loadId;
  spawned[1].emit("message", { data: { type: "ready", device: "wasm", dtype: "q8", sizeMB: 2.85, loadId } });
  const info = await retry;
  assert.equal(info.sizeMB, 2.85);

  // FIFO detect + RGB buffer cloning
  const callerRgb = new Uint8ClampedArray([1, 2, 3, 4, 5, 6]);
  const d1 = engine.detect({ rgb: callerRgb, width: 2, height: 1, threshold: 0.15 });
  const d2 = engine.detect({ rgb: callerRgb, width: 2, height: 1, threshold: 0.15 });
  const sent1 = spawned[1].posted.filter((x) => x.msg.type === "detect");
  assert.equal(sent1.length, 1);
  assert.notEqual(sent1[0].msg.rgb.buffer, callerRgb.buffer);

  spawned[1].emit("message", {
    data: {
      type: "result",
      id: sent1[0].msg.id,
      ms: 151,
      detections: [{ label: "cat", score: 0.9998, box: { xmin: 0, ymin: 0, xmax: 2, ymax: 1 } }],
    },
  });
  const res1 = await d1;
  assert.equal(res1.detections[0].label, "cat");
  assert.equal(spawned[1].posted.filter((x) => x.msg.type === "detect").length, 2);

  // Immediate-reject dispose
  engine.dispose("Manual release");
  await assert.rejects(d2, /Manual release/);
  assert.equal(spawned[1].terminated, true);
  assert.equal(engine.worker, null);

  // messageerror teardown
  const l3 = engine.load(null, { dtype: "q8" });
  spawned[2].emit("messageerror", {});
  await assert.rejects(l3, /unreadable message/);
  assert.equal(spawned[2].terminated, true);
});

test("EdgeTamStageClient reuses EdgeTAM worker with FIFO embed/segment and immediate-reject dispose", async () => {
  const spawned = [];
  const client = new EdgeTamStageClient({
    workerFactory: () => {
      const w = createFakeWorker();
      spawned.push(w);
      return w;
    },
  });

  const lp = client.load(null, { backend: "auto" });
  assert.equal(spawned.length, 1);
  const loadId = spawned[0].posted[0].msg.loadId;
  spawned[0].emit("message", {
    data: { type: "ready", device: "wasm", dtypeLabel: "fp16 enc + fp32 dec", sizeMB: 31.08, loadId },
  });
  const info = await lp;
  assert.equal(info.sizeMB, 31.08);

  const rgb = new Uint8ClampedArray([10, 20, 30, 40, 50, 60]);
  const e1 = client.embed({ imageKey: "cat", rgb, width: 2, height: 1 });
  const s1 = client.segment({ box: [0.1, 0.1, 0.9, 0.9] });
  assert.equal(spawned[0].posted.filter((x) => x.msg.type === "embed" || x.msg.type === "segment").length, 1);

  const embId = spawned[0].posted.find((x) => x.msg.type === "embed").msg.id;
  spawned[0].emit("message", { data: { type: "embedded", id: embId, ms: 312 } });
  const embRes = await e1;
  assert.equal(embRes.ms, 312);

  client.dispose("Stage 2 released");
  await assert.rejects(s1, /Stage 2 released/);
  assert.equal(spawned[0].terminated, true);
});

test("all 5 routes, worker, controller, and manifests satisfy static invariants and schemas", () => {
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

  // Zero bundled rasters/audio & no acceptance.json
  const mediaExt = /\.(png|jpe?g|webp|avif|gif|bmp|wav|mp3|ogg|flac|m4a|webm|opus|aac|mp4)$/i;
  assert.deepEqual(allFiles.filter((f) => mediaExt.test(f)), []);
  assert.equal(fs.existsSync(path.join(MODEL_DIR, "acceptance.json")), false);

  for (const f of allFiles) {
    const src = fs.readFileSync(f, "utf8");
    // Zero non-semver @huggingface/transformers@ markers anywhere
    assert.doesNotMatch(
      src,
      /@huggingface\/transformers@(?![0-9]+\.[0-9]+\.[0-9]+(?:\/|[\s"'<>`]|$))/,
      `Non-semver @huggingface/transformers@ marker in ${path.relative(ROOT, f)}`,
    );
    if (/\.(html|js|mjs)$/.test(f)) {
      assert.doesNotMatch(src, /\.innerHTML\b/, `${path.relative(ROOT, f)} must not use .innerHTML`);
      for (const re of NON_LITERAL_STAGE_PATTERNS) {
        re.lastIndex = 0;
        assert.doesNotMatch(src, re, `Non-literal stage pattern ${re} in ${path.relative(ROOT, f)}`);
      }
    }
  }

  // Zero raw hex in yolo26.js
  const controllerSrc = fs.readFileSync(path.join(MODEL_DIR, "yolo26.js"), "utf8");
  assert.doesNotMatch(controllerSrc, /#[0-9a-fA-F]{3,8}\b/, "yolo26.js must contain zero raw hex colors");
  assert.match(controllerSrc, /new URL\("\.\.\/edgetam-segmentation\/worker\.js",\s*import\.meta\.url\)/);

  // Worker checks: shared ../../lib/webai.js (NO local pin override!), literal repo ID, epochs, opQueue, pipe.dispose?.()
  const workerSrc = fs.readFileSync(path.join(MODEL_DIR, "worker.js"), "utf8");
  assert.match(workerSrc, /from "\.\.\/\.\.\/lib\/webai\.js"/);
  assert.doesNotMatch(workerSrc, /@huggingface\/transformers@/, "worker.js must use shared ../../lib/webai.js, no local pin");
  assert.match(workerSrc, /pipeline\("object-detection",\s*"onnx-community\/yolo26n-ONNX"/);
  assert.match(workerSrc, /let opQueue = Promise\.resolve\(\)/);
  assert.match(workerSrc, /loadingPromise/);
  assert.match(workerSrc, /loadEpoch/);
  assert.match(workerSrc, /disposeEpoch/);
  assert.match(workerSrc, /cancelledByEpoch/);
  assert.match(workerSrc, /dispose\?\.\(\)/);
  // Ensure myDisposeEpoch is captured before ensureLoaded and myLoadEpoch after ensureLoaded in detectImage
  assert.match(
    workerSrc,
    /const myDisposeEpoch = disposeEpoch;[\s\S]*?await ensureLoaded\([\s\S]*?const myLoadEpoch = loadEpoch;/,
  );

  // All 5 routes structural checks
  const routes = [
    { rel: "models/yolo26n-detection/index.html", canonical: "https://webai.show/models/yolo26n-detection/" },
    { rel: "models/yolo26n-detection/basics/index.html", canonical: "https://webai.show/models/yolo26n-detection/basics/" },
    { rel: "models/yolo26n-detection/practical/index.html", canonical: "https://webai.show/models/yolo26n-detection/practical/" },
    { rel: "models/yolo26n-detection/wild/index.html", canonical: "https://webai.show/models/yolo26n-detection/wild/" },
    { rel: "models/yolo26n-detection/multi-model/index.html", canonical: "https://webai.show/models/yolo26n-detection/multi-model/" },
  ];

  for (const { rel, canonical } of routes) {
    const html = fs.readFileSync(path.join(ROOT, rel), "utf8");
    assert.ok(html.includes(`rel="canonical" href="${canonical}"`), `${rel} missing canonical URL`);
    assert.match(html, /<nav class="crumbs"/, `${rel} missing .crumbs`);
    assert.match(html, /<main[\s>]/, `${rel} missing <main>`);
    assert.match(html, /class="ladder-nav"/, `${rel} missing .ladder-nav`);
    assert.match(html, /createModelLoader\(/, `${rel} must use shared createModelLoader`);
    assert.match(html, /modelId:\s*"onnx-community\/yolo26n-ONNX"/, `${rel} missing literal YOLO26n modelId`);
    assert.match(html, /public\/styles\.css/, `${rel} missing public/styles.css`);
    assert.equal(
      [...html.matchAll(/<script[^>]+public\/image-credit\.js/g)].length,
      1,
      `${rel} must include image-credit.js exactly once`,
    );
    assert.match(html, /AGPL-3\.0/, `${rel} must display AGPL-3.0 prominently`);
    assert.match(html, /min-block-size:\s*44px/, `${rel} missing min-block-size: 44px`);
    assert.match(html, /min-inline-size:\s*44px/, `${rel} missing min-inline-size: 44px`);
    assert.match(html, /input\[type="file"\][\s\S]*?inset:\s*0/, `${rel} must use full-hit-box file input`);
    assert.match(html, /classList\.toggle\("err"/, `${rel} must surface errors via .status.err`);
    assert.match(html, /onDispose:/, `${rel} must wire onDispose`);
    assert.match(html, /pagehide/, `${rel} must clean up on pagehide`);
    assert.match(html, /let imgSeq = 0/, `${rel} must guard async image loads with imgSeq`);
    assert.doesNotMatch(html, /aspect-ratio:\s*3\s*\/\s*2/i, `${rel} must not lock canvas to 3/2`);
    assert.doesNotMatch(html, /canvas\s*\{[^}]*object-fit:\s*contain/i, `${rel} must not use object-fit: contain on canvas`);
    for (const m of html.matchAll(/<style>([\s\S]*?)<\/style>/g)) {
      assert.doesNotMatch(m[1], /#[0-9a-fA-F]{3,8}\b/, `${rel} <style> must contain zero raw hex`);
    }
  }

  // Exact Show the code data-lines checks
  const workerLines = workerSrc.split("\n");
  const coreLines = fs.readFileSync(path.join(MODEL_DIR, "yolo26-core.mjs"), "utf8").split("\n");
  for (const rel of [
    "models/yolo26n-detection/index.html",
    "models/yolo26n-detection/basics/index.html",
    "models/yolo26n-detection/practical/index.html",
    "models/yolo26n-detection/wild/index.html",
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

  // Multi-model dual loader + Promise.allSettled + literal EdgeTAM modelId + shared IDB dtype key + hoisted built cleanup
  const multiHtml = fs.readFileSync(path.join(MODEL_DIR, "multi-model/index.html"), "utf8");
  assert.equal([...multiHtml.matchAll(/createModelLoader\(/g)].length, 2);
  assert.match(multiHtml, /modelId:\s*"onnx-community\/EdgeTAM-ONNX"/);
  assert.match(multiHtml, /dtype:\s*"fp16-or-fp16-fp32"/);
  assert.match(multiHtml, /const built = \[\];\s*try\s*\{[\s\S]*?catch\s*\(err\)\s*\{\s*closeOverlayBitmaps\(built\.map/);
  assert.match(multiHtml, /Promise\.allSettled/);
  assert.match(multiHtml, /detSeq/);
  assert.match(multiHtml, /segSeq/);

  // Basics precision switch recovery + Wild camStarting guards
  const basicsHtml = fs.readFileSync(path.join(MODEL_DIR, "basics/index.html"), "utf8");
  assert.match(basicsHtml, /let loaderLoaded = false;/);
  assert.match(basicsHtml, /dtypeSelect\.disabled = \(!modelReady && !loaderLoaded\) \|\| busy;/);
  assert.match(basicsHtml, /modelReady = engine\.ready;/);

  const wildHtml = fs.readFileSync(path.join(MODEL_DIR, "wild/index.html"), "utf8");
  assert.match(wildHtml, /let camStarting = false;/);
  assert.match(wildHtml, /const camBusy = camRunning \|\| camStarting;/);
  assert.match(wildHtml, /if \(aborted \|\| myLoop !== camLoopSeq \|\| !modelReady\)/);

  // Conformance & critique schema validation
  const conf = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(conf), [], "conformance.json must pass validateSuite");

  const qPath = path.join(MODEL_DIR, "_questions.json");
  if (fs.existsSync(qPath)) {
    const q = JSON.parse(fs.readFileSync(qPath, "utf8"));
    assert.deepEqual(validateCritique(q), [], "_questions.json must pass validateCritique");
    for (const fg of q.followUpGoals || []) {
      assert.equal(typeof fg.goal, "string");
      assert.ok(["additive-demo", "targeted-fix"].includes(fg.kind));
      assert.ok(["low", "medium", "high"].includes(fg.priority));
    }
  }
});
