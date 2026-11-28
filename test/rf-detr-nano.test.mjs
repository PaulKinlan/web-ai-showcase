// Unit, lifecycle, and static-contract tests for models/rf-detr-nano/ (Roboflow RF-DETR Nano).
// Browser-free, network-free.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  ARCHITECTURE,
  clampBox,
  COCO_CLASS_COUNT,
  COCO_LABELS,
  computeAreaCoverage,
  computeIou,
  DETECTION_FLOOR,
  DETR_REPO,
  DEVICE,
  DTYPE,
  escapeCsvCell,
  filterDetections,
  formatCocoJson,
  formatDetectionsCsv,
  formatYoloTxt,
  hitTestDetection,
  INPUT_SIZE,
  LICENSE,
  matchDetectionsAcrossModels,
  normalizeDetections,
  ONNX_REPO,
  SAMPLE_PHOTOS,
  SIZE_MB,
  summarizeClassCounts,
  TASK,
  UPSTREAM_MODEL,
} from "../models/rf-detr-nano/rfdetr-core.mjs";

import {
  DetrStageClient,
  loadImageElement,
  loadUploadedImage,
  RFDETR_CSS,
  RfDetrEngine,
} from "../models/rf-detr-nano/rfdetr.js";

import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");

test("clampBox clamps out-of-frame, inverted, and non-finite coordinates cleanly", () => {
  // Real RF-DETR Nano edge case: wide background box starting at xmin: -10
  const bg = clampBox({ xmin: -10, ymin: -4.5, xmax: 1230, ymax: 1615 }, 1200, 1600);
  assert.equal(bg.xmin, 0);
  assert.equal(bg.ymin, 0);
  assert.equal(bg.xmax, 1200);
  assert.equal(bg.ymax, 1600);
  assert.equal(bg.width, 1200);
  assert.equal(bg.height, 1600);
  assert.equal(bg.area, 1200 * 1600);
  assert.equal(bg.wasClamped, true);

  // Clean interior box is untouched and wasClamped === false
  const cat = clampBox({ xmin: 120, ymin: 80, xmax: 520, ymax: 680 }, 1200, 1600);
  assert.equal(cat.xmin, 120);
  assert.equal(cat.ymin, 80);
  assert.equal(cat.xmax, 520);
  assert.equal(cat.ymax, 680);
  assert.equal(cat.width, 400);
  assert.equal(cat.height, 600);
  assert.equal(cat.area, 240000);
  assert.equal(cat.wasClamped, false);

  // Inverted coordinates are normalized safely
  const inv = clampBox({ xmin: 300, ymin: 250, xmax: 100, ymax: 50 }, 500, 500);
  assert.equal(inv.xmin, 100);
  assert.equal(inv.xmax, 300);
  assert.equal(inv.ymin, 50);
  assert.equal(inv.ymax, 250);

  // Non-finite inputs degrade safely to 0 without NaN
  const nanBox = clampBox({ xmin: NaN, ymin: Infinity, xmax: 10, ymax: 20 }, 100, 100);
  assert.equal(nanBox.xmin, 0);
  assert.equal(nanBox.ymin, 0);
  assert.equal(nanBox.xmax, 10);
  assert.equal(nanBox.ymax, 20);
});

test("normalizeDetections, filterDetections, summarizeClassCounts, computeAreaCoverage, and hitTestDetection work accurately", () => {
  const raw = [
    { label: "bed", score: 0.55, box: { xmin: -10, ymin: 40, xmax: 1020, ymax: 800 } },
    { label: "cat", score: 0.9921, box: { xmin: 200, ymin: 200, xmax: 500, ymax: 600 } },
    { label: "chair", score: 0.22, box: { xmin: 800, ymin: 100, xmax: 950, ymax: 300 } },
  ];

  const norm = normalizeDetections(raw, 1000, 800);
  assert.equal(norm.length, 3);
  // Sorted descending by score
  assert.equal(norm[0].label, "cat");
  assert.equal(norm[0].id, "det-0");
  assert.equal(norm[1].label, "bed");
  assert.equal(norm[1].wasClamped, true);
  assert.equal(norm[1].box.xmin, 0);
  assert.equal(norm[1].box.xmax, 1000);
  assert.equal(norm[1].rawBox.xmin, -10);

  // Non-finite coordinates in rawBox are sanitized cleanly to 0
  const nanNorm = normalizeDetections(
    [{ label: "cat", score: 0.9, box: { xmin: NaN, ymin: Infinity, xmax: -Infinity, ymax: 120 } }],
    500,
    500,
  );
  assert.deepEqual(nanNorm[0].rawBox, { xmin: 0, ymin: 0, xmax: 0, ymax: 120 });

  // Filter threshold & class filter
  const at45 = filterDetections(norm, { threshold: 0.45 });
  assert.equal(at45.length, 2);
  const onlyCat = filterDetections(norm, { threshold: 0.15, classFilter: "cat" });
  assert.equal(onlyCat.length, 1);
  assert.equal(onlyCat[0].label, "cat");
  const setFilter = filterDetections(norm, { threshold: 0.15, classFilter: new Set(["cat", "chair"]) });
  assert.equal(setFilter.length, 2);

  // Summary counts
  const summary = summarizeClassCounts([
    { label: "person", score: 0.91, area: 1000 },
    { label: "person", score: 0.71, area: 2000 },
    { label: "cat", score: 0.99, area: 1500 },
  ]);
  assert.equal(summary[0].label, "person");
  assert.equal(summary[0].count, 2);
  assert.equal(summary[0].maxScore, 0.91);
  assert.ok(Math.abs(summary[0].meanScore - 0.81) < 1e-9);
  assert.equal(summary[1].label, "cat");

  // Exact scanline union area coverage (two overlapping 100x100 boxes shifted by 50 -> 150x100 = 15000 out of 40000 = 37.5%)
  const cov = computeAreaCoverage(
    [
      { box: { xmin: 0, ymin: 0, xmax: 100, ymax: 100 } },
      { box: { xmin: 50, ymin: 0, xmax: 150, ymax: 100 } },
    ],
    200,
    200,
  );
  assert.equal(cov.unionArea, 15000);
  assert.equal(cov.sumArea, 20000);
  assert.ok(Math.abs(cov.coveragePct - 37.5) < 1e-6);

  // hitTestDetection selects smaller foreground cat inside larger background bed
  const hitCat = hitTestDetection(300, 350, at45);
  assert.equal(hitCat.label, "cat");
  const hitBedOnly = hitTestDetection(50, 100, at45);
  assert.equal(hitBedOnly.label, "bed");
  assert.equal(hitTestDetection(50, 10, at45), null);
});

test("computeIou and matchDetectionsAcrossModels perform exact 1-to-1 same-class bipartite IoU matching", () => {
  assert.equal(
    computeIou({ xmin: 0, ymin: 0, xmax: 100, ymax: 100 }, { xmin: 0, ymin: 0, xmax: 100, ymax: 100 }),
    1,
  );
  assert.equal(
    computeIou({ xmin: 0, ymin: 0, xmax: 50, ymax: 50 }, { xmin: 60, ymin: 60, xmax: 100, ymax: 100 }),
    0,
  );
  // Half overlap: inter=50*100=5000, union=15000 -> 1/3
  const third = computeIou(
    { xmin: 0, ymin: 0, xmax: 100, ymax: 100 },
    { xmin: 50, ymin: 0, xmax: 150, ymax: 100 },
  );
  assert.ok(Math.abs(third - 1 / 3) < 1e-9);

  const rfDets = [
    { id: "rf-0", label: "cat", score: 0.99, box: { xmin: 10, ymin: 10, xmax: 110, ymax: 110 } },
    { id: "rf-1", label: "bed", score: 0.62, box: { xmin: 0, ymin: 20, xmax: 200, ymax: 200 } },
    { id: "rf-2", label: "cup", score: 0.74, box: { xmin: 300, ymin: 300, xmax: 340, ymax: 360 } },
  ];
  const detrDets = [
    { id: "d-0", label: "cat", score: 0.96, box: { xmin: 14, ymin: 12, xmax: 108, ymax: 109 } },
    // Same box as bed, DIFFERENT label ("couch") -> MUST NOT match bed!
    { id: "d-1", label: "couch", score: 0.81, box: { xmin: 0, ymin: 20, xmax: 200, ymax: 200 } },
    { id: "d-2", label: "book", score: 0.58, box: { xmin: 400, ymin: 400, xmax: 460, ymax: 440 } },
  ];

  const m = matchDetectionsAcrossModels(rfDets, detrDets, 0.5);
  assert.equal(m.matched.length, 1);
  assert.equal(m.matched[0].label, "cat");
  assert.ok(m.matched[0].iou > 0.85);
  assert.equal(m.onlyA.length, 2); // bed, cup
  assert.equal(m.onlyB.length, 2); // couch, book
  assert.ok(Math.abs(m.agreementRate - 1 / 5) < 1e-9);
});

test("formatCocoJson, formatYoloTxt, and formula-safe formatDetectionsCsv clamp coordinates and neutralize CSV formulas", () => {
  const dets = [
    { label: "cat", score: 0.9921, box: { xmin: -10, ymin: 50, xmax: 500, ymax: 550 } },
    { label: "pizza", score: 0.88, box: { xmin: 100, ymin: 100, xmax: 900, ymax: 700 } },
  ];

  // COCO JSON
  const coco = JSON.parse(
    formatCocoJson(dets, { fileName: "obj-cat.jpg", width: 800, height: 600, generatedAt: "2026-11-28T00:00:00Z" }),
  );
  assert.equal(coco.info.model, ONNX_REPO);
  assert.equal(coco.images.length, 1);
  assert.equal(coco.annotations.length, 2);
  // Clamped xmin=0, width=500, height=500
  assert.deepEqual(coco.annotations[0].bbox, [0, 50, 500, 500]);
  // Clamped xmax=800, ymax=600 -> [100, 100, 700, 500]
  assert.deepEqual(coco.annotations[1].bbox, [100, 100, 700, 500]);

  // Batch COCO JSON
  const batchCoco = JSON.parse(
    formatCocoJson([
      { fileName: "a.jpg", width: 100, height: 100, detections: [{ label: "person", score: 0.9, box: { xmin: 0, ymin: 0, xmax: 50, ymax: 50 } }] },
      { fileName: "b.jpg", width: 200, height: 200, detections: [{ label: "cat", score: 0.8, box: { xmin: 20, ymin: 20, xmax: 120, ymax: 120 } }] },
    ]),
  );
  assert.equal(batchCoco.images.length, 2);
  assert.equal(batchCoco.annotations.length, 2);
  assert.equal(batchCoco.annotations[1].image_id, 2);

  // YOLO .txt normalized to [0, 1]
  const yolo = formatYoloTxt(dets, 800, 600);
  const yoloLines = yolo.split("\n");
  assert.equal(yoloLines.length, 2);
  const catClassIdx = COCO_LABELS.indexOf("cat");
  assert.equal(yoloLines[0], `${catClassIdx} 0.312500 0.500000 0.625000 0.833333`);

  // Formula-safe RFC 4180 CSV
  assert.equal(escapeCsvCell("=SUM(A1)"), "'=SUM(A1)");
  assert.equal(escapeCsvCell("+123"), "'+123");
  assert.equal(escapeCsvCell("-5"), "'-5");
  assert.equal(escapeCsvCell("@evil"), "'@evil");
  assert.equal(escapeCsvCell("\t=CMD()"), "'\t=CMD()");
  assert.equal(escapeCsvCell("\n=1+1"), "\"'\n=1+1\"");
  assert.equal(escapeCsvCell("\nhello"), "\"'\nhello\"");
  assert.equal(escapeCsvCell("  =1+1,2"), "\"'  =1+1,2\"");
  assert.equal(escapeCsvCell('a,"b"\nc'), '"a,""b""\nc"');

  const csv = formatDetectionsCsv(
    [{ label: "=HYPERLINK(1)", score: 0.95, box: { xmin: -5, ymin: 10, xmax: 50, ymax: 60 } }],
    { imageName: "@photo,1.jpg", width: 100, height: 100 },
  );
  const csvLines = csv.split("\n");
  assert.equal(csvLines[0], "image,index,label,score,xmin,ymin,xmax,ymax,width,height,area_pct");
  assert.ok(csvLines[1].startsWith('"\'@photo,1.jpg",1,\'=HYPERLINK(1),0.9500,0,10,50,60,50,50,25.00'));
});

test("model metadata and curated SAMPLE_PHOTOS align with image-provenance/ledger.json", () => {
  assert.equal(UPSTREAM_MODEL, "roboflow/rf-detr");
  assert.equal(ONNX_REPO, "onnx-community/rfdetr_nano-ONNX");
  assert.equal(DETR_REPO, "Xenova/detr-resnet-50");
  assert.equal(TASK, "object-detection");
  assert.equal(ARCHITECTURE, "RFDetrForObjectDetection");
  assert.equal(LICENSE, "Apache-2.0");
  assert.equal(DEVICE, "wasm");
  assert.equal(DTYPE, "q8");
  assert.equal(SIZE_MB, 28.8);
  assert.equal(INPUT_SIZE, 384);
  assert.equal(DETECTION_FLOOR, 0.15);
  assert.equal(COCO_CLASS_COUNT, 80);
  assert.equal(COCO_LABELS.length, 80);
  assert.ok(SAMPLE_PHOTOS.length >= 6);

  const ledger = JSON.parse(fs.readFileSync(path.join(ROOT, "image-provenance/ledger.json"), "utf8"));
  for (const s of SAMPLE_PHOTOS) {
    assert.ok(fs.existsSync(path.join(ROOT, s.path)), `missing sample photo on disk: ${s.path}`);
    assert.ok(
      ledger.entries.some((e) => e.paths.includes(s.path) && e.provenance?.kind === "licensed"),
      `${s.path} must map to a licensed entry in image-provenance/ledger.json`,
    );
  }
});

test("RfDetrEngine and DetrStageClient enforce FIFO queues, coalesced load, worker-identity guards, error/load-error teardown, and clean dispose", async () => {
  class MockWorker {
    constructor(url) {
      this.url = String(url);
      this.listeners = new Map();
      this.posted = [];
      this.terminated = 0;
    }
    addEventListener(type, fn) {
      this.listeners.set(type, fn);
    }
    postMessage(msg) {
      this.posted.push(msg);
    }
    terminate() {
      this.terminated += 1;
    }
    emit(type, evt) {
      this.listeners.get(type)?.(evt);
    }
  }

  // --- 1) RfDetrEngine lifecycle ---
  const rfWorkers = [];
  const rf = new RfDetrEngine({
    workerFactory: (url) => {
      const w = new MockWorker(url);
      rfWorkers.push(w);
      return w;
    },
  });

  // Coalesce concurrent load() calls
  const l1 = rf.load();
  const l2 = rf.load();
  assert.equal(rfWorkers.length, 1);
  assert.equal(rfWorkers[0].posted.filter((m) => m.type === "load").length, 1);

  // Load-phase { type: "error" } tears down worker and rejects all load waiters
  rfWorkers[0].emit("message", { data: { type: "error", message: "HTTP 503 fetching model_quantized.onnx" } });
  await assert.rejects(l1, /HTTP 503/);
  await assert.rejects(l2, /HTTP 503/);
  assert.equal(rfWorkers[0].terminated, 1);
  assert.equal(rf.worker, null);
  assert.equal(rf.ready, false);

  // Retry spawns fresh worker #2; stale messages from worker #1 ignored by worker-identity guard
  const lRetry = rf.load();
  assert.equal(rfWorkers.length, 2);
  rfWorkers[0].emit("message", { data: { type: "ready", device: "stale", dtype: "fp16" } });
  assert.equal(rf.ready, false);

  rfWorkers[1].emit("message", { data: { type: "ready", device: "wasm", dtype: "q8" } });
  const info = await lRetry;
  assert.deepEqual(info, { device: "wasm", dtype: "q8" });
  assert.equal(rf.ready, true);

  // FIFO outbound queue (strictly 1 detect posted in flight) + unmatched msg.id isolation + box clamping
  const d1 = rf.detect("img1.jpg", { width: 1000, height: 800 });
  const d2 = rf.detect("img2.jpg", { width: 1000, height: 800 });
  const d3 = rf.detect("img3.jpg", { width: 1000, height: 800 });
  const posts1 = rfWorkers[1].posted.filter((m) => m.type === "detect");
  assert.equal(posts1.length, 1);
  assert.equal(posts1[0].image, "img1.jpg");

  // Unmatched result/error id must NOT resolve/reject d1 or advance queue
  rfWorkers[1].emit("message", { data: { type: "result", id: 99999, detections: [], ms: 1 } });
  rfWorkers[1].emit("message", { data: { type: "error", id: 88888, message: "stale" } });
  assert.equal(rfWorkers[1].posted.filter((m) => m.type === "detect").length, 1);

  // Resolve d1 with negative xmin -> automatically clamped to 0!
  rfWorkers[1].emit("message", {
    data: {
      type: "result",
      id: posts1[0].id,
      detections: [{ label: "bed", score: 0.6, box: { xmin: -12, ymin: 20, xmax: 1050, ymax: 700 } }],
      ms: 812,
      device: "wasm",
      dtype: "q8",
    },
  });
  const res1 = await d1;
  assert.equal(res1.ms, 812);
  assert.equal(res1.detections[0].box.xmin, 0);
  assert.equal(res1.detections[0].box.xmax, 1000);
  assert.equal(res1.detections[0].wasClamped, true);

  // Now d2 dispatched (and still not d3)
  const posts2 = rfWorkers[1].posted.filter((m) => m.type === "detect");
  assert.equal(posts2.length, 2);
  assert.equal(posts2[1].image, "img2.jpg");

  // dispose() immediately rejects in-flight d2 AND queued d3 and terminates worker
  rf.dispose("Released mid-run");
  await assert.rejects(d2, /Released mid-run/);
  await assert.rejects(d3, /Released mid-run/);
  assert.equal(rfWorkers[1].terminated, 1);
  assert.equal(rf.worker, null);

  // Worker "error" and "messageerror" events also tear down cleanly
  const l3 = rf.load();
  rfWorkers[2].emit("error", { message: "WASM crash" });
  await assert.rejects(l3, /WASM crash/);
  assert.equal(rfWorkers[2].terminated, 1);

  const l4 = rf.load();
  rfWorkers[3].emit("message", { data: { type: "ready", device: "wasm", dtype: "q8" } });
  await l4;
  const d4 = rf.detect("img4.jpg");
  rfWorkers[3].emit("messageerror", {});
  await assert.rejects(d4, /deserialization/i);
  assert.equal(rfWorkers[3].terminated, 1);

  // --- 2) DetrStageClient lifecycle (reuses detr-object-detection/worker.js) ---
  const detrWorkers = [];
  const detr = new DetrStageClient({
    workerFactory: (url) => {
      const w = new MockWorker(url);
      detrWorkers.push(w);
      return w;
    },
  });
  const dl1 = detr.load();
  const dl2 = detr.load();
  assert.equal(detrWorkers.length, 1);
  assert.match(detrWorkers[0].url, /detr-object-detection\/worker\.js$/);
  assert.equal(detrWorkers[0].posted.filter((m) => m.type === "load").length, 1);

  detrWorkers[0].emit("message", { data: { type: "error", message: "DETR load failed" } });
  await assert.rejects(dl1, /DETR load failed/);
  await assert.rejects(dl2, /DETR load failed/);
  assert.equal(detrWorkers[0].terminated, 1);

  const dlRetry = detr.load();
  detrWorkers[1].emit("message", { data: { type: "ready", device: "wasm" } });
  await dlRetry;
  // Already ready -> zero redundant load posts (critical because detr worker doesn't re-emit ready)
  await detr.load();
  assert.equal(detrWorkers[1].posted.filter((m) => m.type === "load").length, 1);

  const dr1 = detr.detect("cat.jpg", { width: 1200, height: 1600 });
  const dr2 = detr.detect("pizza.jpg", { width: 1280, height: 960 });
  const rPosts1 = detrWorkers[1].posted.filter((m) => m.type === "run");
  assert.equal(rPosts1.length, 1);
  assert.equal(rPosts1[0].image, "cat.jpg");

  detrWorkers[1].emit("message", {
    data: {
      type: "result",
      id: rPosts1[0].id,
      detections: [{ label: "cat", score: 0.99, box: { xmin: 100, ymin: 200, xmax: 900, ymax: 1400 } }],
      ms: 1420,
      device: "wasm",
    },
  });
  const dres1 = await dr1;
  assert.equal(dres1.detections[0].label, "cat");
  assert.equal(detrWorkers[1].posted.filter((m) => m.type === "run").length, 2);

  detr.dispose("Stage 2 cleared");
  await assert.rejects(dr2, /Stage 2 cleared/);
  assert.equal(detrWorkers[1].terminated, 1);
});

test("RfDetrEngine and DetrStageClient recover cleanly from synchronous worker.postMessage throws inside _pumpQueue", async () => {
  class ThrowingWorker {
    constructor() {
      this.listeners = new Map();
      this.posted = [];
      this.failFirstRun = true;
    }
    addEventListener(type, fn) {
      this.listeners.set(type, fn);
    }
    postMessage(msg) {
      if ((msg.type === "detect" || msg.type === "run") && this.failFirstRun) {
        this.failFirstRun = false;
        throw new Error("DataCloneError: payload not cloneable");
      }
      this.posted.push(msg);
    }
    terminate() {}
    emit(type, evt) {
      this.listeners.get(type)?.(evt);
    }
  }

  // RfDetrEngine: bad first detect throws in postMessage -> rejects p1, immediately pumps p2!
  const rfW = new ThrowingWorker();
  const rf = new RfDetrEngine({ workerFactory: () => rfW });
  const lp = rf.load();
  rfW.emit("message", { data: { type: "ready", device: "wasm", dtype: "q8" } });
  await lp;

  const p1 = rf.detect("bad-payload");
  const p2 = rf.detect("good-payload.jpg");
  await assert.rejects(p1, /DataCloneError/);
  const goodPost = rfW.posted.find((m) => m.type === "detect");
  assert.ok(goodPost && goodPost.image === "good-payload.jpg", "second queued detect pumped immediately after postMessage throw");
  rfW.emit("message", { data: { type: "result", id: goodPost.id, detections: [], ms: 12, device: "wasm", dtype: "q8" } });
  const r2 = await p2;
  assert.equal(r2.ms, 12);

  // DetrStageClient: same synchronous postMessage throw recovery
  const dW = new ThrowingWorker();
  const detr = new DetrStageClient({ workerFactory: () => dW });
  const dlp = detr.load();
  dW.emit("message", { data: { type: "ready", device: "wasm" } });
  await dlp;

  const dp1 = detr.detect("bad-payload");
  const dp2 = detr.detect("good-detr.jpg");
  await assert.rejects(dp1, /DataCloneError/);
  const goodDetrPost = dW.posted.find((m) => m.type === "run");
  assert.ok(goodDetrPost && goodDetrPost.image === "good-detr.jpg", "second queued DETR run pumped immediately after postMessage throw");
  dW.emit("message", { data: { type: "result", id: goodDetrPost.id, detections: [], ms: 20, device: "wasm" } });
  assert.equal((await dp2).ms, 20);
});

test("loadImageElement rejects zero-dimension images and loadUploadedImage flattens alpha onto opaque white", async () => {
  // Zero-dimension rejection in loadImageElement
  class ZeroDimImage {
    set src(_v) {
      this.naturalWidth = 0;
      this.naturalHeight = 0;
      queueMicrotask(() => this.onload?.());
    }
  }
  await assert.rejects(
    loadImageElement("data:image/svg+xml,<svg/>", { ImageCtor: ZeroDimImage }),
    /zero intrinsic dimensions/i,
  );

  // loadUploadedImage flattens onto opaque rgb(255 255 255) canvas before drawImage & exports PNG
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
        drawImage(_img, x, y, w, h) {
          ops.push(["drawImage", x, y, w, h]);
        },
      };
    },
    toDataURL(mime) {
      ops.push(["toDataURL", mime]);
      return "data:image/png;base64,OPAQUE_WHITE_PNG";
    },
  };

  const decodedInputs = [];
  const res = await loadUploadedImage(
    { name: "transparent.png" },
    {
      readDataUrl: async () => "data:image/png;base64,RAW_ALPHA_PNG",
      decodeImage: async (url) => {
        decodedInputs.push(url);
        return { naturalWidth: 320, naturalHeight: 240, src: url };
      },
      createCanvas: () => fakeCanvas,
    },
  );
  assert.equal(res.width, 320);
  assert.equal(res.height, 240);
  assert.equal(res.dataUrl, "data:image/png;base64,OPAQUE_WHITE_PNG");
  assert.deepEqual(decodedInputs, [
    "data:image/png;base64,RAW_ALPHA_PNG",
    "data:image/png;base64,OPAQUE_WHITE_PNG",
  ]);
  assert.deepEqual(ops, [
    ["fillStyle", "rgb(255 255 255)"],
    ["fillRect", 0, 0, 320, 240],
    ["drawImage", 0, 0, 320, 240],
    ["toDataURL", "image/png"],
  ]);

  // Zero-dimension upload rejects cleanly
  await assert.rejects(
    loadUploadedImage(
      { name: "empty.svg" },
      {
        readDataUrl: async () => "data:image/svg+xml,<svg/>",
        decodeImage: async () => ({ naturalWidth: 0, naturalHeight: 0 }),
        createCanvas: () => fakeCanvas,
      },
    ),
    /zero intrinsic dimensions/i,
  );
});

test("all 5 RF-DETR Nano routes enforce design tokens, safe DOM, worker protocol, exact Show-the-code boundaries, provenance, and metadata", () => {
  const dir = path.join(ROOT, "models/rf-detr-nano");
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

  // Zero bundled raster images or audio files
  const mediaExt = /\.(png|jpe?g|webp|avif|gif|bmp|wav|mp3|ogg|flac|m4a|webm|opus|aac|mp4)$/i;
  assert.deepEqual(
    allFiles.filter((f) => mediaExt.test(f)),
    [],
    "models/rf-detr-nano/ must bundle zero raster images or audio files",
  );

  // Must NOT create a dangling acceptance.json
  assert.equal(
    fs.existsSync(path.join(dir, "acceptance.json")),
    false,
    "models/rf-detr-nano/ must not create a dangling acceptance.json",
  );

  // Zero raw hex in RFDETR_CSS and zero innerHTML in rfdetr.js
  assert.doesNotMatch(RFDETR_CSS, /#[0-9a-fA-F]{3,8}\b/, "RFDETR_CSS must use tokens only");
  const rfdetrJs = fs.readFileSync(path.join(dir, "rfdetr.js"), "utf8");
  assert.doesNotMatch(rfdetrJs, /\.innerHTML\s*=/, "rfdetr.js must never assign innerHTML");

  // Worker checks: shared webai.js pin, WASM q8, FIFO opQueue, always emits ready on load
  const workerJs = fs.readFileSync(path.join(dir, "worker.js"), "utf8");
  assert.match(workerJs, /from "\.\.\/\.\.\/lib\/webai\.js"/);
  assert.doesNotMatch(workerJs, /cdn\.jsdelivr\.net/, "worker.js must use shared TRANSFORMERS_URL from lib/webai.js");
  assert.match(workerJs, /let opQueue = Promise\.resolve\(\);/);
  assert.match(workerJs, /enqueueOp\(/);
  assert.match(workerJs, /if \(type === "load"\) \{\s*await ensureLoaded\(\);[\s\S]*?post\(\{ type: "ready", device: DEVICE, dtype: DTYPE \}\);/);

  // Pin token hygiene across all files in models/rf-detr-nano
  const pinRe = /@huggingface\/transformers@([0-9]+\.[0-9]+\.[0-9]+[^/ \t"'<>`\n]*)/g;
  for (const f of allFiles) {
    const src = fs.readFileSync(f, "utf8");
    for (const m of src.matchAll(pinRe)) {
      assert.equal(m[1], "3.7.5", `Invalid transformers pin token "${m[1]}" in ${path.relative(ROOT, f)}`);
    }
  }

  // All 5 routes structural invariants
  const routes = [
    { rel: "models/rf-detr-nano/index.html", canonical: "https://webai.show/models/rf-detr-nano/" },
    { rel: "models/rf-detr-nano/basics/index.html", canonical: "https://webai.show/models/rf-detr-nano/basics/" },
    { rel: "models/rf-detr-nano/practical/index.html", canonical: "https://webai.show/models/rf-detr-nano/practical/" },
    { rel: "models/rf-detr-nano/wild/index.html", canonical: "https://webai.show/models/rf-detr-nano/wild/" },
    { rel: "models/rf-detr-nano/multi-model/index.html", canonical: "https://webai.show/models/rf-detr-nano/multi-model/" },
  ];

  for (const { rel, canonical } of routes) {
    const html = fs.readFileSync(path.join(ROOT, rel), "utf8");
    assert.ok(html.includes(`rel="canonical" href="${canonical}"`), `${rel} missing canonical URL`);
    assert.match(html, /<main[\s>][\s\S]*<\/main>/, `${rel} missing <main> landmark`);
    assert.match(html, /class="ladder-nav"/, `${rel} missing 5-route .ladder-nav`);
    assert.match(html, /public\/styles\.css/, `${rel} must link public/styles.css`);
    assert.match(html, /public\/image-credit\.js/, `${rel} must include public/image-credit.js`);
    assert.match(html, /createModelLoader\(/, `${rel} must use createModelLoader`);
    assert.match(html, /modelId:\s*"onnx-community\/rfdetr_nano-ONNX"/, `${rel} must use literal modelId`);
    assert.match(html, /role="status"/, `${rel} must expose status live region`);
    assert.match(html, /status err/, `${rel} must surface errors via .status.err`);
    assert.match(html, /pagehide/, `${rel} must clean up on pagehide`);
    assert.match(html, /onDispose:/, `${rel} must hook createModelLoader onDispose`);
    assert.match(html, /loadUploadedImage\(/, `${rel} must use loadUploadedImage for alpha flattening + zero-dim guard`);
    assert.doesNotMatch(html, /\.innerHTML\s*=/, `${rel} must never assign innerHTML`);

    for (const m of html.matchAll(/<style>([\s\S]*?)<\/style>/g)) {
      assert.doesNotMatch(
        m[1],
        /#[0-9a-fA-F]{3,8}\b/,
        `${rel} <style> must use design-system tokens only (zero raw hex)`,
      );
      assert.doesNotMatch(
        m[1],
        /aspect-ratio\s*:/,
        `${rel} <style> must not distort portrait images with hardcoded aspect-ratio`,
      );
    }
  }

  // Overview webcam cleanup, camSeq race guard, >=44px inline row buttons, & durable disclosures
  const overviewHtml = fs.readFileSync(path.join(dir, "index.html"), "utf8");
  assert.match(overviewHtml, /roboflow\/rf-detr/);
  assert.match(overviewHtml, /object-detection/);
  assert.match(overviewHtml, /function stopCamera\(\)/);
  assert.match(overviewHtml, /let camSeq = 0;/);
  assert.match(overviewHtml, /\.rf-row-btn\s*\{[^}]*min-inline-size:\s*44px;/);

  // Practical keptCount filtering & monotonic renderSeq race guard
  const practicalHtml = fs.readFileSync(path.join(dir, "practical/index.html"), "utf8");
  assert.match(practicalHtml, /let renderSeq = 0;/);
  assert.match(practicalHtml, /allAtThr\.filter\(\(d\) => !active\.rejectedIds\.has\(d\.id\)\)\.length/);
  assert.doesNotMatch(practicalHtml, /allAtThr\.length - active\.rejectedIds\.size/);

  // Wild lightweight intensity slider canvas-only redraw
  const wildHtml = fs.readFileSync(path.join(dir, "wild/index.html"), "utf8");
  assert.match(wildHtml, /intensityRange\.addEventListener\("input", renderCanvasOnly\)/);

  // Basics Show-the-code exact complete-function data-lines
  const basicsHtml = fs.readFileSync(path.join(dir, "basics/index.html"), "utf8");
  assert.match(basicsHtml, /lib\/show-code\.js/);
  const showCodeMatches = [
    ...basicsHtml.matchAll(/data-src="([^"]+)"\s+data-lines="(\d+)-(\d+)"/g),
  ];
  assert.ok(showCodeMatches.length >= 2, "basics/index.html must include >= 2 Show the code panels");
  for (const [, src, sStr, eStr] of showCodeMatches) {
    const start = Number(sStr);
    const end = Number(eStr);
    const resolved = path.resolve(dir, "basics", src);
    const lines = fs.readFileSync(resolved, "utf8").split("\n");
    assert.ok(start >= 1 && end >= start && end <= lines.length, `${src} ${start}-${end} within bounds`);
    assert.match(
      lines[start - 1],
      /^(export\s+)?(async\s+)?function\s+\w+/,
      `${src}:${start} must start on function header: ${lines[start - 1]}`,
    );
    assert.equal(lines[end - 1], "}", `${src}:${end} must end on exact closing brace`);
  }

  // Practical + Wild + Multi-model download URL cleanup
  for (const sub of ["practical/index.html", "wild/index.html", "multi-model/index.html"]) {
    const html = fs.readFileSync(path.join(dir, sub), "utf8");
    assert.match(html, /revokePendingDownloads\(\)/, `${sub} must revoke pending download URLs on pagehide`);
  }

  // Multi-model per-stage busy isolation + shared DETR worker reuse
  const multiHtml = fs.readFileSync(path.join(dir, "multi-model/index.html"), "utf8");
  assert.equal([...multiHtml.matchAll(/createModelLoader\(/g)].length, 2);
  assert.match(multiHtml, /modelId:\s*"Xenova\/detr-resnet-50"/);
  assert.match(multiHtml, /let rfBusy = false;/);
  assert.match(multiHtml, /let detrBusy = false;/);
  assert.match(multiHtml, /const anyBusy = rfBusy \|\| detrBusy;/);
  assert.match(multiHtml, /rfMs > 0 && detrMs > 0/);
  assert.match(multiHtml, /active run cancelled/);
  assert.match(rfdetrJs, /detr-object-detection\/worker\.js/);

  // Validate conformance.json (and _questions.json once written)
  const conf = JSON.parse(fs.readFileSync(path.join(dir, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(conf), [], "conformance.json must pass validateSuite");

  const qPath = path.join(dir, "_questions.json");
  if (fs.existsSync(qPath)) {
    const q = JSON.parse(fs.readFileSync(qPath, "utf8"));
    assert.deepEqual(validateCritique(q), [], "_questions.json must pass validateCritique");
  }
});
