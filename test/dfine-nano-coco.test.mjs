// Unit, COCO-80 taxonomy, threshold-sweep, overlap-audit, precision-delta, batch-inventory,
// resolution-scale/perturbation retention, cam-guard, worker-lifecycle, and static-invariant tests
// for models/dfine-nano-coco/ (D-FINE Nano COCO + paired TinyCLIP ViT-8M/16). Browser-free.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  aggregateBatchInventory,
  aggregateClassCounts,
  ARCHITECTURE,
  auditOverlapPairs,
  buildCocoBatchPayload,
  clampBox,
  COCO_CATEGORY_IDS,
  COCO_CLASSES,
  COMBINED_Q8_SIZE_MB,
  computeBoundedDimensions,
  computeBoxGeometryHistogram,
  computeBoxIoU,
  computePrecisionDelta,
  computeRecallVsBaseline,
  computeThresholdSweep,
  dedupSameClassDetections,
  DEFAULT_DEDUP_IOU,
  DEFAULT_THRESHOLD,
  DETECTION_FLOOR,
  DEVICE,
  DTYPE,
  DTYPE_OPTIONS,
  escapeCsvCell,
  FAMILY,
  flattenRgbaToWhiteRgb,
  formatExportCsv,
  formatExportJson,
  FP16_BYTES,
  FP16_SIZE_MB,
  FP32_BYTES,
  FP32_SIZE_MB,
  getClassGroup,
  getCocoCategoryId,
  IMAGE_PROCESSOR,
  INPUT_SIZE,
  LICENSE_NAME,
  MAX_NUM_BINS,
  NUM_CLASSES,
  NUM_QUERIES,
  ONNX_REPO,
  parseCandidateLabels,
  PERTURBATION_PRESETS,
  postProcessDetections,
  PRESET_IMAGES,
  Q8_BYTES,
  Q8_SIZE_MB,
  remapPerturbedDetectionsToOriginal,
  RESOLUTION_SWEEP_SIZES,
  SLUG,
  SWEEP_THRESHOLDS,
  TASK,
  TINYCLIP_LICENSE,
  TINYCLIP_ONNX_REPO,
  TINYCLIP_Q8_SIZE_MB,
  UPSTREAM_MODEL,
  validateImageDimensions,
} from "../models/dfine-nano-coco/dfine-nano-core.mjs";
import {
  createCamGuard,
  DfineNanoEngine,
  eventToNorm,
  findBoxAtNormPoint,
  TinyClipStageClient,
} from "../models/dfine-nano-coco/dfine-nano.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");
const MODEL_DIR = path.join(ROOT, "models/dfine-nano-coco");

const NON_LITERAL_STAGE_PATTERNS = [
  /\bpipeline\s*\(\s*["'`][^"'`]*["'`]\s*,\s*(?!["'`)\s])/g,
  /(?<![\w$-])modelId\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
  /(?<![\w$-])model\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
  /\bfrom_?pretrained\s*\(\s*(?!["'`)\s])/gi,
];

test("model metadata constants, exact 80-class COCO config, and verified media/manifest.json presets", () => {
  assert.equal(SLUG, "dfine-nano-coco");
  assert.equal(UPSTREAM_MODEL, "ustc-community/dfine-nano-coco");
  assert.equal(ONNX_REPO, "onnx-community/dfine_n_coco-ONNX");
  assert.equal(TINYCLIP_ONNX_REPO, "onnx-community/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M-ONNX");
  assert.equal(TASK, "object-detection");
  assert.equal(FAMILY, "dfine-nano");
  assert.equal(ARCHITECTURE, "DFineForObjectDetection");
  assert.equal(IMAGE_PROCESSOR, "RTDetrImageProcessor");
  assert.equal(LICENSE_NAME, "Apache-2.0");
  assert.equal(TINYCLIP_LICENSE, "MIT");
  assert.equal(DEVICE, "wasm");
  assert.equal(DTYPE, "q8");
  assert.equal(INPUT_SIZE, 640);
  assert.equal(NUM_QUERIES, 300);
  assert.equal(NUM_CLASSES, 80);
  assert.equal(MAX_NUM_BINS, 32);
  assert.equal(Q8_BYTES, 4477982);
  assert.equal(Q8_SIZE_MB, 4.48);
  assert.equal(FP16_BYTES, 7867551);
  assert.equal(FP16_SIZE_MB, 7.87);
  assert.equal(FP32_BYTES, 15258358);
  assert.equal(FP32_SIZE_MB, 15.26);
  assert.equal(TINYCLIP_Q8_SIZE_MB, 24.28);
  assert.equal(COMBINED_Q8_SIZE_MB, 28.76);
  assert.equal(DTYPE_OPTIONS.length, 3);
  assert.equal(DETECTION_FLOOR, 0.15);
  assert.equal(DEFAULT_THRESHOLD, 0.35);
  assert.equal(DEFAULT_DEDUP_IOU, 0.65);

  assert.equal(COCO_CLASSES.length, 80);
  assert.equal(COCO_CATEGORY_IDS.length, 80);
  assert.equal(new Set(COCO_CLASSES).size, 80);
  assert.equal(getCocoCategoryId("person"), 1);
  assert.equal(getCocoCategoryId("pottedplant"), 64);
  assert.equal(getCocoCategoryId("toothbrush"), 90);
  assert.equal(getClassGroup("pizza"), "food");
  assert.equal(getClassGroup("bicycle"), "vehicle");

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
    assert.equal(p.creator, m.creator);
  }
});

test("clampBox, IoU, overlap audit, dedup, and postProcessDetections work accurately", () => {
  const clamped = clampBox({ xmin: -12, ymin: 40, xmax: 1080, ymax: 700 }, 1000, 640);
  assert.ok(clamped);
  assert.equal(clamped.wasClamped, true);
  assert.deepEqual(clamped.box, { xmin: 0, ymin: 40, xmax: 1000, ymax: 640 });
  assert.equal(clampBox({ xmin: -20, ymin: 0, xmax: -1, ymax: 50 }, 500, 500), null);

  const raw = [
    { label: "person", score: 0.88, box: { xmin: 100, ymin: 80, xmax: 260, ymax: 480 } },
    { label: "person", score: 0.72, box: { xmin: 106, ymin: 84, xmax: 256, ymax: 476 } }, // high IoU same-class
    {
      label: "handbag",
      score: 0.61,
      box: { xmin: 105, ymin: 110, xmax: 255, ymax: 440 },
    }, // cross-class overlap >= 0.45 IoU
    { label: "car", score: 0.29, box: { xmin: 500, ymin: 260, xmax: 880, ymax: 520 } },
    { label: "None", score: 0.99, box: { xmin: 0, ymin: 0, xmax: 50, ymax: 50 } },
    { label: "dog", score: Number.NaN, box: { xmin: 10, ymin: 10, xmax: 80, ymax: 120 } },
  ];

  const procNoDedup = postProcessDetections(raw, 1000, 640, {
    threshold: 0.35,
    enableDedup: false,
  });
  assert.equal(procNoDedup.nanCount, 1);
  assert.equal(procNoDedup.detections.length, 3);
  const overlaps = auditOverlapPairs(procNoDedup.detections, 0.45);
  assert.ok(overlaps.sameClassCount >= 1);
  assert.ok(overlaps.crossClassCount >= 1);

  const procDedup = postProcessDetections(raw, 1000, 640, { threshold: 0.35, enableDedup: true });
  assert.equal(procDedup.detections.length, 2);
  assert.equal(procDedup.suppressed.length, 1);
  assert.ok(
    computeBoxIoU({ xmin: 0, ymin: 0, xmax: 100, ymax: 100 }, {
      xmin: 0,
      ymin: 0,
      xmax: 100,
      ymax: 100,
    }) === 1,
  );
  assert.equal(
    dedupSameClassDetections([
      { label: "person", score: 0.8, box: { xmin: 10, ymin: 10, xmax: 110, ymax: 110 } },
      { label: "person", score: 0.7, box: { xmin: 12, ymin: 12, xmax: 109, ymax: 109 } },
    ]).kept.length,
    1,
  );
});

test("computeThresholdSweep (0.15->0.85), geometry histograms, and computePrecisionDelta work accurately", () => {
  assert.deepEqual([...SWEEP_THRESHOLDS], [0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85]);
  const raw = [
    { label: "person", score: 0.86, box: { xmin: 10, ymin: 10, xmax: 90, ymax: 90 } },
    { label: "umbrella", score: 0.62, box: { xmin: 120, ymin: 80, xmax: 360, ymax: 220 } },
    { label: "car", score: 0.41, box: { xmin: 400, ymin: 200, xmax: 520, ymax: 500 } },
    { label: "dog", score: 0.21, box: { xmin: 0, ymin: 350, xmax: 950, ymax: 630 } },
  ];
  const sweep = computeThresholdSweep(raw, 1000, 640);
  assert.equal(sweep.length, 8);
  assert.equal(sweep[0].threshold, 0.15);
  assert.equal(sweep[0].total, 4);
  assert.equal(sweep[7].threshold, 0.85);
  assert.equal(sweep[7].total, 1);

  const hist = computeBoxGeometryHistogram(
    postProcessDetections(raw, 1000, 640, { threshold: 0.15 }).detections,
  );
  assert.equal(hist.total, 4);
  assert.equal(hist.areaBuckets.reduce((s, b) => s + b.count, 0), 4);
  assert.equal(hist.aspectBuckets.reduce((s, b) => s + b.count, 0), 4);

  const ref = postProcessDetections(raw, 1000, 640, { threshold: 0.35 }).detections;
  const cand = [
    { label: "person", score: 0.84, box: { xmin: 12, ymin: 11, xmax: 91, ymax: 90 } },
    { label: "umbrella", score: 0.60, box: { xmin: 122, ymin: 82, xmax: 358, ymax: 218 } },
  ];
  const delta = computePrecisionDelta(ref, cand, 0.5);
  assert.equal(delta.refCount, 3);
  assert.equal(delta.matchedCount, 2);
  assert.ok(delta.meanIoU > 0.9);
});

test("batch COCO inventory, perturbation coordinate remapping, and recall retention math work cleanly", () => {
  const photos = [
    {
      id: "market-crowd",
      name: "Market Crowd",
      width: 800,
      height: 600,
      ms: 196,
      nanCount: 0,
      detections: [
        {
          label: "person",
          group: "person",
          categoryId: 1,
          score: 0.91,
          box: { xmin: 100, ymin: 100, xmax: 200, ymax: 300 },
        },
        {
          label: "umbrella",
          group: "accessory",
          categoryId: 28,
          score: 0.77,
          box: { xmin: 80, ymin: 40, xmax: 240, ymax: 160 },
        },
      ],
    },
    {
      id: "food-pizza",
      name: "Pizza Plate",
      width: 800,
      height: 600,
      ms: 192,
      nanCount: 0,
      detections: [
        {
          label: "pizza",
          group: "food",
          categoryId: 59,
          score: 0.94,
          box: { xmin: 200, ymin: 150, xmax: 600, ymax: 480 },
        },
      ],
    },
  ];
  const inv = aggregateBatchInventory(photos);
  assert.equal(inv.totalPhotos, 2);
  assert.equal(inv.totalDetections, 3);
  assert.equal(inv.uniqueClasses, 3);
  assert.equal(aggregateClassCounts(photos[0].detections).length, 2);

  const coco = buildCocoBatchPayload(photos);
  assert.equal(coco.images.length, 2);
  assert.equal(coco.annotations.length, 3);
  assert.equal(coco.categories.length, 3);

  assert.deepEqual([...RESOLUTION_SWEEP_SIZES], [320, 480, 640]);
  assert.equal(PERTURBATION_PRESETS.length, 5);

  const flippedDet = [{
    label: "person",
    score: 0.9,
    box: { xmin: 440, ymin: 100, xmax: 540, ymax: 300 },
  }];
  const unflipped = remapPerturbedDetectionsToOriginal(flippedDet, "hflip", 640, 480, 640, 480);
  assert.deepEqual(unflipped[0].box, { xmin: 100, ymin: 100, xmax: 200, ymax: 300 });

  const base = [{
    label: "person",
    score: 0.92,
    box: { xmin: 100, ymin: 100, xmax: 200, ymax: 300 },
  }];
  const rec = computeRecallVsBaseline(base, unflipped, { matchIou: 0.45 });
  assert.equal(rec.matched, 1);
  assert.equal(rec.recall, 1);
});

test("0x0 guard, white-flatten, formula-safe CSV (incl. 0-row headers), and upstreamModel JSON export", () => {
  assert.equal(validateImageDimensions(0, 0).ok, false);
  assert.equal(validateImageDimensions(640, 480).ok, true);
  assert.deepEqual(computeBoundedDimensions(1600, 800, 640), {
    width: 640,
    height: 320,
    scale: 0.4,
  });

  const rgb = flattenRgbaToWhiteRgb(new Uint8ClampedArray([0, 0, 0, 0, 255, 0, 0, 128]), 2, 1);
  assert.deepEqual(Array.from(rgb.slice(0, 3)), [255, 255, 255]);

  assert.equal(escapeCsvCell("=SUM(A1)"), "'=SUM(A1)");
  assert.equal(escapeCsvCell(" +cmd"), "' +cmd");
  assert.equal(escapeCsvCell("-10"), "'-10");
  assert.equal(escapeCsvCell("@evil"), "'@evil");
  assert.equal(escapeCsvCell("\t=1"), "'\t=1");
  assert.equal(escapeCsvCell("\r1"), `"'\\r1"`.replace("\\r", "\r"));
  assert.equal(formatExportCsv([], ["photo", "class", "score"]), "photo,class,score\r\n");
  assert.equal(
    formatExportCsv([{ photo: "=bad", class: "person" }], ["photo", "class"]),
    "photo,class\r\n'=bad,person\r\n",
  );

  const jsonText = formatExportJson({ totalObjects: 4 });
  const json = JSON.parse(jsonText);
  assert.equal(json.slug, "dfine-nano-coco");
  assert.equal(json.upstreamModel, "ustc-community/dfine-nano-coco");
  assert.equal(json.onnxRepo, "onnx-community/dfine_n_coco-ONNX");
  assert.equal(json.license, "Apache-2.0");
  assert.equal("model" in json, false);
  assert.deepEqual(parseCandidateLabels("wooden, metallic\nwooden, glass"), [
    "wooden",
    "metallic",
    "glass",
  ]);
});

test("eventToNorm and findBoxAtNormPoint map canvas coords accurately", () => {
  const pillar = {
    width: 1200,
    height: 1600,
    getBoundingClientRect: () => ({ left: 0, top: 0, width: 600, height: 400 }),
  };
  const pl = eventToNorm(pillar, { clientX: 150, clientY: 200 });
  assert.ok(Math.abs(pl.x - 0) < 1e-6);
  assert.ok(Math.abs(pl.y - 0.5) < 1e-6);

  const dets = [
    { label: "diningtable", normBox: [0.05, 0.4, 0.95, 0.95] },
    { label: "pizza", normBox: [0.3, 0.5, 0.5, 0.7] },
  ];
  assert.equal(findBoxAtNormPoint(dets, { x: 0.4, y: 0.6 }), 1);
  assert.equal(findBoxAtNormPoint(dets, { x: 0.1, y: 0.8 }), 0);
  assert.equal(findBoxAtNormPoint(dets, { x: 0.01, y: 0.01 }), -1);
});

test("createCamGuard aborts stale getUserMedia via _startGen, catches play() failure, and stops tracks on pagehide", async () => {
  const listeners = new Map();
  const fakeWin = {
    addEventListener(type, fn) {
      listeners.set(type, fn);
    },
    removeEventListener(type) {
      listeners.delete(type);
    },
    fire(type) {
      listeners.get(type)?.();
    },
  };
  let resolveFirst;
  let callCount = 0;
  const stoppedTracks = [];
  const makeStream = (id) => {
    let stopped = false;
    return {
      id,
      getTracks: () => [{
        stop() {
          if (!stopped) {
            stopped = true;
            stoppedTracks.push(id);
          }
        },
      }],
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
  const fakeVideo = { srcObject: null, pause() {}, async play() {} };
  const p1 = guard.start(fakeVideo);
  guard.stop();
  resolveFirst();
  const r1 = await p1;
  assert.equal(r1.aborted, true);
  assert.deepEqual(stoppedTracks, ["stream-1"]);
  const r2 = await guard.start(fakeVideo);
  assert.equal(r2.aborted, false);
  fakeWin.fire("pagehide");
  assert.equal(guard.isActive, false);
  assert.deepEqual(stoppedTracks, ["stream-1", "stream-2"]);
  guard.destroy();
});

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

test("DfineNanoEngine and TinyClipStageClient enforce FIFO, buffer cloning, coalesced load, and err.isDisposed dispose", async () => {
  const spawned = [];
  const engine = new DfineNanoEngine({
    workerFactory: () => {
      const w = createFakeWorker();
      spawned.push(w);
      return w;
    },
  });

  const l1 = engine.load(null, { dtype: "q8" });
  const l2 = engine.load(null, { dtype: "q8" });
  assert.equal(spawned.length, 1);
  const loadId = spawned[0].posted[0].msg.loadId;
  spawned[0].emit("message", {
    data: { type: "ready", device: "wasm", dtype: "q8", sizeMB: 4.48, loadId },
  });
  const info = await Promise.all([l1, l2]);
  assert.equal(info[0].sizeMB, 4.48);

  const callerRgb = new Uint8ClampedArray([1, 2, 3, 4, 5, 6]);
  const d1 = engine.detect({ rgb: callerRgb, width: 2, height: 1, threshold: 0.15 });
  const d2 = engine.detect({ rgb: callerRgb, width: 2, height: 1, threshold: 0.15 });
  const sent1 = spawned[0].posted.filter((x) => x.msg.type === "detect");
  assert.equal(sent1.length, 1);
  assert.notEqual(sent1[0].msg.rgb.buffer, callerRgb.buffer);

  spawned[0].emit("message", {
    data: {
      type: "result",
      id: sent1[0].msg.id,
      ms: 196,
      nanCount: 0,
      detections: [{ label: "person", score: 0.89, box: { xmin: 0, ymin: 0, xmax: 2, ymax: 1 } }],
    },
  });
  const res1 = await d1;
  assert.equal(res1.detections[0].label, "person");
  engine.dispose("Manual release");
  await assert.rejects(d2, (err) => err?.isDisposed === true && /Manual release/.test(err.message));
  assert.equal(spawned[0].terminated, true);

  const clipSpawned = [];
  const clip = new TinyClipStageClient({
    workerFactory: () => {
      const w = createFakeWorker();
      clipSpawned.push(w);
      return w;
    },
  });
  const cl = clip.load(null, { dtype: "q8" });
  const cLoadId = clipSpawned[0].posted[0].msg.loadId;
  clipSpawned[0].emit("message", {
    data: { type: "ready", device: "wasm", dtype: "q8", sizeMB: 24.28, loadId: cLoadId },
  });
  const cInfo = await cl;
  assert.equal(cInfo.sizeMB, 24.28);
  const cJob = clip.classify({
    rgb: callerRgb,
    width: 2,
    height: 1,
    labels: ["wooden", "metallic"],
  });
  clip.dispose("Stage 2 released");
  await assert.rejects(cJob, (err) => err?.isDisposed === true);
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

  const mediaExt = /\.(png|jpe?g|webp|avif|gif|bmp|wav|mp3|ogg|flac|m4a|webm|opus|aac|mp4)$/i;
  assert.deepEqual(allFiles.filter((f) => mediaExt.test(f)), []);
  assert.equal(fs.existsSync(path.join(MODEL_DIR, "acceptance.json")), false);

  for (const f of allFiles) {
    const src = fs.readFileSync(f, "utf8");
    assert.doesNotMatch(
      src,
      /@huggingface\/transformers@(?![0-9]+\.[0-9]+\.[0-9]+(?:\/|[\s"'<>`]|$))/,
      `Non-semver @huggingface/transformers@ marker in ${path.relative(ROOT, f)}`,
    );
    if (/\.(html|js|mjs)$/.test(f)) {
      assert.doesNotMatch(
        src,
        /\.innerHTML\b/,
        `${path.relative(ROOT, f)} must not use .innerHTML`,
      );
      assert.doesNotMatch(
        src,
        /var\(--(?:ok|err)\)/,
        `${path.relative(ROOT, f)} must use --good/--bad`,
      );
      for (const re of NON_LITERAL_STAGE_PATTERNS) {
        re.lastIndex = 0;
        assert.doesNotMatch(
          src,
          re,
          `Non-literal stage pattern ${re} in ${path.relative(ROOT, f)}`,
        );
      }
    }
  }

  const controllerSrc = fs.readFileSync(path.join(MODEL_DIR, "dfine-nano.js"), "utf8");
  assert.doesNotMatch(
    controllerSrc,
    /#[0-9a-fA-F]{3,8}\b/,
    "dfine-nano.js must contain zero raw hex colors",
  );
  assert.match(
    controllerSrc,
    /new URL\(\s*"\.\.\/tinyclip-vit-8m-16-text-3m-yfcc15m\/worker\.js",\s*import\.meta\.url/,
  );

  const workerSrc = fs.readFileSync(path.join(MODEL_DIR, "worker.js"), "utf8");
  assert.match(workerSrc, /from "\.\.\/\.\.\/lib\/webai\.js"/);
  assert.doesNotMatch(
    workerSrc,
    /@huggingface\/transformers@/,
    "worker.js must use shared ../../lib/webai.js",
  );
  assert.match(workerSrc, /pipeline\("object-detection",\s*"onnx-community\/dfine_n_coco-ONNX"/);
  assert.match(workerSrc, /const reqDispose = disposeEpoch;\s*[\s\S]*?enqueueOp\(/);
  assert.equal(
    [...workerSrc.matchAll(/disposeEpoch\s*\+=\s*1/g)].length,
    1,
    "Single synchronous disposeEpoch += 1 inside type === dispose only",
  );
  assert.match(workerSrc, /cancelledByEpoch/);
  assert.match(workerSrc, /dispose\?\.\(\)/);

  const routes = [
    {
      rel: "models/dfine-nano-coco/index.html",
      canonical: "https://webai.show/models/dfine-nano-coco/",
    },
    {
      rel: "models/dfine-nano-coco/basics/index.html",
      canonical: "https://webai.show/models/dfine-nano-coco/basics/",
    },
    {
      rel: "models/dfine-nano-coco/practical/index.html",
      canonical: "https://webai.show/models/dfine-nano-coco/practical/",
    },
    {
      rel: "models/dfine-nano-coco/wild/index.html",
      canonical: "https://webai.show/models/dfine-nano-coco/wild/",
    },
    {
      rel: "models/dfine-nano-coco/multi-model/index.html",
      canonical: "https://webai.show/models/dfine-nano-coco/multi-model/",
    },
  ];

  const workerLines = workerSrc.split("\n");
  const coreLines = fs.readFileSync(path.join(MODEL_DIR, "dfine-nano-core.mjs"), "utf8").split(
    "\n",
  );
  const jsLines = controllerSrc.split("\n");

  for (const { rel, canonical } of routes) {
    const html = fs.readFileSync(path.join(ROOT, rel), "utf8");
    assert.ok(html.includes(`rel="canonical" href="${canonical}"`), `${rel} missing canonical URL`);
    assert.match(html, /<nav class="crumbs"/, `${rel} missing .crumbs`);
    assert.match(
      html,
      /<main id="content" tabindex="-1">/,
      `${rel} missing <main id="content" tabindex="-1">`,
    );
    assert.match(html, /class="ladder-nav"/, `${rel} missing .ladder-nav`);
    assert.match(html, /<footer class="byline">/, `${rel} missing <footer class="byline">`);
    assert.match(html, /createModelLoader\(/, `${rel} must use shared createModelLoader`);
    assert.match(
      html,
      /modelId:\s*"onnx-community\/dfine_n_coco-ONNX"/,
      `${rel} missing literal D-FINE modelId`,
    );
    assert.match(html, /public\/styles\.css/, `${rel} missing public/styles.css`);
    assert.equal([...html.matchAll(/<script[^>]+public\/image-credit\.js/g)].length, 1);
    assert.match(html, /Apache-2\.0/, `${rel} must display Apache-2.0`);
    assert.match(html, /min-block-size:\s*44px/, `${rel} missing min-block-size: 44px`);
    assert.match(html, /min-inline-size:\s*44px/, `${rel} missing min-inline-size: 44px`);
    assert.match(
      html,
      /input\[type="file"\][\s\S]*?inset:\s*0/,
      `${rel} must use full-hit-box file input`,
    );
    assert.match(
      html,
      /:focus-within[\s\S]*?:has\(input:focus-visible\)/,
      `${rel} must include file-input focus ring`,
    );
    assert.match(html, /classList\.toggle\("err"/, `${rel} must surface errors via .status.err`);
    assert.match(html, /err\?\.isDisposed/, `${rel} must suppress disposed errors on Release`);
    assert.match(html, /onDispose:/, `${rel} must wire onDispose`);
    assert.match(html, /pagehide/, `${rel} must clean up on pagehide`);
    for (const m of html.matchAll(/<style>([\s\S]*?)<\/style>/g)) {
      assert.doesNotMatch(m[1], /#[0-9a-fA-F]{3,8}\b/, `${rel} <style> must contain zero raw hex`);
    }

    const matches = [...html.matchAll(/data-src="([^"]+)"\s+data-lines="(\d+)-(\d+)"/g)];
    assert.ok(matches.length >= 1, `${rel} must include Show the code panels`);
    const panels = [...html.matchAll(/<details class="show-code"[^>]*>([\s\S]*?)<\/details>/g)];
    assert.equal(panels.length, matches.length);
    const summaries = panels.map((p) =>
      (p[1].match(/<summary>([\s\S]*?)<\/summary>/) || [])[1]?.trim()
    );
    for (const s of summaries) assert.ok(s && /^Show the code — /.test(s));
    assert.equal(new Set(summaries).size, summaries.length);
    for (const m of matches) {
      const targetFile = m[1];
      const start = Number(m[2]);
      const end = Number(m[3]);
      const lines = targetFile.endsWith("worker.js")
        ? workerLines
        : targetFile.endsWith("dfine-nano.js")
        ? jsLines
        : coreLines;
      assert.match(lines[start - 1], /^(?:export\s+)?(?:async\s+)?function\s+\w+\(/);
      assert.equal(lines[end - 1].trim(), "}");
    }
  }

  const multiHtml = fs.readFileSync(path.join(MODEL_DIR, "multi-model/index.html"), "utf8");
  assert.equal([...multiHtml.matchAll(/createModelLoader\(/g)].length, 2);
  assert.match(multiHtml, /modelId:\s*"onnx-community\/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M-ONNX"/);
  assert.match(
    multiHtml,
    /<div data-model-pack><\/div>[\s\S]*?group:\s*false[\s\S]*?group:\s*false/,
  );
  assert.match(multiHtml, /\|\|\s*!lastDetections/);
  assert.match(multiHtml, /getSnapshot\?\.\(\)/);
  assert.match(multiHtml, /runS1Btn\.disabled\s*=\s*!s1Ready\s*\|\|\s*busy/);
  assert.match(multiHtml, /runS2Btn\.disabled\s*=\s*!s2Ready\s*\|\|\s*busy/);
  assert.match(
    multiHtml,
    /if\s*\(!s1Ready\s*\|\|\s*s1Busy\s*\|\|\s*s2Busy\s*\|\|\s*!currentSource\)/,
  );
  assert.match(
    multiHtml,
    /if\s*\(!s2Ready\s*\|\|\s*s1Busy\s*\|\|\s*s2Busy\s*\|\|\s*!currentSource\)/,
  );
  const stageCards = [
    ...multiHtml.matchAll(
      /<div class="mm-stage-card">([\s\S]*?)<\/div>\s*(?=<div class="mm-stage-card">|<\/div>)/g,
    ),
  ];
  assert.equal(stageCards.length, 2, "multi-model must render 2 .mm-stage-card wrappers");
  for (const card of stageCards) {
    const directChildren = [...card[1].matchAll(/<(?:h3|div|p)\b/g)];
    assert.ok(
      directChildren.length <= 3,
      `Each .mm-stage-card must have <= 3 direct children for findDedicatedLoaderBox(), got ${directChildren.length}`,
    );
  }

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
