// Unit, taxonomy, threshold-sweep, inventory-audit, scavenger-hunt, cam-guard,
// worker-lifecycle, and static-invariant tests for models/dfine-small-obj365/
// (D-FINE Small Obj365 + paired Meta EdgeTAM). Browser-free, network-free.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  aggregateBatchInventory,
  aggregateClassCounts,
  ARCHITECTURE,
  clampBox,
  COCO_EQUIVALENT_LABELS,
  computeBoundedDimensions,
  computeBoxGeometryHistogram,
  computeBoxIoU,
  computeMaskMetrics,
  computeThresholdSweep,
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
  evaluateScavengerHunt,
  FAMILY,
  filterTaxonomy,
  flattenRgbaToWhiteRgb,
  formatExportCsv,
  formatExportJson,
  FP16_SIZE_MB,
  FP32_SIZE_MB,
  getClassTier,
  IMAGE_PROCESSOR,
  INPUT_SIZE,
  isBeyondCocoClass,
  LICENSE_NAME,
  NUM_CLASSES,
  NUM_COCO_CLASSES,
  NUM_EXTENDED_CLASSES,
  NUM_QUERIES,
  OBJECTS365_CLASSES,
  ONNX_REPO,
  postProcessDetections,
  PRESET_IMAGES,
  Q8_BYTES,
  Q8_SIZE_MB,
  SCAVENGER_TARGETS,
  SLUG,
  TASK,
  TAXONOMY_ENTRIES,
  UPSTREAM_MODEL,
  validateImageDimensions,
} from "../models/dfine-small-obj365/dfine365-core.mjs";
import {
  createCamGuard,
  Dfine365Engine,
  EdgeTamStageClient,
  eventToNorm,
  findBoxAtNormPoint,
} from "../models/dfine-small-obj365/dfine365.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");
const MODEL_DIR = path.join(ROOT, "models/dfine-small-obj365");

// Exact NON_LITERAL_STAGE_PATTERNS from scripts/check-portfolio-acceptance.mjs
const NON_LITERAL_STAGE_PATTERNS = [
  /\bpipeline\s*\(\s*["'`][^"'`]*["'`]\s*,\s*(?!["'`)\s])/g,
  /(?<![\w$-])modelId\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
  /(?<![\w$-])model\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
  /\bfrom_?pretrained\s*\(\s*(?!["'`)\s])/gi,
];

test("model metadata constants, exact 365-class Objects365 vs COCO-80 split, and verified presets", () => {
  assert.equal(SLUG, "dfine-small-obj365");
  assert.equal(UPSTREAM_MODEL, "ustc-community/dfine-small-obj365");
  assert.equal(ONNX_REPO, "onnx-community/dfine_s_obj365-ONNX");
  assert.equal(EDGETAM_ONNX_REPO, "onnx-community/EdgeTAM-ONNX");
  assert.equal(TASK, "object-detection");
  assert.equal(FAMILY, "d-fine");
  assert.equal(ARCHITECTURE, "DFineForObjectDetection");
  assert.equal(IMAGE_PROCESSOR, "RTDetrImageProcessor");
  assert.equal(LICENSE_NAME, "Apache-2.0");
  assert.equal(DEVICE, "wasm");
  assert.equal(DTYPE, "q8");
  assert.equal(INPUT_SIZE, 640);
  assert.equal(NUM_QUERIES, 300);
  assert.equal(NUM_CLASSES, 365);
  assert.equal(NUM_COCO_CLASSES, 80);
  assert.equal(NUM_EXTENDED_CLASSES, 285);
  assert.equal(Q8_SIZE_MB, 11.33);
  assert.equal(Q8_BYTES, 11333821);
  assert.equal(FP16_SIZE_MB, 21.34);
  assert.equal(FP32_SIZE_MB, 42.12);
  assert.equal(EDGETAM_WEBGPU_SIZE_MB, 20.59);
  assert.equal(EDGETAM_WASM_SIZE_MB, 31.08);
  assert.equal(DETECTION_FLOOR, 0.15);
  assert.equal(DEFAULT_THRESHOLD, 0.30);
  assert.equal(DEFAULT_DEDUP_IOU, 0.65);

  // Exact 365 foreground Objects365 classes: 80 COCO-aligned + 285 Beyond-COCO
  assert.equal(OBJECTS365_CLASSES.length, 365);
  assert.equal(new Set(OBJECTS365_CLASSES).size, 365);
  assert.equal(COCO_EQUIVALENT_LABELS.length, 80);
  assert.equal(TAXONOMY_ENTRIES.length, 365);
  assert.equal(TAXONOMY_ENTRIES.filter((x) => !x.isBeyondCoco).length, 80);
  assert.equal(TAXONOMY_ENTRIES.filter((x) => x.isBeyondCoco).length, 285);

  // Key Beyond-COCO vs COCO checks
  for (const label of ["Picture/Frame", "Pillow", "Carpet", "Sneakers", "Hat", "Glasses", "Lamp", "Plate", "Street Lights", "Sushi"]) {
    assert.equal(isBeyondCocoClass(label), true, `${label} must be Beyond-COCO`);
    assert.equal(getClassTier(label), "extended");
  }
  for (const label of ["Person", "Chair", "Car", "Pizza", "Cat", "Dog", "Cup"]) {
    assert.equal(isBeyondCocoClass(label), false, `${label} must be COCO-80`);
    assert.equal(getClassTier(label), "coco");
  }
  assert.equal(isBeyondCocoClass("None"), false);

  // Verified media/manifest.json presets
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

test("filterTaxonomy searches all 365 classes by query, ID, and COCO vs Beyond-COCO tier", () => {
  assert.equal(filterTaxonomy({ tier: "all" }).length, 365);
  assert.equal(filterTaxonomy({ tier: "extended" }).length, 285);
  assert.equal(filterTaxonomy({ tier: "coco" }).length, 80);

  const pillowMatches = filterTaxonomy({ query: "pillow", tier: "extended" });
  assert.equal(pillowMatches.length, 1);
  assert.equal(pillowMatches[0].label, "Pillow");
  assert.equal(pillowMatches[0].id, 29);

  const id17 = filterTaxonomy({ query: "17" });
  assert.ok(id17.some((e) => e.id === 17 && e.label === "Picture/Frame"));
});

test("clampBox, IoU dedup, Beyond-COCO tagging, and postProcessDetections work accurately", () => {
  const clamped = clampBox({ xmin: -18, ymin: 50, xmax: 1050, ymax: 700 }, 1000, 667);
  assert.ok(clamped);
  assert.equal(clamped.wasClamped, true);
  assert.deepEqual(clamped.box, { xmin: 0, ymin: 50, xmax: 1000, ymax: 667 });
  assert.equal(clampBox({ xmin: -20, ymin: 0, xmax: -1, ymax: 50 }, 500, 500), null);
  assert.equal(clampBox({ xmin: 0, ymin: 0, xmax: 10, ymax: 10 }, 0, 500), null);

  const raw = [
    { label: "Picture/Frame", score: 0.707, box: { xmin: 80, ymin: 40, xmax: 260, ymax: 220 } },
    { label: "Picture/Frame", score: 0.695, box: { xmin: 83, ymin: 42, xmax: 258, ymax: 218 } }, // dup
    { label: "Pillow", score: 0.59, box: { xmin: 300, ymin: 260, xmax: 480, ymax: 390 } },
    { label: "Chair", score: 0.428, box: { xmin: 600, ymin: 280, xmax: 820, ymax: 620 } },
    { label: "Carpet", score: 0.352, box: { xmin: 50, ymin: 500, xmax: 920, ymax: 660 } },
    { label: "None", score: 0.99, box: { xmin: 0, ymin: 0, xmax: 100, ymax: 100 } }, // id-0 filtered
    { label: "Lamp", score: Number.NaN, box: { xmin: 10, ymin: 10, xmax: 80, ymax: 120 } }, // NaN
  ];

  const allProc = postProcessDetections(raw, 1000, 667, { threshold: 0.30, enableDedup: true });
  assert.equal(allProc.nanCount, 1);
  assert.equal(allProc.detections.length, 4);
  assert.equal(allProc.suppressed.length, 1);
  assert.equal(allProc.beyondCocoCount, 3);
  assert.equal(allProc.cocoCount, 1);
  assert.equal(allProc.detections[0].label, "Picture/Frame");
  assert.equal(allProc.detections[0].isBeyondCoco, true);

  const beyondOnly = postProcessDetections(raw, 1000, 667, { threshold: 0.30, beyondCocoOnly: true });
  assert.equal(beyondOnly.detections.length, 3);
  assert.equal(beyondOnly.detections.every((d) => d.isBeyondCoco), true);

  assert.ok(computeBoxIoU({ xmin: 0, ymin: 0, xmax: 100, ymax: 100 }, { xmin: 0, ymin: 0, xmax: 100, ymax: 100 }) === 1);
  const dd = dedupSameClassDetections([
    { label: "Pillow", score: 0.8, box: { xmin: 10, ymin: 10, xmax: 110, ymax: 110 } },
    { label: "Pillow", score: 0.7, box: { xmin: 12, ymin: 12, xmax: 109, ymax: 109 } },
  ]);
  assert.equal(dd.kept.length, 1);
  assert.equal(dd.suppressed.length, 1);
});

test("computeThresholdSweep and computeBoxGeometryHistogram produce valid sweep & bucket distributions", () => {
  const raw = [
    { label: "Picture/Frame", score: 0.72, box: { xmin: 10, ymin: 10, xmax: 90, ymax: 90 } }, // tiny/small square
    { label: "Pillow", score: 0.58, box: { xmin: 100, ymin: 100, xmax: 350, ymax: 250 } }, // wide
    { label: "Chair", score: 0.41, box: { xmin: 400, ymin: 100, xmax: 520, ymax: 500 } }, // tall
    { label: "Carpet", score: 0.22, box: { xmin: 0, ymin: 400, xmax: 1000, ymax: 660 } }, // large wide
  ];

  const sweep = computeThresholdSweep(raw, 1000, 667);
  assert.equal(sweep.length, 7);
  assert.equal(sweep[0].threshold, 0.15);
  assert.equal(sweep[0].total, 4);
  assert.equal(sweep[0].beyondCoco, 3);
  assert.equal(sweep[0].coco, 1);
  assert.equal(sweep[6].threshold, 0.75);
  assert.equal(sweep[6].total, 0);

  const proc = postProcessDetections(raw, 1000, 667, { threshold: 0.15 });
  const hist = computeBoxGeometryHistogram(proc.detections);
  assert.equal(hist.total, 4);
  assert.equal(hist.areaBuckets.reduce((s, b) => s + b.count, 0), 4);
  assert.equal(hist.aspectBuckets.reduce((s, b) => s + b.count, 0), 4);
});

test("split-tier inventory aggregation and Beyond-COCO scavenger hunt work cleanly", () => {
  const inv = aggregateBatchInventory([
    {
      id: "obj-room",
      name: "Bedroom Interior",
      width: 1280,
      height: 854,
      ms: 610,
      detections: [
        { label: "Picture/Frame", score: 0.707, isBeyondCoco: true },
        { label: "Pillow", score: 0.59, isBeyondCoco: true },
        { label: "Chair", score: 0.428, isBeyondCoco: false },
        { label: "Carpet", score: 0.352, isBeyondCoco: true },
      ],
    },
    {
      id: "food-pizza",
      name: "Pizza Plate",
      width: 1280,
      height: 960,
      ms: 580,
      detections: [
        { label: "Plate", score: 0.82, isBeyondCoco: true },
        { label: "Pizza", score: 0.91, isBeyondCoco: false },
      ],
    },
  ]);

  assert.equal(inv.totalPhotos, 2);
  assert.equal(inv.totalDetections, 6);
  assert.equal(inv.extendedTotal, 4);
  assert.equal(inv.cocoTotal, 2);
  assert.equal(inv.extendedUnique, 4);
  assert.equal(inv.cocoUnique, 2);
  assert.equal(aggregateClassCounts(inv.extendedSummary.map((x) => ({ label: x.label, score: x.maxScore }))).length, 4);

  const h1 = evaluateScavengerHunt(
    [
      { label: "Picture/Frame", score: 0.71, isBeyondCoco: true },
      { label: "Pillow", score: 0.59, isBeyondCoco: true },
      { label: "Chair", score: 0.45, isBeyondCoco: false },
      { label: "Nightstand", score: 0.50, isBeyondCoco: true },
    ],
    { targets: SCAVENGER_TARGETS, foundMap: new Map(), sourceName: "Bedroom Interior", minScore: 0.30 },
  );
  assert.equal(h1.foundCount, 2);
  assert.equal(h1.newlyFound.length, 2);
  assert.equal(h1.extraBeyondInFrame.length, 1);
  assert.equal(h1.extraBeyondInFrame[0].label, "Nightstand");

  const h2 = evaluateScavengerHunt(
    [{ label: "Pillow", score: 0.85, isBeyondCoco: true }],
    { targets: SCAVENGER_TARGETS, foundMap: h1.foundMap, sourceName: "Cat on Sofa", minScore: 0.30 },
  );
  assert.equal(h2.foundCount, 2);
  assert.equal(h2.newlyFound.length, 0);
  assert.equal(h2.foundMap.get("Pillow").bestScore, 0.85);
  assert.equal(h2.foundMap.get("Pillow").source, "Cat on Sofa");
});

test("eventToNorm and findBoxAtNormPoint map canvas coordinates and pick smallest enclosing box", () => {
  const pillar = {
    width: 1200,
    height: 1600,
    getBoundingClientRect: () => ({ left: 0, top: 0, width: 600, height: 400 }),
  };
  const pl = eventToNorm(pillar, { clientX: 150, clientY: 200 });
  assert.ok(Math.abs(pl.x - 0) < 1e-6);
  assert.ok(Math.abs(pl.y - 0.5) < 1e-6);

  const dets = [
    { label: "Carpet", normBox: [0.05, 0.4, 0.95, 0.95] },
    { label: "Pillow", normBox: [0.3, 0.5, 0.5, 0.7] },
  ];
  assert.equal(findBoxAtNormPoint(dets, { x: 0.4, y: 0.6 }), 1); // picks smaller Pillow over Carpet
  assert.equal(findBoxAtNormPoint(dets, { x: 0.1, y: 0.8 }), 0);
  assert.equal(findBoxAtNormPoint(dets, { x: 0.01, y: 0.01 }), -1);
});

test("createCamGuard aborts stale getUserMedia via _startGen, catches play() failure, and stops tracks on pagehide", async () => {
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

  const fakeVideo = { srcObject: null, pause() {}, async play() {} };

  const p1 = guard.start(fakeVideo);
  guard.stop();
  resolveFirst();
  const r1 = await p1;
  assert.equal(r1.aborted, true);
  assert.deepEqual(stoppedTracks, ["stream-1"]);
  assert.equal(fakeVideo.srcObject, null);

  const r2 = await guard.start(fakeVideo);
  assert.equal(r2.aborted, false);
  assert.equal(guard.isActive, true);
  fakeWin.fire("pagehide");
  assert.equal(guard.isActive, false);
  assert.deepEqual(stoppedTracks, ["stream-1", "stream-2"]);

  const failingVideo = {
    srcObject: null,
    pause() {},
    async play() { throw new Error("NotAllowedError: blocked"); },
  };
  await assert.rejects(guard.start(failingVideo), /NotAllowedError/);
  assert.equal(guard.isActive, false);
  assert.equal(failingVideo.srcObject, null);
  assert.equal(stoppedTracks.length, 3);

  guard.destroy();
});

test("0x0 guard, alpha white-flatten, mask metrics, formula-safe CSV, and Apache-2.0 JSON exports", () => {
  assert.equal(validateImageDimensions(0, 0).ok, false);
  assert.equal(validateImageDimensions(640, 480).ok, true);
  assert.deepEqual(computeBoundedDimensions(1600, 800, 640), { width: 640, height: 320, scale: 0.4 });

  const rgb = flattenRgbaToWhiteRgb(new Uint8ClampedArray([0, 0, 0, 0, 255, 0, 0, 128]), 2, 1);
  assert.deepEqual(Array.from(rgb.slice(0, 3)), [255, 255, 255]);
  assert.equal(rgb[3], 255);

  const m = computeMaskMetrics(new Uint8Array([0, 1, 1, 0]), 2, 2);
  assert.equal(m.areaPx, 2);
  assert.equal(m.coveragePct, 50);

  assert.equal(escapeCsvCell("=SUM(A1)"), "'=SUM(A1)");
  assert.equal(escapeCsvCell(" +cmd"), "' +cmd");
  assert.equal(escapeCsvCell("-10"), "'-10");
  assert.equal(escapeCsvCell("@evil"), "'@evil");
  assert.equal(escapeCsvCell("\t=1"), "'\t=1");
  assert.equal(escapeCsvCell('a,"b"'), '"a,""b"""');

  const csv = formatExportCsv([{ label: "=Pillow", count: 2 }], ["label", "count"]);
  assert.equal(csv, "label,count\r\n'=Pillow,2\r\n");

  const json = JSON.parse(formatExportJson({ totalObjects: 6 }));
  assert.equal(json.model, "dfine-small-obj365");
  assert.equal(json.upstreamModel, "ustc-community/dfine-small-obj365");
  assert.equal(json.onnxRepo, "onnx-community/dfine_s_obj365-ONNX");
  assert.equal(json.license, "Apache-2.0");
  assert.equal(json.totalObjects, 6);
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

test("Dfine365Engine enforces FIFO detect, buffer cloning, coalesced load, error teardown, and err.isDisposed dispose", async () => {
  const spawned = [];
  const engine = new Dfine365Engine({
    workerFactory: () => {
      const w = createFakeWorker();
      spawned.push(w);
      return w;
    },
  });

  const l1 = engine.load(null, { dtype: "q8" });
  const l2 = engine.load(null, { dtype: "q8" });
  assert.equal(spawned.length, 1);
  assert.equal(spawned[0].posted.filter((x) => x.msg.type === "load").length, 1);

  spawned[0].emit("message", { data: { type: "error", id: null, message: "ONNX fetch 503" } });
  await assert.rejects(l1, /ONNX fetch 503/);
  await assert.rejects(l2, /ONNX fetch 503/);
  assert.equal(spawned[0].terminated, true);
  assert.equal(engine.worker, null);

  const retry = engine.load(null, { dtype: "q8" });
  assert.equal(spawned.length, 2);
  const loadId = spawned[1].posted[0].msg.loadId;
  spawned[1].emit("message", { data: { type: "ready", device: "wasm", dtype: "q8", sizeMB: 11.33, loadId } });
  const info = await retry;
  assert.equal(info.sizeMB, 11.33);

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
      ms: 610,
      nanCount: 0,
      detections: [{ label: "Picture/Frame", score: 0.707, box: { xmin: 0, ymin: 0, xmax: 2, ymax: 1 } }],
    },
  });
  const res1 = await d1;
  assert.equal(res1.detections[0].label, "Picture/Frame");
  assert.equal(res1.nanCount, 0);
  assert.equal(spawned[1].posted.filter((x) => x.msg.type === "detect").length, 2);

  engine.dispose("Manual release");
  await assert.rejects(d2, (err) => err?.isDisposed === true && /Manual release/.test(err.message));
  assert.equal(spawned[1].terminated, true);
  assert.equal(engine.worker, null);

  const l3 = engine.load(null, { dtype: "q8" });
  spawned[2].emit("messageerror", {});
  await assert.rejects(l3, /unreadable message/);
  assert.equal(spawned[2].terminated, true);
});

test("EdgeTamStageClient reuses EdgeTAM worker with FIFO embed/segment and err.isDisposed dispose", async () => {
  const spawned = [];
  const client = new EdgeTamStageClient({
    workerFactory: () => {
      const w = createFakeWorker();
      spawned.push(w);
      return w;
    },
  });

  const lp = client.load(null, { backend: "auto" });
  const loadId = spawned[0].posted[0].msg.loadId;
  spawned[0].emit("message", {
    data: { type: "ready", device: "wasm", dtypeLabel: "fp16 enc + fp32 dec", sizeMB: 31.08, loadId },
  });
  const info = await lp;
  assert.equal(info.sizeMB, 31.08);

  const rgb = new Uint8ClampedArray([10, 20, 30, 40, 50, 60]);
  const e1 = client.embed({ imageKey: "room", rgb, width: 2, height: 1 });
  const s1 = client.segment({ box: [0.1, 0.1, 0.9, 0.9] });
  assert.equal(spawned[0].posted.filter((x) => x.msg.type === "embed" || x.msg.type === "segment").length, 1);

  const embId = spawned[0].posted.find((x) => x.msg.type === "embed").msg.id;
  spawned[0].emit("message", { data: { type: "embedded", id: embId, ms: 315 } });
  const embRes = await e1;
  assert.equal(embRes.ms, 315);

  client.dispose("Stage 2 released");
  await assert.rejects(s1, (err) => err?.isDisposed === true && /Stage 2 released/.test(err.message));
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
      assert.doesNotMatch(src, /\.innerHTML\b/, `${path.relative(ROOT, f)} must not use .innerHTML`);
      assert.doesNotMatch(src, /var\(--(?:ok|err)\)/, `${path.relative(ROOT, f)} must use --good/--bad, never --ok/--err`);
      for (const re of NON_LITERAL_STAGE_PATTERNS) {
        re.lastIndex = 0;
        assert.doesNotMatch(src, re, `Non-literal stage pattern ${re} in ${path.relative(ROOT, f)}`);
      }
    }
  }

  const controllerSrc = fs.readFileSync(path.join(MODEL_DIR, "dfine365.js"), "utf8");
  assert.doesNotMatch(controllerSrc, /#[0-9a-fA-F]{3,8}\b/, "dfine365.js must contain zero raw hex colors");
  assert.match(controllerSrc, /new URL\("\.\.\/edgetam-segmentation\/worker\.js",\s*import\.meta\.url\)/);

  const workerSrc = fs.readFileSync(path.join(MODEL_DIR, "worker.js"), "utf8");
  assert.match(workerSrc, /from "\.\.\/\.\.\/lib\/webai\.js"/);
  assert.doesNotMatch(workerSrc, /@huggingface\/transformers@/, "worker.js must use shared ../../lib/webai.js, no local pin");
  assert.match(workerSrc, /pipeline\("object-detection",\s*"onnx-community\/dfine_s_obj365-ONNX"/);
  assert.match(workerSrc, /let opQueue = Promise\.resolve\(\)/);
  assert.match(workerSrc, /loadingPromise/);
  assert.match(workerSrc, /loadEpoch/);
  assert.match(workerSrc, /disposeEpoch/);
  assert.match(workerSrc, /cancelledByEpoch/);
  assert.match(workerSrc, /dispose\?\.\(\)/);
  // Synchronous pre-enqueueOp disposeEpoch capture + post-ensureLoaded loadEpoch capture
  assert.match(workerSrc, /const reqDisposeEpoch = disposeEpoch;\s*await enqueueOp\(\(\) => detectImage\(data, reqDisposeEpoch\)\)/);
  assert.match(workerSrc, /await ensureLoaded\([\s\S]*?const myLoadEpoch = loadEpoch;/);

  const routes = [
    { rel: "models/dfine-small-obj365/index.html", canonical: "https://webai.show/models/dfine-small-obj365/" },
    { rel: "models/dfine-small-obj365/basics/index.html", canonical: "https://webai.show/models/dfine-small-obj365/basics/" },
    { rel: "models/dfine-small-obj365/practical/index.html", canonical: "https://webai.show/models/dfine-small-obj365/practical/" },
    { rel: "models/dfine-small-obj365/wild/index.html", canonical: "https://webai.show/models/dfine-small-obj365/wild/" },
    { rel: "models/dfine-small-obj365/multi-model/index.html", canonical: "https://webai.show/models/dfine-small-obj365/multi-model/" },
  ];

  const workerLines = workerSrc.split("\n");
  const coreLines = fs.readFileSync(path.join(MODEL_DIR, "dfine365-core.mjs"), "utf8").split("\n");

  for (const { rel, canonical } of routes) {
    const html = fs.readFileSync(path.join(ROOT, rel), "utf8");
    assert.ok(html.includes(`rel="canonical" href="${canonical}"`), `${rel} missing canonical URL`);
    assert.match(html, /<nav class="crumbs"/, `${rel} missing .crumbs`);
    assert.match(html, /<main[\s>]/, `${rel} missing <main>`);
    assert.match(html, /class="ladder-nav"/, `${rel} missing .ladder-nav`);
    assert.match(html, /createModelLoader\(/, `${rel} must use shared createModelLoader`);
    assert.match(html, /modelId:\s*"onnx-community\/dfine_s_obj365-ONNX"/, `${rel} missing literal D-FINE modelId`);
    assert.match(html, /public\/styles\.css/, `${rel} missing public/styles.css`);
    assert.equal(
      [...html.matchAll(/<script[^>]+public\/image-credit\.js/g)].length,
      1,
      `${rel} must include image-credit.js exactly once`,
    );
    assert.match(html, /Apache-2\.0/, `${rel} must display Apache-2.0`);
    assert.match(html, /min-block-size:\s*44px/, `${rel} missing min-block-size: 44px`);
    assert.match(html, /min-inline-size:\s*44px/, `${rel} missing min-inline-size: 44px`);
    assert.match(html, /input\[type="file"\][\s\S]*?inset:\s*0/, `${rel} must use full-hit-box file input`);
    assert.match(html, /:focus-within[\s\S]*?:has\(input:focus-visible\)/, `${rel} must include file-input focus ring`);
    assert.match(html, /classList\.toggle\("err"/, `${rel} must surface errors via .status.err`);
    assert.match(html, /err\?\.isDisposed/, `${rel} must suppress disposed errors on Release`);
    assert.match(html, /onDispose:/, `${rel} must wire onDispose`);
    assert.match(html, /pagehide/, `${rel} must clean up on pagehide`);
    assert.match(html, /let imgSeq = 0/, `${rel} must guard async image loads with imgSeq`);
    assert.doesNotMatch(html, /aspect-ratio:\s*3\s*\/\s*2/i, `${rel} must not lock canvas to 3/2`);
    assert.doesNotMatch(html, /canvas\s*\{[^}]*object-fit:\s*contain/i, `${rel} must not use object-fit: contain on canvas`);
    for (const m of html.matchAll(/<style>([\s\S]*?)<\/style>/g)) {
      assert.doesNotMatch(m[1], /#[0-9a-fA-F]{3,8}\b/, `${rel} <style> must contain zero raw hex`);
    }

    // Verify Show the code panels on every route
    const matches = [...html.matchAll(/data-src="([^"]+)"\s+data-lines="(\d+)-(\d+)"/g)];
    assert.ok(matches.length >= 1, `${rel} must include Show the code panels`);
    // Every show-code panel needs its own distinct, explicit <summary> (show-code.js ignores data-label)
    const panels = [...html.matchAll(/<details class="show-code"[^>]*>([\s\S]*?)<\/details>/g)];
    assert.equal(panels.length, matches.length, `${rel} panel count mismatch`);
    const summaries = panels.map((p) => (p[1].match(/<summary>([\s\S]*?)<\/summary>/) || [])[1]?.trim());
    for (const s of summaries) assert.ok(s && /^Show the code — /.test(s), `${rel} show-code panel missing descriptive <summary>`);
    assert.equal(new Set(summaries).size, summaries.length, `${rel} show-code summaries must be distinct`);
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

  // Multi-model checks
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
  assert.match(basicsHtml, /dtypeSelect\.disabled = \(!modelReady && !loaderLoaded\) \|\| locked;/);
  // Precision-switch race: sample clicks can't clear busy mid-switch; modelReady always reconciled
  assert.match(basicsHtml, /let switchingDtype = false;/);
  assert.match(basicsHtml, /async function selectPreset\(preset\) \{\s*if \(switchingDtype\) return;/);
  assert.match(basicsHtml, /btn\.disabled = switchingDtype;/);
  assert.match(basicsHtml, /finally \{\s*if \(myDtypeSeq === dtypeSeq\) \{\s*switchingDtype = false;\s*modelReady = loaderLoaded && engine\.ready;/);

  const practicalHtml = fs.readFileSync(path.join(MODEL_DIR, "practical/index.html"), "utf8");
  assert.match(practicalHtml, /exportCsvBtn\.disabled = !hasResults \|\| !lastInventory\.classSummary\.length;/);
  assert.match(practicalHtml, /photoId: item\.id,/);
  assert.match(practicalHtml, /cropSnippets = cropSnippets\.filter\(\(c\) => !String\(c\.photoId\)\.startsWith\("upload-"\)\);/);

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
