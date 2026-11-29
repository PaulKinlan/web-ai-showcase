// Unit, lifecycle, and static-contract tests for models/rtdetr-v2-r50vd/ (Baidu RT-DETRv2 R50vd,
// onnx-community/rtdetr_v2_r50vd-ONNX, + RT-DETR v1 R50vd parity on multi-model). Browser-free and network-free.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  aggregateInventory,
  ARCHITECTURE,
  areaBreakdown,
  aspectBreakdown,
  auditDuplicateOverlaps,
  BACKBONE_DEPTHS,
  boxToPercentRect,
  canonicalCocoName,
  clampBox,
  CLASS_GROUPS,
  clientToImageCoords,
  COCO_CATEGORY_IDS,
  COCO_LABELS,
  cocoCategoryId,
  compareDetectorParity,
  computeBoundedDimensions,
  computeFittedRect,
  computeIou,
  DECODER_LAYERS,
  DECODER_LEVELS,
  DECODER_POINTS,
  DEFAULT_THRESHOLD,
  DETECTION_FLOOR,
  DEVICE,
  DTYPE,
  escapeCsvCell,
  FEAT_STRIDES,
  filterDetections,
  flattenRgbaToWhiteRgb,
  formatCocoJson,
  formatDetectionsCsv,
  formatDetectionsJson,
  formatInventoryCsv,
  formatParityDiffJson,
  greedyNms,
  groupForLabel,
  hitTestDetection,
  INPUT_SIZE,
  LICENSE,
  matchDetectionsByIoU,
  MODEL_TYPE,
  nextParityStage,
  normalizeDetections,
  NUM_CLASSES,
  NUM_QUERIES,
  ONNX_FILE,
  ONNX_REPO,
  remapCropDetections,
  ROBUSTNESS_PROBES,
  SAMPLE_PHOTOS,
  scaleDetections,
  SIZE_BYTES,
  SIZE_MB,
  sizeBucket,
  STAGE2_REPO,
  STAGE2_SIZE_MB,
  STAGE2_UPSTREAM,
  strideBreakdown,
  strideLevelForBox,
  summarizeClassCounts,
  summarizeQueue,
  TASK,
  thresholdSweep,
  topKSlice,
  UPSTREAM_MODEL,
  validateImageDimensions,
} from "../models/rtdetr-v2-r50vd/rtdetr-v2-r50-core.mjs";
import {
  createCamGuard,
  RtDetrV1Engine,
  RtDetrV2Engine,
  wireImageInput,
} from "../models/rtdetr-v2-r50vd/rtdetr-v2-r50-client.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");
const MODEL_DIR = path.join(ROOT, "models/rtdetr-v2-r50vd");
const ROUTES = [
  "index.html",
  "basics/index.html",
  "practical/index.html",
  "wild/index.html",
  "multi-model/index.html",
];

// Exact NON_LITERAL_STAGE_PATTERNS from scripts/check-portfolio-acceptance.mjs
const NON_LITERAL_STAGE_PATTERNS = [
  /\bpipeline\s*\(\s*["'`][^"'`]*["'`]\s*,\s*(?!["'`)\s])/g,
  /(?<![\w$-])modelId\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
  /(?<![\w$-])model\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
  /\bfrom_?pretrained\s*\(\s*(?!["'`)\s])/gi,
];

const det = (label, score, xmin, ymin, xmax, ymax) => ({
  label,
  score,
  box: { xmin, ymin, xmax, ymax },
});

test("grounded model metadata matches PekingU/rtdetr_v2_r50vd + onnx-community/rtdetr_v2_r50vd-ONNX", () => {
  assert.equal(UPSTREAM_MODEL, "PekingU/rtdetr_v2_r50vd");
  assert.equal(ONNX_REPO, "onnx-community/rtdetr_v2_r50vd-ONNX");
  assert.equal(ONNX_FILE, "onnx/model_quantized.onnx");
  assert.equal(TASK, "object-detection");
  assert.equal(ARCHITECTURE, "RtDetrV2ForObjectDetection");
  assert.equal(MODEL_TYPE, "rt_detr_v2");
  assert.equal(LICENSE, "Apache-2.0");
  assert.equal(DEVICE, "wasm");
  assert.equal(DTYPE, "q8");
  assert.equal(SIZE_BYTES, 44_326_915);
  assert.equal(SIZE_MB, 44.33);
  assert.equal(INPUT_SIZE, 640);
  assert.equal(NUM_QUERIES, 300);
  assert.equal(NUM_CLASSES, 80);
  assert.equal(DECODER_LAYERS, 6);
  assert.equal(DECODER_LEVELS, 3);
  assert.equal(DECODER_POINTS, 4);
  assert.deepEqual(FEAT_STRIDES, [8, 16, 32]);
  assert.deepEqual(BACKBONE_DEPTHS, [3, 4, 6, 3]);
  assert.equal(STAGE2_UPSTREAM, "PekingU/rtdetr_r50vd");
  assert.equal(STAGE2_REPO, "onnx-community/rtdetr_r50vd");
  assert.equal(STAGE2_SIZE_MB, 45.46);
  assert.ok(DETECTION_FLOOR < DEFAULT_THRESHOLD);

  assert.equal(COCO_LABELS.length, 80);
  assert.equal(new Set(COCO_LABELS).size, 80);
  assert.equal(COCO_CATEGORY_IDS.length, 80);
  for (const l of ["sofa", "tvmonitor", "diningtable", "pottedplant", "motorbike", "aeroplane"]) {
    assert.ok(COCO_LABELS.includes(l));
  }
  assert.equal(cocoCategoryId("person"), 1);
  assert.equal(cocoCategoryId("toothbrush"), 90);
  assert.equal(cocoCategoryId("sofa"), 63);
  assert.equal(canonicalCocoName("tvmonitor"), "tv");
  assert.equal(cocoCategoryId("not-a-class"), null);

  const grouped = Object.values(CLASS_GROUPS).flat();
  assert.equal(grouped.length, 80);
  assert.deepEqual([...grouped].sort(), [...COCO_LABELS].sort());
  assert.equal(groupForLabel("cat"), "animal");
  assert.equal(groupForLabel("weird"), "other");
});

test("sample manifest uses ONLY curated zero-person ledgered media/manifest.json scenes", () => {
  assert.ok(SAMPLE_PHOTOS.length >= 6);
  const manifest = JSON.parse(fs.readFileSync(path.join(ROOT, "media/manifest.json"), "utf8"));
  const manifestIds = new Set(manifest.assets.map((a) => a.id));
  const ledger = JSON.parse(
    fs.readFileSync(path.join(ROOT, "image-provenance/ledger.json"), "utf8"),
  );
  const byPath = new Map();
  for (const e of ledger.entries) {
    for (const p of e.paths) byPath.set(p, e);
  }
  for (const s of SAMPLE_PHOTOS) {
    assert.match(s.path, /^media\/assets\/[a-z-]+\.jpg$/);
    assert.ok(fs.existsSync(path.join(ROOT, s.path)), `${s.path} exists on disk`);
    assert.ok(manifestIds.has(s.id), `${s.id} is in media/manifest.json`);
    const entry = byPath.get(s.path);
    assert.ok(entry, `${s.path} is in image-provenance/ledger.json`);
    assert.equal(entry.depictsPeople, false, `${s.path} must be zero-person`);
    assert.equal(
      entry.depictsIdentifiablePerson,
      false,
      `${s.path} must have no identifiable people`,
    );
    assert.ok(s.alt && s.creator && s.license);
    const mAsset = manifest.assets.find((a) => a.id === s.id);
    assert.equal(s.creator, mAsset.creator, `${s.id} creator matches media/manifest.json verbatim`);
    for (const e of s.expect) assert.ok(COCO_LABELS.includes(e), `${e} is a real COCO label`);
  }
});

test("dimension guards, bounded resize, and alpha white-flatten", () => {
  assert.equal(validateImageDimensions(0, 0).ok, false);
  assert.equal(validateImageDimensions(NaN, 10).ok, false);
  assert.equal(validateImageDimensions(10.4, 3).ok, true);
  assert.deepEqual(computeBoundedDimensions(2560, 1280, 1280), {
    width: 1280,
    height: 640,
    scale: 0.5,
  });
  assert.equal(computeBoundedDimensions(100, 50, 1280).scale, 1);
  assert.equal(computeBoundedDimensions(0, 50).width, 0);

  const rgba = new Uint8ClampedArray([255, 0, 0, 255, 0, 0, 0, 0, 0, 0, 255, 128]);
  const rgb = flattenRgbaToWhiteRgb(rgba, 3, 1);
  assert.deepEqual([...rgb.slice(0, 6)], [255, 0, 0, 255, 255, 255]);
  assert.deepEqual([...rgb.slice(6)], [127, 127, 255]);
  assert.throws(() => flattenRgbaToWhiteRgb(rgba, 0, 0), /0×0/);
  assert.throws(() => flattenRgbaToWhiteRgb(new Uint8ClampedArray(4), 2, 2), /too small/);
});

test("clamp, normalize (NaN drop, queryRank, sort), scale, filter, and topKSlice", () => {
  const c = clampBox({ xmin: -10, ymin: 5, xmax: 120, ymax: 40 }, 100, 50);
  assert.deepEqual([c.xmin, c.xmax, c.width, c.wasClamped], [0, 100, 100, true]);
  assert.equal(clampBox({ xmin: 30, ymin: 30, xmax: 10, ymax: 10 }, 100, 100).width, 20);

  const raw = [
    det("chair", 0.54, 10, 10, 50, 60),
    det("cat", 0.9, 0, 0, 20, 20),
    { label: "dog", score: NaN, box: { xmin: 0, ymin: 0, xmax: 10, ymax: 10 } },
    { label: "cup", score: 0.5, box: { xmin: 0, ymin: Infinity, xmax: 10, ymax: 10 } },
    null,
    det("Sofa", 0.42, -5, 0, 200, 90),
  ];
  const n = normalizeDetections(raw, 100, 80);
  assert.deepEqual(n.map((d) => d.label), ["cat", "chair", "sofa"]);
  assert.deepEqual(n.map((d) => d.id), ["det-0", "det-1", "det-2"]);
  assert.deepEqual(n.map((d) => d.queryRank), [1, 2, 3]);
  assert.equal(n[2].box.xmax, 100);
  assert.equal(n[2].wasClamped, true);
  assert.equal(n[2].group, "furniture");
  assert.equal(n[2].cocoName, "couch");

  const s = scaleDetections(n, 2);
  assert.equal(s[0].box.xmax, 40);
  assert.equal(s[0].area, 1600);
  assert.notEqual(s[0], n[0]);

  assert.equal(filterDetections(n, { threshold: 0.5 }).length, 2);
  assert.deepEqual(filterDetections(n, { threshold: 0.3, classes: ["sofa"] }).map((d) => d.label), [
    "sofa",
  ]);
  assert.deepEqual(
    filterDetections(n, { threshold: 0.3, groups: new Set(["animal"]) }).map((d) => d.label),
    ["cat"],
  );
  assert.equal(filterDetections(n, { threshold: 0.3, classes: "all" }).length, 3);
  assert.equal(topKSlice(n, 2).map((d) => d.label).join(","), "cat,chair");
  assert.equal(topKSlice(n, 0).length, 0);
});

test("threshold sweep, scale/aspect/stride breakdowns, and NMS-free overlap audit", () => {
  const dets = normalizeDetections(
    [
      det("cup", 0.2, 0, 0, 20, 20), // small (400), square, S8
      det("chair", 0.5, 0, 0, 60, 120), // medium (7200), portrait
      det("bed", 0.9, 0, 0, 350, 220), // large, landscape, S32
      det("chair", 0.7, 100, 100, 150, 160),
      det("chair", 0.35, 102, 102, 150, 160), // duplicate
    ],
    500,
    500,
  );

  const sweep = thresholdSweep(dets, { from: 0.15, to: 0.85, step: 0.1 });
  assert.deepEqual(sweep.map((r) => r.threshold), [0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85]);
  assert.equal(sweep[0].count, 5);
  assert.equal(sweep.at(-1).count, 1);

  assert.equal(sizeBucket(32 * 32 - 1), "small");
  assert.equal(sizeBucket(32 * 32), "medium");
  assert.equal(sizeBucket(96 * 96), "large");

  const br = areaBreakdown(dets, 500, 500);
  assert.equal(br.small.count, 1);
  assert.equal(br.large.count, 1);
  const asp = aspectBreakdown(dets);
  assert.equal(asp.portrait.count, 1);
  assert.equal(asp.square.count, 3);
  assert.equal(asp.landscape.count, 1);

  assert.equal(strideLevelForBox(dets.find((d) => d.label === "cup").box, 500, 500).stride, 8);
  assert.equal(strideLevelForBox(dets.find((d) => d.label === "bed").box, 500, 500).stride, 32);
  const sb = strideBreakdown(dets, 500, 500);
  assert.equal(sb.reduce((s, r) => s + r.count, 0), 5);

  const audit = auditDuplicateOverlaps(dets, { iouThresh: 0.5 });
  assert.equal(audit.sameClassPairs, 1);
  assert.equal(audit.nmsWouldRemove, 1);
  assert.ok(audit.maxSameClassIou > 0.85);
  assert.equal(greedyNms(dets, 0.5).kept.length, 4);
  assert.ok(computeIou(dets[0].box, dets[0].box) > 0.999);
  assert.equal(summarizeClassCounts(dets)[0].label, "chair");
});

test("robustness crop remapping, IoU matching, and v2-vs-v1 parity diff", () => {
  assert.equal(ROBUSTNESS_PROBES.length, 6);
  const cropBoxes = normalizeDetections([det("cat", 0.88, 10, 10, 110, 110)], 200, 200);
  const remapped = remapCropDetections(cropBoxes, {
    cropFrac: 0.5,
    cropW: 200,
    cropH: 200,
    fullW: 400,
    fullH: 400,
  });
  // crop starts at (100, 100), scale = 200/200 = 1 -> box at [110, 110, 210, 210]
  assert.deepEqual(
    [remapped[0].box.xmin, remapped[0].box.ymin, remapped[0].box.xmax, remapped[0].box.ymax],
    [110, 110, 210, 210],
  );

  const v1 = normalizeDetections(
    [
      det("bed", 0.88, 10, 10, 200, 200),
      det("cup", 0.45, 220, 220, 240, 240),
    ],
    400,
    400,
  );
  const v2 = normalizeDetections(
    [
      det("bed", 0.93, 12, 12, 200, 200),
      det("chair", 0.62, 300, 200, 360, 280),
    ],
    400,
    400,
  );
  const m = matchDetectionsByIoU(v1, v2, { iouThresh: 0.3 });
  assert.equal(m.matched.length, 1);
  assert.equal(m.baseOnly.length, 1);
  assert.equal(m.candOnly.length, 1);
  assert.ok(m.meanIoU > 0.9);
  assert.ok(Math.abs(m.meanScoreDelta - 0.05) < 1e-6);

  const parity = compareDetectorParity(v2, v1, 400, 400, { iouThresh: 0.4 });
  assert.equal(parity.matched.length, 1);
  assert.equal(parity.v2Only.length, 1);
  assert.equal(parity.v1Only.length, 1);
  assert.equal(parity.v1Buckets.small.count, 1);
  assert.equal(parity.v2Buckets.small.count, 0);

  const diffJson = JSON.parse(
    formatParityDiffJson(parity, { name: "room.jpg", threshold: 0.4, generatedAt: "t" }),
  );
  assert.equal(diffJson.stage1.upstreamModel, "PekingU/rtdetr_v2_r50vd");
  assert.equal(diffJson.stage2.upstreamModel, "PekingU/rtdetr_r50vd");
  assert.equal(diffJson.summary.matchedCount, 1);

  // Stage 2 finishing before Stage 1: Stage 2 runs first, then while Stage 2 is mid-inference
  // Stage 1 becomes ready — nextParityStage() schedules Stage 1 before exiting.
  assert.equal(nextParityStage({ s1Ready: false, s2Ready: true, s1Res: null, s2Res: null }), 2);
  assert.equal(nextParityStage({ s1Ready: true, s2Ready: true, s1Res: null, s2Res: { ok: 1 } }), 1);
  assert.equal(
    nextParityStage({ s1Ready: true, s2Ready: true, s1Res: { ok: 1 }, s2Res: { ok: 1 } }),
    0,
  );
});

test("fitted-rect mapping, hit-testing, batch queue, and OWASP CSV/JSON exporters", () => {
  const fit = computeFittedRect(200, 100, 400, 400);
  assert.deepEqual(fit, { left: 0, top: 100, width: 400, height: 200, scale: 2 });
  const rect = { left: 10, top: 20, width: 400, height: 400 };
  assert.deepEqual(clientToImageCoords(rect, 200, 100, 210, 220), { x: 100, y: 50, inside: true });
  assert.equal(
    hitTestDetection(50, 50, normalizeDetections([det("bed", 0.9, 0, 0, 100, 100)], 100, 100))
      .label,
    "bed",
  );
  assert.equal(boxToPercentRect({ xmin: 10, ymin: 20, xmax: 30, ymax: 60 }, 100, 200).cx, 20);

  const items = [
    {
      name: "a.jpg",
      status: "done",
      ms: 2000,
      width: 100,
      height: 100,
      detections: normalizeDetections(
        [det("cup", 0.6, 0, 0, 10, 10), det("chair", 0.5, 0, 0, 50, 50)],
        100,
        100,
      ),
    },
    { name: "b.jpg", status: "cancelled" },
    { name: "c.jpg", status: "queued" },
  ];
  const q = summarizeQueue(items);
  assert.deepEqual([q.total, q.done, q.cancelled, q.queued, q.meanMs], [3, 1, 1, 1, 2000]);
  const inv = aggregateInventory(items, { threshold: 0.4, targets: ["cup", "laptop"] });
  assert.equal(inv.totalObjects, 2);
  assert.equal(inv.checklist[0].found, true);
  assert.equal(inv.checklist[1].found, false);

  assert.equal(escapeCsvCell("=HYPERLINK(1)"), "'=HYPERLINK(1)");
  assert.equal(escapeCsvCell("  +cmd"), "'  +cmd");
  assert.equal(escapeCsvCell("-2"), "'-2");
  assert.equal(escapeCsvCell("@x"), "'@x");
  const dets = normalizeDetections([det("tvmonitor", 0.75, -2, 0, 50, 40)], 100, 80);
  const csv = formatDetectionsCsv(dets, { name: "=evil.jpg", width: 100, height: 80 }).split(
    "\r\n",
  );
  assert.match(csv[0], /^image,index,label,coco_name,/);
  assert.match(csv[1], /^'=evil\.jpg,1,tvmonitor,tv,72,electronic,0\.7500,0,0,50,40,50,40,/);

  const json = JSON.parse(
    formatDetectionsJson(dets, {
      name: "x.png",
      width: 100,
      height: 80,
      threshold: 0.5,
      generatedAt: "t",
    }),
  );
  assert.equal(json.model, "onnx-community/rtdetr_v2_r50vd-ONNX");
  assert.equal(json.upstreamModel, "PekingU/rtdetr_v2_r50vd");

  const coco = JSON.parse(
    formatCocoJson(dets, {
      name: "x.png",
      width: 100,
      height: 80,
      threshold: 0.4,
      generatedAt: "t",
    }),
  );
  assert.equal(coco.info.upstreamModel, "PekingU/rtdetr_v2_r50vd");
  assert.equal(coco.annotations[0].category_id, 72);

  const invCsv = formatInventoryCsv({
    classes: [{ label: "-cup", group: "kitchen", count: 2, images: 1, maxScore: 0.5 }],
  });
  assert.equal(invCsv.split("\r\n")[1], "'-cup,'-cup,kitchen,2,1,0.5000");
});

test("createCamGuard aborts pending getUserMedia, catches play() errors, and stops tracks on pagehide", async () => {
  const stopped = [];
  const makeStream = (id) => ({ getTracks: () => [{ stop: () => stopped.push(id) }] });
  let resolveGum;
  const handlers = {};
  const win = {
    addEventListener: (t, fn) => {
      handlers[t] = fn;
    },
    removeEventListener: (t) => {
      delete handlers[t];
    },
  };
  const guard = createCamGuard({
    getUserMedia: () =>
      new Promise((r) => {
        resolveGum = r;
      }),
    win,
  });
  const video = { srcObject: null, play: async () => {}, pause() {} };
  const p = guard.start(video);
  guard.stop();
  resolveGum(makeStream("s1"));
  assert.deepEqual(await p, { aborted: true, stream: null });
  assert.deepEqual(stopped, ["s1"]);
  assert.equal(video.srcObject, null);

  const p2 = guard.start(video);
  resolveGum(makeStream("s2"));
  const r2 = await p2;
  assert.equal(r2.aborted, false);
  assert.equal(guard.isActive, true);
  handlers.pagehide();
  assert.equal(guard.isActive, false);
  assert.ok(stopped.includes("s2"));

  const failing = createCamGuard({ getUserMedia: async () => makeStream("s3"), win });
  await assert.rejects(
    failing.start({
      srcObject: null,
      play: async () => {
        throw new Error("NotAllowedError");
      },
      pause() {},
    }),
    /NotAllowedError/,
  );
  assert.ok(stopped.includes("s3"));
  failing.destroy();
});

function fakeTarget(extra = {}) {
  const l = new Map();
  return {
    ...extra,
    classList: { add() {}, remove() {} },
    addEventListener(t, fn) {
      (l.get(t) || l.set(t, []).get(t)).push(fn);
    },
    removeEventListener(t, fn) {
      l.set(t, (l.get(t) || []).filter((f) => f !== fn));
    },
    fire(t, ev) {
      for (const fn of l.get(t) || []) fn(ev);
      return ev;
    },
  };
}

function fakeEvent(extra = {}) {
  return {
    defaultPrevented: false,
    propagationStopped: false,
    preventDefault() {
      this.defaultPrevented = true;
    },
    stopPropagation() {
      this.propagationStopped = true;
    },
    ...extra,
  };
}

test("wireImageInput: drop bubbles, capture dragend/drop registered, paste guards defaultPrevented + editable", () => {
  const input = fakeTarget({ files: [], value: "x", disabled: false });
  const dropZone = fakeTarget();
  const winListeners = [];
  const win = {
    addEventListener(t, fn, cap) {
      winListeners.push([t, fn, Boolean(cap)]);
    },
    removeEventListener() {},
    fire(t, ev) {
      for (const [type, fn] of winListeners) if (type === t) fn(ev);
      return ev;
    },
  };
  const got = [];
  const rejected = [];
  let locked = false;
  const unwire = wireImageInput({
    input,
    dropZone,
    win,
    onFiles: (f, how) => got.push([f.map((x) => x.name), how]),
    onReject: (m) => rejected.push(m),
    isLocked: () => locked,
  });

  assert.ok(winListeners.some(([t, , cap]) => t === "dragend" && cap === true));
  assert.ok(winListeners.some(([t, , cap]) => t === "drop" && cap === true));

  const img = { name: "a.jpg", type: "image/jpeg" };
  const txt = { name: "notes.txt", type: "text/plain" };
  const drop = dropZone.fire("drop", fakeEvent({ dataTransfer: { files: [img] } }));
  assert.equal(drop.defaultPrevented, true);
  assert.equal(drop.propagationStopped, false);
  assert.deepEqual(got.at(-1), [["a.jpg"], "drop"]);

  dropZone.fire("drop", fakeEvent({ dataTransfer: { files: [txt] } }));
  assert.match(rejected.at(-1), /notes\.txt/);

  input.files = [txt];
  input.fire("change", {});
  assert.equal(input.value, "");

  const pasteEditable = win.fire(
    "paste",
    fakeEvent({
      target: { tagName: "INPUT", type: "text" },
      clipboardData: {
        items: [{
          kind: "file",
          type: "image/png",
          getAsFile: () => ({ name: "e.png", type: "image/png" }),
        }],
      },
    }),
  );
  assert.equal(pasteEditable.defaultPrevented, false);

  const pasteOk = win.fire(
    "paste",
    fakeEvent({
      target: null,
      clipboardData: {
        items: [{
          kind: "file",
          type: "image/png",
          getAsFile: () => ({ name: "p.png", type: "image/png" }),
        }],
      },
    }),
  );
  assert.equal(pasteOk.defaultPrevented, true);
  assert.deepEqual(got.at(-1), [["p.png"], "paste"]);

  locked = true;
  dropZone.fire("drop", fakeEvent({ dataTransfer: { files: [img] } }));
  assert.equal(got.length, 2);
  unwire();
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

test("RtDetrV2Engine & RtDetrV1Engine: coalesced load, Retry teardown, FIFO detect, epoch-safe dispose", async () => {
  const spawned = [];
  const engine = new RtDetrV2Engine({
    workerFactory: () => {
      const w = createFakeWorker();
      spawned.push(w);
      return w;
    },
  });
  await assert.rejects(
    engine.detect({ rgb: new Uint8ClampedArray(3), width: 1, height: 1 }),
    /not initialised/,
  );

  const l1 = engine.load();
  const l2 = engine.load();
  assert.equal(spawned.length, 1);
  spawned[0].emit("message", { data: { type: "error", id: null, message: "fetch 503" } });
  await assert.rejects(l1, /fetch 503/);
  await assert.rejects(l2, /fetch 503/);
  assert.equal(spawned[0].terminated, true);

  const retry = engine.load();
  const loadId = spawned[1].posted[0].msg.loadId;
  spawned[1].emit("message", { data: { type: "ready", loadId: loadId - 1 } });
  assert.equal(engine.ready, false);
  spawned[1].emit("message", { data: { type: "ready", device: "wasm", dtype: "q8", loadId } });
  assert.deepEqual(await retry, { device: "wasm", dtype: "q8" });

  const rgb = new Uint8ClampedArray([1, 2, 3, 4, 5, 6]);
  const d1 = engine.detect({ rgb, width: 2, height: 1, threshold: 0.15 });
  const d2 = engine.detect({ rgb, width: 2, height: 1 });
  const sent = () => spawned[1].posted.filter((x) => x.msg.type === "detect");
  assert.equal(sent().length, 1);
  assert.notEqual(sent()[0].msg.rgb.buffer, rgb.buffer);
  spawned[1].emit("message", {
    data: {
      type: "result",
      id: sent()[0].msg.id,
      ms: 1950,
      nanCount: 0,
      width: 2,
      height: 1,
      detections: [{ label: "bed", score: 0.94, box: { xmin: -1, ymin: 0, xmax: 3, ymax: 1 } }],
    },
  });
  const r1 = await d1;
  assert.equal(r1.detections[0].label, "bed");
  assert.equal(r1.detections[0].box.xmin, 0);
  assert.equal(sent().length, 2);

  engine.dispose("Released");
  await assert.rejects(d2, (err) => err.isDisposed === true && /Released/.test(err.message));
  assert.ok(spawned[1].posted.some((x) => x.msg.type === "dispose"));
  assert.equal(spawned[1].terminated, true);

  // Stage 2 v1 client also uses SerialWorkerClient cleanly
  const v1Spawned = [];
  const v1 = new RtDetrV1Engine({
    workerFactory: () => {
      const w = createFakeWorker();
      v1Spawned.push(w);
      return w;
    },
  });
  const vl = v1.load();
  v1Spawned[0].emit("message", {
    data: { type: "ready", device: "wasm", dtype: "q8", loadId: v1Spawned[0].posted[0].msg.loadId },
  });
  await vl;
  v1.dispose("Stage 2 released");
  assert.equal(v1Spawned[0].terminated, true);
});

test("worker, CSS, and all 5 routes satisfy lifecycle, hygiene, Show-the-code, and acceptance contracts", () => {
  const walk = (d) =>
    fs.readdirSync(d, { withFileTypes: true }).flatMap((e) =>
      e.isDirectory() ? walk(path.join(d, e.name)) : [path.join(d, e.name)]
    );
  const files = walk(MODEL_DIR);
  assert.deepEqual(
    files.filter((f) => /\.(png|jpe?g|webp|avif|gif|bmp|wav|mp3|mp4|webm)$/i.test(f)),
    [],
    "no unledgered media inside model dir",
  );
  assert.equal(fs.existsSync(path.join(MODEL_DIR, "acceptance.json")), false);

  const workerSrc = fs.readFileSync(path.join(MODEL_DIR, "worker.js"), "utf8");
  assert.match(workerSrc, /import \{ TRANSFORMERS_URL \} from "\.\.\/\.\.\/lib\/webai\.js"/);
  assert.match(
    workerSrc,
    /pipeline\(\s*"object-detection",\s*"onnx-community\/rtdetr_v2_r50vd-ONNX",\s*\{[\s\S]*dtype:\s*"q8"[\s\S]*device:\s*"wasm"/,
  );
  assert.match(workerSrc, /disposeEpoch \+= 1;\s*\n\s*loadEpoch \+= 1;/);
  assert.match(workerSrc, /instance\.dispose\?\.\(\)/);
  assert.match(workerSrc, /instance\.model\?\.dispose\?\.\(\)/);
  assert.match(workerSrc, /let opQueue = Promise\.resolve\(\)/);
  assert.match(workerSrc, /err\.cancelledByEpoch = true/);
  assert.match(workerSrc, /nanCount \+= 1/);
  assert.doesNotMatch(workerSrc, /@huggingface\/transformers@/);

  const cssSrc = fs.readFileSync(path.join(MODEL_DIR, "rtdetr-v2-r50.css"), "utf8");
  assert.doesNotMatch(cssSrc, /#[0-9a-fA-F]{3,8}\b/, "CSS has zero raw hex colours");
  assert.doesNotMatch(cssSrc, /var\(--(ok|err)\)/, "CSS uses no --ok/--err");
  assert.match(cssSrc, /\.rd-video\[hidden\][\s\S]*display:\s*none/);
  assert.match(cssSrc, /min-block-size:\s*44px/);

  for (const f of files) {
    const src = fs.readFileSync(f, "utf8");
    assert.doesNotMatch(
      src,
      /@huggingface\/transformers@3\.7\.5[^\s/]/,
      `currency trap in ${path.relative(ROOT, f)}`,
    );
    if (/\.(html|js|mjs|css)$/.test(f)) {
      assert.doesNotMatch(src, /#[0-9a-fA-F]{3,8}\b/, `raw hex in ${path.relative(ROOT, f)}`);
      assert.doesNotMatch(src, /var\(--(ok|err)\)/, `--ok/--err in ${path.relative(ROOT, f)}`);
    }
    if (/\.(html|js|mjs)$/.test(f)) {
      assert.doesNotMatch(src, /\.innerHTML\b/, `.innerHTML in ${path.relative(ROOT, f)}`);
      for (const re of NON_LITERAL_STAGE_PATTERNS) {
        re.lastIndex = 0;
        assert.doesNotMatch(src, re, `non-literal stage pattern in ${path.relative(ROOT, f)}`);
      }
    }
  }

  for (const rel of ROUTES) {
    const html = fs.readFileSync(path.join(MODEL_DIR, rel), "utf8");
    const where = `models/rtdetr-v2-r50vd/${rel}`;
    const route = rel.replace(/index\.html$/, "");
    assert.ok(
      html.includes(`rel="canonical" href="https://webai.show/models/rtdetr-v2-r50vd/${route}"`),
      where,
    );
    assert.match(html, /rtdetr-v2-r50\.css/);
    assert.match(html, /public\/styles\.css/);
    assert.equal([...html.matchAll(/aria-current="page"/g)].length, 1, where);
    assert.match(html, /createModelLoader\(/, where);
    assert.match(html, /modelId: "onnx-community\/rtdetr_v2_r50vd-ONNX"/, where);
    assert.match(html, /label: "RT-DETRv2 R50vd"/, where);
    assert.match(html, /<input[^>]+type="file"[^>]+accept="image\/\*"/, where);
    assert.match(html, /wireImageInput\(/, where);
    assert.match(html, /createCamGuard\(/, where);
    assert.match(html, /function clearInputError\(/, where);
    assert.match(html, /isReading = false/, where);
    assert.match(html, /role="status"/, where);
    assert.match(html, /classList\.toggle\("err"/, where);
    assert.match(html, /isDisposed/, where);
    assert.match(html, /\.dispose\(/, where);
    assert.doesNotMatch(
      html,
      /\binst\.dispose\(/,
      `${where} must call engine.dispose, never inst.dispose`,
    );
    assert.match(html, /onDispose:/, where);
    assert.match(html, /pagehide/, where);

    const panels = [
      ...html.matchAll(
        /<details class="show-code" data-src="([^"]+)" data-lines="(\d+)-(\d+)" data-label="([^"]+)">\s*<summary>([^<]+)<\/summary>/g,
      ),
    ];
    assert.ok(panels.length >= 1, `${where} has show-code panels`);
    assert.equal(
      panels.length,
      [...html.matchAll(/class="show-code"/g)].length,
      `${where} balanced show-code`,
    );
    for (const [, src, a, b, label, summary] of panels) {
      assert.match(summary, /^Show the code — \S/, where);
      const lines = fs.readFileSync(
        path.resolve(path.dirname(path.join(MODEL_DIR, rel)), src),
        "utf8",
      ).split(/\r?\n/);
      const fn = /—\s*(\w+)\(\)/.exec(label)?.[1];
      assert.ok(fn, where);
      assert.match(
        lines[Number(a) - 1],
        new RegExp(`^(export )?(async )?(function ${fn}\\b|class ${fn}\\b)`),
        `${where} ${src}:${a}`,
      );
      assert.equal(lines[Number(b) - 1], "}", `${where} ${src}:${b}`);
    }
  }

  const multi = fs.readFileSync(path.join(MODEL_DIR, "multi-model/index.html"), "utf8");
  assert.match(multi, /<div data-model-pack><\/div>/);
  assert.match(multi, /createModelPack\(/);
  assert.equal([...multi.matchAll(/createModelLoader\(/g)].length, 2);
  assert.equal([...multi.matchAll(/group:\s*false/g)].length, 2);
  assert.match(multi, /modelId: "onnx-community\/rtdetr_r50vd"/);
  assert.match(multi, /label: "RT-DETR R50vd \(v1\)"/);
  assert.match(multi, /let s1ReleasedAt = -Infinity/);
  assert.match(multi, /let s2ReleasedAt = -Infinity/);
  assert.equal([...multi.matchAll(/operation === "clearing"/g)].length, 2);
  assert.ok(multi.indexOf("data-model-pack") < multi.indexOf('class="stage-cards"'));
  assert.match(multi, /while\s*\(mySeq === runSeq && source && \(stage = nextParityStage\(/);
  assert.match(multi, /else if \(s1Res && !s2Ready\)/);
  assert.match(multi, /else if \(s2Res && !s1Ready\)/);
  assert.match(multi, /\$\("sel-status"\)\.textContent =/);

  const overview = fs.readFileSync(path.join(MODEL_DIR, "index.html"), "utf8");
  assert.match(overview, /\["m-ms", "m-raw", "m-shown", "m-classes", "m-dupes", "m-nan"\]/);
  const basics = fs.readFileSync(path.join(MODEL_DIR, "basics/index.html"), "utf8");
  assert.match(basics, /\$\("sel-status"\)\.textContent =/);
});

test("conformance.json and _questions.json are schema-valid", () => {
  const conf = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(conf), []);
  assert.equal(conf.id, "rtdetr-v2-r50vd");
  assert.equal(conf.identity.hfId, "PekingU/rtdetr_v2_r50vd");
  const q = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "_questions.json"), "utf8"));
  assert.deepEqual(validateCritique(q), []);
  assert.ok(q.guidanceConsulted.length >= 3);
  for (const g of q.followUpGoals) assert.ok(["additive-demo", "targeted-fix"].includes(g.kind));
});
