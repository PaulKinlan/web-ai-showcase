// Unit, lifecycle, and static-contract tests for models/yolos-small/ (HUSTVL YOLOS-Small,
// Xenova/yolos-small, + Depth Anything v2 Small Stage 2). Browser-free and network-free.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  aggregateInventory,
  ARCHITECTURE,
  areaBreakdown,
  auditDuplicateOverlaps,
  boxToPercentRect,
  buildSpatialInventory,
  clampBox,
  CLASS_GROUPS,
  classifyDepthBand,
  clientToImageCoords,
  COCO_CATEGORY_IDS,
  COCO_LABELS,
  cocoCategoryId,
  computeBoundedDimensions,
  computeBoxDepthStats,
  computeFittedRect,
  computeIou,
  computeQuadraticFit,
  computeRecallVsBaseline,
  computeVitPatchTelemetry,
  computeYolosPreprocessorDims,
  DEFAULT_THRESHOLD,
  DETECTION_FLOOR,
  DETECTOR_COMPARE,
  DEVICE,
  DTYPE,
  escapeCsvCell,
  filterDetections,
  flattenRgbaToWhiteRgb,
  formatCocoJson,
  formatDetectionsCsv,
  formatDetectionsJson,
  formatInventoryCsv,
  formatSpatialCsv,
  formatSpatialJson,
  greedyNms,
  groupForLabel,
  hitTestDetection,
  LICENSE,
  normalizeDetections,
  NUM_DET_TOKENS,
  NUM_HEADS,
  NUM_LAYERS,
  ONNX_REPO,
  PARAMS_M,
  PATCH_SIZE,
  PERTURBATION_PRESETS,
  RESOLUTION_SWEEP_EDGES,
  SAMPLE_PHOTOS,
  scaleDetections,
  SIZE_MB,
  sizeBucket,
  STAGE2_REPO,
  STAGE2_SIZE_MB,
  summarizeClassCounts,
  summarizeQueue,
  TASK,
  thresholdSweep,
  UPSTREAM_MODEL,
  validateImageDimensions,
} from "../models/yolos-small/yolos-core.mjs";
import {
  createCamGuard,
  DepthAnythingClient,
  wireImageInput,
  YolosEngine,
} from "../models/yolos-small/yolos.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");
const MODEL_DIR = path.join(ROOT, "models/yolos-small");
const ROUTES = ["index.html", "basics/index.html", "practical/index.html", "wild/index.html", "multi-model/index.html"];

// Exact NON_LITERAL_STAGE_PATTERNS from scripts/check-portfolio-acceptance.mjs
const NON_LITERAL_STAGE_PATTERNS = [
  /\bpipeline\s*\(\s*["'`][^"'`]*["'`]\s*,\s*(?!["'`)\s])/g,
  /(?<![\w$-])modelId\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
  /(?<![\w$-])model\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
  /\bfrom_?pretrained\s*\(\s*(?!["'`)\s])/gi,
];

const det = (label, score, xmin, ymin, xmax, ymax) => ({ label, score, box: { xmin, ymin, xmax, ymax } });

test("grounded metadata matches Xenova/yolos-small config.json and Stage 2 depth repo", () => {
  assert.equal(UPSTREAM_MODEL, "hustvl/yolos-small");
  assert.equal(ONNX_REPO, "Xenova/yolos-small");
  assert.equal(TASK, "object-detection");
  assert.equal(ARCHITECTURE, "YolosForObjectDetection");
  assert.equal(LICENSE, "Apache-2.0");
  assert.equal(DEVICE, "wasm");
  assert.equal(DTYPE, "q8");
  assert.equal(SIZE_MB, 56.96);
  assert.equal(PATCH_SIZE, 16);
  assert.equal(NUM_HEADS, 6);
  assert.equal(NUM_LAYERS, 12);
  assert.equal(PARAMS_M, 30.7);
  assert.equal(NUM_DET_TOKENS, 100);
  assert.equal(STAGE2_REPO, "onnx-community/depth-anything-v2-small");
  assert.equal(STAGE2_SIZE_MB, 27.26);
  assert.ok(DETECTION_FLOOR < DEFAULT_THRESHOLD);
  assert.equal(COCO_LABELS.length, 80);
  assert.equal(new Set(COCO_LABELS).size, 80);
  assert.equal(COCO_CATEGORY_IDS.length, 80);
  assert.equal(cocoCategoryId("person"), 1);
  assert.equal(cocoCategoryId("couch"), 63);
  assert.equal(cocoCategoryId("tv"), 72);
  assert.equal(cocoCategoryId("toothbrush"), 90);
  assert.equal(cocoCategoryId("not-a-class"), null);
  const grouped = Object.values(CLASS_GROUPS).flat();
  assert.deepEqual([...grouped].sort(), [...COCO_LABELS].sort());
  assert.equal(groupForLabel("cat"), "animal");
  assert.equal(groupForLabel("weird"), "other");
  assert.ok(DETECTOR_COMPARE.length >= 4);
  assert.deepEqual([...RESOLUTION_SWEEP_EDGES], [320, 480, 640, 800]);
  assert.ok(PERTURBATION_PRESETS.length >= 5);
});

test("sample manifest references only existing ledgered media/assets photographs", () => {
  assert.ok(SAMPLE_PHOTOS.length >= 6);
  const ledger = fs.readFileSync(path.join(ROOT, "image-provenance/ledger.json"), "utf8");
  for (const s of SAMPLE_PHOTOS) {
    assert.match(s.path, /^media\/assets\/[a-z-]+\.jpg$/);
    assert.ok(fs.existsSync(path.join(ROOT, s.path)), `${s.path} exists`);
    assert.ok(ledger.includes(path.basename(s.path, ".jpg")), `${s.path} is ledgered`);
    assert.ok(s.alt && s.creator && s.license);
    for (const e of s.expect) assert.ok(COCO_LABELS.includes(e), `${e} is a real YOLOS-Small COCO label`);
  }
});

test("ViT 16x16 patch grid and O(N^2) [DET] token telemetry scale quadratically across resolutions", () => {
  const d800 = computeYolosPreprocessorDims(1280, 854, 800, 1333);
  assert.deepEqual({ width: d800.width, height: d800.height }, { width: 1199, height: 800 });
  const t320 = computeVitPatchTelemetry(1280, 854, 320);
  const t800 = computeVitPatchTelemetry(1280, 854, 800);
  assert.equal(t320.cols, Math.floor(t320.inputWidth / 16));
  assert.equal(t320.rows, Math.floor(t320.inputHeight / 16));
  assert.equal(t800.patchCount, t800.cols * t800.rows);
  assert.equal(t800.totalTokens, 1 + t800.patchCount + 100);
  assert.equal(t800.totalAttentionPairs, 12 * t800.totalTokens * t800.totalTokens);
  assert.ok(t800.relativePairsTo320 > 20, "800px attention pairs exceed 320px by >20x");
  assert.equal(computeVitPatchTelemetry(0, 0).patchCount, 0);
});

test("dimension guards, bounded resize, and alpha white-flatten", () => {
  assert.equal(validateImageDimensions(0, 0).ok, false);
  assert.equal(validateImageDimensions(NaN, 10).ok, false);
  assert.equal(validateImageDimensions(10.4, 3).ok, true);
  assert.deepEqual(computeBoundedDimensions(2560, 1280, 1280), { width: 1280, height: 640, scale: 0.5 });
  assert.equal(computeBoundedDimensions(100, 50, 1280).scale, 1);
  const rgba = new Uint8ClampedArray([255, 0, 0, 255, 0, 0, 0, 0, 0, 0, 255, 128]);
  const rgb = flattenRgbaToWhiteRgb(rgba, 3, 1);
  assert.deepEqual([...rgb.slice(0, 6)], [255, 0, 0, 255, 255, 255]);
  assert.deepEqual([...rgb.slice(6)], [127, 127, 255]);
  assert.throws(() => flattenRgbaToWhiteRgb(rgba, 0, 0), /0×0/);
});

test("box clamping, normalization, scaling, filtering, duplicate audit, sweep, and hit-test", () => {
  const c = clampBox({ xmin: -10, ymin: 5, xmax: 120, ymax: 40 }, 100, 50);
  assert.deepEqual([c.xmin, c.xmax, c.width, c.wasClamped], [0, 100, 100, true]);
  const raw = [det("chair", 0.54, 10, 10, 50, 60), det("cat", 0.9, 0, 0, 20, 20), { label: "dog", score: NaN, box: {} }, det("Couch", 0.42, -5, 0, 200, 90)];
  const n = normalizeDetections(raw, 100, 80);
  assert.deepEqual(n.map((d) => d.label), ["cat", "chair", "couch"]);
  assert.equal(n[2].box.xmax, 100);
  assert.equal(scaleDetections(n, 2)[0].box.xmax, 40);
  assert.equal(filterDetections(n, { threshold: 0.5 }).length, 2);
  assert.deepEqual(filterDetections(n, { threshold: 0.3, groups: new Set(["animal"]) }).map((d) => d.label), ["cat"]);

  const dets = normalizeDetections([
    det("chair", 0.6, 0, 0, 100, 100),
    det("chair", 0.3, 5, 5, 100, 100),
    det("cat", 0.9, 10, 10, 90, 90),
  ], 200, 200);
  const audit = auditDuplicateOverlaps(dets, { iouThresh: 0.5 });
  assert.equal(audit.sameClassPairs, 1);
  assert.equal(audit.nmsWouldRemove, 1);
  assert.equal(greedyNms(dets, 0.5).kept.length, 2);

  assert.equal(thresholdSweep(dets, { from: 0.15, to: 0.85, step: 0.1 })[0].count, 3);
  assert.equal(sizeBucket(400), "small");
  assert.equal(sizeBucket(1600), "medium");
  assert.equal(sizeBucket(12000), "large");
  assert.equal(areaBreakdown(dets, 200, 200).large.count, 1);
  assert.equal(summarizeClassCounts(dets)[0].label, "chair");

  assert.deepEqual(computeFittedRect(200, 100, 400, 400), { left: 0, top: 100, width: 400, height: 200, scale: 2 });
  assert.deepEqual(clientToImageCoords({ left: 10, top: 20, width: 400, height: 400 }, 200, 100, 210, 220), { x: 100, y: 50, inside: true });
  assert.equal(hitTestDetection(30, 30, dets).label, "cat");
  assert.deepEqual(boxToPercentRect({ xmin: 10, ymin: 20, xmax: 30, ymax: 60 }, 100, 200), { left: 10, top: 10, width: 20, height: 20, cx: 20, cy: 20 });
});

test("batch queue, inventory density, quadratic scaling fit, and recall comparison", () => {
  const items = [
    { name: "a.jpg", status: "done", ms: 2000, width: 1000, height: 1000, detections: normalizeDetections([det("cup", 0.6, 0, 0, 100, 100), det("chair", 0.5, 0, 0, 200, 200)], 1000, 1000) },
    { name: "b.jpg", status: "done", ms: 1000, width: 1000, height: 1000, detections: normalizeDetections([det("cup", 0.9, 0, 0, 100, 100)], 1000, 1000) },
    { name: "c.jpg", status: "cancelled" },
  ];
  const q = summarizeQueue(items);
  assert.deepEqual([q.total, q.done, q.cancelled, q.meanMs], [3, 2, 1, 1500]);
  const inv = aggregateInventory(items, { threshold: 0.4, targets: ["cup", "tv"] });
  assert.equal(inv.totalObjects, 3);
  assert.equal(inv.objectsPerImage, 1.5);
  assert.equal(inv.objectsPerMegapixel, 1.5);
  assert.deepEqual(inv.checklist.map((c) => [c.label, c.found]), [["cup", true], ["tv", false]]);

  const rec = computeRecallVsBaseline(
    [det("bed", 0.9, 10, 10, 100, 100), det("vase", 0.6, 110, 20, 140, 80)],
    [det("bed", 0.85, 12, 12, 98, 98)],
  );
  assert.equal(rec.matched, 1);
  assert.equal(rec.recall, 0.5);
  assert.ok(Math.abs(rec.meanScoreDelta - (-0.05)) < 1e-6);

  const fit = computeQuadraticFit([
    { shortEdge: 320, totalTokens: 701, ms: 1200 },
    { shortEdge: 480, totalTokens: 1451, ms: 3000 },
    { shortEdge: 640, totalTokens: 2501, ms: 6800 },
    { shortEdge: 800, totalTokens: 3851, ms: 14200 },
  ]);
  assert.ok(fit.rSquared > 0.96, `quadratic fit R^2=${fit.rSquared}`);
  assert.ok(fit.slopePerMillionPairs > 800);
  const nestedFit = computeQuadraticFit([
    { shortEdge: 320, patchStats: { totalTokens: 701 }, ms: 1165 },
    { shortEdge: 800, patchStats: { totalTokens: 3801 }, ms: 13510 },
  ]);
  assert.equal(nestedFit.points.length, 2);
  assert.ok(nestedFit.slopePerMillionPairs > 800);
});

test("multi-model per-box relative depth histogram, bands, spatial ranking, and spatial exporters", () => {
  const W = 10;
  const H = 10;
  const gray = new Uint8Array(W * H);
  // Left half = foreground (210), right half = background (40)
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) gray[y * W + x] = x < 5 ? 210 : 40;
  }
  const s = computeBoxDepthStats(gray, W, H, { xmin: 0, ymin: 0, xmax: 5, ymax: 10 });
  assert.equal(s.median, 210);
  assert.equal(s.band, "foreground");
  assert.equal(classifyDepthBand(0.5), "mid-ground");
  assert.equal(classifyDepthBand(0.2), "background");

  const dets = normalizeDetections([
    det("chair", 0.8, 5, 0, 10, 10),
    det("cat", 0.7, 0, 0, 5, 10),
  ], W, H);
  const sp = buildSpatialInventory(dets, gray, W, H);
  assert.deepEqual(sp.items.map((x) => [x.depthRank, x.label, x.depth.band]), [
    [1, "cat", "foreground"],
    [2, "chair", "background"],
  ]);
  assert.deepEqual(sp.bands, { foreground: 1, "mid-ground": 0, background: 1 });

  const csv = formatSpatialCsv(sp.items, { name: "=trap.jpg" }).split("\r\n");
  assert.match(csv[1], /^'=trap\.jpg,1,cat,/);
  const json = JSON.parse(formatSpatialJson(sp, { name: "room.jpg", width: W, height: H, threshold: 0.4, generatedAt: "t" }));
  assert.equal(json.stage1_model, "Xenova/yolos-small");
  assert.equal(json.stage2_model, "onnx-community/depth-anything-v2-small");
  assert.equal(json.objects[0].depth_rank, 1);
});

test("formula-safe RFC 4180 CSV, JSON, inventory CSV, and COCO JSON exporters", () => {
  assert.equal(escapeCsvCell("=HYPERLINK(1)"), "'=HYPERLINK(1)");
  assert.equal(escapeCsvCell("  +cmd"), "'  +cmd");
  assert.equal(escapeCsvCell(" \t=1"), "' \t=1");
  assert.equal(escapeCsvCell("-2"), "'-2");
  assert.equal(escapeCsvCell("@x"), "'@x");
  assert.equal(escapeCsvCell('a "b", c'), '"a ""b"", c"');

  const dets = normalizeDetections([det("couch", 0.75, -2, 0, 50, 40)], 100, 80);
  const csv = formatDetectionsCsv(dets, { name: "=evil.jpg", width: 100, height: 80 }).split("\r\n");
  assert.equal(csv[0], "image,index,label,coco_category_id,group,score,xmin,ymin,xmax,ymax,width,height,area_pct");
  assert.equal(csv[1], "'=evil.jpg,1,couch,63,furniture,0.7500,0,0,50,40,50,40,25.00");

  const coco = JSON.parse(formatCocoJson([{ name: "a.jpg", width: 100, height: 80, detections: dets }], { threshold: 0.4, generatedAt: "2026-01-01T00:00:00Z" }));
  assert.equal(coco.info.model, "Xenova/yolos-small");
  assert.equal(coco.annotations[0].category_id, 63);
  const cocoUnknown = JSON.parse(formatCocoJson([
    { name: "a.jpg", width: 100, height: 80, detections: normalizeDetections([det("custom-a", 0.9, 0, 0, 10, 10), det("custom-b", 0.8, 10, 0, 20, 10)], 100, 80) },
    { name: "b.jpg", width: 100, height: 80, detections: normalizeDetections([det("custom-a", 0.7, 0, 0, 10, 10)], 100, 80) },
  ], { threshold: 0.4, generatedAt: "2026-01-01T00:00:00Z" }));
  assert.deepEqual(cocoUnknown.categories.map((c) => [c.name, c.id]), [["custom-a", 1000], ["custom-b", 1001]]);
  assert.equal(cocoUnknown.annotations[2].category_id, 1000, "repeated unknown label keeps stable COCO category_id");
  const json = JSON.parse(formatDetectionsJson(dets, { name: "x.png", width: 100, height: 80, threshold: 0.5, generatedAt: "t" }));
  assert.equal(json.model, "Xenova/yolos-small");
  const inv = formatInventoryCsv({ classes: [{ label: "-cup", group: "kitchen", count: 2, images: 1, maxScore: 0.5 }] });
  assert.equal(inv.split("\r\n")[1], "'-cup,kitchen,2,1,0.5000");
});

test("createCamGuard aborts pending getUserMedia, catches play() errors, and cleans up on pagehide", async () => {
  const stopped = [];
  const makeStream = (id) => ({ getTracks: () => [{ stop: () => stopped.push(id) }] });
  let resolveGum;
  const handlers = {};
  const win = { addEventListener: (t, fn) => { handlers[t] = fn; }, removeEventListener: (t) => { delete handlers[t]; } };
  const guard = createCamGuard({ getUserMedia: () => new Promise((r) => { resolveGum = r; }), win });
  const video = { srcObject: null, play: async () => {}, pause() {} };
  const p = guard.start(video);
  guard.stop();
  resolveGum(makeStream("s1"));
  assert.deepEqual(await p, { aborted: true, stream: null });
  assert.deepEqual(stopped, ["s1"]);

  const p2 = guard.start(video);
  resolveGum(makeStream("s2"));
  assert.equal((await p2).aborted, false);
  handlers.pagehide();
  assert.equal(guard.isActive, false);
  assert.ok(stopped.includes("s2"));

  const failing = createCamGuard({ getUserMedia: async () => makeStream("s3"), win });
  await assert.rejects(failing.start({ srcObject: null, play: async () => { throw new Error("NotAllowedError"); }, pause() {} }), /NotAllowedError/);
  assert.ok(stopped.includes("s3"));
  failing.destroy();
});

function fakeTarget(extra = {}) {
  const l = new Map();
  return {
    ...extra,
    classList: { add() {}, remove() {} },
    addEventListener(t, fn) { (l.get(t) || l.set(t, []).get(t)).push(fn); },
    removeEventListener(t, fn) { l.set(t, (l.get(t) || []).filter((f) => f !== fn)); },
    fire(t, ev) { for (const fn of l.get(t) || []) fn(ev); return ev; },
  };
}
function fakeEvent(extra = {}) {
  return {
    defaultPrevented: false,
    propagationStopped: false,
    preventDefault() { this.defaultPrevented = true; },
    stopPropagation() { this.propagationStopped = true; },
    ...extra,
  };
}

test("wireImageInput preserves drop bubbling, rejects non-images visibly, and guards paste", () => {
  const input = fakeTarget({ files: [], value: "x", disabled: false });
  const dropZone = fakeTarget();
  const doc = fakeTarget();
  const got = [];
  const rejected = [];
  const unwire = wireImageInput({ input, dropZone, doc, onFiles: (f, how) => got.push([f.map((x) => x.name), how]), onReject: (m) => rejected.push(m) });
  const img = { name: "a.jpg", type: "image/jpeg" };
  const txt = { name: "notes.txt", type: "text/plain" };

  const drop = dropZone.fire("drop", fakeEvent({ dataTransfer: { files: [img] } }));
  assert.equal(drop.defaultPrevented, true);
  assert.equal(drop.propagationStopped, false);
  assert.deepEqual(got.at(-1), [["a.jpg"], "drop"]);

  dropZone.fire("drop", fakeEvent({ dataTransfer: { files: [txt] } }));
  assert.match(rejected.at(-1), /notes\.txt/);

  const pasteSkipped = doc.fire("paste", fakeEvent({ defaultPrevented: true, clipboardData: { items: [{ kind: "file", type: "image/png", getAsFile: () => img }] } }));
  assert.equal(got.length, 1, "paste respects defaultPrevented");

  const pasteOk = doc.fire("paste", fakeEvent({ target: null, clipboardData: { items: [{ kind: "file", type: "image/png", getAsFile: () => ({ name: "p.png", type: "image/png" }) }] } }));
  assert.equal(pasteOk.defaultPrevented, true);
  assert.deepEqual(got.at(-1), [["p.png"], "paste"]);
  unwire();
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
    postMessage(msg, transfer) { posted.push({ msg, transfer }); },
    terminate() { terminated = true; },
    emit(type, payload) { for (const fn of listeners.get(type) || []) fn(payload); },
  };
}

test("YolosEngine and DepthAnythingClient: FIFO queueing, teardown on error, and epoch-safe isDisposed", async () => {
  const spawned = [];
  const engine = new YolosEngine({ workerFactory: () => { const w = createFakeWorker(); spawned.push(w); return w; } });
  await assert.rejects(engine.detect({ rgb: new Uint8ClampedArray(3), width: 1, height: 1 }), /not initialised/);

  const l1 = engine.load();
  const l2 = engine.load();
  assert.equal(spawned.length, 1);
  spawned[0].emit("message", { data: { type: "error", id: null, message: "fetch 503" } });
  await assert.rejects(l1, /fetch 503/);
  await assert.rejects(l2, /fetch 503/);
  assert.equal(spawned[0].terminated, true);

  const retry = engine.load();
  const loadId = spawned[1].posted[0].msg.loadId;
  spawned[1].emit("message", { data: { type: "ready", device: "wasm", dtype: "q8", loadId } });
  await retry;

  const rgb = new Uint8ClampedArray([1, 2, 3, 4, 5, 6]);
  const d1 = engine.detect({ rgb, width: 2, height: 1, shortEdge: 480 });
  const d2 = engine.detect({ rgb, width: 2, height: 1, shortEdge: 800 });
  const sent = () => spawned[1].posted.filter((x) => x.msg.type === "detect");
  assert.equal(sent().length, 1, "FIFO: only 1 detect in flight");
  assert.equal(sent()[0].msg.shortEdge, 480);
  spawned[1].emit("message", {
    data: { type: "result", id: sent()[0].msg.id, ms: 3024, nanCount: 0, width: 2, height: 1, shortEdge: 480, detections: [{ label: "bed", score: 0.94, box: { xmin: 0, ymin: 0, xmax: 2, ymax: 1 } }] },
  });
  assert.equal((await d1).ms, 3024);
  assert.equal(sent().length, 2);

  engine.dispose("Released");
  await assert.rejects(d2, (err) => err.isDisposed === true && /Released/.test(err.message));
  assert.ok(spawned[1].posted.some((x) => x.msg.type === "dispose"));
  assert.equal(spawned[1].terminated, true);

  const dSpawned = [];
  const depth = new DepthAnythingClient({ workerFactory: () => { const w = createFakeWorker(); dSpawned.push(w); return w; } });
  const dl = depth.load();
  dSpawned[0].emit("message", { data: { type: "ready", device: "wasm", dtype: "q8", loadId: dSpawned[0].posted[0].msg.loadId } });
  await dl;
  const e1 = depth.estimate({ rgb: new Uint8ClampedArray(12), width: 2, height: 2 });
  const eSent = dSpawned[0].posted.filter((x) => x.msg.type === "estimate");
  assert.equal(eSent.length, 1);
  dSpawned[0].emit("message", { data: { type: "result", id: eSent[0].msg.id, width: 2, height: 2, depth: new Uint8Array([200, 180, 50, 40]).buffer, ms: 1200 } });
  const res = await e1;
  assert.equal(res.gray[0], 200);
  depth.dispose("Depth released");
});

test("worker sources and all 5 routes satisfy static design, a11y, NON_LITERAL_STAGE_PATTERNS, and show-code contracts", () => {
  const w = fs.readFileSync(path.join(MODEL_DIR, "worker.js"), "utf8");
  assert.match(w, /import \{ TRANSFORMERS_URL \} from "\.\.\/\.\.\/lib\/webai\.js"/);
  assert.match(w, /pipeline\("object-detection", "Xenova\/yolos-small", \{\s*dtype: "q8",\s*device: "wasm"/);
  for (const s of [/let loadEpoch = 0/, /let disposeEpoch = 0/, /let opQueue = Promise\.resolve\(\)/, /cancelledByEpoch/, /reqDispose !== disposeEpoch/, /validateImageDimensions/, /dispose\?\.\(\)/, /percentage: false/]) assert.match(w, s);

  const dw = fs.readFileSync(path.join(MODEL_DIR, "depth-worker.js"), "utf8");
  assert.match(dw, /import \{ TRANSFORMERS_URL \} from "\.\.\/\.\.\/lib\/webai\.js"/);
  assert.match(dw, /pipeline\("depth-estimation", "onnx-community\/depth-anything-v2-small", \{\s*dtype: "q8",\s*device: "wasm"/);
  for (const s of [/let loadEpoch = 0/, /let disposeEpoch = 0/, /let opQueue = Promise\.resolve\(\)/, /cancelledByEpoch/, /reqDispose !== disposeEpoch/, /validateImageDimensions/, /dispose\?\.\(\)/]) assert.match(dw, s);
  for (const src of [w, dw]) assert.doesNotMatch(src, /@huggingface\/transformers@/, "no local transformers pin override");

  const client = fs.readFileSync(path.join(MODEL_DIR, "yolos.js"), "utf8");
  assert.doesNotMatch(client, /#[0-9a-fA-F]{3,8}\b/, "yolos.js has zero raw hex colours");
  assert.match(client, /err\.isDisposed = true/);
  assert.match(client, /min-inline-size: 44px/);

  const walk = (d) => fs.readdirSync(d, { withFileTypes: true }).flatMap((e) => (e.isDirectory() ? walk(path.join(d, e.name)) : [path.join(d, e.name)]));
  const files = walk(MODEL_DIR);
  assert.deepEqual(files.filter((f) => /\.(png|jpe?g|webp|avif|gif|bmp|wav|mp3|mp4|webm)$/i.test(f)), [], "no unledgered media");
  assert.equal(fs.existsSync(path.join(MODEL_DIR, "acceptance.json")), false);

  for (const f of files) {
    const src = fs.readFileSync(f, "utf8");
    assert.doesNotMatch(src, /@huggingface\/transformers@3\.7\.5[^\s/]/, `Transformers currency trap in ${path.relative(ROOT, f)}`);
    if (/\.(html|js|mjs)$/.test(f)) {
      assert.doesNotMatch(src, /\.innerHTML\b/, `${path.relative(ROOT, f)} uses .innerHTML`);
      assert.doesNotMatch(src, /var\(--(ok|err)\)/, `${path.relative(ROOT, f)} uses non-design-system tokens`);
      for (const re of NON_LITERAL_STAGE_PATTERNS) {
        re.lastIndex = 0;
        assert.doesNotMatch(src, re, `non-literal stage pattern ${re} in ${path.relative(ROOT, f)}`);
      }
    }
  }

  const ladder = ["../", "basics/", "practical/", "wild/", "multi-model/"];
  for (const rel of ROUTES) {
    const html = fs.readFileSync(path.join(MODEL_DIR, rel), "utf8");
    const where = `models/yolos-small/${rel}`;
    const route = rel.replace(/index\.html$/, "");
    assert.ok(html.includes(`rel="canonical" href="https://webai.show/models/yolos-small/${route}"`), `${where} canonical`);
    assert.match(html, /<nav class="crumbs"/, `${where} crumbs`);
    assert.match(html, /<main>/, `${where} main`);
    assert.match(html, /class="ladder-nav"/, `${where} ladder-nav`);
    assert.equal([...html.matchAll(/aria-current="page"/g)].length, 1, `${where} exactly one current ladder rung`);
    for (const l of ladder.slice(1)) assert.ok(html.includes(`${l}"`), `${where} links ${l}`);
    assert.match(html, /createModelLoader\(/, `${where} uses createModelLoader`);
    assert.match(html, /modelId: "Xenova\/yolos-small"/, `${where} literal modelId`);
    assert.match(html, /label: "YOLOS-Small"/, `${where} explicit loader label`);
    assert.match(html, /public\/styles\.css/);
    assert.equal([...html.matchAll(/public\/image-credit\.js/g)].length, 1, `${where} image-credit once`);
    assert.match(html, /<input[^>]+type="file"[^>]+accept="image\/\*"/, `${where} image file input`);
    assert.match(html, /wireImageInput\(/, `${where} wires drop + paste`);
    assert.match(html, /role="status"/, `${where} live status`);
    assert.match(html, /classList\.toggle\("err"/, `${where} surfaces errors on the page`);
    assert.match(html, /isDisposed/, `${where} keeps Release silent`);
    assert.match(html, /onDispose:/);
    assert.match(html, /pagehide/);
    assert.match(html, /injectStyles\(\)/);
    assert.match(html, /onReject: \(msg\) => [\s\S]*?setStatus\(msg, "err"\)/, `${where} surfaces upload errors`);
    for (const m of html.matchAll(/<style>([\s\S]*?)<\/style>/g)) assert.doesNotMatch(m[1], /#[0-9a-fA-F]{3,8}\b/, `${where} raw hex`);
    assert.doesNotMatch(html, /style="[^"]*#[0-9a-fA-F]{3,8}/, `${where} inline raw hex`);

    const panels = [...html.matchAll(/<details class="show-code" data-src="([^"]+)" data-lines="(\d+)-(\d+)" data-label="([^"]+)">\s*<summary>([^<]+)<\/summary>/g)];
    assert.ok(panels.length >= 2, `${where} has show-code panels`);
    assert.equal(panels.length, [...html.matchAll(/class="show-code"/g)].length, `${where} every show-code panel well-formed`);
    for (const [, src, a, b, label, summary] of panels) {
      assert.match(summary, /^Show the code — \S/, `${where} descriptive summary`);
      const lines = fs.readFileSync(path.resolve(path.dirname(path.join(MODEL_DIR, rel)), src), "utf8").split(/\r?\n/);
      const fn = /—\s*(\w+)\(\)/.exec(label)?.[1];
      assert.ok(fn, `${where} label names a function`);
      assert.match(lines[Number(a) - 1], new RegExp(`^(export )?(async )?(function ${fn}\\b|class ${fn}\\b)`), `${where} ${src}:${a} declares ${fn}`);
      assert.equal(lines[Number(b) - 1], "}", `${where} ${src}:${b} closes ${fn}`);
    }
  }

  const index = fs.readFileSync(path.join(MODEL_DIR, "index.html"), "utf8");
  assert.match(index, /createCamGuard\(\)/);
  assert.match(index, /renderBoxButtons\(/);
  assert.match(index, /hustvl\/yolos-small/);
  assert.match(index, /Apache-2\.0/);

  const practical = fs.readFileSync(path.join(MODEL_DIR, "practical/index.html"), "utf8");
  assert.match(practical, /multiple/);
  assert.match(practical, /formatCocoJson\(/);
  assert.match(practical, /formatDetectionsCsv\(/);
  assert.match(practical, /queueEpoch/);
  assert.match(practical, /uploadErrPending/);

  const wild = fs.readFileSync(path.join(MODEL_DIR, "wild/index.html"), "utf8");
  assert.match(wild, /computeQuadraticFit\(/);
  assert.match(wild, /preparePerturbedCanvas\(/);
  assert.match(wild, /hasInputError/);

  const multi = fs.readFileSync(path.join(MODEL_DIR, "multi-model/index.html"), "utf8");
  assert.match(multi, /<div data-model-pack><\/div>/);
  assert.equal([...multi.matchAll(/createModelLoader\(/g)].length, 2);
  assert.equal([...multi.matchAll(/group: false/g)].length, 2);
  assert.match(multi, /createModelPack\(/);
  assert.match(multi, /modelId: "onnx-community\/depth-anything-v2-small"/);
  assert.match(multi, /label: "Depth Anything v2 Small"/);
  assert.ok(multi.indexOf("data-model-pack") < multi.indexOf('id="loader-1"'), "pack bar sits above stage cards");
  assert.match(multi, /activeStage/);
  assert.match(multi, /clearDepthResult\(/);
  assert.match(multi, /<code>255<\/code>/);
  assert.doesNotMatch(multi, /`p25–p75`/);
});

test("conformance.json and _questions.json are schema-valid", () => {
  const conf = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(conf), []);
  assert.equal(conf.id, "yolos-small");
  assert.equal(conf.identity.hfId, "hustvl/yolos-small");
  const q = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "_questions.json"), "utf8"));
  assert.deepEqual(validateCritique(q), []);
  assert.ok(q.guidanceConsulted.length >= 3);
  for (const g of q.followUpGoals) assert.ok(["additive-demo", "targeted-fix"].includes(g.kind));
});
