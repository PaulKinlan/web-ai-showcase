// Unit, lifecycle, and static-contract tests for models/rtdetr-r50vd/ (Baidu RT-DETR R50vd,
// onnx-community/rtdetr_r50vd, + ViT-B/16 Stage 2). Browser-free and network-free.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  aggregateInventory,
  ARCHITECTURE,
  areaBreakdown,
  assessCropAgreement,
  auditDuplicateOverlaps,
  boxToPercentRect,
  canonicalCocoName,
  clampBox,
  CLASS_GROUPS,
  clientToImageCoords,
  COCO_CATEGORY_IDS,
  COCO_LABELS,
  cocoCategoryId,
  computeBoundedDimensions,
  computeFittedRect,
  computeIou,
  countZone,
  cropRect,
  DEFAULT_THRESHOLD,
  DETECTION_FLOOR,
  detectionInZone,
  DEVICE,
  DTYPE,
  escapeCsvCell,
  evaluateAlertRules,
  filterDetections,
  flattenRgbaToWhiteRgb,
  formatCocoJson,
  formatDetectionsCsv,
  formatDetectionsJson,
  formatInventoryCsv,
  greedyNms,
  groupForLabel,
  hasWord,
  hitTestDetection,
  LICENSE,
  normalizeDetections,
  NUM_QUERIES,
  ONNX_REPO,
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
  ZONE_PRESETS,
  zoneFromPoints,
} from "../models/rtdetr-r50vd/rtdetr-core.mjs";
import { createCamGuard, RtDetrEngine, VitCropClient, wireImageInput } from "../models/rtdetr-r50vd/rtdetr.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");
const MODEL_DIR = path.join(ROOT, "models/rtdetr-r50vd");
const ROUTES = ["index.html", "basics/index.html", "practical/index.html", "wild/index.html", "multi-model/index.html"];

// Exact NON_LITERAL_STAGE_PATTERNS from scripts/check-portfolio-acceptance.mjs
const NON_LITERAL_STAGE_PATTERNS = [
  /\bpipeline\s*\(\s*["'`][^"'`]*["'`]\s*,\s*(?!["'`)\s])/g,
  /(?<![\w$-])modelId\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
  /(?<![\w$-])model\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
  /\bfrom_?pretrained\s*\(\s*(?!["'`)\s])/gi,
];

const det = (label, score, xmin, ymin, xmax, ymax) => ({ label, score, box: { xmin, ymin, xmax, ymax } });

test("grounded model metadata matches the real config.json + ONNX repo", () => {
  assert.equal(UPSTREAM_MODEL, "PekingU/rtdetr_r50vd");
  assert.equal(ONNX_REPO, "onnx-community/rtdetr_r50vd");
  assert.equal(TASK, "object-detection");
  assert.equal(ARCHITECTURE, "RTDetrForObjectDetection");
  assert.equal(LICENSE, "Apache-2.0");
  assert.equal(DEVICE, "wasm");
  assert.equal(DTYPE, "q8");
  assert.equal(SIZE_MB, 45.46);
  assert.equal(NUM_QUERIES, 300);
  assert.equal(STAGE2_REPO, "Xenova/vit-base-patch16-224");
  assert.equal(STAGE2_SIZE_MB, 88.26);
  assert.ok(DETECTION_FLOOR < DEFAULT_THRESHOLD);
  // 80 contiguous labels with RT-DETR's VOC-style spellings; canonical COCO ids are 1..90 with gaps.
  assert.equal(COCO_LABELS.length, 80);
  assert.equal(new Set(COCO_LABELS).size, 80);
  assert.equal(COCO_CATEGORY_IDS.length, 80);
  for (const l of ["sofa", "tvmonitor", "diningtable", "pottedplant", "motorbike", "aeroplane"]) assert.ok(COCO_LABELS.includes(l));
  assert.equal(cocoCategoryId("person"), 1);
  assert.equal(cocoCategoryId("toothbrush"), 90);
  assert.equal(cocoCategoryId("sofa"), 63);
  assert.equal(canonicalCocoName("tvmonitor"), "tv");
  assert.equal(cocoCategoryId("not-a-class"), null);
  // Every label belongs to exactly one COCO supercategory group.
  const grouped = Object.values(CLASS_GROUPS).flat();
  assert.equal(grouped.length, 80);
  assert.deepEqual([...grouped].sort(), [...COCO_LABELS].sort());
  assert.equal(groupForLabel("cat"), "animal");
  assert.equal(groupForLabel("weird"), "other");
});

test("sample manifest references only ledgered media/assets photographs that exist on disk", () => {
  assert.ok(SAMPLE_PHOTOS.length >= 6);
  const ledger = fs.readFileSync(path.join(ROOT, "image-provenance/ledger.json"), "utf8");
  for (const s of SAMPLE_PHOTOS) {
    assert.match(s.path, /^media\/assets\/[a-z-]+\.jpg$/);
    assert.ok(fs.existsSync(path.join(ROOT, s.path)), `${s.path} exists`);
    assert.ok(ledger.includes(`"sourceAsset": "${path.basename(s.path, ".jpg")}"`) || ledger.includes(path.basename(s.path, ".jpg")), `${s.path} is ledgered`);
    assert.ok(s.alt && s.creator && s.license);
    for (const e of s.expect) assert.ok(COCO_LABELS.includes(e), `${e} is a real RT-DETR label`);
  }
});

test("dimension guards, bounded resize and alpha white-flatten", () => {
  assert.equal(validateImageDimensions(0, 0).ok, false);
  assert.equal(validateImageDimensions(NaN, 10).ok, false);
  assert.deepEqual(validateImageDimensions(10.4, 3).ok, true);
  assert.deepEqual(computeBoundedDimensions(2560, 1280, 1280), { width: 1280, height: 640, scale: 0.5 });
  assert.equal(computeBoundedDimensions(100, 50, 1280).scale, 1);
  assert.equal(computeBoundedDimensions(0, 50).width, 0);
  const rgba = new Uint8ClampedArray([255, 0, 0, 255, 0, 0, 0, 0, 0, 0, 255, 128]);
  const rgb = flattenRgbaToWhiteRgb(rgba, 3, 1);
  assert.deepEqual([...rgb.slice(0, 6)], [255, 0, 0, 255, 255, 255]);
  assert.deepEqual([...rgb.slice(6)], [127, 127, 255]);
  assert.throws(() => flattenRgbaToWhiteRgb(rgba, 0, 0), /0×0/);
  assert.throws(() => flattenRgbaToWhiteRgb(new Uint8ClampedArray(4), 2, 2), /too small/);
});

test("clamp, normalize (NaN drop, ids, sort), scale and filter by threshold / class / group", () => {
  const c = clampBox({ xmin: -10, ymin: 5, xmax: 120, ymax: 40 }, 100, 50);
  assert.deepEqual([c.xmin, c.xmax, c.width, c.wasClamped], [0, 100, 100, true]);
  assert.equal(clampBox({ xmin: 30, ymin: 30, xmax: 10, ymax: 10 }, 100, 100).width, 20);

  const raw = [det("chair", 0.54, 10, 10, 50, 60), det("cat", 0.9, 0, 0, 20, 20), { label: "dog", score: NaN, box: {} }, null, det("Sofa", 0.42, -5, 0, 200, 90)];
  const n = normalizeDetections(raw, 100, 80);
  assert.deepEqual(n.map((d) => d.label), ["cat", "chair", "sofa"]);
  assert.deepEqual(n.map((d) => d.id), ["det-0", "det-1", "det-2"]);
  assert.equal(n[2].box.xmax, 100);
  assert.equal(n[2].wasClamped, true);
  assert.equal(n[2].group, "furniture");
  assert.equal(n[2].cocoName, "couch");

  const s = scaleDetections(n, 2);
  assert.equal(s[0].box.xmax, 40);
  assert.equal(s[0].area, 1600);
  assert.notEqual(s[0], n[0]);

  assert.equal(filterDetections(n, { threshold: 0.5 }).length, 2);
  assert.deepEqual(filterDetections(n, { threshold: 0.3, classes: ["sofa"] }).map((d) => d.label), ["sofa"]);
  assert.deepEqual(filterDetections(n, { threshold: 0.3, groups: new Set(["animal"]) }).map((d) => d.label), ["cat"]);
  assert.equal(filterDetections(n, { threshold: 0.3, classes: "all" }).length, 3);
  assert.equal(filterDetections(n, { threshold: 0.3, classes: ["cat"], groups: ["furniture"] }).length, 0);
});

test("NMS-free duplicate-overlap audit separates same-class duplicates from legitimate cross-class overlaps", () => {
  const dets = normalizeDetections([
    det("chair", 0.6, 0, 0, 100, 100),
    det("chair", 0.3, 5, 5, 100, 100), // duplicate query on the same chair
    det("cat", 0.9, 10, 10, 90, 90), // cat sitting inside the chair box: cross-class
    det("chair", 0.5, 300, 0, 400, 100), // a second, distinct chair
  ], 500, 200);
  assert.ok(computeIou(dets[0].box, dets[0].box) > 0.999);
  assert.equal(computeIou({ xmin: 0, ymin: 0, xmax: 1, ymax: 1 }, { xmin: 2, ymin: 2, xmax: 3, ymax: 3 }), 0);
  const audit = auditDuplicateOverlaps(dets, { iouThresh: 0.5 });
  assert.equal(audit.sameClassPairs, 1);
  assert.equal(audit.crossClassPairs, 2);
  assert.equal(audit.nmsWouldRemove, 1);
  assert.equal(audit.nmsSuppressed[0].det.score, 0.3);
  assert.ok(audit.maxSameClassIou > 0.9);
  const nms = greedyNms(dets, 0.5);
  assert.equal(nms.kept.length, 3);
  // A clean one-box-per-object frame needs no suppression at all.
  assert.equal(auditDuplicateOverlaps([dets[0], dets[3]]).nmsWouldRemove, 0);
});

test("threshold sweep 0.15 → 0.85, COCO size buckets, and per-class summaries", () => {
  const dets = normalizeDetections([
    det("cup", 0.2, 0, 0, 20, 20), // small (400 px²)
    det("chair", 0.5, 0, 0, 60, 60), // medium (3600)
    det("bed", 0.9, 0, 0, 200, 200), // large
    det("chair", 0.7, 100, 100, 150, 160),
  ], 500, 500);
  const sweep = thresholdSweep(dets, { from: 0.15, to: 0.85, step: 0.1 });
  assert.deepEqual(sweep.map((r) => r.threshold), [0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85]);
  assert.deepEqual(sweep.map((r) => r.count), [4, 3, 3, 3, 2, 2, 1, 1]);
  assert.equal(sweep[0].classes, 3);
  assert.equal(sizeBucket(32 * 32 - 1), "small");
  assert.equal(sizeBucket(32 * 32), "medium");
  assert.equal(sizeBucket(96 * 96), "large");
  const br = areaBreakdown(dets, 500, 500);
  assert.deepEqual([br.small.count, br.medium.count, br.large.count], [1, 2, 1]);
  assert.ok(br.large.meanScore > br.small.meanScore);
  const counts = summarizeClassCounts(dets);
  assert.equal(counts[0].label, "chair");
  assert.equal(counts[0].count, 2);
  assert.equal(counts[0].maxScore, 0.7);
});

test("fitted-rect mapping, hit-testing, overlay percentages and crop rects", () => {
  const fit = computeFittedRect(200, 100, 400, 400); // letterboxed vertically
  assert.deepEqual(fit, { left: 0, top: 100, width: 400, height: 200, scale: 2 });
  const rect = { left: 10, top: 20, width: 400, height: 400 };
  assert.deepEqual(clientToImageCoords(rect, 200, 100, 10 + 200, 20 + 100 + 100), { x: 100, y: 50, inside: true });
  assert.equal(clientToImageCoords(rect, 200, 100, 15, 25).inside, false);
  assert.equal(computeFittedRect(0, 1, 1, 1).scale, 0);

  const dets = normalizeDetections([det("sofa", 0.5, 0, 0, 100, 100), det("cat", 0.4, 20, 20, 40, 40)], 100, 100);
  assert.equal(hitTestDetection(30, 30, dets).label, "cat"); // smallest containing box wins
  assert.equal(hitTestDetection(80, 80, dets).label, "sofa");
  assert.equal(hitTestDetection(500, 500, dets), null);

  const p = boxToPercentRect({ xmin: 10, ymin: 20, xmax: 30, ymax: 60 }, 100, 200);
  assert.deepEqual(p, { left: 10, top: 10, width: 20, height: 20, cx: 20, cy: 20 });
  const cr = cropRect({ xmin: 10, ymin: 10, xmax: 60, ymax: 60 }, 100, 100, 0.1);
  assert.deepEqual(cr, { x: 5, y: 5, width: 60, height: 60 });
  assert.deepEqual(cropRect({ xmin: 0, ymin: 0, xmax: 100, ymax: 100 }, 100, 100, 0.5), { x: 0, y: 0, width: 100, height: 100 });
});

test("spatial zones (centre / overlap), drag-normalised zones, and alert rules", () => {
  assert.equal(ZONE_PRESETS.length >= 4, true);
  assert.deepEqual(zoneFromPoints({ x: 0.8, y: 0.9 }, { x: 0.2, y: 0.1 }), { x1: 0.2, y1: 0.1, x2: 0.8, y2: 0.9 });
  assert.equal(zoneFromPoints({ x: 0.5, y: 0.5 }, { x: 0.505, y: 0.9 }), null);
  const zone = { x1: 0, y1: 0, x2: 0.5, y2: 1 };
  const dets = normalizeDetections([
    det("person", 0.8, 10, 10, 40, 90), // centre x 25 → inside
    det("person", 0.7, 45, 10, 95, 90), // centre x 70, overlap 10% → outside
    det("chair", 0.6, 30, 50, 70, 90), // centre x 50 → inside (edge), overlap 50%
  ], 100, 100);
  assert.equal(detectionInZone(dets.find((d) => d.score === 0.7), zone, 100, 100), false);
  assert.equal(detectionInZone(dets.find((d) => d.score === 0.6), zone, 100, 100, { mode: "overlap", minOverlap: 0.3 }), true);
  const tally = countZone(dets, zone, 100, 100);
  assert.equal(tally.insideCount, 2);
  assert.deepEqual(tally.byClass, { person: 1, chair: 1 });
  const res = evaluateAlertRules(tally, [
    { label: "person", op: ">=", count: 1 },
    { label: "chair", op: "==", count: 2 },
    { label: "dog", op: "<", count: 1 },
    { label: "unicorn", op: ">=", count: 1 },
  ]);
  assert.deepEqual(res.map((r) => r.fired), [true, false, true, false]);
  assert.equal(res[3].valid, false);
  assert.equal(res[1].observed, 1);
});

test("batch queue stats + inventory checklist aggregation", () => {
  const items = [
    { name: "a.jpg", status: "done", ms: 2000, width: 100, height: 100, detections: normalizeDetections([det("cup", 0.6, 0, 0, 10, 10), det("cup", 0.2, 20, 20, 30, 30), det("chair", 0.5, 0, 0, 50, 50)], 100, 100) },
    { name: "b.jpg", status: "done", ms: 1000, width: 100, height: 100, detections: normalizeDetections([det("cup", 0.9, 0, 0, 10, 10)], 100, 100) },
    { name: "c.jpg", status: "error", error: "decode" },
    { name: "d.jpg", status: "queued" },
    { name: "e.jpg", status: "running" },
  ];
  const q = summarizeQueue(items);
  assert.deepEqual([q.total, q.done, q.error, q.queued, q.running, q.pending, q.finished, q.meanMs], [5, 2, 1, 1, 1, 2, 3, 1500]);
  assert.equal(q.progress, 0.6);
  const inv = aggregateInventory(items, { threshold: 0.4, targets: ["cup", "chair", "laptop", "unicorn"] });
  assert.deepEqual(inv.classes.map((c) => [c.label, c.count, c.images]), [["cup", 2, 2], ["chair", 1, 1]]);
  assert.equal(inv.totalObjects, 3);
  assert.deepEqual(inv.checklist.map((c) => [c.label, c.found, c.total]), [["cup", true, 2], ["chair", true, 1], ["laptop", false, 0], ["unicorn", false, 0]]);
  assert.equal(inv.checklist[3].valid, false);
  assert.equal(inv.perImage.length, 2);
  assert.equal(aggregateInventory(items, { threshold: 0.1 }).totalObjects, 4);
});

test("Stage 2 COCO ↔ ImageNet agreement is whole-word and honest about person", () => {
  assert.equal(hasWord("tabby, tabby cat", "cat"), true);
  assert.equal(hasWord("cardigan", "car"), false);
  assert.equal(hasWord("red fox", "ox"), false);
  assert.equal(hasWord("sports car, sport car", "sports car"), true);
  assert.equal(assessCropAgreement("cat", [{ label: "tabby, tabby cat", index: 281, score: 0.6 }]).status, "consistent");
  assert.equal(assessCropAgreement("dog", [{ label: "tennis ball", index: 852 }, { label: "golden retriever", index: 207 }]).status, "partial");
  assert.equal(assessCropAgreement("car", [{ label: "cardigan", index: 474 }]).status, "divergent");
  assert.equal(assessCropAgreement("person", [{ label: "jersey", index: 610 }]).status, "no-imagenet-class");
  assert.equal(assessCropAgreement("toothbrush", []).status, "unmapped");
  assert.equal(assessCropAgreement("pizza", [{ label: "pizza, pizza pie", index: 963 }]).status, "consistent");
});

test("formula-safe RFC 4180 CSV, JSON, inventory CSV and canonical COCO JSON exporters", () => {
  assert.equal(escapeCsvCell("=HYPERLINK(1)"), "'=HYPERLINK(1)");
  assert.equal(escapeCsvCell("  +cmd"), "'  +cmd");
  assert.equal(escapeCsvCell("-2"), "'-2");
  assert.equal(escapeCsvCell("@x"), "'@x");
  assert.equal(escapeCsvCell('a "b", c'), '"a ""b"", c"');
  assert.equal(escapeCsvCell("plain"), "plain");
  const dets = normalizeDetections([det("tvmonitor", 0.75, -2, 0, 50, 40)], 100, 80);
  const csv = formatDetectionsCsv(dets, { name: "=evil.jpg", width: 100, height: 80 }).split("\r\n");
  assert.equal(csv[0], "image,index,label,coco_name,coco_category_id,group,score,xmin,ymin,xmax,ymax,width,height,area_pct");
  assert.equal(csv[1], "'=evil.jpg,1,tvmonitor,tv,72,electronic,0.7500,0,0,50,40,50,40,25.00");
  const batchCsv = formatDetectionsCsv([{ name: "a.jpg", width: 100, height: 80, detections: dets }, { name: "b.jpg", width: 10, height: 10, detections: [] }]);
  assert.equal(batchCsv.split("\r\n").length, 2);

  const coco = JSON.parse(formatCocoJson([{ name: "a.jpg", width: 100, height: 80, detections: dets }], { threshold: 0.4, generatedAt: "2026-01-01T00:00:00Z" }));
  assert.equal(coco.info.model, "onnx-community/rtdetr_r50vd");
  assert.equal(coco.info.threshold, 0.4);
  assert.deepEqual(coco.images[0], { id: 1, file_name: "a.jpg", width: 100, height: 80 });
  assert.deepEqual(coco.annotations[0].bbox, [0, 0, 50, 40]);
  assert.equal(coco.annotations[0].category_id, 72);
  assert.deepEqual(coco.categories[0], { id: 72, name: "tv", model_label: "tvmonitor", supercategory: "electronic" });

  const json = JSON.parse(formatDetectionsJson(dets, { name: "x.png", width: 100, height: 80, threshold: 0.5, generatedAt: "t" }));
  assert.equal(json.model, "onnx-community/rtdetr_r50vd");
  assert.equal(json.images[0].detections[0].coco_name, "tv");

  const inv = formatInventoryCsv({ classes: [{ label: "-cup", group: "kitchen", count: 2, images: 1, maxScore: 0.5 }] });
  assert.equal(inv.split("\r\n")[1], "'-cup,'-cup,kitchen,2,1,0.5000");
});

test("createCamGuard aborts a pending getUserMedia, catches play() failures and cleans up on pagehide", async () => {
  const stopped = [];
  const makeStream = (id) => ({ getTracks: () => [{ stop: () => stopped.push(id) }] });
  let resolveGum;
  const handlers = {};
  const win = {
    addEventListener: (t, fn) => { handlers[t] = fn; },
    removeEventListener: (t) => { delete handlers[t]; },
  };
  const guard = createCamGuard({ getUserMedia: () => new Promise((r) => { resolveGum = r; }), win });
  const video = { srcObject: null, play: async () => {}, pause() {} };
  const p = guard.start(video);
  guard.stop(); // user cancels while the permission prompt is open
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
  await assert.rejects(failing.start({ srcObject: null, play: async () => { throw new Error("NotAllowedError: play blocked"); }, pause() {} }), /play blocked/);
  assert.ok(stopped.includes("s3"));
  assert.equal(failing.isActive, false);
  failing.destroy();

  await assert.rejects(createCamGuard({ getUserMedia: null, win }).start(null), /unavailable/);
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

test("wireImageInput: drop prevents default but keeps bubbling (media-input-enhance overlay), rejects non-images visibly, paste filters silently", () => {
  const input = fakeTarget({ files: [], value: "x", disabled: false });
  const dropZone = fakeTarget();
  const doc = fakeTarget();
  const got = [];
  const rejected = [];
  let locked = false;
  const unwire = wireImageInput({ input, dropZone, doc, onFiles: (f, how) => got.push([f.map((x) => x.name), how]), onReject: (m) => rejected.push(m), isLocked: () => locked });
  const img = { name: "a.jpg", type: "image/jpeg" };
  const txt = { name: "notes.txt", type: "text/plain" };

  const drop = dropZone.fire("drop", fakeEvent({ dataTransfer: { files: [img] } }));
  assert.equal(drop.defaultPrevented, true);
  assert.equal(drop.propagationStopped, false, "drop must bubble to window so the full-page overlay dismisses");
  assert.deepEqual(got.at(-1), [["a.jpg"], "drop"]);

  dropZone.fire("drop", fakeEvent({ dataTransfer: { files: [txt] } }));
  assert.match(rejected.at(-1), /notes\.txt.*text\/plain/);

  input.files = [txt];
  input.fire("change", {});
  assert.equal(rejected.length, 2);
  assert.equal(input.value, "", "input is reset after each pick");

  const paste = doc.fire("paste", fakeEvent({ target: null, clipboardData: { items: [{ kind: "string", type: "text/plain" }] } }));
  assert.equal(rejected.length, 2, "paste of non-image is silent");
  assert.equal(paste.defaultPrevented, false);
  const paste2 = doc.fire("paste", fakeEvent({ target: null, clipboardData: { items: [{ kind: "file", type: "image/png", getAsFile: () => ({ name: "p.png", type: "image/png" }) }] } }));
  assert.equal(paste2.defaultPrevented, true);
  assert.deepEqual(got.at(-1), [["p.png"], "paste"]);

  locked = true;
  dropZone.fire("drop", fakeEvent({ dataTransfer: { files: [img] } }));
  assert.equal(got.length, 2, "locked while a run is in flight");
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

test("RtDetrEngine: coalesced load, load-error teardown + Retry, FIFO detect with buffer copy, stale ids, epoch-safe dispose", async () => {
  const spawned = [];
  const engine = new RtDetrEngine({ workerFactory: () => { const w = createFakeWorker(); spawned.push(w); return w; } });
  await assert.rejects(engine.detect({ rgb: new Uint8ClampedArray(3), width: 1, height: 1 }), /not initialised/);

  const l1 = engine.load();
  const l2 = engine.load();
  assert.equal(spawned.length, 1);
  assert.equal(spawned[0].posted.filter((x) => x.msg.type === "load").length, 1);
  spawned[0].emit("message", { data: { type: "error", id: null, message: "fetch 503" } });
  await assert.rejects(l1, /fetch 503/);
  await assert.rejects(l2, /fetch 503/);
  assert.equal(spawned[0].terminated, true);
  assert.equal(engine.worker, null);

  // Retry spawns a clean worker; a stale ready (old loadId) is ignored.
  const retry = engine.load();
  assert.equal(spawned.length, 2);
  const loadId = spawned[1].posted[0].msg.loadId;
  spawned[1].emit("message", { data: { type: "ready", loadId: loadId - 1 } });
  assert.equal(engine.ready, false);
  spawned[1].emit("message", { data: { type: "ready", device: "wasm", dtype: "q8", loadId } });
  assert.deepEqual(await retry, { device: "wasm", dtype: "q8" });

  const rgb = new Uint8ClampedArray([1, 2, 3, 4, 5, 6]);
  await assert.rejects(engine.detect({ rgb, width: 0, height: 0 }), /0×0/);
  const d1 = engine.detect({ rgb, width: 2, height: 1, threshold: 0.15 });
  const d2 = engine.detect({ rgb, width: 2, height: 1 });
  const sent = () => spawned[1].posted.filter((x) => x.msg.type === "detect");
  assert.equal(sent().length, 1, "strict FIFO: one detect in flight");
  assert.notEqual(sent()[0].msg.rgb.buffer, rgb.buffer, "caller buffer is copied before transfer");
  assert.deepEqual(sent()[0].transfer, [sent()[0].msg.rgb.buffer]);
  spawned[1].emit("message", { data: { type: "result", id: 9999, detections: [] } }); // stale id ignored
  assert.equal(sent().length, 1);
  spawned[1].emit("message", {
    data: { type: "result", id: sent()[0].msg.id, ms: 2065, nanCount: 0, width: 2, height: 1, detections: [{ label: "bed", score: 0.936, box: { xmin: -1, ymin: 0, xmax: 3, ymax: 1 } }] },
  });
  const r1 = await d1;
  assert.equal(r1.detections[0].label, "bed");
  assert.equal(r1.detections[0].box.xmin, 0, "boxes clamped to the analysed frame");
  assert.equal(r1.ms, 2065);
  assert.equal(sent().length, 2, "queue pumps the next request");

  // Per-request worker error rejects only that request.
  spawned[1].emit("message", { data: { type: "error", id: sent()[1].msg.id, message: "bad image" } });
  await assert.rejects(d2, /bad image/);
  assert.equal(engine.ready, true);

  // Release: everything rejects with isDisposed, worker gets dispose + terminate.
  const d3 = engine.detect({ rgb, width: 2, height: 1 });
  engine.dispose("Released");
  await assert.rejects(d3, (err) => err.isDisposed === true && /Released/.test(err.message));
  assert.ok(spawned[1].posted.some((x) => x.msg.type === "dispose"));
  assert.equal(spawned[1].terminated, true);

  // Crash after release → next load spawns worker #3; a worker error event tears it down.
  const l3 = engine.load();
  spawned[2].emit("error", { message: "boom", preventDefault() {} });
  await assert.rejects(l3, /boom/);
  assert.equal(engine.worker, null);
  const l4 = engine.load();
  spawned[3].emit("messageerror", {});
  await assert.rejects(l4, /unreadable/);
});

test("VitCropClient serialises crop classification and disposes independently", async () => {
  const spawned = [];
  const vit = new VitCropClient({ workerFactory: () => { const w = createFakeWorker(); spawned.push(w); return w; } });
  const lp = vit.load();
  spawned[0].emit("message", { data: { type: "ready", device: "wasm", dtype: "q8", loadId: spawned[0].posted[0].msg.loadId } });
  await lp;
  const c1 = vit.classify({ rgb: new Uint8ClampedArray(12), width: 2, height: 2, topK: 5 });
  const c2 = vit.classify({ rgb: new Uint8ClampedArray(12), width: 2, height: 2 });
  const sent = spawned[0].posted.filter((x) => x.msg.type === "classify");
  assert.equal(sent.length, 1);
  assert.equal(sent[0].msg.topK, 5);
  spawned[0].emit("message", { data: { type: "result", id: sent[0].msg.id, ms: 410, top: [{ label: "tabby, tabby cat", score: 0.6, index: 281 }] } });
  assert.equal((await c1).top[0].index, 281);
  vit.dispose("Stage 2 released");
  await assert.rejects(c2, (e) => e.isDisposed && /Stage 2 released/.test(e.message));
  await assert.rejects(vit.classify({ rgb: null, width: 2, height: 2 }), /No crop|not initialised/);
});

test("worker sources: shared runtime, literal repo ids, q8 WASM, epochs, FIFO, 0×0 guard", () => {
  const w = fs.readFileSync(path.join(MODEL_DIR, "worker.js"), "utf8");
  assert.match(w, /import \{ TRANSFORMERS_URL \} from "\.\.\/\.\.\/lib\/webai\.js"/);
  assert.match(w, /pipeline\("object-detection", "onnx-community\/rtdetr_r50vd", \{\s*dtype: "q8",\s*device: "wasm"/);
  for (const s of [/let loadEpoch = 0/, /let disposeEpoch = 0/, /let opQueue = Promise\.resolve\(\)/, /cancelledByEpoch/, /validateImageDimensions/, /dispose\?\.\(\)/, /percentage: false/]) assert.match(w, s);
  const v = fs.readFileSync(path.join(MODEL_DIR, "vit-worker.js"), "utf8");
  assert.match(v, /pipeline\("image-classification", "Xenova\/vit-base-patch16-224", \{\s*dtype: "q8",\s*device: "wasm"/);
  for (const s of [/let loadEpoch = 0/, /let disposeEpoch = 0/, /let opQueue = Promise\.resolve\(\)/, /label2id/]) assert.match(v, s);
  for (const src of [w, v]) assert.doesNotMatch(src, /@huggingface\/transformers@/, "no local version pin");
  const client = fs.readFileSync(path.join(MODEL_DIR, "rtdetr.js"), "utf8");
  assert.doesNotMatch(client, /#[0-9a-fA-F]{3,8}\b/, "rtdetr.js has zero raw hex colours");
  assert.match(client, /err\.isDisposed = true/);
  assert.match(client, /min-inline-size: 44px/);
});

test("all 5 routes satisfy static page contracts", () => {
  const walk = (d) => fs.readdirSync(d, { withFileTypes: true }).flatMap((e) => (e.isDirectory() ? walk(path.join(d, e.name)) : [path.join(d, e.name)]));
  const files = walk(MODEL_DIR);
  assert.deepEqual(files.filter((f) => /\.(png|jpe?g|webp|avif|gif|bmp|wav|mp3|mp4|webm)$/i.test(f)), [], "no new unledgered media");
  assert.equal(fs.existsSync(path.join(MODEL_DIR, "acceptance.json")), false);

  for (const f of files) {
    const src = fs.readFileSync(f, "utf8");
    assert.doesNotMatch(src, /@huggingface\/transformers@3\.7\.5[^\s/]/, `Stage-9 currency trap in ${path.relative(ROOT, f)}`);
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
    const where = `models/rtdetr-r50vd/${rel}`;
    const route = rel.replace(/index\.html$/, "");
    assert.ok(html.includes(`rel="canonical" href="https://webai.show/models/rtdetr-r50vd/${route}"`), `${where} canonical`);
    assert.match(html, /<nav class="crumbs"/, `${where} crumbs`);
    assert.match(html, /<main>/, `${where} main`);
    assert.match(html, /class="ladder-nav"/, `${where} ladder-nav`);
    assert.equal([...html.matchAll(/aria-current="page"/g)].length, 1, `${where} exactly one current ladder rung`);
    for (const l of ladder.slice(1)) assert.ok(html.includes(`${l}"`), `${where} links ${l}`);
    assert.match(html, /createModelLoader\(/, `${where} uses createModelLoader`);
    assert.match(html, /modelId: "onnx-community\/rtdetr_r50vd"/, `${where} literal modelId`);
    assert.match(html, /label: "RT-DETR R50vd"/, `${where} explicit loader label`);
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
    for (const m of html.matchAll(/<style>([\s\S]*?)<\/style>/g)) assert.doesNotMatch(m[1], /#[0-9a-fA-F]{3,8}\b/, `${where} raw hex`);
    assert.doesNotMatch(html, /style="[^"]*#[0-9a-fA-F]{3,8}/, `${where} inline raw hex`);
    // Show-the-code panels: descriptive summary + data-lines spanning a real declaration → closing brace.
    const panels = [...html.matchAll(/<details class="show-code" data-src="([^"]+)" data-lines="(\d+)-(\d+)" data-label="([^"]+)">\s*<summary>([^<]+)<\/summary>/g)];
    assert.ok(panels.length >= 1, `${where} has show-code panels`);
    assert.equal(panels.length, [...html.matchAll(/class="show-code"/g)].length, `${where} every show-code panel is well-formed`);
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
  assert.match(index, /PekingU\/rtdetr_r50vd/);
  assert.match(index, /Apache-2\.0/);
  const wild = fs.readFileSync(path.join(MODEL_DIR, "wild/index.html"), "utf8");
  assert.match(wild, /let camInFlight = null/);
  assert.match(wild, /if \(camInFlight\) await camInFlight\.catch/);
  assert.match(wild, /createCamGuard\(\)/);
  assert.match(wild, /evaluateAlertRules\(/);
  // Review fixes: stale still runs never lock the UI; aborted/stale camera starts release the device.
  assert.match(wild, /if \(my !== imgSeq\) return; \/\/ stale call must never lock the UI\s*\n\s*stillBusy = true;/);
  assert.match(wild, /await stopLive\([^)]*\);\s*\n\s*if \(my !== imgSeq\) \{\s*\n\s*if \(url\) URL\.revokeObjectURL\(url\);/);
  assert.match(wild, /if \(res\.aborted\) \{\s*\n\s*video\.hidden = true;/);
  assert.equal([...wild.matchAll(/cam\.stop\(\); \/\/ abort any pending camera permission prompt/g)].length, 2);
  for (const rel of ROUTES) assert.match(fs.readFileSync(path.join(MODEL_DIR, rel), "utf8"), /onReject: \(msg\) => setStatus\(msg, "err"\)/, `${rel} surfaces rejected uploads`);
  const basics = fs.readFileSync(path.join(MODEL_DIR, "basics/index.html"), "utf8");
  assert.match(basics, /thresholdSweep\(/);
  assert.match(basics, /auditDuplicateOverlaps\(/);
  assert.match(basics, /areaBreakdown\(/);
  assert.match(basics, /if \(!last\) \{\s*\n\s*for \(const id of \["a-total", "a-same", "a-cross", "a-nms", "a-max"\]\)/, "overlap audit resets while no result");
  const practicalSrc = fs.readFileSync(path.join(MODEL_DIR, "practical/index.html"), "utf8");
  assert.match(practicalSrc, /if \(failed\) setStatus\(/, "decode failures stay visible");
  const practical = fs.readFileSync(path.join(MODEL_DIR, "practical/index.html"), "utf8");
  assert.match(practical, /multiple/);
  assert.match(practical, /formatCocoJson\(/);
  assert.match(practical, /formatDetectionsCsv\(/);
  const multi = fs.readFileSync(path.join(MODEL_DIR, "multi-model/index.html"), "utf8");
  assert.match(multi, /<div data-model-pack><\/div>/);
  assert.equal([...multi.matchAll(/createModelLoader\(/g)].length, 2);
  assert.match(multi, /modelId: "Xenova\/vit-base-patch16-224"/);
  assert.match(multi, /label: "ViT-B\/16 ImageNet"/);
  assert.ok(multi.indexOf("data-model-pack") < multi.indexOf('id="loader-1"'), "pack bar sits above the stage cards");
});

test("conformance.json and _questions.json are schema-valid", () => {
  const conf = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(conf), []);
  assert.equal(conf.id, "rtdetr-r50vd");
  assert.equal(conf.identity.hfId, "PekingU/rtdetr_r50vd");
  const q = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "_questions.json"), "utf8"));
  assert.deepEqual(validateCritique(q), []);
  assert.ok(q.guidanceConsulted.length >= 3);
  for (const g of q.followUpGoals) assert.ok(["additive-demo", "targeted-fix"].includes(g.kind));
});
