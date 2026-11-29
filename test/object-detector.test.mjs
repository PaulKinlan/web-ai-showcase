// Comprehensive unit, COCO ontology, filter, IoU drift, OWASP CSV, COCO JSON, WebGL probe,
// ledger provenance, conformance suite, critique, and static-invariant tests for
// models/object-detector/. Browser-free, network-free.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  buildCanvasFilter,
  canonicalCocoLabel,
  clampBox,
  COCO_80_LABELS,
  cocoCategoryId,
  COMBINED_MULTI_MODEL_MB,
  computeCropRect,
  computeIoU,
  DEFAULT_VARIANT_ID,
  detectWebGLSupport,
  escapeCsvCell,
  filterDetections,
  formatCocoJson,
  formatDetectionsCsv,
  getVariant,
  groupForLabel,
  HF_ID,
  LICENSE,
  matchDetections,
  MODEL_VARIANTS,
  normalizeMediaPipeDetections,
  parseCategoryList,
  RUNTIME,
  SAMPLE_PHOTOS,
  SLUG,
  STAGE2_MODEL,
  summarizeBatch,
  summarizeDetections,
  TASK,
  TASKS_VISION_VERSION,
  validateImageDimensions,
  VARIANT_BY_ID,
  WILD_PROBES,
} from "../models/object-detector/object-detector-core.mjs";
import { computeSuiteHash, validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");
const MODEL_DIR = path.join(ROOT, "models/object-detector");

const HTML_ROUTES = [
  "index.html",
  "basics/index.html",
  "practical/index.html",
  "wild/index.html",
  "multi-model/index.html",
];

test("grounded MediaPipe ObjectDetector metadata, 3 verified GCS artifacts & ledgered samples", () => {
  assert.equal(SLUG, "object-detector");
  assert.equal(HF_ID, "mediapipe/object-detector");
  assert.equal(TASK, "object-detection");
  assert.equal(RUNTIME, "mediapipe");
  assert.equal(TASKS_VISION_VERSION, "0.10.18");
  assert.equal(LICENSE, "Apache-2.0");
  assert.equal(DEFAULT_VARIANT_ID, "lite0_int8");
  assert.equal(MODEL_VARIANTS.length, 3);

  assert.equal(VARIANT_BY_ID.lite0_int8.bytes, 4_602_795);
  assert.equal(VARIANT_BY_ID.lite0_int8.sizeMB, 4.6);
  assert.equal(
    VARIANT_BY_ID.lite0_int8.sha256,
    "0720bf247bd76e6594ea28fa9c6f7c5242be774818997dbbeffc4da460c723bb",
  );

  assert.equal(VARIANT_BY_ID.lite2_int8.bytes, 7_515_971);
  assert.equal(VARIANT_BY_ID.lite2_int8.sizeMB, 7.52);
  assert.equal(
    VARIANT_BY_ID.lite2_int8.sha256,
    "b3f50554cb0ea559e90328845f7d9ba4d13c8bff372914d24e06bc8bb72fa896",
  );

  assert.equal(VARIANT_BY_ID.lite0_fp32.bytes, 13_836_895);
  assert.equal(VARIANT_BY_ID.lite0_fp32.sizeMB, 13.84);
  assert.equal(
    VARIANT_BY_ID.lite0_fp32.sha256,
    "40338edf5ec70d43e318b0a716a84d4564cd1802759a7a07170c7e43796dbf58",
  );

  assert.equal(getVariant("unknown").id, "lite0_int8");
  assert.equal(STAGE2_MODEL.slug, "mobilenetv3-small-100-lamb-in1k");
  assert.equal(STAGE2_MODEL.modelId, "onnx-community/mobilenetv3_small_100.lamb_in1k");
  assert.equal(COMBINED_MULTI_MODEL_MB, 14.6);

  assert.equal(COCO_80_LABELS.length, 80);
  assert.equal(canonicalCocoLabel("sofa"), "couch");
  assert.equal(canonicalCocoLabel("tvmonitor"), "tv");
  assert.equal(cocoCategoryId("cat"), 17);
  assert.equal(cocoCategoryId("backpack"), 27);
  assert.equal(groupForLabel("cat"), "animals");
  assert.equal(groupForLabel("backpack"), "accessories");

  const ledger = JSON.parse(
    fs.readFileSync(path.join(ROOT, "image-provenance/ledger.json"), "utf8"),
  );
  for (const s of SAMPLE_PHOTOS) {
    assert.ok(fs.existsSync(path.join(ROOT, s.path)), `${s.path} must exist on disk`);
    const entry = ledger.entries.find((e) => e.paths.includes(s.path));
    assert.ok(entry, `${s.path} must appear in image-provenance/ledger.json`);
    assert.equal(entry.rightsCleared, true, `${s.path} must be rightsCleared`);
    assert.equal(s.creator, entry.provenance.creator, `${s.path} creator must match ledger verbatim`);
    assert.equal(s.license, entry.provenance.license, `${s.path} license must match ledger verbatim`);
  }
});

test("normalization, NaN dropping, clamping, category filtering, and telemetry summary", () => {
  assert.equal(validateImageDimensions(0, 100).ok, false);
  assert.equal(validateImageDimensions(640, 480).ok, true);
  assert.deepEqual(clampBox({ xmin: -10, ymin: 5, xmax: 900, ymax: 500 }, 800, 400), {
    xmin: 0,
    ymin: 5,
    xmax: 800,
    ymax: 400,
  });

  const raw = [
    {
      boundingBox: { originX: 50, originY: 40, width: 200, height: 150 },
      categories: [{ categoryName: "cat", score: 0.64 }],
    },
    {
      boundingBox: { originX: NaN, originY: 10, width: 50, height: 50 },
      categories: [{ categoryName: "dog", score: 0.5 }],
    },
    {
      boundingBox: { originX: 300, originY: 100, width: 120, height: 220 },
      categories: [{ categoryName: "person", score: 0.82 }],
    },
    {
      boundingBox: { originX: 340, originY: 140, width: 60, height: 80 },
      categories: [{ categoryName: "backpack", score: 0.45 }],
    },
  ];
  const { detections, nanCount } = normalizeMediaPipeDetections(raw, 800, 600);
  assert.equal(nanCount, 1);
  assert.equal(detections.length, 3);
  assert.equal(detections[0].label, "person");
  assert.equal(detections[0].rank, 1);
  assert.equal(detections[1].label, "cat");
  assert.equal(detections[2].label, "backpack");

  assert.equal(filterDetections(detections, { scoreThreshold: 0.5 }).length, 2);
  assert.equal(filterDetections(detections, { scoreThreshold: 0.1, maxResults: 2 }).length, 2);
  assert.deepEqual(
    filterDetections(detections, { scoreThreshold: 0.1, allowlist: ["cat", "backpack"] }).map(
      (d) => d.label,
    ),
    ["cat", "backpack"],
  );
  assert.deepEqual(
    filterDetections(detections, { scoreThreshold: 0.1, denylist: ["person"] }).map((d) => d.label),
    ["cat", "backpack"],
  );
  assert.deepEqual(
    filterDetections(detections, { scoreThreshold: 0.1, group: "animals" }).map((d) => d.label),
    ["cat"],
  );

  const parsed = parseCategoryList("Person, cat, cat, unicorns");
  assert.deepEqual(parsed.valid, ["person", "cat"]);
  assert.deepEqual(parsed.unknown, ["unicorns"]);

  const summary = summarizeDetections(detections, 800, 600);
  assert.equal(summary.total, 3);
  assert.equal(summary.uniqueClasses, 3);
  assert.ok(summary.topScore > 0.8);
  assert.equal(
    summary.buckets.small + summary.buckets.medium + summary.buckets.large,
    3,
  );
});

test("IoU matching, crop math, canvas filter builder, OWASP CSV, COCO JSON & batch summary", () => {
  const a = { label: "cat", score: 0.8, xmin: 0, ymin: 0, xmax: 100, ymax: 100 };
  const b = { label: "cat", score: 0.7, xmin: 0, ymin: 0, xmax: 100, ymax: 100 };
  const c = { label: "dog", score: 0.9, xmin: 0, ymin: 0, xmax: 100, ymax: 100 };
  assert.equal(computeIoU(a, b), 1);

  const m = matchDetections([a], [b, c], 0.5);
  assert.equal(m.matchedCount, 1);
  assert.equal(m.missedCount, 0);
  assert.equal(m.extraCount, 1);
  assert.equal(m.recall, 1);
  assert.equal(m.precision, 0.5);
  assert.ok(Math.abs(m.meanConfDelta - -0.1) < 1e-6);

  assert.equal(WILD_PROBES.length, 6);
  assert.equal(buildCanvasFilter({ brightness: 100, contrast: 100, blurPx: 0 }), "none");
  assert.equal(
    buildCanvasFilter({ brightness: 60, contrast: 150, blurPx: 2 }),
    "brightness(60%) contrast(150%) blur(2px)",
  );

  const crop = computeCropRect({ xmin: 10, ymin: 10, xmax: 110, ymax: 110 }, 200, 200, 0.1);
  assert.deepEqual(crop, { x: 0, y: 0, width: 120, height: 120 });

  assert.equal(escapeCsvCell("=cmd|' /C calc'!A0"), "'=cmd|' /C calc'!A0");
  assert.equal(escapeCsvCell("+SUM(A1)"), "'+SUM(A1)");
  assert.equal(escapeCsvCell("-1+2"), "'-1+2");
  assert.equal(escapeCsvCell("@evil"), "'@evil");
  assert.equal(escapeCsvCell('a,"b"'), '"a,""b"""');

  const csv = formatDetectionsCsv([
    {
      image: "=bad.jpg",
      rank: 1,
      label: "cat",
      group: "animals",
      categoryId: 17,
      score: 0.637,
      xmin: 10,
      ymin: 20,
      xmax: 110,
      ymax: 120,
      width: 100,
      height: 100,
      areaRatio: 0.25,
      variant: "lite0_int8",
    },
  ]);
  assert.ok(csv.includes("'=bad.jpg"));
  assert.ok(csv.includes(",cat,animals,17,0.6370,"));

  const coco = JSON.parse(
    formatCocoJson([
      {
        name: "obj-cat.webp",
        width: 800,
        height: 600,
        detections: [
          { label: "cat", categoryId: 17, group: "animals", score: 0.637, xmin: 10, ymin: 20, width: 100, height: 100 },
        ],
      },
    ]),
  );
  assert.equal(coco.images.length, 1);
  assert.equal(coco.annotations.length, 1);
  assert.equal(coco.categories[0].id, 17);
  assert.deepEqual(coco.annotations[0].bbox, [10, 20, 100, 100]);

  const batch = summarizeBatch([
    { status: "done", inferenceMs: 50, detections: [{ label: "cat" }, { label: "person" }] },
    { status: "done", inferenceMs: 70, detections: [{ label: "person" }] },
    { status: "cancelled", detections: [] },
  ]);
  assert.equal(batch.completed, 2);
  assert.equal(batch.cancelled, 1);
  assert.equal(batch.totalDetections, 3);
  assert.equal(batch.meanInferenceMs, 60);
  assert.equal(batch.topClasses[0].label, "person");
  assert.equal(batch.topClasses[0].count, 2);
});

test("honest WebGL capability probe", () => {
  assert.equal(detectWebGLSupport(null).available, false);
  assert.equal(
    detectWebGLSupport(() => ({ getContext: () => null })).available,
    false,
  );
  const ok2 = detectWebGLSupport(() => ({
    getContext: (kind) => (kind === "webgl2" ? {} : null),
  }));
  assert.equal(ok2.available, true);
  assert.equal(ok2.version, "webgl2");

  const ok1 = detectWebGLSupport(() => ({
    getContext: (kind) => (kind === "webgl" ? {} : null),
  }));
  assert.equal(ok1.available, true);
  assert.equal(ok1.version, "webgl");
});

test("static invariants: zero .innerHTML, zero raw hex, zero dashed borders, exact 0.10.18 pin, model pack, conformance & critique", () => {
  const workerSrc = fs.readFileSync(path.join(MODEL_DIR, "worker.js"), "utf8");
  assert.ok(
    workerSrc.includes("https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18"),
    "worker.js must pin exact allowlisted @mediapipe/tasks-vision@0.10.18",
  );
  assert.ok(workerSrc.includes("checkWorkerWebGL"), "worker.js must check WebGL availability honestly");
  assert.ok(!/\.innerHTML\b/.test(workerSrc), "worker.js must not use .innerHTML");

  const clientSrc = fs.readFileSync(path.join(MODEL_DIR, "object-detector-client.js"), "utf8");
  assert.ok(!/\.innerHTML\b/.test(clientSrc), "client must not use .innerHTML");
  assert.ok(!/#[0-9a-fA-F]{3,8}\b/.test(clientSrc), "client must not hardcode raw hex colors");

  const cssSrc = fs.readFileSync(path.join(MODEL_DIR, "object-detector.css"), "utf8");
  assert.ok(cssSrc.includes("[hidden]") && cssSrc.includes("display: none !important"), "must enforce [hidden] { display: none !important }");
  assert.ok(cssSrc.includes("min-block-size: 44px"), "must enforce >=44px tap targets");
  const cssNoComments = cssSrc.replace(/\/\*[\s\S]*?\*\//g, "");
  assert.ok(!/#[0-9a-fA-F]{3,8}\b/.test(cssNoComments), "CSS must use design tokens only (zero raw hex)");
  assert.ok(!/\bdashed\b/i.test(cssNoComments), "CSS must have zero dashed borders");

  for (const rel of HTML_ROUTES) {
    const html = fs.readFileSync(path.join(MODEL_DIR, rel), "utf8");
    assert.ok(!/\.innerHTML\b/.test(html), `${rel} must not use .innerHTML`);
    assert.ok(!/\bdashed\b/i.test(html), `${rel} must not use dashed borders`);
    assert.ok(html.includes('id="content"'), `${rel} must provide <main id="content">`);
    assert.ok(html.includes("createModelLoader"), `${rel} must adopt createModelLoader`);
    assert.ok(html.includes('role="status"'), `${rel} must include accessible status live region`);
    assert.ok(
      !/(?<![\w$-])modelId\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/.test(html),
      `${rel} must pass literal modelId to createModelLoader`,
    );
  }

  const mmHtml = fs.readFileSync(path.join(MODEL_DIR, "multi-model/index.html"), "utf8");
  const packPos = mmHtml.indexOf("<div data-model-pack></div>");
  const cardsPos = mmHtml.indexOf('<div class="stage-cards">');
  assert.ok(packPos > 0 && cardsPos > packPos, "multi-model/ must place <div data-model-pack></div> before .stage-cards");
  assert.ok(mmHtml.includes("tuckIndividual: true"), "multi-model/ must set tuckIndividual: true");

  const suite = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(suite), [], "conformance.json must pass validateSuite");
  assert.equal(suite.suiteHash, computeSuiteHash(suite.assertions), "suiteHash must match assertions");

  const critique = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "_questions.json"), "utf8"));
  assert.deepEqual(validateCritique(critique), [], "_questions.json must pass validateCritique");
});
