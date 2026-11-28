// Comprehensive unit, lifecycle, and static-invariant tests for the
// models/bird-species-classification/ 5-route ladder (Overview + Basics + Practical + Wild + Multi-model).
// Browser-free, network-free.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  ARCHITECTURE,
  bboxToCropRect,
  BIRD_SAMPLES,
  clampCropRect,
  CLASS_COUNT,
  classifyAmbiguityVerdict,
  compareFullVsCrop,
  computeBoxIou,
  computeConfidenceMetrics,
  CONTROL_SAMPLES,
  dedupeOverlappingBoxes,
  DEFAULT_BIRD_THRESHOLD,
  DEFAULT_CONFIDENCE_FLOOR,
  DEFAULT_TOP_K,
  DETECTOR_DEVICE,
  DETECTOR_DTYPE,
  DETECTOR_FLOOR,
  DETECTOR_LICENSE,
  DETECTOR_MODEL_ID,
  DETECTOR_SIZE_MB,
  DETECTOR_TASK,
  DETECTOR_UPSTREAM,
  DEVICE,
  DTYPE,
  escapeCsvCell,
  filterBirdDetections,
  filterTopK,
  formatDarwinCoreJson,
  formatPipelineCsv,
  formatPipelineJson,
  formatSightingsCsv,
  inferSpeciesProfile,
  LICENSE,
  MAX_TOP_K,
  MIN_TOP_K,
  MODEL_ID,
  normalizePredictions,
  normalizedCropToPixels,
  prettySpeciesName,
  sampleRelativeUrl,
  SIZE_MB,
  summarizeChecklist,
  TASK,
} from "../models/bird-species-classification/birds-core.mjs";

import {
  BIRD_CSS,
  BirdEngine,
  extractCropDataUrl,
  loadImageElement,
  loadUploadedImage,
  prettyLabel,
  RfDetrBirdClient,
} from "../models/bird-species-classification/birds.js";

import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");

test("model metadata and curated bird + control sample catalog align with image-provenance/ledger.json", () => {
  assert.equal(MODEL_ID, "dennisjooo/Birds-Classifier-EfficientNetB2");
  assert.equal(TASK, "image-classification");
  assert.equal(ARCHITECTURE, "EfficientNet-B2");
  assert.equal(CLASS_COUNT, 525);
  assert.equal(DEVICE, "wasm");
  assert.equal(DTYPE, "fp32");
  assert.equal(SIZE_MB, 34);
  assert.equal(LICENSE, "Apache-2.0");

  assert.equal(DETECTOR_MODEL_ID, "onnx-community/rfdetr_nano-ONNX");
  assert.equal(DETECTOR_UPSTREAM, "roboflow/rf-detr");
  assert.equal(DETECTOR_TASK, "object-detection");
  assert.equal(DETECTOR_DEVICE, "wasm");
  assert.equal(DETECTOR_DTYPE, "q8");
  assert.equal(DETECTOR_SIZE_MB, 28.8);
  assert.equal(DETECTOR_LICENSE, "Apache-2.0");
  assert.equal(DETECTOR_FLOOR, 0.15);
  assert.equal(DEFAULT_BIRD_THRESHOLD, 0.4);
  assert.equal(MIN_TOP_K, 3);
  assert.equal(DEFAULT_TOP_K, 5);
  assert.equal(MAX_TOP_K, 10);

  assert.equal(BIRD_SAMPLES.length, 4);
  assert.ok(CONTROL_SAMPLES.length >= 1);

  const ledger = JSON.parse(fs.readFileSync(path.join(ROOT, "image-provenance/ledger.json"), "utf8"));
  for (const s of [...BIRD_SAMPLES, ...CONTROL_SAMPLES]) {
    assert.ok(fs.existsSync(path.join(ROOT, s.repoPath)), `missing sample asset on disk: ${s.repoPath}`);
    assert.ok(
      ledger.entries.some((e) => e.paths.includes(s.repoPath) && e.provenance?.kind === "licensed"),
      `${s.repoPath} must map to a licensed entry in image-provenance/ledger.json`,
    );
  }

  for (const s of BIRD_SAMPLES) {
    assert.equal(s.crops.length, 4, `${s.id} defines 4 anatomical crop presets`);
    assert.equal(sampleRelativeUrl(s, 0), s.file);
    assert.equal(sampleRelativeUrl(s, 1), `../${s.file}`);
  }
  assert.equal(sampleRelativeUrl(CONTROL_SAMPLES[0], 1), "../../../media/assets/dog-outdoor.jpg");
});

test("prettySpeciesName, normalizePredictions, filterTopK, computeConfidenceMetrics, classifyAmbiguityVerdict, and inferSpeciesProfile work accurately", () => {
  assert.equal(prettySpeciesName("AMERICAN FLAMINGO"), "American Flamingo");
  assert.equal(prettySpeciesName("RED-TAILED HAWK"), "Red-Tailed Hawk");
  assert.equal(prettyLabel("ATLANTIC PUFFIN"), "Atlantic Puffin");
  assert.equal(prettySpeciesName(""), "Unknown Species");

  // Deduplication, clamping, descending sort
  const raw = [
    { label: "GREATER FLAMINGO", score: 0.12 },
    { label: "AMERICAN FLAMINGO", score: 0.82 },
    { label: "AMERICAN FLAMINGO", score: 0.5 },
    { label: "CHILEAN FLAMINGO", score: 0.04 },
    { label: "ROSEATE SPOONBILL", score: 0.01 },
    { label: "SCARLET IBIS", score: NaN },
  ];
  const norm = normalizePredictions(raw, { topK: 5 });
  assert.equal(norm.length, 5);
  assert.equal(norm[0].label, "AMERICAN FLAMINGO");
  assert.equal(norm[0].score, 0.82);
  assert.equal(norm[0].rank, 1);
  assert.equal(norm[4].score, 0);

  // Live Top-K and confidence floor filtering
  const filtered = filterTopK(norm, { topK: 3, minConfidence: 0.1 });
  assert.equal(filtered.visible.length, 3);
  assert.equal(filtered.passingCount, 2);
  assert.equal(filtered.belowFloorCount, 1);
  assert.ok(Math.abs(filtered.residualMass - (1 - 0.98)) < 1e-9);

  // Certain distribution: top1 = 1.0 -> ~0 bits entropy, Confident ID
  const certain = computeConfidenceMetrics([{ label: "BALD EAGLE", score: 1.0 }]);
  assert.ok(certain.entropyBits < 1e-6);
  assert.equal(certain.margin, 1.0);
  assert.ok(Math.abs(certain.effectiveSpecies - 1) < 1e-6);
  assert.equal(classifyAmbiguityVerdict([{ label: "BALD EAGLE", score: 1.0 }]).label, "Confident ID");

  // 50/50 lookalike split -> 1.0 bit entropy, 0 margin, Close Lookalike
  const split = [
    { label: "BALD EAGLE", score: 0.5 },
    { label: "GOLDEN EAGLE", score: 0.5 },
  ];
  const splitMetrics = computeConfidenceMetrics(split);
  assert.ok(Math.abs(splitMetrics.entropyBits - 1.0) < 1e-9);
  assert.equal(splitMetrics.margin, 0);
  assert.ok(Math.abs(splitMetrics.effectiveSpecies - 2.0) < 1e-9);
  assert.equal(classifyAmbiguityVerdict(split).label, "Close Lookalike");

  // Low-confidence spread -> Uncertain — check crop
  const weak = [
    { label: "BARN OWL", score: 0.22 },
    { label: "SNOWY OWL", score: 0.19 },
    { label: "GREAT GRAY OWL", score: 0.15 },
  ];
  const weakVerdict = classifyAmbiguityVerdict(weak);
  assert.equal(weakVerdict.code, "uncertain");
  assert.equal(weakVerdict.label, "Uncertain — check crop");
  assert.equal(weakVerdict.tone, "bad");

  // Empty predictions degrade cleanly
  assert.equal(computeConfidenceMetrics([]).top1, null);
  assert.equal(classifyAmbiguityVerdict([]).label, "Uncertain — check crop");

  // Taxonomy/habitat/plumage display context formatter
  assert.match(inferSpeciesProfile("AMERICAN FLAMINGO").familyGroup, /Flamingos/);
  assert.match(inferSpeciesProfile("BALD EAGLE").familyGroup, /Raptors/);
  assert.match(inferSpeciesProfile("ATLANTIC PUFFIN").familyGroup, /Seabirds/);
  assert.match(inferSpeciesProfile("PEACOCK").familyGroup, /Peafowl/);
  assert.match(inferSpeciesProfile("MYSTERY BIRD").familyGroup, /525-species taxonomy/);
  assert.equal(inferSpeciesProfile("BALD EAGLE").isHeuristicContext, true);
});

test("clampCropRect, normalizedCropToPixels, bboxToCropRect, filterBirdDetections, and compareFullVsCrop handle boundary cases cleanly", () => {
  // Negative / out-of-frame crop clamped inside bounds
  const c1 = clampCropRect({ x: -20, y: -10, w: 1200, h: 900 }, 1024, 680);
  assert.equal(c1.x, 0);
  assert.equal(c1.y, 0);
  assert.equal(c1.w, 1024);
  assert.equal(c1.h, 680);
  assert.equal(c1.wasClamped, true);

  // Tiny drag enforced to minSize
  const cTiny = clampCropRect({ x: 500, y: 500, w: 2, h: 3 }, 600, 600, { minSize: 24 });
  assert.equal(cTiny.w, 24);
  assert.equal(cTiny.h, 24);

  // Inverted & non-finite inputs degrade safely
  const cInv = clampCropRect({ x: 200, y: 150, w: -80, h: -50 }, 500, 500);
  assert.equal(cInv.x, 120);
  assert.equal(cInv.y, 100);
  assert.equal(cInv.w, 80);
  assert.equal(cInv.h, 50);

  const cNan = clampCropRect({ x: NaN, y: Infinity, w: NaN, h: 100 }, 400, 300);
  assert.equal(cNan.x, 0);
  assert.equal(cNan.y, 0);
  assert.equal(cNan.w, 400);
  assert.equal(cNan.h, 100);

  // Normalized crop preset conversion
  const px = normalizedCropToPixels({ x: 0.25, y: 0.5, w: 0.5, h: 0.5 }, 1000, 800);
  assert.equal(px.x, 250);
  assert.equal(px.y, 400);
  assert.equal(px.w, 500);
  assert.equal(px.h, 400);
  assert.ok(Math.abs(px.areaPct - 25) < 1e-6);

  // bboxToCropRect pads & clamps RF-DETR Nano boxes cleanly
  const padded = bboxToCropRect({ xmin: 100, ymin: 100, xmax: 300, ymax: 300 }, 1000, 1000, {
    paddingRatio: 0.1,
    minSize: 24,
  });
  assert.equal(padded.x, 80);
  assert.equal(padded.y, 80);
  assert.equal(padded.w, 240);
  assert.equal(padded.h, 240);

  const edgeBox = bboxToCropRect({ xmin: -15, ymin: 0, xmax: 1050, ymax: 700 }, 1024, 680);
  assert.equal(edgeBox.x, 0);
  assert.equal(edgeBox.w, 1024);
  assert.equal(edgeBox.h, 680);
  assert.equal(edgeBox.wasClamped, true);

  // filterBirdDetections separates birds vs non-birds cleanly
  const rawDets = [
    { label: "dog", score: 0.96, box: { xmin: 50, ymin: 50, xmax: 500, ymax: 500 } },
    { label: "bird", score: 0.91, box: { xmin: 200, ymin: 80, xmax: 600, ymax: 520 } },
    { label: "bird", score: 0.22, box: { xmin: 10, ymin: 10, xmax: 60, ymax: 60 } },
  ];
  const birds = filterBirdDetections(rawDets, { threshold: 0.4, birdOnly: true, width: 1000, height: 800 });
  assert.equal(birds.length, 1);
  assert.equal(birds[0].id, "bird-1");
  assert.equal(birds[0].label, "bird");

  const allAbove = filterBirdDetections(rawDets, { threshold: 0.4, birdOnly: false, width: 1000, height: 800 });
  assert.equal(allAbove.length, 2);

  // computeBoxIou & dedupeOverlappingBoxes collapse duplicate DETR bird queries cleanly
  assert.equal(
    computeBoxIou({ xmin: 0, ymin: 0, xmax: 100, ymax: 100 }, { xmin: 0, ymin: 0, xmax: 100, ymax: 100 }),
    1,
  );
  assert.equal(
    computeBoxIou({ xmin: 0, ymin: 0, xmax: 50, ymax: 50 }, { xmin: 60, ymin: 60, xmax: 100, ymax: 100 }),
    0,
  );
  const deduped = dedupeOverlappingBoxes(
    [
      { label: "bird", score: 0.99, box: { xmin: 500, ymin: 20, xmax: 1000, ymax: 460 } },
      { label: "bird", score: 0.85, box: { xmin: 20, ymin: 20, xmax: 660, ymax: 470 } },
      { label: "bird", score: 0.83, box: { xmin: 22, ymin: 22, xmax: 658, ymax: 468 } },
      { label: "bird", score: 0.71, box: { xmin: 25, ymin: 20, xmax: 655, ymax: 470 } },
    ],
    { iouThreshold: 0.45 },
  );
  assert.equal(deduped.length, 2, "3 overlapping duplicate boxes collapse to 1 + 1 disjoint bird");
  assert.equal(deduped[0].score, 0.99);
  assert.equal(deduped[1].score, 0.85);

  // compareFullVsCrop verdicts
  assert.equal(
    compareFullVsCrop([{ label: "BALD EAGLE", score: 0.8 }], [{ label: "BALD EAGLE", score: 0.96 }]).verdict,
    "strengthened",
  );
  assert.equal(
    compareFullVsCrop([{ label: "BALD EAGLE", score: 0.99 }], [{ label: "BALD EAGLE", score: 0.98 }]).verdict,
    "maintained",
  );
  assert.equal(
    compareFullVsCrop([{ label: "BALD EAGLE", score: 0.98 }], [{ label: "BALD EAGLE", score: 0.62 }]).verdict,
    "weakened",
  );
  const shifted = compareFullVsCrop(
    [{ label: "BALD EAGLE", score: 0.99 }],
    [{ label: "GOLDEN EAGLE", score: 0.71 }, { label: "BALD EAGLE", score: 0.14 }],
  );
  assert.equal(shifted.verdict, "shifted");
  assert.equal(shifted.sameSpecies, false);
  assert.equal(shifted.fullTargetInCropScore, 0.14);
});

test("summarizeChecklist, formula-safe escapeCsvCell, formatSightingsCsv, formatDarwinCoreJson, and pipeline exporters work safely", () => {
  // Strict formula injection neutralization regex /^[\t\r\n ]*[=+\-@]|^[\t\r\n]/
  assert.equal(escapeCsvCell("=SUM(A1)"), "'=SUM(A1)");
  assert.equal(escapeCsvCell("+123"), "'+123");
  assert.equal(escapeCsvCell("-42"), "'-42");
  assert.equal(escapeCsvCell("@evil"), "'@evil");
  assert.equal(escapeCsvCell("\t=CMD()"), "'\t=CMD()");
  assert.equal(escapeCsvCell("\nhello"), "\"'\nhello\"");
  assert.equal(escapeCsvCell("\r=1+1"), "\"'\r=1+1\"");
  assert.equal(escapeCsvCell("  =1+1,2"), "\"'  =1+1,2\"");
  assert.equal(escapeCsvCell('a,"b"\nc'), '"a,""b""\nc"');

  const sightings = [
    {
      id: "s-1",
      fileName: "=evil,bird.jpg",
      width: 1024,
      height: 680,
      labels: [
        { label: "AMERICAN FLAMINGO", score: 0.99 },
        { label: "GREATER FLAMINGO", score: 0.006 },
      ],
      ms: 48,
      capturedAt: "2026-11-28T21:00:00Z",
    },
    {
      id: "s-2",
      fileName: "@low_conf.jpg",
      width: 800,
      height: 600,
      labels: [
        { label: "BALD EAGLE", score: 0.32 },
        { label: "GOLDEN EAGLE", score: 0.28 },
      ],
      ms: 52,
      capturedAt: "2026-11-28T21:01:00Z",
    },
  ];

  const summary = summarizeChecklist(sightings, { confidenceFloor: 0.5 });
  assert.equal(summary.totalPhotos, 2);
  assert.equal(summary.classifiedCount, 2);
  assert.equal(summary.acceptedCount, 1);
  assert.equal(summary.flaggedCount, 1);
  assert.equal(summary.uniqueSpeciesCount, 1);
  assert.equal(summary.verdictBreakdown.confident, 1);
  assert.equal(summary.verdictBreakdown.uncertain, 1);

  const csv = formatSightingsCsv(sightings, { confidenceFloor: 0.5 });
  const lines = csv.split("\n");
  assert.equal(lines.length, 3);
  assert.ok(lines[1].includes("\"'=evil,bird.jpg\""), "formula + comma filename escaped safely");
  assert.ok(lines[2].includes("'@low_conf.jpg"), "@ filename neutralized");

  const dwc = JSON.parse(formatDarwinCoreJson(sightings, { confidenceFloor: 0.5, generatedAt: "2026-11-28T21:05:00Z" }));
  assert.equal(dwc.schema, "darwin-core-bird-checklist-v1");
  assert.equal(dwc.model.id, MODEL_ID);
  assert.equal(dwc.snapshotMeta.acceptedSightings, 1);
  assert.equal(dwc.occurrences.length, 2);
  assert.equal(dwc.occurrences[0].basisOfRecord, "MachineObservation");
  assert.equal(dwc.occurrences[0].vernacularName, "American Flamingo");

  // Pipeline CSV & JSON
  const pipeSnap = {
    sceneName: "@Composite,Scene.jpg",
    width: 1200,
    height: 600,
    stage1Ms: 210,
    fullFrame: { labels: [{ label: "ATLANTIC PUFFIN", score: 0.88 }], ms: 55 },
    birdCrops: [
      {
        id: "bird-1",
        detectorLabel: "bird",
        detectorScore: 0.94,
        cropRect: { x: 20, y: 20, w: 500, h: 400, areaPct: 27.78 },
        labels: [{ label: "AMERICAN FLAMINGO", score: 0.99 }],
        ms: 49,
      },
    ],
  };
  const pipeCsv = formatPipelineCsv(pipeSnap);
  assert.equal(pipeCsv.split("\n").length, 3);
  assert.ok(pipeCsv.includes("\"'@Composite,Scene.jpg\""));
  const pipeJson = JSON.parse(formatPipelineJson(pipeSnap));
  assert.equal(pipeJson.schema, "wildlife-two-stage-pipeline-v1");
  assert.equal(pipeJson.stage1Model.id, DETECTOR_MODEL_ID);
  assert.equal(pipeJson.stage2Model.id, MODEL_ID);
});

test("BirdEngine and RfDetrBirdClient enforce coalesced load, FIFO serialization, worker-identity guards, error/messageerror + load-error teardown, postMessage throw recovery, and immediate-reject dispose", async () => {
  class MockWorker {
    constructor(url) {
      this.url = String(url);
      this.listeners = new Map();
      this.posted = [];
      this.terminated = 0;
      this.throwNextInfer = false;
    }
    addEventListener(type, fn) {
      this.listeners.set(type, fn);
    }
    postMessage(msg) {
      if ((msg.type === "classify" || msg.type === "detect") && this.throwNextInfer) {
        this.throwNextInfer = false;
        throw new Error("DataCloneError: uncloneable payload");
      }
      this.posted.push(msg);
    }
    terminate() {
      this.terminated += 1;
    }
    emit(type, evt) {
      this.listeners.get(type)?.(evt);
    }
  }

  // --- 1) BirdEngine ---
  const bWorkers = [];
  const bird = new BirdEngine({
    workerFactory: (url) => {
      const w = new MockWorker(url);
      bWorkers.push(w);
      return w;
    },
  });

  // Coalesced concurrent load()
  const l1 = bird.load();
  const l2 = bird.load();
  assert.equal(bWorkers.length, 1);
  assert.equal(bWorkers[0].posted.filter((m) => m.type === "load").length, 1);

  // Load-phase { type: "error" } terminates & nulls worker for clean Retry
  bWorkers[0].emit("message", { data: { type: "error", message: "HTTP 503 fetching EfficientNet" } });
  await assert.rejects(l1, /HTTP 503/);
  await assert.rejects(l2, /HTTP 503/);
  assert.equal(bWorkers[0].terminated, 1);
  assert.equal(bird.worker, null);

  // Retry spawns worker #2; stale ready from worker #0 ignored
  const lRetry = bird.load();
  assert.equal(bWorkers.length, 2);
  bWorkers[0].emit("message", { data: { type: "ready", device: "stale" } });
  assert.equal(bird.ready, false);

  bWorkers[1].emit("message", { data: { type: "ready", device: "wasm" } });
  assert.equal(await lRetry, "wasm");
  assert.equal(bird.ready, true);

  // FIFO outbound queue + unmatched id isolation + sync postMessage throw recovery
  bWorkers[1].throwNextInfer = true;
  const cBad = bird.classify("bad.jpg", 5);
  const c1 = bird.classify("flamingo.jpg", 10);
  const c2 = bird.classify("puffin.jpg", 10);
  await assert.rejects(cBad, /DataCloneError/);

  const posts1 = bWorkers[1].posted.filter((m) => m.type === "classify");
  assert.equal(posts1.length, 1, "strictly 1 classify request in flight after sync throw recovery");
  assert.equal(posts1[0].imageURL, "flamingo.jpg");

  // Unmatched result/error id must NOT advance queue
  bWorkers[1].emit("message", { data: { type: "result", id: 99999, labels: [], ms: 1 } });
  bWorkers[1].emit("message", { data: { type: "error", id: 88888, message: "stale" } });
  assert.equal(bWorkers[1].posted.filter((m) => m.type === "classify").length, 1);

  bWorkers[1].emit("message", {
    data: {
      type: "result",
      id: posts1[0].id,
      labels: [{ label: "AMERICAN FLAMINGO", score: 0.99 }],
      ms: 44,
      device: "wasm",
    },
  });
  const res1 = await c1;
  assert.equal(res1.labels[0].label, "AMERICAN FLAMINGO");

  // c2 now pumped
  assert.equal(bWorkers[1].posted.filter((m) => m.type === "classify").length, 2);

  // dispose() immediately rejects in-flight c2, sends dispose, terminates & nulls worker
  bird.dispose("Released mid-run");
  await assert.rejects(c2, /Released mid-run/);
  assert.equal(bWorkers[1].terminated, 1);
  assert.equal(bird.worker, null);
  assert.ok(bWorkers[1].posted.some((m) => m.type === "dispose"));

  // Fatal "error" and "messageerror" events also tear down cleanly
  const lErr = bird.load();
  bWorkers[2].emit("error", { message: "WASM trap" });
  await assert.rejects(lErr, /WASM trap/);
  assert.equal(bWorkers[2].terminated, 1);

  const lMsgErr = bird.load();
  bWorkers[3].emit("message", { data: { type: "ready", device: "wasm" } });
  await lMsgErr;
  const cMsgErr = bird.classify("eagle.jpg");
  bWorkers[3].emit("messageerror", {});
  await assert.rejects(cMsgErr, /deserialization/i);
  assert.equal(bWorkers[3].terminated, 1);

  // --- 2) RfDetrBirdClient (reuses models/rf-detr-nano/worker.js) ---
  const dWorkers = [];
  const det = new RfDetrBirdClient({
    workerFactory: (url) => {
      const w = new MockWorker(url);
      dWorkers.push(w);
      return w;
    },
  });

  const dl1 = det.load();
  const dl2 = det.load();
  assert.equal(dWorkers.length, 1);
  assert.match(dWorkers[0].url, /rf-detr-nano\/worker\.js$/);
  assert.equal(dWorkers[0].posted.filter((m) => m.type === "load").length, 1);

  dWorkers[0].emit("message", { data: { type: "error", message: "RF-DETR fetch failed" } });
  await assert.rejects(dl1, /RF-DETR fetch failed/);
  await assert.rejects(dl2, /RF-DETR fetch failed/);
  assert.equal(dWorkers[0].terminated, 1);

  const dlRetry = det.load();
  dWorkers[1].emit("message", { data: { type: "ready", device: "wasm", dtype: "q8" } });
  assert.deepEqual(await dlRetry, { device: "wasm", dtype: "q8" });

  const dd1 = det.detect("puffin.jpg", { threshold: 0.15 });
  const dd2 = det.detect("flamingo.jpg", { threshold: 0.15 });
  const dPosts1 = dWorkers[1].posted.filter((m) => m.type === "detect");
  assert.equal(dPosts1.length, 1);

  dWorkers[1].emit("message", {
    data: {
      type: "result",
      id: dPosts1[0].id,
      detections: [{ label: "bird", score: 0.95, box: { xmin: 100, ymin: 50, xmax: 800, ymax: 600 } }],
      ms: 220,
      device: "wasm",
      dtype: "q8",
    },
  });
  const dRes1 = await dd1;
  assert.equal(dRes1.detections[0].label, "bird");
  assert.equal(dWorkers[1].posted.filter((m) => m.type === "detect").length, 2);

  det.dispose("Stage 1 released");
  await assert.rejects(dd2, /Stage 1 released/);
  assert.equal(dWorkers[1].terminated, 1);
  assert.equal(det.worker, null);
});

test("loadImageElement rejects 0x0 images, loadUploadedImage white-flattens alpha, and extractCropDataUrl clamps cleanly", async () => {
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
    { name: "alpha-bird.png" },
    {
      readDataUrl: async () => "data:image/png;base64,RAW_ALPHA",
      decodeImage: async (url) => ({ naturalWidth: 400, naturalHeight: 300, src: url }),
      createCanvas: () => fakeCanvas,
    },
  );
  assert.equal(res.width, 400);
  assert.equal(res.height, 300);
  assert.equal(res.dataUrl, "data:image/png;base64,OPAQUE_WHITE");
  assert.deepEqual(ops, [
    ["fillStyle", "rgb(255 255 255)"],
    ["fillRect", 0, 0, 400, 300],
    ["drawImage", 0, 0, 400, 300],
    ["toDataURL", "image/png"],
  ]);

  // extractCropDataUrl clamps negative coords and white-flattens
  const cropOut = extractCropDataUrl(
    { naturalWidth: 500, naturalHeight: 400 },
    { x: -10, y: 20, w: 600, h: 100 },
    { createCanvas: () => fakeCanvas },
  );
  assert.equal(cropOut.rect.x, 0);
  assert.equal(cropOut.rect.w, 500);
  assert.equal(cropOut.rect.h, 100);
});

test("all 5 Bird Species routes enforce design tokens, zero hex, zero innerHTML, zero aspect-ratio 3/2, exact Show-the-code boundaries, pin hygiene, >=44px targets, and worker/lifecycle invariants", () => {
  const dir = path.join(ROOT, "models/bird-species-classification");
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

  // Only the 4 original bundled bird rasters exist — zero new rasters or audio files!
  const mediaFiles = allFiles
    .filter((f) => /\.(png|jpe?g|webp|avif|gif|bmp|wav|mp3|ogg|flac|m4a|webm|opus|aac|mp4)$/i.test(f))
    .map((f) => path.relative(dir, f))
    .sort();
  assert.deepEqual(mediaFiles, [
    "sample-bald-eagle.jpg",
    "sample-flamingo.jpg",
    "sample-peacock.jpg",
    "sample-puffin.jpg",
  ]);

  // Must NOT create acceptance.json
  assert.equal(fs.existsSync(path.join(dir, "acceptance.json")), false, "must not create acceptance.json");

  // Pin hygiene regex across EVERY text file in models/bird-species-classification/
  const pinRe = /@huggingface\/transformers@([^/\s"'<>`]*)/g;
  for (const f of allFiles) {
    if (/\.(jpg|jpeg|png|webp|avif)$/i.test(f)) continue;
    const src = fs.readFileSync(f, "utf8");
    for (const m of src.matchAll(pinRe)) {
      assert.equal(
        m[1],
        "3.7.5",
        `Invalid non-semver transformers pin token "@huggingface/transformers@${m[1]}" in ${path.relative(ROOT, f)}`,
      );
    }
  }

  // Zero raw hex & zero innerHTML in BIRD_CSS, birds.js, birds-core.mjs
  assert.doesNotMatch(BIRD_CSS, /#[0-9a-fA-F]{3,8}\b/, "BIRD_CSS must use tokens only (zero raw hex)");
  const birdsJs = fs.readFileSync(path.join(dir, "birds.js"), "utf8");
  assert.doesNotMatch(birdsJs, /\.innerHTML\s*=/, "birds.js must never assign innerHTML");
  assert.doesNotMatch(birdsJs, /#[0-9a-fA-F]{3,8}\b/, "birds.js must contain zero raw hex");
  const birdsCore = fs.readFileSync(path.join(dir, "birds-core.mjs"), "utf8");
  assert.doesNotMatch(birdsCore, /#[0-9a-fA-F]{3,8}\b/, "birds-core.mjs must contain zero raw hex");

  // Worker checks: literal repo ID, shared webai.js, FIFO opQueue, separate loadEpoch + disposeEpoch, dispose, cancel suppression
  const workerJs = fs.readFileSync(path.join(dir, "worker.js"), "utf8");
  assert.ok(workerJs.includes('"dennisjooo/Birds-Classifier-EfficientNetB2"'), "worker preserves literal repo ID");
  assert.match(workerJs, /\/web-ai-showcase\/lib\/webai\.js/);
  assert.doesNotMatch(workerJs, /cdn\.jsdelivr\.net/);
  assert.match(workerJs, /let opQueue = Promise\.resolve\(\);/);
  assert.match(workerJs, /enqueueOp\(/);
  assert.match(workerJs, /let loadEpoch = 0;/);
  assert.match(workerJs, /let disposeEpoch = 0;/);
  assert.match(workerJs, /reqDisposeEpoch !== disposeEpoch/);
  assert.match(workerJs, /dispose\?\.\(\)/);
  assert.match(workerJs, /cancelledByEpoch/);

  // >=44px tap targets enforced in shared BIRD_CSS
  assert.match(BIRD_CSS, /\.model-loader button\s*\{\s*min-block-size:\s*44px;/);
  assert.match(BIRD_CSS, /\.bird-btn\s*\{[^}]*min-block-size:\s*44px;/);
  assert.match(BIRD_CSS, /\.bird-chip\s*\{[^}]*min-block-size:\s*44px;/);
  assert.match(BIRD_CSS, /\.sample-btn\s*\{[^}]*min-block-size:\s*44px;/);
  assert.doesNotMatch(BIRD_CSS, /aspect-ratio\s*:\s*3\s*\/\s*2/);

  const routes = [
    { rel: "models/bird-species-classification/index.html", rung: null },
    { rel: "models/bird-species-classification/basics/index.html", rung: "basics" },
    { rel: "models/bird-species-classification/practical/index.html", rung: "practical" },
    { rel: "models/bird-species-classification/wild/index.html", rung: "wild" },
    { rel: "models/bird-species-classification/multi-model/index.html", rung: "multi-model" },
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
    assert.match(html, /<main[\s>][\s\S]*<\/main>/, `${rel} includes <main> landmark`);
    assert.match(html, /class="ladder-nav"/, `${rel} includes .ladder-nav`);
    assert.match(html, /role="status"/, `${rel} exposes polite status live region`);
    assert.match(html, /pagehide/, `${rel} disposes worker on pagehide`);
    assert.match(html, /onDispose:/, `${rel} hooks createModelLoader onDispose`);
    assert.match(html, /loadUploadedImage\(/, `${rel} uses loadUploadedImage for alpha white-flattening + 0x0 guard`);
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
        new RegExp(`<link rel="canonical" href="https://webai\\.show/models/bird-species-classification/${rung}/" />`),
        `${rel} declares canonical URL`,
      );
      assert.match(html, /class="status err"/, `${rel} exposes visible .status.err`);
      assert.ok(html.includes('href="../"'), `${rel} .ladder-nav links overview`);
    } else {
      // Overview preserves durable IDs, <p class="crumbs">, & links all 4 rungs
      assert.match(html, /<p class="crumbs">/, "overview preserves <p class='crumbs'>");
      for (const id of [
        "glance-h",
        "run-h",
        "model-loader",
        "runStatus",
        "drop",
        "pickBtn",
        "file",
        "samples",
        "result",
        "previewImg",
        "guess",
        "bars",
        "readout",
        "rBackend",
        "rMs",
        "why-h",
        "api-h",
        "ref-h",
      ]) {
        assert.match(html, new RegExp(`id="${id}"`), `overview preserves id="${id}"`);
      }
      for (const href of ["./basics/", "./practical/", "./wild/", "./multi-model/"]) {
        assert.ok(html.includes(`href="${href}"`), `overview links ${href}`);
      }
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
      `${src}:${start} must start at function header: ${lines[start - 1]}`,
    );
    assert.equal(lines[end - 1], "}", `${src}:${end} must end at exact closing brace: ${lines[end - 1]}`);
  }

  // Practical + Wild + Multi-model blob URL cleanup & file input busy-disable
  for (const sub of ["practical/index.html", "wild/index.html", "multi-model/index.html"]) {
    const html = fs.readFileSync(path.join(dir, sub), "utf8");
    assert.match(html, /revokePendingDownloads\(\)/, `${sub} revokes download URLs on pagehide`);
    assert.match(html, /file-input"\)\.disabled\s*=/, `${sub} disables file input while busy`);
  }

  // Multi-model decoupled per-stage seqs, Promise.allSettled, shared RF-DETR worker reuse,
  // and Stage 1 dispose must not abort an active Stage 2 run
  const multiHtml = fs.readFileSync(path.join(dir, "multi-model/index.html"), "utf8");
  assert.equal([...multiHtml.matchAll(/createModelLoader\(/g)].length, 2);
  assert.match(multiHtml, /let detSeq = 0;/);
  assert.match(multiHtml, /let clsSeq = 0;/);
  assert.match(multiHtml, /let pipeSeq = 0;/);
  assert.match(multiHtml, /const wasDetBusy = detBusy;/);
  assert.match(multiHtml, /if \(pipeBusy && wasDetBusy\)/);
  assert.match(multiHtml, /if \(!snap \|\| !clsReady\)/);
  assert.match(multiHtml, /Promise\.allSettled\(/);
  assert.match(multiHtml, /rf-detr-nano\/worker\.js/);
  assert.match(birdsJs, /rf-detr-nano\/worker\.js/);

  // Overview onDispose clears stale "Looking…" placeholder
  const overviewHtml = fs.readFileSync(path.join(dir, "index.html"), "utf8");
  assert.match(overviewHtml, /if \(\$\("guess"\)\.textContent === "Looking…"\) \$\("guess"\)\.textContent = "";/);

  // Practical rollSeq guards async add-control & multi-file upload against concurrent Clear/Reset
  const practicalHtml = fs.readFileSync(path.join(dir, "practical/index.html"), "utf8");
  assert.match(practicalHtml, /let rollSeq = 0;/);
  assert.match(practicalHtml, /if \(busy \|\| myRollSeq !== rollSeq \|\| roll\.some\(\(r\) => r\.sourceKey === dog\.id\)\) return;/);

  // Static literal-model-id check (mirrors scripts/check-portfolio-acceptance.mjs findNonLiteralStageLoads)
  const nonLiteralStagePatterns = [
    /\bpipeline\s*\(\s*["'`][^"'`]*["'`]\s*,\s*(?!["'`)\s])/g,
    /(?<![\w$-])modelId\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
    /(?<![\w$-])model\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
    /\bfrom_?pretrained\s*\(\s*(?!["'`)\s])/gi,
  ];
  for (const f of allFiles) {
    if (!/\.(html|js|mjs)$/i.test(f)) continue;
    const rawSrc = fs.readFileSync(f, "utf8");
    // For HTML files, scan only inline <script> blocks (same scope as check-portfolio-acceptance.mjs)
    const chunks = f.endsWith(".html")
      ? [...rawSrc.matchAll(/<script\b[^>]*>([\s\S]*?)<\/script>/gi)].map((m) => m[1])
      : [rawSrc];
    for (const chunk of chunks) {
      // Strip single-line and block comments so comment prose doesn't false-positive
      const noComments = chunk.replace(/\/\*[\s\S]*?\*\//g, "").replace(/\/\/[^\n]*/g, "");
      for (const re of nonLiteralStagePatterns) {
        re.lastIndex = 0;
        const m = re.exec(noComments);
        assert.equal(
          m,
          null,
          `Non-literal model/modelId call site in ${path.relative(ROOT, f)}: "${m ? noComments.slice(m.index, m.index + 60) : ""}"`,
        );
      }
    }
  }

  // Conformance & critique schema checks (including strict followUpGoals object schema for scripts/goals.mjs)
  const conf = JSON.parse(fs.readFileSync(path.join(dir, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(conf), [], "conformance.json passes validateSuite");
  const critique = JSON.parse(fs.readFileSync(path.join(dir, "_questions.json"), "utf8"));
  assert.deepEqual(validateCritique(critique), [], "_questions.json passes validateCritique");
  assert.ok(Array.isArray(critique.followUpGoals) && critique.followUpGoals.length >= 1);
  for (const g of critique.followUpGoals) {
    assert.equal(typeof g, "object", "followUpGoals entry must be a schema object, not a bare string");
    assert.ok(g && typeof g.goal === "string" && g.goal.trim().length > 0, "followUpGoals.goal must be non-empty string");
    assert.ok(["additive-demo", "targeted-fix"].includes(g.kind), `invalid followUpGoals.kind: ${g.kind}`);
    if (g.priority != null) {
      assert.ok(["low", "medium", "high"].includes(g.priority), `invalid followUpGoals.priority: ${g.priority}`);
    }
  }
});
