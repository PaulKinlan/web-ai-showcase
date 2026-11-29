// Unit, saliency-math, quant-comparison, batch-tagging (filter + histogram + CSV/JSON),
// perturbation-suite, synset-ambiguity, cam-guard, worker-lifecycle, drop/paste-wiring,
// and static-invariant tests for models/swin-tiny/. Browser-free, network-free.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  aggregateBatch,
  analyzeClassification,
  analyzeSynsetAmbiguity,
  BATCH_CSV_COLUMNS,
  buildBatchCsvRows,
  buildConfidenceHistogram,
  buildPerturbationFilter,
  collectTagCounts,
  compareQuantRuns,
  computeBoundedDimensions,
  computeCenterCropRect,
  computeOcclusionGrid,
  computeOcclusionSaliency,
  DEVICE,
  DFINE_ONNX_REPO,
  DFINE_SIZE_MB,
  DTYPE,
  DTYPE_OPTIONS,
  escapeCsvCell,
  evaluatePerturbation,
  expandCropBox,
  filterBatchItems,
  findLabelScore,
  findPreset,
  flattenRgbaToWhiteRgb,
  formatExportCsv,
  formatExportJson,
  FP16_BYTES,
  FP32_BYTES,
  getDtypeOption,
  LICENSE_NAME,
  MULTI_MODEL_PRESETS,
  ONNX_REPO,
  OVERVIEW_CSV_COLUMNS,
  PERTURBATION_SPECS,
  PIPELINE_SIZE_MB,
  PRESET_IMAGES,
  Q8_BYTES,
  Q8_SIZE_MB,
  shannonEntropyBits,
  SLUG,
  summarizeStressSuite,
  SWIN_STAGES,
  TASK,
  triageClassification,
  triageLabel,
  UPSTREAM_MODEL,
  validateImageDimensions,
} from "../models/swin-tiny/swin-core.mjs";
import {
  createCamGuard,
  Dfine365StageClient,
  SwinEngine,
  wireDropZone,
  wirePasteImage,
} from "../models/swin-tiny/swin.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");
const MODEL_DIR = path.join(ROOT, "models/swin-tiny");

const NON_LITERAL_STAGE_PATTERNS = [
  /\bpipeline\s*\(\s*["'`][^"'`]*["'`]\s*,\s*(?!["'`)\s])/g,
  /(?<![\w$-])modelId\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
  /(?<![\w$-])model\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
  /\bfrom_?pretrained\s*\(\s*(?!["'`)\s])/gi,
];

const close = (a, b, eps = 1e-6) => Math.abs(a - b) < eps;

test("model metadata, exact blob sizes, hierarchical stages, and ledgered multi-domain presets", () => {
  assert.equal(SLUG, "swin-tiny");
  assert.equal(UPSTREAM_MODEL, "microsoft/swin-tiny-patch4-window7-224");
  assert.equal(ONNX_REPO, "Xenova/swin-tiny-patch4-window7-224");
  assert.equal(TASK, "image-classification");
  assert.equal(DTYPE, "q8");
  assert.equal(DEVICE, "wasm");
  assert.equal(LICENSE_NAME, "Apache-2.0");
  assert.equal(Q8_BYTES, 32321076);
  assert.equal(Q8_SIZE_MB, Number((Q8_BYTES / 1e6).toFixed(2)));
  assert.equal(FP16_BYTES, 59409433);
  assert.equal(FP32_BYTES, 116001399);
  assert.equal(DTYPE_OPTIONS.length, 3);
  assert.equal(getDtypeOption("fp32").file, "onnx/model.onnx");
  assert.equal(getDtypeOption("unknown").id, "q8");
  assert.deepEqual(
    SWIN_STAGES.map((s) => s.resolution),
    [56, 28, 14, 7],
  );
  assert.equal(DFINE_ONNX_REPO, "onnx-community/dfine_s_obj365-ONNX");
  assert.equal(DFINE_SIZE_MB, 11.33);
  assert.ok(close(PIPELINE_SIZE_MB, 43.65));

  const ledger = JSON.parse(
    fs.readFileSync(path.join(ROOT, "image-provenance/ledger.json"), "utf8"),
  );
  for (const p of [...PRESET_IMAGES, ...MULTI_MODEL_PRESETS]) {
    assert.ok(fs.existsSync(path.join(ROOT, p.repoPath)), `${p.repoPath} must exist on disk`);
    const entry = ledger.entries.find((e) => e.paths.includes(p.repoPath));
    assert.ok(entry, `${p.repoPath} must be recorded in image-provenance/ledger.json`);
    assert.equal(entry.rightsCleared, true, `${p.repoPath} must be rightsCleared`);
    assert.ok(p.alt && p.creator && p.license);
  }
  assert.equal(findPreset("obj-cat").label, "Domestic Cat");
  assert.equal(findPreset("missing"), null);
});

test("analyzeClassification ranks, clamps topK, counts real NaNs, computes margin and entropy", () => {
  const res = analyzeClassification(
    [
      { label: "tabby", score: 0.25 },
      { label: "Egyptian cat", score: 0.6 },
      { label: "broken", score: Number.NaN },
      { label: "tiger cat", score: 0.1 },
      { label: "inf", score: Number.POSITIVE_INFINITY },
      { label: "lynx", score: 0.05 },
    ],
    { topK: 3 },
  );
  assert.equal(res.valid, true);
  assert.equal(res.nanCount, 2);
  assert.equal(res.top.length, 3);
  assert.equal(res.all.length, 4);
  assert.equal(res.top1.label, "Egyptian cat");
  assert.equal(res.top2.label, "tabby");
  assert.ok(close(res.margin, 0.35));
  assert.ok(close(res.top5Mass, 1.0));
  assert.ok(res.entropyBits > 0);
  assert.equal(findLabelScore(res.all, "egyptian cat"), 0.6);
  assert.equal(findLabelScore(res.all, "not-present"), 0);

  const empty = analyzeClassification([]);
  assert.equal(empty.valid, false);
  assert.equal(empty.top1, null);
  assert.equal(empty.nanCount, 0);
  assert.equal(shannonEntropyBits([]), 0);
});

test("occlusion grid, saliency calculation, quant comparison, and center crop", () => {
  const grid = computeOcclusionGrid(4, 224, 224);
  assert.equal(grid.length, 16);
  assert.deepEqual(
    { x: grid[0].x, y: grid[0].y, w: grid[0].w, h: grid[0].h },
    { x: 0, y: 0, w: 56, h: 56 },
  );
  assert.deepEqual(
    { x: grid[15].x, y: grid[15].y, w: grid[15].w, h: grid[15].h },
    { x: 168, y: 168, w: 56, h: 56 },
  );

  const sal = computeOcclusionSaliency(0.8, "Egyptian cat", [
    { ...grid[0], targetScore: 0.78, top1Label: "Egyptian cat", top1Score: 0.78 },
    { ...grid[5], targetScore: 0.2, top1Label: "tabby", top1Score: 0.45 },
    { ...grid[10], targetScore: 0.6, top1Label: "Egyptian cat", top1Score: 0.6 },
  ]);
  assert.equal(sal.flipCount, 1);
  assert.equal(sal.mostCritical.index, 5);
  assert.ok(close(sal.mostCritical.drop, 0.6));
  assert.ok(close(sal.mostCritical.importance, 1));
  assert.equal(sal.cells[0].labelFlipped, false);
  assert.equal(sal.cells[1].labelFlipped, true);

  const q8Run = {
    dtype: "q8",
    ms: 170,
    analysis: analyzeClassification([
      { label: "Egyptian cat", score: 0.72 },
      { label: "tabby", score: 0.18 },
    ]),
  };
  const fp32Run = {
    dtype: "fp32",
    ms: 340,
    analysis: analyzeClassification([
      { label: "Egyptian cat", score: 0.76 },
      { label: "tabby", score: 0.16 },
    ]),
  };
  const cmp = compareQuantRuns(q8Run, fp32Run);
  assert.equal(cmp.top1Match, true);
  assert.ok(close(cmp.targetProbShift, 0.04));
  assert.ok(close(cmp.topKL1Diff, 0.06));
  assert.ok(close(cmp.speedup, 2));

  assert.deepEqual(computeCenterCropRect(1600, 1200, 1), { x: 0, y: 0, w: 1600, h: 1200 });
  assert.deepEqual(computeCenterCropRect(1600, 1200, 0.6), { x: 440, y: 240, w: 720, h: 720 });
  assert.throws(() => computeCenterCropRect(0, 100, 0.6), /Invalid image dimensions/);
});

test("batch auto-tagger: filter, confidence histogram, triage, formula-safe CSV (incl. 0 rows), and JSON export", () => {
  assert.equal(triageClassification(0.7, { high: 0.55, low: 0.25 }), "high");
  assert.equal(triageClassification(0.4, { high: 0.55, low: 0.25 }), "ambiguous");
  assert.equal(triageClassification(0.15, { high: 0.55, low: 0.25 }), "low");
  assert.equal(triageLabel("high"), "High");
  assert.equal(triageLabel("ambiguous"), "Ambiguous");
  assert.equal(triageLabel("low"), "Low");

  const items = [
    {
      name: "=SUM(A1:A2).jpg",
      state: "done",
      ms: 168,
      nanCount: 0,
      analysis: analyzeClassification([
        { label: "Egyptian cat", score: 0.72 },
        { label: "tabby", score: 0.18 },
      ]),
    },
    {
      name: " +cmd.png",
      state: "done",
      ms: 174,
      nanCount: 1,
      analysis: analyzeClassification([
        { label: "pizza", score: 0.4 },
        { label: "plate", score: 0.3 },
      ]),
    },
    { name: "failed.jpg", state: "failed", ms: 0, nanCount: 0, analysis: null },
  ];

  const agg = aggregateBatch(items);
  assert.equal(agg.count, 2);
  assert.equal(agg.highCount, 1);
  assert.equal(agg.ambiguousCount, 1);
  assert.equal(agg.lowCount, 0);
  assert.equal(agg.meanMs, 171);
  assert.equal(agg.uniqueTop1Count, 2);

  assert.equal(filterBatchItems(items, { tier: "high" }).length, 1);
  assert.equal(filterBatchItems(items, { query: "pizza" }).length, 1);
  assert.equal(filterBatchItems(items, { query: "missing" }).length, 0);

  const hist = buildConfidenceHistogram(items);
  assert.equal(hist.total, 2);
  assert.equal(hist.bins.find((b) => b.id === "60-80").count, 1);
  assert.equal(hist.bins.find((b) => b.id === "40-60").count, 1);
  assert.equal(collectTagCounts(items).length, 2);

  const rows = buildBatchCsvRows(items);
  assert.equal(rows.length, 2);
  const csv = formatExportCsv(rows, BATCH_CSV_COLUMNS);
  assert.ok(csv.includes("'=SUM(A1:A2).jpg"));
  assert.ok(csv.includes("' +cmd.png"));
  assert.equal(escapeCsvCell("@evil"), "'@evil");
  assert.equal(escapeCsvCell("-1+1"), "'-1+1");
  assert.equal(escapeCsvCell("\tcmd"), "'\tcmd");
  assert.equal(escapeCsvCell('a,"b"'), '"a,""b"""');

  // Explicit header row emitted even on 0 rows
  const emptyCsv = formatExportCsv([], BATCH_CSV_COLUMNS);
  assert.equal(emptyCsv, `${BATCH_CSV_COLUMNS.join(",")}\r\n`);
  const emptyOverviewCsv = formatExportCsv([], OVERVIEW_CSV_COLUMNS);
  assert.equal(emptyOverviewCsv, `${OVERVIEW_CSV_COLUMNS.join(",")}\r\n`);

  const json = JSON.parse(formatExportJson({ summary: agg, rows }));
  assert.equal(json.upstreamModel, UPSTREAM_MODEL);
  assert.equal(json.onnxRepo, ONNX_REPO);
  assert.equal(json.license, LICENSE_NAME);
});

test("perturbation specs, rank flip / prob shift, synset ambiguity audit, and crop box expansion", () => {
  const ids = PERTURBATION_SPECS.map((s) => s.id);
  for (
    const required of [
      "clean",
      "rot-90",
      "center-crop-60",
      "mirror-h",
      "blur-3",
      "low-light",
      "high-contrast",
    ]
  ) {
    assert.ok(ids.includes(required), `PERTURBATION_SPECS must include ${required}`);
  }
  assert.equal(buildPerturbationFilter({}), "none");
  assert.equal(
    buildPerturbationFilter({ brightness: 42, contrast: 90, blur: 3, grayscale: 100 }),
    "brightness(42%) contrast(90%) blur(3px) grayscale(100%)",
  );

  const base = analyzeClassification([
    { label: "Egyptian cat", score: 0.7 },
    { label: "tabby, tabby cat", score: 0.15 },
    { label: "tiger cat", score: 0.08 },
  ]);
  const mirrored = analyzeClassification([
    { label: "Egyptian cat", score: 0.63 },
    { label: "tabby, tabby cat", score: 0.2 },
  ]);
  const rotated = analyzeClassification([
    { label: "plate", score: 0.45 },
    { label: "Egyptian cat", score: 0.21 },
  ]);

  const evMir = evaluatePerturbation(base, mirrored, PERTURBATION_SPECS[4]);
  assert.equal(evMir.rankFlipped, false);
  assert.ok(close(evMir.probShift, -0.07));
  assert.ok(close(evMir.retentionPct, 90));

  const evRot = evaluatePerturbation(base, rotated, PERTURBATION_SPECS[1]);
  assert.equal(evRot.rankFlipped, true);
  assert.ok(close(evRot.probShift, -0.49));
  assert.ok(close(evRot.retentionPct, 30));

  const sum = summarizeStressSuite([
    evaluatePerturbation(base, base, PERTURBATION_SPECS[0]),
    evMir,
    evRot,
  ]);
  assert.equal(sum.flipCount, 1);
  assert.ok(close(sum.meanRetentionPct, 60));
  assert.equal(sum.worstRow.id, "rot-90");

  const audit = analyzeSynsetAmbiguity(base);
  assert.equal(audit.siblingCount, 2);
  assert.equal(audit.status, "Decisive synset separation");

  assert.deepEqual(
    expandCropBox({ xmin: 10, ymin: 20, xmax: 110, ymax: 120 }, 200, 200, 0.1),
    { x: 0, y: 10, w: 120, h: 120 },
  );
  assert.equal(expandCropBox({ xmin: 0, ymin: 0, xmax: 10, ymax: 10 }, 0, 100), null);
});

test("pixel prep, dimension guards, and alpha white-flattening", () => {
  assert.equal(validateImageDimensions(0, 100).ok, false);
  assert.equal(validateImageDimensions(224, 224).ok, true);
  const bounded = computeBoundedDimensions(1600, 800, 448);
  assert.deepEqual({ width: bounded.width, height: bounded.height }, { width: 448, height: 224 });

  const rgba = new Uint8ClampedArray([
    0,
    0,
    0,
    0,
    100,
    50,
    20,
    255,
  ]);
  const rgb = flattenRgbaToWhiteRgb(rgba, 2, 1);
  assert.deepEqual([...rgb], [255, 255, 255, 100, 50, 20]);
});

test("createCamGuard aborts stale starts, cleans tracks on play error and pagehide", async () => {
  const listeners = new Map();
  const fakeWin = {
    addEventListener(type, fn) {
      listeners.set(type, fn);
    },
    removeEventListener(type) {
      listeners.delete(type);
    },
  };
  let stopped = 0;
  const makeStream = () => ({
    getTracks: () => [{
      stop: () => {
        stopped += 1;
      },
    }],
  });

  let resolveFirst;
  const cam = createCamGuard({
    win: fakeWin,
    getUserMedia: () =>
      new Promise((resolve) => {
        resolveFirst = () => resolve(makeStream());
      }),
  });

  const startPromise = cam.start({ play: async () => {} });
  cam.stop();
  resolveFirst();
  const res = await startPromise;
  assert.equal(res.aborted, true);
  assert.equal(stopped, 1);

  const failCam = createCamGuard({
    win: fakeWin,
    getUserMedia: async () => makeStream(),
  });
  await assert.rejects(
    failCam.start({
      play: async () => {
        throw new Error("Autoplay blocked");
      },
    }),
    /Autoplay blocked/,
  );
  assert.equal(failCam.isActive, false);
  assert.equal(stopped, 2);

  const okCam = createCamGuard({
    win: fakeWin,
    getUserMedia: async () => makeStream(),
  });
  const ok = await okCam.start({ play: async () => {} });
  assert.equal(ok.aborted, false);
  assert.equal(okCam.isActive, true);
  listeners.get("pagehide")();
  assert.equal(okCam.isActive, false);
  assert.equal(stopped, 3);
});

test("SwinEngine & Dfine365StageClient coalesce loads, enforce FIFO, and reject dispose with isDisposed", async () => {
  class FakeWorker {
    constructor() {
      this.listeners = new Map();
      this.posted = [];
      this.terminated = false;
    }
    addEventListener(t, fn) {
      if (!this.listeners.has(t)) this.listeners.set(t, []);
      this.listeners.get(t).push(fn);
    }
    postMessage(msg) {
      this.posted.push(msg);
      if (msg.type === "load") {
        setTimeout(() => {
          this.emit("message", {
            data: {
              type: "ready",
              device: "wasm",
              dtype: msg.dtype || "q8",
              sizeMB: Q8_SIZE_MB,
              loadId: msg.loadId,
            },
          });
        }, 5);
      } else if (msg.type === "classify") {
        setTimeout(() => {
          this.emit("message", {
            data: {
              type: "result",
              id: msg.id,
              scores: [{ label: "Egyptian cat", score: 0.72 }, { label: "tabby", score: 0.19 }],
              nanCount: 0,
              ms: 170,
              width: msg.width,
              height: msg.height,
            },
          });
        }, 10);
      }
    }
    emit(t, evt) {
      for (const fn of this.listeners.get(t) || []) fn(evt);
    }
    terminate() {
      this.terminated = true;
    }
  }

  let workerInst;
  const engine = new SwinEngine({
    workerFactory: () => {
      workerInst = new FakeWorker();
      return workerInst;
    },
  });

  const [l1, l2] = await Promise.all([engine.load(), engine.load()]);
  assert.equal(l1.dtype, "q8");
  assert.equal(l2.sizeMB, Q8_SIZE_MB);
  assert.equal(workerInst.posted.filter((m) => m.type === "load").length, 1);

  const rgba = new Uint8ClampedArray(4 * 4 * 4);
  const p1 = engine.classify({ rgba, width: 4, height: 4, topK: 5 });
  const p2 = engine.classify({ rgba, width: 4, height: 4, topK: 5 });
  assert.equal(workerInst.posted.filter((m) => m.type === "classify").length, 1);
  const [r1, r2] = await Promise.all([p1, p2]);
  assert.equal(r1.analysis.top1.label, "Egyptian cat");
  assert.equal(r2.ms, 170);

  const p3 = engine.classify({ rgba, width: 4, height: 4 });
  engine.dispose("Release");
  await assert.rejects(p3, (err) => err?.isDisposed === true);
  assert.equal(workerInst.terminated, true);

  let dfWorker;
  const det = new Dfine365StageClient({
    workerFactory: () => {
      dfWorker = new FakeWorker();
      dfWorker.postMessage = (msg) => {
        dfWorker.posted.push(msg);
        if (msg.type === "load") {
          setTimeout(
            () =>
              dfWorker.emit("message", {
                data: {
                  type: "ready",
                  device: "wasm",
                  dtype: "q8",
                  sizeMB: DFINE_SIZE_MB,
                  loadId: msg.loadId,
                },
              }),
            5,
          );
        } else if (msg.type === "detect") {
          setTimeout(
            () =>
              dfWorker.emit("message", {
                data: {
                  type: "result",
                  id: msg.id,
                  detections: [{
                    label: "Cat",
                    score: 0.9,
                    box: { xmin: 1, ymin: 1, xmax: 3, ymax: 3 },
                  }],
                  ms: 120,
                },
              }),
            5,
          );
        }
      };
      return dfWorker;
    },
  });
  await det.load();
  const dres = await det.detect({ rgb: new Uint8ClampedArray(4 * 4 * 3), width: 4, height: 4 });
  assert.equal(dres.detections[0].label, "Cat");
  det.dispose("done");
});

test("wireDropZone passes { locked } onReject + capture-phase cleanup; wirePasteImage respects defaultPrevented", () => {
  const zoneListeners = new Map();
  const inputListeners = new Map();
  const winListeners = new Map();
  const classes = new Set();
  const fakeWin = {
    addEventListener(t, fn, cap = false) {
      winListeners.set(`${t}:${Boolean(cap)}`, fn);
    },
    removeEventListener(t, _fn, cap = false) {
      winListeners.delete(`${t}:${Boolean(cap)}`);
    },
  };
  const zone = {
    classList: {
      add(c) {
        classes.add(c);
      },
      remove(c) {
        classes.delete(c);
      },
    },
    addEventListener(t, fn) {
      zoneListeners.set(t, fn);
    },
    removeEventListener(t) {
      zoneListeners.delete(t);
    },
  };
  const input = {
    disabled: false,
    multiple: false,
    files: [],
    value: "",
    addEventListener(t, fn) {
      inputListeners.set(t, fn);
    },
    removeEventListener(t) {
      inputListeners.delete(t);
    },
  };
  let lockedFlag = false;
  const dropped = [];
  const rejected = [];
  const unwireDrop = wireDropZone(zone, input, (f) => dropped.push(...f), {
    isLocked: () => lockedFlag,
    onReject: (msg, meta) => rejected.push({ msg, ...meta }),
    win: fakeWin,
  });

  zoneListeners.get("dragover")({ preventDefault() {} });
  assert.equal(classes.has("is-drag"), true);
  assert.ok(winListeners.has("drop:true"));
  assert.ok(winListeners.has("dragend:false"));
  winListeners.get("drop:true")({});
  assert.equal(classes.has("is-drag"), false);

  let stopped = false;
  zoneListeners.get("drop")({
    preventDefault() {},
    stopPropagation() {
      stopped = true;
    },
    dataTransfer: { files: [{ name: "a.jpg", type: "image/jpeg" }] },
  });
  assert.equal(stopped, false);
  assert.equal(dropped.length, 1);

  zoneListeners.get("drop")({
    preventDefault() {},
    dataTransfer: { files: [{ name: "bad.txt", type: "text/plain" }] },
  });
  assert.equal(rejected.at(-1).locked, false);

  lockedFlag = true;
  zoneListeners.get("drop")({
    preventDefault() {},
    dataTransfer: { files: [{ name: "b.jpg", type: "image/jpeg" }] },
  });
  assert.equal(rejected.at(-1).locked, true);
  unwireDrop();
  assert.equal(winListeners.size, 0);

  const pasted = [];
  const pasteWinListeners = new Map();
  const pasteWin = {
    addEventListener(t, fn) {
      pasteWinListeners.set(t, fn);
    },
    removeEventListener(t) {
      pasteWinListeners.delete(t);
    },
  };
  const unwirePaste = wirePasteImage((f) => pasted.push(...f), {
    win: pasteWin,
    doc: { activeElement: null },
  });
  pasteWinListeners.get("paste")({
    defaultPrevented: true,
    preventDefault() {},
    clipboardData: {
      items: [{
        kind: "file",
        type: "image/png",
        getAsFile: () => ({ name: "ignored.png", type: "image/png" }),
      }],
    },
  });
  assert.equal(pasted.length, 0);
  pasteWinListeners.get("paste")({
    defaultPrevented: false,
    preventDefault() {},
    clipboardData: {
      items: [{
        kind: "file",
        type: "image/png",
        getAsFile: () => ({ name: "ok.png", type: "image/png" }),
      }],
    },
  });
  assert.equal(pasted.length, 1);
  unwirePaste();
});

test("static invariants across all 5 routes: tokens, a11y, worker epochs, literal modelIds, show-code lines, conformance", () => {
  const routes = [
    path.join(MODEL_DIR, "index.html"),
    path.join(MODEL_DIR, "basics/index.html"),
    path.join(MODEL_DIR, "practical/index.html"),
    path.join(MODEL_DIR, "wild/index.html"),
    path.join(MODEL_DIR, "multi-model/index.html"),
  ];

  const css = fs.readFileSync(path.join(MODEL_DIR, "swin.css"), "utf8");
  assert.doesNotMatch(
    css,
    /#[0-9a-f]{3,8}\b/i,
    "swin.css must use design tokens only, zero raw hex",
  );
  assert.doesNotMatch(css, /--(?:ok|err)\b/, "swin.css must use --good/--bad, never --ok/--err");

  const workerSrc = fs.readFileSync(path.join(MODEL_DIR, "worker.js"), "utf8");
  assert.match(
    workerSrc,
    /from "\.\.\/\.\.\/lib\/webai\.js"/,
    "worker.js must use shared lib/webai.js",
  );
  assert.doesNotMatch(
    workerSrc,
    /@huggingface\/transformers@/,
    "worker.js must not override shared pin",
  );
  assert.equal(
    (workerSrc.match(/\bdisposeEpoch\s*\+=\s*1/g) || []).length,
    1,
    "worker.js must increment disposeEpoch in exactly one place (type === 'dispose')",
  );

  for (const modFile of ["worker.js", "swin.js", "swin-core.mjs"]) {
    const src = fs.readFileSync(path.join(MODEL_DIR, modFile), "utf8");
    for (const pat of NON_LITERAL_STAGE_PATTERNS) {
      pat.lastIndex = 0;
      assert.equal(pat.test(src), false, `${modFile} matched non-literal stage pattern ${pat}`);
    }
  }

  for (const routePath of routes) {
    const html = fs.readFileSync(routePath, "utf8");
    const rel = path.relative(MODEL_DIR, routePath);
    assert.match(
      html,
      /<main id="content" tabindex="-1">/,
      `${rel} must contain <main id="content" tabindex="-1">`,
    );
    assert.match(html, /<nav class="crumbs"/, `${rel} must contain nav.crumbs`);
    assert.match(html, /<nav class="ladder-nav"/, `${rel} must contain nav.ladder-nav`);
    assert.match(html, /<footer class="byline">/, `${rel} must contain footer.byline`);
    assert.match(html, /aria-current="page"/, `${rel} must mark current page in ladder-nav`);
    assert.match(html, /public\/styles\.css/, `${rel} must link public/styles.css`);
    assert.match(html, /swin\.css/, `${rel} must link swin.css`);
    assert.match(html, /public\/image-credit\.js/, `${rel} must load public/image-credit.js`);
    assert.doesNotMatch(html, /\.innerHTML\b/, `${rel} must not use .innerHTML`);
    assert.doesNotMatch(html, /--(?:ok|err)\b/, `${rel} must not use --ok/--err`);
    assert.doesNotMatch(
      html,
      /@huggingface\/transformers@3\.7\.5[.,:;)\]]/,
      `${rel} must have zero punctuation directly after @huggingface/transformers@3.7.5`,
    );

    const scriptBlocks = [...html.matchAll(/<script\b[^>]*>([\s\S]*?)<\/script>/gi)]
      .map((m) => m[1])
      .join("\n");
    for (const pat of NON_LITERAL_STAGE_PATTERNS) {
      pat.lastIndex = 0;
      assert.equal(
        pat.test(scriptBlocks),
        false,
        `${rel} matched non-literal stage pattern ${pat}`,
      );
    }

    const detailsMatches = [
      ...html.matchAll(/<details class="show-code"([^>]*)>([\s\S]*?)<\/details>/g),
    ];
    assert.ok(detailsMatches.length >= 2, `${rel} must include Show-the-code panels`);
    for (const [, attrs, inner] of detailsMatches) {
      assert.match(
        inner,
        /<summary>[^<]+<\/summary>/,
        `${rel} show-code must have explicit <summary>`,
      );
      const srcMatch = attrs.match(/data-src="([^"]+)"/);
      const linesMatch = attrs.match(/data-lines="(\d+)-(\d+)"/);
      assert.ok(srcMatch && linesMatch, `${rel} show-code must specify data-src and data-lines`);
      const targetFile = path.resolve(path.dirname(routePath), srcMatch[1]);
      const lineCount = fs.readFileSync(targetFile, "utf8").split("\n").length;
      const start = Number(linesMatch[1]);
      const end = Number(linesMatch[2]);
      assert.ok(
        start >= 1 && end >= start && end <= lineCount,
        `${rel} data-lines ${start}-${end} out of bounds (1..${lineCount}) for ${srcMatch[1]}`,
      );
    }
  }

  const mmHtml = fs.readFileSync(path.join(MODEL_DIR, "multi-model/index.html"), "utf8");
  assert.match(mmHtml, /<div data-model-pack><\/div>/, "multi-model must mount [data-model-pack]");
  assert.equal(
    (mmHtml.match(/group:\s*false/g) || []).length,
    2,
    "multi-model must set group: false on both loaders",
  );
  assert.equal(
    (mmHtml.match(/createModelPack\s*\(/g) || []).length,
    1,
    "multi-model must mount createModelPack",
  );
  assert.match(mmHtml, /"onnx-community\/dfine_s_obj365-ONNX"/);
  assert.match(mmHtml, /"Xenova\/swin-tiny-patch4-window7-224"/);

  const conformance = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(conformance), []);
  if (fs.existsSync(path.join(MODEL_DIR, "_questions.json"))) {
    const critique = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "_questions.json"), "utf8"));
    assert.deepEqual(validateCritique(critique), []);
  }
  assert.equal(
    fs.existsSync(path.join(MODEL_DIR, "acceptance.json")),
    false,
    "must NOT commit acceptance.json",
  );
});
