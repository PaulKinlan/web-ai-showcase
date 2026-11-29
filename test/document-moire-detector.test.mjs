// Unit, spatial-spectrum, synthetic-moire, occlusion-saliency, batch-screening (filter +
// histogram + OWASP CSV/JSON), wild stress probes, cam-guard, worker-lifecycle, drop/paste
// wiring, and static-invariant tests for models/document-moire-detector/. Browser-free, network-free.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  aggregateBatch,
  analyzeMoireClassification,
  applyScanlinesToRgba,
  applySyntheticMoireToRgba,
  BATCH_CSV_COLUMNS,
  BATCH_STARTER_PLATES,
  buildBatchCsvRows,
  buildMoireHistogram,
  computeBoundedDimensions,
  computeOcclusionGrid,
  computeOcclusionSaliency,
  computeSpatialSpectrum,
  DEVICE,
  DTYPE,
  DTYPE_OPTIONS,
  escapeCsvCell,
  evaluateStressProbe,
  filterBatchItems,
  findLabelScore,
  findPlate,
  flattenRgbaToWhiteRgb,
  formatExportCsv,
  formatExportJson,
  FP16_BYTES,
  FP32_BYTES,
  getDtypeOption,
  LEDGERED_PLATES,
  LICENSE_NAME,
  MOIRE_SWEEP_STEPS,
  ONNX_REPO,
  OVERVIEW_CSV_COLUMNS,
  PIPELINE_SIZE_MB,
  PPOCR_DET_MODEL_ID,
  PPOCR_SIZE_MB,
  PRESET_PLATES,
  PROCEDURAL_PLATES,
  Q4_BYTES,
  Q8_BYTES,
  Q8_SIZE_MB,
  shannonEntropyBits,
  SLUG,
  summarizeMoireSweep,
  summarizeStressLab,
  TASK,
  triageDocumentScreening,
  triageLabel,
  UPSTREAM_MODEL,
  validateImageDimensions,
  VIT_ARCHITECTURE_STAGES,
  WILD_PROBES,
} from "../models/document-moire-detector/moire-core.mjs";
import {
  createCamGuard,
  MoireEngine,
  PpOcrStageClient,
  wireDropZone,
  wirePasteImage,
} from "../models/document-moire-detector/moire.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");
const MODEL_DIR = path.join(ROOT, "models/document-moire-detector");

const NON_LITERAL_STAGE_PATTERNS = [
  /\bpipeline\s*\(\s*["'`][^"'`]*["'`]\s*,\s*(?!["'`)\s])/g,
  /(?<![\w$-])modelId\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
  /(?<![\w$-])model\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
  /\bfrom_?pretrained\s*\(\s*(?!["'`)\s])/gi,
];

const close = (a, b, eps = 1e-6) => Math.abs(a - b) < eps;

test("model metadata, exact blob sizes, ViT stages, and ledgered gallery provenance", () => {
  assert.equal(SLUG, "document-moire-detector");
  assert.equal(UPSTREAM_MODEL, "Jwalit/document-moire-detector");
  assert.equal(ONNX_REPO, "onnx-community/document-moire-detector-ONNX");
  assert.equal(TASK, "image-classification");
  assert.equal(DTYPE, "q8");
  assert.equal(DEVICE, "wasm");
  assert.equal(LICENSE_NAME, "Apache-2.0");
  assert.equal(Q8_BYTES, 22444734);
  assert.equal(Q8_SIZE_MB, Number((Q8_BYTES / 1e6).toFixed(2)));
  assert.equal(FP16_BYTES, 43602771);
  assert.equal(FP32_BYTES, 86859941);
  assert.equal(Q4_BYTES, 15207168);
  assert.equal(DTYPE_OPTIONS.length, 4);
  assert.equal(getDtypeOption("fp32").file, "onnx/model.onnx");
  assert.equal(getDtypeOption("unknown").id, "q8");
  assert.equal(VIT_ARCHITECTURE_STAGES.length, 4);
  assert.equal(PPOCR_DET_MODEL_ID, "PaddlePaddle/PP-OCRv5_mobile_det_onnx");
  assert.equal(PPOCR_SIZE_MB, 21.5);
  assert.ok(close(PIPELINE_SIZE_MB, 43.94));

  const ledger = JSON.parse(
    fs.readFileSync(path.join(ROOT, "image-provenance/ledger.json"), "utf8"),
  );
  for (const p of LEDGERED_PLATES) {
    assert.ok(fs.existsSync(path.join(ROOT, p.repoPath)), `${p.repoPath} must exist on disk`);
    const entry = ledger.entries.find((e) => e.paths.includes(p.repoPath));
    assert.ok(entry, `${p.repoPath} must be recorded in image-provenance/ledger.json`);
    assert.equal(entry.rightsCleared, true, `${p.repoPath} must be rightsCleared`);
    assert.ok(p.alt && p.creator && p.license);
  }
  assert.ok(PROCEDURAL_PLATES.length >= 4);
  assert.equal(PRESET_PLATES.length, PROCEDURAL_PLATES.length + LEDGERED_PLATES.length);
  assert.equal(BATCH_STARTER_PLATES.length, 8);
  assert.equal(findPlate("proc-invoice-clean").label, "Clean Invoice Scan");
  assert.equal(findPlate("missing"), null);
});

test("analyzeMoireClassification ranks clean vs moire, counts real NaNs, computes margin and entropy", () => {
  const res = analyzeMoireClassification([
    { label: "clean", score: 0.14 },
    { label: "moire", score: 0.86 },
    { label: "broken", score: Number.NaN },
  ]);
  assert.equal(res.valid, true);
  assert.equal(res.nanCount, 1);
  assert.equal(res.top1.label, "moire");
  assert.equal(res.isMoire, true);
  assert.ok(close(res.cleanScore, 0.14));
  assert.ok(close(res.moireScore, 0.86));
  assert.ok(close(res.margin, 0.72));
  assert.ok(res.entropyBits > 0 && res.entropyBits <= 1);
  assert.equal(findLabelScore(res.top, "CLEAN"), 0.14);
  assert.equal(findLabelScore(res.top, "absent"), 0);

  const empty = analyzeMoireClassification([]);
  assert.equal(empty.valid, false);
  assert.equal(empty.top1, null);
  assert.equal(shannonEntropyBits([]), 0);
});

test("synthetic moire interference, scanlines, and 2D DFT spatial frequency energy", () => {
  const w = 64;
  const h = 64;
  const flat = new Uint8ClampedArray(w * h * 4);
  for (let i = 0; i < flat.length; i += 4) {
    flat[i] = 240;
    flat[i + 1] = 240;
    flat[i + 2] = 240;
    flat[i + 3] = 255;
  }
  const specFlat = computeSpatialSpectrum(flat, w, h, { size: 32 });
  assert.equal(specFlat.highFreqRatio, 0);

  const moired = applySyntheticMoireToRgba(flat, w, h, { strength: 0.9, freq: 1.5 });
  const specMoire = computeSpatialSpectrum(moired, w, h, { size: 32 });
  assert.ok(specMoire.maxLog > specFlat.maxLog);
  assert.ok(specMoire.highFreqRatio + specMoire.midFreqRatio > 0.25);

  const localized = applySyntheticMoireToRgba(flat, w, h, { strength: 0.9, localized: true });
  assert.equal(localized[0], 240); // far corner untouched by centered Gaussian mask

  const scanned = applyScanlinesToRgba(flat, w, h, { strength: 0.7, pitch: 3 });
  assert.notEqual(scanned[4], scanned[w * 4 + 4]);
});

test("occlusion grid, saliency calculation, and moire sweep summary", () => {
  const grid = computeOcclusionGrid(4, 224, 224);
  assert.equal(grid.length, 16);
  assert.deepEqual(
    { x: grid[0].x, y: grid[0].y, w: grid[0].w, h: grid[0].h },
    { x: 0, y: 0, w: 56, h: 56 },
  );

  const sal = computeOcclusionSaliency(0.92, "moire", [
    { ...grid[0], targetScore: 0.88, top1Label: "moire", top1Score: 0.88 },
    { ...grid[5], targetScore: 0.35, top1Label: "clean", top1Score: 0.65 },
  ]);
  assert.equal(sal.flipCount, 1);
  assert.equal(sal.mostCritical.index, 5);
  assert.ok(close(sal.mostCritical.drop, 0.57));
  assert.ok(close(sal.mostCritical.importance, 1));

  assert.deepEqual([...MOIRE_SWEEP_STEPS], [0, 0.2, 0.4, 0.6, 0.8, 1]);
  const sweepSummary = summarizeMoireSweep([
    {
      strength: 0,
      analysis: analyzeMoireClassification([{ label: "clean", score: 0.85 }, {
        label: "moire",
        score: 0.15,
      }]),
    },
    {
      strength: 0.4,
      analysis: analyzeMoireClassification([{ label: "clean", score: 0.42 }, {
        label: "moire",
        score: 0.58,
      }]),
    },
    {
      strength: 0.8,
      analysis: analyzeMoireClassification([{ label: "clean", score: 0.04 }, {
        label: "moire",
        score: 0.96,
      }]),
    },
  ]);
  assert.ok(close(sweepSummary.cleanStart, 0.85));
  assert.equal(sweepSummary.flipStrength, 0.4);
  assert.ok(close(sweepSummary.peakMoireScore, 0.96));
});

test("batch KYC screening: triage, filter, histogram, OWASP CSV (incl. 0 rows), and JSON export", () => {
  assert.equal(triageDocumentScreening(0.8, 0.5), "quarantine");
  assert.equal(triageDocumentScreening(0.4, 0.5), "review");
  assert.equal(triageDocumentScreening(0.1, 0.5), "clean");
  assert.equal(triageLabel("clean"), "Authentic Clean");
  assert.equal(triageLabel("review"), "Needs Review");
  assert.equal(triageLabel("quarantine"), "Quarantined (Moire)");

  const items = [
    {
      name: "=SUM(A1:A2).jpg",
      domain: "Clean Scan",
      state: "done",
      ms: 190,
      nanCount: 0,
      analysis: analyzeMoireClassification([
        { label: "clean", score: 0.88 },
        { label: "moire", score: 0.12 },
      ]),
    },
    {
      name: " +cmd.png",
      domain: "Screen Recapture",
      state: "done",
      ms: 210,
      nanCount: 1,
      analysis: analyzeMoireClassification([
        { label: "clean", score: 0.04 },
        { label: "moire", score: 0.96 },
      ]),
    },
    { name: "failed.jpg", domain: "Uploaded", state: "failed", ms: 0, nanCount: 0, analysis: null },
  ];

  const agg = aggregateBatch(items, 0.5);
  assert.equal(agg.count, 2);
  assert.equal(agg.cleanCount, 1);
  assert.equal(agg.reviewCount, 0);
  assert.equal(agg.quarantineCount, 1);
  assert.equal(agg.meanMs, 200);

  assert.equal(filterBatchItems(items, { tier: "quarantine", quarantineThreshold: 0.5 }).length, 1);
  assert.equal(filterBatchItems(items, { query: "screen" }).length, 1);
  assert.equal(filterBatchItems(items, { query: "missing" }).length, 0);

  const hist = buildMoireHistogram(items);
  assert.equal(hist.total, 2);
  assert.equal(hist.bins.find((b) => b.id === "0-20").count, 1);
  assert.equal(hist.bins.find((b) => b.id === "80-100").count, 1);

  const rows = buildBatchCsvRows(items, 0.5);
  assert.equal(rows.length, 2);
  const csv = formatExportCsv(rows, BATCH_CSV_COLUMNS);
  assert.ok(csv.includes("'=SUM(A1:A2).jpg"));
  assert.ok(csv.includes("' +cmd.png"));
  assert.equal(escapeCsvCell("@evil"), "'@evil");
  assert.equal(escapeCsvCell("-1+1"), "'-1+1");
  assert.equal(escapeCsvCell("\tcmd"), "'\tcmd");

  const emptyCsv = formatExportCsv([], BATCH_CSV_COLUMNS);
  assert.equal(emptyCsv, `${BATCH_CSV_COLUMNS.join(",")}\r\n`);
  const emptyOverviewCsv = formatExportCsv([], OVERVIEW_CSV_COLUMNS);
  assert.equal(emptyOverviewCsv, `${OVERVIEW_CSV_COLUMNS.join(",")}\r\n`);

  const json = JSON.parse(formatExportJson({ summary: agg, rows }));
  assert.equal(json.upstreamModel, UPSTREAM_MODEL);
  assert.equal(json.onnxRepo, ONNX_REPO);
  assert.equal(json.license, LICENSE_NAME);
});

test("wild stress probes, pixel prep, and dimension validation", () => {
  const ids = WILD_PROBES.map((s) => s.id);
  for (
    const required of [
      "baseline",
      "jpeg-q25",
      "jpeg-q10",
      "blur-2",
      "downscale-112",
      "scanlines-h",
      "localized-moire",
    ]
  ) {
    assert.ok(ids.includes(required), `WILD_PROBES must include ${required}`);
  }
  const base = analyzeMoireClassification([{ label: "clean", score: 0.8 }, {
    label: "moire",
    score: 0.2,
  }]);
  const blurred = analyzeMoireClassification([{ label: "clean", score: 0.35 }, {
    label: "moire",
    score: 0.65,
  }]);
  const ev = evaluateStressProbe(base, blurred, WILD_PROBES[1]);
  assert.equal(ev.flipped, true);
  assert.ok(close(ev.moireDelta, 0.45));

  const sum = summarizeStressLab([evaluateStressProbe(base, base, WILD_PROBES[0]), ev]);
  assert.equal(sum.probeCount, 1);
  assert.equal(sum.flipCount, 1);

  assert.equal(validateImageDimensions(0, 100).ok, false);
  const bounded = computeBoundedDimensions(1600, 800, 800);
  assert.deepEqual({ width: bounded.width, height: bounded.height }, { width: 800, height: 400 });

  const rgb = flattenRgbaToWhiteRgb(new Uint8ClampedArray([0, 0, 0, 0, 100, 50, 20, 255]), 2, 1);
  assert.deepEqual([...rgb], [255, 255, 255, 100, 50, 20]);
});

test("createCamGuard aborts stale starts and cleans tracks on play error and pagehide", async () => {
  const listeners = new Map();
  const fakeWin = {
    addEventListener(t, fn) {
      listeners.set(t, fn);
    },
    removeEventListener(t) {
      listeners.delete(t);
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

  const failCam = createCamGuard({ win: fakeWin, getUserMedia: async () => makeStream() });
  await assert.rejects(
    failCam.start({
      play: async () => {
        throw new Error("Autoplay blocked");
      },
    }),
    /Autoplay blocked/,
  );
  assert.equal(stopped, 2);

  const okCam = createCamGuard({ win: fakeWin, getUserMedia: async () => makeStream() });
  await okCam.start({ play: async () => {} });
  assert.equal(okCam.isActive, true);
  listeners.get("pagehide")();
  assert.equal(okCam.isActive, false);
  assert.equal(stopped, 3);
});

test("MoireEngine & PpOcrStageClient coalesce loads, enforce FIFO, and reject dispose with isDisposed", async () => {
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
              scores: [{ label: "clean", score: 0.78 }, { label: "moire", score: 0.22 }],
              nanCount: 0,
              ms: 180,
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
  const engine = new MoireEngine({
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
  const p1 = engine.classify({ rgba, width: 4, height: 4 });
  const p2 = engine.classify({ rgba, width: 4, height: 4 });
  assert.equal(workerInst.posted.filter((m) => m.type === "classify").length, 1);
  const [r1, r2] = await Promise.all([p1, p2]);
  assert.equal(r1.analysis.top1.label, "clean");
  assert.equal(r2.ms, 180);

  const p3 = engine.classify({ rgba, width: 4, height: 4 });
  engine.dispose("Release");
  await assert.rejects(p3, (err) => err?.isDisposed === true);
  assert.equal(workerInst.terminated, true);

  let ocrWorker;
  const ocr = new PpOcrStageClient({
    workerFactory: () => {
      ocrWorker = new FakeWorker();
      ocrWorker.postMessage = (msg) => {
        ocrWorker.posted.push(msg);
        if (msg.type === "load") {
          setTimeout(
            () =>
              ocrWorker.emit("message", {
                data: { type: "ready", device: "wasm", dictSize: 18383 },
              }),
            5,
          );
        } else if (msg.type === "run") {
          setTimeout(() => {
            ocrWorker.emit("message", {
              data: {
                type: "result",
                id: msg.id,
                lines: [{
                  text: "INVOICE #4092",
                  recScore: 0.98,
                  detScore: 0.91,
                  recMs: 22,
                  points: [],
                }],
                totalMs: 140,
              },
            });
          }, 5);
        }
      };
      return ocrWorker;
    },
  });
  await ocr.load();
  const ores = await ocr.recognize({ width: 100, height: 100, close() {} });
  assert.equal(ores.lines[0].text, "INVOICE #4092");
  ocr.dispose("done");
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
  winListeners.get("drop:true")({});
  assert.equal(classes.has("is-drag"), false);

  let stopped = false;
  zoneListeners.get("drop")({
    preventDefault() {},
    stopPropagation() {
      stopped = true;
    },
    dataTransfer: { files: [{ name: "doc.jpg", type: "image/jpeg" }] },
  });
  assert.equal(stopped, false);
  assert.equal(dropped.length, 1);

  lockedFlag = true;
  zoneListeners.get("drop")({
    preventDefault() {},
    dataTransfer: { files: [{ name: "doc2.jpg", type: "image/jpeg" }] },
  });
  assert.equal(rejected.at(-1).locked, true);
  unwireDrop();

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

  const css = fs.readFileSync(path.join(MODEL_DIR, "moire.css"), "utf8");
  assert.doesNotMatch(
    css,
    /#[0-9a-f]{3,8}\b/i,
    "moire.css must use design tokens only, zero raw hex",
  );
  assert.doesNotMatch(css, /--(?:ok|err)\b/, "moire.css must use --good/--bad, never --ok/--err");

  const workerSrc = fs.readFileSync(path.join(MODEL_DIR, "worker.js"), "utf8");
  assert.match(
    workerSrc,
    /https:\/\/cdn\.jsdelivr\.net\/npm\/@huggingface\/transformers@4\.3\.0/,
    "worker.js must pin local @huggingface/transformers@4.3.0",
  );
  assert.doesNotMatch(
    workerSrc,
    /@huggingface\/transformers@4\.3\.0[.,:;)\]]/,
    "worker.js must have zero trailing punctuation directly after @huggingface/transformers@4.3.0",
  );
  assert.equal(
    (workerSrc.match(/\bdisposeEpoch\s*\+=\s*1/g) || []).length,
    1,
    "worker.js must increment disposeEpoch in exactly one place (type === 'dispose')",
  );

  for (const modFile of ["worker.js", "moire.js", "moire-core.mjs"]) {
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
    assert.match(html, /moire\.css/, `${rel} must link moire.css`);
    assert.match(html, /public\/image-credit\.js/, `${rel} must load public/image-credit.js`);
    assert.doesNotMatch(html, /\.innerHTML\b/, `${rel} must not use .innerHTML`);
    assert.doesNotMatch(html, /--(?:ok|err)\b/, `${rel} must not use --ok/--err`);
    assert.doesNotMatch(
      html,
      /@huggingface\/transformers@4\.3\.0[.,:;)\]]/,
      `${rel} must have zero punctuation directly after @huggingface/transformers@4.3.0`,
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
  assert.ok(
    mmHtml.indexOf("<div data-model-pack></div>") < mmHtml.indexOf('class="dm-stage-cards"'),
    "multi-model must place [data-model-pack] ABOVE .dm-stage-cards",
  );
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
  assert.match(mmHtml, /s1ReleasedAt\s*=\s*-Infinity/);
  assert.match(mmHtml, /s2ReleasedAt\s*=\s*-Infinity/);
  assert.match(mmHtml, /"onnx-community\/document-moire-detector-ONNX"/);
  assert.match(mmHtml, /"PaddlePaddle\/PP-OCRv5_mobile_det_onnx"/);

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
