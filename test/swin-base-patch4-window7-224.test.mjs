// Unit, preprocessing-stats, ablation/calibration/quant, batch-triage (filter + histogram + CSV/JSON),
// OOD/corruption stress suite, synset ambiguity, Swin-Tiny vs Swin-Base comparison, cam-guard,
// worker-lifecycle, drop/paste-wiring, and static-invariant tests for
// models/swin-base-patch4-window7-224/. Browser-free, network-free.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  ABLATION_SPECS,
  aggregateBatch,
  analyzeClassification,
  analyzeSynsetAmbiguity,
  BATCH_CSV_COLUMNS,
  buildBatchCsvRows,
  buildConfidenceHistogram,
  buildPerturbationFilter,
  collectTagCounts,
  COMBINED_SIZE_MB,
  compareQuantRuns,
  compareSwinModels,
  computeBoundedDimensions,
  computeCenterCropRect,
  computePreprocessStats,
  DEVICE,
  DTYPE,
  DTYPE_OPTIONS,
  escapeCsvCell,
  evaluatePerturbation,
  filterBatchItems,
  findLabelScore,
  findPreset,
  flattenRgbaToWhiteRgb,
  formatExportCsv,
  formatExportJson,
  FP16_BYTES,
  getDtypeOption,
  LICENSE_NAME,
  MULTI_MODEL_PRESETS,
  ONNX_REPO,
  OOD_PRESET_IMAGES,
  OVERVIEW_CSV_COLUMNS,
  PRESET_IMAGES,
  Q4_BYTES,
  Q8_BYTES,
  Q8_SIZE_MB,
  shannonEntropyBits,
  SLUG,
  summarizeCalibrationCurve,
  summarizeStressSuite,
  SWIN_BASE_STAGES,
  SWIN_TINY_ONNX_REPO,
  SWIN_TINY_SIZE_MB,
  TASK,
  triageClassification,
  triageLabel,
  UPSTREAM_MODEL,
  validateImageDimensions,
  WILD_PRESETS,
  WILD_STRESS_SPECS,
} from "../models/swin-base-patch4-window7-224/swin-base-core.mjs";
import {
  createCamGuard,
  SwinBaseEngine,
  SwinTinyStageClient,
  wireDropZone,
  wirePasteImage,
} from "../models/swin-base-patch4-window7-224/swin-base-client.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");
const MODEL_DIR = path.join(ROOT, "models/swin-base-patch4-window7-224");

const NON_LITERAL_STAGE_PATTERNS = [
  /\bpipeline\s*\(\s*["'`][^"'`]*["'`]\s*,\s*(?!["'`)\s])/g,
  /(?<![\w$-])modelId\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
  /(?<![\w$-])model\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
  /\bfrom_?pretrained\s*\(\s*(?!["'`)\s])/gi,
];

const close = (a, b, eps = 1e-6) => Math.abs(a - b) < eps;

test("model metadata, exact blob sizes, [2,2,18,2] hierarchical stages, and ledgered presets", () => {
  assert.equal(SLUG, "swin-base-patch4-window7-224");
  assert.equal(UPSTREAM_MODEL, "microsoft/swin-base-patch4-window7-224");
  assert.equal(ONNX_REPO, "Xenova/swin-base-patch4-window7-224");
  assert.equal(TASK, "image-classification");
  assert.equal(DTYPE, "q8");
  assert.equal(DEVICE, "wasm");
  assert.equal(LICENSE_NAME, "Apache-2.0");
  assert.equal(Q8_BYTES, 97318614);
  assert.equal(Q8_SIZE_MB, 97.32);
  assert.equal(Q4_BYTES, 64325565);
  assert.equal(FP16_BYTES, 181953095);
  assert.equal(DTYPE_OPTIONS.length, 3);
  assert.equal(getDtypeOption("q4").file, "onnx/model_q4.onnx");
  assert.equal(getDtypeOption("fp16").file, "onnx/model_fp16.onnx");
  assert.equal(getDtypeOption("unknown").id, "q8");
  assert.deepEqual(
    SWIN_BASE_STAGES.map((s) => s.depth),
    [2, 2, 18, 2],
  );
  assert.deepEqual(
    SWIN_BASE_STAGES.map((s) => s.channels),
    [128, 256, 512, 1024],
  );
  assert.deepEqual(
    SWIN_BASE_STAGES.map((s) => s.resolution),
    [56, 28, 14, 7],
  );
  assert.equal(SWIN_TINY_ONNX_REPO, "Xenova/swin-tiny-patch4-window7-224");
  assert.equal(SWIN_TINY_SIZE_MB, 32.39);
  assert.ok(close(COMBINED_SIZE_MB, 129.71));

  const ledger = JSON.parse(
    fs.readFileSync(path.join(ROOT, "image-provenance/ledger.json"), "utf8"),
  );
  for (
    const p of [...PRESET_IMAGES, ...OOD_PRESET_IMAGES, ...WILD_PRESETS, ...MULTI_MODEL_PRESETS]
  ) {
    assert.ok(fs.existsSync(path.join(ROOT, p.repoPath)), `${p.repoPath} must exist on disk`);
    const entry = ledger.entries.find((e) => e.paths.includes(p.repoPath));
    assert.ok(entry, `${p.repoPath} must be recorded in image-provenance/ledger.json`);
    assert.equal(entry.rightsCleared, true, `${p.repoPath} must be rightsCleared`);
    assert.ok(p.alt && p.creator && p.license);
  }
  assert.equal(findPreset("obj-cat").label, "Domestic Cat");
  assert.equal(findPreset("wood-texture").domain, "OOD Texture");
  assert.equal(findPreset("missing"), null);
});

test("analyzeClassification, preprocess stats, and pixel prep helpers", () => {
  const res = analyzeClassification(
    [
      { label: "tabby", score: 0.2 },
      { label: "Egyptian cat", score: 0.65 },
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
  assert.ok(close(res.margin, 0.45));
  assert.ok(close(res.top5Mass, 1.0));
  assert.ok(res.entropyBits > 0);
  assert.equal(findLabelScore(res.all, "egyptian cat"), 0.65);
  assert.equal(shannonEntropyBits([]), 0);

  assert.equal(validateImageDimensions(0, 100).ok, false);
  assert.equal(validateImageDimensions(224, 224).ok, true);
  const bounded = computeBoundedDimensions(1600, 800, 448);
  assert.deepEqual({ width: bounded.width, height: bounded.height }, { width: 448, height: 224 });

  const rgba = new Uint8ClampedArray([0, 0, 0, 0, 100, 50, 20, 255]);
  const rgb = flattenRgbaToWhiteRgb(rgba, 2, 1);
  assert.deepEqual([...rgb], [255, 255, 255, 100, 50, 20]);

  const statsRgba = new Uint8ClampedArray(224 * 224 * 4);
  for (let i = 0; i < statsRgba.length; i += 4) {
    statsRgba[i] = 128;
    statsRgba[i + 1] = 128;
    statsRgba[i + 2] = 128;
    statsRgba[i + 3] = 255;
  }
  const stats = computePreprocessStats(statsRgba, 224, 224);
  assert.equal(stats.patchCount, 3136);
  assert.equal(stats.channels.length, 3);
  assert.ok(close(stats.channels[0].rawMean, 128 / 255));
});

test("ablation specs, calibration curve, quant comparison, and Swin-Tiny vs Swin-Base comparison", () => {
  assert.equal(ABLATION_SPECS.length, 6);
  assert.deepEqual(computeCenterCropRect(1600, 1200, 1), { x: 0, y: 0, w: 1600, h: 1200 });
  assert.deepEqual(computeCenterCropRect(1600, 1200, 0.5), { x: 500, y: 300, w: 600, h: 600 });

  const tinyRun = {
    dtype: "q8",
    ms: 165,
    analysis: analyzeClassification([
      { label: "Egyptian cat", score: 0.58 },
      { label: "tabby", score: 0.25 },
    ]),
  };
  const baseRun = {
    dtype: "q8",
    ms: 420,
    analysis: analyzeClassification([
      { label: "Egyptian cat", score: 0.78 },
      { label: "tabby", score: 0.14 },
    ]),
  };
  const mm = compareSwinModels(tinyRun, baseRun);
  assert.equal(mm.top1Agree, true);
  assert.ok(close(mm.confidenceDelta, 0.2));
  assert.ok(close(mm.marginDelta, 0.64 - 0.33));
  assert.ok(mm.latencyRatio > 2);

  const q4Run = {
    dtype: "q4",
    ms: 340,
    analysis: analyzeClassification([
      { label: "Egyptian cat", score: 0.72 },
      { label: "tabby", score: 0.16 },
    ]),
  };
  const qCmp = compareQuantRuns(baseRun, q4Run);
  assert.equal(qCmp.top1Match, true);
  assert.ok(close(qCmp.targetProbShift, -0.06));

  const curve = summarizeCalibrationCurve([
    { analysis: tinyRun.analysis },
    { analysis: baseRun.analysis },
  ]);
  assert.equal(curve.count, 2);
  assert.ok(close(curve.meanTop1, 0.68));
});

test("batch triage queue: filter, histogram, formula-safe CSV (incl. 0 rows), and JSON export", () => {
  assert.equal(triageClassification(0.7, { high: 0.55, low: 0.25 }), "high");
  assert.equal(triageClassification(0.4, { high: 0.55, low: 0.25 }), "ambiguous");
  assert.equal(triageClassification(0.15, { high: 0.55, low: 0.25 }), "low");
  assert.equal(triageLabel("high"), "High");

  const items = [
    {
      name: "=SUM(A1:A2).jpg",
      state: "done",
      ms: 410,
      nanCount: 0,
      analysis: analyzeClassification([
        { label: "Egyptian cat", score: 0.78 },
        { label: "tabby", score: 0.12 },
      ]),
    },
    {
      name: " +cmd.png",
      state: "done",
      ms: 420,
      nanCount: 1,
      analysis: analyzeClassification([
        { label: "pizza", score: 0.41 },
        { label: "plate", score: 0.29 },
      ]),
    },
    { name: "failed.jpg", state: "failed", ms: 0, nanCount: 0, analysis: null },
  ];

  const agg = aggregateBatch(items);
  assert.equal(agg.count, 2);
  assert.equal(agg.highCount, 1);
  assert.equal(agg.ambiguousCount, 1);
  assert.equal(agg.meanMs, 415);

  assert.equal(filterBatchItems(items, { tier: "high" }).length, 1);
  assert.equal(filterBatchItems(items, { query: "pizza" }).length, 1);

  const hist = buildConfidenceHistogram(items);
  assert.equal(hist.total, 2);
  assert.equal(collectTagCounts(items).length, 2);

  const rows = buildBatchCsvRows(items);
  const csv = formatExportCsv(rows, BATCH_CSV_COLUMNS);
  assert.ok(csv.includes("'=SUM(A1:A2).jpg"));
  assert.ok(csv.includes("' +cmd.png"));
  assert.equal(escapeCsvCell("@evil"), "'@evil");
  assert.equal(formatExportCsv([], OVERVIEW_CSV_COLUMNS), `${OVERVIEW_CSV_COLUMNS.join(",")}\r\n`);

  const json = JSON.parse(formatExportJson({ summary: agg, rows }));
  assert.equal(json.upstreamModel, UPSTREAM_MODEL);
  assert.equal(json.onnxRepo, ONNX_REPO);
  assert.equal(json.license, LICENSE_NAME);
});

test("wild OOD/corruption stress suite and synset ambiguity audit", () => {
  const ids = WILD_STRESS_SPECS.map((s) => s.id);
  for (
    const req of [
      "clean",
      "occ-center",
      "blur-4",
      "high-contrast",
      "invert-100",
      "sensor-noise",
      "ood-checker",
    ]
  ) {
    assert.ok(ids.includes(req), `WILD_STRESS_SPECS must include ${req}`);
  }
  assert.equal(
    buildPerturbationFilter({ contrast: 200, blur: 4, invert: 100 }),
    "contrast(200%) blur(4px) invert(100%)",
  );

  const base = analyzeClassification([
    { label: "Egyptian cat", score: 0.78 },
    { label: "tabby, tabby cat", score: 0.12 },
  ]);
  const ood = analyzeClassification([
    { label: "shower curtain", score: 0.11 },
    { label: "crossword puzzle", score: 0.09 },
    { label: "Egyptian cat", score: 0.02 },
  ]);
  const ev = evaluatePerturbation(base, ood, WILD_STRESS_SPECS[8]);
  assert.equal(ev.rankFlipped, true);
  assert.ok(ev.entropyDelta > 0);

  const sum = summarizeStressSuite([evaluatePerturbation(base, base, WILD_STRESS_SPECS[0]), ev]);
  assert.equal(sum.flipCount, 1);
  assert.ok(sum.maxEntropyBits > 1);

  const audit = analyzeSynsetAmbiguity(base);
  assert.equal(audit.siblingCount, 1);
  assert.equal(audit.status, "Decisive synset separation");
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

  const failCam = createCamGuard({ win: fakeWin, getUserMedia: async () => makeStream() });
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

  const okCam = createCamGuard({ win: fakeWin, getUserMedia: async () => makeStream() });
  await okCam.start({ play: async () => {} });
  assert.equal(okCam.isActive, true);
  listeners.get("pagehide")();
  assert.equal(okCam.isActive, false);
  assert.equal(stopped, 3);
});

test("SwinBaseEngine & SwinTinyStageClient coalesce loads, enforce FIFO, and reject dispose with isDisposed", async () => {
  class FakeWorker {
    constructor(sizeMB, label) {
      this.listeners = new Map();
      this.posted = [];
      this.terminated = false;
      this.sizeMB = sizeMB;
      this.label = label;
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
              sizeMB: this.sizeMB,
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
              scores: [{ label: this.label, score: 0.78 }, { label: "tabby", score: 0.14 }],
              nanCount: 0,
              ms: 210,
              width: msg.width,
              height: msg.height,
            },
          });
        }, 8);
      }
    }
    emit(t, evt) {
      for (const fn of this.listeners.get(t) || []) fn(evt);
    }
    terminate() {
      this.terminated = true;
    }
  }

  let baseW;
  const base = new SwinBaseEngine({
    workerFactory: () => {
      baseW = new FakeWorker(Q8_SIZE_MB, "Egyptian cat");
      return baseW;
    },
  });
  const [l1, l2] = await Promise.all([base.load(), base.load()]);
  assert.equal(l1.sizeMB, Q8_SIZE_MB);
  assert.equal(l2.dtype, "q8");
  assert.equal(baseW.posted.filter((m) => m.type === "load").length, 1);

  const rgba = new Uint8ClampedArray(4 * 4 * 4);
  const [r1, r2] = await Promise.all([
    base.classify({ rgba, width: 4, height: 4 }),
    base.classify({ rgba, width: 4, height: 4 }),
  ]);
  assert.equal(r1.analysis.top1.label, "Egyptian cat");
  assert.equal(r2.ms, 210);

  const p3 = base.classify({ rgba, width: 4, height: 4 });
  base.dispose("Release");
  await assert.rejects(p3, (err) => err?.isDisposed === true);
  assert.equal(baseW.terminated, true);

  const tiny = new SwinTinyStageClient({
    workerFactory: () => new FakeWorker(32.32, "tabby"),
  });
  const tinyReady = await tiny.load();
  assert.equal(tinyReady.sizeMB, SWIN_TINY_SIZE_MB);
  const tres = await tiny.classify({ rgba, width: 4, height: 4 });
  assert.equal(tres.analysis.top1.label, "tabby");
  tiny.dispose("done");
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

  lockedFlag = true;
  zoneListeners.get("drop")({
    preventDefault() {},
    dataTransfer: { files: [{ name: "b.jpg", type: "image/jpeg" }] },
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

  const css = fs.readFileSync(path.join(MODEL_DIR, "swin-base.css"), "utf8");
  assert.doesNotMatch(
    css,
    /#[0-9a-f]{3,8}\b/i,
    "swin-base.css must use design tokens only, zero raw hex",
  );
  assert.doesNotMatch(
    css,
    /--(?:ok|err)\b/,
    "swin-base.css must use --good/--bad, never --ok/--err",
  );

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

  for (const modFile of ["worker.js", "swin-base-client.js", "swin-base-core.mjs"]) {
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
    assert.match(html, /swin-base\.css/, `${rel} must link swin-base.css`);
    assert.match(html, /public\/image-credit\.js/, `${rel} must load public/image-credit.js`);
    assert.match(html, /wireCameraCapture/, `${rel} must wire camera capture (createCamGuard)`);
    assert.match(html, /wireDropZone/, `${rel} must wire drag-drop`);
    assert.match(html, /wirePasteImage/, `${rel} must wire paste`);
    assert.match(html, /clearInputError/, `${rel} must implement clearInputError()`);
    assert.match(html, /handleFiles/, `${rel} must implement handleFiles()`);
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
      const allLines = fs.readFileSync(targetFile, "utf8").split("\n");
      const lineCount = allLines.length;
      const start = Number(linesMatch[1]);
      const end = Number(linesMatch[2]);
      assert.ok(
        start >= 1 && end >= start && end <= lineCount,
        `${rel} data-lines ${start}-${end} out of bounds (1..${lineCount}) for ${srcMatch[1]}`,
      );
      const slice = allLines.slice(start - 1, end).join("\n");
      let braces = 0;
      let parens = 0;
      for (const ch of slice) {
        if (ch === "{") braces += 1;
        else if (ch === "}") braces -= 1;
        else if (ch === "(") parens += 1;
        else if (ch === ")") parens -= 1;
        assert.ok(
          braces >= 0 && parens >= 0,
          `${rel} unbalanced delimiter in ${srcMatch[1]}:${start}-${end}`,
        );
      }
      assert.equal(
        braces,
        0,
        `${rel} unbalanced braces (${braces}) in ${srcMatch[1]}:${start}-${end}`,
      );
      assert.equal(
        parens,
        0,
        `${rel} unbalanced parens (${parens}) in ${srcMatch[1]}:${start}-${end}`,
      );
    }
  }

  const mmHtml = fs.readFileSync(path.join(MODEL_DIR, "multi-model/index.html"), "utf8");
  assert.match(mmHtml, /<div data-model-pack><\/div>/, "multi-model must mount [data-model-pack]");
  assert.match(mmHtml, /class="stage-cards"/, "multi-model must mount .stage-cards");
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
  assert.match(mmHtml, /getSnapshot\?\.\(\)/);
  assert.match(mmHtml, /"Xenova\/swin-tiny-patch4-window7-224"/);
  assert.match(mmHtml, /"Xenova\/swin-base-patch4-window7-224"/);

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
