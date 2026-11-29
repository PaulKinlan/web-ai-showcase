// Unit, saliency-math, threshold-calibration, provenance-audit (filter + histogram + CSV/JSON),
// compression/OOD perturbation-suite, multi-model forensics, cam-guard, worker-lifecycle,
// drop/paste-wiring, and static-invariant tests for models/ai-anime-image-detector/.
// Browser-free, network-free.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  aggregateAuditQueue,
  ALL_PRESETS,
  analyzeDetection,
  analyzeForensicCombo,
  AUDIT_CSV_COLUMNS,
  buildAuditCsvRows,
  buildConfidenceHistogram,
  buildPerturbationFilter,
  COMBINED_SIZE_MB,
  computeBoundedDimensions,
  computeCenterCropRect,
  computeOcclusionGrid,
  computeOcclusionSaliency,
  DEVICE,
  DTYPE,
  escapeCsvCell,
  evaluatePerturbation,
  evaluateThresholdCalibration,
  filterAuditQueue,
  findLabelScore,
  findPreset,
  flattenRgbaToWhiteRgb,
  formatExportCsv,
  formatExportJson,
  FP16_BYTES,
  FP32_BYTES,
  INPUT_SIZE,
  LEDGERED_MEDIA_PRESETS,
  LICENSE_NAME,
  ONNX_REPO,
  OVERVIEW_CSV_COLUMNS,
  PATCH_GRID,
  PATCH_SIZE,
  PERTURBATION_SPECS,
  PROCEDURAL_ART_PLATES,
  Q4_BYTES,
  Q8_BYTES,
  Q8_SIZE_MB,
  shannonEntropyBits,
  SLUG,
  softmaxScores,
  STYLE_CANDIDATES,
  SUBJECT_CANDIDATES,
  summarizeStressSuite,
  TASK,
  TINYCLIP_ONNX_REPO,
  TINYCLIP_SIZE_MB,
  TRANSFORMERS_VERSION,
  triageProvenance,
  triageProvenanceLabel,
  UPSTREAM_MODEL,
  validateImageDimensions,
  VIT_ARCHITECTURE_STAGES,
} from "../models/ai-anime-image-detector/anime-core.mjs";
import {
  AnimeDetectorEngine,
  createCamGuard,
  TinyClipStageClient,
  wireDropZone,
  wirePasteImage,
} from "../models/ai-anime-image-detector/anime.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");
const MODEL_DIR = path.join(ROOT, "models/ai-anime-image-detector");

const NON_LITERAL_STAGE_PATTERNS = [
  /\bpipeline\s*\(\s*["'`][^"'`]*["'`]\s*,\s*(?!["'`)\s])/g,
  /(?<![\w$-])modelId\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
  /(?<![\w$-])model\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
  /\bfrom_?pretrained\s*\(\s*(?!["'`)\s])/gi,
];

const close = (a, b, eps = 1e-6) => Math.abs(a - b) < eps;

test("model metadata, exact HF blob sizes, 512x512 ViT-B/32 geometry, procedural plates, and ledgered presets", () => {
  assert.equal(SLUG, "ai-anime-image-detector");
  assert.equal(UPSTREAM_MODEL, "legekka/AI-Anime-Image-Detector-ViT");
  assert.equal(ONNX_REPO, "onnx-community/AI-Anime-Image-Detector-ViT-ONNX");
  assert.equal(TASK, "image-classification");
  assert.equal(DTYPE, "q8");
  assert.equal(DEVICE, "wasm");
  assert.equal(LICENSE_NAME, "Apache-2.0");
  assert.equal(TRANSFORMERS_VERSION, "4.3.0");
  assert.equal(INPUT_SIZE, 512);
  assert.equal(PATCH_SIZE, 32);
  assert.equal(PATCH_GRID, 16);
  assert.equal(Q8_BYTES, 88943600);
  assert.equal(Q8_SIZE_MB, Number((Q8_BYTES / 1e6).toFixed(2)));
  assert.equal(Q4_BYTES, 64013570);
  assert.equal(FP16_BYTES, 175501445);
  assert.equal(FP32_BYTES, 350657288);
  assert.equal(VIT_ARCHITECTURE_STAGES.length, 4);
  assert.equal(TINYCLIP_ONNX_REPO, "onnx-community/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M-ONNX");
  assert.equal(TINYCLIP_SIZE_MB, 24.28);
  assert.ok(close(COMBINED_SIZE_MB, 113.22));

  assert.equal(PROCEDURAL_ART_PLATES.length, 4);
  for (const plate of PROCEDURAL_ART_PLATES) {
    assert.equal(plate.kind, "procedural");
    assert.ok(plate.svg.includes("<svg") && plate.svg.includes('viewBox="0 0 512 512"'));
    assert.ok(plate.alt && plate.label);
  }

  const ledger = JSON.parse(
    fs.readFileSync(path.join(ROOT, "image-provenance/ledger.json"), "utf8"),
  );
  assert.ok(LEDGERED_MEDIA_PRESETS.length >= 4);
  for (const p of LEDGERED_MEDIA_PRESETS) {
    assert.ok(fs.existsSync(path.join(ROOT, p.repoPath)), `${p.repoPath} must exist on disk`);
    const entry = ledger.entries.find((e) => e.paths.includes(p.repoPath));
    assert.ok(entry, `${p.repoPath} must be recorded in image-provenance/ledger.json`);
    assert.equal(entry.rightsCleared, true, `${p.repoPath} must be rightsCleared`);
    assert.ok(p.alt && p.creator && p.license);
  }
  assert.equal(ALL_PRESETS.length, PROCEDURAL_ART_PLATES.length + LEDGERED_MEDIA_PRESETS.length);
  assert.equal(findPreset("plate-cel-portrait").label, "Cel Anime Portrait");
  assert.equal(findPreset("missing"), null);
});

test("analyzeDetection ranks binary scores, computes logit margin, entropy, and counts real NaNs", () => {
  const probs = softmaxScores([2.938662, -3.428481]);
  assert.equal(probs.length, 2);
  assert.ok(probs[0] > 0.99 && probs[1] < 0.01);
  assert.ok(close(probs[0] + probs[1], 1));

  const res = analyzeDetection(
    [
      { label: "real", score: probs[0] },
      { label: "ai", score: probs[1] },
      { label: "broken", score: Number.NaN },
    ],
    { logits: [2.938662, -3.428481] },
  );
  assert.equal(res.valid, true);
  assert.equal(res.nanCount, 1);
  assert.equal(res.top1.label, "real");
  assert.ok(res.realScore > 0.99);
  assert.ok(res.aiScore < 0.01);
  assert.ok(res.logitMargin < -6);
  assert.ok(res.entropyBits > 0 && res.entropyBits < 0.1);
  assert.equal(findLabelScore(res.scores, "AI"), probs[1]);
  assert.equal(findLabelScore(res.scores, "other"), 0);

  const empty = analyzeDetection([]);
  assert.equal(empty.valid, false);
  assert.equal(empty.top1, null);
  assert.equal(shannonEntropyBits([]), 0);
});

test("patch occlusion grid, signed saliency, confidence calibration, and threshold tuning", () => {
  const grid4 = computeOcclusionGrid(4, 512, 512);
  assert.equal(grid4.length, 16);
  assert.deepEqual(
    { x: grid4[0].x, y: grid4[0].y, w: grid4[0].w, h: grid4[0].h },
    { x: 0, y: 0, w: 128, h: 128 },
  );
  assert.deepEqual(
    { x: grid4[15].x, y: grid4[15].y, w: grid4[15].w, h: grid4[15].h },
    { x: 384, y: 384, w: 128, h: 128 },
  );

  const sal = computeOcclusionSaliency(0.82, "ai", [
    { ...grid4[0], aiScore: 0.78, realScore: 0.22, top1Label: "ai", top1Score: 0.78 },
    { ...grid4[5], aiScore: 0.31, realScore: 0.69, top1Label: "real", top1Score: 0.69 },
    { ...grid4[9], aiScore: 0.88, realScore: 0.12, top1Label: "ai", top1Score: 0.88 },
  ]);
  assert.equal(sal.flipCount, 1);
  assert.equal(sal.mostSensitive.index, 5);
  assert.ok(close(sal.mostSensitive.aiDrop, 0.51));
  assert.ok(close(sal.mostSensitive.importance, 1));
  assert.equal(sal.cells[1].labelFlipped, true);
  assert.ok(sal.cells[2].aiDrop < 0);

  const samples = [
    {
      state: "done",
      analysis: analyzeDetection([{ label: "ai", score: 0.92 }, { label: "real", score: 0.08 }]),
    },
    {
      state: "done",
      analysis: analyzeDetection([{ label: "ai", score: 0.54 }, { label: "real", score: 0.46 }]),
    },
    {
      state: "done",
      analysis: analyzeDetection([{ label: "real", score: 0.91 }, { label: "ai", score: 0.09 }]),
    },
  ];
  const hist = buildConfidenceHistogram(samples, { useAiProb: true });
  assert.equal(hist.total, 3);
  assert.equal(hist.bins.find((b) => b.id === "80-100").count, 1);
  assert.equal(hist.bins.find((b) => b.id === "40-60").count, 1);
  assert.equal(hist.bins.find((b) => b.id === "0-20").count, 1);

  const cal50 = evaluateThresholdCalibration(samples, 0.5);
  assert.equal(cal50.flaggedAi, 2);
  assert.equal(cal50.clearedHuman, 1);
  assert.equal(cal50.nearBoundary, 1);

  const cal70 = evaluateThresholdCalibration(samples, 0.7);
  assert.equal(cal70.flaggedAi, 1);
  assert.equal(cal70.clearedHuman, 2);
});

test("audit queue triage, filtering, formula-safe CSV (incl. 0 rows), and JSON export", () => {
  assert.equal(triageProvenance(0.85, { highAi: 0.7, lowAi: 0.3 }), "ai-flagged");
  assert.equal(triageProvenance(0.51, { highAi: 0.7, lowAi: 0.3 }), "review");
  assert.equal(triageProvenance(0.12, { highAi: 0.7, lowAi: 0.3 }), "human-clear");
  assert.equal(triageProvenanceLabel("ai-flagged"), "AI-Flagged");
  assert.equal(triageProvenanceLabel("review"), "Human Review");
  assert.equal(triageProvenanceLabel("human-clear"), "Human-Clear");

  const items = [
    {
      name: "=SUM(A1:A2).png",
      domain: "Uploaded submission",
      state: "done",
      ms: 920,
      nanCount: 0,
      analysis: analyzeDetection(
        [{ label: "ai", score: 0.88 }, { label: "real", score: 0.12 }],
        { logits: [-1.0, 0.99] },
      ),
    },
    {
      name: " +cmd.jpg",
      domain: "In-domain illustration",
      state: "done",
      ms: 880,
      nanCount: 1,
      analysis: analyzeDetection(
        [{ label: "real", score: 0.95 }, { label: "ai", score: 0.05 }],
        { logits: [1.5, -1.44] },
      ),
    },
    {
      name: "failed.png",
      domain: "Uploaded submission",
      state: "failed",
      ms: 0,
      nanCount: 0,
      analysis: null,
    },
  ];

  const agg = aggregateAuditQueue(items);
  assert.equal(agg.count, 2);
  assert.equal(agg.aiFlaggedCount, 1);
  assert.equal(agg.humanClearCount, 1);
  assert.equal(agg.reviewCount, 0);
  assert.equal(agg.meanMs, 900);

  assert.equal(filterAuditQueue(items, { tier: "ai-flagged" }).length, 1);
  assert.equal(filterAuditQueue(items, { query: "illustration" }).length, 1);
  assert.equal(filterAuditQueue(items, { query: "missing" }).length, 0);

  const rows = buildAuditCsvRows(items);
  assert.equal(rows.length, 2);
  const csv = formatExportCsv(rows, AUDIT_CSV_COLUMNS);
  assert.ok(csv.includes("'=SUM(A1:A2).png"));
  assert.ok(csv.includes("' +cmd.jpg"));
  assert.equal(escapeCsvCell("@evil"), "'@evil");
  assert.equal(escapeCsvCell("-1+1"), "'-1+1");
  assert.equal(escapeCsvCell("\tcmd"), "'\tcmd");
  assert.equal(escapeCsvCell('a,"b"'), '"a,""b"""');

  // Explicit header row emitted even on 0 rows
  assert.equal(formatExportCsv([], AUDIT_CSV_COLUMNS), `${AUDIT_CSV_COLUMNS.join(",")}\r\n`);
  assert.equal(formatExportCsv([], OVERVIEW_CSV_COLUMNS), `${OVERVIEW_CSV_COLUMNS.join(",")}\r\n`);

  const json = JSON.parse(formatExportJson({ summary: agg, rows }));
  assert.equal(json.upstreamModel, UPSTREAM_MODEL);
  assert.equal(json.onnxRepo, ONNX_REPO);
  assert.equal(json.license, LICENSE_NAME);
});

test("compression/OOD perturbation suite and Stage 1 x Stage 2 forensic guardrail", () => {
  const ids = PERTURBATION_SPECS.map((s) => s.id);
  for (
    const req of [
      "clean",
      "jpeg-q18",
      "webp-q22",
      "grayscale-lineart",
      "center-crop-60",
      "downscale-128",
      "rot-90",
      "mirror-h",
    ]
  ) {
    assert.ok(ids.includes(req), `PERTURBATION_SPECS must include ${req}`);
  }
  assert.equal(
    buildPerturbationFilter({ grayscale: 100, contrast: 155 }),
    "contrast(155%) grayscale(100%)",
  );
  assert.deepEqual(computeCenterCropRect(1600, 1200, 0.6), { x: 440, y: 240, w: 720, h: 720 });

  const base = analyzeDetection([{ label: "real", score: 0.9 }, { label: "ai", score: 0.1 }]);
  const jpeg = analyzeDetection([{ label: "ai", score: 0.65 }, { label: "real", score: 0.35 }]);
  const ev = evaluatePerturbation(base, jpeg, PERTURBATION_SPECS[1]);
  assert.equal(ev.verdictFlipped, true);
  assert.ok(close(ev.aiShift, 0.55));

  const sum = summarizeStressSuite([evaluatePerturbation(base, base, PERTURBATION_SPECS[0]), ev]);
  assert.equal(sum.flipCount, 1);
  assert.equal(sum.maxShiftRow.id, "jpeg-q18");

  const inDom = analyzeForensicCombo(
    base,
    { scores: [{ label: STYLE_CANDIDATES[0], score: 0.72 }] },
    { scores: [{ label: SUBJECT_CANDIDATES[0], score: 0.65 }] },
  );
  assert.equal(inDom.inDomain, true);
  assert.equal(inDom.guardrailStatus, "In-domain illustration");

  const outDom = analyzeForensicCombo(
    base,
    { scores: [{ label: "real-world photograph", score: 0.84 }] },
    { scores: [{ label: "human studio portrait", score: 0.79 }] },
  );
  assert.equal(outDom.inDomain, false);
  assert.equal(outDom.guardrailStatus, "Out-of-domain caution");
});

test("pixel prep, dimension guards, and alpha white-flattening", () => {
  assert.equal(validateImageDimensions(0, 100).ok, false);
  assert.equal(validateImageDimensions(512, 512).ok, true);
  const bounded = computeBoundedDimensions(1600, 800, 512);
  assert.deepEqual({ width: bounded.width, height: bounded.height }, { width: 512, height: 256 });

  const rgba = new Uint8ClampedArray([0, 0, 0, 0, 100, 50, 20, 255]);
  const rgb = flattenRgbaToWhiteRgb(rgba, 2, 1);
  assert.deepEqual([...rgb], [255, 255, 255, 100, 50, 20]);
});

test("createCamGuard aborts stale starts and cleans tracks on play error and pagehide", async () => {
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
  const ok = await okCam.start({ play: async () => {} });
  assert.equal(ok.aborted, false);
  assert.equal(okCam.isActive, true);
  listeners.get("pagehide")();
  assert.equal(okCam.isActive, false);
  assert.equal(stopped, 3);
});

test("AnimeDetectorEngine & TinyClipStageClient coalesce loads, enforce FIFO, and reject dispose with isDisposed", async () => {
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
              dtype: "q8",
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
              scores: [{ label: "real", score: 0.92 }, { label: "ai", score: 0.08 }],
              logits: [1.22, -1.22],
              nanCount: 0,
              ms: 420,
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
  const engine = new AnimeDetectorEngine({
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
  assert.equal(r1.analysis.top1.label, "real");
  assert.equal(r2.ms, 420);

  const p3 = engine.classify({ rgba, width: 4, height: 4 });
  engine.dispose("Release");
  await assert.rejects(p3, (err) => err?.isDisposed === true);
  assert.equal(workerInst.terminated, true);

  let clipWorker;
  const clip = new TinyClipStageClient({
    workerFactory: () => {
      clipWorker = new FakeWorker();
      clipWorker.postMessage = (msg) => {
        clipWorker.posted.push(msg);
        if (msg.type === "load") {
          setTimeout(
            () =>
              clipWorker.emit("message", {
                data: {
                  type: "ready",
                  device: "wasm",
                  dtype: "q8",
                  sizeMB: TINYCLIP_SIZE_MB,
                  loadId: msg.loadId,
                },
              }),
            5,
          );
        } else if (msg.type === "classify") {
          setTimeout(
            () =>
              clipWorker.emit("message", {
                data: {
                  type: "result",
                  id: msg.id,
                  labels: msg.labels,
                  scores: [0.85, 0.15],
                  ms: 80,
                },
              }),
            5,
          );
        }
      };
      return clipWorker;
    },
  });
  await clip.load();
  const cres = await clip.classify({
    rgb: new Uint8ClampedArray(4 * 4 * 3),
    width: 4,
    height: 4,
    labels: ["anime cel-shaded illustration", "real-world photograph"],
  });
  assert.equal(cres.scores[0].label, "anime cel-shaded illustration");
  clip.dispose("done");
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
    dataTransfer: { files: [{ name: "a.png", type: "image/png" }] },
  });
  assert.equal(stopped, false);
  assert.equal(dropped.length, 1);

  lockedFlag = true;
  zoneListeners.get("drop")({
    preventDefault() {},
    dataTransfer: { files: [{ name: "b.png", type: "image/png" }] },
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

test("static invariants across all 5 routes: tokens, a11y, worker 4.3.0 pin & epochs, literal modelIds, show-code lines, conformance", () => {
  const routes = [
    path.join(MODEL_DIR, "index.html"),
    path.join(MODEL_DIR, "basics/index.html"),
    path.join(MODEL_DIR, "practical/index.html"),
    path.join(MODEL_DIR, "wild/index.html"),
    path.join(MODEL_DIR, "multi-model/index.html"),
  ];

  const css = fs.readFileSync(path.join(MODEL_DIR, "anime.css"), "utf8");
  assert.doesNotMatch(
    css,
    /#[0-9a-f]{3,8}\b/i,
    "anime.css must use design tokens only, zero raw hex",
  );
  assert.doesNotMatch(css, /--(?:ok|err)\b/, "anime.css must use --good/--bad, never --ok/--err");

  const workerSrc = fs.readFileSync(path.join(MODEL_DIR, "worker.js"), "utf8");
  assert.match(
    workerSrc,
    /const TRANSFORMERS_URL = "https:\/\/cdn\.jsdelivr\.net\/npm\/@huggingface\/transformers@4\.3\.0";/,
    "worker.js must use local @huggingface/transformers@4.3.0 escape hatch",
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

  for (const modFile of ["worker.js", "anime.js", "anime-core.mjs"]) {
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
    assert.match(html, /anime\.css/, `${rel} must link anime.css`);
    assert.equal(
      (html.match(/public\/image-credit\.js/g) || []).length,
      1,
      `${rel} must load public/image-credit.js once`,
    );
    assert.doesNotMatch(html, /\.innerHTML\b/, `${rel} must not use .innerHTML`);
    assert.doesNotMatch(html, /--(?:ok|err)\b/, `${rel} must not use --ok/--err`);
    assert.doesNotMatch(
      html,
      /@huggingface\/transformers@4\.3\.0[.,:;)\]]/,
      `${rel} must have zero trailing punctuation directly after @huggingface/transformers@4.3.0`,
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
    mmHtml.indexOf("<div data-model-pack></div>") < mmHtml.indexOf('class="an-stage-cards"'),
    "multi-model must place [data-model-pack] above stage cards",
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
  assert.match(mmHtml, /getSnapshot\?\.\(\)/);
  assert.match(mmHtml, /"onnx-community\/AI-Anime-Image-Detector-ViT-ONNX"/);
  assert.match(mmHtml, /"onnx-community\/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M-ONNX"/);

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
