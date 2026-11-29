// Unit, 3-mask ambiguity, geometry/convex-hull, IoU/Dice/Boundary-Dice overlap, latency budget,
// refinement trace, wild stress evaluator, OWASP CSV/JSON export, cam-guard, worker-lifecycle
// (including ImageBitmap.close() and SlimSAM terminate()), drop/paste-wiring, and static-invariant
// tests for models/sam-vit-base/. Browser-free, network-free.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  aggregateStickerBatch,
  buildStickerCsvRows,
  clamp,
  clampNormPoint,
  COMBINED_ACTUAL_MB,
  COMBINED_CATALOGUE_MB,
  compareBinaryMasks,
  computeBoundedDimensions,
  computeConvexHull,
  computeMaskMetrics,
  CONFIG_BYTES,
  DECODER_Q8_BYTES,
  DEGRADATION_MODES,
  DEVICE,
  DTYPE,
  EMBED_GRID,
  escapeCsvCell,
  evaluateWildStressProbe,
  extractBoundaryPlane,
  findPreset,
  flattenRgbaToWhiteRgb,
  formatExportCsv,
  formatExportJson,
  FP16_BYTES,
  FP32_BYTES,
  INPUT_LONGEST_EDGE,
  labelAmbiguityMasks,
  LICENSE_NAME,
  MULTI_MODEL_PRESETS,
  ONNX_REPO,
  ONNX_REVISION,
  PATCH_SIZE,
  PRACTICAL_PRESETS,
  PREPROCESSOR_BYTES,
  PRESET_IMAGES,
  Q8_BYTES,
  Q8_DISPLAY_MB,
  Q8_SIZE_MB,
  SAM_ARCHITECTURE_STAGES,
  SLIMSAM_ACTUAL_BYTES,
  SLIMSAM_ONNX_REPO,
  SLIMSAM_SIZE_MB,
  SLUG,
  STICKER_CSV_COLUMNS,
  summarizeLatencyBudget,
  summarizeRefinementTrace,
  TASK,
  UPSTREAM_MODEL,
  validateImageDimensions,
  VISION_Q8_BYTES,
  WILD_STRESS_PRESETS,
} from "../models/sam-vit-base/sam-base-core.mjs";
import {
  closeSegmentOverlays,
  createCamGuard,
  SamBaseEngine,
  SlimSamStageClient,
  wireDropZone,
  wirePasteImage,
} from "../models/sam-vit-base/sam-base-client.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");
const MODEL_DIR = path.join(ROOT, "models/sam-vit-base");

const NON_LITERAL_STAGE_PATTERNS = [
  /\bpipeline\s*\(\s*["'`][^"'`]*["'`]\s*,\s*(?!["'`)\s])/g,
  /(?<![\w$-])modelId\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
  /(?<![\w$-])model\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
  /\bfrom_?pretrained\s*\(\s*(?!["'`)\s])/gi,
];

const close = (a, b, eps = 1e-6) => Math.abs(a - b) < eps;

test("model metadata, exact ?blobs=true bytes, architecture stages, and ledgered media presets", () => {
  assert.equal(SLUG, "sam-vit-base");
  assert.equal(UPSTREAM_MODEL, "facebook/sam-vit-base");
  assert.equal(ONNX_REPO, "Xenova/sam-vit-base");
  assert.equal(ONNX_REVISION, "e9ff25bcbb89d0be0758fcdf28e91193bb7eb6e9");
  assert.equal(TASK, "mask-generation");
  assert.equal(DEVICE, "wasm");
  assert.equal(DTYPE, "q8");
  assert.equal(LICENSE_NAME, "Apache-2.0");

  assert.equal(VISION_Q8_BYTES, 101088469);
  assert.equal(DECODER_Q8_BYTES, 4903810);
  assert.equal(CONFIG_BYTES, 440);
  assert.equal(PREPROCESSOR_BYTES, 466);
  assert.equal(Q8_BYTES, 105993185);
  assert.equal(Q8_SIZE_MB, 105.99);
  assert.equal(Q8_DISPLAY_MB, 106.0);
  assert.ok(FP16_BYTES > Q8_BYTES && FP32_BYTES > FP16_BYTES);

  assert.equal(SLIMSAM_ONNX_REPO, "Xenova/slimsam-77-uniform");
  assert.equal(SLIMSAM_ACTUAL_BYTES, 25440902);
  assert.equal(SLIMSAM_SIZE_MB, 25.44);
  assert.ok(close(COMBINED_ACTUAL_MB, 131.43));
  assert.ok(close(COMBINED_CATALOGUE_MB, 146.0));

  assert.equal(INPUT_LONGEST_EDGE, 1024);
  assert.equal(PATCH_SIZE, 16);
  assert.equal(EMBED_GRID, 64);
  assert.equal(SAM_ARCHITECTURE_STAGES.length, 4);
  assert.equal(DEGRADATION_MODES.length, 4);

  const ledger = JSON.parse(
    fs.readFileSync(path.join(ROOT, "image-provenance/ledger.json"), "utf8"),
  );
  const manifest = JSON.parse(
    fs.readFileSync(path.join(ROOT, "media/manifest.json"), "utf8"),
  );
  for (
    const p of [
      ...PRESET_IMAGES,
      ...WILD_STRESS_PRESETS,
      ...PRACTICAL_PRESETS,
      ...MULTI_MODEL_PRESETS,
    ]
  ) {
    assert.ok(fs.existsSync(path.join(ROOT, p.repoPath)), `${p.repoPath} must exist on disk`);
    const entry = ledger.entries.find((e) => e.paths.includes(p.repoPath));
    assert.ok(entry, `${p.repoPath} must be recorded in image-provenance/ledger.json`);
    assert.equal(entry.rightsCleared, true, `${p.repoPath} must be rightsCleared`);
    assert.equal(
      p.creator,
      entry.provenance?.creator,
      `${p.repoPath} creator must match ledger verbatim`,
    );
    const asset = manifest.assets.find((a) => `media/${a.formats?.jpg?.path}` === p.repoPath);
    assert.ok(asset, `${p.repoPath} must exist in media/manifest.json`);
    assert.equal(
      p.creator,
      asset.creator,
      `${p.repoPath} creator must match media/manifest.json verbatim`,
    );
    assert.equal(
      p.license,
      asset.license,
      `${p.repoPath} license must match media/manifest.json verbatim`,
    );
    assert.ok(p.alt && p.creator && p.license);
  }
  assert.equal(findPreset("bicycle-object").label, "Mountain Bike");
  assert.equal(findPreset("transparent-glass").challenge, "Transparency & refraction");
  assert.equal(findPreset("missing"), null);
  assert.equal(MULTI_MODEL_PRESETS[0].id, "fashion-sneaker");
});

test("labelAmbiguityMasks, pixel prep, geometry/convex-hull metrics, and point clamping", () => {
  const labeled = labelAmbiguityMasks([0.84, 0.94, Number.NaN], [1200, 4800, 300], 100, 100);
  assert.equal(labeled.nanCount, 1);
  assert.equal(labeled.bestIndex, 1);
  assert.equal(labeled.candidates[2].tier, "Sub-part");
  assert.equal(labeled.candidates[0].tier, "Part");
  assert.equal(labeled.candidates[1].tier, "Whole");
  assert.equal(labeled.candidates[1].isBest, true);
  assert.ok(close(labeled.candidates[1].coveragePct, 48));

  assert.deepEqual(clampNormPoint({ x: -0.3, y: 1.5, label: 0 }), { x: 0, y: 1, label: 0 });
  assert.deepEqual(clampNormPoint({ x: 0.4, y: 0.6, label: 1 }), { x: 0.4, y: 0.6, label: 1 });
  assert.equal(clamp(NaN, 0, 1), 0);
  assert.equal(validateImageDimensions(1, 100).ok, false);
  assert.equal(validateImageDimensions(640, 480).ok, true);
  const b = computeBoundedDimensions(1600, 800, 960);
  assert.deepEqual({ width: b.width, height: b.height }, { width: 960, height: 480 });

  const rgba = new Uint8ClampedArray([0, 0, 0, 0, 120, 60, 30, 255]);
  assert.deepEqual([...flattenRgbaToWhiteRgb(rgba, 2, 1)], [255, 255, 255, 120, 60, 30]);

  // 10x10 mask with a 4x4 filled square at (3..6, 3..6)
  const w = 10;
  const h = 10;
  const plane = new Uint8Array(w * h);
  for (let y = 3; y <= 6; y++) {
    for (let x = 3; x <= 6; x++) plane[y * w + x] = 1;
  }
  const metrics = computeMaskMetrics(plane, w, h);
  assert.equal(metrics.area, 16);
  assert.ok(close(metrics.coveragePct, 16));
  assert.deepEqual(metrics.bbox, { x: 3, y: 3, w: 4, h: 4 });
  assert.equal(metrics.perimeter, 12);
  assert.ok(metrics.compactness > 0.5 && metrics.compactness <= 1);
  assert.equal(metrics.polygon.length, 4);
  assert.equal(extractBoundaryPlane(plane, w, h).count, 12);
  assert.equal(computeConvexHull([{ x: 0, y: 0 }, { x: 2, y: 0 }, { x: 1, y: 0 }]).length, 2);
});

test("compareBinaryMasks (IoU, Dice, Boundary Dice), refinement trace, latency budget, wild probe", () => {
  const w = 20;
  const h = 20;
  const maskA = new Uint8Array(w * h);
  const maskB = new Uint8Array(w * h);
  for (let y = 4; y < 14; y++) {
    for (let x = 4; x < 14; x++) maskA[y * w + x] = 1;
  }
  for (let y = 5; y < 15; y++) {
    for (let x = 5; x < 15; x++) maskB[y * w + x] = 1;
  }

  const same = compareBinaryMasks(maskA, maskA, w, h);
  assert.equal(same.iou, 1);
  assert.equal(same.dice, 1);
  assert.equal(same.boundaryDice, 1);

  const shifted = compareBinaryMasks(maskA, maskB, w, h, { boundaryTol: 2 });
  assert.equal(shifted.areaA, 100);
  assert.equal(shifted.areaB, 100);
  assert.equal(shifted.intersection, 81);
  assert.equal(shifted.union, 119);
  assert.ok(close(shifted.iou, 81 / 119));
  assert.ok(close(shifted.dice, 162 / 200));
  assert.equal(shifted.boundaryDice, 1); // 1px shift falls inside ±2px tolerance

  const trace = summarizeRefinementTrace([
    { score: 0.81, coveragePct: 40, decodeMs: 60 },
    { score: 0.88, coveragePct: 34, decodeMs: 55 },
    { score: 0.93, coveragePct: 26, decodeMs: 50 },
  ]);
  assert.equal(trace.stepCount, 3);
  assert.ok(close(trace.iouDelta, 0.12));
  assert.ok(close(trace.coverageDeltaPct, -14));
  assert.equal(trace.meanDecodeMs, 55);

  const budget = summarizeLatencyBudget(2500, [50, 50, 50, 50, 50]);
  assert.equal(budget.clickCount, 5);
  assert.equal(budget.meanDecodeMs, 50);
  assert.equal(budget.amortizationRatio, 50);
  assert.equal(budget.savedMs, 10000);

  const probe = evaluateWildStressProbe(
    {
      score: 0.84,
      mask: maskA,
      width: w,
      height: h,
      metrics: computeMaskMetrics(maskA, w, h),
      encodeMs: 1200,
      decodeMs: 45,
      nanCount: 0,
    },
    {
      score: 0.91,
      mask: maskB,
      width: w,
      height: h,
      metrics: computeMaskMetrics(maskB, w, h),
      decodeMs: 40,
      nanCount: 0,
    },
    WILD_STRESS_PRESETS[0],
  );
  assert.ok(close(probe.iouDelta, 0.07));
  assert.equal(probe.nanCount, 0);
  assert.ok(probe.verdict.length > 0);
});

test("sticker batch aggregation, OWASP formula-safe CSV (incl. 0 rows), and upstreamModel JSON", () => {
  const stickers = [
    {
      id: "s1",
      imageLabel: "=HYPERLINK(1).jpg",
      name: " +Citrus",
      points: [{ x: 0.5, y: 0.5, label: 1 }],
      tier: "Part",
      score: 0.9312,
      metrics: {
        area: 4200,
        coveragePct: 12.5,
        bbox: { x: 10, y: 20, w: 60, h: 70 },
        perimeter: 260,
        compactness: 0.78,
        polygon: [{ x: 10, y: 20 }, { x: 70, y: 20 }, { x: 70, y: 90 }],
      },
      decodeMs: 48,
      nanCount: 0,
    },
    {
      id: "s2",
      imageLabel: "bike.jpg",
      name: "@evil-wheel",
      points: [{ x: 0.3, y: 0.6, label: 1 }],
      tier: "Sub-part",
      score: 0.88,
      metrics: {
        area: 2100,
        coveragePct: 6.2,
        bbox: { x: 5, y: 5, w: 40, h: 50 },
        perimeter: 190,
        compactness: 0.65,
        polygon: [{ x: 5, y: 5 }, { x: 45, y: 5 }, { x: 45, y: 55 }],
      },
      decodeMs: 52,
      nanCount: 0,
    },
  ];
  const agg = aggregateStickerBatch(stickers);
  assert.equal(agg.count, 2);
  assert.equal(agg.totalAreaPx, 6300);
  assert.equal(agg.meanDecodeMs, 50);

  const rows = buildStickerCsvRows(stickers);
  const csv = formatExportCsv(rows, STICKER_CSV_COLUMNS);
  assert.ok(csv.includes("'=HYPERLINK(1).jpg"));
  assert.ok(csv.includes("' +Citrus"));
  assert.ok(csv.includes("'@evil-wheel"));
  assert.equal(escapeCsvCell("-cmd"), "'-cmd");
  assert.equal(formatExportCsv([], STICKER_CSV_COLUMNS), `${STICKER_CSV_COLUMNS.join(",")}\r\n`);

  const parsed = JSON.parse(formatExportJson({ summary: agg, rows }));
  assert.equal(parsed.upstreamModel, UPSTREAM_MODEL);
  assert.equal(parsed.onnxRepo, ONNX_REPO);
  assert.equal(parsed.onnxRevision, ONNX_REVISION);
  assert.equal(parsed.license, LICENSE_NAME);
});

test("createCamGuard aborts stale starts and stops tracks on play error and pagehide", async () => {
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
  const p = cam.start({ play: async () => {} });
  cam.stop();
  resolveFirst();
  const res = await p;
  assert.equal(res.aborted, true);
  assert.equal(stopped, 1);

  const failCam = createCamGuard({ win: fakeWin, getUserMedia: async () => makeStream() });
  await assert.rejects(
    failCam.start({
      play: async () => {
        throw new Error("Blocked autoplay");
      },
    }),
    /Blocked autoplay/,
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

test("SamBaseEngine & SlimSamStageClient FIFO lifecycle, dispose/terminate, and ImageBitmap.close()", async () => {
  let closedBitmaps = 0;
  const makeBitmap = () => ({
    close() {
      closedBitmaps += 1;
    },
  });

  class FakeSamWorker {
    constructor(mode = "base") {
      this.mode = mode;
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
        }, 4);
      } else if (msg.type === "embed") {
        setTimeout(() => {
          this.emit("message", {
            data: {
              type: "embedded",
              id: msg.id,
              imageKey: msg.imageKey || "k1",
              originalSize: [4, 4],
              reshapedSize: [1024, 1024],
              embeddingDims: [1, 256, 64, 64],
              ms: 120,
              cached: false,
            },
          });
        }, 4);
      } else if (msg.type === "segment") {
        setTimeout(() => {
          if (this.mode === "base") {
            const p = new Uint8Array(16).fill(1);
            this.emit("message", {
              data: {
                type: "result",
                id: msg.id,
                width: 4,
                height: 4,
                masks: [p, p, p],
                overlays: [makeBitmap(), makeBitmap(), makeBitmap()],
                areas: [4, 10, 16],
                scores: [0.8, 0.95, 0.7],
                bestIndex: 1,
                numMasks: 3,
                nanCount: 0,
                points: msg.points,
                ms: 18,
              },
            });
          } else {
            const p = new Uint8Array(16).fill(1);
            this.emit("message", {
              data: {
                type: "result",
                id: msg.id,
                width: 4,
                height: 4,
                mask: p,
                overlay: makeBitmap(),
                score: 0.91,
                allScores: [0.75, 0.91, 0.82],
                bestIndex: 1,
                numMasks: 3,
                area: 16,
                ms: 14,
              },
            });
          }
        }, 6);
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
  const base = new SamBaseEngine({
    workerFactory: () => {
      baseW = new FakeSamWorker("base");
      return baseW;
    },
  });
  const [l1, l2] = await Promise.all([base.load(), base.load()]);
  assert.equal(l1.sizeMB, Q8_SIZE_MB);
  assert.equal(l2.dtype, "q8");
  assert.equal(baseW.posted.filter((m) => m.type === "load").length, 1);

  const rgba = new Uint8ClampedArray(4 * 4 * 4);
  const emb = await base.embed({ rgba, width: 4, height: 4, imageKey: "img1" });
  assert.equal(emb.ms, 120);
  const seg = await base.segment({ points: [{ x: 0.5, y: 0.5, label: 1 }] });
  assert.equal(seg.bestIndex, 1);
  assert.equal(seg.candidates[1].isBest, true);
  closeSegmentOverlays(seg);
  assert.equal(closedBitmaps, 3);

  const pendingSeg = base.segment({ points: [{ x: 0.2, y: 0.2, label: 1 }] });
  base.dispose("Release");
  await assert.rejects(pendingSeg, (err) => err?.isDisposed === true);
  assert.equal(baseW.terminated, true);
  assert.equal(baseW.posted.some((m) => m.type === "dispose"), true);
  // Wait for the stale worker's delayed result message and confirm orphan ImageBitmaps are closed.
  await new Promise((r) => setTimeout(r, 15));
  assert.equal(closedBitmaps, 6);

  // SlimSAM-77 worker does NOT support type === "dispose": must terminate() cleanly without sending dispose!
  let slimW;
  const slim = new SlimSamStageClient({
    workerFactory: () => {
      slimW = new FakeSamWorker("slim");
      return slimW;
    },
  });
  await slim.load();
  await slim.embed({ dataUrl: "data:image/png;base64,AA==", imageKey: "img1" });
  const sres = await slim.segment({ points: [{ x: 0.5, y: 0.5, label: 1 }] });
  assert.equal(sres.score, 0.91);
  closeSegmentOverlays(sres);
  assert.equal(closedBitmaps, 7);

  const slimPending = slim.segment({ points: [{ x: 0.5, y: 0.5, label: 1 }] });
  slim.dispose("Release Stage 1");
  await assert.rejects(slimPending, (err) => err?.isDisposed === true);
  assert.equal(slimW.terminated, true);
  assert.equal(slimW.posted.some((m) => m.type === "dispose"), false);
});

test("wireDropZone has no stopPropagation + capture-phase cleanup; wirePasteImage respects defaultPrevented", () => {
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

test("static invariants across all 5 routes: tokens, a11y, worker epochs, literal modelIds, balanced show-code, conformance", () => {
  const routes = [
    path.join(MODEL_DIR, "index.html"),
    path.join(MODEL_DIR, "basics/index.html"),
    path.join(MODEL_DIR, "practical/index.html"),
    path.join(MODEL_DIR, "wild/index.html"),
    path.join(MODEL_DIR, "multi-model/index.html"),
  ];

  const css = fs.readFileSync(path.join(MODEL_DIR, "sam-base.css"), "utf8");
  assert.doesNotMatch(
    css,
    /#[0-9a-f]{3,8}\b/i,
    "sam-base.css must use design tokens only, zero raw hex",
  );
  assert.doesNotMatch(
    css,
    /--(?:ok|err)\b/,
    "sam-base.css must use --good/--bad, never --ok/--err",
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
    "worker.js must not override shared Transformers.js pin",
  );
  assert.equal(
    (workerSrc.match(/\bdisposeEpoch\s*\+=\s*1/g) || []).length,
    1,
    "worker.js must increment disposeEpoch in exactly one place (type === 'dispose')",
  );

  for (const modFile of ["worker.js", "sam-base-client.js", "sam-base-core.mjs"]) {
    const src = fs.readFileSync(path.join(MODEL_DIR, modFile), "utf8");
    assert.doesNotMatch(
      src,
      /@huggingface\/transformers@3\.7\.5[^\s"'`]/,
      `${modFile} must have zero punctuation directly after @huggingface/transformers@3.7.5`,
    );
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
    assert.match(html, /sam-base\.css/, `${rel} must link sam-base.css`);
    assert.match(html, /public\/image-credit\.js/, `${rel} must load public/image-credit.js`);
    assert.match(html, /wireCameraCapture/, `${rel} must wire camera capture`);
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
  assert.match(mmHtml, /"Xenova\/slimsam-77-uniform"/);
  assert.match(mmHtml, /"Xenova\/sam-vit-base"/);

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
