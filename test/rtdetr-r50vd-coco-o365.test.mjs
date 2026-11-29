// Unit, calibration, stride profile, top-K ablation, aspect/scale breakdown, batch audit + area
// coverage, robustness probe IoU/confidence drift, O365-vs-COCO comparison, cam-guard, worker
// lifecycle, drop/paste wiring, and static-invariant (including vm.Script-balanced show-code
// data-lines) tests for models/rtdetr-r50vd-coco-o365/. Browser-free, network-free.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";

import {
  aggregateInventory,
  areaBreakdown,
  aspectBucket,
  auditDuplicateOverlaps,
  BACKBONE_DEPTHS,
  boxAspectBreakdown,
  buildProbeFilter,
  canonicalCocoName,
  clampBox,
  COCO_LABELS,
  cocoCategoryId,
  COMBINED_SIZE_MB,
  compareDetectorRuns,
  computeBoundedDimensions,
  DETECTION_FLOOR,
  DEVICE,
  DTYPE,
  ENCODER_HIDDEN_DIM,
  escapeCsvCell,
  FEAT_STRIDES,
  filterDetections,
  flattenRgbaToWhiteRgb,
  formatCocoJson,
  formatComparisonJson,
  formatDetectionsCsv,
  formatDetectionsJson,
  formatInventoryCsv,
  greedyNms,
  groupForLabel,
  LICENSE,
  matchProbeDetections,
  normalizeDetections,
  NUM_CLASSES,
  NUM_QUERIES,
  ONNX_FILE,
  ONNX_INT8_FILE,
  ONNX_REPO,
  PAPER_BENCHMARKS,
  SAMPLE_PHOTOS,
  SIZE_BYTES,
  SIZE_MB,
  SLUG,
  STAGE2_REPO,
  STAGE2_SIZE_MB,
  STAGE2_UPSTREAM,
  strideQueryProfile,
  summarizeClassCounts,
  summarizeConfidenceHistogram,
  summarizeQueue,
  TASK,
  thresholdSweep,
  topKQueryAblation,
  UPSTREAM_MODEL,
  validateImageDimensions,
  WILD_DEGRADATION_PROBES,
} from "../models/rtdetr-r50vd-coco-o365/rtdetr-r50-o365-core.mjs";
import {
  createCamGuard,
  RtDetrR50CocoStageClient,
  RtDetrR50O365Engine,
  wireDropZone,
  wirePasteImage,
} from "../models/rtdetr-r50vd-coco-o365/rtdetr-r50-o365-client.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");
const MODEL_DIR = path.join(ROOT, "models/rtdetr-r50vd-coco-o365");

const NON_LITERAL_STAGE_PATTERNS = [
  /\bpipeline\s*\(\s*["'`][^"'`]*["'`]\s*,\s*(?!["'`)\s])/g,
  /(?<![\w$-])modelId\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
  /(?<![\w$-])model\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
  /\bfrom_?pretrained\s*\(\s*(?!["'`)\s])/gi,
];

const close = (a, b, eps = 1e-6) => Math.abs(a - b) < eps;

test("grounded metadata, backbone depths, paper benchmarks, and zero-person ledgered samples", () => {
  assert.equal(SLUG, "rtdetr-r50vd-coco-o365");
  assert.equal(UPSTREAM_MODEL, "PekingU/rtdetr_r50vd_coco_o365");
  assert.equal(ONNX_REPO, "onnx-community/rtdetr_r50vd_coco_o365");
  assert.equal(ONNX_FILE, "onnx/model_quantized.onnx");
  assert.equal(ONNX_INT8_FILE, "onnx/model_int8.onnx");
  assert.equal(TASK, "object-detection");
  assert.equal(DTYPE, "q8");
  assert.equal(DEVICE, "wasm");
  assert.equal(LICENSE, "Apache-2.0");
  assert.equal(SIZE_BYTES, 45_463_461);
  assert.equal(SIZE_MB, 45.46);
  assert.deepEqual(BACKBONE_DEPTHS, [3, 4, 6, 3]);
  assert.deepEqual(FEAT_STRIDES, [8, 16, 32]);
  assert.equal(ENCODER_HIDDEN_DIM, 256);
  assert.equal(NUM_QUERIES, 300);
  assert.equal(NUM_CLASSES, 80);
  assert.equal(COCO_LABELS.length, 80);
  assert.equal(canonicalCocoName("tvmonitor"), "tv");
  assert.equal(cocoCategoryId("sofa"), 63);
  assert.equal(groupForLabel("pottedplant"), "furniture");
  assert.equal(PAPER_BENCHMARKS.length, 5);
  assert.equal(PAPER_BENCHMARKS.find((b) => b.id === "r50-o365")?.ap, 55.3);
  assert.equal(STAGE2_UPSTREAM, "PekingU/rtdetr_r50vd");
  assert.equal(STAGE2_REPO, "onnx-community/rtdetr_r50vd");
  assert.equal(STAGE2_SIZE_MB, 45.46);
  assert.ok(close(COMBINED_SIZE_MB, 90.92));

  const ledger = JSON.parse(
    fs.readFileSync(path.join(ROOT, "image-provenance/ledger.json"), "utf8"),
  );
  for (const s of SAMPLE_PHOTOS) {
    assert.ok(fs.existsSync(path.join(ROOT, s.path)), `${s.path} must exist on disk`);
    const entry = ledger.entries.find((e) => e.paths.includes(s.path));
    assert.ok(entry, `${s.path} must be in image-provenance/ledger.json`);
    assert.equal(entry.rightsCleared, true, `${s.path} must be rightsCleared`);
    assert.equal(entry.depictsPeople, false, `${s.path} must be zero-person (depictsPeople=false)`);
    assert.equal(
      s.creator,
      entry.provenance.creator,
      `${s.path} creator must match image-provenance/ledger.json verbatim`,
    );
    assert.equal(
      s.license,
      entry.provenance.license,
      `${s.path} license must match image-provenance/ledger.json verbatim`,
    );
    assert.ok(s.alt && s.creator && s.license);
  }
});

test("pixel validation, normalization, histogram, stride profile, top-K ablation, aspect & scale", () => {
  assert.equal(validateImageDimensions(0, 100).ok, false);
  assert.equal(validateImageDimensions(640, 480).ok, true);
  assert.deepEqual(computeBoundedDimensions(1600, 800, 1280), {
    width: 1280,
    height: 640,
    scale: 0.8,
  });
  const rgb = flattenRgbaToWhiteRgb(new Uint8ClampedArray([0, 0, 0, 0, 10, 20, 30, 255]), 2, 1);
  assert.deepEqual([...rgb], [255, 255, 255, 10, 20, 30]);

  const raw = [
    { label: "bed", score: 0.92, box: { xmin: 10, ymin: 20, xmax: 410, ymax: 320 } },
    { label: "chair", score: 0.65, box: { xmin: 420, ymin: 100, xmax: 500, ymax: 260 } },
    { label: "cup", score: 0.44, box: { xmin: 50, ymin: 50, xmax: 70, ymax: 75 } },
    { label: "chair", score: 0.22, box: { xmin: 422, ymin: 102, xmax: 498, ymax: 258 } },
    { label: "bad", score: Number.NaN, box: { xmin: 0, ymin: 0, xmax: 10, ymax: 10 } },
  ];
  const norm = normalizeDetections(raw, 640, 480);
  assert.equal(norm.length, 4);
  assert.equal(norm[0].label, "bed");
  assert.equal(norm[0].index, 0);

  const hist = summarizeConfidenceHistogram(norm);
  assert.equal(hist.total, 4);
  assert.equal(hist.bins.find((b) => b.id === "0.90-1.00").count, 1);
  assert.equal(hist.bins.find((b) => b.id === "0.60-0.75").count, 1);

  const strides = strideQueryProfile(filterDetections(norm, { threshold: 0.4 }), 640, 480);
  assert.equal(strides.length, 3);
  assert.equal(strides.find((s) => s.id === "stride-8").count, 1);
  assert.equal(strides.find((s) => s.id === "stride-32").count, 2);

  const topK = topKQueryAblation(norm, { threshold: 0.4, kValues: [2, 4] });
  assert.equal(topK[0].survivingCount, 2);
  assert.equal(topK[1].survivingCount, 3);

  assert.equal(aspectBucket(100, 200), "portrait");
  assert.equal(aspectBucket(100, 100), "square");
  assert.equal(aspectBucket(130, 100), "landscape");
  assert.equal(aspectBucket(200, 100), "wide");
  const asp = boxAspectBreakdown(norm);
  assert.equal(asp.landscape.count, 1);
  assert.equal(asp.portrait.count, 3);

  const area = areaBreakdown(norm, 640, 480);
  assert.equal(area.small.count, 1);
  assert.equal(area.large.count, 3);

  const dupAudit = auditDuplicateOverlaps(norm, { iouThresh: 0.5 });
  assert.equal(dupAudit.sameClassPairs, 1);
  assert.equal(dupAudit.nmsWouldRemove, 1);
  assert.equal(greedyNms(norm, 0.5).kept.length, 3);
  assert.equal(thresholdSweep(norm, { from: 0.2, to: 0.8, step: 0.3 }).length, 3);

  const counts = summarizeClassCounts(filterDetections(norm, { threshold: 0.4 }), 640, 480);
  assert.equal(counts.length, 3);
  assert.ok(counts[0].areaPct > 0);
  assert.deepEqual(
    clampBox({ xmin: -5, ymin: 0, xmax: 700, ymax: 500 }, 640, 480).wasClamped,
    true,
  );
});

test("robustness probe matcher, O365 vs COCO comparison, batch inventory, and OWASP-safe exports", () => {
  assert.equal(
    buildProbeFilter({ blurPx: 3, brightnessPct: 45, contrastPct: 92 }),
    "brightness(45%) contrast(92%) blur(3.0px)",
  );
  assert.equal(WILD_DEGRADATION_PROBES.length, 7);

  const base = normalizeDetections(
    [
      { label: "bed", score: 0.9, box: { xmin: 100, ymin: 100, xmax: 300, ymax: 300 } },
      { label: "cup", score: 0.5, box: { xmin: 20, ymin: 20, xmax: 40, ymax: 40 } },
    ],
    640,
    480,
  );
  const degraded = normalizeDetections(
    [
      { label: "bed", score: 0.82, box: { xmin: 105, ymin: 100, xmax: 300, ymax: 300 } },
      { label: "vase", score: 0.41, box: { xmin: 400, ymin: 300, xmax: 440, ymax: 360 } },
    ],
    640,
    480,
  );
  const pm = matchProbeDetections(base, degraded, { minIou: 0.3 });
  assert.equal(pm.matchedCount, 1);
  assert.equal(pm.missedCount, 1);
  assert.equal(pm.spuriousCount, 1);
  assert.ok(close(pm.recallRetention, 0.5));
  assert.ok(pm.meanIou > 0.9);
  assert.ok(close(pm.meanConfDrift, -0.08));

  const cmp = compareDetectorRuns(base, degraded, { iouThresh: 0.4 });
  assert.equal(cmp.matchedCount, 1);
  assert.equal(cmp.o365OnlyCount, 1);
  assert.equal(cmp.cocoOnlyCount, 1);
  assert.equal(cmp.o365SmallCount, 1);
  assert.equal(cmp.cocoSmallCount, 0);

  const queue = [
    {
      name: "=SUM(A1:A2).jpg",
      width: 640,
      height: 480,
      status: "done",
      ms: 1900,
      detections: base,
    },
    { name: "cancelled.jpg", width: 640, height: 480, status: "cancelled", ms: 0, detections: [] },
  ];
  const qsum = summarizeQueue(queue);
  assert.equal(qsum.done, 1);
  assert.equal(qsum.cancelled, 1);
  assert.equal(qsum.meanMs, 1900);

  const inv = aggregateInventory(queue, { threshold: 0.4, targets: ["bed", "pizza"] });
  assert.equal(inv.totalObjects, 2);
  assert.equal(inv.checklist.find((c) => c.label === "bed").found, true);
  assert.equal(inv.checklist.find((c) => c.label === "pizza").found, false);

  const dupNameInv = aggregateInventory([
    { id: 1, name: "snap.png", width: 640, height: 480, status: "done", detections: base },
    { id: 2, name: "snap.png", width: 640, height: 480, status: "done", detections: base },
  ], { threshold: 0.4 });
  assert.equal(dupNameInv.classes.find((c) => c.label === "bed").images, 2);

  const csv = formatDetectionsCsv(inv.perImage, { threshold: 0.4 });
  assert.ok(csv.includes("'=SUM(A1:A2).jpg"));
  assert.equal(escapeCsvCell("@evil"), "'@evil");
  const invCsv = formatInventoryCsv(inv);
  assert.ok(invCsv.includes("bed"));

  const detJson = JSON.parse(formatDetectionsJson(inv.perImage, { threshold: 0.4 }));
  assert.equal(detJson.upstreamModel, UPSTREAM_MODEL);
  assert.equal(detJson.model, ONNX_REPO);
  const cocoJson = JSON.parse(formatCocoJson(inv.perImage, { threshold: 0.4 }));
  assert.equal(cocoJson.info.upstreamModel, UPSTREAM_MODEL);
  const cmpJson = JSON.parse(formatComparisonJson({ image: "obj-room" }));
  assert.equal(cmpJson.upstreamModel, UPSTREAM_MODEL);
  assert.equal(cmpJson.stage2UpstreamModel, STAGE2_UPSTREAM);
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
      new Promise((r) => {
        resolveFirst = () => r(makeStream());
      }),
  });
  const p = cam.start({ play: async () => {} });
  cam.stop();
  resolveFirst();
  assert.equal((await p).aborted, true);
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

test("RtDetrR50O365Engine & RtDetrR50CocoStageClient coalesce loads, enforce FIFO, and reject dispose with isDisposed", async () => {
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
            data: { type: "ready", device: "wasm", dtype: "q8", loadId: msg.loadId },
          });
        }, 5);
      } else if (msg.type === "detect") {
        setTimeout(() => {
          this.emit("message", {
            data: {
              type: "result",
              id: msg.id,
              detections: [{
                label: "bed",
                score: 0.9,
                box: { xmin: 1, ymin: 2, xmax: 30, ymax: 40 },
              }],
              nanCount: 0,
              ms: 123,
              floor: DETECTION_FLOOR,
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

  let w1;
  const o365 = new RtDetrR50O365Engine({
    workerFactory: () => {
      w1 = new FakeWorker();
      return w1;
    },
  });
  await Promise.all([o365.load(), o365.load()]);
  assert.equal(w1.posted.filter((m) => m.type === "load").length, 1);

  const rgb = new Uint8ClampedArray(4 * 4 * 3);
  const [a, b] = await Promise.all([
    o365.detect({ rgb, width: 4, height: 4 }),
    o365.detect({ rgb, width: 4, height: 4 }),
  ]);
  assert.equal(a.detections[0].label, "bed");
  assert.equal(b.ms, 123);

  const pending = o365.detect({ rgb, width: 4, height: 4 });
  o365.dispose("Release");
  await assert.rejects(pending, (err) => err?.isDisposed === true);
  assert.equal(w1.terminated, true);

  const coco = new RtDetrR50CocoStageClient({ workerFactory: () => new FakeWorker() });
  await coco.load();
  const cocoRes = await coco.detect({ rgb, width: 4, height: 4 });
  assert.equal(cocoRes.detections[0].label, "bed");
  coco.dispose("done");
});

test("wireDropZone & wirePasteImage handle lock rejection, capture cleanup, and defaultPrevented", () => {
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
  let locked = false;
  const got = [];
  const rej = [];
  const unwire = wireDropZone(zone, input, (f) => got.push(...f), {
    isLocked: () => locked,
    onReject: (msg, meta) => rej.push({ msg, ...meta }),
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
    dataTransfer: { files: [{ name: "x.jpg", type: "image/jpeg" }] },
  });
  assert.equal(stopped, false);
  assert.equal(got.length, 1);

  locked = true;
  zoneListeners.get("drop")({
    preventDefault() {},
    dataTransfer: { files: [{ name: "y.jpg", type: "image/jpeg" }] },
  });
  assert.equal(rej.at(-1).locked, true);
  unwire();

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
        getAsFile: () => ({ name: "skip.png", type: "image/png" }),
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

test("static invariants across all 5 routes: tokens, a11y, worker epochs, literal modelIds, vm.Script show-code lines, conformance", () => {
  const routes = [
    path.join(MODEL_DIR, "index.html"),
    path.join(MODEL_DIR, "basics/index.html"),
    path.join(MODEL_DIR, "practical/index.html"),
    path.join(MODEL_DIR, "wild/index.html"),
    path.join(MODEL_DIR, "multi-model/index.html"),
  ];

  const css = fs.readFileSync(path.join(MODEL_DIR, "rtdetr-r50-o365.css"), "utf8");
  assert.doesNotMatch(css, /#[0-9a-f]{3,8}\b/i, "rtdetr-r50-o365.css must have zero raw hex");
  assert.doesNotMatch(
    css,
    /--(?:ok|err)\b/,
    "rtdetr-r50-o365.css must use --good/--bad, never --ok/--err",
  );
  assert.match(
    css,
    /\[hidden\]\s*\{\s*display:\s*none\s*!important;\s*\}/,
    "rtdetr-r50-o365.css must enforce [hidden] { display: none !important; }",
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
    "worker.js must increment disposeEpoch in exactly one place",
  );
  assert.match(workerSrc, /instance\.dispose\?\.\(\)/);
  assert.match(workerSrc, /instance\.model\?\.dispose\?\.\(\)/);

  for (const modFile of ["worker.js", "rtdetr-r50-o365-client.js", "rtdetr-r50-o365-core.mjs"]) {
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
      `${rel} missing <main id="content" tabindex="-1">`,
    );
    assert.match(html, /<nav class="crumbs"/, `${rel} missing nav.crumbs`);
    assert.match(html, /<nav class="ladder-nav"/, `${rel} missing nav.ladder-nav`);
    assert.match(html, /<footer class="byline">/, `${rel} missing footer.byline`);
    assert.match(html, /aria-current="page"/, `${rel} missing aria-current="page"`);
    assert.match(html, /public\/styles\.css/, `${rel} missing public/styles.css`);
    assert.match(html, /rtdetr-r50-o365\.css/, `${rel} missing rtdetr-r50-o365.css`);
    assert.match(html, /public\/image-credit\.js/, `${rel} missing public/image-credit.js`);
    assert.match(html, /wireCameraCapture/, `${rel} missing wireCameraCapture`);
    assert.match(html, /wireDropZone/, `${rel} missing wireDropZone`);
    assert.match(html, /wirePasteImage/, `${rel} missing wirePasteImage`);
    assert.match(html, /clearInputError/, `${rel} missing clearInputError`);
    assert.match(html, /handleFiles/, `${rel} missing handleFiles`);
    assert.doesNotMatch(html, /\.innerHTML\b/, `${rel} must not use .innerHTML`);
    assert.doesNotMatch(html, /--(?:ok|err)\b/, `${rel} must not use --ok/--err`);
    assert.doesNotMatch(
      html,
      /@huggingface\/transformers@3\.7\.5[.,:;)\]]/,
      `${rel} must not place punctuation directly after @huggingface/transformers@3.7.5`,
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
    assert.ok(detailsMatches.length >= 2, `${rel} must include Show-the-code blocks`);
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
      const start = Number(linesMatch[1]);
      const end = Number(linesMatch[2]);
      assert.ok(
        start >= 1 && end >= start && end <= allLines.length,
        `${rel} data-lines out of range`,
      );
      const slice = allLines.slice(start - 1, end).join("\n");
      let braces = 0;
      let parens = 0;
      let brackets = 0;
      for (const ch of slice) {
        if (ch === "{") braces += 1;
        else if (ch === "}") braces -= 1;
        else if (ch === "(") parens += 1;
        else if (ch === ")") parens -= 1;
        else if (ch === "[") brackets += 1;
        else if (ch === "]") brackets -= 1;
        assert.ok(
          braces >= 0 && parens >= 0 && brackets >= 0,
          `${rel} delimiter underflow in ${srcMatch[1]}:${start}-${end}`,
        );
      }
      assert.equal(braces, 0, `${rel} unbalanced braces in ${srcMatch[1]}:${start}-${end}`);
      assert.equal(parens, 0, `${rel} unbalanced parens in ${srcMatch[1]}:${start}-${end}`);
      assert.equal(brackets, 0, `${rel} unbalanced brackets in ${srcMatch[1]}:${start}-${end}`);
      assert.doesNotThrow(
        () => new vm.Script(slice.replace(/^\s*export\s+(default\s+)?/gm, "")),
        `${rel} vm.Script failed to parse ${srcMatch[1]}:${start}-${end}`,
      );
    }
  }

  const mmHtml = fs.readFileSync(path.join(MODEL_DIR, "multi-model/index.html"), "utf8");
  const packPos = mmHtml.indexOf("<div data-model-pack></div>");
  const stageCardsPos = mmHtml.indexOf('class="stage-cards"');
  assert.ok(
    packPos > 0 && stageCardsPos > packPos,
    "multi-model must mount <div data-model-pack></div> above .stage-cards",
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
  assert.match(mmHtml, /(?:op|operation)\s*===\s*"clearing"/);
  assert.match(mmHtml, /"onnx-community\/rtdetr_r50vd_coco_o365"/);
  assert.match(mmHtml, /"onnx-community\/rtdetr_r50vd"/);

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
