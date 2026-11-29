// Unit, continuous alpha matte math, bilinear upsampling, threshold sweep, IoU/Dice,
// YuNet matte fusion, cam-guard, worker lifecycle, dropzone/paste, NON_LITERAL_STAGE_PATTERNS,
// and static invariant tests for models/mediapipe-selfie-segmentation/. Browser-free, network-free.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  analyzeAlphaField,
  ARCHITECTURE,
  AVAILABLE_DTYPES,
  bilinearUpsampleAlpha,
  computeAlphaEdgeFeather,
  computeBoundedDimensions,
  computeMaskIoU,
  computePaddedYuNetInput,
  computeThresholdSweep,
  DEVICE,
  DTYPE,
  escapeCsvCell,
  extractCenterOverlapPair,
  FAMILY,
  filterFacesByMatte,
  flattenRgbaToWhiteRgb,
  flipHorizontalAlpha,
  formatExportCsv,
  formatExportJson,
  FP32_BYTES,
  FP32_SIZE_MB,
  INPUT_SIZE,
  LICENSE_NAME,
  ONNX_REPO,
  PERTURBATION_SPECS,
  PIPELINE_SIZE_MB,
  PRESET_IMAGES,
  Q8_BYTES,
  Q8_SIZE_MB,
  SLUG,
  TASK,
  UPSTREAM_MODEL,
  validateImageDimensions,
  YUNET_MODEL_ID,
  YUNET_SIZE_MB,
} from "../models/mediapipe-selfie-segmentation/selfie-core.mjs";
import {
  createCamGuard,
  SelfieSegEngine,
  wireDropZone,
  wirePasteImage,
  YuNetStageClient,
} from "../models/mediapipe-selfie-segmentation/selfie.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");
const MODEL_DIR = path.join(ROOT, "models/mediapipe-selfie-segmentation");

test("alpha field analysis, real nanCount, edge feathering, bilinear upsampling, and threshold sweep", () => {
  assert.equal(validateImageDimensions(0, 100).ok, false);
  assert.equal(validateImageDimensions(256, 256).ok, true);
  assert.deepEqual(
    {
      width: computeBoundedDimensions(1600, 800, 768).width,
      height: computeBoundedDimensions(1600, 800, 768).height,
    },
    { width: 768, height: 384 },
  );

  // Alpha-flatten onto white
  const rgba = new Uint8ClampedArray([200, 100, 50, 255, 0, 0, 0, 0]);
  assert.deepEqual([...flattenRgbaToWhiteRgb(rgba, 2, 1)], [200, 100, 50, 255, 255, 255]);

  // Continuous alpha analysis with a real NaN entry
  const alphas = new Float32Array([0.05, 0.95, 0.5, Number.NaN]);
  const metrics = analyzeAlphaField(alphas, { threshold: 0.5, bins: 10 });
  assert.equal(metrics.total, 4);
  assert.equal(metrics.validCount, 3);
  assert.equal(metrics.nanCount, 1);
  assert.ok(Math.abs(metrics.foregroundPct - 66.666) < 0.1);
  assert.ok(Math.abs(metrics.uncertainPct - 33.333) < 0.1);
  assert.equal(metrics.histogram[0], 1);
  assert.equal(metrics.histogram[5], 1);
  assert.equal(metrics.histogram[9], 1);

  // Smoothstep edge feathering
  const hard = computeAlphaEdgeFeather(new Float32Array([0.4, 0.5, 0.6]), 3, 1, {
    threshold: 0.5,
    feather: 0,
  });
  assert.deepEqual([...hard], [0, 255, 255]);

  const soft = computeAlphaEdgeFeather(new Float32Array([0.2, 0.5, 0.8]), 3, 1, {
    threshold: 0.5,
    feather: 0.2,
  });
  assert.equal(soft[0], 0);
  assert.equal(soft[1], 128);
  assert.equal(soft[2], 255);

  // Bilinear upsample 2x2 -> 3x3
  const up = bilinearUpsampleAlpha(new Float32Array([0, 1, 0, 1]), 2, 2, 3, 3);
  assert.equal(up.length, 9);
  assert.ok(Math.abs(up[0] - 0) < 1e-5);
  assert.ok(Math.abs(up[1] - 0.5) < 1e-5);
  assert.ok(Math.abs(up[2] - 1) < 1e-5);

  // Threshold sweep monotonically decreases foreground % as threshold rises
  const sweep = computeThresholdSweep(new Float32Array([0.15, 0.35, 0.55, 0.85]));
  assert.equal(sweep.length, 9);
  assert.equal(sweep[0].fgPct, 100);
  assert.equal(sweep[4].fgPct, 50);
  assert.equal(sweep[8].fgPct, 0);
});

test("mask IoU, horizontal mirror un-flip, center-crop overlap, and YuNet face-vs-matte fusion", () => {
  const a = new Float32Array([0.9, 0.9, 0.1, 0.1]);
  const b = new Float32Array([0.9, 0.1, 0.1, 0.1]);
  const cmp = computeMaskIoU(a, b, 0.5);
  assert.equal(cmp.iou, 0.5);
  assert.ok(Math.abs(cmp.dice - 0.6667) < 1e-3);
  assert.equal(cmp.flippedPixelPct, 25);

  // 2x2 asymmetric horizontal flip
  const orig = new Float32Array([1, 0, 0.8, 0.2]);
  const mirrored = new Float32Array([0, 1, 0.2, 0.8]);
  const unflipped = flipHorizontalAlpha(mirrored, 2, 2);
  assert.equal(computeMaskIoU(orig, unflipped, 0.5).iou, 1);

  // Center overlap extraction
  const base4 = new Float32Array(16).fill(0.1);
  base4[5] = 0.9;
  base4[6] = 0.9;
  base4[9] = 0.9;
  base4[10] = 0.9;
  const crop4 = new Float32Array(16).fill(0.9);
  const { baseSub, cropSub } = extractCenterOverlapPair(base4, crop4, 4, 4, 0.5);
  assert.equal(baseSub.length, 4);
  assert.equal(computeMaskIoU(baseSub, cropSub, 0.5).iou, 1);

  // YuNet padding + matte overlap classification
  const pad = computePaddedYuNetInput(1280, 720, 640);
  assert.equal(pad.padW % 32, 0);
  assert.equal(pad.padH % 32, 0);
  assert.equal(pad.scaledW, 640);
  assert.equal(pad.scaledH, 360);

  const matte = new Float32Array(100 * 100).fill(0.05);
  for (let y = 10; y < 50; y++) {
    for (let x = 10; x < 50; x++) matte[y * 100 + x] = 0.95;
  }
  const fused = filterFacesByMatte(
    [
      { id: 1, score: 0.95, box: { x: 10, y: 10, w: 35, h: 35 } },
      { id: 2, score: 0.82, box: { x: 70, y: 70, w: 20, h: 20 } },
    ],
    matte,
    100,
    100,
    100,
    100,
  );
  assert.equal(fused[0].isPrimary, true);
  assert.equal(fused[1].isPrimary, false);
  assert.ok(fused[0].matteOverlapPct > 90);
  assert.equal(fused[1].matteOverlapPct, 0);
});

test("OWASP formula-safe RFC 4180 CSV (with 0-row header) and grounded JSON export", () => {
  assert.equal(escapeCsvCell("=CMD()"), "'=CMD()");
  assert.equal(escapeCsvCell(" +1+2"), "' +1+2");
  assert.equal(escapeCsvCell("-10"), "'-10");
  assert.equal(escapeCsvCell("@evil"), "'@evil");
  assert.equal(escapeCsvCell("\t=SUM(A1)"), "'\t=SUM(A1)");
  assert.equal(escapeCsvCell("\n=1"), '"\'\n=1"');
  assert.equal(escapeCsvCell('a,"b"'), '"a,""b"""');

  assert.equal(formatExportCsv([], ["index", "name"]), "index,name\r\n");
  const csv = formatExportCsv([{ index: 1, name: "=evil" }], ["index", "name"]);
  assert.equal(csv, "index,name\r\n1,'=evil\r\n");

  const parsed = JSON.parse(formatExportJson({ inferMs: 22, nanCount: 0 }));
  assert.equal(parsed.slug, SLUG);
  assert.equal(parsed.upstreamModel, UPSTREAM_MODEL);
  assert.equal(parsed.onnxRepo, ONNX_REPO);
  assert.equal(parsed.license, LICENSE_NAME);
  assert.equal(parsed.inferMs, 22);
});

test("createCamGuard aborts pending getUserMedia, stops tracks on play reject, and cleans on pagehide", async () => {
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
  const startP = cam.start({ play: async () => {} });
  cam.stop();
  resolveFirst();
  const res = await startP;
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

test("SelfieSegEngine & YuNetStageClient coalesce loads, enforce FIFO, clone buffers, and reject dispose with isDisposed", async () => {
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
    postMessage(msg, transfer) {
      this.posted.push({ msg, transfer });
    }
    emit(t, evt) {
      for (const fn of this.listeners.get(t) || []) fn(evt);
    }
    terminate() {
      this.terminated = true;
    }
  }

  let segWorker;
  const seg = new SelfieSegEngine({
    workerFactory: () => {
      segWorker = new FakeWorker();
      return segWorker;
    },
  });

  const l1 = seg.load();
  const l2 = seg.load();
  assert.equal(segWorker.posted.filter((x) => x.msg.type === "load").length, 1);
  segWorker.emit("message", {
    data: {
      type: "ready",
      device: "wasm",
      dtype: "q8",
      sizeMB: Q8_SIZE_MB,
      loadId: segWorker.posted[0].msg.loadId,
    },
  });
  const [i1, i2] = await Promise.all([l1, l2]);
  assert.equal(i1.dtype, "q8");
  assert.equal(i2.sizeMB, Q8_SIZE_MB);

  const rgba = new Uint8ClampedArray(16 * 16 * 4);
  const s1 = seg.segment({ rgba, width: 16, height: 16 });
  const s2 = seg.segment({ rgba, width: 16, height: 16 });
  const segMsgs = segWorker.posted.filter((x) => x.msg.type === "segment");
  assert.equal(segMsgs.length, 1, "Strictly 1 in-flight segment job allowed");
  assert.notEqual(segMsgs[0].msg.rgba.buffer, rgba.buffer, "Caller RGBA buffer must be cloned");

  segWorker.emit("message", {
    data: {
      type: "result",
      id: segMsgs[0].msg.id,
      alphas: new Float32Array(256 * 256).fill(0.5),
      maskWidth: 256,
      maskHeight: 256,
      nanCount: 0,
      inferMs: 21,
      ms: 25,
    },
  });
  const r1 = await s1;
  assert.equal(r1.inferMs, 21);
  assert.equal(segWorker.posted.filter((x) => x.msg.type === "segment").length, 2);

  seg.dispose("Manual release");
  await assert.rejects(s2, (err) => err?.isDisposed === true);
  assert.equal(segWorker.terminated, true);

  // YuNetStageClient smoke
  let yWorker;
  const yunet = new YuNetStageClient({
    workerFactory: () => {
      yWorker = new FakeWorker();
      return yWorker;
    },
  });
  const yl = yunet.load();
  yWorker.emit("message", { data: { type: "ready", device: "wasm", dtype: "fp32", sizeMB: 0.23 } });
  await yl;

  const yBuf = new Uint8ClampedArray(32 * 32 * 4);
  const d1 = yunet.detect({
    rgba: yBuf,
    scaledW: 32,
    scaledH: 32,
    padW: 640,
    padH: 640,
    origW: 32,
    origH: 32,
    scaleX: 1,
    scaleY: 1,
  });
  const d2 = yunet.detect({
    rgba: yBuf,
    scaledW: 32,
    scaledH: 32,
    padW: 640,
    padH: 640,
    origW: 32,
    origH: 32,
    scaleX: 1,
    scaleY: 1,
  });
  const detMsgs = yWorker.posted.filter((x) => x.msg.type === "detect");
  assert.equal(detMsgs.length, 1);
  yWorker.emit("message", {
    data: { type: "result", id: detMsgs[0].msg.id, faces: [{ id: 1, score: 0.9 }], inferMs: 32 },
  });
  const yr = await d1;
  assert.equal(yr.faces.length, 1);
  yunet.dispose("Stage 2 release");
  await assert.rejects(d2, (err) => err?.isDisposed === true);
  assert.equal(yWorker.terminated, true);
});

test("wireDropZone clears is-drag on capture-phase window drop/dragend and wirePasteImage respects defaultPrevented", () => {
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
      add: (c) => classes.add(c),
      remove: (c) => classes.delete(c),
    },
    addEventListener: (t, fn) => zoneListeners.set(t, fn),
    removeEventListener: (t) => zoneListeners.delete(t),
  };
  const input = {
    disabled: false,
    multiple: false,
    files: [],
    value: "",
    addEventListener: (t, fn) => inputListeners.set(t, fn),
    removeEventListener: (t) => inputListeners.delete(t),
  };
  const dropped = [];
  const rejected = [];
  const unwireDrop = wireDropZone(zone, input, (f) => dropped.push(...f), {
    onReject: (m) => rejected.push(m),
    win: fakeWin,
  });

  zoneListeners.get("dragover")({ preventDefault() {} });
  assert.equal(classes.has("is-drag"), true);
  assert.ok(winListeners.has("drop:true"));
  assert.ok(winListeners.has("dragend:true"));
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
  assert.equal(stopped, false, "drop handler must not call stopPropagation()");
  assert.equal(dropped.length, 1);

  zoneListeners.get("drop")({
    preventDefault() {},
    dataTransfer: { files: [{ name: "bad.txt", type: "text/plain" }] },
  });
  assert.equal(rejected.length, 1);
  unwireDrop();
  assert.equal(winListeners.size, 0);

  const pasted = [];
  const pasteWinListeners = new Map();
  const pasteWin = {
    addEventListener: (t, fn) => pasteWinListeners.set(t, fn),
    removeEventListener: (t) => pasteWinListeners.delete(t),
  };
  const unwirePaste = wirePasteImage((f) => pasted.push(...f), {
    win: pasteWin,
    doc: { activeElement: null },
  });
  pasteWinListeners.get("paste")({
    defaultPrevented: true,
    preventDefault() {},
    clipboardData: { files: [{ name: "p.png", type: "image/png" }] },
  });
  assert.equal(pasted.length, 0);
  pasteWinListeners.get("paste")({
    defaultPrevented: false,
    preventDefault() {},
    clipboardData: { files: [{ name: "p.png", type: "image/png" }] },
  });
  assert.equal(pasted.length, 1);
  unwirePaste();
});

test("metadata grounding, ledgered media/assets presets, runtime pin, NON_LITERAL_STAGE_PATTERNS, design tokens, Show-the-code, and schemas", () => {
  assert.equal(SLUG, "mediapipe-selfie-segmentation");
  assert.equal(UPSTREAM_MODEL, "onnx-community/mediapipe_selfie_segmentation");
  assert.equal(ONNX_REPO, "onnx-community/mediapipe_selfie_segmentation");
  assert.equal(TASK, "image-segmentation");
  assert.equal(FAMILY, "mediapipe-selfie-segmentation");
  assert.equal(LICENSE_NAME, "Apache-2.0");
  assert.equal(DEVICE, "wasm");
  assert.equal(DTYPE, "q8");
  assert.equal(Q8_BYTES, 224004);
  assert.equal(Q8_SIZE_MB, 0.22);
  assert.equal(FP32_BYTES, 462352);
  assert.equal(FP32_SIZE_MB, 0.46);
  assert.equal(INPUT_SIZE, 256);
  assert.deepEqual(AVAILABLE_DTYPES, ["q8", "fp32", "fp16"]);
  assert.equal(PERTURBATION_SPECS.length, 7);
  assert.equal(YUNET_MODEL_ID, "opencv/face_detection_yunet");
  assert.equal(YUNET_SIZE_MB, 0.23);
  assert.equal(PIPELINE_SIZE_MB, 0.45);
  assert.ok(ARCHITECTURE.includes("MobileNetV3-Small"));

  for (const p of PRESET_IMAGES) {
    assert.match(p.repoPath, /^media\/assets\/[a-z0-9-]+\.jpg$/);
    assert.equal(
      fs.existsSync(path.join(ROOT, p.repoPath)),
      true,
      `Missing ledgered asset: ${p.repoPath}`,
    );
  }

  const walkFiles = (d) => {
    const out = [];
    for (const ent of fs.readdirSync(d, { withFileTypes: true })) {
      const full = path.join(d, ent.name);
      if (ent.isDirectory()) out.push(...walkFiles(full));
      else out.push(full);
    }
    return out;
  };
  const allFiles = walkFiles(MODEL_DIR);

  // Zero bundled raster/audio files and NO acceptance.json
  const mediaExt = /\.(png|jpe?g|webp|avif|gif|bmp|wav|mp3|ogg|flac|m4a|webm|opus|aac|mp4)$/i;
  assert.deepEqual(allFiles.filter((f) => mediaExt.test(f)), []);
  assert.equal(
    fs.existsSync(path.join(MODEL_DIR, "acceptance.json")),
    false,
    "Must NOT create acceptance.json",
  );

  const NON_LITERAL_STAGE_PATTERNS = [
    /\bpipeline\s*\(\s*["'`][^"'`]*["'`]\s*,\s*(?!["'`)\s])/,
    /(?<![\w$-])modelId\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/,
    /(?<![\w$-])model\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/,
    /\bfrom_?pretrained\s*\(\s*(?!["'`)\s])/i,
  ];

  for (const f of allFiles) {
    const src = fs.readFileSync(f, "utf8");
    // ZERO punctuation right after @huggingface/transformers@3.7.5
    assert.doesNotMatch(
      src,
      /@huggingface\/transformers@(?![0-9]+\.[0-9]+\.[0-9]+(?:\/|[\s"'<>`]|$))/,
      `Invalid punctuation or non-semver token after @huggingface/transformers@ in ${
        path.relative(ROOT, f)
      }`,
    );
    if (/\.(html|js|mjs|css)$/.test(f)) {
      assert.doesNotMatch(
        src,
        /\.innerHTML\b/,
        `${path.relative(ROOT, f)} must not use .innerHTML`,
      );
      assert.doesNotMatch(
        src,
        /#[0-9a-fA-F]{3,8}\b/,
        `${path.relative(ROOT, f)} must have zero raw hex colors`,
      );
      assert.doesNotMatch(
        src,
        /--(?:ok|err)\b/,
        `${path.relative(ROOT, f)} must use --good/--bad, never --ok/--err`,
      );
    }
    if (/\.(html|js|mjs)$/.test(f)) {
      for (const re of NON_LITERAL_STAGE_PATTERNS) {
        assert.doesNotMatch(
          src,
          re,
          `Non-literal stage pattern (${re}) in ${path.relative(ROOT, f)}`,
        );
      }
    }
  }

  // Worker FIFO + epoch invariants (single synchronous disposeEpoch bump inside type === "dispose" only)
  const workerSrc = fs.readFileSync(path.join(MODEL_DIR, "worker.js"), "utf8");
  assert.match(workerSrc, /from "\.\.\/\.\.\/lib\/webai\.js"/);
  assert.doesNotMatch(workerSrc, /@huggingface\/transformers@/);
  assert.match(
    workerSrc,
    /AutoModel\.from_pretrained\("onnx-community\/mediapipe_selfie_segmentation"/,
  );
  assert.match(
    workerSrc,
    /AutoProcessor\.from_pretrained\("onnx-community\/mediapipe_selfie_segmentation"/,
  );
  assert.equal([...workerSrc.matchAll(/disposeEpoch\s*\+=\s*1/g)].length, 1);
  assert.match(workerSrc, /if \(type === "dispose"\)\s*\{\s*disposeEpoch \+= 1;/);
  assert.match(
    workerSrc,
    /if \(type === "load"\)\s*\{\s*const reqDisposeEpoch = disposeEpoch;\s*await enqueueOp/,
  );
  assert.match(
    workerSrc,
    /if \(type === "segment"\)\s*\{\s*const reqDisposeEpoch = disposeEpoch;\s*await enqueueOp/,
  );
  assert.match(workerSrc, /cancelledByEpoch/);

  // 5-route structural checks
  const routes = [
    {
      rel: "models/mediapipe-selfie-segmentation/index.html",
      canonical: "https://webai.show/models/mediapipe-selfie-segmentation/",
    },
    {
      rel: "models/mediapipe-selfie-segmentation/basics/index.html",
      canonical: "https://webai.show/models/mediapipe-selfie-segmentation/basics/",
    },
    {
      rel: "models/mediapipe-selfie-segmentation/practical/index.html",
      canonical: "https://webai.show/models/mediapipe-selfie-segmentation/practical/",
    },
    {
      rel: "models/mediapipe-selfie-segmentation/wild/index.html",
      canonical: "https://webai.show/models/mediapipe-selfie-segmentation/wild/",
    },
    {
      rel: "models/mediapipe-selfie-segmentation/multi-model/index.html",
      canonical: "https://webai.show/models/mediapipe-selfie-segmentation/multi-model/",
    },
  ];
  for (const { rel, canonical } of routes) {
    const html = fs.readFileSync(path.join(ROOT, rel), "utf8");
    assert.ok(html.includes(`rel="canonical" href="${canonical}"`), `${rel} missing canonical URL`);
    assert.match(html, /<main id="content" tabindex="-1">/);
    assert.match(html, /<nav class="crumbs"/);
    assert.match(html, /class="ladder-nav"/);
    assert.match(html, /<footer class="byline">/);
    assert.match(html, /createModelLoader\(/);
    assert.match(html, /modelId:\s*"onnx-community\/mediapipe_selfie_segmentation"/);
    assert.match(html, /public\/styles\.css/);
    assert.equal([...html.matchAll(/<script[^>]+public\/image-credit\.js/g)].length, 1);
    assert.match(html, /onDispose:/);
    assert.match(html, /pagehide/);
    assert.match(html, /Apache-2\.0/);
  }

  // Multi-model Pack Bar above stage cards + group: false + YuNet worker reuse
  const multiHtml = fs.readFileSync(path.join(MODEL_DIR, "multi-model/index.html"), "utf8");
  const packPos = multiHtml.indexOf("<div data-model-pack></div>");
  const cardsPos = multiHtml.indexOf('class="ss-stage-cards"');
  assert.ok(
    packPos > 0 && cardsPos > packPos,
    "<div data-model-pack></div> must appear above stage cards",
  );
  assert.equal([...multiHtml.matchAll(/group:\s*false/g)].length, 2);
  assert.match(multiHtml, /modelId:\s*"opencv\/face_detection_yunet"/);
  assert.match(multiHtml, /yunet-face-detection\/worker\.js/);
  assert.match(multiHtml, /getSnapshot\?\.\(\)/);

  // Show the code exact function boundaries
  const workerLines = workerSrc.split("\n");
  const coreLines = fs.readFileSync(path.join(MODEL_DIR, "selfie-core.mjs"), "utf8").split("\n");
  const selfieLines = fs.readFileSync(path.join(MODEL_DIR, "selfie.js"), "utf8").split("\n");
  for (const { rel } of routes) {
    const html = fs.readFileSync(path.join(ROOT, rel), "utf8");
    const matches = [...html.matchAll(/data-src="([^"]+)"\s+data-lines="(\d+)-(\d+)"/g)];
    assert.ok(matches.length >= 2, `${rel} must include Show the code panels`);
    for (const m of matches) {
      const target = m[1];
      if (target.includes("yunet-face-detection")) continue;
      const start = Number(m[2]);
      const end = Number(m[3]);
      const lines = target.endsWith("worker.js")
        ? workerLines
        : target.endsWith("selfie.js")
        ? selfieLines
        : coreLines;
      assert.match(
        lines[start - 1],
        /^(?:export\s+)?(?:async\s+)?function\s+\w+\(/,
        `${rel} ${target} line ${start} must start a function`,
      );
      assert.equal(lines[end - 1].trim(), "}", `${rel} ${target} line ${end} must end with '}'`);
    }
  }

  // Validate conformance.json and _questions.json (when present)
  const conf = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(conf), [], "conformance.json must pass validateSuite");

  const qPath = path.join(MODEL_DIR, "_questions.json");
  if (fs.existsSync(qPath)) {
    const q = JSON.parse(fs.readFileSync(qPath, "utf8"));
    assert.deepEqual(validateCritique(q), [], "_questions.json must pass validateCritique");
    for (const fg of q.followUpGoals || []) {
      assert.ok(["additive-demo", "targeted-fix"].includes(fg.kind));
      assert.ok(["low", "medium", "high"].includes(fg.priority));
    }
  }
});
