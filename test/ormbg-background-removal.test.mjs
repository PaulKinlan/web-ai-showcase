// Unit, lifecycle, and static-contract tests for models/ormbg-background-removal/ (ORMBG).
// Browser-free, network-free.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  analyzeAlphaMatte,
  ARCHITECTURE,
  boxBlurAlpha,
  compareAlphaMattes,
  compositePixelRgb,
  computeAlphaBoundingBox,
  computeStudioCropLayout,
  DEVICE,
  dilateAlphaMask,
  DTYPE,
  escapeCsvCell,
  FAMILY,
  formatBatchCsv,
  formatBatchJson,
  INPUT_SIZE,
  LICENSE,
  MODNET_REPO,
  ONNX_ARTIFACTS,
  ONNX_REPO,
  PIPELINE_TASK,
  refineAlphaMatte,
  SAMPLE_PHOTOS,
  SIZE_MB,
  TASK,
  UPSTREAM_MODEL,
  validateImageDimensions,
} from "../models/ormbg-background-removal/ormbg-core.mjs";

import {
  loadImageElement,
  loadUploadedImage,
  ModnetStageClient,
  ORMBG_CSS,
  OrmbgEngine,
} from "../models/ormbg-background-removal/ormbg.js";

import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");

test("analyzeAlphaMatte and computeAlphaBoundingBox accurately classify solid FG, soft edges, solid BG, histogram, and tight bbox", () => {
  // 4x4 synthetic matte:
  // row 0: [0, 0, 0, 0]            -> 4 solid BG
  // row 1: [0, 100, 255, 0]        -> 2 solid BG, 1 soft edge (100), 1 solid FG (255)
  // row 2: [0, 255, 200, 0]        -> 2 solid BG, 1 solid FG (255), 1 soft edge (200)
  // row 3: [0, 0, 10, 0]           -> 4 solid BG
  const alpha = new Uint8Array([
    0, 0, 0, 0,
    0, 100, 255, 0,
    0, 255, 200, 0,
    0, 0, 10, 0,
  ]);
  const m = analyzeAlphaMatte(alpha, 4, 4);
  assert.equal(m.totalPixels, 16);
  assert.equal(m.solidFgPixels, 2);
  assert.equal(m.softEdgePixels, 2);
  assert.equal(m.solidBgPixels, 12);
  assert.equal(m.fgBinaryPixels, 3); // 255, 255, 200 (>= 128)
  assert.ok(Math.abs(m.solidFgPct - 12.5) < 1e-9);
  assert.ok(Math.abs(m.softEdgePct - 12.5) < 1e-9);
  assert.ok(Math.abs(m.solidBgPct - 75.0) < 1e-9);
  assert.ok(Math.abs(m.coveragePct - 18.75) < 1e-9);
  assert.equal(m.hist.length, 16);
  assert.equal(m.hist.reduce((a, b) => a + b, 0), 16);

  // Tight bbox for alpha >= 128 covers (1,1) to (2,2) inclusive => width 2, height 2
  assert.equal(m.bbox.empty, false);
  assert.equal(m.bbox.xmin, 1);
  assert.equal(m.bbox.ymin, 1);
  assert.equal(m.bbox.xmax, 3);
  assert.equal(m.bbox.ymax, 3);
  assert.equal(m.bbox.width, 2);
  assert.equal(m.bbox.height, 2);

  // Empty matte degrades safely
  const emptyBox = computeAlphaBoundingBox(new Uint8Array(16), 4, 4);
  assert.equal(emptyBox.empty, true);
  assert.equal(emptyBox.area, 0);
});

test("refineAlphaMatte preserves raw matte at identity settings and applies threshold, smoothstep, feather blur, and invert", () => {
  const raw = new Uint8Array([0, 32, 96, 128, 192, 240, 255, 64, 160]);

  // Identity (threshold 0.5, softness 0.5, feather 0, invert false)
  const id = refineAlphaMatte(raw, 3, 3, { threshold: 0.5, softness: 0.5, featherRadius: 0, invert: false });
  assert.deepEqual(Array.from(id), Array.from(raw));

  // Hard step cutoff at threshold 0.5, softness 0
  const hard = refineAlphaMatte(raw, 3, 3, { threshold: 0.5, softness: 0, featherRadius: 0, invert: false });
  assert.deepEqual(Array.from(hard), [0, 0, 0, 255, 255, 255, 255, 0, 255]);

  // Invert
  const inv = refineAlphaMatte(raw, 3, 3, { threshold: 0.5, softness: 0.5, featherRadius: 0, invert: true });
  assert.deepEqual(Array.from(inv), Array.from(raw, (v) => 255 - v));

  // Separable box blur spreads single bright center pixel into neighbors symmetrically
  const impulse = new Uint8Array(25);
  impulse[12] = 255;
  const blurred = boxBlurAlpha(impulse, 5, 5, 1);
  assert.equal(blurred[12], 28); // Math.round(255 / 9) = 28
  assert.equal(blurred[7], 28);
  assert.equal(blurred[11], 28);
  assert.equal(blurred[0], 0);
});

test("dilateAlphaMask performs exact O(W*H) Euclidean distance dilation with anti-aliased edge", () => {
  const W = 21;
  const H = 21;
  const src = new Uint8Array(W * H);
  // Single foreground pixel at center (10, 10)
  src[10 * W + 10] = 255;

  const dil5 = dilateAlphaMask(src, W, H, 5, { threshold: 128 });
  // Center + cardinal distance 5 + exact 3-4-5 diagonal are solid 255
  assert.equal(dil5[10 * W + 10], 255);
  assert.equal(dil5[10 * W + 15], 255); // dx=5, dy=0 -> d=5
  assert.equal(dil5[14 * W + 13], 255); // dx=3, dy=4 -> d=5
  // Corner (dx=5, dy=5 -> d=7.07 > 6.2) is strictly 0 (circular, NOT square!)
  assert.equal(dil5[15 * W + 15], 0);
  // Anti-aliased fringe at distance 5.65 (dx=4, dy=4 -> d=5.656 in (5, 6.2)) is partial (0 < a < 255)
  const fringe = dil5[14 * W + 14];
  assert.ok(fringe > 0 && fringe < 255, `expected anti-aliased fringe pixel, got ${fringe}`);

  // Empty matte returns all zeros
  const empty = dilateAlphaMask(new Uint8Array(25), 5, 5, 4);
  assert.equal(empty.reduce((a, b) => a + b, 0), 0);
});

test("computeStudioCropLayout, compositePixelRgb, and compareAlphaMattes produce exact geometry and metrics", () => {
  // Studio crop layout: 100x50 bbox inside 400x300 source with 10% padding
  const bbox = { xmin: 100, ymin: 80, xmax: 200, ymax: 130, width: 100, height: 50, empty: false };
  const tight = computeStudioCropLayout(bbox, 400, 300, { paddingPct: 10, aspect: "tight" });
  assert.equal(tight.paddingPx, 10);
  assert.equal(tight.canvasWidth, 120);
  assert.equal(tight.canvasHeight, 70);
  assert.equal(tight.dstX, 10);
  assert.equal(tight.dstY, 10);

  const square = computeStudioCropLayout(bbox, 400, 300, { paddingPct: 10, aspect: "1:1" });
  assert.equal(square.canvasWidth, 120);
  assert.equal(square.canvasHeight, 120);
  assert.equal(square.dstX, 10);
  assert.equal(square.dstY, 35);

  const portrait = computeStudioCropLayout(bbox, 400, 300, { paddingPct: 10, aspect: "4:5" });
  assert.equal(portrait.canvasWidth, 120);
  assert.equal(portrait.canvasHeight, 150);

  // Porter-Duff source-over compositing
  assert.deepEqual(compositePixelRgb(200, 100, 50, 255, 10, 20, 30), [200, 100, 50]);
  assert.deepEqual(compositePixelRgb(200, 100, 50, 0, 10, 20, 30), [10, 20, 30]);
  assert.deepEqual(compositePixelRgb(255, 0, 0, 128, 0, 0, 255), [128, 0, 127]);

  // compareAlphaMattes: identical vs partial overlap
  const a = new Uint8Array([255, 255, 0, 0]);
  const b = new Uint8Array([255, 0, 255, 0]);
  const same = compareAlphaMattes(a, a, 2, 2);
  assert.equal(same.binaryIou, 1);
  assert.equal(same.dice, 1);
  assert.equal(same.meanAbsDiff, 0);

  const diff = compareAlphaMattes(a, b, 2, 2);
  // bothFg=1, onlyA=1, onlyB=1, bothBg=1 => IoU = 1/3, Dice = 2/4 = 0.5, MAD = (255+255)/(4*255) = 0.5
  assert.ok(Math.abs(diff.binaryIou - 1 / 3) < 1e-9);
  assert.ok(Math.abs(diff.dice - 0.5) < 1e-9);
  assert.ok(Math.abs(diff.meanAbsDiff - 0.5) < 1e-9);
  assert.equal(diff.onlyAPct, 25);
  assert.equal(diff.onlyBPct, 25);
  assert.equal(diff.disagreementPct, 50);
});

test("validateImageDimensions, escapeCsvCell, formatBatchCsv, and formatBatchJson guard 0x0 and neutralize CSV formulas", () => {
  assert.throws(() => validateImageDimensions(0, 100), /zero intrinsic dimensions/i);
  assert.throws(() => validateImageDimensions(100, 0), /zero intrinsic dimensions/i);
  assert.throws(() => validateImageDimensions(NaN, 100), /zero intrinsic dimensions/i);
  assert.deepEqual(validateImageDimensions(800, 600), { width: 800, height: 600 });

  // Formula-safe RFC 4180 CSV escaping
  assert.equal(escapeCsvCell("=SUM(A1)"), "'=SUM(A1)");
  assert.equal(escapeCsvCell("+123"), "'+123");
  assert.equal(escapeCsvCell("-5"), "'-5");
  assert.equal(escapeCsvCell("@evil"), "'@evil");
  assert.equal(escapeCsvCell("\t=CMD()"), "'\t=CMD()");
  assert.equal(escapeCsvCell("\n=1+1"), "\"'\n=1+1\"");
  assert.equal(escapeCsvCell("\rhello"), "\"'\rhello\"");
  assert.equal(escapeCsvCell("   =HYPERLINK(1),2"), "\"'   =HYPERLINK(1),2\"");
  assert.equal(escapeCsvCell('a,"b"\nc'), '"a,""b""\nc"');

  const records = [
    {
      id: "sneaker",
      label: "=CMD|' /C calc'!A0,shoe.png",
      width: 960,
      height: 595,
      ms: 4820,
      device: "wasm",
      dtype: "q8",
      metrics: {
        solidFgPct: 38.4,
        softEdgePct: 2.1,
        solidBgPct: 59.5,
        coveragePct: 39.2,
        bbox: { xmin: 80, ymin: 60, width: 780, height: 460, empty: false },
      },
      layout: { canvasWidth: 968, canvasHeight: 968 },
    },
  ];

  const csv = formatBatchCsv(records);
  const lines = csv.split("\n");
  assert.equal(
    lines[0],
    "image,width,height,solid_fg_pct,soft_edge_pct,solid_bg_pct,coverage_pct,bbox_x,bbox_y,bbox_w,bbox_h,export_w,export_h,ms,device,dtype",
  );
  assert.ok(lines[1].startsWith('"\'=CMD|\' /C calc\'!A0,shoe.png",960,595,38.40,2.10,59.50,39.20,80,60,780,460,968,968,4820,wasm,q8'));

  const json = JSON.parse(formatBatchJson(records, { generatedAt: "2026-11-28T20:00:00Z", settings: { aspect: "1:1", paddingPct: 12 } }));
  assert.equal(json.upstreamModel, UPSTREAM_MODEL);
  assert.equal(json.onnxRepo, ONNX_REPO);
  assert.equal(json.license, "Apache-2.0");
  assert.equal(json.count, 1);
  assert.equal(json.items[0].exportCanvas.width, 968);
});

test("model metadata and curated SAMPLE_PHOTOS align with image-provenance/ledger.json", () => {
  assert.equal(UPSTREAM_MODEL, "schirrmacher/ormbg");
  assert.equal(ONNX_REPO, "onnx-community/ormbg-ONNX");
  assert.equal(MODNET_REPO, "Xenova/modnet");
  assert.equal(TASK, "image-segmentation");
  assert.equal(PIPELINE_TASK, "background-removal");
  assert.equal(FAMILY, "isnet");
  assert.match(ARCHITECTURE, /ISNet/i);
  assert.equal(LICENSE, "Apache-2.0");
  assert.equal(DEVICE, "wasm");
  assert.equal(DTYPE, "q8");
  assert.equal(SIZE_MB, 44.3);
  assert.equal(INPUT_SIZE, 1024);
  assert.equal(ONNX_ARTIFACTS.length, 3);
  assert.ok(SAMPLE_PHOTOS.length >= 6);

  const ledger = JSON.parse(fs.readFileSync(path.join(ROOT, "image-provenance/ledger.json"), "utf8"));
  for (const s of SAMPLE_PHOTOS) {
    assert.ok(fs.existsSync(path.join(ROOT, s.path)), `missing sample photo on disk: ${s.path}`);
    assert.ok(
      ledger.entries.some((e) => e.paths.includes(s.path) && e.provenance?.kind === "licensed"),
      `${s.path} must map to a licensed entry in image-provenance/ledger.json`,
    );
  }
});

test("OrmbgEngine and ModnetStageClient enforce FIFO queues, coalesced load, worker-identity guards, error/load-error teardown, bitmap cleanup, and clean dispose", async () => {
  class MockWorker {
    constructor(url) {
      this.url = String(url);
      this.listeners = new Map();
      this.posted = [];
      this.terminated = 0;
    }
    addEventListener(type, fn) {
      this.listeners.set(type, fn);
    }
    postMessage(msg) {
      this.posted.push(msg);
    }
    terminate() {
      this.terminated += 1;
    }
    emit(type, evt) {
      this.listeners.get(type)?.(evt);
    }
  }

  // --- 1) OrmbgEngine lifecycle ---
  const ormWorkers = [];
  const engine = new OrmbgEngine({
    workerFactory: (url) => {
      const w = new MockWorker(url);
      ormWorkers.push(w);
      return w;
    },
  });

  // Coalesced concurrent load()
  const l1 = engine.load();
  const l2 = engine.load();
  assert.equal(ormWorkers.length, 1);
  assert.equal(ormWorkers[0].posted.filter((m) => m.type === "load").length, 1);

  // Load-phase { type: "error" } tears down and nulls worker so Retry spawns a fresh worker
  ormWorkers[0].emit("message", { data: { type: "error", message: "HTTP 503 fetching ormbg-ONNX" } });
  await assert.rejects(l1, /HTTP 503/);
  await assert.rejects(l2, /HTTP 503/);
  assert.equal(ormWorkers[0].terminated, 1);
  assert.equal(engine.worker, null);
  assert.equal(engine.ready, false);

  // Retry spawns worker #2; stale messages from worker #1 ignored
  const lRetry = engine.load();
  assert.equal(ormWorkers.length, 2);
  ormWorkers[0].emit("message", { data: { type: "ready", device: "stale", dtype: "fp16" } });
  assert.equal(engine.ready, false);

  ormWorkers[1].emit("message", { data: { type: "ready", device: "wasm", dtype: "q8", inputSize: 1024 } });
  const info = await lRetry;
  assert.deepEqual(info, { device: "wasm", dtype: "q8", inputSize: 1024 });
  assert.equal(engine.ready, true);

  // FIFO outbound queue: <= 1 segment posted in flight
  const s1 = engine.segment("cat.jpg");
  const s2 = engine.segment("shoe.jpg");
  const s3 = engine.segment("dog.jpg");
  const posts1 = ormWorkers[1].posted.filter((m) => m.type === "segment");
  assert.equal(posts1.length, 1);
  assert.equal(posts1[0].image, "cat.jpg");

  // Unmatched result ID is ignored AND closes orphaned cutout ImageBitmap cleanly
  let staleClosed = 0;
  ormWorkers[1].emit("message", {
    data: {
      type: "result",
      id: 99999,
      width: 2,
      height: 2,
      alpha: new Uint8Array(4),
      cutout: { close: () => { staleClosed++; } },
    },
  });
  assert.equal(staleClosed, 1);
  assert.equal(ormWorkers[1].posted.filter((m) => m.type === "segment").length, 1);

  // Resolve s1 -> advances queue to s2 (not s3)
  ormWorkers[1].emit("message", {
    data: {
      type: "result",
      id: posts1[0].id,
      width: 2,
      height: 2,
      rgba: new Uint8ClampedArray([255, 0, 0, 255, 0, 0, 0, 0, 0, 255, 0, 255, 0, 0, 0, 0]),
      alpha: new Uint8Array([255, 0, 255, 0]),
      ms: 4850,
      device: "wasm",
      dtype: "q8",
    },
  });
  const res1 = await s1;
  assert.equal(res1.ms, 4850);
  assert.equal(res1.metrics.solidFgPct, 50);
  assert.equal(res1.metrics.solidBgPct, 50);

  const posts2 = ormWorkers[1].posted.filter((m) => m.type === "segment");
  assert.equal(posts2.length, 2);
  assert.equal(posts2[1].image, "shoe.jpg");

  // dispose() sends dispose, terminates worker, and immediately rejects s2 + s3
  engine.dispose("Released mid-batch");
  await assert.rejects(s2, /Released mid-batch/);
  await assert.rejects(s3, /Released mid-batch/);
  assert.equal(ormWorkers[1].terminated, 1);
  assert.equal(engine.worker, null);

  // Worker error & messageerror tear down cleanly
  const l3 = engine.load();
  ormWorkers[2].emit("error", { message: "WASM OOM" });
  await assert.rejects(l3, /WASM OOM/);
  assert.equal(ormWorkers[2].terminated, 1);

  const l4 = engine.load();
  ormWorkers[3].emit("message", { data: { type: "ready", device: "wasm", dtype: "q8" } });
  await l4;
  const s4 = engine.segment("retry.jpg");
  ormWorkers[3].emit("messageerror", {});
  await assert.rejects(s4, /deserialization/i);
  assert.equal(ormWorkers[3].terminated, 1);

  // --- 2) ModnetStageClient lifecycle (reuses legacy unserialized modnet worker) ---
  const modWorkers = [];
  const modnet = new ModnetStageClient({
    workerFactory: (url) => {
      const w = new MockWorker(url);
      modWorkers.push(w);
      return w;
    },
  });
  const ml1 = modnet.load();
  const ml2 = modnet.load();
  assert.equal(modWorkers.length, 1);
  assert.match(modWorkers[0].url, /modnet-portrait-matting\/worker\.js$/);
  assert.equal(modWorkers[0].posted.filter((m) => m.type === "load").length, 1);

  modWorkers[0].emit("message", { data: { type: "error", message: "MODNet network error" } });
  await assert.rejects(ml1, /MODNet network error/);
  await assert.rejects(ml2, /MODNet network error/);
  assert.equal(modWorkers[0].terminated, 1);

  const mlRetry = modnet.load();
  modWorkers[1].emit("message", { data: { type: "ready", device: "wasm", dtype: "q8" } });
  await mlRetry;
  // Already ready -> zero redundant load posts
  await modnet.load();
  assert.equal(modWorkers[1].posted.filter((m) => m.type === "load").length, 1);

  const mr1 = modnet.segment("face.jpg");
  const mr2 = modnet.segment("cat.jpg");
  const mPosts1 = modWorkers[1].posted.filter((m) => m.type === "run");
  assert.equal(mPosts1.length, 1);
  assert.equal(mPosts1[0].image, "face.jpg");

  modWorkers[1].emit("message", {
    data: {
      type: "result",
      id: mPosts1[0].id,
      width: 2,
      height: 2,
      alpha: new Uint8Array([255, 255, 0, 0]),
      ms: 720,
      device: "wasm",
      dtype: "q8",
    },
  });
  const mres1 = await mr1;
  assert.equal(mres1.metrics.solidFgPct, 50);
  assert.equal(modWorkers[1].posted.filter((m) => m.type === "run").length, 2);

  modnet.dispose("Stage 2 released");
  await assert.rejects(mr2, /Stage 2 released/);
  assert.equal(modWorkers[1].terminated, 1);
});

test("OrmbgEngine and ModnetStageClient recover cleanly from synchronous worker.postMessage throws", async () => {
  class ThrowingWorker {
    constructor() {
      this.listeners = new Map();
      this.posted = [];
      this.failFirst = true;
    }
    addEventListener(type, fn) {
      this.listeners.set(type, fn);
    }
    postMessage(msg) {
      if ((msg.type === "segment" || msg.type === "run") && this.failFirst) {
        this.failFirst = false;
        throw new Error("DataCloneError");
      }
      this.posted.push(msg);
    }
    terminate() {}
    emit(type, evt) {
      this.listeners.get(type)?.(evt);
    }
  }

  const ow = new ThrowingWorker();
  const orm = new OrmbgEngine({ workerFactory: () => ow });
  const lp = orm.load();
  ow.emit("message", { data: { type: "ready", device: "wasm", dtype: "q8" } });
  await lp;

  const p1 = orm.segment("bad");
  const p2 = orm.segment("good.jpg");
  await assert.rejects(p1, /DataCloneError/);
  const good = ow.posted.find((m) => m.type === "segment");
  assert.ok(good && good.image === "good.jpg");
  ow.emit("message", { data: { type: "result", id: good.id, width: 1, height: 1, alpha: new Uint8Array([255]), ms: 10 } });
  assert.equal((await p2).ms, 10);

  const mw = new ThrowingWorker();
  const mod = new ModnetStageClient({ workerFactory: () => mw });
  const mlp = mod.load();
  mw.emit("message", { data: { type: "ready", device: "wasm", dtype: "q8" } });
  await mlp;

  const mp1 = mod.segment("bad");
  const mp2 = mod.segment("good-mod.jpg");
  await assert.rejects(mp1, /DataCloneError/);
  const goodMod = mw.posted.find((m) => m.type === "run");
  assert.ok(goodMod && goodMod.image === "good-mod.jpg");
  mw.emit("message", { data: { type: "result", id: goodMod.id, width: 1, height: 1, alpha: new Uint8Array([255]), ms: 15 } });
  assert.equal((await mp2).ms, 15);
});

test("loadImageElement rejects 0x0 images and loadUploadedImage flattens transparent uploads onto opaque white", async () => {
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
        drawImage(_img, x, y, w, h) {
          ops.push(["drawImage", x, y, w, h]);
        },
      };
    },
    toDataURL(mime) {
      ops.push(["toDataURL", mime]);
      return "data:image/png;base64,OPAQUE_WHITE";
    },
  };

  const res = await loadUploadedImage(
    { name: "transparent.png" },
    {
      readDataUrl: async () => "data:image/png;base64,RAW_ALPHA",
      decodeImage: async (url) => ({ naturalWidth: 320, naturalHeight: 240, src: url }),
      createCanvas: () => fakeCanvas,
    },
  );
  assert.equal(res.width, 320);
  assert.equal(res.height, 240);
  assert.equal(res.dataUrl, "data:image/png;base64,OPAQUE_WHITE");
  assert.deepEqual(ops, [
    ["fillStyle", "rgb(255 255 255)"],
    ["fillRect", 0, 0, 320, 240],
    ["drawImage", 0, 0, 320, 240],
    ["toDataURL", "image/png"],
  ]);

  await assert.rejects(
    loadUploadedImage(
      { name: "empty.svg" },
      {
        readDataUrl: async () => "data:image/svg+xml,<svg/>",
        decodeImage: async () => ({ naturalWidth: 0, naturalHeight: 0 }),
        createCanvas: () => fakeCanvas,
      },
    ),
    /zero intrinsic dimensions/i,
  );
});

test("all 5 ORMBG routes enforce design tokens, safe DOM, literal repo IDs, worker protocol, exact Show-the-code lines, provenance, and schemas", () => {
  const dir = path.join(ROOT, "models/ormbg-background-removal");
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

  // Zero bundled raster images or audio files
  const mediaExt = /\.(png|jpe?g|webp|avif|gif|bmp|wav|mp3|ogg|flac|m4a|webm|opus|aac|mp4)$/i;
  assert.deepEqual(
    allFiles.filter((f) => mediaExt.test(f)),
    [],
    "models/ormbg-background-removal/ must bundle zero raster images or audio files",
  );

  // Must NOT create a dangling acceptance.json
  assert.equal(
    fs.existsSync(path.join(dir, "acceptance.json")),
    false,
    "models/ormbg-background-removal/ must omit acceptance.json",
  );

  // Zero raw hex in ORMBG_CSS and zero innerHTML in ormbg.js
  assert.doesNotMatch(ORMBG_CSS, /#[0-9a-fA-F]{3,8}\b/, "ORMBG_CSS must use tokens only");
  assert.doesNotMatch(ORMBG_CSS, /aspect-ratio\s*:/, "ORMBG_CSS must never hardcode canvas aspect-ratio");
  const ormbgJs = fs.readFileSync(path.join(dir, "ormbg.js"), "utf8");
  assert.doesNotMatch(ormbgJs, /\.innerHTML\s*=/, "ormbg.js must never assign innerHTML");

  // Worker checks: shared webai.js pin, literal quoted repo ID + dtype, FIFO opQueue, sync loadEpoch += 1 on dispose, epoch cancel suppression
  const workerJs = fs.readFileSync(path.join(dir, "worker.js"), "utf8");
  assert.match(workerJs, /from "\.\.\/\.\.\/lib\/webai\.js"/);
  assert.doesNotMatch(workerJs, /cdn\.jsdelivr\.net/, "worker.js must use shared TRANSFORMERS_URL from lib/webai.js");
  assert.match(
    workerJs,
    /pipeline\(\s*"background-removal"\s*,\s*"onnx-community\/ormbg-ONNX"\s*,\s*\{[\s\S]*?device:\s*"wasm"[\s\S]*?dtype:\s*"q8"/,
    'worker.js must call pipeline("background-removal", "onnx-community/ormbg-ONNX", { device: "wasm", dtype: "q8", ... }) with literal strings',
  );
  assert.match(workerJs, /let opQueue = Promise\.resolve\(\);/);
  assert.match(workerJs, /let loadEpoch = 0;/);
  assert.match(workerJs, /type === "dispose"[\s\S]*?loadEpoch \+= 1;/);
  assert.match(workerJs, /if \(err\?\.cancelledByEpoch\) return;/);

  // Strict transformers pin token hygiene across all files (catches ANY non-3.7.5 marker including non-semver tokens)
  const pinRe = /@huggingface\/transformers@([^/\s"'<>`]*)/g;
  for (const f of allFiles) {
    const src = fs.readFileSync(f, "utf8");
    for (const m of src.matchAll(pinRe)) {
      assert.equal(m[1], "3.7.5", `Invalid transformers pin token "${m[1]}" in ${path.relative(ROOT, f)}`);
    }
  }

  // All 5 routes structural invariants
  const routes = [
    { rel: "models/ormbg-background-removal/index.html", canonical: "https://webai.show/models/ormbg-background-removal/" },
    { rel: "models/ormbg-background-removal/basics/index.html", canonical: "https://webai.show/models/ormbg-background-removal/basics/" },
    { rel: "models/ormbg-background-removal/practical/index.html", canonical: "https://webai.show/models/ormbg-background-removal/practical/" },
    { rel: "models/ormbg-background-removal/wild/index.html", canonical: "https://webai.show/models/ormbg-background-removal/wild/" },
    { rel: "models/ormbg-background-removal/multi-model/index.html", canonical: "https://webai.show/models/ormbg-background-removal/multi-model/" },
  ];

  for (const { rel, canonical } of routes) {
    const html = fs.readFileSync(path.join(ROOT, rel), "utf8");
    assert.ok(html.includes(`rel="canonical" href="${canonical}"`), `${rel} missing canonical URL`);
    assert.match(html, /<main[\s>][\s\S]*<\/main>/, `${rel} missing <main> landmark`);
    assert.match(html, /class="ladder-nav"/, `${rel} missing 5-route .ladder-nav`);
    assert.match(html, /public\/styles\.css/, `${rel} must link public/styles.css`);
    assert.equal(
      [...html.matchAll(/public\/image-credit\.js/g)].length,
      1,
      `${rel} must include public/image-credit.js exactly once`,
    );
    assert.match(html, /createModelLoader\(/, `${rel} must use createModelLoader`);
    assert.match(html, /modelId:\s*"onnx-community\/ormbg-ONNX"/, `${rel} must pass literal modelId`);
    assert.match(html, /role="status"/, `${rel} must expose status live region`);
    assert.match(html, /status err/, `${rel} must surface errors via .status.err`);
    assert.match(html, /pagehide/, `${rel} must clean up on pagehide`);
    assert.match(html, /onDispose:/, `${rel} must hook createModelLoader onDispose`);
    assert.match(html, /loadUploadedImage\(/, `${rel} must use loadUploadedImage`);
    assert.match(html, /revokePendingDownloads\(\)/, `${rel} must revoke pending download URLs on pagehide`);
    assert.doesNotMatch(html, /\.innerHTML\s*=/, `${rel} must never assign innerHTML`);

    for (const m of html.matchAll(/<style>([\s\S]*?)<\/style>/g)) {
      assert.doesNotMatch(
        m[1],
        /#[0-9a-fA-F]{3,8}\b/,
        `${rel} <style> must use design-system tokens only (zero raw hex)`,
      );
      assert.doesNotMatch(
        m[1],
        /aspect-ratio\s*:/,
        `${rel} <style> must never hardcode aspect-ratio on canvases`,
      );
    }
  }

  // Overview highlights Apache-2.0 vs CC-BY-NC RMBG-1.4, upstream schirrmacher/ormbg, and image-segmentation
  const overviewHtml = fs.readFileSync(path.join(dir, "index.html"), "utf8");
  assert.match(overviewHtml, /schirrmacher\/ormbg/);
  assert.match(overviewHtml, /image-segmentation/);
  assert.match(overviewHtml, /Apache-2\.0/);
  assert.match(overviewHtml, /RMBG-1\.4/);

  // Basics Show-the-code exact complete-function data-lines
  const basicsHtml = fs.readFileSync(path.join(dir, "basics/index.html"), "utf8");
  assert.match(basicsHtml, /lib\/show-code\.js/);
  const showCodeMatches = [
    ...basicsHtml.matchAll(/data-src="([^"]+)"\s+data-lines="(\d+)-(\d+)"/g),
  ];
  assert.ok(showCodeMatches.length >= 2, "basics/index.html must include >= 2 Show the code panels");
  for (const [, src, sStr, eStr] of showCodeMatches) {
    const start = Number(sStr);
    const end = Number(eStr);
    const resolved = path.resolve(dir, "basics", src);
    const lines = fs.readFileSync(resolved, "utf8").split("\n");
    assert.ok(start >= 1 && end >= start && end <= lines.length, `${src} ${start}-${end} within bounds`);
    assert.match(
      lines[start - 1],
      /^(export\s+)?(async\s+)?function\s+\w+/,
      `${src}:${start} must start on function header: ${lines[start - 1]}`,
    );
    assert.equal(lines[end - 1], "}", `${src}:${end} must end on exact closing brace`);
  }

  // Practical: batch selection controls disabled during active batch
  const practicalHtml = fs.readFileSync(path.join(dir, "practical/index.html"), "utf8");
  assert.match(practicalHtml, /\$\("selectAllBtn"\)\.disabled = batchRunning;/);
  assert.match(practicalHtml, /\$\("selectNoneBtn"\)\.disabled = batchRunning;/);

  // Multi-model: 2 loaders, literal Xenova/modnet, honest dual backend/size copy, Promise.allSettled, decoupled dispose seqs, snapshot alignment & neutral status reset
  const multiHtml = fs.readFileSync(path.join(dir, "multi-model/index.html"), "utf8");
  assert.equal([...multiHtml.matchAll(/createModelLoader\(/g)].length, 2);
  assert.match(multiHtml, /modelId:\s*"Xenova\/modnet"/);
  assert.match(multiHtml, /~7 MB WASM q8 \/ ~26 MB WebGPU fp32/);
  assert.match(multiHtml, /Promise\.allSettled\(/);
  assert.match(multiHtml, /let ormbgDisposeSeq = 0;/);
  assert.match(multiHtml, /let modnetDisposeSeq = 0;/);
  assert.match(multiHtml, /sourceSnapshotId/);
  assert.match(multiHtml, /if \(hadSource\) \{[\s\S]*?statusEl\.className = "status";/);
  assert.match(ormbgJs, /modnet-portrait-matting\/worker\.js/);

  // Validate conformance.json (and _questions.json once written)
  const conf = JSON.parse(fs.readFileSync(path.join(dir, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(conf), [], "conformance.json must pass validateSuite");

  const qPath = path.join(dir, "_questions.json");
  if (fs.existsSync(qPath)) {
    const q = JSON.parse(fs.readFileSync(qPath, "utf8"));
    assert.deepEqual(validateCritique(q), [], "_questions.json must pass validateCritique");
  }
});
