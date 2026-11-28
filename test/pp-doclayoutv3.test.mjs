// Unit, 800×800 RGB 0..1 preprocessing, [300,7] + [300,200,200] decoder & mask polygon,
// reading-order Markdown, formula-safe CSV/JSON, FIFO worker lifecycle (PP-DocLayoutV3 + PP-OCRv5),
// NON_LITERAL_STAGE_PATTERNS, and static invariant tests for models/pp-doclayoutv3/.
// Browser-free, network-free.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  ARCHITECTURE,
  buildStructuredMarkdown,
  CLASS_GROUPS,
  COMBINED_SIZE_MB,
  computeScaleFactor,
  decodeDocLayoutOutputs,
  escapeCsvCell,
  extractInstanceMaskGeometry,
  FAMILY,
  formatClassLabel,
  formatExportCsv,
  formatExportJson,
  getClassGroup,
  INPUT_SIZE,
  LABEL_LIST,
  LICENSE_NAME,
  MASK_SIZE,
  MODEL_BYTES,
  MODEL_FILE,
  MODEL_SIZE_MB,
  OCR_DET_MODEL_ID,
  OCR_REC_MODEL_ID,
  OCR_SIZE_MB,
  ONNX_REPO,
  PRESET_IMAGES,
  rgbaToRgbZeroOneCHW,
  simplifyPolygon,
  SLUG,
  TASK,
  UPSTREAM_MODEL,
  validateImageDimensions,
} from "../models/pp-doclayoutv3/doclayout-core.mjs";
import {
  DocLayoutEngine,
  eventToImageCoords,
  hitTestRegions,
  PpOcrStageClient,
} from "../models/pp-doclayoutv3/doclayout.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");
const MODEL_DIR = path.join(ROOT, "models/pp-doclayoutv3");

test("800×800 RGB 0..1 preprocessing (mean=0, std=1), white-flatten alpha, scale_factor, and 0×0 guard", () => {
  assert.equal(validateImageDimensions(0, 0).ok, false);
  assert.equal(validateImageDimensions(1280, 0).ok, false);
  assert.equal(validateImageDimensions(-5, 900).ok, false);
  assert.equal(validateImageDimensions(1280, 900).ok, true);

  const sf = computeScaleFactor(1280, 900, 800);
  assert.ok(Math.abs(sf[0] - 800 / 900) < 1e-6, "scale_factor[0] must be 800 / origH");
  assert.ok(Math.abs(sf[1] - 800 / 1280) < 1e-6, "scale_factor[1] must be 800 / origW");

  // 2×1 RGBA: pixel 0 = (255, 128, 0, 255), pixel 1 = transparent black (0, 0, 0, 0) -> flattened white (1, 1, 1)
  const rgba = new Uint8ClampedArray([
    255, 128, 0, 255,
    0, 0, 0, 0,
  ]);
  const { tensor, channelStats } = rgbaToRgbZeroOneCHW(rgba, 2, 1, { flattenAlphaWhite: true });
  assert.equal(tensor.length, 6);
  // NCHW planar RGB 0..1 (NOT ImageNet normalized!)
  assert.ok(Math.abs(tensor[0] - 1.0) < 1e-5); // R0
  assert.ok(Math.abs(tensor[1] - 1.0) < 1e-5); // R1 (transparent -> white)
  assert.ok(Math.abs(tensor[2] - 128 / 255) < 1e-5); // G0
  assert.ok(Math.abs(tensor[3] - 1.0) < 1e-5); // G1
  assert.ok(Math.abs(tensor[4] - 0.0) < 1e-5); // B0
  assert.ok(Math.abs(tensor[5] - 1.0) < 1e-5); // B1

  assert.equal(channelStats.r.min, 1);
  assert.equal(channelStats.b.min, 0);
  assert.equal(channelStats.b.max, 1);
});

test("decodeDocLayoutOutputs sorts by learned reading order, extracts 200×200 mask polygons, tracks nanCount, and computes coverage", () => {
  const rows = 4;
  const boxesData = new Float32Array(rows * 7);
  // Row 0: body text in right column (readOrder = 180)
  boxesData.set([22, 0.88, 600, 100, 900, 400, 180], 0);
  // Row 1: doc_title at top (readOrder = 12) -> MUST sort first!
  boxesData.set([6, 0.94, 100, 20, 800, 80, 12], 7);
  // Row 2: image in left column (readOrder = 95) -> MUST sort second!
  boxesData.set([14, 0.76, 100, 120, 500, 420, 95], 14);
  // Row 3: low-score noise below threshold 0.50 (score = 0.25) -> excluded from regions, counted in >=0.2 histogram
  boxesData.set([22, 0.25, 10, 10, 50, 50, 5], 21);

  const countData = new Int32Array([4]);
  const maskData = new Int32Array(rows * MASK_SIZE * MASK_SIZE);
  // Fill binary mask for row 1 (doc_title: x=[100..800] of 1000 -> mx=[20..159], y=[20..80] of 1000 -> my=[4..15])
  const r1Off = 1 * MASK_SIZE * MASK_SIZE;
  for (let my = 4; my <= 15; my++) {
    for (let mx = 20; mx <= 159; mx++) {
      maskData[r1Off + my * MASK_SIZE + mx] = 1;
    }
  }

  const decoded = decodeDocLayoutOutputs(
    { data: boxesData, dims: [rows, 7] },
    { data: countData, dims: [1] },
    { data: maskData, dims: [rows, MASK_SIZE, MASK_SIZE] },
    { origW: 1000, origH: 1000, scoreThreshold: 0.5 },
  );

  assert.equal(decoded.nanCount, 0);
  assert.equal(decoded.totalSlots, 4);
  assert.equal(decoded.keptCount, 3);
  assert.equal(decoded.thresholdHistogram["0.2"], 4);
  assert.equal(decoded.thresholdHistogram["0.5"], 3);
  assert.equal(decoded.thresholdHistogram["0.8"], 2);

  // Strict learned reading-order check (readOrder 12 -> 95 -> 180)
  assert.equal(decoded.regions[0].label, "doc_title");
  assert.equal(decoded.regions[0].orderRank, 1);
  assert.equal(decoded.regions[0].readOrder, 12);
  assert.equal(decoded.regions[1].label, "image");
  assert.equal(decoded.regions[1].orderRank, 2);
  assert.equal(decoded.regions[1].readOrder, 95);
  assert.equal(decoded.regions[2].label, "text");
  assert.equal(decoded.regions[2].orderRank, 3);
  assert.equal(decoded.regions[2].readOrder, 180);

  // 200×200 binary instance mask extraction check on doc_title
  const rTitle = decoded.regions[0];
  assert.equal(rTitle.maskCrop.mx0, 20);
  assert.equal(rTitle.maskCrop.my0, 4);
  assert.equal(rTitle.maskCrop.mw, 140);
  assert.equal(rTitle.maskCrop.mh, 12);
  assert.equal(rTitle.maskAreaCells, 140 * 12);
  assert.equal(rTitle.maskFillRatio, 1);
  assert.ok(rTitle.polygon.length >= 4);

  // Positive control: NaN detection
  const badBoxes = new Float32Array(boxesData);
  badBoxes[2] = Number.NaN;
  const badDecoded = decodeDocLayoutOutputs(
    { data: badBoxes, dims: [rows, 7] },
    { data: countData, dims: [1] },
    { data: maskData, dims: [rows, MASK_SIZE, MASK_SIZE] },
    { origW: 1000, origH: 1000, scoreThreshold: 0.5 },
  );
  assert.equal(badDecoded.nanCount, 1);

  // Mask helper & polygon simplification sanity
  const poly = simplifyPolygon([
    { x: 0, y: 0 },
    { x: 50, y: 0.1 },
    { x: 100, y: 0 },
    { x: 100, y: 100 },
    { x: 0, y: 100 },
  ], 2);
  assert.ok(poly.length <= 4);
  assert.equal(getClassGroup("table"), "tables_charts");
  assert.equal(formatClassLabel("paragraph_title"), "Paragraph title");
  assert.ok(extractInstanceMaskGeometry(maskData, 0, MASK_SIZE, MASK_SIZE, 1000, 1000, { x0: 0, y0: 0, x1: 10, y1: 10 }).polygon.length === 4);
});

test("buildStructuredMarkdown, formula-safe RFC 4180 CSV, and Apache-2.0 JSON exports", () => {
  const md = buildStructuredMarkdown(
    [
      { region: { orderRank: 1, label: "doc_title", box: { w: 400, h: 40 } }, text: "Depth Map" },
      { region: { orderRank: 2, label: "paragraph_title", box: { w: 200, h: 30 } }, text: "Uses" },
      { region: { orderRank: 3, label: "text", box: { w: 500, h: 120 } }, text: "A depth map contains distance information." },
      { region: { orderRank: 4, label: "image", box: { w: 240, h: 180 } }, text: "" },
      { region: { orderRank: 5, label: "vision_footnote", box: { w: 240, h: 30 } }, text: "Figure 1: Depth map." },
    ],
    { sourceLabel: "Wikipedia Article" },
  );
  assert.match(md, /^<!-- Assembled locally by PP-DocLayoutV3/m);
  assert.match(md, /^# Depth Map$/m);
  assert.match(md, /^## Uses$/m);
  assert.match(md, /A depth map contains distance information\./);
  assert.match(md, /\*\[Region #4 · Image · 240×180 px\]\*/);
  assert.match(md, /^> Figure 1: Depth map\.$/m);

  // Formula-safe RFC 4180 CSV
  assert.equal(escapeCsvCell("=CMD()"), "'=CMD()");
  assert.equal(escapeCsvCell(" +1+2"), "' +1+2");
  assert.equal(escapeCsvCell("-10"), "'-10");
  assert.equal(escapeCsvCell("@evil"), "'@evil");
  assert.equal(escapeCsvCell("\t=SUM(A1)"), "'\t=SUM(A1)");
  assert.equal(escapeCsvCell("\n=1"), "\"'\n=1\"");
  assert.equal(escapeCsvCell('a,"b"'), '"a,""b"""');

  const csv = formatExportCsv([{ page: "=1+1", label: "doc_title, main" }], ["page", "label"]);
  assert.match(csv, /^page,label\r\n'=1\+1,"doc_title, main"\r\n$/);

  const json = JSON.parse(formatExportJson({ pageCount: 1 }));
  assert.equal(json.model, SLUG);
  assert.equal(json.upstreamModel, UPSTREAM_MODEL);
  assert.equal(json.onnxRepo, ONNX_REPO);
  assert.equal(json.onnxFile, MODEL_FILE);
  assert.equal(json.license, "Apache-2.0");
  assert.equal(json.pageCount, 1);
});

test("fitted-rect eventToImageCoords and hitTestRegions map clicks accurately", () => {
  const canvas = {
    width: 1280,
    height: 900,
    getBoundingClientRect: () => ({ left: 10, top: 20, width: 640, height: 600 }),
  };
  // Fitted inside 640×600: scale = 0.5 -> drawW = 640, drawH = 450, offX = 0, offY = 75
  const topEdge = eventToImageCoords(canvas, { clientX: 10 + 320, clientY: 20 + 75 }, 1280, 900);
  assert.equal(topEdge.inside, true);
  assert.ok(Math.abs(topEdge.x - 640) < 1e-4);
  assert.ok(Math.abs(topEdge.y - 0) < 1e-4);

  const outside = eventToImageCoords(canvas, { clientX: 10 + 320, clientY: 20 + 10 }, 1280, 900);
  assert.equal(outside.inside, false);

  const regions = [
    { id: 1, box: { x0: 100, y0: 100, x1: 500, y1: 500 } },
    { id: 2, box: { x0: 150, y0: 150, x1: 250, y1: 220 } },
  ];
  assert.equal(hitTestRegions(regions, 200, 180), 1, "Smallest containing region wins");
  assert.equal(hitTestRegions(regions, 400, 400), 0);
  assert.equal(hitTestRegions(regions, 10, 10), -1);
});

function createFakeWorker() {
  const listeners = new Map();
  const posted = [];
  let terminated = false;
  return {
    posted,
    get terminated() { return terminated; },
    addEventListener(type, fn) {
      if (!listeners.has(type)) listeners.set(type, []);
      listeners.get(type).push(fn);
    },
    postMessage(msg, transfer) {
      posted.push({ msg, transfer });
    },
    terminate() {
      terminated = true;
    },
    emit(type, payload) {
      for (const fn of listeners.get(type) || []) fn(payload);
    },
  };
}

test("DocLayoutEngine & PpOcrStageClient enforce FIFO serialization, coalesced load(), crash teardown, and isDisposed dispose()", async () => {
  const spawned = [];
  const engine = new DocLayoutEngine({
    workerFactory: () => {
      const w = createFakeWorker();
      spawned.push(w);
      return w;
    },
  });

  // Coalesced load
  const l1 = engine.load();
  const l2 = engine.load();
  assert.equal(spawned.length, 1);
  assert.equal(spawned[0].posted.filter((x) => x.msg.type === "load").length, 1);

  // Load error tears down worker so Retry spawns a clean worker
  spawned[0].emit("message", { data: { type: "error", id: null, message: "ONNX 502" } });
  await assert.rejects(l1, /ONNX 502/);
  await assert.rejects(l2, /ONNX 502/);
  assert.equal(spawned[0].terminated, true);

  // Retry succeeds
  const retryP = engine.load();
  assert.equal(spawned.length, 2);
  spawned[1].emit("message", { data: { type: "ready", device: "wasm", dtype: "fp32", sizeMB: 130.5 } });
  const info = await retryP;
  assert.equal(info.sizeMB, 130.5);

  // Stale crash from worker 0 ignored
  spawned[0].emit("error", { message: "stale crash" });
  assert.equal(engine.ready, true);

  // FIFO detect queue + caller RGBA cloning
  const callerRgba = new Uint8ClampedArray(16 * 16 * 4);
  const d1 = engine.detect({ rgba: callerRgba, inputW: 16, inputH: 16, origW: 1280, origH: 900 });
  const d2 = engine.detect({ rgba: callerRgba, inputW: 16, inputH: 16, origW: 1280, origH: 900 });
  const detMsgs = spawned[1].posted.filter((x) => x.msg.type === "detect");
  assert.equal(detMsgs.length, 1, "Only 1 in-flight detect allowed");
  assert.notEqual(detMsgs[0].msg.rgba.buffer, callerRgba.buffer, "Caller RGBA must be cloned before transfer");

  spawned[1].emit("message", { data: { type: "result", id: detMsgs[0].msg.id, regions: [], inferMs: 3600 } });
  const r1 = await d1;
  assert.equal(r1.inferMs, 3600);
  assert.equal(spawned[1].posted.filter((x) => x.msg.type === "detect").length, 2);

  // Immediate-reject dispose() must set err.isDisposed = true
  engine.dispose("Manual release");
  await assert.rejects(d2, (err) => err?.isDisposed === true && /Manual release/.test(err.message));
  assert.equal(spawned[1].terminated, true);

  // PpOcrStageClient FIFO + dispose(isDisposed = true) + queued bitmap close
  const ocrWorkers = [];
  const ocr = new PpOcrStageClient({
    workerFactory: () => {
      const w = createFakeWorker();
      ocrWorkers.push(w);
      return w;
    },
  });
  const ol = ocr.load();
  ocrWorkers[0].emit("message", { data: { type: "ready", device: "wasm", dictSize: 18383 } });
  await ol;

  let closed2 = false;
  const bmp1 = { width: 100, height: 40, close() {} };
  const bmp2 = { width: 100, height: 40, close() { closed2 = true; } };
  const o1 = ocr.recognize(bmp1);
  const o2 = ocr.recognize(bmp2);
  const runMsgs = ocrWorkers[0].posted.filter((x) => x.msg.type === "run");
  assert.equal(runMsgs.length, 1);
  ocrWorkers[0].emit("message", { data: { type: "result", id: runMsgs[0].msg.id, lines: [{ text: "Depth map" }], totalMs: 140 } });
  const or1 = await o1;
  assert.equal(or1.lines[0].text, "Depth map");
  ocr.dispose("Stage 2 released");
  await assert.rejects(o2, (err) => err?.isDisposed === true && /Stage 2 released/.test(err.message));
  assert.equal(ocrWorkers[0].terminated, true);
  assert.equal(closed2, false, "In-flight bitmap was already transferred to worker");
});

test("metadata constants, 25-class label list, verified presets, strict ORT 1.21.0 pin, NON_LITERAL_STAGE_PATTERNS, zero .innerHTML, zero raw hex, Show the code, and schemas", () => {
  assert.equal(SLUG, "pp-doclayoutv3");
  assert.equal(UPSTREAM_MODEL, "PaddlePaddle/PP-DocLayoutV3");
  assert.equal(ONNX_REPO, "alex-dinh/PP-DocLayoutV3-ONNX");
  assert.equal(MODEL_FILE, "PP-DocLayoutV3_ir8.onnx");
  assert.equal(MODEL_BYTES, 130502049);
  assert.equal(MODEL_SIZE_MB, 130.5);
  assert.equal(OCR_DET_MODEL_ID, "PaddlePaddle/PP-OCRv5_mobile_det_onnx");
  assert.equal(OCR_REC_MODEL_ID, "PaddlePaddle/PP-OCRv5_mobile_rec_onnx");
  assert.equal(OCR_SIZE_MB, 21.5);
  assert.equal(COMBINED_SIZE_MB, 152.0);
  assert.equal(TASK, "object-detection");
  assert.equal(FAMILY, "pp-doclayout");
  assert.equal(LICENSE_NAME, "Apache-2.0");
  assert.equal(INPUT_SIZE, 800);
  assert.equal(MASK_SIZE, 200);
  assert.equal(LABEL_LIST.length, 25);
  assert.equal(LABEL_LIST[0], "abstract");
  assert.equal(LABEL_LIST[6], "doc_title");
  assert.equal(LABEL_LIST[21], "table");
  assert.equal(LABEL_LIST[22], "text");
  assert.equal(LABEL_LIST[24], "vision_footnote");
  assert.ok(ARCHITECTURE.includes("PP-DocLayoutV3"));
  assert.equal(Object.keys(CLASS_GROUPS).length, 6);

  const ledger = JSON.parse(fs.readFileSync(path.join(ROOT, "image-provenance/ledger.json"), "utf8"));
  for (const p of PRESET_IMAGES) {
    assert.match(p.repoPath, /^media\/assets\/[a-z0-9-]+\.jpg$/);
    assert.equal(fs.existsSync(path.join(ROOT, p.repoPath)), true, `Missing asset: ${p.repoPath}`);
    const entry = ledger.entries.find((e) => e.paths.includes(p.repoPath));
    assert.ok(entry && entry.provenance?.kind === "licensed", `Preset not licensed in ledger: ${p.repoPath}`);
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

  // Zero bundled raster/audio files and no acceptance.json
  const mediaExt = /\.(png|jpe?g|webp|avif|gif|bmp|wav|mp3|ogg|flac|m4a|webm|opus|aac|mp4)$/i;
  assert.deepEqual(allFiles.filter((f) => mediaExt.test(f)), []);
  assert.equal(fs.existsSync(path.join(MODEL_DIR, "acceptance.json")), false);

  const NON_LITERAL_STAGE_PATTERNS = [
    /\bpipeline\s*\(\s*["'`][^"'`]*["'`]\s*,\s*(?!["'`)\s])/,
    /(?<![\w$-])modelId\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/,
    /(?<![\w$-])model\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/,
    /\bfrom_?pretrained\s*\(\s*(?!["'`)\s])/i,
  ];

  for (const f of allFiles) {
    const src = fs.readFileSync(f, "utf8");
    for (const m of src.matchAll(/onnxruntime-web@([^\s"'<>`]+)/g)) {
      const token = m[1].split("/")[0];
      assert.equal(token, "1.21.0", `Invalid ORT version token "${m[1]}" in ${path.relative(ROOT, f)}`);
    }
    assert.doesNotMatch(
      src,
      /@huggingface\/transformers@(?![0-9]+\.[0-9]+\.[0-9]+(?:\/|[\s"'<>`]|$))/,
      `Non-semver transformers pin marker in ${path.relative(ROOT, f)}`,
    );
    if (/\.(html|js|mjs)$/.test(f)) {
      assert.doesNotMatch(src, /\.innerHTML\b/, `${path.relative(ROOT, f)} must not use .innerHTML`);
      for (const re of NON_LITERAL_STAGE_PATTERNS) {
        assert.doesNotMatch(src, re, `Non-literal stage pattern (${re}) in ${path.relative(ROOT, f)}`);
      }
    }
  }

  // Zero raw hex in doclayout.js + valid design-system tokens (--good/--bad, never undefined --ok/--err)
  const controllerSrc = fs.readFileSync(path.join(MODEL_DIR, "doclayout.js"), "utf8");
  assert.doesNotMatch(controllerSrc, /#[0-9a-fA-F]{3,8}\b/, "doclayout.js must contain zero raw hex colors");
  assert.doesNotMatch(controllerSrc, /--(?:ok|err)\b/, "doclayout.js must use --good/--bad tokens, not undefined --ok/--err");
  assert.match(controllerSrc, /i === selectedIndex \? tokens\.accentInk : "rgb\(255, 255, 255\)"/);

  // Worker invariants (including synchronous disposeEpoch capture before enqueueOp!)
  const workerSrc = fs.readFileSync(path.join(MODEL_DIR, "worker.js"), "utf8");
  assert.match(workerSrc, /onnxruntime-web@1\.21\.0\/dist\/ort\.wasm\.min\.mjs/);
  assert.match(workerSrc, /const MODEL_ID = "alex-dinh\/PP-DocLayoutV3-ONNX"/);
  assert.match(workerSrc, /let opQueue = Promise\.resolve\(\)/);
  assert.match(workerSrc, /loadEpoch/);
  assert.match(workerSrc, /disposeEpoch/);
  assert.match(workerSrc, /if \(type === "load"\)\s*\{\s*const myDisposeEpoch = disposeEpoch;\s*await enqueueOp/);
  assert.match(workerSrc, /else if \(type === "detect"\)\s*\{\s*const myDisposeEpoch = disposeEpoch;\s*await enqueueOp/);
  assert.match(workerSrc, /cancelledByEpoch/);
  assert.match(workerSrc, /release\?\.\(\)/);
  assert.match(workerSrc, /imageTensor\?\.dispose\?\.\(\)/);

  // All 5 routes structural checks
  const routes = [
    { rel: "models/pp-doclayoutv3/index.html", canonical: "https://webai.show/models/pp-doclayoutv3/" },
    { rel: "models/pp-doclayoutv3/basics/index.html", canonical: "https://webai.show/models/pp-doclayoutv3/basics/" },
    { rel: "models/pp-doclayoutv3/practical/index.html", canonical: "https://webai.show/models/pp-doclayoutv3/practical/" },
    { rel: "models/pp-doclayoutv3/wild/index.html", canonical: "https://webai.show/models/pp-doclayoutv3/wild/" },
    { rel: "models/pp-doclayoutv3/multi-model/index.html", canonical: "https://webai.show/models/pp-doclayoutv3/multi-model/" },
  ];

  for (const { rel, canonical } of routes) {
    const html = fs.readFileSync(path.join(ROOT, rel), "utf8");
    assert.ok(html.includes(`rel="canonical" href="${canonical}"`), `${rel} missing canonical URL`);
    assert.match(html, /<nav class="crumbs"/);
    assert.match(html, /<main[\s>]/);
    assert.match(html, /class="ladder-nav"/);
    assert.match(html, /createModelLoader\(/);
    assert.match(html, /modelId:\s*"alex-dinh\/PP-DocLayoutV3-ONNX"/);
    assert.match(html, /public\/styles\.css/);
    assert.equal([...html.matchAll(/<script[^>]+public\/image-credit\.js/g)].length, 1);
    assert.match(html, /classList\.toggle\("err"/);
    assert.match(html, /onDispose:/);
    assert.match(html, /pagehide/);
    assert.match(html, /let imgSeq = 0/);
    assert.match(html, /min-block-size:\s*44px/);
    assert.match(html, /input\[type="file"\]\s*\{[\s\S]*?inset:\s*0/);
    assert.match(html, /:focus-within/);
    assert.match(html, /:has\(:focus-visible\)/);
    assert.match(html, /err\?\.isDisposed/);
    assert.match(html, /Apache-2\.0/);
    assert.doesNotMatch(html, /aspect-ratio:\s*3\s*\/\s*2/i);
    assert.doesNotMatch(html, /canvas\s*\{[^}]*object-fit:\s*contain/i);
    for (const m of html.matchAll(/<style>([\s\S]*?)<\/style>/g)) {
      assert.doesNotMatch(m[1], /#[0-9a-fA-F]{3,8}\b/, `${rel} <style> must contain zero raw hex colors`);
      assert.doesNotMatch(m[1], /var\(--(?:ok|err)\)/, `${rel} <style> must use var(--good)/var(--bad), not undefined var(--ok)/var(--err)`);
    }
  }

  // Multi-model checks
  const multiHtml = fs.readFileSync(path.join(MODEL_DIR, "multi-model/index.html"), "utf8");
  assert.equal([...multiHtml.matchAll(/createModelLoader\(/g)].length, 2);
  assert.match(multiHtml, /modelId:\s*"PaddlePaddle\/PP-OCRv5_mobile_det_onnx"/);
  assert.match(multiHtml, /Promise\.allSettled/);
  assert.match(multiHtml, /let layoutSeq = 0/);
  assert.match(multiHtml, /let ocrSeq = 0/);
  assert.match(multiHtml, /\.mm-region-card canvas\s*\{[\s\S]*?inline-size:\s*auto;[\s\S]*?max-inline-size:\s*100%/);

  // Dark-mode contrast, aspect-ratio crop canvas & keyboard-accessible inventory row checks
  const overviewHtml = fs.readFileSync(path.join(MODEL_DIR, "index.html"), "utf8");
  assert.match(overviewHtml, /\.dl-rank-pill\s*\{[\s\S]*?color:\s*rgb\(255 255 255\)/);
  const practicalHtml = fs.readFileSync(path.join(MODEL_DIR, "practical/index.html"), "utf8");
  assert.match(practicalHtml, /\.dl-crop-card canvas\s*\{[\s\S]*?inline-size:\s*auto;[\s\S]*?max-inline-size:\s*100%/);
  assert.match(practicalHtml, /rowBtn\.className = "dl-row-btn"/);
  assert.match(practicalHtml, /rowBtn\.setAttribute\("aria-pressed"/);

  // Show the code exact function boundary checks across all 5 routes
  const workerLines = workerSrc.split("\n");
  const coreLines = fs.readFileSync(path.join(MODEL_DIR, "doclayout-core.mjs"), "utf8").split("\n");
  const doclayoutLines = controllerSrc.split("\n");
  for (const { rel } of routes) {
    const html = fs.readFileSync(path.join(ROOT, rel), "utf8");
    const matches = [...html.matchAll(/data-src="([^"]+)"\s+data-lines="(\d+)-(\d+)"/g)];
    assert.ok(matches.length >= 1, `${rel} must include Show the code panels`);
    for (const m of matches) {
      const target = m[1];
      const start = Number(m[2]);
      const end = Number(m[3]);
      const lines = target.endsWith("worker.js")
        ? workerLines
        : target.endsWith("doclayout.js")
          ? doclayoutLines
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
