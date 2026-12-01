// Unit, worker lifecycle, depth-bokeh compositing, CSV/JSON safety, zero-raster provenance,
// vm.Script-balanced show-code, and static-contract tests for models/birefnet-lite-512/
// (BiRefNet-lite 512 + Depth Anything v2 Small). Browser-free, network-free.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";

import {
  analyzeLogits,
  applyThresholdAndFeather,
  ARCHITECTURE,
  BACKEND_NOTE,
  BACKGROUND_PRESETS,
  CATALOGUE_SIZE_MB,
  COMBINED_PIPELINE_MB,
  composeDepthLayeredBokeh,
  computeBoundedDimensions,
  computeEdgeDetailMetrics,
  computeLetterboxRect,
  computeLogitSweepCurve,
  computeMaskComparisonMetrics,
  CONFIG_BYTES,
  DEPTH_CATALOGUE_MB,
  DEPTH_LICENSE,
  DEPTH_MODEL_ID,
  DEPTH_ONNX_BYTES,
  DEPTH_SIZE_MB,
  DEPTH_TOTAL_BYTES,
  DEPTH_UPSTREAM_MODEL,
  DEVICE,
  DTYPE,
  escapeCsvCell,
  flattenRgbaToOpaqueRgb,
  formatExportCsv,
  formatExportJson,
  FP16_ONNX_BYTES,
  FP16_SIZE_MB,
  FP16_TOTAL_BYTES,
  FP32_SIZE_MB,
  getBackgroundPreset,
  getSampleById,
  HF_ID,
  IMAGE_MEAN,
  IMAGE_STD,
  INPUT_SIZE,
  LICENSE_NAME,
  MODEL_TYPE,
  NAME,
  PERTURBATION_SPECS,
  PREPROCESSOR_BYTES,
  resampleUint8Map,
  SAMPLE_ASSETS,
  sampleLogitColor,
  separableBoxBlurU8,
  separableWeightedBlurRgba,
  sigmoid,
  SLUG,
  TASK,
  TOTAL_PIXELS,
  uncropLogitsFromBox,
  UPSTREAM_MODEL,
  validateImageDimensions,
} from "../models/birefnet-lite-512/birefnet-core.mjs";
import { BiRefNetEngine, DepthStageClient } from "../models/birefnet-lite-512/birefnet.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");
const MODEL_DIR = path.join(ROOT, "models/birefnet-lite-512");

const NON_LITERAL_STAGE_PATTERNS = [
  /\bpipeline\s*\(\s*["'`][^"'`]*["'`]\s*,\s*(?!["'`)\s])/g,
  /(?<![\w$-])modelId\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
  /(?<![\w$-])model\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
  /\bfrom_?pretrained\s*\(\s*(?!["'`)\s])/gi,
];

function blankNonScript(src) {
  const keep = new Uint8Array(src.length);
  const re = /<script\b[^>]*>([\s\S]*?)<\/script\s*>/gi;
  let m;
  while ((m = re.exec(src))) {
    if (m[1].length === 0) continue;
    const start = m.index + m[0].indexOf(m[1]);
    for (let i = start; i < start + m[1].length; i++) keep[i] = 1;
  }
  return src.split("").map((ch, i) => (keep[i] || ch === "\n" ? ch : " ")).join("");
}

function blankStringsAndComments(src) {
  const out = src.split("");
  const n = src.length;
  let i = 0;
  while (i < n) {
    const ch = src[i];
    if (ch === "/" && src[i + 1] === "/") {
      while (i < n && src[i] !== "\n") out[i++] = " ";
    } else if (ch === "/" && src[i + 1] === "*") {
      while (i < n && !(src[i] === "*" && src[i + 1] === "/")) {
        if (src[i] !== "\n") out[i] = " ";
        i++;
      }
      for (let k = 0; k < 2 && i < n; k++, i++) if (src[i] !== "\n") out[i] = " ";
    } else if (ch === '"' || ch === "'" || ch === "`") {
      const quote = ch;
      i++;
      while (i < n && src[i] !== quote) {
        if (quote !== "`" && src[i] === "\n") break;
        if (src[i] !== "\n") out[i] = " ";
        i++;
        if (src[i - 1] === "\\" && i < n) {
          if (src[i] !== "\n") out[i] = " ";
          i++;
        }
      }
      i++;
    } else {
      i++;
    }
  }
  return out.join("");
}

function createFakeWorker() {
  const listeners = new Map();
  return {
    posted: [],
    terminated: false,
    addEventListener(type, fn) {
      if (!listeners.has(type)) listeners.set(type, new Set());
      listeners.get(type).add(fn);
    },
    removeEventListener(type, fn) {
      listeners.get(type)?.delete(fn);
    },
    postMessage(msg, transfer = []) {
      this.posted.push({ msg, transfer });
    },
    terminate() {
      this.terminated = true;
    },
    emit(type, evt) {
      for (const fn of listeners.get(type) || []) fn(evt);
    },
  };
}

test("metadata constants, exact HF blob sizes, ledgered sample assets, and backend honesty", () => {
  assert.equal(SLUG, "birefnet-lite-512");
  assert.match(NAME, /BiRefNet-lite 512/);
  assert.equal(HF_ID, "studioludens/birefnet-lite-512");
  assert.equal(UPSTREAM_MODEL, "ZhengPeng7/BiRefNet_lite");
  assert.equal(TASK, "image-segmentation");
  assert.equal(MODEL_TYPE, "swin");
  assert.match(ARCHITECTURE, /BiRefNet_lite/);
  assert.equal(LICENSE_NAME, "MIT");
  assert.equal(INPUT_SIZE, 512);
  assert.equal(TOTAL_PIXELS, 262144);
  assert.deepEqual([...IMAGE_MEAN], [0.485, 0.456, 0.406]);
  assert.deepEqual([...IMAGE_STD], [0.229, 0.224, 0.225]);
  assert.equal(DEVICE, "wasm");
  assert.equal(DTYPE, "fp16");
  assert.equal(FP16_ONNX_BYTES, 98484532);
  assert.equal(CONFIG_BYTES, 81);
  assert.equal(PREPROCESSOR_BYTES, 389);
  assert.equal(FP16_TOTAL_BYTES, 98485002);
  assert.equal(FP16_SIZE_MB, 98.49);
  assert.equal(CATALOGUE_SIZE_MB, 98.5);
  assert.equal(FP32_SIZE_MB, 191.88);
  assert.equal(DEPTH_MODEL_ID, "onnx-community/depth-anything-v2-small");
  assert.equal(DEPTH_UPSTREAM_MODEL, "depth-anything/Depth-Anything-V2-Small");
  assert.equal(DEPTH_LICENSE, "Apache-2.0");
  assert.equal(DEPTH_ONNX_BYTES, 27258801);
  assert.equal(DEPTH_TOTAL_BYTES, 27259300);
  assert.equal(DEPTH_SIZE_MB, 27.26);
  assert.equal(DEPTH_CATALOGUE_MB, 27.3);
  assert.equal(COMBINED_PIPELINE_MB, 125.75);
  assert.match(BACKEND_NOTE, /computeSliceOffsets/);
  assert.match(BACKEND_NOTE, /wasm/i);

  assert.equal(SAMPLE_ASSETS.length, 4);
  for (const s of SAMPLE_ASSETS) {
    assert.ok(fs.existsSync(path.join(ROOT, s.assetFile)), `missing ledgered asset ${s.assetFile}`);
  }
  assert.equal(getSampleById("obj-cat").id, "obj-cat");
  assert.equal(BACKGROUND_PRESETS.length, 6);
  assert.equal(getBackgroundPreset("white").id, "white");
  assert.equal(PERTURBATION_SPECS.length, 4);
});

test("analyzeLogits, threshold/feather, sweep curve, edge metrics, IoU comparison, and depth bokeh", () => {
  const w = 16;
  const h = 16;
  const logits = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const inside = x >= 4 && x < 12 && y >= 4 && y < 12;
      logits[y * w + x] = inside ? 14.5 : -18.2;
    }
  }
  logits[0] = Number.NaN;
  logits[1] = Number.POSITIVE_INFINITY;

  const stats = analyzeLogits(logits, w, h, { threshold: 0, bins: 16 });
  assert.equal(stats.nanCount, 2);
  assert.equal(stats.minLogit, -18.2);
  assert.equal(stats.maxLogit, 14.5);
  assert.equal(stats.fgCount, 64);
  assert.equal(stats.histogram.length, 16);

  const cleanLogits = new Float32Array(w * h);
  for (let i = 0; i < w * h; i++) cleanLogits[i] = Number.isFinite(logits[i]) ? logits[i] : -18.2;
  const alphaHard = applyThresholdAndFeather(cleanLogits, w, h, { thresholdLogit: 0, softness: 1, featherRadius: 0 });
  const alphaFeath = applyThresholdAndFeather(cleanLogits, w, h, { thresholdLogit: 0, softness: 1, featherRadius: 2 });
  const alphaInv = applyThresholdAndFeather(cleanLogits, w, h, { thresholdLogit: 0, softness: 1, invert: true });
  assert.equal(alphaHard[6 * w + 6], 255);
  assert.equal(alphaHard[0], 0);
  assert.equal(alphaInv[6 * w + 6], 0);
  assert.equal(alphaInv[0], 255);
  assert.ok(alphaFeath[4 * w + 4] > 0 && alphaFeath[4 * w + 4] < 255, "feathering softens corner");

  const curve = computeLogitSweepCurve(cleanLogits, w, h, [-20, 0, 20]);
  assert.equal(curve.length, 3);
  assert.ok(curve[0].fgRatio >= curve[1].fgRatio && curve[1].fgRatio >= curve[2].fgRatio);

  const edge = computeEdgeDetailMetrics(alphaHard, w, h);
  assert.ok(edge.boundaryPixels > 0);
  assert.ok(edge.fgRatio > 0.2 && edge.fgRatio < 0.3);

  const selfCmp = computeMaskComparisonMetrics(alphaHard, alphaHard, w, h);
  assert.equal(selfCmp.iou, 1);
  assert.equal(selfCmp.dice, 1);
  assert.equal(selfCmp.mae, 0);
  assert.equal(selfCmp.edgePreservation, 1);

  const shifted = new Uint8Array(alphaHard);
  shifted[4 * w + 4] = 0;
  shifted[3 * w + 3] = 255;
  const diffCmp = computeMaskComparisonMetrics(alphaHard, shifted, w, h);
  assert.ok(diffCmp.iou < 1 && diffCmp.iou > 0.8);
  assert.equal(diffCmp.falsePositives, 1);
  assert.equal(diffCmp.falseNegatives, 1);

  // Resampling + blur + depth bokeh composition
  const resampled = resampleUint8Map(alphaHard, w, h, 32, 32);
  assert.equal(resampled.length, 1024);
  const blurredU8 = separableBoxBlurU8(alphaHard, w, h, 1);
  assert.equal(blurredU8.length, w * h);

  const rgba = new Uint8ClampedArray(w * h * 4);
  const depth = new Uint8Array(w * h);
  for (let i = 0; i < w * h; i++) {
    const isFg = alphaHard[i] >= 128;
    rgba[i * 4] = isFg ? 220 : 40;
    rgba[i * 4 + 1] = isFg ? 90 : 120;
    rgba[i * 4 + 2] = isFg ? 60 : 200;
    rgba[i * 4 + 3] = 255;
    depth[i] = isFg ? 210 : 65;
  }
  const wb = separableWeightedBlurRgba(rgba, alphaHard, w, h, 2);
  assert.equal(wb.length, w * h * 4);

  const bokeh = composeDepthLayeredBokeh(rgba, alphaHard, depth, w, h, {
    blurStrength: 4,
    focusDepth: 210,
    popScale: 1.05,
    backgroundDesat: 0.4,
  });
  assert.equal(bokeh.rgba.length, w * h * 4);
  assert.equal(bokeh.fgMeanDepth, 210);
  assert.equal(bokeh.bgMeanDepth, 65);
  assert.equal(bokeh.depthSeparation, 145);
  const box = computeLetterboxRect(1200, 1600, 512);
  assert.deepEqual(box, { ox: 64, oy: 0, dw: 384, dh: 512, size: 512 });
  const padGrid = new Float32Array(16 * 16).fill(-10);
  for (let y = 0; y < 16; y++) {
    for (let x = 4; x < 12; x++) padGrid[y * 16 + x] = 8.5;
  }
  const uncropped = uncropLogitsFromBox(padGrid, 16, 16, { ox: 4, oy: 0, dw: 8, dh: 16 }, 16, 16);
  assert.equal(uncropped.length, 256);
  assert.ok(uncropped[0] > 8 && uncropped[255] > 8, "uncrop maps active portrait box across full grid");

  assert.equal(sampleLogitColor(0.5).length, 3);
  assert.ok(Math.abs(sigmoid(0) - 0.5) < 1e-6);
});

test("image guards, formula-safe RFC 4180 CSV, and JSON exports", () => {
  assert.equal(validateImageDimensions(0, 512).ok, false);
  assert.equal(validateImageDimensions(512, 512).ok, true);
  assert.deepEqual(computeBoundedDimensions(1600, 1200, 512), {
    width: 512,
    height: 384,
    scale: 0.32,
  });
  const rgb = flattenRgbaToOpaqueRgb(new Uint8ClampedArray([100, 100, 100, 0]), 1, 1);
  assert.deepEqual(Array.from(rgb), [255, 255, 255]);

  assert.equal(escapeCsvCell("=CMD()"), "'=CMD()");
  assert.equal(escapeCsvCell(" +1+2"), "' +1+2");
  assert.equal(escapeCsvCell("\t@SUM"), "'\t@SUM");
  assert.equal(formatExportCsv([], ["itemId", "iou"]), "itemId,iou\r\n");

  const json = JSON.parse(formatExportJson({ inferMs: 2800 }));
  assert.equal(json.model, "studioludens/birefnet-lite-512");
  assert.equal(json.upstreamModel, "ZhengPeng7/BiRefNet_lite");
  assert.equal(json.dtype, "fp16");
  assert.equal(json.backend, "wasm");
});

test("BiRefNetEngine & DepthStageClient enforce coalesced load(), FIFO, validation, and err.isDisposed", async () => {
  const biWorkers = [];
  const bi = new BiRefNetEngine({
    workerFactory: () => {
      const w = createFakeWorker();
      biWorkers.push(w);
      return w;
    },
  });

  const l1 = bi.load();
  const l2 = bi.load();
  assert.equal(biWorkers.length, 1);
  assert.equal(biWorkers[0].posted.filter((x) => x.msg.type === "load").length, 1);

  biWorkers[0].emit("error", { message: "WASM fp16 load error" });
  await assert.rejects(l1, /WASM fp16 load error/);
  await assert.rejects(l2, /WASM fp16 load error/);
  assert.equal(biWorkers[0].terminated, true);

  const retry = bi.load();
  assert.equal(biWorkers.length, 2);
  const loadMsg = biWorkers[1].posted.find((x) => x.msg.type === "load");
  biWorkers[1].emit("message", {
    data: { type: "ready", device: "wasm", dtype: "fp16", sizeMB: 98.49, loadId: loadMsg.msg.loadId },
  });
  const info = await retry;
  assert.equal(info.sizeMB, 98.49);

  const rgba = new Uint8ClampedArray([10, 20, 30, 255]);
  const s1 = bi.segment({ rgba, width: 1, height: 1 });
  const s2 = bi.segment({ rgba, width: 1, height: 1 });
  assert.equal(biWorkers[1].posted.filter((x) => x.msg.type === "segment").length, 1);

  const seg1 = biWorkers[1].posted.find((x) => x.msg.type === "segment");
  biWorkers[1].emit("message", {
    data: {
      type: "matte",
      id: seg1.msg.id,
      dims: [1, 1, 512, 512],
      width: 512,
      height: 512,
      logits: new Float32Array(4),
      alpha: new Uint8Array(4),
      minLogit: -24.1,
      maxLogit: 18.9,
      fgRatio: 0.42,
      nanCount: 0,
      ms: 2800,
    },
  });
  const res1 = await s1;
  assert.equal(res1.nanCount, 0);
  assert.equal(biWorkers[1].posted.filter((x) => x.msg.type === "segment").length, 2);

  bi.dispose("Released cleanly");
  await assert.rejects(s2, (err) => err?.isDisposed === true);
  assert.equal(biWorkers[1].terminated, true);

  // Depth Stage 2 Client
  const depthWorkers = [];
  const depth = new DepthStageClient({
    workerFactory: () => {
      const w = createFakeWorker();
      depthWorkers.push(w);
      return w;
    },
  });
  const dl = depth.load();
  const dLoad = depthWorkers[0].posted.find((x) => x.msg.type === "load");
  depthWorkers[0].emit("message", {
    data: { type: "ready", device: "wasm", dtype: "q8", sizeMB: 27.26, loadId: dLoad.msg.loadId },
  });
  await dl;

  const estP = depth.estimate({ rgb: new Uint8ClampedArray([10, 20, 30]), width: 1, height: 1 });
  const estMsg = depthWorkers[0].posted.find((x) => x.msg.type === "estimate");
  depthWorkers[0].emit("message", {
    data: {
      type: "depth",
      id: estMsg.msg.id,
      width: 1,
      height: 1,
      depth: new Uint8Array([200]).buffer,
      rawDims: [1, 1],
      rawMin: 1.2,
      rawMax: 9.8,
      nanCount: 0,
      ms: 420,
    },
  });
  const dRes = await estP;
  assert.equal(dRes.nanCount, 0);
  depth.dispose("Done");
  assert.equal(depthWorkers[0].terminated, true);
});

test("all 5 routes, workers, css, vm.Script-balanced show-code, zero rasters, and schemas pass", () => {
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

  // Zero new raster/audio binaries committed
  const mediaExt = /\.(png|jpe?g|webp|avif|gif|bmp|wav|mp3|ogg|flac|m4a|webm|opus|aac|mp4)$/i;
  assert.deepEqual(allFiles.filter((f) => mediaExt.test(f)), []);
  assert.equal(fs.existsSync(path.join(MODEL_DIR, "acceptance.json")), false);

  for (const f of allFiles) {
    if (!/\.(js|mjs|html|json|css)$/.test(f)) continue;
    const src = fs.readFileSync(f, "utf8");
    const rel = path.relative(ROOT, f);
    assert.doesNotMatch(
      src,
      /@huggingface\/transformers@3\.7\.5[.,;:!?)]/,
      `${rel} must have no punctuation directly after 3.7.5 pin`,
    );
    const pinRe = /@huggingface\/transformers@([0-9]+\.[0-9]+\.[0-9]+[^/ \t"'<>`\n]*)/g;
    for (const pm of src.matchAll(pinRe)) {
      assert.equal(pm[1], "3.7.5", `${rel} must pin @huggingface/transformers@3.7.5`);
    }
    assert.doesNotMatch(src, /\b999px\b|\b9999px\b/, `${rel} zero 999px pill soup`);
    assert.doesNotMatch(src, /--(?:ok|err)\b/, `${rel} zero --ok/--err`);

    if (f.endsWith(".css")) {
      assert.doesNotMatch(src, /#[0-9a-fA-F]{3,8}\b/, `${rel} zero raw hex`);
      assert.doesNotMatch(src, /\bdashed\b/i, `${rel} zero dashed borders`);
      assert.match(src, /\[hidden\]\s*\{\s*display:\s*none\s*!important;/);
      assert.match(src, /min-block-size:\s*44px/);
      assert.match(src, /min-inline-size:\s*44px/);
      continue;
    }
    if (!/\.(js|mjs|html)$/.test(f)) continue;
    assert.doesNotMatch(src, /\.innerHTML\b/, `${rel} must not use .innerHTML`);
    assert.doesNotMatch(src, /\bdashed\b/i, `${rel} zero dashed style`);
    // Strip inline SVG icon before checking zero raw hex outside SVG
    const noSvg = src.replace(/<svg[\s\S]*?<\/svg>/gi, "");
    assert.doesNotMatch(noSvg, /#[0-9a-fA-F]{3,8}\b/, `${rel} zero raw hex outside SVG`);

    const scan = blankStringsAndComments(f.endsWith(".html") ? blankNonScript(src) : src);
    for (const re of NON_LITERAL_STAGE_PATTERNS) {
      re.lastIndex = 0;
      const m = re.exec(scan);
      assert.equal(m, null, `${rel} matched NON_LITERAL_STAGE_PATTERNS: ${m?.[0]}`);
    }
  }

  const workerSrc = fs.readFileSync(path.join(MODEL_DIR, "worker.js"), "utf8");
  assert.match(workerSrc, /from "\.\.\/\.\.\/lib\/webai\.js"/);
  assert.doesNotMatch(workerSrc, /cdn\.jsdelivr\.net/);
  assert.match(workerSrc, /AutoModel\.from_pretrained\(\s*"studioludens\/birefnet-lite-512"/);
  assert.match(workerSrc, /AutoProcessor\.from_pretrained\(\s*"studioludens\/birefnet-lite-512"/);
  assert.match(workerSrc, /device:\s*"wasm"/);
  assert.match(workerSrc, /dtype:\s*"fp16"/);
  assert.match(workerSrc, /logSeverityLevel:\s*3/);
  assert.match(workerSrc, /let opQueue = Promise\.resolve\(\)/);
  assert.match(workerSrc, /const reqDisposeEpoch = disposeEpoch/);
  assert.match(workerSrc, /cancelledByEpoch/);
  assert.equal((workerSrc.match(/disposeEpoch \+= 1/g) || []).length, 1);

  const depthWorkerSrc = fs.readFileSync(path.join(MODEL_DIR, "depth-worker.js"), "utf8");
  assert.match(depthWorkerSrc, /from "\.\.\/\.\.\/lib\/webai\.js"/);
  assert.match(
    depthWorkerSrc,
    /pipeline\(\s*"depth-estimation"\s*,\s*"onnx-community\/depth-anything-v2-small"/,
  );
  assert.equal((depthWorkerSrc.match(/disposeEpoch \+= 1/g) || []).length, 1);

  const routes = [
    { rel: "models/birefnet-lite-512/index.html", canonical: "https://webai.show/models/birefnet-lite-512/" },
    { rel: "models/birefnet-lite-512/basics/index.html", canonical: "https://webai.show/models/birefnet-lite-512/basics/" },
    { rel: "models/birefnet-lite-512/practical/index.html", canonical: "https://webai.show/models/birefnet-lite-512/practical/" },
    { rel: "models/birefnet-lite-512/wild/index.html", canonical: "https://webai.show/models/birefnet-lite-512/wild/" },
    { rel: "models/birefnet-lite-512/multi-model/index.html", canonical: "https://webai.show/models/birefnet-lite-512/multi-model/" },
  ];

  for (const { rel, canonical } of routes) {
    const html = fs.readFileSync(path.join(ROOT, rel), "utf8");
    assert.ok(html.includes(`rel="canonical" href="${canonical}"`), `${rel} canonical`);
    assert.match(html, /<main[\s>]/, `${rel} <main>`);
    assert.match(html, /class="crumbs"/, `${rel} .crumbs`);
    assert.match(html, /class="ladder-nav"/, `${rel} .ladder-nav`);
    assert.match(html, /createModelLoader\(/, `${rel} createModelLoader`);
    assert.match(html, /modelId:\s*"studioludens\/birefnet-lite-512"/, `${rel} literal modelId`);
    assert.match(html, /public\/styles\.css/, `${rel} public/styles.css`);
    assert.match(html, /birefnet\.css/, `${rel} birefnet.css`);
    assert.match(html, /clearInputError\(/, `${rel} clearInputError()`);
    assert.match(html, /classList\.toggle\("err"/, `${rel} .status.err`);
    assert.match(
      html,
      /finally\s*\{[\s\S]*readingFile = false[\s\S]*syncControls\(\)/,
      `${rel} handleFiles try/finally`,
    );
    assert.match(html, /onDispose:/, `${rel} onDispose`);
    assert.match(html, /pagehide/, `${rel} pagehide`);

    const showCodes = [
      ...html.matchAll(
        /<details class="show-code"[^>]+data-src="([^"]+)"[^>]+data-lines="(\d+)-(\d+)"/g,
      ),
    ];
    assert.ok(showCodes.length >= 1, `${rel} must include >=1 show-code panel`);

    const routeDir = path.dirname(path.join(ROOT, rel));
    for (const m of showCodes) {
      const targetPath = path.resolve(routeDir, m[1]);
      assert.equal(fs.existsSync(targetPath), true, `${rel} missing data-src ${m[1]}`);
      const lines = fs.readFileSync(targetPath, "utf8").split("\n");
      const start = Number(m[2]);
      const end = Number(m[3]);
      assert.ok(start >= 1 && end <= lines.length && start < end, `${rel} valid line range`);
      assert.match(lines[start - 1], /function /, `${rel} slice starts on function`);
      assert.equal(lines[end - 1].trim(), "}", `${rel} slice ends on closing brace`);
      const slice = lines.slice(start - 1, end).join("\n").replace(/^export\s+/, "");
      assert.doesNotThrow(
        () => new vm.Script(slice),
        `${rel} show-code slice ${m[1]}:${start}-${end} must parse cleanly in vm.Script`,
      );
    }
  }

  const multiHtml = fs.readFileSync(path.join(MODEL_DIR, "multi-model/index.html"), "utf8");
  assert.match(multiHtml, /<div data-model-pack><\/div>/);
  assert.match(multiHtml, /<div class="stage-cards">/);
  assert.match(multiHtml, /tuckIndividual:\s*true/);
  assert.equal((multiHtml.match(/group:\s*false/g) || []).length, 2);
  assert.equal((multiHtml.match(/label:\s*"Stage [12]/g) || []).length, 2);
  assert.match(multiHtml, /s1ReleasedAt = -Infinity/);
  assert.match(multiHtml, /s2ReleasedAt = -Infinity/);
  assert.match(multiHtml, /sibSnap\.state === "released"/);
  assert.match(multiHtml, /modelId:\s*"onnx-community\/depth-anything-v2-small"/);

  const conf = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(conf), []);
  const critique = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "_questions.json"), "utf8"));
  assert.deepEqual(validateCritique(critique), []);
});
