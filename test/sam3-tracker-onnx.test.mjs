// Unit, lifecycle, RT-DETRv2 Stage 1 client, PKZIP, OWASP CSV/JSON safety, zero-raster
// provenance, vm.Script show-code balance, and static-contract tests for models/sam3-tracker-onnx/.
// Browser-free, network-free, Node 22+ native test runner.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";

import {
  ARCHITECTURE,
  BNB4_SIZE_MB,
  boxBlurRgba,
  buildUncompressedZip,
  BURST_STAGE_HEIGHT,
  BURST_STAGE_WIDTH,
  COMBINED_WASM_MB,
  COMBINED_WEBGPU_MB,
  compositeEffectFrame,
  computeAmbiguitySpread,
  computeBoundedDimensions,
  computeBoxMaskTightness,
  computeBurstFrameRect,
  computeMaskIoU,
  CONFIG_BYTES,
  crc32Uint8,
  DEFAULT_BURST_FRAMES,
  derivePropagatedPrompts,
  EFFECT_MODES,
  escapeCsvCell,
  estimateFrameMotionShift,
  extractMaskMetrics,
  FAMILY,
  featherMaskU8,
  formatExportCsv,
  formatExportJson,
  FP16_SIZE_MB,
  FP32_SIZE_MB,
  FPN_FEATURE_SIZES,
  FPN_HIDDEN_SIZE,
  getEffectMode,
  getStarterScene,
  INPUT_IMAGE_SIZE,
  INT8_SIZE_MB,
  MASK_OUTPUT_SIZE,
  MODEL_TYPE,
  NAME,
  normalizeDetectorBox,
  NUM_MULTIMASK_OUTPUTS,
  ONNX_REPO,
  PATCH_SIZE,
  PREPROCESSOR_BYTES,
  PROCESSOR_BYTES,
  PROMPT_AUDIT_SPECS,
  rankDetectorProposals,
  rgbaToLumaUint8,
  RTDETR_DTYPE,
  RTDETR_ONNX_REPO,
  RTDETR_SIZE_MB,
  RTDETR_SLUG,
  sanitizeReportText,
  SHARED_CONFIG_BYTES,
  SLUG,
  STARTER_SCENES,
  TASK,
  TRANSFORMERS_VERSION,
  UPSTREAM_MODEL,
  validateImageDimensions,
  VIT_HEADS,
  VIT_HIDDEN_SIZE,
  VIT_LAYERS,
  WASM_DECODER_DATA_BYTES,
  WASM_DECODER_ONNX_BYTES,
  WASM_DTYPE,
  WASM_SIZE_MB,
  WASM_TOTAL_BYTES,
  WASM_VISION_DATA_BYTES,
  WASM_VISION_ONNX_BYTES,
  WEBGPU_DECODER_DATA_BYTES,
  WEBGPU_DECODER_ONNX_BYTES,
  WEBGPU_DTYPE,
  WEBGPU_SIZE_MB,
  WEBGPU_TOTAL_BYTES,
  WEBGPU_VISION_DATA_BYTES,
  WEBGPU_VISION_ONNX_BYTES,
} from "../models/sam3-tracker-onnx/sam3-core.mjs";
import {
  RtDetrV2StageClient,
  Sam3TrackerEngine,
} from "../models/sam3-tracker-onnx/sam3.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");
const MODEL_DIR = path.join(ROOT, "models/sam3-tracker-onnx");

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

test("verified Hugging Face metadata, exact byte totals, starter scenes, and audit specs", () => {
  assert.equal(SLUG, "sam3-tracker-onnx");
  assert.equal(NAME, "SAM 3 Tracker");
  assert.equal(UPSTREAM_MODEL, "facebook/sam3");
  assert.equal(ONNX_REPO, "onnx-community/sam3-tracker-ONNX");
  assert.equal(TASK, "mask-generation");
  assert.equal(FAMILY, "sam3-tracker");
  assert.equal(MODEL_TYPE, "sam3_tracker");
  assert.equal(ARCHITECTURE, "Sam3TrackerModel");
  assert.equal(TRANSFORMERS_VERSION, "4.3.2");

  assert.equal(SHARED_CONFIG_BYTES, CONFIG_BYTES + PREPROCESSOR_BYTES + PROCESSOR_BYTES);
  assert.equal(SHARED_CONFIG_BYTES, 6669);
  assert.equal(
    WEBGPU_TOTAL_BYTES,
    WEBGPU_VISION_ONNX_BYTES + WEBGPU_VISION_DATA_BYTES + WEBGPU_DECODER_ONNX_BYTES + WEBGPU_DECODER_DATA_BYTES + SHARED_CONFIG_BYTES,
  );
  assert.equal(WEBGPU_TOTAL_BYTES, 302301763);
  assert.equal(WEBGPU_DTYPE, "q4f16");
  assert.equal(WEBGPU_SIZE_MB, 302.3);

  assert.equal(
    WASM_TOTAL_BYTES,
    WASM_VISION_ONNX_BYTES + WASM_VISION_DATA_BYTES + WASM_DECODER_ONNX_BYTES + WASM_DECODER_DATA_BYTES + SHARED_CONFIG_BYTES,
  );
  assert.equal(WASM_TOTAL_BYTES, 378752101);
  assert.equal(WASM_DTYPE, "q4");
  assert.equal(WASM_SIZE_MB, 378.8);

  assert.equal(BNB4_SIZE_MB, 350.7);
  assert.equal(INT8_SIZE_MB, 538.7);
  assert.equal(FP16_SIZE_MB, 947.2);
  assert.equal(FP32_SIZE_MB, 1893.0);

  assert.equal(INPUT_IMAGE_SIZE, 1008);
  assert.equal(PATCH_SIZE, 14);
  assert.equal(VIT_LAYERS, 32);
  assert.equal(VIT_HIDDEN_SIZE, 1024);
  assert.equal(VIT_HEADS, 16);
  assert.equal(FPN_HIDDEN_SIZE, 256);
  assert.equal(FPN_FEATURE_SIZES.length, 3);
  assert.equal(MASK_OUTPUT_SIZE, 288);
  assert.equal(NUM_MULTIMASK_OUTPUTS, 3);

  assert.equal(RTDETR_SLUG, "rtdetr-v2-r18vd");
  assert.equal(RTDETR_ONNX_REPO, "onnx-community/rtdetr_v2_r18vd-ONNX");
  assert.equal(RTDETR_DTYPE, "q8");
  assert.equal(RTDETR_SIZE_MB, 21);
  assert.equal(COMBINED_WEBGPU_MB, 323.3);
  assert.equal(COMBINED_WASM_MB, 399.8);

  assert.equal(STARTER_SCENES.length, 4);
  const expectedAssets = [
    "media/assets/bicycle-object.webp",
    "media/assets/obj-cat.webp",
    "media/assets/city-street.webp",
    "media/assets/mountain-landscape.webp",
  ];
  assert.deepEqual(STARTER_SCENES.map((s) => s.assetPath), expectedAssets);
  for (const s of STARTER_SCENES) {
    assert.equal(fs.existsSync(path.join(ROOT, s.assetPath)), true, `missing ${s.assetPath}`);
    assert.equal(fs.existsSync(path.join(ROOT, s.fallbackPath)), true, `missing ${s.fallbackPath}`);
  }
  assert.equal(getStarterScene("obj-cat").id, "obj-cat");
  assert.equal(getStarterScene("unknown").id, "bicycle-object");
  assert.equal(EFFECT_MODES.length, 4);
  assert.equal(getEffectMode("cutout").id, "cutout");
  assert.equal(PROMPT_AUDIT_SPECS.length, 5);
});

test("burst geometry, optical motion estimation, mask metrics, prompt propagation, IoU/Dice, and RT-DETRv2 box bridge", () => {
  assert.equal(validateImageDimensions(0, 400).ok, false);
  assert.equal(validateImageDimensions(640, 400).ok, true);
  assert.deepEqual(computeBoundedDimensions(1600, 1200, 768), {
    width: 768,
    height: 576,
    scale: 0.48,
  });

  const rect0 = computeBurstFrameRect(0, DEFAULT_BURST_FRAMES, STARTER_SCENES[0].motionProfile, 1600, 1200, BURST_STAGE_WIDTH, BURST_STAGE_HEIGHT);
  const rect5 = computeBurstFrameRect(5, DEFAULT_BURST_FRAMES, STARTER_SCENES[0].motionProfile, 1600, 1200, BURST_STAGE_WIDTH, BURST_STAGE_HEIGHT);
  assert.ok(rect5.sx > rect0.sx);
  assert.ok(rect5.scale > rect0.scale);

  // Synthetic shifted square -> SAD motion estimator recovers exact (+6, +4) shift
  const w = 80;
  const h = 60;
  const rgbaA = new Uint8ClampedArray(w * h * 4);
  const rgbaB = new Uint8ClampedArray(w * h * 4);
  for (let y = 16; y < 34; y++) {
    for (let x = 20; x < 42; x++) {
      const ja = (y * w + x) * 4;
      rgbaA[ja] = rgbaA[ja + 1] = rgbaA[ja + 2] = 220;
      rgbaA[ja + 3] = 255;
      const jb = ((y + 4) * w + (x + 6)) * 4;
      rgbaB[jb] = rgbaB[jb + 1] = rgbaB[jb + 2] = 220;
      rgbaB[jb + 3] = 255;
    }
  }
  const lumaA = rgbaToLumaUint8(rgbaA, w, h);
  const lumaB = rgbaToLumaUint8(rgbaB, w, h);
  const shift = estimateFrameMotionShift(lumaA, lumaB, w, h, [18, 14, 44, 36], 16);
  assert.equal(shift.dx, 6);
  assert.equal(shift.dy, 4);

  const maskA = new Uint8Array(w * h);
  const maskB = new Uint8Array(w * h);
  for (let y = 16; y < 36; y++) {
    for (let x = 20; x < 44; x++) {
      maskA[y * w + x] = 255;
      if (x >= 26) maskB[y * w + x] = 255;
    }
  }
  const metrics = extractMaskMetrics(maskA, w, h);
  assert.equal(metrics.areaPx, 20 * 24);
  assert.deepEqual(metrics.bbox, [20, 16, 43, 35]);
  assert.ok(metrics.anchors.length >= 1);

  const prop = derivePropagatedPrompts(metrics, w, h, 6, 4, 2);
  assert.ok(prop.box[0] > 20 / w);
  assert.ok(prop.points.length >= 1);

  const cmp = computeMaskIoU(maskA, maskB);
  assert.equal(cmp.intersection, 20 * 18);
  assert.equal(cmp.union, 20 * 24);
  assert.equal(cmp.iou, 0.75);
  assert.ok(cmp.dice > 0.85);

  const spread = computeAmbiguitySpread([0.42, 0.89, 0.65]);
  assert.equal(spread.best, 0.89);
  assert.equal(spread.worst, 0.42);
  assert.equal(spread.spread, 0.47);

  const normBox = normalizeDetectorBox({ xmin: 100, ymin: 80, xmax: 500, ymax: 320 }, 640, 400, 0);
  assert.deepEqual(normBox.box, [0.1563, 0.2, 0.7813, 0.8]);
  assert.equal(normBox.pixelArea, 400 * 240);

  const proposals = rankDetectorProposals(
    [
      { label: "couch", score: 0.52, box: { xmin: 10, ymin: 20, xmax: 600, ymax: 390 } },
      { label: "cat", score: 0.94, box: { xmin: 120, ymin: 60, xmax: 460, ymax: 360 } },
      { label: "low", score: 0.12, box: { xmin: 0, ymin: 0, xmax: 50, ymax: 50 } },
    ],
    640,
    400,
    { minScore: 0.35, maxInstances: 5 },
  );
  assert.equal(proposals.length, 2);
  assert.equal(proposals[0].label, "cat");
  assert.equal(proposals[1].label, "couch");
  assert.equal(computeBoxMaskTightness(48000, 96000), 0.5);
});

test("compositing effects, PKZIP archive integrity, and OWASP formula-safe CSV/JSON exports", () => {
  const w = 16;
  const h = 16;
  const rgba = new Uint8ClampedArray(w * h * 4);
  const mask = new Uint8Array(w * h);
  for (let i = 0; i < w * h; i++) {
    rgba[i * 4] = 220;
    rgba[i * 4 + 1] = 160;
    rgba[i * 4 + 2] = 40;
    rgba[i * 4 + 3] = 255;
    if ((i % w) >= 4 && (i % w) < 12 && Math.floor(i / w) >= 4 && Math.floor(i / w) < 12) {
      mask[i] = 255;
    }
  }
  const feathered = featherMaskU8(mask, w, h, 1);
  assert.equal(feathered.length, w * h);
  const blurred = boxBlurRgba(rgba, w, h, 2);
  assert.equal(blurred.length, rgba.length);

  for (const eff of ["mask-overlay", "cutout", "color-pop", "privacy-blur"]) {
    const comp = compositeEffectFrame(rgba, mask, w, h, { effect: eff, featherPx: 1 });
    assert.equal(comp.displayRgba.length, rgba.length);
    assert.equal(comp.exportRgba.length, rgba.length);
    if (eff === "cutout") {
      assert.equal(comp.exportRgba[3], 0); // corner background transparent
      assert.equal(comp.exportRgba[(8 * w + 8) * 4 + 3], 255); // center foreground opaque
    }
  }

  const payload = new TextEncoder().encode("hello-sam3");
  assert.equal(crc32Uint8(payload) >>> 0, crc32Uint8(payload));
  const zip = buildUncompressedZip([
    { name: "frame-01.png", data: payload },
    { name: "manifest.json", data: new TextEncoder().encode('{"ok":true}') },
  ]);
  const dv = new DataView(zip.buffer);
  assert.equal(dv.getUint32(0, true), 0x04034b50); // Local file header signature
  assert.equal(dv.getUint32(zip.byteLength - 22, true), 0x06054b50); // EOCD signature
  assert.equal(dv.getUint16(zip.byteLength - 12, true), 2); // 2 entries

  assert.equal(sanitizeReportText("=HYPERLINK()"), "'=HYPERLINK()");
  assert.equal(escapeCsvCell("+1+2"), "'+1+2");
  assert.equal(escapeCsvCell("\t@SUM"), "'\t@SUM");
  assert.equal(formatExportCsv([{ a: "=CMD", b: "ok" }], ["a", "b"]), "a,b\r\n'=CMD,ok\r\n");

  const json = JSON.parse(formatExportJson({ route: "models/sam3-tracker-onnx/" }));
  assert.equal(json.upstreamModel, "facebook/sam3");
  assert.equal(json.onnxRepo, "onnx-community/sam3-tracker-ONNX");
  assert.equal(json.zeroBytesUploaded, true);
});

test("Sam3TrackerEngine & RtDetrV2StageClient enforce coalesced load, FIFO, validation, and err.isDisposed", async () => {
  const samWorkers = [];
  const engine = new Sam3TrackerEngine({
    workerFactory: () => {
      const w = createFakeWorker();
      samWorkers.push(w);
      return w;
    },
  });

  const l1 = engine.load(null, { preferredDevice: "auto" });
  const l2 = engine.load(null, { preferredDevice: "auto" });
  assert.equal(samWorkers.length, 1);
  assert.equal(samWorkers[0].posted.filter((x) => x.msg.type === "load").length, 1);

  samWorkers[0].emit("error", { message: "GPU init failed" });
  await assert.rejects(l1, /GPU init failed/);
  await assert.rejects(l2, /GPU init failed/);
  assert.equal(samWorkers[0].terminated, true);

  const retry = engine.load(null, { preferredDevice: "auto" });
  assert.equal(samWorkers.length, 2);
  const loadMsg = samWorkers[1].posted.find((x) => x.msg.type === "load");
  samWorkers[1].emit("message", {
    data: {
      type: "ready",
      loadId: loadMsg.msg.loadId,
      device: "webgpu",
      dtype: "q4f16",
      dtypeLabel: "q4f16 (WEBGPU)",
      preferredDevice: "auto",
      sizeMB: 302.3,
      hasWebGPU: true,
      shaderF16: true,
      sessions: { model: { inputNames: ["pixel_values"], outputNames: ["image_embeddings.0"] } },
      loadMs: 1200,
    },
  });
  const readyInfo = await retry;
  assert.equal(readyInfo.device, "webgpu");
  assert.equal(readyInfo.sizeMB, 302.3);

  const rgba = new Uint8ClampedArray(4 * 4 * 4);
  const e1 = engine.encodeFrame({ frameKey: "f1", rgba, width: 4, height: 4 });
  const s1 = engine.segmentFrame({ frameKey: "f1", points: [{ x: 0.5, y: 0.5, label: 1 }] });
  assert.equal(samWorkers[1].posted.filter((x) => x.msg.type === "encode").length, 1);
  assert.equal(samWorkers[1].posted.filter((x) => x.msg.type === "segment").length, 0); // FIFO!

  const encMsg = samWorkers[1].posted.find((x) => x.msg.type === "encode");
  samWorkers[1].emit("message", {
    data: {
      type: "encoded",
      id: encMsg.msg.id,
      frameKey: "f1",
      cached: false,
      width: 4,
      height: 4,
      embeddingLevels: 3,
      embeddingShapes: { "image_embeddings.0": [1, 256, 72, 72] },
      ms: 1700,
      device: "webgpu",
      dtype: "q4f16",
    },
  });
  const encRes = await e1;
  assert.equal(encRes.ms, 1700);
  assert.equal(samWorkers[1].posted.filter((x) => x.msg.type === "segment").length, 1);

  engine.dispose("Released cleanly");
  await assert.rejects(s1, (err) => err?.isDisposed === true);
  assert.equal(samWorkers[1].terminated, true);

  // Stage 1 RT-DETRv2 client reusing models/rtdetr-v2-r18vd/worker.js
  const detWorkers = [];
  const detr = new RtDetrV2StageClient({
    workerFactory: () => {
      const w = createFakeWorker();
      detWorkers.push(w);
      return w;
    },
  });
  const dl = detr.load();
  detWorkers[0].emit("message", { data: { type: "ready", device: "wasm" } });
  await dl;

  const d1 = detr.detect("data:image/jpeg;base64,AAA");
  const d2 = detr.detect("data:image/jpeg;base64,BBB");
  assert.equal(detWorkers[0].posted.filter((x) => x.msg.type === "run").length, 1);
  const runJob = detWorkers[0].posted.find((x) => x.msg.type === "run");
  detWorkers[0].emit("message", {
    data: {
      type: "result",
      id: runJob.msg.id,
      detections: [{ label: "cat", score: 0.93, box: { xmin: 10, ymin: 20, xmax: 200, ymax: 300 } }],
      ms: 410,
      device: "wasm",
    },
  });
  const detRes = await d1;
  assert.equal(detRes.detections[0].label, "cat");
  detr.dispose("Done");
  await assert.rejects(d2, (err) => err?.isDisposed === true);
  assert.equal(detWorkers[0].terminated, true);
});

test("all 5 routes, worker, css, vm.Script show-code slices, zero-raster, pin isolation, and schemas", () => {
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

  const workerPath = path.join(MODEL_DIR, "worker.js");
  for (const f of allFiles) {
    if (!/\.(js|mjs|html|json|css)$/.test(f)) continue;
    const src = fs.readFileSync(f, "utf8");
    const rel = path.relative(ROOT, f);

    // Pin isolation: @huggingface/transformers@4.3.2 ONLY inside worker.js, with zero trailing punctuation
    const pinRe = /@huggingface\/transformers@([0-9]+\.[0-9]+\.[0-9]+[^/ \t"'<>`\n]*)/g;
    const matches = [...src.matchAll(pinRe)];
    if (f === workerPath) {
      assert.equal(matches.length, 1, "worker.js must contain exactly one pinned CDN URL");
      assert.equal(matches[0][1], "4.3.2", "worker.js must pin exact 4.3.2 with no trailing punctuation");
    } else {
      assert.equal(matches.length, 0, `${rel} must not contain bare @huggingface/transformers@ markers`);
    }

    assert.doesNotMatch(src, /\b999px\b|\b9999px\b/, `${rel} zero 999px pill soup`);
    assert.doesNotMatch(src, /\bdashed\b/i, `${rel} zero dashed borders`);
    assert.doesNotMatch(src, /--(?:ok|err)\b/, `${rel} zero --ok/--err`);

    if (f.endsWith(".css")) {
      assert.doesNotMatch(src, /#[0-9a-fA-F]{3,8}\b/, `${rel} zero raw hex`);
      assert.match(src, /\[hidden\]\s*\{\s*display:\s*none\s*!important;/);
      assert.match(src, /min-block-size:\s*44px/);
      assert.match(src, /min-inline-size:\s*44px/);
      continue;
    }

    if (!/\.(js|mjs|html)$/.test(f)) continue;
    assert.doesNotMatch(src, /\.innerHTML\b/, `${rel} zero .innerHTML`);

    // Zero raw hex outside SVG
    const strippedSvg = src.replace(/<svg[\s\S]*?<\/svg>/gi, "");
    assert.doesNotMatch(
      strippedSvg,
      /(?:color|background|fillStyle|strokeStyle|border|fill|stroke)\s*[:=]\s*["']?#[0-9a-fA-F]{3,8}\b/,
      `${rel} zero raw hex outside SVG`,
    );

    const scan = blankStringsAndComments(f.endsWith(".html") ? blankNonScript(src) : src);
    for (const re of NON_LITERAL_STAGE_PATTERNS) {
      re.lastIndex = 0;
      const m = re.exec(scan);
      assert.equal(m, null, `${rel} matched NON_LITERAL_STAGE_PATTERNS: ${m?.[0]}`);
    }
  }

  const workerSrc = fs.readFileSync(workerPath, "utf8");
  assert.match(workerSrc, /https:\/\/cdn\.jsdelivr\.net\/npm\/@huggingface\/transformers@4\.3\.2/);
  assert.match(workerSrc, /Sam3TrackerModel\.from_pretrained\(\s*"onnx-community\/sam3-tracker-ONNX"/);
  assert.match(workerSrc, /AutoProcessor\.from_pretrained\(\s*"onnx-community\/sam3-tracker-ONNX"/);
  assert.match(workerSrc, /let opQueue = Promise\.resolve\(\)/);
  assert.match(workerSrc, /const reqDisposeEpoch = disposeEpoch/);
  assert.match(workerSrc, /cancelledByEpoch/);
  assert.equal((workerSrc.match(/disposeEpoch \+= 1/g) || []).length, 1);

  const routes = [
    { rel: "models/sam3-tracker-onnx/index.html", canonical: "https://webai.show/models/sam3-tracker-onnx/" },
    { rel: "models/sam3-tracker-onnx/basics/index.html", canonical: "https://webai.show/models/sam3-tracker-onnx/basics/" },
    { rel: "models/sam3-tracker-onnx/practical/index.html", canonical: "https://webai.show/models/sam3-tracker-onnx/practical/" },
    { rel: "models/sam3-tracker-onnx/wild/index.html", canonical: "https://webai.show/models/sam3-tracker-onnx/wild/" },
    { rel: "models/sam3-tracker-onnx/multi-model/index.html", canonical: "https://webai.show/models/sam3-tracker-onnx/multi-model/" },
  ];

  for (const { rel, canonical } of routes) {
    const html = fs.readFileSync(path.join(ROOT, rel), "utf8");
    assert.ok(html.includes(`rel="canonical" href="${canonical}"`), `${rel} canonical`);
    assert.match(html, /<main[\s>]/, `${rel} <main>`);
    assert.match(html, /class="crumbs"/, `${rel} .crumbs`);
    assert.match(html, /class="ladder-nav"/, `${rel} .ladder-nav`);
    assert.match(html, /createModelLoader\(/, `${rel} createModelLoader`);
    assert.match(html, /modelId:\s*"onnx-community\/sam3-tracker-ONNX"/, `${rel} literal modelId`);
    assert.match(html, /public\/styles\.css/, `${rel} public/styles.css`);
    assert.match(html, /sam3\.css/, `${rel} sam3.css`);
    assert.match(html, /clearInputError\(/, `${rel} clearInputError()`);
    assert.match(html, /classList\.toggle\("err"/, `${rel} .status.err`);
    assert.match(
      html,
      /finally\s*\{[\s\S]*readingFile = false[\s\S]*syncControls\(\)/,
      `${rel} handleFiles try/finally`,
    );
    assert.match(html, /onDispose:/, `${rel} onDispose`);
    assert.match(html, /pagehide/, `${rel} pagehide`);

    // Exact vm.Script-balanced show-code slices
    const showCodeMatches = [
      ...html.matchAll(/<details class="show-code"[^>]+data-src="([^"]+)"[^>]+data-lines="(\d+)-(\d+)"/g),
    ];
    assert.ok(showCodeMatches.length >= 1, `${rel} missing show-code panel`);
    const routeDir = path.dirname(path.join(ROOT, rel));
    for (const m of showCodeMatches) {
      const targetPath = path.resolve(routeDir, m[1]);
      assert.equal(fs.existsSync(targetPath), true, `${rel} missing data-src ${m[1]}`);
      const lines = fs.readFileSync(targetPath, "utf8").split("\n");
      const start = Number(m[2]);
      const end = Number(m[3]);
      assert.ok(start >= 1 && end <= lines.length && start < end, `${rel} invalid data-lines ${m[2]}-${m[3]}`);
      const slice = lines.slice(start - 1, end).join("\n");
      assert.doesNotThrow(
        () => new vm.Script(slice),
        `${rel} show-code slice ${m[1]}:${m[2]}-${m[3]} must parse in vm.Script`,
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
  assert.match(multiHtml, /modelId:\s*"onnx-community\/rtdetr_v2_r18vd-ONNX"/);

  const conf = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(conf), []);
  const critique = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "_questions.json"), "utf8"));
  assert.deepEqual(validateCritique(critique), []);
});
