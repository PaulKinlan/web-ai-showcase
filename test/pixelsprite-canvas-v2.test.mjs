// Unit, lifecycle, U-2-Netp Stage 1 client, OKLab convergence, binary .ICO, OWASP CSV/JSON
// safety, zero-raster provenance, vm.Script-balanced show-code, and static-contract tests for
// models/pixelsprite-canvas-v2/ (PixelSprite Canvas v2 + U-2-Netp).
// Browser-free, network-free, Node 22+ native node:test only.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";

import {
  ARCHITECTURE,
  ARTIFACT_URLS,
  BATCH_PROP_SPECS,
  blendTextVectors,
  BOS_TOKEN,
  buildEdgeFlags,
  buildFaviconIcoBytes,
  buildPresetSilhouetteMask,
  COMBINED_PIPELINE_MB,
  computeBatchSheetLayout,
  computeBoundedDimensions,
  computeOklabColorSpread,
  computeSpriteConvergenceMetrics,
  computeTokenDiagnostics,
  computeU2NetLayout,
  CORE_BATCH_IDS,
  countSpriteStats,
  D_MODEL,
  decodeBase64Float32,
  DECODER_F16_BYTES,
  DECODER_ONNX_BYTES,
  DEVICE,
  DTYPE,
  EMBEDDINGS_BIN_BYTES,
  EMBEDDINGS_JSON_BYTES,
  EMPTY_TOKEN,
  escapeCsvCell,
  extractPaletteUsage,
  extractSilhouetteFromSaliency,
  flipMaskHorizontal,
  flipMaskVertical,
  formatExportCsv,
  formatExportJson,
  halfToFloatBytes,
  INFERENCE_CODE_LICENSE,
  LICENSE_NAME,
  LICENSE_NOTICE,
  makeRng,
  MODALITY,
  MODEL_TYPE,
  N_COLORS,
  NAME,
  NUM_HEADS,
  NUM_LAYERS,
  NUM_PARAMS_M,
  oklabDistance,
  ORT_VERSION,
  PALETTE_JSON_BYTES,
  perturbTextVector,
  PHOTO_PRESETS,
  resizeMaskNearest,
  REVISION,
  rgbCss,
  rgbToOklab,
  RUNTIME,
  sanitizeReportText,
  SILHOUETTE_PRESETS,
  SIZE_MB,
  SLUG,
  SUPPORTED_SIZES,
  TASK,
  TEXT_EMBED_DIM,
  TOTAL_BYTES,
  U2NETP_DTYPE,
  U2NETP_INPUT_SIZE,
  U2NETP_LICENSE,
  U2NETP_MODEL_ID,
  U2NETP_SIZE_MB,
  UPSTREAM_MODEL,
  validateImageDimensions,
  VOCAB_SIZE,
} from "../models/pixelsprite-canvas-v2/pixelsprite-core.mjs";
import {
  isDisposedError,
  PixelSpriteEngine,
  U2NetpStageClient,
} from "../models/pixelsprite-canvas-v2/pixelsprite.js";
import {
  computeSuiteHash,
  validateCritique,
  validateSuite,
} from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");
const MODEL_DIR = path.join(ROOT, "models/pixelsprite-canvas-v2");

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

test("metadata constants, exact HF blob sizes, license disclosure, presets, and photo registry", () => {
  assert.equal(SLUG, "pixelsprite-canvas-v2");
  assert.equal(NAME, "PixelSprite Canvas v2");
  assert.equal(UPSTREAM_MODEL, "ihor-umanets/pixelsprite-canvas-v2");
  assert.equal(REVISION, "0a29494e9fc020a26feb6f97ec2047fc207ce898");
  assert.equal(TASK, "text-to-image");
  assert.equal(MODALITY, "vision");
  assert.equal(ARCHITECTURE, "CanvasGPT2");
  assert.equal(MODEL_TYPE, "canvas_gpt2");
  assert.equal(RUNTIME, "onnxruntime-web");
  assert.equal(ORT_VERSION, "1.21.0");
  assert.equal(DEVICE, "wasm");
  assert.equal(DTYPE, "fp16");
  assert.equal(NUM_PARAMS_M, 39.1);
  assert.equal(NUM_LAYERS, 12);
  assert.equal(NUM_HEADS, 8);
  assert.equal(D_MODEL, 512);
  assert.equal(N_COLORS, 1024);
  assert.equal(EMPTY_TOKEN, 1024);
  assert.equal(BOS_TOKEN, 1025);
  assert.equal(VOCAB_SIZE, 1025);
  assert.equal(TEXT_EMBED_DIM, 384);

  assert.equal(DECODER_ONNX_BYTES, 527408);
  assert.equal(DECODER_F16_BYTES, 76635138);
  assert.equal(EMBEDDINGS_BIN_BYTES, 3117056);
  assert.equal(EMBEDDINGS_JSON_BYTES, 1343);
  assert.equal(PALETTE_JSON_BYTES, 15880);
  assert.equal(TOTAL_BYTES, 80296825);
  assert.equal(SIZE_MB, 80.3);

  assert.equal(LICENSE_NAME, "CC-BY-NC-4.0");
  assert.equal(INFERENCE_CODE_LICENSE, "Apache-2.0");
  assert.match(LICENSE_NOTICE, /CC BY-NC 4\.0/i);
  assert.match(LICENSE_NOTICE, /Ihor Umanets/);

  assert.equal(Object.keys(ARTIFACT_URLS).length, 5);
  for (const url of Object.values(ARTIFACT_URLS)) {
    assert.ok(url.includes(REVISION), `URL must pin exact revision: ${url}`);
  }

  assert.equal(U2NETP_MODEL_ID, "BritishWerewolf/U-2-Netp");
  assert.equal(U2NETP_DTYPE, "fp32");
  assert.equal(U2NETP_SIZE_MB, 4.57);
  assert.equal(U2NETP_INPUT_SIZE, 320);
  assert.equal(U2NETP_LICENSE, "Apache-2.0");
  assert.equal(COMBINED_PIPELINE_MB, 84.87);

  assert.deepEqual([...SUPPORTED_SIZES], [16, 24, 32]);
  assert.equal(SILHOUETTE_PRESETS.length, 8);
  assert.equal(BATCH_PROP_SPECS.length, 6);
  assert.equal(CORE_BATCH_IDS.length, 4);
  assert.deepEqual(
    PHOTO_PRESETS.map((p) => p.id),
    ["bicycle-object", "obj-cat", "fruit-still-life"],
  );
});

test("halfToFloatBytes LUT, PRNG determinism, base64 float32, vector blend & perturbation", () => {
  // IEEE-754 float16: 0x0000 (0.0), 0x3c00 (1.0), 0xc100 (-2.5), 0x7c00 (+Inf)
  const u16 = new Uint16Array([0x0000, 0x3c00, 0xc100, 0x7c00]);
  const f32Bytes = halfToFloatBytes(new Uint8Array(u16.buffer));
  const f32 = new Float32Array(f32Bytes.buffer, f32Bytes.byteOffset, f32Bytes.byteLength / 4);
  assert.equal(f32[0], 0);
  assert.equal(f32[1], 1);
  assert.equal(f32[2], -2.5);
  assert.equal(f32[3], Number.POSITIVE_INFINITY);

  const r1 = makeRng(42);
  const r2 = makeRng(42);
  for (let i = 0; i < 8; i++) assert.equal(r1(), r2());

  const src = new Float32Array([0.5, -1.25, 3.0, 0.0]);
  const b64 = Buffer.from(src.buffer).toString("base64");
  const dec = decodeBase64Float32(b64);
  assert.deepEqual([...dec], [...src]);

  const vA = new Float32Array([1, 0, 0, 0]);
  const vB = new Float32Array([0, 1, 0, 0]);
  const blended = blendTextVectors(vA, vB, 0.5);
  assert.ok(Math.abs(Math.hypot(...blended) - 1) < 1e-5);
  assert.ok(Math.abs(blended[0] - blended[1]) < 1e-5);

  const noisy = perturbTextVector(vA, 0.1, 77);
  assert.ok(Math.abs(Math.hypot(...noisy) - 1) < 1e-5);
  assert.notEqual(noisy[1], 0);
  assert.equal(rgbCss([10, 20, 30]), "rgb(10 20 30)");
});

test("silhouettes, edge flags, U-2-Netp extraction, OKLab spread, convergence, and binary .ICO", () => {
  const heart16 = buildPresetSilhouetteMask("heart", 16);
  assert.equal(heart16.length, 256);
  const heart24 = resizeMaskNearest(heart16, 16, 24);
  assert.equal(heart24.length, 576);
  const flippedH = flipMaskHorizontal(heart16, 16);
  const flippedV = flipMaskVertical(heart16, 16);
  assert.equal(flippedH.length, 256);
  assert.equal(flippedV.length, 256);

  const edges = buildEdgeFlags(heart16, 16);
  assert.ok(edges.includes(0), "must contain interior edge=0");
  assert.ok(edges.includes(1), "must contain boundary edge=1");
  assert.ok(edges.includes(2), "must contain outside edge=2");
  const freeEdges = buildEdgeFlags(null, 16);
  assert.ok(freeEdges.every((v) => v === 3));

  const lay = computeU2NetLayout(1600, 1200, 320);
  assert.equal(lay.drawW, 320);
  assert.equal(lay.drawH, 240);

  const sal = new Float32Array(320 * 320);
  for (let y = 60; y < 180; y++) {
    for (let x = 80; x < 240; x++) sal[y * 320 + x] = 0.9;
  }
  const sil = extractSilhouetteFromSaliency(sal, lay, 16, 0.45);
  assert.ok(sil.filledPixels > 50);
  assert.ok(sil.boundaryPixels > 0 && sil.interiorPixels > 0);

  const blackLab = rgbToOklab(0, 0, 0);
  const whiteLab = rgbToOklab(255, 255, 255);
  assert.ok(oklabDistance(blackLab, whiteLab) > 0.9);

  // Build two synthetic 4x4 sprites to verify token telemetry + OKLab convergence
  const rgbaA = new Uint8ClampedArray(4 * 4 * 4);
  const rgbaB = new Uint8ClampedArray(4 * 4 * 4);
  const tokA = new Int16Array(16).fill(-1);
  const tokB = new Int16Array(16).fill(-1);
  const pEmpty = new Float32Array(16).fill(0.9);
  const entropy = new Float32Array(16).fill(0.2);
  const topProb = new Float32Array(16).fill(0.8);
  const ef = new Int8Array(16).fill(2);

  for (const idx of [5, 6, 9, 10]) {
    rgbaA.set([40, 120, 240, 255], idx * 4);
    rgbaB.set([60, 130, 230, 255], idx * 4);
    tokA[idx] = 12;
    tokB[idx] = idx === 5 ? 12 : 15;
    pEmpty[idx] = 0.05;
    entropy[idx] = 2.4;
    ef[idx] = 1;
  }

  const stats = countSpriteStats(rgbaA, 4);
  assert.equal(stats.filledPixels, 4);
  assert.equal(stats.uniqueColors, 1);

  const diag = computeTokenDiagnostics({
    tokenIndices: tokA,
    pEmptyGrid: pEmpty,
    entropyGrid: entropy,
    topProbGrid: topProb,
    edgeFlags: ef,
    size: 4,
  });
  assert.equal(diag.filledPixels, 4);
  assert.equal(diag.meanEntropyBits, 2.4);

  const palRgb = new Uint8Array(1024 * 3);
  palRgb.set([40, 120, 240], 12 * 3);
  const usage = extractPaletteUsage(tokA, palRgb, 4);
  assert.equal(usage.length, 1);
  assert.equal(usage[0].tokenId, 12);
  assert.equal(usage[0].count, 4);

  const same = computeSpriteConvergenceMetrics(
    { size: 4, rgba: rgbaA, tokenIndices: tokA },
    { size: 4, rgba: rgbaA, tokenIndices: tokA },
  );
  assert.equal(same.silhouetteIoU, 1);
  assert.equal(same.meanOklabDeltaE, 0);
  assert.equal(same.convergenceScore, 1);

  const diff = computeSpriteConvergenceMetrics(
    { size: 4, rgba: rgbaA, tokenIndices: tokA },
    { size: 4, rgba: rgbaB, tokenIndices: tokB },
  );
  assert.equal(diff.silhouetteIoU, 1);
  assert.ok(diff.meanOklabDeltaE > 0);
  assert.equal(diff.tokenAgreementPct, 25);
  assert.ok(computeOklabColorSpread(rgbaA, 4).filledPixels === 4);

  const fakePng = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 1, 2, 3, 4]);
  const ico = buildFaviconIcoBytes([
    { size: 16, bytes: fakePng },
    { size: 32, bytes: fakePng },
  ]);
  const view = new DataView(ico.buffer);
  assert.equal(view.getUint16(0, true), 0);
  assert.equal(view.getUint16(2, true), 1);
  assert.equal(view.getUint16(4, true), 2);
  assert.equal(ico.byteLength, 6 + 32 + 24);

  const sheetLayout = computeBatchSheetLayout(4, 16);
  assert.equal(sheetLayout.itemCount, 4);
  assert.equal(sheetLayout.placements.length, 16);
});

test("image guards and OWASP formula-safe CSV/JSON exports include CC-BY-NC-4.0 notice", () => {
  assert.equal(validateImageDimensions(0, 16).ok, false);
  assert.equal(validateImageDimensions(320, 240).ok, true);
  assert.deepEqual(computeBoundedDimensions(1280, 640, 640), { width: 640, height: 320, scale: 0.5 });

  assert.equal(escapeCsvCell("=CMD()"), "'=CMD()");
  assert.equal(escapeCsvCell(" +1+2"), "' +1+2");
  assert.equal(escapeCsvCell("\t@SUM"), "'\t@SUM");
  assert.equal(sanitizeReportText("=EVIL()"), "'=EVIL()");
  assert.equal(formatExportCsv([], ["step", "row", "col"]), "step,row,col\r\n");

  const parsed = JSON.parse(formatExportJson({ prompt: "frost sword" }));
  assert.equal(parsed.upstreamModel, UPSTREAM_MODEL);
  assert.equal(parsed.license, "CC-BY-NC-4.0");
  assert.match(parsed.licenseNotice, /CC BY-NC 4\.0/i);
});

test("PixelSpriteEngine & U2NetpStageClient enforce coalesced load(), FIFO, stream, cancel, and err.isDisposed", async () => {
  const spawned = [];
  const engine = new PixelSpriteEngine({
    workerFactory: () => {
      const w = createFakeWorker();
      spawned.push(w);
      return w;
    },
  });

  const l1 = engine.load();
  const l2 = engine.load();
  assert.equal(spawned.length, 1);
  assert.equal(spawned[0].posted.filter((x) => x.msg.type === "load").length, 1);

  spawned[0].emit("error", { message: "WASM init failed" });
  await assert.rejects(l1, /WASM init failed/);
  await assert.rejects(l2, /WASM init failed/);
  assert.equal(spawned[0].terminated, true);

  const retry = engine.load();
  assert.equal(spawned.length, 2);
  spawned[1].emit("message", {
    data: {
      type: "ready",
      device: "wasm",
      dtype: "fp16",
      sizeMB: 80.3,
      storageSource: "OPFS",
      paletteRgb: new Uint8Array(1024 * 3),
    },
  });
  const info = await retry;
  assert.equal(info.sizeMB, 80.3);

  const streamed = [];
  engine.onStream = (m) => streamed.push(m.row);
  const g1 = engine.generate({ size: 16, seed: 7 });
  const g2 = engine.generate({ size: 16, seed: 8 });
  assert.equal(spawned[1].posted.filter((x) => x.msg.type === "generate").length, 1);

  const job1 = spawned[1].posted.find((x) => x.msg.type === "generate");
  spawned[1].emit("message", { data: { type: "pixelProgress", id: job1.msg.id, row: 1, totalRows: 16 } });
  assert.deepEqual(streamed, [1]);

  spawned[1].emit("message", {
    data: {
      type: "result",
      id: job1.msg.id,
      rgba: new Uint8ClampedArray(16 * 16 * 4),
      size: 16,
      nanCount: 0,
      ms: 1200,
    },
  });
  const res1 = await g1;
  assert.equal(res1.nanCount, 0);
  assert.equal(spawned[1].posted.filter((x) => x.msg.type === "generate").length, 2);

  engine.cancel();
  const job2 = spawned[1].posted.filter((x) => x.msg.type === "generate")[1];
  spawned[1].emit("message", { data: { type: "cancelled", id: job2.msg.id } });
  await assert.rejects(g2, (err) => isDisposedError(err) && err.isCancelled === true);

  const g3 = engine.generate({ size: 16, seed: 9 });
  engine.dispose("Released cleanly");
  await assert.rejects(g3, (err) => isDisposedError(err) && err.isDisposed === true);
  assert.equal(spawned[1].terminated, true);

  // Stage 1 U-2-Netp client
  const u2Workers = [];
  const u2 = new U2NetpStageClient({
    workerFactory: () => {
      const w = createFakeWorker();
      u2Workers.push(w);
      return w;
    },
  });
  const ul = u2.load();
  u2Workers[0].emit("message", { data: { type: "ready", device: "wasm", dtype: "fp32", sizeMB: 4.57 } });
  await ul;

  const segP = u2.segment({ rgba: new Uint8ClampedArray(320 * 320 * 4), width: 320, height: 320 });
  const segJob = u2Workers[0].posted.find((x) => x.msg.type === "segment");
  u2Workers[0].emit("message", {
    data: { type: "result", id: segJob.msg.id, mask: new Float32Array(320 * 320), inferMs: 880, nanCount: 0 },
  });
  const segRes = await segP;
  assert.equal(segRes.nanCount, 0);
  u2.dispose("Done");
  assert.equal(u2Workers[0].terminated, true);
});

test("all 5 routes, worker, css, and metadata satisfy guardrails, literal pins, vm.Script show-code, and schemas", () => {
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

  const mediaExt = /\.(png|jpe?g|webp|avif|gif|bmp|wav|mp3|ogg|flac|m4a|webm|opus|aac|mp4)$/i;
  assert.deepEqual(allFiles.filter((f) => mediaExt.test(f)), []);
  assert.equal(fs.existsSync(path.join(MODEL_DIR, "acceptance.json")), false);

  for (const f of allFiles) {
    if (!/\.(js|mjs|html|json|css)$/.test(f)) continue;
    const src = fs.readFileSync(f, "utf8");
    const rel = path.relative(ROOT, f);

    // Exact runtime pin discipline: onnxruntime-web@1.21.0 only, never followed by punctuation
    assert.doesNotMatch(
      src,
      /onnxruntime-web@1\.21\.0[.,;:!?)]/,
      `${rel} must have no punctuation after onnxruntime-web@1.21.0`,
    );
    const ortRe = /onnxruntime-web@([0-9]+\.[0-9]+\.[0-9]+[^/ \t"'<>`\n]*)/g;
    for (const pm of src.matchAll(ortRe)) {
      assert.equal(pm[1], "1.21.0", `${rel} must pin onnxruntime-web@1.21.0`);
    }
    assert.doesNotMatch(src, /onnxruntime-web@(?!1\.21\.0\b)/, `${rel} nonnumeric ORT pin forbidden`);
    assert.doesNotMatch(src, /lib\/webai\.js/, `${rel} must not touch or import lib/webai.js`);
    assert.doesNotMatch(src, /\b999px\b|\b9999px\b/, `${rel} zero 999px pill radii`);
    assert.doesNotMatch(src, /\bdashed\b/, `${rel} zero dashed borders`);
    assert.doesNotMatch(src, /--(?:ok|err)\b/, `${rel} zero --ok/--err`);

    if (f.endsWith(".css")) {
      assert.doesNotMatch(src, /#[0-9a-fA-F]{3,8}\b/, `${rel} zero raw hex`);
      assert.match(src, /\[hidden\]\s*\{\s*display:\s*none\s*!important;/);
      assert.match(src, /min-block-size:\s*44px/);
      assert.match(src, /min-inline-size:\s*44px/);
      continue;
    }
    if (!/\.(js|mjs|html)$/.test(f)) continue;
    assert.doesNotMatch(src, /\.innerHTML\b/, `${rel} must not use .innerHTML`);
    assert.doesNotMatch(
      src,
      /(?:color|background|fillStyle|strokeStyle)\s*[:=]\s*["']#[0-9a-fA-F]{3,8}["']/,
      `${rel} zero raw hex paint colors`,
    );

    const scan = blankStringsAndComments(f.endsWith(".html") ? blankNonScript(src) : src);
    for (const re of NON_LITERAL_STAGE_PATTERNS) {
      re.lastIndex = 0;
      const m = re.exec(scan);
      assert.equal(m, null, `${rel} matched NON_LITERAL_STAGE_PATTERNS: ${m?.[0]}`);
    }
  }

  const workerSrc = fs.readFileSync(path.join(MODEL_DIR, "worker.js"), "utf8");
  assert.ok(
    workerSrc.includes("https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/ort.wasm.min.mjs"),
    "worker.js must pin literal onnxruntime-web@1.21.0 ESM URL",
  );
  assert.ok(
    workerSrc.includes("https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/"),
    "worker.js must pin literal onnxruntime-web@1.21.0 wasmPaths",
  );
  assert.match(workerSrc, /let opQueue = Promise\.resolve\(\)/);
  assert.match(workerSrc, /const reqDisposeEpoch = disposeEpoch/);
  assert.match(workerSrc, /cancelledByEpoch/);
  assert.equal((workerSrc.match(/disposeEpoch \+= 1/g) || []).length, 1);

  const routes = [
    { rel: "models/pixelsprite-canvas-v2/index.html", canonical: "https://webai.show/models/pixelsprite-canvas-v2/" },
    { rel: "models/pixelsprite-canvas-v2/basics/index.html", canonical: "https://webai.show/models/pixelsprite-canvas-v2/basics/" },
    { rel: "models/pixelsprite-canvas-v2/practical/index.html", canonical: "https://webai.show/models/pixelsprite-canvas-v2/practical/" },
    { rel: "models/pixelsprite-canvas-v2/wild/index.html", canonical: "https://webai.show/models/pixelsprite-canvas-v2/wild/" },
    { rel: "models/pixelsprite-canvas-v2/multi-model/index.html", canonical: "https://webai.show/models/pixelsprite-canvas-v2/multi-model/" },
  ];

  for (const { rel, canonical } of routes) {
    const html = fs.readFileSync(path.join(ROOT, rel), "utf8");
    assert.ok(html.includes(`rel="canonical" href="${canonical}"`), `${rel} canonical`);
    assert.match(html, /<main[\s>]/, `${rel} <main>`);
    assert.match(html, /class="crumbs"/, `${rel} .crumbs`);
    assert.match(html, /class="ladder-nav"/, `${rel} .ladder-nav`);
    assert.match(html, /class="ps-license-note"/, `${rel} CC-BY-NC-4.0 notice`);
    assert.match(html, /CC BY-NC 4\.0/i, `${rel} CC BY-NC 4.0 text`);
    assert.match(html, /createModelLoader\(/, `${rel} createModelLoader`);
    assert.match(html, /modelId:\s*"ihor-umanets\/pixelsprite-canvas-v2"/, `${rel} literal modelId`);
    assert.match(html, /public\/styles\.css/, `${rel} public/styles.css`);
    assert.match(html, /pixelsprite\.css/, `${rel} pixelsprite.css`);
    assert.match(html, /classList\.toggle\("err"/, `${rel} .status.err`);
    assert.match(html, /onDispose:/, `${rel} onDispose`);
    assert.match(html, /pagehide/, `${rel} pagehide`);

    const panels = [...html.matchAll(/<details class="show-code"[^>]+data-src="([^"]+)"[^>]+data-lines="(\d+)-(\d+)"/g)];
    assert.ok(panels.length >= 1, `${rel} must expose >= 1 show-code panel`);
    const routeDir = path.dirname(path.join(ROOT, rel));
    for (const m of panels) {
      const targetPath = path.resolve(routeDir, m[1]);
      assert.equal(fs.existsSync(targetPath), true, `${rel} missing data-src ${m[1]}`);
      const lines = fs.readFileSync(targetPath, "utf8").split("\n");
      const start = Number(m[2]);
      const end = Number(m[3]);
      assert.ok(start >= 1 && end <= lines.length && start < end);
      assert.match(lines[start - 1], /function /);
      assert.equal(lines[end - 1].trim(), "}");
      const slice = lines
        .slice(start - 1, end)
        .join("\n")
        .replace(/^\s*export\s+(default\s+)?/gm, "");
      assert.doesNotThrow(() => new vm.Script(slice), `${rel} vm.Script failed on ${m[1]}:${start}-${end}`);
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
  assert.match(multiHtml, /modelId:\s*"BritishWerewolf\/U-2-Netp"/);
  assert.match(multiHtml, /clearInputError\(/);
  assert.match(multiHtml, /finally\s*\{[\s\S]*readingFile = false[\s\S]*syncControls\(\)/);

  const conf = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(conf), []);
  assert.equal(conf.suiteHash, computeSuiteHash(conf.assertions));

  const critique = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "_questions.json"), "utf8"));
  assert.deepEqual(validateCritique(critique), []);
});
