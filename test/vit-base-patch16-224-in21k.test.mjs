// Unit, lifecycle, TinyCLIP dynamic classNames, cam-guard, CSV/JSON safety, and static-contract
// tests for models/vit-base-patch16-224-in21k/ (ViT-Base Patch16-224 IN21k + TinyCLIP naming).
// Browser-free, network-free.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  ARCHITECTURE,
  buildForegroundMask,
  buildSimilarityMatrixCsv,
  CLUSTER_PRESET_IDS,
  clusterNearDuplicates,
  COMBINED_PIPELINE_MB,
  computeBoundedDimensions,
  computeNormDiagnostics,
  computePatchCorrespondence,
  computePatchPcaRgb,
  computePatchToPatchHeatmap,
  computeSimilarityMatrix,
  CORRESPONDENCE_PAIRS,
  DEVICE,
  DTYPE,
  escapeCsvCell,
  evaluateLooKnn,
  findMutualCorrespondences,
  flattenRgbaToWhiteRgb,
  formatExportCsv,
  formatExportJson,
  FP16_SIZE_MB,
  FP32_SIZE_MB,
  GRID_SIZE,
  HIDDEN_SIZE,
  IMAGE_SIZE,
  l2Norm,
  labelClustersFromZeroShot,
  LICENSE_NAME,
  MODEL_TYPE,
  NUM_HEADS,
  NUM_LAYERS,
  NUM_PARAMS_M,
  NUM_PATCHES,
  NUM_REGISTERS,
  ONNX_REPO,
  PATCH_SIZE,
  PRESET_IMAGES,
  Q4_SIZE_MB,
  Q4F16_SIZE_MB,
  rankNearestNeighbors,
  SLUG,
  TASK,
  TINYCLIP_ONNX_REPO,
  TINYCLIP_SIZE_MB,
  TOTAL_TENSOR_ELEMENTS,
  TOTAL_TOKENS,
  UINT8_SIZE_MB,
  unpackVitHiddenState,
  UPSTREAM_MODEL,
  validateImageDimensions,
  WASM_CONFIG_BYTES,
  WASM_DTYPE,
  WASM_ONNX_BYTES,
  WASM_PREPROCESSOR_BYTES,
  WASM_SIZE_MB,
  WASM_TOTAL_BYTES,
} from "../models/vit-base-patch16-224-in21k/vit21k-core.mjs";
import {
  createCamGuard,
  TinyClipStageClient,
  Vit21kEngine,
} from "../models/vit-base-patch16-224-in21k/vit21k.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");
const MODEL_DIR = path.join(ROOT, "models/vit-base-patch16-224-in21k");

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

test("metadata constants, exact HF blob sizes, and ledgered media/manifest.json presets", () => {
  assert.equal(SLUG, "vit-base-patch16-224-in21k");
  assert.equal(UPSTREAM_MODEL, "google/vit-base-patch16-224-in21k");
  assert.equal(ONNX_REPO, "Xenova/vit-base-patch16-224-in21k");
  assert.equal(TINYCLIP_ONNX_REPO, "onnx-community/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M-ONNX");
  assert.equal(TINYCLIP_SIZE_MB, 24.28);
  assert.equal(COMBINED_PIPELINE_MB, 111.73);
  assert.equal(TASK, "image-feature-extraction");
  assert.equal(ARCHITECTURE, "ViTModel");
  assert.equal(MODEL_TYPE, "vit");
  assert.equal(LICENSE_NAME, "Apache-2.0");
  assert.equal(NUM_PARAMS_M, 86.4);
  assert.equal(HIDDEN_SIZE, 768);
  assert.equal(NUM_LAYERS, 12);
  assert.equal(NUM_HEADS, 12);
  assert.equal(PATCH_SIZE, 16);
  assert.equal(IMAGE_SIZE, 224);
  assert.equal(GRID_SIZE, 14);
  assert.equal(NUM_PATCHES, 196);
  assert.equal(NUM_REGISTERS, 0);
  assert.equal(TOTAL_TOKENS, 197);
  assert.equal(TOTAL_TENSOR_ELEMENTS, 151296);
  assert.equal(DEVICE, "wasm");
  assert.equal(DTYPE, "q8");
  assert.equal(WASM_DTYPE, "q8");
  assert.equal(WASM_ONNX_BYTES, 87453205);
  assert.equal(WASM_CONFIG_BYTES, 521);
  assert.equal(WASM_PREPROCESSOR_BYTES, 327);
  assert.equal(WASM_TOTAL_BYTES, 87454053);
  assert.equal(WASM_SIZE_MB, 87.45);
  assert.equal(UINT8_SIZE_MB, 86.89);
  assert.equal(Q4_SIZE_MB, 56.73);
  assert.equal(Q4F16_SIZE_MB, 49.70);
  assert.equal(FP16_SIZE_MB, 171.92);
  assert.equal(FP32_SIZE_MB, 343.44);

  const manifest = JSON.parse(fs.readFileSync(path.join(ROOT, "media/manifest.json"), "utf8"));
  const manifestById = new Map(manifest.assets.map((a) => [a.id, a]));
  assert.ok(PRESET_IMAGES.length >= 12);
  for (const p of PRESET_IMAGES) {
    assert.match(p.repoPath, /^media\/assets\/[a-z0-9-]+\.jpg$/);
    assert.equal(fs.existsSync(path.join(ROOT, p.repoPath)), true, `Missing asset ${p.repoPath}`);
    const m = manifestById.get(p.id);
    assert.ok(m, `Preset ${p.id} must exist in media/manifest.json`);
    assert.equal(p.width, m.width);
    assert.equal(p.height, m.height);
    assert.equal(p.license, m.licenseName);
  }
  assert.ok(CORRESPONDENCE_PAIRS.length >= 4);
  assert.ok(CLUSTER_PRESET_IDS.length >= 6);
});

test("unpackVitHiddenState unpacks [1, 197, 768] cleanly and counts real NaN entries across 151,296 values", () => {
  const seqLen = 197;
  const hidden = 768;
  const buf = new Float32Array(seqLen * hidden);
  buf[0] = 10; // [CLS]
  for (let p = 0; p < 196; p++) {
    buf[(1 + p) * hidden + 4] = 3 + p * 0.025;
  }
  buf[2] = Number.NaN;
  buf[196 * hidden + 767] = Number.POSITIVE_INFINITY;

  const unpacked = unpackVitHiddenState(buf, [1, 197, 768]);
  assert.deepEqual(unpacked.dims, [1, 197, 768]);
  assert.equal(unpacked.patchStart, 1);
  assert.equal(unpacked.numRegisters, 0);
  assert.equal(unpacked.gridSize, 14);
  assert.equal(unpacked.numPatches, 196);
  assert.equal(unpacked.nanCount, 2);
  assert.ok(Math.abs(unpacked.clsNorm - 10) < 1e-5);
  assert.ok(Math.abs(unpacked.clsUnit[0] - 1) < 1e-5);
  assert.ok(Math.abs(unpacked.patchNorms[0] - 3.0) < 1e-4);
  assert.ok(Math.abs(unpacked.patchNorms[195] - (3 + 195 * 0.025)) < 1e-4);
});

test("computePatchToPatchHeatmap, PCA, norm diagnostics, correspondence, LOO k-NN, and zero-shot cluster naming", () => {
  const g = 4;
  const d = 8;
  const n = g * g;
  const flat = new Float32Array(n * d);
  for (let r = 0; r < g; r++) {
    for (let c = 0; c < g; c++) {
      const idx = r * g + c;
      const isCenter = r >= 1 && r <= 2 && c >= 1 && c <= 2;
      flat[idx * d + 0] = isCenter ? 3.0 : -3.0;
      flat[idx * d + 1] = r - 1.5;
      flat[idx * d + 2] = c - 1.5;
    }
  }
  const hm = computePatchToPatchHeatmap({
    patchUnitFlat: flat,
    gridSize: g,
    dim: d,
    queryRow: 1,
    queryCol: 1,
    highMatchThreshold: 0.6,
    topK: 3,
  });
  assert.equal(hm.simGrid.length, 16);
  assert.equal(hm.topMatches.length, 3);

  const pca = computePatchPcaRgb(flat, n, d);
  const fg = buildForegroundMask(pca.pc1, g, 0.5);
  assert.equal(fg.foregroundCount, 4);

  const norms = new Float32Array(196).fill(10);
  norms[2] = 36;
  norms[180] = 44;
  const diag = computeNormDiagnostics({
    clsNorm: 14,
    patchNorms: norms,
    gridSize: 14,
    outlierMultiplier: 1.5,
  });
  assert.equal(diag.outlierCount, 2);
  assert.equal(diag.topOutliers[0].index, 180);

  const A = new Float32Array(n * d);
  const B = new Float32Array(n * d);
  for (let i = 0; i < n; i++) {
    A[i * d + 7] = 1;
    B[i * d + 7] = 1;
  }
  A.set([1, 0, 0, 0, 0, 0, 0, 0], (1 * g + 2) * d);
  B.set([1, 0, 0, 0, 0, 0, 0, 0], (2 * g + 1) * d);
  const corr = computePatchCorrespondence({
    patchUnitFlatA: A,
    gridSizeA: g,
    patchUnitFlatB: B,
    gridSizeB: g,
    dim: d,
    queryRow: 1,
    queryCol: 2,
  });
  assert.equal(corr.bestRow, 2);
  assert.equal(corr.bestCol, 1);
  assert.equal(corr.cycleConsistent, true);
  const mutual = findMutualCorrespondences({
    patchUnitFlatA: A,
    gridSizeA: g,
    patchUnitFlatB: B,
    gridSizeB: g,
    dim: d,
  });
  assert.ok(mutual.totalMutualCount >= 1);

  const items = [
    {
      id: "c1",
      label: "Cat A",
      category: "Animal",
      embedding: [1, 0, 0],
      zsClassNames: ["cat", "pizza"],
      zsScores: [0.92, 0.08],
    },
    {
      id: "c2",
      label: "Cat B",
      category: "Animal",
      embedding: [0.96, 0.28, 0],
      zsClassNames: ["cat", "pizza"],
      zsScores: [0.88, 0.12],
    },
    {
      id: "p1",
      label: "Pizza",
      category: "Food",
      embedding: [0, 1, 0],
      zsClassNames: ["cat", "pizza"],
      zsScores: [0.05, 0.95],
    },
    {
      id: "p2",
      label: "Salad",
      category: "Food",
      embedding: [0.1, 0.99, 0],
      zsClassNames: ["cat", "pizza"],
      zsScores: [0.09, 0.91],
    },
  ];
  const nn = rankNearestNeighbors(items[0].embedding, items, { excludeId: "c1" });
  assert.equal(nn[0].id, "c2");
  const loo = evaluateLooKnn(items, 1);
  assert.equal(loo.top1Correct, 4);
  assert.equal(loo.top1Accuracy, 1);

  const { clusters } = clusterNearDuplicates(items, 0.85);
  assert.equal(clusters.length, 2);
  const byId = new Map(items.map((x) => [x.id, x]));
  const named = labelClustersFromZeroShot(clusters, byId);
  assert.deepEqual(named.map((c) => c.assignedConcept).sort(), ["cat", "pizza"]);
  assert.ok(l2Norm([3, 4]) === 5);
  assert.equal(computeSimilarityMatrix(items).length, 4);
});

test("image guards, formula-safe RFC 4180 CSV, and JSON exports", () => {
  assert.equal(validateImageDimensions(0, 100).ok, false);
  assert.equal(validateImageDimensions(640, 480).ok, true);
  assert.deepEqual(computeBoundedDimensions(1600, 800, 448), {
    width: 448,
    height: 224,
    scale: 448 / 1600,
  });
  const rgb = flattenRgbaToWhiteRgb(new Uint8ClampedArray([100, 150, 200, 0]), 1, 1);
  assert.deepEqual(Array.from(rgb), [255, 255, 255]);

  assert.equal(escapeCsvCell("=CMD()"), "'=CMD()");
  assert.equal(escapeCsvCell(" +1+2"), "' +1+2");
  assert.equal(escapeCsvCell("\t@SUM"), "'\t@SUM");
  assert.equal(formatExportCsv([], ["patchIndex", "row", "col"]), "patchIndex,row,col\r\n");

  const matCsv = buildSimilarityMatrixCsv(
    [
      { label: "photo", category: "A" },
      { label: "photo", category: "B" },
      { label: "=evil", category: "@cat" },
    ],
    [
      [1, 0.8, 0.1],
      [0.8, 1, 0.2],
      [0.1, 0.2, 1],
    ],
  );
  assert.match(matCsv, /^photo,category,photo \(sim\),photo \(#2\),'=evil\r\n/);

  const json = JSON.parse(formatExportJson({ latencyMs: 420 }));
  assert.equal(json.upstreamModel, "google/vit-base-patch16-224-in21k");
  assert.equal(json.onnxRepo, "Xenova/vit-base-patch16-224-in21k");
});

test("Vit21kEngine & TinyClipStageClient enforce coalesced load(), FIFO, dynamic classNames, and err.isDisposed", async () => {
  const spawned = [];
  const engine = new Vit21kEngine({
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

  spawned[0].emit("error", { message: "WASM load failed" });
  await assert.rejects(l1, /WASM load failed/);
  await assert.rejects(l2, /WASM load failed/);
  assert.equal(spawned[0].terminated, true);

  const retry = engine.load();
  assert.equal(spawned.length, 2);
  const loadMsg = spawned[1].posted.find((x) => x.msg.type === "load");
  spawned[1].emit("message", {
    data: { type: "ready", device: "wasm", dtype: "q8", sizeMB: 87.45, loadId: loadMsg.msg.loadId },
  });
  const info = await retry;
  assert.equal(info.sizeMB, 87.45);

  const rgb = new Uint8ClampedArray([10, 20, 30]);
  const f1 = engine.extract({ rgb, width: 1, height: 1 });
  const f2 = engine.extract({ rgb, width: 1, height: 1 });
  assert.equal(spawned[1].posted.filter((x) => x.msg.type === "extract").length, 1);

  const ex1 = spawned[1].posted.find((x) => x.msg.type === "extract");
  spawned[1].emit("message", {
    data: { type: "features", id: ex1.msg.id, dims: [1, 197, 768], nanCount: 0, ms: 390 },
  });
  const res1 = await f1;
  assert.deepEqual(res1.dims, [1, 197, 768]);
  assert.equal(spawned[1].posted.filter((x) => x.msg.type === "extract").length, 2);

  engine.dispose("Released cleanly");
  await assert.rejects(f2, (err) => err?.isDisposed === true);
  assert.equal(spawned[1].terminated, true);

  const clipWorkers = [];
  const clip = new TinyClipStageClient({
    workerFactory: () => {
      const w = createFakeWorker();
      clipWorkers.push(w);
      return w;
    },
  });
  const cl = clip.load();
  const cm = clipWorkers[0].posted.find((x) => x.msg.type === "load");
  clipWorkers[0].emit("message", {
    data: { type: "ready", device: "wasm", dtype: "q8", sizeMB: 24.28, loadId: cm.msg.loadId },
  });
  await cl;
  const cresP = clip.classify({ rgb, width: 1, height: 1, labels: ["cat", "pizza"] });
  const cjob = clipWorkers[0].posted.find((x) => x.msg.type === "classify");
  clipWorkers[0].emit("message", {
    data: {
      type: "result",
      id: cjob.msg.id,
      labels: ["cat", "pizza"],
      scores: [0.85, 0.15],
      ms: 68,
      nanCount: 0,
    },
  });
  const cres = await cresP;
  assert.deepEqual(cres.classNames, ["cat", "pizza"]);
  assert.equal(cres.scores[0].label, "cat");
  clip.dispose("Done");
});

test("createCamGuard handles late play() rejection, mid-await stop() abort, and track cleanup on pagehide", async () => {
  let stoppedTracks = 0;
  const fakeStream = {
    getTracks() {
      return [{
        stop() {
          stoppedTracks += 1;
        },
      }];
    },
  };
  const winListeners = new Map();
  const fakeWin = {
    addEventListener(t, fn) {
      winListeners.set(t, fn);
    },
    removeEventListener(t) {
      winListeners.delete(t);
    },
  };

  const guard1 = createCamGuard({ getUserMedia: async () => fakeStream, win: fakeWin });
  await assert.rejects(
    guard1.start({
      srcObject: null,
      pause() {},
      async play() {
        throw new Error("Autoplay blocked");
      },
    }),
    /Autoplay blocked/,
  );
  assert.equal(stoppedTracks, 1);

  let resolveGum;
  const guard2 = createCamGuard({
    getUserMedia: () =>
      new Promise((r) => {
        resolveGum = r;
      }),
    win: fakeWin,
  });
  const pending = guard2.start({ srcObject: null, pause() {}, async play() {} });
  guard2.stop();
  resolveGum(fakeStream);
  const res2 = await pending;
  assert.equal(res2.aborted, true);
  assert.equal(stoppedTracks, 2);

  const guard3 = createCamGuard({ getUserMedia: async () => fakeStream, win: fakeWin });
  await guard3.start({ srcObject: null, pause() {}, async play() {} });
  winListeners.get("pagehide")();
  assert.equal(stoppedTracks, 3);
  assert.equal(guard3.isActive, false);
});

test("all 5 routes, worker, css, and metadata satisfy static invariants, literal modelIds, >=44px targets, and schemas", () => {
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
    assert.doesNotMatch(
      src,
      /@huggingface\/transformers@3\.7\.5[.,;:!?)]/,
      `${rel} must have no punctuation after pin`,
    );
    const pinRe = /@huggingface\/transformers@([0-9]+\.[0-9]+\.[0-9]+[^/ \t"'<>`\n]*)/g;
    for (const pm of src.matchAll(pinRe)) {
      assert.equal(pm[1], "3.7.5", `${rel} must pin @huggingface/transformers@3.7.5`);
    }
    if (f.endsWith(".css")) {
      assert.doesNotMatch(src, /#[0-9a-fA-F]{3,8}\b/, `${rel} zero raw hex`);
      assert.doesNotMatch(src, /--(?:ok|err)\b/, `${rel} zero --ok/--err`);
      assert.match(src, /min-block-size:\s*44px/);
      assert.match(src, /min-inline-size:\s*44px/);
      continue;
    }
    if (!/\.(js|mjs|html)$/.test(f)) continue;
    assert.doesNotMatch(src, /\.innerHTML\b/, `${rel} must not use .innerHTML`);
    assert.doesNotMatch(src, /--(?:ok|err)\b/, `${rel} must not use --ok or --err`);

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
  assert.match(
    workerSrc,
    /pipeline\(\s*"image-feature-extraction"\s*,\s*"Xenova\/vit-base-patch16-224-in21k"/,
  );
  assert.match(workerSrc, /let opQueue = Promise\.resolve\(\)/);
  assert.match(workerSrc, /const reqDisposeEpoch = disposeEpoch/);
  assert.match(workerSrc, /cancelledByEpoch/);
  assert.equal((workerSrc.match(/disposeEpoch \+= 1/g) || []).length, 1);

  const routes = [
    {
      rel: "models/vit-base-patch16-224-in21k/index.html",
      canonical: "https://webai.show/models/vit-base-patch16-224-in21k/",
    },
    {
      rel: "models/vit-base-patch16-224-in21k/basics/index.html",
      canonical: "https://webai.show/models/vit-base-patch16-224-in21k/basics/",
    },
    {
      rel: "models/vit-base-patch16-224-in21k/practical/index.html",
      canonical: "https://webai.show/models/vit-base-patch16-224-in21k/practical/",
    },
    {
      rel: "models/vit-base-patch16-224-in21k/wild/index.html",
      canonical: "https://webai.show/models/vit-base-patch16-224-in21k/wild/",
    },
    {
      rel: "models/vit-base-patch16-224-in21k/multi-model/index.html",
      canonical: "https://webai.show/models/vit-base-patch16-224-in21k/multi-model/",
    },
  ];

  for (const { rel, canonical } of routes) {
    const html = fs.readFileSync(path.join(ROOT, rel), "utf8");
    assert.ok(html.includes(`rel="canonical" href="${canonical}"`), `${rel} canonical`);
    assert.match(html, /<main[\s>]/, `${rel} <main>`);
    assert.match(html, /class="crumbs"/, `${rel} .crumbs`);
    assert.match(html, /class="ladder-nav"/, `${rel} .ladder-nav`);
    assert.match(html, /createModelLoader\(/, `${rel} createModelLoader`);
    assert.match(html, /modelId:\s*"Xenova\/vit-base-patch16-224-in21k"/, `${rel} literal modelId`);
    assert.match(html, /public\/styles\.css/, `${rel} public/styles.css`);
    assert.match(html, /vit21k\.css/, `${rel} vit21k.css`);
    assert.equal(
      [...html.matchAll(/<script[^>]+public\/image-credit\.js/g)].length,
      1,
      `${rel} image-credit.js once`,
    );
    assert.match(html, /clearInputError\(/, `${rel} clearInputError()`);
    assert.match(html, /classList\.toggle\("err"/, `${rel} .status.err`);
    assert.match(
      html,
      /finally\s*\{[\s\S]*readingFile = false[\s\S]*syncControls\(\)/,
      `${rel} handleFiles try/finally`,
    );
    assert.match(html, /onDispose:/, `${rel} onDispose`);
    assert.match(html, /pagehide/, `${rel} pagehide`);
    assert.match(
      html,
      /<details class="show-code"[^>]+data-lines="\d+-\d+"/,
      `${rel} Show the code data-lines`,
    );

    const routeDir = path.dirname(path.join(ROOT, rel));
    for (
      const m of html.matchAll(
        /<details class="show-code"[^>]+data-src="([^"]+)"[^>]+data-lines="(\d+)-(\d+)"/g,
      )
    ) {
      const targetPath = path.resolve(routeDir, m[1]);
      assert.equal(fs.existsSync(targetPath), true, `${rel} missing data-src ${m[1]}`);
      const lines = fs.readFileSync(targetPath, "utf8").split("\n");
      const start = Number(m[2]);
      const end = Number(m[3]);
      assert.ok(start >= 1 && end <= lines.length && start < end);
      assert.match(lines[start - 1], /function /);
      assert.equal(lines[end - 1].trim(), "}");
    }
  }

  const multiHtml = fs.readFileSync(path.join(MODEL_DIR, "multi-model/index.html"), "utf8");
  assert.match(multiHtml, /<div data-model-pack><\/div>/);
  assert.match(multiHtml, /<div class="stage-cards">/);
  assert.equal((multiHtml.match(/group:\s*false/g) || []).length, 2);
  assert.equal((multiHtml.match(/label:\s*"Stage [12]/g) || []).length, 2);
  assert.match(multiHtml, /s1ReleasedAt = -Infinity/);
  assert.match(multiHtml, /s2ReleasedAt = -Infinity/);
  assert.match(multiHtml, /sibSnap\.state === "released"/);
  assert.match(multiHtml, /res\.classNames/);
  assert.match(multiHtml, /modelId:\s*"onnx-community\/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M-ONNX"/);

  const conf = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(conf), []);
  const critique = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "_questions.json"), "utf8"));
  assert.deepEqual(validateCritique(critique), []);
});
