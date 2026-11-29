// Unit, lifecycle, cam-guard, CSV/JSON safety, and static-contract tests for
// models/dinov2-base/ (DINOv2-Base + paired D-FINE Small Obj365 Re-ID).
// Browser-free, network-free.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  ARCHITECTURE,
  buildForegroundMask,
  buildSimilarityMatrixCsv,
  clusterNearDuplicates,
  COMBINED_PIPELINE_MB,
  computeBoundedDimensions,
  computeNormDiagnostics,
  computePatchCorrespondence,
  computePatchPcaRgb,
  computePatchToPatchHeatmap,
  computeSimilarityMatrix,
  CORRESPONDENCE_PAIRS,
  cosineSimilarity,
  DEVICE,
  DFINE_ONNX_REPO,
  DFINE_SIZE_MB,
  DFINE_UPSTREAM_MODEL,
  DTYPE,
  escapeCsvCell,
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
  l2Normalize,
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
  rankCropTwins,
  rankNearestNeighbors,
  REID_PRESETS,
  SLUG,
  TASK,
  TOTAL_TENSOR_ELEMENTS,
  TOTAL_TOKENS,
  UINT8_SIZE_MB,
  unpackDinov2HiddenState,
  UPSTREAM_MODEL,
  validateImageDimensions,
  WASM_BYTES,
  WASM_DTYPE,
  WASM_SIZE_MB,
} from "../models/dinov2-base/dinov2-core.mjs";
import { createCamGuard, Dinov2BaseEngine } from "../models/dinov2-base/dinov2.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");
const MODEL_DIR = path.join(ROOT, "models/dinov2-base");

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

test("metadata constants, exact blob sizes, and ledgered media/manifest.json presets", () => {
  assert.equal(SLUG, "dinov2-base");
  assert.equal(UPSTREAM_MODEL, "facebook/dinov2-base");
  assert.equal(ONNX_REPO, "Xenova/dinov2-base");
  assert.equal(DFINE_UPSTREAM_MODEL, "ustc-community/dfine-small-obj365");
  assert.equal(DFINE_ONNX_REPO, "onnx-community/dfine_s_obj365-ONNX");
  assert.equal(DFINE_SIZE_MB, 11.33);
  assert.equal(TASK, "image-feature-extraction");
  assert.equal(ARCHITECTURE, "Dinov2Model");
  assert.equal(MODEL_TYPE, "dinov2");
  assert.equal(LICENSE_NAME, "Apache-2.0");
  assert.equal(NUM_PARAMS_M, 86.6);
  assert.equal(HIDDEN_SIZE, 768);
  assert.equal(NUM_LAYERS, 12);
  assert.equal(NUM_HEADS, 12);
  assert.equal(PATCH_SIZE, 14);
  assert.equal(IMAGE_SIZE, 224);
  assert.equal(GRID_SIZE, 16);
  assert.equal(NUM_PATCHES, 256);
  assert.equal(NUM_REGISTERS, 0);
  assert.equal(TOTAL_TOKENS, 257);
  assert.equal(TOTAL_TENSOR_ELEMENTS, 197376);
  assert.equal(DEVICE, "wasm");
  assert.equal(DTYPE, "q8");
  assert.equal(WASM_DTYPE, "q8");
  assert.equal(WASM_BYTES, 90974542);
  assert.equal(WASM_SIZE_MB, 90.97);
  assert.equal(UINT8_SIZE_MB, 87.00);
  assert.equal(Q4_SIZE_MB, 56.43);
  assert.equal(Q4F16_SIZE_MB, 49.54);
  assert.equal(FP16_SIZE_MB, 173.48);
  assert.equal(FP32_SIZE_MB, 346.56);
  assert.equal(COMBINED_PIPELINE_MB, 102.3);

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
  assert.ok(REID_PRESETS.length >= 4);
});

test("unpackDinov2HiddenState unpacks [1, 257, 768] cleanly and counts real NaN entries across 197,376 values", () => {
  const seqLen = 257;
  const hidden = 768;
  const buf = new Float32Array(seqLen * hidden);
  buf[0] = 12; // [CLS]
  for (let p = 0; p < 256; p++) {
    buf[(1 + p) * hidden + 5] = 4 + p * 0.02;
  }
  // Inject two NaN/Inf values to verify real nanCount across all 197,376 entries
  buf[3] = Number.NaN;
  buf[256 * hidden + 767] = Number.POSITIVE_INFINITY;

  const unpacked = unpackDinov2HiddenState(buf, [1, 257, 768]);
  assert.deepEqual(unpacked.dims, [1, 257, 768]);
  assert.equal(unpacked.patchStart, 1);
  assert.equal(unpacked.numRegisters, 0);
  assert.equal(unpacked.gridSize, 16);
  assert.equal(unpacked.numPatches, 256);
  assert.equal(unpacked.nanCount, 2);
  assert.ok(Math.abs(unpacked.clsNorm - 12) < 1e-5);
  assert.ok(Math.abs(unpacked.clsUnit[0] - 1) < 1e-5);
  assert.ok(Math.abs(unpacked.patchNorms[0] - 4.0) < 1e-4);
  assert.ok(Math.abs(unpacked.patchNorms[255] - (4 + 255 * 0.02)) < 1e-4);
});

test("computePatchToPatchHeatmap computes exact 16x16 similarity and high-match counts", () => {
  const g = 4;
  const d = 4;
  const n = g * g;
  const flat = new Float32Array(n * d);
  for (let i = 0; i < n; i++) {
    flat[i * d + (i < 4 ? 0 : 1)] = 1;
  }
  const hm = computePatchToPatchHeatmap({
    patchUnitFlat: flat,
    gridSize: g,
    dim: d,
    queryRow: 0,
    queryCol: 1,
    highMatchThreshold: 0.6,
    topK: 3,
  });
  assert.equal(hm.simGrid.length, 16);
  assert.equal(hm.highMatchCount, 4);
  assert.ok(Math.abs(hm.simGrid[0] - 1) < 1e-5);
  assert.ok(Math.abs(hm.simGrid[5]) < 1e-5);
  assert.equal(hm.topMatches.length, 3);
});

test("computePatchPcaRgb, buildForegroundMask, and computeNormDiagnostics detect clusters and high-norm artifact spikes", () => {
  const g = 4;
  const n = g * g;
  const d = 8;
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
  const pca1 = computePatchPcaRgb(flat, n, d);
  const pca2 = computePatchPcaRgb(flat, n, d);
  assert.deepEqual(Array.from(pca1.rgb), Array.from(pca2.rgb));
  const fg = buildForegroundMask(pca1.pc1, g, 0.5);
  assert.equal(fg.foregroundCount, 4);

  const norms = new Float32Array(256).fill(10);
  norms[1] = 35;
  norms[240] = 42;
  const diag = computeNormDiagnostics({
    clsNorm: 14,
    patchNorms: norms,
    gridSize: 16,
    outlierMultiplier: 1.5,
  });
  assert.equal(diag.outlierCount, 2);
  assert.equal(diag.topOutliers[0].index, 240);
  assert.ok(diag.maxToMedianRatio > 4);
});

test("computePatchCorrespondence, findMutualCorrespondences, clustering, and rankCropTwins work accurately", () => {
  const g = 4;
  const d = 4;
  const n = g * g;
  const A = new Float32Array(n * d);
  const B = new Float32Array(n * d);
  for (let i = 0; i < n; i++) {
    A[i * d + 3] = 1;
    B[i * d + 3] = 1;
  }
  A.set([1, 0, 0, 0], (1 * g + 2) * d);
  B.set([1, 0, 0, 0], (2 * g + 1) * d);

  const corr = computePatchCorrespondence({
    patchUnitFlatA: A,
    gridSizeA: g,
    patchUnitFlatB: B,
    gridSizeB: g,
    dim: d,
    queryRow: 1,
    queryCol: 2,
    topK: 3,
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
    maxPairs: 5,
  });
  assert.ok(mutual.totalMutualCount >= 1);

  const items = [
    { id: "a1", label: "Cup A", category: "Portrait", embedding: [1, 0, 0] },
    { id: "a2", label: "Cup B", category: "Portrait", embedding: [0.98, 0.2, 0] },
    { id: "b1", label: "Pizza", category: "Food", embedding: [0, 0, 1] },
  ];
  const nn = rankNearestNeighbors(items[0].embedding, items, { excludeId: "a1" });
  assert.equal(nn[0].id, "a2");
  const cl = clusterNearDuplicates(items, 0.85);
  assert.equal(cl.clusters.filter((c) => c.isDuplicateGroup).length, 1);

  const crops = [
    { id: "c1", label: "Orange", sourceLabel: "Fruit", detScore: 0.9, embedding: [1, 0, 0] },
    { id: "c2", label: "Orange", sourceLabel: "Fruit", detScore: 0.85, embedding: [0.95, 0.1, 0] },
    { id: "c3", label: "Chair", sourceLabel: "Room", detScore: 0.7, embedding: [0, 1, 0] },
  ];
  const twins = rankCropTwins(0, crops);
  assert.equal(twins[0].id, "c2");
  assert.equal(twins[0].sameLabel, true);
});

test("image guards, formula-safe RFC 4180 CSV (incl. empty rows & collisions), and JSON exports", () => {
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
  assert.equal(escapeCsvCell("\n@SUM"), '"\'\n@SUM"');

  const emptyCsv = formatExportCsv([], ["patchIndex", "row", "col"]);
  assert.equal(emptyCsv, "patchIndex,row,col\r\n");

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
  assert.equal(json.upstreamModel, "facebook/dinov2-base");
  assert.equal(json.onnxRepo, "Xenova/dinov2-base");
  assert.equal("model" in json, false);
});

test("Dinov2BaseEngine enforces coalesced load(), FIFO serialization, error recovery, and err.isDisposed on dispose()", async () => {
  const spawned = [];
  const engine = new Dinov2BaseEngine({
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

  spawned[0].emit("error", { message: "WASM load boom" });
  await assert.rejects(l1, /WASM load boom/);
  await assert.rejects(l2, /WASM load boom/);
  assert.equal(spawned[0].terminated, true);

  const retry = engine.load();
  assert.equal(spawned.length, 2);
  const loadMsg = spawned[1].posted.find((x) => x.msg.type === "load");
  spawned[1].emit("message", {
    data: { type: "ready", device: "wasm", dtype: "q8", sizeMB: 90.97, loadId: loadMsg.msg.loadId },
  });
  const info = await retry;
  assert.equal(info.device, "wasm");
  assert.equal(info.sizeMB, 90.97);

  const rgb = new Uint8ClampedArray([10, 20, 30]);
  const f1 = engine.extract({ rgb, width: 1, height: 1 });
  const f2 = engine.extract({ rgb, width: 1, height: 1 });
  assert.equal(spawned[1].posted.filter((x) => x.msg.type === "extract").length, 1);

  const ex1 = spawned[1].posted.find((x) => x.msg.type === "extract");
  spawned[1].emit("message", {
    data: { type: "features", id: ex1.msg.id, dims: [1, 257, 768], nanCount: 0, ms: 410 },
  });
  const res1 = await f1;
  assert.deepEqual(res1.dims, [1, 257, 768]);
  assert.equal(spawned[1].posted.filter((x) => x.msg.type === "extract").length, 2);

  engine.dispose("Released cleanly");
  let caught = null;
  try {
    await f2;
  } catch (err) {
    caught = err;
  }
  assert.ok(caught);
  assert.equal(caught.isDisposed, true);
  assert.equal(spawned[1].terminated, true);
  assert.equal(engine.ready, false);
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

  const guard1 = createCamGuard({
    getUserMedia: async () => fakeStream,
    win: fakeWin,
  });
  const badVideo = {
    srcObject: null,
    pause() {},
    async play() {
      throw new Error("Autoplay blocked");
    },
  };
  await assert.rejects(guard1.start(badVideo), /Autoplay blocked/);
  assert.equal(stoppedTracks, 1);
  assert.equal(guard1.isActive, false);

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

  const guard3 = createCamGuard({
    getUserMedia: async () => fakeStream,
    win: fakeWin,
  });
  const okRes = await guard3.start({ srcObject: null, pause() {}, async play() {} });
  assert.equal(okRes.aborted, false);
  assert.equal(guard3.isActive, true);
  winListeners.get("pagehide")();
  assert.equal(stoppedTracks, 3);
  assert.equal(guard3.isActive, false);
});

test("all 5 routes, worker, and metadata satisfy static invariants, literal modelIds, >=44px targets, and schemas", () => {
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
    if (!/\.(js|mjs|html|json)$/.test(f)) continue;
    const src = fs.readFileSync(f, "utf8");
    const rel = path.relative(ROOT, f);
    assert.doesNotMatch(
      src,
      /@huggingface\/transformers@3\.7\.5[.,;:!?)]/,
      `${rel} must have no punctuation after pin`,
    );
    const pinRe = /@huggingface\/transformers@([0-9]+\.[0-9]+\.[0-9]+[^/ \t"'<>`\n]*)/g;
    for (const pm of src.matchAll(pinRe)) {
      assert.equal(
        pm[1],
        "3.7.5",
        `${rel} must pin @huggingface/transformers@3.7.5 (got ${pm[1]})`,
      );
    }
    if (!/\.(js|mjs|html)$/.test(f)) continue;
    assert.doesNotMatch(src, /\.innerHTML\b/, `${rel} must not use .innerHTML`);
    assert.doesNotMatch(src, /--(?:ok|err)\b/, `${rel} must not use --ok or --err tokens`);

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
  assert.match(workerSrc, /pipeline\(\s*"image-feature-extraction"\s*,\s*"Xenova\/dinov2-base"/);
  assert.match(workerSrc, /let opQueue = Promise\.resolve\(\)/);
  assert.match(workerSrc, /const reqDisposeEpoch = disposeEpoch/);
  assert.match(workerSrc, /cancelledByEpoch/);
  assert.equal(
    (workerSrc.match(/disposeEpoch \+= 1/g) || []).length,
    1,
    "disposeEpoch must be bumped once synchronously on dispose",
  );

  const routes = [
    { rel: "models/dinov2-base/index.html", canonical: "https://webai.show/models/dinov2-base/" },
    {
      rel: "models/dinov2-base/basics/index.html",
      canonical: "https://webai.show/models/dinov2-base/basics/",
    },
    {
      rel: "models/dinov2-base/practical/index.html",
      canonical: "https://webai.show/models/dinov2-base/practical/",
    },
    {
      rel: "models/dinov2-base/wild/index.html",
      canonical: "https://webai.show/models/dinov2-base/wild/",
    },
    {
      rel: "models/dinov2-base/multi-model/index.html",
      canonical: "https://webai.show/models/dinov2-base/multi-model/",
    },
  ];

  for (const { rel, canonical } of routes) {
    const html = fs.readFileSync(path.join(ROOT, rel), "utf8");
    assert.ok(html.includes(`rel="canonical" href="${canonical}"`), `${rel} canonical`);
    assert.match(html, /<main[\s>]/, `${rel} <main>`);
    assert.match(html, /class="crumbs"/, `${rel} .crumbs`);
    assert.match(html, /class="ladder-nav"/, `${rel} .ladder-nav`);
    assert.match(html, /createModelLoader\(/, `${rel} createModelLoader`);
    assert.match(html, /modelId:\s*"Xenova\/dinov2-base"/, `${rel} literal modelId`);
    assert.match(html, /public\/styles\.css/, `${rel} public/styles.css`);
    assert.equal(
      [...html.matchAll(/<script[^>]+public\/image-credit\.js/g)].length,
      1,
      `${rel} image-credit.js once`,
    );
    assert.match(html, /classList\.toggle\("err"/, `${rel} .status.err`);
    assert.match(html, /onDispose:/, `${rel} onDispose`);
    assert.match(html, /pagehide/, `${rel} pagehide`);
    assert.match(html, /min-block-size:\s*44px/, `${rel} min-block-size 44px`);
    assert.match(html, /min-inline-size:\s*44px/, `${rel} min-inline-size 44px`);
    assert.match(
      html,
      /<details class="show-code"[^>]+data-lines="\d+-\d+"/,
      `${rel} Show the code data-lines`,
    );
    assert.match(html, /<summary>Show the code/, `${rel} Show the code summary`);
    for (const m of html.matchAll(/<style>([\s\S]*?)<\/style>/g)) {
      assert.doesNotMatch(m[1], /#[0-9a-fA-F]{3,8}\b/, `${rel} zero raw hex`);
    }
  }

  const overviewHtml = fs.readFileSync(path.join(MODEL_DIR, "index.html"), "utf8");
  assert.match(overviewHtml, /createCamGuard\(/);
  assert.match(overviewHtml, /camBtn\.disabled = camStarting/);
  assert.match(overviewHtml, /nanCount/);

  const practicalHtml = fs.readFileSync(path.join(MODEL_DIR, "practical/index.html"), "utf8");
  assert.match(practicalHtml, /type="file"[^>]*multiple/);
  assert.match(practicalHtml, /id="cancelBtn"/);
  assert.match(practicalHtml, /hasInputError/);

  const wildHtml = fs.readFileSync(path.join(MODEL_DIR, "wild/index.html"), "utf8");
  assert.match(wildHtml, /id="pairCreditStrip"/);

  const multiHtml = fs.readFileSync(path.join(MODEL_DIR, "multi-model/index.html"), "utf8");
  assert.match(multiHtml, /<div data-model-pack><\/div>/);
  assert.equal((multiHtml.match(/group:\s*false/g) || []).length, 2);
  assert.equal((multiHtml.match(/label:\s*"Stage [12]/g) || []).length, 2);
  assert.match(multiHtml, /createModelPack\(/);
  assert.match(multiHtml, /modelId:\s*"onnx-community\/dfine_s_obj365-ONNX"/);
  assert.match(multiHtml, /dfine-small-obj365\/dfine365\.js/);

  for (const { rel } of routes) {
    const html = fs.readFileSync(path.join(ROOT, rel), "utf8");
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
      assert.ok(
        start >= 1 && end <= lines.length && start < end,
        `${rel} invalid data-lines ${start}-${end}`,
      );
      assert.match(
        lines[start - 1],
        /function /,
        `${rel} line ${start} in ${m[1]} should start a function`,
      );
      assert.equal(lines[end - 1].trim(), "}", `${rel} line ${end} in ${m[1]} should end with '}'`);
    }
  }

  const conf = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(conf), []);
  const critique = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "_questions.json"), "utf8"));
  assert.deepEqual(validateCritique(critique), []);
});
