// Unit, lifecycle, Bio_ClinicalBERT Stage 2 client, CSV/JSON safety, zero-raster provenance,
// and static-contract tests for models/rad-dino/ (Microsoft RAD-DINO + Bio_ClinicalBERT).
// Browser-free, network-free.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  ARCHITECTURE,
  BIO_CLINICALBERT_ONNX_REPO,
  BIO_CLINICALBERT_SIZE_MB,
  BIO_CLINICALBERT_UPSTREAM,
  buildForegroundMask,
  buildResearchStudyNote,
  buildSimilarityMatrixCsv,
  CATALOGUE_SIZE_MB,
  classifyPatchZone,
  clusterNearDuplicates,
  COMBINED_PIPELINE_MB,
  computeBoundedDimensions,
  computeNormDiagnostics,
  computePatchPcaRgb,
  computePatchToPatchHeatmap,
  computePerturbationDrift,
  computeQuadrantTelemetry,
  computeSimilarityMatrix,
  CORE_PHANTOM_IDS,
  DEFAULT_CLINICAL_CANDIDATES,
  DEVICE,
  DTYPE,
  escapeCsvCell,
  flattenRgbaToBlackRgb,
  formatExportCsv,
  formatExportJson,
  FP16_SIZE_MB,
  FP32_SIZE_MB,
  GRID_SIZE,
  HIDDEN_SIZE,
  IMAGE_SIZE,
  l2Norm,
  LICENSE_NAME,
  LUNG_QUADRANTS,
  MODEL_TYPE,
  NAME,
  NUM_HEADS,
  NUM_LAYERS,
  NUM_PARAMS_M,
  NUM_PATCHES,
  NUM_REGISTERS,
  ONNX_REPO,
  PATCH_SIZE,
  PERTURBATION_SPECS,
  PHANTOM_PLATES,
  Q4_SIZE_MB,
  Q4F16_SIZE_MB,
  RADIOGRAPH_MEAN,
  RADIOGRAPH_STD,
  rankNearestNeighbors,
  rankStudyNoteMatches,
  RESEARCH_DISCLAIMER,
  SLUG,
  STUDY_NOTE_TEMPLATES,
  TASK,
  TOTAL_TENSOR_ELEMENTS,
  TOTAL_TOKENS,
  unpackRadDinoHiddenState,
  UPSTREAM_MODEL,
  validateImageDimensions,
  WASM_CONFIG_BYTES,
  WASM_DTYPE,
  WASM_ONNX_BYTES,
  WASM_PREPROCESSOR_BYTES,
  WASM_SIZE_MB,
  WASM_TOTAL_BYTES,
} from "../models/rad-dino/rad-core.mjs";
import { BioClinicalBertStageClient, RadDinoEngine } from "../models/rad-dino/rad.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");
const MODEL_DIR = path.join(ROOT, "models/rad-dino");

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

test("metadata constants, exact HF blob sizes, radiograph norm, and procedural phantom registry", () => {
  assert.equal(SLUG, "rad-dino");
  assert.equal(NAME, "rad-dino");
  assert.equal(UPSTREAM_MODEL, "microsoft/rad-dino");
  assert.equal(ONNX_REPO, "onnx-community/rad-dino-ONNX");
  assert.equal(BIO_CLINICALBERT_UPSTREAM, "emilyalsentzer/Bio_ClinicalBERT");
  assert.equal(BIO_CLINICALBERT_ONNX_REPO, "onnx-community/Bio_ClinicalBERT-ONNX");
  assert.equal(BIO_CLINICALBERT_SIZE_MB, 131);
  assert.equal(COMBINED_PIPELINE_MB, 221.95);
  assert.equal(TASK, "image-feature-extraction");
  assert.equal(ARCHITECTURE, "Dinov2Model");
  assert.equal(MODEL_TYPE, "dinov2");
  assert.equal(LICENSE_NAME, "MIT");
  assert.equal(NUM_PARAMS_M, 86.6);
  assert.equal(HIDDEN_SIZE, 768);
  assert.equal(NUM_LAYERS, 12);
  assert.equal(NUM_HEADS, 12);
  assert.equal(PATCH_SIZE, 14);
  assert.equal(IMAGE_SIZE, 518);
  assert.equal(GRID_SIZE, 37);
  assert.equal(NUM_PATCHES, 1369);
  assert.equal(NUM_REGISTERS, 0);
  assert.equal(TOTAL_TOKENS, 1370);
  assert.equal(TOTAL_TENSOR_ELEMENTS, 1052160);
  assert.deepEqual([...RADIOGRAPH_MEAN], [0.5307, 0.5307, 0.5307]);
  assert.deepEqual([...RADIOGRAPH_STD], [0.2583, 0.2583, 0.2583]);
  assert.equal(DEVICE, "wasm");
  assert.equal(DTYPE, "q8");
  assert.equal(WASM_DTYPE, "q8");
  assert.equal(WASM_ONNX_BYTES, 90948899);
  assert.equal(WASM_CONFIG_BYTES, 986);
  assert.equal(WASM_PREPROCESSOR_BYTES, 442);
  assert.equal(WASM_TOTAL_BYTES, 90950327);
  assert.equal(WASM_SIZE_MB, 90.95);
  assert.equal(CATALOGUE_SIZE_MB, 91.0);
  assert.equal(Q4_SIZE_MB, 59.96);
  assert.equal(Q4F16_SIZE_MB, 53.47);
  assert.equal(FP16_SIZE_MB, 175.55);
  assert.equal(FP32_SIZE_MB, 346.61);
  assert.match(RESEARCH_DISCLAIMER, /research purposes only/i);
  assert.match(RESEARCH_DISCLAIMER, /not intended for clinical/i);

  assert.ok(PHANTOM_PLATES.length >= 6);
  assert.equal(CORE_PHANTOM_IDS.length, 4);
  assert.equal(LUNG_QUADRANTS.length, 5);
  assert.equal(PERTURBATION_SPECS.length, 4);
  assert.equal(STUDY_NOTE_TEMPLATES.length, 4);
  assert.ok(DEFAULT_CLINICAL_CANDIDATES.length >= 8);
});

test("unpackRadDinoHiddenState slices [1, 1370, 768] into [CLS] + 37x37 patches and counts real NaNs", () => {
  const seqLen = 1370;
  const hidden = 768;
  const buf = new Float32Array(seqLen * hidden);
  buf[0] = 12; // [CLS]
  for (let p = 0; p < 1369; p++) {
    buf[(1 + p) * hidden + 3] = 2 + p * 0.005;
  }
  buf[5] = Number.NaN;
  buf[1369 * hidden + 767] = Number.POSITIVE_INFINITY;

  const unpacked = unpackRadDinoHiddenState(buf, [1, 1370, 768]);
  assert.deepEqual(unpacked.dims, [1, 1370, 768]);
  assert.equal(unpacked.patchStart, 1);
  assert.equal(unpacked.numRegisters, 0);
  assert.equal(unpacked.gridSize, 37);
  assert.equal(unpacked.numPatches, 1369);
  assert.equal(unpacked.nanCount, 2);
  assert.ok(Math.abs(unpacked.clsNorm - 12) < 1e-5);
  assert.ok(Math.abs(unpacked.clsUnit[0] - 1) < 1e-5);
  assert.ok(Math.abs(unpacked.patchNorms[0] - 2.0) < 1e-4);
  assert.ok(Math.abs(unpacked.patchNorms[1368] - (2 + 1368 * 0.005)) < 1e-3);
  assert.equal(unpacked.clsSample.length, 5);
});

test("patch heatmap, quadrant telemetry, PCA, norm diagnostics, perturbation drift, k-NN, and study-note ranking", () => {
  assert.equal(classifyPatchZone(12, 10, 37), "Right Upper Lung");
  assert.equal(classifyPatchZone(23, 10, 37), "Right Lower Lung");
  assert.equal(classifyPatchZone(12, 26, 37), "Left Upper Lung");
  assert.equal(classifyPatchZone(23, 26, 37), "Left Lower Lung");
  assert.equal(classifyPatchZone(22, 18, 37), "Mediastinum / Cardiac");
  assert.equal(classifyPatchZone(0, 0, 37), "Thoracic Border / Soft Tissue");

  const g = 6;
  const d = 8;
  const n = g * g;
  const flatA = new Float32Array(n * d);
  const flatB = new Float32Array(n * d);
  const normsA = new Float32Array(n).fill(10);
  for (let r = 0; r < g; r++) {
    for (let c = 0; c < g; c++) {
      const idx = r * g + c;
      const isCenter = r >= 2 && r <= 3 && c >= 2 && c <= 3;
      flatA[idx * d + 0] = isCenter ? 1 : 0;
      flatA[idx * d + 1] = isCenter ? 0 : 1;
      flatB[idx * d + 0] = flatA[idx * d + 0];
      flatB[idx * d + 1] = flatA[idx * d + 1];
    }
  }
  // Inject localized drift in one cell
  flatB[(4 * g + 1) * d + 0] = 0;
  flatB[(4 * g + 1) * d + 1] = 0;
  flatB[(4 * g + 1) * d + 2] = 1;
  normsA[4 * g + 1] = 24;

  const hm = computePatchToPatchHeatmap({
    patchUnitFlat: flatA,
    gridSize: g,
    dim: d,
    queryRow: 2,
    queryCol: 2,
    highMatchThreshold: 0.65,
    topK: 3,
  });
  assert.equal(hm.simGrid.length, 36);
  assert.equal(hm.topMatches.length, 3);

  const qTel = computeQuadrantTelemetry({
    patchNorms: normsA,
    patchUnitFlat: flatA,
    simGrid: hm.simGrid,
    gridSize: g,
    dim: d,
  });
  assert.equal(qTel.zones.length, 5);
  assert.ok(qTel.bilateralCosine >= -1 && qTel.bilateralCosine <= 1);

  const pca = computePatchPcaRgb(flatA, n, d, { iterations: 12 });
  assert.equal(pca.rgb.length, n * 3);
  const fg = buildForegroundMask(pca.pc1, g, 0);
  assert.ok(fg.foregroundCount > 0 && fg.foregroundCount <= n);

  const diag = computeNormDiagnostics({
    clsNorm: 14,
    patchNorms: normsA,
    gridSize: g,
    outlierMultiplier: 1.5,
  });
  assert.equal(diag.outlierCount, 1);
  assert.equal(diag.topOutliers[0].index, 4 * g + 1);

  const drift = computePerturbationDrift(
    {
      gridSize: g,
      hidden: d,
      clsUnit: new Float32Array([1, 0, 0, 0, 0, 0, 0, 0]),
      meanPatchUnit: new Float32Array([1, 0, 0, 0, 0, 0, 0, 0]),
      patchUnitFlat: flatA,
    },
    {
      gridSize: g,
      hidden: d,
      clsUnit: new Float32Array([0.8, 0.6, 0, 0, 0, 0, 0, 0]),
      meanPatchUnit: new Float32Array([0.9, 0.4359, 0, 0, 0, 0, 0, 0]),
      patchUnitFlat: flatB,
    },
    { gridSize: g },
  );
  assert.ok(Math.abs(drift.clsCosine - 0.8) < 1e-4);
  assert.ok(Math.abs(drift.clsDrift - 0.2) < 1e-4);
  assert.equal(drift.peakDriftRow, 4);
  assert.equal(drift.peakDriftCol, 1);

  const items = [
    { id: "p1", label: "Baseline", category: "Baseline", embedding: [1, 0, 0] },
    { id: "p2", label: "Baseline Copy", category: "Baseline", embedding: [0.98, 0.2, 0] },
    { id: "p3", label: "Opacity", category: "Parenchymal", embedding: [0, 1, 0] },
  ];
  const nn = rankNearestNeighbors(items[0].embedding, items, { excludeId: "p1" });
  assert.equal(nn[0].id, "p2");
  assert.equal(computeSimilarityMatrix(items).length, 3);
  const { clusters } = clusterNearDuplicates(items, 0.9);
  assert.equal(clusters.length, 2);
  assert.equal(l2Norm([3, 4]), 5);

  const noteBaseline = buildResearchStudyNote({
    phantomId: "symmetric-baseline",
    clsDriftFromBaseline: 0.001,
    asymmetryIndex: 0.01,
  });
  assert.equal(noteBaseline.inferredFocus, "Symmetric / Baseline");
  assert.ok(noteBaseline.maskedNote.includes("[MASK]"));

  const noteOpacity = buildResearchStudyNote({
    phantomId: "unilateral-opacity",
    clsDriftFromBaseline: 0.16,
    topDriftQuadrant: { id: "right-lower", label: "Right Lower Lung" },
    asymmetryIndex: 0.12,
  });
  assert.equal(noteOpacity.inferredFocus, "Right Lower Lung");
  assert.ok(noteOpacity.maskedNote.includes("[MASK]"));

  const rankedNotes = rankStudyNoteMatches({
    inferredFocus: "Right Lower Lung",
    topDriftQuadrant: { id: "right-lower", label: "Right Lower Lung" },
    candidateScores: [
      { word: "opacity", prob: 0.62, logit: 12.1 },
      { word: "clear", prob: 0.04, logit: 6.2 },
    ],
  });
  assert.equal(rankedNotes[0].id, "note-opacity");
  assert.equal(rankedNotes[0].rank, 1);
});

test("image guards, formula-safe RFC 4180 CSV, and JSON exports include research disclaimer", () => {
  assert.equal(validateImageDimensions(0, 518).ok, false);
  assert.equal(validateImageDimensions(518, 518).ok, true);
  assert.deepEqual(computeBoundedDimensions(1036, 518, 518), {
    width: 518,
    height: 259,
    scale: 0.5,
  });
  const rgb = flattenRgbaToBlackRgb(new Uint8ClampedArray([200, 100, 50, 0]), 1, 1);
  assert.deepEqual(Array.from(rgb), [0, 0, 0]);

  assert.equal(escapeCsvCell("=CMD()"), "'=CMD()");
  assert.equal(escapeCsvCell(" +1+2"), "' +1+2");
  assert.equal(escapeCsvCell("\t@SUM"), "'\t@SUM");
  assert.equal(formatExportCsv([], ["patchIndex", "row", "col"]), "patchIndex,row,col\r\n");

  const matCsv = buildSimilarityMatrixCsv(
    [
      { label: "phantom", category: "A" },
      { label: "phantom", category: "B" },
      { label: "=evil", category: "@cat" },
    ],
    [
      [1, 0.9, 0.2],
      [0.9, 1, 0.3],
      [0.2, 0.3, 1],
    ],
  );
  assert.match(matCsv, /^phantom,category,phantom \(sim\),phantom \(#2\),'=evil\r\n/);

  const json = JSON.parse(formatExportJson({ latencyMs: 4900 }));
  assert.equal(json.upstreamModel, "microsoft/rad-dino");
  assert.equal(json.onnxRepo, "onnx-community/rad-dino-ONNX");
  assert.match(json.disclaimer, /not intended for clinical/i);
});

test("RadDinoEngine & BioClinicalBertStageClient enforce coalesced load(), FIFO, validation, and err.isDisposed", async () => {
  const spawned = [];
  const engine = new RadDinoEngine({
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
    data: { type: "ready", device: "wasm", dtype: "q8", sizeMB: 90.95, loadId: loadMsg.msg.loadId },
  });
  const info = await retry;
  assert.equal(info.sizeMB, 90.95);

  const rgb = new Uint8ClampedArray([10, 20, 30]);
  const f1 = engine.extract({ rgb, width: 1, height: 1 });
  const f2 = engine.extract({ rgb, width: 1, height: 1 });
  assert.equal(spawned[1].posted.filter((x) => x.msg.type === "extract").length, 1);

  const ex1 = spawned[1].posted.find((x) => x.msg.type === "extract");
  spawned[1].emit("message", {
    data: { type: "features", id: ex1.msg.id, dims: [1, 1370, 768], nanCount: 0, ms: 4800 },
  });
  const res1 = await f1;
  assert.deepEqual(res1.dims, [1, 1370, 768]);
  assert.equal(spawned[1].posted.filter((x) => x.msg.type === "extract").length, 2);

  engine.dispose("Released cleanly");
  await assert.rejects(f2, (err) => err?.isDisposed === true);
  assert.equal(spawned[1].terminated, true);

  const bioWorkers = [];
  const bio = new BioClinicalBertStageClient({
    workerFactory: () => {
      const w = createFakeWorker();
      bioWorkers.push(w);
      return w;
    },
  });
  const bl = bio.load();
  bioWorkers[0].emit("message", { data: { type: "ready", which: "clinical", device: "wasm" } });
  await bl;

  await assert.rejects(bio.fill("No mask here"), /\[MASK\]/);

  const fillP = bio.fill("Focal right lower-lobe [MASK] on phantom.", 5);
  const scoreP = bio.scoreCandidates("Focal right lower-lobe [MASK] on phantom.", [
    "opacity",
    "normal",
  ]);
  assert.equal(bioWorkers[0].posted.filter((x) => x.msg.type === "fill").length, 1);
  assert.equal(bioWorkers[0].posted.filter((x) => x.msg.type === "scoreCandidates").length, 0);

  const fillJob = bioWorkers[0].posted.find((x) => x.msg.type === "fill");
  bioWorkers[0].emit("message", {
    data: {
      type: "fill",
      id: fillJob.msg.id,
      text: fillJob.msg.text,
      masks: [{ pos: 6, predictions: [{ token: "opacity", logit: 14.2, prob: 0.72 }] }],
      maskCount: 1,
      vocab: 28996,
      ms: 120,
      device: "wasm",
    },
  });
  const fillRes = await fillP;
  assert.equal(fillRes.masks[0].predictions[0].token, "opacity");

  const scoreJob = bioWorkers[0].posted.find((x) => x.msg.type === "scoreCandidates");
  bioWorkers[0].emit("message", {
    data: {
      type: "scores",
      id: scoreJob.msg.id,
      text: scoreJob.msg.text,
      scores: [
        { word: "normal", logit: 7.1, prob: 0.05 },
        { word: "opacity", logit: 14.2, prob: 0.72 },
      ],
      ms: 110,
      device: "wasm",
    },
  });
  const scoreRes = await scoreP;
  assert.equal(scoreRes.scores[0].word, "opacity");
  bio.dispose("Done");
  assert.equal(bioWorkers[0].terminated, true);
});

test("all 5 routes, worker, css, and metadata satisfy zero-raster provenance, safe DOM, literal IDs, >=44px targets, and schemas", () => {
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

  // Critical image provenance rule: zero raster/audio binaries committed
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
    assert.doesNotMatch(src, /\b999px\b|\b9999px\b/, `${rel} zero 999px pill soup`);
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
  assert.match(workerSrc, /from "\.\.\/\.\.\/lib\/webai\.js"/);
  assert.doesNotMatch(workerSrc, /cdn\.jsdelivr\.net/);
  assert.match(
    workerSrc,
    /pipeline\(\s*"image-feature-extraction"\s*,\s*"onnx-community\/rad-dino-ONNX"/,
  );
  assert.match(workerSrc, /RawImage\.fromCanvas/);
  assert.match(workerSrc, /let opQueue = Promise\.resolve\(\)/);
  assert.match(workerSrc, /const reqDisposeEpoch = disposeEpoch/);
  assert.match(workerSrc, /cancelledByEpoch/);
  assert.equal((workerSrc.match(/disposeEpoch \+= 1/g) || []).length, 1);

  const routes = [
    { rel: "models/rad-dino/index.html", canonical: "https://webai.show/models/rad-dino/" },
    {
      rel: "models/rad-dino/basics/index.html",
      canonical: "https://webai.show/models/rad-dino/basics/",
    },
    {
      rel: "models/rad-dino/practical/index.html",
      canonical: "https://webai.show/models/rad-dino/practical/",
    },
    {
      rel: "models/rad-dino/wild/index.html",
      canonical: "https://webai.show/models/rad-dino/wild/",
    },
    {
      rel: "models/rad-dino/multi-model/index.html",
      canonical: "https://webai.show/models/rad-dino/multi-model/",
    },
  ];

  for (const { rel, canonical } of routes) {
    const html = fs.readFileSync(path.join(ROOT, rel), "utf8");
    assert.ok(html.includes(`rel="canonical" href="${canonical}"`), `${rel} canonical`);
    assert.match(html, /<main[\s>]/, `${rel} <main>`);
    assert.match(html, /class="crumbs"/, `${rel} .crumbs`);
    assert.match(html, /class="ladder-nav"/, `${rel} .ladder-nav`);
    assert.match(html, /class="rad-disclaimer"/, `${rel} prominent non-clinical disclaimer`);
    assert.match(html, /not intended for clinical/i, `${rel} non-clinical copy`);
    assert.match(html, /createModelLoader\(/, `${rel} createModelLoader`);
    assert.match(html, /modelId:\s*"onnx-community\/rad-dino-ONNX"/, `${rel} literal modelId`);
    assert.match(html, /public\/styles\.css/, `${rel} public/styles.css`);
    assert.match(html, /rad\.css/, `${rel} rad.css`);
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
  assert.match(multiHtml, /tuckIndividual:\s*true/);
  assert.equal((multiHtml.match(/group:\s*false/g) || []).length, 2);
  assert.equal((multiHtml.match(/label:\s*"Stage [12]/g) || []).length, 2);
  assert.match(multiHtml, /s1ReleasedAt = -Infinity/);
  assert.match(multiHtml, /s2ReleasedAt = -Infinity/);
  assert.match(multiHtml, /sibSnap\.state === "released"/);
  assert.match(multiHtml, /modelId:\s*"onnx-community\/Bio_ClinicalBERT-ONNX"/);

  const conf = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(conf), []);
  const critique = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "_questions.json"), "utf8"));
  assert.deepEqual(validateCritique(critique), []);
});
