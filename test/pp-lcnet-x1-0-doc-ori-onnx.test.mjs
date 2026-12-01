import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, it } from "node:test";
import { fileURLToPath } from "node:url";
import vm from "node:vm";

import { createDownloadTracker } from "../lib/download-tracker.mjs";
import {
  analyzeOrientationScores,
  applyPerturbationToRgba,
  buildUncompressedZip,
  classifyBatchDisposition,
  COMBINED_MULTI_SIZE_MB,
  compareOcrExtractions,
  computeDeskewCorrectionCW,
  computeResizeAndCropPlan,
  countNonFinite,
  crc32Uint8,
  CROP_ABLATION_POLICIES,
  CROP_SIZE,
  csvCell,
  describeDeskewAction,
  DOCUMENT_PRESETS,
  DTYPE,
  escapeXml,
  evaluatePerturbationResult,
  FAMILY,
  formatBasicsCsv,
  formatBatchAuditCsv,
  formatMultiModelCsv,
  formatOverviewCsv,
  formatWildStressCsv,
  IMAGENET_MEAN,
  IMAGENET_STD,
  INPUT_NAME,
  LICENSE,
  MODALITY,
  MODEL_ID,
  MODEL_SIZE_MB,
  normalizeRotationAngle,
  ONNX_BYTES,
  ONNX_FILE,
  ORIENTATION_ANGLES,
  ORT_VERSION,
  OUTPUT_NAME,
  parseOrientationLabels,
  PP_OCRV5_MODEL_ID,
  PP_OCRV5_SIZE_MB,
  RESIZE_SHORT,
  REVISION_SHA,
  rgbaToBgrImageNetCHW,
  rotatedDimensions,
  SLUG,
  summarizeBatchQueue,
  TASK,
  TOTAL_BYTES,
  validateImageDimensions,
  WILD_PERTURBATIONS,
  YML_BYTES,
  YML_FILE,
} from "../models/pp-lcnet-x1-0-doc-ori-onnx/doc-ori-core.mjs";
import { DocOriEngine, PpOcrv5StageClient } from "../models/pp-lcnet-x1-0-doc-ori-onnx/doc-ori.js";
import { fetchCachedArtifact } from "../models/pp-lcnet-x1-0-doc-ori-onnx/worker.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const REPO_ROOT = fileURLToPath(new URL("..", import.meta.url));
const MODEL_DIR = join(REPO_ROOT, "models", "pp-lcnet-x1-0-doc-ori-onnx");

const ROUTE_FILES = [
  "index.html",
  "basics/index.html",
  "practical/index.html",
  "wild/index.html",
  "multi-model/index.html",
];

function createMockWorker() {
  const listeners = { message: [], error: [], messageerror: [] };
  const posted = [];
  let terminated = false;
  return {
    posted,
    get terminated() {
      return terminated;
    },
    addEventListener(type, fn) {
      listeners[type]?.push(fn);
    },
    postMessage(msg, transfer) {
      posted.push({ msg, transfer });
    },
    terminate() {
      terminated = true;
    },
    emit(type, payload) {
      for (const fn of [...(listeners[type] || [])]) {
        fn(type === "message" ? { data: payload } : payload);
      }
    },
  };
}

describe("pp-lcnet-x1-0-doc-ori-onnx pure core math, preprocessing & stress helpers", () => {
  it("exposes verified PaddlePaddle/PP-LCNet_x1_0_doc_ori_onnx contract constants", () => {
    assert.equal(SLUG, "pp-lcnet-x1-0-doc-ori-onnx");
    assert.equal(MODEL_ID, "PaddlePaddle/PP-LCNet_x1_0_doc_ori_onnx");
    assert.equal(REVISION_SHA, "7330ab7039123e46af2dc03154b9969aa412c61d");
    assert.equal(TASK, "image-to-text");
    assert.equal(MODALITY, "vision");
    assert.equal(FAMILY, "pp-lcnet-x1-0-doc-ori");
    assert.equal(LICENSE, "apache-2.0");
    assert.equal(ORT_VERSION, "1.21.0");
    assert.equal(DTYPE, "fp32");
    assert.equal(ONNX_FILE, "inference.onnx");
    assert.equal(YML_FILE, "inference.yml");
    assert.equal(ONNX_BYTES, 6788069);
    assert.equal(YML_BYTES, 766);
    assert.equal(TOTAL_BYTES, 6788835);
    assert.equal(MODEL_SIZE_MB, 6.8);
    assert.equal(INPUT_NAME, "x");
    assert.equal(OUTPUT_NAME, "fetch_name_0");
    assert.equal(RESIZE_SHORT, 256);
    assert.equal(CROP_SIZE, 224);
    assert.equal(PP_OCRV5_MODEL_ID, "PaddlePaddle/PP-OCRv5_mobile_det_onnx");
    assert.equal(PP_OCRV5_SIZE_MB, 21.5);
    assert.equal(COMBINED_MULTI_SIZE_MB, 28.3);
    assert.deepEqual([...ORIENTATION_ANGLES], [0, 90, 180, 270]);
    assert.equal(DOCUMENT_PRESETS.length, 6);
    assert.equal(CROP_ABLATION_POLICIES.length, 4);
    assert.equal(WILD_PERTURBATIONS.length, 5);
  });

  it("parses inference.yml labels and computes exact deskew correction (360 - angle) % 360", () => {
    const sampleYml = `
PostProcess:
  Topk:
    topk: 1
    label_list:
    - '0'
    - '90'
    - '180'
    - '270'
`;
    assert.deepEqual(parseOrientationLabels(sampleYml), [0, 90, 180, 270]);
    assert.deepEqual(parseOrientationLabels(""), [0, 90, 180, 270]);

    assert.equal(computeDeskewCorrectionCW(0), 0);
    assert.equal(computeDeskewCorrectionCW(90), 270);
    assert.equal(computeDeskewCorrectionCW(180), 180);
    assert.equal(computeDeskewCorrectionCW(270), 90);
    assert.equal(normalizeRotationAngle(-90), 270);
    assert.ok(describeDeskewAction(90).includes("270°"));

    assert.deepEqual(rotatedDimensions(840, 640, 0), { width: 840, height: 640 });
    assert.deepEqual(rotatedDimensions(840, 640, 90), { width: 640, height: 840 });
    assert.deepEqual(rotatedDimensions(840, 640, 180), { width: 840, height: 640 });
    assert.deepEqual(rotatedDimensions(840, 640, 270), { width: 640, height: 840 });
  });

  it("computes PaddleX resize_short=256 -> 224x224 crop plans and exact BGR ImageNet CHW normalization", () => {
    const official = computeResizeAndCropPlan(840, 640);
    assert.equal(official.resizedWidth, 336);
    assert.equal(official.resizedHeight, 256);
    assert.equal(official.cropX, 56);
    assert.equal(official.cropY, 16);
    assert.equal(official.cropSize, 224);

    const topLeft = computeResizeAndCropPlan(840, 640, { cropMode: "top-left" });
    assert.equal(topLeft.cropX, 0);
    assert.equal(topLeft.cropY, 0);

    const stretched = computeResizeAndCropPlan(840, 640, { stretchToSquare: true });
    assert.equal(stretched.resizedWidth, 224);
    assert.equal(stretched.resizedHeight, 224);
    assert.equal(stretched.cropMode, "stretch");

    // Verify BGR channel ordering: pixel 0 has R=255, G=128, B=0 -> channel 0 (B), channel 1 (G), channel 2 (R)
    const rgba = new Uint8ClampedArray([255, 128, 0, 255, 0, 255, 255, 255]);
    const chw = rgbaToBgrImageNetCHW(rgba, 2, 1);
    assert.equal(chw.length, 6);
    assert.ok(Math.abs(chw[0] - (0 / 255 - IMAGENET_MEAN[0]) / IMAGENET_STD[0]) < 1e-5, "channel 0 must be Blue");
    assert.ok(Math.abs(chw[2] - (128 / 255 - IMAGENET_MEAN[1]) / IMAGENET_STD[1]) < 1e-5, "channel 1 must be Green");
    assert.ok(Math.abs(chw[4] - (255 / 255 - IMAGENET_MEAN[2]) / IMAGENET_STD[2]) < 1e-5, "channel 2 must be Red");
    assert.equal(countNonFinite(chw), 0);

    assert.throws(() => validateImageDimensions(0, 100), /Invalid image dimensions/);
  });

  it("analyzes already-normalized [1,4] probabilities, margin, entropy, and catches NaNs", () => {
    const res = analyzeOrientationScores([0.025, 0.925, 0.025, 0.025]);
    assert.equal(res.alreadyNormalized, true);
    assert.equal(res.predictedAngle, 90);
    assert.equal(res.correctionCW, 270);
    assert.equal(res.nanCount, 0);
    assert.ok(Math.abs(res.confidence - 0.925) < 1e-4);
    assert.ok(Math.abs(res.margin - 0.9) < 1e-4);
    assert.ok(res.entropyNorm > 0 && res.entropyNorm < 0.4);

    // Also handles unnormalized logits cleanly via softmax
    const fromLogits = analyzeOrientationScores([0.1, 0.2, 5.2, 0.1]);
    assert.equal(fromLogits.alreadyNormalized, false);
    assert.equal(fromLogits.predictedAngle, 180);
    assert.equal(fromLogits.correctionCW, 180);
    assert.equal(fromLogits.nanCount, 0);

    // Detects NaN honestly
    const bad = analyzeOrientationScores([NaN, 0.5, 0.3, 0.2]);
    assert.ok(bad.nanCount > 0);
  });

  it("applies all 5 Wild perturbations deterministically and evaluates flip/margin deltas", () => {
    const w = 100;
    const h = 80;
    const src = new Uint8ClampedArray(w * h * 4);
    for (let i = 0; i < w * h; i++) {
      src[i * 4] = i % 2 === 0 ? 20 : 250;
      src[i * 4 + 1] = i % 2 === 0 ? 20 : 250;
      src[i * 4 + 2] = i % 2 === 0 ? 20 : 250;
      src[i * 4 + 3] = 255;
    }

    for (const p of WILD_PERTURBATIONS) {
      const out = applyPerturbationToRgba(src, w, h, p.id);
      assert.ok(out.width >= 16 && out.height >= 16, `${p.id} dims valid`);
      assert.equal(out.rgba.length, out.width * out.height * 4, `${p.id} RGBA length exact`);
    }

    const lowC = applyPerturbationToRgba(src, w, h, "low-contrast");
    assert.ok(lowC.rgba[0] > 140, "low-contrast lifts dark ink toward washed paper");

    const crop = applyPerturbationToRgba(src, w, h, "heavy-crop");
    assert.ok(crop.width < w && crop.height < h, "heavy-crop reduces spatial dimensions");

    const stretch = applyPerturbationToRgba(src, w, h, "aspect-stretch");
    assert.ok(stretch.width > w && stretch.height < h, "aspect-stretch warps aspect ratio");

    const evalHeld = evaluatePerturbationResult(
      { predictedAngle: 90, confidence: 0.93, margin: 0.9, ms: 12, nanCount: 0 },
      { predictedAngle: 90, confidence: 0.88, margin: 0.82, ms: 14, nanCount: 0 },
      90,
    );
    assert.equal(evalHeld.stressedCorrect, true);
    assert.equal(evalHeld.flipped, false);
    assert.equal(evalHeld.confidenceDeltaPct, -5);
    assert.equal(evalHeld.marginDeltaPct, -8);
  });

  it("summarizes batch queues, compares OCR recall, builds valid PKZIP archives, and guards CSV/XML exports", () => {
    const d1 = classifyBatchDisposition({ predictedAngle: 90, correctionCW: 270, confidence: 0.92, nanCount: 0 }, 0.75);
    assert.equal(d1.tier, "fixed");
    const d2 = classifyBatchDisposition({ predictedAngle: 0, correctionCW: 0, confidence: 0.94, nanCount: 0 }, 0.75);
    assert.equal(d2.tier, "upright");
    const d3 = classifyBatchDisposition({ predictedAngle: 90, correctionCW: 270, confidence: 0.61, nanCount: 0 }, 0.75);
    assert.equal(d3.tier, "review");

    const summary = summarizeBatchQueue([
      { status: "done", ms: 12, nanCount: 0, disposition: d1 },
      { status: "done", ms: 14, nanCount: 0, disposition: d2 },
      { status: "done", ms: 16, nanCount: 0, disposition: d3 },
    ]);
    assert.equal(summary.completed, 3);
    assert.equal(summary.fixed, 1);
    assert.equal(summary.upright, 1);
    assert.equal(summary.review, 1);
    assert.equal(summary.meanMs, 14);
    assert.equal(summary.nanTotal, 0);

    const ocrCmp = compareOcrExtractions(
      [{ text: "Garbled 90deg", recScore: 0.42 }],
      [
        { text: "COMMERCIAL FREIGHT INVOICE", recScore: 0.97 },
        { text: "TOTAL $4,100.00 HARBOR 2026", recScore: 0.95 },
      ],
      ["INVOICE", "FREIGHT", "HARBOR", "TOTAL", "2026"],
    );
    assert.equal(ocrCmp.rawRecallPct, 0);
    assert.equal(ocrCmp.deskewedRecallPct, 100);
    assert.equal(ocrCmp.lineGain, 1);

    // Verify PKZIP Store-mode binary headers & CRC32
    const payload = new TextEncoder().encode("deskewed-png-placeholder");
    assert.equal(crc32Uint8(new TextEncoder().encode("123456789")), 0xcbf43926);
    const zip = buildUncompressedZip([
      { name: "deskewed/01-page.png", data: payload },
      { name: "manifest.json", data: new TextEncoder().encode('{"ok":true}') },
    ]);
    const dv = new DataView(zip.buffer, zip.byteOffset, zip.byteLength);
    assert.equal(dv.getUint32(0, true), 0x04034b50, "ZIP local file header signature");
    assert.equal(dv.getUint32(zip.byteLength - 22, true), 0x06054b50, "ZIP EOCD signature");
    assert.equal(dv.getUint16(zip.byteLength - 12, true), 2, "ZIP must record 2 entries");

    // Verify OWASP CSV formula injection neutralization & XML escaping
    assert.equal(csvCell("=CMD()"), "'=CMD()");
    assert.equal(csvCell("+2+3"), "'+2+3");
    assert.equal(csvCell("-1+2"), "'-1+2");
    assert.equal(csvCell("@SUM(A1)"), "'@SUM(A1)");
    assert.equal(escapeXml(`<tag attr="x">&'`), "&lt;tag attr=&quot;x&quot;&gt;&amp;&apos;");

    assert.ok(formatOverviewCsv("=evil.png", analyzeOrientationScores([0.9, 0.04, 0.03, 0.03])).includes("'=evil.png"));
    assert.ok(formatBasicsCsv([{ label: "+q", inputAngle: 90, predictedAngle: 90, correctionCW: 270, roundTripAngle: 0, confidencePct: 92, marginPct: 90, restoredToZero: true, ms: 22, nanCount: 0 }], []).includes("'+q"));
    assert.ok(formatBatchAuditCsv([{ name: "-scan.png", status: "done", predictedAngle: 90, correctionCW: 270, confidence: 0.92, margin: 0.89, disposition: d1, ms: 12, nanCount: 0 }]).includes("'-scan.png"));
    assert.ok(formatWildStressCsv([{ label: "@blur", groundTruthAngle: 90, baselineAngle: 90, stressedAngle: 90, stressedCorrect: true, flipped: false, confidencePct: 88, confidenceDeltaPct: -4, marginPct: 80, marginDeltaPct: -8, ms: 13, nanCount: 0 }]).includes("'@blur"));
    assert.ok(formatMultiModelCsv("=inv", { predictedAngle: 90, confidence: 0.93, correctionCW: 270, margin: 0.9, ms: 12 }, { lines: [{ text: "=bad", recScore: 0.4 }] }, { lines: [{ text: "INVOICE", recScore: 0.98 }] }).includes("'=bad"));
  });
});

describe("pp-lcnet-x1-0-doc-ori-onnx per-file download-tracker & worker client invariants", () => {
  it("emits clean per-file initiate/download/progress/done events without ever doubling byte totals", async () => {
    const tracker = createDownloadTracker();
    const events = [];
    const emit = (evt) => {
      events.push(evt);
      tracker.ingest(evt);
    };

    // Seed initiate for both files exactly as worker.js does
    emit({ status: "initiate", file: ONNX_FILE, name: ONNX_FILE, total: ONNX_BYTES });
    emit({ status: "initiate", file: YML_FILE, name: YML_FILE, total: YML_BYTES });

    const origFetch = globalThis.fetch;
    globalThis.fetch = async (url) => {
      const size = String(url).endsWith(".onnx") ? ONNX_BYTES : YML_BYTES;
      const chunkA = new Uint8Array(Math.floor(size / 2));
      const chunkB = new Uint8Array(size - chunkA.byteLength);
      let idx = 0;
      const parts = [chunkA, chunkB];
      return {
        ok: true,
        status: 200,
        headers: { get: (k) => (k.toLowerCase() === "content-length" ? String(size) : null) },
        body: {
          getReader() {
            return {
              async read() {
                if (idx >= parts.length) return { done: true, value: undefined };
                return { done: false, value: parts[idx++] };
              },
            };
          },
        },
      };
    };

    try {
      await Promise.all([
        fetchCachedArtifact({
          url: "https://example.test/inference.onnx",
          fileLabel: ONNX_FILE,
          defaultTotal: ONNX_BYTES,
          onEvent: emit,
        }),
        fetchCachedArtifact({
          url: "https://example.test/inference.yml",
          fileLabel: YML_FILE,
          defaultTotal: YML_BYTES,
          onEvent: emit,
        }),
      ]);
    } finally {
      globalThis.fetch = origFetch;
    }

    const statuses = new Set(events.map((e) => e.status));
    assert.ok(statuses.has("initiate"), "must emit initiate");
    assert.ok(statuses.has("download"), "must emit download");
    assert.ok(statuses.has("progress"), "must emit progress");
    assert.ok(statuses.has("done"), "must emit done");

    const snap = tracker.snapshot();
    assert.equal(snap.aggregate.fileCount, 2);
    assert.equal(snap.aggregate.totalBytes, TOTAL_BYTES, "aggregate totalBytes must equal exact 6,788,835 B (never doubled)");
    assert.equal(snap.aggregate.loadedBytes, TOTAL_BYTES, "aggregate loadedBytes must equal exact 6,788,835 B");
    assert.equal(snap.aggregate.complete, 2);

    // Ready transitions phase cleanly to ready at 100%
    const readySnap = tracker.ingest({ status: "ready" });
    assert.equal(readySnap.phase, "ready");
    assert.equal(readySnap.aggregate.ratio, 1);
  });

  it("DocOriEngine coalesces load(), serializes FIFO classifyBitmap, suppresses dispose errors, and supports Retry after crash", async () => {
    const mocks = [];
    const engine = new DocOriEngine({
      workerFactory: () => {
        const w = createMockWorker();
        mocks.push(w);
        return w;
      },
    });

    const p1 = engine.load();
    const p2 = engine.load();
    assert.equal(mocks.length, 1);
    assert.equal(mocks[0].posted.length, 1);
    assert.equal(mocks[0].posted[0].msg.type, "load");

    mocks[0].emit("message", {
      type: "ready",
      device: "wasm",
      dtype: "fp32",
      sizeMB: 6.8,
      initMs: 18,
      labels: [0, 90, 180, 270],
    });
    const [r1, r2] = await Promise.all([p1, p2]);
    assert.equal(r1.dtype, "fp32");
    assert.equal(r2.initMs, 18);

    const fakeBmp1 = { closed: false, close() { this.closed = true; } };
    const fakeBmp2 = { closed: false, close() { this.closed = true; } };
    const c1 = engine.classifyBitmap(fakeBmp1);
    const c2 = engine.classifyBitmap(fakeBmp2);
    assert.equal(mocks[0].posted.filter((x) => x.msg.type === "classify").length, 1, "FIFO: only 1 in-flight classify");

    const c1Id = mocks[0].posted[1].msg.id;
    mocks[0].emit("message", { type: "result", id: c1Id, predictedAngle: 90, correctionCW: 270, confidence: 0.93, margin: 0.9, ms: 12, nanCount: 0 });
    const res1 = await c1;
    assert.equal(res1.predictedAngle, 90);
    assert.equal(mocks[0].posted.filter((x) => x.msg.type === "classify").length, 2, "FIFO drains second job");

    engine.dispose();
    await assert.rejects(c2, (err) => err?.cancelledByEpoch === true);
    assert.equal(mocks[0].terminated, true);

    // Fatal worker error tears down so Retry spawns a fresh worker
    const pCrash = engine.load();
    assert.equal(mocks.length, 2);
    mocks[1].emit("error", { message: "simulated WASM crash" });
    await assert.rejects(pCrash, /simulated WASM crash/);
    assert.equal(mocks[1].terminated, true);

    const pRetry = engine.load();
    assert.equal(mocks.length, 3);
    mocks[2].emit("message", { type: "ready", device: "wasm", dtype: "fp32", sizeMB: 6.8, initMs: 14 });
    const retryInfo = await pRetry;
    assert.equal(retryInfo.device, "wasm");
  });

  it("PpOcrv5StageClient handles coalesced load, recognizeBitmap, and independent dispose", async () => {
    const mocks = [];
    const client = new PpOcrv5StageClient({
      workerFactory: () => {
        const w = createMockWorker();
        mocks.push(w);
        return w;
      },
    });
    const p = client.load();
    assert.equal(mocks[0].posted[0].msg.type, "load");
    mocks[0].emit("message", { type: "ready", device: "wasm", dictSize: 18383 });
    const info = await p;
    assert.equal(info.sizeMB, 21.5);
    assert.equal(info.dictSize, 18383);

    const fakeBmp = { close() {} };
    const r = client.recognizeBitmap(fakeBmp, { limit: 960 });
    const id = mocks[0].posted[1].msg.id;
    mocks[0].emit("message", { type: "result", id, lines: [{ text: "INVOICE", recScore: 0.98 }], totalMs: 620 });
    const res = await r;
    assert.equal(res.lines.length, 1);

    client.dispose();
    assert.equal(mocks[0].terminated, true);
  });
});

describe("pp-lcnet-x1-0-doc-ori-onnx static design-system, show-code, stage-extraction & schema invariants", () => {
  it("enforces zero innerHTML, zero raw hex, zero dashed borders, zero 999px pills, [hidden], and mandatory shared hooks across all 5 routes", () => {
    const css = readFileSync(join(MODEL_DIR, "doc-ori.css"), "utf8");
    assert.ok(/\[hidden\]\s*\{\s*display:\s*none\s*!important;?\s*\}/.test(css), "doc-ori.css must declare [hidden]{display:none !important}");
    assert.ok(!/#[0-9a-fA-F]{3,8}\b/.test(css), "doc-ori.css must contain zero raw hex colors");
    assert.ok(!/border[^;]*dashed/i.test(css), "doc-ori.css must contain zero dashed borders");
    assert.ok(!/999px|9999px/.test(css), "doc-ori.css must contain zero 999px pill radii");
    assert.ok(!/var\(--(?:ok|err)\)/.test(css), "doc-ori.css must never use --ok or --err");

    const js = readFileSync(join(MODEL_DIR, "doc-ori.js"), "utf8");
    assert.ok(!/\.innerHTML\b|\.outerHTML\b|insertAdjacentHTML/.test(js), "doc-ori.js must have zero innerHTML");
    assert.ok(!/["']#[0-9a-fA-F]{3,8}["']/.test(js), "doc-ori.js must have zero raw hex colors");

    const core = readFileSync(join(MODEL_DIR, "doc-ori-core.mjs"), "utf8");
    assert.ok(!/["']#[0-9a-fA-F]{3,8}["']/.test(core), "doc-ori-core.mjs must have zero raw hex colors");

    const worker = readFileSync(join(MODEL_DIR, "worker.js"), "utf8");
    assert.ok(
      worker.includes("https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/ort.wasm.min.mjs"),
      "worker.js must pin allowlisted onnxruntime-web@1.21.0",
    );
    assert.ok(/ort\.env\.logLevel\s*=\s*["']error["']/.test(worker), "worker.js must set ort.env.logLevel='error'");
    assert.ok(/logSeverityLevel:\s*3/.test(worker), "worker.js must set session logSeverityLevel: 3");
    assert.ok(/\.release\?\.\(\)/.test(worker), "worker.js must release ORT session cleanly");

    for (const rel of ROUTE_FILES) {
      const html = readFileSync(join(MODEL_DIR, rel), "utf8");
      assert.ok(!/\.innerHTML\b|\.outerHTML\b|insertAdjacentHTML/.test(html), `${rel} must have zero innerHTML`);
      const htmlNoIcon = html.replace(/href="data:image\/svg\+xml,[^"]*"/g, "");
      assert.ok(!/#[0-9a-fA-F]{3,8}\b/.test(htmlNoIcon), `${rel} must have zero raw hex colors outside SVG icon`);
      assert.ok(html.includes("createModelLoader"), `${rel} must adopt shared createModelLoader`);
      assert.ok(html.includes("lib/show-code.js"), `${rel} must include lib/show-code.js`);
      assert.ok(!html.includes("file-btn"), `${rel} must not use legacy dashed .file-btn`);
      assert.ok(!/@\d+\.\d+\.\d+[.,;)]/.test(html), `${rel} must have zero trailing punctuation after @version`);
    }

    const overview = readFileSync(join(MODEL_DIR, "index.html"), "utf8");
    assert.ok(overview.includes("PaddlePaddle/PP-LCNet_x1_0_doc_ori_onnx"), "Overview must declare exact HF id");
    assert.ok(overview.includes("image-to-text"), "Overview must declare exact task image-to-text");

    const multi = readFileSync(join(MODEL_DIR, "multi-model/index.html"), "utf8");
    assert.ok(multi.includes("createModelPack"), "multi-model/ must use createModelPack");
    assert.ok(multi.includes("tuckIndividual: true"), "multi-model/ must set tuckIndividual: true");
    const packPos = multi.indexOf("data-model-pack");
    const stagePos = multi.indexOf("ori-stage-grid");
    assert.ok(packPos > 0 && stagePos > packPos, "multi-model/ must place data-model-pack BEFORE stage cards");
  });

  it("ensures every show-code data-lines range maps to balanced complete function/class boundaries in vm.Script", () => {
    let checked = 0;
    for (const rel of ROUTE_FILES) {
      const routePath = join(MODEL_DIR, rel);
      const html = readFileSync(routePath, "utf8");
      const re = /data-src="([^"]+)"\s+data-lines="(\d+)-(\d+)"/g;
      for (const m of html.matchAll(re)) {
        const [, srcRel, startStr, endStr] = m;
        const start = Number(startStr);
        const end = Number(endStr);
        const resolved = join(routePath, "..", srcRel);
        const lines = readFileSync(resolved, "utf8").split("\n");
        assert.ok(start >= 1 && end <= lines.length && end > start, `${rel} invalid range ${start}-${end}`);
        const slice = lines.slice(start - 1, end).join("\n");
        const opens = (slice.match(/\{/g) || []).length;
        const closes = (slice.match(/\}/g) || []).length;
        assert.equal(opens, closes, `${rel} ${srcRel}:${start}-${end} unbalanced braces (${opens} vs ${closes})`);
        assert.equal(lines[end - 1].trim(), "}", `${rel} ${srcRel}:${start}-${end} must end on exact closing brace`);
        const parseable = slice.replace(/^export\s+/, "");
        assert.doesNotThrow(() => new vm.Script(parseable), `${rel} ${srcRel}:${start}-${end} must parse in vm.Script`);
        checked += 1;
      }
    }
    assert.equal(checked, 7, "expected 7 show-code blocks across all 5 routes");
  });

  it("passes NON_LITERAL_STAGE_PATTERNS static stage-extraction guard across all 5 routes and JS/MJS files", () => {
    const NON_LITERAL_STAGE_PATTERNS = [
      /\bpipeline\s*\(\s*["'`][^"'`]*["'`]\s*,\s*(?!["'`)\s])/g,
      /(?<![\w$-])modelId\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
      /(?<![\w$-])model\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
      /\bfrom_?pretrained\s*\(\s*(?!["'`)\s])/gi,
    ];
    const blankStringsAndComments = (src) => {
      const out = src.split("");
      for (let i = 0; i < src.length; ) {
        const ch = src[i];
        if (ch === "/" && src[i + 1] === "/") {
          while (i < src.length && src[i] !== "\n") out[i++] = " ";
        } else if (ch === "/" && src[i + 1] === "*") {
          while (i < src.length && !(src[i] === "*" && src[i + 1] === "/")) {
            if (src[i] !== "\n") out[i] = " ";
            i++;
          }
          for (let k = 0; k < 2 && i < src.length; k++, i++) if (src[i] !== "\n") out[i] = " ";
        } else if (ch === '"' || ch === "'" || ch === "`") {
          const q = ch;
          i++;
          while (i < src.length && src[i] !== q) {
            if (q !== "`" && src[i] === "\n") break;
            if (src[i] !== "\n") out[i] = " ";
            i++;
            if (src[i - 1] === "\\" && i < src.length) {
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
    };
    const blankNonScript = (html) => {
      const out = html.split("").map((c) => (c === "\n" ? "\n" : " "));
      for (const m of html.matchAll(/<script\b[^>]*>([\s\S]*?)<\/script>/gi)) {
        const bodyStart = m.index + m[0].indexOf(">") + 1;
        for (let i = 0; i < m[1].length; i++) out[bodyStart + i] = m[1][i];
      }
      return out.join("");
    };

    const files = [...ROUTE_FILES, "worker.js", "doc-ori.js", "doc-ori-core.mjs"];
    const hits = [];
    for (const rel of files) {
      const src = readFileSync(join(MODEL_DIR, rel), "utf8");
      const scan = blankStringsAndComments(rel.endsWith(".html") ? blankNonScript(src) : src);
      for (const re of NON_LITERAL_STAGE_PATTERNS) {
        re.lastIndex = 0;
        let m;
        while ((m = re.exec(scan))) {
          hits.push(`${rel}: ${src.slice(m.index, m.index + 60).replace(/\s+/g, " ")}`);
          if (re.lastIndex === m.index) re.lastIndex++;
        }
      }
    }
    assert.deepEqual(hits, [], `Found non-literal model id call sites: ${hits.join("; ")}`);
  });

  it("validates conformance.json and _questions.json schemas cleanly", () => {
    const confPath = join(MODEL_DIR, "conformance.json");
    assert.ok(existsSync(confPath), "models/pp-lcnet-x1-0-doc-ori-onnx/conformance.json must exist");
    const suite = JSON.parse(readFileSync(confPath, "utf8"));
    assert.deepEqual(validateSuite(suite), []);
    assert.equal(suite.identity.hfId, "PaddlePaddle/PP-LCNet_x1_0_doc_ori_onnx");
    assert.equal(suite.identity.task, "image-to-text");

    const qPath = join(MODEL_DIR, "_questions.json");
    assert.ok(existsSync(qPath), "models/pp-lcnet-x1-0-doc-ori-onnx/_questions.json must exist");
    const critique = JSON.parse(readFileSync(qPath, "utf8"));
    assert.deepEqual(validateCritique(critique), []);
  });
});
