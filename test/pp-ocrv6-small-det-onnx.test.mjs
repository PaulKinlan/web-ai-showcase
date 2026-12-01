import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, it } from "node:test";
import { fileURLToPath } from "node:url";
import vm from "node:vm";

import { transformersAdapter } from "../lib/download-adapters.mjs";
import { createDownloadTracker } from "../lib/download-tracker.mjs";
import {
  ABLATION_THRESHOLDS,
  ABLATION_UNCLIP_RATIOS,
  applyHorizontalMotionBlurRgba,
  buildProbHeatmapRgba,
  COMBINED_MULTI_SIZE_MB,
  computeBoxIoU,
  computeDetResizeDims,
  countNonFinite,
  csvCell,
  decodeCtcLogits,
  decodeDbProbabilityMap,
  DET_DEFAULT_BOX_THRESH,
  DET_DEFAULT_MEAN,
  DET_DEFAULT_STD,
  DET_DEFAULT_THRESH,
  DET_DEFAULT_UNCLIP_RATIO,
  DET_EXACT_MB,
  DET_ONNX_BYTES,
  DET_ONNX_FILE,
  DET_SIZE_MB,
  DET_TOTAL_BYTES,
  DET_YML_BYTES,
  DET_YML_FILE,
  DTYPE,
  evaluateDetectionRecall,
  FAMILY,
  formatAblationCsv,
  formatMultiModelCsv,
  formatOverviewCsv,
  formatQueueCsv,
  formatWildCsv,
  LICENSE,
  minAreaUnclippedRect,
  MODALITY,
  MODEL_ID,
  ORT_VERSION,
  parseDetInferenceYaml,
  parsePaddleCharacterDict,
  preprocessDetRgbaToBgrChw,
  preprocessRecRgbaToBgrChw,
  REC_EXACT_MB,
  REC_MODEL_ID,
  REC_ONNX_BYTES,
  REC_ONNX_FILE,
  REC_SIZE_MB,
  REC_TOTAL_BYTES,
  REC_VOCAB_SIZE,
  REC_YML_BYTES,
  REC_YML_FILE,
  runThresholdAblation,
  SCENE_PRESETS,
  SLUG,
  TASK,
  validateImageDimensions,
  WILD_REGIMES,
} from "../models/pp-ocrv6-small-det-onnx/ppocr-det-core.mjs";
import { PpOcrDetEngine, PpOcrRecEngine } from "../models/pp-ocrv6-small-det-onnx/ppocr-det.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const REPO_ROOT = fileURLToPath(new URL("..", import.meta.url));
const MODEL_DIR = join(REPO_ROOT, "models", "pp-ocrv6-small-det-onnx");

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

describe("pp-ocrv6-small-det-onnx pure core math, YAML config, DBNet post-processing & CTC decoding", () => {
  it("exposes exact verified PaddlePaddle/PP-OCRv6_small_det_onnx and rec contract constants", () => {
    assert.equal(SLUG, "pp-ocrv6-small-det-onnx");
    assert.equal(FAMILY, "pp-ocrv6-small-det");
    assert.equal(MODEL_ID, "PaddlePaddle/PP-OCRv6_small_det_onnx");
    assert.equal(REC_MODEL_ID, "PaddlePaddle/PP-OCRv6_small_rec_onnx");
    assert.equal(TASK, "image-to-text");
    assert.equal(MODALITY, "vision");
    assert.equal(LICENSE, "apache-2.0");
    assert.equal(DTYPE, "fp32");
    assert.equal(ORT_VERSION, "1.21.0");
    assert.equal(DET_ONNX_BYTES, 9880512);
    assert.equal(DET_YML_BYTES, 885);
    assert.equal(DET_TOTAL_BYTES, 9881397);
    assert.equal(DET_EXACT_MB, 9.88);
    assert.equal(DET_SIZE_MB, 9.9);
    assert.equal(REC_ONNX_BYTES, 21159378);
    assert.equal(REC_YML_BYTES, 150579);
    assert.equal(REC_TOTAL_BYTES, 21309957);
    assert.equal(REC_EXACT_MB, 21.31);
    assert.equal(REC_SIZE_MB, 21.3);
    assert.equal(COMBINED_MULTI_SIZE_MB, 31.2);
    assert.equal(REC_VOCAB_SIZE, 18710);
    assert.equal(SCENE_PRESETS.length, 7);
    assert.equal(WILD_REGIMES.length, 5);
    assert.deepEqual([...ABLATION_THRESHOLDS], [0.2, 0.3, 0.4, 0.5, 0.6, 0.7]);
    assert.deepEqual([...ABLATION_UNCLIP_RATIOS], [1.0, 1.4, 1.8, 2.2]);
  });

  it("parses official PP-OCRv6_small_det_onnx inference.yml without confusing box_thresh and thresh", () => {
    const sampleYml = `
Global:
  model_name: PP-OCRv6_small_det
PostProcess:
  box_thresh: 0.45
  max_candidates: 3000
  name: DBPostProcess
  thresh: 0.2
  unclip_ratio: 1.4
PreProcess:
  transform_ops:
  - DecodeImage:
      img_mode: BGR
  - NormalizeImage:
      mean:
      - 0.485
      - 0.456
      - 0.406
      std:
      - 0.229
      - 0.224
      - 0.225
`;
    const cfg = parseDetInferenceYaml(sampleYml);
    assert.equal(cfg.modelName, "PP-OCRv6_small_det");
    assert.equal(cfg.postProcessName, "DBPostProcess");
    assert.equal(cfg.thresh, 0.2);
    assert.equal(cfg.boxThresh, 0.45);
    assert.equal(cfg.unclipRatio, 1.4);
    assert.equal(cfg.maxCandidates, 3000);
    assert.equal(cfg.imgMode, "BGR");
    assert.deepEqual(cfg.mean, [0.485, 0.456, 0.406]);
    assert.deepEqual(cfg.std, [0.229, 0.224, 0.225]);
  });

  it("parses PaddleOCR character_dict YAML with CTC blank=0 and trailing space token", () => {
    const yml = [
      "PostProcess:",
      "  name: CTCLabelDecode",
      "  character_dict:",
      "  - A",
      "  - B",
      "  - ''''",
      "  - '9'",
      "PreProcess:",
    ].join("\n");
    const charset = parsePaddleCharacterDict(yml);
    assert.deepEqual(charset, ["", "A", "B", "'", "9", " "]);
    assert.throws(() => parsePaddleCharacterDict("PostProcess:\n  name: none"), /character_dict not found/);
  });

  it("normalizes RGBA to BGR ImageNet CHW (det) and BGR [-1,1] CHW (rec) and snaps dims to x32", () => {
    const dims = computeDetResizeDims(960, 600, 640);
    assert.equal(dims.nw, 640);
    assert.equal(dims.nh, 416);
    assert.equal(dims.nw % 32, 0);
    assert.equal(dims.nh % 32, 0);
    assert.throws(() => validateImageDimensions(0, 100), /Invalid image dimensions/);

    // 1 pixel: R=255, G=128, B=0
    const rgba = new Uint8ClampedArray([255, 128, 0, 255]);
    const detChw = preprocessDetRgbaToBgrChw(rgba, 1, 1, DET_DEFAULT_MEAN, DET_DEFAULT_STD);
    assert.ok(Math.abs(detChw[0] - (0 - DET_DEFAULT_MEAN[0]) / DET_DEFAULT_STD[0]) < 1e-5);
    assert.ok(Math.abs(detChw[1] - (128 / 255 - DET_DEFAULT_MEAN[1]) / DET_DEFAULT_STD[1]) < 1e-5);
    assert.ok(Math.abs(detChw[2] - (1 - DET_DEFAULT_MEAN[2]) / DET_DEFAULT_STD[2]) < 1e-5);

    const recChw = preprocessRecRgbaToBgrChw(rgba, 1, 1);
    assert.ok(Math.abs(recChw[0] - -1) < 1e-5);
    assert.ok(Math.abs(recChw[2] - 1) < 1e-5);
  });

  it("decodes DBNet probability maps showing threshold merging vs splitting and unclip expansion", () => {
    // 64x32 synthetic probability map with two close text-line kernels joined by a weak 0.28 bridge
    const nw = 64;
    const nh = 32;
    const prob = new Float32Array(nw * nh);
    const fillRect = (x0, y0, x1, y1, val) => {
      for (let y = y0; y < y1; y++) {
        for (let x = x0; x < x1; x++) prob[y * nw + x] = val;
      }
    };
    fillRect(6, 8, 26, 22, 0.92);
    fillRect(30, 8, 52, 22, 0.90);
    fillRect(26, 12, 30, 18, 0.28); // bridge merges at thresh 0.20, separates at thresh 0.40+

    const merged = decodeDbProbabilityMap(prob, nw, nh, { thresh: 0.2, boxThresh: 0.45, unclipRatio: 1.4 }, 640, 320);
    const split = decodeDbProbabilityMap(prob, nw, nh, { thresh: 0.4, boxThresh: 0.45, unclipRatio: 1.4 }, 640, 320);
    assert.equal(merged.nanCount, 0);
    assert.equal(merged.boxes.length, 1, "low thresh 0.20 merges bridged blobs into 1 polygon");
    assert.equal(split.boxes.length, 2, "higher thresh 0.40 separates into 2 clean polygons");

    const ab = runThresholdAblation(prob, nw, nh, 640, 320, { thresh: 0.4, unclipRatio: 1.4 });
    assert.equal(ab.thresholdRows.length, 6);
    assert.equal(ab.unclipRows.length, 4);
    assert.ok(
      ab.unclipRows[3].meanBoxAreaPx > ab.unclipRows[0].meanBoxAreaPx,
      "higher unclip_ratio must strictly increase polygon area",
    );

    const heat = buildProbHeatmapRgba(prob, nw, nh, DET_DEFAULT_THRESH);
    assert.equal(heat.length, nw * nh * 4);
    assert.equal(countNonFinite(heat), 0);

    const u = minAreaUnclippedRect(
      [
        { x: 10, y: 10 },
        { x: 40, y: 10 },
        { x: 40, y: 20 },
        { x: 10, y: 20 },
      ],
      DET_DEFAULT_UNCLIP_RATIO,
    );
    assert.equal(u.quad.length, 4);
    assert.ok(u.expansion > 0);
  });

  it("evaluates greedy 1-to-1 IoU recall/retention, horizontal motion blur, and greedy CTC decoding", () => {
    assert.equal(computeBoxIoU({ x0: 0, y0: 0, x1: 10, y1: 10 }, { x0: 0, y0: 0, x1: 10, y1: 10 }), 1);
    assert.equal(computeBoxIoU({ x0: 0, y0: 0, x1: 10, y1: 10 }, { x0: 20, y0: 20, x1: 30, y1: 30 }), 0);

    const ev = evaluateDetectionRecall(
      [
        { box: { x0: 10, y0: 10, x1: 110, y1: 30 }, detScore: 0.9 },
        { box: { x0: 10, y0: 60, x1: 90, y1: 80 }, detScore: 0.85 },
      ],
      [
        { label: "L1", box: { x0: 10, y0: 10, x1: 110, y1: 30 } },
        { label: "L2", box: { x0: 10, y0: 60, x1: 110, y1: 80 } },
        { label: "L3", box: { x0: 10, y0: 120, x1: 110, y1: 140 } },
      ],
      0.35,
    );
    assert.equal(ev.refCount, 3);
    assert.equal(ev.matchedCount, 2);
    assert.equal(ev.recallPct, 66.7);
    assert.ok(ev.boxIoURetention > 0.5 && ev.boxIoURetention < 0.7);

    // Motion blur deterministic test
    const w = 16;
    const h = 4;
    const img = new Uint8ClampedArray(w * h * 4);
    for (let y = 0; y < h; y++) {
      const idx = (y * w + 8) * 4;
      img[idx] = 255;
      img[idx + 1] = 255;
      img[idx + 2] = 255;
      img[idx + 3] = 255;
    }
    const blurred = applyHorizontalMotionBlurRgba(img, w, h, 3);
    assert.equal(blurred.length, img.length);
    assert.ok(blurred[7 * 4] > 0 && blurred[8 * 4] < 255);

    // CTC greedy decode collapses repeats and skips blank=0
    const charset = ["", "O", "K", " "];
    const T = 5;
    const V = 4;
    const logits = new Float32Array(T * V);
    const seq = [1, 1, 0, 2, 2]; // O, O(dup), blank, K, K(dup) -> "OK"
    seq.forEach((cls, t) => {
      logits[t * V + cls] = 0.96;
    });
    const ctc = decodeCtcLogits(logits, T, V, charset);
    assert.equal(ctc.text, "OK");
    assert.equal(ctc.nanCount, 0);
    assert.ok(ctc.recScore > 0.95);
  });

  it("sanitizes OWASP CSV formula prefixes across all 5 route CSV formatters", () => {
    assert.equal(csvCell("=CMD()"), "'=CMD()");
    assert.equal(csvCell("+1+1"), "'+1+1");
    assert.equal(csvCell("-2+3"), "'-2+3");
    assert.equal(csvCell("@SUM(A1)"), "'@SUM(A1)");

    const box = {
      index: 1,
      w: 100,
      h: 24,
      angle: 0,
      detScore: 0.94,
      peakProb: 0.99,
      unclipDistancePx: 5.2,
      box: { x0: 10, y0: 20, x1: 110, y1: 44 },
      points: [{ x: 10, y: 20 }, { x: 110, y: 20 }, { x: 110, y: 44 }, { x: 10, y: 44 }],
    };
    assert.ok(formatOverviewCsv([box], { source: "=evil" }).includes("'=evil"));
    assert.ok(
      formatAblationCsv(
        [{ thresh: 0.2, unclipRatio: 1.4, rawComponentCount: 10, boxCount: 10, meanBoxScore: 0.9, meanBoxAreaPx: 2000, regime: "Balanced", nanCount: 0 }],
        [{ thresh: 0.2, unclipRatio: 1.4, rawComponentCount: 10, boxCount: 10, meanBoxAreaPx: 2000, totalAreaPct: 12, nanCount: 0 }],
        "+src",
      ).includes("'+src"),
    );
    assert.ok(formatQueueCsv([{ name: "@doc", status: "done", detMs: 180, nanCount: 0, boxes: [box] }]).includes("'@doc"));
    assert.ok(
      formatWildCsv([{ id: "tiny-8px", label: "Tiny 8px", refCount: 9, detCount: 9, matchedCount: 9, recallPct: 100, precisionPct: 100, boxIoURetentionPct: 70.5, meanMatchedIoU: 0.705, detMs: 280, nanCount: 0 }]).includes("box_iou_retention_pct"),
    );
    assert.ok(
      formatMultiModelCsv([{ ...box, text: "=EVIL_TEXT", recScore: 0.99 }], "street-signs").includes("'=EVIL_TEXT"),
    );
  });
});

describe("pp-ocrv6-small-det-onnx per-file download-tracker totals (never doubled) & worker lifecycles", () => {
  it("aggregates Stage 1 Det per-file events to exact 9,881,397 B and Stage 2 Rec to exact 21,309,957 B", () => {
    // Stage 1 Det cold path
    const detTracker = createDownloadTracker();
    const detFeed = transformersAdapter((evt) => detTracker.ingest(evt));
    detFeed({ status: "initiate", file: DET_ONNX_FILE, name: DET_ONNX_FILE, total: DET_ONNX_BYTES });
    detFeed({ status: "initiate", file: DET_YML_FILE, name: DET_YML_FILE, total: DET_YML_BYTES });
    let snap = detTracker.snapshot();
    assert.equal(snap.files.length, 2);
    assert.equal(snap.aggregate.totalBytes, DET_TOTAL_BYTES);
    assert.equal(snap.phase, "discovering");

    detFeed({ status: "download", file: DET_ONNX_FILE, name: DET_ONNX_FILE, total: DET_ONNX_BYTES });
    detFeed({ status: "progress", file: DET_ONNX_FILE, name: DET_ONNX_FILE, loaded: 4_000_000, total: DET_ONNX_BYTES });
    snap = detTracker.snapshot();
    assert.equal(snap.aggregate.totalBytes, DET_TOTAL_BYTES);
    assert.equal(snap.aggregate.loadedBytes, 4_000_000);
    assert.equal(snap.phase, "downloading");

    detFeed({ status: "done", file: DET_ONNX_FILE, name: DET_ONNX_FILE, loaded: DET_ONNX_BYTES, total: DET_ONNX_BYTES });
    detFeed({ status: "done", file: DET_YML_FILE, name: DET_YML_FILE, loaded: DET_YML_BYTES, total: DET_YML_BYTES });
    snap = detTracker.snapshot();
    assert.equal(snap.aggregate.complete, 2);
    assert.equal(snap.aggregate.loadedBytes, DET_TOTAL_BYTES);
    assert.equal(snap.aggregate.totalBytes, DET_TOTAL_BYTES);
    assert.equal(snap.phase, "initialising");

    // Stage 1 warm cache-hit path (no progress event before done => state === "cached")
    const warmDet = createDownloadTracker();
    const warmFeed = transformersAdapter((evt) => warmDet.ingest(evt));
    warmFeed({ status: "initiate", file: DET_ONNX_FILE, name: DET_ONNX_FILE, total: DET_ONNX_BYTES });
    warmFeed({ status: "initiate", file: DET_YML_FILE, name: DET_YML_FILE, total: DET_YML_BYTES });
    warmFeed({ status: "done", file: DET_ONNX_FILE, name: DET_ONNX_FILE, total: DET_ONNX_BYTES });
    warmFeed({ status: "done", file: DET_YML_FILE, name: DET_YML_FILE, total: DET_YML_BYTES });
    const warmSnap = warmDet.snapshot();
    assert.equal(warmSnap.aggregate.totalBytes, DET_TOTAL_BYTES);
    assert.ok(warmSnap.files.every((f) => f.state === "cached"));

    // Stage 2 Rec cold path
    const recTracker = createDownloadTracker();
    const recFeed = transformersAdapter((evt) => recTracker.ingest(evt));
    recFeed({ status: "initiate", file: REC_ONNX_FILE, name: REC_ONNX_FILE, total: REC_ONNX_BYTES });
    recFeed({ status: "initiate", file: REC_YML_FILE, name: REC_YML_FILE, total: REC_YML_BYTES });
    recFeed({ status: "download", file: REC_ONNX_FILE, name: REC_ONNX_FILE, total: REC_ONNX_BYTES });
    recFeed({ status: "progress", file: REC_ONNX_FILE, name: REC_ONNX_FILE, loaded: 10_000_000, total: REC_ONNX_BYTES });
    recFeed({ status: "done", file: REC_ONNX_FILE, name: REC_ONNX_FILE, loaded: REC_ONNX_BYTES, total: REC_ONNX_BYTES });
    recFeed({ status: "done", file: REC_YML_FILE, name: REC_YML_FILE, loaded: REC_YML_BYTES, total: REC_YML_BYTES });
    const recSnap = recTracker.snapshot();
    assert.equal(recSnap.aggregate.totalBytes, REC_TOTAL_BYTES);
    assert.equal(recSnap.aggregate.loadedBytes, REC_TOTAL_BYTES);
    assert.equal(recSnap.aggregate.complete, 2);
  });

  it("PpOcrDetEngine & PpOcrRecEngine coalesce load, serialize FIFO, suppress dispose errors, and recover on Retry", async () => {
    const detMocks = [];
    const det = new PpOcrDetEngine({
      workerFactory: () => {
        const w = createMockWorker();
        detMocks.push(w);
        return w;
      },
    });

    const p1 = det.load();
    const p2 = det.load();
    assert.equal(detMocks.length, 1);
    assert.equal(detMocks[0].posted.length, 1);
    detMocks[0].emit("message", { type: "ready", device: "wasm", dtype: "fp32", sizeMB: DET_SIZE_MB, exactMB: DET_EXACT_MB });
    const [r1, r2] = await Promise.all([p1, p2]);
    assert.equal(r1.dtype, "fp32");
    assert.equal(r2.exactMB, DET_EXACT_MB);

    const d1 = det.detectRgba({ rgba: new Uint8ClampedArray(16), nw: 2, nh: 2 });
    const d2 = det.detectRgba({ rgba: new Uint8ClampedArray(16), nw: 2, nh: 2 });
    assert.equal(detMocks[0].posted.filter((x) => x.msg.type === "detect").length, 1);
    const id1 = detMocks[0].posted[1].msg.id;
    detMocks[0].emit("message", { type: "result", id: id1, boxes: [], rawComponentCount: 0, detMs: 120, nanCount: 0, probBuffer: new Float32Array(4).buffer });
    const out1 = await d1;
    assert.equal(out1.detMs, 120);
    assert.equal(detMocks[0].posted.filter((x) => x.msg.type === "detect").length, 2);

    det.dispose();
    await assert.rejects(d2, (err) => err?.cancelledByEpoch === true);
    assert.equal(detMocks[0].terminated, true);

    const pCrash = det.load();
    detMocks[1].emit("error", { message: "simulated WASM crash" });
    await assert.rejects(pCrash, /simulated WASM crash/);
    assert.equal(detMocks[1].terminated, true);

    const pRetry = det.load();
    detMocks[2].emit("message", { type: "ready", device: "wasm", dtype: "fp32", sizeMB: DET_SIZE_MB });
    const info = await pRetry;
    assert.equal(info.device, "wasm");

    // Stage 2 independent recognizer lifecycle
    const recMocks = [];
    const rec = new PpOcrRecEngine({
      workerFactory: () => {
        const w = createMockWorker();
        recMocks.push(w);
        return w;
      },
    });
    const rp = rec.load();
    recMocks[0].emit("message", { type: "ready", device: "wasm", dtype: "fp32", sizeMB: REC_SIZE_MB, vocabSize: REC_VOCAB_SIZE });
    const rInfo = await rp;
    assert.equal(rInfo.vocabSize, 18710);

    const rc = rec.recognizeCrops([{ boxIndex: 1, width: 32, height: 48, rgba: new Uint8ClampedArray(32 * 48 * 4) }]);
    const rid = recMocks[0].posted[1].msg.id;
    recMocks[0].emit("message", { type: "recResult", id: rid, results: [{ boxIndex: 1, text: "STOP", recScore: 0.99 }], totalRecMs: 85, nanCount: 0, vocabSize: 18710 });
    const recRes = await rc;
    assert.equal(recRes.results[0].text, "STOP");
    rec.dispose();
    assert.equal(recMocks[0].terminated, true);
  });
});

describe("pp-ocrv6-small-det-onnx static route, design-system, show-code, pin & schema invariants", () => {
  it("enforces zero innerHTML, zero raw hex, zero dashed borders, zero 999px pills, [hidden], ORT logging, and shared loader hooks", () => {
    const css = readFileSync(join(MODEL_DIR, "ppocr-det.css"), "utf8");
    assert.ok(/\[hidden\]\s*\{\s*display:\s*none\s*!important;?\s*\}/.test(css), "ppocr-det.css must declare [hidden]{display:none !important}");
    assert.ok(!/#[0-9a-fA-F]{3,8}\b/.test(css), "ppocr-det.css must contain zero raw hex colors");
    assert.ok(!/border[^;]*dashed/i.test(css), "ppocr-det.css must contain zero dashed borders");
    assert.ok(!/999px|9999px/.test(css), "ppocr-det.css must contain zero 999px pill radii");
    assert.ok(!/var\(--(?:ok|err)\)/.test(css), "ppocr-det.css must use --good/--bad, never --ok/--err");

    const js = readFileSync(join(MODEL_DIR, "ppocr-det.js"), "utf8");
    assert.ok(!/\.innerHTML\b|\.outerHTML\b|insertAdjacentHTML/.test(js), "ppocr-det.js must have zero innerHTML");
    assert.ok(!/["']#[0-9a-fA-F]{3,8}["']/.test(js), "ppocr-det.js must have zero raw hex colors");

    for (const wFile of ["worker.js", "rec-worker.js"]) {
      const wSrc = readFileSync(join(MODEL_DIR, wFile), "utf8");
      assert.ok(
        wSrc.includes("https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/ort.wasm.min.mjs"),
        `${wFile} must pin allowlisted onnxruntime-web@1.21.0`,
      );
      assert.ok(/ort\.env\.logLevel\s*=\s*["']error["']/.test(wSrc), `${wFile} must set ort.env.logLevel = 'error'`);
      assert.ok(/logSeverityLevel:\s*3/.test(wSrc), `${wFile} must set logSeverityLevel: 3`);
      assert.ok(/\.release\?\.\(\)/.test(wSrc), `${wFile} must genuinely release ORT session`);
      assert.ok(/status:\s*"initiate"/.test(wSrc) && /status:\s*"download"/.test(wSrc) && /status:\s*"done"/.test(wSrc), `${wFile} must emit per-file initiate/download/progress/done`);
    }

    for (const rel of ROUTE_FILES) {
      const html = readFileSync(join(MODEL_DIR, rel), "utf8");
      assert.ok(!/\.innerHTML\b|\.outerHTML\b|insertAdjacentHTML/.test(html), `${rel} must have zero innerHTML`);
      const htmlNoIcon = html.replace(/href="data:image\/svg\+xml,[^"]*"/g, "");
      assert.ok(!/#[0-9a-fA-F]{3,8}\b/.test(htmlNoIcon), `${rel} must have zero raw hex colors`);
      assert.ok(html.includes("createModelLoader"), `${rel} must adopt shared createModelLoader`);
      assert.ok(html.includes("public/image-credit.js"), `${rel} must include public/image-credit.js`);
      assert.ok(html.includes("lib/show-code.js"), `${rel} must include lib/show-code.js`);
      assert.ok(!/onnxruntime-web@1\.21\.0[.,;)]/.test(html), `${rel} must have zero trailing punctuation after @1.21.0`);
    }

    const overview = readFileSync(join(MODEL_DIR, "index.html"), "utf8");
    assert.ok(overview.includes("PaddlePaddle/PP-OCRv6_small_det_onnx"), "Overview must declare literal HF id");
    assert.ok(overview.includes("image-to-text"), "Overview must declare image-to-text task");

    const multi = readFileSync(join(MODEL_DIR, "multi-model/index.html"), "utf8");
    assert.ok(multi.includes("createModelPack"), "multi-model/ must use createModelPack");
    assert.ok(multi.includes("tuckIndividual: true"), "multi-model/ must set tuckIndividual: true");
    assert.ok(multi.includes('"PaddlePaddle/PP-OCRv6_small_det_onnx"'), "multi-model/ must declare literal Stage 1 ID");
    assert.ok(multi.includes('"PaddlePaddle/PP-OCRv6_small_rec_onnx"'), "multi-model/ must declare literal Stage 2 ID");
    const packPos = multi.indexOf("data-model-pack");
    const stagePos = multi.indexOf("det-stage-grid");
    assert.ok(packPos > 0 && stagePos > packPos, "multi-model/ must place data-model-pack BEFORE stage cards");
  });

  it("validates conformance.json and _questions.json schemas cleanly", () => {
    const confPath = join(MODEL_DIR, "conformance.json");
    assert.ok(existsSync(confPath));
    const suite = JSON.parse(readFileSync(confPath, "utf8"));
    assert.deepEqual(validateSuite(suite), []);
    assert.equal(suite.identity.hfId, "PaddlePaddle/PP-OCRv6_small_det_onnx");
    assert.equal(suite.identity.task, "image-to-text");

    const qPath = join(MODEL_DIR, "_questions.json");
    assert.ok(existsSync(qPath));
    const critique = JSON.parse(readFileSync(qPath, "utf8"));
    assert.deepEqual(validateCritique(critique), []);
  });

  it("verifies all 8 show-code blocks map to vm.Script-balanced exact brace boundaries", () => {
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
        assert.equal(opens, closes, `${rel} ${srcRel}:${start}-${end} unbalanced braces`);
        assert.equal(lines[end - 1].trim(), "}", `${rel} ${srcRel}:${start}-${end} must end on exact closing brace`);
        const parseable = slice.replace(/^export\s+/, "");
        assert.doesNotThrow(() => new vm.Script(parseable), `${rel} ${srcRel}:${start}-${end} must parse in vm.Script`);
        checked += 1;
      }
    }
    assert.equal(checked, 8, "expected 8 show-code blocks across all 5 routes");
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

    const files = [...ROUTE_FILES, "worker.js", "rec-worker.js", "ppocr-det.js", "ppocr-det-core.mjs"];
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
});
