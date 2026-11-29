import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, it } from "node:test";
import { fileURLToPath } from "node:url";

import {
  applyThresholdAndFeather,
  buildMaskSvgDocument,
  COMBINED_MULTI_SIZE_MB,
  computeLetterboxLayout,
  computeMaskIoU,
  computeMaskMetrics,
  computeTightCropBox,
  csvCell,
  dequantizeMaskToFloat32,
  escapeXml,
  extractActiveMask,
  formatBatchCsv,
  formatMultiModelCsv,
  formatRobustnessCsv,
  formatStagesCsv,
  IMAGENET_MEAN,
  IMAGENET_STD,
  INPUT_NAME,
  INPUT_SIZE,
  MODEL_ID,
  MODEL_SIZE_MB,
  normalizeSaliencyMap,
  ORT_VERSION,
  OUTPUT_NAMES,
  parseCandidateLabels,
  quantizeMaskToUint8,
  rgbaToU2NetFloat32CHW,
  STAGE_META,
  validateImageDimensions,
} from "../models/u-2-netp/u2netp-core.mjs";
import { TinyClipStageClient, U2NetpEngine } from "../models/u-2-netp/u2netp.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const REPO_ROOT = fileURLToPath(new URL("..", import.meta.url));
const MODEL_DIR = join(REPO_ROOT, "models", "u-2-netp");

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

describe("u-2-netp pure core math & preprocessing", () => {
  it("exposes verified BritishWerewolf/U-2-Netp contract metadata", () => {
    assert.equal(MODEL_ID, "BritishWerewolf/U-2-Netp");
    assert.equal(INPUT_NAME, "input.1");
    assert.equal(INPUT_SIZE, 320);
    assert.equal(MODEL_SIZE_MB, 4.57);
    assert.equal(ORT_VERSION, "1.21.0");
    assert.equal(COMBINED_MULTI_SIZE_MB, 28.85);
    assert.equal(STAGE_META.length, 7);
    assert.deepEqual(OUTPUT_NAMES, ["1959", "1960", "1961", "1962", "1963", "1964", "1965"]);
  });

  it("computes letterbox and stretch layouts accurately and rejects 0x0 inputs", () => {
    const lb = computeLetterboxLayout(1200, 1600, 320, "letterbox");
    assert.equal(lb.drawW, 240);
    assert.equal(lb.drawH, 320);
    assert.equal(lb.padRight, 80);
    assert.equal(lb.padBottom, 0);

    const st = computeLetterboxLayout(1200, 1600, 320, "stretch");
    assert.equal(st.drawW, 320);
    assert.equal(st.drawH, 320);
    assert.equal(st.padRight, 0);

    assert.throws(() => validateImageDimensions(0, 100), /Invalid image dimensions/);
    assert.throws(() => validateImageDimensions(100, -5), /Invalid image dimensions/);
  });

  it("normalizes RGBA pixels into ImageNet RGB CHW float32 tensor", () => {
    // 2x1 pixels: pure white (255,255,255,255) and pure black (0,0,0,255)
    const rgba = new Uint8ClampedArray([255, 255, 255, 255, 0, 0, 0, 255]);
    const chw = rgbaToU2NetFloat32CHW(rgba, 2, 1);
    assert.equal(chw.length, 6);
    assert.ok(Math.abs(chw[0] - (1 - IMAGENET_MEAN[0]) / IMAGENET_STD[0]) < 1e-5);
    assert.ok(Math.abs(chw[2] - (1 - IMAGENET_MEAN[1]) / IMAGENET_STD[1]) < 1e-5);
    assert.ok(Math.abs(chw[4] - (1 - IMAGENET_MEAN[2]) / IMAGENET_STD[2]) < 1e-5);
    assert.ok(Math.abs(chw[1] - (0 - IMAGENET_MEAN[0]) / IMAGENET_STD[0]) < 1e-5);
  });

  it("sanitizes NaNs in normalizeSaliencyMap and round-trips Uint8 quantization", () => {
    const raw = new Float32Array([0, 0.5, 1, Number.NaN]);
    const norm = normalizeSaliencyMap(raw, 4);
    assert.equal(norm.nanCount, 1);
    assert.equal(norm.data[0], 0);
    assert.equal(norm.data[2], 1);
    assert.equal(norm.data[3], 0);

    const u8 = quantizeMaskToUint8(norm.data);
    assert.deepEqual(Array.from(u8), [0, 128, 255, 0]);
    const back = dequantizeMaskToFloat32(u8);
    assert.ok(Math.abs(back[1] - 128 / 255) < 1e-6);
  });

  it("extracts active region without letterbox padding", () => {
    const layout = computeLetterboxLayout(100, 200, 32, "letterbox");
    assert.equal(layout.drawW, 16);
    assert.equal(layout.drawH, 32);
    const grid = new Float32Array(32 * 32).fill(9);
    for (let y = 0; y < 32; y++) {
      for (let x = 0; x < 16; x++) {
        grid[y * 32 + x] = y * 16 + x;
      }
    }
    const active = extractActiveMask(grid, layout);
    assert.equal(active.width, 16);
    assert.equal(active.height, 32);
    assert.equal(active.data[0], 0);
    assert.equal(active.data[15], 15);
    assert.equal(active.data[16], 16);
    assert.equal(active.data[active.data.length - 1], 511);
  });

  it("applies smoothstep threshold + feathering and computes exact metrics, IoU, and tight crop", () => {
    const mask = new Float32Array(16).fill(0);
    // 2x2 foreground block at (1..2, 1..2) inside 4x4 mask
    mask[5] = 1;
    mask[6] = 1;
    mask[9] = 1;
    mask[10] = 1;

    const refined = applyThresholdAndFeather(mask, 4, 4, { threshold: 0.5, softness: 0.1, featherPx: 1 });
    assert.equal(refined.length, 16);
    assert.ok(refined[5] > 0.3 && refined[5] < 1, "feathering softens hard binary corners");

    const metrics = computeMaskMetrics(mask, 4, 4, 0.5);
    assert.equal(metrics.fgPct, 25);
    assert.equal(metrics.bgPct, 75);
    assert.equal(metrics.softEdgePct, 0);
    assert.equal(metrics.bbox.empty, false);
    assert.equal(metrics.bbox.x, 0.25);
    assert.equal(metrics.bbox.w, 0.5);

    const shifted = new Float32Array(16).fill(0);
    shifted[6] = 1;
    shifted[7] = 1;
    shifted[10] = 1;
    shifted[11] = 1;
    const cmp = computeMaskIoU(mask, shifted, 0.5);
    // TP=2, FP=2, FN=2 -> IoU = 2/6 = 0.3333, Dice = 4/8 = 0.5
    assert.equal(cmp.tp, 2);
    assert.equal(cmp.fp, 2);
    assert.equal(cmp.fn, 2);
    assert.ok(Math.abs(cmp.iou - 1 / 3) < 0.001);
    assert.equal(cmp.dice, 0.5);

    const crop = computeTightCropBox(metrics.bbox, 400, 200, { padPct: 10, square: true });
    assert.equal(crop.empty, false);
    assert.equal(crop.w, crop.h);
  });

  it("generates OWASP-safe SVG silhouettes and formula-injection-safe CSV exports", () => {
    const mask = new Float32Array([0, 1, 1, 0]);
    const svg = buildMaskSvgDocument(mask, 2, 2, {
      threshold: 0.5,
      title: `Bad <script>alert("x")</script> & 'title'`,
      step: 1,
    });
    assert.ok(svg.startsWith("<?xml version=\"1.0\""));
    assert.ok(!svg.includes("<script>"));
    assert.ok(svg.includes("&lt;script&gt;"));
    assert.equal(escapeXml(`<a>"b"`), "&lt;a&gt;&quot;b&quot;");

    assert.equal(csvCell("=CMD()"), "'=CMD()");
    assert.equal(csvCell("+1+1"), "'+1+1");
    assert.equal(csvCell("-2+3"), "'-2+3");
    assert.equal(csvCell("@SUM(A1)"), "'@SUM(A1)");

    const stagesCsv = formatStagesCsv([
      { key: "d0", id: "1959", block: "Fusion", fgPct: 45, softEdgePct: 4, borderMean: 0.001, iouVsD0: 100, diceVsD0: 100, madVsD0: 0 },
    ]);
    assert.ok(stagesCsv.includes("stage_key,tensor_name"));

    const batchCsv = formatBatchCsv([
      { name: "=evil.png", origWidth: 100, origHeight: 100, crop: { x: 0, y: 0, w: 50, h: 50 }, metrics: { fgPct: 40, softEdgePct: 3 }, inferMs: 850, nanCount: 0, status: "done" },
    ]);
    assert.ok(batchCsv.includes("'=evil.png"));

    const robCsv = formatRobustnessCsv([
      { label: "Noise", scalePct: 100, occlusionPct: 0, noiseSigma: 40, brightnessPct: 100, iou: 91.2, dice: 95.4, mad: 0.03, fgPct: 44, inferMs: 880 },
    ]);
    assert.ok(robCsv.includes("iou_vs_clean"));

    const mmCsv = formatMultiModelCsv([
      { label: "cat", fullProb: 82.1, cutoutProb: 96.4, probDelta: 14.3, fullCosine: 0.28, cutoutCosine: 0.34, cosineDelta: 0.06 },
    ]);
    assert.ok(mmCsv.includes("isolated_cutout_prob"));

    assert.deepEqual(parseCandidateLabels("cat, Dog, cat\n sneaker ; "), ["cat", "Dog", "sneaker"]);
  });
});

describe("u-2-netp worker client lifecycle invariants", () => {
  it("coalesces load(), serializes FIFO segment requests, suppresses dispose errors, and supports Retry after crash", async () => {
    const mocks = [];
    const engine = new U2NetpEngine({
      workerFactory: () => {
        const w = createMockWorker();
        mocks.push(w);
        return w;
      },
    });

    // Coalesced load
    const p1 = engine.load();
    const p2 = engine.load();
    assert.equal(mocks.length, 1);
    assert.equal(mocks[0].posted.length, 1);
    assert.equal(mocks[0].posted[0].msg.type, "load");

    mocks[0].emit("message", {
      type: "ready",
      device: "wasm",
      dtype: "fp32",
      sizeMB: 4.57,
      inputNames: ["input.1"],
      outputNames: ["1959"],
    });
    const [r1, r2] = await Promise.all([p1, p2]);
    assert.equal(r1.dtype, "fp32");
    assert.equal(r2.sizeMB, 4.57);

    // FIFO serialization: enqueue two segment jobs; only 1 posted until first returns
    const s1 = engine.segmentPrepared({ rgba: new Uint8ClampedArray(16), width: 2, height: 2 });
    const s2 = engine.segmentPrepared({ rgba: new Uint8ClampedArray(16), width: 2, height: 2 });
    assert.equal(mocks[0].posted.filter((x) => x.msg.type === "segment").length, 1);

    const firstId = mocks[0].posted[1].msg.id;
    mocks[0].emit("message", { type: "result", id: firstId, mask: new Float32Array(4), inferMs: 800 });
    await s1;
    assert.equal(mocks[0].posted.filter((x) => x.msg.type === "segment").length, 2);

    // Dispose rejects pending job with cancelledByEpoch = true
    engine.dispose();
    await assert.rejects(s2, (err) => err?.cancelledByEpoch === true);
    assert.equal(mocks[0].terminated, true);

    // Fatal worker error tears down worker so Retry spawns a clean new worker
    const pCrash = engine.load();
    assert.equal(mocks.length, 2);
    mocks[1].emit("error", { message: "simulated OOM" });
    await assert.rejects(pCrash, /simulated OOM/);
    assert.equal(mocks[1].terminated, true);

    const pRetry = engine.load();
    assert.equal(mocks.length, 3);
    mocks[2].emit("message", { type: "ready", device: "wasm", dtype: "fp32", sizeMB: 4.57 });
    const retryInfo = await pRetry;
    assert.equal(retryInfo.device, "wasm");
  });

  it("TinyClipStageClient cleanly handles coalesced load and dispose", async () => {
    const mocks = [];
    const client = new TinyClipStageClient({
      workerFactory: () => {
        const w = createMockWorker();
        mocks.push(w);
        return w;
      },
    });
    const p = client.load();
    assert.equal(mocks[0].posted[0].msg.dtype, "q8");
    mocks[0].emit("message", { type: "ready", device: "wasm", dtype: "q8", sizeMB: 24.28 });
    const info = await p;
    assert.equal(info.sizeMB, 24.28);
    client.dispose();
    assert.equal(mocks[0].terminated, true);
  });
});

describe("u-2-netp static route, design-system, and conformance invariants", () => {
  it("enforces zero innerHTML, zero raw hex colors, zero dashed file-btn, and mandatory shared hooks across all 5 routes", () => {
    const css = readFileSync(join(MODEL_DIR, "u2netp.css"), "utf8");
    assert.ok(/\[hidden\]\s*\{\s*display:\s*none\s*!important;?\s*\}/.test(css), "u2netp.css must declare [hidden]{display:none !important}");
    assert.ok(!/#[0-9a-fA-F]{3,8}\b/.test(css), "u2netp.css must contain zero raw hex colors");
    assert.ok(!/border[^;]*dashed/i.test(css), "u2netp.css must contain zero dashed upload borders");

    const js = readFileSync(join(MODEL_DIR, "u2netp.js"), "utf8");
    assert.ok(!/\.innerHTML\b|\.outerHTML\b|insertAdjacentHTML/.test(js), "u2netp.js must have zero innerHTML injection");
    assert.ok(!/["']#[0-9a-fA-F]{3,8}["']/.test(js), "u2netp.js must have zero raw hex colors");

    const worker = readFileSync(join(MODEL_DIR, "worker.js"), "utf8");
    assert.ok(worker.includes("https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/ort.wasm.min.mjs"), "worker.js must use static pinned onnxruntime-web@1.21.0 URL");
    assert.ok(/\.release\?\.\(\)/.test(worker), "worker.js must genuinely release ORT session");

    for (const rel of ROUTE_FILES) {
      const html = readFileSync(join(MODEL_DIR, rel), "utf8");
      assert.ok(!/\.innerHTML\b|\.outerHTML\b|insertAdjacentHTML/.test(html), `${rel} must have zero innerHTML`);
      // Strip favicon data URI before checking for raw hex
      const htmlNoIcon = html.replace(/href="data:image\/svg\+xml,[^"]*"/g, "");
      assert.ok(!/#[0-9a-fA-F]{3,8}\b/.test(htmlNoIcon), `${rel} must have zero raw hex colors`);
      assert.ok(html.includes("createModelLoader"), `${rel} must adopt shared createModelLoader`);
      assert.ok(html.includes("public/image-credit.js"), `${rel} must include public/image-credit.js`);
      assert.ok(html.includes("lib/show-code.js"), `${rel} must include lib/show-code.js`);
      assert.ok(!html.includes("file-btn"), `${rel} must not use legacy dashed .file-btn`);
    }

    const multi = readFileSync(join(MODEL_DIR, "multi-model/index.html"), "utf8");
    assert.ok(multi.includes("createModelPack"), "multi-model/ must use createModelPack");
    assert.ok(multi.includes("tuckIndividual: true"), "multi-model/ must set tuckIndividual: true");
    const packPos = multi.indexOf("data-model-pack");
    const stagePos = multi.indexOf("u2-stage-grid");
    assert.ok(packPos > 0 && stagePos > packPos, "multi-model/ must place data-model-pack BEFORE stage cards");
  });

  it("validates conformance.json and _questions.json schemas cleanly", () => {
    const confPath = join(MODEL_DIR, "conformance.json");
    assert.ok(existsSync(confPath), "models/u-2-netp/conformance.json must exist");
    const suite = JSON.parse(readFileSync(confPath, "utf8"));
    assert.deepEqual(validateSuite(suite), []);

    const qPath = join(MODEL_DIR, "_questions.json");
    assert.ok(existsSync(qPath), "models/u-2-netp/_questions.json must exist");
    const critique = JSON.parse(readFileSync(qPath, "utf8"));
    assert.deepEqual(validateCritique(critique), []);
  });

  it("ensures every show-code data-lines range maps to balanced complete function/class boundaries", () => {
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
        assert.equal(opens, closes, `${rel} ${srcRel}:${start}-${end} has unbalanced braces (${opens} vs ${closes})`);
        assert.equal(lines[end - 1].trim(), "}", `${rel} ${srcRel}:${start}-${end} must end on exact closing brace`);
        checked += 1;
      }
    }
    assert.equal(checked, 6, "expected 6 show-code blocks across all 5 routes");
  });
});
