import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, it } from "node:test";
import { fileURLToPath } from "node:url";
import vm from "node:vm";

import {
  applyWildDegradation,
  BACKEND,
  blitTileCore,
  buildAlphaCutoutFromMask,
  COMBINED_MULTI_SIZE_MB,
  computeDetailGainRgba,
  computeEdgeAcutance,
  computeLaplacianVariance,
  computeLoupeGeometry,
  computeLumaHistogram,
  computePsnrRgba,
  computeRestorationMetrics,
  computeRingingIndex,
  computeSsimRgba,
  computeTileSeamDiscontinuity,
  computeWorkingInputDims,
  countNonFinite,
  csvCell,
  DTYPE,
  EXACT_SIZE_MB,
  FAMILY,
  formatBasicsAblationCsv,
  formatMultiModelCsv,
  formatOverviewCsv,
  formatPracticalQueueCsv,
  formatWildStressCsv,
  LICENSE,
  MODALITY,
  MODEL_BYTES,
  MODEL_FILE,
  MODEL_ID,
  MODEL_REVISION,
  MODEL_SIZE_MB,
  MODEL_TYPE,
  planTiles,
  resampleRgbaBicubic,
  resampleRgbaBilinear,
  resampleRgbaNearest,
  SAMPLE_PRESETS,
  sanitizeReportText,
  SCALE_FACTOR,
  SLUG,
  TASK,
  TRANSFORMERS_VERSION,
  U2NETP_LICENSE,
  U2NETP_MODEL_ID,
  U2NETP_SIZE_MB,
  validateImageDimensions,
  WILD_DEGRADATIONS,
} from "../models/4x-apisr-grl-gan-generator-onnx/apisr-core.mjs";
import { ApisrEngine, U2NetpStageClient } from "../models/4x-apisr-grl-gan-generator-onnx/apisr.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const REPO_ROOT = fileURLToPath(new URL("..", import.meta.url));
const MODEL_DIR = join(REPO_ROOT, "models", "4x-apisr-grl-gan-generator-onnx");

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

function makePatternRgba(w, h) {
  const buf = new Uint8ClampedArray(w * h * 4);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const o = (y * w + x) * 4;
      const edge = ((x >> 2) + (y >> 2)) % 2 === 0;
      buf[o] = edge ? Math.min(255, 190 + ((x * 5) % 60)) : 24 + ((y * 7) % 50);
      buf[o + 1] = edge ? 150 + ((y * 3) % 70) : 40 + ((x * 9) % 55);
      buf[o + 2] = edge ? 75 + (((x + y) * 4) % 90) : 110 + ((x * 5) % 80);
      buf[o + 3] = 255;
    }
  }
  return buf;
}

describe("4x-apisr-grl-gan-generator-onnx pure core math, tiling, degradations & exports", () => {
  it("exposes verified Xenova/4x_APISR_GRL_GAN_generator-onnx contract metadata", () => {
    assert.equal(SLUG, "4x-apisr-grl-gan-generator-onnx");
    assert.equal(MODEL_ID, "Xenova/4x_APISR_GRL_GAN_generator-onnx");
    assert.equal(MODEL_REVISION, "5e55535f4fce1f4b3e4ab1c24835b86f08e7ba8f");
    assert.equal(MODEL_FILE, "onnx/model.onnx");
    assert.equal(MODEL_BYTES, 6488522);
    assert.equal(EXACT_SIZE_MB, 6.49);
    assert.equal(MODEL_SIZE_MB, 6.5);
    assert.equal(TASK, "image-to-image");
    assert.equal(MODALITY, "vision");
    assert.equal(FAMILY, "4x-apisr-grl-gan-generator");
    assert.equal(MODEL_TYPE, "swin2sr");
    assert.equal(BACKEND, "wasm");
    assert.equal(TRANSFORMERS_VERSION, "3.7.5");
    assert.equal(DTYPE, "fp32");
    assert.equal(LICENSE, "gpl-3.0");
    assert.equal(SCALE_FACTOR, 4);
    assert.equal(U2NETP_MODEL_ID, "BritishWerewolf/U-2-Netp");
    assert.equal(U2NETP_SIZE_MB, 4.57);
    assert.equal(U2NETP_LICENSE, "apache-2.0");
    assert.equal(COMBINED_MULTI_SIZE_MB, 11.06);
    assert.equal(SAMPLE_PRESETS.length, 6);
    assert.equal(WILD_DEGRADATIONS.length, 5);
  });

  it("plans overlapping tiles and crops Swin2SR pad_size=4 extra padding to exact 4W x 4H", () => {
    const dims = computeWorkingInputDims(1600, 1200, 128);
    assert.deepEqual(dims, { inW: 128, inH: 96, outW: 512, outH: 384 });

    const plan = planTiles(97, 73, 64, 8);
    assert.equal(plan.outW, 388);
    assert.equal(plan.outH, 292);
    assert.equal(plan.cols, 2);
    assert.equal(plan.rows, 2);
    assert.equal(plan.tiles.length, 4);

    // Simulate Swin2SRImageProcessor pad_size=4 adding extra padded pixels on right/bottom
    const dst = new Uint8ClampedArray(plan.outW * plan.outH * 4);
    let totalNan = 0;
    for (const tile of plan.tiles) {
      const paddedW = Math.ceil(tile.tw / 4) * 4 * 4;
      const paddedH = Math.ceil(tile.th / 4) * 4 * 4;
      const fakeRgb = new Uint8ClampedArray(paddedW * paddedH * 3).fill(144);
      totalNan += blitTileCore(dst, plan.outW, fakeRgb, paddedW, 3, tile);
    }
    assert.equal(totalNan, 0);
    assert.equal(dst[0], 144);
    assert.equal(dst[dst.length - 1], 255);
    assert.equal(dst[dst.length - 4], 144);

    // Non-finite detection in raw float source
    const badTile = plan.tiles[0];
    const badSrc = new Float32Array(badTile.tw * 4 * badTile.th * 4 * 3).fill(100);
    badSrc[0] = Number.NaN;
    const nanHits = blitTileCore(dst, plan.outW, badSrc, badTile.tw * 4, 3, badTile);
    assert.ok(nanHits >= 1);

    assert.throws(() => validateImageDimensions(0, 64), /Invalid image dimensions/);
    assert.throws(() => validateImageDimensions(5000, 5000), /Image too large/);
  });

  it("resamples deterministically (nearest, bilinear, bicubic) and measures sharpness, acutance, ringing, seam, PSNR, SSIM", () => {
    const src = makePatternRgba(32, 24);
    const near = resampleRgbaNearest(src, 32, 24, 128, 96);
    const bil = resampleRgbaBilinear(src, 32, 24, 128, 96);
    const bic = resampleRgbaBicubic(src, 32, 24, 128, 96);

    assert.equal(near.length, 128 * 96 * 4);
    assert.equal(bil.length, 128 * 96 * 4);
    assert.equal(bic.length, 128 * 96 * 4);

    const lapNear = computeLaplacianVariance(near, 128, 96);
    const lapBil = computeLaplacianVariance(bil, 128, 96);
    assert.ok(lapNear > lapBil, "nearest edge steps have higher Laplacian energy than blurred bilinear");

    const acutBic = computeEdgeAcutance(bic, 128, 96);
    assert.ok(acutBic > 0);
    assert.equal(computeRingingIndex(bic, bic, 128, 96), 0);
    assert.equal(computePsnrRgba(bic, bic, 128, 96), 99.99);
    assert.equal(computeSsimRgba(bic, bic, 128, 96), 1);

    const plan = planTiles(64, 48, 32, 4);
    const bicSeam = resampleRgbaBicubic(makePatternRgba(64, 48), 64, 48, 256, 192);
    const seam = computeTileSeamDiscontinuity(bicSeam, 256, 192, plan);
    assert.ok(seam.seamCount >= 2);
    assert.ok(Number.isFinite(seam.seamRatio));

    const detail = computeDetailGainRgba(bil, bic, 128, 96);
    assert.equal(detail.rgba.length, 128 * 96 * 4);
    assert.ok(detail.meanAbsDelta >= 0);

    const hist = computeLumaHistogram(bic, 32);
    assert.equal(hist.length, 32);
    assert.equal(countNonFinite(hist), 0);

    const metrics = computeRestorationMetrics({
      bicubicRgba: bil,
      neuralRgba: bic,
      refRgba: near,
      width: 128,
      height: 96,
      plan,
    });
    assert.equal(metrics.nanCount, 0);
    assert.equal(metrics.hasReference, true);
    assert.ok(metrics.psnrNeural > 0 && metrics.ssimNeural > 0);

    const loupe = computeLoupeGeometry({
      normX: 0.4,
      normY: 0.6,
      imgW: 512,
      imgH: 384,
      stageW: 512,
      stageH: 384,
      magnification: 4,
    });
    assert.equal(loupe.magnification, 4);
    assert.ok(loupe.radius > 20 && loupe.sw >= 16);
  });

  it("applies all 5 Wild degradations deterministically and composites 4x alpha cutouts + die-cut stickers", () => {
    const src = makePatternRgba(32, 32);
    for (const deg of WILD_DEGRADATIONS) {
      const out = applyWildDegradation(src, 32, 32, deg.id, 0.75);
      assert.equal(out.length, src.length, `${deg.id} length preserved`);
      assert.equal(countNonFinite(out), 0, `${deg.id} zero NaNs`);
      const psnr = computePsnrRgba(src, out, 32, 32);
      assert.ok(psnr < 99, `${deg.id} must measurably alter the input (psnr=${psnr})`);
    }

    // Alpha cutout & die-cut white border dilation test
    const upscaled = makePatternRgba(64, 64);
    const mask = new Float32Array(16 * 16);
    for (let y = 4; y < 12; y++) {
      for (let x = 4; x < 12; x++) mask[y * 16 + x] = 1;
    }
    const plain = buildAlphaCutoutFromMask(upscaled, 64, 64, mask, 16, 16, {
      threshold: 0.5,
      softness: 0.1,
      stickerBorderPx: 0,
    });
    assert.equal(plain.cutoutRgba[3], 0, "corner pixel must be transparent");
    const centerOff = (32 * 64 + 32) * 4;
    assert.equal(plain.cutoutRgba[centerOff + 3], 255, "center pixel must be opaque");
    assert.ok(plain.alphaStats.fgCoveragePct > 15 && plain.alphaStats.fgCoveragePct < 45);

    const sticker = buildAlphaCutoutFromMask(upscaled, 64, 64, mask, 16, 16, {
      threshold: 0.5,
      softness: 0.1,
      stickerBorderPx: 4,
    });
    assert.equal(sticker.alphaStats.stickerBorderPx, 4);
    assert.equal(sticker.cutoutRgba[centerOff + 3], 255);
  });

  it("neutralizes OWASP formula-injection cells across all 5 route CSV formatters", () => {
    assert.equal(csvCell("=CMD()"), "'=CMD()");
    assert.equal(csvCell("+1+1"), "'+1+1");
    assert.equal(csvCell("-2+3"), "'-2+3");
    assert.equal(csvCell("@SUM(A1)"), "'@SUM(A1)");
    assert.equal(sanitizeReportText("=evil\x00name"), "'=evil name");

    const sampleMetrics = {
      sharpBicubic: 12.4,
      sharpNeural: 420.5,
      sharpnessRatio: 33.91,
      acutanceBicubic: 8.2,
      acutanceNeural: 24.5,
      ringingIndex: 2.1,
      seamRatio: 1.02,
      psnrBicubic: 20.1,
      psnrNeural: 21.8,
      ssimBicubic: 0.62,
      ssimNeural: 0.71,
      nanCount: 0,
    };

    assert.ok(
      formatOverviewCsv({
        source: "=inject.png",
        inW: 128,
        inH: 96,
        outW: 512,
        outH: 384,
        tilesCompleted: 2,
        tileSize: 96,
        overlap: 8,
        meanAbsDelta: 7.4,
        infMs: 920,
        metrics: sampleMetrics,
      }).includes("'=inject.png"),
    );

    assert.ok(
      formatBasicsAblationCsv([
        {
          method: "+APISR",
          outW: 384,
          outH: 288,
          tileSize: 64,
          overlap: 8,
          sharpness: 420,
          acutance: 24,
          ringingIndex: 2.1,
          seamRatio: 1.01,
          meanAbsDelta: 6.5,
          inferMs: 810,
          nanCount: 0,
        },
      ]).includes("'+APISR"),
    );

    assert.ok(
      formatPracticalQueueCsv([
        {
          id: "c1",
          label: "@crop",
          status: "done",
          inW: 128,
          inH: 96,
          outW: 512,
          outH: 384,
          tilesCompleted: 2,
          infMs: 900,
          metrics: sampleMetrics,
        },
      ]).includes("'@crop"),
    );

    assert.ok(
      formatWildStressCsv([
        {
          degradationId: "jpeg-q20",
          label: "-JPEG Q20",
          inW: 96,
          inH: 72,
          outW: 384,
          outH: 288,
          infMs: 740,
          metrics: sampleMetrics,
        },
      ]).includes("'-JPEG Q20"),
    );

    assert.ok(
      formatMultiModelCsv({
        source: "=sneaker",
        stage1: { width: 320, height: 320, inferMs: 180, nanCount: 0 },
        stage2: { inW: 96, inH: 60, outW: 384, outH: 240, infMs: 650, metrics: sampleMetrics },
        cutoutStats: { fgCoveragePct: 38.4 },
        threshold: 0.45,
        stickerBorderPx: 4,
      }).includes("stage2-4x-apisr-grl-gan"),
    );
  });
});

describe("4x-apisr-grl-gan-generator-onnx worker client lifecycle invariants", () => {
  it("coalesces load(), serializes FIFO upscale(), streams tileProgress, handles cancel/dispose, and recovers on Retry", async () => {
    const mocks = [];
    const engine = new ApisrEngine({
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

    mocks[0].emit("message", { type: "ready", device: "wasm", dtype: "fp32", scale: 4, sizeMB: 6.49, loadMs: 220 });
    const [r1, r2] = await Promise.all([p1, p2]);
    assert.equal(r1.dtype, "fp32");
    assert.equal(r2.scale, 4);

    // FIFO serialization: enqueue two upscales
    const tilesSeen = [];
    const u1 = engine.upscale({
      rgba: makePatternRgba(16, 16),
      width: 16,
      height: 16,
      onTileProgress: (tp) => tilesSeen.push(tp.done),
    });
    const u2 = engine.upscale({
      rgba: makePatternRgba(16, 16),
      width: 16,
      height: 16,
    });
    assert.equal(mocks[0].posted.filter((x) => x.msg.type === "run").length, 1);

    const id1 = mocks[0].posted[1].msg.id;
    mocks[0].emit("message", { type: "tileProgress", id: id1, done: 1, total: 1, tileMs: 120 });
    mocks[0].emit("message", { type: "result", id: id1, outW: 64, outH: 64, infMs: 120, metrics: { nanCount: 0 } });
    const res1 = await u1;
    assert.equal(res1.outW, 64);
    assert.deepEqual(tilesSeen, [1]);
    assert.equal(mocks[0].posted.filter((x) => x.msg.type === "run").length, 2);

    // Dispose rejects in-flight u2 with cancelledByEpoch = true & terminates worker
    engine.dispose();
    await assert.rejects(u2, (err) => err?.cancelledByEpoch === true && err?.isDisposed === true);
    assert.equal(mocks[0].terminated, true);

    // Fatal worker error tears down cleanly so Retry spawns fresh worker
    const pCrash = engine.load();
    assert.equal(mocks.length, 2);
    mocks[1].emit("error", { message: "simulated WASM crash" });
    await assert.rejects(pCrash, /simulated WASM crash/);
    assert.equal(mocks[1].terminated, true);

    const pRetry = engine.load();
    assert.equal(mocks.length, 3);
    mocks[2].emit("message", { type: "ready", device: "wasm", dtype: "fp32", scale: 4, sizeMB: 6.49 });
    const retryInfo = await pRetry;
    assert.equal(retryInfo.device, "wasm");
  });

  it("U2NetpStageClient supports independent load, segment, and dispose without affecting Stage 2", async () => {
    const mocks = [];
    const u2 = new U2NetpStageClient({
      workerFactory: () => {
        const w = createMockWorker();
        mocks.push(w);
        return w;
      },
    });
    const lp = u2.load();
    mocks[0].emit("message", { type: "ready", device: "wasm", dtype: "fp32", sizeMB: 4.57 });
    const info = await lp;
    assert.equal(info.sizeMB, 4.57);

    const sp = u2.segment({ rgba: new Uint8ClampedArray(320 * 320 * 4), width: 320, height: 320 });
    const sid = mocks[0].posted[1].msg.id;
    mocks[0].emit("message", { type: "result", id: sid, width: 320, height: 320, mask: new Float32Array(320 * 320), inferMs: 210, nanCount: 0 });
    const sres = await sp;
    assert.equal(sres.nanCount, 0);

    u2.dispose();
    assert.equal(mocks[0].terminated, true);
  });
});

describe("4x-apisr-grl-gan-generator-onnx static route, design-system, show-code, stage-literal & schema gates", () => {
  it("enforces zero innerHTML, zero raw hex, zero 999px pills, zero dashed borders, [hidden], zero --ok/--err, and shared webai.js pin", () => {
    assert.equal(existsSync(join(REPO_ROOT, "deno.json")), false, "ZERO Deno config allowed");

    const css = readFileSync(join(MODEL_DIR, "apisr.css"), "utf8");
    assert.ok(/\[hidden\]\s*\{\s*display:\s*none\s*!important;?\s*\}/.test(css), "apisr.css must declare [hidden]{display:none !important}");
    assert.ok(!/#[0-9a-fA-F]{3,8}\b/.test(css), "apisr.css must contain zero raw hex colors");
    assert.ok(!/border[^;]*dashed/i.test(css), "apisr.css must contain zero dashed borders");
    assert.ok(!/999px|9999px/.test(css), "apisr.css must contain zero 999px pills");
    assert.ok(!/var\(--(?:ok|err)\)/.test(css), "apisr.css must never use --ok or --err");

    const js = readFileSync(join(MODEL_DIR, "apisr.js"), "utf8");
    assert.ok(!/\.innerHTML\b|\.outerHTML\b|insertAdjacentHTML/.test(js), "apisr.js must have zero innerHTML");
    assert.ok(!/["']#[0-9a-fA-F]{3,8}["']/.test(js), "apisr.js must have zero raw hex literals");

    const worker = readFileSync(join(MODEL_DIR, "worker.js"), "utf8");
    assert.ok(worker.includes('from "../../lib/webai.js"'), "worker.js must import shared TRANSFORMERS_URL from ../../lib/webai.js");
    assert.ok(worker.includes('pipeline("image-to-image", "Xenova/4x_APISR_GRL_GAN_generator-onnx"'), "worker.js must use literal pipeline model ID");
    assert.ok(worker.includes('dtype: "fp32"'), "worker.js must pin dtype: fp32");
    assert.ok(!/@huggingface\/transformers@/.test(worker), "worker.js must have zero local transformers.js pin override");

    for (const rel of ROUTE_FILES) {
      const html = readFileSync(join(MODEL_DIR, rel), "utf8");
      assert.ok(!/\.innerHTML\b|\.outerHTML\b|insertAdjacentHTML/.test(html), `${rel} must have zero innerHTML`);
      const htmlNoIcon = html.replace(/href="data:image\/svg\+xml,[^"]*"/g, "");
      assert.ok(!/#[0-9a-fA-F]{3,8}\b/.test(htmlNoIcon), `${rel} must have zero raw hex colors`);
      assert.ok(html.includes("createModelLoader"), `${rel} must adopt shared createModelLoader`);
      assert.ok(html.includes("public/image-credit.js"), `${rel} must include public/image-credit.js`);
      assert.ok(html.includes("lib/show-code.js"), `${rel} must include lib/show-code.js`);
      assert.ok(html.includes("GPL-3.0"), `${rel} must disclose GPL-3.0`);
      assert.ok(!/@\d+\.\d+\.\d+[.,;)]/.test(html), `${rel} must have zero trailing punctuation after @version`);
    }

    const overview = readFileSync(join(MODEL_DIR, "index.html"), "utf8");
    assert.ok(overview.includes("Xenova/4x_APISR_GRL_GAN_generator-onnx"), "Overview must declare exact HF ID");
    assert.ok(overview.includes("image-to-image"), "Overview must declare exact task");
    assert.ok(overview.includes("fp32"), "Overview must declare fp32 dtype");

    const multi = readFileSync(join(MODEL_DIR, "multi-model/index.html"), "utf8");
    assert.ok(multi.includes("createModelPack"), "multi-model/ must use createModelPack");
    assert.ok(multi.includes("tuckIndividual: true"), "multi-model/ must set tuckIndividual: true");
    const packPos = multi.indexOf("data-model-pack");
    const stagePos = multi.indexOf("sr-stage-grid");
    assert.ok(packPos > 0 && stagePos > packPos, "multi-model/ must place data-model-pack BEFORE stage cards");
  });

  it("ensures every show-code data-lines range maps to balanced vm.Script-valid function boundaries", () => {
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
        const parseable = slice.replace(/^export\s+/, "");
        assert.doesNotThrow(() => new vm.Script(parseable), `${rel} ${srcRel}:${start}-${end} must parse cleanly in vm.Script`);
        checked += 1;
      }
    }
    assert.equal(checked, 6, "expected 6 show-code blocks across all 5 routes");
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

    const files = [...ROUTE_FILES, "worker.js", "apisr.js", "apisr-core.mjs"];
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
    assert.ok(existsSync(confPath), "conformance.json must exist");
    const suite = JSON.parse(readFileSync(confPath, "utf8"));
    assert.deepEqual(validateSuite(suite), []);
    assert.equal(suite.identity.hfId, "Xenova/4x_APISR_GRL_GAN_generator-onnx");
    assert.equal(suite.identity.task, "image-to-image");
    assert.equal(suite.identity.backend, "wasm");

    const qPath = join(MODEL_DIR, "_questions.json");
    assert.ok(existsSync(qPath), "_questions.json must exist");
    const critique = JSON.parse(readFileSync(qPath, "utf8"));
    assert.deepEqual(validateCritique(critique), []);
  });
});
