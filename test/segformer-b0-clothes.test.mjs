import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, it } from "node:test";
import { fileURLToPath } from "node:url";
import vm from "node:vm";

import {
  applyOklchGarmentTint,
  applyWardrobePerturbation,
  BACKEND,
  buildMaskOverlayRgba,
  buildSkuCatalogRecord,
  CLOTHES_CLASSES,
  COMBINED_MULTI_SIZE_MB,
  computeFashionClipShift,
  computeGarmentCropRect,
  computeGarmentIoU,
  countNonFinite,
  csvCell,
  DEFAULT_FASHION_PROMPTS,
  DTYPE,
  extractIsolatedGarmentRgba,
  FAMILY,
  FASHION_CLIP_DTYPE,
  FASHION_CLIP_MODEL_ID,
  FASHION_CLIP_ONNX_BYTES,
  FASHION_CLIP_SIZE_MB,
  formatCatalogManifestCsv,
  formatCoverageCsv,
  formatMultiModelCsv,
  formatRobustnessCsv,
  GARMENT_CLASS_INDICES,
  LICENSE,
  LOCKED_CLASS_INDICES,
  MODALITY,
  MODEL_ID,
  MODEL_REVISION,
  MODEL_SIZE_MB,
  OKLCH_SWATCHES,
  oklchToSrgb,
  ONNX_BYTES,
  ONNX_FILE,
  RESOLUTION_PRESETS,
  RUNTIME,
  sanitizeText,
  srgbToOklch,
  summarizeClassCoverage,
  SUPER_CATEGORIES,
  swatchCssRgb,
  TASK,
  UPSTREAM_ID,
  validateImageDimensions,
  WARDROBE_SCENES,
  WILD_PERTURBATIONS,
} from "../models/segformer-b0-clothes/segformer-core.mjs";
import {
  FashionClipStageClient,
  SegFormerClothesEngine,
} from "../models/segformer-b0-clothes/segformer.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const REPO_ROOT = fileURLToPath(new URL("..", import.meta.url));
const MODEL_DIR = join(REPO_ROOT, "models", "segformer-b0-clothes");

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

describe("segformer-b0-clothes pure core math, taxonomy, OKLCH tint & perturbations", () => {
  it("exposes verified Xenova/segformer_b0_clothes and FashionCLIP 2.0 contract metadata", () => {
    assert.equal(MODEL_ID, "Xenova/segformer_b0_clothes");
    assert.equal(UPSTREAM_ID, "mattmdjaga/segformer_b0_clothes");
    assert.equal(MODEL_REVISION, "a2489ea8e7ec1ee912190546bad31a4906ccca76");
    assert.equal(TASK, "image-segmentation");
    assert.equal(MODALITY, "vision");
    assert.equal(FAMILY, "segformer-b0-clothes");
    assert.equal(BACKEND, "wasm");
    assert.equal(RUNTIME, "transformers.js");
    assert.equal(DTYPE, "q8");
    assert.equal(ONNX_FILE, "onnx/model_quantized.onnx");
    assert.equal(ONNX_BYTES, 4384537);
    assert.equal(MODEL_SIZE_MB, 4.4);
    assert.equal(LICENSE, "mit");

    assert.equal(FASHION_CLIP_MODEL_ID, "patrickjohncyh/fashion-clip");
    assert.equal(FASHION_CLIP_DTYPE, "fp32");
    assert.equal(FASHION_CLIP_ONNX_BYTES, 605804513);
    assert.equal(FASHION_CLIP_SIZE_MB, 609.4);
    assert.equal(COMBINED_MULTI_SIZE_MB, 613.8);

    assert.equal(CLOTHES_CLASSES.length, 18);
    assert.equal(SUPER_CATEGORIES.length, 5);
    assert.equal(GARMENT_CLASS_INDICES.size + LOCKED_CLASS_INDICES.size, 18);
    assert.deepEqual([...RESOLUTION_PRESETS], [256, 384, 512]);
    assert.equal(WARDROBE_SCENES.length, 6);
    assert.equal(WILD_PERTURBATIONS.length, 5);
    assert.ok(OKLCH_SWATCHES.length >= 6);
    assert.ok(DEFAULT_FASHION_PROMPTS.length >= 6);
  });

  it("round-trips sRGB <-> OKLCH and strictly bit-locks background/body during garment tinting", () => {
    const sample = [68, 108, 172];
    const ok = srgbToOklch(sample[0], sample[1], sample[2]);
    const back = oklchToSrgb(ok.L, ok.C, ok.H);
    assert.ok(Math.abs(back[0] - sample[0]) <= 2);
    assert.ok(Math.abs(back[1] - sample[1]) <= 2);
    assert.ok(Math.abs(back[2] - sample[2]) <= 2);
    assert.ok(swatchCssRgb(OKLCH_SWATCHES[0]).startsWith("rgb("));

    // 4-pixel image: [Background(0), Upper-clothes(4), Face(11), Pants(6)]
    const rgba = new Uint8ClampedArray([
      240, 236, 228, 255,
      62, 90, 144, 255,
      210, 170, 145, 255,
      88, 99, 64, 255,
    ]);
    const classMap = new Uint8Array([0, 4, 11, 6]);
    const confMap = new Uint8Array([250, 240, 245, 235]);

    // Attempting to tint both Upper-clothes(4) and locked Face(11) must ONLY touch Upper-clothes(4)
    const res = applyOklchGarmentTint({
      sourceRgba: rgba,
      classMap,
      confMap,
      width: 4,
      height: 1,
      selectedClasses: new Set([4, 11]),
      tint: { enabled: true, hue: 38, chroma: 0.16, lightnessShift: 0.04, strength: 1 },
    });
    assert.equal(res.modifiedPixels, 1);
    assert.equal(res.lockedPixelsPreserved, 3);
    // Background, Face, Pants must be bit-identical
    assert.deepEqual([...res.rgba.slice(0, 4)], [240, 236, 228, 255]);
    assert.deepEqual([...res.rgba.slice(8, 12)], [210, 170, 145, 255]);
    assert.deepEqual([...res.rgba.slice(12, 16)], [88, 99, 64, 255]);
    // Upper-clothes pixel shifted toward warm terracotta (R > B)
    assert.ok(res.rgba[4] > res.rgba[6]);
  });

  it("computes exact 18-class & 5-group Super-Category coverage, threshold filtering, and isolated crop", () => {
    const w = 10;
    const h = 10;
    const classMap = new Uint8Array(w * h);
    const confMap = new Uint8Array(w * h);
    const rgba = new Uint8ClampedArray(w * h * 4);
    rgba.fill(200);
    confMap.fill(240);

    // 4x4 Upper-clothes block at (2..5, 2..5) with high conf, plus 2 low-conf Pants pixels
    for (let y = 2; y <= 5; y++) {
      for (let x = 2; x <= 5; x++) {
        classMap[y * w + x] = 4;
      }
    }
    classMap[7 * w + 3] = 6;
    confMap[7 * w + 3] = 80; // ~0.31 conf
    classMap[7 * w + 4] = 6;
    confMap[7 * w + 4] = 80;

    const sum0 = summarizeClassCoverage(classMap, confMap, w, h, { threshold: 0 });
    assert.equal(sum0.garmentPixels, 18);
    assert.equal(sum0.garmentCoveragePct, 18);
    assert.equal(sum0.uncertainPixels, 0);
    assert.equal(sum0.superCategories.find((s) => s.id === "top").pixels, 16);
    assert.equal(sum0.superCategories.find((s) => s.id === "bottom").pixels, 2);

    const sumHi = summarizeClassCoverage(classMap, confMap, w, h, { threshold: 0.5 });
    assert.equal(sumHi.garmentPixels, 16);
    assert.equal(sumHi.uncertainPixels, 2);

    const overlay = buildMaskOverlayRgba(classMap, confMap, w, h, {
      mode: "super-category",
      threshold: 0.5,
      opacity: 0.7,
    });
    assert.equal(overlay.length, w * h * 4);
    assert.equal(overlay[(7 * w + 3) * 4 + 3], 0, "filtered uncertain pixel must be transparent");
    assert.ok(overlay[(2 * w + 2) * 4 + 3] > 0, "confident garment pixel must be painted");

    const rect = computeGarmentCropRect(classMap, w, h, [4], 0);
    assert.deepEqual({ sx: rect.sx, sy: rect.sy, sw: rect.sw, sh: rect.sh }, { sx: 2, sy: 2, sw: 4, sh: 4 });

    const iso = extractIsolatedGarmentRgba({ sourceRgba: rgba, classMap, width: w, height: h, targetClasses: [4] });
    assert.equal(iso.rgba.length, iso.width * iso.height * 4);
    assert.equal(countNonFinite(iso.rgba), 0);

    assert.throws(() => validateImageDimensions(0, 50), /Invalid image dimensions/);
    assert.throws(() => validateImageDimensions(50, 10000), /Invalid image dimensions/);
  });

  it("applies all 5 Wild perturbations deterministically and computes aligned garment IoU", () => {
    const w = 24;
    const h = 24;
    const src = new Uint8ClampedArray(w * h * 4);
    for (let i = 0; i < w * h; i++) {
      src[i * 4] = 80;
      src[i * 4 + 1] = 120;
      src[i * 4 + 2] = 180;
      src[i * 4 + 3] = 255;
    }

    for (const p of WILD_PERTURBATIONS) {
      const res = applyWardrobePerturbation(src, w, h, p.id);
      assert.equal(res.rgba.length, src.length, `${p.id} must preserve RGBA buffer length`);
      assert.equal(countNonFinite(res.rgba), 0, `${p.id} must have 0 NaNs`);
      if (p.id === "tight-crop") assert.ok(res.cropRect && res.cropRect.sw < w);
    }

    const baseMap = new Uint8Array(w * h);
    const pertMap = new Uint8Array(w * h);
    for (let y = 4; y < 20; y++) {
      for (let x = 4; x < 20; x++) {
        baseMap[y * w + x] = 4;
        if (x < 16) pertMap[y * w + x] = 4; // 75% overlap
      }
    }
    const iou = computeGarmentIoU(baseMap, pertMap, w, h);
    assert.equal(iou.garmentBinaryIoU, 0.75);
    assert.equal(iou.garmentBinaryIoUPct, 75);
    assert.equal(iou.garmentMeanIoU, 0.75);
  });

  it("builds SKU catalog records, FashionCLIP shift diffs, and OWASP formula-safe CSVs", () => {
    const summary = {
      garmentCoveragePct: 38.5,
      meanConfidence: 0.912,
      classes: [
        { index: 4, label: "Upper-clothes", garment: true, pct: 26.5, pixels: 1000, meanConf: 0.94, bbox: { xmin: 1, ymin: 2, xmax: 10, ymax: 20 } },
        { index: 6, label: "Pants", garment: true, pct: 12.0, pixels: 450, meanConf: 0.88, bbox: { xmin: 2, ymin: 21, xmax: 9, ymax: 40 } },
      ],
      superCategories: [
        { id: "top", label: "Top", pct: 26.5 },
        { id: "bottom", label: "Bottom", pct: 12.0 },
        { id: "background", label: "Background", pct: 61.5 },
      ],
    };
    const rec = buildSkuCatalogRecord({
      sku: "=SKU-1",
      name: "<script>Blazer</script>",
      summary,
      elapsedMs: 310,
      nanCount: 0,
    });
    assert.equal(rec.readiness, "Catalog-Ready");
    assert.equal(rec.primaryGarment, "Upper-clothes");
    assert.ok(!rec.name.includes("<script>"));
    assert.equal(sanitizeText("a<b>c\x00"), "abc");

    assert.equal(csvCell("=CMD()"), "'=CMD()");
    assert.equal(csvCell("+1+1"), "'+1+1");
    assert.equal(csvCell("-2+3"), "'-2+3");
    assert.equal(csvCell("@SUM(A1)"), "'@SUM(A1)");

    assert.ok(formatCoverageCsv(summary).includes("class_index,label"));
    assert.ok(formatCatalogManifestCsv([rec]).includes("'=SKU-1"));
    assert.ok(
      formatRobustnessCsv([
        { id: "hue-light", label: "+Hue", garmentBinaryIoUPct: 91.2, garmentMeanIoUPct: 88.4, pixelAgreementPct: 93.1, garmentCoveragePct: 37.5, elapsedMs: 320, nanCount: 0 },
      ]).includes("'+Hue"),
    );

    const shift = computeFashionClipShift(
      { labels: ["blazer", "tee"], probabilities: [0.6, 0.4], cosines: [0.3, 0.2] },
      { labels: ["blazer", "tee"], probabilities: [0.85, 0.15], cosines: [0.36, 0.18] },
    );
    assert.equal(shift[0].label, "blazer");
    assert.equal(shift[0].deltaProbPp, 25);
    assert.ok(formatMultiModelCsv(shift, summary).includes("stage2-fashion-clip"));
  });
});

describe("segformer-b0-clothes worker client lifecycle invariants", () => {
  it("coalesces load(), serializes FIFO segmentRgba(), suppresses dispose errors, and supports Retry after crash", async () => {
    const mocks = [];
    const engine = new SegFormerClothesEngine({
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

    mocks[0].emit("message", { type: "ready", device: "wasm", dtype: "q8", initMs: 1200 });
    const [r1, r2] = await Promise.all([p1, p2]);
    assert.equal(r1.dtype, "q8");
    assert.equal(r2.sizeMB, 4.4);

    // FIFO serialization: enqueue two segment calls
    const rgba = new Uint8ClampedArray(16 * 16 * 4);
    const s1 = engine.segmentRgba({ rgba, width: 16, height: 16, inputSize: 256 });
    const s2 = engine.segmentRgba({ rgba, width: 16, height: 16, inputSize: 512 });
    assert.equal(mocks[0].posted.filter((x) => x.msg.type === "segment").length, 1);

    const id1 = mocks[0].posted[1].msg.id;
    mocks[0].emit("message", {
      type: "segmented",
      id: id1,
      width: 16,
      height: 16,
      inputSize: 256,
      pixelDims: [1, 3, 256, 256],
      logitsDims: [1, 18, 64, 64],
      classMapBuffer: new Uint8Array(256).buffer,
      confMapBuffer: new Uint8Array(256).buffer,
      nanCount: 0,
      elapsedMs: 115,
    });
    const out1 = await s1;
    assert.equal(out1.inputSize, 256);
    assert.equal(mocks[0].posted.filter((x) => x.msg.type === "segment").length, 2);

    // Dispose rejects pending s2 with cancelledByEpoch = true
    engine.dispose();
    await assert.rejects(s2, (err) => err?.cancelledByEpoch === true);
    assert.equal(mocks[0].terminated, true);

    // Fatal worker error tears down so Retry spawns a clean worker
    const pCrash = engine.load();
    assert.equal(mocks.length, 2);
    mocks[1].emit("error", { message: "simulated WASM crash" });
    await assert.rejects(pCrash, /simulated WASM crash/);
    assert.equal(mocks[1].terminated, true);

    const pRetry = engine.load();
    assert.equal(mocks.length, 3);
    mocks[2].emit("message", { type: "ready", device: "wasm", dtype: "q8", initMs: 900 });
    const retryInfo = await pRetry;
    assert.equal(retryInfo.device, "wasm");
  });

  it("FashionClipStageClient coalesces load(), classifies FIFO, and isolates dispose() from Stage 1", async () => {
    const mocks = [];
    const client = new FashionClipStageClient({
      workerFactory: () => {
        const w = createMockWorker();
        mocks.push(w);
        return w;
      },
    });
    const p = client.load();
    assert.equal(mocks[0].posted[0].msg.type, "load");
    assert.equal(mocks[0].posted[0].msg.kind, "fashion");
    mocks[0].emit("message", { type: "ready", kind: "fashion", device: "wasm" });
    const info = await p;
    assert.equal(info.dtype, "fp32");

    const c1 = client.classify("data:image/png;base64,AA==", ["blazer", "tee"]);
    const id = mocks[0].posted[1].msg.id;
    mocks[0].emit("message", {
      type: "result",
      id,
      kind: "fashion",
      labels: ["blazer", "tee"],
      probabilities: [0.8, 0.2],
      logits: [2.1, 0.7],
      cosines: [0.32, 0.14],
      elapsedMs: 1200,
    });
    const res = await c1;
    assert.equal(res.nanCount, 0);
    assert.equal(res.labels[0], "blazer");

    client.dispose();
    assert.equal(mocks[0].terminated, true);
  });
});

describe("segformer-b0-clothes static route, design-system, show-code & schema invariants", () => {
  it("enforces zero innerHTML, zero raw hex, zero dashed borders, zero 999px pills, [hidden], and mandatory shared hooks", () => {
    const css = readFileSync(join(MODEL_DIR, "segformer.css"), "utf8");
    assert.ok(/\[hidden\]\s*\{\s*display:\s*none\s*!important;?\s*\}/.test(css), "segformer.css must declare [hidden]{display:none !important}");
    assert.ok(!/#[0-9a-fA-F]{3,8}\b/.test(css), "segformer.css must contain zero raw hex colors");
    assert.ok(!/border[^;]*dashed/i.test(css), "segformer.css must contain zero dashed borders");
    assert.ok(!/999px|9999px/.test(css), "segformer.css must contain zero 999px pill radii");
    assert.ok(!/var\(--(?:ok|err)\)/.test(css), "segformer.css must use --good/--bad, never --ok/--err");

    for (const jsFile of ["segformer-core.mjs", "segformer.js", "worker.js"]) {
      const src = readFileSync(join(MODEL_DIR, jsFile), "utf8");
      assert.ok(!/\.innerHTML\b|\.outerHTML\b|insertAdjacentHTML/.test(src), `${jsFile} must have zero innerHTML injection`);
      assert.ok(!/["']#[0-9a-fA-F]{3,8}["']/.test(src), `${jsFile} must have zero raw hex colors`);
    }

    const worker = readFileSync(join(MODEL_DIR, "worker.js"), "utf8");
    assert.ok(worker.includes('../../lib/webai.js'), "worker.js must import shared ../../lib/webai.js");
    assert.ok(worker.includes('"Xenova/segformer_b0_clothes"'), "worker.js must use literal Xenova/segformer_b0_clothes");
    assert.ok(/\.dispose\?\.\(\)/.test(worker), "worker.js must genuinely dispose ONNX sessions");

    for (const rel of ROUTE_FILES) {
      const html = readFileSync(join(MODEL_DIR, rel), "utf8");
      assert.ok(!/\.innerHTML\b|\.outerHTML\b|insertAdjacentHTML/.test(html), `${rel} must have zero innerHTML`);
      const htmlNoIcon = html.replace(/href="data:image\/svg\+xml,[^"]*"/g, "");
      assert.ok(!/#[0-9a-fA-F]{3,8}\b/.test(htmlNoIcon), `${rel} must have zero raw hex colors`);
      assert.ok(html.includes("createModelLoader"), `${rel} must adopt shared createModelLoader`);
      assert.ok(html.includes("public/image-credit.js"), `${rel} must include public/image-credit.js`);
      assert.ok(html.includes("lib/show-code.js"), `${rel} must include lib/show-code.js`);
      assert.ok(!html.includes("file-btn"), `${rel} must not use legacy dashed .file-btn`);
      assert.ok(!/@\d+\.\d+\.\d+[.,;)]/.test(html), `${rel} must not place trailing punctuation right after @version`);
    }

    const overview = readFileSync(join(MODEL_DIR, "index.html"), "utf8");
    assert.ok(overview.includes("Xenova/segformer_b0_clothes"), "Overview must declare Xenova/segformer_b0_clothes");
    assert.ok(overview.includes("image-segmentation"), "Overview must declare image-segmentation");

    const multi = readFileSync(join(MODEL_DIR, "multi-model/index.html"), "utf8");
    assert.ok(multi.includes("createModelPack"), "multi-model/ must use createModelPack");
    assert.ok(multi.includes("tuckIndividual: true"), "multi-model/ must set tuckIndividual: true");
    assert.ok(multi.includes("patrickjohncyh/fashion-clip"), "multi-model/ must declare patrickjohncyh/fashion-clip");
    const packPos = multi.indexOf("data-model-pack");
    const stagePos = multi.indexOf("sf-stage-grid");
    assert.ok(packPos > 0 && stagePos > packPos, "multi-model/ must place data-model-pack BEFORE stage cards");
  });

  it("validates conformance.json and _questions.json schemas cleanly", () => {
    const confPath = join(MODEL_DIR, "conformance.json");
    assert.ok(existsSync(confPath), "models/segformer-b0-clothes/conformance.json must exist");
    const suite = JSON.parse(readFileSync(confPath, "utf8"));
    assert.deepEqual(validateSuite(suite), []);
    assert.deepEqual(suite.identity, {
      hfId: "Xenova/segformer_b0_clothes",
      task: "image-segmentation",
      backend: "wasm",
    });

    const qPath = join(MODEL_DIR, "_questions.json");
    assert.ok(existsSync(qPath), "models/segformer-b0-clothes/_questions.json must exist");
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
        const parseable = slice.replace(/^export\s+/, "");
        assert.doesNotThrow(() => new vm.Script(parseable), `${rel} ${srcRel}:${start}-${end} must parse cleanly in vm.Script`);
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

    const files = [...ROUTE_FILES, "worker.js", "segformer.js", "segformer-core.mjs"];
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
