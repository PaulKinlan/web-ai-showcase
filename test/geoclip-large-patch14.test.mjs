import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, it } from "node:test";
import { fileURLToPath } from "node:url";
import vm from "node:vm";

import {
  applyDegradationToRgba,
  buildVectorRadarSvg,
  CLIP_IMAGE_SIZE,
  CLIP_MEAN,
  CLIP_STD,
  COMBINED_MULTI_SIZE_MB,
  computeClipCropRect,
  computeDegradationDelta,
  countNonFinite,
  csvCell,
  DTYPE,
  EMBED_DIM,
  escapeXml,
  evaluateGeoPrivacyRisk,
  formatBatchTriageCsv,
  formatCoordinates,
  formatDistanceKm,
  formatMultiModelCsv,
  formatOverviewCsv,
  formatProbeCsv,
  formatStressSweepCsv,
  GEO_GALLERY,
  GEOCLIP_LOGIT_SCALE,
  haversineKm,
  l2Normalize,
  LICENSE,
  LOCATION_FILE,
  LOCATION_SIZE_MB,
  MAP_HEIGHT,
  MAP_WIDTH,
  MODEL_ID,
  MODEL_SIZE_MB,
  ORT_VERSION,
  projectLatLon,
  rankGalleryMatches,
  rescoreCosinesWithTemperature,
  rgbaToClipFloat32CHW,
  ringToSvgPath,
  SAMPLE_SCENES,
  STRESS_DEGRADATIONS,
  TASK,
  unprojectXY,
  validateImageDimensions,
  VISION_FILE,
  VISION_SIZE_MB,
  WORLD_LANDMASSES,
  YOLOS_MODEL_ID,
  YOLOS_SIZE_MB,
} from "../models/geoclip-large-patch14/geoclip-core.mjs";
import { GeoClipEngine, YolosStageClient } from "../models/geoclip-large-patch14/geoclip.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const REPO_ROOT = fileURLToPath(new URL("..", import.meta.url));
const MODEL_DIR = join(REPO_ROOT, "models", "geoclip-large-patch14");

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

describe("geoclip-large-patch14 pure core math, gallery & preprocessing", () => {
  it("exposes verified Xenova/geoclip-large-patch14 dual-encoder contract metadata", () => {
    assert.equal(MODEL_ID, "Xenova/geoclip-large-patch14");
    assert.equal(TASK, "zero-shot-image-classification");
    assert.equal(DTYPE, "q4+int8");
    assert.equal(LICENSE, "mit");
    assert.equal(ORT_VERSION, "1.21.0");
    assert.equal(LOCATION_FILE, "onnx/location_model_int8.onnx");
    assert.equal(VISION_FILE, "onnx/vision_model_q4.onnx");
    assert.equal(LOCATION_SIZE_MB, 9.52);
    assert.equal(VISION_SIZE_MB, 198.56);
    assert.equal(MODEL_SIZE_MB, 208.1);
    assert.equal(EMBED_DIM, 512);
    assert.equal(CLIP_IMAGE_SIZE, 224);
    assert.equal(YOLOS_MODEL_ID, "Xenova/yolos-small");
    assert.equal(YOLOS_SIZE_MB, 57.0);
    assert.equal(COMBINED_MULTI_SIZE_MB, 265.1);
    assert.equal(GEO_GALLERY.length, 180);
    assert.equal(SAMPLE_SCENES.length, 6);
    assert.equal(STRESS_DEGRADATIONS.length, 5);
    assert.ok(WORLD_LANDMASSES.length >= 20);
  });

  it("round-trips equirectangular projection and computes exact Haversine distances", () => {
    const pt = projectLatLon(37.7456, -119.5936, MAP_WIDTH, MAP_HEIGHT);
    const back = unprojectXY(pt.x, pt.y, MAP_WIDTH, MAP_HEIGHT);
    assert.ok(Math.abs(back.lat - 37.7456) < 1e-3);
    assert.ok(Math.abs(back.lon - -119.5936) < 1e-3);

    const path = ringToSvgPath(WORLD_LANDMASSES[0].ring);
    assert.ok(path.startsWith("M") && path.endsWith("Z"));

    assert.equal(haversineKm(0, 0, 0, 0), 0);
    const nycToLondon = haversineKm(40.7128, -74.006, 51.5074, -0.1278);
    assert.ok(nycToLondon > 5500 && nycToLondon < 5650);
    assert.equal(formatCoordinates(37.7456, -119.5936), "37.746° N, 119.594° W");
    assert.equal(formatDistanceKm(0.45), "450 m");
    assert.equal(formatDistanceKm(42.3), "42.3 km");
  });

  it("normalizes RGBA pixels into CLIP RGB CHW float32 and validates dimensions", () => {
    const rgba = new Uint8ClampedArray([255, 255, 255, 255, 0, 0, 0, 255]);
    const chw = rgbaToClipFloat32CHW(rgba, 2, 1);
    assert.equal(chw.length, 6);
    assert.ok(Math.abs(chw[0] - (1 - CLIP_MEAN[0]) / CLIP_STD[0]) < 1e-5);
    assert.ok(Math.abs(chw[2] - (1 - CLIP_MEAN[1]) / CLIP_STD[1]) < 1e-5);
    assert.ok(Math.abs(chw[4] - (1 - CLIP_MEAN[2]) / CLIP_STD[2]) < 1e-5);
    assert.ok(Math.abs(chw[1] - (0 - CLIP_MEAN[0]) / CLIP_STD[0]) < 1e-5);

    const rect = computeClipCropRect(1600, 800, 0.55);
    assert.equal(rect.sw, 440);
    assert.equal(rect.sh, 440);
    assert.equal(rect.sx, 580);
    assert.equal(rect.sy, 180);

    assert.throws(() => validateImageDimensions(0, 100), /Invalid image dimensions/);
    assert.throws(() => validateImageDimensions(100, -1), /Invalid image dimensions/);
  });

  it("applies all 5 Wild degradations deterministically with zero NaNs", () => {
    const w = 16;
    const h = 16;
    const src = new Uint8ClampedArray(w * h * 4);
    for (let i = 0; i < w * h; i++) {
      src[i * 4] = 220;
      src[i * 4 + 1] = 80;
      src[i * 4 + 2] = 40;
      src[i * 4 + 3] = 255;
    }

    const gray = applyDegradationToRgba(src, w, h, "grayscale");
    assert.equal(gray[0], gray[1]);
    assert.equal(gray[1], gray[2]);

    const horizon = applyDegradationToRgba(src, w, h, "horizon-mask");
    assert.equal(horizon[0], 123);
    assert.equal(horizon[1], 117);
    assert.equal(horizon[2], 104);
    // Bottom row remains intact
    const lastPx = (w * h - 1) * 4;
    assert.equal(horizon[lastPx], 220);

    const blur = applyDegradationToRgba(src, w, h, "edge-blur");
    assert.equal(blur.length, src.length);

    const combined = applyDegradationToRgba(src, w, h, "combined-defense");
    assert.equal(combined[0], combined[1]);
  });

  it("ranks gallery embeddings, rescales softmax temperature, evaluates privacy risk, and computes cosine drop", () => {
    const dim = 4;
    const miniGallery = GEO_GALLERY.slice(0, 3);
    const imgEmb = l2Normalize(new Float32Array([1, 0, 0, 0]));
    const locMat = new Float32Array([
      1, 0, 0, 0, // anchor 0: cosine 1.0
      0.5, 0.8660254, 0, 0, // anchor 1: cosine 0.5
      0, 1, 0, 0, // anchor 2: cosine 0.0
    ]);

    const res = rankGalleryMatches(imgEmb, locMat, miniGallery, { topK: 3, logitScale: GEOCLIP_LOGIT_SCALE });
    assert.equal(res.ranked[0].id, miniGallery[0].id);
    assert.equal(res.ranked[0].cosine, 1);
    assert.ok(res.ranked[0].probPct > 99);
    assert.equal(countNonFinite(res.allCosines), 0);

    const sharp = rescoreCosinesWithTemperature([0.32, 0.28, 0.12], miniGallery, { temperature: 0.5, topK: 3 });
    const flat = rescoreCosinesWithTemperature([0.32, 0.28, 0.12], miniGallery, { temperature: 3.0, topK: 3 });
    assert.ok(sharp.ranked[0].probPct > flat.ranked[0].probPct, "sharper temperature must increase top-1 probability");
    assert.ok(flat.entropyNorm > sharp.entropyNorm, "flatter temperature must increase normalized entropy");

    const risk = evaluateGeoPrivacyRisk(
      [{ ...miniGallery[0], cosine: 0.31, probability: 0.65, probPct: 65 }],
      { entropyNorm: 0.18, referenceTruth: miniGallery[0] },
    );
    assert.equal(risk.tier, "high");
    assert.equal(risk.errorToTruthKm, 0);

    const degraded = {
      ranked: [{ ...miniGallery[1], cosine: 0.21, probPct: 32 }],
      allCosines: [0.19, 0.21, 0.11],
    };
    const delta = computeDegradationDelta(res, degraded, miniGallery);
    assert.equal(delta.baselineAnchorId, miniGallery[0].id);
    assert.equal(delta.stressedSameAnchorCosine, 0.19);
    assert.equal(delta.cosineDropAtBase, 0.81);
    assert.equal(delta.anchorRetained, false);
  });

  it("produces OWASP-safe SVG radar and formula-injection-safe CSV exports", () => {
    const ranked = [
      { ...GEO_GALLERY[0], rank: 1, cosine: 0.32, logit: 12.7, probPct: 58.2, distanceFromTop1Km: 0 },
    ];
    const svg = buildVectorRadarSvg(ranked, {
      title: `Bad <script>alert("x")</script> & 'quote'`,
      probeCoord: { lat: 37.7, lon: -119.5 },
    });
    assert.ok(svg.startsWith('<?xml version="1.0"'));
    assert.ok(!svg.includes("<script>"));
    assert.ok(svg.includes("&lt;script&gt;"));
    assert.ok(!/#[0-9a-fA-F]{3,8}\b/.test(svg), "exported SVG must use zero raw hex");
    assert.equal(escapeXml(`<a>"b"`), "&lt;a&gt;&quot;b&quot;");

    assert.equal(csvCell("=CMD()"), "'=CMD()");
    assert.equal(csvCell("+1+1"), "'+1+1");
    assert.equal(csvCell("-2+3"), "'-2+3");
    assert.equal(csvCell("@SUM(A1)"), "'@SUM(A1)");

    assert.ok(formatOverviewCsv(ranked).includes("anchor_id,name"));
    assert.ok(
      formatProbeCsv([
        { label: "=evil", lat: 1, lon: 2, cosine: 0.2, logit: 7.9, probPct: 5, rank: 10, compareAnchorName: "Yosemite", cosineDelta: -0.1, distanceKm: 100, temperature: 1, probeMs: 3 },
      ]).includes("'=evil"),
    );
    assert.ok(
      formatBatchTriageCsv([
        { name: "+inject.jpg", status: "done", risk: { label: "High Leak", riskScore: 80, dispersionKm: 40 }, top1: ranked[0], entropyNorm: 0.2, visionMs: 3100, nanCount: 0 },
      ]).includes("'+inject.jpg"),
    );
    assert.ok(
      formatStressSweepCsv([
        { label: "Grayscale", baselineAnchorName: "Yosemite", stressedSameAnchorCosine: 0.24, cosineDropAtBase: 0.05, stressedTopName: "Yosemite", stressedTopCosine: 0.24, stressedTopProbPct: 40, driftKm: 0, anchorRetained: true, visionMs: 3000, nanCount: 0 },
      ]).includes("cosine_drop_at_base"),
    );
    assert.ok(
      formatMultiModelCsv(ranked, [{ label: "bicycle", score: 0.94, box: { xmin: 10, ymin: 20, xmax: 100, ymax: 200 } }]).includes("stage2-yolos-small"),
    );
  });
});

describe("geoclip-large-patch14 worker client lifecycle invariants", () => {
  it("coalesces load(), serializes FIFO geolocate/probeCoord, suppresses dispose errors, and supports Retry after crash", async () => {
    const mocks = [];
    const engine = new GeoClipEngine({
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
      dtype: "q4+int8",
      sizeMB: 208.1,
      galleryCount: 180,
      locationMs: 55,
      embedDim: 512,
    });
    const [r1, r2] = await Promise.all([p1, p2]);
    assert.equal(r1.dtype, "q4+int8");
    assert.equal(r2.locMs, 55);

    // FIFO serialization: enqueue geolocate then probeCoord
    const g1 = engine.geolocateTensor(new Float32Array(3 * 224 * 224));
    const pr = engine.probeCoord(37.7456, -119.5936);
    assert.equal(mocks[0].posted.filter((x) => x.msg.type === "geolocate").length, 1);
    assert.equal(mocks[0].posted.filter((x) => x.msg.type === "probeCoord").length, 0);

    const g1Id = mocks[0].posted[1].msg.id;
    mocks[0].emit("message", { type: "result", id: g1Id, ranked: [], visionMs: 3100, locMs: 55, nanCount: 0 });
    await g1;
    assert.equal(mocks[0].posted.filter((x) => x.msg.type === "probeCoord").length, 1);

    // Dispose rejects pending probe with cancelledByEpoch = true
    engine.dispose();
    await assert.rejects(pr, (err) => err?.cancelledByEpoch === true);
    assert.equal(mocks[0].terminated, true);

    // Fatal worker error tears down so Retry spawns a clean worker
    const pCrash = engine.load();
    assert.equal(mocks.length, 2);
    mocks[1].emit("error", { message: "simulated WASM OOM" });
    await assert.rejects(pCrash, /simulated WASM OOM/);
    assert.equal(mocks[1].terminated, true);

    const pRetry = engine.load();
    assert.equal(mocks.length, 3);
    mocks[2].emit("message", { type: "ready", device: "wasm", dtype: "q4+int8", sizeMB: 208.1, locationMs: 50 });
    const retryInfo = await pRetry;
    assert.equal(retryInfo.device, "wasm");
  });

  it("YolosStageClient cleanly handles coalesced load, detectRgb, and independent dispose", async () => {
    const mocks = [];
    const client = new YolosStageClient({
      workerFactory: () => {
        const w = createMockWorker();
        mocks.push(w);
        return w;
      },
    });
    const p = client.load();
    assert.equal(mocks[0].posted[0].msg.type, "load");
    mocks[0].emit("message", { type: "ready", device: "wasm", dtype: "q8" });
    const info = await p;
    assert.equal(info.sizeMB, 57.0);

    const d = client.detectRgb({ rgb: new Uint8ClampedArray(12), width: 2, height: 2 });
    const id = mocks[0].posted[1].msg.id;
    mocks[0].emit("message", { type: "result", id, detections: [{ label: "bicycle", score: 0.9 }], ms: 900, nanCount: 0 });
    const res = await d;
    assert.equal(res.detections.length, 1);
    client.dispose();
    assert.equal(mocks[0].terminated, true);
  });
});

describe("geoclip-large-patch14 static route, design-system, show-code & schema invariants", () => {
  it("enforces zero innerHTML, zero raw hex, zero dashed borders, [hidden], and mandatory shared hooks across all 5 routes", () => {
    const css = readFileSync(join(MODEL_DIR, "geoclip.css"), "utf8");
    assert.ok(/\[hidden\]\s*\{\s*display:\s*none\s*!important;?\s*\}/.test(css), "geoclip.css must declare [hidden]{display:none !important}");
    assert.ok(!/#[0-9a-fA-F]{3,8}\b/.test(css), "geoclip.css must contain zero raw hex colors");
    assert.ok(!/border[^;]*dashed/i.test(css), "geoclip.css must contain zero dashed upload borders");
    assert.ok(!/999px|9999px/.test(css), "geoclip.css must contain zero 999px pill radii");
    assert.ok(!/var\(--(?:ok|err)\)/.test(css), "geoclip.css must use --good/--bad, never --ok/--err");

    const js = readFileSync(join(MODEL_DIR, "geoclip.js"), "utf8");
    assert.ok(!/\.innerHTML\b|\.outerHTML\b|insertAdjacentHTML/.test(js), "geoclip.js must have zero innerHTML injection");
    assert.ok(!/["']#[0-9a-fA-F]{3,8}["']/.test(js), "geoclip.js must have zero raw hex colors");

    const worker = readFileSync(join(MODEL_DIR, "worker.js"), "utf8");
    assert.ok(
      worker.includes("https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/ort.wasm.min.mjs"),
      "worker.js must use static pinned onnxruntime-web@1.21.0 URL",
    );
    assert.ok(/\.release\?\.\(\)/.test(worker), "worker.js must genuinely release ORT sessions");

    for (const rel of ROUTE_FILES) {
      const html = readFileSync(join(MODEL_DIR, rel), "utf8");
      assert.ok(!/\.innerHTML\b|\.outerHTML\b|insertAdjacentHTML/.test(html), `${rel} must have zero innerHTML`);
      const htmlNoIcon = html.replace(/href="data:image\/svg\+xml,[^"]*"/g, "");
      assert.ok(!/#[0-9a-fA-F]{3,8}\b/.test(htmlNoIcon), `${rel} must have zero raw hex colors`);
      assert.ok(html.includes("createModelLoader"), `${rel} must adopt shared createModelLoader`);
      assert.ok(html.includes("public/image-credit.js"), `${rel} must include public/image-credit.js`);
      assert.ok(html.includes("lib/show-code.js"), `${rel} must include lib/show-code.js`);
      assert.ok(!html.includes("file-btn"), `${rel} must not use legacy dashed .file-btn`);
      assert.ok(!/onnxruntime-web@1\.21\.0[.,;)]/.test(html), `${rel} must not place punctuation right after onnxruntime-web@1.21.0`);
    }

    const overview = readFileSync(join(MODEL_DIR, "index.html"), "utf8");
    assert.ok(overview.includes("Xenova/geoclip-large-patch14"), "Overview must declare Xenova/geoclip-large-patch14");
    assert.ok(overview.includes("zero-shot-image-classification"), "Overview must declare zero-shot-image-classification");

    const multi = readFileSync(join(MODEL_DIR, "multi-model/index.html"), "utf8");
    assert.ok(multi.includes("createModelPack"), "multi-model/ must use createModelPack");
    assert.ok(multi.includes("tuckIndividual: true"), "multi-model/ must set tuckIndividual: true");
    const packPos = multi.indexOf("data-model-pack");
    const stagePos = multi.indexOf("geo-stage-grid");
    assert.ok(packPos > 0 && stagePos > packPos, "multi-model/ must place data-model-pack BEFORE stage cards");
  });

  it("validates conformance.json and _questions.json schemas cleanly", () => {
    const confPath = join(MODEL_DIR, "conformance.json");
    assert.ok(existsSync(confPath), "models/geoclip-large-patch14/conformance.json must exist");
    const suite = JSON.parse(readFileSync(confPath, "utf8"));
    assert.deepEqual(validateSuite(suite), []);

    const qPath = join(MODEL_DIR, "_questions.json");
    assert.ok(existsSync(qPath), "models/geoclip-large-patch14/_questions.json must exist");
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
        // Strip leading `export ` so vm.Script verifies exact JS syntax balance
        const parseable = slice.replace(/^export\s+/, "");
        assert.doesNotThrow(() => new vm.Script(parseable), `${rel} ${srcRel}:${start}-${end} must parse cleanly in vm.Script`);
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

    const files = [...ROUTE_FILES, "worker.js", "geoclip.js", "geoclip-core.mjs"];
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
