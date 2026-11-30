import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, it } from "node:test";
import { fileURLToPath } from "node:url";

import {
  buildDefaultStripsForSheet,
  CACHE_NAME,
  classifyCharScript,
  COMBINED_MULTI_SIZE_MB,
  computeCer,
  computeLineResizeLayout,
  csvCell,
  DEFAULT_CONFIDENCE,
  DEFAULT_X_OVERLAP,
  formatCharactersCsv,
  formatMultiModelCsv,
  formatSrtTimestamp,
  formatStressAuditCsv,
  formatStripBatchCsv,
  formatStripsAsSrt,
  INPUT_HEIGHT,
  INPUT_WIDTH,
  LICENSE,
  MAX_DETECTIONS,
  MODEL_BYTES,
  MODEL_EXACT_MB,
  MODEL_FILE,
  MODEL_ID,
  MODEL_SIZE_MB,
  MODEL_URL,
  MULTI_LINE_SHEETS,
  OPUS_HF_ID,
  OPUS_LOADED_ID,
  OPUS_SIZE_MB,
  ORT_VERSION,
  postprocessMeikiDetections,
  rgbaToMeikiFloat32CHW,
  safeDecodeCodePoint,
  TYPOGRAPHY_PLATES,
  validateImageDimensions,
} from "../models/meiki-txt-recognition-v0/meiki-core.mjs";
import { MeikiOcrEngine, OpusJaStageClient } from "../models/meiki-txt-recognition-v0/meiki.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const REPO_ROOT = fileURLToPath(new URL("..", import.meta.url));
const MODEL_DIR = join(REPO_ROOT, "models", "meiki-txt-recognition-v0");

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

describe("meiki-txt-recognition-v0 pure core math, preprocessing & decoding", () => {
  it("exposes verified rtr46/meiki.txt.recognition.v0 contract metadata", () => {
    assert.equal(MODEL_ID, "rtr46/meiki.txt.recognition.v0");
    assert.equal(MODEL_FILE, "meiki.text.rec.v0.960x32.onnx");
    assert.equal(
      MODEL_URL,
      "https://huggingface.co/rtr46/meiki.txt.recognition.v0/resolve/main/meiki.text.rec.v0.960x32.onnx",
    );
    assert.equal(CACHE_NAME, "meiki-ocr-onnx-cache");
    assert.equal(MODEL_BYTES, 18593254);
    assert.equal(MODEL_SIZE_MB, 18.6);
    assert.equal(MODEL_EXACT_MB, 18.59);
    assert.equal(LICENSE, "lgpl-3.0");
    assert.equal(ORT_VERSION, "1.21.0");
    assert.equal(INPUT_WIDTH, 960);
    assert.equal(INPUT_HEIGHT, 32);
    assert.equal(MAX_DETECTIONS, 48);
    assert.equal(DEFAULT_CONFIDENCE, 0.1);
    assert.equal(DEFAULT_X_OVERLAP, 0.3);
    assert.equal(OPUS_HF_ID, "Helsinki-NLP/opus-mt-ja-en");
    assert.equal(OPUS_LOADED_ID, "Xenova/opus-mt-ja-en");
    assert.equal(OPUS_SIZE_MB, 108.7);
    assert.equal(COMBINED_MULTI_SIZE_MB, 127.3);
    assert.ok(TYPOGRAPHY_PLATES.length >= 4);
    assert.ok(MULTI_LINE_SHEETS.length >= 3);
  });

  it("computes aspect-preserving 960x32 resize layouts and rejects invalid dimensions", () => {
    // 640x64 -> scale to height 32 => width 320, padRight 640, padBottom 0
    const normal = computeLineResizeLayout(640, 64);
    assert.equal(normal.effectiveW, 320);
    assert.equal(normal.effectiveH, 32);
    assert.equal(normal.padRight, 640);
    assert.equal(normal.padBottom, 0);
    assert.equal(normal.clippedByWidth, false);

    // Ultra-wide 1920x32 -> capped at width 960 => height 16, padBottom 16
    const wide = computeLineResizeLayout(1920, 32);
    assert.equal(wide.effectiveW, 960);
    assert.equal(wide.effectiveH, 16);
    assert.equal(wide.padRight, 0);
    assert.equal(wide.padBottom, 16);
    assert.equal(wide.clippedByWidth, true);

    assert.throws(() => validateImageDimensions(0, 32), /Invalid image dimensions/);
    assert.throws(() => validateImageDimensions(100, -1), /Invalid image dimensions/);
  });

  it("packs RGBA pixels into [0,1] CHW float32 for both RGB and BGR channel orders", () => {
    // 2x1 pixels: red (255, 0, 51, 255) and green (0, 255, 0, 255)
    const rgba = new Uint8ClampedArray([255, 0, 51, 255, 0, 255, 0, 255]);
    const rgb = rgbaToMeikiFloat32CHW(rgba, 2, 1, "rgb");
    assert.equal(rgb.length, 6);
    assert.ok(Math.abs(rgb[0] - 1.0) < 1e-6); // pixel 0 R
    assert.ok(Math.abs(rgb[1] - 0.0) < 1e-6); // pixel 1 R
    assert.ok(Math.abs(rgb[2] - 0.0) < 1e-6); // pixel 0 G
    assert.ok(Math.abs(rgb[3] - 1.0) < 1e-6); // pixel 1 G
    assert.ok(Math.abs(rgb[4] - 51 / 255) < 1e-6); // pixel 0 B

    const bgr = rgbaToMeikiFloat32CHW(rgba, 2, 1, "bgr");
    assert.ok(Math.abs(bgr[0] - 51 / 255) < 1e-6); // pixel 0 B in C0
    assert.ok(Math.abs(bgr[4] - 1.0) < 1e-6); // pixel 0 R in C2
  });

  it("safely decodes Unicode codepoints, classifies Japanese scripts, and rejects invalid surrogates", () => {
    const east = safeDecodeCodePoint(0x6771n); // 東
    assert.equal(east.valid, true);
    assert.equal(east.char, "東");
    assert.equal(east.hex, "U+6771");
    assert.equal(classifyCharScript("東"), "kanji");
    assert.equal(classifyCharScript("よ"), "hiragana");
    assert.equal(classifyCharScript("ラ"), "katakana");
    assert.equal(classifyCharScript("A"), "ascii");
    assert.equal(classifyCharScript("。"), "punct");

    assert.equal(safeDecodeCodePoint(0).valid, false);
    assert.equal(safeDecodeCodePoint(0xd800).valid, false);
    assert.equal(safeDecodeCodePoint(0x200000).valid, false);
  });

  it("applies exact horizontal x-overlap NMS (>0.3), confidence cutoff, and left-to-right sorting", () => {
    // 4 raw slots:
    //  slot 0: '京' (0x4EAC) at x=[40, 70], score=0.95
    //  slot 1: '東' (0x6771) at x=[10, 40], score=0.92
    //  slot 2: duplicate '京' (0x4EAC) at x=[45, 72], score=0.70 (overlap 25/27 = 0.926 > 0.3 => suppressed)
    //  slot 3: noise 'X' (0x58) at x=[80, 100], score=0.05 (< 0.1 cutoff => filtered)
    const charCodes = new Int32Array([0x4eac, 0x6771, 0x4eac, 0x58]);
    const boxes = new Float32Array([
      40,
      2,
      70,
      30,
      10,
      2,
      40,
      30,
      45,
      2,
      72,
      30,
      80,
      2,
      100,
      30,
    ]);
    const scores = new Float32Array([0.95, 0.92, 0.7, 0.05]);

    const res = postprocessMeikiDetections({
      charCodes,
      boxes,
      scores,
      origW: 960,
      origH: 44,
      effectiveW: 960,
      effectiveH: 32,
      confidenceThreshold: 0.1,
      xOverlapThreshold: 0.3,
    });

    assert.equal(res.text, "東京");
    assert.equal(res.accepted.length, 2);
    assert.equal(res.suppressedByNms.length, 1);
    assert.equal(res.suppressedByNms[0].slotIndex, 2);
    assert.equal(res.suppressedByNms[0].suppressedBySlot, 0);
    assert.equal(res.filteredBelowConf, 1);
    assert.equal(res.nanCount, 0);

    // Disabling NMS (xOverlapThreshold: 1.0) lets the duplicate proposal through
    const noNms = postprocessMeikiDetections({
      charCodes,
      boxes,
      scores,
      origW: 960,
      origH: 44,
      effectiveW: 960,
      effectiveH: 32,
      confidenceThreshold: 0.1,
      xOverlapThreshold: 1.0,
    });
    assert.equal(noNms.text, "東京京");
    assert.equal(noNms.suppressedByNms.length, 0);

    // Detections lying strictly inside right-side black padding (rx >= effectiveW) are filtered out
    const padOnly = postprocessMeikiDetections({
      charCodes: new Int32Array([0x6771, 0x30d1]),
      boxes: new Float32Array([10, 2, 40, 30, 500, 2, 530, 30]),
      scores: new Float32Array([0.95, 0.25]),
      origW: 320,
      origH: 38,
      effectiveW: 270,
      effectiveH: 32,
      confidenceThreshold: 0.1,
      xOverlapThreshold: 0.3,
    });
    assert.equal(padOnly.text, "東");
    assert.equal(padOnly.accepted.length, 1);
  });

  it("computes exact Levenshtein CER, alignment ops, SRT cues, and OWASP formula-safe CSV exports", () => {
    const exact = computeCer("東京駅", "東京駅");
    assert.equal(exact.edits, 0);
    assert.equal(exact.cerPct, 0);
    assert.equal(exact.accuracyPct, 100);

    const diff = computeCer("東京駅へようこそ", "東京駅よこそ");
    assert.equal(diff.edits, 2); // 2 deletions ('へ', 'う')
    assert.equal(diff.deletions, 2);
    assert.equal(diff.cerPct, 25);
    assert.equal(diff.accuracyPct, 75);

    assert.equal(formatSrtTimestamp(0), "00:00:00,000");
    assert.equal(formatSrtTimestamp(65.25), "00:01:05,250");

    const strips = buildDefaultStripsForSheet(MULTI_LINE_SHEETS[0]);
    assert.equal(strips.length, 5);
    strips[0].text = "テスト行1";
    strips[1].text = "テスト行2";
    const srt = formatStripsAsSrt(strips);
    assert.ok(srt.includes("1\n00:00:00,000 --> 00:00:03,000\nテスト行1"));
    assert.ok(srt.includes("2\n00:00:03,000 --> 00:00:06,000\nテスト行2"));

    // OWASP CSV formula injection neutralization
    assert.equal(csvCell("=CMD()"), "'=CMD()");
    assert.equal(csvCell("+1+2"), "'+1+2");
    assert.equal(csvCell("-2+3"), "'-2+3");
    assert.equal(csvCell("@SUM(A1)"), "'@SUM(A1)");

    assert.ok(
      formatCharactersCsv([{
        char: "=A",
        hex: "U+003D",
        script: "ascii",
        score: 0.9,
        bbox: [0, 0, 10, 10],
        recBox: [0, 0, 10, 10],
      }]).includes("'=A"),
    );
    assert.ok(formatStripBatchCsv(strips).includes("strip_index,label"));
    assert.ok(
      formatStressAuditCsv([{
        label: "Blur",
        channelOrder: "rgb",
        blurPx: 2,
        fontPx: 22,
        targetChars: 18,
        detectedChars: 15,
        capHit: false,
        cerPct: 16.7,
        accuracyPct: 83.3,
        meanConf: 0.72,
        inferMs: 64,
        text: "test",
      }]).includes("channel_order,blur_px"),
    );
    assert.ok(
      formatMultiModelCsv([{
        source: "station",
        ocrChars: 8,
        ocrMeanConf: 0.9,
        ocrMs: 62,
        beams: 1,
        translationMs: 120,
        japanese: "東京駅",
        english: "Tokyo Station",
      }]).includes("english_translation"),
    );
  });
});

describe("meiki-txt-recognition-v0 worker client lifecycle invariants", () => {
  it("coalesces load(), serializes FIFO recognize jobs, suppresses dispose errors, and supports Retry", async () => {
    const mocks = [];
    const engine = new MeikiOcrEngine({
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
      sizeMB: 18.6,
      inputNames: ["images", "orig_target_sizes"],
      outputNames: ["labels", "boxes", "scores"],
    });
    const [r1, r2] = await Promise.all([p1, p2]);
    assert.equal(r1.dtype, "fp32");
    assert.equal(r2.sizeMB, 18.6);

    // FIFO serialization: enqueue two recognize requests; only 1 posted until first resolves
    const j1 = engine.recognizePrepared({ rgba: new Uint8ClampedArray(32), width: 4, height: 2 });
    const j2 = engine.recognizePrepared({ rgba: new Uint8ClampedArray(32), width: 4, height: 2 });
    assert.equal(mocks[0].posted.filter((x) => x.msg.type === "recognize").length, 1);

    const firstId = mocks[0].posted[1].msg.id;
    mocks[0].emit("message", {
      type: "result",
      id: firstId,
      parsed: { text: "東京", accepted: [] },
      inferMs: 62,
    });
    const res1 = await j1;
    assert.equal(res1.parsed.text, "東京");
    assert.equal(mocks[0].posted.filter((x) => x.msg.type === "recognize").length, 2);

    // Dispose rejects pending job with cancelledByEpoch = true
    engine.dispose();
    await assert.rejects(j2, (err) => err?.cancelledByEpoch === true);
    assert.equal(mocks[0].terminated, true);

    // Fatal worker error tears down worker so Retry spawns a clean new worker
    const pCrash = engine.load();
    assert.equal(mocks.length, 2);
    mocks[1].emit("error", { message: "simulated WASM crash" });
    await assert.rejects(pCrash, /simulated WASM crash/);
    assert.equal(mocks[1].terminated, true);

    const pRetry = engine.load();
    assert.equal(mocks.length, 3);
    mocks[2].emit("message", { type: "ready", device: "wasm", dtype: "fp32", sizeMB: 18.6 });
    const retryInfo = await pRetry;
    assert.equal(retryInfo.device, "wasm");
  });

  it("OpusJaStageClient cleanly handles coalesced load, streaming translate, and dispose", async () => {
    const mocks = [];
    const client = new OpusJaStageClient({
      workerFactory: () => {
        const w = createMockWorker();
        mocks.push(w);
        return w;
      },
    });
    const p = client.load();
    assert.equal(mocks[0].posted[0].msg.type, "load");
    mocks[0].emit("message", { type: "ready", device: "wasm" });
    const info = await p;
    assert.equal(info.sizeMB, OPUS_SIZE_MB);

    const streamed = [];
    const t = client.translate(
      { text: "東京駅へようこそ", numBeams: 1 },
      { onStream: (s) => streamed.push(s) },
    );
    const reqId = mocks[0].posted[1].msg.id;
    mocks[0].emit("message", { type: "stream", id: reqId, text: "Welcome to" });
    mocks[0].emit("message", {
      type: "result",
      id: reqId,
      translation: "Welcome to Tokyo Station",
      ms: 112,
      inTokens: 7,
      outTokens: 5,
    });
    const out = await t;
    assert.deepEqual(streamed, ["Welcome to"]);
    assert.equal(out.translation, "Welcome to Tokyo Station");

    client.dispose();
    assert.equal(mocks[0].terminated, true);
  });
});

describe("meiki-txt-recognition-v0 static route, design-system, pin, and conformance invariants", () => {
  it("enforces zero innerHTML, zero raw hex, zero 999px, static ORT pin, and createModelPack across all 5 routes", () => {
    const css = readFileSync(join(MODEL_DIR, "meiki.css"), "utf8");
    assert.ok(
      /\[hidden\]\s*\{\s*display:\s*none\s*!important;?\s*\}/.test(css),
      "meiki.css must declare [hidden]{display:none !important}",
    );
    assert.ok(!/#[0-9a-fA-F]{3,8}\b/.test(css), "meiki.css must contain zero raw hex colors");
    assert.ok(!/999px/.test(css), "meiki.css must contain zero 999px pill radii");
    assert.ok(!/border[^;]*dashed/i.test(css), "meiki.css must contain zero dashed upload borders");

    const js = readFileSync(join(MODEL_DIR, "meiki.js"), "utf8");
    assert.ok(
      !/\.innerHTML\b|\.outerHTML\b|insertAdjacentHTML/.test(js),
      "meiki.js must have zero innerHTML injection",
    );
    assert.ok(!/["']#[0-9a-fA-F]{3,8}["']/.test(js), "meiki.js must have zero raw hex colors");

    const core = readFileSync(join(MODEL_DIR, "meiki-core.mjs"), "utf8");
    assert.ok(
      !/["']#[0-9a-fA-F]{3,8}["']/.test(core),
      "meiki-core.mjs must have zero raw hex colors",
    );

    const worker = readFileSync(join(MODEL_DIR, "worker.js"), "utf8");
    assert.ok(
      worker.includes(
        'const ORT_URL = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/ort.wasm.min.mjs";',
      ),
      "worker.js must use static literal onnxruntime-web 1.21.0 ORT_URL",
    );
    assert.ok(
      worker.includes(
        'const ORT_WASM = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/";',
      ),
      "worker.js must use static literal onnxruntime-web 1.21.0 ORT_WASM",
    );
    const ortUrlLine = worker.match(/const ORT_URL[^\n]+/)?.[0] || "";
    const ortWasmLine = worker.match(/const ORT_WASM[^\n]+/)?.[0] || "";
    assert.ok(
      !/`|\$\{/.test(ortUrlLine) && !/`|\$\{/.test(ortWasmLine),
      "worker.js must never use template-interpolated ORT CDN URLs",
    );
    assert.ok(/\.release\?\.\(\)/.test(worker), "worker.js must genuinely release ORT session");

    for (const rel of ROUTE_FILES) {
      const html = readFileSync(join(MODEL_DIR, rel), "utf8");
      assert.ok(
        !/\.innerHTML\b|\.outerHTML\b|insertAdjacentHTML/.test(html),
        `${rel} must have zero innerHTML`,
      );
      const htmlNoIcon = html.replace(/href="data:image\/svg\+xml,[^"]*"/g, "");
      assert.ok(!/#[0-9a-fA-F]{3,8}\b/.test(htmlNoIcon), `${rel} must have zero raw hex colors`);
      assert.ok(!/999px/.test(html), `${rel} must have zero 999px radii`);
      assert.ok(html.includes("createModelLoader"), `${rel} must adopt shared createModelLoader`);
      assert.ok(html.includes("lib/show-code.js"), `${rel} must include lib/show-code.js`);
      assert.ok(!html.includes("file-btn"), `${rel} must not use legacy dashed .file-btn`);
      assert.ok(
        !html.includes("japanese-to-english"),
        `${rel} must not reference unbuilt japanese-to-english`,
      );
      assert.ok(
        !/@1\.21\.0[:.,)]|@3\.7\.5[:.,)]/.test(html),
        `${rel} must not have trailing punctuation on @version tokens`,
      );
    }

    const multi = readFileSync(join(MODEL_DIR, "multi-model/index.html"), "utf8");
    assert.ok(multi.includes("createModelPack"), "multi-model/ must use createModelPack");
    assert.ok(multi.includes("tuckIndividual: true"), "multi-model/ must set tuckIndividual: true");
    assert.ok(
      multi.includes("Xenova/opus-mt-ja-en"),
      "multi-model/ must chain built Xenova/opus-mt-ja-en",
    );
    const packPos = multi.indexOf("data-model-pack");
    const stagePos = multi.indexOf("mk-stage-grid");
    assert.ok(
      packPos > 0 && stagePos > packPos,
      "multi-model/ must place data-model-pack BEFORE stage cards",
    );

    // Mirror scripts/check-portfolio-acceptance.mjs NON_LITERAL_STAGE_PATTERNS across all source files
    const nonLiteralPatterns = [
      /\bpipeline\s*\(\s*["'`][^"'`]*["'`]\s*,\s*(?!["'`)\s])/g,
      /(?<![\w$-])modelId\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
      /(?<![\w$-])model\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
      /\bfrom_?pretrained\s*\(\s*(?!["'`)\s])/gi,
    ];
    for (const rel of [...ROUTE_FILES, "worker.js", "meiki-core.mjs", "meiki.js"]) {
      const src = readFileSync(join(MODEL_DIR, rel), "utf8");
      const scan = rel.endsWith(".html")
        ? [...src.matchAll(/<script\b[^>]*>([\s\S]*?)<\/script>/gi)].map((m) => m[1]).join("\n")
        : src;
      for (const re of nonLiteralPatterns) {
        re.lastIndex = 0;
        const m = re.exec(scan);
        assert.equal(
          m,
          null,
          `${rel} must have zero NON_LITERAL_STAGE_PATTERNS hits (found: ${m?.[0]})`,
        );
      }
    }
  });

  it("validates conformance.json and _questions.json schemas cleanly", () => {
    const confPath = join(MODEL_DIR, "conformance.json");
    assert.ok(existsSync(confPath), "models/meiki-txt-recognition-v0/conformance.json must exist");
    const suite = JSON.parse(readFileSync(confPath, "utf8"));
    assert.deepEqual(validateSuite(suite), []);

    const qPath = join(MODEL_DIR, "_questions.json");
    assert.ok(existsSync(qPath), "models/meiki-txt-recognition-v0/_questions.json must exist");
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
        assert.ok(
          start >= 1 && end <= lines.length && end > start,
          `${rel} invalid range ${start}-${end}`,
        );
        const slice = lines.slice(start - 1, end).join("\n");
        const opens = (slice.match(/\{/g) || []).length;
        const closes = (slice.match(/\}/g) || []).length;
        assert.equal(
          opens,
          closes,
          `${rel} ${srcRel}:${start}-${end} has unbalanced braces (${opens} vs ${closes})`,
        );
        assert.equal(
          lines[end - 1].trim(),
          "}",
          `${rel} ${srcRel}:${start}-${end} must end on exact closing brace`,
        );
        checked += 1;
      }
    }
    assert.equal(checked, 6, "expected 6 show-code blocks across all 5 routes");
  });
});
