import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  analyzeChineseText,
  BASICS_PRESETS,
  COMBINED_MULTI_MB,
  computeTranslationMetrics,
  computeWordDiff,
  DECODER_BYTES,
  ENCODER_BYTES,
  escapeCsvCell,
  formatBatchCsv,
  formatOcrTranslationCsv,
  formatOcrTranslationJson,
  formatSrt,
  formatTranslationJson,
  IDIOM_CASES,
  LICENSE_NAME,
  MODEL_MAX_LENGTH,
  MODEL_REPO,
  MODEL_SIZE_MB,
  MODEL_TOTAL_BYTES,
  MODEL_VOCAB_SIZE,
  OCR_TRANSLATE_PRESETS,
  OVERVIEW_PRESETS,
  PARAGRAPH_STRESS_CASES,
  parseCsv,
  parseSrt,
  PP_OCR_DET_REPO,
  PP_OCR_REC_REPO,
  PP_OCR_SIZE_MB,
  PRACTICAL_CSV_SAMPLE,
  PRACTICAL_SRT_SAMPLE,
  splitChineseSentences,
  UPSTREAM_REPO,
} from "../models/opus-mt-zh-en/opus-zh-core.mjs";
import { OpusZhEngine, PpOcrStageClient } from "../models/opus-mt-zh-en/opus-zh.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");

test("metadata constants, script analysis, Chinese sentence segmentation, metrics, and word diff", () => {
  assert.equal(UPSTREAM_REPO, "Helsinki-NLP/opus-mt-zh-en");
  assert.equal(MODEL_REPO, "Xenova/opus-mt-zh-en");
  assert.equal(LICENSE_NAME, "CC-BY-4.0");
  assert.equal(MODEL_TOTAL_BYTES, ENCODER_BYTES + DECODER_BYTES);
  assert.equal(MODEL_TOTAL_BYTES, 113112546);
  assert.equal(MODEL_SIZE_MB, 113.11);
  assert.equal(MODEL_VOCAB_SIZE, 65001);
  assert.equal(MODEL_MAX_LENGTH, 512);
  assert.equal(PP_OCR_DET_REPO, "PaddlePaddle/PP-OCRv5_mobile_det_onnx");
  assert.equal(PP_OCR_REC_REPO, "PaddlePaddle/PP-OCRv5_mobile_rec_onnx");
  assert.equal(PP_OCR_SIZE_MB, 21.5);
  assert.equal(COMBINED_MULTI_MB, 134.6);

  // Script analysis
  const simp = analyzeChineseText("人工智能模型现在可以直接在浏览器中运行。");
  assert.ok(simp.hanCount >= 18);
  assert.match(simp.scriptHint, /Simplified/);

  const trad = analyzeChineseText("學習電腦網絡軟體與瀏覽器翻譯模型。");
  assert.ok(trad.tradHits > trad.simpHits);
  assert.match(trad.scriptHint, /Traditional/);

  const mixed = analyzeChineseText("浏览器通过 WebAssembly 运行 ONNX q8 模型。");
  assert.ok(mixed.hanCount > 0 && mixed.latinCount > 10);
  assert.match(mixed.scriptHint, /Latin/);

  // Sentence segmentation: preserves closing quotes & splits paragraphs
  const segs = splitChineseSentences("她说：「人工智能模型在浏览器中运行。」这真是太棒了！\n第二段测试？", { maxChars: 220 });
  assert.equal(segs.length, 3);
  assert.equal(segs[0], "她说：「人工智能模型在浏览器中运行。」");
  assert.equal(segs[1], "这真是太棒了！");
  assert.equal(segs[2], "第二段测试？");

  // Long sentence clause splitting under maxChars
  const longClause = "第一部分内容非常详细，第二部分包含更多技术说明，第三部分介绍性能测试，第四部分总结本地隐私优势。";
  const subSegs = splitChineseSentences(longClause, { maxChars: 40 });
  assert.ok(subSegs.length >= 2);
  for (const s of subSegs) {
    assert.ok([...s].length <= 40, `Segment exceeded maxChars: ${s}`);
  }

  // Translation metrics
  const m = computeTranslationMetrics({
    source: "人工智能模型现在可以直接在浏览器中运行。",
    translation: "The AI model can now run directly in the browser.",
    inTokens: 15,
    outTokens: 12,
    ms: 150,
  });
  assert.equal(m.enWords, 10);
  assert.equal(m.tokensPerSec, 80);
  assert.equal(m.tokenRatio, 0.8);

  // Word diff
  const diffSame = computeWordDiff("Hello browser world.", "Hello browser world.");
  assert.equal(diffSame.identical, true);
  assert.equal(diffSame.overlapRatio, 1);

  const diffChanged = computeWordDiff("The AI model runs locally.", "The artificial intelligence model runs locally.");
  assert.equal(diffChanged.identical, false);
  assert.ok(diffChanged.aTokens.some((t) => t.kind === "changed" && t.text === "AI"));
  assert.ok(diffChanged.bTokens.some((t) => t.kind === "changed" && t.text === "artificial"));
});

test("SRT parser/formatter, CSV parser, OWASP formula-safe escaping, and JSON/CSV exporters", () => {
  const cues = parseSrt(PRACTICAL_SRT_SAMPLE);
  assert.equal(cues.length, 6);
  assert.equal(cues[0].index, "1");
  assert.equal(cues[0].timingLine, "00:00:01,200 --> 00:00:04,400");
  assert.match(cues[0].sourceText, /人工智能/);

  const translatedCues = cues.map((c, idx) => ({
    ...c,
    translation: `Translated line ${idx + 1}.`,
    inTokens: 12,
    outTokens: 6,
    ms: 140,
  }));

  const srtEn = formatSrt(translatedCues, { bilingual: false });
  assert.match(srtEn, /1\n00:00:01,200 --> 00:00:04,400\nTranslated line 1\./);
  assert.doesNotMatch(srtEn, /人工智能/);

  const srtBi = formatSrt(translatedCues, { bilingual: true });
  assert.match(srtBi, /Translated line 1\.\n欢迎收看/);

  assert.throws(() => parseSrt(""), /empty/i);
  assert.throws(() => parseSrt("not a subtitle"), /No valid SRT cues/i);

  // CSV parser
  const parsedCsv = parseCsv(PRACTICAL_CSV_SAMPLE);
  assert.equal(parsedCsv.headers.length, 4);
  assert.equal(parsedCsv.rows.length, 6);
  assert.equal(parsedCsv.defaultTextCol, "zh_title");

  // OWASP formula-injection defense
  assert.equal(escapeCsvCell("=SUM(A1:A5)"), "'=SUM(A1:A5)");
  assert.equal(escapeCsvCell("+1+1"), "'+1+1");
  assert.equal(escapeCsvCell("-cmd|' /C calc'!A0"), "'-cmd|' /C calc'!A0");
  assert.equal(escapeCsvCell('@HYPERLINK("http://x")'), "\"'@HYPERLINK(\"\"http://x\"\")\"");
  assert.equal(escapeCsvCell("  =cmd"), "'  =cmd");
  assert.equal(escapeCsvCell("\t=1+1"), "'\t=1+1");
  assert.equal(escapeCsvCell('quoted, "cell"'), '"quoted, ""cell"""');

  const csvOut = formatBatchCsv(
    "csv",
    [{ row: { sku: "=EVIL", zh_title: "测试" }, translation: "+BAD", inTokens: 4, outTokens: 3, ms: 99 }],
    ["sku", "zh_title"],
  );
  const csvLines = csvOut.trim().split("\r\n");
  assert.equal(csvLines.length, 2);
  assert.match(csvLines[1], /'=EVIL/);
  assert.match(csvLines[1], /'\+BAD/);

  const jsonOut = JSON.parse(
    formatTranslationJson({
      route: "models/opus-mt-zh-en/practical/",
      mode: "srt",
      items: translatedCues,
      stats: { completed: 6 },
      numBeams: 1,
      maxNewTokens: 192,
    }),
  );
  assert.equal(jsonOut.upstreamModel, UPSTREAM_REPO);
  assert.equal(jsonOut.onnxRepo, MODEL_REPO);
  assert.equal(jsonOut.license, "CC-BY-4.0");

  // Multi-model OCR + Translation CSV & JSON exports
  const ocrItems = [
    {
      ocrText: "=北京南站",
      recScore: 0.98,
      detScore: 0.91,
      box: { x0: 10, y0: 20, x1: 300, y1: 60 },
      translation: "@Beijing South Station",
      inTokens: 6,
      outTokens: 5,
      mtMs: 112,
    },
  ];
  const ocrCsv = formatOcrTranslationCsv(ocrItems);
  assert.match(ocrCsv, /'=北京南站/);
  assert.match(ocrCsv, /'@Beijing South Station/);

  const ocrJson = JSON.parse(
    formatOcrTranslationJson({
      presetLabel: "Chinese Metro Station Sign",
      ocrStats: { totalMs: 240, lineCount: 1 },
      mtStats: { totalMs: 112, nanCount: 0 },
      numBeams: 1,
      items: ocrItems,
    }),
  );
  assert.equal(ocrJson.stage1Ocr.detectorRepo, PP_OCR_DET_REPO);
  assert.equal(ocrJson.stage2Translation.onnxRepo, MODEL_REPO);
  assert.equal(ocrJson.stage2Translation.license, "CC-BY-4.0");

  // Presets & verified asset existence
  assert.equal(OVERVIEW_PRESETS.length, 5);
  assert.equal(BASICS_PRESETS.length, 4);
  assert.equal(IDIOM_CASES.length, 6);
  assert.equal(PARAGRAPH_STRESS_CASES.length, 2);
  assert.equal(OCR_TRANSLATE_PRESETS.length, 4);
  const photoPreset = OCR_TRANSLATE_PRESETS.find((p) => p.kind === "image");
  assert.ok(photoPreset);
  const assetRel = photoPreset.src.replace(/^\/web-ai-showcase\//, "");
  assert.equal(fs.existsSync(path.join(ROOT, assetRel)), true, `Missing verified asset: ${assetRel}`);
});

test("OpusZhEngine enforces coalesced load(), FIFO serialization, error/Retry teardown, cancelBatch, and dispose(isDisposed)", async () => {
  const workers = [];
  class FakeWorker {
    constructor(url) {
      this.url = url;
      this.listeners = new Map();
      this.posted = [];
      this.terminated = false;
      workers.push(this);
    }
    addEventListener(ev, fn) {
      this.listeners.set(ev, fn);
    }
    emit(ev, payload) {
      this.listeners.get(ev)?.(payload);
    }
    postMessage(msg) {
      this.posted.push(msg);
    }
    terminate() {
      this.terminated = true;
    }
  }

  const engine = new OpusZhEngine({ workerFactory: (url) => new FakeWorker(url) });

  // 1) Coalesced load
  const l1 = engine.load();
  const l2 = engine.load();
  assert.equal(workers.length, 1);
  assert.equal(workers[0].posted.filter((m) => m.type === "load").length, 1);

  // 2) Load-phase error tears down worker
  workers[0].emit("message", { data: { type: "error", message: "HTTP 503 HF Hub" } });
  await assert.rejects(l1, /HTTP 503/);
  await assert.rejects(l2, /HTTP 503/);
  assert.equal(workers[0].terminated, true);
  assert.equal(engine.worker, null);

  // 3) error & messageerror tear down worker
  const l3 = engine.load();
  workers[1].emit("error", { message: "WASM trap" });
  await assert.rejects(l3, /WASM trap/);
  assert.equal(workers[1].terminated, true);

  const l4 = engine.load();
  workers[2].emit("messageerror", {});
  await assert.rejects(l4, /deserialization failed/i);
  assert.equal(workers[2].terminated, true);

  // 4) Retry spawns fresh worker and resolves ready
  const l5 = engine.load();
  assert.equal(workers.length, 4);
  workers[3].emit("message", { data: { type: "ready", device: "wasm", vocabSize: 65001 } });
  await l5;
  assert.equal(engine.ready, true);

  // 5) Strict FIFO serialization + stream + stale-ID ignore
  const streamed = [];
  const t1 = engine.translate({ text: "测试一" }, { onStream: (s) => streamed.push(s) });
  const t2 = engine.translate({ text: "测试二" });
  const runs = () => workers[3].posted.filter((m) => m.type === "translate");
  assert.equal(runs().length, 1);

  const firstId = runs()[0].id;
  workers[3].emit("message", { data: { type: "stream", id: firstId, text: "Test" } });
  assert.deepEqual(streamed, ["Test"]);

  // Stale ID ignored
  workers[3].emit("message", { data: { type: "result", id: 99999, translation: "stale" } });
  assert.equal(runs().length, 1);

  workers[3].emit("message", { data: { type: "result", id: firstId, translation: "Test 1." } });
  assert.equal((await t1).translation, "Test 1.");
  assert.equal(runs().length, 2);

  workers[3].emit("message", { data: { type: "result", id: runs()[1].id, translation: "Test 2." } });
  assert.equal((await t2).translation, "Test 2.");

  // 6) Batch + cancelBatch + dispose(isDisposed = true)
  const b1 = engine.translateBatch({ items: ["一", "二"] });
  const b2 = engine.translateBatch({ items: ["三"] });
  engine.cancelBatch(b2.jobId);
  assert.equal((await b2.promise).cancelled, true);

  engine.cancelBatch(b1.jobId);
  assert.ok(workers[3].posted.some((m) => m.type === "cancel" && m.id === b1.jobId));

  engine.dispose("Released mid-batch");
  await assert.rejects(b1.promise, (err) => err.isDisposed === true && /Released mid-batch/.test(err.message));
  assert.equal(workers[3].terminated, true);
  assert.equal(engine.worker, null);
  assert.equal(engine.ready, false);
});

test("PpOcrStageClient reuses pp-ocrv5-mobile/worker.js with coalesced load, FIFO queue, bitmap cleanup, and dispose(isDisposed)", async () => {
  const workers = [];
  class FakeWorker {
    constructor(url) {
      this.url = url;
      this.listeners = new Map();
      this.posted = [];
      this.terminated = false;
      workers.push(this);
    }
    addEventListener(ev, fn) {
      this.listeners.set(ev, fn);
    }
    emit(ev, payload) {
      this.listeners.get(ev)?.(payload);
    }
    postMessage(msg, transfer) {
      this.posted.push({ msg, transfer });
    }
    terminate() {
      this.terminated = true;
    }
  }

  const client = new PpOcrStageClient({ workerFactory: (url) => new FakeWorker(url) });
  const l1 = client.load();
  const l2 = client.load();
  assert.equal(workers.length, 1);
  assert.match(String(workers[0].url), /\/models\/pp-ocrv5-mobile\/worker\.js$/);
  assert.equal(workers[0].posted.filter((p) => p.msg.type === "load").length, 1);

  workers[0].emit("message", { data: { type: "ready", device: "wasm", dictSize: 18383 } });
  await Promise.all([l1, l2]);
  assert.equal(client.ready, true);

  let closed1 = false;
  let closed2 = false;
  const bmp1 = { close() { closed1 = true; } };
  const bmp2 = { close() { closed2 = true; } };

  const r1 = client.recognize(bmp1, { limit: 960 });
  const r2 = client.recognize(bmp2, { limit: 960 });
  const postedRuns = () => workers[0].posted.filter((p) => p.msg.type === "run");
  assert.equal(postedRuns().length, 1);
  assert.equal(postedRuns()[0].transfer[0], bmp1);

  // Dispose while r1 is in flight and r2 is queued -> queued bmp2 must be closed cleanly!
  client.dispose("Stage 1 released");
  await assert.rejects(r1, (err) => err.isDisposed === true);
  await assert.rejects(r2, (err) => err.isDisposed === true);
  assert.equal(closed2, true, "Queued ImageBitmap must be closed on dispose");
  assert.equal(closed1, false);
  assert.equal(workers[0].terminated, true);
});

test("All 5 Opus-MT ZH→EN routes pass pin hygiene, literal modelId, CC-BY-4.0 disclosure, zero hex, zero innerHTML, Show-the-code bounds, and valid schemas", () => {
  const dir = path.join(ROOT, "models/opus-mt-zh-en");
  const allFiles = [];
  const walk = (d) => {
    for (const ent of fs.readdirSync(d, { withFileTypes: true })) {
      const p = path.join(d, ent.name);
      if (ent.isDirectory()) walk(p);
      else allFiles.push(p);
    }
  };
  walk(dir);

  assert.equal(fs.existsSync(path.join(dir, "acceptance.json")), false, "Must not create dangling acceptance.json");

  for (const f of allFiles) {
    assert.doesNotMatch(
      f,
      /\.(wav|mp3|ogg|flac|m4a|webm|mp4|png|jpe?g|webp|gif|bmp)$/i,
      `Unexpected bundled media file: ${f}`,
    );
    const content = fs.readFileSync(f, "utf8");

    // Zero non-semver @ markers
    assert.doesNotMatch(
      content,
      /@huggingface\/transformers@(?![0-9]+\.[0-9]+\.[0-9]+(?:\/|[\s"'<>`]|$))/,
      `Non-semver @huggingface/transformers@ marker in ${f}`,
    );
    assert.doesNotMatch(
      content,
      /onnxruntime-web@(?![0-9]+\.[0-9]+\.[0-9]+(?:\/|[\s"'<>`]|$))/,
      `Non-semver onnxruntime-web@ marker in ${f}`,
    );

    if (/\.(html|js|mjs)$/.test(f)) {
      assert.doesNotMatch(content, /\.innerHTML\b/, `Disallowed .innerHTML usage in ${f}`);
      // Exact NON_LITERAL_STAGE_PATTERNS from scripts/check-portfolio-acceptance.mjs
      for (const re of [
        /\bpipeline\s*\(\s*["'`][^"'`]*["'`]\s*,\s*(?!["'`)\s])/,
        /(?<![\w$-])modelId\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/,
        /(?<![\w$-])model\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/,
        /\bfrom_?pretrained\s*\(\s*(?!["'`)\s])/i,
      ]) {
        assert.doesNotMatch(content, re, `Non-literal stage pattern (${re}) in ${f}`);
      }
    }
  }

  // Zero raw hex in opus-zh.js
  const controllerJs = fs.readFileSync(path.join(dir, "opus-zh.js"), "utf8");
  assert.doesNotMatch(controllerJs, /#[0-9a-fA-F]{3,8}\b/, "opus-zh.js must use CSS tokens / rgb only (no raw hex)");

  // Worker checks: shared TRANSFORMERS_URL (zero local override), literal Xenova/opus-mt-zh-en, epochs, opQueue, dispose
  const worker = fs.readFileSync(path.join(dir, "worker.js"), "utf8");
  assert.match(worker, /import\s*\{\s*TRANSFORMERS_URL\s*\}\s*from\s*"\/web-ai-showcase\/lib\/webai\.js"/);
  assert.doesNotMatch(worker, /cdn\.jsdelivr\.net\/npm\/@huggingface\/transformers/);
  assert.match(worker, /pipelineFn\("translation",\s*"Xenova\/opus-mt-zh-en"/);
  assert.match(worker, /loadEpoch/);
  assert.match(worker, /disposeEpoch/);
  assert.match(worker, /cancelledByEpoch/);
  assert.match(worker, /opQueue/);
  assert.match(worker, /dispose\?\.\(\)/);

  const routes = [
    "models/opus-mt-zh-en/index.html",
    "models/opus-mt-zh-en/basics/index.html",
    "models/opus-mt-zh-en/practical/index.html",
    "models/opus-mt-zh-en/wild/index.html",
    "models/opus-mt-zh-en/multi-model/index.html",
  ];
  for (const rel of routes) {
    const html = fs.readFileSync(path.join(ROOT, rel), "utf8");
    assert.match(html, /rel="canonical" href="https:\/\/webai\.show\/models\/opus-mt-zh-en\//);
    assert.match(html, /public\/styles\.css/);
    assert.match(html, /<main>/);
    assert.match(html, /<nav class="crumbs"/);
    assert.match(html, /class="ladder-nav"/);
    assert.match(html, /createModelLoader/);
    assert.match(html, /modelId:\s*"Xenova\/opus-mt-zh-en"/);
    assert.match(html, /onDispose:/);
    assert.match(html, /min-block-size:\s*44px/);
    assert.match(html, /CC-BY-4\.0/);
    for (const m of html.matchAll(/<style>([\s\S]*?)<\/style>/g)) {
      assert.doesNotMatch(
        m[1],
        /#[0-9a-fA-F]{3,8}\b/,
        `${rel} <style> must use design-system tokens only (no raw hex)`,
      );
      assert.doesNotMatch(
        m[1],
        /var\(--(?:ok|err)\b/,
        `${rel} <style> must use --good/--bad tokens (never --ok/--err)`,
      );
    }
  }

  // Full-hitbox file input + visible keyboard focus ring on Overview, Practical, and Multi-Model
  for (const rel of ["index.html", "practical/index.html", "multi-model/index.html"]) {
    const html = fs.readFileSync(path.join(dir, rel), "utf8");
    assert.match(html, /<label class="zh-file-label">[\s\S]*?<input[\s\S]*?type="file"[\s\S]*?<\/label>/);
    assert.match(html, /\.zh-file-label input\[type="file"\][\s\S]*?inset:\s*0/);
    assert.match(html, /\.zh-file-label:has\(input:focus-visible\)/);
    assert.match(html, /\.zh-file-label:focus-within/);
  }

  // Multi-model decoupled stage invariants + image-credit.js + 0x0 guard + white alpha-flattening + stale guards
  const multiHtml = fs.readFileSync(path.join(dir, "multi-model/index.html"), "utf8");
  assert.match(multiHtml, /let ocrSeq = 0;/);
  assert.match(multiHtml, /let mtSeq = 0;/);
  assert.match(multiHtml, /let imgSeq = 0;/);
  assert.match(multiHtml, /function drainQueuedRun\(/);
  assert.match(multiHtml, /Promise\.allSettled/);
  assert.match(multiHtml, /err\?\.isDisposed/);
  assert.match(multiHtml, /modelId:\s*"PaddlePaddle\/PP-OCRv5_mobile_det_onnx"/);
  assert.match(multiHtml, /modelId:\s*"Xenova\/opus-mt-zh-en"/);
  assert.match(multiHtml, /\/web-ai-showcase\/public\/image-credit\.js/);
  assert.match(multiHtml, /class="zh-presets sample-strip"/);
  assert.match(multiHtml, /document\.createElement\("img"\)/);
  assert.match(multiHtml, /Ken &amp; Nyetta/);
  assert.match(multiHtml, /!img\.naturalWidth \|\| !img\.naturalHeight/);
  assert.match(multiHtml, /rgb\(255, 255, 255\)/);
  assert.match(multiHtml, /bitmap\.close\?\.\(\)/);

  // Wild textarea explicit accessible names
  const wildHtml = fs.readFileSync(path.join(dir, "wild/index.html"), "utf8");
  assert.match(wildHtml, /<textarea[^>]*id="isoInput"[^>]*aria-labelledby="iso-h"/);
  assert.match(wildHtml, /<textarea[^>]*id="ctxInput"[^>]*aria-labelledby="ctx-h"/);

  // Practical mid-run abort guard
  const practicalHtml = fs.readFileSync(path.join(dir, "practical/index.html"), "utf8");
  assert.match(practicalHtml, /function abortActiveRun\(/);

  // Verify Show the code data-lines match exact complete function boundaries on Overview & Basics
  const coreLines = fs.readFileSync(path.join(dir, "opus-zh-core.mjs"), "utf8").split("\n");
  const workerLines = worker.split("\n");

  const checkCodeBounds = (htmlRel, fileRel, fileLines, expectedStartRe) => {
    const html = fs.readFileSync(path.join(dir, htmlRel), "utf8");
    const escaped = fileRel.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    const m = html.match(new RegExp(`data-src="/web-ai-showcase/models/opus-mt-zh-en/${escaped}"[\\s\\S]*?data-lines="(\\d+)-(\\d+)"`));
    assert.ok(m, `${htmlRel} must include Show the code for ${fileRel}`);
    const slice = fileLines.slice(Number(m[1]) - 1, Number(m[2])).join("\n");
    assert.match(slice, expectedStartRe);
    assert.equal(slice.trimEnd().endsWith("}"), true, `${htmlRel} ${fileRel} slice must end on a complete function boundary`);
  };

  checkCodeBounds("index.html", "worker.js", workerLines, /^async function runSingleTranslation/);
  checkCodeBounds("index.html", "opus-zh-core.mjs", coreLines, /^export function splitChineseSentences/);
  checkCodeBounds("basics/index.html", "worker.js", workerLines, /^async function handleCompareBeams/);
  checkCodeBounds("basics/index.html", "opus-zh-core.mjs", coreLines, /^export function splitChineseSentences/);

  // Validate conformance.json & _questions.json
  const suite = JSON.parse(fs.readFileSync(path.join(dir, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(suite), []);

  const critiquePath = path.join(dir, "_questions.json");
  assert.equal(fs.existsSync(critiquePath), true, "_questions.json must exist");
  const critique = JSON.parse(fs.readFileSync(critiquePath, "utf8"));
  assert.deepEqual(validateCritique(critique), []);
  assert.ok(Array.isArray(critique.followUpGoals) && critique.followUpGoals.length >= 1);
  for (const g of critique.followUpGoals) {
    assert.equal(typeof g.goal, "string");
    assert.ok(["additive-demo", "targeted-fix"].includes(g.kind), `Invalid followUpGoals kind: ${g.kind}`);
    assert.ok(["low", "medium", "high"].includes(g.priority), `Invalid followUpGoals priority: ${g.priority}`);
  }
});
