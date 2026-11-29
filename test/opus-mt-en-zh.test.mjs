import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  analyzeChineseOutput,
  analyzeEnglishText,
  auditRoundTrip,
  BASICS_PRESETS,
  classifyPieceClass,
  COMBINED_MULTI_MB,
  computeCharDiff,
  computeSubwordFertility,
  computeTranslationMetrics,
  computeWordDiff,
  DECODER_BYTES,
  ENCODER_BYTES,
  escapeCsvCell,
  extractEnglishKeyTerms,
  formatAuditCsv,
  formatAuditJson,
  formatBatchCsv,
  formatI18nJson,
  formatSrt,
  formatTranslationJson,
  formatTranslationTxt,
  LICENSE_NAME,
  MODEL_MAX_LENGTH,
  MODEL_REPO,
  MODEL_SIZE_MB,
  MODEL_TOTAL_BYTES,
  MODEL_VOCAB_SIZE,
  MULTI_MODEL_PRESETS,
  OVERVIEW_PRESETS,
  PARAGRAPH_STRESS_CASES,
  parseCsv,
  parseSrt,
  parseTxtDocument,
  PRACTICAL_CSV_SAMPLE,
  PRACTICAL_SRT_SAMPLE,
  PRACTICAL_TXT_SAMPLE,
  SENSITIVITY_PROBES,
  splitEnglishSentences,
  STAGE2_REPO,
  STAGE2_SIZE_MB,
  UPSTREAM_REPO,
  WILD_STRESS_CASES,
} from "../models/opus-mt-en-zh/opus-en-zh-core.mjs";
import { OpusEnZhEngine, OpusZhEnBackClient } from "../models/opus-mt-en-zh/opus-en-zh.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");

test("metadata constants, English/Chinese analytics, SentencePiece fertility, sentence segmentation, metrics, and diffs", () => {
  assert.equal(UPSTREAM_REPO, "Helsinki-NLP/opus-mt-en-zh");
  assert.equal(MODEL_REPO, "Xenova/opus-mt-en-zh");
  assert.equal(LICENSE_NAME, "Apache-2.0");
  assert.equal(MODEL_TOTAL_BYTES, ENCODER_BYTES + DECODER_BYTES);
  assert.equal(MODEL_TOTAL_BYTES, 113112546);
  assert.equal(MODEL_SIZE_MB, 113.11);
  assert.equal(MODEL_VOCAB_SIZE, 65001);
  assert.equal(MODEL_MAX_LENGTH, 512);
  assert.equal(STAGE2_REPO, "Xenova/opus-mt-zh-en");
  assert.equal(STAGE2_SIZE_MB, 113.11);
  assert.equal(COMBINED_MULTI_MB, 226.22);

  // English & Chinese output analysis
  const enInfo = analyzeEnglishText("Local browser AI runs 113.11 MB weights.");
  assert.equal(enInfo.wordCount, 7);
  assert.ok(enInfo.digitCount >= 5);

  const zhInfo = analyzeChineseOutput(
    "人工智能模型现在可以直接在浏览器中运行，而且完全支持WebGPU。",
  );
  assert.ok(zhInfo.hanCount > 15);
  assert.equal(zhInfo.cjkPunctCount, 2);
  assert.equal(zhInfo.scriptHint, "Hanzi + Latin/Acronyms");

  // Subword piece classification & fertility
  assert.equal(classifyPieceClass("▁browser"), "start");
  assert.equal(classifyPieceClass("ific"), "subword");
  assert.equal(classifyPieceClass(">>cmn_Hans<<"), "langtag");
  assert.equal(classifyPieceClass("</s>"), "special");
  assert.equal(classifyPieceClass("113"), "digit");

  const fert = computeSubwordFertility("Artificial intelligence browser.", [
    { id: 15261, piece: "▁Art", kind: "start" },
    { id: 27814, piece: "ific", kind: "subword" },
    { id: 9766, piece: "ial", kind: "subword" },
    { id: 9169, piece: "▁intelligence", kind: "start" },
    { id: 57391, piece: "▁browser", kind: "start" },
    { id: 6, piece: ".", kind: "punct" },
    { id: 0, piece: "</s>", kind: "special" },
  ]);
  assert.equal(fert.wordCount, 3);
  assert.equal(fert.tokenCount, 6);
  assert.equal(fert.fertility, 2);

  // Sentence segmentation: preserves abbreviations, decimals, quotes, and splits paragraphs
  const segs = splitEnglishSentences(
    "Dr. Lin tested the 113.11 MB model (e.g., on Safari).\nDoes it work offline?",
    { maxChars: 280 },
  );
  assert.equal(segs.length, 2);
  assert.equal(segs[0], "Dr. Lin tested the 113.11 MB model (e.g., on Safari).");
  assert.equal(segs[1], "Does it work offline?");

  const longSent =
    "First, we quantize the MarianMT encoder to 8-bit integers, second, we cache the merged decoder locally, and third, we verify back-translation drift off-thread.";
  const subSegs = splitEnglishSentences(longSent, { maxChars: 65 });
  assert.ok(subSegs.length >= 2);
  for (const s of subSegs) {
    assert.ok(s.length <= 65, `Segment exceeded maxChars: ${s}`);
  }

  // Translation metrics & Chinese char diff
  const m = computeTranslationMetrics({
    source: "Local neural translation runs directly in your browser.",
    translation: "本地神经翻译直接在浏览器中运行。",
    inTokens: 11,
    outTokens: 10,
    ms: 200,
  });
  assert.equal(m.tokensPerSec, 50);
  assert.ok(m.hanCount >= 12);
  assert.ok(m.compactionPct > 50);

  const zhDiff = computeCharDiff(
    "本地神经翻译在浏览器中运行。",
    "本地机器翻译直接在浏览器里运行。",
  );
  assert.equal(zhDiff.identical, false);
  assert.ok(zhDiff.bChars.some((c) => c.kind === "changed"));

  const enDiff = computeWordDiff("The model runs fast.", "The neural model runs very fast.");
  assert.equal(enDiff.identical, false);
  assert.ok(enDiff.bTokens.some((t) => t.kind === "changed" && t.text === "neural"));
});

test("SRT/CSV/TXT parsers, ragged CSV, OWASP formula-safe escaping, explicit 0-row headers, i18n JSON, and round-trip drift audit", () => {
  const cues = parseSrt(PRACTICAL_SRT_SAMPLE);
  assert.equal(cues.length, 6);
  assert.equal(cues[0].index, "1");
  assert.equal(cues[0].timingLine, "00:00:01,200 --> 00:00:04,500");

  const translatedCues = cues.map((c, idx) => ({
    ...c,
    translation: `字幕第 ${idx + 1} 条。`,
    inTokens: 10,
    outTokens: 6,
    ms: 110,
  }));
  const srtZh = formatSrt(translatedCues, { bilingual: false });
  assert.match(srtZh, /1\n00:00:01,200 --> 00:00:04,500\n字幕第 1 条。/);
  assert.doesNotMatch(srtZh, /Welcome to today's/);

  const srtBi = formatSrt(translatedCues, { bilingual: true });
  assert.match(srtBi, /字幕第 1 条。\nWelcome to today's/);

  assert.equal(formatSrt([]), "");

  const edgeSrt = formatSrt(
    [
      {
        index: "1",
        timingLine: "00:00:01,200 --> 00:00:04,500",
        sourceText: "A --> B\n\nC ---> D",
        translation: "",
      },
    ],
    { bilingual: true },
  );
  assert.equal(edgeSrt, "1\n00:00:01,200 --> 00:00:04,500\nA → B\nC → D\n");

  assert.throws(() => parseSrt(""), /empty/i);
  assert.throws(() => parseSrt("not srt"), /No valid SRT cues/i);

  // Ragged-safe CSV & English column auto-selection
  const parsedCsv = parseCsv(PRACTICAL_CSV_SAMPLE);
  assert.equal(parsedCsv.headers.length, 4);
  assert.equal(parsedCsv.rows.length, 6);
  assert.equal(parsedCsv.defaultTextCol, "en_text");

  const raggedCsv = parseCsv("id,notes\n1\n2,Second row text,Extra cell");
  assert.equal(raggedCsv.headers.length, 3);
  assert.equal(raggedCsv.rows[0].col_3, "");
  assert.equal(raggedCsv.rows[1].col_3, "Extra cell");

  const txtItems = parseTxtDocument(PRACTICAL_TXT_SAMPLE);
  assert.equal(txtItems.length, 4);

  // OWASP formula-injection defense (/^[ \t\r\n]*[=+\-@\t\r]/)
  assert.equal(escapeCsvCell("=SUM(A1:A5)"), "'=SUM(A1:A5)");
  assert.equal(escapeCsvCell("+1+1"), "'+1+1");
  assert.equal(escapeCsvCell("-cmd|' /C calc'!A0"), "'-cmd|' /C calc'!A0");
  assert.equal(escapeCsvCell('@HYPERLINK("http://x")'), '"\'@HYPERLINK(""http://x"")"');
  assert.equal(escapeCsvCell("  =cmd"), "'  =cmd");
  assert.equal(escapeCsvCell("\t=1+1"), "'\t=1+1");
  assert.equal(escapeCsvCell("\r=1+1"), '"\'\r=1+1"');

  // Explicit headers on 0 rows
  const zeroCsv = formatBatchCsv("csv", [], ["string_id", "en_text"]);
  assert.equal(zeroCsv.trim(), "string_id,en_text,zh_hans_translation,in_tokens,out_tokens,ms");

  const zeroSrtCsv = formatBatchCsv("srt", []);
  assert.equal(
    zeroSrtCsv.trim(),
    "cue_index,timestamp,en_source,zh_hans_translation,in_tokens,out_tokens,ms",
  );

  // i18n JSON bundle
  const i18nBundle = JSON.parse(
    formatI18nJson({
      route: "models/opus-mt-en-zh/practical/",
      mode: "csv",
      items: [
        { row: { string_id: "UI-101" }, sourceText: "Save draft", translation: "保存草稿" },
      ],
      numBeams: 1,
    }),
  );
  assert.equal(i18nBundle._meta.upstreamModel, UPSTREAM_REPO);
  assert.equal(i18nBundle.en["UI-101"], "Save draft");
  assert.equal(i18nBundle["zh-Hans"]["UI-101"], "保存草稿");

  const jsonOut = JSON.parse(
    formatTranslationJson({
      route: "models/opus-mt-en-zh/practical/",
      mode: "srt",
      items: translatedCues,
      stats: { completed: 6 },
      numBeams: 1,
      maxNewTokens: 192,
    }),
  );
  assert.equal(jsonOut.upstreamModel, UPSTREAM_REPO);
  assert.equal(jsonOut.onnxRepo, MODEL_REPO);
  assert.equal(jsonOut.license, "Apache-2.0");

  const txtOut = formatTranslationTxt({
    source: "This is a test.",
    translation: "这是一个测试。",
    segments: [{ source: "This is a test.", translation: "这是一个测试。", ms: 100 }],
    numBeams: 1,
    ms: 100,
  });
  assert.match(txtOut, /Helsinki-NLP\/opus-mt-en-zh/);

  // Round-trip key-term & drift auditor
  const terms = extractEnglishKeyTerms("Invoice 4082 returned HTTP 503 for WebGPU export.");
  assert.ok(terms.some((t) => t.term === "4082" && t.kind === "number"));
  assert.ok(terms.some((t) => t.term === "HTTP" && t.kind === "acronym"));

  const audit = auditRoundTrip(
    "Invoice 4082 charged 149 dollars on Friday.",
    "星期五发票4082收费149美元。",
    "Invoice 4082 was charged 149 dollars on Friday.",
  );
  assert.equal(audit.keptCount, audit.totalTerms);
  assert.equal(audit.driftTier, "good");

  const auditCsv = formatAuditCsv(audit, {
    sourceEn: "=Invoice 4082",
    zhTranslation: "发票4082",
    backEn: "Invoice 4082",
    s1Ms: 120,
    s2Ms: 130,
  });
  assert.match(auditCsv, /'=Invoice 4082/);

  const auditJson = JSON.parse(
    formatAuditJson({
      presetLabel: "Test",
      sourceEn: "Invoice 4082",
      zhTranslation: "发票4082",
      backEn: "Invoice 4082",
      stage1Ms: 120,
      stage2Ms: 130,
      nanCount: 0,
      audit,
    }),
  );
  assert.equal(auditJson.stage1EnToZh.upstreamModel, UPSTREAM_REPO);
  assert.equal(auditJson.stage2ZhToEnBackTranslation.onnxRepo, STAGE2_REPO);

  assert.equal(OVERVIEW_PRESETS.length, 5);
  assert.equal(BASICS_PRESETS.length, 4);
  assert.equal(SENSITIVITY_PROBES.length, 3);
  assert.equal(WILD_STRESS_CASES.length, 6);
  assert.equal(PARAGRAPH_STRESS_CASES.length, 2);
  assert.equal(MULTI_MODEL_PRESETS.length, 4);
});

test("OpusEnZhEngine & OpusZhEnBackClient enforce coalesced load, FIFO queue, error/Retry teardown, cancelBatch, and dispose(isDisposed)", async () => {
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

  const engine = new OpusEnZhEngine({ workerFactory: (url) => new FakeWorker(url) });

  // Coalesced load
  const l1 = engine.load();
  const l2 = engine.load();
  assert.equal(workers.length, 1);
  assert.equal(workers[0].posted.filter((m) => m.type === "load").length, 1);

  // Load error tears down worker cleanly
  workers[0].emit("message", { data: { type: "error", message: "HTTP 503" } });
  await assert.rejects(l1, /HTTP 503/);
  await assert.rejects(l2, /HTTP 503/);
  assert.equal(workers[0].terminated, true);
  assert.equal(engine.worker, null);

  // error & messageerror teardown + Retry
  const l3 = engine.load();
  workers[1].emit("error", { message: "WASM crash" });
  await assert.rejects(l3, /WASM crash/);
  assert.equal(workers[1].terminated, true);

  const l4 = engine.load();
  workers[2].emit("messageerror", {});
  await assert.rejects(l4, /deserialization/i);
  assert.equal(workers[2].terminated, true);

  const l5 = engine.load();
  workers[3].emit("message", { data: { type: "ready", device: "wasm", vocabSize: 65001 } });
  await l5;
  assert.equal(engine.ready, true);

  // Strict FIFO + stream + stale ID ignored
  const streamed = [];
  const t1 = engine.translate({ text: "Test one." }, { onStream: (s) => streamed.push(s) });
  const t2 = engine.translate({ text: "Test two." });
  const runs = () => workers[3].posted.filter((m) => m.type === "translate");
  assert.equal(runs().length, 1);

  const firstId = runs()[0].id;
  workers[3].emit("message", { data: { type: "stream", id: firstId, text: "测试" } });
  assert.deepEqual(streamed, ["测试"]);

  workers[3].emit("message", { data: { type: "result", id: 99999, translation: "stale" } });
  assert.equal(runs().length, 1);

  workers[3].emit("message", { data: { type: "result", id: firstId, translation: "测试一。" } });
  assert.equal((await t1).translation, "测试一。");
  assert.equal(runs().length, 2);

  workers[3].emit("message", {
    data: { type: "result", id: runs()[1].id, translation: "测试二。" },
  });
  assert.equal((await t2).translation, "测试二。");

  // cancelBatch + dispose(isDisposed = true)
  const b1 = engine.translateBatch({ items: ["One", "Two"] });
  const b2 = engine.translateBatch({ items: ["Three"] });
  engine.cancelBatch(b2.jobId);
  assert.equal((await b2.promise).cancelled, true);

  engine.cancelBatch(b1.jobId);
  assert.ok(workers[3].posted.some((m) => m.type === "cancel" && m.id === b1.jobId));

  engine.dispose("Released mid-batch");
  await assert.rejects(b1.promise, (err) => err.isDisposed === true);
  assert.equal(workers[3].terminated, true);

  // Stage 2 OpusZhEnBackClient reusing ../opus-mt-zh-en/worker.js
  const s2Workers = [];
  const s2 = new OpusZhEnBackClient({
    workerFactory: (url) => {
      const w = new FakeWorker(url);
      s2Workers.push(w);
      return w;
    },
  });
  const sl = s2.load();
  assert.match(String(s2Workers[0].url), /\/models\/opus-mt-zh-en\/worker\.js$/);
  s2Workers[0].emit("message", { data: { type: "ready", device: "wasm" } });
  await sl;
  const bt1 = s2.backTranslate("人工智能模型可以在浏览器中运行。");
  const bt2 = s2.backTranslate("所有文件都保留在本地。");
  const s2Runs = s2Workers[0].posted.filter((m) => m.type === "translate");
  assert.equal(s2Runs.length, 1);
  assert.equal(s2Runs[0].payload.text, "人工智能模型可以在浏览器中运行。");
  s2.dispose("Stage 2 released");
  await assert.rejects(bt1, (err) => err.isDisposed === true);
  await assert.rejects(bt2, (err) => err.isDisposed === true);
  assert.equal(s2Workers[0].terminated, true);
});

test("All 5 Opus-MT EN→ZH routes satisfy design tokens, pin hygiene, literal modelIds, full-hitbox inputs, Show-the-code bounds, and valid schemas", () => {
  const dir = path.join(ROOT, "models/opus-mt-en-zh");
  const allFiles = [];
  const walk = (d) => {
    for (const ent of fs.readdirSync(d, { withFileTypes: true })) {
      const p = path.join(d, ent.name);
      if (ent.isDirectory()) walk(p);
      else allFiles.push(p);
    }
  };
  walk(dir);

  assert.equal(
    fs.existsSync(path.join(dir, "acceptance.json")),
    false,
    "Must not create acceptance.json",
  );

  for (const f of allFiles) {
    assert.doesNotMatch(
      f,
      /\.(wav|mp3|ogg|flac|m4a|webm|mp4|png|jpe?g|webp|gif|bmp)$/i,
      `Unexpected bundled media file: ${f}`,
    );
    const content = fs.readFileSync(f, "utf8");

    assert.doesNotMatch(
      content,
      /@huggingface\/transformers@(?![0-9]+\.[0-9]+\.[0-9]+(?:\/|[\s"'<>`]|$))/,
      `Non-semver @huggingface/transformers@ marker in ${f}`,
    );
    assert.doesNotMatch(
      content,
      /@huggingface\/transformers@3\.7\.5[.,;:!?)]/,
      `Trailing punctuation immediately after @huggingface/transformers@3.7.5 in ${f}`,
    );

    if (/\.(html|js|mjs|css)$/.test(f)) {
      assert.doesNotMatch(content, /\.innerHTML\b/, `Disallowed .innerHTML usage in ${f}`);
      assert.doesNotMatch(content, /#[0-9a-fA-F]{3,8}\b/, `Raw hex literal in ${f}`);
      assert.doesNotMatch(content, /var\(--(?:ok|err)\b/, `Disallowed --ok/--err token in ${f}`);
    }

    if (/\.(html|js|mjs)$/.test(f)) {
      for (
        const re of [
          /\bpipeline\s*\(\s*["'`][^"'`]*["'`]\s*,\s*(?!["'`)\s])/,
          /(?<![\w$-])modelId\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/,
          /(?<![\w$-])model\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/,
          /\bfrom_?pretrained\s*\(\s*(?!["'`)\s])/i,
        ]
      ) {
        assert.doesNotMatch(content, re, `Non-literal stage pattern (${re}) in ${f}`);
      }
    }
  }

  const worker = fs.readFileSync(path.join(dir, "worker.js"), "utf8");
  assert.match(worker, /import\s*\{\s*TRANSFORMERS_URL\s*\}\s*from\s*"\.\.\/\.\.\/lib\/webai\.js"/);
  assert.doesNotMatch(worker, /cdn\.jsdelivr\.net\/npm\/@huggingface\/transformers/);
  assert.match(worker, /pipelineFn\("translation",\s*"Xenova\/opus-mt-en-zh"/);
  assert.match(worker, /loadEpoch/);
  assert.match(worker, /disposeEpoch/);
  assert.match(worker, /cancelledByEpoch/);
  assert.match(worker, /opQueue/);
  assert.match(worker, /dispose\?\.\(\)/);

  const css = fs.readFileSync(path.join(dir, "en-zh.css"), "utf8");
  assert.match(css, /min-block-size:\s*44px/);
  assert.match(css, /min-inline-size:\s*44px/);
  assert.match(css, /\.ez-file-label input\[type="file"\][\s\S]*?inset:\s*0/);
  assert.match(css, /\.ez-file-label:has\(input:focus-visible\)/);
  assert.match(css, /\.ez-file-label:focus-within/);

  const routes = [
    "models/opus-mt-en-zh/index.html",
    "models/opus-mt-en-zh/basics/index.html",
    "models/opus-mt-en-zh/practical/index.html",
    "models/opus-mt-en-zh/wild/index.html",
    "models/opus-mt-en-zh/multi-model/index.html",
  ];
  for (const rel of routes) {
    const html = fs.readFileSync(path.join(ROOT, rel), "utf8");
    assert.match(html, /rel="canonical" href="https:\/\/webai\.show\/models\/opus-mt-en-zh\//);
    assert.match(html, /public\/styles\.css/);
    assert.match(html, /<main id="content" tabindex="-1">/);
    assert.match(html, /<nav class="crumbs"/);
    assert.match(html, /class="ladder-nav"/);
    assert.match(html, /createModelLoader/);
    assert.match(html, /modelId:\s*"Xenova\/opus-mt-en-zh"/);
    assert.match(html, /onDispose:/);
    assert.match(html, /Apache-2\.0/);
  }

  for (const rel of ["index.html", "practical/index.html", "multi-model/index.html"]) {
    const html = fs.readFileSync(path.join(dir, rel), "utf8");
    assert.match(
      html,
      /<label class="ez-file-label">[\s\S]*?<input[\s\S]*?type="file"[\s\S]*?<\/label>/,
    );
    assert.doesNotMatch(html, /stopPropagation\s*\(/);
    assert.match(html, /window\.addEventListener\("drop",\s*clearDropHover,\s*true\)/);
    assert.match(html, /window\.addEventListener\("dragend",\s*clearDropHover,\s*true\)/);
    assert.match(html, /window\.addEventListener\("paste"/);
    assert.match(html, /if \(e\.defaultPrevented/);
    assert.match(html, /let readingFile = false;/);
    assert.match(html, /let hasInputError = false;/);
  }

  // Overview clearBtn & sliders & lang="zh-Hans"
  const ovHtml = fs.readFileSync(path.join(dir, "index.html"), "utf8");
  assert.match(ovHtml, /id="clearBtn"/);
  assert.match(ovHtml, /id="beamRange"[^>]*type="range"/);
  assert.match(ovHtml, /id="maxTokensRange"[^>]*type="range"/);
  assert.match(ovHtml, /lang="zh-Hans"/);

  // Basics independent beamBusy and ablationBusy
  const bsHtml = fs.readFileSync(path.join(dir, "basics/index.html"), "utf8");
  assert.match(bsHtml, /let beamBusy = false;/);
  assert.match(bsHtml, /let ablationBusy = false;/);

  // Practical resetSelection: true
  const prHtml = fs.readFileSync(path.join(dir, "practical/index.html"), "utf8");
  assert.match(prHtml, /resetSelection:\s*true/);
  assert.match(prHtml, /function abortActiveRun\(/);
  assert.match(prHtml, /exportI18nBtn/);

  // Multi-model: <div data-model-pack></div> above .stage-cards, group: false + explicit label:, createModelPack
  const mmHtml = fs.readFileSync(path.join(dir, "multi-model/index.html"), "utf8");
  const packIdx = mmHtml.indexOf("<div data-model-pack></div>");
  const stageCardsIdx = mmHtml.indexOf('<div class="stage-cards">');
  assert.ok(
    packIdx > 0 && stageCardsIdx > packIdx,
    "<div data-model-pack></div> must sit above .stage-cards",
  );
  assert.match(mmHtml, /label:\s*"Opus-MT EN→ZH"[\s\S]*?group:\s*false/);
  assert.match(mmHtml, /label:\s*"Opus-MT ZH→EN"[\s\S]*?group:\s*false/);
  assert.match(mmHtml, /createModelPack\s*\(/);
  assert.match(mmHtml, /modelId:\s*"Xenova\/opus-mt-zh-en"/);
  assert.match(mmHtml, /opus-mt-zh-en\/worker\.js/);
  assert.match(mmHtml, /let s1ReleasedAt = -Infinity;/);
  assert.match(mmHtml, /let s2ReleasedAt = -Infinity;/);

  // Verify Show the code data-lines match exact complete function/class boundaries
  const coreLines = fs.readFileSync(path.join(dir, "opus-en-zh-core.mjs"), "utf8").split("\n");
  const workerLines = worker.split("\n");
  const controllerLines = fs.readFileSync(path.join(dir, "opus-en-zh.js"), "utf8").split("\n");

  const checkCodeBounds = (htmlRel, fileRel, fileLines, expectedStartRe) => {
    const html = fs.readFileSync(path.join(dir, htmlRel), "utf8");
    const escaped = fileRel.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    const m = html.match(
      new RegExp(`data-src="(?:\\.|\\.\\.)/${escaped}"[\\s\\S]*?data-lines="(\\d+)-(\\d+)"`),
    );
    assert.ok(m, `${htmlRel} must include Show the code for ${fileRel}`);
    const slice = fileLines.slice(Number(m[1]) - 1, Number(m[2])).join("\n");
    assert.match(slice, expectedStartRe);
    assert.equal(
      slice.trimEnd().endsWith("}"),
      true,
      `${htmlRel} ${fileRel} slice must end on complete boundary`,
    );
  };

  checkCodeBounds("index.html", "worker.js", workerLines, /^async function runSingleTranslation/);
  checkCodeBounds(
    "index.html",
    "opus-en-zh-core.mjs",
    coreLines,
    /^export function splitEnglishSentences/,
  );
  checkCodeBounds(
    "basics/index.html",
    "worker.js",
    workerLines,
    /^async function handleCompareBeams3/,
  );
  checkCodeBounds(
    "basics/index.html",
    "opus-en-zh-core.mjs",
    coreLines,
    /^export function computeSubwordFertility/,
  );
  checkCodeBounds(
    "multi-model/index.html",
    "opus-en-zh.js",
    controllerLines,
    /^export class OpusZhEnBackClient/,
  );
  checkCodeBounds(
    "multi-model/index.html",
    "opus-en-zh-core.mjs",
    coreLines,
    /^export function auditRoundTrip/,
  );

  // Validate conformance.json
  const suite = JSON.parse(fs.readFileSync(path.join(dir, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(suite), []);
  assert.deepEqual(suite.identity, {
    hfId: "Helsinki-NLP/opus-mt-en-zh",
    task: "translation",
    backend: "wasm",
  });

  // Validate _questions.json
  const critiquePath = path.join(dir, "_questions.json");
  assert.equal(fs.existsSync(critiquePath), true, "_questions.json must exist");
  const critique = JSON.parse(fs.readFileSync(critiquePath, "utf8"));
  assert.deepEqual(validateCritique(critique), []);
  assert.ok(Array.isArray(critique.followUpGoals) && critique.followUpGoals.length >= 1);
});
