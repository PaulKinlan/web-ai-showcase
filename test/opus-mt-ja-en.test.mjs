import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  analyzeJapaneseText,
  BASICS_PRESETS,
  classifyPieceScript,
  COMBINED_MULTI_MB,
  computeSubwordFertility,
  computeTranslationMetrics,
  computeWordDiff,
  DECODER_BYTES,
  DEFAULT_TRIAGE_QUEUES,
  ENCODER_BYTES,
  escapeCsvCell,
  formatBatchCsv,
  formatSrt,
  formatTranslationJson,
  formatTranslationTxt,
  formatTriageCsv,
  formatTriageJson,
  LICENSE_NAME,
  mapNliClassProbabilities,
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
  SCRIPT_FERTILITY_TRIO,
  splitJapaneseSentences,
  STAGE2_REPO,
  STAGE2_SIZE_MB,
  UPSTREAM_REPO,
  WILD_STRESS_CASES,
} from "../models/opus-mt-ja-en/opus-ja-core.mjs";
import { OpusJaEngine, ZeroShotTriageClient } from "../models/opus-mt-ja-en/opus-ja.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");

test("metadata constants, Japanese script analysis, subword fertility, sentence segmentation, metrics, and word diff", () => {
  assert.equal(UPSTREAM_REPO, "Helsinki-NLP/opus-mt-ja-en");
  assert.equal(MODEL_REPO, "Xenova/opus-mt-ja-en");
  assert.equal(LICENSE_NAME, "Apache-2.0");
  assert.equal(MODEL_TOTAL_BYTES, ENCODER_BYTES + DECODER_BYTES);
  assert.equal(MODEL_TOTAL_BYTES, 108707566);
  assert.equal(MODEL_SIZE_MB, 108.71);
  assert.equal(MODEL_VOCAB_SIZE, 60716);
  assert.equal(MODEL_MAX_LENGTH, 512);
  assert.equal(STAGE2_REPO, "Xenova/nli-deberta-v3-xsmall");
  assert.equal(STAGE2_SIZE_MB, 87.3);
  assert.equal(COMBINED_MULTI_MB, 196.0);

  // Script analysis
  const mixed = analyzeJapaneseText("最新のブラウザでニューラル翻訳を実行します。");
  assert.ok(mixed.kanjiCount > 0 && mixed.hiraganaCount > 0 && mixed.katakanaCount > 0);
  assert.equal(mixed.scriptHint, "Kanji + Hiragana + Katakana");

  const hira = analyzeJapaneseText("あたらしいにほんごのほんやくをためします。");
  assert.equal(hira.kanjiCount, 0);
  assert.equal(hira.katakanaCount, 0);
  assert.equal(hira.scriptHint, "Hiragana-only");

  const kata = analyzeJapaneseText("ブラウザシステムワーカーニューラルモデルテスト");
  assert.equal(kata.scriptHint, "Katakana-heavy");

  // Piece classification & fertility
  assert.equal(classifyPieceScript("▁翻訳"), "kanji");
  assert.equal(classifyPieceScript("しています"), "hiragana");
  assert.equal(classifyPieceScript("▁ブラウザ"), "katakana");
  assert.equal(classifyPieceScript("</s>"), "special");

  const fert = computeSubwordFertility("翻訳ブラウザ。", [
    { id: 100, piece: "▁翻訳", script: "kanji" },
    { id: 200, piece: "ブラウザ", script: "katakana" },
    { id: 300, piece: "。", script: "punct" },
    { id: 0, piece: "</s>", script: "special" },
  ]);
  assert.equal(fert.tokenCount, 3);
  assert.equal(fert.counts.kanji, 1);
  assert.equal(fert.counts.katakana, 1);
  assert.equal(fert.counts.special, 1);

  // Sentence segmentation: preserves closing brackets & splits paragraphs
  const segs = splitJapaneseSentences("彼女は「本当にすごい！」と言った。\n次の文ですか？", {
    maxChars: 220,
  });
  assert.equal(segs.length, 2);
  assert.equal(segs[0], "彼女は「本当にすごい！」と言った。");
  assert.equal(segs[1], "次の文ですか？");

  // Nested Japanese dialogue preset stays intact while non-quotative closing quote splits
  const dialogueSegs = splitJapaneseSentences(OVERVIEW_PRESETS[3].text, { maxChars: 220 });
  assert.equal(dialogueSegs.length, 1);
  assert.equal(dialogueSegs[0], OVERVIEW_PRESETS[3].text);

  const nonQuotativeSegs = splitJapaneseSentences("「本当ですか？」次の文です。", {
    maxChars: 220,
  });
  assert.deepEqual(nonQuotativeSegs, ["「本当ですか？」", "次の文です。"]);

  // Long sentence clause splitting under maxChars
  const longClause =
    "第一の項目では高速なローカル処理を紹介し、第二の項目ではプライバシー保護の仕組みを説明し、第三の項目ではオフライン動作の利点を解説します。";
  const subSegs = splitJapaneseSentences(longClause, { maxChars: 40 });
  assert.ok(subSegs.length >= 2);
  for (const s of subSegs) {
    assert.ok([...s].length <= 40, `Segment exceeded maxChars: ${s}`);
  }

  // Translation metrics & word diff
  const m = computeTranslationMetrics({
    source: "最新のAI翻訳モデル。",
    translation: "The latest AI translation model.",
    inTokens: 10,
    outTokens: 6,
    ms: 150,
  });
  assert.equal(m.enWords, 5);
  assert.equal(m.tokensPerSec, 40);
  assert.equal(m.tokenRatio, 0.6);

  const diff = computeWordDiff("The model runs fast.", "The neural model runs very fast.");
  assert.equal(diff.identical, false);
  assert.ok(diff.bTokens.some((t) => t.kind === "changed" && t.text === "neural"));
});

test("SRT/CSV/TXT parsers, OWASP formula-safe escaping, explicit 0-row headers, NLI dynamic mapping, and exporters", () => {
  const cues = parseSrt(PRACTICAL_SRT_SAMPLE);
  assert.equal(cues.length, 6);
  assert.equal(cues[0].index, "1");
  assert.equal(cues[0].timingLine, "00:00:01,200 --> 00:00:04,500");

  const translatedCues = cues.map((c, idx) => ({
    ...c,
    translation: `Translated cue ${idx + 1}.`,
    inTokens: 10,
    outTokens: 5,
    ms: 120,
  }));
  const srtEn = formatSrt(translatedCues, { bilingual: false });
  assert.match(srtEn, /1\n00:00:01,200 --> 00:00:04,500\nTranslated cue 1\./);
  assert.doesNotMatch(srtEn, /皆さんこんにちは/);

  const srtBi = formatSrt(translatedCues, { bilingual: true });
  assert.match(srtBi, /Translated cue 1\.\n皆さんこんにちは/);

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

  // CSV parser auto-column detection (prefers actual Japanese text over generic header names)
  const parsedCsv = parseCsv(PRACTICAL_CSV_SAMPLE);
  assert.equal(parsedCsv.headers.length, 4);
  assert.equal(parsedCsv.rows.length, 6);
  assert.equal(parsedCsv.defaultTextCol, "ja_title");

  const parsedPreferredContentCsv = parseCsv("title,body\nItem A,日本語テスト");
  assert.equal(parsedPreferredContentCsv.defaultTextCol, "body");

  // TXT document parser
  const txtItems = parseTxtDocument(PRACTICAL_TXT_SAMPLE);
  assert.equal(txtItems.length, 4);

  // OWASP formula-injection defense (/^[\t\r\n ]*[=+\-@\t\r]/)
  assert.equal(escapeCsvCell("=SUM(A1:A5)"), "'=SUM(A1:A5)");
  assert.equal(escapeCsvCell("+1+1"), "'+1+1");
  assert.equal(escapeCsvCell("-cmd|' /C calc'!A0"), "'-cmd|' /C calc'!A0");
  assert.equal(escapeCsvCell('@HYPERLINK("http://x")'), '"\'@HYPERLINK(""http://x"")"');
  assert.equal(escapeCsvCell("  =cmd"), "'  =cmd");
  assert.equal(escapeCsvCell("\t=1+1"), "'\t=1+1");
  assert.equal(escapeCsvCell("\r=1+1"), '"\'\r=1+1"');

  // Explicit headers on 0 rows
  const zeroCsv = formatBatchCsv("csv", [], ["sku", "ja_title"]);
  assert.equal(zeroCsv.trim(), "sku,ja_title,en_translation,in_tokens,out_tokens,ms");

  const zeroTriageCsv = formatTriageCsv([], []);
  assert.equal(
    zeroTriageCsv.trim(),
    "rank,queue_label,score,entailment,neutral,contradiction,japanese_ticket,english_translation",
  );

  const jsonOut = JSON.parse(
    formatTranslationJson({
      route: "models/opus-mt-ja-en/practical/",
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
    source: "テストです。",
    translation: "This is a test.",
    segments: [{ source: "テストです。", translation: "This is a test.", ms: 100 }],
    numBeams: 1,
    ms: 100,
  });
  assert.match(txtOut, /Helsinki-NLP\/opus-mt-ja-en/);

  // Dynamic res.classNames mapping for DeBERTa-v3 (entailment at index 1!)
  const mapped = mapNliClassProbabilities(
    [{ label: "billing refund", probs: [0.05, 0.85, 0.1], logits: [-1.2, 2.3, -0.4] }],
    ["contradiction", "entailment", "neutral"],
  );
  assert.equal(mapped.indices.contradiction, 0);
  assert.equal(mapped.indices.entailment, 1);
  assert.equal(mapped.indices.neutral, 2);
  assert.equal(mapped.rows[0].entailment, 0.85);
  assert.equal(mapped.rows[0].neutral, 0.1);
  assert.equal(mapped.rows[0].contradiction, 0.05);

  const triageJson = JSON.parse(
    formatTriageJson({
      presetLabel: "Billing",
      jaText: "=返金してください",
      enTranslation: "Please refund.",
      queues: ["billing refund"],
      multiLabel: true,
      stage1Ms: 140,
      stage2Ms: 85,
      nanCount: 0,
      classNames: ["contradiction", "entailment", "neutral"],
      scored: [{ label: "billing refund", score: 0.85 }],
      mappedNli: mapped.rows,
    }),
  );
  assert.equal(triageJson.stage1Translation.upstreamModel, UPSTREAM_REPO);
  assert.equal(triageJson.stage2Triage.onnxRepo, STAGE2_REPO);

  assert.equal(OVERVIEW_PRESETS.length, 5);
  assert.equal(BASICS_PRESETS.length, 4);
  assert.equal(SCRIPT_FERTILITY_TRIO.length, 3);
  assert.equal(WILD_STRESS_CASES.length, 6);
  assert.equal(PARAGRAPH_STRESS_CASES.length, 2);
  assert.equal(MULTI_MODEL_PRESETS.length, 4);
  assert.ok(DEFAULT_TRIAGE_QUEUES.includes("billing refund"));
});

test("OpusJaEngine & ZeroShotTriageClient enforce coalesced load, FIFO queue, error/Retry teardown, cancelBatch, and dispose(isDisposed)", async () => {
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

  const engine = new OpusJaEngine({ workerFactory: (url) => new FakeWorker(url) });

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
  workers[3].emit("message", { data: { type: "ready", device: "wasm", vocabSize: 60716 } });
  await l5;
  assert.equal(engine.ready, true);

  // Strict FIFO + stream + stale ID ignored
  const streamed = [];
  const t1 = engine.translate({ text: "テスト一" }, { onStream: (s) => streamed.push(s) });
  const t2 = engine.translate({ text: "テスト二" });
  const runs = () => workers[3].posted.filter((m) => m.type === "translate");
  assert.equal(runs().length, 1);

  const firstId = runs()[0].id;
  workers[3].emit("message", { data: { type: "stream", id: firstId, text: "Test" } });
  assert.deepEqual(streamed, ["Test"]);

  workers[3].emit("message", { data: { type: "result", id: 99999, translation: "stale" } });
  assert.equal(runs().length, 1);

  workers[3].emit("message", { data: { type: "result", id: firstId, translation: "Test 1." } });
  assert.equal((await t1).translation, "Test 1.");
  assert.equal(runs().length, 2);

  workers[3].emit("message", {
    data: { type: "result", id: runs()[1].id, translation: "Test 2." },
  });
  assert.equal((await t2).translation, "Test 2.");

  // cancelBatch + dispose(isDisposed = true)
  const b1 = engine.translateBatch({ items: ["一", "二"] });
  const b2 = engine.translateBatch({ items: ["三"] });
  engine.cancelBatch(b2.jobId);
  assert.equal((await b2.promise).cancelled, true);

  engine.cancelBatch(b1.jobId);
  assert.ok(workers[3].posted.some((m) => m.type === "cancel" && m.id === b1.jobId));

  engine.dispose("Released mid-batch");
  await assert.rejects(b1.promise, (err) => err.isDisposed === true);
  assert.equal(workers[3].terminated, true);

  // Stage 2 ZeroShotTriageClient reusing ../zero-shot-text/worker.js
  const s2Workers = [];
  const s2 = new ZeroShotTriageClient({
    workerFactory: (url) => {
      const w = new FakeWorker(url);
      s2Workers.push(w);
      return w;
    },
  });
  const sl = s2.load();
  assert.match(String(s2Workers[0].url), /\/models\/zero-shot-text\/worker\.js$/);
  s2Workers[0].emit("message", { data: { type: "ready", device: "wasm" } });
  await sl;
  const c1 = s2.classify("Double charge on my card.", ["billing refund", "technical bug"]);
  const c2 = s2.classify("Login failed.", ["billing refund", "technical bug"]);
  assert.equal(s2Workers[0].posted.filter((m) => m.type === "run").length, 1);
  s2.dispose("Stage 2 released");
  await assert.rejects(c1, (err) => err.isDisposed === true);
  await assert.rejects(c2, (err) => err.isDisposed === true);
  assert.equal(s2Workers[0].terminated, true);
});

test("All 5 Opus-MT JA→EN routes satisfy design tokens, pin hygiene, literal modelIds, full-hitbox inputs, Show-the-code bounds, and valid schemas", () => {
  const dir = path.join(ROOT, "models/opus-mt-ja-en");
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
      /onnxruntime-web@(?![0-9]+\.[0-9]+\.[0-9]+(?:\/|[\s"'<>`]|$))/,
      `Non-semver onnxruntime-web@ marker in ${f}`,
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
  assert.match(worker, /pipelineFn\("translation",\s*"Xenova\/opus-mt-ja-en"/);
  assert.match(worker, /loadEpoch/);
  assert.match(worker, /disposeEpoch/);
  assert.match(worker, /cancelledByEpoch/);
  assert.match(worker, /opQueue/);
  assert.match(worker, /dispose\?\.\(\)/);

  const css = fs.readFileSync(path.join(dir, "ja.css"), "utf8");
  assert.match(css, /min-block-size:\s*44px/);
  assert.match(css, /min-inline-size:\s*44px/);
  assert.match(css, /\.ja-file-label input\[type="file"\][\s\S]*?inset:\s*0/);
  assert.match(css, /\.ja-file-label:has\(input:focus-visible\)/);
  assert.match(css, /\.ja-file-label:focus-within/);

  const routes = [
    "models/opus-mt-ja-en/index.html",
    "models/opus-mt-ja-en/basics/index.html",
    "models/opus-mt-ja-en/practical/index.html",
    "models/opus-mt-ja-en/wild/index.html",
    "models/opus-mt-ja-en/multi-model/index.html",
  ];
  for (const rel of routes) {
    const html = fs.readFileSync(path.join(ROOT, rel), "utf8");
    assert.match(html, /rel="canonical" href="https:\/\/webai\.show\/models\/opus-mt-ja-en\//);
    assert.match(html, /public\/styles\.css/);
    assert.match(html, /<main id="content" tabindex="-1">/);
    assert.match(html, /<nav class="crumbs"/);
    assert.match(html, /class="ladder-nav"/);
    assert.match(html, /createModelLoader/);
    assert.match(html, /modelId:\s*"Xenova\/opus-mt-ja-en"/);
    assert.match(html, /onDispose:/);
    assert.match(html, /Apache-2\.0/);
  }

  // Drag-and-drop without stopPropagation, capture-phase hover cleanup, window paste with defaultPrevented guard, and full-hitbox file input
  for (const rel of ["index.html", "practical/index.html", "multi-model/index.html"]) {
    const html = fs.readFileSync(path.join(dir, rel), "utf8");
    assert.match(
      html,
      /<label class="ja-file-label">[\s\S]*?<input[\s\S]*?type="file"[\s\S]*?<\/label>/,
    );
    assert.doesNotMatch(html, /stopPropagation\s*\(/);
    assert.match(html, /window\.addEventListener\("drop",\s*clearDropHover,\s*true\)/);
    assert.match(html, /window\.addEventListener\("dragend",\s*clearDropHover,\s*true\)/);
    assert.match(html, /window\.addEventListener\("paste"/);
    assert.match(html, /if \(e\.defaultPrevented/);
    assert.match(html, /let readingFile = false;/);
    assert.match(html, /let hasInputError = false;/);
  }

  // Overview clearBtn & sliders
  const ovHtml = fs.readFileSync(path.join(dir, "index.html"), "utf8");
  assert.match(ovHtml, /id="clearBtn"/);
  assert.match(ovHtml, /id="beamRange"[^>]*type="range"/);
  assert.match(ovHtml, /id="maxTokensRange"[^>]*type="range"/);

  // Practical resetSelection: true
  const prHtml = fs.readFileSync(path.join(dir, "practical/index.html"), "utf8");
  assert.match(prHtml, /resetSelection:\s*true/);
  assert.match(prHtml, /function abortActiveRun\(/);

  // Multi-model: <div data-model-pack></div> above .ja-stage-cards, group: false + explicit label: on both loaders, createModelPack
  const mmHtml = fs.readFileSync(path.join(dir, "multi-model/index.html"), "utf8");
  const packIdx = mmHtml.indexOf("<div data-model-pack></div>");
  const stageCardsIdx = mmHtml.indexOf('<div class="ja-stage-cards">');
  assert.ok(
    packIdx > 0 && stageCardsIdx > packIdx,
    "<div data-model-pack></div> must sit above stage cards",
  );
  assert.match(mmHtml, /label:\s*"Opus-MT JA→EN"[\s\S]*?group:\s*false/);
  assert.match(mmHtml, /label:\s*"DeBERTa-v3 Zero-Shot NLI"[\s\S]*?group:\s*false/);
  assert.match(mmHtml, /createModelPack\s*\(/);
  assert.match(mmHtml, /modelId:\s*"Xenova\/nli-deberta-v3-xsmall"/);
  assert.match(mmHtml, /zero-shot-text\/worker\.js/);
  assert.match(mmHtml, /mapNliClassProbabilities/);

  // Verify Show the code data-lines match exact complete function/class boundaries
  const coreLines = fs.readFileSync(path.join(dir, "opus-ja-core.mjs"), "utf8").split("\n");
  const workerLines = worker.split("\n");
  const controllerLines = fs.readFileSync(path.join(dir, "opus-ja.js"), "utf8").split("\n");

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
    "opus-ja-core.mjs",
    coreLines,
    /^export function splitJapaneseSentences/,
  );
  checkCodeBounds(
    "basics/index.html",
    "worker.js",
    workerLines,
    /^async function handleCompareBeams3/,
  );
  checkCodeBounds(
    "basics/index.html",
    "opus-ja-core.mjs",
    coreLines,
    /^export function computeSubwordFertility/,
  );
  checkCodeBounds(
    "multi-model/index.html",
    "opus-ja.js",
    controllerLines,
    /^export class ZeroShotTriageClient/,
  );
  checkCodeBounds(
    "multi-model/index.html",
    "opus-ja-core.mjs",
    coreLines,
    /^export function mapNliClassProbabilities/,
  );

  // Validate conformance.json
  const suite = JSON.parse(fs.readFileSync(path.join(dir, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(suite), []);
  assert.deepEqual(suite.identity, {
    hfId: "Helsinki-NLP/opus-mt-ja-en",
    task: "translation",
    backend: "wasm",
  });

  // Validate _questions.json if present
  const critiquePath = path.join(dir, "_questions.json");
  assert.equal(fs.existsSync(critiquePath), true, "_questions.json must exist");
  const critique = JSON.parse(fs.readFileSync(critiquePath, "utf8"));
  assert.deepEqual(validateCritique(critique), []);
  assert.ok(Array.isArray(critique.followUpGoals) && critique.followUpGoals.length >= 1);
  for (const g of critique.followUpGoals) {
    assert.equal(typeof g.goal, "string");
    assert.ok(
      ["additive-demo", "targeted-fix"].includes(g.kind),
      `Invalid followUpGoals kind: ${g.kind}`,
    );
    assert.ok(
      ["low", "medium", "high"].includes(g.priority),
      `Invalid followUpGoals priority: ${g.priority}`,
    );
  }
});
