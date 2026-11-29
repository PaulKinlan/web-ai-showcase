import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  analyzeArabicOutput,
  BASICS_ABLATION_PRESETS,
  BASICS_PRESETS,
  buildTaggedEnglishInput,
  COMBINED_MULTI_MB,
  computeRoundTripMetrics,
  computeTranslationMetrics,
  computeWordDiff,
  DECODER_BYTES,
  DEFAULT_TARGET_TAG,
  DEFAULT_TARGET_TAG_ID,
  ENCODER_BYTES,
  escapeCsvCell,
  formatBatchCsv,
  formatI18nArabicBundle,
  formatRoundTripCsv,
  formatRoundTripJson,
  formatSrt,
  formatTranslationJson,
  LICENSE_NAME,
  MODEL_MAX_LENGTH,
  MODEL_REPO,
  MODEL_SIZE_MB,
  MODEL_TOTAL_BYTES,
  MODEL_VOCAB_SIZE,
  MULTI_MODEL_PRESETS,
  OVERVIEW_PRESETS,
  parseCsv,
  parseI18nJson,
  parseSrt,
  PRACTICAL_CSV_SAMPLE,
  PRACTICAL_JSON_SAMPLE,
  PRACTICAL_SRT_SAMPLE,
  sanitizeSrtText,
  splitEnglishSentences,
  STAGE2_MODEL_REPO,
  STAGE2_SIZE_MB,
  summarizeSentencePieceTokens,
  TATOEBA_BLEU,
  TATOEBA_CHRF,
  TOKENIZER_BYTES,
  UPSTREAM_REPO,
  WILD_STRESS_CASES,
} from "../models/opus-mt-en-ar/opus-enar-core.mjs";
import { BackTransArEnClient, OpusEnArEngine } from "../models/opus-mt-en-ar/opus-enar-client.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");

test("metadata constants, >>ara<< tagging, English sentence splitter, Arabic output analyzer, and round-trip metrics", () => {
  assert.equal(UPSTREAM_REPO, "Helsinki-NLP/opus-mt-en-ar");
  assert.equal(MODEL_REPO, "Xenova/opus-mt-en-ar");
  assert.equal(LICENSE_NAME, "Apache-2.0");
  assert.equal(ENCODER_BYTES, 51773854);
  assert.equal(DECODER_BYTES, 59078120);
  assert.equal(TOKENIZER_BYTES, 6748848);
  assert.equal(MODEL_TOTAL_BYTES, 117602860);
  assert.equal(MODEL_SIZE_MB, 117.6);
  assert.equal(MODEL_VOCAB_SIZE, 62802);
  assert.equal(MODEL_MAX_LENGTH, 512);
  assert.equal(DEFAULT_TARGET_TAG, ">>ara<<");
  assert.equal(DEFAULT_TARGET_TAG_ID, 4);
  assert.equal(TATOEBA_BLEU, 14.0);
  assert.equal(TATOEBA_CHRF, 0.437);
  assert.equal(STAGE2_MODEL_REPO, "Xenova/opus-mt-ar-en");
  assert.equal(STAGE2_SIZE_MB, 110.88);
  assert.equal(COMBINED_MULTI_MB, 228.48);

  // >>ara<< target tag prepending and dedup
  assert.equal(buildTaggedEnglishInput("Hello world."), ">>ara<< Hello world.");
  assert.equal(
    buildTaggedEnglishInput(">>arz<< >>ara<< Hello world.", ">>ara<<"),
    ">>ara<< Hello world.",
  );
  assert.equal(buildTaggedEnglishInput("Hello world.", ""), "Hello world.");

  // Abbreviation-safe & URL-safe English segmentation
  const segs = splitEnglishSentences(
    "Dr. Smith tested v2.4 on https://webai.show today. Latency dropped to 1.5 ms! Does it work offline?\nYes.",
    { maxChars: 280 },
  );
  assert.equal(segs.length, 4);
  assert.equal(segs[0], "Dr. Smith tested v2.4 on https://webai.show today.");
  assert.equal(segs[1], "Latency dropped to 1.5 ms!");
  assert.equal(segs[2], "Does it work offline?");
  assert.equal(segs[3], "Yes.");

  // Arabic output script analyzer
  const arInfo = analyzeArabicOutput("تعمل نماذج WebAssembly بصيغة q8 في عام 2026 بكفاءة عالية.");
  assert.ok(arInfo.arabicCount >= 25);
  assert.ok(arInfo.taMarbutaCount >= 2);
  assert.equal(arInfo.bidiMixed, true);
  assert.match(arInfo.scriptHint, /Bidi/);

  // SentencePiece summary with >>ara<< #4 control tag
  const spSum = summarizeSentencePieceTokens(
    [
      { id: 4, piece: ">>ara<<" },
      { id: 16126, piece: "▁Art" },
      { id: 22595, piece: "ifi" },
      { id: 390, piece: "c" },
      { id: 7658, piece: "ial" },
      { id: 0, piece: "</s>" },
    ],
    ">>ara<< Artificial",
  );
  assert.equal(spSum.controlTagCount, 1);
  assert.equal(spSum.contentCount, 4);
  assert.equal(spSum.specialCount, 2);
  assert.equal(spSum.fertility, 4);

  // Translation metrics & bilingual word diff
  const m = computeTranslationMetrics({
    source: ">>ara<< Knowledge is light.",
    translation: "العلم نور.",
    inTokens: 6,
    outTokens: 4,
    ms: 120,
  });
  assert.equal(m.srcWords, 3);
  assert.equal(m.tgtWords, 2);
  assert.ok(m.tokensPerSec > 30);

  const diff = computeWordDiff("العلم نور ساطع", "العلم ضياء ساطع");
  assert.equal(diff.identical, false);
  assert.ok(diff.aTokens.some((t) => t.kind === "changed" && t.text === "نور"));
  assert.ok(diff.bTokens.some((t) => t.kind === "changed" && t.text === "ضياء"));

  // Round-trip BLEU / chrF / numeric parity / Arabic script sanity
  const rtGood = computeRoundTripMetrics(
    "Proceed to Gate 14 at 10:30.",
    "توجه إلى البوابة ١٤ في الساعة ١٠:٣٠.",
    "Go to Gate 14 at 10:30.",
  );
  assert.equal(rtGood.numericParity.preservedPct, 100);
  assert.ok(rtGood.chrfPct > 60);
  assert.equal(rtGood.verdict, "faithful");

  const rtCollapsed = computeRoundTripMetrics("Hello", "Hello", "Hello");
  assert.equal(rtCollapsed.verdict, "script-missing");
});

test("SRT sanitization, CSV auto-column, i18n JSON bundle, OWASP formula escaping, and 0-row CSV headers", () => {
  const cues = parseSrt(PRACTICAL_SRT_SAMPLE);
  assert.equal(cues.length, 5);
  assert.equal(cues[0].timingLine, "00:00:01,000 --> 00:00:04,200");

  assert.equal(formatSrt([]), "");
  assert.equal(
    sanitizeSrtText("مرحبا\n\n99\n00:00:00,000 --> 00:00:01,000 ---> evil"),
    "مرحبا 99 00:00:00,000 -> 00:00:01,000 -> evil",
  );
  const srtOut = formatSrt(
    [
      {
        index: "1",
        timingLine: "00:00:01,000 --> 00:00:04,200",
        sourceText: "Hello",
        translation: "مرحبا\n\n00:00:02,000 --> 00:00:03,000",
      },
    ],
    { bilingual: true },
  );
  assert.doesNotMatch(srtOut.split("\n")[2], /-->/);

  const parsedCsv = parseCsv(PRACTICAL_CSV_SAMPLE);
  assert.equal(parsedCsv.headers.length, 4);
  assert.equal(parsedCsv.rows.length, 5);
  assert.equal(parsedCsv.defaultTextCol, "en_copy");

  const i18nEntries = parseI18nJson(PRACTICAL_JSON_SAMPLE);
  assert.equal(i18nEntries.length, 8);
  const bundle = JSON.parse(
    formatI18nArabicBundle([{ key: "nav.home", translation: "كل النماذج" }]),
  );
  assert.equal(bundle["nav.home"], "كل النماذج");

  // OWASP formula-injection defense
  assert.equal(escapeCsvCell("=SUM(A1:A5)"), "'=SUM(A1:A5)");
  assert.equal(escapeCsvCell("+1+1"), "'+1+1");
  assert.equal(escapeCsvCell("-cmd"), "'-cmd");
  assert.equal(escapeCsvCell('@HYPERLINK("x")'), '"\'@HYPERLINK(""x"")"');
  assert.equal(escapeCsvCell("  =cmd"), "'  =cmd");
  assert.equal(escapeCsvCell("\t=1"), "'\t=1");

  // Explicit headers on 0 rows
  assert.equal(
    formatBatchCsv("csv", [], ["key", "en_copy"]),
    "key,en_copy,ar_translation,in_tokens,out_tokens,ms\r\n",
  );
  assert.equal(
    formatBatchCsv("srt", []),
    "cue_index,timing,en_source,ar_translation,in_tokens,out_tokens,ms\r\n",
  );
  assert.equal(
    formatBatchCsv("json", []),
    "i18n_key,en_source,ar_translation,in_tokens,out_tokens,ms\r\n",
  );

  const jsonOut = JSON.parse(
    formatTranslationJson({
      route: "models/opus-mt-en-ar/practical/",
      mode: "csv",
      items: [],
      stats: { completed: 0 },
      numBeams: 1,
      maxNewTokens: 192,
    }),
  );
  assert.equal(jsonOut.upstreamModel, UPSTREAM_REPO);
  assert.equal(jsonOut.onnxRepo, MODEL_REPO);
  assert.equal(jsonOut.license, "Apache-2.0");

  const rtCsv = formatRoundTripCsv([
    {
      presetId: "=EVIL",
      sourceText: "Hello",
      arabicText: "مرحبا",
      backText: "+Hello",
      metrics: {
        wordOverlapPct: 100,
        bleuPct: 100,
        chrfPct: 100,
        arabicLetters: 5,
        numericParity: { preservedPct: 100 },
        verdict: "faithful",
      },
      stage1Ms: 120,
      stage2Ms: 110,
    },
  ]);
  assert.match(rtCsv, /'=EVIL/);
  assert.match(rtCsv, /'\+Hello/);
  const rtJson = JSON.parse(formatRoundTripJson({ ok: true }));
  assert.equal(rtJson.upstreamModel, UPSTREAM_REPO);
  assert.equal(rtJson.stage2UpstreamModel, "Helsinki-NLP/opus-mt-ar-en");

  assert.equal(OVERVIEW_PRESETS.length, 5);
  assert.equal(BASICS_PRESETS.length, 4);
  assert.equal(BASICS_ABLATION_PRESETS.length, 3);
  assert.equal(WILD_STRESS_CASES.length, 5);
  assert.equal(MULTI_MODEL_PRESETS.length, 5);
});

test("OpusEnArEngine & BackTransArEnClient enforce coalesced load(), FIFO serialization, error teardown, cancelBatch, and dispose(isDisposed)", async () => {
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

  const engine = new OpusEnArEngine({ workerFactory: (url) => new FakeWorker(url) });
  const l1 = engine.load();
  const l2 = engine.load();
  assert.equal(workers.length, 1);
  assert.equal(workers[0].posted.filter((m) => m.type === "load").length, 1);

  workers[0].emit("message", { data: { type: "error", message: "HTTP 503 HF Hub" } });
  await assert.rejects(l1, /HTTP 503/);
  await assert.rejects(l2, /HTTP 503/);
  assert.equal(workers[0].terminated, true);

  const l3 = engine.load();
  workers[1].emit("error", { message: "WASM trap" });
  await assert.rejects(l3, /WASM trap/);
  assert.equal(workers[1].terminated, true);

  const l4 = engine.load();
  workers[2].emit("message", { data: { type: "ready", device: "wasm", vocabSize: 62802 } });
  await l4;
  assert.equal(engine.ready, true);

  const streamed = [];
  const t1 = engine.translate({ text: "Hello" }, { onStream: (s) => streamed.push(s) });
  const t2 = engine.translate({ text: "Thanks" });
  const runs = () => workers[2].posted.filter((m) => m.type === "translate");
  assert.equal(runs().length, 1);

  const firstId = runs()[0].id;
  workers[2].emit("message", { data: { type: "stream", id: firstId, text: "مرح" } });
  assert.deepEqual(streamed, ["مرح"]);
  workers[2].emit("message", { data: { type: "result", id: 99999, translation: "stale" } });
  assert.equal(runs().length, 1);

  workers[2].emit("message", { data: { type: "result", id: firstId, translation: "مرحبا." } });
  assert.equal((await t1).translation, "مرحبا.");
  assert.equal(runs().length, 2);
  workers[2].emit("message", {
    data: { type: "result", id: runs()[1].id, translation: "شكرا." },
  });
  assert.equal((await t2).translation, "شكرا.");

  const b1 = engine.translateBatch({ items: ["One", "Two"] });
  const b2 = engine.translateBatch({ items: ["Three"] });
  engine.cancelBatch(b2.jobId);
  assert.equal((await b2.promise).cancelled, true);

  engine.cancelBatch(b1.jobId);
  assert.ok(workers[2].posted.some((m) => m.type === "cancel" && m.id === b1.jobId));

  engine.dispose("Released mid-batch");
  await assert.rejects(
    b1.promise,
    (err) => err.isDisposed === true && /Released mid-batch/.test(err.message),
  );
  assert.equal(workers[2].terminated, true);
  assert.equal(engine.ready, false);

  // Stage 2 BackTransArEnClient reusing ../opus-mt-ar-en/worker.js
  const arWorkers = [];
  const arClient = new BackTransArEnClient({
    workerFactory: (url) => {
      const w = new FakeWorker(url);
      arWorkers.push(w);
      return w;
    },
  });
  const al = arClient.load();
  assert.match(String(arWorkers[0].url), /\/models\/opus-mt-ar-en\/worker\.js$/);
  arWorkers[0].emit("message", { data: { type: "ready", device: "wasm" } });
  await al;
  const bt = arClient.backTranslate("مرحبا بالعالم");
  assert.equal(arWorkers[0].posted[1].type, "translate");
  assert.equal(arWorkers[0].posted[1].payload.text, "مرحبا بالعالم");
  arClient.dispose("Stage 2 released");
  await assert.rejects(bt, (err) => err.isDisposed === true);
  assert.ok(arWorkers[0].posted.some((m) => m.type === "dispose"));
  assert.equal(arWorkers[0].terminated, true);
});

test("All 5 Opus-MT EN→AR routes pass pin hygiene, literal modelId, Apache-2.0 disclosure, zero hex, zero innerHTML, Show-the-code bounds, and valid schemas", () => {
  const dir = path.join(ROOT, "models/opus-mt-en-ar");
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

    if (/\.(html|js|mjs)$/.test(f)) {
      assert.doesNotMatch(content, /\.innerHTML\b/, `Disallowed .innerHTML usage in ${f}`);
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

  const css = fs.readFileSync(path.join(dir, "opus-enar.css"), "utf8");
  assert.doesNotMatch(css, /#[0-9a-fA-F]{3,8}\b/, "opus-enar.css must have zero raw hex");
  assert.doesNotMatch(css, /var\(--(?:ok|err)\b/, "opus-enar.css must never use --ok/--err");

  const clientJs = fs.readFileSync(path.join(dir, "opus-enar-client.js"), "utf8");
  assert.doesNotMatch(
    clientJs,
    /#[0-9a-fA-F]{3,8}\b/,
    "opus-enar-client.js must have zero raw hex",
  );

  const worker = fs.readFileSync(path.join(dir, "worker.js"), "utf8");
  assert.match(worker, /import\s*\{\s*TRANSFORMERS_URL\s*\}\s*from\s*"\.\.\/\.\.\/lib\/webai\.js"/);
  assert.doesNotMatch(worker, /cdn\.jsdelivr\.net\/npm\/@huggingface\/transformers/);
  assert.match(worker, /pipelineFn\("translation",\s*"Xenova\/opus-mt-en-ar"/);
  assert.match(worker, /reqDisposeEpoch/);
  assert.match(worker, /cancelledByEpoch/);
  assert.match(worker, /opQueue/);
  assert.match(worker, /oldPipe\.model\?\.dispose\?\.\(\)/);
  assert.equal(
    (worker.match(/disposeEpoch\s*\+=\s*1/g) || []).length,
    1,
    "disposeEpoch must be bumped once synchronously",
  );

  const routes = [
    "models/opus-mt-en-ar/index.html",
    "models/opus-mt-en-ar/basics/index.html",
    "models/opus-mt-en-ar/practical/index.html",
    "models/opus-mt-en-ar/wild/index.html",
    "models/opus-mt-en-ar/multi-model/index.html",
  ];
  for (const rel of routes) {
    const html = fs.readFileSync(path.join(ROOT, rel), "utf8");
    assert.match(html, /rel="canonical" href="https:\/\/webai\.show\/models\/opus-mt-en-ar\//);
    assert.match(html, /public\/styles\.css/);
    assert.match(html, /<main\b/);
    assert.match(html, /<nav class="crumbs"/);
    assert.match(html, /class="ladder-nav"/);
    assert.match(html, /createModelLoader/);
    assert.match(html, /modelId:\s*"Xenova\/opus-mt-en-ar"/);
    assert.match(html, /onDispose:/);
    assert.match(html, /Apache-2\.0/);
    assert.match(html, /clearInputError/);
    assert.doesNotMatch(html, /#[0-9a-fA-F]{3,8}\b/, `${rel} must contain zero raw hex`);
  }

  for (const rel of ["index.html", "practical/index.html"]) {
    const html = fs.readFileSync(path.join(dir, rel), "utf8");
    assert.match(
      html,
      /<label class="enar-file-label">[\s\S]*?<input[\s\S]*?type="file"[\s\S]*?<\/label>/,
    );
    assert.match(html, /\{ capture: true \}/);
    assert.match(html, /if \(e\.defaultPrevented\) return;/);
    assert.match(html, /handleFiles/);
    assert.match(html, /readingSource/);
    assert.match(html, /hasInputError/);
  }

  const multiHtml = fs.readFileSync(path.join(dir, "multi-model/index.html"), "utf8");
  assert.match(multiHtml, /<div data-model-pack><\/div>/);
  assert.match(multiHtml, /group:\s*false/);
  assert.match(multiHtml, /label:\s*"Opus-MT EN→AR"/);
  assert.match(multiHtml, /label:\s*"Opus-MT AR→EN Verifier"/);
  assert.match(multiHtml, /modelId:\s*"Xenova\/opus-mt-ar-en"/);
  assert.match(multiHtml, /s1ReleasedAt = -Infinity/);
  assert.match(multiHtml, /s2ReleasedAt = -Infinity/);
  assert.match(multiHtml, /getSnapshot\?\.\(\)/);
  assert.match(multiHtml, /err\?\.isDisposed/);

  // Verify Show the code data-lines match exact complete function/class boundaries
  const coreLines = fs.readFileSync(path.join(dir, "opus-enar-core.mjs"), "utf8").split("\n");
  const workerLines = worker.split("\n");
  const clientLines = clientJs.split("\n");

  const checkCodeBounds = (htmlRel, srcPath, fileLines, expectedStartRe) => {
    const html = fs.readFileSync(path.join(dir, htmlRel), "utf8");
    const escaped = srcPath.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    const matches = [
      ...html.matchAll(
        new RegExp(`data-src="${escaped}"[\\s\\S]*?data-lines="(\\d+)-(\\d+)"`, "g"),
      ),
    ];
    assert.ok(matches.length > 0, `${htmlRel} must include Show the code for ${srcPath}`);
    let matchedStart = false;
    for (const m of matches) {
      const slice = fileLines.slice(Number(m[1]) - 1, Number(m[2])).join("\n");
      assert.equal(
        slice.trimEnd().endsWith("}"),
        true,
        `${htmlRel} ${srcPath} slice ${m[1]}-${m[2]} must end on a complete boundary`,
      );
      if (expectedStartRe.test(slice)) matchedStart = true;
    }
    assert.equal(
      matchedStart,
      true,
      `${htmlRel} ${srcPath} must have a slice matching ${expectedStartRe}`,
    );
  };

  checkCodeBounds("index.html", "./worker.js", workerLines, /^async function runSingleTranslation/);
  checkCodeBounds(
    "index.html",
    "./opus-enar-core.mjs",
    coreLines,
    /^export function splitEnglishSentences/,
  );
  checkCodeBounds(
    "basics/index.html",
    "../worker.js",
    workerLines,
    /^async function handleCompareBeams/,
  );
  checkCodeBounds(
    "basics/index.html",
    "../worker.js",
    workerLines,
    /^async function handleAblatePairs/,
  );
  checkCodeBounds(
    "practical/index.html",
    "../opus-enar-core.mjs",
    coreLines,
    /^export function sanitizeSrtText/,
  );
  checkCodeBounds(
    "practical/index.html",
    "../opus-enar-core.mjs",
    coreLines,
    /^export function escapeCsvCell/,
  );
  checkCodeBounds(
    "wild/index.html",
    "../opus-enar-core.mjs",
    coreLines,
    /^export function buildTaggedEnglishInput/,
  );
  checkCodeBounds(
    "wild/index.html",
    "../opus-enar-core.mjs",
    coreLines,
    /^export function analyzeArabicOutput/,
  );
  checkCodeBounds(
    "multi-model/index.html",
    "../opus-enar-client.js",
    clientLines,
    /^export class BackTransArEnClient/,
  );
  checkCodeBounds(
    "multi-model/index.html",
    "../opus-enar-core.mjs",
    coreLines,
    /^export function computeRoundTripMetrics/,
  );

  const suite = JSON.parse(fs.readFileSync(path.join(dir, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(suite), []);

  const critique = JSON.parse(fs.readFileSync(path.join(dir, "_questions.json"), "utf8"));
  assert.deepEqual(validateCritique(critique), []);
});
