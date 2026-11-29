import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  analyzeArabicText,
  BASICS_PRESETS,
  COMBINED_MULTI_MB,
  computeTranslationMetrics,
  computeWordDiff,
  DECODER_BYTES,
  easternToWesternDigits,
  ENCODER_BYTES,
  escapeCsvCell,
  formatBatchCsv,
  formatRoutingCsv,
  formatRoutingJson,
  formatSrt,
  formatTranslationJson,
  LICENSE_NAME,
  mapNliClassProbabilities,
  MODEL_MAX_LENGTH,
  MODEL_REPO,
  MODEL_SIZE_MB,
  MODEL_TOTAL_BYTES,
  MODEL_VOCAB_SIZE,
  MULTI_MODEL_PRESETS,
  normalizeAlefTaMarbuta,
  OVERVIEW_PRESETS,
  parseCsv,
  parseSrt,
  PRACTICAL_CSV_SAMPLE,
  PRACTICAL_SRT_SAMPLE,
  PRACTICAL_TXT_SAMPLE,
  sanitizeSrtText,
  splitArabicSentences,
  STAGE2_MODEL_REPO,
  STAGE2_SIZE_MB,
  stripTashkeel,
  summarizeSentencePieceTokens,
  TASHKEEL_ABLATION_PRESETS,
  TATOEBA_BLEU,
  TATOEBA_CHRF,
  UPSTREAM_REPO,
  westernToEasternDigits,
  WILD_STRESS_CASES,
} from "../models/opus-mt-ar-en/opus-ar-core.mjs";
import { OpusArEngine, ZeroShotRoutingClient } from "../models/opus-mt-ar-en/opus-ar.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");

test("metadata constants, Arabic script/tashkeel/digit/hamza utilities, sentence splitter, metrics, and word diff", () => {
  assert.equal(UPSTREAM_REPO, "Helsinki-NLP/opus-mt-ar-en");
  assert.equal(MODEL_REPO, "Xenova/opus-mt-ar-en");
  assert.equal(LICENSE_NAME, "Apache-2.0");
  assert.equal(MODEL_TOTAL_BYTES, ENCODER_BYTES + DECODER_BYTES);
  assert.equal(MODEL_TOTAL_BYTES, 110884870);
  assert.equal(MODEL_SIZE_MB, 110.88);
  assert.equal(MODEL_VOCAB_SIZE, 62834);
  assert.equal(MODEL_MAX_LENGTH, 512);
  assert.equal(TATOEBA_BLEU, 49.4);
  assert.equal(TATOEBA_CHRF, 0.661);
  assert.equal(STAGE2_MODEL_REPO, "Xenova/nli-deberta-v3-xsmall");
  assert.equal(STAGE2_SIZE_MB, 87.25);
  assert.equal(COMBINED_MULTI_MB, 198.13);

  // Tashkeel stripping & Alef/Ta-Marbuta normalization
  assert.equal(stripTashkeel("العِلْمُ نُورٌ"), "العلم نور");
  assert.equal(stripTashkeel("كَتَبَ الطَّالِبُ الدَّرْسَ"), "كتب الطالب الدرس");
  assert.equal(normalizeAlefTaMarbuta("إدارة المدرسة أكثر أهمية"), "اداره المدرسه اكثر اهميه");

  // Eastern <-> Western digits
  assert.equal(easternToWesternDigits("عام ٢٠٢٦ بنسبة ٢٥٫٥٪"), "عام 2026 بنسبة 25.5٪");
  assert.equal(westernToEasternDigits("Gate 14 at 2026"), "Gate ١٤ at ٢٠٢٦");

  // Script analysis
  const vocInfo = analyzeArabicText("العِلْمُ نُورٌ وَالجَهْلُ ظَلَامٌ");
  assert.ok(vocInfo.arabicCount >= 18);
  assert.ok(vocInfo.tashkeelCount >= 10);
  assert.match(vocInfo.scriptHint, /Tashkeel/);

  const bidiInfo = analyzeArabicText("يعمل Xenova/opus-mt-ar-en عبر WebAssembly بصيغة q8.");
  assert.equal(bidiInfo.bidiMixed, true);
  assert.match(bidiInfo.scriptHint, /Bidi/);

  const easternInfo = analyzeArabicText("البوابة رقم ١٤ في مطار الملك خالد.");
  assert.equal(easternInfo.easternDigitCount, 2);
  assert.match(easternInfo.scriptHint, /Eastern Digits/);

  // Arabic sentence segmentation
  const segs = splitArabicSentences(
    "هل تعمل الترجمة محلياً؟ نعم، تعمل بسرعة! هذا رائع.\nفقرة جديدة.",
    { maxChars: 240 },
  );
  assert.equal(segs.length, 4);
  assert.equal(segs[0], "هل تعمل الترجمة محلياً؟");
  assert.equal(segs[1], "نعم، تعمل بسرعة!");
  assert.equal(segs[2], "هذا رائع.");
  assert.equal(segs[3], "فقرة جديدة.");

  // SentencePiece fertility summary
  const spSum = summarizeSentencePieceTokens(
    [
      { id: 10, piece: "▁ال" },
      { id: 20, piece: "علم" },
      { id: 30, piece: "▁نور" },
      { id: 0, piece: "</s>" },
    ],
    "العلم نور",
  );
  assert.equal(spSum.contentCount, 3);
  assert.equal(spSum.specialCount, 1);
  assert.equal(spSum.rootAffixFertility, 1.5);

  // Metrics & word diff
  const m = computeTranslationMetrics({
    source: "العلم نور",
    translation: "Knowledge is light.",
    inTokens: 4,
    outTokens: 4,
    ms: 100,
  });
  assert.equal(m.enWords, 3);
  assert.equal(m.tokensPerSec, 40);

  const diff = computeWordDiff("Knowledge is light.", "Science is a light.");
  assert.equal(diff.identical, false);
  assert.ok(diff.aTokens.some((t) => t.kind === "changed" && t.text === "Knowledge"));
  assert.ok(diff.bTokens.some((t) => t.kind === "changed" && t.text === "Science"));
});

test("SRT sanitization, CSV auto-column, OWASP formula escaping, 0-row CSV headers, and dynamic NLI mapping", () => {
  const cues = parseSrt(PRACTICAL_SRT_SAMPLE);
  assert.equal(cues.length, 5);
  assert.equal(cues[0].timingLine, "00:00:01,000 --> 00:00:04,200");

  // Lossless sanitized SRT (empty -> "", collapses blank lines & neutralizes --> / --->)
  assert.equal(formatSrt([]), "");
  assert.equal(
    sanitizeSrtText("Line 1\n\n99\n00:00:00,000 --> 00:00:01,000 ---> evil"),
    "Line 1 99 00:00:00,000 -> 00:00:01,000 -> evil",
  );
  const srtOut = formatSrt(
    [
      {
        index: "1",
        timingLine: "00:00:01,000 --> 00:00:04,200",
        sourceText: "مرحبا",
        translation: "Hello\n\n00:00:02,000 --> 00:00:03,000",
      },
      {
        index: "2",
        timingLine: "00:00:05,000 --> 00:00:07,000",
        sourceText: "شكرا",
        translation: "",
      },
    ],
    { bilingual: true },
  );
  assert.doesNotMatch(srtOut.split("\n")[2], /-->/);
  assert.match(srtOut, /2\n00:00:05,000 --> 00:00:07,000\nشكرا/);

  // CSV parser & auto-column detection
  const parsedCsv = parseCsv(PRACTICAL_CSV_SAMPLE);
  assert.equal(parsedCsv.headers.length, 4);
  assert.equal(parsedCsv.rows.length, 5);
  assert.equal(parsedCsv.defaultTextCol, "arabic_summary");

  // OWASP formula-injection defense
  assert.equal(escapeCsvCell("=SUM(A1:A5)"), "'=SUM(A1:A5)");
  assert.equal(escapeCsvCell("+1+1"), "'+1+1");
  assert.equal(escapeCsvCell("-cmd"), "'-cmd");
  assert.equal(escapeCsvCell('@HYPERLINK("x")'), '"\'@HYPERLINK(""x"")"');
  assert.equal(escapeCsvCell("  =cmd"), "'  =cmd");
  assert.equal(escapeCsvCell("\t=1"), "'\t=1");

  // Explicit headers on 0 rows
  const zeroCsv = formatBatchCsv("csv", [], ["ticket_id", "arabic_summary"]);
  assert.equal(zeroCsv, "ticket_id,arabic_summary,en_translation,in_tokens,out_tokens,ms\r\n");

  const srtCsvZero = formatBatchCsv("srt", []);
  assert.equal(srtCsvZero, "cue_index,timing,ar_source,en_translation,in_tokens,out_tokens,ms\r\n");

  const jsonOut = JSON.parse(
    formatTranslationJson({
      route: "models/opus-mt-ar-en/practical/",
      mode: "srt",
      items: cues,
      stats: { completed: 5 },
      numBeams: 1,
      maxNewTokens: 192,
    }),
  );
  assert.equal(jsonOut.upstreamModel, UPSTREAM_REPO);
  assert.equal(jsonOut.onnxRepo, MODEL_REPO);
  assert.equal(jsonOut.license, "Apache-2.0");

  // Dynamic NLI class mapping (DeBERTa-v3 order: contradiction, entailment, neutral)
  const mapped = mapNliClassProbabilities(
    [{ label: "billing refund", probs: [0.04, 0.91, 0.05], logits: [-1.2, 2.5, -0.8] }],
    ["contradiction", "entailment", "neutral"],
  );
  assert.equal(mapped.indices.entailment, 1);
  assert.equal(mapped.indices.neutral, 2);
  assert.equal(mapped.rows[0].entailment, 0.91);
  assert.equal(mapped.rows[0].neutral, 0.05);

  const routingCsv = formatRoutingCsv([
    {
      rank: 1,
      routingQueue: "=EVIL",
      score: "0.95",
      entailment: "0.91",
      neutral: "0.05",
      contradiction: "0.04",
      arabicSource: "مرحبا",
      englishTranslation: "+Hello",
    },
  ]);
  assert.match(routingCsv, /'=EVIL/);
  assert.match(routingCsv, /'\+Hello/);
  assert.match(formatRoutingJson({ ok: true }), /"ok": true/);

  // Preset counts
  assert.equal(OVERVIEW_PRESETS.length, 5);
  assert.equal(BASICS_PRESETS.length, 4);
  assert.equal(TASHKEEL_ABLATION_PRESETS.length, 3);
  assert.equal(WILD_STRESS_CASES.length, 5);
  assert.equal(MULTI_MODEL_PRESETS.length, 5);
  assert.ok(splitArabicSentences(PRACTICAL_TXT_SAMPLE).length >= 3);
});

test("OpusArEngine & ZeroShotRoutingClient enforce coalesced load(), FIFO serialization, error teardown, cancelBatch, and dispose(isDisposed)", async () => {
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

  const engine = new OpusArEngine({ workerFactory: (url) => new FakeWorker(url) });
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
  workers[2].emit("message", { data: { type: "ready", device: "wasm", vocabSize: 62834 } });
  await l4;
  assert.equal(engine.ready, true);

  // FIFO serialization + stream + stale ID ignored
  const streamed = [];
  const t1 = engine.translate({ text: "مرحبا" }, { onStream: (s) => streamed.push(s) });
  const t2 = engine.translate({ text: "شكرا" });
  const runs = () => workers[2].posted.filter((m) => m.type === "translate");
  assert.equal(runs().length, 1);

  const firstId = runs()[0].id;
  workers[2].emit("message", { data: { type: "stream", id: firstId, text: "Hello" } });
  assert.deepEqual(streamed, ["Hello"]);
  workers[2].emit("message", { data: { type: "result", id: 99999, translation: "stale" } });
  assert.equal(runs().length, 1);

  workers[2].emit("message", { data: { type: "result", id: firstId, translation: "Hello." } });
  assert.equal((await t1).translation, "Hello.");
  assert.equal(runs().length, 2);
  workers[2].emit("message", {
    data: { type: "result", id: runs()[1].id, translation: "Thank you." },
  });
  assert.equal((await t2).translation, "Thank you.");

  // Batch cancel & dispose(isDisposed)
  const b1 = engine.translateBatch({ items: ["واحد", "اثنان"] });
  const b2 = engine.translateBatch({ items: ["ثلاثة"] });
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

  // Stage 2 ZeroShotRoutingClient
  const zWorkers = [];
  const zClient = new ZeroShotRoutingClient({
    workerFactory: (url) => {
      const w = new FakeWorker(url);
      zWorkers.push(w);
      return w;
    },
  });
  const zl = zClient.load();
  assert.match(String(zWorkers[0].url), /\/models\/zero-shot-text\/worker\.js$/);
  zWorkers[0].emit("message", { data: { type: "ready", device: "wasm" } });
  await zl;
  const c1 = zClient.classify("Duplicate charge on card", ["billing", "outage"], true);
  zClient.dispose("Stage 2 released");
  await assert.rejects(c1, (err) => err.isDisposed === true);
  assert.equal(zWorkers[0].terminated, true);
});

test("All 5 Opus-MT AR→EN routes pass pin hygiene, literal modelId, Apache-2.0 disclosure, zero hex, zero innerHTML, Show-the-code bounds, and valid schemas", () => {
  const dir = path.join(ROOT, "models/opus-mt-ar-en");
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

  // Zero raw hex & zero --ok/--err in CSS and JS
  const css = fs.readFileSync(path.join(dir, "opus-ar.css"), "utf8");
  assert.doesNotMatch(
    css,
    /#[0-9a-fA-F]{3,8}\b/,
    "opus-ar.css must use design-system tokens only (no raw hex)",
  );
  assert.doesNotMatch(
    css,
    /var\(--(?:ok|err)\b/,
    "opus-ar.css must use --good/--bad tokens (never --ok/--err)",
  );

  const controllerJs = fs.readFileSync(path.join(dir, "opus-ar.js"), "utf8");
  assert.doesNotMatch(
    controllerJs,
    /#[0-9a-fA-F]{3,8}\b/,
    "opus-ar.js must use design-system tokens only (no raw hex)",
  );

  // Worker checks: shared ../../lib/webai.js (no local pin override), literal Xenova/opus-mt-ar-en, single disposeEpoch bump, opQueue
  const worker = fs.readFileSync(path.join(dir, "worker.js"), "utf8");
  assert.match(worker, /import\s*\{\s*TRANSFORMERS_URL\s*\}\s*from\s*"\.\.\/\.\.\/lib\/webai\.js"/);
  assert.doesNotMatch(worker, /cdn\.jsdelivr\.net\/npm\/@huggingface\/transformers/);
  assert.match(worker, /pipelineFn\("translation",\s*"Xenova\/opus-mt-ar-en"/);
  assert.match(worker, /reqDispose/);
  assert.match(worker, /cancelledByEpoch/);
  assert.match(worker, /opQueue/);
  assert.equal(
    (worker.match(/disposeEpoch\s*\+=\s*1/g) || []).length,
    1,
    "disposeEpoch must be bumped once synchronously",
  );

  const routes = [
    "models/opus-mt-ar-en/index.html",
    "models/opus-mt-ar-en/basics/index.html",
    "models/opus-mt-ar-en/practical/index.html",
    "models/opus-mt-ar-en/wild/index.html",
    "models/opus-mt-ar-en/multi-model/index.html",
  ];
  for (const rel of routes) {
    const html = fs.readFileSync(path.join(ROOT, rel), "utf8");
    assert.match(html, /rel="canonical" href="https:\/\/webai\.show\/models\/opus-mt-ar-en\//);
    assert.match(html, /public\/styles\.css/);
    assert.match(html, /<main\b/);
    assert.match(html, /<nav class="crumbs"/);
    assert.match(html, /class="ladder-nav"/);
    assert.match(html, /createModelLoader/);
    assert.match(html, /modelId:\s*"Xenova\/opus-mt-ar-en"/);
    assert.match(html, /onDispose:/);
    assert.match(html, /Apache-2\.0/);
    assert.doesNotMatch(html, /#[0-9a-fA-F]{3,8}\b/, `${rel} must contain zero raw hex`);
  }

  // Overview & Practical full-hitbox file inputs + capture-phase drop-hover cleanup + window paste defaultPrevented guard
  for (const rel of ["index.html", "practical/index.html"]) {
    const html = fs.readFileSync(path.join(dir, rel), "utf8");
    assert.match(
      html,
      /<label class="ar-file-label">[\s\S]*?<input[\s\S]*?type="file"[\s\S]*?<\/label>/,
    );
    assert.match(html, /\{ capture: true \}/);
    assert.match(html, /if \(e\.defaultPrevented\) return;/);
    assert.match(html, /readingSource/);
    assert.match(html, /hasInputError/);
  }

  // Multi-model pack + group:false + explicit labels + Stage 2 literal modelId
  const multiHtml = fs.readFileSync(path.join(dir, "multi-model/index.html"), "utf8");
  assert.match(multiHtml, /<div data-model-pack><\/div>/);
  assert.match(multiHtml, /group:\s*false/);
  assert.match(multiHtml, /label:\s*"Opus-MT AR→EN"/);
  assert.match(multiHtml, /label:\s*"DeBERTa-v3 Zero-Shot NLI"/);
  assert.match(multiHtml, /modelId:\s*"Xenova\/nli-deberta-v3-xsmall"/);
  assert.match(multiHtml, /err\?\.isDisposed/);

  // Verify Show the code data-lines match exact complete function/class boundaries across routes
  const coreLines = fs.readFileSync(path.join(dir, "opus-ar-core.mjs"), "utf8").split("\n");
  const workerLines = worker.split("\n");
  const jsLines = controllerJs.split("\n");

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
    "./opus-ar-core.mjs",
    coreLines,
    /^export function splitArabicSentences/,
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
    /^async function handleAblateTashkeel/,
  );
  checkCodeBounds(
    "practical/index.html",
    "../opus-ar-core.mjs",
    coreLines,
    /^export function sanitizeSrtText/,
  );
  checkCodeBounds(
    "practical/index.html",
    "../opus-ar-core.mjs",
    coreLines,
    /^export function escapeCsvCell/,
  );
  checkCodeBounds(
    "wild/index.html",
    "../opus-ar-core.mjs",
    coreLines,
    /^export function stripTashkeel/,
  );
  checkCodeBounds(
    "wild/index.html",
    "../opus-ar-core.mjs",
    coreLines,
    /^export function computeWordDiff/,
  );
  checkCodeBounds(
    "multi-model/index.html",
    "../opus-ar.js",
    jsLines,
    /^export class ZeroShotRoutingClient/,
  );
  checkCodeBounds(
    "multi-model/index.html",
    "../opus-ar-core.mjs",
    coreLines,
    /^export function mapNliClassProbabilities/,
  );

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
