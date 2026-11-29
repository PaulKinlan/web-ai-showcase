import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";

import {
  ACTIVATION_FN,
  analyzeTurkishText,
  ATTENTION_HEADS,
  BASICS_ABLATION_PRESETS,
  BASICS_PRESETS,
  BENCHMARKS,
  buildAlignedVocabArrays,
  clampMaxNewTokens,
  clampNumBeams,
  clampRepetitionPenalty,
  COMBINED_MULTI_MB,
  computeTranslationMetrics,
  computeWordDiff,
  D_MODEL,
  DECODER_BYTES,
  DECODER_LAYERS,
  ENCODER_BYTES,
  ENCODER_LAYERS,
  EOS_TOKEN_ID,
  escapeCsvCell,
  evaluateTurkishLanguageShift,
  evaluateTurkishQualityFlags,
  FFN_DIM,
  formatBatchCsv,
  formatBatchJson,
  formatBatchMarkdown,
  formatFloresLabel,
  formatI18nTurkishBundle,
  formatLanguageShiftCsv,
  formatLanguageShiftJson,
  formatOverviewCsv,
  formatTranslationJson,
  LICENSE_NAME,
  MODEL_MAX_LENGTH,
  MODEL_REPO,
  MODEL_SIZE_MB,
  MODEL_TOTAL_BYTES,
  MODEL_VOCAB_SIZE,
  MULTI_MODEL_PRESETS,
  OVERVIEW_PRESETS,
  PAD_TOKEN_ID,
  parseCsv,
  parseGlossaryText,
  parseI18nJson,
  parseMarkdownItems,
  PRACTICAL_CSV_SAMPLE,
  PRACTICAL_GLOSSARY_SAMPLE,
  PRACTICAL_JSON_SAMPLE,
  PRACTICAL_MD_SAMPLE,
  splitEnglishSentences,
  STAGE2_BYTES,
  STAGE2_MODEL_REPO,
  STAGE2_SIZE_MB,
  STAGE2_UPSTREAM_REPO,
  summarizeSentencePieceTokens,
  TOKENIZER_BYTES,
  UNK_TOKEN_ID,
  UPSTREAM_REPO,
  VOCAB_BYTES,
  WILD_STRESS_CASES,
} from "../models/opus-mt-tc-big-en-tr/opus-entr-core.mjs";
import {
  MbertLangDetectClient,
  OpusEnTrEngine,
} from "../models/opus-mt-tc-big-en-tr/opus-entr-client.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");

test("metadata constants, English sentence splitter, Turkish morphology analyzer, and FLORES-200 shift evaluator", () => {
  assert.equal(UPSTREAM_REPO, "Helsinki-NLP/opus-mt-tc-big-en-tr");
  assert.equal(MODEL_REPO, "onnx-community/opus-mt-tc-big-en-tr");
  assert.equal(LICENSE_NAME, "CC-BY-4.0");
  assert.equal(ENCODER_BYTES, 135_730_164);
  assert.equal(DECODER_BYTES, 395_716_769);
  assert.equal(TOKENIZER_BYTES, 5_606_923);
  assert.equal(VOCAB_BYTES, 1_501_287);
  assert.equal(MODEL_TOTAL_BYTES, 538_557_362);
  assert.equal(MODEL_SIZE_MB, 538.56);
  assert.equal(ENCODER_LAYERS, 6);
  assert.equal(DECODER_LAYERS, 6);
  assert.equal(D_MODEL, 1024);
  assert.equal(ATTENTION_HEADS, 16);
  assert.equal(FFN_DIM, 4096);
  assert.equal(ACTIVATION_FN, "relu");
  assert.equal(MODEL_VOCAB_SIZE, 57_060);
  assert.equal(MODEL_MAX_LENGTH, 512);
  assert.equal(PAD_TOKEN_ID, 57_059);
  assert.equal(EOS_TOKEN_ID, 43_741);
  assert.equal(UNK_TOKEN_ID, 52_508);
  assert.equal(BENCHMARKS.tatoebaBleu, 42.3);
  assert.equal(BENCHMARKS.flores101Bleu, 31.4);
  assert.equal(STAGE2_UPSTREAM_REPO, "alexneakameni/language_detection");
  assert.equal(STAGE2_MODEL_REPO, "onnx-community/language_detection-ONNX");
  assert.equal(STAGE2_BYTES, 25_835_310);
  assert.equal(STAGE2_SIZE_MB, 25.84);
  assert.equal(COMBINED_MULTI_MB, 564.4);

  const aligned = buildAlignedVocabArrays(
    ["<pad>", "▁Merhaba", "</s>", "<unk>"],
    [0, -2.5, 0, 0],
    { "</s>": 0, "<unk>": 1, "▁Merhaba": 2, "<pad>": 3 },
  );
  assert.deepEqual(aligned.newVocab, ["</s>", "<unk>", "▁Merhaba", "<pad>"]);
  assert.deepEqual(Array.from(aligned.newScores), [0, 0, -2.5, 0]);
  assert.equal(aligned.newMap.get("▁Merhaba"), 2);
  assert.equal(aligned.newMap.get("<unk>"), 1);

  assert.equal(clampNumBeams(0), 1);
  assert.equal(clampNumBeams(9), 4);
  assert.equal(clampMaxNewTokens(4), 16);
  assert.equal(clampMaxNewTokens(999), 512);
  assert.equal(clampRepetitionPenalty(0.5), 1.0);
  assert.equal(clampRepetitionPenalty(2.5), 1.5);

  const segs = splitEnglishSentences(
    "Dr. Yılmaz tested v3.7.5 on https://webai.show today. Latency fell to 18.4 ms! Does it work offline?\nYes, e.g. locally.",
    { maxChars: 260 },
  );
  assert.equal(segs.length, 4);
  assert.equal(segs[0], "Dr. Yılmaz tested v3.7.5 on https://webai.show today.");
  assert.equal(segs[1], "Latency fell to 18.4 ms!");
  assert.equal(segs[2], "Does it work offline?");
  assert.equal(segs[3], "Yes, e.g. locally.");

  const ortho = analyzeTurkishText(
    "Could we meet at İstanbul Galata Bridge tomorrow morning?",
    "Yarın sabah İstanbul'daki Galata Köprüsü'nde buluşabilir miyiz?",
  );
  assert.equal(ortho.yumusakG, 0);
  assert.equal(ortho.sCedilla, 1);
  assert.equal(ortho.dotlessI, 1);
  assert.equal(ortho.dottedCapI, 1);
  assert.equal(ortho.oUmlaut, 1);
  assert.equal(ortho.uUmlaut, 2);
  assert.equal(ortho.diacriticTotal, 6);
  assert.equal(ortho.interrogativeClitics, 1);
  assert.ok(ortho.agglutinatedWords.includes("İstanbul'daki"));
  assert.ok(ortho.agglutinatedWords.includes("buluşabilir"));

  const orthoAll7 = analyzeTurkishText(
    "Turkish special letters",
    "ağaçta ışık ve şemsiye ile öykü ve üzüm İstanbul",
  );
  assert.ok(orthoAll7.yumusakG >= 1);
  assert.ok(orthoAll7.sCedilla >= 1);
  assert.ok(orthoAll7.dotlessI >= 2);
  assert.ok(orthoAll7.dottedCapI >= 1);
  assert.ok(orthoAll7.oUmlaut >= 1);
  assert.ok(orthoAll7.uUmlaut >= 2);
  assert.ok(orthoAll7.cCedilla >= 1);

  const sp = summarizeSentencePieceTokens(
    [
      { id: 100, piece: "▁Artificial" },
      { id: 200, piece: "▁intelligence" },
      { id: 43741, piece: "</s>" },
    ],
    "Artificial intelligence",
  );
  assert.equal(sp.contentCount, 2);
  assert.equal(sp.specialCount, 1);
  assert.equal(sp.wordStartCount, 2);
  assert.equal(sp.fertility, 1);

  const m = computeTranslationMetrics({
    source: "From our houses",
    translation: "Evlerimizden",
    inTokens: 4,
    outTokens: 3,
    ms: 150,
  });
  assert.equal(m.srcWords, 3);
  assert.equal(m.tgtWords, 1);
  assert.equal(m.ortho.wordCompressionRatio, 0.33);

  const diff = computeWordDiff("İstanbul güzel bir şehirdir.", "İstanbul çok güzel bir şehirdir.");
  assert.equal(diff.identical, false);
  assert.ok(diff.bTokens.some((t) => t.kind === "changed" && t.text === "çok"));

  assert.equal(formatFloresLabel("eng_Latn"), "English (eng_Latn)");
  assert.equal(formatFloresLabel("tur_Latn"), "Turkish (tur_Latn)");

  const cleanShift = evaluateTurkishLanguageShift(
    [
      { label: "eng_Latn", score: 0.992 },
      { label: "tur_Latn", score: 0.001 },
    ],
    [
      { label: "tur_Latn", score: 0.995 },
      { label: "eng_Latn", score: 0.002 },
    ],
    "Artificial intelligence runs directly inside your browser.",
    "Yapay zeka doğrudan tarayıcınızda çalışır.",
  );
  assert.equal(cleanShift.verdict, "clean-tr-shift");
  assert.equal(cleanShift.srcEngPct, 99.2);
  assert.equal(cleanShift.tgtTurPct, 99.5);
  assert.equal(cleanShift.tgtEngLeakPct, 0.2);

  const leakShift = evaluateTurkishLanguageShift(
    [{ label: "eng_Latn", score: 0.99 }],
    [
      { label: "tur_Latn", score: 0.7 },
      { label: "eng_Latn", score: 0.22 },
    ],
    "Run npm build in dist.",
    "dist içinde npm build çalıştırın.",
  );
  assert.equal(leakShift.verdict, "english-leak");

  const copied = evaluateTurkishLanguageShift(
    [{ label: "eng_Latn", score: 0.98 }],
    [{ label: "eng_Latn", score: 0.98 }],
    "Browser Translation Studio",
    "Browser Translation Studio",
  );
  assert.equal(copied.verdict, "untranslated-copy");
});

test("CSV, Markdown, i18n tr.json, glossary quality flags, OWASP escaping, and JSON upstreamModel", () => {
  const csv = parseCsv(PRACTICAL_CSV_SAMPLE);
  assert.equal(csv.headers[csv.defaultTextCol], "english");
  assert.equal(csv.rows.length, 6);

  const raggedCsv = parseCsv('id,english\nr1,"Hello, ""world"""\nr2');
  assert.equal(raggedCsv.rows[0][1], 'Hello, "world"');
  assert.equal(raggedCsv.rows[1].length, 2);

  const mdItems = parseMarkdownItems(PRACTICAL_MD_SAMPLE);
  assert.equal(mdItems.length, 4);
  assert.equal(mdItems[0].prefix, "# ");

  const jsonItems = parseI18nJson(PRACTICAL_JSON_SAMPLE);
  assert.equal(jsonItems.length, 5);
  const trBundle = JSON.parse(
    formatI18nTurkishBundle(
      jsonItems.map((x) => ({ keyPath: x.keyPath, translation: `TR:${x.source}` })),
    ),
  );
  assert.equal(trBundle.app.title, "TR:Browser Translation Studio");

  const glossary = parseGlossaryText(PRACTICAL_GLOSSARY_SAMPLE);
  assert.equal(glossary.length, 5);
  const qOk = evaluateTurkishQualityFlags(
    "Offline mode stays on this device.",
    "Çevrimdışı mod bu cihazda kalır.",
    glossary,
  );
  assert.equal(qOk.status, "ok");
  assert.equal(qOk.matchedCount, 2);

  const qWarn = evaluateTurkishQualityFlags(
    "Version 3.7.5 reduces usage by 24.5%.",
    "Sürüm kullanımı azaltır.",
    glossary,
  );
  assert.equal(qWarn.status, "warn");
  assert.ok(qWarn.flags.includes("number-mismatch"));

  assert.equal(escapeCsvCell("=CMD()"), "'=CMD()");
  assert.equal(escapeCsvCell("+SUM(A1)"), "'+SUM(A1)");
  assert.equal(escapeCsvCell("-1+1"), "'-1+1");
  assert.equal(escapeCsvCell("@evil"), "'@evil");

  const ovCsv = formatOverviewCsv({
    segments: [{ source: "=1+1", translation: "eşittir", inTokens: 3, outTokens: 2, ms: 40 }],
  });
  assert.match(ovCsv, /'=1\+1/);

  const batchCsv = formatBatchCsv([
    {
      index: 0,
      key: "=k",
      source: "Offline cache",
      translation: "Çevrimdışı önbellek",
      quality: qOk,
      inTokens: 3,
      outTokens: 4,
      ms: 55,
    },
  ]);
  assert.match(batchCsv, /'=k/);

  const batchMd = formatBatchMarkdown([
    { index: 0, key: "nav.home", source: "Home", translation: "Ana Sayfa", quality: qOk, ms: 42 },
  ]);
  assert.match(batchMd, /Helsinki-NLP\/opus-mt-tc-big-en-tr/);

  const ovJson = JSON.parse(formatTranslationJson({ source: "Hello", translation: "Merhaba" }));
  assert.equal(ovJson.upstreamModel, "Helsinki-NLP/opus-mt-tc-big-en-tr");

  const bJson = JSON.parse(formatBatchJson({ completed: 1, total: 1, results: [] }));
  assert.equal(bJson.upstreamModel, "Helsinki-NLP/opus-mt-tc-big-en-tr");

  const mmCsv = formatLanguageShiftCsv([
    {
      presetId: "mm-browser-ai",
      sourceText: "Browser AI",
      turkishText: "Tarayıcı YZ",
      audit: {
        srcEngPct: 99,
        tgtTurPct: 98,
        tgtEngLeakPct: 0.4,
        shiftGainPct: 97,
        diacriticTotal: 1,
        verdict: "clean-tr-shift",
      },
      stage1Ms: 120,
      stage2Ms: 18,
    },
  ]);
  assert.match(mmCsv, /clean-tr-shift/);

  const mmJson = JSON.parse(
    formatLanguageShiftJson({
      presetId: "mm-browser-ai",
      sourceText: "Browser AI",
      turkishText: "Tarayıcı YZ",
      audit: { verdict: "clean-tr-shift" },
    }),
  );
  assert.equal(mmJson.upstreamModel, "Helsinki-NLP/opus-mt-tc-big-en-tr");
  assert.equal(mmJson.stage2.upstreamModel, "alexneakameni/language_detection");

  assert.equal(OVERVIEW_PRESETS.length, 5);
  assert.equal(BASICS_PRESETS.length, 3);
  assert.equal(BASICS_ABLATION_PRESETS.length, 3);
  assert.equal(WILD_STRESS_CASES.length, 6);
  assert.equal(MULTI_MODEL_PRESETS.length, 5);
});

class MockWorker {
  constructor(url) {
    this.url = String(url);
    this.listeners = new Map();
    this.sent = [];
    this.terminated = false;
  }
  addEventListener(type, fn) {
    if (!this.listeners.has(type)) this.listeners.set(type, []);
    this.listeners.get(type).push(fn);
  }
  emit(type, data) {
    for (const fn of this.listeners.get(type) || []) {
      fn(type === "message" ? { data } : data);
    }
  }
  postMessage(msg) {
    this.sent.push(msg);
  }
  terminate() {
    this.terminated = true;
  }
}

test("OpusEnTrEngine & MbertLangDetectClient lifecycle: FIFO, coalesced load, dispose, cancelBatch, and Retry", async () => {
  const workers = [];
  const engine = new OpusEnTrEngine({
    workerFactory: (url) => {
      const w = new MockWorker(url);
      workers.push(w);
      return w;
    },
  });

  const p1 = engine.load();
  const p2 = engine.load();
  assert.equal(workers.length, 1);
  assert.equal(workers[0].sent.length, 1);
  assert.equal(workers[0].sent[0].type, "load");

  workers[0].emit("message", { type: "ready", device: "wasm", dtype: "q8", sizeMB: 538.56 });
  await Promise.all([p1, p2]);
  assert.equal(engine.ready, true);

  // FIFO serialization: second translate waits until first resolves
  const t1 = engine.translate({ text: "First" });
  const t2 = engine.translate({ text: "Second" });
  assert.equal(workers[0].sent.filter((m) => m.type === "translate").length, 1);
  const id1 = workers[0].sent.find((m) => m.type === "translate").id;
  workers[0].emit("message", {
    type: "result",
    id: id1,
    translation: "Birinci",
    ms: 20,
    nanCount: 0,
  });
  const r1 = await t1;
  assert.equal(r1.translation, "Birinci");
  assert.equal(workers[0].sent.filter((m) => m.type === "translate").length, 2);
  const id2 = workers[0].sent.filter((m) => m.type === "translate")[1].id;
  workers[0].emit("message", {
    type: "result",
    id: id2,
    translation: "İkinci",
    ms: 25,
    nanCount: 0,
  });
  const r2 = await t2;
  assert.equal(r2.translation, "İkinci");

  // Batch cancel on queued job
  const b1 = engine.translateBatch({ items: ["One", "Two"] });
  const b2 = engine.translateBatch({ items: ["Three", "Four"] });
  engine.cancelBatch(b2.jobId);
  const b2Res = await b2.promise;
  assert.equal(b2Res.cancelled, true);

  // Dispose rejects pending caller with err.isDisposed = true and terminates worker
  let caughtDispose = null;
  const pendingP = b1.promise.catch((e) => {
    caughtDispose = e;
  });
  engine.dispose("Test release");
  await pendingP;
  assert.equal(caughtDispose?.isDisposed, true);
  assert.equal(workers[0].terminated, true);
  assert.equal(engine.ready, false);

  // Retry after fatal error spawns a fresh worker
  const retryLoad = engine.load();
  assert.equal(workers.length, 2);
  workers[1].emit("error", { message: "Simulated crash" });
  await assert.rejects(retryLoad, /Simulated crash/);
  assert.equal(engine.ready, false);

  const recoverLoad = engine.load();
  assert.equal(workers.length, 3);
  workers[2].emit("message", { type: "ready", device: "wasm", dtype: "q8", sizeMB: 538.56 });
  await recoverLoad;
  assert.equal(engine.ready, true);

  // Stage 2 MbertLangDetectClient lifecycle
  const s2Workers = [];
  const s2 = new MbertLangDetectClient({
    workerFactory: (url) => {
      const w = new MockWorker(url);
      s2Workers.push(w);
      return w;
    },
  });
  const s2Load = s2.load();
  assert.match(s2Workers[0].url, /mbert-language-detection\/worker\.js$/);
  s2Workers[0].emit("message", { type: "ready", device: "wasm" });
  await s2Load;
  const detP = s2.detect("Merhaba dünya");
  const detId = s2Workers[0].sent.find((m) => m.type === "run").id;
  s2Workers[0].emit("message", {
    type: "result",
    id: detId,
    scores: [{ label: "tur_Latn", score: 0.99 }],
    ms: 12,
  });
  const detRes = await detP;
  assert.equal(detRes.scores[0].label, "tur_Latn");
  s2.dispose("Release S2");
  assert.equal(s2Workers[0].terminated, true);
});

test("worker.js and all 5 HTML/CSS routes obey strict repo invariants, vm.Script show-code balance, and conformance schema", () => {
  const workerSrc = fs.readFileSync(
    path.join(ROOT, "models/opus-mt-tc-big-en-tr/worker.js"),
    "utf8",
  );
  assert.match(
    workerSrc,
    /import\s+\{\s*TRANSFORMERS_URL\s*\}\s+from\s+"\.\.\/\.\.\/lib\/webai\.js"/,
  );
  assert.doesNotMatch(workerSrc, /cdn\.jsdelivr\.net\/npm\/@huggingface\/transformers@/);
  assert.match(workerSrc, /const reqDisposeEpoch = disposeEpoch/);
  assert.match(workerSrc, /disposeEpoch \+= 1;\s*loadEpoch \+= 1;/);
  assert.match(workerSrc, /oldPipe\.dispose\?\.\(\)/);
  assert.match(workerSrc, /oldPipe\.model\?\.\s*dispose\?\.\(\)/);
  assert.match(workerSrc, /err\.cancelledByEpoch = true/);
  assert.match(workerSrc, /device:\s*"wasm"/);
  assert.match(workerSrc, /dtype:\s*"q8"/);

  const cssSrc = fs.readFileSync(
    path.join(ROOT, "models/opus-mt-tc-big-en-tr/opus-entr.css"),
    "utf8",
  );
  assert.doesNotMatch(cssSrc, /#[0-9a-fA-F]{3,8}\b/);
  assert.doesNotMatch(cssSrc, /var\(--(?:ok|err)\b/);
  assert.match(cssSrc, /\[hidden\]\s*\{\s*display:\s*none\s*!important;\s*\}/);

  const routes = [
    "models/opus-mt-tc-big-en-tr/index.html",
    "models/opus-mt-tc-big-en-tr/basics/index.html",
    "models/opus-mt-tc-big-en-tr/practical/index.html",
    "models/opus-mt-tc-big-en-tr/wild/index.html",
    "models/opus-mt-tc-big-en-tr/multi-model/index.html",
  ];

  for (const rel of routes) {
    const htmlPath = path.join(ROOT, rel);
    const html = fs.readFileSync(htmlPath, "utf8");
    assert.doesNotMatch(html, /\.innerHTML\b/, `${rel}: forbidden .innerHTML`);
    assert.doesNotMatch(html, /var\(--(?:ok|err)\b/, `${rel}: forbidden --ok/--err token`);
    assert.match(html, /createModelLoader/, `${rel}: must adopt createModelLoader`);
    assert.match(
      html,
      /role="status"[^>]*aria-live="polite"|aria-live="polite"[^>]*role="status"/,
      `${rel}: accessible status region`,
    );

    const showCodes = [...html.matchAll(/<details\b[^>]*class="show-code"[^>]*>/g)];
    assert.ok(showCodes.length >= 2, `${rel}: expected >=2 show-code panels`);
    for (const m of showCodes) {
      const tag = m[0];
      const srcMatch = tag.match(/data-src="([^"]+)"/);
      const linesMatch = tag.match(/data-lines="(\d+)-(\d+)"/);
      assert.ok(srcMatch && linesMatch, `${rel}: show-code missing data-src or data-lines`);
      const targetFile = path.resolve(path.dirname(htmlPath), srcMatch[1]);
      const allLines = fs.readFileSync(targetFile, "utf8").split("\n");
      const from = Number(linesMatch[1]);
      const to = Number(linesMatch[2]);
      assert.ok(
        from >= 1 && to <= allLines.length && from <= to,
        `${rel}: invalid data-lines ${from}-${to}`,
      );
      const slice = allLines.slice(from - 1, to).join("\n").replace(/^export\s+/gm, "");
      assert.doesNotThrow(
        () => new vm.Script(slice),
        `${rel}: vm.Script syntax error in ${srcMatch[1]}:${from}-${to}`,
      );
    }

    for (const hrefMatch of html.matchAll(/\bhref\s*=\s*"([^"]+)"/g)) {
      const href = hrefMatch[1].trim();
      if (!href || href.startsWith("#") || /^[a-zA-Z][a-zA-Z0-9+.-]*:/.test(href)) continue;
      const clean = href.split("#")[0].split("?")[0];
      if (!clean) continue;
      const resolved = path.resolve(path.dirname(htmlPath), clean);
      const target = fs.existsSync(resolved) && fs.statSync(resolved).isDirectory()
        ? path.join(resolved, "index.html")
        : resolved;
      assert.ok(fs.existsSync(target), `${rel}: broken relative href "${href}" -> ${target}`);
    }
  }

  const mmHtml = fs.readFileSync(
    path.join(ROOT, "models/opus-mt-tc-big-en-tr/multi-model/index.html"),
    "utf8",
  );
  const packIdx = mmHtml.indexOf("<div data-model-pack></div>");
  const stageIdx = mmHtml.indexOf('<div class="stage-cards">');
  assert.ok(
    packIdx > 0 && stageIdx > packIdx,
    "multi-model: <div data-model-pack></div> must precede .stage-cards",
  );
  assert.match(mmHtml, /createModelPack/);
  assert.match(mmHtml, /s1ReleasedAt\s*=\s*-Infinity/);
  assert.match(mmHtml, /s2ReleasedAt\s*=\s*-Infinity/);
  assert.match(mmHtml, /siblingLoader\?\.getSnapshot\?\.\(\)/);

  const basicsHtml = fs.readFileSync(
    path.join(ROOT, "models/opus-mt-tc-big-en-tr/basics/index.html"),
    "utf8",
  );
  assert.match(
    basicsHtml,
    /Arm A \$\{a\.inTokens\}→\$\{a\.outTokens\} tok \(\$\{a\.metrics\.ortho\.agglutinatedCount\} agglutinated\) vs Arm B \$\{b\.inTokens\}→\$\{b\.outTokens\} tok \(\$\{b\.metrics\.ortho\.agglutinatedCount\} agglutinated/,
    "basics: ablationStatus must report Arm B agglutinatedCount separately from Arm A",
  );

  const practicalHtml = fs.readFileSync(
    path.join(ROOT, "models/opus-mt-tc-big-en-tr/practical/index.html"),
    "utf8",
  );
  assert.doesNotMatch(
    practicalHtml,
    /\bescapeCsvCell\b/,
    "practical: must not keep unused escapeCsvCell import",
  );
  assert.match(
    practicalHtml,
    /rawCol === "" \? -1 : Number\(rawCol\)/,
    "practical: must treat empty colSelect.value as unset (-1) so defaultTextCol wins",
  );
  assert.match(
    practicalHtml,
    /function cancelActiveBatchState\(\)[\s\S]*engine\.cancelBatch\(activeJobId\)/,
    "practical: must cancel active worker batch via cancelActiveBatchState()",
  );
  assert.match(
    practicalHtml,
    /refreshParsedState\(\{ preserveStatus: true, resetColumn: true \}\)/,
    "practical: handleFiles must reset column selection to defaultTextCol on newly uploaded CSVs",
  );

  const suite = JSON.parse(
    fs.readFileSync(path.join(ROOT, "models/opus-mt-tc-big-en-tr/conformance.json"), "utf8"),
  );
  assert.deepEqual(validateSuite(suite), []);

  const critiquePath = path.join(ROOT, "models/opus-mt-tc-big-en-tr/_questions.json");
  if (fs.existsSync(critiquePath)) {
    const critique = JSON.parse(fs.readFileSync(critiquePath, "utf8"));
    assert.deepEqual(validateCritique(critique), []);
  }
});
