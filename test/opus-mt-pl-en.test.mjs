// Unit, SRT/CSV/JSON/TMX/Markdown/i18n export sanitization, glossary & Polish morphology diagnostics,
// 9-diacritic ablation & cluster checks, false-friend & zł/USD trap grading, numeric parity, BLEU/chrF,
// worker FIFO/lifecycle, drop/paste wiring, STAGE_PATTERNS / NON_LITERAL_STAGE_PATTERNS, and
// static-contract tests for models/opus-mt-pl-en/. Browser-free, network-free.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  analyzePolishMorphology,
  BASICS_PRESETS,
  BENCHMARKS,
  clampLengthPenalty,
  clampMaxNewTokens,
  clampNumBeams,
  COMBINED_FIRST_VISIT_MB,
  COMBINED_MULTI_MB,
  computeBleuChrfMetrics,
  computeNumericParity,
  computeTranslationMetrics,
  computeWordDiff,
  CONFIG_BYTES,
  DECODER_BYTES,
  DEVICE,
  DIACRITIC_ABLATION_PAIRS,
  DTYPE,
  ENCODER_BYTES,
  escapeCsvCell,
  escapeMarkdownCell,
  escapeXml,
  evaluateFalseFriend,
  evaluateGlossaryHits,
  FALSE_FRIENDS,
  FIRST_VISIT_BYTES,
  FIRST_VISIT_MB,
  formatBatchCsv,
  formatBatchMarkdown,
  formatBatchTmx,
  formatI18nJson,
  formatSrt,
  formatTranslationJson,
  formatTranslationTxt,
  formatTriageCsv,
  formatTriageJson,
  formatTriageMarkdown,
  groupPiecesIntoWords,
  LICENSE_NAME,
  MODEL_MAX_LENGTH,
  MODEL_SIZE_MB,
  MODEL_TOTAL_BYTES,
  MODEL_VOCAB_SIZE,
  MULTI_MODEL_PRESETS,
  ONNX_REPO,
  OVERVIEW_PRESETS,
  PAD_TOKEN_ID,
  parseCsv,
  parseGlossaryText,
  parseJsonBatch,
  parsePlainBatch,
  parseSrt,
  POLISH_WORD_PROBES,
  PRACTICAL_CSV_SAMPLE,
  PRACTICAL_GLOSSARY_SAMPLE,
  PRACTICAL_JSON_SAMPLE,
  PRACTICAL_SRT_SAMPLE,
  PRACTICAL_TXT_SAMPLE,
  RUNTIME,
  sanitizeSrtBody,
  SLUG,
  splitPolishSentences,
  STAGE2_DTYPE,
  STAGE2_LICENSE,
  STAGE2_ONNX_BYTES,
  STAGE2_ONNX_REPO,
  STAGE2_SIZE_MB,
  STAGE2_UPSTREAM_MODEL,
  stripPolishDiacritics,
  TASK,
  TOKENIZER_BYTES,
  UPSTREAM_MODEL,
  WILD_STRESS_PROBES,
} from "../models/opus-mt-pl-en/opus-pl-core.mjs";
import {
  DistilBertSst2Client,
  OpusPlEnEngine,
  wireDropZone,
  wirePasteTextOrFile,
} from "../models/opus-mt-pl-en/opus-pl-client.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");
const MODEL_DIR = path.join(ROOT, "models/opus-mt-pl-en");

const STAGE_PATTERNS = [
  /\bmodelId\s*:\s*["'`]([A-Za-z0-9_-]+\/[A-Za-z0-9_.-]+)["'`]/g,
  /\bmodel\s*:\s*["'`]([A-Za-z0-9_-]+\/[A-Za-z0-9_.-]+)["'`]/g,
  /\bpipeline\(\s*["'`][^"'`]*["'`]\s*,\s*["'`]([A-Za-z0-9_-]+\/[A-Za-z0-9_.-]+)["'`]/g,
  /\bfrom_?pretrained\(\s*["'`]([A-Za-z0-9_-]+\/[A-Za-z0-9_.-]+)["'`]/gi,
];

const NON_LITERAL_STAGE_PATTERNS = [
  /\bpipeline\s*\(\s*["'`][^"'`]*["'`]\s*,\s*(?!["'`)\s])/g,
  /(?<![\w$-])modelId\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
  /(?<![\w$-])model\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
  /\bfrom_?pretrained\s*\(\s*(?!["'`)\s])/gi,
];

function blankNonScript(src) {
  const keep = new Uint8Array(src.length);
  const re = /<script\b[^>]*>([\s\S]*?)<\/script\s*>/gi;
  let m;
  while ((m = re.exec(src))) {
    if (m[1].length === 0) continue;
    const start = m.index + m[0].indexOf(m[1]);
    for (let i = start; i < start + m[1].length; i++) keep[i] = 1;
  }
  return src.split("").map((ch, i) => (keep[i] || ch === "\n" ? ch : " ")).join("");
}

function blankStringsAndComments(src) {
  const out = src.split("");
  const n = src.length;
  let i = 0;
  while (i < n) {
    const ch = src[i];
    if (ch === "/" && src[i + 1] === "/") {
      while (i < n && src[i] !== "\n") out[i++] = " ";
    } else if (ch === "/" && src[i + 1] === "*") {
      while (i < n && !(src[i] === "*" && src[i + 1] === "/")) {
        if (src[i] !== "\n") out[i] = " ";
        i++;
      }
      for (let k = 0; k < 2 && i < n; k++, i++) if (src[i] !== "\n") out[i] = " ";
    } else if (ch === '"' || ch === "'" || ch === "`") {
      const quote = ch;
      i++;
      while (i < n && src[i] !== quote) {
        if (quote !== "`" && src[i] === "\n") break;
        if (src[i] !== "\n") out[i] = " ";
        i++;
        if (src[i - 1] === "\\" && i < n) {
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
}

test("model metadata constants, exact ?blobs=true byte sizes, clamps, and curated 5-route presets", () => {
  assert.equal(SLUG, "opus-mt-pl-en");
  assert.equal(UPSTREAM_MODEL, "Helsinki-NLP/opus-mt-pl-en");
  assert.equal(ONNX_REPO, "Xenova/opus-mt-pl-en");
  assert.equal(TASK, "translation");
  assert.equal(DTYPE, "q8");
  assert.equal(DEVICE, "wasm");
  assert.equal(RUNTIME, "transformers.js");
  assert.equal(LICENSE_NAME, "Apache-2.0");

  assert.equal(ENCODER_BYTES, 52095390);
  assert.equal(DECODER_BYTES, 59402168);
  assert.equal(MODEL_TOTAL_BYTES, 111497558);
  assert.equal(MODEL_SIZE_MB, 111.5);
  assert.equal(TOKENIZER_BYTES, 6118576);
  assert.equal(CONFIG_BYTES, 2023);
  assert.equal(FIRST_VISIT_BYTES, 117618157);
  assert.equal(FIRST_VISIT_MB, 117.62);
  assert.equal(MODEL_VOCAB_SIZE, 63430);
  assert.equal(PAD_TOKEN_ID, 63429);
  assert.equal(MODEL_MAX_LENGTH, 512);
  assert.equal(BENCHMARKS.tatoebaBleu, 54.9);
  assert.equal(BENCHMARKS.tatoebaChrf, 0.701);

  assert.equal(STAGE2_UPSTREAM_MODEL, "distilbert/distilbert-base-uncased-finetuned-sst-2-english");
  assert.equal(STAGE2_ONNX_REPO, "Xenova/distilbert-base-uncased-finetuned-sst-2-english");
  assert.equal(STAGE2_DTYPE, "q8");
  assert.equal(STAGE2_ONNX_BYTES, 67581197);
  assert.equal(STAGE2_SIZE_MB, 67.58);
  assert.equal(STAGE2_LICENSE, "Apache-2.0");
  assert.equal(COMBINED_MULTI_MB, 179.08);
  assert.equal(COMBINED_FIRST_VISIT_MB, 185.91);

  assert.equal(clampNumBeams(99), 6);
  assert.equal(clampNumBeams(0), 1);
  assert.equal(clampLengthPenalty(3.5), 2.0);
  assert.equal(clampLengthPenalty(0.1), 0.5);
  assert.equal(clampMaxNewTokens(1024), 512);

  assert.equal(OVERVIEW_PRESETS.length, 5);
  assert.equal(BASICS_PRESETS.length, 4);
  assert.equal(POLISH_WORD_PROBES.length, 10);
  assert.equal(DIACRITIC_ABLATION_PAIRS.length, 4);
  assert.equal(FALSE_FRIENDS.length, 8);
  assert.equal(WILD_STRESS_PROBES.length, 6);
  assert.equal(MULTI_MODEL_PRESETS.length, 5);
});

test("splitPolishSentences, stripPolishDiacritics, analyzePolishMorphology, glossary hits, groupPiecesIntoWords, and computeTranslationMetrics", () => {
  const segs = splitPolishSentences(
    "Prof. dr hab. A. Nowak testował v3.7.5 (np. pamięć lokalna, itd.) dnia 29. listopada i zapytał: „Czy to działa?” Tak! Działa offline.",
    { maxChars: 260 },
  );
  assert.equal(segs.length, 3);
  assert.match(segs[0], /^Prof\. dr hab\. A\. Nowak.*„Czy to działa\?”$/);
  assert.equal(segs[1], "Tak!");
  assert.equal(segs[2], "Działa offline.");

  assert.equal(
    stripPolishDiacritics("Zażółć gęślą jaźń ĄĆĘŁŃÓŚŹŻ"),
    "Zazolc gesla jazn ACELNOSZZ",
  );

  const morph = analyzePolishMorphology(
    "Zażółć gęślą jaźń: współodpowiedzialność w Szczebrzeszynie kosztuje 149,50 zł.",
  );
  assert.equal(morph.diacriticCount, 14);
  assert.ok(morph.longWords.includes("współodpowiedzialność"));
  assert.ok(morph.longWords.includes("Szczebrzeszynie"));
  assert.ok(morph.digraphCount >= 4);
  assert.equal(morph.currencyCount, 1);

  const rules = parseGlossaryText(PRACTICAL_GLOSSARY_SAMPLE);
  assert.equal(rules.length, 5);
  const hits = evaluateGlossaryHits(
    "Wątek roboczy utrzymuje napisy i prywatność na urządzeniu.",
    "A Web Worker keeps subtitles and privacy on your browser.",
    rules,
  );
  assert.equal(hits.applicableCount, 4);
  assert.equal(hits.matchedCount, 3);
  assert.equal(hits.missedCount, 1);
  assert.equal(hits.missed[0].sourceTerm, "urządzeniu");

  const groups = groupPiecesIntoWords([
    { piece: "▁Chrzą" },
    { piece: "szcz" },
    { piece: "▁brzmi" },
    { piece: "</s>" },
  ]);
  assert.equal(groups.length, 2);
  assert.equal(groups[0].text, "Chrząszcz");
  assert.equal(groups[0].count, 2);
  assert.equal(groups[1].text, "brzmi");
  assert.equal(groups[1].count, 1);

  const metrics = computeTranslationMetrics({
    source: "Zażółć gęślą jaźń w Łodzi",
    translation: "Yellow the ego with a goose in Lodz",
    inTokens: 12,
    outTokens: 9,
    ms: 150,
  });
  assert.equal(metrics.srcWords, 5);
  assert.equal(metrics.tgtWords, 8);
  assert.equal(metrics.polish.diacriticCount, 10);
  assert.equal(metrics.fertility, 2.4);
  assert.equal(metrics.tokensPerSec, 60);
});

test("computeWordDiff, computeNumericParity, computeBleuChrfMetrics, and evaluateFalseFriend", () => {
  const diff = computeWordDiff("The court issued a verdict", "The supreme court issued a verdict");
  assert.equal(diff.identical, false);
  assert.ok(diff.overlapRatio > 0.7);
  assert.equal(diff.bTokens.find((t) => t.text === "supreme")?.kind, "changed");

  const numOk = computeNumericParity(
    "Koszt wynosi 149,50 zł i 12,5% rabatu.",
    "The cost is 149.50 PLN and 12.5% discount.",
  );
  assert.equal(numOk.preservedPct, 100);
  assert.equal(numOk.tgtHallucinatedUsd, false);

  const numDrift = computeNumericParity(
    "Koszt wynosi 149,50 zł brutto.",
    "The cost is $14.50 gross.",
  );
  assert.equal(numDrift.preservedPct, 0);
  assert.equal(numDrift.tgtHallucinatedUsd, true);

  const bleu = computeBleuChrfMetrics(
    "The factory near Wroclaw opens tomorrow",
    "The factory near Wroclaw opens tomorrow",
  );
  assert.equal(bleu.wordOverlapPct, 100);
  assert.equal(bleu.bleuPct, 100);

  const avoided = evaluateFalseFriend(
    "Our new manager is very friendly and helpful.",
    FALSE_FRIENDS[0],
  );
  assert.equal(avoided.verdict, "avoided");
  const trapped = evaluateFalseFriend("Our new manager is very sympathetic.", FALSE_FRIENDS[0]);
  assert.equal(trapped.verdict, "trapped");
});

test("SRT, CSV, JSON, TXT, TMX, and OWASP formula-safe export formatting", () => {
  assert.equal(sanitizeSrtBody("linia 1\n\nlinia 2 ---> koniec"), "linia 1\nlinia 2 → koniec");
  const cues = parseSrt(PRACTICAL_SRT_SAMPLE);
  assert.equal(cues.length, 5);
  assert.equal(cues[0].timingLine, "00:00:01,000 --> 00:00:04,200");

  const outSrt = formatSrt(
    cues.map((c, idx) => ({ ...c, translation: `Cue ${idx + 1} --> test` })),
    { bilingual: true },
  );
  assert.ok(outSrt.includes("Cue 1 → test"));
  assert.ok(outSrt.includes("Witamy w przeglądarkowym tłumaczu OPUS-MT."));

  const csvParsed = parseCsv(PRACTICAL_CSV_SAMPLE);
  assert.equal(csvParsed.defaultTextCol, "pl_string");
  assert.equal(csvParsed.rows.length, 5);

  assert.equal(escapeCsvCell("=SUM(A1:A2)"), "'=SUM(A1:A2)");
  assert.equal(escapeCsvCell("  +cmd()"), "'  +cmd()");
  assert.equal(escapeCsvCell("-100"), "'-100");
  assert.equal(escapeCsvCell("@evil"), "'@evil");

  const batchCsv = formatBatchCsv(
    "csv",
    [{
      row: { id: "1", pl_string: "=1+1" },
      translation: "test",
      inTokens: 2,
      outTokens: 1,
      ms: 10,
    }],
    ["id", "pl_string"],
  );
  assert.ok(batchCsv.includes("'=1+1"));

  const jsonItems = parseJsonBatch(PRACTICAL_JSON_SAMPLE);
  assert.equal(jsonItems.length, 5);
  assert.equal(jsonItems[0].row.key, "app.title");

  const plainItems = parsePlainBatch(PRACTICAL_TXT_SAMPLE);
  assert.equal(plainItems.length, 3);

  const tmx = formatBatchTmx([{
    index: "1",
    sourceText: "Cześć & <świat>",
    translation: "Hello & <world>",
  }]);
  assert.ok(tmx.includes('srclang="pl"'));
  assert.ok(tmx.includes("&amp; &lt;świat&gt;"));
  assert.equal(escapeXml("a\u0000b"), "ab");

  const md = formatBatchMarkdown("txt", [{
    index: "1",
    sourceText: "A|B",
    translation: "C<D>",
    ms: 12,
  }]);
  assert.ok(md.includes("A\\|B"));
  assert.ok(md.includes("C&lt;D&gt;"));

  const jsonOut = JSON.parse(
    formatTranslationJson({
      route: "models/opus-mt-pl-en/",
      mode: "overview",
      items: [{ source: "Cześć", translation: "Hello" }],
      stats: { ms: 20 },
      numBeams: 1,
      maxNewTokens: 128,
    }),
  );
  assert.equal(jsonOut.upstreamModel, UPSTREAM_MODEL);

  const i18nOut = JSON.parse(
    formatI18nJson({
      route: "models/opus-mt-pl-en/practical/",
      mode: "json",
      items: [{ index: "1", row: { key: "app.title" }, sourceText: "Tytuł", translation: "Title" }],
      stats: { completed: 1 },
      numBeams: 1,
    }),
  );
  assert.equal(i18nOut.upstreamModel, UPSTREAM_MODEL);
  assert.equal(i18nOut.locales.pl["app.title"], "Tytuł");
  assert.equal(i18nOut.locales.en["app.title"], "Title");

  const txtOut = formatTranslationTxt([{ source: "Tak", translation: "Yes" }], { bilingual: true });
  assert.equal(txtOut, "[PL] Tak\n[EN] Yes\n");

  const triCsv = formatTriageCsv([
    {
      presetId: "t1",
      sourceText: "=bad",
      translation: "Broken",
      sst2Label: "NEGATIVE",
      sst2Score: 0.99,
      logitMargin: 5.4,
      triageAction: "Escalate Priority",
      numericParityPct: 100,
      tgtHallucinatedUsd: false,
      stage1Ms: 50,
      stage2Ms: 12,
    },
  ]);
  assert.ok(triCsv.includes("'=bad"));

  const triMd = formatTriageMarkdown([
    {
      presetId: "t1",
      sourceText: "Zepsuło się",
      translation: "It broke",
      sst2Label: "NEGATIVE",
      sst2Score: 0.99,
      logitMargin: 5.4,
      stage1Ms: 50,
      stage2Ms: 12,
    },
  ]);
  assert.ok(triMd.includes("NEGATIVE (99.0%)"));

  const triJson = JSON.parse(
    formatTriageJson({
      presetId: "t1",
      sourceText: "OK",
      translation: "OK",
      sst2Label: "POSITIVE",
      sst2Score: 0.95,
      probs: { POSITIVE: 0.95, NEGATIVE: 0.05 },
      rawLogits: [-1.5, 1.5],
      logitMargin: 3.0,
      entropyBits: 0.28,
      triageAction: "Positive / Praise",
      numericParity: { preservedPct: 100 },
      stage1Stats: { ms: 40 },
      stage2Stats: { ms: 10 },
    }),
  );
  assert.equal(triJson.stages[0].upstreamModel, UPSTREAM_MODEL);
  assert.equal(triJson.stages[1].upstreamModel, STAGE2_UPSTREAM_MODEL);
});

test("OpusPlEnEngine & DistilBertSst2Client FIFO queueing, coalesced load, stale error isolation, and dispose", async () => {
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
      const list = this.listeners.get(ev) || [];
      list.push(fn);
      this.listeners.set(ev, list);
    }
    postMessage(msg) {
      this.posted.push(msg);
    }
    emit(ev, data) {
      for (const fn of this.listeners.get(ev) || []) fn(data);
    }
    terminate() {
      this.terminated = true;
    }
  }

  const engine = new OpusPlEnEngine({ workerFactory: (url) => new FakeWorker(url) });
  const l1 = engine.load();
  const l2 = engine.load();
  assert.equal(workers.length, 1);
  assert.equal(workers[0].posted.filter((m) => m.type === "load").length, 1);

  workers[0].emit("message", { data: { type: "error", loadId: 999, message: "stale" } });
  assert.equal(workers[0].terminated, false);
  workers[0].emit("message", { data: { type: "error", loadId: 1, message: "HTTP 503" } });
  await assert.rejects(l1, /HTTP 503/);
  await assert.rejects(l2, /HTTP 503/);
  assert.equal(workers[0].terminated, true);

  const l3 = engine.load();
  assert.equal(workers.length, 2);
  workers[1].emit("message", { data: { type: "ready", loadId: 2, device: "wasm" } });
  await l3;
  assert.equal(engine.ready, true);

  const p1 = engine.translate({ text: "Jeden." });
  const p2 = engine.translate({ text: "Dwa." });
  assert.equal(workers[1].posted.filter((m) => m.type === "translate").length, 1);
  const firstId = workers[1].posted.find((m) => m.type === "translate").id;
  workers[1].emit("message", {
    data: {
      type: "result",
      id: firstId,
      translation: "One.",
      segments: [],
      metrics: {},
      nanCount: 0,
    },
  });
  assert.equal((await p1).translation, "One.");

  engine.dispose("user release");
  assert.equal(workers[1].terminated, true);
  assert.ok(workers[1].posted.some((m) => m.type === "dispose"));
  await assert.rejects(p2, (err) => err?.isDisposed === true);

  // DistilBertSst2Client reuses ../distilbert-base-uncased-finetuned-sst-2-english/worker.js protocol
  const sstWorkers = [];
  const sst = new DistilBertSst2Client({
    workerFactory: (url) => {
      const w = new FakeWorker(url);
      sstWorkers.push(w);
      return w;
    },
  });
  const sl = sst.load();
  sstWorkers[0].emit("message", { data: { type: "ready", device: "wasm" } });
  await sl;
  const sp1 = sst.classify("Great fast delivery!");
  const sstReq = sstWorkers[0].posted.find((m) => m.type === "classify");
  assert.equal(sstReq.text, "Great fast delivery!");
  sstWorkers[0].emit("message", {
    data: {
      type: "result",
      id: sstReq.id,
      topLabel: "POSITIVE",
      topScore: 0.999,
      byLabel: { POSITIVE: 0.999, NEGATIVE: 0.001 },
      rawLogits: { NEGATIVE: -3.4, POSITIVE: 3.5 },
      logitsArray: [-3.4, 3.5],
      logitMargin: 6.9,
      entropyBits: 0.01,
      tokenCount: 6,
      nanCount: 0,
      ms: 28,
      device: "wasm",
    },
  });
  const sstOut = await sp1;
  assert.equal(sstOut.topLabel, "POSITIVE");
  assert.equal(sstOut.nanCount, 0);

  const sp2 = sst.classify("Broken item");
  sst.dispose("Stage 2 released");
  assert.equal(sstWorkers[0].terminated, true);
  await assert.rejects(sp2, (err) => err?.isDisposed === true);
});

test("wireDropZone (no stopPropagation + capture cleanup) and wirePasteTextOrFile (defaultPrevented guard)", () => {
  const makeTarget = () => {
    const map = new Map();
    return {
      disabled: false,
      value: "",
      files: [],
      classList: {
        set: new Set(),
        add(c) {
          this.set.add(c);
        },
        remove(c) {
          this.set.delete(c);
        },
        contains(c) {
          return this.set.has(c);
        },
      },
      contains() {
        return false;
      },
      addEventListener(ev, fn, cap = false) {
        map.set(`${ev}:${Boolean(cap)}`, fn);
      },
      removeEventListener(ev, fn, cap = false) {
        map.delete(`${ev}:${Boolean(cap)}`);
      },
      emit(ev, payload, cap = false) {
        map.get(`${ev}:${Boolean(cap)}`)?.(payload);
      },
    };
  };

  const zone = makeTarget();
  const input = makeTarget();
  const win = makeTarget();
  const accepted = [];
  const rejected = [];

  const unsub = wireDropZone(zone, input, (files) => accepted.push(files), {
    multiple: true,
    onReject: (m) => rejected.push(m),
    win,
  });

  let prevented = false;
  let stopped = false;
  zone.emit("dragover", {
    preventDefault() {
      prevented = true;
    },
    stopPropagation() {
      stopped = true;
    },
  });
  assert.equal(prevented, true);
  assert.equal(stopped, false);
  assert.equal(zone.classList.contains("is-dragover"), true);

  win.emit("drop", {}, true);
  assert.equal(zone.classList.contains("is-dragover"), false);

  zone.emit("drop", {
    preventDefault() {},
    stopPropagation() {
      stopped = true;
    },
    dataTransfer: {
      files: [
        { name: "a.srt", type: "text/plain" },
        { name: "b.json", type: "application/json" },
      ],
    },
  });
  assert.equal(stopped, false);
  assert.equal(accepted.length, 1);
  assert.equal(accepted[0].length, 2);

  zone.emit("drop", {
    preventDefault() {},
    dataTransfer: { files: [{ name: "bad.png", type: "image/png" }] },
  });
  assert.equal(rejected.length, 1);
  unsub();

  const pastedTexts = [];
  const doc = { activeElement: { tagName: "BODY" } };
  const unsubPaste = wirePasteTextOrFile({
    onText: (t) => pastedTexts.push(t),
    win,
    doc,
  });
  win.emit("paste", {
    defaultPrevented: true,
    clipboardData: { files: [], getData: () => "ignored" },
  });
  assert.equal(pastedTexts.length, 0);

  win.emit("paste", {
    defaultPrevented: false,
    preventDefault() {},
    clipboardData: { files: [], getData: () => "Dzień dobry Warszawa" },
  });
  assert.deepEqual(pastedTexts, ["Dzień dobry Warszawa"]);
  unsubPaste();
});

test("all 5 routes, worker, client, CSS, and schemas pass static contracts, STAGE_PATTERNS, and pin hygiene", () => {
  const routes = [
    "index.html",
    "basics/index.html",
    "practical/index.html",
    "wild/index.html",
    "multi-model/index.html",
  ];
  const jsFiles = ["worker.js", "opus-pl-client.js", "opus-pl-core.mjs"];

  assert.equal(fs.existsSync(path.join(MODEL_DIR, "acceptance.json")), false);

  const css = fs.readFileSync(path.join(MODEL_DIR, "opus-pl.css"), "utf8");
  assert.equal(
    /#[0-9a-fA-F]{3,8}\b/.test(css),
    false,
    "opus-pl.css must not contain raw hex colors",
  );
  assert.equal(
    /--(?:ok|err)\b/.test(css),
    false,
    "opus-pl.css must use --good/--bad, not --ok/--err",
  );

  const workerSrc = fs.readFileSync(path.join(MODEL_DIR, "worker.js"), "utf8");
  assert.match(workerSrc, /from\s+["']\.\.\/\.\.\/lib\/webai\.js["']/);
  assert.equal(
    /@huggingface\/transformers@/.test(workerSrc),
    false,
    "worker.js must use shared lib/webai.js pin",
  );
  assert.match(workerSrc, /const\s+reqDisposeEpoch\s*=\s*disposeEpoch\s*;/);
  assert.equal((workerSrc.match(/disposeEpoch\s*\+=\s*1/g) || []).length, 1);

  const detectedStages = new Set();

  const jsonFiles = ["_questions.json", "conformance.json"];
  const TJS_VERSION_TOKEN_RE =
    /@huggingface\/transformers@([0-9]+\.[0-9]+\.[0-9]+[^/ \t"'<>`\n]*)/g;
  const checkTjsPinHygiene = (content, rel) => {
    TJS_VERSION_TOKEN_RE.lastIndex = 0;
    let m;
    while ((m = TJS_VERSION_TOKEN_RE.exec(content))) {
      assert.equal(
        m[1],
        "3.7.5",
        `${rel} has unauthorized or punctuation-suffixed transformers version token "${m[1]}"`,
      );
    }
  };

  for (const rel of jsonFiles) {
    checkTjsPinHygiene(fs.readFileSync(path.join(MODEL_DIR, rel), "utf8"), rel);
  }

  for (const rel of routes) {
    const htmlPath = path.join(MODEL_DIR, rel);
    const html = fs.readFileSync(htmlPath, "utf8");

    assert.match(html, /<main\s+id="content"\s+tabindex="-1">/);
    assert.match(html, /<nav\s+class="crumbs"/);
    assert.match(html, /<nav\s+class="ladder-nav"/);
    assert.match(html, /role="status"/);
    assert.match(html, /createModelLoader\(/);
    assert.equal(html.includes(".innerHTML"), false, `${rel} must not use .innerHTML`);
    assert.equal(/--(?:ok|err)\b/.test(html), false, `${rel} must not use --ok/--err`);
    checkTjsPinHygiene(html, rel);

    assert.match(html, /\bfunction\s+clearInputError\s*\(/, `${rel} missing clearInputError()`);

    if (rel === "basics/index.html") {
      assert.match(html, /\bbeamBusy\b/);
      assert.match(html, /\bmorphBusy\b/);
      assert.match(html, /\bablationBusy\b/);
      assert.match(html, /ablationBeamSelect[\s\S]{0,120}clearInputError\(/);
    }

    if (rel === "practical/index.html") {
      assert.match(html, /\$\("runBtn"\)\.disabled\s*=.*\bhasInputError\b/);
      assert.match(html, /glossaryInput[\s\S]{0,120}clearInputError\(/);
      assert.match(html, /beamSelect[\s\S]{0,120}clearInputError\(/);
      assert.match(html, /async\s+function\s+handleFiles[\s\S]*finally\s*\{/);
    }

    if (rel === "wild/index.html") {
      assert.match(html, /probeBeamSelect[\s\S]{0,120}clearInputError\(/);
      assert.match(html, /selectFalseFriend[\s\S]{0,120}clearInputError\(/);
    }

    if (rel === "multi-model/index.html") {
      assert.match(html, /<div\s+data-model-pack><\/div>\s*\n\s*<div\s+class="stage-cards">/);
      assert.match(html, /createModelPack\(/);
      assert.equal((html.match(/group:\s*false/g) || []).length, 2);
      assert.equal((html.match(/label:\s*["']Stage /g) || []).length, 2);
      assert.match(html, /getSnapshot/);
      assert.match(html, /s1ReleasedAt\s*=\s*-Infinity/);
      assert.match(html, /s2ReleasedAt\s*=\s*-Infinity/);
      assert.match(html, /snap\?\.operation/);
      assert.match(html, /op\s*===\s*["']releasing["']/);
      assert.match(html, /op\s*===\s*["']clearing["']/);
      assert.match(html, /snap\?\.isReleased\s*\|\|\s*st\s*===\s*["']released["']/);
      assert.match(
        html,
        /s1ReleasedAt\s*=\s*\/clear\/i\.test\(s1DisposeReason\)\s*\?\s*-Infinity\s*:\s*performance\.now\(\)/,
      );
      assert.match(
        html,
        /s2ReleasedAt\s*=\s*\/clear\/i\.test\(s2DisposeReason\)\s*\?\s*-Infinity\s*:\s*performance\.now\(\)/,
      );
      assert.match(html, /beamSelect[\s\S]{0,120}clearInputError\(/);
    }

    const showCodeRe = /<details\b([^>]*\bclass="show-code"[^>]*)>([\s\S]*?)<\/details>/g;
    let m;
    while ((m = showCodeRe.exec(html))) {
      assert.match(
        m[2],
        /<summary>[\s\S]+<\/summary>/,
        `${rel} show-code missing explicit <summary>`,
      );
      const srcMatch = m[1].match(/data-src="([^"]+)"/);
      const linesMatch = m[1].match(/data-lines="(\d+)-(\d+)"/);
      assert.ok(srcMatch && linesMatch, `${rel} show-code missing data-src or data-lines`);
      const targetAbs = path.resolve(path.dirname(htmlPath), srcMatch[1]);
      assert.ok(fs.existsSync(targetAbs), `${rel} show-code target missing: ${targetAbs}`);
      const targetLines = fs.readFileSync(targetAbs, "utf8").split("\n");
      const startLine = Number(linesMatch[1]);
      const endLine = Number(linesMatch[2]);
      assert.ok(
        startLine >= 1 && endLine <= targetLines.length,
        `${rel} show-code data-lines ${startLine}-${endLine} out of bounds (${targetLines.length}) for ${
          srcMatch[1]
        }`,
      );
      assert.equal(
        targetLines[endLine - 1].trim(),
        "}",
        `${rel} show-code data-lines ${startLine}-${endLine} must end on closing brace`,
      );
    }

    const scriptScan = blankStringsAndComments(blankNonScript(html));
    for (const re of NON_LITERAL_STAGE_PATTERNS) {
      re.lastIndex = 0;
      const hit = re.exec(scriptScan);
      assert.equal(hit, null, `NON_LITERAL_STAGE_PATTERNS hit in ${rel}: ${hit?.[0]}`);
    }
    for (const re of STAGE_PATTERNS) {
      re.lastIndex = 0;
      let sm;
      while ((sm = re.exec(html))) detectedStages.add(sm[1]);
    }
  }

  for (const rel of jsFiles) {
    const src = fs.readFileSync(path.join(MODEL_DIR, rel), "utf8");
    assert.equal(src.includes(".innerHTML"), false, `${rel} must not use .innerHTML`);
    assert.equal(/#[0-9a-fA-F]{3,8}\b/.test(src), false, `${rel} must not contain raw hex colors`);
    checkTjsPinHygiene(src, rel);
    const scan = blankStringsAndComments(src);
    for (const re of NON_LITERAL_STAGE_PATTERNS) {
      re.lastIndex = 0;
      const hit = re.exec(scan);
      assert.equal(hit, null, `NON_LITERAL_STAGE_PATTERNS hit in ${rel}: ${hit?.[0]}`);
    }
    for (const re of STAGE_PATTERNS) {
      re.lastIndex = 0;
      let sm;
      while ((sm = re.exec(src))) detectedStages.add(sm[1]);
    }
  }

  assert.deepEqual([...detectedStages].sort(), [
    "Xenova/distilbert-base-uncased-finetuned-sst-2-english",
    "Xenova/opus-mt-pl-en",
  ]);

  const suite = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(suite), []);
  assert.deepEqual(suite.identity, {
    hfId: "Helsinki-NLP/opus-mt-pl-en",
    task: "translation",
    backend: "wasm",
  });

  const critique = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "_questions.json"), "utf8"));
  assert.deepEqual(validateCritique(critique), []);
  for (const g of critique.followUpGoals) {
    assert.ok(["additive-demo", "targeted-fix"].includes(g.kind));
  }
});
