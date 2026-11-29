// Unit, SRT/CSV/JSON/TMX/Markdown/i18n export sanitization, Dutch orthography & glossary diagnostics,
// BLEU/chrF round-trip drift metrics, worker FIFO/lifecycle, drop/paste wiring, STAGE_PATTERNS /
// NON_LITERAL_STAGE_PATTERNS, vm.Script-balanced show-code, and static-contract tests for
// models/opus-mt-en-nl/. Browser-free, network-free.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";

import {
  analyzeDutchOrthography,
  BASICS_PRESETS,
  BENCHMARKS,
  calcTokensPerSec,
  clampLengthPenalty,
  clampMaxNewTokens,
  clampNumBeams,
  clampRepetitionPenalty,
  COMBINED_MULTI_MB,
  computeNumericParity,
  computeRoundTripMetrics,
  computeTranslationMetrics,
  computeWordDiff,
  DECODER_BYTES,
  DEVICE,
  DTYPE,
  ENCODER_BYTES,
  escapeCsvCell,
  escapeMarkdownCell,
  escapeXml,
  evaluateGlossaryHits,
  extractOverviewTextFromFile,
  FIRST_VISIT_BYTES,
  FIRST_VISIT_MB,
  formatBatchCsv,
  formatBatchMarkdown,
  formatBatchTmx,
  formatI18nJson,
  formatOverviewCsv,
  formatRoundTripCsv,
  formatRoundTripJson,
  formatRoundTripMarkdown,
  formatSrt,
  formatTranslationJson,
  formatTranslationTxt,
  groupPiecesIntoWords,
  LICENSE_NAME,
  MODEL_MAX_LENGTH,
  MODEL_SIZE_MB,
  MODEL_TOTAL_BYTES,
  MODEL_VOCAB_SIZE,
  MORPHOLOGY_PAIRS,
  MULTI_MODEL_PRESETS,
  ONNX_REPO,
  OVERVIEW_PRESETS,
  PAD_TOKEN_ID,
  parseCsv,
  parseGlossaryText,
  parseJsonBatch,
  parsePlainBatch,
  parseSrt,
  PRACTICAL_CSV_SAMPLE,
  PRACTICAL_GLOSSARY_SAMPLE,
  PRACTICAL_JSON_SAMPLE,
  PRACTICAL_SRT_SAMPLE,
  PRACTICAL_TXT_SAMPLE,
  RUNTIME,
  sanitizeSrtBody,
  SLUG,
  splitDutchSentences,
  splitEnglishSentences,
  STAGE2_DTYPE,
  STAGE2_LICENSE,
  STAGE2_ONNX_REPO,
  STAGE2_SIZE_MB,
  STAGE2_UPSTREAM_MODEL,
  TASK,
  UPSTREAM_MODEL,
  WILD_STRESS_PROBES,
} from "../models/opus-mt-en-nl/opus-en-nl-core.mjs";
import {
  BackTransNlEnClient,
  OpusEnNlEngine,
  wireDropZone,
  wirePasteTextOrFile,
} from "../models/opus-mt-en-nl/opus-en-nl.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");
const MODEL_DIR = path.join(ROOT, "models/opus-mt-en-nl");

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
        if (out[i] !== "\n") out[i] = " ";
        i++;
      }
      if (i < n) out[i++] = " ";
      if (i < n) out[i++] = " ";
    } else if (ch === '"' || ch === "'" || ch === "`") {
      const q = ch;
      i++;
      while (i < n && src[i] !== q) {
        if (q !== "`" && src[i] === "\n") break;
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

class FakeWorker {
  constructor(url) {
    this.url = String(url);
    this.posted = [];
    this.terminated = false;
    this.listeners = new Map();
  }
  addEventListener(type, fn) {
    if (!this.listeners.has(type)) this.listeners.set(type, new Set());
    this.listeners.get(type).add(fn);
  }
  removeEventListener(type, fn) {
    this.listeners.get(type)?.delete(fn);
  }
  postMessage(msg) {
    this.posted.push(msg);
  }
  emit(type, event) {
    for (const fn of this.listeners.get(type) || []) fn(event);
  }
  terminate() {
    this.terminated = true;
  }
}

test("grounded HF metadata, byte sizes, benchmarks, and parameter clamping", () => {
  assert.equal(SLUG, "opus-mt-en-nl");
  assert.equal(UPSTREAM_MODEL, "Helsinki-NLP/opus-mt-en-nl");
  assert.equal(ONNX_REPO, "Xenova/opus-mt-en-nl");
  assert.equal(TASK, "translation");
  assert.equal(DTYPE, "q8");
  assert.equal(DEVICE, "wasm");
  assert.equal(RUNTIME, "transformers.js");
  assert.equal(LICENSE_NAME, "Apache-2.0");
  assert.equal(ENCODER_BYTES, 53_937_565);
  assert.equal(DECODER_BYTES, 61_258_735);
  assert.equal(MODEL_TOTAL_BYTES, 115_196_300);
  assert.equal(MODEL_SIZE_MB, 115.2);
  assert.equal(FIRST_VISIT_BYTES, 121_631_416);
  assert.equal(FIRST_VISIT_MB, 121.63);
  assert.equal(MODEL_VOCAB_SIZE, 67_028);
  assert.equal(MODEL_MAX_LENGTH, 512);
  assert.equal(PAD_TOKEN_ID, 67_027);
  assert.equal(BENCHMARKS.tatoebaBleu, 57.1);
  assert.equal(BENCHMARKS.tatoebaChrf, 0.73);
  assert.equal(STAGE2_UPSTREAM_MODEL, "Helsinki-NLP/opus-mt-nl-en");
  assert.equal(STAGE2_ONNX_REPO, "Xenova/opus-mt-nl-en");
  assert.equal(STAGE2_DTYPE, "q8");
  assert.equal(STAGE2_SIZE_MB, 115.2);
  assert.equal(STAGE2_LICENSE, "Apache-2.0");
  assert.equal(COMBINED_MULTI_MB, 230.4);

  assert.equal(clampNumBeams(0), 1);
  assert.equal(clampNumBeams(99), 4);
  assert.equal(clampNumBeams("bad"), 1);
  assert.equal(clampRepetitionPenalty(0.2), 1.0);
  assert.equal(clampRepetitionPenalty(5), 1.6);
  assert.equal(clampRepetitionPenalty("bad"), 1.0);
  assert.equal(clampLengthPenalty(0.1), 0.5);
  assert.equal(clampLengthPenalty(9), 2.0);
  assert.equal(clampMaxNewTokens(4), 16);
  assert.equal(clampMaxNewTokens(2000), 512);
  assert.equal(calcTokensPerSec(50, 500), 100);
  assert.equal(calcTokensPerSec(0, 500), 0);

  assert.equal(OVERVIEW_PRESETS.length, 5);
  assert.equal(BASICS_PRESETS.length, 3);
  assert.equal(MORPHOLOGY_PAIRS.length, 4);
  assert.equal(WILD_STRESS_PROBES.length, 6);
  assert.equal(MULTI_MODEL_PRESETS.length, 5);
});

test("splitEnglishSentences and splitDutchSentences preserve abbreviations and decimals", () => {
  const en = "Dr. J. K. Jansen paid 3.14 euros in Utrecht, e.g. for snacks! Did he return home?";
  const enSegs = splitEnglishSentences(en);
  assert.equal(enSegs.length, 2);
  assert.match(enSegs[0], /^Dr\. J\. K\. Jansen paid 3\.14 euros/);
  assert.equal(enSegs[1], "Did he return home?");

  const nl = "Dhr. de Vries bezocht bijv. België op 12.5 km afstand. Was hij op tijd?";
  const nlSegs = splitDutchSentences(nl);
  assert.equal(nlSegs.length, 2);
  assert.match(nlSegs[0], /^Dhr\. de Vries/);
  assert.equal(nlSegs[1], "Was hij op tijd?");
});

test("analyzeDutchOrthography, computeTranslationMetrics, and SentencePiece grouping", () => {
  const dutch =
    "In België en Nederland bestuderen wetenschappers bacteriën, skiën en sociale verzekeringsmaatschappijen. Morgenochtend haal ik de fiets op.";
  const ortho = analyzeDutchOrthography(dutch);
  assert.ok(ortho.tremaCount >= 3, "counts ë/ï tremas");
  assert.ok(ortho.ijCount >= 1, "counts ij digraphs");
  assert.ok(ortho.compoundNouns.includes("verzekeringsmaatschappijen"));
  assert.ok(ortho.separableParticles.includes("op"));

  const formal = analyzeDutchOrthography("Bevestig uw reservering voor vrijdag.");
  assert.equal(formal.registerLabel, "u (formal)");
  const informal = analyzeDutchOrthography("Kun je me bellen als je aankomt?");
  assert.equal(informal.registerLabel, "je/jij (informal)");

  const m = computeTranslationMetrics({
    source: "Tomorrow morning I pick up the bicycle.",
    translation: "Morgenochtend haal ik de fiets op.",
    inTokens: 9,
    outTokens: 8,
    ms: 160,
  });
  assert.equal(m.tokensPerSec, 50);
  assert.ok(m.dutch.separableParticles.includes("op"));

  const grouped = groupPiecesIntoWords([
    { id: 10, piece: "▁verzekering" },
    { id: 11, piece: "s" },
    { id: 12, piece: "maatschappij" },
    { id: 13, piece: "en" },
    { id: 0, piece: "</s>" },
  ]);
  assert.equal(grouped.length, 1);
  assert.equal(grouped[0].text, "verzekeringsmaatschappijen");
  assert.equal(grouped[0].count, 4);
});

test("glossaries, SRT, JSON, TXT, ragged RFC 4180 CSV, OWASP CSV, TMX 1.4, and JSON exports", () => {
  const rules = parseGlossaryText(PRACTICAL_GLOSSARY_SAMPLE);
  assert.ok(rules.length >= 6);
  const ev = evaluateGlossaryHits(
    "Save offline translation in Utrecht",
    "Sla de offline vertaling op in Utrecht",
    rules,
  );
  assert.equal(ev.applicableCount, 4);
  assert.equal(ev.matchedCount, 3);

  const cues = parseSrt(PRACTICAL_SRT_SAMPLE);
  assert.equal(cues.length, 5);
  assert.equal(cues[0].timingLine, "00:00:01,200 --> 00:00:04,500");

  assert.equal(sanitizeSrtBody("Step 1 --> Step 2\n\n\nLine 2"), "Step 1 → Step 2\nLine 2");
  const srtOut = formatSrt([
    {
      index: "1",
      timingLine: "00:00:01,000 --> 00:00:02,000",
      sourceText: "Hi",
      translation: "Hoi --> dag",
    },
  ], { bilingual: true });
  assert.match(srtOut, /Hoi → dag\nHi/);

  const jsonItems = parseJsonBatch(PRACTICAL_JSON_SAMPLE);
  assert.equal(jsonItems.length, 5);
  assert.equal(jsonItems[0].metaSummary, "nav.overview");

  const txtItems = parsePlainBatch(PRACTICAL_TXT_SAMPLE);
  assert.equal(txtItems.length, 3);

  const csvParsed = parseCsv(PRACTICAL_CSV_SAMPLE);
  assert.equal(csvParsed.defaultTextCol, "en_string");
  assert.equal(csvParsed.rows.length, 5);

  const extractedCsv = extractOverviewTextFromFile("ui.csv", PRACTICAL_CSV_SAMPLE);
  assert.match(extractedCsv, /Sign in to your account/);
  const extractedJson = extractOverviewTextFromFile("bundle.json", PRACTICAL_JSON_SAMPLE);
  assert.match(extractedJson, /Save changes before leaving/);

  assert.equal(escapeCsvCell("=CMD()"), "'=CMD()");
  assert.equal(escapeCsvCell("  +1+1"), "'  +1+1");
  assert.equal(escapeCsvCell("-10"), "'-10");
  assert.equal(escapeCsvCell("@SUM"), "'@SUM");

  const ovCsv = formatOverviewCsv([{
    source: "=1+1",
    translation: "Twee",
    inTokens: 2,
    outTokens: 1,
    ms: 50,
  }]);
  assert.match(ovCsv, /^segment_index,en_source,nl_translation/);
  assert.match(ovCsv, /'=1\+1/);

  const emptyCsv = formatBatchCsv("csv", [], ["key", "en_string"]);
  assert.equal(emptyCsv.trim(), "key,en_string,nl_translation,in_tokens,out_tokens,ms");

  const tmx = formatBatchTmx([
    { index: "1", sourceText: "Save & exit", translation: "Opslaan & afsluiten\u0007" },
  ]);
  assert.match(tmx, /<tmx version="1\.4">/);
  assert.match(tmx, /xml:lang="nl"/);
  assert.match(tmx, /Opslaan &amp; afsluiten/);
  assert.equal(tmx.includes("\u0007"), false);

  assert.equal(escapeMarkdownCell("a | b\n<script>"), "a \\| b &lt;script&gt;");
  const md = formatBatchMarkdown("srt", [{
    index: "1",
    timingLine: "00:00",
    sourceText: "Hi",
    translation: "Hoi",
    ms: 40,
  }]);
  assert.match(md, /Helsinki-NLP\/opus-mt-en-nl/);

  const jsonExport = JSON.parse(formatTranslationJson({
    route: "models/opus-mt-en-nl/",
    mode: "overview",
    items: [],
    stats: {},
    numBeams: 1,
    repetitionPenalty: 1.0,
    maxNewTokens: 256,
  }));
  assert.equal(jsonExport.upstreamModel, "Helsinki-NLP/opus-mt-en-nl");
  assert.equal("model" in jsonExport, false);

  const i18nExport = JSON.parse(formatI18nJson({
    route: "models/opus-mt-en-nl/practical/",
    mode: "json",
    items: [{ row: { key: "nav.home" }, sourceText: "Home", translation: "Startpagina" }],
    stats: {},
    numBeams: 1,
  }));
  assert.equal(i18nExport.upstreamModel, "Helsinki-NLP/opus-mt-en-nl");
  assert.equal(i18nExport.locales.nl["nav.home"], "Startpagina");
  assert.match(
    formatTranslationTxt([{ source: "Hi", translation: "Hoi" }], { bilingual: true }),
    /\[NL\] Hoi/,
  );
});

test("round-trip BLEU-4, chrF, numeric parity, and word diff", () => {
  const par = computeNumericParity("Log 45 ms and 99.9% on 2025", "Logged 45 ms and 99.9%");
  assert.equal(par.expectedCount, 3);
  assert.equal(par.matchedCount, 2);

  const rt = computeRoundTripMetrics(
    "Save your changes before leaving this page.",
    "Sla uw wijzigingen op voordat u deze pagina verlaat.",
    "Save your changes before leaving this page.",
  );
  assert.equal(rt.wordOverlapPct, 100);
  assert.equal(rt.bleuPct, 100);
  assert.equal(rt.chrfPct, 100);
  assert.equal(rt.verdict, "faithful");

  const rtCsv = formatRoundTripCsv([{
    presetId: "=bad",
    sourceText: "A",
    dutchText: "B",
    backText: "A",
    metrics: rt,
    stage1Ms: 50,
    stage2Ms: 60,
  }]);
  assert.match(rtCsv, /'=bad/);
  const rtMd = formatRoundTripMarkdown([{
    presetId: "p1",
    sourceText: "A",
    dutchText: "B",
    backText: "A",
    metrics: rt,
  }]);
  assert.match(rtMd, /opus-mt-nl-en/);
  const rtJson = JSON.parse(formatRoundTripJson({
    presetId: "p1",
    sourceText: "A",
    dutchText: "B",
    backText: "A",
    metrics: rt,
    stage1Stats: { ms: 50 },
    stage2Stats: { ms: 60 },
  }));
  assert.equal(rtJson.upstreamModel, "Helsinki-NLP/opus-mt-en-nl");
});

test("OpusEnNlEngine and BackTransNlEnClient FIFO queues, batch cancel, NaN checks, and dispose", async () => {
  const workers = [];
  const engine = new OpusEnNlEngine({
    workerFactory: (url) => {
      const w = new FakeWorker(url);
      workers.push(w);
      return w;
    },
  });

  const loadP = engine.load();
  assert.equal(workers.length, 1);
  assert.equal(workers[0].posted[0].type, "load");
  workers[0].emit("message", {
    data: {
      type: "ready",
      loadId: workers[0].posted[0].loadId,
      device: "wasm",
      dtype: "q8",
      sizeMB: 115.2,
    },
  });
  await loadP;

  const t1 = engine.translate({ text: "Hello", repetitionPenalty: 1.2 });
  const t2 = engine.translate({ text: "Goodbye" });
  const req1 = workers[0].posted.find((m) => m.type === "translate" && m.payload.text === "Hello");
  assert.ok(req1);
  assert.equal(
    workers[0].posted.filter((m) => m.type === "translate").length,
    1,
    "FIFO sends 1 in-flight at a time",
  );

  workers[0].emit("message", {
    data: {
      type: "result",
      id: req1.id,
      translation: "Hallo",
      inTokens: 2,
      outTokens: 2,
      ms: 50,
      nanCount: 0,
    },
  });
  assert.equal((await t1).translation, "Hallo");

  const req2 = workers[0].posted.find((m) =>
    m.type === "translate" && m.payload.text === "Goodbye"
  );
  assert.ok(req2);
  workers[0].emit("message", {
    data: {
      type: "result",
      id: req2.id,
      translation: "Tot ziens",
      inTokens: 2,
      outTokens: 3,
      ms: 40,
      nanCount: 0,
    },
  });
  assert.equal((await t2).translation, "Tot ziens");

  // Batch cancel while queued behind an in-flight job
  const b1 = engine.translateBatch({ items: ["One", "Two"] });
  const b2 = engine.translateBatch({ items: ["Three", "Four"] });
  engine.cancelBatch(b2.jobId);
  const b2Res = await b2.promise;
  assert.equal(b2Res.cancelled, true);
  assert.equal(b2Res.completed, 0);

  engine.dispose("Test release");
  assert.equal(workers[0].terminated, true);
  assert.ok(workers[0].posted.some((m) => m.type === "dispose"));
  await assert.rejects(b1.promise, (err) => err?.isDisposed === true);

  // BackTransNlEnClient reusing ../opus-mt-nl-en/worker.js
  const btWorkers = [];
  const bt = new BackTransNlEnClient({
    workerFactory: (url) => {
      const w = new FakeWorker(url);
      btWorkers.push(w);
      return w;
    },
  });
  const bl = bt.load();
  assert.equal(btWorkers[0].posted[0].type, "load");
  assert.equal(btWorkers[0].posted[0].pair, "nl-en");
  btWorkers[0].emit("message", { data: { type: "ready", device: "wasm" } });
  await bl;

  const bp1 = bt.backTranslate("Wijzigingen opslaan. Pagina sluiten.");
  const r1 = btWorkers[0].posted.find((m) => m.type === "run");
  assert.equal(r1.pair, "nl-en");
  btWorkers[0].emit("message", {
    data: {
      type: "result",
      id: r1.id,
      translation: "Save changes.",
      inTokens: 3,
      outTokens: 3,
      ms: 40,
    },
  });
  await new Promise((r) => setTimeout(r, 0));
  const r2 = btWorkers[0].posted.filter((m) => m.type === "run")[1];
  assert.ok(r2);
  btWorkers[0].emit("message", {
    data: {
      type: "result",
      id: r2.id,
      translation: "Close page NaN.",
      inTokens: 3,
      outTokens: 3,
      ms: Number.NaN,
    },
  });
  const btRes = await bp1;
  assert.equal(btRes.translation, "Save changes. Close page NaN.");
  assert.equal(btRes.nanCount, 2, "detects non-finite ms and literal NaN in Stage 2 output");

  const bp2 = bt.backTranslate("Annuleren");
  bt.dispose("Stage 2 released");
  assert.equal(btWorkers[0].terminated, true);
  await assert.rejects(bp2, (err) => err?.isDisposed === true);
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
    clipboardData: { files: [], getData: () => "Hello Netherlands" },
  });
  assert.deepEqual(pastedTexts, ["Hello Netherlands"]);
  unsubPaste();
});

test("all 5 routes, worker, client, CSS, and schemas pass static contracts, vm.Script show-code, and pin hygiene", () => {
  const routes = [
    "index.html",
    "basics/index.html",
    "practical/index.html",
    "wild/index.html",
    "multi-model/index.html",
  ];
  const jsFiles = ["worker.js", "opus-en-nl.js", "opus-en-nl-core.mjs"];

  assert.equal(fs.existsSync(path.join(MODEL_DIR, "acceptance.json")), false);

  const css = fs.readFileSync(path.join(MODEL_DIR, "opus-en-nl.css"), "utf8");
  assert.match(css, /\[hidden\]\s*\{\s*display:\s*none\s*!important;\s*\}/);
  assert.equal(
    /#[0-9a-fA-F]{3,8}\b/.test(css),
    false,
    "opus-en-nl.css must not contain raw hex colors",
  );
  assert.equal(
    /--(?:ok|err)\b/.test(css),
    false,
    "opus-en-nl.css must use --good/--bad, not --ok/--err",
  );

  const workerSrc = fs.readFileSync(path.join(MODEL_DIR, "worker.js"), "utf8");
  const workerCode = blankStringsAndComments(workerSrc);
  assert.match(workerSrc, /from\s+["']\.\.\/\.\.\/lib\/webai\.js["']/);
  assert.equal(
    /@huggingface\/transformers@/.test(workerSrc),
    false,
    "worker.js must use shared lib/webai.js pin",
  );
  assert.match(workerCode, /const\s+reqDisposeEpoch\s*=\s*disposeEpoch\s*;/);
  assert.equal((workerCode.match(/disposeEpoch\s*\+=\s*1/g) || []).length, 1);

  const detectedStages = new Set();

  const jsonFiles = ["_questions.json", "conformance.json"];
  const TJS_VERSION_TOKEN_RE =
    /@huggingface\/transformers@([0-9]+\.[0-9]+\.[0-9]+[^/ \t"'<>`\n]*)/g;
  const checkTjsPinHygiene = (content, rel) => {
    TJS_VERSION_TOKEN_RE.lastIndex = 0;
    let m;
    while ((m = TJS_VERSION_TOKEN_RE.exec(content))) {
      assert.equal(m[1], "3.7.5", `${rel} has unauthorized transformers version "${m[1]}"`);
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
    assert.match(html, /clearInputError\(/);
    assert.equal(html.includes(".innerHTML"), false, `${rel} must not use .innerHTML`);
    assert.equal(/--(?:ok|err)\b/.test(html), false, `${rel} must not use --ok/--err`);
    checkTjsPinHygiene(html, rel);

    if (rel === "index.html") {
      assert.match(html, /renderDutchBox\(outBox,\s*"Translation failed\.",\s*true\)/);
    }

    if (rel === "basics/index.html") {
      assert.match(html, /\bbeamBusy\b/);
      assert.match(html, /\bablationBusy\b/);
      assert.match(
        html,
        /function selectBeamPreset[\s\S]*?beamSeq\+\+;\s*beamBusy = false;[\s\S]*?resetBeamOutputs\(\)/,
      );
      assert.match(
        html,
        /function selectAblationPreset[\s\S]*?ablationSeq\+\+;\s*ablationBusy = false;[\s\S]*?resetAblationOutputs\(\)/,
      );
      assert.match(html, /setStatus\("ablationStatus", `Model load failed:/);
    }

    if (rel === "practical/index.html") {
      assert.match(html, /\bcancelActiveBatchState\(/);
      assert.match(html, /rawCol\s*===\s*""|preserveCol\s*&&\s*rawCol/);
      assert.match(html, /if \(parsedData\) \{[\s\S]*?multiFileBadge/);
      assert.match(html, /it\.timingLine \|\| it\.metaSummary/);
    }

    if (rel === "multi-model/index.html") {
      assert.match(html, /<div\s+data-model-pack><\/div>\s*<div\s+class="stage-cards">/);
      assert.match(html, /createModelPack\(/);
      assert.equal((html.match(/group:\s*false/g) || []).length, 2);
      assert.equal((html.match(/id:\s*["']opus-mt-/g) || []).length, 2);
      assert.equal((html.match(/label:\s*["']Stage /g) || []).length, 2);
      assert.match(html, /getSnapshot\?\.\(\)/);
      assert.match(html, /s1ReleasedAt\s*=\s*-Infinity/);
      assert.match(html, /s2ReleasedAt\s*=\s*-Infinity/);
      assert.match(
        html,
        /function clearStage2[\s\S]*?sweepSnapshots = \[\];[\s\S]*?\$\("sweepWrap"\)\.hidden = true;/,
      );
      assert.match(
        html,
        /function clearStage2[\s\S]*?stage1Snapshot\.expansionPct[\s\S]*?stage1Snapshot\.nanCount/,
      );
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
      assert.ok(startLine >= 1 && endLine <= targetLines.length, `${rel} show-code out of bounds`);
      assert.equal(
        targetLines[endLine - 1].trim(),
        "}",
        `${rel} show-code must end on closing brace`,
      );
      const snippet = targetLines.slice(startLine - 1, endLine).join("\n").replace(
        /^export\s+/gm,
        "",
      );
      new vm.Script(snippet);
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
    "Xenova/opus-mt-en-nl",
    "Xenova/opus-mt-nl-en",
  ]);

  const suite = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(suite), []);
  assert.deepEqual(suite.identity, {
    hfId: "Helsinki-NLP/opus-mt-en-nl",
    task: "translation",
    backend: "wasm",
  });

  const critique = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "_questions.json"), "utf8"));
  assert.deepEqual(validateCritique(critique), []);
  for (const g of critique.followUpGoals) {
    assert.ok(["additive-demo", "targeted-fix"].includes(g.kind));
  }
});
