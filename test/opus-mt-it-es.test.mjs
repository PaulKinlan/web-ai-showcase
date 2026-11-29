import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  analyzeItalianSpanishText,
  BASICS_ABLATION_PRESETS,
  BASICS_PRESETS,
  COMBINED_MULTI_MB,
  computeTranslationMetrics,
  computeWordDiff,
  DECODER_BYTES,
  ENCODER_BYTES,
  escapeCsvCell,
  evaluateLanguageShift,
  formatBatchCsv,
  formatFloresLabel,
  formatI18nSpanishBundle,
  formatLanguageShiftCsv,
  formatLanguageShiftJson,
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
  PAD_TOKEN_ID,
  parseCsv,
  parseI18nJson,
  parseSrt,
  PRACTICAL_CSV_SAMPLE,
  PRACTICAL_JSON_SAMPLE,
  PRACTICAL_SRT_SAMPLE,
  sanitizeSrtText,
  splitItalianSentences,
  STAGE2_BYTES,
  STAGE2_MODEL_REPO,
  STAGE2_SIZE_MB,
  STAGE2_UPSTREAM_REPO,
  summarizeSentencePieceTokens,
  TATOEBA_BLEU,
  TATOEBA_CHRF,
  TOKENIZER_BYTES,
  UPSTREAM_REPO,
  WILD_STRESS_CASES,
} from "../models/opus-mt-it-es/opus-ites-core.mjs";
import { MbertLangDetectClient, OpusItEsEngine } from "../models/opus-mt-it-es/opus-ites-client.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");

/**
 * Strip JS comments, quoted strings, and regex literals so delimiter balance checks
 * verify real code braces/parens/brackets without false hits on regex character classes like /[)]/.
 */
function stripJsLiteralsAndComments(code) {
  let out = "";
  let i = 0;
  let prevNonWs = "";
  const n = code.length;
  while (i < n) {
    const ch = code[i];
    const next = code[i + 1] ?? "";
    // Line comment
    if (ch === "/" && next === "/") {
      i += 2;
      while (i < n && code[i] !== "\n") i++;
      continue;
    }
    // Block comment
    if (ch === "/" && next === "*") {
      i += 2;
      while (i < n && !(code[i] === "*" && code[i + 1] === "/")) i++;
      i += 2;
      continue;
    }
    // Single or double quoted string
    if (ch === "'" || ch === '"') {
      const quote = ch;
      i++;
      while (i < n && code[i] !== quote) {
        if (code[i] === "\\") i += 2;
        else i++;
      }
      i++;
      prevNonWs = "s";
      continue;
    }
    // Template literal (preserve ${...} expressions via recursive scan)
    if (ch === "`") {
      i++;
      while (i < n && code[i] !== "`") {
        if (code[i] === "\\") {
          i += 2;
        } else if (code[i] === "$" && code[i + 1] === "{") {
          i += 2;
          const exprStart = i;
          let depth = 1;
          while (i < n && depth > 0) {
            const c = code[i];
            if (c === "'" || c === '"') {
              const q = c;
              i++;
              while (i < n && code[i] !== q) i += code[i] === "\\" ? 2 : 1;
            } else if (c === "/" && (i === exprStart || "=(:,[!&|?{};\n".includes(code[i - 1]))) {
              i++;
              let inCls = false;
              while (i < n) {
                if (code[i] === "\\") {
                  i += 2;
                  continue;
                }
                if (code[i] === "[") inCls = true;
                else if (code[i] === "]") inCls = false;
                else if (code[i] === "/" && !inCls) break;
                i++;
              }
            } else if (c === "{") {
              depth++;
            } else if (c === "}") {
              depth--;
            }
            if (depth > 0) i++;
          }
          out += "(" + stripJsLiteralsAndComments(code.slice(exprStart, i)) + ")";
          i++;
        } else {
          i++;
        }
      }
      i++;
      prevNonWs = "s";
      continue;
    }
    // Regex literal heuristic after operators / delimiters
    if (
      ch === "/" &&
      (!prevNonWs || "=(:,[!&|?{};\n".includes(prevNonWs))
    ) {
      i++;
      let inClass = false;
      while (i < n) {
        if (code[i] === "\\") {
          i += 2;
          continue;
        }
        if (code[i] === "[") inClass = true;
        else if (code[i] === "]") inClass = false;
        else if (code[i] === "/" && !inClass) {
          i++;
          while (i < n && /[a-z]/i.test(code[i])) i++;
          break;
        }
        i++;
      }
      prevNonWs = "r";
      continue;
    }
    out += ch;
    if (!/\s/.test(ch)) prevNonWs = ch;
    i++;
  }
  return out;
}

function assertBalancedDelimiters(slice, label) {
  const cleaned = stripJsLiteralsAndComments(slice);
  let braces = 0;
  let parens = 0;
  let brackets = 0;
  for (const ch of cleaned) {
    if (ch === "{") braces += 1;
    else if (ch === "}") braces -= 1;
    else if (ch === "(") parens += 1;
    else if (ch === ")") parens -= 1;
    else if (ch === "[") brackets += 1;
    else if (ch === "]") brackets -= 1;
    assert.ok(
      braces >= 0 && parens >= 0 && brackets >= 0,
      `${label}: negative delimiter balance (braces=${braces}, parens=${parens}, brackets=${brackets})`,
    );
  }
  assert.equal(braces, 0, `${label}: unbalanced braces (${braces})`);
  assert.equal(parens, 0, `${label}: unbalanced parens (${parens})`);
  assert.equal(brackets, 0, `${label}: unbalanced brackets (${brackets})`);
}

test("metadata constants, Italian sentence splitter, Romance orthography analyzer, and FLORES-200 shift evaluator", () => {
  assert.equal(UPSTREAM_REPO, "Helsinki-NLP/opus-mt-it-es");
  assert.equal(MODEL_REPO, "Xenova/opus-mt-it-es");
  assert.equal(LICENSE_NAME, "Apache-2.0");
  assert.equal(ENCODER_BYTES, 49843102);
  assert.equal(DECODER_BYTES, 57132284);
  assert.equal(TOKENIZER_BYTES, 5711996);
  assert.equal(MODEL_TOTAL_BYTES, 112689405);
  assert.equal(MODEL_SIZE_MB, 112.69);
  assert.equal(MODEL_VOCAB_SIZE, 59031);
  assert.equal(MODEL_MAX_LENGTH, 512);
  assert.equal(PAD_TOKEN_ID, 59030);
  assert.equal(TATOEBA_BLEU, 61.2);
  assert.equal(TATOEBA_CHRF, 0.761);
  assert.equal(STAGE2_UPSTREAM_REPO, "alexneakameni/language_detection");
  assert.equal(STAGE2_MODEL_REPO, "onnx-community/language_detection-ONNX");
  assert.equal(STAGE2_BYTES, 25835310);
  assert.equal(STAGE2_SIZE_MB, 25.84);
  assert.equal(COMBINED_MULTI_MB, 138.53);

  // Abbreviation-safe & URL-safe Italian segmentation
  const segs = splitItalianSentences(
    "Il Dott. Rossi ha testato v3.7 su https://webai.show oggi. La latenza è scesa a 1.5 ms! Funziona offline?\nSì, ecc. bene.",
    { maxChars: 280 },
  );
  assert.equal(segs.length, 4);
  assert.equal(segs[0], "Il Dott. Rossi ha testato v3.7 su https://webai.show oggi.");
  assert.equal(segs[1], "La latenza è scesa a 1.5 ms!");
  assert.equal(segs[2], "Funziona offline?");
  assert.equal(segs[3], "Sì, ecc. bene.");

  // Italian -> Spanish diacritics & orthography analyzer
  const orthoClean = analyzeItalianSpanishText(
    "Perché l'università è più vicina alla città?",
    "¿Por qué la universidad está más cerca de la ciudad mañana?",
  );
  assert.equal(orthoClean.itAccents, 5);
  assert.equal(orthoClean.itElisions, 1);
  assert.equal(orthoClean.esAcutes, 3);
  assert.equal(orthoClean.esEnye, 1);
  assert.equal(orthoClean.esInverted, 1);
  assert.equal(orthoClean.tgtGraveLeak, 0);
  assert.match(orthoClean.orthoNote, /ñ \+ ¿\/¡/);

  const orthoLeak = analyzeItalianSpanishText("La città è grande.", "La città es grande.");
  assert.equal(orthoLeak.tgtGraveLeak, 1);
  assert.match(orthoLeak.orthoNote, /Warning/);

  // SentencePiece summary (59,031 shared Romance vocab, no >>lang<< control tag)
  const spSum = summarizeSentencePieceTokens(
    [
      { id: 120, piece: "▁Perché" },
      { id: 45, piece: "▁l" },
      { id: 8, piece: "'" },
      { id: 812, piece: "officina" },
      { id: 0, piece: "</s>" },
    ],
    "Perché l'officina",
  );
  assert.equal(spSum.contentCount, 4);
  assert.equal(spSum.specialCount, 1);
  assert.equal(spSum.wordStartCount, 2);
  assert.equal(spSum.unkCount, 0);
  assert.equal(spSum.fertility, 2);

  // Translation metrics & Spanish word diff
  const m = computeTranslationMetrics({
    source: "Il burro è fresco.",
    translation: "La mantequilla está fresca.",
    inTokens: 6,
    outTokens: 6,
    ms: 120,
  });
  assert.equal(m.srcWords, 4);
  assert.equal(m.tgtWords, 4);
  assert.ok(m.tokensPerSec >= 49);

  const diff = computeWordDiff("¿Dónde está la oficina?", "¿Dónde está el taller?");
  assert.equal(diff.identical, false);
  assert.ok(diff.aTokens.some((t) => t.kind === "changed" && t.text === "oficina?"));
  assert.ok(diff.bTokens.some((t) => t.kind === "changed" && t.text === "taller?"));

  // Stage 2 FLORES-200 Language-Shift & Leak Evaluator
  assert.equal(formatFloresLabel("ita_Latn"), "Italian (ita_Latn)");
  assert.equal(formatFloresLabel("spa_Latn"), "Spanish (spa_Latn)");

  const cleanShift = evaluateLanguageShift(
    [
      { label: "ita_Latn", score: 0.994 },
      { label: "spa_Latn", score: 0.002 },
    ],
    [
      { label: "spa_Latn", score: 0.991 },
      { label: "ita_Latn", score: 0.003 },
    ],
    "Il treno parte alle dieci.",
    "El tren sale a las diez.",
  );
  assert.equal(cleanShift.verdict, "clean-es-shift");
  assert.equal(cleanShift.srcItaPct, 99.4);
  assert.equal(cleanShift.tgtSpaPct, 99.1);
  assert.equal(cleanShift.tgtItaLeakPct, 0.3);
  assert.ok(cleanShift.shiftGainPct > 98);

  const leakShift = evaluateLanguageShift(
    [{ label: "ita_Latn", score: 0.98 }],
    [
      { label: "spa_Latn", score: 0.72 },
      { label: "ita_Latn", score: 0.24 },
    ],
    "Andiamo a prendere un caffè.",
    "Vamos a prendere un caffè.",
  );
  assert.equal(leakShift.verdict, "italian-leak");

  const copied = evaluateLanguageShift(
    [{ label: "ita_Latn", score: 0.95 }],
    [{ label: "ita_Latn", score: 0.95 }],
    "Stazione Centrale Milano",
    "Stazione Centrale Milano",
  );
  assert.equal(copied.verdict, "untranslated-copy");
});

test("SRT sanitization, CSV auto-column, i18n es.json bundle, OWASP formula escaping, and 0-row CSV headers", () => {
  const cues = parseSrt(PRACTICAL_SRT_SAMPLE);
  assert.equal(cues.length, 5);
  assert.equal(cues[0].timingLine, "00:00:01,000 --> 00:00:04,300");

  assert.equal(formatSrt([]), "");
  assert.equal(
    sanitizeSrtText("Hola\n\n99\n00:00:00,000 --> 00:00:01,000 ---> evil"),
    "Hola 99 00:00:00,000 -> 00:00:01,000 -> evil",
  );
  const srtOut = formatSrt(
    [
      {
        index: "1",
        timingLine: "00:00:01,000 --> 00:00:04,300",
        sourceText: "Buongiorno",
        translation: "Buenos días\n\n00:00:02,000 --> 00:00:03,000",
      },
    ],
    { bilingual: true },
  );
  assert.doesNotMatch(srtOut.split("\n")[2], /-->/);

  const parsedCsv = parseCsv(PRACTICAL_CSV_SAMPLE);
  assert.equal(parsedCsv.headers.length, 4);
  assert.equal(parsedCsv.rows.length, 5);
  assert.equal(parsedCsv.defaultTextCol, "it_copy");

  const i18nEntries = parseI18nJson(PRACTICAL_JSON_SAMPLE);
  assert.equal(i18nEntries.length, 8);
  const bundle = JSON.parse(
    formatI18nSpanishBundle([{ key: "nav.home", translation: "Todos los modelos" }]),
  );
  assert.equal(bundle["nav.home"], "Todos los modelos");

  // OWASP formula-injection defense
  assert.equal(escapeCsvCell("=SUM(A1:A5)"), "'=SUM(A1:A5)");
  assert.equal(escapeCsvCell("+1+1"), "'+1+1");
  assert.equal(escapeCsvCell("-cmd"), "'-cmd");
  assert.equal(escapeCsvCell('@HYPERLINK("x")'), '"\'@HYPERLINK(""x"")"');
  assert.equal(escapeCsvCell("  =cmd"), "'  =cmd");
  assert.equal(escapeCsvCell("\t=1"), "'\t=1");

  // Explicit headers on 0 rows
  assert.equal(
    formatBatchCsv("csv", [], ["key", "it_copy"]),
    "key,it_copy,es_translation,in_tokens,out_tokens,ms\r\n",
  );
  assert.equal(
    formatBatchCsv("srt", []),
    "cue_index,timing,it_source,es_translation,in_tokens,out_tokens,ms\r\n",
  );
  assert.equal(
    formatBatchCsv("json", []),
    "i18n_key,it_source,es_translation,in_tokens,out_tokens,ms\r\n",
  );

  const jsonOut = JSON.parse(
    formatTranslationJson({
      route: "models/opus-mt-it-es/practical/",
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

  const shiftCsv = formatLanguageShiftCsv([
    {
      presetId: "=EVIL",
      sourceText: "Ciao mondo",
      spanishText: "+Hola mundo",
      audit: {
        srcTop: { label: "ita_Latn" },
        srcItaPct: 99.1,
        tgtTop: { label: "spa_Latn" },
        tgtSpaPct: 98.8,
        tgtItaLeakPct: 0.4,
        shiftGainPct: 98.2,
        verdict: "clean-es-shift",
      },
      stage1Ms: 115,
      stage2Ms: 42,
    },
  ]);
  assert.match(shiftCsv, /'=EVIL/);
  assert.match(shiftCsv, /'\+Hola mundo/);
  const shiftJson = JSON.parse(formatLanguageShiftJson({ ok: true }));
  assert.equal(shiftJson.upstreamModel, UPSTREAM_REPO);
  assert.equal(shiftJson.stage2OnnxRepo, STAGE2_MODEL_REPO);
  assert.equal(shiftJson.stage2License, "MIT");

  assert.equal(OVERVIEW_PRESETS.length, 5);
  assert.equal(BASICS_PRESETS.length, 4);
  assert.equal(BASICS_ABLATION_PRESETS.length, 4);
  assert.equal(WILD_STRESS_CASES.length, 6);
  assert.equal(MULTI_MODEL_PRESETS.length, 5);
});

test("OpusItEsEngine & MbertLangDetectClient enforce coalesced load(), FIFO serialization, error teardown, cancelBatch, and dispose(isDisposed)", async () => {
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

  const engine = new OpusItEsEngine({ workerFactory: (url) => new FakeWorker(url) });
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
  workers[2].emit("message", { data: { type: "ready", device: "wasm", vocabSize: 59031 } });
  await l4;
  assert.equal(engine.ready, true);

  const streamed = [];
  const t1 = engine.translate({ text: "Buongiorno" }, { onStream: (s) => streamed.push(s) });
  const t2 = engine.translate({ text: "Grazie" });
  const runs = () => workers[2].posted.filter((m) => m.type === "translate");
  assert.equal(runs().length, 1);

  const firstId = runs()[0].id;
  workers[2].emit("message", { data: { type: "stream", id: firstId, text: "Buenos" } });
  assert.deepEqual(streamed, ["Buenos"]);
  workers[2].emit("message", { data: { type: "result", id: 99999, translation: "stale" } });
  assert.equal(runs().length, 1);

  workers[2].emit("message", {
    data: { type: "result", id: firstId, translation: "Buenos días." },
  });
  assert.equal((await t1).translation, "Buenos días.");
  assert.equal(runs().length, 2);
  workers[2].emit("message", {
    data: { type: "result", id: runs()[1].id, translation: "Gracias." },
  });
  assert.equal((await t2).translation, "Gracias.");

  const b1 = engine.translateBatch({ items: ["Uno", "Due"] });
  const b2 = engine.translateBatch({ items: ["Tre"] });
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

  // Stage 2 MbertLangDetectClient reusing ../mbert-language-detection/worker.js
  const lidWorkers = [];
  const lidClient = new MbertLangDetectClient({
    workerFactory: (url) => {
      const w = new FakeWorker(url);
      lidWorkers.push(w);
      return w;
    },
  });
  const ml = lidClient.load();
  assert.match(String(lidWorkers[0].url), /\/models\/mbert-language-detection\/worker\.js$/);
  lidWorkers[0].emit("message", { data: { type: "ready", device: "wasm" } });
  await ml;
  const det = lidClient.detect("Buenos días desde Madrid.");
  assert.equal(lidWorkers[0].posted[1].type, "run");
  assert.equal(lidWorkers[0].posted[1].text, "Buenos días desde Madrid.");
  lidClient.dispose("Stage 2 released");
  await assert.rejects(det, (err) => err.isDisposed === true);
  assert.equal(lidWorkers[0].terminated, true);
});

test("All 5 Opus-MT IT→ES routes pass pin hygiene, literal modelId, Apache-2.0 disclosure, zero hex, zero innerHTML, balanced Show-the-code bounds, and valid schemas", () => {
  const dir = path.join(ROOT, "models/opus-mt-it-es");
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

  const css = fs.readFileSync(path.join(dir, "opus-ites.css"), "utf8");
  assert.doesNotMatch(css, /#[0-9a-fA-F]{3,8}\b/, "opus-ites.css must have zero raw hex");
  assert.doesNotMatch(css, /var\(--(?:ok|err)\b/, "opus-ites.css must never use --ok/--err");
  assert.match(
    css,
    /\.ites-ctrl\[hidden\][\s\S]*?display:\s*none\s*;/,
    "opus-ites.css must preserve [hidden] display: none on .ites-ctrl",
  );
  assert.match(
    css,
    /\.ites-check-label\[hidden\][\s\S]*?display:\s*none\s*;/,
    "opus-ites.css must preserve [hidden] display: none on .ites-check-label",
  );

  const clientJs = fs.readFileSync(path.join(dir, "opus-ites-client.js"), "utf8");
  assert.doesNotMatch(
    clientJs,
    /#[0-9a-fA-F]{3,8}\b/,
    "opus-ites-client.js must have zero raw hex",
  );

  const worker = fs.readFileSync(path.join(dir, "worker.js"), "utf8");
  assert.match(worker, /import\s*\{\s*TRANSFORMERS_URL\s*\}\s*from\s*"\.\.\/\.\.\/lib\/webai\.js"/);
  assert.doesNotMatch(worker, /cdn\.jsdelivr\.net\/npm\/@huggingface\/transformers/);
  assert.match(worker, /pipelineFn\("translation",\s*"Xenova\/opus-mt-it-es"/);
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
    "models/opus-mt-it-es/index.html",
    "models/opus-mt-it-es/basics/index.html",
    "models/opus-mt-it-es/practical/index.html",
    "models/opus-mt-it-es/wild/index.html",
    "models/opus-mt-it-es/multi-model/index.html",
  ];
  for (const rel of routes) {
    const html = fs.readFileSync(path.join(ROOT, rel), "utf8");
    assert.match(html, /rel="canonical" href="https:\/\/webai\.show\/models\/opus-mt-it-es\//);
    assert.match(html, /public\/styles\.css/);
    assert.match(html, /<main\b/);
    assert.match(html, /<nav class="crumbs"/);
    assert.match(html, /class="ladder-nav"/);
    assert.match(html, /createModelLoader/);
    assert.match(html, /modelId:\s*"Xenova\/opus-mt-it-es"/);
    assert.match(html, /onDispose:/);
    assert.match(html, /Apache-2\.0/);
    assert.match(html, /clearInputError/);
    assert.doesNotMatch(html, /#[0-9a-fA-F]{3,8}\b/, `${rel} must contain zero raw hex`);
    assert.doesNotMatch(html, /\binst\.dispose\b/, `${rel} must call engine.dispose directly`);

    // Assert every <details class="show-code"> has valid bounds AND balanced braces/parens/brackets
    const routePath = path.join(ROOT, rel);
    const detailsBlocks = [...html.matchAll(/<details\b([^>]*class="show-code"[^>]*)>/g)];
    assert.ok(detailsBlocks.length >= 2, `${rel} must expose at least 2 show-code panels`);
    for (const m of detailsBlocks) {
      const attrs = m[1];
      const srcMatch = attrs.match(/data-src="([^"]+)"/);
      const linesMatch = attrs.match(/data-lines="(\d+)-(\d+)"/);
      assert.ok(srcMatch && linesMatch, `${rel} show-code must specify data-src and data-lines`);
      const targetFile = path.resolve(path.dirname(routePath), srcMatch[1]);
      const allLines = fs.readFileSync(targetFile, "utf8").split("\n");
      const start = Number(linesMatch[1]);
      const end = Number(linesMatch[2]);
      assert.ok(
        start >= 1 && end >= start && end <= allLines.length,
        `${rel} data-lines ${start}-${end} out of bounds (1..${allLines.length}) for ${
          srcMatch[1]
        }`,
      );
      const slice = allLines.slice(start - 1, end).join("\n");
      assert.equal(
        slice.trimEnd().endsWith("}"),
        true,
        `${rel} ${srcMatch[1]}:${start}-${end} must end on a complete closing brace`,
      );
      assertBalancedDelimiters(slice, `${rel} ${srcMatch[1]}:${start}-${end}`);
    }
  }

  for (const rel of ["index.html", "practical/index.html"]) {
    const html = fs.readFileSync(path.join(dir, rel), "utf8");
    assert.match(
      html,
      /<label class="ites-file-label">[\s\S]*?<input[\s\S]*?type="file"[\s\S]*?<\/label>/,
    );
    assert.match(html, /\{ capture: true \}/);
    assert.match(html, /if \(e\.defaultPrevented\) return;/);
    assert.match(html, /handleFiles/);
    assert.match(html, /readingSource/);
    assert.match(html, /hasInputError/);
  }
  const practicalHtml = fs.readFileSync(path.join(dir, "practical/index.html"), "utf8");
  assert.match(
    practicalHtml,
    /function setMode\b[\s\S]*?clearInputError\(\)/,
    "practical/index.html setMode() must call clearInputError()",
  );

  const multiHtml = fs.readFileSync(path.join(dir, "multi-model/index.html"), "utf8");
  assert.match(multiHtml, /<div data-model-pack><\/div>/);
  assert.match(multiHtml, /group:\s*false/);
  assert.match(multiHtml, /label:\s*"Opus-MT IT→ES"/);
  assert.match(multiHtml, /label:\s*"mBERT 201-Language Auditor"/);
  assert.match(multiHtml, /modelId:\s*"onnx-community\/language_detection-ONNX"/);
  assert.match(multiHtml, /s1ReleasedAt = -Infinity/);
  assert.match(multiHtml, /s2ReleasedAt = -Infinity/);
  assert.match(multiHtml, /getSnapshot\?\.\(\)/);
  assert.match(multiHtml, /err\?\.isDisposed/);

  // Check exact starting symbols of every Show-the-code slice
  const coreLines = fs.readFileSync(path.join(dir, "opus-ites-core.mjs"), "utf8").split("\n");
  const workerLines = worker.split("\n");
  const clientLines = clientJs.split("\n");

  const checkCodeStart = (htmlRel, srcPath, fileLines, expectedStartRe) => {
    const html = fs.readFileSync(path.join(dir, htmlRel), "utf8");
    const escaped = srcPath.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    const matches = [
      ...html.matchAll(
        new RegExp(`data-src="${escaped}"[\\s\\S]*?data-lines="(\\d+)-(\\d+)"`, "g"),
      ),
    ];
    assert.ok(matches.length > 0, `${htmlRel} must include Show the code for ${srcPath}`);
    assert.ok(
      matches.some((m) =>
        expectedStartRe.test(fileLines.slice(Number(m[1]) - 1, Number(m[2])).join("\n"))
      ),
      `${htmlRel} ${srcPath} must have a slice starting with ${expectedStartRe}`,
    );
  };

  checkCodeStart("index.html", "./worker.js", workerLines, /^async function runSingleTranslation/);
  checkCodeStart(
    "index.html",
    "./opus-ites-core.mjs",
    coreLines,
    /^export function splitItalianSentences/,
  );
  checkCodeStart(
    "basics/index.html",
    "../worker.js",
    workerLines,
    /^async function handleCompareBeams/,
  );
  checkCodeStart(
    "basics/index.html",
    "../worker.js",
    workerLines,
    /^async function handleAblatePairs/,
  );
  checkCodeStart(
    "practical/index.html",
    "../opus-ites-core.mjs",
    coreLines,
    /^export function sanitizeSrtText/,
  );
  checkCodeStart(
    "practical/index.html",
    "../opus-ites-core.mjs",
    coreLines,
    /^export function escapeCsvCell/,
  );
  checkCodeStart(
    "wild/index.html",
    "../opus-ites-core.mjs",
    coreLines,
    /^export function analyzeItalianSpanishText/,
  );
  checkCodeStart(
    "wild/index.html",
    "../worker.js",
    workerLines,
    /^export function inspectTokens/,
  );
  checkCodeStart(
    "multi-model/index.html",
    "../opus-ites-client.js",
    clientLines,
    /^export class MbertLangDetectClient/,
  );
  checkCodeStart(
    "multi-model/index.html",
    "../opus-ites-core.mjs",
    coreLines,
    /^export function evaluateLanguageShift/,
  );

  const suite = JSON.parse(fs.readFileSync(path.join(dir, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(suite), []);

  const critique = JSON.parse(fs.readFileSync(path.join(dir, "_questions.json"), "utf8"));
  assert.deepEqual(validateCritique(critique), []);
});
