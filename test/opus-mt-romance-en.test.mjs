// Unit, Romance language guesser, SRT/CSV/TMX/Markdown/i18n export sanitization, glossary &
// false-friend diagnostics, BLEU/chrF round-trip drift metrics, worker FIFO/lifecycle, drop/paste wiring,
// STAGE_PATTERNS / NON_LITERAL_STAGE_PATTERNS, and static-contract tests for models/opus-mt-romance-en/.
// Browser-free, network-free.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  ATTENTION_HEADS,
  BASICS_PRESETS,
  BENCHMARKS,
  calcTokensPerSec,
  clampLengthPenalty,
  clampMaxNewTokens,
  clampNumBeams,
  COMBINED_MULTI_MB,
  computeNumericParity,
  computeRoundTripMetrics,
  computeTranslationMetrics,
  computeWordDiff,
  D_MODEL,
  DECODER_BYTES,
  DECODER_LAYERS,
  detectRomanceLanguage,
  DEVICE,
  DTYPE,
  ENCODER_BYTES,
  ENCODER_LAYERS,
  escapeCsvCell,
  escapeMarkdownCell,
  escapeXml,
  evaluateFalseFriends,
  evaluateGlossaryHits,
  FIRST_VISIT_BYTES,
  FIRST_VISIT_MB,
  formatBatchCsv,
  formatBatchMarkdown,
  formatBatchTmx,
  formatDurationMs,
  formatI18nJson,
  formatRoundTripCsv,
  formatRoundTripJson,
  formatRoundTripMarkdown,
  formatSrt,
  formatSubwordPieces,
  formatTranslationJson,
  formatTranslationTxt,
  getRomanceLanguageMeta,
  groupPiecesIntoWords,
  hasStrayControlTag,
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
  parsePlainBatch,
  parseSrt,
  PRACTICAL_CSV_PRESET,
  PRACTICAL_GLOSSARY_PRESET,
  PRACTICAL_SRT_PRESET,
  PRACTICAL_TXT_PRESET,
  PREFIX_ABLATION_PROBES,
  ROMANCE_LANGUAGES,
  RUNTIME,
  sanitizeSrtBody,
  SLUG,
  SOURCE_LANGUAGE_VARIANTS,
  splitRomanceSentences,
  STAGE2_DTYPE,
  STAGE2_LICENSE,
  STAGE2_ONNX_REPO,
  STAGE2_SIZE_MB,
  STAGE2_UPSTREAM_MODEL,
  stripStrayControlTags,
  TASK,
  TOKENIZER_BYTES,
  UPSTREAM_MODEL,
  VOCAB_BYTES,
  WILD_STRESS_PROBES,
} from "../models/opus-mt-romance-en/romance-en-core.mjs";
import {
  OpusRomanceEnEngine,
  RoundTripEnRomanceClient,
  wireDropZone,
  wirePasteTextOrFile,
} from "../models/opus-mt-romance-en/romance-en.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");
const MODEL_DIR = path.join(ROOT, "models/opus-mt-romance-en");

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
  assert.equal(SLUG, "opus-mt-romance-en");
  assert.equal(UPSTREAM_MODEL, "Helsinki-NLP/opus-mt-ROMANCE-en");
  assert.equal(ONNX_REPO, "Xenova/opus-mt-ROMANCE-en");
  assert.equal(TASK, "translation");
  assert.equal(DTYPE, "q8");
  assert.equal(DEVICE, "wasm");
  assert.equal(RUNTIME, "transformers.js");
  assert.equal(LICENSE_NAME, "Apache-2.0");

  assert.equal(ENCODER_BYTES, 52_899_741);
  assert.equal(DECODER_BYTES, 60_212_803);
  assert.equal(MODEL_TOTAL_BYTES, 113_112_544);
  assert.equal(MODEL_SIZE_MB, 113.11);
  assert.equal(TOKENIZER_BYTES, 6_120_151);
  assert.equal(VOCAB_BYTES, 1_590_308);
  assert.equal(FIRST_VISIT_BYTES, 119_234_852);
  assert.equal(FIRST_VISIT_MB, 119.23);

  assert.equal(MODEL_VOCAB_SIZE, 65_001);
  assert.equal(PAD_TOKEN_ID, 65_000);
  assert.equal(MODEL_MAX_LENGTH, 512);
  assert.equal(ENCODER_LAYERS, 6);
  assert.equal(DECODER_LAYERS, 6);
  assert.equal(D_MODEL, 512);
  assert.equal(ATTENTION_HEADS, 8);
  assert.equal(BENCHMARKS.tatoebaFrEnBleu, 62.2);
  assert.equal(BENCHMARKS.tatoebaFrEnChrf, 0.75);
  assert.equal(SOURCE_LANGUAGE_VARIANTS.length, 48);
  assert.equal(ROMANCE_LANGUAGES.length, 7);

  assert.equal(STAGE2_UPSTREAM_MODEL, "Helsinki-NLP/opus-mt-en-ROMANCE");
  assert.equal(STAGE2_ONNX_REPO, "Xenova/opus-mt-en-ROMANCE");
  assert.equal(STAGE2_DTYPE, "q8");
  assert.equal(STAGE2_SIZE_MB, 113.1);
  assert.equal(STAGE2_LICENSE, "Apache-2.0");
  assert.equal(COMBINED_MULTI_MB, 226.21);

  assert.equal(clampNumBeams(99), 4);
  assert.equal(clampNumBeams(0), 1);
  assert.equal(clampLengthPenalty(3.5), 2.0);
  assert.equal(clampLengthPenalty(0.1), 0.5);
  assert.equal(clampMaxNewTokens(1024), 512);
  assert.equal(calcTokensPerSec(25, 250), 100);
  assert.equal(formatDurationMs(216), "216 ms");
  assert.equal(formatDurationMs(1420), "1.42 s");

  assert.equal(OVERVIEW_PRESETS.length, 7);
  assert.equal(BASICS_PRESETS.length, 4);
  assert.equal(PREFIX_ABLATION_PROBES.length, 3);
  assert.equal(WILD_STRESS_PROBES.length, 6);
  assert.equal(MULTI_MODEL_PRESETS.length, 5);
  assert.equal(getRomanceLanguageMeta("ca").stage2Tag, ">>ca<<");
});

test("detectRomanceLanguage identifies FR/ES/IT/PT/RO/CA/GL, mixed code-switching, and stray prefix tags", () => {
  assert.equal(detectRomanceLanguage(OVERVIEW_PRESETS[0].text).code, "fr");
  assert.equal(detectRomanceLanguage(OVERVIEW_PRESETS[1].text).code, "es");
  assert.equal(detectRomanceLanguage(OVERVIEW_PRESETS[2].text).code, "it");
  assert.equal(detectRomanceLanguage(OVERVIEW_PRESETS[3].text).code, "pt");
  assert.equal(detectRomanceLanguage(OVERVIEW_PRESETS[4].text).code, "ro");
  assert.equal(detectRomanceLanguage(OVERVIEW_PRESETS[5].text).code, "ca");
  assert.equal(detectRomanceLanguage(OVERVIEW_PRESETS[6].text).code, "gl");

  const mixed = detectRomanceLanguage(WILD_STRESS_PROBES[2].input);
  assert.equal(mixed.isMixed, true);
  assert.ok(mixed.candidates.length >= 2);

  assert.equal(hasStrayControlTag(">>fr<< Bonjour!"), true);
  assert.equal(hasStrayControlTag("Bonjour!"), false);
  assert.equal(stripStrayControlTags(">>fr<< Bonjour!"), "Bonjour!");
});

test("splitRomanceSentences, formatSubwordPieces, groupPiecesIntoWords, evaluateFalseFriends, and glossary hits", () => {
  const segs = splitRomanceSentences(
    "¡Hola! ¿Cómo está el Sr. Pérez? Le modèle coûte 113.11 MB. Tutto funziona bene.",
    { maxChars: 260 },
  );
  assert.deepEqual(segs, [
    "¡Hola!",
    "¿Cómo está el Sr. Pérez?",
    "Le modèle coûte 113.11 MB.",
    "Tutto funziona bene.",
  ]);

  const sp = formatSubwordPieces(
    ["▁L", "'", "intell", "igence", "</s>"],
    [10, 20, 30, 40, 0],
    "L'intelligence",
  );
  assert.equal(sp.wordCount, 1);
  assert.equal(sp.subwordCount, 3);
  assert.equal(sp.contentPieces, 4);

  const groups = groupPiecesIntoWords([
    { piece: "▁browser" },
    { piece: "ul" },
    { piece: "▁local" },
    { piece: "</s>" },
  ]);
  assert.equal(groups.length, 2);
  assert.equal(groups[0].text, "browserul");
  assert.equal(groups[0].count, 2);

  const cleanFf = evaluateFalseFriends(
    "My sister is five months pregnant, currently works in a bookshop, and has sensitive skin.",
    WILD_STRESS_PROBES[0].traps,
  );
  assert.equal(cleanFf.status, "clean");
  assert.equal(cleanFf.passed, 4);
  assert.equal(cleanFf.trapped, 0);

  const trappedFf = evaluateFalseFriends(
    "My sister is embarrassed and currently works in a library with sensible skin.",
    WILD_STRESS_PROBES[0].traps,
  );
  assert.equal(trappedFf.status, "trapped");
  assert.ok(trappedFf.trapped >= 3);

  const rules = parseGlossaryText(PRACTICAL_GLOSSARY_PRESET);
  assert.ok(rules.length >= 6);
  const hits = evaluateGlossaryHits(
    "Le navigateur ne envoie pas au serveur.",
    "The browser does not send to the server.",
    rules,
  );
  assert.equal(hits.applicableCount, 1);
  assert.equal(hits.matchedCount, 1);

  const metrics = computeTranslationMetrics({
    source: "Le modèle pèse 113.11 MB.",
    translation: "The model weighs 113.11 MB.",
    inTokens: 8,
    outTokens: 7,
    ms: 100,
  });
  assert.equal(metrics.detected.code, "fr");
  assert.equal(metrics.numericParity.preservedPct, 100);
  assert.equal(metrics.tokensPerSec, 70);
});

test("lossless sanitized SRT, ragged-safe RFC 4180 CSV, TMX 1.4, Markdown, TXT, and i18n JSON exports", () => {
  const cues = parseSrt(PRACTICAL_SRT_PRESET);
  assert.equal(cues.length, 5);
  assert.equal(cues[0].timingLine, "00:00:01,000 --> 00:00:04,200");

  assert.equal(
    sanitizeSrtBody("Étape 1 --> Étape 2\n   \t  \n\nLigne ---> suivante"),
    "Étape 1 → Étape 2\nLigne → suivante",
  );
  assert.equal(formatSrt([]), "");

  const dirtyCues = [
    {
      index: "1",
      timingLine: "00:00:01,000 --> 00:00:03,000",
      sourceText: "Bonjour --> monde",
      translation: "Hello --> world\n\nSecond line ---> ok",
    },
  ];
  const srtOut = formatSrt(dirtyCues, { bilingual: false });
  assert.match(srtOut, /^1\n00:00:01,000 --> 00:00:03,000\nHello → world\nSecond line → ok\n$/);
  const srtBi = formatSrt(dirtyCues, { bilingual: true });
  assert.match(srtBi, /Hello → world\nSecond line → ok\nBonjour → monde/);

  assert.throws(() => parseSrt(""), /empty/i);
  assert.throws(() => parseSrt("invalid"), /No valid SRT cues/i);

  const plainItems = parsePlainBatch(PRACTICAL_TXT_PRESET);
  assert.equal(plainItems.length, 3);

  const raggedCsv = `id,romance_text,limit\n1,"Bonjour",20,extra_note\n2,"Hola"\n`;
  const parsedRagged = parseCsv(raggedCsv);
  assert.equal(parsedRagged.defaultTextCol, "romance_text");
  assert.equal(parsedRagged.rows[0].col_4, "extra_note");
  assert.equal(parsedRagged.rows[1].limit, "");

  const parsedSampleCsv = parseCsv(PRACTICAL_CSV_PRESET);
  assert.equal(parsedSampleCsv.rows.length, 6);
  assert.equal(parsedSampleCsv.defaultTextCol, "romance_text");

  // OWASP formula-injection defense: /^[ \t\r\n]*[=+\-@\t\r]/
  assert.equal(escapeCsvCell("=SUM(A1:A2)"), "'=SUM(A1:A2)");
  assert.equal(escapeCsvCell("  +cmd"), "'  +cmd");
  assert.equal(escapeCsvCell("\n-1+1"), '"\'\n-1+1"');
  assert.equal(escapeCsvCell('@HYPERLINK("x")'), '"\'@HYPERLINK(""x"")"');
  assert.equal(escapeCsvCell("\t=1"), "'\t=1");
  assert.equal(escapeCsvCell("\r=1"), '"\'\r=1"');

  assert.equal(
    formatBatchCsv("csv", [], ["key", "romance_text"]),
    "key,romance_text,detected_lang,en_translation,in_tokens,out_tokens,ms\r\n",
  );
  assert.equal(
    formatBatchCsv("srt", []),
    "file,cue_index,timing,detected_lang,romance_source,en_translation,in_tokens,out_tokens,ms\r\n",
  );
  assert.equal(
    formatRoundTripCsv([]),
    "preset_id,source_lang,romance_source,en_intermediate,romance_back_translation,word_overlap_pct,bleu_pct,chrf_pct,en_delta_pct,numeric_parity_pct,stage1_ms,stage2_ms\r\n",
  );

  assert.equal(escapeXml("A & B <tag>\u0001"), "A &amp; B &lt;tag&gt;");
  const tmx = formatBatchTmx([{
    index: "1",
    detectedLang: "fr",
    sourceText: "Enregistrer & quitter",
    translation: "Save & exit",
  }]);
  assert.match(tmx, /<tmx version="1\.4">/);
  assert.match(tmx, /<tuv xml:lang="fr"><seg>Enregistrer &amp; quitter<\/seg><\/tuv>/);
  assert.match(tmx, /<tuv xml:lang="en"><seg>Save &amp; exit<\/seg><\/tuv>/);

  assert.equal(escapeMarkdownCell("A | B\nC"), "A \\| B C");
  const md = formatBatchMarkdown("csv", [{
    index: "1",
    detectedLang: "fr",
    metaSummary: "nav.save",
    sourceText: "Enregistrer | Quitter",
    translation: "Save",
    ms: 42,
  }]);
  assert.match(md, /\| 1 \| fr \| nav\.save \| Enregistrer \\\| Quitter \| Save \| 42 \|/);

  const jsonStr = formatTranslationJson({
    route: "models/opus-mt-romance-en/",
    mode: "overview",
    items: [{ source: "Bonjour", translation: "Hello" }],
    stats: { ms: 100, nanCount: 0 },
    numBeams: 1,
    lengthPenalty: 1.0,
    maxNewTokens: 256,
  });
  const parsedJson = JSON.parse(jsonStr);
  assert.equal(parsedJson.upstreamModel, UPSTREAM_MODEL);
  assert.equal("model" in parsedJson, false);

  const i18nObj = JSON.parse(
    formatI18nJson({
      route: "models/opus-mt-romance-en/practical/",
      mode: "csv",
      items: [{
        index: "1",
        row: { key: "nav.save" },
        sourceText: "Enregistrer",
        translation: "Save",
      }],
      stats: { completed: 1, total: 1 },
      numBeams: 1,
    }),
  );
  assert.equal(i18nObj.upstreamModel, UPSTREAM_MODEL);
  assert.equal(i18nObj.locales.romance["nav.save"], "Enregistrer");
  assert.equal(i18nObj.locales.en["nav.save"], "Save");

  const txtOut = formatTranslationTxt([{
    detectedLang: "fr",
    source: "Bonjour",
    translation: "Hello",
  }], {
    bilingual: true,
  });
  assert.equal(txtOut, "[FR] Bonjour\n[EN] Hello\n");
});

test("computeRoundTripMetrics and computeNumericParity measure BLEU, chrF, word overlap, and numeric drift", () => {
  const numOk = computeNumericParity(
    "Em 2026-11-29, a latência caiu 37.5% para 262.5 ms.",
    "On 2026-11-29, latency dropped 37.5% to 262.5 ms.",
  );
  assert.equal(numOk.expectedCount, 5);
  assert.equal(numOk.matchedCount, 5);
  assert.equal(numOk.preservedPct, 100);

  const exact = computeRoundTripMetrics(
    "Tous les fichiers restent sur votre appareil.",
    "All files stay on your device.",
    "Tous les fichiers restent sur votre appareil.",
  );
  assert.equal(exact.wordOverlapPct, 100);
  assert.equal(exact.bleuPct, 100);
  assert.equal(exact.chrfPct, 100);
  assert.equal(exact.verdict, "faithful");

  const drifted = computeRoundTripMetrics(
    "El gato durmió todo el día en el sofá.",
    "The cat slept all day on the couch.",
    "Un perro corrió rápidamente por el parque verde.",
  );
  assert.ok(drifted.wordOverlapPct < 40);
  assert.ok(drifted.chrfPct < 55);
  assert.equal(drifted.identical, false);

  const rtJson = JSON.parse(
    formatRoundTripJson({
      presetId: "fr-local-ai",
      langCode: "fr",
      sourceText: "Enregistrer",
      englishText: "Save",
      backText: "Enregistrer",
      metrics: exact,
      stage1Stats: { ms: 120, nanCount: 0 },
      stage2Stats: { ms: 110, nanCount: 0 },
    }),
  );
  assert.equal(rtJson.stage1Forward.upstreamModel, UPSTREAM_MODEL);
  assert.equal(rtJson.stage2BackTranslation.upstreamModel, STAGE2_UPSTREAM_MODEL);

  const rtMd = formatRoundTripMarkdown([{
    presetId: "fr-local-ai",
    langCode: "fr",
    sourceText: "Enregistrer",
    englishText: "Save",
    backText: "Enregistrer",
    metrics: exact,
    stage1Ms: 120,
    stage2Ms: 110,
  }]);
  assert.match(
    rtMd,
    /\| fr-local-ai \| fr \| Enregistrer \| Save \| Enregistrer \| 100% · 100 · 100 \| 230 ms \|/,
  );
});

test("OpusRomanceEnEngine & RoundTripEnRomanceClient enforce coalesced load, FIFO, cancelBatch, and dispose(isDisposed)", async () => {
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

  const engine = new OpusRomanceEnEngine({ workerFactory: (url) => new FakeWorker(url) });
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

  const p1 = engine.translate({ text: "Bonjour." });
  const p2 = engine.translate({ text: "Hola." });
  assert.equal(workers[1].posted.filter((m) => m.type === "translate").length, 1);
  const firstId = workers[1].posted.find((m) => m.type === "translate").id;
  workers[1].emit("message", {
    data: {
      type: "result",
      id: firstId,
      translation: "Hello.",
      segments: [],
      metrics: {},
      nanCount: 0,
    },
  });
  assert.equal((await p1).translation, "Hello.");

  engine.dispose("user release");
  assert.equal(workers[1].terminated, true);
  assert.ok(workers[1].posted.some((m) => m.type === "dispose"));
  await assert.rejects(p2, (err) => err?.isDisposed === true);

  // RoundTripEnRomanceClient reuses opus-mt-en-romance/worker.js protocol
  const rtWorkers = [];
  const rt = new RoundTripEnRomanceClient({
    workerFactory: (url) => {
      const w = new FakeWorker(url);
      rtWorkers.push(w);
      return w;
    },
  });
  const bl = rt.load();
  rtWorkers[0].emit("message", {
    data: { type: "ready", device: "wasm", dtype: "q8", sizeMB: 113.1 },
  });
  await bl;
  const bp1 = rt.backTranslate("Save changes", "fr");
  const rtReq = rtWorkers[0].posted.find((m) => m.type === "translateFanout");
  assert.equal(rtReq.text, "Save changes");
  assert.deepEqual(rtReq.targetCodes, ["fr"]);
  rtWorkers[0].emit("message", {
    data: {
      type: "fanoutResult",
      id: rtReq.id,
      results: [{
        code: "fr",
        translation: "Enregistrer les modifications",
        inTokens: 3,
        outTokens: 4,
        ms: 90,
      }],
      ms: 90,
      nanCount: 0,
    },
  });
  assert.equal((await bp1).results[0].translation, "Enregistrer les modifications");

  const bp2 = rt.backTranslate("Cancel", "es");
  rt.dispose("Stage 2 released");
  assert.equal(rtWorkers[0].terminated, true);
  assert.ok(rtWorkers[0].posted.some((m) => m.type === "dispose"));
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
        { name: "b.csv", type: "text/csv" },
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
    clipboardData: { files: [], getData: () => "Bonjour le monde" },
  });
  assert.deepEqual(pastedTexts, ["Bonjour le monde"]);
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
  const jsFiles = ["worker.js", "romance-en.js", "romance-en-core.mjs"];

  assert.equal(fs.existsSync(path.join(MODEL_DIR, "acceptance.json")), false);

  const css = fs.readFileSync(path.join(MODEL_DIR, "romance-en.css"), "utf8");
  assert.equal(
    /#[0-9a-fA-F]{3,8}\b/.test(css),
    false,
    "romance-en.css must not contain raw hex colors",
  );
  assert.equal(
    /--(?:ok|err)\b/.test(css),
    false,
    "romance-en.css must use --good/--bad, not --ok/--err",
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
  assert.match(workerSrc, /err\?\.cancelledByEpoch/);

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

    if (
      rel === "index.html" ||
      rel === "basics/index.html" ||
      rel === "wild/index.html" ||
      rel === "multi-model/index.html"
    ) {
      assert.match(html, /function\s+clearInputError\s*\(\)/, `${rel} missing clearInputError()`);
      assert.match(
        html,
        /classList\.contains\(["']err["']\)/,
        `${rel} clearInputError must check .err`,
      );
      assert.match(
        html,
        /\.addEventListener\(["']input["'][\s\S]*?clearInputError\(\)/,
        `${rel} input listener must call clearInputError()`,
      );
    }

    if (rel === "index.html" || rel === "multi-model/index.html") {
      assert.match(
        html,
        /onText:[\s\S]*?clearInputError\(\)/,
        `${rel} paste onText must call clearInputError()`,
      );
    }

    if (rel === "practical/index.html") {
      assert.match(
        html,
        /\$\(["']runBtn["']\)\.disabled\s*=[\s\S]*?\bhasInputError\b/,
        "practical/index.html #runBtn.disabled must guard on hasInputError",
      );
    }

    if (rel === "basics/index.html") {
      assert.match(html, /\bbeamBusy\b/);
      assert.match(html, /\bablationBusy\b/);
    }

    if (rel === "multi-model/index.html") {
      assert.match(html, /<div\s+data-model-pack><\/div>/);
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
    "Xenova/opus-mt-ROMANCE-en",
    "Xenova/opus-mt-en-ROMANCE",
  ]);

  const suite = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(suite), []);
  assert.deepEqual(suite.identity, {
    hfId: "Helsinki-NLP/opus-mt-ROMANCE-en",
    task: "translation",
    backend: "wasm",
  });

  const critique = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "_questions.json"), "utf8"));
  assert.deepEqual(validateCritique(critique), []);
  for (const g of critique.followUpGoals) {
    assert.ok(["additive-demo", "targeted-fix"].includes(g.kind));
  }
});
