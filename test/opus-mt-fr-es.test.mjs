// Unit, SRT/CSV/JSON/TMX/Markdown/i18n export sanitization, FR→ES glossary & Romance diagnostics,
// French diacritics (é è ê ç œ à ù) & Spanish inverted punctuation (¿ ¡ ñ), faux-amis trap grading,
// numeric/€ parity, BLEU/chrF, worker FIFO/lifecycle, drop/paste wiring, STAGE_PATTERNS /
// NON_LITERAL_STAGE_PATTERNS, and static-contract tests for models/opus-mt-fr-es/. Browser-free, network-free.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";

import {
  analyzeRomanceFeatures,
  BASICS_PRESETS,
  BENCHMARKS,
  clampLengthPenalty,
  clampMaxNewTokens,
  clampNumBeams,
  COGNATE_WORD_PROBES,
  COMBINED_MULTI_MB,
  COMBINED_ONNX_MB,
  computeBleuChrfMetrics,
  computeNumericParity,
  computeTranslationMetrics,
  computeWordDiff,
  CONFIG_BYTES,
  DECODER_BYTES,
  DEVICE,
  DTYPE,
  ENCODER_BYTES,
  escapeCsvCell,
  escapeMarkdownCell,
  escapeXml,
  evaluateFalseFriend,
  evaluateGlossaryHits,
  FALSE_FRIENDS,
  formatBatchCsv,
  formatBatchMarkdown,
  formatBatchTmx,
  formatI18nJson,
  formatRelayAuditCsv,
  formatRelayAuditJson,
  formatRelayAuditMarkdown,
  formatSrt,
  formatTranslationJson,
  formatTranslationTxt,
  groupPiecesIntoWords,
  LICENSE_NAME,
  MODEL_MAX_LENGTH,
  MODEL_SIZE_MB,
  MODEL_TOTAL_BYTES,
  MODEL_VOCAB_SIZE,
  MULTI_MODEL_PRESETS,
  ONNX_REPO,
  ONNX_WEIGHTS_BYTES,
  ONNX_WEIGHTS_MB,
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
  REGISTER_GENDER_PAIRS,
  RUNTIME,
  sanitizeSrtBody,
  SLUG,
  splitFrenchSentences,
  STAGE2_DTYPE,
  STAGE2_LICENSE,
  STAGE2_ONNX_BYTES,
  STAGE2_ONNX_MB,
  STAGE2_ONNX_REPO,
  STAGE2_SIZE_MB,
  STAGE2_TOTAL_BYTES,
  STAGE2_UPSTREAM_MODEL,
  TASK,
  TOKENIZER_BYTES,
  UPSTREAM_MODEL,
  WILD_STRESS_PROBES,
} from "../models/opus-mt-fr-es/opus-fres-core.mjs";
import {
  OpusEsEnStage2Client,
  OpusFrEsEngine,
  wireDropZone,
  wirePasteTextOrFile,
} from "../models/opus-mt-fr-es/opus-fres-client.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");
const MODEL_DIR = path.join(ROOT, "models/opus-mt-fr-es");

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
  assert.equal(SLUG, "opus-mt-fr-es");
  assert.equal(UPSTREAM_MODEL, "Helsinki-NLP/opus-mt-fr-es");
  assert.equal(ONNX_REPO, "Xenova/opus-mt-fr-es");
  assert.equal(TASK, "translation");
  assert.equal(DTYPE, "q8");
  assert.equal(DEVICE, "wasm");
  assert.equal(RUNTIME, "transformers.js");
  assert.equal(LICENSE_NAME, "Apache-2.0");

  assert.equal(ENCODER_BYTES, 57_928_094);
  assert.equal(DECODER_BYTES, 65_280_440);
  assert.equal(ONNX_WEIGHTS_BYTES, 123_208_534);
  assert.equal(ONNX_WEIGHTS_MB, 123.21);
  assert.equal(TOKENIZER_BYTES, 7_583_355);
  assert.equal(CONFIG_BYTES, 2_023);
  assert.equal(MODEL_TOTAL_BYTES, 130_793_912);
  assert.equal(MODEL_SIZE_MB, 130.79);
  assert.equal(MODEL_VOCAB_SIZE, 74_822);
  assert.equal(PAD_TOKEN_ID, 74_821);
  assert.equal(MODEL_MAX_LENGTH, 512);
  assert.equal(BENCHMARKS.tatoebaBleu, 53.2);
  assert.equal(BENCHMARKS.tatoebaChrf, 0.709);

  assert.equal(STAGE2_UPSTREAM_MODEL, "Helsinki-NLP/opus-mt-es-en");
  assert.equal(STAGE2_ONNX_REPO, "Xenova/opus-mt-es-en");
  assert.equal(STAGE2_DTYPE, "q8");
  assert.equal(STAGE2_ONNX_BYTES, 113_112_546);
  assert.equal(STAGE2_ONNX_MB, 113.11);
  assert.equal(STAGE2_TOTAL_BYTES, 119_377_310);
  assert.equal(STAGE2_SIZE_MB, 119.38);
  assert.equal(STAGE2_LICENSE, "Apache-2.0");
  assert.equal(COMBINED_MULTI_MB, 250.17);
  assert.equal(COMBINED_ONNX_MB, 236.32);

  assert.equal(clampNumBeams(99), 4);
  assert.equal(clampNumBeams(0), 1);
  assert.equal(clampLengthPenalty(3.5), 2.0);
  assert.equal(clampLengthPenalty(0.1), 0.5);
  assert.equal(clampMaxNewTokens(1024), 512);

  assert.equal(OVERVIEW_PRESETS.length, 5);
  assert.equal(BASICS_PRESETS.length, 4);
  assert.equal(COGNATE_WORD_PROBES.length, 10);
  assert.equal(REGISTER_GENDER_PAIRS.length, 4);
  assert.equal(FALSE_FRIENDS.length, 8);
  assert.equal(WILD_STRESS_PROBES.length, 6);
  assert.equal(MULTI_MODEL_PRESETS.length, 5);
});

test("splitFrenchSentences, analyzeRomanceFeatures, glossary hits, groupPiecesIntoWords, and computeTranslationMetrics", () => {
  const segs = splitFrenchSentences(
    "Mme. C. Dupont a testé v3.7.5 (p.ex. cache local, etc.) et demandé : « Est-ce que ça marche ? » Oui ! Tout tourne hors ligne.",
    { maxChars: 260 },
  );
  assert.equal(segs.length, 3);
  assert.match(segs[0], /^Mme\. C\. Dupont.*« Est-ce que ça marche \? »$/);
  assert.equal(segs[1], "Oui !");
  assert.equal(segs[2], "Tout tourne hors ligne.");

  const rom = analyzeRomanceFeatures(
    "Le cœur de cette œuvre française coûte 149,50 €. Pourriez-vous venir ?",
    "El corazón de esta obra francesa cuesta 149,50 €. ¿Podría usted venir mañana?",
  );
  assert.equal(rom.frDiacriticCount, 4);
  assert.equal(rom.frLigatureCount, 2);
  assert.equal(rom.frCedillaCount, 1);
  assert.equal(rom.esInvertedCount, 1);
  assert.equal(rom.esEnyeCount, 1);
  assert.equal(rom.eurCount, 1);
  assert.equal(rom.registerCue, "vous → usted");

  const rules = parseGlossaryText(PRACTICAL_GLOSSARY_SAMPLE);
  assert.equal(rules.length, 5);
  const hits = evaluateGlossaryHits(
    "Un Web Worker protège vos sous-titres et la confidentialité sur votre appareil.",
    "Un Web Worker protege tus subtítulos y la privacidad en tu navegador.",
    rules,
  );
  assert.equal(hits.applicableCount, 4);
  assert.equal(hits.matchedCount, 3);
  assert.equal(hits.missedCount, 1);
  assert.equal(hits.missed[0].sourceTerm, "appareil");

  const groups = groupPiecesIntoWords([
    { piece: "▁chef" },
    { piece: "-d'" },
    { piece: "œuvre" },
    { piece: "▁français" },
    { piece: "</s>" },
  ]);
  assert.equal(groups.length, 2);
  assert.equal(groups[0].text, "chef-d'œuvre");
  assert.equal(groups[0].count, 3);
  assert.equal(groups[1].text, "français");
  assert.equal(groups[1].count, 1);

  const metrics = computeTranslationMetrics({
    source: "Le garçon français regarde où est l'œuvre.",
    translation: "El chico francés mira dónde está la obra.",
    inTokens: 12,
    outTokens: 10,
    ms: 100,
  });
  assert.equal(metrics.srcWords, 7);
  assert.equal(metrics.tokensPerSec, 100);
  assert.ok(metrics.romance.frDiacriticCount >= 4);

  const diff = computeWordDiff(
    "¿Podría usted confirmar la reunión?",
    "¿Puede usted confirmar la cita?",
  );
  assert.equal(diff.identical, false);
  assert.ok(diff.aTokens.some((t) => t.kind === "changed" && t.text === "¿Podría"));
  assert.ok(diff.bTokens.some((t) => t.kind === "changed" && t.text === "cita?"));
});

test("evaluateFalseFriend, computeNumericParity (incl. EUR->USD drift), and computeBleuChrfMetrics", () => {
  const ffOk = evaluateFalseFriend(
    "Marc estaba muy avergonzado delante de sus colegas tras su error.",
    FALSE_FRIENDS.find((f) => f.id === "embarrasse"),
  );
  assert.equal(ffOk.verdict, "avoided");
  assert.equal(ffOk.trapHit, false);
  assert.equal(ffOk.correctHit, true);

  const ffTrap = evaluateFalseFriend(
    "Marc estaba muy embarazado delante de sus colegas.",
    FALSE_FRIENDS.find((f) => f.id === "embarrasse"),
  );
  assert.equal(ffTrap.verdict, "trapped");
  assert.equal(ffTrap.trapHit, true);

  const ffConstOk = evaluateFalseFriend(
    "El paciente le dijo al médico que estaba estreñido desde hacía tres días.",
    FALSE_FRIENDS.find((f) => f.id === "constipe"),
  );
  assert.equal(ffConstOk.verdict, "avoided");
  assert.equal(ffConstOk.correctHit, true);

  const numOk = computeNumericParity(
    "Le 29/11/2026, le remboursement de 149,50 € atteint 37,5 %.",
    "El 29/11/2026, el reembolso de 149.50 € alcanza el 37.5 %.",
  );
  assert.equal(numOk.expectedCount, 5);
  assert.equal(numOk.matchedCount, 5);
  assert.equal(numOk.preservedPct, 100);
  assert.equal(numOk.tgtHallucinatedUsd, false);

  const numDrift = computeNumericParity(
    "Le montant de 149,50 € sera remboursé.",
    "The amount of $14.50 will be refunded.",
  );
  assert.equal(numDrift.tgtHallucinatedUsd, true);
  assert.equal(numDrift.preservedPct, 0);

  const exact = computeBleuChrfMetrics(
    "The heart of this French work remains faithful.",
    "The heart of this French work remains faithful.",
  );
  assert.equal(exact.wordOverlapPct, 100);
  assert.equal(exact.bleuPct, 100);
  assert.equal(exact.chrfPct, 100);
});

test("lossless sanitized SRT, ragged-safe CSV, JSON, TMX 1.4, Markdown, TXT, i18n JSON, and relay audit exports", () => {
  const cues = parseSrt(PRACTICAL_SRT_SAMPLE);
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
      translation: "Hola --> mundo\n\nSegunda línea ---> listo",
    },
  ];
  const srtOut = formatSrt(dirtyCues, { bilingual: false });
  assert.match(srtOut, /^1\n00:00:01,000 --> 00:00:03,000\nHola → mundo\nSegunda línea → listo\n$/);
  const srtBi = formatSrt(dirtyCues, { bilingual: true });
  assert.match(srtBi, /Hola → mundo\nSegunda línea → listo\nBonjour → monde/);

  assert.throws(() => parseSrt(""), /empty/i);
  assert.throws(() => parseSrt("invalid"), /No valid SRT cues/i);

  const plainItems = parsePlainBatch(PRACTICAL_TXT_SAMPLE);
  assert.equal(plainItems.length, 3);

  const jsonItems = parseJsonBatch(PRACTICAL_JSON_SAMPLE);
  assert.equal(jsonItems.length, 5);
  assert.equal(jsonItems[0].row.key, "app.title");

  const raggedCsv = `id,fr_string,limit\n1,"Enregistrer",20,note_extra\n2,"Annuler"\n`;
  const parsedRagged = parseCsv(raggedCsv);
  assert.equal(parsedRagged.defaultTextCol, "fr_string");
  assert.equal(parsedRagged.rows[0].col_4, "note_extra");
  assert.equal(parsedRagged.rows[1].limit, "");

  const parsedSampleCsv = parseCsv(PRACTICAL_CSV_SAMPLE);
  assert.equal(parsedSampleCsv.rows.length, 5);
  assert.equal(parsedSampleCsv.defaultTextCol, "fr_string");

  // OWASP formula-injection defense: /^[ \t\r\n]*[=+\-@\t\r]/
  assert.equal(escapeCsvCell("=SUM(A1:A2)"), "'=SUM(A1:A2)");
  assert.equal(escapeCsvCell("  +cmd"), "'  +cmd");
  assert.equal(escapeCsvCell("\n-1+1"), '"\'\n-1+1"');
  assert.equal(escapeCsvCell('@HYPERLINK("x")'), '"\'@HYPERLINK(""x"")"');
  assert.equal(escapeCsvCell("\t=1"), "'\t=1");
  assert.equal(escapeCsvCell("\r=1"), '"\'\r=1"');

  assert.equal(
    formatBatchCsv("csv", [], ["key", "fr_string"]),
    "key,fr_string,es_translation,in_tokens,out_tokens,ms\r\n",
  );
  assert.equal(
    formatBatchCsv("srt", []),
    "file,cue_index,timing,fr_source,es_translation,in_tokens,out_tokens,ms\r\n",
  );
  assert.equal(
    formatRelayAuditCsv([]),
    "preset_id,fr_source,es_direct_translation,en_relay_translation,en_reference,bleu_pct,chrf_pct,word_overlap_pct,numeric_parity_pct,eur_to_usd_drift,stage1_ms,stage2_ms\r\n",
  );

  assert.equal(escapeXml("A & B <tag>\u0001"), "A &amp; B &lt;tag&gt;");
  const tmx = formatBatchTmx([{
    index: "1",
    sourceText: "Enregistrer & fermer",
    translation: "Guardar & cerrar",
  }]);
  assert.match(tmx, /<tmx version="1\.4">/);
  assert.match(tmx, /<tuv xml:lang="fr"><seg>Enregistrer &amp; fermer<\/seg><\/tuv>/);
  assert.match(tmx, /<tuv xml:lang="es"><seg>Guardar &amp; cerrar<\/seg><\/tuv>/);

  assert.equal(escapeMarkdownCell("A | B\nC"), "A \\| B C");
  const md = formatBatchMarkdown("csv", [{
    index: "1",
    metaSummary: "nav.save",
    sourceText: "Enregistrer | Fermer",
    translation: "Guardar",
    ms: 42,
  }]);
  assert.match(md, /\| 1 \| nav\.save \| Enregistrer \\\| Fermer \| Guardar \| 42 \|/);

  // JSON & i18n JSON exports use upstreamModel:, never bare model:
  const jsonStr = formatTranslationJson({
    route: "models/opus-mt-fr-es/",
    mode: "overview",
    items: [{ source: "Bonjour", translation: "Hola" }],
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
      route: "models/opus-mt-fr-es/practical/",
      mode: "csv",
      items: [{
        index: "1",
        row: { key: "nav.save" },
        sourceText: "Enregistrer",
        translation: "Guardar",
      }],
      stats: { completed: 1, total: 1 },
      numBeams: 1,
    }),
  );
  assert.equal(i18nObj.upstreamModel, UPSTREAM_MODEL);
  assert.equal(i18nObj.locales.fr["nav.save"], "Enregistrer");
  assert.equal(i18nObj.locales.es["nav.save"], "Guardar");

  const txtOut = formatTranslationTxt([{ source: "Bonjour", translation: "Hola" }], {
    bilingual: true,
  });
  assert.equal(txtOut, "[FR] Bonjour\n[ES] Hola\n");

  const auditJson = JSON.parse(
    formatRelayAuditJson({
      presetId: "euro-invoice",
      sourceText: "Le remboursement de 149,50 €.",
      spanishText: "El reembolso de 149,50 €.",
      englishText: "The refund of 149.50 EUR.",
      referenceEn: "The refund of 149.50 EUR.",
      fidelity: { bleuPct: 100, chrfPct: 100, wordOverlapPct: 100 },
      numericParity: {
        expectedCount: 1,
        matchedCount: 1,
        preservedPct: 100,
        tgtHallucinatedUsd: false,
      },
      stage1Stats: { ms: 120, nanCount: 0 },
      stage2Stats: { ms: 95, nanCount: 0 },
    }),
  );
  assert.equal(auditJson.stage1DirectFrEs.upstreamModel, UPSTREAM_MODEL);
  assert.equal(auditJson.stage2RelayEsEn.upstreamModel, STAGE2_UPSTREAM_MODEL);
  assert.equal("model" in auditJson, false);

  const auditMd = formatRelayAuditMarkdown([{
    presetId: "euro-invoice",
    spanishText: "El reembolso",
    englishText: "The refund",
    chrfPct: 88.5,
    bleuPct: 72.0,
    stage1Ms: 120,
    stage2Ms: 95,
  }]);
  assert.match(
    auditMd,
    /\| euro-invoice \| El reembolso \| The refund \| 88\.5% · 72\.0% \| 215 ms \|/,
  );
});

test("OpusFrEsEngine & OpusEsEnStage2Client enforce coalesced load, FIFO, cancelBatch, and dispose(isDisposed)", async () => {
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

  const engine = new OpusFrEsEngine({ workerFactory: (url) => new FakeWorker(url) });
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

  const p1 = engine.translate({ text: "Un." });
  const p2 = engine.translate({ text: "Deux." });
  assert.equal(workers[1].posted.filter((m) => m.type === "translate").length, 1);
  const firstId = workers[1].posted.find((m) => m.type === "translate").id;
  workers[1].emit("message", {
    data: {
      type: "result",
      id: firstId,
      translation: "Uno.",
      segments: [],
      metrics: {},
      nanCount: 0,
    },
  });
  assert.equal((await p1).translation, "Uno.");

  engine.dispose("user release");
  assert.equal(workers[1].terminated, true);
  assert.ok(workers[1].posted.some((m) => m.type === "dispose"));
  await assert.rejects(p2, (err) => err?.isDisposed === true);

  // OpusEsEnStage2Client reuses ../opus-mt-es-en/worker.js protocol
  const s2Workers = [];
  const s2 = new OpusEsEnStage2Client({
    workerFactory: (url) => {
      const w = new FakeWorker(url);
      s2Workers.push(w);
      return w;
    },
  });
  const sl = s2.load();
  s2Workers[0].emit("message", { data: { type: "ready", device: "wasm", dtype: "q8" } });
  await sl;
  const sp1 = s2.translateSpanish("Hola mundo.", { numBeams: 1 });
  const s2Req = s2Workers[0].posted.find((m) => m.type === "translate");
  assert.equal(s2Req.text, "Hola mundo.");
  assert.equal(s2Req.numBeams, 1);
  s2Workers[0].emit("message", {
    data: {
      type: "result",
      id: s2Req.id,
      source: "Hola mundo.",
      translation: "Hello world.",
      inTokens: 4,
      outTokens: 3,
      ms: 52,
      tokPerSec: 57.7,
      nanCount: 0,
      device: "wasm",
      dtype: "q8",
    },
  });
  const s2Out = await sp1;
  assert.equal(s2Out.translation, "Hello world.");
  assert.equal(s2Out.nanCount, 0);

  const sp2 = s2.translateSpanish("Uno.");
  s2.dispose("Stage 2 released");
  assert.equal(s2Workers[0].terminated, true);
  assert.ok(s2Workers[0].posted.some((m) => m.type === "dispose"));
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
    clipboardData: { files: [], getData: () => "Bonjour Paris" },
  });
  assert.deepEqual(pastedTexts, ["Bonjour Paris"]);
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
  const jsFiles = ["worker.js", "opus-fres-client.js", "opus-fres-core.mjs"];

  assert.equal(fs.existsSync(path.join(MODEL_DIR, "acceptance.json")), false);

  const css = fs.readFileSync(path.join(MODEL_DIR, "opus-fres.css"), "utf8");
  assert.equal(
    /#[0-9a-fA-F]{3,8}\b/.test(css),
    false,
    "opus-fres.css must not contain raw hex colors",
  );
  assert.equal(
    /--(?:ok|err)\b/.test(css),
    false,
    "opus-fres.css must use --good/--bad, not --ok/--err",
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
  assert.match(workerSrc, /dispose\?\.\(\)/);
  assert.match(workerSrc, /model\?\.dispose\?\.\(\)/);

  const detectedStages = new Set();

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

  for (const rel of ["_questions.json", "conformance.json"]) {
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

    if (rel === "index.html") {
      assert.match(html, /async\s+function\s+handleFiles[\s\S]*finally\s*\{/);
    }

    if (rel === "basics/index.html") {
      assert.match(html, /\bbeamBusy\b/);
      assert.match(html, /\bprobeBusy\b/);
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
      assert.match(html, /referenceInput[\s\S]{0,200}clearInputError\(/);
      assert.match(html, /async\s+function\s+handleFiles[\s\S]*finally\s*\{/);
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
      const rawSnippet = targetLines.slice(startLine - 1, endLine).join("\n");
      const parsable = rawSnippet.replace(/^\s*export\s+(?:default\s+)?/gm, "");
      assert.doesNotThrow(
        () => new vm.Script(parsable),
        `${rel} show-code ${srcMatch[1]}:${startLine}-${endLine} must parse as a balanced JS block`,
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
    "Xenova/opus-mt-es-en",
    "Xenova/opus-mt-fr-es",
  ]);

  const suite = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(suite), []);
  assert.deepEqual(suite.identity, {
    hfId: "Helsinki-NLP/opus-mt-fr-es",
    task: "translation",
    backend: "wasm",
  });

  const critique = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "_questions.json"), "utf8"));
  assert.deepEqual(validateCritique(critique), []);
  for (const g of critique.followUpGoals) {
    assert.ok(["additive-demo", "targeted-fix"].includes(g.kind));
  }
});
