// Unit, SRT/CSV/JSON/TMX/Markdown/i18n export sanitization, glossary & Danish morphology diagnostics,
// compound-noun & æ/ø/å checks, false-friend & kr./USD trap grading, numeric parity, BLEU/chrF,
// worker FIFO/lifecycle, drop/paste wiring, STAGE_PATTERNS / NON_LITERAL_STAGE_PATTERNS, and
// static-contract tests for models/opus-mt-da-en/. Browser-free, network-free.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  analyzeDanishMorphology,
  BASICS_PRESETS,
  BENCHMARKS,
  clampLengthPenalty,
  clampMaxNewTokens,
  clampNumBeams,
  COMBINED_MULTI_MB,
  COMPOUND_WORD_PROBES,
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
  FIRST_VISIT_BYTES,
  FIRST_VISIT_MB,
  formatBatchCsv,
  formatBatchMarkdown,
  formatBatchTmx,
  formatI18nJson,
  formatSemanticAuditCsv,
  formatSemanticAuditJson,
  formatSemanticAuditMarkdown,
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
  splitDanishSentences,
  STAGE2_DTYPE,
  STAGE2_EMBED_DIM,
  STAGE2_LICENSE,
  STAGE2_ONNX_BYTES,
  STAGE2_ONNX_REPO,
  STAGE2_SIZE_MB,
  STAGE2_UPSTREAM_MODEL,
  TASK,
  TOKENIZER_BYTES,
  UPSTREAM_MODEL,
  WILD_STRESS_PROBES,
} from "../models/opus-mt-da-en/opus-da-en-core.mjs";
import {
  MultilingualE5Client,
  OpusDaEnEngine,
  wireDropZone,
  wirePasteTextOrFile,
} from "../models/opus-mt-da-en/opus-da-en.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");
const MODEL_DIR = path.join(ROOT, "models/opus-mt-da-en");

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
  assert.equal(SLUG, "opus-mt-da-en");
  assert.equal(UPSTREAM_MODEL, "Helsinki-NLP/opus-mt-da-en");
  assert.equal(ONNX_REPO, "Xenova/opus-mt-da-en");
  assert.equal(TASK, "translation");
  assert.equal(DTYPE, "q8");
  assert.equal(DEVICE, "wasm");
  assert.equal(RUNTIME, "transformers.js");
  assert.equal(LICENSE_NAME, "Apache-2.0");

  assert.equal(ENCODER_BYTES, 49791389);
  assert.equal(DECODER_BYTES, 57080167);
  assert.equal(MODEL_TOTAL_BYTES, 106871556);
  assert.equal(MODEL_SIZE_MB, 106.87);
  assert.equal(TOKENIZER_BYTES, 5685484);
  assert.equal(CONFIG_BYTES, 1949);
  assert.equal(FIRST_VISIT_BYTES, 112558989);
  assert.equal(FIRST_VISIT_MB, 112.56);
  assert.equal(MODEL_VOCAB_SIZE, 58930);
  assert.equal(PAD_TOKEN_ID, 58929);
  assert.equal(MODEL_MAX_LENGTH, 512);
  assert.equal(BENCHMARKS.tatoebaBleu, 63.6);
  assert.equal(BENCHMARKS.tatoebaChrf, 0.769);

  assert.equal(STAGE2_UPSTREAM_MODEL, "intfloat/multilingual-e5-small");
  assert.equal(STAGE2_ONNX_REPO, "Xenova/multilingual-e5-small");
  assert.equal(STAGE2_DTYPE, "q8");
  assert.equal(STAGE2_ONNX_BYTES, 118308185);
  assert.equal(STAGE2_SIZE_MB, 118.31);
  assert.equal(STAGE2_LICENSE, "MIT");
  assert.equal(STAGE2_EMBED_DIM, 384);
  assert.equal(COMBINED_MULTI_MB, 225.18);

  assert.equal(clampNumBeams(99), 4);
  assert.equal(clampNumBeams(0), 1);
  assert.equal(clampLengthPenalty(3.5), 2.0);
  assert.equal(clampLengthPenalty(0.1), 0.5);
  assert.equal(clampMaxNewTokens(1024), 512);

  assert.equal(OVERVIEW_PRESETS.length, 5);
  assert.equal(BASICS_PRESETS.length, 4);
  assert.equal(COMPOUND_WORD_PROBES.length, 10);
  assert.equal(MORPHOLOGY_PAIRS.length, 4);
  assert.equal(FALSE_FRIENDS.length, 8);
  assert.equal(WILD_STRESS_PROBES.length, 6);
  assert.equal(MULTI_MODEL_PRESETS.length, 5);
});

test("splitDanishSentences, analyzeDanishMorphology, glossary hits, groupPiecesIntoWords, and computeTranslationMetrics", () => {
  const segs = splitDanishSentences(
    "Dr. H. Hansen testede v3.7.5 (f.eks. lokal cache, osv.) den 29. november og spurgte: «Virker det?» Ja! Det kører offline.",
    { maxChars: 260 },
  );
  assert.equal(segs.length, 3);
  assert.match(segs[0], /^Dr\. H\. Hansen.*«Virker det\?»$/);
  assert.equal(segs[1], "Ja!");
  assert.equal(segs[2], "Det kører offline.");

  const morph = analyzeDanishMorphology(
    "Speciallægepraksisplanlægningsstabiliseringsperiode og arbejdsløshedsunderstøttelse på Øresundsbroen koster 149,50 kr.",
  );
  assert.ok(morph.compounds.includes("Speciallægepraksisplanlægningsstabiliseringsperiode"));
  assert.ok(morph.compounds.includes("arbejdsløshedsunderstøttelse"));
  assert.ok(morph.compoundCount >= 3);
  assert.ok(morph.diacriticCount >= 6);
  assert.equal(morph.currencyCount, 1);

  const rules = parseGlossaryText(PRACTICAL_GLOSSARY_SAMPLE);
  assert.equal(rules.length, 5);
  const hits = evaluateGlossaryHits(
    "En Web Worker holder undertekster og privatliv på din enhed.",
    "A Web Worker keeps subtitles and privacy on your browser.",
    rules,
  );
  assert.equal(hits.applicableCount, 4);
  assert.equal(hits.matchedCount, 3);
  assert.equal(hits.missedCount, 1);
  assert.equal(hits.missed[0].sourceTerm, "enhed");

  const groups = groupPiecesIntoWords([
    { piece: "▁Rød" },
    { piece: "grød" },
    { piece: "▁fløde" },
    { piece: "</s>" },
  ]);
  assert.equal(groups.length, 2);
  assert.equal(groups[0].text, "Rødgrød");
  assert.equal(groups[0].count, 2);
  assert.equal(groups[1].text, "fløde");
  assert.equal(groups[1].count, 1);

  const metrics = computeTranslationMetrics({
    source: "Rødgrød med fløde på Øresundsbroen",
    translation: "Red berry pudding with cream on the Oresund Bridge",
    inTokens: 10,
    outTokens: 9,
    ms: 100,
  });
  assert.equal(metrics.srcWords, 5);
  assert.equal(metrics.fertility, 2);
  assert.equal(metrics.tokensPerSec, 90);
  assert.ok(metrics.danish.diacriticCount >= 4);

  const diff = computeWordDiff(
    "The train arrives soon at Copenhagen",
    "The train will arrive shortly in Copenhagen",
  );
  assert.equal(diff.identical, false);
  assert.ok(diff.aTokens.some((t) => t.kind === "changed" && t.text === "arrives"));
  assert.ok(diff.bTokens.some((t) => t.kind === "changed" && t.text === "shortly"));
});

test("evaluateFalseFriend, computeNumericParity (incl. kr.->USD drift), and computeBleuChrfMetrics", () => {
  const ffOk = evaluateFalseFriend(
    "My sister works in a modern factory outside Odense.",
    FALSE_FRIENDS.find((f) => f.id === "fabrik"),
  );
  assert.equal(ffOk.verdict, "avoided");
  assert.equal(ffOk.trapHit, false);
  assert.equal(ffOk.correctHit, true);

  const ffTrap = evaluateFalseFriend(
    "Dear customer, the amount of $14.50 will be refunded today.",
    FALSE_FRIENDS.find((f) => f.id === "kroner-149"),
  );
  assert.equal(ffTrap.verdict, "trapped");
  assert.equal(ffTrap.trapHit, true);

  const ffDkkOk = evaluateFalseFriend(
    "Dear customer, the sum of DKK 149.50 will be refunded today.",
    FALSE_FRIENDS.find((f) => f.id === "kroner-149"),
  );
  assert.equal(ffDkkOk.verdict, "avoided");
  assert.equal(ffDkkOk.correctHit, true);

  const numOk = computeNumericParity(
    "Den 29/11/2026 faldt prisen med 37,5% til 149,50 kr.",
    "On 29/11/2026 the price fell by 37.5% to 149.50 DKK.",
  );
  assert.equal(numOk.expectedCount, 5);
  assert.equal(numOk.matchedCount, 5);
  assert.equal(numOk.preservedPct, 100);
  assert.equal(numOk.tgtHallucinatedUsd, false);

  const numDrift = computeNumericParity(
    "Beløbet på 149,50 kr. blev trukket.",
    "The amount of $14.50 was drawn.",
  );
  assert.equal(numDrift.tgtHallucinatedUsd, true);
  assert.equal(numDrift.preservedPct, 0);

  const exact = computeBleuChrfMetrics(
    "Red porridge with cream tastes great.",
    "Red porridge with cream tastes great.",
  );
  assert.equal(exact.wordOverlapPct, 100);
  assert.equal(exact.bleuPct, 100);
  assert.equal(exact.chrfPct, 100);
});

test("lossless sanitized SRT, ragged-safe CSV, JSON, TMX 1.4, Markdown, TXT, i18n JSON, and E5 audit exports", () => {
  const cues = parseSrt(PRACTICAL_SRT_SAMPLE);
  assert.equal(cues.length, 5);
  assert.equal(cues[0].timingLine, "00:00:01,000 --> 00:00:04,200");

  assert.equal(
    sanitizeSrtBody("Trin 1 --> Trin 2\n   \t  \n\nNæste ---> linje"),
    "Trin 1 → Trin 2\nNæste → linje",
  );
  assert.equal(formatSrt([]), "");

  const dirtyCues = [
    {
      index: "1",
      timingLine: "00:00:01,000 --> 00:00:03,000",
      sourceText: "Hej --> verden",
      translation: "Hello --> world\n\nSecond line ---> ok",
    },
  ];
  const srtOut = formatSrt(dirtyCues, { bilingual: false });
  assert.match(srtOut, /^1\n00:00:01,000 --> 00:00:03,000\nHello → world\nSecond line → ok\n$/);
  const srtBi = formatSrt(dirtyCues, { bilingual: true });
  assert.match(srtBi, /Hello → world\nSecond line → ok\nHej → verden/);

  assert.throws(() => parseSrt(""), /empty/i);
  assert.throws(() => parseSrt("invalid"), /No valid SRT cues/i);

  const plainItems = parsePlainBatch(PRACTICAL_TXT_SAMPLE);
  assert.equal(plainItems.length, 3);

  const jsonItems = parseJsonBatch(PRACTICAL_JSON_SAMPLE);
  assert.equal(jsonItems.length, 5);
  assert.equal(jsonItems[0].row.key, "app.title");

  const raggedCsv = `id,da_string,limit\n1,"Gem ændringer",20,ekstra_note\n2,"Annuller"\n`;
  const parsedRagged = parseCsv(raggedCsv);
  assert.equal(parsedRagged.defaultTextCol, "da_string");
  assert.equal(parsedRagged.rows[0].col_4, "ekstra_note");
  assert.equal(parsedRagged.rows[1].limit, "");

  const parsedSampleCsv = parseCsv(PRACTICAL_CSV_SAMPLE);
  assert.equal(parsedSampleCsv.rows.length, 5);
  assert.equal(parsedSampleCsv.defaultTextCol, "da_string");

  // OWASP formula-injection defense: /^[ \t\r\n]*[=+\-@\t\r]/
  assert.equal(escapeCsvCell("=SUM(A1:A2)"), "'=SUM(A1:A2)");
  assert.equal(escapeCsvCell("  +cmd"), "'  +cmd");
  assert.equal(escapeCsvCell("\n-1+1"), '"\'\n-1+1"');
  assert.equal(escapeCsvCell('@HYPERLINK("x")'), '"\'@HYPERLINK(""x"")"');
  assert.equal(escapeCsvCell("\t=1"), "'\t=1");
  assert.equal(escapeCsvCell("\r=1"), '"\'\r=1"');

  assert.equal(
    formatBatchCsv("csv", [], ["key", "da_string"]),
    "key,da_string,en_translation,in_tokens,out_tokens,ms\r\n",
  );
  assert.equal(
    formatBatchCsv("srt", []),
    "file,cue_index,timing,da_source,en_translation,in_tokens,out_tokens,ms\r\n",
  );
  assert.equal(
    formatSemanticAuditCsv([]),
    "preset_id,da_source,en_translation,cross_lingual_cosine,rank_among_candidates,margin_over_next_distractor,numeric_parity_pct,currency_hallucination,stage1_ms,stage2_ms\r\n",
  );

  // TMX 1.4 XML escaping & control-char stripping
  assert.equal(escapeXml("A & B <tag>\u0001"), "A &amp; B &lt;tag&gt;");
  const tmx = formatBatchTmx([{
    index: "1",
    sourceText: "Gem & luk",
    translation: "Save & close",
  }]);
  assert.match(tmx, /<tmx version="1\.4">/);
  assert.match(tmx, /<tuv xml:lang="da"><seg>Gem &amp; luk<\/seg><\/tuv>/);
  assert.match(tmx, /<tuv xml:lang="en"><seg>Save &amp; close<\/seg><\/tuv>/);

  // Markdown escaping
  assert.equal(escapeMarkdownCell("A | B\nC"), "A \\| B C");
  const md = formatBatchMarkdown("csv", [{
    index: "1",
    metaSummary: "nav.save",
    sourceText: "Gem | Luk",
    translation: "Save",
    ms: 42,
  }]);
  assert.match(md, /\| 1 \| nav\.save \| Gem \\\| Luk \| Save \| 42 \|/);

  // JSON & i18n JSON exports use upstreamModel:, never bare model:
  const jsonStr = formatTranslationJson({
    route: "models/opus-mt-da-en/",
    mode: "overview",
    items: [{ source: "Hej", translation: "Hi" }],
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
      route: "models/opus-mt-da-en/practical/",
      mode: "csv",
      items: [{
        index: "1",
        row: { key: "nav.save" },
        sourceText: "Gem",
        translation: "Save",
      }],
      stats: { completed: 1, total: 1 },
      numBeams: 1,
    }),
  );
  assert.equal(i18nObj.upstreamModel, UPSTREAM_MODEL);
  assert.equal(i18nObj.locales.da["nav.save"], "Gem");
  assert.equal(i18nObj.locales.en["nav.save"], "Save");

  const txtOut = formatTranslationTxt([{ source: "Hej", translation: "Hi" }], {
    bilingual: true,
  });
  assert.equal(txtOut, "[DA] Hej\n[EN] Hi\n");

  const auditJson = JSON.parse(
    formatSemanticAuditJson({
      presetId: "billing-dkk",
      sourceText: "Beløbet på 149,50 kr.",
      translation: "The amount of 149.50 DKK.",
      crossLingualCos: 0.8742,
      rank: 1,
      marginOverDistractor: 0.1921,
      rankedCandidates: [],
      queryVectorPreview: [0.01, -0.02],
      numericParity: {
        expectedCount: 1,
        matchedCount: 1,
        preservedPct: 100,
        tgtHallucinatedUsd: false,
      },
      stage1Stats: { ms: 120, nanCount: 0 },
      stage2Stats: { ms: 85, nanCount: 0 },
    }),
  );
  assert.equal(auditJson.stage1Translation.upstreamModel, UPSTREAM_MODEL);
  assert.equal(auditJson.stage2CrossLingualE5.upstreamModel, STAGE2_UPSTREAM_MODEL);

  const auditMd = formatSemanticAuditMarkdown([{
    presetId: "billing-dkk",
    sourceText: "Beløbet",
    translation: "The amount",
    crossLingualCos: 0.8742,
    rank: 1,
    marginOverDistractor: 0.1921,
    stage1Ms: 120,
    stage2Ms: 85,
  }]);
  assert.match(
    auditMd,
    /\| billing-dkk \| Beløbet \| The amount \| 0\.8742 \| #1 \(\+0\.1921\) \| 205 ms \|/,
  );
});

test("OpusDaEnEngine & MultilingualE5Client enforce coalesced load, FIFO, cancelBatch, and dispose(isDisposed)", async () => {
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

  const engine = new OpusDaEnEngine({ workerFactory: (url) => new FakeWorker(url) });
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

  const p1 = engine.translate({ text: "Et." });
  const p2 = engine.translate({ text: "To." });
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

  // MultilingualE5Client reuses ../multilingual-e5-small/worker.js protocol
  const e5Workers = [];
  const e5 = new MultilingualE5Client({
    workerFactory: (url) => {
      const w = new FakeWorker(url);
      e5Workers.push(w);
      return w;
    },
  });
  const el = e5.load();
  e5Workers[0].emit("message", { data: { type: "ready", device: "wasm" } });
  await el;
  const ep1 = e5.embedItems([
    { text: "Rødgrød med fløde", kind: "query" },
    { text: "Red berry pudding with cream", kind: "passage" },
  ]);
  const e5Req = e5Workers[0].posted.find((m) => m.type === "embed");
  assert.equal(e5Req.items[0].kind, "query");
  assert.equal(e5Req.items[1].kind, "passage");
  e5Workers[0].emit("message", {
    data: {
      type: "embed",
      id: e5Req.id,
      vectors: [[1, 0], [0.89, 0.45]],
      sims: [[1, 0.89], [0.89, 1]],
      ms: 64,
      device: "wasm",
    },
  });
  const e5Out = await ep1;
  assert.equal(e5Out.sims[0][1], 0.89);
  assert.equal(e5Out.nanCount, 0);

  const ep2 = e5.embedItems([
    { text: "Et", kind: "query" },
    { text: "One", kind: "passage" },
  ]);
  e5.dispose("Stage 2 released");
  assert.equal(e5Workers[0].terminated, true);
  await assert.rejects(ep2, (err) => err?.isDisposed === true);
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
    clipboardData: { files: [], getData: () => "Godmorgen København" },
  });
  assert.deepEqual(pastedTexts, ["Godmorgen København"]);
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
  const jsFiles = ["worker.js", "opus-da-en.js", "opus-da-en-core.mjs"];

  assert.equal(fs.existsSync(path.join(MODEL_DIR, "acceptance.json")), false);

  const css = fs.readFileSync(path.join(MODEL_DIR, "opus-da-en.css"), "utf8");
  assert.equal(
    /#[0-9a-fA-F]{3,8}\b/.test(css),
    false,
    "opus-da-en.css must not contain raw hex colors",
  );
  assert.equal(
    /--(?:ok|err)\b/.test(css),
    false,
    "opus-da-en.css must use --good/--bad, not --ok/--err",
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
      assert.match(html, /\bcompoundBusy\b/);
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
      assert.match(html, /distractorsInput[\s\S]{0,200}clearInputError\(/);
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
    "Xenova/multilingual-e5-small",
    "Xenova/opus-mt-da-en",
  ]);

  const suite = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(suite), []);
  assert.deepEqual(suite.identity, {
    hfId: "Helsinki-NLP/opus-mt-da-en",
    task: "translation",
    backend: "wasm",
  });

  const critique = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "_questions.json"), "utf8"));
  assert.deepEqual(validateCritique(critique), []);
  for (const g of critique.followUpGoals) {
    assert.ok(["additive-demo", "targeted-fix"].includes(g.kind));
  }
});
