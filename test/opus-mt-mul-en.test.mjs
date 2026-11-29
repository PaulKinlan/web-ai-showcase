// Unit, multi-script detection, SRT/CSV/TMX/Markdown/i18n/triage export sanitization,
// dynamic NLI classNames mapping, worker FIFO/lifecycle, drop/paste wiring,
// STAGE_PATTERNS / NON_LITERAL_STAGE_PATTERNS, and static-contract tests for models/opus-mt-mul-en/.
// Browser-free, network-free.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  ATTENTION_HEADS,
  BASICS_PRESETS,
  calcTokensPerSec,
  clampLengthPenalty,
  clampMaxNewTokens,
  clampNoRepeatNgram,
  clampNumBeams,
  COMBINED_MULTI_MB,
  computeNumericParity,
  computeTranslationMetrics,
  computeWordDiff,
  CONFIG_BYTES,
  D_MODEL,
  DEBERTA_DTYPE,
  DEBERTA_LICENSE,
  DEBERTA_ONNX_REPO,
  DEBERTA_SIZE_MB,
  DEBERTA_UPSTREAM_MODEL,
  DECODER_BYTES,
  DECODER_LAYERS,
  DEFAULT_CONFIG_BEAMS,
  DEFAULT_TRIAGE_LABELS,
  detectSourceScriptAndLang,
  DEVICE,
  DTYPE,
  ENCODER_BYTES,
  ENCODER_LAYERS,
  escapeCsvCell,
  escapeMarkdownCell,
  escapeXml,
  evaluateGlossaryHits,
  formatBatchCsv,
  formatBatchMarkdown,
  formatBatchTmx,
  formatDurationMs,
  formatI18nJson,
  formatSrt,
  formatSubwordPieces,
  formatTranslationJson,
  formatTranslationTxt,
  formatTriageCsv,
  formatTriageJson,
  getLanguageMeta,
  groupPiecesIntoWords,
  hasStrayControlTag,
  LANGUAGE_FAMILIES,
  LICENSE_NAME,
  mapNliDistribution,
  MODEL_MAX_LENGTH,
  MODEL_ONNX_MB,
  MODEL_SIZE_MB,
  MODEL_TOTAL_BYTES,
  MODEL_VOCAB_SIZE,
  ONNX_REPO,
  ONNX_TOTAL_BYTES,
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
  RUNTIME,
  sanitizeSrtBody,
  SLUG,
  splitMultilingualSentences,
  stripStrayControlTags,
  TASK,
  TOKENIZER_BYTES,
  TRIAGE_PRESETS,
  UNK_TOKEN_ID,
  UPSTREAM_MODEL,
  WILD_STRESS_PROBES,
} from "../models/opus-mt-mul-en/mul-en-core.mjs";
import {
  OpusMulEnEngine,
  wireDropZone,
  wirePasteTextOrFile,
  ZeroShotStageClient,
} from "../models/opus-mt-mul-en/mul-en.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");
const MODEL_DIR = path.join(ROOT, "models/opus-mt-mul-en");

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

test("model metadata constants, exact ?blobs=true byte sizes, clamps, and 5-route presets", () => {
  assert.equal(SLUG, "opus-mt-mul-en");
  assert.equal(UPSTREAM_MODEL, "Helsinki-NLP/opus-mt-mul-en");
  assert.equal(ONNX_REPO, "Xenova/opus-mt-mul-en");
  assert.equal(TASK, "translation");
  assert.equal(DTYPE, "q8");
  assert.equal(DEVICE, "wasm");
  assert.equal(RUNTIME, "transformers.js");
  assert.equal(LICENSE_NAME, "Apache-2.0");

  assert.equal(ENCODER_BYTES, 52_475_294);
  assert.equal(DECODER_BYTES, 59_785_040);
  assert.equal(ONNX_TOTAL_BYTES, 112_260_334);
  assert.equal(MODEL_ONNX_MB, 112.26);
  assert.equal(TOKENIZER_BYTES, 6_089_424);
  assert.equal(CONFIG_BYTES, 1_965);
  assert.equal(MODEL_TOTAL_BYTES, 118_351_723);
  assert.equal(MODEL_SIZE_MB, 118.35);

  assert.equal(MODEL_VOCAB_SIZE, 64_172);
  assert.equal(PAD_TOKEN_ID, 64_171);
  assert.equal(UNK_TOKEN_ID, 2);
  assert.equal(MODEL_MAX_LENGTH, 512);
  assert.equal(ENCODER_LAYERS, 6);
  assert.equal(DECODER_LAYERS, 6);
  assert.equal(D_MODEL, 512);
  assert.equal(ATTENTION_HEADS, 8);
  assert.equal(DEFAULT_CONFIG_BEAMS, 6);
  assert.equal(LANGUAGE_FAMILIES.length, 16);

  assert.equal(DEBERTA_UPSTREAM_MODEL, "cross-encoder/nli-deberta-v3-xsmall");
  assert.equal(DEBERTA_ONNX_REPO, "Xenova/nli-deberta-v3-xsmall");
  assert.equal(DEBERTA_DTYPE, "q8");
  assert.equal(DEBERTA_SIZE_MB, 87.25);
  assert.equal(DEBERTA_LICENSE, "MIT");
  assert.equal(COMBINED_MULTI_MB, 205.6);

  assert.equal(clampNumBeams(99), 6);
  assert.equal(clampNumBeams(0), 1);
  assert.equal(clampLengthPenalty(3.5), 2.0);
  assert.equal(clampLengthPenalty(0.1), 0.5);
  assert.equal(clampMaxNewTokens(1024), 512);
  assert.equal(clampNoRepeatNgram(10), 6);
  assert.equal(clampNoRepeatNgram(-2), 0);
  assert.equal(calcTokensPerSec(25, 250), 100);
  assert.equal(formatDurationMs(216), "216 ms");
  assert.equal(formatDurationMs(1420), "1.42 s");

  assert.equal(OVERVIEW_PRESETS.length, 8);
  assert.equal(BASICS_PRESETS.length, 4);
  assert.equal(PREFIX_ABLATION_PROBES.length, 3);
  assert.equal(WILD_STRESS_PROBES.length, 6);
  assert.equal(TRIAGE_PRESETS.length, 5);
  assert.equal(DEFAULT_TRIAGE_LABELS.length, 5);
  assert.equal(getLanguageMeta("ja").script, "Kana + Kanji");
});

test("detectSourceScriptAndLang identifies multi-script inputs, mixed scripts, and stray prefix tags", () => {
  assert.equal(detectSourceScriptAndLang(OVERVIEW_PRESETS[0].text).code, "it");
  assert.equal(detectSourceScriptAndLang(OVERVIEW_PRESETS[1].text).code, "ru");
  assert.equal(detectSourceScriptAndLang(OVERVIEW_PRESETS[2].text).code, "ja");
  assert.equal(detectSourceScriptAndLang(OVERVIEW_PRESETS[3].text).code, "zh");
  assert.equal(detectSourceScriptAndLang(OVERVIEW_PRESETS[4].text).code, "uk");
  assert.equal(detectSourceScriptAndLang(OVERVIEW_PRESETS[5].text).code, "fr");
  assert.equal(detectSourceScriptAndLang(OVERVIEW_PRESETS[6].text).code, "es");
  assert.equal(detectSourceScriptAndLang(OVERVIEW_PRESETS[7].text).code, "ar");

  const mixed = detectSourceScriptAndLang(WILD_STRESS_PROBES[1].input);
  assert.equal(mixed.isMixed, true);
  assert.ok(mixed.scriptsDetected.includes("Cyrillic"));
  assert.ok(mixed.scriptsDetected.includes("Han"));
  assert.ok(mixed.scriptsDetected.includes("Latin"));

  assert.equal(hasStrayControlTag(">>fra<< Bonjour!"), true);
  assert.equal(hasStrayControlTag("Bonjour!"), false);
  assert.equal(stripStrayControlTags(">>fra<< Bonjour!"), "Bonjour!");
});

test("splitMultilingualSentences, formatSubwordPieces (unk_id=2), groupPiecesIntoWords, glossary, and mapNliDistribution", () => {
  const segs = splitMultilingualSentences(
    "今日はいい天気ですね。公園を散歩しましょう。 La stazione costa 118.35 MB. Пойдём гулять!",
    { maxChars: 260 },
  );
  assert.deepEqual(segs, [
    "今日はいい天気ですね。",
    "公園を散歩しましょう。",
    "La stazione costa 118.35 MB.",
    "Пойдём гулять!",
  ]);

  const sp = formatSubwordPieces(
    ["▁", "인", ".", "▁L", "'", "ai", "</s>"],
    [4, 55944, 2, 10, 15, 20, 0],
    "인 책 L'ai",
  );
  assert.equal(sp.unkFallbackCount, 1);
  assert.equal(sp.wordCount, 2);
  assert.equal(sp.contentPieces, 6);

  const groups = groupPiecesIntoWords([
    { piece: "▁stazione" },
    { piece: "▁centr" },
    { piece: "ale" },
    { piece: "</s>" },
  ]);
  assert.equal(groups.length, 2);
  assert.equal(groups[1].text, "centrale");
  assert.equal(groups[1].count, 2);

  const rules = parseGlossaryText(PRACTICAL_GLOSSARY_PRESET);
  assert.ok(rules.length >= 6);
  const hits = evaluateGlossaryHits(
    "La stazione centrale è vicino al museo.",
    "The central station is near the museum.",
    rules,
  );
  assert.equal(hits.applicableCount, 2);
  assert.equal(hits.matchedCount, 2);

  const mapped = mapNliDistribution(
    ["contradiction", "entailment", "neutral"],
    [-2.5, 3.1, 0.4],
    [0.01, 0.92, 0.07],
  );
  assert.equal(mapped.entailment.prob, 0.92);
  assert.equal(mapped.contradiction.logit, -2.5);
  assert.equal(mapped.neutral.prob, 0.07);

  const metrics = computeTranslationMetrics({
    source: "Заказ 4821 от 2026-11-29 на сумму 118.35 евро.",
    translation: "Order 4821 from 2026-11-29 for 118.35 euros.",
    inTokens: 15,
    outTokens: 10,
    ms: 100,
  });
  assert.equal(metrics.detected.code, "ru");
  assert.equal(metrics.numericParity.preservedPct, 100);
  assert.equal(computeNumericParity("118.35", "118.35").preservedPct, 100);
  assert.equal(computeWordDiff("Hello world", "Hello brave world").identical, false);
});

test("lossless sanitized SRT, ragged-safe RFC 4180 CSV, TMX 1.4, Markdown, TXT, i18n, and triage exports", () => {
  const cues = parseSrt(PRACTICAL_SRT_PRESET);
  assert.equal(cues.length, 5);
  assert.equal(cues[0].timingLine, "00:00:01,000 --> 00:00:04,200");

  assert.equal(
    sanitizeSrtBody("Step 1 --> Step 2\n   \t  \n\nNext ---> line"),
    "Step 1 → Step 2\nNext → line",
  );
  assert.equal(formatSrt([]), "");

  const dirtyCues = [
    {
      index: "1",
      timingLine: "00:00:01,000 --> 00:00:03,000",
      sourceText: "Ciao --> mondo",
      translation: "Hello --> world\n\nSecond line ---> ok",
    },
  ];
  const srtOut = formatSrt(dirtyCues, { bilingual: false });
  assert.match(srtOut, /^1\n00:00:01,000 --> 00:00:03,000\nHello → world\nSecond line → ok\n$/);

  assert.throws(() => parseSrt(""), /empty/i);
  assert.throws(() => parseSrt("invalid"), /No valid SRT cues/i);

  const plainItems = parsePlainBatch(PRACTICAL_TXT_PRESET);
  assert.equal(plainItems.length, 3);

  const raggedCsv = `id,source_text,limit\n1,"Ciao",20,extra_note\n2,"Привет"\n`;
  const parsedRagged = parseCsv(raggedCsv);
  assert.equal(parsedRagged.defaultTextCol, "source_text");
  assert.equal(parsedRagged.rows[0].col_4, "extra_note");
  assert.equal(parsedRagged.rows[1].limit, "");

  const parsedSampleCsv = parseCsv(PRACTICAL_CSV_PRESET);
  assert.equal(parsedSampleCsv.rows.length, 6);
  assert.equal(parsedSampleCsv.defaultTextCol, "source_text");

  // OWASP formula-injection defense: /^[ \t\r\n]*[=+\-@\t\r]/
  assert.equal(escapeCsvCell("=SUM(A1:A2)"), "'=SUM(A1:A2)");
  assert.equal(escapeCsvCell("  +cmd"), "'  +cmd");
  assert.equal(escapeCsvCell("\n-1+1"), '"\'\n-1+1"');
  assert.equal(escapeCsvCell('@HYPERLINK("x")'), '"\'@HYPERLINK(""x"")"');
  assert.equal(escapeCsvCell("\t=1"), "'\t=1");
  assert.equal(escapeCsvCell("\r=1"), '"\'\r=1"');

  assert.equal(
    formatBatchCsv("csv", [], ["key", "source_text"]),
    "key,source_text,detected_lang,en_translation,in_tokens,out_tokens,ms\r\n",
  );
  assert.equal(
    formatTriageCsv([]),
    "ticket_id,source_lang,source_text,en_translation,top_queue,top_score,entailment_prob,contradiction_prob,stage1_ms,stage2_ms\r\n",
  );

  assert.equal(escapeXml("A & B <tag>\u0001"), "A &amp; B &lt;tag&gt;");
  const tmx = formatBatchTmx([{
    index: "1",
    detectedLang: "ru",
    sourceText: "Привет & мир",
    translation: "Hello & world",
  }]);
  assert.match(tmx, /<tmx version="1\.4">/);
  assert.match(tmx, /<tuv xml:lang="ru"><seg>Привет &amp; мир<\/seg><\/tuv>/);
  assert.match(tmx, /<tuv xml:lang="en"><seg>Hello &amp; world<\/seg><\/tuv>/);

  assert.equal(escapeMarkdownCell("A | B\nC"), "A \\| B C");
  const md = formatBatchMarkdown("csv", [{
    index: "1",
    detectedLang: "it",
    metaSummary: "nav.save",
    sourceText: "Salva | Esci",
    translation: "Save",
    ms: 42,
  }]);
  assert.match(md, /\| 1 \| it \| nav\.save \| Salva \\\| Esci \| Save \| 42 \|/);

  const parsedJson = JSON.parse(
    formatTranslationJson({
      route: "models/opus-mt-mul-en/",
      mode: "overview",
      items: [{ source: "Ciao", translation: "Hello" }],
      stats: { ms: 100, nanCount: 0 },
      numBeams: 1,
      lengthPenalty: 1.0,
      maxNewTokens: 256,
    }),
  );
  assert.equal(parsedJson.upstreamModel, UPSTREAM_MODEL);
  assert.equal("model" in parsedJson, false);

  const i18nObj = JSON.parse(
    formatI18nJson({
      route: "models/opus-mt-mul-en/practical/",
      mode: "csv",
      items: [{
        index: "1",
        row: { key: "nav.save" },
        sourceText: "Salva",
        translation: "Save",
      }],
      stats: { completed: 1, total: 1 },
      numBeams: 1,
    }),
  );
  assert.equal(i18nObj.upstreamModel, UPSTREAM_MODEL);
  assert.equal(i18nObj.locales.mul["nav.save"], "Salva");
  assert.equal(i18nObj.locales.en["nav.save"], "Save");

  const triageObj = JSON.parse(
    formatTriageJson({
      ticketId: "MUL-401",
      langCode: "ru",
      sourceText: "Мой заказ не пришёл.",
      translation: "My order did not arrive.",
      labels: DEFAULT_TRIAGE_LABELS,
      multiLabel: false,
      scored: [{ label: "shipping and delivery", score: 0.91 }],
      nli: [],
      classNames: ["contradiction", "entailment", "neutral"],
      stage1Stats: { ms: 150, nanCount: 0 },
      stage2Stats: { ms: 90, nanCount: 0 },
    }),
  );
  assert.equal(triageObj.stage1Translation.upstreamModel, UPSTREAM_MODEL);
  assert.equal(triageObj.stage2ZeroShot.onnxRepo, DEBERTA_ONNX_REPO);

  const txtOut = formatTranslationTxt([{
    detectedLang: "it",
    source: "Ciao",
    translation: "Hello",
  }], { bilingual: true });
  assert.equal(txtOut, "[IT] Ciao\n[EN] Hello\n");
});

test("OpusMulEnEngine & ZeroShotStageClient enforce coalesced load, FIFO, cancelBatch, and dispose(isDisposed)", async () => {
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

  const engine = new OpusMulEnEngine({ workerFactory: (url) => new FakeWorker(url) });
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

  const p1 = engine.translate({ text: "Ciao." });
  const p2 = engine.translate({ text: "Привет." });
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

  // ZeroShotStageClient reuses ../zero-shot-text/worker.js protocol
  const zsWorkers = [];
  const zs = new ZeroShotStageClient({
    workerFactory: (url) => {
      const w = new FakeWorker(url);
      zsWorkers.push(w);
      return w;
    },
  });
  const zl = zs.load();
  zsWorkers[0].emit("message", { data: { type: "ready", device: "wasm" } });
  await zl;
  const z1 = zs.classify("Order delayed.", ["shipping and delivery", "billing and refund"]);
  const zReq = zsWorkers[0].posted.find((m) => m.type === "run");
  assert.equal(zReq.text, "Order delayed.");
  zsWorkers[0].emit("message", {
    data: {
      type: "result",
      id: zReq.id,
      text: "Order delayed.",
      multiLabel: false,
      scored: [{ label: "shipping and delivery", score: 0.89 }],
      nli: [{
        label: "shipping and delivery",
        logits: [-1.2, 2.4, -0.3],
        probs: [0.02, 0.91, 0.07],
      }],
      classNames: ["contradiction", "entailment", "neutral"],
      ms: 45,
    },
  });
  const zRes = await z1;
  assert.equal(zRes.nli[0].mapped.entailment.prob, 0.91);

  const z2 = zs.classify("Locked account.", ["account access and security", "billing and refund"]);
  zs.dispose("Stage 2 released");
  assert.equal(zsWorkers[0].terminated, true);
  assert.equal(zsWorkers[0].posted.some((m) => m.type === "dispose"), false);
  await assert.rejects(z2, (err) => err?.isDisposed === true);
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
    clipboardData: { files: [], getData: () => "Ciao mondo" },
  });
  assert.deepEqual(pastedTexts, ["Ciao mondo"]);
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
  const jsFiles = ["worker.js", "mul-en.js", "mul-en-core.mjs"];

  assert.equal(fs.existsSync(path.join(MODEL_DIR, "acceptance.json")), false);

  const css = fs.readFileSync(path.join(MODEL_DIR, "mul-en.css"), "utf8");
  assert.equal(
    /#[0-9a-fA-F]{3,8}\b/.test(css),
    false,
    "mul-en.css must not contain raw hex colors",
  );
  assert.equal(
    /--(?:ok|err)\b/.test(css),
    false,
    "mul-en.css must use --good/--bad, not --ok/--err",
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
    assert.match(html, /addEventListener\(["']pagehide["']/);
    assert.match(html, /function\s+clearInputError\s*\(/, `${rel} missing clearInputError()`);
    assert.match(
      html,
      /classList\.contains\(["']err["']\)/,
      `${rel} clearInputError must check .err`,
    );
    assert.equal(html.includes(".innerHTML"), false, `${rel} must not use .innerHTML`);
    assert.equal(/--(?:ok|err)\b/.test(html), false, `${rel} must not use --ok/--err`);
    checkTjsPinHygiene(html, rel);

    if (rel === "index.html" || rel === "multi-model/index.html") {
      assert.match(
        html,
        /\.addEventListener\(["']input["'][\s\S]*?clearInputError\(\)/,
        `${rel} input listener must call clearInputError()`,
      );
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
      assert.match(html, /\/clear\/i\.test\(s[12]DisposeReason\)\s*\?\s*-Infinity/);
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
    "Xenova/nli-deberta-v3-xsmall",
    "Xenova/opus-mt-mul-en",
  ]);

  const suite = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(suite), []);
  assert.deepEqual(suite.identity, {
    hfId: "Helsinki-NLP/opus-mt-mul-en",
    task: "translation",
    backend: "wasm",
  });

  const critique = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "_questions.json"), "utf8"));
  assert.deepEqual(validateCritique(critique), []);
  for (const g of critique.followUpGoals) {
    assert.ok(["additive-demo", "targeted-fix"].includes(g.kind));
  }
});
