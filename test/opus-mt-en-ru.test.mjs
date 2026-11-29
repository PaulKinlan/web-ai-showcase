// Unit, SRT/CSV/i18n JSON export sanitization, Cyrillic UTF-8 fertility & register detection,
// round-trip audit math, worker FIFO/lifecycle, drop/paste wiring, STAGE_PATTERNS, and static-contract
// tests for models/opus-mt-en-ru/. Browser-free, network-free.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  analyzeEnglishText,
  analyzeRussianOutput,
  BASICS_PRESETS,
  COMBINED_MULTI_MB,
  computeRoundTripAudit,
  computeTranslationMetrics,
  computeUiExpansion,
  computeWordDiff,
  DECODER_BYTES,
  detectRussianRegister,
  DEVICE,
  DTYPE,
  ENCODER_BYTES,
  escapeCsvCell,
  formatBatchCsv,
  formatI18nJson,
  formatRoundTripCsv,
  formatRoundTripJson,
  formatSrt,
  formatTranslationJson,
  formatTranslationTxt,
  LICENSE_NAME,
  MODEL_MAX_LENGTH,
  MODEL_SIZE_MB,
  MODEL_TOTAL_BYTES,
  MODEL_VOCAB_SIZE,
  ONNX_REPO,
  OVERVIEW_PRESETS,
  parseCsv,
  parsePlainBatch,
  parseSrt,
  PRACTICAL_CSV_SAMPLE,
  PRACTICAL_SRT_SAMPLE,
  PRACTICAL_TXT_SAMPLE,
  REGISTER_CASE_PAIRS,
  ROUNDTRIP_PRESETS,
  RUNTIME,
  sanitizeSrtBody,
  SLUG,
  splitEnglishSentences,
  STAGE2_BYTES,
  STAGE2_LICENSE,
  STAGE2_ONNX_REPO,
  STAGE2_SIZE_MB,
  STAGE2_UPSTREAM_MODEL,
  TASK,
  UPSTREAM_MODEL,
  WILD_PROBES,
} from "../models/opus-mt-en-ru/opus-en-ru-core.mjs";
import {
  OpusEnRuEngine,
  OpusRuEnStageClient,
  wireDropZone,
  wirePasteTextOrFile,
} from "../models/opus-mt-en-ru/opus-en-ru.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");
const MODEL_DIR = path.join(ROOT, "models/opus-mt-en-ru");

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

test("model metadata constants, exact ?blobs=true byte sizes, and curated 5-route presets", () => {
  assert.equal(SLUG, "opus-mt-en-ru");
  assert.equal(UPSTREAM_MODEL, "Helsinki-NLP/opus-mt-en-ru");
  assert.equal(ONNX_REPO, "Xenova/opus-mt-en-ru");
  assert.equal(TASK, "translation");
  assert.equal(DTYPE, "q8");
  assert.equal(DEVICE, "wasm");
  assert.equal(RUNTIME, "transformers.js");
  assert.equal(LICENSE_NAME, "Apache-2.0");

  assert.equal(ENCODER_BYTES, 51628446);
  assert.equal(DECODER_BYTES, 58931576);
  assert.equal(MODEL_TOTAL_BYTES, 110560022);
  assert.equal(MODEL_SIZE_MB, 110.56);
  assert.equal(MODEL_VOCAB_SIZE, 62518);
  assert.equal(MODEL_MAX_LENGTH, 512);

  assert.equal(STAGE2_UPSTREAM_MODEL, "Helsinki-NLP/opus-mt-ru-en");
  assert.equal(STAGE2_ONNX_REPO, "Xenova/opus-mt-ru-en");
  assert.equal(STAGE2_BYTES, 110560022);
  assert.equal(STAGE2_SIZE_MB, 110.56);
  assert.equal(STAGE2_LICENSE, "CC-BY-4.0");
  assert.equal(COMBINED_MULTI_MB, 221.12);

  assert.equal(OVERVIEW_PRESETS.length, 5);
  assert.equal(BASICS_PRESETS.length, 4);
  assert.equal(REGISTER_CASE_PAIRS.length, 4);
  assert.equal(WILD_PROBES.length, 6);
  assert.equal(ROUNDTRIP_PRESETS.length, 5);
});

test("English splitter, Cyrillic byte/fertility metrics, Unicode word diff, register & round-trip audit", () => {
  const en = analyzeEnglishText("Release 2.4 cuts latency by 38%.");
  assert.equal(en.wordCount, 6);
  assert.ok(en.latinCount > 15);
  assert.match(en.scriptHint, /English/);

  const ru = analyzeRussianOutput("Нейросеть работает локально.");
  assert.equal(ru.wordCount, 3);
  assert.ok(ru.utf8Bytes > ru.totalChars);
  assert.ok(ru.bytesPerChar > 1.5);

  const segs = splitEnglishSentences(
    'Dr. E. Vance tested e.g. 3.7.5 and said: "All 110.56 MB stay local!" Did it pass? Yes.',
    { maxChars: 260 },
  );
  assert.equal(segs.length, 3);
  assert.match(segs[0], /Dr\. E\. Vance.*local!"$/);
  assert.equal(segs[1], "Did it pass?");
  assert.equal(segs[2], "Yes.");

  const longText =
    "First clause describes encoder weights, second clause checks decoder caching, third clause measures latency, fourth clause validates offline mode.";
  const capped = splitEnglishSentences(longText, { maxChars: 60 });
  assert.ok(capped.length >= 3);
  for (const s of capped) assert.ok([...s].length <= 60, `Exceeded cap: ${s}`);

  const metrics = computeTranslationMetrics({
    source: "Save changes now",
    translation: "Сохраните изменения сейчас",
    inTokens: 4,
    outTokens: 6,
    ms: 120,
  });
  assert.equal(metrics.ruWords, 3);
  assert.equal(metrics.ruFertility, 2);
  assert.ok(metrics.byteRatio > 2);
  assert.ok(metrics.tokensPerSec > 40);

  // Unicode-aware LCS diff on Russian Cyrillic text
  const diffRu = computeWordDiff(
    "Пожалуйста, проверьте настройки вашего аккаунта.",
    "Эй, проверь настройки твоего аккаунта.",
  );
  assert.equal(diffRu.identical, false);
  assert.ok(diffRu.aTokens.some((t) => t.kind === "same" && t.text === "настройки"));
  assert.ok(diffRu.bTokens.some((t) => t.kind === "changed" && t.text === "проверь"));

  assert.equal(detectRussianRegister("Пожалуйста, проверьте ваш профиль.").register, "formal (Вы)");
  assert.equal(detectRussianRegister("Привет, проверь твой профиль.").register, "informal (ты)");

  const exp = computeUiExpansion("Save draft", "Сохранить черновик сейчас", 20);
  assert.equal(exp.risk, "bad");
  assert.ok(exp.inflationPct > 100);

  const auditOk = computeRoundTripAudit(
    "Version 2.4 never sends 110 MB weights to external servers.",
    "Версия 2.4 никогда не отправляет веса 110 МБ на внешние серверы.",
    "Version 2.4 never sends 110 MB weights to external servers.",
  );
  assert.equal(auditOk.numbersPreserved, true);
  assert.equal(auditOk.negationPreserved, true);
  assert.equal(auditOk.consistencyPct, 100);

  const auditDrift = computeRoundTripAudit(
    "Do not delete 500 records.",
    "Удалить 400 записей.",
    "Delete 400 records.",
  );
  assert.equal(auditDrift.numbersPreserved, false);
  assert.equal(auditDrift.negationPreserved, false);
  assert.equal(auditDrift.tier, "bad");
});

test("lossless sanitized SRT, ragged-safe RFC 4180 CSV (English-col auto-detect & OWASP), and i18n JSON exports", () => {
  const cues = parseSrt(PRACTICAL_SRT_SAMPLE);
  assert.equal(cues.length, 5);
  assert.equal(cues[0].timingLine, "00:00:01,200 --> 00:00:04,500");

  assert.equal(
    sanitizeSrtBody("Step 1 --> Step 2\n   \t  \n\nNext ---> line"),
    "Step 1 → Step 2\nNext → line",
  );
  assert.equal(formatSrt([]), "");
  assert.equal(
    formatSrt([{
      index: "1",
      timingLine: "00:00:01,000 --> 00:00:02,000",
      sourceText: "Hello",
      translation: "",
    }], { bilingual: true }),
    "1\n00:00:01,000 --> 00:00:02,000\nHello\n",
  );

  const dirtyCues = [{
    index: "1",
    timingLine: "00:00:01,000 --> 00:00:03,000",
    sourceText: "Hello --> world",
    translation: "Привет --> мир\n\nВторая строка ---> ок",
  }];
  const srtOut = formatSrt(dirtyCues, { bilingual: false });
  assert.equal(srtOut, "1\n00:00:01,000 --> 00:00:03,000\nПривет → мир\nВторая строка → ок\n");
  const srtBi = formatSrt(dirtyCues, { bilingual: true });
  assert.match(srtBi, /Привет → мир\nВторая строка → ок\nHello → world/);

  assert.throws(() => parseSrt(""), /empty/i);
  assert.throws(() => parseSrt("just text"), /No valid SRT cues/i);

  assert.equal(parsePlainBatch(PRACTICAL_TXT_SAMPLE).length, 3);

  // Ragged-safe CSV parsing (short row + extra column) & English-column auto-detection
  const raggedCsv = parseCsv(
    'id,code,english_copy\nUI-1,save,"Save changes before closing"\nUI-2,exit\nUI-3,help,"Open offline guide",extra_val',
  );
  assert.equal(raggedCsv.headers.length, 4);
  assert.equal(raggedCsv.defaultTextCol, "english_copy");
  assert.equal(raggedCsv.rows[1].english_copy, "");
  assert.equal(raggedCsv.rows[2].col_4, "extra_val");

  const parsedSampleCsv = parseCsv(PRACTICAL_CSV_SAMPLE);
  assert.equal(parsedSampleCsv.defaultTextCol, "english_text");

  // OWASP formula defense
  assert.equal(escapeCsvCell("=CMD()"), "'=CMD()");
  assert.equal(escapeCsvCell("  +1"), "'  +1");
  assert.equal(escapeCsvCell("\n-1"), '"\'\n-1"');
  assert.equal(escapeCsvCell('@SUM("a")'), '"\'@SUM(""a"")"');
  assert.equal(escapeCsvCell("\t=x"), "'\t=x");
  assert.equal(escapeCsvCell("\r=x"), '"\'\r=x"');

  // Explicit 0-row headers
  assert.equal(
    formatBatchCsv("csv", [], ["string_id", "english_text"]),
    "string_id,english_text,ru_translation,in_tokens,out_tokens,ms\r\n",
  );
  assert.equal(
    formatBatchCsv("srt", []),
    "file_name,cue_index,timing,en_source,ru_translation,in_tokens,out_tokens,ms\r\n",
  );
  assert.equal(
    formatRoundTripCsv([]),
    "probe_id,en_source,ru_stage1,en_roundtrip_stage2,consistency_pct,word_overlap_pct,bigram_jaccard_pct,numbers_preserved,negation_preserved,verdict,stage1_ms,stage2_ms\r\n",
  );

  // JSON & i18n JSON exports use upstreamModel:, never bare model:
  const overviewJson = JSON.parse(
    formatTranslationJson({
      route: "models/opus-mt-en-ru/",
      mode: "overview",
      items: [{ source: "Hello", translation: "Привет" }],
      stats: { ms: 90, nanCount: 0 },
      numBeams: 1,
      maxNewTokens: 256,
    }),
  );
  assert.equal(overviewJson.upstreamModel, UPSTREAM_MODEL);
  assert.equal("model" in overviewJson, false);

  const i18nJson = JSON.parse(
    formatI18nJson({
      mode: "csv",
      headers: ["string_id", "english_text"],
      items: [{ row: { string_id: "nav.save" }, sourceText: "Save", translation: "Сохранить" }],
    }),
  );
  assert.equal(i18nJson.upstreamModel, UPSTREAM_MODEL);
  assert.equal(i18nJson.en["nav.save"], "Save");
  assert.equal(i18nJson.ru["nav.save"], "Сохранить");

  const rtJson = JSON.parse(
    formatRoundTripJson({
      probeId: "RT-01",
      sourceText: "Hello",
      russian: "Привет",
      backTranslation: "Hello",
      audit: { consistencyPct: 100 },
      stage1Stats: { ms: 100, nanCount: 0 },
      stage2Stats: { ms: 100, nanCount: 0 },
    }),
  );
  assert.equal(rtJson.stage1Translation.upstreamModel, UPSTREAM_MODEL);
  assert.equal(rtJson.stage2BackTranslation.upstreamModel, STAGE2_UPSTREAM_MODEL);

  assert.equal(
    formatTranslationTxt([{ source: "Hello", translation: "Привет" }], { bilingual: true }),
    "[EN] Hello\n[RU] Привет\n",
  );
});

test("OpusEnRuEngine & OpusRuEnStageClient enforce coalesced load, FIFO, cancelBatch, and dispose(isDisposed)", async () => {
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

  const engine = new OpusEnRuEngine({ workerFactory: (url) => new FakeWorker(url) });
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
  workers[1].emit("message", { data: { type: "ready", loadId: 2, device: "wasm" } });
  await l3;
  assert.equal(engine.ready, true);

  const p1 = engine.translate({ text: "One." });
  const p2 = engine.translate({ text: "Two." });
  assert.equal(workers[1].posted.filter((m) => m.type === "translate").length, 1);
  const firstId = workers[1].posted.find((m) => m.type === "translate").id;
  workers[1].emit("message", {
    data: {
      type: "result",
      id: firstId,
      translation: "Один.",
      segments: [],
      metrics: {},
      nanCount: 0,
    },
  });
  assert.equal((await p1).translation, "Один.");

  engine.dispose("user release");
  assert.equal(workers[1].terminated, true);
  assert.ok(workers[1].posted.some((m) => m.type === "dispose"));
  await assert.rejects(p2, (err) => err?.isDisposed === true);

  // Stage 2 OpusRuEnStageClient points at ../opus-mt-ru-en/worker.js and sends dispose
  const s2Workers = [];
  const s2 = new OpusRuEnStageClient({
    workerFactory: (url) => {
      const w = new FakeWorker(url);
      s2Workers.push(w);
      return w;
    },
  });
  const sl = s2.load();
  assert.match(String(s2Workers[0].url), /opus-mt-ru-en\/worker\.js$/);
  s2Workers[0].emit("message", { data: { type: "ready", loadId: 1, device: "wasm" } });
  await sl;
  const sp = s2.translate({ text: "Привет." });
  s2.dispose("Stage 2 released");
  assert.equal(s2Workers[0].terminated, true);
  assert.ok(s2Workers[0].posted.some((m) => m.type === "dispose"));
  await assert.rejects(sp, (err) => err?.isDisposed === true);
});

test("wireDropZone (single/multi, no stopPropagation, capture cleanup) and wirePasteTextOrFile", () => {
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
        { name: "b.srt", type: "text/plain" },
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
    clipboardData: { files: [], getData: () => "Hello world" },
  });
  assert.deepEqual(pastedTexts, ["Hello world"]);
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
  const jsFiles = ["worker.js", "opus-en-ru.js", "opus-en-ru-core.mjs"];

  assert.equal(fs.existsSync(path.join(MODEL_DIR, "acceptance.json")), false);

  const css = fs.readFileSync(path.join(MODEL_DIR, "opus-en-ru.css"), "utf8");
  assert.equal(/#[0-9a-fA-F]{3,8}\b/.test(css), false, "opus-en-ru.css must not contain raw hex");
  assert.equal(/--(?:ok|err)\b/.test(css), false, "opus-en-ru.css must use --good/--bad");

  const workerSrc = fs.readFileSync(path.join(MODEL_DIR, "worker.js"), "utf8");
  assert.match(workerSrc, /from\s+["']\.\.\/\.\.\/lib\/webai\.js["']/);
  assert.equal(/@huggingface\/transformers@/.test(workerSrc), false);
  assert.match(workerSrc, /const\s+reqDisposeEpoch\s*=\s*disposeEpoch\s*;/);
  assert.equal((workerSrc.match(/disposeEpoch\s*\+=\s*1/g) || []).length, 1);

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

    assert.match(html, /<main>/);
    assert.match(html, /<nav\s+class="crumbs"/);
    assert.match(html, /<nav\s+class="ladder-nav"/);
    assert.match(html, /role="status"/);
    assert.match(html, /createModelLoader\(/);
    assert.equal(html.includes(".innerHTML"), false, `${rel} must not use .innerHTML`);
    assert.equal(/--(?:ok|err)\b/.test(html), false, `${rel} must not use --ok/--err`);
    checkTjsPinHygiene(html, rel);

    if (rel === "basics/index.html") {
      assert.match(html, /\bbeamBusy\b/);
      assert.match(html, /\bablationBusy\b/);
    }

    if (rel === "multi-model/index.html") {
      assert.match(html, /<div\s+data-model-pack><\/div>/);
      assert.match(html, /createModelPack\(/);
      assert.equal((html.match(/group:\s*false/g) || []).length, 2);
      assert.equal((html.match(/label:\s*["']Stage /g) || []).length, 2);
      assert.match(html, /s1ReleasedAt\s*=\s*-Infinity/);
      assert.match(html, /s2ReleasedAt\s*=\s*-Infinity/);
      assert.match(html, /getSnapshot\?\.\(\)/);
    }

    const showCodeRe = /<details\b([^>]*\bclass="show-code"[^>]*)>([\s\S]*?)<\/details>/g;
    let m;
    while ((m = showCodeRe.exec(html))) {
      assert.match(m[2], /<summary>[\s\S]+<\/summary>/, `${rel} show-code missing <summary>`);
      const srcMatch = m[1].match(/data-src="([^"]+)"/);
      const linesMatch = m[1].match(/data-lines="(\d+)-(\d+)"/);
      assert.ok(srcMatch && linesMatch, `${rel} show-code missing data-src or data-lines`);
      const targetAbs = path.resolve(path.dirname(htmlPath), srcMatch[1]);
      assert.ok(fs.existsSync(targetAbs), `${rel} show-code target missing: ${targetAbs}`);
      const lineCount = fs.readFileSync(targetAbs, "utf8").split("\n").length;
      assert.ok(
        Number(linesMatch[1]) >= 1 && Number(linesMatch[2]) <= lineCount,
        `${rel} show-code data-lines ${linesMatch[1]}-${
          linesMatch[2]
        } out of bounds (${lineCount})`,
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
    assert.equal(/#[0-9a-fA-F]{3,8}\b/.test(src), false, `${rel} must not contain raw hex`);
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
    "Xenova/opus-mt-en-ru",
    "Xenova/opus-mt-ru-en",
  ]);

  const suite = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(suite), []);
  assert.deepEqual(suite.identity, {
    hfId: "Helsinki-NLP/opus-mt-en-ru",
    task: "translation",
    backend: "wasm",
  });

  const critique = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "_questions.json"), "utf8"));
  assert.deepEqual(validateCritique(critique), []);
  for (const g of critique.followUpGoals) {
    assert.ok(["additive-demo", "targeted-fix"].includes(g.kind));
  }
});
