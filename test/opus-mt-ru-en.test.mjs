// Unit, SRT/CSV/JSON export sanitization, NLI dynamic classNames mapping, worker FIFO/lifecycle,
// drop/paste wiring, STAGE_PATTERNS / NON_LITERAL_STAGE_PATTERNS, and static-contract tests for
// models/opus-mt-ru-en/. Browser-free, network-free.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  analyzeRussianText,
  BASICS_PRESETS,
  CASE_WORD_ORDER_PAIRS,
  COMBINED_MULTI_MB,
  computeTranslationMetrics,
  computeWordDiff,
  DEBERTA_BYTES,
  DEBERTA_LICENSE,
  DEBERTA_ONNX_REPO,
  DEBERTA_SIZE_MB,
  DECODER_BYTES,
  DEFAULT_TRIAGE_LABELS,
  DEVICE,
  DTYPE,
  ENCODER_BYTES,
  escapeCsvCell,
  formatBatchCsv,
  formatSrt,
  formatTranslationJson,
  formatTranslationTxt,
  formatTriageCsv,
  formatTriageJson,
  LICENSE_NAME,
  mapNliDistribution,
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
  RUNTIME,
  sanitizeSrtBody,
  SLUG,
  splitRussianSentences,
  TASK,
  TRIAGE_PRESETS,
  UPSTREAM_MODEL,
  WILD_FALSE_FRIENDS,
  WILD_STRESS_CASES,
  YO_MINIMAL_PAIRS,
} from "../models/opus-mt-ru-en/opus-ru-core.mjs";
import {
  OpusRuEngine,
  wireDropZone,
  wirePasteTextOrFile,
  ZeroShotStageClient,
} from "../models/opus-mt-ru-en/opus-ru.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");
const MODEL_DIR = path.join(ROOT, "models/opus-mt-ru-en");

// Exact STAGE_PATTERNS & NON_LITERAL_STAGE_PATTERNS from scripts/check-portfolio-acceptance.mjs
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
  assert.equal(SLUG, "opus-mt-ru-en");
  assert.equal(UPSTREAM_MODEL, "Helsinki-NLP/opus-mt-ru-en");
  assert.equal(ONNX_REPO, "Xenova/opus-mt-ru-en");
  assert.equal(TASK, "translation");
  assert.equal(DTYPE, "q8");
  assert.equal(DEVICE, "wasm");
  assert.equal(RUNTIME, "transformers.js");
  assert.equal(LICENSE_NAME, "CC-BY-4.0");

  assert.equal(ENCODER_BYTES, 51628446);
  assert.equal(DECODER_BYTES, 58931576);
  assert.equal(MODEL_TOTAL_BYTES, 110560022);
  assert.equal(MODEL_SIZE_MB, 110.56);
  assert.equal(MODEL_VOCAB_SIZE, 62518);
  assert.equal(MODEL_MAX_LENGTH, 512);

  assert.equal(DEBERTA_ONNX_REPO, "Xenova/nli-deberta-v3-xsmall");
  assert.equal(DEBERTA_BYTES, 87246587);
  assert.equal(DEBERTA_SIZE_MB, 87.25);
  assert.equal(DEBERTA_LICENSE, "MIT");
  assert.equal(COMBINED_MULTI_MB, 197.81);

  assert.equal(OVERVIEW_PRESETS.length, 5);
  assert.equal(BASICS_PRESETS.length, 4);
  assert.equal(YO_MINIMAL_PAIRS.length, 4);
  assert.equal(CASE_WORD_ORDER_PAIRS.length, 3);
  assert.equal(WILD_FALSE_FRIENDS.length, 6);
  assert.equal(WILD_STRESS_CASES.length, 3);
  assert.equal(TRIAGE_PRESETS.length, 5);
  assert.equal(DEFAULT_TRIAGE_LABELS.length, 5);
});

test("analyzeRussianText, splitRussianSentences, computeTranslationMetrics, and computeWordDiff", () => {
  const cyr = analyzeRussianText("Он рассказал нам всё, что знал об этом проекте.");
  assert.ok(cyr.cyrillicCount > 25);
  assert.equal(cyr.yoCount, 1);
  assert.match(cyr.scriptHint, /Cyrillic.*with ё/);

  const mixed = analyzeRussianText("Мы задеплоили WebAssembly-воркер с int8 latency.");
  assert.ok(mixed.cyrillicCount > 10 && mixed.latinCount > 10);
  assert.match(mixed.scriptHint, /Mixed/);

  // Sentence segmentation preserves abbreviations, initials, decimals, and closing quotes
  const segs = splitRussianSentences(
    "Проф. А. С. Смирнов изучил данные и т.д. за 2025 г. и сказал: «Всё готово!» А вы готовы? Да, 14.8 ГБ уже в кеше.",
    { maxChars: 260 },
  );
  assert.equal(segs.length, 3);
  assert.match(segs[0], /Проф\. А\. С\. Смирнов.*«Всё готово!»$/);
  assert.equal(segs[1], "А вы готовы?");
  assert.equal(segs[2], "Да, 14.8 ГБ уже в кеше.");

  // Long clause cap splitting
  const longText =
    "Первая часть отчёта описывает архитектуру системы, вторая часть проверяет квантование весов, третья часть измеряет задержку вывода, четвёртая часть подтверждает автономность.";
  const capped = splitRussianSentences(longText, { maxChars: 65 });
  assert.ok(capped.length >= 3);
  for (const s of capped) assert.ok([...s].length <= 65, `Segment exceeded cap: ${s}`);

  const metrics = computeTranslationMetrics({
    source: "Нейросеть переводит русский текст прямо в браузере",
    translation: "The neural network translates Russian text directly in the browser",
    inTokens: 14,
    outTokens: 11,
    ms: 164,
  });
  assert.equal(metrics.srcWords, 7);
  assert.equal(metrics.enWords, 10);
  assert.equal(metrics.fertility, 2);
  assert.ok(metrics.tokensPerSec > 60);

  const diff = computeWordDiff(
    "Let us take a breather on the hill.",
    "We will die on the hill.",
  );
  assert.equal(diff.identical, false);
  assert.ok(diff.aTokens.some((t) => t.kind === "changed" && t.text === "breather"));
  assert.ok(diff.bTokens.some((t) => t.kind === "changed" && t.text === "die"));
});

test("lossless sanitized SRT, RFC 4180 CSV (incl. 0 rows & OWASP formula defense), TXT, and JSON exports", () => {
  const cues = parseSrt(PRACTICAL_SRT_SAMPLE);
  assert.equal(cues.length, 5);
  assert.equal(cues[0].timingLine, "00:00:01,200 --> 00:00:04,500");

  // Lossless sanitized SRT collapses /-{2,}>/g and whitespace-only blank lines in cue body
  assert.equal(
    sanitizeSrtBody("Step 1 --> Step 2\n   \t  \n\nNext ---> line"),
    "Step 1 → Step 2\nNext → line",
  );
  assert.equal(formatSrt([]), "");
  assert.equal(
    formatSrt([{
      index: "1",
      timingLine: "00:00:01,000 --> 00:00:02,000",
      sourceText: "Привет",
      translation: "",
    }], {
      bilingual: true,
    }),
    "1\n00:00:01,000 --> 00:00:02,000\nПривет\n",
  );
  const dirtyCues = [
    {
      index: "1",
      timingLine: "00:00:01,000 --> 00:00:03,000",
      sourceText: "Привет --> мир",
      translation: "Hello --> world\n\nSecond line ---> ok",
    },
  ];
  const srtOut = formatSrt(dirtyCues, { bilingual: false });
  assert.match(srtOut, /^1\n00:00:01,000 --> 00:00:03,000\nHello → world\nSecond line → ok\n$/);
  const reparsed = parseSrt(srtOut);
  assert.equal(reparsed.length, 1);
  assert.equal(reparsed[0].timingLine, "00:00:01,000 --> 00:00:03,000");

  const srtBi = formatSrt(dirtyCues, { bilingual: true });
  assert.match(srtBi, /Hello → world\nSecond line → ok\nПривет → мир/);

  assert.throws(() => parseSrt(""), /empty/i);
  assert.throws(() => parseSrt("just plain text"), /No valid SRT cues/i);

  // Plain batch parser
  const plainItems = parsePlainBatch(PRACTICAL_TXT_SAMPLE);
  assert.equal(plainItems.length, 3);

  // CSV parser auto-detects Cyrillic column
  const parsedCsv = parseCsv(PRACTICAL_CSV_SAMPLE);
  assert.equal(parsedCsv.rows.length, 5);
  assert.equal(parsedCsv.defaultTextCol, "ru_description");

  // OWASP formula-injection defense: /^[\t\r\n ]*[=+\-@\t\r]/
  assert.equal(escapeCsvCell("=SUM(A1:A2)"), "'=SUM(A1:A2)");
  assert.equal(escapeCsvCell("  +cmd"), "'  +cmd");
  assert.equal(escapeCsvCell("\n-1+1"), '"\'\n-1+1"');
  assert.equal(escapeCsvCell('@HYPERLINK("x")'), '"\'@HYPERLINK(""x"")"');
  assert.equal(escapeCsvCell("\t=1"), "'\t=1");
  assert.equal(escapeCsvCell("\r=1"), '"\'\r=1"');

  // Explicit headers on 0 rows
  const zeroCsv = formatBatchCsv("csv", [], ["sku", "ru_description"]);
  assert.equal(zeroCsv, "sku,ru_description,en_translation,in_tokens,out_tokens,ms\r\n");
  const zeroSrtCsv = formatBatchCsv("srt", []);
  assert.equal(zeroSrtCsv, "cue_index,timing,ru_source,en_translation,in_tokens,out_tokens,ms\r\n");
  const zeroTriageCsv = formatTriageCsv([]);
  assert.equal(
    zeroTriageCsv,
    "ticket_id,ru_ticket,en_translation,top_queue,top_score,entailment_prob,contradiction_prob,stage1_ms,stage2_ms\r\n",
  );

  // JSON export uses upstreamModel:, never bare model:
  const jsonStr = formatTranslationJson({
    route: "models/opus-mt-ru-en/",
    mode: "overview",
    items: [{ source: "Привет", translation: "Hello" }],
    stats: { ms: 120, nanCount: 0 },
    numBeams: 1,
    maxNewTokens: 256,
  });
  const parsedJson = JSON.parse(jsonStr);
  assert.equal(parsedJson.upstreamModel, UPSTREAM_MODEL);
  assert.equal(parsedJson.onnxRepo, ONNX_REPO);
  assert.equal("model" in parsedJson, false);

  const txtOut = formatTranslationTxt([{ source: "Привет", translation: "Hello" }], {
    bilingual: true,
  });
  assert.equal(txtOut, "[RU] Привет\n[EN] Hello\n");
});

test("mapNliDistribution maps res.classNames dynamically regardless of index order", () => {
  // DeBERTa-v3 actual order: [contradiction, entailment, neutral]
  const deb = mapNliDistribution(
    ["contradiction", "entailment", "neutral"],
    [-2.5, 3.1, 0.2],
    [0.01, 0.92, 0.07],
  );
  assert.equal(deb.entailment.prob, 0.92);
  assert.equal(deb.entailment.logit, 3.1);
  assert.equal(deb.neutral.prob, 0.07);
  assert.equal(deb.contradiction.prob, 0.01);

  // Alternate NLI order: [contradiction, neutral, entailment]
  const alt = mapNliDistribution(
    ["contradiction", "neutral", "entailment"],
    [-1.0, 0.4, 2.8],
    [0.05, 0.15, 0.8],
  );
  assert.equal(alt.entailment.prob, 0.8);
  assert.equal(alt.neutral.prob, 0.15);
  assert.equal(alt.contradiction.prob, 0.05);

  const triageJson = JSON.parse(
    formatTriageJson({
      ticketId: "RU-4821",
      sourceText: "Верните деньги",
      translation: "Refund the money",
      labels: DEFAULT_TRIAGE_LABELS,
      multiLabel: false,
      scored: [{ label: "billing and refund", score: 0.95 }],
      nli: [{ label: "billing and refund", logits: [-2, 3, 0], probs: [0.02, 0.93, 0.05] }],
      classNames: ["contradiction", "entailment", "neutral"],
      stage1Stats: { ms: 160, nanCount: 0 },
      stage2Stats: { ms: 85, nanCount: 0 },
    }),
  );
  assert.equal(triageJson.stage1Translation.upstreamModel, UPSTREAM_MODEL);
  assert.equal(triageJson.stage2ZeroShot.onnxRepo, DEBERTA_ONNX_REPO);
});

test("OpusRuEngine & ZeroShotStageClient enforce coalesced load, FIFO, cancelBatch, and dispose(isDisposed)", async () => {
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

  const engine = new OpusRuEngine({ workerFactory: (url) => new FakeWorker(url) });
  const l1 = engine.load();
  const l2 = engine.load();
  assert.equal(workers.length, 1);
  assert.equal(workers[0].posted.filter((m) => m.type === "load").length, 1);

  // Stale loadId error ignored while matching loadId tears down
  workers[0].emit("message", { data: { type: "error", loadId: 999, message: "stale" } });
  assert.equal(workers[0].terminated, false);
  workers[0].emit("message", { data: { type: "error", loadId: 1, message: "HTTP 503" } });
  await assert.rejects(l1, /HTTP 503/);
  await assert.rejects(l2, /HTTP 503/);
  assert.equal(workers[0].terminated, true);

  // Retry succeeds on fresh worker
  const l3 = engine.load();
  assert.equal(workers.length, 2);
  workers[1].emit("message", { data: { type: "ready", loadId: 2, device: "wasm" } });
  await l3;
  assert.equal(engine.ready, true);

  // Strict FIFO queueing
  const p1 = engine.translate({ text: "Один." });
  const p2 = engine.translate({ text: "Два." });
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
  const secondId = workers[1].posted.filter((m) => m.type === "translate")[1].id;

  // Dispose sends {type:"dispose"}, terminates worker, and rejects active callers with isDisposed=true
  engine.dispose("user release");
  assert.equal(workers[1].terminated, true);
  assert.ok(workers[1].posted.some((m) => m.type === "dispose"));
  await assert.rejects(p2, (err) => err?.isDisposed === true);

  // ZeroShotStageClient dynamic classNames & clean terminate-only dispose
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
  const zp = zs.classify("Refund double charge", ["billing", "bug"]);
  const zRunId = zsWorkers[0].posted.find((m) => m.type === "run").id;
  zsWorkers[0].emit("message", {
    data: {
      type: "result",
      id: zRunId,
      text: "Refund double charge",
      multiLabel: false,
      classNames: ["contradiction", "entailment", "neutral"],
      scored: [{ label: "billing", score: 0.94 }, { label: "bug", score: 0.06 }],
      nli: [{ label: "billing", logits: [-2.1, 3.0, 0.1], probs: [0.01, 0.94, 0.05] }],
      ms: 88,
      device: "wasm",
    },
  });
  const zRes = await zp;
  assert.equal(zRes.nanCount, 0);
  assert.equal(zRes.nli[0].mapped.entailment.prob, 0.94);

  const zp2 = zs.classify("Account locked", ["access", "feature"]);
  zs.dispose("Stage 2 released");
  assert.equal(zsWorkers[0].terminated, true);
  assert.equal(zsWorkers[0].posted.some((m) => m.type === "dispose"), false);
  await assert.rejects(zp2, (err) => err?.isDisposed === true);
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

  const unsub = wireDropZone(zone, input, (f) => accepted.push(f), {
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

  // Capture-phase window drop clears hover state
  win.emit("drop", {}, true);
  assert.equal(zone.classList.contains("is-dragover"), false);

  zone.emit("drop", {
    preventDefault() {},
    stopPropagation() {
      stopped = true;
    },
    dataTransfer: { files: [{ name: "subtitles.srt", type: "text/plain" }] },
  });
  assert.equal(stopped, false);
  assert.equal(accepted.length, 1);

  zone.emit("drop", {
    preventDefault() {},
    dataTransfer: { files: [{ name: "photo.png", type: "image/png" }] },
  });
  assert.equal(rejected.length, 1);
  unsub();

  // Window paste respects e.defaultPrevented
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
    clipboardData: { files: [], getData: () => "Привет мир" },
  });
  assert.deepEqual(pastedTexts, ["Привет мир"]);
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
  const jsFiles = ["worker.js", "opus-ru.js", "opus-ru-core.mjs"];

  // Ensure NO acceptance.json exists (not created by leaf worker)
  assert.equal(fs.existsSync(path.join(MODEL_DIR, "acceptance.json")), false);

  const css = fs.readFileSync(path.join(MODEL_DIR, "opus-ru.css"), "utf8");
  assert.equal(
    /#[0-9a-fA-F]{3,8}\b/.test(css),
    false,
    "opus-ru.css must not contain raw hex colors",
  );
  assert.equal(
    /--(?:ok|err)\b/.test(css),
    false,
    "opus-ru.css must use --good/--bad, not --ok/--err",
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
    const raw = fs.readFileSync(path.join(MODEL_DIR, rel), "utf8");
    checkTjsPinHygiene(raw, rel);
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

    if (rel === "multi-model/index.html") {
      assert.match(html, /<div\s+data-model-pack><\/div>/);
      assert.match(html, /createModelPack\(/);
      assert.equal((html.match(/group:\s*false/g) || []).length, 2);
      assert.equal((html.match(/label:\s*["']Stage /g) || []).length, 2);
    }

    // Check every <details class="show-code"> has explicit <summary> and valid line bounds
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
      const lineCount = fs.readFileSync(targetAbs, "utf8").split("\n").length;
      assert.ok(
        Number(linesMatch[1]) >= 1 && Number(linesMatch[2]) <= lineCount,
        `${rel} show-code data-lines ${linesMatch[1]}-${
          linesMatch[2]
        } out of bounds (${lineCount}) for ${srcMatch[1]}`,
      );
    }

    // NON_LITERAL_STAGE_PATTERNS & STAGE_PATTERNS on <script> bodies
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
    "Xenova/opus-mt-ru-en",
  ]);

  // Schema validation for conformance.json and _questions.json
  const suite = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(suite), []);
  assert.deepEqual(suite.identity, {
    hfId: "Helsinki-NLP/opus-mt-ru-en",
    task: "translation",
    backend: "wasm",
  });

  const critique = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "_questions.json"), "utf8"));
  assert.deepEqual(validateCritique(critique), []);
  for (const g of critique.followUpGoals) {
    assert.ok(["additive-demo", "targeted-fix"].includes(g.kind));
  }
});
