// Unit, ragged-safe RFC 4180 CSV / OWASP formula-defense, lossless sanitized SRT, Hangul/Hanja/
// Konglish analytics, quote-aware Korean sentence splitting, NLI dynamic classNames mapping, worker
// FIFO/lifecycle, drop/paste wiring, STAGE_PATTERNS / NON_LITERAL_STAGE_PATTERNS, and static
// contract tests for models/opus-mt-ko-en/. Browser-free, network-free.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  analyzeKoreanText,
  BASICS_PRESETS,
  classifyPieceScript,
  COMBINED_MULTI_MB,
  computeSubwordFertility,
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
  formatI18nBatchJson,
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
  SPEECH_LEVEL_TRIPLES,
  splitKoreanSentences,
  SUBJECT_DROP_PAIRS,
  TASK,
  TRIAGE_PRESETS,
  UPSTREAM_MODEL,
  WILD_PROBES,
  WILD_STRESS_CASES,
} from "../models/opus-mt-ko-en/opus-ko-core.mjs";
import {
  OpusKoEngine,
  wireDropZone,
  wirePasteTextOrFile,
  ZeroShotStageClient,
} from "../models/opus-mt-ko-en/opus-ko.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");
const MODEL_DIR = path.join(ROOT, "models/opus-mt-ko-en");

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
  assert.equal(SLUG, "opus-mt-ko-en");
  assert.equal(UPSTREAM_MODEL, "Helsinki-NLP/opus-mt-ko-en");
  assert.equal(ONNX_REPO, "Xenova/opus-mt-ko-en");
  assert.equal(TASK, "translation");
  assert.equal(DTYPE, "q8");
  assert.equal(DEVICE, "wasm");
  assert.equal(RUNTIME, "transformers.js");
  assert.equal(LICENSE_NAME, "Apache-2.0");

  assert.equal(ENCODER_BYTES, 52899741);
  assert.equal(DECODER_BYTES, 60212803);
  assert.equal(MODEL_TOTAL_BYTES, 113112544);
  assert.equal(MODEL_SIZE_MB, 113.11);
  assert.equal(MODEL_VOCAB_SIZE, 65001);
  assert.equal(MODEL_MAX_LENGTH, 512);

  assert.equal(DEBERTA_ONNX_REPO, "Xenova/nli-deberta-v3-xsmall");
  assert.equal(DEBERTA_BYTES, 87246587);
  assert.equal(DEBERTA_SIZE_MB, 87.25);
  assert.equal(DEBERTA_LICENSE, "MIT");
  assert.equal(COMBINED_MULTI_MB, 200.36);

  assert.equal(OVERVIEW_PRESETS.length, 5);
  assert.equal(BASICS_PRESETS.length, 4);
  assert.equal(SPEECH_LEVEL_TRIPLES.length, 3);
  assert.equal(SUBJECT_DROP_PAIRS.length, 3);
  assert.equal(WILD_PROBES.length, 6);
  assert.equal(WILD_STRESS_CASES.length, 3);
  assert.equal(TRIAGE_PRESETS.length, 5);
  assert.equal(DEFAULT_TRIAGE_LABELS.length, 5);
});

test("analyzeKoreanText, classifyPieceScript, computeSubwordFertility, splitKoreanSentences, and computeWordDiff", () => {
  const ko = analyzeKoreanText("韓國과 미국 연구진은 AI 반도체 32.5% 개선을 발표했다.");
  assert.ok(ko.hangulSyllableCount > 12);
  assert.equal(ko.hanjaCount, 2);
  assert.equal(ko.latinCount, 2);
  assert.match(ko.scriptHint, /Hangul \+ Hanja/);

  assert.equal(classifyPieceScript("▁한국"), "hangul");
  assert.equal(classifyPieceScript("ㄱ"), "jamo");
  assert.equal(classifyPieceScript("韓"), "hanja");
  assert.equal(classifyPieceScript("▁AI"), "latin");
  assert.equal(classifyPieceScript("</s>"), "special");

  const fert = computeSubwordFertility("오늘 저녁에 만나요", [
    { id: 10, piece: "▁오늘" },
    { id: 11, piece: "▁저녁" },
    { id: 12, piece: "에" },
    { id: 13, piece: "▁만나" },
    { id: 14, piece: "요" },
    { id: 0, piece: "</s>" },
  ]);
  assert.equal(fert.tokenCount, 5);
  assert.equal(fert.eojeolCount, 3);
  assert.equal(fert.counts.hangul, 5);
  assert.equal(fert.counts.special, 1);

  // Quote-aware sentence splitter keeps multi-sentence quotes + quotative verb intact
  const segs = splitKoreanSentences(
    "김 대리는 “서버가 복구되었습니다. 지금 바로 배포할까요?”라고 물었다. 모두 고개를 끄덕였다. v3.7.5 기준 99.9% 안정적입니다.",
    { maxChars: 240 },
  );
  assert.equal(segs.length, 3);
  assert.equal(
    segs[0],
    "김 대리는 “서버가 복구되었습니다. 지금 바로 배포할까요?”라고 물었다.",
  );
  assert.equal(segs[1], "모두 고개를 끄덕였다.");
  assert.equal(segs[2], "v3.7.5 기준 99.9% 안정적입니다.");

  // Long clause cap splitting
  const longText =
    "첫 번째 단계에서는 브라우저 내 웹어셈블리 런타임을 초기화하고, 두 번째 단계에서는 한국어 문장을 문맥 단위로 분할하며, 세 번째 단계에서는 빔 서치 디코딩을 통해 영어 번역을 생성하고, 네 번째 단계에서는 결과를 검증합니다.";
  const capped = splitKoreanSentences(longText, { maxChars: 65 });
  assert.ok(capped.length >= 3);
  for (const s of capped) assert.ok([...s].length <= 65, `Segment exceeded cap: ${s}`);

  const metrics = computeTranslationMetrics({
    source: "이번 업데이트에서는 온디바이스 번역 엔진을 도입합니다.",
    translation: "This update introduces an on-device translation engine.",
    inTokens: 12,
    outTokens: 10,
    ms: 175,
  });
  assert.equal(metrics.eojeolCount, 6);
  assert.equal(metrics.enWords, 7);
  assert.equal(metrics.fertility, 2);
  assert.ok(metrics.tokensPerSec > 50);

  const diff = computeWordDiff(
    "We will deploy the model this afternoon.",
    "I will share the model results this afternoon.",
  );
  assert.equal(diff.identical, false);
  assert.ok(diff.aTokens.some((t) => t.kind === "changed" && t.text === "We"));
  assert.ok(diff.bTokens.some((t) => t.kind === "changed" && t.text === "I"));
});

test("lossless sanitized SRT, ragged-safe RFC 4180 CSV (Hangul density & OWASP formula defense), i18n JSON, and TXT", () => {
  const cues = parseSrt(PRACTICAL_SRT_SAMPLE);
  assert.equal(cues.length, 5);
  assert.equal(cues[0].timingLine, "00:00:01,200 --> 00:00:04,500");

  // Lossless sanitized SRT collapses /-{2,}>/g and blank lines in cue body
  assert.equal(
    sanitizeSrtBody("Step 1 --> Step 2\n   \t  \n\nNext ---> line"),
    "Step 1 → Step 2\nNext → line",
  );
  assert.equal(formatSrt([]), "");
  assert.equal(
    formatSrt(
      [
        {
          index: "1",
          timingLine: "00:00:01,000 --> 00:00:02,000",
          sourceText: "안녕하세요",
          translation: "",
        },
      ],
      { bilingual: true },
    ),
    "1\n00:00:01,000 --> 00:00:02,000\n안녕하세요\n",
  );
  const dirtyCues = [
    {
      index: "1",
      timingLine: "00:00:01,000 --> 00:00:03,000",
      sourceText: "안녕 --> 세계",
      translation: "Hello --> world\n\nSecond line ---> ok",
    },
  ];
  const srtOut = formatSrt(dirtyCues, { bilingual: false });
  assert.match(srtOut, /^1\n00:00:01,000 --> 00:00:03,000\nHello → world\nSecond line → ok\n$/);
  const reparsed = parseSrt(srtOut);
  assert.equal(reparsed.length, 1);
  assert.equal(reparsed[0].timingLine, "00:00:01,000 --> 00:00:03,000");

  const srtBi = formatSrt(dirtyCues, { bilingual: true });
  assert.match(srtBi, /Hello → world\nSecond line → ok\n안녕 → 세계/);

  assert.throws(() => parseSrt(""), /empty/i);
  assert.throws(() => parseSrt("just plain text"), /No valid SRT cues/i);

  // Plain batch parser
  const plainItems = parsePlainBatch(PRACTICAL_TXT_SAMPLE);
  assert.equal(plainItems.length, 3);

  // CSV parser auto-detects Hangul-density column
  const parsedCsv = parseCsv(PRACTICAL_CSV_SAMPLE);
  assert.equal(parsedCsv.rows.length, 5);
  assert.equal(parsedCsv.defaultTextCol, "ko_summary");

  // Ragged-safe CSV: shorter row AND wider row than header
  const raggedCsv = parseCsv(
    'id,note\nR1,"첫 번째 줄\n두 번째 줄",추가메모\nR2\n',
  );
  assert.deepEqual(raggedCsv.headers, ["id", "note", "col_3"]);
  assert.equal(raggedCsv.defaultTextCol, "note");
  assert.equal(raggedCsv.rows[0].col_3, "추가메모");
  assert.equal(raggedCsv.rows[1].note, "");
  assert.equal(raggedCsv.rows[1].col_3, "");

  // OWASP formula-injection defense: /^[ \t\r\n]*[=+\-@\t\r]/
  assert.equal(escapeCsvCell("=SUM(A1:A2)"), "'=SUM(A1:A2)");
  assert.equal(escapeCsvCell("  +cmd"), "'  +cmd");
  assert.equal(escapeCsvCell("\n-1+1"), '"\'\n-1+1"');
  assert.equal(escapeCsvCell('@HYPERLINK("x")'), '"\'@HYPERLINK(""x"")"');
  assert.equal(escapeCsvCell("\t=1"), "'\t=1");
  assert.equal(escapeCsvCell("\r=1"), '"\'\r=1"');

  // Explicit headers on 0 rows
  const zeroCsv = formatBatchCsv("csv", [], ["bug_id", "ko_summary"]);
  assert.equal(zeroCsv, "bug_id,ko_summary,en_translation,in_tokens,out_tokens,ms\r\n");
  const zeroSrtCsv = formatBatchCsv("srt", []);
  assert.equal(zeroSrtCsv, "cue_index,timing,ko_source,en_translation,in_tokens,out_tokens,ms\r\n");
  const zeroTriageCsv = formatTriageCsv([]);
  assert.equal(
    zeroTriageCsv,
    "ticket_id,ko_feedback,en_translation,top_queue,top_score,entailment_prob,contradiction_prob,stage1_ms,stage2_ms\r\n",
  );

  // JSON & i18n JSON exports use upstreamModel:, never bare model:
  const jsonStr = formatTranslationJson({
    route: "models/opus-mt-ko-en/",
    mode: "overview",
    items: [{ source: "안녕하세요", translation: "Hello" }],
    stats: { ms: 120, nanCount: 0 },
    numBeams: 1,
    maxNewTokens: 256,
  });
  const parsedJson = JSON.parse(jsonStr);
  assert.equal(parsedJson.upstreamModel, UPSTREAM_MODEL);
  assert.equal(parsedJson.onnxRepo, ONNX_REPO);
  assert.equal("model" in parsedJson, false);

  const i18nJson = JSON.parse(
    formatI18nBatchJson({
      route: "models/opus-mt-ko-en/practical/",
      mode: "csv",
      items: [{
        index: "1",
        key: "BUG-201",
        sourceText: "로그인 오류",
        translation: "Login error",
      }],
      stats: { completed: 1, total: 1 },
      numBeams: 1,
      maxNewTokens: 192,
    }),
  );
  assert.equal(i18nJson.upstreamModel, UPSTREAM_MODEL);
  assert.equal(i18nJson.messages["BUG-201"].en, "Login error");

  const txtOut = formatTranslationTxt([{ source: "안녕하세요", translation: "Hello" }], {
    bilingual: true,
  });
  assert.equal(txtOut, "[KO] 안녕하세요\n[EN] Hello\n");
});

test("mapNliDistribution maps res.classNames dynamically regardless of index order", () => {
  const deb = mapNliDistribution(
    ["contradiction", "entailment", "neutral"],
    [-2.5, 3.1, 0.2],
    [0.01, 0.92, 0.07],
  );
  assert.equal(deb.entailment.prob, 0.92);
  assert.equal(deb.entailment.logit, 3.1);
  assert.equal(deb.neutral.prob, 0.07);
  assert.equal(deb.contradiction.prob, 0.01);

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
      ticketId: "KO-4821",
      sourceText: "환불해 주세요",
      translation: "Please refund it",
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

test("OpusKoEngine & ZeroShotStageClient enforce coalesced load, FIFO, cancelBatch, and dispose(isDisposed)", async () => {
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

  const engine = new OpusKoEngine({ workerFactory: (url) => new FakeWorker(url) });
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
  const p1 = engine.translate({ text: "하나." });
  const p2 = engine.translate({ text: "둘." });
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
  assert.equal(workers[1].posted.filter((m) => m.type === "translate").length, 2);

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

  const unsub = wireDropZone(zone, input, (f, all) => accepted.push({ f, all }), {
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
    clipboardData: { files: [], getData: () => "안녕하세요" },
  });
  assert.deepEqual(pastedTexts, ["안녕하세요"]);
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
  const jsFiles = ["worker.js", "opus-ko.js", "opus-ko-core.mjs"];

  // Ensure NO acceptance.json exists (not created by leaf worker)
  assert.equal(fs.existsSync(path.join(MODEL_DIR, "acceptance.json")), false);

  const css = fs.readFileSync(path.join(MODEL_DIR, "opus-ko.css"), "utf8");
  assert.equal(
    /#[0-9a-fA-F]{3,8}\b/.test(css),
    false,
    "opus-ko.css must not contain raw hex colors",
  );
  assert.equal(
    /--(?:ok|err)\b/.test(css),
    false,
    "opus-ko.css must use --good/--bad, not --ok/--err",
  );
  assert.match(css, /footer\.byline a/);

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

    if (rel === "basics/index.html") {
      assert.match(html, /\bbeamBusy\b/);
      assert.match(html, /\bablationBusy\b/);
    }

    if (rel === "multi-model/index.html") {
      assert.match(html, /<div\s+data-model-pack><\/div>[\s\S]*class="ko-stage-cards"/);
      assert.match(html, /createModelPack\(/);
      assert.equal((html.match(/group:\s*false/g) || []).length, 2);
      assert.equal((html.match(/label:\s*["']Stage /g) || []).length, 2);
      assert.match(html, /s1ReleasedAt\s*=\s*-Infinity/);
      assert.match(html, /s2ReleasedAt\s*=\s*-Infinity/);
      assert.match(html, /getSnapshot\?\.\(\)/);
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
    "Xenova/opus-mt-ko-en",
  ]);

  // Schema validation for conformance.json and _questions.json
  const suite = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(suite), []);
  assert.deepEqual(suite.identity, {
    hfId: "Helsinki-NLP/opus-mt-ko-en",
    task: "translation",
    backend: "wasm",
  });

  const critique = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "_questions.json"), "utf8"));
  assert.deepEqual(validateCritique(critique), []);
  for (const g of critique.followUpGoals) {
    assert.ok(["additive-demo", "targeted-fix"].includes(g.kind));
  }
});
