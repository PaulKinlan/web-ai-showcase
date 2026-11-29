// Unit, worker-lifecycle, formula-safe export, static-invariant, NON_LITERAL_STAGE_PATTERNS,
// Show-the-code boundary + brace-balance, version-pin hygiene, and conformance/critique schema tests
// for models/mdeberta-v3-base-squad2/.
import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  aggregateOpenBookResults,
  ARCHITECTURE,
  AUDIT_PRESETS,
  CALIBRATION_PACK,
  clampNumber,
  computeCalibrationCurve,
  computeSentenceCoverage,
  CORPUS_PRESETS,
  cosineSimilarity,
  countNonFinite,
  decideAbstention,
  DEFAULT_ABSTENTION_THRESHOLD,
  E5_DIM,
  E5_LICENSE,
  E5_REPO,
  E5_SIZE_MB,
  escapeCsvCell,
  findContextTokenRange,
  formatAuditCsv,
  formatAuditJson,
  formatOpenBookCsv,
  formatOpenBookJson,
  getPresetById,
  LICENSE_SPDX,
  locateSpanInContext,
  MAX_SEQ_LENGTH,
  MODEL_BYTES,
  MODEL_DTYPE,
  MODEL_FILE,
  MODEL_REPO,
  MODEL_SIZE_MB,
  MODEL_TYPE,
  NUM_LAYERS,
  parseCsvRows,
  parseUploadedAuditInput,
  PERTURBATION_PRESETS,
  QA_PRESETS,
  rankPassagesByQuery,
  segmentContextBySpan,
  softmaxOverIndices,
  splitSentencesWithOffsets,
  UPSTREAM_REPO,
  VOCAB_SIZE,
} from "../models/mdeberta-v3-base-squad2/mdeberta-core.mjs";
import {
  MdebertaQaEngine,
  MultilingualE5StageClient,
} from "../models/mdeberta-v3-base-squad2/mdeberta-client.js";
import { computeSuiteHash, validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");
const MODEL_DIR = path.join(ROOT, "models", "mdeberta-v3-base-squad2");

const NON_LITERAL_STAGE_PATTERNS = [
  /\bpipeline\s*\(\s*["'`][^"'`]*["'`]\s*,\s*(?!["'`)\s])/g,
  /(?<![\w$-])modelId\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
  /(?<![\w$-])model\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
  /\bfrom_?pretrained\s*\(\s*(?!["'`)\s])/gi,
];

const HTML_ROUTES = [
  path.join(MODEL_DIR, "index.html"),
  path.join(MODEL_DIR, "basics", "index.html"),
  path.join(MODEL_DIR, "practical", "index.html"),
  path.join(MODEL_DIR, "wild", "index.html"),
  path.join(MODEL_DIR, "multi-model", "index.html"),
];
const JS_FILES = [
  path.join(MODEL_DIR, "worker.js"),
  path.join(MODEL_DIR, "mdeberta-core.mjs"),
  path.join(MODEL_DIR, "mdeberta-client.js"),
];
const CSS_FILES = [path.join(MODEL_DIR, "mdeberta.css")];
const JSON_FILES = [
  path.join(MODEL_DIR, "conformance.json"),
  path.join(MODEL_DIR, "_questions.json"),
];

function stripHtmlNonScript(html) {
  const scripts = [];
  for (const m of html.matchAll(/<script\b[^>]*>([\s\S]*?)<\/script>/gi)) {
    scripts.push(m[1]);
  }
  return scripts.join("\n");
}

function stripCommentsAndStrings(src) {
  let out = "";
  let i = 0;
  while (i < src.length) {
    const ch = src[i];
    const next = src[i + 1];
    if (ch === "/" && next === "/") {
      while (i < src.length && src[i] !== "\n") {
        out += " ";
        i++;
      }
    } else if (ch === "/" && next === "*") {
      out += "  ";
      i += 2;
      while (i < src.length && !(src[i] === "*" && src[i + 1] === "/")) {
        out += src[i] === "\n" ? "\n" : " ";
        i++;
      }
      if (i < src.length) {
        out += "  ";
        i += 2;
      }
    } else if (ch === '"' || ch === "'" || ch === "`") {
      const q = ch;
      out += q;
      i++;
      while (i < src.length && src[i] !== q) {
        if (src[i] === "\\") {
          out += "  ";
          i += 2;
          continue;
        }
        out += src[i] === "\n" ? "\n" : " ";
        i++;
      }
      if (i < src.length) {
        out += q;
        i++;
      }
    } else {
      out += ch;
      i++;
    }
  }
  return out;
}

class MockWorker {
  constructor(url) {
    this.url = url;
    this.sent = [];
    this.terminated = false;
    this.listeners = new Map();
  }
  addEventListener(type, fn) {
    if (!this.listeners.has(type)) this.listeners.set(type, []);
    this.listeners.get(type).push(fn);
  }
  postMessage(msg) {
    this.sent.push(msg);
  }
  terminate() {
    this.terminated = true;
  }
  emit(type, payload) {
    for (const fn of this.listeners.get(type) || []) {
      fn(type === "message" ? { data: payload } : payload);
    }
  }
}

test("metadata constants, DeBERTa-v2 SPM range, softmax over [CLS]+context, and multilingual span locator", () => {
  assert.equal(UPSTREAM_REPO, "timpal0l/mdeberta-v3-base-squad2");
  assert.equal(MODEL_REPO, "onnx-community/mdeberta-v3-base-squad2-ONNX");
  assert.equal(MODEL_FILE, "onnx/model_quantized.onnx");
  assert.equal(MODEL_BYTES, 333_451_362);
  assert.equal(MODEL_SIZE_MB, 333.45);
  assert.equal(MODEL_DTYPE, "q8");
  assert.equal(LICENSE_SPDX, "MIT");
  assert.equal(MODEL_TYPE, "deberta-v2");
  assert.equal(ARCHITECTURE, "DebertaV2ForQuestionAnswering");
  assert.equal(NUM_LAYERS, 12);
  assert.equal(VOCAB_SIZE, 251_000);
  assert.equal(MAX_SEQ_LENGTH, 512);
  assert.equal(E5_REPO, "Xenova/multilingual-e5-small");
  assert.equal(E5_SIZE_MB, 118);
  assert.equal(E5_DIM, 384);
  assert.equal(E5_LICENSE, "MIT");

  assert.equal(clampNumber(1.5, 0, 1), 1);
  assert.equal(clampNumber("abc", 0, 1, 0.25), 0.25);
  assert.equal(countNonFinite([0.1, 0.2], [1, 2]), 0);
  assert.equal(countNonFinite([0.1, Number.NaN, Number.POSITIVE_INFINITY]), 2);

  // DeBERTa-v2 sequence: [CLS]=1 q1 q2 [SEP]=2 c1 c2 c3 [SEP]=2 with token_type_ids
  const ids = [1, 10, 11, 2, 20, 21, 22, 2];
  const tt = [0, 0, 0, 0, 1, 1, 1, 1];
  const rangeTT = findContextTokenRange(ids, 2, tt);
  assert.equal(rangeTT.ctxStart, 4);
  assert.equal(rangeTT.ctxEnd, 6);
  const rangeSep = findContextTokenRange(ids, 2);
  assert.equal(rangeSep.ctxStart, 4);
  assert.equal(rangeSep.ctxEnd, 6);

  const probs = softmaxOverIndices([6, 0, 0, 0, 0, 0, 0, 0], [0, 4, 5, 6]);
  assert.ok(probs[0] > 0.99);
  assert.ok(Math.abs(probs[0] + probs[4] + probs[5] + probs[6] - 1) < 1e-12);

  const deCtx =
    "Wilhelm Conrad Röntgen entdeckte am 8. November 1895 in Würzburg die Röntgenstrahlen.";
  const locDe = locateSpanInContext(deCtx, " Würzburg");
  assert.equal(locDe.located, true);
  assert.equal(deCtx.slice(locDe.start, locDe.end), "Würzburg");

  const zhCtx = "陈明博士于1998年在上海创立了光学精密实验室。";
  const locZh = locateSpanInContext(zhCtx, "在上海");
  assert.equal(locZh.located, true);
  assert.equal(zhCtx.slice(locZh.start, locZh.end), "在上海");

  const segs = segmentContextBySpan(deCtx, locDe.start, locDe.end);
  assert.equal(segs.length, 3);
  assert.equal(segs[1].highlighted, true);
  assert.equal(segs[1].text, "Würzburg");
});

test("abstention clamping, calibration curve, CSV/JSON upload parser, coverage heat-map, and open-book aggregation", () => {
  assert.equal(decideAbstention(0.75, 0.01, DEFAULT_ABSTENTION_THRESHOLD).abstained, false);
  assert.equal(decideAbstention(0.02, 0.73, DEFAULT_ABSTENTION_THRESHOLD).abstained, true);
  assert.equal(decideAbstention(0.001, 0.99, 0).abstained, false);
  assert.equal(decideAbstention(0.99, 0.001, 1).abstained, true);
  assert.equal(decideAbstention(0.5, 0.1, Number.NaN).threshold, DEFAULT_ABSTENTION_THRESHOLD);

  const samples = [
    { answerable: true, topScore: 0.65 },
    { answerable: true, topScore: 0.73 },
    { answerable: false, topScore: 0.01 },
    { answerable: false, topScore: 0.15 },
  ];
  const { points, bestPoint } = computeCalibrationCurve(samples, 21);
  assert.equal(points.length, 21);
  assert.equal(bestPoint.accuracy, 1);
  assert.equal(bestPoint.hallucinationRate, 0);

  const csvRows = parseCsvRows('label,question,context\n"DE","Wo?","In Berlin."');
  assert.equal(csvRows.length, 2);
  const parsedCsv = parseUploadedAuditInput(
    "queries.csv",
    'label,question,context\n"DE","Wo?","In Berlin."',
  );
  assert.equal(parsedCsv.kind, "batch-pairs");
  assert.equal(parsedCsv.items[0].question, "Wo?");
  const parsedJson = parseUploadedAuditInput(
    "batch.json",
    JSON.stringify([{ label: "F1", question: "When?", context: "In 2026." }]),
  );
  assert.equal(parsedJson.kind, "batch-pairs");
  assert.equal(parsedJson.items[0].context, "In 2026.");
  assert.throws(() => parseUploadedAuditInput("bad.csv", "col1\nval1"), /question/);

  const zhPassage = "陈明博士于1998年在上海创立了实验室。该实验室于2012年推出了量子传感器。";
  const sents = splitSentencesWithOffsets(zhPassage);
  assert.equal(sents.length, 2);
  const loc = locateSpanInContext(zhPassage, "在上海");
  const cov = computeSentenceCoverage(
    sents,
    [
      { question: "City?", topScore: 0.77, answer: loc.answer, start: loc.start, end: loc.end },
      { question: "Trap?", topScore: 0.02, answer: "1998", start: 5, end: 9 },
    ],
    0.25,
  );
  assert.equal(cov.citedSentenceCount, 1);
  assert.equal(cov.answeredCount, 1);
  assert.equal(cov.abstainedCount, 1);

  assert.ok(Math.abs(cosineSimilarity([1, 0], [1, 0]) - 1) < 1e-12);
  const docs = [
    { id: "d1", title: "Doc 1", lang: "DE", text: "In Würzburg." },
    { id: "d2", title: "Doc 2", lang: "FR", text: "À Lisbonne." },
  ];
  const ranked = rankPassagesByQuery([1, 0], docs, [[0.9, 0.1], [0.1, 0.9]], 2);
  assert.equal(ranked.topDocs[0].id, "d1");

  const aggWin = aggregateOpenBookResults(
    ranked.topDocs,
    [
      {
        answers: [{ answer: "Würzburg", score: 0.65, start: 3, end: 11 }],
        nullProb: 0.01,
        nanCount: 0,
      },
      {
        answers: [{ answer: "Lisbonne", score: 0.02, start: 2, end: 10 }],
        nullProb: 0.85,
        nanCount: 0,
      },
    ],
    0.25,
  );
  assert.equal(aggWin.corpusAbstained, false);
  assert.equal(aggWin.winner.answer, "Würzburg");

  const aggAbstain = aggregateOpenBookResults(
    ranked.topDocs,
    [
      {
        answers: [{ answer: "Würzburg", score: 0.05, start: 3, end: 11 }],
        nullProb: 0.72,
        nanCount: 0,
      },
      {
        answers: [{ answer: "Lisbonne", score: 0.02, start: 2, end: 10 }],
        nullProb: 0.85,
        nanCount: 0,
      },
    ],
    0.25,
  );
  assert.equal(aggAbstain.corpusAbstained, true);
  assert.equal(aggAbstain.winner, null);
});

test("OWASP formula-safe RFC 4180 CSV & JSON exports include upstreamModel and neutralize formulas", () => {
  assert.equal(escapeCsvCell("=SUM(A1:A2)"), "'=SUM(A1:A2)");
  assert.equal(escapeCsvCell("+cmd|' /C calc'!A0"), "'+cmd|' /C calc'!A0");
  assert.equal(escapeCsvCell("-2+3"), "'-2+3");
  assert.equal(escapeCsvCell("@evil"), "'@evil");
  assert.equal(escapeCsvCell("\tTab"), "'\tTab");
  assert.equal(escapeCsvCell("  =SUM(A1:A2)"), "'  =SUM(A1:A2)");
  assert.equal(escapeCsvCell("\n=SUM(A1:A2)"), '"\'\n=SUM(A1:A2)"');

  const rows = [
    {
      label: "=Injected",
      question: "Q1?",
      abstained: false,
      answer: "1901",
      spanScore: 0.65,
      nullProb: 0.001,
      start: 70,
      end: 74,
    },
    {
      label: "Missing",
      question: "Q2?",
      abstained: true,
      answer: "bad",
      spanScore: 0.01,
      nullProb: 0.73,
      start: 0,
      end: 3,
    },
  ];
  const csv = formatAuditCsv(rows, { threshold: 0.25 });
  assert.ok(csv.includes("'=Injected"));
  assert.ok(csv.includes(",ABSTAINED,,0.010000,0.730000,,,"));
  assert.ok(csv.includes("timpal0l/mdeberta-v3-base-squad2"));
  assert.ok(csv.includes("onnx-community/mdeberta-v3-base-squad2-ONNX"));
  assert.ok(csv.endsWith("\r\n"));

  const parsed = JSON.parse(formatAuditJson(rows, { threshold: 0, documentTitle: "DSGVO" }));
  assert.equal(parsed.upstreamModel, "timpal0l/mdeberta-v3-base-squad2");
  assert.equal(parsed.modelRepo, "onnx-community/mdeberta-v3-base-squad2-ONNX");
  assert.equal(parsed.license, "MIT");
  assert.equal(parsed.threshold, 0);
  assert.equal(parsed.fields[1].status, "ABSTAINED");
  assert.equal(parsed.fields[1].extractedValue, null);

  const obCsv = formatOpenBookCsv(
    {
      threshold: 0.25,
      rows: [{
        docId: "d1",
        title: "+Sheet",
        lang: "DE",
        similarity: 0.85,
        abstained: false,
        answer: "1901",
        spanScore: 0.65,
        nullProb: 0.001,
        start: 5,
        end: 9,
      }],
    },
    {},
  );
  assert.ok(obCsv.includes("'+Sheet"));
  assert.ok(obCsv.includes("Xenova/multilingual-e5-small"));
  assert.ok(obCsv.includes("timpal0l/mdeberta-v3-base-squad2"));

  const obJson = JSON.parse(
    formatOpenBookJson(
      { threshold: 0.25, corpusAbstained: true, winner: null, rows: [] },
      { question: "Unanswerable?", corpusName: "Global KB" },
    ),
  );
  assert.equal(obJson.corpusAbstained, true);
  assert.equal(obJson.upstreamModel, "timpal0l/mdeberta-v3-base-squad2");
  assert.equal(obJson.stage1Model, "Xenova/multilingual-e5-small");
  assert.equal(obJson.stage2License, "MIT");
});

test("MdebertaQaEngine & MultilingualE5StageClient enforce coalesced load, strict FIFO, and err.isDisposed", async () => {
  const qaWorkers = [];
  const qa = new MdebertaQaEngine({
    workerFactory: (url) => {
      const w = new MockWorker(url);
      qaWorkers.push(w);
      return w;
    },
  });

  const l1 = qa.load();
  const l2 = qa.load();
  assert.equal(qaWorkers.length, 1);
  assert.ok(String(qaWorkers[0].url).endsWith("/models/mdeberta-v3-base-squad2/worker.js"));
  assert.equal(qaWorkers[0].sent.length, 1);
  assert.equal(qaWorkers[0].sent[0].type, "load");

  qaWorkers[0].emit("message", { type: "ready", device: "wasm", dtype: "q8" });
  await Promise.all([l1, l2]);
  assert.equal(qa.ready, true);

  const a1 = qa.answer({ question: "Q1", context: "C1" });
  const a2 = qa.answer({ question: "Q2", context: "C2" });
  assert.equal(qaWorkers[0].sent.length, 2);
  qaWorkers[0].emit("message", {
    type: "result",
    id: qaWorkers[0].sent[1].id,
    topScore: 0.7,
    answers: [],
  });
  await a1;
  assert.equal(qaWorkers[0].sent.length, 3);

  qa.dispose("user clicked release");
  assert.equal(qaWorkers[0].sent[3].type, "dispose");
  assert.equal(qaWorkers[0].terminated, true);
  await assert.rejects(a2, (err) => err?.isDisposed === true);

  const e5Workers = [];
  const e5 = new MultilingualE5StageClient({
    workerFactory: (url) => {
      const w = new MockWorker(url);
      e5Workers.push(w);
      return w;
    },
  });
  const e5Load = e5.load();
  assert.ok(String(e5Workers[0].url).endsWith("/models/multilingual-e5-small/worker.js"));
  e5Workers[0].emit("message", { type: "ready", device: "wasm" });
  await e5Load;
  const emb1 = e5.embed([{ text: "hello", kind: "query" }]);
  const emb2 = e5.embed([{ text: "world", kind: "passage" }]);
  assert.equal(e5Workers[0].sent.length, 2);
  assert.equal(e5Workers[0].sent[1].type, "embed");
  assert.deepEqual(e5Workers[0].sent[1].items, [{ text: "hello", kind: "query" }]);
  e5Workers[0].emit("message", {
    type: "embed",
    id: e5Workers[0].sent[1].id,
    vectors: [[1, 0]],
    sims: [[1]],
    ms: 4,
  });
  const r1 = await emb1;
  assert.equal(r1.vectors.length, 1);
  assert.equal(e5Workers[0].sent.length, 3);
  e5.dispose("release e5");
  assert.equal(e5Workers[0].terminated, true);
  await assert.rejects(emb2, (err) => err?.isDisposed === true);
});

test("presets, static invariants, pin hygiene, NON_LITERAL_STAGE_PATTERNS, Show-the-code boundaries, and schemas", () => {
  assert.ok(QA_PRESETS.length >= 4);
  assert.equal(getPresetById("de-history").id, "de-history");
  assert.ok(
    QA_PRESETS.every((p) =>
      p.questions.some((q) => q.answerable) && p.questions.some((q) => !q.answerable)
    ),
  );
  assert.equal(CALIBRATION_PACK.probes.length, 6);
  assert.equal(CALIBRATION_PACK.probes.filter((p) => p.answerable).length, 3);
  assert.equal(CALIBRATION_PACK.probes.filter((p) => !p.answerable).length, 3);
  assert.ok(AUDIT_PRESETS.length >= 3);
  assert.ok(PERTURBATION_PRESETS.length >= 3);
  assert.ok(CORPUS_PRESETS.length >= 2);

  for (const p of PERTURBATION_PRESETS) {
    for (const ko of p.knockouts) {
      assert.ok(p.passage.includes(ko.target), `knock-out ${ko.id} target missing in ${p.id}`);
    }
  }

  assert.equal(fs.existsSync(path.join(MODEL_DIR, "acceptance.json")), false);

  const auditTransformersRe = /@huggingface\/transformers@([^/ \t"'<>`]+)/g;
  const auditOrtRe = /onnxruntime-web@([^/ \t"'<>`]+)/g;
  for (const file of [...HTML_ROUTES, ...JS_FILES, ...JSON_FILES]) {
    const src = fs.readFileSync(file, "utf8");
    const rel = path.relative(ROOT, file);
    for (const m of src.matchAll(auditTransformersRe)) {
      assert.match(
        m[1],
        /^\d+\.\d+\.\d+$/,
        `Invalid non-semver transformers pin token in ${rel}: ${m[0]}`,
      );
    }
    for (const m of src.matchAll(auditOrtRe)) {
      assert.match(m[1], /^\d+\.\d+\.\d+$/, `Invalid non-semver ORT pin token in ${rel}: ${m[0]}`);
    }
  }

  for (const file of [...HTML_ROUTES, ...JS_FILES, ...CSS_FILES]) {
    const src = fs.readFileSync(file, "utf8");
    const rel = path.relative(ROOT, file);
    assert.doesNotMatch(src, /\.innerHTML\b/, `Found forbidden .innerHTML in ${rel}`);
    assert.doesNotMatch(src, /--(?:ok|err)\b/, `Found forbidden --ok/--err token in ${rel}`);
    if (file.endsWith(".css")) {
      assert.doesNotMatch(src, /#[0-9a-fA-F]{3,8}\b/, `Found raw hex color in ${rel}`);
    } else if (file.endsWith(".html")) {
      assert.doesNotMatch(
        stripHtmlNonScript(src),
        /["'`]#[0-9a-fA-F]{3,8}["'`]/,
        `Found raw hex in script of ${rel}`,
      );
      assert.doesNotMatch(
        src,
        /Number\(\$\("(?:thresholdInput|calThreshold)"\)\.value\)\s*\|\|/,
        `${rel} uses || fallback on threshold`,
      );
    } else {
      assert.doesNotMatch(src, /["'`]#[0-9a-fA-F]{3,8}["'`]/, `Found raw hex color in ${rel}`);
    }

    if (!file.endsWith(".css")) {
      const scanSrc = file.endsWith(".html") ? stripHtmlNonScript(src) : src;
      const blanked = stripCommentsAndStrings(scanSrc);
      for (const re of NON_LITERAL_STAGE_PATTERNS) {
        re.lastIndex = 0;
        const hit = re.exec(blanked);
        assert.equal(hit, null, `NON_LITERAL_STAGE_PATTERNS hit in ${rel}: ${hit?.[0]}`);
      }
    }
  }

  const workerSrc = fs.readFileSync(path.join(MODEL_DIR, "worker.js"), "utf8");
  assert.match(
    workerSrc,
    /import\s*\{\s*TRANSFORMERS_URL\s*\}\s*from\s*"\.\.\/\.\.\/lib\/webai\.js"/,
  );
  assert.doesNotMatch(workerSrc, /cdn\.jsdelivr\.net\/npm\/@huggingface\/transformers@/);
  assert.doesNotMatch(workerSrc, /handle_impossible_answer/);
  assert.match(
    workerSrc,
    /pipeline\(\s*"question-answering",\s*"onnx-community\/mdeberta-v3-base-squad2-ONNX"/,
  );
  assert.match(workerSrc, /\{\s*top_k:\s*k\s*\}/);
  for (
    const token of [
      "disposeEpoch",
      "loadEpoch",
      "cancelledByEpoch",
      "enqueueOp",
      "reqDisposeEpoch",
      "old.dispose?.()",
      "old.model?.dispose?.()",
      "loadedPipe.dispose?.()",
    ]
  ) {
    assert.ok(workerSrc.includes(token), `worker.js missing lifecycle guard: ${token}`);
  }
  for (const t of ["load", "answer", "batch"]) {
    const re = new RegExp(
      `type === "${t}"\\) \\{\\s*const reqDisposeEpoch = disposeEpoch;\\s*await enqueueOp`,
    );
    assert.match(
      workerSrc,
      re,
      `worker.js must capture reqDisposeEpoch synchronously before enqueueOp for ${t}`,
    );
  }
  assert.match(workerSrc, /await ensureLoaded\(\);\s*const myLoadEpoch = loadEpoch;/);
  const allow = fs.readFileSync(path.join(ROOT, "scripts", "runtime-pin-allowlist.json"), "utf8");
  assert.doesNotMatch(allow, /mdeberta-v3-base-squad2/);

  const clientSrc = fs.readFileSync(path.join(MODEL_DIR, "mdeberta-client.js"), "utf8");
  assert.match(
    clientSrc,
    /new URL\("\.\.\/multilingual-e5-small\/worker\.js", import\.meta\.url\)/,
  );
  assert.match(clientSrc, /type: "embed", id, items/);
  assert.ok(clientSrc.includes("CSS.highlights"));

  const mmHtml = fs.readFileSync(path.join(MODEL_DIR, "multi-model", "index.html"), "utf8");
  assert.ok(mmHtml.includes('modelId: "Xenova/multilingual-e5-small"'));
  assert.ok(mmHtml.includes('modelId: "onnx-community/mdeberta-v3-base-squad2-ONNX"'));
  assert.ok(mmHtml.includes("<div data-model-pack></div>"));
  assert.ok(mmHtml.includes("createModelPack"));
  assert.ok(mmHtml.includes("group: false"));
  assert.ok(mmHtml.includes("s1ReleasedAt = -Infinity"));
  assert.ok(mmHtml.includes("s2ReleasedAt = -Infinity"));
  assert.ok(mmHtml.includes("siblingLoader?.getSnapshot?.()"));
  assert.ok(mmHtml.includes("stage2Busy"));
  assert.ok(mmHtml.includes("clearInputError"));
  assert.ok(mmHtml.includes("handleFiles("));
  assert.ok(mmHtml.includes("finally {"));
  assert.ok(mmHtml.indexOf("<div data-model-pack></div>") < mmHtml.indexOf('class="stage-cards"'));

  for (const file of HTML_ROUTES) {
    const html = fs.readFileSync(file, "utf8");
    const rel = path.relative(ROOT, file);
    assert.ok(html.includes("<main>"), `${rel} missing <main>`);
    assert.ok(html.includes('class="crumbs"'), `${rel} missing .crumbs nav`);
    assert.ok(html.includes('class="ladder-nav"'), `${rel} missing .ladder-nav`);
    assert.ok(html.includes("createModelLoader"), `${rel} missing createModelLoader`);
    assert.ok(
      html.includes('modelId: "onnx-community/mdeberta-v3-base-squad2-ONNX"'),
      `${rel} missing literal modelId`,
    );
    assert.ok(html.includes("timpal0l/mdeberta-v3-base-squad2"), `${rel} missing upstream ID`);
    assert.ok(html.includes("MIT"), `${rel} missing MIT license disclosure`);
    assert.ok(html.includes('role="status"'), `${rel} missing live status region`);
    assert.ok(html.includes("clearInputError"), `${rel} missing clearInputError()`);
  }

  let panelCount = 0;
  for (const route of HTML_ROUTES) {
    const html = fs.readFileSync(route, "utf8");
    const panels = [
      ...html.matchAll(/<details class="show-code" data-src="([^"]+)" data-lines="(\d+)-(\d+)"/g),
    ];
    assert.ok(
      panels.length >= 2,
      `${path.relative(ROOT, route)} should have >=2 Show the code disclosures`,
    );
    for (const [, src, s, e] of panels) {
      panelCount++;
      const target = path.resolve(path.dirname(route), src);
      assert.ok(fs.existsSync(target), `Show the code target missing: ${src}`);
      const lines = fs.readFileSync(target, "utf8").split("\n");
      const start = Number(s);
      const end = Number(e);
      assert.ok(
        start >= 1 && end <= lines.length && end > start,
        `Invalid range ${s}-${e} for ${src}`,
      );
      const first = lines[start - 1];
      assert.match(
        first,
        /^(\/\*\*|export (async )?function |async function |function |export class )/,
        `${src}:${start} must start at doc comment or declaration, got: ${first}`,
      );
      assert.equal(lines[end - 1], "}", `${src}:${end} must end at column-0 closing brace`);
      let depth = 0;
      for (const l of lines.slice(start - 1, end)) {
        for (const ch of l) {
          if (ch === "{") depth++;
          else if (ch === "}") depth--;
        }
      }
      assert.equal(depth, 0, `${src}:${s}-${e} must have balanced {} braces`);
    }
  }
  assert.equal(panelCount, 12);

  const suite = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(suite), []);
  assert.equal(suite.id, "mdeberta-v3-base-squad2");
  assert.equal(suite.identity.hfId, "timpal0l/mdeberta-v3-base-squad2");
  assert.equal(suite.suiteHash, computeSuiteHash(suite.assertions));

  const critique = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "_questions.json"), "utf8"));
  assert.deepEqual(validateCritique(critique), []);
  assert.equal(critique.id, "mdeberta-v3-base-squad2");
  assert.ok(critique.guidanceConsulted.length >= 3);
  assert.ok((critique.followUpGoals || []).length >= 1);
});
