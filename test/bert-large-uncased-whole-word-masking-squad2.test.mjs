// Unit, lifecycle, 24-layer WWM SQuAD 2.0 abstention & entropy sharpness, 384/512 doc_stride
// chunking, ragged RFC 4180 CSV parser, OWASP formula-safe CSV/MD/JSON export, Stage 1
// all-MiniLM-L12-v2 -> Stage 2 BERT-Large WWM RAG aggregation, static-invariant,
// NON_LITERAL_STAGE_PATTERNS, and conformance/critique schema tests for
// models/bert-large-uncased-whole-word-masking-squad2/.
import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  aggregateOpenBookResults,
  ARCHITECTURE,
  autoSelectContextColumn,
  BASE_PRETRAIN_REPO,
  BASICS_PROBES,
  clampNumber,
  COMBINED_PIPELINE_MB,
  computeBoundarySharpness,
  computeDistributionEntropy,
  cosineSimilarity,
  countNonFinite,
  decideAbstention,
  decodeCandidateSpans,
  DO_LOWER_CASE,
  escapeCsvCell,
  findContextTokenRange,
  FIRST_VISIT_BYTES,
  FIRST_VISIT_SIZE_MB,
  formatExportCsv,
  formatExportJson,
  formatExtractionMarkdown,
  getOverviewPreset,
  HIDDEN_SIZE,
  INTERMEDIATE_SIZE,
  LICENSE_SPDX,
  locateSpanInContext,
  MAX_SEQ_LENGTH,
  mergeWindowAnswers,
  MODEL_BYTES,
  MODEL_DTYPE,
  MODEL_FILE,
  MODEL_REPO,
  MODEL_SIZE_MB,
  MULTIMODEL_PRESETS,
  NUM_HEADS,
  NUM_LAYERS,
  OVERVIEW_PRESETS,
  PARAM_COUNT_M,
  parseRfc4180Csv,
  parseUploadedDocumentOrBatch,
  PRACTICAL_TEMPLATES,
  rankPassagesByEmbedding,
  segmentContextBySpan,
  softmaxOverIndices,
  splitContextWindows,
  splitTokenWindows,
  SQUAD_VERSION,
  STAGE1_DTYPE,
  STAGE1_LICENSE,
  STAGE1_REPO,
  STAGE1_SIZE_MB,
  summarizeWordPieceSpan,
  UPSTREAM_REPO,
  VOCAB_SIZE,
  WILD_PROBES,
} from "../models/bert-large-uncased-whole-word-masking-squad2/bert-large-wwm-core.mjs";
import {
  BertLargeWwmQaEngine,
  MiniLmStage1RetrieverClient,
} from "../models/bert-large-uncased-whole-word-masking-squad2/bert-large-wwm.js";
import { computeSuiteHash, validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");
const MODEL_DIR = path.join(ROOT, "models", "bert-large-uncased-whole-word-masking-squad2");

const NON_LITERAL_STAGE_PATTERNS = [
  /\bpipeline\s*\(\s*["'`][^"'`]*["'`]\s*,\s*(?!["'`)\s])/g,
  /(?<![\w$-])modelId\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
  /(?<![\w$-])model\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
  /\bfrom_?pretrained\s*\(\s*(?!["'`)\s])/gi,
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
        i += 1;
      }
    } else if (ch === "/" && next === "*") {
      out += "  ";
      i += 2;
      while (i < src.length && !(src[i] === "*" && src[i + 1] === "/")) {
        out += src[i] === "\n" ? "\n" : " ";
        i += 1;
      }
      if (i < src.length) {
        out += "  ";
        i += 2;
      }
    } else if (ch === '"' || ch === "'" || ch === "`") {
      const q = ch;
      out += q;
      i += 1;
      while (i < src.length && src[i] !== q) {
        if (src[i] === "\\") {
          out += "  ";
          i += 2;
          continue;
        }
        out += src[i] === "\n" ? "\n" : " ";
        i += 1;
      }
      if (i < src.length) {
        out += q;
        i += 1;
      }
    } else {
      out += ch;
      i += 1;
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

test("bert-large-wwm-core metadata, SQuAD 2.0 [CLS] abstention, entropy sharpness, and span decoding", () => {
  assert.equal(UPSTREAM_REPO, "deepset/bert-large-uncased-whole-word-masking-squad2");
  assert.equal(BASE_PRETRAIN_REPO, "google-bert/bert-large-uncased-whole-word-masking");
  assert.equal(MODEL_REPO, "onnx-community/bert-large-uncased-whole-word-masking-squad2-ONNX");
  assert.equal(MODEL_FILE, "onnx/model_quantized.onnx");
  assert.equal(MODEL_BYTES, 336_960_166);
  assert.equal(MODEL_SIZE_MB, 336.96);
  assert.equal(FIRST_VISIT_BYTES, 337_673_798);
  assert.equal(FIRST_VISIT_SIZE_MB, 337.67);
  assert.equal(MODEL_DTYPE, "q8");
  assert.equal(LICENSE_SPDX, "CC-BY-4.0");
  assert.equal(NUM_LAYERS, 24);
  assert.equal(NUM_HEADS, 16);
  assert.equal(HIDDEN_SIZE, 1024);
  assert.equal(INTERMEDIATE_SIZE, 4096);
  assert.equal(PARAM_COUNT_M, 335);
  assert.equal(VOCAB_SIZE, 30522);
  assert.equal(DO_LOWER_CASE, true);
  assert.equal(SQUAD_VERSION, "2.0");
  assert.equal(MAX_SEQ_LENGTH, 512);
  assert.ok(ARCHITECTURE.includes("24 layers"));

  assert.equal(STAGE1_REPO, "Xenova/all-MiniLM-L12-v2");
  assert.equal(STAGE1_SIZE_MB, 34.73);
  assert.equal(STAGE1_DTYPE, "q8");
  assert.equal(STAGE1_LICENSE, "Apache-2.0");
  assert.equal(COMBINED_PIPELINE_MB, 372.4);

  assert.equal(clampNumber(45, 1, 36, 16), 36);
  assert.equal(clampNumber("", 0, 1, 0.25), 0.25);
  assert.equal(countNonFinite([0.1, Number.NaN], [Number.POSITIVE_INFINITY]), 2);

  // BERT sequence: [CLS] q1 q2 [SEP] c1 c2 c3 [SEP]
  const ids = [101, 2054, 2003, 102, 5032, 12731, 7373, 102];
  const range = findContextTokenRange(ids, 102);
  assert.equal(range.questionStart, 1);
  assert.equal(range.questionEnd, 2);
  assert.equal(range.ctxStart, 4);
  assert.equal(range.ctxEnd, 6);

  // Softmax over [0, 4, 5, 6] includes [CLS] index 0 for SQuAD 2.0 null sink
  const probs = softmaxOverIndices([8, 0, 0, 0, 1, 1, 1, 0], [0, 4, 5, 6]);
  assert.ok(probs[0] > 0.99);
  assert.ok(Math.abs((probs[0] + probs[4] + probs[5] + probs[6]) - 1) < 1e-12);

  // Abstention decision handles τ = 0.00, [CLS] null sink, and negative span-[CLS] gap
  const ansDec = decideAbstention(0.88, 0.02, 0.25, 9.4);
  assert.equal(ansDec.abstained, false);
  assert.equal(ansDec.verdict, "ANSWERED");

  const abstNull = decideAbstention(0.32, 0.61, 0.25, -1.2);
  assert.equal(abstNull.abstained, true);
  assert.equal(abstNull.verdict, "ABSTAINED (UNANSWERABLE)");

  const zeroTau = decideAbstention(0.05, 0.01, 0.0, 0.5);
  assert.equal(zeroTau.abstained, false);

  // Candidate span decoding bounded by maxAnswerLen
  const sL = [-2, 0, 0, 0, 6.5, 2.0, -1.0, 0];
  const eL = [-2, 0, 0, 0, 1.0, 2.5, 6.0, 0];
  const sP = softmaxOverIndices(sL, [0, 4, 5, 6]);
  const eP = softmaxOverIndices(eL, [0, 4, 5, 6]);
  const cands = decodeCandidateSpans({
    startLogits: sL,
    endLogits: eL,
    startProbs: sP,
    endProbs: eP,
    ctxStart: 4,
    ctxEnd: 6,
    topK: 5,
    maxAnswerLen: 2,
  });
  assert.ok(cands.every((c) => c.tokenLen <= 2));

  // Entropy & sharpness diagnostics
  assert.equal(computeDistributionEntropy([1, 0, 0, 0]), 0);
  assert.ok(Math.abs(computeDistributionEntropy([0.5, 0.5]) - 1.0) < 1e-9);

  const sharp = computeBoundarySharpness({
    answers: [
      { score: 0.92, logitSum: 13.5 },
      { score: 0.04, logitSum: 9.2 },
    ],
    startProbs: [0.95, 0.03, 0.02],
    endProbs: [0.02, 0.04, 0.94],
    clsStartLogit: -2.0,
    clsEndLogit: -2.5,
    nullProb: 0.005,
    tokens: ["am", "##iod", "##arone"],
  });
  assert.equal(sharp.sharpnessBand, "razor-sharp");
  assert.equal(sharp.subwordTokens, 2);
  assert.equal(sharp.spanMinusClsLogit, 18.0);

  const wp = summarizeWordPieceSpan(["[CLS]", "am", "##iod", "##arone", "[SEP]"], 1, 3);
  assert.equal(wp.tokenCount, 3);
  assert.equal(wp.subwordCount, 2);
  assert.equal(wp.startsMidWord, false);

  const ctx = "Helios Cloud guarantees 99.95% uptime.";
  const loc = locateSpanInContext(ctx, "99 . 95 %");
  assert.equal(loc.located, true);
  assert.equal(loc.answer, "99.95%");
  const segs = segmentContextBySpan(ctx, loc.start, loc.end);
  assert.equal(segs[1].highlighted, true);
  assert.equal(segs[1].text, "99.95%");
});

test("bert-large-wwm-core doc_stride chunking, RFC 4180 CSV, OWASP exports, and Stage 1 -> 2 RAG", () => {
  const fakeToks = Array.from({ length: 800 }, (_, i) => `w${i}`);
  const tokWins = splitTokenWindows(fakeToks, { maxWindowTokens: 384, docStride: 128 });
  assert.equal(tokWins.length, 3);
  assert.equal(tokWins[1].tokenStart, 256);
  assert.equal(tokWins[2].tokenEnd, 800);

  const haystack = WILD_PROBES.find((p) => p.id === "long-stride-haystack").context;
  const windows = splitContextWindows(haystack, { maxChars: 900, strideChars: 250 });
  assert.ok(windows.length >= 2);
  const needle = "ALPINE-OMEGA-77";
  const lastWin = windows[windows.length - 1];
  const localPos = lastWin.text.indexOf(needle);
  assert.ok(localPos >= 0);

  const merged = mergeWindowAnswers(
    windows.map((w, idx) =>
      idx === windows.length - 1
        ? {
          windowIndex: idx,
          windowStart: w.start,
          nullProb: 0.01,
          spanMinusClsLogit: 14.0,
          answers: [{
            answer: needle,
            score: 0.96,
            logitSum: 12.5,
            start: localPos,
            end: localPos + needle.length,
            located: true,
          }],
          nanCount: 0,
        }
        : {
          windowIndex: idx,
          windowStart: w.start,
          nullProb: 0.95,
          spanMinusClsLogit: -4.0,
          answers: [{
            answer: "1998",
            score: 0.02,
            logitSum: 1.0,
            start: 0,
            end: 4,
            located: true,
          }],
          nanCount: 0,
        }
    ),
  );
  assert.equal(merged.abstained, false);
  assert.equal(merged.answer, needle);
  assert.equal(haystack.slice(merged.start, merged.end), needle);

  // Ragged RFC 4180 CSV
  const raggedCsv = 'id,tag,policy\n1,"a"\n2,"sla","99.95% monthly uptime guaranteed.","extra"\n';
  const rows = parseRfc4180Csv(raggedCsv);
  const sel = autoSelectContextColumn(rows);
  assert.equal(sel.hasHeader, true);
  assert.equal(sel.colIndex, 2);

  const parsedCsv = parseUploadedDocumentOrBatch("ragged.csv", raggedCsv);
  assert.equal(parsedCsv.kind, "csv");
  assert.equal(parsedCsv.docs.length, 1);

  // OWASP formula-safe CSV
  assert.equal(escapeCsvCell("=CMD()"), "'=CMD()");
  assert.equal(escapeCsvCell(" +1"), "' +1");
  assert.equal(escapeCsvCell("-42"), "'-42");
  assert.equal(escapeCsvCell("@sum"), "'@sum");
  assert.equal(formatExportCsv([], ["doc", "answer"]), "doc,answer\r\n");

  const md = formatExtractionMarkdown({
    documentTitle: "NDA",
    rows: [{
      label: "Cap",
      question: "Cap?",
      answer: "$2,500,000",
      abstained: false,
      score: 0.94,
      nullProb: 0.01,
      start: 10,
      end: 20,
      located: true,
    }],
    summary: { meanMs: 120, nanCount: 0 },
  });
  assert.ok(md.includes("deepset/bert-large-uncased-whole-word-masking-squad2"));
  assert.ok(md.includes("$2,500,000"));

  const json = JSON.parse(formatExportJson({ question: "Cap?" }));
  assert.equal(json.upstreamModel, "deepset/bert-large-uncased-whole-word-masking-squad2");
  assert.equal(
    json.loadedModel,
    "onnx-community/bert-large-uncased-whole-word-masking-squad2-ONNX",
  );
  assert.equal(json.squadVersion, "2.0");

  // Stage 1 -> Stage 2 RAG ranking & corpus-wide abstention
  assert.ok(Math.abs(cosineSimilarity([1, 0], [1, 0]) - 1) < 1e-9);
  const shortlist = rankPassagesByEmbedding(
    [1, 0],
    [[0.2, 0.98], [0.99, 0.14]],
    [{ id: "d1", title: "D1", text: "alpha" }, { id: "d2", title: "D2", text: "beta" }],
    2,
  );
  assert.equal(shortlist[0].id, "d2");
  assert.equal(shortlist[0].stage1Rank, 1);

  const aggWin = aggregateOpenBookResults(shortlist, [
    {
      answers: [{ answer: "15 minutes", start: 0, end: 10, located: true }],
      topScore: 0.91,
      nullProb: 0.02,
      spanMinusClsLogit: 10.2,
      nanCount: 0,
      ms: 150,
    },
    {
      answers: [{ answer: "alpha", start: 0, end: 5, located: true }],
      topScore: 0.08,
      nullProb: 0.89,
      spanMinusClsLogit: -5.0,
      nanCount: 0,
      ms: 140,
    },
  ]);
  assert.equal(aggWin.corpusAbstained, false);
  assert.equal(aggWin.winner.id, "d2");

  const aggAbst = aggregateOpenBookResults(shortlist, [
    {
      answers: [{ answer: "beta", start: 0, end: 4, located: true }],
      topScore: 0.05,
      nullProb: 0.92,
      spanMinusClsLogit: -4.2,
      nanCount: 0,
      ms: 110,
    },
    {
      answers: [{ answer: "alpha", start: 0, end: 5, located: true }],
      topScore: 0.04,
      nullProb: 0.94,
      spanMinusClsLogit: -5.1,
      nanCount: 0,
      ms: 115,
    },
  ]);
  assert.equal(aggAbst.corpusAbstained, true);
  assert.equal(aggAbst.winner, null);
});

test("BertLargeWwmQaEngine & MiniLmStage1RetrieverClient enforce coalesced load, FIFO queue, fatal teardown, and err.isDisposed", async () => {
  const qaWorkers = [];
  const qa = new BertLargeWwmQaEngine({
    workerFactory: (url) => {
      const w = new MockWorker(url);
      qaWorkers.push(w);
      return w;
    },
  });

  const l1 = qa.load();
  const l2 = qa.load();
  assert.equal(qaWorkers.length, 1);
  assert.equal(qaWorkers[0].sent.length, 1);
  assert.equal(qaWorkers[0].sent[0].type, "load");

  qaWorkers[0].emit("message", { type: "ready", device: "wasm", dtype: "q8" });
  await Promise.all([l1, l2]);
  assert.equal(qa.ready, true);

  const a1 = qa.answer({ question: "Q1", context: "C1" });
  const a2 = qa.probeSharpness({ question: "Q2", context: "C2" });
  assert.equal(qaWorkers[0].sent.length, 2);
  const id1 = qaWorkers[0].sent[1].id;
  qaWorkers[0].emit("message", { type: "result", id: id1, topScore: 0.95, answers: [] });
  await a1;
  assert.equal(qaWorkers[0].sent.length, 3);
  assert.equal(qaWorkers[0].sent[2].type, "probeSharpness");

  qa.dispose("user clicked release");
  assert.equal(qaWorkers[0].sent[3].type, "dispose");
  assert.equal(qaWorkers[0].terminated, true);
  await assert.rejects(a2, (err) => err?.isDisposed === true);

  // Fatal worker error tears down cleanly
  const l3 = qa.load();
  assert.equal(qaWorkers.length, 2);
  qaWorkers[1].emit("message", { type: "ready", device: "wasm" });
  await l3;
  const failRun = qa.answer({ question: "Q3", context: "C3" });
  qaWorkers[1].emit("error", { message: "WASM OOM" });
  await assert.rejects(failRun, /WASM OOM/);
  assert.equal(qa.ready, false);
  assert.equal(qa.worker, null);

  // Stage 1 MiniLmStage1RetrieverClient FIFO + dispose check
  const s1Workers = [];
  const s1 = new MiniLmStage1RetrieverClient({
    workerFactory: (url) => {
      const w = new MockWorker(url);
      s1Workers.push(w);
      return w;
    },
  });
  const s1Load = s1.load();
  s1Workers[0].emit("message", { type: "ready", device: "wasm", dtype: "q8", sizeMB: 34.73 });
  await s1Load;
  const e1 = s1.embed(["query", "passage"]);
  const e2 = s1.embed(["query2", "passage2"]);
  assert.equal(s1Workers[0].sent.length, 2);
  assert.equal(s1Workers[0].sent[1].type, "embed");
  s1.dispose("release stage 1");
  assert.equal(s1Workers[0].sent[2].type, "dispose");
  assert.equal(s1Workers[0].terminated, true);
  await assert.rejects(e1, (err) => err?.isDisposed === true);
  await assert.rejects(e2, (err) => err?.isDisposed === true);
});

test("presets, static invariants, Show-the-code bounds, NON_LITERAL_STAGE_PATTERNS, zero .innerHTML, zero raw hex, worker lifecycle, and schemas", () => {
  assert.equal(OVERVIEW_PRESETS.length, 5);
  assert.equal(getOverviewPreset("cloud-sla").id, "cloud-sla");
  assert.ok(BASICS_PROBES.length >= 4);
  assert.ok(PRACTICAL_TEMPLATES.every((t) => t.questions.length === 5));
  assert.ok(WILD_PROBES.length >= 7);
  assert.ok(MULTIMODEL_PRESETS.length >= 4);

  const htmlRoutes = [
    path.join(MODEL_DIR, "index.html"),
    path.join(MODEL_DIR, "basics", "index.html"),
    path.join(MODEL_DIR, "practical", "index.html"),
    path.join(MODEL_DIR, "wild", "index.html"),
    path.join(MODEL_DIR, "multi-model", "index.html"),
  ];
  const codeFiles = [
    path.join(MODEL_DIR, "worker.js"),
    path.join(MODEL_DIR, "bert-large-wwm-core.mjs"),
    path.join(MODEL_DIR, "bert-large-wwm.js"),
    path.join(MODEL_DIR, "bert-large-wwm.css"),
  ];
  const jsonFiles = [
    path.join(MODEL_DIR, "conformance.json"),
    path.join(MODEL_DIR, "_questions.json"),
  ];

  assert.equal(fs.existsSync(path.join(MODEL_DIR, "acceptance.json")), false);

  const auditTransformersRe = /@huggingface\/transformers@([^/ \t"'<>`]+)/g;
  const auditOrtRe = /onnxruntime-web@([^/ \t"'<>`]+)/g;
  for (const file of [...htmlRoutes, ...codeFiles, ...jsonFiles]) {
    const src = fs.readFileSync(file, "utf8");
    const rel = path.relative(ROOT, file);
    for (const m of src.matchAll(auditTransformersRe)) {
      assert.match(m[1], /^\d+\.\d+\.\d+$/, `Invalid transformers pin in ${rel}: ${m[0]}`);
    }
    for (const m of src.matchAll(auditOrtRe)) {
      assert.match(m[1], /^\d+\.\d+\.\d+$/, `Invalid ORT pin in ${rel}: ${m[0]}`);
    }
  }

  for (const file of [...htmlRoutes, ...codeFiles]) {
    const src = fs.readFileSync(file, "utf8");
    const rel = path.relative(ROOT, file);

    assert.doesNotMatch(src, /\.innerHTML\b/, `Found forbidden .innerHTML in ${rel}`);
    assert.doesNotMatch(src, /var\(--(?:ok|err)\b/, `Found forbidden --ok/--err token in ${rel}`);

    if (file.endsWith(".html")) {
      for (const m of src.matchAll(/<style\b[^>]*>([\s\S]*?)<\/style>/gi)) {
        assert.doesNotMatch(
          m[1],
          /#[0-9a-fA-F]{3,8}\b/,
          `Found raw hex color in <style> of ${rel}`,
        );
      }
    } else if (file.endsWith(".css")) {
      assert.doesNotMatch(src, /#[0-9a-fA-F]{3,8}\b/, `Found raw hex color in CSS ${rel}`);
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
  assert.match(workerSrc, /from\s*"\.\.\/\.\.\/lib\/webai\.js"/);
  assert.doesNotMatch(workerSrc, /cdn\.jsdelivr\.net\/npm\/@huggingface\/transformers@/);
  for (
    const token of [
      "disposeEpoch",
      "loadEpoch",
      "cancelledByEpoch",
      "enqueueOp",
      "reqDisposeEpoch",
      "dispose?.()",
    ]
  ) {
    assert.ok(workerSrc.includes(token), `worker.js missing lifecycle guard: ${token}`);
  }
  assert.equal((workerSrc.match(/disposeEpoch\s*\+=\s*1/g) || []).length, 1);

  const clientSrc = fs.readFileSync(path.join(MODEL_DIR, "bert-large-wwm.js"), "utf8");
  assert.ok(clientSrc.includes("CSS.highlights"), "bert-large-wwm.js must use CSS.highlights");

  for (const file of htmlRoutes) {
    const html = fs.readFileSync(file, "utf8");
    const rel = path.relative(ROOT, file);
    assert.ok(html.includes("<main>"), `${rel} missing <main>`);
    assert.ok(html.includes('class="crumbs"'), `${rel} missing .crumbs nav`);
    assert.ok(html.includes('class="ladder-nav"'), `${rel} missing .ladder-nav`);
    assert.ok(html.includes("createModelLoader"), `${rel} missing createModelLoader`);
    assert.ok(
      html.includes("onnx-community/bert-large-uncased-whole-word-masking-squad2-ONNX"),
      `${rel} missing literal ONNX repo ID`,
    );
    assert.ok(html.includes("CC-BY-4.0"), `${rel} missing CC-BY-4.0 license disclosure`);
    assert.match(
      html,
      /function\s+clearInputError\s*\(/,
      `${rel} missing clearInputError() helper`,
    );
    assert.ok(
      (html.match(/clearInputError\s*\(/g) || []).length >= 3,
      `${rel} must wire clearInputError() across handlers`,
    );

    const detailsMatches = [...html.matchAll(/<details\b([^>]*)>([\s\S]*?)<\/details>/gi)];
    const showCodes = detailsMatches.filter((m) => m[1].includes("show-code"));
    assert.ok(showCodes.length >= 2, `${rel} should have >=2 Show the code disclosures`);
    for (const sc of showCodes) {
      const attrs = sc[1];
      const inner = sc[2];
      const summaryMatch = inner.match(/<summary>([\s\S]*?)<\/summary>/i);
      assert.ok(
        summaryMatch && summaryMatch[1].trim().startsWith("Show the code — "),
        `${rel} <summary> must start with 'Show the code — '`,
      );
      const srcMatch = attrs.match(/data-src="([^"]+)"/);
      const linesMatch = attrs.match(/data-lines="(\d+)-(\d+)"/);
      assert.ok(srcMatch, `${rel} show-code missing data-src`);
      assert.ok(linesMatch, `${rel} show-code missing exact data-lines="start-end"`);
      const targetPath = path.resolve(path.dirname(file), srcMatch[1]);
      assert.ok(fs.existsSync(targetPath), `${rel} show-code target missing: ${srcMatch[1]}`);
      const totalLines = fs.readFileSync(targetPath, "utf8").replace(/\n+$/, "").split("\n").length;
      const start = Number(linesMatch[1]);
      const end = Number(linesMatch[2]);
      assert.ok(
        start >= 1 && end >= start && end <= totalLines,
        `${rel} invalid data-lines=${start}-${end} (total ${totalLines})`,
      );
    }
  }

  const mmHtml = fs.readFileSync(path.join(MODEL_DIR, "multi-model", "index.html"), "utf8");
  assert.ok(mmHtml.includes("<div data-model-pack></div>"), "multi-model missing Pack Bar");
  assert.ok(
    mmHtml.indexOf("<div data-model-pack></div>") < mmHtml.indexOf('class="stage-cards"'),
    "multi-model Pack Bar must appear ABOVE .stage-cards",
  );
  assert.ok(mmHtml.includes("Xenova/all-MiniLM-L12-v2"), "multi-model missing Stage 1 literal ID");
  assert.ok(
    clientSrc.includes("../all-minilm-l12-v2/worker.js"),
    "multi-model must reuse ../all-minilm-l12-v2/worker.js",
  );
  assert.ok(mmHtml.includes("group: false"), "multi-model loaders must set group: false");
  assert.ok(mmHtml.includes('label: "Stage 1:'), "multi-model missing Stage 1 label");
  assert.ok(mmHtml.includes('label: "Stage 2:'), "multi-model missing Stage 2 label");
  assert.ok(
    mmHtml.includes("s1ReleasedAt") && mmHtml.includes("s2ReleasedAt"),
    "multi-model missing release timestamps",
  );
  assert.ok(mmHtml.includes("getSnapshot"), "multi-model missing sibling getSnapshot()");

  const STAGE_PATTERNS = [
    /\bmodelId\s*:\s*["'`]([A-Za-z0-9_-]+\/[A-Za-z0-9_.-]+)["'`]/g,
    /\bmodel\s*:\s*["'`]([A-Za-z0-9_-]+\/[A-Za-z0-9_.-]+)["'`]/g,
    /\bpipeline\(\s*["'`][^"'`]*["'`]\s*,\s*["'`]([A-Za-z0-9_-]+\/[A-Za-z0-9_.-]+)["'`]/g,
    /\bfrom_?pretrained\(\s*["'`][^"'`]*["'`]\s*\)/gi,
  ];
  const extractedStages = new Set();
  for (const file of [...htmlRoutes, ...codeFiles.filter((f) => !f.endsWith(".css"))]) {
    const src = fs.readFileSync(file, "utf8");
    for (const re of STAGE_PATTERNS) {
      re.lastIndex = 0;
      let m;
      while ((m = re.exec(src))) {
        if (m[1]) extractedStages.add(m[1]);
      }
    }
  }
  assert.deepEqual(
    [...extractedStages].sort(),
    [
      "Xenova/all-MiniLM-L12-v2",
      "onnx-community/bert-large-uncased-whole-word-masking-squad2-ONNX",
    ],
  );

  const suite = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(suite), []);
  assert.equal(suite.suiteHash, computeSuiteHash(suite.assertions));

  const critique = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "_questions.json"), "utf8"));
  assert.deepEqual(validateCritique(critique), []);
  assert.ok(critique.guidanceConsulted.length >= 3);
  for (const fg of critique.followUpGoals || []) {
    assert.ok(["additive-demo", "targeted-fix"].includes(fg.kind));
  }
});
