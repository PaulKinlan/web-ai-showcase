// Unit, worker-lifecycle, formula-safe export, static-invariant, NON_LITERAL_STAGE_PATTERNS,
// Show-the-code boundary, version-pin hygiene, and conformance/critique schema tests for
// models/roberta-base-squad2/.
import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  aggregateOpenBookResults,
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
  escapeCsvCell,
  findContextTokenRange,
  formatAuditCsv,
  formatAuditJson,
  formatLeafQuery,
  formatOpenBookCsv,
  formatOpenBookJson,
  getPresetById,
  LEAF_DIM,
  LEAF_LICENSE,
  LEAF_QUERY_PREFIX,
  LEAF_REPO,
  LEAF_SIZE_MB,
  LICENSE_SPDX,
  locateSpanInContext,
  MAX_SEQ_LENGTH,
  MODEL_BYTES,
  MODEL_DTYPE,
  MODEL_FILE,
  MODEL_REPO,
  MODEL_SIZE_MB,
  NUM_LAYERS,
  PARAM_COUNT_M,
  PERTURBATION_PRESETS,
  QA_PRESETS,
  rankPassagesByQuery,
  segmentContextBySpan,
  softmaxOverIndices,
  splitSentencesWithOffsets,
  UPSTREAM_REPO,
} from "../models/roberta-base-squad2/roberta-qa-core.mjs";
import { LeafStageClient, RobertaQaEngine } from "../models/roberta-base-squad2/roberta-qa.js";
import { QUERY_PREFIX as MDBR_QUERY_PREFIX } from "../models/mdbr-leaf-ir/leaf-core.mjs";
import { computeSuiteHash, validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");
const MODEL_DIR = path.join(ROOT, "models", "roberta-base-squad2");

// Exact NON_LITERAL_STAGE_PATTERNS from scripts/check-portfolio-acceptance.mjs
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
  path.join(MODEL_DIR, "roberta-qa-core.mjs"),
  path.join(MODEL_DIR, "roberta-qa.js"),
];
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
      while (i < src.length && src[i] !== "\n") { out += " "; i++; }
    } else if (ch === "/" && next === "*") {
      out += "  ";
      i += 2;
      while (i < src.length && !(src[i] === "*" && src[i + 1] === "/")) {
        out += src[i] === "\n" ? "\n" : " ";
        i++;
      }
      if (i < src.length) { out += "  "; i += 2; }
    } else if (ch === '"' || ch === "'" || ch === "`") {
      const q = ch;
      out += q;
      i++;
      while (i < src.length && src[i] !== q) {
        if (src[i] === "\\") { out += "  "; i += 2; continue; }
        out += src[i] === "\n" ? "\n" : " ";
        i++;
      }
      if (i < src.length) { out += q; i++; }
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

test("core metadata constants, softmax over SQuAD v2 indices, context range, and span locator", () => {
  assert.equal(UPSTREAM_REPO, "deepset/roberta-base-squad2");
  assert.equal(MODEL_REPO, "onnx-community/roberta-base-squad2-ONNX");
  assert.equal(MODEL_FILE, "onnx/model_quantized.onnx");
  assert.equal(MODEL_BYTES, 125_257_626);
  assert.equal(MODEL_SIZE_MB, 125.26);
  assert.equal(MODEL_DTYPE, "q8");
  assert.equal(LICENSE_SPDX, "CC-BY-4.0");
  assert.equal(NUM_LAYERS, 12);
  assert.equal(PARAM_COUNT_M, 125);
  assert.equal(MAX_SEQ_LENGTH, 512);
  assert.equal(LEAF_REPO, "MongoDB/mdbr-leaf-ir");
  assert.equal(LEAF_SIZE_MB, 23.17);
  assert.equal(LEAF_DIM, 384);
  assert.equal(LEAF_LICENSE, "Apache-2.0");
  // Asymmetric query prefix must match the reused mdbr-leaf-ir core exactly.
  assert.equal(LEAF_QUERY_PREFIX, MDBR_QUERY_PREFIX);
  assert.equal(formatLeafQuery("  What is QUIC?  "), `${MDBR_QUERY_PREFIX}What is QUIC?`);
  assert.equal(formatLeafQuery("What is QUIC?", false), "What is QUIC?");
  assert.equal(formatLeafQuery(formatLeafQuery("Q")), `${MDBR_QUERY_PREFIX}Q`);
  assert.equal(formatLeafQuery("   "), "");

  assert.equal(clampNumber(1.5, 0, 1), 1);
  assert.equal(clampNumber("abc", 0, 1, 0.25), 0.25);
  assert.equal(countNonFinite([0.1, 0.2], [1, 2]), 0);
  assert.equal(countNonFinite([0.1, Number.NaN, Number.POSITIVE_INFINITY]), 2);

  // RoBERTa sequence: <s> q1 q2 </s> </s> c1 c2 c3 </s> (sep = 2)
  const range = findContextTokenRange([0, 10, 11, 2, 2, 20, 21, 22, 2], 2);
  assert.equal(range.ctxStart, 5);
  assert.equal(range.ctxEnd, 7);

  const probs = softmaxOverIndices([6, 0, 0, 0, 0, 0, 0, 0, 0], [0, 5, 6, 7]);
  assert.ok(probs[0] > 0.99);
  assert.ok(Math.abs(probs[0] + probs[5] + probs[6] + probs[7] - 1) < 1e-12);

  const ctx = "Marie Curie discovered polonium and radium in 1898.";
  const loc = locateSpanInContext(ctx, " polonium and radium");
  assert.equal(loc.located, true);
  assert.equal(ctx.slice(loc.start, loc.end), "polonium and radium");

  const multiLineCtx = "Vendor liability\nis capped at twice\nthe annual fees.";
  const loc2 = locateSpanInContext(multiLineCtx, "twice the annual fees");
  assert.equal(loc2.located, true);
  assert.equal(multiLineCtx.slice(loc2.start, loc2.end), "twice\nthe annual fees");

  const segs = segmentContextBySpan(ctx, loc.start, loc.end);
  assert.equal(segs.length, 3);
  assert.equal(segs[1].highlighted, true);
});

test("abstention [0,1] clamping, calibration curve, coverage heat-map, and open-book aggregation", () => {
  assert.equal(decideAbstention(0.9873, 0.0001, DEFAULT_ABSTENTION_THRESHOLD).abstained, false);
  assert.equal(decideAbstention(0.0001, 0.998, DEFAULT_ABSTENTION_THRESHOLD).abstained, true);

  // τ = 0.00 works cleanly (no falsy fallback), τ = 1.00 abstains on anything < 1.
  const zeroTau = decideAbstention(0.0001, 0.99, 0);
  assert.equal(zeroTau.threshold, 0);
  assert.equal(zeroTau.abstained, false);
  const oneTau = decideAbstention(0.99, 0.001, 1);
  assert.equal(oneTau.threshold, 1);
  assert.equal(oneTau.abstained, true);
  // Out-of-range / non-finite thresholds clamp or fall back
  assert.equal(decideAbstention(0.5, 0.1, -3).threshold, 0);
  assert.equal(decideAbstention(0.5, 0.1, 7).threshold, 1);
  assert.equal(decideAbstention(0.5, 0.1, Number.NaN).threshold, DEFAULT_ABSTENTION_THRESHOLD);
  assert.equal(decideAbstention(0.5, 0.1, "abc").threshold, DEFAULT_ABSTENTION_THRESHOLD);

  const samples = [
    { answerable: true, topScore: 0.99 },
    { answerable: true, topScore: 0.92 },
    { answerable: false, topScore: 0.0001 },
    { answerable: false, topScore: 0.002 },
  ];
  const { points, bestPoint } = computeCalibrationCurve(samples, 21);
  assert.equal(points.length, 21);
  assert.equal(points[0].threshold, 0);
  assert.equal(points[20].threshold, 1);
  assert.equal(bestPoint.accuracy, 1);
  assert.equal(bestPoint.hallucinationRate, 0);

  const passage = "Marie Curie discovered polonium and radium in 1898. She won Chemistry in 1911. Uncited trailing sentence.";
  const sents = splitSentencesWithOffsets(passage);
  assert.equal(sents.length, 3);
  const loc = locateSpanInContext(passage, "polonium and radium");
  const cov = computeSentenceCoverage(
    sents,
    [
      { question: "What elements?", topScore: 0.99, answer: loc.answer, start: loc.start, end: loc.end },
      { question: "Unanswerable?", topScore: 0.001, answer: "Paris", start: 0, end: 5 },
    ],
    0.25,
  );
  assert.equal(cov.citedSentenceCount, 1);
  assert.equal(cov.answeredCount, 1);
  assert.equal(cov.abstainedCount, 1);

  assert.ok(Math.abs(cosineSimilarity([1, 0], [1, 0]) - 1) < 1e-12);
  const docs = [
    { id: "d1", title: "Doc 1", text: "Answer is alpha." },
    { id: "d2", title: "Doc 2", text: "Unrelated text." },
  ];
  const ranked = rankPassagesByQuery([1, 0], docs, [[0.9, 0.1], [0.1, 0.9]], 2);
  assert.equal(ranked.topDocs[0].id, "d1");

  const aggWin = aggregateOpenBookResults(
    ranked.topDocs,
    [
      { answers: [{ answer: "alpha", score: 0.95, start: 10, end: 15 }], nullProb: 0.01, nanCount: 0 },
      { answers: [{ answer: "text", score: 0.001, start: 10, end: 14 }], nullProb: 0.99, nanCount: 0 },
    ],
    0.25,
  );
  assert.equal(aggWin.corpusAbstained, false);
  assert.equal(aggWin.winner.answer, "alpha");

  const aggAbstain = aggregateOpenBookResults(
    ranked.topDocs,
    [
      { answers: [{ answer: "alpha", score: 0.002, start: 10, end: 15 }], nullProb: 0.98, nanCount: 0 },
      { answers: [{ answer: "text", score: 0.001, start: 10, end: 14 }], nullProb: 0.99, nanCount: 0 },
    ],
    0.25,
  );
  assert.equal(aggAbstain.corpusAbstained, true);
  assert.equal(aggAbstain.winner, null);

  // τ = 0 open-book: everything answers (no falsy snap back to 0.25)
  const aggZero = aggregateOpenBookResults(ranked.topDocs, [{ answers: [{ answer: "alpha", score: 0.002 }] }, {}], 0);
  assert.equal(aggZero.threshold, 0);
  assert.equal(aggZero.corpusAbstained, false);
});

test("formula-safe RFC 4180 CSV & JSON exports neutralize formula injection and preserve snapshot fidelity", () => {
  assert.equal(escapeCsvCell("=SUM(A1:A2)"), "'=SUM(A1:A2)");
  assert.equal(escapeCsvCell("+cmd|' /C calc'!A0"), "'+cmd|' /C calc'!A0");
  assert.equal(escapeCsvCell("-2+3"), "'-2+3");
  assert.equal(escapeCsvCell("@evil"), "'@evil");
  assert.equal(escapeCsvCell("\tTab"), "'\tTab");
  assert.equal(escapeCsvCell("  =SUM(A1:A2)"), "'  =SUM(A1:A2)");
  assert.equal(escapeCsvCell("  +1+1"), "'  +1+1");
  assert.equal(escapeCsvCell("  -2"), "'  -2");
  assert.equal(escapeCsvCell("  @SUM"), "'  @SUM");
  assert.equal(escapeCsvCell("\n=SUM(A1:A2)"), "\"'\n=SUM(A1:A2)\"");
  assert.equal(escapeCsvCell("\r\n=SUM(A1:A2)"), "\"'\r\n=SUM(A1:A2)\"");
  assert.equal(escapeCsvCell("\nhello"), "\"'\nhello\"");
  assert.equal(escapeCsvCell('Hello, "world"'), '"Hello, ""world"""');

  const rows = [
    { label: "=Injected", question: "Q1?", abstained: false, answer: "TLS 1.3", spanScore: 0.98, nullProb: 0.001, start: 10, end: 17 },
    { label: "Missing PQ KEM", question: "Q2?", abstained: true, answer: "bad", spanScore: 0.0002, nullProb: 0.998, start: 0, end: 3 },
  ];
  const csv = formatAuditCsv(rows, { threshold: 0.25 });
  assert.ok(csv.includes("'=Injected"));
  assert.ok(csv.includes(",ABSTAINED,,0.000200,0.998000,,,"));
  assert.ok(csv.includes("onnx-community/roberta-base-squad2-ONNX"));
  assert.ok(csv.endsWith("\r\n"));

  const parsed = JSON.parse(formatAuditJson(rows, { threshold: 0, documentTitle: "Mesh Spec" }));
  assert.equal(parsed.modelRepo, "onnx-community/roberta-base-squad2-ONNX");
  assert.equal(parsed.upstream, "deepset/roberta-base-squad2");
  assert.equal(parsed.license, "CC-BY-4.0");
  assert.equal(parsed.threshold, 0);
  assert.equal(parsed.fields[1].status, "ABSTAINED");
  assert.equal(parsed.fields[1].extractedValue, null);

  const obCsv = formatOpenBookCsv(
    {
      threshold: 0.25,
      rows: [{ docId: "d1", title: "+Sheet", similarity: 0.85, abstained: false, answer: "12", spanScore: 0.99, nullProb: 0.001, start: 5, end: 7 }],
    },
    {},
  );
  assert.ok(obCsv.includes("'+Sheet"));
  assert.ok(obCsv.includes("MongoDB/mdbr-leaf-ir"));

  const obJson = JSON.parse(
    formatOpenBookJson(
      { threshold: 0.25, corpusAbstained: true, winner: null, rows: [] },
      { question: "Unanswerable?", corpusName: "Runbooks", useQueryPrefix: true },
    ),
  );
  assert.equal(obJson.corpusAbstained, true);
  assert.equal(obJson.stage1Model, "MongoDB/mdbr-leaf-ir");
  assert.equal(obJson.stage1License, "Apache-2.0");
  assert.equal(obJson.stage2License, "CC-BY-4.0");
  assert.equal(obJson.queryPrefixUsed, true);
});

test("RobertaQaEngine & LeafStageClient enforce coalesced load, strict FIFO, fatal teardown, and err.isDisposed", async () => {
  const qaWorkers = [];
  const qa = new RobertaQaEngine({
    workerFactory: (url) => {
      const w = new MockWorker(url);
      qaWorkers.push(w);
      return w;
    },
  });

  const l1 = qa.load();
  const l2 = qa.load();
  assert.equal(qaWorkers.length, 1);
  assert.ok(String(qaWorkers[0].url).endsWith("/models/roberta-base-squad2/worker.js"));
  assert.equal(qaWorkers[0].sent.length, 1);
  assert.equal(qaWorkers[0].sent[0].type, "load");

  qaWorkers[0].emit("message", { type: "ready", device: "wasm", dtype: "q8" });
  await Promise.all([l1, l2]);
  assert.equal(qa.ready, true);

  const a1 = qa.answer({ question: "Q1", context: "C1" });
  const a2 = qa.answer({ question: "Q2", context: "C2" });
  assert.equal(qaWorkers[0].sent.length, 2);
  const id1 = qaWorkers[0].sent[1].id;
  qaWorkers[0].emit("message", { type: "result", id: id1, topScore: 0.99, answers: [] });
  await a1;
  assert.equal(qaWorkers[0].sent.length, 3);

  qa.dispose("user clicked release");
  assert.equal(qaWorkers[0].sent[3].type, "dispose");
  assert.equal(qaWorkers[0].terminated, true);
  await assert.rejects(a2, (err) => err?.isDisposed === true);

  const l3 = qa.load();
  assert.equal(qaWorkers.length, 2);
  qaWorkers[0].emit("message", { type: "ready", device: "wasm" });
  assert.equal(qa.ready, false);
  qaWorkers[1].emit("message", { type: "ready", device: "wasm" });
  await l3;
  assert.equal(qa.ready, true);

  // Batch progress + batch-result
  const progress = [];
  const b1 = qa.runBatch([{ question: "Q", context: "C" }], { onItemProgress: (p) => progress.push(p) });
  const bid = qaWorkers[1].sent.at(-1).id;
  qaWorkers[1].emit("message", { type: "batch-progress", id: bid, completed: 1, total: 1 });
  qaWorkers[1].emit("message", { type: "batch-result", id: bid, results: [], totalNanCount: 0, ms: 1 });
  await b1;
  assert.deepEqual(progress, [{ completed: 1, total: 1 }]);

  const failRun = qa.answer({ question: "Q3", context: "C3" });
  qaWorkers[1].emit("error", { message: "WASM OOM" });
  await assert.rejects(failRun, /WASM OOM/);
  assert.equal(qa.ready, false);
  assert.equal(qa.worker, null);

  // LeafStageClient speaks the exact mdbr-leaf-ir protocol ({ type: "embed", id, texts })
  const lfWorkers = [];
  const lf = new LeafStageClient({
    workerFactory: (url) => {
      const w = new MockWorker(url);
      lfWorkers.push(w);
      return w;
    },
  });
  const lfLoad = lf.load();
  assert.ok(String(lfWorkers[0].url).endsWith("/models/mdbr-leaf-ir/worker.js"));
  lfWorkers[0].emit("message", { type: "ready", device: "wasm", dim: 384 });
  await lfLoad;
  const e1 = lf.embed(["hello"]);
  const e2 = lf.embed(["world"]);
  assert.equal(lfWorkers[0].sent.length, 2);
  assert.equal(lfWorkers[0].sent[1].type, "embed");
  assert.deepEqual(lfWorkers[0].sent[1].texts, ["hello"]);
  lfWorkers[0].emit("message", { type: "result", id: lfWorkers[0].sent[1].id, embeddings: [[1, 0]], nanCount: 0, ms: 3 });
  const r1 = await e1;
  assert.equal(r1.nanCount, 0);
  assert.equal(lfWorkers[0].sent.length, 3);
  lf.dispose("release leaf");
  assert.equal(lfWorkers[0].sent[3].type, "dispose");
  assert.equal(lfWorkers[0].terminated, true);
  await assert.rejects(e2, (err) => err?.isDisposed === true);
});

test("presets, static invariants, pin hygiene, NON_LITERAL_STAGE_PATTERNS, Show the code boundaries, and schemas", () => {
  assert.ok(QA_PRESETS.length >= 4);
  assert.equal(getPresetById("rfc").id, "rfc");
  assert.ok(QA_PRESETS.every((p) => p.questions.some((q) => q.answerable) && p.questions.some((q) => !q.answerable)));
  assert.equal(CALIBRATION_PACK.probes.length, 6);
  assert.equal(CALIBRATION_PACK.probes.filter((p) => p.answerable).length, 3);
  assert.equal(CALIBRATION_PACK.probes.filter((p) => !p.answerable).length, 3);
  assert.ok(AUDIT_PRESETS.length >= 3);
  assert.ok(AUDIT_PRESETS.every((p) => p.fields.some((f) => /Missing/.test(f.label))));
  assert.ok(PERTURBATION_PRESETS.length >= 3);
  assert.ok(CORPUS_PRESETS.length >= 2);
  assert.ok(CORPUS_PRESETS.every((c) => c.sampleQuestions.some((q) => !q.answerable)));

  // Every knock-out target exists verbatim in its passage and yields clean English
  for (const p of PERTURBATION_PRESETS) {
    for (const ko of p.knockouts) {
      assert.ok(p.passage.includes(ko.target), `knock-out ${ko.id} target missing in ${p.id}`);
      const edited = p.passage.replace(ko.target, ko.replacement);
      assert.doesNotMatch(edited, /\b(\w+)\s+\1\b/i, `knock-out ${ko.id} creates duplicate word`);
    }
  }

  assert.equal(fs.existsSync(path.join(MODEL_DIR, "acceptance.json")), false);

  // Exact audit-model-currency.mjs version token hygiene across EVERY file (incl. JSON!)
  const auditTransformersRe = /@huggingface\/transformers@([^/ \t"'<>`]+)/g;
  const auditOrtRe = /onnxruntime-web@([^/ \t"'<>`]+)/g;
  for (const file of [...HTML_ROUTES, ...JS_FILES, ...JSON_FILES]) {
    const src = fs.readFileSync(file, "utf8");
    const rel = path.relative(ROOT, file);
    for (const m of src.matchAll(auditTransformersRe)) {
      assert.match(m[1], /^\d+\.\d+\.\d+$/, `Invalid non-semver transformers pin token in ${rel}: ${m[0]}`);
    }
    for (const m of src.matchAll(auditOrtRe)) {
      assert.match(m[1], /^\d+\.\d+\.\d+$/, `Invalid non-semver ORT pin token in ${rel}: ${m[0]}`);
    }
  }

  for (const file of [...HTML_ROUTES, ...JS_FILES]) {
    const src = fs.readFileSync(file, "utf8");
    const rel = path.relative(ROOT, file);
    assert.doesNotMatch(src, /\.innerHTML\b/, `Found forbidden .innerHTML in ${rel}`);
    assert.doesNotMatch(src, /--(?:ok|err)\b/, `Found forbidden --ok/--err token in ${rel}`);
    if (file.endsWith(".html")) {
      for (const m of src.matchAll(/<style\b[^>]*>([\s\S]*?)<\/style>/gi)) {
        assert.doesNotMatch(m[1], /#[0-9a-fA-F]{3,8}\b/, `Found raw hex color in <style> of ${rel}`);
      }
      assert.doesNotMatch(stripHtmlNonScript(src), /["'`]#[0-9a-fA-F]{3,8}["'`]/, `Found raw hex in script of ${rel}`);
      // Threshold reads must never use a falsy `|| DEFAULT` fallback (breaks τ = 0.00)
      assert.doesNotMatch(src, /Number\(\$\("(?:thresholdInput|calThreshold)"\)\.value\)\s*\|\|/, `${rel} uses || fallback on threshold`);
    } else {
      assert.doesNotMatch(src, /["'`]#[0-9a-fA-F]{3,8}["'`]/, `Found raw hex color in ${rel}`);
    }

    const scanSrc = file.endsWith(".html") ? stripHtmlNonScript(src) : src;
    const blanked = stripCommentsAndStrings(scanSrc);
    for (const re of NON_LITERAL_STAGE_PATTERNS) {
      re.lastIndex = 0;
      const hit = re.exec(blanked);
      assert.equal(hit, null, `NON_LITERAL_STAGE_PATTERNS hit in ${rel}: ${hit?.[0]}`);
    }
  }

  // Worker lifecycle, shared Transformers.js pin, literal repo, and no Python-only option
  const workerSrc = fs.readFileSync(path.join(MODEL_DIR, "worker.js"), "utf8");
  assert.match(workerSrc, /import\s*\{\s*TRANSFORMERS_URL\s*\}\s*from\s*"\.\.\/\.\.\/lib\/webai\.js"/);
  assert.doesNotMatch(workerSrc, /cdn\.jsdelivr\.net\/npm\/@huggingface\/transformers@/);
  assert.doesNotMatch(workerSrc, /handle_impossible_answer/);
  assert.match(workerSrc, /pipeline\(\s*"question-answering",\s*"onnx-community\/roberta-base-squad2-ONNX"/);
  assert.match(workerSrc, /\{\s*top_k:\s*k\s*\}/);
  for (const token of ["disposeEpoch", "loadEpoch", "cancelledByEpoch", "enqueueOp", "reqDisposeEpoch", "old.dispose?.()", "old.model?.dispose?.()", "loadedPipe.dispose?.()"]) {
    assert.ok(workerSrc.includes(token), `worker.js missing lifecycle guard: ${token}`);
  }
  // Synchronous pre-enqueueOp disposeEpoch capture on every op type
  for (const t of ["load", "answer", "batch"]) {
    const re = new RegExp(`type === "${t}"\\) \\{\\s*const reqDisposeEpoch = disposeEpoch;\\s*await enqueueOp`);
    assert.match(workerSrc, re, `worker.js must capture reqDisposeEpoch synchronously before enqueueOp for ${t}`);
  }
  // Post-ensureLoaded loadEpoch capture
  assert.match(workerSrc, /await ensureLoaded\(\);\s*const myLoadEpoch = loadEpoch;/);
  // No local version override recorded in the allowlist for this model
  const allow = fs.readFileSync(path.join(ROOT, "scripts", "runtime-pin-allowlist.json"), "utf8");
  assert.doesNotMatch(allow, /roberta-base-squad2/);

  // Multi-model reuses the mdbr-leaf-ir worker and its exact protocol + stage2Busy guard
  const clientSrc = fs.readFileSync(path.join(MODEL_DIR, "roberta-qa.js"), "utf8");
  assert.match(clientSrc, /new URL\("\.\.\/mdbr-leaf-ir\/worker\.js", import\.meta\.url\)/);
  assert.match(clientSrc, /type: "embed", id, texts/);
  const mdbrWorker = fs.readFileSync(path.join(ROOT, "models", "mdbr-leaf-ir", "worker.js"), "utf8");
  assert.match(mdbrWorker, /msg\.type === "embed"/);
  assert.match(mdbrWorker, /"MongoDB\/mdbr-leaf-ir"/);
  const mmHtml = fs.readFileSync(path.join(MODEL_DIR, "multi-model", "index.html"), "utf8");
  assert.ok(mmHtml.includes('modelId: "MongoDB/mdbr-leaf-ir"'));
  assert.ok(mmHtml.includes('modelId: "onnx-community/roberta-base-squad2-ONNX"'));
  assert.ok(mmHtml.includes("stage2Busy"));
  assert.ok(mmHtml.includes("formatLeafQuery(question, usePrefix)"));
  assert.ok(mmHtml.includes("Apache-2.0"));
  assert.ok(mmHtml.includes("corpusEpoch"));
  assert.ok(mmHtml.includes("cachedCorpusEpoch"));
  assert.ok(mmHtml.includes("uploadSeq"));
  // Stage 2 dispose/onDispose must reset both stage1Busy and stage2Busy to avoid deadlock
  const stage2Block = mmHtml.slice(mmHtml.indexOf("// Independent Stage 2 Loader"));
  assert.equal((stage2Block.match(/stage1Busy = false;/g) || []).length, 2, "Stage 2 dispose & onDispose must both reset stage1Busy");

  // Overview & Practical uploadSeq + Wild debounce cancellation guards
  const overviewHtml = fs.readFileSync(HTML_ROUTES[0], "utf8");
  assert.ok(overviewHtml.includes("uploadSeq"));
  assert.ok(overviewHtml.includes("resetReadout()"));
  const wildHtml = fs.readFileSync(HTML_ROUTES[3], "utf8");
  assert.ok(wildHtml.includes("resetPerturbationReadout()"));
  assert.ok(wildHtml.includes("resetHeatmapReadout()"));
  assert.ok((wildHtml.match(/clearTimeout\(debounceTimer\);/g) || []).length >= 8);

  // Practical: remove-field re-paints results immediately
  const practicalHtml = fs.readFileSync(path.join(MODEL_DIR, "practical", "index.html"), "utf8");
  assert.ok(practicalHtml.includes("uploadSeq"));
  assert.match(practicalHtml, /fields\.splice\(idx, 1\);\s*lastSnapshot = null;\s*renderChecklistEditor\(\);\s*paintResults\(\);/);
  assert.ok(practicalHtml.includes("ABSTAINED (not stated)"));

  // Basics: getCalThreshold uses Number.isFinite, slider spans 0.00..1.00
  const basicsHtml = fs.readFileSync(path.join(MODEL_DIR, "basics", "index.html"), "utf8");
  assert.match(basicsHtml, /function getCalThreshold\(\)\s*\{\s*const v = Number\(\$\("calThreshold"\)\.value\);\s*return Number\.isFinite\(v\)/);
  assert.match(basicsHtml, /id="calThreshold" min="0\.00" max="1\.00"/);

  // Required landmarks, literal model IDs, license, and full-hitbox upload on all routes
  for (const file of HTML_ROUTES) {
    const html = fs.readFileSync(file, "utf8");
    const rel = path.relative(ROOT, file);
    assert.ok(html.includes("<main>"), `${rel} missing <main>`);
    assert.ok(html.includes('class="crumbs"'), `${rel} missing .crumbs nav`);
    assert.ok(html.includes('class="ladder-nav"'), `${rel} missing .ladder-nav`);
    assert.ok(html.includes("createModelLoader"), `${rel} missing createModelLoader`);
    assert.ok(html.includes('modelId: "onnx-community/roberta-base-squad2-ONNX"'), `${rel} missing literal modelId`);
    assert.ok(html.includes("deepset/roberta-base-squad2"), `${rel} missing upstream ID`);
    assert.ok(html.includes("CC-BY-4.0"), `${rel} missing CC-BY-4.0 license disclosure`);
    assert.ok(html.includes('role="status"'), `${rel} missing live status region`);
    if (html.includes('type="file"')) {
      assert.ok(html.includes(".qa-upload-label:focus-within"), `${rel} missing :focus-within ring`);
      assert.ok(html.includes(".qa-upload-label:has(input:focus-visible)"), `${rel} missing :has(input:focus-visible) ring`);
      assert.match(html, /\.qa-upload-label input\[type="file"\] \{\s*position: absolute;\s*inset: 0;/);
    }
  }

  // Show the code disclosures: real files + exact function boundaries (doc-comment/declaration → closing brace)
  let panelCount = 0;
  for (const route of [HTML_ROUTES[0], HTML_ROUTES[1]]) {
    const html = fs.readFileSync(route, "utf8");
    const panels = [...html.matchAll(/<details class="show-code" data-src="([^"]+)" data-lines="(\d+)-(\d+)"/g)];
    assert.ok(panels.length >= 2, `${path.relative(ROOT, route)} should have >=2 Show the code disclosures`);
    for (const [, src, s, e] of panels) {
      panelCount++;
      const target = path.resolve(path.dirname(route), src);
      assert.ok(fs.existsSync(target), `Show the code target missing: ${src}`);
      const lines = fs.readFileSync(target, "utf8").split("\n");
      const start = Number(s);
      const end = Number(e);
      assert.ok(start >= 1 && end <= lines.length && end > start, `Invalid range ${s}-${e} for ${src}`);
      const first = lines[start - 1];
      assert.match(first, /^(\/\*\*|export (async )?function |async function |function )/, `${src}:${start} must start at a doc comment or declaration, got: ${first}`);
      assert.equal(lines[end - 1], "}", `${src}:${end} must end at the closing brace`);
      assert.notEqual(lines[start - 2]?.trim().startsWith("*"), true, `${src}:${start} starts mid-comment`);
      // The slice must contain exactly one top-level closing brace (the last line)
      const slice = lines.slice(start - 1, end);
      assert.equal(slice.filter((l) => l === "}").length, 1, `${src}:${s}-${e} spans more than one top-level declaration`);
    }
  }
  assert.equal(panelCount, 5);

  // Schema-valid conformance.json
  const suite = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(suite), []);
  assert.equal(suite.id, "roberta-base-squad2");
  assert.equal(suite.identity.hfId, "deepset/roberta-base-squad2");
  assert.equal(suite.suiteHash, computeSuiteHash(suite.assertions));

  // Schema-valid _questions.json
  const critique = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "_questions.json"), "utf8"));
  assert.deepEqual(validateCritique(critique), []);
  assert.equal(critique.id, "roberta-base-squad2");
  assert.ok(critique.guidanceConsulted.length >= 3);
  assert.ok((critique.followUpGoals || []).length >= 1);
  for (const fg of critique.followUpGoals || []) {
    assert.ok(["additive-demo", "targeted-fix"].includes(fg.kind), `Unexpected followUpGoal kind: ${fg.kind}`);
  }
});
