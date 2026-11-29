// Unit, worker-lifecycle, sliding-window chunker, multi-format upload parser, formula-safe export,
// static-invariant, NON_LITERAL_STAGE_PATTERNS, and conformance/critique schema tests for models/mobilebert-squad2/.
import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  ADVERSARIAL_PRESETS,
  aggregateOpenBookResults,
  ARCTIC_BYTES,
  ARCTIC_DIM,
  ARCTIC_LICENSE,
  ARCTIC_QUERY_PREFIX,
  ARCTIC_REPO,
  ARCTIC_SIZE_MB,
  CALIBRATION_PACK,
  CHECKLIST_PRESETS,
  clampNumber,
  computeCalibrationCurve,
  computeSentenceAnswerability,
  CORPUS_PRESETS,
  cosineSimilarity,
  countNonFinite,
  decideAbstention,
  DEFAULT_ABSTENTION_THRESHOLD,
  escapeCsvCell,
  findContextTokenRange,
  formatArcticQuery,
  formatChecklistCsv,
  formatChecklistJson,
  formatOpenBookCsv,
  formatOpenBookJson,
  getPresetById,
  LICENSE_SPDX,
  locateSpanInContext,
  MAX_SEQ_LENGTH,
  mergeChunkAnswers,
  MODEL_BYTES,
  MODEL_DTYPE,
  MODEL_FILE,
  MODEL_REPO,
  MODEL_SIZE_MB,
  parseAuditorUpload,
  parseFiniteThreshold,
  QA_PRESETS,
  rankPassagesByQuery,
  segmentContextBySpan,
  softmaxOverIndices,
  splitDocumentChunks,
  splitSentencesWithOffsets,
  UPSTREAM_REPO,
} from "../models/mobilebert-squad2/qa-core.mjs";
import { ArcticStageClient, MobileBertQaEngine } from "../models/mobilebert-squad2/qa.js";
import { computeSuiteHash, validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");
const MODEL_DIR = path.join(ROOT, "models", "mobilebert-squad2");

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

test("qa-core metadata constants, softmax over [CLS]+context, MobileBERT token range, and span locator", () => {
  assert.equal(UPSTREAM_REPO, "csarron/mobilebert-uncased-squad-v2");
  assert.equal(MODEL_REPO, "onnx-community/mobilebert-uncased-squad-v2-ONNX");
  assert.equal(MODEL_FILE, "onnx/model_quantized.onnx");
  assert.equal(MODEL_BYTES, 26_903_231);
  assert.equal(MODEL_SIZE_MB, 26.9);
  assert.equal(MODEL_DTYPE, "q8");
  assert.equal(LICENSE_SPDX, "MIT");
  assert.equal(MAX_SEQ_LENGTH, 512);

  assert.equal(ARCTIC_REPO, "Snowflake/snowflake-arctic-embed-xs");
  assert.equal(ARCTIC_BYTES, 22_972_992);
  assert.equal(ARCTIC_SIZE_MB, 22.97);
  assert.equal(ARCTIC_DIM, 384);
  assert.equal(ARCTIC_LICENSE, "Apache-2.0");
  assert.equal(
    formatArcticQuery("Which cache stores model weights?"),
    `${ARCTIC_QUERY_PREFIX}Which cache stores model weights?`,
  );

  // tau=0.00 safety: never snap 0 to fallback!
  assert.equal(parseFiniteThreshold("0.00", 0.25), 0);
  assert.equal(parseFiniteThreshold(0, 0.25), 0);
  assert.equal(parseFiniteThreshold("0.95", 0.25), 0.95);
  assert.equal(parseFiniteThreshold("", 0.25), 0.25);
  assert.equal(parseFiniteThreshold("bad", 0.25), 0.25);
  assert.equal(clampNumber(1.5, 0, 1), 1);

  assert.equal(countNonFinite([0.1, 0.2], [1, 2]), 0);
  assert.equal(countNonFinite([0.1, Number.NaN, Number.POSITIVE_INFINITY]), 2);

  // MobileBERT sequence: [CLS] q1 q2 [SEP] c1 c2 c3 [SEP] with token_type_ids
  const ids = [101, 2054, 3787, 102, 5032, 12731, 7373, 102];
  const ttypes = [0, 0, 0, 0, 1, 1, 1, 1];
  const range = findContextTokenRange(ids, 102, ttypes);
  assert.equal(range.ctxStart, 4);
  assert.equal(range.ctxEnd, 6);

  // Fallback without token_type_ids
  const range2 = findContextTokenRange(ids, 102, null);
  assert.equal(range2.ctxStart, 4);
  assert.equal(range2.ctxEnd, 6);

  // Softmax over [0, 4, 5, 6]
  const probs = softmaxOverIndices([6, 0, 0, 0, 0, 0, 0, 0], [0, 4, 5, 6]);
  assert.ok(probs[0] > 0.99);
  const sum = probs[0] + probs[4] + probs[5] + probs[6];
  assert.ok(Math.abs(sum - 1) < 1e-12);

  // Case-insensitive match for uncased MobileBERT WordPiece output
  const ctx = "Marie Curie discovered Polonium and Radium in 1898.";
  const loc = locateSpanInContext(ctx, "polonium and radium");
  assert.equal(loc.located, true);
  assert.equal(loc.answer, "Polonium and Radium");
  assert.equal(ctx.slice(loc.start, loc.end), "Polonium and Radium");

  const segs = segmentContextBySpan(ctx, loc.start, loc.end);
  assert.equal(segs.length, 3);
  assert.equal(segs[1].highlighted, true);
  assert.equal(segs[1].text, "Polonium and Radium");
});

test("qa-core abstention, sliding-window chunking, multi-format upload parser, calibration, answerability heat-map, and open-book aggregation", () => {
  const ans = decideAbstention(0.9866, 0.0001, DEFAULT_ABSTENTION_THRESHOLD);
  assert.equal(ans.abstained, false);
  assert.ok(ans.verdict.includes("ANSWERED"));

  const abst = decideAbstention(0.00001, 0.995, DEFAULT_ABSTENTION_THRESHOLD);
  assert.equal(abst.abstained, true);
  assert.ok(abst.verdict.includes("ABSTAINED"));

  // Exact boundary check for tau = 0.00 (never falsy snap)
  const zeroTau = decideAbstention(0.0001, 0.99, 0);
  assert.equal(zeroTau.threshold, 0);
  assert.equal(zeroTau.abstained, false);

  // Sliding-window chunker + global offset merger
  const longDoc = CHECKLIST_PRESETS[0].document;
  const chunks = splitDocumentChunks(longDoc, { maxChars: 900, overlap: 250 });
  assert.ok(chunks.length >= 3, "Long handbook should split into >=3 sliding windows");
  for (const c of chunks) {
    assert.equal(longDoc.slice(c.start, c.end), c.text);
  }
  const targetPhrase = "24 hours";
  const cIdx = chunks.findIndex((c) => c.text.includes(targetPhrase));
  assert.ok(cIdx >= 1);
  const localPos = chunks[cIdx].text.indexOf(targetPhrase);
  const merged = mergeChunkAnswers(
    chunks.map((c, idx) =>
      idx === cIdx
        ? {
            chunkIndex: idx,
            chunkStart: c.start,
            chunkEnd: c.end,
            answers: [{ answer: targetPhrase, score: 0.96, start: localPos, end: localPos + targetPhrase.length, located: true }],
            nullProb: 0.002,
            ms: 52,
            nanCount: 0,
          }
        : {
            chunkIndex: idx,
            chunkStart: c.start,
            chunkEnd: c.end,
            answers: [{ answer: "noise", score: 0.01, start: 0, end: 5, located: true }],
            nullProb: 0.97,
            ms: 48,
            nanCount: 0,
          },
    ),
    0.25,
  );
  assert.equal(merged.abstained, false);
  assert.equal(merged.answer, targetPhrase);
  assert.equal(longDoc.slice(merged.start, merged.end), targetPhrase);

  // parseAuditorUpload for .txt, .md, .csv, .json
  const upTxt = parseAuditorUpload("policy.txt", "Hosting is in Frankfurt.");
  assert.equal(upTxt.kind, "document");
  assert.equal(upTxt.documentText, "Hosting is in Frankfurt.");

  const upMd = parseAuditorUpload("faq.md", "# FAQ\nRetention is 90 days.");
  assert.equal(upMd.kind, "document");

  const upCsv = parseAuditorUpload("checks.csv", 'field,question\n"SLA","What is the SLA?"\n"Law","Which law governs?"\n');
  assert.equal(upCsv.kind, "checklist");
  assert.equal(upCsv.fields.length, 2);
  assert.equal(upCsv.fields[0].label, "SLA");

  const upJson = parseAuditorUpload(
    "bundle.json",
    JSON.stringify({ title: "MSA", document: "Governed by Delaware law.", fields: [{ label: "Law", question: "Which state?" }] }),
  );
  assert.equal(upJson.kind, "bundle");
  assert.equal(upJson.title, "MSA");
  assert.equal(upJson.fields.length, 1);

  assert.throws(() => parseAuditorUpload("empty.txt", "   "), /empty/i);
  assert.throws(() => parseAuditorUpload("bad.json", "{broken"), /Invalid JSON/i);

  // Calibration curve
  const { points, bestPoint } = computeCalibrationCurve(
    [
      { answerable: true, topScore: 0.98 },
      { answerable: false, topScore: 0.001 },
    ],
    21,
  );
  assert.equal(points.length, 21);
  assert.equal(bestPoint.accuracy, 1);
  assert.equal(bestPoint.hallucinationRate, 0);

  // Sentence answerability heat-map
  const sents = splitSentencesWithOffsets("Marie Curie discovered polonium and radium. Notebooks sit in France.");
  assert.equal(sents.length, 2);
  const heat = computeSentenceAnswerability(
    sents,
    [
      { answers: [{ answer: "polonium and radium", score: 0.98 }], nullProb: 0.001, nanCount: 0 },
      { answers: [{ answer: "France", score: 0.002 }], nullProb: 0.99, nanCount: 0 },
    ],
    0.25,
  );
  assert.equal(heat.supportedCount, 1);
  assert.equal(heat.sentences[0].heatLevel, 2);
  assert.equal(heat.sentences[1].heatLevel, 0);

  // Open-book ranking & synthesis + corpus-wide abstention (including tau=0.00 support)
  assert.ok(Math.abs(cosineSimilarity([1, 0], [1, 0]) - 1) < 1e-12);
  const docs = [
    { id: "d1", title: "Doc 1", text: "Answer is alpha." },
    { id: "d2", title: "Doc 2", text: "Unrelated text." },
  ];
  const ranked = rankPassagesByQuery([1, 0], docs, [[0.9, 0.1], [0.1, 0.9]], 2);
  assert.equal(ranked.topDocs[0].id, "d1");

  const aggAbstain = aggregateOpenBookResults(
    ranked.topDocs,
    [
      { answers: [{ answer: "alpha", score: 0.002, start: 10, end: 15 }], nullProb: 0.98, nanCount: 0 },
      { answers: [{ answer: "text", score: 0.001, start: 10, end: 14 }], nullProb: 0.99, nanCount: 0 },
    ],
    0.25,
  );
  assert.equal(aggAbstain.corpusAbstained, true);

  const aggZeroTau = aggregateOpenBookResults(
    ranked.topDocs,
    [
      { answers: [{ answer: "alpha", score: 0.002, start: 10, end: 15 }], nullProb: 0.98, nanCount: 0 },
      { answers: [{ answer: "text", score: 0.001, start: 10, end: 14 }], nullProb: 0.99, nanCount: 0 },
    ],
    0,
  );
  assert.equal(aggZeroTau.threshold, 0);
  assert.equal(aggZeroTau.corpusAbstained, false);
});

test("formula-safe RFC 4180 CSV & JSON exports neutralize formula injection and preserve snapshot fidelity", () => {
  assert.equal(escapeCsvCell("=SUM(A1:A2)"), "'=SUM(A1:A2)");
  assert.equal(escapeCsvCell(" =SUM(A1:A2)"), "' =SUM(A1:A2)");
  assert.equal(escapeCsvCell("\n=cmd"), '"\'\n=cmd"');
  assert.equal(escapeCsvCell("+cmd"), "'+cmd");
  assert.equal(escapeCsvCell("-2+3"), "'-2+3");
  assert.equal(escapeCsvCell("@evil"), "'@evil");
  assert.equal(escapeCsvCell('Hello, "world"'), '"Hello, ""world"""');

  const raggedCsv = parseAuditorUpload("ragged.csv", 'field,question\n"SLA"\n"Law","Which law?","extra"\n');
  assert.equal(raggedCsv.fields.length, 1);
  assert.equal(raggedCsv.fields[0].label, "Law");

  const raggedQuestionFirst = parseAuditorUpload("ragged-q-first.csv", 'question,field\n"What is the SLA?"\n');
  assert.equal(raggedQuestionFirst.fields.length, 1);
  assert.equal(raggedQuestionFirst.fields[0].label, "Check 1");
  assert.equal(raggedQuestionFirst.fields[0].question, "What is the SLA?");

  const rows = [
    { label: "=Injected", question: "Q1?", abstained: false, answer: "60 days", spanScore: 0.98, nullProb: 0.001, chunkIndex: 0, chunkCount: 3, start: 10, end: 17 },
    { label: "Missing SLA", question: "Q2?", abstained: true, answer: "bad", spanScore: 0.0002, nullProb: 0.998, chunkIndex: 1, chunkCount: 3, start: 0, end: 3 },
  ];
  const csv = formatChecklistCsv(rows, { threshold: 0 });
  assert.ok(csv.includes("'=Injected"));
  assert.ok(csv.includes(",ABSTAINED,,0.000200,0.998000,1,3,,,0.00,"));
  assert.ok(csv.endsWith("\r\n"));

  const parsed = JSON.parse(formatChecklistJson(rows, { threshold: 0, documentTitle: "MSA", chunkCount: 3 }));
  assert.equal(parsed.modelRepo, "onnx-community/mobilebert-uncased-squad-v2-ONNX");
  assert.equal(parsed.license, "MIT");
  assert.equal(parsed.threshold, 0);
  assert.equal(parsed.chunkCount, 3);
  assert.equal(parsed.fields[0].status, "ANSWERED");
  assert.equal(parsed.fields[1].status, "ABSTAINED");
  assert.equal(parsed.fields[1].extractedValue, null);

  const obCsv = formatOpenBookCsv(
    {
      threshold: 0.25,
      rows: [{ docId: "d1", title: "+Sheet", similarity: 0.85, abstained: false, answer: "polonium", spanScore: 0.99, nullProb: 0.001, start: 5, end: 13 }],
    },
    {},
  );
  assert.ok(obCsv.includes("'+Sheet"));
  assert.ok(obCsv.includes("Snowflake/snowflake-arctic-embed-xs"));

  const obJson = JSON.parse(
    formatOpenBookJson(
      { threshold: 0, corpusAbstained: true, winner: null, rows: [] },
      { question: "Unanswerable?", corpusName: "Handbook" },
    ),
  );
  assert.equal(obJson.threshold, 0);
  assert.equal(obJson.stage1Model, "Snowflake/snowflake-arctic-embed-xs");
  assert.equal(obJson.stage2Model, "onnx-community/mobilebert-uncased-squad-v2-ONNX");
  assert.equal(obJson.stage2License, "MIT");
});

test("MobileBertQaEngine & ArcticStageClient enforce coalesced load, strict FIFO queue, fatal teardown, and err.isDisposed on dispose", async () => {
  const qaWorkers = [];
  const qa = new MobileBertQaEngine({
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

  const failRun = qa.answer({ question: "Q3", context: "C3" });
  qaWorkers[1].emit("error", { message: "WASM OOM" });
  await assert.rejects(failRun, /WASM OOM/);
  assert.equal(qa.ready, false);
  assert.equal(qa.worker, null);

  // ArcticStageClient FIFO + type:"embed" + err.isDisposed check
  const axWorkers = [];
  const ax = new ArcticStageClient({
    workerFactory: (url) => {
      const w = new MockWorker(url);
      axWorkers.push(w);
      return w;
    },
  });
  const axLoad = ax.load();
  axWorkers[0].emit("message", { type: "ready", device: "wasm" });
  await axLoad;
  const e1 = ax.embed(["hello"]);
  const e2 = ax.embed(["world"]);
  assert.equal(axWorkers[0].sent.length, 2);
  assert.equal(axWorkers[0].sent[1].type, "embed");
  assert.equal(axWorkers[0].sent[1].pooling, "cls");
  ax.dispose("release arctic");
  assert.equal(axWorkers[0].terminated, true);
  await assert.rejects(e1, (err) => err?.isDisposed === true);
  await assert.rejects(e2, (err) => err?.isDisposed === true);
});

test("presets, static invariants, Show-the-code line bounds, NON_LITERAL_STAGE_PATTERNS, zero .innerHTML, zero raw hex, worker lifecycle, and schemas", () => {
  assert.ok(QA_PRESETS.length >= 4);
  assert.equal(getPresetById("science").id, "science");
  assert.ok(QA_PRESETS.every((p) => p.questions.some((q) => q.answerable) && p.questions.some((q) => !q.answerable)));
  assert.ok(CALIBRATION_PACK.probes.filter((p) => p.answerable).length >= 3);
  assert.ok(CALIBRATION_PACK.probes.filter((p) => !p.answerable).length >= 3);
  assert.ok(CHECKLIST_PRESETS.length >= 3);
  assert.ok(ADVERSARIAL_PRESETS.length >= 3);
  assert.ok(CORPUS_PRESETS.length >= 2);

  const htmlRoutes = [
    path.join(MODEL_DIR, "index.html"),
    path.join(MODEL_DIR, "basics", "index.html"),
    path.join(MODEL_DIR, "practical", "index.html"),
    path.join(MODEL_DIR, "wild", "index.html"),
    path.join(MODEL_DIR, "multi-model", "index.html"),
  ];
  const codeFiles = [
    path.join(MODEL_DIR, "worker.js"),
    path.join(MODEL_DIR, "qa-core.mjs"),
    path.join(MODEL_DIR, "qa.js"),
    path.join(MODEL_DIR, "qa.css"),
  ];
  const jsonFiles = [
    path.join(MODEL_DIR, "conformance.json"),
    path.join(MODEL_DIR, "_questions.json"),
  ];

  assert.equal(fs.existsSync(path.join(MODEL_DIR, "acceptance.json")), false);

  // Stage 9 Currency Trap: zero trailing punctuation after version pins anywhere
  const auditTransformersRe = /@huggingface\/transformers@([^/ \t"'<>`]+)/g;
  const auditOrtRe = /onnxruntime-web@([^/ \t"'<>`]+)/g;
  for (const file of [...htmlRoutes, ...codeFiles, ...jsonFiles]) {
    const src = fs.readFileSync(file, "utf8");
    const rel = path.relative(ROOT, file);
    for (const m of src.matchAll(auditTransformersRe)) {
      assert.match(m[1], /^\d+\.\d+\.\d+$/, `Invalid non-semver transformers pin token in ${rel}: ${m[0]}`);
    }
    for (const m of src.matchAll(auditOrtRe)) {
      assert.match(m[1], /^\d+\.\d+\.\d+$/, `Invalid non-semver ORT pin token in ${rel}: ${m[0]}`);
    }
  }

  for (const file of [...htmlRoutes, ...codeFiles]) {
    const src = fs.readFileSync(file, "utf8");
    const rel = path.relative(ROOT, file);

    assert.doesNotMatch(src, /\.innerHTML\b/, `Found forbidden .innerHTML in ${rel}`);
    assert.doesNotMatch(src, /var\(--(?:ok|err)\b/, `Found forbidden --ok/--err token in ${rel}`);

    if (file.endsWith(".html")) {
      for (const m of src.matchAll(/<style\b[^>]*>([\s\S]*?)<\/style>/gi)) {
        assert.doesNotMatch(m[1], /#[0-9a-fA-F]{3,8}\b/, `Found raw hex color in <style> of ${rel}`);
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
  assert.match(workerSrc, /import\s*\{\s*TRANSFORMERS_URL\s*\}\s*from\s*"\.\.\/\.\.\/lib\/webai\.js"/);
  assert.doesNotMatch(workerSrc, /cdn\.jsdelivr\.net\/npm\/@huggingface\/transformers@/);
  assert.doesNotMatch(workerSrc, /handle_impossible_answer/);
  for (const token of ["disposeEpoch", "loadEpoch", "cancelledByEpoch", "enqueueOp", "reqDisposeEpoch", "dispose?.()"]) {
    assert.ok(workerSrc.includes(token), `worker.js missing lifecycle guard: ${token}`);
  }

  // Required landmarks, Show the code summaries + exact data-lines, literal IDs, and zero falsy || threshold checks
  for (const file of htmlRoutes) {
    const html = fs.readFileSync(file, "utf8");
    const rel = path.relative(ROOT, file);
    assert.ok(html.includes("<main>"), `${rel} missing <main>`);
    assert.ok(html.includes('class="crumbs"'), `${rel} missing .crumbs nav`);
    assert.ok(html.includes('class="ladder-nav"'), `${rel} missing .ladder-nav`);
    assert.ok(html.includes("createModelLoader"), `${rel} missing createModelLoader`);
    assert.ok(html.includes("onnx-community/mobilebert-uncased-squad-v2-ONNX"), `${rel} missing literal ONNX repo ID`);
    assert.ok(html.includes("MIT"), `${rel} missing MIT license disclosure`);
    assert.doesNotMatch(html, /Number\([^)]*Threshold[^)]*\)\s*\|\|/, `${rel} must not use falsy || on threshold`);

    const detailsMatches = [...html.matchAll(/<details\b([^>]*)>([\s\S]*?)<\/details>/gi)];
    const showCodes = detailsMatches.filter((m) => m[1].includes("show-code"));
    assert.ok(showCodes.length >= 2, `${rel} should have >=2 Show the code disclosures`);
    for (const sc of showCodes) {
      const attrs = sc[1];
      const inner = sc[2];
      const summaryMatch = inner.match(/<summary>([\s\S]*?)<\/summary>/i);
      assert.ok(summaryMatch && summaryMatch[1].trim().startsWith("Show the code — "), `${rel} <summary> must start with 'Show the code — '`);
      const srcMatch = attrs.match(/data-src="([^"]+)"/);
      const linesMatch = attrs.match(/data-lines="(\d+)-(\d+)"/);
      assert.ok(srcMatch, `${rel} show-code missing data-src`);
      assert.ok(linesMatch, `${rel} show-code missing exact data-lines="start-end"`);
      const targetPath = path.resolve(path.dirname(file), srcMatch[1]);
      assert.ok(fs.existsSync(targetPath), `${rel} show-code target missing: ${srcMatch[1]}`);
      const totalLines = fs.readFileSync(targetPath, "utf8").replace(/\n+$/, "").split("\n").length;
      const start = Number(linesMatch[1]);
      const end = Number(linesMatch[2]);
      assert.ok(start >= 1 && end >= start && end <= totalLines, `${rel} invalid data-lines=${start}-${end} (total ${totalLines})`);
    }
  }

  // Multi-model Workflow Model Pack Bar & literal repo checks
  const mmHtml = fs.readFileSync(path.join(MODEL_DIR, "multi-model", "index.html"), "utf8");
  assert.ok(mmHtml.includes("<div data-model-pack></div>"), "multi-model missing <div data-model-pack></div>");
  assert.ok(mmHtml.includes("Snowflake/snowflake-arctic-embed-xs"), "multi-model missing literal Stage 1 Arctic repo ID");
  assert.ok(mmHtml.includes('label: "Stage 1:'), "multi-model missing explicit label on Stage 1 loader");
  assert.ok(mmHtml.includes('label: "Stage 2:'), "multi-model missing explicit label on Stage 2 loader");

  // Exact STAGE_PATTERNS extraction check (mirrors check-portfolio-acceptance.mjs)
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
    ["Snowflake/snowflake-arctic-embed-xs", "onnx-community/mobilebert-uncased-squad-v2-ONNX"],
  );

  // Schema-valid conformance.json & _questions.json
  const suite = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(suite), []);
  assert.equal(suite.suiteHash, computeSuiteHash(suite.assertions));

  const critique = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "_questions.json"), "utf8"));
  assert.deepEqual(validateCritique(critique), []);
  assert.ok(critique.guidanceConsulted.length >= 3);
  for (const fg of critique.followUpGoals || []) {
    assert.ok(["additive-demo", "targeted-fix"].includes(fg.kind), `Unexpected followUpGoal kind: ${fg.kind}`);
  }
});
