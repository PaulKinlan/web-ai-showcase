// Unit, worker-lifecycle, formula-safe export, static-invariant, NON_LITERAL_STAGE_PATTERNS,
// and conformance/critique schema tests for models/tinyroberta-squad2/.
import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  aggregateOpenBookResults,
  CALIBRATION_PACK,
  CHECKLIST_PRESETS,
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
  formatChecklistCsv,
  formatChecklistJson,
  formatOpenBookCsv,
  formatOpenBookJson,
  getPresetById,
  LICENSE_SPDX,
  locateSpanInContext,
  MAX_SEQ_LENGTH,
  MINILM_BYTES,
  MINILM_DIM,
  MINILM_LICENSE,
  MINILM_REPO,
  MINILM_SIZE_MB,
  MODEL_BYTES,
  MODEL_DTYPE,
  MODEL_FILE,
  MODEL_REPO,
  MODEL_SIZE_MB,
  PERTURBATION_PRESETS,
  QA_PRESETS,
  rankPassagesByQuery,
  segmentContextBySpan,
  softmaxOverIndices,
  splitSentencesWithOffsets,
  UPSTREAM_REPO,
} from "../models/tinyroberta-squad2/qa-core.mjs";
import { MinilmStageClient, TinyRobertaQaEngine } from "../models/tinyroberta-squad2/qa.js";
import { computeSuiteHash, validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");
const MODEL_DIR = path.join(ROOT, "models", "tinyroberta-squad2");

// Exact NON_LITERAL_STAGE_PATTERNS from scripts/check-portfolio-acceptance.mjs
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

test("qa-core metadata constants, softmax over SQuAD v2 indices, context range, and span locator", () => {
  assert.equal(UPSTREAM_REPO, "deepset/tinyroberta-squad2");
  assert.equal(MODEL_REPO, "onnx-community/tinyroberta-squad2-ONNX");
  assert.equal(MODEL_FILE, "onnx/model_quantized.onnx");
  assert.equal(MODEL_BYTES, 82_141_214);
  assert.equal(MODEL_SIZE_MB, 82.1);
  assert.equal(MODEL_DTYPE, "q8");
  assert.equal(LICENSE_SPDX, "CC-BY-4.0");
  assert.equal(MAX_SEQ_LENGTH, 512);
  assert.equal(MINILM_REPO, "Xenova/all-MiniLM-L6-v2");
  assert.equal(MINILM_BYTES, 22_972_370);
  assert.equal(MINILM_SIZE_MB, 23.0);
  assert.equal(MINILM_DIM, 384);
  assert.equal(MINILM_LICENSE, "Apache-2.0");

  assert.equal(clampNumber(1.5, 0, 1), 1);
  assert.equal(clampNumber("abc", 0, 1, 0.25), 0.25);
  assert.equal(countNonFinite([0.1, 0.2], [1, 2]), 0);
  assert.equal(countNonFinite([0.1, Number.NaN, Number.POSITIVE_INFINITY]), 2);

  // RoBERTa sequence: <s> q1 q2 </s> </s> c1 c2 c3 </s> (sep = 2)
  const range = findContextTokenRange([0, 10, 11, 2, 2, 20, 21, 22, 2], 2);
  assert.equal(range.ctxStart, 5);
  assert.equal(range.ctxEnd, 7);

  // Softmax over [0, 5, 6, 7]
  const probs = softmaxOverIndices([6, 0, 0, 0, 0, 0, 0, 0, 0], [0, 5, 6, 7]);
  assert.ok(probs[0] > 0.99);
  const sum = probs[0] + probs[5] + probs[6] + probs[7];
  assert.ok(Math.abs(sum - 1) < 1e-12);

  // Leading RoBERTa BPE space trimmed cleanly with exact char offsets
  const ctx = "Marie Curie discovered polonium and radium in 1898.";
  const loc = locateSpanInContext(ctx, " polonium and radium");
  assert.equal(loc.located, true);
  assert.equal(loc.answer, "polonium and radium");
  assert.equal(ctx.slice(loc.start, loc.end), "polonium and radium");

  // Whitespace-collapsed fallback when source contains a line break
  const multiLineCtx = "Northstar Cloud\naggregate liability cap is twelve\nmonths of fees.";
  const loc2 = locateSpanInContext(multiLineCtx, "twelve months of fees");
  assert.equal(loc2.located, true);
  assert.equal(multiLineCtx.slice(loc2.start, loc2.end), "twelve\nmonths of fees");

  // Segment helper for zero-innerHTML DOM rendering
  const segs = segmentContextBySpan(ctx, loc.start, loc.end);
  assert.equal(segs.length, 3);
  assert.equal(segs[1].highlighted, true);
  assert.equal(segs[1].text, "polonium and radium");
});

test("qa-core abstention logic, calibration curve, sentence coverage heat-map, and open-book aggregation", () => {
  const ans = decideAbstention(0.994, 0.0001, DEFAULT_ABSTENTION_THRESHOLD);
  assert.equal(ans.abstained, false);
  assert.ok(ans.verdict.includes("ANSWERED"));

  const abst = decideAbstention(0.000001, 0.998, DEFAULT_ABSTENTION_THRESHOLD);
  assert.equal(abst.abstained, true);
  assert.ok(abst.verdict.includes("ABSTAINED"));

  // Exact [0, 1] boundary thresholds (regression for tau=0.00 falsy snap bug)
  const zeroTau = decideAbstention(0.0001, 0.99, 0);
  assert.equal(zeroTau.threshold, 0);
  assert.equal(zeroTau.abstained, false);
  const oneTau = decideAbstention(0.99, 0.001, 1);
  assert.equal(oneTau.threshold, 1);
  assert.equal(oneTau.abstained, true);

  // Calibration sweep cleanly achieves 100% accuracy & 0% hallucination rate
  const samples = [
    { answerable: true, topScore: 0.99 },
    { answerable: true, topScore: 0.92 },
    { answerable: false, topScore: 0.0001 },
    { answerable: false, topScore: 0.002 },
  ];
  const { points, bestPoint } = computeCalibrationCurve(samples, 21);
  assert.equal(points.length, 21);
  assert.equal(bestPoint.accuracy, 1);
  assert.equal(bestPoint.hallucinationRate, 0);

  // Sentence coverage heat-map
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
  assert.equal(cov.sentences[0].hits, 1);
  assert.equal(cov.sentences[2].hits, 0);

  // Cosine similarity & Open-Book multi-doc synthesis + corpus-wide abstention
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
  assert.equal(aggWin.winner.docId, "d1");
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
});

test("formula-safe RFC 4180 CSV & JSON exports neutralize formula injection and preserve snapshot fidelity", () => {
  assert.equal(escapeCsvCell("=SUM(A1:A2)"), "'=SUM(A1:A2)");
  assert.equal(escapeCsvCell("+cmd|' /C calc'!A0"), "'+cmd|' /C calc'!A0");
  assert.equal(escapeCsvCell("-2+3"), "'-2+3");
  assert.equal(escapeCsvCell("@evil"), "'@evil");
  assert.equal(escapeCsvCell('Hello, "world"'), '"Hello, ""world"""');

  const rows = [
    { label: "=Injected", question: "Q1?", abstained: false, answer: "60 days", spanScore: 0.98, nullProb: 0.001, start: 10, end: 17 },
    { label: "Missing SLA", question: "Q2?", abstained: true, answer: "bad", spanScore: 0.0002, nullProb: 0.998, start: 0, end: 3 },
  ];
  const csv = formatChecklistCsv(rows, { threshold: 0.25 });
  assert.ok(csv.includes("'=Injected"));
  assert.ok(csv.includes(",ABSTAINED,,0.000200,0.998000,,,"));
  assert.ok(csv.endsWith("\r\n"));

  const parsed = JSON.parse(formatChecklistJson(rows, { threshold: 0.25, documentTitle: "MSA" }));
  assert.equal(parsed.modelRepo, "onnx-community/tinyroberta-squad2-ONNX");
  assert.equal(parsed.license, "CC-BY-4.0");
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

  const obJson = JSON.parse(
    formatOpenBookJson(
      { threshold: 0.25, corpusAbstained: true, winner: null, rows: [] },
      { question: "Unanswerable?", corpusName: "Handbook" },
    ),
  );
  assert.equal(obJson.corpusAbstained, true);
  assert.equal(obJson.stage2License, "CC-BY-4.0");
});

test("TinyRobertaQaEngine & MinilmStageClient enforce coalesced load, strict FIFO queue, fatal teardown, and err.isDisposed on dispose", async () => {
  const qaWorkers = [];
  const qa = new TinyRobertaQaEngine({
    workerFactory: (url) => {
      const w = new MockWorker(url);
      qaWorkers.push(w);
      return w;
    },
  });

  // Coalesced load: 2 concurrent callers -> exactly 1 { type: "load" }
  const l1 = qa.load();
  const l2 = qa.load();
  assert.equal(qaWorkers.length, 1);
  assert.equal(qaWorkers[0].sent.length, 1);
  assert.equal(qaWorkers[0].sent[0].type, "load");

  qaWorkers[0].emit("message", { type: "ready", device: "wasm", dtype: "q8" });
  await Promise.all([l1, l2]);
  assert.equal(qa.ready, true);

  // Strict FIFO outbound queue: 2 queued answers only send #2 after #1 finishes
  const a1 = qa.answer({ question: "Q1", context: "C1" });
  const a2 = qa.answer({ question: "Q2", context: "C2" });
  assert.equal(qaWorkers[0].sent.length, 2); // load + answer #1 only!
  const id1 = qaWorkers[0].sent[1].id;
  qaWorkers[0].emit("message", { type: "result", id: id1, topScore: 0.99, answers: [] });
  await a1;
  assert.equal(qaWorkers[0].sent.length, 3); // now answer #2 sent!

  // Dispose immediately sends { type: "dispose" }, terminates, and rejects pending with err.isDisposed = true
  qa.dispose("user clicked release");
  assert.equal(qaWorkers[0].sent[3].type, "dispose");
  assert.equal(qaWorkers[0].terminated, true);
  await assert.rejects(a2, (err) => err?.isDisposed === true);

  // Reload after dispose spawns fresh worker cleanly
  const l3 = qa.load();
  assert.equal(qaWorkers.length, 2);
  // Stale message on old worker is ignored
  qaWorkers[0].emit("message", { type: "ready", device: "wasm" });
  assert.equal(qa.ready, false);
  qaWorkers[1].emit("message", { type: "ready", device: "wasm" });
  await l3;
  assert.equal(qa.ready, true);

  // Fatal worker error tears down worker cleanly for Retry
  const failRun = qa.answer({ question: "Q3", context: "C3" });
  qaWorkers[1].emit("error", { message: "WASM OOM" });
  await assert.rejects(failRun, /WASM OOM/);
  assert.equal(qa.ready, false);
  assert.equal(qa.worker, null);

  // MinilmStageClient FIFO + err.isDisposed check
  const mlWorkers = [];
  const ml = new MinilmStageClient({
    workerFactory: (url) => {
      const w = new MockWorker(url);
      mlWorkers.push(w);
      return w;
    },
  });
  const mlLoad = ml.load();
  mlWorkers[0].emit("message", { type: "ready", device: "wasm" });
  await mlLoad;
  const e1 = ml.embed(["hello"]);
  const e2 = ml.embed(["world"]);
  assert.equal(mlWorkers[0].sent.length, 2); // load + run #1 only
  ml.dispose("release minilm");
  assert.equal(mlWorkers[0].terminated, true);
  await assert.rejects(e1, (err) => err?.isDisposed === true);
  await assert.rejects(e2, (err) => err?.isDisposed === true);
});

test("presets, static invariants, NON_LITERAL_STAGE_PATTERNS, zero .innerHTML, zero raw hex, worker lifecycle, and schemas", () => {
  // Preset sanity
  assert.ok(QA_PRESETS.length >= 4);
  assert.equal(getPresetById("science").id, "science");
  assert.ok(QA_PRESETS.every((p) => p.questions.some((q) => q.answerable) && p.questions.some((q) => !q.answerable)));
  assert.ok(CALIBRATION_PACK.probes.filter((p) => p.answerable).length >= 3);
  assert.ok(CALIBRATION_PACK.probes.filter((p) => !p.answerable).length >= 3);
  assert.ok(CHECKLIST_PRESETS.length >= 3);
  assert.ok(PERTURBATION_PRESETS.length >= 2);
  assert.ok(CORPUS_PRESETS.length >= 2);

  const htmlRoutes = [
    path.join(MODEL_DIR, "index.html"),
    path.join(MODEL_DIR, "basics", "index.html"),
    path.join(MODEL_DIR, "practical", "index.html"),
    path.join(MODEL_DIR, "wild", "index.html"),
    path.join(MODEL_DIR, "multi-model", "index.html"),
  ];
  const jsFiles = [
    path.join(MODEL_DIR, "worker.js"),
    path.join(MODEL_DIR, "qa-core.mjs"),
    path.join(MODEL_DIR, "qa.js"),
  ];

  const jsonFiles = [
    path.join(MODEL_DIR, "conformance.json"),
    path.join(MODEL_DIR, "_questions.json"),
  ];

  // Confirm no acceptance.json exists (parent handles manifests)
  assert.equal(fs.existsSync(path.join(MODEL_DIR, "acceptance.json")), false);

  // Exact audit-model-currency.mjs Stage 9 version token hygiene across EVERY text file (incl. JSON!)
  const auditTransformersRe = /@huggingface\/transformers@([^/ \t"'<>`]+)/g;
  const auditOrtRe = /onnxruntime-web@([^/ \t"'<>`]+)/g;
  for (const file of [...htmlRoutes, ...jsFiles, ...jsonFiles]) {
    const src = fs.readFileSync(file, "utf8");
    const rel = path.relative(ROOT, file);
    for (const m of src.matchAll(auditTransformersRe)) {
      assert.match(m[1], /^\d+\.\d+\.\d+$/, `Invalid non-semver transformers pin token in ${rel}: ${m[0]}`);
    }
    for (const m of src.matchAll(auditOrtRe)) {
      assert.match(m[1], /^\d+\.\d+\.\d+$/, `Invalid non-semver ORT pin token in ${rel}: ${m[0]}`);
    }
  }

  for (const file of [...htmlRoutes, ...jsFiles]) {
    const src = fs.readFileSync(file, "utf8");
    const rel = path.relative(ROOT, file);

    // Zero .innerHTML anywhere
    assert.doesNotMatch(src, /\.innerHTML\b/, `Found forbidden .innerHTML in ${rel}`);

    // Zero --ok / --err design token mistakes
    assert.doesNotMatch(src, /var\(--(?:ok|err)\b/, `Found forbidden --ok/--err token in ${rel}`);

    // Zero raw hex colors in CSS <style> blocks or JS files
    if (file.endsWith(".html")) {
      for (const m of src.matchAll(/<style\b[^>]*>([\s\S]*?)<\/style>/gi)) {
        assert.doesNotMatch(m[1], /#[0-9a-fA-F]{3,8}\b/, `Found raw hex color in <style> of ${rel}`);
      }
    } else {
      assert.doesNotMatch(src, /["'`]#[0-9a-fA-F]{3,8}["'`]/, `Found raw hex color in ${rel}`);
    }

    // NON_LITERAL_STAGE_PATTERNS compliance
    const scanSrc = file.endsWith(".html") ? stripHtmlNonScript(src) : src;
    const blanked = stripCommentsAndStrings(scanSrc);
    for (const re of NON_LITERAL_STAGE_PATTERNS) {
      re.lastIndex = 0;
      const hit = re.exec(blanked);
      assert.equal(hit, null, `NON_LITERAL_STAGE_PATTERNS hit in ${rel}: ${hit?.[0]}`);
    }
  }

  // Worker lifecycle, shared Transformers.js pin, and no Python-only pipeline option
  const workerSrc = fs.readFileSync(path.join(MODEL_DIR, "worker.js"), "utf8");
  assert.match(workerSrc, /import\s*\{\s*TRANSFORMERS_URL\s*\}\s*from\s*"\.\.\/\.\.\/lib\/webai\.js"/);
  assert.doesNotMatch(workerSrc, /cdn\.jsdelivr\.net\/npm\/@huggingface\/transformers@/, "worker.js must use shared TRANSFORMERS_URL, not a local override");
  assert.doesNotMatch(workerSrc, /handle_impossible_answer/, "worker.js must not pass unsupported Python-only handle_impossible_answer to Transformers.js pipeline");
  for (const token of ["disposeEpoch", "loadEpoch", "cancelledByEpoch", "enqueueOp", "reqDisposeEpoch", "dispose?.()"]) {
    assert.ok(workerSrc.includes(token), `worker.js missing lifecycle guard: ${token}`);
  }

  // Basics tau=0.00 slider boundary regression guard (must not use falsy || fallback)
  const basicsHtml = fs.readFileSync(path.join(MODEL_DIR, "basics", "index.html"), "utf8");
  assert.doesNotMatch(basicsHtml, /Number\(\$\("calThreshold"\)\.value\)\s*\|\|/, "basics/index.html must not use || fallback on calThreshold (breaks tau=0.00)");

  // Knock-out replacement produces clean English without duplicate words
  const contractTrap = PERTURBATION_PRESETS.find((p) => p.id === "contract-trap");
  const koDays = contractTrap.knockouts.find((k) => k.id === "ko-days");
  assert.doesNotMatch(contractTrap.passage.replace(koDays.target, koDays.replacement), /\bprior\s+prior\b/i);

  // Required landmarks & literal model IDs on all 5 HTML routes
  for (const file of htmlRoutes) {
    const html = fs.readFileSync(file, "utf8");
    const rel = path.relative(ROOT, file);
    assert.ok(html.includes("<main>"), `${rel} missing <main>`);
    assert.ok(html.includes('class="crumbs"'), `${rel} missing .crumbs nav`);
    assert.ok(html.includes('class="ladder-nav"'), `${rel} missing .ladder-nav`);
    assert.ok(html.includes("createModelLoader"), `${rel} missing createModelLoader`);
    assert.ok(html.includes("onnx-community/tinyroberta-squad2-ONNX"), `${rel} missing literal ONNX repo ID`);
    assert.ok(html.includes("CC-BY-4.0"), `${rel} missing CC-BY-4.0 license disclosure`);
  }
  const mmHtml = fs.readFileSync(path.join(MODEL_DIR, "multi-model", "index.html"), "utf8");
  assert.ok(mmHtml.includes("Xenova/all-MiniLM-L6-v2"), "multi-model missing literal Stage 1 MiniLM repo ID");

  // Show the code disclosures resolve to real files
  for (const route of [htmlRoutes[0], htmlRoutes[1]]) {
    const html = fs.readFileSync(route, "utf8");
    const srcs = [...html.matchAll(/data-src="([^"]+)"/g)].map((m) => m[1]);
    assert.ok(srcs.length >= 2, `${path.relative(ROOT, route)} should have >=2 Show the code disclosures`);
    for (const s of srcs) {
      assert.ok(fs.existsSync(path.resolve(path.dirname(route), s)), `Show the code target missing: ${s}`);
    }
  }

  // Schema-valid conformance.json
  const suite = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(suite), []);
  assert.equal(suite.suiteHash, computeSuiteHash(suite.assertions));

  // Schema-valid _questions.json
  const critique = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "_questions.json"), "utf8"));
  assert.deepEqual(validateCritique(critique), []);
  assert.ok(critique.guidanceConsulted.length >= 3);
  for (const fg of critique.followUpGoals || []) {
    assert.ok(["additive-demo", "targeted-fix"].includes(fg.kind), `Unexpected followUpGoal kind: ${fg.kind}`);
  }
});
