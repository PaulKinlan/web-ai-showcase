// Unit, lifecycle, cased-vs-lowercased fidelity, 384/512 sliding-window chunking,
// ragged RFC 4180 CSV parser, OWASP formula-safe CSV/MD/JSON export, Stage 2 NLI alignment,
// static-invariant, NON_LITERAL_STAGE_PATTERNS, and conformance/critique schema tests for
// models/distilbert-base-cased-distilled-squad/.
import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  analyzeCaseFidelity,
  autoSelectContextColumn,
  BASICS_PROBES,
  buildNliVerificationClaim,
  clampNumber,
  COMBINED_PIPELINE_MB,
  computeSquadV1Margins,
  countNonFinite,
  decodeCandidateSpans,
  DO_LOWER_CASE,
  escapeCsvCell,
  evaluateNliGroundedness,
  findContextTokenRange,
  FIRST_VISIT_BYTES,
  FIRST_VISIT_SIZE_MB,
  formatExportCsv,
  formatExportJson,
  formatExtractionMarkdown,
  getOverviewPreset,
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
  OVERVIEW_PRESETS,
  parseRfc4180Csv,
  parseUploadedDocumentOrBatch,
  PRACTICAL_TEMPLATES,
  resolveNliClassIndices,
  segmentContextBySpan,
  softmaxOverIndices,
  splitContextWindows,
  splitTokenWindows,
  SQUAD_VERSION,
  STAGE2_BYTES,
  STAGE2_DTYPE,
  STAGE2_LICENSE,
  STAGE2_REPO,
  STAGE2_SIZE_MB,
  summarizeTokenCasing,
  summarizeWordPieceSpan,
  UPSTREAM_REPO,
  VOCAB_SIZE,
  WILD_PROBES,
} from "../models/distilbert-base-cased-distilled-squad/squad-cased-core.mjs";
import {
  DistilBertCasedQaEngine,
  ZeroShotNliStage2Client,
} from "../models/distilbert-base-cased-distilled-squad/squad-cased.js";
import { computeSuiteHash, validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");
const MODEL_DIR = path.join(ROOT, "models", "distilbert-base-cased-distilled-squad");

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

test("squad-cased-core metadata, SQuAD v1.1 decoding, cased WordPiece telemetry, and case-fidelity delta", () => {
  assert.equal(UPSTREAM_REPO, "distilbert/distilbert-base-cased-distilled-squad");
  assert.equal(MODEL_REPO, "Xenova/distilbert-base-cased-distilled-squad");
  assert.equal(MODEL_FILE, "onnx/model_quantized.onnx");
  assert.equal(MODEL_BYTES, 65_811_627);
  assert.equal(MODEL_SIZE_MB, 65.81);
  assert.equal(FIRST_VISIT_BYTES, 66_481_440);
  assert.equal(FIRST_VISIT_SIZE_MB, 66.48);
  assert.equal(MODEL_DTYPE, "q8");
  assert.equal(LICENSE_SPDX, "Apache-2.0");
  assert.equal(VOCAB_SIZE, 28996);
  assert.equal(DO_LOWER_CASE, false);
  assert.equal(SQUAD_VERSION, "1.1");
  assert.equal(MAX_SEQ_LENGTH, 512);

  assert.equal(STAGE2_REPO, "Xenova/nli-deberta-v3-xsmall");
  assert.equal(STAGE2_BYTES, 87_246_587);
  assert.equal(STAGE2_SIZE_MB, 87.25);
  assert.equal(STAGE2_DTYPE, "q8");
  assert.equal(STAGE2_LICENSE, "MIT");
  assert.equal(COMBINED_PIPELINE_MB, 153.1);

  assert.equal(clampNumber(40, 1, 32, 15), 32);
  assert.equal(clampNumber("", 1, 32, 15), 15);
  assert.equal(countNonFinite([0.1, Number.NaN, 1], [Number.NEGATIVE_INFINITY]), 2);

  // DistilBERT sequence without token_type_ids: [CLS] q1 q2 [SEP] c1 c2 c3 [SEP]
  const ids = [101, 2054, 3787, 102, 5032, 12731, 7373, 102];
  const range = findContextTokenRange(ids, 102);
  assert.equal(range.questionStart, 1);
  assert.equal(range.questionEnd, 2);
  assert.equal(range.ctxStart, 4);
  assert.equal(range.ctxEnd, 6);

  // Softmax strictly over context indices [4, 5, 6] (no [CLS] index 0)
  const probs = softmaxOverIndices([9, 0, 0, 0, 5, 1, 1, 0], [4, 5, 6]);
  assert.equal(probs[0], 0);
  assert.ok(probs[4] > 0.95);
  assert.ok(Math.abs((probs[4] + probs[5] + probs[6]) - 1) < 1e-12);

  // Decode spans respecting maxAnswerLen
  const startLogits = [1, 0, 0, 0, 6.2, 2.1, -1.0, 0];
  const endLogits = [1, 0, 0, 0, 1.0, 2.0, 5.8, 0];
  const sP = softmaxOverIndices(startLogits, [4, 5, 6]);
  const eP = softmaxOverIndices(endLogits, [4, 5, 6]);
  const fullCands = decodeCandidateSpans({
    startLogits,
    endLogits,
    startProbs: sP,
    endProbs: eP,
    ctxStart: 4,
    ctxEnd: 6,
    topK: 5,
    maxAnswerLen: 5,
  });
  assert.equal(fullCands[0].i, 4);
  assert.equal(fullCands[0].j, 6);
  assert.equal(fullCands[0].tokenLen, 3);

  const shortCands = decodeCandidateSpans({
    startLogits,
    endLogits,
    startProbs: sP,
    endProbs: eP,
    ctxStart: 4,
    ctxEnd: 6,
    topK: 5,
    maxAnswerLen: 2,
  });
  assert.ok(shortCands.every((c) => c.tokenLen <= 2));

  // Cased WordPiece span & sequence casing summary
  const casedTokens = [
    "[CLS]",
    "What",
    "does",
    "NASA",
    "?",
    "[SEP]",
    "NASA",
    "enforces",
    "GDP",
    "##R",
    "on",
    "iPhone",
    "[SEP]",
  ];
  const wpSummary = summarizeWordPieceSpan(casedTokens, 8, 9);
  assert.equal(wpSummary.tokenCount, 2);
  assert.equal(wpSummary.subwordCount, 1);
  assert.equal(wpSummary.uppercaseTokens, 1);

  const seqCasing = summarizeTokenCasing(casedTokens);
  assert.equal(seqCasing.allUpper, 4); // NASA, NASA, GDP, ##R
  assert.equal(seqCasing.titleOrMixed, 2); // What, iPhone
  assert.equal(seqCasing.subwords, 1); // ##R

  // Case-fidelity delta (caps-degraded vs cased-advantage)
  const delta = analyzeCaseFidelity(
    { answers: [{ answer: "GDPR and HIPAA", score: 0.84, logitSum: 12.1 }], tokenCount: 26 },
    { answers: [{ answer: "gdpr and hipaa", score: 0.90, logitSum: 12.4 }], tokenCount: 33 },
    { answers: [{ answer: "NASA ENFORCES...", score: 0.12, logitSum: 4.0 }], tokenCount: 31 },
  );
  assert.equal(delta.tokenDeltaLower, 7);
  assert.equal(delta.answerCasePreserved, true);
  assert.equal(delta.verdict, "caps-degraded");

  // Null-logit calibration & margins
  const margins = computeSquadV1Margins(
    [
      { score: 0.91, logitSum: 12.0 },
      { score: 0.06, logitSum: 8.5 },
    ],
    -1.2,
    -0.8,
  );
  assert.equal(margins.logitMargin, 3.5);
  assert.equal(margins.clsLogitSum, -2.0);
  assert.equal(margins.spanMinusClsLogit, 14.0);
  assert.equal(margins.nullRiskBand, "confident");

  // Case-sensitive + whitespace-collapsed span locator
  const ctx = "NASA enforces GDPR at McDonald Labs with 99.95% SLA.";
  const loc = locateSpanInContext(ctx, "99 . 95 %");
  assert.equal(loc.located, true);
  assert.equal(loc.answer, "99.95%");
  const segs = segmentContextBySpan(ctx, loc.start, loc.end);
  assert.equal(segs[1].highlighted, true);
  assert.equal(segs[1].text, "99.95%");
});

test("squad-cased-core 384/512 sliding-window chunking, RFC 4180 CSV, OWASP exports, and Stage 2 NLI alignment", () => {
  // Token-level 384 / doc_stride=128 chunker
  const fakeTokens = Array.from({ length: 800 }, (_, i) => `t${i}`);
  const tokWins = splitTokenWindows(fakeTokens, { maxWindowTokens: 384, docStride: 128 });
  assert.equal(tokWins.length, 3);
  assert.equal(tokWins[0].tokenStart, 0);
  assert.equal(tokWins[0].tokenEnd, 384);
  assert.equal(tokWins[1].tokenStart, 256);
  assert.equal(tokWins[1].tokenEnd, 640);
  assert.equal(tokWins[2].tokenStart, 512);
  assert.equal(tokWins[2].tokenEnd, 800);

  // Char-level haystack windowing & global merge
  const longText = WILD_PROBES.find((p) => p.id === "long-window-haystack").context;
  const windows = splitContextWindows(longText, { maxChars: 1300, strideChars: 350 });
  assert.ok(windows.length >= 4);
  for (const w of windows) {
    assert.ok(longText.includes(w.text));
  }
  const tailToken = "Vault-Zurich-99";
  const lastWin = windows[windows.length - 1];
  const localPos = lastWin.text.indexOf(tailToken);
  assert.ok(localPos >= 0);
  const merged = mergeWindowAnswers(
    windows.map((w, idx) =>
      idx === windows.length - 1
        ? {
          windowIndex: idx,
          windowStart: w.start,
          answers: [{
            answer: tailToken,
            score: 0.97,
            logitSum: 14.2,
            start: localPos,
            end: localPos + tailToken.length,
            located: true,
          }],
          nanCount: 0,
        }
        : {
          windowIndex: idx,
          windowStart: w.start,
          answers: [{
            answer: "shard",
            score: 0.04,
            logitSum: 2.1,
            start: 0,
            end: 5,
            located: true,
          }],
          nanCount: 0,
        }
    ),
  );
  assert.equal(merged.answer, tailToken);
  assert.equal(longText.slice(merged.start, merged.end), tailToken);

  // Ragged RFC 4180 CSV auto-selecting richest context column
  const raggedCsv = "id,tag,notes\n" +
    '1,"inv"\n' +
    '2,"sla","NASA enforces GDPR Article 32 across McDonald Labs.","extra"\n';
  const rows = parseRfc4180Csv(raggedCsv);
  const sel = autoSelectContextColumn(rows);
  assert.equal(sel.hasHeader, true);
  assert.equal(sel.colIndex, 2);

  const parsedCsv = parseUploadedDocumentOrBatch("ragged.csv", raggedCsv);
  assert.equal(parsedCsv.kind, "csv");
  assert.equal(parsedCsv.docs.length, 1);
  assert.ok(parsedCsv.docs[0].text.includes("McDonald Labs"));

  // OWASP formula-safe CSV w/ explicit 0-row headers
  assert.equal(escapeCsvCell("=SUM(A1:A2)"), "'=SUM(A1:A2)");
  assert.equal(escapeCsvCell(" +cmd"), "' +cmd");
  assert.equal(escapeCsvCell("-2+3"), "'-2+3");
  assert.equal(escapeCsvCell("@evil"), "'@evil");
  const zeroRowCsv = formatExportCsv([], ["doc_id", "field", "extracted_answer"]);
  assert.equal(zeroRowCsv, "doc_id,field,extracted_answer\r\n");

  const populatedCsv = formatExportCsv(
    [{ doc_id: "1", field: "=Injected", extracted_answer: 'Hello, "world"' }],
    ["doc_id", "field", "extracted_answer"],
  );
  assert.ok(populatedCsv.includes("'=Injected"));
  assert.ok(populatedCsv.includes('"Hello, ""world"""'));

  // Markdown + JSON exports
  const md = formatExtractionMarkdown({
    documentTitle: "GDPR Policy",
    rows: [{
      label: "Controller",
      question: "Who?",
      answer: "Helios Health AG",
      score: 0.95,
      logitMargin: 4.1,
      start: 10,
      end: 26,
      located: true,
    }],
    summary: { meanMs: 65.2, nanCount: 0 },
  });
  assert.ok(md.includes("distilbert/distilbert-base-cased-distilled-squad"));
  assert.ok(md.includes("| Controller | Who? | Helios Health AG | 95.00% | 4.10 | [10..26] |"));

  const json = JSON.parse(formatExportJson({ question: "Who?" }));
  assert.equal(json.upstreamModel, "distilbert/distilbert-base-cased-distilled-squad");
  assert.equal(json.loadedModel, "Xenova/distilbert-base-cased-distilled-squad");
  assert.equal(json.doLowerCase, false);
  assert.equal(json.vocabSize, 28996);

  // Stage 2 NLI verification alignment helpers
  const idxMap = resolveNliClassIndices(["contradiction", "neutral", "entailment"]);
  assert.deepEqual(idxMap, { contradictionIdx: 0, neutralIdx: 1, entailmentIdx: 2 });

  const claim = buildNliVerificationClaim({
    question: "Where did production traffic deploy?",
    answer: "Tokyo",
    context: "Production traffic was explicitly prohibited from deploying to Tokyo.",
  });
  assert.equal(claim.labels.length, 3);
  const auditContra = evaluateNliGroundedness(
    {
      answers: [{ answer: "Tokyo", score: 0.92 }],
      topScore: 0.92,
      logitMargin: 4.5,
      bestSpanLogitSum: 10,
      clsLogitSum: -2,
    },
    {
      classNames: ["contradiction", "neutral", "entailment"],
      scored: [
        { label: claim.contradictLabel, score: 0.88 },
        { label: claim.supportLabel, score: 0.08 },
        { label: claim.unanswerableLabel, score: 0.04 },
      ],
      nli: [
        { label: claim.supportLabel, probs: [0.82, 0.10, 0.08] },
        { label: claim.contradictLabel, probs: [0.04, 0.08, 0.88] },
        { label: claim.unanswerableLabel, probs: [0.50, 0.40, 0.10] },
      ],
    },
    claim,
  );
  assert.equal(auditContra.verdict, "CONTRADICTED (NEGATION TRAP)");
  assert.equal(auditContra.verdictTone, "bad");
  assert.equal(auditContra.nanCount, 0);

  const auditOk = evaluateNliGroundedness(
    {
      answers: [{ answer: "GDPR and HIPAA", score: 0.84 }],
      topScore: 0.84,
      logitMargin: 3.1,
      bestSpanLogitSum: 11,
      clsLogitSum: -3,
    },
    {
      classNames: ["contradiction", "neutral", "entailment"],
      scored: [
        { label: claim.supportLabel, score: 0.91 },
        { label: claim.contradictLabel, score: 0.04 },
        { label: claim.unanswerableLabel, score: 0.05 },
      ],
      nli: [
        { label: claim.supportLabel, probs: [0.02, 0.07, 0.91] },
        { label: claim.contradictLabel, probs: [0.85, 0.11, 0.04] },
        { label: claim.unanswerableLabel, probs: [0.80, 0.15, 0.05] },
      ],
    },
    {
      ...claim,
      relevanceResult: {
        scored: [
          { label: claim.validAnswerLabel, score: 0.91 },
          { label: claim.unrelatedLabel, score: 0.09 },
        ],
      },
    },
  );
  assert.equal(auditOk.verdict, "GROUNDED");
  assert.equal(auditOk.verdictTone, "good");

  const auditUnans = evaluateNliGroundedness(
    {
      answers: [{ answer: "solar microgrid", score: 0.19 }],
      topScore: 0.19,
      logitMargin: 0.4,
      bestSpanLogitSum: 3,
      clsLogitSum: -2,
    },
    {
      classNames: ["contradiction", "neutral", "entailment"],
      scored: [
        { label: claim.supportLabel, score: 0.82 },
        { label: claim.contradictLabel, score: 0.17 },
        { label: claim.unanswerableLabel, score: 0.01 },
      ],
      nli: [
        { label: claim.supportLabel, probs: [0.05, 0.13, 0.82] },
        { label: claim.contradictLabel, probs: [0.70, 0.13, 0.17] },
        { label: claim.unanswerableLabel, probs: [0.85, 0.14, 0.01] },
      ],
    },
    {
      ...claim,
      relevanceResult: {
        scored: [
          { label: claim.unrelatedLabel, score: 0.52 },
          { label: claim.validAnswerLabel, score: 0.48 },
        ],
      },
    },
  );
  assert.equal(auditUnans.verdict, "UNVERIFIED / SQuAD v1.1 FORCED SPAN");
  assert.equal(auditUnans.verdictTone, "warn");
});

test("DistilBertCasedQaEngine & ZeroShotNliStage2Client enforce coalesced load, strict FIFO queue, fatal teardown, and err.isDisposed", async () => {
  const qaWorkers = [];
  const qa = new DistilBertCasedQaEngine({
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
  const a2 = qa.probeCasedVsLower({ question: "Q2", context: "C2" });
  assert.equal(qaWorkers[0].sent.length, 2);
  const id1 = qaWorkers[0].sent[1].id;
  qaWorkers[0].emit("message", { type: "result", id: id1, topScore: 0.98, answers: [] });
  await a1;
  assert.equal(qaWorkers[0].sent.length, 3);
  assert.equal(qaWorkers[0].sent[2].type, "probeCasedVsLower");

  qa.dispose("user clicked release");
  assert.equal(qaWorkers[0].sent[3].type, "dispose");
  assert.equal(qaWorkers[0].terminated, true);
  await assert.rejects(a2, (err) => err?.isDisposed === true);

  // Fatal worker error tears down so Retry can reload cleanly
  const l3 = qa.load();
  assert.equal(qaWorkers.length, 2);
  qaWorkers[1].emit("message", { type: "ready", device: "wasm" });
  await l3;
  const failRun = qa.answer({ question: "Q3", context: "C3" });
  qaWorkers[1].emit("error", { message: "WASM OOM" });
  await assert.rejects(failRun, /WASM OOM/);
  assert.equal(qa.ready, false);
  assert.equal(qa.worker, null);

  // Stage 2 ZeroShotNliStage2Client FIFO + terminate-only dispose check
  const s2Workers = [];
  const s2 = new ZeroShotNliStage2Client({
    workerFactory: (url) => {
      const w = new MockWorker(url);
      s2Workers.push(w);
      return w;
    },
  });
  const s2Load = s2.load();
  s2Workers[0].emit("message", { type: "ready", device: "wasm" });
  await s2Load;
  const c1 = s2.classify("Premise", ["supported", "contradicted"]);
  const c2 = s2.classify("Premise 2", ["supported", "contradicted"]);
  assert.equal(s2Workers[0].sent.length, 2);
  assert.equal(s2Workers[0].sent[1].type, "run");
  s2.dispose("release stage 2");
  assert.equal(s2Workers[0].terminated, true);
  assert.equal(s2Workers[0].sent.length, 2); // No dispose message sent to zero-shot-text/worker.js
  await assert.rejects(c1, (err) => err?.isDisposed === true);
  await assert.rejects(c2, (err) => err?.isDisposed === true);
});

test("presets, static invariants, Show-the-code bounds, NON_LITERAL_STAGE_PATTERNS, zero .innerHTML, zero raw hex, worker lifecycle, and schemas", () => {
  assert.equal(OVERVIEW_PRESETS.length, 5);
  assert.equal(getOverviewPreset("nasa-gdpr").id, "nasa-gdpr");
  assert.ok(BASICS_PROBES.length >= 3);
  assert.ok(PRACTICAL_TEMPLATES.every((t) => t.questions.length === 5));
  assert.ok(WILD_PROBES.length >= 6);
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
    path.join(MODEL_DIR, "squad-cased-core.mjs"),
    path.join(MODEL_DIR, "squad-cased.js"),
    path.join(MODEL_DIR, "squad-cased.css"),
  ];
  const jsonFiles = [
    path.join(MODEL_DIR, "conformance.json"),
    path.join(MODEL_DIR, "_questions.json"),
  ];

  assert.equal(fs.existsSync(path.join(MODEL_DIR, "acceptance.json")), false);

  // Semver pin audit: zero trailing punctuation after @huggingface/transformers@3.7.5
  const auditTransformersRe = /@huggingface\/transformers@([^/ \t"'<>`]+)/g;
  const auditOrtRe = /onnxruntime-web@([^/ \t"'<>`]+)/g;
  for (const file of [...htmlRoutes, ...codeFiles, ...jsonFiles]) {
    const src = fs.readFileSync(file, "utf8");
    const rel = path.relative(ROOT, file);
    for (const m of src.matchAll(auditTransformersRe)) {
      assert.match(
        m[1],
        /^\d+\.\d+\.\d+$/,
        `Invalid non-semver transformers pin in ${rel}: ${m[0]}`,
      );
    }
    for (const m of src.matchAll(auditOrtRe)) {
      assert.match(m[1], /^\d+\.\d+\.\d+$/, `Invalid non-semver ORT pin in ${rel}: ${m[0]}`);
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
  const disposeIncMatches = workerSrc.match(/disposeEpoch\s*\+=\s*1/g) || [];
  assert.equal(
    disposeIncMatches.length,
    1,
    "worker.js must increment disposeEpoch += 1 in exactly one place",
  );

  for (const file of htmlRoutes) {
    const html = fs.readFileSync(file, "utf8");
    const rel = path.relative(ROOT, file);
    assert.ok(html.includes("<main>"), `${rel} missing <main>`);
    assert.ok(html.includes('class="crumbs"'), `${rel} missing .crumbs nav`);
    assert.ok(html.includes('class="ladder-nav"'), `${rel} missing .ladder-nav`);
    assert.ok(html.includes("createModelLoader"), `${rel} missing createModelLoader`);
    assert.ok(
      html.includes("Xenova/distilbert-base-cased-distilled-squad"),
      `${rel} missing literal ONNX repo ID`,
    );
    assert.ok(
      html.includes("Apache-2.0"),
      `${rel} missing Apache-2.0 license disclosure`,
    );
    assert.match(
      html,
      /function\s+clearInputError\s*\(/,
      `${rel} missing clearInputError() helper`,
    );
    assert.ok(
      (html.match(/clearInputError\s*\(/g) || []).length >= 3,
      `${rel} must wire clearInputError() across input/preset/chip/upload handlers`,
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

  // Multi-model Workflow Model Pack Bar & stage-card structure
  const mmHtml = fs.readFileSync(path.join(MODEL_DIR, "multi-model", "index.html"), "utf8");
  assert.ok(
    mmHtml.includes("<div data-model-pack></div>"),
    "multi-model missing <div data-model-pack></div>",
  );
  assert.ok(
    mmHtml.indexOf("<div data-model-pack></div>") < mmHtml.indexOf('class="stage-cards"'),
    "multi-model Pack Bar must appear ABOVE .stage-cards",
  );
  assert.ok(
    mmHtml.includes("Xenova/nli-deberta-v3-xsmall"),
    "multi-model missing literal Stage 2 repo ID",
  );
  assert.ok(
    mmHtml.includes("../zero-shot-text/worker.js") ||
      fs.readFileSync(path.join(MODEL_DIR, "squad-cased.js"), "utf8").includes(
        "../zero-shot-text/worker.js",
      ),
    "multi-model must reuse ../zero-shot-text/worker.js",
  );
  assert.ok(mmHtml.includes("group: false"), "multi-model loaders must set group: false");
  assert.ok(
    mmHtml.includes('label: "Stage 1:'),
    "multi-model missing explicit label on Stage 1 loader",
  );
  assert.ok(
    mmHtml.includes('label: "Stage 2:'),
    "multi-model missing explicit label on Stage 2 loader",
  );
  assert.ok(
    mmHtml.includes("s1ReleasedAt") && mmHtml.includes("s2ReleasedAt"),
    "multi-model missing release timestamps",
  );
  assert.ok(
    mmHtml.includes("getSnapshot"),
    "multi-model missing sibling getSnapshot() copy branching",
  );
  assert.ok(
    mmHtml.includes("resolveNliClassIndices"),
    "multi-model must resolve NLI class indices dynamically via resolveNliClassIndices(nliRes?.classNames)",
  );
  assert.ok(
    mmHtml.includes("probs[contradictionIdx]") &&
      mmHtml.includes("probs[neutralIdx]") &&
      mmHtml.includes("probs[entailmentIdx]"),
    "multi-model paintNliCards must read probs via contradictionIdx/neutralIdx/entailmentIdx",
  );
  assert.doesNotMatch(
    mmHtml,
    /probs\[[012]\]/,
    "multi-model must not hardcode probs[0]/probs[1]/probs[2]",
  );

  // Exact STAGE_PATTERNS extraction check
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
    ["Xenova/distilbert-base-cased-distilled-squad", "Xenova/nli-deberta-v3-xsmall"],
  );

  // Schema-valid conformance.json & _questions.json
  const suite = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(suite), []);
  assert.equal(suite.suiteHash, computeSuiteHash(suite.assertions));

  const critique = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "_questions.json"), "utf8"));
  assert.deepEqual(validateCritique(critique), []);
  assert.ok(critique.guidanceConsulted.length >= 3);
  for (const fg of critique.followUpGoals || []) {
    assert.ok(
      ["additive-demo", "targeted-fix"].includes(fg.kind),
      `Unexpected followUpGoal kind: ${fg.kind}`,
    );
  }
});
