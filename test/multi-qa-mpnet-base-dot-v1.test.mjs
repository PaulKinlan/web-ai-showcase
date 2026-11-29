// Unit, lifecycle, OWASP export, QA coverage, Stage-2 parity, and static-contract tests
// for models/multi-qa-mpnet-base-dot-v1/. Browser-free, network-free.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  analyzeTokenBudget,
  BOS_TOKEN_ID,
  buildTruncationProbeDoc,
  COMBINED_PIPELINE_MB,
  compareDotAndCosine,
  computeRankShifts,
  CONFIG_BYTES,
  cosineSimilarity,
  cosineSimilarityMatrix,
  countNonFinite,
  dot,
  DOT_NORM_PROBE_PRESETS,
  dotProductMatrix,
  EMBEDDING_DIM,
  EOS_TOKEN_ID,
  escapeCsvCell,
  escapeMdCell,
  evaluateQaCoverage,
  evaluateStressProbe,
  fitPca2D,
  formatExportCsv,
  formatExportJson,
  formatExportMarkdown,
  HIDDEN_SIZE,
  INTERMEDIATE_SIZE,
  l2Norm,
  l2Normalize,
  LICENSE,
  LOADED_MODEL,
  MAX_POSITION_EMBEDDINGS,
  MAX_SEQ_LENGTH,
  MULTIMODEL_PRESETS,
  NORMALIZE,
  normDiagnostics,
  NUM_HEADS,
  NUM_LAYERS,
  ONNX_BYTES,
  ONNX_FILE,
  OVERVIEW_PRESETS,
  PAD_TOKEN_ID,
  PARAM_COUNT_M,
  parseRfc4180Csv,
  parseUploadedItems,
  PIPELINE_TASK,
  POOLING,
  POOLING_ABLATION_PRESETS,
  PRACTICAL_PRESETS,
  projectPca2D,
  rankAgainstQuery,
  STAGE2_MODEL,
  STAGE2_SIZE_MB,
  summarizeMpnetTokens,
  TASK,
  TOKENIZER_BYTES,
  TOKENIZER_CONFIG_BYTES,
  TOTAL_DOWNLOAD_BYTES,
  UPSTREAM_MODEL,
  VOCAB_SIZE,
  WASM_DTYPE,
  WASM_SIZE_MB,
  WILD_STRESS_PROBES,
} from "../models/multi-qa-mpnet-base-dot-v1/multi-qa-mpnet-core.mjs";
import {
  MarcoStage2Client,
  MultiQaMpnetClient,
} from "../models/multi-qa-mpnet-base-dot-v1/multi-qa-mpnet.js";
import { computeSuiteHash, validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");
const MODEL_DIR = path.join(ROOT, "models/multi-qa-mpnet-base-dot-v1");
const ROUTES = [
  "index.html",
  "basics/index.html",
  "practical/index.html",
  "wild/index.html",
  "multi-model/index.html",
];
const ALL_CODE = [
  ...ROUTES,
  "multi-qa-mpnet-core.mjs",
  "multi-qa-mpnet.js",
  "worker.js",
  "multi-qa-mpnet.css",
];
const read = (rel) => fs.readFileSync(path.join(MODEL_DIR, rel), "utf8");
const close = (a, b, eps = 1e-9) => Math.abs(a - b) < eps;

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

function unit(v) {
  return Array.from(l2Normalize(v).vector);
}

test("metadata & byte sizes match verified Xenova/multi-qa-mpnet-base-dot-v1 blobs", () => {
  assert.equal(UPSTREAM_MODEL, "sentence-transformers/multi-qa-mpnet-base-dot-v1");
  assert.equal(LOADED_MODEL, "Xenova/multi-qa-mpnet-base-dot-v1");
  assert.equal(ONNX_FILE, "onnx/model_quantized.onnx");
  assert.equal(TASK, "sentence-similarity");
  assert.equal(PIPELINE_TASK, "feature-extraction");
  assert.equal(LICENSE, "apache-2.0");
  assert.equal(NUM_LAYERS, 12);
  assert.equal(NUM_HEADS, 12);
  assert.equal(HIDDEN_SIZE, 768);
  assert.equal(INTERMEDIATE_SIZE, 3072);
  assert.equal(EMBEDDING_DIM, 768);
  assert.equal(VOCAB_SIZE, 30527);
  assert.equal(BOS_TOKEN_ID, 0);
  assert.equal(PAD_TOKEN_ID, 1);
  assert.equal(EOS_TOKEN_ID, 2);
  assert.equal(MAX_POSITION_EMBEDDINGS, 514);
  assert.equal(MAX_SEQ_LENGTH, 512);
  assert.equal(PARAM_COUNT_M, 109.5);
  assert.equal(POOLING, "cls");
  assert.equal(NORMALIZE, false);
  assert.equal(WASM_DTYPE, "q8");
  assert.equal(ONNX_BYTES, 110_086_121);
  assert.equal(TOKENIZER_BYTES, 710_944);
  assert.equal(CONFIG_BYTES, 600);
  assert.equal(TOKENIZER_CONFIG_BYTES, 357);
  assert.equal(
    TOTAL_DOWNLOAD_BYTES,
    ONNX_BYTES + TOKENIZER_BYTES + CONFIG_BYTES + TOKENIZER_CONFIG_BYTES,
  );
  assert.ok(close(WASM_SIZE_MB, 110.80, 0.01));
  assert.equal(STAGE2_MODEL, "Xenova/ms-marco-MiniLM-L-12-v2");
  assert.ok(close(COMBINED_PIPELINE_MB, WASM_SIZE_MB + STAGE2_SIZE_MB, 0.01));
});

test("dot-product math, cosine comparison, PCA, and MPNet token telemetry", () => {
  assert.ok(close(l2Norm([3, 4]), 5));
  assert.equal(countNonFinite([1, NaN, Infinity, -Infinity, 0]), 3);

  const rawA = [3, 4, 0, 0];
  const rawB = [6, 0, 0, 0];
  const cmp = compareDotAndCosine(rawA, rawB);
  assert.ok(close(cmp.dot, 18));
  assert.ok(close(cmp.cos, 0.6));
  assert.equal(cmp.isUnitNormalized, false);

  const unitEq = compareDotAndCosine(unit(rawA), unit(rawB));
  assert.equal(unitEq.isUnitNormalized, true);
  assert.ok(unitEq.absDiff < 1e-12);

  // Un-normalized dot product preserves norm ranking when cosine ties
  const q = [2, 0, 0];
  const highNorm = [4, 3, 0]; // cos = 0.8, dot = 8
  const lowNorm = [1, 0, 0]; // cos = 1.0, dot = 2
  const rankedDot = rankAgainstQuery(q, [lowNorm, highNorm], null, { metric: "dot" });
  assert.deepEqual(rankedDot.map((r) => r.index), [1, 0]);
  const rankedCos = rankAgainstQuery(q, [lowNorm, highNorm], null, { metric: "cosine" });
  assert.deepEqual(rankedCos.map((r) => r.index), [0, 1]);

  const dMat = dotProductMatrix([rawA, rawB]);
  assert.ok(close(dMat[0][0], 25));
  assert.ok(close(dMat[0][1], 18));
  const cMat = cosineSimilarityMatrix([rawA, rawB]);
  assert.ok(close(cMat[0][0], 1));
  assert.ok(close(cMat[0][1], 0.6));

  const diag = normDiagnostics([rawA, rawB]);
  assert.equal(diag.unit, false);
  assert.ok(close(diag.min, 5));
  assert.ok(close(diag.max, 6));

  const pca = fitPca2D([
    unit([1, 0, 0, 0]),
    unit([0.9, 0.1, 0, 0]),
    unit([0, 1, 0, 0]),
    unit([0, 0.9, 0.1, 0]),
  ]);
  assert.ok(pca.explained > 0.5 && pca.explained <= 1 + 1e-9);
  const proj = projectPca2D(unit([0, 1, 0, 0]), pca);
  assert.ok(close(proj.x, pca.points[2].x, 1e-6));
  assert.ok(close(proj.y, pca.points[2].y, 1e-6));

  const budget = analyzeTokenBudget([24, 320, 520]);
  assert.equal(budget.overLimitCount, 1);
  assert.equal(budget.maxTokens, 520);

  const mpTok = summarizeMpnetTokens([
    { t: "<s>" },
    { t: "token" },
    { t: "##ization" },
    { t: "[UNK]" },
    { t: "</s>" },
  ]);
  assert.deepEqual(mpTok, { total: 5, special: 2, content: 3, continuations: 1, unk: 1 });
  assert.ok(buildTruncationProbeDoc(3).includes("CRITICAL RESOLUTION"));
});

test("QA coverage evaluation, RFC 4180 CSV / JSON / MD upload, and OWASP exports", () => {
  const answers = [
    { id: "KB-1", title: "Idempotency", text: "Use Idempotency-Key headers." },
    { id: "KB-2", title: "TLS", text: "Enable TLS 1.3." },
  ];
  const answerVecs = [
    [5, 0, 0],
    [0, 5, 0],
  ];
  const questions = [
    { id: "Q1", title: "Retry charge", text: "How to prevent duplicate charge?" },
    { id: "Q2", title: "Unrelated", text: "What is VAT PDF URL?" },
  ];
  const queryVecs = [
    [4, 0, 0], // dot 20 >= 16
    [0, 0, 4], // dot 0 < 16
  ];
  const cov = evaluateQaCoverage(questions, queryVecs, answers, answerVecs, {
    minDotScore: 16.0,
    topK: 2,
  });
  assert.equal(cov.coveredCount, 1);
  assert.equal(cov.gapCount, 1);
  assert.equal(cov.rows[0].covered, true);
  assert.equal(cov.rows[0].bestAnswerId, "KB-1");
  assert.equal(cov.rows[1].covered, false);

  const csvRows = parseRfc4180Csv('id,title,text\n1,"Line ""quoted""\nhere",First item\n2,Second');
  assert.equal(csvRows.length, 3);
  assert.equal(csvRows[1][1], 'Line "quoted"\nhere');
  assert.equal(csvRows[2].length, 2);

  const parsedCsv = parseUploadedItems(
    'id,title,answer\nA1,Auth,"Use FIDO2 passkeys"\nA2,Bill,"Download VAT PDF"',
    "kb.csv",
  );
  assert.equal(parsedCsv.length, 2);
  assert.equal(parsedCsv[0].id, "A1");

  const parsedJson = parseUploadedItems(
    '["First answer", {"id":"J2","answer":"Second answer"}]',
    "kb.json",
  );
  assert.equal(parsedJson.length, 2);

  const parsedMd = parseUploadedItems("# Auth\nUse PKCE\n\n# Billing\nInvoice PDF", "kb.md");
  assert.equal(parsedMd.length, 2);

  assert.equal(escapeCsvCell("=cmd()"), "'=cmd()");
  assert.equal(escapeCsvCell("+1+2"), "'+1+2");
  assert.equal(escapeCsvCell("-10"), "'-10");
  assert.equal(escapeCsvCell("@SUM(A1)"), "'@SUM(A1)");
  assert.equal(escapeMdCell("=evil|cell"), "'=evil\\|cell");

  const csvOut = formatExportCsv([{ id: "1", note: "=1+1" }], ["id", "note"]);
  assert.ok(csvOut.includes("'=1+1"));
  const mdOut = formatExportMarkdown({
    title: "Report",
    summaryLines: ["Items: 1"],
    columns: ["id", "note"],
    rows: [{ id: "1", note: "+2|3" }],
  });
  assert.ok(mdOut.includes("'+2\\|3"));
  assert.ok(formatExportJson({ ok: true }).endsWith("\n"));
});

test("presets, 6 Wild stress probes, and Stage 2 cross-encoder rank-shift parity", () => {
  assert.ok(OVERVIEW_PRESETS.length >= 4);
  assert.ok(POOLING_ABLATION_PRESETS.length >= 3);
  assert.ok(DOT_NORM_PROBE_PRESETS.length >= 2);
  assert.ok(PRACTICAL_PRESETS.length >= 3);
  assert.equal(WILD_STRESS_PROBES.length, 6);
  assert.ok(MULTIMODEL_PRESETS.length >= 3);

  const probeEval = evaluateStressProbe(
    WILD_STRESS_PROBES[4],
    [[4, 0, 0], [4, 0, 0], [2.4, 3.2, 0]],
    [12, 12, 12],
  );
  assert.ok(close(probeEval.cosA, 1));
  assert.ok(probeEval.finding.includes("1.0000"));

  const shortlist = [
    { item: { id: "D1", title: "One", relevant: false }, score: 22.4, cos: 0.72, norm: 5.1 },
    { item: { id: "D2", title: "Two", relevant: true }, score: 20.1, cos: 0.74, norm: 4.8 },
    { item: { id: "D3", title: "Three", relevant: false }, score: 15.0, cos: 0.55, norm: 4.9 },
  ];
  const stage2 = [
    { idx: 1, logit: 4.5, prob: 0.98, lexical: 0.5 },
    { idx: 0, logit: -2.0, prob: 0.12, lexical: 0.6 },
    { idx: 2, logit: -5.0, prob: 0.01, lexical: 0.1 },
  ];
  const shifts = computeRankShifts(shortlist, stage2);
  assert.equal(shifts.top1Changed, true);
  assert.equal(shifts.rows[0].id, "D2");
  assert.equal(shifts.rows[0].rankDelta, 1);
  assert.equal(shifts.maxPromotion, 1);
  assert.equal(shifts.maxDemotion, 1);
  assert.ok(shifts.spearman < 1);
});

class MockWorker {
  constructor() {
    this.listeners = new Map();
    this.posted = [];
    this.terminated = false;
  }
  addEventListener(type, fn) {
    if (!this.listeners.has(type)) this.listeners.set(type, []);
    this.listeners.get(type).push(fn);
  }
  emit(type, ev) {
    for (const fn of this.listeners.get(type) || []) fn(ev);
  }
  postMessage(msg) {
    this.posted.push(msg);
  }
  terminate() {
    this.terminated = true;
  }
}

test("MultiQaMpnetClient & MarcoStage2Client FIFO serialization, dispose isDisposed, and crash retry", async () => {
  const workers = [];
  const client = new MultiQaMpnetClient({
    workerFactory: () => {
      const w = new MockWorker();
      workers.push(w);
      return w;
    },
  });

  const l1 = client.load();
  const l2 = client.load();
  assert.equal(workers.length, 1);
  assert.equal(workers[0].posted.filter((m) => m.type === "load").length, 1);
  workers[0].emit("message", {
    data: { type: "ready", device: "wasm", dtype: "q8", sizeMB: 110.80 },
  });
  await Promise.all([l1, l2]);

  const p1 = client.embed(["first"]);
  const p2 = client.embed(["second"]);
  assert.equal(
    workers[0].posted.filter((m) => m.type === "embed").length,
    1,
    "strict FIFO: <= 1 in flight",
  );
  workers[0].emit("message", {
    data: { type: "result", id: 1, embeddings: [[3, 4]], nanCount: 0, ms: 5 },
  });
  await p1;
  assert.equal(
    workers[0].posted.filter((m) => m.type === "embed").length,
    2,
    "second queued op dispatches after first settles",
  );
  workers[0].emit("message", {
    data: { type: "result", id: 2, embeddings: [[0, 5]], nanCount: 0, ms: 4 },
  });
  await p2;

  const p3 = client.embed(["inflight"]);
  client.dispose("Released");
  await assert.rejects(p3, (err) => err.isDisposed === true);
  assert.equal(workers[0].terminated, true);
  assert.ok(workers[0].posted.some((m) => m.type === "dispose"));

  // Crash during load spawns a fresh worker on retry
  const lFail = client.load();
  assert.equal(workers.length, 2);
  workers[1].emit("error", { message: "boom" });
  await assert.rejects(lFail, /boom/);
  const lRecover = client.load();
  assert.equal(workers.length, 3);
  workers[2].emit("message", { data: { type: "ready", device: "wasm" } });
  await lRecover;
  client.dispose("done");

  const s2Workers = [];
  const s2 = new MarcoStage2Client({
    workerFactory: () => {
      const w = new MockWorker();
      s2Workers.push(w);
      return w;
    },
  });
  const s2Load = s2.load();
  s2Workers[0].emit("message", {
    data: { type: "ready", device: "wasm", dtype: "q8", sizeMB: 34.20 },
  });
  await s2Load;
  const s2Job = s2.rerank("query", ["passage"]);
  s2Workers[0].emit("message", {
    data: {
      type: "result",
      id: 1,
      results: [{ idx: 0, logit: 1.5, prob: 0.81 }],
      nanCount: 0,
      ms: 9,
    },
  });
  const s2Res = await s2Job;
  assert.equal(s2Res.results[0].logit, 1.5);
  s2.dispose("done");
});

test("static contract: literal model IDs, worker epochs, design tokens, no innerHTML, no acceptance.json", () => {
  assert.equal(
    fs.existsSync(path.join(MODEL_DIR, "acceptance.json")),
    false,
    "acceptance.json must not exist",
  );

  const workerSrc = read("worker.js");
  assert.match(workerSrc, /from\s+["']\.\.\/\.\.\/lib\/webai\.js["']/);
  assert.doesNotMatch(workerSrc, /@huggingface\/transformers@/);
  assert.match(
    workerSrc,
    /pipeline\(\s*["']feature-extraction["']\s*,\s*["']Xenova\/multi-qa-mpnet-base-dot-v1["']/,
  );
  assert.equal(
    (workerSrc.match(/disposeEpoch\s*\+=\s*1|disposeEpoch\+\+/g) || []).length,
    1,
    "single disposeEpoch += 1",
  );
  assert.match(workerSrc, /const\s+reqDispose\s*=\s*disposeEpoch/);
  assert.match(workerSrc, /err\?\.cancelledByEpoch\s*\|\|\s*err\?\.isDisposed/);
  assert.match(workerSrc, /dispose\?\.\(\)/);

  for (const rel of ALL_CODE) {
    const src = read(rel);
    assert.doesNotMatch(src, /\.innerHTML\b/, `${rel}: innerHTML is forbidden`);
    assert.doesNotMatch(src, /--(?:ok|err)\b/, `${rel}: use --good/--bad tokens, not --ok/--err`);
    if (rel !== "multi-qa-mpnet.css" && !rel.endsWith(".html")) {
      assert.doesNotMatch(src, /#[0-9a-fA-F]{3,8}\b/, `${rel}: no raw hex color literals`);
    }
    if (rel === "multi-qa-mpnet.css") {
      assert.doesNotMatch(
        src,
        /#[0-9a-fA-F]{3,8}\b/,
        "multi-qa-mpnet.css: no raw hex color literals",
      );
    }
  }

  for (const rel of ROUTES) {
    const html = read(rel);
    assert.match(html, /createModelLoader/, `${rel}: must use createModelLoader`);
    assert.match(html, /clearInputError/, `${rel}: must wire clearInputError`);
    assert.match(
      html,
      /addEventListener\(\s*["']input["']\s*,\s*clearInputError/,
      `${rel}: input listener for clearInputError`,
    );

    const scan = blankStringsAndComments(blankNonScript(html));
    for (const re of NON_LITERAL_STAGE_PATTERNS) {
      re.lastIndex = 0;
      assert.equal(re.test(scan), false, `${rel}: matched NON_LITERAL_STAGE_PATTERNS`);
    }

    const matches = [
      ...html.matchAll(
        /<details\s+class="show-code"\s+data-src="([^"]+)"\s+data-lines="(\d+)-(\d+)"/g,
      ),
    ];
    assert.ok(matches.length >= 2, `${rel}: at least 2 show-code disclosures`);
    for (const m of matches) {
      const targetPath = path.resolve(path.dirname(path.join(MODEL_DIR, rel)), m[1]);
      assert.ok(fs.existsSync(targetPath), `${rel}: show-code target missing: ${m[1]}`);
      const lines = fs.readFileSync(targetPath, "utf8").split("\n");
      const lineCount = lines.length;
      const start = Number(m[2]);
      const end = Number(m[3]);
      assert.ok(
        start >= 1 && start < end && end <= lineCount,
        `${rel}: invalid data-lines ${start}-${end} (max ${lineCount})`,
      );
      const endLine = lines[end - 1].trim();
      assert.ok(
        endLine === "}" || endLine === "});",
        `${rel}: data-lines ${start}-${end} must end on closing brace (got ${
          JSON.stringify(endLine)
        })`,
      );
    }
  }

  for (const rel of ["index.html", "practical/index.html"]) {
    const html = read(rel);
    assert.match(
      html,
      /onTextPaste:\s*async\s*\(text\)\s*=>\s*\{[\s\S]*?clearInputError\(\);[\s\S]*?else\s+setStatus\(/,
      `${rel}: onTextPaste must clearInputError() and report status when !modelReady`,
    );
  }
  const basicsHtml = read("basics/index.html");
  assert.equal(
    (basicsHtml.match(/clearInputError\(\);/g) || []).length >= 3,
    true,
    "basics: clearInputError() wired across presets and inputs",
  );
  for (
    const rel of ["index.html", "practical/index.html", "wild/index.html", "multi-model/index.html"]
  ) {
    assert.match(
      read(rel),
      /upstreamModel:\s*["']sentence-transformers\/multi-qa-mpnet-base-dot-v1["']/,
      `${rel}: JSON export must include upstreamModel`,
    );
  }

  const mmHtml = read("multi-model/index.html");
  assert.match(mmHtml, /<div\s+data-model-pack><\/div>/);
  assert.match(mmHtml, /class="mq-loaders stage-cards"/);
  assert.match(mmHtml, /createModelPack\(/);
  assert.match(mmHtml, /group:\s*false/);
  assert.match(mmHtml, /s1ReleasedAt\s*=\s*-Infinity/);
  assert.match(mmHtml, /s2ReleasedAt\s*=\s*-Infinity/);
  assert.match(mmHtml, /getSnapshot\?\.\(\)/);
  assert.equal(
    (mmHtml.match(/\.state\s*===\s*["']released["']/g) || []).length,
    2,
    "multi-model: explicit state === 'released' sibling checks on both loaders",
  );
  assert.match(
    mmHtml,
    /\$\("topKSelect"\)\.addEventListener\(\s*["']change["'][\s\S]*?clearInputError\(\);/,
    "multi-model: topKSelect change clears input error",
  );
  assert.match(read("multi-qa-mpnet.js"), /\.\.\/ms-marco-minilm-l12\/worker\.js/);

  const stagesFound = new Set();
  for (const rel of ["worker.js", ...ROUTES]) {
    const src = read(rel);
    for (const re of STAGE_PATTERNS) {
      re.lastIndex = 0;
      let m;
      while ((m = re.exec(src))) stagesFound.add(m[1]);
    }
  }
  assert.ok(stagesFound.has("Xenova/multi-qa-mpnet-base-dot-v1"));
  assert.ok(stagesFound.has("Xenova/ms-marco-MiniLM-L-12-v2"));

  const suite = JSON.parse(read("conformance.json"));
  assert.equal(suite.identity.task, "sentence-similarity");
  assert.equal(suite.suiteHash, computeSuiteHash(suite.assertions));
  assert.deepEqual(validateSuite(suite), []);

  const critique = JSON.parse(read("_questions.json"));
  assert.deepEqual(validateCritique(critique), []);
});
