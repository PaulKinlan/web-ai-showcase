// Unit, MRL 768->128 retention, Kendall tau & Spearman rho, MRR@5 & nDCG@5,
// scalar quantization & storage estimation, 2D PCA, rank-shift, RFC 4180 CSV,
// OWASP formula-escaping, lifecycle/FIFO, NON_LITERAL_STAGE_PATTERNS,
// design-token, Show-the-code, and static-contract tests for models/snowflake-arctic-embed-m-v1-5/.
// Browser-free, network-free.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  ARCHITECTURE,
  BASICS_PRESETS,
  COMBINED_PIPELINE_MB,
  computeMrlRetentionCurve,
  computeMrrAtK,
  computeNdcgAtK,
  computeRankShifts,
  computeRetrievalMargin,
  cosineSimilarity,
  countNonFinite,
  EMBEDDING_DIM,
  escapeCsvCell,
  estimateMrlStorage,
  estimateTokens,
  evaluateBatchQueries,
  fitPca2D,
  formatExportCsv,
  formatExportJson,
  formatQuery,
  HF_PIPELINE_TAG,
  INT4_RANGE_ABS,
  INT8_RANGE_ABS,
  kendallTauBetweenRankings,
  l2Norm,
  l2Normalize,
  LICENSE,
  MAX_CONTEXT_TOKENS,
  MRL_DIM,
  MRL_DIMS,
  MULTIMODEL_PRESETS,
  ONNX_FILE,
  ONNX_REPO,
  OVERVIEW_PRESETS,
  PARAM_COUNT_M,
  parseRfc4180Csv,
  parseUploadedDocuments,
  POOLING,
  PRACTICAL_PRESETS,
  projectPca2D,
  quantizeScalar,
  QUERY_PREFIX,
  rankByQuery,
  RERANKER_DTYPE,
  RERANKER_MODEL,
  RERANKER_SIZE_MB,
  spearmanBetweenRankings,
  summarizeVector,
  TAIL_OVERFLOW_LONG_PASSAGE,
  TASK,
  truncateMrl,
  UPSTREAM_MODEL,
  WASM_BYTES,
  WASM_DTYPE,
  WASM_SIZE_MB,
  WILD_PROBES,
} from "../models/snowflake-arctic-embed-m-v1-5/arctic-m-core.mjs";
import {
  ArcticMEngine,
  computeLabelBoxes,
  MsMarcoL12RerankerClient,
} from "../models/snowflake-arctic-embed-m-v1-5/arctic-m.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");
const MODEL_DIR = path.join(ROOT, "models/snowflake-arctic-embed-m-v1-5");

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

test("vector math, MRL 768->256 truncation, Kendall tau, Spearman rho, and scalar quantization are exact", () => {
  assert.equal(formatQuery("Hello", false), "Hello");
  assert.equal(formatQuery("Hello", true), `${QUERY_PREFIX}Hello`);
  assert.equal(formatQuery(`${QUERY_PREFIX}Hello`, true), `${QUERY_PREFIX}Hello`);

  assert.ok(Math.abs(l2Norm([3, 4]) - 5) < 1e-12);
  const { vector, norm } = l2Normalize([3, 4]);
  assert.ok(Math.abs(norm - 5) < 1e-12);
  assert.ok(Math.abs(vector[0] - 0.6) < 1e-6);
  assert.ok(Math.abs(vector[1] - 0.8) < 1e-6);

  const zero = l2Normalize([0, 0, 0]);
  assert.equal(zero.norm, 0);
  assert.deepEqual(Array.from(zero.vector), [0, 0, 0]);

  assert.equal(countNonFinite([0.1, NaN, Infinity, -Infinity, 0.2]), 3);
  assert.equal(countNonFinite([0.1, -0.2, 0.3]), 0);

  assert.ok(Math.abs(cosineSimilarity([1, 0], [1, 0]) - 1) < 1e-12);
  assert.ok(Math.abs(cosineSimilarity([1, 0], [0, 1])) < 1e-12);
  assert.ok(Math.abs(cosineSimilarity([1, 0], [-1, 0]) + 1) < 1e-12);

  const mrl = truncateMrl([3, 4, 10, 20], 2);
  assert.equal(mrl.length, 2);
  assert.ok(Math.abs(l2Norm(mrl) - 1) < 1e-6);

  const stats = summarizeVector([0.6, -0.8, 0.001, NaN, 0]);
  assert.equal(stats.dim, 5);
  assert.equal(stats.nanCount, 1);
  assert.equal(stats.histogram.length, 16);
  assert.equal(stats.histogram.reduce((a, b) => a + b, 0), 4);
  assert.equal(stats.topDims[0].index, 1);

  const q8 = quantizeScalar([0.3, -0.3, 0.0, 0.15], 8, INT8_RANGE_ABS);
  assert.ok(Math.abs(q8[0] - 0.3) < 1e-5);
  assert.ok(Math.abs(q8[1] + 0.3) < 1e-5);
  const q4 = quantizeScalar([0.18, -0.18, 0.5], 4, INT4_RANGE_ABS);
  assert.ok(Math.abs(q4[0] - 0.18) < 1e-5);
  assert.ok(Math.abs(q4[2] - 0.18) < 1e-5);

  const rA = [{ index: 0, rank: 1 }, { index: 1, rank: 2 }, { index: 2, rank: 3 }];
  const rRev = [{ index: 2, rank: 1 }, { index: 1, rank: 2 }, { index: 0, rank: 3 }];
  assert.equal(kendallTauBetweenRankings(rA, rA), 1);
  assert.equal(kendallTauBetweenRankings(rA, rRev), -1);
  assert.equal(spearmanBetweenRankings(rA, rA), 1);
  assert.equal(spearmanBetweenRankings(rA, rRev), -1);

  const qLong = new Float32Array(768);
  const dPos = new Float32Array(768);
  const dNeg = new Float32Array(768);
  qLong[0] = 1;
  qLong[1] = 0.25;
  dPos[0] = 0.9;
  dPos[1] = 0.4;
  dNeg.fill(-0.05);
  dNeg[2] = 0.85;
  const curve = computeMrlRetentionCurve(qLong, [dPos, dNeg], [0], MRL_DIMS);
  assert.equal(curve.length, 6);
  assert.equal(curve[0].dim, 768);
  assert.equal(curve[0].bytesPerVec, 3072);
  assert.equal(curve[2].dim, 256);
  assert.equal(curve[2].bytesPerVec, 1024);
  assert.equal(curve[2].compressionRatio, 3);
  assert.equal(curve[4].precision, "int8");
  assert.equal(curve[4].bytesPerVec, 256);
  assert.equal(curve[5].precision, "int4");
  assert.equal(curve[5].bytesPerVec, 128);
  assert.equal(curve[5].compressionRatio, 24);
});

test("MRR@5, nDCG@5, MRL storage estimator, 2D PCA, and Stage 1->2 rank shifts work cleanly", () => {
  const docs = [{ id: "A" }, { id: "B" }, { id: "C" }, { id: "D" }];
  const ranked = [
    { index: 1, rank: 1, score: 0.9, item: docs[1] },
    { index: 0, rank: 2, score: 0.8, item: docs[0] },
    { index: 2, rank: 3, score: 0.4, item: docs[2] },
    { index: 3, rank: 4, score: 0.2, item: docs[3] },
  ];
  assert.equal(computeMrrAtK(ranked, ["A"], 5), 0.5);
  assert.ok(Math.abs(computeNdcgAtK(ranked, ["A"], 5) - 1 / Math.log2(3)) < 1e-6);

  const evalRes = evaluateBatchQueries(
    [{ id: "Q1", query: "q", relevantIds: ["A"] }],
    [[1, 0, 0]],
    [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
    [{ id: "A", title: "A" }, { id: "B", title: "B" }, { id: "C", title: "C" }],
    { dim: 3, k: 5 },
  );
  assert.equal(evalRes.meanMrr, 1);
  assert.equal(evalRes.meanNdcg, 1);
  assert.equal(evalRes.top1Recall, 1);

  const storage = estimateMrlStorage(100000);
  assert.equal(storage.length, 5);
  assert.equal(storage[0].bytesPerVec, 3072);
  assert.equal(storage[3].bytesPerVec, 256);
  assert.equal(storage[3].ratio, 12);
  assert.equal(storage[4].bytesPerVec, 128);
  assert.equal(storage[4].ratio, 24);

  const vecs = [
    [1.0, 0.2, 0.0, 0.0],
    [0.9, -0.1, 0.1, 0.0],
    [-0.9, 0.3, 0.0, 0.1],
    [-1.0, -0.2, -0.1, 0.0],
  ];
  const pca = fitPca2D(vecs);
  assert.equal(pca.points.length, 4);
  assert.ok(pca.explained > 0.9);
  const p0 = projectPca2D(vecs[0], pca);
  assert.ok(Math.abs(p0.x - pca.points[0].x) < 1e-5);

  const margin = computeRetrievalMargin(
    [
      { index: 0, rank: 1, score: 0.8 },
      { index: 1, rank: 2, score: 0.3 },
    ],
    [0],
  );
  assert.equal(margin.top1Relevant, true);
  assert.ok(Math.abs(margin.margin - 0.5) < 1e-9);

  // ms-marco-minilm-l12/worker.js returns results in input index order [0, 1] -> computeRankShifts must sort!
  const shortlist = [
    { index: 0, score: 0.81, item: { id: "P1", title: "Trap", text: "t1", relevant: false } },
    { index: 1, score: 0.78, item: { id: "P2", title: "Truth", text: "t2", relevant: true } },
  ];
  const shifts = computeRankShifts(shortlist, [
    { idx: 0, logit: -1.4, prob: 0.197, lexical: 0.4 },
    { idx: 1, logit: 4.5, prob: 0.989, lexical: 0.5 },
  ]);
  assert.equal(shifts.top1Changed, true);
  assert.equal(shifts.rows[0].id, "P2");
  assert.equal(shifts.rows[0].stage2Rank, 1);
  assert.equal(shifts.rows[0].rankDelta, 1);
});

test("parseRfc4180Csv, parseUploadedDocuments (passage column), OWASP formula-safe CSV, and JSON export", () => {
  const raggedCsv = [
    "id,title,passage",
    'R1,"Policy, ""Alpha""","Line one\nLine two"',
    "R2,Short",
    'R3,Third,"Final clause, with comma",extraCol',
  ].join("\r\n");

  const parsedRows = parseRfc4180Csv(raggedCsv);
  assert.equal(parsedRows.length, 4);
  assert.equal(parsedRows[1][1], 'Policy, "Alpha"');
  assert.equal(parsedRows[1][2], "Line one\nLine two");
  assert.equal(parsedRows[2].length, 2);

  const csvDocs = parseUploadedDocuments(raggedCsv, "policies.csv");
  assert.equal(csvDocs.length, 3);
  assert.equal(csvDocs[0].id, "R1");
  assert.equal(csvDocs[0].text, "Line one\nLine two");
  assert.equal(csvDocs[1].text, "Short");
  assert.equal(csvDocs[2].text, "Final clause, with comma");

  assert.throws(() => parseUploadedDocuments("", "empty.csv"), /no rows/i);

  assert.equal(escapeCsvCell("=cmd|' /C calc'!A0"), "'=cmd|' /C calc'!A0");
  assert.equal(escapeCsvCell("  =SUM(A1)"), "'  =SUM(A1)");
  assert.equal(escapeCsvCell("\t+1"), "'\t+1");
  assert.equal(escapeCsvCell(" -2"), "' -2");
  assert.equal(escapeCsvCell("@evil"), "'@evil");
  assert.equal(escapeCsvCell('a, "b"'), '"a, ""b"""');

  assert.equal(formatExportCsv([], ["rank", "id", "cosine"]), "rank,id,cosine\r\n");

  const parsed = JSON.parse(formatExportJson({ count: 3 }));
  assert.equal(parsed.upstreamModel, UPSTREAM_MODEL);
  assert.equal(parsed.onnxRepo, ONNX_REPO);
  assert.equal(parsed.pooling, "cls");
  assert.equal(parsed.dim, 768);
  assert.equal(parsed.mrlDim, 256);
  assert.equal(parsed.maxContextTokens, 512);
});

test("metadata constants, presets, token estimation, and 360px collision-free label placement", () => {
  assert.equal(UPSTREAM_MODEL, "Snowflake/snowflake-arctic-embed-m-v1.5");
  assert.equal(ONNX_REPO, "Snowflake/snowflake-arctic-embed-m-v1.5");
  assert.equal(ONNX_FILE, "onnx/model_quantized.onnx");
  assert.equal(RERANKER_MODEL, "Xenova/ms-marco-MiniLM-L-12-v2");
  assert.equal(TASK, "feature-extraction");
  assert.equal(HF_PIPELINE_TAG, "sentence-similarity");
  assert.equal(LICENSE, "apache-2.0");
  assert.match(ARCHITECTURE, /BertModel/);
  assert.equal(POOLING, "cls");
  assert.equal(EMBEDDING_DIM, 768);
  assert.equal(MRL_DIM, 256);
  assert.equal(MAX_CONTEXT_TOKENS, 512);
  assert.equal(PARAM_COUNT_M, 109);
  assert.equal(WASM_DTYPE, "q8");
  assert.equal(WASM_BYTES, 110_145_162);
  assert.equal(WASM_SIZE_MB, 110.15);
  assert.equal(RERANKER_DTYPE, "q8");
  assert.equal(RERANKER_SIZE_MB, 34.2);
  assert.equal(COMBINED_PIPELINE_MB, 144.35);
  assert.ok(estimateTokens(TAIL_OVERFLOW_LONG_PASSAGE) > 512);

  assert.equal(OVERVIEW_PRESETS.length, 4);
  assert.ok(BASICS_PRESETS.length >= 3);
  assert.ok(PRACTICAL_PRESETS.length >= 2);
  assert.equal(WILD_PROBES.length, 6);
  assert.ok(MULTIMODEL_PRESETS.length >= 3);

  const boxes = computeLabelBoxes(
    [
      { px: 120, py: 120, w: 56, h: 15 },
      { px: 124, py: 122, w: 56, h: 15 },
      { px: 128, py: 124, w: 56, h: 15 },
      { px: 280, py: 40, w: 60, h: 15 },
      { px: 40, py: 240, w: 58, h: 15 },
      { px: 290, py: 245, w: 56, h: 15 },
    ],
    328,
    268,
    { pad: 6, topPad: 28 },
  );
  for (let i = 0; i < boxes.length; i++) {
    const a = boxes[i];
    assert.ok(a.x >= 6 && a.x + a.w <= 322);
    assert.ok(a.y >= 28 && a.y + a.h <= 262);
    for (let j = i + 1; j < boxes.length; j++) {
      const b = boxes[j];
      const overlaps =
        !(a.x + a.w <= b.x || b.x + b.w <= a.x || a.y + a.h <= b.y || b.y + b.h <= a.y);
      assert.equal(overlaps, false, `Boxes ${i} and ${j} overlap on 360px canvas`);
    }
  }
});

function createFakeWorker() {
  const listeners = new Map();
  const posted = [];
  let terminated = false;
  return {
    posted,
    get terminated() {
      return terminated;
    },
    addEventListener(type, fn) {
      if (!listeners.has(type)) listeners.set(type, []);
      listeners.get(type).push(fn);
    },
    postMessage(msg) {
      posted.push(msg);
    },
    terminate() {
      terminated = true;
    },
    emit(type, payload) {
      for (const fn of listeners.get(type) || []) fn(payload);
    },
  };
}

test("ArcticMEngine and MsMarcoL12RerankerClient enforce FIFO, coalesced load(), identity guards, error teardown, and err.isDisposed on dispose()", async () => {
  const aSpawned = [];
  const engine = new ArcticMEngine({
    workerFactory: () => {
      const w = createFakeWorker();
      aSpawned.push(w);
      return w;
    },
  });

  const l1 = engine.load();
  const l2 = engine.load();
  assert.equal(aSpawned.length, 1);
  assert.equal(aSpawned[0].posted.filter((m) => m.type === "load").length, 1);

  aSpawned[0].emit("message", { data: { type: "error", id: null, message: "Fetch failed" } });
  await assert.rejects(l1, /Fetch failed/);
  await assert.rejects(l2, /Fetch failed/);
  assert.equal(aSpawned[0].terminated, true);

  const retry = engine.load();
  assert.equal(aSpawned.length, 2);
  aSpawned[1].emit("message", {
    data: {
      type: "ready",
      device: "wasm",
      dtype: "q8",
      sizeMB: 110.15,
      pooling: "cls",
      dim: 768,
      maxContextTokens: 512,
    },
  });
  const info = await retry;
  assert.equal(info.dim, 768);

  aSpawned[0].emit("error", { message: "stale" });
  assert.equal(engine.ready, true);

  const e1 = engine.embed(["one"]);
  const e2 = engine.embed(["two"]);
  const sent1 = aSpawned[1].posted.filter((m) => m.type === "embed");
  assert.equal(sent1.length, 1);

  aSpawned[1].emit("message", {
    data: {
      type: "result",
      id: sent1[0].id,
      texts: ["one"],
      embeddings: [[1, 0]],
      postNorms: [1],
      nanCount: 0,
      ms: 21,
    },
  });
  const r1 = await e1;
  assert.equal(r1.ms, 21);

  const e3 = engine.embed(["three"]);
  engine.dispose("User released model");
  await assert.rejects(e2, (err) => err?.isDisposed === true);
  await assert.rejects(e3, (err) => err?.isDisposed === true);
  assert.equal(aSpawned[1].terminated, true);

  const rSpawned = [];
  const reranker = new MsMarcoL12RerankerClient({
    workerFactory: () => {
      const w = createFakeWorker();
      rSpawned.push(w);
      return w;
    },
  });
  const rl = reranker.load();
  rSpawned[0].emit("message", {
    data: { type: "ready", device: "wasm", dtype: "q8", sizeMB: 34.2 },
  });
  await rl;
  const rk1 = reranker.rerank("query", ["p1", "p2"]);
  const rk2 = reranker.rerank("query", ["p3"]);
  assert.equal(rSpawned[0].posted.filter((m) => m.type === "run").length, 1);
  reranker.dispose("Released");
  await assert.rejects(rk1, (err) => err?.isDisposed === true);
  await assert.rejects(rk2, (err) => err?.isDisposed === true);
});

test("all 5 routes, worker, client, design tokens, Show-the-code, NON_LITERAL_STAGE_PATTERNS, and schemas pass static gates", () => {
  const walkFiles = (d) => {
    const out = [];
    for (const ent of fs.readdirSync(d, { withFileTypes: true })) {
      const full = path.join(d, ent.name);
      if (ent.isDirectory()) out.push(...walkFiles(full));
      else out.push(full);
    }
    return out;
  };
  const allFiles = walkFiles(MODEL_DIR);

  const mediaExt = /\.(png|jpe?g|webp|avif|gif|bmp|wav|mp3|ogg|flac|m4a|webm|opus|aac|mp4)$/i;
  assert.deepEqual(allFiles.filter((f) => mediaExt.test(f)), []);
  assert.equal(fs.existsSync(path.join(MODEL_DIR, "acceptance.json")), false);

  const pinRe =
    /(?:@huggingface\/transformers|onnxruntime-web)@([0-9]+\.[0-9]+\.[0-9]+[^\s"'<>`]*)/g;
  const extractedStages = new Set();

  for (const f of allFiles) {
    const rel = path.relative(ROOT, f);
    const src = fs.readFileSync(f, "utf8");
    assert.doesNotMatch(src, /\.innerHTML\b/, `${rel} must not use .innerHTML`);
    assert.doesNotMatch(
      src,
      /var\(--(?:ok|err)\b/,
      `${rel} must use --good/--bad, never --ok/--err`,
    );
    for (const m of src.matchAll(pinRe)) {
      assert.match(m[1], /^[0-9]+\.[0-9]+\.[0-9]+$/, `Invalid runtime pin "${m[0]}" in ${rel}`);
    }
    if (/\.(js|mjs|html)$/.test(f)) {
      const scan = blankStringsAndComments(f.endsWith(".html") ? blankNonScript(src) : src);
      for (const re of NON_LITERAL_STAGE_PATTERNS) {
        re.lastIndex = 0;
        const hit = re.exec(scan);
        assert.equal(hit, null, `NON_LITERAL_STAGE_PATTERNS hit in ${rel}`);
      }
      for (const re of STAGE_PATTERNS) {
        re.lastIndex = 0;
        let m;
        while ((m = re.exec(src))) extractedStages.add(m[1]);
      }
    }
  }

  assert.deepEqual(
    [...extractedStages].sort(),
    ["Snowflake/snowflake-arctic-embed-m-v1.5", "Xenova/ms-marco-MiniLM-L-12-v2"],
  );

  assert.doesNotMatch(
    fs.readFileSync(path.join(MODEL_DIR, "arctic-m.js"), "utf8"),
    /#[0-9a-fA-F]{3,8}\b/,
  );
  assert.doesNotMatch(
    fs.readFileSync(path.join(MODEL_DIR, "arctic-m-core.mjs"), "utf8"),
    /#[0-9a-fA-F]{3,8}\b/,
  );

  const wSrc = fs.readFileSync(path.join(MODEL_DIR, "worker.js"), "utf8");
  assert.match(wSrc, /from\s+"\.\.\/\.\.\/lib\/webai\.js"/);
  assert.ok(wSrc.includes('"Snowflake/snowflake-arctic-embed-m-v1.5"'));
  assert.match(wSrc, /pooling:\s*"cls"/);
  assert.match(wSrc, /normalize:\s*true/);
  assert.match(wSrc, /let opQueue = Promise\.resolve\(\)/);
  assert.match(wSrc, /const reqDispose = disposeEpoch/);
  assert.match(wSrc, /cancelledByEpoch/);
  assert.match(wSrc, /dispose\?\.\(\)/);
  const disposeBody = wSrc.match(/async function disposeLoaded\(\)\s*\{[\s\S]*?\n\}/)?.[0] || "";
  assert.doesNotMatch(disposeBody, /disposeEpoch\s*\+=/);

  const workerLines = wSrc.split("\n");
  const coreLines = fs.readFileSync(path.join(MODEL_DIR, "arctic-m-core.mjs"), "utf8").split("\n");
  const l12Lines = fs.readFileSync(
    path.join(ROOT, "models/ms-marco-minilm-l12/worker.js"),
    "utf8",
  ).split("\n");

  const routes = [
    {
      rel: "models/snowflake-arctic-embed-m-v1-5/index.html",
      canonical: "https://webai.show/models/snowflake-arctic-embed-m-v1-5/",
    },
    {
      rel: "models/snowflake-arctic-embed-m-v1-5/basics/index.html",
      canonical: "https://webai.show/models/snowflake-arctic-embed-m-v1-5/basics/",
    },
    {
      rel: "models/snowflake-arctic-embed-m-v1-5/practical/index.html",
      canonical: "https://webai.show/models/snowflake-arctic-embed-m-v1-5/practical/",
    },
    {
      rel: "models/snowflake-arctic-embed-m-v1-5/wild/index.html",
      canonical: "https://webai.show/models/snowflake-arctic-embed-m-v1-5/wild/",
    },
    {
      rel: "models/snowflake-arctic-embed-m-v1-5/multi-model/index.html",
      canonical: "https://webai.show/models/snowflake-arctic-embed-m-v1-5/multi-model/",
    },
  ];

  for (const { rel, canonical } of routes) {
    const html = fs.readFileSync(path.join(ROOT, rel), "utf8");
    const dir = path.dirname(path.join(ROOT, rel));
    assert.ok(html.includes(`rel="canonical" href="${canonical}"`), `${rel} missing canonical URL`);
    assert.match(html, /<main id="content" tabindex="-1">/);
    assert.match(html, /class="ladder-nav"/);
    assert.match(html, /class="crumbs"/);
    assert.match(html, /createModelLoader\(/);
    assert.match(html, /modelId:\s*"Snowflake\/snowflake-arctic-embed-m-v1\.5"/);
    assert.match(html, /public\/styles\.css/);
    assert.match(html, /classList\.toggle\("err"/);
    assert.match(html, /onDispose:/);
    assert.match(html, /hasInputError\s*=\s*false/);
    assert.match(html, /pagehide/);
    assert.match(html, /min-block-size:\s*44px/);
    assert.match(html, /min-inline-size:\s*44px/);
    assert.match(html, /footer\.byline a/);
    for (const m of html.matchAll(/<style>([\s\S]*?)<\/style>/g)) {
      assert.doesNotMatch(m[1], /#[0-9a-fA-F]{3,8}\b/, `${rel} <style> has raw hex`);
    }

    const panels = [
      ...html.matchAll(
        /<details[\s\S]*?class="show-code"[\s\S]*?data-src="([^"]+)"[\s\S]*?data-lines="(\d+)-(\d+)"[\s\S]*?>\s*<summary>/g,
      ),
    ];
    assert.ok(panels.length >= 2, `${rel} must expose >=2 Show-the-code panels`);
    for (const m of panels) {
      const target = path.resolve(dir, m[1]);
      const lines = target.endsWith("ms-marco-minilm-l12/worker.js")
        ? l12Lines
        : target.endsWith("worker.js")
        ? workerLines
        : coreLines;
      const start = Number(m[2]);
      const end = Number(m[3]);
      assert.match(
        lines[start - 1],
        /^(?:export\s+)?(?:async\s+)?function\s+\w+\(/,
        `${rel} ${m[1]}:${start} must open a function`,
      );
      assert.equal(lines[end - 1].trim(), "}", `${rel} ${m[1]}:${end} must close with '}'`);
    }
  }

  // Overview & Practical upload/clear guards
  const overviewHtml = fs.readFileSync(path.join(MODEL_DIR, "index.html"), "utf8");
  assert.match(overviewHtml, /id="clearBtn"/);
  assert.doesNotMatch(overviewHtml, /id="fileUpload"[^>]*class="[^"]*sr-only/);

  const practicalHtml = fs.readFileSync(path.join(MODEL_DIR, "practical/index.html"), "utf8");
  assert.match(practicalHtml, /uploadSeq/);
  assert.match(practicalHtml, /readingFile/);
  assert.match(practicalHtml, /hasInputError/);
  assert.match(practicalHtml, /id="cancelBtn"/);
  assert.doesNotMatch(practicalHtml, /id="fileUpload"[^>]*class="[^"]*sr-only/);

  // Multi-model guards
  const multiHtml = fs.readFileSync(path.join(MODEL_DIR, "multi-model/index.html"), "utf8");
  const packPos = multiHtml.indexOf("<div data-model-pack></div>");
  const loadersPos = multiHtml.indexOf('class="mm-loaders"');
  assert.ok(
    packPos > 0 && loadersPos > packPos,
    "<div data-model-pack></div> must mount above stage cards",
  );
  assert.equal([...multiHtml.matchAll(/createModelLoader\(/g)].length, 2);
  assert.equal([...multiHtml.matchAll(/group:\s*false/g)].length, 2);
  assert.match(multiHtml, /label:\s*"Snowflake Arctic Embed M v1\.5"/);
  assert.match(multiHtml, /label:\s*"MS MARCO MiniLM-L-12-v2 Reranker"/);
  assert.match(multiHtml, /createModelPack\(/);
  assert.match(multiHtml, /modelId:\s*"Xenova\/ms-marco-MiniLM-L-12-v2"/);
  assert.match(multiHtml, /let s1ReleasedAt = -Infinity;/);
  assert.match(multiHtml, /let s2ReleasedAt = -Infinity;/);
  assert.match(multiHtml, /loader2\.getSnapshot\?\.\(\)/);
  assert.match(multiHtml, /loader1\.getSnapshot\?\.\(\)/);

  const conf = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(conf), [], "conformance.json must pass validateSuite");
  assert.equal(conf.identity.hfId, "Snowflake/snowflake-arctic-embed-m-v1.5");
  assert.equal(conf.identity.task, "feature-extraction");
  assert.equal(conf.identity.backend, "wasm");

  const qPath = path.join(MODEL_DIR, "_questions.json");
  if (fs.existsSync(qPath)) {
    const q = JSON.parse(fs.readFileSync(qPath, "utf8"));
    assert.deepEqual(validateCritique(q), [], "_questions.json must pass validateCritique");
    for (const fg of q.followUpGoals || []) {
      assert.ok(["additive-demo", "targeted-fix"].includes(fg.kind));
    }
  }
});
