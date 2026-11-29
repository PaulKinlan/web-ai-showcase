// Unit, MRL/int8/binary compression, MRR, PCA, clustering, prefix ablation, adversarial probe,
// rank-shift, RFC 4180 CSV, OWASP formula-escaping, lifecycle/FIFO, NON_LITERAL_STAGE_PATTERNS,
// design-token, Show-the-code, and static-contract tests for models/mxbai-embed-xsmall-v1/.
// Browser-free, network-free.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  ADVERSARIAL_PROBES,
  ARCHITECTURE,
  BASICS_PRESETS,
  binaryHammingSimilarity,
  clusterByCosine,
  COMBINED_PIPELINE_MB,
  computeAdversarialProbeResults,
  computeCompressionCurve,
  computePrefixAblation,
  computeRankShifts,
  computeRetrievalMargin,
  CORPUS_PRESETS,
  cosineMatrix,
  cosineSimilarity,
  countNonFinite,
  EMBEDDING_DIM,
  escapeCsvCell,
  estimateTokens,
  fitPca2D,
  formatExportCsv,
  formatExportJson,
  formatQueryText,
  int8CosineSimilarity,
  l2Norm,
  l2Normalize,
  LICENSE,
  MAX_CONTEXT_TOKENS,
  MAX_POSITION_EMBEDDINGS,
  MRL_DIMS,
  MULTIMODEL_PRESETS,
  ONNX_FILE,
  ONNX_REPO,
  OVERVIEW_PRESETS,
  PARAM_COUNT_M,
  parseRfc4180Csv,
  parseUploadedDocuments,
  POOLING,
  projectPca2D,
  quantizeBinary,
  quantizeInt8,
  QUERY_PREFIX,
  rankByQuery,
  RERANKER_DTYPE,
  RERANKER_MODEL,
  RERANKER_SIZE_MB,
  summarizeVector,
  TASK,
  truncateMrl,
  UPSTREAM_MODEL,
  WASM_BYTES,
  WASM_DTYPE,
  WASM_SIZE_MB,
  WILD_CONSTELLATION_CORPUS,
} from "../models/mxbai-embed-xsmall-v1/xsmall-core.mjs";
import {
  computeLabelBoxes,
  RerankerStageClient,
  XsmallEmbedEngine,
} from "../models/mxbai-embed-xsmall-v1/xsmall.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");
const MODEL_DIR = path.join(ROOT, "models/mxbai-embed-xsmall-v1");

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

test("vector math, MRL truncation, int8, binary Hamming quantization, MRR, and summarizeVector are exact", () => {
  assert.equal(formatQueryText("Hello", false), "Hello");
  assert.equal(formatQueryText("Hello", true), `${QUERY_PREFIX}Hello`);
  assert.equal(formatQueryText(`${QUERY_PREFIX}Hello`, true), `${QUERY_PREFIX}Hello`);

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

  const mat = cosineMatrix([[1, 0], [0, 1], [1, 1]]);
  assert.equal(mat[0][0], 1);
  assert.ok(Math.abs(mat[0][2] - Math.SQRT1_2) < 1e-12);
  assert.equal(mat[0][2], mat[2][0]);

  const mrl = truncateMrl([3, 4, 10, 20], 2);
  assert.equal(mrl.length, 2);
  assert.ok(Math.abs(l2Norm(mrl) - 1) < 1e-6);

  const stats = summarizeVector([0.6, -0.8, 0.001, NaN, 0]);
  assert.equal(stats.dim, 5);
  assert.equal(stats.nanCount, 1);
  assert.equal(stats.histogram.length, 16);
  assert.equal(stats.histogram.reduce((a, b) => a + b, 0), 4);
  assert.equal(stats.topDims[0].index, 1);

  const qA = quantizeInt8([0.8, -0.4, 0.2, -0.9], 1.0);
  const qB = quantizeInt8([0.75, -0.35, 0.15, -0.85], 1.0);
  assert.ok(int8CosineSimilarity(qA, qB) > 0.99);

  const packed = quantizeBinary([0.5, -0.2, 0.1, -0.9, 0.0, 0.3, -0.1, 0.2]);
  assert.equal(packed.dim, 8);
  assert.equal(packed.bytes, 1);
  const hamSame = binaryHammingSimilarity([0.5, -0.2, 0.1, -0.9], [0.4, -0.1, 0.3, -0.5]);
  assert.equal(hamSame.similarity, 1);
  assert.equal(hamSame.matchRatio, 1);
  const hamOpp = binaryHammingSimilarity([0.5, -0.2, 0.1, -0.9], [-0.4, 0.1, -0.3, 0.5]);
  assert.equal(hamOpp.similarity, -1);

  const qLong = new Float32Array(384);
  const dPos = new Float32Array(384);
  const dNeg = new Float32Array(384);
  qLong[0] = 1;
  qLong[1] = 0.2;
  dPos[0] = 0.9;
  dPos[1] = 0.4;
  dNeg.fill(-0.1);
  dNeg[2] = 0.9;
  const curve = computeCompressionCurve(qLong, [dPos, dNeg], [0], MRL_DIMS);
  assert.equal(curve.length, 6);
  assert.equal(curve[0].dim, 384);
  assert.equal(curve[0].mrr, 1);
  assert.equal(curve[3].dim, 64);
  assert.equal(curve[4].precision, "int8");
  assert.equal(curve[5].precision, "1-bit");
  assert.equal(curve[5].bytesPerVec, 48);
  assert.equal(curve[5].compressionRatio, 32);
  assert.ok(curve[0].cosineRetention > 0.999999);
});

test("fitPca2D, clusterByCosine, computePrefixAblation, computeAdversarialProbeResults, and computeRankShifts work cleanly", () => {
  const vecs = [
    [1.0, 0.2, 0.0, 0.0],
    [0.9, -0.1, 0.1, 0.0],
    [-0.9, 0.3, 0.0, 0.1],
    [-1.0, -0.2, -0.1, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, -1.0, 0.0, 0.0],
  ];
  const pcaA = fitPca2D(vecs);
  const pcaB = fitPca2D(vecs);
  assert.equal(pcaA.points.length, vecs.length);
  assert.ok(pcaA.explained > 0.9);
  for (let i = 0; i < vecs.length; i++) {
    assert.ok(Math.abs(pcaA.points[i].x - pcaB.points[i].x) < 1e-6);
    assert.ok(Math.abs(pcaA.points[i].y - pcaB.points[i].y) < 1e-6);
    const p = projectPca2D(vecs[i], pcaA);
    assert.ok(Math.abs(p.x - pcaA.points[i].x) < 1e-5);
    assert.ok(Math.abs(p.y - pcaA.points[i].y) < 1e-5);
  }
  assert.ok(Math.abs(l2Norm(pcaA.pc1) - 1) < 1e-5);
  assert.ok(Math.abs(l2Norm(pcaA.pc2) - 1) < 1e-5);
  assert.ok(Math.abs(cosineSimilarity(pcaA.pc1, pcaA.pc2)) < 1e-5);

  const items = [{ id: "a", title: "A" }, { id: "b", title: "B" }, { id: "c", title: "C" }, {
    id: "d",
    title: "D",
  }];
  const embs = [
    [1, 0, 0],
    [0.98, 0.199, 0],
    [0, 1, 0],
    [0, 0, 1],
  ];
  const cl = clusterByCosine(items, embs, 0.9);
  assert.equal(cl.uniqueCount, 3);
  assert.equal(cl.duplicateCount, 1);
  assert.deepEqual(cl.clusters[0].memberIndices, [0, 1]);

  const ranked = rankByQuery([0, 0.99, 0.14], embs, items);
  assert.equal(ranked[0].index, 2);
  const margin = computeRetrievalMargin(ranked, [2]);
  assert.equal(margin.top1Relevant, true);
  assert.equal(margin.mrr, 1);

  const rankedAlt = rankByQuery([0.99, 0.1, 0], embs, items);
  const ablation = computePrefixAblation(ranked, rankedAlt);
  assert.equal(ablation.top1Changed, true);
  assert.equal(ablation.rows.length, 4);

  const probesOut = computeAdversarialProbeResults(
    [ADVERSARIAL_PROBES[0]],
    [[[1, 0, 0], [0.9, 0.43, 0], [0, 0, 1]]],
  );
  assert.equal(probesOut[0].passed, true);
  assert.ok(probesOut[0].margin > 0.8);

  const shortlist = [
    { index: 0, score: 0.81, item: { id: "D1", title: "Trap", text: "t1", relevant: false } },
    { index: 1, score: 0.78, item: { id: "D2", title: "Truth", text: "t2", relevant: true } },
  ];
  const shifts = computeRankShifts(shortlist, [
    { idx: 1, logit: 4.2, prob: 0.985, lexical: 0.6 },
    { idx: 0, logit: -1.1, prob: 0.25, lexical: 0.3 },
  ]);
  assert.equal(shifts.top1Changed, true);
  assert.equal(shifts.rows[0].id, "D2");
  assert.equal(shifts.rows[0].rankDelta, 1);
});

test("parseRfc4180Csv, parseUploadedDocuments, OWASP formula-safe CSV, explicit 0-row headers, and JSON export", () => {
  const raggedCsv = [
    "id,title,text",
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

  const jsonDocs = parseUploadedDocuments(
    JSON.stringify([{ title: "J1", text: "Body 1" }, "Body 2"]),
    "notes.json",
  );
  assert.equal(jsonDocs.length, 2);
  const mdDocs = parseUploadedDocuments(
    "# Heading A\nAlpha text\n## Heading B\nBeta text",
    "guide.md",
  );
  assert.equal(mdDocs.length, 2);
  assert.equal(mdDocs[0].title, "Heading A");
  assert.throws(() => parseUploadedDocuments("", "empty.csv"), /no rows/i);

  assert.equal(escapeCsvCell("=cmd|' /C calc'!A0"), "'=cmd|' /C calc'!A0");
  assert.equal(escapeCsvCell("  =SUM(A1)"), "'  =SUM(A1)");
  assert.equal(escapeCsvCell("\t+1"), "'\t+1");
  assert.equal(escapeCsvCell(" -2"), "' -2");
  assert.equal(escapeCsvCell("@evil"), "'@evil");
  assert.equal(escapeCsvCell("\nhello"), '"\nhello"');
  assert.equal(escapeCsvCell("\rhello"), '"\'\rhello"');
  assert.equal(escapeCsvCell('a, "b"'), '"a, ""b"""');

  assert.equal(formatExportCsv([], ["rank", "id", "cosine"]), "rank,id,cosine\r\n");
  assert.match(
    formatExportCsv([{ a: " =1+2", b: "ok, fine" }], ["a", "b"]),
    /^a,b\r\n' =1\+2,"ok, fine"\r\n$/,
  );

  const parsed = JSON.parse(formatExportJson({ count: 3 }));
  assert.equal(parsed.upstreamModel, UPSTREAM_MODEL);
  assert.equal(parsed.onnxRepo, ONNX_REPO);
  assert.equal(parsed.pooling, "mean");
  assert.equal(parsed.dim, 384);
  assert.equal(parsed.maxContextTokens, 512);
  assert.equal(parsed.maxPositionEmbeddings, 4096);
});

test("metadata constants, presets, token estimation, and 360px collision-free label placement", () => {
  assert.equal(UPSTREAM_MODEL, "mixedbread-ai/mxbai-embed-xsmall-v1");
  assert.equal(ONNX_REPO, "mixedbread-ai/mxbai-embed-xsmall-v1");
  assert.equal(ONNX_FILE, "onnx/model_quantized.onnx");
  assert.equal(RERANKER_MODEL, "Xenova/ms-marco-MiniLM-L-6-v2");
  assert.equal(TASK, "feature-extraction");
  assert.equal(LICENSE, "apache-2.0");
  assert.match(ARCHITECTURE, /MiniLM-L6-v2/);
  assert.equal(POOLING, "mean");
  assert.equal(EMBEDDING_DIM, 384);
  assert.equal(MAX_CONTEXT_TOKENS, 512);
  assert.equal(MAX_POSITION_EMBEDDINGS, 4096);
  assert.equal(PARAM_COUNT_M, 22.7);
  assert.equal(WASM_DTYPE, "q8");
  assert.equal(WASM_BYTES, 24_448_010);
  assert.equal(WASM_SIZE_MB, 24.45);
  assert.equal(RERANKER_DTYPE, "q8");
  assert.equal(RERANKER_SIZE_MB, 22.7);
  assert.equal(COMBINED_PIPELINE_MB, 47.2);
  assert.ok(estimateTokens("hello world") >= 3);

  assert.equal(OVERVIEW_PRESETS.length, 4);
  assert.ok(BASICS_PRESETS.length >= 2);
  assert.ok(CORPUS_PRESETS.length >= 2);
  assert.ok(WILD_CONSTELLATION_CORPUS.passages.length >= 16);
  assert.equal(ADVERSARIAL_PROBES.length, 5);
  assert.ok(MULTIMODEL_PRESETS.length >= 3);

  const boxes = computeLabelBoxes(
    [
      { px: 120, py: 120, w: 60, h: 15 },
      { px: 124, py: 122, w: 60, h: 15 },
      { px: 128, py: 124, w: 60, h: 15 },
      { px: 280, py: 40, w: 64, h: 15 },
      { px: 40, py: 240, w: 62, h: 15 },
      { px: 290, py: 245, w: 60, h: 15 },
    ],
    328,
    255,
    { pad: 6 },
  );
  for (let i = 0; i < boxes.length; i++) {
    const a = boxes[i];
    assert.ok(a.x >= 6 && a.x + a.w <= 322);
    assert.ok(a.y >= 6 && a.y + a.h <= 249);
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

test("XsmallEmbedEngine and RerankerStageClient enforce FIFO, coalesced load(), identity guards, error teardown, and err.isDisposed on dispose()", async () => {
  const mSpawned = [];
  const engine = new XsmallEmbedEngine({
    workerFactory: () => {
      const w = createFakeWorker();
      mSpawned.push(w);
      return w;
    },
  });

  const l1 = engine.load();
  const l2 = engine.load();
  assert.equal(mSpawned.length, 1);
  assert.equal(mSpawned[0].posted.filter((m) => m.type === "load").length, 1);

  mSpawned[0].emit("message", { data: { type: "error", id: null, message: "Fetch failed" } });
  await assert.rejects(l1, /Fetch failed/);
  await assert.rejects(l2, /Fetch failed/);
  assert.equal(mSpawned[0].terminated, true);

  const retry = engine.load();
  assert.equal(mSpawned.length, 2);
  mSpawned[1].emit("message", {
    data: {
      type: "ready",
      device: "wasm",
      dtype: "q8",
      sizeMB: 24.45,
      pooling: "mean",
      dim: 384,
      maxContextTokens: 512,
    },
  });
  const info = await retry;
  assert.equal(info.dim, 384);

  mSpawned[0].emit("error", { message: "stale" });
  assert.equal(engine.ready, true);

  const e1 = engine.embed(["one"]);
  const e2 = engine.embed(["two"]);
  const sent1 = mSpawned[1].posted.filter((m) => m.type === "embed");
  assert.equal(sent1.length, 1);

  mSpawned[1].emit("message", {
    data: {
      type: "result",
      id: sent1[0].id,
      texts: ["one"],
      embeddings: [[1, 0]],
      postNorms: [1],
      nanCount: 0,
      ms: 14,
    },
  });
  const r1 = await e1;
  assert.equal(r1.ms, 14);

  const e3 = engine.embed(["three"]);
  engine.dispose("User released model");
  await assert.rejects(e2, (err) => err?.isDisposed === true);
  await assert.rejects(e3, (err) => err?.isDisposed === true);
  assert.equal(mSpawned[1].terminated, true);

  const rSpawned = [];
  const reranker = new RerankerStageClient({
    workerFactory: () => {
      const w = createFakeWorker();
      rSpawned.push(w);
      return w;
    },
  });
  const rl = reranker.load();
  rSpawned[0].emit("message", {
    data: { type: "ready", device: "wasm", dtype: "q8", sizeMB: 22.7 },
  });
  await rl;
  const rk1 = reranker.rerank("query", ["p1", "p2"]);
  const rk2 = reranker.rerank("query", ["p3"]);
  assert.equal(rSpawned[0].posted.filter((m) => m.type === "run").length, 1);
  reranker.dispose("Released");
  await assert.rejects(rk1, (err) => err?.isDisposed === true);
  await assert.rejects(rk2, (err) => err?.isDisposed === true);
});

test("all 5 routes, workers, client, design tokens, Show-the-code, NON_LITERAL_STAGE_PATTERNS, and schemas pass static gates", () => {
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
    ["Xenova/ms-marco-MiniLM-L-6-v2", "mixedbread-ai/mxbai-embed-xsmall-v1"],
  );

  assert.doesNotMatch(
    fs.readFileSync(path.join(MODEL_DIR, "xsmall.js"), "utf8"),
    /#[0-9a-fA-F]{3,8}\b/,
  );
  assert.doesNotMatch(
    fs.readFileSync(path.join(MODEL_DIR, "xsmall-core.mjs"), "utf8"),
    /#[0-9a-fA-F]{3,8}\b/,
  );

  for (
    const [wName, literalModel] of [
      ["worker.js", "mixedbread-ai/mxbai-embed-xsmall-v1"],
      ["reranker-worker.js", "Xenova/ms-marco-MiniLM-L-6-v2"],
    ]
  ) {
    const wSrc = fs.readFileSync(path.join(MODEL_DIR, wName), "utf8");
    assert.match(
      wSrc,
      /from\s+"\.\.\/\.\.\/lib\/webai\.js"/,
      `${wName} must import shared ../../lib/webai.js`,
    );
    assert.ok(wSrc.includes(`"${literalModel}"`), `${wName} must quote literal ${literalModel}`);
    assert.match(wSrc, /let opQueue = Promise\.resolve\(\)/);
    assert.match(wSrc, /const reqDispose = disposeEpoch/);
    assert.match(wSrc, /cancelledByEpoch/);
    assert.match(wSrc, /dispose\?\.\(\)/);
    const disposeBody = wSrc.match(/async function disposeLoaded\(\)\s*\{[\s\S]*?\n\}/)?.[0] || "";
    assert.doesNotMatch(
      disposeBody,
      /disposeEpoch\s*\+=/,
      `${wName} disposeLoaded must not double-bump disposeEpoch`,
    );
  }

  const workerSrc = fs.readFileSync(path.join(MODEL_DIR, "worker.js"), "utf8");
  assert.match(workerSrc, /pooling:\s*"mean"/);
  assert.match(workerSrc, /normalize:\s*true/);

  const workerLines = workerSrc.split("\n");
  const rerankerLines = fs.readFileSync(path.join(MODEL_DIR, "reranker-worker.js"), "utf8").split(
    "\n",
  );
  const coreLines = fs.readFileSync(path.join(MODEL_DIR, "xsmall-core.mjs"), "utf8").split("\n");

  const routes = [
    {
      rel: "models/mxbai-embed-xsmall-v1/index.html",
      canonical: "https://webai.show/models/mxbai-embed-xsmall-v1/",
    },
    {
      rel: "models/mxbai-embed-xsmall-v1/basics/index.html",
      canonical: "https://webai.show/models/mxbai-embed-xsmall-v1/basics/",
    },
    {
      rel: "models/mxbai-embed-xsmall-v1/practical/index.html",
      canonical: "https://webai.show/models/mxbai-embed-xsmall-v1/practical/",
    },
    {
      rel: "models/mxbai-embed-xsmall-v1/wild/index.html",
      canonical: "https://webai.show/models/mxbai-embed-xsmall-v1/wild/",
    },
    {
      rel: "models/mxbai-embed-xsmall-v1/multi-model/index.html",
      canonical: "https://webai.show/models/mxbai-embed-xsmall-v1/multi-model/",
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
    assert.match(html, /modelId:\s*"mixedbread-ai\/mxbai-embed-xsmall-v1"/);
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
    assert.ok(
      panels.length >= 2,
      `${rel} must expose >=2 Show-the-code panels with explicit <summary>`,
    );
    for (const m of panels) {
      const target = path.resolve(dir, m[1]);
      const lines = target.endsWith("reranker-worker.js")
        ? rerankerLines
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

  // Overview upload hitbox guard
  const overviewHtml = fs.readFileSync(path.join(MODEL_DIR, "index.html"), "utf8");
  assert.doesNotMatch(overviewHtml, /id="fileUpload"[^>]*class="[^"]*sr-only/);

  // Practical guards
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
  assert.match(multiHtml, /label:\s*"Mixedbread mxbai-embed-xsmall-v1"/);
  assert.match(multiHtml, /label:\s*"MS MARCO MiniLM Reranker"/);
  assert.match(multiHtml, /createModelPack\(/);
  assert.match(multiHtml, /modelId:\s*"Xenova\/ms-marco-MiniLM-L-6-v2"/);
  assert.match(multiHtml, /let s1ReleasedAt = -Infinity;/);
  assert.match(multiHtml, /let s2ReleasedAt = -Infinity;/);
  assert.match(multiHtml, /loader2\.getSnapshot\?\.\(\)/);
  assert.match(multiHtml, /loader1\.getSnapshot\?\.\(\)/);

  const conf = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(conf), [], "conformance.json must pass validateSuite");
  assert.equal(conf.identity.hfId, "mixedbread-ai/mxbai-embed-xsmall-v1");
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
