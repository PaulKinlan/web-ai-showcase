// Unit, E5 prefix protocol ablation, cosine matrix, MRR@5 / nDCG@5 / Recall@1,
// 2D PCA, 1024-d storage estimation, RFC 4180 CSV, OWASP formula-safe CSV/JSON/Markdown exports,
// Stage 2 BGE-reranker merge, lifecycle/FIFO worker clients, NON_LITERAL_STAGE_PATTERNS,
// design-token, Show-the-code, and static-contract tests for models/multilingual-e5-large/.
// Browser-free, network-free.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  analyzeMultilingualText,
  ARCHITECTURE,
  BASICS_PRESETS,
  CLS_TOKEN_ID,
  COMBINED_PACK_SIZE_MB,
  computeMrrAtK,
  computeNdcgAtK,
  computeProtocolAblation,
  computeRecallAtK,
  computeRetrievalMargin,
  cosineMatrix,
  cosineSimilarity,
  countNonFinite,
  detectScriptFamily,
  EMBEDDING_DIM,
  escapeCsvCell,
  estimateVectorStorage,
  evaluateBatchQueries,
  fitPca2D,
  formatE5Input,
  formatExportCsv,
  formatExportJson,
  formatExportMarkdown,
  HF_PIPELINE_TAG,
  kendallTauBetweenRankings,
  l2Norm,
  l2Normalize,
  LICENSE,
  MAX_CONTEXT_TOKENS,
  MAX_POSITION_EMBEDDINGS,
  mergeStage2Rerank,
  MULTIMODEL_PRESETS,
  ONNX_FILE,
  ONNX_REPO,
  OVERVIEW_PRESETS,
  PARAM_COUNT_M,
  parseRfc4180Csv,
  parseUploadedDocuments,
  PASSAGE_PREFIX,
  POOLING,
  PRACTICAL_PRESETS,
  projectPca2D,
  QUERY_PREFIX,
  rankByQuery,
  SEP_TOKEN_ID,
  spearmanBetweenRankings,
  STAGE2_DTYPE,
  STAGE2_MODEL_ID,
  STAGE2_SIZE_MB,
  STAGE2_TOTAL_BYTES,
  summarizeVector,
  TAIL_OVERFLOW_LONG_PASSAGE,
  TASK,
  UNK_TOKEN_ID,
  UPSTREAM_MODEL,
  VOCAB_SIZE,
  WASM_BYTES,
  WASM_DTYPE,
  WASM_SIZE_MB,
  WASM_TOTAL_BYTES,
  WILD_PROBES,
} from "../models/multilingual-e5-large/e5-large-core.mjs";
import {
  BgeRerankerClient,
  computeLabelBoxes,
  E5LargeEngine,
} from "../models/multilingual-e5-large/e5-large.js";
import { computeSuiteHash, validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");
const MODEL_DIR = path.join(ROOT, "models/multilingual-e5-large");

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

test("E5 prefix formatting, vector math, 4-way protocol ablation, and summary stats are exact", () => {
  assert.equal(formatE5Input("Hello world", "query", false), "Hello world");
  assert.equal(formatE5Input("Hello world", "query", true), "query: Hello world");
  assert.equal(formatE5Input("Hello world", "passage", true), "passage: Hello world");
  assert.equal(formatE5Input("query: Already prefixed", "query", true), "query: Already prefixed");
  assert.equal(
    formatE5Input("passage: Already prefixed", "passage", true),
    "passage: Already prefixed",
  );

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

  const mat = cosineMatrix([
    [1, 0, 0],
    [0, 1, 0],
    [1, 1, 0],
  ]);
  assert.equal(mat.length, 3);
  assert.ok(Math.abs(mat[0][0] - 1) < 1e-12);
  assert.ok(Math.abs(mat[0][1]) < 1e-12);
  assert.ok(Math.abs(mat[0][2] - Math.SQRT1_2) < 1e-6);

  const stats = summarizeVector([0.6, -0.8, 0.001, NaN, 0]);
  assert.equal(stats.dim, 5);
  assert.equal(stats.nanCount, 1);
  assert.equal(stats.histogram.length, 16);
  assert.equal(stats.histogram.reduce((a, b) => a + b, 0), 4);
  assert.equal(stats.topDims[0].index, 1);

  const rA = [{ index: 0, rank: 1 }, { index: 1, rank: 2 }, { index: 2, rank: 3 }];
  const rRev = [{ index: 2, rank: 1 }, { index: 1, rank: 2 }, { index: 0, rank: 3 }];
  assert.equal(kendallTauBetweenRankings(rA, rA), 1);
  assert.equal(kendallTauBetweenRankings(rA, rRev), -1);
  assert.equal(spearmanBetweenRankings(rA, rA), 1);
  assert.equal(spearmanBetweenRankings(rA, rRev), -1);

  const ab = computeProtocolAblation({
    asymQueryVec: [1, 0, 0],
    asymDocVecs: [[0.95, 0.1, 0], [0.1, 0.95, 0]],
    rawQueryVec: [0.8, 0.6, 0],
    rawDocVecs: [[0.85, 0.5, 0], [0.5, 0.85, 0]],
    symDocVecs: [[0.9, 0.3, 0], [0.2, 0.92, 0]],
    clsQueryVec: [0.6, 0.8, 0],
    clsDocVecs: [[0.7, 0.7, 0], [0.65, 0.75, 0]],
    relevantIndices: [0],
  });
  assert.equal(ab.asymMargin.top1Relevant, true);
  assert.ok(ab.asymMargin.margin > ab.clsMargin.margin);
  assert.ok(Math.abs(ab.queryAsymVsRawCos - 0.8) < 1e-6);
  assert.ok(Math.abs(ab.queryMeanVsClsCos - 0.6) < 1e-6);
});

test("MRR@5, nDCG@5, Recall@1, 2D PCA, script telemetry, 1024-d storage, and Stage 2 rerank merge work cleanly", () => {
  const docs = [{ id: "A" }, { id: "B" }, { id: "C" }, { id: "D" }];
  const ranked = [
    { index: 1, rank: 1, score: 0.9, item: docs[1] },
    { index: 0, rank: 2, score: 0.8, item: docs[0] },
    { index: 2, rank: 3, score: 0.4, item: docs[2] },
    { index: 3, rank: 4, score: 0.2, item: docs[3] },
  ];
  assert.equal(computeMrrAtK(ranked, ["A"], 5), 0.5);
  assert.ok(Math.abs(computeNdcgAtK(ranked, ["A"], 5) - 1 / Math.log2(3)) < 1e-6);
  assert.equal(computeRecallAtK(ranked, ["A"], 1), 0);
  assert.equal(computeRecallAtK(ranked, ["A"], 2), 1);

  const evalRes = evaluateBatchQueries(
    [{ id: "Q1", query: "q", relevantIds: ["A"] }],
    [[1, 0, 0]],
    [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
    [{ id: "A", title: "A" }, { id: "B", title: "B" }, { id: "C", title: "C" }],
    { k: 5 },
  );
  assert.equal(evalRes.meanMrr, 1);
  assert.equal(evalRes.meanNdcg, 1);
  assert.equal(evalRes.top1Recall, 1);

  const storage = estimateVectorStorage(10000);
  assert.equal(storage.length, 4);
  assert.equal(storage[0].bytesPerVec, 4096);
  assert.equal(storage[1].bytesPerVec, 2048);
  assert.equal(storage[2].bytesPerVec, 1024);
  assert.equal(storage[2].ratio, 4);
  assert.equal(storage[3].bytesPerVec, 128);
  assert.equal(storage[3].ratio, 32);

  assert.equal(detectScriptFamily("Comment préparer une omelette"), "Latin");
  assert.equal(detectScriptFamily("卵を溶きほぐし"), "CJK");
  assert.equal(detectScriptFamily("تقع مدينة كانبيرا"), "Arabic");
  assert.ok(analyzeMultilingualText(TAIL_OVERFLOW_LONG_PASSAGE).estimatedTokens > 512);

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

  const merged = mergeStage2Rerank(
    [
      {
        rank: 1,
        score: 0.82,
        item: { id: "D2", title: "Trap", lang: "DE", text: "Passwort-Richtlinie", relevant: false },
      },
      {
        rank: 2,
        score: 0.79,
        item: { id: "D1", title: "Passkeys", lang: "EN", text: "WebAuthn passkey", relevant: true },
      },
    ],
    {
      classNames: ["LABEL_0"],
      results: [
        { logit: -3.2, prob: 0.039, lexical: 0.25 },
        { logit: 4.5, prob: 0.989, lexical: 0.1 },
      ],
    },
  );
  assert.equal(merged.length, 2);
  assert.equal(merged[0].id, "D1");
  assert.equal(merged[0].stage2Rank, 1);
  assert.equal(merged[0].rankDelta, 1);
  assert.deepEqual(merged[0].classNames, ["LABEL_0"]);
});

test("parseRfc4180Csv, parseUploadedDocuments, OWASP formula-safe CSV, JSON, and Markdown exports", () => {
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

  assert.throws(() => parseUploadedDocuments("", "empty.csv"), /no readable text/i);

  assert.equal(escapeCsvCell("=cmd|' /C calc'!A0"), "'=cmd|' /C calc'!A0");
  assert.equal(escapeCsvCell("  =SUM(A1)"), "'  =SUM(A1)");
  assert.equal(escapeCsvCell("\t+1"), "'\t+1");
  assert.equal(escapeCsvCell(" -2"), "' -2");
  assert.equal(escapeCsvCell("@evil"), "'@evil");
  assert.equal(escapeCsvCell('a, "b"'), '"a, ""b"""');

  assert.equal(formatExportCsv([], ["rank", "id", "cosine"]), "rank,id,cosine\r\n");

  const parsed = JSON.parse(formatExportJson({ count: 3 }));
  assert.equal(parsed.upstreamModel, "intfloat/multilingual-e5-large");
  assert.equal(parsed.onnxRepo, ONNX_REPO);
  assert.equal(parsed.pooling, "mean");
  assert.equal(parsed.dim, 1024);
  assert.equal(parsed.maxContextTokens, 512);

  const md = formatExportMarkdown("Test", ["Meta: 1"], ["id", "val"], [{ id: "A|B", val: "ok" }]);
  assert.match(md, /A\\\|B/);
  assert.match(md, /intfloat\/multilingual-e5-large/);
});

test("metadata constants, presets, and 360px collision-free label placement", () => {
  assert.equal(UPSTREAM_MODEL, "intfloat/multilingual-e5-large");
  assert.equal(ONNX_REPO, "Xenova/multilingual-e5-large");
  assert.equal(ONNX_FILE, "onnx/model_quantized.onnx");
  assert.equal(STAGE2_MODEL_ID, "Xenova/bge-reranker-base");
  assert.equal(TASK, "feature-extraction");
  assert.equal(HF_PIPELINE_TAG, "sentence-similarity");
  assert.equal(LICENSE, "mit");
  assert.match(ARCHITECTURE, /XLMRobertaModel/);
  assert.equal(POOLING, "mean");
  assert.equal(EMBEDDING_DIM, 1024);
  assert.equal(MAX_POSITION_EMBEDDINGS, 514);
  assert.equal(MAX_CONTEXT_TOKENS, 512);
  assert.equal(VOCAB_SIZE, 250002);
  assert.equal(PARAM_COUNT_M, 560);
  assert.equal(QUERY_PREFIX, "query: ");
  assert.equal(PASSAGE_PREFIX, "passage: ");
  assert.equal(CLS_TOKEN_ID, 0);
  assert.equal(SEP_TOKEN_ID, 2);
  assert.equal(UNK_TOKEN_ID, 3);
  assert.equal(WASM_DTYPE, "q8");
  assert.equal(WASM_BYTES, 561_768_762);
  assert.equal(WASM_TOTAL_BYTES, 578_852_632);
  assert.equal(WASM_SIZE_MB, 578.85);
  assert.equal(STAGE2_DTYPE, "q8");
  assert.equal(STAGE2_TOTAL_BYTES, 296_400_381);
  assert.equal(STAGE2_SIZE_MB, 296.4);
  assert.equal(COMBINED_PACK_SIZE_MB, 875.25);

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

test("E5LargeEngine and BgeRerankerClient enforce FIFO, coalesced load(), identity guards, error teardown, and err.isDisposed on dispose()", async () => {
  const eSpawned = [];
  const engine = new E5LargeEngine({
    workerFactory: () => {
      const w = createFakeWorker();
      eSpawned.push(w);
      return w;
    },
  });

  const l1 = engine.load();
  const l2 = engine.load();
  assert.equal(eSpawned.length, 1);
  assert.equal(eSpawned[0].posted.filter((m) => m.type === "load").length, 1);

  eSpawned[0].emit("message", { data: { type: "error", id: null, message: "Fetch failed" } });
  await assert.rejects(l1, /Fetch failed/);
  await assert.rejects(l2, /Fetch failed/);
  assert.equal(eSpawned[0].terminated, true);

  const retry = engine.load();
  assert.equal(eSpawned.length, 2);
  eSpawned[1].emit("message", {
    data: {
      type: "ready",
      device: "wasm",
      dtype: "q8",
      sizeMB: 578.85,
      pooling: "mean",
      dim: 1024,
      maxContextTokens: 512,
    },
  });
  const info = await retry;
  assert.equal(info.dim, 1024);

  eSpawned[0].emit("error", { message: "stale" });
  assert.equal(engine.ready, true);

  const e1 = engine.embed(["query: test"]);
  const e2 = engine.embed(["passage: second"]);
  const sent1 = eSpawned[1].posted.filter((m) => m.type === "embed");
  assert.equal(sent1.length, 1);

  eSpawned[1].emit("message", {
    data: {
      type: "result",
      id: sent1[0].id,
      texts: ["query: test"],
      embeddings: [[1, 0]],
      postNorms: [1],
      nanCount: 0,
      ms: 25,
    },
  });
  const r1 = await e1;
  assert.equal(r1.ms, 25);

  const e3 = engine.embed(["passage: third"]);
  engine.dispose("User released model");
  await assert.rejects(e2, (err) => err?.isDisposed === true);
  await assert.rejects(e3, (err) => err?.isDisposed === true);
  assert.equal(eSpawned[1].terminated, true);

  const rSpawned = [];
  const reranker = new BgeRerankerClient({
    workerFactory: () => {
      const w = createFakeWorker();
      rSpawned.push(w);
      return w;
    },
  });
  const rl = reranker.load();
  rSpawned[0].emit("message", {
    data: { type: "ready", device: "wasm", dtype: "q8", sizeMB: 296.4, classNames: ["LABEL_0"] },
  });
  await rl;
  const rr1 = reranker.rerank("query", ["p1", "p2"]);
  const rr2 = reranker.rerank("query2", ["p3"]);
  assert.equal(rSpawned[0].posted.filter((m) => m.type === "rerank").length, 1);
  reranker.dispose("Released");
  await assert.rejects(rr1, (err) => err?.isDisposed === true);
  await assert.rejects(rr2, (err) => err?.isDisposed === true);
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
    for (const m of src.matchAll(pinRe)) {
      assert.match(m[1], /^[0-9]+\.[0-9]+\.[0-9]+$/, `Invalid runtime pin "${m[0]}" in ${rel}`);
    }
    if (f.endsWith(".json")) continue;
    assert.doesNotMatch(src, /\.innerHTML\b/, `${rel} must not use .innerHTML`);
    assert.doesNotMatch(
      src,
      /var\(--(?:ok|err)\b/,
      `${rel} must use --good/--bad, never --ok/--err`,
    );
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
    ["Xenova/bge-reranker-base", "Xenova/multilingual-e5-large"],
  );

  assert.doesNotMatch(
    fs.readFileSync(path.join(MODEL_DIR, "e5-large.css"), "utf8"),
    /#[0-9a-fA-F]{3,8}\b/,
  );
  assert.doesNotMatch(
    fs.readFileSync(path.join(MODEL_DIR, "e5-large.js"), "utf8"),
    /#[0-9a-fA-F]{3,8}\b/,
  );
  assert.doesNotMatch(
    fs.readFileSync(path.join(MODEL_DIR, "e5-large-core.mjs"), "utf8"),
    /#[0-9a-fA-F]{3,8}\b/,
  );

  for (const wName of ["worker.js", "reranker-worker.js"]) {
    const wSrc = fs.readFileSync(path.join(MODEL_DIR, wName), "utf8");
    assert.match(wSrc, /from\s+"\.\.\/\.\.\/lib\/webai\.js"/);
    assert.doesNotMatch(wSrc, /cdn\.jsdelivr\.net\/npm\/@huggingface\/transformers@/);
    assert.match(wSrc, /let opQueue = Promise\.resolve\(\)/);
    assert.equal([...wSrc.matchAll(/const reqDispose = disposeEpoch;\s*enqueueOp\(/g)].length, 2);
    assert.match(wSrc, /cancelledByEpoch/);
    assert.match(wSrc, /prevPipe\.dispose\?\.\(\)/);
    assert.match(wSrc, /prevPipe\.model\?\.dispose\?\.\(\)/);
    const disposeBody = wSrc.match(/async function disposeLoaded\(\)\s*\{[\s\S]*?\n\}/)?.[0] || "";
    assert.doesNotMatch(disposeBody, /disposeEpoch\s*\+=/);
  }

  const wSrc = fs.readFileSync(path.join(MODEL_DIR, "worker.js"), "utf8");
  assert.ok(wSrc.includes('"Xenova/multilingual-e5-large"'));
  assert.match(wSrc, /pooling:\s*effectivePooling/);
  assert.match(wSrc, /normalize:\s*true/);

  const rwSrc = fs.readFileSync(path.join(MODEL_DIR, "reranker-worker.js"), "utf8");
  assert.ok(rwSrc.includes('"Xenova/bge-reranker-base"'));
  assert.match(rwSrc, /classNames/);

  const workerLines = wSrc.split("\n");
  const rerankWorkerLines = rwSrc.split("\n");
  const coreLines = fs.readFileSync(path.join(MODEL_DIR, "e5-large-core.mjs"), "utf8").split("\n");

  const routes = [
    {
      rel: "models/multilingual-e5-large/index.html",
      canonical: "https://webai.show/models/multilingual-e5-large/",
    },
    {
      rel: "models/multilingual-e5-large/basics/index.html",
      canonical: "https://webai.show/models/multilingual-e5-large/basics/",
    },
    {
      rel: "models/multilingual-e5-large/practical/index.html",
      canonical: "https://webai.show/models/multilingual-e5-large/practical/",
    },
    {
      rel: "models/multilingual-e5-large/wild/index.html",
      canonical: "https://webai.show/models/multilingual-e5-large/wild/",
    },
    {
      rel: "models/multilingual-e5-large/multi-model/index.html",
      canonical: "https://webai.show/models/multilingual-e5-large/multi-model/",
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
    assert.match(html, /modelId:\s*"Xenova\/multilingual-e5-large"/);
    assert.match(html, /public\/styles\.css/);
    assert.match(html, /e5-large\.css/);
    assert.match(html, /classList\.toggle\("err"/);
    assert.match(html, /onDispose:/);
    assert.match(html, /hasInputError\s*=\s*false/);
    assert.match(html, /addEventListener\("input",/);
    assert.match(html, /function clearInputError\(\)/);
    assert.match(html, /pagehide/);

    const panels = [
      ...html.matchAll(
        /<details[\s\S]*?class="show-code"[\s\S]*?data-src="([^"]+)"[\s\S]*?data-lines="(\d+)-(\d+)"[\s\S]*?>\s*<summary>/g,
      ),
    ];
    assert.ok(panels.length >= 2, `${rel} must expose >=2 Show-the-code panels`);
    for (const m of panels) {
      const target = path.resolve(dir, m[1]);
      const lines = target.endsWith("reranker-worker.js")
        ? rerankWorkerLines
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

  // Overview, Basics, Practical, Wild, Multi-model specific invariants
  const overviewHtml = fs.readFileSync(path.join(MODEL_DIR, "index.html"), "utf8");
  assert.match(overviewHtml, /id="clearBtn"/);
  assert.match(overviewHtml, /\$\("corpusInput"\)\.addEventListener\("input",\s*clearInputError\)/);
  assert.doesNotMatch(overviewHtml, /id="fileUpload"[^>]*class="[^"]*sr-only/);

  const basicsHtml = fs.readFileSync(path.join(MODEL_DIR, "basics/index.html"), "utf8");
  assert.match(basicsHtml, /\$\("queryInput"\)\.addEventListener\("input",\s*clearInputError\)/);
  assert.match(basicsHtml, /\$\("passagesInput"\)\.addEventListener\("input",\s*clearInputError\)/);

  const practicalHtml = fs.readFileSync(path.join(MODEL_DIR, "practical/index.html"), "utf8");
  assert.match(practicalHtml, /uploadSeq/);
  assert.match(practicalHtml, /readingFile/);
  assert.match(practicalHtml, /hasInputError/);
  assert.match(practicalHtml, /id="cancelBtn"/);
  assert.match(practicalHtml, /multiple/);
  assert.match(
    practicalHtml,
    /\$\("searchInput"\)\.addEventListener\("input",\s*clearInputError\)/,
  );
  assert.match(practicalHtml, /\$\("newBody"\)\.addEventListener\("input",\s*clearInputError\)/);

  const wildHtml = fs.readFileSync(path.join(MODEL_DIR, "wild/index.html"), "utf8");
  assert.match(wildHtml, /id="cancelBtn"/);
  assert.match(wildHtml, /id="suiteProgress"/);
  assert.match(wildHtml, /\$\("custA"\)\.addEventListener\("input",\s*clearInputError\)/);
  assert.match(wildHtml, /\$\("custB"\)\.addEventListener\("input",\s*clearInputError\)/);
  assert.match(wildHtml, /\$\("custC"\)\.addEventListener\("input",\s*clearInputError\)/);

  const multiHtml = fs.readFileSync(path.join(MODEL_DIR, "multi-model/index.html"), "utf8");
  const packPos = multiHtml.indexOf("<div data-model-pack></div>");
  const cardsPos = multiHtml.indexOf('class="stage-cards"');
  assert.ok(
    packPos > 0 && cardsPos > packPos,
    "<div data-model-pack></div> must mount above .stage-cards",
  );
  assert.equal([...multiHtml.matchAll(/createModelLoader\(/g)].length, 2);
  assert.equal([...multiHtml.matchAll(/group:\s*false/g)].length, 2);
  assert.match(multiHtml, /createModelPack\(/);
  assert.match(multiHtml, /modelId:\s*"Xenova\/bge-reranker-base"/);
  assert.match(multiHtml, /let s1ReleasedAt = -Infinity;/);
  assert.match(multiHtml, /let s2ReleasedAt = -Infinity;/);
  assert.match(multiHtml, /loader2\.getSnapshot\?\.\(\)/);
  assert.match(multiHtml, /loader1\.getSnapshot\?\.\(\)/);
  assert.match(multiHtml, /s2Snap\.operation === "clearing"/);
  assert.match(multiHtml, /s1Snap\.operation === "clearing"/);
  assert.match(multiHtml, /res\.classNames/);

  const conf = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(conf), [], "conformance.json must pass validateSuite");
  assert.equal(conf.identity.hfId, "intfloat/multilingual-e5-large");
  assert.equal(conf.identity.task, "feature-extraction");
  assert.equal(conf.identity.backend, "wasm");
  assert.equal(conf.suiteHash, computeSuiteHash(conf.assertions));

  const qPath = path.join(MODEL_DIR, "_questions.json");
  const q = JSON.parse(fs.readFileSync(qPath, "utf8"));
  assert.deepEqual(validateCritique(q), [], "_questions.json must pass validateCritique");
});
