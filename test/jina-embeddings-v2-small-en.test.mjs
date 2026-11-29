// Unit, RFC 4180 CSV, PCA, lifecycle/FIFO, NON_LITERAL_STAGE_PATTERNS, design-token,
// Show-the-code, and static-contract tests for models/jina-embeddings-v2-small-en/.
// Browser-free, network-free.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  ARCHITECTURE,
  BASICS_PRESETS,
  buildNeedleDocument,
  clusterByCosine,
  COMBINED_PIPELINE_MB,
  computeNeedleMetrics,
  computeRankShifts,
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
  l2Norm,
  l2Normalize,
  LICENSE,
  MAX_CONTEXT_TOKENS,
  MULTIMODEL_PRESETS,
  ONNX_FILE,
  ONNX_REPO,
  OVERVIEW_PRESETS,
  PARAM_COUNT_M,
  parseRfc4180Csv,
  parseUploadedDocuments,
  POOLING,
  projectPca2D,
  rankByQuery,
  RERANKER_DTYPE,
  RERANKER_MODEL,
  RERANKER_SIZE_MB,
  summarizeVector,
  TASK,
  UPSTREAM_MODEL,
  WASM_DTYPE,
  WASM_MEASURED_CEILING,
  WASM_SIZE_MB,
  WILD_NEEDLE_PRESETS,
} from "../models/jina-embeddings-v2-small-en/jina-core.mjs";
import {
  computeLabelBoxes,
  JinaEngine,
  RerankerStageClient,
} from "../models/jina-embeddings-v2-small-en/jina.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");
const MODEL_DIR = path.join(ROOT, "models/jina-embeddings-v2-small-en");

// Exact NON_LITERAL_STAGE_PATTERNS & STAGE_PATTERNS from scripts/check-portfolio-acceptance.mjs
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

test("l2Norm, l2Normalize, cosineSimilarity, cosineMatrix, countNonFinite, and summarizeVector are exact", () => {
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
  assert.ok(Math.abs(cosineSimilarity([1, 0], [0, 1]) - 0) < 1e-12);
  assert.ok(Math.abs(cosineSimilarity([1, 0], [-1, 0]) + 1) < 1e-12);

  const mat = cosineMatrix([[1, 0], [0, 1], [1, 1]]);
  assert.equal(mat[0][0], 1);
  assert.ok(Math.abs(mat[0][1]) < 1e-12);
  assert.ok(Math.abs(mat[0][2] - Math.SQRT1_2) < 1e-12);
  assert.equal(mat[0][2], mat[2][0]);

  const stats = summarizeVector([0.6, -0.8, 0.001, NaN, 0]);
  assert.equal(stats.dim, 5);
  assert.equal(stats.nanCount, 1);
  assert.equal(stats.histogram.length, 16);
  assert.equal(stats.histogram.reduce((a, b) => a + b, 0), 4);
  assert.equal(stats.topDims[0].index, 1);
});

test("fitPca2D is deterministic, orthonormal, and coordinate-consistent with out-of-sample projectPca2D", () => {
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
});

test("clusterByCosine, rankByQuery, computeNeedleMetrics, buildNeedleDocument, and computeRankShifts work cleanly", () => {
  const items = [{ id: "a" }, { id: "b" }, { id: "c" }, { id: "d" }];
  const embs = [
    [1, 0, 0],
    [0.98, 0.199, 0],
    [0, 1, 0],
    [0, 0, 1],
  ];
  const cl = clusterByCosine(items, embs, 0.9);
  assert.equal(cl.uniqueCount, 3);
  assert.equal(cl.duplicateCount, 1);
  assert.equal(cl.duplicatePairs.length, 1);
  assert.deepEqual(cl.clusters[0].memberIndices, [0, 1]);

  const ranked = rankByQuery([0, 0.99, 0.14], embs, items);
  assert.equal(ranked[0].index, 2);
  const metrics = computeNeedleMetrics(ranked, 2);
  assert.equal(metrics.topHit, true);
  assert.equal(metrics.targetRank, 1);

  const built10 = buildNeedleDocument(["S1.", "S2.", "S3.", "S4."], "NEEDLE.", 0.1);
  const built90 = buildNeedleDocument(["S1.", "S2.", "S3.", "S4."], "NEEDLE.", 0.9);
  assert.ok(built10.charOffset < built90.charOffset);

  const shortlist = [
    { index: 0, score: 0.81, item: { id: "D1", title: "Doc 1", text: "t1", relevant: false } },
    { index: 1, score: 0.78, item: { id: "D2", title: "Doc 2", text: "t2", relevant: true } },
  ];
  const shifts = computeRankShifts(shortlist, [
    { idx: 1, logit: 4.2, prob: 0.985, lexical: 0.6 },
    { idx: 0, logit: -1.1, prob: 0.25, lexical: 0.3 },
  ]);
  assert.equal(shifts.top1Changed, true);
  assert.equal(shifts.rows[0].id, "D2");
  assert.equal(shifts.rows[0].rankDelta, 1);
  assert.equal(shifts.maxPromotion, 1);
  assert.equal(shifts.maxDemotion, 1);
});

test("parseRfc4180Csv, parseUploadedDocuments, formula-safe escapeCsvCell, explicit 0-row CSV headers, and JSON export", () => {
  // Ragged-safe RFC 4180 CSV with quoted commas, escaped quotes, embedded newlines, and short row
  const raggedCsv = [
    "id,title,text",
    'R1,"Policy, ""Alpha""","Line one\nLine two"',
    "R2,Short", // ragged row missing 3rd col -> falls back cleanly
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

  // JSON, Markdown, and TXT uploads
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

  // Formula-safe escaping per /^[\t\r\n ]*[=+\-@\t\r]/
  assert.equal(escapeCsvCell("=cmd|' /C calc'!A0"), "'=cmd|' /C calc'!A0");
  assert.equal(escapeCsvCell("  =SUM(A1)"), "'  =SUM(A1)");
  assert.equal(escapeCsvCell("\t+1"), "'\t+1");
  assert.equal(escapeCsvCell(" -2"), "' -2");
  assert.equal(escapeCsvCell("@evil"), "'@evil");
  assert.equal(escapeCsvCell("\nhello"), '"\nhello"');
  assert.equal(escapeCsvCell("\rhello"), '"\'\rhello"');
  assert.equal(escapeCsvCell('a, "b"'), '"a, ""b"""');

  // Explicit headers even on 0 rows
  assert.equal(formatExportCsv([], ["rank", "id", "cosine"]), "rank,id,cosine\r\n");
  assert.match(
    formatExportCsv([{ a: " =1+2", b: "ok, fine" }], ["a", "b"]),
    /^a,b\r\n' =1\+2,"ok, fine"\r\n$/,
  );

  // Export JSON uses upstreamModel (never unquoted/bare `model:` key)
  const jsonStr = formatExportJson({ count: 3 });
  const parsed = JSON.parse(jsonStr);
  assert.equal(parsed.upstreamModel, UPSTREAM_MODEL);
  assert.equal(parsed.onnxRepo, ONNX_REPO);
  assert.equal(parsed.pooling, "mean");
  assert.equal(parsed.dim, 512);
  assert.equal(parsed.maxContextTokens, 8192);
  assert.equal(parsed.wasmMeasuredCeiling, 4096);
});

test("metadata constants, presets (~1,200-tok basics & ~1,000-tok wild), and 360px label placement", () => {
  assert.equal(UPSTREAM_MODEL, "jinaai/jina-embeddings-v2-small-en");
  assert.equal(ONNX_REPO, "Xenova/jina-embeddings-v2-small-en");
  assert.equal(ONNX_FILE, "onnx/model_quantized.onnx");
  assert.equal(RERANKER_MODEL, "Xenova/ms-marco-MiniLM-L-6-v2");
  assert.equal(TASK, "feature-extraction");
  assert.equal(LICENSE, "apache-2.0");
  assert.equal(ARCHITECTURE, "JinaBertForMaskedLM (4 layers, 8 heads, GEGLU, ALiBi)");
  assert.equal(POOLING, "mean");
  assert.equal(EMBEDDING_DIM, 512);
  assert.equal(MAX_CONTEXT_TOKENS, 8192);
  assert.equal(WASM_MEASURED_CEILING, 4096);
  assert.equal(PARAM_COUNT_M, 33);
  assert.equal(WASM_DTYPE, "q8");
  assert.equal(WASM_SIZE_MB, 32.77);
  assert.equal(RERANKER_DTYPE, "q8");
  assert.equal(RERANKER_SIZE_MB, 22.7);
  assert.equal(COMBINED_PIPELINE_MB, 55.5);

  assert.equal(OVERVIEW_PRESETS.length, 4);
  assert.ok(BASICS_PRESETS.length >= 2);
  assert.ok(CORPUS_PRESETS.length >= 2);
  assert.ok(WILD_NEEDLE_PRESETS.length >= 2);
  assert.ok(MULTIMODEL_PRESETS.length >= 2);

  for (const p of BASICS_PRESETS) {
    assert.ok(
      estimateTokens(p.documents[p.targetIndex].text) >= 950,
      `Basics preset ${p.id} must be ~1,200 WordPiece tokens (>950 est. tokens)`,
    );
  }
  for (const w of WILD_NEEDLE_PRESETS) {
    const built = buildNeedleDocument(w.filler, w.needle, 0.9);
    assert.ok(estimateTokens(built.text) >= 950, `Wild preset ${w.id} must exceed 950 est. tokens`);
  }

  // Zero overlapping label boxes on 360px narrow mobile canvas
  const boxes = computeLabelBoxes(
    [
      { px: 120, py: 120, w: 72, h: 18 },
      { px: 125, py: 122, w: 72, h: 18 },
      { px: 130, py: 124, w: 72, h: 18 },
      { px: 280, py: 40, w: 80, h: 18 },
      { px: 40, py: 240, w: 78, h: 18 },
      { px: 290, py: 245, w: 76, h: 18 },
    ],
    328,
    255,
    { pad: 8 },
  );
  for (let i = 0; i < boxes.length; i++) {
    const a = boxes[i];
    assert.ok(a.x >= 8 && a.x + a.w <= 320);
    assert.ok(a.y >= 8 && a.y + a.h <= 247);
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

test("JinaEngine and RerankerStageClient enforce FIFO, coalesced load(), identity guards, error teardown, and err.isDisposed on dispose()", async () => {
  const jSpawned = [];
  const jina = new JinaEngine({
    workerFactory: () => {
      const w = createFakeWorker();
      jSpawned.push(w);
      return w;
    },
  });

  const l1 = jina.load();
  const l2 = jina.load();
  assert.equal(jSpawned.length, 1);
  assert.equal(jSpawned[0].posted.filter((m) => m.type === "load").length, 1);

  jSpawned[0].emit("message", { data: { type: "error", id: null, message: "Fetch failed" } });
  await assert.rejects(l1, /Fetch failed/);
  await assert.rejects(l2, /Fetch failed/);
  assert.equal(jSpawned[0].terminated, true);

  const retry = jina.load();
  assert.equal(jSpawned.length, 2);
  jSpawned[1].emit("message", {
    data: {
      type: "ready",
      device: "wasm",
      dtype: "q8",
      sizeMB: 32.77,
      pooling: "mean",
      dim: 512,
      maxContextTokens: 8192,
      wasmCeiling: 4096,
    },
  });
  const info = await retry;
  assert.equal(info.dim, 512);
  assert.equal(info.wasmCeiling, 4096);

  // Stale worker #1 error ignored
  jSpawned[0].emit("error", { message: "stale" });
  assert.equal(jina.ready, true);

  // Strict outbound FIFO
  const e1 = jina.embed(["one"]);
  const e2 = jina.embed(["two"], { maxTokens: 512 });
  const sent1 = jSpawned[1].posted.filter((m) => m.type === "embed");
  assert.equal(sent1.length, 1);

  jSpawned[1].emit("message", {
    data: {
      type: "result",
      id: sent1[0].id,
      texts: ["one"],
      embeddings: [[1, 0]],
      postNorms: [1],
      nanCount: 0,
      ms: 12,
    },
  });
  const r1 = await e1;
  assert.equal(r1.ms, 12);

  const e3 = jina.embed(["three"]);
  jina.dispose("User released model");
  try {
    await e2;
    assert.fail("Expected e2 rejection");
  } catch (err) {
    assert.equal(err.isDisposed, true);
  }
  try {
    await e3;
    assert.fail("Expected e3 rejection");
  } catch (err) {
    assert.equal(err.isDisposed, true);
  }
  assert.equal(jSpawned[1].terminated, true);

  // Stage 2 RerankerStageClient lifecycle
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
  try {
    await rk1;
    assert.fail("Expected rk1 rejection");
  } catch (err) {
    assert.equal(err.isDisposed, true);
  }
  try {
    await rk2;
    assert.fail("Expected rk2 rejection");
  } catch (err) {
    assert.equal(err.isDisposed, true);
  }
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

  // Zero bundled raster/audio files and NO acceptance.json
  const mediaExt = /\.(png|jpe?g|webp|avif|gif|bmp|wav|mp3|ogg|flac|m4a|webm|opus|aac|mp4)$/i;
  assert.deepEqual(allFiles.filter((f) => mediaExt.test(f)), []);
  assert.equal(fs.existsSync(path.join(MODEL_DIR, "acceptance.json")), false);

  // Zero .innerHTML, zero --ok/--err tokens, zero punctuation right after @huggingface/transformers@3.7.5,
  // and exact NON_LITERAL_STAGE_PATTERNS compliance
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
    ["Xenova/jina-embeddings-v2-small-en", "Xenova/ms-marco-MiniLM-L-6-v2"],
  );

  // Zero raw hex in jina.js and jina-core.mjs
  assert.doesNotMatch(
    fs.readFileSync(path.join(MODEL_DIR, "jina.js"), "utf8"),
    /#[0-9a-fA-F]{3,8}\b/,
  );
  assert.doesNotMatch(
    fs.readFileSync(path.join(MODEL_DIR, "jina-core.mjs"), "utf8"),
    /#[0-9a-fA-F]{3,8}\b/,
  );

  // Worker invariants
  for (
    const [wName, literalModel] of [
      ["worker.js", "Xenova/jina-embeddings-v2-small-en"],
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
    // Ensure disposeLoaded() does not double-bump disposeEpoch
    const disposeBody = wSrc.match(/async function disposeLoaded\(\)\s*\{[\s\S]*?\n\}/)?.[0] || "";
    assert.doesNotMatch(
      disposeBody,
      /disposeEpoch\s*\+=/,
      `${wName} disposeLoaded must not double-bump disposeEpoch`,
    );
  }

  const jinaWorkerSrc = fs.readFileSync(path.join(MODEL_DIR, "worker.js"), "utf8");
  assert.match(jinaWorkerSrc, /pooling:\s*"mean"/);
  assert.match(jinaWorkerSrc, /normalize:\s*true/);
  assert.match(jinaWorkerSrc, /WASM_MEASURED_CEILING/);

  // All 5 HTML routes checks + Show the code exact line boundary checks
  const workerLines = jinaWorkerSrc.split("\n");
  const rerankerLines = fs.readFileSync(path.join(MODEL_DIR, "reranker-worker.js"), "utf8").split(
    "\n",
  );
  const coreLines = fs.readFileSync(path.join(MODEL_DIR, "jina-core.mjs"), "utf8").split("\n");

  const routes = [
    {
      rel: "models/jina-embeddings-v2-small-en/index.html",
      canonical: "https://webai.show/models/jina-embeddings-v2-small-en/",
    },
    {
      rel: "models/jina-embeddings-v2-small-en/basics/index.html",
      canonical: "https://webai.show/models/jina-embeddings-v2-small-en/basics/",
    },
    {
      rel: "models/jina-embeddings-v2-small-en/practical/index.html",
      canonical: "https://webai.show/models/jina-embeddings-v2-small-en/practical/",
    },
    {
      rel: "models/jina-embeddings-v2-small-en/wild/index.html",
      canonical: "https://webai.show/models/jina-embeddings-v2-small-en/wild/",
    },
    {
      rel: "models/jina-embeddings-v2-small-en/multi-model/index.html",
      canonical: "https://webai.show/models/jina-embeddings-v2-small-en/multi-model/",
    },
  ];

  for (const { rel, canonical } of routes) {
    const html = fs.readFileSync(path.join(ROOT, rel), "utf8");
    const dir = path.dirname(path.join(ROOT, rel));
    assert.ok(html.includes(`rel="canonical" href="${canonical}"`), `${rel} missing canonical URL`);
    assert.match(html, /<main[\s>]/);
    assert.match(html, /class="ladder-nav"/);
    assert.match(html, /class="crumbs"/);
    assert.match(html, /createModelLoader\(/);
    assert.match(html, /modelId:\s*"Xenova\/jina-embeddings-v2-small-en"/);
    assert.match(html, /public\/styles\.css/);
    assert.match(html, /classList\.toggle\("err"/);
    assert.match(html, /onDispose:/);
    assert.match(html, /pagehide/);
    assert.match(html, /min-block-size:\s*44px/);
    assert.match(html, /min-inline-size:\s*44px/);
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

  // Practical guards: uploadSeq, readingFile, hasInputError, cancelBtn, full-hitbox file input
  const practicalHtml = fs.readFileSync(path.join(MODEL_DIR, "practical/index.html"), "utf8");
  assert.match(practicalHtml, /uploadSeq/);
  assert.match(practicalHtml, /readingFile/);
  assert.match(practicalHtml, /hasInputError/);
  assert.match(practicalHtml, /id="cancelBtn"/);
  assert.doesNotMatch(practicalHtml, /id="fileUpload"[^>]*class="[^"]*sr-only/);

  // Multi-model checks: <div data-model-pack></div> above loaders, group: false, explicit label:, createModelPack()
  const multiHtml = fs.readFileSync(path.join(MODEL_DIR, "multi-model/index.html"), "utf8");
  const packPos = multiHtml.indexOf("<div data-model-pack></div>");
  const loadersPos = multiHtml.indexOf('class="mm-loaders"');
  assert.ok(
    packPos > 0 && loadersPos > packPos,
    "<div data-model-pack></div> must mount above stage cards",
  );
  assert.equal([...multiHtml.matchAll(/createModelLoader\(/g)].length, 2);
  assert.equal([...multiHtml.matchAll(/group:\s*false/g)].length, 2);
  assert.match(multiHtml, /label:\s*"Jina v2 Small EN"/);
  assert.match(multiHtml, /label:\s*"MS MARCO MiniLM Reranker"/);
  assert.match(multiHtml, /createModelPack\(/);
  assert.match(multiHtml, /modelId:\s*"Xenova\/ms-marco-MiniLM-L-6-v2"/);

  // Schemas: conformance.json + optional _questions.json
  const conf = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(conf), [], "conformance.json must pass validateSuite");
  assert.equal(conf.identity.hfId, "jinaai/jina-embeddings-v2-small-en");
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
