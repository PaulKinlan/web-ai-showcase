// Unit, retrieval, MRL, MMR, PCA, rank-shift, lifecycle, NON_LITERAL_STAGE_PATTERNS,
// and static-contract tests for models/mdbr-leaf-ir/ (MongoDB/mdbr-leaf-ir + MS MARCO MiniLM Stage 2).
// Browser-free, network-free.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  ARCHITECTURE,
  BASICS_PRESETS,
  CATALOGUE_TASK,
  chunkDocumentText,
  computeMrlRetentionCurve,
  computeRankShifts,
  computeRetrievalMargin,
  CONSTELLATION_PRESETS,
  cosineMatrix,
  cosineSimilarity,
  countNonFinite,
  EMBEDDING_DIM,
  escapeCsvCell,
  evaluateBatchQueries,
  fitPca2D,
  formatExportCsv,
  formatExportJson,
  formatQueryText,
  KB_PRESETS,
  l2Norm,
  l2Normalize,
  LICENSE,
  MAX_CONTEXT_TOKENS,
  mmrSelect,
  MRL_DIMS,
  MULTIMODEL_PRESETS,
  ONNX_REPO,
  OVERVIEW_PRESETS,
  parseUploadedCorpus,
  POOLING,
  projectPca2D,
  QUERY_PREFIX,
  rankByQuery,
  RERANKER_DTYPE,
  RERANKER_MODEL,
  RERANKER_SIZE_MB,
  summarizeVector,
  TASK,
  truncateMrl,
  UPSTREAM_MODEL,
  WASM_DTYPE,
  WASM_SIZE_MB,
} from "../models/mdbr-leaf-ir/leaf-core.mjs";
import {
  computeLabelBoxes,
  LeafEngine,
  MsMarcoRerankerClient,
} from "../models/mdbr-leaf-ir/leaf.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");
const MODEL_DIR = path.join(ROOT, "models/mdbr-leaf-ir");

test("vector math, MRL truncation, cosine matrix, and summarizeVector are numerically exact", () => {
  assert.equal(
    formatQueryText("What is LEAF?"),
    `${QUERY_PREFIX}What is LEAF?`,
  );
  assert.equal(formatQueryText(`${QUERY_PREFIX}Already prefixed`), `${QUERY_PREFIX}Already prefixed`);
  assert.equal(formatQueryText("Raw query", false), "Raw query");
  assert.equal(formatQueryText("   "), "");

  assert.equal(countNonFinite([1, 2, NaN, Infinity, -Infinity]), 3);
  assert.equal(countNonFinite([0.1, -0.2, 0.3]), 0);

  assert.ok(Math.abs(l2Norm([3, 4]) - 5) < 1e-12);
  const { vector, norm } = l2Normalize([3, 4]);
  assert.ok(Math.abs(norm - 5) < 1e-12);
  assert.ok(Math.abs(vector[0] - 0.6) < 1e-6);
  assert.ok(Math.abs(vector[1] - 0.8) < 1e-6);

  const zero = l2Normalize([0, 0, 0]);
  assert.equal(zero.norm, 0);
  assert.deepEqual(Array.from(zero.vector), [0, 0, 0]);

  // Matryoshka truncation slices leading dimensions and re-normalizes to L2 = 1
  const mrl = truncateMrl([3, 4, 10, 20], 2);
  assert.equal(mrl.length, 2);
  assert.ok(Math.abs(l2Norm(mrl) - 1) < 1e-6);
  assert.ok(Math.abs(mrl[0] - 0.6) < 1e-6);
  assert.ok(Math.abs(mrl[1] - 0.8) < 1e-6);

  assert.ok(Math.abs(cosineSimilarity([1, 0], [1, 0]) - 1) < 1e-12);
  assert.ok(Math.abs(cosineSimilarity([1, 0], [0, 1])) < 1e-12);
  assert.ok(Math.abs(cosineSimilarity([1, 0], [-1, 0]) + 1) < 1e-12);

  const mat = cosineMatrix([[1, 0], [0, 1], [1, 1]]);
  assert.equal(mat[0][0], 1);
  assert.ok(Math.abs(mat[0][2] - Math.SQRT1_2) < 1e-12);
  assert.equal(mat[0][2], mat[2][0]);

  const stats = summarizeVector([0.6, -0.8, 0.001, 0]);
  assert.equal(stats.dim, 4);
  assert.equal(stats.nanCount, 0);
  assert.equal(stats.topDims[0].index, 1);
  assert.equal(stats.nearZeroPct, 50);
});

test("rankByQuery, computeRetrievalMargin, mmrSelect, MRL retention, and batch eval work cleanly", () => {
  const q = [1, 0, 0, 0];
  const docs = [
    [0.98, 0.2, 0, 0], // D0: top relevant
    [0.97, 0.24, 0, 0], // D1: near-duplicate of D0
    [0.82, -0.35, 0.45, 0], // D2: diverse relevant
    [0.0, 0, 0, 1], // D3: unrelated
  ];
  const items = [
    { id: "D0", title: "Alpha" },
    { id: "D1", title: "Alpha Dup" },
    { id: "D2", title: "Beta Diverse" },
    { id: "D3", title: "Unrelated" },
  ];

  const ranked = rankByQuery(q, docs, items);
  assert.equal(ranked[0].index, 0);
  assert.equal(ranked[1].index, 1);

  const margin = computeRetrievalMargin(ranked, [0, 1]);
  assert.equal(margin.top1Relevant, true);
  assert.ok(margin.margin > 0.1);

  // Pure relevance (lambda=1) picks D0 then D1
  const mmrPure = mmrSelect(q, docs, items, { topK: 2, lambda: 1.0 });
  assert.deepEqual(mmrPure.map((r) => r.index), [0, 1]);

  // Balanced diversity (lambda=0.55) promotes diverse D2 ahead of near-duplicate D1 and unrelated D3
  const mmrDiv = mmrSelect(q, docs, items, { topK: 2, lambda: 0.55 });
  assert.deepEqual(mmrDiv.map((r) => r.index), [0, 2]);

  // MRL retention curve across 4 dims
  const qLong = new Float32Array(384);
  const dPos = new Float32Array(384);
  const dNeg = new Float32Array(384);
  qLong[0] = 1;
  dPos[0] = 0.9;
  dPos[1] = 0.43;
  dNeg[2] = 1;
  const curve = computeMrlRetentionCurve(qLong, [dPos, dNeg], [0], MRL_DIMS);
  assert.equal(curve.length, 4);
  assert.deepEqual(curve.map((c) => c.dim), [64, 128, 256, 384]);
  for (const pt of curve) {
    assert.equal(pt.topHit, true);
    assert.ok(pt.margin > 0.8);
    assert.equal(pt.fp32Bytes, pt.dim * 4);
    assert.equal(pt.int8Bytes, pt.dim);
  }

  // Batch evaluation Recall@1 / Recall@3 / MRR
  const evalRes = evaluateBatchQueries(
    [
      { query: "q1", expectedIds: ["D0"] },
      { query: "q2", expectedIds: ["D2"] },
    ],
    [ranked, ranked],
  );
  assert.equal(evalRes.count, 2);
  assert.equal(evalRes.recallAt1, 0.5);
  assert.equal(evalRes.recallAt3, 1.0);
  assert.ok(Math.abs(evalRes.mrr - (1 + 1 / 3) / 2) < 1e-12);
});

test("fitPca2D is deterministic, orthonormal, and coordinate-consistent with projectPca2D", () => {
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
    const projected = projectPca2D(vecs[i], pcaA);
    assert.ok(Math.abs(projected.x - pcaA.points[i].x) < 1e-5);
    assert.ok(Math.abs(projected.y - pcaA.points[i].y) < 1e-5);
  }
  assert.ok(Math.abs(l2Norm(pcaA.pc1) - 1) < 1e-5);
  assert.ok(Math.abs(l2Norm(pcaA.pc2) - 1) < 1e-5);
  assert.ok(Math.abs(cosineSimilarity(pcaA.pc1, pcaA.pc2)) < 1e-5);
});

test("computeRankShifts computes exact rank deltas, promotions, top-1 flips, and Spearman rho", () => {
  const shortlist = [
    { index: 0, rank: 1, score: 0.72, item: { id: "C1", title: "Trap", text: "localStorage warning" } },
    { index: 1, rank: 2, score: 0.68, item: { id: "C2", title: "OPFS", text: "OPFS worker sync" } },
    { index: 2, rank: 3, score: 0.61, item: { id: "C3", title: "IDB", text: "IndexedDB worker" } },
  ];
  const stage2 = [
    { idx: 1, logit: 6.4, prob: 0.998, lexical: 0.5 }, // C2 promoted #2 -> #1 (+1)
    { idx: 2, logit: 4.1, prob: 0.984, lexical: 0.4 }, // C3 promoted #3 -> #2 (+1)
    { idx: 0, logit: -2.5, prob: 0.076, lexical: 0.8 }, // C1 demoted #1 -> #3 (-2)
  ];
  const analysis = computeRankShifts(shortlist, stage2);
  assert.equal(analysis.top1Changed, true);
  assert.equal(analysis.maxPromotion, 1);
  assert.equal(analysis.maxDemotion, 2);
  assert.equal(analysis.rows[0].id, "C2");
  assert.equal(analysis.rows[0].rankDelta, 1);
  assert.equal(analysis.rows[2].id, "C1");
  assert.equal(analysis.rows[2].rankDelta, -2);
  assert.ok(Math.abs(analysis.spearman - -0.5) < 1e-12);
});

test("chunkDocumentText, parseUploadedCorpus, and formula-safe RFC 4180 CSV/JSON exports", () => {
  const longText = "Alpha sentence. ".repeat(40);
  const chunks = chunkDocumentText(longText, { maxChars: 140, overlapChars: 30 });
  assert.ok(chunks.length >= 4);
  for (const c of chunks) assert.ok(c.length <= 145);

  const mdItems = parseUploadedCorpus("# Storage\nOPFS works in workers.\n\n## Security\nUse CSP nonces.", "notes.md");
  assert.equal(mdItems.length, 2);
  assert.equal(mdItems[0].title, "Storage");
  assert.equal(mdItems[1].title, "Security");

  const jsonItems = parseUploadedCorpus(JSON.stringify([{ id: "J1", title: "Doc 1", text: "Hello world" }]), "kb.json");
  assert.equal(jsonItems.length, 1);
  assert.equal(jsonItems[0].id, "J1");

  assert.throws(() => parseUploadedCorpus('{"bad": 123}', "bad.json"), /JSON upload must be an array/);

  // Formula-safe CSV escaping
  assert.equal(escapeCsvCell("=cmd|' /C calc'!A0"), "'=cmd|' /C calc'!A0");
  assert.equal(escapeCsvCell(" =1+1"), "' =1+1");
  assert.equal(escapeCsvCell("\t+2+3"), "'\t+2+3");
  assert.equal(escapeCsvCell("-SUM(A1:A2)"), "'-SUM(A1:A2)");
  assert.equal(escapeCsvCell("@evil"), "'@evil");
  assert.equal(escapeCsvCell("\nleading"), "\"'\nleading\"");
  assert.equal(escapeCsvCell('quoted "a", b'), '"quoted ""a"", b"');

  const csv = formatExportCsv([{ a: " =1+2", b: "ok, fine" }], ["a", "b"]);
  assert.match(csv, /^a,b\r\n' =1\+2,"ok, fine"\r\n$/);

  const json = JSON.parse(formatExportJson({ docs: 10 }));
  assert.equal(json.upstreamModel, UPSTREAM_MODEL);
  assert.equal(json.onnxRepo, ONNX_REPO);
  assert.equal(json.license, LICENSE);
  assert.equal(json.pooling, "mean");
  assert.equal(json.dim, 384);
  assert.equal(json.queryPrefix, QUERY_PREFIX);
});

test("metadata constants and presets are grounded and consistent", () => {
  assert.equal(UPSTREAM_MODEL, "MongoDB/mdbr-leaf-ir");
  assert.equal(ONNX_REPO, "MongoDB/mdbr-leaf-ir");
  assert.equal(TASK, "feature-extraction");
  assert.equal(CATALOGUE_TASK, "sentence-similarity");
  assert.equal(LICENSE, "apache-2.0");
  assert.equal(POOLING, "mean");
  assert.equal(EMBEDDING_DIM, 384);
  assert.equal(MAX_CONTEXT_TOKENS, 512);
  assert.equal(WASM_DTYPE, "q8");
  assert.equal(WASM_SIZE_MB, 23.17);
  assert.equal(RERANKER_MODEL, "Xenova/ms-marco-MiniLM-L-6-v2");
  assert.equal(RERANKER_DTYPE, "q8");
  assert.equal(RERANKER_SIZE_MB, 23.14);
  assert.match(ARCHITECTURE, /MiniLM-L6-v2/);

  assert.ok(OVERVIEW_PRESETS.length >= 3);
  assert.ok(BASICS_PRESETS.length >= 2);
  assert.ok(KB_PRESETS.length >= 2);
  assert.ok(CONSTELLATION_PRESETS.length >= 2);
  assert.ok(CONSTELLATION_PRESETS[0].passages.length >= 15);
  assert.ok(MULTIMODEL_PRESETS.length >= 3);
});

test("computeLabelBoxes produces zero overlapping boxes on 360px narrow mobile canvas", () => {
  const items = [
    { px: 110, py: 110, w: 56, h: 16 },
    { px: 114, py: 112, w: 56, h: 16 },
    { px: 118, py: 114, w: 56, h: 16 },
    { px: 280, py: 40, w: 62, h: 16 },
    { px: 40, py: 240, w: 60, h: 16 },
    { px: 290, py: 245, w: 58, h: 16 },
  ];
  const boxes = computeLabelBoxes(items, 328, 280, { pad: 6 });
  assert.equal(boxes.length, items.length);
  for (let i = 0; i < boxes.length; i++) {
    const a = boxes[i];
    assert.ok(a.x >= 6 && a.x + a.w <= 322, `Box ${i} clipped horizontally`);
    assert.ok(a.y >= 6 && a.y + a.h <= 274, `Box ${i} clipped vertically`);
    for (let j = i + 1; j < boxes.length; j++) {
      const b = boxes[j];
      const overlaps = !(a.x + a.w <= b.x || b.x + b.w <= a.x || a.y + a.h <= b.y || b.y + b.h <= a.y);
      assert.equal(overlaps, false, `Boxes ${i} and ${j} overlap on 360px canvas`);
    }
  }
});

// ── Fake worker helper for FIFO + lifecycle tests ────────────────────────────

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

test("LeafEngine enforces coalesced load, strict FIFO queue, fatal retry, and err.isDisposed on dispose", async () => {
  const spawned = [];
  const engine = new LeafEngine({
    workerFactory: () => {
      const w = createFakeWorker();
      spawned.push(w);
      return w;
    },
  });

  // Coalesced load()
  const pLoad1 = engine.load();
  const pLoad2 = engine.load();
  assert.equal(spawned.length, 1);
  assert.equal(spawned[0].posted.filter((m) => m.type === "load").length, 1);

  // Load-phase failure tears down worker so Retry spawns a clean worker
  spawned[0].emit("message", { data: { type: "error", id: null, message: "Network offline" } });
  await assert.rejects(pLoad1, /Network offline/);
  await assert.rejects(pLoad2, /Network offline/);
  assert.equal(spawned[0].terminated, true);

  // Clean retry spawns worker #2
  const pRetry = engine.load();
  assert.equal(spawned.length, 2);
  // Late stale message from worker #1 must be ignored
  spawned[0].emit("message", { data: { type: "ready", device: "wasm" } });
  assert.equal(engine.ready, false);

  spawned[1].emit("message", { data: { type: "ready", device: "wasm", dtype: "q8", dim: 384 } });
  const info = await pRetry;
  assert.equal(info.device, "wasm");
  assert.equal(engine.ready, true);

  // Strict FIFO queue: 2nd embed waits until 1st resolves
  const e1 = engine.embed(["first"]);
  const e2 = engine.embed(["second"]);
  assert.equal(spawned[1].posted.filter((m) => m.type === "embed").length, 1);
  const firstId = spawned[1].posted.find((m) => m.type === "embed").id;

  spawned[1].emit("message", {
    data: { type: "result", id: firstId, texts: ["first"], embeddings: [[1, 0]], dim: 2, ms: 12, nanCount: 0 },
  });
  const r1 = await e1;
  assert.equal(r1.texts[0], "first");
  assert.equal(spawned[1].posted.filter((m) => m.type === "embed").length, 2);

  // dispose() immediately rejects in-flight embed with err.isDisposed === true
  engine.dispose("Released by user");
  await assert.rejects(e2, (err) => err?.isDisposed === true && /Released by user/.test(err.message));
  assert.equal(spawned[1].terminated, true);
  assert.equal(engine.ready, false);
});

test("MsMarcoRerankerClient enforces strict FIFO queue, fatal recovery, and err.isDisposed on dispose", async () => {
  const spawned = [];
  const client = new MsMarcoRerankerClient({
    workerFactory: () => {
      const w = createFakeWorker();
      spawned.push(w);
      return w;
    },
  });

  const l1 = client.load();
  spawned[0].emit("error", { message: "WASM OOM" });
  await assert.rejects(l1, /WASM OOM/);
  assert.equal(spawned[0].terminated, true);

  const l2 = client.load();
  assert.equal(spawned.length, 2);
  spawned[1].emit("message", { data: { type: "ready", device: "wasm" } });
  await l2;
  assert.equal(client.ready, true);

  const r1 = client.rerank("q1", ["a", "b"]);
  const r2 = client.rerank("q2", ["c", "d"]);
  assert.equal(spawned[1].posted.filter((m) => m.type === "run").length, 1);
  const runId = spawned[1].posted.find((m) => m.type === "run").id;

  spawned[1].emit("message", {
    data: {
      type: "result",
      id: runId,
      query: "q1",
      results: [{ idx: 1, passage: "b", logit: 3.2, prob: 0.96, lexical: 0.5 }],
      ms: 45,
      device: "wasm",
    },
  });
  const res1 = await r1;
  assert.equal(res1.results.length, 1);
  assert.equal(spawned[1].posted.filter((m) => m.type === "run").length, 2);

  client.dispose("Stage 2 released");
  await assert.rejects(r2, (err) => err?.isDisposed === true && /Stage 2 released/.test(err.message));
  assert.equal(spawned[1].terminated, true);
  assert.equal(client.ready, false);
});

// ── Exact NON_LITERAL_STAGE_PATTERNS & Static Invariant Suite ────────────────

const NON_LITERAL_STAGE_PATTERNS = [
  /\bpipeline\s*\(\s*["'`][^"'`]*["'`]\s*,\s*(?!["'`)\s])/g,
  /(?<![\w$-])modelId\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
  /(?<![\w$-])model\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
  /\bfrom_?pretrained\s*\(\s*(?!["'`)\s])/gi,
];

function stripCommentsAndStringsForStageScan(src) {
  let out = "";
  let i = 0;
  while (i < src.length) {
    const ch = src[i];
    const nxt = src[i + 1];
    if (ch === "/" && nxt === "/") {
      while (i < src.length && src[i] !== "\n") {
        out += " ";
        i++;
      }
    } else if (ch === "/" && nxt === "*") {
      out += "  ";
      i += 2;
      while (i < src.length && !(src[i] === "*" && src[i + 1] === "/")) {
        out += src[i] === "\n" ? "\n" : " ";
        i++;
      }
      if (i < src.length) {
        out += "  ";
        i += 2;
      }
    } else if (ch === '"' || ch === "'" || ch === "`") {
      const q = ch;
      out += q;
      i++;
      while (i < src.length && src[i] !== q) {
        if (src[i] === "\\") {
          out += "  ";
          i += 2;
        } else {
          out += src[i] === "\n" ? "\n" : " ";
          i++;
        }
      }
      if (i < src.length) {
        out += q;
        i++;
      }
    } else {
      out += ch;
      i++;
    }
  }
  return out;
}

test("all 5 routes, worker, client, and schemas satisfy strict static invariants & NON_LITERAL_STAGE_PATTERNS", () => {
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

  // Zero bundled raster/audio files and no acceptance.json
  const mediaExt = /\.(png|jpe?g|webp|avif|gif|bmp|wav|mp3|ogg|flac|m4a|webm|opus|aac|mp4)$/i;
  assert.deepEqual(allFiles.filter((f) => mediaExt.test(f)), [], "Zero bundled raster/audio files allowed");
  assert.equal(fs.existsSync(path.join(MODEL_DIR, "acceptance.json")), false, "Must not create acceptance.json");

  // Zero .innerHTML, zero --ok / --err CSS tokens, zero non-semver @ markers, NON_LITERAL_STAGE_PATTERNS safe
  const pinRe = /(?:@huggingface\/transformers|onnxruntime-web)@([0-9]+\.[0-9]+\.[0-9]+[^/ \t"'<>`\n]*)/g;
  for (const f of allFiles) {
    const src = fs.readFileSync(f, "utf8");
    const rel = path.relative(ROOT, f);
    assert.doesNotMatch(src, /\.innerHTML\b/, `${rel} must not use .innerHTML`);
    assert.doesNotMatch(src, /var\(--(?:ok|err)\b/, `${rel} must use --good/--bad tokens, never --ok/--err`);
    for (const m of src.matchAll(pinRe)) {
      assert.match(m[1], /^[0-9]+\.[0-9]+\.[0-9]+$/, `Non-semver runtime pin "${m[0]}" in ${rel}`);
    }

    if (f.endsWith(".js") || f.endsWith(".mjs")) {
      const scan = stripCommentsAndStringsForStageScan(src);
      for (const re of NON_LITERAL_STAGE_PATTERNS) {
        re.lastIndex = 0;
        const m = re.exec(scan);
        assert.equal(m, null, `Non-literal stage load in ${rel}: ${m ? src.slice(m.index, m.index + 80) : ""}`);
      }
    } else if (f.endsWith(".html")) {
      for (const sm of src.matchAll(/<script\b[^>]*>([\s\S]*?)<\/script>/g)) {
        const scan = stripCommentsAndStringsForStageScan(sm[1]);
        for (const re of NON_LITERAL_STAGE_PATTERNS) {
          re.lastIndex = 0;
          const m = re.exec(scan);
          assert.equal(m, null, `Non-literal stage load in ${rel}: ${m ? sm[1].slice(m.index, m.index + 80) : ""}`);
        }
      }
    }
  }

  // Zero raw hex in leaf.js and reuse ../ms-marco-reranker/worker.js
  const clientSrc = fs.readFileSync(path.join(MODEL_DIR, "leaf.js"), "utf8");
  assert.doesNotMatch(clientSrc, /#[0-9a-fA-F]{3,8}\b/, "leaf.js must contain zero raw hex colors");
  assert.match(
    clientSrc,
    /new URL\("\.\.\/ms-marco-reranker\/worker\.js",\s*import\.meta\.url\)/,
    "leaf.js must reuse ../ms-marco-reranker/worker.js",
  );
  assert.match(clientSrc, /err\.isDisposed\s*=\s*true/, "leaf.js dispose() must tag err.isDisposed = true");

  // Worker static invariants
  const workerSrc = fs.readFileSync(path.join(MODEL_DIR, "worker.js"), "utf8");
  assert.match(workerSrc, /from\s+"\.\.\/\.\.\/lib\/webai\.js"/, "worker.js must use shared ../../lib/webai.js");
  assert.match(workerSrc, /model:\s*"MongoDB\/mdbr-leaf-ir"/, "worker.js must pass literal MongoDB/mdbr-leaf-ir");
  assert.match(workerSrc, /dtype:\s*"q8"/, "worker.js must load q8");
  assert.match(workerSrc, /pooling:\s*"mean"/, "worker.js must use pooling: mean");
  assert.match(workerSrc, /normalize:\s*true/, "worker.js must use normalize: true");
  assert.match(workerSrc, /let opQueue = Promise\.resolve\(\)/, "worker.js must serialize via FIFO opQueue");
  assert.match(workerSrc, /loadingPromise/, "worker.js must coalesce concurrent loads");
  assert.match(workerSrc, /let loadEpoch = 0/, "worker.js must track loadEpoch");
  assert.match(workerSrc, /let disposeEpoch = 0/, "worker.js must track disposeEpoch");
  assert.match(
    workerSrc,
    /const reqDisposeEpoch = disposeEpoch;\s*enqueueOp\(/,
    "worker.js must capture reqDisposeEpoch synchronously before enqueueOp",
  );
  assert.match(
    workerSrc,
    /ensureLoaded[\s\S]*?const myLoadEpoch = loadEpoch;/,
    "embed() must capture myLoadEpoch after ensureLoaded()",
  );
  assert.match(workerSrc, /dispose\?\.\(\)/, "worker.js must call genuine pipe.dispose?.()");
  assert.match(workerSrc, /cancelledByEpoch/, "worker.js must suppress cancelledByEpoch errors");

  // All 5 HTML routes checks
  const routes = [
    { rel: "models/mdbr-leaf-ir/index.html", canonical: "https://webai.show/models/mdbr-leaf-ir/", hasUpload: true },
    { rel: "models/mdbr-leaf-ir/basics/index.html", canonical: "https://webai.show/models/mdbr-leaf-ir/basics/", hasUpload: false },
    { rel: "models/mdbr-leaf-ir/practical/index.html", canonical: "https://webai.show/models/mdbr-leaf-ir/practical/", hasUpload: true },
    { rel: "models/mdbr-leaf-ir/wild/index.html", canonical: "https://webai.show/models/mdbr-leaf-ir/wild/", hasUpload: false },
    { rel: "models/mdbr-leaf-ir/multi-model/index.html", canonical: "https://webai.show/models/mdbr-leaf-ir/multi-model/", hasUpload: false },
  ];

  const workerLines = workerSrc.split("\n");
  const coreLines = fs.readFileSync(path.join(MODEL_DIR, "leaf-core.mjs"), "utf8").split("\n");

  for (const { rel, canonical, hasUpload } of routes) {
    const fullPath = path.join(ROOT, rel);
    const html = fs.readFileSync(fullPath, "utf8");
    assert.ok(html.includes(`rel="canonical" href="${canonical}"`), `${rel} missing canonical URL`);
    assert.match(html, /<main[\s>]/, `${rel} missing <main> landmark`);
    assert.match(html, /<nav class="crumbs"/, `${rel} missing <nav class="crumbs">`);
    assert.match(html, /class="ladder-nav"/, `${rel} missing .ladder-nav`);
    assert.match(html, /createModelLoader\(/, `${rel} must use shared createModelLoader`);
    assert.match(html, /modelId:\s*"MongoDB\/mdbr-leaf-ir"/, `${rel} must pass literal MongoDB/mdbr-leaf-ir`);
    assert.match(html, /public\/styles\.css/, `${rel} must link public/styles.css`);
    assert.match(html, /classList\.toggle\("err"/, `${rel} must toggle .status.err visibly`);
    assert.match(html, /err\?\.isDisposed/, `${rel} must suppress err?.isDisposed to avoid Release err flash`);
    assert.match(html, /onDispose:/, `${rel} must wire onDispose`);
    assert.match(html, /pagehide/, `${rel} must clean up on pagehide`);
    assert.match(html, /min-block-size:\s*44px/, `${rel} must enforce >=44px height tap targets`);
    assert.match(html, /min-inline-size:\s*44px/, `${rel} must enforce >=44px width tap targets`);
    assert.doesNotMatch(html, /<span class="sc-badge">/, `${rel} decorative .sc-badge must include aria-hidden="true"`);
    if (hasUpload) {
      assert.match(html, /\.leaf-upload-label:focus-within/, `${rel} must style :focus-within on file upload`);
      assert.match(html, /\.leaf-upload-label:has\(input:focus-visible\)/, `${rel} must style :has(input:focus-visible) on file upload`);
    }
    for (const m of html.matchAll(/<style>([\s\S]*?)<\/style>/g)) {
      assert.doesNotMatch(m[1], /#[0-9a-fA-F]{3,8}\b/, `${rel} <style> must contain zero raw hex colors`);
    }

    // Exact Show the code data-lines checks
    const baseDir = path.dirname(fullPath);
    const panels = [...html.matchAll(/data-src="([^"]+)"\s+data-lines="(\d+)-(\d+)"/g)];
    assert.ok(panels.length >= 1, `${rel} must expose Show the code with data-lines`);
    for (const m of panels) {
      const targetFile = path.resolve(baseDir, m[1]);
      const lines = targetFile.endsWith("worker.js") ? workerLines : coreLines;
      const start = Number(m[2]);
      const end = Number(m[3]);
      assert.match(
        lines[start - 1],
        /^(?:export\s+)?(?:async\s+)?function\s+\w+\(/,
        `${rel} data-lines="${start}-${end}" start must open a function`,
      );
      assert.equal(lines[end - 1].trim(), "}", `${rel} data-lines="${start}-${end}" end must close with '}'`);
    }
  }

  // Multi-model dual loader & review-hardened staleness/header checks
  const multiHtml = fs.readFileSync(path.join(MODEL_DIR, "multi-model/index.html"), "utf8");
  assert.equal([...multiHtml.matchAll(/createModelLoader\(/g)].length, 2);
  assert.match(multiHtml, /modelId:\s*"Xenova\/ms-marco-MiniLM-L-6-v2"/);
  assert.match(multiHtml, /stage1Seq/);
  assert.match(multiHtml, /stage2Seq\s*\+=\s*1/);
  assert.match(multiHtml, /if \(!stage1Ready \|\| stage1Busy \|\| stage2Busy\) return null;/);
  assert.match(multiHtml, /snap\.seq !== lastStage1Snap\?\.seq/);
  assert.match(multiHtml, /clearBumpCanvas\(\)/);
  assert.match(multiHtml, /if \(!s1Aligned && !s2Aligned\) return;/);

  // Review blockers regression guards: narrow bump chart headers, 384-d vs 2_Dense honesty, Basics >=3 target split
  assert.match(clientSrc, /narrow \? "S1: LEAF" : "STAGE 1: LEAF BI-ENCODER"/);
  assert.match(clientSrc, /truncateTextToFit\(ctx, leftHeader, maxHeaderW\)/);
  const overviewHtml = fs.readFileSync(path.join(MODEL_DIR, "index.html"), "utf8");
  assert.match(overviewHtml, /2_Dense/);
  const basicsHtml = fs.readFileSync(path.join(MODEL_DIR, "basics/index.html"), "utf8");
  assert.match(basicsHtml, /passageLines\.length >= 3 \? \[0, 1\] : \[0\]/);

  // Validate conformance.json
  const conf = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(conf), [], "conformance.json must pass validateSuite");

  // Validate _questions.json when present
  const qPath = path.join(MODEL_DIR, "_questions.json");
  if (fs.existsSync(qPath)) {
    const q = JSON.parse(fs.readFileSync(qPath, "utf8"));
    assert.deepEqual(validateCritique(q), [], "_questions.json must pass validateCritique");
    const kinds = new Set((q.followUpGoals || []).map((g) => g.kind));
    assert.ok(kinds.has("additive-demo") && kinds.has("targeted-fix"), "_questions.json must include additive-demo and targeted-fix followUpGoals");
  }
});
