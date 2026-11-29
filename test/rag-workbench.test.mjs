// Unit and structural contract tests for /showcases/rag-workbench/
// (Local Hybrid Search & Rerank Workbench: BM25 + all-MiniLM-L6-v2 + MS MARCO MiniLM-L-6-v2).
// Browser-free, network-free.

import { test } from "node:test";
import assert from "node:assert/strict";
import { existsSync, readdirSync, readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

import {
  chunkText,
  computeCorpusSignature,
  computeKendallTau,
  computeTopKOverlap,
  CORPORA,
  cosineSimilarity,
  EMBED_MODEL_ID,
  escapeCsvField,
  fitPca2D,
  formatBenchmarkCsv,
  formatBenchmarkJson,
  formatBenchmarkMarkdown,
  formatDeltaLabel,
  fuseRankings,
  getCorpusById,
  hitTestConstellation,
  parseUploadedCorpus,
  projectConstellationLayout,
  RERANK_MODEL_ID,
  scoreBm25,
  tokenize,
} from "../showcases/rag-workbench/workbench-core.mjs";
import {
  EmbedStageClient,
  isDisposedError,
  RERANK_BATCH_SIZE,
  rerankAllChunksInBatches,
  RerankStageClient,
} from "../showcases/rag-workbench/workbench.js";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");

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
      for (const fn of [...(listeners.get(type) || [])]) fn(payload);
    },
  };
}

function parseWebpDimensions(buf) {
  assert.equal(buf.subarray(0, 4).toString("ascii"), "RIFF", "thumbnail must have RIFF header");
  assert.equal(buf.subarray(8, 12).toString("ascii"), "WEBP", "thumbnail must have WEBP signature");
  const chunk = buf.subarray(12, 16).toString("ascii");
  if (chunk === "VP8 ") {
    return {
      width: buf.readUInt16LE(26) & 0x3fff,
      height: buf.readUInt16LE(28) & 0x3fff,
    };
  }
  if (chunk === "VP8L") {
    const bits = buf.readUInt32LE(21);
    return {
      width: (bits & 0x3fff) + 1,
      height: ((bits >> 14) & 0x3fff) + 1,
    };
  }
  if (chunk === "VP8X") {
    return {
      width: (buf[24] | (buf[25] << 8) | (buf[26] << 16)) + 1,
      height: (buf[27] | (buf[28] << 8) | (buf[29] << 16)) + 1,
    };
  }
  throw new Error(`Unsupported WebP chunk type: ${chunk}`);
}

test("all 4 curated corpora are well-structured with policy-clauses default and distinct clusters", () => {
  assert.equal(CORPORA.length, 4);
  assert.equal(CORPORA[0].id, "policy-clauses", "default initial corpus must be policy-clauses to match thumbnail");
  const ids = new Set();
  for (const corpus of CORPORA) {
    assert.ok(!ids.has(corpus.id), `duplicate corpus id: ${corpus.id}`);
    ids.add(corpus.id);
    assert.ok(corpus.chunks.length >= 10, `${corpus.id} must have >=10 chunks`);
    assert.ok(corpus.queries.length >= 3, `${corpus.id} must have >=3 curated queries`);
    assert.equal(getCorpusById(corpus.id).id, corpus.id);
    const clusters = new Set(corpus.chunks.map((c) => c.cluster));
    assert.ok(clusters.size >= 3, `${corpus.id} should span >=3 topical clusters`);
    const chunkIds = new Set(corpus.chunks.map((c) => c.id));
    assert.equal(chunkIds.size, corpus.chunks.length, `${corpus.id} chunk IDs must be unique`);
  }

  // Full corpus signature detects title-only edits and same-length edits past char 24
  const baseChunk = {
    id: "C1",
    title: "Original Title",
    text: "012345678901234567890123456789 alpha payload",
  };
  const editedTail = {
    ...baseChunk,
    text: "012345678901234567890123456789 omega payload",
  };
  const editedTitle = { ...baseChunk, title: "Modified Title" };
  assert.equal(baseChunk.text.length, editedTail.text.length);
  assert.notEqual(
    computeCorpusSignature("custom", [baseChunk]),
    computeCorpusSignature("custom", [editedTail]),
    "same-length edits past char 24 must invalidate corpus embedding cache",
  );
  assert.notEqual(
    computeCorpusSignature("custom", [baseChunk]),
    computeCorpusSignature("custom", [editedTitle]),
    "title-only edits must invalidate corpus embedding cache",
  );
});

test("chunkText and parseUploadedCorpus handle Markdown sections, overlap, unbroken tokens, JSON, and 48-chunk cap", () => {
  const md = [
    "# Rendering Pipeline",
    "External stylesheets block initial pixel painting until CSSOM finishes parsing. " +
      "Deferring non-critical rules keeps first contentful paint fast. " +
      "Inline critical CSS trims round trips on mobile networks. " +
      "Preload hints help the browser fetch key assets earlier.",
    "",
    "# Worker Offloading",
    "Moving ONNX tensor passes into dedicated Web Workers protects INP responsiveness.",
  ].join("\n");

  const { chunks, truncatedCount } = chunkText(md, { maxChars: 160, overlapChars: 32 });
  assert.equal(truncatedCount, 0);
  assert.ok(chunks.length >= 3, "long section must split into multiple chunks");
  assert.equal(chunks[0].section, "Rendering Pipeline");
  assert.equal(chunks[chunks.length - 1].section, "Worker Offloading");
  assert.ok(chunks.some((c) => c.hasOverlap), "continuation chunks must record overlap");
  assert.ok(chunks.every((c) => c.charLength <= 165 && c.text.length > 0));

  // Unbroken 300-char token must terminate cleanly without infinite loop
  const unbroken = chunkText("a".repeat(300), { maxChars: 100, overlapChars: 20 });
  assert.ok(unbroken.chunks.length >= 3 && unbroken.chunks.length <= 6);

  // Empty text -> empty chunks
  assert.deepEqual(chunkText("   \n\n  "), { chunks: [], truncatedCount: 0 });

  // Cap enforcement
  const many = Array.from({ length: 60 }, (_, i) => `Paragraph number ${i + 1} with distinct words.`).join("\n\n");
  const capped = chunkText(many, { maxChars: 200, overlapChars: 0, maxChunks: 48 });
  assert.equal(capped.chunks.length, 48);
  assert.equal(capped.truncatedCount, 12);

  // JSON upload parsing
  const jsonParsed = parseUploadedCorpus(
    "kb.json",
    JSON.stringify({
      title: "Support KB",
      query: "how do refunds work?",
      chunks: [
        { id: "KB-1", title: "Refunds", cluster: "Billing", text: "Refunds are issued within 14 days." },
        { text: "Invoices are archived for seven years." },
      ],
    }),
  );
  assert.equal(jsonParsed.format, "json");
  assert.equal(jsonParsed.title, "Support KB");
  assert.equal(jsonParsed.suggestedQuery, "how do refunds work?");
  assert.equal(jsonParsed.chunks.length, 2);
  assert.equal(jsonParsed.chunks[0].id, "KB-1");

  assert.throws(() => parseUploadedCorpus("bad.json", "{not-json"), /Invalid JSON/);
});

test("scoreBm25 ranks rare exact lexical hits higher, tracks matchedTerms, and breaks ties deterministically", () => {
  const chunks = [
    { id: "C1", title: "CSSOM Blocking", text: "Stylesheets delay rendering until parsed." },
    { id: "C2", title: "Paint Worklets", text: "After HTML arrives the first paint worklet draws gradients." },
    { id: "C3", title: "Networking", text: "QUIC handles connection migration over UDP." },
  ];
  const res = scoreBm25("why does the first paint stall even after HTML arrives?", chunks);
  assert.ok(res.queryTokens.includes("paint"));
  assert.ok(res.queryTokens.includes("html"));
  assert.equal(res.orderedIndices[0], 1, "C2 shares multiple query terms and must rank #1 in BM25");
  assert.ok(res.results[1].score > res.results[0].score);
  assert.ok(res.results[1].matchedTerms.includes("paint"));
  assert.equal(res.results[2].score, 0);

  // Stopword-only query (0 non-stop words) falls back to keeping stop-words on BOTH query and documents
  assert.deepEqual(tokenize("to be or is it", { removeStopWords: true }), []);
  assert.equal(tokenize("to be or is it", { removeStopWords: false }).length, 5);
  const stopChunks = [
    { id: "S1", title: "Soliloquy", text: "To be or is it that way." },
    { id: "S2", title: "Unrelated", text: "Rust compiles cleanly." },
  ];
  const stopRes = scoreBm25("to be or is it", stopChunks);
  assert.equal(stopRes.results.length, 2);
  assert.equal(stopRes.orderedIndices[0], 0, "stopword-only query must match document containing those stop-words");
  assert.ok(stopRes.results[0].score > 0, `expected positive BM25 score on stopword fallback, got ${stopRes.results[0].score}`);
  assert.ok(stopRes.results[0].matchedTerms.includes("to"));
  assert.ok(stopRes.results[0].matchedTerms.includes("be"));
  assert.equal(stopRes.results[1].score, 0);
  assert.deepEqual(scoreBm25("test", []).results, []);
});

test("fitPca2D is deterministic, orthonormal, and projects out-of-sample query vectors into the exact same basis", () => {
  // Synthetic 6x16 unit embeddings spanning 3 clear clusters
  const raw = [
    [1, 0.2, 0, 0, 0.1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0.95, 0.3, 0.05, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 1, 0.25, 0, 0.1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0.05, 0, 0.96, 0.2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 1, 0.3, 0.1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0.94, 0.35, 0, 0.1, 0, 0, 0, 0, 0, 0, 0, 0],
  ];
  const normalize = (v) => {
    const n = Math.hypot(...v);
    return v.map((x) => x / n);
  };
  const embeddings = raw.map(normalize);

  const pcaA = fitPca2D(embeddings, embeddings[2]);
  const pcaB = fitPca2D(embeddings, embeddings[2]);

  // 100% deterministic across runs
  assert.deepEqual(pcaA.points, pcaB.points);
  assert.deepEqual(pcaA.queryPoint, pcaB.queryPoint);

  // Orthonormal principal axes
  const [e1, e2] = pcaA.basis;
  const norm1 = Math.hypot(...e1);
  const norm2 = Math.hypot(...e2);
  let dot12 = 0;
  for (let i = 0; i < e1.length; i++) dot12 += e1[i] * e2[i];
  assert.ok(Math.abs(norm1 - 1) < 1e-6, `e1 norm must be 1, got ${norm1}`);
  assert.ok(Math.abs(norm2 - 1) < 1e-6, `e2 norm must be 1, got ${norm2}`);
  assert.ok(Math.abs(dot12) < 1e-6, `e1·e2 must be 0, got ${dot12}`);

  // Query identical to embeddings[2] must land at exact points[2] coordinates
  assert.ok(Math.abs(pcaA.queryPoint.x - pcaA.points[2].x) < 1e-6);
  assert.ok(Math.abs(pcaA.queryPoint.y - pcaA.points[2].y) < 1e-6);

  // Explained variance strictly in (0, 1] and PC1 >= PC2
  assert.ok(pcaA.explained[0] >= pcaA.explained[1]);
  assert.ok(pcaA.explained[2] > 0.7 && pcaA.explained[2] <= 1.0001);

  // Edge cases: empty, single point, identical points
  assert.equal(fitPca2D([]).points.length, 0);
  assert.equal(fitPca2D([[1, 0]]).points.length, 1);
  const same = fitPca2D([[1, 0], [1, 0]], [1, 0]);
  assert.deepEqual(same.points, [{ x: 0, y: 0 }, { x: 0, y: 0 }]);

  // Cosine similarity sanity
  assert.ok(Math.abs(cosineSimilarity([1, 0], [1, 0]) - 1) < 1e-9);
  assert.ok(Math.abs(cosineSimilarity([1, 0], [0, 1])) < 1e-9);
});

test("fuseRankings computes exact RRF, Linear alpha blend, rank deltas, Kendall tau, and rescue/decoy highlights", () => {
  const chunks = [
    { id: "A", title: "True Answer", section: "S1", cluster: "C1", text: "Semantic answer" },
    { id: "B", title: "Lexical Decoy", section: "S2", cluster: "C2", text: "Decoy words" },
    { id: "C", title: "Moderate Hit", section: "S3", cluster: "C1", text: "Partial match" },
    { id: "D", title: "Unrelated", section: "S4", cluster: "C3", text: "Noise" },
  ];
  const bm25Results = [
    { score: 0.4, matchedTerms: [] },       // A: BM25 #3
    { score: 5.2, matchedTerms: ["decoy"] }, // B: BM25 #1
    { score: 2.1, matchedTerms: ["match"] }, // C: BM25 #2
    { score: 0.0, matchedTerms: [] },       // D: BM25 #4
  ];
  const denseScores = [0.85, 0.35, 0.62, 0.12]; // Dense order: A(#1), C(#2), B(#3), D(#4)
  const rerankByIndex = [
    { idx: 0, logit: 7.4, prob: 0.999 },  // A: Rerank #1 (BM25 #3 -> #1, +2)
    { idx: 1, logit: -4.2, prob: 0.015 }, // B: Rerank #4 (BM25 #1 -> #4, -3)
    { idx: 2, logit: 2.1, prob: 0.891 },  // C: Rerank #2 (BM25 #2 -> #2, 0)
    { idx: 3, logit: -3.5, prob: 0.029 }, // D: Rerank #3 (BM25 #4 -> #3, +1)
  ];

  // 1. RRF mode with alpha=0.8 (strongly dense) puts A at #1
  const rrf = fuseRankings({ chunks, bm25Results, denseScores, rerankByIndex, mode: "rrf", alpha: 0.8, rrfK: 60 });
  assert.equal(rrf.orders.bm25[0], 1);
  assert.equal(rrf.orders.dense[0], 0);
  assert.equal(rrf.orders.rerank[0], 0);
  assert.equal(rrf.orders.hybrid[0], 0);

  // Exact deltas
  assert.equal(rrf.rows[0].deltaBm25ToDense, 2);
  assert.equal(rrf.rows[0].deltaBm25ToRerank, 2);
  assert.equal(rrf.rows[1].deltaBm25ToRerank, -3);
  assert.equal(formatDeltaLabel(2), "+2");
  assert.equal(formatDeltaLabel(-3), "-3");
  assert.equal(formatDeltaLabel(0), "0");

  // Biggest rescue & biggest demotion
  assert.equal(rrf.metrics.biggestRescue?.id, "A");
  assert.equal(rrf.metrics.biggestRescue?.delta, 2);
  assert.equal(rrf.metrics.biggestDemotion?.id, "B");
  assert.equal(rrf.metrics.biggestDemotion?.delta, -3);

  // 2. Linear alpha=0.0 matches BM25 order; alpha=1.0 matches Dense order
  const pureLex = fuseRankings({ chunks, bm25Results, denseScores, mode: "alpha", alpha: 0 });
  assert.deepEqual(pureLex.orders.hybrid, pureLex.orders.bm25);
  const pureDense = fuseRankings({ chunks, bm25Results, denseScores, mode: "alpha", alpha: 1 });
  assert.deepEqual(pureDense.orders.hybrid, pureDense.orders.dense);

  // 3. Kendall's tau exact bounds + Top-K overlap
  assert.equal(computeKendallTau([1, 2, 3, 4], [1, 2, 3, 4]), 1);
  assert.equal(computeKendallTau([1, 2, 3, 4], [4, 3, 2, 1]), -1);
  const overlap = computeTopKOverlap([1, 2, 0, 3], [0, 2, 3, 1], 3);
  assert.equal(overlap.shared, 2);

  // 4. Layout & hit testing
  const pca = fitPca2D([[1, 0], [0, 1], [-1, 0], [0, -1]], [0.8, 0.2]);
  const layout = projectConstellationLayout(pca, 560, 420);
  assert.equal(layout.nodes.length, 4);
  assert.ok(layout.queryNode);
  const hit = hitTestConstellation(layout.nodes[1].cx + 2, layout.nodes[1].cy - 1, layout.nodes);
  assert.equal(hit?.index, 1);
  assert.equal(hitTestConstellation(0, 0, layout.nodes, { maxRadius: 5 }), null);
});

test("benchmark exporters stamp evaluated query/corpus and neutralize CSV formula injection strictly", () => {
  // Strict formula injection regex: /^[\t\r\n ]*[=+\-@]|^[\t\r\n]/
  assert.equal(escapeCsvField("=SUM(A1:A5)"), "'=SUM(A1:A5)");
  assert.equal(escapeCsvField(" =SUM(A1)"), "' =SUM(A1)");
  assert.equal(escapeCsvField("  +1+cmd|calc"), "'  +1+cmd|calc");
  assert.equal(escapeCsvField("-cmd|' /C calc'!A0"), "'-cmd|' /C calc'!A0");
  assert.equal(escapeCsvField("@SUM(1+1)"), "'@SUM(1+1)");
  assert.equal(escapeCsvField("\t=1+1"), "'\t=1+1");
  assert.equal(escapeCsvField("\n=1+1"), "\"'\n=1+1\"");
  assert.equal(escapeCsvField("\rcr"), "\"'\rcr\"");
  assert.equal(escapeCsvField('Quote "A", comma'), '"Quote ""A"", comma"');
  // Numeric primitives pass cleanly as numbers
  assert.equal(escapeCsvField(-4.25), "-4.25");
  assert.equal(escapeCsvField(3), "3");

  const chunks = [
    { id: "C1", title: "Alpha | Beta", section: "S", cluster: "Net", text: "=EVIL(1) payload" },
    { id: "C2", title: "Gamma", section: "S", cluster: "DB", text: "Safe text" },
  ];
  const bm25 = scoreBm25("=cmd|calc query", chunks);
  const fused = fuseRankings({
    chunks,
    bm25Results: bm25.results,
    denseScores: [0.8, 0.2],
    rerankByIndex: [
      { idx: 0, logit: 4.5, prob: 0.989 },
      { idx: 1, logit: -2.1, prob: 0.109 },
    ],
  });
  const snapshot = {
    evaluatedAt: "2026-11-28T20:30:00.000Z",
    corpusId: "test",
    corpusTitle: "Test Corpus",
    isCustom: false,
    query: "=cmd|calc query",
    fusionMode: "rrf",
    alpha: 0.6,
    rrfK: 60,
    includeRerankInHybrid: false,
    timingsMs: { bm25: 0.4, embed: 42, rerank: 58 },
    embedCacheHit: false,
    pca: null,
    ...fused,
  };

  const md = formatBenchmarkMarkdown(snapshot);
  assert.match(md, /# Local Hybrid RAG Retrieval Benchmark/);
  assert.match(md, /Alpha \\\| Beta/, "pipes must be escaped in Markdown tables");
  assert.match(md, /Evaluated Query:/);

  const csv = formatBenchmarkCsv(snapshot);
  const csvRows = csv.split("\r\n");
  assert.equal(csvRows.length, 3);
  assert.ok(csvRows[1].startsWith("'=cmd|calc query,"), "evaluated query formula must be neutralized");
  assert.match(csvRows[1], /'=EVIL\(1\) payload/, "passage text formula must be neutralized");

  const parsed = JSON.parse(formatBenchmarkJson(snapshot));
  assert.equal(parsed.schema, "webai.rag-workbench.v1");
  assert.equal(parsed.models.biEncoder, EMBED_MODEL_ID);
  assert.equal(parsed.models.crossEncoder, RERANK_MODEL_ID);
  assert.equal(parsed.query, "=cmd|calc query");
  assert.equal(parsed.rankings.length, 2);

  // When Stage 2 has NOT run, exporters must never claim + Cross-Encoder even if includeRerankInHybrid is true
  const noRerankFused = fuseRankings({
    chunks,
    bm25Results: bm25.results,
    denseScores: [0.8, 0.2],
    rerankByIndex: null,
    includeRerankInHybrid: true,
  });
  const noRerankSnap = { ...snapshot, ...noRerankFused, includeRerankInHybrid: true };
  assert.doesNotMatch(formatBenchmarkMarkdown(noRerankSnap), /\+ Cross-Encoder/);
  assert.equal(JSON.parse(formatBenchmarkJson(noRerankSnap)).fusion.includeRerankInHybrid, false);
});

test("rerankAllChunksInBatches scores all 48 chunks honestly across FIFO batches with zero synthetic logits", async () => {
  assert.equal(RERANK_BATCH_SIZE, 32);
  const workers = [];
  const client = new RerankStageClient({
    workerFactory: () => {
      const w = createFakeWorker();
      workers.push(w);
      return w;
    },
  });

  const loadP = client.load();
  workers[0].emit("message", { data: { type: "ready", device: "wasm" } });
  await loadP;

  // Build a 48-chunk custom corpus (exceeds 32 -> requires 2 sequential batches: 32 + 16)
  const chunks48 = Array.from({ length: 48 }, (_, i) => ({
    id: `CH-${String(i + 1).padStart(2, "0")}`,
    title: `Section ${i + 1}`,
    text: `Passage body number ${i + 1}`,
  }));

  // Auto-respond asynchronously to each FIFO run message with deterministic distinct real logits
  const origPost = workers[0].postMessage.bind(workers[0]);
  const batchSizes = [];
  workers[0].postMessage = (msg) => {
    origPost(msg);
    if (msg.type === "run") {
      batchSizes.push(msg.passages.length);
      queueMicrotask(() => {
        const results = msg.passages.map((passage, idx) => {
          const logit = Number(((batchSizes.length * 10 - idx * 0.25)).toFixed(3));
          return { idx, passage, logit, prob: 1 / (1 + Math.exp(-logit)) };
        });
        workers[0].emit("message", {
          data: { type: "result", id: msg.id, query: msg.query, results, ms: 42 },
        });
      });
    }
  };

  const out = await rerankAllChunksInBatches(client, "test query", chunks48);
  assert.deepEqual(batchSizes, [32, 16], "48 chunks must run as 2 sequential batches of 32 and 16");
  assert.equal(out.batches, 2);
  assert.equal(out.scoredCount, 48);
  assert.equal(out.ms, 84);
  assert.equal(out.byIndex.length, 48);
  for (let i = 0; i < 48; i++) {
    assert.equal(out.byIndex[i].idx, i);
    assert.ok(Number.isFinite(out.byIndex[i].logit), `chunk ${i} must have a finite real logit`);
    assert.notEqual(out.byIndex[i].logit, -15, `chunk ${i} must never receive a fabricated -15 fallback logit`);
  }
  // Verify tail chunks (32..47) received batch #2's real scores (~20 down to 16.25)
  assert.equal(out.byIndex[32].logit, 20);
  assert.equal(out.byIndex[47].logit, 16.25);

  await client.dispose();
});

test("EmbedStageClient and RerankStageClient enforce strict FIFO serialization, coalesced load, error teardown, and DISPOSED lifecycle", async () => {
  // 1. EmbedStageClient
  const eWorkers = [];
  const embed = new EmbedStageClient({
    workerFactory: () => {
      const w = createFakeWorker();
      eWorkers.push(w);
      return w;
    },
  });

  // Coalesced load()
  const el1 = embed.load();
  const el2 = embed.load();
  assert.equal(eWorkers.length, 1);
  assert.equal(eWorkers[0].posted.filter((m) => m.type === "load").length, 1);

  // Load-phase worker { type: "error" } (no id) terminates worker so Retry spawns a clean worker
  eWorkers[0].emit("message", { data: { type: "error", message: "Network offline during ONNX fetch" } });
  await assert.rejects(el1, /Network offline/);
  await assert.rejects(el2, /Network offline/);
  assert.equal(eWorkers[0].terminated, true);
  assert.equal(embed.worker, null);

  // Retry spawns worker #2; stale events from worker #1 are ignored
  const el3 = embed.load();
  assert.equal(eWorkers.length, 2);
  eWorkers[0].emit("error", { message: "late stale crash" });
  assert.equal(embed.worker, eWorkers[1]);
  eWorkers[1].emit("message", { data: { type: "ready", device: "wasm" } });
  const eInfo = await el3;
  assert.equal(eInfo.modelId, EMBED_MODEL_ID);
  assert.equal(embed.ready, true);

  // Ready load() posts zero extra messages
  await embed.load();
  assert.equal(eWorkers[1].posted.filter((m) => m.type === "load").length, 1);

  // Strict FIFO serialization of concurrent embed() calls
  const er1 = embed.embed(["first"]);
  const er2 = embed.embed(["second"]);
  const runsBefore = eWorkers[1].posted.filter((m) => m.type === "run");
  assert.equal(runsBefore.length, 1, "only ONE run may be in-flight on worker");
  assert.deepEqual(runsBefore[0].texts, ["first"]);

  // Per-id error rejects #1 and drains #2 cleanly without killing the worker
  eWorkers[1].emit("message", { data: { type: "error", id: runsBefore[0].id, message: "Bad input" } });
  await assert.rejects(er1, /Bad input/);
  const runsAfter = eWorkers[1].posted.filter((m) => m.type === "run");
  assert.equal(runsAfter.length, 2);
  assert.deepEqual(runsAfter[1].texts, ["second"]);

  // Queue #3 while #2 is in-flight, then dispose() -> immediate terminate + DISPOSED error code
  const er3 = embed.embed(["third"]);
  const seqBefore = embed.disposeSeq;
  await embed.dispose();
  assert.equal(embed.disposeSeq, seqBefore + 1);
  assert.equal(eWorkers[1].terminated, true);
  assert.equal(embed.ready, false);
  await assert.rejects(er2, (err) => isDisposedError(err));
  await assert.rejects(er3, (err) => isDisposedError(err));

  // 2. RerankStageClient
  const rWorkers = [];
  const rerank = new RerankStageClient({
    workerFactory: () => {
      const w = createFakeWorker();
      rWorkers.push(w);
      return w;
    },
  });

  const rl1 = rerank.load();
  const rl2 = rerank.load();
  assert.equal(rWorkers.length, 1);
  assert.equal(rWorkers[0].posted.filter((m) => m.type === "load").length, 1);

  // messageerror terminates and rejects
  rWorkers[0].emit("messageerror", {});
  await assert.rejects(rl1, /unreadable message/);
  await assert.rejects(rl2, /unreadable message/);
  assert.equal(rWorkers[0].terminated, true);

  // Retry succeeds; stale worker #1 error ignored
  const rl3 = rerank.load();
  rWorkers[0].emit("messageerror", {});
  assert.equal(rerank.worker, rWorkers[1]);
  rWorkers[1].emit("message", { data: { type: "ready", device: "wasm" } });
  const rInfo = await rl3;
  assert.equal(rInfo.modelId, RERANK_MODEL_ID);

  // Strict FIFO serialization
  const rr1 = rerank.rerank("q1", ["p1"]);
  const rr2 = rerank.rerank("q2", ["p2"]);
  const rRunsBefore = rWorkers[1].posted.filter((m) => m.type === "run");
  assert.equal(rRunsBefore.length, 1);
  assert.equal(rRunsBefore[0].query, "q1");

  rWorkers[1].emit("message", {
    data: { type: "result", id: rRunsBefore[0].id, query: "q1", results: [{ idx: 0, logit: 2.5, prob: 0.92 }], ms: 15 },
  });
  const res1 = await rr1;
  assert.equal(res1.ms, 15);
  const rRunsAfter = rWorkers[1].posted.filter((m) => m.type === "run");
  assert.equal(rRunsAfter.length, 2);
  assert.equal(rRunsAfter[1].query, "q2");

  // Dispose mid-flight rejects with DISPOSED error and terminates immediately
  await rerank.dispose();
  assert.equal(rWorkers[1].terminated, true);
  await assert.rejects(rr2, (err) => isDisposedError(err));
});

test("showcases/rag-workbench/ enforces design tokens, exact data-lines, reused workers, a11y, canonical URL, and 3:2 WebP thumbnail", () => {
  const dir = join(ROOT, "showcases/rag-workbench");
  const files = readdirSync(dir);
  assert.ok(!files.includes("worker.js"), "must reuse existing model workers rather than duplicating worker.js");

  const html = readFileSync(join(dir, "index.html"), "utf8");
  const js = readFileSync(join(dir, "workbench.js"), "utf8");
  const core = readFileSync(join(dir, "workbench-core.mjs"), "utf8");

  assert.match(html, /rel="canonical" href="https:\/\/webai\.show\/showcases\/rag-workbench\/"/);
  assert.match(html, /<main[\s>]/, "index.html must include <main> landmark");
  assert.match(html, /class="skip-link/, "index.html must include a skip link");
  assert.match(html, /min-block-size:\s*44px/, "index.html must enforce >=44px tap targets");
  assert.match(html, /lib\/show-code\.js/, "index.html must wire lib/show-code.js");
  assert.match(html, /id="engine-models"/, "index.html must include quiet Engine & Local Models section");
  assert.match(html, /<div data-model-pack><\/div>/, "index.html must include explicit model-pack mount");
  assert.ok(
    html.indexOf('id="queryInput"') < html.indexOf('id="engine-models"'),
    "Query workspace must precede Engine & Local Models section",
  );
  assert.ok(
    html.indexOf("<div data-model-pack></div>") < html.indexOf('id="loader-embed"'),
    "Model pack mount must precede individual loader slots",
  );

  // Zero raw hex anywhere in <style>
  for (const m of html.matchAll(/<style>([\s\S]*?)<\/style>/g)) {
    assert.doesNotMatch(
      m[1],
      /#[0-9a-fA-F]{3,8}\b/,
      "showcases/rag-workbench/index.html <style> must use design-system tokens only (zero raw hex)",
    );
  }

  // Reused workers, exact cache-key modelIds, Promise.allSettled, onDispose, pagehide, zero innerHTML
  assert.match(js, /createModelLoader\(/);
  assert.match(js, /\.\.\/\.\.\/models\/minilm-embeddings\/worker\.js/);
  assert.match(js, /\.\.\/\.\.\/models\/ms-marco-reranker\/worker\.js/);
  assert.match(core, /EMBED_MODEL_ID\s*=\s*"Xenova\/all-MiniLM-L6-v2"/);
  assert.match(core, /RERANK_MODEL_ID\s*=\s*"Xenova\/ms-marco-MiniLM-L-6-v2"/);
  assert.match(js, /Promise\.allSettled/);
  assert.match(js, /onDispose:/);
  assert.match(js, /pagehide/);
  assert.doesNotMatch(js, /\.innerHTML\s*=/, "workbench.js must never assign innerHTML");
  assert.doesNotMatch(js, /logit:\s*-15\b/, "workbench.js must never fabricate synthetic -15 reranker logits");

  // Verify exact complete-function/class data-lines boundaries on every show-code disclosure
  const fileLineMap = {
    "./workbench-core.mjs": core.split("\n"),
    "./workbench.js": js.split("\n"),
  };
  const showCodeMatches = [
    ...html.matchAll(/<details[^>]*class="show-code"[^>]*data-src="([^"]+)"[^>]*data-lines="(\d+)-(\d+)"/gs),
  ];
  assert.ok(showCodeMatches.length >= 2, "index.html must include Show the code panels with data-lines");
  for (const [, src, startStr, endStr] of showCodeMatches) {
    const lines = fileLineMap[src];
    assert.ok(lines, `unexpected show-code data-src: ${src}`);
    const startIdx = Number(startStr) - 1;
    const endIdx = Number(endStr) - 1;
    assert.match(
      lines[startIdx],
      /^export (function|class) /,
      `${src}:${startStr} must start on exported function/class header`,
    );
    assert.equal(lines[endIdx].trim(), "}", `${src}:${endStr} must finish on closing brace`);
  }

  // Thumbnail exists, valid WebP, exact 3:2 aspect ratio (1080x720)
  const thumbPath = join(ROOT, "showcases/thumbs/rag-workbench.webp");
  assert.ok(existsSync(thumbPath), "showcases/thumbs/rag-workbench.webp must exist");
  const thumbBuf = readFileSync(thumbPath);
  const dims = parseWebpDimensions(thumbBuf);
  assert.equal(dims.width, 1080, `thumbnail width must be 1080px, got ${dims.width}`);
  assert.equal(dims.height, 720, `thumbnail height must be 720px, got ${dims.height}`);
  assert.ok(
    thumbBuf.byteLength > 8_000 && thumbBuf.byteLength < 250_000,
    `unexpected thumbnail size: ${thumbBuf.byteLength} bytes`,
  );
});
