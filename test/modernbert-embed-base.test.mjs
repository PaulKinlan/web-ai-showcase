// Unit, worker-lifecycle, formula-safe export, static-invariant, NON_LITERAL_STAGE_PATTERNS, Show-the-code
// boundary, and conformance/critique schema tests for models/modernbert-embed-base/.
import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  BASICS_PRESETS,
  buildNeedleDocument,
  buildPolicyCorpus,
  compareClipVsFull,
  computeMrlRetentionCurve,
  computeRankShifts,
  computeRetrievalMargin,
  CONTEXT_CAP_OPTIONS,
  CORPORATE_PREAMBLE,
  cosineMatrix,
  cosineSimilarity,
  countNonFinite,
  DEFAULT_BROWSER_CAP,
  defaultRelevantIndices,
  DOCUMENT_PREFIX,
  EMBEDDING_DIM,
  escapeCsvCell,
  evaluateBatchQueries,
  findNearDuplicatePairs,
  fitPca2D,
  formatBytes,
  formatDocumentText,
  formatExportCsv,
  formatExportJson,
  formatQueryText,
  l2Norm,
  LICENSE_SPDX,
  MAX_CONTEXT_TOKENS,
  meanPoolHidden,
  MEASURED_8192_ERROR,
  MRL_DIMS,
  mrlStorage,
  MULTIMODEL_PRESETS,
  NEEDLE_PRESETS,
  ONNX_FILE,
  ONNX_REPO,
  OVERVIEW_PRESETS,
  parseUploadedDocuments,
  POLICY_FINDER_QUERIES,
  projectPca2D,
  QUERY_PREFIX,
  rankByQuery,
  RERANKER_MODEL,
  RERANKER_SIZE_MB,
  splitDocuments,
  stripTaskPrefix,
  summarizeVector,
  topKOverlap,
  TOPIC_MAP_PRESETS,
  truncateMrl,
  UPSTREAM_MODEL,
  WASM_BYTES,
  WASM_DTYPE,
  WASM_MEASURED_CEILING,
  WASM_SIZE_MB,
} from "../models/modernbert-embed-base/modernbert-core.mjs";
import { ModernBertEmbedEngine, MsMarcoRerankerClient } from "../models/modernbert-embed-base/modernbert.js";
import { computeSuiteHash, validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");
const MODEL_DIR = path.join(ROOT, "models", "modernbert-embed-base");

test("metadata constants are grounded in the real model card + Hub file listing", () => {
  assert.equal(UPSTREAM_MODEL, "nomic-ai/modernbert-embed-base");
  assert.equal(ONNX_REPO, "nomic-ai/modernbert-embed-base");
  assert.equal(ONNX_FILE, "onnx/model_quantized.onnx");
  assert.equal(WASM_BYTES, 150_336_419);
  assert.equal(WASM_SIZE_MB, 150.34);
  assert.equal(Math.round(WASM_BYTES / 1e4) / 100, WASM_SIZE_MB);
  assert.equal(WASM_DTYPE, "q8");
  assert.equal(LICENSE_SPDX, "Apache-2.0");
  assert.equal(EMBEDDING_DIM, 768);
  assert.equal(MAX_CONTEXT_TOKENS, 8192);
  assert.equal(QUERY_PREFIX, "search_query: ");
  assert.equal(DOCUMENT_PREFIX, "search_document: ");
  assert.deepEqual(MRL_DIMS, [64, 128, 256, 512, 768]);
  assert.equal(WASM_MEASURED_CEILING, 4096);
  assert.ok(CONTEXT_CAP_OPTIONS.every((c) => c <= WASM_MEASURED_CEILING));
  assert.ok(CONTEXT_CAP_OPTIONS.includes(DEFAULT_BROWSER_CAP));
  assert.equal(MEASURED_8192_ERROR, "314398768");
  assert.equal(RERANKER_MODEL, "Xenova/ms-marco-MiniLM-L-6-v2");
  assert.equal(RERANKER_SIZE_MB, 23.1);
});

test("task prefixes are applied idempotently and can be ablated", () => {
  assert.equal(formatQueryText("What is TSNE?"), "search_query: What is TSNE?");
  assert.equal(formatQueryText("search_query: What is TSNE?"), "search_query: What is TSNE?");
  assert.equal(formatQueryText("What is TSNE?", false), "What is TSNE?");
  assert.equal(formatDocumentText("  TSNE is an algorithm.  "), "search_document: TSNE is an algorithm.");
  assert.equal(formatDocumentText("search_document: x", false), "x");
  assert.equal(stripTaskPrefix("search_query:   hi"), "hi");
  assert.equal(formatQueryText("   "), "");
});

test("masked mean pooling, L2 norm, MRL truncation, cosine matrix and summaries are exact", () => {
  // [1, 3, 2] hidden states with the last token masked out
  const data = new Float32Array([3, 4, 1, 0, 100, 100]);
  const pooled = meanPoolHidden(data, [1, 3, 2], [1, 1, 0]);
  assert.equal(pooled.tokens, 2);
  assert.deepEqual(Array.from(pooled.pooled), [2, 2]);
  assert.ok(Math.abs(pooled.norm - Math.SQRT2 * 2) < 1e-6);
  assert.ok(Math.abs(l2Norm(pooled.vector) - 1) < 1e-6);

  const v = new Float32Array(768).map((_, i) => (i < 64 ? 1 : 0.01));
  const t64 = truncateMrl(v, 64);
  assert.equal(t64.length, 64);
  assert.ok(Math.abs(l2Norm(t64) - 1) < 1e-6);
  assert.equal(truncateMrl(v, 9999).length, 768);

  assert.ok(Math.abs(cosineSimilarity([1, 0], [1, 0]) - 1) < 1e-12);
  assert.ok(Math.abs(cosineSimilarity([1, 0], [0, 1])) < 1e-12);
  const m = cosineMatrix([[1, 0], [0, 1], [1, 1]]);
  assert.equal(m[0][0], 1);
  assert.ok(Math.abs(m[0][2] - Math.SQRT1_2) < 1e-9);
  assert.equal(m[2][0], m[0][2]);

  assert.equal(countNonFinite([1, Number.NaN, Infinity, 2]), 2);
  const s = summarizeVector([0.5, -0.5, 0.5, -0.5], 2);
  assert.equal(s.dim, 4);
  assert.ok(Math.abs(s.l2 - 1) < 1e-9);
  assert.equal(s.topDims.length, 2);
});

test("Matryoshka storage math and retention curve (incl. the 2-passage edge case)", () => {
  const s64 = mrlStorage(64, 1_000_000);
  assert.equal(s64.fp32BytesPerVec, 256);
  assert.equal(s64.shrinkVsFull, 12);
  assert.equal(mrlStorage(256).shrinkVsFull, 3);
  assert.equal(mrlStorage(768).binaryBytesPerVec, 96);
  assert.equal(formatBytes(3_072_000_000), "3.07 GB");
  assert.equal(formatBytes(1024), "1.0 KB");

  assert.deepEqual(defaultRelevantIndices(6), [0, 1]);
  assert.deepEqual(defaultRelevantIndices(2), [0]);

  const q = new Float32Array(768).fill(0);
  q[0] = 1;
  q[300] = 0.2;
  const d0 = new Float32Array(768).fill(0);
  d0[0] = 1;
  const d1 = new Float32Array(768).fill(0);
  d1[300] = 1;
  const curve = computeMrlRetentionCurve(q, [d0, d1], defaultRelevantIndices(2));
  assert.equal(curve.length, 5);
  assert.deepEqual(curve.map((p) => p.dim), MRL_DIMS);
  assert.equal(curve[0].topHit, true);
  assert.equal(curve[0].fp32Bytes, 256);
  assert.equal(curve.at(-1).rankAgreementPct, 100);
  assert.ok(curve[0].bestNeg <= curve.at(-1).bestNeg + 1e-9, "distractor only visible beyond 256d");
});

test("ranking, margins, top-k overlap, batch eval and rank shifts", () => {
  const ranked = rankByQuery([1, 0], [[0, 1], [1, 0.1], [0.5, 0.5]], ["a", "b", "c"]);
  assert.deepEqual(ranked.map((r) => r.index), [1, 2, 0]);
  const m = computeRetrievalMargin(ranked, [1]);
  assert.equal(m.top1Relevant, true);
  assert.ok(m.margin > 0);
  assert.deepEqual(topKOverlap(ranked, ranked, 2), { k: 2, hits: 2, overlap: 1 });

  const items = [{ id: "A" }, { id: "B" }];
  const ev = evaluateBatchQueries(
    [{ query: "q1", expectedIds: ["B"] }, { query: "q2", expectedIds: ["A"] }],
    [rankByQuery([0, 1], [[1, 0], [0, 1]], items), rankByQuery([0, 1], [[1, 0], [0, 1]], items)],
  );
  assert.equal(ev.recallAt1, 0.5);
  assert.equal(ev.mrr, 0.75);

  const shortlist = [
    { index: 0, score: 0.9, item: { id: "P1", title: "one", text: "t1" } },
    { index: 3, score: 0.8, item: { id: "P4", title: "four", text: "t4", relevant: true } },
    { index: 1, score: 0.7, item: { id: "P2", title: "two", text: "t2" } },
  ];
  const shifts = computeRankShifts(shortlist, [
    { idx: 1, logit: 5, prob: 0.99 },
    { idx: 0, logit: 1, prob: 0.7 },
    { idx: 2, logit: -3, prob: 0.05 },
  ]);
  assert.equal(shifts.rows[0].id, "P4");
  assert.equal(shifts.rows[0].rankDelta, 1);
  assert.equal(shifts.top1Changed, true);
  assert.equal(shifts.maxPromotion, 1);
  assert.ok(Math.abs(shifts.spearman - 0.5) < 1e-12);
});

test("long-document helpers: clip-vs-full verdicts, near-duplicates, needle placement, document parsing", () => {
  const full = [[1, 0, 0], [0.6, 0.8, 0], [0, 0, 1]];
  const clip = [[1, 0, 0], [0.99, 0.141, 0], [0, 0, 1]];
  const rows = compareClipVsFull(full, clip, [{ id: "A" }, { id: "B" }, { id: "C" }], 0.9);
  const ab = rows.find((r) => r.aId === "A" && r.bId === "B");
  assert.equal(ab.verdict, "clip-false-duplicate");
  assert.ok(ab.clip > 0.98 && ab.full < 0.7);
  assert.equal(rows.find((r) => r.aId === "A" && r.bId === "C").verdict, "agree");

  const pairs = findNearDuplicatePairs(full, null, 0.5);
  assert.equal(pairs.length, 1);
  assert.deepEqual([pairs[0].i, pairs[0].j], [0, 1]);

  const filler = ["S0.", "S1.", "S2.", "S3.", "S4.", "S5.", "S6.", "S7.", "S8.", "S9."];
  const n10 = buildNeedleDocument(filler, "NEEDLE.", 0.1);
  assert.equal(n10.insertAt, 1);
  assert.equal(n10.text.slice(n10.charOffset, n10.charOffset + 7), "NEEDLE.");
  const n90 = buildNeedleDocument(filler, "NEEDLE.", 0.9);
  assert.equal(n90.insertAt, 9);
  assert.equal(n90.text.slice(n90.charOffset, n90.charOffset + 7), "NEEDLE.");
  assert.equal(buildNeedleDocument(filler, "N.", 0).charOffset, 0);
  assert.equal(n90.sentenceCount, 11);

  assert.deepEqual(splitDocuments("alpha one two three four five\n\nbeta one two three four five"), [
    "alpha one two three four five",
    "beta one two three four five",
  ]);
  const whole = parseUploadedDocuments("line one\n\nline two", "notes.txt");
  assert.equal(whole.length, 1);
  assert.equal(whole[0].title, "notes");
  assert.equal(parseUploadedDocuments("block one is long enough\n\nblock two is long enough", "x.txt", { splitBlocks: true }).length, 2);
  const md = parseUploadedDocuments("# Intro\nHello there\n## Next\nMore text", "doc.md");
  assert.deepEqual(md.map((d) => d.title), ["Intro", "Next"]);
  const js = parseUploadedDocuments(JSON.stringify({ documents: [{ id: "x", title: "X", text: "body" }, "plain"] }), "c.json");
  assert.equal(js.length, 2);
  assert.throws(() => parseUploadedDocuments("{}", "bad.json"), /JSON upload must be/);
});

test("formula-safe RFC 4180 CSV and provenance JSON", () => {
  assert.equal(escapeCsvCell("=SUM(A1)"), "'=SUM(A1)");
  assert.equal(escapeCsvCell("  +cmd"), "'  +cmd");
  assert.equal(escapeCsvCell("-1"), "'-1");
  assert.equal(escapeCsvCell("@x"), "'@x");
  assert.equal(escapeCsvCell('a,"b"'), '"a,""b"""');
  const csv = formatExportCsv([{ a: "=1", b: "x\ny" }], ["a", "b"]);
  assert.equal(csv, 'a,b\r\n\'=1,"x\ny"\r\n');
  const json = JSON.parse(formatExportJson({ mode: "test" }));
  assert.equal(json.upstreamModel, "nomic-ai/modernbert-embed-base");
  assert.equal(json.license, "Apache-2.0");
  assert.equal(json.queryPrefix, "search_query: ");
  assert.equal(json.documentPrefix, "search_document: ");
  assert.equal(json.mode, "test");
});

test("PCA is deterministic and projectPca2D reproduces in-sample coordinates", () => {
  const vecs = [[1, 0, 0, 0], [0.9, 0.1, 0, 0], [0, 0, 1, 0.2], [0, 0.1, 0.9, 0.1]];
  const a = fitPca2D(vecs);
  const b = fitPca2D(vecs);
  assert.deepEqual(a.points, b.points);
  assert.ok(a.explained > 0.9);
  const p = projectPca2D(vecs[2], a);
  assert.ok(Math.abs(p.x - a.points[2].x) < 1e-9 && Math.abs(p.y - a.points[2].y) < 1e-9);
});

test("presets are grounded and shaped for every rung", () => {
  assert.ok(OVERVIEW_PRESETS.length >= 3);
  for (const p of OVERVIEW_PRESETS) {
    assert.ok(p.documents.length >= 4);
    assert.ok(p.documents.some((d) => d.relevant) && p.documents.some((d) => !d.relevant));
    assert.ok(p.documents.every((d) => !/^\s*-{3,}\s*$/m.test(d.text)), "--- is the overview document separator");
  }
  assert.ok(BASICS_PRESETS.every((p) => p.passages.length >= 3));
  const topicCounts = TOPIC_MAP_PRESETS.map((p) => p.documents.length);
  assert.ok(topicCounts.every((n) => n >= 12 && n <= 18), `topic map sizes ${topicCounts}`);
  assert.ok(NEEDLE_PRESETS.every((p) => p.filler.length >= 30 && p.needle && p.query));
  assert.ok(MULTIMODEL_PRESETS.every((p) => p.passages.length === 10 && p.passages.some((x) => x.relevant)));

  const corpus = buildPolicyCorpus();
  assert.equal(corpus.length, 6);
  for (const id of ["POL-RET-3.2", "POL-RET-3.3", "POL-IR-1.4"]) {
    assert.ok(corpus.find((d) => d.id === id).text.includes(CORPORATE_PREAMBLE), `${id} opens with the shared preamble`);
  }
  // The preamble alone is ~2.8k characters — well past a 512-token horizon for English BPE.
  assert.ok(CORPORATE_PREAMBLE.length > 2600);
  assert.ok(corpus.find((d) => d.id === "POL-RET-3.3").text.includes("Biometric templates"));
  for (const q of POLICY_FINDER_QUERIES) assert.ok(q.expectedIds.every((id) => corpus.some((d) => d.id === id)));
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

test("ModernBertEmbedEngine: coalesced load, retry teardown, FIFO, progress, parity, and err.isDisposed", async () => {
  const spawned = [];
  const engine = new ModernBertEmbedEngine({
    workerFactory: (url) => {
      assert.match(String(url), /modernbert-embed-base\/worker\.js$/);
      const w = createFakeWorker();
      spawned.push(w);
      return w;
    },
  });

  const l1 = engine.load();
  const l2 = engine.load();
  assert.equal(spawned.length, 1);
  assert.equal(spawned[0].posted.filter((m) => m.type === "load").length, 1);
  spawned[0].emit("message", { data: { type: "error", id: null, message: "Network offline" } });
  await assert.rejects(l1, /Network offline/);
  await assert.rejects(l2, /Network offline/);
  assert.equal(spawned[0].terminated, true);

  const l3 = engine.load();
  assert.equal(spawned.length, 2);
  spawned[0].emit("message", { data: { type: "ready" } });
  assert.equal(engine.ready, false, "stale worker messages are ignored");
  spawned[1].emit("message", { data: { type: "ready", device: "wasm", dtype: "q8", dim: 768, maxContextTokens: 8192, browserCeiling: 4096 } });
  const info = await l3;
  assert.equal(info.dim, 768);
  assert.equal(info.browserCeiling, 4096);

  const progress = [];
  const e1 = engine.embed(["search_query: a"], { maxTokens: 512, onItemProgress: (p) => progress.push(p) });
  const e2 = engine.embed(["search_document: b"]);
  const embeds = () => spawned[1].posted.filter((m) => m.type === "embed");
  assert.equal(embeds().length, 1, "strict FIFO: only one in flight");
  assert.equal(embeds()[0].maxTokens, 512);
  const id1 = embeds()[0].id;
  spawned[1].emit("message", { data: { type: "embed-progress", id: id1, done: 1, total: 1, tokens: 7 } });
  assert.deepEqual(progress, [{ done: 1, total: 1, tokens: 7 }]);
  spawned[1].emit("message", {
    data: { type: "result", id: id1, texts: ["search_query: a"], embeddings: [[1, 0]], tokenCounts: [7], usedTokens: [7], truncatedFlags: [false], preNorms: [20], dim: 2, ms: 9, nanCount: 0, maxTokens: 512 },
  });
  const r1 = await e1;
  assert.deepEqual(r1.usedTokens, [7]);
  assert.equal(r1.maxTokens, 512);
  assert.equal(embeds().length, 2);
  assert.equal(embeds()[1].maxTokens, 4096, "default maxTokens is the measured browser ceiling");
  const id2 = embeds()[1].id;
  spawned[1].emit("message", { data: { type: "result", id: id2, embeddings: [[0, 1]] } });
  await e2;

  const par = engine.parity("search_query: x");
  const parMsg = spawned[1].posted.find((m) => m.type === "parity");
  spawned[1].emit("message", { data: { type: "result", id: parMsg.id, parity: { maxAbsDiff: 1e-8, dims: [1, 768], tokens: 5 } } });
  assert.equal((await par).maxAbsDiff, 1e-8);

  const e3 = engine.embed(["c"]);
  engine.dispose("Released by user");
  await assert.rejects(e3, (err) => err?.isDisposed === true && /Released by user/.test(err.message));
  assert.equal(spawned[1].terminated, true);
  assert.ok(spawned[1].posted.some((m) => m.type === "dispose"));
  assert.equal(engine.ready, false);
  await assert.rejects(engine.embed(["d"]), /not initialised/);
});

test("MsMarcoRerankerClient reuses ../ms-marco-reranker/worker.js with FIFO + isDisposed", async () => {
  const spawned = [];
  const client = new MsMarcoRerankerClient({
    workerFactory: (url) => {
      assert.match(String(url), /models\/ms-marco-reranker\/worker\.js$/);
      const w = createFakeWorker();
      spawned.push(w);
      return w;
    },
  });
  const l1 = client.load();
  spawned[0].emit("error", { message: "WASM OOM" });
  await assert.rejects(l1, /WASM OOM/);
  const l2 = client.load();
  spawned[1].emit("message", { data: { type: "ready", device: "wasm" } });
  await l2;
  const r1 = client.rerank("q1", ["a", "b"]);
  const r2 = client.rerank("q2", ["c"]);
  const runs = () => spawned[1].posted.filter((m) => m.type === "run");
  assert.equal(runs().length, 1);
  assert.deepEqual(runs()[0].passages, ["a", "b"]);
  spawned[1].emit("message", { data: { type: "result", id: runs()[0].id, query: "q1", results: [{ idx: 1, logit: 3, prob: 0.95 }], ms: 40 } });
  assert.equal((await r1).results[0].idx, 1);
  assert.equal(runs().length, 2);
  client.dispose("Stage 2 released");
  await assert.rejects(r2, (err) => err?.isDisposed === true);
  assert.equal(client.ready, false);
});

// ── Static invariants ────────────────────────────────────────────────────────

const NON_LITERAL_STAGE_PATTERNS = [
  /\bpipeline\s*\(\s*["'`][^"'`]*["'`]\s*,\s*(?![\"'`)\s])/g,
  /(?<![\w$-])modelId\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
  /(?<![\w$-])model\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
  /\bfrom_?pretrained\s*\(\s*(?![\"'`)\s])/gi,
];

function stripCommentsAndStrings(src) {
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

function walkFiles(d) {
  const out = [];
  for (const ent of fs.readdirSync(d, { withFileTypes: true })) {
    const full = path.join(d, ent.name);
    if (ent.isDirectory()) out.push(...walkFiles(full));
    else out.push(full);
  }
  return out;
}

const ROUTES = [
  { rel: "index.html", canonical: "https://webai.show/models/modernbert-embed-base/", upload: true },
  { rel: "basics/index.html", canonical: "https://webai.show/models/modernbert-embed-base/basics/", upload: false },
  { rel: "practical/index.html", canonical: "https://webai.show/models/modernbert-embed-base/practical/", upload: true },
  { rel: "wild/index.html", canonical: "https://webai.show/models/modernbert-embed-base/wild/", upload: false },
  { rel: "multi-model/index.html", canonical: "https://webai.show/models/modernbert-embed-base/multi-model/", upload: false },
];

test("every file: zero .innerHTML, --good/--bad tokens only, semver-only pins, literal stage IDs", () => {
  const allFiles = walkFiles(MODEL_DIR);
  assert.equal(fs.existsSync(path.join(MODEL_DIR, "acceptance.json")), false, "no acceptance.json (parent owns manifests)");
  const media = /\.(png|jpe?g|webp|avif|gif|wav|mp3|ogg|mp4|webm)$/i;
  assert.deepEqual(allFiles.filter((f) => media.test(f)), []);
  for (const f of ROUTES) assert.ok(fs.existsSync(path.join(MODEL_DIR, f.rel)), `missing route ${f.rel}`);
  for (const f of ["worker.js", "modernbert-core.mjs", "modernbert.js", "conformance.json", "_questions.json"]) {
    assert.ok(fs.existsSync(path.join(MODEL_DIR, f)), `missing ${f}`);
  }

  // Exact audit-model-currency.mjs Stage 9 pin-token regex across EVERY file (incl. JSON prose).
  const auditTransformersRe = /@huggingface\/transformers@([^/ \t"'<>`]+)/g;
  const auditOrtRe = /onnxruntime-web@([^/ \t"'<>`]+)/g;
  for (const f of allFiles) {
    const src = fs.readFileSync(f, "utf8");
    const rel = path.relative(ROOT, f);
    for (const m of src.matchAll(auditTransformersRe)) assert.match(m[1], /^\d+\.\d+\.\d+$/, `non-semver pin token in ${rel}: ${m[0]}`);
    for (const m of src.matchAll(auditOrtRe)) assert.match(m[1], /^\d+\.\d+\.\d+$/, `non-semver ORT token in ${rel}: ${m[0]}`);
    if (f.endsWith(".json")) continue;
    assert.doesNotMatch(src, /\.innerHTML\b/, `${rel} must not use .innerHTML`);
    assert.doesNotMatch(src, /var\(--(?:ok|err)\b/, `${rel} must use --good/--bad`);
    if (f.endsWith(".js") || f.endsWith(".mjs")) {
      assert.doesNotMatch(src, /["'`]#[0-9a-fA-F]{3,8}["'`]/, `${rel} raw hex color literal`);
      const scan = stripCommentsAndStrings(src);
      for (const re of NON_LITERAL_STAGE_PATTERNS) {
        re.lastIndex = 0;
        const m = re.exec(scan);
        assert.equal(m, null, `non-literal stage load in ${rel}: ${m ? src.slice(m.index, m.index + 80) : ""}`);
      }
    } else if (f.endsWith(".html")) {
      for (const sm of src.matchAll(/<style\b[^>]*>([\s\S]*?)<\/style>/gi)) {
        assert.doesNotMatch(sm[1], /#[0-9a-fA-F]{3,8}\b/, `${rel} <style> raw hex`);
      }
      for (const sm of src.matchAll(/<script\b[^>]*>([\s\S]*?)<\/script>/gi)) {
        const scan = stripCommentsAndStrings(sm[1]);
        assert.doesNotMatch(sm[1], /["'`]#[0-9a-fA-F]{3,8}["'`]/, `${rel} script raw hex`);
        for (const re of NON_LITERAL_STAGE_PATTERNS) {
          re.lastIndex = 0;
          const m = re.exec(scan);
          assert.equal(m, null, `non-literal stage load in ${rel}: ${m ? sm[1].slice(m.index, m.index + 80) : ""}`);
        }
      }
    }
  }
});

test("worker lifecycle invariants and shared Transformers.js pin", () => {
  const workerSrc = fs.readFileSync(path.join(MODEL_DIR, "worker.js"), "utf8");
  assert.match(workerSrc, /from "\.\.\/\.\.\/lib\/webai\.js"/);
  assert.doesNotMatch(workerSrc, /cdn\.jsdelivr\.net\/npm\/@huggingface\/transformers@/, "no local version override");
  assert.match(workerSrc, /task: "feature-extraction"/);
  assert.match(workerSrc, /model: "nomic-ai\/modernbert-embed-base"/);
  assert.match(workerSrc, /dtype: "q8"/);
  assert.match(workerSrc, /pooling: "mean", normalize: true/);
  assert.match(workerSrc, /max_length: maxTokens/);
  assert.match(workerSrc, /let opQueue = Promise\.resolve\(\)/);
  assert.match(workerSrc, /let loadEpoch = 0/);
  assert.match(workerSrc, /let disposeEpoch = 0/);
  const enqueueSites = [...workerSrc.matchAll(/const reqDisposeEpoch = disposeEpoch;\s*enqueueOp\(/g)].length;
  assert.equal(enqueueSites, 3, "load/embed/parity capture reqDisposeEpoch synchronously before enqueueOp");
  assert.match(workerSrc, /await ensureLoaded\(\{ emitReady: false, reqDisposeEpoch: myDisposeEpoch \}\);\s*const myLoadEpoch = loadEpoch;/);
  assert.match(workerSrc, /cancelledByEpoch/);
  assert.match(workerSrc, /dispose\?\.\(\)/);
  assert.match(workerSrc, /disposeEpoch \+= 1;\s*loadEpoch \+= 1;/);

  const clientSrc = fs.readFileSync(path.join(MODEL_DIR, "modernbert.js"), "utf8");
  assert.match(clientSrc, /new URL\("\.\.\/ms-marco-reranker\/worker\.js", import\.meta\.url\)/);
  assert.match(clientSrc, /err\.isDisposed = true/);
  assert.match(clientSrc, /narrow \? "S1: MBERT" : "STAGE 1: MODERNBERT-EMBED"/);
  assert.match(clientSrc, /narrow \? "S2: RERANK"/);
  assert.match(clientSrc, /truncateTextToFit\(ctx, leftHeader, maxHeaderW\)/);
  assert.match(clientSrc, /truncateTextToFit\(ctx, rightHeader, maxHeaderW\)/);
});

test("all 5 routes: landmarks, loaders, literal IDs, tap-target CSS, uploads, and exact Show the code bounds", () => {
  const fileLines = new Map();
  const linesOf = (abs) => {
    if (!fileLines.has(abs)) fileLines.set(abs, fs.readFileSync(abs, "utf8").split("\n"));
    return fileLines.get(abs);
  };
  for (const { rel, canonical, upload } of ROUTES) {
    const abs = path.join(MODEL_DIR, rel);
    const html = fs.readFileSync(abs, "utf8");
    assert.ok(html.includes(`rel="canonical" href="${canonical}"`), `${rel} canonical`);
    assert.match(html, /<main>/, `${rel} <main>`);
    assert.match(html, /<nav class="crumbs"/, `${rel} nav.crumbs`);
    assert.match(html, /<nav class="ladder-nav"/, `${rel} .ladder-nav`);
    assert.match(html, /createModelLoader\(/, `${rel} createModelLoader`);
    assert.match(html, /modelId: "nomic-ai\/modernbert-embed-base"/, `${rel} literal modelId`);
    assert.match(html, /public\/styles\.css/);
    assert.match(html, /classList\.toggle\("err"/, `${rel} visible .status.err`);
    assert.match(html, /err\?\.isDisposed/, `${rel} isDisposed suppression`);
    assert.match(html, /onDispose:/);
    assert.match(html, /pagehide/);
    assert.match(html, /role="status"/);
    assert.match(html, /min-block-size: 44px/);
    assert.match(html, /min-inline-size: 44px/);
    assert.match(html, /formatQueryText\(/, `${rel} prefixes queries`);
    assert.match(html, /formatDocumentText\(/, `${rel} prefixes documents`);
    assert.doesNotMatch(html, /<span class="sc-badge">/, "decorative badge must be aria-hidden");
    if (upload) {
      assert.match(html, /type="file"/, `${rel} file input`);
      assert.match(html, /:focus-within/, `${rel} upload :focus-within ring`);
      assert.match(html, /:has\(input:focus-visible\)/, `${rel} upload :has(input:focus-visible) ring`);
    }
    const panels = [...html.matchAll(/data-src="([^"]+)"\s+data-lines="(\d+)-(\d+)"/g)];
    assert.ok(panels.length >= 1, `${rel} needs Show the code`);
    for (const m of panels) {
      const target = path.resolve(path.dirname(abs), m[1]);
      assert.ok(fs.existsSync(target), `${rel} Show the code target ${m[1]} exists`);
      const lines = linesOf(target);
      const start = Number(m[2]);
      const end = Number(m[3]);
      assert.ok(end > start && end <= lines.length, `${rel} ${m[1]} range ${start}-${end}`);
      assert.match(
        lines[start - 1],
        /^(?:export\s+)?(?:async\s+)?(?:function\s+\w+\(|class\s+\w+)/,
        `${rel} ${m[1]} data-lines start ${start} must be a declaration: ${lines[start - 1]}`,
      );
      assert.equal(lines[end - 1].trim(), "}", `${rel} ${m[1]} data-lines end ${end} must be a closing brace`);
    }
  }

  // Release must drop page-level embedding caches so Reload genuinely re-runs worker inference.
  const overview = fs.readFileSync(path.join(MODEL_DIR, "index.html"), "utf8");
  const practical = fs.readFileSync(path.join(MODEL_DIR, "practical/index.html"), "utf8");
  const wild = fs.readFileSync(path.join(MODEL_DIR, "wild/index.html"), "utf8");
  assert.match(overview, /dispose: async \(\) => \{[\s\S]{0,160}cache\.clear\(\);/, "overview dispose clears its cache");
  assert.match(practical, /dispose: async \(\) => \{[\s\S]{0,160}embedCache\.clear\(\);/, "practical dispose clears its cache");
  assert.match(wild, /dispose: async \(\) => \{[\s\S]{0,200}embedCache\.clear\(\);/, "wild dispose clears its cache");
  // Async uploads re-check busy after the await so they never race a run.
  for (const [name, html] of [["overview", overview], ["practical", practical]]) {
    assert.match(html, /await file\.text\(\);\s*if \(busy\) return;/, `${name} re-checks busy after file.text()`);
  }
  assert.match(overview, /main\.embedded \+ \(other\?\.embedded \?\? 0\)/, "latency counts both prefix runs");
  assert.match(overview, /if \(!modelReady\) \{\s*lastRun = null;/, "overview drops stale snapshot on preset switch before ready");

  const basics = fs.readFileSync(path.join(MODEL_DIR, "basics/index.html"), "utf8");
  assert.match(basics, /if \(!modelReady\) \{\s*lastState = null;/, "basics drops stale snapshot on preset switch before ready");
  assert.match(basics, /defaultRelevantIndices\(n\)/, "basics handles the 2-passage case via defaultRelevantIndices");

  const mm = fs.readFileSync(path.join(MODEL_DIR, "multi-model/index.html"), "utf8");
  assert.equal([...mm.matchAll(/createModelLoader\(/g)].length, 2, "independent loaders");
  assert.match(mm, /modelId: "Xenova\/ms-marco-MiniLM-L-6-v2"/);
  assert.match(mm, /stage2Seq \+= 1/);
  assert.match(mm, /snap\.seq !== lastStage1Snap\?\.seq/);
  assert.match(mm, /truncateMrl\(qVec, 256\)/, "256-d MRL recall is computed");
  assert.match(mm, /topKOverlap\(ranked256, ranked768, k\)/);
  assert.match(mm, /if \(stage1Busy \|\| stage2Busy\) return;/, "preset switch guarded while busy");
  assert.match(mm, /\.mm-metric b\.is-bad \{\s*color: var\(--bad\);/, "is-bad metric class is styled");
  assert.match(mm, /stage2Ready \? " Stage 2 stays loaded\." : ""/);
  assert.match(mm, /stage1Ready \? " Stage 1 stays loaded\." : ""/);
});

test("conformance.json and _questions.json are schema-valid", () => {
  const suite = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(suite), []);
  assert.equal(suite.id, "modernbert-embed-base");
  assert.equal(suite.identity.hfId, "nomic-ai/modernbert-embed-base");
  assert.equal(suite.suiteHash, computeSuiteHash(suite.assertions));

  const critique = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "_questions.json"), "utf8"));
  assert.deepEqual(validateCritique(critique), []);
  assert.equal(critique.id, "modernbert-embed-base");
  assert.ok(critique.guidanceConsulted.length >= 3);
  for (const fg of critique.followUpGoals || []) {
    assert.ok(["additive-demo", "targeted-fix"].includes(fg.kind), `unexpected followUpGoal kind ${fg.kind}`);
  }
});
