// Unit, lifecycle and static-contract tests for models/multi-qa-minilm-l6-cos-v1/
// (sentence-transformers/multi-qa-MiniLM-L6-cos-v1 via Xenova/multi-qa-MiniLM-L6-cos-v1 + TinyRoBERTa Stage 2).
// Browser-free and network-free.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  ASYMMETRY_PRESETS,
  buildBm25Index,
  buildSearchExportRows,
  buildTruncationDoc,
  CONSTELLATION_GROUPS,
  CONSTELLATION_PASSAGES,
  cosineSimilarity,
  countNonFinite,
  dot,
  EMBEDDING_DIM,
  escapeCsvCell,
  fitPca2D,
  formatCsv,
  formatExportJson,
  KB_PRESETS,
  KEYWORD_TRAPS,
  keywordOverlap,
  l2Norm,
  l2Normalize,
  LICENSE,
  MAX_TOKENS,
  mmrRerank,
  MODEL_BYTES,
  nextIndexByDirection,
  normDiagnostics,
  ONNX_REPO,
  OPEN_BOOK_PRESETS,
  OVERVIEW_PRESETS,
  overlapAtK,
  PARAPHRASE_SUITES,
  parseCsv,
  parseMarkdownPassages,
  parseUploadedPassages,
  pickOpenBookAnswer,
  placeLabelBoxes,
  boxesOverlap,
  POOLING,
  projectPca2D,
  QA_REPO,
  rankBm25,
  rankDense,
  reciprocalRankFusion,
  scoreBm25,
  SEARCH_EXPORT_COLUMNS,
  segmentBySpan,
  splitPassages,
  summarizeStress,
  summarizeVector,
  TASK,
  tokenizeLexical,
  UPSTREAM_MODEL,
  verifyCosineDotEquivalence,
  WASM_DTYPE,
  WASM_SIZE_MB,
} from "../models/multi-qa-minilm-l6-cos-v1/qa-embed-core.mjs";
import { QaEmbedEngine, ReaderStageClient } from "../models/multi-qa-minilm-l6-cos-v1/qa-embed.js";
import { computeSuiteHash, validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");
const DIR = path.join(ROOT, "models/multi-qa-minilm-l6-cos-v1");
const read = (rel) => fs.readFileSync(path.join(DIR, rel), "utf8");
const ROUTES = ["index.html", "basics/index.html", "practical/index.html", "wild/index.html", "multi-model/index.html"];
const CODE = [...ROUTES, "qa-embed-core.mjs", "qa-embed.js", "worker.js", "qa-embed.css"];
const close = (a, b, eps = 1e-9) => Math.abs(a - b) < eps;

function unit(v) {
  return Array.from(l2Normalize(v).vector);
}

test("vector math: norms, dot, cosine, cos≡dot verification, NaN counting, diagnostics", () => {
  assert.ok(close(l2Norm([3, 4]), 5));
  const { vector, norm } = l2Normalize([3, 4]);
  assert.equal(norm, 5);
  assert.ok(close(vector[0], 0.6) && close(vector[1], 0.8));
  assert.deepEqual(Array.from(l2Normalize([0, 0]).vector), [0, 0]);
  assert.equal(dot([1, 2, 3], [4, 5, 6]), 32);
  assert.ok(close(cosineSimilarity([1, 0], [0, 1]), 0));
  assert.ok(close(cosineSimilarity([2, 0], [5, 0]), 1));
  assert.equal(cosineSimilarity([0, 0], [1, 0]), 0);

  const a = unit([1, 2, 3, 4]);
  const b = unit([4, 3, 2, 1]);
  const v = verifyCosineDotEquivalence(a, b);
  assert.ok(v.absDiff < 1e-12 && v.equivalent);
  const raw = verifyCosineDotEquivalence([1, 2, 3, 4], [4, 3, 2, 1]);
  assert.equal(raw.equivalent, false, "raw vectors: dot ≠ cosine");
  assert.ok(close(raw.cos, v.cos, 1e-12), "cosine is scale-invariant");

  assert.equal(countNonFinite([1, NaN], [Infinity, 2], [[3, -Infinity]]), 3);
  const diag = normDiagnostics([a, b]);
  assert.ok(diag.unit && diag.nanCount === 0 && close(diag.mean, 1, 1e-9));
  assert.equal(normDiagnostics([[3, 4]]).unit, false);
  const s = summarizeVector([0.1, -0.9, 0.3]);
  assert.equal(s.topDims[0].index, 1);
  assert.equal(s.min, -0.9);
});

test("dense ranking, BM25 lexical baseline, RRF fusion, overlap@K and keyword overlap", () => {
  const q = unit([1, 0, 0]);
  const docs = [unit([0, 1, 0]), unit([1, 0.1, 0]), unit([0.5, 0.5, 0])];
  assert.deepEqual(rankDense(q, docs).map((r) => r.index), [1, 2, 0]);

  assert.deepEqual(tokenizeLexical("How do I reset MY password?"), ["reset", "password"]);
  const corpus = ["reset your password from settings", "the weather is sunny", "password password password policy"];
  const idx = buildBm25Index(corpus);
  assert.equal(idx.N, 3);
  const scores = scoreBm25(idx, "reset password");
  assert.ok(scores[0] > scores[2], "rarer term 'reset' outweighs repeated common term (tf saturation)");
  assert.equal(scores[1], 0);
  assert.deepEqual(rankBm25(corpus, "sunny weather").map((r) => r.index)[0], 1);

  const fused = reciprocalRankFusion([[{ index: 0 }, { index: 1 }, { index: 2 }], [{ index: 1 }, { index: 0 }, { index: 2 }]]);
  assert.ok(close(fused[0].score, 1 / 61 + 1 / 62));
  assert.deepEqual(fused[2].ranks, [3, 3]);
  assert.equal(overlapAtK([{ index: 0 }, { index: 1 }], [{ index: 1 }, { index: 5 }], 2), 0.5);
  assert.equal(keywordOverlap("open bank account", "bank account open"), 1);
  assert.equal(keywordOverlap("python packages", "snakes"), 0);

  // Every keyword trap really is a lexical trap: BM25 prefers the decoy.
  for (const t of KEYWORD_TRAPS) {
    const r = rankBm25([t.decoy, t.answer], t.query);
    assert.equal(r[0].index, 0, `${t.id}: BM25 should be fooled by the decoy`);
    assert.ok(keywordOverlap(t.query, t.decoy) > keywordOverlap(t.query, t.answer));
  }
});

test("MMR diversity reranking trades relevance for novelty as lambda falls", () => {
  const q = unit([1, 0.2, 0]);
  const dup1 = unit([1, 0.21, 0]);
  const dup2 = unit([1, 0.2, 0.01]);
  const other = unit([0.6, 0, 0.8]);
  const vecs = [dup1, dup2, other];
  const pure = mmrRerank(q, vecs, { lambda: 1, k: 3 });
  assert.deepEqual(pure.map((p) => p.index).slice(0, 2).sort(), [0, 1]);
  const diverse = mmrRerank(q, vecs, { lambda: 0.3, k: 2 });
  assert.equal(diverse[1].index, 2, "low lambda picks the dissimilar passage second");
  assert.ok(diverse[1].maxSimToSelected < 0.9);
  const limited = mmrRerank(q, vecs, { lambda: 0.7, k: 5, candidates: [2, 0] });
  assert.equal(limited.length, 2);
});

test("PCA is deterministic and consistent with out-of-sample projection; arrow-key navigation", () => {
  const embs = [[1, 0, 0, 0], [0.9, 0.1, 0, 0], [0, 1, 0, 0], [0, 0.9, 0.1, 0], [0, 0, 1, 0]].map(unit);
  const p1 = fitPca2D(embs);
  const p2 = fitPca2D(embs);
  assert.deepEqual(p1.points, p2.points);
  assert.ok(p1.explained > 0.5 && p1.explained <= 1 + 1e-9);
  assert.ok(close(dot(p1.components[0], p1.components[1]), 0, 1e-6));
  const proj = projectPca2D(embs[2], p1);
  assert.ok(close(proj.x, p1.points[2].x, 1e-9) && close(proj.y, p1.points[2].y, 1e-9));
  assert.deepEqual(fitPca2D([]).points, []);

  const pts = [{ x: 0, y: 0 }, { x: 1, y: 0.1 }, { x: -1, y: 0 }, { x: 0, y: 1 }, { x: 0, y: -1 }];
  assert.equal(nextIndexByDirection(pts, 0, "right"), 1);
  assert.equal(nextIndexByDirection(pts, 0, "left"), 2);
  assert.equal(nextIndexByDirection(pts, 0, "up"), 3);
  assert.equal(nextIndexByDirection(pts, 0, "down"), 4);
  assert.equal(nextIndexByDirection(pts, 1, "right"), 1, "no point further right keeps selection");
  assert.equal(nextIndexByDirection([], 0, "up"), -1);
});

test("RFC 4180 CSV, JSON, Markdown and text uploads parse into passages with warnings", () => {
  assert.deepEqual(parseCsv('a,b\r\n"x, y","say ""hi""\nthere"\n'), [["a", "b"], ["x, y", 'say "hi"\nthere']]);
  assert.throws(() => parseCsv('a,"unterminated'), /unterminated/);

  const csv = parseUploadedPassages('id,title,text\n1,Refunds,"Money back in 5 days"\n2,Empty,\n', "kb.csv");
  assert.equal(csv.format, "csv");
  assert.deepEqual(csv.passages, [{ title: "Refunds", text: "Money back in 5 days" }]);
  assert.match(csv.warnings.join(" "), /1 empty/);
  const headerless = parseUploadedPassages("x,This is a long passage of text\ny,Another long passage here\n", "raw.csv");
  assert.equal(headerless.passages.length, 2);
  assert.match(headerless.warnings[0], /column 2/);

  const json = parseUploadedPassages(JSON.stringify({ passages: ["plain", { question: "Q?", answer: "A." }, { nope: 1 }] }), "kb.json");
  assert.deepEqual(json.passages, [{ title: "", text: "plain" }, { title: "Q?", text: "A." }]);
  assert.throws(() => parseUploadedPassages("{bad", "x.json"), /Invalid JSON/);
  assert.throws(() => parseUploadedPassages('{"a":1}', "x.json"), /array/);

  const md = parseMarkdownPassages("# Wifi\nConnect to **CorpNet**.\n\n- Forget the network\n\n## VPN\nUse the client.");
  assert.deepEqual(md, [
    { title: "Wifi", text: "Connect to CorpNet." },
    { title: "Wifi", text: "Forget the network" },
    { title: "VPN", text: "Use the client." },
  ]);
  assert.equal(parseUploadedPassages("one\ntwo\n\n", "a.txt").passages.length, 2);
  assert.deepEqual(splitPassages("para one\nstill one\n\npara two"), ["para one still one", "para two"]);
  const capped = parseUploadedPassages(Array.from({ length: 5 }, (_, i) => `p${i}`).join("\n"), "a.txt", { maxPassages: 3, maxChars: 1 });
  assert.equal(capped.passages.length, 3);
  assert.equal(capped.warnings.length, 2);
});

test("formula-safe CSV/JSON exports align with the rendered snapshot", () => {
  assert.equal(escapeCsvCell("=cmd|' /C calc'!A0"), "'=cmd|' /C calc'!A0");
  assert.equal(escapeCsvCell(" =1+1"), "' =1+1");
  assert.equal(escapeCsvCell("\t+2"), "'\t+2");
  assert.equal(escapeCsvCell("@evil"), "'@evil");
  assert.equal(escapeCsvCell("-SUM(A1)"), "'-SUM(A1)");
  assert.equal(escapeCsvCell("\nx"), "\"'\nx\"");
  assert.equal(escapeCsvCell('a "b", c'), '"a ""b"", c"');
  assert.equal(escapeCsvCell("plain"), "plain");

  const snapshot = {
    threshold: 0.3,
    results: [
      { title: "=Refunds", text: "Money, back", score: 0.61234, mmr: 0.4, relevanceRank: 1 },
      { title: "", text: "Shipping", score: 0.2, mmr: null, relevanceRank: 3 },
    ],
  };
  const rows = buildSearchExportRows(snapshot);
  assert.deepEqual(rows.map((r) => r.rank), [1, 2]);
  assert.equal(rows[0].aboveThreshold, "yes");
  assert.equal(rows[1].aboveThreshold, "no");
  assert.equal(rows[1].mmr, "");
  const csv = formatCsv(rows, SEARCH_EXPORT_COLUMNS);
  assert.ok(csv.startsWith("rank,relevanceRank,score,mmr,aboveThreshold,title,passage\r\n"));
  assert.ok(csv.includes(",'=Refunds,\"Money, back\"\r\n"));
  const json = JSON.parse(formatExportJson({ results: rows }));
  assert.equal(json.model, UPSTREAM_MODEL);
  assert.equal(json.onnxRepo, ONNX_REPO);
  assert.equal(json.pooling, "mean");
  assert.equal(json.normalized, true);
  assert.equal(json.results.length, 2);
});

test("open-book answer selection, span segmentation and stress summaries", () => {
  const readings = [
    { passageIndex: 2, retrievalScore: 0.7, answer: "Jupiter", score: 0.81, start: 0, end: 7, abstained: false, nullProb: 0.01 },
    { passageIndex: 5, retrievalScore: 0.4, answer: "Mars", score: 0.9, start: 0, end: 4, abstained: true, nullProb: 0.6 },
    { passageIndex: 1, retrievalScore: 0.9, answer: "Saturn", score: 0.3, start: 0, end: 6, abstained: false, nullProb: 0.2 },
  ];
  const best = pickOpenBookAnswer(readings);
  assert.equal(best.answerable, true);
  assert.equal(best.answer, "Jupiter", "abstained spans never win even with a higher score");
  const none = pickOpenBookAnswer(readings.map((r) => ({ ...r, abstained: true })));
  assert.equal(none.answerable, false);
  assert.equal(none.maxNullProb, 0.6);
  assert.equal(pickOpenBookAnswer([]).answerable, false);

  assert.deepEqual(segmentBySpan("abcdef", 2, 4), [
    { text: "ab", highlighted: false },
    { text: "cd", highlighted: true },
    { text: "ef", highlighted: false },
  ]);
  assert.deepEqual(segmentBySpan("abc", -1, -1), [{ text: "abc", highlighted: false }]);

  const sum = summarizeStress([
    { kind: "Synonym", hit: true, cosToBase: 0.8 },
    { kind: "Typo", hit: false, cosToBase: 0.6 },
    { kind: "Adversarial: negation", hit: false, cosToBase: 0.5 },
  ]);
  assert.equal(sum.hits, 1);
  assert.equal(sum.total, 2);
  assert.ok(close(sum.meanCosToBase, 0.7));
  assert.equal(sum.adversarialDrifted, 1);
});

test("grounded metadata and presets are consistent", () => {
  assert.equal(UPSTREAM_MODEL, "sentence-transformers/multi-qa-MiniLM-L6-cos-v1");
  assert.equal(ONNX_REPO, "Xenova/multi-qa-MiniLM-L6-cos-v1");
  assert.equal(TASK, "feature-extraction");
  assert.equal(LICENSE, "Apache-2.0");
  assert.equal(POOLING, "mean");
  assert.equal(WASM_DTYPE, "q8");
  assert.equal(EMBEDDING_DIM, 384);
  assert.equal(MAX_TOKENS, 512);
  assert.equal(WASM_SIZE_MB, Math.round(MODEL_BYTES / 1e4) / 100);
  assert.equal(QA_REPO, "onnx-community/tinyroberta-squad2-ONNX");
  for (const p of OVERVIEW_PRESETS) assert.ok(p.query && p.passages.length >= 6);
  for (const p of ASYMMETRY_PRESETS) assert.deepEqual(p.phrasings.map((x) => x.kind), ["Question", "Declarative", "Keywords", "Answer-like"]);
  for (const p of KB_PRESETS) assert.ok(p.passages.length >= 10 && p.queries.length === 3 && p.passages.every((x) => x.title && x.text));
  assert.equal(CONSTELLATION_PASSAGES.length, 16);
  assert.ok(CONSTELLATION_PASSAGES.every((p) => p.group >= 0 && p.group < CONSTELLATION_GROUPS.length));
  for (const s of PARAPHRASE_SUITES) {
    assert.ok(s.target >= 0 && s.target < CONSTELLATION_PASSAGES.length);
    assert.equal(s.rewrites.filter((r) => /^Adversarial/.test(r.kind)).length, 2);
  }
  for (const p of OPEN_BOOK_PRESETS) assert.ok(p.questions.length === 3 && p.passages.length >= 6);
  const doc = buildTruncationDoc(3);
  assert.ok(doc.endsWith("ORANGE-7, entered on the red keypad beside the control door."));
});

test("placeLabelBoxes keeps canvas labels collision-free, clamped and off the reserved caption at 360px", () => {
  const W = 334;
  const H = 260;
  const caption = { x: W - 120, y: H - 20, w: 116, h: 18 };
  // Dense cluster at the bottom-right corner (worst case: anchors overlap each other and the caption).
  const items = [
    { x: W - 20, y: H - 24, w: 110, h: 16 },
    { x: W - 26, y: H - 30, w: 120, h: 16 },
    { x: W - 14, y: H - 18, w: 96, h: 16 },
    { x: 6, y: 6, w: 130, h: 16 },
  ];
  const boxes = placeLabelBoxes(items, W, H, { reserved: [caption] });
  assert.equal(boxes.length, items.length);
  for (const b of boxes) {
    assert.ok(b.x >= 4 && b.y >= 4 && b.x + b.w <= W - 4 && b.y + b.h <= H - 4, "clamped inside the canvas");
    assert.equal(boxesOverlap(b, caption), false, "never covers the PCA caption");
  }
  for (let i = 0; i < boxes.length; i++) for (let j = i + 1; j < boxes.length; j++) assert.equal(boxesOverlap(boxes[i], boxes[j]), false, `labels ${i} and ${j} overlap`);
  assert.equal(boxesOverlap({ x: 0, y: 0, w: 10, h: 10 }, { x: 13, y: 0, w: 5, h: 5 }), false);
  assert.equal(boxesOverlap({ x: 0, y: 0, w: 10, h: 10 }, { x: 11, y: 0, w: 5, h: 5 }), true, "2px gap counts as overlap");
});

test("ragged CSV rows (uneven column counts) parse without dropping data", () => {
  const rows = parseCsv("a,b,c\n1,2\n3,4,5,6\n");
  assert.deepEqual(rows, [["a", "b", "c"], ["1", "2"], ["3", "4", "5", "6"]]);
  const headerless = parseUploadedPassages("short,a much longer passage of text here\nx\nq,another fairly long passage,extra\n", "ragged.csv");
  assert.deepEqual(headerless.passages.map((p) => p.text), ["a much longer passage of text here", "another fairly long passage"]);
  assert.match(headerless.warnings.join(" "), /column 2/);
  assert.match(headerless.warnings.join(" "), /1 empty/);
  const withHeader = parseUploadedPassages('title,text\nOnly title\nT,"Body, with comma",extra\n', "h.csv");
  assert.deepEqual(withHeader.passages, [{ title: "T", text: "Body, with comma" }]);
});

test("review-locked concurrency invariants on practical, wild, overview, multi-model and basics", () => {
  const practical = read("practical/index.html");
  assert.match(practical, /await yieldToMain\(\);\s*\n\s*if \(mySeq !== runSeq \|\| myVersion !== kbVersion\) return;/, "post-yield staleness guard");
  assert.ok(practical.includes("if (mySeq === runSeq && myVersion === kbVersion && index && $(\"queryInput\").value.trim()) search();"));
  assert.ok(/async function search\(\)[\s\S]*?const mySeq = \+\+runSeq;/.test(practical), "search() owns its own sequence");
  assert.ok(practical.includes("const myUpload = ++uploadSeq;") && practical.includes("if (myUpload !== uploadSeq) return;"), "upload sequence guard");
  assert.ok(/const busy = indexing \|\| searching \|\| readingFile;/.test(practical), "readingFile reflected in controls");
  assert.ok(practical.includes("A completed upload supersedes an in-flight index/search"), "upload never silently dropped");
  assert.ok(/onDispose: \(\) => \{[\s\S]*?uploadSeq\+\+;[\s\S]*?lastQuery = null;/.test(practical), "Release invalidates uploads + re-rank source");
  assert.ok(practical.includes('for (const id of ["topK", "lambda", "threshold"]) $(id).disabled = !canRerank;'));

  const wild = read("wild/index.html");
  assert.ok(/onDispose: \(\) => \{[\s\S]*?clearTimeout\(liveTimer\);[\s\S]*?space = null;\s*\n\s*query = null;\s*\n\s*trail = \[\];/.test(wild), "Release drops cached space");
  assert.equal((wild.match(/const mySeq = \+\+runSeq;/g) || []).length, 3, "buildSpace/askQuery/runStress each own a sequence");
  assert.ok(wild.includes("drainPending();") && wild.includes("if (!pending) $(\"queryInput\").value = base;"));
  assert.ok(/pagehide[\s\S]*?clearTimeout\(liveTimer\)/.test(wild));
  assert.ok(/onDispose: \(\) => \{\s*\n\s*runSeq\+\+;\s*\n\s*clearTimeout\(liveTimer\);/.test(read("index.html")), "overview clears live timer on Release");

  const mm = read("multi-model/index.html");
  assert.ok(mm.includes("Inputs changed — the in-flight run was cancelled. Run the pipeline again."));
  assert.ok(mm.includes("Re-run Stage 2 on the shortlist."));
  assert.ok(/if \(busy\) \{\s*\n\s*\/\/ A Stage-1-only run is in flight[\s\S]*?followUpRun = true;/.test(mm), "readyStatus never claims a run while busy");

  const basics = read("basics/index.html");
  assert.ok(basics.includes("if (modelReady) await runB();"));
  assert.ok(basics.includes("const partial = !inside && needleStart <= lastKept;"), "partial truncation distinguished");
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

test("QaEmbedEngine: coalesced load, crash teardown + Retry, strict FIFO embed, isDisposed dispose", async () => {
  const spawned = [];
  const urls = [];
  const engine = new QaEmbedEngine({
    workerFactory: (url) => {
      urls.push(String(url));
      const w = createFakeWorker();
      spawned.push(w);
      return w;
    },
  });
  await assert.rejects(engine.embed(["x"]), /not initialised/);

  const l1 = engine.load();
  const l2 = engine.load();
  assert.equal(spawned.length, 1);
  assert.match(urls[0], /multi-qa-minilm-l6-cos-v1\/worker\.js$/);
  assert.equal(spawned[0].posted.filter((m) => m.type === "load").length, 1, "concurrent loads coalesce");
  spawned[0].emit("message", { data: { type: "error", id: null, message: "ONNX fetch failed" } });
  await assert.rejects(l1, /ONNX fetch failed/);
  await assert.rejects(l2, /ONNX fetch failed/);
  assert.equal(spawned[0].terminated, true);
  assert.equal(engine.worker, null);

  const retry = engine.load();
  assert.equal(spawned.length, 2, "Retry spawns a clean worker");
  spawned[1].emit("message", { data: { type: "ready", device: "wasm", dtype: "q8", sizeMB: 22.97, pooling: "mean", dim: 384, maxTokens: 512 } });
  assert.equal(await retry, engine);
  assert.equal(engine.info.pooling, "mean");
  spawned[0].emit("message", { data: { type: "result", id: 1 } });
  spawned[0].emit("error", { message: "stale crash" });
  assert.equal(engine.ready, true, "stale worker messages are ignored");

  const e1 = engine.embed(["q1"], { inspectTokens: true });
  const e2 = engine.embed("q2", { maxTokens: 128, normalize: false });
  let sent = spawned[1].posted.filter((m) => m.type === "embed");
  assert.equal(sent.length, 1, "only one op in flight");
  assert.deepEqual(sent[0].texts, ["q1"]);
  assert.equal(sent[0].inspectTokens, true);
  spawned[1].emit("message", { data: { type: "result", id: sent[0].id, embeddings: [[1, 0]], ms: 7 } });
  assert.equal((await e1).ms, 7);
  sent = spawned[1].posted.filter((m) => m.type === "embed");
  assert.equal(sent.length, 2);
  assert.equal(sent[1].maxTokens, 128);
  assert.equal(sent[1].normalize, false);
  spawned[1].emit("message", { data: { type: "error", id: sent[1].id, message: "bad input" } });
  await assert.rejects(e2, /bad input/);

  const e3 = engine.embed(["q3"]);
  const e4 = engine.embed(["q4"]);
  engine.dispose("Released by user");
  const err3 = await e3.catch((e) => e);
  const err4 = await e4.catch((e) => e);
  assert.equal(err3.isDisposed, true);
  assert.equal(err4.isDisposed, true);
  assert.ok(spawned[1].posted.some((m) => m.type === "dispose"));
  assert.equal(spawned[1].terminated, true);

  const l3 = engine.load();
  spawned[2].emit("messageerror", {});
  await assert.rejects(l3, /unreadable/);
  const l4 = engine.load();
  spawned[3].emit("error", { message: "boom", preventDefault() {} });
  await assert.rejects(l4, /boom/);
});

test("ReaderStageClient reuses the TinyRoBERTa worker with FIFO answer() and isDisposed dispose", async () => {
  const spawned = [];
  const urls = [];
  const reader = new ReaderStageClient({
    workerFactory: (url) => {
      urls.push(String(url));
      const w = createFakeWorker();
      spawned.push(w);
      return w;
    },
  });
  const l = reader.load();
  assert.match(urls[0], /tinyroberta-squad2\/worker\.js$/);
  spawned[0].emit("message", { data: { type: "ready", device: "wasm", dtype: "q8", maxSeqLength: 512 } });
  await l;
  const a1 = reader.answer({ question: "Q1", context: "C1" });
  const a2 = reader.answer({ question: "Q2", context: "C2", threshold: 0.5 });
  let sent = spawned[0].posted.filter((m) => m.type === "answer");
  assert.equal(sent.length, 1);
  assert.equal(sent[0].includeInternals, false);
  assert.equal(sent[0].threshold, 0.25);
  spawned[0].emit("message", { data: { type: "result", id: sent[0].id, answers: [{ answer: "x" }], topScore: 0.9 } });
  assert.equal((await a1).topScore, 0.9);
  sent = spawned[0].posted.filter((m) => m.type === "answer");
  assert.equal(sent[1].threshold, 0.5);
  reader.dispose();
  assert.equal((await a2.catch((e) => e)).isDisposed, true);
});

test("all 5 routes, worker, client and CSS satisfy the static contracts", () => {
  for (const rel of ROUTES) {
    const html = read(rel);
    assert.ok(/<main\b/.test(html), `${rel}: <main>`);
    assert.ok(html.includes('<nav class="crumbs"'), `${rel}: crumbs`);
    assert.ok(html.includes('<nav class="ladder-nav"'), `${rel}: ladder-nav`);
    assert.equal((html.match(/aria-current="page"/g) || []).length, 2, `${rel}: crumbs + ladder current`);
    assert.ok(html.includes('modelId: "Xenova/multi-qa-MiniLM-L6-cos-v1"'), `${rel}: literal modelId`);
    assert.ok(html.includes('label: "'), `${rel}: explicit loader label`);
    assert.ok(html.includes("createModelLoader") && html.includes("onDispose"), `${rel}: shared loader + onDispose`);
    assert.ok(html.includes("err?.isDisposed"), `${rel}: suppress isDisposed on Release`);
    assert.ok(html.includes('role="status"') && html.includes('aria-live="polite"'), `${rel}: live status`);
    assert.ok(/runSeq/.test(html), `${rel}: run sequencing`);
    assert.ok(html.includes("/web-ai-showcase/public/styles.css"), `${rel}: design system`);
    assert.ok(!/<button(?![^>]*type=)/.test(html), `${rel}: every <button> has an explicit type`);

    // Show-the-code panels: descriptive summary + exact declaration..closing-brace data-lines.
    const panels = [...html.matchAll(/<details class="show-code" data-src="([^"]+)" data-lines="(\d+)-(\d+)" data-label="[^"]*—\s*([A-Za-z0-9_]+)[^"]*">\s*<summary>([^<]+)<\/summary>/g)];
    assert.ok(panels.length >= 2, `${rel}: at least two show-code panels`);
    for (const [, src, a, b, name, summary] of panels) {
      assert.match(summary, /^Show the code — \S/, `${rel}: descriptive summary`);
      const lines = fs.readFileSync(path.resolve(path.dirname(path.join(DIR, rel)), src), "utf8").split("\n");
      assert.match(lines[Number(a) - 1], new RegExp(`(function|class)\\s+${name}\\b`), `${rel}: ${name} starts at ${a}`);
      assert.equal(lines[Number(b) - 1].trimEnd(), "}", `${rel}: ${name} closes at ${b}`);
      assert.ok(lines.slice(Number(a), Number(b) - 1).every((l) => l.trimEnd() !== "}"), `${rel}: ${name} has no earlier top-level close`);
    }
  }

  const mm = read("multi-model/index.html");
  assert.ok(mm.includes('modelId: "onnx-community/tinyroberta-squad2-ONNX"'), "Stage 2 literal modelId");
  assert.equal((mm.match(/createModelLoader\(\{/g) || []).length, 2);
  assert.equal((mm.match(/label: "Stage [12] · /g) || []).length, 2, "explicit labels on both loaders");
  const packAt = mm.indexOf("<div data-model-pack></div>");
  assert.ok(packAt > 0 && packAt < mm.indexOf('id="s1-loader"') && packAt < mm.indexOf('id="s2-loader"'), "model pack mounts above stage cards");
  const errAt = mm.indexOf('id="s1Err"');
  assert.ok(errAt > mm.indexOf('id="s2-loader"'), "stage error statuses sit outside/after the cards");
  assert.ok(mm.includes("clearStage2Outputs") && mm.includes("invalidatePipelineOutputs"), "stale Stage 2 outputs clear");

  const practical = read("practical/index.html");
  assert.ok(practical.includes('type="file"') && practical.includes("wireDropzone"), "file upload + drag-and-drop");
  assert.ok(practical.includes("buildSearchExportRows(snapshot)"), "exports use the rendered snapshot");
  const css = read("qa-embed.css");
  assert.ok(css.includes(".qe-upload:focus-within") && css.includes(".qe-upload:has(input:focus-visible)"), "upload focus ring");
  assert.ok(/\.qe-upload input\[type="file"\][^}]*inset: 0/s.test(css), "full-hitbox file input");
  assert.ok(read("wild/index.html").includes('tabindex="0"') && read("wild/index.html").includes("nextIndexByDirection"), "keyboard-navigable canvas");

  for (const rel of CODE) {
    const src = read(rel);
    assert.ok(!/\.innerHTML\b/.test(src), `${rel}: no innerHTML`);
    assert.ok(!/var\(--(?:ok|err)\b/.test(src), `${rel}: --good/--bad only`);
    assert.ok(!/#[0-9a-fA-F]{3,8}\b/.test(src), `${rel}: no raw hex colours`);
    for (const m of src.match(/@huggingface\/transformers@[^\s"'`<>]*/g) || []) {
      assert.equal(m, "@huggingface/transformers@3.7.5", `${rel}: clean pin token`);
    }
  }
});

test("worker uses the shared runtime, literal repo id, q8/wasm, epochs and FIFO queue", () => {
  const w = read("worker.js");
  assert.ok(w.includes('import { TRANSFORMERS_URL } from "/web-ai-showcase/lib/webai.js"'));
  assert.ok(w.includes('pipeline("feature-extraction", "Xenova/multi-qa-MiniLM-L6-cos-v1"'));
  assert.ok(w.includes('device: "wasm"') && w.includes('dtype: "q8"'));
  assert.ok(w.includes('pooling: "mean"') && w.includes("normalize"));
  for (const token of ["loadEpoch", "disposeEpoch", "cancelledByEpoch", "enqueueOp", "dispose?.()", "nanCount", "norms"]) {
    assert.ok(w.includes(token), `worker.js: ${token}`);
  }
  const client = read("qa-embed.js");
  assert.ok(client.includes('new URL("../tinyroberta-squad2/worker.js", import.meta.url)'));
  assert.ok(client.includes("err.isDisposed = true"));
});

test("conformance.json and _questions.json are schema-valid; no acceptance.json committed", () => {
  const conf = JSON.parse(read("conformance.json"));
  assert.deepEqual(validateSuite(conf), []);
  assert.equal(conf.id, "multi-qa-minilm-l6-cos-v1");
  assert.equal(conf.identity.hfId, UPSTREAM_MODEL);
  assert.equal(conf.identity.task, "feature-extraction");
  assert.equal(conf.identity.backend, "wasm");
  assert.equal(conf.suiteHash, computeSuiteHash(conf.assertions));
  assert.equal(fs.existsSync(path.join(DIR, "acceptance.json")), false);

  const q = JSON.parse(read("_questions.json"));
  assert.deepEqual(validateCritique(q), []);
  assert.equal(q.id, "multi-qa-minilm-l6-cos-v1");
  assert.equal(q.frontend, true);
  assert.ok(q.rubric.length >= 10);
  assert.ok(q.guidanceConsulted.length >= 3);
  assert.ok(q.followUpGoals.length >= 1 && q.followUpGoals.every((g) => ["additive-demo", "targeted-fix"].includes(g.kind)));
  for (const m of JSON.stringify(q).match(/@huggingface\/transformers@[^\s"'`<>]*/g) || []) {
    assert.equal(m, "@huggingface/transformers@3.7.5");
  }
});
