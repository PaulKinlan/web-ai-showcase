// Unit, lifecycle, and static-contract tests for models/nomic-embed-text-v1-5/
// (nomic-ai/nomic-embed-text-v1.5 Matryoshka suite + ms-marco-MiniLM-L-6-v2 Stage 2). Browser-free, network-free.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  agglomerative,
  aggregateRetention,
  alignPoints2D,
  BENCHMARK,
  binarize,
  CONSTELLATION,
  CONSTELLATION_TOPICS,
  cosineMatrix,
  cosineSimilarity,
  countNaN,
  detectPrefix,
  escapeCsvCell,
  fitPca2D,
  formatBytes,
  formatExportCsv,
  formatExportJson,
  formatExportMarkdown,
  formatWithPrefix,
  FULL_DIM,
  FUNNEL_PRESETS,
  funnelRetrieve,
  hammingDistance,
  hammingRank,
  kendallTau,
  kMeans,
  l2Norm,
  l2Normalize,
  layerNorm,
  lerpPoints,
  MATRYOSHKA_DIMS,
  matryoshkaAll,
  matryoshkaEmbed,
  normalizeSpread,
  OVERVIEW_PRESETS,
  pairAgreement,
  parseCsv,
  parseDocuments,
  PRACTICAL_SAMPLE,
  PREFIX_KEYS,
  PREFIX_VARIANTS,
  rankByQuery,
  rankShifts,
  recallAtK,
  retentionForQuery,
  silhouetteScore,
  storageTable,
  stripPrefix,
  TASK_PREFIXES,
  UPSTREAM_MODEL,
  vectorBytes,
  WASM_DTYPE,
  WASM_SIZE_MB,
} from "../models/nomic-embed-text-v1-5/nomic-core.mjs";
import { NomicEngine, RerankerClient } from "../models/nomic-embed-text-v1-5/nomic.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");
const DIR = path.join(ROOT, "models/nomic-embed-text-v1-5");
const ROUTES = [
  "index.html",
  "basics/index.html",
  "practical/index.html",
  "wild/index.html",
  "multi-model/index.html",
];

/** Deterministic pseudo-random raw mean vector (768-d, offset + scale like real NomicBert output). */
function rawVec(seed, dim = FULL_DIM) {
  const v = new Float32Array(dim);
  let s = seed * 9301 + 49297;
  for (let i = 0; i < dim; i++) {
    s = (s * 9301 + 49297) % 233280;
    v[i] = (s / 233280 - 0.5) * 2 + 0.3;
  }
  return v;
}
function near(a, b, eps = 1e-5) {
  return Math.abs(a - b) < eps;
}

test("task prefixes: exact strings, single application, strip/detect, none, unknown", () => {
  assert.deepEqual([...PREFIX_KEYS], [
    "search_query",
    "search_document",
    "clustering",
    "classification",
  ]);
  assert.equal(TASK_PREFIXES.search_query.prefix, "search_query: ");
  assert.equal(formatWithPrefix("What is TSNE?", "search_query"), "search_query: What is TSNE?");
  assert.equal(formatWithPrefix("search_query: hi", "search_document"), "search_document: hi");
  assert.equal(formatWithPrefix("  clustering:   hi  ", "none"), "hi");
  assert.equal(detectPrefix("Classification: x"), "classification");
  assert.equal(detectPrefix("plain"), null);
  assert.equal(stripPrefix("search_document: abc"), "abc");
  assert.throws(() => formatWithPrefix("x", "bogus"), /Unknown Nomic task prefix/);
  assert.equal(PREFIX_VARIANTS[0].query, "search_query");
  assert.equal(PREFIX_VARIANTS[0].doc, "search_document");
});

test("layerNorm + Matryoshka recipe is exact for every dim (layer_norm → slice → L2)", () => {
  const raw = rawVec(3);
  const ln = layerNorm(raw);
  const mean = ln.reduce((s, x) => s + x, 0) / ln.length;
  const variance = ln.reduce((s, x) => s + (x - mean) ** 2, 0) / ln.length;
  assert.ok(near(mean, 0, 1e-5));
  assert.ok(near(variance, 1, 1e-3));
  for (const d of MATRYOSHKA_DIMS) {
    const { vector, dim } = matryoshkaEmbed(raw, d);
    assert.equal(dim, d);
    assert.ok(near(l2Norm(vector), 1), `unit norm at ${d}`);
    // Manual reference: slice of the layer-normed vector, re-normalized.
    const slice = Array.from(ln.slice(0, d));
    const n = Math.hypot(...slice);
    for (let i = 0; i < d; i += 17) assert.ok(near(vector[i], slice[i] / n, 1e-5));
  }
  // Layer norm is scale + shift invariant, so the Matryoshka output is too.
  const shifted = raw.map((x) => x * 3.5 + 2);
  assert.ok(
    near(
      cosineSimilarity(matryoshkaEmbed(raw, 64).vector, matryoshkaEmbed(shifted, 64).vector),
      1,
      1e-4,
    ),
  );
  assert.deepEqual(Object.keys(matryoshkaAll(raw)).map(Number), [...MATRYOSHKA_DIMS]);
  assert.throws(() => matryoshkaEmbed(raw, 1000), /Unsupported/);
  assert.equal(countNaN([1, NaN, Infinity, 2]), 2);
  const z = l2Normalize([0, 0]);
  assert.deepEqual(Array.from(z.vector), [0, 0]);
});

test("storage calculator: exact bytes per precision and 12× / 384× compression", () => {
  assert.equal(vectorBytes({ dim: 768, precision: "float32" }), 3072);
  assert.equal(vectorBytes({ dim: 64, precision: "float32" }), 256);
  assert.equal(vectorBytes({ dim: 64, precision: "binary" }), 8);
  assert.equal(vectorBytes({ dim: 100, precision: "binary" }), 13);
  assert.equal(vectorBytes({ count: 1000, dim: 256, precision: "int8" }), 256000);
  assert.throws(() => vectorBytes({ precision: "fp8" }));
  const t = storageTable(1_000_000);
  assert.equal(t.baselineBytes, 3_072_000_000);
  assert.equal(t.rows.find((r) => r.dim === 64 && r.precision === "float32").compression, 12);
  assert.equal(t.rows.find((r) => r.dim === 64 && r.precision === "binary").compression, 384);
  assert.equal(formatBytes(512), "512 B");
  assert.equal(formatBytes(3_072_000_000), "2.86 GB");
});

test("ranking metrics: rankByQuery ties, Kendall tau-b, recall@k, retention + aggregation", () => {
  const r = rankByQuery([1, 0], [[1, 0], [0, 1], [1, 0]]);
  assert.deepEqual(r.map((x) => x.index), [0, 2, 1]);
  assert.equal(r[0].rank, 1);
  assert.equal(kendallTau([1, 2, 3, 4], [1, 2, 3, 4]), 1);
  assert.equal(kendallTau([1, 2, 3, 4], [4, 3, 2, 1]), -1);
  assert.ok(near(kendallTau([1, 2, 3], [1, 3, 2]), 1 / 3));
  assert.equal(recallAtK(r, r, 2), 1);
  assert.equal(recallAtK(r, [...r].reverse(), 1), 0);

  const docs = [rawVec(10), rawVec(11), rawVec(12), rawVec(13)];
  const query = docs[2].map((x, i) => x + (i % 5 === 0 ? 0.05 : 0));
  const rows = retentionForQuery(query, docs, { relevantIndex: 2 });
  assert.equal(rows.length, 5);
  const full = rows.find((x) => x.dim === 768);
  assert.equal(full.tau, 1);
  assert.equal(full.top1Agrees, true);
  assert.equal(full.top1Correct, true);
  assert.equal(full.compression, 1);
  assert.equal(rows[0].compression, 12);
  const agg = aggregateRetention([rows, rows]);
  assert.equal(agg.length, 5);
  assert.equal(agg.at(-1).meanTau, 1);
  assert.equal(agg.at(-1).top1Accuracy, 1);
});

test("1-bit binary quantization: sign packing, popcount Hamming, Hamming rank", () => {
  const bits = binarize([0.5, -1, 2, 0, 3, -2, 1, 1, 0.1]);
  assert.equal(bits.length, 2);
  assert.equal(bits[0], 0b11010101);
  assert.equal(bits[1], 0b1);
  assert.equal(hammingDistance(new Uint8Array([0xff]), new Uint8Array([0x0f])), 4);
  const ranked = hammingRank([1, 1, -1, -1], [[-1, -1, 1, 1], [1, 1, -1, 1], [1, 1, -1, -1]]);
  assert.deepEqual(ranked.map((x) => x.index), [2, 1, 0]);
  assert.equal(ranked[0].distance, 0);
  assert.equal(ranked[2].score, 0);
});

test("PCA + Procrustes: deterministic layout, rotation/reflection recovery, spread normalization, lerp", () => {
  const vecs = [rawVec(1), rawVec(2), rawVec(3), rawVec(4), rawVec(5)].map((v) =>
    matryoshkaEmbed(v, 64).vector
  );
  const a = fitPca2D(vecs);
  const b = fitPca2D(vecs);
  assert.deepEqual(a.points, b.points);
  assert.ok(a.explained > 0 && a.explained <= 1);
  const target = [{ x: 0, y: 1 }, { x: 1, y: 0 }, { x: -1, y: -0.5 }, { x: 0.3, y: 0.2 }];
  const rotated = target.map((p) => ({ x: -p.y, y: p.x }));
  const reflected = target.map((p) => ({ x: p.x, y: -p.y }));
  for (const src of [rotated, reflected]) {
    const out = alignPoints2D(src, target);
    out.forEach((p, i) => {
      assert.ok(near(p.x, target[i].x, 1e-9) && near(p.y, target[i].y, 1e-9));
    });
  }
  const spread = normalizeSpread([{ x: 2, y: 0 }, { x: -2, y: 0 }]);
  assert.ok(near(Math.hypot(spread[0].x, spread[0].y), 1));
  assert.deepEqual(lerpPoints([{ x: 0, y: 0 }], [{ x: 2, y: 4 }], 0.5), [{ x: 1, y: 2 }]);
});

test("clustering: seeded k-means, agglomerative, silhouette, pair agreement", () => {
  const vs = [[1, 0, 0], [0.95, 0.05, 0], [0, 1, 0], [0.05, 0.95, 0], [0, 0, 1], [0, 0.05, 0.95]]
    .map((v) => l2Normalize(v).vector);
  const km = kMeans(vs, 3, { seed: 7 });
  assert.deepEqual(km.assignments, kMeans(vs, 3, { seed: 7 }).assignments);
  assert.equal(new Set(km.assignments).size, 3);
  assert.equal(km.assignments[0], km.assignments[1]);
  assert.equal(km.assignments[2], km.assignments[3]);
  const ag = agglomerative(vs, 3);
  assert.deepEqual(ag.assignments, [0, 0, 1, 1, 2, 2]);
  assert.equal(ag.merges.length, 3);
  assert.ok(silhouetteScore(vs, ag.assignments) > 0.8);
  assert.equal(pairAgreement(km.assignments, ag.assignments), 1);
  assert.ok(pairAgreement([0, 0, 1, 1], [0, 1, 0, 1]) < 1);
  assert.equal(cosineMatrix(vs)[0][0], 1);
});

test("funnel: 64-d filter → 768-d shortlist → reranker candidates + cost accounting + rank shifts", () => {
  const docs = Array.from({ length: 16 }, (_, i) => rawVec(100 + i));
  const q = docs[5].map((x, i) => x + (i % 7 === 0 ? 0.08 : 0));
  const f = funnelRetrieve(q, docs, { coarseDim: 64, shortlist: 8, rerankK: 4 });
  assert.equal(f.shortlist.length, 8);
  assert.equal(f.fine.length, 8);
  assert.equal(f.rerankCandidates.length, 4);
  assert.equal(f.fine[0].index, 5);
  assert.equal(f.multiplyAdds, 16 * 64 + 8 * 768);
  assert.equal(f.bruteForceMultiplyAdds, 16 * 768);
  assert.ok(f.shortlistRecall >= 0 && f.shortlistRecall <= 1);
  const shifts = rankShifts([f.coarse.slice(0, 8), f.fine]);
  assert.equal(shifts.length, 8);
  assert.ok(shifts.every((s) => s.ranks.length === 2));
});

test("documents: RFC 4180 CSV, JSON, Markdown, TXT parsing + formula-safe CSV/MD/JSON export", () => {
  assert.deepEqual(parseCsv('a,b\r\n"x, y","he said ""hi""\nnext"\r\n'), [["a", "b"], [
    "x, y",
    'he said "hi"\nnext',
  ]]);
  const csv = parseDocuments("title,text\nA,search_document: first\nB,second", "kb.csv");
  assert.equal(csv.format, "csv");
  assert.deepEqual(csv.docs.map((d) => [d.title, d.text]), [["A", "first"], ["B", "second"]]);
  const noText = parseDocuments("name,notes\nA,long notes here\nB,more notes", "x.csv");
  assert.equal(noText.docs[0].text, "long notes here");
  assert.equal(noText.warnings.length, 1);
  // Ragged CSV: whitespace-only title falls back to "Row N", short row missing text column skipped cleanly
  const ragged = parseDocuments(
    'title,text,extra\n"   ",first body\nShortOnly\nValidTitle,second body,ok',
    "ragged.csv",
  );
  assert.deepEqual(ragged.docs.map((d) => [d.title, d.text]), [["Row 1", "first body"], [
    "ValidTitle",
    "second body",
  ]]);
  const json = parseDocuments(
    JSON.stringify({ documents: [{ title: "T", content: "C" }, "plain"] }),
    "d.json",
  );
  assert.deepEqual(json.docs.map((d) => d.text), ["C", "plain"]);
  assert.throws(() => parseDocuments("{bad", "x.json"), /Invalid JSON/);
  assert.throws(() => parseDocuments("{}", "x.json"), /array/);
  const md = parseDocuments("# Intro\nHello **world**\n\nSecond para\n## Next\nThird", "n.md");
  assert.deepEqual(md.docs.map((d) => d.title), ["Intro", "Intro", "Next"]);
  const txt = parseDocuments("one\n\ntwo\n\nthree", "a.txt");
  assert.equal(txt.docs.length, 3);
  assert.equal(parseDocuments("l1\nl2", "a.txt").docs.length, 2);
  const many = parseDocuments(
    Array.from({ length: 205 }, (_, i) => `doc ${i}`).join("\n"),
    "m.txt",
  );
  assert.equal(many.docs.length, 200);

  assert.equal(escapeCsvCell("=1+2"), "'=1+2");
  assert.equal(escapeCsvCell("  @cmd"), "'  @cmd");
  assert.equal(escapeCsvCell("\tx"), "'\tx");
  assert.equal(escapeCsvCell('a "b", c'), '"a ""b"", c"');
  assert.equal(
    formatExportCsv([{ a: "-3", b: "ok, fine" }], ["a", "b"]),
    'a,b\r\n\'-3,"ok, fine"\r\n',
  );
  assert.equal(
    formatExportMarkdown([{ a: "x|y", b: "+1" }], ["a", "b"]),
    "| a | b |\n| --- | --- |\n| x\\|y | '+1 |\n",
  );
  const j = JSON.parse(formatExportJson({ rows: [1] }));
  assert.equal(j.model, UPSTREAM_MODEL);
  assert.deepEqual(j.rows, [1]);
});

test("grounded presets are internally consistent", () => {
  assert.equal(BENCHMARK.docs.length, 12);
  assert.equal(BENCHMARK.queries.length, 8);
  for (const q of BENCHMARK.queries) {
    assert.ok(q.relevant >= 0 && q.relevant < BENCHMARK.docs.length);
  }
  assert.equal(CONSTELLATION.length, 20);
  for (const t of CONSTELLATION_TOPICS) {
    assert.equal(CONSTELLATION.filter((c) => c.topic === t).length, 5);
  }
  for (const p of FUNNEL_PRESETS) assert.equal(p.docs.length, 16);
  for (const p of OVERVIEW_PRESETS) assert.ok(p.docs.length >= 6 && p.query);
  assert.equal(PRACTICAL_SAMPLE.length, 12);
  assert.equal(WASM_DTYPE, "q8");
  assert.equal(WASM_SIZE_MB, 137.3);
});

// ── Lifecycle (fake workers) ──────────────────────────────────────────────────

class FakeWorker {
  constructor(url) {
    this.url = String(url);
    this.sent = [];
    this.listeners = { message: [], error: [], messageerror: [] };
    this.terminated = false;
  }
  addEventListener(t, fn) {
    this.listeners[t].push(fn);
  }
  postMessage(m) {
    this.sent.push(m);
  }
  terminate() {
    this.terminated = true;
  }
  emit(data) {
    for (const fn of this.listeners.message) fn({ data });
  }
  crash(message) {
    for (const fn of this.listeners.error) fn({ message, preventDefault() {} });
  }
}

test("NomicEngine: coalesced load, strict FIFO, batch progress, per-id errors, crash teardown, Retry, isDisposed", async () => {
  const workers = [];
  const engine = new NomicEngine({
    workerFactory: (u) => (workers.push(new FakeWorker(u)), workers.at(-1)),
  });
  const l1 = engine.load();
  const l2 = engine.load();
  assert.equal(workers.length, 1);
  assert.ok(workers[0].url.endsWith("/models/nomic-embed-text-v1-5/worker.js"));
  assert.equal(workers[0].sent.filter((m) => m.type === "load").length, 1, "load is coalesced");
  workers[0].emit({ type: "ready", device: "wasm", dtype: "q8", dim: 768 });
  assert.equal((await l1).dtype, "q8");
  assert.equal((await l2).dim, 768);

  const batches = [];
  const e1 = engine.embed(["search_query: a"], {
    dim: 64,
    onBatch: (d, t) => batches.push([d, t]),
  });
  const e2 = engine.embed(["search_document: b"]);
  const embeds = () => workers[0].sent.filter((m) => m.type === "embed");
  assert.equal(embeds().length, 1, "only one in-flight embed");
  assert.equal(embeds()[0].dim, 64);
  const id1 = embeds()[0].id;
  workers[0].emit({ type: "batch", id: id1, done: 8, total: 16 });
  workers[0].emit({ type: "result", id: id1, raw: [[1]], nanCount: 0 });
  assert.deepEqual((await e1).raw, [[1]]);
  assert.deepEqual(batches, [[8, 16]]);
  assert.equal(embeds().length, 2, "next job pumped after result");
  workers[0].emit({ type: "error", id: embeds()[1].id, message: "boom" });
  await assert.rejects(e2, /boom/);

  // Crash → teardown; Retry spawns a fresh worker; stale messages from the old worker are ignored.
  const e3 = engine.embed(["x"]);
  workers[0].crash("OOM");
  await assert.rejects(e3, /OOM/);
  assert.equal(workers[0].terminated, true);
  assert.equal(engine.ready, false);
  const l3 = engine.load();
  assert.equal(workers.length, 2);
  workers[0].emit({ type: "ready" });
  assert.equal(engine.ready, false, "late message from terminated worker ignored");
  workers[1].emit({ type: "ready", dtype: "q8" });
  await l3;

  // Load-phase error tears down for clean Retry.
  const e4 = engine.embed(["y"]);
  engine.dispose("Released by user");
  const err = await e4.catch((x) => x);
  assert.equal(err.isDisposed, true);
  assert.equal(workers[1].sent.at(-1).type, "dispose");
  assert.equal(workers[1].terminated, true);
  const l4 = engine.load();
  workers[2].emit({ type: "error", id: null, message: "fetch failed" });
  await assert.rejects(l4, /fetch failed/);
  assert.equal(workers[2].terminated, true);
  await assert.rejects(engine.embed(["z"]), /not initialised/);
});

test("RerankerClient: loads the Stage 2 worker, serializes rerank, rejects with isDisposed on release", async () => {
  const workers = [];
  const rr = new RerankerClient({
    workerFactory: (u) => (workers.push(new FakeWorker(u)), workers.at(-1)),
  });
  const l = rr.load();
  assert.ok(workers[0].url.endsWith("/models/nomic-embed-text-v1-5/reranker-worker.js"));
  workers[0].emit({ type: "ready", device: "wasm", dtype: "q8" });
  await l;
  const p1 = rr.rerank("q", ["a", "b"]);
  const p2 = rr.rerank("q", ["c"]);
  const sent = () => workers[0].sent.filter((m) => m.type === "rerank");
  assert.equal(sent().length, 1);
  assert.deepEqual(sent()[0].passages, ["a", "b"]);
  workers[0].emit({
    type: "result",
    id: sent()[0].id,
    logits: [2, -1],
    probs: [0.88, 0.27],
    nanCount: 0,
  });
  assert.deepEqual((await p1).logits, [2, -1]);
  rr.dispose();
  const err = await p2.catch((x) => x);
  assert.equal(err.isDisposed, true);
});

// ── Static contracts ──────────────────────────────────────────────────────────

test("worker.js + reranker-worker.js: literal ids, q8/wasm, shared TRANSFORMERS_URL, epochs, FIFO, raw mean pooling", () => {
  const w = fs.readFileSync(path.join(DIR, "worker.js"), "utf8");
  assert.match(w, /import \{ TRANSFORMERS_URL \} from "\/web-ai-showcase\/lib\/webai\.js"/);
  assert.match(w, /pipeline\("feature-extraction", "nomic-ai\/nomic-embed-text-v1\.5"/);
  assert.match(w, /device: "wasm"/);
  assert.match(w, /dtype: "q8"/);
  assert.match(w, /pooling: "mean", normalize: false/);
  assert.match(w, /let loadEpoch = 0/);
  assert.match(w, /let disposeEpoch = 0/);
  assert.match(w, /let opQueue = Promise\.resolve\(\)/);
  assert.match(w, /loadingPromise/);
  assert.match(w, /dispose\?\.\(\)/);
  assert.match(w, /cancelledByEpoch/);
  assert.match(w, /nanCount/);
  assert.match(w, /matryoshkaEmbed\(vec, dim\)/);
  const r = fs.readFileSync(path.join(DIR, "reranker-worker.js"), "utf8");
  assert.match(r, /pipeline\("text-classification", "Xenova\/ms-marco-MiniLM-L-6-v2"/);
  assert.match(r, /device: "wasm"/);
  assert.match(r, /dtype: "q8"/);
  assert.match(r, /text_pair/);
  assert.match(r, /let disposeEpoch = 0/);
});

test("all 5 routes satisfy the design, a11y, lifecycle, show-code, and currency contracts", () => {
  const own = fs.readdirSync(DIR, { recursive: true }).filter((f) =>
    fs.statSync(path.join(DIR, f)).isFile()
  );
  assert.ok(!own.some((f) => /acceptance\.json$/.test(f)), "no acceptance.json");
  assert.ok(!own.some((f) => /\.(png|jpe?g|webp|gif|mp3|wav|ogg)$/i.test(f)), "no bundled media");
  for (const f of own) {
    const src = fs.readFileSync(path.join(DIR, f), "utf8");
    assert.doesNotMatch(src, /\.innerHTML\b/, `${f}: no innerHTML`);
    assert.doesNotMatch(src, /--ok\b|--err\b/, `${f}: use --good/--bad tokens`);
    assert.doesNotMatch(
      src,
      /@huggingface\/transformers@/,
      `${f}: write "Transformers.js 3.7.5" in prose (currency trap)`,
    );
    if (/\.(css|js|mjs)$/.test(f)) {
      assert.doesNotMatch(src, /#[0-9a-fA-F]{3,8}\b/, `${f}: no raw hex colours`);
    }
  }
  const testSrc = fs.readFileSync(new URL(import.meta.url), "utf8");
  assert.doesNotMatch(
    testSrc,
    new RegExp("@huggingface/transformers" + "@\\d"),
    "test file obeys the currency trap too",
  );

  const css = fs.readFileSync(path.join(DIR, "nomic.css"), "utf8");
  assert.match(css, /\.nm-upload:has\(input:focus-visible\)/);
  assert.match(css, /\.nm-upload:focus-within/);
  assert.match(css, /\.nm-upload input\[type="file"\] \{[^}]*inset: 0[^}]*min-block-size: 44px/s);

  for (const rel of ROUTES) {
    const html = fs.readFileSync(path.join(DIR, rel), "utf8");
    assert.match(html, /<main[\s>]/, `${rel}: <main>`);
    assert.match(html, /<nav class="crumbs"/, `${rel}: crumbs`);
    const ladder = /<nav class="ladder-nav"[^>]*>([\s\S]*?)<\/nav>/.exec(html);
    assert.ok(ladder, `${rel}: ladder-nav`);
    assert.equal((ladder[1].match(/<a /g) || []).length, 5, `${rel}: 5 ladder links`);
    assert.equal(
      (ladder[1].match(/aria-current="page"/g) || []).length,
      1,
      `${rel}: one current rung`,
    );
    assert.match(html, /\/web-ai-showcase\/public\/styles\.css/);
    assert.match(html, /min-block-size: 44px/);
    assert.match(html, /createModelLoader\(\{/);
    assert.match(html, /label: "/, `${rel}: explicit loader label`);
    assert.match(html, /modelId: "nomic-ai\/nomic-embed-text-v1\.5"/, `${rel}: literal repo id`);
    assert.match(html, /onDispose:/);
    assert.match(html, /pagehide/);
    assert.match(html, /isDisposed/, `${rel}: suppress Release cancellations`);
    assert.match(html, /role="status" aria-live="polite"/);
    assert.match(html, /classList\.toggle\("err"/);
    const styles = [...html.matchAll(/<style>([\s\S]*?)<\/style>/g)].map((m) => m[1]).join("\n");
    assert.doesNotMatch(styles, /#[0-9a-fA-F]{3,8}\b/, `${rel}: no raw hex in <style>`);
    assert.doesNotMatch(html, /style="[^"]*#[0-9a-fA-F]{3,8}/, `${rel}: no raw hex inline`);

    const panels = [
      ...html.matchAll(
        /<details class="show-code" data-src="([^"]+)" data-lines="(\d+)-(\d+)"[^>]*>\s*<summary>([^<]+)<\/summary>/g,
      ),
    ];
    assert.ok(panels.length >= 2, `${rel}: show-code panels`);
    for (const [, src, a, b, summary] of panels) {
      assert.match(summary, /^Show the code — \S/, `${rel}: descriptive summary`);
      const lines = fs.readFileSync(path.resolve(path.dirname(path.join(DIR, rel)), src), "utf8")
        .split("\n");
      assert.match(
        lines[Number(a) - 1],
        /^(?:export\s+)?(?:async\s+)?function\s+\w+\(/,
        `${rel} ${src}:${a} opens a function`,
      );
      assert.equal(lines[Number(b) - 1], "}", `${rel} ${src}:${b} closes the function`);
      const fnName = /function\s+(\w+)\(/.exec(lines[Number(a) - 1])[1];
      assert.ok(summary.includes(`${fnName}(`), `${rel}: summary names ${fnName}()`);
    }
    // Busy guards + concurrency hygiene.
    assert.match(html, /runSeq/);
    assert.match(html, /busy\) return|s1Busy \|\| s2Busy/);
  }

  const practical = fs.readFileSync(path.join(DIR, "practical/index.html"), "utf8");
  assert.match(
    practical,
    /<label class="nm-upload" id="dropZone">[\s\S]*?<input id="fileInput" type="file" multiple accept="\.txt,\.md/,
  );
  assert.match(
    practical,
    /formatExportCsv\(snapshot\.rows, snapshot\.columns\)/,
    "export aligned to rendered snapshot",
  );
  assert.match(practical, /renderSeq/);
  assert.match(practical, /uploadSeq/);
  assert.match(practical, /if \(myUpload !== uploadSeq\) return/);
  assert.match(
    practical,
    /onDispose:\s*\(\)\s*=>\s*\{[\s\S]*?index = null;[\s\S]*?lastQuery = null;/,
  );
  assert.match(practical, /yieldToMain/);
  const basics = fs.readFileSync(path.join(DIR, "basics/index.html"), "utf8");
  assert.match(basics, /onDispose:\s*\(\)\s*=>\s*\{[\s\S]*?cache\.clear\(\);/);
  const wild = fs.readFileSync(path.join(DIR, "wild/index.html"), "utf8");
  assert.match(wild, /<canvas[\s\S]*?id="mapCanvas"[\s\S]*?tabindex="0"/);
  assert.match(wild, /ArrowRight/);
  assert.match(wild, /prefers-reduced-motion/);
  assert.match(wild, /hammingRank/);
  assert.match(wild, /onDispose:\s*\(\)\s*=>\s*\{[\s\S]*?frames = null;/);

  const multi = fs.readFileSync(path.join(DIR, "multi-model/index.html"), "utf8");
  const pack = multi.indexOf("<div data-model-pack></div>");
  const cards = multi.indexOf('<div class="nm-stage-cards">');
  assert.ok(pack > 0 && pack < cards, "model pack mount above stage cards");
  const cardsBlock = multi.slice(cards, multi.indexOf('<p id="nomicErr"'));
  assert.doesNotMatch(
    cardsBlock,
    /class="status"/,
    "error status lines live OUTSIDE the stage cards",
  );
  assert.match(multi, /label: "Stage 1 · Nomic Embed Text v1\.5"/);
  assert.match(multi, /label: "Stage 2 · ms-marco-MiniLM-L-6-v2"/);
  assert.match(multi, /modelId: "Xenova\/ms-marco-MiniLM-L-6-v2"/);
  assert.match(
    multi,
    /function invalidateAll\(\)[\s\S]*?clearStage2\(\)/,
    "Stage 1 input changes clear stale Stage 2 output",
  );
  assert.match(multi, /onDispose:\s*\(\)\s*=>\s*\{[\s\S]*?docCache\.clear\(\);/);
  assert.match(
    multi,
    /\$\("queryInput"\), \$\("docsInput"\)|for \(const id of \["queryInput", "docsInput"\]\) \$\(id\)\.addEventListener\("input", \(\) => invalidateAll\(\)\)/,
  );
  assert.match(multi, /s1Seq/);
  assert.match(multi, /s2Seq/);

  // Exact NON_LITERAL_STAGE_PATTERNS guard matching scripts/check-portfolio-acceptance.mjs
  const blankNonScript = (src) => {
    const keep = new Uint8Array(src.length);
    const re = /<script\b[^>]*>([\s\S]*?)<\/script>/gi;
    let m;
    while ((m = re.exec(src))) {
      if (!m[1].length) continue;
      const start = m.index + m[0].indexOf(m[1]);
      for (let i = start; i < start + m[1].length; i++) keep[i] = 1;
    }
    return src.split("").map((ch, i) => (keep[i] || ch === "\n" ? ch : " ")).join("");
  };
  const blankStringsAndComments = (src) => {
    const out = src.split("");
    let i = 0;
    while (i < src.length) {
      const ch = src[i];
      if (ch === "/" && src[i + 1] === "/") {
        while (i < src.length && src[i] !== "\n") out[i++] = " ";
      } else if (ch === "/" && src[i + 1] === "*") {
        while (i < src.length && !(src[i] === "*" && src[i + 1] === "/")) {
          if (src[i] !== "\n") out[i] = " ";
          i++;
        }
        for (let k = 0; k < 2 && i < src.length; k++, i++) if (src[i] !== "\n") out[i] = " ";
      } else if (ch === '"' || ch === "'" || ch === "`") {
        const quote = ch;
        i++;
        while (i < src.length && src[i] !== quote) {
          if (quote !== "`" && src[i] === "\n") break;
          if (src[i] !== "\n") out[i] = " ";
          i++;
          if (src[i - 1] === "\\" && i < src.length) {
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
  };
  const NON_LITERAL_STAGE_PATTERNS = [
    /\bpipeline\s*\(\s*["'`][^"'`]*["'`]\s*,\s*(?!["'`)\s])/g,
    /(?<![\w$-])modelId\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
    /(?<![\w$-])model\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
    /\bfrom_?pretrained\s*\(\s*(?!["'`)\s])/gi,
  ];
  for (const f of own.filter((p) => /\.(js|mjs|html)$/.test(p))) {
    const src = fs.readFileSync(path.join(DIR, f), "utf8");
    const scan = blankStringsAndComments(f.endsWith(".html") ? blankNonScript(src) : src);
    for (const re of NON_LITERAL_STAGE_PATTERNS) {
      re.lastIndex = 0;
      const m = re.exec(scan);
      assert.equal(
        m,
        null,
        `${f}: unexpected non-literal stage pattern "${m ? src.slice(m.index, m.index + 60) : ""}"`,
      );
    }
  }
});

test("conformance.json and _questions.json are schema-valid", () => {
  const conf = JSON.parse(fs.readFileSync(path.join(DIR, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(conf), []);
  assert.equal(conf.identity.hfId, "nomic-ai/nomic-embed-text-v1.5");
  const q = JSON.parse(fs.readFileSync(path.join(DIR, "_questions.json"), "utf8"));
  assert.deepEqual(validateCritique(q), []);
  assert.ok(q.guidanceConsulted.length >= 2);
  for (const g of q.followUpGoals) assert.ok(["additive-demo", "targeted-fix"].includes(g.kind));
});
