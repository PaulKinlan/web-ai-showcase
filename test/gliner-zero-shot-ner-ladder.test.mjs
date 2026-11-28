import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  addEntityLabels,
  aggregateEntitySentiments,
  buildEntityGraph,
  buildStructuredRecord,
  chunkTextWithOffsets,
  DOCUMENT_PRESETS,
  escapeCsvCell,
  extractEntityContexts,
  formatEntitiesCsv,
  formatEntitiesJson,
  formatSentimentReport,
  GRAPH_PRESETS,
  hasCrossingOverlap,
  hasSpanOverlap,
  mergeChunkSpans,
  parseEntityLabels,
  removeEntityLabel,
  resolveSpans,
  SCHEMA_PRESETS,
  SENTIMENT_PRESETS,
  splitSentencesWithOffsets,
  stepForceLayout,
} from "../models/gliner-zero-shot-ner/gliner-core.mjs";

import {
  GLINER_CSS,
  GlinerEngine,
  SentimentStageClient,
} from "../models/gliner-zero-shot-ner/gliner.js";

const ROOT = path.resolve(import.meta.dirname, "..");

test("preset suites cover all required domains cleanly", () => {
  assert.ok(SCHEMA_PRESETS.length >= 5);
  const schemaIds = new Set(SCHEMA_PRESETS.map((p) => p.id));
  for (const id of ["medical", "financial", "legal", "tech", "reviews"]) {
    assert.ok(schemaIds.has(id), `missing schema preset ${id}`);
  }
  assert.ok(DOCUMENT_PRESETS.length >= 4);
  assert.ok(GRAPH_PRESETS.length >= 3);
  assert.ok(SENTIMENT_PRESETS.length >= 4);
  for (const list of [SCHEMA_PRESETS, DOCUMENT_PRESETS, GRAPH_PRESETS, SENTIMENT_PRESETS]) {
    for (const item of list) {
      assert.ok(item.text.trim().length > 40, `${item.id} has substantial text`);
      assert.ok(item.labels.length >= 3, `${item.id} defines >= 3 labels`);
    }
  }
});

test("parseEntityLabels, addEntityLabels, and removeEntityLabel normalize and deduplicate cleanly", () => {
  assert.deepEqual(
    parseEntityLabels(" Person , COMPANY; location\ncompany,  side   effect , "),
    ["person", "company", "location", "side effect"],
  );
  assert.deepEqual(parseEntityLabels(["Medication", "dosage, medication", "  "]), [
    "medication",
    "dosage",
  ]);
  assert.deepEqual(parseEntityLabels("a,b,c,d,e", { maxLabels: 3 }), ["a", "b", "c"]);
  assert.deepEqual(addEntityLabels(["person", "company"], "Location, PERSON, date"), [
    "person",
    "company",
    "location",
    "date",
  ]);
  assert.deepEqual(removeEntityLabel(["person", "company", "date"], " Company "), [
    "person",
    "date",
  ]);
});

test("resolveSpans enforces Flat non-overlapping vs Nested contained semantics and rejects crossings", () => {
  // Adjacent half-open spans [0, 5) and [5, 10) share zero chars -> NOT overlapping
  assert.equal(hasSpanOverlap({ start: 0, end: 5 }, { start: 5, end: 10 }), false);
  assert.equal(hasSpanOverlap({ start: 0, end: 6 }, { start: 5, end: 10 }), true);
  assert.equal(hasCrossingOverlap({ start: 0, end: 10 }, { start: 4, end: 10 }), false); // contained
  assert.equal(hasCrossingOverlap({ start: 0, end: 8 }, { start: 4, end: 12 }), true); // crossing

  // "University of California" [0..24] contains "California" [14..24]; crossing span "of California in" [11..27]
  const raw = [
    { text: "University of California", start: 0, end: 24, type: "organization", score: 0.92 },
    { text: "California", start: 14, end: 24, type: "location", score: 0.85 },
    { text: "of California in", start: 11, end: 27, type: "phrase", score: 0.78 },
    { text: "University of California", start: 0, end: 24, type: "location", score: 0.62 },
    { text: "1976", start: 31, end: 35, type: "date", score: 0.31 },
  ];

  // Flat NER at 0.50: keeps outer org only, drops nested California, crossing phrase, duplicate bounds, and low-score date
  const flat = resolveSpans(raw, { threshold: 0.5, flatNer: true });
  assert.equal(flat.length, 1);
  assert.equal(flat[0].text, "University of California");
  assert.equal(flat[0].type, "organization");
  assert.equal(flat[0].nested, false);

  // Nested NER at 0.50: keeps outer org AND nested inner California, still rejects crossing + duplicate bounds
  const nested = resolveSpans(raw, { threshold: 0.5, flatNer: false });
  assert.equal(nested.length, 2);
  assert.equal(nested[0].text, "University of California");
  assert.equal(nested[0].nested, false);
  assert.equal(nested[1].text, "California");
  assert.equal(nested[1].nested, true);

  // Lowering threshold to 0.25 surfaces "1976" from the same raw candidate pool
  const lowThr = resolveSpans(raw, { threshold: 0.25, flatNer: false });
  assert.equal(lowThr.length, 3);
  assert.equal(lowThr[2].text, "1976");
});

test("chunkTextWithOffsets and mergeChunkSpans preserve exact global offsets and deduplicate overlaps", () => {
  const shortChunks = chunkTextWithOffsets("Apple was founded by Steve Jobs.", { maxWords: 50 });
  assert.equal(shortChunks.length, 1);
  assert.equal(shortChunks[0].charStart, 0);
  assert.equal(shortChunks[0].text, "Apple was founded by Steve Jobs.");

  const words = [];
  for (let i = 0; i < 65; i++) words.push(`token${i}`);
  const fullText = words.join(" ");
  const chunks = chunkTextWithOffsets(fullText, { maxWords: 25, overlapWords: 5 });
  assert.ok(chunks.length >= 3, `expected >= 3 chunks, got ${chunks.length}`);
  for (const ch of chunks) {
    assert.equal(fullText.slice(ch.charStart, ch.charEnd), ch.text);
  }
  assert.equal(chunks[0].charStart, 0);
  assert.equal(chunks.at(-1).charEnd, fullText.length);

  // Simulate duplicate entity detected in overlap region of chunk 0 and chunk 1 with different scores
  const targetWord = "token22";
  const globalStart = fullText.indexOf(targetWord);
  const globalEnd = globalStart + targetWord.length;
  const c0Local = chunks[0].text.indexOf(targetWord);
  const c1Local = chunks[1].text.indexOf(targetWord);
  assert.ok(c0Local >= 0 && c1Local >= 0, "token22 sits inside the overlap window of chunk 0 and chunk 1");

  const merged = mergeChunkSpans(
    [
      {
        charStart: chunks[0].charStart,
        spans: [{ text: targetWord, start: c0Local, end: c0Local + targetWord.length, type: "id", score: 0.72 }],
      },
      {
        charStart: chunks[1].charStart,
        spans: [{ text: targetWord, start: c1Local, end: c1Local + targetWord.length, type: "id", score: 0.91 }],
      },
    ],
    { fullText, threshold: 0.5, flatNer: true },
  );
  assert.equal(merged.length, 1);
  assert.equal(merged[0].start, globalStart);
  assert.equal(merged[0].end, globalEnd);
  assert.equal(merged[0].score, 0.91);
  assert.equal(fullText.slice(merged[0].start, merged[0].end), targetWord);
});

test("buildStructuredRecord, formatEntitiesJson, and formatEntitiesCsv escape CSV/JSON properly", () => {
  const spans = [
    { type: "company", text: 'Acme, "Global" Corp', start: 0, end: 19, score: 0.95 },
    { type: "company", text: 'acme, "global" corp', start: 30, end: 49, score: 0.82 },
    { type: "note", text: "line1\nline2", start: 55, end: 66, score: 0.77 },
  ];
  const rec = buildStructuredRecord(spans, ["company", "person", "note"], { source: "test" });
  assert.equal(rec.fields.company.length, 1);
  assert.equal(rec.fields.company[0].count, 2);
  assert.equal(rec.fields.company[0].score, 0.95);
  assert.deepEqual(rec.fields.person, []);

  const json = formatEntitiesJson(rec);
  const parsed = JSON.parse(json);
  assert.equal(parsed.meta.uniqueEntities, 2);
  assert.equal(parsed.uniqueValues.company[0], 'Acme, "Global" Corp');

  assert.equal(escapeCsvCell('a,"b"\nc'), '"a,""b""\nc"');
  // Formula injection neutralization (must prefix leading =, +, -, @, tab, CR before RFC 4180 quoting)
  assert.equal(escapeCsvCell("=SUM(A1)"), "'=SUM(A1)");
  assert.equal(escapeCsvCell("+1-555"), "'+1-555");
  assert.equal(escapeCsvCell("-10%"), "'-10%");
  assert.equal(escapeCsvCell("@mchen"), "'@mchen");
  assert.equal(escapeCsvCell("\t=1+1"), "'\t=1+1");
  assert.equal(escapeCsvCell("  =1+1,2"), "\"'  =1+1,2\"");
  assert.equal(escapeCsvCell("\r=CMD()"), "\"'\r=CMD()\"");

  const csv = formatEntitiesCsv(spans);
  const lines = csv.split("\n");
  assert.equal(lines[0], "label,text,score,start,end");
  assert.ok(csv.includes('company,"Acme, ""Global"" Corp",0.9500,0,19'));
  assert.ok(csv.includes('note,"line1\nline2",0.7700,55,66'));

  const formulaCsv = formatEntitiesCsv([
    { type: "@handle", text: "=SUM(A1)", start: 0, end: 8, score: 0.9 },
  ]);
  assert.ok(formulaCsv.includes("'@handle,'=SUM(A1),0.9000,0,8"));
});

test("splitSentencesWithOffsets preserves exact offsets and handles abbreviations & versions", () => {
  const text =
    "Dr. Priya Nair released v2.4.0 at Acme Inc. for $4.82 million.\nNext quarter, U.S. sales jumped 18.4%! Is growth durable?";
  const sents = splitSentencesWithOffsets(text);
  assert.equal(sents.length, 3);
  for (const s of sents) {
    assert.equal(text.slice(s.start, s.end), s.text);
  }
  assert.match(sents[0].text, /^Dr\. Priya Nair.*\$4\.82 million\.$/);
  assert.match(sents[1].text, /^Next quarter, U\.S\. sales jumped 18\.4%!$/);
  assert.equal(sents[2].text, "Is growth durable?");
});

test("buildEntityGraph and stepForceLayout compute deterministic co-occurrence edges and finite positions", () => {
  const text =
    "Ashish Vaswani worked at Google Brain in 2017. Google Brain published Transformer in 2017.";
  const spans = [
    { text: "Ashish Vaswani", type: "person", start: text.indexOf("Ashish Vaswani"), end: text.indexOf("Ashish Vaswani") + 14, score: 0.96 },
    { text: "Google Brain", type: "org", start: text.indexOf("Google Brain"), end: text.indexOf("Google Brain") + 12, score: 0.91 },
    { text: "2017", type: "year", start: text.indexOf("2017"), end: text.indexOf("2017") + 4, score: 0.89 },
    { text: "Google Brain", type: "org", start: text.lastIndexOf("Google Brain"), end: text.lastIndexOf("Google Brain") + 12, score: 0.94 },
    { text: "Transformer", type: "model", start: text.indexOf("Transformer"), end: text.indexOf("Transformer") + 11, score: 0.93 },
    { text: "2017", type: "year", start: text.lastIndexOf("2017"), end: text.lastIndexOf("2017") + 4, score: 0.90 },
  ];

  const g1 = buildEntityGraph(text, spans);
  const g2 = buildEntityGraph(text, spans);
  assert.deepEqual(g1.nodes.map((n) => [n.id, n.x, n.y, n.degree]), g2.nodes.map((n) => [n.id, n.x, n.y, n.degree]));
  assert.equal(g1.nodes.length, 4);

  // Google Brain and 2017 co-occur in BOTH sentences -> edge weight 2!
  const gbYear = g1.edges.find(
    (e) =>
      (e.source === "org::google brain" && e.target === "year::2017") ||
      (e.target === "org::google brain" && e.source === "year::2017"),
  );
  assert.ok(gbYear, "expected edge between Google Brain and 2017");
  assert.equal(gbYear.weight, 2);

  // Pin node 0 and run force steps: pinned node stays fixed, all coords stay finite in [0.09, 0.91]
  const pinned = g1.nodes[0];
  const origX = pinned.x;
  const origY = pinned.y;
  for (let i = 0; i < 30; i++) {
    stepForceLayout(g1.nodes, g1.edges, { pinnedId: pinned.id });
  }
  assert.equal(pinned.x, origX);
  assert.equal(pinned.y, origY);
  for (const n of g1.nodes) {
    assert.ok(Number.isFinite(n.x) && n.x >= 0.09 && n.x <= 0.91);
    assert.ok(Number.isFinite(n.y) && n.y >= 0.09 && n.y <= 0.91);
  }
});

test("extractEntityContexts, aggregateEntitySentiments, and formatSentimentReport aggregate mixed entity sentiment", () => {
  const text =
    "Sony WH-1000XM5 has stellar noise cancellation. Unfortunately, Sony WH-1000XM5 has a clunky app. Harbor Cafe serves awful coffee.";
  const s1Start = text.indexOf("Sony WH-1000XM5");
  const s2Start = text.lastIndexOf("Sony WH-1000XM5");
  const s3Start = text.indexOf("Harbor Cafe");
  const spans = [
    { text: "Sony WH-1000XM5", type: "product", start: s1Start, end: s1Start + 15, score: 0.95 },
    { text: "Sony WH-1000XM5", type: "product", start: s2Start, end: s2Start + 15, score: 0.92 },
    { text: "Harbor Cafe", type: "place", start: s3Start, end: s3Start + 11, score: 0.88 },
  ];

  const ctx = extractEntityContexts(text, spans);
  assert.equal(ctx.entities.length, 2);
  assert.equal(ctx.uniqueSentencesToScore.length, 3);

  const scores = new Map([
    [0, { pos: 0.98, neg: 0.02, label: "POSITIVE", ms: 12 }],
    [1, { pos: 0.08, neg: 0.92, label: "NEGATIVE", ms: 11 }],
    [2, { pos: 0.03, neg: 0.97, label: "NEGATIVE", ms: 10 }],
  ]);

  const agg = aggregateEntitySentiments(ctx, scores);
  assert.equal(agg.summary.totalEntities, 2);
  assert.equal(agg.summary.mixedEntities, 1);
  assert.equal(agg.summary.negativeEntities, 1);
  assert.equal(agg.summary.positiveEntities, 0);

  const sony = agg.scorecards.find((c) => c.label === "Sony WH-1000XM5");
  assert.equal(sony.verdict, "MIXED");
  assert.equal(sony.positiveCount, 1);
  assert.equal(sony.negativeCount, 1);

  const cafe = agg.scorecards.find((c) => c.label === "Harbor Cafe");
  assert.equal(cafe.verdict, "NEGATIVE");

  const report = { meta: { stage1Ms: 55, stage2Ms: 33, labels: ["product", "place"] }, ...agg };
  const md = formatSentimentReport(report, "md");
  assert.match(md, /# Aspect-Based Entity Sentiment Report/);
  assert.match(md, /Sony WH-1000XM5/);
  assert.match(md, /\*\*MIXED\*\*/);
  assert.match(md, /\*\*NEGATIVE\*\*/);
  const parsedJson = JSON.parse(formatSentimentReport(report, "json"));
  assert.equal(parsedJson.scorecards.length, 2);

  // Markdown table cell sanitization collapses embedded newlines and escapes pipes
  const mdNewlines = formatSentimentReport(
    {
      meta: { stage1Ms: 10, stage2Ms: 10, labels: ["line1\nline2"] },
      summary: { totalEntities: 1, totalSentencesScored: 1, positiveEntities: 1, mixedEntities: 0, negativeEntities: 0 },
      scorecards: [
        {
          label: "Foo\nBar|Baz",
          type: "prod\r\nuct",
          verdict: "POSITIVE",
          avgPos: 0.95,
          mentions: 1,
          sentences: [{ label: "POSITIVE", pos: 0.95, neg: 0.05, text: "Great!" }],
        },
      ],
    },
    "md",
  );
  assert.ok(mdNewlines.includes("| Foo Bar\\|Baz | `prod uct` | **POSITIVE** | 95.0% | 1 |"));
});

test("GlinerEngine and SentimentStageClient enforce coalesced load, worker-identity error/messageerror recovery, and clean dispose", async () => {
  class MockWorker {
    constructor(url) {
      this.url = String(url);
      this.listeners = new Map();
      this.posted = [];
      this.terminated = 0;
    }
    addEventListener(type, fn) {
      this.listeners.set(type, fn);
    }
    postMessage(msg) {
      this.posted.push(msg);
    }
    terminate() {
      this.terminated++;
    }
    emit(type, evt) {
      this.listeners.get(type)?.(evt);
    }
  }

  // --- 1) GlinerEngine lifecycle ---
  const glWorkers = [];
  const gliner = new GlinerEngine({
    workerFactory: (url) => {
      const w = new MockWorker(url);
      glWorkers.push(w);
      return w;
    },
  });

  // Coalesce concurrent load() calls
  const pLoad1 = gliner.load();
  const pLoad2 = gliner.load();
  assert.equal(glWorkers.length, 1);
  assert.equal(glWorkers[0].posted.filter((m) => m.type === "load").length, 1);

  // Fatal "error" terminates worker, resets state, rejects all load waiters
  glWorkers[0].emit("error", { message: "WASM OOM" });
  await assert.rejects(pLoad1, /WASM OOM/);
  await assert.rejects(pLoad2, /WASM OOM/);
  assert.equal(glWorkers[0].terminated, 1);
  assert.equal(gliner.worker, null);
  assert.equal(gliner.ready, false);

  // Clicking Retry (load()) spawns a brand-new fresh worker!
  const pRetry = gliner.load();
  assert.equal(glWorkers.length, 2);
  // Stale event from terminated worker 0 MUST be ignored by worker-identity guard!
  glWorkers[0].emit("message", { data: { type: "ready", device: "stale" } });
  assert.equal(gliner.ready, false);

  glWorkers[1].emit("message", { data: { type: "ready", device: "wasm" } });
  assert.equal(await pRetry, "wasm");
  assert.equal(gliner.ready, true);

  // Fatal "messageerror" mid-extract terminates worker, rejects pending extract, allows fresh retry
  const pExt = gliner.extract("Apple", ["company"], 0.5);
  glWorkers[1].emit("messageerror", {});
  await assert.rejects(pExt, /deserialization/i);
  assert.equal(glWorkers[1].terminated, 1);
  assert.equal(gliner.worker, null);
  assert.equal(gliner.ready, false);

  // Fresh reload + dispose mid-extract immediately rejects without deadlock
  const pReload = gliner.load();
  assert.equal(glWorkers.length, 3);
  glWorkers[2].emit("message", { data: { type: "ready", device: "wasm" } });
  await pReload;
  const pExt2 = gliner.extract("Steve Jobs", ["person"], 0.5);
  gliner.dispose("Released mid-run");
  await assert.rejects(pExt2, /Released mid-run/);
  assert.equal(glWorkers[2].terminated, 1);
  assert.equal(gliner.worker, null);
  assert.equal(gliner.ready, false);

  // --- 2) SentimentStageClient lifecycle ---
  const sWorkers = [];
  const sent = new SentimentStageClient({
    workerFactory: (url) => {
      const w = new MockWorker(url);
      sWorkers.push(w);
      return w;
    },
  });
  const sLoad1 = sent.load();
  const sLoad2 = sent.load();
  assert.equal(sWorkers.length, 1);
  assert.match(sWorkers[0].url, /sentiment-classifier\/worker\.js$/);
  assert.equal(sWorkers[0].posted.filter((m) => m.type === "load").length, 1);

  sWorkers[0].emit("error", { message: "Stage 2 failed" });
  await assert.rejects(sLoad1, /Stage 2 failed/);
  await assert.rejects(sLoad2, /Stage 2 failed/);
  assert.equal(sWorkers[0].terminated, 1);
  assert.equal(sent.worker, null);

  // Retry spawns fresh worker and classifies cleanly by id
  const sRetry = sent.load();
  assert.equal(sWorkers.length, 2);
  sWorkers[1].emit("message", { data: { type: "ready", device: "wasm" } });
  assert.equal(await sRetry, "wasm");
  const clsPromise = sent.classify("Great sound quality!");
  const reqMsg = sWorkers[1].posted.find((m) => m.type === "run");
  assert.ok(reqMsg && reqMsg.id > 0);
  sWorkers[1].emit("message", {
    data: { type: "result", id: reqMsg.id, pos: 0.99, neg: 0.01, label: "POSITIVE", ms: 14, device: "wasm" },
  });
  const clsRes = await clsPromise;
  assert.equal(clsRes.label, "POSITIVE");

  // Dispose mid-flight rejects cleanly
  const clsInFlight = sent.classify("Terrible battery.");
  sent.dispose("Stage 2 cleared");
  await assert.rejects(clsInFlight, /Stage 2 cleared/);
  assert.equal(sWorkers[1].terminated, 1);
  assert.equal(sent.worker, null);
});

test("GlinerEngine and SentimentStageClient serialize concurrent calls strictly FIFO, isolate unmatched msg.id, and tear down worker on load-phase error", async () => {
  class MockWorker {
    constructor(url) {
      this.url = String(url);
      this.listeners = new Map();
      this.posted = [];
      this.terminated = 0;
    }
    addEventListener(type, fn) {
      this.listeners.set(type, fn);
    }
    postMessage(msg) {
      this.posted.push(msg);
    }
    terminate() {
      this.terminated++;
    }
    emit(type, evt) {
      this.listeners.get(type)?.(evt);
    }
  }

  // --- 1) GlinerEngine: load-phase { type: "error" } tears down worker + Retry spawns fresh worker ---
  const glWorkers = [];
  const gliner = new GlinerEngine({
    workerFactory: (url) => {
      const w = new MockWorker(url);
      glWorkers.push(w);
      return w;
    },
  });
  const pLoadFail = gliner.load();
  glWorkers[0].emit("message", { data: { type: "error", message: "HTTP 503 fetching ONNX" } });
  await assert.rejects(pLoadFail, /HTTP 503/);
  assert.equal(glWorkers[0].terminated, 1, "load-phase error message must terminate worker");
  assert.equal(gliner.worker, null, "load-phase error message must null worker");

  const pLoadOk = gliner.load();
  assert.equal(glWorkers.length, 2, "Retry after load-phase error spawns fresh worker");
  glWorkers[1].emit("message", { data: { type: "ready", device: "wasm" } });
  await pLoadOk;

  // --- 2) GlinerEngine: FIFO outbound serialization + unmatched msg.id isolation ---
  const p1 = gliner.extract("First", ["company"], 0.5);
  const p2 = gliner.extract("Second", ["person"], 0.5);
  const p3 = gliner.extract("Third", ["location"], 0.5);
  const extractPosts1 = glWorkers[1].posted.filter((m) => m.type === "extract");
  assert.equal(extractPosts1.length, 1, "strictly one extract request posted in flight at a time");
  assert.equal(extractPosts1[0].text, "First");

  // Unmatched result/error id MUST be ignored cleanly without resolving or rejecting p1!
  glWorkers[1].emit("message", { data: { type: "result", id: 99999, spans: [{ text: "stale" }], ms: 1 } });
  glWorkers[1].emit("message", { data: { type: "error", id: 88888, message: "stale error" } });
  assert.equal(glWorkers[1].posted.filter((m) => m.type === "extract").length, 1, "unmatched ids must not advance queue");

  // Resolve p1 -> dispatches p2 (and still NOT p3)
  glWorkers[1].emit("message", { data: { type: "result", id: extractPosts1[0].id, spans: [{ text: "First" }], ms: 5 } });
  const r1 = await p1;
  assert.equal(r1.spans[0].text, "First");

  const extractPosts2 = glWorkers[1].posted.filter((m) => m.type === "extract");
  assert.equal(extractPosts2.length, 2, "second extract dispatched only after first settled");
  assert.equal(extractPosts2[1].text, "Second");

  // Dispose while p2 is in-flight and p3 is queued -> BOTH reject cleanly!
  gliner.dispose("Queue flushed on dispose");
  await assert.rejects(p2, /Queue flushed on dispose/);
  await assert.rejects(p3, /Queue flushed on dispose/);
  assert.equal(glWorkers[1].terminated, 1);
  assert.equal(gliner.worker, null);

  // --- 3) SentimentStageClient: load-phase { type: "error" } teardown + FIFO queue + unmatched id ---
  const sWorkers = [];
  const sent = new SentimentStageClient({
    workerFactory: (url) => {
      const w = new MockWorker(url);
      sWorkers.push(w);
      return w;
    },
  });
  const sLoadFail = sent.load();
  sWorkers[0].emit("message", { data: { type: "error", message: "DistilBERT fetch failed" } });
  await assert.rejects(sLoadFail, /DistilBERT fetch failed/);
  assert.equal(sWorkers[0].terminated, 1);
  assert.equal(sent.worker, null);

  const sLoadOk = sent.load();
  assert.equal(sWorkers.length, 2);
  sWorkers[1].emit("message", { data: { type: "ready", device: "wasm" } });
  await sLoadOk;

  const c1 = sent.classify("Great!");
  const c2 = sent.classify("Awful!");
  const c3 = sent.classify("Okay.");
  const runPosts1 = sWorkers[1].posted.filter((m) => m.type === "run");
  assert.equal(runPosts1.length, 1, "strictly one sentiment classify request posted at a time");
  assert.equal(runPosts1[0].text, "Great!");

  // Unmatched id must not touch c1 or queue
  sWorkers[1].emit("message", { data: { type: "result", id: 77777, pos: 0.1, neg: 0.9, label: "NEGATIVE", ms: 2 } });
  sWorkers[1].emit("message", { data: { type: "error", id: 66666, message: "bogus" } });
  assert.equal(sWorkers[1].posted.filter((m) => m.type === "run").length, 1);

  sWorkers[1].emit("message", { data: { type: "result", id: runPosts1[0].id, pos: 0.99, neg: 0.01, label: "POSITIVE", ms: 8 } });
  assert.equal((await c1).label, "POSITIVE");

  const runPosts2 = sWorkers[1].posted.filter((m) => m.type === "run");
  assert.equal(runPosts2.length, 2);
  assert.equal(runPosts2[1].text, "Awful!");

  // Dispose rejects both in-flight c2 and queued c3
  sent.dispose("Stage 2 queue disposed");
  await assert.rejects(c2, /Stage 2 queue disposed/);
  await assert.rejects(c3, /Stage 2 queue disposed/);
  assert.equal(sWorkers[1].terminated, 1);
});

test("all 5 GLiNER routes satisfy design tokens, Show-the-code boundaries, safe DOM, concurrency, and provenance invariants", () => {
  const routes = [
    { rel: "models/gliner-zero-shot-ner/index.html", rung: null },
    { rel: "models/gliner-zero-shot-ner/basics/index.html", rung: "basics" },
    { rel: "models/gliner-zero-shot-ner/practical/index.html", rung: "practical" },
    { rel: "models/gliner-zero-shot-ner/wild/index.html", rung: "wild" },
    { rel: "models/gliner-zero-shot-ner/multi-model/index.html", rung: "multi-model" },
  ];

  // Zero raw hex inside GLINER_CSS
  assert.doesNotMatch(GLINER_CSS, /#[0-9a-fA-F]{3,8}\b/, "GLINER_CSS must use tokens only");

  // Zero .innerHTML in gliner.js
  const glinerJs = fs.readFileSync(path.join(ROOT, "models/gliner-zero-shot-ner/gliner.js"), "utf8");
  assert.doesNotMatch(glinerJs, /\.innerHTML\s*=/, "gliner.js must never assign innerHTML");

  // Worker always emits ready on type === 'load', serializes extract/dispose via opQueue, and pins onnxruntime-web@1.21.0 cleanly
  const workerJs = fs.readFileSync(path.join(ROOT, "models/gliner-zero-shot-ner/worker.js"), "utf8");
  assert.match(workerJs, /onnxruntime-web@1\.21\.0\//);
  assert.doesNotMatch(workerJs, /onnxruntime-web@1\.21\.0[.,;:)]/);
  assert.match(workerJs, /let opQueue = Promise\.resolve\(\);/);
  assert.match(workerJs, /enqueueOp\(/);
  assert.match(workerJs, /if \(type === "load"\) \{\s*await ensureLoaded\(\);[\s\S]*?post\(\{ type: "ready", device: "wasm" \}\);/);

  for (const { rel, rung } of routes) {
    const html = fs.readFileSync(path.join(ROOT, rel), "utf8");
    assert.match(html, /\/web-ai-showcase\/public\/styles\.css/, `${rel} links styles.css`);
    assert.match(html, /createModelLoader/, `${rel} uses createModelLoader`);
    assert.match(html, /<main[\s>][\s\S]*<\/main>/, `${rel} includes <main> landmark`);
    assert.match(html, /class="ladder-nav"/, `${rel} includes 5-route .ladder-nav`);
    assert.match(html, /role="status"/, `${rel} exposes polite status live region`);
    assert.match(html, /pagehide/, `${rel} disposes worker on pagehide`);
    assert.match(html, /onDispose:/, `${rel} hooks createModelLoader onDispose`);
    assert.doesNotMatch(html, /\.innerHTML\s*=/, `${rel} must never use innerHTML`);
    assert.doesNotMatch(
      html,
      /onnxruntime-web@1\.21\.0[.,;:)]/,
      `${rel} must never place trailing punctuation after onnxruntime-web@1.21.0`,
    );

    // Zero raw hex colors in any <style> block
    for (const m of html.matchAll(/<style>([\s\S]*?)<\/style>/g)) {
      assert.doesNotMatch(
        m[1],
        /#[0-9a-fA-F]{3,8}\b/,
        `${rel} <style> must use design-system tokens only`,
      );
    }

    if (rung) {
      assert.match(
        html,
        new RegExp(`<link rel="canonical" href="https://webai\\.show/models/gliner-zero-shot-ner/${rung}/" />`),
        `${rel} declares canonical URL`,
      );
      assert.match(html, /class="status err"/, `${rel} exposes visible .status.err`);
      assert.match(html, /min-block-size:\s*44px/, `${rel} enforces >=44px interactive targets`);
    } else {
      // Overview preserves durable IDs & links all 4 rungs
      for (const id of ["glance-h", "run-h", "model-loader", "chips", "text", "types", "legend", "out", "status"]) {
        assert.match(html, new RegExp(`id="${id}"`), `overview preserves id="${id}"`);
      }
      for (const href of ["./basics/", "./practical/", "./wild/", "./multi-model/"]) {
        assert.ok(html.includes(`href="${href}"`), `overview links ${href}`);
      }
    }
  }

  // Verify exact complete-function data-lines in basics/index.html!
  const basicsHtml = fs.readFileSync(path.join(ROOT, "models/gliner-zero-shot-ner/basics/index.html"), "utf8");
  assert.match(basicsHtml, /lib\/show-code\.js/);
  const showCodeMatches = [
    ...basicsHtml.matchAll(/data-src="([^"]+)"\s+data-lines="(\d+)-(\d+)"/g),
  ];
  assert.ok(showCodeMatches.length >= 2, "basics/ includes >= 2 Show the code panels");
  for (const [, src, sStr, eStr] of showCodeMatches) {
    const start = Number(sStr);
    const end = Number(eStr);
    const resolved = path.resolve(ROOT, "models/gliner-zero-shot-ner/basics", src);
    const lines = fs.readFileSync(resolved, "utf8").split("\n");
    assert.ok(start >= 1 && end >= start && end <= lines.length, `${src} ${start}-${end} within bounds`);
    const firstLine = lines[start - 1];
    const lastLine = lines[end - 1];
    assert.match(firstLine, /^(export\s+)?(async\s+)?function\s+\w+/, `${src}:${start} starts at function header: ${firstLine}`);
    assert.equal(lastLine, "}", `${src}:${end} ends at exact closing brace: ${lastLine}`);
  }

  // Verify multi-model per-stage busy flags, Stage 2 worker reuse, and download URL cleanup
  const multiHtml = fs.readFileSync(path.join(ROOT, "models/gliner-zero-shot-ner/multi-model/index.html"), "utf8");
  assert.match(multiHtml, /let nerBusy = false;/);
  assert.match(multiHtml, /let sentBusy = false;/);
  assert.match(multiHtml, /const anyBusy = nerBusy \|\| sentBusy;/);
  assert.match(multiHtml, /Xenova\/distilbert-base-uncased-finetuned-sst-2-english/);
  assert.match(multiHtml, /sentiment-classifier\/worker\.js/);
  assert.match(multiHtml, /revokePendingDownloads\(\)/);

  const practicalHtml = fs.readFileSync(path.join(ROOT, "models/gliner-zero-shot-ner/practical/index.html"), "utf8");
  assert.match(practicalHtml, /revokePendingDownloads\(\)/);

  // Zero bundled audio or raster files anywhere under models/gliner-zero-shot-ner/
  const walk = (dir) => {
    for (const ent of fs.readdirSync(dir, { withFileTypes: true })) {
      const full = path.join(dir, ent.name);
      if (ent.isDirectory()) walk(full);
      else {
        assert.doesNotMatch(
          ent.name,
          /\.(wav|mp3|ogg|webm|flac|m4a|aac|opus|mp4|mkv|mov|png|jpe?g|webp|avif|gif)$/i,
          `no bundled media allowed under models/gliner-zero-shot-ner: ${full}`,
        );
      }
    }
  };
  walk(path.join(ROOT, "models/gliner-zero-shot-ner"));
});
