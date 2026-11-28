import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { describe, it } from "node:test";
import { computeSuiteHash } from "../scripts/conformance-lib.mjs";
import {
  BASICS_PRESETS,
  buildBulkTaggerCsv,
  compareEmbeddingVsNliRanks,
  computeRobustnessScorecard,
  computeTemplateShiftSummary,
  escapeCsvCell,
  extractNliTriple,
  formatHypothesis,
  LARGE_TAXONOMY_24,
  MULTI_MODEL_CASES,
  NLI_DUEL_PAIRS,
  normalizeNliClassNames,
  ONNX_MODEL_ID,
  OVERVIEW_PRESETS,
  parseCandidateLabels,
  parseQueueInput,
  QUEUE_PRESETS,
  rankTaxonomyByCosine,
  routeQueueItem,
  softmaxWithNanCount,
  summarizeRoutingDistribution,
  UPSTREAM_MODEL_ID,
  validateHypothesisTemplate,
} from "../models/nli-deberta-v3-small/nli-core.mjs";
import {
  MiniLmEmbeddingStageClient,
  NliDebertaEngine,
} from "../models/nli-deberta-v3-small/nli.js";

function makeFakeWorker() {
  const listeners = { message: [], error: [], messageerror: [] };
  const sent = [];
  let terminated = false;
  return {
    sent,
    get terminated() {
      return terminated;
    },
    addEventListener(type, fn) {
      if (listeners[type]) listeners[type].push(fn);
    },
    postMessage(msg) {
      sent.push(msg);
    },
    terminate() {
      terminated = true;
    },
    emit(type, data) {
      const ev = type === "message" ? { data } : data || {};
      for (const fn of listeners[type] || []) fn(ev);
    },
  };
}

describe("nli-core.mjs — dynamic id2label, NLI math, parsing & CSV safety", () => {
  it("normalizes config.json id2label dynamically without hardcoding index order", () => {
    assert.deepEqual(
      normalizeNliClassNames({ 0: "contradiction", 1: "entailment", 2: "neutral" }),
      ["contradiction", "entailment", "neutral"],
    );
    assert.deepEqual(
      normalizeNliClassNames({ 2: "Contradiction", 0: "Entailment", 1: "Neutral" }),
      ["entailment", "neutral", "contradiction"],
    );
  });

  it("extractNliTriple maps probabilities by label name regardless of index permutation", () => {
    // DeBERTa-v3-small native order: 0=contradiction, 1=entailment, 2=neutral
    const debertaOrder = extractNliTriple(
      [-2.1, 4.2, -0.4],
      { 0: "contradiction", 1: "entailment", 2: "neutral" },
    );
    assert.equal(debertaOrder.verdict, "entailment");
    assert.equal(debertaOrder.nanCount, 0);
    assert.ok(debertaOrder.entailment > 0.95);
    assert.ok(debertaOrder.contradiction < 0.02);

    // Permuted order (like BART-MNLI: 0=contradiction, 1=neutral, 2=entailment)
    const bartOrder = extractNliTriple(
      [-2.1, -0.4, 4.2],
      { 0: "contradiction", 1: "neutral", 2: "entailment" },
    );
    assert.equal(bartOrder.verdict, "entailment");
    assert.ok(Math.abs(bartOrder.entailment - debertaOrder.entailment) < 1e-12);
    assert.ok(Math.abs(bartOrder.neutral - debertaOrder.neutral) < 1e-12);
    assert.ok(Math.abs(bartOrder.contradiction - debertaOrder.contradiction) < 1e-12);
  });

  it("detects NaN/Infinity in softmaxWithNanCount", () => {
    const clean = softmaxWithNanCount([1.2, -0.3, 0.1]);
    assert.equal(clean.nanCount, 0);
    assert.ok(Math.abs(clean.probs.reduce((a, b) => a + b, 0) - 1) < 1e-12);

    const dirty = softmaxWithNanCount([1.2, Number.NaN, 0.1]);
    assert.equal(dirty.nanCount, 1);
  });

  it("parses and deduplicates candidate labels and validates hypothesis templates", () => {
    assert.deepEqual(
      parseCandidateLabels(" Finance, cooking , FINANCE\nsports ,  cooking "),
      ["Finance", "cooking", "sports"],
    );
    assert.equal(validateHypothesisTemplate("This text is about {}.").ok, true);
    assert.equal(validateHypothesisTemplate("Missing placeholder").ok, false);
    assert.equal(formatHypothesis("The intent is {}.", "billing"), "The intent is billing.");
    assert.equal(formatHypothesis("Category: {}.", "R&D $& $$ budget"), "Category: R&D $& $$ budget.");
  });

  it("escapes CSV cells safely against spreadsheet formula injection (RFC 4180)", () => {
    assert.equal(escapeCsvCell("=SUM(A1:A2)"), "'=SUM(A1:A2)");
    assert.equal(escapeCsvCell("+1+2"), "'+1+2");
    assert.equal(escapeCsvCell("-cmd"), "'-cmd");
    assert.equal(escapeCsvCell("\x40SUM(A1)"), "'\x40SUM(A1)");
    assert.equal(escapeCsvCell("  =HYPERLINK(\"http://bad\")"), "\"'  =HYPERLINK(\"\"http://bad\"\")\"");
    assert.equal(escapeCsvCell("plain, with comma"), "\"plain, with comma\"");
  });

  it("parses RFC 4180 CSV, TSV, and plain .txt queues cleanly", () => {
    const csvRes = parseQueueInput("\uFEFF" + QUEUE_PRESETS[0].csv);
    assert.equal(csvRes.format, "csv");
    assert.equal(csvRes.rows.length, 10);
    assert.equal(csvRes.hasExpectedTag, true);
    assert.equal(csvRes.rows[0].id, "T-101");
    assert.equal(csvRes.rows[0].expectedTag, "billing and refunds");

    const tsvRes = parseQueueInput("id\ttext\n1\tFirst row\n2\tSecond row");
    assert.equal(tsvRes.format, "tsv");
    assert.equal(tsvRes.rows.length, 2);

    const txtRes = parseQueueInput("Line one ticket\n\nLine two ticket");
    assert.equal(txtRes.format, "txt");
    assert.equal(txtRes.rows.length, 2);
    assert.equal(txtRes.rows[0].id, "R-01");

    // Headerless CSV: longest-column heuristic must pick real ticket text, not short ID col 0.
    const headerless = parseQueueInput(
      'T-101,"We were charged twice on invoice 9042 after downgrading."\n' +
        'T-102,"SSO login fails for 14" monitor kiosk terminal",extra-ragged-col',
    );
    assert.equal(headerless.format, "csv");
    assert.equal(headerless.rows.length, 2);
    assert.equal(headerless.columns.length, 3);
    assert.match(headerless.rows[0].text, /charged twice/);

    // Mid-field quote in unquoted field must not enter quote mode or swallow commas.
    const midQuote = parseQueueInput('id,text\n1,Broken 14" monitor bezel arrived cracked\n2,Refund request');
    assert.equal(midQuote.rows.length, 2);
    assert.equal(midQuote.rows[0].text, 'Broken 14" monitor bezel arrived cracked');
  });

  it("routes low-confidence items to Needs Human Review and exports formula-safe CSV", () => {
    const low = routeQueueItem([{ label: "billing", score: 0.42 }, { label: "outage", score: 0.38 }], 0.55);
    assert.equal(low.needsReview, true);
    assert.equal(low.routedLabel, "Needs Human Review");

    const high = routeQueueItem([{ label: "billing", score: 0.88 }, { label: "outage", score: 0.08 }], 0.55);
    assert.equal(high.needsReview, false);
    assert.equal(high.routedLabel, "billing");

    const summary = summarizeRoutingDistribution(
      [
        { id: "1", text: "=SUM(A1:A2) refund", expectedTag: "billing", scored: [{ label: "billing", score: 0.91 }, { label: "outage", score: 0.09 }] },
        { id: "2", text: "Ambiguous hello", expectedTag: "", scored: [{ label: "billing", score: 0.35 }, { label: "outage", score: 0.33 }] },
      ],
      ["billing", "outage"],
      0.55,
    );
    assert.equal(summary.autoRouted, 1);
    assert.equal(summary.reviewCount, 1);
    assert.equal(summary.truthAccuracy, 1);

    const exported = buildBulkTaggerCsv(summary.routedRows, { threshold: 0.55 });
    assert.ok(exported.includes("'=SUM(A1:A2) refund"));
    assert.ok(exported.includes("Needs Human Review"));
  });

  it("computes template shifts, robustness scorecards, and 2-stage cosine vs NLI rank deltas", () => {
    const shift = computeTemplateShiftSummary([
      { template: "T1", scored: [{ label: "a", score: 0.80 }, { label: "b", score: 0.20 }] },
      { template: "T2", scored: [{ label: "b", score: 0.65 }, { label: "a", score: 0.35 }] },
    ]);
    assert.equal(shift.rankFlipped, true);
    assert.ok(Math.abs(shift.maxDelta - 0.45) < 1e-9);

    const sc = computeRobustnessScorecard([
      { category: "Negation Flips", expected: "contradiction", verdict: "contradiction", margin: 0.8, nanCount: 0 },
      { category: "Negation Flips", expected: "entailment", verdict: "neutral", margin: 0.2, nanCount: 0 },
    ]);
    assert.equal(sc.passed, 1);
    assert.equal(sc.total, 2);
    assert.equal(sc.accuracy, 0.5);

    assert.equal(LARGE_TAXONOMY_24.length, 24);
    const catVecs = LARGE_TAXONOMY_24.map((_, i) => [i === 3 ? 1 : 0, i === 7 ? 0.9 : 0.1]);
    const ranked = rankTaxonomyByCosine([1, 0], catVecs, LARGE_TAXONOMY_24, 5);
    assert.equal(ranked.shortlist.length, 5);
    assert.equal(ranked.shortlist[0].id, LARGE_TAXONOMY_24[3].id);
    assert.ok(Math.abs(ranked.speedupFactor - 4.8) < 1e-9);

    const cmp = compareEmbeddingVsNliRanks(
      ranked.shortlist,
      [
        { label: ranked.shortlist[2].label, score: 0.89 },
        { label: ranked.shortlist[0].label, score: 0.08 },
      ],
      [],
    );
    assert.equal(cmp.top1Agreed, false);
    assert.equal(cmp.rows[0].rankDelta, 2);
    assert.equal(cmp.rows[1].rankDelta, -1);
  });

  it("ships complete grounded presets across all routes", () => {
    assert.equal(OVERVIEW_PRESETS.length, 4);
    assert.equal(BASICS_PRESETS.length, 3);
    assert.equal(QUEUE_PRESETS.length, 2);
    assert.equal(NLI_DUEL_PAIRS.length, 8);
    assert.equal(MULTI_MODEL_CASES.length, 5);
    assert.equal(UPSTREAM_MODEL_ID, "cross-encoder/nli-deberta-v3-small");
    assert.equal(ONNX_MODEL_ID, "Xenova/nli-deberta-v3-small");
  });
});

describe("nli.js — FIFO lifecycle, error teardown, dispose suppression & MiniLM cache", () => {
  it("coalesces load(), serializes FIFO classify() calls, and ignores stale IDs", async () => {
    const w = makeFakeWorker();
    const eng = new NliDebertaEngine({ workerFactory: () => w });

    const p1 = eng.load();
    const p2 = eng.load();
    assert.equal(w.sent.length, 1);
    assert.equal(w.sent[0].type, "load");

    w.emit("message", { type: "ready", device: "wasm", classNames: ["contradiction", "entailment", "neutral"] });
    await Promise.all([p1, p2]);
    assert.equal(eng.ready, true);

    const r1 = eng.classify({ text: "One", labels: ["a", "b"] });
    const r2 = eng.classify({ text: "Two", labels: ["a", "b"] });
    // Strict FIFO: only first classify is posted until it completes.
    assert.equal(w.sent.length, 2);
    assert.equal(w.sent[1].type, "classify");

    // Stale ID is ignored without crashing or popping real job.
    w.emit("message", { type: "result", id: 9999, scored: [] });
    assert.equal(w.sent.length, 2);

    w.emit("message", { type: "result", id: w.sent[1].id, scored: [{ label: "a", score: 0.9 }] });
    const out1 = await r1;
    assert.equal(out1.scored[0].label, "a");

    // Second classify now dispatched.
    assert.equal(w.sent.length, 3);
    w.emit("message", { type: "result", id: w.sent[2].id, scored: [{ label: "b", score: 0.8 }] });
    const out2 = await r2;
    assert.equal(out2.scored[0].label, "b");
  });

  it("tears down worker on error so Retry spawns a fresh worker, and tags dispose() with isDisposed", async () => {
    const workers = [];
    const eng = new NliDebertaEngine({
      workerFactory: () => {
        const w = makeFakeWorker();
        workers.push(w);
        return w;
      },
    });

    const failLoad = eng.load();
    workers[0].emit("error", { message: "simulated crash" });
    await assert.rejects(failLoad, /simulated crash/);
    assert.equal(workers[0].terminated, true);

    // Retry spawns a fresh worker.
    const retryLoad = eng.load();
    assert.equal(workers.length, 2);
    workers[1].emit("message", { type: "ready", device: "wasm" });
    await retryLoad;

    const inflight = eng.classify({ text: "test", labels: ["x"] });
    eng.dispose("User released model");
    assert.equal(workers[1].terminated, true);
    assert.ok(workers[1].sent.some((m) => m.type === "dispose"));

    let caught = null;
    try {
      await inflight;
    } catch (err) {
      caught = err;
    }
    assert.ok(caught);
    assert.equal(caught.isDisposed, true);
  });

  it("MiniLmEmbeddingStageClient caches 24-category embeddings and clears on dispose()", async () => {
    const workers = [];
    const client = new MiniLmEmbeddingStageClient({
      workerFactory: () => {
        const w = makeFakeWorker();
        workers.push(w);
        return w;
      },
    });

    const lp = client.load();
    workers[0].emit("message", { type: "ready", device: "wasm" });
    await lp;

    const t1 = client.embedTaxonomyCached(["alpha", "beta"]);
    assert.equal(workers[0].sent.length, 2);
    workers[0].emit("message", { type: "result", id: workers[0].sent[1].id, embeddings: [[1, 0], [0, 1]], ms: 18 });
    const res1 = await t1;
    assert.equal(res1.cached, false);

    // Second call hits cache with zero worker messages.
    const res2 = await client.embedTaxonomyCached(["alpha", "beta"]);
    assert.equal(res2.cached, true);
    assert.equal(workers[0].sent.length, 2);

    const inflight = client.embed(["hello"]);
    client.dispose("Released stage 1");
    assert.equal(workers[0].terminated, true);
    await assert.rejects(inflight, (err) => err?.isDisposed === true);
  });
});

describe("Static contract & hygiene checks across all 5 routes", () => {
  const routes = [
    "models/nli-deberta-v3-small/index.html",
    "models/nli-deberta-v3-small/basics/index.html",
    "models/nli-deberta-v3-small/practical/index.html",
    "models/nli-deberta-v3-small/wild/index.html",
    "models/nli-deberta-v3-small/multi-model/index.html",
  ];
  const codeFiles = [
    ...routes,
    "models/nli-deberta-v3-small/worker.js",
    "models/nli-deberta-v3-small/nli-core.mjs",
    "models/nli-deberta-v3-small/nli.js",
  ];

  it("ships all 5 routes with semantic landmarks, design tokens only, zero .innerHTML, and literal modelIds", () => {
    for (const rel of routes) {
      assert.ok(existsSync(rel), `Missing route: ${rel}`);
      const html = readFileSync(rel, "utf8");
      assert.ok(html.includes("<main>"), `${rel} must contain <main>`);
      assert.ok(html.includes('<nav class="crumbs"'), `${rel} must contain <nav class="crumbs">`);
      assert.ok(html.includes('<nav class="ladder-nav"'), `${rel} must contain <nav class="ladder-nav">`);
      assert.ok(html.includes('modelId: "Xenova/nli-deberta-v3-small"'), `${rel} must use literal modelId`);
      assert.ok(html.includes("createModelLoader"), `${rel} must adopt createModelLoader`);
      assert.ok(html.includes("onDispose"), `${rel} must wire onDispose`);
    }

    const mmHtml = readFileSync("models/nli-deberta-v3-small/multi-model/index.html", "utf8");
    assert.ok(mmHtml.includes('modelId: "Xenova/all-MiniLM-L6-v2"'), "multi-model must use literal Stage 1 modelId");
    assert.ok(mmHtml.includes("data-model-pack"), "multi-model must mount model-pack cleanly above stage cards");
    assert.ok(mmHtml.includes("clearStage2Outputs"), "multi-model must clear Stage 2 outputs on Stage 1 rerun");
    assert.ok(mmHtml.includes("invalidatePipelineOutputs"), "multi-model must invalidate stale snapshots on input change");

    const basicsHtml = readFileSync("models/nli-deberta-v3-small/basics/index.html", "utf8");
    assert.ok(basicsHtml.includes("readExperimentSnapshot"), "basics must snapshot inputs across Experiment A and B");
    assert.ok(basicsHtml.includes('class="nli-switch"'), "basics toggle must use .nli-switch highlight class");

    const practicalHtml = readFileSync("models/nli-deberta-v3-small/practical/index.html", "utf8");
    assert.ok(practicalHtml.includes("renderSeq"), "practical must guard async yieldToMain row rendering with renderSeq");

    for (const rel of codeFiles) {
      const src = readFileSync(rel, "utf8");
      assert.ok(!/\.innerHTML\b/.test(src), `${rel} must never use .innerHTML`);
      assert.ok(!/var\(--(?:ok|err)\b/.test(src), `${rel} must use --good/--bad, never --ok/--err`);
      assert.ok(!/#[0-9a-fA-F]{3,8}\b/.test(src), `${rel} must not contain raw hex color literals`);
      assert.ok(!/@(?:latest|next|canary|beta|edge|main|master)\b/i.test(src), `${rel} must not contain non-semver @ markers`);
    }
  });

  it("worker.js enforces epoch-safe dispose, FIFO queue, shared TRANSFORMERS_URL, and literal model id", () => {
    const wSrc = readFileSync("models/nli-deberta-v3-small/worker.js", "utf8");
    assert.ok(wSrc.includes('import { TRANSFORMERS_URL } from "/web-ai-showcase/lib/webai.js"'));
    assert.ok(wSrc.includes('pipeline("zero-shot-classification", "Xenova/nli-deberta-v3-small"'));
    assert.ok(wSrc.includes("disposeEpoch"));
    assert.ok(wSrc.includes("loadEpoch"));
    assert.ok(wSrc.includes("cancelledByEpoch"));
    assert.ok(wSrc.includes("dispose?.()"));
    assert.ok(wSrc.includes("enqueueOp"));
  });

  it("conformance.json and _questions.json are schema-valid and no acceptance.json is committed", () => {
    const conf = JSON.parse(readFileSync("models/nli-deberta-v3-small/conformance.json", "utf8"));
    assert.equal(conf.id, "nli-deberta-v3-small");
    assert.equal(conf.identity.hfId, "cross-encoder/nli-deberta-v3-small");
    assert.equal(conf.identity.task, "zero-shot-classification");
    assert.equal(conf.suiteHash, computeSuiteHash(conf.assertions));
    assert.equal(existsSync("models/nli-deberta-v3-small/acceptance.json"), false);

    const q = JSON.parse(readFileSync("models/nli-deberta-v3-small/_questions.json", "utf8"));
    assert.equal(q.schemaVersion, 1);
    assert.equal(q.id, "nli-deberta-v3-small");
    assert.equal(q.frontend, true);
    assert.ok(Array.isArray(q.rubric) && q.rubric.length >= 10);
    assert.ok(Array.isArray(q.guidanceConsulted) && q.guidanceConsulted.length >= 2);
    assert.ok(Array.isArray(q.followUpGoals) && q.followUpGoals.length >= 1);
    for (const g of q.followUpGoals) {
      assert.ok(["additive-demo", "targeted-fix"].includes(g.kind));
    }

    // Ensure every @huggingface/transformers@... occurrence across ALL authored files is clean semver (no trailing punctuation)
    for (const rel of [...codeFiles, "models/nli-deberta-v3-small/_questions.json", "models/nli-deberta-v3-small/conformance.json"]) {
      const src = readFileSync(rel, "utf8");
      const matches = src.match(/@huggingface\/transformers@[^/ \t"'<>`]+/g) || [];
      for (const m of matches) {
        assert.equal(m, "@huggingface/transformers@3.7.5", `Unexpected pin token in ${rel}: ${m}`);
      }
    }
  });
});
