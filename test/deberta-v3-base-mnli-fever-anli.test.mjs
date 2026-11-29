// Unit, worker-lifecycle, formula-safe export, static-invariant, NON_LITERAL_STAGE_PATTERNS,
// Show-the-code boundary, and conformance/critique schema tests for
// models/deberta-v3-base-mnli-fever-anli/.
import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  ARCHITECTURES,
  ARCTIC_DTYPE,
  ARCTIC_MODEL_ID,
  ARCTIC_SIZE_MB,
  BASE_ENCODER,
  BASICS_FACT_CHAIN,
  BASICS_NLI_BENCHMARKS,
  BASICS_PASSAGES,
  BASICS_TEMPLATE_PRESETS,
  buildHypothesis,
  CALIBRATION_SWEEP_PRESETS,
  COMBINED_PACK_SIZE_MB,
  compareRetrievalVsNli,
  CONFIG_BYTES,
  cosineSimilarity,
  countNonFinite,
  DEFAULT_HYPOTHESIS_TEMPLATE,
  DEFAULT_ID2LABEL,
  escapeCsvCell,
  EVIDENCE_CORPUS_24,
  formatExportCsv,
  formatExportJson,
  HIDDEN_SIZE,
  INTERMEDIATE_SIZE,
  LICENSE_SPDX,
  MAX_POSITION_EMBEDDINGS,
  MODEL_ID,
  MODEL_TASK,
  MODEL_TYPE,
  MULTIMODEL_CASES,
  NUM_HEADS,
  NUM_LAYERS,
  OVERVIEW_PRESETS,
  parseCandidateLabels,
  parseRaggedCsv,
  parseUploadedDocuments,
  PRACTICAL_QUEUE,
  rankEvidenceByCosine,
  resolveNliClassIndices,
  scoreDirectNliPair,
  scoreFromTriClassNliLogits,
  shannonEntropy,
  softmax,
  summarizeRoutingRollup,
  summarizeTemplateSensitivity,
  TOKENIZER_BYTES,
  TRAIN_PAIRS_COUNT,
  UPSTREAM_MODEL,
  VOCAB_SIZE,
  WASM_BYTES,
  WASM_DTYPE,
  WASM_MODEL_BYTES,
  WASM_SIZE_MB,
  WILD_ADVERSARIAL_PROBES,
  WILD_DILUTION_PRESET,
  WILD_FRAMING_DUEL_PRESET,
} from "../models/deberta-v3-base-mnli-fever-anli/deberta-base-nli-core.mjs";
import {
  ArcticEmbedStageClient,
  DebertaBaseNliEngine,
} from "../models/deberta-v3-base-mnli-fever-anli/deberta-base-nli.js";
import { computeSuiteHash, validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");
const MODEL_DIR = path.join(ROOT, "models", "deberta-v3-base-mnli-fever-anli");

test("metadata constants are grounded in the real model card + Hub ?blobs=true listing", () => {
  assert.equal(MODEL_ID, "Xenova/DeBERTa-v3-base-mnli-fever-anli");
  assert.equal(UPSTREAM_MODEL, "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli");
  assert.equal(BASE_ENCODER, "microsoft/deberta-v3-base");
  assert.equal(MODEL_TASK, "zero-shot-classification");
  assert.equal(MODEL_TYPE, "deberta-v2");
  assert.equal(ARCHITECTURES, "DebertaV2ForSequenceClassification");
  assert.equal(WASM_MODEL_BYTES, 244_291_931);
  assert.equal(TOKENIZER_BYTES, 8_656_551);
  assert.equal(CONFIG_BYTES, 1_605);
  assert.equal(WASM_BYTES, WASM_MODEL_BYTES + TOKENIZER_BYTES + CONFIG_BYTES);
  assert.equal(WASM_BYTES, 252_950_087);
  assert.equal(WASM_SIZE_MB, 252.95);
  assert.equal(Math.round(WASM_BYTES / 1e4) / 100, WASM_SIZE_MB);
  assert.equal(WASM_DTYPE, "q8");
  assert.equal(LICENSE_SPDX, "mit");
  assert.equal(MAX_POSITION_EMBEDDINGS, 512);
  assert.equal(NUM_LAYERS, 12);
  assert.equal(HIDDEN_SIZE, 768);
  assert.equal(NUM_HEADS, 12);
  assert.equal(INTERMEDIATE_SIZE, 3072);
  assert.equal(VOCAB_SIZE, 128_100);
  assert.equal(TRAIN_PAIRS_COUNT, 763_913);
  assert.deepEqual(DEFAULT_ID2LABEL, { 0: "entailment", 1: "neutral", 2: "contradiction" });
  assert.equal(ARCTIC_MODEL_ID, "Snowflake/snowflake-arctic-embed-xs");
  assert.equal(ARCTIC_DTYPE, "q8");
  assert.equal(ARCTIC_SIZE_MB, 22.97);
  assert.equal(COMBINED_PACK_SIZE_MB, 275.9);
});

test("dynamic 3-class id2label resolution, direct NLI scoring, and zero-shot pipeline math", () => {
  // DeBERTa-v3-base-mnli-fever-anli uses { 0: "entailment", 1: "neutral", 2: "contradiction" }
  const triIdx = resolveNliClassIndices(DEFAULT_ID2LABEL);
  assert.equal(triIdx.entailmentIdx, 0);
  assert.equal(triIdx.neutralIdx, 1);
  assert.equal(triIdx.contradictionIdx, 2);

  // Shuffled 3-class mapping
  const altIdx = resolveNliClassIndices({ 0: "CONTRADICTION", 1: "ENTAILMENT", 2: "NEUTRAL" });
  assert.equal(altIdx.entailmentIdx, 1);
  assert.equal(altIdx.neutralIdx, 2);
  assert.equal(altIdx.contradictionIdx, 0);

  const rows = [
    {
      label: "politics",
      hypothesis: "This text is about politics.",
      logits: [3.4, 0.2, -2.1],
      tokenCount: 28,
      usedTokens: 28,
    },
    {
      label: "economy",
      hypothesis: "This text is about economy.",
      logits: [-1.1, 1.8, 0.4],
      tokenCount: 28,
      usedTokens: 28,
    },
  ];

  const single = scoreFromTriClassNliLogits(rows, DEFAULT_ID2LABEL, false);
  assert.equal(single.scored[0].label, "politics");
  assert.ok(Math.abs(single.scored[0].score + single.scored[1].score - 1) < 1e-9);
  assert.ok(Math.abs(single.scored[0].score - softmax([3.4, -1.1])[0]) < 1e-9);
  assert.equal(single.scored[0].predictedClass, "entailment");
  assert.equal(single.scored[1].predictedClass, "neutral");
  assert.equal(single.nanCount, 0);

  const multi = scoreFromTriClassNliLogits(rows, DEFAULT_ID2LABEL, true);
  assert.equal(multi.scored[0].label, "politics");
  // Independent [contradiction, entailment] softmax -> index 1
  const expectedPolitics = softmax([-2.1, 3.4])[1];
  assert.ok(Math.abs(multi.scored[0].score - expectedPolitics) < 1e-9);
  assert.ok(
    Math.abs(
      multi.scored[0].entailmentProb +
        multi.scored[0].neutralProb +
        multi.scored[0].contradictionProb - 1,
    ) < 1e-9,
  );
  assert.ok(Math.abs(multi.scored[0].logitMargin - 5.5) < 1e-9);

  const directNeutral = scoreDirectNliPair(
    {
      id: "p1",
      label: "Neutral check",
      premise: "The library extended hours.",
      hypothesis: "City council reacted to dorm Wi-Fi outages.",
      logits: [-0.8, 2.9, -1.3],
      tokenCount: 25,
      usedTokens: 25,
    },
    DEFAULT_ID2LABEL,
  );
  assert.equal(directNeutral.verdict, "neutral");
  assert.equal(directNeutral.nanCount, 0);

  assert.equal(countNonFinite([1, NaN, Infinity]), 2);
  const ent = shannonEntropy([0.5, 0.5]);
  assert.ok(Math.abs(ent.bits - 1) < 1e-9);
  assert.deepEqual(parseCandidateLabels("a, b, A,  c\nd"), ["a", "b", "c", "d"]);
  assert.equal(
    buildHypothesis(DEFAULT_HYPOTHESIS_TEMPLATE, "politics"),
    "This example is politics.",
  );
});

test("RFC 4180 ragged CSV, JSONL/JSON/MD/TXT upload parsing, and OWASP formula-safe CSV/JSON export", () => {
  const ragged = parseRaggedCsv(
    'id,title,text\n"1","Alpha","Hello, ""world""\nnext line"\n2,"Short"\n',
  );
  assert.equal(ragged.length, 3);
  assert.equal(ragged[1][2], 'Hello, "world"\nnext line');
  assert.deepEqual(ragged[2], ["2", "Short"]);

  const docsCsv = parseUploadedDocuments(
    'id,subject,body\nT1,Delay,"Late box, week 2"\nT2,Refund',
    "tickets.csv",
  );
  assert.equal(docsCsv.length, 2);
  assert.equal(docsCsv[0].id, "T1");
  assert.equal(docsCsv[0].title, "Delay");
  assert.equal(docsCsv[0].text, "Late box, week 2");
  assert.equal(docsCsv[1].text, "Refund");

  const docsJsonl = parseUploadedDocuments(
    '{"id":"J1","title":"One","text":"First line"}\n{"id":"J2","claim":"Second claim"}\n',
    "stream.jsonl",
  );
  assert.equal(docsJsonl.length, 2);
  assert.equal(docsJsonl[0].id, "J1");
  assert.equal(docsJsonl[1].text, "Second claim");

  const docsJson = parseUploadedDocuments(
    JSON.stringify({ records: [{ id: "R1", title: "Spec", text: "Clause text" }, "Raw entry"] }),
    "batch.json",
  );
  assert.equal(docsJson.length, 2);
  assert.equal(docsJson[1].text, "Raw entry");

  const docsMd = parseUploadedDocuments("# One\nFirst body\n## Two\nSecond body", "notes.md");
  assert.deepEqual(docsMd.map((d) => d.title), ["One", "Two"]);

  const docsTxt = parseUploadedDocuments("Para one\n\nPara two", "notes.txt", {
    splitBlocks: true,
  });
  assert.equal(docsTxt.length, 2);

  assert.equal(escapeCsvCell("=SUM(A1)"), "'=SUM(A1)");
  assert.equal(escapeCsvCell("  +cmd"), "'  +cmd");
  assert.equal(escapeCsvCell("\t-1"), "'\t-1");
  assert.equal(escapeCsvCell("@evil"), "'@evil");
  assert.equal(formatExportCsv([], ["a", "b"]), "a,b\r\n");
  assert.equal(formatExportCsv([{ a: "=1", b: 'x,"y"' }], ["a", "b"]), 'a,b\r\n\'=1,"x,""y"""\r\n');

  const json = JSON.parse(formatExportJson({ mode: "test" }));
  assert.equal(json.upstreamModel, UPSTREAM_MODEL);
  assert.equal(json.onnxRepo, MODEL_ID);
  assert.equal(json.license, LICENSE_SPDX);
  assert.equal(json.mode, "test");
});

test("presets, cosine evidence ranking, retrieval-vs-NLI comparison, rollup, and template sensitivity", () => {
  assert.ok(OVERVIEW_PRESETS.length >= 4);
  assert.ok(BASICS_NLI_BENCHMARKS.length >= 4);
  assert.equal(BASICS_FACT_CHAIN.steps.length, 3);
  assert.ok(BASICS_TEMPLATE_PRESETS.length >= 4);
  assert.ok(BASICS_PASSAGES.length >= 3);
  assert.ok(CALIBRATION_SWEEP_PRESETS.length >= 3);
  assert.ok(PRACTICAL_QUEUE.length >= 8);
  assert.ok(WILD_ADVERSARIAL_PROBES.length >= 4);
  assert.ok(WILD_FRAMING_DUEL_PRESET.frames.length >= 4);
  assert.deepEqual(WILD_DILUTION_PRESET.tiers.map((t) => t.k), [3, 8, 12]);
  assert.equal(EVIDENCE_CORPUS_24.length, 24);
  assert.ok(MULTIMODEL_CASES.length >= 5);

  assert.ok(Math.abs(cosineSimilarity([1, 0], [1, 0]) - 1) < 1e-9);
  const ranked = rankEvidenceByCosine(
    [1, 0],
    [
      { id: "EV-1", title: "Alpha", passage: "alpha text", domain: "a" },
      { id: "EV-2", title: "Beta", passage: "beta text", domain: "b" },
      { id: "EV-3", title: "Gamma", passage: "gamma text", domain: "c" },
    ],
    [
      [0.2, 0.9],
      [0.95, 0.1],
      [0.5, 0.5],
    ],
    2,
  );
  assert.equal(ranked.shortlist.length, 2);
  assert.equal(ranked.shortlist[0].id, "EV-2");
  assert.equal(ranked.shortlist[0].embeddingRank, 1);

  const comp = compareRetrievalVsNli(ranked.shortlist, [
    {
      id: "EV-3",
      verdict: "entailment",
      binaryEntailScore: 0.94,
      entailmentProb: 0.91,
      neutralProb: 0.06,
      contradictionProb: 0.03,
      logitMargin: 3.4,
    },
    {
      id: "EV-2",
      verdict: "contradiction",
      binaryEntailScore: 0.05,
      entailmentProb: 0.04,
      neutralProb: 0.08,
      contradictionProb: 0.88,
      logitMargin: -3.1,
    },
  ]);
  assert.equal(comp[0].id, "EV-3");
  assert.equal(comp[0].rankDelta, 1);

  const rollup = summarizeRoutingRollup(
    [
      { result: { scored: [{ label: "A", score: 0.8 }], ms: 100, nanCount: 0 } },
      { result: { scored: [{ label: "B", score: 0.4 }], ms: 200, nanCount: 0 } },
    ],
    0.5,
  );
  assert.equal(rollup.completed, 2);
  assert.equal(rollup.needsReview, 1);
  assert.equal(rollup.meanMs, 150);

  const sens = summarizeTemplateSensitivity([
    { scored: [{ label: "A", score: 0.9 }] },
    { scored: [{ label: "B", score: 0.6 }] },
  ]);
  assert.equal(sens.flipped, true);
  assert.equal(sens.consensusPct, 50);
  assert.ok(Math.abs(sens.maxTopSpread - 0.3) < 1e-9);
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

test("DebertaBaseNliEngine & ArcticEmbedStageClient: coalesced load, teardown, FIFO, nliPairs, and err.isDisposed", async () => {
  const spawned = [];
  const engine = new DebertaBaseNliEngine({
    workerFactory: (url) => {
      assert.match(String(url), /deberta-v3-base-mnli-fever-anli\/worker\.js$/);
      const w = createFakeWorker();
      spawned.push(w);
      return w;
    },
  });

  const l1 = engine.load();
  const l2 = engine.load();
  assert.equal(spawned.length, 1);
  spawned[0].emit("message", { data: { type: "error", id: null, message: "Offline" } });
  await assert.rejects(l1, /Offline/);
  await assert.rejects(l2, /Offline/);
  assert.equal(spawned[0].terminated, true);

  const l3 = engine.load();
  assert.equal(spawned.length, 2);
  spawned[1].emit("message", {
    data: {
      type: "ready",
      device: "wasm",
      dtype: "q8",
      sizeMB: 252.95,
      id2label: DEFAULT_ID2LABEL,
    },
  });
  const info = await l3;
  assert.equal(info.dtype, "q8");
  assert.equal(info.sizeMB, 252.95);

  const c1 = engine.classify("text one", ["a", "b"]);
  const c2 = engine.nliPairs([{ id: "p1", label: "pair", premise: "p", hypothesis: "h" }]);
  const calls = () =>
    spawned[1].posted.filter((m) => m.type === "classify" || m.type === "nliPairs");
  assert.equal(calls().length, 1);
  spawned[1].emit("message", {
    data: {
      type: "result",
      id: calls()[0].id,
      scored: [{ label: "a", score: 0.9 }],
      nli: [],
      classNames: ["entailment", "neutral", "contradiction"],
      nanCount: 0,
      ms: 140,
    },
  });
  assert.equal((await c1).scored[0].label, "a");
  assert.equal(calls().length, 2);

  engine.dispose("Released");
  await assert.rejects(c2, (err) => err?.isDisposed === true);
  assert.equal(spawned[1].terminated, true);

  const aSpawned = [];
  const arctic = new ArcticEmbedStageClient({
    workerFactory: (url) => {
      assert.match(String(url), /snowflake-arctic-embed-xs\/worker\.js$/);
      const w = createFakeWorker();
      aSpawned.push(w);
      return w;
    },
  });
  const al = arctic.load();
  aSpawned[0].emit("message", {
    data: { type: "ready", device: "wasm", dtype: "q8", sizeMB: 22.97, dim: 384 },
  });
  await al;
  const ae = arctic.embed(["hello"]);
  const msg = aSpawned[0].posted.find((m) => m.type === "embed");
  aSpawned[0].emit("message", {
    data: {
      type: "result",
      id: msg.id,
      embeddings: [Array(384).fill(0)],
      ms: 25,
      nanCount: 0,
    },
  });
  assert.equal((await ae).embeddings.length, 1);
  arctic.dispose("Done");
  assert.equal(aSpawned[0].terminated, true);
});

// ── Static invariants ────────────────────────────────────────────────────────

const NON_LITERAL_STAGE_PATTERNS = [
  /\bpipeline\s*\(\s*["'`][^"'`]*["'`]\s*,\s*(?!["'`)\s])/g,
  /(?<![\w$-])modelId\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
  /(?<![\w$-])model\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
  /\bfrom_?pretrained\s*\(\s*(?!["'`)\s])/gi,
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
  {
    rel: "index.html",
    canonical: "https://webai.show/models/deberta-v3-base-mnli-fever-anli/",
    upload: true,
  },
  {
    rel: "basics/index.html",
    canonical: "https://webai.show/models/deberta-v3-base-mnli-fever-anli/basics/",
    upload: false,
  },
  {
    rel: "practical/index.html",
    canonical: "https://webai.show/models/deberta-v3-base-mnli-fever-anli/practical/",
    upload: true,
  },
  {
    rel: "wild/index.html",
    canonical: "https://webai.show/models/deberta-v3-base-mnli-fever-anli/wild/",
    upload: false,
  },
  {
    rel: "multi-model/index.html",
    canonical: "https://webai.show/models/deberta-v3-base-mnli-fever-anli/multi-model/",
    upload: true,
  },
];

test("every file: zero .innerHTML, --good/--bad tokens only, semver-only pins, literal stage IDs, no acceptance.json", () => {
  const allFiles = walkFiles(MODEL_DIR);
  assert.equal(fs.existsSync(path.join(MODEL_DIR, "acceptance.json")), false);
  for (const f of ROUTES) assert.ok(fs.existsSync(path.join(MODEL_DIR, f.rel)), `missing ${f.rel}`);

  const auditTransformersRe = /@huggingface\/transformers@([^/ \t"'<>`]+)/g;
  const auditOrtRe = /onnxruntime-web@([^/ \t"'<>`]+)/g;

  for (const f of allFiles) {
    const src = fs.readFileSync(f, "utf8");
    const rel = path.relative(ROOT, f);
    for (const m of src.matchAll(auditTransformersRe)) {
      assert.match(m[1], /^\d+\.\d+\.\d+$/, `non-semver pin token in ${rel}: ${m[0]}`);
    }
    for (const m of src.matchAll(auditOrtRe)) {
      assert.match(m[1], /^\d+\.\d+\.\d+$/, `non-semver ORT token in ${rel}: ${m[0]}`);
    }
    if (f.endsWith(".json")) continue;
    assert.doesNotMatch(src, /\.innerHTML\b/, `${rel} must not use .innerHTML`);
    assert.doesNotMatch(src, /var\(--(?:ok|err)\b/, `${rel} must use --good/--bad`);
    if (f.endsWith(".css")) {
      assert.doesNotMatch(src, /#[0-9a-fA-F]{3,8}\b/, `${rel} CSS raw hex`);
    } else if (f.endsWith(".js") || f.endsWith(".mjs")) {
      assert.doesNotMatch(src, /["'`]#[0-9a-fA-F]{3,8}["'`]/, `${rel} raw hex`);
      const scan = stripCommentsAndStrings(src);
      for (const re of NON_LITERAL_STAGE_PATTERNS) {
        re.lastIndex = 0;
        const m = re.exec(scan);
        assert.equal(m, null, `non-literal stage load in ${rel}`);
      }
    } else if (f.endsWith(".html")) {
      for (const sm of src.matchAll(/<style\b[^>]*>([\s\S]*?)<\/style>/gi)) {
        assert.doesNotMatch(sm[1], /#[0-9a-fA-F]{3,8}\b/, `${rel} <style> raw hex`);
      }
      for (const sm of src.matchAll(/<script\b[^>]*>([\s\S]*?)<\/script>/gi)) {
        const scan = stripCommentsAndStrings(sm[1]);
        assert.doesNotMatch(sm[1], /["'`]#[0-9a-fA-F]{3,8}["'`]/, `${rel} <script> raw hex`);
        for (const re of NON_LITERAL_STAGE_PATTERNS) {
          re.lastIndex = 0;
          const m = re.exec(scan);
          assert.equal(m, null, `non-literal stage load in ${rel}`);
        }
      }
    }
  }
});

test("worker lifecycle invariants and shared Transformers.js pin", () => {
  const workerSrc = fs.readFileSync(path.join(MODEL_DIR, "worker.js"), "utf8");
  assert.match(workerSrc, /from "\.\.\/\.\.\/lib\/webai\.js"/);
  assert.doesNotMatch(workerSrc, /cdn\.jsdelivr\.net\/npm\/@huggingface\/transformers@/);
  assert.match(workerSrc, /task: "zero-shot-classification"/);
  assert.match(workerSrc, /model: "Xenova\/DeBERTa-v3-base-mnli-fever-anli"/);
  assert.match(workerSrc, /dtype: "q8"/);
  assert.match(workerSrc, /let opQueue = Promise\.resolve\(\)/);
  assert.match(workerSrc, /let loadEpoch = 0/);
  assert.match(workerSrc, /let disposeEpoch = 0/);
  assert.match(workerSrc, /const reqDisposeEpoch = disposeEpoch;/);
  assert.equal(
    [...workerSrc.matchAll(/enqueueOp\(\(\) => .*reqDisposeEpoch/g)].length,
    5,
  );
  assert.match(
    workerSrc,
    /await ensureLoaded\(\{ emitReady: false, reqDisposeEpoch: myDisposeEpoch \}\);\s*const myLoadEpoch = loadEpoch;/,
  );
  assert.match(workerSrc, /cancelledByEpoch/);
  assert.match(workerSrc, /dispose\?\.\(\)/);
  assert.match(workerSrc, /disposeEpoch \+= 1;\s*loadEpoch \+= 1;/);
});

test("all 5 routes: landmarks, loaders, literal IDs, uploads, Pack Bar, and exact Show the code bounds", () => {
  const fileLines = new Map();
  const linesOf = (abs) => {
    if (!fileLines.has(abs)) fileLines.set(abs, fs.readFileSync(abs, "utf8").split("\n"));
    return fileLines.get(abs);
  };
  for (const { rel, canonical, upload } of ROUTES) {
    const abs = path.join(MODEL_DIR, rel);
    const html = fs.readFileSync(abs, "utf8");
    assert.match(
      html,
      new RegExp(`rel="canonical"\\s+href="${canonical.replace(/\./g, "\\.")}"`),
      `${rel} canonical`,
    );
    assert.match(html, /<main id="content" tabindex="-1">/, `${rel} <main>`);
    assert.match(html, /<nav class="crumbs"/, `${rel} nav.crumbs`);
    assert.match(html, /<nav class="ladder-nav"/, `${rel} .ladder-nav`);
    assert.match(html, /createModelLoader\(/, `${rel} createModelLoader`);
    assert.match(
      html,
      /modelId: "Xenova\/DeBERTa-v3-base-mnli-fever-anli"/,
      `${rel} literal modelId`,
    );
    assert.match(html, /classList\.toggle\("err"/, `${rel} visible .status.err`);
    assert.match(html, /clearInputError\(/, `${rel} clearInputError()`);
    assert.match(html, /err\?\.isDisposed/, `${rel} isDisposed suppression`);
    assert.match(html, /onDispose:/, `${rel} onDispose`);
    assert.match(html, /pagehide/, `${rel} pagehide`);
    assert.match(html, /role="status"/, `${rel} role=status`);
    if (upload) {
      assert.match(html, /type="file"/, `${rel} file input`);
      assert.match(html, /wireFileAndDrop\(/, `${rel} wireFileAndDrop`);
      assert.match(html, /wireWindowPaste\(/, `${rel} wireWindowPaste`);
      assert.match(html, /handleFiles[\s\S]*finally\s*\{/, `${rel} handleFiles try/finally`);
    }
    const panels = [...html.matchAll(/data-src="([^"]+)"\s+data-lines="(\d+)-(\d+)"/g)];
    assert.ok(panels.length >= 2, `${rel} has >=2 Show the code panels`);
    for (const m of panels) {
      const target = path.resolve(path.dirname(abs), m[1]);
      assert.ok(fs.existsSync(target), `${rel} Show the code target ${m[1]} exists`);
      const lines = linesOf(target);
      const start = Number(m[2]);
      const end = Number(m[3]);
      assert.ok(end > start && end <= lines.length, `${rel} ${m[1]} range ${start}-${end}`);
      assert.match(
        lines[start - 1],
        /^(?:export\s+)?(?:async\s+)?(?:function\s+\w+|class\s+\w+)/,
        `${rel} ${m[1]} start ${start} must be a declaration: ${lines[start - 1]}`,
      );
      assert.equal(lines[end - 1].trim(), "}", `${rel} ${m[1]} end ${end} must be closing brace`);
    }
  }

  const mm = fs.readFileSync(path.join(MODEL_DIR, "multi-model/index.html"), "utf8");
  assert.ok(mm.includes("<div data-model-pack></div>"), "multi-model has [data-model-pack]");
  assert.ok(
    mm.indexOf("data-model-pack") < mm.indexOf('class="stage-cards"'),
    "Pack Bar placed ABOVE .stage-cards",
  );
  assert.equal([...mm.matchAll(/group: false/g)].length, 2, "both stage loaders pass group: false");
  assert.match(mm, /s1ReleasedAt = -Infinity/, "s1ReleasedAt initialized to -Infinity");
  assert.match(mm, /s2ReleasedAt = -Infinity/, "s2ReleasedAt initialized to -Infinity");
  assert.match(mm, /s2Loader\?\.getSnapshot\?\.\(\)/, "s2Loader?.getSnapshot?.() present");
  assert.match(mm, /s1Loader\?\.getSnapshot\?\.\(\)/, "s1Loader?.getSnapshot?.() present");
  assert.match(mm, /modelId: "Snowflake\/snowflake-arctic-embed-xs"/);
  assert.match(mm, /modelId: "Xenova\/DeBERTa-v3-base-mnli-fever-anli"/);
});

test("conformance.json and _questions.json are schema-valid", () => {
  const suite = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(suite), []);
  assert.equal(suite.id, "deberta-v3-base-mnli-fever-anli");
  assert.equal(suite.identity.hfId, "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli");
  assert.equal(suite.suiteHash, computeSuiteHash(suite.assertions));

  const critique = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "_questions.json"), "utf8"));
  assert.deepEqual(validateCritique(critique), []);
  assert.equal(critique.id, "deberta-v3-base-mnli-fever-anli");
  assert.ok(critique.guidanceConsulted.length >= 2);
});
