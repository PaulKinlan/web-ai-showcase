// Browser-free, network-free unit, lifecycle, and static-contract tests for
// models/neurobert-ner/ (NeuroBERT-NER, boltuix/NeuroBERT-NER -> onnx-community/NeuroBERT-NER-ONNX).

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  alignTokensToText,
  applyTextPerturbation,
  ARCHITECTURE_SPEC,
  buildAnnotatedSegments,
  COMBINED_MULTI_SIZE_MB,
  computeClassDistribution,
  computeSpanOverlapMetrics,
  DEVICE,
  DTYPE,
  escapeCsvCell,
  formatEntitiesCsv,
  formatEntitiesJsonl,
  formatMultiModelCsv,
  ID2LABEL,
  LICENSE,
  mergeBioSubwords,
  ONNX_MODEL_ID,
  ONTONOTES_CLASSES,
  parseBatchInput,
  parseBioTag,
  parseRfc4180Csv,
  PERTURBATION_MODES,
  rankEntityGroundedPassages,
  RUNTIME,
  SIZE_MB,
  SLUG,
  STAGE2_MODEL_ID,
  STAGE2_SIZE_MB,
  TASK,
  UPSTREAM_MODEL_ID,
  VERIFIED_BYTES,
  WILD_PROBES,
} from "../models/neurobert-ner/neurobert-core.mjs";

import {
  isDisposedError,
  MsMarcoStageClient,
  NeuroBertEngine,
} from "../models/neurobert-ner/neurobert.js";

import { computeSuiteHash, validateCritique } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");
const MODEL_DIR = path.join(ROOT, "models", SLUG);
const ROUTES = [
  "index.html",
  "basics/index.html",
  "practical/index.html",
  "wild/index.html",
  "multi-model/index.html",
];

function createFakeWorker() {
  const listeners = new Map();
  const posted = [];
  let terminated = false;
  const worker = {
    posted,
    get terminated() {
      return terminated;
    },
    addEventListener(type, fn) {
      if (!listeners.has(type)) listeners.set(type, new Set());
      listeners.get(type).add(fn);
    },
    postMessage(msg) {
      if (terminated) throw new Error("Worker already terminated");
      posted.push(msg);
    },
    terminate() {
      terminated = true;
    },
    emit(type, payload) {
      for (const fn of listeners.get(type) || []) {
        fn(type === "message" ? { data: payload } : payload);
      }
    },
  };
  return worker;
}

test("verified model metadata and 37-tag OntoNotes label space match HF config", () => {
  assert.equal(SLUG, "neurobert-ner");
  assert.equal(UPSTREAM_MODEL_ID, "boltuix/NeuroBERT-NER");
  assert.equal(ONNX_MODEL_ID, "onnx-community/NeuroBERT-NER-ONNX");
  assert.equal(TASK, "token-classification");
  assert.equal(DEVICE, "wasm");
  assert.equal(DTYPE, "q8");
  assert.equal(SIZE_MB, 10.4);
  assert.equal(VERIFIED_BYTES, 10374043);
  assert.equal(LICENSE, "apache-2.0");
  assert.equal(RUNTIME, "transformers.js");
  assert.equal(STAGE2_MODEL_ID, "Xenova/ms-marco-MiniLM-L-6-v2");
  assert.equal(STAGE2_SIZE_MB, 23.9);
  assert.equal(COMBINED_MULTI_SIZE_MB, 34.3);

  assert.equal(ARCHITECTURE_SPEC.numHiddenLayers, 2);
  assert.equal(ARCHITECTURE_SPEC.numAttentionHeads, 4);
  assert.equal(ARCHITECTURE_SPEC.hiddenSize, 256);
  assert.equal(ARCHITECTURE_SPEC.vocabSize, 30522);
  assert.equal(ARCHITECTURE_SPEC.doLowerCase, true);

  assert.equal(ONTONOTES_CLASSES.length, 18);
  assert.equal(Object.keys(ID2LABEL).length, 37);
  assert.equal(ID2LABEL[0], "B-CARDINAL");
  assert.equal(ID2LABEL[13], "B-PERSON");
  assert.equal(ID2LABEL[31], "I-PERSON");
  assert.equal(ID2LABEL[36], "O");

  assert.deepEqual(parseBioTag("B-ORG"), { raw: "B-ORG", prefix: "B", type: "ORG" });
  assert.deepEqual(parseBioTag("I-MONEY"), { raw: "I-MONEY", prefix: "I", type: "MONEY" });
  assert.deepEqual(parseBioTag("O"), { raw: "O", prefix: "O", type: null });
});

test("mergeBioSubwords reconstructs ## subwords, BIO spans, offsets, and supports all 3 modes", () => {
  const text =
    "Dr. Elena Vance signed a $2.4 million contract with Acme Robotics in Zürich on March 14, 2026 under Swiss Federal Law.";
  const rawTokens = [
    { entity: "B-PERSON", score: 0.9389, index: 3, word: "elena", start: null, end: null },
    { entity: "I-PERSON", score: 0.8869, index: 4, word: "vance", start: null, end: null },
    { entity: "B-MONEY", score: 0.5426, index: 7, word: "$", start: null, end: null },
    { entity: "I-MONEY", score: 0.812, index: 8, word: "2", start: null, end: null },
    { entity: "I-MONEY", score: 0.79, index: 9, word: ".", start: null, end: null },
    { entity: "I-MONEY", score: 0.83, index: 10, word: "4", start: null, end: null },
    { entity: "I-MONEY", score: 0.8911, index: 11, word: "million", start: null, end: null },
    { entity: "B-ORG", score: 0.8609, index: 14, word: "ac", start: null, end: null },
    { entity: "B-ORG", score: 0.8527, index: 15, word: "##me", start: null, end: null },
    { entity: "I-ORG", score: 0.6828, index: 16, word: "robotics", start: null, end: null },
    { entity: "B-GPE", score: 0.9015, index: 18, word: "zurich", start: null, end: null },
    { entity: "B-DATE", score: 0.8792, index: 20, word: "march", start: null, end: null },
    { entity: "I-DATE", score: 0.719, index: 21, word: "14", start: null, end: null },
    { entity: "I-DATE", score: 0.62, index: 22, word: ",", start: null, end: null },
    { entity: "I-DATE", score: 0.77, index: 23, word: "202", start: null, end: null },
    { entity: "I-DATE", score: 0.81, index: 24, word: "##6", start: null, end: null },
    { entity: "B-NORP", score: 0.4698, index: 26, word: "swiss", start: null, end: null },
  ];

  const merged = mergeBioSubwords(text, rawTokens, { threshold: 0.35, mode: "bio-merged" });
  assert.equal(merged.spans.length, 6);
  assert.deepEqual(
    merged.spans.map((s) => [s.type, s.text]),
    [
      ["PERSON", "Elena Vance"],
      ["MONEY", "$2.4 million"],
      ["ORG", "Acme Robotics"],
      ["GPE", "Zürich"],
      ["DATE", "March 14, 2026"],
      ["NORP", "Swiss"],
    ],
  );
  assert.equal(merged.spans[2].hasSubwordSplit, true);
  assert.equal(merged.spans[2].subwordCount, 1);
  assert.equal(merged.stats.rawSubwordPieces, 2);
  assert.equal(merged.stats.nanCount, 0);

  // Annotated segments must cover 100% of original text verbatim.
  const segs = buildAnnotatedSegments(text, merged.spans);
  assert.equal(segs.map((s) => s.text).join(""), text);

  // Threshold filtering drops low-confidence NORP ("Swiss" 0.4698)
  const high = mergeBioSubwords(text, rawTokens, { threshold: 0.6 });
  assert.equal(high.spans.length, 5);
  assert.ok(!high.spans.some((s) => s.type === "NORP"));

  // Min aggregation reflects lowest token score in Acme Robotics (0.6828)
  const minAgg = mergeBioSubwords(text, rawTokens, { threshold: 0, aggregation: "min" });
  const org = minAgg.spans.find((s) => s.type === "ORG");
  assert.equal(org.score, 0.6828);

  // Raw subword mode keeps all 17 tokens separate
  const rawMode = mergeBioSubwords(text, rawTokens, { threshold: 0, mode: "raw-subwords" });
  assert.equal(rawMode.spans.length, 17);

  // Subword-glued mode merges ac+##me and 202+##6 without merging B+I words
  const glued = mergeBioSubwords(text, rawTokens, { threshold: 0, mode: "subword-glued" });
  assert.equal(glued.spans.length, 15);

  // Orphan I- promotion vs strict rejection
  const orphan = [{ entity: "I-ORG", score: 0.85, index: 1, word: "robotics" }];
  assert.equal(
    mergeBioSubwords("robotics", orphan, { promoteOrphanI: true }).spans[0].orphanI,
    true,
  );
  assert.equal(mergeBioSubwords("robotics", orphan, { promoteOrphanI: false }).spans.length, 0);

  // Class distribution sums to 100% across detected classes and exposes all 18 when includeZero=true
  const distAll = computeClassDistribution(merged.spans, { includeZero: true });
  assert.equal(distAll.length, 18);
  assert.equal(distAll.filter((d) => d.count > 0).length, 6);

  // Offset aligner handles explicit valid offsets cleanly
  const explicit = alignTokensToText("Zurich", [
    { entity: "B-GPE", score: 0.9, index: 1, word: "zurich", start: 0, end: 6 },
  ]);
  assert.equal(explicit[0].surface, "Zurich");
});

test("perturbation transforms and span overlap metrics detect flips, drops, and exact invariance", () => {
  const base = "Dr. Elena Vance signed a $2.4 million contract with Acme Robotics in Zurich.";
  assert.equal(applyTextPerturbation(base, "lowercase"), base.toLowerCase());
  assert.ok(!applyTextPerturbation(base, "strip-punct").includes("$"));
  assert.match(applyTextPerturbation(base, "noisy-asr"), /^uh /);
  assert.match(applyTextPerturbation(base, "hyphen-url"), /https:\/\//);
  assert.match(applyTextPerturbation(base, "typo-split"), /Zuri ch/);
  assert.equal(PERTURBATION_MODES.length, 5);
  assert.equal(WILD_PROBES.length, 8);

  const spansA = [
    { type: "PERSON", text: "Elena Vance", normalizedText: "elena vance", score: 0.91 },
    { type: "ORG", text: "Acme Robotics", normalizedText: "acme robotics", score: 0.82 },
    { type: "GPE", text: "Zurich", normalizedText: "zurich", score: 0.9 },
  ];
  const identical = computeSpanOverlapMetrics(spansA, spansA);
  assert.equal(identical.f1Pct, 100);
  assert.equal(identical.flips.length, 0);
  assert.equal(identical.dropped.length, 0);

  const spansB = [
    { type: "PERSON", text: "Elena Vance", normalizedText: "elena vance", score: 0.91 },
    { type: "PRODUCT", text: "Acme Robotics", normalizedText: "acme robotics", score: 0.61 },
  ];
  const diff = computeSpanOverlapMetrics(spansA, spansB);
  assert.equal(diff.exactMatches, 1);
  assert.equal(diff.flips.length, 1);
  assert.equal(diff.flips[0].kind, "type-flip");
  assert.equal(diff.flips[0].baseType, "ORG");
  assert.equal(diff.flips[0].pertType, "PRODUCT");
  assert.equal(diff.dropped.length, 1);
  assert.equal(diff.dropped[0].type, "GPE");
});

test("RFC 4180 CSV / JSONL parsing and OWASP formula-safe CSV export neutralize injection payloads", () => {
  assert.equal(escapeCsvCell("=CMD|' /C calc'!A0"), "'=CMD|' /C calc'!A0");
  assert.equal(escapeCsvCell("  =SUM(A1:A2)"), "'  =SUM(A1:A2)");
  assert.equal(escapeCsvCell("+1+1"), "'+1+1");
  assert.equal(escapeCsvCell("-2+3"), "'-2+3");
  assert.equal(escapeCsvCell("@HYPERLINK(1)"), "'@HYPERLINK(1)");
  assert.equal(escapeCsvCell('a,"b"'), '"a,""b"""');

  const csvRaw =
    'id,dept,clause\nR1,Ops,"Acme, Inc. paid ""$2M"" in Zurich."\nR2,HR,"=SUM(A1:A2) Maria in Madrid"';
  const rows = parseRfc4180Csv(csvRaw);
  assert.equal(rows.length, 3);
  assert.equal(rows[1][2], 'Acme, Inc. paid "$2M" in Zurich.');

  const parsedCsv = parseBatchInput(csvRaw, "csv");
  assert.equal(parsedCsv.selectedCol, 2);
  assert.equal(parsedCsv.records.length, 2);
  assert.equal(parsedCsv.records[0].id, "R1");

  const parsedJsonl = parseBatchInput(
    '{"id":"j1","text":"Zurich"}\n{"id":"j2","text":"Tokyo"}',
    "jsonl",
  );
  assert.equal(parsedJsonl.records.length, 2);
  assert.equal(parsedJsonl.records[1].id, "j2");

  const records = [
    {
      id: "R2",
      text: "=SUM(A1:A2) Maria in Madrid",
      inferMs: 18,
      nanCount: 0,
      spans: [
        {
          type: "PERSON",
          group: "actors",
          text: "=Maria",
          score: 0.91,
          tokenCount: 1,
          hasSubwordSplit: false,
          start: 12,
          end: 17,
        },
      ],
    },
  ];
  const csvOut = formatEntitiesCsv(records);
  assert.match(csvOut, /'=Maria/);
  assert.match(csvOut, /'=SUM\(A1:A2\)/);

  const jsonlOut = formatEntitiesJsonl(records);
  const parsedLine = JSON.parse(jsonlOut.trim());
  assert.equal(parsedLine.upstreamRepo, UPSTREAM_MODEL_ID);
  assert.equal(parsedLine.onnxRepo, ONNX_MODEL_ID);
  assert.equal(parsedLine.entities.length, 1);
});

test("rankEntityGroundedPassages fuses Stage 1 NER entities with Stage 2 MS MARCO logits", () => {
  const qSpans = [{ type: "GPE", text: "Switzerland", normalizedText: "switzerland", score: 0.9 }];
  const entries = [
    {
      passage: "Acme Robotics in Zurich signed a $2.4 million deal.",
      spans: [
        { type: "ORG", text: "Acme Robotics", normalizedText: "acme robotics", score: 0.85 },
        { type: "GPE", text: "Zurich", normalizedText: "zurich", score: 0.9 },
      ],
    },
    {
      passage: "Switzerland tourism report.",
      spans: [{ type: "GPE", text: "Switzerland", normalizedText: "switzerland", score: 0.92 }],
    },
  ];
  const rr = [
    { idx: 0, passage: entries[0].passage, logit: 4.12, prob: 0.984, lexical: 0.2 },
    { idx: 1, passage: entries[1].passage, logit: -1.5, prob: 0.182, lexical: 0.6 },
  ];
  const ranked = rankEntityGroundedPassages(qSpans, entries, rr);
  assert.equal(ranked[0].idx, 0);
  assert.equal(ranked[0].finalRank, 1);
  assert.equal(ranked[0].lexicalRank, 2);
  assert.equal(ranked[0].lexicalShift, 1);
  assert.equal(ranked[1].matchedEntityCount, 1);

  const csv = formatMultiModelCsv("=Query", ranked);
  assert.match(csv, /'=Query/);
});

test("NeuroBertEngine and MsMarcoStageClient enforce coalesced load, FIFO queue, fatal recovery, and clean dispose", async () => {
  const created = [];
  const engine = new NeuroBertEngine({
    workerFactory: () => {
      const w = createFakeWorker();
      created.push(w);
      return w;
    },
  });

  // Coalesced concurrent load() sends only 1 load message.
  const p1 = engine.load();
  const p2 = engine.load();
  assert.equal(created.length, 1);
  assert.equal(created[0].posted.length, 1);
  assert.equal(created[0].posted[0].type, "load");

  created[0].emit("message", { type: "ready", device: "wasm", dtype: "q8", sizeMB: 10.4 });
  const [r1, r2] = await Promise.all([p1, p2]);
  assert.equal(r1.device, "wasm");
  assert.equal(r2.sizeMB, 10.4);

  // Strict FIFO outbound queue: second extract stays queued until first resolves.
  const e1 = engine.extract("First");
  const e2 = engine.extract("Second");
  assert.equal(created[0].posted.length, 2);
  const firstId = created[0].posted[1].id;
  created[0].emit("message", {
    type: "result",
    id: firstId,
    spans: [],
    rawTokens: [],
    inferMs: 12,
  });
  await e1;
  assert.equal(created[0].posted.length, 3);
  const secondId = created[0].posted[2].id;
  created[0].emit("message", {
    type: "result",
    id: secondId,
    spans: [],
    rawTokens: [],
    inferMs: 11,
  });
  await e2;

  // Dispose immediately rejects pending op with isDisposed=true and terminates worker.
  const e3 = engine.extract("In flight");
  engine.dispose("user release");
  await assert.rejects(e3, (err) => isDisposedError(err) === true);
  assert.equal(created[0].terminated, true);

  // Stage 2 MsMarcoStageClient fatal crash teardown allows clean retry on a fresh worker.
  const s2Workers = [];
  const s2 = new MsMarcoStageClient({
    workerFactory: () => {
      const w = createFakeWorker();
      s2Workers.push(w);
      return w;
    },
  });
  const failLoad = s2.load();
  s2Workers[0].emit("error", { message: "boom" });
  await assert.rejects(failLoad, /boom/);
  assert.equal(s2Workers[0].terminated, true);

  const retryLoad = s2.load();
  assert.equal(s2Workers.length, 2);
  s2Workers[1].emit("message", { type: "ready", device: "wasm" });
  await retryLoad;

  const rReq = s2.rerank("q", ["a", "b"]);
  const rid = s2Workers[1].posted[1].id;
  s2Workers[1].emit("message", { type: "result", id: rid, results: [], ms: 40 });
  const rOut = await rReq;
  assert.equal(rOut.ms, 40);
  s2.dispose();
  assert.equal(s2Workers[1].terminated, true);
});

test("static contract: zero .innerHTML, zero raw hex, zero 999px pills, [hidden], literal IDs, no @version prose", () => {
  const css = fs.readFileSync(path.join(MODEL_DIR, "neurobert.css"), "utf8");
  assert.doesNotMatch(css, /#[0-9a-fA-F]{3,8}\b/, "neurobert.css must contain zero raw hex colors");
  assert.doesNotMatch(css, /999px/, "neurobert.css must contain zero 999px pill soup");
  assert.match(
    css,
    /\[hidden\]\s*\{[^}]*display:\s*none\s*!important/i,
    "neurobert.css must enforce [hidden] { display: none !important; }",
  );

  const jsFiles = ["worker.js", "neurobert-core.mjs", "neurobert.js"];
  for (const rel of [...ROUTES, ...jsFiles]) {
    const src = fs.readFileSync(path.join(MODEL_DIR, rel), "utf8");
    assert.doesNotMatch(src, /\.innerHTML\b/, `${rel} must not use .innerHTML`);
    assert.doesNotMatch(
      src,
      /@\d+\.\d+\.\d+/,
      `${rel} must not contain hardcoded @version strings or @version: prose punctuation`,
    );
  }

  for (const rel of ROUTES) {
    const html = fs.readFileSync(path.join(MODEL_DIR, rel), "utf8");
    assert.match(html, /createModelLoader\(/, `${rel} must use createModelLoader`);
    assert.match(
      html,
      /"onnx-community\/NeuroBERT-NER-ONNX"/,
      `${rel} must quote literal ONNX modelId`,
    );
    assert.match(html, /dispose:\s*async/, `${rel} must provide genuine dispose callback`);
    assert.match(html, /lib\/show-code\.js/, `${rel} must load show-code.js`);
    assert.match(html, /<main id="content" tabindex="-1">/, `${rel} must expose skip target`);
    assert.match(
      html,
      /role="status"[^>]*aria-live="polite"/,
      `${rel} must expose accessible live status`,
    );
  }

  const mmHtml = fs.readFileSync(path.join(MODEL_DIR, "multi-model/index.html"), "utf8");
  const packIdx = mmHtml.indexOf("<div data-model-pack></div>");
  const cardsIdx = mmHtml.indexOf('class="stage-cards"');
  assert.ok(
    packIdx > 0 && cardsIdx > packIdx,
    "multi-model/ must place <div data-model-pack></div> before .stage-cards",
  );
  assert.match(mmHtml, /tuckIndividual:\s*true/, "multi-model/ must pass tuckIndividual: true");
  assert.match(
    mmHtml,
    /"Xenova\/ms-marco-MiniLM-L-6-v2"/,
    "multi-model/ must quote literal Stage 2 MS MARCO modelId",
  );

  const workerSrc = fs.readFileSync(path.join(MODEL_DIR, "worker.js"), "utf8");
  assert.match(workerSrc, /from "\.\.\/\.\.\/lib\/webai\.js"/, "worker.js must use shared pin");
  assert.match(
    workerSrc,
    /pipeline\(\s*"token-classification",\s*"onnx-community\/NeuroBERT-NER-ONNX"/,
    "worker.js must pass literal task and model ID at pipeline()",
  );
  assert.match(workerSrc, /\.dispose\?\.\(\)/, "worker.js must genuinely dispose pipeline");
});

test("NON_LITERAL_STAGE_PATTERNS and exact show-code data-lines boundaries pass across all 5 routes", () => {
  const NON_LITERAL_STAGE_PATTERNS = [
    /\bpipeline\s*\(\s*["'`][^"'`]*["'`]\s*,\s*(?!["'`)\s])/g,
    /(?<![\w$-])modelId\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
    /(?<![\w$-])model\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
    /\bfrom_?pretrained\s*\(\s*(?!["'`)\s])/gi,
  ];

  const filesToScan = [...ROUTES, "worker.js", "neurobert-core.mjs", "neurobert.js"];
  for (const rel of filesToScan) {
    const raw = fs.readFileSync(path.join(MODEL_DIR, rel), "utf8");
    const codeOnly = rel.endsWith(".html")
      ? [...raw.matchAll(/<script\b[^>]*>([\s\S]*?)<\/script>/gi)].map((m) => m[1]).join("\n")
      : raw;
    const scanTarget = codeOnly.replace(/\/\*[\s\S]*?\*\//g, " ").replace(/\/\/[^\n]*/g, " ");
    for (const re of NON_LITERAL_STAGE_PATTERNS) {
      re.lastIndex = 0;
      const hit = re.exec(scanTarget);
      assert.equal(
        hit,
        null,
        `NON_LITERAL_STAGE_PATTERNS hit in ${rel}: ${
          hit ? scanTarget.slice(hit.index, hit.index + 60) : ""
        }`,
      );
    }
  }

  let checkedCount = 0;
  for (const rel of ROUTES) {
    const htmlPath = path.join(MODEL_DIR, rel);
    const html = fs.readFileSync(htmlPath, "utf8");
    for (
      const m of html.matchAll(
        /<details[^>]*class="show-code"[^>]*data-src="([^"]+)"[^>]*data-lines="(\d+)-(\d+)"/g,
      )
    ) {
      const [, srcRel, startStr, endStr] = m;
      const start = Number(startStr);
      const end = Number(endStr);
      const targetPath = path.resolve(path.dirname(htmlPath), srcRel);
      const lines = fs.readFileSync(targetPath, "utf8").split("\n");
      assert.ok(
        start >= 1 && end <= lines.length && start < end,
        `${rel} invalid show-code range ${start}-${end}`,
      );
      const firstLine = lines[start - 1].trim();
      const lastLine = lines[end - 1].trim();
      assert.match(
        firstLine,
        /^(?:export\s+)?(?:(?:async\s+)?function|class)\s+\w+/,
        `${rel} show-code slice must start on a function/class declaration (got: ${firstLine})`,
      );
      assert.equal(
        lastLine,
        "}",
        `${rel} show-code slice must end on exact closing brace '}' (got: ${lastLine})`,
      );
      checkedCount += 1;
    }
  }
  assert.equal(checkedCount, 7, "expected 7 exact show-code slices across all 5 routes");
});

test("conformance.json suiteHash and _questions.json validateCritique pass with zero errors", () => {
  const confPath = path.join(MODEL_DIR, "conformance.json");
  assert.ok(fs.existsSync(confPath), "conformance.json must exist");
  const conf = JSON.parse(fs.readFileSync(confPath, "utf8"));
  assert.equal(conf.id, SLUG);
  assert.equal(conf.suiteHash, computeSuiteHash(conf.assertions));

  const qPath = path.join(MODEL_DIR, "_questions.json");
  assert.ok(fs.existsSync(qPath), "_questions.json must exist");
  const critique = JSON.parse(fs.readFileSync(qPath, "utf8"));
  const errs = validateCritique(critique);
  assert.deepEqual(errs, [], `validateCritique errors: ${errs.join("; ")}`);
});
