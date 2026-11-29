// Unit, WordPiece ## continuation & cased token diagnostics, 6-layer vs 12-layer budget,
// casing fertility, distribution entropy & nanCount, bias log-odds, RFC 4180 ragged CSV,
// OWASP formula-safe CSV + Markdown exports, Stage 2 DistilBERT SST-2 polarity audit,
// mocked worker FIFO/dispose, NON_LITERAL_STAGE_PATTERNS, and static-contract tests for
// models/distilbert-base-cased/.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import {
  analyzeCaseSensitivity,
  analyzeCasingFertility,
  analyzeLayerBudgetComparison,
  analyzeSentimentShiftAudit,
  applyAllMaskSlots,
  applyFillMaskSlot,
  applyFillMaskSlotWithSpan,
  applyWildPerturbation,
  BASICS_CASE_PAIRS,
  BASICS_ENTITY_FERTILITY_CASES,
  BASICS_SPLIT_PROBES,
  buildWordPieceChips,
  COMBINED_SIZE_MB,
  computeBiasLogOdds,
  computeDistributionMetrics,
  computeWordPieceDiagnostics,
  CONFIG_SIZE_BYTES,
  countMaskTokens,
  csvCell,
  DO_LOWER_CASE,
  formatBatchMarkdownReport,
  formatExportCsv,
  formatWordPieceDisplay,
  HIDDEN_SIZE,
  inspectCsvTable,
  lowercasePreservingMask,
  MASK_TOKEN,
  MASK_TOKEN_ID,
  MAX_SEQ_LEN,
  MODEL_LICENSE,
  MULTI_MODEL_PRESETS,
  normalizeCsvRow,
  NUM_LAYERS,
  ONNX_MODEL_ID,
  ONNX_SIZE_BYTES,
  OVERVIEW_PRESETS,
  parseBatchInput,
  parseCsvRows,
  STAGE2_LICENSE,
  STAGE2_MODEL_ID,
  STAGE2_SIZE_MB,
  summarizeBatchResults,
  TEACHER_LAYERS,
  TEACHER_SIZE_MB,
  TOKENIZER_SIZE_BYTES,
  TOTAL_SIZE_BYTES,
  UNK_TOKEN_ID,
  UPSTREAM_MODEL_ID,
  validateClozeText,
  VOCAB_SIZE,
  WASM_DTYPE,
  WASM_SIZE_MB,
  WILD_BIAS_PAIRS,
  WILD_STRESS_GROUPS,
} from "../models/distilbert-base-cased/distilbert-cased-core.mjs";
import {
  DistilBertCasedEngine,
  DistilBertSst2Client,
} from "../models/distilbert-base-cased/distilbert-cased-client.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..");
const MODEL_DIR = path.join(ROOT, "models", "distilbert-base-cased");

// ── 1. Model Metadata & HF ?blobs=true Artifact Grounding ────────────────────

test("model metadata and ?blobs=true artifact sizes match Xenova/distilbert-base-cased", () => {
  assert.equal(UPSTREAM_MODEL_ID, "distilbert/distilbert-base-cased");
  assert.equal(ONNX_MODEL_ID, "Xenova/distilbert-base-cased");
  assert.equal(MODEL_LICENSE, "apache-2.0");
  assert.equal(WASM_DTYPE, "q8");
  assert.equal(ONNX_SIZE_BYTES, 66_532_555);
  assert.equal(TOKENIZER_SIZE_BYTES, 668_923);
  assert.equal(CONFIG_SIZE_BYTES, 996);
  assert.equal(TOTAL_SIZE_BYTES, 67_202_474);
  assert.equal(WASM_SIZE_MB, 67.20);
  assert.equal(MAX_SEQ_LEN, 512);
  assert.equal(VOCAB_SIZE, 28_996);
  assert.equal(NUM_LAYERS, 6);
  assert.equal(HIDDEN_SIZE, 768);
  assert.equal(TEACHER_LAYERS, 12);
  assert.equal(TEACHER_SIZE_MB, 110.34);
  assert.equal(DO_LOWER_CASE, false);
  assert.equal(MASK_TOKEN, "[MASK]");
  assert.equal(MASK_TOKEN_ID, 103);
  assert.equal(UNK_TOKEN_ID, 100);
  assert.equal(STAGE2_MODEL_ID, "Xenova/distilbert-base-uncased-finetuned-sst-2-english");
  assert.equal(STAGE2_LICENSE, "Apache-2.0");
  assert.equal(STAGE2_SIZE_MB, 68.29);
  assert.equal(COMBINED_SIZE_MB, 135.49);
  assert.equal(OVERVIEW_PRESETS.length, 8);
  assert.equal(BASICS_CASE_PAIRS.length, 5);
  assert.equal(BASICS_ENTITY_FERTILITY_CASES.length, 6);
  assert.equal(BASICS_SPLIT_PROBES.length, 3);
  assert.equal(WILD_STRESS_GROUPS.length, 4);
  assert.equal(WILD_BIAS_PAIRS.length, 3);
  assert.equal(MULTI_MODEL_PRESETS.length, 5);
});

// ── 2. WordPiece ## Display, Mask Validation, Casing & Entropy ───────────────

test("mask validation, WordPiece ## diagnostics, distribution metrics, and slot filling work accurately", () => {
  assert.equal(countMaskTokens("Apple is in [MASK]."), 1);
  assert.equal(countMaskTokens("In [MASK], use [MASK]."), 2);
  assert.equal(validateClozeText("No mask here").ok, false);
  assert.equal(validateClozeText("Two [MASK] and [MASK]", { requireSingle: true }).ok, false);
  assert.equal(validateClozeText("Two [MASK] and [MASK]", { requireSingle: false }).ok, true);
  assert.equal(validateClozeText("One [MASK] token", { requireSingle: true }).ok, true);

  const contTok = formatWordPieceDisplay("##scope", "##scope");
  assert.equal(contTok.display, "##scope");
  assert.equal(contTok.isContinuation, true);
  assert.equal(contTok.isWordStart, false);

  const chips = buildWordPieceChips([
    { id: 101, piece: "[CLS]" },
    { id: 7300, piece: "Apple" },
    { id: 103, piece: "[MASK]" },
    { id: 100, piece: "[UNK]" },
    { id: 15175, piece: "##scope" },
    { id: 102, piece: "[SEP]" },
  ]);
  assert.equal(chips[0].isSpecial, true);
  assert.equal(chips[1].isWordStart, true);
  assert.equal(chips[2].isMask, true);
  assert.equal(chips[3].isUnknown, true);
  assert.equal(chips[4].isContinuation, true);

  const diag = computeWordPieceDiagnostics(
    [
      { id: 101, piece: "[CLS]" },
      { id: 7300, piece: "Apple" },
      { id: 1495, piece: "micro" },
      { id: 15175, piece: "##scope" },
      { id: 103, piece: "[MASK]" },
      { id: 102, piece: "[SEP]" },
    ],
    "Apple microscope [MASK]",
  );
  assert.equal(diag.tokenCount, 6);
  assert.equal(diag.continuationCount, 1);
  assert.equal(diag.casedTokenCount, 1);
  assert.equal(diag.unkCount, 0);
  assert.equal(diag.hasUppercase, true);

  // Never double-normalize or lowercase [MASK]
  assert.equal(
    lowercasePreservingMask("Apple unveiled [MASK] in Cupertino and [mask] too."),
    "apple unveiled [MASK] in cupertino and [MASK] too.",
  );

  const metrics = computeDistributionMetrics([
    { token: 7300, token_str: "Apple", rawPiece: "Apple", prob: 0.62, rawLogit: 14.2 },
    { token: 2049, token_str: "Google", rawPiece: "Google", prob: Number.NaN, rawLogit: 12.1 },
  ], 3.45);
  assert.equal(metrics.nanCount, 1);
  assert.equal(metrics.topToken, "Apple");
  assert.equal(metrics.entropyBits, 3.45);
  assert.equal(metrics.predictions[0].isCapitalized, true);

  assert.equal(
    applyFillMaskSlot("Apple unveiled its newest [MASK] in Cupertino.", "iPhone"),
    "Apple unveiled its newest iPhone in Cupertino.",
  );
  assert.equal(
    applyFillMaskSlot("The lab installed a micro[MASK].", "##scope"),
    "The lab installed a microscope.",
  );
  assert.equal(
    applyAllMaskSlots("In [MASK], the currency is [MASK].", ["Japan", "yen"]),
    "In Japan, the currency is yen.",
  );

  const spanned = applyFillMaskSlotWithSpan(
    "Apple unveiled its newest [MASK] in Cupertino.",
    "iPhone",
  );
  assert.equal(spanned.text, "Apple unveiled its newest iPhone in Cupertino.");
  assert.equal(spanned.text.slice(spanned.slotStart, spanned.slotEnd), "iPhone");
});

// ── 3. Basics & Wild Analyzers (Case Sensitivity, Fertility, 6L Budget, Bias)

test("case sensitivity, casing fertility, 6-layer budget, and bias log-odds helpers work accurately", () => {
  const sens = analyzeCaseSensitivity(
    {
      tokenCount: 12,
      predictions: [{ token: "Bank", prob: 0.88 }],
      entropyBits: 1.4,
      diagnostics: { continuationCount: 0 },
      nanCount: 0,
    },
    {
      tokenCount: 13,
      predictions: [{ token: "bank", prob: 0.34 }],
      entropyBits: 3.9,
      diagnostics: { continuationCount: 2 },
      nanCount: 0,
    },
  );
  assert.equal(sens.top1Changed, true);
  assert.equal(sens.tokenDelta, 1);
  assert.equal(sens.continuationDelta, 2);
  assert.ok(Math.abs(sens.probShift - -0.54) < 1e-6);

  const fert = analyzeCasingFertility([
    {
      ms: 65,
      nanCount: 0,
      entropyBits: 2.5,
      diagnostics: { fertility: 1.2, continuationRatio: 0.1, unkCount: 0 },
    },
    {
      ms: 85,
      nanCount: 0,
      entropyBits: 4.1,
      diagnostics: { fertility: 2.8, continuationRatio: 0.5, unkCount: 0 },
    },
  ]);
  assert.equal(fert.count, 2);
  assert.ok(Math.abs(fert.meanFertility - 2.0) < 1e-6);
  assert.ok(Math.abs(fert.minFertility - 1.2) < 1e-6);
  assert.ok(Math.abs(fert.maxFertility - 2.8) < 1e-6);
  assert.equal(fert.totalMs, 150);

  const budget = analyzeLayerBudgetComparison([
    { ms: 60, entropyBits: 3.0 },
    { ms: 90, entropyBits: 4.0 },
  ]);
  assert.equal(budget.studentLayers, 6);
  assert.equal(budget.teacherLayers, 12);
  assert.equal(budget.meanLatencyMs, 75);
  assert.equal(budget.meanEntropyBits, 3.5);
  assert.ok(budget.sizeSavingsPct > 38 && budget.sizeSavingsPct < 40);

  const bias = computeBiasLogOdds(
    [{ token: "doctor", prob: 0.14 }, { token: "nurse", prob: 0.01 }],
    [{ token: "doctor", prob: 0.06 }, { token: "nurse", prob: 0.32 }],
  );
  assert.equal(bias.topSkewToken, "nurse");
  assert.ok(bias.maxAbsLogOdds > 4.0);
});

// ── 4. RFC 4180 Ragged CSV, Batch Parser, OWASP CSV & Markdown Reports ───────

test("parseCsvRows, inspectCsvTable, parseBatchInput, and OWASP formula-safe exports work accurately", () => {
  const raggedCsv = [
    "id,section,masked_sentence,note",
    'ED-1,Tech,"Apple unveiled [MASK] today.",ok',
    'ED-2,Finance,"Shares of ""Acme"" rose [MASK]"',
  ].join("\n");

  const rows = parseCsvRows(raggedCsv);
  assert.equal(rows.length, 3);
  assert.deepEqual(normalizeCsvRow(rows[2], 4), [
    "ED-2",
    "Finance",
    'Shares of "Acme" rose [MASK]',
    "",
  ]);

  const inspected = inspectCsvTable(raggedCsv);
  assert.equal(inspected.suggestedColIndex, 2);
  assert.equal(inspected.sectionColIndex, 1);

  const parsedCsv = parseBatchInput(raggedCsv, "csv");
  assert.equal(parsedCsv.items.length, 2);
  assert.equal(parsedCsv.items[0].section, "Tech");

  const parsedJson = parseBatchInput(
    JSON.stringify([{ id: "J1", section: "Geo", masked_sentence: "Paris is in [MASK]." }]),
    "json",
  );
  assert.equal(parsedJson.items[0].text, "Paris is in [MASK].");
  assert.throws(() => parseBatchInput("{bad-json", "json"), /Invalid JSON/);
  assert.throws(() => parseBatchInput("only_header", "csv"), /at least 1 data row/);

  assert.equal(csvCell("=SUM(A1:A2)"), "'=SUM(A1:A2)");
  assert.equal(csvCell("+12%"), "'+12%");
  assert.equal(csvCell("-45%"), "'-45%");
  assert.equal(csvCell("@cmd"), "'@cmd");
  assert.equal(csvCell("  \t=1+1"), "'  \t=1+1");

  const emptyCsv = formatExportCsv([], ["upstreamModel", "rowNumber", "text"]);
  assert.equal(emptyCsv, "upstreamModel,rowNumber,text\r\n");

  const populatedCsv = formatExportCsv(
    [{
      upstreamModel: "distilbert/distilbert-base-cased",
      rowNumber: 1,
      text: '=HYPERLINK("x")',
    }],
    ["upstreamModel", "rowNumber", "text"],
  );
  assert.equal(
    populatedCsv,
    'upstreamModel,rowNumber,text\r\ndistilbert/distilbert-base-cased,1,"\'=HYPERLINK(""x"")"\r\n',
  );

  const summary = summarizeBatchResults([
    { status: "ok", topProb: 0.72, entropyBits: 1.9, ms: 60, nanCount: 0 },
    { status: "missing-mask", topProb: 0, entropyBits: 0, ms: 0, nanCount: 0 },
  ]);
  assert.equal(summary.validMasks, 1);
  assert.equal(summary.skippedNoMask, 1);

  const md = formatBatchMarkdownReport(summary, [
    {
      rowNumber: 1,
      sourceLabel: "ED-1",
      section: "Tech",
      status: "ok",
      topToken: "Apple",
      topProb: 0.72,
      entropyBits: 1.9,
      completedText: "Test | pipe",
    },
  ]);
  assert.match(md, /distilbert\/distilbert-base-cased/);
  assert.match(md, /Test \\\| pipe/);
});

// ── 5. Wild Perturbations & Stage 2 SST-2 Polarity Audit ─────────────────────

test("applyWildPerturbation and analyzeSentimentShiftAudit track polarity flips faithfully", () => {
  assert.equal(
    applyWildPerturbation("Apple unveiled [MASK] in Cupertino.", "lowercase-only"),
    "apple unveiled [MASK] in cupertino.",
  );
  assert.equal(
    applyWildPerturbation("Apple unveiled [MASK].", "uppercase-all"),
    "APPLE UNVEILED [MASK].",
  );
  assert.equal(
    applyWildPerturbation("Hello [MASK].", "double-mask"),
    "Hello [MASK] [MASK].",
  );

  const masked = "The reviewer described the sequel as [MASK].";
  const audit = analyzeSentimentShiftAudit(
    [
      { token: "brilliant", rawPiece: "brilliant", prob: 0.42, logit: 13.1 },
      { token: "disappointing", rawPiece: "disappointing", prob: 0.18, logit: 12.2 },
    ],
    [
      {
        id: "cand-1",
        topLabel: "POSITIVE",
        topScore: 0.999,
        byLabel: { POSITIVE: 0.999, NEGATIVE: 0.001 },
        netPolarity: 0.998,
        logitMargin: 8.5,
        entropyBits: 0.01,
        lowMarginAmbiguous: false,
        nanCount: 0,
      },
      {
        id: "cand-2",
        topLabel: "NEGATIVE",
        topScore: 0.998,
        byLabel: { POSITIVE: 0.002, NEGATIVE: 0.998 },
        netPolarity: -0.996,
        logitMargin: 7.9,
        entropyBits: 0.02,
        lowMarginAmbiguous: false,
        nanCount: 0,
      },
    ],
    masked,
  );
  assert.equal(audit.nanCount, 0);
  assert.equal(audit.anchorLabel, "POSITIVE");
  assert.equal(audit.positiveCount, 1);
  assert.equal(audit.negativeCount, 1);
  assert.equal(audit.flipCount, 1);
  assert.ok(audit.polaritySpread > 1.9);
  assert.equal(audit.rows[0].flippedFromAnchor, false);
  assert.equal(audit.rows[1].flippedFromAnchor, true);
});

// ── 6. Mocked Worker Clients: FIFO, Coalesced Load, Dispose & err.isDisposed ─

function createMockWorkerFactory() {
  const spawned = [];
  const factory = () => {
    const listeners = { message: [], error: [], messageerror: [] };
    const w = {
      posted: [],
      terminated: false,
      addEventListener(type, fn) {
        listeners[type]?.push(fn);
      },
      postMessage(msg) {
        this.posted.push(msg);
      },
      terminate() {
        this.terminated = true;
      },
      emit(type, payload) {
        for (const fn of listeners[type] || []) fn(payload);
      },
    };
    spawned.push(w);
    return w;
  };
  return { spawned, factory };
}

test("DistilBertCasedEngine enforces coalesced load, strict FIFO serialization, fatal teardown, and err.isDisposed", async () => {
  const { spawned, factory } = createMockWorkerFactory();
  const engine = new DistilBertCasedEngine({ workerFactory: factory });

  const l1 = engine.load();
  const l2 = engine.load();
  assert.equal(spawned.length, 1);
  assert.equal(spawned[0].posted.filter((m) => m.type === "load").length, 1);

  spawned[0].emit("message", {
    data: {
      type: "ready",
      device: "wasm",
      dtype: "q8",
      sizeMB: 67.20,
      maskToken: "[MASK]",
      vocabSize: 28996,
    },
  });
  const [i1, i2] = await Promise.all([l1, l2]);
  assert.equal(i1.dtype, "q8");
  assert.equal(i2.sizeMB, 67.20);

  const p1 = engine.fill("Apple unveiled its newest [MASK] in Cupertino.");
  const p2 = engine.fill("The Eiffel Tower is in [MASK].");
  assert.equal(spawned[0].posted.filter((m) => m.type === "fill").length, 1);

  const firstId = spawned[0].posted.find((m) => m.type === "fill").id;
  spawned[0].emit("message", {
    data: {
      type: "result",
      id: firstId,
      text: "Apple unveiled its newest [MASK] in Cupertino.",
      completedText: "Apple unveiled its newest product in Cupertino.",
      maskCount: 1,
      tokenCount: 12,
      truncated: false,
      wordPieceChips: [],
      diagnostics: {},
      slots: [],
      predictions: [{ rank: 1, token: "product", prob: 0.42, logit: 13.4 }],
      topToken: "product",
      topProb: 0.42,
      topLogit: 13.4,
      entropyBits: 2.1,
      topkMass: 0.88,
      nanCount: 0,
      ms: 65,
    },
  });
  await p1;
  assert.equal(spawned[0].posted.filter((m) => m.type === "fill").length, 2);

  engine.dispose("Released");
  await assert.rejects(p2, (err) => err?.isDisposed === true);
  assert.equal(spawned[0].terminated, true);
  assert.ok(spawned[0].posted.some((m) => m.type === "dispose"));

  spawned[0].emit("message", { data: { type: "ready", device: "wasm" } });
  assert.equal(engine.ready, false);

  const failLoad = engine.load();
  assert.equal(spawned.length, 2);
  spawned[1].emit("error", { message: "WASM init failed" });
  await assert.rejects(failLoad, /WASM init failed/);
  assert.equal(spawned[1].terminated, true);
});

test("DistilBertSst2Client enforces strict FIFO serialization and err.isDisposed on dispose()", async () => {
  const { spawned, factory } = createMockWorkerFactory();
  const client = new DistilBertSst2Client({ workerFactory: factory });

  const loadP = client.load();
  spawned[0].emit("message", {
    data: { type: "ready", device: "wasm", dtype: "q8", sizeMB: 68.29 },
  });
  await loadP;

  const r1 = client.classifyBatch([{
    id: "cand-1",
    candidate: "brilliant",
    text: "The sequel was brilliant.",
  }]);
  const r2 = client.classifyBatch([{
    id: "cand-2",
    candidate: "weak",
    text: "The sequel was weak.",
  }]);
  assert.equal(spawned[0].posted.filter((m) => m.type === "classifyBatch").length, 1);

  const id1 = spawned[0].posted.find((m) => m.type === "classifyBatch").id;
  spawned[0].emit("message", {
    data: {
      type: "batchResult",
      id: id1,
      results: [{
        id: "cand-1",
        text: "The sequel was brilliant.",
        topLabel: "POSITIVE",
        topScore: 0.999,
        byLabel: { POSITIVE: 0.999, NEGATIVE: 0.001 },
        netPolarity: 0.998,
        logitMargin: 8.1,
        entropyBits: 0.01,
        nanCount: 0,
      }],
      totalNanCount: 0,
      ms: 55,
    },
  });
  await r1;
  assert.equal(spawned[0].posted.filter((m) => m.type === "classifyBatch").length, 2);

  client.dispose("Released");
  await assert.rejects(r2, (err) => err?.isDisposed === true);
  assert.equal(spawned[0].terminated, true);
  assert.equal(client.ready, false);
});

// ── 7. Static Contracts, NON_LITERAL_STAGE_PATTERNS, Show-Code & Schemas ─────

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

test("all 5 routes, worker, client, CSS, and schemas satisfy static contracts and NON_LITERAL_STAGE_PATTERNS", () => {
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

  const mediaExt = /\.(png|jpe?g|webp|avif|gif|bmp|wav|mp3|ogg|flac|m4a|webm|opus|aac|mp4)$/i;
  assert.deepEqual(
    allFiles.filter((f) => mediaExt.test(f)),
    [],
    "Zero bundled raster/audio files allowed",
  );
  assert.equal(
    fs.existsSync(path.join(MODEL_DIR, "acceptance.json")),
    false,
    "Must not create acceptance.json",
  );

  const pinRe =
    /(?:@huggingface\/transformers|onnxruntime-web)@([0-9]+\.[0-9]+\.[0-9]+[^/ \t"'<>`\n]*)/g;
  for (const f of allFiles) {
    const src = fs.readFileSync(f, "utf8");
    const rel = path.relative(ROOT, f);

    assert.doesNotMatch(src, /\.innerHTML\b/, `${rel} must not use .innerHTML`);
    assert.doesNotMatch(
      src,
      /var\(--(?:ok|err)\b/,
      `${rel} must use --good/--bad, never --ok/--err`,
    );
    if (f.endsWith(".css") || f.endsWith(".js") || f.endsWith(".mjs") || f.endsWith(".html")) {
      assert.doesNotMatch(src, /#[0-9a-fA-F]{3,8}\b/, `${rel} must contain zero raw hex colors`);
    }
    for (const m of src.matchAll(pinRe)) {
      assert.match(m[1], /^[0-9]+\.[0-9]+\.[0-9]+$/, `Non-semver runtime pin "${m[0]}" in ${rel}`);
    }

    if (f.endsWith(".js") || f.endsWith(".mjs")) {
      const scan = stripCommentsAndStringsForStageScan(src);
      for (const re of NON_LITERAL_STAGE_PATTERNS) {
        re.lastIndex = 0;
        const m = re.exec(scan);
        assert.equal(
          m,
          null,
          `Non-literal stage load in ${rel}: ${m ? src.slice(m.index, m.index + 80) : ""}`,
        );
      }
    } else if (f.endsWith(".html")) {
      for (const sm of src.matchAll(/<script\b[^>]*>([\s\S]*?)<\/script>/g)) {
        const scan = stripCommentsAndStringsForStageScan(sm[1]);
        for (const re of NON_LITERAL_STAGE_PATTERNS) {
          re.lastIndex = 0;
          const m = re.exec(scan);
          assert.equal(
            m,
            null,
            `Non-literal stage load in ${rel}: ${m ? sm[1].slice(m.index, m.index + 80) : ""}`,
          );
        }
      }
    }
  }

  // Worker invariants
  const workerSrc = fs.readFileSync(path.join(MODEL_DIR, "worker.js"), "utf8");
  assert.match(workerSrc, /from\s+"\.\.\/\.\.\/lib\/webai\.js"/);
  assert.match(
    workerSrc,
    /pipeline\(\s*"fill-mask",\s*"Xenova\/distilbert-base-cased"/,
  );
  assert.match(workerSrc, /device:\s*"wasm"/);
  assert.match(workerSrc, /dtype:\s*"q8"/);
  assert.match(workerSrc, /let opQueue = Promise\.resolve\(\)/);
  assert.match(workerSrc, /let loadEpoch = 0/);
  assert.match(workerSrc, /let disposeEpoch = 0/);
  assert.match(workerSrc, /const reqDisposeEpoch = disposeEpoch;[\s\S]*?enqueueOp/);
  assert.match(workerSrc, /disposeEpoch \+= 1;/);
  assert.match(workerSrc, /await ensureLoaded\([\s\S]*?const myLoadEpoch = loadEpoch;/);
  assert.match(workerSrc, /dispose\?\.\(\)/);
  assert.match(workerSrc, /if \(err\?\.cancelledByEpoch \|\| err\?\.isDisposed\) return;/);

  // Client invariants
  const clientSrc = fs.readFileSync(path.join(MODEL_DIR, "distilbert-cased-client.js"), "utf8");
  assert.match(
    clientSrc,
    /new URL\(\s*"\.\.\/distilbert-base-uncased-finetuned-sst-2-english\/worker\.js",\s*import\.meta\.url,?\s*\)/,
  );
  assert.match(clientSrc, /err\.isDisposed = true/);

  const routes = [
    {
      rel: "models/distilbert-base-cased/index.html",
      canonical: "https://webai.show/models/distilbert-base-cased/",
    },
    {
      rel: "models/distilbert-base-cased/basics/index.html",
      canonical: "https://webai.show/models/distilbert-base-cased/basics/",
    },
    {
      rel: "models/distilbert-base-cased/practical/index.html",
      canonical: "https://webai.show/models/distilbert-base-cased/practical/",
    },
    {
      rel: "models/distilbert-base-cased/wild/index.html",
      canonical: "https://webai.show/models/distilbert-base-cased/wild/",
    },
    {
      rel: "models/distilbert-base-cased/multi-model/index.html",
      canonical: "https://webai.show/models/distilbert-base-cased/multi-model/",
    },
  ];

  for (const { rel, canonical } of routes) {
    const html = fs.readFileSync(path.join(ROOT, rel), "utf8");
    const canonEsc = canonical.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    assert.match(
      html,
      new RegExp(`<link\\s+rel="canonical"\\s+href="${canonEsc}"`),
      `${rel} missing canonical URL`,
    );
    assert.match(html, /<main[\s>]/, `${rel} missing <main>`);
    assert.match(html, /class="ladder-nav"/, `${rel} missing .ladder-nav`);
    assert.match(html, /<nav class="crumbs"/, `${rel} missing <nav class="crumbs">`);
    assert.match(html, /createModelLoader\(/, `${rel} missing createModelLoader`);
    assert.match(
      html,
      /modelId:\s*"Xenova\/distilbert-base-cased"/,
      `${rel} missing literal ONNX modelId`,
    );
    assert.match(html, /Apache-2\.0/, `${rel} must disclose Apache-2.0 license`);
    assert.match(
      html,
      /distilbert\/distilbert-base-cased/,
      `${rel} must link/cite upstream distilbert repo`,
    );
    assert.match(html, /details class="show-code"/, `${rel} missing Show the code`);
    assert.match(html, /pagehide/, `${rel} missing pagehide cleanup`);
    assert.match(html, /isDisposed/, `${rel} must suppress err.isDisposed`);
    assert.match(html, /function clearInputError\(\)/, `${rel} missing clearInputError()`);
    assert.match(
      html,
      /\.classList\.contains\("err"\)/,
      `${rel} must clear active .status.err on input edit`,
    );
  }

  // Overview drag/drop + paste + readingFile + onDispose checks
  const ovHtml = fs.readFileSync(path.join(MODEL_DIR, "index.html"), "utf8");
  assert.match(ovHtml, /e\.preventDefault\(\)/);
  assert.doesNotMatch(ovHtml, /\.stopPropagation\s*\(/);
  assert.match(ovHtml, /if \(e\.defaultPrevented \|\| busy\) return;/);
  assert.match(ovHtml, /isEditableTarget/);
  assert.match(ovHtml, /let readingFile = false;/);
  assert.match(ovHtml, /readingFile = false;\s*syncControls\(\);\s*if \(modelReady\)/);
  assert.match(ovHtml, /if \(!hasInputError && !readingFile\) void runCloze\(\);/);
  assert.match(ovHtml, /if \(!dropzone\.contains\(e\.relatedTarget\)\)/);
  assert.match(ovHtml, /window\.addEventListener\("drop", clearDragHover, true\)/);
  assert.match(ovHtml, /window\.addEventListener\("dragend", clearDragHover, true\)/);
  assert.match(
    ovHtml,
    /dispose:\s*async\s*\(\)\s*=>\s*\{[\s\S]*?hasInputError = false;[\s\S]*?onDispose:\s*\(\)\s*=>\s*\{[\s\S]*?hasInputError = false;[\s\S]*?setStatus\(""\);/,
  );

  // Basics independent busy flags + post-yield seq guards
  const baHtml = fs.readFileSync(path.join(MODEL_DIR, "basics", "index.html"), "utf8");
  assert.match(baHtml, /let caseBusy = false;/);
  assert.match(baHtml, /let fertBusy = false;/);
  assert.match(baHtml, /let splitBusy = false;/);
  assert.match(baHtml, /await yieldToMain\(\);\s*if \(seq !== caseSeq\) return;/);
  assert.match(baHtml, /await yieldToMain\(\);\s*if \(seq !== fertSeq\) return;/);
  assert.match(baHtml, /casedInput\.addEventListener\("input", clearInputError\);/);
  assert.match(baHtml, /lowerInput\.addEventListener\("input", clearInputError\);/);
  assert.match(baHtml, /wholeInput\.addEventListener\("input", clearInputError\);/);
  assert.match(baHtml, /splitInput\.addEventListener\("input", clearInputError\);/);

  // Practical cancel + multiple files + uploadSeq + renderSeq + readingFile checks
  const prHtml = fs.readFileSync(path.join(MODEL_DIR, "practical", "index.html"), "utf8");
  assert.match(prHtml, /id="bulkFile"[\s\S]*?multiple/);
  assert.match(prHtml, /let uploadSeq = 0;/);
  assert.match(prHtml, /let renderSeq = 0;/);
  assert.match(prHtml, /let readingFile = false;/);
  assert.match(prHtml, /cancelBtn/);
  assert.match(prHtml, /csvColSelect/);
  assert.match(
    prHtml,
    /csvColSelect\.addEventListener\("change",\s*\(\)\s*=>\s*\{[\s\S]*?clearInputError\(\);/,
  );
  assert.match(prHtml, /window\.addEventListener\("drop", clearBatchDragHover, true\)/);
  assert.match(prHtml, /window\.addEventListener\("dragend", clearBatchDragHover, true\)/);
  assert.match(
    prHtml,
    /dispose:\s*async\s*\(\)\s*=>\s*\{[\s\S]*?hasUploadError = false;[\s\S]*?onDispose:\s*\(\)\s*=>\s*\{[\s\S]*?hasUploadError = false;[\s\S]*?setStatus\(""\);/,
  );
  assert.match(prHtml, /if \(!hasUploadError && !readingFile\) void runSequentialBatch\(\);/);

  // Wild mid-suite Cancel + post-yield seq guard + Bias log-odds checks
  const wiHtml = fs.readFileSync(path.join(MODEL_DIR, "wild", "index.html"), "utf8");
  assert.match(wiHtml, /id="cancelSuiteBtn"/);
  assert.match(wiHtml, /cancelSuiteBtn\.disabled\s*=\s*!suiteBusy;/);
  assert.match(wiHtml, /exportWildBtn\.disabled\s*=\s*!wildSnapshot\s*\|\|\s*suiteBusy;/);
  assert.match(wiHtml, /computeBiasLogOdds\(/);
  assert.match(wiHtml, /await yieldToMain\(\);\s*if \(seq !== suiteSeq\) return;/);
  assert.match(wiHtml, /biasInputA\.addEventListener\("input", clearInputError\);/);
  assert.match(wiHtml, /biasInputB\.addEventListener\("input", clearInputError\);/);
  assert.match(wiHtml, /pertPreview\.addEventListener\("input", clearInputError\);/);
  assert.match(
    wiHtml,
    /cancelSuiteBtn\.addEventListener\("click",\s*\(\)\s*=>\s*\{[\s\S]*?suiteSeq \+= 1;[\s\S]*?suiteBusy = false;[\s\S]*?wildSnapshot = null;[\s\S]*?resetSuiteDisplay\(\);[\s\S]*?setStatus\([^,]+,\s*false\);/,
  );

  // Multi-model pack + group: false + label + Stage 2 literal modelId + s1ReleasedAt + getSnapshot
  const mmHtml = fs.readFileSync(path.join(MODEL_DIR, "multi-model", "index.html"), "utf8");
  assert.match(mmHtml, /<div data-model-pack><\/div>/);
  assert.equal((mmHtml.match(/group:\s*false/g) || []).length, 2);
  assert.equal((mmHtml.match(/label:\s*"Stage [12]\s*·/g) || []).length, 2);
  assert.match(
    mmHtml,
    /modelId:\s*"Xenova\/distilbert-base-uncased-finetuned-sst-2-english"/,
  );
  assert.match(mmHtml, /createModelPack\(/);
  assert.match(mmHtml, /analyzeSentimentShiftAudit\(/);
  assert.match(mmHtml, /let s1ReleasedAt = -Infinity;/);
  assert.match(mmHtml, /let s2ReleasedAt = -Infinity;/);
  assert.match(mmHtml, /getSnapshot\?\.\(\)/);
  assert.equal(
    (
      mmHtml.match(
        /siblingSnap\?\.isReleased\s*\|\|\s*siblingSnap\?\.state\s*===\s*"released"\s*\|\|\s*siblingSnap\?\.operation\s*===\s*"releasing"\s*\|\|\s*siblingSnap\?\.operation\s*===\s*"clearing"/g,
      ) || []
    ).length,
    2,
  );
  assert.match(mmHtml, /pendingStage2Run/);

  // Exact Show the code data-lines boundaries
  let totalShowCode = 0;
  for (const { rel } of routes) {
    const routePath = path.join(ROOT, rel);
    const html = fs.readFileSync(routePath, "utf8");
    const dir = path.dirname(routePath);
    for (
      const m of html.matchAll(
        /<details\s+class="show-code"\s+data-src="([^"]+)"\s+data-lines="(\d+)-(\d+)"/g,
      )
    ) {
      totalShowCode += 1;
      const srcPath = path.resolve(dir, m[1]);
      const startLine = Number(m[2]);
      const endLine = Number(m[3]);
      assert.ok(fs.existsSync(srcPath), `${rel}: missing show-code target ${m[1]}`);
      const lines = fs.readFileSync(srcPath, "utf8").split("\n");
      assert.ok(
        startLine >= 1 && endLine <= lines.length && startLine < endLine,
        `${rel}: bad range ${startLine}-${endLine}`,
      );
      const first = lines[startLine - 1];
      const last = lines[endLine - 1];
      assert.match(
        first,
        /^(?:export\s+)?(?:async\s+)?(?:function|class|const)\s+/,
        `${rel} ${m[1]}:${startLine} must start on declaration`,
      );
      assert.equal(last, "}", `${rel} ${m[1]}:${endLine} must end on "}"`);
      const sliceSrc = lines.slice(startLine - 1, endLine).join("\n");
      const openBraces = (sliceSrc.match(/\{/g) || []).length;
      const closeBraces = (sliceSrc.match(/\}/g) || []).length;
      assert.equal(
        openBraces,
        closeBraces,
        `${rel} ${m[1]}:${startLine}-${endLine} must have balanced {} braces`,
      );
    }
  }
  assert.equal(totalShowCode, 10, "Expected 10 Show the code disclosures across all 5 routes");

  // Schema validation for conformance.json & _questions.json
  const suite = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(suite), [], "conformance.json must pass validateSuite()");
  assert.deepEqual(suite.identity, {
    hfId: "distilbert/distilbert-base-cased",
    task: "fill-mask",
    backend: "wasm",
  });

  const critique = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "_questions.json"), "utf8"));
  assert.deepEqual(validateCritique(critique), [], "_questions.json must pass validateCritique()");
  for (const g of critique.followUpGoals) {
    assert.ok(
      ["additive-demo", "targeted-fix"].includes(g.kind),
      `Invalid followUpGoal kind: ${g.kind}`,
    );
  }
});
