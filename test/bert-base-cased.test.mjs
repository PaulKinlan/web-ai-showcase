// Unit, WordPiece ## continuation & cased token diagnostics, casing fertility, distribution entropy &
// nanCount, bias log-odds, RFC 4180 ragged CSV (auto-column picker), OWASP formula-safe CSV + Markdown
// exports, Stage 2 DistilBERT-NER entity slot verification, mocked worker FIFO/dispose,
// NON_LITERAL_STAGE_PATTERNS, and static-contract tests for models/bert-base-cased/.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import {
  analyzeCaseSensitivity,
  analyzeCasingFertility,
  analyzeNerEntityAudit,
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
  inspectCsvTable,
  lowercasePreservingMask,
  MASK_TOKEN,
  MASK_TOKEN_ID,
  MAX_SEQ_LEN,
  MODEL_LICENSE,
  MULTI_MODEL_PRESETS,
  normalizeCsvRow,
  ONNX_MODEL_ID,
  ONNX_SIZE_BYTES,
  OVERVIEW_PRESETS,
  parseBatchInput,
  parseCsvRows,
  STAGE2_LICENSE,
  STAGE2_MODEL_ID,
  STAGE2_SIZE_MB,
  summarizeBatchResults,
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
} from "../models/bert-base-cased/bert-cased-core.mjs";
import {
  BertCasedEngine,
  DistilBertNerClient,
} from "../models/bert-base-cased/bert-cased-client.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..");
const MODEL_DIR = path.join(ROOT, "models", "bert-base-cased");

// ── 1. Model Metadata & HF ?blobs=true Artifact Grounding ────────────────────

test("model metadata and ?blobs=true artifact sizes match Xenova/bert-base-cased", () => {
  assert.equal(UPSTREAM_MODEL_ID, "google-bert/bert-base-cased");
  assert.equal(ONNX_MODEL_ID, "Xenova/bert-base-cased");
  assert.equal(MODEL_LICENSE, "apache-2.0");
  assert.equal(WASM_DTYPE, "q8");
  assert.equal(ONNX_SIZE_BYTES, 109_670_507);
  assert.equal(TOKENIZER_SIZE_BYTES, 668_923);
  assert.equal(CONFIG_SIZE_BYTES, 954);
  assert.equal(TOTAL_SIZE_BYTES, 110_340_384);
  assert.equal(WASM_SIZE_MB, 110.34);
  assert.equal(MAX_SEQ_LEN, 512);
  assert.equal(VOCAB_SIZE, 28_996);
  assert.equal(DO_LOWER_CASE, false);
  assert.equal(MASK_TOKEN, "[MASK]");
  assert.equal(MASK_TOKEN_ID, 103);
  assert.equal(UNK_TOKEN_ID, 100);
  assert.equal(STAGE2_MODEL_ID, "onnx-community/distilbert-NER-ONNX");
  assert.equal(STAGE2_LICENSE, "Apache-2.0");
  assert.equal(STAGE2_SIZE_MB, 65.77);
  assert.equal(COMBINED_SIZE_MB, 176.11);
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

  assert.equal(
    lowercasePreservingMask("Apple unveiled [MASK] in Cupertino."),
    "apple unveiled [MASK] in cupertino.",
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
    applyFillMaskSlot("Tim Cook unveiled hardware for [MASK] in Cupertino.", "Apple"),
    "Tim Cook unveiled hardware for Apple in Cupertino.",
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
    "Tim Cook unveiled hardware for [MASK] in Cupertino.",
    "Apple",
  );
  assert.equal(spanned.text, "Tim Cook unveiled hardware for Apple in Cupertino.");
  assert.equal(spanned.text.slice(spanned.slotStart, spanned.slotEnd), "Apple");
});

// ── 3. Basics & Wild Analyzers (Case Sensitivity, Fertility, Bias Log-Odds) ─

test("case sensitivity, casing fertility, and bias log-odds helpers work accurately", () => {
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
      ms: 110,
      nanCount: 0,
      entropyBits: 2.5,
      diagnostics: { fertility: 1.2, continuationRatio: 0.1, unkCount: 0 },
    },
    {
      ms: 160,
      nanCount: 0,
      entropyBits: 4.1,
      diagnostics: { fertility: 2.8, continuationRatio: 0.5, unkCount: 0 },
    },
  ]);
  assert.equal(fert.count, 2);
  assert.ok(Math.abs(fert.meanFertility - 2.0) < 1e-6);
  assert.ok(Math.abs(fert.minFertility - 1.2) < 1e-6);
  assert.ok(Math.abs(fert.maxFertility - 2.8) < 1e-6);
  assert.equal(fert.totalMs, 270);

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
      upstreamModel: "google-bert/bert-base-cased",
      rowNumber: 1,
      text: '=HYPERLINK("x")',
    }],
    ["upstreamModel", "rowNumber", "text"],
  );
  assert.equal(
    populatedCsv,
    'upstreamModel,rowNumber,text\r\ngoogle-bert/bert-base-cased,1,"\'=HYPERLINK(""x"")"\r\n',
  );

  const summary = summarizeBatchResults([
    { status: "ok", topProb: 0.72, entropyBits: 1.9, ms: 120, nanCount: 0 },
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
  assert.match(md, /google-bert\/bert-base-cased/);
  assert.match(md, /Test \\\| pipe/);
});

// ── 5. Wild Perturbations & Stage 2 Cased NER Entity Verification ────────────

test("applyWildPerturbation and analyzeNerEntityAudit match slot NER spans faithfully", () => {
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

  const masked = "Tim Cook unveiled hardware for [MASK] in Cupertino.";
  const audit = analyzeNerEntityAudit(
    [
      { token: "Apple", rawPiece: "Apple", prob: 0.74, logit: 15.1 },
      { token: "everyone", rawPiece: "everyone", prob: 0.04, logit: 9.8 },
    ],
    [
      {
        id: "cand-1",
        nanCount: 0,
        allSpans: [
          { type: "PER", text: "Tim Cook", start: 0, end: 8, score: 0.99 },
          { type: "ORG", text: "Apple", start: 31, end: 36, score: 0.98 },
          { type: "LOC", text: "Cupertino", start: 40, end: 49, score: 0.99 },
        ],
      },
      {
        id: "cand-2",
        nanCount: 0,
        allSpans: [
          { type: "PER", text: "Tim Cook", start: 0, end: 8, score: 0.99 },
          { type: "LOC", text: "Cupertino", start: 43, end: 52, score: 0.99 },
        ],
      },
    ],
    masked,
  );
  assert.equal(audit.nanCount, 0);
  assert.equal(audit.anchorType, "ORG");
  assert.equal(audit.orgCount, 1);
  assert.equal(audit.noneCount, 1);
  assert.equal(audit.entityHitCount, 1);
  assert.equal(audit.divergenceCount, 1);
  assert.equal(audit.rows[0].entityType, "ORG");
  assert.equal(audit.rows[1].entityType, "O");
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

test("BertCasedEngine enforces coalesced load, strict FIFO serialization, fatal teardown, and err.isDisposed", async () => {
  const { spawned, factory } = createMockWorkerFactory();
  const engine = new BertCasedEngine({ workerFactory: factory });

  const l1 = engine.load();
  const l2 = engine.load();
  assert.equal(spawned.length, 1);
  assert.equal(spawned[0].posted.filter((m) => m.type === "load").length, 1);

  spawned[0].emit("message", {
    data: {
      type: "ready",
      device: "wasm",
      dtype: "q8",
      sizeMB: 110.34,
      maskToken: "[MASK]",
      vocabSize: 28996,
    },
  });
  const [i1, i2] = await Promise.all([l1, l2]);
  assert.equal(i1.dtype, "q8");
  assert.equal(i2.sizeMB, 110.34);

  const p1 = engine.fill("Tim Cook unveiled hardware for [MASK] in Cupertino.");
  const p2 = engine.fill("The Eiffel Tower is in [MASK].");
  assert.equal(spawned[0].posted.filter((m) => m.type === "fill").length, 1);

  const firstId = spawned[0].posted.find((m) => m.type === "fill").id;
  spawned[0].emit("message", {
    data: {
      type: "result",
      id: firstId,
      text: "Tim Cook unveiled hardware for [MASK] in Cupertino.",
      completedText: "Tim Cook unveiled hardware for Apple in Cupertino.",
      maskCount: 1,
      tokenCount: 12,
      truncated: false,
      wordPieceChips: [],
      diagnostics: {},
      slots: [],
      predictions: [{ rank: 1, token: "Apple", prob: 0.74, logit: 15.1 }],
      topToken: "Apple",
      topProb: 0.74,
      topLogit: 15.1,
      entropyBits: 1.9,
      topkMass: 0.91,
      nanCount: 0,
      ms: 140,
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

test("DistilBertNerClient enforces strict FIFO serialization and err.isDisposed on dispose()", async () => {
  const { spawned, factory } = createMockWorkerFactory();
  const client = new DistilBertNerClient({ workerFactory: factory });

  const loadP = client.load();
  spawned[0].emit("message", {
    data: { type: "ready", device: "wasm", dtype: "q8", sizeMB: 65.77 },
  });
  await loadP;

  const r1 = client.extractBatch([{
    id: "cand-1",
    title: "Apple",
    text: "Tim Cook works at Apple.",
  }]);
  const r2 = client.extractBatch([{
    id: "cand-2",
    title: "Google",
    text: "Tim Cook works at Google.",
  }]);
  assert.equal(spawned[0].posted.filter((m) => m.type === "extractBatch").length, 1);

  const id1 = spawned[0].posted.find((m) => m.type === "extractBatch").id;
  spawned[0].emit("message", {
    data: {
      type: "batchResult",
      id: id1,
      results: [{
        id: "cand-1",
        text: "Tim Cook works at Apple.",
        allSpans: [{ type: "ORG", text: "Apple", start: 18, end: 23, score: 0.98 }],
        nanCount: 0,
      }],
      totalNanCount: 0,
      ms: 75,
    },
  });
  await r1;
  assert.equal(spawned[0].posted.filter((m) => m.type === "extractBatch").length, 2);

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
    /pipeline\(\s*"fill-mask",\s*"Xenova\/bert-base-cased"/,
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
  const clientSrc = fs.readFileSync(path.join(MODEL_DIR, "bert-cased-client.js"), "utf8");
  assert.match(
    clientSrc,
    /new URL\(\s*"\.\.\/distilbert-ner\/worker\.js",\s*import\.meta\.url,?\s*\)/,
  );
  assert.match(clientSrc, /err\.isDisposed = true/);

  const routes = [
    {
      rel: "models/bert-base-cased/index.html",
      canonical: "https://webai.show/models/bert-base-cased/",
    },
    {
      rel: "models/bert-base-cased/basics/index.html",
      canonical: "https://webai.show/models/bert-base-cased/basics/",
    },
    {
      rel: "models/bert-base-cased/practical/index.html",
      canonical: "https://webai.show/models/bert-base-cased/practical/",
    },
    {
      rel: "models/bert-base-cased/wild/index.html",
      canonical: "https://webai.show/models/bert-base-cased/wild/",
    },
    {
      rel: "models/bert-base-cased/multi-model/index.html",
      canonical: "https://webai.show/models/bert-base-cased/multi-model/",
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
      /modelId:\s*"Xenova\/bert-base-cased"/,
      `${rel} missing literal ONNX modelId`,
    );
    assert.match(html, /Apache-2\.0/, `${rel} must disclose Apache-2.0 license`);
    assert.match(
      html,
      /google-bert\/bert-base-cased/,
      `${rel} must link/cite upstream google-bert repo`,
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
    /modelId:\s*"onnx-community\/distilbert-NER-ONNX"/,
  );
  assert.match(mmHtml, /createModelPack\(/);
  assert.match(mmHtml, /analyzeNerEntityAudit\(/);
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
    }
  }
  assert.equal(totalShowCode, 10, "Expected 10 Show the code disclosures across all 5 routes");

  // Schema validation for conformance.json & _questions.json
  const suite = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(suite), [], "conformance.json must pass validateSuite()");
  assert.deepEqual(suite.identity, {
    hfId: "google-bert/bert-base-cased",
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
