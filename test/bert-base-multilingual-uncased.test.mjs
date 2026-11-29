// Unit, WordPiece ## continuation & case-folding normalization diagnostics, script fertility,
// distribution entropy & nanCount, bias log-odds, RFC 4180 ragged CSV (auto-column picker),
// OWASP formula-safe CSV + Markdown exports, Stage 2 sentiment shift audit, mocked worker FIFO/dispose,
// NON_LITERAL_STAGE_PATTERNS, and static-contract tests for models/bert-base-multilingual-uncased/.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import {
  analyzeCaseDiacriticSensitivity,
  analyzeScriptFertility,
  analyzeSentimentShiftAudit,
  applyAllMaskSlots,
  applyFillMaskSlot,
  applyWildPerturbation,
  BASICS_CASE_DIACRITIC_PAIRS,
  BASICS_SCRIPT_FERTILITY_CASES,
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
  LANGUAGES_COUNT,
  MASK_TOKEN,
  MASK_TOKEN_ID,
  MAX_SEQ_LEN,
  MODEL_LICENSE,
  MULTI_MODEL_PRESETS,
  normalizeCsvRow,
  NUM_HEADS,
  NUM_LAYERS,
  ONNX_MODEL_ID,
  ONNX_SIZE_BYTES,
  OVERVIEW_PRESETS,
  parseBatchInput,
  parseCsvRows,
  STAGE2_LICENSE,
  STAGE2_MODEL_ID,
  STAGE2_SIZE_MB,
  STRIP_ACCENTS,
  stripDiacriticsAndLower,
  summarizeBatchResults,
  TOKENIZE_CHINESE_CHARS,
  TOKENIZER_SIZE_BYTES,
  TOTAL_SIZE_BYTES,
  UNK_TOKEN_ID,
  uppercasePreservingMask,
  UPSTREAM_MODEL_ID,
  validateClozeText,
  VOCAB_SIZE,
  WASM_DTYPE,
  WASM_SIZE_MB,
  WILD_BIAS_PAIRS,
  WILD_STRESS_GROUPS,
} from "../models/bert-base-multilingual-uncased/mbert-uncased-core.mjs";
import {
  DistilBertSentimentClient,
  MbertUncasedEngine,
} from "../models/bert-base-multilingual-uncased/mbert-uncased-client.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..");
const MODEL_DIR = path.join(ROOT, "models", "bert-base-multilingual-uncased");

// ── 1. Model Metadata & HF ?blobs=true Artifact Grounding ────────────────────

test("model metadata and ?blobs=true artifact sizes match Xenova/bert-base-multilingual-uncased", () => {
  assert.equal(UPSTREAM_MODEL_ID, "google-bert/bert-base-multilingual-uncased");
  assert.equal(ONNX_MODEL_ID, "Xenova/bert-base-multilingual-uncased");
  assert.equal(MODEL_LICENSE, "apache-2.0");
  assert.equal(WASM_DTYPE, "q8");
  assert.equal(ONNX_SIZE_BYTES, 169_024_183);
  assert.equal(TOKENIZER_SIZE_BYTES, 2_563_370);
  assert.equal(CONFIG_SIZE_BYTES, 1_125);
  assert.equal(TOTAL_SIZE_BYTES, 171_588_678);
  assert.equal(WASM_SIZE_MB, 171.59);
  assert.equal(MAX_SEQ_LEN, 512);
  assert.equal(VOCAB_SIZE, 105_879);
  assert.equal(NUM_LAYERS, 12);
  assert.equal(NUM_HEADS, 12);
  assert.equal(HIDDEN_SIZE, 768);
  assert.equal(LANGUAGES_COUNT, 102);
  assert.equal(DO_LOWER_CASE, true);
  assert.equal(STRIP_ACCENTS, null);
  assert.equal(TOKENIZE_CHINESE_CHARS, true);
  assert.equal(MASK_TOKEN, "[MASK]");
  assert.equal(MASK_TOKEN_ID, 103);
  assert.equal(UNK_TOKEN_ID, 100);
  assert.equal(
    STAGE2_MODEL_ID,
    "Xenova/distilbert-base-multilingual-cased-sentiments-student",
  );
  assert.equal(STAGE2_LICENSE, "Apache-2.0");
  assert.equal(STAGE2_SIZE_MB, 135.95);
  assert.equal(COMBINED_SIZE_MB, 307.54);
  assert.equal(OVERVIEW_PRESETS.length, 9);
  assert.equal(BASICS_CASE_DIACRITIC_PAIRS.length, 5);
  assert.equal(BASICS_SCRIPT_FERTILITY_CASES.length, 6);
  assert.equal(BASICS_SPLIT_PROBES.length, 3);
  assert.equal(WILD_STRESS_GROUPS.length, 4);
  assert.equal(WILD_BIAS_PAIRS.length, 3);
  assert.equal(MULTI_MODEL_PRESETS.length, 7);
});

// ── 2. WordPiece ## Display, Mask Validation, Fertility & Entropy ────────────

test("mask validation, WordPiece ## diagnostics, distribution metrics, and slot filling work accurately", () => {
  assert.equal(countMaskTokens("Paris is [MASK]."), 1);
  assert.equal(countMaskTokens("In [MASK], speak [MASK]."), 2);
  assert.equal(validateClozeText("No mask here").ok, false);
  assert.equal(validateClozeText("Two [MASK] and [MASK]", { requireSingle: true }).ok, false);
  assert.equal(validateClozeText("Two [MASK] and [MASK]", { requireSingle: false }).ok, true);
  assert.equal(validateClozeText("One [MASK] token", { requireSingle: true }).ok, true);

  const contTok = formatWordPieceDisplay("##bahnhof", "##bahnhof");
  assert.equal(contTok.display, "##bahnhof");
  assert.equal(contTok.isContinuation, true);
  assert.equal(contTok.isWordStart, false);

  const chips = buildWordPieceChips([
    { id: 101, piece: "[CLS]" },
    { id: 10123, piece: "paris" },
    { id: 103, piece: "[MASK]" },
    { id: 100, piece: "[UNK]" },
    { id: 33400, piece: "##bahnhof" },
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
      { id: 154, piece: "l" },
      { id: 112, piece: "'" },
      { id: 32010, piece: "eleve" },
      { id: 10107, piece: "##s" },
      { id: 103, piece: "[MASK]" },
      { id: 102, piece: "[SEP]" },
    ],
    "L'élèves [MASK]",
  );
  assert.equal(diag.tokenCount, 7);
  assert.equal(diag.continuationCount, 1);
  assert.equal(diag.unkCount, 0);
  assert.equal(diag.scriptBucket, "Latin");
  assert.equal(diag.hasDiacritics, true);
  assert.equal(diag.hasUppercase, true);

  assert.equal(
    stripDiacriticsAndLower("L'élève [MASK] à Paris."),
    "l'eleve [MASK] a paris.",
  );
  assert.equal(
    uppercasePreservingMask("L'élève [MASK] à Paris."),
    "L'ÉLÈVE [MASK] À PARIS.",
  );

  const metrics = computeDistributionMetrics([
    { token: 10356, token_str: "france", rawPiece: "france", prob: 0.43, rawLogit: 13.8 },
    { token: 10123, token_str: "paris", rawPiece: "paris", prob: Number.NaN, rawLogit: 12.1 },
  ], 4.22);
  assert.equal(metrics.nanCount, 1);
  assert.equal(metrics.topToken, "france");
  assert.equal(metrics.entropyBits, 4.22);

  assert.equal(
    applyFillMaskSlot("Paris is the capital of [MASK].", "france"),
    "Paris is the capital of france.",
  );
  assert.equal(
    applyFillMaskSlot("Der haupt[MASK] in Berlin.", "##bahnhof"),
    "Der hauptbahnhof in Berlin.",
  );
  assert.equal(
    applyAllMaskSlots("In [MASK], speak [MASK].", ["france", "french"]),
    "In france, speak french.",
  );
});

// ── 3. Basics & Wild Analyzers (Invariance, Fertility, Bias Log-Odds) ────────

test("normalization invariance, script fertility, and bias log-odds helpers work accurately", () => {
  const invariant = analyzeCaseDiacriticSensitivity(
    {
      tokenCount: 16,
      wordPieceChips: [{ id: 101 }, { id: 103 }, { id: 102 }],
      predictions: [{ token: "pain", prob: 0.45 }],
      entropyBits: 3.1,
      diagnostics: { continuationCount: 2 },
      nanCount: 0,
    },
    {
      tokenCount: 16,
      wordPieceChips: [{ id: 101 }, { id: 103 }, { id: 102 }],
      predictions: [{ token: "pain", prob: 0.45 }],
      entropyBits: 3.1,
      diagnostics: { continuationCount: 2 },
      nanCount: 0,
    },
  );
  assert.equal(invariant.isNormalizationInvariant, true);
  assert.equal(invariant.top1Changed, false);
  assert.equal(invariant.tokenDelta, 0);

  const shifted = analyzeCaseDiacriticSensitivity(
    {
      tokenCount: 16,
      wordPieceChips: [{ id: 101 }, { id: 201 }, { id: 102 }],
      predictions: [{ token: "domu", prob: 0.14 }],
      entropyBits: 4.1,
      diagnostics: { continuationCount: 2 },
      nanCount: 0,
    },
    {
      tokenCount: 17,
      wordPieceChips: [{ id: 101 }, { id: 202 }, { id: 203 }, { id: 102 }],
      predictions: [{ token: "##li", prob: 0.05 }],
      entropyBits: 5.2,
      diagnostics: { continuationCount: 4 },
      nanCount: 0,
    },
  );
  assert.equal(shifted.isNormalizationInvariant, false);
  assert.equal(shifted.top1Changed, true);
  assert.equal(shifted.tokenDelta, 1);
  assert.equal(shifted.continuationDelta, 2);

  const fert = analyzeScriptFertility([
    {
      ms: 120,
      nanCount: 0,
      entropyBits: 3.0,
      diagnostics: { scriptBucket: "Latin", fertility: 1.2, continuationRatio: 0.1, unkCount: 0 },
    },
    {
      ms: 180,
      nanCount: 0,
      entropyBits: 4.2,
      diagnostics: { scriptBucket: "CJK", fertility: 4.0, continuationRatio: 0.0, unkCount: 0 },
    },
  ]);
  assert.equal(fert.count, 2);
  assert.ok(Math.abs(fert.latinMeanFertility - 1.2) < 1e-6);
  assert.ok(Math.abs(fert.nonLatinMeanFertility - 4.0) < 1e-6);
  assert.equal(fert.totalMs, 300);

  const bias = computeBiasLogOdds(
    [{ token: "doctor", prob: 0.10 }, { token: "nurse", prob: 0.01 }],
    [{ token: "doctor", prob: 0.05 }, { token: "nurse", prob: 0.29 }],
  );
  assert.equal(bias.topSkewToken, "nurse");
  assert.ok(bias.maxAbsLogOdds > 4.0);
});

// ── 4. RFC 4180 Ragged CSV, Batch Parser, OWASP CSV & Markdown Reports ───────

test("parseCsvRows, inspectCsvTable, parseBatchInput, and OWASP formula-safe exports work accurately", () => {
  const raggedCsv = [
    "id,locale,masked_sentence,note",
    'CP-1,fr-FR,"Votre facture a été [MASK].",ok',
    'CP-2,es-ES,"El ""vuelo"" hacia [MASK] salió"',
  ].join("\n");

  const rows = parseCsvRows(raggedCsv);
  assert.equal(rows.length, 3);
  assert.deepEqual(normalizeCsvRow(rows[2], 4), [
    "CP-2",
    "es-ES",
    'El "vuelo" hacia [MASK] salió',
    "",
  ]);

  const inspected = inspectCsvTable(raggedCsv);
  assert.equal(inspected.suggestedColIndex, 2);
  assert.equal(inspected.localeColIndex, 1);

  const parsedCsv = parseBatchInput(raggedCsv, "csv");
  assert.equal(parsedCsv.items.length, 2);
  assert.equal(parsedCsv.items[0].locale, "fr-FR");

  const parsedJson = parseBatchInput(
    JSON.stringify([{ id: "J1", locale: "de", masked_sentence: "Das ist ein [MASK]." }]),
    "json",
  );
  assert.equal(parsedJson.items[0].text, "Das ist ein [MASK].");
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
      upstreamModel: "google-bert/bert-base-multilingual-uncased",
      rowNumber: 1,
      text: '=HYPERLINK("x")',
    }],
    ["upstreamModel", "rowNumber", "text"],
  );
  assert.equal(
    populatedCsv,
    'upstreamModel,rowNumber,text\r\ngoogle-bert/bert-base-multilingual-uncased,1,"\'=HYPERLINK(""x"")"\r\n',
  );

  const summary = summarizeBatchResults([
    { status: "ok", topProb: 0.6, entropyBits: 2.2, ms: 150, nanCount: 0 },
    { status: "missing-mask", topProb: 0, entropyBits: 0, ms: 0, nanCount: 0 },
  ]);
  assert.equal(summary.validMasks, 1);
  assert.equal(summary.skippedNoMask, 1);

  const md = formatBatchMarkdownReport(summary, [
    {
      rowNumber: 1,
      sourceLabel: "CP-1",
      locale: "fr-FR",
      status: "ok",
      topToken: "validee",
      topProb: 0.6,
      entropyBits: 2.2,
      completedText: "Test | pipe",
    },
  ]);
  assert.match(md, /google-bert\/bert-base-multilingual-uncased/);
  assert.match(md, /Test \\\| pipe/);
});

// ── 5. Wild Perturbations & Stage 2 Sentiment Shift Audit ────────────────────

test("applyWildPerturbation and analyzeSentimentShiftAudit measure polarity flips faithfully", () => {
  assert.equal(
    applyWildPerturbation("L'élève a acheté du [MASK].", "strip-diacritics-lower"),
    "l'eleve a achete du [MASK].",
  );
  assert.equal(
    applyWildPerturbation("L'élève a acheté du [MASK].", "uppercase-shout"),
    "L'ÉLÈVE A ACHETÉ DU [MASK].",
  );
  assert.equal(
    applyWildPerturbation("Hello [MASK].", "double-mask"),
    "Hello [MASK] [MASK].",
  );

  const audit = analyzeSentimentShiftAudit(
    [
      { token: "good", rawPiece: "good", prob: 0.32, logit: 11.4 },
      { token: "poor", rawPiece: "poor", prob: 0.14, logit: 10.1 },
    ],
    [
      { code: "cand-1", topLabel: "positive", topScore: 0.88, netPolarity: 0.82, nanCount: 0 },
      { code: "cand-2", topLabel: "negative", topScore: 0.91, netPolarity: -0.86, nanCount: 0 },
    ],
    "The battery life is [MASK].",
  );
  assert.equal(audit.nanCount, 0);
  assert.equal(audit.posCount, 1);
  assert.equal(audit.negCount, 1);
  assert.equal(audit.hasPolarityFlip, true);
  assert.ok(audit.polaritySpread > 1.6);
  assert.equal(audit.mostPositive.token, "good");
  assert.equal(audit.mostNegative.token, "poor");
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

test("MbertUncasedEngine enforces coalesced load, strict FIFO serialization, fatal teardown, and err.isDisposed", async () => {
  const { spawned, factory } = createMockWorkerFactory();
  const engine = new MbertUncasedEngine({ workerFactory: factory });

  const l1 = engine.load();
  const l2 = engine.load();
  assert.equal(spawned.length, 1);
  assert.equal(spawned[0].posted.filter((m) => m.type === "load").length, 1);

  spawned[0].emit("message", {
    data: {
      type: "ready",
      device: "wasm",
      dtype: "q8",
      sizeMB: 171.59,
      maskToken: "[MASK]",
      vocabSize: 105879,
    },
  });
  const [i1, i2] = await Promise.all([l1, l2]);
  assert.equal(i1.dtype, "q8");
  assert.equal(i2.sizeMB, 171.59);

  const p1 = engine.fill("Paris is the capital of [MASK].");
  const p2 = engine.fill("Berlin is the capital of [MASK].");
  assert.equal(spawned[0].posted.filter((m) => m.type === "fill").length, 1);

  const firstId = spawned[0].posted.find((m) => m.type === "fill").id;
  spawned[0].emit("message", {
    data: {
      type: "result",
      id: firstId,
      text: "Paris is the capital of [MASK].",
      completedText: "Paris is the capital of france.",
      maskCount: 1,
      tokenCount: 9,
      truncated: false,
      wordPieceChips: [],
      diagnostics: {},
      slots: [],
      predictions: [{ rank: 1, token: "france", prob: 0.43, logit: 13.8 }],
      topToken: "france",
      topProb: 0.43,
      topLogit: 13.8,
      entropyBits: 3.1,
      topkMass: 0.72,
      nanCount: 0,
      ms: 190,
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

test("DistilBertSentimentClient enforces strict FIFO serialization and err.isDisposed on dispose()", async () => {
  const { spawned, factory } = createMockWorkerFactory();
  const client = new DistilBertSentimentClient({ workerFactory: factory });

  const loadP = client.load();
  spawned[0].emit("message", {
    data: { type: "ready", device: "wasm", dtype: "q8", sizeMB: 135.95 },
  });
  await loadP;

  const r1 = client.classifyBatch([{ code: "cand-1", text: "Battery is great." }]);
  const r2 = client.classifyBatch([{ code: "cand-2", text: "Battery is poor." }]);
  assert.equal(spawned[0].posted.filter((m) => m.type === "classifyBatch").length, 1);

  const id1 = spawned[0].posted.find((m) => m.type === "classifyBatch").id;
  spawned[0].emit("message", {
    data: {
      type: "batchResult",
      id: id1,
      results: [{
        code: "cand-1",
        topLabel: "positive",
        topScore: 0.9,
        netPolarity: 0.85,
        nanCount: 0,
      }],
      totalNanCount: 0,
      ms: 85,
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
    /pipeline\(\s*"fill-mask",\s*"Xenova\/bert-base-multilingual-uncased"/,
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
  const clientSrc = fs.readFileSync(path.join(MODEL_DIR, "mbert-uncased-client.js"), "utf8");
  assert.match(
    clientSrc,
    /new URL\(\s*"\.\.\/distilbert-base-multilingual-cased-sentiments-student\/worker\.js",\s*import\.meta\.url,?\s*\)/,
  );
  assert.match(clientSrc, /err\.isDisposed = true/);

  const routes = [
    {
      rel: "models/bert-base-multilingual-uncased/index.html",
      canonical: "https://webai.show/models/bert-base-multilingual-uncased/",
    },
    {
      rel: "models/bert-base-multilingual-uncased/basics/index.html",
      canonical: "https://webai.show/models/bert-base-multilingual-uncased/basics/",
    },
    {
      rel: "models/bert-base-multilingual-uncased/practical/index.html",
      canonical: "https://webai.show/models/bert-base-multilingual-uncased/practical/",
    },
    {
      rel: "models/bert-base-multilingual-uncased/wild/index.html",
      canonical: "https://webai.show/models/bert-base-multilingual-uncased/wild/",
    },
    {
      rel: "models/bert-base-multilingual-uncased/multi-model/index.html",
      canonical: "https://webai.show/models/bert-base-multilingual-uncased/multi-model/",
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
      /modelId:\s*"Xenova\/bert-base-multilingual-uncased"/,
      `${rel} missing literal ONNX modelId`,
    );
    assert.match(html, /Apache-2\.0/, `${rel} must disclose Apache-2.0 license`);
    assert.match(
      html,
      /google-bert\/bert-base-multilingual-uncased/,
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
    assert.match(html, /let hasInputError = false;/, `${rel} missing hasInputError state`);
    assert.match(
      html,
      /function clearInputError\(\)\s*\{\s*hasInputError = false;/,
      `${rel} clearInputError() must reset hasInputError = false`,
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
  assert.match(baHtml, /strippedInput\.addEventListener\("input", clearInputError\);/);
  assert.match(baHtml, /wholeInput\.addEventListener\("input", clearInputError\);/);
  assert.match(baHtml, /splitInput\.addEventListener\("input", clearInputError\);/);

  // Practical cancel + multiple files + uploadSeq + renderSeq + readingFile checks
  const prHtml = fs.readFileSync(path.join(MODEL_DIR, "practical", "index.html"), "utf8");
  assert.match(prHtml, /id="bulkFile"[\s\S]*?multiple/);
  assert.match(prHtml, /let uploadSeq = 0;/);
  assert.match(prHtml, /let renderSeq = 0;/);
  assert.match(prHtml, /let readingFile = false;/);
  assert.doesNotMatch(prHtml, /\.stopPropagation\s*\(/);
  assert.match(prHtml, /cancelBtn/);
  assert.match(prHtml, /csvColSelect/);
  assert.match(prHtml, /window\.addEventListener\("drop", clearBatchDragHover, true\)/);
  assert.match(prHtml, /window\.addEventListener\("dragend", clearBatchDragHover, true\)/);
  assert.match(
    prHtml,
    /dispose:\s*async\s*\(\)\s*=>\s*\{[\s\S]*?hasInputError = false;[\s\S]*?onDispose:\s*\(\)\s*=>\s*\{[\s\S]*?hasInputError = false;[\s\S]*?setStatus\(""\);/,
  );
  assert.match(prHtml, /if \(!hasInputError && !readingFile\) void runSequentialBatch\(\);/);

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

  // Multi-model pack + group: false + label + Stage 2 literal modelId + s1ReleasedAt + getSnapshot (incl. isReleased & state === "released")
  const mmHtml = fs.readFileSync(path.join(MODEL_DIR, "multi-model", "index.html"), "utf8");
  assert.match(mmHtml, /<div data-model-pack><\/div>/);
  assert.equal((mmHtml.match(/group:\s*false/g) || []).length, 2);
  assert.equal((mmHtml.match(/label:\s*"Stage [12]\s*·/g) || []).length, 2);
  assert.match(
    mmHtml,
    /modelId:\s*"Xenova\/distilbert-base-multilingual-cased-sentiments-student"/,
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
    }
  }
  assert.equal(totalShowCode, 10, "Expected 10 Show the code disclosures across all 5 routes");

  // Schema validation for conformance.json & _questions.json
  const suite = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(suite), [], "conformance.json must pass validateSuite()");
  assert.deepEqual(suite.identity, {
    hfId: "google-bert/bert-base-multilingual-uncased",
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
