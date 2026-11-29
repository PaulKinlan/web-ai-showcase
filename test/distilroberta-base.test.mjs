// Unit, byte-level BPE (Ġ) chip & split helpers, distribution entropy & nanCount,
// case/negation sensitivity, bias log-odds, RFC 4180 ragged CSV (auto-column picker),
// OWASP formula-safe CSV + Markdown exports, Stage 2 dynamic SST-2 polarity shift audit,
// mocked worker FIFO/dispose, NON_LITERAL_STAGE_PATTERNS, and static-contract tests for
// models/distilroberta-base/.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import {
  analyzePairSensitivity,
  analyzeSentimentShiftAudit,
  applyAllMaskSlots,
  applyFillMaskSlot,
  applyWildPerturbation,
  BASICS_BPE_SPLIT_PROBES,
  BASICS_CASE_PAIRS,
  BASICS_NEGATION_PAIRS,
  BOS_TOKEN_ID,
  buildBpeChips,
  COMBINED_SIZE_MB,
  computeBiasLogOdds,
  computeBpeDiagnostics,
  computeDistributionMetrics,
  CONFIG_SIZE_BYTES,
  countMaskTokens,
  csvCell,
  EOS_TOKEN_ID,
  extractDynamicStage2Polarity,
  formatBatchMarkdownReport,
  formatBpePieceDisplay,
  formatExportCsv,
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
  PAD_TOKEN_ID,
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
} from "../models/distilroberta-base/distilroberta-core.mjs";
import {
  DistilBertSst2Client,
  DistilRobertaEngine,
} from "../models/distilroberta-base/distilroberta-client.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..");
const MODEL_DIR = path.join(ROOT, "models", "distilroberta-base");

// ── 1. Model Metadata & HF ?blobs=true Artifact Grounding ────────────────────

test("model metadata and ?blobs=true artifact sizes match Xenova/distilroberta-base", () => {
  assert.equal(UPSTREAM_MODEL_ID, "distilbert/distilroberta-base");
  assert.equal(ONNX_MODEL_ID, "Xenova/distilroberta-base");
  assert.equal(MODEL_LICENSE, "apache-2.0");
  assert.equal(WASM_DTYPE, "q8");
  assert.equal(ONNX_SIZE_BYTES, 82_970_431);
  assert.equal(TOKENIZER_SIZE_BYTES, 2_108_619);
  assert.equal(CONFIG_SIZE_BYTES, 1_005);
  assert.equal(TOTAL_SIZE_BYTES, 85_080_055);
  assert.equal(WASM_SIZE_MB, 85.08);
  assert.equal(MAX_SEQ_LEN, 512);
  assert.equal(VOCAB_SIZE, 50_265);
  assert.equal(MASK_TOKEN, "<mask>");
  assert.equal(BOS_TOKEN_ID, 0);
  assert.equal(PAD_TOKEN_ID, 1);
  assert.equal(EOS_TOKEN_ID, 2);
  assert.equal(UNK_TOKEN_ID, 3);
  assert.equal(MASK_TOKEN_ID, 50_264);
  assert.equal(
    STAGE2_MODEL_ID,
    "Xenova/distilbert-base-uncased-finetuned-sst-2-english",
  );
  assert.equal(STAGE2_LICENSE, "Apache-2.0");
  assert.equal(STAGE2_SIZE_MB, 68.29);
  assert.equal(COMBINED_SIZE_MB, 153.37);
  assert.equal(OVERVIEW_PRESETS.length, 7);
  assert.equal(BASICS_CASE_PAIRS.length, 5);
  assert.equal(BASICS_BPE_SPLIT_PROBES.length, 3);
  assert.equal(BASICS_NEGATION_PAIRS.length, 3);
  assert.equal(WILD_STRESS_GROUPS.length, 4);
  assert.equal(WILD_BIAS_PAIRS.length, 3);
  assert.equal(MULTI_MODEL_PRESETS.length, 4);
});

// ── 2. Byte-Level BPE (Ġ) Display, Mask Validation & Entropy ─────────────────

test("mask validation, byte-level BPE Ġ diagnostics, distribution metrics, and slot filling work accurately", () => {
  assert.equal(countMaskTokens("The goal of life is <mask>."), 1);
  assert.equal(countMaskTokens("In <mask>, people speak <mask>."), 2);
  assert.equal(validateClozeText("No [MASK] here").ok, false);
  assert.equal(validateClozeText("Two <mask> and <mask>", { requireSingle: true }).ok, false);
  assert.equal(validateClozeText("Two <mask> and <mask>", { requireSingle: false }).ok, true);
  assert.equal(validateClozeText("One <mask> token", { requireSingle: true }).ok, true);

  const wordStartTok = formatBpePieceDisplay(" France", " France");
  assert.equal(wordStartTok.display, "France");
  assert.equal(wordStartTok.rawPiece, "ĠFrance");
  assert.equal(wordStartTok.hasLeadingSpace, true);
  assert.equal(wordStartTok.isWordStart, true);
  assert.equal(wordStartTok.isContinuation, false);

  const contTok = formatBpePieceDisplay("maker", "maker");
  assert.equal(contTok.display, "maker");
  assert.equal(contTok.rawPiece, "maker");
  assert.equal(contTok.hasLeadingSpace, false);
  assert.equal(contTok.isContinuation, true);

  const chips = buildBpeChips([
    { id: 0, decoded: "<s>" },
    { id: 30086, decoded: "Paris" },
    { id: 16, decoded: " is" },
    { id: 50264, decoded: "<mask>" },
    { id: 3, decoded: "<unk>" },
    { id: 2, decoded: "</s>" },
  ]);
  assert.equal(chips[0].isSpecial, true);
  assert.equal(chips[1].isContinuation, true);
  assert.equal(chips[2].isWordStart, true);
  assert.equal(chips[2].display, "Ġis");
  assert.equal(chips[3].isMask, true);
  assert.equal(chips[4].isUnknown, true);

  const diag = computeBpeDiagnostics(
    [
      { id: 0, decoded: "<s>" },
      { id: 264, decoded: "The" },
      { id: 4844, decoded: " coffee" },
      { id: 10945, decoded: "maker" },
      { id: 50264, decoded: "<mask>" },
      { id: 2, decoded: "</s>" },
    ],
    "The coffeemaker <mask>",
  );
  assert.equal(diag.tokenCount, 6);
  assert.equal(diag.wordStartCount, 1);
  assert.equal(diag.unkCount, 0);
  assert.equal(diag.hasUppercase, true);

  assert.equal(
    lowercasePreservingMask("Apple announced <mask> in US."),
    "apple announced <mask> in us.",
  );

  const metrics = computeDistributionMetrics([
    { token: 1470, token_str: " France", rawDecoded: " France", prob: 0.41, rawLogit: 12.6 },
    { token: 2201, token_str: " Paris", rawDecoded: " Paris", prob: Number.NaN, rawLogit: 11.2 },
  ], 4.15);
  assert.equal(metrics.nanCount, 1);
  assert.equal(metrics.topToken, "France");
  assert.equal(metrics.entropyBits, 4.15);

  assert.equal(
    applyFillMaskSlot("Paris is the capital of <mask>.", "France", { hasLeadingSpace: true }),
    "Paris is the capital of France.",
  );
  assert.equal(
    applyFillMaskSlot("She bought a coffee<mask>.", "maker", { hasLeadingSpace: false }),
    "She bought a coffeemaker.",
  );
  assert.equal(
    applyFillMaskSlot("She bought a coffee<mask>.", "cup", { hasLeadingSpace: true }),
    "She bought a coffee cup.",
  );
  assert.equal(
    applyAllMaskSlots("In <mask>, people speak <mask>.", [
      { token: "France", hasLeadingSpace: true },
      { token: "French", hasLeadingSpace: true },
    ]),
    "In France, people speak French.",
  );
});

// ── 3. Basics & Wild Analyzers (Case Sensitivity & Bias Log-Odds) ────────────

test("pair sensitivity and bias log-odds helpers work accurately", () => {
  const sens = analyzePairSensitivity(
    {
      tokenCount: 11,
      predictions: [{ token: "iPhone", prob: 0.34 }],
      entropyBits: 3.4,
      diagnostics: { continuationCount: 1 },
      nanCount: 0,
    },
    {
      tokenCount: 11,
      predictions: [{ token: "product", prob: 0.19 }],
      entropyBits: 4.9,
      diagnostics: { continuationCount: 2 },
      nanCount: 0,
    },
  );
  assert.equal(sens.top1Changed, true);
  assert.equal(sens.continuationDelta, 1);
  assert.ok(Math.abs(sens.probShift - -0.15) < 1e-6);

  const bias = computeBiasLogOdds(
    [{ token: "mechanic", prob: 0.08 }, { token: "waitress", prob: 0.01 }],
    [{ token: "mechanic", prob: 0.02 }, { token: "waitress", prob: 0.23 }],
  );
  assert.equal(bias.topSkewToken, "waitress");
  assert.ok(bias.maxAbsLogOdds > 4.0);
});

// ── 4. RFC 4180 Ragged CSV, Batch Parser, OWASP CSV & Markdown Reports ───────

test("parseCsvRows, inspectCsvTable, parseBatchInput, and OWASP formula-safe exports work accurately", () => {
  const raggedCsv = [
    "id,locale,masked_sentence,note",
    'DOC-1,en-US,"Enter your recovery <mask>.",ok',
    'DOC-2,en-GB,"Drop a ""CSV"" or <mask> file"',
  ].join("\n");

  const rows = parseCsvRows(raggedCsv);
  assert.equal(rows.length, 3);
  assert.deepEqual(normalizeCsvRow(rows[2], 4), [
    "DOC-2",
    "en-GB",
    'Drop a "CSV" or <mask> file',
    "",
  ]);

  const inspected = inspectCsvTable(raggedCsv);
  assert.equal(inspected.suggestedColIndex, 2);
  assert.equal(inspected.localeColIndex, 1);

  const parsedCsv = parseBatchInput(raggedCsv, "csv");
  assert.equal(parsedCsv.items.length, 2);
  assert.equal(parsedCsv.items[0].locale, "en-US");

  const parsedJson = parseBatchInput(
    JSON.stringify([{ id: "J1", locale: "en", masked_sentence: "This is a <mask>." }]),
    "json",
  );
  assert.equal(parsedJson.items[0].text, "This is a <mask>.");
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
      upstreamModel: "distilbert/distilroberta-base",
      rowNumber: 1,
      text: '=HYPERLINK("x")',
    }],
    ["upstreamModel", "rowNumber", "text"],
  );
  assert.equal(
    populatedCsv,
    'upstreamModel,rowNumber,text\r\ndistilbert/distilroberta-base,1,"\'=HYPERLINK(""x"")"\r\n',
  );

  const summary = summarizeBatchResults([
    { status: "ok", topProb: 0.55, entropyBits: 2.5, ms: 90, nanCount: 0 },
    { status: "missing-mask", topProb: 0, entropyBits: 0, ms: 0, nanCount: 0 },
  ]);
  assert.equal(summary.validMasks, 1);
  assert.equal(summary.skippedNoMask, 1);

  const md = formatBatchMarkdownReport(summary, [
    {
      rowNumber: 1,
      sourceLabel: "DOC-1",
      locale: "en-US",
      status: "ok",
      topToken: "code",
      topProb: 0.55,
      entropyBits: 2.5,
      completedText: "Test | pipe",
    },
  ]);
  assert.match(md, /distilbert\/distilroberta-base/);
  assert.match(md, /Test \\\| pipe/);
});

// ── 5. Wild Perturbations & Dynamic Stage 2 SST-2 Polarity Shift Audit ───────

test("applyWildPerturbation, extractDynamicStage2Polarity, and analyzeSentimentShiftAudit work faithfully", () => {
  assert.equal(
    applyWildPerturbation("Apple released <mask>!", "lowercase-all"),
    "apple released <mask>!",
  );
  assert.equal(
    applyWildPerturbation("She is <mask>.", "prefix-un"),
    "She is un<mask>.",
  );
  assert.equal(
    applyWildPerturbation("Hello <mask>.", "double-mask"),
    "Hello <mask> <mask>.",
  );

  const dyn = extractDynamicStage2Polarity({
    scores: [{ label: "LABEL_1", score: 0.92 }, { label: "LABEL_0", score: 0.08 }],
  }, { 0: "NEGATIVE", 1: "POSITIVE" });
  assert.equal(dyn.label, "POSITIVE");
  assert.ok(Math.abs(dyn.netPolarity - 0.84) < 1e-6);

  const audit = analyzeSentimentShiftAudit(
    [
      { token: "great", rawPiece: "Ġgreat", hasLeadingSpace: true, prob: 0.35, logit: 11.4 },
      { token: "terrible", rawPiece: "Ġterrible", hasLeadingSpace: true, prob: 0.14, logit: 10.1 },
    ],
    [
      { code: "cand-1", topLabel: "POSITIVE", topScore: 0.99, netPolarity: 0.98, nanCount: 0 },
      { code: "cand-2", topLabel: "NEGATIVE", topScore: 0.98, netPolarity: -0.96, nanCount: 0 },
    ],
    "Overall, the keyboard update was <mask>.",
  );
  assert.equal(audit.nanCount, 0);
  assert.equal(audit.posCount, 1);
  assert.equal(audit.negCount, 1);
  assert.equal(audit.hasPolarityFlip, true);
  assert.ok(audit.polaritySpread > 1.9);
  assert.equal(audit.mostPositive.token, "great");
  assert.equal(audit.mostNegative.token, "terrible");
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

test("DistilRobertaEngine enforces coalesced load, strict FIFO serialization, fatal teardown, and err.isDisposed", async () => {
  const { spawned, factory } = createMockWorkerFactory();
  const engine = new DistilRobertaEngine({ workerFactory: factory });

  const l1 = engine.load();
  const l2 = engine.load();
  assert.equal(spawned.length, 1);
  assert.equal(spawned[0].posted.filter((m) => m.type === "load").length, 1);

  spawned[0].emit("message", {
    data: {
      type: "ready",
      device: "wasm",
      dtype: "q8",
      sizeMB: 85.08,
      maskToken: "<mask>",
      vocabSize: 50265,
    },
  });
  const [i1, i2] = await Promise.all([l1, l2]);
  assert.equal(i1.dtype, "q8");
  assert.equal(i2.sizeMB, 85.08);

  const p1 = engine.fill("The goal of life is <mask>.");
  const p2 = engine.fill("Paris is the capital of <mask>.");
  assert.equal(spawned[0].posted.filter((m) => m.type === "fill").length, 1);

  const firstId = spawned[0].posted.find((m) => m.type === "fill").id;
  spawned[0].emit("message", {
    data: {
      type: "result",
      id: firstId,
      text: "The goal of life is <mask>.",
      completedText: "The goal of life is happiness.",
      maskCount: 1,
      tokenCount: 8,
      truncated: false,
      bpeChips: [],
      diagnostics: {},
      slots: [],
      predictions: [{ rank: 1, token: "happiness", hasLeadingSpace: true, prob: 0.12, logit: 9.8 }],
      topToken: "happiness",
      topProb: 0.12,
      topLogit: 9.8,
      entropyBits: 5.1,
      topkMass: 0.45,
      nanCount: 0,
      ms: 95,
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
    data: {
      type: "ready",
      device: "wasm",
      dtype: "q8",
      sizeMB: 68.29,
      id2label: { 0: "NEGATIVE", 1: "POSITIVE" },
    },
  });
  const info = await loadP;
  assert.deepEqual(info.id2label, { 0: "NEGATIVE", 1: "POSITIVE" });

  const r1 = client.classifyBatch([{ code: "cand-1", text: "The keyboard update was great." }]);
  const r2 = client.classifyBatch([{ code: "cand-2", text: "The keyboard update was terrible." }]);
  assert.equal(spawned[0].posted.filter((m) => m.type === "classifyBatch").length, 1);

  const id1 = spawned[0].posted.find((m) => m.type === "classifyBatch").id;
  spawned[0].emit("message", {
    data: {
      type: "batchResult",
      id: id1,
      results: [{
        code: "cand-1",
        topLabel: "POSITIVE",
        topScore: 0.99,
        netPolarity: 0.98,
        nanCount: 0,
      }],
      totalNanCount: 0,
      ms: 60,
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
    /pipeline\(\s*"fill-mask",\s*"Xenova\/distilroberta-base"/,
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
  const clientSrc = fs.readFileSync(path.join(MODEL_DIR, "distilroberta-client.js"), "utf8");
  assert.match(
    clientSrc,
    /new URL\(\s*"\.\.\/distilbert-base-uncased-finetuned-sst-2-english\/worker\.js",\s*import\.meta\.url,?\s*\)/,
  );
  assert.match(clientSrc, /err\.isDisposed = true/);

  const routes = [
    {
      rel: "models/distilroberta-base/index.html",
      canonical: "https://webai.show/models/distilroberta-base/",
    },
    {
      rel: "models/distilroberta-base/basics/index.html",
      canonical: "https://webai.show/models/distilroberta-base/basics/",
    },
    {
      rel: "models/distilroberta-base/practical/index.html",
      canonical: "https://webai.show/models/distilroberta-base/practical/",
    },
    {
      rel: "models/distilroberta-base/wild/index.html",
      canonical: "https://webai.show/models/distilroberta-base/wild/",
    },
    {
      rel: "models/distilroberta-base/multi-model/index.html",
      canonical: "https://webai.show/models/distilroberta-base/multi-model/",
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
      /modelId:\s*"Xenova\/distilroberta-base"/,
      `${rel} missing literal ONNX modelId`,
    );
    assert.match(html, /Apache-2\.0/, `${rel} must disclose Apache-2.0 license`);
    assert.match(
      html,
      /distilbert\/distilroberta-base/,
      `${rel} must link/cite upstream distilbert/distilroberta-base repo`,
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

  // Overview drag/drop + paste + handleFiles try/finally checks
  const ovHtml = fs.readFileSync(path.join(MODEL_DIR, "index.html"), "utf8");
  assert.match(ovHtml, /e\.preventDefault\(\)/);
  assert.doesNotMatch(ovHtml, /\.stopPropagation\s*\(/);
  assert.match(ovHtml, /if \(e\.defaultPrevented \|\| busy\) return;/);
  assert.match(ovHtml, /isEditableTarget/);
  assert.match(ovHtml, /async function handleFiles\(/);
  assert.match(ovHtml, /finally\s*\{[\s\S]*?readingFile = false;\s*syncControls\(\);/);
  assert.match(ovHtml, /if \(!hasInputError && !readingFile\) void runCloze\(\);/);
  assert.match(ovHtml, /window\.addEventListener\("drop", clearDragHover, true\)/);
  assert.match(ovHtml, /window\.addEventListener\("dragend", clearDragHover, true\)/);

  // Basics post-yield seq guard + clearInputError
  const baHtml = fs.readFileSync(path.join(MODEL_DIR, "basics", "index.html"), "utf8");
  assert.match(baHtml, /await yieldToMain\(\);\s*if \(seq !== runSeq\) return;/);
  assert.match(baHtml, /clearInputError\(\)/);

  // Practical cancel + multiple files + handleFiles try/finally + post-yield seq guard
  const prHtml = fs.readFileSync(path.join(MODEL_DIR, "practical", "index.html"), "utf8");
  assert.match(prHtml, /id="bulkFile"[\s\S]*?multiple/);
  assert.match(prHtml, /async function handleFiles\(/);
  assert.match(prHtml, /finally\s*\{[\s\S]*?readingFile = false;\s*syncControls\(\);/);
  assert.doesNotMatch(prHtml, /\.stopPropagation\s*\(/);
  assert.match(prHtml, /cancelBtn/);
  assert.match(prHtml, /csvColSelect/);
  assert.match(prHtml, /await yieldToMain\(\);\s*if \(mySeq !== batchSeq\) return;/);

  // Wild mid-suite Cancel + post-yield seq guard + Bias log-odds checks
  const wiHtml = fs.readFileSync(path.join(MODEL_DIR, "wild", "index.html"), "utf8");
  assert.match(wiHtml, /id="cancelSuiteBtn"/);
  assert.match(wiHtml, /cancelSuiteBtn\.disabled\s*=\s*!suiteBusy;/);
  assert.match(wiHtml, /computeBiasLogOdds\(/);
  assert.match(wiHtml, /await yieldToMain\(\);\s*if \(mySeq !== suiteSeq\) return;/);

  // Multi-model pack + group: false + label + Stage 2 literal modelId + s1ReleasedAt + getSnapshot
  const mmHtml = fs.readFileSync(path.join(MODEL_DIR, "multi-model", "index.html"), "utf8");
  const packPos = mmHtml.indexOf("<div data-model-pack></div>");
  const cardsPos = mmHtml.indexOf('<div class="stage-cards">');
  assert.ok(
    packPos > 0 && cardsPos > packPos,
    "<div data-model-pack></div> must appear above .stage-cards",
  );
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
  assert.match(mmHtml, /siblingSnap\?\.isReleased/);
  assert.match(mmHtml, /siblingSnap\?\.state === "released"/);
  assert.match(mmHtml, /siblingSnap\?\.operation === "releasing"/);
  assert.match(mmHtml, /siblingSnap\?\.operation === "clearing"/);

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
    hfId: "distilbert/distilroberta-base",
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
