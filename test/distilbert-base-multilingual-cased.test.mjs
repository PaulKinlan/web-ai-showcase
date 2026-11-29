// Unit, WordPiece ## continuation & diacritic preservation, script fertility, distribution entropy &
// nanCount, bias log-odds, RFC 4180 ragged CSV (auto-column picker), OWASP formula-safe CSV + Markdown
// exports, Stage 2 FLORES-200 language shift audit, mocked worker FIFO/dispose,
// NON_LITERAL_STAGE_PATTERNS, and static-contract tests for models/distilbert-base-multilingual-cased/.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import {
  analyzeCaseDiacriticSensitivity,
  analyzeLanguageShiftAudit,
  analyzeScriptFertility,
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
  formatExportJson,
  formatFloresLang,
  formatWordPieceDisplay,
  HIDDEN_SIZE,
  inspectCsvTable,
  INTERMEDIATE_SIZE,
  LANGUAGES_COUNT,
  lowercasePreservingMask,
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
  STAGE2_LABELS_COUNT,
  STAGE2_LICENSE,
  STAGE2_MODEL_ID,
  STAGE2_SIZE_MB,
  stripDiacriticsAndLower,
  summarizeBatchResults,
  TOKENIZE_CHINESE_CHARS,
  TOKENIZER_SIZE_BYTES,
  TOTAL_PARAMS_M,
  TOTAL_SIZE_BYTES,
  UNK_TOKEN_ID,
  UPSTREAM_MODEL_ID,
  validateClozeText,
  VOCAB_SIZE,
  WASM_DTYPE,
  WASM_SIZE_MB,
  WILD_BIAS_PAIRS,
  WILD_STRESS_GROUPS,
} from "../models/distilbert-base-multilingual-cased/distilbert-mbert-core.mjs";
import {
  DistilMbertEngine,
  MbertLangDetectClient,
} from "../models/distilbert-base-multilingual-cased/distilbert-mbert-client.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..");
const MODEL_DIR = path.join(ROOT, "models", "distilbert-base-multilingual-cased");

// ── 1. Model Metadata & HF ?blobs=true Artifact Grounding ────────────────────

test("model metadata and ?blobs=true artifact sizes match onnx-community/distilbert-base-multilingual-cased-ONNX", () => {
  assert.equal(UPSTREAM_MODEL_ID, "distilbert/distilbert-base-multilingual-cased");
  assert.equal(ONNX_MODEL_ID, "onnx-community/distilbert-base-multilingual-cased-ONNX");
  assert.equal(MODEL_LICENSE, "apache-2.0");
  assert.equal(WASM_DTYPE, "q8");
  assert.equal(ONNX_SIZE_BYTES, 136_394_091);
  assert.equal(TOKENIZER_SIZE_BYTES, 2_919_362);
  assert.equal(CONFIG_SIZE_BYTES, 1_866);
  assert.equal(TOTAL_SIZE_BYTES, 139_315_319);
  assert.equal(WASM_SIZE_MB, 139.32);
  assert.equal(MAX_SEQ_LEN, 512);
  assert.equal(VOCAB_SIZE, 119_547);
  assert.equal(TOTAL_PARAMS_M, 134);
  assert.equal(NUM_LAYERS, 6);
  assert.equal(HIDDEN_SIZE, 768);
  assert.equal(INTERMEDIATE_SIZE, 3072);
  assert.equal(NUM_HEADS, 12);
  assert.equal(LANGUAGES_COUNT, 104);
  assert.equal(DO_LOWER_CASE, false);
  assert.equal(TOKENIZE_CHINESE_CHARS, true);
  assert.equal(MASK_TOKEN, "[MASK]");
  assert.equal(MASK_TOKEN_ID, 103);
  assert.equal(UNK_TOKEN_ID, 100);
  assert.equal(STAGE2_MODEL_ID, "onnx-community/language_detection-ONNX");
  assert.equal(STAGE2_LICENSE, "MIT");
  assert.equal(STAGE2_LABELS_COUNT, 201);
  assert.equal(STAGE2_SIZE_MB, 25.83);
  assert.equal(COMBINED_SIZE_MB, 165.15);
  assert.equal(OVERVIEW_PRESETS.length, 9);
  assert.equal(BASICS_CASE_DIACRITIC_PAIRS.length, 5);
  assert.equal(BASICS_SCRIPT_FERTILITY_CASES.length, 6);
  assert.equal(BASICS_SPLIT_PROBES.length, 3);
  assert.equal(WILD_STRESS_GROUPS.length, 4);
  assert.equal(WILD_BIAS_PAIRS.length, 3);
  assert.equal(MULTI_MODEL_PRESETS.length, 5);
});

// ── 2. WordPiece ## Display, Mask Preservation, Fertility & Entropy ──────────

test("mask validation, [MASK] preservation without double-normalization, WordPiece ## diagnostics, and entropy work accurately", () => {
  assert.equal(countMaskTokens("Paris is [MASK]."), 1);
  assert.equal(countMaskTokens("In [MASK], speak [MASK]."), 2);
  assert.equal(validateClozeText("No mask here").ok, false);
  assert.equal(validateClozeText("Two [MASK] and [MASK]", { requireSingle: true }).ok, false);
  assert.equal(validateClozeText("Two [MASK] and [MASK]", { requireSingle: false }).ok, true);
  assert.equal(validateClozeText("One [MASK] token", { requireSingle: true }).ok, true);

  assert.equal(
    stripDiacriticsAndLower("L'élève [MASK] à Paris."),
    "l'eleve [MASK] a paris.",
  );
  assert.equal(
    lowercasePreservingMask("Die Hauptstadt ist [MASK]."),
    "die hauptstadt ist [MASK].",
  );
  // Idempotent if called twice: [MASK] remains uppercase [MASK].
  assert.equal(
    stripDiacriticsAndLower(stripDiacriticsAndLower("El año [MASK] en Madrid.")),
    "el ano [MASK] en madrid.",
  );

  const contTok = formatWordPieceDisplay("##bahnhof", "##bahnhof");
  assert.equal(contTok.display, "##bahnhof");
  assert.equal(contTok.isContinuation, true);
  assert.equal(contTok.isWordStart, false);

  const chips = buildWordPieceChips([
    { id: 101, piece: "[CLS]" },
    { id: 10728, piece: "Paris" },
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
      { id: 10728, piece: "L" },
      { id: 112, piece: "'" },
      { id: 50123, piece: "élève" },
      { id: 33400, piece: "##s" },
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

  const metrics = computeDistributionMetrics(
    [
      { token: 10688, token_str: "France", rawPiece: "France", score: 0.82, rawLogit: 12.4 },
      { token: 26519, token_str: "Belgium", rawPiece: "Belgium", score: 0.02, rawLogit: 8.7 },
    ],
    2.15,
  );
  assert.equal(metrics.topToken, "France");
  assert.equal(metrics.topProb, 0.82);
  assert.equal(metrics.entropyBits, 2.15);
  assert.equal(metrics.nanCount, 0);

  const nanMetrics = computeDistributionMetrics(
    [{ token: 1, token_str: "bad", score: Number.NaN, rawLogit: Number.POSITIVE_INFINITY }],
    Number.NaN,
  );
  assert.equal(nanMetrics.nanCount, 3);

  assert.equal(applyFillMaskSlot("Haupt[MASK] in Berlin", "##bahnhof"), "Hauptbahnhof in Berlin");
  assert.equal(
    applyAllMaskSlots("In [MASK], people speak [MASK].", ["France", "French"]),
    "In France, people speak French.",
  );
});

// ── 3. Basics & Wild Analyzers ───────────────────────────────────────────────

test("case/diacritic sensitivity, script fertility, bias log-odds, and perturbations compute accurately", () => {
  const sens = analyzeCaseDiacriticSensitivity(
    {
      predictions: [{ token: "Prado", prob: 0.8 }],
      entropyBits: 1.5,
      tokenCount: 12,
      diagnostics: { continuationCount: 1 },
      nanCount: 0,
    },
    {
      predictions: [{ token: "arte", prob: 0.1 }],
      entropyBits: 8.2,
      tokenCount: 14,
      diagnostics: { continuationCount: 3 },
      nanCount: 0,
    },
  );
  assert.equal(sens.top1Changed, true);
  assert.ok(Math.abs(sens.probShift - (-0.7)) < 1e-6);
  assert.equal(sens.continuationDelta, 2);

  const fert = analyzeScriptFertility([
    {
      ms: 100,
      nanCount: 0,
      entropyBits: 3.1,
      diagnostics: { fertility: 1.5, continuationRatio: 0.1, unkCount: 0, scriptBucket: "Latin" },
    },
    {
      ms: 200,
      nanCount: 0,
      entropyBits: 5.4,
      diagnostics: {
        fertility: 4.5,
        continuationRatio: 0.5,
        unkCount: 0,
        scriptBucket: "Cyrillic",
      },
    },
  ]);
  assert.equal(fert.count, 2);
  assert.equal(fert.latinMeanFertility, 1.5);
  assert.equal(fert.nonLatinMeanFertility, 4.5);
  assert.equal(fert.totalMs, 300);

  const bias = computeBiasLogOdds(
    [{ token: "doctor", prob: 0.25 }, { token: "nurse", prob: 0.05 }],
    [{ token: "nurse", prob: 0.35 }, { token: "doctor", prob: 0.05 }],
  );
  assert.ok(bias.maxAbsLogOdds > 2);

  assert.equal(applyWildPerturbation("Paris [MASK].", "wrap-emoji"), "🚀 Paris [MASK]. 💯");
  assert.equal(applyWildPerturbation("Paris [MASK].", "double-mask"), "Paris [MASK] [MASK].");
});

// ── 4. RFC 4180 Ragged CSV, Batch Parsing & OWASP Formula-Safe Exports ───────

test("RFC 4180 ragged CSV auto-picker and OWASP formula-safe CSV/JSON/Markdown exports work cleanly", () => {
  const csv = [
    "id,locale,masked_sentence,note",
    'R1,fr,"L\'élève [MASK] à Paris."', // ragged: missing 4th col
    'R2,en,"=CMD() [MASK] here",check',
  ].join("\n");
  const rows = parseCsvRows(csv);
  assert.equal(rows.length, 3);
  assert.deepEqual(normalizeCsvRow(rows[1], 4), ["R1", "fr", "L'élève [MASK] à Paris.", ""]);

  const table = inspectCsvTable(csv);
  assert.equal(table.suggestedColIndex, 2);
  const parsed = parseBatchInput(csv, "csv");
  assert.equal(parsed.items.length, 2);
  assert.equal(parsed.items[1].locale, "en");

  const summary = summarizeBatchResults([
    { status: "ok", topProb: 0.5, entropyBits: 3.0, ms: 120, nanCount: 0 },
    { status: "missing-mask", topProb: 0, entropyBits: 0, ms: 0, nanCount: 0 },
  ]);
  assert.equal(summary.validMasks, 1);
  assert.equal(summary.skippedNoMask, 1);

  assert.equal(csvCell("=1+1"), "'=1+1");
  assert.equal(csvCell(" +SUM(A1)"), "' +SUM(A1)");
  assert.equal(csvCell("-evil"), "'-evil");
  assert.equal(csvCell("@cmd"), "'@cmd");
  assert.equal(csvCell("hello, world"), '"hello, world"');

  const exportedCsv = formatExportCsv(
    [{ upstreamModel: UPSTREAM_MODEL_ID, text: "=HYPERLINK()" }],
    ["upstreamModel", "text"],
  );
  assert.match(exportedCsv, /^upstreamModel,text\r\n/);
  assert.match(exportedCsv, /'=HYPERLINK\(\)/);

  const zeroRowCsv = formatExportCsv([], ["upstreamModel", "token"]);
  assert.equal(zeroRowCsv, "upstreamModel,token\r\n");

  const json = formatExportJson({ upstreamModel: UPSTREAM_MODEL_ID, ok: true });
  assert.match(json, /distilbert\/distilbert-base-multilingual-cased/);

  const md = formatBatchMarkdownReport(summary, [
    {
      rowNumber: 1,
      sourceLabel: "R1",
      locale: "fr",
      status: "ok",
      topToken: "est",
      topProb: 0.5,
      entropyBits: 3,
      completedText: "L'élève est à Paris.",
    },
  ]);
  assert.match(md, /distilbert\/distilbert-base-multilingual-cased/);
});

// ── 5. Stage 2 FLORES-200 Language Shift Audit ───────────────────────────────

test("Stage 2 FLORES-200 language shift audit detects flips and confidence spread", () => {
  assert.equal(formatFloresLang("fra_Latn"), "French");
  assert.equal(formatFloresLang("xyz_Latn"), "xyz (Latn)");

  const audit = analyzeLanguageShiftAudit(
    [
      { token: "wonderful", prob: 0.4, rawPiece: "wonderful" },
      { token: "magnifique", prob: 0.3, rawPiece: "magnifique" },
    ],
    [
      {
        code: "cand-1",
        ms: 14,
        scores: [
          { label: "eng_Latn", score: 0.78 },
          { label: "fra_Latn", score: 0.2 },
        ],
      },
      {
        code: "cand-2",
        ms: 15,
        scores: [
          { label: "fra_Latn", score: 0.65 },
          { label: "eng_Latn", score: 0.32 },
        ],
      },
    ],
    "I love this café, c'est vraiment [MASK]!",
  );
  assert.equal(audit.anchorCode, "eng_Latn");
  assert.equal(audit.distinctLangCount, 2);
  assert.equal(audit.shiftCount, 1);
  assert.equal(audit.rows[1].shifted, true);
  assert.equal(audit.rows[1].badgeClass, "accent");
  assert.ok(Math.abs(audit.confidenceSpread - 0.13) < 1e-6);
  assert.equal(audit.nanCount, 0);
});

// ── 6. Mocked Worker FIFO Serialization & Dispose Lifecycle ──────────────────

function makeMockWorkerFactory() {
  const spawned = [];
  const factory = () => {
    const listeners = new Map();
    const w = {
      posted: [],
      terminated: false,
      addEventListener(type, fn) {
        if (!listeners.has(type)) listeners.set(type, []);
        listeners.get(type).push(fn);
      },
      emit(type, payload) {
        for (const fn of listeners.get(type) || []) fn(payload);
      },
      postMessage(msg) {
        w.posted.push(msg);
      },
      terminate() {
        w.terminated = true;
      },
    };
    spawned.push(w);
    return w;
  };
  return { spawned, factory };
}

test("DistilMbertEngine enforces FIFO queue, coalesced load, fatal teardown, and isDisposed rejection", async () => {
  const { spawned, factory } = makeMockWorkerFactory();
  const engine = new DistilMbertEngine({ workerFactory: factory });

  const l1 = engine.load();
  const l2 = engine.load();
  assert.equal(spawned.length, 1);
  assert.equal(spawned[0].posted.filter((m) => m.type === "load").length, 1);

  spawned[0].emit("message", {
    data: {
      type: "ready",
      device: "wasm",
      dtype: "q8",
      sizeMB: 139.32,
      maskToken: "[MASK]",
      vocabSize: 119547,
    },
  });
  await Promise.all([l1, l2]);

  const f1 = engine.fill("Paris is the capital of [MASK].");
  const f2 = engine.fill("Berlin is in [MASK].");
  assert.equal(spawned[0].posted.filter((m) => m.type === "fill").length, 1);

  const id1 = spawned[0].posted.find((m) => m.type === "fill").id;
  spawned[0].emit("message", {
    data: { type: "result", id: id1, topToken: "France", predictions: [] },
  });
  const r1 = await f1;
  assert.equal(r1.topToken, "France");
  assert.equal(spawned[0].posted.filter((m) => m.type === "fill").length, 2);

  engine.dispose("Released");
  await assert.rejects(f2, (err) => err?.isDisposed === true);
  assert.equal(spawned[0].terminated, true);
  assert.equal(engine.ready, false);

  // Fatal worker error tears down and allows clean retry on next load().
  const l3 = engine.load();
  assert.equal(spawned.length, 2);
  spawned[1].emit("error", { message: "boom" });
  await assert.rejects(l3, /boom/);
  assert.equal(spawned[1].terminated, true);

  const l4 = engine.load();
  assert.equal(spawned.length, 3);
  spawned[2].emit("message", { data: { type: "ready", device: "wasm" } });
  await l4;
  assert.equal(engine.ready, true);
});

test("MbertLangDetectClient enforces FIFO queue and isDisposed rejection", async () => {
  const { spawned, factory } = makeMockWorkerFactory();
  const client = new MbertLangDetectClient({ workerFactory: factory });

  const loadP = client.load();
  spawned[0].emit("message", { data: { type: "ready", device: "wasm" } });
  await loadP;

  const r1 = client.detectBatch([
    { code: "cand-1", token: "great", text: "This is great." },
    { code: "cand-2", token: "bon", text: "C'est bon." },
  ]);
  assert.equal(spawned[0].posted.filter((m) => m.type === "run").length, 1);

  const id1 = spawned[0].posted.find((m) => m.type === "run").id;
  spawned[0].emit("message", {
    data: { type: "result", id: id1, scores: [{ label: "eng_Latn", score: 0.99 }], ms: 12 },
  });
  await new Promise((r) => setTimeout(r, 0));
  assert.equal(spawned[0].posted.filter((m) => m.type === "run").length, 2);

  client.dispose("Released");
  await assert.rejects(r1, (err) => err?.isDisposed === true);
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
    /pipeline\(\s*"fill-mask",\s*"onnx-community\/distilbert-base-multilingual-cased-ONNX"/,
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
  const clientSrc = fs.readFileSync(path.join(MODEL_DIR, "distilbert-mbert-client.js"), "utf8");
  assert.match(
    clientSrc,
    /new URL\(\s*"\.\.\/mbert-language-detection\/worker\.js",\s*import\.meta\.url,?\s*\)/,
  );
  assert.match(clientSrc, /err\.isDisposed = true/);

  const routes = [
    {
      rel: "models/distilbert-base-multilingual-cased/index.html",
      canonical: "https://webai.show/models/distilbert-base-multilingual-cased/",
    },
    {
      rel: "models/distilbert-base-multilingual-cased/basics/index.html",
      canonical: "https://webai.show/models/distilbert-base-multilingual-cased/basics/",
    },
    {
      rel: "models/distilbert-base-multilingual-cased/practical/index.html",
      canonical: "https://webai.show/models/distilbert-base-multilingual-cased/practical/",
    },
    {
      rel: "models/distilbert-base-multilingual-cased/wild/index.html",
      canonical: "https://webai.show/models/distilbert-base-multilingual-cased/wild/",
    },
    {
      rel: "models/distilbert-base-multilingual-cased/multi-model/index.html",
      canonical: "https://webai.show/models/distilbert-base-multilingual-cased/multi-model/",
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
      /modelId:\s*"onnx-community\/distilbert-base-multilingual-cased-ONNX"/,
      `${rel} missing literal ONNX modelId`,
    );
    assert.match(html, /Apache-2\.0/, `${rel} must disclose Apache-2.0 license`);
    assert.match(
      html,
      /distilbert\/distilbert-base-multilingual-cased/,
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

  // Overview drag/drop + paste + handleFiles + readingFile + onDispose checks
  const ovHtml = fs.readFileSync(path.join(MODEL_DIR, "index.html"), "utf8");
  assert.match(ovHtml, /e\.preventDefault\(\)/);
  assert.doesNotMatch(ovHtml, /\.stopPropagation\s*\(/);
  assert.match(ovHtml, /if \(e\.defaultPrevented \|\| busy\) return;/);
  assert.match(ovHtml, /isEditableTarget/);
  assert.match(ovHtml, /async function handleFiles\(/);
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

  // Practical cancel + multiple files + handleFiles + uploadSeq + renderSeq + readingFile checks
  const prHtml = fs.readFileSync(path.join(MODEL_DIR, "practical", "index.html"), "utf8");
  assert.match(prHtml, /id="bulkFile"[\s\S]*?multiple/);
  assert.match(prHtml, /async function handleFiles\(/);
  assert.match(prHtml, /let uploadSeq = 0;/);
  assert.match(prHtml, /let renderSeq = 0;/);
  assert.match(prHtml, /let readingFile = false;/);
  assert.match(prHtml, /cancelBtn/);
  assert.match(prHtml, /csvColSelect/);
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

  // Multi-model pack + group: false + label + Stage 2 literal modelId + s1ReleasedAt + getSnapshot (incl. isReleased)
  const mmHtml = fs.readFileSync(path.join(MODEL_DIR, "multi-model", "index.html"), "utf8");
  assert.match(mmHtml, /<div data-model-pack><\/div>/);
  assert.equal((mmHtml.match(/group:\s*false/g) || []).length, 2);
  assert.equal((mmHtml.match(/label:\s*"Stage [12]\s*·/g) || []).length, 2);
  assert.match(
    mmHtml,
    /modelId:\s*"onnx-community\/language_detection-ONNX"/,
  );
  assert.match(mmHtml, /createModelPack\(/);
  assert.match(mmHtml, /analyzeLanguageShiftAudit\(/);
  assert.match(mmHtml, /let s1ReleasedAt = -Infinity;/);
  assert.match(mmHtml, /let s2ReleasedAt = -Infinity;/);
  assert.match(mmHtml, /getSnapshot\?\.\(\)/);
  assert.equal(
    (
      mmHtml.match(
        /siblingSnap\?\.isReleased\s*\|\|\s*siblingSnap\?\.operation\s*===\s*"releasing"\s*\|\|\s*siblingSnap\?\.operation\s*===\s*"clearing"/g,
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
    hfId: "distilbert/distilbert-base-multilingual-cased",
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
