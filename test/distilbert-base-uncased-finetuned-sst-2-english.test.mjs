// Unit, binary SST-2 id2label schema, raw logit margin & temperature softmax calibration,
// WordPiece diagnostics, RFC 4180 ragged-safe CSV + JSON/TXT parsers, OWASP formula-safe CSV +
// Markdown digest export, Stage 2 NLI neutrality reconciliation, mocked worker FIFO/dispose,
// NON_LITERAL_STAGE_PATTERNS, and static-contract tests for
// models/distilbert-base-uncased-finetuned-sst-2-english/.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import {
  analyzeWordPieceTokens,
  BASICS_CALIBRATION_SCENARIOS,
  BASICS_TEMPERATURE_PRESETS,
  COMBINED_SIZE_MB,
  computeLogitStats,
  csvCell,
  DO_LOWER_CASE,
  formatBatchMarkdownDigest,
  formatExportCsv,
  formatSignedPts,
  ID2LABEL,
  inspectCsvTable,
  LABEL_ORDER,
  mapNliClassProbabilities,
  MAX_SEQ_LEN,
  MODEL_LICENSE,
  MULTI_MODEL_PRESETS,
  NLI_VERIFICATION_LABELS,
  normalizeCsvRow,
  normalizeScores,
  ONNX_MODEL_ID,
  OVERVIEW_PRESETS,
  PARAM_COUNT,
  parseBatchInput,
  parseCsvRows,
  reconcileBinaryWithNli,
  softmaxLogits,
  STAGE2_LICENSE,
  STAGE2_MODEL_ID,
  STAGE2_SIZE_BYTES,
  STAGE2_SIZE_MB,
  summarizeBatchTriage,
  summarizeCalibrationBatch,
  UPSTREAM_MODEL_ID,
  VOCAB_SIZE,
  WASM_DTYPE,
  WASM_SIZE_BYTES,
  WASM_SIZE_MB,
  WASM_TOTAL_BYTES,
  WASM_TOTAL_MB,
  WILD_PROBES,
} from "../models/distilbert-base-uncased-finetuned-sst-2-english/sst2-core.mjs";
import {
  DistilBertSst2Engine,
  ZeroShotNliClient,
} from "../models/distilbert-base-uncased-finetuned-sst-2-english/sst2-client.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..");
const MODEL_DIR = path.join(
  ROOT,
  "models",
  "distilbert-base-uncased-finetuned-sst-2-english",
);

// ── 1. Grounded Model Metadata & Exact config.json id2label ──────────────────

test("model metadata and {0: NEGATIVE, 1: POSITIVE} schema match HF config.json", () => {
  assert.equal(
    UPSTREAM_MODEL_ID,
    "distilbert/distilbert-base-uncased-finetuned-sst-2-english",
  );
  assert.equal(
    ONNX_MODEL_ID,
    "Xenova/distilbert-base-uncased-finetuned-sst-2-english",
  );
  assert.equal(MODEL_LICENSE, "apache-2.0");
  assert.equal(PARAM_COUNT, "67M");
  assert.equal(WASM_DTYPE, "q8");
  assert.equal(WASM_SIZE_BYTES, 67_581_197);
  assert.equal(WASM_SIZE_MB, 67.58);
  assert.equal(WASM_TOTAL_BYTES, 68_293_825);
  assert.equal(WASM_TOTAL_MB, 68.29);
  assert.equal(MAX_SEQ_LEN, 512);
  assert.equal(VOCAB_SIZE, 30_522);
  assert.equal(DO_LOWER_CASE, true);
  assert.equal(STAGE2_MODEL_ID, "Xenova/nli-deberta-v3-xsmall");
  assert.equal(STAGE2_LICENSE, "MIT");
  assert.equal(STAGE2_SIZE_BYTES, 87_246_587);
  assert.equal(STAGE2_SIZE_MB, 87.25);
  assert.equal(COMBINED_SIZE_MB, 154.83);
  assert.deepEqual(ID2LABEL, { 0: "NEGATIVE", 1: "POSITIVE" });
  assert.deepEqual(LABEL_ORDER, ["POSITIVE", "NEGATIVE"]);
  assert.equal(OVERVIEW_PRESETS.length, 6);
  assert.equal(BASICS_CALIBRATION_SCENARIOS.length, 2);
  assert.equal(BASICS_CALIBRATION_SCENARIOS[0].items.length, 6);
  assert.equal(BASICS_TEMPERATURE_PRESETS.length, 4);
  assert.ok(WILD_PROBES.length >= 6);
  assert.deepEqual(NLI_VERIFICATION_LABELS, [
    "neutral factual statement",
    "positive sentiment",
    "negative sentiment",
  ]);
  assert.equal(MULTI_MODEL_PRESETS.length, 5);
});

// ── 2. Binary Normalization, Raw Logits, Temperature Calibration & WordPiece ─

test("normalizeScores maps LABEL_0->NEGATIVE, LABEL_1->POSITIVE, computes logitMargin, and tracks nanCount", () => {
  const pos = normalizeScores(
    [
      { label: "POSITIVE", score: 0.9998 },
      { label: "NEGATIVE", score: 0.0002 },
    ],
    [-4.39, 4.73],
  );
  assert.equal(pos.nanCount, 0);
  assert.equal(pos.topLabel, "POSITIVE");
  assert.ok(Math.abs(pos.netPolarity - 0.9996) < 1e-6);
  assert.ok(Math.abs(pos.logitMargin - 9.12) < 1e-6);
  assert.equal(pos.lowMarginAmbiguous, false);

  const factual = normalizeScores(
    [
      { label: "POSITIVE", score: 0.6848 },
      { label: "NEGATIVE", score: 0.3152 },
    ],
    [-0.409, 0.367],
  );
  assert.equal(factual.topLabel, "POSITIVE");
  assert.ok(factual.entropyBits > 0.85);
  assert.ok(factual.logitMargin < 1.0);
  assert.equal(factual.lowMarginAmbiguous, true);

  const mapped = normalizeScores([
    { label: "LABEL_0", score: 0.9 },
    { label: "LABEL_1", score: Number.NaN },
  ]);
  assert.equal(mapped.nanCount, 1);
  assert.equal(mapped.topLabel, "NEGATIVE");
  assert.equal(mapped.byLabel.POSITIVE, 0);

  const stats = computeLogitStats([4.75, -3.76]);
  assert.equal(stats.nanCount, 0);
  assert.ok(Math.abs(stats.logitMargin - 8.51) < 1e-6);
  assert.ok(stats.signedLogitMargin < 0);

  const pHot = softmaxLogits([-0.4, 0.4], 2.0);
  const pCold = softmaxLogits([-0.4, 0.4], 0.5);
  assert.ok(pCold[1] > pHot[1], "Lower temperature sharpens top probability");
  assert.ok(Math.abs(pHot.reduce((a, b) => a + b, 0) - 1) < 1e-6);
});

test("analyzeWordPieceTokens and summarizeCalibrationBatch compute exact token & calibration stats", () => {
  const diag = analyzeWordPieceTokens(
    [
      { token: "[CLS]", isSpecial: true, isSubword: false, isUnknown: false },
      { token: "un", isSpecial: false, isSubword: false, isUnknown: false },
      { token: "##predict", isSpecial: false, isSubword: true, isUnknown: false },
      { token: "##able", isSpecial: false, isSubword: true, isUnknown: false },
      { token: "[SEP]", isSpecial: true, isSubword: false, isUnknown: false },
    ],
    5,
  );
  assert.equal(diag.tokenCount, 5);
  assert.equal(diag.specialCount, 2);
  assert.equal(diag.contentCount, 3);
  assert.equal(diag.subwordCount, 2);
  assert.equal(diag.unkCount, 0);
  assert.equal(diag.truncated, false);

  const cal = summarizeCalibrationBatch([
    {
      expectedTone: "Neutral",
      topScore: 0.68,
      logitMargin: 0.77,
      entropyBits: 0.9,
      lowMarginAmbiguous: true,
      nanCount: 0,
    },
    {
      expectedTone: "Positive",
      topScore: 0.99,
      logitMargin: 8.8,
      entropyBits: 0.08,
      lowMarginAmbiguous: false,
      nanCount: 0,
    },
  ]);
  assert.equal(cal.count, 2);
  assert.equal(cal.factualCount, 1);
  assert.equal(cal.ambiguousCount, 1);
  assert.ok(Math.abs(cal.factualMeanConfidence - 0.68) < 1e-6);
  assert.ok(Math.abs(cal.polarizedMeanConfidence - 0.99) < 1e-6);
});

// ── 3. Ragged CSV, OWASP Formula-Safe CSV & Markdown Digest ──────────────────

test("ragged CSV, batch parsers, OWASP formula-safe CSV, and Markdown digest work accurately", () => {
  const raggedCsv = [
    "ticket_id,channel,review,note",
    'T1,AppStore,"Fast sync, zero crashes!",US',
    'T2,Zendesk,"Export crashed ""twice"""', // ragged: missing 4th cell
  ].join("\n");

  const rows = parseCsvRows(raggedCsv);
  assert.equal(rows.length, 3);
  assert.deepEqual(normalizeCsvRow(rows[2], 4), ["T2", "Zendesk", 'Export crashed "twice"', ""]);

  const inspected = inspectCsvTable(raggedCsv);
  assert.equal(inspected.suggestedColIndex, 2);

  const parsedCsv = parseBatchInput(raggedCsv, "csv");
  assert.equal(parsedCsv.items.length, 2);
  assert.equal(parsedCsv.items[1].text, 'Export crashed "twice"');

  assert.throws(() => parseBatchInput("{bad-json", "json"), /Invalid JSON/);
  assert.throws(() => parseBatchInput("only_header", "csv"), /at least 1 data row/);

  assert.equal(csvCell("=SUM(A1:A2)"), "'=SUM(A1:A2)");
  assert.equal(csvCell("+12%"), "'+12%");
  assert.equal(csvCell("-45%"), "'-45%");
  assert.equal(csvCell("@cmd"), "'@cmd");
  assert.equal(csvCell(" \t=cmd"), "' \t=cmd");

  const emptyCsv = formatExportCsv([], ["rowNumber", "topLabel", "text"]);
  assert.equal(emptyCsv, "rowNumber,topLabel,text\r\n");

  const scoredRows = [
    {
      rowNumber: 1,
      sourceLabel: "T1",
      topLabel: "POSITIVE",
      POSITIVE: 0.998,
      NEGATIVE: 0.002,
      netPolarity: 0.996,
      logitMargin: 8.5,
      entropyBits: 0.02,
      lowMarginAmbiguous: false,
      nanCount: 0,
      text: "Great product!",
    },
    {
      rowNumber: 2,
      sourceLabel: "T2",
      topLabel: "NEGATIVE",
      POSITIVE: 0.01,
      NEGATIVE: 0.99,
      netPolarity: -0.98,
      logitMargin: 7.2,
      entropyBits: 0.08,
      lowMarginAmbiguous: false,
      nanCount: 0,
      text: "Crashed twice.",
    },
  ];
  const summary = summarizeBatchTriage(scoredRows);
  assert.equal(summary.count, 2);
  assert.equal(summary.positiveCount, 1);
  assert.equal(summary.negativeCount, 1);
  const md = formatBatchMarkdownDigest({ summary, rows: scoredRows });
  assert.match(md, /# DistilBERT SST-2 English Batch Triage Digest/);
  assert.match(md, /\| 1 \| T1 \| POSITIVE \|/);
});

// ── 4. Dynamic res.classNames NLI Mapping & Neutrality Reconciliation ────────

test("mapNliClassProbabilities and reconcileBinaryWithNli detect neutral overrides and polarity agreement", () => {
  const mapped = mapNliClassProbabilities(
    [
      {
        label: "neutral factual statement",
        logits: [-2.1, 3.0, -0.4],
        probs: [0.006, 0.962, 0.032],
      },
      { label: "positive sentiment", logits: [1.5, -1.2, 0.1], probs: [0.76, 0.05, 0.19] },
      { label: "negative sentiment", logits: [1.8, -1.5, 0.0], probs: [0.83, 0.03, 0.14] },
    ],
    ["contradiction", "entailment", "neutral"],
  );
  assert.equal(mapped.indices.entailment, 1);
  assert.equal(mapped.indices.neutral, 2);
  assert.equal(mapped.indices.contradiction, 0);
  assert.equal(mapped.rows[0].entailment, 0.962);

  const s1Forced = normalizeScores([
    { label: "POSITIVE", score: 0.685 },
    { label: "NEGATIVE", score: 0.315 },
  ], [-0.41, 0.37]);

  const override = reconcileBinaryWithNli(
    s1Forced,
    {
      scored: [
        { label: "neutral factual statement", score: 0.91 },
        { label: "positive sentiment", score: 0.06 },
        { label: "negative sentiment", score: 0.03 },
      ],
    },
    mapped,
  );
  assert.equal(override.status, "Neutral Override");
  assert.equal(override.effectiveTone, "NEUTRAL");
  assert.equal(override.severity, "warn");
  assert.equal(formatSignedPts(-0.0001), "0.0 pts");
  assert.equal(formatSignedPts(0.95), "+95.0 pts");
});

// ── 5. Mocked Worker Clients: FIFO, Coalesced Load, Dispose & err.isDisposed ─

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

test("DistilBertSst2Engine enforces coalesced load, strict FIFO, fatal teardown, and err.isDisposed", async () => {
  const { spawned, factory } = createMockWorkerFactory();
  const engine = new DistilBertSst2Engine({ workerFactory: factory });

  const l1 = engine.load();
  const l2 = engine.load();
  assert.equal(spawned.length, 1);
  assert.equal(spawned[0].posted.filter((m) => m.type === "load").length, 1);

  spawned[0].emit("message", {
    data: { type: "ready", device: "wasm", dtype: "q8", sizeMB: 67.58 },
  });
  const [i1, i2] = await Promise.all([l1, l2]);
  assert.equal(i1.dtype, "q8");
  assert.equal(i2.sizeMB, 67.58);

  const p1 = engine.classify("A brilliant performance!");
  const p2 = engine.classify("Wooden acting and flat script.");
  assert.equal(spawned[0].posted.filter((m) => m.type === "classify").length, 1);

  const firstId = spawned[0].posted.find((m) => m.type === "classify").id;
  spawned[0].emit("message", {
    data: {
      type: "result",
      id: firstId,
      topLabel: "POSITIVE",
      topScore: 0.999,
      byLabel: { POSITIVE: 0.999, NEGATIVE: 0.001 },
      netPolarity: 0.998,
      logitMargin: 8.4,
      entropyBits: 0.01,
      nanCount: 0,
      tokenCount: 6,
      ms: 28,
    },
  });
  await p1;
  assert.equal(spawned[0].posted.filter((m) => m.type === "classify").length, 2);

  engine.dispose("Released");
  await assert.rejects(p2, (err) => err?.isDisposed === true);
  assert.equal(spawned[0].terminated, true);
  assert.ok(spawned[0].posted.some((m) => m.type === "dispose"));

  spawned[0].emit("message", { data: { type: "ready", device: "wasm" } });
  assert.equal(engine.ready, false);

  const failLoad = engine.load();
  assert.equal(spawned.length, 2);
  spawned[1].emit("error", { message: "WASM failed" });
  await assert.rejects(failLoad, /WASM failed/);
  assert.equal(spawned[1].terminated, true);
});

test("ZeroShotNliClient enforces strict FIFO serialization and err.isDisposed on dispose()", async () => {
  const { spawned, factory } = createMockWorkerFactory();
  const client = new ZeroShotNliClient({ workerFactory: factory });

  const loadP = client.load();
  spawned[0].emit("message", { data: { type: "ready", device: "wasm" } });
  await loadP;

  const r1 = client.classify("Package arrived Tuesday.", NLI_VERIFICATION_LABELS, false);
  const r2 = client.classify("Worst service ever.", NLI_VERIFICATION_LABELS, false);
  assert.equal(spawned[0].posted.filter((m) => m.type === "run").length, 1);

  const id1 = spawned[0].posted.find((m) => m.type === "run").id;
  spawned[0].emit("message", {
    data: {
      type: "result",
      id: id1,
      scored: [{ label: "neutral factual statement", score: 0.92 }],
      nli: [],
      classNames: ["contradiction", "entailment", "neutral"],
      ms: 75,
    },
  });
  await r1;
  assert.equal(spawned[0].posted.filter((m) => m.type === "run").length, 2);

  client.dispose("Released");
  await assert.rejects(r2, (err) => err?.isDisposed === true);
  assert.equal(spawned[0].terminated, true);
  assert.equal(client.ready, false);
});

// ── 6. Static Contracts, NON_LITERAL_STAGE_PATTERNS, Show-Code & Schemas ─────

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
    /pipeline\(\s*"text-classification",\s*"Xenova\/distilbert-base-uncased-finetuned-sst-2-english"/,
  );
  assert.match(workerSrc, /device:\s*"wasm"/);
  assert.match(workerSrc, /dtype:\s*"q8"/);
  assert.match(workerSrc, /let opQueue = Promise\.resolve\(\)/);
  assert.match(workerSrc, /let loadEpoch = 0/);
  assert.match(workerSrc, /let disposeEpoch = 0/);
  assert.match(workerSrc, /const reqDisposeEpoch = disposeEpoch;[\s\S]*?enqueueOp/);
  assert.match(workerSrc, /await ensureLoaded\([\s\S]*?const myLoadEpoch = loadEpoch;/);
  assert.match(workerSrc, /dispose\?\.\(\)/);
  assert.match(workerSrc, /if \(err\?\.cancelledByEpoch \|\| err\?\.isDisposed\) return;/);

  // Client invariants
  const clientSrc = fs.readFileSync(path.join(MODEL_DIR, "sst2-client.js"), "utf8");
  assert.match(
    clientSrc,
    /new URL\("\.\.\/zero-shot-text\/worker\.js",\s*import\.meta\.url\)/,
  );
  assert.match(clientSrc, /err\.isDisposed = true/);

  const routes = [
    {
      rel: "models/distilbert-base-uncased-finetuned-sst-2-english/index.html",
      canonical: "https://webai.show/models/distilbert-base-uncased-finetuned-sst-2-english/",
    },
    {
      rel: "models/distilbert-base-uncased-finetuned-sst-2-english/basics/index.html",
      canonical:
        "https://webai.show/models/distilbert-base-uncased-finetuned-sst-2-english/basics/",
    },
    {
      rel: "models/distilbert-base-uncased-finetuned-sst-2-english/practical/index.html",
      canonical:
        "https://webai.show/models/distilbert-base-uncased-finetuned-sst-2-english/practical/",
    },
    {
      rel: "models/distilbert-base-uncased-finetuned-sst-2-english/wild/index.html",
      canonical: "https://webai.show/models/distilbert-base-uncased-finetuned-sst-2-english/wild/",
    },
    {
      rel: "models/distilbert-base-uncased-finetuned-sst-2-english/multi-model/index.html",
      canonical:
        "https://webai.show/models/distilbert-base-uncased-finetuned-sst-2-english/multi-model/",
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
      /modelId:\s*"Xenova\/distilbert-base-uncased-finetuned-sst-2-english"/,
      `${rel} missing literal ONNX modelId`,
    );
    assert.match(html, /Apache-2\.0/, `${rel} must disclose Apache-2.0`);
    assert.match(html, /details class="show-code"/, `${rel} missing Show the code`);
    assert.match(html, /pagehide/, `${rel} missing pagehide cleanup`);
    assert.match(html, /isDisposed/, `${rel} must suppress err.isDisposed`);
  }

  // Overview drag/drop + paste + readingFile + onDispose checks
  const ovHtml = fs.readFileSync(path.join(MODEL_DIR, "index.html"), "utf8");
  assert.match(ovHtml, /e\.preventDefault\(\)/);
  assert.doesNotMatch(ovHtml, /\.stopPropagation\s*\(/);
  assert.match(ovHtml, /if \(e\.defaultPrevented \|\| busy\) return;/);
  assert.match(ovHtml, /isEditableTarget/);
  assert.match(ovHtml, /let readingFile = false;/);
  assert.match(
    ovHtml,
    /if \(!hasInputError && !readingFile && inputText\.value\.trim\(\)\) runClassify\(\);/,
  );
  assert.match(ovHtml, /if \(!dropzone\.contains\(e\.relatedTarget\)\)/);
  assert.match(ovHtml, /window\.addEventListener\("drop", clearDragHover, true\)/);
  assert.match(ovHtml, /window\.addEventListener\("dragend", clearDragHover, true\)/);
  assert.match(ovHtml, /clearInputError/);
  assert.match(ovHtml, /accept="\.txt,\.md,\.csv,\.json,text\/plain"/);
  assert.match(
    ovHtml,
    /dispose:\s*async\s*\(\)\s*=>\s*\{[\s\S]*?hasInputError = false;[\s\S]*?onDispose:\s*\(\)\s*=>\s*\{[\s\S]*?hasInputError = false;[\s\S]*?setStatus\(""\);/,
  );

  // Basics independent busy flags + clearInputError
  const baHtml = fs.readFileSync(path.join(MODEL_DIR, "basics", "index.html"), "utf8");
  assert.match(baHtml, /let batchBusy = false;/);
  assert.match(baHtml, /let tempBusy = false;/);
  assert.match(baHtml, /function clearInputError\(\)/);
  assert.match(baHtml, /tempInput\.addEventListener\("input",[\s\S]*?clearInputError\(\)/);

  // Practical multiple upload + cancel + uploadSeq + renderSeq + readingFile + MD digest + clearInputError
  const prHtml = fs.readFileSync(path.join(MODEL_DIR, "practical", "index.html"), "utf8");
  assert.match(prHtml, /multiple/);
  assert.match(prHtml, /let uploadSeq = 0;/);
  assert.match(prHtml, /let renderSeq = 0;/);
  assert.match(prHtml, /let readingFile = false;/);
  assert.match(prHtml, /function clearInputError\(\)/);
  assert.match(prHtml, /bulkInput\.addEventListener\("input",[\s\S]*?clearInputError\(\)/);
  assert.match(prHtml, /cancelBtn/);
  assert.match(prHtml, /csvColSelect/);
  assert.match(prHtml, /formatBatchMarkdownDigest/);
  assert.match(prHtml, /window\.addEventListener\("drop", clearBatchDragHover, true\)/);
  assert.match(prHtml, /window\.addEventListener\("dragend", clearBatchDragHover, true\)/);
  assert.match(
    prHtml,
    /dispose:\s*async\s*\(\)\s*=>\s*\{[\s\S]*?hasInputError = false;[\s\S]*?onDispose:\s*\(\)\s*=>\s*\{[\s\S]*?hasInputError = false;[\s\S]*?setStatus\(""\);/,
  );

  // Wild mid-suite cancel + suiteCancelled guard + clearInputError
  const wiHtml = fs.readFileSync(path.join(MODEL_DIR, "wild", "index.html"), "utf8");
  assert.match(wiHtml, /cancelSuiteBtn/);
  assert.match(wiHtml, /let suiteCancelled = false;/);
  assert.match(wiHtml, /if \(suiteCancelled\)/);
  assert.match(wiHtml, /function clearInputError\(\)/);
  assert.match(wiHtml, /sandboxInput\.addEventListener\("input",[\s\S]*?clearInputError\(\)/);

  // Multi-model pack + group: false + label + Stage 2 literal modelId + getSnapshot() + s1ReleasedAt/s2ReleasedAt + clearInputError
  const mmHtml = fs.readFileSync(path.join(MODEL_DIR, "multi-model", "index.html"), "utf8");
  assert.match(mmHtml, /<div data-model-pack><\/div>/);
  assert.match(mmHtml, /class="stage-cards"/);
  assert.equal((mmHtml.match(/group:\s*false/g) || []).length, 2);
  assert.equal((mmHtml.match(/label:\s*"Stage [12]\s*·/g) || []).length, 2);
  assert.match(mmHtml, /modelId:\s*"Xenova\/nli-deberta-v3-xsmall"/);
  assert.match(mmHtml, /createModelPack\(/);
  assert.match(mmHtml, /mapNliClassProbabilities\(/);
  assert.match(mmHtml, /reconcileBinaryWithNli\(/);
  assert.match(mmHtml, /let s1ReleasedAt = -Infinity;/);
  assert.match(mmHtml, /let s2ReleasedAt = -Infinity;/);
  assert.match(mmHtml, /siblingLoader\?\.getSnapshot\?\.\(\)/);
  assert.match(mmHtml, /snap\.operation === "releasing"/);
  assert.match(mmHtml, /describeSiblingState\(stage2Loader/);
  assert.match(mmHtml, /describeSiblingState\(stage1Loader/);
  assert.match(mmHtml, /pendingStage2Run/);
  assert.match(mmHtml, /function clearInputError\(\)/);
  assert.match(mmHtml, /mmInput\.addEventListener\("input",[\s\S]*?clearInputError\(\)/);
  assert.match(mmHtml, /mmLabels\.addEventListener\("input",[\s\S]*?clearInputError\(\)/);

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
    hfId: "distilbert/distilbert-base-uncased-finetuned-sst-2-english",
    task: "text-classification",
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
