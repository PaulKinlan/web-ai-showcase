// Unit, 5-star id2label schema, expected rating E[S], distribution spread & entropy,
// raw logit margin & temperature softmax calibration, WordPiece diagnostics, RFC 4180 ragged-safe
// CSV + JSON/TXT parsers, OWASP formula-safe CSV + Markdown digest export, Stage 2 FLORES-200
// language scope guard, mocked worker FIFO/dispose, NON_LITERAL_STAGE_PATTERNS, and static-contract
// tests for models/bert-base-multilingual-uncased-sentiment/.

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
  formatFloresLanguage,
  ID2LABEL,
  inspectCsvTable,
  MAX_SEQ_LEN,
  MODEL_LICENSE,
  MULTI_MODEL_PRESETS,
  normalizeCsvRow,
  normalizeStarScores,
  ONNX_MODEL_ID,
  OVERVIEW_PRESETS,
  PARAM_COUNT,
  parseBatchInput,
  parseCsvRows,
  reconcileStarsWithLanguage,
  softmaxLogits,
  STAGE2_LICENSE,
  STAGE2_MODEL_ID,
  STAGE2_SIZE_BYTES,
  STAGE2_SIZE_MB,
  STAR_ORDER,
  summarizeBatchTriage,
  summarizeCalibrationBatch,
  TRAINED_LANGUAGES,
  UPSTREAM_MODEL_ID,
  VOCAB_SIZE,
  WASM_DTYPE,
  WASM_SIZE_BYTES,
  WASM_SIZE_MB,
  WASM_TOTAL_BYTES,
  WASM_TOTAL_MB,
  WILD_PROBES,
} from "../models/bert-base-multilingual-uncased-sentiment/nlptown-core.mjs";
import {
  MbertLanguageClient,
  NlptownSentimentEngine,
} from "../models/bert-base-multilingual-uncased-sentiment/nlptown-client.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..");
const MODEL_DIR = path.join(ROOT, "models", "bert-base-multilingual-uncased-sentiment");

// ── 1. Grounded Model Metadata & Exact config.json id2label ──────────────────

test("model metadata and 5-star id2label schema match HF config.json and ?blobs=true", () => {
  assert.equal(UPSTREAM_MODEL_ID, "nlptown/bert-base-multilingual-uncased-sentiment");
  assert.equal(ONNX_MODEL_ID, "Xenova/bert-base-multilingual-uncased-sentiment");
  assert.equal(MODEL_LICENSE, "mit");
  assert.equal(PARAM_COUNT, "167M");
  assert.equal(WASM_DTYPE, "q8");
  assert.equal(WASM_SIZE_BYTES, 168_593_695);
  assert.equal(WASM_SIZE_MB, 168.59);
  assert.equal(WASM_TOTAL_BYTES, 171_158_726);
  assert.equal(WASM_TOTAL_MB, 171.16);
  assert.equal(MAX_SEQ_LEN, 512);
  assert.equal(VOCAB_SIZE, 105_879);
  assert.equal(DO_LOWER_CASE, true);
  assert.equal(STAGE2_MODEL_ID, "onnx-community/language_detection-ONNX");
  assert.equal(STAGE2_LICENSE, "MIT");
  assert.equal(STAGE2_SIZE_BYTES, 25_835_310);
  assert.equal(STAGE2_SIZE_MB, 25.84);
  assert.equal(COMBINED_SIZE_MB, 197.0);
  assert.deepEqual(ID2LABEL, {
    0: "1 star",
    1: "2 stars",
    2: "3 stars",
    3: "4 stars",
    4: "5 stars",
  });
  assert.deepEqual(STAR_ORDER, ["1 star", "2 stars", "3 stars", "4 stars", "5 stars"]);
  assert.equal(TRAINED_LANGUAGES.length, 6);
  assert.equal(OVERVIEW_PRESETS.length, 6);
  assert.equal(BASICS_CALIBRATION_SCENARIOS.length, 2);
  assert.equal(BASICS_CALIBRATION_SCENARIOS[0].items.length, 6);
  assert.equal(BASICS_TEMPERATURE_PRESETS.length, 4);
  assert.ok(WILD_PROBES.length >= 6);
  assert.equal(MULTI_MODEL_PRESETS.length, 6);
});

// ── 2. 5-Star Normalization, Expected Rating E[S], Spread σ & Temperature ────

test("normalizeStarScores computes E[S], stdDev, 5-way entropy, logitMargin, and nanCount", () => {
  const fiveStar = normalizeStarScores(
    [
      { label: "5 stars", score: 0.90 },
      { label: "4 stars", score: 0.08 },
      { label: "3 stars", score: 0.01 },
      { label: "2 stars", score: 0.005 },
      { label: "1 star", score: 0.005 },
    ],
    [-2.5, -2.4, -1.7, 0.4, 2.8],
  );
  assert.equal(fiveStar.nanCount, 0);
  assert.equal(fiveStar.topLabel, "5 stars");
  assert.equal(fiveStar.topStar, 5);
  assert.ok(fiveStar.expectedRating > 4.8);
  assert.ok(fiveStar.stdDev < 0.6);
  assert.ok(Math.abs(fiveStar.logitMargin - 2.4) < 1e-6);
  assert.equal(fiveStar.mixedOrUncertain, false);

  // Bimodal distribution: E[S] = 3.0 but stdDev = 2.0 vs unimodal 3 stars stdDev = 0.
  const bimodal = normalizeStarScores(
    [
      { label: "1 star", score: 0.5 },
      { label: "2 stars", score: 0.0 },
      { label: "3 stars", score: 0.0 },
      { label: "4 stars", score: 0.0 },
      { label: "5 stars", score: 0.5 },
    ],
    [1.2, -2.0, -2.0, -2.0, 1.2],
  );
  assert.ok(Math.abs(bimodal.expectedRating - 3.0) < 1e-6);
  assert.ok(Math.abs(bimodal.stdDev - 2.0) < 1e-6);
  assert.equal(bimodal.mixedOrUncertain, true);

  const mapped = normalizeStarScores([
    { label: "LABEL_0", score: 0.7 },
    { label: "LABEL_1", score: Number.NaN },
    { label: "LABEL_2", score: 0.1 },
    { label: "LABEL_3", score: 0.1 },
    { label: "LABEL_4", score: 0.1 },
  ]);
  assert.equal(mapped.nanCount, 1);
  assert.equal(mapped.topLabel, "1 star");
  assert.equal(mapped.byLabel["2 stars"], 0);

  const stats = computeLogitStats([3.1, 1.2, 0.1, -1.0, -2.4]);
  assert.equal(stats.nanCount, 0);
  assert.ok(Math.abs(stats.logitMargin - 1.9) < 1e-6);

  const pHot = softmaxLogits([-1.0, 0.0, 0.5, 1.0, 2.0], 2.0);
  const pCold = softmaxLogits([-1.0, 0.0, 0.5, 1.0, 2.0], 0.5);
  assert.ok(pCold[4] > pHot[4], "Lower temperature sharpens 5-star probability");
  assert.ok(Math.abs(pHot.reduce((a, b) => a + b, 0) - 1) < 1e-6);
});

test("analyzeWordPieceTokens and summarizeCalibrationBatch compute exact token & 5-star stats", () => {
  const diag = analyzeWordPieceTokens(
    [
      { token: "[CLS]", isSpecial: true, isSubword: false, isUnknown: false },
      { token: "un", isSpecial: false, isSubword: false, isUnknown: false },
      { token: "##zuverlässig", isSpecial: false, isSubword: true, isUnknown: false },
      { token: "[SEP]", isSpecial: true, isSubword: false, isUnknown: false },
    ],
    4,
  );
  assert.equal(diag.tokenCount, 4);
  assert.equal(diag.specialCount, 2);
  assert.equal(diag.contentCount, 2);
  assert.equal(diag.subwordCount, 1);
  assert.equal(diag.unkCount, 0);
  assert.equal(diag.truncated, false);

  const cal = summarizeCalibrationBatch([
    {
      expectedRating: 4.8,
      topScore: 0.85,
      logitMargin: 2.1,
      entropyBits: 0.7,
      stdDev: 0.4,
      mixedOrUncertain: false,
      nanCount: 0,
    },
    {
      expectedRating: 2.8,
      topScore: 0.35,
      logitMargin: 0.3,
      entropyBits: 1.9,
      stdDev: 1.3,
      mixedOrUncertain: true,
      nanCount: 0,
    },
  ]);
  assert.equal(cal.count, 2);
  assert.ok(Math.abs(cal.meanExpectedRating - 3.8) < 1e-6);
  assert.equal(cal.mixedOrUncertainCount, 1);
  assert.equal(cal.totalNanCount, 0);
});

// ── 3. Ragged CSV, OWASP Formula-Safe CSV & Markdown Digest ──────────────────

test("ragged CSV, batch parsers, OWASP formula-safe CSV, and Markdown digest work accurately", () => {
  const raggedCsv = [
    "review_id,locale,review,note",
    'R1,en,"Solid chassis, quiet keys!",US',
    'R2,de,"Deckel ""klemmt"" leider"',
  ].join("\n");

  const rows = parseCsvRows(raggedCsv);
  assert.equal(rows.length, 3);
  assert.deepEqual(normalizeCsvRow(rows[2], 4), ["R2", "de", 'Deckel "klemmt" leider', ""]);

  const inspected = inspectCsvTable(raggedCsv);
  assert.equal(inspected.suggestedColIndex, 2);

  const parsedCsv = parseBatchInput(raggedCsv, "csv");
  assert.equal(parsedCsv.items.length, 2);
  assert.equal(parsedCsv.items[1].text, 'Deckel "klemmt" leider');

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
      sourceLabel: "R1",
      topLabel: "5 stars",
      topStar: 5,
      topScore: 0.88,
      expectedRating: 4.82,
      stdDev: 0.45,
      logitMargin: 2.1,
      entropyBits: 0.61,
      mixedOrUncertain: false,
      nanCount: 0,
      text: "Excellent grinder!",
    },
    {
      rowNumber: 2,
      sourceLabel: "R2",
      topLabel: "1 star",
      topStar: 1,
      topScore: 0.79,
      expectedRating: 1.25,
      stdDev: 0.52,
      logitMargin: 1.6,
      entropyBits: 0.82,
      mixedOrUncertain: false,
      nanCount: 0,
      text: "Produit défectueux.",
    },
  ];
  const summary = summarizeBatchTriage(scoredRows);
  assert.equal(summary.count, 2);
  assert.equal(summary.positiveCount, 1);
  assert.equal(summary.negativeCount, 1);
  const md = formatBatchMarkdownDigest({ summary, rows: scoredRows });
  assert.match(md, /# Multilingual BERT 5-Star Sentiment Batch Triage Digest/);
  assert.match(md, /\| 1 \| R1 \| 5 stars/);
});

// ── 4. Stage 2 FLORES-200 Language Scope Guard ───────────────────────────────

test("reconcileStarsWithLanguage separates in-scope 6-lang reviews, high-spread reviews, and out-of-scope languages", () => {
  assert.equal(formatFloresLanguage("fra_Latn"), "French (fra_Latn)");

  const inScope = reconcileStarsWithLanguage(
    {
      topLabel: "5 stars",
      topStar: 5,
      topScore: 0.86,
      expectedRating: 4.8,
      entropyBits: 0.68,
      stdDev: 0.44,
      mixedOrUncertain: false,
    },
    { scores: [{ label: "deu_Latn", score: 0.99 }] },
  );
  assert.equal(inScope.inTrainedScope, true);
  assert.equal(inScope.status, "Verified In-Scope");
  assert.equal(inScope.severity, "good");

  const highSpread = reconcileStarsWithLanguage(
    {
      topLabel: "3 stars",
      topStar: 3,
      topScore: 0.34,
      expectedRating: 3.1,
      entropyBits: 1.95,
      stdDev: 1.32,
      mixedOrUncertain: true,
    },
    { scores: [{ label: "nld_Latn", score: 0.98 }] },
  );
  assert.equal(highSpread.inTrainedScope, true);
  assert.equal(highSpread.status, "In-Scope · High Spread");
  assert.equal(highSpread.severity, "warn");

  const outOfScope = reconcileStarsWithLanguage(
    {
      topLabel: "4 stars",
      topStar: 4,
      topScore: 0.51,
      expectedRating: 3.9,
      entropyBits: 1.4,
      stdDev: 0.9,
      mixedOrUncertain: false,
    },
    { scores: [{ label: "jpn_Jpan", score: 0.999 }] },
  );
  assert.equal(outOfScope.inTrainedScope, false);
  assert.equal(outOfScope.status, "Out-of-Scope Language");
  assert.equal(outOfScope.severity, "warn");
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

test("NlptownSentimentEngine enforces coalesced load, strict FIFO, fatal teardown, and err.isDisposed", async () => {
  const { spawned, factory } = createMockWorkerFactory();
  const engine = new NlptownSentimentEngine({ workerFactory: factory });

  const l1 = engine.load();
  const l2 = engine.load();
  assert.equal(spawned.length, 1);
  assert.equal(spawned[0].posted.filter((m) => m.type === "load").length, 1);

  spawned[0].emit("message", {
    data: { type: "ready", device: "wasm", dtype: "q8", sizeMB: 171.16 },
  });
  const [i1, i2] = await Promise.all([l1, l2]);
  assert.equal(i1.dtype, "q8");
  assert.equal(i2.sizeMB, 171.16);

  const p1 = engine.classify("Super coffee grinder!");
  const p2 = engine.classify("Schreckliches Produkt.");
  assert.equal(spawned[0].posted.filter((m) => m.type === "classify").length, 1);

  const firstId = spawned[0].posted.find((m) => m.type === "classify").id;
  spawned[0].emit("message", {
    data: {
      type: "result",
      id: firstId,
      topLabel: "5 stars",
      topStar: 5,
      topScore: 0.91,
      byLabel: {
        "1 star": 0.005,
        "2 stars": 0.005,
        "3 stars": 0.01,
        "4 stars": 0.07,
        "5 stars": 0.91,
      },
      expectedRating: 4.87,
      stdDev: 0.45,
      logitMargin: 2.3,
      entropyBits: 0.55,
      nanCount: 0,
      tokenCount: 6,
      ms: 35,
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

test("MbertLanguageClient enforces strict FIFO serialization and err.isDisposed on dispose()", async () => {
  const { spawned, factory } = createMockWorkerFactory();
  const client = new MbertLanguageClient({ workerFactory: factory });

  const loadP = client.load();
  spawned[0].emit("message", { data: { type: "ready", device: "wasm" } });
  await loadP;

  const r1 = client.detect("Livraison rapide.");
  const r2 = client.detect("Sehr gut.");
  assert.equal(spawned[0].posted.filter((m) => m.type === "run").length, 1);

  const id1 = spawned[0].posted.find((m) => m.type === "run").id;
  spawned[0].emit("message", {
    data: {
      type: "result",
      id: id1,
      scores: [{ label: "fra_Latn", score: 0.998 }],
      ms: 21,
      device: "wasm",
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
    /pipeline\(\s*"text-classification",\s*"Xenova\/bert-base-multilingual-uncased-sentiment"/,
  );
  assert.match(workerSrc, /device:\s*"wasm"/);
  assert.match(workerSrc, /dtype:\s*"q8"/);
  assert.match(workerSrc, /top_k:\s*5/);
  assert.match(workerSrc, /let opQueue = Promise\.resolve\(\)/);
  assert.match(workerSrc, /let loadEpoch = 0/);
  assert.match(workerSrc, /let disposeEpoch = 0/);
  assert.match(workerSrc, /const reqDisposeEpoch = disposeEpoch;[\s\S]*?enqueueOp/);
  assert.match(workerSrc, /await ensureLoaded\([\s\S]*?const myLoadEpoch = loadEpoch;/);
  assert.match(workerSrc, /dispose\?\.\(\)/);
  assert.match(workerSrc, /if \(err\?\.cancelledByEpoch \|\| err\?\.isDisposed\) return;/);

  // Client invariants
  const clientSrc = fs.readFileSync(path.join(MODEL_DIR, "nlptown-client.js"), "utf8");
  assert.match(
    clientSrc,
    /new URL\("\.\.\/mbert-language-detection\/worker\.js",\s*import\.meta\.url\)/,
  );
  assert.match(clientSrc, /err\.isDisposed = true/);

  const routes = [
    {
      rel: "models/bert-base-multilingual-uncased-sentiment/index.html",
      canonical: "https://webai.show/models/bert-base-multilingual-uncased-sentiment/",
    },
    {
      rel: "models/bert-base-multilingual-uncased-sentiment/basics/index.html",
      canonical: "https://webai.show/models/bert-base-multilingual-uncased-sentiment/basics/",
    },
    {
      rel: "models/bert-base-multilingual-uncased-sentiment/practical/index.html",
      canonical: "https://webai.show/models/bert-base-multilingual-uncased-sentiment/practical/",
    },
    {
      rel: "models/bert-base-multilingual-uncased-sentiment/wild/index.html",
      canonical: "https://webai.show/models/bert-base-multilingual-uncased-sentiment/wild/",
    },
    {
      rel: "models/bert-base-multilingual-uncased-sentiment/multi-model/index.html",
      canonical: "https://webai.show/models/bert-base-multilingual-uncased-sentiment/multi-model/",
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
      /modelId:\s*"Xenova\/bert-base-multilingual-uncased-sentiment"/,
      `${rel} missing literal ONNX modelId`,
    );
    assert.match(html, /\bMIT\b/, `${rel} must disclose MIT`);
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
  assert.match(wiHtml, /if \(suiteCancelled/);
  assert.match(wiHtml, /function clearInputError\(\)/);
  assert.match(wiHtml, /sandboxInput\.addEventListener\("input",[\s\S]*?clearInputError\(\)/);

  // Multi-model pack + group: false + label + Stage 2 literal modelId + getSnapshot() + s1ReleasedAt/s2ReleasedAt + clearInputError
  const mmHtml = fs.readFileSync(path.join(MODEL_DIR, "multi-model", "index.html"), "utf8");
  assert.match(mmHtml, /<div data-model-pack><\/div>/);
  assert.match(mmHtml, /class="stage-cards"/);
  assert.equal((mmHtml.match(/group:\s*false/g) || []).length, 2);
  assert.equal((mmHtml.match(/label:\s*"Stage [12]\s*·/g) || []).length, 2);
  assert.match(mmHtml, /modelId:\s*"onnx-community\/language_detection-ONNX"/);
  assert.match(mmHtml, /createModelPack\(/);
  assert.match(mmHtml, /reconcileStarsWithLanguage\(/);
  assert.match(mmHtml, /let s1ReleasedAt = -Infinity;/);
  assert.match(mmHtml, /let s2ReleasedAt = -Infinity;/);
  assert.match(mmHtml, /siblingLoader\?\.getSnapshot\?\.\(\)/);
  assert.match(mmHtml, /snap\.operation === "releasing"/);
  assert.match(mmHtml, /describeSiblingState\(stage2Loader/);
  assert.match(mmHtml, /describeSiblingState\(stage1Loader/);
  assert.match(mmHtml, /pendingStage2Run/);
  assert.match(mmHtml, /function clearInputError\(\)/);
  assert.match(mmHtml, /mmInput\.addEventListener\("input",[\s\S]*?clearInputError\(\)/);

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
    hfId: "nlptown/bert-base-multilingual-uncased-sentiment",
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
