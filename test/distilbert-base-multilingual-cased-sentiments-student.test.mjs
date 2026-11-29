// Unit, 3-class multilingual id2label schema, raw logit / temperature softmax calibration,
// cross-lingual alignment, script detection, RFC 4180 ragged-safe CSV + Markdown digest,
// OWASP formula-safe CSV export, dynamic res.classNames NLI mapping, mocked worker FIFO/dispose,
// NON_LITERAL_STAGE_PATTERNS, and static-contract tests for
// models/distilbert-base-multilingual-cased-sentiments-student/.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import {
  BASICS_CALIBRATION_PRESETS,
  BASICS_PARALLEL_SCENARIOS,
  buildVocTriageVerdict,
  COMBINED_SIZE_MB,
  computeCrossLingualAlignment,
  computeLogitStats,
  csvCell,
  detectScriptTag,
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
  normalizeCsvRow,
  normalizeScores,
  ONNX_MODEL_ID,
  OVERVIEW_PRESETS,
  parseBatchInput,
  parseCsvRows,
  softmaxLogits,
  STAGE2_LICENSE,
  STAGE2_MODEL_ID,
  STAGE2_SIZE_MB,
  summarizeLanguageRollup,
  summarizeSentimentIndex,
  UPSTREAM_MODEL_ID,
  VOC_TOPIC_LABELS,
  VOCAB_SIZE,
  WASM_DTYPE,
  WASM_SIZE_BYTES,
  WASM_SIZE_MB,
  WILD_PROBES,
} from "../models/distilbert-base-multilingual-cased-sentiments-student/multiling-sentiment-core.mjs";
import {
  MultilingSentimentEngine,
  ZeroShotTopicClient,
} from "../models/distilbert-base-multilingual-cased-sentiments-student/multiling-sentiment.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..");
const MODEL_DIR = path.join(
  ROOT,
  "models",
  "distilbert-base-multilingual-cased-sentiments-student",
);

// ── 1. Grounded Model Metadata & Exact config.json id2label ──────────────────

test("model metadata and {0: positive, 1: neutral, 2: negative} schema match HF config.json", () => {
  assert.equal(
    UPSTREAM_MODEL_ID,
    "lxyuan/distilbert-base-multilingual-cased-sentiments-student",
  );
  assert.equal(
    ONNX_MODEL_ID,
    "Xenova/distilbert-base-multilingual-cased-sentiments-student",
  );
  assert.equal(MODEL_LICENSE, "Apache-2.0");
  assert.equal(WASM_DTYPE, "q8");
  assert.equal(WASM_SIZE_BYTES, 135_953_840);
  assert.equal(WASM_SIZE_MB, 135.95);
  assert.equal(MAX_SEQ_LEN, 512);
  assert.equal(VOCAB_SIZE, 119_547);
  assert.equal(STAGE2_MODEL_ID, "Xenova/nli-deberta-v3-xsmall");
  assert.equal(STAGE2_LICENSE, "Apache-2.0");
  assert.equal(STAGE2_SIZE_MB, 87.3);
  assert.equal(COMBINED_SIZE_MB, 223.25);
  assert.deepEqual(ID2LABEL, { 0: "positive", 1: "neutral", 2: "negative" });
  assert.deepEqual(LABEL_ORDER, ["positive", "neutral", "negative"]);
  assert.equal(OVERVIEW_PRESETS.length, 8);
  assert.equal(BASICS_PARALLEL_SCENARIOS.length, 3);
  assert.equal(BASICS_PARALLEL_SCENARIOS[0].items.length, 5);
  assert.equal(BASICS_CALIBRATION_PRESETS.length, 4);
  assert.equal(WILD_PROBES.length, 6);
  assert.deepEqual(VOC_TOPIC_LABELS, [
    "Shipping & Delivery",
    "Product Quality",
    "Pricing & Billing",
    "Customer Support",
    "App & UX",
  ]);
  assert.equal(MULTI_MODEL_PRESETS.length, 5);
});

// ── 2. Score Normalization, Raw Logits, Temperature Calibration & Alignment ──

test("normalizeScores maps LABEL_0->positive, computes logitMargin, and tracks real nanCount", () => {
  const clean = normalizeScores(
    [
      { label: "positive", score: 0.92 },
      { label: "neutral", score: 0.05 },
      { label: "negative", score: 0.03 },
    ],
    [3.1, 0.2, -0.3],
  );
  assert.equal(clean.nanCount, 0);
  assert.equal(clean.topLabel, "positive");
  assert.ok(Math.abs(clean.netPolarity - 0.89) < 1e-6);
  assert.ok(Math.abs(clean.logitMargin - 2.9) < 1e-6);
  assert.ok(clean.entropyBits > 0 && clean.entropyBits < 0.6);

  const mapped = normalizeScores([
    { label: "LABEL_0", score: 0.8 },
    { label: "LABEL_1", score: Number.NaN },
    { label: "LABEL_2", score: 0.1 },
  ]);
  assert.equal(mapped.nanCount, 1);
  assert.equal(mapped.topLabel, "positive");
  assert.equal(mapped.byLabel.neutral, 0);

  const stats = computeLogitStats([2.0, 0.5, -1.5]);
  assert.equal(stats.nanCount, 0);
  assert.ok(Math.abs(stats.logitMargin - 1.5) < 1e-6);

  const pHot = softmaxLogits([3.0, 1.0, 0.0], 2.0);
  const pCold = softmaxLogits([3.0, 1.0, 0.0], 0.5);
  assert.ok(pCold[0] > pHot[0], "Lower temperature sharpens top probability");
  assert.ok(Math.abs(pHot.reduce((a, b) => a + b, 0) - 1) < 1e-6);
});

test("computeCrossLingualAlignment computes agreement and net spread", () => {
  const items = [
    normalizeScores([{ label: "positive", score: 0.95 }, { label: "neutral", score: 0.03 }, {
      label: "negative",
      score: 0.02,
    }]),
    normalizeScores([{ label: "positive", score: 0.90 }, { label: "neutral", score: 0.06 }, {
      label: "negative",
      score: 0.04,
    }]),
    normalizeScores([{ label: "neutral", score: 0.55 }, { label: "positive", score: 0.35 }, {
      label: "negative",
      score: 0.10,
    }]),
  ];
  const align = computeCrossLingualAlignment(items);
  assert.equal(align.count, 3);
  assert.equal(align.dominantLabel, "positive");
  assert.equal(align.agreementCount, 2);
  assert.ok(align.spread > 0.6);
  assert.equal(align.totalNanCount, 0);
});

// ── 3. Script Tagging, Rollup, Ragged CSV, OWASP CSV & Markdown Digest ───────

test("detectScriptTag, summarizeLanguageRollup, ragged CSV, formula-safe CSV, and Markdown digest work accurately", () => {
  assert.equal(detectScriptTag("この映画が大好きです"), "JA");
  assert.equal(detectScriptTag("客服态度敷衍"), "ZH");
  assert.equal(detectScriptTag("الخدمة ممتازة"), "AR");
  assert.equal(detectScriptTag("यह ऐप बहुत धीमा है"), "HI");
  assert.equal(detectScriptTag("Great app", "es"), "ES");

  const raggedCsv = [
    "review_id,lang,review,note",
    'R1,en,"Fast delivery, great quality!",US',
    'R2,es,"Llegó roto ""otra vez"""', // ragged: missing 4th cell
  ].join("\n");

  const rows = parseCsvRows(raggedCsv);
  assert.equal(rows.length, 3);
  assert.deepEqual(normalizeCsvRow(rows[2], 4), ["R2", "es", 'Llegó roto "otra vez"', ""]);

  const inspected = inspectCsvTable(raggedCsv);
  assert.equal(inspected.suggestedColIndex, 2);

  const parsedCsv = parseBatchInput(raggedCsv, "csv");
  assert.equal(parsedCsv.items.length, 2);
  assert.equal(parsedCsv.items[0].lang, "EN");
  assert.equal(parsedCsv.items[1].lang, "ES");
  assert.equal(parsedCsv.items[1].text, 'Llegó roto "otra vez"');

  assert.throws(() => parseBatchInput("{bad-json", "json"), /Invalid JSON/);
  assert.throws(() => parseBatchInput("only_header", "csv"), /at least 1 data row/);

  assert.equal(csvCell("=SUM(A1:A2)"), "'=SUM(A1:A2)");
  assert.equal(csvCell("+12%"), "'+12%");
  assert.equal(csvCell("-45%"), "'-45%");
  assert.equal(csvCell("@cmd"), "'@cmd");
  assert.equal(csvCell(" \t=cmd"), "' \t=cmd");

  const emptyCsv = formatExportCsv([], ["rowNumber", "lang", "topLabel", "text"]);
  assert.equal(emptyCsv, "rowNumber,lang,topLabel,text\r\n");

  const scoredRows = [
    {
      rowNumber: 1,
      lang: "EN",
      topLabel: "positive",
      positive: 0.94,
      neutral: 0.04,
      negative: 0.02,
      netPolarity: 0.92,
      entropyBits: 0.38,
      nanCount: 0,
      text: "Great product!",
    },
    {
      rowNumber: 2,
      lang: "JA",
      topLabel: "negative",
      positive: 0.03,
      neutral: 0.07,
      negative: 0.9,
      netPolarity: -0.87,
      entropyBits: 0.56,
      nanCount: 0,
      text: "壊れていました。",
    },
  ];
  const rollup = summarizeLanguageRollup(scoredRows);
  assert.equal(rollup.length, 2);
  const summary = summarizeSentimentIndex(scoredRows);
  const md = formatBatchMarkdownDigest({ summary, langRollup: rollup, rows: scoredRows });
  assert.match(md, /# Multilingual Review Sentiment Digest/);
  assert.match(md, /\| EN \| 1 \|/);
  assert.match(md, /\| JA \| 1 \|/);
});

// ── 4. Dynamic res.classNames NLI Mapping & Global VoC Triage Verdict ────────

test("mapNliClassProbabilities maps DeBERTa-v3 [contradiction, entailment, neutral] dynamically", () => {
  const mapped = mapNliClassProbabilities(
    [
      { label: "Shipping & Delivery", logits: [-2.0, 3.1, -0.5], probs: [0.005, 0.96, 0.035] },
      { label: "Pricing & Billing", logits: [1.4, -1.0, 0.2], probs: [0.7, 0.06, 0.24] },
    ],
    ["contradiction", "entailment", "neutral"],
  );
  assert.equal(mapped.indices.entailment, 1);
  assert.equal(mapped.indices.neutral, 2);
  assert.equal(mapped.indices.contradiction, 0);
  assert.equal(mapped.rows[0].entailment, 0.96);

  const s1 = normalizeScores([
    { label: "negative", score: 0.93 },
    { label: "neutral", score: 0.05 },
    { label: "positive", score: 0.02 },
  ]);
  const verdict = buildVocTriageVerdict(s1, [{ label: "Shipping & Delivery", score: 0.96 }]);
  assert.equal(verdict.polarity, "negative");
  assert.equal(verdict.topicLabel, "Shipping & Delivery");
  assert.equal(verdict.severity, "bad");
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

test("MultilingSentimentEngine enforces coalesced load, strict FIFO, fatal teardown, and err.isDisposed", async () => {
  const { spawned, factory } = createMockWorkerFactory();
  const engine = new MultilingSentimentEngine({ workerFactory: factory });

  const l1 = engine.load();
  const l2 = engine.load();
  assert.equal(spawned.length, 1);
  assert.equal(spawned[0].posted.filter((m) => m.type === "load").length, 1);

  spawned[0].emit("message", {
    data: { type: "ready", device: "wasm", dtype: "q8", sizeMB: 135.95 },
  });
  const [i1, i2] = await Promise.all([l1, l2]);
  assert.equal(i1.dtype, "q8");
  assert.equal(i2.sizeMB, 135.95);

  const p1 = engine.classify("J'adore cette application !");
  const p2 = engine.classify("El paquete llegó roto.");
  assert.equal(spawned[0].posted.filter((m) => m.type === "classify").length, 1);

  const firstId = spawned[0].posted.find((m) => m.type === "classify").id;
  spawned[0].emit("message", {
    data: {
      type: "result",
      id: firstId,
      topLabel: "positive",
      topScore: 0.96,
      byLabel: { positive: 0.96, neutral: 0.03, negative: 0.01 },
      netPolarity: 0.95,
      entropyBits: 0.27,
      nanCount: 0,
      tokenCount: 9,
      ms: 42,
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

test("ZeroShotTopicClient enforces strict FIFO serialization and err.isDisposed on dispose()", async () => {
  const { spawned, factory } = createMockWorkerFactory();
  const client = new ZeroShotTopicClient({ workerFactory: factory });

  const loadP = client.load();
  spawned[0].emit("message", { data: { type: "ready", device: "wasm" } });
  await loadP;

  const r1 = client.classify("Review 1", ["Shipping & Delivery", "App & UX"], false);
  const r2 = client.classify("Review 2", ["Shipping & Delivery", "App & UX"], false);
  assert.equal(spawned[0].posted.filter((m) => m.type === "run").length, 1);

  const id1 = spawned[0].posted.find((m) => m.type === "run").id;
  spawned[0].emit("message", {
    data: {
      type: "result",
      id: id1,
      scored: [{ label: "Shipping & Delivery", score: 0.91 }],
      nli: [],
      classNames: ["contradiction", "entailment", "neutral"],
      ms: 88,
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
    /pipeline\(\s*"text-classification",\s*"Xenova\/distilbert-base-multilingual-cased-sentiments-student"/,
  );
  assert.match(workerSrc, /device:\s*"wasm"/);
  assert.match(workerSrc, /dtype:\s*"q8"/);
  assert.match(workerSrc, /let opQueue = Promise\.resolve\(\)/);
  assert.match(workerSrc, /let loadEpoch = 0/);
  assert.match(workerSrc, /let disposeEpoch = 0/);
  assert.match(workerSrc, /const reqDisposeEpoch = disposeEpoch;[\s\S]*?enqueueOp/);
  assert.match(workerSrc, /await ensureLoaded\([\s\S]*?const myLoadEpoch = loadEpoch;/);
  assert.match(workerSrc, /dispose\?\.\(\)/);
  assert.match(workerSrc, /if \(err\?\.cancelledByEpoch\) return;/);

  // Client invariants
  const clientSrc = fs.readFileSync(path.join(MODEL_DIR, "multiling-sentiment.js"), "utf8");
  assert.match(
    clientSrc,
    /new URL\("\.\.\/zero-shot-text\/worker\.js",\s*import\.meta\.url\)/,
  );
  assert.match(clientSrc, /err\.isDisposed = true/);

  const routes = [
    {
      rel: "models/distilbert-base-multilingual-cased-sentiments-student/index.html",
      canonical: "https://webai.show/models/distilbert-base-multilingual-cased-sentiments-student/",
    },
    {
      rel: "models/distilbert-base-multilingual-cased-sentiments-student/basics/index.html",
      canonical:
        "https://webai.show/models/distilbert-base-multilingual-cased-sentiments-student/basics/",
    },
    {
      rel: "models/distilbert-base-multilingual-cased-sentiments-student/practical/index.html",
      canonical:
        "https://webai.show/models/distilbert-base-multilingual-cased-sentiments-student/practical/",
    },
    {
      rel: "models/distilbert-base-multilingual-cased-sentiments-student/wild/index.html",
      canonical:
        "https://webai.show/models/distilbert-base-multilingual-cased-sentiments-student/wild/",
    },
    {
      rel: "models/distilbert-base-multilingual-cased-sentiments-student/multi-model/index.html",
      canonical:
        "https://webai.show/models/distilbert-base-multilingual-cased-sentiments-student/multi-model/",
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
      /modelId:\s*"Xenova\/distilbert-base-multilingual-cased-sentiments-student"/,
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
  assert.match(ovHtml, /accept="\.txt,\.md,\.csv,\.json,text\/plain"/);
  assert.match(
    ovHtml,
    /dispose:\s*async\s*\(\)\s*=>\s*\{[\s\S]*?hasInputError = false;[\s\S]*?onDispose:\s*\(\)\s*=>\s*\{[\s\S]*?hasInputError = false;[\s\S]*?setStatus\(""\);/,
  );

  // Basics independent busy flags
  const baHtml = fs.readFileSync(path.join(MODEL_DIR, "basics", "index.html"), "utf8");
  assert.match(baHtml, /let crossBusy = false;/);
  assert.match(baHtml, /let calBusy = false;/);

  // Practical multiple upload + cancel + uploadSeq + renderSeq + readingFile + rollup + MD digest
  const prHtml = fs.readFileSync(path.join(MODEL_DIR, "practical", "index.html"), "utf8");
  assert.match(prHtml, /multiple/);
  assert.match(prHtml, /let uploadSeq = 0;/);
  assert.match(prHtml, /let renderSeq = 0;/);
  assert.match(prHtml, /let readingFile = false;/);
  assert.match(prHtml, /cancelBtn/);
  assert.match(prHtml, /csvColSelect/);
  assert.match(prHtml, /langRollupTbody/);
  assert.match(prHtml, /formatBatchMarkdownDigest/);
  assert.match(prHtml, /window\.addEventListener\("drop", clearBatchDragHover, true\)/);
  assert.match(prHtml, /window\.addEventListener\("dragend", clearBatchDragHover, true\)/);
  assert.match(
    prHtml,
    /dispose:\s*async\s*\(\)\s*=>\s*\{[\s\S]*?hasInputError = false;[\s\S]*?onDispose:\s*\(\)\s*=>\s*\{[\s\S]*?hasInputError = false;[\s\S]*?setStatus\(""\);/,
  );

  // Multi-model pack + group: false + label + Stage 2 literal modelId + getSnapshot() + s1ReleasedAt/s2ReleasedAt
  const mmHtml = fs.readFileSync(path.join(MODEL_DIR, "multi-model", "index.html"), "utf8");
  assert.match(mmHtml, /<div data-model-pack><\/div>/);
  assert.match(mmHtml, /class="stage-cards"/);
  assert.equal((mmHtml.match(/group:\s*false/g) || []).length, 2);
  assert.equal((mmHtml.match(/label:\s*"Stage [12]\s*·/g) || []).length, 2);
  assert.match(mmHtml, /modelId:\s*"Xenova\/nli-deberta-v3-xsmall"/);
  assert.match(mmHtml, /createModelPack\(/);
  assert.match(mmHtml, /mapNliClassProbabilities\(/);
  assert.match(mmHtml, /let s1ReleasedAt = -Infinity;/);
  assert.match(mmHtml, /let s2ReleasedAt = -Infinity;/);
  assert.match(mmHtml, /stage2Loader\.getSnapshot\?\.\(\)/);
  assert.match(mmHtml, /stage1Loader\.getSnapshot\?\.\(\)/);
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
    hfId: "lxyuan/distilbert-base-multilingual-cased-sentiments-student",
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
