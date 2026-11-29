// Unit, 3-class Financial PhraseBank schema, Leave-One-Out attribution, RFC 4180 CSV
// (ragged-safe + auto-column picker), formula-safe CSV export, dynamic res.classNames NLI mapping,
// mocked worker FIFO/dispose, NON_LITERAL_STAGE_PATTERNS, and static-contract tests for
// models/distilroberta-finetuned-financial-news-sentiment-analysis/.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import {
  buildLeaveOneOutVariants,
  buildTriageVerdict,
  COMBINED_SIZE_MB,
  computeLeaveOneOutAttribution,
  csvCell,
  EVENT_CATEGORIES,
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
  POLARITY_INVERSION_PAIRS,
  STAGE2_LICENSE,
  STAGE2_MODEL_ID,
  STAGE2_SIZE_MB,
  summarizeSentimentIndex,
  tokenizeWords,
  UPSTREAM_MODEL_ID,
  WASM_DTYPE,
  WASM_SIZE_BYTES,
  WASM_SIZE_MB,
  WILD_STRESS_GROUPS,
} from "../models/distilroberta-finetuned-financial-news-sentiment-analysis/fin-news-core.mjs";
import {
  FinNewsSentimentEngine,
  ZeroShotEventClient,
} from "../models/distilroberta-finetuned-financial-news-sentiment-analysis/fin-news.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..");
const MODEL_DIR = path.join(
  ROOT,
  "models",
  "distilroberta-finetuned-financial-news-sentiment-analysis",
);

// ── 1. Model Metadata & Exact Financial PhraseBank Schema ────────────────────

test("model metadata and 3-class id2label schema match Hugging Face config.json", () => {
  assert.equal(
    UPSTREAM_MODEL_ID,
    "mrm8488/distilroberta-finetuned-financial-news-sentiment-analysis",
  );
  assert.equal(
    ONNX_MODEL_ID,
    "Xenova/distilroberta-finetuned-financial-news-sentiment-analysis",
  );
  assert.equal(MODEL_LICENSE, "Apache-2.0");
  assert.equal(WASM_DTYPE, "q8");
  assert.equal(WASM_SIZE_BYTES, 82_763_251);
  assert.equal(WASM_SIZE_MB, 82.76);
  assert.equal(MAX_SEQ_LEN, 512);
  assert.equal(STAGE2_MODEL_ID, "Xenova/nli-deberta-v3-xsmall");
  assert.equal(STAGE2_LICENSE, "Apache-2.0");
  assert.equal(STAGE2_SIZE_MB, 87.3);
  assert.equal(COMBINED_SIZE_MB, 170.06);
  assert.deepEqual(ID2LABEL, { 0: "negative", 1: "neutral", 2: "positive" });
  assert.deepEqual(LABEL_ORDER, ["positive", "neutral", "negative"]);
  assert.equal(OVERVIEW_PRESETS.length, 5);
  assert.equal(POLARITY_INVERSION_PAIRS.length, 3);
  assert.equal(WILD_STRESS_GROUPS.length, 4);
  assert.deepEqual(EVENT_CATEGORIES, [
    "Earnings",
    "M&A",
    "Guidance",
    "Regulatory",
    "Supply Chain",
  ]);
  assert.equal(MULTI_MODEL_PRESETS.length, 5);
});

// ── 2. Score Normalization, Real nanCount & Leave-One-Out Attribution ────────

test("normalizeScores computes net polarity, Shannon entropy, LABEL_n mapping, and real nanCount", () => {
  const clean = normalizeScores([
    { label: "positive", score: 0.91 },
    { label: "neutral", score: 0.06 },
    { label: "negative", score: 0.03 },
  ]);
  assert.equal(clean.nanCount, 0);
  assert.equal(clean.topLabel, "positive");
  assert.ok(Math.abs(clean.netPolarity - 0.88) < 1e-6);
  assert.ok(clean.entropyBits > 0 && clean.entropyBits < 0.6);

  const mapped = normalizeScores([
    { label: "LABEL_0", score: 0.8 },
    { label: "LABEL_1", score: Number.NaN },
    { label: "LABEL_2", score: 0.1 },
  ]);
  assert.equal(mapped.nanCount, 1);
  assert.equal(mapped.topLabel, "negative");
  assert.equal(mapped.byLabel.neutral, 0);
});

test("buildLeaveOneOutVariants, computeLeaveOneOutAttribution, and summarizeSentimentIndex work accurately", () => {
  const headline = "Operating costs fell 12% while margin expanded";
  const words = tokenizeWords(headline);
  assert.equal(words.length, 7);
  const { variants } = buildLeaveOneOutVariants(headline);
  assert.equal(variants.length, 8);
  assert.equal(variants[0], headline);
  assert.equal(variants[2], "Operating fell 12% while margin expanded");

  const baseline = normalizeScores([
    { label: "positive", score: 0.92 },
    { label: "neutral", score: 0.05 },
    { label: "negative", score: 0.03 },
  ]);
  const variantNorms = words.map((_, i) =>
    i === 2 // dropping "fell" drops positive sharply
      ? normalizeScores([
        { label: "positive", score: 0.35 },
        { label: "neutral", score: 0.5 },
        { label: "negative", score: 0.15 },
      ])
      : baseline
  );
  const attr = computeLeaveOneOutAttribution(words, baseline, variantNorms);
  assert.equal(attr.topPositive.word, "fell");
  assert.equal(attr.items[2].direction, "positive");
  assert.ok(attr.items[2].deltaNet > 0.6);

  const summary = summarizeSentimentIndex([
    baseline,
    normalizeScores([
      { label: "negative", score: 0.9 },
      { label: "neutral", score: 0.07 },
      { label: "positive", score: 0.03 },
    ]),
  ]);
  assert.equal(summary.count, 2);
  assert.equal(summary.positiveCount, 1);
  assert.equal(summary.negativeCount, 1);
  assert.ok(summary.sentimentIndex > 45 && summary.sentimentIndex < 55);
});

// ── 3. RFC 4180 Ragged CSV, Column Picker, Batch Parsers & Formula-Safe CSV ──

test("parseCsvRows, inspectCsvTable, parseBatchInput, and formula-safe formatExportCsv handle edge cases", () => {
  const raggedCsv = [
    "ticker,headline,note",
    'ACME,"Operating costs fell 12%, lifting margin",q3',
    'FINX,"Net debt surged ""40%"" in Q3"', // ragged: missing 3rd cell
  ].join("\n");

  const rows = parseCsvRows(raggedCsv);
  assert.equal(rows.length, 3);
  assert.deepEqual(normalizeCsvRow(rows[2], 3), ["FINX", 'Net debt surged "40%" in Q3', ""]);

  const inspected = inspectCsvTable(raggedCsv);
  assert.equal(inspected.suggestedColIndex, 1);

  const parsedCsv = parseBatchInput(raggedCsv, "csv");
  assert.equal(parsedCsv.items.length, 2);
  assert.equal(parsedCsv.items[0].text, "Operating costs fell 12%, lifting margin");
  assert.equal(parsedCsv.items[1].text, 'Net debt surged "40%" in Q3');

  const parsedJson = parseBatchInput(
    JSON.stringify([{ ticker: "NV", headline: "Margin beat consensus." }]),
    "json",
  );
  assert.equal(parsedJson.items[0].text, "Margin beat consensus.");
  assert.throws(() => parseBatchInput("{bad-json", "json"), /Invalid JSON/);
  assert.throws(() => parseBatchInput("only_header", "csv"), /at least 1 data row/);

  assert.equal(csvCell("=SUM(A1:A2)"), "'=SUM(A1:A2)");
  assert.equal(csvCell("+12%"), "'+12%");
  assert.equal(csvCell("-45%"), "'-45%");
  assert.equal(csvCell("@cmd"), "'@cmd");
  assert.equal(csvCell("  \t=1+1"), "'  \t=1+1");

  const emptyCsv = formatExportCsv([], ["label", "polarity", "text"]);
  assert.equal(emptyCsv, "label,polarity,text\r\n");

  const populatedCsv = formatExportCsv(
    [{ label: "Test", polarity: "positive", text: '=HYPERLINK("x")' }],
    ["label", "polarity", "text"],
  );
  assert.equal(populatedCsv, 'label,polarity,text\r\nTest,positive,"\'=HYPERLINK(""x"")"\r\n');
});

// ── 4. Dynamic res.classNames NLI Mapping & Polarity x Event Verdict ──────────

test("mapNliClassProbabilities maps DeBERTa-v3 [contradiction, entailment, neutral] dynamically", () => {
  const mapped = mapNliClassProbabilities(
    [
      { label: "Earnings", logits: [-2.1, 3.2, -0.4], probs: [0.004, 0.968, 0.028] },
      { label: "M&A", logits: [1.5, -1.2, 0.2], probs: [0.75, 0.05, 0.2] },
    ],
    ["contradiction", "entailment", "neutral"],
  );
  assert.equal(mapped.indices.entailment, 1);
  assert.equal(mapped.indices.neutral, 2);
  assert.equal(mapped.indices.contradiction, 0);
  assert.equal(mapped.rows[0].entailment, 0.968);
  assert.equal(mapped.rows[0].neutral, 0.028);

  const s1 = normalizeScores([
    { label: "positive", score: 0.94 },
    { label: "neutral", score: 0.04 },
    { label: "negative", score: 0.02 },
  ]);
  const verdict = buildTriageVerdict(s1, [{ label: "Earnings", score: 0.96 }]);
  assert.equal(verdict.polarity, "positive");
  assert.equal(verdict.eventCategory, "Earnings");
  assert.equal(verdict.severity, "good");
  assert.equal(formatSignedPts(-0.0001), "0.0 pts");
  assert.equal(formatSignedPts(0.999), "+99.9 pts");
  assert.equal(formatSignedPts(-0.998), "-99.8 pts");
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

test("FinNewsSentimentEngine enforces coalesced load, strict FIFO serialization, fatal teardown, and err.isDisposed", async () => {
  const { spawned, factory } = createMockWorkerFactory();
  const engine = new FinNewsSentimentEngine({ workerFactory: factory });

  const l1 = engine.load();
  const l2 = engine.load();
  assert.equal(spawned.length, 1);
  assert.equal(spawned[0].posted.filter((m) => m.type === "load").length, 1);

  spawned[0].emit("message", {
    data: { type: "ready", device: "wasm", dtype: "q8", sizeMB: 82.76 },
  });
  const [i1, i2] = await Promise.all([l1, l2]);
  assert.equal(i1.dtype, "q8");
  assert.equal(i2.sizeMB, 82.76);

  const p1 = engine.classify("Costs fell 12%.");
  const p2 = engine.classify("Debt surged 40%.");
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
      tokenCount: 6,
      ms: 48,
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

test("ZeroShotEventClient enforces strict FIFO serialization and err.isDisposed on dispose()", async () => {
  const { spawned, factory } = createMockWorkerFactory();
  const client = new ZeroShotEventClient({ workerFactory: factory });

  const loadP = client.load();
  spawned[0].emit("message", { data: { type: "ready", device: "wasm" } });
  await loadP;

  const r1 = client.classify("Headline 1", ["Earnings", "M&A"], false);
  const r2 = client.classify("Headline 2", ["Earnings", "M&A"], false);
  assert.equal(spawned[0].posted.filter((m) => m.type === "run").length, 1);

  const id1 = spawned[0].posted.find((m) => m.type === "run").id;
  spawned[0].emit("message", {
    data: {
      type: "result",
      id: id1,
      scored: [{ label: "Earnings", score: 0.9 }],
      nli: [],
      classNames: ["contradiction", "entailment", "neutral"],
      ms: 95,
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
    /pipeline\(\s*"text-classification",\s*"Xenova\/distilroberta-finetuned-financial-news-sentiment-analysis"/,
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
  const clientSrc = fs.readFileSync(path.join(MODEL_DIR, "fin-news.js"), "utf8");
  assert.match(
    clientSrc,
    /new URL\("\.\.\/zero-shot-text\/worker\.js",\s*import\.meta\.url\)/,
  );
  assert.match(clientSrc, /err\.isDisposed = true/);

  const routes = [
    {
      rel: "models/distilroberta-finetuned-financial-news-sentiment-analysis/index.html",
      canonical:
        "https://webai.show/models/distilroberta-finetuned-financial-news-sentiment-analysis/",
    },
    {
      rel: "models/distilroberta-finetuned-financial-news-sentiment-analysis/basics/index.html",
      canonical:
        "https://webai.show/models/distilroberta-finetuned-financial-news-sentiment-analysis/basics/",
    },
    {
      rel: "models/distilroberta-finetuned-financial-news-sentiment-analysis/practical/index.html",
      canonical:
        "https://webai.show/models/distilroberta-finetuned-financial-news-sentiment-analysis/practical/",
    },
    {
      rel: "models/distilroberta-finetuned-financial-news-sentiment-analysis/wild/index.html",
      canonical:
        "https://webai.show/models/distilroberta-finetuned-financial-news-sentiment-analysis/wild/",
    },
    {
      rel:
        "models/distilroberta-finetuned-financial-news-sentiment-analysis/multi-model/index.html",
      canonical:
        "https://webai.show/models/distilroberta-finetuned-financial-news-sentiment-analysis/multi-model/",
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
      /modelId:\s*"Xenova\/distilroberta-finetuned-financial-news-sentiment-analysis"/,
      `${rel} missing literal ONNX modelId`,
    );
    assert.match(html, /Apache-2\.0/, `${rel} must disclose Apache-2.0`);
    assert.match(html, /NOT financial/i, `${rel} must include educational non-advice disclaimer`);
    assert.match(html, /details class="show-code"/, `${rel} missing Show the code`);
    assert.match(html, /pagehide/, `${rel} missing pagehide cleanup`);
    assert.match(html, /isDisposed/, `${rel} must suppress err.isDisposed`);
  }

  // Overview drag/drop + paste + readingFile + onDispose checks
  const ovHtml = fs.readFileSync(path.join(MODEL_DIR, "index.html"), "utf8");
  assert.match(ovHtml, /e\.preventDefault\(\)/);
  assert.doesNotMatch(ovHtml, /\.stopPropagation\s*\(/);
  assert.match(ovHtml, /if \(e\.defaultPrevented \|\| busy\) return;/);
  assert.match(ovHtml, /let readingFile = false;/);
  assert.match(ovHtml, /if \(!hasUploadError && !readingFile\) runClassify\(\);/);
  assert.match(ovHtml, /if \(!dropzone\.contains\(e\.relatedTarget\)\)/);
  assert.match(ovHtml, /window\.addEventListener\("drop", clearDragHover, true\)/);
  assert.match(ovHtml, /window\.addEventListener\("dragend", clearDragHover, true\)/);
  assert.match(
    ovHtml,
    /dispose:\s*async\s*\(\)\s*=>\s*\{[\s\S]*?hasUploadError = false;[\s\S]*?onDispose:\s*\(\)\s*=>\s*\{[\s\S]*?hasUploadError = false;[\s\S]*?setStatus\(""\);/,
  );

  // Practical cancel + uploadSeq + renderSeq + readingFile + capture cleanup checks
  const prHtml = fs.readFileSync(path.join(MODEL_DIR, "practical", "index.html"), "utf8");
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
  assert.match(prHtml, /if \(!hasUploadError && !readingFile\) runSequentialBatch\(\);/);

  // Multi-model pack + group: false + label + Stage 2 literal modelId + race/release checks
  const mmHtml = fs.readFileSync(path.join(MODEL_DIR, "multi-model", "index.html"), "utf8");
  assert.match(mmHtml, /<div data-model-pack><\/div>/);
  assert.equal((mmHtml.match(/group:\s*false/g) || []).length, 2);
  assert.equal((mmHtml.match(/label:\s*"Stage [12]\s*·/g) || []).length, 2);
  assert.match(mmHtml, /modelId:\s*"Xenova\/nli-deberta-v3-xsmall"/);
  assert.match(mmHtml, /createModelPack\(/);
  assert.match(mmHtml, /mapNliClassProbabilities\(/);
  assert.match(mmHtml, /let stage1Released = false;/);
  assert.match(mmHtml, /let stage2Released = false;/);
  assert.match(mmHtml, /pendingStage2Run/);
  assert.match(
    mmHtml,
    /mmInput\.addEventListener\("input",[\s\S]*?stage1Busy = false;[\s\S]*?stage2Busy = false;/,
  );
  assert.match(
    mmHtml,
    /mmLabels\.addEventListener\("input",[\s\S]*?stage2Busy = false;/,
  );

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
    hfId: "mrm8488/distilroberta-finetuned-financial-news-sentiment-analysis",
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
