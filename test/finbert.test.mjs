// Unit, FinBERT id2label schema, raw logit / temperature calibration, lexicon drift,
// RFC 4180 CSV (ragged-safe + auto-column picker), ticker rollup, OWASP formula-safe CSV + Markdown export,
// dynamic res.classNames NLI mapping, mocked worker FIFO/dispose, NON_LITERAL_STAGE_PATTERNS,
// and static-contract tests for models/finbert/.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import {
  ARCHITECTURE_STAGES,
  BASICS_CALIBRATION_PRESETS,
  BASICS_REGISTER_PAIRS,
  buildLeaveOneOutVariants,
  buildMaterialityAuditVerdict,
  COMBINED_SIZE_MB,
  computeFinancialLexiconDrift,
  computeLeaveOneOutAttribution,
  computeLogitMargin,
  csvCell,
  extractTickerTag,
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
  PRACTICAL_PRESETS,
  RISK_MATERIALITY_LABELS,
  softmaxLogits,
  STAGE2_LICENSE,
  STAGE2_MODEL_ID,
  STAGE2_SIZE_MB,
  summarizeSentimentIndex,
  summarizeTickerRollup,
  tokenizeWords,
  UPSTREAM_MODEL_ID,
  VOCAB_SIZE,
  WASM_DTYPE,
  WASM_SIZE_BYTES,
  WASM_SIZE_MB,
  WILD_STRESS_GROUPS,
} from "../models/finbert/finbert-core.mjs";
import { FinBertEngine, ZeroShotMaterialityClient } from "../models/finbert/finbert.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..");
const MODEL_DIR = path.join(ROOT, "models", "finbert");

// ── 1. Model Metadata & Exact Xenova/finbert config.json Schema ──────────────

test("model metadata and 3-class id2label schema match live Xenova/finbert config.json", () => {
  assert.equal(UPSTREAM_MODEL_ID, "ProsusAI/finbert");
  assert.equal(ONNX_MODEL_ID, "Xenova/finbert");
  assert.equal(MODEL_LICENSE, "CC-BY-NC-SA-4.0");
  assert.equal(WASM_DTYPE, "q8");
  assert.equal(WASM_SIZE_BYTES, 110_717_965);
  assert.equal(WASM_SIZE_MB, 110.72);
  assert.equal(MAX_SEQ_LEN, 512);
  assert.equal(VOCAB_SIZE, 30_522);
  assert.equal(STAGE2_MODEL_ID, "Xenova/nli-deberta-v3-xsmall");
  assert.equal(STAGE2_LICENSE, "Apache-2.0");
  assert.equal(STAGE2_SIZE_MB, 87.3);
  assert.equal(COMBINED_SIZE_MB, 198.02);
  assert.deepEqual(ID2LABEL, { 0: "positive", 1: "negative", 2: "neutral" });
  assert.deepEqual(LABEL_ORDER, ["positive", "neutral", "negative"]);
  assert.equal(ARCHITECTURE_STAGES.length, 4);
  assert.equal(OVERVIEW_PRESETS.length, 5);
  assert.equal(BASICS_CALIBRATION_PRESETS.length, 5);
  assert.equal(BASICS_REGISTER_PAIRS.length, 3);
  assert.equal(Object.keys(PRACTICAL_PRESETS).length, 3);
  assert.equal(WILD_STRESS_GROUPS.length, 6);
  assert.deepEqual(RISK_MATERIALITY_LABELS, [
    "Earnings & Guidance",
    "Credit & Liquidity Risk",
    "M&A & Restructuring",
    "Regulatory & Litigation",
    "Routine Disclosure",
  ]);
  assert.equal(MULTI_MODEL_PRESETS.length, 5);
});

// ── 2. Score Normalization, Raw Logits, Temperature Calibration & Drift ──────

test("normalizeScores maps {0:positive, 1:negative, 2:neutral}, computes logitMargin, and tracks NaNs", () => {
  const clean = normalizeScores(
    [
      { label: "positive", score: 0.6263 },
      { label: "neutral", score: 0.2450 },
      { label: "negative", score: 0.1287 },
    ],
    [0.872945, -0.709343, -0.065843],
  );
  assert.equal(clean.nanCount, 0);
  assert.equal(clean.topLabel, "positive");
  assert.ok(Math.abs(clean.netPolarity - (0.6263 - 0.1287)) < 1e-6);
  assert.ok(Math.abs(clean.logitMargin - (0.872945 - (-0.065843))) < 1e-6);
  assert.deepEqual(clean.rawLogits, {
    positive: 0.872945,
    negative: -0.709343,
    neutral: -0.065843,
  });

  // LABEL_0 -> positive, LABEL_1 -> negative, LABEL_2 -> neutral
  const mapped = normalizeScores([
    { label: "LABEL_0", score: 0.12 },
    { label: "LABEL_1", score: 0.81 },
    { label: "LABEL_2", score: Number.NaN },
  ]);
  assert.equal(mapped.nanCount, 1);
  assert.equal(mapped.topLabel, "negative");
  assert.equal(mapped.byLabel.positive, 0.12);
  assert.equal(mapped.byLabel.neutral, 0);
});

test("softmaxLogits temperature calibration and computeFinancialLexiconDrift behave accurately", () => {
  const raw = [0.872945, -0.709343, -0.065843];
  const t1 = softmaxLogits(raw, 1.0);
  const tCold = softmaxLogits(raw, 0.5);
  const tHot = softmaxLogits(raw, 2.5);

  assert.equal(t1.topLabel, "positive");
  assert.ok(tCold.topScore > t1.topScore);
  assert.ok(tHot.topScore < t1.topScore);
  assert.ok(tHot.entropyBits > t1.entropyBits);
  assert.ok(Math.abs(computeLogitMargin(raw) - (0.872945 - (-0.065843))) < 1e-6);

  const normNeg = normalizeScores([
    { label: "negative", score: 0.8878 },
    { label: "positive", score: 0.0884 },
    { label: "neutral", score: 0.0239 },
  ]);
  const drift = computeFinancialLexiconDrift(
    "Operating costs declined 12% while margin expanded.",
    normNeg,
  );
  assert.ok(drift.matchedInversionNouns.includes("costs"));
  assert.ok(drift.matchedPositive.includes("expanded"));
  assert.ok(drift.matchedNegative.includes("declined"));
  assert.ok(Math.abs(drift.polarityDrift) > 0.5);
  assert.equal(drift.divergenceFlag, true);
});

test("buildLeaveOneOutVariants, computeLeaveOneOutAttribution, and summarizeSentimentIndex work", () => {
  const headline = "Stocks rallied and pound gained";
  const words = tokenizeWords(headline);
  assert.equal(words.length, 5);
  const { variants } = buildLeaveOneOutVariants(headline);
  assert.equal(variants.length, 6);
  assert.equal(variants[0], headline);

  const base = normalizeScores([
    { label: "positive", score: 0.85 },
    { label: "neutral", score: 0.1 },
    { label: "negative", score: 0.05 },
  ]);
  const dropped = words.map((_, i) =>
    i === 1
      ? normalizeScores([
        { label: "positive", score: 0.35 },
        { label: "neutral", score: 0.5 },
        { label: "negative", score: 0.15 },
      ])
      : base
  );
  const attr = computeLeaveOneOutAttribution(words, base, dropped);
  assert.equal(attr.topPositive.word, "rallied");
  assert.ok(attr.items[1].deltaNet > 0.5);

  const summary = summarizeSentimentIndex([
    base,
    normalizeScores([
      { label: "negative", score: 0.85 },
      { label: "neutral", score: 0.1 },
      { label: "positive", score: 0.05 },
    ]),
  ]);
  assert.equal(summary.count, 2);
  assert.equal(summary.positiveCount, 1);
  assert.equal(summary.negativeCount, 1);
  assert.ok(summary.sentimentIndex > 45 && summary.sentimentIndex < 55);
});

// ── 3. RFC 4180 CSV, Ticker Rollup, OWASP CSV & Markdown Digest ──────────────

test("parseCsvRows, inspectCsvTable, parseBatchInput, summarizeTickerRollup, and OWASP CSV + Markdown export", () => {
  const raggedCsv = [
    "ticker,headline,note",
    'AAPL,"Services revenue climbed 14%, lifting margin",q3',
    'BA,"Net debt surged ""40%"" in Q3"',
  ].join("\n");

  const rows = parseCsvRows(raggedCsv);
  assert.equal(rows.length, 3);
  assert.deepEqual(normalizeCsvRow(rows[2], 3), ["BA", 'Net debt surged "40%" in Q3', ""]);

  const inspected = inspectCsvTable(raggedCsv);
  assert.equal(inspected.suggestedColIndex, 1);

  const parsedCsv = parseBatchInput(raggedCsv, "csv");
  assert.equal(parsedCsv.items.length, 2);
  assert.equal(parsedCsv.items[0].ticker, "AAPL");
  assert.equal(parsedCsv.items[1].ticker, "BA");

  assert.equal(extractTickerTag("$NVDA revenue rose 24%"), "NVDA");
  assert.equal(extractTickerTag("The firm (NASDAQ: MSFT) posted Q3."), "MSFT");
  assert.equal(extractTickerTag("Stocks rallied today."), "GENERAL");

  const parsedJson = parseBatchInput(
    JSON.stringify([{ ticker: "NVDA", headline: "Backlog jumped 35%." }]),
    "json",
  );
  assert.equal(parsedJson.items[0].ticker, "NVDA");
  assert.throws(() => parseBatchInput("{bad-json", "json"), /Invalid JSON/);
  assert.throws(() => parseBatchInput("only_header", "csv"), /at least 1 data row/);

  assert.equal(csvCell("=SUM(A1:A2)"), "'=SUM(A1:A2)");
  assert.equal(csvCell("+12%"), "'+12%");
  assert.equal(csvCell("-45%"), "'-45%");
  assert.equal(csvCell("@cmd"), "'@cmd");
  assert.equal(csvCell("  \t=1+1"), "'  \t=1+1");

  const emptyCsv = formatExportCsv([], ["ticker", "topLabel", "text"]);
  assert.equal(emptyCsv, "ticker,topLabel,text\r\n");

  const populatedCsv = formatExportCsv(
    [{ ticker: "AAPL", topLabel: "positive", text: '=HYPERLINK("x")' }],
    ["ticker", "topLabel", "text"],
  );
  assert.equal(populatedCsv, 'ticker,topLabel,text\r\nAAPL,positive,"\'=HYPERLINK(""x"")"\r\n');

  const rollup = summarizeTickerRollup([
    {
      ticker: "AAPL",
      topLabel: "positive",
      netPolarity: 0.8,
      logitMargin: 1.5,
      nanCount: 0,
      text: "AAPL beat",
    },
    {
      ticker: "AAPL",
      topLabel: "neutral",
      netPolarity: 0.0,
      logitMargin: 0.7,
      nanCount: 0,
      text: "AAPL 10-Q",
    },
  ]);
  assert.equal(rollup.length, 1);
  assert.equal(rollup[0].ticker, "AAPL");
  assert.equal(rollup[0].count, 2);
  assert.ok(Math.abs(rollup[0].meanLogitMargin - 1.1) < 1e-6);

  const md = formatBatchMarkdownDigest({
    summary: summarizeSentimentIndex([
      { topLabel: "positive", netPolarity: 0.8, entropyBits: 0.3, nanCount: 0 },
    ]),
    tickerRollup: rollup,
    rows: [{
      rowNumber: 1,
      ticker: "AAPL",
      topLabel: "positive",
      positive: 0.9,
      text: "AAPL beat",
    }],
  });
  assert.match(md, /ProsusAI\/finbert/);
  assert.match(md, /CC-BY-NC-SA-4\.0/);
  assert.match(md, /\| AAPL \| 2 \|/);
});

// ── 4. Dynamic res.classNames NLI Mapping & Materiality Audit Verdict ────────

test("mapNliClassProbabilities and buildMaterialityAuditVerdict handle dynamic NLI class order", () => {
  const mapped = mapNliClassProbabilities(
    [
      { label: "Credit & Liquidity Risk", logits: [-2.1, 3.2, -0.4], probs: [0.004, 0.968, 0.028] },
      { label: "Routine Disclosure", logits: [1.5, -1.2, 0.2], probs: [0.75, 0.05, 0.2] },
    ],
    ["contradiction", "entailment", "neutral"],
  );
  assert.equal(mapped.indices.entailment, 1);
  assert.equal(mapped.indices.neutral, 2);
  assert.equal(mapped.indices.contradiction, 0);
  assert.equal(mapped.rows[0].entailment, 0.968);

  const s1 = normalizeScores([
    { label: "negative", score: 0.91 },
    { label: "neutral", score: 0.05 },
    { label: "positive", score: 0.04 },
  ]);
  const verdict = buildMaterialityAuditVerdict(s1, [{
    label: "Credit & Liquidity Risk",
    score: 0.96,
  }]);
  assert.equal(verdict.polarity, "negative");
  assert.equal(verdict.riskCategory, "Credit & Liquidity Risk");
  assert.equal(verdict.materialityTier, "High Risk / Material");
  assert.equal(verdict.severity, "bad");
  assert.equal(formatSignedPts(-0.0001), "0.0 pts");
  assert.equal(formatSignedPts(0.999), "+99.9 pts");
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

test("FinBertEngine enforces coalesced load, strict FIFO serialization, fatal teardown, and err.isDisposed", async () => {
  const { spawned, factory } = createMockWorkerFactory();
  const engine = new FinBertEngine({ workerFactory: factory });

  const l1 = engine.load();
  const l2 = engine.load();
  assert.equal(spawned.length, 1);
  assert.equal(spawned[0].posted.filter((m) => m.type === "load").length, 1);

  spawned[0].emit("message", {
    data: { type: "ready", device: "wasm", dtype: "q8", sizeMB: 110.72 },
  });
  const [i1, i2] = await Promise.all([l1, l2]);
  assert.equal(i1.dtype, "q8");
  assert.equal(i2.sizeMB, 110.72);

  const p1 = engine.classify("Stocks rallied.");
  const p2 = engine.classify("Debt surged.");
  assert.equal(spawned[0].posted.filter((m) => m.type === "classify").length, 1);

  const firstId = spawned[0].posted.find((m) => m.type === "classify").id;
  spawned[0].emit("message", {
    data: {
      type: "result",
      id: firstId,
      topLabel: "positive",
      topScore: 0.9,
      byLabel: { positive: 0.9, neutral: 0.06, negative: 0.04 },
      netPolarity: 0.86,
      entropyBits: 0.56,
      nanCount: 0,
      tokenCount: 5,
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

test("ZeroShotMaterialityClient enforces strict FIFO serialization and err.isDisposed on dispose()", async () => {
  const { spawned, factory } = createMockWorkerFactory();
  const client = new ZeroShotMaterialityClient({ workerFactory: factory });

  const loadP = client.load();
  spawned[0].emit("message", { data: { type: "ready", device: "wasm" } });
  await loadP;

  const r1 = client.classify("Headline 1", RISK_MATERIALITY_LABELS, false);
  const r2 = client.classify("Headline 2", RISK_MATERIALITY_LABELS, false);
  assert.equal(spawned[0].posted.filter((m) => m.type === "run").length, 1);

  const id1 = spawned[0].posted.find((m) => m.type === "run").id;
  spawned[0].emit("message", {
    data: {
      type: "result",
      id: id1,
      scored: [{ label: "Earnings & Guidance", score: 0.9 }],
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
    "Zero bundled media files allowed",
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
  assert.match(workerSrc, /pipeline\(\s*"text-classification",\s*"Xenova\/finbert"/);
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
  const clientSrc = fs.readFileSync(path.join(MODEL_DIR, "finbert.js"), "utf8");
  assert.match(clientSrc, /new URL\("\.\.\/zero-shot-text\/worker\.js",\s*import\.meta\.url\)/);
  assert.match(clientSrc, /err\.isDisposed = true/);

  const routes = [
    { rel: "models/finbert/index.html", canonical: "https://webai.show/models/finbert/" },
    {
      rel: "models/finbert/basics/index.html",
      canonical: "https://webai.show/models/finbert/basics/",
    },
    {
      rel: "models/finbert/practical/index.html",
      canonical: "https://webai.show/models/finbert/practical/",
    },
    { rel: "models/finbert/wild/index.html", canonical: "https://webai.show/models/finbert/wild/" },
    {
      rel: "models/finbert/multi-model/index.html",
      canonical: "https://webai.show/models/finbert/multi-model/",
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
    assert.match(html, /modelId:\s*"Xenova\/finbert"/, `${rel} missing literal ONNX modelId`);
    assert.match(html, /CC-BY-NC-SA-4\.0/, `${rel} must disclose CC-BY-NC-SA-4.0`);
    assert.match(html, /NOT financial/i, `${rel} must include educational non-advice disclaimer`);
    assert.match(html, /details class="show-code"/, `${rel} missing Show the code`);
    assert.match(html, /pagehide/, `${rel} missing pagehide cleanup`);
    assert.match(html, /isDisposed/, `${rel} must suppress err.isDisposed`);
  }

  // Overview & Practical upload finally syncControls() checks
  const ovHtml = fs.readFileSync(path.join(MODEL_DIR, "index.html"), "utf8");
  assert.match(ovHtml, /readingFile = false;\s*syncControls\(\);/);

  // Practical multiple file upload + cancel + rollup + syncControls()
  const prHtml = fs.readFileSync(path.join(MODEL_DIR, "practical", "index.html"), "utf8");
  assert.match(prHtml, /id="bulkFile"[\s\S]*?\bmultiple\b/);
  assert.match(prHtml, /cancelBtn/);
  assert.match(prHtml, /tickerRollupTbody/);
  assert.match(prHtml, /exportMdBtn/);
  assert.match(prHtml, /readingFile = false;\s*syncControls\(\);/);

  // Wild mid-suite Cancel check
  const wiHtml = fs.readFileSync(path.join(MODEL_DIR, "wild", "index.html"), "utf8");
  assert.match(wiHtml, /id="cancelSuiteBtn"/);
  assert.match(wiHtml, /cancelSuiteBtn\.disabled = !suiteBusy/);
  assert.match(wiHtml, /exportWildBtn\.disabled = !wildSnapshot \|\| busy/);
  assert.match(wiHtml, /resetSuiteDisplay\(\)/);

  // Multi-model pack + group: false + label + Stage 2 literal modelId + sibling/error guards
  const mmHtml = fs.readFileSync(path.join(MODEL_DIR, "multi-model", "index.html"), "utf8");
  assert.match(mmHtml, /<div data-model-pack><\/div>/);
  assert.equal((mmHtml.match(/group:\s*false/g) || []).length, 2);
  assert.equal((mmHtml.match(/label:\s*"Stage [12]\s*·/g) || []).length, 2);
  assert.match(mmHtml, /modelId:\s*"Xenova\/nli-deberta-v3-xsmall"/);
  assert.match(mmHtml, /createModelPack\(/);
  assert.match(mmHtml, /mapNliClassProbabilities\(/);
  assert.match(mmHtml, /let s1ReleasedAt = -Infinity;/);
  assert.match(mmHtml, /let s2ReleasedAt = -Infinity;/);
  assert.match(mmHtml, /getSnapshot\?\.\(\)/);
  assert.match(mmHtml, /snap\?\.operation === "releasing"/);
  assert.match(mmHtml, /snap\?\.operation === "clearing"/);
  assert.match(mmHtml, /hadError = true;\s*pendingStage2Run = false;/);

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
    hfId: "ProsusAI/finbert",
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
