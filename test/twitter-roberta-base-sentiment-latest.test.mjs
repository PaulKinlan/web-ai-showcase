// Unit, CardiffNLP @user/http preprocessing, 3-class normalization, barycentric simplex,
// ragged-CSV + column picker, formula-safe export (incl. 0-row headers), dynamic NLI mapping,
// 3x5 Sentiment x Topic matrix, worker lifecycle/FIFO, STAGE_PATTERNS / NON_LITERAL_STAGE_PATTERNS,
// CSS token hygiene, Show the code bounds, and conformance/critique schema tests
// for models/twitter-roberta-base-sentiment-latest/.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import {
  BASICS_PRESETS,
  buildAblationVariants,
  classifySentimentTopicMatrix,
  COMBINED_SIZE_MB,
  csvCell,
  detectTextColumn,
  formatExportCsv,
  formatExportJson,
  ID2LABEL,
  LABEL_ORDER,
  LOADED_MODEL_ID,
  mapNliClassProbabilities,
  MODEL_LICENSE,
  MULTI_MODEL_PRESETS,
  normalizeCsvRow,
  normalizeSentimentScores,
  OVERVIEW_PRESETS,
  parseCsvRows,
  parseFeedInput,
  PIPELINE_TASK,
  PRACTICAL_PRESETS,
  preprocessTwitterText,
  simplexToBarycentric,
  STAGE2_MODEL_ID,
  STAGE2_SIZE_MB,
  summarizeFeed,
  TOPIC_CANDIDATE_LABELS,
  UPSTREAM_MODEL_ID,
  WASM_DTYPE,
  WASM_SIZE_BYTES,
  WASM_SIZE_MB,
  WILD_EMOJI_FLIP_VARIANTS,
  WILD_NEGATION_PAIRS,
  WILD_SARCASM_PRESETS,
} from "../models/twitter-roberta-base-sentiment-latest/twitter-roberta-core.mjs";
import {
  TwitterRobertaEngine,
  ZeroShotTopicClient,
} from "../models/twitter-roberta-base-sentiment-latest/twitter-roberta.js";
import { computeSuiteHash, validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..");
const MODEL_DIR = path.join(ROOT, "models", "twitter-roberta-base-sentiment-latest");

// ── 1. Model Metadata & Exact 3-Class Contract ───────────────────────────────

test("model metadata and 3-class id2label schema match CardiffNLP / Xenova config.json", () => {
  assert.equal(UPSTREAM_MODEL_ID, "cardiffnlp/twitter-roberta-base-sentiment-latest");
  assert.equal(LOADED_MODEL_ID, "Xenova/twitter-roberta-base-sentiment-latest");
  assert.equal(MODEL_LICENSE, "CC-BY-4.0");
  assert.equal(PIPELINE_TASK, "text-classification");
  assert.equal(WASM_DTYPE, "q8");
  assert.equal(WASM_SIZE_BYTES, 125_905_426);
  assert.equal(WASM_SIZE_MB, 125.91);
  assert.equal(STAGE2_MODEL_ID, "Xenova/nli-deberta-v3-xsmall");
  assert.equal(STAGE2_SIZE_MB, 87.3);
  assert.ok(Math.abs(COMBINED_SIZE_MB - 213.21) < 0.01);

  assert.deepEqual(ID2LABEL, {
    0: "negative",
    1: "neutral",
    2: "positive",
  });
  assert.deepEqual(LABEL_ORDER, ["negative", "neutral", "positive"]);
  assert.equal(OVERVIEW_PRESETS.length, 5);
  assert.equal(BASICS_PRESETS.length, 3);
  assert.equal(PRACTICAL_PRESETS.length, 3);
  assert.equal(WILD_SARCASM_PRESETS.length, 4);
  assert.equal(WILD_EMOJI_FLIP_VARIANTS.length, 7);
  assert.equal(WILD_NEGATION_PAIRS.length, 4);
  assert.equal(MULTI_MODEL_PRESETS.length, 5);
  assert.deepEqual(TOPIC_CANDIDATE_LABELS, [
    "Bug Report",
    "Feature Request",
    "Pricing",
    "Praise",
    "Outage",
  ]);
});

// ── 2. CardiffNLP @user / http Preprocessing & 3-Class Normalization ─────────

test("preprocessTwitterText normalizes @handles and URLs while preserving standalone @ and normal words", () => {
  const res = preprocessTwitterText(
    "@devteam shipped v3.0! Check https://webai.show/launch and http://status.example @ home (httpie)",
  );
  assert.equal(
    res.normalizedText,
    "@user shipped v3.0! Check http and http @ home (httpie)",
  );
  assert.equal(res.mentionCount, 1);
  assert.equal(res.urlCount, 2);
  assert.equal(res.changed, true);

  const empty = preprocessTwitterText("");
  assert.equal(empty.normalizedText, "");
  assert.equal(empty.changed, false);
});

test("normalizeSentimentScores computes exact 3-class probabilities, polarity, Shannon entropy, and NaN count", () => {
  const pos = normalizeSentimentScores([
    { label: "positive", score: 0.92 },
    { label: "neutral", score: 0.06 },
    { label: "negative", score: 0.02 },
  ]);
  assert.equal(pos.topLabel, "positive");
  assert.equal(pos.nanCount, 0);
  assert.ok(Math.abs(pos.netPolarity - 0.9) < 1e-9);
  assert.ok(pos.entropyBits > 0 && pos.entropyBits < 1);

  const uniform = normalizeSentimentScores([
    { label: "negative", score: 1 / 3 },
    { label: "neutral", score: 1 / 3 },
    { label: "positive", score: 1 / 3 },
  ]);
  assert.ok(Math.abs(uniform.netPolarity) < 1e-9);
  assert.ok(Math.abs(uniform.entropyBits - Math.log2(3)) < 1e-6);

  const withNan = normalizeSentimentScores([
    { label: "negative", score: Number.NaN },
    { label: "neutral", score: 0.7 },
    { label: "positive", score: 0.3 },
  ]);
  assert.equal(withNan.nanCount, 1);
  assert.equal(withNan.byLabel.negative, 0);
});

// ── 3. Basics: Ablation Variants & Barycentric Simplex Geometry ──────────────

test("buildAblationVariants strips emojis/hashtags cleanly and simplexToBarycentric stays inside triangle", () => {
  const vars = buildAblationVariants("@team Amazing release!! 🔥❤️ #WebAI https://webai.show");
  assert.equal(vars.length, 5);
  assert.equal(vars[1].text, "@user Amazing release!! 🔥❤️ #WebAI http");
  assert.equal(vars[2].text, "@user Amazing release!! #WebAI http");
  assert.equal(vars[3].text, "@user Amazing release!! 🔥❤️ http");
  assert.equal(vars[4].text, "@user Amazing release!! http");

  const ptNeu = simplexToBarycentric({ negative: 0, neutral: 1, positive: 0 }, 300, 260, 34);
  assert.ok(Math.abs(ptNeu.x - ptNeu.vertices.neutral.x) < 1e-6);
  assert.ok(Math.abs(ptNeu.y - ptNeu.vertices.neutral.y) < 1e-6);

  const ptCenter = simplexToBarycentric(
    { negative: 1 / 3, neutral: 1 / 3, positive: 1 / 3 },
    300,
    260,
    34,
  );
  assert.ok(ptCenter.x > ptCenter.vertices.negative.x);
  assert.ok(ptCenter.x < ptCenter.vertices.positive.x);
  assert.ok(ptCenter.y > ptCenter.vertices.neutral.y);
  assert.ok(ptCenter.y < ptCenter.vertices.negative.y);
});

// ── 4. Practical: RFC 4180 CSV, Auto-Column Picker, JSON/TXT & Formula Safety ─

test("parseCsvRows, detectTextColumn, parseFeedInput, summarizeFeed, and formula-safe CSV export", () => {
  const raggedCsv =
    'author,channel,post_text\r\nMaya,@launch,"Awesome, ""fast"" demo!"\r\nLiam,@ops\r\nDev,@sec,"=HYPERLINK(""https://evil.test"")",EXTRA\r\n';
  const rows = parseCsvRows(raggedCsv);
  assert.equal(rows.length, 4);
  assert.deepEqual(normalizeCsvRow(rows[2], 3), ["Liam", "@ops", ""]);
  assert.equal(detectTextColumn(rows[0], rows.slice(1)), 2);

  const parsedCsv = parseFeedInput(raggedCsv, { format: "csv" });
  assert.equal(parsedCsv.format, "csv");
  assert.equal(parsedCsv.selectedColumn, 2);
  assert.equal(parsedCsv.records.length, 2);
  assert.equal(parsedCsv.records[0].text, 'Awesome, "fast" demo!');
  assert.equal(parsedCsv.records[1].text, '=HYPERLINK("https://evil.test")');

  const parsedCol0 = parseFeedInput(raggedCsv, { format: "csv", selectedColumn: 0 });
  assert.equal(parsedCol0.selectedColumn, 0);
  assert.equal(parsedCol0.records.length, 3);
  assert.equal(parsedCol0.records[1].text, "Liam");

  const parsedJson = parseFeedInput(
    JSON.stringify([{ author: "A", text: "Great!" }, "Second post"]),
  );
  assert.equal(parsedJson.format, "json");
  assert.equal(parsedJson.records.length, 2);

  // Formula-injection neutralization incl. leading whitespace/tab
  assert.equal(csvCell("=SUM(A1:A2)"), "'=SUM(A1:A2)");
  assert.equal(csvCell("  =cmd"), "'  =cmd");
  assert.equal(csvCell("\t+123"), "'\t+123");
  assert.equal(csvCell("-42"), "'-42");
  assert.equal(csvCell("@mention"), "'@mention");

  // Explicit header row even on 0 rows
  const zeroCsv = formatExportCsv([], ["id", "author", "topLabel"]);
  assert.equal(zeroCsv, "id,author,topLabel\r\n");

  const summary = summarizeFeed([
    { topLabel: "positive", netPolarity: 0.9, nanCount: 0 },
    { topLabel: "positive", netPolarity: 0.8, nanCount: 0 },
    { topLabel: "negative", netPolarity: -0.7, nanCount: 0 },
    { topLabel: "neutral", netPolarity: 0.0, nanCount: 1 },
  ]);
  assert.equal(summary.total, 4);
  assert.equal(summary.netSentimentScore, 25); // (2 - 1) / 4 * 100
  assert.equal(summary.nanTotal, 1);
  assert.ok(formatExportJson({ ok: true }).includes('"ok": true'));
});

// ── 5. Multi-Model: Dynamic res.classNames & 3x5 Sentiment x Topic Matrix ────

test("mapNliClassProbabilities resolves DeBERTa-v3 [contradiction, entailment, neutral] and 3x5 matrix routes accurately", () => {
  const mapped = mapNliClassProbabilities(
    [{ label: "Outage", probs: [0.02, 0.93, 0.05], logits: [-2.0, 3.1, -0.8] }],
    ["contradiction", "entailment", "neutral"],
  );
  assert.deepEqual(mapped.indices, { contradiction: 0, entailment: 1, neutral: 2 });
  assert.equal(mapped.rows[0].entailment, 0.93);
  assert.equal(mapped.rows[0].neutral, 0.05);
  assert.equal(mapped.rows[0].contradiction, 0.02);

  const negS1 = normalizeSentimentScores([
    { label: "negative", score: 0.94 },
    { label: "neutral", score: 0.05 },
    { label: "positive", score: 0.01 },
  ]);
  const posS1 = normalizeSentimentScores([
    { label: "positive", score: 0.96 },
    { label: "neutral", score: 0.03 },
    { label: "negative", score: 0.01 },
  ]);

  const negOutage = classifySentimentTopicMatrix(negS1, [{ label: "Outage", score: 0.91 }]);
  assert.equal(negOutage.severity, "bad");
  assert.equal(negOutage.cellKey, "negative::Outage");

  const negPraiseSarcasm = classifySentimentTopicMatrix(negS1, [{ label: "Praise", score: 0.65 }]);
  assert.equal(negPraiseSarcasm.severity, "warn");
  assert.match(negPraiseSarcasm.action, /sarcastic/i);

  const posPraise = classifySentimentTopicMatrix(posS1, [{ label: "Praise", score: 0.89 }]);
  assert.equal(posPraise.severity, "good");
});

// ── 6. Mocked Worker Clients: FIFO, Coalesced Load, Fatal Teardown & isDisposed ─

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

test("TwitterRobertaEngine & ZeroShotTopicClient enforce FIFO, coalesced load, teardown, and err.isDisposed", async () => {
  const { spawned, factory } = createMockWorkerFactory();
  const engine = new TwitterRobertaEngine({ workerFactory: factory });

  const l1 = engine.load();
  const l2 = engine.load();
  assert.equal(spawned.length, 1);
  assert.equal(spawned[0].posted.filter((m) => m.type === "load").length, 1);

  spawned[0].emit("message", {
    data: { type: "ready", device: "wasm", dtype: "q8", sizeMB: 125.91 },
  });
  const [i1, i2] = await Promise.all([l1, l2]);
  assert.equal(i1.dtype, "q8");
  assert.equal(i2.sizeMB, 125.91);

  const p1 = engine.classify("Love this! 🔥");
  const p2 = engine.classify("Hate this 😡");
  assert.equal(spawned[0].posted.filter((m) => m.type === "classify").length, 1);

  const id1 = spawned[0].posted.find((m) => m.type === "classify").id;
  spawned[0].emit("message", {
    data: { type: "result", id: id1, topLabel: "positive", topScore: 0.98, ms: 88 },
  });
  const r1 = await p1;
  assert.equal(r1.topLabel, "positive");
  assert.equal(spawned[0].posted.filter((m) => m.type === "classify").length, 2);

  engine.dispose("Released");
  assert.equal(spawned[0].terminated, true);
  await assert.rejects(p2, (err) => err?.isDisposed === true);

  // Stage 2 client
  const { spawned: s2, factory: f2 } = createMockWorkerFactory();
  const topicClient = new ZeroShotTopicClient({ workerFactory: f2 });
  const tl = topicClient.load();
  s2[0].emit("message", { data: { type: "ready", device: "wasm" } });
  await tl;
  const tp = topicClient.classify("Checkout 503 error", ["Outage", "Praise"]);
  s2[0].emit("error", { message: "Simulated worker crash" });
  await assert.rejects(tp, /Simulated worker crash/);
  assert.equal(s2[0].terminated, true);
});

// ── 7. Static Hygiene, Contract & Conformance/Critique Schema Verification ───

test("all 5 routes, worker, JS, CSS, conformance.json, and _questions.json obey repo invariants", () => {
  const routes = [
    "index.html",
    "basics/index.html",
    "practical/index.html",
    "wild/index.html",
    "multi-model/index.html",
  ];

  // No acceptance.json in leaf worktree
  assert.equal(fs.existsSync(path.join(MODEL_DIR, "acceptance.json")), false);

  const workerSrc = fs.readFileSync(path.join(MODEL_DIR, "worker.js"), "utf8");
  assert.match(
    workerSrc,
    /import\s+\{\s*TRANSFORMERS_URL\s*\}\s+from\s+"\.\.\/\.\.\/lib\/webai\.js"/,
  );
  assert.match(
    workerSrc,
    /pipeline\(\s*"text-classification"\s*,\s*"Xenova\/twitter-roberta-base-sentiment-latest"/,
  );
  assert.match(workerSrc, /top_k:\s*3/);
  // Single synchronous disposeEpoch bump (only in message handler, not inside disposeLoaded)
  const epochBumps = workerSrc.match(/disposeEpoch\s*\+=\s*1/g) || [];
  assert.equal(epochBumps.length, 1);

  const cssSrc = fs.readFileSync(path.join(MODEL_DIR, "twitter-roberta.css"), "utf8");
  assert.equal(/#[0-9a-fA-F]{3,8}\b/.test(cssSrc), false, "CSS must not use raw hex colors");
  assert.equal(
    /var\(--(?:ok|err)\b/.test(cssSrc),
    false,
    "CSS must use --good/--bad, never --ok/--err",
  );

  for (const rel of routes) {
    const html = fs.readFileSync(path.join(MODEL_DIR, rel), "utf8");
    assert.match(html, /<main\b/);
    assert.match(html, /class="ladder-nav"/);
    assert.match(html, /class="crumbs"/);
    assert.match(html, /createModelLoader\(/);
    assert.match(html, /modelId:\s*"Xenova\/twitter-roberta-base-sentiment-latest"/);
    assert.equal(
      /\.innerHTML\b|insertAdjacentHTML|outerHTML/.test(html),
      false,
      `${rel} must not use innerHTML`,
    );
    assert.equal(
      /@huggingface\/transformers@3\.7\.5[.,;:)]/.test(html),
      false,
      `${rel} pin punctuation check`,
    );

    // Verify every <details class="show-code"> has explicit <summary> and valid line bounds
    const showCodeRe =
      /<details\s+class="show-code"\s+data-src="([^"]+)"\s+data-lines="(\d+)-(\d+)">([\s\S]*?)<\/details>/g;
    let m;
    let count = 0;
    while ((m = showCodeRe.exec(html))) {
      count += 1;
      const [, srcRel, startStr, endStr, inner] = m;
      assert.match(inner, /<summary>[\s\S]*?<\/summary>/);
      const targetPath = path.resolve(path.dirname(path.join(MODEL_DIR, rel)), srcRel);
      const targetLines = fs.readFileSync(targetPath, "utf8").split("\n").length;
      const start = Number(startStr);
      const end = Number(endStr);
      assert.ok(
        start >= 1 && end >= start && end <= targetLines,
        `${rel} invalid show-code lines ${start}-${end} for ${srcRel} (${targetLines} lines)`,
      );
    }
    assert.ok(count >= 2, `${rel} should include >= 2 show-code disclosures`);
  }

  // Multi-model specific checks
  const mmHtml = fs.readFileSync(path.join(MODEL_DIR, "multi-model/index.html"), "utf8");
  assert.match(mmHtml, /<div\s+data-model-pack><\/div>/);
  assert.match(mmHtml, /group:\s*false/);
  assert.match(mmHtml, /createModelPack\(/);
  assert.match(mmHtml, /modelId:\s*"Xenova\/nli-deberta-v3-xsmall"/);

  // Conformance suite schema & hash
  const suite = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(suite), []);
  assert.equal(suite.suiteHash, computeSuiteHash(suite.assertions));
  assert.deepEqual(suite.identity, {
    hfId: "cardiffnlp/twitter-roberta-base-sentiment-latest",
    task: "text-classification",
    backend: "wasm",
  });

  // Critique file (if present, must validate cleanly)
  const critPath = path.join(MODEL_DIR, "_questions.json");
  if (fs.existsSync(critPath)) {
    const crit = JSON.parse(fs.readFileSync(critPath, "utf8"));
    assert.deepEqual(validateCritique(crit), []);
  }
});
