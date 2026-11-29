// Unit, CardiffNLP @user/http preprocessing, 4-class TweetEval emotion normalization,
// temperature calibration, 2D Affective Circumplex geometry, ragged-CSV + column picker,
// OWASP formula-safe CSV/JSON/Markdown export, 4x3 Emotion x Sentiment alignment/divergence,
// mocked worker lifecycle/FIFO, vm.Script-balanced show-code data-lines, CSS token hygiene,
// NON_LITERAL_STAGE_PATTERNS, and conformance/critique schema tests for
// models/twitter-roberta-base-emotion/.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";
import { fileURLToPath } from "node:url";

import {
  alignEmotionAndSentiment,
  applyTemperatureCalibration,
  BASICS_PRESETS,
  buildAblationVariants,
  COMBINED_SIZE_MB,
  csvCell,
  detectTextColumn,
  formatExportCsv,
  formatExportJson,
  formatExportMarkdown,
  ID2LABEL,
  LABEL_ORDER,
  LOADED_MODEL_ID,
  MAX_SEQ_LEN,
  MODEL_LICENSE,
  MULTI_MODEL_PRESETS,
  normalizeCsvRow,
  normalizeEmotionScores,
  OVERVIEW_PRESETS,
  parseCsvRows,
  parseFeedInput,
  PIPELINE_TASK,
  PRACTICAL_PRESETS,
  preprocessTwitterText,
  projectEmotionGeometry,
  resolveEmotionMapping,
  SCRAMBLED_CONFIG_ID2LABEL,
  STAGE2_LOADED_ID,
  STAGE2_SIZE_MB,
  STAGE2_UPSTREAM_ID,
  summarizeEmotionFeed,
  TWEETEVAL_ID2LABEL,
  UPSTREAM_MODEL_ID,
  WASM_DTYPE,
  WASM_SIZE_MB,
  WASM_WEIGHTS_BYTES,
  WASM_WEIGHTS_MB,
  WILD_DRIFT_PAIRS,
  WILD_EMOJI_PAIRS,
  WILD_PROBES,
} from "../models/twitter-roberta-base-emotion/emotion-core.mjs";
import {
  SiblingSentimentClient,
  TwitterEmotionEngine,
} from "../models/twitter-roberta-base-emotion/emotion-client.js";
import {
  computeSuiteHash,
  deriveSuite,
  validateCritique,
  validateSuite,
} from "../scripts/conformance-lib.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..");
const MODEL_DIR = path.join(ROOT, "models", "twitter-roberta-base-emotion");

// ── 1. Model Metadata & Exact 4-Class Contract ───────────────────────────────

test("model metadata and 4-class id2label schema match CardiffNLP / onnx-community config.json", () => {
  assert.equal(UPSTREAM_MODEL_ID, "cardiffnlp/twitter-roberta-base-emotion");
  assert.equal(LOADED_MODEL_ID, "onnx-community/twitter-roberta-base-emotion-ONNX");
  assert.match(MODEL_LICENSE, /TweetEval/i);
  assert.equal(PIPELINE_TASK, "text-classification");
  assert.equal(WASM_DTYPE, "q8");
  assert.equal(WASM_WEIGHTS_BYTES, 125_425_873);
  assert.equal(WASM_WEIGHTS_MB, 125.43);
  assert.equal(WASM_SIZE_MB, 128.99);
  assert.equal(MAX_SEQ_LEN, 512);
  assert.equal(STAGE2_UPSTREAM_ID, "cardiffnlp/twitter-roberta-base-sentiment-latest");
  assert.equal(STAGE2_LOADED_ID, "Xenova/twitter-roberta-base-sentiment-latest");
  assert.equal(STAGE2_SIZE_MB, 125.91);
  assert.ok(Math.abs(COMBINED_SIZE_MB - 254.9) < 0.01);

  assert.deepEqual(ID2LABEL, {
    0: "anger",
    1: "joy",
    2: "optimism",
    3: "sadness",
  });
  assert.deepEqual(TWEETEVAL_ID2LABEL, ID2LABEL);
  assert.deepEqual(SCRAMBLED_CONFIG_ID2LABEL, {
    0: "joy",
    1: "optimism",
    2: "anger",
    3: "sadness",
  });
  assert.deepEqual(LABEL_ORDER, ["joy", "optimism", "anger", "sadness"]);
  assert.equal(OVERVIEW_PRESETS.length, 5);
  assert.equal(BASICS_PRESETS.length, 3);
  assert.equal(PRACTICAL_PRESETS.length, 3);
  assert.equal(WILD_PROBES.length, 4);
  assert.equal(WILD_EMOJI_PAIRS.length, 3);
  assert.equal(WILD_DRIFT_PAIRS.length, 3);
  assert.equal(MULTI_MODEL_PRESETS.length, 5);
});

// ── 2. CardiffNLP @user / http Preprocessing, 4-Class Normalization & Calibration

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

test("normalizeEmotionScores computes 4-class probabilities, margin, Shannon entropy, valence, and NaN count", () => {
  const joyOut = normalizeEmotionScores([
    { label: "joy", score: 0.85 },
    { label: "optimism", score: 0.1 },
    { label: "anger", score: 0.03 },
    { label: "sadness", score: 0.02 },
  ]);
  assert.equal(joyOut.topLabel, "joy");
  assert.equal(joyOut.runnerUpLabel, "optimism");
  assert.ok(Math.abs(joyOut.softmaxMargin - 0.75) < 1e-9);
  assert.ok(Math.abs(joyOut.valenceBalance - 0.9) < 1e-9);
  assert.equal(joyOut.nanCount, 0);
  assert.ok(joyOut.entropyBits > 0 && joyOut.entropyBits < 2);

  const uniform = normalizeEmotionScores([
    { label: "joy", score: 0.25 },
    { label: "optimism", score: 0.25 },
    { label: "anger", score: 0.25 },
    { label: "sadness", score: 0.25 },
  ]);
  assert.ok(Math.abs(uniform.entropyBits - 2.0) < 1e-6);
  assert.ok(Math.abs(uniform.softmaxMargin) < 1e-9);
  assert.ok(Math.abs(uniform.valenceBalance) < 1e-9);

  const withNan = normalizeEmotionScores([
    { label: "joy", score: Number.NaN },
    { label: "anger", score: 0.8 },
    { label: "sadness", score: 0.15 },
    { label: "optimism", score: 0.05 },
  ]);
  assert.equal(withNan.nanCount, 1);
  assert.equal(withNan.topLabel, "anger");
  assert.equal(withNan.byLabel.joy, 0);
});

test("resolveEmotionMapping and normalizeEmotionScores repair scrambled config.json to TweetEval mapping.txt", () => {
  const scrambledMap = resolveEmotionMapping(SCRAMBLED_CONFIG_ID2LABEL);
  assert.equal(scrambledMap.remapped, true);
  assert.deepEqual(scrambledMap.effectiveId2Label, TWEETEVAL_ID2LABEL);

  const canonicalMap = resolveEmotionMapping(TWEETEVAL_ID2LABEL);
  assert.equal(canonicalMap.remapped, false);
  assert.deepEqual(canonicalMap.effectiveId2Label, TWEETEVAL_ID2LABEL);

  // Exact raw pipeline() output observed in Chrome for "Celebrating my promotion 😎" under scrambled config.json:
  const repairedPromo = normalizeEmotionScores(
    [
      { label: "optimism", score: 0.9398077 },
      { label: "anger", score: 0.0349627 },
      { label: "joy", score: 0.0139153 },
      { label: "sadness", score: 0.0113143 },
    ],
    { configId2Label: SCRAMBLED_CONFIG_ID2LABEL },
  );
  assert.equal(repairedPromo.remappedFromConfig, true);
  assert.equal(repairedPromo.topLabel, "joy");
  assert.equal(repairedPromo.topRawConfigLabel, "optimism");
  assert.equal(repairedPromo.topLogitIndex, 1);
  assert.ok(repairedPromo.byLabel.joy > 0.93);
  assert.ok(repairedPromo.byLabel.optimism > 0.03 && repairedPromo.byLabel.optimism < 0.04);
  assert.ok(repairedPromo.byLabel.anger > 0.01 && repairedPromo.byLabel.anger < 0.02);

  // If upstream fixes config.json in the future, resolveEmotionMapping passes canonical labels untouched.
  const futureClean = normalizeEmotionScores(
    [
      { label: "joy", score: 0.94 },
      { label: "optimism", score: 0.036 },
      { label: "anger", score: 0.014 },
      { label: "sadness", score: 0.01 },
    ],
    { configId2Label: TWEETEVAL_ID2LABEL },
  );
  assert.equal(futureClean.remappedFromConfig, false);
  assert.equal(futureClean.topLabel, "joy");
});

test("applyTemperatureCalibration sharpens at T<1, softens at T>1, and preserves probability simplex", () => {
  const base = { joy: 0.7, optimism: 0.2, anger: 0.06, sadness: 0.04 };
  const sharp = applyTemperatureCalibration(base, 0.5);
  const soft = applyTemperatureCalibration(base, 2.0);
  assert.equal(sharp.topLabel, "joy");
  assert.equal(soft.topLabel, "joy");
  assert.ok(sharp.topScore > base.joy);
  assert.ok(soft.topScore < base.joy);
  assert.ok(sharp.entropyBits < soft.entropyBits);
  const sumSharp = Object.values(sharp.byLabel).reduce((a, b) => a + b, 0);
  assert.ok(Math.abs(sumSharp - 1) < 1e-6);
});

// ── 3. Basics: Ablation Variants & 2D Affective Circumplex Geometry ──────────

test("buildAblationVariants and projectEmotionGeometry map 4 corners accurately", () => {
  const vars = buildAblationVariants("@team Amazing release!! 🎉 #WebAI https://webai.show");
  assert.equal(vars.length, 5);
  assert.equal(vars[1].text, "@user Amazing release!! 🎉 #WebAI http");
  assert.equal(vars[2].text, "@user Amazing release!! #WebAI http");
  assert.equal(vars[3].text, "@user Amazing release!! 🎉 http");
  assert.equal(vars[4].text, "@user Amazing release!! http");

  const ptJoy = projectEmotionGeometry({ joy: 1, optimism: 0, anger: 0, sadness: 0 }, 340, 300, 44);
  assert.ok(Math.abs(ptJoy.x - ptJoy.corners.joy.x) < 1e-6);
  assert.ok(Math.abs(ptJoy.y - ptJoy.corners.joy.y) < 1e-6);

  const ptOpt = projectEmotionGeometry({ joy: 0, optimism: 1, anger: 0, sadness: 0 }, 340, 300, 44);
  assert.ok(Math.abs(ptOpt.x - ptOpt.corners.optimism.x) < 1e-6);
  assert.ok(Math.abs(ptOpt.y - ptOpt.corners.optimism.y) < 1e-6);

  const ptAng = projectEmotionGeometry({ joy: 0, optimism: 0, anger: 1, sadness: 0 }, 340, 300, 44);
  assert.ok(Math.abs(ptAng.x - ptAng.corners.anger.x) < 1e-6);
  assert.ok(Math.abs(ptAng.y - ptAng.corners.anger.y) < 1e-6);

  const ptSad = projectEmotionGeometry({ joy: 0, optimism: 0, anger: 0, sadness: 1 }, 340, 300, 44);
  assert.ok(Math.abs(ptSad.x - ptSad.corners.sadness.x) < 1e-6);
  assert.ok(Math.abs(ptSad.y - ptSad.corners.sadness.y) < 1e-6);
});

// ── 4. Practical: RFC 4180 CSV, Auto-Column Picker, JSON/TXT & OWASP Export ─

test("parseCsvRows, detectTextColumn, parseFeedInput, summarizeEmotionFeed, and OWASP CSV/MD/JSON export", () => {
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

  // OWASP formula-injection neutralization
  assert.equal(csvCell("=SUM(A1:A2)"), "'=SUM(A1:A2)");
  assert.equal(csvCell("  =cmd"), "'  =cmd");
  assert.equal(csvCell("\t+123"), "'\t+123");
  assert.equal(csvCell("-42"), "'-42");
  assert.equal(csvCell("@mention"), "'@mention");

  // Explicit header row even on 0 rows
  const zeroCsv = formatExportCsv([], ["id", "author", "topLabel"]);
  assert.equal(zeroCsv, "id,author,topLabel\r\n");

  const summary = summarizeEmotionFeed([
    { topLabel: "joy", valenceBalance: 0.9, nanCount: 0 },
    { topLabel: "optimism", valenceBalance: 0.6, nanCount: 0 },
    { topLabel: "anger", valenceBalance: -0.8, nanCount: 0 },
    { topLabel: "sadness", valenceBalance: -0.5, nanCount: 1 },
  ]);
  assert.equal(summary.total, 4);
  assert.equal(summary.positiveEmotionPct, 50);
  assert.equal(summary.nanTotal, 1);

  const md = formatExportMarkdown(
    [{
      id: 1,
      author: "Maya",
      channel: "@launch",
      topTitle: "Joy",
      topScore: 0.92,
      byLabel: { joy: 0.92, optimism: 0.05, anger: 0.02, sadness: 0.01 },
      rawText: "Shipped!",
    }],
    summary,
  );
  assert.match(md, /TweetEval 4-Emotion Feed Report/);
  assert.match(md, /cardiffnlp\/twitter-roberta-base-emotion/);
  assert.ok(formatExportJson({ upstreamModel: UPSTREAM_MODEL_ID }).includes(UPSTREAM_MODEL_ID));
});

// ── 5. Multi-Model: 4x3 Emotion x Sentiment Alignment & Divergence ───────────

test("alignEmotionAndSentiment distinguishes Optimistic-Negative divergence from Joyful-Positive alignment", () => {
  const optRes = normalizeEmotionScores([
    { label: "optimism", score: 0.82 },
    { label: "sadness", score: 0.1 },
    { label: "joy", score: 0.05 },
    { label: "anger", score: 0.03 },
  ]);
  const negSent = { topLabel: "negative", netPolarity: -0.78 };
  const optNeg = alignEmotionAndSentiment(optRes, negSent);
  assert.equal(optNeg.cellKey, "optimism::negative");
  assert.match(optNeg.badge, /Optimistic-Negative/i);
  assert.ok(optNeg.divergence > 1.0);

  const joyRes = normalizeEmotionScores([
    { label: "joy", score: 0.94 },
    { label: "optimism", score: 0.04 },
    { label: "anger", score: 0.01 },
    { label: "sadness", score: 0.01 },
  ]);
  const posSent = { topLabel: "positive", netPolarity: 0.95 };
  const joyPos = alignEmotionAndSentiment(joyRes, posSent);
  assert.equal(joyPos.cellKey, "joy::positive");
  assert.equal(joyPos.tone, "good");
  assert.match(joyPos.badge, /Joyful-Positive/i);
  assert.ok(joyPos.divergence < 0.1);
});

// ── 6. Mocked Worker Clients: FIFO, Coalesced Load, Fatal Teardown & isDisposed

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

test("TwitterEmotionEngine & SiblingSentimentClient enforce FIFO, coalesced load, teardown, and err.isDisposed", async () => {
  const { spawned, factory } = createMockWorkerFactory();
  const engine = new TwitterEmotionEngine({ workerFactory: factory });

  const l1 = engine.load();
  const l2 = engine.load();
  assert.equal(spawned.length, 1);
  assert.equal(spawned[0].posted.filter((m) => m.type === "load").length, 1);

  spawned[0].emit("message", {
    data: { type: "ready", device: "wasm", dtype: "q8", sizeMB: 128.99 },
  });
  const [i1, i2] = await Promise.all([l1, l2]);
  assert.equal(i1.dtype, "q8");
  assert.equal(i2.sizeMB, 128.99);

  const p1 = engine.classify("Celebrating my promotion 😎", { includeTokens: true });
  const p2 = engine.classify("Total outage 😡");
  assert.equal(spawned[0].posted.filter((m) => m.type === "classify").length, 1);

  const id1 = spawned[0].posted.find((m) => m.type === "classify").id;
  spawned[0].emit("message", {
    data: { type: "result", id: id1, topLabel: "joy", topScore: 0.94, ms: 80 },
  });
  const r1 = await p1;
  assert.equal(r1.topLabel, "joy");
  assert.equal(spawned[0].posted.filter((m) => m.type === "classify").length, 2);

  engine.dispose("Released");
  assert.equal(spawned[0].terminated, true);
  await assert.rejects(p2, (err) => err?.isDisposed === true);

  // Stage 2 sibling client
  const { spawned: s2, factory: f2 } = createMockWorkerFactory();
  const sentClient = new SiblingSentimentClient({ workerFactory: f2 });
  const sl = sentClient.load();
  s2[0].emit("message", { data: { type: "ready", device: "wasm", dtype: "q8", sizeMB: 125.91 } });
  await sl;
  const sp = sentClient.classify("Rough day but hopeful 🙏");
  s2[0].emit("error", { message: "Simulated sibling worker crash" });
  await assert.rejects(sp, /Simulated sibling worker crash/);
  assert.equal(s2[0].terminated, true);
});

// ── 7. Static Hygiene, Show-Code vm.Script Balance, Non-Literal Stage Check & Conformance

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
    /pipeline\(\s*"text-classification"\s*,\s*"onnx-community\/twitter-roberta-base-emotion-ONNX"/,
  );
  assert.match(workerSrc, /top_k:\s*4/);
  assert.match(workerSrc, /resolveEmotionMapping/);
  assert.match(workerSrc, /err\.cancelledByEpoch\s*=\s*true/);
  assert.match(workerSrc, /err\.isDisposed\s*=\s*true/);
  assert.match(workerSrc, /dispose\?\.\(\)/);
  assert.match(workerSrc, /model\?\.dispose\?\.\(\)/);
  const epochBumps = workerSrc.match(/disposeEpoch\s*\+=\s*1/g) || [];
  assert.equal(epochBumps.length, 1);

  const cssSrc = fs.readFileSync(path.join(MODEL_DIR, "emotion.css"), "utf8");
  assert.equal(/#[0-9a-fA-F]{3,8}\b/.test(cssSrc), false, "CSS must not use raw hex colors");
  assert.equal(
    /var\(--(?:ok|err)\b/.test(cssSrc),
    false,
    "CSS must use --good/--bad, never --ok/--err",
  );
  assert.match(cssSrc, /\[hidden\]\s*\{\s*display:\s*none\s*!important;\s*\}/);

  const clientSrc = fs.readFileSync(path.join(MODEL_DIR, "emotion-client.js"), "utf8");
  assert.equal(
    /\.innerHTML\b|insertAdjacentHTML|outerHTML/.test(clientSrc),
    false,
    "emotion-client.js must not use innerHTML",
  );

  for (const rel of routes) {
    const html = fs.readFileSync(path.join(MODEL_DIR, rel), "utf8");
    assert.match(html, /<main\b/);
    assert.match(html, /class="ladder-nav"/);
    assert.match(html, /class="crumbs"/);
    assert.match(html, /createModelLoader\(/);
    assert.match(html, /clearInputError\(/);
    assert.match(html, /modelId:\s*"onnx-community\/twitter-roberta-base-emotion-ONNX"/);
    assert.equal(
      /\.innerHTML\b|insertAdjacentHTML|outerHTML/.test(html),
      false,
      `${rel} must not use innerHTML`,
    );
    assert.equal(
      /@huggingface\/transformers@3\.7\.5[.,;:)]/.test(html) || /\b3\.7\.5[.,;:)]/.test(html),
      false,
      `${rel} must never have trailing punctuation right after 3.7.5`,
    );

    // Verify every <details class="show-code"> has explicit <summary>, valid line bounds, and vm.Script validity
    const showCodeRe =
      /<details\s+class="show-code"\s+data-src="([^"]+)"\s+data-lines="(\d+)-(\d+)">([\s\S]*?)<\/details>/g;
    let m;
    let count = 0;
    while ((m = showCodeRe.exec(html))) {
      count += 1;
      const [, srcRel, startStr, endStr, inner] = m;
      assert.match(inner, /<summary>[\s\S]*?<\/summary>/);
      const targetPath = path.resolve(path.dirname(path.join(MODEL_DIR, rel)), srcRel);
      const fileLines = fs.readFileSync(targetPath, "utf8").split("\n");
      const start = Number(startStr);
      const end = Number(endStr);
      assert.ok(
        start >= 1 && end >= start && end <= fileLines.length,
        `${rel} invalid show-code lines ${start}-${end} for ${srcRel} (${fileLines.length} lines)`,
      );
      const slice = fileLines.slice(start - 1, end).join("\n");
      assert.doesNotThrow(
        () => new vm.Script(slice.replace(/^\s*export\s+(default\s+)?/gm, "")),
        `${rel} vm.Script failed to parse ${srcRel}:${start}-${end}`,
      );
    }
    assert.ok(count >= 2, `${rel} should include >= 2 show-code disclosures`);
  }

  // Multi-model specific checks
  const mmHtml = fs.readFileSync(path.join(MODEL_DIR, "multi-model/index.html"), "utf8");
  assert.match(mmHtml, /<div\s+data-model-pack><\/div>/);
  assert.match(mmHtml, /class="stage-cards"/);
  assert.match(mmHtml, /group:\s*false/);
  assert.match(mmHtml, /createModelPack\(/);
  assert.match(mmHtml, /s1ReleasedAt\s*=\s*-Infinity/);
  assert.match(mmHtml, /s2ReleasedAt\s*=\s*-Infinity/);
  assert.match(mmHtml, /siblingLoader\?\.getSnapshot\?\.\(\)/);
  assert.match(mmHtml, /modelId:\s*"Xenova\/twitter-roberta-base-sentiment-latest"/);
  assert.match(clientSrc, /\.\.\/twitter-roberta-base-sentiment-latest\/worker\.js/);

  // Conformance suite matches deriveSuite() + suiteHash
  const suite = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(suite), []);
  assert.equal(suite.suiteHash, computeSuiteHash(suite.assertions));
  const expectedDerived = deriveSuite({
    slug: "twitter-roberta-base-emotion",
    hfId: "cardiffnlp/twitter-roberta-base-emotion",
    task: "text-classification",
    backend: "wasm",
    dtype: "q8",
  });
  assert.equal(suite.suiteHash, expectedDerived.suiteHash);
  assert.deepEqual(suite.identity, {
    hfId: "cardiffnlp/twitter-roberta-base-emotion",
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
