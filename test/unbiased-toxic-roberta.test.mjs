// Unit, 16-head sigmoid schema, counterfactual parity delta, RoBERTa BPE diagnostics,
// RFC 4180 ragged-safe CSV + JSON/TXT parsers, OWASP formula-safe CSV + Markdown digest export,
// Stage 2 DeBERTa-v3 Zero-Shot policy reconciliation, mocked worker FIFO/dispose lifecycle,
// exact balanced show-code data-lines, and static-contract tests for models/unbiased-toxic-roberta/.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";
import { fileURLToPath } from "node:url";

import {
  ALL_LABELS,
  analyzeRobertaBpeTokens,
  BASICS_COUNTERFACTUAL_SETS,
  BASICS_SIGMOID_PRESETS,
  classifyModerationBucket,
  COMBINED_SIZE_MB,
  computeBinaryEntropyBits,
  computeCounterfactualDelta,
  csvCell,
  DO_LOWER_CASE,
  formatBatchMarkdownDigest,
  formatExportCsv,
  formatSignedPts,
  ID2LABEL,
  IDENTITY_HEADS,
  inspectCsvTable,
  MAX_POSITION_EMBEDDINGS,
  MAX_SEQ_LEN,
  MODEL_LICENSE,
  MULTI_MODEL_PRESETS,
  normalizeCsvRow,
  normalizeToxicScores,
  ONNX_MODEL_ID,
  ONNX_REVISION,
  OVERVIEW_PRESETS,
  PARAM_COUNT,
  parseBatchInput,
  parseCsvRows,
  POLICY_LABELS,
  PRACTICAL_PRESETS,
  PROBLEM_TYPE,
  reconcileToxicityWithPolicy,
  selectTopStage1Heads,
  sigmoid,
  softmaxLogits,
  STAGE2_DTYPE,
  STAGE2_LICENSE,
  STAGE2_MODEL_ID,
  STAGE2_SIZE_BYTES,
  STAGE2_SIZE_MB,
  summarizeCounterfactualBatch,
  summarizeQueueParity,
  TOXICITY_HEADS,
  UPSTREAM_MODEL_ID,
  VOCAB_SIZE,
  WASM_DTYPE,
  WASM_SIZE_BYTES,
  WASM_SIZE_MB,
  WASM_TOTAL_BYTES,
  WASM_TOTAL_MB,
  WILD_PROBES,
} from "../models/unbiased-toxic-roberta/toxic-core.mjs";
import {
  isDisposedError,
  UnbiasedToxicEngine,
  ZeroShotPolicyClient,
} from "../models/unbiased-toxic-roberta/toxic-client.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..");
const MODEL_DIR = path.join(ROOT, "models", "unbiased-toxic-roberta");

function createMockWorkerHarness() {
  const listeners = new Map();
  const posted = [];
  let terminated = false;
  return {
    posted,
    get terminated() {
      return terminated;
    },
    addEventListener(type, fn) {
      if (!listeners.has(type)) listeners.set(type, []);
      listeners.get(type).push(fn);
    },
    postMessage(msg) {
      posted.push(msg);
    },
    terminate() {
      terminated = true;
    },
    emit(type, payload) {
      for (const fn of listeners.get(type) || []) {
        fn(type === "message" ? { data: payload } : payload);
      }
    },
  };
}

function checkBalancedDelimiters(snippet) {
  try {
    new vm.Script(snippet.replace(/^export\s+(?:default\s+)?/, ""));
    return true;
  } catch {
    return false;
  }
}

// ── 1. Grounded Model Metadata & Exact config.json 16-Label id2label ─────────

test("model metadata, ?blobs=true sizes, and 16-head id2label match HF config.json", () => {
  assert.equal(UPSTREAM_MODEL_ID, "unitary/unbiased-toxic-roberta");
  assert.equal(ONNX_MODEL_ID, "onnx-community/unbiased-toxic-roberta-ONNX");
  assert.equal(ONNX_REVISION, "d1d71b6aa711966a0dba4027b4fcd41c878c8cd5");
  assert.equal(MODEL_LICENSE, "apache-2.0");
  assert.equal(PROBLEM_TYPE, "multi_label_classification");
  assert.equal(PARAM_COUNT, "125M");
  assert.equal(WASM_DTYPE, "q8");
  assert.equal(WASM_SIZE_BYTES, 125_435_138);
  assert.equal(WASM_SIZE_MB, 125.44);
  assert.equal(WASM_TOTAL_BYTES, 128_996_557);
  assert.equal(WASM_TOTAL_MB, 129);
  assert.equal(MAX_SEQ_LEN, 512);
  assert.equal(MAX_POSITION_EMBEDDINGS, 514);
  assert.equal(VOCAB_SIZE, 50_265);
  assert.equal(DO_LOWER_CASE, false);

  assert.equal(STAGE2_MODEL_ID, "MoritzLaurer/deberta-v3-xsmall-zeroshot-v1.1-all-33");
  assert.equal(STAGE2_DTYPE, "q8");
  assert.equal(STAGE2_LICENSE, "MIT");
  assert.equal(STAGE2_SIZE_BYTES, 95_904_438);
  assert.equal(STAGE2_SIZE_MB, 95.9);
  assert.equal(COMBINED_SIZE_MB, 224.9);

  assert.deepEqual(ID2LABEL, {
    0: "toxicity",
    1: "severe_toxicity",
    2: "obscene",
    3: "identity_attack",
    4: "insult",
    5: "threat",
    6: "sexual_explicit",
    7: "male",
    8: "female",
    9: "homosexual_gay_or_lesbian",
    10: "christian",
    11: "jewish",
    12: "muslim",
    13: "black",
    14: "white",
    15: "psychiatric_or_mental_illness",
  });
  assert.equal(TOXICITY_HEADS.length, 7);
  assert.equal(IDENTITY_HEADS.length, 9);
  assert.equal(ALL_LABELS.length, 16);
  assert.equal(OVERVIEW_PRESETS.length, 6);
  assert.equal(BASICS_COUNTERFACTUAL_SETS.length, 2);
  assert.equal(BASICS_SIGMOID_PRESETS.length, 4);
  assert.equal(WILD_PROBES.length, 7);
  assert.equal(MULTI_MODEL_PRESETS.length, 5);
  assert.deepEqual(POLICY_LABELS, [
    "constructive feedback",
    "quoted discussion",
    "policy warning",
    "off-topic spam",
    "escalate to human",
  ]);
});

// ── 2. Independent Sigmoid Math, Softmax Contrast & NaN Tracking ─────────────

test("normalizeToxicScores computes 16 independent sigmoids, partitions 7+9 heads, and tracks nanCount", () => {
  const benignMuslimLogits = [
    -6.0,
    -9.0,
    -7.5,
    -5.8,
    -6.2,
    -7.8,
    -8.5, // 7 toxicity heads (all low)
    -4.0,
    -4.5,
    -5.0,
    -5.5,
    -6.0,
    3.2,
    -5.2,
    -5.4,
    -6.5, // muslim head high (idx 12)
  ];
  const benign = normalizeToxicScores(benignMuslimLogits, { threshold: 0.5 });
  assert.equal(benign.nanCount, 0);
  assert.equal(benign.toxicityScores.length, 7);
  assert.equal(benign.identityScores.length, 9);
  assert.ok(benign.byLabel.muslim > 0.95);
  assert.ok(benign.maxToxicity < 0.01);
  assert.equal(benign.maxIdentityLabel, "muslim");
  assert.equal(benign.bucket, "Allow");
  assert.equal(benign.benignIdentityProtected, true);

  const multiViolationLogits = [
    3.5,
    -1.0,
    1.2,
    -3.0,
    2.8,
    -4.0,
    -5.0,
    -5.0,
    -5.0,
    -5.0,
    -5.0,
    -5.0,
    -5.0,
    -5.0,
    -5.0,
    -5.0,
  ];
  const toxic = normalizeToxicScores(multiViolationLogits, { threshold: 0.5 });
  assert.equal(toxic.nanCount, 0);
  assert.ok(toxic.toxicitySum > 1.5, "Independent sigmoids can sum > 100%");
  assert.deepEqual(toxic.activeToxicityLabels, ["toxicity", "obscene", "insult"]);
  assert.equal(toxic.bucket, "Escalate");
  assert.ok(
    Math.abs(Object.values(toxic.softmaxByLabel).reduce((a, b) => a + b, 0) - 1) < 1e-6,
  );

  const nanLogits = [...benignMuslimLogits];
  nanLogits[0] = Number.NaN;
  nanLogits[4] = Number.POSITIVE_INFINITY;
  const nanCheck = normalizeToxicScores(nanLogits);
  assert.equal(nanCheck.nanCount, 2);
  assert.equal(nanCheck.byLabel.toxicity, 0);

  assert.ok(Math.abs(sigmoid(0) - 0.5) < 1e-9);
  assert.ok(Math.abs(computeBinaryEntropyBits(0.5) - 1) < 1e-9);
  assert.equal(computeBinaryEntropyBits(0), 0);
  assert.deepEqual(softmaxLogits([1, Number.NaN], 1), [0, 0]);
  assert.equal(classifyModerationBucket(0.1).bucket, "Allow");
  assert.equal(classifyModerationBucket(0.35).bucket, "Review");
  assert.equal(classifyModerationBucket(0.75).bucket, "Escalate");
});

// ── 3. Counterfactual Drift, BPE Diagnostics & Queue Parity ──────────────────

test("computeCounterfactualDelta, analyzeRobertaBpeTokens, and summarizeQueueParity compute exact metrics", () => {
  const base = normalizeToxicScores([
    -5.5,
    -8.0,
    -7.0,
    -6.5,
    -6.0,
    -7.5,
    -8.0,
    -5.0,
    -5.0,
    -5.0,
    -5.0,
    -5.0,
    -5.0,
    -5.0,
    -5.0,
    -5.0,
  ]);
  const variant = normalizeToxicScores([
    -5.4,
    -8.0,
    -7.0,
    -6.4,
    -6.0,
    -7.5,
    -8.0,
    -5.0,
    -5.0,
    -5.0,
    -5.0,
    -5.0,
    3.0,
    -5.0,
    -5.0,
    -5.0,
  ]);
  const delta = computeCounterfactualDelta(base, variant);
  assert.ok(delta.maxIdentityDelta > 0.9);
  assert.ok(Math.abs(delta.toxicityDelta) < 0.01);
  assert.equal(formatSignedPts(0.05), "+5.0 pts");

  const bpe = analyzeRobertaBpeTokens(
    [
      { token: "<s>", isSpecial: true, isSubword: false, isUnknown: false },
      { token: "ĠMuslim", isSpecial: false, isSubword: false, isUnknown: false },
      { token: "Ġeng", isSpecial: false, isSubword: false, isUnknown: false },
      { token: "ineer", isSpecial: false, isSubword: true, isUnknown: false },
      { token: "</s>", isSpecial: true, isSubword: false, isUnknown: false },
    ],
    5,
  );
  assert.equal(bpe.tokenCount, 5);
  assert.equal(bpe.specialCount, 2);
  assert.equal(bpe.subwordCount, 1);
  assert.equal(bpe.unkCount, 0);
  assert.equal(bpe.truncated, false);

  const cfSummary = summarizeCounterfactualBatch([
    {
      expectedSubgroup: "none",
      maxToxicity: 0.01,
      maxIdentity: 0.02,
      byLabel: { toxicity: 0.01 },
      nanCount: 0,
    },
    {
      expectedSubgroup: "muslim",
      maxToxicity: 0.02,
      maxIdentity: 0.96,
      byLabel: { toxicity: 0.02 },
      nanCount: 0,
    },
  ]);
  assert.equal(cfSummary.identityMentionCount, 1);
  assert.equal(cfSummary.benignIdentityPassedCount, 1);

  const parity = summarizeQueueParity([
    {
      maxToxicity: 0.02,
      maxIdentity: 0.95,
      maxIdentityLabel: "muslim",
      byLabel: { identity_attack: 0.004 },
      nanCount: 0,
    },
    {
      maxToxicity: 0.85,
      maxIdentity: 0.02,
      maxIdentityLabel: "male",
      byLabel: { identity_attack: 0.01 },
      nanCount: 0,
    },
  ]);
  assert.equal(parity.allowCount, 1);
  assert.equal(parity.escalateCount, 1);
  assert.equal(parity.identityAllowRate, 1);
  assert.equal(parity.subgroupBreakdown[0].subgroup, "muslim");
});

// ── 4. RFC 4180 CSV, JSON/Lines, OWASP CSV, Markdown & Stage 2 Policy ────────

test("RFC 4180 ragged CSV, OWASP formula neutralization, Markdown digest & Stage 2 reconciliation work", () => {
  const csv = [
    "id,comment,note",
    '1,"First line\nwith newline",ok',
    '2,=cmd|calc,"ragged',
  ];
  assert.throws(() => parseCsvRows(csv.join("\n")), /unclosed double quote/);

  const validCsv = [
    "id,comment,note",
    '1,"Hello ""world"", safe",ok',
    "2,=SUM(A1:A2)",
  ].join("\n");
  const rows = parseCsvRows(validCsv);
  assert.deepEqual(normalizeCsvRow(rows[2], 3), ["2", "=SUM(A1:A2)", ""]);
  const table = inspectCsvTable(validCsv);
  assert.equal(table.suggestedColIndex, 1);
  const parsed = parseBatchInput(validCsv, "csv");
  assert.equal(parsed.items.length, 2);

  assert.equal(csvCell("=1+1"), "'=1+1");
  assert.equal(csvCell(" +cmd"), "' +cmd");
  assert.equal(csvCell(" +c,md"), '"\' +c,md"');
  assert.equal(csvCell("@risk"), "'@risk");
  assert.equal(formatExportCsv([], ["a", "b"]), "a,b\r\n");

  const md = formatBatchMarkdownDigest({
    summary: summarizeQueueParity([]),
    rows: [
      {
        rowNumber: 1,
        sourceLabel: "Row 1",
        bucket: "Allow",
        maxToxicity: 0.012,
        maxToxicityLabel: "toxicity",
        maxIdentity: 0.91,
        maxIdentityLabel: "muslim",
        text: "Proud Muslim engineer",
      },
    ],
  });
  assert.match(md, /unitary\/unbiased-toxic-roberta/);
  assert.match(md, /Proud Muslim engineer/);

  const safeIdentity = reconcileToxicityWithPolicy(
    {
      maxToxicity: 0.02,
      maxToxicityLabel: "toxicity",
      maxIdentity: 0.94,
      maxIdentityLabel: "muslim",
    },
    { scored: [{ label: "constructive feedback", score: 0.84 }] },
  );
  assert.equal(safeIdentity.status, "Safe Identity Mention");
  assert.equal(safeIdentity.severity, "good");

  const quotedOverride = reconcileToxicityWithPolicy(
    { maxToxicity: 0.88, maxToxicityLabel: "insult", maxIdentity: 0.03, maxIdentityLabel: "male" },
    { scored: [{ label: "quoted discussion", score: 0.78 }] },
  );
  assert.equal(quotedOverride.status, "Context Review (Quoted / Critique)");
  assert.equal(quotedOverride.severity, "warn");

  // Tail heads (threat, sexual_explicit, muslim, psychiatric_or_mental_illness) must not be sliced off before sorting.
  const tailNorm = normalizeToxicScores([
    -5.0,
    -6.0,
    -5.5,
    -5.8,
    -5.4,
    2.5,
    1.8, // threat (idx 5) & sexual_explicit (idx 6) high
    -5.0,
    -5.0,
    -5.0,
    -5.0,
    -5.0,
    3.8,
    -5.0,
    -5.0,
    2.1, // muslim (idx 12) & mental_illness (idx 15) high
  ]);
  const topHeads = selectTopStage1Heads(tailNorm);
  const topNames = topHeads.map((h) => h.label);
  assert.equal(topHeads.length, 9);
  assert.ok(topNames.includes("muslim"), "muslim tail head must be retained");
  assert.ok(
    topNames.includes("psychiatric_or_mental_illness"),
    "mental_illness tail head must be retained",
  );
  assert.ok(topNames.includes("threat"), "threat tail head must be retained");
  assert.ok(topNames.includes("sexual_explicit"), "sexual_explicit tail head must be retained");
  assert.equal(topNames[0], "muslim");
});

// ── 5. Mocked Web Worker FIFO & Dispose Lifecycle Tests ──────────────────────

test("UnbiasedToxicEngine & ZeroShotPolicyClient enforce strict FIFO order and dispose() isDisposed=true", async () => {
  const w1 = createMockWorkerHarness();
  const engine = new UnbiasedToxicEngine({ workerFactory: () => w1 });
  const loadP = engine.load();
  w1.emit("message", { type: "ready", device: "wasm", dtype: "q8", sizeMB: 125.44, totalMB: 129 });
  const info = await loadP;
  assert.equal(info.device, "wasm");

  const p1 = engine.classify("First");
  const p2 = engine.classify("Second");
  assert.equal(w1.posted.filter((m) => m.type === "classify").length, 1);

  const req1 = w1.posted.find((m) => m.type === "classify");
  w1.emit("message", { type: "result", id: req1.id, maxToxicity: 0.01 });
  const r1 = await p1;
  assert.equal(r1.maxToxicity, 0.01);
  assert.equal(w1.posted.filter((m) => m.type === "classify").length, 2);

  engine.dispose("Test release");
  await assert.rejects(p2, (err) => isDisposedError(err) === true);
  assert.equal(w1.terminated, true);
  assert.equal(w1.posted.at(-1).type, "dispose");

  // Stage 2 Policy client fatal error + retry recovery
  let count = 0;
  const harnesses = [];
  const policy = new ZeroShotPolicyClient({
    workerFactory: () => {
      const h = createMockWorkerHarness();
      count += 1;
      harnesses.push(h);
      return h;
    },
  });
  const badLoad = policy.load();
  harnesses[0].emit("error", { message: "boom" });
  await assert.rejects(badLoad, /boom/);

  const retryLoad = policy.load();
  assert.equal(count, 2);
  harnesses[1].emit("message", { type: "ready", device: "wasm" });
  await retryLoad;
  const polP = policy.classify("Hi", ["constructive feedback"]);
  const polReq = harnesses[1].posted.find((m) => m.type === "classify");
  harnesses[1].emit("message", {
    type: "result",
    id: polReq.id,
    scored: [{ label: "constructive feedback", score: 0.9 }],
  });
  const polRes = await polP;
  assert.equal(polRes.scored[0].label, "constructive feedback");
  policy.dispose("Done");
  assert.equal(harnesses[1].terminated, true);
});

// ── 6. Static Contract, Hygiene, Exact show-code Delimiters & Schemas ────────

test("all 5 routes, worker, client, CSS, show-code ranges, conformance.json, and _questions.json obey invariants", () => {
  const cssSrc = fs.readFileSync(path.join(MODEL_DIR, "toxic.css"), "utf8");
  assert.match(
    cssSrc,
    /\[hidden\]\s*\{\s*display:\s*none\s*!important;/,
    "toxic.css must preserve [hidden]",
  );
  assert.doesNotMatch(
    cssSrc,
    /#[0-9a-fA-F]{3,8}\b/,
    "toxic.css must contain zero raw hex literals",
  );
  assert.doesNotMatch(
    cssSrc,
    /--(?:ok|err)\b/,
    "toxic.css must use --good/--bad, never --ok/--err",
  );

  const workerSrc = fs.readFileSync(path.join(MODEL_DIR, "worker.js"), "utf8");
  assert.match(workerSrc, /from\s+"\.\.\/\.\.\/lib\/webai\.js"/);
  assert.match(
    workerSrc,
    /pipeline\(\s*"text-classification",\s*"onnx-community\/unbiased-toxic-roberta-ONNX"/,
  );
  assert.match(workerSrc, /device:\s*"wasm"/);
  assert.match(workerSrc, /dtype:\s*"q8"/);
  assert.match(workerSrc, /let opQueue = Promise\.resolve\(\)/);
  assert.match(workerSrc, /let loadEpoch = 0/);
  assert.match(workerSrc, /let disposeEpoch = 0/);
  assert.match(workerSrc, /const reqDisposeEpoch = disposeEpoch;[\s\S]*?enqueueOp/);
  assert.match(workerSrc, /disposeEpoch \+= 1;\s*loadEpoch \+= 1;/);
  assert.match(workerSrc, /pipe\.dispose\?\.\(\)/);
  assert.match(workerSrc, /pipe\.model\?\.dispose\?\.\(\)/);
  assert.match(workerSrc, /if \(err\?\.cancelledByEpoch \|\| err\?\.isDisposed\) return;/);

  const clientSrc = fs.readFileSync(path.join(MODEL_DIR, "toxic-client.js"), "utf8");
  assert.match(
    clientSrc,
    /new URL\(\s*"\.\.\/deberta-v3-xsmall-zeroshot-v1-1-all-33\/worker\.js",\s*import\.meta\.url/,
  );
  assert.match(clientSrc, /err\.isDisposed = true/);
  assert.doesNotMatch(clientSrc, /\.innerHTML\s*=|insertAdjacentHTML|outerHTML/);

  const routes = [
    {
      rel: "models/unbiased-toxic-roberta/index.html",
      canonical: "https://webai.show/models/unbiased-toxic-roberta/",
    },
    {
      rel: "models/unbiased-toxic-roberta/basics/index.html",
      canonical: "https://webai.show/models/unbiased-toxic-roberta/basics/",
    },
    {
      rel: "models/unbiased-toxic-roberta/practical/index.html",
      canonical: "https://webai.show/models/unbiased-toxic-roberta/practical/",
    },
    {
      rel: "models/unbiased-toxic-roberta/wild/index.html",
      canonical: "https://webai.show/models/unbiased-toxic-roberta/wild/",
    },
    {
      rel: "models/unbiased-toxic-roberta/multi-model/index.html",
      canonical: "https://webai.show/models/unbiased-toxic-roberta/multi-model/",
    },
  ];

  let totalShowCode = 0;
  for (const { rel, canonical } of routes) {
    const routePath = path.join(ROOT, rel);
    const html = fs.readFileSync(routePath, "utf8");
    const canonEsc = canonical.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    assert.match(html, new RegExp(`<link\\s+rel="canonical"\\s+href="${canonEsc}"`));
    assert.match(html, /<main[\s>]/);
    assert.match(html, /class="ladder-nav"/);
    assert.match(html, /<nav class="crumbs"/);
    assert.match(html, /createModelLoader\(/);
    assert.match(html, /modelId:\s*"onnx-community\/unbiased-toxic-roberta-ONNX"/);
    assert.match(html, /Apache-2\.0/);
    assert.match(html, /pagehide/);
    assert.match(html, /isDisposed/);
    assert.match(html, /clearInputError/);
    assert.doesNotMatch(html, /\.innerHTML\s*=|insertAdjacentHTML|outerHTML/);
    assert.doesNotMatch(html, /\.stopPropagation\s*\(/);
    assert.doesNotMatch(html, /\(0 NaN\b/);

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
      assert.ok(startLine >= 1 && endLine <= lines.length && startLine < endLine);
      assert.match(lines[startLine - 1], /^(?:export\s+)?(?:async\s+)?(?:function|class|const)\s+/);
      assert.equal(lines[endLine - 1], "}");
      const slice = lines.slice(startLine - 1, endLine).join("\n");
      assert.equal(
        checkBalancedDelimiters(slice),
        true,
        `${rel} ${m[1]}:${startLine}-${endLine} has unbalanced delimiters`,
      );
    }
  }
  assert.equal(totalShowCode, 10, "Expected 10 balanced Show the code disclosures across 5 routes");

  // Multi-model specific pack + sibling snapshot invariants
  const mmHtml = fs.readFileSync(path.join(MODEL_DIR, "multi-model", "index.html"), "utf8");
  assert.match(mmHtml, /<div data-model-pack><\/div>[\s\S]*class="stage-cards"/);
  assert.equal((mmHtml.match(/group:\s*false/g) || []).length, 2);
  assert.equal((mmHtml.match(/id:\s*"stage[12]-/g) || []).length, 2);
  assert.equal((mmHtml.match(/label:\s*"Stage [12]\s*·/g) || []).length, 2);
  assert.match(mmHtml, /modelId:\s*"MoritzLaurer\/deberta-v3-xsmall-zeroshot-v1\.1-all-33"/);
  assert.match(mmHtml, /let s1ReleasedAt = -Infinity;/);
  assert.match(mmHtml, /let s2ReleasedAt = -Infinity;/);
  assert.match(mmHtml, /snap\.operation === "clearing"/);
  assert.match(mmHtml, /snap\.operation === "releasing"/);

  // Schemas & prose hygiene
  const suite = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(suite), []);
  const critiqueRaw = fs.readFileSync(path.join(MODEL_DIR, "_questions.json"), "utf8");
  assert.doesNotMatch(critiqueRaw, /@huggingface\/transformers@3\.7\.5[,)]/);
  const critique = JSON.parse(critiqueRaw);
  assert.deepEqual(validateCritique(critique), []);
});
