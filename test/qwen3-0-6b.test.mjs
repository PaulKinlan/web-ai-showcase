// Unit, <think> parser, /no_think formatter, batch parser, OWASP CSV/Markdown/JSON export,
// Stage 2 NLI audit, FIFO worker lifecycle, drop/paste wiring, and static-invariant tests for
// models/qwen3-0-6b/. Browser-free, network-free.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  ARCHITECTURE,
  BATCH_CSV_COLUMNS,
  buildBatchCsvRows,
  buildChatMessages,
  calcTokensPerSec,
  clampMaxNewTokens,
  clampRepetitionPenalty,
  clampTemperature,
  clampTopK,
  clampTopP,
  COMBINED_MULTI_MB,
  computeEntropyBits,
  computeThinkBudgetStats,
  computeTokenStats,
  computeTopKFromLogits,
  CONSISTENCY_DEFAULT_LABELS,
  detectContextColumnIndex,
  detectPromptColumnIndex,
  DEVICE,
  DTYPE,
  escapeCsvCell,
  evaluateAnswerConsistencyAndRisk,
  formatBatchMarkdown,
  formatExportCsv,
  formatExportJson,
  formatPromptWithThinkingMode,
  formatTokenDisplay,
  HIDDEN_SIZE,
  LICENSE_NAME,
  mapNliClassProbabilities,
  MAX_POSITION_EMBEDDINGS,
  MODEL_SIZE_MB,
  MULTI_MODEL_PRESETS,
  normalizeCsvRow,
  NUM_ATTENTION_HEADS,
  NUM_HIDDEN_LAYERS,
  NUM_KEY_VALUE_HEADS,
  ONNX_Q4_BYTES,
  ONNX_Q4F16_BYTES,
  ONNX_Q8_BYTES,
  ONNX_REPO,
  ONNX_SIZE_MB,
  OVERVIEW_PRESETS,
  parseCsvRows,
  parseJsonlOrJsonBatch,
  parsePlainLines,
  parseStreamingThinkBuffer,
  PRACTICAL_STARTER_PRESETS,
  resolveEffectiveThinking,
  SLUG,
  splitThinkTrace,
  STAGE2_ONNX_BYTES,
  STAGE2_ONNX_REPO,
  STAGE2_SIZE_MB,
  stripThinkDirectives,
  TASK,
  TOTAL_DOWNLOAD_BYTES,
  UPSTREAM_MODEL,
  VOCAB_SIZE,
  WILD_STRESS_PROBES,
} from "../models/qwen3-0-6b/qwen3-core.mjs";
import {
  Qwen3Engine,
  wireDropZone,
  wirePasteInput,
  ZeroShotStageClient,
} from "../models/qwen3-0-6b/qwen3.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");
const MODEL_DIR = path.join(ROOT, "models/qwen3-0-6b");

const NON_LITERAL_STAGE_PATTERNS = [
  /\bpipeline\s*\(\s*["'`][^"'`]*["'`]\s*,\s*(?!["'`)\s])/g,
  /(?<![\w$-])modelId\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
  /(?<![\w$-])model\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
  /\bfrom_?pretrained\s*\(\s*(?!["'`)\s])/gi,
];

const close = (a, b, eps = 1e-6) => Math.abs(a - b) < eps;

test("model metadata, exact HF blob sizes, Qwen3ForCausalLM architecture, and presets", () => {
  assert.equal(SLUG, "qwen3-0-6b");
  assert.equal(UPSTREAM_MODEL, "Qwen/Qwen3-0.6B");
  assert.equal(ONNX_REPO, "onnx-community/Qwen3-0.6B-ONNX");
  assert.equal(TASK, "text-generation");
  assert.equal(ARCHITECTURE, "Qwen3ForCausalLM");
  assert.equal(LICENSE_NAME, "Apache-2.0");
  assert.equal(DEVICE, "wasm");
  assert.equal(DTYPE, "q8");
  assert.equal(NUM_HIDDEN_LAYERS, 28);
  assert.equal(HIDDEN_SIZE, 1024);
  assert.equal(NUM_ATTENTION_HEADS, 16);
  assert.equal(NUM_KEY_VALUE_HEADS, 8);
  assert.equal(VOCAB_SIZE, 151936);
  assert.equal(MAX_POSITION_EMBEDDINGS, 40960);

  assert.equal(ONNX_Q8_BYTES, 617_687_575);
  assert.equal(ONNX_Q4_BYTES, 919_096_585);
  assert.equal(ONNX_Q4F16_BYTES, 569_789_750);
  assert.equal(TOTAL_DOWNLOAD_BYTES, 626_816_115);
  assert.equal(ONNX_SIZE_MB, 617.69);
  assert.equal(MODEL_SIZE_MB, 626.82);

  assert.equal(STAGE2_ONNX_REPO, "Xenova/nli-deberta-v3-xsmall");
  assert.equal(STAGE2_ONNX_BYTES, 87_246_587);
  assert.equal(STAGE2_SIZE_MB, 87.25);
  assert.ok(close(COMBINED_MULTI_MB, 714.06));

  assert.ok(OVERVIEW_PRESETS.length >= 4);
  assert.ok(WILD_STRESS_PROBES.length >= 6);
  assert.ok(MULTI_MODEL_PRESETS.length >= 3);
  assert.ok(PRACTICAL_STARTER_PRESETS.qa.content.includes("ticket-1"));
  assert.ok(PRACTICAL_STARTER_PRESETS.extract.content.includes("inv-101"));
});

test("splitThinkTrace, parseStreamingThinkBuffer, and /no_think toggle formatter", () => {
  const full = splitThinkTrace(
    "<think>\n45 min = 0.75 h. 60 / 0.75 = 80.\n</think>\n\nThe speed is 80 km/h.",
  );
  assert.equal(full.hasThinkBlock, true);
  assert.equal(full.closed, true);
  assert.equal(full.budgetExhaustedInThink, false);
  assert.equal(full.think, "45 min = 0.75 h. 60 / 0.75 = 80.");
  assert.equal(full.answer, "The speed is 80 km/h.");

  const cutoff = splitThinkTrace("<think>\nStep 1: let x = 5...");
  assert.equal(cutoff.hasThinkBlock, true);
  assert.equal(cutoff.closed, false);
  assert.equal(cutoff.budgetExhaustedInThink, true);
  assert.equal(cutoff.answer, "");

  const emptyThink = splitThinkTrace("<think>\n\n</think>\n\n42");
  assert.equal(emptyThink.hasThinkBlock, false);
  assert.equal(emptyThink.emptyThinkTag, true);
  assert.equal(emptyThink.answer, "42");

  const direct = splitThinkTrace("Paris is the capital of France.");
  assert.equal(direct.hasThinkBlock, false);
  assert.equal(direct.closed, true);
  assert.equal(direct.answer, "Paris is the capital of France.");

  const streamThinking = parseStreamingThinkBuffer("<think>Calculating 60/0.75", true);
  assert.equal(streamThinking.phase, "thinking");
  assert.equal(streamThinking.thinkText, "Calculating 60/0.75");

  const streamAnswer = parseStreamingThinkBuffer("<think>Done</think>\n80 km/h", true);
  assert.equal(streamAnswer.phase, "answer");
  assert.equal(streamAnswer.answerText, "80 km/h");

  const streamNoThink = parseStreamingThinkBuffer("<think>\n\n</think>\nDirect reply", false);
  assert.equal(streamNoThink.phase, "answer");
  assert.equal(streamNoThink.answerText, "Direct reply");

  assert.equal(stripThinkDirectives("What is 2+2? /no_think"), "What is 2+2?");
  const fmtDirective = formatPromptWithThinkingMode("What is 2+2? /think", false, {
    method: "directive",
  });
  assert.equal(fmtDirective.text, "What is 2+2? /no_think");
  assert.equal(fmtDirective.enableThinking, false);
  assert.equal(
    resolveEffectiveThinking([{ role: "user", content: "Solve /no_think" }], true),
    false,
  );
  assert.equal(resolveEffectiveThinking([{ role: "user", content: "Solve /think" }], false), true);
  assert.equal(resolveEffectiveThinking([{ role: "user", content: "Solve" }], false), false);

  const msgs = buildChatMessages({ systemPrompt: "Be concise.", userPrompt: "Hi" });
  assert.deepEqual(msgs, [
    { role: "system", content: "Be concise." },
    { role: "user", content: "Hi" },
  ]);
});

test("parameter clampers, token/budget stats, softmax top-k, and entropy math", () => {
  assert.equal(clampMaxNewTokens(9999), 768);
  assert.equal(clampMaxNewTokens(2), 8);
  assert.equal(clampTemperature(2.5), 1.5);
  assert.equal(clampTopP(0.01), 0.1);
  assert.equal(clampTopK(0), 1);
  assert.equal(clampRepetitionPenalty(2.0), 1.5);
  assert.equal(calcTokensPerSec(50, 2000), 25);

  const stats = computeTokenStats({
    tokenCount: 6,
    ttftMs: 100,
    totalMs: 600,
    tokenTimestamps: [100, 200, 300, 400, 500, 600],
  });
  assert.equal(stats.tokens, 6);
  assert.equal(stats.ttftMs, 100);
  assert.equal(stats.decodeTokensPerSec, 10);
  assert.equal(stats.medianItlMs, 100);

  const budget = computeThinkBudgetStats({
    thinkTokens: 120,
    answerTokens: 40,
    totalTokens: 160,
    maxNewTokens: 200,
    closed: true,
    budgetExhaustedInThink: false,
  });
  assert.equal(budget.thinkShare, 0.75);
  assert.equal(budget.budgetUsed, 0.8);

  assert.ok(close(computeEntropyBits([0.25, 0.25, 0.25, 0.25]), 2.0));
  assert.equal(formatTokenDisplay(" hello\n"), "␣hello↵");

  const logits = new Float32Array([1.0, 4.0, Number.NaN, 2.0]);
  const topk = computeTopKFromLogits(logits, 2, {
    temperature: 1.0,
    decodeToken: (id) => `t${id}`,
  });
  assert.equal(topk.nanCount, 1);
  assert.equal(topk.topK.length, 2);
  assert.equal(topk.topK[0].tokenId, 1);
  assert.equal(topk.topK[1].tokenId, 3);
  assert.ok(topk.entropyBits > 0);
});

test("batch parsers (.txt/.csv/.jsonl), OWASP formula-safe CSV, Markdown, JSON, and Stage 2 NLI audit", () => {
  const txtItems = parsePlainLines("Line 1\n\nLine 2\n");
  assert.equal(txtItems.length, 2);
  assert.equal(txtItems[0].key, "line-1");

  const csvRows = parseCsvRows('id,prompt,context\nk1,"When is standup?","9:30am"\n');
  assert.equal(csvRows.length, 2);
  assert.equal(detectPromptColumnIndex(csvRows[0]), 1);
  assert.equal(detectContextColumnIndex(csvRows[0]), 2);
  assert.deepEqual(normalizeCsvRow(csvRows[1], 1, 1, { contextCol: 2 }), {
    key: "k1",
    prompt: "When is standup?",
    context: "9:30am",
    taskType: "extraction",
  });

  const jsonlItems = parseJsonlOrJsonBatch(
    '{"id":"j1","prompt":"Extract","context":"Acme $50"}\n{"id":"j2","prompt":"Summarize","context":"Beta"}',
  );
  assert.equal(jsonlItems.length, 2);
  assert.equal(jsonlItems[0].key, "j1");

  // OWASP formula neutralization + 0-row headers
  assert.equal(escapeCsvCell("=cmd()"), "'=cmd()");
  assert.equal(escapeCsvCell("+1+1"), "'+1+1");
  assert.equal(escapeCsvCell("-SUM(A1)"), "'-SUM(A1)");
  assert.equal(escapeCsvCell("@evil"), "'@evil");
  assert.equal(formatExportCsv([], BATCH_CSV_COLUMNS), `${BATCH_CSV_COLUMNS.join(",")}\r\n`);

  const rows = buildBatchCsvRows([
    {
      key: "=k1",
      mode: "no_think",
      prompt: "Q",
      context: "C",
      think: "",
      answer: "+A",
      tokens: 5,
      ms: 100,
      tokPerSec: 50,
      nanCount: 0,
    },
  ]);
  const csv = formatExportCsv(rows, BATCH_CSV_COLUMNS);
  assert.ok(csv.includes("'=k1"));
  assert.ok(csv.includes("'+A"));

  const md = formatBatchMarkdown([{
    key: "k1",
    prompt: "Q?",
    context: "Ctx",
    think: "T",
    answer: "Ans",
    tokens: 10,
    ms: 200,
  }]);
  assert.ok(md.includes("## k1"));
  assert.ok(md.includes("<details><summary>Thinking trace</summary>"));

  const json = JSON.parse(formatExportJson({ total: 1 }));
  assert.equal(json.upstreamModel, UPSTREAM_MODEL);
  assert.equal(json.onnxRepo, ONNX_REPO);
  assert.equal(json.license, LICENSE_NAME);

  // Dynamic classNames NLI mapping
  const mapped = mapNliClassProbabilities(["entailment", "contradiction", "neutral"], [
    0.81,
    0.04,
    0.15,
  ]);
  assert.equal(mapped.entailment, 0.81);
  assert.equal(mapped.contradiction, 0.04);

  const auditGood = evaluateAnswerConsistencyAndRisk({
    answer: "Warehouse B closes at 18:00.",
    nliResult: {
      classNames: ["contradiction", "neutral", "entailment"],
      scored: [
        { label: CONSISTENCY_DEFAULT_LABELS[0], score: 0.89 },
        { label: CONSISTENCY_DEFAULT_LABELS[2], score: 0.08 },
      ],
      nli: [
        { label: CONSISTENCY_DEFAULT_LABELS[0], probs: [0.03, 0.08, 0.89], logits: [-1, 0, 2.5] },
        { label: CONSISTENCY_DEFAULT_LABELS[2], probs: [0.75, 0.17, 0.08], logits: [2, 0.5, -0.5] },
      ],
    },
  });
  assert.equal(auditGood.tone, "good");
  assert.equal(auditGood.verdict, "Grounded & consistent");
});

function createFakeWorker() {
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
      for (const fn of listeners.get(type) || []) fn(payload);
    },
  };
}

test("Qwen3Engine & ZeroShotStageClient enforce FIFO serialization, coalesced load, error teardown, and dispose()", async () => {
  const spawned = [];
  const engine = new Qwen3Engine({
    workerFactory: () => {
      const w = createFakeWorker();
      spawned.push(w);
      return w;
    },
  });

  const l1 = engine.load();
  const l2 = engine.load();
  assert.equal(spawned.length, 1);
  assert.equal(spawned[0].posted.filter((m) => m.type === "load").length, 1);

  spawned[0].emit("message", { data: { type: "error", id: null, message: "Load 404" } });
  await assert.rejects(l1, /Load 404/);
  await assert.rejects(l2, /Load 404/);
  assert.equal(spawned[0].terminated, true);

  const retry = engine.load();
  assert.equal(spawned.length, 2);
  spawned[1].emit("message", {
    data: { type: "ready", device: "wasm", dtype: "q8", sizeMB: MODEL_SIZE_MB },
  });
  const info = await retry;
  assert.equal(info.sizeMB, MODEL_SIZE_MB);

  const g1 = engine.generate({ messages: [{ role: "user", content: "First" }] });
  const g2 = engine.generate({ messages: [{ role: "user", content: "Second" }] });
  assert.equal(spawned[1].posted.filter((m) => m.type === "generate").length, 1);

  const firstId = spawned[1].posted.find((m) => m.type === "generate").id;
  spawned[1].emit("message", {
    data: {
      type: "done",
      id: firstId,
      text: "<think>ok</think>Ans",
      ms: 200,
      ttftMs: 50,
      tokens: 4,
      nanCount: 0,
    },
  });
  const r1 = await g1;
  assert.equal(r1.answer, "Ans");
  assert.equal(spawned[1].posted.filter((m) => m.type === "generate").length, 2);

  engine.dispose("Manual release");
  await assert.rejects(g2, (err) => err?.isDisposed === true && /Manual release/.test(err.message));
  assert.equal(spawned[1].terminated, true);

  // Stage 2 client lifecycle
  const s2Spawned = [];
  const s2 = new ZeroShotStageClient({
    workerFactory: () => {
      const w = createFakeWorker();
      s2Spawned.push(w);
      return w;
    },
  });
  const s2Load = s2.load();
  s2Spawned[0].emit("message", { data: { type: "ready", device: "wasm" } });
  await s2Load;
  const c1 = s2.classify({ text: "hello", labels: ["grounded factual summary"] });
  const cId = s2Spawned[0].posted.find((m) => m.type === "run").id;
  s2Spawned[0].emit("message", {
    data: {
      type: "result",
      id: cId,
      text: "hello",
      classNames: ["contradiction", "neutral", "entailment"],
      scored: [{ label: "grounded factual summary", score: 0.9 }],
      nli: [{ label: "grounded factual summary", probs: [0.02, 0.08, 0.9], logits: [-1, 0, 2.2] }],
      ms: 45,
    },
  });
  const cRes = await c1;
  assert.equal(cRes.audit.tone, "good");
  s2.dispose("done");
  assert.equal(s2Spawned[0].terminated, true);
});

test("wireDropZone & wirePasteInput preserve propagation, clean capture state, and respect defaultPrevented", () => {
  const zoneListeners = new Map();
  const inputListeners = new Map();
  const winListeners = new Map();
  const classes = new Set();
  const fakeWin = {
    addEventListener(t, fn, cap = false) {
      winListeners.set(`${t}:${Boolean(cap)}`, fn);
    },
    removeEventListener(t, _fn, cap = false) {
      winListeners.delete(`${t}:${Boolean(cap)}`);
    },
  };
  const zone = {
    classList: {
      add(c) {
        classes.add(c);
      },
      remove(c) {
        classes.delete(c);
      },
    },
    addEventListener(t, fn) {
      zoneListeners.set(t, fn);
    },
    removeEventListener(t) {
      zoneListeners.delete(t);
    },
  };
  const input = {
    files: [],
    value: "",
    addEventListener(t, fn) {
      inputListeners.set(t, fn);
    },
    removeEventListener(t) {
      inputListeners.delete(t);
    },
  };
  const dropped = [];
  const unwireDrop = wireDropZone(zone, input, (f) => dropped.push(...f), { win: fakeWin });
  zoneListeners.get("dragover")({ preventDefault() {} });
  assert.equal(classes.has("is-drag"), true);
  winListeners.get("drop:true")({});
  assert.equal(classes.has("is-drag"), false);
  zoneListeners.get("drop")({
    preventDefault() {},
    dataTransfer: { files: [{ name: "batch.csv" }] },
  });
  assert.equal(dropped.length, 1);
  unwireDrop();
  assert.equal(winListeners.size, 0);

  const pastedTexts = [];
  const pasteListeners = new Map();
  const pasteWin = {
    addEventListener(t, fn) {
      pasteListeners.set(t, fn);
    },
    removeEventListener(t) {
      pasteListeners.delete(t);
    },
  };
  const unwirePaste = wirePasteInput(
    { onText: (t) => pastedTexts.push(t) },
    { win: pasteWin, doc: { activeElement: null } },
  );
  pasteListeners.get("paste")({
    defaultPrevented: true,
    preventDefault() {},
    clipboardData: { getData: () => "ignored" },
  });
  assert.equal(pastedTexts.length, 0);
  pasteListeners.get("paste")({
    defaultPrevented: false,
    preventDefault() {},
    clipboardData: { items: [], getData: () => "pasted" },
  });
  assert.deepEqual(pastedTexts, ["pasted"]);
  unwirePaste();
});

test("static invariants across all 5 routes, worker lifecycle, tokens, show-code bounds, and schemas", () => {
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
  assert.deepEqual(allFiles.filter((f) => mediaExt.test(f)), []);
  assert.equal(
    fs.existsSync(path.join(MODEL_DIR, "acceptance.json")),
    false,
    "must NOT create acceptance.json",
  );

  const css = fs.readFileSync(path.join(MODEL_DIR, "qwen3.css"), "utf8");
  assert.doesNotMatch(css, /#[0-9a-f]{3,8}\b/i, "qwen3.css must have zero raw hex");
  assert.doesNotMatch(css, /--(?:ok|err)\b/, "qwen3.css must use --good/--bad, never --ok/--err");
  assert.match(css, /min-block-size:\s*44px/);

  const pinRe = /@huggingface\/transformers@([0-9]+\.[0-9]+\.[0-9]+[^/ \t"'<>`\n]*)/g;
  for (const f of allFiles) {
    const src = fs.readFileSync(f, "utf8");
    assert.doesNotMatch(src, /\.innerHTML\b/, `${path.relative(ROOT, f)} must not use .innerHTML`);
    for (const m of src.matchAll(pinRe)) {
      assert.ok(
        /^[0-9]+\.[0-9]+\.[0-9]+$/.test(m[1]),
        `Trailing punctuation on pin "${m[1]}" in ${f}`,
      );
    }
  }

  for (const modFile of ["worker.js", "qwen3.js", "qwen3-core.mjs"]) {
    const src = fs.readFileSync(path.join(MODEL_DIR, modFile), "utf8");
    for (const pat of NON_LITERAL_STAGE_PATTERNS) {
      pat.lastIndex = 0;
      assert.equal(pat.test(src), false, `${modFile} matched non-literal pattern ${pat}`);
    }
  }

  const workerSrc = fs.readFileSync(path.join(MODEL_DIR, "worker.js"), "utf8");
  assert.equal((workerSrc.match(/\bdisposeEpoch\s*\+=\s*1/g) || []).length, 1);
  assert.match(workerSrc, /let opQueue = Promise\.resolve\(\)/);
  assert.match(workerSrc, /const reqDispose = disposeEpoch;/);
  assert.match(workerSrc, /err\?\.cancelledByEpoch \|\| err\?\.isDisposed/);
  assert.match(workerSrc, /mod\.pipeline\("text-generation",\s*"onnx-community\/Qwen3-0\.6B-ONNX"/);

  const routes = [
    { rel: "models/qwen3-0-6b/index.html", canonical: "https://webai.show/models/qwen3-0-6b/" },
    {
      rel: "models/qwen3-0-6b/basics/index.html",
      canonical: "https://webai.show/models/qwen3-0-6b/basics/",
    },
    {
      rel: "models/qwen3-0-6b/practical/index.html",
      canonical: "https://webai.show/models/qwen3-0-6b/practical/",
    },
    {
      rel: "models/qwen3-0-6b/wild/index.html",
      canonical: "https://webai.show/models/qwen3-0-6b/wild/",
    },
    {
      rel: "models/qwen3-0-6b/multi-model/index.html",
      canonical: "https://webai.show/models/qwen3-0-6b/multi-model/",
    },
  ];

  for (const { rel, canonical } of routes) {
    const html = fs.readFileSync(path.join(ROOT, rel), "utf8");
    assert.ok(html.includes(`rel="canonical" href="${canonical}"`), `${rel} missing canonical URL`);
    assert.match(html, /<main id="content" tabindex="-1">/);
    assert.match(html, /<nav class="crumbs"/);
    assert.match(html, /<nav class="ladder-nav"/);
    assert.match(html, /aria-current="page"/);
    assert.match(html, /<footer class="byline">/);
    assert.match(html, /public\/styles\.css/);
    assert.match(html, /qwen3\.css/);
    assert.match(html, /createModelLoader\(/);
    assert.match(html, /modelId:\s*"onnx-community\/Qwen3-0\.6B-ONNX"/);
    assert.match(html, /onDispose:/);
    assert.match(html, /pagehide/);
    assert.doesNotMatch(html, /--(?:ok|err)\b/);

    const detailsMatches = [
      ...html.matchAll(/<details class="show-code"([^>]*)>([\s\S]*?)<\/details>/g),
    ];
    assert.ok(detailsMatches.length >= 2, `${rel} must include >= 2 Show-the-code panels`);
    for (const [, attrs, inner] of detailsMatches) {
      assert.match(inner, /<summary>[^<]+<\/summary>/);
      const srcMatch = attrs.match(/data-src="([^"]+)"/);
      const linesMatch = attrs.match(/data-lines="(\d+)-(\d+)"/);
      assert.ok(srcMatch && linesMatch, `${rel} show-code must specify data-src and data-lines`);
      const targetFile = path.resolve(path.dirname(path.join(ROOT, rel)), srcMatch[1]);
      const lineCount = fs.readFileSync(targetFile, "utf8").split("\n").length;
      const start = Number(linesMatch[1]);
      const end = Number(linesMatch[2]);
      assert.ok(
        start >= 1 && end >= start && end <= lineCount,
        `${rel} data-lines ${start}-${end} out of bounds`,
      );
    }
  }

  const mmHtml = fs.readFileSync(path.join(MODEL_DIR, "multi-model/index.html"), "utf8");
  assert.match(mmHtml, /<div data-model-pack><\/div>/);
  assert.ok(
    mmHtml.indexOf("<div data-model-pack></div>") < mmHtml.indexOf('class="q3-stage-cards"'),
  );
  assert.equal((mmHtml.match(/group:\s*false/g) || []).length, 2);
  assert.equal((mmHtml.match(/createModelPack\(/g) || []).length, 1);
  assert.match(mmHtml, /s1ReleasedAt\s*=\s*-Infinity/);
  assert.match(mmHtml, /s2ReleasedAt\s*=\s*-Infinity/);
  assert.match(mmHtml, /getSnapshot\?\.\(\)/);
  assert.doesNotMatch(mmHtml, /snap\?\.status/);
  assert.match(mmHtml, /snap\?\.state\s*===\s*"released"/);
  assert.match(mmHtml, /snap\?\.isReady\s*\|\|\s*snap\?\.state\s*===\s*"ready"/);
  assert.match(mmHtml, /data-lines="443-518"/);
  assert.match(mmHtml, /contextInput\.addEventListener\("input",\s*clearInputError\)/);
  assert.match(mmHtml, /questionInput\.addEventListener\("input",\s*clearInputError\)/);
  assert.match(mmHtml, /labelsInput\.addEventListener\("input",\s*clearInputError\)/);
  assert.match(mmHtml, /"onnx-community\/Qwen3-0\.6B-ONNX"/);
  assert.match(mmHtml, /"Xenova\/nli-deberta-v3-xsmall"/);

  const overviewHtml = fs.readFileSync(path.join(MODEL_DIR, "index.html"), "utf8");
  assert.match(overviewHtml, /promptInput\.addEventListener\("input",\s*clearInputError\)/);
  assert.match(
    overviewHtml,
    /isLocked:\s*\(\)\s*=>\s*busy\s*\|\|\s*readingFile[\s\S]*isLocked:\s*\(\)\s*=>\s*busy\s*\|\|\s*readingFile/,
  );
  assert.match(overviewHtml, /wirePasteInput\([\s\S]*onText:[\s\S]*hasInputError\s*=\s*false;/);

  const basicsHtml = fs.readFileSync(path.join(MODEL_DIR, "basics/index.html"), "utf8");
  assert.match(basicsHtml, /function clearInputError\(\)/);
  assert.match(basicsHtml, /promptInput\.addEventListener\("input",\s*clearInputError\)/);
  assert.match(basicsHtml, /function selectPreset[\s\S]*?clearInputError\(\);/);

  const practicalHtml = fs.readFileSync(path.join(MODEL_DIR, "practical/index.html"), "utf8");
  assert.match(practicalHtml, /function clearInputError\(\)/);
  assert.match(practicalHtml, /function applyStarter[\s\S]*?clearInputError\(\);/);
  assert.match(
    practicalHtml,
    /modeSelect\.addEventListener\("change",\s*\(\)\s*=>\s*\{[\s\S]*?clearInputError\(\);/,
  );
  assert.match(
    practicalHtml,
    /isLocked:\s*\(\)\s*=>\s*busy\s*\|\|\s*readingFile[\s\S]*isLocked:\s*\(\)\s*=>\s*busy\s*\|\|\s*readingFile/,
  );
  assert.match(practicalHtml, /wirePasteInput\([\s\S]*onText:[\s\S]*hasInputError\s*=\s*false;/);

  const wildHtml = fs.readFileSync(path.join(MODEL_DIR, "wild/index.html"), "utf8");
  assert.match(wildHtml, /function clearInputError\(\)/);
  assert.match(wildHtml, /probePromptInput\.addEventListener\("input",\s*clearInputError\)/);
  assert.match(wildHtml, /function applyProbe[\s\S]*?clearInputError\(\);/);

  const conf = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(conf), []);
  if (fs.existsSync(path.join(MODEL_DIR, "_questions.json"))) {
    const q = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "_questions.json"), "utf8"));
    assert.deepEqual(validateCritique(q), []);
  }
});
