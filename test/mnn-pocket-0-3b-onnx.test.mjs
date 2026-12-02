import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, it } from "node:test";
import { fileURLToPath } from "node:url";
import vm from "node:vm";

import {
  ARCHITECTURE,
  BASE_MODEL_ID,
  buildChatMlPrompt,
  buildNeedleHaystack,
  buildPresetMessages,
  buildRagMessages,
  buildTicketMessages,
  buildWildMessages,
  buildZeroContextMessages,
  COMBINED_MULTI_SIZE_MB,
  compareCompletions,
  computeGenerationStats,
  CONFIG_BYTES,
  cosineSimilarity,
  countNonFinite,
  csvCell,
  DEVICE,
  DTYPE,
  EOS_TOKEN_IDS,
  evaluatePresetOutput,
  evaluateWildRegime,
  extractJson,
  FAMILY,
  GENERATION_CONFIG_BYTES,
  getOverviewPreset,
  gradeJsonCompletion,
  LICENSE,
  MODALITY,
  MODEL_ID,
  MODEL_SIZE_MB,
  NEEDLE_CODE,
  ONNX_BYTES,
  ONNX_FILE,
  OVERVIEW_PRESETS,
  parseThinkBlocks,
  PRACTICAL_TICKETS,
  RAG_CORPUS,
  RAG_QUESTIONS,
  rankPassages,
  repetitionStats,
  REVISION,
  scoreGrounding,
  segmentChatMl,
  SLUG,
  SPECIAL_TOKENS,
  STAGE0,
  STAGE1_BYTES,
  STAGE1_MODEL_ID,
  STAGE1_SIZE_MB,
  summarizeQueue,
  TASK,
  TICKET_SCHEMA,
  toCsv,
  TOKENIZER_BYTES,
  TOKENIZER_CONFIG_BYTES,
  TOTAL_BYTES,
  TRANSFORMERS_VERSION,
  validateSchema,
  validateTextUpload,
  WILD_REGIMES,
} from "../models/mnn-pocket-0-3b-onnx/mnn-core.mjs";
import { isDisposedError, MiniLmStageClient, MnnEngine } from "../models/mnn-pocket-0-3b-onnx/mnn.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const REPO_ROOT = fileURLToPath(new URL("..", import.meta.url));
const MODEL_DIR = join(REPO_ROOT, "models", "mnn-pocket-0-3b-onnx");
const ROUTE_FILES = ["index.html", "basics/index.html", "practical/index.html", "wild/index.html", "multi-model/index.html"];

function createMockWorker(url) {
  const listeners = { message: [], error: [], messageerror: [] };
  const posted = [];
  let terminated = false;
  return {
    url: String(url),
    posted,
    get terminated() {
      return terminated;
    },
    addEventListener(type, fn) {
      listeners[type]?.push(fn);
    },
    postMessage(msg) {
      posted.push(msg);
    },
    terminate() {
      terminated = true;
    },
    emit(type, payload) {
      for (const fn of [...(listeners[type] || [])]) fn(type === "message" ? { data: payload } : payload);
    },
  };
}

describe("mnn-pocket-0-3b-onnx verified model contract", () => {
  it("pins the exact HF id, revision, task, license, dtype and decimal byte budget", () => {
    assert.equal(SLUG, "mnn-pocket-0-3b-onnx");
    assert.equal(MODEL_ID, "onnx-community/MNN-Pocket-0.3B-ONNX");
    assert.equal(BASE_MODEL_ID, "taobao-mnn/MNN-Pocket-0.3B");
    assert.equal(REVISION, "e16a91daf9a044ed57a28692837d20cd2a75a08f");
    assert.equal(TASK, "text-generation");
    assert.equal(MODALITY, "text");
    assert.equal(FAMILY, "mnn-pocket");
    assert.equal(LICENSE, "apache-2.0");
    assert.equal(DTYPE, "int8");
    assert.equal(DEVICE, "wasm");
    assert.equal(TRANSFORMERS_VERSION, "3.7.5");
    assert.equal(ONNX_FILE, "onnx/model_int8.onnx");
    assert.equal(ONNX_BYTES, 363746041);
    assert.equal(TOKENIZER_BYTES, 4766512);
    assert.equal(TOKENIZER_CONFIG_BYTES, 5406);
    assert.equal(CONFIG_BYTES, 1354);
    assert.equal(GENERATION_CONFIG_BYTES, 140);
    assert.equal(TOTAL_BYTES, 368519453);
    assert.equal(MODEL_SIZE_MB, 368.5);
    assert.equal(Math.round(TOTAL_BYTES / 1e5) / 10, MODEL_SIZE_MB, "sizeMB is decimal MB of the int8 download");
    assert.equal(STAGE1_MODEL_ID, "Xenova/all-MiniLM-L6-v2");
    assert.equal(STAGE1_BYTES, 23685047);
    assert.equal(STAGE1_SIZE_MB, 23.7);
    assert.equal(COMBINED_MULTI_SIZE_MB, Math.round((TOTAL_BYTES + STAGE1_BYTES) / 1e5) / 10);
  });

  it("records the Qwen3 architecture, ChatML special tokens and Stage 0 throughput honestly", () => {
    assert.equal(ARCHITECTURE.className, "Qwen3ForCausalLM");
    assert.equal(ARCHITECTURE.layers, 28);
    assert.equal(ARCHITECTURE.hiddenSize, 896);
    assert.equal(ARCHITECTURE.attentionHeads, 14);
    assert.equal(ARCHITECTURE.kvHeads, 2);
    assert.equal(ARCHITECTURE.maxPositions, 40960);
    assert.equal(SPECIAL_TOKENS["<|im_start|>"], 65511);
    assert.equal(SPECIAL_TOKENS["<|im_end|>"], 65512);
    assert.equal(SPECIAL_TOKENS["<think>"], 65534);
    assert.deepEqual([...EOS_TOKEN_IDS], [65512, 65510]);
    assert.equal(STAGE0.cpuWasm375.decodeTokPerSec, 57.1);
    assert.equal(STAGE0.webgpuInt8_432.decodeTokPerSec, 9.1);
    assert.equal(Math.round((STAGE0.cpuWasm432.decodeTokPerSec / STAGE0.webgpuInt8_432.decodeTokPerSec) * 10) / 10, 5.8);
  });
});

describe("mnn-pocket-0-3b-onnx prompt formatting, JSON grading and statistics", () => {
  it("renders ChatML exactly like chat_template.jinja with optional think + assistant prefill", () => {
    const msgs = [
      { role: "system", content: "S" },
      { role: "user", content: "U" },
    ];
    assert.equal(buildChatMlPrompt(msgs), "<|im_start|>system\nS<|im_end|>\n<|im_start|>user\nU<|im_end|>\n<|im_start|>assistant\n");
    assert.ok(buildChatMlPrompt(msgs, { thinkPrefill: true }).endsWith("<|im_start|>assistant\n<think>\n\n</think>\n\n"));
    assert.ok(buildChatMlPrompt(msgs, { assistantPrefill: "{" }).endsWith("assistant\n{"));
    assert.equal(buildChatMlPrompt([{ role: "user", content: "x" }], { addGenerationPrompt: false }), "<|im_start|>user\nx<|im_end|>\n");
    const segs = segmentChatMl(buildChatMlPrompt(msgs));
    assert.deepEqual(segs.filter((s) => s.kind === "special").map((s) => s.id), [65511, 65512, 65511, 65512, 65511]);
  });

  it("splits <think> traces honestly (present, unclosed, stray close, absent)", () => {
    assert.deepEqual(parseThinkBlocks("<think>plan</think>Answer"), { hadThink: true, unclosed: false, thinking: "plan", answer: "Answer" });
    assert.equal(parseThinkBlocks("<think>still going").unclosed, true);
    assert.equal(parseThinkBlocks("trace</think> done").answer, "done");
    assert.deepEqual(parseThinkBlocks("plain"), { hadThink: false, unclosed: false, thinking: "", answer: "plain" });
  });

  it("extracts JSON from fences / prose / think traces and validates the schema subset", () => {
    assert.deepEqual(extractJson('```json\n{"a": 1}\n```').value, { a: 1 });
    assert.deepEqual(extractJson('Sure! {"a": {"b": "}"}} trailing').value, { a: { b: "}" } });
    assert.deepEqual(extractJson('<think>{"no": 1}</think>{"yes": 2}').value, { yes: 2 });
    assert.equal(extractJson("no json here").ok, false);
    assert.match(extractJson('{"a": 1, "b": ').error, /Unterminated|Malformed/);
    assert.deepEqual(extractJson('{bad} then {"ok": true}').value, { ok: true });

    const good = { category: "billing", severity: "medium", component: "payments", summary: "Double charge on invoice." };
    assert.equal(validateSchema(good, TICKET_SCHEMA).valid, true);
    const bad = validateSchema({ category: "money", severity: "medium", component: "x", summary: 3 }, TICKET_SCHEMA);
    assert.equal(bad.valid, false);
    assert.ok(bad.errors.some((e) => e.includes("not in")));
    assert.ok(bad.errors.some((e) => e.includes("expected string")));
    assert.ok(validateSchema([], TICKET_SCHEMA).errors[0].includes("expected object"));
    const g = gradeJsonCompletion(JSON.stringify(good), TICKET_SCHEMA);
    assert.equal(g.jsonValid && g.schemaValid, true);
  });

  it("computes NaN-free TTFT / decode throughput and counts non-finite values", () => {
    assert.deepEqual(computeGenerationStats({ ttftMs: 139, genMs: 1139, generatedTokens: 58 }), {
      ttftMs: 139,
      genMs: 1139,
      generatedTokens: 58,
      decodeTokPerSec: 57,
      e2eTokPerSec: 50.9,
    });
    const zero = computeGenerationStats({ ttftMs: NaN, genMs: 0, generatedTokens: 0 });
    assert.equal(countNonFinite(zero), 0);
    assert.equal(zero.decodeTokPerSec, 0);
    assert.equal(countNonFinite({ a: [1, NaN, { b: Infinity }], c: 2 }), 2);
  });

  it("measures repetition and determinism", () => {
    const loop = repetitionStats("edge edge edge edge is fast is fast is fast");
    const varied = repetitionStats("edge models keep data private and respond quickly offline");
    assert.ok(loop.distinct1 < varied.distinct1);
    assert.ok(loop.repeatedTrigramRatio > 0);
    assert.equal(loop.maxRun, 4);
    assert.equal(varied.repeatedTrigramRatio, 0);
    assert.equal(compareCompletions("same", "same").identical, true);
    const diff = compareCompletions("alpha beta", "alpha gamma");
    assert.equal(diff.identical, false);
    assert.equal(diff.firstDiffChar, 6);
    assert.equal(diff.wordJaccard, 0.333);
  });

  it("neutralises CSV injection (OWASP) and quotes RFC-4180 cells", () => {
    for (const bad of ["=CMD()", "+1", "-2+3", "@SUM(A1)", "\tx"]) assert.ok(csvCell(bad).replace(/^"/, "").startsWith("'"), bad);
    assert.equal(csvCell('a,"b"'), '"a,""b"""');
    const csv = toCsv(["id", "text"], [{ id: "T-1", text: "=HYPERLINK()" }]);
    assert.equal(csv, "id,text\nT-1,'=HYPERLINK()\n");
  });

  it("rejects .exe / binary / oversize uploads and accepts .txt/.md/.json", () => {
    assert.equal(validateTextUpload({ name: "bad.exe", size: 10 }).ok, false);
    assert.match(validateTextUpload({ name: "bad.exe", size: 10 }).error, /\.txt, \.md, or \.json/);
    assert.equal(validateTextUpload({ name: "a.txt", size: 0 }).ok, false);
    assert.equal(validateTextUpload({ name: "a.txt", size: 999999 }).ok, false);
    assert.match(validateTextUpload({ name: "x.txt", size: 6 }, new Uint8Array([0x4d, 0x5a, 1, 2])).error, /executable/);
    assert.match(validateTextUpload({ name: "x.md", size: 6 }, new Uint8Array([65, 0, 66])).error, /NUL/);
    assert.equal(validateTextUpload({ name: "notes.MD", size: 20 }, new TextEncoder().encode("# hi")).ok, true);
    assert.equal(validateTextUpload({ name: "d.json", size: 2 }).ext, ".json");
  });
});

describe("mnn-pocket-0-3b-onnx ladder fixtures and graders", () => {
  it("ships the 4 Overview presets with honest per-kind graders", () => {
    assert.deepEqual(OVERVIEW_PRESETS.map((p) => p.id), ["json-extract", "doc-summary", "sql-regex", "tool-router"]);
    const json = getOverviewPreset("json-extract");
    const perfect = evaluatePresetOutput(json, JSON.stringify(json.expect));
    assert.equal(perfect.schemaValid, true);
    assert.equal(perfect.fieldAccuracy, 100);
    const tool = evaluatePresetOutput(getOverviewPreset("tool-router"), '<tool_call>\n{"name": "convert_currency", "arguments": {"amount": 250, "from": "USD", "to": "EUR"}}\n</tool_call>');
    assert.equal(tool.toolCorrect, true);
    assert.equal(tool.schemaValid, true);
    const arrayArgs = evaluatePresetOutput(getOverviewPreset("tool-router"), '{"name": "convert_currency", "arguments": ["250 US dollars"]}');
    assert.equal(arrayArgs.toolCorrect, true);
    assert.equal(arrayArgs.schemaValid, false);
    const wrongTool = evaluatePresetOutput(getOverviewPreset("tool-router"), '{"name": "get_weather", "arguments": {"city": "Paris"}}');
    assert.equal(wrongTool.toolCorrect, false);
    const toolsPrompt = buildChatMlPrompt(buildPresetMessages(getOverviewPreset("tool-router")), { tools: getOverviewPreset("tool-router").tools });
    assert.ok(toolsPrompt.includes("# Tools") && toolsPrompt.includes('"name": "convert_currency"') && toolsPrompt.includes("<tool_call>"));
    const sql = evaluatePresetOutput(getOverviewPreset("sql-regex"), "SELECT customer_id, SUM(total_cents) FROM orders WHERE status='paid' GROUP BY customer_id ORDER BY 2 DESC LIMIT 5");
    assert.equal(sql.coveragePct, 100);
    const msgs = buildPresetMessages(json, "custom doc");
    assert.equal(msgs[0].role, "system");
    assert.ok(msgs.at(-1).content.includes("custom doc"));
    assert.ok(msgs.at(-1).content.startsWith("custom doc"), "json preset puts the instruction after the document");
    assert.equal(json.prefill, '{"name": "');
    assert.deepEqual(WILD_REGIMES.map((r) => typeof r.prefill), ["string", "string", "string", "string"]);
  });

  it("builds ticket prompts and summarises a queue without NaN", () => {
    assert.equal(PRACTICAL_TICKETS.length, 8);
    assert.equal(new Set(PRACTICAL_TICKETS.map((t) => t.expectCategory)).size, 6);
    assert.ok(buildTicketMessages(PRACTICAL_TICKETS[0]).at(-1).content.includes("T-101"));
    const s = summarizeQueue([
      { status: "done", jsonValid: true, schemaValid: true, categoryCorrect: true, genMs: 1000, decodeTokPerSec: 50 },
      { status: "done", jsonValid: true, schemaValid: false, categoryCorrect: false, genMs: 2000, decodeTokPerSec: 40 },
      { status: "cancelled" },
    ]);
    assert.equal(s.completed, 2);
    assert.equal(s.schemaValidRatePct, 50);
    assert.equal(s.jsonValidRatePct, 100);
    assert.equal(s.meanGenMs, 1500);
    assert.equal(s.meanTokPerSec, 45);
    assert.equal(s.nanTotal, 0);
    assert.equal(summarizeQueue([]).schemaValidRatePct, 0);
  });

  it("defines 4 Wild regimes whose faithfulness checks accept truth and reject distractors", () => {
    assert.deepEqual(WILD_REGIMES.map((r) => r.id), ["noisy-json-log", "ambiguous-query", "multi-hop-distractor", "long-context-needle"]);
    const truth = [
      '{"service": "payments-api", "status": 502, "error": "upstream timeout after 30000ms"}',
      '{"needs_clarification": true, "question": "Which device: Kitchen Light, Kitchen Speaker or Garage Light?"}',
      '{"answer": "Marta Okafor", "evidence": "Fact A + Fact B"}',
      `{"code": "${NEEDLE_CODE}", "station": 7}`,
    ];
    const wrong = [
      '{"service": "cdn-edge", "status": 200, "error": "none"}',
      '{"needs_clarification": false, "question": "Turning off Kitchen Light"}',
      '{"answer": "Jonas Weber"}',
      '{"code": "VX-0000", "station": 7}',
    ];
    WILD_REGIMES.forEach((r, i) => {
      assert.equal(evaluateWildRegime(r, truth[i]).faithful, true, `${r.id} truth`);
      assert.equal(evaluateWildRegime(r, wrong[i]).faithful, false, `${r.id} distractor`);
      assert.equal(evaluateWildRegime(r, "prose only").jsonValid, false);
      assert.equal(buildWildMessages(r).length, 2);
    });
    const hay = buildNeedleHaystack(2000, "NEEDLE-SENTENCE.");
    assert.ok(hay.length >= 2000 && hay.length <= 2120, `haystack ~2k chars (${hay.length})`);
    assert.ok(hay.includes("NEEDLE-SENTENCE."));
    assert.ok(WILD_REGIMES[3].input.includes(NEEDLE_CODE));
    assert.ok(WILD_REGIMES[3].input.length >= 2000);
  });

  it("computes exact cosine, ranks passages and scores grounding / hallucination risk", () => {
    assert.equal(cosineSimilarity([1, 0], [1, 0]), 1);
    assert.equal(cosineSimilarity([1, 0], [0, 1]), 0);
    assert.ok(Math.abs(cosineSimilarity([2, 0], [1, 1]) - Math.SQRT1_2) < 1e-12, "no unit-norm assumption");
    assert.equal(cosineSimilarity([0, 0], [1, 1]), 0);
    const passages = [{ id: "A" }, { id: "B" }, { id: "C" }];
    const { top, ranked } = rankPassages([1, 0], [[0, 1], [1, 0.1], [0.5, 0.5]], passages, 2);
    assert.deepEqual(top.map((p) => p.id), ["B", "C"]);
    assert.equal(ranked.length, 3);
    assert.equal(RAG_CORPUS.length, 8);
    assert.equal(RAG_QUESTIONS.length, 4);
    const grounded = scoreGrounding("The HX-9 throttles its NPU at 78 °C and shuts down at 92 °C.", ["78", "92"]);
    assert.equal(grounded.recallPct, 100);
    assert.equal(grounded.risk, "low");
    assert.deepEqual(grounded.unsupportedNumbers, []);
    const invented = scoreGrounding("The HX-9 throttles at 85 °C and shuts down at 105 °C.", ["78", "92"]);
    assert.equal(invented.risk, "high");
    assert.deepEqual(invented.unsupportedNumbers, ["85", "105"]);
    assert.equal(scoreGrounding("Not in the provided passages.", ["48"]).abstained, true);
    const steps = scoreGrounding("Steps:\n1. Hold the reset button for 12 seconds.\n2. Wait for the amber LED.", ["12", "amber"]);
    assert.deepEqual(steps.unsupportedNumbers, [], "list ordinals are not numeric claims");
    assert.equal(steps.risk, "low");
    assert.ok(buildRagMessages("Q?", RAG_CORPUS.slice(0, 2))[1].content.includes("[2]"));
    assert.equal(buildZeroContextMessages("Q?")[1].content, "Q?");
  });
});

describe("mnn-pocket-0-3b-onnx worker clients", () => {
  it("MnnEngine coalesces load, serialises FIFO generation, streams tokens, interrupts and disposes cleanly", async () => {
    const mocks = [];
    const engine = new MnnEngine({ workerFactory: (url) => (mocks.push(createMockWorker(url)), mocks.at(-1)) });
    const p1 = engine.load();
    const p2 = engine.load();
    assert.equal(mocks.length, 1);
    assert.ok(mocks[0].url.endsWith("/models/mnn-pocket-0-3b-onnx/worker.js"));
    assert.deepEqual(mocks[0].posted, [{ type: "load" }]);
    mocks[0].emit("message", { type: "ready", device: "wasm", dtype: "int8", sizeMB: 368.5, loadMs: 1200, wasmThreads: 4 });
    const [i1, i2] = await Promise.all([p1, p2]);
    assert.equal(i1.dtype, "int8");
    assert.equal(i2.wasmThreads, 4);

    const tokens = [];
    const g1 = engine.generate({ messages: [{ role: "user", content: "a" }], prefill: "{" }, { onToken: (t) => tokens.push(t.text) });
    const g2 = engine.generate({ messages: [{ role: "user", content: "b" }] });
    const gens = () => mocks[0].posted.filter((m) => m.type === "generate");
    assert.equal(gens().length, 1, "only one generation in flight");
    assert.equal(gens()[0].prefill, "{");
    const id1 = gens()[0].id;
    mocks[0].emit("message", { type: "token", id: id1, text: "{\"a\"", tokens: 2 });
    engine.interrupt();
    assert.deepEqual(mocks[0].posted.at(-1), { type: "interrupt" });
    mocks[0].emit("message", { type: "result", id: id1, text: "{\"a\": 1}", stopReason: "interrupted" });
    const r1 = await g1;
    assert.equal(r1.stopReason, "interrupted");
    assert.deepEqual(tokens, ["{\"a\""]);
    assert.equal(gens().length, 2, "FIFO drains the second job");

    engine.dispose("test release");
    await assert.rejects(g2, (err) => isDisposedError(err));
    assert.equal(mocks[0].terminated, true);
    assert.equal(mocks[0].posted.at(-1).type, "dispose");
    await assert.rejects(engine.generate({ messages: [] }), /not initialised/);

    const crash = engine.load();
    mocks[1].emit("error", { message: "simulated WASM OOM" });
    await assert.rejects(crash, /simulated WASM OOM/);
    assert.equal(mocks[1].terminated, true);
    const retry = engine.load();
    assert.equal(mocks.length, 3);
    mocks[2].emit("message", { type: "ready", device: "wasm" });
    assert.equal((await retry).device, "wasm");
    const tk = engine.tokenize("<|im_start|>");
    mocks[2].emit("message", { type: "tokenized", id: mocks[2].posted.at(-1).id, ids: [65511], pieces: ["<|im_start|>"], count: 1 });
    assert.deepEqual((await tk).ids, [65511]);
    mocks[2].emit("message", { type: "error", id: null, message: "late" });
  });

  it("MnnEngine shares a SharedArrayBuffer Stop flag (reset per job, set by interrupt) when cross-origin isolated", async () => {
    const mocks = [];
    const engine = new MnnEngine({ shared: true, workerFactory: (url) => (mocks.push(createMockWorker(url)), mocks.at(-1)) });
    assert.equal(engine.canInterruptMidGeneration, true);
    const p = engine.load();
    mocks[0].emit("message", { type: "ready" });
    await p;
    const flag = new Int32Array(engine.interruptFlag);
    Atomics.store(flag, 0, 1);
    const g = engine.generate({ messages: [{ role: "user", content: "x" }] });
    const msg = mocks[0].posted.at(-1);
    assert.equal(msg.interruptFlag, engine.interruptFlag, "the same shared buffer travels with the job");
    assert.equal(Atomics.load(flag, 0), 0, "flag reset before dispatch");
    engine.interrupt();
    assert.equal(Atomics.load(flag, 0), 1, "interrupt flips the shared flag");
    mocks[0].emit("message", { type: "result", id: msg.id, text: "", stopReason: "interrupted" });
    assert.equal((await g).stopReason, "interrupted");
    assert.equal(new MnnEngine({ shared: false }).canInterruptMidGeneration, false);
    const worker = readFileSync(join(MODEL_DIR, "worker.js"), "utf8");
    assert.ok(worker.includes("Atomics.load(flag, 0) === 1"), "worker polls the shared flag per token");
  });

  it("MiniLmStageClient reuses the built minilm-embeddings worker and its run/result protocol", async () => {
    const mocks = [];
    const client = new MiniLmStageClient({ workerFactory: (url) => (mocks.push(createMockWorker(url)), mocks.at(-1)) });
    const p = client.load();
    assert.ok(mocks[0].url.endsWith("/models/minilm-embeddings/worker.js"));
    mocks[0].emit("message", { type: "ready", device: "wasm" });
    const info = await p;
    assert.equal(info.dtype, "q8");
    assert.equal(info.sizeMB, 23.7);
    const e = client.embed(["a", "b"]);
    const msg = mocks[0].posted.at(-1);
    assert.equal(msg.type, "run");
    assert.deepEqual(msg.texts, ["a", "b"]);
    mocks[0].emit("message", { type: "result", id: msg.id, embeddings: [[1, 0], [0, 1]], dim: 2, ms: 12 });
    assert.equal((await e).embeddings.length, 2);
    const workerSrc = readFileSync(join(REPO_ROOT, "models", "minilm-embeddings", "worker.js"), "utf8");
    assert.ok(workerSrc.includes('"Xenova/all-MiniLM-L6-v2"') && workerSrc.includes('type === "run"'));
    client.dispose();
    assert.equal(mocks[0].terminated, true);
  });
});

describe("mnn-pocket-0-3b-onnx static design-system, runtime-pin, show-code and schema invariants", () => {
  it("is Node-only (no deno.json) and uses the shared 3.7.5 pin with zero local override", () => {
    assert.equal(existsSync(join(REPO_ROOT, "deno.json")), false);
    const worker = readFileSync(join(MODEL_DIR, "worker.js"), "utf8");
    assert.ok(worker.includes('import { TRANSFORMERS_URL } from "../../lib/webai.js"'));
    assert.ok(!/@huggingface\/transformers@/.test(worker), "no local transformers.js version pin");
    assert.ok(worker.includes('dtype: "int8"') && worker.includes('device: "wasm"'));
    assert.ok(worker.includes("InterruptableStoppingCriteria") && worker.includes("TextStreamer"));
    assert.ok(readFileSync(join(REPO_ROOT, "lib", "webai.js"), "utf8").includes("@huggingface/transformers@3.7.5"));
  });

  it("enforces zero innerHTML, zero raw hex, zero dashed borders / 999px pills / --ok/--err, [hidden], shared hooks", () => {
    const css = readFileSync(join(MODEL_DIR, "mnn.css"), "utf8");
    assert.ok(/\[hidden\]\s*\{\s*display:\s*none\s*!important;?\s*\}/.test(css));
    assert.ok(!/#[0-9a-fA-F]{3,8}\b/.test(css), "mnn.css raw hex");
    assert.ok(!/dashed/i.test(css), "mnn.css dashed");
    assert.ok(!/999px|9999px/.test(css), "mnn.css pill radius");
    assert.ok(!/--ok\b|--err\b/.test(css), "mnn.css --ok/--err");
    for (const rel of ["mnn.js", "mnn-core.mjs", "worker.js"]) {
      const src = readFileSync(join(MODEL_DIR, rel), "utf8");
      assert.ok(!/\.innerHTML\b|\.outerHTML\b|insertAdjacentHTML/.test(src), `${rel} innerHTML`);
      assert.ok(!/["'`]#[0-9a-fA-F]{3,8}["'`]/.test(src), `${rel} raw hex`);
    }
    for (const rel of ROUTE_FILES) {
      const html = readFileSync(join(MODEL_DIR, rel), "utf8");
      assert.ok(!/\.innerHTML\b|\.outerHTML\b|insertAdjacentHTML/.test(html), `${rel} innerHTML`);
      const noIcon = html.replace(/href="data:image\/svg\+xml,[^"]*"/g, "");
      assert.ok(!/#[0-9a-fA-F]{3,8}\b/.test(noIcon), `${rel} raw hex outside SVG icon`);
      assert.ok(!/dashed|999px|var\(--(?:ok|err)\)/.test(html), `${rel} banned style`);
      assert.ok(html.includes("createModelLoader"), `${rel} createModelLoader`);
      assert.ok(html.includes("lib/show-code.js"), `${rel} show-code`);
      assert.ok(html.includes('role="status"'), `${rel} live status`);
      assert.ok(html.includes('"onnx-community/MNN-Pocket-0.3B-ONNX"'), `${rel} literal model id`);
      assert.ok(!/@\d+\.\d+\.\d+[.,;)]/.test(html), `${rel} trailing punctuation after @version`);
    }
    const overview = readFileSync(join(MODEL_DIR, "index.html"), "utf8");
    assert.ok(overview.includes("onnx-community/MNN-Pocket-0.3B-ONNX") && overview.includes("text-generation"));
    assert.ok(overview.includes("368.5 MB") && overview.includes("Apache-2.0"));
    assert.ok(/5\.8×/.test(overview) && overview.includes("9.1 tok/s"), "WebGPU slowdown disclosed");
    assert.ok(overview.includes('accept=".txt,.md,.json'));
    const multi = readFileSync(join(MODEL_DIR, "multi-model/index.html"), "utf8");
    assert.ok(multi.includes("createModelPack") && multi.includes("tuckIndividual: true"));
    assert.ok(multi.includes('"Xenova/all-MiniLM-L6-v2"'));
    const packPos = multi.indexOf("data-model-pack");
    assert.ok(packPos > 0 && multi.indexOf("stage-cards") > packPos, "pack bar before stage cards");
  });

  it("maps every show-code range to a complete, balanced, vm.Script-parseable function or class", () => {
    let checked = 0;
    for (const rel of ROUTE_FILES) {
      const routePath = join(MODEL_DIR, rel);
      const html = readFileSync(routePath, "utf8");
      for (const m of html.matchAll(/data-src="([^"]+)"\s+data-lines="(\d+)-(\d+)"/g)) {
        const [, srcRel, s, e] = m;
        const start = Number(s);
        const end = Number(e);
        const lines = readFileSync(join(routePath, "..", srcRel), "utf8").split("\n");
        assert.ok(start >= 1 && end <= lines.length && end > start, `${rel} range ${start}-${end}`);
        const slice = lines.slice(start - 1, end).join("\n");
        assert.match(lines[start - 1], /^(export\s+)?(async\s+)?(function|class)\s/, `${rel} ${srcRel}:${start} starts a declaration`);
        assert.equal((slice.match(/\{/g) || []).length, (slice.match(/\}/g) || []).length, `${rel} ${srcRel}:${start}-${end} braces`);
        assert.equal(lines[end - 1].trim(), "}", `${rel} ${srcRel}:${end} closing brace`);
        assert.doesNotThrow(() => new vm.Script(slice.replace(/^export\s+/, "")), `${rel} ${srcRel}:${start}-${end} parses`);
        checked += 1;
      }
    }
    assert.equal(checked, 11, "11 show-code blocks across the 5 routes");
  });

  it("passes the NON_LITERAL_STAGE_PATTERNS stage-extraction guard", () => {
    const NON_LITERAL_STAGE_PATTERNS = [
      /\bpipeline\s*\(\s*["'`][^"'`]*["'`]\s*,\s*(?!["'`)\s])/g,
      /(?<![\w$-])modelId\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
      /(?<![\w$-])model\s*:\s*(?![\s{"'`]|null\b|undefined\b|true\b|false\b)/g,
      /\bfrom_?pretrained\s*\(\s*(?!["'`)\s])/gi,
    ];
    const blank = (src) => {
      const out = src.split("");
      for (let i = 0; i < src.length; ) {
        const ch = src[i];
        if (ch === "/" && src[i + 1] === "/") {
          while (i < src.length && src[i] !== "\n") out[i++] = " ";
        } else if (ch === "/" && src[i + 1] === "*") {
          while (i < src.length && !(src[i] === "*" && src[i + 1] === "/")) {
            if (src[i] !== "\n") out[i] = " ";
            i++;
          }
          for (let k = 0; k < 2 && i < src.length; k++, i++) if (src[i] !== "\n") out[i] = " ";
        } else if (ch === '"' || ch === "'" || ch === "`") {
          const q = ch;
          i++;
          while (i < src.length && src[i] !== q) {
            if (q !== "`" && src[i] === "\n") break;
            if (src[i] !== "\n") out[i] = " ";
            i++;
            if (src[i - 1] === "\\" && i < src.length) {
              if (src[i] !== "\n") out[i] = " ";
              i++;
            }
          }
          i++;
        } else i++;
      }
      return out.join("");
    };
    const scriptOnly = (html) => {
      const out = html.split("").map((c) => (c === "\n" ? "\n" : " "));
      for (const m of html.matchAll(/<script\b[^>]*>([\s\S]*?)<\/script>/gi)) {
        const bodyStart = m.index + m[0].indexOf(">") + 1;
        for (let i = 0; i < m[1].length; i++) out[bodyStart + i] = m[1][i];
      }
      return out.join("");
    };
    const hits = [];
    for (const rel of [...ROUTE_FILES, "worker.js", "mnn.js", "mnn-core.mjs"]) {
      const src = readFileSync(join(MODEL_DIR, rel), "utf8");
      const scan = blank(rel.endsWith(".html") ? scriptOnly(src) : src);
      for (const re of NON_LITERAL_STAGE_PATTERNS) {
        re.lastIndex = 0;
        let m;
        while ((m = re.exec(scan))) {
          hits.push(`${rel}: ${src.slice(m.index, m.index + 60).replace(/\s+/g, " ")}`);
          if (re.lastIndex === m.index) re.lastIndex++;
        }
      }
    }
    assert.deepEqual(hits, []);
  });

  it("validates conformance.json + _questions.json and the report's modelsJsonEntry", () => {
    const suite = JSON.parse(readFileSync(join(MODEL_DIR, "conformance.json"), "utf8"));
    assert.deepEqual(validateSuite(suite), []);
    assert.deepEqual(suite.identity, { hfId: "onnx-community/MNN-Pocket-0.3B-ONNX", task: "text-generation", backend: "wasm" });
    assert.equal(suite.id, "mnn-pocket-0-3b-onnx");
    const critique = JSON.parse(readFileSync(join(MODEL_DIR, "_questions.json"), "utf8"));
    assert.deepEqual(validateCritique(critique), []);
    assert.ok(critique.guidanceConsulted.length >= 3);
    const report = JSON.parse(readFileSync(join(REPO_ROOT, "reports", "m2-mnn-pocket-0-3b-onnx.json"), "utf8"));
    const entry = report.modelsJsonEntry;
    assert.equal(entry.slug, "mnn-pocket-0-3b-onnx");
    assert.equal(entry.hfId, "onnx-community/MNN-Pocket-0.3B-ONNX");
    assert.equal(entry.family, "mnn-pocket");
    assert.equal(entry.license, "apache-2.0");
    assert.equal(entry.sizeMB, 368.5);
    assert.equal(entry.task, "text-generation");
    assert.ok(entry.support && entry.support.desktop && entry.support.mobile);
  });
});
