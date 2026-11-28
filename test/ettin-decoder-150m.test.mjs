// Unit, lifecycle, AST, and static-contract tests for models/ettin-decoder-150m/
// (JHU CLSP Ettin-Decoder-150M + paired Ettin-Encoder-32M). Browser-free, network-free.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { parse } from "acorn";
import * as walk from "acorn-walk";

import {
  ARCHITECTURE,
  BRANCH_STARTERS,
  buildFewShotPrompt,
  buildRankComparison,
  CLOZE_PRESETS,
  computeEntropyBits,
  computeKlDivergence,
  computePerplexity,
  computeTokenStats,
  computeTopKFromLogits,
  DECODER_LAYER_TYPES,
  ENCODER_ARCHITECTURE,
  ENCODER_LAYER_TYPES,
  ENCODER_ONNX_REPO,
  ENCODER_UPSTREAM_MODEL,
  ENCODER_WASM_DTYPE,
  ENCODER_WASM_SIZE_MB,
  escapeCsvCell,
  FEW_SHOT_TASKS,
  formatExportCsv,
  formatExportJson,
  formatTokenDisplay,
  LICENSE,
  MASK_TOKEN,
  ONNX_REPO,
  parseFirstLineLabel,
  PROMPT_PRESETS,
  selectBackendConfig,
  splitMaskContext,
  TASK,
  UPSTREAM_MODEL,
  VOCAB_SIZE,
  WASM_DTYPE,
  WASM_SIZE_MB,
  WEBGPU_DTYPE,
  WEBGPU_SIZE_MB,
} from "../models/ettin-decoder-150m/ettin-core.mjs";
import { EttinDecoderEngine, EttinEncoderEngine } from "../models/ettin-decoder-150m/ettin.js";
import { validateCritique, validateSuite } from "../scripts/conformance-lib.mjs";

const ROOT = path.resolve(import.meta.dirname, "..");
const MODEL_DIR = path.join(ROOT, "models/ettin-decoder-150m");

test("selectBackendConfig selects WebGPU q4f16 (144.31 MB) with shader-f16 and CPU WASM q4 (230.82 MB) otherwise", () => {
  const gpuF16 = selectBackendConfig(true, "auto");
  assert.equal(gpuF16.device, "webgpu");
  assert.equal(gpuF16.dtype, WEBGPU_DTYPE);
  assert.equal(gpuF16.sizeMB, WEBGPU_SIZE_MB);
  assert.equal(gpuF16.reason, "webgpu-shader-f16");

  const noGpu = selectBackendConfig(false, "auto");
  assert.equal(noGpu.device, "wasm");
  assert.equal(noGpu.dtype, WASM_DTYPE);
  assert.equal(noGpu.sizeMB, WASM_SIZE_MB);
  assert.equal(noGpu.reason, "no-webgpu-adapter");

  const noF16 = selectBackendConfig({ hasWebGPU: true, hasShaderF16: false, preferredBackend: "auto" });
  assert.equal(noF16.device, "wasm");
  assert.equal(noF16.dtype, "q4");
  assert.equal(noF16.sizeMB, 230.82);
  assert.equal(noF16.reason, "missing-shader-f16");

  const forcedWasm = selectBackendConfig(true, "wasm");
  assert.equal(forcedWasm.device, "wasm");
  assert.equal(forcedWasm.dtype, "q4");
  assert.equal(forcedWasm.reason, "forced-wasm");
});

test("computeTopKFromLogits, computeEntropyBits, computePerplexity, and computeKlDivergence are numerically exact", () => {
  // Uniform 4-way distribution -> 2.0 bits entropy
  assert.ok(Math.abs(computeEntropyBits([0.25, 0.25, 0.25, 0.25]) - 2.0) < 1e-9);
  assert.ok(Math.abs(computeEntropyBits([0.5, 0.5]) - 1.0) < 1e-9);
  assert.equal(computeEntropyBits([1, 0, 0]), 0);
  assert.equal(computeEntropyBits([]), 0);

  // Perplexity
  assert.equal(computePerplexity([]), null);
  assert.ok(Math.abs(computePerplexity([Math.log(0.5), Math.log(0.5)]) - 2.0) < 1e-9);
  assert.ok(Math.abs(computePerplexity([Math.log(0.25), Math.log(1.0)]) - 2.0) < 1e-9);

  // KL divergence in bits
  assert.equal(computeKlDivergence([0.5, 0.5], [0.5, 0.5]), 0);
  assert.equal(computeKlDivergence([0.5, 0.5], [1.0]), null);
  const kl = computeKlDivergence([0.8, 0.2], [0.5, 0.5]);
  const expectedKl = 0.8 * Math.log2(0.8 / 0.5) + 0.2 * Math.log2(0.2 / 0.5);
  assert.ok(Math.abs(kl - expectedKl) < 1e-9);

  // Softmax + top-k + exact full-vocab entropy + transferable Float32Array probs
  const logits = new Float32Array([1.0, 5.0, 2.0, 5.0, -3.0]);
  const res = computeTopKFromLogits(logits, 3, {
    temperature: 1.0,
    decodeToken: (i) => `tok_${i}`,
    includeProbs: true,
  });
  assert.equal(res.totalVocab, 5);
  assert.equal(res.topK.length, 3);
  assert.ok(res.topK[0].tokenId === 1 || res.topK[0].tokenId === 3);
  assert.equal(res.topK[2].tokenId, 2);
  assert.equal(res.probs.length, 5);
  const probSum = res.probs.reduce((a, b) => a + b, 0);
  assert.ok(Math.abs(probSum - 1.0) < 1e-5);
  assert.ok(Math.abs(res.entropyBits - computeEntropyBits(res.probs)) < 1e-5);

  // Higher temperature raises entropy
  const hot = computeTopKFromLogits(logits, 3, { temperature: 2.0 });
  assert.ok(hot.entropyBits > res.entropyBits);
});

test("computeTokenStats computes TTFT, decode tok/s, overall tok/s, and median ITL cleanly", () => {
  const s = computeTokenStats({
    tokenCount: 11,
    ttftMs: 200,
    totalMs: 1200,
    tokenTimestamps: [200, 300, 400, 500, 600, 700, 800, 900, 1000, 1100, 1200],
  });
  assert.equal(s.tokens, 11);
  assert.equal(s.ttftMs, 200);
  assert.equal(s.decodeMs, 1000);
  assert.equal(s.decodeTokensPerSec, 10);
  assert.equal(s.medianItlMs, 100);

  const empty = computeTokenStats({});
  assert.equal(empty.tokens, 0);
  assert.equal(empty.tokensPerSec, 0);
  assert.equal(empty.medianItlMs, null);
});

test("splitMaskContext aligns byte-level BPE leftPrefix for Causal Decoder vs full sentence for Encoder", () => {
  const s = splitMaskContext("The bank was muddy after the [MASK] overflowed its channel.");
  assert.equal(s.hasMask, true);
  assert.equal(s.maskCount, 1);
  assert.equal(s.leftRaw, "The bank was muddy after the ");
  assert.equal(s.leftPrefix, "The bank was muddy after the");
  assert.equal(s.rightContext, " overflowed its channel.");
  assert.equal(s.rightTrimmed, "overflowed its channel.");
  assert.equal(s.hadLeadingSpaceBeforeMask, true);

  // Attached prefix without leading space keeps exact attachment
  const attached = splitMaskContext("un[MASK]able");
  assert.equal(attached.hasMask, true);
  assert.equal(attached.leftPrefix, "un");
  assert.equal(attached.hadLeadingSpaceBeforeMask, false);

  // Missing mask
  const noMask = splitMaskContext("No mask token here.");
  assert.equal(noMask.hasMask, false);
  assert.equal(noMask.maskCount, 0);
});

test("buildFewShotPrompt builds plain-text prompts with zero ChatML tags and parseFirstLineLabel matches cleanly", () => {
  const task = FEW_SHOT_TASKS.sentiment;
  const zero = buildFewShotPrompt(task, task.examples, "Great coffee!", { shots: 0 });
  assert.equal(zero.shotsUsed, 0);
  assert.doesNotMatch(zero.prompt, /<\|im_start\|>/);
  assert.match(zero.prompt, /Review: Great coffee!\nSentiment:$/);

  const four = buildFewShotPrompt(task, task.examples, "Great coffee!", { shots: 4 });
  assert.equal(four.shotsUsed, 4);
  assert.equal((four.prompt.match(/Sentiment:/g) || []).length, 5);

  const p1 = parseFirstLineLabel(" Positive.\nReview: Next", task.allowedLabels);
  assert.equal(p1.predicted, "Positive");
  assert.equal(p1.matchedAllowed, true);

  const p2 = parseFirstLineLabel("Unknown label", task.allowedLabels);
  assert.equal(p2.matchedAllowed, false);
});

test("buildRankComparison, formatTokenDisplay, escapeCsvCell formula neutralization, and JSON/CSV exports", () => {
  const decProbs = new Float32Array([0.4, 0.3, 0.2, 0.08, 0.02]);
  const encTop = [
    { rank: 1, tokenId: 4, token: " river", prob: 0.65, logit: 13.5 },
    { rank: 2, tokenId: 0, token: " water", prob: 0.15, logit: 12.1 },
  ];
  const cmp = buildRankComparison(encTop, decProbs, { topN: 2 });
  assert.equal(cmp[0].encoderRank, 1);
  assert.equal(cmp[0].decoderRank, 5);
  assert.equal(cmp[0].rankGain, 4);
  assert.ok(cmp[0].probGain > 0.6);
  assert.equal(cmp[1].decoderRank, 1);
  assert.equal(cmp[1].rankGain, -1);

  assert.equal(formatTokenDisplay(" river"), "␣river");
  assert.equal(formatTokenDisplay("\n\t"), "↵⇥");
  assert.equal(formatTokenDisplay(""), "∅");

  // Formula-safe RFC 4180 CSV neutralization
  assert.equal(escapeCsvCell("=cmd|' /C calc'!A0"), "'=cmd|' /C calc'!A0");
  assert.equal(escapeCsvCell("+1+2"), "'+1+2");
  assert.equal(escapeCsvCell("-SUM(A1:A2)"), "'-SUM(A1:A2)");
  assert.equal(escapeCsvCell("@evil"), "'@evil");
  assert.equal(escapeCsvCell('a,"b"'), '"a,""b"""');

  const csv = formatExportCsv([{ a: "=1+1", b: "ok, fine" }], ["a", "b"]);
  assert.match(csv, /^a,b\r\n'=1\+1,"ok, fine"\r\n$/);

  const json = JSON.parse(formatExportJson({ sample: 1 }));
  assert.equal(json.upstreamModel, UPSTREAM_MODEL);
  assert.equal(json.onnxRepo, ONNX_REPO);
  assert.equal(json.license, LICENSE);
});

test("model metadata, 22-layer decoder / 10-layer encoder topologies, and presets are consistent", () => {
  assert.equal(UPSTREAM_MODEL, "jhu-clsp/ettin-decoder-150m");
  assert.equal(ONNX_REPO, "onnx-community/ettin-decoder-150m-ONNX");
  assert.equal(ENCODER_UPSTREAM_MODEL, "jhu-clsp/ettin-encoder-32m");
  assert.equal(ENCODER_ONNX_REPO, "onnx-community/ettin-encoder-32m-ONNX");
  assert.equal(LICENSE, "mit");
  assert.equal(TASK, "text-generation");
  assert.equal(ARCHITECTURE, "ModernBertDecoderForCausalLM");
  assert.equal(ENCODER_ARCHITECTURE, "ModernBertForMaskedLM");
  assert.equal(VOCAB_SIZE, 50368);
  assert.equal(ENCODER_WASM_DTYPE, "q8");
  assert.equal(ENCODER_WASM_SIZE_MB, 38.81);

  assert.equal(DECODER_LAYER_TYPES.length, 22);
  assert.equal(DECODER_LAYER_TYPES.filter((x) => x === "full_attention").length, 8);
  assert.equal(DECODER_LAYER_TYPES.filter((x) => x === "sliding_attention").length, 14);
  assert.equal(ENCODER_LAYER_TYPES.length, 10);
  assert.equal(ENCODER_LAYER_TYPES.filter((x) => x === "full_attention").length, 4);
  assert.equal(ENCODER_LAYER_TYPES.filter((x) => x === "sliding_attention").length, 6);

  assert.ok(PROMPT_PRESETS.length >= 5);
  assert.ok(BRANCH_STARTERS.length >= 4);
  assert.ok(CLOZE_PRESETS.length >= 6);
  for (const p of CLOZE_PRESETS) {
    assert.ok(p.sentence.includes(MASK_TOKEN), `CLOZE_PRESETS "${p.id}" must contain ${MASK_TOKEN}`);
  }
});

// ── Fake worker helper for FIFO + lifecycle tests ────────────────────────────

function createFakeWorker() {
  const listeners = new Map();
  const posted = [];
  let terminated = false;
  return {
    posted,
    get terminated() { return terminated; },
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

test("EttinDecoderEngine enforces FIFO serialization, coalesced load(), error/messageerror/load-error teardown, and immediate-reject dispose()", async () => {
  const spawned = [];
  const engine = new EttinDecoderEngine({
    workerFactory: () => {
      const w = createFakeWorker();
      spawned.push(w);
      return w;
    },
  });

  // Concurrent loads coalesce to ONE worker { type: "load" } message
  const l1 = engine.load(null, { backend: "auto" });
  const l2 = engine.load(null, { backend: "auto" });
  assert.equal(spawned.length, 1);
  assert.equal(spawned[0].posted.filter((m) => m.type === "load").length, 1);

  // Load-phase worker error (id: null) tears down worker so Retry spawns a clean worker
  spawned[0].emit("message", { data: { type: "error", id: null, message: "ONNX load 404" } });
  await assert.rejects(l1, /ONNX load 404/);
  await assert.rejects(l2, /ONNX load 404/);
  assert.equal(spawned[0].terminated, true);
  assert.equal(engine.worker, null);

  // Retry spawns worker #2 and resolves cleanly
  const retryP = engine.load(null, { backend: "auto" });
  assert.equal(spawned.length, 2);
  spawned[1].emit("message", {
    data: { type: "ready", device: "wasm", dtype: "q4", dtypeLabel: "q4 (WASM)", sizeMB: 230.82 },
  });
  const info = await retryP;
  assert.equal(info.device, "wasm");
  assert.equal(info.dtype, "q4");

  // Stale message from old worker #1 is ignored cleanly
  spawned[0].emit("error", { message: "late stale crash" });
  assert.equal(engine.ready, true);
  assert.equal(engine.worker, spawned[1]);

  // FIFO outbound serialization: queue two ops; ONLY #1 posts until #1 finishes!
  const q1 = engine.nextTokenTopK({ prompt: "First", k: 5 });
  const q2 = engine.generate({ prompt: "Second", maxNewTokens: 8 });
  const opsAfterEnqueue = spawned[1].posted.filter((m) => m.type === "nextTokenTopK" || m.type === "generate");
  assert.equal(opsAfterEnqueue.length, 1);
  assert.equal(opsAfterEnqueue[0].type, "nextTokenTopK");

  // Complete op #1 -> op #2 automatically pumps!
  spawned[1].emit("message", {
    data: { type: "topk-result", id: opsAfterEnqueue[0].id, prompt: "First", tokens: [], entropyBits: 2.1, ms: 40 },
  });
  const r1 = await q1;
  assert.equal(r1.entropyBits, 2.1);

  const opsAfterFirstDone = spawned[1].posted.filter((m) => m.type === "nextTokenTopK" || m.type === "generate");
  assert.equal(opsAfterFirstDone.length, 2);
  assert.equal(opsAfterFirstDone[1].type, "generate");

  // Backend-switching load() marks engine not-ready immediately so no job slips into the old backend
  const switchP = engine.load(null, { backend: "webgpu" });
  assert.equal(engine.ready, false);
  await assert.rejects(engine.nextTokenTopK({ prompt: "Blocked while switching" }), /not initialised/);
  spawned[1].emit("message", {
    data: { type: "ready", device: "webgpu", dtype: "q4f16", dtypeLabel: "q4f16 (WebGPU)", sizeMB: 144.31 },
  });
  const switched = await switchP;
  assert.equal(switched.device, "webgpu");
  assert.equal(engine.ready, true);

  // Enqueue op #3 behind in-flight op #2, then dispose() -> BOTH reject immediately + worker terminates!
  const q3 = engine.nextTokenTopK({ prompt: "Third", k: 5 });
  engine.dispose("Manual release");
  await assert.rejects(q2, /Manual release/);
  await assert.rejects(q3, /Manual release/);
  assert.equal(spawned[1].terminated, true);
  assert.equal(engine.worker, null);
  assert.equal(engine.ready, false);

  // Worker "messageerror" during load tears down cleanly too
  const l3 = engine.load(null, { backend: "wasm" });
  assert.equal(spawned.length, 3);
  spawned[2].emit("messageerror", {});
  await assert.rejects(l3, /unreadable message/);
  assert.equal(spawned[2].terminated, true);
});

test("EttinEncoderEngine enforces FIFO serialization, coalesced load(), error recovery, and immediate-reject dispose()", async () => {
  const spawned = [];
  const enc = new EttinEncoderEngine({
    workerFactory: () => {
      const w = createFakeWorker();
      spawned.push(w);
      return w;
    },
  });

  const a = enc.load();
  const b = enc.load();
  assert.equal(spawned.length, 1);
  assert.equal(spawned[0].posted.filter((m) => m.type === "load").length, 1);

  spawned[0].emit("error", { message: "Encoder init boom" });
  await assert.rejects(a, /Encoder init boom/);
  await assert.rejects(b, /Encoder init boom/);
  assert.equal(spawned[0].terminated, true);

  const retry = enc.load();
  assert.equal(spawned.length, 2);
  spawned[1].emit("message", { data: { type: "ready", device: "wasm", dtype: "q8", sizeMB: 38.81 } });
  const info = await retry;
  assert.equal(info.dtype, "q8");

  // FIFO: two fillMask calls send only 1st until 1st resolves
  const m1 = enc.fillMask({ text: "The [MASK] ran.", k: 5 });
  const m2 = enc.fillMask({ text: "A [MASK] flew.", k: 5 });
  const sent1 = spawned[1].posted.filter((m) => m.type === "fillMask");
  assert.equal(sent1.length, 1);

  spawned[1].emit("message", {
    data: { type: "mask-result", id: sent1[0].id, hasMask: true, tokens: [], entropyBits: 1.5, ms: 60 },
  });
  const res1 = await m1;
  assert.equal(res1.entropyBits, 1.5);

  const sent2 = spawned[1].posted.filter((m) => m.type === "fillMask");
  assert.equal(sent2.length, 2);

  enc.dispose("Encoder disposed");
  await assert.rejects(m2, /Encoder disposed/);
  assert.equal(spawned[1].terminated, true);
  assert.equal(enc.ready, false);
});

// ── Static contract, AST .encode(), pin hygiene, and metadata validation ─────

function findEncodeCalls(source, label) {
  const ast = parse(source, { ecmaVersion: "latest", sourceType: "module", locations: true });
  const calls = [];
  walk.simple(ast, {
    CallExpression(node) {
      if (node.callee.type !== "MemberExpression") return;
      const p = node.callee.property;
      const isEncode = node.callee.computed
        ? p.type === "Literal" && p.value === "encode"
        : p.type === "Identifier" && p.name === "encode";
      if (isEncode) {
        calls.push({ node, line: node.loc?.start?.line ?? 0, snippet: source.slice(node.start, node.end) });
      }
    },
  });
  return calls;
}

test("all 5 routes and workers satisfy pin hygiene, AST 2-arg .encode(), zero .innerHTML, zero raw hex, >=44px, Show the code, and metadata schemas", () => {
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

  // Zero bundled raster images or audio files
  const mediaExt = /\.(png|jpe?g|webp|avif|gif|bmp|wav|mp3|ogg|flac|m4a|webm|opus|aac|mp4)$/i;
  assert.deepEqual(allFiles.filter((f) => mediaExt.test(f)), [], "Zero bundled raster/audio files allowed");

  // No dangling acceptance.json
  assert.equal(fs.existsSync(path.join(MODEL_DIR, "acceptance.json")), false, "Must not create dangling acceptance.json");

  // Pin hygiene: every @huggingface/transformers@ occurrence MUST be exact 4.3.0 with NO trailing punctuation
  const pinRe = /@huggingface\/transformers@([0-9]+\.[0-9]+\.[0-9]+[^/ \t"'<>`\n]*)/g;
  for (const f of allFiles) {
    const src = fs.readFileSync(f, "utf8");
    assert.doesNotMatch(src, /\.innerHTML\b/, `${path.relative(ROOT, f)} must not use .innerHTML`);
    for (const m of src.matchAll(pinRe)) {
      assert.equal(m[1], "4.3.0", `Invalid transformers pin token "${m[1]}" in ${path.relative(ROOT, f)}`);
    }
  }

  // AST-clean 2-arg .encode() verification on BOTH worker.js and encoder-worker.js
  for (const wf of ["worker.js", "encoder-worker.js"]) {
    const wSrc = fs.readFileSync(path.join(MODEL_DIR, wf), "utf8");
    const calls = findEncodeCalls(wSrc, wf);
    assert.ok(calls.length >= 1, `${wf} must call tokenizer.encode(...)`);
    for (const c of calls) {
      assert.equal(c.node.arguments.length, 2, `${wf}:${c.line} .encode() must take 2 args: ${c.snippet}`);
      assert.equal(c.node.arguments[1].type, "ObjectExpression", `${wf}:${c.line} 2nd arg must be options object`);
    }
    assert.match(wSrc, /let opQueue = Promise\.resolve\(\)/, `${wf} must serialize ops with FIFO opQueue`);
    assert.match(wSrc, /loadingPromise/, `${wf} must coalesce concurrent loads`);
    assert.match(wSrc, /loadEpoch/, `${wf} must guard against load/dispose races`);
  }

  const workerSrc = fs.readFileSync(path.join(MODEL_DIR, "worker.js"), "utf8");
  assert.match(workerSrc, /shader-f16/);
  assert.match(workerSrc, /activeRequestedBackend/);
  assert.match(workerSrc, /AutoModelForCausalLM/);
  assert.match(workerSrc, /enqueueOp\(\(\) => ensureLoaded\(/);
  assert.match(workerSrc, /cancelledByEpoch/);
  // Literal repo IDs at every from_pretrained(...) call site for audit-model-currency.mjs
  assert.match(
    workerSrc,
    /AutoTokenizer\.from_pretrained\(\s*"onnx-community\/ettin-decoder-150m-ONNX"/,
    "worker.js must pass literal repo ID to AutoTokenizer.from_pretrained",
  );
  const decoderModelCalls = [
    ...workerSrc.matchAll(/AutoModelForCausalLM\.from_pretrained\(\s*"onnx-community\/ettin-decoder-150m-ONNX"/g),
  ];
  assert.equal(
    decoderModelCalls.length,
    2,
    "worker.js must pass literal repo ID to both AutoModelForCausalLM.from_pretrained call sites",
  );

  const encWorkerSrc = fs.readFileSync(path.join(MODEL_DIR, "encoder-worker.js"), "utf8");
  assert.match(encWorkerSrc, /AutoModelForMaskedLM/);
  assert.match(encWorkerSrc, /enqueueOp\(\(\) => ensureLoaded\(/);
  assert.match(encWorkerSrc, /cancelledByEpoch/);
  assert.match(
    encWorkerSrc,
    /AutoTokenizer\.from_pretrained\(\s*"onnx-community\/ettin-encoder-32m-ONNX"/,
    "encoder-worker.js must pass literal repo ID to AutoTokenizer.from_pretrained",
  );
  assert.match(
    encWorkerSrc,
    /AutoModelForMaskedLM\.from_pretrained\(\s*"onnx-community\/ettin-encoder-32m-ONNX"/,
    "encoder-worker.js must pass literal repo ID to AutoModelForMaskedLM.from_pretrained",
  );

  // All 5 HTML routes structural checks
  const routes = [
    { rel: "models/ettin-decoder-150m/index.html", canonical: "https://webai.show/models/ettin-decoder-150m/" },
    { rel: "models/ettin-decoder-150m/basics/index.html", canonical: "https://webai.show/models/ettin-decoder-150m/basics/" },
    { rel: "models/ettin-decoder-150m/practical/index.html", canonical: "https://webai.show/models/ettin-decoder-150m/practical/" },
    { rel: "models/ettin-decoder-150m/wild/index.html", canonical: "https://webai.show/models/ettin-decoder-150m/wild/" },
    { rel: "models/ettin-decoder-150m/multi-model/index.html", canonical: "https://webai.show/models/ettin-decoder-150m/multi-model/" },
  ];

  for (const { rel, canonical } of routes) {
    const html = fs.readFileSync(path.join(ROOT, rel), "utf8");
    assert.ok(html.includes(`rel="canonical" href="${canonical}"`), `${rel} missing canonical URL`);
    assert.match(html, /<main[\s>]/, `${rel} missing <main> landmark`);
    assert.match(html, /class="ladder-nav"/, `${rel} missing .ladder-nav`);
    assert.match(html, /createModelLoader\(/, `${rel} must use shared createModelLoader`);
    assert.match(html, /modelId:\s*"onnx-community\/ettin-decoder-150m-ONNX"/, `${rel} must use literal decoder modelId`);
    assert.match(html, /public\/styles\.css/, `${rel} must link public/styles.css`);
    assert.match(html, /classList\.toggle\("err"/, `${rel} must surface errors via .status.err`);
    assert.match(html, /onDispose:/, `${rel} must wire onDispose`);
    assert.match(html, /pagehide/, `${rel} must clean up on pagehide`);
    assert.match(html, /min-block-size:\s*44px/, `${rel} must enforce >=44px tap targets`);
    assert.doesNotMatch(html, /<\|im_start\|>/, `${rel} must NOT wrap pretrained base prompts in ChatML`);
    for (const m of html.matchAll(/<style>([\s\S]*?)<\/style>/g)) {
      assert.doesNotMatch(m[1], /#[0-9a-fA-F]{3,8}\b/, `${rel} <style> must contain zero raw hex colors`);
    }
  }

  // Basics Show the code exact complete-function data-lines check
  const basicsHtml = fs.readFileSync(path.join(MODEL_DIR, "basics/index.html"), "utf8");
  assert.match(basicsHtml, /lib\/show-code\.js/);
  const dataLineMatches = [...basicsHtml.matchAll(/data-lines="(\d+)-(\d+)"/g)];
  assert.ok(dataLineMatches.length >= 2, "basics/index.html must expose Show the code panels with data-lines");
  const workerLines = workerSrc.split("\n");
  for (const m of dataLineMatches) {
    const start = Number(m[1]);
    const end = Number(m[2]);
    assert.match(workerLines[start - 1], /^async function (nextTokenTopK|generate)\(/, `Line ${start} must start function`);
    assert.equal(workerLines[end - 1].trim(), "}", `Line ${end} must end function with '}'`);
  }

  // Multi-model dual loader & per-stage isolation check
  const multiHtml = fs.readFileSync(path.join(MODEL_DIR, "multi-model/index.html"), "utf8");
  assert.equal([...multiHtml.matchAll(/createModelLoader\(/g)].length, 2);
  assert.match(multiHtml, /modelId:\s*"onnx-community\/ettin-encoder-32m-ONNX"/);
  assert.match(multiHtml, /decBusy/);
  assert.match(multiHtml, /encBusy/);
  assert.match(multiHtml, /Promise\.allSettled/);
  assert.match(multiHtml, /revokePendingDownloads/);

  // Practical mid-batch release re-enables checkboxes & guards addCustomItem while busy
  const practicalHtml = fs.readFileSync(path.join(MODEL_DIR, "practical/index.html"), "utf8");
  assert.match(practicalHtml, /onDispose:\s*\(\)\s*=>\s*\{[\s\S]*?renderQueue\(\)/);
  assert.match(practicalHtml, /function addCustomItem\(\)\s*\{\s*if \(busy\) return;/);

  // Validate conformance.json and _questions.json (when present)
  const conf = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, "conformance.json"), "utf8"));
  assert.deepEqual(validateSuite(conf), [], "conformance.json must pass validateSuite");

  const qPath = path.join(MODEL_DIR, "_questions.json");
  if (fs.existsSync(qPath)) {
    const q = JSON.parse(fs.readFileSync(qPath, "utf8"));
    assert.deepEqual(validateCritique(q), [], "_questions.json must pass validateCritique");
  }
});
