// Qwen3-0.6B (Qwen/Qwen3-0.6B -> onnx-community/Qwen3-0.6B-ONNX) Web Worker.
// Off-main-thread hybrid-reasoning text generation, TextStreamer token streaming,
// <think>...</think> budget tracking, and next-token logit diagnostics on CPU WASM q8
// (onnx/model_quantized.onnx 617.69 MB + tokenizer/configs = 626.82 MB total).
//
// Strict lifecycle guarantees:
//   - Synchronous reqDispose capture BEFORE enqueueOp() on every worker request.
//   - Single synchronous epoch increment inside type === "dispose" ONLY.
//   - Strictly FIFO-serialized opQueue for all ONNX Runtime WASM operations.
//   - err.cancelledByEpoch / err.isDisposed suppression so intentional Release emits zero errors.

import { TRANSFORMERS_URL } from "../../lib/webai.js";
import {
  ARCHITECTURE,
  calcTokensPerSec,
  clampMaxNewTokens,
  clampRepetitionPenalty,
  clampTemperature,
  clampTopK,
  clampTopP,
  computeThinkBudgetStats,
  computeTokenStats,
  computeTopKFromLogits,
  DEVICE,
  DTYPE,
  formatTokenDisplay,
  HIDDEN_SIZE,
  MAX_POSITION_EMBEDDINGS,
  MODEL_SIZE_MB,
  NUM_ATTENTION_HEADS,
  NUM_HIDDEN_LAYERS,
  NUM_KEY_VALUE_HEADS,
  resolveEffectiveThinking,
  splitThinkTrace,
  stripThinkDirectives,
  THINK_END_ID,
  THINK_START_ID,
  VOCAB_SIZE,
} from "./qwen3-core.mjs";

let modRef = null;
let pipe = null;
let loadPromise = null;
let activeStopper = null;
let activeRunId = null;

let loadEpoch = 0;
let disposeEpoch = 0;

// Strictly FIFO serialization queue for all Transformers.js WASM operations.
let opQueue = Promise.resolve();
let activeBatchJobId = 0;
const cancelledBatchIds = new Set();

function post(msg) {
  self.postMessage(msg);
}

function makeCancelledError(message = "Operation cancelled by dispose/reload epoch") {
  const err = new Error(message);
  err.cancelledByEpoch = true;
  err.isDisposed = true;
  return err;
}

function assertEpoch(myLoadEpoch, myDisposeEpoch) {
  if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
    throw makeCancelledError();
  }
}

function enqueueOp(fn) {
  const next = opQueue.then(fn, fn);
  opQueue = next.catch(() => {});
  return next;
}

const lastProgressAt = new Map();
function postProgress(p) {
  if (!p || p.status !== "progress") {
    post({ type: "progress", p });
    return;
  }
  const key = String(p.file || p.name || "");
  const now = performance.now();
  const prev = lastProgressAt.get(key) || 0;
  const finished = p.total && p.loaded >= p.total;
  if (finished || now - prev >= 150) {
    lastProgressAt.set(key, now);
    post({ type: "progress", p });
  }
}

async function importWithRetry(url, attempts = 3) {
  let lastErr = null;
  for (let i = 0; i < attempts; i++) {
    try {
      return await import(url);
    } catch (err) {
      lastErr = err;
      if (i < attempts - 1) {
        await new Promise((r) => setTimeout(r, 700 * (i + 1)));
      }
    }
  }
  throw lastErr;
}

/** Coalesced pipeline loader using literal "onnx-community/Qwen3-0.6B-ONNX" (q8 WASM). */
async function ensureLoaded(reqDispose) {
  if (reqDispose !== disposeEpoch) throw makeCancelledError();
  if (pipe) return;
  if (!loadPromise) {
    const myLoadEpoch = ++loadEpoch;
    const myDisposeEpoch = reqDispose;
    loadPromise = (async () => {
      const mod = await importWithRetry(TRANSFORMERS_URL);
      assertEpoch(myLoadEpoch, myDisposeEpoch);
      mod.env.allowLocalModels = false;
      modRef = mod;

      const created = await mod.pipeline("text-generation", "onnx-community/Qwen3-0.6B-ONNX", {
        device: "wasm",
        dtype: "q8",
        progress_callback: (p) => {
          if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) return;
          postProgress(p);
        },
      });

      if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
        try {
          await created?.dispose?.();
        } catch {
          // Ignore teardown error on cancelled load.
        }
        try {
          await created?.model?.dispose?.();
        } catch {
          // Ignore model teardown error on cancelled load.
        }
        throw makeCancelledError();
      }
      pipe = created;
    })().catch((err) => {
      if (myLoadEpoch === loadEpoch) {
        loadPromise = null;
        pipe = null;
      }
      throw err;
    });
  }
  await loadPromise;
  if (reqDispose !== disposeEpoch || !pipe) throw makeCancelledError();
}

function buildTemplatedPrompt(tok, messages, thinking) {
  return tok.apply_chat_template(messages, {
    add_generation_prompt: true,
    tokenize: false,
    enable_thinking: thinking !== false,
  });
}

function inspectTokenPieces(tok, text, maxTokens = 96) {
  if (!tok || !text) return { count: 0, pieces: [], nanCount: 0 };
  const enc = tok(String(text), {
    add_special_tokens: false,
    truncation: true,
    max_length: MAX_POSITION_EMBEDDINGS,
  });
  const rawIds = enc?.input_ids?.data ? Array.from(enc.input_ids.data, Number) : [];
  let nanCount = 0;
  const cleanIds = [];
  for (const v of rawIds) {
    if (!Number.isFinite(v)) {
      nanCount += 1;
    } else {
      cleanIds.push(v);
    }
  }
  const pieces = cleanIds.slice(0, maxTokens).map((tid) => {
    const raw = tok.decode([tid], { skip_special_tokens: false });
    return { id: tid, token: raw, display: formatTokenDisplay(raw) };
  });
  return { count: cleanIds.length, pieces, nanCount };
}

function stripEosControlTokens(chunk) {
  return String(chunk ?? "")
    .replace(/<\|im_end\|>/g, "")
    .replace(/<\|endoftext\|>/g, "");
}

async function runSingleGeneration({
  id,
  messages,
  thinking = true,
  doSample = true,
  temperature = 0.6,
  topP = 0.95,
  topK = 20,
  repetitionPenalty = 1.05,
  maxNewTokens = 192,
  streamTokens = false,
  myLoadEpoch,
  myDisposeEpoch,
}) {
  const tok = pipe.tokenizer;
  const rawMessages = Array.isArray(messages) && messages.length
    ? messages
    : [{ role: "user", content: "" }];
  const enableThinking = resolveEffectiveThinking(rawMessages, thinking !== false);
  const safeMessages = rawMessages.map((m) =>
    m?.role === "user" ? { ...m, content: stripThinkDirectives(m.content) } : m
  );

  const template = buildTemplatedPrompt(tok, safeMessages, enableThinking);
  if (streamTokens) {
    post({ type: "prompt", id, template });
  }

  const promptInfo = inspectTokenPieces(tok, template, 80);
  let nanCount = promptInfo.nanCount;

  const { TextStreamer, InterruptableStoppingCriteria } = modRef;
  const stopper = typeof InterruptableStoppingCriteria === "function"
    ? new InterruptableStoppingCriteria()
    : null;
  activeStopper = stopper;
  activeRunId = id;

  const t0 = performance.now();
  let ttftMs = null;
  let tokenCount = 0;
  let thinkTokens = 0;
  let answerTokens = 0;
  let inThinkPhase = enableThinking;
  const tokenTimestamps = [];

  try {
    const streamer = new TextStreamer(tok, {
      skip_prompt: true,
      skip_special_tokens: false,
      token_callback_function: (ids) => {
        const now = Math.round(performance.now() - t0);
        const list = Array.isArray(ids) ? ids : [ids];
        for (const rawId of list) {
          const tid = Number(rawId);
          tokenTimestamps.push(now);
          tokenCount += 1;
          if (tid === THINK_START_ID) {
            inThinkPhase = true;
            thinkTokens += 1;
          } else if (tid === THINK_END_ID) {
            thinkTokens += 1;
            inThinkPhase = false;
          } else if (inThinkPhase) {
            thinkTokens += 1;
          } else {
            answerTokens += 1;
          }
        }
        if (ttftMs === null) ttftMs = now;
      },
      callback_function: (chunk) => {
        if (!streamTokens) return;
        const cleanChunk = stripEosControlTokens(chunk);
        if (!cleanChunk || myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) return;
        post({
          type: "token",
          id,
          chunk: cleanChunk,
          tokens: tokenCount,
          t: Math.round(performance.now() - t0),
          ttftMs,
        });
      },
    });

    const clampedMax = clampMaxNewTokens(maxNewTokens);
    const clampedTemp = clampTemperature(temperature);
    const sampleOn = Boolean(doSample) && clampedTemp > 0;
    const genOpts = {
      max_new_tokens: clampedMax,
      do_sample: sampleOn,
      repetition_penalty: clampRepetitionPenalty(repetitionPenalty),
      streamer,
      return_full_text: false,
      ...(sampleOn
        ? {
          temperature: Math.max(0.05, clampedTemp),
          top_p: clampTopP(topP),
          top_k: clampTopK(topK),
        }
        : {}),
      ...(stopper ? { stopping_criteria: [stopper] } : {}),
    };

    // Pass the pre-templated ChatML string directly so enable_thinking:false (<think>\n\n</think>\n\n)
    // is respected in Transformers.js 3.7.5 (where pipeline(messages, { chat_template_options }) ignores it).
    const out = await pipe(template, genOpts);
    assertEpoch(myLoadEpoch, myDisposeEpoch);

    const ms = Math.max(1, Math.round(performance.now() - t0));
    const full = out?.[0]?.generated_text;
    const rawText = Array.isArray(full) ? String(full.at(-1)?.content ?? "") : String(full ?? "");
    const cleanText = stripEosControlTokens(rawText);
    const split = splitThinkTrace(cleanText);
    const genInfo = inspectTokenPieces(tok, cleanText, 128);
    nanCount += genInfo.nanCount;

    if (tokenCount === 0 && genInfo.count > 0) {
      tokenCount = genInfo.count;
    }
    if (!enableThinking && thinkTokens > 0 && !split.hasThinkBlock) {
      answerTokens = tokenCount;
      thinkTokens = 0;
    }

    const stats = computeTokenStats({
      tokenCount,
      ttftMs: ttftMs ?? ms,
      totalMs: ms,
      tokenTimestamps,
    });
    const budget = computeThinkBudgetStats({
      thinkTokens,
      answerTokens,
      totalTokens: stats.tokens,
      maxNewTokens: clampedMax,
      closed: split.closed,
      budgetExhaustedInThink: split.budgetExhaustedInThink,
    });
    if (!Number.isFinite(stats.ms) || !Number.isFinite(stats.tokensPerSec)) {
      nanCount += 1;
    }

    return {
      text: cleanText,
      think: split.think,
      answer: split.answer,
      hasThinkBlock: split.hasThinkBlock,
      closed: split.closed,
      budgetExhaustedInThink: split.budgetExhaustedInThink,
      template,
      promptTokens: promptInfo.count,
      promptTokenPieces: promptInfo.pieces,
      generatedTokenPieces: genInfo.pieces,
      thinkTokens: budget.thinkTokens,
      answerTokens: budget.answerTokens,
      budget,
      ms: stats.ms,
      ttftMs: stats.ttftMs,
      tokens: stats.tokens,
      tokensPerSec: stats.tokensPerSec,
      decodeTokensPerSec: stats.decodeTokensPerSec,
      tokenTimestamps,
      nanCount,
      cancelled: Boolean(stopper?.interrupted),
    };
  } finally {
    if (activeRunId === id) {
      activeStopper = null;
      activeRunId = null;
    }
  }
}

async function handleGenerate(id, payload, reqDispose) {
  await ensureLoaded(reqDispose);
  const myLoadEpoch = loadEpoch;
  assertEpoch(myLoadEpoch, reqDispose);

  const res = await runSingleGeneration({
    id,
    messages: payload?.messages,
    thinking: payload?.thinking !== false,
    doSample: payload?.doSample !== false,
    temperature: payload?.temperature ?? 0.6,
    topP: payload?.topP ?? 0.95,
    topK: payload?.topK ?? 20,
    repetitionPenalty: payload?.repetitionPenalty ?? 1.05,
    maxNewTokens: payload?.maxNewTokens ?? 192,
    streamTokens: true,
    myLoadEpoch,
    myDisposeEpoch: reqDispose,
  });

  post({
    type: "done",
    id,
    ...res,
    device: DEVICE,
    dtype: DTYPE,
  });
}

async function handleNextTokenTopK(id, payload, reqDispose) {
  await ensureLoaded(reqDispose);
  const myLoadEpoch = loadEpoch;
  assertEpoch(myLoadEpoch, reqDispose);

  const tok = pipe.tokenizer;
  const model = pipe.model;
  const rawMessages = Array.isArray(payload?.messages) && payload.messages.length
    ? payload.messages
    : [{ role: "user", content: "" }];
  const thinking = resolveEffectiveThinking(rawMessages, payload?.thinking !== false);
  const messages = rawMessages.map((m) =>
    m?.role === "user" ? { ...m, content: stripThinkDirectives(m.content) } : m
  );
  const prompt = buildTemplatedPrompt(tok, messages, thinking);
  const inputs = tok(prompt, {
    add_special_tokens: false,
    truncation: true,
    max_length: MAX_POSITION_EMBEDDINGS,
  });
  const promptIds = inputs?.input_ids?.data ? Array.from(inputs.input_ids.data, Number) : [];
  let nanCount = 0;
  for (const v of promptIds) {
    if (!Number.isFinite(v)) nanCount += 1;
  }

  const t0 = performance.now();
  const { logits } = await model(inputs);
  assertEpoch(myLoadEpoch, reqDispose);
  const ms = Math.max(1, Math.round(performance.now() - t0));

  const dims = logits?.dims || [1, 1, VOCAB_SIZE];
  const vocab = dims[dims.length - 1] || VOCAB_SIZE;
  const seq = dims.length === 3 ? dims[1] : 1;
  const row = logits.data.subarray((seq - 1) * vocab, seq * vocab);
  const k = Math.max(1, Math.min(24, Number(payload?.k) || 10));
  const temperature = clampTemperature(payload?.temperature ?? 1.0);

  const summary = computeTopKFromLogits(row, k, {
    temperature: temperature > 0 ? temperature : 1.0,
    decodeToken: (tid) => tok.decode([tid], { skip_special_tokens: false }),
  });

  post({
    type: "topk-result",
    id,
    prompt,
    promptTokens: promptIds.length,
    tokens: summary.topK,
    entropyBits: summary.entropyBits,
    totalVocab: summary.totalVocab,
    nanCount: nanCount + summary.nanCount,
    ms,
    device: DEVICE,
    dtype: DTYPE,
  });
}

async function handleGenerateBatch(id, payload, reqDispose) {
  await ensureLoaded(reqDispose);
  const myLoadEpoch = loadEpoch;
  assertEpoch(myLoadEpoch, reqDispose);

  const items = Array.isArray(payload?.items) ? payload.items : [];
  const sysPrompt = String(payload?.systemPrompt ?? "").trim();
  const thinking = Boolean(payload?.thinking);
  const doSample = Boolean(payload?.doSample);
  const temperature = clampTemperature(payload?.temperature ?? 0.0);
  const topP = clampTopP(payload?.topP ?? 0.95);
  const topK = clampTopK(payload?.topK ?? 20);
  const repetitionPenalty = clampRepetitionPenalty(payload?.repetitionPenalty ?? 1.05);
  const maxNewTokens = clampMaxNewTokens(payload?.maxNewTokens ?? 128);

  const t0 = performance.now();
  const results = [];
  let totalInTokens = 0;
  let totalOutTokens = 0;
  let nanCount = 0;
  let cancelled = false;

  for (let i = 0; i < items.length; i++) {
    // Yield one macrotask tick so incoming { type: "cancel" } / { type: "dispose" }
    // messages are dequeued before starting the next synchronous WASM generation.
    await new Promise((r) => setTimeout(r, 0));
    assertEpoch(myLoadEpoch, reqDispose);
    if (cancelledBatchIds.has(id)) {
      cancelled = true;
      break;
    }

    const item = items[i];
    const prompt = String(item?.prompt ?? "").trim();
    const context = String(item?.context ?? "").trim();
    const key = String(item?.key ?? `item-${i + 1}`);
    if (!prompt) {
      const emptyEntry = {
        index: i,
        key,
        mode: thinking ? "think" : "no_think",
        prompt: "",
        context,
        think: "",
        answer: "",
        tokens: 0,
        ms: 0,
        tokPerSec: 0,
        nanCount: 0,
      };
      results.push(emptyEntry);
      post({ type: "batchProgress", id, step: i + 1, total: items.length, entry: emptyEntry });
      continue;
    }

    const userContent = context ? `Context:\n${context}\n\nQuestion:\n${prompt}` : prompt;
    const messages = [];
    if (sysPrompt) messages.push({ role: "system", content: sysPrompt });
    messages.push({ role: "user", content: userContent });

    const res = await runSingleGeneration({
      id,
      messages,
      thinking,
      doSample,
      temperature,
      topP,
      topK,
      repetitionPenalty,
      maxNewTokens,
      streamTokens: false,
      myLoadEpoch,
      myDisposeEpoch: reqDispose,
    });
    await new Promise((r) => setTimeout(r, 0));
    assertEpoch(myLoadEpoch, reqDispose);
    if (cancelledBatchIds.has(id)) {
      cancelled = true;
      break;
    }

    totalInTokens += res.promptTokens;
    totalOutTokens += res.tokens;
    nanCount += res.nanCount;
    const entry = {
      index: i,
      key,
      mode: thinking ? "think" : "no_think",
      prompt,
      context,
      think: res.think,
      answer: res.answer || (res.budgetExhaustedInThink ? "[Budget ended inside <think>]" : ""),
      closed: res.closed,
      tokens: res.tokens,
      thinkTokens: res.thinkTokens,
      answerTokens: res.answerTokens,
      ms: res.ms,
      tokPerSec: calcTokensPerSec(res.tokens, res.ms),
      nanCount: res.nanCount,
    };
    results.push(entry);
    post({ type: "batchProgress", id, step: i + 1, total: items.length, entry });
  }

  cancelledBatchIds.delete(id);
  if (activeBatchJobId === id) activeBatchJobId = 0;

  const totalMs = Math.max(1, Math.round(performance.now() - t0));
  if (!Number.isFinite(totalMs)) nanCount += 1;

  post({
    type: "batchResult",
    id,
    results,
    completed: results.length,
    total: items.length,
    totalInTokens,
    totalOutTokens,
    nanCount,
    totalMs,
    cancelled,
    device: DEVICE,
    dtype: DTYPE,
  });
}

async function disposeLoaded() {
  if (activeStopper) {
    try {
      activeStopper.interrupt();
    } catch {
      // Ignore stopper interrupt error on dispose.
    }
    activeStopper = null;
  }
  const oldPipe = pipe;
  pipe = null;
  loadPromise = null;
  if (oldPipe) {
    try {
      await oldPipe.dispose?.();
    } catch {
      // Ignore pipeline disposal error during teardown.
    }
    try {
      await oldPipe.model?.dispose?.();
    } catch {
      // Ignore model disposal error during teardown.
    }
  }
  post({ type: "disposed" });
}

self.addEventListener("message", async (e) => {
  const data = e.data || {};
  const { type, id } = data;
  try {
    if (type === "cancel") {
      if (id != null) cancelledBatchIds.add(id);
      if (id == null || activeBatchJobId === id) activeBatchJobId = 0;
      if (activeStopper) {
        try {
          activeStopper.interrupt();
        } catch {
          // Ignore interrupt error.
        }
      }
      return;
    }

    if (type === "dispose") {
      // Single synchronous disposeEpoch increment here only.
      disposeEpoch += 1;
      loadEpoch += 1;
      activeBatchJobId = 0;
      if (activeStopper) {
        try {
          activeStopper.interrupt();
        } catch {
          // Ignore interrupt error.
        }
      }
      await enqueueOp(() => disposeLoaded());
      return;
    }

    if (type === "load") {
      const reqDispose = disposeEpoch;
      await enqueueOp(async () => {
        await ensureLoaded(reqDispose);
        const cfg = pipe?.model?.config || {};
        post({
          type: "ready",
          device: DEVICE,
          dtype: DTYPE,
          sizeMB: MODEL_SIZE_MB,
          architecture: ARCHITECTURE,
          vocabSize: cfg.vocab_size ?? VOCAB_SIZE,
          numLayers: cfg.num_hidden_layers ?? NUM_HIDDEN_LAYERS,
          hiddenSize: cfg.hidden_size ?? HIDDEN_SIZE,
          numHeads: cfg.num_attention_heads ?? NUM_ATTENTION_HEADS,
          numKvHeads: cfg.num_key_value_heads ?? NUM_KEY_VALUE_HEADS,
          maxPositions: cfg.max_position_embeddings ?? MAX_POSITION_EMBEDDINGS,
        });
      });
      return;
    }

    if (type === "generate") {
      const reqDispose = disposeEpoch;
      await enqueueOp(() => handleGenerate(id, data.payload, reqDispose));
      return;
    }

    if (type === "nextTokenTopK") {
      const reqDispose = disposeEpoch;
      await enqueueOp(() => handleNextTokenTopK(id, data.payload, reqDispose));
      return;
    }

    if (type === "generateBatch") {
      const reqDispose = disposeEpoch;
      activeBatchJobId = id;
      await enqueueOp(() => handleGenerateBatch(id, data.payload, reqDispose));
      return;
    }
  } catch (err) {
    if (err?.cancelledByEpoch || err?.isDisposed) return;
    post({
      type: "error",
      id: id ?? null,
      message: String(err?.message ?? err),
    });
  }
});
