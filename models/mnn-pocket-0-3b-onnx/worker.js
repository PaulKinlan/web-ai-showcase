// MNN-Pocket 0.3B Web Worker — off-main-thread streaming text generation.
//
// Model:   onnx-community/MNN-Pocket-0.3B-ONNX (Qwen3ForCausalLM, 28L × 896d, GQA 14:2, 40k ctx, Apache-2.0)
// Runtime: SHARED Transformers.js 3.7.5 pin via ../../lib/webai.js — zero local version override.
// Path:    CPU WASM, dtype "int8" → onnx/model_int8.onnx (363,746,041 B; 368.5 MB with tokenizer/config).
//
// Why CPU WASM int8 (Stage 0, reports/w29-arena-wiring.json): ~57.1 decode tok/s on 3.7.5 CPU WASM, while
// WebGPU int8 decodes at ~9.1 tok/s (~5.8× slower than CPU WASM int8 on the same 4.3.2 runtime) and the
// q4f16 WebGPU export overflows fp16 into repeated backticks. CPU WASM int8 is also universal (no adapter).
//
// Protocol (all ids are per-request; one generation in flight at a time — FIFO opQueue):
//   in : load | generate {id, messages, params, thinkPrefill} | tokenize {id, text} | interrupt | dispose
//   out: progress {p} | ready {...} | token {id, text, tokens, ttftMs, elapsedMs} | result {...} |
//        tokenized {...} | disposed | error {id, message}

import { TRANSFORMERS_URL } from "../../lib/webai.js";
import {
  buildChatMlPrompt,
  computeGenerationStats,
  countNonFinite,
  DEVICE,
  DTYPE,
  EOS_TOKEN_IDS,
  MODEL_SIZE_MB,
  REVISION,
  TOTAL_BYTES,
} from "./mnn-core.mjs";

let tf = null;
let tokenizer = null;
let model = null;
let loadPromise = null;
let loadEpoch = 0;
let disposeEpoch = 0;
let opQueue = Promise.resolve();
let stopper = null;

function post(msg) {
  self.postMessage(msg);
}

function makeCancelledError(message = "MNN-Pocket worker operation cancelled by dispose") {
  const err = new Error(message);
  err.cancelledByEpoch = true;
  err.isDisposed = true;
  return err;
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
  const finished = p.total && p.loaded >= p.total;
  if (finished || now - (lastProgressAt.get(key) || 0) >= 150) {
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
      if (i < attempts - 1) await new Promise((r) => setTimeout(r, 500 * (i + 1)));
    }
  }
  throw lastErr;
}

function readyMessage(loadMs) {
  const wasm = tf?.env?.backends?.onnx?.wasm;
  return {
    type: "ready",
    device: DEVICE,
    dtype: DTYPE,
    sizeMB: MODEL_SIZE_MB,
    verifiedBytes: TOTAL_BYTES,
    revision: REVISION,
    loadMs,
    crossOriginIsolated: Boolean(self.crossOriginIsolated),
    wasmThreads: Number.isFinite(Number(wasm?.numThreads)) && Number(wasm.numThreads) > 0
      ? Number(wasm.numThreads)
      : self.crossOriginIsolated
        ? Math.min(4, Math.ceil((self.navigator?.hardwareConcurrency || 1) / 2))
        : 1,
  };
}

async function ensureLoaded(reqDisposeEpoch) {
  if (reqDisposeEpoch !== disposeEpoch) throw makeCancelledError("Load cancelled by dispose before start");
  if (tokenizer && model) return 0;
  if (loadPromise) return loadPromise;
  const myLoad = ++loadEpoch;
  const stale = () => myLoad !== loadEpoch || reqDisposeEpoch !== disposeEpoch;

  loadPromise = (async () => {
    const t0 = performance.now();
    tf = await importWithRetry(TRANSFORMERS_URL);
    tf.env.allowLocalModels = false;
    if (stale()) throw makeCancelledError();
    const progress_callback = (p) => {
      if (!stale()) postProgress(p);
    };
    // Literal quoted model ids keep the static stage-extraction + currency scanners exact.
    const tok = await tf.AutoTokenizer.from_pretrained("onnx-community/MNN-Pocket-0.3B-ONNX", {
      revision: REVISION,
      progress_callback,
    });
    if (stale()) throw makeCancelledError();
    const mdl = await tf.AutoModelForCausalLM.from_pretrained("onnx-community/MNN-Pocket-0.3B-ONNX", {
      revision: REVISION,
      device: "wasm",
      dtype: "int8",
      progress_callback,
    });
    if (stale()) {
      try {
        await mdl.dispose?.();
      } catch {
        // Ignore teardown race.
      }
      throw makeCancelledError();
    }
    tokenizer = tok;
    model = mdl;
    return Math.round(performance.now() - t0);
  })();

  try {
    return await loadPromise;
  } finally {
    loadPromise = null;
  }
}

function clampParams(params = {}) {
  const temperature = Math.max(0, Math.min(1.5, Number(params.temperature) || 0));
  const doSample = params.doSample === true || temperature > 0.01;
  return {
    maxNewTokens: Math.max(8, Math.min(512, Math.round(Number(params.maxNewTokens) || 128))),
    temperature,
    doSample,
    topP: Math.max(0.05, Math.min(1, Number(params.topP) || 0.9)),
    topK: Math.max(0, Math.min(200, Math.round(Number(params.topK) || 0))),
    repetitionPenalty: Math.max(1, Math.min(2, Number(params.repetitionPenalty) || 1)),
  };
}

export async function generateCompletion({ id, messages, prompt, params, thinkPrefill, prefill, tools, interruptFlag, reqDisposeEpoch }) {
  await ensureLoaded(reqDisposeEpoch);
  const assistantPrefill = typeof prefill === "string" ? prefill : "";
  const promptText =
    typeof prompt === "string" && prompt
      ? prompt + assistantPrefill
      : buildChatMlPrompt(messages, { thinkPrefill: Boolean(thinkPrefill), assistantPrefill, tools });
  const cfg = clampParams(params);
  const inputs = tokenizer(promptText, { return_tensors: "pt", add_special_tokens: false });
  const inputTokens = inputs.input_ids.dims.at(-1);

  stopper = new tf.InterruptableStoppingCriteria();
  // Read the main thread's SharedArrayBuffer Stop flag on every token (the WASM decode loop never yields
  // a macrotask, so the postMessage "interrupt" alone would only be seen after generate() returns).
  const flag = interruptFlag instanceof SharedArrayBuffer ? new Int32Array(interruptFlag) : null;
  if (flag) {
    const local = stopper;
    local._call = (ids) => {
      if (Atomics.load(flag, 0) === 1) local.interrupted = true;
      return new Array(ids.length).fill(local.interrupted);
    };
  }
  const t0 = performance.now();
  let ttftMs = null;
  let streamed = "";
  let streamedTokens = 0;
  let lastEmit = 0;

  const streamer = new tf.TextStreamer(tokenizer, {
    skip_prompt: true,
    skip_special_tokens: true,
    token_callback_function: () => {
      streamedTokens += 1;
      if (ttftMs === null) ttftMs = Math.round(performance.now() - t0);
    },
    callback_function: (chunk) => {
      if (!chunk) return;
      streamed += chunk;
      const now = performance.now();
      if (now - lastEmit >= 33 || streamedTokens <= 1) {
        lastEmit = now;
        post({ type: "token", id, text: assistantPrefill + streamed, tokens: streamedTokens, ttftMs, elapsedMs: Math.round(now - t0) });
      }
    },
  });

  const genOpts = {
    ...inputs,
    max_new_tokens: cfg.maxNewTokens,
    do_sample: cfg.doSample,
    repetition_penalty: cfg.repetitionPenalty,
    eos_token_id: [...EOS_TOKEN_IDS],
    streamer,
    stopping_criteria: stopper,
  };
  if (cfg.doSample) {
    genOpts.temperature = Math.max(0.05, cfg.temperature);
    genOpts.top_p = cfg.topP;
    if (cfg.topK > 0) genOpts.top_k = cfg.topK;
  }

  let outputs;
  try {
    outputs = await model.generate(genOpts);
  } finally {
    const interrupted = Boolean(stopper?.interrupted);
    stopper = null;
    if (reqDisposeEpoch !== disposeEpoch) throw makeCancelledError("Generation cancelled by dispose");
    genOpts.interrupted = interrupted;
  }
  const genMs = Math.round(performance.now() - t0);
  const seq = outputs.dims.at(-1);
  const newIds = Array.from(outputs.slice(null, [inputTokens, null]).data, (v) => Number(v));
  const generatedTokens = Math.max(0, seq - inputTokens);
  const rawWithSpecials = assistantPrefill + tokenizer.decode(newIds, { skip_special_tokens: false });
  const text = (assistantPrefill + tokenizer.decode(newIds, { skip_special_tokens: true })).trim();
  const stats = computeGenerationStats({ ttftMs: ttftMs ?? genMs, genMs, generatedTokens });
  const lastId = newIds.at(-1);
  const stopReason = genOpts.interrupted
    ? "interrupted"
    : EOS_TOKEN_IDS.includes(lastId)
      ? `eos (${lastId})`
      : generatedTokens >= cfg.maxNewTokens
        ? "max_new_tokens"
        : "stopped";
  const payload = {
    type: "result",
    id,
    text,
    raw: rawWithSpecials,
    prompt: promptText,
    inputTokens,
    generatedTokens,
    ...stats,
    stopReason,
    prefill: assistantPrefill,
    params: cfg,
    device: DEVICE,
    dtype: DTYPE,
    revision: REVISION,
  };
  payload.nanCount = countNonFinite([stats.ttftMs, stats.genMs, stats.decodeTokPerSec, stats.e2eTokPerSec, inputTokens]);
  post(payload);
}

async function tokenizeText({ id, text, reqDisposeEpoch }) {
  await ensureLoaded(reqDisposeEpoch);
  const enc = tokenizer(String(text ?? ""), { add_special_tokens: false });
  const ids = Array.from(enc.input_ids.data, (v) => Number(v));
  const pieces = ids.map((tid) => tokenizer.decode([tid], { skip_special_tokens: false }));
  post({ type: "tokenized", id, ids, pieces, count: ids.length });
}

async function disposeResources() {
  const mdl = model;
  model = null;
  tokenizer = null;
  loadPromise = null;
  if (mdl && typeof mdl.dispose === "function") {
    try {
      await mdl.dispose();
    } catch {
      // Already disposed.
    }
  }
}

if (typeof self !== "undefined" && typeof self.addEventListener === "function" && typeof window === "undefined") {
  self.addEventListener("message", async (event) => {
    const msg = event.data || {};
    const { type, id } = msg;
    try {
      if (type === "interrupt") {
        stopper?.interrupt();
        return;
      }
      if (type === "dispose") {
        disposeEpoch += 1;
        loadEpoch += 1;
        stopper?.interrupt();
        await enqueueOp(async () => {
          await disposeResources();
          post({ type: "disposed" });
        });
        return;
      }
      const reqDisposeEpoch = disposeEpoch;
      if (type === "load") {
        await enqueueOp(async () => post(readyMessage(await ensureLoaded(reqDisposeEpoch))));
      } else if (type === "generate") {
        await enqueueOp(() => generateCompletion({ ...msg, reqDisposeEpoch }));
      } else if (type === "tokenize") {
        await enqueueOp(() => tokenizeText({ id, text: msg.text, reqDisposeEpoch }));
      }
    } catch (err) {
      if (err?.cancelledByEpoch || err?.isDisposed) return;
      post({ type: "error", id: id ?? null, message: String(err?.message || err) });
    }
  });
}
