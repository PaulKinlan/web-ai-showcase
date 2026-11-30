// EleutherAI Pythia-70M-Deduped Web Worker — off-main-thread GPTNeoXForCausalLM inference,
// streaming TextStreamer continuation, 50,304-vocab BPE tokenization, and next-token logit audit.
//
// Upstream: EleutherAI/pythia-70m-deduped (Apache-2.0, base non-instruct causal LM on deduped Pile)
// ONNX:     Xenova/pythia-70m-deduped (73,556,820 B = 73.56 MB decimal, q8 WASM)
// Runtime:  Shared Transformers.js 3.7.5 pin via ../../lib/webai.js (zero local pin override)

import { TRANSFORMERS_URL } from "../../lib/webai.js";
import {
  ARCHITECTURE,
  clampGenOptions,
  computeRepetitionMetrics,
  computeTopKFromLogits,
  formatVisibleToken,
  MODEL_DEVICE,
  MODEL_DTYPE,
  // Literal "Xenova/pythia-70m-deduped" used at call sites for static stage extraction.
  utf8ByteLength,
} from "./pythia-core.mjs";

let mod = null;
let generator = null;
let loadingPromise = null;
let loadEpoch = 0;
let disposeEpoch = 0;
let activeStopper = null;
let activeRunId = null;

// Strictly FIFO serialization of all ONNX Runtime WASM operations (load, tokenize, generate, topk, dispose).
let opQueue = Promise.resolve();
function enqueueOp(fn) {
  const next = opQueue.then(fn, fn);
  opQueue = next.catch(() => {});
  return next;
}

function makeCancelError(message) {
  const err = new Error(message);
  err.cancelledByEpoch = true;
  return err;
}

function post(msg) {
  self.postMessage(msg);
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

async function releaseCurrentPipeline() {
  if (activeStopper) {
    try {
      activeStopper.interrupt();
    } catch { /* ignore */ }
    activeStopper = null;
  }
  const oldPipe = generator;
  generator = null;
  if (oldPipe) {
    try {
      await oldPipe.dispose?.();
    } catch { /* ignore */ }
  }
}

function decodePieceList(tokenizer, ids) {
  const list = [];
  for (let i = 0; i < ids.length; i++) {
    const id = Number(ids[i]);
    const text = tokenizer.decode([id], { skip_special_tokens: false });
    list.push({
      index: i,
      id,
      text,
      display: formatVisibleToken(text),
      bytes: utf8ByteLength(text),
      isSpecial: id === ARCHITECTURE.eosTokenId,
    });
  }
  return list;
}

export async function ensureLoaded({
  emitReady = true,
  loadId = null,
  reqDispose = disposeEpoch,
} = {}) {
  if (reqDispose !== disposeEpoch) {
    throw makeCancelError("Pythia-70M load cancelled by dispose");
  }
  if (generator) {
    const info = {
      device: MODEL_DEVICE,
      dtype: MODEL_DTYPE,
      vocabSize: ARCHITECTURE.vocabSize,
    };
    if (emitReady) post({ type: "ready", ...info, loadId });
    return info;
  }
  if (loadingPromise) {
    const res = await loadingPromise;
    if (emitReady && generator && reqDispose === disposeEpoch) {
      post({ type: "ready", ...res, loadId });
    }
    return res;
  }

  const myLoadEpoch = ++loadEpoch;
  const myDisposeEpoch = reqDispose;
  const isStale = () => myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch;

  const task = (async () => {
    if (!mod) mod = await import(TRANSFORMERS_URL);
    if (isStale()) {
      throw makeCancelError("Pythia-70M load cancelled by dispose or newer load");
    }

    const { pipeline, env } = mod;
    env.allowLocalModels = false;

    const loadedPipe = await pipeline("text-generation", "Xenova/pythia-70m-deduped", {
      device: "wasm",
      dtype: "q8",
      progress_callback: (p) => {
        if (!isStale()) postProgress(p);
      },
    });

    if (isStale()) {
      try {
        await loadedPipe?.dispose?.();
      } catch { /* ignore */ }
      throw makeCancelError("Pythia-70M load cancelled by dispose or newer load");
    }

    generator = loadedPipe;
    return {
      device: MODEL_DEVICE,
      dtype: MODEL_DTYPE,
      vocabSize: ARCHITECTURE.vocabSize,
    };
  })();

  loadingPromise = task;
  try {
    const info = await task;
    if (emitReady && !isStale()) {
      post({ type: "ready", ...info, loadId });
    }
    return info;
  } finally {
    if (loadingPromise === task) loadingPromise = null;
  }
}

async function tokenizeText(id, text, reqDispose = disposeEpoch) {
  if (reqDispose !== disposeEpoch) {
    throw makeCancelError("Pythia-70M tokenize cancelled by dispose");
  }
  await ensureLoaded({ emitReady: false, reqDispose });
  if (reqDispose !== disposeEpoch || !generator) {
    throw makeCancelError("Pythia-70M tokenize cancelled by dispose");
  }

  const raw = String(text ?? "");
  const t0 = performance.now();
  const encoded = generator.tokenizer(raw);
  const rawIds = Array.from(encoded.input_ids?.data || [], Number);
  const pieces = decodePieceList(generator.tokenizer, rawIds);
  const ms = Math.round(performance.now() - t0);

  post({
    type: "tokenize-result",
    id,
    text: raw,
    tokenIds: rawIds,
    pieces,
    ms,
    device: MODEL_DEVICE,
    dtype: MODEL_DTYPE,
  });
}

async function generateContinuation(id, prompt, opts = {}, reqDispose = disposeEpoch) {
  if (reqDispose !== disposeEpoch) {
    throw makeCancelError("Pythia-70M generation cancelled by dispose");
  }
  await ensureLoaded({ emitReady: false, reqDispose });
  if (reqDispose !== disposeEpoch || !generator) {
    throw makeCancelError("Pythia-70M generation cancelled by dispose");
  }

  const { TextStreamer, InterruptableStoppingCriteria } = mod;
  const stopper = typeof InterruptableStoppingCriteria === "function"
    ? new InterruptableStoppingCriteria()
    : null;
  activeStopper = stopper;
  activeRunId = id;

  try {
    const textPrompt = String(prompt ?? "");
    const safeOpts = clampGenOptions(opts);
    const encodedPrompt = generator.tokenizer(textPrompt);
    const promptIds = Array.from(encodedPrompt.input_ids?.data || [], Number);
    const promptPieces = decodePieceList(generator.tokenizer, promptIds);

    const t0 = performance.now();
    let ttftMs = null;
    let streamedText = "";
    const generatedIds = [];
    const tokenTimestamps = [];

    const streamer = new TextStreamer(generator.tokenizer, {
      skip_prompt: true,
      skip_special_tokens: true,
      // TextStreamer buffers UTF-8/word boundaries, so count exact token IDs here.
      token_callback_function: (ids) => {
        const now = Math.round(performance.now() - t0);
        const list = Array.isArray(ids) ? ids : [ids];
        for (const rawId of list) {
          generatedIds.push(Number(rawId));
          tokenTimestamps.push(now);
        }
        if (ttftMs === null) ttftMs = now;
      },
      callback_function: (chunk) => {
        if (!chunk) return;
        streamedText += chunk;
        const elapsed = Math.max(1, performance.now() - t0);
        post({
          type: "token",
          id,
          chunk,
          tokens: generatedIds.length,
          t: Math.round(elapsed),
          ttftMs: ttftMs ?? Math.round(elapsed),
          tokPerSec: Number(((generatedIds.length / elapsed) * 1000).toFixed(1)),
        });
      },
    });

    const genArgs = {
      max_new_tokens: safeOpts.maxNewTokens,
      do_sample: safeOpts.doSample,
      repetition_penalty: safeOpts.repetitionPenalty,
      return_full_text: false,
      streamer,
    };
    if (safeOpts.doSample) {
      genArgs.temperature = safeOpts.temperature;
      genArgs.top_k = safeOpts.topK;
      genArgs.top_p = safeOpts.topP;
    }
    if (stopper) {
      genArgs.stopping_criteria = [stopper];
    }

    const out = await generator(textPrompt, genArgs);
    if (reqDispose !== disposeEpoch) {
      throw makeCancelError("Pythia-70M generation cancelled by dispose");
    }

    const rawGenerated = typeof out?.[0]?.generated_text === "string"
      ? out[0].generated_text
      : streamedText;
    const ms = Math.max(1, Math.round(performance.now() - t0));
    const generatedPieces = decodePieceList(generator.tokenizer, generatedIds);
    const tokPerSec = generatedIds.length > 0
      ? Number(((generatedIds.length / ms) * 1000).toFixed(1))
      : 0;
    const repetition = computeRepetitionMetrics(rawGenerated, generatedIds);

    post({
      type: "done",
      id,
      modelId: "Xenova/pythia-70m-deduped",
      prompt: textPrompt,
      generated: rawGenerated,
      fullText: textPrompt + rawGenerated,
      ms,
      ttftMs: ttftMs ?? ms,
      tokens: generatedIds.length,
      tokPerSec,
      promptTokens: promptIds.length,
      promptIds,
      promptPieces,
      generatedIds,
      generatedPieces,
      tokenTimestamps,
      eosReached: generatedIds.includes(ARCHITECTURE.eosTokenId),
      cancelled: Boolean(stopper?.interrupted),
      repetition,
      options: safeOpts,
      device: MODEL_DEVICE,
      dtype: MODEL_DTYPE,
    });
  } finally {
    if (activeRunId === id) {
      activeStopper = null;
      activeRunId = null;
    }
  }
}

async function inspectNextToken(id, prompt, opts = {}, reqDispose = disposeEpoch) {
  if (reqDispose !== disposeEpoch) {
    throw makeCancelError("Pythia-70M next-token audit cancelled by dispose");
  }
  await ensureLoaded({ emitReady: false, reqDispose });
  if (reqDispose !== disposeEpoch || !generator) {
    throw makeCancelError("Pythia-70M next-token audit cancelled by dispose");
  }

  const textPrompt = String(prompt ?? "");
  const k = Math.max(1, Math.min(20, Math.round(Number(opts.k) || 8)));
  const temperature = Math.max(0.05, Math.min(2.0, Number(opts.temperature) || 1.0));
  const t0 = performance.now();

  const inputs = generator.tokenizer(textPrompt);
  const promptIds = Array.from(inputs.input_ids?.data || [], Number);
  const promptPieces = decodePieceList(generator.tokenizer, promptIds);

  let row = null;
  try {
    const out = await generator.model(inputs);
    const logits = out?.logits;
    if (logits && logits.data && logits.dims?.length >= 2) {
      const dims = logits.dims;
      const vocab = dims[dims.length - 1];
      const seq = dims.length === 3 ? dims[1] : 1;
      row = logits.data.subarray((seq - 1) * vocab, seq * vocab);
    }
  } catch {
    // Fallback for ONNX graphs requiring initialized past_key_values during forward().
    const genOut = await generator.model.generate({
      ...inputs,
      max_new_tokens: 1,
      do_sample: false,
      output_scores: true,
      return_dict_in_generate: true,
    });
    const firstScore = genOut?.scores?.[0];
    if (firstScore?.data) {
      row = firstScore.data;
    }
  }

  if (reqDispose !== disposeEpoch) {
    throw makeCancelError("Pythia-70M next-token audit cancelled by dispose");
  }
  if (!row || !row.length) {
    throw new Error("Could not extract next-token logits from GPTNeoXForCausalLM");
  }

  const summary = computeTopKFromLogits(row, k, {
    temperature,
    decodeToken: (tid) => generator.tokenizer.decode([tid], { skip_special_tokens: false }),
  });
  const ms = Math.round(performance.now() - t0);

  post({
    type: "topk-result",
    id,
    prompt: textPrompt,
    temperature,
    promptTokens: promptIds.length,
    promptIds,
    promptPieces,
    tokens: summary.topK,
    entropyBits: summary.entropyBits,
    perplexity: summary.perplexity,
    totalVocab: summary.totalVocab,
    nanCount: summary.nanCount,
    ms,
    device: MODEL_DEVICE,
    dtype: MODEL_DTYPE,
  });
}

self.addEventListener("message", async (e) => {
  const data = e.data || {};
  const { type, id } = data;
  try {
    if (type === "load") {
      const reqDispose = disposeEpoch;
      await enqueueOp(() => ensureLoaded({ emitReady: true, loadId: id ?? null, reqDispose }));
    } else if (type === "tokenize") {
      const reqDispose = disposeEpoch;
      await enqueueOp(() => tokenizeText(id, data.text, reqDispose));
    } else if (type === "generate") {
      const reqDispose = disposeEpoch;
      await enqueueOp(() => generateContinuation(id, data.prompt, data.opts || {}, reqDispose));
    } else if (type === "inspectNextToken") {
      const reqDispose = disposeEpoch;
      await enqueueOp(() => inspectNextToken(id, data.prompt, data.opts || {}, reqDispose));
    } else if (type === "cancel") {
      if (activeStopper) {
        try {
          activeStopper.interrupt();
        } catch { /* ignore */ }
      }
    } else if (type === "dispose") {
      disposeEpoch += 1;
      loadEpoch += 1;
      loadingPromise = null;
      if (activeStopper) {
        try {
          activeStopper.interrupt();
        } catch { /* ignore */ }
      }
      await enqueueOp(async () => {
        await releaseCurrentPipeline();
        post({ type: "disposed", id: id ?? null });
      });
    }
  } catch (err) {
    if (err?.cancelledByEpoch) return;
    post({
      type: "error",
      id: id ?? null,
      message: String(err?.message ?? err),
    });
  }
});
