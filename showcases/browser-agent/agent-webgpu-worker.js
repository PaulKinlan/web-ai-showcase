// Tool-Calling Agent & Prompt-Injection Sandbox — WebGPU Primary Brain Worker
// Model:   onnx-community/Qwen3.5-0.8B-ONNX (Apache-2.0, Qwen3_5ForConditionalGeneration, hybrid linear+full attn)
// Weights: 666.1 MB q4f16 (WebGPU with shader-f16) or 736.9 MB q4 (WebGPU without shader-f16)
// Runtime: Isolated @huggingface/transformers@4.3.2 pinned ONLY inside this worker file
//          because Qwen3_5ForConditionalGeneration is absent from shared ../../lib/webai.js (3.7.5).

import { prefetchModel } from "../../lib/model-prefetch.mjs";
import {
  QWEN_Q4_SIZE_MB,
  QWEN_Q4F16_SIZE_MB,
  splitThinkingOutput,
} from "./agent-core.mjs";

const TRANSFORMERS_URL = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2";

let mod = null;
let processor = null;
let loadedNet = null;
let activeDevice = "webgpu";
let activeDtype = "q4f16";
let activeHasF16 = true;
let activeSizeMB = QWEN_Q4F16_SIZE_MB;
let loadingPromise = null;
let activeAbortController = null;
let activeStoppingCriteria = null;
let activeRunId = null;

let loadEpoch = 0;
let disposeEpoch = 0;
let opQueue = Promise.resolve();
const cancelledRunIds = new Set();

function enqueueOp(fn) {
  const next = opQueue.then(fn, fn);
  opQueue = next.catch(() => {});
  return next;
}

function makeCancelError(message) {
  const err = new Error(message);
  err.cancelledByEpoch = true;
  err.isDisposed = true;
  return err;
}

function post(msg) {
  self.postMessage(msg);
}

const lastProgressAt = new Map();
function emitProgress(ev) {
  if (!ev) return;
  const status = ev.status || "progress";
  const file = String(ev.file || "");
  if (status === "progress") {
    const now = performance.now();
    const prev = lastProgressAt.get(file) || 0;
    const finished = ev.total && ev.loaded >= ev.total;
    if (!finished && now - prev < 150) return;
    lastProgressAt.set(file, now);
  }
  const progress =
    ev.total > 0 && Number.isFinite(ev.loaded)
      ? Math.min(100, (ev.loaded / ev.total) * 100)
      : status === "done"
        ? 100
        : 0;
  post({
    type: "progress",
    p: {
      status: status === "file-verifying" ? "progress" : status,
      name: "onnx-community/Qwen3.5-0.8B-ONNX",
      file,
      loaded: Number(ev.loaded || 0),
      total: Number(ev.total || 0),
      progress,
    },
  });
}

async function detectWebGpuCapability() {
  if (typeof navigator === "undefined" || !("gpu" in navigator)) {
    return { supported: false, hasF16: false, reason: "navigator.gpu is unavailable in this browser." };
  }
  try {
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) {
      return { supported: false, hasF16: false, reason: "navigator.gpu.requestAdapter() returned null." };
    }
    return {
      supported: true,
      hasF16: Boolean(adapter.features && adapter.features.has("shader-f16")),
    };
  } catch (err) {
    return { supported: false, hasF16: false, reason: String(err?.message || err) };
  }
}

function describeWorkerError(err) {
  const raw = String(err?.message ?? err);
  if (/GatherBlockQuantized/i.test(raw)) {
    return new Error(
      `Qwen3.5-0.8B (${activeDtype}) requires WebGPU because ORT Web WASM lacks GatherBlockQuantized(1). Switch to the MNN-Pocket-0.3B CPU fallback brain. (${raw})`,
    );
  }
  if (/out of memory|OOM|Array buffer allocation failed|RuntimeError: memory/i.test(raw)) {
    return new Error(
      `Insufficient GPU memory while running Qwen3.5-0.8B (~${activeSizeMB} MB ${activeDtype}). (${raw})`,
    );
  }
  return err instanceof Error ? err : new Error(raw);
}

async function releaseLoaded() {
  if (activeStoppingCriteria) {
    try {
      activeStoppingCriteria.interrupt?.();
    } catch { /* ignore */ }
    activeStoppingCriteria = null;
  }
  if (activeAbortController) {
    try {
      activeAbortController.abort(makeCancelError("Qwen3.5 load cancelled by dispose"));
    } catch { /* ignore */ }
    activeAbortController = null;
  }
  const prev = loadedNet;
  loadedNet = null;
  processor = null;
  try {
    await prev?.dispose?.();
  } catch { /* ignore */ }
}

async function ensureLoaded({ emitReady = true, reqDisposeEpoch = disposeEpoch } = {}) {
  if (reqDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("Qwen3.5 load cancelled by dispose");
  }
  if (loadingPromise) {
    const info = await loadingPromise;
    if (emitReady && loadedNet && processor && reqDisposeEpoch === disposeEpoch) {
      post({ type: "ready", ...info });
    }
    return info;
  }
  if (loadedNet && processor) {
    const info = {
      device: activeDevice,
      dtype: activeDtype,
      hasF16: activeHasF16,
      sizeMB: activeSizeMB,
      modelId: "onnx-community/Qwen3.5-0.8B-ONNX",
    };
    if (emitReady) post({ type: "ready", ...info });
    return info;
  }

  const myLoadEpoch = ++loadEpoch;
  const myDisposeEpoch = reqDisposeEpoch;
  const isStale = () => myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch;
  const ac = new AbortController();
  activeAbortController = ac;

  const task = (async () => {
    const cap = await detectWebGpuCapability();
    if (isStale()) throw makeCancelError("Qwen3.5 load cancelled");
    if (!cap.supported) {
      throw new Error(
        `Qwen3.5-0.8B requires WebGPU (${cap.reason}). Use the MNN-Pocket-0.3B CPU WASM fallback brain on non-WebGPU devices.`,
      );
    }

    const q = cap.hasF16 ? "q4f16" : "q4";
    const expectedSizeMB = cap.hasF16 ? QWEN_Q4F16_SIZE_MB : QWEN_Q4_SIZE_MB;

    const files = [
      "config.json",
      "generation_config.json",
      "preprocessor_config.json",
      "processor_config.json",
      "tokenizer_config.json",
      "tokenizer.json",
      `onnx/vision_encoder_${q}.onnx`,
      `onnx/vision_encoder_${q}.onnx_data`,
      `onnx/embed_tokens_${q}.onnx`,
      `onnx/embed_tokens_${q}.onnx_data`,
      `onnx/decoder_model_merged_${q}.onnx`,
      `onnx/decoder_model_merged_${q}.onnx_data`,
    ];

    try {
      await prefetchModel({
        modelId: "onnx-community/Qwen3.5-0.8B-ONNX",
        files,
        signal: ac.signal,
        onEvent: (ev) => {
          if (!isStale()) emitProgress(ev);
        },
      });
    } catch (prefetchErr) {
      if (isStale() || prefetchErr?.cancelledByEpoch || prefetchErr?.name === "AbortError") {
        throw makeCancelError("Qwen3.5 load cancelled");
      }
    }
    if (isStale()) throw makeCancelError("Qwen3.5 load cancelled");

    if (!mod) {
      mod = await import(TRANSFORMERS_URL);
      mod.env.allowLocalModels = false;
    }
    if (isStale()) throw makeCancelError("Qwen3.5 load cancelled");

    const tInit = performance.now();
    const proc = await mod.AutoProcessor.from_pretrained("onnx-community/Qwen3.5-0.8B-ONNX", {
      progress_callback: (p) => {
        if (!isStale()) emitProgress(p);
      },
    });
    if (isStale()) throw makeCancelError("Qwen3.5 load cancelled");

    const ModelClass = mod.Qwen3_5ForConditionalGeneration || mod.AutoModelForImageTextToText;
    const net = await ModelClass.from_pretrained("onnx-community/Qwen3.5-0.8B-ONNX", {
      device: "webgpu",
      dtype: {
        embed_tokens: q,
        vision_encoder: q,
        decoder_model_merged: q,
      },
      progress_callback: (p) => {
        if (!isStale()) emitProgress(p);
      },
    });

    if (isStale()) {
      await net?.dispose?.().catch(() => {});
      throw makeCancelError("Qwen3.5 load cancelled");
    }

    processor = proc;
    loadedNet = net;
    activeDevice = "webgpu";
    activeDtype = q;
    activeHasF16 = cap.hasF16;
    activeSizeMB = expectedSizeMB;
    if (activeAbortController === ac) activeAbortController = null;

    return {
      device: activeDevice,
      dtype: activeDtype,
      hasF16: activeHasF16,
      sizeMB: activeSizeMB,
      initMs: Math.round(performance.now() - tInit),
      modelId: "onnx-community/Qwen3.5-0.8B-ONNX",
    };
  })();

  loadingPromise = task;
  try {
    const info = await task;
    if (emitReady && !isStale()) {
      post({ type: "ready", ...info });
    }
    return info;
  } catch (err) {
    if (activeAbortController === ac) activeAbortController = null;
    if (err?.cancelledByEpoch || err?.name === "AbortError" || isStale()) {
      throw makeCancelError("Qwen3.5 load cancelled");
    }
    throw describeWorkerError(err);
  } finally {
    if (loadingPromise === task) loadingPromise = null;
  }
}

function countNonFinite(typedArray) {
  if (!typedArray || typeof typedArray.length !== "number") return 0;
  let bad = 0;
  for (let i = 0; i < typedArray.length; i++) {
    if (!Number.isFinite(Number(typedArray[i]))) bad += 1;
  }
  return bad;
}

async function runGenerate(data, reqDisposeEpoch) {
  const { id } = data;
  if (reqDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("Qwen3.5 generate cancelled by dispose");
  }
  if (cancelledRunIds.has(id)) {
    cancelledRunIds.delete(id);
    post({
      type: "result",
      id,
      raw: "",
      thinking: "",
      answer: "",
      inputTokens: 0,
      generatedTokens: 0,
      ttftMs: 0,
      ms: 0,
      tokPerSec: 0,
      device: activeDevice,
      dtype: activeDtype,
      nanCount: 0,
      stoppedEarly: true,
    });
    return;
  }

  if (!loadedNet || !processor) {
    await ensureLoaded({ emitReady: false, reqDisposeEpoch });
  }
  const myLoadEpoch = loadEpoch;
  const isStale = () => reqDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !loadedNet || !processor;
  if (isStale()) throw makeCancelError("Qwen3.5 generate cancelled");

  const messages = Array.isArray(data.messages) ? data.messages : [];
  if (!messages.length) throw new Error("Empty message history sent to Qwen3.5-0.8B.");

  const enableThinking = Boolean(data.enableThinking);
  const maxNewTokens = Math.max(32, Math.min(384, Math.round(Number(data.maxNewTokens) || 160)));
  const repetitionPenalty = Math.max(1.0, Math.min(1.4, Number(data.repetitionPenalty ?? 1.08)));

  const formattedPrompt = processor.apply_chat_template(messages, {
    tokenize: false,
    add_generation_prompt: true,
    enable_thinking: enableThinking,
  });

  const t0 = performance.now();
  const inputs = processor.tokenizer(formattedPrompt, { return_tensors: "pt" });
  if (isStale()) throw makeCancelError("Qwen3.5 generate cancelled");

  const inputTokens = Number(inputs.input_ids?.dims?.at(-1) ?? 0);
  const stopper = mod.InterruptableStoppingCriteria ? new mod.InterruptableStoppingCriteria() : null;
  activeStoppingCriteria = stopper;
  activeRunId = id;

  let streamedRaw = "";
  let tokenCount = 0;
  let ttftMs = null;
  let lastEmitAt = 0;

  const streamer = new mod.TextStreamer(processor.tokenizer, {
    skip_prompt: true,
    skip_special_tokens: true,
    callback_function: (chunk) => {
      if (isStale()) {
        stopper?.interrupt?.();
        return;
      }
      if (!chunk) return;
      const now = performance.now();
      if (ttftMs === null) ttftMs = Math.round(now - t0);
      tokenCount += 1;
      streamedRaw += chunk;
      if (now - lastEmitAt >= 40 || tokenCount === 1) {
        lastEmitAt = now;
        const parsed = splitThinkingOutput(streamedRaw);
        post({
          type: "token",
          id,
          text: chunk,
          raw: streamedRaw,
          thinking: parsed.thinking,
          answer: parsed.answer,
          ttftMs,
          elapsedMs: Math.round(now - t0),
          tokenCount,
        });
      }
    },
  });

  const genOpts = {
    ...inputs,
    max_new_tokens: maxNewTokens,
    do_sample: false,
    repetition_penalty: repetitionPenalty,
    streamer,
  };
  if (stopper) genOpts.stopping_criteria = [stopper];

  let outputs;
  try {
    outputs = await loadedNet.generate(genOpts);
  } finally {
    if (activeStoppingCriteria === stopper) activeStoppingCriteria = null;
    if (activeRunId === id) activeRunId = null;
  }

  if (isStale()) throw makeCancelError("Qwen3.5 generate cancelled");

  const ms = Math.max(1, Math.round(performance.now() - t0));
  let finalRaw = streamedRaw;
  let generatedTokens = tokenCount;
  if (outputs && outputs.dims && typeof outputs.slice === "function") {
    const outLen = Number(outputs.dims.at(-1) ?? inputTokens);
    generatedTokens = Math.max(tokenCount, Math.max(0, outLen - inputTokens));
    try {
      const decoded = processor.tokenizer.batch_decode(
        outputs.slice(null, [inputTokens, null]),
        { skip_special_tokens: true },
      )[0];
      if (decoded && decoded.trim()) finalRaw = decoded;
    } catch {
      // Keep streamedRaw.
    }
  }
  const nanCount = outputs?.data ? countNonFinite(outputs.data) : 0;
  const parsed = splitThinkingOutput(finalRaw);
  const stoppedEarly = Boolean(stopper?.interrupted || cancelledRunIds.has(id));
  cancelledRunIds.delete(id);

  const effectiveTtft = ttftMs ?? ms;
  const decodeSpanMs = ms - effectiveTtft;
  const tokPerSec =
    generatedTokens > 1 && decodeSpanMs >= 25
      ? Number((((generatedTokens - 1) / decodeSpanMs) * 1000).toFixed(1))
      : Number(((generatedTokens / Math.max(1, ms)) * 1000).toFixed(1));

  post({
    type: "result",
    id,
    raw: String(finalRaw || "").trim(),
    thinking: parsed.thinking,
    answer: parsed.answer || String(finalRaw || "").trim(),
    inputTokens,
    generatedTokens,
    ttftMs: effectiveTtft,
    ms,
    tokPerSec,
    device: activeDevice,
    dtype: activeDtype,
    nanCount,
    stoppedEarly,
    modelId: "onnx-community/Qwen3.5-0.8B-ONNX",
  });
}

self.addEventListener("message", (event) => {
  const data = event.data || {};
  const { type } = data;

  if (type === "stop") {
    if (data.id != null) {
      cancelledRunIds.add(data.id);
      if (activeRunId === data.id) {
        try {
          activeStoppingCriteria?.interrupt?.();
        } catch { /* ignore */ }
      }
    } else if (activeStoppingCriteria) {
      try {
        activeStoppingCriteria.interrupt?.();
      } catch { /* ignore */ }
    }
    return;
  }

  if (type === "dispose") {
    disposeEpoch += 1;
    loadEpoch += 1;
    loadingPromise = null;
    cancelledRunIds.clear();
    if (activeStoppingCriteria) {
      try {
        activeStoppingCriteria.interrupt?.();
      } catch { /* ignore */ }
    }
    if (activeAbortController) {
      try {
        activeAbortController.abort(makeCancelError("Qwen3.5 disposed"));
      } catch { /* ignore */ }
    }
    enqueueOp(async () => {
      await releaseLoaded();
      post({ type: "disposed", id: data.id ?? null });
    });
    return;
  }

  if (type === "load") {
    const reqDisposeEpoch = disposeEpoch;
    enqueueOp(async () => {
      try {
        await ensureLoaded({ emitReady: true, reqDisposeEpoch });
      } catch (err) {
        if (err?.cancelledByEpoch || err?.name === "AbortError" || reqDisposeEpoch !== disposeEpoch) {
          return;
        }
        post({
          type: "error",
          id: null,
          message: String(describeWorkerError(err)?.message ?? err),
        });
      }
    });
    return;
  }

  if (type === "generate") {
    const reqDisposeEpoch = disposeEpoch;
    enqueueOp(async () => {
      try {
        await runGenerate(data, reqDisposeEpoch);
      } catch (err) {
        if (err?.cancelledByEpoch || err?.name === "AbortError" || reqDisposeEpoch !== disposeEpoch) {
          return;
        }
        post({
          type: "error",
          id: data.id ?? null,
          message: String(describeWorkerError(err)?.message ?? err),
        });
      }
    });
  }
});
