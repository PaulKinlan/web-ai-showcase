// Qwen3.5-0.8B Multimodal VLM Web Worker — off-main-thread image-text-to-text & text-only
// generation using Qwen3_5ForConditionalGeneration (hybrid 18 linear + 6 full gated-attention
// layers, Apache-2.0, onnx-community/Qwen3.5-0.8B-ONNX).
//
// Runtime pin: scoped strictly to THIS worker only (Transformers.js 4.3.2), because model_type
// "qwen3_5" and Qwen3_5ForConditionalGeneration are absent from shared lib/webai.js (3.7.5).
// Caching: resumable SHA-256-verified prefetch into "transformers-cache" via ../../lib/model-prefetch.mjs.
// Backend: WebGPU q4f16 (666.1 MB) when adapter supports shader-f16, else q4 (736.9 MB).
// CPU WASM note: ORT Web lacks a CPU kernel for com.microsoft.GatherBlockQuantized(1) on quantized
// embed_tokens & vision_encoder pos_embed, so WebGPU is required for quantized weights.

import { prefetchModel } from "../../lib/model-prefetch.mjs";
import {
  DEFAULT_MAX_NEW_TOKENS,
  DEFAULT_REPETITION_PENALTY,
  Q4_SIZE_MB,
  Q4F16_SIZE_MB,
  splitThinkingOutput,
} from "./qwen35-core.mjs";

const TRANSFORMERS_URL = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2";

let mod = null;
let processor = null;
let model = null;
let activeDevice = "webgpu";
let activeDtype = "q4f16";
let activeHasF16 = true;
let activeSizeMB = Q4F16_SIZE_MB;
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
    return {
      supported: false,
      hasF16: false,
      reason: "navigator.gpu is unavailable in this browser.",
    };
  }
  try {
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) {
      return {
        supported: false,
        hasF16: false,
        reason: "navigator.gpu.requestAdapter() returned null.",
      };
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
      "Quantized Qwen3.5-0.8B (q4f16/q4) requires WebGPU: ONNX Runtime Web's CPU WASM provider lacks " +
        `a kernel for GatherBlockQuantized(1). Open this demo in a WebGPU-enabled browser. (${raw})`,
    );
  }
  if (/out of memory|OOM|Array buffer allocation failed|RuntimeError: memory/i.test(raw)) {
    return new Error(
      `Insufficient GPU or system memory while running Qwen3.5-0.8B (~${activeSizeMB} MB ${activeDtype}). ` +
        `Try lowering Max Image Edge or releasing unused models. (${raw})`,
    );
  }
  if (/no available backend|Failed to get GPU adapter|requestAdapter|WebGPU/i.test(raw)) {
    return new Error(
      `No usable WebGPU adapter is available for Qwen3.5-0.8B. (${raw})`,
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
  const prev = model;
  model = null;
  processor = null;
  try {
    await prev?.dispose?.();
  } catch { /* ignore */ }
}

async function ensureLoaded({ emitReady = true, loadId = null, reqDisposeEpoch = disposeEpoch } = {}) {
  if (reqDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("Qwen3.5 load cancelled by dispose");
  }
  if (loadingPromise) {
    const info = await loadingPromise;
    if (emitReady && model && processor && reqDisposeEpoch === disposeEpoch) {
      post({ type: "ready", ...info, loadId });
    }
    return info;
  }
  if (model && processor) {
    const info = {
      device: activeDevice,
      dtype: activeDtype,
      dtypeLabel: `${activeDtype} (WebGPU)`,
      hasF16: activeHasF16,
      sizeMB: activeSizeMB,
      sessions: Object.keys(model.sessions ?? {}),
    };
    if (emitReady) post({ type: "ready", ...info, loadId });
    return info;
  }

  const myLoadEpoch = ++loadEpoch;
  const myDisposeEpoch = reqDisposeEpoch;
  const isStale = () => myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch;
  const ac = new AbortController();
  activeAbortController = ac;

  const task = (async () => {
    const cap = await detectWebGpuCapability();
    if (isStale()) throw makeCancelError("Qwen3.5 load cancelled by dispose or reload");
    if (!cap.supported) {
      throw new Error(
        `Qwen3.5-0.8B requires WebGPU (${cap.reason}). Quantized q4f16/q4 weights cannot run on CPU WASM because ORT Web lacks a GatherBlockQuantized(1) CPU kernel.`,
      );
    }

    const q = cap.hasF16 ? "q4f16" : "q4";
    const expectedSizeMB = cap.hasF16 ? Q4F16_SIZE_MB : Q4_SIZE_MB;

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
          if (isStale()) return;
          emitProgress(ev);
        },
      });
    } catch (prefetchErr) {
      if (isStale() || prefetchErr?.cancelledByEpoch || prefetchErr?.name === "AbortError") {
        throw makeCancelError("Qwen3.5 load cancelled by dispose");
      }
      // Fall through to Transformers.js direct fetch if paths-info metadata lookup failed transiently.
    }
    if (isStale()) throw makeCancelError("Qwen3.5 load cancelled by dispose or reload");

    if (!mod) {
      mod = await import(TRANSFORMERS_URL);
      mod.env.allowLocalModels = false;
    }
    if (isStale()) throw makeCancelError("Qwen3.5 load cancelled by dispose or reload");

    const tInit = performance.now();
    const proc = await mod.AutoProcessor.from_pretrained("onnx-community/Qwen3.5-0.8B-ONNX", {
      progress_callback: (p) => {
        if (!isStale()) emitProgress(p);
      },
    });
    if (isStale()) throw makeCancelError("Qwen3.5 load cancelled by dispose or reload");

    const ModelClass = mod.Qwen3_5ForConditionalGeneration || mod.AutoModelForImageTextToText;
    const loadedModel = await ModelClass.from_pretrained("onnx-community/Qwen3.5-0.8B-ONNX", {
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
      await loadedModel?.dispose?.().catch(() => {});
      throw makeCancelError("Qwen3.5 load cancelled by dispose or reload");
    }

    processor = proc;
    model = loadedModel;
    activeDevice = "webgpu";
    activeDtype = q;
    activeHasF16 = cap.hasF16;
    activeSizeMB = expectedSizeMB;
    if (activeAbortController === ac) activeAbortController = null;

    return {
      device: activeDevice,
      dtype: activeDtype,
      dtypeLabel: `${activeDtype} (WebGPU)`,
      hasF16: activeHasF16,
      sizeMB: activeSizeMB,
      initMs: Math.round(performance.now() - tInit),
      sessions: Object.keys(model.sessions ?? {}),
    };
  })();

  loadingPromise = task;
  try {
    const info = await task;
    if (emitReady && !isStale()) {
      post({ type: "ready", ...info, loadId });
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
    const v = Number(typedArray[i]);
    if (!Number.isFinite(v)) bad += 1;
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
      visionTokens: 0,
      textTokens: 0,
      generatedTokens: 0,
      ttftMs: 0,
      ms: 0,
      tokPerSec: 0,
      tokenLatencies: [],
      imageGridThw: null,
      pixelValuesDims: null,
      formattedPrompt: "",
      device: activeDevice,
      dtype: activeDtype,
      hasF16: activeHasF16,
      nanCount: 0,
      stoppedEarly: true,
    });
    return;
  }

  if (!model || !processor) {
    await ensureLoaded({ emitReady: false, reqDisposeEpoch });
  }
  const myLoadEpoch = loadEpoch;
  const isStale = () => reqDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !model || !processor;
  if (isStale()) throw makeCancelError("Qwen3.5 generate cancelled by dispose");

  const messages = Array.isArray(data.messages) ? data.messages : [];
  if (!messages.length) {
    throw new Error("Empty message list sent to Qwen3.5-0.8B.");
  }

  const enableThinking = Boolean(data.enableThinking);
  const maxNewTokens = Math.max(24, Math.min(768, Math.round(Number(data.maxNewTokens) || DEFAULT_MAX_NEW_TOKENS)));
  const repetitionPenalty = Math.max(
    1.0,
    Math.min(1.6, Number(data.repetitionPenalty ?? DEFAULT_REPETITION_PENALTY)),
  );
  const doSample = Boolean(data.doSample);
  const temperature = Math.max(0.1, Math.min(1.5, Number(data.temperature ?? 0.6)));
  const topP = Math.max(0.1, Math.min(1.0, Number(data.topP ?? 0.95)));
  const topK = Math.max(1, Math.min(100, Math.round(Number(data.topK ?? 20))));

  const hasImage = Boolean(data.rgbaBuffer && Number(data.width) > 0 && Number(data.height) > 0);
  const formattedPrompt = processor.apply_chat_template(messages, {
    tokenize: false,
    add_generation_prompt: true,
    enable_thinking: enableThinking,
  });

  const t0 = performance.now();
  let inputs;
  let imageGridThw = null;
  let pixelValuesDims = null;
  let nanCount = 0;

  if (hasImage) {
    const rgba = new Uint8ClampedArray(data.rgbaBuffer);
    const width = Math.round(Number(data.width));
    const height = Math.round(Number(data.height));
    const rawImage = new mod.RawImage(rgba, width, height, 4).rgb();
    inputs = await processor(formattedPrompt, rawImage);
    if (inputs?.pixel_values?.dims) {
      pixelValuesDims = Array.from(inputs.pixel_values.dims);
      nanCount += countNonFinite(inputs.pixel_values.data);
    }
    if (inputs?.image_grid_thw?.data) {
      imageGridThw = Array.from(inputs.image_grid_thw.data, (v) => Number(v));
    }
  } else {
    inputs = processor.tokenizer(formattedPrompt, { return_tensors: "pt" });
  }

  if (isStale()) throw makeCancelError("Qwen3.5 generate cancelled by dispose");

  const inputIds = inputs.input_ids;
  const inputTokens = Number(inputIds?.dims?.at(-1) ?? 0);
  const imageTokenId = Number(
    model?.config?.image_token_id ?? processor?.tokenizer?.convert_tokens_to_ids?.("<|image_pad|>") ?? -1,
  );
  let visionTokens = 0;
  if (hasImage && inputIds?.data && imageTokenId >= 0) {
    const ids = inputIds.data;
    for (let i = 0; i < ids.length; i++) {
      if (Number(ids[i]) === imageTokenId) visionTokens += 1;
    }
  }
  const textTokens = Math.max(0, inputTokens - visionTokens);

  post({
    type: "prefill",
    id,
    hasImage,
    inputTokens,
    visionTokens,
    textTokens,
    imageGridThw,
    pixelValuesDims,
    formattedPrompt,
    pixelNanCount: nanCount,
  });

  const stopper = mod.InterruptableStoppingCriteria ? new mod.InterruptableStoppingCriteria() : null;
  activeStoppingCriteria = stopper;
  activeRunId = id;

  let streamedRaw = "";
  let tokenCount = 0;
  let ttftMs = null;
  let prevTokenAt = t0;
  let lastEmitAt = 0;
  const tokenLatencies = [];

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
      if (ttftMs == null) ttftMs = Math.round(now - t0);
      const interMs = Math.round(now - prevTokenAt);
      prevTokenAt = now;
      tokenCount += 1;
      if (tokenLatencies.length < 120) tokenLatencies.push(interMs);
      streamedRaw += chunk;

      if (now - lastEmitAt >= 40) {
        lastEmitAt = now;
        const elapsedMs = Math.max(1, Math.round(now - t0));
        const parsed = splitThinkingOutput(streamedRaw);
        post({
          type: "token",
          id,
          chunk,
          raw: streamedRaw,
          thinking: parsed.thinking,
          answer: parsed.answer,
          inThinkingBlock: parsed.inThinkingBlock,
          tokenCount,
          ttftMs,
          elapsedMs,
          interTokenMs: interMs,
          tokPerSec: Number(((tokenCount / elapsedMs) * 1000).toFixed(1)),
        });
      }
    },
  });

  const genOpts = {
    ...inputs,
    max_new_tokens: maxNewTokens,
    do_sample: doSample,
    repetition_penalty: repetitionPenalty,
    streamer,
  };
  if (doSample) {
    genOpts.temperature = temperature;
    genOpts.top_p = topP;
    genOpts.top_k = topK;
  }
  if (stopper) {
    genOpts.stopping_criteria = [stopper];
  }

  let outputs;
  try {
    outputs = await model.generate(genOpts);
  } finally {
    if (activeStoppingCriteria === stopper) activeStoppingCriteria = null;
    if (activeRunId === id) activeRunId = null;
  }

  if (isStale()) throw makeCancelError("Qwen3.5 generate cancelled by dispose");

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
      // Fall back to streamedRaw
    }
  }
  if (outputs?.data) {
    nanCount += countNonFinite(outputs.data);
  }

  const parsed = splitThinkingOutput(finalRaw);
  const stoppedEarly = Boolean(stopper?.interrupted || cancelledRunIds.has(id));
  cancelledRunIds.delete(id);
  const decodeMs = ttftMs != null && ms > ttftMs ? ms - ttftMs : ms;
  const tokPerSec = decodeMs > 0 ? Number(((generatedTokens / decodeMs) * 1000).toFixed(1)) : 0;

  post({
    type: "result",
    id,
    hasImage,
    raw: String(finalRaw || "").trim(),
    thinking: parsed.thinking,
    answer: parsed.answer || String(finalRaw || "").trim(),
    enableThinking,
    inputTokens,
    visionTokens,
    textTokens,
    generatedTokens,
    ttftMs: ttftMs ?? ms,
    ms,
    tokPerSec,
    tokenLatencies,
    imageGridThw,
    pixelValuesDims,
    formattedPrompt,
    repetitionPenalty,
    doSample,
    temperature: doSample ? temperature : null,
    device: activeDevice,
    dtype: activeDtype,
    hasF16: activeHasF16,
    sessions: Object.keys(model.sessions ?? {}),
    nanCount,
    stoppedEarly,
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
        await ensureLoaded({ emitReady: true, loadId: data.loadId ?? null, reqDisposeEpoch });
      } catch (err) {
        if (err?.cancelledByEpoch || err?.name === "AbortError" || reqDisposeEpoch !== disposeEpoch) {
          return;
        }
        post({
          type: "error",
          id: null,
          loadId: data.loadId ?? null,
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
