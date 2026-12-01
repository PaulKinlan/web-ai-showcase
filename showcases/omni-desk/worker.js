// Multimodal Omni Desk Web Worker — Gemma 4 E2B Instruct QAT Mobile ONNX
//
// Model:   onnx-community/gemma-4-E2B-it-qat-mobile-ONNX (Apache-2.0, model_type: gemma4)
// Runtime: Isolated Transformers.js 4.3.2 pin strictly inside this worker;
//          shared ../../lib/webai.js stays untouched at 3.7.5.
// Note:    Upstream preprocessor_config.json only lists Gemma4AudioFeatureExtractor and omits
//          processor_class, so we load Gemma4Processor directly (which reads processor_config.json,
//          GemmaTokenizer, Gemma4ImageProcessor, Gemma4AudioFeatureExtractor, and chat_template.jinja).

const TRANSFORMERS_URL = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2";

let processor = null;
let model = null;
let RawImageCtor = null;
let TextStreamerCtor = null;
let stoppingCriteria = null;
let adapterInfo = null;
let hasShaderF16 = false;
let loadPromise = null;
let loadEpoch = 0;

// Strictly FIFO serialization of all WebGPU / ONNX Runtime operations.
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
  if (finished || now - prev >= 120) {
    lastProgressAt.set(key, now);
    post({ type: "progress", p });
  }
}

async function probeWebGpuAdapter() {
  if (typeof navigator === "undefined" || !navigator.gpu) {
    return { available: false, hasF16: false, info: null, reason: "navigator.gpu is absent in this browser" };
  }
  try {
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) {
      return { available: false, hasF16: false, info: null, reason: "No active WebGPU hardware adapter was granted" };
    }
    const f16 = Boolean(adapter.features?.has?.("shader-f16"));
    const info = adapter.info
      ? {
          vendor: String(adapter.info.vendor || ""),
          architecture: String(adapter.info.architecture || ""),
          device: String(adapter.info.device || ""),
          description: String(adapter.info.description || ""),
        }
      : null;
    return { available: true, hasF16: f16, info, reason: null };
  } catch (err) {
    return { available: false, hasF16: false, info: null, reason: String(err?.message ?? err) };
  }
}

function countModalityTokens(inputIdsTensor, config) {
  const data = inputIdsTensor?.data || [];
  const imgId = Number(config?.image_token_id ?? 258880);
  const audId = Number(config?.audio_token_id ?? 258881);
  let imageTokens = 0;
  let audioTokens = 0;
  let textTokens = 0;
  let nanCount = 0;
  for (let i = 0; i < data.length; i++) {
    const v = Number(data[i]);
    if (!Number.isFinite(v)) {
      nanCount++;
    } else if (v === imgId) {
      imageTokens++;
    } else if (v === audId) {
      audioTokens++;
    } else {
      textTokens++;
    }
  }
  return { total: data.length, textTokens, imageTokens, audioTokens, nanCount };
}

function inspectTensorIntegrity(inputs) {
  let nanCount = 0;
  const shapes = {};
  for (const [key, tensor] of Object.entries(inputs || {})) {
    if (!tensor || !tensor.dims) continue;
    shapes[key] = { dims: [...tensor.dims], type: String(tensor.type || "") };
    if (tensor.type === "float32" && tensor.data) {
      const step = Math.max(1, Math.floor(tensor.data.length / 4096));
      for (let i = 0; i < tensor.data.length; i += step) {
        if (!Number.isFinite(tensor.data[i])) nanCount++;
      }
    }
  }
  return { shapes, nanCount };
}

async function loadGemma4Processor(Gemma4Processor) {
  // Literal quoted repo ID at call site for static model-currency & adoption scanners.
  return await Gemma4Processor.from_pretrained("onnx-community/gemma-4-E2B-it-qat-mobile-ONNX", {
    progress_callback: postProgress,
  });
}

async function loadGemma4Model(Gemma4ForConditionalGeneration) {
  // Literal quoted repo ID at call site for static model-currency & adoption scanners.
  return await Gemma4ForConditionalGeneration.from_pretrained("onnx-community/gemma-4-E2B-it-qat-mobile-ONNX", {
    device: "webgpu",
    session_options: { logSeverityLevel: 3 },
    progress_callback: postProgress,
  });
}

async function releaseCurrentModel() {
  const oldModel = model;
  model = null;
  processor = null;
  try {
    stoppingCriteria?.interrupt?.();
  } catch { /* ignore */ }
  stoppingCriteria = null;
  try {
    await oldModel?.dispose?.();
  } catch { /* ignore */ }
}

async function ensureLoaded({ emitReady = true } = {}) {
  if (model && processor) {
    if (emitReady) {
      post({
        type: "ready",
        device: "webgpu",
        dtype: "q2f16 / fp16",
        adapterInfo,
        hasShaderF16,
      });
    }
    return { model, processor };
  }
  if (loadPromise) {
    const loaded = await loadPromise;
    if (emitReady && model && processor) {
      post({
        type: "ready",
        device: "webgpu",
        dtype: "q2f16 / fp16",
        adapterInfo,
        hasShaderF16,
      });
    }
    return loaded;
  }

  const myEpoch = ++loadEpoch;
  const task = (async () => {
    const t0 = performance.now();
    const gpu = await probeWebGpuAdapter();
    if (!gpu.available) {
      throw new Error(
        `Gemma 4 E2B QAT Mobile ONNX requires WebGPU (${gpu.reason || "unavailable on this device"}).`,
      );
    }
    adapterInfo = gpu.info;
    hasShaderF16 = gpu.hasF16;

    const mod = await import(TRANSFORMERS_URL);
    if (myEpoch !== loadEpoch) {
      throw makeCancelError("Gemma 4 E2B load cancelled by dispose");
    }

    const {
      Gemma4Processor,
      Gemma4ForConditionalGeneration,
      RawImage,
      TextStreamer,
      InterruptableStoppingCriteria,
      env,
    } = mod;
    env.allowLocalModels = false;
    if (env.backends?.onnx) {
      env.backends.onnx.logLevel = "error";
    }
    RawImageCtor = RawImage;
    TextStreamerCtor = TextStreamer;

    const tp0 = performance.now();
    const loadedProcessor = await loadGemma4Processor(Gemma4Processor);
    const procMs = Math.round(performance.now() - tp0);
    if (myEpoch !== loadEpoch) {
      throw makeCancelError("Gemma 4 E2B load cancelled by dispose");
    }

    const tm0 = performance.now();
    const loadedModel = await loadGemma4Model(Gemma4ForConditionalGeneration);
    const modelMs = Math.round(performance.now() - tm0);
    if (myEpoch !== loadEpoch) {
      try {
        await loadedModel?.dispose?.();
      } catch { /* ignore */ }
      throw makeCancelError("Gemma 4 E2B load cancelled by dispose");
    }

    processor = loadedProcessor;
    model = loadedModel;
    stoppingCriteria = new InterruptableStoppingCriteria();
    const loadMs = Math.round(performance.now() - t0);
    return { model, processor, procMs, modelMs, loadMs };
  })();

  loadPromise = task;
  try {
    const loaded = await task;
    if (emitReady) {
      post({
        type: "ready",
        device: "webgpu",
        dtype: "q2f16 / fp16",
        adapterInfo,
        hasShaderF16,
        procMs: loaded.procMs,
        modelMs: loaded.modelMs,
        loadMs: loaded.loadMs,
      });
    }
    return loaded;
  } finally {
    if (loadPromise === task) loadPromise = null;
  }
}

async function runGenerate(msg) {
  const {
    id,
    messages,
    imageData = null,
    audioPcm = null,
    enableThinking = false,
    maxNewTokens = 128,
    doSample = false,
    temperature = 0.7,
  } = msg;

  await ensureLoaded({ emitReady: false });
  if (!model || !processor) {
    throw new Error("Gemma 4 E2B is not initialized");
  }

  stoppingCriteria?.reset?.();
  const tPrep0 = performance.now();

  const prompt = processor.apply_chat_template(messages, {
    add_generation_prompt: true,
    enable_thinking: Boolean(enableThinking),
  });

  let rawImage = null;
  if (imageData && imageData.rgba && imageData.width > 0 && imageData.height > 0) {
    rawImage = new RawImageCtor(
      new Uint8ClampedArray(imageData.rgba),
      imageData.width,
      imageData.height,
      4,
    ).rgb();
  }

  const audioInput = audioPcm && audioPcm.length > 0 ? new Float32Array(audioPcm) : null;
  const inputs = await processor(prompt, rawImage, audioInput);
  const prepMs = Math.round(performance.now() - tPrep0);

  const tokenCounts = countModalityTokens(inputs.input_ids, model.config);
  const tensorCheck = inspectTensorIntegrity(inputs);
  const nanCount = tokenCounts.nanCount + tensorCheck.nanCount;

  post({
    type: "inputs",
    id,
    prepMs,
    tokenCounts,
    tensorShapes: tensorCheck.shapes,
    nanCount,
  });

  let ttftMs = null;
  let streamedChunks = 0;
  const genStart = performance.now();
  const streamer = new TextStreamerCtor(processor.tokenizer, {
    skip_prompt: true,
    skip_special_tokens: false,
    callback_function: (chunk) => {
      if (!chunk) return;
      const now = performance.now();
      if (ttftMs === null) ttftMs = Math.round(now - genStart);
      streamedChunks++;
      post({
        type: "token",
        id,
        chunk,
        ttftMs,
        elapsedMs: Math.round(now - genStart),
        streamedChunks,
      });
    },
  });

  let outputs = null;
  let generatedIds = null;
  try {
    const genOpts = {
      ...inputs,
      max_new_tokens: Math.max(16, Math.min(512, Math.floor(Number(maxNewTokens) || 128))),
      do_sample: Boolean(doSample),
      streamer,
      stopping_criteria: stoppingCriteria,
    };
    if (doSample) {
      genOpts.temperature = Math.max(0.1, Math.min(1.5, Number(temperature) || 0.7));
      genOpts.top_p = 0.95;
    }

    outputs = await model.generate(genOpts);
    const genMs = Math.round(performance.now() - genStart);
    const promptLen = inputs.input_ids.dims[1];
    generatedIds = outputs.slice(null, [promptLen, null]);
    const outputTokens = generatedIds.dims[1];
    const decodedRaw = processor.batch_decode(generatedIds, { skip_special_tokens: false })[0] || "";
    const decodedClean = processor.batch_decode(generatedIds, { skip_special_tokens: true })[0] || "";
    const tokPerSec = genMs > 0 ? Number(((outputTokens / genMs) * 1000).toFixed(2)) : 0;

    post({
      type: "result",
      id,
      decodedRaw,
      decodedClean,
      interrupted: Boolean(stoppingCriteria?.interrupted),
      prepMs,
      ttftMs: ttftMs ?? genMs,
      genMs,
      outputTokens,
      tokPerSec,
      tokenCounts,
      tensorShapes: tensorCheck.shapes,
      nanCount,
      device: "webgpu",
      dtype: "q2f16 / fp16",
    });
  } finally {
    for (const v of Object.values(inputs || {})) {
      try {
        v?.dispose?.();
      } catch { /* ignore */ }
    }
    try {
      generatedIds?.dispose?.();
    } catch { /* ignore */ }
    try {
      outputs?.dispose?.();
    } catch { /* ignore */ }
  }
}

self.addEventListener("message", (event) => {
  const msg = event.data;
  if (!msg || typeof msg !== "object") return;

  if (msg.type === "interrupt") {
    try {
      stoppingCriteria?.interrupt?.();
    } catch { /* ignore */ }
    return;
  }

  if (msg.type === "dispose") {
    loadEpoch += 1;
    enqueueOp(async () => {
      await releaseCurrentModel();
      post({ type: "disposed" });
    });
    return;
  }

  if (msg.type === "load") {
    enqueueOp(async () => {
      try {
        await ensureLoaded({ emitReady: true });
      } catch (err) {
        if (err?.cancelledByEpoch) return;
        post({ type: "error", id: msg.id ?? null, message: String(err?.message ?? err) });
      }
    });
    return;
  }

  if (msg.type === "generate") {
    enqueueOp(async () => {
      try {
        await runGenerate(msg);
      } catch (err) {
        if (err?.cancelledByEpoch) return;
        post({ type: "error", id: msg.id ?? null, message: String(err?.message ?? err) });
      }
    });
  }
});
