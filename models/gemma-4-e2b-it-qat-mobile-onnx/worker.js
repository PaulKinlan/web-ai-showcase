// Gemma 4 E2B Instruct QAT Mobile ONNX — dedicated module Web Worker (ALL inference off the main thread).
//
// Model:   onnx-community/gemma-4-E2B-it-qat-mobile-ONNX (Apache-2.0, model_type: gemma4,
//          Gemma4ForConditionalGeneration) — base google/gemma-4-E2B-it-qat-mobile-transformers.
// Runtime: Transformers.js 4.3.2 pinned LOCALLY in this one worker (the shared ../../lib/webai.js
//          stays untouched at 3.7.5). Gemma 4 classes do not exist in 3.7.5.
// Weights: 4 WebGPU subgraphs selected by the repo's transformers.js_config — embed_tokens q2f16,
//          decoder_model_merged q2f16, vision_encoder fp16, audio_encoder q2f16 (+ tokenizer/configs)
//          = 2,603,949,446 B (2,603.9 MB decimal). WebGPU is REQUIRED; there is no CPU/WASM fallback.
// Note:    preprocessor_config.json only describes the audio feature extractor and omits
//          processor_class, so AutoProcessor would return a tokenizer-less base Processor. We load
//          Gemma4Processor directly (it reads processor_config.json: GemmaTokenizer +
//          Gemma4ImageProcessor + Gemma4AudioFeatureExtractor + chat_template.jinja).
//
// Protocol (main → worker):
//   { type: "load", loadId }                         → progress* → ready | error
//   { type: "generate", id, messages, rgba?, width?, height?, audioPcm?, enableThinking,
//     maxNewTokens, doSample, temperature }          → prefill → token* → result | error
//   { type: "stop", id }                             → interrupts the active generate() cleanly
//   { type: "dispose" }                              → releases every ORT session (epoch-cancels loads)

const TRANSFORMERS_URL = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2";
const DTYPE_LABEL = "q2f16 / fp16";
const SESSIONS = ["embed_tokens", "decoder_model_merged", "vision_encoder", "audio_encoder"];

let processor = null;
let model = null;
let RawImageCtor = null;
let TextStreamerCtor = null;
let StoppingCtor = null;
let stoppingCriteria = null;
let adapterInfo = null;
let hasShaderF16 = false;
let loadPromise = null;
let disposeEpoch = 0;
let activeGenerateId = null;

// Strictly FIFO serialisation of every WebGPU / ONNX Runtime operation.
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

// Forward ONLY per-file Transformers.js events (initiate / download / progress / done). The 4.x
// aggregate `progress_total` event is dropped on purpose: forwarding it would register a phantom
// "file" in createDownloadTracker() and double the byte denominator. Per-file progress is throttled
// to one event per 120 ms per file (finished files always pass) so the UI never floods.
const FILE_EVENTS = new Set(["initiate", "download", "progress", "done"]);
const lastProgressAt = new Map();
function postProgress(p) {
  if (!p || typeof p !== "object" || !FILE_EVENTS.has(p.status)) return;
  if (!p.file && !p.name) return;
  if (p.status !== "progress") {
    post({ type: "progress", p: { status: p.status, file: p.file, name: p.name, total: p.total } });
    return;
  }
  const key = String(p.file || p.name);
  const now = performance.now();
  const prev = lastProgressAt.get(key) || 0;
  const finished = p.total && p.loaded >= p.total;
  if (finished || now - prev >= 120) {
    lastProgressAt.set(key, now);
    post({
      type: "progress",
      p: { status: "progress", file: p.file, name: p.name, loaded: p.loaded, total: p.total, progress: p.progress },
    });
  }
}

async function probeWebGpuAdapter() {
  if (typeof navigator === "undefined" || !navigator.gpu) {
    return { available: false, hasF16: false, info: null, reason: "navigator.gpu is absent in this browser" };
  }
  try {
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) {
      return { available: false, hasF16: false, info: null, reason: "no WebGPU hardware adapter was granted" };
    }
    const f16 = Boolean(adapter.features?.has?.("shader-f16"));
    const info = adapter.info
      ? {
          vendor: String(adapter.info.vendor || ""),
          architecture: String(adapter.info.architecture || ""),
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
    if (!Number.isFinite(v)) nanCount++;
    else if (v === imgId) imageTokens++;
    else if (v === audId) audioTokens++;
    else textTokens++;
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
  // Literal quoted repo id at the call site for static model-currency & adoption scanners.
  return await Gemma4Processor.from_pretrained("onnx-community/gemma-4-E2B-it-qat-mobile-ONNX", {
    progress_callback: postProgress,
  });
}

async function loadGemma4Model(Gemma4ForConditionalGeneration) {
  // dtype/device come from the repo's transformers.js_config (q2f16 embed/decoder/audio, fp16 vision).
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

function readyPayload(extra = {}) {
  return {
    type: "ready",
    device: "webgpu",
    dtype: DTYPE_LABEL,
    adapterInfo,
    hasShaderF16,
    sessions: SESSIONS,
    ...extra,
  };
}

async function ensureLoaded({ loadId = null, emitReady = true } = {}) {
  if (model && processor) {
    if (emitReady) post(readyPayload({ loadId, warm: true }));
    return { model, processor };
  }
  if (loadPromise) {
    const loaded = await loadPromise;
    if (emitReady && model && processor) post(readyPayload({ loadId, warm: true }));
    return loaded;
  }

  const reqDisposeEpoch = disposeEpoch;
  const task = (async () => {
    const t0 = performance.now();
    const gpu = await probeWebGpuAdapter();
    if (!gpu.available) {
      throw new Error(`needs-webgpu: Gemma 4 E2B QAT Mobile ships WebGPU-only q2f16/fp16 subgraphs (${gpu.reason}).`);
    }
    adapterInfo = gpu.info;
    hasShaderF16 = gpu.hasF16;

    const mod = await import(TRANSFORMERS_URL);
    if (reqDisposeEpoch !== disposeEpoch) throw makeCancelError("Gemma 4 E2B load cancelled by dispose");

    const {
      Gemma4Processor,
      Gemma4ForConditionalGeneration,
      RawImage,
      TextStreamer,
      InterruptableStoppingCriteria,
      env,
    } = mod;
    env.allowLocalModels = false;
    if (env.backends?.onnx) env.backends.onnx.logLevel = "error";
    RawImageCtor = RawImage;
    TextStreamerCtor = TextStreamer;
    StoppingCtor = InterruptableStoppingCriteria;

    const tp0 = performance.now();
    const loadedProcessor = await loadGemma4Processor(Gemma4Processor);
    const procMs = Math.round(performance.now() - tp0);
    if (reqDisposeEpoch !== disposeEpoch) throw makeCancelError("Gemma 4 E2B load cancelled by dispose");

    const tm0 = performance.now();
    const loadedModel = await loadGemma4Model(Gemma4ForConditionalGeneration);
    const modelMs = Math.round(performance.now() - tm0);
    if (reqDisposeEpoch !== disposeEpoch) {
      try {
        await loadedModel?.dispose?.();
      } catch { /* ignore */ }
      throw makeCancelError("Gemma 4 E2B load cancelled by dispose");
    }

    processor = loadedProcessor;
    model = loadedModel;
    stoppingCriteria = new StoppingCtor();
    return { procMs, modelMs, loadMs: Math.round(performance.now() - t0) };
  })();

  loadPromise = task;
  try {
    const loaded = await task;
    if (emitReady) post(readyPayload({ loadId, ...loaded }));
    return loaded;
  } finally {
    if (loadPromise === task) loadPromise = null;
  }
}

async function runGenerate(msg) {
  const {
    id,
    messages,
    rgba = null,
    width = 0,
    height = 0,
    audioPcm = null,
    enableThinking = false,
    imageTokenBudget = 280,
    maxNewTokens = 160,
    doSample = false,
    temperature = 0.7,
  } = msg;

  const reqDisposeEpoch = disposeEpoch;
  await ensureLoaded({ emitReady: false });
  if (!model || !processor) throw new Error("Gemma 4 E2B is not initialised");
  if (reqDisposeEpoch !== disposeEpoch) throw makeCancelError("generate cancelled by dispose");

  stoppingCriteria = new StoppingCtor();
  activeGenerateId = id;
  const tPrep0 = performance.now();

  // Gemma 4 chat template: content parts ordered audio → image → text expand to <|audio|> / <|image|>
  // soft-token runs; enable_thinking injects <|think|> so the model emits <|channel>thought … <channel|>.
  const prompt = processor.apply_chat_template(messages, {
    add_generation_prompt: true,
    enable_thinking: Boolean(enableThinking),
  });

  let rawImage = null;
  if (rgba && width > 0 && height > 0) {
    const bytes = rgba instanceof ArrayBuffer ? new Uint8ClampedArray(rgba) : new Uint8ClampedArray(rgba.buffer || rgba);
    rawImage = new RawImageCtor(bytes, width, height, 4).rgb();
  }
  const audioInput = audioPcm && audioPcm.length > 0
    ? (audioPcm instanceof Float32Array ? audioPcm : new Float32Array(audioPcm))
    : null;

  // Gemma4ImageProcessor reads max_soft_tokens on every call (inputs are rescaled to fill it), so a
  // per-request vision budget (70 / 140 / 280 soft tokens) is applied here and restored afterwards.
  const imageProcessor = processor.image_processor;
  const defaultBudget = imageProcessor?.max_soft_tokens ?? 280;
  const budget = [70, 140, 280].includes(Number(imageTokenBudget)) ? Number(imageTokenBudget) : defaultBudget;
  let inputs;
  try {
    if (imageProcessor && rawImage) imageProcessor.max_soft_tokens = budget;
    inputs = await processor(prompt, rawImage, audioInput);
  } finally {
    if (imageProcessor) imageProcessor.max_soft_tokens = defaultBudget;
  }
  const prepMs = Math.round(performance.now() - tPrep0);
  const tokenCounts = countModalityTokens(inputs.input_ids, model.config);
  const tensorCheck = inspectTensorIntegrity(inputs);
  const nanCount = tokenCounts.nanCount + tensorCheck.nanCount;

  post({
    type: "prefill",
    id,
    prepMs,
    prompt: String(prompt).slice(0, 4000),
    tokenCounts,
    imageTokenBudget: rawImage ? budget : null,
    tensorShapes: tensorCheck.shapes,
    nanCount,
  });

  let ttftMs = null;
  let streamed = 0;
  const genStart = performance.now();
  const streamer = new TextStreamerCtor(processor.tokenizer, {
    skip_prompt: true,
    skip_special_tokens: false,
    callback_function: (chunk) => {
      if (!chunk) return;
      const now = performance.now();
      if (ttftMs === null) ttftMs = Math.round(now - genStart);
      streamed++;
      post({ type: "token", id, chunk, ttftMs, elapsedMs: Math.round(now - genStart), streamed });
    },
  });

  let outputs = null;
  let generatedIds = null;
  try {
    const genOpts = {
      ...inputs,
      max_new_tokens: Math.max(16, Math.min(512, Math.floor(Number(maxNewTokens) || 160))),
      do_sample: Boolean(doSample),
      streamer,
      stopping_criteria: stoppingCriteria,
    };
    if (doSample) {
      genOpts.temperature = Math.max(0.1, Math.min(1.5, Number(temperature) || 0.7));
      genOpts.top_p = 0.95;
      genOpts.top_k = 64;
    }
    outputs = await model.generate(genOpts);
    const genMs = Math.round(performance.now() - genStart);
    const promptLen = inputs.input_ids.dims[1];
    generatedIds = outputs.slice(null, [promptLen, null]);
    const outputTokens = generatedIds.dims[1];
    const decodedRaw = processor.batch_decode(generatedIds, { skip_special_tokens: false })[0] || "";
    const decodedClean = processor.batch_decode(generatedIds, { skip_special_tokens: true })[0] || "";
    const decodeMs = Math.max(1, genMs - (ttftMs ?? 0));
    const tokPerSec = outputTokens > 1 ? Number((((outputTokens - 1) / decodeMs) * 1000).toFixed(2)) : 0;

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
      imageTokenBudget: rawImage ? budget : null,
      tensorShapes: tensorCheck.shapes,
      nanCount,
      device: "webgpu",
      dtype: DTYPE_LABEL,
    });
  } finally {
    activeGenerateId = null;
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

  if (msg.type === "stop") {
    if (msg.id == null || msg.id === activeGenerateId) {
      try {
        stoppingCriteria?.interrupt?.();
      } catch { /* ignore */ }
    }
    return;
  }

  if (msg.type === "dispose") {
    disposeEpoch += 1;
    try {
      stoppingCriteria?.interrupt?.();
    } catch { /* ignore */ }
    enqueueOp(async () => {
      await releaseCurrentModel();
      post({ type: "disposed" });
    });
    return;
  }

  if (msg.type === "load") {
    enqueueOp(async () => {
      try {
        await ensureLoaded({ loadId: msg.loadId ?? null, emitReady: true });
      } catch (err) {
        if (err?.cancelledByEpoch) return;
        post({ type: "error", id: null, loadId: msg.loadId ?? null, message: String(err?.message ?? err) });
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
