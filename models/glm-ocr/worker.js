// GLM-OCR Web Worker — off-main-thread WebGPU vision-language OCR
// (zai-org/GLM-OCR -> onnx-community/GLM-OCR-ONNX, model_type: glm_ocr, MIT).
//
// Runtime escape hatch: pinned LOCALLY inside this worker ONLY to Transformers.js 4.3.2
// because GlmOcrForConditionalGeneration and Glm46VProcessor are absent from the shared
// 3.7.5 pin in ../../lib/webai.js (never modifies lib/webai.js).
//
// Verified WebGPU & ONNX Runtime notes:
//   - Upstream onnx-community/GLM-OCR-ONNX config.json omits *_q4f16.onnx and *_q4.onnx from
//     transformers.js_config.use_external_data_format, so we explicitly pass
//     use_external_data_format: true to fetch all 3 .onnx_data sidecars:
//     q4f16 = 658.14 MB (catalogue 658.1 MB) | q4 fallback = 742.38 MB (catalogue 742.4 MB).
//   - On CPU WASM (--disable-gpu / no WebGPU adapter), ORT Web's WASM EP lacks a CPU kernel
//     for GatherBlockQuantized(1) (ERROR_CODE: 9) on /model/embed_tokens/Gather_Quant, so
//     WebGPU is genuinely required and disclosed honestly before any download starts.

const TRANSFORMERS_URL = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2";

const TASK_PROMPTS = Object.freeze({
  text: "Text Recognition:",
  formula: "Formula Recognition:",
  table: "Table Recognition:",
});

let lib = null;
let processor = null;
let model = null;
let activeDevice = "webgpu";
let activeDtype = "q4f16";
let activeHasF16 = true;
let activeSizeMB = 658.1;
let activeSessions = [];
let loadingPromise = null;
let loadEpoch = 0;
let disposeEpoch = 0;

// Strictly FIFO serialization of all WebGPU/ORT operations (load, recognize, dispose).
let opQueue = Promise.resolve();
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
        reason: "navigator.gpu.requestAdapter() returned null (no active WebGPU adapter).",
      };
    }
    const info = adapter.info || {};
    return {
      supported: true,
      hasF16: Boolean(adapter.features && adapter.features.has("shader-f16")),
      vendor: info.vendor || "",
      architecture: info.architecture || "",
    };
  } catch (err) {
    return {
      supported: false,
      hasF16: false,
      reason: String(err?.message || err),
    };
  }
}

function describeLoadError(err) {
  if (err?.cancelledByEpoch) return err;
  const raw = String(err?.message ?? err);
  if (/GatherBlockQuantized|ERROR_CODE:\s*9/i.test(raw)) {
    return new Error(
      "Quantized GLM-OCR (q4f16/q4) requires WebGPU: ONNX Runtime Web's CPU WASM EP fails " +
        `GatherBlockQuantized(1) (ERROR_CODE: 9) on /model/embed_tokens/Gather_Quant. (Original: ${raw})`,
    );
  }
  if (/out of memory|OOM|Array buffer allocation failed|RuntimeError: memory/i.test(raw)) {
    return new Error(
      `Insufficient GPU/system memory while initialising GLM-OCR (~658.1 MB q4f16). Close other heavy tabs and retry. (Original: ${raw})`,
    );
  }
  if (/no available backend|Failed to get GPU adapter|requestAdapter|WebGPU/i.test(raw)) {
    return new Error(
      `No usable WebGPU adapter is available for GLM-OCR. CPU WASM cannot run GatherBlockQuantized(1) (ERROR_CODE: 9). (Original: ${raw})`,
    );
  }
  return err instanceof Error ? err : new Error(raw);
}

async function disposeLoaded() {
  loadingPromise = null;
  const prevModel = model;
  model = null;
  processor = null;
  activeSessions = [];
  if (prevModel) {
    try {
      await prevModel.dispose?.();
    } catch {
      // Session already freed.
    }
  }
}

async function ensureLoaded({
  emitReady = true,
  loadId = null,
  reqDisposeEpoch = disposeEpoch,
} = {}) {
  if (reqDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("GLM-OCR load cancelled by dispose");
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
      hasF16: activeHasF16,
      sizeMB: activeSizeMB,
      sessions: activeSessions,
    };
    if (emitReady) post({ type: "ready", ...info, loadId });
    return info;
  }

  const myLoadEpoch = ++loadEpoch;
  const myDisposeEpoch = reqDisposeEpoch;
  const isStale = () => myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch;

  const task = (async () => {
    const cap = await detectWebGpuCapability();
    if (isStale()) throw makeCancelError("GLM-OCR load cancelled by dispose");
    if (!cap.supported) {
      throw new Error(
        `GLM-OCR requires WebGPU (${cap.reason}). ONNX Runtime Web's CPU WASM EP fails GatherBlockQuantized(1) (ERROR_CODE: 9) on embed_tokens.`,
      );
    }

    const targetDtype = cap.hasF16 ? "q4f16" : "q4";
    const targetSizeMB = cap.hasF16 ? 658.1 : 742.4;

    if (!lib) {
      lib = await import(TRANSFORMERS_URL);
      lib.env.allowLocalModels = false;
    }
    if (isStale()) throw makeCancelError("GLM-OCR load cancelled by dispose");

    let loadedProcessor = null;
    let loadedModel = null;
    try {
      loadedProcessor = await lib.AutoProcessor.from_pretrained("onnx-community/GLM-OCR-ONNX", {
        progress_callback: postProgress,
      });
      if (isStale()) throw makeCancelError("GLM-OCR load cancelled by dispose");

      const ModelClass = lib.GlmOcrForConditionalGeneration || lib.AutoModelForImageTextToText;
      loadedModel = await ModelClass.from_pretrained("onnx-community/GLM-OCR-ONNX", {
        device: "webgpu",
        dtype: targetDtype,
        use_external_data_format: true,
        progress_callback: postProgress,
      });
    } catch (err) {
      try {
        await loadedModel?.dispose?.();
      } catch { /* ignore */ }
      throw describeLoadError(err);
    }

    if (isStale()) {
      try {
        await loadedModel?.dispose?.();
      } catch { /* ignore */ }
      throw makeCancelError("GLM-OCR load cancelled by dispose");
    }

    processor = loadedProcessor;
    model = loadedModel;
    activeDevice = "webgpu";
    activeDtype = targetDtype;
    activeHasF16 = cap.hasF16;
    activeSizeMB = targetSizeMB;
    activeSessions = Object.keys(model.sessions ?? {});

    return {
      device: activeDevice,
      dtype: activeDtype,
      hasF16: activeHasF16,
      sizeMB: activeSizeMB,
      sessions: activeSessions,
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
    if (loadingPromise === task) {
      loadingPromise = null;
    }
  }
}

async function recognizeDocument(payload, reqDisposeEpoch = disposeEpoch) {
  const id = payload?.id;
  if (reqDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("GLM-OCR recognize cancelled by dispose");
  }
  if (!model || !processor) {
    await ensureLoaded({ emitReady: false, reqDisposeEpoch });
  }
  const myLoadEpoch = loadEpoch;
  if (reqDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !model || !processor) {
    throw makeCancelError("GLM-OCR recognize cancelled by dispose");
  }

  const mode = TASK_PROMPTS[payload?.mode] ? payload.mode : "text";
  const promptText = TASK_PROMPTS[mode];
  const maxNewTokens = Math.max(48, Math.min(1024, Number(payload?.maxNewTokens) || 448));

  const t0 = performance.now();
  let image;
  if (typeof payload?.dataUrl === "string" && payload.dataUrl.startsWith("data:image/")) {
    image = await lib.RawImage.fromURL(payload.dataUrl);
  } else if (payload?.rgba && payload?.width && payload?.height) {
    const u8 = new Uint8ClampedArray(payload.rgba);
    image = new lib.RawImage(u8, payload.width, payload.height, 4);
  } else {
    throw new Error("Missing image input for GLM-OCR inference.");
  }

  if (reqDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !model) {
    throw makeCancelError("GLM-OCR recognize cancelled by dispose");
  }

  const messages = [
    {
      role: "user",
      content: [
        { type: "image" },
        { type: "text", text: promptText },
      ],
    },
  ];
  const chatPrompt = processor.apply_chat_template(messages, { add_generation_prompt: true });
  const inputs = await processor(chatPrompt, image);
  const inputLen = inputs.input_ids.dims.at(-1);
  const pixelDims = inputs.pixel_values?.dims ? [...inputs.pixel_values.dims] : [];
  const imageGridThw = inputs.image_grid_thw?.data ? Array.from(inputs.image_grid_thw.data, Number) : [];

  let streamedText = "";
  let tokenCount = 0;
  let lastEmit = 0;
  const streamer = new lib.TextStreamer(processor.tokenizer, {
    skip_prompt: true,
    skip_special_tokens: true,
    callback_function: (chunk) => {
      if (!chunk || reqDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) return;
      streamedText += chunk;
      tokenCount += 1;
      const now = performance.now();
      if (now - lastEmit >= 45) {
        lastEmit = now;
        post({ type: "token", id, text: chunk, accumulated: streamedText, tokenCount });
      }
    },
  });

  const outputs = await model.generate({
    ...inputs,
    max_new_tokens: maxNewTokens,
    do_sample: false,
    streamer,
  });

  if (reqDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
    throw makeCancelError("GLM-OCR recognize cancelled by dispose");
  }

  // Real numeric integrity audit across output token IDs
  let nanCount = 0;
  const outData = outputs?.data;
  if (outData && typeof outData.length === "number") {
    for (let i = 0; i < outData.length; i++) {
      const v = typeof outData[i] === "bigint" ? Number(outData[i]) : Number(outData[i]);
      if (!Number.isFinite(v)) nanCount += 1;
    }
  }

  const ms = Math.round(performance.now() - t0);
  const decoded = processor.batch_decode(outputs.slice(null, [inputLen, null]), {
    skip_special_tokens: true,
  })[0];
  const generatedTokens = Math.max(0, outputs.dims.at(-1) - inputLen);
  const tokPerSec = ms > 0 ? Number(((generatedTokens / ms) * 1000).toFixed(1)) : 0;

  post({
    type: "result",
    id,
    mode,
    promptText,
    chatPrompt,
    text: String(decoded || streamedText || "").trim(),
    generatedTokens,
    inputTokens: inputLen,
    pixelDims,
    imageGridThw,
    ms,
    tokPerSec,
    device: activeDevice,
    dtype: activeDtype,
    hasF16: activeHasF16,
    sizeMB: activeSizeMB,
    sessions: activeSessions,
    imageWidth: image.width,
    imageHeight: image.height,
    nanCount,
  });
}

self.addEventListener("message", async (e) => {
  const data = e.data || {};
  const { type } = data;
  try {
    if (type === "load") {
      const reqDisposeEpoch = disposeEpoch;
      await enqueueOp(() =>
        ensureLoaded({
          emitReady: true,
          loadId: data.loadId ?? null,
          reqDisposeEpoch,
        }),
      );
    } else if (type === "recognize") {
      const reqDisposeEpoch = disposeEpoch;
      await enqueueOp(() => recognizeDocument(data, reqDisposeEpoch));
    } else if (type === "dispose") {
      // Single synchronous disposeEpoch + loadEpoch increment inside type === "dispose" ONLY.
      disposeEpoch += 1;
      loadEpoch += 1;
      await enqueueOp(async () => {
        await disposeLoaded();
        post({ type: "disposed" });
      });
    }
  } catch (err) {
    if (err?.cancelledByEpoch) return;
    post({
      type: "error",
      id: data.id ?? null,
      loadId: data.loadId ?? null,
      message: String(describeLoadError(err)?.message ?? err),
    });
  }
});
