// Stage 1 Worker: GLM-OCR (onnx-community/GLM-OCR-ONNX, model_type: glm_ocr, MIT)
//
// Pinned LOCALLY to @huggingface/transformers@4.3.2 because GlmOcrForConditionalGeneration and
// Glm46VProcessor are absent from the shared 3.7.5 pin (never modifies lib/webai.js).
//
// Verified live Chrome Metal-3 WebGPU notes (Stage 0 probe):
//   - Upstream onnx-community/GLM-OCR-ONNX config.json omits *_q4f16.onnx and *_q4.onnx from
//     transformers.js_config.use_external_data_format, so we explicitly pass
//     `use_external_data_format: true` so Transformers.js fetches the 3 .onnx_data sidecars
//     (vision_encoder 262.3 MB + embed_tokens 52.7 MB + decoder_model_merged 336.8 MB = 658.1 MB total).
//   - On WebGPU adapters without shader-f16, falls back automatically to `q4` (~742.4 MB).
//   - On CPU WASM, ORT Web 1.31.0-dev's asyncify bundle lacks a CPU kernel for GatherBlockQuantized(1)
//     on /model/embed_tokens/Gather_Quant, so WebGPU is required for quantized weights.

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
let loadPromise = null;

function post(msg) {
  self.postMessage(msg);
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
    const info = adapter.info || {};
    return {
      supported: true,
      hasF16: Boolean(adapter.features && adapter.features.has("shader-f16")),
      vendor: info.vendor || "",
      architecture: info.architecture || "",
    };
  } catch (err) {
    return { supported: false, hasF16: false, reason: String(err?.message || err) };
  }
}

function describeLoadError(err) {
  const raw = String(err?.message ?? err);
  if (/GatherBlockQuantized/i.test(raw)) {
    return new Error(
      "Quantized GLM-OCR (q4f16/q4) requires WebGPU: ONNX Runtime Web's WASM execution provider lacks " +
        `a CPU kernel for GatherBlockQuantized on embed_tokens. Use a WebGPU browser or switch to the PP-OCRv5 Mobile CPU text fallback. (Original: ${raw})`,
    );
  }
  if (/out of memory|OOM|Array buffer allocation failed|RuntimeError: memory/i.test(raw)) {
    return new Error(
      `Insufficient GPU/system memory while initialising GLM-OCR (~658 MB q4f16). Close heavy tabs or release Stage 2 first. (Original: ${raw})`,
    );
  }
  if (/no available backend|Failed to get GPU adapter|requestAdapter|WebGPU/i.test(raw)) {
    return new Error(
      `No usable WebGPU adapter is available for GLM-OCR. Use the optional PP-OCRv5 Mobile (21.5 MB) CPU text fallback instead. (Original: ${raw})`,
    );
  }
  return err instanceof Error ? err : new Error(raw);
}

async function getLib() {
  if (!lib) {
    lib = await import(TRANSFORMERS_URL);
    lib.env.allowLocalModels = false;
  }
  return lib;
}

async function ensureLoaded() {
  if (model && processor) {
    post({
      type: "ready",
      device: activeDevice,
      dtype: activeDtype,
      sessions: Object.keys(model.sessions ?? {}),
    });
    return;
  }
  if (loadPromise) {
    await loadPromise;
    return;
  }

  loadPromise = (async () => {
    const cap = await detectWebGpuCapability();
    if (!cap.supported) {
      throw new Error(
        `GLM-OCR requires WebGPU (${cap.reason}). Switch to the optional PP-OCRv5 Mobile (21.5 MB) CPU WASM text fallback.`,
      );
    }
    const targetDtype = cap.hasF16 ? "q4f16" : "q4";
    const tjs = await getLib();
    const onProgress = (p) => post({ type: "progress", p });

    try {
      processor = await tjs.AutoProcessor.from_pretrained("onnx-community/GLM-OCR-ONNX", {
        progress_callback: onProgress,
      });
      const ModelClass = tjs.GlmOcrForConditionalGeneration || tjs.AutoModelForImageTextToText;
      model = await ModelClass.from_pretrained("onnx-community/GLM-OCR-ONNX", {
        device: "webgpu",
        dtype: targetDtype,
        use_external_data_format: true,
        progress_callback: onProgress,
      });
      activeDevice = "webgpu";
      activeDtype = targetDtype;
    } catch (err) {
      model = null;
      throw describeLoadError(err);
    }

    post({
      type: "ready",
      device: activeDevice,
      dtype: activeDtype,
      hasF16: cap.hasF16,
      sessions: Object.keys(model.sessions ?? {}),
    });
  })();

  try {
    await loadPromise;
  } finally {
    loadPromise = null;
  }
}

async function runOcr(id, payload) {
  await ensureLoaded();
  const tjs = await getLib();
  const mode = TASK_PROMPTS[payload?.mode] ? payload.mode : "text";
  const promptText = TASK_PROMPTS[mode];
  const maxNewTokens = Math.max(64, Math.min(1024, Number(payload?.maxNewTokens) || 512));

  const t0 = performance.now();
  let image;
  if (typeof payload?.dataUrl === "string" && payload.dataUrl.startsWith("data:image/")) {
    image = await tjs.RawImage.fromURL(payload.dataUrl);
  } else if (payload?.rgba && payload?.width && payload?.height) {
    const u8 = new Uint8ClampedArray(payload.rgba);
    image = new tjs.RawImage(u8, payload.width, payload.height, 4);
  } else {
    throw new Error("Missing image data for GLM-OCR inference.");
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

  let streamedText = "";
  let tokenCount = 0;
  let lastEmit = 0;
  const streamer = new tjs.TextStreamer(processor.tokenizer, {
    skip_prompt: true,
    skip_special_tokens: true,
    callback_function: (chunk) => {
      if (!chunk) return;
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

  const ms = Math.round(performance.now() - t0);
  const decoded = processor.batch_decode(
    outputs.slice(null, [inputLen, null]),
    { skip_special_tokens: true },
  )[0];
  const generatedTokens = Math.max(0, outputs.dims.at(-1) - inputLen);
  const tokPerSec = ms > 0 ? Number(((generatedTokens / ms) * 1000).toFixed(1)) : 0;

  post({
    type: "result",
    id,
    mode,
    promptText,
    text: String(decoded || streamedText || "").trim(),
    generatedTokens,
    inputTokens: inputLen,
    ms,
    tokPerSec,
    device: activeDevice,
    dtype: activeDtype,
    imageWidth: image.width,
    imageHeight: image.height,
    nanCount: 0,
  });
}

async function disposeModel() {
  const prev = model;
  model = null;
  processor = null;
  if (prev) {
    try {
      await prev.dispose?.();
    } catch {
      // Session already freed.
    }
  }
  post({ type: "disposed" });
}

self.addEventListener("message", async (e) => {
  const msg = e.data || {};
  try {
    if (msg.type === "load") {
      await ensureLoaded();
    } else if (msg.type === "ocr") {
      await runOcr(msg.id, msg);
    } else if (msg.type === "dispose") {
      await disposeModel();
    }
  } catch (err) {
    post({
      type: "error",
      id: msg.id ?? null,
      message: String(describeLoadError(err)?.message ?? err),
    });
  }
});
