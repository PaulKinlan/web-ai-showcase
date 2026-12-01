// Stage 2 Worker: LightOnOCR-2-1B (onnx-community/LightOnOCR-2-1B-ONNX, model_type: lighton_ocr, Apache-2.0)
//
// Pinned LOCALLY to @huggingface/transformers@4.3.2 because LightOnOcrForConditionalGeneration and
// PixtralProcessor for model_type "lighton_ocr" are absent from the shared 3.7.5 pin (lib/webai.js untouched).
//
// Architecture: Pixtral ViT (1540px longest edge, patch_size 14, spatial_merge_size 2) + Qwen3-0.6B decoder
// (28 layers, vocab 151,936). Runs strictly off the main thread on WebGPU with live TextStreamer token output:
//   - Mixed q4/q4f16 (~713.2 MB total incl. 9.1 MB tokenizer): vision_encoder uses q4 (fp32 activations)
//     to avoid Apple Metal-3 fp16 overflow in Pixtral ViT attention (measured 10,240 NaNs in vision_encoder_q4f16),
//     while embed_tokens and decoder_model_merged stay in fast q4f16 (0 NaN, ~51.9 tok/s).
//   - Pure q4 (~764.5 MB total) on WebGPU adapters without shader-f16.
//   - PixtralProcessor._call(images, text) expects the RawImage first, then the chat template string.
//   - On CPU-only browsers without WebGPU, fails closed with an honest WebGPU gate so the UI routes
//     the deskewed page to the 21.5 MB PP-OCRv5 Mobile CPU WASM fallback instead.

const TRANSFORMERS_URL = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2";

let lib = null;
let processor = null;
let model = null;
let activeDevice = "webgpu";
let activeDtype = "vision:q4+llm:q4f16";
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
      "Quantized LightOnOCR-2-1B (q4f16/q4) requires WebGPU: ONNX Runtime Web's CPU WASM provider lacks " +
        `a kernel for GatherBlockQuantized. Use a WebGPU browser or run PP-LCNet + PP-OCRv5 Mobile (CPU WASM). (Original: ${raw})`,
    );
  }
  if (/out of memory|OOM|Array buffer allocation failed|RuntimeError: memory/i.test(raw)) {
    return new Error(
      `Insufficient GPU/system memory while initialising LightOnOCR-2-1B (~686.4 MB q4f16). Close heavy tabs or use the 21.5 MB PP-OCRv5 CPU fallback. (Original: ${raw})`,
    );
  }
  if (/no available backend|Failed to get GPU adapter|requestAdapter|WebGPU/i.test(raw)) {
    return new Error(
      `No usable WebGPU adapter is available for LightOnOCR-2-1B. Use PP-LCNet Auto-Deskew + PP-OCRv5 Mobile (21.5 MB CPU WASM) instead. (Original: ${raw})`,
    );
  }
  return err instanceof Error ? err : new Error(raw);
}

async function getLib() {
  if (!lib) {
    lib = await import(TRANSFORMERS_URL);
    lib.env.allowLocalModels = false;
    if (lib.env?.backends?.onnx) {
      lib.env.backends.onnx.logLevel = "error";
    }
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
        `LightOnOCR-2-1B requires WebGPU (${cap.reason}). Switch to PP-LCNet Auto-Deskew + PP-OCRv5 Mobile (21.5 MB CPU WASM).`,
      );
    }
    const targetDtype = cap.hasF16
      ? { vision_encoder: "q4", embed_tokens: "q4f16", decoder_model_merged: "q4f16" }
      : "q4";
    const dtypeLabel = cap.hasF16 ? "vision:q4+llm:q4f16" : "q4";
    const tjs = await getLib();
    const onProgress = (p) => post({ type: "progress", p });

    try {
      processor = await tjs.AutoProcessor.from_pretrained("onnx-community/LightOnOCR-2-1B-ONNX", {
        progress_callback: onProgress,
      });
      const ModelClass = tjs.LightOnOcrForConditionalGeneration || tjs.AutoModelForImageTextToText;
      model = await ModelClass.from_pretrained("onnx-community/LightOnOCR-2-1B-ONNX", {
        device: "webgpu",
        dtype: targetDtype,
        session_options: { logSeverityLevel: 3 },
        progress_callback: onProgress,
      });
      activeDevice = "webgpu";
      activeDtype = dtypeLabel;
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
  const maxNewTokens = Math.max(96, Math.min(1024, Number(payload?.maxNewTokens) || 512));

  const t0 = performance.now();
  let image;
  if (typeof payload?.dataUrl === "string" && payload.dataUrl.startsWith("data:image/")) {
    image = await tjs.RawImage.fromURL(payload.dataUrl);
  } else if (payload?.rgba && payload?.width && payload?.height) {
    const u8 = new Uint8ClampedArray(payload.rgba);
    image = new tjs.RawImage(u8, payload.width, payload.height, 4);
  } else {
    throw new Error("Missing image payload for LightOnOCR-2-1B inference.");
  }

  const messages = [
    {
      role: "user",
      content: [{ type: "image" }],
    },
  ];
  const chatPrompt = processor.apply_chat_template(messages, { add_generation_prompt: true });
  // PixtralProcessor._call(images, text) expects the RawImage first, then the chat prompt.
  const inputs = await processor(image, chatPrompt);
  const inputLen = inputs.input_ids.dims.at(-1);

  let streamedText = "";
  let tokenCount = 0;
  let ttftMs = null;
  let lastEmit = 0;
  const streamer = new tjs.TextStreamer(processor.tokenizer, {
    skip_prompt: true,
    skip_special_tokens: true,
    callback_function: (chunk) => {
      if (!chunk) return;
      if (ttftMs === null) {
        ttftMs = Math.round(performance.now() - t0);
      }
      streamedText += chunk;
      tokenCount += 1;
      const now = performance.now();
      if (now - lastEmit >= 45) {
        lastEmit = now;
        post({ type: "token", id, text: chunk, accumulated: streamedText, tokenCount, ttftMs });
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
  const decoded = processor.batch_decode(outputs.slice(null, [inputLen, null]), {
    skip_special_tokens: true,
  })[0];
  const generatedTokens = Math.max(0, outputs.dims.at(-1) - inputLen);
  const tokPerSec = ms > 0 ? Number(((generatedTokens / ms) * 1000).toFixed(1)) : 0;

  post({
    type: "result",
    id,
    text: String(decoded || streamedText || "").trim(),
    generatedTokens,
    inputTokens: inputLen,
    ttftMs: ttftMs ?? ms,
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
