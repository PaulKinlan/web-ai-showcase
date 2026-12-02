// LiquidAI LFM2.5-VL-450M Web Worker — off-main-thread vision-language inference.
//
// Upstream: LiquidAI/LFM2.5-VL-450M (license lfm1.0)
// ONNX:     onnx-community/LFM2.5-VL-450M-ONNX
// Arch:     Lfm2VlForConditionalGeneration (LFM2.5-350M hybrid conv+GQA + SigLIP2 NaFlex 86M)
// Runtime:  @huggingface/transformers@4.3.0 local worker escape hatch
// Backend:  WebGPU q4f16 (~319.2 MB) ONLY when shader-f16 is supported; otherwise CPU WASM
//           { embed_tokens: "fp32", vision_encoder: "q8", decoder_model_merged: "q4" } (~642.1 MB).
//           embed_tokens fp32 is required on WASM (q4/q8 triggers GatherBlockQuantized crash).

import { cleanGeneratedText, selectBackendConfig } from "./lfm25vl-core.mjs";

const TRANSFORMERS_URL = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.0";

let mod = null;
let processor = null;
let model = null;
let activeConfig = null;
let activeRequestedBackend = null;
let loadingPromise = null;
let loadingBackend = null;
let loadEpoch = 0;
let activeStopper = null;
let activeRunId = null;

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

async function probeGPU() {
  if (typeof navigator === "undefined" || !("gpu" in navigator)) {
    return { hasWebGPU: false, hasShaderF16: false, detail: "navigator.gpu unavailable" };
  }
  try {
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) {
      return { hasWebGPU: false, hasShaderF16: false, detail: "No WebGPU adapter returned" };
    }
    const hasShaderF16 = Boolean(adapter.features?.has?.("shader-f16"));
    return {
      hasWebGPU: true,
      hasShaderF16,
      detail: hasShaderF16 ? "WebGPU adapter with shader-f16" : "WebGPU adapter lacks shader-f16",
    };
  } catch (err) {
    return {
      hasWebGPU: false,
      hasShaderF16: false,
      detail: String(err?.message || err),
    };
  }
}

async function disposeLoaded() {
  loadEpoch += 1;
  loadingPromise = null;
  loadingBackend = null;
  if (activeStopper) {
    try {
      activeStopper.interrupt();
    } catch { /* ignore */ }
    activeStopper = null;
  }
  const prevModel = model;
  model = null;
  processor = null;
  activeConfig = null;
  activeRequestedBackend = null;
  try {
    await prevModel?.dispose?.();
  } catch { /* ignore */ }
}

async function ensureLoaded(preferredBackend = "auto", { emitReady = true } = {}) {
  const reqBackend = String(preferredBackend || "auto").toLowerCase();

  // Coalesce concurrent loads for the same requested backend.
  if (loadingPromise && loadingBackend === reqBackend) {
    const res = await loadingPromise;
    if (emitReady && model && processor && activeConfig) {
      post({ type: "ready", ...activeConfig, gpu: res.gpu });
    }
    return activeConfig;
  }

  const gpu = await probeGPU();
  const target = selectBackendConfig({
    preferredBackend: reqBackend,
    hasWebGPU: gpu.hasWebGPU,
    hasShaderF16: gpu.hasShaderF16,
  });

  // Reuse an already-loaded model when the requested backend matches (including "auto" after
  // a WebGPU -> WASM fallback, so subsequent "auto" loads never re-attempt a failing WebGPU init).
  const canReuse = Boolean(
    model &&
      processor &&
      activeConfig &&
      (activeConfig.device === target.device ||
        (reqBackend === "auto" && activeRequestedBackend === "auto")),
  );
  if (canReuse) {
    if (emitReady) post({ type: "ready", ...activeConfig, gpu });
    return activeConfig;
  }

  if (model || processor || loadingPromise) {
    await disposeLoaded();
  }

  const myEpoch = ++loadEpoch;
  loadingBackend = reqBackend;

  const task = (async () => {
    if (!mod) {
      mod = await import(TRANSFORMERS_URL);
    }
    if (myEpoch !== loadEpoch) {
      throw new Error("Model load cancelled by dispose");
    }
    const { AutoProcessor, AutoModelForImageTextToText, env } = mod;
    env.allowLocalModels = false;

    const loadedProcessor = await AutoProcessor.from_pretrained("onnx-community/LFM2.5-VL-450M-ONNX", {
      progress_callback: postProgress,
    });
    if (myEpoch !== loadEpoch) {
      throw new Error("Model load cancelled by dispose");
    }

    let chosen = target;
    let loadedModel;
    try {
      loadedModel = await AutoModelForImageTextToText.from_pretrained("onnx-community/LFM2.5-VL-450M-ONNX", {
        device: chosen.device,
        dtype: chosen.dtype,
        progress_callback: postProgress,
      });
    } catch (err) {
      if (myEpoch !== loadEpoch) {
        throw new Error("Model load cancelled by dispose");
      }
      if (chosen.device === "webgpu") {
        // Honest degradation to CPU WASM with fp32 embed_tokens when WebGPU init fails.
        post({
          type: "progress",
          p: { status: "initiate", file: "WebGPU init failed — switching to CPU WASM…" },
        });
        chosen = {
          ...selectBackendConfig({ preferredBackend: "wasm" }),
          reason: `webgpu-load-failed: ${String(err?.message || err).slice(0, 120)}`,
        };
        loadedModel = await AutoModelForImageTextToText.from_pretrained("onnx-community/LFM2.5-VL-450M-ONNX", {
          device: chosen.device,
          dtype: chosen.dtype,
          progress_callback: postProgress,
        });
      } else {
        throw err;
      }
    }

    if (myEpoch !== loadEpoch) {
      try {
        await loadedModel?.dispose?.();
      } catch { /* ignore */ }
      throw new Error("Model load cancelled by dispose");
    }

    processor = loadedProcessor;
    model = loadedModel;
    activeConfig = chosen;
    activeRequestedBackend = reqBackend;
    return { config: chosen, gpu };
  })();

  loadingPromise = task;
  try {
    const res = await task;
    if (emitReady && myEpoch === loadEpoch) {
      post({ type: "ready", ...res.config, gpu: res.gpu });
    }
    return res.config;
  } finally {
    if (loadingPromise === task) {
      loadingPromise = null;
      loadingBackend = null;
    }
  }
}

async function runInference({
  id,
  image,
  messages,
  maxNewTokens = 128,
  temperature = 0,
  repetitionPenalty = 1.05,
  doImageSplitting = null,
}) {
  if (!model || !processor || !activeConfig) {
    await ensureLoaded("auto", { emitReady: false });
  }
  const { TextStreamer, load_image, RawImage, InterruptableStoppingCriteria } = mod;

  const stopper = typeof InterruptableStoppingCriteria === "function"
    ? new InterruptableStoppingCriteria()
    : null;
  activeStopper = stopper;
  activeRunId = id;

  try {
    const useSplitting = doImageSplitting == null
      ? activeConfig.doImageSplittingDefault
      : Boolean(doImageSplitting);
    if (processor.image_processor && "do_image_splitting" in processor.image_processor) {
      processor.image_processor.do_image_splitting = useSplitting;
    }

    const template = processor.apply_chat_template(messages, { add_generation_prompt: true });
    post({ type: "prompt", id, template });

    const img = typeof load_image === "function"
      ? await load_image(image)
      : await RawImage.fromURL(image);

    if (stopper?.interrupted) {
      post({
        type: "done",
        id,
        text: "",
        ms: 0,
        ttftMs: 0,
        tokens: 0,
        promptTokens: null,
        pixelShape: null,
        tokenTimestamps: [],
        cancelled: true,
        device: activeConfig.device,
        dtypeLabel: activeConfig.dtypeLabel,
      });
      return;
    }

    const inputs = await processor(img, template, { add_special_tokens: false });
    const promptTokens = inputs.input_ids?.dims?.at(-1) ?? null;
    const pixelShape = inputs.pixel_values?.dims ? Array.from(inputs.pixel_values.dims) : null;
    const spatialShapes = inputs.spatial_shapes?.dims ? Array.from(inputs.spatial_shapes.dims) : null;
    post({
      type: "shape",
      id,
      promptTokens,
      pixelShape,
      spatialShapes,
      doImageSplitting: useSplitting,
    });

    if (stopper?.interrupted) {
      post({
        type: "done",
        id,
        text: "",
        ms: 0,
        ttftMs: 0,
        tokens: 0,
        promptTokens,
        pixelShape,
        tokenTimestamps: [],
        cancelled: true,
        device: activeConfig.device,
        dtypeLabel: activeConfig.dtypeLabel,
      });
      return;
    }

    const t0 = performance.now();
    let ttftMs = null;
    let tokenCount = 0;
    let streamedText = "";
    const tokenTimestamps = [];

    const streamer = new TextStreamer(processor.tokenizer, {
      skip_prompt: true,
      skip_special_tokens: true,
      token_callback_function: (ids) => {
        const now = Math.round(performance.now() - t0);
        const n = Array.isArray(ids) ? ids.length : 1;
        for (let i = 0; i < n; i++) tokenTimestamps.push(now);
        tokenCount += n;
        if (ttftMs === null) ttftMs = now;
      },
      callback_function: (chunk) => {
        if (!chunk) return;
        streamedText += chunk;
        post({
          type: "token",
          id,
          chunk,
          tokens: tokenCount,
          t: Math.round(performance.now() - t0),
          ttftMs,
        });
      },
    });

    const clampedMax = Math.max(16, Math.min(512, Number(maxNewTokens) || 128));
    const temp = Math.max(0, Math.min(1.2, Number(temperature) || 0));
    const genArgs = {
      ...inputs,
      max_new_tokens: clampedMax,
      do_sample: temp > 0,
      repetition_penalty: Math.max(1.0, Math.min(1.5, Number(repetitionPenalty) || 1.05)),
      streamer,
    };
    if (temp > 0) {
      genArgs.temperature = temp;
      genArgs.top_p = 0.9;
    }
    if (stopper) {
      genArgs.stopping_criteria = [stopper];
    }

    const outputs = await model.generate(genArgs);

    let decodedText = streamedText;
    try {
      if (outputs && promptTokens != null && typeof processor.batch_decode === "function") {
        const sliced = outputs.slice(null, [promptTokens, null]);
        const decoded = processor.batch_decode(sliced, { skip_special_tokens: true });
        if (Array.isArray(decoded) && decoded[0]) decodedText = decoded[0];
      }
    } catch { /* keep streamed accumulator */ }

    const ms = Math.round(performance.now() - t0);
    const text = cleanGeneratedText(decodedText || streamedText);
    post({
      type: "done",
      id,
      text,
      ms,
      ttftMs: ttftMs ?? ms,
      tokens: tokenCount,
      promptTokens,
      pixelShape,
      tokenTimestamps,
      cancelled: Boolean(stopper?.interrupted),
      device: activeConfig.device,
      dtypeLabel: activeConfig.dtypeLabel,
    });
  } finally {
    if (activeRunId === id) {
      activeStopper = null;
      activeRunId = null;
    }
  }
}

self.addEventListener("message", async (e) => {
  const data = e.data || {};
  const { type } = data;
  try {
    if (type === "probe") {
      const gpu = await probeGPU();
      const recommended = selectBackendConfig({
        preferredBackend: "auto",
        hasWebGPU: gpu.hasWebGPU,
        hasShaderF16: gpu.hasShaderF16,
      });
      post({ type: "probe-result", gpu, recommended });
    } else if (type === "load") {
      await ensureLoaded(data.backend || "auto", { emitReady: true });
    } else if (type === "run") {
      await runInference(data);
    } else if (type === "cancel") {
      if (activeStopper) {
        try {
          activeStopper.interrupt();
        } catch { /* ignore */ }
      }
    } else if (type === "dispose") {
      await disposeLoaded();
      post({ type: "disposed" });
    }
  } catch (err) {
    post({ type: "error", id: data.id ?? null, message: String(err?.message || err) });
  }
});

import "../../lib/cos-worker-bridge.mjs";
