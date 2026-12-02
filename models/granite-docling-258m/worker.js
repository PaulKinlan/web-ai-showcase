// IBM Granite-Docling 258M worker — full document-image -> structured DocTags conversion off the
// main thread via Transformers.js 4.3.0 (isolated local escape hatch).
//
// Model:   ibm-granite/granite-docling-258M (Apache-2.0)
// ONNX:    onnx-community/granite-docling-258M-ONNX (e8602580df77443fc3421cf3bae0601da601e5c6)
// Arch:    Idefics3ForConditionalGeneration (SigLIP2 512px patch-16 vision + Granite text decoder)
// Runtime: @huggingface/transformers@4.3.0 (local override: Idefics3 Granite-Docling ONNX requires v4+)
// Backend: WebGPU (q4f16, ~268.5 MB) when a real adapter exists, OR CPU WASM fallback
//          ({ embed_tokens: "q8", vision_encoder: "q8", decoder_model_merged: "q4" }, ~261.2 MB).
//          Unlike the earlier SmolDocling preview (WebGPU-only), Granite-Docling 258M runs cleanly
//          on BOTH WebGPU and CPU WASM!

const TRANSFORMERS_URL = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.0";
const MODEL_ID = "onnx-community/granite-docling-258M-ONNX";

let mod = null;
let processor = null;
let model = null;
let activeDevice = "wasm";
let activeDtypeLabel = "q8/q8/q4";

function post(msg) {
  self.postMessage(msg);
}

async function probeGPU() {
  if (typeof navigator === "undefined" || !("gpu" in navigator)) {
    return { ok: false, reason: "no-gpu" };
  }
  try {
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) return { ok: false, reason: "no-adapter" };
    return { ok: true, shaderF16: adapter.features?.has?.("shader-f16") ?? false };
  } catch (err) {
    return { ok: false, reason: "adapter-error", detail: String(err?.message ?? err) };
  }
}

async function ensureLoaded(preferredBackend = "auto") {
  if (model && processor) {
    post({ type: "ready", device: activeDevice, dtype: activeDtypeLabel });
    return;
  }
  mod = await import(TRANSFORMERS_URL);
  const { AutoProcessor, AutoModelForVision2Seq, env } = mod;
  env.allowLocalModels = false;

  const gpu = preferredBackend === "wasm" ? { ok: false } : await probeGPU();
  const useWebGPU = gpu.ok && preferredBackend !== "wasm";
  activeDevice = useWebGPU ? "webgpu" : "wasm";
  // Empirical 8-dtype sweep (2026-11-27): q4/q4f16/q8 decoder AND q8/fp16 vision_encoder all
  // hallucinate or loop on Granite-Docling 258M WASM. Keeping vision_encoder + decoder_model_merged
  // in fp32 with q8 embed_tokens (1094.6 MB, saving 173 MB vs full fp32) produces accurate DocTags,
  // <_JavaScript_> code blocks, exact emails, and <loc_*> boxes in ~6.3 s on CPU WASM.
  const dtype = {
    embed_tokens: "q8",
    vision_encoder: "fp32",
    decoder_model_merged: "fp32",
  };
  activeDtypeLabel = "fp32 vision/decoder · q8 embed";

  processor = await AutoProcessor.from_pretrained(MODEL_ID, {
    progress_callback: (p) => post({ type: "progress", p }),
  });

  model = await AutoModelForVision2Seq.from_pretrained(MODEL_ID, {
    dtype,
    device: activeDevice,
    progress_callback: (p) => post({ type: "progress", p }),
  });

  post({ type: "ready", device: activeDevice, dtype: activeDtypeLabel });
}

function cleanStreamChunk(tok) {
  return String(tok ?? "")
    .replace(/<\|end_of_text\|>/g, "")
    .replace(/<\|end_of_role\|>/g, "")
    .replace(/<\|start_of_role\|>/g, "")
    .replace(/<end_of_utterance>/g, "")
    .replace(/<eos>/g, "");
}

async function runConversion(id, imageURL, promptText, maxTokens = 384) {
  await ensureLoaded();
  const { TextStreamer, load_image } = mod;
  const image = await load_image(imageURL);

  const prompt = (promptText && String(promptText).trim()) || "Convert this page to docling.";
  const messages = [
    {
      role: "user",
      content: [{ type: "image" }, { type: "text", text: prompt }],
    },
  ];
  const template = processor.apply_chat_template(messages, { add_generation_prompt: true });
  post({ type: "prompt", id, template, prompt });

  // On WebGPU we allow full multi-tile image splitting; on CPU WASM single-tile (512x512) keeps
  // vision-encoder latency fast (~2-4s instead of ~40s+) while preserving crisp document OCR/DocTags.
  const inputs = await processor(template, [image], {
    do_image_splitting: activeDevice === "webgpu",
  });
  const promptTokens = inputs.input_ids?.dims?.at(-1) ?? null;
  const pixelValues = inputs.pixel_values?.dims ? Array.from(inputs.pixel_values.dims) : null;
  post({ type: "shape", id, promptTokens, pixelValues });

  const t0 = performance.now();
  let tokenCount = 0;
  let fullDocTags = "";

  const streamer = new TextStreamer(processor.tokenizer, {
    skip_prompt: true,
    skip_special_tokens: false,
    token_callback_function: (ids) => {
      tokenCount += ids.length;
    },
    callback_function: (chunk) => {
      const clean = cleanStreamChunk(chunk);
      if (clean) {
        fullDocTags += clean;
        post({
          type: "token",
          id,
          token: clean,
          tokens: tokenCount,
          t: Math.round(performance.now() - t0),
        });
      }
    },
  });

  await model.generate({
    ...inputs,
    max_new_tokens: Math.max(32, Math.min(1024, Number(maxTokens) || 384)),
    do_sample: false,
    streamer,
  });

  const ms = Math.round(performance.now() - t0);
  post({
    type: "done",
    id,
    docTags: fullDocTags,
    ms,
    tokens: tokenCount,
    promptTokens,
    device: activeDevice,
    dtype: activeDtypeLabel,
  });
}

async function disposeModel() {
  try {
    await model?.dispose?.();
  } catch { /* ignore */ }
  model = null;
  processor = null;
  post({ type: "disposed" });
}

self.addEventListener("message", async (e) => {
  const { type } = e.data || {};
  try {
    if (type === "probe") {
      post({ type: "probe-result", gpu: await probeGPU() });
    } else if (type === "load") {
      await ensureLoaded(e.data.backend || "auto");
    } else if (type === "run") {
      await runConversion(e.data.id, e.data.image, e.data.prompt, e.data.maxTokens);
    } else if (type === "dispose") {
      await disposeModel();
    }
  } catch (err) {
    post({ type: "error", id: e.data?.id, message: String(err?.message ?? err) });
  }
});

import "../../lib/cos-worker-bridge.mjs";
