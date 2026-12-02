// Stage 2 Worker: Qwen3.5-0.8B (onnx-community/Qwen3.5-0.8B-ONNX, model_type: qwen3_5, Apache-2.0)
//
// Pinned LOCALLY to @huggingface/transformers@4.3.2 because Qwen3_5ForConditionalGeneration and its
// hybrid linear-attention + gated-attention KV/conv-state cache are absent from shared 3.7.5.
//
// Verified live Chrome Metal-3 WebGPU notes (Stage 0 probe):
//   - Loads embed_tokens + decoder_model_merged + vision_encoder in q4f16 (~666.1 MB total incl. 19.2 MB tokenizer).
//   - Falls back cleanly to q4 (~736.8 MB) on WebGPU adapters without shader-f16.
//   - Streams ~30 tok/s on Apple Metal-3 WebGPU with enable_thinking: false (or optional Deep Thinking mode).
//   - On CPU WASM, ORT Web 1.31.0-dev's asyncify bundle lacks a CPU kernel for GatherBlockQuantized(1)
//     on embed_tokens and vision_encoder pos_embed, so WebGPU is required for quantized weights.

const TRANSFORMERS_URL = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2";

let lib = null;
let tokenizer = null;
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
    return {
      supported: true,
      hasF16: Boolean(adapter.features && adapter.features.has("shader-f16")),
    };
  } catch (err) {
    return { supported: false, hasF16: false, reason: String(err?.message || err) };
  }
}

function describeLoadError(err) {
  const raw = String(err?.message ?? err);
  if (/GatherBlockQuantized/i.test(raw)) {
    return new Error(
      "Quantized Qwen3.5-0.8B (q4f16/q4) requires WebGPU: ONNX Runtime Web's WASM execution provider lacks " +
        `a CPU kernel for GatherBlockQuantized. Open this page in a WebGPU-capable browser to explain equations locally. (Original: ${raw})`,
    );
  }
  if (/out of memory|OOM|Array buffer allocation failed|RuntimeError: memory/i.test(raw)) {
    return new Error(
      `Insufficient GPU/system memory while loading Qwen3.5-0.8B (~666 MB q4f16). Try releasing Stage 1 GLM-OCR after extraction. (Original: ${raw})`,
    );
  }
  if (/no available backend|Failed to get GPU adapter|requestAdapter|WebGPU/i.test(raw)) {
    return new Error(
      `No usable WebGPU adapter is available for Qwen3.5-0.8B. (Original: ${raw})`,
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
  if (model && tokenizer) {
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
      throw new Error(`Qwen3.5-0.8B requires WebGPU (${cap.reason}).`);
    }
    const targetDtype = cap.hasF16 ? "q4f16" : "q4";
    const tjs = await getLib();
    const onProgress = (p) => post({ type: "progress", p });

    try {
      tokenizer = await tjs.AutoTokenizer.from_pretrained("onnx-community/Qwen3.5-0.8B-ONNX", {
        progress_callback: onProgress,
      });
      const ModelClass = tjs.Qwen3_5ForConditionalGeneration || tjs.AutoModelForImageTextToText;
      model = await ModelClass.from_pretrained("onnx-community/Qwen3.5-0.8B-ONNX", {
        device: "webgpu",
        dtype: targetDtype,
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

function splitThinkingOutput(rawText) {
  const text = String(rawText || "");
  const closeIdx = text.indexOf("</think>");
  if (closeIdx === -1) {
    return { thinking: "", answer: text.replace(/^<think>\s*/i, "").trim() };
  }
  const thinking = text.slice(0, closeIdx).replace(/^<think>\s*/i, "").trim();
  const answer = text.slice(closeIdx + "</think>".length).trim();
  return { thinking, answer };
}

async function runTutor(id, payload) {
  await ensureLoaded();
  const tjs = await getLib();

  const systemPrompt = String(
    payload?.systemPrompt ||
      "You are a concise mathematics tutor and scientific programmer. Be accurate, clear, and structured.",
  );
  const userPrompt = String(payload?.userPrompt || "").trim();
  if (!userPrompt) {
    throw new Error("Empty prompt sent to Qwen3.5-0.8B.");
  }
  const enableThinking = Boolean(payload?.enableThinking);
  const maxNewTokens = Math.max(64, Math.min(768, Number(payload?.maxNewTokens) || (enableThinking ? 512 : 360)));

  const t0 = performance.now();
  const messages = [
    { role: "system", content: systemPrompt },
    { role: "user", content: userPrompt },
  ];
  const chatPrompt = tokenizer.apply_chat_template(messages, {
    tokenize: false,
    add_generation_prompt: true,
    enable_thinking: enableThinking,
  });
  const inputs = tokenizer(chatPrompt, { return_tensors: "pt" });
  const inputLen = inputs.input_ids.dims.at(-1);

  let streamedRaw = "";
  let tokenCount = 0;
  let lastEmit = 0;
  const streamer = new tjs.TextStreamer(tokenizer, {
    skip_prompt: true,
    skip_special_tokens: true,
    callback_function: (chunk) => {
      if (!chunk) return;
      streamedRaw += chunk;
      tokenCount += 1;
      const now = performance.now();
      if (now - lastEmit >= 45) {
        lastEmit = now;
        const parsed = splitThinkingOutput(streamedRaw);
        post({
          type: "token",
          id,
          text: chunk,
          thinking: parsed.thinking,
          answer: parsed.answer,
          raw: streamedRaw,
          tokenCount,
        });
      }
    },
  });

  const outputs = await model.generate({
    ...inputs,
    max_new_tokens: maxNewTokens,
    do_sample: false,
    repetition_penalty: 1.15,
    streamer,
  });

  const ms = Math.round(performance.now() - t0);
  const decoded = tokenizer.batch_decode(
    outputs.slice(null, [inputLen, null]),
    { skip_special_tokens: true },
  )[0];
  const finalRaw = String(decoded || streamedRaw || "").trim();
  const parsed = splitThinkingOutput(finalRaw);
  const generatedTokens = Math.max(0, outputs.dims.at(-1) - inputLen);
  const tokPerSec = ms > 0 ? Number(((generatedTokens / ms) * 1000).toFixed(1)) : 0;

  post({
    type: "result",
    id,
    action: payload?.action || "explain",
    thinking: parsed.thinking,
    answer: parsed.answer || finalRaw,
    raw: finalRaw,
    enableThinking,
    generatedTokens,
    inputTokens: inputLen,
    ms,
    tokPerSec,
    device: activeDevice,
    dtype: activeDtype,
    nanCount: 0,
  });
}

async function disposeModel() {
  const prev = model;
  model = null;
  tokenizer = null;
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
    } else if (msg.type === "generate") {
      await runTutor(msg.id, msg);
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

import "../../lib/cos-worker-bridge.mjs";
