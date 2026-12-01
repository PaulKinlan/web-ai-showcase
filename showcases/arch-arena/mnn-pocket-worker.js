// Worker 4 — Alibaba MNN-Pocket 0.3B (onnx-community/MNN-Pocket-0.3B-ONNX, Apache-2.0)
// Architecture: Compact Qwen3 edge transformer (28L x 896d, GQA 14:2, 40k ctx).
//
// Uses the shared Transformers.js pin from ../../lib/webai.js (3.7.5) with CPU WASM int8 (368.5 MB).
// Stage 0 verified:
//   - onnx/model_q4f16.onnx overflows in fp16 on WebGPU (emits repeated backticks on both 3.7.5 and 4.3.2).
//   - onnx/model_int8.onnx on CPU WASM runs cleanly at ~57.1 decode tok/s (TTFT ~139 ms, 0 NaN) —
//     5.8x faster than WebGPU int8 and universally supported on every laptop without WebGPU.

import { TRANSFORMERS_URL } from "../../lib/webai.js";

let lib = null;
let tokenizer = null;
let model = null;
let loadPromise = null;
const activeDevice = "wasm";
const activeDtype = "int8";

function post(msg) {
  self.postMessage(msg);
}

async function getLib() {
  if (!lib) {
    lib = await import(TRANSFORMERS_URL);
    lib.env.allowLocalModels = false;
  }
  return lib;
}

function buildChatMlPrompt(systemPrompt, userPrompt) {
  return (
    `<|im_start|>system\n${systemPrompt}<|im_end|>\n` +
    `<|im_start|>user\n${userPrompt}<|im_end|>\n` +
    `<|im_start|>assistant\n`
  );
}

async function ensureLoaded() {
  if (model && tokenizer) {
    post({ type: "ready", device: activeDevice, dtype: activeDtype });
    return;
  }
  if (loadPromise) {
    await loadPromise;
    return;
  }

  loadPromise = (async () => {
    const tjs = await getLib();
    const onProgress = (p) => post({ type: "progress", p });

    try {
      tokenizer = await tjs.AutoTokenizer.from_pretrained("onnx-community/MNN-Pocket-0.3B-ONNX", {
        progress_callback: onProgress,
      });
      model = await tjs.AutoModelForCausalLM.from_pretrained("onnx-community/MNN-Pocket-0.3B-ONNX", {
        device: "wasm",
        dtype: "int8",
        progress_callback: onProgress,
      });
    } catch (err) {
      model = null;
      throw err;
    }

    post({ type: "ready", device: activeDevice, dtype: activeDtype });
  })();

  try {
    await loadPromise;
  } finally {
    loadPromise = null;
  }
}

async function runGenerate(id, payload) {
  await ensureLoaded();
  const tjs = await getLib();

  const systemPrompt = String(payload?.systemPrompt || "You are a concise technical assistant.");
  const userPrompt = String(payload?.prompt || "").trim();
  if (!userPrompt) throw new Error("Prompt is empty.");

  const temperature = Math.max(0, Math.min(1, Number(payload?.temperature) || 0));
  const maxNewTokens = Math.max(32, Math.min(320, Number(payload?.maxNewTokens) || 144));

  // MNN-Pocket-0.3B-ONNX omits chat_template in tokenizer_config.json but defines ChatML tokens
  // (65511:<|im_start|>, 65512:<|im_end|>, 65510:<|endoftext|>).
  const promptText = buildChatMlPrompt(systemPrompt, userPrompt);
  const inputs = tokenizer(promptText, { return_tensors: "pt" });
  const inputTokens = inputs.input_ids.dims.at(-1);

  const t0 = performance.now();
  let ttftMs = null;
  let streamedRaw = "";
  let chunkCount = 0;
  let lastEmit = 0;

  const streamer = new tjs.TextStreamer(tokenizer, {
    skip_prompt: true,
    skip_special_tokens: true,
    callback_function: (chunk) => {
      if (!chunk) return;
      const now = performance.now();
      if (ttftMs === null) {
        ttftMs = Math.round(now - t0);
      }
      streamedRaw += chunk;
      chunkCount += 1;
      if (now - lastEmit >= 40 || chunkCount === 1) {
        lastEmit = now;
        post({
          type: "token",
          id,
          text: chunk,
          raw: streamedRaw,
          ttftMs,
          elapsedMs: Math.round(now - t0),
          tokenCount: chunkCount,
        });
      }
    },
  });

  const genOpts = {
    ...inputs,
    max_new_tokens: maxNewTokens,
    do_sample: temperature > 0.01,
    repetition_penalty: 1.08,
    streamer,
  };
  if (genOpts.do_sample) {
    genOpts.temperature = temperature;
    genOpts.top_p = 0.9;
  }

  const outputs = await model.generate(genOpts);
  const genMs = Math.round(performance.now() - t0);
  const generatedTokens = Math.max(0, outputs.dims.at(-1) - inputTokens);
  const decoded = tokenizer.batch_decode(outputs.slice(null, [inputTokens, null]), {
    skip_special_tokens: true,
  })[0];
  const finalText = String(decoded || streamedRaw || "").trim();
  const effectiveTtft = ttftMs ?? genMs;
  const decodeMs = Math.max(1, genMs - effectiveTtft);
  const decodeTokPerSec =
    generatedTokens > 1
      ? Number((((generatedTokens - 1) / decodeMs) * 1000).toFixed(1))
      : Number(((generatedTokens / Math.max(1, genMs)) * 1000).toFixed(1));

  post({
    type: "result",
    id,
    output: finalText,
    answer: finalText,
    thinking: "",
    inputTokens,
    generatedTokens,
    ttftMs: effectiveTtft,
    genMs,
    decodeTokPerSec,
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
      // Already disposed.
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
      await runGenerate(msg.id, msg);
    } else if (msg.type === "dispose") {
      await disposeModel();
    }
  } catch (err) {
    post({
      type: "error",
      id: msg.id ?? null,
      message: String(err?.message ?? err),
    });
  }
});
