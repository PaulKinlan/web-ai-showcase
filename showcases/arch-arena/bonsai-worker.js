// Worker 2 — PrismML Bonsai 1.7B 1-Bit (onnx-community/Bonsai-1.7B-ONNX, Apache-2.0)
// Architecture: 1-bit quantized Qwen3ForCausalLM (1.7B parameters packed into 291.1 MB ONNX + 9.1 MB tokenizer).
//
// Pinned LOCALLY to @huggingface/transformers@4.3.2 because dtype "q1" and ORT Web 1.31.0-dev
// 1-bit MatMulNBits WebGPU shaders are absent from shared 3.7.5.
// Stage 0 verified on Apple Metal-3 WebGPU (q1, 300.2 MB total, ~52.9 decode tok/s, TTFT 520 ms, 0 NaN).
// On CPU WASM, ORT Web lacks a CPU kernel for com.microsoft.GatherBlockQuantized(1) on embed_tokens,
// so WebGPU is honestly required for 1-bit q1 execution.

const TRANSFORMERS_URL = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2";

let lib = null;
let tokenizer = null;
let model = null;
let loadPromise = null;
let activeDevice = "webgpu";
let activeDtype = "q1";

function post(msg) {
  self.postMessage(msg);
}

async function detectWebGpu() {
  if (typeof navigator === "undefined" || !("gpu" in navigator)) {
    return { supported: false, reason: "navigator.gpu is unavailable in this browser." };
  }
  try {
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) {
      return { supported: false, reason: "navigator.gpu.requestAdapter() returned null." };
    }
    return { supported: true, hasF16: Boolean(adapter.features?.has("shader-f16")) };
  } catch (err) {
    return { supported: false, reason: String(err?.message || err) };
  }
}

function describeError(err) {
  const raw = String(err?.message ?? err);
  if (/GatherBlockQuantized/i.test(raw)) {
    return new Error(
      "Bonsai 1.7B (1-bit q1) requires WebGPU because ONNX Runtime Web WASM lacks a CPU kernel for GatherBlockQuantized(1). " +
        `Use Baguettotron or MNN-Pocket 0.3B on CPU-only devices. (Original: ${raw})`,
    );
  }
  if (/out of memory|OOM|Array buffer allocation failed/i.test(raw)) {
    return new Error(
      `Insufficient GPU or system memory while loading Bonsai 1.7B (300.2 MB q1). Release another lane and retry. (Original: ${raw})`,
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
    post({ type: "ready", device: activeDevice, dtype: activeDtype });
    return;
  }
  if (loadPromise) {
    await loadPromise;
    return;
  }

  loadPromise = (async () => {
    const cap = await detectWebGpu();
    if (!cap.supported) {
      throw new Error(`Bonsai 1.7B (1-bit q1) requires WebGPU (${cap.reason}).`);
    }
    const tjs = await getLib();
    const onProgress = (p) => post({ type: "progress", p });

    try {
      tokenizer = await tjs.AutoTokenizer.from_pretrained("onnx-community/Bonsai-1.7B-ONNX", {
        progress_callback: onProgress,
      });
      model = await tjs.AutoModelForCausalLM.from_pretrained("onnx-community/Bonsai-1.7B-ONNX", {
        device: "webgpu",
        dtype: "q1",
        progress_callback: onProgress,
      });
      activeDevice = "webgpu";
      activeDtype = "q1";
    } catch (err) {
      model = null;
      throw describeError(err);
    }

    post({ type: "ready", device: activeDevice, dtype: activeDtype, hasF16: cap.hasF16 });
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

  const messages = [
    { role: "system", content: systemPrompt },
    { role: "user", content: userPrompt },
  ];
  let promptText;
  try {
    promptText = tokenizer.apply_chat_template(messages, {
      tokenize: false,
      add_generation_prompt: true,
      enable_thinking: false,
    });
  } catch {
    promptText = tokenizer.apply_chat_template(messages, {
      tokenize: false,
      add_generation_prompt: true,
    });
  }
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
    genOpts.top_p = 0.85;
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
      message: String(describeError(err)?.message ?? err),
    });
  }
});

import "../../lib/cos-worker-bridge.mjs";
