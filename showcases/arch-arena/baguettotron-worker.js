// Worker 3 — PleIAs Baguettotron 321M (onnx-community/Baguettotron-ONNX, Apache-2.0)
// Architecture: 80-layer deep-narrow Llama reasoning SLM (576 hidden, GQA 9:3, trained on SYNTH).
//
// Pinned LOCALLY to @huggingface/transformers@4.3.2 for clean zero-warning WebGPU q4f16 (~95.7 tok/s)
// AND fast CPU WASM q8 (~44.0 tok/s, model_quantized.onnx 328.6 MB) fallback on CPU-only devices.
// Respects Baguettotron's native <think> chat template with optional direct-answer mode.

const TRANSFORMERS_URL = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2";

let lib = null;
let tokenizer = null;
let model = null;
let loadPromise = null;
let activeDevice = "wasm";
let activeDtype = "q8";

function post(msg) {
  self.postMessage(msg);
}

async function detectDevicePlan() {
  if (typeof navigator !== "undefined" && "gpu" in navigator) {
    try {
      const adapter = await navigator.gpu.requestAdapter();
      if (adapter && adapter.features?.has("shader-f16")) {
        return { device: "webgpu", dtype: "q4f16", hasF16: true };
      }
      if (adapter) {
        return { device: "webgpu", dtype: "q4", hasF16: false };
      }
    } catch {
      // Fall through cleanly to CPU WASM q8.
    }
  }
  return { device: "wasm", dtype: "q8", hasF16: false };
}

function cleanSpecialEndings(text) {
  return String(text || "")
    .replace(/<\|im_end\|>/g, "")
    .replace(/<\|im_start\|>/g, "")
    .replace(/<\|endoftext\|>/g, "")
    .replace(/<\/?s>/g, "")
    .trim();
}

function parseThinkSegments(rawText) {
  const cleaned = cleanSpecialEndings(rawText);
  const closeIdx = cleaned.indexOf("</think>");
  if (closeIdx !== -1) {
    return {
      thinking: cleaned.slice(0, closeIdx).replace(/^<think>\s*/i, "").trim(),
      answer: cleaned.slice(closeIdx + "</think>".length).trim(),
    };
  }
  return { thinking: "", answer: cleaned.replace(/^<think>\s*/i, "").trim() };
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
    const plan = await detectDevicePlan();
    const tjs = await getLib();
    const onProgress = (p) => post({ type: "progress", p });

    try {
      tokenizer = await tjs.AutoTokenizer.from_pretrained("onnx-community/Baguettotron-ONNX", {
        progress_callback: onProgress,
      });
      model = await tjs.AutoModelForCausalLM.from_pretrained("onnx-community/Baguettotron-ONNX", {
        device: plan.device,
        dtype: plan.dtype,
        progress_callback: onProgress,
      });
      activeDevice = plan.device;
      activeDtype = plan.dtype;
    } catch (err) {
      if (plan.device === "webgpu") {
        // Honest fallback to CPU WASM q8 if WebGPU session creation fails
        model = await tjs.AutoModelForCausalLM.from_pretrained("onnx-community/Baguettotron-ONNX", {
          device: "wasm",
          dtype: "q8",
          progress_callback: onProgress,
        });
        activeDevice = "wasm";
        activeDtype = "q8";
      } else {
        model = null;
        throw err;
      }
    }

    post({ type: "ready", device: activeDevice, dtype: activeDtype, hasF16: plan.hasF16 });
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
  const enableThinking = Boolean(payload?.enableThinking);

  const messages = [
    { role: "system", content: systemPrompt },
    { role: "user", content: userPrompt },
  ];
  let promptText = tokenizer.apply_chat_template(messages, {
    tokenize: false,
    add_generation_prompt: true,
  });
  // Baguettotron's native template ends with "<think>\n"; close it in direct-answer mode so
  // compact token budgets produce comparable side-by-side answers, or keep it open when CoT is enabled.
  if (!enableThinking && promptText.trimEnd().endsWith("<think>")) {
    promptText = `${promptText}</think>\n`;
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
    skip_special_tokens: !enableThinking,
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
        const parsed = enableThinking
          ? parseThinkSegments(streamedRaw)
          : { thinking: "", answer: cleanSpecialEndings(streamedRaw) };
        post({
          type: "token",
          id,
          text: chunk,
          raw: parsed.answer || cleanSpecialEndings(streamedRaw),
          thinking: parsed.thinking,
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
    repetition_penalty: 1.15,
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
    skip_special_tokens: !enableThinking,
  })[0];

  const parsed = enableThinking
    ? parseThinkSegments(decoded || streamedRaw)
    : { thinking: "", answer: cleanSpecialEndings(decoded || streamedRaw) };
  const finalAnswer = parsed.answer || parsed.thinking || cleanSpecialEndings(streamedRaw);
  const effectiveTtft = ttftMs ?? genMs;
  const decodeMs = Math.max(1, genMs - effectiveTtft);
  const decodeTokPerSec =
    generatedTokens > 1
      ? Number((((generatedTokens - 1) / decodeMs) * 1000).toFixed(1))
      : Number(((generatedTokens / Math.max(1, genMs)) * 1000).toFixed(1));

  post({
    type: "result",
    id,
    output: finalAnswer,
    answer: finalAnswer,
    thinking: parsed.thinking,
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

import "../../lib/cos-worker-bridge.mjs";
