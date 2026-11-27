// FunctionGemma 270M worker — all tool-calling inference off the main thread via Transformers.js.
// Model: onnx-community/functiongemma-270m-it-ONNX (base: google/functiongemma-270m-it, task: text-generation).
//
// FunctionGemma is Google's 270M Gemma 3 model fine-tuned specifically for structured function calling.
// Its `gemma3_text` architecture + FunctionGemma `tools` chat template require Transformers.js >= 4.2,
// so this worker pins `@huggingface/transformers@4.3.0` LOCALLY via loadPipeline's transformersUrl
// escape hatch (shared lib/webai.js stays on 3.7.5; lib/model-cache.js is version-agnostic).
//
// DTYPE / BACKEND (empirically swept across q4f16, q4, fp16, fp32 in headless Chrome):
//   • WebGPU with shader-f16 → fp16 (onnx/model_fp16.onnx + _data, 590.8 MB total, ~350 ms)
//   • WASM / CPU (or WebGPU without f16) → fp16 (590.8 MB total, ~1.3 s on ORT-Web 1.31 WASM EP)
//   Why fp16 instead of q4/q4f16? At 270M params (~100M transformer weights outside the 262k embedding
//   table), 4-bit quantization degrades the sensitive `<start_function_call>call:fn{...}` syntax
//   (q4f16 emits `<start_function_call>angle: ...`; q4 emits `<start_function_call>error: ...`),
//   while fp16 produces exact canonical tool calls on both WebGPU and WASM at 590.8 MB (smaller
//   than wasm q4's 821.9 MB!).
//
// IMPORTANT: skip_special_tokens MUST remain false when streaming/decoding because FunctionGemma emits
// structured tool calls wrapped in special tokens:
//   <start_function_call>call:fn_name{arg:<escape>value<escape>}<end_function_call>

import { loadPipeline } from "/web-ai-showcase/lib/webai.js";

// Isolated local override (staged 4.3.0 rollout — see scripts/runtime-pin-allowlist.json).
const TRANSFORMERS_URL = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.0";
const MODEL_ID = "onnx-community/functiongemma-270m-it-ONNX";

let pipe = null;
let mod = null;
let stopper = null;
let DEVICE = "wasm";
let DTYPE = "fp16";

function post(msg) {
  self.postMessage(msg);
}

async function pickBackend() {
  if (typeof navigator !== "undefined" && "gpu" in navigator) {
    try {
      const adapter = await navigator.gpu.requestAdapter();
      if (adapter && (adapter.features?.has?.("shader-f16") ?? false)) {
        return { device: "webgpu", dtype: "fp16" };
      }
    } catch {
      // Fall through to universal WASM fp16 path.
    }
  }
  return { device: "wasm", dtype: "fp16" };
}

async function ensureLoaded() {
  if (pipe) return;
  const picked = await pickBackend();
  DEVICE = picked.device;
  DTYPE = picked.dtype;

  mod = await import(TRANSFORMERS_URL);
  const loaded = await loadPipeline({
    task: "text-generation",
    model: MODEL_ID,
    backend: DEVICE,
    dtype: DTYPE,
    transformersUrl: TRANSFORMERS_URL,
    onProgress: (p) => post({ type: "progress", p }),
  });

  pipe = loaded.pipe;
  DEVICE = loaded.device;
  post({ type: "ready", device: DEVICE, dtype: DTYPE });
}

async function runCall(id, messages, tools, opts = {}) {
  await ensureLoaded();
  const { TextStreamer, InterruptableStoppingCriteria } = mod;

  const templateOpts = {
    add_generation_prompt: true,
    ...(Array.isArray(tools) && tools.length > 0 ? { tools } : {}),
  };

  // Exact formatted developer + <start_function_declaration> prompt for "See inside".
  const template = pipe.tokenizer.apply_chat_template(messages, {
    ...templateOpts,
    tokenize: false,
  });
  post({ type: "prompt", id, template });

  const inputs = pipe.tokenizer.apply_chat_template(messages, {
    ...templateOpts,
    tokenize: true,
    return_dict: true,
  });
  const promptTokens = inputs.input_ids?.dims?.[1] ?? 0;

  let tokenCount = 0;
  const t0 = performance.now();
  let firstTokenMs = null;

  // Keep special tokens visible so <start_function_call>, <escape>, and <end_function_call>
  // stream faithfully to the UI and parser.
  const streamer = new TextStreamer(pipe.tokenizer, {
    skip_prompt: true,
    skip_special_tokens: false,
    token_callback_function: (ids) => {
      tokenCount += ids.length;
    },
    callback_function: (token) => {
      if (firstTokenMs === null) firstTokenMs = performance.now() - t0;
      post({
        type: "token",
        id,
        token,
        tokens: tokenCount,
        t: performance.now() - t0,
      });
    },
  });

  stopper = InterruptableStoppingCriteria ? new InterruptableStoppingCriteria() : null;

  const doSample = opts.doSample ?? false;
  const genOpts = {
    ...inputs,
    max_new_tokens: Math.max(8, Math.min(512, opts.maxTokens ?? 160)),
    do_sample: doSample,
    streamer,
    ...(doSample
      ? {
        temperature: Math.max(0.05, opts.temperature ?? 0.4),
        top_p: opts.topP ?? 0.95,
        top_k: opts.topK ?? 64,
      }
      : {}),
    ...(stopper ? { stopping_criteria: stopper } : {}),
  };

  const output = await pipe.model.generate(genOpts);
  const ms = Math.round(performance.now() - t0);

  // Decode only the newly generated tokens with skip_special_tokens: false so the parser
  // receives exact <start_function_call>call:fn{...}<end_function_call> output.
  const generatedIds = output.slice(0, [promptTokens, null]);
  const raw = pipe.tokenizer.decode(generatedIds, { skip_special_tokens: false });
  const totalGenerated = generatedIds?.dims?.[1] ?? tokenCount;

  post({
    type: "done",
    id,
    raw,
    ms,
    tokens: Math.max(tokenCount, totalGenerated),
    promptTokens,
    firstTokenMs: firstTokenMs === null ? null : Math.round(firstTokenMs),
    device: DEVICE,
    dtype: DTYPE,
  });
}

// Real top-k next-token probabilities over the formatted tool-calling prompt (one forward pass).
async function runTopk(id, messages, tools, k = 12) {
  await ensureLoaded();
  const templateOpts = {
    add_generation_prompt: true,
    ...(Array.isArray(tools) && tools.length > 0 ? { tools } : {}),
  };
  const prompt = pipe.tokenizer.apply_chat_template(messages, {
    ...templateOpts,
    tokenize: false,
  });
  const inputs = pipe.tokenizer(prompt);
  const out = await pipe.model(inputs);
  const logits = out.logits; // Tensor [1, seq, vocab]
  const dims = logits.dims;
  const vocab = dims.at(-1);
  const seq = dims.at(-2);
  const data = logits.data;
  const start = (seq - 1) * vocab;

  let max = -Infinity;
  for (let i = 0; i < vocab; i++) {
    const v = data[start + i];
    if (v > max) max = v;
  }
  let sum = 0;
  const probs = new Float64Array(vocab);
  for (let i = 0; i < vocab; i++) {
    const e = Math.exp(data[start + i] - max);
    probs[i] = e;
    sum += e;
  }

  // Partial top-k selection (avoid sorting 262,144 indices on every peek).
  const topIdx = [];
  for (let i = 0; i < vocab; i++) {
    const p = probs[i];
    if (topIdx.length < k) {
      topIdx.push(i);
      if (topIdx.length === k) topIdx.sort((a, b) => probs[b] - probs[a]);
    } else if (p > probs[topIdx[k - 1]]) {
      topIdx[k - 1] = i;
      for (let j = k - 1; j > 0 && probs[topIdx[j]] > probs[topIdx[j - 1]]; j--) {
        const tmp = topIdx[j];
        topIdx[j] = topIdx[j - 1];
        topIdx[j - 1] = tmp;
      }
    }
  }
  topIdx.sort((a, b) => probs[b] - probs[a]);

  const tokens = topIdx.map((i) => ({
    id: i,
    token: pipe.tokenizer.decode([i], { skip_special_tokens: false }),
    prob: probs[i] / sum,
    logit: Number(data[start + i]),
  }));

  post({ type: "topk-result", id, prompt, tokens });
}

async function disposeModel(id) {
  if (stopper) {
    try {
      stopper.interrupt?.();
    } catch {
      // ignore
    }
    stopper = null;
  }
  if (pipe) {
    const current = pipe;
    pipe = null;
    try {
      await current.dispose?.();
    } catch {
      // ignore disposal errors on teardown
    }
  }
  post({ type: "disposed", id });
}

self.addEventListener("message", async (e) => {
  const { type, id } = e.data || {};
  try {
    if (type === "load") {
      await ensureLoaded();
    } else if (type === "call") {
      await runCall(id, e.data.messages, e.data.tools, e.data.opts);
    } else if (type === "topk") {
      await runTopk(id, e.data.messages, e.data.tools, e.data.k ?? 12);
    } else if (type === "stop") {
      stopper?.interrupt?.();
    } else if (type === "dispose") {
      await disposeModel(id);
    }
  } catch (err) {
    post({ type: "error", id, message: String(err?.message ?? err) });
  }
});
