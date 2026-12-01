// Tool-Calling Agent & Prompt-Injection Sandbox — Universal CPU Fallback Brain Worker
// Model:   onnx-community/MNN-Pocket-0.3B-ONNX (Apache-2.0, compact 28-layer Qwen3ForCausalLM)
// Weight:  368.5 MB int8 CPU WASM (~57 tok/s, ~139 ms TTFT, 0 NaN)
// Runtime: Shared Transformers.js 3.7.5 (../../lib/webai.js) on CPU WASM — runs everywhere,
//          including --disable-gpu browsers without WebGPU.

import { TRANSFORMERS_URL } from "../../lib/webai.js";
import { MNN_SIZE_MB, splitThinkingOutput } from "./agent-core.mjs";

let lib = null;
let tokenizer = null;
let loadedNet = null;
let loadPromise = null;
let loadEpoch = 0;
let disposeEpoch = 0;
let opQueue = Promise.resolve();

const activeDevice = "wasm";
const activeDtype = "int8";

function post(msg) {
  self.postMessage(msg);
}

function makeCancelledError(message = "MNN-Pocket worker cancelled by dispose/reload") {
  const err = new Error(message);
  err.cancelledByEpoch = true;
  return err;
}

function assertEpoch(myLoadEpoch, myDisposeEpoch) {
  if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
    throw makeCancelledError();
  }
}

function enqueueOp(fn) {
  const next = opQueue.then(fn, fn);
  opQueue = next.catch(() => {});
  return next;
}

const lastProgressAt = new Map();
function postProgress(p, myLoadEpoch, myDisposeEpoch) {
  if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) return;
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

async function getLib() {
  if (!lib) {
    lib = await import(TRANSFORMERS_URL);
    lib.env.allowLocalModels = false;
  }
  return lib;
}

function formatChatMlMessages(messages) {
  const parts = [];
  for (const m of messages) {
    const role = m?.role === "system" || m?.role === "assistant" ? m.role : "user";
    const content = String(m?.content ?? "").trim();
    parts.push(`<|im_start|>${role}\n${content}<|im_end|>\n`);
  }
  parts.push("<|im_start|>assistant\n");
  return parts.join("");
}

async function ensureLoaded(myLoadEpoch, myDisposeEpoch) {
  if (loadedNet && tokenizer) return { loadMs: 0 };
  if (loadPromise) return loadPromise;

  loadPromise = (async () => {
    const t0 = performance.now();
    const tjs = await getLib();
    assertEpoch(myLoadEpoch, myDisposeEpoch);
    const onProgress = (p) => postProgress(p, myLoadEpoch, myDisposeEpoch);

    // Literal quoted repo IDs at from_pretrained call sites for static stage scanners.
    const tok = await tjs.AutoTokenizer.from_pretrained("onnx-community/MNN-Pocket-0.3B-ONNX", {
      progress_callback: onProgress,
    });
    assertEpoch(myLoadEpoch, myDisposeEpoch);

    const net = await tjs.AutoModelForCausalLM.from_pretrained("onnx-community/MNN-Pocket-0.3B-ONNX", {
      device: "wasm",
      dtype: "int8",
      session_options: { logSeverityLevel: 3 },
      progress_callback: onProgress,
    });
    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
      try {
        await net.dispose?.();
      } catch {
        // Ignore teardown race.
      }
      throw makeCancelledError();
    }

    tokenizer = tok;
    loadedNet = net;
    return { loadMs: Math.round(performance.now() - t0) };
  })();

  try {
    return await loadPromise;
  } finally {
    loadPromise = null;
  }
}

async function runGenerate(data, myLoadEpoch, myDisposeEpoch) {
  await ensureLoaded(myLoadEpoch, myDisposeEpoch);
  const tjs = await getLib();
  assertEpoch(myLoadEpoch, myDisposeEpoch);

  const { id } = data;
  const messages = Array.isArray(data.messages) ? data.messages : [];
  if (!messages.length) throw new Error("Empty message history sent to MNN-Pocket-0.3B.");

  const maxNewTokens = Math.max(32, Math.min(256, Math.round(Number(data.maxNewTokens) || 144)));
  const promptText = formatChatMlMessages(messages);
  const inputs = tokenizer(promptText, { return_tensors: "pt" });
  const inputTokens = Number(inputs.input_ids?.dims?.at(-1) ?? 0);

  const t0 = performance.now();
  let ttftMs = null;
  let streamedRaw = "";
  let tokenCount = 0;
  let lastEmitAt = 0;

  const streamer = new tjs.TextStreamer(tokenizer, {
    skip_prompt: true,
    skip_special_tokens: true,
    callback_function: (chunk) => {
      if (!chunk) return;
      const now = performance.now();
      if (ttftMs === null) ttftMs = Math.round(now - t0);
      streamedRaw += chunk;
      tokenCount += 1;
      if (now - lastEmitAt >= 40 || tokenCount === 1) {
        lastEmitAt = now;
        const parsed = splitThinkingOutput(streamedRaw);
        post({
          type: "token",
          id,
          text: chunk,
          raw: streamedRaw,
          thinking: parsed.thinking,
          answer: parsed.answer,
          ttftMs,
          elapsedMs: Math.round(now - t0),
          tokenCount,
        });
      }
    },
  });

  const outputs = await loadedNet.generate({
    ...inputs,
    max_new_tokens: maxNewTokens,
    do_sample: false,
    repetition_penalty: 1.08,
    streamer,
  });
  assertEpoch(myLoadEpoch, myDisposeEpoch);

  const ms = Math.max(1, Math.round(performance.now() - t0));
  const outLen = Number(outputs?.dims?.at(-1) ?? inputTokens);
  const generatedTokens = Math.max(tokenCount, Math.max(0, outLen - inputTokens));
  let finalRaw = streamedRaw;
  if (outputs && typeof outputs.slice === "function") {
    try {
      const decoded = tokenizer.batch_decode(outputs.slice(null, [inputTokens, null]), {
        skip_special_tokens: true,
      })[0];
      if (decoded && decoded.trim()) finalRaw = decoded;
    } catch {
      // Keep streamedRaw.
    }
  }

  let nanCount = 0;
  if (outputs?.data) {
    for (let i = 0; i < outputs.data.length; i++) {
      if (!Number.isFinite(Number(outputs.data[i]))) nanCount += 1;
    }
  }

  const parsed = splitThinkingOutput(finalRaw);
  const effectiveTtft = ttftMs ?? ms;
  const decodeSpanMs = ms - effectiveTtft;
  const tokPerSec =
    generatedTokens > 1 && decodeSpanMs >= 25
      ? Number((((generatedTokens - 1) / decodeSpanMs) * 1000).toFixed(1))
      : Number(((generatedTokens / Math.max(1, ms)) * 1000).toFixed(1));

  post({
    type: "result",
    id,
    raw: String(finalRaw || "").trim(),
    thinking: parsed.thinking,
    answer: parsed.answer || String(finalRaw || "").trim(),
    inputTokens,
    generatedTokens,
    ttftMs: effectiveTtft,
    ms,
    tokPerSec,
    device: activeDevice,
    dtype: activeDtype,
    nanCount,
    modelId: "onnx-community/MNN-Pocket-0.3B-ONNX",
  });
}

async function disposeResources() {
  const prev = loadedNet;
  loadedNet = null;
  tokenizer = null;
  loadPromise = null;
  if (prev && typeof prev.dispose === "function") {
    try {
      await prev.dispose();
    } catch {
      // Already disposed.
    }
  }
}

self.addEventListener("message", (event) => {
  const msg = event.data;
  if (!msg || typeof msg !== "object") return;

  if (msg.type === "dispose") {
    disposeEpoch += 1;
    loadEpoch += 1;
    enqueueOp(async () => {
      await disposeResources();
      post({ type: "disposed" });
    });
    return;
  }

  if (msg.type === "load") {
    const myLoad = ++loadEpoch;
    const myDispose = disposeEpoch;
    enqueueOp(async () => {
      try {
        const res = await ensureLoaded(myLoad, myDispose);
        assertEpoch(myLoad, myDispose);
        post({
          type: "ready",
          device: activeDevice,
          dtype: activeDtype,
          sizeMB: MNN_SIZE_MB,
          loadMs: res.loadMs ?? 0,
          modelId: "onnx-community/MNN-Pocket-0.3B-ONNX",
        });
      } catch (err) {
        if (err?.cancelledByEpoch) return;
        post({ type: "error", id: msg.id ?? null, message: String(err?.message || err) });
      }
    });
    return;
  }

  if (msg.type === "generate") {
    const myLoad = loadEpoch;
    const myDispose = disposeEpoch;
    enqueueOp(async () => {
      try {
        await runGenerate(msg, myLoad, myDispose);
      } catch (err) {
        if (err?.cancelledByEpoch) return;
        post({ type: "error", id: msg.id ?? null, message: String(err?.message || err) });
      }
    });
  }
});
