// Stage 3 Local PR Reviewer Web Worker — Alibaba MNN-Pocket 0.3B (onnx-community/MNN-Pocket-0.3B-ONNX, Apache-2.0)
// Architecture: Compact Qwen3ForCausalLM (28L x 896d, GQA 14:2, 40k ctx), int8 CPU WASM (368.5 MB).
// Runs strictly off the main thread over shared ../../lib/webai.js (Transformers.js 3.7.5) — zero local version pin.
// Emits honest per-file progress_callback events for lib/download-tracker.mjs + <model-download-status>.

import { TRANSFORMERS_URL } from "../../lib/webai.js";

const ACTIVE_DEVICE = "wasm";
const ACTIVE_DTYPE = "int8";

let lib = null;
let tokenizer = null;
let model = null;
let loadPromise = null;
let loadEpoch = 0;
let disposeEpoch = 0;

// Strictly FIFO serialization of all ONNX Runtime operations (load, generate, dispose).
let opQueue = Promise.resolve();
function enqueueOp(fn) {
  const next = opQueue.then(fn, fn);
  opQueue = next.catch(() => {});
  return next;
}

function makeCancelError(message) {
  const err = new Error(message);
  err.cancelledByEpoch = true;
  return err;
}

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
  if (finished || now - prev >= 120) {
    lastProgressAt.set(key, now);
    post({ type: "progress", p });
  }
}

function buildChatMlPrompt(systemPrompt, userPrompt) {
  return (
    `<|im_start|>system\n${systemPrompt}<|im_end|>\n` +
    `<|im_start|>user\n${userPrompt}<|im_end|>\n` +
    `<|im_start|>assistant\n`
  );
}

async function getLib() {
  if (!lib) {
    lib = await import(TRANSFORMERS_URL);
    lib.env.allowLocalModels = false;
  }
  return lib;
}

async function disposeLoaded() {
  const prevModel = model;
  model = null;
  tokenizer = null;
  loadPromise = null;
  if (prevModel) {
    try {
      await prevModel.dispose?.();
    } catch {
      // Ignore teardown error if session already closed.
    }
  }
}

async function ensureLoaded({ emitReady = true, reqDisposeEpoch = disposeEpoch } = {}) {
  if (reqDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("Reviewer load cancelled by dispose before start");
  }
  if (model && tokenizer) {
    if (emitReady) {
      post({ type: "ready", device: ACTIVE_DEVICE, dtype: ACTIVE_DTYPE });
    }
    return;
  }
  if (loadPromise) {
    await loadPromise;
    if (reqDisposeEpoch !== disposeEpoch || !model || !tokenizer) {
      throw makeCancelError("Coalesced reviewer load cancelled by dispose");
    }
    if (emitReady) {
      post({ type: "ready", device: ACTIVE_DEVICE, dtype: ACTIVE_DTYPE });
    }
    return;
  }

  const myLoadEpoch = ++loadEpoch;
  const myDisposeEpoch = reqDisposeEpoch;

  const task = (async () => {
    const tjs = await getLib();
    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
      throw makeCancelError("Reviewer load cancelled before from_pretrained");
    }

    // Literal quoted model IDs at call sites for static stage extraction.
    const loadedTok = await tjs.AutoTokenizer.from_pretrained("onnx-community/MNN-Pocket-0.3B-ONNX", {
      progress_callback: postProgress,
    });
    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
      throw makeCancelError("Reviewer load cancelled after tokenizer");
    }

    const loadedModel = await tjs.AutoModelForCausalLM.from_pretrained(
      "onnx-community/MNN-Pocket-0.3B-ONNX",
      {
        device: ACTIVE_DEVICE,
        dtype: ACTIVE_DTYPE,
        progress_callback: postProgress,
      },
    );

    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
      try {
        await loadedModel?.dispose?.();
      } catch {
        // Ignore teardown error.
      }
      throw makeCancelError("Reviewer load cancelled after model init");
    }

    tokenizer = loadedTok;
    model = loadedModel;
  })();

  loadPromise = task;
  try {
    await task;
    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch || !model) {
      throw makeCancelError("Reviewer load invalidated right after completion");
    }
    if (emitReady) {
      post({ type: "ready", device: ACTIVE_DEVICE, dtype: ACTIVE_DTYPE });
    }
  } finally {
    if (loadPromise === task) {
      loadPromise = null;
    }
  }
}

async function runGenerate(id, payload, reqDisposeEpoch) {
  if (reqDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("Review generation cancelled before start");
  }
  await ensureLoaded({ emitReady: false, reqDisposeEpoch });
  const myLoadEpoch = loadEpoch;
  if (reqDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !model || !tokenizer) {
    throw makeCancelError("Review generation cancelled after ensureLoaded");
  }

  const tjs = await getLib();
  const systemPrompt = String(
    payload?.systemPrompt ||
      "You are a concise senior security code reviewer. Output 3 short bullet points: Risk, Bug, Fix.",
  );
  const userPrompt = String(payload?.prompt || "").trim();
  if (!userPrompt) throw new Error("Review prompt is empty.");

  const maxNewTokens = Math.max(48, Math.min(256, Number(payload?.maxNewTokens) || 144));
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
      if (!chunk || reqDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) return;
      const now = performance.now();
      if (ttftMs === null) {
        ttftMs = Math.round(now - t0);
      }
      streamedRaw += chunk;
      chunkCount += 1;
      if (now - lastEmit >= 45 || chunkCount === 1) {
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

  const outputs = await model.generate({
    ...inputs,
    max_new_tokens: maxNewTokens,
    do_sample: false,
    repetition_penalty: 1.15,
    no_repeat_ngram_size: 4,
    streamer,
  });

  if (reqDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
    throw makeCancelError("Review result discarded after dispose or reload");
  }

  const genMs = Math.round(performance.now() - t0);
  const generatedTokens = Math.max(0, outputs.dims.at(-1) - inputTokens);
  const decoded = tokenizer.batch_decode(outputs.slice(null, [inputTokens, null]), {
    skip_special_tokens: true,
  })[0];
  const finalText = String(decoded || streamedRaw || "").trim();

  // Verify token IDs for NaN / non-finite integrity
  let nanCount = 0;
  if (outputs?.data) {
    for (let i = 0; i < outputs.data.length; i += 1) {
      const v = outputs.data[i];
      if (typeof v === "number" && !Number.isFinite(v)) nanCount += 1;
    }
  }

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
    inputTokens,
    generatedTokens,
    ttftMs: effectiveTtft,
    genMs,
    decodeTokPerSec,
    device: ACTIVE_DEVICE,
    dtype: ACTIVE_DTYPE,
    nanCount,
  });
}

self.addEventListener("message", async (e) => {
  const data = e.data || {};
  const { type, id } = data;
  const reqDisposeEpoch = disposeEpoch;
  try {
    if (type === "dispose") {
      disposeEpoch += 1;
      loadEpoch += 1;
      await enqueueOp(async () => {
        await disposeLoaded();
        post({ type: "disposed" });
      });
      return;
    }
    if (type === "load") {
      await enqueueOp(() => ensureLoaded({ emitReady: true, reqDisposeEpoch }));
    } else if (type === "generate") {
      await enqueueOp(() => runGenerate(id, data, reqDisposeEpoch));
    }
  } catch (err) {
    if (err?.cancelledByEpoch) return;
    post({
      type: "error",
      id: id ?? null,
      message: String(err?.message || err),
    });
  }
});
