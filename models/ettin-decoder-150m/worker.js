// JHU CLSP Ettin-Decoder-150M Web Worker — off-main-thread causal text generation and
// next-token logit inspection for ModernBertDecoderForCausalLM.
//
// Upstream: jhu-clsp/ettin-decoder-150m (license MIT)
// ONNX:     onnx-community/ettin-decoder-150m-ONNX
// Arch:     ModernBertDecoderForCausalLM (22 layers, 8 full + 14 sliding w=64 RoPE, 50,368 vocab)
// Runtime:  @huggingface/transformers@4.3.0 local worker escape hatch
// Backend:  WebGPU q4f16 (144.31 MB) when shader-f16 is present; CPU WASM q4 (230.82 MB) fallback.
// Note:     Pretrained base completion model — never wraps prompts in ChatML tags.

import { computeTopKFromLogits, selectBackendConfig } from "./ettin-core.mjs";

const TRANSFORMERS_URL = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.0";

let mod = null;
let tokenizer = null;
let model = null;
let activeConfig = null;
let activeRequestedBackend = null;
let lastGpu = null;
let loadingPromise = null;
let loadingBackend = null;
let loadEpoch = 0;
let activeStopper = null;
let activeRunId = null;

// Strictly FIFO serialization of all ONNX Runtime model operations (load, generate, topk, dispose).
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

function post(msg, transfer = undefined) {
  if (transfer && transfer.length) {
    self.postMessage(msg, transfer);
  } else {
    self.postMessage(msg);
  }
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

async function releaseCurrentModelOnly() {
  if (activeStopper) {
    try {
      activeStopper.interrupt();
    } catch { /* ignore */ }
    activeStopper = null;
  }
  const prevModel = model;
  model = null;
  tokenizer = null;
  activeConfig = null;
  activeRequestedBackend = null;
  try {
    await prevModel?.dispose?.();
  } catch { /* ignore */ }
}

async function disposeLoaded() {
  loadEpoch += 1;
  loadingPromise = null;
  loadingBackend = null;
  await releaseCurrentModelOnly();
}

async function ensureLoaded(preferredBackend = "auto", { emitReady = true } = {}) {
  const reqBackend = String(preferredBackend || "auto").toLowerCase();

  // Synchronous coalescing before any await.
  if (loadingPromise && loadingBackend === reqBackend) {
    const res = await loadingPromise;
    if (emitReady && model && tokenizer && activeConfig) {
      post({ type: "ready", ...activeConfig, gpu: res.gpu });
    }
    return activeConfig;
  }

  // Fast synchronous reuse when the requested backend is already loaded.
  if (
    model &&
    tokenizer &&
    activeConfig &&
    (reqBackend === activeRequestedBackend || (reqBackend === "wasm" && activeConfig.device === "wasm"))
  ) {
    if (emitReady) post({ type: "ready", ...activeConfig, gpu: lastGpu });
    return activeConfig;
  }

  // Assign epoch, loadingBackend, and loadingPromise synchronously BEFORE any await (including probeGPU).
  const myEpoch = ++loadEpoch;
  loadingBackend = reqBackend;

  const task = (async () => {
    const gpu = await probeGPU();
    if (myEpoch !== loadEpoch) {
      throw makeCancelError("Model load cancelled by dispose or newer load");
    }
    const target = selectBackendConfig({
      preferredBackend: reqBackend,
      hasWebGPU: gpu.hasWebGPU,
      hasShaderF16: gpu.hasShaderF16,
    });

    // If the resolved target device matches the currently resident model, reuse cleanly.
    if (model && tokenizer && activeConfig && activeConfig.device === target.device) {
      activeRequestedBackend = reqBackend;
      lastGpu = gpu;
      return { config: activeConfig, gpu };
    }

    if (model || tokenizer) {
      await releaseCurrentModelOnly();
    }
    if (myEpoch !== loadEpoch) {
      throw makeCancelError("Model load cancelled by dispose or newer load");
    }

    if (!mod) {
      mod = await import(TRANSFORMERS_URL);
    }
    if (myEpoch !== loadEpoch) {
      throw makeCancelError("Model load cancelled by dispose or newer load");
    }
    const { AutoTokenizer, AutoModelForCausalLM, env } = mod;
    env.allowLocalModels = false;

    const loadedTokenizer = await AutoTokenizer.from_pretrained(
      "onnx-community/ettin-decoder-150m-ONNX",
      {
        progress_callback: postProgress,
      },
    );
    if (myEpoch !== loadEpoch) {
      throw makeCancelError("Model load cancelled by dispose or newer load");
    }

    let chosen = target;
    let loadedModel;
    try {
      loadedModel = await AutoModelForCausalLM.from_pretrained(
        "onnx-community/ettin-decoder-150m-ONNX",
        {
          device: chosen.device,
          dtype: chosen.dtype,
          progress_callback: postProgress,
        },
      );
    } catch (err) {
      if (myEpoch !== loadEpoch) {
        throw makeCancelError("Model load cancelled by dispose or newer load");
      }
      if (chosen.device === "webgpu") {
        post({
          type: "progress",
          p: { status: "initiate", file: "WebGPU init failed — switching to CPU WASM q4…" },
        });
        chosen = {
          ...selectBackendConfig({ preferredBackend: "wasm" }),
          reason: `webgpu-load-failed: ${String(err?.message || err).slice(0, 120)}`,
        };
        loadedModel = await AutoModelForCausalLM.from_pretrained(
          "onnx-community/ettin-decoder-150m-ONNX",
          {
            device: chosen.device,
            dtype: chosen.dtype,
            progress_callback: postProgress,
          },
        );
      } else {
        throw err;
      }
    }

    if (myEpoch !== loadEpoch) {
      try {
        await loadedModel?.dispose?.();
      } catch { /* ignore */ }
      throw makeCancelError("Model load cancelled by dispose or newer load");
    }

    tokenizer = loadedTokenizer;
    model = loadedModel;
    activeConfig = chosen;
    activeRequestedBackend = reqBackend;
    lastGpu = gpu;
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

function firstWordTokenId(word) {
  const cleaned = String(word ?? "").trim();
  if (!cleaned || !tokenizer) return null;
  const enc = tokenizer.encode(" " + cleaned, { add_special_tokens: false });
  return enc && enc.length ? Number(enc[0]) : null;
}

async function generate({
  id,
  prompt = "",
  maxNewTokens = 64,
  doSample = false,
  temperature = 0.7,
  topP = 0.9,
  topK = 50,
  repetitionPenalty = 1.08,
}) {
  if (!model || !tokenizer || !activeConfig) {
    await ensureLoaded("auto", { emitReady: false });
  }
  const { TextStreamer, InterruptableStoppingCriteria } = mod;
  const stopper = typeof InterruptableStoppingCriteria === "function"
    ? new InterruptableStoppingCriteria()
    : null;
  activeStopper = stopper;
  activeRunId = id;

  try {
    const textPrompt = String(prompt ?? "");
    const inputs = tokenizer(textPrompt);
    const promptTokens = inputs.input_ids?.dims?.at(-1) ?? 0;

    if (stopper?.interrupted) {
      post({
        type: "done",
        id,
        text: "",
        ms: 0,
        ttftMs: 0,
        tokens: 0,
        promptTokens,
        tokenTimestamps: [],
        cancelled: true,
        device: activeConfig.device,
        dtype: activeConfig.dtype,
        dtypeLabel: activeConfig.dtypeLabel,
      });
      return;
    }

    const t0 = performance.now();
    let ttftMs = null;
    let tokenCount = 0;
    let streamedText = "";
    const tokenTimestamps = [];

    const streamer = new TextStreamer(tokenizer, {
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

    const clampedMax = Math.max(1, Math.min(256, Number(maxNewTokens) || 64));
    const sampleOn = Boolean(doSample) && Number(temperature) > 0;
    const genArgs = {
      ...inputs,
      max_new_tokens: clampedMax,
      do_sample: sampleOn,
      repetition_penalty: Math.max(1.0, Math.min(1.5, Number(repetitionPenalty) || 1.08)),
      streamer,
    };
    if (sampleOn) {
      genArgs.temperature = Math.max(0.05, Math.min(2.0, Number(temperature) || 0.7));
      genArgs.top_p = Math.max(0.05, Math.min(1.0, Number(topP) || 0.9));
      genArgs.top_k = Math.max(1, Math.min(200, Math.round(Number(topK) || 50)));
    }
    if (stopper) {
      genArgs.stopping_criteria = [stopper];
    }

    const outputs = await model.generate(genArgs);

    let decodedText = streamedText;
    try {
      if (outputs && promptTokens > 0 && typeof tokenizer.batch_decode === "function") {
        const sliced = outputs.slice(null, [promptTokens, null]);
        const decoded = tokenizer.batch_decode(sliced, { skip_special_tokens: true });
        if (Array.isArray(decoded) && typeof decoded[0] === "string") {
          decodedText = decoded[0];
        }
      }
    } catch { /* keep streamed accumulator */ }

    const ms = Math.round(performance.now() - t0);
    post({
      type: "done",
      id,
      text: decodedText,
      ms,
      ttftMs: ttftMs ?? ms,
      tokens: tokenCount,
      promptTokens,
      tokenTimestamps,
      cancelled: Boolean(stopper?.interrupted),
      device: activeConfig.device,
      dtype: activeConfig.dtype,
      dtypeLabel: activeConfig.dtypeLabel,
    });
  } finally {
    if (activeRunId === id) {
      activeStopper = null;
      activeRunId = null;
    }
  }
}

async function nextTokenTopK({
  id,
  prompt = "",
  k = 12,
  temperature = 1.0,
  includeProbs = false,
  candidates = null,
}) {
  if (!model || !tokenizer || !activeConfig) {
    await ensureLoaded("auto", { emitReady: false });
  }
  const t0 = performance.now();
  const textPrompt = String(prompt ?? "");
  const inputs = tokenizer(textPrompt);
  const promptIds = Array.from(inputs.input_ids.data, Number);
  const promptTokenPieces = promptIds.map((tid) => ({
    id: tid,
    text: tokenizer.decode([tid]),
  }));

  const { logits } = await model(inputs);
  const dims = logits.dims; // [1, seq, 50368]
  const vocab = dims[dims.length - 1];
  const seq = dims.length === 3 ? dims[1] : 1;
  const row = logits.data.subarray((seq - 1) * vocab, seq * vocab);

  const needProbs = Boolean(includeProbs || (Array.isArray(candidates) && candidates.length > 0));
  const summary = computeTopKFromLogits(row, k, {
    temperature,
    decodeToken: (tid) => tokenizer.decode([tid]),
    includeProbs: needProbs,
  });

  let candidateScores = [];
  if (Array.isArray(candidates) && candidates.length > 0 && summary.probs) {
    candidateScores = candidates.map((word) => {
      const tid = firstWordTokenId(word);
      if (tid == null || tid >= vocab) {
        return { word: String(word), tokenId: null, logit: null, prob: 0 };
      }
      return {
        word: String(word),
        tokenId: tid,
        token: tokenizer.decode([tid]),
        logit: Number(row[tid]),
        prob: Number(summary.probs[tid]),
      };
    });
  }

  const ms = Math.round(performance.now() - t0);
  const payload = {
    type: "topk-result",
    id,
    prompt: textPrompt,
    promptTokens: promptIds.length,
    promptTokenPieces,
    tokens: summary.topK,
    entropyBits: summary.entropyBits,
    totalVocab: summary.totalVocab,
    candidateScores,
    ms,
    device: activeConfig.device,
    dtype: activeConfig.dtype,
    dtypeLabel: activeConfig.dtypeLabel,
  };

  if (includeProbs && summary.probs) {
    payload.probs = summary.probs;
    post(payload, [summary.probs.buffer]);
  } else {
    post(payload);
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
      await enqueueOp(() => ensureLoaded(data.backend || "auto", { emitReady: true }));
    } else if (type === "generate") {
      await enqueueOp(() => generate(data));
    } else if (type === "nextTokenTopK") {
      await enqueueOp(() => nextTokenTopK(data));
    } else if (type === "cancel") {
      if (activeStopper) {
        try {
          activeStopper.interrupt();
        } catch { /* ignore */ }
      }
    } else if (type === "dispose") {
      // Immediately invalidate any in-flight load and interrupt any streaming generation
      // before enqueuing final resource cleanup.
      loadEpoch += 1;
      if (activeStopper) {
        try {
          activeStopper.interrupt();
        } catch { /* ignore */ }
      }
      await enqueueOp(async () => {
        await disposeLoaded();
        post({ type: "disposed" });
      });
    }
  } catch (err) {
    // Suppress error messages from intentional epoch cancellations (dispose or superseding load).
    if (err?.cancelledByEpoch) return;
    post({ type: "error", id: data.id ?? null, message: String(err?.message || err) });
  }
});

import "../../lib/cos-worker-bridge.mjs";
