// SmolLM2-360M Base (HuggingFaceTB/SmolLM2-360M -> onnx-community/SmolLM2-360M-ONNX) Web Worker.
// Runs 360M LlamaForCausalLM base continuation strictly off the main thread via shared
// ../../lib/webai.js (@huggingface/transformers@3.7.5 on CPU WebAssembly).
//
// Strict lifecycle guarantees:
//   - Synchronous pre-enqueueOp() reqDisposeEpoch capture on every worker request.
//   - Single synchronous disposeEpoch/loadEpoch increment inside type === "dispose" ONLY.
//   - Strictly FIFO-serialized opQueue for all ONNX Runtime WASM calls.
//   - oldPipe.dispose?.() + oldPipe.model?.dispose?.() teardown on Release from memory.
//   - err.cancelledByEpoch / err.isDisposed suppression so intentional Release emits zero errors.

import { TRANSFORMERS_URL } from "../../lib/webai.js";
import {
  analyzeContinuationQuality,
  clampMaxNewTokens,
  clampRepetitionPenalty,
  clampTemperature,
  clampTopK,
  clampTopP,
  computeNextTokenDistribution,
  DEVICE,
  MAX_POSITION_EMBEDDINGS,
  MODEL_SIZE_MB,
  MODEL_TOTAL_BYTES,
  MODEL_VOCAB_SIZE,
  summarizeBpeTokens,
  WASM_DTYPE,
} from "./smollm2-base-core.mjs";

let pipelineFn = null;
let TextStreamerCtor = null;
let InterruptableCtor = null;
let pipe = null;
let loadPromise = null;
let activeStopper = null;
let activeRunId = 0;

// Separate loadEpoch and disposeEpoch counters guard every async boundary.
let loadEpoch = 0;
let disposeEpoch = 0;

// Strictly FIFO serialization queue for all Transformers.js WASM calls.
let opQueue = Promise.resolve();
const cancelledBatchIds = new Set();

function post(msg) {
  self.postMessage(msg);
}

function makeCancelledError(message = "Operation cancelled by dispose/reload epoch") {
  const err = new Error(message);
  err.cancelledByEpoch = true;
  err.isDisposed = true;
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

async function importWithRetry(url, attempts = 3) {
  let lastErr = null;
  for (let i = 0; i < attempts; i++) {
    try {
      return await import(url);
    } catch (err) {
      lastErr = err;
      if (i < attempts - 1) {
        await new Promise((r) => setTimeout(r, 700 * (i + 1)));
      }
    }
  }
  throw lastErr;
}

/** Coalesced pipeline loader using literal "onnx-community/SmolLM2-360M-ONNX". */
async function ensureLoaded(reqDisposeEpoch) {
  if (reqDisposeEpoch !== disposeEpoch) throw makeCancelledError();
  if (pipe) return;
  if (!loadPromise) {
    const myLoadEpoch = ++loadEpoch;
    const myDisposeEpoch = reqDisposeEpoch;
    loadPromise = (async () => {
      const mod = await importWithRetry(TRANSFORMERS_URL);
      assertEpoch(myLoadEpoch, myDisposeEpoch);
      mod.env.allowLocalModels = false;
      pipelineFn = mod.pipeline;
      TextStreamerCtor = mod.TextStreamer;
      InterruptableCtor = mod.InterruptableStoppingCriteria || null;

      const created = await pipelineFn("text-generation", "onnx-community/SmolLM2-360M-ONNX", {
        device: "wasm",
        dtype: "q8",
        progress_callback: (p) => {
          if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) return;
          postProgress(p);
        },
      });

      if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
        try {
          await created?.dispose?.();
          await created?.model?.dispose?.();
        } catch {
          // Ignore teardown errors on cancelled load.
        }
        throw makeCancelledError();
      }
      pipe = created;
    })().catch((err) => {
      if (myLoadEpoch === loadEpoch) {
        loadPromise = null;
        pipe = null;
      }
      throw err;
    });
  }
  await loadPromise;
  if (reqDisposeEpoch !== disposeEpoch || !pipe) throw makeCancelledError();
}

/** Extract real GPT2Tokenizer BPE token IDs, pieces, and non-finite NaN checks. */
export function inspectTokens(activePipe, text, maxPreview = 96) {
  const src = String(text ?? "");
  if (!src || !activePipe?.tokenizer) {
    return {
      count: 0,
      truncated: false,
      nanCount: 0,
      tokens: [],
      summary: summarizeBpeTokens([], src),
    };
  }
  const enc = activePipe.tokenizer(src, { truncation: false });
  const rawIds = enc?.input_ids?.data ? Array.from(enc.input_ids.data, Number) : [];
  let nanCount = 0;
  const cleanIds = rawIds.map((v) => {
    if (!Number.isFinite(v)) {
      nanCount += 1;
      return 0;
    }
    return v;
  });
  const count = cleanIds.length;
  const previewIds = maxPreview > 0 ? cleanIds.slice(0, maxPreview) : [];

  let pieces = [];
  if (previewIds.length > 0) {
    try {
      if (typeof activePipe.tokenizer.model?.convert_ids_to_tokens === "function") {
        pieces = activePipe.tokenizer.model.convert_ids_to_tokens(previewIds);
      } else if (typeof activePipe.tokenizer.convert_ids_to_tokens === "function") {
        pieces = activePipe.tokenizer.convert_ids_to_tokens(previewIds);
      }
    } catch {
      pieces = [];
    }
  }

  const tokens = previewIds.map((id, idx) => {
    let piece = pieces[idx];
    if (piece == null) {
      try {
        piece = activePipe.tokenizer.decode([id], { skip_special_tokens: false });
      } catch {
        piece = `#${id}`;
      }
    }
    return { id, piece: String(piece) };
  });

  const summary = summarizeBpeTokens(tokens, src);
  return {
    count,
    truncated: count > MAX_POSITION_EMBEDDINGS,
    nanCount,
    tokens,
    summary,
  };
}

/** Run one real forward pass over the prompt to compute exact next-token probabilities, entropy, and perplexity. */
export async function inspectNextTokenLogits(activePipe, prompt, k = 12) {
  const src = String(prompt ?? "");
  if (!src || !activePipe?.tokenizer || !activePipe?.model) {
    return {
      vocabSize: MODEL_VOCAB_SIZE,
      nanCount: 0,
      entropyBits: 0,
      perplexity: 1,
      top1Margin: 0,
      topTokens: [],
      ms: 0,
    };
  }
  const t0 = performance.now();
  const enc = activePipe.tokenizer(src, { truncation: true, max_length: 1024 });
  const out = await activePipe.model(enc);
  const logits = out?.logits;
  const dims = logits?.dims || [];
  const vocab = Number(dims[dims.length - 1] || MODEL_VOCAB_SIZE);
  const seq = Number(dims[dims.length - 2] || 1);
  const start = Math.max(0, (seq - 1) * vocab);
  const slice = logits?.data ? logits.data.subarray(start, start + vocab) : [];
  const dist = computeNextTokenDistribution(
    slice,
    (id) => activePipe.tokenizer.decode([id], { skip_special_tokens: false }),
    k,
  );
  const ms = Math.round((performance.now() - t0) * 10) / 10;
  return { ...dist, ms: Number.isFinite(ms) ? ms : 0 };
}

/** Run one base-LLM continuation pass with streaming, truncation telemetry, and NaN accounting. */
async function runSingleGeneration(
  promptText,
  opts,
  myLoadEpoch,
  myDisposeEpoch,
  runId = 0,
  onStream = null,
) {
  assertEpoch(myLoadEpoch, myDisposeEpoch);
  const prompt = String(promptText ?? "");
  if (!prompt.trim()) {
    return {
      prompt: "",
      continuation: "",
      inTokens: 0,
      outTokens: 0,
      ms: 0,
      firstTokenMs: null,
      tokPerSec: 0,
      inputTruncated: false,
      outputTruncated: false,
      nanCount: 0,
      tokens: [],
      tokenSummary: summarizeBpeTokens([], ""),
      quality: analyzeContinuationQuality(""),
    };
  }

  const maxNewTokens = clampMaxNewTokens(opts?.maxNewTokens);
  const doSample = Boolean(opts?.doSample);
  const temperature = clampTemperature(opts?.temperature);
  const topK = clampTopK(opts?.topK);
  const topP = clampTopP(opts?.topP);
  const repetitionPenalty = clampRepetitionPenalty(opts?.repetitionPenalty);
  const includeTokens = opts?.includeTokens !== false;

  const tokInfo = inspectTokens(pipe, prompt, includeTokens ? 96 : 0);

  let genTokenIds = 0;
  let streamed = "";
  let firstTokenMs = null;
  const t0 = performance.now();

  const stopper = InterruptableCtor ? new InterruptableCtor() : null;
  activeStopper = stopper;
  activeRunId = runId;

  const genOpts = {
    max_new_tokens: maxNewTokens,
    do_sample: doSample,
    repetition_penalty: repetitionPenalty,
    return_full_text: false,
    ...(doSample ? { temperature, top_k: topK, top_p: topP } : {}),
    ...(stopper ? { stopping_criteria: stopper } : {}),
  };

  if (TextStreamerCtor) {
    genOpts.streamer = new TextStreamerCtor(pipe.tokenizer, {
      skip_prompt: true,
      skip_special_tokens: true,
      token_callback_function: (ids) => {
        genTokenIds += Array.isArray(ids) ? ids.length : 1;
        if (firstTokenMs === null) firstTokenMs = performance.now() - t0;
      },
      callback_function: (chunk) => {
        if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) return;
        streamed += chunk;
        onStream?.({ chunk, text: streamed, tokens: genTokenIds, tMs: performance.now() - t0 });
      },
    });
  }

  let out;
  try {
    out = await pipe(prompt, genOpts);
  } finally {
    if (activeStopper === stopper) activeStopper = null;
    if (activeRunId === runId) activeRunId = 0;
  }

  const ms = Math.round((performance.now() - t0) * 10) / 10;
  assertEpoch(myLoadEpoch, myDisposeEpoch);

  const continuation = String(out?.[0]?.generated_text ?? streamed);
  const outTokInfo = inspectTokens(pipe, continuation, 0);
  const outTokens = genTokenIds > 0 ? genTokenIds : outTokInfo.count;
  const outputTruncated = outTokens >= maxNewTokens;
  const tokPerSec = ms > 0 ? Math.round((outTokens / (ms / 1000)) * 10) / 10 : 0;

  let nanCount = tokInfo.nanCount + outTokInfo.nanCount;
  if (!Number.isFinite(ms)) nanCount += 1;
  if (!Number.isFinite(tokInfo.count) || !Number.isFinite(outTokens)) nanCount += 1;

  return {
    prompt,
    continuation,
    inTokens: tokInfo.count,
    outTokens,
    ms,
    firstTokenMs: firstTokenMs === null ? null : Math.round(firstTokenMs),
    tokPerSec: Number.isFinite(tokPerSec) ? tokPerSec : 0,
    inputTruncated: tokInfo.truncated,
    outputTruncated,
    nanCount,
    tokens: includeTokens ? tokInfo.tokens : [],
    tokenSummary: tokInfo.summary,
    quality: analyzeContinuationQuality(continuation),
  };
}

async function handleGenerate(id, payload, reqDisposeEpoch) {
  await ensureLoaded(reqDisposeEpoch);
  const myLoadEpoch = loadEpoch;
  assertEpoch(myLoadEpoch, reqDisposeEpoch);

  const prompt = String(payload?.prompt ?? "");
  if (!prompt.trim()) throw new Error("Enter a prompt prefix for SmolLM2-360M to continue.");

  const includeLogits = payload?.includeLogits !== false;
  let logitsDist = null;
  if (includeLogits) {
    logitsDist = await inspectNextTokenLogits(pipe, prompt, Number(payload?.topLogitK) || 12);
    assertEpoch(myLoadEpoch, reqDisposeEpoch);
  }

  const res = await runSingleGeneration(
    prompt,
    payload,
    myLoadEpoch,
    reqDisposeEpoch,
    id,
    (ev) => post({ type: "stream", id, ...ev }),
  );
  assertEpoch(myLoadEpoch, reqDisposeEpoch);

  const nanCount = res.nanCount + (logitsDist?.nanCount || 0);
  post({
    type: "result",
    mode: "generate",
    id,
    ...res,
    logits: logitsDist,
    nanCount,
    device: DEVICE,
    dtype: WASM_DTYPE,
  });
}

async function handleInspectLogits(id, payload, reqDisposeEpoch) {
  await ensureLoaded(reqDisposeEpoch);
  const myLoadEpoch = loadEpoch;
  assertEpoch(myLoadEpoch, reqDisposeEpoch);

  const prompt = String(payload?.prompt ?? "");
  if (!prompt.trim()) throw new Error("Enter a prompt to inspect next-token probabilities.");

  const tokInfo = inspectTokens(pipe, prompt, 96);
  const logitsDist = await inspectNextTokenLogits(pipe, prompt, Number(payload?.k) || 12);
  assertEpoch(myLoadEpoch, reqDisposeEpoch);

  post({
    type: "result",
    mode: "inspectLogits",
    id,
    prompt,
    tokens: tokInfo.tokens,
    inTokens: tokInfo.count,
    tokenSummary: tokInfo.summary,
    logits: logitsDist,
    nanCount: tokInfo.nanCount + logitsDist.nanCount,
    device: DEVICE,
    dtype: WASM_DTYPE,
  });
}

async function handleCompareSampling(id, payload, reqDisposeEpoch) {
  await ensureLoaded(reqDisposeEpoch);
  const myLoadEpoch = loadEpoch;
  assertEpoch(myLoadEpoch, reqDisposeEpoch);

  const prompt = String(payload?.prompt ?? "");
  if (!prompt.trim()) throw new Error("Enter a prompt prefix to compare sampling modes.");

  const maxNewTokens = clampMaxNewTokens(payload?.maxNewTokens ?? 48);
  const configs = [
    {
      key: "greedy",
      label: "Greedy (do_sample=false)",
      doSample: false,
      temperature: 0.2,
      topK: 40,
      topP: 0.9,
      repetitionPenalty: 1.12,
    },
    {
      key: "focused",
      label: "Focused (T=0.4 · K=40 · P=0.9)",
      doSample: true,
      temperature: 0.4,
      topK: 40,
      topP: 0.9,
      repetitionPenalty: 1.12,
    },
    {
      key: "creative",
      label: "Creative (T=1.0 · K=60 · P=0.95)",
      doSample: true,
      temperature: 1.0,
      topK: 60,
      topP: 0.95,
      repetitionPenalty: 1.12,
    },
  ];

  const logitsDist = await inspectNextTokenLogits(pipe, prompt, 10);
  const runs = [];
  let nanCount = logitsDist.nanCount;

  for (const cfg of configs) {
    assertEpoch(myLoadEpoch, reqDisposeEpoch);
    const res = await runSingleGeneration(
      prompt,
      { ...cfg, maxNewTokens, includeTokens: cfg.key === "greedy" },
      myLoadEpoch,
      reqDisposeEpoch,
      id,
    );
    nanCount += res.nanCount;
    runs.push({ ...cfg, ...res });
  }

  post({
    type: "result",
    mode: "compareSampling",
    id,
    prompt,
    inTokens: runs[0]?.inTokens ?? 0,
    tokens: runs[0]?.tokens ?? [],
    logits: logitsDist,
    runs,
    nanCount,
    device: DEVICE,
    dtype: WASM_DTYPE,
  });
}

async function handleAblatePairs(id, payload, reqDisposeEpoch) {
  await ensureLoaded(reqDisposeEpoch);
  const myLoadEpoch = loadEpoch;
  assertEpoch(myLoadEpoch, reqDisposeEpoch);

  const promptA = String(payload?.promptA ?? "").trim();
  const promptB = String(payload?.promptB ?? "").trim();
  if (!promptA || !promptB) throw new Error("Both Arm A and Arm B prompts are required.");

  const maxNewTokens = clampMaxNewTokens(payload?.maxNewTokens ?? 40);
  const logitsA = await inspectNextTokenLogits(pipe, promptA, 8);
  assertEpoch(myLoadEpoch, reqDisposeEpoch);
  const armA = await runSingleGeneration(
    promptA,
    { maxNewTokens, doSample: false, repetitionPenalty: 1.12, includeTokens: true },
    myLoadEpoch,
    reqDisposeEpoch,
    id,
  );
  assertEpoch(myLoadEpoch, reqDisposeEpoch);

  const logitsB = await inspectNextTokenLogits(pipe, promptB, 8);
  assertEpoch(myLoadEpoch, reqDisposeEpoch);
  const armB = await runSingleGeneration(
    promptB,
    { maxNewTokens, doSample: false, repetitionPenalty: 1.12, includeTokens: true },
    myLoadEpoch,
    reqDisposeEpoch,
    id,
  );
  assertEpoch(myLoadEpoch, reqDisposeEpoch);

  post({
    type: "result",
    mode: "ablatePairs",
    id,
    armA: { ...armA, logits: logitsA },
    armB: { ...armB, logits: logitsB },
    nanCount: armA.nanCount + armB.nanCount + logitsA.nanCount + logitsB.nanCount,
    device: DEVICE,
    dtype: WASM_DTYPE,
  });
}

async function handleGenerateBatch(id, payload, reqDisposeEpoch) {
  await ensureLoaded(reqDisposeEpoch);
  const myLoadEpoch = loadEpoch;
  assertEpoch(myLoadEpoch, reqDisposeEpoch);

  const items = Array.isArray(payload?.items) ? payload.items : [];
  if (!items.length) throw new Error("No batch items to process.");

  const maxNewTokens = clampMaxNewTokens(payload?.maxNewTokens ?? 32);
  const doSample = Boolean(payload?.doSample);
  const temperature = clampTemperature(payload?.temperature ?? 0.3);
  const repetitionPenalty = clampRepetitionPenalty(payload?.repetitionPenalty ?? 1.12);

  const results = [];
  let totalInTokens = 0;
  let totalOutTokens = 0;
  let totalMs = 0;
  let nanCount = 0;
  let cancelled = false;

  for (let i = 0; i < items.length; i++) {
    assertEpoch(myLoadEpoch, reqDisposeEpoch);
    if (cancelledBatchIds.has(id)) {
      cancelled = true;
      break;
    }

    const itemPrompt = String(items[i] ?? "");
    const res = await runSingleGeneration(
      itemPrompt,
      {
        maxNewTokens,
        doSample,
        temperature,
        topK: 40,
        topP: 0.9,
        repetitionPenalty,
        includeTokens: false,
      },
      myLoadEpoch,
      reqDisposeEpoch,
      id,
    );
    assertEpoch(myLoadEpoch, reqDisposeEpoch);

    results.push({
      index: i + 1,
      continuation: res.continuation,
      inTokens: res.inTokens,
      outTokens: res.outTokens,
      ms: res.ms,
      quality: res.quality,
      nanCount: res.nanCount,
    });

    totalInTokens += res.inTokens;
    totalOutTokens += res.outTokens;
    totalMs += res.ms;
    nanCount += res.nanCount;

    post({
      type: "batchProgress",
      id,
      step: i + 1,
      total: items.length,
      continuation: res.continuation,
      ms: res.ms,
    });

    if (cancelledBatchIds.has(id)) {
      cancelled = true;
      break;
    }

    // Yield between items so worker cancel/dispose messages dequeue cleanly.
    await new Promise((r) => setTimeout(r, 0));
  }

  cancelledBatchIds.delete(id);
  const tokPerSec = totalMs > 0 ? Math.round((totalOutTokens / (totalMs / 1000)) * 10) / 10 : 0;

  post({
    type: "result",
    mode: "generateBatch",
    id,
    results,
    completed: results.length,
    total: items.length,
    totalInTokens,
    totalOutTokens,
    totalMs: Math.round(totalMs * 10) / 10,
    tokPerSec: Number.isFinite(tokPerSec) ? tokPerSec : 0,
    nanCount,
    cancelled,
    device: DEVICE,
    dtype: WASM_DTYPE,
  });
}

async function disposeLoaded() {
  const prev = pipe;
  pipe = null;
  loadPromise = null;
  activeStopper = null;
  activeRunId = 0;
  if (prev) {
    try {
      await prev.dispose?.();
    } catch {
      // Ignore pipeline disposal errors on Release.
    }
    try {
      await prev.model?.dispose?.();
    } catch {
      // Ignore model disposal errors on Release.
    }
  }
}

self.addEventListener("message", async (e) => {
  const data = e.data || {};
  const { type, id } = data;
  // Capture disposeEpoch synchronously BEFORE enqueueOp so a later dispose invalidates queued ops immediately.
  const reqDisposeEpoch = disposeEpoch;

  try {
    if (type === "dispose") {
      disposeEpoch += 1;
      loadEpoch += 1;
      cancelledBatchIds.clear();
      try {
        activeStopper?.interrupt?.();
      } catch {
        // Ignore interrupt error during dispose.
      }
      await enqueueOp(async () => {
        await disposeLoaded();
        post({ type: "disposed" });
      });
      return;
    }

    if (type === "stop") {
      try {
        activeStopper?.interrupt?.();
      } catch {
        // Ignore interrupt error.
      }
      return;
    }

    if (type === "cancel") {
      if (id != null) {
        cancelledBatchIds.add(id);
        if (activeRunId === id) {
          try {
            activeStopper?.interrupt?.();
          } catch {
            // Ignore interrupt error.
          }
        }
      }
      return;
    }

    if (type === "load") {
      await enqueueOp(async () => {
        await ensureLoaded(reqDisposeEpoch);
        assertEpoch(loadEpoch, reqDisposeEpoch);
        post({
          type: "ready",
          device: DEVICE,
          dtype: WASM_DTYPE,
          sizeMB: MODEL_SIZE_MB,
          totalBytes: MODEL_TOTAL_BYTES,
          vocabSize: MODEL_VOCAB_SIZE,
          maxLength: MAX_POSITION_EMBEDDINGS,
        });
      });
    } else if (type === "generate") {
      await enqueueOp(() => handleGenerate(id, data.payload, reqDisposeEpoch));
    } else if (type === "inspectLogits") {
      await enqueueOp(() => handleInspectLogits(id, data.payload, reqDisposeEpoch));
    } else if (type === "compareSampling") {
      await enqueueOp(() => handleCompareSampling(id, data.payload, reqDisposeEpoch));
    } else if (type === "ablatePairs") {
      await enqueueOp(() => handleAblatePairs(id, data.payload, reqDisposeEpoch));
    } else if (type === "generateBatch") {
      await enqueueOp(() => handleGenerateBatch(id, data.payload, reqDisposeEpoch));
    }
  } catch (err) {
    if (err?.cancelledByEpoch || err?.isDisposed) return;
    post({
      type: "error",
      id: id ?? null,
      message: String(err?.message ?? err),
    });
  }
});
