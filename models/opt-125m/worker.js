// Meta OPT-125M (facebook/opt-125m -> Xenova/opt-125m) Web Worker.
// Off-main-thread causal text generation, TextStreamer token streaming, byte-level BPE inspection,
// and next-token logit/entropy/branching diagnostics via shared ../../lib/webai.js
// (@huggingface/transformers@3.7.5 on CPU WASM q4: onnx/model_q4.onnx 406.08 MB + tokenizer/config
// = 408.19 MB total; q8/int8/uint8/decoder_model_merged_quantized fail in ORT-Web at
// /decoder/layers.0/fc1/Gemm_MatMul_quant Compute MatMul dimension mismatch).
//
// Strict lifecycle guarantees:
//   - Synchronous reqDispose capture BEFORE enqueueOp() on every worker request.
//   - Single synchronous disposeEpoch increment inside type === "dispose" ONLY (plus loadEpoch bump).
//   - Strictly FIFO-serialized opQueue for all ONNX Runtime WASM operations.
//   - cancelledByEpoch suppression so intentional Release from memory emits zero spurious errors.

import { TRANSFORMERS_URL } from "../../lib/webai.js";
import {
  analyzeRepetition,
  clampMaxNewTokens,
  clampRepetitionPenalty,
  clampTemperature,
  clampTopK,
  classifyBpePieces,
  computeTokenStats,
  computeTopKFromLogits,
  DEVICE,
  DTYPE,
  FFN_DIM,
  HIDDEN_SIZE,
  MAX_POSITION_EMBEDDINGS,
  MODEL_SIZE_MB,
  NUM_HEADS,
  NUM_LAYERS,
  VOCAB_SIZE,
} from "./opt-core.mjs";

let modRef = null;
let pipe = null;
let loadPromise = null;
let activeStopper = null;
let activeRunId = null;

// Separate loadEpoch and disposeEpoch counters guard every async boundary.
let loadEpoch = 0;
let disposeEpoch = 0;

// Strictly FIFO serialization queue for all Transformers.js WASM operations.
let opQueue = Promise.resolve();
let activeBatchJobId = 0;
const cancelledBatchIds = new Set();

function post(msg) {
  self.postMessage(msg);
}

function makeCancelledError(message = "Operation cancelled by dispose/reload epoch") {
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

/** Coalesced pipeline loader using literal "Xenova/opt-125m" (q4 WASM via lib/webai.js). */
async function ensureLoaded(reqDispose) {
  if (reqDispose !== disposeEpoch) throw makeCancelledError();
  if (pipe) return;
  if (!loadPromise) {
    const myLoadEpoch = ++loadEpoch;
    const myDisposeEpoch = reqDispose;
    loadPromise = (async () => {
      const mod = await importWithRetry(TRANSFORMERS_URL);
      assertEpoch(myLoadEpoch, myDisposeEpoch);
      mod.env.allowLocalModels = false;
      modRef = mod;

      const created = await mod.pipeline("text-generation", "Xenova/opt-125m", {
        device: "wasm",
        dtype: "q4",
        progress_callback: (p) => {
          if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) return;
          postProgress(p);
        },
      });

      if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
        try {
          await created?.dispose?.();
        } catch {
          // Ignore teardown error on cancelled load.
        }
        try {
          await created?.model?.dispose?.();
        } catch {
          // Ignore model teardown error on cancelled load.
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
  if (reqDispose !== disposeEpoch || !pipe) throw makeCancelledError();
}

function getRawTokensForIds(tok, ids) {
  try {
    if (typeof tok?.model?.convert_ids_to_tokens === "function") {
      return tok.model.convert_ids_to_tokens(ids);
    }
    if (typeof tok?.convert_ids_to_tokens === "function") {
      return tok.convert_ids_to_tokens(ids);
    }
  } catch {
    // Fall back to per-id decode below.
  }
  return ids.map((tid) => tok.decode([tid], { skip_special_tokens: false }));
}

function inspectBpeBreakdown(activePipe, fullText, promptTokenCount = 0, maxTokens = 160) {
  const tok = activePipe?.tokenizer;
  if (!tok || !String(fullText ?? "")) {
    return {
      bpe: classifyBpePieces([], [], [], 0),
      totalIds: 0,
      nanCount: 0,
      truncatedPreview: false,
    };
  }
  // Include OPT's </s> BOS token when inspecting full input sequence so ID 2 is visible.
  const enc = tok(String(fullText), { add_special_tokens: true, truncation: false });
  const rawIds = enc?.input_ids?.data ? Array.from(enc.input_ids.data, Number) : [];
  let nanCount = 0;
  const cleanIds = rawIds.map((v) => {
    if (!Number.isFinite(v)) {
      nanCount += 1;
      return 0;
    }
    return v;
  });
  const sliced = cleanIds.slice(0, maxTokens);
  const rawPieces = getRawTokensForIds(tok, sliced);
  const decodedPieces = sliced.map((tid) => tok.decode([tid], { skip_special_tokens: false }));
  const bpe = classifyBpePieces(rawPieces, sliced, decodedPieces, promptTokenCount);
  return {
    bpe,
    totalIds: cleanIds.length,
    nanCount,
    truncatedPreview: cleanIds.length > maxTokens,
  };
}

async function computeNextTokenLogits(activePipe, prompt, k = 10, temperature = 1.0) {
  const tok = activePipe.tokenizer;
  const model = activePipe.model;
  const src = String(prompt ?? "");
  if (!src) {
    return {
      promptTokens: 0,
      topK: [],
      entropyBits: 0,
      branchingFactor: 1,
      totalVocab: VOCAB_SIZE,
      nanCount: 0,
      forwardMs: 0,
    };
  }
  const inputs = tok(src, { truncation: true, max_length: MAX_POSITION_EMBEDDINGS });
  const promptIds = inputs?.input_ids?.data ? Array.from(inputs.input_ids.data, Number) : [];
  let nanCount = 0;
  for (const v of promptIds) {
    if (!Number.isFinite(v)) nanCount += 1;
  }

  const t0 = performance.now();
  const { logits } = await model(inputs);
  const forwardMs = Math.max(1, Math.round(performance.now() - t0));
  const dims = logits?.dims || [1, 1, VOCAB_SIZE];
  const vocab = dims[dims.length - 1] || VOCAB_SIZE;
  const seq = dims.length === 3 ? dims[1] : 1;
  const row = logits.data.subarray((seq - 1) * vocab, seq * vocab);

  const summary = computeTopKFromLogits(row, k, {
    temperature: temperature > 0 ? temperature : 1.0,
    decodeToken: (tid) => tok.decode([tid], { skip_special_tokens: false }),
    formatPiece: (tid) => {
      const arr = getRawTokensForIds(tok, [tid]);
      return arr?.[0] ?? tok.decode([tid], { skip_special_tokens: false });
    },
    includeProbs: false,
  });

  return {
    promptTokens: promptIds.length,
    topK: summary.topK,
    entropyBits: summary.entropyBits,
    branchingFactor: summary.branchingFactor,
    totalVocab: summary.totalVocab,
    nanCount: nanCount + summary.nanCount,
    forwardMs,
  };
}

async function runSingleGeneration({
  id,
  prompt,
  maxNewTokens,
  temperature,
  topK,
  repetitionPenalty,
  streamTokens = false,
  includeNextToken = false,
  myLoadEpoch,
  myDisposeEpoch,
}) {
  const srcPrompt = String(prompt ?? "");
  const maxTokens = clampMaxNewTokens(maxNewTokens);
  const temp = clampTemperature(temperature);
  const k = clampTopK(topK);
  const repPen = clampRepetitionPenalty(repetitionPenalty);
  const doSample = temp > 0;

  if (!srcPrompt) {
    return {
      prompt: "",
      continuation: "",
      promptTokens: 0,
      outTokens: 0,
      ms: 0,
      ttftMs: null,
      tokensPerSec: 0,
      decodeTokensPerSec: 0,
      nanCount: 0,
      temperature: temp,
      topK: k,
      repetitionPenalty: repPen,
      doSample,
      bpe: classifyBpePieces([], [], [], 0),
      nextToken: null,
      repetition: analyzeRepetition(""),
      cancelled: false,
    };
  }

  const promptEnc = pipe.tokenizer(srcPrompt, {
    add_special_tokens: true,
    truncation: true,
    max_length: MAX_POSITION_EMBEDDINGS,
  });
  const promptIds = promptEnc?.input_ids?.data ? Array.from(promptEnc.input_ids.data, Number) : [];
  let nanCount = 0;
  for (const tid of promptIds) {
    if (!Number.isFinite(tid)) nanCount += 1;
  }

  let nextToken = null;
  if (includeNextToken) {
    nextToken = await computeNextTokenLogits(pipe, srcPrompt, 10, temp > 0 ? temp : 1.0);
    assertEpoch(myLoadEpoch, myDisposeEpoch);
    nanCount += nextToken.nanCount;
  }

  const { TextStreamer, InterruptableStoppingCriteria } = modRef;
  const stopper = typeof InterruptableStoppingCriteria === "function"
    ? new InterruptableStoppingCriteria()
    : null;
  activeStopper = stopper;
  activeRunId = id;

  const t0 = performance.now();
  let ttftMs = null;
  let tokenCount = 0;
  const tokenTimestamps = [];

  try {
    const streamer = streamTokens
      ? new TextStreamer(pipe.tokenizer, {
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
          if (!chunk || myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) return;
          post({
            type: "token",
            id,
            chunk,
            tokens: tokenCount,
            t: Math.round(performance.now() - t0),
            ttftMs,
          });
        },
      })
      : undefined;

    const genOpts = {
      max_new_tokens: maxTokens,
      do_sample: doSample,
      repetition_penalty: repPen,
      return_full_text: false,
      ...(doSample ? { temperature: Math.max(0.05, temp), top_k: k } : {}),
      ...(streamer ? { streamer } : {}),
      ...(stopper ? { stopping_criteria: [stopper] } : {}),
    };

    const out = await pipe(srcPrompt, genOpts);
    assertEpoch(myLoadEpoch, myDisposeEpoch);

    const ms = Math.max(1, Math.round(performance.now() - t0));
    const continuation = String(out?.[0]?.generated_text ?? "");
    const genInspect = inspectBpeBreakdown(pipe, srcPrompt + continuation, promptIds.length, 160);
    nanCount += genInspect.nanCount;

    if (tokenCount === 0 && continuation) {
      const genOnly = pipe.tokenizer(continuation, { add_special_tokens: false });
      tokenCount = genOnly?.input_ids?.data?.length ?? 0;
    }

    const stats = computeTokenStats({
      tokenCount,
      ttftMs: ttftMs ?? ms,
      totalMs: ms,
      tokenTimestamps,
    });

    if (!Number.isFinite(stats.ms) || !Number.isFinite(stats.tokensPerSec)) {
      nanCount += 1;
    }

    return {
      prompt: srcPrompt,
      continuation,
      promptTokens: promptIds.length,
      outTokens: stats.tokens,
      ms: stats.ms,
      ttftMs: stats.ttftMs,
      tokensPerSec: stats.tokensPerSec,
      decodeTokensPerSec: stats.decodeTokensPerSec,
      medianItlMs: stats.medianItlMs,
      nanCount,
      temperature: temp,
      topK: k,
      repetitionPenalty: repPen,
      doSample,
      bpe: genInspect.bpe,
      totalContextTokens: genInspect.totalIds,
      truncatedPreview: genInspect.truncatedPreview,
      nextToken,
      repetition: analyzeRepetition(continuation),
      cancelled: Boolean(stopper?.interrupted),
    };
  } finally {
    if (activeRunId === id) {
      activeStopper = null;
      activeRunId = null;
    }
  }
}

async function handleGenerate(id, payload, reqDispose) {
  await ensureLoaded(reqDispose);
  const myLoadEpoch = loadEpoch;
  assertEpoch(myLoadEpoch, reqDispose);

  const res = await runSingleGeneration({
    id,
    prompt: payload?.prompt ?? "",
    maxNewTokens: payload?.maxNewTokens ?? 40,
    temperature: payload?.temperature ?? 0.7,
    topK: payload?.topK ?? 40,
    repetitionPenalty: payload?.repetitionPenalty ?? 1.15,
    streamTokens: true,
    includeNextToken: payload?.includeNextToken !== false,
    myLoadEpoch,
    myDisposeEpoch: reqDispose,
  });

  post({
    type: "done",
    id,
    ...res,
    device: DEVICE,
    dtype: DTYPE,
  });
}

async function handleNextTokenTopK(id, payload, reqDispose) {
  await ensureLoaded(reqDispose);
  const myLoadEpoch = loadEpoch;
  assertEpoch(myLoadEpoch, reqDispose);

  const prompt = String(payload?.prompt ?? "");
  const k = Math.max(1, Math.min(24, Number(payload?.k) || 10));
  const temperature = clampTemperature(payload?.temperature ?? 1.0);
  const nextToken = await computeNextTokenLogits(
    pipe,
    prompt,
    k,
    temperature > 0 ? temperature : 1.0,
  );
  assertEpoch(myLoadEpoch, reqDispose);

  const bpe = inspectBpeBreakdown(pipe, prompt, nextToken.promptTokens, 96);
  post({
    type: "topkResult",
    id,
    prompt,
    promptTokens: nextToken.promptTokens,
    tokens: nextToken.topK,
    entropyBits: nextToken.entropyBits,
    branchingFactor: nextToken.branchingFactor,
    totalVocab: nextToken.totalVocab,
    nanCount: nextToken.nanCount + bpe.nanCount,
    ms: nextToken.forwardMs,
    bpe: bpe.bpe,
    device: DEVICE,
    dtype: DTYPE,
  });
}

async function handleCompareDecoding(id, payload, reqDispose) {
  await ensureLoaded(reqDispose);
  const myLoadEpoch = loadEpoch;
  assertEpoch(myLoadEpoch, reqDispose);

  const prompt = String(payload?.prompt ?? "");
  const maxNewTokens = clampMaxNewTokens(payload?.maxNewTokens ?? 32);
  const repetitionPenalty = clampRepetitionPenalty(payload?.repetitionPenalty ?? 1.15);
  const configs = Array.isArray(payload?.configs) && payload.configs.length ? payload.configs : [
    {
      id: "greedy",
      label: "Greedy (T=0, pen=1.0)",
      temperature: 0,
      topK: 1,
      repetitionPenalty: 1.0,
    },
    {
      id: "greedy-pen",
      label: `Greedy + Penalty (T=0, pen=${repetitionPenalty.toFixed(2)})`,
      temperature: 0,
      topK: 1,
      repetitionPenalty,
    },
    {
      id: "balanced",
      label: `Top-K Balanced (T=0.7, k=40, pen=${repetitionPenalty.toFixed(2)})`,
      temperature: 0.7,
      topK: 40,
      repetitionPenalty,
    },
    {
      id: "creative",
      label: "Creative (T=1.2, k=80, pen=1.10)",
      temperature: 1.2,
      topK: 80,
      repetitionPenalty: 1.1,
    },
  ];

  const t0 = performance.now();
  const runs = [];
  let nanCount = 0;

  for (let i = 0; i < configs.length; i++) {
    assertEpoch(myLoadEpoch, reqDispose);
    if (cancelledBatchIds.has(id)) {
      cancelledBatchIds.delete(id);
      post({
        type: "compareDecodingResult",
        id,
        prompt,
        runs,
        nanCount,
        ms: Math.max(1, Math.round(performance.now() - t0)),
        cancelled: true,
        device: DEVICE,
        dtype: DTYPE,
      });
      return;
    }
    const cfg = configs[i];
    const res = await runSingleGeneration({
      id,
      prompt,
      maxNewTokens,
      temperature: cfg.temperature,
      topK: cfg.topK,
      repetitionPenalty: cfg.repetitionPenalty ?? repetitionPenalty,
      streamTokens: false,
      includeNextToken: i === 0,
      myLoadEpoch,
      myDisposeEpoch: reqDispose,
    });
    nanCount += res.nanCount;
    runs.push({
      id: cfg.id,
      label: cfg.label,
      temperature: res.temperature,
      topK: res.topK,
      repetitionPenalty: res.repetitionPenalty,
      doSample: res.doSample,
      continuation: res.continuation,
      outTokens: res.outTokens,
      ms: res.ms,
      tokensPerSec: res.tokensPerSec,
      nanCount: res.nanCount,
      repetition: res.repetition,
      nextToken: res.nextToken,
    });
    post({
      type: "step",
      id,
      done: i + 1,
      total: configs.length,
      stepLabel: cfg.label,
    });
  }

  post({
    type: "compareDecodingResult",
    id,
    prompt,
    runs,
    nanCount,
    ms: Math.max(1, Math.round(performance.now() - t0)),
    cancelled: false,
    device: DEVICE,
    dtype: DTYPE,
  });
}

async function handleCompareContextPair(id, payload, reqDispose) {
  await ensureLoaded(reqDispose);
  const myLoadEpoch = loadEpoch;
  assertEpoch(myLoadEpoch, reqDispose);

  const shortPrompt = String(payload?.shortPrompt ?? "");
  const richPrompt = String(payload?.richPrompt ?? "");
  const maxNewTokens = clampMaxNewTokens(payload?.maxNewTokens ?? 28);
  const temperature = clampTemperature(payload?.temperature ?? 0.6);
  const topK = clampTopK(payload?.topK ?? 40);

  const t0 = performance.now();
  const shortRes = await runSingleGeneration({
    id,
    prompt: shortPrompt,
    maxNewTokens,
    temperature,
    topK,
    repetitionPenalty: 1.15,
    streamTokens: false,
    includeNextToken: true,
    myLoadEpoch,
    myDisposeEpoch: reqDispose,
  });
  assertEpoch(myLoadEpoch, reqDispose);
  post({ type: "step", id, done: 1, total: 2, stepLabel: "Short prefix" });

  const richRes = await runSingleGeneration({
    id,
    prompt: richPrompt,
    maxNewTokens,
    temperature,
    topK,
    repetitionPenalty: 1.15,
    streamTokens: false,
    includeNextToken: true,
    myLoadEpoch,
    myDisposeEpoch: reqDispose,
  });
  assertEpoch(myLoadEpoch, reqDispose);
  post({ type: "step", id, done: 2, total: 2, stepLabel: "Rich context" });

  const totalNan = shortRes.nanCount + richRes.nanCount;
  post({
    type: "compareContextResult",
    id,
    shortResult: shortRes,
    richResult: richRes,
    nanCount: totalNan,
    ms: Math.max(1, Math.round(performance.now() - t0)),
    device: DEVICE,
    dtype: DTYPE,
  });
}

async function handleGenerateBatch(id, payload, reqDispose) {
  await ensureLoaded(reqDispose);
  const myLoadEpoch = loadEpoch;
  assertEpoch(myLoadEpoch, reqDispose);

  const items = Array.isArray(payload?.items) ? payload.items : [];
  const maxNewTokens = clampMaxNewTokens(payload?.maxNewTokens ?? 28);
  const temperature = clampTemperature(payload?.temperature ?? 0.7);
  const topK = clampTopK(payload?.topK ?? 40);
  const repetitionPenalty = clampRepetitionPenalty(payload?.repetitionPenalty ?? 1.15);

  const t0 = performance.now();
  const results = [];
  let totalInTokens = 0;
  let totalOutTokens = 0;
  let nanCount = 0;
  let cancelled = false;

  for (let i = 0; i < items.length; i++) {
    assertEpoch(myLoadEpoch, reqDispose);
    if (cancelledBatchIds.has(id)) {
      cancelled = true;
      break;
    }
    const item = items[i];
    const prompt = String(item?.prompt ?? "");
    if (!prompt.trim()) {
      const emptyEntry = {
        index: i,
        key: String(item?.key ?? `Item ${i + 1}`),
        prompt: "",
        continuation: "",
        inTokens: 0,
        outTokens: 0,
        ms: 0,
        tokPerSec: 0,
        nanCount: 0,
      };
      results.push(emptyEntry);
      post({ type: "batchProgress", id, step: i + 1, total: items.length, entry: emptyEntry });
      continue;
    }

    const res = await runSingleGeneration({
      id,
      prompt,
      maxNewTokens,
      temperature,
      topK,
      repetitionPenalty,
      streamTokens: false,
      includeNextToken: false,
      myLoadEpoch,
      myDisposeEpoch: reqDispose,
    });
    assertEpoch(myLoadEpoch, reqDispose);
    if (cancelledBatchIds.has(id)) {
      cancelled = true;
      break;
    }

    totalInTokens += res.promptTokens;
    totalOutTokens += res.outTokens;
    nanCount += res.nanCount;
    const entry = {
      index: i,
      key: String(item?.key ?? `Item ${i + 1}`),
      prompt,
      continuation: res.continuation,
      inTokens: res.promptTokens,
      outTokens: res.outTokens,
      ms: res.ms,
      tokPerSec: res.tokensPerSec,
      nanCount: res.nanCount,
    };
    results.push(entry);
    post({ type: "batchProgress", id, step: i + 1, total: items.length, entry });
  }

  cancelledBatchIds.delete(id);
  if (activeBatchJobId === id) activeBatchJobId = 0;

  const totalMs = Math.max(1, Math.round(performance.now() - t0));
  if (!Number.isFinite(totalMs)) nanCount += 1;

  post({
    type: "batchResult",
    id,
    results,
    completed: results.length,
    total: items.length,
    totalInTokens,
    totalOutTokens,
    nanCount,
    totalMs,
    cancelled,
    device: DEVICE,
    dtype: DTYPE,
  });
}

async function disposeLoaded() {
  if (activeStopper) {
    try {
      activeStopper.interrupt();
    } catch {
      // Ignore stopper interrupt error on dispose.
    }
    activeStopper = null;
  }
  const oldPipe = pipe;
  pipe = null;
  loadPromise = null;
  if (oldPipe) {
    try {
      await oldPipe.dispose?.();
    } catch {
      // Ignore pipeline disposal error during teardown.
    }
    try {
      await oldPipe.model?.dispose?.();
    } catch {
      // Ignore model disposal error during teardown.
    }
  }
  post({ type: "disposed" });
}

self.addEventListener("message", async (e) => {
  const data = e.data || {};
  const { type, id } = data;
  try {
    if (type === "cancel") {
      if (id != null) cancelledBatchIds.add(id);
      if (id == null || activeBatchJobId === id) activeBatchJobId = 0;
      if (activeStopper) {
        try {
          activeStopper.interrupt();
        } catch {
          // Ignore interrupt error.
        }
      }
      return;
    }

    if (type === "dispose") {
      // Single synchronous epoch bump here — never double-bumped inside disposeLoaded().
      disposeEpoch += 1;
      loadEpoch += 1;
      activeBatchJobId = 0;
      if (activeStopper) {
        try {
          activeStopper.interrupt();
        } catch {
          // Ignore interrupt error.
        }
      }
      await enqueueOp(() => disposeLoaded());
      return;
    }

    if (type === "load") {
      const reqDispose = disposeEpoch;
      await enqueueOp(async () => {
        await ensureLoaded(reqDispose);
        const cfg = pipe?.model?.config || {};
        post({
          type: "ready",
          device: DEVICE,
          dtype: DTYPE,
          sizeMB: MODEL_SIZE_MB,
          vocabSize: cfg.vocab_size ?? VOCAB_SIZE,
          numLayers: cfg.num_hidden_layers ?? NUM_LAYERS,
          hiddenSize: cfg.hidden_size ?? HIDDEN_SIZE,
          ffnDim: cfg.ffn_dim ?? FFN_DIM,
          numHeads: cfg.num_attention_heads ?? NUM_HEADS,
          maxPositions: cfg.max_position_embeddings ?? MAX_POSITION_EMBEDDINGS,
        });
      });
      return;
    }

    if (type === "generate") {
      const reqDispose = disposeEpoch;
      await enqueueOp(() => handleGenerate(id, data.payload, reqDispose));
      return;
    }

    if (type === "nextTokenTopK") {
      const reqDispose = disposeEpoch;
      await enqueueOp(() => handleNextTokenTopK(id, data.payload, reqDispose));
      return;
    }

    if (type === "compareDecoding") {
      const reqDispose = disposeEpoch;
      activeBatchJobId = id;
      await enqueueOp(() => handleCompareDecoding(id, data.payload, reqDispose));
      return;
    }

    if (type === "compareContextPair") {
      const reqDispose = disposeEpoch;
      await enqueueOp(() => handleCompareContextPair(id, data.payload, reqDispose));
      return;
    }

    if (type === "generateBatch") {
      const reqDispose = disposeEpoch;
      activeBatchJobId = id;
      await enqueueOp(() => handleGenerateBatch(id, data.payload, reqDispose));
      return;
    }
  } catch (err) {
    if (err?.cancelledByEpoch) return;
    post({
      type: "error",
      id: id ?? null,
      message: String(err?.message ?? err),
    });
  }
});
