// JHU CLSP Ettin-Encoder-32M Web Worker — paired bidirectional masked-LM twin for
// causal-vs-bidirectional comparison alongside Ettin-Decoder-150M.
//
// Upstream: jhu-clsp/ettin-encoder-32m (license MIT)
// ONNX:     onnx-community/ettin-encoder-32m-ONNX
// Arch:     ModernBertForMaskedLM (10 layers, 4 full + 6 sliding w=128, exact same 50,368 vocab)
// Runtime:  @huggingface/transformers@4.3.0 local worker escape hatch
// Backend:  CPU WASM q8 (38.81 MB, ~63 ms/mask inference).

import {
  computeTopKFromLogits,
  ENCODER_WASM_DTYPE,
  ENCODER_WASM_SIZE_MB,
} from "./ettin-core.mjs";

const TRANSFORMERS_URL = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.0";

let mod = null;
let tokenizer = null;
let model = null;
let loadingPromise = null;
let loadEpoch = 0;

// Strictly FIFO serialization of ONNX Runtime WASM operations (load, fillMask, dispose).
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

async function disposeLoaded() {
  loadEpoch += 1;
  loadingPromise = null;
  const prevModel = model;
  model = null;
  tokenizer = null;
  try {
    await prevModel?.dispose?.();
  } catch { /* ignore */ }
}

async function ensureLoaded({ emitReady = true } = {}) {
  if (loadingPromise) {
    await loadingPromise;
    if (emitReady && model && tokenizer) {
      post({
        type: "ready",
        device: "wasm",
        dtype: ENCODER_WASM_DTYPE,
        dtypeLabel: "q8 (WASM)",
        sizeMB: ENCODER_WASM_SIZE_MB,
      });
    }
    return;
  }

  if (model && tokenizer) {
    if (emitReady) {
      post({
        type: "ready",
        device: "wasm",
        dtype: ENCODER_WASM_DTYPE,
        dtypeLabel: "q8 (WASM)",
        sizeMB: ENCODER_WASM_SIZE_MB,
      });
    }
    return;
  }

  const myEpoch = ++loadEpoch;
  const task = (async () => {
    if (!mod) {
      mod = await import(TRANSFORMERS_URL);
    }
    if (myEpoch !== loadEpoch) {
      throw makeCancelError("Encoder load cancelled by dispose");
    }
    const { AutoTokenizer, AutoModelForMaskedLM, env } = mod;
    env.allowLocalModels = false;

    const loadedTokenizer = await AutoTokenizer.from_pretrained(
      "onnx-community/ettin-encoder-32m-ONNX",
      {
        progress_callback: postProgress,
      },
    );
    if (myEpoch !== loadEpoch) {
      throw makeCancelError("Encoder load cancelled by dispose");
    }

    const loadedModel = await AutoModelForMaskedLM.from_pretrained(
      "onnx-community/ettin-encoder-32m-ONNX",
      {
        device: "wasm",
        dtype: ENCODER_WASM_DTYPE,
        progress_callback: postProgress,
      },
    );
    if (myEpoch !== loadEpoch) {
      try {
        await loadedModel?.dispose?.();
      } catch { /* ignore */ }
      throw makeCancelError("Encoder load cancelled by dispose");
    }

    tokenizer = loadedTokenizer;
    model = loadedModel;
  })();

  loadingPromise = task;
  try {
    await task;
    if (emitReady && myEpoch === loadEpoch) {
      post({
        type: "ready",
        device: "wasm",
        dtype: ENCODER_WASM_DTYPE,
        dtypeLabel: "q8 (WASM)",
        sizeMB: ENCODER_WASM_SIZE_MB,
      });
    }
  } finally {
    if (loadingPromise === task) {
      loadingPromise = null;
    }
  }
}

// Word-initial BPE token id via strict 2-arg tokenizer.encode(text, options).
function firstWordTokenId(word) {
  const cleaned = String(word ?? "").trim();
  if (!cleaned || !tokenizer) return null;
  const enc = tokenizer.encode(" " + cleaned, { add_special_tokens: false });
  return enc && enc.length ? Number(enc[0]) : null;
}

async function fillMask({
  id,
  text = "",
  k = 12,
  includeProbs = false,
  candidates = null,
}) {
  if (!model || !tokenizer) {
    await ensureLoaded({ emitReady: false });
  }
  const t0 = performance.now();
  const rawText = String(text ?? "");
  const inputs = await tokenizer(rawText);
  const ids = Array.from(inputs.input_ids.data, Number);
  const maskId = tokenizer.mask_token_id;
  const maskPos = ids.indexOf(maskId);

  if (maskPos === -1) {
    post({
      type: "mask-result",
      id,
      text: rawText,
      hasMask: false,
      maskPos: -1,
      promptTokens: ids.length,
      tokens: [],
      entropyBits: 0,
      totalVocab: 0,
      candidateScores: [],
      ms: 0,
      device: "wasm",
      dtype: ENCODER_WASM_DTYPE,
      dtypeLabel: "q8 (WASM)",
    });
    return;
  }

  const { logits } = await model(inputs);
  const dims = logits.dims; // [1, seq, 50368]
  const vocab = dims[dims.length - 1];
  const row = logits.data.subarray(maskPos * vocab, (maskPos + 1) * vocab);

  const needProbs = Boolean(includeProbs || (Array.isArray(candidates) && candidates.length > 0));
  const summary = computeTopKFromLogits(row, k, {
    temperature: 1.0,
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
    type: "mask-result",
    id,
    text: rawText,
    hasMask: true,
    maskPos,
    promptTokens: ids.length,
    tokens: summary.topK,
    entropyBits: summary.entropyBits,
    totalVocab: summary.totalVocab,
    candidateScores,
    ms,
    device: "wasm",
    dtype: ENCODER_WASM_DTYPE,
    dtypeLabel: "q8 (WASM)",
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
    if (type === "load") {
      await enqueueOp(() => ensureLoaded({ emitReady: true }));
    } else if (type === "fillMask") {
      await enqueueOp(() => fillMask(data));
    } else if (type === "dispose") {
      loadEpoch += 1;
      await enqueueOp(async () => {
        await disposeLoaded();
        post({ type: "disposed" });
      });
    }
  } catch (err) {
    if (err?.cancelledByEpoch) return;
    post({ type: "error", id: data.id ?? null, message: String(err?.message || err) });
  }
});

import "../../lib/cos-worker-bridge.mjs";
