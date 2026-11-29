// ESM-2 t30 150M Web Worker — off-main-thread 30-layer protein masked language model inference
// via shared ../../lib/webai.js (Transformers.js 3.7.5, CPU WASM q8, 151.64 MB total download).
//
// Upstream: facebook/esm2_t30_150M_UR50D (MIT, 30 layers, 20 heads, 640 hidden, 150M params)
// ONNX:     Xenova/esm2_t30_150M_UR50D (onnx/model_quantized.onnx 151.63 MB + tokenizer/config 8.8 KB)
// Task:     fill-mask over 33-token protein alphabet (<cls>=0, <pad>=1, <eos>=2, <unk>=3, 20 AAs, <mask>=32)

import { TRANSFORMERS_URL } from "../../lib/webai.js";
import {
  AMINO_LIST,
  buildEsmTokenChips,
  buildMaskedSequenceString,
  computeConservationIndex,
  computeDistributionMetrics,
  computeEntropy,
  computeEsmTokenDiagnostics,
  EOS_TOKEN_ID,
  ESM_VOCAB,
  MASK_TOKEN,
  MASK_TOKEN_ID,
  MAX_POSITION_EMBEDDINGS,
  VOCAB_SIZE,
  WASM_DTYPE,
  WASM_SIZE_MB,
} from "./esm2-150m-core.mjs";

let TensorClass = null;
let tokenizer = null;
let model = null;
let maskId = MASK_TOKEN_ID;
let eosId = EOS_TOKEN_ID;
let aaIds = null;
let device = "wasm";
let loadingPromise = null;
let loadEpoch = 0;
let disposeEpoch = 0;
let scanEpoch = 0;

// Strictly FIFO serialization of all ONNX Runtime model operations (load, predict, scan, dispose).
let opQueue = Promise.resolve();
function enqueueOp(fn) {
  const next = opQueue.then(fn, fn);
  opQueue = next.catch(() => {});
  return next;
}

function makeCancelError(message, { scanCancelled = false } = {}) {
  const err = new Error(message);
  err.cancelledByEpoch = true;
  err.isDisposed = !scanCancelled;
  err.isScanCancelled = Boolean(scanCancelled);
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
  if (finished || now - prev >= 150) {
    lastProgressAt.set(key, now);
    post({ type: "progress", p });
  }
}

// Note: disposeLoaded() MUST NOT increment disposeEpoch (single synchronous bump happens in message handler).
async function disposeLoaded() {
  const prevModel = model;
  model = null;
  tokenizer = null;
  TensorClass = null;
  aaIds = null;
  loadingPromise = null;
  if (prevModel) {
    try {
      await prevModel.dispose?.();
    } catch {
      // Ignore model disposal error on release.
    }
  }
}

async function ensureLoaded({ emitReady = true, reqDisposeEpoch = disposeEpoch } = {}) {
  if (reqDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("Model load cancelled by dispose before start");
  }

  if (model && tokenizer) {
    const myLoadEpoch = loadEpoch;
    if (reqDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
      throw makeCancelError("Model load invalidated by newer epoch");
    }
    if (emitReady) {
      post({
        type: "ready",
        device,
        dtype: WASM_DTYPE,
        sizeMB: WASM_SIZE_MB,
        maskToken: MASK_TOKEN,
        vocabSize: Number(model.config?.vocab_size ?? VOCAB_SIZE),
      });
    }
    return { loadedModel: model, loadedTok: tokenizer };
  }

  if (loadingPromise) {
    const existing = await loadingPromise;
    if (reqDisposeEpoch !== disposeEpoch || !model || !tokenizer) {
      throw makeCancelError("Coalesced model load cancelled by dispose");
    }
    if (emitReady) {
      post({
        type: "ready",
        device,
        dtype: WASM_DTYPE,
        sizeMB: WASM_SIZE_MB,
        maskToken: MASK_TOKEN,
        vocabSize: Number(model.config?.vocab_size ?? VOCAB_SIZE),
      });
    }
    return existing;
  }

  const myLoadEpoch = ++loadEpoch;
  const myDisposeEpoch = reqDisposeEpoch;

  const task = (async () => {
    const mod = await import(TRANSFORMERS_URL);
    const { AutoTokenizer, AutoModelForMaskedLM, Tensor, env } = mod;
    env.allowLocalModels = false;

    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
      throw makeCancelError("Model load cancelled before weights download");
    }

    // Literal quoted model ID at both from_pretrained call sites.
    const loadedTok = await AutoTokenizer.from_pretrained("Xenova/esm2_t30_150M_UR50D", {
      progress_callback: postProgress,
    });

    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
      throw makeCancelError("Model load cancelled after tokenizer load");
    }

    const loadedModel = await AutoModelForMaskedLM.from_pretrained("Xenova/esm2_t30_150M_UR50D", {
      device: "wasm",
      dtype: "q8",
      progress_callback: postProgress,
    });

    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
      try {
        await loadedModel?.dispose?.();
      } catch {
        // Ignore disposal error on cancelled load.
      }
      throw makeCancelError("Model load cancelled by dispose or newer load");
    }

    TensorClass = Tensor;
    tokenizer = loadedTok;
    model = loadedModel;
    device = "wasm";
    maskId = Number(
      loadedTok.mask_token_id ?? loadedTok.model?.tokens_to_ids?.get?.(MASK_TOKEN) ?? MASK_TOKEN_ID,
    );
    eosId = Number(
      loadedTok.eos_token_id ?? loadedTok.model?.tokens_to_ids?.get?.("<eos>") ?? EOS_TOKEN_ID,
    );
    aaIds = Object.fromEntries(
      AMINO_LIST.map((aa) => [
        aa,
        Number(loadedTok.model?.tokens_to_ids?.get?.(aa) ?? loadedTok.encode(aa)[1]),
      ]),
    );
    return { loadedModel, loadedTok };
  })();

  loadingPromise = task;
  try {
    const resolved = await task;
    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch || !model || !tokenizer) {
      throw makeCancelError("Model load invalidated right after completion");
    }
    if (emitReady) {
      post({
        type: "ready",
        device,
        dtype: WASM_DTYPE,
        sizeMB: WASM_SIZE_MB,
        maskToken: MASK_TOKEN,
        vocabSize: Number(resolved.loadedModel.config?.vocab_size ?? VOCAB_SIZE),
      });
    }
    return resolved;
  } finally {
    if (loadingPromise === task) {
      loadingPromise = null;
    }
  }
}

function logSoftmax(arr) {
  let max = -Infinity;
  for (let i = 0; i < arr.length; i++) {
    if (Number.isFinite(arr[i]) && arr[i] > max) max = arr[i];
  }
  if (!Number.isFinite(max)) {
    return {
      probs: arr.map(() => Number.NaN),
      logProbs: arr.map(() => Number.NaN),
    };
  }
  const shifted = arr.map((v) => (Number.isFinite(v) ? v - max : -Infinity));
  let sumExp = 0;
  for (let i = 0; i < shifted.length; i++) {
    if (Number.isFinite(shifted[i])) sumExp += Math.exp(shifted[i]);
  }
  const logZ = Math.log(Math.max(sumExp, 1e-30));
  const logProbs = shifted.map((v) => v - logZ);
  const probs = logProbs.map((lp) => Math.exp(lp));
  return { probs, logProbs };
}

function tokenPiece(id) {
  const vocab = tokenizer?.model?.vocab;
  const fromVocab = Array.isArray(vocab) ? vocab[id] : vocab?.[id];
  if (typeof fromVocab === "string" && fromVocab.length > 0) return fromVocab;
  return ESM_VOCAB[id] ?? "<unk>";
}

async function runMaskedForward(maskedInput, { includeChips = true } = {}) {
  const encFull = await tokenizer(String(maskedInput ?? ""), { truncation: false });
  const fullIds = Array.from(encFull.input_ids.data, Number);
  const fullTokenCount = fullIds.length;
  const truncated = fullTokenCount > MAX_POSITION_EMBEDDINGS;
  const clippedIds = truncated
    ? [...fullIds.slice(0, MAX_POSITION_EMBEDDINGS - 1), eosId]
    : fullIds;

  const maskIndex = clippedIds.indexOf(maskId);
  const rawTokens = includeChips ? clippedIds.map((id) => ({ id, piece: tokenPiece(id) })) : [];
  const tokenChips = includeChips ? buildEsmTokenChips(rawTokens) : [];
  const tokenDiagnostics = includeChips ? computeEsmTokenDiagnostics(tokenChips) : {
    tokenCount: clippedIds.length,
    specialCount: 2,
    maskCount: maskIndex >= 0 ? 1 : 0,
    unkCount: clippedIds.filter((id) => id === 3).length,
    nonCanonicalCount: 0,
    canonicalCount: Math.max(0, clippedIds.length - 3),
    exceedsContext: truncated,
  };

  if (maskIndex < 0) {
    throw new Error(
      truncated
        ? `No <mask> token inside the ${MAX_POSITION_EMBEDDINGS}-token rotary context window (sequence had ${fullTokenCount} tokens).`
        : "No <mask> token (ID 32) was found in the tokenized protein sequence.",
    );
  }

  const input_ids = new TensorClass(
    "int64",
    BigInt64Array.from(clippedIds.map(BigInt)),
    [1, clippedIds.length],
  );
  const attention_mask = new TensorClass(
    "int64",
    BigInt64Array.from(clippedIds.map(() => 1n)),
    [1, clippedIds.length],
  );
  const out = await model({ input_ids, attention_mask });
  const logits = out.logits;
  const V = Number(logits.dims?.[2] ?? VOCAB_SIZE);
  const offset = maskIndex * V;
  const vocabSlice = logits.data.subarray(offset, offset + V);
  const distStats = computeDistributionMetrics(vocabSlice, V);

  const rawLogits = {};
  const aaLogits = AMINO_LIST.map((aa) => {
    const z = Number(vocabSlice[aaIds[aa]]);
    rawLogits[aa] = z;
    return z;
  });
  const { probs: pVec, logProbs: lpVec } = logSoftmax(aaLogits);
  const probs = {};
  const logProbs = {};
  for (let i = 0; i < AMINO_LIST.length; i++) {
    probs[AMINO_LIST[i]] = pVec[i];
    logProbs[AMINO_LIST[i]] = lpVec[i];
  }

  return {
    maskIndex,
    tokenCount: clippedIds.length,
    fullTokenCount,
    truncated,
    vocabSize: V,
    tokenChips,
    tokenDiagnostics,
    probs,
    logProbs,
    rawLogits,
    fullEntropyBits: distStats.fullEntropyBits,
    nanCount: distStats.nanCount,
  };
}

async function runPredict({
  id,
  seq,
  pos = 0,
  topK = 20,
  insertMask = false,
  rawTokenSequence = null,
  reqDisposeEpoch = disposeEpoch,
}) {
  if (reqDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("Predict cancelled by dispose before start");
  }
  if (!model || !tokenizer) {
    await ensureLoaded({ emitReady: false, reqDisposeEpoch });
  }
  const myLoadEpoch = loadEpoch;
  if (reqDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !model) {
    throw makeCancelError("Predict cancelled by dispose or reload");
  }

  const t0 = performance.now();
  const maskedInput = rawTokenSequence != null
    ? String(rawTokenSequence)
    : buildMaskedSequenceString(seq, pos, { insertMask });

  const forward = await runMaskedForward(maskedInput, { includeChips: true });
  if (reqDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
    throw makeCancelError("Predict result discarded after dispose or reload");
  }

  const scored = AMINO_LIST.map((aa) => ({
    aa,
    prob: Number(forward.probs[aa] ?? 0),
    logProb: Number(forward.logProbs[aa]),
    rawLogit: Number(forward.rawLogits[aa]),
  }));
  scored.sort((a, b) => b.prob - a.prob);

  const entropy20Bits = computeEntropy(forward.probs);
  const conservation = computeConservationIndex(forward.probs);
  const truth = rawTokenSequence != null || insertMask ? null : (seq?.[pos] ?? null);
  const wtRank = truth ? scored.findIndex((s) => s.aa === truth) + 1 : null;
  const k = Math.max(1, Math.min(20, Math.floor(Number(topK) || 20)));
  const ms = Math.max(1, Math.round(performance.now() - t0));

  post({
    type: "predict",
    id,
    pos,
    truth,
    wtRank,
    top: scored.slice(0, k),
    allScored: scored,
    probs: forward.probs,
    logProbs: forward.logProbs,
    rawLogits: forward.rawLogits,
    entropy20Bits,
    fullEntropyBits: forward.fullEntropyBits,
    conservation,
    tokenCount: forward.tokenCount,
    fullTokenCount: forward.fullTokenCount,
    truncated: forward.truncated,
    maskIndex: forward.maskIndex,
    vocabSize: forward.vocabSize,
    tokenChips: forward.tokenChips,
    tokenDiagnostics: forward.tokenDiagnostics,
    nanCount: forward.nanCount,
    device,
    dtype: WASM_DTYPE,
    ms,
  });
}

async function runScanPositions({
  id,
  seq,
  positions = [],
  reqDisposeEpoch = disposeEpoch,
  reqScanEpoch = scanEpoch,
}) {
  if (reqDisposeEpoch !== disposeEpoch || reqScanEpoch !== scanEpoch) {
    throw makeCancelError("Position scan cancelled before start");
  }
  if (!model || !tokenizer) {
    await ensureLoaded({ emitReady: false, reqDisposeEpoch });
  }
  const myLoadEpoch = loadEpoch;
  if (reqDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !model) {
    throw makeCancelError("Position scan cancelled by dispose or reload");
  }

  const t0 = performance.now();
  const posList = Array.isArray(positions)
    ? positions.filter((p) => Number.isInteger(p) && p >= 0 && p < seq.length)
    : [];
  const rows = [];

  for (let idx = 0; idx < posList.length; idx++) {
    if (reqDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
      throw makeCancelError("Position scan disposed");
    }
    if (reqScanEpoch !== scanEpoch) {
      throw makeCancelError("Position scan cancelled", { scanCancelled: true });
    }
    const pos = posList[idx];
    const maskedInput = buildMaskedSequenceString(seq, pos, { insertMask: false });
    const forward = await runMaskedForward(maskedInput, { includeChips: false });
    const wt = seq[pos];
    rows.push({
      pos,
      wt,
      probs: forward.probs,
      logProbs: forward.logProbs,
      rawLogits: forward.rawLogits,
      entropy20Bits: computeEntropy(forward.probs),
      conservation: computeConservationIndex(forward.probs),
      nanCount: forward.nanCount,
    });
    post({ type: "scanProgress", id, done: idx + 1, total: posList.length, pos });
  }

  if (reqDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
    throw makeCancelError("Position scan discarded after dispose");
  }
  if (reqScanEpoch !== scanEpoch) {
    throw makeCancelError("Position scan cancelled", { scanCancelled: true });
  }

  post({
    type: "scanPositions",
    id,
    rows,
    device,
    dtype: WASM_DTYPE,
    ms: Math.max(1, Math.round(performance.now() - t0)),
  });
}

async function runScanMatrix({
  id,
  seq,
  start = 0,
  end = seq.length,
  reqDisposeEpoch = disposeEpoch,
  reqScanEpoch = scanEpoch,
}) {
  if (reqDisposeEpoch !== disposeEpoch || reqScanEpoch !== scanEpoch) {
    throw makeCancelError("DMS matrix scan cancelled before start");
  }
  if (!model || !tokenizer) {
    await ensureLoaded({ emitReady: false, reqDisposeEpoch });
  }
  const myLoadEpoch = loadEpoch;
  if (reqDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !model) {
    throw makeCancelError("DMS matrix scan cancelled by dispose or reload");
  }

  const t0 = performance.now();
  const s = Math.max(0, Math.min(seq.length, Math.floor(start)));
  const e = Math.max(s, Math.min(seq.length, Math.floor(end)));
  const total = e - s;
  const rows = [];

  for (let pos = s; pos < e; pos++) {
    if (reqDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
      throw makeCancelError("DMS matrix scan disposed");
    }
    if (reqScanEpoch !== scanEpoch) {
      throw makeCancelError("DMS matrix scan cancelled between residues", { scanCancelled: true });
    }
    const maskedInput = buildMaskedSequenceString(seq, pos, { insertMask: false });
    const forward = await runMaskedForward(maskedInput, { includeChips: false });
    rows.push({
      pos,
      wt: seq[pos],
      probs: forward.probs,
      logProbs: forward.logProbs,
      nanCount: forward.nanCount,
    });
    post({ type: "scanProgress", id, done: pos - s + 1, total, pos });
  }

  if (reqDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
    throw makeCancelError("DMS matrix scan discarded after dispose");
  }
  if (reqScanEpoch !== scanEpoch) {
    throw makeCancelError("DMS matrix scan cancelled", { scanCancelled: true });
  }

  post({
    type: "scanMatrix",
    id,
    start: s,
    end: e,
    rows,
    device,
    dtype: WASM_DTYPE,
    ms: Math.max(1, Math.round(performance.now() - t0)),
  });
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
      scanEpoch += 1;
      await enqueueOp(async () => {
        await disposeLoaded();
        post({ type: "disposed" });
      });
      return;
    }

    if (type === "cancelScan") {
      scanEpoch += 1;
      return;
    }

    if (type === "load") {
      await enqueueOp(() => ensureLoaded({ emitReady: true, reqDisposeEpoch }));
    } else if (type === "predict") {
      await enqueueOp(() => runPredict({ ...data, reqDisposeEpoch }));
    } else if (type === "scanPositions") {
      const reqScanEpoch = scanEpoch;
      await enqueueOp(() => runScanPositions({ ...data, reqDisposeEpoch, reqScanEpoch }));
    } else if (type === "scanMatrix") {
      const reqScanEpoch = scanEpoch;
      await enqueueOp(() => runScanMatrix({ ...data, reqDisposeEpoch, reqScanEpoch }));
    }
  } catch (err) {
    if (err?.isScanCancelled) {
      post({ type: "cancelled", id: id ?? null, message: String(err.message || "Scan cancelled") });
      return;
    }
    if (err?.cancelledByEpoch || err?.isDisposed) return;
    post({
      type: "error",
      id: id ?? null,
      message: String(err?.message ?? err),
    });
  }
});
