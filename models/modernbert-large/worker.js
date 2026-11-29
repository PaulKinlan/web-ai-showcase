// ModernBERT-Large Fill-Mask Web Worker — inference strictly off the main thread.
// Upstream: answerdotai/ModernBERT-large (Apache-2.0, 28 layers, 1024 hidden, 395,881,664 params)
// Loaded:   onnx-community/ModernBERT-large-ONNX (onnx/model_quantized.onnx, 448,957,636 B q8, ~452.56 MB total)
// Runtime:  shared ../../lib/webai.js (@huggingface/transformers@3.7.5 — WASM q8)
//
// Lifecycle invariants:
// - Strictly FIFO opQueue serialization across load, fill, fillMany, scoreCandidates, and dispose.
// - Synchronous pre-enqueueOp reqDisposeEpoch capture + post-ensureLoaded() loadEpoch capture.
// - Single synchronous disposeEpoch += 1; loadEpoch += 1 inside type === "dispose" only.
// - Cancelled operations tag err.cancelledByEpoch = true and err.isDisposed = true and are suppressed.
// - Explicit model.dispose?.() on Release from memory (Cache Storage remains intact).

import { TRANSFORMERS_URL } from "../../lib/webai.js";
import {
  clampNumber,
  computeProbabilityMetrics,
  countNonFinite,
  decodeBpeDisplayToken,
  DEFAULT_TOPK,
  formatBpePieceLabel,
  getArchitectureTelemetry,
  MASK_TOKEN_ID,
  MAX_POSITION_EMBEDDINGS,
  VOCAB_SIZE,
  WASM_DTYPE,
  WASM_SIZE_MB,
} from "./modernbert-large-core.mjs";

let tokenizer = null;
let model = null;
let loadingPromise = null;
let device = "wasm";
let loadEpoch = 0;
let disposeEpoch = 0;

// Strictly FIFO serialization of all ONNX Runtime model operations.
let opQueue = Promise.resolve();
function enqueueOp(fn) {
  const next = opQueue.then(fn, fn);
  opQueue = next.catch(() => {});
  return next;
}

function makeCancelError(message = "Operation cancelled by dispose or reload") {
  const err = new Error(message);
  err.cancelledByEpoch = true;
  err.isDisposed = true;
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

function readyPayload() {
  return {
    type: "ready",
    device,
    dtype: WASM_DTYPE,
    sizeMB: WASM_SIZE_MB,
    maskTokenId: tokenizer?.mask_token_id ?? MASK_TOKEN_ID,
    vocabSize: model?.config?.vocab_size ?? VOCAB_SIZE,
    maxPositionEmbeddings: model?.config?.max_position_embeddings ?? MAX_POSITION_EMBEDDINGS,
  };
}

// Note: disposeLoaded() MUST NOT increment disposeEpoch again (single synchronous bump happens in message handler).
async function disposeLoaded() {
  const prevModel = model;
  model = null;
  tokenizer = null;
  loadingPromise = null;
  if (prevModel) {
    try {
      await prevModel.dispose?.();
    } catch {
      // Ignore disposal errors on teardown.
    }
  }
}

async function ensureLoaded({ emitReady = true, reqDisposeEpoch = disposeEpoch } = {}) {
  if (reqDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("Model load cancelled by dispose before start");
  }
  if (model && tokenizer) {
    if (emitReady) post(readyPayload());
    return { model, tokenizer };
  }
  if (loadingPromise) {
    const existing = await loadingPromise;
    if (reqDisposeEpoch !== disposeEpoch || !model || !tokenizer) {
      throw makeCancelError("Coalesced load cancelled by dispose");
    }
    if (emitReady) post(readyPayload());
    return existing;
  }

  const myLoadEpoch = ++loadEpoch;
  const myDisposeEpoch = reqDisposeEpoch;

  const task = (async () => {
    const { AutoTokenizer, AutoModelForMaskedLM, env } = await import(TRANSFORMERS_URL);
    env.allowLocalModels = false;

    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
      throw makeCancelError("Model load cancelled before from_pretrained");
    }

    // Literal repo ID at call sites (statically extractable stage contract).
    const loadedTok = await AutoTokenizer.from_pretrained(
      "onnx-community/ModernBERT-large-ONNX",
      {
        progress_callback: (p) => {
          if (myLoadEpoch === loadEpoch && myDisposeEpoch === disposeEpoch) postProgress(p);
        },
      },
    );

    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
      throw makeCancelError("Tokenizer load cancelled by dispose or reload");
    }

    const loadedModel = await AutoModelForMaskedLM.from_pretrained(
      "onnx-community/ModernBERT-large-ONNX",
      {
        dtype: "q8",
        device: "wasm",
        progress_callback: (p) => {
          if (myLoadEpoch === loadEpoch && myDisposeEpoch === disposeEpoch) postProgress(p);
        },
      },
    );

    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
      try {
        await loadedModel?.dispose?.();
      } catch {
        // Ignore disposal error on cancelled load.
      }
      throw makeCancelError("Model load cancelled by dispose or newer load");
    }

    tokenizer = loadedTok;
    model = loadedModel;
    device = "wasm";
    return { model, tokenizer };
  })();

  loadingPromise = task;
  try {
    const resolved = await task;
    if (emitReady && myLoadEpoch === loadEpoch && myDisposeEpoch === disposeEpoch) {
      post(readyPayload());
    }
    return resolved;
  } finally {
    if (loadingPromise === task) loadingPromise = null;
  }
}

function findMaskPositions(ids) {
  const maskId = tokenizer?.mask_token_id ?? MASK_TOKEN_ID;
  const positions = [];
  for (let i = 0; i < ids.length; i++) {
    if (ids[i] === maskId) positions.push(i);
  }
  return positions;
}

function topkFromRow(row, vocab, k) {
  let max = -Infinity;
  for (let i = 0; i < vocab; i++) {
    const v = row[i];
    if (Number.isFinite(v) && v > max) max = v;
  }
  if (!Number.isFinite(max)) {
    return [];
  }
  let sum = 0;
  for (let i = 0; i < vocab; i++) {
    const v = row[i];
    if (Number.isFinite(v)) sum += Math.exp(v - max);
  }
  const denom = sum || 1;
  const best = [];
  for (let i = 0; i < vocab; i++) {
    const v = row[i];
    if (!Number.isFinite(v)) continue;
    if (best.length < k) {
      best.push(i);
      if (best.length === k) best.sort((a, b) => row[a] - row[b]);
    } else if (v > row[best[0]]) {
      best[0] = i;
      let j = 0;
      while (j < k - 1 && row[best[j]] > row[best[j + 1]]) {
        const t = best[j];
        best[j] = best[j + 1];
        best[j + 1] = t;
        j += 1;
      }
    }
  }
  best.sort((a, b) => row[b] - row[a]);
  return best.map((idx) => {
    const rawDecoded = tokenizer.decode([idx], { skip_special_tokens: false });
    const bpe = decodeBpeDisplayToken(rawDecoded);
    return {
      tokenId: idx,
      token: bpe.clean,
      rawPiece: formatBpePieceLabel(rawDecoded),
      wordInitial: bpe.wordInitial,
      logit: row[idx],
      prob: Math.exp(row[idx] - max) / denom,
    };
  });
}

function buildTokenInspectStrip(ids, maxItems = 48) {
  const maskId = tokenizer?.mask_token_id ?? MASK_TOKEN_ID;
  const clsId = tokenizer?.cls_token_id ?? 50281;
  const sepId = tokenizer?.sep_token_id ?? 50282;
  const total = ids.length;
  const sliceCount = Math.min(total, maxItems);
  const strip = [];
  for (let i = 0; i < sliceCount; i++) {
    const tid = ids[i];
    const rawDecoded = tokenizer.decode([tid], { skip_special_tokens: false });
    strip.push({
      index: i,
      tokenId: tid,
      rawPiece: formatBpePieceLabel(rawDecoded),
      display: tid === maskId ? "[MASK]" : decodeBpeDisplayToken(rawDecoded).clean,
      isMask: tid === maskId,
      isSpecial: tid === clsId || tid === sepId || tid === maskId,
    });
  }
  return { strip, omittedTokens: Math.max(0, total - sliceCount) };
}

async function runSinglePass(
  text,
  { topk = DEFAULT_TOPK, maxLength = null, includeTokens = false } = {},
) {
  const rawText = String(text ?? "");
  const fullEnc = await tokenizer(rawText, { padding: false, truncation: false });
  const rawIds = Array.from(fullEnc.input_ids.data, Number);
  const rawTokenCount = rawIds.length;
  const cap = maxLength && Number(maxLength) > 0
    ? Math.min(MAX_POSITION_EMBEDDINGS, Math.max(8, Math.floor(Number(maxLength))))
    : MAX_POSITION_EMBEDDINGS;
  const truncated = rawTokenCount > cap;

  const inputs = truncated || rawTokenCount > MAX_POSITION_EMBEDDINGS
    ? await tokenizer(rawText, { padding: true, truncation: true, max_length: cap })
    : fullEnc;

  const ids = Array.from(inputs.input_ids.data, Number);
  const positions = findMaskPositions(ids);
  if (positions.length === 0) {
    const telemetry = getArchitectureTelemetry(ids.length, positions);
    const tokenStrip = includeTokens ? buildTokenInspectStrip(ids) : null;
    return {
      text: rawText,
      masks: [],
      maskCount: 0,
      tokenCount: ids.length,
      rawTokenCount,
      truncated,
      maxLengthUsed: cap,
      logitsDims: [1, ids.length, model?.config?.vocab_size ?? VOCAB_SIZE],
      nanCount: 0,
      telemetry,
      tokenStrip,
    };
  }

  const { logits } = await model(inputs);
  const dims = logits.dims; // [1, seq, vocab]
  const vocab = dims[2];
  const data = logits.data;
  const k = clampNumber(topk, 1, 25, DEFAULT_TOPK);

  let nanCount = 0;
  const masks = positions.map((pos) => {
    const row = data.subarray(pos * vocab, pos * vocab + vocab);
    nanCount += countNonFinite(row);
    const predictions = topkFromRow(row, vocab, k);
    return {
      pos,
      predictions,
      metrics: computeProbabilityMetrics(predictions),
    };
  });

  const telemetry = getArchitectureTelemetry(ids.length, positions);
  const tokenStrip = includeTokens ? buildTokenInspectStrip(ids) : null;

  return {
    text: rawText,
    masks,
    maskCount: positions.length,
    tokenCount: ids.length,
    rawTokenCount,
    truncated,
    maxLengthUsed: cap,
    logitsDims: Array.from(dims),
    nanCount,
    telemetry,
    tokenStrip,
  };
}

async function handleFill({
  id,
  text,
  topk = DEFAULT_TOPK,
  maxLength = null,
  includeTokens = false,
  reqDisposeEpoch = disposeEpoch,
}) {
  const myDisposeEpoch = reqDisposeEpoch;
  if (myDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("Fill cancelled before load by dispose");
  }
  if (!model || !tokenizer) {
    await ensureLoaded({ emitReady: false, reqDisposeEpoch: myDisposeEpoch });
  }
  const myLoadEpoch = loadEpoch;
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !model) {
    throw makeCancelError("Fill cancelled by dispose or reload");
  }

  const t0 = performance.now();
  const res = await runSinglePass(text, { topk, maxLength, includeTokens });
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
    throw makeCancelError("Fill result discarded after dispose or reload");
  }
  const ms = Math.round(performance.now() - t0);
  post({ type: "fill", id, ...res, ms, device, dtype: WASM_DTYPE });
}

async function handleFillMany({
  id,
  texts = [],
  topk = DEFAULT_TOPK,
  maxLength = null,
  reqDisposeEpoch = disposeEpoch,
}) {
  const myDisposeEpoch = reqDisposeEpoch;
  if (myDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("Batch fill cancelled before load by dispose");
  }
  if (!model || !tokenizer) {
    await ensureLoaded({ emitReady: false, reqDisposeEpoch: myDisposeEpoch });
  }
  const myLoadEpoch = loadEpoch;
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !model) {
    throw makeCancelError("Batch fill cancelled by dispose or reload");
  }

  const list = Array.isArray(texts) ? texts : [];
  const t0 = performance.now();
  const results = [];
  for (let i = 0; i < list.length; i++) {
    if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !model) {
      throw makeCancelError("Batch fill cancelled mid-pass by dispose or reload");
    }
    const r = await runSinglePass(list[i], { topk, maxLength, includeTokens: false });
    results.push(r);
  }
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
    throw makeCancelError("Batch fill discarded after dispose or reload");
  }
  const ms = Math.round(performance.now() - t0);
  post({ type: "fillMany", id, results, ms, device, dtype: WASM_DTYPE });
}

function resolveCandidateTokenId(word) {
  const trimmed = String(word ?? "").trim();
  if (!trimmed) return null;
  const withSpace = tokenizer.encode(` ${trimmed}`, { add_special_tokens: false });
  if (withSpace && withSpace.length) return Number(withSpace[0]);
  const bare = tokenizer.encode(trimmed, { add_special_tokens: false });
  return bare && bare.length ? Number(bare[0]) : null;
}

async function handleScoreCandidates({
  id,
  text,
  candidates = [],
  maxLength = null,
  reqDisposeEpoch = disposeEpoch,
}) {
  const myDisposeEpoch = reqDisposeEpoch;
  if (myDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("Candidate scoring cancelled before load by dispose");
  }
  if (!model || !tokenizer) {
    await ensureLoaded({ emitReady: false, reqDisposeEpoch: myDisposeEpoch });
  }
  const myLoadEpoch = loadEpoch;
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !model) {
    throw makeCancelError("Candidate scoring cancelled by dispose or reload");
  }

  const t0 = performance.now();
  const rawText = String(text ?? "");
  const cap = maxLength && Number(maxLength) > 0
    ? Math.min(MAX_POSITION_EMBEDDINGS, Math.max(8, Math.floor(Number(maxLength))))
    : MAX_POSITION_EMBEDDINGS;
  const inputs = await tokenizer(rawText, { padding: true, truncation: true, max_length: cap });
  const ids = Array.from(inputs.input_ids.data, Number);
  const positions = findMaskPositions(ids);

  if (positions.length === 0) {
    post({
      type: "scores",
      id,
      text: rawText,
      scores: [],
      tokenCount: ids.length,
      nanCount: 0,
      ms: 0,
      device,
      dtype: WASM_DTYPE,
    });
    return;
  }

  const { logits } = await model(inputs);
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
    throw makeCancelError("Candidate scoring discarded after dispose or reload");
  }

  const vocab = logits.dims[2];
  const pos = positions[0];
  const row = logits.data.subarray(pos * vocab, pos * vocab + vocab);
  const nanCount = countNonFinite(row);

  let max = -Infinity;
  for (let i = 0; i < vocab; i++) {
    if (Number.isFinite(row[i]) && row[i] > max) max = row[i];
  }
  let sum = 0;
  for (let i = 0; i < vocab; i++) {
    if (Number.isFinite(row[i])) sum += Math.exp(row[i] - max);
  }
  const denom = sum || 1;

  const scores = (Array.isArray(candidates) ? candidates : []).map((word) => {
    const tid = resolveCandidateTokenId(word);
    if (tid == null || tid < 0 || tid >= vocab || !Number.isFinite(row[tid])) {
      return { word: String(word), tokenId: tid, logit: null, prob: 0 };
    }
    return {
      word: String(word),
      tokenId: tid,
      logit: row[tid],
      prob: Math.exp(row[tid] - max) / denom,
    };
  });

  const ms = Math.round(performance.now() - t0);
  post({
    type: "scores",
    id,
    text: rawText,
    scores,
    tokenCount: ids.length,
    nanCount,
    ms,
    device,
    dtype: WASM_DTYPE,
  });
}

self.addEventListener("message", async (e) => {
  const msg = e.data || {};
  const { type, id } = msg;
  try {
    if (type === "dispose") {
      disposeEpoch += 1;
      loadEpoch += 1;
      await enqueueOp(async () => {
        await disposeLoaded();
      });
      return;
    }

    if (type === "load") {
      const reqDisposeEpoch = disposeEpoch;
      await enqueueOp(() => ensureLoaded({ emitReady: true, reqDisposeEpoch }));
    } else if (type === "fill") {
      const reqDisposeEpoch = disposeEpoch;
      await enqueueOp(() =>
        handleFill({
          id,
          text: msg.text,
          topk: msg.topk,
          maxLength: msg.maxLength,
          includeTokens: Boolean(msg.includeTokens),
          reqDisposeEpoch,
        })
      );
    } else if (type === "fillMany") {
      const reqDisposeEpoch = disposeEpoch;
      await enqueueOp(() =>
        handleFillMany({
          id,
          texts: msg.texts,
          topk: msg.topk,
          maxLength: msg.maxLength,
          reqDisposeEpoch,
        })
      );
    } else if (type === "scoreCandidates") {
      const reqDisposeEpoch = disposeEpoch;
      await enqueueOp(() =>
        handleScoreCandidates({
          id,
          text: msg.text,
          candidates: msg.candidates,
          maxLength: msg.maxLength,
          reqDisposeEpoch,
        })
      );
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
