// ZLM v1 IAB Classify Edge Web Worker — off-main-thread 2,271-label multi-label IAB taxonomy
// via shared ../../lib/webai.js (Transformers.js 3.7.5, CPU WASM q8, 25.73 MB total / 24.76 MB weights).
//
// Upstream: zgpu-ai/zlm-v1-iab-classify-edge (Apache-2.0, all-MiniLM-L6-v2 backbone, 24.1M params)
// Artifact: zgpu-ai/zlm-v1-iab-classify-edge onnx/model_quantized.onnx (24,756,065 B)
// Decoding: independent sigmoid per logit over [1, 2271] (704 IAB Content 3.0 + 1,567 IAB Audience 1.1).
//           NEVER softmax. Strips tokenizer.json Fixed-128 [PAD] tokens for unpadded single-text
//           production parity while preserving closing [SEP] when truncating to 128 or 512 tokens.

import { TRANSFORMERS_URL } from "../../lib/webai.js";
import {
  buildLabelCatalog,
  decodeIabLogits,
  DEFAULT_MAX_PER_HEAD,
  DEFAULT_MAX_TOKENS,
  DEFAULT_THRESHOLD,
  MODEL_MAX_TOKENS,
  WASM_DTYPE,
  WASM_SIZE_MB,
} from "./iab-core.mjs";

let model = null;
let tokenizer = null;
let TensorCtor = null;
let labelCatalog = [];
let rawId2Label = null;
let device = "wasm";
let loadingPromise = null;
let loadEpoch = 0;
let disposeEpoch = 0;
let activeBatchCancelId = null;

// Strictly FIFO serialization of all ONNX Runtime operations (load, classify, compareModes, batch, dispose).
let opQueue = Promise.resolve();
function enqueueOp(fn) {
  const next = opQueue.then(fn, fn);
  opQueue = next.catch(() => {});
  return next;
}

function makeCancelError(message) {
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

// Note: disposeLoaded() MUST NOT increment disposeEpoch (single synchronous bump happens in message handler).
async function disposeLoaded() {
  const prevModel = model;
  model = null;
  tokenizer = null;
  TensorCtor = null;
  labelCatalog = [];
  rawId2Label = null;
  loadingPromise = null;
  if (prevModel) {
    try {
      await prevModel.dispose?.();
    } catch {
      // Ignore ORT session teardown error on release.
    }
  }
}

async function ensureLoaded({ emitReady = true, reqDisposeEpoch = disposeEpoch } = {}) {
  if (reqDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("Model load cancelled by dispose before start");
  }

  if (model && tokenizer && TensorCtor) {
    if (emitReady) {
      post({
        type: "ready",
        device,
        dtype: WASM_DTYPE,
        sizeMB: WASM_SIZE_MB,
        labelCount: labelCatalog.length,
      });
    }
    return { model, tokenizer, Tensor: TensorCtor };
  }

  if (loadingPromise) {
    const existing = await loadingPromise;
    if (reqDisposeEpoch !== disposeEpoch || !model || !tokenizer) {
      throw makeCancelError("Model load cancelled by dispose while awaiting in-flight load");
    }
    if (emitReady) {
      post({
        type: "ready",
        device,
        dtype: WASM_DTYPE,
        sizeMB: WASM_SIZE_MB,
        labelCount: labelCatalog.length,
      });
    }
    return existing;
  }

  const myLoadEpoch = ++loadEpoch;
  const myDisposeEpoch = reqDisposeEpoch;

  const task = (async () => {
    const {
      AutoModelForSequenceClassification,
      AutoTokenizer,
      Tensor,
      env,
    } = await import(TRANSFORMERS_URL);
    env.allowLocalModels = false;

    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
      throw makeCancelError("Model load cancelled before initialization");
    }

    // Literal quoted model IDs at from_pretrained call sites (statically extractable stage contract).
    const loadedTokenizer = await AutoTokenizer.from_pretrained(
      "zgpu-ai/zlm-v1-iab-classify-edge",
      { progress_callback: postProgress },
    );

    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
      throw makeCancelError("Model load cancelled after tokenizer load");
    }

    const loadedModel = await AutoModelForSequenceClassification.from_pretrained(
      "zgpu-ai/zlm-v1-iab-classify-edge",
      {
        device: "wasm",
        dtype: "q8",
        progress_callback: postProgress,
      },
    );

    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
      try {
        await loadedModel?.dispose?.();
      } catch {
        // Ignore teardown error on cancelled load.
      }
      throw makeCancelError("Model load cancelled by dispose or newer load");
    }

    model = loadedModel;
    tokenizer = loadedTokenizer;
    TensorCtor = Tensor;
    device = "wasm";
    rawId2Label = loadedModel?.config?.id2label || {};
    labelCatalog = buildLabelCatalog(rawId2Label);

    return { model: loadedModel, tokenizer: loadedTokenizer, Tensor };
  })();

  loadingPromise = task;
  try {
    const resolved = await task;
    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch || !model) {
      throw makeCancelError("Model load invalidated immediately after completion");
    }
    if (emitReady) {
      post({
        type: "ready",
        device,
        dtype: WASM_DTYPE,
        sizeMB: WASM_SIZE_MB,
        labelCount: labelCatalog.length,
      });
    }
    return resolved;
  } finally {
    if (loadingPromise === task) {
      loadingPromise = null;
    }
  }
}

/**
 * Encode text matching the model card's production behavior:
 *   - Obtain full untruncated WordPiece IDs so we can accurately measure truncation against maxLength (128 or 512)
 *   - Strip any trailing [PAD] tokens (pad_id = 0) injected by tokenizer.json's Fixed-128 config
 *   - Truncate to maxLength while preserving the closing [SEP] token (id 102)
 *   - Optionally pad back to 128 when fixedPad128=true (used by Basics padding-drift comparison)
 */
function encodeText(text, { maxLength = DEFAULT_MAX_TOKENS, fixedPad128 = false, includeTokens = true } = {}) {
  const limit = Math.min(MODEL_MAX_TOKENS, Math.max(8, Math.round(Number(maxLength) || DEFAULT_MAX_TOKENS)));
  const padId = Number(tokenizer.pad_token_id ?? 0);
  const unkId = Number(tokenizer.unk_token_id ?? 100);
  const clsId = Number(tokenizer.cls_token_id ?? 101);
  const sepId = Number(tokenizer.sep_token_id ?? 102);

  // Request unpadded, untruncated IDs first so we know true WordPiece length even beyond 128 tokens.
  const rawEnc = tokenizer(text, { padding: false, truncation: false });
  let fullIds = Array.from(rawEnc?.input_ids?.data ?? [], Number);

  // Guard: if tokenizer.json's internal padding still emitted trailing [PAD] tokens, strip them.
  while (fullIds.length > 0 && fullIds[fullIds.length - 1] === padId) {
    fullIds.pop();
  }
  if (!fullIds.length) {
    fullIds = [clsId, sepId];
  }

  const fullTokenCount = fullIds.length;
  const truncated = fullTokenCount > limit;
  let activeIds = fullIds;
  if (truncated) {
    const closingSep = fullIds[fullIds.length - 1] === sepId ? sepId : sepId;
    activeIds = [...fullIds.slice(0, limit - 1), closingSep];
  }

  let finalIds = activeIds;
  let mask = activeIds.map(() => 1);
  let padTokenCount = 0;

  if (fixedPad128 && activeIds.length < DEFAULT_MAX_TOKENS) {
    padTokenCount = DEFAULT_MAX_TOKENS - activeIds.length;
    finalIds = [...activeIds, ...new Array(padTokenCount).fill(padId)];
    mask = [...mask, ...new Array(padTokenCount).fill(0)];
  }

  const toInt64 = (arr) =>
    new TensorCtor("int64", BigInt64Array.from(arr, BigInt), [1, arr.length]);

  const inputs = {
    input_ids: toInt64(finalIds),
    attention_mask: toInt64(mask),
    token_type_ids: toInt64(new Array(finalIds.length).fill(0)),
  };

  let tokenInfo = {
    fullTokenCount,
    usedTokenCount: activeIds.length,
    inputTensorLength: finalIds.length,
    padTokenCount,
    maxLength: limit,
    truncated,
    unkCount: 0,
    subwordCount: 0,
    pieces: [],
  };

  if (includeTokens) {
    const vocab = tokenizer.model?.vocab || null;
    const maxPreview = 72;
    let unkCount = 0;
    let subwordCount = 0;
    const pieces = [];

    for (let i = 0; i < fullIds.length; i++) {
      const id = fullIds[i];
      if (id === unkId) unkCount += 1;
      const vocabTok = Array.isArray(vocab) ? vocab[id] : vocab?.[id];
      const tokenStr = typeof vocabTok === "string"
        ? vocabTok
        : tokenizer.decode([id], { skip_special_tokens: false, clean_up_tokenization_spaces: false });
      const isSpecial = id === clsId || id === sepId || id === padId;
      const isSubword = !isSpecial && tokenStr.startsWith("##");
      if (isSubword) subwordCount += 1;
      if (i < maxPreview) {
        pieces.push({
          index: i,
          id,
          token: tokenStr || `[#${id}]`,
          isSpecial,
          isSubword,
          isUnknown: id === unkId,
          clipped: truncated && i >= limit - 1 && i < fullIds.length - 1,
        });
      }
    }

    tokenInfo = {
      ...tokenInfo,
      unkCount,
      subwordCount,
      pieces,
    };
  }

  return { inputs, tokenInfo };
}

async function runSinglePass(
  text,
  {
    threshold = DEFAULT_THRESHOLD,
    maxPerHead = DEFAULT_MAX_PER_HEAD,
    maxLength = DEFAULT_MAX_TOKENS,
    fixedPad128 = false,
    includeTokens = true,
  } = {},
) {
  const src = String(text ?? "");
  if (!src.trim()) {
    return {
      text: src,
      decoded: decodeIabLogits([], labelCatalog, { threshold, maxPerHead }),
      tokenInfo: {
        fullTokenCount: 0,
        usedTokenCount: 0,
        inputTensorLength: 0,
        padTokenCount: 0,
        maxLength,
        truncated: false,
        unkCount: 0,
        subwordCount: 0,
        pieces: [],
      },
      ms: 0,
    };
  }

  const t0 = performance.now();
  const { inputs, tokenInfo } = encodeText(src, { maxLength, fixedPad128, includeTokens });
  const output = await model(inputs);
  const rawLogits = output?.logits?.data ? Array.from(output.logits.data, Number) : [];
  const decoded = decodeIabLogits(rawLogits, labelCatalog, { threshold, maxPerHead });
  const ms = Math.max(1, Math.round(performance.now() - t0));

  return {
    text: src,
    decoded,
    tokenInfo,
    ms,
  };
}

async function handleClassify({
  id,
  text,
  threshold = DEFAULT_THRESHOLD,
  maxPerHead = DEFAULT_MAX_PER_HEAD,
  maxLength = DEFAULT_MAX_TOKENS,
  fixedPad128 = false,
  includeTokens = true,
  reqDisposeEpoch = disposeEpoch,
}) {
  const myDisposeEpoch = reqDisposeEpoch;
  if (myDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("Classify cancelled by dispose before start");
  }
  if (!model || !tokenizer) {
    await ensureLoaded({ emitReady: false, reqDisposeEpoch: myDisposeEpoch });
  }
  const myLoadEpoch = loadEpoch;
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !model) {
    throw makeCancelError("Classify cancelled by dispose or reload");
  }

  const out = await runSinglePass(text, {
    threshold,
    maxPerHead,
    maxLength,
    fixedPad128,
    includeTokens,
  });

  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
    throw makeCancelError("Classify result discarded after dispose or reload");
  }

  post({
    type: "result",
    id,
    ...out,
    device,
    dtype: WASM_DTYPE,
  });
}

async function handleCompareModes({
  id,
  text,
  threshold = DEFAULT_THRESHOLD,
  maxPerHead = DEFAULT_MAX_PER_HEAD,
  reqDisposeEpoch = disposeEpoch,
}) {
  const myDisposeEpoch = reqDisposeEpoch;
  if (myDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("Compare cancelled by dispose before start");
  }
  if (!model || !tokenizer) {
    await ensureLoaded({ emitReady: false, reqDisposeEpoch: myDisposeEpoch });
  }
  const myLoadEpoch = loadEpoch;
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !model) {
    throw makeCancelError("Compare cancelled by dispose or reload");
  }

  const t0 = performance.now();
  const prod128 = await runSinglePass(text, {
    threshold,
    maxPerHead,
    maxLength: DEFAULT_MAX_TOKENS,
    fixedPad128: false,
    includeTokens: true,
  });
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
    throw makeCancelError("Compare cancelled after 128-token pass");
  }

  const padded128 = await runSinglePass(text, {
    threshold,
    maxPerHead,
    maxLength: DEFAULT_MAX_TOKENS,
    fixedPad128: true,
    includeTokens: false,
  });
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
    throw makeCancelError("Compare cancelled after padded pass");
  }

  const extended512 = await runSinglePass(text, {
    threshold,
    maxPerHead,
    maxLength: MODEL_MAX_TOKENS,
    fixedPad128: false,
    includeTokens: false,
  });
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
    throw makeCancelError("Compare cancelled after 512-token pass");
  }

  const totalMs = Math.max(1, Math.round(performance.now() - t0));
  post({
    type: "compareResult",
    id,
    prod128,
    padded128,
    extended512,
    totalMs,
    device,
    dtype: WASM_DTYPE,
  });
}

async function handleBatch({
  id,
  items = [],
  threshold = DEFAULT_THRESHOLD,
  maxPerHead = DEFAULT_MAX_PER_HEAD,
  maxLength = DEFAULT_MAX_TOKENS,
  reqDisposeEpoch = disposeEpoch,
}) {
  const myDisposeEpoch = reqDisposeEpoch;
  if (myDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("Batch cancelled by dispose before start");
  }
  if (!model || !tokenizer) {
    await ensureLoaded({ emitReady: false, reqDisposeEpoch: myDisposeEpoch });
  }
  const myLoadEpoch = loadEpoch;
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !model) {
    throw makeCancelError("Batch cancelled by dispose or reload");
  }

  const list = Array.isArray(items) ? items : [];
  const t0 = performance.now();
  const results = [];
  let cancelled = false;

  for (let i = 0; i < list.length; i++) {
    if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !model) {
      throw makeCancelError("Batch cancelled mid-run by dispose or reload");
    }
    if (activeBatchCancelId === id) {
      cancelled = true;
      break;
    }
    const entry = list[i];
    const itemText = typeof entry === "string" ? entry : String(entry?.text ?? "");
    const pass = await runSinglePass(itemText, {
      threshold,
      maxPerHead,
      maxLength,
      fixedPad128: false,
      includeTokens: false,
    });
    if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
      throw makeCancelError("Batch item discarded after dispose");
    }
    const rowOut = {
      ...(typeof entry === "object" && entry !== null ? entry : { text: itemText }),
      decoded: pass.decoded,
      tokenInfo: pass.tokenInfo,
      ms: pass.ms,
    };
    results.push(rowOut);
    post({
      type: "batchItem",
      id,
      index: i,
      completed: results.length,
      total: list.length,
      item: rowOut,
    });
  }

  if (activeBatchCancelId === id) activeBatchCancelId = null;
  const totalMs = Math.max(1, Math.round(performance.now() - t0));
  post({
    type: "batchResult",
    id,
    results,
    completed: results.length,
    total: list.length,
    cancelled,
    totalMs,
    device,
    dtype: WASM_DTYPE,
  });
}

self.addEventListener("message", async (e) => {
  const data = e.data || {};
  const { type, id } = data;
  try {
    if (type === "dispose") {
      // Single synchronous epoch increment before enqueueing so any queued/in-flight op aborts cleanly.
      disposeEpoch += 1;
      loadEpoch += 1;
      activeBatchCancelId = null;
      await enqueueOp(async () => {
        await disposeLoaded();
      });
      return;
    }

    if (type === "cancelBatch") {
      activeBatchCancelId = data.targetId ?? id ?? null;
      return;
    }

    if (type === "load") {
      const reqDisposeEpoch = disposeEpoch;
      await enqueueOp(() => ensureLoaded({ emitReady: true, reqDisposeEpoch }));
    } else if (type === "classify") {
      const reqDisposeEpoch = disposeEpoch;
      await enqueueOp(() =>
        handleClassify({
          id,
          text: data.text,
          threshold: data.threshold,
          maxPerHead: data.maxPerHead,
          maxLength: data.maxLength,
          fixedPad128: Boolean(data.fixedPad128),
          includeTokens: data.includeTokens !== false,
          reqDisposeEpoch,
        })
      );
    } else if (type === "compareModes") {
      const reqDisposeEpoch = disposeEpoch;
      await enqueueOp(() =>
        handleCompareModes({
          id,
          text: data.text,
          threshold: data.threshold,
          maxPerHead: data.maxPerHead,
          reqDisposeEpoch,
        })
      );
    } else if (type === "classifyBatch") {
      const reqDisposeEpoch = disposeEpoch;
      await enqueueOp(() =>
        handleBatch({
          id,
          items: data.items,
          threshold: data.threshold,
          maxPerHead: data.maxPerHead,
          maxLength: data.maxLength,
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
