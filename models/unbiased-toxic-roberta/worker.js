// Unbiased-Toxic-RoBERTa Web Worker — off-main-thread 16-head multi-label toxicity + identity-bias
// classification via shared ../../lib/webai.js (Transformers.js 3.7.5, CPU WASM q8, 125.44 MB weights / 129.0 MB total).
//
// Upstream: unitary/unbiased-toxic-roberta (Apache-2.0, RoBERTa-base 125M params, Jigsaw Unintended Bias)
// Artifact: onnx-community/unbiased-toxic-roberta-ONNX (onnx/model_quantized.onnx, 125,435,138 B)
// Pipeline: pipeline("text-classification", "onnx-community/unbiased-toxic-roberta-ONNX", { device: "wasm", dtype: "q8" })
//           extracting all 16 raw logits from model(enc) for independent sigmoid probabilities over
//           7 Toxicity Heads + 9 Identity Subgroup Heads.
//
// Lifecycle: strictly FIFO opQueue; single synchronous disposeEpoch += 1; loadEpoch += 1 inside dispose
// handler; reqDisposeEpoch captured synchronously BEFORE enqueueOp; myLoadEpoch captured AFTER ensureLoaded;
// cancelledByEpoch / isDisposed errors suppressed; Release calls pipe.dispose?.() + pipe.model?.dispose?.().

import { TRANSFORMERS_URL } from "../../lib/webai.js";
import {
  DEFAULT_ESCALATE_THRESHOLD,
  DEFAULT_REVIEW_THRESHOLD,
  DEFAULT_THRESHOLD,
  ID2LABEL,
  MAX_SEQ_LEN,
  normalizeToxicScores,
  WASM_DTYPE,
  WASM_SIZE_MB,
  WASM_TOTAL_MB,
} from "./toxic-core.mjs";

let pipe = null;
let device = "wasm";
let modelId2Label = ID2LABEL;
let loadingPromise = null;
let loadEpoch = 0;
let disposeEpoch = 0;

// Strictly FIFO serialization of all ONNX Runtime model operations (load, classify, classifyBatch, dispose).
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

function readyPayload() {
  return {
    type: "ready",
    device,
    dtype: WASM_DTYPE,
    sizeMB: WASM_SIZE_MB,
    totalMB: WASM_TOTAL_MB,
    id2label: modelId2Label,
  };
}

// Note: disposeLoaded() MUST NOT increment disposeEpoch (single synchronous bump happens in message handler).
async function disposeLoaded() {
  const prevPipe = pipe;
  pipe = null;
  loadingPromise = null;
  if (prevPipe) {
    try {
      await prevPipe.dispose?.();
    } catch {
      // Ignore teardown errors on release.
    }
    try {
      await prevPipe.model?.dispose?.();
    } catch {
      // Ignore model teardown errors on release.
    }
  }
}

async function ensureLoaded({ emitReady = true, reqDisposeEpoch = disposeEpoch } = {}) {
  if (reqDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("Model load cancelled by dispose before start");
  }

  if (pipe) {
    const myLoadEpoch = loadEpoch;
    if (reqDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
      throw makeCancelError("Model load invalidated by newer epoch");
    }
    if (emitReady) post(readyPayload());
    return pipe;
  }

  if (loadingPromise) {
    const existing = await loadingPromise;
    if (reqDisposeEpoch !== disposeEpoch || !pipe) {
      throw makeCancelError("Coalesced model load cancelled by dispose");
    }
    if (emitReady) post(readyPayload());
    return existing;
  }

  const myLoadEpoch = ++loadEpoch;
  const myDisposeEpoch = reqDisposeEpoch;

  const task = (async () => {
    const { pipeline, env } = await import(TRANSFORMERS_URL);
    env.allowLocalModels = false;

    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
      throw makeCancelError("Model load cancelled before pipeline init");
    }

    // Literal quoted model ID at pipeline call site.
    const loadedPipe = await pipeline(
      "text-classification",
      "onnx-community/unbiased-toxic-roberta-ONNX",
      {
        device: "wasm",
        dtype: "q8",
        progress_callback: postProgress,
      },
    );

    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
      try {
        await loadedPipe?.dispose?.();
      } catch {
        // Ignore disposal error on cancelled load.
      }
      try {
        await loadedPipe?.model?.dispose?.();
      } catch {
        // Ignore model disposal error on cancelled load.
      }
      throw makeCancelError("Model load cancelled by dispose or newer load");
    }

    pipe = loadedPipe;
    device = "wasm";
    modelId2Label = loadedPipe?.model?.config?.id2label || ID2LABEL;
    return loadedPipe;
  })();

  loadingPromise = task;
  try {
    const resolved = await task;
    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch || !pipe) {
      throw makeCancelError("Model load invalidated right after completion");
    }
    if (emitReady) post(readyPayload());
    return resolved;
  } finally {
    if (loadingPromise === task) {
      loadingPromise = null;
    }
  }
}

async function inspectRobertaTokens(text) {
  try {
    const tok = pipe.tokenizer;
    const enc = await tok(text, { truncation: false, padding: false });
    const ids = Array.from(enc?.input_ids?.data ?? [], Number);
    const tokenCount = ids.length;
    const truncated = tokenCount > MAX_SEQ_LEN;
    const bosId = Number(tok.bos_token_id ?? tok.cls_token_id ?? 0);
    const eosId = Number(tok.eos_token_id ?? tok.sep_token_id ?? 2);
    const padId = Number(tok.pad_token_id ?? 1);
    const unkId = Number(tok.unk_token_id ?? 3);
    const vocabArr = Array.isArray(tok.model?.vocab) ? tok.model.vocab : null;

    let unkCount = 0;
    let subwordCount = 0;
    const pieces = [];
    const maxPreview = 64;

    for (let i = 0; i < ids.length; i++) {
      const id = ids[i];
      if (id === unkId) unkCount += 1;
      const isSpecial = id === bosId || id === eosId || id === padId;
      let tokenStr = "";
      if (id === bosId) tokenStr = "<s>";
      else if (id === eosId) tokenStr = "</s>";
      else if (id === padId) tokenStr = "<pad>";
      else if (id === unkId) tokenStr = "<unk>";
      else if (vocabArr && typeof vocabArr[id] === "string") {
        tokenStr = vocabArr[id];
      } else {
        tokenStr = tok.decode([id], {
          skip_special_tokens: false,
          clean_up_tokenization_spaces: false,
        });
      }
      const hasLeadingSpace = tokenStr.startsWith("Ġ") || tokenStr.startsWith(" ");
      const isSubword = !isSpecial && i > 1 && !hasLeadingSpace &&
        !/^[\p{P}\p{S}]$/u.test(tokenStr.trim());
      if (isSubword) subwordCount += 1;
      if (i < maxPreview) {
        pieces.push({
          index: i,
          id,
          token: tokenStr || `[#${id}]`,
          isSpecial,
          isSubword,
          isUnknown: id === unkId,
        });
      }
    }

    return {
      tokenCount,
      truncated,
      unkCount,
      subwordCount,
      pieces,
    };
  } catch {
    return {
      tokenCount: 0,
      truncated: false,
      unkCount: 0,
      subwordCount: 0,
      pieces: [],
    };
  }
}

async function runSingleClassify(
  text,
  {
    includeTokens = true,
    threshold = DEFAULT_THRESHOLD,
    reviewThreshold = DEFAULT_REVIEW_THRESHOLD,
    escalateThreshold = DEFAULT_ESCALATE_THRESHOLD,
  } = {},
) {
  const src = String(text ?? "");
  if (!src.trim()) {
    return {
      text: src,
      ...normalizeToxicScores(null, { threshold, reviewThreshold, escalateThreshold }),
      tokenCount: 0,
      truncated: false,
      unkCount: 0,
      subwordCount: 0,
      pieces: [],
      ms: 0,
      device,
      dtype: WASM_DTYPE,
    };
  }

  const t0 = performance.now();
  const enc = await pipe.tokenizer(src, {
    truncation: true,
    padding: true,
    max_length: MAX_SEQ_LEN,
  });
  const usedIds = Array.from(enc?.input_ids?.data ?? [], Number);
  const modelOut = await pipe.model(enc);
  const rawLogits = modelOut?.logits?.data ? Array.from(modelOut.logits.data, Number) : null;
  const tokInfo = includeTokens ? await inspectRobertaTokens(src) : {
    tokenCount: usedIds.length,
    truncated: usedIds.length >= MAX_SEQ_LEN,
    unkCount: 0,
    subwordCount: 0,
    pieces: [],
  };
  const ms = Math.round(performance.now() - t0);

  const normalized = normalizeToxicScores(rawLogits, {
    threshold,
    reviewThreshold,
    escalateThreshold,
    id2label: pipe.model?.config?.id2label || modelId2Label || ID2LABEL,
  });

  return {
    text: src,
    ...normalized,
    tokenCount: tokInfo.tokenCount || usedIds.length,
    truncated: tokInfo.truncated,
    unkCount: tokInfo.unkCount,
    subwordCount: tokInfo.subwordCount,
    pieces: tokInfo.pieces,
    ms,
    device,
    dtype: WASM_DTYPE,
  };
}

async function classify({
  id,
  text,
  includeTokens = true,
  threshold = DEFAULT_THRESHOLD,
  reviewThreshold = DEFAULT_REVIEW_THRESHOLD,
  escalateThreshold = DEFAULT_ESCALATE_THRESHOLD,
  reqDisposeEpoch = disposeEpoch,
}) {
  const myDisposeEpoch = reqDisposeEpoch;
  if (myDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("Classify cancelled before load by dispose");
  }
  if (!pipe) await ensureLoaded({ emitReady: false, reqDisposeEpoch: myDisposeEpoch });
  const myLoadEpoch = loadEpoch;
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !pipe) {
    throw makeCancelError("Classify cancelled by dispose or reload");
  }

  const res = await runSingleClassify(text, {
    includeTokens,
    threshold,
    reviewThreshold,
    escalateThreshold,
  });
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
    throw makeCancelError("Classify result discarded after dispose or reload");
  }

  post({
    type: "result",
    id,
    ...res,
  });
}

async function classifyBatch({
  id,
  items = [],
  includeTokens = false,
  threshold = DEFAULT_THRESHOLD,
  reviewThreshold = DEFAULT_REVIEW_THRESHOLD,
  escalateThreshold = DEFAULT_ESCALATE_THRESHOLD,
  reqDisposeEpoch = disposeEpoch,
}) {
  const myDisposeEpoch = reqDisposeEpoch;
  if (myDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("Batch classify cancelled before load by dispose");
  }
  if (!pipe) await ensureLoaded({ emitReady: false, reqDisposeEpoch: myDisposeEpoch });
  const myLoadEpoch = loadEpoch;
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !pipe) {
    throw makeCancelError("Batch classify cancelled by dispose or reload");
  }

  const t0 = performance.now();
  const list = Array.isArray(items) ? items : [];
  const results = [];
  let totalNanCount = 0;

  for (let i = 0; i < list.length; i++) {
    if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !pipe) {
      throw makeCancelError("Batch classify cancelled mid-run by dispose or reload");
    }
    const entry = typeof list[i] === "string" ? { text: list[i] } : list[i] || {};
    const scored = await runSingleClassify(entry.text || "", {
      includeTokens,
      threshold,
      reviewThreshold,
      escalateThreshold,
    });
    if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
      throw makeCancelError("Batch classify item discarded after dispose or reload");
    }
    totalNanCount += scored.nanCount;
    results.push({
      ...entry,
      ...scored,
    });
  }

  const ms = Math.round(performance.now() - t0);
  post({
    type: "batchResult",
    id,
    results,
    totalNanCount,
    ms,
    device,
    dtype: WASM_DTYPE,
  });
}

self.addEventListener("message", async (e) => {
  const data = e.data || {};
  const { type } = data;
  // Capture disposeEpoch synchronously BEFORE enqueueOp so dispose invalidates queued ops immediately.
  const reqDisposeEpoch = disposeEpoch;

  try {
    if (type === "load") {
      await enqueueOp(() => ensureLoaded({ emitReady: true, reqDisposeEpoch }));
    } else if (type === "classify") {
      await enqueueOp(() => classify({ ...data, reqDisposeEpoch }));
    } else if (type === "classifyBatch") {
      await enqueueOp(() => classifyBatch({ ...data, reqDisposeEpoch }));
    } else if (type === "dispose") {
      disposeEpoch += 1;
      loadEpoch += 1;
      await enqueueOp(async () => {
        await disposeLoaded();
        post({ type: "disposed" });
      });
    }
  } catch (err) {
    if (err?.cancelledByEpoch || err?.isDisposed) return;
    post({
      type: "error",
      id: data.id ?? null,
      message: String(err?.message || err),
    });
  }
});
