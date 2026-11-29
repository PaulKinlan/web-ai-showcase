// CardiffNLP Twitter-RoBERTa-Base Emotion Web Worker — off-main-thread 4-class TweetEval emotion
// via shared ../../lib/webai.js (Transformers.js 3.7.5, CPU WASM q8, 128.99 MB transfer / 125.43 MB weights).
//
// Upstream: cardiffnlp/twitter-roberta-base-emotion (TweetEval / arXiv:2010.12421)
// Artifact: onnx-community/twitter-roberta-base-emotion-ONNX onnx/model_quantized.onnx (125,425,873 B)
// API:      pipeline("text-classification", "onnx-community/twitter-roberta-base-emotion-ONNX", { device: "wasm", dtype: "q8" })
//           with { top_k: 4 } so all 4 classes (joy, optimism, anger, sadness) return.

import { TRANSFORMERS_URL } from "../../lib/webai.js";
import {
  MAX_SEQ_LEN,
  normalizeEmotionScores,
  preprocessTwitterText,
  resolveEmotionMapping,
  SCRAMBLED_CONFIG_ID2LABEL,
  TWEETEVAL_ID2LABEL,
  WASM_DTYPE,
  WASM_SIZE_MB,
} from "./emotion-core.mjs";

let pipe = null;
let device = "wasm";
let rawModelId2Label = SCRAMBLED_CONFIG_ID2LABEL;
let modelId2Label = TWEETEVAL_ID2LABEL;
let remappedFromConfig = true;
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

// Note: disposeLoaded() MUST NOT increment disposeEpoch again (single synchronous bump happens in message handler).
async function disposeLoaded() {
  const prevPipe = pipe;
  pipe = null;
  loadingPromise = null;
  if (prevPipe) {
    try {
      await prevPipe.dispose?.();
    } catch {
      // Ignore pipeline disposal error on teardown.
    }
    try {
      await prevPipe.model?.dispose?.();
    } catch {
      // Ignore inner model disposal error on teardown.
    }
  }
}

async function ensureLoaded({ emitReady = true, reqDisposeEpoch = disposeEpoch } = {}) {
  if (reqDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("Model load cancelled by dispose before start");
  }

  if (pipe) {
    if (emitReady) {
      post({
        type: "ready",
        device,
        dtype: WASM_DTYPE,
        sizeMB: WASM_SIZE_MB,
        id2label: modelId2Label,
        rawConfigId2Label: rawModelId2Label,
        remappedFromConfig,
      });
    }
    return pipe;
  }

  if (loadingPromise) {
    const existing = await loadingPromise;
    if (reqDisposeEpoch !== disposeEpoch || !pipe) {
      throw makeCancelError("Model load cancelled by dispose while awaiting in-flight load");
    }
    if (emitReady) {
      post({
        type: "ready",
        device,
        dtype: WASM_DTYPE,
        sizeMB: WASM_SIZE_MB,
        id2label: modelId2Label,
        rawConfigId2Label: rawModelId2Label,
        remappedFromConfig,
      });
    }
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

    // Literal model ID at pipeline call site (statically extractable stage contract).
    const loadedPipe = await pipeline(
      "text-classification",
      "onnx-community/twitter-roberta-base-emotion-ONNX",
      {
        device: "wasm",
        dtype: "q8",
        progress_callback: postProgress,
      },
    );

    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
      try {
        await loadedPipe?.dispose?.();
        await loadedPipe?.model?.dispose?.();
      } catch {
        // Ignore disposal error on cancelled load.
      }
      throw makeCancelError("Model load cancelled by dispose or newer load");
    }

    pipe = loadedPipe;
    device = "wasm";
    // tokenizer_config.json sets model_max_length=1e30 while RoBERTa max_position_embeddings=514 (512 tokens).
    if (
      loadedPipe?.tokenizer &&
      (!Number.isFinite(loadedPipe.tokenizer.model_max_length) ||
        loadedPipe.tokenizer.model_max_length > MAX_SEQ_LEN)
    ) {
      loadedPipe.tokenizer.model_max_length = MAX_SEQ_LEN;
    }
    const mapping = resolveEmotionMapping(
      loadedPipe?.model?.config?.id2label || SCRAMBLED_CONFIG_ID2LABEL,
    );
    rawModelId2Label = mapping.rawId2Label;
    modelId2Label = mapping.effectiveId2Label;
    remappedFromConfig = mapping.remapped;
    return loadedPipe;
  })();

  loadingPromise = task;
  try {
    const resolved = await task;
    if (emitReady && myLoadEpoch === loadEpoch && myDisposeEpoch === disposeEpoch) {
      post({
        type: "ready",
        device,
        dtype: WASM_DTYPE,
        sizeMB: WASM_SIZE_MB,
        id2label: modelId2Label,
        rawConfigId2Label: rawModelId2Label,
        remappedFromConfig,
      });
    }
    return resolved;
  } finally {
    if (loadingPromise === task) {
      loadingPromise = null;
    }
  }
}

function vocabTokenPiece(tokenizer, id) {
  const vocab = tokenizer?.model?.vocab;
  if (Array.isArray(vocab) && vocab[id] != null) return String(vocab[id]);
  if (typeof tokenizer?.model?.convert_ids_to_tokens === "function") {
    try {
      const res = tokenizer.model.convert_ids_to_tokens([id]);
      if (res && res[0] != null) return String(res[0]);
    } catch {
      // Fallback to decode below.
    }
  }
  try {
    return tokenizer.decode([id], { skip_special_tokens: false });
  } catch {
    return String(id);
  }
}

const SPECIAL_TOKEN_IDS = new Set([0, 1, 2, 3, 50264]);

function inspectBpeTokens(src, { includeTokens = false, maxChips = 96 } = {}) {
  if (!pipe?.tokenizer || !src.trim()) {
    return { tokenCount: 0, truncated: false, tokens: [] };
  }
  try {
    const encoded = pipe.tokenizer(src, { truncation: false, padding: false });
    const ids = Array.from(encoded?.input_ids?.data || [], Number);
    const tokenCount = ids.length;
    const truncated = tokenCount > MAX_SEQ_LEN;
    if (!includeTokens) {
      return { tokenCount, truncated, tokens: [] };
    }
    const slice = ids.slice(0, Math.min(tokenCount, maxChips));
    const tokens = slice.map((id, idx) => ({
      id,
      piece: vocabTokenPiece(pipe.tokenizer, id),
      special: SPECIAL_TOKEN_IDS.has(id),
      dropped: idx >= MAX_SEQ_LEN - 1 && idx < tokenCount - 1,
    }));
    return { tokenCount, truncated, tokens };
  } catch {
    return { tokenCount: 0, truncated: false, tokens: [] };
  }
}

/**
 * Clamp text to at most MAX_SEQ_LEN (512) RoBERTa BPE tokens before calling pipe() so inputs
 * exceeding max_position_embeddings=514 (with tokenizer_config.json model_max_length=1e30)
 * truncate cleanly at the 512-token boundary instead of crashing /roberta/Expand in ORT.
 */
function clipToMaxBpeTokens(src, tokenCount, maxTokens = MAX_SEQ_LEN) {
  if (!pipe?.tokenizer || tokenCount <= maxTokens) {
    return src;
  }
  let lo = 0;
  let hi = src.length;
  let best = 0;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    const candidate = src.slice(0, mid);
    const enc = pipe.tokenizer(candidate, { truncation: false, padding: false });
    const len = enc?.input_ids?.data?.length ?? 0;
    if (len <= maxTokens) {
      best = mid;
      lo = mid + 1;
    } else {
      hi = mid - 1;
    }
  }
  let snapped = best;
  if (best < src.length && best > 0 && !/\s/.test(src[best])) {
    const ws = src.lastIndexOf(" ", best);
    if (ws > Math.floor(best * 0.7)) snapped = ws;
  }
  return src.slice(0, snapped) || src.slice(0, best);
}

async function runSingleClassify(text, { preprocess = true, includeTokens = false } = {}) {
  const raw = String(text ?? "");
  const prep = preprocessTwitterText(raw);
  const inputUsed = preprocess ? prep.normalizedText : raw;

  if (!inputUsed.trim()) {
    return {
      rawText: raw,
      normalizedText: prep.normalizedText,
      inputUsed,
      preprocessed: Boolean(preprocess),
      mentionCount: prep.mentionCount,
      urlCount: prep.urlCount,
      ...normalizeEmotionScores([]),
      tokenCount: 0,
      truncated: false,
      tokens: [],
    };
  }

  const tokenInfo = inspectBpeTokens(inputUsed, { includeTokens });
  const modelInput = tokenInfo.truncated
    ? clipToMaxBpeTokens(inputUsed, tokenInfo.tokenCount, MAX_SEQ_LEN)
    : inputUsed;
  // top_k: 4 returns full 4-class distribution; pass live config id2label so scrambled Hub
  // config.json {0:joy, 1:optimism, 2:anger, 3:sadness} is repaired to TweetEval mapping.txt.
  const rawOut = await pipe(modelInput, { top_k: 4 });
  const normalized = normalizeEmotionScores(rawOut, {
    configId2Label: rawModelId2Label,
  });

  return {
    rawText: raw,
    normalizedText: prep.normalizedText,
    inputUsed,
    preprocessed: Boolean(preprocess),
    mentionCount: prep.mentionCount,
    urlCount: prep.urlCount,
    ...normalized,
    tokenCount: tokenInfo.tokenCount,
    truncated: tokenInfo.truncated,
    tokens: tokenInfo.tokens,
  };
}

async function classify({
  id,
  text,
  preprocess = true,
  comparePreprocess = false,
  includeTokens = false,
  reqDisposeEpoch = disposeEpoch,
}) {
  const myDisposeEpoch = reqDisposeEpoch;
  if (myDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("Classify cancelled by dispose before start");
  }
  if (!pipe) {
    await ensureLoaded({ emitReady: false, reqDisposeEpoch: myDisposeEpoch });
  }
  const myLoadEpoch = loadEpoch;
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !pipe) {
    throw makeCancelError("Classify cancelled by dispose or reload");
  }

  const t0 = performance.now();
  const primary = await runSingleClassify(text, { preprocess, includeTokens });
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
    throw makeCancelError("Classify result discarded after dispose or reload");
  }

  let alternate = null;
  if (comparePreprocess) {
    alternate = await runSingleClassify(text, { preprocess: !preprocess, includeTokens: false });
    if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
      throw makeCancelError("Classify comparison discarded after dispose or reload");
    }
  }

  const ms = Math.round(performance.now() - t0);
  post({
    type: "result",
    id,
    ...primary,
    alternate,
    ms,
    device,
    dtype: WASM_DTYPE,
    id2label: modelId2Label,
    rawConfigId2Label: rawModelId2Label,
    remappedFromConfig,
  });
}

async function classifyBatch(
  { id, items = [], preprocess = true, reqDisposeEpoch = disposeEpoch },
) {
  const myDisposeEpoch = reqDisposeEpoch;
  if (myDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("Batch classify cancelled by dispose before start");
  }
  if (!pipe) {
    await ensureLoaded({ emitReady: false, reqDisposeEpoch: myDisposeEpoch });
  }
  const myLoadEpoch = loadEpoch;
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !pipe) {
    throw makeCancelError("Batch classify cancelled by dispose or reload");
  }

  const list = Array.isArray(items) ? items : [];
  const t0 = performance.now();
  const results = [];
  let totalNanCount = 0;

  for (let i = 0; i < list.length; i++) {
    if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !pipe) {
      throw makeCancelError("Batch classify cancelled mid-batch by dispose or reload");
    }
    const entry = list[i];
    const itemText = typeof entry === "string" ? entry : String(entry?.text ?? "");
    const itemPreprocess = typeof entry === "object" && entry !== null && "preprocess" in entry
      ? Boolean(entry.preprocess)
      : Boolean(preprocess);
    const itemOut = await runSingleClassify(itemText, {
      preprocess: itemPreprocess,
      includeTokens: false,
    });
    if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
      throw makeCancelError("Batch classify result discarded after dispose or reload");
    }
    totalNanCount += itemOut.nanCount;
    results.push(itemOut);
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
    id2label: modelId2Label,
    rawConfigId2Label: rawModelId2Label,
    remappedFromConfig,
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
      await enqueueOp(async () => {
        await disposeLoaded();
      });
      return;
    }

    if (type === "load") {
      const reqDisposeEpoch = disposeEpoch;
      await enqueueOp(() => ensureLoaded({ emitReady: true, reqDisposeEpoch }));
    } else if (type === "classify") {
      const reqDisposeEpoch = disposeEpoch;
      await enqueueOp(() =>
        classify({
          id,
          text: data.text,
          preprocess: data.preprocess !== false,
          comparePreprocess: Boolean(data.comparePreprocess),
          includeTokens: Boolean(data.includeTokens),
          reqDisposeEpoch,
        })
      );
    } else if (type === "classifyBatch") {
      const reqDisposeEpoch = disposeEpoch;
      await enqueueOp(() =>
        classifyBatch({
          id,
          items: data.items,
          preprocess: data.preprocess !== false,
          reqDisposeEpoch,
        })
      );
    }
  } catch (err) {
    if (err?.cancelledByEpoch || err?.isDisposed) return;
    post({
      type: "error",
      id,
      message: String(err?.message ?? err),
    });
  }
});
