// FinBERT Financial Sentiment Web Worker — off-main-thread 3-class text classification
// via shared ../../lib/webai.js (Transformers.js 3.7.5, CPU WASM q8, 110.72 MB).
//
// Upstream: ProsusAI/finbert (CC-BY-NC-SA-4.0)
// ONNX:     Xenova/finbert (onnx/model_quantized.onnx, 110,717,965 B)
// Pipeline: pipeline("text-classification", "Xenova/finbert", { device: "wasm", dtype: "q8" })
//           with { top_k: 3 } over config.id2label { 0: "positive", 1: "negative", 2: "neutral" }.

import { TRANSFORMERS_URL } from "../../lib/webai.js";
import {
  buildLeaveOneOutVariants,
  computeLeaveOneOutAttribution,
  ID2LABEL,
  MAX_SEQ_LEN,
  normalizeScores,
  WASM_DTYPE,
  WASM_SIZE_MB,
} from "./finbert-core.mjs";

let pipe = null;
let device = "wasm";
let modelId2Label = ID2LABEL;
let loadingPromise = null;
let loadEpoch = 0;
let disposeEpoch = 0;

// Strictly FIFO serialization of all ONNX Runtime model operations (load, classify, classifyBatch, attribute, dispose).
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

// Note: disposeLoaded() MUST NOT increment disposeEpoch (single synchronous bump happens in type === "dispose").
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
    if (emitReady) {
      post({
        type: "ready",
        device,
        dtype: WASM_DTYPE,
        sizeMB: WASM_SIZE_MB,
        id2label: modelId2Label,
      });
    }
    return pipe;
  }

  if (loadingPromise) {
    const existing = await loadingPromise;
    if (reqDisposeEpoch !== disposeEpoch || !pipe) {
      throw makeCancelError("Coalesced model load cancelled by dispose");
    }
    if (emitReady) {
      post({
        type: "ready",
        device,
        dtype: WASM_DTYPE,
        sizeMB: WASM_SIZE_MB,
        id2label: modelId2Label,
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

    // Literal quoted model ID at pipeline call site.
    const loadedPipe = await pipeline(
      "text-classification",
      "Xenova/finbert",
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
    if (emitReady) {
      post({
        type: "ready",
        device,
        dtype: WASM_DTYPE,
        sizeMB: WASM_SIZE_MB,
        id2label: modelId2Label,
      });
    }
    return resolved;
  } finally {
    if (loadingPromise === task) {
      loadingPromise = null;
    }
  }
}

async function inspectWordPieces(text) {
  try {
    const tok = pipe.tokenizer;
    const enc = await tok(text, { truncation: false });
    const ids = Array.from(enc?.input_ids?.data ?? [], Number);
    const tokenCount = ids.length;
    const truncated = tokenCount > MAX_SEQ_LEN;
    const unkId = Number(tok.unk_token_id ?? 100);
    const clsId = Number(tok.cls_token_id ?? 101);
    const sepId = Number(tok.sep_token_id ?? 102);
    const vocab = tok.model?.vocab || null;

    let unkCount = 0;
    let subwordCount = 0;
    const pieces = [];
    const maxPreview = 64;

    for (let i = 0; i < ids.length; i++) {
      const id = ids[i];
      if (id === unkId) unkCount += 1;
      const vocabTok = Array.isArray(vocab) ? vocab[id] : vocab?.[id];
      const tokenStr = typeof vocabTok === "string"
        ? vocabTok
        : tok.decode([id], { skip_special_tokens: false, clean_up_tokenization_spaces: false });
      const isSpecial = id === clsId || id === sepId;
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

async function readRawLogits(text) {
  try {
    const enc = await pipe.tokenizer(text, { truncation: true, padding: true });
    const modelOut = await pipe.model(enc);
    const data = modelOut?.logits?.data;
    return data ? Array.from(data, Number) : null;
  } catch {
    return null;
  }
}

async function runSingleClassify(text, { includeTokens = true, includeLogits = true } = {}) {
  const src = String(text ?? "");
  if (!src.trim()) {
    return {
      text: src,
      ...normalizeScores([], null),
      tokenCount: 0,
      truncated: false,
      unkCount: 0,
      subwordCount: 0,
      pieces: [],
    };
  }

  const tokenInfo = includeTokens
    ? await inspectWordPieces(src)
    : { tokenCount: 0, truncated: false, unkCount: 0, subwordCount: 0, pieces: [] };
  const rawScores = await pipe(src, { top_k: 3 });
  const rawLogits = includeLogits ? await readRawLogits(src) : null;
  const norm = normalizeScores(rawScores, rawLogits);

  return {
    text: src,
    ...norm,
    tokenCount: tokenInfo.tokenCount,
    truncated: tokenInfo.truncated,
    unkCount: tokenInfo.unkCount,
    subwordCount: tokenInfo.subwordCount,
    pieces: tokenInfo.pieces,
  };
}

async function classify({
  id,
  text,
  includeTokens = true,
  includeLogits = true,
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
  const out = await runSingleClassify(text, { includeTokens, includeLogits });
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
    throw makeCancelError("Classify result discarded after dispose or reload");
  }

  const elapsedMs = Math.max(0.1, performance.now() - t0);
  const ms = Math.round(elapsedMs);

  post({
    type: "result",
    id,
    ...out,
    ms,
    device,
    dtype: WASM_DTYPE,
    id2label: modelId2Label,
  });
}

async function classifyBatch({
  id,
  items = [],
  includeLogits = false,
  includeTokens = false,
  reqDisposeEpoch = disposeEpoch,
}) {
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
    const itemOut = await runSingleClassify(itemText, { includeTokens, includeLogits });
    if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
      throw makeCancelError("Batch classify result discarded after dispose or reload");
    }
    totalNanCount += itemOut.nanCount;
    results.push({
      ...(typeof entry === "object" && entry !== null ? entry : {}),
      ...itemOut,
    });
  }

  const ms = Math.round(Math.max(0.1, performance.now() - t0));
  post({
    type: "batchResult",
    id,
    results,
    totalNanCount,
    ms,
    device,
    dtype: WASM_DTYPE,
    id2label: modelId2Label,
  });
}

async function attribute({ id, text, reqDisposeEpoch = disposeEpoch }) {
  const myDisposeEpoch = reqDisposeEpoch;
  if (myDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("Attribution cancelled by dispose before start");
  }
  if (!pipe) {
    await ensureLoaded({ emitReady: false, reqDisposeEpoch: myDisposeEpoch });
  }
  const myLoadEpoch = loadEpoch;
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !pipe) {
    throw makeCancelError("Attribution cancelled by dispose or reload");
  }

  const src = String(text ?? "").trim();
  const { words, variants } = buildLeaveOneOutVariants(src);
  if (!words.length) {
    const emptyNorm = normalizeScores([]);
    post({
      type: "attrResult",
      id,
      text: src,
      ...emptyNorm,
      words: [],
      attribution: computeLeaveOneOutAttribution([], emptyNorm, []),
      passes: 0,
      ms: 0,
      device,
      dtype: WASM_DTYPE,
    });
    return;
  }

  const t0 = performance.now();
  const normResults = [];
  for (let i = 0; i < variants.length; i++) {
    if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
      throw makeCancelError("Attribution cancelled mid-pass by dispose or reload");
    }
    const raw = await pipe(variants[i], { top_k: 3 });
    normResults.push(normalizeScores(raw));
  }

  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
    throw makeCancelError("Attribution result discarded after dispose or reload");
  }

  const baseline = normResults[0];
  const attribution = computeLeaveOneOutAttribution(words, baseline, normResults.slice(1));
  const totalNanCount = normResults.reduce((s, r) => s + r.nanCount, 0);
  const ms = Math.round(Math.max(0.1, performance.now() - t0));

  post({
    type: "attrResult",
    id,
    text: src,
    ...baseline,
    nanCount: totalNanCount,
    words,
    attribution,
    passes: variants.length,
    ms,
    device,
    dtype: WASM_DTYPE,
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
      await enqueueOp(async () => {
        await disposeLoaded();
        post({ type: "disposed" });
      });
      return;
    }

    if (type === "load") {
      await enqueueOp(() => ensureLoaded({ emitReady: true, reqDisposeEpoch }));
    } else if (type === "classify") {
      await enqueueOp(() =>
        classify({
          id,
          text: data.text,
          includeTokens: data.includeTokens !== false,
          includeLogits: data.includeLogits !== false,
          reqDisposeEpoch,
        })
      );
    } else if (type === "classifyBatch") {
      await enqueueOp(() =>
        classifyBatch({
          id,
          items: data.items,
          includeLogits: Boolean(data.includeLogits),
          includeTokens: Boolean(data.includeTokens),
          reqDisposeEpoch,
        })
      );
    } else if (type === "attribute") {
      await enqueueOp(() => attribute({ id, text: data.text, reqDisposeEpoch }));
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
