// mBERT Uncased Web Worker — off-main-thread 102-language fill-mask inference
// via shared ../../lib/webai.js (Transformers.js 3.7.5, CPU WASM q8, 171.59 MB total download).
//
// Upstream: google-bert/bert-base-multilingual-uncased (Apache-2.0, 12-layer BertForMaskedLM, 102 langs)
// ONNX:     Xenova/bert-base-multilingual-uncased (onnx/model_quantized.onnx 169.02 MB + tokenizer.json 2.56 MB + configs)
// Pipeline: pipeline("fill-mask", "Xenova/bert-base-multilingual-uncased", { device: "wasm", dtype: "q8" })

import { TRANSFORMERS_URL } from "../../lib/webai.js";
import {
  applyAllMaskSlots,
  buildWordPieceChips,
  computeDistributionMetrics,
  computeWordPieceDiagnostics,
  countMaskTokens,
  MASK_TOKEN_ID,
  MAX_SEQ_LEN,
  VOCAB_SIZE,
  WASM_DTYPE,
  WASM_SIZE_MB,
} from "./mbert-uncased-core.mjs";

let pipe = null;
let device = "wasm";
let loadingPromise = null;
let loadEpoch = 0;
let disposeEpoch = 0;

// Strictly FIFO serialization of all ONNX Runtime model operations (load, fill, dispose).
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
  const prevPipe = pipe;
  pipe = null;
  loadingPromise = null;
  if (prevPipe) {
    try {
      await prevPipe.dispose?.();
    } catch {
      // Ignore pipeline disposal error on release.
    }
    try {
      await prevPipe.model?.dispose?.();
    } catch {
      // Ignore model disposal error on release.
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
        maskToken: pipe.tokenizer?.mask_token || "[MASK]",
        vocabSize: Number(pipe.model?.config?.vocab_size ?? VOCAB_SIZE),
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
        maskToken: pipe.tokenizer?.mask_token || "[MASK]",
        vocabSize: Number(pipe.model?.config?.vocab_size ?? VOCAB_SIZE),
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
      "fill-mask",
      "Xenova/bert-base-multilingual-uncased",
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
        maskToken: resolved.tokenizer?.mask_token || "[MASK]",
        vocabSize: Number(resolved.model?.config?.vocab_size ?? VOCAB_SIZE),
      });
    }
    return resolved;
  } finally {
    if (loadingPromise === task) {
      loadingPromise = null;
    }
  }
}

function vocabPiece(tok, id) {
  const vocab = tok?.model?.vocab;
  const fromVocab = Array.isArray(vocab) ? vocab[id] : vocab?.[id];
  if (typeof fromVocab === "string" && fromVocab.length > 0) return fromVocab;
  try {
    return tok.decode([id], { skip_special_tokens: false, clean_up_tokenization_spaces: false });
  } catch {
    return String(id);
  }
}

async function inspectTokens(text) {
  const tok = pipe.tokenizer;
  const fullEnc = await tok(text, { truncation: false });
  const allIds = Array.from(fullEnc?.input_ids?.data || [], Number);
  const maskId = Number(tok?.mask_token_id ?? MASK_TOKEN_ID);
  const tokenCount = allIds.length;
  const truncated = tokenCount > MAX_SEQ_LEN;
  const clippedIds = truncated ? allIds.slice(0, MAX_SEQ_LEN) : allIds;
  const maskPositions = [];
  for (let i = 0; i < clippedIds.length; i++) {
    if (clippedIds[i] === maskId) maskPositions.push(i);
  }
  const rawPieces = clippedIds.map((id) => ({ id, piece: vocabPiece(tok, id) }));
  const wordPieceChips = buildWordPieceChips(rawPieces);
  const diagnostics = computeWordPieceDiagnostics(rawPieces, text);
  return {
    tokenCount,
    truncated,
    maskPositions,
    wordPieceChips,
    diagnostics,
  };
}

function summarizeLogitsAtPosition(logitsData, vocabSize, pos) {
  const start = pos * vocabSize;
  const end = start + vocabSize;
  let max = -Infinity;
  let nanCount = 0;
  for (let i = start; i < end; i++) {
    const v = logitsData[i];
    if (!Number.isFinite(v)) {
      nanCount += 1;
      continue;
    }
    if (v > max) max = v;
  }
  if (!Number.isFinite(max)) {
    return { max: 0, sumExp: 1, fullEntropyBits: NaN, nanCount: Math.max(1, nanCount), start };
  }
  let sumExp = 0;
  for (let i = start; i < end; i++) {
    const v = logitsData[i];
    if (Number.isFinite(v)) sumExp += Math.exp(v - max);
  }
  if (!(sumExp > 0)) sumExp = 1;
  let fullEntropyBits = 0;
  for (let i = start; i < end; i++) {
    const v = logitsData[i];
    if (!Number.isFinite(v)) continue;
    const p = Math.exp(v - max) / sumExp;
    if (p > 0) fullEntropyBits -= p * Math.log2(p);
  }
  return { max, sumExp, fullEntropyBits, nanCount, start };
}

async function runSingleFill({ text, topk = 8, includeRawLogits = true }) {
  const src = String(text ?? "");
  const declaredMasks = countMaskTokens(src);
  if (declaredMasks === 0) {
    throw new Error("Input must contain at least one exact [MASK] token.");
  }

  const t0 = performance.now();
  const tokInfo = await inspectTokens(src);
  if (tokInfo.maskPositions.length === 0) {
    throw new Error(
      `All [MASK] tokens fell past the ${MAX_SEQ_LEN}-token WordPiece context limit.`,
    );
  }

  const k = Math.max(1, Math.min(25, Math.floor(Number(topk) || 8)));
  const rawPipe = await pipe(src, { top_k: k });
  const slotGroups = tokInfo.maskPositions.length === 1
    ? [Array.isArray(rawPipe) ? rawPipe : []]
    : (Array.isArray(rawPipe) ? rawPipe : []);

  let logitsData = null;
  let vocabSize = Number(pipe.model?.config?.vocab_size ?? VOCAB_SIZE);
  if (includeRawLogits) {
    const truncEnc = await pipe.tokenizer(src, { truncation: true, max_length: MAX_SEQ_LEN });
    const out = await pipe.model(truncEnc);
    logitsData = out?.logits?.data || null;
    if (out?.logits?.dims?.length >= 3) {
      vocabSize = Number(out.logits.dims[2]) || vocabSize;
    }
  }

  const slots = tokInfo.maskPositions.map((pos, slotIdx) => {
    const predsRaw = Array.isArray(slotGroups[slotIdx]) ? slotGroups[slotIdx] : [];
    const logitStats = logitsData ? summarizeLogitsAtPosition(logitsData, vocabSize, pos) : null;
    const enriched = predsRaw.map((p) => {
      const tid = Number(p?.token ?? -1);
      const rawPiece = tid >= 0 ? vocabPiece(pipe.tokenizer, tid) : "";
      const rawLogit = logitStats && tid >= 0 && tid < vocabSize
        ? Number(logitsData[logitStats.start + tid])
        : null;
      return {
        token: tid,
        token_str: p?.token_str ?? "",
        rawPiece,
        prob: Number(p?.score ?? 0),
        rawLogit,
        sequence: p?.sequence ?? "",
      };
    });
    const metrics = computeDistributionMetrics(
      enriched,
      logitStats ? logitStats.fullEntropyBits : null,
    );
    const totalNan = metrics.nanCount + (logitStats ? logitStats.nanCount : 0);
    return {
      slotIndex: slotIdx,
      tokenPosition: pos,
      ...metrics,
      nanCount: totalNan,
    };
  });

  const ms = Math.max(1, Math.round(performance.now() - t0));
  const totalNanCount = slots.reduce((acc, s) => acc + s.nanCount, 0);
  const firstSlot = slots[0] || {
    predictions: [],
    topToken: "–",
    topProb: 0,
    topLogit: null,
    entropyBits: 0,
    topkMass: 0,
    top1ShareOfTopK: 0,
    nanCount: 0,
  };
  const completedText = applyAllMaskSlots(src, slots.map((s) => s.topToken));

  return {
    text: src,
    completedText,
    maskCount: tokInfo.maskPositions.length,
    tokenCount: tokInfo.tokenCount,
    truncated: tokInfo.truncated,
    wordPieceChips: tokInfo.wordPieceChips,
    diagnostics: {
      contentTokenCount: tokInfo.diagnostics.contentTokenCount,
      continuationCount: tokInfo.diagnostics.continuationCount,
      unkCount: tokInfo.diagnostics.unkCount,
      continuationRatio: tokInfo.diagnostics.continuationRatio,
      fertility: tokInfo.diagnostics.fertility,
      tokensPerChar: tokInfo.diagnostics.tokensPerChar,
      scriptBucket: tokInfo.diagnostics.scriptBucket,
      hasDiacritics: tokInfo.diagnostics.hasDiacritics,
      hasUppercase: tokInfo.diagnostics.hasUppercase,
    },
    slots,
    predictions: firstSlot.predictions,
    topToken: firstSlot.topToken,
    topProb: firstSlot.topProb,
    topLogit: firstSlot.topLogit,
    entropyBits: firstSlot.entropyBits,
    topkMass: firstSlot.topkMass,
    top1ShareOfTopK: firstSlot.top1ShareOfTopK,
    nanCount: totalNanCount,
    ms,
    device,
    dtype: WASM_DTYPE,
  };
}

async function fill(
  { id, text, topk = 8, includeRawLogits = true, reqDisposeEpoch = disposeEpoch },
) {
  const myDisposeEpoch = reqDisposeEpoch;
  if (myDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("Fill-mask cancelled by dispose before start");
  }
  if (!pipe) {
    await ensureLoaded({ emitReady: false, reqDisposeEpoch: myDisposeEpoch });
  }
  const myLoadEpoch = loadEpoch;
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !pipe) {
    throw makeCancelError("Fill-mask cancelled by dispose or reload");
  }

  const res = await runSingleFill({ text, topk, includeRawLogits });
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
    throw makeCancelError("Fill-mask result discarded after dispose or reload");
  }

  post({ type: "result", id, ...res });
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
    } else if (type === "fill") {
      await enqueueOp(() =>
        fill({
          id,
          text: data.text,
          topk: data.topk,
          includeRawLogits: data.includeRawLogits !== false,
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
