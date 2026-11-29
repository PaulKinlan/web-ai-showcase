// OPUS-MT FR→EN Neural Translation Web Worker — off-main-thread MarianMT encoder-decoder inference
// via shared ../../lib/webai.js (Transformers.js 3.7.5, CPU WASM q8, 107.47 MB).
//
// Upstream: Helsinki-NLP/opus-mt-fr-en (Apache-2.0)
// ONNX:     Xenova/opus-mt-fr-en (encoder_model_quantized.onnx 50.09 MB + decoder_model_merged_quantized.onnx 57.38 MB)
// API:      pipeline("translation", "Xenova/opus-mt-fr-en", { device: "wasm", dtype: "q8" })

import { TRANSFORMERS_URL } from "../../lib/webai.js";
import {
  ATTENTION_HEADS,
  calcTokensPerSec,
  clampMaxNewTokens,
  clampNumBeams,
  D_MODEL,
  DECODER_LAYERS,
  DEFAULT_MAX_NEW_TOKENS,
  DEFAULT_NUM_BEAMS,
  ENCODER_LAYERS,
  formatSubwordPieces,
  normalizeBeamLadder,
  splitFrenchSentences,
  VOCAB_SIZE,
  WASM_DTYPE,
  WASM_SIZE_MB,
} from "./opus-fr-core.mjs";

let pipe = null;
let device = "wasm";
let loadingPromise = null;
let loadEpoch = 0;
let disposeEpoch = 0;
const cancelledJobs = new Set();

// Strictly FIFO serialization of all ONNX Runtime model operations (load, translate, compare, batch, dispose).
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

async function disposeLoaded() {
  const prevPipe = pipe;
  pipe = null;
  loadingPromise = null;
  if (prevPipe) {
    try {
      await prevPipe.dispose?.();
    } catch {
      // Ignore disposal errors during teardown.
    }
  }
}

function buildReadyPayload() {
  const cfg = pipe?.model?.config || {};
  return {
    type: "ready",
    device,
    dtype: WASM_DTYPE,
    sizeMB: WASM_SIZE_MB,
    vocabSize: cfg.vocab_size ?? VOCAB_SIZE,
    encoderLayers: cfg.encoder_layers ?? ENCODER_LAYERS,
    decoderLayers: cfg.decoder_layers ?? DECODER_LAYERS,
    dModel: cfg.d_model ?? D_MODEL,
    attentionHeads: cfg.encoder_attention_heads ?? ATTENTION_HEADS,
  };
}

async function ensureLoaded({ emitReady = true, reqDisposeEpoch = disposeEpoch } = {}) {
  if (reqDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("Model load cancelled by dispose before start");
  }

  if (pipe) {
    if (emitReady) post(buildReadyPayload());
    return pipe;
  }

  if (loadingPromise) {
    const existing = await loadingPromise;
    if (reqDisposeEpoch !== disposeEpoch || !pipe) {
      throw makeCancelError("Model load cancelled by dispose while awaiting in-flight load");
    }
    if (emitReady) post(buildReadyPayload());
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
    const loadedPipe = await pipeline("translation", "Xenova/opus-mt-fr-en", {
      device: "wasm",
      dtype: "q8",
      progress_callback: postProgress,
    });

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
    return loadedPipe;
  })();

  loadingPromise = task;
  try {
    const resolved = await task;
    if (emitReady && myLoadEpoch === loadEpoch && myDisposeEpoch === disposeEpoch) {
      post(buildReadyPayload());
    }
    return resolved;
  } finally {
    if (loadingPromise === task) {
      loadingPromise = null;
    }
  }
}

function tokenizeSentencePiece(text) {
  const src = String(text ?? "");
  if (!src.trim() || !pipe?.tokenizer) {
    return {
      ids: [],
      tokens: [],
      formatted: formatSubwordPieces([], src),
      nanCount: 0,
    };
  }

  const tok = pipe.tokenizer;
  const enc = tok(src);
  const rawIds = enc?.input_ids?.data ? Array.from(enc.input_ids.data, Number) : [];
  let nanCount = 0;
  const ids = rawIds.map((v) => {
    if (!Number.isFinite(v)) {
      nanCount += 1;
      return 0;
    }
    return v;
  });

  let rawTokens = [];
  if (typeof tok.model?.convert_ids_to_tokens === "function") {
    rawTokens = tok.model.convert_ids_to_tokens(ids);
  } else if (typeof tok.convert_ids_to_tokens === "function") {
    rawTokens = tok.convert_ids_to_tokens(ids);
  } else {
    rawTokens = ids.map((id) => tok.decode([id], { skip_special_tokens: false }));
  }

  return {
    ids,
    tokens: rawTokens,
    formatted: formatSubwordPieces(rawTokens, src),
    nanCount,
  };
}

async function runSingleTranslation(
  text,
  { numBeams = DEFAULT_NUM_BEAMS, maxNewTokens = DEFAULT_MAX_NEW_TOKENS } = {},
) {
  const src = String(text ?? "").trim();
  const beams = clampNumBeams(numBeams);
  const maxTokens = clampMaxNewTokens(maxNewTokens);

  if (!src) {
    return {
      source: "",
      translation: "",
      sourceTokens: formatSubwordPieces([], ""),
      targetTokens: formatSubwordPieces([], ""),
      inTokens: 0,
      outTokens: 0,
      numBeams: beams,
      maxNewTokens: maxTokens,
      ms: 0,
      tokPerSec: 0,
      nanCount: 0,
    };
  }

  const srcInfo = tokenizeSentencePiece(src);
  const t0 = performance.now();
  const out = await pipe(src, {
    num_beams: beams,
    max_new_tokens: maxTokens,
  });
  const ms = Math.max(1, Math.round(performance.now() - t0));
  const translation = String(out?.[0]?.translation_text ?? "").trim();
  const tgtInfo = tokenizeSentencePiece(translation);
  const nanCount = srcInfo.nanCount + tgtInfo.nanCount;
  const outTokens = Math.max(1, tgtInfo.formatted.contentPieces || tgtInfo.ids.length);

  return {
    source: src,
    translation,
    sourceTokens: srcInfo.formatted,
    targetTokens: tgtInfo.formatted,
    inTokens: srcInfo.ids.length,
    outTokens,
    numBeams: beams,
    maxNewTokens: maxTokens,
    ms,
    tokPerSec: calcTokensPerSec(outTokens, ms),
    nanCount,
  };
}

async function translate({
  id,
  text,
  numBeams = DEFAULT_NUM_BEAMS,
  maxNewTokens = DEFAULT_MAX_NEW_TOKENS,
  sentenceAlign = false,
  reqDisposeEpoch = disposeEpoch,
}) {
  const myDisposeEpoch = reqDisposeEpoch;
  if (myDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("Translate cancelled by dispose before start");
  }
  if (!pipe) {
    await ensureLoaded({ emitReady: false, reqDisposeEpoch: myDisposeEpoch });
  }
  const myLoadEpoch = loadEpoch;
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !pipe) {
    throw makeCancelError("Translate cancelled by dispose or reload");
  }

  const src = String(text ?? "").trim();
  const beams = clampNumBeams(numBeams);
  const maxTokens = clampMaxNewTokens(maxNewTokens);
  const t0 = performance.now();
  const sentenceList = src ? (sentenceAlign ? splitFrenchSentences(src) : [src]) : [];
  const sentences = [];
  let totalInTokens = 0;
  let totalOutTokens = 0;
  let totalNanCount = 0;

  for (let i = 0; i < sentenceList.length; i++) {
    if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !pipe) {
      throw makeCancelError("Translate cancelled mid-sentence by dispose or reload");
    }
    const item = await runSingleTranslation(sentenceList[i], {
      numBeams: beams,
      maxNewTokens: maxTokens,
    });
    if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
      throw makeCancelError("Translate result discarded after dispose or reload");
    }
    sentences.push({
      index: i + 1,
      source: item.source,
      translation: item.translation,
      inTokens: item.inTokens,
      outTokens: item.outTokens,
      ms: item.ms,
      sourceTokens: item.sourceTokens,
    });
    totalInTokens += item.inTokens;
    totalOutTokens += item.outTokens;
    totalNanCount += item.nanCount;
    if (sentenceList.length > 1) {
      post({ type: "step", id, done: i + 1, total: sentenceList.length });
    }
  }

  const ms = src ? Math.max(1, Math.round(performance.now() - t0)) : 0;
  const translation = sentences.map((s) => s.translation).join(" ").trim();
  const fullSourceTokens = tokenizeSentencePiece(src);
  const fullTargetTokens = tokenizeSentencePiece(translation);

  post({
    type: "result",
    id,
    source: src,
    translation,
    sentences,
    sourceTokens: fullSourceTokens.formatted,
    targetTokens: fullTargetTokens.formatted,
    inTokens: totalInTokens,
    outTokens: totalOutTokens,
    numBeams: beams,
    maxNewTokens: maxTokens,
    ms,
    tokPerSec: calcTokensPerSec(totalOutTokens, ms),
    nanCount: totalNanCount + fullSourceTokens.nanCount + fullTargetTokens.nanCount,
    device,
    dtype: WASM_DTYPE,
  });
}

async function compareBeams({
  id,
  text,
  widths = [1, 2, 4],
  maxNewTokens = DEFAULT_MAX_NEW_TOKENS,
  reqDisposeEpoch = disposeEpoch,
}) {
  const myDisposeEpoch = reqDisposeEpoch;
  if (myDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("Compare beams cancelled by dispose before start");
  }
  if (!pipe) {
    await ensureLoaded({ emitReady: false, reqDisposeEpoch: myDisposeEpoch });
  }
  const myLoadEpoch = loadEpoch;
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !pipe) {
    throw makeCancelError("Compare beams cancelled by dispose or reload");
  }

  const ladder = normalizeBeamLadder(widths);
  const maxTokens = clampMaxNewTokens(maxNewTokens);
  const t0 = performance.now();
  const runs = [];

  for (let i = 0; i < ladder.length; i++) {
    if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !pipe) {
      throw makeCancelError("Compare beams cancelled between beam passes");
    }
    runs.push(await runSingleTranslation(text, { numBeams: ladder[i], maxNewTokens: maxTokens }));
    post({ type: "step", id, done: i + 1, total: ladder.length });
  }
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
    throw makeCancelError("Compare beams discarded after dispose or reload");
  }

  const totalMs = Math.max(1, Math.round(performance.now() - t0));
  post({
    type: "compareResult",
    id,
    source: String(text ?? "").trim(),
    runs,
    sourceTokens: runs[0]?.sourceTokens ?? formatSubwordPieces([], ""),
    nanCount: runs.reduce((sum, r) => sum + r.nanCount, 0),
    totalMs,
    device,
    dtype: WASM_DTYPE,
  });
}

async function translateBatch({
  id,
  texts = [],
  numBeams = DEFAULT_NUM_BEAMS,
  maxNewTokens = DEFAULT_MAX_NEW_TOKENS,
  reqDisposeEpoch = disposeEpoch,
}) {
  const myDisposeEpoch = reqDisposeEpoch;
  if (myDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("Batch translate cancelled by dispose before start");
  }
  if (!pipe) {
    await ensureLoaded({ emitReady: false, reqDisposeEpoch: myDisposeEpoch });
  }
  const myLoadEpoch = loadEpoch;
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !pipe) {
    throw makeCancelError("Batch translate cancelled by dispose or reload");
  }

  const list = Array.isArray(texts) ? texts : [];
  const beams = clampNumBeams(numBeams);
  const maxTokens = clampMaxNewTokens(maxNewTokens);
  const t0 = performance.now();
  const results = [];
  let totalInTokens = 0;
  let totalOutTokens = 0;
  let totalNanCount = 0;
  let cancelled = false;

  for (let i = 0; i < list.length; i++) {
    // Yield one macrotask so an out-of-band "cancel" message can be dispatched, then stop between items.
    if (i > 0) await new Promise((resolve) => setTimeout(resolve, 0));
    if (cancelledJobs.has(id)) {
      cancelled = true;
      break;
    }
    if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !pipe) {
      throw makeCancelError("Batch translate cancelled mid-batch by dispose or reload");
    }
    const item = await runSingleTranslation(list[i], { numBeams: beams, maxNewTokens: maxTokens });
    if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
      throw makeCancelError("Batch translate discarded after dispose or reload");
    }
    results.push(item);
    totalInTokens += item.inTokens;
    totalOutTokens += item.outTokens;
    totalNanCount += item.nanCount;
    post({ type: "step", id, done: i + 1, total: list.length });
  }
  cancelledJobs.delete(id);

  const ms = Math.max(1, Math.round(performance.now() - t0));
  post({
    type: "batchResult",
    id,
    results,
    total: list.length,
    completed: results.length,
    cancelled,
    totalInTokens,
    totalOutTokens,
    totalNanCount,
    numBeams: beams,
    ms,
    tokPerSec: calcTokensPerSec(totalOutTokens, ms),
    device,
    dtype: WASM_DTYPE,
  });
}

async function tokenizeWords({ id, words = [], reqDisposeEpoch = disposeEpoch }) {
  const myDisposeEpoch = reqDisposeEpoch;
  if (myDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("Tokenize cancelled by dispose before start");
  }
  if (!pipe) {
    await ensureLoaded({ emitReady: false, reqDisposeEpoch: myDisposeEpoch });
  }
  if (myDisposeEpoch !== disposeEpoch || !pipe) {
    throw makeCancelError("Tokenize cancelled by dispose or reload");
  }
  const list = (Array.isArray(words) ? words : []).map((w) => String(w ?? ""));
  let nanCount = 0;
  const items = list.map((word) => {
    const info = tokenizeSentencePiece(word);
    nanCount += info.nanCount;
    return { word, ids: info.ids, formatted: info.formatted };
  });
  post({ type: "tokensResult", id, items, nanCount });
}

self.addEventListener("message", async (e) => {
  const data = e.data || {};
  const { type, id } = data;
  try {
    if (type === "dispose") {
      // Increment epochs synchronously before enqueueing so any queued/in-flight op aborts cleanly.
      disposeEpoch += 1;
      loadEpoch += 1;
      await enqueueOp(async () => {
        await disposeLoaded();
      });
      return;
    }

    if (type === "cancel") {
      // Out-of-band (never queued): the running batch loop checks this flag between items.
      if (id != null) cancelledJobs.add(id);
      return;
    }

    if (type === "load") {
      const reqDisposeEpoch = disposeEpoch;
      await enqueueOp(() => ensureLoaded({ emitReady: true, reqDisposeEpoch }));
    } else if (type === "translate") {
      const reqDisposeEpoch = disposeEpoch;
      await enqueueOp(() =>
        translate({
          id,
          text: data.text,
          numBeams: data.numBeams ?? DEFAULT_NUM_BEAMS,
          maxNewTokens: data.maxNewTokens ?? DEFAULT_MAX_NEW_TOKENS,
          sentenceAlign: Boolean(data.sentenceAlign),
          reqDisposeEpoch,
        })
      );
    } else if (type === "compareBeams") {
      const reqDisposeEpoch = disposeEpoch;
      await enqueueOp(() =>
        compareBeams({
          id,
          text: data.text,
          widths: data.widths,
          maxNewTokens: data.maxNewTokens ?? DEFAULT_MAX_NEW_TOKENS,
          reqDisposeEpoch,
        })
      );
    } else if (type === "translateBatch") {
      const reqDisposeEpoch = disposeEpoch;
      await enqueueOp(() =>
        translateBatch({
          id,
          texts: data.texts,
          numBeams: data.numBeams ?? DEFAULT_NUM_BEAMS,
          maxNewTokens: data.maxNewTokens ?? DEFAULT_MAX_NEW_TOKENS,
          reqDisposeEpoch,
        })
      );
    } else if (type === "tokenizeWords") {
      const reqDisposeEpoch = disposeEpoch;
      await enqueueOp(() => tokenizeWords({ id, words: data.words, reqDisposeEpoch }));
    }
  } catch (err) {
    if (err?.cancelledByEpoch) return;
    post({
      type: "error",
      id,
      message: String(err?.message ?? err),
    });
  }
});
