// OPUS-MT French→Spanish (Helsinki-NLP/opus-mt-fr-es → Xenova/opus-mt-fr-es) Web Worker.
// Runs MarianMT direct zero-pivot FR→ES encoder-decoder translation strictly off the main thread
// via shared Transformers.js (../../lib/webai.js) on CPU WebAssembly (q8: encoder 57.93 MB +
// decoder_model_merged 65.28 MB + tokenizer 7.58 MB + configs = 130.79 MB first visit, Apache-2.0).
//
// Strict lifecycle guarantees:
//   - Synchronous pre-enqueueOp reqDisposeEpoch capture for load/translate/compareBeams/inspectWords/translateBatch.
//   - Single synchronous disposeEpoch/loadEpoch bump inside type === "dispose" ONLY.
//   - Cancelled operations throw err.cancelledByEpoch = true & err.isDisposed = true (suppressed, never emitted as errors).
//   - Strictly FIFO-serialized opQueue for all Transformers.js WASM calls.
//   - Genuine pipe.dispose?.() + pipe.model?.dispose?.() teardown on Release from memory.

import { TRANSFORMERS_URL } from "../../lib/webai.js";
import {
  clampLengthPenalty,
  clampMaxNewTokens,
  clampNumBeams,
  computeTranslationMetrics,
  DECODER_BYTES,
  DEVICE,
  DTYPE,
  ENCODER_BYTES,
  MODEL_MAX_LENGTH,
  MODEL_SIZE_MB,
  MODEL_TOTAL_BYTES,
  MODEL_VOCAB_SIZE,
  ONNX_WEIGHTS_BYTES,
  splitFrenchSentences,
} from "./opus-fres-core.mjs";

let mod = null;
let pipe = null;
let loadingPromise = null;
let loadEpoch = 0;
let disposeEpoch = 0;

let opQueue = Promise.resolve();
let activeBatchJobId = 0;
const cancelledBatchIds = new Set();

function post(msg) {
  self.postMessage(msg);
}

function enqueueOp(fn) {
  const next = opQueue.then(fn, fn);
  opQueue = next.catch(() => {});
  return next;
}

function makeCancelledError(message = "Operation cancelled by dispose/reload epoch") {
  const err = new Error(message);
  err.cancelledByEpoch = true;
  err.isDisposed = true;
  return err;
}

function assertEpoch(myLoadEpoch, myDisposeEpoch) {
  if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
    throw makeCancelledError();
  }
}

const lastProgressAt = new Map();
function postProgress(p, myLoadEpoch, myDisposeEpoch) {
  if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) return;
  if (!p || p.status !== "progress") {
    post({ type: "progress", p });
    return;
  }
  const key = String(p.file || p.name || "");
  const now = performance.now();
  const prev = lastProgressAt.get(key) || 0;
  const finished = p.total && p.loaded >= p.total;
  if (finished || now - prev >= 140) {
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

async function disposePipelineInstance(instance) {
  if (!instance) return;
  try {
    await instance.dispose?.();
  } catch {
    // Ignore pipeline disposal errors during teardown.
  }
  try {
    await instance.model?.dispose?.();
  } catch {
    // Ignore model disposal errors if already released by pipe.dispose().
  }
}

async function disposeLoaded() {
  loadingPromise = null;
  const oldPipe = pipe;
  pipe = null;
  await disposePipelineInstance(oldPipe);
}

/** Coalesced pipeline loader using literal "Xenova/opus-mt-fr-es" (q8 WASM via shared TRANSFORMERS_URL). */
async function ensureLoaded(
  { emitReady = true, loadId = null, reqDisposeEpoch = disposeEpoch } = {},
) {
  if (reqDisposeEpoch !== disposeEpoch) {
    throw makeCancelledError("OPUS-MT FR→ES load cancelled by dispose");
  }
  const info = {
    device: DEVICE,
    dtype: DTYPE,
    sizeMB: MODEL_SIZE_MB,
    vocabSize: MODEL_VOCAB_SIZE,
    maxLength: MODEL_MAX_LENGTH,
    encoderBytes: ENCODER_BYTES,
    decoderBytes: DECODER_BYTES,
    onnxBytes: ONNX_WEIGHTS_BYTES,
    totalBytes: MODEL_TOTAL_BYTES,
  };

  if (loadingPromise) {
    await loadingPromise;
    if (reqDisposeEpoch !== disposeEpoch || !pipe) {
      throw makeCancelledError(
        "OPUS-MT FR→ES load cancelled by dispose while awaiting in-flight load",
      );
    }
    if (emitReady) {
      post({ type: "ready", ...info, loadId });
    }
    return info;
  }
  if (pipe) {
    if (emitReady) post({ type: "ready", ...info, loadId });
    return info;
  }

  const myLoadEpoch = ++loadEpoch;
  const myDisposeEpoch = reqDisposeEpoch;
  const isStale = () => myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch;

  const task = (async () => {
    if (!mod) mod = await importWithRetry(TRANSFORMERS_URL);
    if (isStale()) throw makeCancelledError("OPUS-MT FR→ES load cancelled by dispose or reload");

    const { pipeline, env } = mod;
    env.allowLocalModels = false;

    const created = await pipeline("translation", "Xenova/opus-mt-fr-es", {
      device: "wasm",
      dtype: "q8",
      progress_callback: (p) => postProgress(p, myLoadEpoch, myDisposeEpoch),
    });

    if (isStale()) {
      await disposePipelineInstance(created);
      throw makeCancelledError("OPUS-MT FR→ES load cancelled by dispose or reload");
    }
    pipe = created;
    return info;
  })();

  loadingPromise = task;
  try {
    const result = await task;
    if (emitReady && !isStale()) post({ type: "ready", ...result, loadId });
    return result;
  } finally {
    if (loadingPromise === task) loadingPromise = null;
  }
}

/** Extract real MarianTokenizer SentencePiece token IDs & human-readable subword pieces. */
export function inspectTokens(activePipe, text, maxPreview = 96) {
  const src = String(text ?? "");
  if (!src.trim() || !activePipe?.tokenizer) {
    return { count: 0, truncated: false, tokens: [], nonFiniteIds: 0 };
  }
  const enc = activePipe.tokenizer(src, { truncation: false });
  const rawIds = enc?.input_ids?.data ? Array.from(enc.input_ids.data, Number) : [];
  let nonFiniteIds = 0;
  for (const id of rawIds) {
    if (!Number.isFinite(id)) nonFiniteIds += 1;
  }
  const count = rawIds.length;
  const previewIds = maxPreview > 0 ? rawIds.slice(0, maxPreview) : [];

  let pieces = [];
  if (previewIds.length > 0) {
    try {
      if (typeof activePipe.tokenizer.model?.convert_ids_to_tokens === "function") {
        pieces = activePipe.tokenizer.model.convert_ids_to_tokens(previewIds);
      } else if (typeof activePipe.tokenizer.convert_ids_to_tokens === "function") {
        pieces = activePipe.tokenizer.convert_ids_to_tokens(previewIds);
      }
    } catch {
      pieces = [];
    }
  }

  const tokens = previewIds.map((id, idx) => {
    let piece = pieces[idx];
    if (piece == null) {
      try {
        piece = activePipe.tokenizer.decode([id], { skip_special_tokens: false });
      } catch {
        piece = `#${id}`;
      }
    }
    return { id, piece: String(piece) };
  });

  return {
    count,
    truncated: count > MODEL_MAX_LENGTH,
    tokens,
    nonFiniteIds,
  };
}

/** Compute real NaN / non-finite anomaly count for a single translation pass. */
function countTranslationAnomalies({ ms, tokInfo, outTokInfo, outTokens, translation }) {
  let nanCount = 0;
  if (!Number.isFinite(ms) || ms < 0) nanCount += 1;
  if (!Number.isFinite(tokInfo.count)) nanCount += 1;
  if (!Number.isFinite(outTokInfo.count)) nanCount += 1;
  if (!Number.isFinite(outTokens)) nanCount += 1;
  nanCount += tokInfo.nonFiniteIds || 0;
  nanCount += outTokInfo.nonFiniteIds || 0;
  if (/\bNaN\b/.test(translation)) nanCount += 1;
  return nanCount;
}

/** Run one MarianMT FR→ES translation pass with optional TextStreamer streaming (beam=1). */
async function runSingleTranslation(text, opts, myLoadEpoch, myDisposeEpoch, onStream = null) {
  assertEpoch(myLoadEpoch, myDisposeEpoch);
  const src = String(text ?? "").trim();
  if (!src) {
    return {
      source: "",
      translation: "",
      inTokens: 0,
      outTokens: 0,
      ms: 0,
      truncated: false,
      nanCount: 0,
      tokens: [],
    };
  }

  const beams = clampNumBeams(opts?.numBeams);
  const lengthPenalty = clampLengthPenalty(opts?.lengthPenalty);
  const maxNewTokens = clampMaxNewTokens(opts?.maxNewTokens);
  const tokInfo = inspectTokens(pipe, src, opts?.includeTokens ? 96 : 0);

  const tokenTimes = [];
  const genOpts = {
    num_beams: beams,
    length_penalty: lengthPenalty,
    max_new_tokens: maxNewTokens,
    truncation: true,
  };

  const TextStreamerCtor = mod?.TextStreamer;
  if (beams === 1 && typeof onStream === "function" && TextStreamerCtor) {
    let partial = "";
    genOpts.streamer = new TextStreamerCtor(pipe.tokenizer, {
      skip_prompt: true,
      skip_special_tokens: true,
      callback_function: (chunk) => {
        if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) return;
        partial += chunk;
        onStream(partial);
      },
      token_callback_function: () => {
        tokenTimes.push(performance.now());
      },
    });
  }

  const t0 = performance.now();
  const out = await pipe(src, genOpts);
  const ms = Math.round((performance.now() - t0) * 10) / 10;
  assertEpoch(myLoadEpoch, myDisposeEpoch);

  const translation = String(out?.[0]?.translation_text ?? "").trim();
  const outTokInfo = inspectTokens(pipe, translation, 0);
  const outTokens = tokenTimes.length > 0 ? tokenTimes.length : outTokInfo.count;
  const nanCount = countTranslationAnomalies({ ms, tokInfo, outTokInfo, outTokens, translation });

  return {
    source: src,
    translation,
    inTokens: tokInfo.count,
    outTokens,
    ms,
    truncated: tokInfo.truncated,
    nanCount,
    tokens: opts?.includeTokens ? tokInfo.tokens : [],
  };
}

async function handleTranslate(id, payload, reqDisposeEpoch) {
  if (reqDisposeEpoch !== disposeEpoch) throw makeCancelledError();
  if (!pipe) await ensureLoaded({ emitReady: false, reqDisposeEpoch });
  if (reqDisposeEpoch !== disposeEpoch || !pipe) throw makeCancelledError();
  const myLoadEpoch = loadEpoch;

  const text = String(payload?.text ?? "").trim();
  if (!text) throw new Error("Please enter French text to translate.");

  const beams = clampNumBeams(payload?.numBeams);
  const lengthPenalty = clampLengthPenalty(payload?.lengthPenalty);
  const maxNewTokens = clampMaxNewTokens(payload?.maxNewTokens);
  const shouldSplit = payload?.splitSentences !== false;
  const includeTokens = payload?.includeTokens !== false;

  const chunks = shouldSplit ? splitFrenchSentences(text, { maxChars: 260 }) : [text];
  const tAll0 = performance.now();
  const segments = [];
  let totalInTokens = 0;
  let totalOutTokens = 0;
  let anyTruncated = false;
  let nanCount = 0;

  if (chunks.length === 1) {
    const res = await runSingleTranslation(
      chunks[0],
      { numBeams: beams, lengthPenalty, maxNewTokens, includeTokens },
      myLoadEpoch,
      reqDisposeEpoch,
      (partial) => post({ type: "stream", id, text: partial }),
    );
    segments.push(res);
    totalInTokens = res.inTokens;
    totalOutTokens = res.outTokens;
    anyTruncated = res.truncated;
    nanCount += res.nanCount;
  } else {
    for (let i = 0; i < chunks.length; i++) {
      await new Promise((r) => setTimeout(r, 0));
      assertEpoch(myLoadEpoch, reqDisposeEpoch);
      if (cancelledBatchIds.has(id)) {
        cancelledBatchIds.delete(id);
        throw makeCancelledError("Translation cancelled");
      }
      const res = await runSingleTranslation(
        chunks[i],
        { numBeams: beams, lengthPenalty, maxNewTokens, includeTokens: false },
        myLoadEpoch,
        reqDisposeEpoch,
        null,
      );
      segments.push(res);
      totalInTokens += res.inTokens;
      totalOutTokens += res.outTokens;
      if (res.truncated) anyTruncated = true;
      nanCount += res.nanCount;
      post({
        type: "batchProgress",
        id,
        step: i + 1,
        total: chunks.length,
        partialTranslation: segments.map((s) => s.translation).join(" "),
      });
    }
  }

  const fullTok = includeTokens
    ? inspectTokens(pipe, text, 96)
    : { count: totalInTokens, truncated: anyTruncated, tokens: [], nonFiniteIds: 0 };
  const totalMs = Math.round((performance.now() - tAll0) * 10) / 10;
  const translation = segments.map((s) => s.translation).filter(Boolean).join(" ");
  const outTok = includeTokens
    ? inspectTokens(pipe, translation, 96)
    : { count: totalOutTokens, truncated: false, tokens: [], nonFiniteIds: 0 };
  const metrics = computeTranslationMetrics({
    source: text,
    translation,
    inTokens: totalInTokens,
    outTokens: totalOutTokens,
    ms: totalMs,
  });

  post({
    type: "result",
    mode: "translate",
    id,
    translation,
    segments: segments.map((
      { source, translation: t, inTokens, outTokens, ms, truncated, nanCount: segNan },
    ) => ({
      source,
      translation: t,
      inTokens,
      outTokens,
      ms,
      truncated,
      nanCount: segNan,
    })),
    tokens: fullTok.tokens,
    outTokenPieces: outTok.tokens,
    inTokens: totalInTokens,
    outTokens: totalOutTokens,
    truncated: anyTruncated,
    nanCount: nanCount + (fullTok.nonFiniteIds || 0) + (outTok.nonFiniteIds || 0),
    beams,
    lengthPenalty,
    maxNewTokens,
    ms: totalMs,
    metrics,
    device: DEVICE,
    dtype: DTYPE,
  });
}

async function handleCompareBeams(id, payload, reqDisposeEpoch) {
  if (reqDisposeEpoch !== disposeEpoch) throw makeCancelledError();
  if (!pipe) await ensureLoaded({ emitReady: false, reqDisposeEpoch });
  if (reqDisposeEpoch !== disposeEpoch || !pipe) throw makeCancelledError();
  const myLoadEpoch = loadEpoch;

  const text = String(payload?.text ?? "").trim();
  if (!text) throw new Error("Please enter French text to compare Beam 1 vs Beam 2 vs Beam 4.");

  const lengthPenalty = clampLengthPenalty(payload?.lengthPenalty);
  const maxNewTokens = clampMaxNewTokens(payload?.maxNewTokens ?? 192);
  const beamWidths = Array.isArray(payload?.beams) && payload.beams.length
    ? payload.beams.map((b) => clampNumBeams(b))
    : [1, 2, 4];

  const runs = [];
  let tokInfo = { tokens: [], inTokens: 0, truncated: false };
  let totalNan = 0;

  for (let i = 0; i < beamWidths.length; i++) {
    const b = beamWidths[i];
    const r = await runSingleTranslation(
      text,
      { numBeams: b, lengthPenalty, maxNewTokens, includeTokens: i === 0 },
      myLoadEpoch,
      reqDisposeEpoch,
      null,
    );
    assertEpoch(myLoadEpoch, reqDisposeEpoch);
    if (i === 0) {
      tokInfo = { tokens: r.tokens, inTokens: r.inTokens, truncated: r.truncated };
    }
    totalNan += r.nanCount;
    runs.push({
      beams: b,
      lengthPenalty,
      translation: r.translation,
      outTokens: r.outTokens,
      ms: r.ms,
      nanCount: r.nanCount,
      metrics: computeTranslationMetrics({
        source: text,
        translation: r.translation,
        inTokens: r.inTokens,
        outTokens: r.outTokens,
        ms: r.ms,
      }),
    });
  }

  post({
    type: "result",
    mode: "compareBeams",
    id,
    source: text,
    lengthPenalty,
    maxNewTokens,
    tokens: tokInfo.tokens,
    inTokens: tokInfo.inTokens,
    truncated: tokInfo.truncated,
    runs,
    nanCount: totalNan,
    device: DEVICE,
    dtype: DTYPE,
  });
}

async function handleInspectWords(id, payload, reqDisposeEpoch) {
  if (reqDisposeEpoch !== disposeEpoch) throw makeCancelledError();
  if (!pipe) await ensureLoaded({ emitReady: false, reqDisposeEpoch });
  if (reqDisposeEpoch !== disposeEpoch || !pipe) throw makeCancelledError();
  const myLoadEpoch = loadEpoch;

  const words = Array.isArray(payload?.words) ? payload.words : [];
  if (words.length === 0) throw new Error("Provide at least one French probe word.");

  const beams = clampNumBeams(payload?.numBeams ?? 2);
  const rows = [];
  let totalNan = 0;

  for (const item of words) {
    await new Promise((r) => setTimeout(r, 0));
    assertEpoch(myLoadEpoch, reqDisposeEpoch);
    const word = String(item?.word ?? item ?? "").trim();
    if (!word) continue;
    const res = await runSingleTranslation(
      word,
      { numBeams: beams, lengthPenalty: 1.0, maxNewTokens: 48, includeTokens: true },
      myLoadEpoch,
      reqDisposeEpoch,
      null,
    );
    totalNan += res.nanCount;
    rows.push({
      word,
      kind: item?.kind || "custom",
      morphology: item?.morphology || "User-supplied French word",
      tokens: res.tokens,
      inTokens: res.inTokens,
      translation: res.translation,
      ms: res.ms,
      nanCount: res.nanCount,
    });
  }

  post({
    type: "result",
    mode: "inspectWords",
    id,
    rows,
    nanCount: totalNan,
    device: DEVICE,
    dtype: DTYPE,
  });
}

async function handleTranslateBatch(id, payload, reqDisposeEpoch) {
  if (reqDisposeEpoch !== disposeEpoch) throw makeCancelledError();
  if (!pipe) await ensureLoaded({ emitReady: false, reqDisposeEpoch });
  if (reqDisposeEpoch !== disposeEpoch || !pipe) throw makeCancelledError();
  const myLoadEpoch = loadEpoch;

  const items = Array.isArray(payload?.items) ? payload.items : [];
  if (items.length === 0) throw new Error("Batch input has zero items to translate.");

  const beams = clampNumBeams(payload?.numBeams);
  const lengthPenalty = clampLengthPenalty(payload?.lengthPenalty);
  const maxNewTokens = clampMaxNewTokens(payload?.maxNewTokens ?? 192);
  const t0 = performance.now();

  const results = [];
  let totalInTokens = 0;
  let totalOutTokens = 0;
  let nanCount = 0;
  let cancelled = false;

  for (let i = 0; i < items.length; i++) {
    await new Promise((r) => setTimeout(r, 0));
    assertEpoch(myLoadEpoch, reqDisposeEpoch);
    if (cancelledBatchIds.has(id) || activeBatchJobId !== id) {
      cancelled = true;
      break;
    }
    const text = String(items[i] ?? "").trim();
    const res = await runSingleTranslation(
      text,
      { numBeams: beams, lengthPenalty, maxNewTokens, includeTokens: false },
      myLoadEpoch,
      reqDisposeEpoch,
      null,
    );
    await new Promise((r) => setTimeout(r, 0));
    assertEpoch(myLoadEpoch, reqDisposeEpoch);
    if (cancelledBatchIds.has(id) || activeBatchJobId !== id) {
      cancelled = true;
      break;
    }

    totalInTokens += res.inTokens;
    totalOutTokens += res.outTokens;
    nanCount += res.nanCount;
    const entry = {
      index: i,
      source: res.source,
      translation: res.translation,
      inTokens: res.inTokens,
      outTokens: res.outTokens,
      ms: res.ms,
      truncated: res.truncated,
      nanCount: res.nanCount,
    };
    results.push(entry);

    post({
      type: "batchProgress",
      id,
      step: i + 1,
      total: items.length,
      entry,
    });
  }

  cancelledBatchIds.delete(id);
  const totalMs = Math.round((performance.now() - t0) * 10) / 10;

  post({
    type: "result",
    mode: "translateBatch",
    id,
    results,
    completed: results.length,
    total: items.length,
    totalInTokens,
    totalOutTokens,
    nanCount,
    totalMs,
    beams,
    lengthPenalty,
    cancelled,
    device: DEVICE,
    dtype: DTYPE,
  });
}

self.addEventListener("message", async (e) => {
  const data = e.data || {};
  const { type, id } = data;
  try {
    if (type === "cancel") {
      if (id != null) cancelledBatchIds.add(id);
      if (id == null || activeBatchJobId === id) activeBatchJobId = 0;
      return;
    }
    if (type === "dispose") {
      disposeEpoch += 1;
      loadEpoch += 1;
      activeBatchJobId = 0;
      await enqueueOp(async () => {
        await disposeLoaded();
        post({ type: "disposed" });
      });
      return;
    }
    if (type === "load") {
      const reqDisposeEpoch = disposeEpoch;
      await enqueueOp(() =>
        ensureLoaded({ emitReady: true, loadId: data.loadId ?? null, reqDisposeEpoch })
      );
      return;
    }
    if (type === "translate") {
      const reqDisposeEpoch = disposeEpoch;
      await enqueueOp(() => handleTranslate(id, data.payload, reqDisposeEpoch));
      return;
    }
    if (type === "compareBeams") {
      const reqDisposeEpoch = disposeEpoch;
      await enqueueOp(() => handleCompareBeams(id, data.payload, reqDisposeEpoch));
      return;
    }
    if (type === "inspectWords") {
      const reqDisposeEpoch = disposeEpoch;
      await enqueueOp(() => handleInspectWords(id, data.payload, reqDisposeEpoch));
      return;
    }
    if (type === "translateBatch") {
      const reqDisposeEpoch = disposeEpoch;
      activeBatchJobId = id;
      await enqueueOp(() => handleTranslateBatch(id, data.payload, reqDisposeEpoch));
      return;
    }
  } catch (err) {
    if (err?.cancelledByEpoch || err?.isDisposed) return;
    post({
      type: "error",
      id: id ?? null,
      loadId: data.loadId ?? null,
      message: String(err?.message ?? err),
    });
  }
});
