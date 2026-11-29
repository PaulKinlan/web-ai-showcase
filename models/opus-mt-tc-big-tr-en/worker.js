// OPUS-MT Turkish→English (Helsinki-NLP/opus-mt-tc-big-tr-en → onnx-community/opus-mt-tc-big-tr-en) Web Worker.
// Runs MarianMT Transformer-Big (d_model=1024, 6+6 layers, 16 heads) strictly off the main thread via
// shared Transformers.js (../../lib/webai.js) on CPU WebAssembly (q8: encoder 135.73 MB +
// decoder_model_merged 395.72 MB = 531.45 MB ONNX weights, 538.56 MB first visit, CC-BY-4.0).
//
// Upstream export quirk handled faithfully here:
//   - Xenova/opus-mt-tc-big-tr-en emits repeated token ID 12213 ("Bethlehem"/"connect") across q8/int8/uint8/q4/fp32.
//   - onnx-community/opus-mt-tc-big-tr-en weights are healthy, but its tokenizer.json stores SentencePiece
//     Unigram IDs in source.spm order instead of Marian's vocab.json ID order. We load vocab.json from the
//     same repo (cached in transformers-cache) and remap piece IDs <-> Marian vocab.json IDs on encode/decode.
//
// Strict lifecycle guarantees:
//   - Synchronous pre-enqueueOp reqDisposeEpoch capture for load/translate/compareBeams/translateBatch/inspectWords.
//   - Single synchronous disposeEpoch bump inside type === "dispose" ONLY.
//   - Cancelled operations throw err.cancelledByEpoch = true (never emitted as worker errors).
//   - Strictly FIFO-serialized opQueue for all Transformers.js WASM calls.
//   - Genuine pipe.dispose?.() teardown on Release from memory.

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
  EOS_TOKEN_ID,
  FIRST_VISIT_MB,
  MODEL_MAX_LENGTH,
  MODEL_SIZE_MB,
  MODEL_TOTAL_BYTES,
  MODEL_VOCAB_SIZE,
  PAD_TOKEN_ID,
  splitTurkishSentences,
} from "./opus-tr-en-core.mjs";

const VOCAB_URL =
  "https://huggingface.co/onnx-community/opus-mt-tc-big-tr-en/resolve/main/vocab.json";
const UNK_TOKEN_ID = 52508;

let mod = null;
let pipe = null;
let vocabMap = null;
let invVocab = null;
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

async function loadVocabTables() {
  let cachedRes = null;
  let cache = null;
  try {
    cache = await caches.open("transformers-cache");
    cachedRes = await cache.match(VOCAB_URL);
  } catch {
    cache = null;
  }

  let data;
  if (cachedRes && cachedRes.ok) {
    data = await cachedRes.json();
  } else {
    const res = await fetch(VOCAB_URL);
    if (!res.ok) throw new Error(`Failed to fetch vocab.json (${res.status})`);
    const clone = res.clone();
    data = await res.json();
    if (cache) {
      try {
        await cache.put(VOCAB_URL, clone);
      } catch {
        // Ignore cache write errors if storage quota is constrained.
      }
    }
  }

  const inv = new Array(MODEL_VOCAB_SIZE);
  for (const [piece, id] of Object.entries(data)) {
    inv[Number(id)] = piece;
  }
  vocabMap = data;
  invVocab = inv;
}

async function disposeLoaded() {
  loadingPromise = null;
  const oldPipe = pipe;
  pipe = null;
  vocabMap = null;
  invVocab = null;
  if (oldPipe) {
    try {
      await oldPipe.dispose?.();
    } catch {
      // Ignore pipeline disposal errors during teardown.
    }
  }
}

/** Coalesced pipeline loader using literal "onnx-community/opus-mt-tc-big-tr-en" (q8 WASM via shared TRANSFORMERS_URL). */
async function ensureLoaded(
  { emitReady = true, loadId = null, reqDisposeEpoch = disposeEpoch } = {},
) {
  if (reqDisposeEpoch !== disposeEpoch) {
    throw makeCancelledError("OPUS-MT TR→EN load cancelled by dispose");
  }
  const info = {
    device: DEVICE,
    dtype: DTYPE,
    sizeMB: FIRST_VISIT_MB,
    onnxMB: MODEL_SIZE_MB,
    vocabSize: MODEL_VOCAB_SIZE,
    maxLength: MODEL_MAX_LENGTH,
    encoderBytes: ENCODER_BYTES,
    decoderBytes: DECODER_BYTES,
    totalBytes: MODEL_TOTAL_BYTES,
  };

  if (loadingPromise) {
    await loadingPromise;
    if (emitReady && pipe && reqDisposeEpoch === disposeEpoch) {
      post({ type: "ready", ...info, loadId });
    }
    return info;
  }
  if (pipe && vocabMap && invVocab) {
    if (emitReady) post({ type: "ready", ...info, loadId });
    return info;
  }

  const myLoadEpoch = ++loadEpoch;
  const myDisposeEpoch = reqDisposeEpoch;
  const isStale = () => myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch;

  const task = (async () => {
    if (!mod) mod = await importWithRetry(TRANSFORMERS_URL);
    if (isStale()) throw makeCancelledError("OPUS-MT TR→EN load cancelled by dispose or reload");

    const { pipeline, env } = mod;
    env.allowLocalModels = false;

    const [created] = await Promise.all([
      pipeline("translation", "onnx-community/opus-mt-tc-big-tr-en", {
        device: "wasm",
        dtype: "q8",
        progress_callback: (p) => postProgress(p, myLoadEpoch, myDisposeEpoch),
      }),
      loadVocabTables(),
    ]);

    if (isStale()) {
      try {
        await created?.dispose?.();
      } catch {
        // Ignore teardown errors on cancelled load.
      }
      throw makeCancelledError("OPUS-MT TR→EN load cancelled by dispose or reload");
    }
    const um = created?.tokenizer?.model;
    const realUnkId = um?.tokens_to_ids?.get?.("<unk>");
    if (um && Number.isInteger(realUnkId) && um.unk_token_id !== realUnkId) {
      if (um.vocab?.[um.unk_token_id] === "!!!" && Array.isArray(um.scores)) {
        um.scores[um.unk_token_id] = -11.018995;
      }
      um.unk_token_id = realUnkId;
      um.unk_token = "<unk>";
      if (Array.isArray(um.scores)) um.scores[realUnkId] = um.unk_score;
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

function decodeVocabIds(ids, { skip_special_tokens = true } = {}) {
  const pieces = [];
  for (const raw of ids) {
    const id = Number(raw);
    const piece = invVocab?.[id] ?? "<unk>";
    if (
      skip_special_tokens &&
      (piece === "<pad>" || piece === "</s>" || id === PAD_TOKEN_ID || id === EOS_TOKEN_ID)
    ) {
      continue;
    }
    pieces.push(piece);
  }
  return pieces.join("").replace(/\u2581/g, " ").replace(/^ +/, "");
}

/** Extract real SentencePiece pieces & Marian vocab.json token IDs. */
export function inspectTokens(activePipe, text, maxPreview = 96) {
  const src = String(text ?? "");
  if (!src.trim() || !activePipe?.tokenizer) {
    return { count: 0, truncated: false, tokens: [], trueIds: [], nonFiniteIds: 0 };
  }
  const piecesAll = activePipe.tokenizer.tokenize(src, { add_special_tokens: true });
  let nonFiniteIds = 0;
  const trueIds = [];
  for (const piece of piecesAll) {
    const mappedId = vocabMap?.[piece] ?? vocabMap?.["<unk>"] ?? UNK_TOKEN_ID;
    if (!Number.isFinite(mappedId)) nonFiniteIds += 1;
    trueIds.push(mappedId);
  }

  const count = trueIds.length;
  const previewLen = maxPreview > 0 ? Math.min(count, maxPreview) : 0;
  const tokens = [];
  for (let i = 0; i < previewLen; i++) {
    tokens.push({ id: trueIds[i], piece: piecesAll[i] });
  }

  return {
    count,
    truncated: count > MODEL_MAX_LENGTH,
    tokens,
    trueIds,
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

/** Run one MarianMT Transformer-Big translation pass with vocab.json ID remapping & TextStreamer streaming. */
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

  let modelIds = tokInfo.trueIds;
  if (modelIds.length > MODEL_MAX_LENGTH) {
    modelIds = [...modelIds.slice(0, MODEL_MAX_LENGTH - 1), EOS_TOKEN_ID];
  }

  const { Tensor, TextStreamer } = mod;
  const inputIds = new Tensor("int64", BigInt64Array.from(modelIds.map(BigInt)), [
    1,
    modelIds.length,
  ]);
  const attentionMask = new Tensor("int64", BigInt64Array.from(modelIds.map(() => 1n)), [
    1,
    modelIds.length,
  ]);

  const tokenTimes = [];
  const genOpts = {
    inputs: inputIds,
    attention_mask: attentionMask,
    num_beams: beams,
    length_penalty: lengthPenalty,
    max_new_tokens: maxNewTokens,
  };

  if (beams === 1 && typeof onStream === "function" && TextStreamer) {
    let partial = "";
    const streamerTokenizer = {
      config: pipe.tokenizer.config,
      decode: (ids, dOpts) => decodeVocabIds(ids, dOpts),
    };
    genOpts.streamer = new TextStreamer(streamerTokenizer, {
      skip_prompt: true,
      skip_special_tokens: true,
      callback_function: (chunk) => {
        if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) return;
        partial += chunk;
        onStream(partial.trimStart());
      },
      token_callback_function: () => {
        tokenTimes.push(performance.now());
      },
    });
  }

  const t0 = performance.now();
  const genOut = await pipe.model.generate(genOpts);
  const ms = Math.round((performance.now() - t0) * 10) / 10;
  assertEpoch(myLoadEpoch, myDisposeEpoch);

  const outIds = genOut?.data ? Array.from(genOut.data, Number) : [];
  const translation = decodeVocabIds(outIds, { skip_special_tokens: true }).trim();
  const outTokInfo = inspectTokens(pipe, translation, 0);
  const outTokens = tokenTimes.length > 0
    ? tokenTimes.length
    : outIds.filter((id) => id !== PAD_TOKEN_ID && id !== EOS_TOKEN_ID).length;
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
  if (!text) throw new Error("Please enter Turkish text to translate.");

  const beams = clampNumBeams(payload?.numBeams);
  const lengthPenalty = clampLengthPenalty(payload?.lengthPenalty);
  const maxNewTokens = clampMaxNewTokens(payload?.maxNewTokens);
  const shouldSplit = payload?.splitSentences !== false;
  const includeTokens = payload?.includeTokens !== false;

  const chunks = shouldSplit ? splitTurkishSentences(text, { maxChars: 260 }) : [text];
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
  if (!text) throw new Error("Please enter Turkish text to compare Beam 1 vs Beam 2 vs Beam 4.");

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
  if (words.length === 0) throw new Error("Provide at least one Turkish probe word.");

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
      morphology: item?.morphology || "User-supplied Turkish token",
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
    if (err?.cancelledByEpoch) return;
    post({
      type: "error",
      id: id ?? null,
      loadId: data.loadId ?? null,
      message: String(err?.message ?? err),
    });
  }
});
