// OPUS-MT Multilingual→English (Many→One) Neural Translation Web Worker.
// Runs MarianMT encoder-decoder inference strictly off the main thread via shared ../../lib/webai.js
// (Transformers.js 3.7.5, CPU WASM q8: 112.26 MB ONNX + 6.09 MB tokenizer + configs = 118.35 MB first visit).
//
// Upstream: Helsinki-NLP/opus-mt-mul-en (Apache-2.0)
// ONNX:     Xenova/opus-mt-mul-en
// API:      pipeline("translation", "Xenova/opus-mt-mul-en", { device: "wasm", dtype: "q8" })
//
// Strict lifecycle guarantees:
//   - Synchronous pre-enqueueOp reqDisposeEpoch capture for load/translate/compareBeams/comparePrefix/translateBatch.
//   - Single synchronous disposeEpoch bump inside type === "dispose" ONLY.
//   - Cancelled operations throw err.cancelledByEpoch = true (never emitted as worker errors).
//   - Strictly FIFO-serialized opQueue for all Transformers.js WASM calls.
//   - Genuine pipe.dispose?.() teardown on Release from memory.

import { TRANSFORMERS_URL } from "../../lib/webai.js";
import {
  ATTENTION_HEADS,
  calcTokensPerSec,
  clampLengthPenalty,
  clampMaxNewTokens,
  clampNoRepeatNgram,
  clampNumBeams,
  computeTranslationMetrics,
  D_MODEL,
  DECODER_BYTES,
  DECODER_LAYERS,
  detectSourceScriptAndLang,
  DEVICE,
  DTYPE,
  ENCODER_BYTES,
  ENCODER_LAYERS,
  formatSubwordPieces,
  MODEL_MAX_LENGTH,
  MODEL_ONNX_MB,
  MODEL_SIZE_MB,
  MODEL_TOTAL_BYTES,
  MODEL_VOCAB_SIZE,
  ONNX_TOTAL_BYTES,
  splitMultilingualSentences,
  stripStrayControlTags,
  UNK_TOKEN_ID,
} from "./mul-en-core.mjs";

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

async function disposeLoaded() {
  loadingPromise = null;
  const oldPipe = pipe;
  pipe = null;
  if (oldPipe) {
    try {
      await oldPipe.dispose?.();
    } catch {
      // Ignore pipeline disposal errors during teardown.
    }
    try {
      await oldPipe.model?.dispose?.();
    } catch {
      // Ignore model disposal errors during teardown.
    }
  }
}

function buildReadyInfo(loadId = null) {
  const cfg = pipe?.model?.config || {};
  return {
    type: "ready",
    loadId,
    device: DEVICE,
    dtype: DTYPE,
    sizeMB: MODEL_SIZE_MB,
    onnxMB: MODEL_ONNX_MB,
    vocabSize: cfg.vocab_size ?? MODEL_VOCAB_SIZE,
    maxLength: cfg.max_position_embeddings ?? MODEL_MAX_LENGTH,
    encoderLayers: cfg.encoder_layers ?? ENCODER_LAYERS,
    decoderLayers: cfg.decoder_layers ?? DECODER_LAYERS,
    dModel: cfg.d_model ?? D_MODEL,
    attentionHeads: cfg.encoder_attention_heads ?? ATTENTION_HEADS,
    encoderBytes: ENCODER_BYTES,
    decoderBytes: DECODER_BYTES,
    onnxBytes: ONNX_TOTAL_BYTES,
    totalBytes: MODEL_TOTAL_BYTES,
  };
}

/** Coalesced pipeline loader using literal "Xenova/opus-mt-mul-en" (q8 WASM via shared TRANSFORMERS_URL). */
async function ensureLoaded(
  { emitReady = true, loadId = null, reqDisposeEpoch = disposeEpoch } = {},
) {
  if (reqDisposeEpoch !== disposeEpoch) {
    throw makeCancelledError("Opus-MT Multilingual→EN load cancelled by dispose");
  }

  if (loadingPromise) {
    await loadingPromise;
    if (reqDisposeEpoch !== disposeEpoch || !pipe) {
      throw makeCancelledError(
        "Opus-MT Multilingual→EN load cancelled while awaiting in-flight load",
      );
    }
    const info = buildReadyInfo(loadId);
    if (emitReady) post(info);
    return info;
  }

  if (pipe) {
    const info = buildReadyInfo(loadId);
    if (emitReady) post(info);
    return info;
  }

  const myLoadEpoch = ++loadEpoch;
  const myDisposeEpoch = reqDisposeEpoch;
  const isStale = () => myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch;

  const task = (async () => {
    if (!mod) mod = await importWithRetry(TRANSFORMERS_URL);
    if (isStale()) {
      throw makeCancelledError("Opus-MT Multilingual→EN load cancelled by dispose or reload");
    }

    const { pipeline, env } = mod;
    env.allowLocalModels = false;

    const created = await pipeline("translation", "Xenova/opus-mt-mul-en", {
      device: "wasm",
      dtype: "q8",
      progress_callback: (p) => postProgress(p, myLoadEpoch, myDisposeEpoch),
    });

    if (isStale()) {
      try {
        await created?.dispose?.();
      } catch {
        // Ignore teardown errors on cancelled load.
      }
      throw makeCancelledError("Opus-MT Multilingual→EN load cancelled by dispose or reload");
    }
    pipe = created;
    return buildReadyInfo(loadId);
  })();

  loadingPromise = task;
  try {
    const result = await task;
    if (emitReady && !isStale()) post(result);
    return result;
  } finally {
    if (loadingPromise === task) loadingPromise = null;
  }
}

/** Extract real MarianTokenizer SentencePiece token IDs & subword pieces (including unk_id=2 '.' fallback). */
export function inspectTokens(activePipe, text, maxPreview = 96) {
  const src = String(text ?? "");
  if (!src.trim() || !activePipe?.tokenizer) {
    return {
      count: 0,
      truncated: false,
      tokens: [],
      rawPieces: [],
      rawIds: [],
      nonFiniteIds: 0,
      unkIdCount: 0,
    };
  }
  const enc = activePipe.tokenizer(src, { truncation: false });
  const rawIds = enc?.input_ids?.data ? Array.from(enc.input_ids.data, Number) : [];
  let nonFiniteIds = 0;
  let totalUnk2 = 0;
  for (const id of rawIds) {
    if (!Number.isFinite(id)) nonFiniteIds += 1;
    if (id === UNK_TOKEN_ID) totalUnk2 += 1;
  }
  const literalPeriods = (src.match(/\./g) || []).length;
  const unkIdCount = Math.max(0, totalUnk2 - literalPeriods);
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
    rawPieces: tokens.map((t) => t.piece),
    rawIds: previewIds,
    nonFiniteIds,
    unkIdCount,
  };
}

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
      unkIdCount: 0,
      tokens: [],
      outTokenPieces: [],
      sourceSubwords: formatSubwordPieces([], [], ""),
      detectedLang: "und",
    };
  }

  const beams = clampNumBeams(opts?.numBeams);
  const lengthPenalty = clampLengthPenalty(opts?.lengthPenalty);
  const maxNewTokens = clampMaxNewTokens(opts?.maxNewTokens);
  const noRepeatNgramSize = clampNoRepeatNgram(opts?.noRepeatNgramSize ?? 0);
  const tokInfo = inspectTokens(pipe, src, opts?.includeTokens ? 96 : 0);

  const tokenTimes = [];
  const genOpts = {
    num_beams: beams,
    length_penalty: lengthPenalty,
    max_new_tokens: maxNewTokens,
    ...(noRepeatNgramSize > 0 ? { no_repeat_ngram_size: noRepeatNgramSize } : {}),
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
  const outTokInfo = inspectTokens(pipe, translation, opts?.includeTokens ? 96 : 0);
  const outTokens = Math.max(
    1,
    tokenTimes.length > 0 ? tokenTimes.length : outTokInfo.count,
  );
  const nanCount = countTranslationAnomalies({ ms, tokInfo, outTokInfo, outTokens, translation });
  const detected = detectSourceScriptAndLang(src);

  return {
    source: src,
    translation,
    inTokens: tokInfo.count,
    outTokens,
    ms,
    truncated: tokInfo.truncated,
    nanCount,
    unkIdCount: tokInfo.unkIdCount,
    tokens: opts?.includeTokens ? tokInfo.tokens : [],
    outTokenPieces: opts?.includeTokens ? outTokInfo.tokens : [],
    sourceSubwords: formatSubwordPieces(tokInfo.rawPieces, tokInfo.rawIds, src),
    detectedLang: detected.code,
  };
}

async function handleTranslate(id, payload, reqDisposeEpoch) {
  if (reqDisposeEpoch !== disposeEpoch) throw makeCancelledError();
  if (!pipe) await ensureLoaded({ emitReady: false, reqDisposeEpoch });
  if (reqDisposeEpoch !== disposeEpoch || !pipe) throw makeCancelledError();
  const myLoadEpoch = loadEpoch;

  const rawText = String(payload?.text ?? "").trim();
  const text = payload?.preserveStrayPrefix ? rawText : stripStrayControlTags(rawText);
  if (!text) {
    throw new Error("Please enter multilingual text to translate into English.");
  }

  const beams = clampNumBeams(payload?.numBeams);
  const lengthPenalty = clampLengthPenalty(payload?.lengthPenalty);
  const maxNewTokens = clampMaxNewTokens(payload?.maxNewTokens);
  const noRepeatNgramSize = clampNoRepeatNgram(payload?.noRepeatNgramSize ?? 0);
  const shouldSplit = payload?.splitSentences !== false;
  const includeTokens = payload?.includeTokens !== false;

  const chunks = shouldSplit ? splitMultilingualSentences(text, { maxChars: 260 }) : [text];
  const tAll0 = performance.now();
  const segments = [];
  let totalInTokens = 0;
  let totalOutTokens = 0;
  let anyTruncated = false;
  let nanCount = 0;
  let unkIdCount = 0;

  if (chunks.length === 1) {
    const res = await runSingleTranslation(
      chunks[0],
      { numBeams: beams, lengthPenalty, maxNewTokens, noRepeatNgramSize, includeTokens },
      myLoadEpoch,
      reqDisposeEpoch,
      (partial) => post({ type: "stream", id, text: partial }),
    );
    segments.push(res);
    totalInTokens = res.inTokens;
    totalOutTokens = res.outTokens;
    anyTruncated = res.truncated;
    nanCount += res.nanCount;
    unkIdCount += res.unkIdCount;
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
        { numBeams: beams, lengthPenalty, maxNewTokens, noRepeatNgramSize, includeTokens: false },
        myLoadEpoch,
        reqDisposeEpoch,
        null,
      );
      segments.push(res);
      totalInTokens += res.inTokens;
      totalOutTokens += res.outTokens;
      if (res.truncated) anyTruncated = true;
      nanCount += res.nanCount;
      unkIdCount += res.unkIdCount;
      post({
        type: "batchProgress",
        id,
        step: i + 1,
        total: chunks.length,
        partialTranslation: segments.map((s) => s.translation).join(" "),
      });
    }
  }

  const fullTok = includeTokens ? inspectTokens(pipe, text, 96) : {
    count: totalInTokens,
    truncated: anyTruncated,
    tokens: [],
    nonFiniteIds: 0,
    unkIdCount,
  };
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
      {
        source,
        translation: t,
        inTokens,
        outTokens,
        ms,
        truncated,
        nanCount: segNan,
        unkIdCount: segUnk,
        detectedLang,
      },
    ) => ({
      source,
      translation: t,
      inTokens,
      outTokens,
      ms,
      truncated,
      nanCount: segNan,
      unkIdCount: segUnk,
      detectedLang,
    })),
    tokens: fullTok.tokens,
    outTokenPieces: outTok.tokens,
    inTokens: totalInTokens,
    outTokens: totalOutTokens,
    truncated: anyTruncated,
    nanCount: nanCount + (fullTok.nonFiniteIds || 0) + (outTok.nonFiniteIds || 0),
    unkIdCount: fullTok.unkIdCount ?? unkIdCount,
    beams,
    lengthPenalty,
    maxNewTokens,
    noRepeatNgramSize,
    ms: totalMs,
    tokPerSec: calcTokensPerSec(totalOutTokens, totalMs),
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

  const text = stripStrayControlTags(payload?.text);
  if (!text) throw new Error("Please enter source text to compare decoding configs.");

  const lengthPenalty = clampLengthPenalty(payload?.lengthPenalty);
  const maxNewTokens = clampMaxNewTokens(payload?.maxNewTokens ?? 192);
  const noRepeatNgramSize = clampNoRepeatNgram(payload?.noRepeatNgramSize ?? 3);
  const configs = Array.isArray(payload?.configs) && payload.configs.length ? payload.configs : [
    { label: "Beam 1 (Greedy)", beams: 1, noRepeatNgramSize: 0 },
    { label: "Beam 4", beams: 4, noRepeatNgramSize: 0 },
    { label: `Beam 6 + n-gram=${noRepeatNgramSize}`, beams: 6, noRepeatNgramSize },
  ];

  const runs = [];
  let tokInfo = { tokens: [], inTokens: 0, truncated: false, unkIdCount: 0 };
  let totalNan = 0;

  for (let i = 0; i < configs.length; i++) {
    const cfg = configs[i];
    const b = clampNumBeams(cfg?.beams ?? 1);
    const ngram = clampNoRepeatNgram(cfg?.noRepeatNgramSize ?? 0);
    const r = await runSingleTranslation(
      text,
      {
        numBeams: b,
        lengthPenalty,
        maxNewTokens,
        noRepeatNgramSize: ngram,
        includeTokens: i === 0,
      },
      myLoadEpoch,
      reqDisposeEpoch,
      null,
    );
    assertEpoch(myLoadEpoch, reqDisposeEpoch);
    if (i === 0) {
      tokInfo = {
        tokens: r.tokens,
        inTokens: r.inTokens,
        truncated: r.truncated,
        unkIdCount: r.unkIdCount,
      };
    }
    totalNan += r.nanCount;
    runs.push({
      label: String(cfg?.label || `Beam ${b}`),
      beams: b,
      noRepeatNgramSize: ngram,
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
    unkIdCount: tokInfo.unkIdCount,
    runs,
    nanCount: totalNan,
    device: DEVICE,
    dtype: DTYPE,
  });
}

async function handleComparePrefixAblation(id, payload, reqDisposeEpoch) {
  if (reqDisposeEpoch !== disposeEpoch) throw makeCancelledError();
  if (!pipe) await ensureLoaded({ emitReady: false, reqDisposeEpoch });
  if (reqDisposeEpoch !== disposeEpoch || !pipe) throw makeCancelledError();
  const myLoadEpoch = loadEpoch;

  const rawInput = String(payload?.raw ?? "").trim();
  const prefixedInput = String(payload?.prefixed ?? "").trim();
  if (!rawInput || !prefixedInput) {
    throw new Error("Both raw and prefixed inputs are required for prefix ablation.");
  }
  const beams = clampNumBeams(payload?.numBeams ?? 1);
  const maxNewTokens = clampMaxNewTokens(payload?.maxNewTokens ?? 160);

  const rawRes = await runSingleTranslation(
    rawInput,
    { numBeams: beams, maxNewTokens, includeTokens: true },
    myLoadEpoch,
    reqDisposeEpoch,
    null,
  );
  assertEpoch(myLoadEpoch, reqDisposeEpoch);

  const prefixedRes = await runSingleTranslation(
    prefixedInput,
    { numBeams: beams, maxNewTokens, includeTokens: true },
    myLoadEpoch,
    reqDisposeEpoch,
    null,
  );
  assertEpoch(myLoadEpoch, reqDisposeEpoch);

  post({
    type: "result",
    mode: "comparePrefix",
    id,
    raw: rawRes,
    prefixed: prefixedRes,
    nanCount: rawRes.nanCount + prefixedRes.nanCount,
    ms: Math.round((rawRes.ms + prefixedRes.ms) * 10) / 10,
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
  const noRepeatNgramSize = clampNoRepeatNgram(payload?.noRepeatNgramSize ?? 0);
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
    const text = stripStrayControlTags(items[i]);
    const res = await runSingleTranslation(
      text,
      { numBeams: beams, lengthPenalty, maxNewTokens, noRepeatNgramSize, includeTokens: false },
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
      detectedLang: res.detectedLang,
      inTokens: res.inTokens,
      outTokens: res.outTokens,
      ms: res.ms,
      truncated: res.truncated,
      nanCount: res.nanCount,
      unkIdCount: res.unkIdCount,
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
    cancelled,
    device: DEVICE,
    dtype: DTYPE,
  });
}

self.addEventListener("message", async (e) => {
  const data = e.data || {};
  const { type, id } = data;
  try {
    if (type === "dispose") {
      // Single synchronous disposeEpoch bump inside type === "dispose" only.
      disposeEpoch += 1;
      loadEpoch += 1;
      activeBatchJobId = 0;
      cancelledBatchIds.clear();
      await enqueueOp(async () => {
        await disposeLoaded();
      });
      return;
    }

    if (type === "cancel") {
      if (id != null) cancelledBatchIds.add(id);
      if (activeBatchJobId === id) activeBatchJobId = 0;
      return;
    }

    if (type === "load") {
      const reqDisposeEpoch = disposeEpoch;
      await enqueueOp(() =>
        ensureLoaded({ emitReady: true, loadId: data.loadId ?? null, reqDisposeEpoch })
      );
    } else if (type === "translate") {
      const reqDisposeEpoch = disposeEpoch;
      await enqueueOp(() => handleTranslate(id, data.payload ?? data, reqDisposeEpoch));
    } else if (type === "compareBeams") {
      const reqDisposeEpoch = disposeEpoch;
      await enqueueOp(() => handleCompareBeams(id, data.payload ?? data, reqDisposeEpoch));
    } else if (type === "comparePrefix") {
      const reqDisposeEpoch = disposeEpoch;
      await enqueueOp(() => handleComparePrefixAblation(id, data.payload ?? data, reqDisposeEpoch));
    } else if (type === "translateBatch") {
      const reqDisposeEpoch = disposeEpoch;
      activeBatchJobId = id;
      cancelledBatchIds.delete(id);
      await enqueueOp(() => handleTranslateBatch(id, data.payload ?? data, reqDisposeEpoch));
    }
  } catch (err) {
    if (err?.cancelledByEpoch) return;
    post({
      type: "error",
      id: id ?? null,
      loadId: type === "load" ? (data.loadId ?? null) : null,
      message: String(err?.message ?? err),
    });
  }
});
