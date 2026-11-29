// Whisper-Small Multilingual ASR Web Worker — off-main-thread speech recognition & translation
// via shared ../../lib/webai.js (Transformers.js 3.7.5, CPU WASM q8, 249.11 MB ONNX / 251.88 MB total).
//
// HF ONNX : Xenova/whisper-small (apache-2.0, q8: encoder_model_quantized + decoder_model_merged_quantized)
// Upstream: openai/whisper-small (MIT / HF card apache-2.0, 244M params, 12+12 layers, d_model=768, 12 heads, 99 languages)

import { TRANSFORMERS_URL } from "../../lib/webai.js";
import {
  buildWhisperPromptTokens,
  countNonFiniteSamples,
  MODEL_DTYPE,
  MODEL_TOTAL_MB,
  normalizeTimestampChunks,
  SAMPLE_RATE,
  sanitizePcm,
  WHISPER_LANG_CODES_99,
  WHISPER_NO_TIMESTAMPS_TOKEN_ID,
  WHISPER_SAMPLES_30S,
  WHISPER_SOT_TOKEN_ID,
  WHISPER_TASK_TOKENS,
} from "./whisper-small-core.mjs";

let tfModule = null;
let pipe = null;
let device = "wasm";
let loadingPromise = null;
let loadEpoch = 0;
let disposeEpoch = 0;

let sotId = WHISPER_SOT_TOKEN_ID;
let noTimestampsId = WHISPER_NO_TIMESTAMPS_TOKEN_ID;
let taskToId = { ...WHISPER_TASK_TOKENS };
let langToId = null; // { "<|en|>": 50259, ... }
let langTokenEntries = null; // [ ["en", 50259], ... ]

// Strict FIFO serialization for all ONNX Runtime / Transformers.js operations.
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

function resolveWhisperTokens(loadedPipe) {
  const genCfg = loadedPipe?.model?.generation_config;
  const t2i = loadedPipe?.tokenizer?.model?.tokens_to_ids;

  sotId = genCfg?.decoder_start_token_id ?? t2i?.get?.("<|startoftranscript|>") ??
    WHISPER_SOT_TOKEN_ID;
  noTimestampsId = genCfg?.no_timestamps_token_id ?? t2i?.get?.("<|notimestamps|>") ??
    WHISPER_NO_TIMESTAMPS_TOKEN_ID;
  taskToId = {
    translate: genCfg?.task_to_id?.translate ?? t2i?.get?.("<|translate|>") ??
      WHISPER_TASK_TOKENS.translate,
    transcribe: genCfg?.task_to_id?.transcribe ?? t2i?.get?.("<|transcribe|>") ??
      WHISPER_TASK_TOKENS.transcribe,
  };

  const resolvedMap = {};
  const entries = [];
  if (genCfg?.lang_to_id && typeof genCfg.lang_to_id === "object") {
    for (const [tok, id] of Object.entries(genCfg.lang_to_id)) {
      if (Number.isFinite(Number(id))) {
        const code = tok.replace(/^<\|/, "").replace(/\|>$/, "");
        resolvedMap[tok] = Number(id);
        entries.push([code, Number(id)]);
      }
    }
  }
  if (!entries.length && t2i && typeof t2i.get === "function") {
    for (const code of WHISPER_LANG_CODES_99) {
      const tok = `<|${code}|>`;
      const id = t2i.get(tok);
      if (id != null) {
        resolvedMap[tok] = Number(id);
        entries.push([code, Number(id)]);
      }
    }
  }
  langToId = resolvedMap;
  langTokenEntries = entries;
}

async function disposeLoaded() {
  const prevPipe = pipe;
  pipe = null;
  loadingPromise = null;
  langToId = null;
  langTokenEntries = null;
  if (prevPipe) {
    try {
      await prevPipe.model?.dispose?.();
    } catch {
      // Ignore model disposal errors during teardown.
    }
    try {
      await prevPipe.dispose?.();
    } catch {
      // Ignore pipeline disposal errors during teardown.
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
        dtype: MODEL_DTYPE,
        sizeMB: MODEL_TOTAL_MB,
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
        dtype: MODEL_DTYPE,
        sizeMB: MODEL_TOTAL_MB,
      });
    }
    return existing;
  }

  const myLoadEpoch = ++loadEpoch;
  const myDisposeEpoch = reqDisposeEpoch;

  const task = (async () => {
    const mod = await import(TRANSFORMERS_URL);
    tfModule = mod;
    const { pipeline, env } = mod;
    env.allowLocalModels = false;

    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
      throw makeCancelError("Model load cancelled before pipeline init");
    }

    // Literal model ID at pipeline call site (statically extractable stage contract).
    const loadedPipe = await pipeline(
      "automatic-speech-recognition",
      "Xenova/whisper-small",
      {
        device: "wasm",
        dtype: { encoder_model: "q8", decoder_model_merged: "q8" },
        progress_callback: (p) => {
          if (myLoadEpoch === loadEpoch && myDisposeEpoch === disposeEpoch) postProgress(p);
        },
      },
    );

    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
      try {
        await loadedPipe?.model?.dispose?.();
        await loadedPipe?.dispose?.();
      } catch {
        // Ignore disposal error on cancelled load.
      }
      throw makeCancelError("Model load cancelled by dispose or newer load");
    }

    pipe = loadedPipe;
    device = "wasm";
    resolveWhisperTokens(loadedPipe);
    return loadedPipe;
  })();

  loadingPromise = task;
  try {
    const resolved = await task;
    if (emitReady && myLoadEpoch === loadEpoch && myDisposeEpoch === disposeEpoch) {
      post({
        type: "ready",
        device,
        dtype: MODEL_DTYPE,
        sizeMB: MODEL_TOTAL_MB,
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
 * Run a single decoder forward step on [<|startoftranscript|>] to compute the real
 * softmax probability distribution across Whisper-Small's 99 <|lang|> tokens.
 */
async function detectLanguageWindow(pcm) {
  if (!pipe || !tfModule || !langTokenEntries || !langTokenEntries.length) return null;
  const windowPcm = pcm.length > WHISPER_SAMPLES_30S ? pcm.subarray(0, WHISPER_SAMPLES_30S) : pcm;
  const inputs = await pipe.processor(windowPcm);
  const decoderInputIds = new tfModule.Tensor("int64", [BigInt(sotId)], [1, 1]);
  const out = await pipe.model({
    input_features: inputs.input_features,
    decoder_input_ids: decoderInputIds,
  });
  const logitsData = out?.logits?.data;
  if (!logitsData) return null;

  let maxLogit = -Infinity;
  let nanCount = 0;
  for (const [, tokId] of langTokenEntries) {
    const v = Number(logitsData[tokId]);
    if (!Number.isFinite(v)) {
      nanCount += 1;
      continue;
    }
    if (v > maxLogit) maxLogit = v;
  }
  if (!Number.isFinite(maxLogit)) {
    return { detected: "en", prob: 0, probs: [], nanCount };
  }

  let expSum = 0;
  const exps = [];
  for (const [code, tokId] of langTokenEntries) {
    const v = Number(logitsData[tokId]);
    const e = Number.isFinite(v) ? Math.exp(v - maxLogit) : 0;
    expSum += e;
    exps.push([code, e]);
  }
  const denom = expSum > 0 ? expSum : 1;
  const probs = exps
    .map(([code, e]) => ({ code, prob: e / denom }))
    .sort((a, b) => b.prob - a.prob);

  return {
    detected: probs[0]?.code || "en",
    prob: probs[0]?.prob ?? 0,
    probs,
    nanCount,
  };
}

async function transcribe({
  id,
  audio,
  audioDur,
  language = "auto",
  task = "transcribe",
  detectLanguage = true,
  returnTimestamps = true,
  chunkLengthS = 30,
  strideLengthS = 5,
  maxNewTokens = 0,
  noRepeatNgramSize = 3,
  reqDisposeEpoch = disposeEpoch,
}) {
  const myDisposeEpoch = reqDisposeEpoch;
  if (myDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("Transcribe cancelled by dispose before start");
  }
  if (!pipe) {
    await ensureLoaded({ emitReady: false, reqDisposeEpoch: myDisposeEpoch });
  }
  const myLoadEpoch = loadEpoch;
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !pipe) {
    throw makeCancelError("Transcribe cancelled by dispose or reload");
  }

  const rawPcm = audio instanceof Float32Array ? audio : new Float32Array(audio || []);
  const inputNonFinite = countNonFiniteSamples(rawPcm);
  const { pcm } = sanitizePcm(rawPcm);

  const reqLang = String(language || "auto").toLowerCase();
  const reqTask = task === "translate" ? "translate" : "transcribe";
  const requestedTsMode = returnTimestamps === "word"
    ? "word"
    : returnTimestamps === false
    ? false
    : true;
  const wantTimestamps = requestedTsMode !== false;
  const safeChunkS = Math.max(4, Math.min(30, Number(chunkLengthS) || 30));
  const safeStrideS = Math.max(0, Math.min(Math.floor(safeChunkS / 2), Number(strideLengthS ?? 5)));

  if (!pcm.length) {
    const fallbackLang = reqLang === "auto" ? "en" : reqLang;
    post({
      type: "result",
      id,
      text: "",
      chunks: [],
      ms: 0,
      detectMs: 0,
      tokens: 0,
      tokPerSec: 0,
      audioSec: 0,
      sampleCount: 0,
      rtf: 0,
      speedup: 0,
      nanCount: inputNonFinite,
      detectedLang: null,
      detectedProb: null,
      langProbs: [],
      requestedLanguage: reqLang,
      usedLanguage: fallbackLang,
      task: reqTask,
      timestampMode: wantTimestamps ? (requestedTsMode === "word" ? "word" : "segments") : "plain",
      chunkLengthS: safeChunkS,
      strideLengthS: safeStrideS,
      promptTokens: buildWhisperPromptTokens({
        language: fallbackLang,
        task: reqTask,
        returnTimestamps: wantTimestamps,
        langToId,
        sotId,
        taskToId,
        noTimestampsId,
      }),
      device,
      dtype: MODEL_DTYPE,
    });
    return;
  }

  let detectedLang = null;
  let detectedProb = null;
  let langProbs = [];
  let langNanCount = 0;
  let detectMs = 0;

  if (detectLanguage !== false || reqLang === "auto") {
    const td0 = performance.now();
    try {
      const det = await detectLanguageWindow(pcm);
      detectMs = Math.max(1, Math.round(performance.now() - td0));
      if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
        throw makeCancelError("Language detection cancelled by dispose or reload");
      }
      if (det) {
        detectedLang = det.detected;
        detectedProb = det.prob;
        langProbs = det.probs.slice(0, 8);
        langNanCount += det.nanCount || 0;
      }
    } catch (err) {
      if (err?.cancelledByEpoch) throw err;
      detectMs = Math.max(0, Math.round(performance.now() - td0));
    }
  }

  const usedLanguage = reqLang === "auto" ? (detectedLang || "en") : reqLang;
  const audioSec = Number(audioDur) > 0 ? Number(audioDur) : pcm.length / SAMPLE_RATE;

  const genOpts = {
    language: usedLanguage,
    task: reqTask,
    return_timestamps: requestedTsMode,
    chunk_length_s: safeChunkS,
    stride_length_s: safeStrideS,
  };
  const ngram = Math.floor(Number(noRepeatNgramSize));
  if (Number.isFinite(ngram) && ngram > 0) {
    genOpts.no_repeat_ngram_size = Math.min(6, ngram);
  }
  const maxTok = Math.floor(Number(maxNewTokens) || 0);
  if (maxTok > 0) {
    genOpts.max_new_tokens = Math.max(8, Math.min(448, maxTok));
  }

  let actualTsMode = requestedTsMode === "word"
    ? "word"
    : requestedTsMode === false
    ? "plain"
    : "segments";
  let fallbackNote = null;

  const t0 = performance.now();
  let output;
  try {
    output = await pipe(pcm, genOpts);
  } catch (err) {
    if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
      throw makeCancelError("Transcribe aborted during dispose or reload");
    }
    if (requestedTsMode === "word") {
      // Cross-attention outputs may be absent on some ONNX exports; degrade honestly to segment timestamps.
      genOpts.return_timestamps = true;
      actualTsMode = "segments-fallback";
      fallbackNote = `Word-level cross-attention timestamps unavailable (${
        err?.message ?? err
      }); fell back to segment timestamps.`;
      output = await pipe(pcm, genOpts);
    } else {
      throw err;
    }
  }
  const ms = Math.max(1, Math.round(performance.now() - t0));

  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
    throw makeCancelError("Transcribe result discarded after dispose or reload");
  }

  const text = (
    Array.isArray(output) ? output.map((o) => o?.text || "").join(" ") : (output?.text || "")
  )
    .replace(/\s+/g, " ")
    .trim();

  const rawChunks = Array.isArray(output)
    ? output.flatMap((o) => o?.chunks || [])
    : (output?.chunks || []);
  const { chunks, nanTimestamps } = wantTimestamps
    ? normalizeTimestampChunks(rawChunks, audioSec)
    : { chunks: [], nanTimestamps: 0 };

  let tokens = null;
  let tokenNanCount = 0;
  try {
    const enc = pipe.tokenizer(text);
    tokens = enc?.input_ids?.dims
      ? enc.input_ids.dims[enc.input_ids.dims.length - 1]
      : (enc?.input_ids?.size ?? null);
    if (tokens != null && !Number.isFinite(tokens)) {
      tokenNanCount += 1;
      tokens = null;
    }
  } catch {
    tokens = null;
  }

  const rtf = audioSec > 0 ? (ms / 1000) / audioSec : 0;
  const speedup = ms > 0 && audioSec > 0 ? audioSec / (ms / 1000) : 0;
  const tokPerSec = tokens != null && ms > 0 ? tokens / (ms / 1000) : null;
  const metricValues = [
    ms,
    audioSec,
    rtf,
    speedup,
    ...(detectedProb != null ? [detectedProb] : []),
    ...langProbs.map((p) => p.prob),
  ];
  const nanCount = inputNonFinite + nanTimestamps + tokenNanCount + langNanCount +
    countNonFiniteSamples(metricValues);

  const promptTokens = buildWhisperPromptTokens({
    language: usedLanguage,
    task: reqTask,
    returnTimestamps: wantTimestamps,
    langToId,
    sotId,
    taskToId,
    noTimestampsId,
  });

  post({
    type: "result",
    id,
    text,
    chunks,
    ms,
    detectMs,
    tokens,
    tokPerSec,
    audioSec,
    sampleCount: pcm.length,
    rtf,
    speedup,
    nanCount,
    detectedLang,
    detectedProb,
    langProbs,
    requestedLanguage: reqLang,
    usedLanguage,
    task: reqTask,
    timestampMode: actualTsMode,
    fallbackNote,
    chunkLengthS: safeChunkS,
    strideLengthS: safeStrideS,
    promptTokens,
    returnTimestamps: wantTimestamps,
    maxNewTokens: maxTok > 0 ? genOpts.max_new_tokens : null,
    noRepeatNgramSize: genOpts.no_repeat_ngram_size ?? 0,
    device,
    dtype: MODEL_DTYPE,
  });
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

    if (type === "load") {
      const reqDispose = disposeEpoch;
      await enqueueOp(() => ensureLoaded({ emitReady: true, reqDisposeEpoch: reqDispose }));
    } else if (type === "transcribe") {
      const reqDispose = disposeEpoch;
      await enqueueOp(() =>
        transcribe({
          id,
          audio: data.audio,
          audioDur: data.audioDur,
          language: data.language,
          task: data.task,
          detectLanguage: data.detectLanguage,
          returnTimestamps: data.returnTimestamps,
          chunkLengthS: data.chunkLengthS,
          strideLengthS: data.strideLengthS,
          maxNewTokens: data.maxNewTokens,
          noRepeatNgramSize: data.noRepeatNgramSize,
          reqDisposeEpoch: reqDispose,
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
