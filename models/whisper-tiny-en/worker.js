// Whisper-Tiny EN ASR Web Worker — off-main-thread speech recognition via shared ../../lib/webai.js
// (Transformers.js 3.7.5, CPU WASM q8, 40.85 MB = 40,852,295 bytes).
//
// HF ONNX : Xenova/whisper-tiny.en (apache-2.0, q8: encoder_model_quantized + decoder_model_merged_quantized)
// Upstream: openai/whisper-tiny.en (apache-2.0, 37.8M parameters, 80-bin Log-Mel, 30 s fixed encoder window)

import { TRANSFORMERS_URL } from "../../lib/webai.js";
import {
  countNonFiniteSamples,
  MODEL_DTYPE,
  MODEL_SIZE_MB,
  normalizeTimestampChunks,
  SAMPLE_RATE,
  sanitizePcm,
} from "./whisper-tiny-en-core.mjs";

let pipe = null;
let device = "wasm";
let loadingPromise = null;
let loadEpoch = 0;
let disposeEpoch = 0;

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
      // Ignore disposal errors during worker teardown.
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
        sizeMB: MODEL_SIZE_MB,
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
        sizeMB: MODEL_SIZE_MB,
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
      "automatic-speech-recognition",
      "Xenova/whisper-tiny.en",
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
        sizeMB: MODEL_SIZE_MB,
      });
    }
    return resolved;
  } finally {
    if (loadingPromise === task) {
      loadingPromise = null;
    }
  }
}

async function transcribe({
  id,
  audio,
  audioDur,
  returnTimestamps = true,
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

  if (!pcm.length) {
    post({
      type: "result",
      id,
      text: "",
      chunks: [],
      ms: 0,
      tokens: 0,
      tokPerSec: 0,
      audioSec: 0,
      sampleCount: 0,
      rtf: 0,
      speedup: 0,
      nanCount: inputNonFinite,
      device,
      dtype: MODEL_DTYPE,
    });
    return;
  }

  const audioSec = Number(audioDur) > 0 ? Number(audioDur) : pcm.length / SAMPLE_RATE;
  const wantTimestamps = returnTimestamps !== false;
  const genOpts = {
    return_timestamps: wantTimestamps,
    chunk_length_s: 30,
    stride_length_s: 5,
  };
  const ngram = Math.floor(Number(noRepeatNgramSize));
  if (Number.isFinite(ngram) && ngram > 0) {
    genOpts.no_repeat_ngram_size = Math.min(6, ngram);
  }
  const maxTok = Math.floor(Number(maxNewTokens) || 0);
  if (maxTok > 0) {
    genOpts.max_new_tokens = Math.max(8, Math.min(448, maxTok));
  }

  const t0 = performance.now();
  const output = await pipe(pcm, genOpts);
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
  const metricValues = [ms, audioSec, rtf, speedup];
  const nanCount = inputNonFinite + nanTimestamps + tokenNanCount +
    countNonFiniteSamples(metricValues);

  post({
    type: "result",
    id,
    text,
    chunks,
    ms,
    tokens,
    tokPerSec,
    audioSec,
    sampleCount: pcm.length,
    rtf,
    speedup,
    nanCount,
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
          returnTimestamps: data.returnTimestamps,
          maxNewTokens: data.maxNewTokens,
          noRepeatNgramSize: data.noRepeatNgramSize,
          reqDisposeEpoch: reqDispose,
        })
      );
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
