// Wav2Vec2-Base SUPERB Keyword Spotting Web Worker — off-main-thread audio classification
// via shared ../../lib/webai.js (Transformers.js 3.7.5, CPU WASM q8, 95.89 MB = 95,885,969 B).
//
// HF ONNX : Xenova/wav2vec2-base-superb-ks (apache-2.0, q8: onnx/model_quantized.onnx)
// Upstream: superb/wav2vec2-base-superb-ks (apache-2.0, 12-layer Wav2Vec2-Base + weighted layer sum)

import { TRANSFORMERS_URL } from "../../lib/webai.js";
import {
  computeCnnFrameEnvelope,
  countNonFiniteSamples,
  MODEL_DTYPE,
  MODEL_SIZE_MB,
  normalizeKsScores,
  SAMPLE_RATE,
  sanitizePcm,
  SUPERB_KS_LABELS,
} from "./wav2vec2-base-superb-ks-core.mjs";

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

function post(msg, transfer = []) {
  self.postMessage(msg, transfer);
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
      "audio-classification",
      "Xenova/wav2vec2-base-superb-ks",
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

async function classify(
  { id, audio, audioDur, topK = SUPERB_KS_LABELS.length, reqDisposeEpoch = disposeEpoch },
) {
  const myDisposeEpoch = reqDisposeEpoch;
  if (myDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("Classification cancelled by dispose before start");
  }
  if (!pipe) {
    await ensureLoaded({ emitReady: false, reqDisposeEpoch: myDisposeEpoch });
  }
  const myLoadEpoch = loadEpoch;
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !pipe) {
    throw makeCancelError("Classification cancelled by dispose or reload");
  }

  const rawPcm = audio instanceof Float32Array ? audio : new Float32Array(audio || []);
  const inputNonFinite = countNonFiniteSamples(rawPcm);
  const { pcm } = sanitizePcm(rawPcm);

  if (!pcm.length) {
    post({
      type: "result",
      id,
      topLabel: "_silence_",
      topScore: 0,
      secondLabel: "_unknown_",
      secondScore: 0,
      margin: 0,
      commandMass: 0,
      unknownScore: 0,
      silenceScore: 0,
      entropyBits: 0,
      maxEntropyBits: Math.log2(SUPERB_KS_LABELS.length),
      scores: SUPERB_KS_LABELS.map((label) => ({
        label,
        score: 0,
        isCommand: label !== "_unknown_" && label !== "_silence_",
      })),
      cnnFrames: 0,
      rms: new Float32Array(0),
      zcr: new Float32Array(0),
      maxRms: 0,
      ms: 0,
      audioSec: 0,
      sampleCount: 0,
      rtf: 0,
      nanCount: inputNonFinite,
      device,
      dtype: MODEL_DTYPE,
    });
    return;
  }

  const k = Math.max(1, Math.min(SUPERB_KS_LABELS.length, Number(topK) || SUPERB_KS_LABELS.length));
  const audioSec = Number(audioDur) > 0 ? Number(audioDur) : pcm.length / SAMPLE_RATE;

  const t0 = performance.now();
  const output = await pipe(pcm, { top_k: k });
  const ms = Math.max(1, Math.round(performance.now() - t0));

  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
    throw makeCancelError("Classification result discarded after dispose or reload");
  }

  const normalized = normalizeKsScores(output);
  const env = computeCnnFrameEnvelope(pcm, SAMPLE_RATE);
  const rtf = audioSec > 0 ? (ms / 1000) / audioSec : 0;
  const metricValues = [ms, audioSec, rtf, normalized.topScore, normalized.entropyBits];
  const nanCount = inputNonFinite + normalized.nanCount + env.nanCount +
    countNonFiniteSamples(metricValues);

  post(
    {
      type: "result",
      id,
      topLabel: normalized.topLabel,
      topScore: normalized.topScore,
      secondLabel: normalized.secondLabel,
      secondScore: normalized.secondScore,
      margin: normalized.margin,
      commandMass: normalized.commandMass,
      unknownScore: normalized.unknownScore,
      silenceScore: normalized.silenceScore,
      entropyBits: normalized.entropyBits,
      maxEntropyBits: normalized.maxEntropyBits,
      scores: normalized.scores,
      cnnFrames: env.frames,
      rms: env.rms,
      zcr: env.zcr,
      maxRms: env.maxRms,
      ms,
      audioSec,
      sampleCount: pcm.length,
      rtf,
      nanCount,
      device,
      dtype: MODEL_DTYPE,
    },
    [env.rms.buffer, env.zcr.buffer],
  );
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
    } else if (type === "classify") {
      const reqDispose = disposeEpoch;
      await enqueueOp(() =>
        classify({
          id,
          audio: data.audio,
          audioDur: data.audioDur,
          topK: data.topK,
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
