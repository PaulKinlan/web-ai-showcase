// Wav2Vec2-Base SUPERB Emotion Recognition Web Worker — off-main-thread audio classification
// via shared ../../lib/webai.js (Transformers.js 3.7.5, CPU WASM q4, 89.86 MB = 89,863,840 B).
//
// HF ONNX : onnx-community/wav2vec2-base-superb-er-ONNX (apache-2.0, q4: onnx/model_q4.onnx)
// Upstream: superb/wav2vec2-base-superb-er (apache-2.0, 12-layer Wav2Vec2-Base + weighted layer sum)

import { TRANSFORMERS_URL } from "../../lib/webai.js";
import {
  computeCnnFrameEnvelope,
  countNonFiniteSamples,
  MODEL_DTYPE,
  MODEL_SIZE_MB,
  normalizeErScores,
  SAMPLE_RATE,
  sanitizePcm,
  SUPERB_ER_LABELS,
} from "./er-core.mjs";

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
      "onnx-community/wav2vec2-base-superb-er-ONNX",
      {
        device: "wasm",
        dtype: "q4",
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
  { id, audio, audioDur, topK = SUPERB_ER_LABELS.length, reqDisposeEpoch = disposeEpoch },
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
      topLabel: "neu",
      topName: "Neutral",
      topScore: 0,
      secondLabel: "hap",
      secondName: "Happy",
      secondScore: 0,
      margin: 0,
      highArousalMass: 0,
      valenceBalance: 0,
      entropyBits: 0,
      maxEntropyBits: Math.log2(SUPERB_ER_LABELS.length),
      byLabel: { neu: 0, hap: 0, ang: 0, sad: 0 },
      scores: SUPERB_ER_LABELS.map((label) => ({ label, name: label, score: 0 })),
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

  const k = Math.max(1, Math.min(SUPERB_ER_LABELS.length, Number(topK) || SUPERB_ER_LABELS.length));
  const audioSec = Number(audioDur) > 0 ? Number(audioDur) : pcm.length / SAMPLE_RATE;

  const t0 = performance.now();
  const output = await pipe(pcm, { top_k: k });
  const ms = Math.max(1, Math.round(performance.now() - t0));

  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
    throw makeCancelError("Classification result discarded after dispose or reload");
  }

  const normalized = normalizeErScores(output);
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
      topName: normalized.topName,
      topScore: normalized.topScore,
      secondLabel: normalized.secondLabel,
      secondName: normalized.secondName,
      secondScore: normalized.secondScore,
      margin: normalized.margin,
      highArousalMass: normalized.highArousalMass,
      valenceBalance: normalized.valenceBalance,
      entropyBits: normalized.entropyBits,
      maxEntropyBits: normalized.maxEntropyBits,
      byLabel: normalized.byLabel,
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
