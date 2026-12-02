// Stage 1 Web Worker: Pipecat Voice Reader (pipecat-ai/voice-reader rc6-tiny, BSD-2-Clause)
// Runs strictly off the main thread via raw ONNX Runtime Web 1.21.0 (CPU WASM EP).
//
// Precision note from Stage 0 live Chrome probe:
//   voice-reader-tiny/model.int8.onnx (14.15 MB) and voice-reader-base/model.int8.onnx (28.58 MB)
//   both emit ConvInteger(10) node '/exported/model/conv1/Conv_quant', which onnxruntime-web 1.21.0
//   WASM EP rejects with ERROR_CODE 9. voice-reader-tiny/model.onnx (53.38 MB fp32, parity diff
//   <= 1.3e-7 vs int8 per MANIFEST.json) runs cleanly on CPU WASM at 68-152 ms per 4-8 s window
//   with 0 NaN across all 7 calibrated outputs (tone, sarcasm, laughter, sad, upset, arousal,
//   speech_rate).

import {
  computeVoiceReaderLogMel,
  SAMPLE_RATE,
  TONE_LABELS,
  VOICE_READER_BYTES,
  VOICE_READER_FILE,
  VOICE_READER_READ_FRAMES,
  VOICE_READER_SIZE_MB,
} from "./prosody-core.mjs";

const ORT_URL = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/ort.wasm.min.mjs";
const ORT_WASM = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/";
const MODEL_URL =
  "https://huggingface.co/pipecat-ai/voice-reader/resolve/main/voice-reader-tiny/model.onnx";
const CACHE_NAME = "pipecat-voice-reader-cache";

let ort = null;
let session = null;
let device = "wasm";
let loadingPromise = null;
let loadEpoch = 0;
let disposeEpoch = 0;

// Strict FIFO serialization for all ONNX Runtime operations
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

let lastProgressAt = 0;
function emitDownloadProgress(loaded, total, force = false) {
  const now = performance.now();
  const done = total > 0 && loaded >= total;
  if (!force && !done && now - lastProgressAt < 140) return;
  lastProgressAt = now;
  const pct = total > 0 ? Math.min(100, (loaded / total) * 100) : 0;
  post({
    type: "progress",
    p: {
      status: "progress",
      file: VOICE_READER_FILE,
      loaded,
      total,
      progress: pct,
    },
  });
}

async function fetchModelBytes(myLoadEpoch, myDisposeEpoch) {
  let cache = null;
  try {
    cache = await caches.open(CACHE_NAME);
  } catch {
    cache = null;
  }

  const cached = cache ? await cache.match(MODEL_URL) : null;
  if (cached) {
    const ab = await cached.arrayBuffer();
    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
      throw makeCancelError("Voice Reader cache read cancelled by dispose");
    }
    emitDownloadProgress(ab.byteLength, ab.byteLength, true);
    return new Uint8Array(ab);
  }

  const resp = await fetch(MODEL_URL);
  if (!resp.ok || !resp.body) {
    throw new Error(`Voice Reader model fetch failed (HTTP ${resp.status})`);
  }

  const total = Number(resp.headers.get("content-length")) || VOICE_READER_BYTES;
  const reader = resp.body.getReader();
  const chunks = [];
  let received = 0;

  for (;;) {
    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
      try {
        await reader.cancel();
      } catch {
        // Ignore reader cancel error on dispose.
      }
      throw makeCancelError("Voice Reader download cancelled by dispose");
    }
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    received += value.length;
    emitDownloadProgress(received, total, false);
  }

  const merged = new Uint8Array(received);
  let offset = 0;
  for (const chunk of chunks) {
    merged.set(chunk, offset);
    offset += chunk.length;
  }
  emitDownloadProgress(received, total, true);

  if (cache) {
    try {
      await cache.put(
        MODEL_URL,
        new Response(merged.slice(), {
          headers: {
            "content-type": "application/octet-stream",
            "content-length": String(received),
          },
        }),
      );
    } catch {
      // Best-effort Cache Storage persistence.
    }
  }
  return merged;
}

async function disposeSession() {
  const prev = session;
  session = null;
  loadingPromise = null;
  if (prev) {
    try {
      await prev.release?.();
    } catch {
      // Ignore ORT release errors during worker teardown.
    }
  }
}

async function ensureLoaded({ emitReady = true, reqDisposeEpoch = disposeEpoch } = {}) {
  if (reqDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("Voice Reader load cancelled by dispose");
  }
  if (session) {
    if (emitReady) {
      post({
        type: "ready",
        device,
        dtype: "fp32",
        sizeMB: VOICE_READER_SIZE_MB,
        inputNames: session.inputNames,
        outputNames: session.outputNames,
      });
    }
    return session;
  }
  if (loadingPromise) {
    const existing = await loadingPromise;
    if (reqDisposeEpoch !== disposeEpoch || !session) {
      throw makeCancelError("Voice Reader load cancelled while awaiting active load");
    }
    if (emitReady) {
      post({
        type: "ready",
        device,
        dtype: "fp32",
        sizeMB: VOICE_READER_SIZE_MB,
        inputNames: session.inputNames,
        outputNames: session.outputNames,
      });
    }
    return existing;
  }

  const myLoadEpoch = ++loadEpoch;
  const myDisposeEpoch = reqDisposeEpoch;

  const task = (async () => {
    if (!ort) {
      ort = await import(ORT_URL);
      ort.env.wasm.wasmPaths = ORT_WASM;
      ort.env.wasm.numThreads = 1;
    }
    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
      throw makeCancelError("Voice Reader load cancelled before fetch");
    }

    const bytes = await fetchModelBytes(myLoadEpoch, myDisposeEpoch);
    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
      throw makeCancelError("Voice Reader load cancelled before session creation");
    }

    const created = await ort.InferenceSession.create(bytes, {
      executionProviders: ["wasm"],
    });
    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
      try {
        await created.release?.();
      } catch {
        // Ignore release error on cancelled session.
      }
      throw makeCancelError("Voice Reader load cancelled after session creation");
    }

    session = created;
    device = "wasm";
    return created;
  })();

  loadingPromise = task;
  try {
    const resolved = await task;
    if (emitReady && myLoadEpoch === loadEpoch && myDisposeEpoch === disposeEpoch) {
      post({
        type: "ready",
        device,
        dtype: "fp32",
        sizeMB: VOICE_READER_SIZE_MB,
        inputNames: resolved.inputNames,
        outputNames: resolved.outputNames,
      });
    }
    return resolved;
  } finally {
    if (loadingPromise === task) loadingPromise = null;
  }
}

async function analyzeWindows({ id, pcm, windows, reqDisposeEpoch = disposeEpoch }) {
  if (reqDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("Analysis cancelled by dispose before start");
  }
  const sess = await ensureLoaded({ emitReady: false, reqDisposeEpoch });
  const myLoadEpoch = loadEpoch;
  if (reqDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !session) {
    throw makeCancelError("Analysis cancelled by dispose or reload");
  }

  const audio = pcm instanceof Float32Array ? pcm : new Float32Array(pcm || []);
  if (!audio.length) {
    throw new Error("Pipecat Voice Reader received empty audio.");
  }
  const winList = Array.isArray(windows) && windows.length > 0
    ? windows
    : [{ index: 0, startSec: 0, endSec: audio.length / SAMPLE_RATE }];

  const inputName = sess.inputNames[0] || "input_features";
  const tAll = performance.now();
  let featTotalMs = 0;
  let inferTotalMs = 0;
  let nanCount = 0;
  const readings = [];

  for (let i = 0; i < winList.length; i++) {
    if (reqDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
      throw makeCancelError("Analysis cancelled mid-batch by dispose");
    }
    const w = winList[i];
    const s0 = Math.max(0, Math.min(audio.length - 1, Math.floor((w.startSec || 0) * SAMPLE_RATE)));
    const s1 = Math.max(s0 + 1, Math.min(audio.length, Math.ceil((w.endSec || audio.length / SAMPLE_RATE) * SAMPLE_RATE)));
    const slice = audio.subarray(s0, s1);

    const f0 = performance.now();
    const feat = computeVoiceReaderLogMel(slice, VOICE_READER_READ_FRAMES);
    const featMs = Math.round(performance.now() - f0);
    featTotalMs += featMs;

    const i0 = performance.now();
    const inputTensor = new ort.Tensor("float32", feat.data, feat.dims);
    const out = await sess.run({ [inputName]: inputTensor });
    const inferMs = Math.round(performance.now() - i0);
    inferTotalMs += inferMs;

    const readScalar = (name) => {
      const v = out[name]?.data?.[0];
      if (!Number.isFinite(v)) {
        nanCount += 1;
        return 0;
      }
      return Number(v);
    };

    const toneArr = out.tone?.data || [];
    const tone = {};
    for (let k = 0; k < TONE_LABELS.length; k++) {
      const v = toneArr[k];
      if (!Number.isFinite(v)) {
        nanCount += 1;
        tone[TONE_LABELS[k]] = 0;
      } else {
        tone[TONE_LABELS[k]] = Number(v);
      }
    }

    readings.push({
      index: w.index ?? i,
      startSec: w.startSec,
      endSec: w.endSec,
      frames: feat.frames,
      featMs,
      inferMs,
      tone,
      sarcasm: readScalar("sarcasm"),
      laughter: readScalar("laughter"),
      sad: readScalar("sad"),
      upset: readScalar("upset"),
      arousal: readScalar("arousal"),
      speech_rate: readScalar("speech_rate"),
    });

    post({
      type: "progress",
      p: {
        status: "analyze",
        completed: i + 1,
        total: winList.length,
        progress: Math.round(((i + 1) / winList.length) * 100),
      },
    });
  }

  const totalMs = Math.max(1, Math.round(performance.now() - tAll));
  post({
    type: "result",
    id,
    readings,
    totalMs,
    avgWindowMs: Math.round(totalMs / Math.max(1, readings.length)),
    featTotalMs,
    inferTotalMs,
    nanCount,
    device,
    dtype: "fp32",
  });
}

self.addEventListener("message", async (e) => {
  const data = e.data || {};
  const { type, id } = data;
  try {
    if (type === "dispose") {
      disposeEpoch += 1;
      loadEpoch += 1;
      await enqueueOp(async () => {
        await disposeSession();
        post({ type: "disposed" });
      });
      return;
    }

    if (type === "load") {
      const reqDisposeEpoch = disposeEpoch;
      await enqueueOp(() => ensureLoaded({ emitReady: true, reqDisposeEpoch }));
    } else if (type === "analyzeWindows") {
      const reqDisposeEpoch = disposeEpoch;
      await enqueueOp(() =>
        analyzeWindows({
          id,
          pcm: data.pcm,
          windows: data.windows,
          reqDisposeEpoch,
        }),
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

import "../../lib/cos-worker-bridge.mjs";
