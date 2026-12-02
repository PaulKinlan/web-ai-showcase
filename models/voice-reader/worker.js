// Dedicated Module Web Worker for Pipecat Voice Reader
// (pipecat-ai/voice-reader rc6-tiny, voice-reader-tiny/model.onnx, 53.38 MB fp32, BSD-2-Clause).
//
// Runs strictly off the main thread via allowlisted onnxruntime-web 1.21.0 (CPU WASM EP).
// Precision rationale from Stage 0 live Chrome probe:
//   voice-reader-tiny/model.int8.onnx (14.15 MB) and voice-reader-base/model.int8.onnx (28.58 MB)
//   both emit ConvInteger(10) node '/exported/model/conv1/Conv_quant', which onnxruntime-web 1.21.0
//   WASM EP rejects with ERROR_CODE 9. voice-reader-tiny/model.onnx (53,375,285 B = 53.38 MB fp32,
//   parity max abs diff <= 1.32e-7 vs int8 per MANIFEST.json) runs cleanly on CPU WASM at
//   ~68-152 ms per 4-8 s window with 0 NaN across all 7 calibrated outputs.
//
// Cache Storage persistence: stores voice-reader-tiny/model.onnx under its exact HF resolve URL
// so lib/model-cache.js detects it and createModelLoader auto-initialises on warm visits.

import {
  computeToneMargin,
  computeVoiceReaderLogMel,
  derivePreTempToneLogits,
  getDominantTone,
  MODEL_DTYPE,
  MODEL_FILE,
  MODEL_SIZE_BYTES,
  MODEL_SIZE_MB,
  probToLogOdds,
  READ_FRAMES,
  SAMPLE_RATE,
  TONE_LABELS,
} from "./vr-core.mjs";

const ORT_URL = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/ort.wasm.min.mjs";
const ORT_WASM = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/";
const MODEL_URL =
  "https://huggingface.co/pipecat-ai/voice-reader/resolve/main/voice-reader-tiny/model.onnx";
const CACHE_NAME = "pipecat-voice-reader-cache";

let ort = null;
let session = null;
let device = "wasm (onnxruntime-web)";
let opQueue = Promise.resolve();
let loadEpoch = 0;
let disposeEpoch = 0;

function post(msg) {
  self.postMessage(msg);
}

function makeEpochCancelledError(message = "Operation cancelled by worker disposal") {
  const err = new Error(message);
  err.cancelledByEpoch = true;
  return err;
}

function checkEpoch(reqLoadEpoch, reqDisposeEpoch) {
  if (reqLoadEpoch !== loadEpoch || reqDisposeEpoch !== disposeEpoch) {
    throw makeEpochCancelledError();
  }
}

async function fetchModelBytes(reqLoadEpoch, reqDisposeEpoch) {
  let cache = null;
  try {
    cache = await caches.open(CACHE_NAME);
  } catch {
    cache = null;
  }

  const hit = cache ? await cache.match(MODEL_URL) : null;
  checkEpoch(reqLoadEpoch, reqDisposeEpoch);
  if (hit) {
    const ab = await hit.arrayBuffer();
    checkEpoch(reqLoadEpoch, reqDisposeEpoch);
    const total = ab.byteLength || MODEL_SIZE_BYTES;
    // Emit initiate -> done without prior progress so download-tracker marks file as "cached"
    post({
      type: "progress",
      p: {
        status: "initiate",
        file: MODEL_FILE,
        name: MODEL_FILE,
        total,
      },
    });
    post({
      type: "progress",
      p: {
        status: "done",
        file: MODEL_FILE,
        name: MODEL_FILE,
        total,
      },
    });
    return new Uint8Array(ab);
  }

  post({
    type: "progress",
    p: {
      status: "initiate",
      file: MODEL_FILE,
      name: MODEL_FILE,
      total: MODEL_SIZE_BYTES,
    },
  });

  const resp = await fetch(MODEL_URL);
  checkEpoch(reqLoadEpoch, reqDisposeEpoch);
  if (!resp.ok || !resp.body) {
    throw new Error(`Pipecat Voice Reader model fetch failed (HTTP ${resp.status})`);
  }

  const fileTotal = Number(resp.headers.get("content-length")) || MODEL_SIZE_BYTES;
  post({
    type: "progress",
    p: {
      status: "download",
      file: MODEL_FILE,
      name: MODEL_FILE,
      total: fileTotal,
    },
  });

  const reader = resp.body.getReader();
  const parts = [];
  let received = 0;
  let lastEmit = -Infinity;

  for (;;) {
    if (reqLoadEpoch !== loadEpoch || reqDisposeEpoch !== disposeEpoch) {
      try {
        await reader.cancel();
      } catch {
        // Ignore reader cancel errors on disposal.
      }
      throw makeEpochCancelledError("Voice Reader download cancelled by disposal");
    }
    const { done, value } = await reader.read();
    checkEpoch(reqLoadEpoch, reqDisposeEpoch);
    if (done) break;
    parts.push(value);
    received += value.length;
    const now = performance.now();
    if (now - lastEmit >= 100 || received >= fileTotal) {
      lastEmit = now;
      post({
        type: "progress",
        p: {
          status: "progress",
          file: MODEL_FILE,
          name: MODEL_FILE,
          loaded: received,
          total: fileTotal,
          progress: fileTotal > 0 ? Math.min(100, (received / fileTotal) * 100) : 0,
        },
      });
    }
  }

  const merged = new Uint8Array(received);
  let offset = 0;
  for (const part of parts) {
    merged.set(part, offset);
    offset += part.length;
  }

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

  post({
    type: "progress",
    p: {
      status: "done",
      file: MODEL_FILE,
      name: MODEL_FILE,
      loaded: received,
      total: received,
      progress: 100,
    },
  });

  return merged;
}

async function ensureLoaded(reqLoadEpoch, reqDisposeEpoch, { emitReady = true } = {}) {
  checkEpoch(reqLoadEpoch, reqDisposeEpoch);
  if (session) {
    if (emitReady) {
      post({
        type: "ready",
        device,
        dtype: MODEL_DTYPE,
        sizeMB: MODEL_SIZE_MB,
        inputNames: session.inputNames,
        outputNames: session.outputNames,
      });
    }
    return session;
  }

  if (!ort) {
    ort = await import(ORT_URL);
    checkEpoch(reqLoadEpoch, reqDisposeEpoch);
    ort.env.wasm.wasmPaths = ORT_WASM;
    ort.env.wasm.numThreads = 1;
  }

  const bytes = await fetchModelBytes(reqLoadEpoch, reqDisposeEpoch);
  checkEpoch(reqLoadEpoch, reqDisposeEpoch);

  const created = await ort.InferenceSession.create(bytes, {
    executionProviders: ["wasm"],
  });
  if (reqLoadEpoch !== loadEpoch || reqDisposeEpoch !== disposeEpoch) {
    try {
      await created?.release?.();
    } catch {
      // Ignore release errors during superseded load.
    }
    throw makeEpochCancelledError("Voice Reader load cancelled after session creation");
  }

  session = created;
  device = "wasm (onnxruntime-web)";
  if (emitReady) {
    post({
      type: "ready",
      device,
      dtype: MODEL_DTYPE,
      sizeMB: MODEL_SIZE_MB,
      inputNames: session.inputNames,
      outputNames: session.outputNames,
    });
  }
  return session;
}

/**
 * Run Whisper 8s Slaney log-mel extraction and voice-reader-tiny/model.onnx inference across
 * one or more audio windows, auditing every raw output value for NaN/Inf.
 */
async function analyzeWindows(id, pcm, opts, reqLoadEpoch, reqDisposeEpoch) {
  const sess = await ensureLoaded(reqLoadEpoch, reqDisposeEpoch, { emitReady: false });
  const audio = pcm instanceof Float32Array ? pcm : new Float32Array(pcm || []);
  if (!audio.length) {
    throw new Error("Pipecat Voice Reader received empty audio.");
  }

  const durationSec = audio.length / SAMPLE_RATE;
  const winList = Array.isArray(opts?.windows) && opts.windows.length > 0
    ? opts.windows
    : [{ index: 0, startSec: 0, endSec: durationSec, centerSec: durationSec / 2 }];
  const readFramesOpt = Array.isArray(opts?.readFrames) && opts.readFrames.length > 0
    ? opts.readFrames
    : READ_FRAMES;

  const inputName = sess.inputNames[0] || "input_features";
  const tAll = performance.now();
  let featTotalMs = 0;
  let inferTotalMs = 0;
  let nanCount = 0;
  let totalOutputsChecked = 0;
  const rawRanges = {
    tone: [Infinity, -Infinity],
    sarcasm: [Infinity, -Infinity],
    laughter: [Infinity, -Infinity],
    sad: [Infinity, -Infinity],
    upset: [Infinity, -Infinity],
    arousal: [Infinity, -Infinity],
    speech_rate: [Infinity, -Infinity],
  };

  const trackVal = (key, raw) => {
    totalOutputsChecked += 1;
    if (!Number.isFinite(raw)) {
      nanCount += 1;
      return 0;
    }
    const v = Number(raw);
    if (v < rawRanges[key][0]) rawRanges[key][0] = v;
    if (v > rawRanges[key][1]) rawRanges[key][1] = v;
    return v;
  };

  const readings = [];

  for (let i = 0; i < winList.length; i++) {
    checkEpoch(reqLoadEpoch, reqDisposeEpoch);
    const w = winList[i];
    const s0 = Math.max(0, Math.min(audio.length - 1, Math.floor((w.startSec || 0) * SAMPLE_RATE)));
    const s1 = Math.max(
      s0 + 1,
      Math.min(audio.length, Math.ceil((w.endSec || durationSec) * SAMPLE_RATE)),
    );
    const slice = audio.subarray(s0, s1);

    const f0 = performance.now();
    const feat = computeVoiceReaderLogMel(slice, readFramesOpt);
    const featMs = Math.max(1, Math.round(performance.now() - f0));
    featTotalMs += featMs;

    const i0 = performance.now();
    const inputTensor = new ort.Tensor("float32", feat.data, feat.dims);
    const out = await sess.run({ [inputName]: inputTensor });
    checkEpoch(reqLoadEpoch, reqDisposeEpoch);
    const inferMs = Math.max(1, Math.round(performance.now() - i0));
    inferTotalMs += inferMs;

    const toneArr = out.tone?.data || [];
    const tone = {};
    for (let k = 0; k < TONE_LABELS.length; k++) {
      tone[TONE_LABELS[k]] = trackVal("tone", toneArr[k]);
    }
    const sarcasm = trackVal("sarcasm", out.sarcasm?.data?.[0]);
    const laughter = trackVal("laughter", out.laughter?.data?.[0]);
    const sad = trackVal("sad", out.sad?.data?.[0]);
    const upset = trackVal("upset", out.upset?.data?.[0]);
    const arousal = trackVal("arousal", out.arousal?.data?.[0]);
    const speechRate = trackVal("speech_rate", out.speech_rate?.data?.[0]);

    const dom = getDominantTone(tone);
    const marginInfo = computeToneMargin(tone);
    const preTempLogits = derivePreTempToneLogits(tone);
    const logOdds = {
      positive: Number(probToLogOdds(tone.positive).toFixed(4)),
      neutral: Number(probToLogOdds(tone.neutral).toFixed(4)),
      sad: Number(probToLogOdds(tone.sad).toFixed(4)),
      frustrated: Number(probToLogOdds(tone.frustrated).toFixed(4)),
      sarcasm: Number(probToLogOdds(sarcasm).toFixed(4)),
      laughter: Number(probToLogOdds(laughter).toFixed(4)),
      sadHead: Number(probToLogOdds(sad).toFixed(4)),
      upset: Number(probToLogOdds(upset).toFixed(4)),
      arousal: Number(probToLogOdds(arousal).toFixed(4)),
    };

    readings.push({
      index: w.index ?? i,
      startSec: Number((w.startSec ?? 0).toFixed(2)),
      endSec: Number((w.endSec ?? durationSec).toFixed(2)),
      centerSec: Number((((w.startSec ?? 0) + (w.endSec ?? durationSec)) / 2).toFixed(2)),
      frames: feat.frames,
      dims: feat.dims,
      featMs,
      inferMs,
      tone,
      dominantTone: dom.label,
      dominantScore: dom.score,
      margin: Number(marginInfo.margin.toFixed(4)),
      entropy: Number(marginInfo.entropy.toFixed(4)),
      preTempLogits,
      logOdds,
      sarcasm,
      laughter,
      sad,
      upset,
      arousal,
      speech_rate: speechRate,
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

  const finalRanges = {};
  for (const [k, [lo, hi]] of Object.entries(rawRanges)) {
    finalRanges[k] = [
      Number.isFinite(lo) ? Number(lo.toFixed(5)) : 0,
      Number.isFinite(hi) ? Number(hi.toFixed(5)) : 0,
    ];
  }

  const totalMs = Math.max(1, Math.round(performance.now() - tAll));
  post({
    type: "result",
    id,
    readings,
    durationSec: Number(durationSec.toFixed(3)),
    windowCount: readings.length,
    featTotalMs,
    inferTotalMs,
    totalMs,
    avgWindowMs: Math.round(totalMs / Math.max(1, readings.length)),
    nanCount,
    totalOutputsChecked,
    rawRanges: finalRanges,
    device,
    dtype: MODEL_DTYPE,
    sizeMB: MODEL_SIZE_MB,
  });
}

async function disposeSession() {
  const prev = session;
  session = null;
  try {
    await prev?.release?.();
  } catch {
    // Ignore ORT release errors on disposed sessions.
  }
  post({ type: "disposed" });
}

self.addEventListener("message", (e) => {
  const msg = e.data || {};
  if (msg.type === "dispose") {
    disposeEpoch += 1;
    loadEpoch += 1;
    opQueue = opQueue.then(() => disposeSession()).catch(() => {});
    return;
  }

  const reqLoadEpoch = loadEpoch;
  const reqDisposeEpoch = disposeEpoch;
  opQueue = opQueue.then(async () => {
    try {
      if (msg.type === "load") {
        await ensureLoaded(reqLoadEpoch, reqDisposeEpoch, { emitReady: true });
      } else if (msg.type === "analyze") {
        await analyzeWindows(msg.id, msg.pcm, msg.opts || {}, reqLoadEpoch, reqDisposeEpoch);
      }
    } catch (err) {
      if (err?.cancelledByEpoch) return;
      post({
        type: "error",
        id: msg.id ?? null,
        message: String(err?.message ?? err),
      });
    }
  });
});

import "../../lib/cos-worker-bridge.mjs";
