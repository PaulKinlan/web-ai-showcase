// Dedicated Module Web Worker for Pipecat Backchannel Detector
// (pipecat-ai/backchannel-detector, backchannel-fp32.onnx, 3.87 MB, BSD-2-Clause).
//
// Runs strictly off the main thread via allowlisted onnxruntime-web 1.21.0 (CPU WASM EP).
// Precision rationale: backchannel-int8.onnx (2.33 MB) emits ConvInteger(10) node '/Conv_quant'
// which onnxruntime-web 1.21.0 WASM EP does not implement. backchannel-fp32.onnx (3.87 MB)
// loads cleanly and streams 40 ms chunks (640 samples @ 16 kHz) at ~0.5 ms/chunk (~80x real time).
//
// Cache Storage persistence: stores backchannel-fp32.onnx under its real HF resolve URL inside
// Cache Storage so lib/model-cache.js detects it and createModelLoader auto-initialises on
// return visits without a Download click.

import {
  buildBotStateTensorData,
  CHUNK_SAMPLES,
  FRAMES_PER_CHUNK,
  MODEL_DTYPE,
  MODEL_SIZE_BYTES,
  MODEL_SIZE_MB,
  SAMPLE_RATE,
  STATE_SHAPES,
} from "./bc-core.mjs";

const ORT_URL = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/ort.wasm.min.mjs";
const ORT_WASM = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/";
const MODEL_URL =
  "https://huggingface.co/pipecat-ai/backchannel-detector/resolve/main/backchannel-fp32.onnx";
const MODEL_FILE = "backchannel-fp32.onnx";
const CACHE_NAME = "pipecat-backchannel-onnx-cache";

let ort = null;
let session = null;
let device = "wasm (onnxruntime-web)";
let opQueue = Promise.resolve();
let loadEpoch = 0;
let disposeEpoch = 0;

function post(msg) {
  self.postMessage(msg);
}

function makeEpochCancelledError() {
  const err = new Error("Operation cancelled by worker disposal");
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
    post({
      type: "progress",
      p: {
        status: "initiate",
        file: MODEL_FILE,
        name: MODEL_FILE,
        total: ab.byteLength,
      },
    });
    post({
      type: "progress",
      p: {
        status: "done",
        file: MODEL_FILE,
        name: MODEL_FILE,
        loaded: ab.byteLength,
        total: ab.byteLength,
        progress: 100,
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
  post({
    type: "progress",
    p: {
      status: "download",
      file: MODEL_FILE,
      name: MODEL_FILE,
    },
  });

  const resp = await fetch(MODEL_URL);
  checkEpoch(reqLoadEpoch, reqDisposeEpoch);
  if (!resp.ok || !resp.body) {
    throw new Error(`Backchannel model fetch failed (HTTP ${resp.status})`);
  }
  const total = Number(resp.headers.get("content-length")) || MODEL_SIZE_BYTES;
  const reader = resp.body.getReader();
  const parts = [];
  let received = 0;
  let lastEmit = 0;

  for (;;) {
    const { done, value } = await reader.read();
    checkEpoch(reqLoadEpoch, reqDisposeEpoch);
    if (done) break;
    parts.push(value);
    received += value.length;
    const now = performance.now();
    if (now - lastEmit >= 80 || received >= total) {
      lastEmit = now;
      post({
        type: "progress",
        p: {
          status: "progress",
          file: MODEL_FILE,
          name: MODEL_FILE,
          loaded: received,
          total,
          progress: total > 0 ? Math.min(100, (received / total) * 100) : 0,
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
      // Best-effort Cache Storage persistence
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

async function ensureLoaded(reqLoadEpoch, reqDisposeEpoch) {
  checkEpoch(reqLoadEpoch, reqDisposeEpoch);
  if (session) {
    post({
      type: "ready",
      device,
      dtype: MODEL_DTYPE,
      sizeMB: MODEL_SIZE_MB,
    });
    return;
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
    throw makeEpochCancelledError();
  }
  session = created;
  device = "wasm (onnxruntime-web)";
  post({
    type: "ready",
    device,
    dtype: MODEL_DTYPE,
    sizeMB: MODEL_SIZE_MB,
  });
}

function createZeroStates() {
  const states = {};
  for (const [name, dims] of Object.entries(STATE_SHAPES)) {
    const size = dims.reduce((a, b) => a * b, 1);
    states[name] = new ort.Tensor("float32", new Float32Array(size), dims);
  }
  return states;
}

/**
 * Stream a 16 kHz mono Float32Array through backchannel-fp32.onnx in 40 ms (640-sample) chunks,
 * carrying all 7 causal state tensors forward and auditing every raw output value for NaN/Inf.
 */
async function analyzeStream(id, pcm, opts, reqLoadEpoch, reqDisposeEpoch) {
  await ensureLoaded(reqLoadEpoch, reqDisposeEpoch);
  if (!(pcm instanceof Float32Array) || pcm.length === 0) {
    throw new Error("Backchannel detector received empty audio.");
  }

  const agentSpeaking = opts?.agentSpeaking !== false;
  const fillerPlaying = Boolean(opts?.fillerPlaying);
  const botOnsetOffsetSec = Number.isFinite(opts?.botOnsetOffsetSec) ? opts.botOnsetOffsetSec : 0.8;

  const t0 = performance.now();
  const states = createZeroStates();
  const totalChunks = Math.max(1, Math.ceil(pcm.length / CHUNK_SAMPLES));
  const frames = [];
  let nanCount = 0;
  let totalOutputsChecked = 0;
  let rawIntentMin = Infinity;
  let rawIntentMax = -Infinity;
  let rawVadMin = Infinity;
  let rawVadMax = -Infinity;
  let rawVapMin = Infinity;
  let rawVapMax = -Infinity;

  for (let c = 0; c < totalChunks; c++) {
    checkEpoch(reqLoadEpoch, reqDisposeEpoch);
    const chunk = new Float32Array(CHUNK_SAMPLES);
    const off = c * CHUNK_SAMPLES;
    const avail = Math.min(CHUNK_SAMPLES, pcm.length - off);
    if (avail > 0) chunk.set(pcm.subarray(off, off + avail));

    const botData = buildBotStateTensorData(c, {
      agentSpeaking,
      fillerPlaying,
      botOnsetOffsetSec,
    });

    const out = await session.run({
      chunk: new ort.Tensor("float32", chunk, [1, CHUNK_SAMPLES]),
      bot_state: new ort.Tensor("float32", botData, [1, FRAMES_PER_CHUNK, 8]),
      ...states,
    });
    checkEpoch(reqLoadEpoch, reqDisposeEpoch);

    for (const name of Object.keys(STATE_SHAPES)) {
      states[name] = out[`${name}_out`];
    }

    const intent = out.intent.data; // [1, 2, 5]
    const vad = out.vad.data; // [1, 2]
    const vap = out.vap.data; // [1, 2, 8]

    for (let sub = 0; sub < FRAMES_PER_CHUNK; sub++) {
      const iBase = sub * 5;
      const vBase = sub * 8;

      const intentSlice = new Array(5);
      for (let k = 0; k < 5; k++) {
        const val = intent[iBase + k];
        totalOutputsChecked++;
        if (!Number.isFinite(val)) {
          nanCount++;
          intentSlice[k] = k === 4 ? 1 : 0;
        } else {
          if (val < rawIntentMin) rawIntentMin = val;
          if (val > rawIntentMax) rawIntentMax = val;
          intentSlice[k] = val;
        }
      }

      const vadRaw = vad[sub];
      totalOutputsChecked++;
      let vadVal = 0;
      if (!Number.isFinite(vadRaw)) {
        nanCount++;
      } else {
        if (vadRaw < rawVadMin) rawVadMin = vadRaw;
        if (vadRaw > rawVadMax) rawVadMax = vadRaw;
        vadVal = vadRaw;
      }

      const vapSlice = new Array(8);
      for (let v = 0; v < 8; v++) {
        const vv = vap[vBase + v];
        totalOutputsChecked++;
        if (!Number.isFinite(vv)) {
          nanCount++;
          vapSlice[v] = 0;
        } else {
          if (vv < rawVapMin) rawVapMin = vv;
          if (vv > rawVapMax) rawVapMax = vv;
          vapSlice[v] = +vv.toFixed(4);
        }
      }

      const [continuer, assessment, negative, floorTake, nonSpeech] = intentSlice;
      const pBackchannel = continuer + assessment;
      const pFloor = negative + floorTake;

      frames.push({
        t: +(c * 0.04 + sub * 0.02).toFixed(3),
        continuer: +continuer.toFixed(4),
        assessment: +assessment.toFixed(4),
        negative: +negative.toFixed(4),
        floorTake: +floorTake.toFixed(4),
        nonSpeech: +nonSpeech.toFixed(4),
        pBackchannel: +pBackchannel.toFixed(4),
        pFloor: +pFloor.toFixed(4),
        vad: +vadVal.toFixed(4),
        vap: vapSlice,
      });
    }
  }

  const totalMs = Math.max(1, Math.round(performance.now() - t0));
  const durationSec = pcm.length / SAMPLE_RATE;
  const rtf = durationSec > 0 ? +(totalMs / 1000 / durationSec).toFixed(4) : 0;

  post({
    type: "result",
    id,
    frames,
    chunks: totalChunks,
    durationSec: +durationSec.toFixed(3),
    avgChunkMs: +(totalMs / totalChunks).toFixed(2),
    totalMs,
    rtf,
    nanCount,
    totalOutputsChecked,
    rawRanges: {
      intent: [
        Number.isFinite(rawIntentMin) ? +rawIntentMin.toFixed(5) : 0,
        Number.isFinite(rawIntentMax) ? +rawIntentMax.toFixed(5) : 0,
      ],
      vad: [
        Number.isFinite(rawVadMin) ? +rawVadMin.toFixed(5) : 0,
        Number.isFinite(rawVadMax) ? +rawVadMax.toFixed(5) : 0,
      ],
      vap: [
        Number.isFinite(rawVapMin) ? +rawVapMin.toFixed(5) : 0,
        Number.isFinite(rawVapMax) ? +rawVapMax.toFixed(5) : 0,
      ],
    },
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
    // Ignore release errors on disposed sessions.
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
        await ensureLoaded(reqLoadEpoch, reqDisposeEpoch);
      } else if (msg.type === "analyze") {
        await analyzeStream(msg.id, msg.pcm, msg.opts || {}, reqLoadEpoch, reqDisposeEpoch);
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
