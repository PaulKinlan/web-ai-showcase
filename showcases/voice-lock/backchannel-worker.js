// Stage 2 Web Worker: Pipecat Backchannel & Floor-Interruption Detector
// (pipecat-ai/backchannel-detector, backchannel-fp32.onnx 3.87 MB, BSD-2-Clause)
// Runs strictly off the main thread via raw ONNX Runtime Web 1.21.0 (WASM EP).
//
// Note on precision: backchannel-int8.onnx (2.33 MB) emits ConvInteger(10) node '/Conv_quant' which
// onnxruntime-web 1.21.0 WASM EP does not implement. backchannel-fp32.onnx (3.87 MB) loads cleanly
// in ~14 ms and streams 40 ms chunks (640 samples @ 16 kHz) at ~0.5 ms/chunk (~80x real-time).

const ORT_URL = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/ort.wasm.min.mjs";
const ORT_WASM = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/";
const MODEL_URL = "https://huggingface.co/pipecat-ai/backchannel-detector/resolve/main/backchannel-fp32.onnx";
const CACHE_NAME = "backchannel-onnx-cache";

const CHUNK_SAMPLES = 640; // 40 ms @ 16 kHz -> 2 x 20 ms output frames
const STATE_SHAPES = Object.freeze({
  audio_cache: [1, 240],
  stem_cache: [1, 80, 4],
  block0_cache: [1, 128, 4],
  block1_cache: [1, 128, 8],
  block2_cache: [1, 128, 16],
  block3_cache: [1, 128, 32],
  gru_state: [2, 1, 192],
});

let ort = null;
let session = null;
let device = "wasm";

function post(msg) {
  self.postMessage(msg);
}

async function fetchModelBytes() {
  let cache = null;
  try {
    cache = await caches.open(CACHE_NAME);
  } catch {
    cache = null;
  }
  const hit = cache ? await cache.match(MODEL_URL) : null;
  if (hit) {
    const ab = await hit.arrayBuffer();
    post({
      type: "progress",
      p: {
        status: "progress",
        file: "backchannel-fp32.onnx",
        loaded: ab.byteLength,
        total: ab.byteLength,
        progress: 100,
      },
    });
    return new Uint8Array(ab);
  }
  const resp = await fetch(MODEL_URL);
  if (!resp.ok || !resp.body) {
    throw new Error(`Backchannel model fetch failed (HTTP ${resp.status})`);
  }
  const total = Number(resp.headers.get("content-length")) || 3869783;
  const reader = resp.body.getReader();
  const parts = [];
  let received = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value);
    received += value.length;
    post({
      type: "progress",
      p: {
        status: "progress",
        file: "backchannel-fp32.onnx",
        loaded: received,
        total,
        progress: total > 0 ? Math.min(100, (received / total) * 100) : 0,
      },
    });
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
  return merged;
}

async function ensureLoaded() {
  if (session) {
    post({ type: "ready", device });
    return;
  }
  if (!ort) {
    ort = await import(ORT_URL);
    ort.env.wasm.wasmPaths = ORT_WASM;
    ort.env.wasm.numThreads = 1;
  }
  const bytes = await fetchModelBytes();
  session = await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"] });
  device = "wasm";
  post({ type: "ready", device });
}

function createZeroStates() {
  const states = {};
  for (const [name, dims] of Object.entries(STATE_SHAPES)) {
    const size = dims.reduce((a, b) => a * b, 1);
    states[name] = new ort.Tensor("float32", new Float32Array(size), dims);
  }
  return states;
}

async function analyzeStream(id, pcm, { agentSpeaking = true } = {}) {
  await ensureLoaded();
  if (!(pcm instanceof Float32Array) || pcm.length === 0) {
    throw new Error("Backchannel detector received empty audio.");
  }

  const t0 = performance.now();
  const states = createZeroStates();
  const totalChunks = Math.max(1, Math.ceil(pcm.length / CHUNK_SAMPLES));
  const frames = [];
  let nans = 0;
  const botData = new Float32Array(16);

  for (let c = 0; c < totalChunks; c++) {
    const chunk = new Float32Array(CHUNK_SAMPLES);
    const off = c * CHUNK_SAMPLES;
    const avail = Math.min(CHUNK_SAMPLES, pcm.length - off);
    if (avail > 0) chunk.set(pcm.subarray(off, off + avail));

    // Construct [1, 2, 8] bot_state per model card:
    // [bot_speaking, s_since_onset/5, s_since_pause/5, s_since_stop/5, filler_playing, 0, 0, 0]
    for (let sub = 0; sub < 2; sub++) {
      const tSec = c * 0.04 + sub * 0.02;
      const base = sub * 8;
      botData.fill(0, base, base + 8);
      if (agentSpeaking) {
        const norm = Math.min(5.0, tSec) / 5.0;
        botData[base + 0] = 1;
        botData[base + 1] = norm;
        botData[base + 2] = norm;
        botData[base + 3] = 0;
      } else {
        const norm = Math.min(5.0, tSec) / 5.0;
        botData[base + 0] = 0;
        botData[base + 3] = norm;
      }
    }

    const out = await session.run({
      chunk: new ort.Tensor("float32", chunk, [1, CHUNK_SAMPLES]),
      bot_state: new ort.Tensor("float32", botData, [1, 2, 8]),
      ...states,
    });

    for (const name of Object.keys(STATE_SHAPES)) {
      states[name] = out[name + "_out"];
    }

    const intent = out.intent.data; // [1, 2, 5] already softmaxed
    const vad = out.vad.data; // [1, 2]
    const vap = out.vap.data; // [1, 2, 8]

    for (let sub = 0; sub < 2; sub++) {
      const iBase = sub * 5;
      const vBase = sub * 8;
      const continuer = intent[iBase + 0];
      const assessment = intent[iBase + 1];
      const negative = intent[iBase + 2];
      const floorTake = intent[iBase + 3];
      const nonSpeech = intent[iBase + 4];
      const vadVal = vad[sub];
      const vapUserNext = vap[vBase + 0];
      const vapBotNext = vap[vBase + 4];

      if (
        !Number.isFinite(continuer) ||
        !Number.isFinite(assessment) ||
        !Number.isFinite(negative) ||
        !Number.isFinite(floorTake) ||
        !Number.isFinite(nonSpeech) ||
        !Number.isFinite(vadVal)
      ) {
        nans++;
      }

      frames.push({
        t: +(c * 0.04 + sub * 0.02).toFixed(3),
        continuer: Number.isFinite(continuer) ? +continuer.toFixed(4) : 0,
        assessment: Number.isFinite(assessment) ? +assessment.toFixed(4) : 0,
        negative: Number.isFinite(negative) ? +negative.toFixed(4) : 0,
        floorTake: Number.isFinite(floorTake) ? +floorTake.toFixed(4) : 0,
        nonSpeech: Number.isFinite(nonSpeech) ? +nonSpeech.toFixed(4) : 1,
        pBackchannel: Number.isFinite(continuer + assessment)
          ? +(continuer + assessment).toFixed(4)
          : 0,
        pFloor: Number.isFinite(negative + floorTake) ? +(negative + floorTake).toFixed(4) : 0,
        vad: Number.isFinite(vadVal) ? +vadVal.toFixed(4) : 0,
        vapUserNext: Number.isFinite(vapUserNext) ? +vapUserNext.toFixed(4) : 0,
        vapBotNext: Number.isFinite(vapBotNext) ? +vapBotNext.toFixed(4) : 0,
      });
    }

    if ((c & 15) === 0 || c + 1 === totalChunks) {
      post({
        type: "progress",
        p: {
          status: "analyze",
          progress: Math.round(((c + 1) / totalChunks) * 100),
        },
      });
    }
  }

  const totalMs = Math.round(performance.now() - t0);
  post({
    type: "result",
    id,
    frames,
    chunks: totalChunks,
    avgChunkMs: +(totalMs / totalChunks).toFixed(2),
    totalMs,
    nans,
    device,
  });
}

async function disposeSession() {
  const prev = session;
  session = null;
  try {
    await prev?.release?.();
  } catch { /* ignore */ }
  post({ type: "disposed" });
}

self.addEventListener("message", async (e) => {
  const msg = e.data || {};
  try {
    if (msg.type === "load") {
      await ensureLoaded();
    } else if (msg.type === "analyze") {
      await analyzeStream(msg.id, msg.pcm, { agentSpeaking: msg.agentSpeaking !== false });
    } else if (msg.type === "dispose") {
      await disposeSession();
    }
  } catch (err) {
    post({
      type: "error",
      id: msg.id,
      message: String(err?.message ?? err),
    });
  }
});

import "../../lib/cos-worker-bridge.mjs";
