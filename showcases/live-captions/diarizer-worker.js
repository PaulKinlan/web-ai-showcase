// Stage 1 Web Worker: Nemotron-3-Diarization ONNX (onnx-community/Nemotron-3-Diarization-ONNX, OpenMDW-1.1)
// Runs strictly off the main thread via ONNX Runtime Web 1.31.0-dev.20260914-8d85527a0 (matching the
// repo's verified runtime-integrity.json / sw.js build used by Transformers.js v4) because Nemotron-3
// uses opset 21 + com.microsoft:MatMulNBits + com.microsoft:RotaryEmbedding which ORT 1.21.0 aborts on.
//
// Weights persisted in Cache Storage under their exact Hugging Face URLs so lib/model-cache.js
// validates integrity and auto-initializes returning visits with zero redundant downloads:
//   - onnx/model_q4.onnx      (0.36 MB)
//   - onnx/model_q4.onnx_data (82.77 MB)  -> 83.13 MB total decimal

import {
  countNonFinite,
  extractNemotronMel,
  NEMOTRON_NUM_SPEAKERS,
  NEMOTRON_SUBSAMPLING,
} from "./live-captions-core.mjs";

const ORT_WASM_URL =
  "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.0-dev.20260914-8d85527a0/dist/ort.wasm.min.mjs";
const ORT_WEBGPU_URL =
  "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.0-dev.20260914-8d85527a0/dist/ort.webgpu.min.mjs";
const ORT_DIST =
  "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.0-dev.20260914-8d85527a0/dist/";

const MODEL_BASE =
  "https://huggingface.co/onnx-community/Nemotron-3-Diarization-ONNX/resolve/main/onnx/";
const MODEL_FILE = "model_q4.onnx";
const DATA_FILE = "model_q4.onnx_data";
const MODEL_URL = MODEL_BASE + MODEL_FILE;
const DATA_URL = MODEL_BASE + DATA_FILE;
const CACHE_NAME = "nemotron-3-diarization-onnx-cache";

let ort = null;
let session = null;
let device = "wasm";
let loadingPromise = null;
let opQueue = Promise.resolve();

function enqueueOp(fn) {
  const next = opQueue.then(fn, fn);
  opQueue = next.catch(() => {});
  return next;
}

function post(msg, transfer = []) {
  self.postMessage(msg, transfer);
}

async function probeRealWebGpu() {
  if (typeof navigator === "undefined" || !("gpu" in navigator)) return false;
  try {
    const adapter = await navigator.gpu.requestAdapter();
    return adapter != null;
  } catch {
    return false;
  }
}

async function fetchCachedWeight(url, fileLabel, onBytes) {
  let cache = null;
  try {
    cache = await caches.open(CACHE_NAME);
  } catch {
    cache = null;
  }

  const hit = cache ? await cache.match(url) : null;
  if (hit) {
    const ab = await hit.arrayBuffer();
    onBytes(ab.byteLength, ab.byteLength, fileLabel);
    return new Uint8Array(ab);
  }

  const resp = await fetch(url);
  if (!resp.ok || !resp.body) {
    throw new Error(`Nemotron diarizer fetch failed (${fileLabel}: HTTP ${resp.status})`);
  }
  const total = Number(resp.headers.get("content-length")) || 0;
  const reader = resp.body.getReader();
  const chunks = [];
  let received = 0;
  let lastEmit = 0;

  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    received += value.length;
    const now = performance.now();
    if (now - lastEmit >= 120 || (total > 0 && received >= total)) {
      lastEmit = now;
      onBytes(received, total, fileLabel);
    }
  }

  const merged = new Uint8Array(received);
  let offset = 0;
  for (const c of chunks) {
    merged.set(c, offset);
    offset += c.length;
  }

  if (cache) {
    try {
      await cache.put(
        url,
        new Response(merged.slice(), {
          headers: {
            "content-type": "application/octet-stream",
            "content-length": String(received),
          },
        }),
      );
    } catch {
      // Best-effort Cache Storage write (quota/private-mode safe)
    }
  }

  onBytes(received, total || received, fileLabel);
  return merged;
}

async function ensureLoaded({ preferWebGpu = false } = {}) {
  if (session) {
    post({ type: "ready", device, dtype: "q4", sizeMB: 83.13 });
    return session;
  }
  if (loadingPromise) return loadingPromise;

  loadingPromise = (async () => {
    const wantWebGpu = preferWebGpu && (await probeRealWebGpu());
    const byteState = {
      [MODEL_FILE]: { loaded: 0, total: 359731 },
      [DATA_FILE]: { loaded: 0, total: 82768000 },
    };

    const reportBytes = (loaded, total, fileLabel) => {
      byteState[fileLabel] = {
        loaded,
        total: total || byteState[fileLabel].total,
      };
      const loadedSum = byteState[MODEL_FILE].loaded + byteState[DATA_FILE].loaded;
      const totalSum = byteState[MODEL_FILE].total + byteState[DATA_FILE].total;
      post({
        type: "progress",
        p: {
          status: "progress",
          file: `onnx/${fileLabel}`,
          loaded: loadedSum,
          total: totalSum,
          progress: totalSum > 0 ? Math.min(100, (loadedSum / totalSum) * 100) : 0,
        },
      });
    };

    post({
      type: "progress",
      p: { status: "initiate", file: `onnx/${DATA_FILE}` },
    });

    const [modelBytes, dataBytes] = await Promise.all([
      fetchCachedWeight(MODEL_URL, MODEL_FILE, reportBytes),
      fetchCachedWeight(DATA_URL, DATA_FILE, reportBytes),
    ]);

    let chosenEp = "wasm";
    if (wantWebGpu) {
      try {
        ort = await import(ORT_WEBGPU_URL);
        ort.env.wasm.wasmPaths = ORT_DIST;
        ort.env.wasm.numThreads = 1;
        session = await ort.InferenceSession.create(modelBytes, {
          executionProviders: ["webgpu"],
          externalData: [{ path: DATA_FILE, data: dataBytes }],
          logSeverityLevel: 3,
        });
        chosenEp = "webgpu";
      } catch {
        session = null;
        ort = null;
      }
    }

    if (!session) {
      ort = await import(ORT_WASM_URL);
      ort.env.wasm.wasmPaths = ORT_DIST;
      ort.env.wasm.numThreads = 1;
      session = await ort.InferenceSession.create(modelBytes, {
        executionProviders: ["wasm"],
        externalData: [{ path: DATA_FILE, data: dataBytes }],
        logSeverityLevel: 3,
      });
      chosenEp = "wasm";
    }

    device = chosenEp;
    post({ type: "ready", device, dtype: "q4", sizeMB: 83.13 });
    return session;
  })();

  try {
    return await loadingPromise;
  } finally {
    loadingPromise = null;
  }
}

async function diarizeAudio(id, pcm) {
  await ensureLoaded();
  const audio = pcm instanceof Float32Array ? pcm : new Float32Array(pcm || []);
  if (audio.length === 0) {
    throw new Error("Nemotron diarizer received empty audio.");
  }

  const tMel0 = performance.now();
  const { feats, nFrames, nMels } = extractNemotronMel(audio);
  const melMs = Math.max(1, Math.round(performance.now() - tMel0));
  if (nFrames <= 0) {
    throw new Error("Audio clip is too short to extract 10 ms mel frames.");
  }

  const numChunkFrames = Math.ceil(nFrames / NEMOTRON_SUBSAMPLING);
  const mask = new BigInt64Array(numChunkFrames);
  mask.fill(1n);

  const tInf0 = performance.now();
  const outputs = await session.run({
    input_features: new ort.Tensor("float32", feats, [1, nFrames, nMels]),
    cached_embeds: new ort.Tensor("float32", new Float32Array(0), [1, 0, 512]),
    attention_mask: new ort.Tensor("int64", mask, [1, numChunkFrames]),
  });
  const inferMs = Math.max(1, Math.round(performance.now() - tInf0));

  const logits = outputs.logits;
  const dims = Array.from(logits.dims || []);
  const raw = logits.data;
  const nanCount = countNonFinite(raw);

  const outFrames = dims[1] || nFrames;
  const numSpeakers = dims[2] || NEMOTRON_NUM_SPEAKERS;
  const probs = new Float32Array(outFrames * numSpeakers);

  for (let i = 0; i < probs.length; i++) {
    const v = raw[i];
    probs[i] = Number.isFinite(v) ? 1 / (1 + Math.exp(-v)) : 0;
  }

  const chunkEmbedsShape = Array.from(outputs.chunk_embeds?.dims || []);
  const silenceEmbedsShape = Array.from(outputs.silence_embeds?.dims || []);

  // Release GPU/WASM output tensors cleanly
  for (const key of Object.keys(outputs)) {
    try {
      outputs[key]?.dispose?.();
    } catch {
      // Ignore disposal no-ops on CPU tensors
    }
  }

  post(
    {
      type: "result",
      id,
      probs,
      numFrames: outFrames,
      numSpeakers,
      melFrames: nFrames,
      melMs,
      inferMs,
      totalMs: melMs + inferMs,
      nanCount,
      device,
      dtype: "q4",
      logitsShape: dims,
      chunkEmbedsShape,
      silenceEmbedsShape,
    },
    [probs.buffer],
  );
}

async function disposeSession() {
  const prev = session;
  session = null;
  loadingPromise = null;
  if (prev) {
    try {
      await prev.release?.();
    } catch {
      // Ignore release errors during teardown
    }
  }
}

self.addEventListener("message", (e) => {
  const msg = e.data || {};
  const { type, id } = msg;
  enqueueOp(async () => {
    try {
      if (type === "load") {
        await ensureLoaded({ preferWebGpu: Boolean(msg.preferWebGpu) });
      } else if (type === "diarize") {
        await diarizeAudio(id, msg.audio);
      } else if (type === "dispose") {
        await disposeSession();
      }
    } catch (err) {
      post({
        type: "error",
        id,
        message: String(err?.message || err),
      });
    }
  });
});

import "../../lib/cos-worker-bridge.mjs";
