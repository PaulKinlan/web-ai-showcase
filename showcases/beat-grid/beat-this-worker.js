// Stage 1 Web Worker: Beat This! (musetric/beat-this-onnx, MIT)
// Runs strictly off the main thread via raw ONNX Runtime Web 1.21.0:
//   - mel-filterbank.bin (0.26 MB, float32 [513, 128] row-major torchaudio MelScale.fb)
//   - beat_this.onnx     (190.65 MB, static 1500-frame rewrite, spect [1, 1500, 128] -> beat, downbeat [1, 1500])
//
// Prefers WebGPU when an adapter is available and falls back automatically to CPU WebAssembly
// (WASM EP, numThreads = 1), surfacing the exact active execution provider and fallback reason.
// Persists exact Hugging Face URLs in Cache Storage so lib/model-cache.js auto-initializes returning visits.

import {
  aggregateLogitChunks,
  BEAT_THIS_ONNX_BYTES,
  BORDER_SIZE,
  CHUNK_SIZE,
  computeLogMelSpectrogram,
  MEL_FILTERBANK_BYTES,
  N_MELS,
  postprocessBeatLogits,
  SAMPLE_RATE,
  splitSpectrogramChunks,
} from "./beat-grid-core.mjs";

const ORT_WEBGPU_URL = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/ort.webgpu.min.mjs";
const ORT_WASM_URL = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/ort.wasm.min.mjs";
const ORT_WASM_PATHS = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/";

const MODEL_URL = "https://huggingface.co/musetric/beat-this-onnx/resolve/main/beat_this.onnx";
const MEL_URL = "https://huggingface.co/musetric/beat-this-onnx/resolve/main/mel-filterbank.bin";
const CACHE_NAME = "beat-this-onnx-cache";

let ort = null;
let session = null;
let melFilterbank = null;
let activeDevice = "wasm";
let loadedBackendPref = "auto";
let fallbackReason = null;
let lastSessionMs = 0;

function post(msg, transfer = []) {
  self.postMessage(msg, transfer);
}

async function fetchCachedWeight(url, fileLabel, expectedBytes, onBytes) {
  let cache = null;
  try {
    cache = await caches.open(CACHE_NAME);
  } catch {
    cache = null;
  }

  const hit = cache ? await cache.match(url) : null;
  if (hit) {
    const ab = await hit.arrayBuffer();
    if (ab.byteLength > 0) {
      onBytes(ab.byteLength, ab.byteLength, fileLabel);
      return new Uint8Array(ab);
    }
  }

  const resp = await fetch(url);
  if (!resp.ok || !resp.body) {
    throw new Error(`Beat This! weight fetch failed (${fileLabel}, HTTP ${resp.status})`);
  }
  const total = Number(resp.headers.get("content-length")) || expectedBytes || 0;
  const reader = resp.body.getReader();

  let out = total > 0 ? new Uint8Array(total) : null;
  const chunks = out ? null : [];
  let received = 0;
  let lastReported = 0;

  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (out) {
      if (received + value.length > out.length) {
        const grown = new Uint8Array(received + value.length);
        grown.set(out.subarray(0, received), 0);
        out = grown;
      }
      out.set(value, received);
    } else {
      chunks.push(value);
    }
    received += value.length;
    if (received - lastReported >= 262144 || (total > 0 && received >= total)) {
      lastReported = received;
      onBytes(received, Math.max(total, received), fileLabel);
    }
  }

  let merged = out ? (received === out.length ? out : out.subarray(0, received)) : null;
  if (!merged) {
    merged = new Uint8Array(received);
    let offset = 0;
    for (const part of chunks) {
      merged.set(part, offset);
      offset += part.length;
    }
  }
  onBytes(received, Math.max(total, received), fileLabel);

  if (cache) {
    try {
      await cache.put(
        url,
        new Response(merged, {
          headers: {
            "content-type": "application/octet-stream",
            "content-length": String(merged.byteLength),
          },
        }),
      );
    } catch {
      // Quota or private-browsing safe: keep running in memory.
    }
  }
  return merged;
}

async function detectWebGpuAdapter() {
  if (typeof navigator === "undefined" || !navigator.gpu || typeof navigator.gpu.requestAdapter !== "function") {
    return { available: false, reason: "WebGPU API is unavailable in this browser." };
  }
  try {
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) {
      return { available: false, reason: "No hardware WebGPU adapter detected." };
    }
    return {
      available: true,
      maxStorageBufferBindingSize: adapter.limits?.maxStorageBufferBindingSize || 0,
    };
  } catch (err) {
    return { available: false, reason: `WebGPU adapter request failed: ${String(err?.message || err)}` };
  }
}

async function releaseSession() {
  const prev = session;
  session = null;
  if (prev && typeof prev.release === "function") {
    try {
      await prev.release();
    } catch {
      // Session already released.
    }
  }
}

async function ensureLoaded(preferredBackend = "auto") {
  const pref = preferredBackend === "wasm" || preferredBackend === "webgpu" ? preferredBackend : "auto";
  if (session && melFilterbank && loadedBackendPref === pref) {
    post({
      type: "ready",
      device: activeDevice,
      preferredBackend: pref,
      fallbackReason,
      sessionMs: lastSessionMs,
    });
    return;
  }

  if (session && loadedBackendPref !== pref) {
    await releaseSession();
  }

  const byteState = {
    "mel-filterbank.bin": { loaded: 0, total: MEL_FILTERBANK_BYTES },
    "beat_this.onnx": { loaded: 0, total: BEAT_THIS_ONNX_BYTES },
  };
  const reportBytes = (loaded, total, fileLabel) => {
    byteState[fileLabel] = { loaded, total: total || byteState[fileLabel].total };
    const loadedSum = byteState["mel-filterbank.bin"].loaded + byteState["beat_this.onnx"].loaded;
    const totalSum = byteState["mel-filterbank.bin"].total + byteState["beat_this.onnx"].total;
    post({
      type: "progress",
      p: {
        status: "progress",
        file: fileLabel,
        loaded: loadedSum,
        total: totalSum,
        progress: totalSum > 0 ? Math.min(99, (loadedSum / totalSum) * 99) : 0,
      },
    });
  };

  const [melBytes, modelBytes] = await Promise.all([
    fetchCachedWeight(MEL_URL, "mel-filterbank.bin", MEL_FILTERBANK_BYTES, reportBytes),
    fetchCachedWeight(MODEL_URL, "beat_this.onnx", BEAT_THIS_ONNX_BYTES, reportBytes),
  ]);

  melFilterbank = new Float32Array(melBytes.buffer, melBytes.byteOffset, Math.floor(melBytes.byteLength / 4)).slice();

  fallbackReason = null;
  let wantWebGpu = pref === "webgpu" || pref === "auto";
  if (wantWebGpu) {
    const gpuProbe = await detectWebGpuAdapter();
    if (!gpuProbe.available) {
      wantWebGpu = false;
      fallbackReason = gpuProbe.reason;
    }
  }

  const tSess0 = performance.now();
  if (wantWebGpu) {
    try {
      const ortWebGpu = await import(ORT_WEBGPU_URL);
      ortWebGpu.env.wasm.wasmPaths = ORT_WASM_PATHS;
      ortWebGpu.env.wasm.numThreads = 1;
      session = await ortWebGpu.InferenceSession.create(modelBytes, {
        executionProviders: ["webgpu"],
        graphOptimizationLevel: "all",
      });
      ort = ortWebGpu;
      activeDevice = "webgpu";
    } catch (gpuErr) {
      fallbackReason = `WebGPU session init failed (${String(gpuErr?.message || gpuErr)}); fell back to CPU WASM.`;
      wantWebGpu = false;
    }
  }

  if (!session) {
    const ortWasm = await import(ORT_WASM_URL);
    ortWasm.env.wasm.wasmPaths = ORT_WASM_PATHS;
    ortWasm.env.wasm.numThreads = 1;
    session = await ortWasm.InferenceSession.create(modelBytes, {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all",
    });
    ort = ortWasm;
    activeDevice = "wasm";
  }

  lastSessionMs = Math.round(performance.now() - tSess0);
  loadedBackendPref = pref;
  post({
    type: "ready",
    device: activeDevice,
    preferredBackend: pref,
    fallbackReason,
    sessionMs: lastSessionMs,
  });
}

function downsampleLogMelForDisplay(spect, nFrames, targetCols = 220, targetBins = 48) {
  const cols = Math.max(16, Math.min(targetCols, nFrames));
  const data = new Float32Array(cols * targetBins);
  let maxVal = 1e-6;
  for (let c = 0; c < cols; c++) {
    const f0 = Math.floor((c / cols) * nFrames);
    const f1 = Math.max(f0 + 1, Math.floor(((c + 1) / cols) * nFrames));
    for (let b = 0; b < targetBins; b++) {
      const m0 = Math.floor((b / targetBins) * N_MELS);
      const m1 = Math.max(m0 + 1, Math.floor(((b + 1) / targetBins) * N_MELS));
      let acc = 0;
      let cnt = 0;
      for (let f = f0; f < f1; f++) {
        const off = f * N_MELS;
        for (let m = m0; m < m1; m++) {
          acc += spect[off + m];
          cnt += 1;
        }
      }
      const avg = cnt > 0 ? acc / cnt : 0;
      data[c * targetBins + b] = avg;
      if (avg > maxVal) maxVal = avg;
    }
  }
  for (let i = 0; i < data.length; i++) data[i] /= maxVal;
  return { data, cols, bins: targetBins };
}

async function analyzeAudio(id, audioPcm, preferredBackend = "auto") {
  await ensureLoaded(preferredBackend);
  if (!(audioPcm instanceof Float32Array) || audioPcm.length === 0) {
    throw new Error("Beat This! received empty PCM audio.");
  }

  const tMel0 = performance.now();
  const { spect, nFrames } = computeLogMelSpectrogram(audioPcm, melFilterbank);
  const melMs = Math.round(performance.now() - tMel0);

  const { chunks, starts } = splitSpectrogramChunks(spect, nFrames, CHUNK_SIZE, BORDER_SIZE);
  const chunkOutputs = [];
  const tInf0 = performance.now();

  for (let w = 0; w < chunks.length; w++) {
    post({
      type: "progress",
      p: {
        status: "analyze",
        progress: Math.round((w / chunks.length) * 100),
        windowIndex: w + 1,
        windowCount: chunks.length,
      },
    });
    const inputTensor = new ort.Tensor("float32", chunks[w], [1, CHUNK_SIZE, N_MELS]);
    const out = await session.run({ spect: inputTensor });
    chunkOutputs.push({
      beat: Float32Array.from(out.beat.data),
      downbeat: Float32Array.from(out.downbeat.data),
    });
    if (typeof out.beat.dispose === "function") out.beat.dispose();
    if (typeof out.downbeat.dispose === "function") out.downbeat.dispose();
    if (typeof inputTensor.dispose === "function") inputTensor.dispose();
  }

  const inferMs = Math.round(performance.now() - tInf0);
  const { beat, downbeat } = aggregateLogitChunks(chunkOutputs, starts, nFrames, CHUNK_SIZE, BORDER_SIZE);

  let nanCount = 0;
  let maxBeatLogit = -Infinity;
  let maxDownbeatLogit = -Infinity;
  for (let i = 0; i < nFrames; i++) {
    const b = beat[i];
    const d = downbeat[i];
    if (!Number.isFinite(b) || !Number.isFinite(d)) {
      nanCount += 1;
      beat[i] = -100;
      downbeat[i] = -100;
    } else {
      if (b > maxBeatLogit) maxBeatLogit = b;
      if (d > maxDownbeatLogit) maxDownbeatLogit = d;
    }
  }

  const durationSec = audioPcm.length / SAMPLE_RATE;
  const postprocessed = postprocessBeatLogits(beat, downbeat, nFrames, { durationSec });
  const displayMel = downsampleLogMelForDisplay(spect, nFrames, 220, 48);

  post(
    {
      type: "result",
      id,
      device: activeDevice,
      fallbackReason,
      nFrames,
      durationSec,
      windowCount: chunks.length,
      melMs,
      inferMs,
      sessionMs: lastSessionMs,
      nanCount,
      maxBeatLogit: Number.isFinite(maxBeatLogit) ? +maxBeatLogit.toFixed(3) : 0,
      maxDownbeatLogit: Number.isFinite(maxDownbeatLogit) ? +maxDownbeatLogit.toFixed(3) : 0,
      analysis: postprocessed,
      beatLogits: beat,
      downbeatLogits: downbeat,
      displayMelData: displayMel.data,
      displayMelCols: displayMel.cols,
      displayMelBins: displayMel.bins,
    },
    [beat.buffer, downbeat.buffer, displayMel.data.buffer],
  );
}

self.addEventListener("message", async (e) => {
  const { type, id, audio, preferredBackend } = e.data || {};
  try {
    if (type === "load") {
      await ensureLoaded(preferredBackend || "auto");
    } else if (type === "analyze") {
      await analyzeAudio(id, audio, preferredBackend || loadedBackendPref);
    } else if (type === "dispose") {
      await releaseSession();
      post({ type: "disposed" });
    }
  } catch (err) {
    console.error("[beat-this worker] error", err);
    post({ type: "error", id, message: String(err?.message ?? err) });
  }
});

import "../../lib/cos-worker-bridge.mjs";
