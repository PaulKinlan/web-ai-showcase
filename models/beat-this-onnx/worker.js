// Beat This! ONNX Beat & Downbeat Tracking Web Worker (musetric/beat-this-onnx, MIT)
// Runs strictly off the main thread via isolated allowlisted onnxruntime-web@1.21.0
// (WebGPU primary when an adapter is present, automatic CPU WASM universal fallback):
//   - mel-filterbank.bin (262,656 B = 0.26 MB, float32 [513, 128] row-major torchaudio MelScale.fb)
//   - beat_this.onnx     (190,649,026 B = 190.65 MB, static 1500-frame rewrite, spect [1, 1500, 128] -> beat, downbeat [1, 1500])
//
// Weights are persisted in Cache Storage under exact Hugging Face URLs so lib/model-cache.js
// validates integrity and auto-initialises returning visits with 0 B redundant download.
// Emits clean per-file initiate/download/progress/done events (never doubled across files).

import {
  aggregateLogitChunks,
  BEAT_THIS_ONNX_BYTES,
  BORDER_SIZE,
  CHUNK_SIZE,
  computeLogMelSpectrogram,
  MEL_FILTERBANK_BYTES,
  MODEL_DTYPE,
  MODEL_SIZE_MB,
  N_MELS,
  postprocessBeatLogits,
  SAMPLE_RATE,
  splitSpectrogramChunks,
  summarizeRawLogits,
} from "./beat-this-core.mjs";

const ORT_WEBGPU_URL = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/ort.webgpu.min.mjs";
const ORT_WASM_URL = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/ort.wasm.min.mjs";
const ORT_WASM_PATHS = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/";

const MEL_URL = "https://huggingface.co/musetric/beat-this-onnx/resolve/main/mel-filterbank.bin";
const MODEL_URL = "https://huggingface.co/musetric/beat-this-onnx/resolve/main/beat_this.onnx";
const CACHE_NAME = "beat-this-onnx-cache";

let ort = null;
let session = null;
let melFilterbank = null;
let activeDevice = "wasm";
let loadedBackendPref = "auto";
let fallbackReason = null;
let lastSessionMs = 0;
let loadingPromise = null;
let loadEpoch = 0;
let disposeEpoch = 0;

// Strict FIFO serialization for all ONNX Runtime Web session operations.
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
  const key = String(p.file || p.status || "");
  const now = performance.now();
  const prev = lastProgressAt.get(key) ?? -Infinity;
  const done = p.total && p.loaded >= p.total;
  if (done || now - prev >= 150) {
    lastProgressAt.set(key, now);
    post({ type: "progress", p });
  }
}

async function fetchCachedWeight(url, fileLabel, defaultTotal, myLoadEpoch, myDisposeEpoch) {
  let cache = null;
  try {
    cache = await caches.open(CACHE_NAME);
  } catch {
    cache = null;
  }

  const hit = cache ? await cache.match(url) : null;
  if (hit) {
    const ab = await hit.arrayBuffer();
    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
      throw makeCancelError("Cached weight read cancelled by dispose");
    }
    if (ab.byteLength > 0) {
      postProgress({
        status: "done",
        file: fileLabel,
        name: fileLabel,
        total: ab.byteLength || defaultTotal,
      });
      return new Uint8Array(ab);
    }
  }

  const resp = await fetch(url);
  if (!resp.ok || !resp.body) {
    throw new Error(`Beat This! weight fetch failed (${fileLabel}: HTTP ${resp.status})`);
  }
  const fileTotal = Number(resp.headers.get("content-length")) || defaultTotal;
  postProgress({
    status: "download",
    file: fileLabel,
    name: fileLabel,
    total: fileTotal,
  });

  const reader = resp.body.getReader();
  let out = fileTotal > 0 ? new Uint8Array(fileTotal) : null;
  const parts = out ? null : [];
  let received = 0;

  for (;;) {
    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
      try {
        await reader.cancel();
      } catch {
        // Ignore stream cancellation error on dispose.
      }
      throw makeCancelError("Weight download cancelled by dispose");
    }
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
      parts.push(value);
    }
    received += value.length;
    postProgress({
      status: "progress",
      file: fileLabel,
      name: fileLabel,
      loaded: received,
      total: Math.max(fileTotal, received),
      progress: fileTotal > 0 ? Math.min(100, (received / fileTotal) * 100) : 0,
    });
  }

  let merged = out ? (received === out.length ? out : out.subarray(0, received)) : null;
  if (!merged) {
    merged = new Uint8Array(received);
    let offset = 0;
    for (const part of parts) {
      merged.set(part, offset);
      offset += part.length;
    }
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
      // Best-effort Cache Storage persistence (quota/private-mode safe).
    }
  }

  postProgress({
    status: "done",
    file: fileLabel,
    name: fileLabel,
    loaded: received,
    total: received || fileTotal,
  });
  return merged;
}

async function detectWebGpuAdapter() {
  if (typeof navigator === "undefined" || !navigator.gpu || typeof navigator.gpu.requestAdapter !== "function") {
    return { available: false, reason: "WebGPU API is unavailable in this browser; running CPU WASM fallback." };
  }
  try {
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) {
      return { available: false, reason: "No hardware WebGPU adapter detected; running CPU WASM fallback." };
    }
    return {
      available: true,
      maxStorageBufferBindingSize: adapter.limits?.maxStorageBufferBindingSize || 0,
    };
  } catch (err) {
    return {
      available: false,
      reason: `WebGPU adapter probe failed (${String(err?.message || err)}); running CPU WASM fallback.`,
    };
  }
}

async function disposeSession() {
  const prev = session;
  session = null;
  melFilterbank = null;
  loadingPromise = null;
  try {
    await prev?.release?.();
  } catch {
    // Session already released.
  }
  post({ type: "disposed" });
}

export async function ensureLoaded({
  preferredBackend = "auto",
  emitReady = true,
  reqDisposeEpoch = disposeEpoch,
} = {}) {
  const pref = preferredBackend === "wasm" || preferredBackend === "webgpu" ? preferredBackend : "auto";
  if (reqDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("Model load cancelled by dispose before start");
  }
  if (session && melFilterbank && loadedBackendPref === pref) {
    if (emitReady) {
      post({
        type: "ready",
        device: activeDevice,
        dtype: MODEL_DTYPE,
        sizeMB: MODEL_SIZE_MB,
        preferredBackend: pref,
        fallbackReason,
        sessionMs: lastSessionMs,
      });
    }
    return { session, melFilterbank };
  }
  if (loadingPromise && loadedBackendPref === pref) {
    const existing = await loadingPromise;
    if (reqDisposeEpoch !== disposeEpoch || !session || !melFilterbank) {
      throw makeCancelError("Model load cancelled by dispose while awaiting in-flight load");
    }
    if (emitReady) {
      post({
        type: "ready",
        device: activeDevice,
        dtype: MODEL_DTYPE,
        sizeMB: MODEL_SIZE_MB,
        preferredBackend: pref,
        fallbackReason,
        sessionMs: lastSessionMs,
      });
    }
    return existing;
  }

  if (session && loadedBackendPref !== pref) {
    const prev = session;
    session = null;
    try {
      await prev?.release?.();
    } catch {
      // Ignore previous session release error when switching EP.
    }
  }

  const myLoadEpoch = ++loadEpoch;
  const myDisposeEpoch = reqDisposeEpoch;
  loadedBackendPref = pref;

  const task = (async () => {
    postProgress({
      status: "initiate",
      file: "mel-filterbank.bin",
      name: "mel-filterbank.bin",
      total: MEL_FILTERBANK_BYTES,
    });
    postProgress({
      status: "initiate",
      file: "beat_this.onnx",
      name: "beat_this.onnx",
      total: BEAT_THIS_ONNX_BYTES,
    });

    const [melBytes, modelBytes] = await Promise.all([
      fetchCachedWeight(MEL_URL, "mel-filterbank.bin", MEL_FILTERBANK_BYTES, myLoadEpoch, myDisposeEpoch),
      fetchCachedWeight(MODEL_URL, "beat_this.onnx", BEAT_THIS_ONNX_BYTES, myLoadEpoch, myDisposeEpoch),
    ]);

    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
      throw makeCancelError("Model load cancelled before ORT session creation");
    }

    const nextMel = new Float32Array(
      melBytes.buffer,
      melBytes.byteOffset,
      Math.floor(melBytes.byteLength / 4),
    ).slice();

    let nextFallback = null;
    let wantWebGpu = pref === "webgpu" || pref === "auto";
    if (wantWebGpu) {
      const gpuProbe = await detectWebGpuAdapter();
      if (!gpuProbe.available) {
        wantWebGpu = false;
        nextFallback = gpuProbe.reason;
      }
    }

    let nextSession = null;
    let nextOrt = null;
    let nextDevice = "wasm";
    const tSess0 = performance.now();

    if (wantWebGpu) {
      try {
        const ortWebGpu = await import(ORT_WEBGPU_URL);
        ortWebGpu.env.wasm.wasmPaths = ORT_WASM_PATHS;
        ortWebGpu.env.wasm.numThreads = 1;
        nextSession = await ortWebGpu.InferenceSession.create(modelBytes, {
          executionProviders: ["webgpu"],
          graphOptimizationLevel: "all",
        });
        nextOrt = ortWebGpu;
        nextDevice = "webgpu";
      } catch (gpuErr) {
        nextFallback = `WebGPU session init failed (${String(gpuErr?.message || gpuErr)}); fell back to CPU WASM.`;
        wantWebGpu = false;
      }
    }

    if (!nextSession) {
      const ortWasm = await import(ORT_WASM_URL);
      ortWasm.env.wasm.wasmPaths = ORT_WASM_PATHS;
      ortWasm.env.wasm.numThreads = 1;
      nextSession = await ortWasm.InferenceSession.create(modelBytes, {
        executionProviders: ["wasm"],
        graphOptimizationLevel: "all",
      });
      nextOrt = ortWasm;
      nextDevice = "wasm";
    }

    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
      try {
        await nextSession?.release?.();
      } catch {
        // Ignore teardown error on cancelled load.
      }
      throw makeCancelError("Model load cancelled by dispose or newer load");
    }

    lastSessionMs = Math.max(1, Math.round(performance.now() - tSess0));
    ort = nextOrt;
    session = nextSession;
    melFilterbank = nextMel;
    activeDevice = nextDevice;
    fallbackReason = nextFallback;
    return { session, melFilterbank };
  })();

  loadingPromise = task;
  try {
    const resolved = await task;
    if (emitReady && myLoadEpoch === loadEpoch && myDisposeEpoch === disposeEpoch) {
      post({
        type: "ready",
        device: activeDevice,
        dtype: MODEL_DTYPE,
        sizeMB: MODEL_SIZE_MB,
        preferredBackend: pref,
        fallbackReason,
        sessionMs: lastSessionMs,
      });
    }
    return resolved;
  } finally {
    if (loadingPromise === task) loadingPromise = null;
  }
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

export async function analyzeAudio({
  id,
  audio,
  preferredBackend = loadedBackendPref,
  peakThreshold = 0.0,
  peakRadius = 3,
  deduplicateWidth = 1,
  reqDisposeEpoch = disposeEpoch,
}) {
  const myDisposeEpoch = reqDisposeEpoch;
  if (myDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("Analyze cancelled by dispose before start");
  }
  if (!session || !melFilterbank || (preferredBackend && preferredBackend !== loadedBackendPref)) {
    await ensureLoaded({
      preferredBackend: preferredBackend || "auto",
      emitReady: false,
      reqDisposeEpoch: myDisposeEpoch,
    });
  }
  const myLoadEpoch = loadEpoch;
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !session || !melFilterbank) {
    throw makeCancelError("Analyze cancelled by dispose or reload");
  }

  const audioPcm = audio instanceof Float32Array ? audio : new Float32Array(audio || []);
  if (audioPcm.length === 0) {
    throw new Error("Beat This! received empty PCM audio.");
  }

  const tMel0 = performance.now();
  const { spect, nFrames } = computeLogMelSpectrogram(audioPcm, melFilterbank);
  const melMs = Math.max(1, Math.round(performance.now() - tMel0));

  const { chunks, starts } = splitSpectrogramChunks(spect, nFrames, CHUNK_SIZE, BORDER_SIZE);
  const chunkOutputs = [];
  const tInf0 = performance.now();

  for (let w = 0; w < chunks.length; w++) {
    if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
      throw makeCancelError("Analyze cancelled mid-window by dispose");
    }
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
    if (typeof out.beat?.dispose === "function") out.beat.dispose();
    if (typeof out.downbeat?.dispose === "function") out.downbeat.dispose();
    if (typeof inputTensor?.dispose === "function") inputTensor.dispose();
  }

  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
    throw makeCancelError("Analyze result discarded after dispose");
  }

  const inferMs = Math.max(1, Math.round(performance.now() - tInf0));
  const { beat, downbeat } = aggregateLogitChunks(chunkOutputs, starts, nFrames, CHUNK_SIZE, BORDER_SIZE);
  const rawStats = summarizeRawLogits(beat, downbeat, nFrames, chunks.length);
  const durationSec = audioPcm.length / SAMPLE_RATE;

  // Sanitize any non-finite logits only after recording exact rawStats.nanCount
  if (rawStats.nanCount > 0) {
    for (let i = 0; i < nFrames; i++) {
      if (!Number.isFinite(beat[i])) beat[i] = -100;
      if (!Number.isFinite(downbeat[i])) downbeat[i] = -100;
    }
  }

  const analysis = postprocessBeatLogits(beat, downbeat, nFrames, {
    durationSec,
    peakThreshold,
    peakRadius,
    deduplicateWidth,
  });
  const displayMel = downsampleLogMelForDisplay(spect, nFrames, 220, 48);

  post(
    {
      type: "result",
      id,
      device: activeDevice,
      dtype: MODEL_DTYPE,
      fallbackReason,
      nFrames,
      durationSec,
      windowCount: chunks.length,
      melMs,
      inferMs,
      sessionMs: lastSessionMs,
      nanCount: rawStats.nanCount,
      rawStats,
      analysis,
      beatLogits: beat,
      downbeatLogits: downbeat,
      displayMelData: displayMel.data,
      displayMelCols: displayMel.cols,
      displayMelBins: displayMel.bins,
    },
    [beat.buffer, downbeat.buffer, displayMel.data.buffer],
  );
}

self.addEventListener("message", (e) => {
  const data = e.data || {};
  const { type, id } = data;
  if (type === "dispose") {
    disposeEpoch += 1;
    loadEpoch += 1;
    enqueueOp(() => disposeSession()).catch((err) => {
      if (err?.cancelledByEpoch) return;
      post({ type: "error", id, message: String(err?.message ?? err) });
    });
    return;
  }

  const reqDisposeEpoch = disposeEpoch;
  enqueueOp(async () => {
    if (type === "load") {
      await ensureLoaded({
        preferredBackend: data.preferredBackend || "auto",
        emitReady: true,
        reqDisposeEpoch,
      });
    } else if (type === "analyze") {
      await analyzeAudio({
        id,
        audio: data.audio,
        preferredBackend: data.preferredBackend || loadedBackendPref,
        peakThreshold: data.peakThreshold ?? 0.0,
        peakRadius: data.peakRadius ?? 3,
        deduplicateWidth: data.deduplicateWidth ?? 1,
        reqDisposeEpoch,
      });
    }
  }).catch((err) => {
    if (err?.cancelledByEpoch) return;
    console.error("[beat-this worker] error", err);
    post({ type: "error", id, message: String(err?.message ?? err) });
  });
});
