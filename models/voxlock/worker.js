// VoxLock v2 Target-Speaker Voice Isolation Web Worker (arbazsiddiqui/voxlock, Apache-2.0)
// Runs strictly off the main thread via raw ONNX Runtime Web `onnxruntime-web@1.21.0` (WASM EP):
//   - onnx/v2/enroll_fp16.onnx (10,893,975 B = 10.89 MB): [1, 48000] 3.0 s window -> { enroll_n, k, v }
//   - onnx/v2/chunk_fp16.onnx  (38,947,947 B = 38.95 MB): streaming causal BSRNN chunks + persistent LSTM h/c
//
// Weights are persisted in Cache Storage under their exact Hugging Face URLs so lib/model-cache.js
// validates cache integrity and auto-initializes returning visits with zero redundant downloads.

import {
  CHUNK_SIZE_BYTES,
  ENROLL_SIZE_BYTES,
  MODEL_DTYPE,
  MODEL_SIZE_MB,
  SAMPLE_RATE,
  summarizeVoiceprintTensors,
  VOXLOCK_ENROLL_SAMPLES,
  VOXLOCK_FRAMES_PER_CHUNK,
  VOXLOCK_GAIN,
  VOXLOCK_HID,
  VOXLOCK_HOP,
  VOXLOCK_LAYERS,
  VOXLOCK_NB,
  VOXLOCK_NFFT,
  VOXLOCK_PAD,
} from "./voxlock-core.mjs";

const ORT_URL = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/ort.wasm.min.mjs";
const ORT_WASM = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/";
const ENROLL_URL = "https://huggingface.co/arbazsiddiqui/voxlock/resolve/main/onnx/v2/enroll_fp16.onnx";
const CHUNK_URL = "https://huggingface.co/arbazsiddiqui/voxlock/resolve/main/onnx/v2/chunk_fp16.onnx";
const CACHE_NAME = "voxlock-v2-onnx-cache";

let ort = null;
let enrollSess = null;
let chunkSess = null;
let loadingPromise = null;
let loadEpoch = 0;
let disposeEpoch = 0;
let device = "wasm";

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

const WIN2 = new Float32Array(VOXLOCK_NFFT);
for (let i = 0; i < VOXLOCK_NFFT; i++) {
  const h = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / VOXLOCK_NFFT);
  WIN2[i] = h * h;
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

function reflectPad(x, p) {
  const n = x.length;
  const y = new Float32Array(n + 2 * p);
  y.set(x, p);
  for (let i = 0; i < p; i++) {
    y[p - 1 - i] = x[Math.min(i + 1, n - 1)];
    y[p + n + i] = x[Math.max(0, n - 2 - i)];
  }
  return y;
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
    postProgress({
      status: "done",
      file: fileLabel,
      name: fileLabel,
      total: ab.byteLength || defaultTotal,
    });
    return new Uint8Array(ab);
  }
  const resp = await fetch(url);
  if (!resp.ok || !resp.body) {
    throw new Error(`VoxLock weight fetch failed (${fileLabel}: HTTP ${resp.status})`);
  }
  const fileTotal = Number(resp.headers.get("content-length")) || defaultTotal;
  postProgress({
    status: "download",
    file: fileLabel,
    name: fileLabel,
    total: fileTotal,
  });
  const reader = resp.body.getReader();
  const parts = [];
  let received = 0;
  for (;;) {
    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
      try {
        await reader.cancel();
      } catch {
        // Ignore stream cancellation errors.
      }
      throw makeCancelError("Weight download cancelled by dispose");
    }
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value);
    received += value.length;
    postProgress({
      status: "progress",
      file: fileLabel,
      name: fileLabel,
      loaded: received,
      total: fileTotal,
      progress: fileTotal > 0 ? Math.min(100, (received / fileTotal) * 100) : 0,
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

async function disposeSessions() {
  const prevEnroll = enrollSess;
  const prevChunk = chunkSess;
  enrollSess = null;
  chunkSess = null;
  loadingPromise = null;
  try {
    await prevEnroll?.release?.();
  } catch {
    // Ignore session teardown errors.
  }
  try {
    await prevChunk?.release?.();
  } catch {
    // Ignore session teardown errors.
  }
  post({ type: "disposed" });
}

export async function ensureLoaded({ emitReady = true, reqDisposeEpoch = disposeEpoch } = {}) {
  if (reqDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("Model load cancelled by dispose before start");
  }
  if (enrollSess && chunkSess) {
    if (emitReady) {
      post({
        type: "ready",
        device,
        dtype: MODEL_DTYPE,
        sizeMB: MODEL_SIZE_MB,
        threads: ort?.env?.wasm?.numThreads || 1,
      });
    }
    return { enrollSess, chunkSess };
  }
  if (loadingPromise) {
    const existing = await loadingPromise;
    if (reqDisposeEpoch !== disposeEpoch || !enrollSess || !chunkSess) {
      throw makeCancelError("Model load cancelled by dispose while awaiting in-flight load");
    }
    if (emitReady) {
      post({
        type: "ready",
        device,
        dtype: MODEL_DTYPE,
        sizeMB: MODEL_SIZE_MB,
        threads: ort?.env?.wasm?.numThreads || 1,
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

    postProgress({
      status: "initiate",
      file: "onnx/v2/enroll_fp16.onnx",
      name: "onnx/v2/enroll_fp16.onnx",
      total: ENROLL_SIZE_BYTES,
    });
    postProgress({
      status: "initiate",
      file: "onnx/v2/chunk_fp16.onnx",
      name: "onnx/v2/chunk_fp16.onnx",
      total: CHUNK_SIZE_BYTES,
    });

    const [enrollBytes, chunkBytes] = await Promise.all([
      fetchCachedWeight(ENROLL_URL, "onnx/v2/enroll_fp16.onnx", ENROLL_SIZE_BYTES, myLoadEpoch, myDisposeEpoch),
      fetchCachedWeight(CHUNK_URL, "onnx/v2/chunk_fp16.onnx", CHUNK_SIZE_BYTES, myLoadEpoch, myDisposeEpoch),
    ]);

    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
      throw makeCancelError("Model load cancelled before ORT session creation");
    }

    const opt = { executionProviders: ["wasm"], graphOptimizationLevel: "all" };
    const nextEnroll = await ort.InferenceSession.create(enrollBytes, opt);
    const nextChunk = await ort.InferenceSession.create(chunkBytes, opt);

    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
      try {
        await nextEnroll?.release?.();
      } catch {
        // Ignore teardown error on cancelled load.
      }
      try {
        await nextChunk?.release?.();
      } catch {
        // Ignore teardown error on cancelled load.
      }
      throw makeCancelError("Model load cancelled by dispose or newer load");
    }

    enrollSess = nextEnroll;
    chunkSess = nextChunk;
    device = "wasm";
    return { enrollSess, chunkSess };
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
        threads: ort?.env?.wasm?.numThreads || 1,
      });
    }
    return resolved;
  } finally {
    if (loadingPromise === task) loadingPromise = null;
  }
}

async function enrollVoiceprint({ id, enroll3s, reqDisposeEpoch = disposeEpoch }) {
  const myDisposeEpoch = reqDisposeEpoch;
  if (myDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("Enroll cancelled by dispose before start");
  }
  if (!enrollSess) {
    await ensureLoaded({ emitReady: false, reqDisposeEpoch: myDisposeEpoch });
  }
  const myLoadEpoch = loadEpoch;
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !enrollSess) {
    throw makeCancelError("Enroll cancelled by dispose or reload");
  }
  const pcm = enroll3s instanceof Float32Array ? enroll3s : new Float32Array(enroll3s || []);
  if (pcm.length !== VOXLOCK_ENROLL_SAMPLES) {
    throw new Error(
      `VoxLock enrollment expects exactly ${VOXLOCK_ENROLL_SAMPLES} samples (3.0 s @ 16 kHz); got ${pcm.length}.`,
    );
  }

  const t0 = performance.now();
  const out = await enrollSess.run({
    enroll: new ort.Tensor("float32", pcm, [1, VOXLOCK_ENROLL_SAMPLES]),
  });
  const enrollMs = Math.max(1, Math.round(performance.now() - t0));

  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
    throw makeCancelError("Enroll result discarded after dispose or reload");
  }

  const summary = summarizeVoiceprintTensors({
    enrollN: out.enroll_n,
    k: out.k,
    v: out.v,
  });

  post(
    {
      type: "enroll-result",
      id,
      enrollMs,
      device,
      dtype: MODEL_DTYPE,
      nanCount: summary.nanCount,
      tensorStats: {
        enroll_n: summary.enrollN,
        k: summary.k,
        v: summary.v,
        totalElements: summary.totalElements,
      },
      enVec: summary.enVec,
      kVec: summary.kVec,
      vVec: summary.vVec,
      bandEnergy: summary.bandEnergy,
    },
    [
      summary.enVec.buffer,
      summary.kVec.buffer,
      summary.vVec.buffer,
      summary.bandEnergy.buffer,
    ],
  );
}

export async function isolateSpeaker({ id, mix, enroll3s, reqDisposeEpoch = disposeEpoch }) {
  const myDisposeEpoch = reqDisposeEpoch;
  if (myDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("Isolate cancelled by dispose before start");
  }
  if (!enrollSess || !chunkSess) {
    await ensureLoaded({ emitReady: false, reqDisposeEpoch: myDisposeEpoch });
  }
  const myLoadEpoch = loadEpoch;
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !enrollSess || !chunkSess) {
    throw makeCancelError("Isolate cancelled by dispose or reload");
  }

  const mixPcm = mix instanceof Float32Array ? mix : new Float32Array(mix || []);
  const enrollPcm = enroll3s instanceof Float32Array ? enroll3s : new Float32Array(enroll3s || []);

  if (!mixPcm.length) {
    throw new Error("VoxLock received empty mix audio.");
  }
  if (enrollPcm.length !== VOXLOCK_ENROLL_SAMPLES) {
    throw new Error(
      `VoxLock enrollment expects exactly ${VOXLOCK_ENROLL_SAMPLES} samples (3.0 s @ 16 kHz); got ${enrollPcm.length}.`,
    );
  }

  // 1. Extract target speaker voiceprint tensors (enroll_n, k, v)
  const te0 = performance.now();
  const enrollOut = await enrollSess.run({
    enroll: new ort.Tensor("float32", enrollPcm, [1, VOXLOCK_ENROLL_SAMPLES]),
  });
  const enrollMs = Math.max(1, Math.round(performance.now() - te0));
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
    throw makeCancelError("Isolate cancelled after enrollment");
  }

  const vp = summarizeVoiceprintTensors({
    enrollN: enrollOut.enroll_n,
    k: enrollOut.k,
    v: enrollOut.v,
  });
  const voice = {
    enroll_n: enrollOut.enroll_n,
    k: enrollOut.k,
    v: enrollOut.v,
  };

  // 2. Causal streaming BSRNN extraction with persistent LSTM h/c states [6, 32, 256]
  const tc0 = performance.now();
  const padded = reflectPad(mixPcm, VOXLOCK_PAD);
  const totalFrames = 1 + Math.floor((padded.length - VOXLOCK_NFFT) / VOXLOCK_HOP);
  const ola = new Float32Array((totalFrames - 1) * VOXLOCK_HOP + VOXLOCK_NFFT);
  const env = new Float32Array(ola.length);

  let h = new ort.Tensor(
    "float32",
    new Float32Array(VOXLOCK_LAYERS * VOXLOCK_NB * VOXLOCK_HID),
    [VOXLOCK_LAYERS, VOXLOCK_NB, VOXLOCK_HID],
  );
  let c = new ort.Tensor(
    "float32",
    new Float32Array(VOXLOCK_LAYERS * VOXLOCK_NB * VOXLOCK_HID),
    [VOXLOCK_LAYERS, VOXLOCK_NB, VOXLOCK_HID],
  );
  let chunksRun = 0;

  for (let f0 = 0; f0 < totalFrames; f0 += VOXLOCK_FRAMES_PER_CHUNK) {
    if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
      throw makeCancelError("Isolate cancelled mid-stream by dispose");
    }
    const k = Math.min(VOXLOCK_FRAMES_PER_CHUNK, totalFrames - f0);
    const seg = padded.slice(f0 * VOXLOCK_HOP, (f0 + k - 1) * VOXLOCK_HOP + VOXLOCK_NFFT);
    const res = await chunkSess.run({
      wav: new ort.Tensor("float32", seg, [1, seg.length]),
      ...voice,
      h,
      c,
    });
    const fr = res.frames.data;
    for (let j = 0; j < k; j++) {
      const s = (f0 + j) * VOXLOCK_HOP;
      const base = j * VOXLOCK_NFFT;
      for (let i = 0; i < VOXLOCK_NFFT; i++) {
        ola[s + i] += fr[base + i];
        env[s + i] += WIN2[i];
      }
    }
    h = res.h_out;
    c = res.c_out;
    chunksRun += 1;
    post({
      type: "progress",
      p: {
        status: "isolate",
        progress: Math.round((Math.min(totalFrames, f0 + k) / Math.max(1, totalFrames)) * 100),
        doneFrames: Math.min(totalFrames, f0 + k),
        totalFrames,
      },
    });
  }

  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
    throw makeCancelError("Isolate result discarded after dispose");
  }

  const isolated = new Float32Array(mixPcm.length);
  let sampleNans = 0;
  for (let i = 0; i < mixPcm.length; i++) {
    const e = env[i + VOXLOCK_PAD];
    const v = e > 1e-11 ? (ola[i + VOXLOCK_PAD] / e) * VOXLOCK_GAIN : 0;
    if (!Number.isFinite(v)) {
      sampleNans += 1;
      isolated[i] = 0;
    } else {
      isolated[i] = v < -1 ? -1 : v > 1 ? 1 : v;
    }
  }
  const chunkMs = Math.max(1, Math.round(performance.now() - tc0));
  const durationSec = mixPcm.length / SAMPLE_RATE;
  const nanCount = vp.nanCount + sampleNans;

  post(
    {
      type: "result",
      id,
      isolated,
      rate: SAMPLE_RATE,
      enrollMs,
      chunkMs,
      totalMs: enrollMs + chunkMs,
      chunksRun,
      totalFrames,
      rtf: +(chunkMs / Math.max(1, durationSec * 1000)).toFixed(3),
      nanCount,
      tensorStats: {
        enroll_n: vp.enrollN,
        k: vp.k,
        v: vp.v,
        totalElements: vp.totalElements,
      },
      bandEnergy: vp.bandEnergy,
      enVec: vp.enVec,
      vVec: vp.vVec,
      device,
      dtype: MODEL_DTYPE,
    },
    [isolated.buffer, vp.bandEnergy.buffer, vp.enVec.buffer, vp.vVec.buffer],
  );
}

self.addEventListener("message", async (e) => {
  const data = e.data || {};
  const { type, id } = data;
  try {
    if (type === "dispose") {
      disposeEpoch += 1;
      loadEpoch += 1;
      await enqueueOp(async () => {
        await disposeSessions();
      });
      return;
    }

    if (type === "load") {
      const reqDisposeEpoch = disposeEpoch;
      await enqueueOp(() => ensureLoaded({ emitReady: true, reqDisposeEpoch }));
    } else if (type === "enroll") {
      const reqDisposeEpoch = disposeEpoch;
      await enqueueOp(() => enrollVoiceprint({ id, enroll3s: data.enroll3s, reqDisposeEpoch }));
    } else if (type === "isolate") {
      const reqDisposeEpoch = disposeEpoch;
      await enqueueOp(() =>
        isolateSpeaker({ id, mix: data.mix, enroll3s: data.enroll3s, reqDisposeEpoch })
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
