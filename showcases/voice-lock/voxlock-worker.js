// Stage 1 Web Worker: VoxLock v2 fp16 target-speaker voice isolation (arbazsiddiqui/voxlock, Apache-2.0)
// Runs strictly off the main thread via raw ONNX Runtime Web 1.21.0 (WASM EP):
//   - onnx/v2/enroll_fp16.onnx (10.89 MB): [1, 48000] 3.0s voiced window -> { enroll_n, k, v }
//   - onnx/v2/chunk_fp16.onnx  (38.95 MB): streaming causal BSRNN chunks + persistent LSTM h/c [6, 32, 256]
//
// Weights are persisted in Cache Storage under their exact Hugging Face URLs so lib/model-cache.js
// validates cache integrity and auto-initializes returning visits with zero redundant downloads.

const ORT_URL = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/ort.wasm.min.mjs";
const ORT_WASM = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/";
const ENROLL_URL = "https://huggingface.co/arbazsiddiqui/voxlock/resolve/main/onnx/v2/enroll_fp16.onnx";
const CHUNK_URL = "https://huggingface.co/arbazsiddiqui/voxlock/resolve/main/onnx/v2/chunk_fp16.onnx";
const CACHE_NAME = "voxlock-v2-onnx-cache";

const SR = 16000;
const HOP = 128;
const NFFT = 512;
const PAD = 256;
const FRAMES_PER_CHUNK = 100;
const NB = 32;
const HID = 256;
const LAYERS = 6;
const GAIN = -0.5; // Scale-invariant loss outputs ~-2x inverted caller; -0.5 restores exact phase + level
const ENROLL_SAMPLES = 3 * SR; // 48,000 exact input length for onnx/v2/enroll_fp16.onnx

let ort = null;
let enrollSess = null;
let chunkSess = null;
let device = "wasm";

const WIN2 = new Float32Array(NFFT);
for (let i = 0; i < NFFT; i++) {
  const h = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / NFFT);
  WIN2[i] = h * h;
}

function post(msg, transfer = []) {
  self.postMessage(msg, transfer);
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
    throw new Error(`VoxLock weight fetch failed (${fileLabel}: HTTP ${resp.status})`);
  }
  const total = Number(resp.headers.get("content-length")) || 0;
  const reader = resp.body.getReader();
  const parts = [];
  let received = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value);
    received += value.length;
    onBytes(received, total, fileLabel);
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
      // Best-effort Cache Storage write (quota/private-mode safe)
    }
  }
  return merged;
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

async function ensureLoaded() {
  if (enrollSess && chunkSess) {
    post({ type: "ready", device, threads: ort?.env?.wasm?.numThreads || 1 });
    return;
  }
  if (!ort) {
    ort = await import(ORT_URL);
    ort.env.wasm.wasmPaths = ORT_WASM;
    ort.env.wasm.numThreads = 1;
  }

  const byteState = {
    "enroll_fp16.onnx": { loaded: 0, total: 10893975 },
    "chunk_fp16.onnx": { loaded: 0, total: 38947947 },
  };
  const reportBytes = (loaded, total, fileLabel) => {
    byteState[fileLabel] = { loaded, total: total || byteState[fileLabel].total };
    const loadedSum =
      byteState["enroll_fp16.onnx"].loaded + byteState["chunk_fp16.onnx"].loaded;
    const totalSum =
      byteState["enroll_fp16.onnx"].total + byteState["chunk_fp16.onnx"].total;
    post({
      type: "progress",
      p: {
        status: "progress",
        file: fileLabel,
        loaded: loadedSum,
        total: totalSum,
        progress: totalSum > 0 ? Math.min(100, (loadedSum / totalSum) * 100) : 0,
      },
    });
  };

  const [enrollBytes, chunkBytes] = await Promise.all([
    fetchCachedWeight(ENROLL_URL, "enroll_fp16.onnx", reportBytes),
    fetchCachedWeight(CHUNK_URL, "chunk_fp16.onnx", reportBytes),
  ]);

  const opt = { executionProviders: ["wasm"], graphOptimizationLevel: "all" };
  enrollSess = await ort.InferenceSession.create(enrollBytes, opt);
  chunkSess = await ort.InferenceSession.create(chunkBytes, opt);
  device = "wasm";
  post({ type: "ready", device, threads: ort.env.wasm.numThreads });
}

async function isolateSpeaker(id, mixPcm, enroll3sPcm) {
  await ensureLoaded();
  if (!(mixPcm instanceof Float32Array) || mixPcm.length === 0) {
    throw new Error("VoxLock received empty mix audio.");
  }
  if (!(enroll3sPcm instanceof Float32Array) || enroll3sPcm.length !== ENROLL_SAMPLES) {
    throw new Error(
      `VoxLock enrollment expects exactly ${ENROLL_SAMPLES} samples (3.0 s @ 16 kHz); got ${enroll3sPcm?.length ?? 0}.`,
    );
  }

  // 1. Extract target speaker voiceprint tensors (enroll_n, k, v)
  const te0 = performance.now();
  const enrollOut = await enrollSess.run({
    enroll: new ort.Tensor("float32", enroll3sPcm, [1, ENROLL_SAMPLES]),
  });
  const enrollMs = Math.round(performance.now() - te0);
  const voice = {
    enroll_n: enrollOut.enroll_n,
    k: enrollOut.k,
    v: enrollOut.v,
  };
  const voiceShapes = {
    enroll_n: Array.from(enrollOut.enroll_n.dims || []),
    k: Array.from(enrollOut.k.dims || []),
    v: Array.from(enrollOut.v.dims || []),
  };

  // 2. Causal BSRNN streaming separation with persistent LSTM h/c states
  const tc0 = performance.now();
  const padded = reflectPad(mixPcm, PAD);
  const totalFrames = 1 + Math.floor((padded.length - NFFT) / HOP);
  const ola = new Float32Array((totalFrames - 1) * HOP + NFFT);
  const env = new Float32Array(ola.length);

  let h = new ort.Tensor("float32", new Float32Array(LAYERS * NB * HID), [LAYERS, NB, HID]);
  let c = new ort.Tensor("float32", new Float32Array(LAYERS * NB * HID), [LAYERS, NB, HID]);
  let chunksRun = 0;

  for (let f0 = 0; f0 < totalFrames; f0 += FRAMES_PER_CHUNK) {
    const k = Math.min(FRAMES_PER_CHUNK, totalFrames - f0);
    const seg = padded.slice(f0 * HOP, (f0 + k - 1) * HOP + NFFT);
    const res = await chunkSess.run({
      wav: new ort.Tensor("float32", seg, [1, seg.length]),
      ...voice,
      h,
      c,
    });
    const fr = res.frames.data;
    for (let j = 0; j < k; j++) {
      const s = (f0 + j) * HOP;
      const base = j * NFFT;
      for (let i = 0; i < NFFT; i++) {
        ola[s + i] += fr[base + i];
        env[s + i] += WIN2[i];
      }
    }
    h = res.h_out;
    c = res.c_out;
    chunksRun++;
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

  const isolated = new Float32Array(mixPcm.length);
  let nans = 0;
  for (let i = 0; i < mixPcm.length; i++) {
    const e = env[i + PAD];
    const v = e > 1e-11 ? (ola[i + PAD] / e) * GAIN : 0;
    if (!Number.isFinite(v)) {
      nans++;
      isolated[i] = 0;
    } else {
      isolated[i] = v < -1 ? -1 : v > 1 ? 1 : v;
    }
  }
  const chunkMs = Math.round(performance.now() - tc0);
  const durationSec = mixPcm.length / SR;

  post(
    {
      type: "result",
      id,
      isolated,
      rate: SR,
      enrollMs,
      chunkMs,
      totalMs: enrollMs + chunkMs,
      chunksRun,
      totalFrames,
      rtf: +(chunkMs / Math.max(1, durationSec * 1000)).toFixed(3),
      nans,
      voiceShapes,
      device,
    },
    [isolated.buffer],
  );
}

async function disposeSessions() {
  const prevEnroll = enrollSess;
  const prevChunk = chunkSess;
  enrollSess = null;
  chunkSess = null;
  try {
    await prevEnroll?.release?.();
  } catch { /* ignore */ }
  try {
    await prevChunk?.release?.();
  } catch { /* ignore */ }
  post({ type: "disposed" });
}

self.addEventListener("message", async (e) => {
  const msg = e.data || {};
  try {
    if (msg.type === "load") {
      await ensureLoaded();
    } else if (msg.type === "isolate") {
      await isolateSpeaker(msg.id, msg.mix, msg.enroll3s);
    } else if (msg.type === "dispose") {
      await disposeSessions();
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
