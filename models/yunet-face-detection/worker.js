// OpenCV YuNet 230 KB 5-landmark face detector Web Worker — runs BGR 0..255 preprocessing,
// ONNX Runtime Web CPU WASM inference, and multi-stride anchor-free decoding + greedy IoU NMS
// strictly off the main thread.
//
// Upstream & ONNX repo: opencv/face_detection_yunet (MIT License — Copyright (c) 2020 Shiqi Yu)
// File:                 face_detection_yunet_2023mar.onnx (232,589 B = 0.23 MB fp32)
// Runtime:              onnxruntime-web@1.21.0 CPU WASM (~35 ms at 640x640 -> ~28 fps on CPU!)
// Critical gotcha:      Input tensor "input" [1, 3, padH, padW] is BGR in 0..255 unnormalized float32!

import {
  decodeYuNetHeads,
  DEFAULT_MAX_DETECTIONS,
  DEFAULT_NMS_THRESHOLD,
  DEFAULT_SCORE_THRESHOLD,
  DEFAULT_TOP_K,
  MODEL_FILE,
  MODEL_SIZE_MB,
  rgbaToBgrFloat32CHW,
} from "./yunet-core.mjs";

const ORT_URL = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/ort.wasm.min.mjs";
const ORT_WASM = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/";
const MODEL_ID = "opencv/face_detection_yunet";
const MODEL_URL = `https://huggingface.co/${MODEL_ID}/resolve/main/${MODEL_FILE}`;
const CACHE_NAME = "yunet-face-detection-onnx-cache";

let ort = null;
let session = null;
let loadPromise = null;

// Separate loadEpoch and disposeEpoch counters prevent stale loads/runs after Release from memory
// from leaking orphan ORT sessions or posting spurious errors (cancelledByEpoch suppression).
let loadEpoch = 0;
let disposeEpoch = 0;

// Strictly FIFO serialization queue for all ONNX Runtime WASM session operations.
let opQueue = Promise.resolve();

function post(msg, transfer = []) {
  self.postMessage(msg, transfer);
}

function makeCancelledError() {
  const err = new Error("Operation cancelled by dispose/reload epoch");
  err.cancelledByEpoch = true;
  return err;
}

function assertEpoch(myLoadEpoch, myDisposeEpoch) {
  if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
    throw makeCancelledError();
  }
}

function enqueueOp(fn) {
  const next = opQueue.then(fn, fn);
  opQueue = next.catch(() => {});
  return next;
}

async function importWithRetry(url, attempts = 3) {
  let lastErr = null;
  for (let i = 0; i < attempts; i++) {
    try {
      return await import(url);
    } catch (err) {
      lastErr = err;
      if (i < attempts - 1) {
        await new Promise((r) => setTimeout(r, 700 * (i + 1)));
      }
    }
  }
  throw lastErr;
}

/**
 * Fetch and cache face_detection_yunet_2023mar.onnx under its exact Hugging Face URL in Cache Storage
 * so lib/model-cache.js auto-initialises on repeat visits and Clear cached model works cleanly.
 */
async function fetchCachedOnnx(myLoadEpoch, myDisposeEpoch) {
  post({ type: "progress", p: { status: "initiate", name: MODEL_ID, file: MODEL_FILE } });

  let cache = null;
  try {
    if ("caches" in self) {
      cache = await caches.open(CACHE_NAME);
      const hit = await cache.match(MODEL_URL);
      if (hit) {
        const ab = await hit.arrayBuffer();
        assertEpoch(myLoadEpoch, myDisposeEpoch);
        post({
          type: "progress",
          p: {
            status: "progress",
            name: MODEL_ID,
            file: MODEL_FILE,
            loaded: ab.byteLength,
            total: ab.byteLength,
            progress: 100,
          },
        });
        post({
          type: "progress",
          p: { status: "done", name: MODEL_ID, file: MODEL_FILE, loaded: ab.byteLength, total: ab.byteLength },
        });
        return new Uint8Array(ab);
      }
    }
  } catch (err) {
    if (err?.cancelledByEpoch) throw err;
    cache = null;
  }

  let lastErr = null;
  for (let attempt = 0; attempt < 3; attempt++) {
    assertEpoch(myLoadEpoch, myDisposeEpoch);
    try {
      const net = await fetch(MODEL_URL);
      if (!net.ok || !net.body) {
        throw new Error(`HTTP ${net.status} downloading ${MODEL_FILE}`);
      }
      const total = Number(net.headers.get("content-length")) || 0;
      const reader = net.body.getReader();
      const chunks = [];
      let received = 0;
      let lastReport = 0;

      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
          try {
            await reader.cancel();
          } catch { /* ignore */ }
          throw makeCancelledError();
        }
        chunks.push(value);
        received += value.length;
        const now = performance.now();
        if (now - lastReport >= 60 || (total > 0 && received >= total)) {
          lastReport = now;
          const denom = total || received;
          post({
            type: "progress",
            p: {
              status: "progress",
              name: MODEL_ID,
              file: MODEL_FILE,
              loaded: received,
              total: denom,
              progress: denom > 0 ? (received / denom) * 100 : 0,
            },
          });
        }
      }

      if (total > 0 && received < total) {
        throw new Error(`Truncated download for ${MODEL_FILE} (${received}/${total} bytes)`);
      }

      const buf = new Uint8Array(received);
      let off = 0;
      for (const c of chunks) {
        buf.set(c, off);
        off += c.length;
      }

      if (cache) {
        try {
          await cache.put(
            MODEL_URL,
            new Response(buf, {
              headers: {
                "content-length": String(received),
                "content-type": "application/octet-stream",
              },
            }),
          );
        } catch {
          // Storage quota exceeded or opaque cache failure; inference still proceeds cleanly.
        }
      }

      assertEpoch(myLoadEpoch, myDisposeEpoch);
      post({
        type: "progress",
        p: {
          status: "progress",
          name: MODEL_ID,
          file: MODEL_FILE,
          loaded: received,
          total: received,
          progress: 100,
        },
      });
      post({
        type: "progress",
        p: { status: "done", name: MODEL_ID, file: MODEL_FILE, loaded: received, total: received },
      });
      return buf;
    } catch (err) {
      if (err?.cancelledByEpoch) throw err;
      lastErr = err;
      if (attempt < 2) {
        await new Promise((r) => setTimeout(r, 800 * (attempt + 1)));
      }
    }
  }
  throw lastErr;
}

/** Coalesced ONNX Runtime Web WASM session loader with epoch-safe cleanup. */
async function ensureLoaded() {
  if (session) return;
  if (!loadPromise) {
    const myLoadEpoch = ++loadEpoch;
    const myDisposeEpoch = disposeEpoch;
    loadPromise = (async () => {
      const [ortMod, onnxBytes] = await Promise.all([
        importWithRetry(ORT_URL),
        fetchCachedOnnx(myLoadEpoch, myDisposeEpoch),
      ]);
      assertEpoch(myLoadEpoch, myDisposeEpoch);

      ort = ortMod;
      ort.env.wasm.wasmPaths = ORT_WASM;
      ort.env.wasm.numThreads = 1; // Universal single-thread WASM (~35 ms); safe without COOP/COEP.

      const created = await ort.InferenceSession.create(onnxBytes, {
        executionProviders: ["wasm"],
      });
      if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
        try {
          await created.release?.();
        } catch { /* ignore */ }
        throw makeCancelledError();
      }
      session = created;
    })().catch((err) => {
      if (myLoadEpoch === loadEpoch) {
        loadPromise = null;
        session = null;
      }
      throw err;
    });
  }
  await loadPromise;
}

/**
 * Execute one real YuNet face + 5-landmark detection pass on CPU WASM:
 *   1) Convert RGBA (scaledW x scaledH) -> BGR 0..255 float32 NCHW [1, 3, padH, padW]
 *   2) Run onnxruntime-web@1.21.0 WASM session -> cls/obj/bbox/kps heads at strides 8/16/32
 *   3) Decode anchor-free boxes + 5 landmarks + greedy IoU NMS, disposing all ORT tensors cleanly.
 */
async function runDetect(payload, myDisposeEpoch = disposeEpoch) {
  if (myDisposeEpoch !== disposeEpoch) throw makeCancelledError();
  await ensureLoaded();
  if (myDisposeEpoch !== disposeEpoch) throw makeCancelledError();
  const myLoadEpoch = loadEpoch;
  if (!session) throw makeCancelledError();

  const {
    rgba,
    scaledW,
    scaledH,
    padW,
    padH,
    origW,
    origH,
    scaleX,
    scaleY,
    scoreThreshold = DEFAULT_SCORE_THRESHOLD,
    nmsThreshold = DEFAULT_NMS_THRESHOLD,
    topK = DEFAULT_TOP_K,
    maxDetections = DEFAULT_MAX_DETECTIONS,
  } = payload;

  const t0 = performance.now();
  const bgrTensorData = rgbaToBgrFloat32CHW(rgba, scaledW, scaledH, {
    padW,
    padH,
    flattenAlphaWhite: true,
  });
  const prepMs = Math.round((performance.now() - t0) * 10) / 10;

  const inputName = session.inputNames.includes("input") ? "input" : session.inputNames[0];
  let inputTensor = null;
  let outputs = null;
  let inferMs = 0;
  let postMs = 0;
  let decoded = null;

  try {
    inputTensor = new ort.Tensor("float32", bgrTensorData, [1, 3, padH, padW]);
    const tInf0 = performance.now();
    outputs = await session.run({ [inputName]: inputTensor });
    inferMs = Math.round((performance.now() - tInf0) * 10) / 10;
    assertEpoch(myLoadEpoch, myDisposeEpoch);

    const tPost0 = performance.now();
    decoded = decodeYuNetHeads(outputs, {
      padW,
      padH,
      scaleX,
      scaleY,
      origW,
      origH,
      scoreThreshold,
      nmsThreshold,
      topK,
      maxDetections,
    });
    postMs = Math.round((performance.now() - tPost0) * 10) / 10;
  } finally {
    try {
      inputTensor?.dispose?.();
    } catch { /* ignore */ }
    if (outputs) {
      for (const tensor of Object.values(outputs)) {
        try {
          tensor?.dispose?.();
        } catch { /* ignore */ }
      }
    }
  }

  const ms = Math.round((performance.now() - t0) * 10) / 10;
  return {
    ...decoded,
    prepMs,
    inferMs,
    postMs,
    ms,
    inputShape: [1, 3, padH, padW],
    device: "wasm",
    dtype: "fp32",
    sizeMB: MODEL_SIZE_MB,
  };
}

async function handleDispose() {
  const old = session;
  session = null;
  loadPromise = null;
  if (old) {
    try {
      await old.release?.();
    } catch {
      // Ignore ORT release errors during teardown.
    }
  }
  post({ type: "disposed" });
}

self.addEventListener("message", async (e) => {
  const { type, id } = e.data || {};
  try {
    if (type === "dispose") {
      disposeEpoch += 1;
      loadEpoch += 1;
      await enqueueOp(() => handleDispose());
      return;
    }
    if (type === "load") {
      const myDisposeEpoch = disposeEpoch;
      await enqueueOp(async () => {
        if (myDisposeEpoch !== disposeEpoch) throw makeCancelledError();
        await ensureLoaded();
        if (myDisposeEpoch !== disposeEpoch) throw makeCancelledError();
        post({
          type: "ready",
          device: "wasm",
          dtype: "fp32",
          sizeMB: MODEL_SIZE_MB,
          inputNames: session ? [...session.inputNames] : ["input"],
          outputNames: session ? [...session.outputNames] : [],
        });
      });
    } else if (type === "detect") {
      const myDisposeEpoch = disposeEpoch;
      await enqueueOp(async () => {
        const res = await runDetect(e.data, myDisposeEpoch);
        post({ type: "result", id, ...res });
      });
    }
  } catch (err) {
    if (err?.cancelledByEpoch) return; // Suppress spurious errors after dispose/epoch bump.
    console.error("[yunet-face-detection worker] error:", err);
    post({ type: "error", id, message: String(err?.message ?? err) });
  }
});

import "../../lib/cos-worker-bridge.mjs";
