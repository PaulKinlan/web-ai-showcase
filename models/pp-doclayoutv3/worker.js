// PP-DocLayoutV3 Web Worker — runs 800×800 RGB 0..1 preprocessing, raw ONNX Runtime Web
// CPU WASM inference via onnxruntime-web@1.21.0 and 25-class layout + reading-order +
// 200×200 instance-mask decoding strictly off the main thread.
//
// Upstream repo:  PaddlePaddle/PP-DocLayoutV3 (Apache-2.0)
// ONNX weights:   alex-dinh/PP-DocLayoutV3-ONNX (PP-DocLayoutV3_ir8.onnx, 130,502,049 B = 130.50 MB fp32)
// Runtime:        onnxruntime-web@1.21.0 CPU WASM (Transformers.js registers no pp_doclayout_v3 class).
// Tensor I/O:
//   Inputs:  im_shape [1, 2] = [800, 800], image [1, 3, 800, 800] (RGB 0..1 NCHW),
//            scale_factor [1, 2] = [800 / origH, 800 / origW]
//   Outputs: fetch_name_0 [300, 7] ([cls, score, x0, y0, x1, y1, read_order]),
//            fetch_name_1 [1] (box count), fetch_name_2 [300, 200, 200] (binary instance masks)

import {
  computeScaleFactor,
  decodeDocLayoutOutputs,
  DEFAULT_MAX_DETECTIONS,
  DEFAULT_SCORE_THRESHOLD,
  INPUT_SIZE,
  MODEL_BYTES,
  MODEL_FILE,
  MODEL_SIZE_MB,
  rgbaToRgbZeroOneCHW,
} from "./doclayout-core.mjs";

const ORT_URL = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/ort.wasm.min.mjs";
const ORT_WASM = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/";
const MODEL_ID = "alex-dinh/PP-DocLayoutV3-ONNX";
const MODEL_URL = `https://huggingface.co/${MODEL_ID}/resolve/main/${MODEL_FILE}`;
const CACHE_NAME = "pp-doclayoutv3-onnx-cache";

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
  if (transfer && transfer.length) {
    self.postMessage(msg, transfer);
  } else {
    self.postMessage(msg);
  }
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
 * Fetch and cache PP-DocLayoutV3_ir8.onnx under its exact Hugging Face URL in Cache Storage
 * so lib/model-cache.js auto-initialises on repeat visits and Clear cached model works cleanly.
 */
async function fetchCachedOnnx(myLoadEpoch, myDisposeEpoch) {
  post({
    type: "progress",
    p: { status: "initiate", name: MODEL_ID, file: MODEL_FILE, total: MODEL_BYTES },
  });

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
      const headerLen = Number(net.headers.get("content-length")) || 0;
      const total = headerLen || MODEL_BYTES;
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
        if (now - lastReport >= 80 || (total > 0 && received >= total)) {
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
              progress: denom > 0 ? Math.min(100, (received / denom) * 100) : 0,
            },
          });
        }
      }

      if (headerLen > 0 && received < headerLen) {
        throw new Error(`Truncated download for ${MODEL_FILE} (${received}/${headerLen} bytes)`);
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
        await new Promise((r) => setTimeout(r, 900 * (attempt + 1)));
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
      ort.env.wasm.numThreads = 1; // Universal single-thread WASM; works everywhere without COOP/COEP.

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
 * Execute one real PP-DocLayoutV3 layout + reading-order + 200×200 instance-mask pass on CPU WASM:
 *   1) Convert 800×800 RGBA -> RGB 0..1 float32 NCHW [1, 3, 800, 800] (mean=0, std=1)
 *   2) Run onnxruntime-web@1.21.0 WASM session with { im_shape, image, scale_factor }
 *   3) Decode fetch_name_0 [300,7], fetch_name_1 [1], fetch_name_2 [300,200,200] & dispose all tensors.
 */
async function runDetect(payload, myDisposeEpoch = disposeEpoch) {
  if (myDisposeEpoch !== disposeEpoch) throw makeCancelledError();
  await ensureLoaded();
  if (myDisposeEpoch !== disposeEpoch) throw makeCancelledError();
  const myLoadEpoch = loadEpoch;
  if (!session) throw makeCancelledError();

  const {
    rgba,
    inputW = INPUT_SIZE,
    inputH = INPUT_SIZE,
    origW,
    origH,
    scoreThreshold = DEFAULT_SCORE_THRESHOLD,
    maxDetections = DEFAULT_MAX_DETECTIONS,
  } = payload;

  const t0 = performance.now();
  const { tensor: imageData, channelStats } = rgbaToRgbZeroOneCHW(rgba, inputW, inputH, {
    flattenAlphaWhite: true,
  });
  const scaleFactor = computeScaleFactor(origW, origH, inputH);
  const prepMs = Math.round((performance.now() - t0) * 10) / 10;

  let imShapeTensor = null;
  let imageTensor = null;
  let scaleFactorTensor = null;
  let outputs = null;
  let inferMs = 0;
  let postMs = 0;
  let decoded = null;

  try {
    imShapeTensor = new ort.Tensor("float32", new Float32Array([inputH, inputW]), [1, 2]);
    imageTensor = new ort.Tensor("float32", imageData, [1, 3, inputH, inputW]);
    scaleFactorTensor = new ort.Tensor("float32", new Float32Array(scaleFactor), [1, 2]);

    const feeds = {
      im_shape: imShapeTensor,
      image: imageTensor,
      scale_factor: scaleFactorTensor,
    };

    const tInf0 = performance.now();
    outputs = await session.run(feeds);
    inferMs = Math.round((performance.now() - tInf0) * 10) / 10;
    assertEpoch(myLoadEpoch, myDisposeEpoch);

    const outNames = session.outputNames || ["fetch_name_0", "fetch_name_1", "fetch_name_2"];
    const boxesTensor = outputs[outNames[0]] || outputs.fetch_name_0;
    const countTensor = outputs[outNames[1]] || outputs.fetch_name_1;
    const maskTensor = outputs[outNames[2]] || outputs.fetch_name_2;

    const tPost0 = performance.now();
    decoded = decodeDocLayoutOutputs(boxesTensor, countTensor, maskTensor, {
      origW,
      origH,
      scoreThreshold,
      maxDetections,
    });
    postMs = Math.round((performance.now() - tPost0) * 10) / 10;
  } finally {
    try {
      imShapeTensor?.dispose?.();
    } catch { /* ignore */ }
    try {
      imageTensor?.dispose?.();
    } catch { /* ignore */ }
    try {
      scaleFactorTensor?.dispose?.();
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
  const transfer = [];
  for (const reg of decoded.regions) {
    if (reg.maskCrop?.bits?.buffer) {
      transfer.push(reg.maskCrop.bits.buffer);
    }
  }

  return {
    result: {
      ...decoded,
      channelStats,
      scaleFactor,
      inputShapes: {
        im_shape: [1, 2],
        image: [1, 3, inputH, inputW],
        scale_factor: [1, 2],
      },
      prepMs,
      inferMs,
      postMs,
      ms,
      device: "wasm",
      dtype: "fp32",
      sizeMB: MODEL_SIZE_MB,
    },
    transfer,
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
          inputNames: session ? [...session.inputNames] : ["im_shape", "image", "scale_factor"],
          outputNames: session ? [...session.outputNames] : ["fetch_name_0", "fetch_name_1", "fetch_name_2"],
        });
      });
    } else if (type === "detect") {
      const myDisposeEpoch = disposeEpoch;
      await enqueueOp(async () => {
        const { result, transfer } = await runDetect(e.data, myDisposeEpoch);
        post({ type: "result", id, ...result }, transfer);
      });
    }
  } catch (err) {
    if (err?.cancelledByEpoch) return; // Suppress spurious errors after dispose/epoch bump.
    console.error("[pp-doclayoutv3 worker] error:", err);
    post({ type: "error", id, message: String(err?.message ?? err) });
  }
});

import "../../lib/cos-worker-bridge.mjs";
