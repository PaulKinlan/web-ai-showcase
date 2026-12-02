// U-2-Netp (BritishWerewolf/U-2-Netp, Apache-2.0, 4.57 MB fp32) dedicated Web Worker.
//
// Runs ImageNet RGB [1, 3, 320, 320] preprocessing, ONNX Runtime Web 1.21.0 CPU WASM inference,
// and extraction of ALL 7 nested-U saliency outputs (1959 d0 composite + 1960..1965 RSU stages d1..d6)
// strictly off the main thread.
//
// Why raw onnxruntime-web 1.21.0: @huggingface/transformers@3.7.5 AutoProcessor throws
// "Unknown image_processor_type: 'U2NetImageProcessor'". Running onnxruntime-web 1.21.0 directly
// on CPU WASM loads the 4.57 MB fp32 ONNX graph cleanly and exposes all 7 nested-U output tensors.
//
// Cache Storage: caches onnx/model.onnx under its exact Hugging Face resolve URL in
// "u-2-netp-onnx-cache" so lib/model-cache.js auto-initialises on repeat visits and Clear Cache works.

import {
  DEVICE,
  DTYPE,
  INPUT_NAME,
  INPUT_SIZE,
  MODEL_FILE,
  MODEL_ID,
  MODEL_SIZE_MB,
  MODEL_URL,
  normalizeSaliencyMap,
  ORT_VERSION,
  OUTPUT_NAMES,
  quantizeMaskToUint8,
  rgbaToU2NetFloat32CHW,
} from "./u2netp-core.mjs";

const ORT_URL = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/ort.wasm.min.mjs";
const ORT_WASM = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/";
const CACHE_NAME = "u-2-netp-onnx-cache";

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
 * Fetch and cache onnx/model.onnx under its exact Hugging Face resolve URL in Cache Storage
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
        await new Promise((r) => setTimeout(r, 700 * (attempt + 1)));
      }
    }
  }
  throw lastErr || new Error(`Failed to download ${MODEL_FILE}`);
}

async function releaseSession() {
  const s = session;
  session = null;
  if (s) {
    try {
      await s.release?.();
    } catch { /* ignore */ }
  }
}

async function ensureLoaded(reqDisposeEpoch = disposeEpoch) {
  if (reqDisposeEpoch !== disposeEpoch) throw makeCancelledError();
  if (session) {
    return {
      device: DEVICE,
      dtype: DTYPE,
      sizeMB: MODEL_SIZE_MB,
      inputNames: [...(session.inputNames || [INPUT_NAME])],
      outputNames: [...(session.outputNames || OUTPUT_NAMES)],
    };
  }
  if (loadPromise) return loadPromise;

  const myLoadEpoch = ++loadEpoch;
  const myDisposeEpoch = reqDisposeEpoch;

  const task = (async () => {
    const t0 = performance.now();
    if (!ort) {
      ort = await importWithRetry(ORT_URL);
      ort.env.wasm.wasmPaths = ORT_WASM;
      ort.env.wasm.numThreads = 1;
      ort.env.wasm.proxy = false;
    }
    assertEpoch(myLoadEpoch, myDisposeEpoch);

    const bytes = await fetchCachedOnnx(myLoadEpoch, myDisposeEpoch);
    assertEpoch(myLoadEpoch, myDisposeEpoch);

    const created = await ort.InferenceSession.create(bytes, {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all",
    });

    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
      try {
        await created.release?.();
      } catch { /* ignore */ }
      throw makeCancelledError();
    }

    session = created;
    const loadMs = Math.round(performance.now() - t0);
    return {
      device: DEVICE,
      dtype: DTYPE,
      sizeMB: MODEL_SIZE_MB,
      loadMs,
      inputNames: [...(session.inputNames || [INPUT_NAME])],
      outputNames: [...(session.outputNames || OUTPUT_NAMES)],
    };
  })();

  loadPromise = task;
  try {
    return await task;
  } finally {
    if (loadPromise === task) loadPromise = null;
  }
}

async function runSegment(data, reqDisposeEpoch) {
  const { id, rgba, width = INPUT_SIZE, height = INPUT_SIZE, includeStages = true } = data;
  if (reqDisposeEpoch !== disposeEpoch) throw makeCancelledError();
  if (!session) {
    await ensureLoaded(reqDisposeEpoch);
  }
  const myLoadEpoch = loadEpoch;
  assertEpoch(myLoadEpoch, reqDisposeEpoch);

  const pixels = rgba instanceof Uint8ClampedArray ? rgba : new Uint8ClampedArray(rgba);
  const tPre0 = performance.now();
  const chw = rgbaToU2NetFloat32CHW(pixels, width, height);
  const preMs = Math.round(performance.now() - tPre0);

  const inputName = session.inputNames?.[0] || INPUT_NAME;
  const inputTensor = new ort.Tensor("float32", chw, [1, 3, height, width]);
  let outputs = null;
  let inferMs = 0;

  try {
    const tInf0 = performance.now();
    outputs = await session.run({ [inputName]: inputTensor });
    inferMs = Math.round(performance.now() - tInf0);
    assertEpoch(myLoadEpoch, reqDisposeEpoch);

    const outNames = session.outputNames?.length ? [...session.outputNames] : [...OUTPUT_NAMES];
    const primaryName = outputs["1959"] ? "1959" : outNames[0];
    const primaryTensor = outputs[primaryName];
    if (!primaryTensor?.data) {
      throw new Error(`Missing primary saliency output "${primaryName}".`);
    }

    const expectedLen = width * height;
    const primaryNorm = normalizeSaliencyMap(primaryTensor.data, expectedLen);
    let totalNanCount = primaryNorm.nanCount;

    const stages = {};
    const transfer = [primaryNorm.data.buffer];

    if (includeStages) {
      for (const name of outNames) {
        const tensor = outputs[name];
        if (!tensor?.data) continue;
        const norm = name === primaryName ? primaryNorm : normalizeSaliencyMap(tensor.data, expectedLen);
        if (name !== primaryName) totalNanCount += norm.nanCount;
        const u8 = quantizeMaskToUint8(norm.data);
        stages[name] = u8;
        transfer.push(u8.buffer);
      }
    }

    post(
      {
        type: "result",
        id,
        width,
        height,
        inputName,
        primaryName,
        outputNames: outNames,
        mask: primaryNorm.data,
        stages,
        rawMin: Number(primaryNorm.rawMin.toFixed(4)),
        rawMax: Number(primaryNorm.rawMax.toFixed(4)),
        nanCount: totalNanCount,
        preMs,
        inferMs,
        device: DEVICE,
        dtype: DTYPE,
        sizeMB: MODEL_SIZE_MB,
      },
      transfer,
    );
  } finally {
    try {
      inputTensor.dispose?.();
    } catch { /* ignore */ }
    if (outputs) {
      for (const k of Object.keys(outputs)) {
        try {
          outputs[k]?.dispose?.();
        } catch { /* ignore */ }
      }
    }
  }
}

if (typeof self !== "undefined" && typeof self.addEventListener === "function") {
  self.addEventListener("message", async (e) => {
    const data = e.data || {};
    const { type, id = null } = data;
    try {
      if (type === "dispose") {
        disposeEpoch += 1;
        loadEpoch += 1;
        loadPromise = null;
        await enqueueOp(() => releaseSession());
        post({ type: "disposed", id });
      } else if (type === "load") {
        const reqDisposeEpoch = disposeEpoch;
        const info = await enqueueOp(() => ensureLoaded(reqDisposeEpoch));
        if (reqDisposeEpoch === disposeEpoch) {
          post({ type: "ready", ...info });
        }
      } else if (type === "segment") {
        const reqDisposeEpoch = disposeEpoch;
        await enqueueOp(() => runSegment(data, reqDisposeEpoch));
      }
    } catch (err) {
      if (err?.cancelledByEpoch) return;
      post({ type: "error", id, message: String(err?.message ?? err) });
    }
  });
}

import "../../lib/cos-worker-bridge.mjs";
