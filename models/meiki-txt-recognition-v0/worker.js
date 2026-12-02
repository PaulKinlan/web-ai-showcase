// meiki.txt.recognition.v0 (rtr46/meiki.txt.recognition.v0, LGPL-3.0, 18.59 MB fp32) Web Worker.
//
// Runs D-FINE + MobileNetV4 single-line horizontal Japanese/ASCII character detection strictly off
// the main thread on raw onnxruntime-web 1.21.0 CPU WebAssembly.
//
// Why raw onnxruntime-web 1.21.0: the Hugging Face repository hosts raw ONNX weights
// (meiki.text.rec.v0.960x32.onnx, 18,593,254 B) without HF config.json or tokenizer files.
//
// Cache Storage: caches meiki.text.rec.v0.960x32.onnx under its exact Hugging Face resolve URL in
// "meiki-ocr-onnx-cache" so lib/model-cache.js auto-initialises on repeat visits and Clear Cache
// works cleanly.

import {
  CACHE_NAME,
  DEFAULT_CONFIDENCE,
  DEFAULT_X_OVERLAP,
  DEVICE,
  DTYPE,
  INPUT_HEIGHT,
  INPUT_WIDTH,
  MODEL_FILE,
  MODEL_ID,
  MODEL_SIZE_MB,
  MODEL_URL,
  postprocessMeikiDetections,
  rgbaToMeikiFloat32CHW,
} from "./meiki-core.mjs";

const ORT_URL = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/ort.wasm.min.mjs";
const ORT_WASM = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/";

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
 * Fetch and cache meiki.text.rec.v0.960x32.onnx under its exact HF resolve URL in Cache Storage
 * so lib/model-cache.js auto-initialises on repeat visits and Clear cached model works natively.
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
          p: {
            status: "done",
            name: MODEL_ID,
            file: MODEL_FILE,
            loaded: ab.byteLength,
            total: ab.byteLength,
          },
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
          } catch {
            // Ignore reader cancel errors during dispose.
          }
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
          // Storage quota exceeded or private-mode cache failure; inference still proceeds.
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
        p: {
          status: "done",
          name: MODEL_ID,
          file: MODEL_FILE,
          loaded: received,
          total: received,
        },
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
    } catch {
      // Ignore release errors during teardown.
    }
  }
}

async function ensureLoaded(reqDisposeEpoch = disposeEpoch) {
  if (reqDisposeEpoch !== disposeEpoch) throw makeCancelledError();
  if (session) {
    return {
      device: DEVICE,
      dtype: DTYPE,
      sizeMB: MODEL_SIZE_MB,
      inputNames: [...(session.inputNames || ["images", "orig_target_sizes"])],
      outputNames: [...(session.outputNames || ["labels", "boxes", "scores"])],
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
      } catch {
        // Ignore teardown errors on cancelled load.
      }
      throw makeCancelledError();
    }

    session = created;
    const loadMs = Math.round(performance.now() - t0);
    return {
      device: DEVICE,
      dtype: DTYPE,
      sizeMB: MODEL_SIZE_MB,
      loadMs,
      inputNames: [...(session.inputNames || ["images", "orig_target_sizes"])],
      outputNames: [...(session.outputNames || ["labels", "boxes", "scores"])],
    };
  })();

  loadPromise = task;
  try {
    return await task;
  } finally {
    if (loadPromise === task) loadPromise = null;
  }
}

/** Run off-main-thread D-FINE line OCR on a padded 960×32 RGBA line buffer. */
async function runRecognize(data, reqDisposeEpoch) {
  const {
    id,
    rgba,
    width = INPUT_WIDTH,
    height = INPUT_HEIGHT,
    origW = INPUT_WIDTH,
    origH = INPUT_HEIGHT,
    effectiveW = INPUT_WIDTH,
    effectiveH = INPUT_HEIGHT,
    channelOrder = "rgb",
    confidenceThreshold = DEFAULT_CONFIDENCE,
    xOverlapThreshold = DEFAULT_X_OVERLAP,
  } = data;

  if (reqDisposeEpoch !== disposeEpoch) throw makeCancelledError();
  if (!session) {
    await ensureLoaded(reqDisposeEpoch);
  }
  const myLoadEpoch = loadEpoch;
  assertEpoch(myLoadEpoch, reqDisposeEpoch);

  const pixels = rgba instanceof Uint8ClampedArray ? rgba : new Uint8ClampedArray(rgba);
  const tPre0 = performance.now();
  const chw = rgbaToMeikiFloat32CHW(pixels, width, height, channelOrder);
  const preMs = Math.round((performance.now() - tPre0) * 10) / 10;

  const imgInputName = session.inputNames?.[0] || "images";
  const sizeInputName = session.inputNames?.[1] || "orig_target_sizes";

  const imageTensor = new ort.Tensor("float32", chw, [1, 3, height, width]);
  const sizeTensor = new ort.Tensor("int64", BigInt64Array.from([BigInt(width), BigInt(height)]), [
    1,
    2,
  ]);

  let outputs = null;
  let inferMs = 0;

  try {
    const tInf0 = performance.now();
    outputs = await session.run({
      [imgInputName]: imageTensor,
      [sizeInputName]: sizeTensor,
    });
    inferMs = Math.round((performance.now() - tInf0) * 10) / 10;
    assertEpoch(myLoadEpoch, reqDisposeEpoch);

    const outNames = session.outputNames?.length
      ? [...session.outputNames]
      : Object.keys(outputs || {});
    const codesTensor = outputs.labels || outputs.char_codes || outputs[outNames[0]];
    const boxesTensor = outputs.boxes || outputs[outNames[1]];
    const scoresTensor = outputs.scores || outputs[outNames[2]];

    if (!codesTensor?.data || !boxesTensor?.data || !scoresTensor?.data) {
      throw new Error(
        `Unexpected ONNX outputs (${outNames.join(", ")}): missing char_codes, boxes, or scores.`,
      );
    }

    const rawCodes = Int32Array.from(codesTensor.data, (v) => Number(v));
    const rawBoxes = new Float32Array(boxesTensor.data);
    const rawScores = new Float32Array(scoresTensor.data);

    const parsed = postprocessMeikiDetections({
      charCodes: rawCodes,
      boxes: rawBoxes,
      scores: rawScores,
      origW,
      origH,
      effectiveW,
      effectiveH,
      confidenceThreshold,
      xOverlapThreshold,
    });

    post(
      {
        type: "result",
        id,
        inputNames: [imgInputName, sizeInputName],
        outputNames: outNames,
        origW,
        origH,
        effectiveW,
        effectiveH,
        channelOrder,
        rawCodes,
        rawBoxes,
        rawScores,
        parsed,
        preMs,
        inferMs,
        device: DEVICE,
        dtype: DTYPE,
        sizeMB: MODEL_SIZE_MB,
      },
      [rawCodes.buffer, rawBoxes.buffer, rawScores.buffer],
    );
  } finally {
    try {
      imageTensor.dispose?.();
    } catch {
      // Ignore tensor disposal error.
    }
    try {
      sizeTensor.dispose?.();
    } catch {
      // Ignore tensor disposal error.
    }
    if (outputs) {
      for (const key of Object.keys(outputs)) {
        try {
          outputs[key]?.dispose?.();
        } catch {
          // Ignore output tensor disposal error.
        }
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
      } else if (type === "recognize") {
        const reqDisposeEpoch = disposeEpoch;
        await enqueueOp(() => runRecognize(data, reqDisposeEpoch));
      }
    } catch (err) {
      if (err?.cancelledByEpoch) return;
      post({ type: "error", id, message: String(err?.message ?? err) });
    }
  });
}

import "../../lib/cos-worker-bridge.mjs";
