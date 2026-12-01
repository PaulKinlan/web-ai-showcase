// Imagine Studio Stage 1B Worker — MiniT2I-B-16-MF Compact (512x512 4-Step Mean-Flow DiT + T5).
//
// Model:   cfahlgren1/MiniT2I-B-16-MF-compact-webgpu-int8 (rev cfdc0d1ed60ac43d922b7ba8da4f365dd8579feb)
//          minit2i.onnx (2.34 MB) + minit2i.onnx.data (310.48 MB) + vocab.json (1.14 MB) = 313.95 MB int8.
// License: MIT (MiniT2I by Xianbang Wang et al., compact by lox9973, ONNX int8 conversion by cfahlgren1).
// Runtime: ONNX Runtime Web 1.21.0 — prefers WebGPU (~1.5 s per 512x512 render) with automatic CPU WASM
//          fallback (~36 s per 512x512 render, verified 0 NaN on headless Chrome --disable-gpu).
// Storage: Atomic OPFS streaming SHA-256 cache via ../../lib/model-store.mjs (Cache Storage fallback).

import { fetchCachedModel } from "../../lib/model-store.mjs";
import {
  clamp,
  createMiniT2INoise,
  MINIT2I_BASE_URL,
  MINIT2I_DTYPE,
  MINIT2I_FILES,
  MINIT2I_MODEL_ID,
  MINIT2I_SIZE,
  MINIT2I_SIZE_MB,
  MINIT2I_TEXT_LEN,
  miniT2ITensorToRgba,
  T5Tokenizer,
} from "./imagine-core.mjs";

const ORT_WEBGPU_URL = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/ort.webgpu.min.mjs";
const ORT_WASM_URL = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/ort.wasm.min.mjs";
const ORT_WASM_DIR = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/";
const LEGACY_CACHE = "minit2i-compact-int8-cache";

let ort = null;
let ortKind = null;
let session = null;
let tokenizer = null;
let activeDevice = "webgpu";
let storageSource = "OPFS";
let loadPromise = null;

let loadEpoch = 0;
let disposeEpoch = 0;
let activeCancelSeq = 0;
let opQueue = Promise.resolve();

function post(msg, transfer = []) {
  self.postMessage(msg, transfer);
}

function makeCancelledError(message = "Operation cancelled") {
  const err = new Error(message);
  err.cancelledByEpoch = true;
  return err;
}

function assertEpoch(myLoadEpoch, myDisposeEpoch) {
  if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
    throw makeCancelledError("Operation cancelled by dispose/reload epoch");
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
      if (i < attempts - 1) await new Promise((r) => setTimeout(r, 700 * (i + 1)));
    }
  }
  throw lastErr;
}

async function hasWebGpuAdapter() {
  try {
    if (!globalThis.navigator?.gpu?.requestAdapter) return false;
    const adapter = await globalThis.navigator.gpu.requestAdapter();
    return Boolean(adapter);
  } catch {
    return false;
  }
}

async function loadOrtRuntime(preferWebGpu) {
  const want = preferWebGpu ? "webgpu" : "wasm";
  if (ort && ortKind === want) return ort;
  const mod = await importWithRetry(want === "webgpu" ? ORT_WEBGPU_URL : ORT_WASM_URL);
  mod.env.wasm.wasmPaths = ORT_WASM_DIR;
  mod.env.wasm.numThreads = 1;
  mod.env.wasm.proxy = false;
  mod.env.logLevel = "fatal";
  ort = mod;
  ortKind = want;
  return ort;
}

async function releaseSession() {
  const prev = session;
  session = null;
  if (prev) {
    try {
      await prev.release?.();
    } catch {
      // Ignore ORT cleanup errors.
    }
  }
}

async function fetchArtifact(filePath, myLoadEpoch, myDisposeEpoch) {
  assertEpoch(myLoadEpoch, myDisposeEpoch);
  const url = `${MINIT2I_BASE_URL}${filePath}`;
  let lastReport = 0;
  const res = await fetchCachedModel(url, {
    legacyCacheName: LEGACY_CACHE,
    fileLabel: filePath,
    onProgress: (ev) => {
      if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) return;
      const now = performance.now();
      if (ev.status === "progress" && ev.progress < 100 && now - lastReport < 80) return;
      lastReport = now;
      post({
        type: "progress",
        p: {
          status: ev.status,
          name: MINIT2I_MODEL_ID,
          file: filePath,
          loaded: ev.loaded,
          total: ev.total,
          progress: ev.progress,
        },
      });
    },
  });
  assertEpoch(myLoadEpoch, myDisposeEpoch);
  return res;
}

async function ensureLoaded(reqDisposeEpoch = disposeEpoch) {
  if (reqDisposeEpoch !== disposeEpoch) throw makeCancelledError();
  if (session && tokenizer) {
    return {
      device: activeDevice,
      dtype: MINIT2I_DTYPE,
      sizeMB: MINIT2I_SIZE_MB,
      storageSource,
    };
  }
  if (loadPromise) return loadPromise;

  const myLoadEpoch = ++loadEpoch;
  const myDisposeEpoch = reqDisposeEpoch;

  const task = (async () => {
    const t0 = performance.now();
    const canGpu = await hasWebGpuAdapter();
    const ortMod = await loadOrtRuntime(canGpu);
    assertEpoch(myLoadEpoch, myDisposeEpoch);

    const vocabRes = await fetchArtifact(MINIT2I_FILES.vocab.path, myLoadEpoch, myDisposeEpoch);
    const graphRes = await fetchArtifact(MINIT2I_FILES.graph.path, myLoadEpoch, myDisposeEpoch);
    const dataRes = await fetchArtifact(MINIT2I_FILES.data.path, myLoadEpoch, myDisposeEpoch);
    assertEpoch(myLoadEpoch, myDisposeEpoch);

    const vocabJson = JSON.parse(new TextDecoder("utf-8").decode(vocabRes.bytes));
    const builtTokenizer = new T5Tokenizer(vocabJson);

    let created = null;
    let chosenDevice = "wasm";

    if (canGpu) {
      try {
        created = await ortMod.InferenceSession.create(graphRes.bytes, {
          executionProviders: ["webgpu"],
          logSeverityLevel: 3,
          externalData: [{ path: MINIT2I_FILES.data.path, data: dataRes.bytes }],
        });
        chosenDevice = "webgpu";
      } catch (err) {
        if (err?.cancelledByEpoch) throw err;
        // Fall back to CPU WASM if WebGPU session creation fails.
      }
    }

    if (!created) {
      const wasmOrt = ortKind === "wasm" ? ortMod : await loadOrtRuntime(false);
      assertEpoch(myLoadEpoch, myDisposeEpoch);
      created = await wasmOrt.InferenceSession.create(graphRes.bytes, {
        executionProviders: ["wasm"],
        logSeverityLevel: 3,
        externalData: [{ path: MINIT2I_FILES.data.path, data: dataRes.bytes }],
      });
      chosenDevice = "wasm";
    }

    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
      try {
        await created.release?.();
      } catch {
        // Ignore.
      }
      throw makeCancelledError();
    }

    session = created;
    tokenizer = builtTokenizer;
    activeDevice = chosenDevice;
    storageSource =
      dataRes.source === "opfs" || dataRes.source === "network-opfs" ? "OPFS" : "Cache";

    const loadMs = Math.round(performance.now() - t0);
    return {
      device: activeDevice,
      dtype: MINIT2I_DTYPE,
      sizeMB: MINIT2I_SIZE_MB,
      storageSource,
      loadMs,
    };
  })();

  loadPromise = task;
  try {
    return await task;
  } finally {
    if (loadPromise === task) loadPromise = null;
  }
}

async function runGenerate(
  {
    id,
    prompt = "a cheerful yellow rubber duck wearing retro sunglasses on a coral studio backdrop, clean icon",
    count = 1,
    seed = 7,
    noiseScale = 2.0,
  },
  reqDisposeEpoch,
) {
  if (reqDisposeEpoch !== disposeEpoch) throw makeCancelledError();
  if (!session || !tokenizer) {
    await ensureLoaded(reqDisposeEpoch);
  }
  const myLoadEpoch = loadEpoch;
  const myCancelSeq = activeCancelSeq;
  assertEpoch(myLoadEpoch, reqDisposeEpoch);

  const n = Math.max(1, Math.min(4, Math.round(count)));
  const sigma = clamp(noiseScale, 1.0, 3.0);
  const { ids, mask, tokenCount } = tokenizer.encodePadded(prompt, MINIT2I_TEXT_LEN);
  const idsTensor = new ort.Tensor("int64", ids, [1, MINIT2I_TEXT_LEN]);
  const maskTensor = new ort.Tensor("int64", mask, [1, MINIT2I_TEXT_LEN]);

  const sprites = [];
  const transfers = [];
  let totalNan = 0;
  let totalInf = 0;
  const tAll0 = performance.now();

  for (let idx = 0; idx < n; idx++) {
    assertEpoch(myLoadEpoch, reqDisposeEpoch);
    if (activeCancelSeq !== myCancelSeq) {
      post({ type: "cancelled", id });
      return;
    }

    const tileSeed = (Number(seed) >>> 0) + idx;
    const noise = createMiniT2INoise(tileSeed, sigma, MINIT2I_SIZE);
    const t0 = performance.now();
    const out = await session.run({
      input_ids: idsTensor,
      attention_mask: maskTensor,
      noise: new ort.Tensor("float32", noise, [1, 3, MINIT2I_SIZE, MINIT2I_SIZE]),
    });
    const runMs = Math.round(performance.now() - t0);
    const decoded = miniT2ITensorToRgba(out.image.data, MINIT2I_SIZE, MINIT2I_SIZE);
    totalNan += decoded.nanCount;
    totalInf += decoded.infCount;
    if (decoded.nanCount > 0 || decoded.infCount > 0) {
      throw new Error(
        `MiniT2I returned ${decoded.nanCount} NaN / ${decoded.infCount} Inf values on ${activeDevice}.`,
      );
    }

    // Stream each completed tile immediately for 4-up sheets
    if (n > 1) {
      const previewCopy = decoded.rgba.slice();
      post(
        {
          type: "tile",
          id,
          index: idx,
          total: n,
          seed: tileSeed,
          runMs,
          rgba: previewCopy,
          width: MINIT2I_SIZE,
          height: MINIT2I_SIZE,
        },
        [previewCopy.buffer],
      );
    }

    sprites.push({
      rgba: decoded.rgba,
      width: decoded.width,
      height: decoded.height,
      seed: tileSeed,
      runMs,
      min: decoded.min,
      max: decoded.max,
      mean: decoded.mean,
      std: decoded.std,
    });
    transfers.push(decoded.rgba.buffer);
  }

  const inferMs = Math.round(performance.now() - tAll0);
  post(
    {
      type: "result",
      id,
      engine: "minit2i",
      sprites,
      prompt,
      seed: Number(seed) >>> 0,
      noiseScale: sigma,
      tokenCount,
      inferMs,
      nanCount: totalNan + totalInf,
      device: activeDevice,
      storageSource,
    },
    transfers,
  );
}

self.addEventListener("message", (e) => {
  const msg = e.data || {};
  const reqId = msg.id;

  if (msg.type === "cancel") {
    activeCancelSeq += 1;
    return;
  }

  if (msg.type === "dispose") {
    disposeEpoch += 1;
    loadEpoch += 1;
    activeCancelSeq += 1;
    enqueueOp(async () => {
      await releaseSession();
      tokenizer = null;
      post({ type: "disposed" });
    });
    return;
  }

  const reqDisposeEpoch = disposeEpoch;

  if (msg.type === "load") {
    enqueueOp(async () => {
      try {
        const info = await ensureLoaded(reqDisposeEpoch);
        post({ type: "ready", ...info });
      } catch (err) {
        if (err?.cancelledByEpoch) return;
        post({ type: "error", id: reqId, message: String(err?.message ?? err) });
      }
    });
    return;
  }

  if (msg.type === "generate") {
    enqueueOp(async () => {
      try {
        await runGenerate(msg, reqDisposeEpoch);
      } catch (err) {
        if (err?.cancelledByEpoch) return;
        post({ type: "error", id: reqId, message: String(err?.message ?? err) });
      }
    });
  }
});
