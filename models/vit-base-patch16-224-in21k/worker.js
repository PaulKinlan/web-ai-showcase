// Google ViT-Base Patch16-224 IN21k Web Worker — off-main-thread visual feature
// extraction (12-layer ViT-B/16 pretrained on ImageNet-21k, 768-d, 0 registers, no 1k head).
//
// Upstream: google/vit-base-patch16-224-in21k (Apache-2.0)
// ONNX:     Xenova/vit-base-patch16-224-in21k (onnx/model_quantized.onnx 87,453,205 B + configs = 87.45 MB)
// Arch:     ViTModel (vit, 224x224 bilinear, patch 16 -> [1, 197, 768] = [CLS] + 14x14 patches)
// Runtime:  Shared Transformers.js pin via ../../lib/webai.js — @huggingface/transformers@3.7.5
// Backend:  CPU WASM q8 (87.45 MB) universal execution.

import { TRANSFORMERS_URL } from "../../lib/webai.js";
import { DEVICE, DTYPE, unpackVitHiddenState, WASM_SIZE_MB } from "./vit21k-core.mjs";

let mod = null;
let pipe = null;
let loadingPromise = null;
let loadEpoch = 0;
let disposeEpoch = 0;

// Strictly FIFO serialization of all ONNX Runtime WASM operations (load, extract, dispose).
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

function post(msg, transfer = undefined) {
  if (transfer && transfer.length) {
    self.postMessage(msg, transfer);
  } else {
    self.postMessage(msg);
  }
}

const lastProgressAt = new Map();
function postProgress(p) {
  if (!p || p.status !== "progress") {
    post({ type: "progress", p });
    return;
  }
  const key = String(p.file || p.name || "");
  const now = performance.now();
  const prev = lastProgressAt.get(key) || 0;
  const finished = p.total && p.loaded >= p.total;
  if (finished || now - prev >= 150) {
    lastProgressAt.set(key, now);
    post({ type: "progress", p });
  }
}

async function releaseCurrentPipe() {
  const prev = pipe;
  pipe = null;
  try {
    await prev?.dispose?.();
  } catch { /* ignore */ }
}

async function disposeLoaded() {
  loadingPromise = null;
  await releaseCurrentPipe();
}

async function ensureLoaded(
  { emitReady = true, loadId = null, reqDisposeEpoch = disposeEpoch } = {},
) {
  if (reqDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("ViT-Base IN21k load cancelled by dispose");
  }

  if (loadingPromise) {
    const info = await loadingPromise;
    if (emitReady && pipe && reqDisposeEpoch === disposeEpoch) {
      post({ type: "ready", ...info, loadId });
    }
    return info;
  }

  if (pipe) {
    const info = {
      device: DEVICE,
      dtype: DTYPE,
      dtypeLabel: "q8 (WASM)",
      sizeMB: WASM_SIZE_MB,
    };
    if (emitReady) post({ type: "ready", ...info, loadId });
    return info;
  }

  const myLoadEpoch = ++loadEpoch;
  const myDisposeEpoch = reqDisposeEpoch;
  const isStale = () => myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch;

  const task = (async () => {
    if (!mod) {
      mod = await import(TRANSFORMERS_URL);
    }
    if (isStale()) {
      throw makeCancelError("ViT-Base IN21k load cancelled by dispose or reload");
    }

    const { pipeline, env } = mod;
    env.allowLocalModels = false;

    const loaded = await pipeline("image-feature-extraction", "Xenova/vit-base-patch16-224-in21k", {
      device: "wasm",
      dtype: "q8",
      progress_callback: postProgress,
    });

    if (isStale()) {
      try {
        await loaded?.dispose?.();
      } catch { /* ignore */ }
      throw makeCancelError("ViT-Base IN21k load cancelled by dispose or reload");
    }

    pipe = loaded;
    return {
      device: DEVICE,
      dtype: DTYPE,
      dtypeLabel: "q8 (WASM)",
      sizeMB: WASM_SIZE_MB,
    };
  })();

  loadingPromise = task;
  try {
    const info = await task;
    if (emitReady && !isStale()) {
      post({ type: "ready", ...info, loadId });
    }
    return info;
  } finally {
    if (loadingPromise === task) {
      loadingPromise = null;
    }
  }
}

async function extractFeatures(
  {
    id,
    rgb = null,
    width = 0,
    height = 0,
    imageUrl = null,
    includePatches = true,
  },
  reqDisposeEpoch = disposeEpoch,
) {
  const myDisposeEpoch = reqDisposeEpoch;
  if (myDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("ViT-Base IN21k extract cancelled by dispose");
  }
  if (!pipe) {
    await ensureLoaded({ emitReady: false, reqDisposeEpoch: myDisposeEpoch });
  }
  const myLoadEpoch = loadEpoch;
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !pipe) {
    throw makeCancelError("ViT-Base IN21k extract cancelled by dispose or reload");
  }

  const { RawImage } = mod;
  const t0 = performance.now();

  let image;
  if (rgb && width > 0 && height > 0) {
    const pixels = rgb instanceof Uint8ClampedArray ? rgb : new Uint8ClampedArray(rgb);
    if (pixels.length !== width * height * 3) {
      throw new Error(`Invalid RGB buffer length (${pixels.length} !== ${width * height * 3}).`);
    }
    image = new RawImage(pixels, width, height, 3);
  } else if (imageUrl) {
    image = await RawImage.read(imageUrl);
  } else {
    throw new Error("extractFeatures requires a white-flattened RGB buffer or valid imageUrl.");
  }

  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !pipe) {
    throw makeCancelError("ViT-Base IN21k extract cancelled by dispose or reload");
  }

  const inputs = await pipe.processor(image);
  const outputs = await pipe.model(inputs);
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
    throw makeCancelError("ViT-Base IN21k extract cancelled by dispose or reload");
  }

  const lhs = outputs.last_hidden_state;
  if (!lhs || !lhs.dims || !lhs.data) {
    throw new Error("ViT-Base IN21k forward pass returned no last_hidden_state tensor.");
  }

  // Unpack [1, 197, 768] -> index 0 ([CLS]) + indices 1..196 (14x14 patches, 0 registers) + real nanCount
  const unpacked = unpackVitHiddenState(lhs.data, lhs.dims);
  const ms = Math.round(performance.now() - t0);

  const payload = {
    type: "features",
    id,
    dims: unpacked.dims,
    seqLen: unpacked.seqLen,
    hidden: unpacked.hidden,
    patchStart: unpacked.patchStart,
    numRegisters: unpacked.numRegisters,
    gridSize: unpacked.gridSize,
    numPatches: unpacked.numPatches,
    nanCount: unpacked.nanCount,
    clsNorm: unpacked.clsNorm,
    clsUnit: unpacked.clsUnit,
    meanPatchUnit: unpacked.meanPatchUnit,
    fusedUnit: unpacked.fusedUnit,
    patchNorms: unpacked.patchNorms,
    patchCosToCls: unpacked.patchCosToCls,
    ms,
    device: DEVICE,
    dtype: DTYPE,
    dtypeLabel: "q8 (WASM)",
    sizeMB: WASM_SIZE_MB,
  };

  const transfers = [
    unpacked.clsUnit.buffer,
    unpacked.meanPatchUnit.buffer,
    unpacked.fusedUnit.buffer,
    unpacked.patchNorms.buffer,
    unpacked.patchCosToCls.buffer,
  ];

  if (includePatches) {
    payload.patchUnitFlat = unpacked.patchUnitFlat;
    transfers.push(unpacked.patchUnitFlat.buffer);
  }

  post(payload, transfers);
}

self.addEventListener("message", async (e) => {
  const data = e.data || {};
  const { type } = data;
  try {
    if (type === "load") {
      const reqDisposeEpoch = disposeEpoch;
      await enqueueOp(() =>
        ensureLoaded({
          emitReady: true,
          loadId: data.loadId ?? null,
          reqDisposeEpoch,
        })
      );
    } else if (type === "extract") {
      const reqDisposeEpoch = disposeEpoch;
      await enqueueOp(() => extractFeatures(data, reqDisposeEpoch));
    } else if (type === "dispose") {
      // Single synchronous disposeEpoch + loadEpoch increment inside type === "dispose" ONLY.
      disposeEpoch += 1;
      loadEpoch += 1;
      await enqueueOp(async () => {
        await disposeLoaded();
        post({ type: "disposed" });
      });
    }
  } catch (err) {
    if (err?.cancelledByEpoch) return;
    post({
      type: "error",
      id: data.id ?? null,
      loadId: data.loadId ?? null,
      message: String(err?.message || err),
    });
  }
});
