// Meta DINO v1 ViT-S/16 Web Worker — off-main-thread self-supervised dense vision
// feature extraction (12-layer ViT-S/16, 384-d, learned 1D positional embeddings, 0 registers).
//
// Upstream: facebook/dino-vits16 (Apache-2.0)
// ONNX:     Xenova/dino-vits16 (onnx/model_quantized.onnx, 22.70 MB = 22,701,541 B)
// Arch:     ViTModel (vit, 224x224, patch 16 -> [1, 197, 384] = [CLS] + 14x14 patches)
// Runtime:  Shared Transformers.js pin via ../../lib/webai.js (3.7.5 — zero local override)
// Backend:  CPU WASM q8 (22.70 MB) universal execution.

import { TRANSFORMERS_URL } from "../../lib/webai.js";
import { DEVICE, DTYPE, unpackDinoHiddenState, WASM_SIZE_MB } from "./dino-core.mjs";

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
    throw makeCancelError("DINO v1 ViT-S/16 load cancelled by dispose");
  }

  // Coalesce concurrent load requests synchronously before any await.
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
      throw makeCancelError("DINO v1 ViT-S/16 load cancelled by dispose or reload");
    }

    const { pipeline, env } = mod;
    env.allowLocalModels = false;

    const loaded = await pipeline("image-feature-extraction", "Xenova/dino-vits16", {
      device: "wasm",
      dtype: "q8",
      progress_callback: postProgress,
    });

    if (isStale()) {
      try {
        await loaded?.dispose?.();
      } catch { /* ignore */ }
      throw makeCancelError("DINO v1 ViT-S/16 load cancelled by dispose or reload");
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
    throw makeCancelError("DINO v1 ViT-S/16 extract cancelled by dispose");
  }
  if (!pipe) {
    await ensureLoaded({ emitReady: false, reqDisposeEpoch: myDisposeEpoch });
  }
  const myLoadEpoch = loadEpoch;
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !pipe) {
    throw makeCancelError("DINO v1 ViT-S/16 extract cancelled by dispose or reload");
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
    throw makeCancelError("DINO v1 ViT-S/16 extract cancelled by dispose or reload");
  }

  const inputs = await pipe.processor(image);
  const outputs = await pipe.model(inputs);
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
    throw makeCancelError("DINO v1 ViT-S/16 extract cancelled by dispose or reload");
  }

  const lhs = outputs.last_hidden_state;
  if (!lhs || !lhs.dims || !lhs.data) {
    throw new Error("DINO v1 ViT-S/16 forward pass returned no last_hidden_state tensor.");
  }

  // Unpack [1, 197, 384] -> index 0 ([CLS]) + indices 1..196 (14x14 patches, 0 registers) + real nanCount
  const unpacked = unpackDinoHiddenState(lhs.data, lhs.dims);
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
      // Single synchronous disposeEpoch + loadEpoch bump BEFORE enqueueOp (never double-bumped in disposeLoaded).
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
