// Meta DINOv2 Small Web Worker — dedicated Stage 2 paired worker for the Generational
// Vision Bench on models/dinov3-vits16/multi-model/ comparing DINOv3 (4 register tokens +
// axial RoPE) against register-free DINOv2 Small (0 registers, famous high-norm background spikes).
//
// Upstream: facebook/dinov2-small (Apache-2.0)
// ONNX:     Xenova/dinov2-small
// Arch:     Dinov2Model (12 layers, 384-d, patch 14, 224x224 center crop -> [1, 257, 384] = [CLS] + 16x16 patches)
// Runtime:  @huggingface/transformers@4.3.0 local worker escape hatch
// Backend:  CPU WASM q8 (24.45 MB)

import {
  DINOV2_NUM_REGISTERS,
  DINOV2_WASM_DTYPE,
  DINOV2_WASM_SIZE_MB,
  unpackHiddenState,
} from "./dinov3-core.mjs";

const TRANSFORMERS_URL = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.0";

let mod = null;
let processor = null;
let model = null;
let loadingPromise = null;
let loadEpoch = 0;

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

async function disposeLoaded() {
  loadEpoch += 1;
  loadingPromise = null;
  const prevModel = model;
  model = null;
  processor = null;
  try {
    await prevModel?.dispose?.();
  } catch { /* ignore */ }
}

async function ensureLoaded({ emitReady = true } = {}) {
  if (loadingPromise) {
    await loadingPromise;
    if (emitReady && model && processor) {
      post({
        type: "ready",
        device: "wasm",
        dtype: DINOV2_WASM_DTYPE,
        dtypeLabel: "q8 (WASM)",
        sizeMB: DINOV2_WASM_SIZE_MB,
      });
    }
    return;
  }

  if (model && processor) {
    if (emitReady) {
      post({
        type: "ready",
        device: "wasm",
        dtype: DINOV2_WASM_DTYPE,
        dtypeLabel: "q8 (WASM)",
        sizeMB: DINOV2_WASM_SIZE_MB,
      });
    }
    return;
  }

  const myEpoch = ++loadEpoch;
  const task = (async () => {
    if (!mod) {
      mod = await import(TRANSFORMERS_URL);
    }
    if (myEpoch !== loadEpoch) {
      throw makeCancelError("DINOv2 load cancelled by dispose");
    }
    const { AutoImageProcessor, AutoModel, env } = mod;
    env.allowLocalModels = false;

    const loadedProcessor = await AutoImageProcessor.from_pretrained(
      "Xenova/dinov2-small",
      {
        progress_callback: postProgress,
      },
    );
    if (myEpoch !== loadEpoch) {
      throw makeCancelError("DINOv2 load cancelled by dispose");
    }

    const loadedModel = await AutoModel.from_pretrained(
      "Xenova/dinov2-small",
      {
        device: "wasm",
        dtype: DINOV2_WASM_DTYPE,
        progress_callback: postProgress,
      },
    );
    if (myEpoch !== loadEpoch) {
      try {
        await loadedModel?.dispose?.();
      } catch { /* ignore */ }
      throw makeCancelError("DINOv2 load cancelled by dispose");
    }

    processor = loadedProcessor;
    model = loadedModel;
  })();

  loadingPromise = task;
  try {
    await task;
    if (emitReady && myEpoch === loadEpoch) {
      post({
        type: "ready",
        device: "wasm",
        dtype: DINOV2_WASM_DTYPE,
        dtypeLabel: "q8 (WASM)",
        sizeMB: DINOV2_WASM_SIZE_MB,
      });
    }
  } finally {
    if (loadingPromise === task) {
      loadingPromise = null;
    }
  }
}

async function extractFeatures({
  id,
  rgb = null,
  width = 0,
  height = 0,
  imageUrl = null,
  includePatches = false,
}) {
  if (!model || !processor) {
    await ensureLoaded({ emitReady: false });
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

  const inputs = await processor(image);
  const outputs = await model(inputs);
  const lhs = outputs.last_hidden_state;
  if (!lhs || !lhs.dims || !lhs.data) {
    throw new Error("DINOv2 forward pass returned no last_hidden_state tensor.");
  }

  // Register-free DINOv2 Small: [1, 257, 384] -> index 0 ([CLS]), 0 registers, 16x16 = 256 patches.
  const unpacked = unpackHiddenState(lhs.data, lhs.dims, { numRegisters: DINOV2_NUM_REGISTERS });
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
    clsNorm: unpacked.clsNorm,
    clsUnit: unpacked.clsUnit,
    meanPatchUnit: unpacked.meanPatchUnit,
    fusedUnit: unpacked.fusedUnit,
    registerNorms: unpacked.registerNorms,
    registerCosToCls: unpacked.registerCosToCls,
    patchNorms: unpacked.patchNorms,
    patchCosToCls: unpacked.patchCosToCls,
    ms,
    device: "wasm",
    dtype: DINOV2_WASM_DTYPE,
    dtypeLabel: "q8 (WASM)",
    sizeMB: DINOV2_WASM_SIZE_MB,
  };

  const transfers = [
    unpacked.clsUnit.buffer,
    unpacked.meanPatchUnit.buffer,
    unpacked.fusedUnit.buffer,
    unpacked.registerNorms.buffer,
    unpacked.registerCosToCls.buffer,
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
      await enqueueOp(() => ensureLoaded({ emitReady: true }));
    } else if (type === "extract") {
      await enqueueOp(() => extractFeatures(data));
    } else if (type === "dispose") {
      loadEpoch += 1;
      await enqueueOp(async () => {
        await disposeLoaded();
        post({ type: "disposed" });
      });
    }
  } catch (err) {
    if (err?.cancelledByEpoch) return;
    post({ type: "error", id: data.id ?? null, message: String(err?.message || err) });
  }
});

import "../../lib/cos-worker-bridge.mjs";
