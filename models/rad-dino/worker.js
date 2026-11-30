// Microsoft RAD-DINO Web Worker — off-main-thread self-supervised thoracic radiograph feature
// extraction (Dinov2Model ViT-B/14, 768-d, 518x518 BitImageProcessor, 0 registers).
//
// Upstream: microsoft/rad-dino (MIT — research purposes only, non-clinical)
// ONNX:     onnx-community/rad-dino-ONNX (onnx/model_quantized.onnx 90,948,899 B + configs = 90.95 MB)
// Arch:     Dinov2Model (dinov2, 518x518 center crop, radiograph norm [0.5307]/[0.2583],
//           patch 14 -> [1, 1370, 768] = [CLS] + 37x37 spatial patches)
// Runtime:  Shared Transformers.js pin via ../../lib/webai.js — @huggingface/transformers@3.7.5
// Backend:  CPU WASM q8 (90.95 MB) universal execution.

import { TRANSFORMERS_URL } from "../../lib/webai.js";
import {
  computePatchPcaRgb,
  DEVICE,
  DTYPE,
  unpackRadDinoHiddenState,
  WASM_SIZE_MB,
} from "./rad-core.mjs";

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
    throw makeCancelError("RAD-DINO load cancelled by dispose");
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
      throw makeCancelError("RAD-DINO load cancelled by dispose or reload");
    }

    const { pipeline, env } = mod;
    env.allowLocalModels = false;

    const loaded = await pipeline("image-feature-extraction", "onnx-community/rad-dino-ONNX", {
      device: "wasm",
      dtype: "q8",
      progress_callback: postProgress,
    });

    if (isStale()) {
      try {
        await loaded?.dispose?.();
      } catch { /* ignore */ }
      throw makeCancelError("RAD-DINO load cancelled by dispose or reload");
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

function rgbToRawImage(RawImage, pixels, width, height) {
  if (typeof OffscreenCanvas !== "undefined" && typeof RawImage.fromCanvas === "function") {
    const offscreen = new OffscreenCanvas(width, height);
    const octx = offscreen.getContext("2d");
    if (octx) {
      const rgba = new Uint8ClampedArray(width * height * 4);
      for (let i = 0, o = 0; i < pixels.length; i += 3, o += 4) {
        rgba[o] = pixels[i];
        rgba[o + 1] = pixels[i + 1];
        rgba[o + 2] = pixels[i + 2];
        rgba[o + 3] = 255;
      }
      octx.putImageData(new ImageData(rgba, width, height), 0, 0);
      return RawImage.fromCanvas(offscreen);
    }
  }
  return new RawImage(pixels, width, height, 3);
}

async function extractFeatures(
  {
    id,
    rgb = null,
    width = 0,
    height = 0,
    includePatches = true,
    includePca = true,
  },
  reqDisposeEpoch = disposeEpoch,
) {
  const myDisposeEpoch = reqDisposeEpoch;
  if (myDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("RAD-DINO extract cancelled by dispose");
  }
  if (!pipe) {
    await ensureLoaded({ emitReady: false, reqDisposeEpoch: myDisposeEpoch });
  }
  const myLoadEpoch = loadEpoch;
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !pipe) {
    throw makeCancelError("RAD-DINO extract cancelled by dispose or reload");
  }

  const { RawImage } = mod;
  const t0 = performance.now();

  if (!rgb || width <= 0 || height <= 0) {
    throw new Error("extractFeatures requires a valid RGB pixel buffer with positive dimensions.");
  }
  const pixels = rgb instanceof Uint8ClampedArray ? rgb : new Uint8ClampedArray(rgb);
  if (pixels.length !== width * height * 3) {
    throw new Error(`Invalid RGB buffer length (${pixels.length} !== ${width * height * 3}).`);
  }

  const image = rgbToRawImage(RawImage, pixels, width, height);
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !pipe) {
    throw makeCancelError("RAD-DINO extract cancelled by dispose or reload");
  }

  const out = await pipe(image);
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
    throw makeCancelError("RAD-DINO extract cancelled by dispose or reload");
  }

  const lhs = out?.last_hidden_state ?? out;
  if (!lhs || !lhs.dims || !lhs.data) {
    throw new Error("RAD-DINO forward pass returned no hidden-state tensor.");
  }

  // Unpack [1, 1370, 768] -> index 0 ([CLS]) + indices 1..1369 (37x37 patches, 0 registers)
  const unpacked = unpackRadDinoHiddenState(lhs.data, lhs.dims);
  const pca = includePca
    ? computePatchPcaRgb(unpacked.patchUnitFlat, unpacked.numPatches, unpacked.hidden, {
      iterations: 16,
    })
    : null;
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
    clsSample: unpacked.clsSample,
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
  if (pca) {
    payload.pcaRgb = pca.rgb;
    payload.pcaPc1 = pca.pc1;
    payload.pcaVariance = pca.explainedVarianceRatios;
    transfers.push(pca.rgb.buffer, pca.pc1.buffer);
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
