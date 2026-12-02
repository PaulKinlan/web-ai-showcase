// Meta DINOv3 ViT-S/16 Web Worker — off-main-thread self-supervised dense vision
// feature extraction (12-layer ViT-S/16, 384-d, 2D axial RoPE, 4 register tokens).
//
// Upstream: facebook/dinov3-vits16-pretrain-lvd1689m (DINOv3 License — custom Meta license, Aug 14 2025)
// ONNX:     onnx-community/dinov3-vits16-pretrain-lvd1689m-ONNX
// Arch:     DINOv3ViTModel (dinov3_vit, 224x224, patch 16 -> [1, 201, 384] = [CLS] + 4 registers + 14x14 patches)
// Runtime:  @huggingface/transformers@4.3.0 local worker escape hatch (required for .onnx_data sidecars)
// Backend:  Auto WebGPU q4 (14.83 MB) when GPU available with CPU WASM q8 (21.94 MB) universal fallback.

import {
  NUM_REGISTERS,
  selectBackendConfig,
  unpackHiddenState,
} from "./dinov3-core.mjs";

const TRANSFORMERS_URL = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.0";

let mod = null;
let processor = null;
let model = null;
let activeConfig = null;
let activeRequestedBackend = null;
let lastGpu = null;
let loadingPromise = null;
let loadingBackend = null;
let loadEpoch = 0;

// Strictly FIFO serialization of all ONNX Runtime model operations (load, extract, dispose).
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

async function probeGPU() {
  if (typeof navigator === "undefined" || !("gpu" in navigator)) {
    return { hasWebGPU: false, detail: "navigator.gpu unavailable" };
  }
  try {
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) {
      return { hasWebGPU: false, detail: "No WebGPU adapter returned" };
    }
    return { hasWebGPU: true, detail: "WebGPU adapter available" };
  } catch (err) {
    return { hasWebGPU: false, detail: String(err?.message || err) };
  }
}

async function releaseCurrentModelOnly() {
  const prevModel = model;
  model = null;
  processor = null;
  activeConfig = null;
  activeRequestedBackend = null;
  try {
    await prevModel?.dispose?.();
  } catch { /* ignore */ }
}

async function disposeLoaded() {
  loadEpoch += 1;
  loadingPromise = null;
  loadingBackend = null;
  await releaseCurrentModelOnly();
}

async function ensureLoaded(preferredBackend = "auto", { emitReady = true, loadId = null } = {}) {
  const reqBackend = String(preferredBackend || "auto").toLowerCase();

  // Synchronous coalescing before any await.
  if (loadingPromise && loadingBackend === reqBackend) {
    const res = await loadingPromise;
    if (emitReady && model && processor && activeConfig) {
      post({ type: "ready", ...activeConfig, gpu: res.gpu, loadId });
    }
    return activeConfig;
  }

  // Fast synchronous reuse when the requested backend is already resident.
  if (
    model &&
    processor &&
    activeConfig &&
    (reqBackend === activeRequestedBackend ||
      (reqBackend === "wasm" && activeConfig.device === "wasm") ||
      (reqBackend === "webgpu" && activeConfig.device === "webgpu"))
  ) {
    if (emitReady) post({ type: "ready", ...activeConfig, gpu: lastGpu, loadId });
    return activeConfig;
  }

  // Assign epoch, loadingBackend, and loadingPromise synchronously BEFORE any await (including probeGPU).
  const myEpoch = ++loadEpoch;
  loadingBackend = reqBackend;

  const task = (async () => {
    const gpu = await probeGPU();
    if (myEpoch !== loadEpoch) {
      throw makeCancelError("DINOv3 load cancelled by dispose or newer load");
    }

    const target = selectBackendConfig({
      preferredBackend: reqBackend,
      hasWebGPU: gpu.hasWebGPU,
    });
    if (target.unsupported) {
      throw new Error(`WebGPU q4 requested, but ${gpu.detail}. Switch backend to Auto or CPU WASM q8.`);
    }

    // Reuse resident model cleanly when Auto resolves to the already-loaded device.
    if (model && processor && activeConfig && activeConfig.device === target.device) {
      activeRequestedBackend = reqBackend;
      lastGpu = gpu;
      return { config: activeConfig, gpu };
    }

    if (model || processor) {
      await releaseCurrentModelOnly();
    }
    if (myEpoch !== loadEpoch) {
      throw makeCancelError("DINOv3 load cancelled by dispose or newer load");
    }

    if (!mod) {
      mod = await import(TRANSFORMERS_URL);
    }
    if (myEpoch !== loadEpoch) {
      throw makeCancelError("DINOv3 load cancelled by dispose or newer load");
    }

    const { AutoImageProcessor, AutoModel, env } = mod;
    env.allowLocalModels = false;

    const loadedProcessor = await AutoImageProcessor.from_pretrained(
      "onnx-community/dinov3-vits16-pretrain-lvd1689m-ONNX",
      {
        progress_callback: postProgress,
      },
    );
    if (myEpoch !== loadEpoch) {
      throw makeCancelError("DINOv3 load cancelled by dispose or newer load");
    }

    let chosen = target;
    let loadedModel;
    try {
      loadedModel = await AutoModel.from_pretrained(
        "onnx-community/dinov3-vits16-pretrain-lvd1689m-ONNX",
        {
          device: chosen.device,
          dtype: chosen.dtype,
          progress_callback: postProgress,
        },
      );
    } catch (err) {
      if (myEpoch !== loadEpoch) {
        throw makeCancelError("DINOv3 load cancelled by dispose or newer load");
      }
      if (chosen.device === "webgpu" && reqBackend === "auto") {
        post({
          type: "progress",
          p: { status: "initiate", file: "WebGPU q4 init failed — switching to CPU WASM q8…" },
        });
        chosen = {
          ...selectBackendConfig({ preferredBackend: "wasm" }),
          reason: `webgpu-load-failed: ${String(err?.message || err).slice(0, 120)}`,
        };
        loadedModel = await AutoModel.from_pretrained(
          "onnx-community/dinov3-vits16-pretrain-lvd1689m-ONNX",
          {
            device: chosen.device,
            dtype: chosen.dtype,
            progress_callback: postProgress,
          },
        );
      } else {
        throw err;
      }
    }

    if (myEpoch !== loadEpoch) {
      try {
        await loadedModel?.dispose?.();
      } catch { /* ignore */ }
      throw makeCancelError("DINOv3 load cancelled by dispose or newer load");
    }

    processor = loadedProcessor;
    model = loadedModel;
    activeConfig = chosen;
    activeRequestedBackend = reqBackend;
    lastGpu = gpu;
    return { config: chosen, gpu };
  })();

  loadingPromise = task;
  try {
    const res = await task;
    if (emitReady && myEpoch === loadEpoch) {
      post({ type: "ready", ...res.config, gpu: res.gpu, loadId });
    }
    return res.config;
  } finally {
    if (loadingPromise === task) {
      loadingPromise = null;
      loadingBackend = null;
    }
  }
}

async function extractFeatures({
  id,
  rgb = null,
  width = 0,
  height = 0,
  imageUrl = null,
  includePatches = true,
}) {
  if (!model || !processor || !activeConfig) {
    await ensureLoaded("auto", { emitReady: false });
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
    throw new Error("DINOv3 forward pass returned no last_hidden_state tensor.");
  }

  const cfgRegs = Number.isInteger(model.config?.num_register_tokens)
    ? model.config.num_register_tokens
    : NUM_REGISTERS;

  // CRITICAL: Unpack [1, 201, 384] -> index 0 ([CLS]), indices 1..4 (4 registers),
  // and skip indices 1..4 before reshaping indices 5..200 into the 14x14 spatial patch grid.
  const unpacked = unpackHiddenState(lhs.data, lhs.dims, { numRegisters: cfgRegs });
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
    device: activeConfig.device,
    dtype: activeConfig.dtype,
    dtypeLabel: activeConfig.dtypeLabel,
    sizeMB: activeConfig.sizeMB,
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
    if (type === "probe") {
      const gpu = await probeGPU();
      const recommended = selectBackendConfig({
        preferredBackend: "auto",
        hasWebGPU: gpu.hasWebGPU,
      });
      post({ type: "probe-result", gpu, recommended });
    } else if (type === "load") {
      const reqBackend = String(data.backend || "auto").toLowerCase();
      // Synchronously invalidate any in-flight load targeting a DIFFERENT backend before enqueuing.
      if (loadingPromise && loadingBackend !== reqBackend) {
        loadEpoch += 1;
      }
      await enqueueOp(() =>
        ensureLoaded(reqBackend, { emitReady: true, loadId: data.loadId ?? null }),
      );
    } else if (type === "extract") {
      await enqueueOp(() => extractFeatures(data));
    } else if (type === "dispose") {
      // Immediately invalidate any in-flight load before enqueuing genuine ORT session disposal.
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
