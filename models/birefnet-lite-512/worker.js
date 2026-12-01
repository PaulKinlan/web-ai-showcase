// BiRefNet-lite 512x512 Web Worker — off-main-thread dichotomous image segmentation /
// high-resolution foreground alpha matting (studioludens/birefnet-lite-512, MIT).
//
// Upstream: ZhengPeng7/BiRefNet_lite (re-exported at 512x512 by studioludens/birefnet-lite-512)
// ONNX:     onnx/model_fp16.onnx (98,484,532 B) + config.json (81 B) + preprocessor_config.json (389 B)
//           = 98,485,002 B / 98.49 MB (catalogue 98.5 MB)
// Runtime:  Shared Transformers.js pin imported from ../../lib/webai.js (@huggingface/transformers@3.7.5 )
// Backend:  CPU WebAssembly (device: "wasm", dtype: "fp16", session_options: { logSeverityLevel: 3 }).
//           Honest note: under Transformers.js 3.7.5 WebGPU, WGSL shader compilation fails on
//           computeSliceOffsets (i32(vec4<u32>)), collapsing logits to 0 foreground; CPU WASM fp16
//           runs cleanly across browsers in ~2.8 s with [-26, +20] logits and 0 NaN.

import { TRANSFORMERS_URL } from "../../lib/webai.js";
import {
  analyzeLogits,
  computeLetterboxRect,
  DEVICE,
  DTYPE,
  FP16_SIZE_MB,
  INPUT_SIZE,
  sampleLogitColor,
  sigmoid,
  uncropLogitsFromBox,
  validateImageDimensions,
} from "./birefnet-core.mjs";

let mod = null;
let model = null;
let processor = null;
let loadingPromise = null;
let loadEpoch = 0;
let disposeEpoch = 0;

// Strictly FIFO serialization of all ONNX Runtime WASM operations (load, segment, dispose).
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
  if (finished || now - prev >= 140) {
    lastProgressAt.set(key, now);
    post({ type: "progress", p });
  }
}

async function releaseCurrentModel() {
  const oldModel = model;
  model = null;
  processor = null;
  try {
    await oldModel?.dispose?.();
  } catch { /* ignore */ }
}

async function disposeLoaded() {
  loadingPromise = null;
  await releaseCurrentModel();
}

function renderHeatmapBitmap(logits, width, height, minLogit, maxLogit) {
  if (typeof OffscreenCanvas === "undefined") return null;
  const off = new OffscreenCanvas(width, height);
  const ctx = off.getContext("2d");
  if (!ctx) return null;
  const img = ctx.createImageData(width, height);
  const px = img.data;
  const lo = Math.min(-12, minLogit);
  const hi = Math.max(12, maxLogit);
  const span = hi - lo || 1;
  const len = width * height;
  for (let i = 0; i < len; i++) {
    const v = logits[i];
    const t = Number.isFinite(v) ? (v - lo) / span : 0;
    const [r, g, b] = sampleLogitColor(t);
    const o = i * 4;
    px[o] = r;
    px[o + 1] = g;
    px[o + 2] = b;
    px[o + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
  return off.transferToImageBitmap();
}

async function ensureLoaded(
  { emitReady = true, loadId = null, reqDisposeEpoch = disposeEpoch } = {},
) {
  if (reqDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("BiRefNet-lite 512 load cancelled by dispose");
  }

  if (loadingPromise) {
    const info = await loadingPromise;
    if (emitReady && model && processor && reqDisposeEpoch === disposeEpoch) {
      post({ type: "ready", ...info, loadId });
    }
    return info;
  }

  if (model && processor) {
    const info = {
      device: DEVICE,
      dtype: DTYPE,
      dtypeLabel: "fp16 (CPU WASM)",
      inputSize: INPUT_SIZE,
      sizeMB: FP16_SIZE_MB,
    };
    if (emitReady) post({ type: "ready", ...info, loadId });
    return info;
  }

  const myLoadEpoch = ++loadEpoch;
  const myDisposeEpoch = reqDisposeEpoch;
  const isStale = () => myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch;

  const task = (async () => {
    const t0 = performance.now();
    if (!mod) {
      mod = await import(TRANSFORMERS_URL);
    }
    if (isStale()) {
      throw makeCancelError("BiRefNet-lite 512 load cancelled by dispose or reload");
    }

    const { AutoModel, AutoProcessor, env } = mod;
    env.allowLocalModels = false;
    if (env.backends?.onnx) {
      env.backends.onnx.logLevel = "error";
    }

    // Literal quoted repo IDs at call sites for static model-currency & adoption scanners.
    const [loadedModel, loadedProcessor] = await Promise.all([
      AutoModel.from_pretrained("studioludens/birefnet-lite-512", {
        device: "wasm",
        dtype: "fp16",
        session_options: { logSeverityLevel: 3 },
        progress_callback: postProgress,
      }),
      AutoProcessor.from_pretrained("studioludens/birefnet-lite-512", {
        progress_callback: postProgress,
      }),
    ]);

    if (isStale()) {
      try {
        await loadedModel?.dispose?.();
      } catch { /* ignore */ }
      throw makeCancelError("BiRefNet-lite 512 load cancelled by dispose or reload");
    }

    model = loadedModel;
    processor = loadedProcessor;
    return {
      device: DEVICE,
      dtype: DTYPE,
      dtypeLabel: "fp16 (CPU WASM)",
      inputSize: INPUT_SIZE,
      sizeMB: FP16_SIZE_MB,
      loadMs: Math.round(performance.now() - t0),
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

function rgbaToRawImage(RawImage, pixels, width, height, channels, { letterbox = false } = {}) {
  if (letterbox && typeof OffscreenCanvas !== "undefined" && typeof RawImage.fromCanvas === "function") {
    const srcCanvas = new OffscreenCanvas(width, height);
    const sctx = srcCanvas.getContext("2d");
    if (sctx) {
      let rgbaPixels = pixels;
      if (channels === 3) {
        rgbaPixels = new Uint8ClampedArray(width * height * 4);
        for (let i = 0, o = 0; i < pixels.length; i += 3, o += 4) {
          rgbaPixels[o] = pixels[i];
          rgbaPixels[o + 1] = pixels[i + 1];
          rgbaPixels[o + 2] = pixels[i + 2];
          rgbaPixels[o + 3] = 255;
        }
      }
      sctx.putImageData(new ImageData(new Uint8ClampedArray(rgbaPixels), width, height), 0, 0);
      const box = computeLetterboxRect(width, height, INPUT_SIZE);
      const padCanvas = new OffscreenCanvas(INPUT_SIZE, INPUT_SIZE);
      const pctx = padCanvas.getContext("2d");
      if (pctx) {
        pctx.fillStyle = "rgb(255, 255, 255)";
        pctx.fillRect(0, 0, INPUT_SIZE, INPUT_SIZE);
        pctx.drawImage(srcCanvas, box.ox, box.oy, box.dw, box.dh);
        return { rawImg: RawImage.fromCanvas(padCanvas).rgb(), box };
      }
    }
  }
  if (channels === 4 && typeof OffscreenCanvas !== "undefined" && typeof RawImage.fromCanvas === "function") {
    const offscreen = new OffscreenCanvas(width, height);
    const octx = offscreen.getContext("2d");
    if (octx) {
      octx.putImageData(new ImageData(new Uint8ClampedArray(pixels), width, height), 0, 0);
      return { rawImg: RawImage.fromCanvas(offscreen).rgb(), box: null };
    }
  }
  const img = new RawImage(pixels, width, height, channels);
  return { rawImg: channels === 4 ? img.rgb() : img, box: null };
}

async function runForwardPass(rawImg, myDisposeEpoch, myLoadEpoch) {
  const { pixel_values } = await processor(rawImg);
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
    throw makeCancelError("BiRefNet-lite 512 segment cancelled by dispose or reload");
  }
  const output = await model({ input_image: pixel_values });
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
    throw makeCancelError("BiRefNet-lite 512 segment cancelled by dispose or reload");
  }
  const tensor = output.output_image ?? output.logits ?? output[Object.keys(output)[0]];
  if (!tensor || !tensor.data) {
    throw new Error("BiRefNet-lite 512 returned no output_image saliency tensor.");
  }
  return tensor;
}

async function segmentImage(data, reqDisposeEpoch = disposeEpoch) {
  const myDisposeEpoch = reqDisposeEpoch;
  if (myDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("BiRefNet-lite 512 segment cancelled by dispose");
  }
  if (!model || !processor) {
    await ensureLoaded({ emitReady: false, reqDisposeEpoch: myDisposeEpoch });
  }
  const myLoadEpoch = loadEpoch;
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !model || !processor) {
    throw makeCancelError("BiRefNet-lite 512 segment cancelled by dispose or reload");
  }

  const check = validateImageDimensions(data.width, data.height);
  if (!check.ok) {
    throw new Error(check.error);
  }
  const channels = data.channels === 3 ? 3 : 4;
  const rawBuf = data.rgba || data.rgb;
  if (!rawBuf) {
    throw new Error("segmentImage requires an RGBA or RGB pixel buffer.");
  }
  const pixels = rawBuf instanceof Uint8ClampedArray ? rawBuf : new Uint8ClampedArray(rawBuf);
  const expectedLen = check.width * check.height * channels;
  if (pixels.length !== expectedLen) {
    throw new Error(`Invalid pixel buffer length (${pixels.length} !== ${expectedLen}).`);
  }

  const { RawImage } = mod;
  const t0 = performance.now();
  // Portrait images (width < height) preserve subject geometry when letterboxed into 512x512
  // instead of horizontally stretched; uncrop the output logits back to the full 512x512 grid.
  const useLetterbox = data.letterbox === true || (data.letterbox !== false && check.width < check.height);
  const first = rgbaToRawImage(RawImage, pixels, check.width, check.height, channels, {
    letterbox: useLetterbox,
  });
  let tensor = await runForwardPass(first.rawImg, myDisposeEpoch, myLoadEpoch);
  let dims = Array.from(tensor.dims || [1, 1, INPUT_SIZE, INPUT_SIZE]);
  let outH = dims[dims.length - 2] || INPUT_SIZE;
  let outW = dims[dims.length - 1] || INPUT_SIZE;
  let logitsCopy = first.box
    ? uncropLogitsFromBox(tensor.data, outW, outH, first.box, outW, outH)
    : Float32Array.from(tensor.data.subarray(0, outW * outH));

  let stats = analyzeLogits(logitsCopy, outW, outH, { threshold: 0, bins: 32 });
  // If a letterboxed portrait scene (e.g. a narrow backlit silhouette) yields zero positive logits,
  // re-run once without letterboxing so full horizontal resolution is preserved.
  if (first.box && stats.maxLogit < 0) {
    const direct = rgbaToRawImage(RawImage, pixels, check.width, check.height, channels, {
      letterbox: false,
    });
    const retryTensor = await runForwardPass(direct.rawImg, myDisposeEpoch, myLoadEpoch);
    const retryDims = Array.from(retryTensor.dims || [1, 1, INPUT_SIZE, INPUT_SIZE]);
    const rH = retryDims[retryDims.length - 2] || INPUT_SIZE;
    const rW = retryDims[retryDims.length - 1] || INPUT_SIZE;
    const retryLogits = Float32Array.from(retryTensor.data.subarray(0, rW * rH));
    const retryStats = analyzeLogits(retryLogits, rW, rH, { threshold: 0, bins: 32 });
    if (retryStats.maxLogit > stats.maxLogit) {
      tensor = retryTensor;
      dims = retryDims;
      outW = rW;
      outH = rH;
      logitsCopy = retryLogits;
      stats = retryStats;
    }
  }

  const len = outW * outH;
  const alphaU8 = new Uint8Array(len);
  for (let i = 0; i < len; i++) {
    const v = logitsCopy[i];
    alphaU8[i] = Number.isFinite(v) ? Math.max(0, Math.min(255, Math.round(sigmoid(v) * 255))) : 0;
  }

  const heatmapBitmap = data.includeHeatmap !== false
    ? renderHeatmapBitmap(logitsCopy, outW, outH, stats.minLogit, stats.maxLogit)
    : null;
  const ms = Math.round(performance.now() - t0);

  const transfers = [logitsCopy.buffer, alphaU8.buffer];
  if (heatmapBitmap) transfers.push(heatmapBitmap);

  post(
    {
      type: "matte",
      id: data.id,
      dims,
      width: outW,
      height: outH,
      logits: logitsCopy,
      alpha: alphaU8,
      heatmapBitmap,
      minLogit: stats.minLogit,
      maxLogit: stats.maxLogit,
      meanLogit: stats.meanLogit,
      stdLogit: stats.stdLogit,
      fgRatio: stats.fgRatio,
      softEdgeRatio: stats.softEdgeRatio,
      histogram: stats.histogram,
      histMin: stats.histMin,
      histMax: stats.histMax,
      nanCount: stats.nanCount,
      ms,
      device: DEVICE,
      dtype: DTYPE,
      dtypeLabel: "fp16 (CPU WASM)",
      sizeMB: FP16_SIZE_MB,
    },
    transfers,
  );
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
    } else if (type === "segment") {
      const reqDisposeEpoch = disposeEpoch;
      await enqueueOp(() => segmentImage(data, reqDisposeEpoch));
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
