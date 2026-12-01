// Primary 4× Super-Resolution Web Worker — Xenova/4x_APISR_GRL_GAN_generator-onnx (GPL-3.0)
//
// Model:   Xenova/4x_APISR_GRL_GAN_generator-onnx (rev 5e55535f, model_type: swin2sr, 6.49 MB fp32)
//          Upstream: Kiteretsu77/APISR (CVPR 2024) — GPL-3.0 license.
// Runtime: Shared Transformers.js 3.7.5 pin imported from ../../lib/webai.js (zero local pin override).
// Backend: CPU WebAssembly (device: "wasm", dtype: "fp32", logSeverityLevel: 3).
//          Stage 0 live Chrome CPU WASM verification proved onnx/model.onnx (6.49 MB fp32, matching the
//          official HF README) runs in ~803 ms for 96x72 -> 384x288 with 0 NaN and 0 console errors,
//          whereas int8/q4f16 lack ConvInteger(10) on 3.7.5 WASM and fp16/q4/bnb4 abort on CPU EP.
// Tiling:  Splits arbitrarily sized inputs into overlapping tiles (default 96x96 + 8 px border) and
//          strictly crops Swin2SR pad_size=4 extra right/bottom padding so output is EXACT 4W x 4H.

import { TRANSFORMERS_URL } from "../../lib/webai.js";
import {
  blitTileCore,
  computeDetailGainRgba,
  computeRestorationMetrics,
  DEFAULT_TILE_OVERLAP,
  DEFAULT_TILE_SIZE,
  planTiles,
  SCALE_FACTOR,
} from "./upscale-core.mjs";

let upscalerPipe = null;
let RawImageCtor = null;
let loadPromise = null;
let loadEpoch = 0;
let activeCancelId = null;

let opQueue = Promise.resolve();
function enqueueOp(fn) {
  const next = opQueue.then(fn, fn);
  opQueue = next.catch(() => {});
  return next;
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
  if (finished || now - prev >= 100) {
    lastProgressAt.set(key, now);
    post({ type: "progress", p });
  }
}

async function releaseCurrentModel() {
  const oldPipe = upscalerPipe;
  upscalerPipe = null;
  try {
    await oldPipe?.dispose?.();
  } catch {
    // Ignore dispose teardown error.
  }
}

export async function ensureLoaded({ emitReady = true } = {}) {
  if (upscalerPipe && RawImageCtor) {
    if (emitReady) {
      post({ type: "ready", device: "wasm", dtype: "fp32", scale: SCALE_FACTOR });
    }
    return { pipe: upscalerPipe, RawImage: RawImageCtor };
  }
  if (loadPromise) {
    const loaded = await loadPromise;
    if (emitReady && upscalerPipe) {
      post({ type: "ready", device: "wasm", dtype: "fp32", scale: SCALE_FACTOR });
    }
    return loaded;
  }

  const myEpoch = ++loadEpoch;
  const task = (async () => {
    const t0 = performance.now();
    const mod = await import(TRANSFORMERS_URL);
    if (myEpoch !== loadEpoch) {
      const err = new Error("4× APISR load cancelled by dispose");
      err.cancelledByEpoch = true;
      throw err;
    }

    const { pipeline, RawImage, env } = mod;
    env.allowLocalModels = false;
    if (env.backends?.onnx) {
      env.backends.onnx.logLevel = "error";
    }

    // Literal quoted model ID for static download-adoption & model-currency gates.
    const pipe = await pipeline("image-to-image", "Xenova/4x_APISR_GRL_GAN_generator-onnx", {
      device: "wasm",
      dtype: "fp32",
      session_options: { logSeverityLevel: 3 },
      progress_callback: postProgress,
    });

    if (myEpoch !== loadEpoch) {
      try {
        await pipe?.dispose?.();
      } catch {
        // Ignore stale pipeline disposal.
      }
      const err = new Error("4× APISR load cancelled by dispose");
      err.cancelledByEpoch = true;
      throw err;
    }

    upscalerPipe = pipe;
    RawImageCtor = RawImage;
    return { pipe, RawImage, loadMs: Math.round(performance.now() - t0) };
  })();

  loadPromise = task;
  try {
    const loaded = await task;
    if (emitReady) {
      post({
        type: "ready",
        device: "wasm",
        dtype: "fp32",
        scale: SCALE_FACTOR,
        loadMs: loaded.loadMs,
      });
    }
    return loaded;
  } finally {
    if (loadPromise === task) loadPromise = null;
  }
}

function extractRgbTile(rgba, fullW, sx, sy, tw, th) {
  const rgb = new Uint8ClampedArray(tw * th * 3);
  for (let y = 0; y < th; y++) {
    const srcRow = (sy + y) * fullW + sx;
    const dstRow = y * tw;
    for (let x = 0; x < tw; x++) {
      const si = (srcRow + x) * 4;
      const di = (dstRow + x) * 3;
      rgb[di] = rgba[si];
      rgb[di + 1] = rgba[si + 1];
      rgb[di + 2] = rgba[si + 2];
    }
  }
  return rgb;
}

async function runTiledUpscale(msg) {
  const { id, bitmap, refBitmap = null, opts = {} } = msg;
  const myEpoch = loadEpoch;
  try {
    const { pipe, RawImage } = await ensureLoaded({ emitReady: false });
    if (myEpoch !== loadEpoch || activeCancelId === id) {
      post({ type: "cancelled", id });
      return;
    }

    const inW = bitmap.width;
    const inH = bitmap.height;
    const tileSize = opts.tileSize || DEFAULT_TILE_SIZE;
    const overlap = opts.overlap ?? DEFAULT_TILE_OVERLAP;
    const plan = planTiles(inW, inH, tileSize, overlap);
    const { outW, outH, tiles } = plan;

    // Decode input pixels off the main thread
    const inCanvas = new OffscreenCanvas(inW, inH);
    const inCtx = inCanvas.getContext("2d", { willReadFrequently: true });
    inCtx.drawImage(bitmap, 0, 0);
    const inRgba = inCtx.getImageData(0, 0, inW, inH).data;

    // Build honest 4× bicubic baseline off the main thread
    const bicCanvas = new OffscreenCanvas(outW, outH);
    const bicCtx = bicCanvas.getContext("2d", { willReadFrequently: true });
    bicCtx.imageSmoothingEnabled = true;
    bicCtx.imageSmoothingQuality = "high";
    bicCtx.drawImage(bitmap, 0, 0, inW, inH, 0, 0, outW, outH);
    const bicRgba = new Uint8ClampedArray(bicCtx.getImageData(0, 0, outW, outH).data);
    bitmap.close?.();

    // Decode optional clean reference for honest PSNR / SSIM metrics
    let refRgba = null;
    if (refBitmap) {
      const refCanvas = new OffscreenCanvas(outW, outH);
      const refCtx = refCanvas.getContext("2d", { willReadFrequently: true });
      refCtx.imageSmoothingEnabled = true;
      refCtx.imageSmoothingQuality = "high";
      refCtx.drawImage(refBitmap, 0, 0, refBitmap.width, refBitmap.height, 0, 0, outW, outH);
      refRgba = new Uint8ClampedArray(refCtx.getImageData(0, 0, outW, outH).data);
      refBitmap.close?.();
    }

    const outRgba = new Uint8ClampedArray(outW * outH * 4);
    let totalNan = 0;
    const t0 = performance.now();

    for (let i = 0; i < tiles.length; i++) {
      if (myEpoch !== loadEpoch || activeCancelId === id) {
        post({ type: "cancelled", id });
        return;
      }
      const tile = tiles[i];
      const rgb = extractRgbTile(inRgba, inW, tile.sx, tile.sy, tile.tw, tile.th);
      const rawIn = new RawImage(rgb, tile.tw, tile.th, 3);
      const tt = performance.now();
      const rawOut = await pipe(rawIn);
      const tileMs = Math.round(performance.now() - tt);

      if (myEpoch !== loadEpoch || activeCancelId === id) {
        post({ type: "cancelled", id });
        return;
      }

      totalNan += blitTileCore(outRgba, outW, rawOut.data, rawOut.width, rawOut.channels, tile);

      post({
        type: "tileProgress",
        id,
        done: i + 1,
        total: tiles.length,
        tileMs,
        col: tile.col,
        row: tile.row,
        cols: plan.cols,
        rows: plan.rows,
      });
    }

    const infMs = Math.round(performance.now() - t0);
    const detail = computeDetailGainRgba(bicRgba, outRgba, outW, outH);
    const metrics = computeRestorationMetrics({
      bicubicRgba: bicRgba,
      neuralRgba: outRgba,
      refRgba,
      width: outW,
      height: outH,
    });
    metrics.nanCount += totalNan;

    const outCanvas = new OffscreenCanvas(outW, outH);
    outCanvas.getContext("2d").putImageData(new ImageData(outRgba, outW, outH), 0, 0);
    const outBmp = outCanvas.transferToImageBitmap();

    const bicOutCanvas = new OffscreenCanvas(outW, outH);
    bicOutCanvas.getContext("2d").putImageData(new ImageData(bicRgba, outW, outH), 0, 0);
    const bicBmp = bicOutCanvas.transferToImageBitmap();

    const deltaCanvas = new OffscreenCanvas(outW, outH);
    deltaCanvas.getContext("2d").putImageData(new ImageData(detail.rgba, outW, outH), 0, 0);
    const deltaBmp = deltaCanvas.transferToImageBitmap();

    const ms = Math.round(performance.now() - t0);
    post(
      {
        type: "result",
        id,
        outBmp,
        bicBmp,
        deltaBmp,
        inW,
        inH,
        outW,
        outH,
        scale: SCALE_FACTOR,
        cols: plan.cols,
        rows: plan.rows,
        tilesCompleted: tiles.length,
        meanAbsDelta: detail.meanAbsDelta,
        metrics,
        ms,
        infMs,
        device: "wasm",
        dtype: "fp32",
      },
      [outBmp, bicBmp, deltaBmp],
    );
  } finally {
    try {
      bitmap?.close?.();
    } catch {
      // Already closed.
    }
    try {
      refBitmap?.close?.();
    } catch {
      // Already closed.
    }
  }
}

if (typeof self !== "undefined" && typeof self.addEventListener === "function") {
  self.addEventListener("message", (e) => {
    const msg = e.data || {};
    if (msg.type === "cancel") {
      activeCancelId = msg.id ?? "__any__";
      return;
    }
    if (msg.type === "dispose") {
      loadEpoch += 1;
      activeCancelId = "__disposed__";
      void enqueueOp(async () => {
        await releaseCurrentModel();
        post({ type: "disposed" });
      });
      return;
    }
    if (msg.type === "load") {
      void enqueueOp(async () => {
        try {
          await ensureLoaded({ emitReady: true });
        } catch (err) {
          if (!err?.cancelledByEpoch) {
            post({ type: "error", message: String(err?.message || err) });
          }
        }
      });
      return;
    }
    if (msg.type === "run") {
      activeCancelId = null;
      void enqueueOp(async () => {
        try {
          await runTiledUpscale(msg);
        } catch (err) {
          if (err?.cancelledByEpoch) {
            post({ type: "cancelled", id: msg.id });
          } else {
            post({ type: "error", id: msg.id, message: String(err?.message || err) });
          }
        }
      });
    }
  });
}
