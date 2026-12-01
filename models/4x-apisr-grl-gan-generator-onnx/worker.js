// Dedicated 4× Super-Resolution Web Worker for Xenova/4x_APISR_GRL_GAN_generator-onnx
//
// Model:    Xenova/4x_APISR_GRL_GAN_generator-onnx (rev 5e55535f, model_type: swin2sr, 6.49 MB fp32)
// Upstream: Kiteretsu77/APISR (CVPR 2024) — GNU GPL-3.0 license.
// Runtime:  Shared Transformers.js 3.7.5 pin imported from ../../lib/webai.js (zero local override).
// Backend:  CPU WebAssembly (device: "wasm", dtype: "fp32", session_options: { logSeverityLevel: 3 }).
//           Pinning fp32 (onnx/model.onnx, 6,488,522 B) is intentional: on Transformers.js 3.7.5 WASM,
//           int8/q4f16 fail with missing ConvInteger(10) and fp16/q4/bnb4 abort on CPU EP, whereas
//           fp32 runs cleanly (~450-1500 ms) with 0 NaN and 0 console errors.
// Tiling:   Splits inputs into overlapping tiles and crops Swin2SRImageProcessor pad_size=4 padding
//           via blitTileCore() so output dimensions are strictly exact 4W × 4H.

import { TRANSFORMERS_URL } from "../../lib/webai.js";
import {
  blitTileCore,
  computeDetailGainRgba,
  computeLumaHistogram,
  computeRestorationMetrics,
  DEFAULT_TILE_OVERLAP,
  DEFAULT_TILE_SIZE,
  DTYPE,
  EXACT_SIZE_MB,
  planTiles,
  resampleRgbaBicubic,
  SCALE_FACTOR,
} from "./apisr-core.mjs";

let upscalerPipe = null;
let RawImageCtor = null;
let loadPromise = null;

let loadEpoch = 0;
let disposeEpoch = 0;
let activeCancelId = null;

let opQueue = Promise.resolve();

function enqueueOp(fn) {
  const next = opQueue.then(fn, fn);
  opQueue = next.catch(() => {});
  return next;
}

function post(msg, transfer = []) {
  if (transfer && transfer.length > 0) {
    self.postMessage(msg, transfer);
  } else {
    self.postMessage(msg);
  }
}

function makeCancelledError() {
  const err = new Error("4× APISR operation cancelled by dispose/reload epoch");
  err.cancelledByEpoch = true;
  return err;
}

function assertEpoch(myLoadEpoch, myDisposeEpoch) {
  if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
    throw makeCancelledError();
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
  if (finished || now - prev >= 90) {
    lastProgressAt.set(key, now);
    post({ type: "progress", p });
  }
}

async function releaseCurrentModel() {
  const oldPipe = upscalerPipe;
  upscalerPipe = null;
  if (oldPipe) {
    try {
      await oldPipe.dispose?.();
    } catch {
      // Ignore pipeline disposal cleanup errors.
    }
  }
}

export async function ensureLoaded(reqDisposeEpoch = disposeEpoch) {
  if (reqDisposeEpoch !== disposeEpoch) throw makeCancelledError();
  if (upscalerPipe && RawImageCtor) {
    return {
      pipe: upscalerPipe,
      RawImage: RawImageCtor,
      device: "wasm",
      dtype: DTYPE,
      scale: SCALE_FACTOR,
      sizeMB: EXACT_SIZE_MB,
    };
  }
  if (loadPromise) return loadPromise;

  const myLoadEpoch = ++loadEpoch;
  const myDisposeEpoch = reqDisposeEpoch;

  const task = (async () => {
    const t0 = performance.now();
    const mod = await import(TRANSFORMERS_URL);
    assertEpoch(myLoadEpoch, myDisposeEpoch);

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

    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
      try {
        await pipe?.dispose?.();
      } catch {
        // Ignore stale pipeline disposal.
      }
      throw makeCancelledError();
    }

    upscalerPipe = pipe;
    RawImageCtor = RawImage;
    const loadMs = Math.round(performance.now() - t0);
    return {
      pipe,
      RawImage,
      device: "wasm",
      dtype: DTYPE,
      scale: SCALE_FACTOR,
      sizeMB: EXACT_SIZE_MB,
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

export async function runTiledUpscale(msg, reqDisposeEpoch = disposeEpoch) {
  const { id, rgba, width, height, refRgba = null, opts = {} } = msg;
  const loaded = await ensureLoaded(reqDisposeEpoch);
  const myLoadEpoch = loadEpoch;
  assertEpoch(myLoadEpoch, reqDisposeEpoch);
  if (activeCancelId === id || activeCancelId === "__any__") {
    post({ type: "cancelled", id });
    return;
  }

  const { pipe, RawImage } = loaded;
  const inW = Math.max(8, Math.round(width));
  const inH = Math.max(8, Math.round(height));
  const inRgba = rgba instanceof Uint8ClampedArray ? rgba : new Uint8ClampedArray(rgba);
  const tileSize = opts.tileSize ?? DEFAULT_TILE_SIZE;
  const overlap = opts.overlap ?? DEFAULT_TILE_OVERLAP;
  const plan = planTiles(inW, inH, tileSize, overlap);
  const { outW, outH, tiles } = plan;

  const t0 = performance.now();
  const bicRgba = resampleRgbaBicubic(inRgba, inW, inH, outW, outH);
  const outRgba = new Uint8ClampedArray(outW * outH * 4);
  let totalNan = 0;
  let lastRawW = 0;
  let lastRawH = 0;
  const tInfStart = performance.now();

  for (let i = 0; i < tiles.length; i++) {
    assertEpoch(myLoadEpoch, reqDisposeEpoch);
    if (activeCancelId === id || activeCancelId === "__any__") {
      post({ type: "cancelled", id });
      return;
    }

    const tile = tiles[i];
    const rgb = extractRgbTile(inRgba, inW, tile.sx, tile.sy, tile.tw, tile.th);
    const rawIn = new RawImage(rgb, tile.tw, tile.th, 3);
    const tt = performance.now();
    const rawOut = await pipe(rawIn);
    const tileMs = Math.round(performance.now() - tt);

    assertEpoch(myLoadEpoch, reqDisposeEpoch);
    if (activeCancelId === id || activeCancelId === "__any__") {
      post({ type: "cancelled", id });
      return;
    }

    lastRawW = rawOut.width;
    lastRawH = rawOut.height;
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

  const infMs = Math.round(performance.now() - tInfStart);
  const cleanRef = refRgba ? (refRgba instanceof Uint8ClampedArray ? refRgba : new Uint8ClampedArray(refRgba)) : null;
  const detail = computeDetailGainRgba(bicRgba, outRgba, outW, outH);
  const metrics = computeRestorationMetrics({
    bicubicRgba: bicRgba,
    neuralRgba: outRgba,
    refRgba: cleanRef,
    width: outW,
    height: outH,
    plan,
  });
  metrics.nanCount += totalNan;

  const histBicubic = computeLumaHistogram(bicRgba, 32);
  const histNeural = computeLumaHistogram(outRgba, 32);
  const totalMs = Math.round(performance.now() - t0);

  post(
    {
      type: "result",
      id,
      outRgba,
      bicRgba,
      deltaRgba: detail.rgba,
      histBicubic,
      histNeural,
      inW,
      inH,
      outW,
      outH,
      lastRawTileDims: [lastRawW, lastRawH],
      scale: SCALE_FACTOR,
      tileSize: plan.tileSize,
      overlap: plan.overlap,
      cols: plan.cols,
      rows: plan.rows,
      tilesCompleted: tiles.length,
      meanAbsDelta: detail.meanAbsDelta,
      metrics,
      ms: totalMs,
      infMs,
      device: "wasm",
      dtype: DTYPE,
      sizeMB: EXACT_SIZE_MB,
    },
    [outRgba.buffer, bicRgba.buffer, detail.rgba.buffer, histBicubic.buffer, histNeural.buffer],
  );
}

if (typeof self !== "undefined" && typeof self.addEventListener === "function") {
  self.addEventListener("message", (e) => {
    const msg = e.data || {};
    if (msg.type === "cancel") {
      activeCancelId = msg.id ?? "__any__";
      return;
    }
    if (msg.type === "dispose") {
      disposeEpoch += 1;
      loadEpoch += 1;
      activeCancelId = "__disposed__";
      loadPromise = null;
      void enqueueOp(async () => {
        await releaseCurrentModel();
        post({ type: "disposed", id: msg.id ?? null });
      });
      return;
    }
    if (msg.type === "load") {
      const reqDisposeEpoch = disposeEpoch;
      void enqueueOp(async () => {
        try {
          const info = await ensureLoaded(reqDisposeEpoch);
          if (reqDisposeEpoch === disposeEpoch) {
            post({
              type: "ready",
              device: info.device,
              dtype: info.dtype,
              scale: info.scale,
              sizeMB: info.sizeMB,
              loadMs: info.loadMs ?? 0,
            });
          }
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
      const reqDisposeEpoch = disposeEpoch;
      void enqueueOp(async () => {
        try {
          await runTiledUpscale(msg, reqDisposeEpoch);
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
