// Depth Anything v2 Small Web Worker — Stage 2 monocular relative depth + off-main-thread
// depth-layered bokeh compositing for models/birefnet-lite-512/multi-model/.
//
// Upstream: depth-anything/Depth-Anything-V2-Small (Apache-2.0)
// ONNX:     onnx-community/depth-anything-v2-small -> onnx/model_quantized.onnx (27.26 MB q8 WASM)
//           Shares the exact Cache Storage entries with models/depth-anything/ on WASM.
// Runtime:  Shared Transformers.js pin imported from ../../lib/webai.js (@huggingface/transformers@3.7.5 )

import { TRANSFORMERS_URL } from "../../lib/webai.js";
import {
  composeDepthLayeredBokeh,
  DEPTH_SIZE_MB,
  resampleUint8Map,
  validateImageDimensions,
} from "./birefnet-core.mjs";

let mod = null;
let pipe = null;
let loadingPromise = null;
let loadEpoch = 0;
let disposeEpoch = 0;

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
  if (transfer && transfer.length) self.postMessage(msg, transfer);
  else self.postMessage(msg);
}

const lastProgressAt = new Map();
function postProgress(p) {
  if (!p || p.status !== "progress") {
    post({ type: "progress", p });
    return;
  }
  const key = String(p.file || p.name || "");
  const now = performance.now();
  const finished = p.total && p.loaded >= p.total;
  if (finished || now - (lastProgressAt.get(key) || 0) >= 140) {
    lastProgressAt.set(key, now);
    post({ type: "progress", p });
  }
}

// Perceptual 5-stop inferno-inspired ramp (0 = far/deep indigo, 255 = near/warm ivory).
const DEPTH_RAMP = [
  [18, 12, 54],
  [92, 24, 110],
  [186, 54, 85],
  [247, 132, 34],
  [252, 244, 166],
];

function sampleDepthColor(t) {
  const u = Math.max(0, Math.min(1, t)) * (DEPTH_RAMP.length - 1);
  const i = Math.min(DEPTH_RAMP.length - 2, Math.floor(u));
  const f = u - i;
  const a = DEPTH_RAMP[i];
  const b = DEPTH_RAMP[i + 1];
  return [
    Math.round(a[0] + (b[0] - a[0]) * f),
    Math.round(a[1] + (b[1] - a[1]) * f),
    Math.round(a[2] + (b[2] - a[2]) * f),
  ];
}

function colorizeDepthToBitmap(gray, w, h) {
  if (typeof OffscreenCanvas === "undefined") return null;
  const off = new OffscreenCanvas(w, h);
  const ctx = off.getContext("2d");
  if (!ctx) return null;
  const img = ctx.createImageData(w, h);
  const px = img.data;
  for (let i = 0; i < gray.length; i++) {
    const [r, g, b] = sampleDepthColor(gray[i] / 255);
    const o = i * 4;
    px[o] = r;
    px[o + 1] = g;
    px[o + 2] = b;
    px[o + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
  return off.transferToImageBitmap();
}

function rgbaToBitmap(rgba, w, h) {
  if (typeof OffscreenCanvas === "undefined") return null;
  const off = new OffscreenCanvas(w, h);
  const ctx = off.getContext("2d");
  if (!ctx) return null;
  ctx.putImageData(new ImageData(new Uint8ClampedArray(rgba), w, h), 0, 0);
  return off.transferToImageBitmap();
}

async function ensureLoaded(
  { emitReady = true, loadId = null, reqDisposeEpoch = disposeEpoch } = {},
) {
  if (reqDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("Depth Anything v2 Small load cancelled by dispose");
  }
  if (loadingPromise) {
    const info = await loadingPromise;
    if (emitReady && pipe && reqDisposeEpoch === disposeEpoch) {
      post({ type: "ready", ...info, loadId });
    }
    return info;
  }
  if (pipe) {
    const info = { device: "wasm", dtype: "q8", sizeMB: DEPTH_SIZE_MB };
    if (emitReady) post({ type: "ready", ...info, loadId });
    return info;
  }

  const myLoadEpoch = ++loadEpoch;
  const myDisposeEpoch = reqDisposeEpoch;
  const isStale = () => myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch;

  const task = (async () => {
    if (!mod) mod = await import(TRANSFORMERS_URL);
    if (isStale()) throw makeCancelError("Depth Anything v2 Small load cancelled by dispose");
    mod.env.allowLocalModels = false;
    const loaded = await mod.pipeline("depth-estimation", "onnx-community/depth-anything-v2-small", {
      dtype: "q8",
      device: "wasm",
      progress_callback: postProgress,
    });
    if (isStale()) {
      try {
        await loaded?.dispose?.();
      } catch { /* ignore */ }
      throw makeCancelError("Depth Anything v2 Small load cancelled by dispose");
    }
    pipe = loaded;
    return { device: "wasm", dtype: "q8", sizeMB: DEPTH_SIZE_MB };
  })();

  loadingPromise = task;
  try {
    const info = await task;
    if (emitReady && !isStale()) {
      post({ type: "ready", ...info, loadId });
    }
    return info;
  } finally {
    if (loadingPromise === task) loadingPromise = null;
  }
}

async function estimateDepth(data, reqDisposeEpoch = disposeEpoch) {
  const myDisposeEpoch = reqDisposeEpoch;
  if (myDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("Depth Anything v2 Small estimate cancelled by dispose");
  }
  if (!pipe) {
    await ensureLoaded({ emitReady: false, reqDisposeEpoch: myDisposeEpoch });
  }
  const myLoadEpoch = loadEpoch;
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !pipe) {
    throw makeCancelError("Depth Anything v2 Small estimate cancelled by dispose");
  }

  const check = validateImageDimensions(data.width, data.height);
  if (!check.ok || !data.rgb) {
    throw new Error(check.error || "Depth Anything v2 Small requires an RGB buffer.");
  }
  const pixels = data.rgb instanceof Uint8ClampedArray ? data.rgb : new Uint8ClampedArray(data.rgb);
  if (pixels.length !== check.width * check.height * 3) {
    throw new Error(`Invalid RGB buffer length (${pixels.length} !== ${check.width * check.height * 3}).`);
  }

  const input = new mod.RawImage(pixels, check.width, check.height, 3);
  const t0 = performance.now();
  const out = await pipe(input);
  const ms = Math.round(performance.now() - t0);
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
    throw makeCancelError("Depth Anything v2 Small estimate cancelled by dispose");
  }

  const depthImg = out?.depth;
  const w = Number(depthImg?.width) || check.width;
  const h = Number(depthImg?.height) || check.height;
  const ch = depthImg?.channels ?? Math.max(1, Math.floor((depthImg?.data?.length || w * h) / (w * h)));
  const gray = new Uint8Array(w * h);
  if (ch === 1 && depthImg?.data) {
    gray.set(depthImg.data.subarray(0, w * h));
  } else if (depthImg?.data) {
    for (let i = 0; i < w * h; i++) gray[i] = depthImg.data[i * ch];
  }

  let nanCount = 0;
  let rawMin = Number.POSITIVE_INFINITY;
  let rawMax = Number.NEGATIVE_INFINITY;
  const pd = out?.predicted_depth;
  const rawDims = pd?.dims ? Array.from(pd.dims) : [h, w];
  if (pd?.data) {
    for (let i = 0; i < pd.data.length; i++) {
      const v = pd.data[i];
      if (!Number.isFinite(v)) {
        nanCount += 1;
        continue;
      }
      if (v < rawMin) rawMin = v;
      if (v > rawMax) rawMax = v;
    }
  }
  if (!Number.isFinite(rawMin)) rawMin = 0;
  if (!Number.isFinite(rawMax)) rawMax = 0;

  const bitmap = colorizeDepthToBitmap(gray, w, h);
  const depthBuf = gray.buffer.slice(0);
  const transfers = bitmap ? [depthBuf, bitmap] : [depthBuf];
  post(
    {
      type: "depth",
      id: data.id,
      width: w,
      height: h,
      depth: depthBuf,
      bitmap,
      rawDims,
      rawMin: Number(rawMin.toFixed(3)),
      rawMax: Number(rawMax.toFixed(3)),
      nanCount,
      ms,
      device: "wasm",
      dtype: "q8",
      sizeMB: DEPTH_SIZE_MB,
    },
    transfers,
  );
}

function handleComposeBokeh(data) {
  const t0 = performance.now();
  const w = Math.round(Number(data.width) || 0);
  const h = Math.round(Number(data.height) || 0);
  const rgba = data.rgba instanceof Uint8ClampedArray ? data.rgba : new Uint8ClampedArray(data.rgba);
  const rawAlpha = data.alpha instanceof Uint8Array ? data.alpha : new Uint8Array(data.alpha);
  const rawDepth = data.depth instanceof Uint8Array ? data.depth : new Uint8Array(data.depth);

  const alpha = (data.alphaW === w && data.alphaH === h)
    ? rawAlpha
    : resampleUint8Map(rawAlpha, data.alphaW || w, data.alphaH || h, w, h);
  const depth = (data.depthW === w && data.depthH === h)
    ? rawDepth
    : resampleUint8Map(rawDepth, data.depthW || w, data.depthH || h, w, h);

  const composed = composeDepthLayeredBokeh(rgba, alpha, depth, w, h, data.options || {});
  const bitmap = rgbaToBitmap(composed.rgba, w, h);
  const ms = Math.round(performance.now() - t0);
  const transfers = bitmap ? [bitmap] : [composed.rgba.buffer];

  post(
    {
      type: "bokeh",
      id: data.id,
      width: w,
      height: h,
      bitmap,
      rgba: bitmap ? null : composed.rgba,
      fgMeanDepth: composed.fgMeanDepth,
      bgMeanDepth: composed.bgMeanDepth,
      depthSeparation: composed.depthSeparation,
      fgRatio: composed.fgRatio,
      ms,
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
    } else if (type === "estimate") {
      const reqDisposeEpoch = disposeEpoch;
      await enqueueOp(() => estimateDepth(data, reqDisposeEpoch));
    } else if (type === "composeBokeh") {
      handleComposeBokeh(data);
    } else if (type === "dispose") {
      // Single synchronous disposeEpoch + loadEpoch increment inside type === "dispose" ONLY.
      disposeEpoch += 1;
      loadEpoch += 1;
      await enqueueOp(async () => {
        loadingPromise = null;
        const old = pipe;
        pipe = null;
        try {
          await old?.dispose?.();
        } catch { /* ignore */ }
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
