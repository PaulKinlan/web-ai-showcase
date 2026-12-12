// Dedicated module Web Worker for Xenova/glpn-nyu (upstream vinvino02/glpn-nyu, Apache-2.0).
//
// Runtime: shared ../../lib/webai.js (Transformers.js 3.7.5 pin, CPU WASM EP, q8 ~64.8 MB).
// Protocol: ../../lib/worker-protocol.js (versioned request/response, Transferables, AbortSignal,
// latest-wins channels, and deterministic onDispose).
//
// All heavy pixel work stays off the main thread:
//   - load           : loads Xenova/glpn-nyu via loadPipeline("depth-estimation", "Xenova/glpn-nyu", ...)
//   - estimate       : runs GLPN metric depth (0-10 m), computes metric stats/histogram, and renders
//                      a colorized ImageBitmap via OffscreenCanvas (zero-copy transfer back)
//   - recolor        : re-renders metric depth with new colormap or meter clipping range off-thread
//   - synthesizeWild : computes optical metric bokeh and/or Dubois red/cyan 3D anaglyph off-thread

import { loadPipeline, TRANSFORMERS_URL } from "../../lib/webai.js";
import { serveWorker } from "../../lib/worker-protocol.js";
import {
  computeMetricStats,
  metricDepthToRgba,
  MODEL_REVISION,
  synthesizeMetricBokeh,
  synthesizeStereoAnaglyph,
} from "./glpn-core.mjs";

let pipe = null;
let RawImageCtor = null;
let activeDevice = "wasm";
let activeDtype = "q8";
let loadPromise = null;

const lastProgressAt = new Map();
function throttleProgress(onProgress, p) {
  if (!p || !onProgress) return;
  if (p.status !== "progress") {
    onProgress(p);
    return;
  }
  const key = String(p.file || p.name || "");
  const now = performance.now();
  const prev = lastProgressAt.get(key) || 0;
  const finished = p.total && p.loaded >= p.total;
  if (finished || now - prev >= 100) {
    lastProgressAt.set(key, now);
    onProgress(p);
  }
}

async function ensureLoaded(onProgress) {
  if (pipe && RawImageCtor) {
    return { device: activeDevice, dtype: activeDtype, initMs: 0, warm: true };
  }
  if (loadPromise) {
    await loadPromise;
    return { device: activeDevice, dtype: activeDtype, initMs: 0, warm: true };
  }
  const task = (async () => {
    const t0 = performance.now();
    const mod = await import(TRANSFORMERS_URL);
    if (mod.env?.backends?.onnx) {
      mod.env.backends.onnx.logSeverityLevel = 3;
    }
    RawImageCtor = mod.RawImage;
    // Literal model id at loader call site (required by portfolio acceptance static checks).
    const loaded = await loadPipeline({
      task: "depth-estimation",
      model: "Xenova/glpn-nyu",
      backend: "wasm",
      dtype: "q8",
      revision: MODEL_REVISION,
      onProgress: (p) => throttleProgress(onProgress, p),
    });
    pipe = loaded.pipe;
    activeDevice = loaded.device || "wasm";
    activeDtype = "q8";
    return {
      device: activeDevice,
      dtype: activeDtype,
      initMs: Math.round(performance.now() - t0),
      warm: false,
    };
  })();
  loadPromise = task;
  try {
    return await task;
  } finally {
    if (loadPromise === task) loadPromise = null;
  }
}

function rgbaToBitmap(rgba, width, height) {
  if (typeof OffscreenCanvas === "undefined") return null;
  const off = new OffscreenCanvas(width, height);
  const ctx = off.getContext("2d");
  if (!ctx) return null;
  const img = new ImageData(new Uint8ClampedArray(rgba.buffer, rgba.byteOffset, width * height * 4), width, height);
  ctx.putImageData(img, 0, 0);
  return off.transferToImageBitmap();
}

function throwIfAborted(signal) {
  if (signal?.aborted) {
    throw signal.reason ?? new DOMException("Aborted", "AbortError");
  }
}

serveWorker({
  methods: {
    async load(_payload, { onProgress }) {
      const info = await ensureLoaded(onProgress);
      return { result: info };
    },

    async estimate(payload, { signal, onProgress }) {
      throwIfAborted(signal);
      await ensureLoaded(onProgress);
      throwIfAborted(signal);

      const {
        rgbaBuffer,
        width,
        height,
        palette = "turbo",
        minM = null,
        maxM = null,
        invertNearWarm = true,
      } = payload;
      const rgba = new Uint8ClampedArray(rgbaBuffer);
      const raw = new RawImageCtor(rgba, width, height, 4);

      const t0 = performance.now();
      const out = await pipe(raw);
      const inferMs = Math.round(performance.now() - t0);
      throwIfAborted(signal);

      const pd = out?.predicted_depth;
      if (!pd?.data || !pd?.dims) {
        throw new Error("GLPN pipeline returned no predicted_depth tensor.");
      }

      const dims = Array.from(pd.dims);
      const outH = dims[dims.length - 2];
      const outW = dims[dims.length - 1];
      const expected = outW * outH;
      const depthM = new Float32Array(expected);
      const srcData = pd.data;
      for (let i = 0; i < expected; i++) {
        depthM[i] = Number(srcData[i]);
      }

      const stats = computeMetricStats(depthM);
      const clipMin = minM != null && Number.isFinite(minM) ? minM : Math.max(0.2, Number(stats.p05.toFixed(2)));
      const clipMax = maxM != null && Number.isFinite(maxM) ? maxM : Math.min(10, Math.max(clipMin + 0.5, Number(stats.p95.toFixed(2))));

      const colorRgba = metricDepthToRgba(depthM, outW, outH, {
        palette,
        minM: clipMin,
        maxM: clipMax,
        invertNearWarm,
      });
      const bitmap = rgbaToBitmap(colorRgba, outW, outH);

      try {
        pd.dispose?.();
      } catch { /* ignore */ }

      const depthBuf = depthM.buffer;
      if (bitmap) {
        return {
          result: {
            width: outW,
            height: outH,
            inputWidth: width,
            inputHeight: height,
            dims,
            depthBuffer: depthBuf,
            bitmap,
            rgbaBuffer: null,
            stats,
            clipMin,
            clipMax,
            ms: inferMs,
            device: activeDevice,
            dtype: activeDtype,
          },
          transfer: [depthBuf, bitmap],
        };
      }
      const rgbaOutBuf = colorRgba.buffer;
      return {
        result: {
          width: outW,
          height: outH,
          inputWidth: width,
          inputHeight: height,
          dims,
          depthBuffer: depthBuf,
          bitmap: null,
          rgbaBuffer: rgbaOutBuf,
          stats,
          clipMin,
          clipMax,
          ms: inferMs,
          device: activeDevice,
          dtype: activeDtype,
        },
        transfer: [depthBuf, rgbaOutBuf],
      };
    },

    async recolor(payload, { signal }) {
      throwIfAborted(signal);
      const { depthBuffer, width, height, palette = "turbo", minM = 0.3, maxM = 6.0, invertNearWarm = true } = payload;
      const depthM = new Float32Array(depthBuffer);
      const t0 = performance.now();
      const colorRgba = metricDepthToRgba(depthM, width, height, { palette, minM, maxM, invertNearWarm });
      const bitmap = rgbaToBitmap(colorRgba, width, height);
      const renderMs = Math.round(performance.now() - t0);
      if (bitmap) {
        return {
          result: { width, height, bitmap, rgbaBuffer: null, renderMs },
          transfer: [bitmap],
        };
      }
      return {
        result: { width, height, bitmap: null, rgbaBuffer: colorRgba.buffer, renderMs },
        transfer: [colorRgba.buffer],
      };
    },

    async synthesizeWild(payload, { signal }) {
      throwIfAborted(signal);
      const {
        srcRgbaBuffer,
        depthBuffer,
        width,
        height,
        mode = "bokeh",
        focusM = 2.0,
        aperture = 4.0,
        maxRadiusPx = 9,
        baselinePx = 12,
        anaglyphMode = "dubois",
      } = payload;
      const srcRgba = new Uint8ClampedArray(srcRgbaBuffer);
      const depthM = new Float32Array(depthBuffer);
      const t0 = performance.now();

      let outRgba;
      if (mode === "anaglyph") {
        outRgba = synthesizeStereoAnaglyph(srcRgba, depthM, width, height, {
          focusM,
          baselinePx,
          mode: anaglyphMode,
        });
      } else if (mode === "combo") {
        const blurred = synthesizeMetricBokeh(srcRgba, depthM, width, height, {
          focusM,
          aperture,
          maxRadiusPx,
        });
        throwIfAborted(signal);
        outRgba = synthesizeStereoAnaglyph(blurred, depthM, width, height, {
          focusM,
          baselinePx,
          mode: anaglyphMode,
        });
      } else {
        outRgba = synthesizeMetricBokeh(srcRgba, depthM, width, height, {
          focusM,
          aperture,
          maxRadiusPx,
        });
      }

      const renderMs = Math.round(performance.now() - t0);
      const bitmap = rgbaToBitmap(outRgba, width, height);
      if (bitmap) {
        return {
          result: { width, height, bitmap, rgbaBuffer: null, renderMs, mode },
          transfer: [bitmap],
        };
      }
      return {
        result: { width, height, bitmap: null, rgbaBuffer: outRgba.buffer, renderMs, mode },
        transfer: [outRgba.buffer],
      };
    },
  },

  async onDispose() {
    const oldPipe = pipe;
    pipe = null;
    RawImageCtor = null;
    loadPromise = null;
    try {
      await oldPipe?.dispose?.();
    } catch { /* ignore */ }
  },
});
