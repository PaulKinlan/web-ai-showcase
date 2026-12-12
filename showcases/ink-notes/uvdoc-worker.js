// Ink Notes — Stage 1 UVDoc Curled-Page Dewarping Web Worker
// Model:   PaddlePaddle/UVDoc_onnx (inference.onnx, 30.0 MB fp32, Apache-2.0)
// Runtime: onnxruntime-web 1.21.0 CPU WASM (allowlisted raw-ORT escape hatch)
// Storage: Atomic OPFS streaming SHA-256 cache via ../../lib/model-store.mjs
//          with automatic read-through from legacy uvdoc-onnx-cache (zero double-storage).
// Protocol: Typed WorkerClient/serveWorker protocol via ../../lib/worker-protocol.js
//           with zero-copy ImageBitmap transfers and cooperative AbortSignal cancellation.

import { fetchCachedModel } from "../../lib/model-store.mjs";
import { serveWorker, yieldToMain } from "../../lib/worker-protocol.js";
import { UVDOC_MODEL_ID, UVDOC_ONNX_FILE, UVDOC_URL } from "./ink-notes-core.mjs";

const ORT_URL = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/ort.wasm.min.mjs";
const ORT_WASM = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/";
const LEGACY_CACHE = "uvdoc-onnx-cache";

let ort = null;
let session = null;
let inputName = null;
let outputName = null;
let storageSource = "opfs";
let loadPromise = null;

async function importWithRetry(url, attempts = 3) {
  let lastErr = null;
  for (let i = 0; i < attempts; i++) {
    try {
      return await import(url);
    } catch (err) {
      lastErr = err;
      if (i < attempts - 1) await new Promise((r) => setTimeout(r, 600 * (i + 1)));
    }
  }
  throw lastErr;
}

async function ensureLoaded(onProgress, signal) {
  if (session) return { device: "wasm", storageSource, loadMs: 0 };
  if (loadPromise) return loadPromise;

  loadPromise = (async () => {
    const t0 = performance.now();
    const [ortMod, fetched] = await Promise.all([
      importWithRetry(ORT_URL),
      fetchCachedModel(UVDOC_URL, {
        cacheKey: UVDOC_URL,
        legacyCacheName: LEGACY_CACHE,
        fileLabel: UVDOC_ONNX_FILE,
        signal,
        onProgress: (p) => onProgress?.({ ...p, name: UVDOC_MODEL_ID }),
      }),
    ]);

    if (signal?.aborted) throw signal.reason ?? new DOMException("Aborted", "AbortError");

    ortMod.env.wasm.wasmPaths = ORT_WASM;
    ortMod.env.wasm.numThreads = 1;
    const sess = await ortMod.InferenceSession.create(fetched.bytes, {
      executionProviders: ["wasm"],
    });

    if (signal?.aborted) {
      await sess.release?.().catch(() => {});
      throw signal.reason ?? new DOMException("Aborted", "AbortError");
    }

    ort = ortMod;
    session = sess;
    inputName = sess.inputNames[0]; // "image"
    outputName = sess.outputNames[0]; // "fetch_name_0"
    storageSource = fetched.source || "opfs";

    return {
      device: "wasm",
      storageSource,
      inputName,
      outputName,
      loadMs: Math.round(performance.now() - t0),
    };
  })();

  try {
    return await loadPromise;
  } finally {
    loadPromise = null;
  }
}

serveWorker({
  methods: {
    async load(_payload, { signal, onProgress }) {
      return ensureLoaded(onProgress, signal);
    },

    async dewarp(payload, { signal, onProgress }) {
      const bitmap = payload?.bitmap;
      if (!bitmap) throw new Error("UVDoc dewarp requires a transferred ImageBitmap");

      try {
        await ensureLoaded(onProgress, signal);
        if (signal?.aborted) throw signal.reason ?? new DOMException("Aborted", "AbortError");

        const iw = bitmap.width;
        const ih = bitmap.height;
        const maxSide = Math.max(256, Math.min(640, Number(payload?.maxSide) || 512));
        const scale = Math.min(maxSide / Math.max(iw, ih), 1);
        const w = Math.max(32, Math.round((iw * scale) / 32) * 32);
        const h = Math.max(32, Math.round((ih * scale) / 32) * 32);
        const t0 = performance.now();

        const canvas = new OffscreenCanvas(w, h);
        const ctx = canvas.getContext("2d", { willReadFrequently: true });
        ctx.drawImage(bitmap, 0, 0, iw, ih, 0, 0, w, h);
        bitmap.close?.();

        const src = ctx.getImageData(0, 0, w, h).data;
        const N = w * h;
        const feed = new Float32Array(3 * N);
        for (let i = 0; i < N; i++) {
          feed[i] = src[i * 4] / 255;
          feed[N + i] = src[i * 4 + 1] / 255;
          feed[2 * N + i] = src[i * 4 + 2] / 255;
        }

        await yieldToMain();
        if (signal?.aborted) throw signal.reason ?? new DOMException("Aborted", "AbortError");

        const feeds = { [inputName]: new ort.Tensor("float32", feed, [1, 3, h, w]) };
        const results = await session.run(feeds);
        const out = results[outputName].data;
        const infMs = Math.round(performance.now() - t0);

        let ss = 0;
        let nanCount = 0;
        const rgba = new Uint8ClampedArray(N * 4);
        for (let i = 0; i < N; i++) {
          const rRaw = out[i];
          const gRaw = out[N + i];
          const bRaw = out[2 * N + i];
          if (!Number.isFinite(rRaw) || !Number.isFinite(gRaw) || !Number.isFinite(bRaw)) {
            nanCount += 1;
          }
          const r = Number.isFinite(rRaw) ? Math.max(0, Math.min(1, rRaw)) : 0;
          const g = Number.isFinite(gRaw) ? Math.max(0, Math.min(1, gRaw)) : 0;
          const b = Number.isFinite(bRaw) ? Math.max(0, Math.min(1, bRaw)) : 0;
          rgba[i * 4] = Math.round(r * 255);
          rgba[i * 4 + 1] = Math.round(g * 255);
          rgba[i * 4 + 2] = Math.round(b * 255);
          rgba[i * 4 + 3] = 255;
          const dr = r - feed[i];
          const dg = g - feed[N + i];
          const db = b - feed[2 * N + i];
          ss += (dr * dr + dg * dg + db * db) / 3;
        }
        const correction = Number(Math.sqrt(ss / Math.max(1, N)).toFixed(4));

        const outCanvas = new OffscreenCanvas(w, h);
        outCanvas.getContext("2d").putImageData(new ImageData(rgba, w, h), 0, 0);
        const flatBmp = outCanvas.transferToImageBitmap();
        const ms = Math.round(performance.now() - t0);

        return {
          result: {
            flatBmp,
            w,
            h,
            imgW: iw,
            imgH: ih,
            correction,
            nanCount,
            ms,
            infMs,
            device: "wasm",
            storageSource,
          },
          transfer: [flatBmp],
        };
      } catch (err) {
        bitmap?.close?.();
        throw err;
      }
    },
  },

  async onDispose() {
    const sess = session;
    session = null;
    loadPromise = null;
    if (sess && typeof sess.release === "function") {
      await sess.release().catch(() => {});
    }
  },
});
