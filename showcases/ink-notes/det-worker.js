// Ink Notes — Stage 2 DBNet Handwritten Text Line Detection Web Worker
// Model:   breezedeus/cnstd-ppocr-en_PP-OCRv3_det (en_PP-OCRv3_det_infer.onnx, 2.4 MB ONNX / 3.0 MB cat, Apache-2.0)
// Runtime: onnxruntime-web 1.21.0 CPU WASM (allowlisted raw-ORT escape hatch)
// Storage: Atomic OPFS streaming SHA-256 cache via ../../lib/model-store.mjs
//          with automatic read-through from legacy ppocr-det-onnx-cache (zero double-storage).
// Protocol: Typed WorkerClient/serveWorker protocol via ../../lib/worker-protocol.js
//           with zero-copy ImageBitmap + Uint8 heatmap transfers.

import { fetchCachedModel } from "../../lib/model-store.mjs";
import { serveWorker, yieldToMain } from "../../lib/worker-protocol.js";
import { DET_MODEL_ID, DET_ONNX_FILE, DET_URL } from "./ink-notes-core.mjs";

const ORT_URL = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/ort.wasm.min.mjs";
const ORT_WASM = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/";
const LEGACY_CACHE = "ppocr-det-onnx-cache";

const MEAN = [0.485, 0.456, 0.406];
const STD = [0.229, 0.224, 0.225];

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
      fetchCachedModel(DET_URL, {
        cacheKey: DET_URL,
        legacyCacheName: LEGACY_CACHE,
        fileLabel: DET_ONNX_FILE,
        signal,
        onProgress: (p) => onProgress?.({ ...p, name: DET_MODEL_ID }),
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
    inputName = sess.inputNames[0];
    outputName = sess.outputNames[0];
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

function preprocess(bitmap, limit) {
  const w = bitmap.width;
  const h = bitmap.height;
  const scale = Math.min(limit / Math.max(w, h), 1);
  const nw = Math.max(32, Math.round((w * scale) / 32) * 32);
  const nh = Math.max(32, Math.round((h * scale) / 32) * 32);
  const canvas = new OffscreenCanvas(nw, nh);
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(bitmap, 0, 0, w, h, 0, 0, nw, nh);
  const { data } = ctx.getImageData(0, 0, nw, nh);
  const N = nw * nh;
  const out = new Float32Array(3 * N);
  for (let i = 0; i < N; i++) {
    for (let c = 0; c < 3; c++) {
      out[c * N + i] = (data[i * 4 + c] / 255 - MEAN[c]) / STD[c];
    }
  }
  return { data: out, nw, nh };
}

function convexHull(pts) {
  pts.sort((a, b) => a.x - b.x || a.y - b.y);
  const cross = (o, a, b) => (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
  const lower = [];
  for (const p of pts) {
    while (lower.length >= 2 && cross(lower[lower.length - 2], lower[lower.length - 1], p) <= 0) {
      lower.pop();
    }
    lower.push(p);
  }
  const upper = [];
  for (let i = pts.length - 1; i >= 0; i--) {
    const p = pts[i];
    while (upper.length >= 2 && cross(upper[upper.length - 2], upper[upper.length - 1], p) <= 0) {
      upper.pop();
    }
    upper.push(p);
  }
  lower.pop();
  upper.pop();
  return lower.concat(upper);
}

function minAreaRect(pts) {
  const hull = convexHull(pts);
  if (hull.length < 3) return null;
  let best = null;
  for (let i = 0; i < hull.length; i++) {
    const a = hull[i];
    const b = hull[(i + 1) % hull.length];
    const len = Math.hypot(b.x - a.x, b.y - a.y) || 1;
    const ux = (b.x - a.x) / len;
    const uy = (b.y - a.y) / len;
    const vx = -uy;
    const vy = ux;
    let minu = Infinity;
    let maxu = -Infinity;
    let minv = Infinity;
    let maxv = -Infinity;
    for (const p of hull) {
      const du = p.x * ux + p.y * uy;
      const dv = p.x * vx + p.y * vy;
      if (du < minu) minu = du;
      if (du > maxu) maxu = du;
      if (dv < minv) minv = dv;
      if (dv > maxv) maxv = dv;
    }
    const area = (maxu - minu) * (maxv - minv);
    if (!best || area < best.area) best = { area, ux, uy, vx, vy, minu, maxu, minv, maxv };
  }
  const c = best;
  const corner = (u, v) => ({ x: c.ux * u + c.vx * v, y: c.uy * u + c.vy * v });
  return [
    corner(c.minu, c.minv),
    corner(c.maxu, c.minv),
    corner(c.maxu, c.maxv),
    corner(c.minu, c.maxv),
  ];
}

function unclip(poly, ratio) {
  let cx = 0;
  let cy = 0;
  for (const p of poly) {
    cx += p.x;
    cy += p.y;
  }
  cx /= poly.length;
  cy /= poly.length;
  return poly.map((p) => ({ x: cx + (p.x - cx) * ratio, y: cy + (p.y - cy) * ratio }));
}

function decodeDbMap(prob, nw, nh, thresh, boxThresh, sx, sy) {
  const N = nw * nh;
  const bin = new Uint8Array(N);
  for (let i = 0; i < N; i++) bin[i] = prob[i] > thresh ? 1 : 0;
  const seen = new Uint8Array(N);
  const stack = new Int32Array(N);
  const regions = [];

  for (let start = 0; start < N; start++) {
    if (!bin[start] || seen[start]) continue;
    let sp = 0;
    stack[sp++] = start;
    seen[start] = 1;
    const pts = [];
    let scoreSum = 0;

    while (sp > 0) {
      const idx = stack[--sp];
      const x = idx % nw;
      const y = (idx / nw) | 0;
      pts.push({ x, y });
      scoreSum += prob[idx];
      for (let dy = -1; dy <= 1; dy++) {
        for (let dx = -1; dx <= 1; dx++) {
          if (!dx && !dy) continue;
          const ny = y + dy;
          const nx = x + dx;
          if (ny < 0 || ny >= nh || nx < 0 || nx >= nw) continue;
          const nidx = ny * nw + nx;
          if (bin[nidx] && !seen[nidx]) {
            seen[nidx] = 1;
            stack[sp++] = nidx;
          }
        }
      }
    }

    if (pts.length < 8) continue;
    const score = scoreSum / pts.length;
    if (score < boxThresh) continue;

    let poly = minAreaRect(pts);
    if (!poly) continue;
    const w1 = Math.hypot(poly[1].x - poly[0].x, poly[1].y - poly[0].y);
    const h1 = Math.hypot(poly[3].x - poly[0].x, poly[3].y - poly[0].y);
    if (Math.min(w1, h1) < 3) continue;

    poly = unclip(poly, 1.55);
    const scaled = poly.map((p) => ({ x: p.x * sx, y: p.y * sy }));
    let x0 = Infinity;
    let y0 = Infinity;
    let x1 = -Infinity;
    let y1 = -Infinity;
    for (const p of scaled) {
      if (p.x < x0) x0 = p.x;
      if (p.x > x1) x1 = p.x;
      if (p.y < y0) y0 = p.y;
      if (p.y > y1) y1 = p.y;
    }
    const dxv = poly[1].x - poly[0].x;
    const dyv = poly[1].y - poly[0].y;
    const angle = (Math.atan2(dyv, dxv) * 180) / Math.PI;
    regions.push({
      points: scaled,
      box: { x0, y0, x1, y1 },
      score,
      angle: ((angle % 180) + 180) % 180,
      area: pts.length,
    });
  }

  regions.sort((a, b) => b.score - a.score);
  return regions;
}

serveWorker({
  methods: {
    async load(_payload, { signal, onProgress }) {
      return ensureLoaded(onProgress, signal);
    },

    async detect(payload, { signal, onProgress }) {
      const bitmap = payload?.bitmap;
      if (!bitmap) throw new Error("DBNet detect requires a transferred ImageBitmap");

      try {
        await ensureLoaded(onProgress, signal);
        if (signal?.aborted) throw signal.reason ?? new DOMException("Aborted", "AbortError");

        const limit = Math.max(320, Math.min(960, Number(payload?.limit) || 736));
        const thresh = Number(payload?.thresh) || 0.28;
        const boxThresh = Number(payload?.boxThresh) || 0.45;
        const imgW = bitmap.width;
        const imgH = bitmap.height;
        const t0 = performance.now();

        const { data, nw, nh } = preprocess(bitmap, limit);
        bitmap.close?.();

        await yieldToMain();
        if (signal?.aborted) throw signal.reason ?? new DOMException("Aborted", "AbortError");

        const feeds = { [inputName]: new ort.Tensor("float32", data, [1, 3, nh, nw]) };
        const results = await session.run(feeds);
        const prob = results[outputName].data;
        const infMs = Math.round(performance.now() - t0);

        let nanCount = 0;
        const heat = new Uint8ClampedArray(nw * nh);
        for (let i = 0; i < prob.length; i++) {
          const v = prob[i];
          if (!Number.isFinite(v)) {
            nanCount += 1;
            heat[i] = 0;
          } else {
            heat[i] = Math.round(Math.max(0, Math.min(1, v)) * 255);
          }
        }

        const regions = decodeDbMap(prob, nw, nh, thresh, boxThresh, imgW / nw, imgH / nh);
        const ms = Math.round(performance.now() - t0);

        return {
          result: {
            regions,
            heat,
            mapW: nw,
            mapH: nh,
            imgW,
            imgH,
            nanCount,
            ms,
            infMs,
            device: "wasm",
            storageSource,
          },
          transfer: [heat.buffer],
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
