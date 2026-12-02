// Stage 2 Web Worker — PaddleOCR PP-OCRv6 Small 2-Stage Text & License Plate OCR (CPU WASM)
//
// Models (Apache-2.0, official PaddlePaddle ONNX exports):
//   1. Detector:   PaddlePaddle/PP-OCRv6_small_det_onnx/inference.onnx (9.88 MB)
//      Input:  "x" [1, 3, H, W] BGR ImageNet-normalized (mean [0.485,0.456,0.406], std [0.229,0.224,0.225])
//      Output: "fetch_name_0" [1, 1, H, W] DBNet probability map -> DBPostProcess (thresh 0.2, box_thresh 0.45, unclip 1.4)
//   2. Recognizer: PaddlePaddle/PP-OCRv6_small_rec_onnx/inference.onnx (21.16 MB) + inference.yml (0.15 MB)
//      Input:  "x" [1, 3, 48, W] BGR normalized via (v/255 - 0.5) / 0.5
//      Output: "fetch_name_0" [1, T, 18710] softmax probabilities -> greedy CTCLabelDecode (blank=0, 18,708 chars, space=18709)
//
// Runtime: raw onnxruntime-web@1.21.0 single-threaded CPU WASM (~337 ms det + ~152 ms rec, 0 NaN).

import { parsePaddleCharacterDict } from "./street-core.mjs";

const ORT_URL = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/ort.wasm.min.mjs";
const ORT_WASM = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/";

const DET_MODEL_ID = "PaddlePaddle/PP-OCRv6_small_det_onnx";
const REC_MODEL_ID = "PaddlePaddle/PP-OCRv6_small_rec_onnx";

const DET_ONNX_URL = `https://huggingface.co/${DET_MODEL_ID}/resolve/main/inference.onnx`;
const REC_ONNX_URL = `https://huggingface.co/${REC_MODEL_ID}/resolve/main/inference.onnx`;
const REC_YML_URL = `https://huggingface.co/${REC_MODEL_ID}/resolve/main/inference.yml`;

// Store all 3 artifacts under DET_MODEL_ID cache URLs so lib/model-cache.js tracks all 31.2 MB
// cleanly for automatic warm-visit init, partial-eviction detection, and Clear Cached Model.
const DET_CACHE_KEY = `https://huggingface.co/${DET_MODEL_ID}/resolve/main/det/inference.onnx`;
const REC_CACHE_KEY = `https://huggingface.co/${DET_MODEL_ID}/resolve/main/rec/inference.onnx`;
const YML_CACHE_KEY = `https://huggingface.co/${DET_MODEL_ID}/resolve/main/rec/inference.yml`;
const CACHE_NAME = "pp-ocrv6-small-onnx-cache";

const DET_MEAN = [0.485, 0.456, 0.406];
const DET_STD = [0.229, 0.224, 0.225];

let ort = null;
let detSession = null;
let recSession = null;
let detInputName = "x";
let detOutputName = "fetch_name_0";
let recInputName = "x";
let recOutputName = "fetch_name_0";
let charset = null;
let loadPromise = null;
let loadEpoch = 0;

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

async function fetchCachedBytes(fetchUrl, cacheKey, fileLabel, myEpoch, contentType = "application/octet-stream") {
  let cache = null;
  try {
    if ("caches" in self) {
      cache = await caches.open(CACHE_NAME);
      const cached = await cache.match(cacheKey);
      if (cached) {
        const buf = new Uint8Array(await cached.arrayBuffer());
        if (myEpoch !== loadEpoch) throw makeCancelError("PP-OCRv6 load cancelled");
        post({
          type: "progress",
          p: { status: "done", file: fileLabel, loaded: buf.byteLength, total: buf.byteLength, progress: 100 },
        });
        return buf;
      }
    }
  } catch (err) {
    if (err?.cancelledByEpoch) throw err;
    cache = null;
  }

  post({ type: "progress", p: { status: "initiate", file: fileLabel } });
  const net = await fetch(fetchUrl);
  if (!net.ok || !net.body) {
    throw new Error(`Failed to fetch ${fileLabel} (HTTP ${net.status})`);
  }
  const total = Number(net.headers.get("content-length")) || 0;
  const reader = net.body.getReader();
  const chunks = [];
  let received = 0;
  let lastEmit = 0;

  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (myEpoch !== loadEpoch) {
      try { await reader.cancel(); } catch { /* ignore */ }
      throw makeCancelError("PP-OCRv6 download cancelled");
    }
    chunks.push(value);
    received += value.length;
    const now = performance.now();
    if (now - lastEmit >= 75 || (total > 0 && received >= total)) {
      lastEmit = now;
      const denom = total || received;
      post({
        type: "progress",
        p: {
          status: "progress",
          file: fileLabel,
          loaded: received,
          total: denom,
          progress: denom > 0 ? (received / denom) * 100 : 0,
        },
      });
    }
  }

  const buf = new Uint8Array(received);
  let off = 0;
  for (const c of chunks) {
    buf.set(c, off);
    off += c.length;
  }

  if (cache) {
    try {
      await cache.put(
        cacheKey,
        new Response(buf, {
          headers: { "content-length": String(received), "content-type": contentType },
        }),
      );
    } catch { /* ignore quota errors */ }
  }

  post({
    type: "progress",
    p: { status: "done", file: fileLabel, loaded: received, total: received, progress: 100 },
  });
  return buf;
}

async function releaseSessions() {
  const d = detSession;
  const r = recSession;
  detSession = null;
  recSession = null;
  charset = null;
  try { await d?.release?.(); } catch { /* ignore */ }
  try { await r?.release?.(); } catch { /* ignore */ }
}

async function ensureLoaded(emitReady = true) {
  if (detSession && recSession && charset) {
    if (emitReady) post({ type: "ready", device: "wasm", dictSize: charset.length - 2 });
    return;
  }
  if (loadPromise) {
    await loadPromise;
    if (emitReady && detSession && recSession && charset) {
      post({ type: "ready", device: "wasm", dictSize: charset.length - 2 });
    }
    return;
  }

  const myEpoch = ++loadEpoch;
  const task = (async () => {
    const t0 = performance.now();
    ort = await import(ORT_URL);
    if (myEpoch !== loadEpoch) throw makeCancelError("PP-OCRv6 load cancelled");
    ort.env.wasm.wasmPaths = ORT_WASM;
    ort.env.wasm.numThreads = 1;

    const [detBytes, recBytes, ymlBytes] = await Promise.all([
      fetchCachedBytes(DET_ONNX_URL, DET_CACHE_KEY, "PP-OCRv6_small_det_onnx/inference.onnx", myEpoch),
      fetchCachedBytes(REC_ONNX_URL, REC_CACHE_KEY, "PP-OCRv6_small_rec_onnx/inference.onnx", myEpoch),
      fetchCachedBytes(
        REC_YML_URL,
        YML_CACHE_KEY,
        "PP-OCRv6_small_rec_onnx/inference.yml",
        myEpoch,
        "text/yaml; charset=utf-8",
      ),
    ]);
    if (myEpoch !== loadEpoch) throw makeCancelError("PP-OCRv6 load cancelled");

    const parsedCharset = parsePaddleCharacterDict(new TextDecoder("utf-8").decode(ymlBytes));
    const dSess = await ort.InferenceSession.create(detBytes, { executionProviders: ["wasm"] });
    const rSess = await ort.InferenceSession.create(recBytes, { executionProviders: ["wasm"] });

    if (myEpoch !== loadEpoch) {
      try { await dSess.release?.(); } catch { /* ignore */ }
      try { await rSess.release?.(); } catch { /* ignore */ }
      throw makeCancelError("PP-OCRv6 load cancelled");
    }

    detSession = dSess;
    recSession = rSess;
    detInputName = dSess.inputNames[0];
    detOutputName = dSess.outputNames[0];
    recInputName = rSess.inputNames[0];
    recOutputName = rSess.outputNames[0];
    charset = parsedCharset;
    return Math.round(performance.now() - t0);
  })();

  loadPromise = task;
  try {
    const loadMs = await task;
    if (emitReady && myEpoch === loadEpoch) {
      post({ type: "ready", device: "wasm", dictSize: charset.length - 2, loadMs });
    }
  } catch (err) {
    if (myEpoch === loadEpoch) {
      loadPromise = null;
      await releaseSessions();
    }
    throw err;
  }
}

// ── DBNet Preprocessing & Official Post-Processing (thresh 0.2, boxThresh 0.45, unclip 1.4) ────

function preprocessDet(bitmap, limit) {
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
    const p = i * 4;
    // BGR order per PP-OCRv6_small_det_onnx/inference.yml (img_mode: BGR)
    out[0 * N + i] = (data[p + 2] / 255 - DET_MEAN[0]) / DET_STD[0];
    out[1 * N + i] = (data[p + 1] / 255 - DET_MEAN[1]) / DET_STD[1];
    out[2 * N + i] = (data[p + 0] / 255 - DET_MEAN[2]) / DET_STD[2];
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

function minAreaUnclippedRect(pts, unclipRatio) {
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
    let minu = Infinity, maxu = -Infinity, minv = Infinity, maxv = -Infinity;
    for (const p of hull) {
      const du = p.x * ux + p.y * uy;
      const dv = p.x * vx + p.y * vy;
      if (du < minu) minu = du;
      if (du > maxu) maxu = du;
      if (dv < minv) minv = dv;
      if (dv > maxv) maxv = dv;
    }
    const area = (maxu - minu) * (maxv - minv);
    if (!best || area < best.area) {
      best = { area, ux, uy, vx, vy, minu, maxu, minv, maxv };
    }
  }
  const c = best;
  const du = c.maxu - c.minu;
  const dv = c.maxv - c.minv;
  if (Math.min(du, dv) < 2) return null;

  const perimeter = 2 * (du + dv);
  const d = perimeter > 0 ? (c.area * unclipRatio) / perimeter : 0;
  const corner = (u, v) => ({ x: c.ux * u + c.vx * v, y: c.uy * u + c.vy * v });
  return [
    corner(c.minu - d, c.minv - d),
    corner(c.maxu + d, c.minv - d),
    corner(c.maxu + d, c.maxv + d),
    corner(c.minu - d, c.maxv + d),
  ];
}

function canonicalizeQuad(pts, imgW, imgH) {
  const clamped = pts.map((p) => ({
    x: Math.max(0, Math.min(imgW, p.x)),
    y: Math.max(0, Math.min(imgH, p.y)),
  }));
  const d01 = Math.hypot(clamped[1].x - clamped[0].x, clamped[1].y - clamped[0].y);
  const d03 = Math.hypot(clamped[3].x - clamped[0].x, clamped[3].y - clamped[0].y);
  let q = d03 > d01 ? [clamped[3], clamped[0], clamped[1], clamped[2]] : clamped;
  const dx = q[1].x - q[0].x;
  const dy = q[1].y - q[0].y;
  if (dx < -1e-3 || (Math.abs(dx) <= 1e-3 && dy < 0)) {
    q = [q[2], q[3], q[0], q[1]];
  }
  const e1x = q[1].x - q[0].x;
  const e1y = q[1].y - q[0].y;
  const e2x = q[3].x - q[0].x;
  const e2y = q[3].y - q[0].y;
  if (e1x * e2y - e1y * e2x < 0) {
    q = [q[3], q[2], q[1], q[0]];
  }
  return q;
}

function decodeDB(prob, nw, nh, opts, imgW, imgH) {
  const thresh = opts.detThresh ?? 0.2;
  const boxThresh = opts.boxThresh ?? 0.45;
  const unclipRatio = opts.unclipRatio ?? 1.4;
  const sx = imgW / nw;
  const sy = imgH / nh;

  const N = nw * nh;
  const bin = new Uint8Array(N);
  let nanCount = 0;
  for (let i = 0; i < N; i++) {
    const v = prob[i];
    if (!Number.isFinite(v)) {
      nanCount++;
      bin[i] = 0;
    } else {
      bin[i] = v > thresh ? 1 : 0;
    }
  }

  const seen = new Uint8Array(N);
  const stack = new Int32Array(N);
  const boxes = [];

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
    const detScore = scoreSum / pts.length;
    if (detScore < boxThresh) continue;

    const poly = minAreaUnclippedRect(pts, unclipRatio);
    if (!poly) continue;

    const scaled = poly.map((p) => ({ x: p.x * sx, y: p.y * sy }));
    const quad = canonicalizeQuad(scaled, imgW, imgH);
    const w = Math.hypot(quad[1].x - quad[0].x, quad[1].y - quad[0].y);
    const h = Math.hypot(quad[3].x - quad[0].x, quad[3].y - quad[0].y);
    if (w < 6 || h < 6) continue;

    let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
    for (const p of quad) {
      if (p.x < x0) x0 = p.x;
      if (p.x > x1) x1 = p.x;
      if (p.y < y0) y0 = p.y;
      if (p.y > y1) y1 = p.y;
    }
    const cx = (quad[0].x + quad[1].x + quad[2].x + quad[3].x) / 4;
    const cy = (quad[0].y + quad[1].y + quad[2].y + quad[3].y) / 4;
    const angleRad = Math.atan2(quad[1].y - quad[0].y, quad[1].x - quad[0].x);
    boxes.push({
      points: quad,
      box: { x0, y0, x1, y1 },
      cx,
      cy,
      w,
      h,
      angleRad,
      angle: Math.round(((angleRad * 180) / Math.PI) * 10) / 10,
      detScore,
    });
  }

  // Merge horizontally adjacent tiny glyphs on the same line (e.g. spaced house numbers like "4 18")
  boxes.sort((a, b) => a.cy - b.cy || a.cx - b.cx);
  const merged = [];
  for (const b of boxes) {
    const prev = merged[merged.length - 1];
    if (
      prev &&
      Math.abs(prev.cy - b.cy) < Math.min(prev.h, b.h) * 0.45 &&
      b.box.x0 - prev.box.x1 > -6 &&
      b.box.x0 - prev.box.x1 < Math.max(prev.h, b.h) * 0.55 &&
      Math.abs(prev.angle - b.angle) < 12
    ) {
      const nx0 = Math.min(prev.box.x0, b.box.x0);
      const ny0 = Math.min(prev.box.y0, b.box.y0);
      const nx1 = Math.max(prev.box.x1, b.box.x1);
      const ny1 = Math.max(prev.box.y1, b.box.y1);
      prev.box = { x0: nx0, y0: ny0, x1: nx1, y1: ny1 };
      prev.points = [
        { x: nx0, y: ny0 },
        { x: nx1, y: ny0 },
        { x: nx1, y: ny1 },
        { x: nx0, y: ny1 },
      ];
      prev.cx = (nx0 + nx1) / 2;
      prev.cy = (ny0 + ny1) / 2;
      prev.w = nx1 - nx0;
      prev.h = ny1 - ny0;
      prev.angleRad = 0;
      prev.angle = 0;
      prev.detScore = Math.max(prev.detScore, b.detScore);
    } else {
      merged.push(b);
    }
  }

  return { boxes: merged, nanCount };
}

function cropOrientedLine(bitmap, region) {
  const targetH = 48;
  const padW = Math.min(8, region.h * 0.16);
  const srcW = region.w + padW * 2;
  const srcH = region.h;
  const targetW = Math.max(32, Math.min(1600, Math.round(srcW * (targetH / Math.max(4, srcH)))));

  const canvas = new OffscreenCanvas(targetW, targetH);
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.fillStyle = "rgb(255, 255, 255)";
  ctx.fillRect(0, 0, targetW, targetH);
  ctx.save();
  ctx.translate(targetW / 2, targetH / 2);
  ctx.scale(targetW / srcW, targetH / srcH);
  ctx.rotate(-region.angleRad);
  ctx.translate(-region.cx, -region.cy);
  ctx.drawImage(bitmap, 0, 0);
  ctx.restore();

  const { data } = ctx.getImageData(0, 0, targetW, targetH);
  const N = targetW * targetH;
  const out = new Float32Array(3 * N);
  for (let i = 0; i < N; i++) {
    const p = i * 4;
    // BGR order, (v/255 - 0.5) / 0.5 per PP-OCRv6_small_rec_onnx/inference.yml
    out[0 * N + i] = (data[p + 2] / 255 - 0.5) / 0.5;
    out[1 * N + i] = (data[p + 1] / 255 - 0.5) / 0.5;
    out[2 * N + i] = (data[p + 0] / 255 - 0.5) / 0.5;
  }
  return { data: out, targetW, targetH };
}

function decodeCTC(data, T, V) {
  let text = "";
  let prev = 0;
  let scoreSum = 0;
  let charCount = 0;
  let nanCount = 0;

  for (let t = 0; t < T; t++) {
    const base = t * V;
    let bestIdx = 0;
    let bestVal = -Infinity;
    for (let v = 0; v < V; v++) {
      const val = data[base + v];
      if (!Number.isFinite(val)) {
        nanCount++;
        continue;
      }
      if (val > bestVal) {
        bestVal = val;
        bestIdx = v;
      }
    }
    if (bestIdx !== 0 && bestIdx !== prev) {
      const ch = charset[bestIdx] ?? "";
      if (ch) {
        text += ch;
        scoreSum += Math.max(0, Math.min(1, bestVal));
        charCount++;
      }
    }
    prev = bestIdx;
  }

  return {
    text: text.trim(),
    recScore: charCount > 0 ? scoreSum / charCount : 0,
    nanCount,
  };
}

async function runOcr(id, bitmap, opts = {}) {
  const myEpoch = loadEpoch;
  await ensureLoaded(false);
  if (myEpoch !== loadEpoch || !detSession || !recSession) {
    bitmap?.close?.();
    throw makeCancelError("PP-OCRv6 OCR cancelled by dispose");
  }

  const limit = opts.limit ?? 960;
  const maxLines = opts.maxLines ?? 45;
  const minRecScore = opts.minRecScore ?? 0.35;
  const imgW = bitmap.width;
  const imgH = bitmap.height;

  const t0 = performance.now();
  const { data: detData, nw, nh } = preprocessDet(bitmap, limit);
  let detTensor = null;
  let detResults = null;
  let probCopy = null;
  try {
    detTensor = new ort.Tensor("float32", detData, [1, 3, nh, nw]);
    detResults = await detSession.run({ [detInputName]: detTensor });
    const detOut = detResults[detOutputName];
    probCopy = new Float32Array(detOut.data);
  } finally {
    try { detTensor?.dispose?.(); } catch { /* ignore */ }
    if (detResults) {
      for (const t of Object.values(detResults)) {
        try { t?.dispose?.(); } catch { /* ignore */ }
      }
    }
  }
  const detMs = Math.round(performance.now() - t0);

  const decodedBoxes = decodeDB(probCopy, nw, nh, opts, imgW, imgH);
  const selected = decodedBoxes.boxes.slice(0, maxLines);
  let totalNan = decodedBoxes.nanCount;

  const tRec0 = performance.now();
  const lines = [];
  for (const r of selected) {
    if (myEpoch !== loadEpoch) break;
    const { data: recData, targetW, targetH } = cropOrientedLine(bitmap, r);
    let recTensor = null;
    let recResults = null;
    try {
      recTensor = new ort.Tensor("float32", recData, [1, 3, targetH, targetW]);
      recResults = await recSession.run({ [recInputName]: recTensor });
      const recOut = recResults[recOutputName];
      const decoded = decodeCTC(recOut.data, recOut.dims[1], recOut.dims[2]);
      totalNan += decoded.nanCount;
      if (decoded.text.length > 0 && decoded.recScore >= minRecScore) {
        lines.push({
          text: decoded.text,
          recScore: Math.round(decoded.recScore * 10000) / 10000,
          detScore: Math.round(r.detScore * 10000) / 10000,
          points: r.points,
          box: r.box,
          angle: r.angle,
        });
      }
    } finally {
      try { recTensor?.dispose?.(); } catch { /* ignore */ }
      if (recResults) {
        for (const t of Object.values(recResults)) {
          try { t?.dispose?.(); } catch { /* ignore */ }
        }
      }
    }
  }
  bitmap.close?.();

  if (myEpoch !== loadEpoch) {
    throw makeCancelError("PP-OCRv6 OCR cancelled by dispose");
  }

  const recMs = Math.round(performance.now() - tRec0);
  const totalMs = Math.round(performance.now() - t0);
  post({
    type: "result",
    id,
    lines,
    totalBoxesDetected: decodedBoxes.boxes.length,
    detMs,
    recMs,
    totalMs,
    nanCount: totalNan,
    device: "wasm",
    dictSize: charset.length - 2,
  });
}

self.addEventListener("message", async (e) => {
  const { type, id } = e.data || {};
  try {
    if (type === "dispose") {
      loadEpoch += 1;
      loadPromise = null;
      await enqueueOp(async () => {
        await releaseSessions();
        post({ type: "disposed" });
      });
      return;
    }
    if (type === "load") {
      await enqueueOp(async () => {
        await ensureLoaded(true);
      });
    } else if (type === "run") {
      await enqueueOp(async () => {
        await runOcr(id, e.data.bitmap, e.data.opts);
      });
    }
  } catch (err) {
    if (err?.cancelledByEpoch) return;
    post({ type: "error", id, message: String(err?.message ?? err) });
  }
});

import "../../lib/cos-worker-bridge.mjs";
