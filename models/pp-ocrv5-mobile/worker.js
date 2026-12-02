// PaddleOCR v5 Mobile (PP-OCRv5) 2-stage OCR worker — ALL text detection (DBNet), oriented deskew
// cropping, and CTC text recognition run off the main thread via raw ONNX Runtime Web (WASM).
//
// Why raw ORT and not transformers.js: transformers.js registers no model class for PaddleOCR's
// PP-OCRv5 DBNet detector or SVTR/CTC recognizer. Both official ONNX exports are standard graphs
// (input "x", output "fetch_name_0"), so we run them directly with onnxruntime-web@1.21.0 and
// implement the exact PreProcess + DBPostProcess + CTCLabelDecode defined in their inference.yml
// configs:
//   1. Detector: PaddlePaddle/PP-OCRv5_mobile_det_onnx (inference.onnx, 4.83 MB, Apache-2.0)
//      Input [1, 3, H, W] BGR ImageNet-normalised (H,W multiples of 32, resize_long <= 960)
//      Output [1, 1, H, W] per-pixel text probability map → DBPostProcess oriented boxes.
//   2. Recognizer: PaddlePaddle/PP-OCRv5_mobile_rec_onnx (inference.onnx, 16.53 MB + inference.yml,
//      0.15 MB with 18,383-character multilingual dictionary, Apache-2.0)
//      Input [1, 3, 48, W] BGR (v/255 - 0.5)/0.5 deskewed line crops
//      Output [1, T, 18385] softmax probabilities → greedy CTC decode (blank=0, dict=1..18383, space=18384).
//
// Everything stays on-device: no image, crop, or extracted text ever leaves the browser tab.

const ORT_URL = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/ort.wasm.min.mjs";
const ORT_WASM = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/";

const DET_MODEL_ID = "PaddlePaddle/PP-OCRv5_mobile_det_onnx";
const REC_MODEL_ID = "PaddlePaddle/PP-OCRv5_mobile_rec_onnx";

const DET_ONNX_URL = `https://huggingface.co/${DET_MODEL_ID}/resolve/main/inference.onnx`;
const REC_ONNX_URL = `https://huggingface.co/${REC_MODEL_ID}/resolve/main/inference.onnx`;
const REC_YML_URL = `https://huggingface.co/${REC_MODEL_ID}/resolve/main/inference.yml`;

// Key all 3 artifacts in Cache Storage under DET_MODEL_ID so lib/model-cache.js scanCachedFiles(),
// partial-eviction detection, and Clear Cached Model track all 21.5 MB across both repos.
const DET_CACHE_KEY = `https://huggingface.co/${DET_MODEL_ID}/resolve/main/det/inference.onnx`;
const REC_CACHE_KEY = `https://huggingface.co/${DET_MODEL_ID}/resolve/main/rec/inference.onnx`;
const YML_CACHE_KEY = `https://huggingface.co/${DET_MODEL_ID}/resolve/main/rec/inference.yml`;

const CACHE_NAME = "pp-ocrv5-mobile-onnx-cache";

// ImageNet normalisation used by PaddleOCR PP-OCRv5 detection (BGR order per inference.yml).
const DET_MEAN = [0.485, 0.456, 0.406];
const DET_STD = [0.229, 0.224, 0.225];

let ort = null;
let detSession = null;
let recSession = null;
let detInputName = "x";
let detOutputName = "fetch_name_0";
let recInputName = "x";
let recOutputName = "fetch_name_0";
let charset = null; // length 18385: ["", ...18383 chars..., " "]
let device = "wasm";

function post(msg, transfer) {
  self.postMessage(msg, transfer || []);
}

// Fetch a remote artifact through Cache Storage with per-file byte progress so <model-download-status>
// renders real multi-file progress and lib/model-cache.js sees all cached files under DET_MODEL_ID.
async function fetchCachedBytes(fetchUrl, cacheKey, fileLabel, contentType = "application/octet-stream") {
  const cache = await caches.open(CACHE_NAME);
  const cached = await cache.match(cacheKey);
  if (cached) {
    const buf = new Uint8Array(await cached.arrayBuffer());
    post({
      type: "progress",
      p: { status: "done", file: fileLabel, loaded: buf.byteLength, total: buf.byteLength, progress: 100 },
    });
    return buf;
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
    chunks.push(value);
    received += value.length;
    const now = performance.now();
    if (now - lastEmit >= 60 || (total > 0 && received >= total)) {
      lastEmit = now;
      post({
        type: "progress",
        p: {
          status: "progress",
          file: fileLabel,
          loaded: received,
          total: total || received,
          progress: total ? (received / total) * 100 : 0,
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
  try {
    await cache.put(
      cacheKey,
      new Response(buf, {
        headers: { "content-length": String(received), "content-type": contentType },
      }),
    );
  } catch {
    // Quota or private-mode CacheStorage failure must not break live inference.
  }
  post({
    type: "progress",
    p: { status: "done", file: fileLabel, loaded: received, total: received, progress: 100 },
  });
  return buf;
}

// Parse PostProcess.character_dict from PP-OCRv5_mobile_rec_onnx/inference.yml.
// Index 0 = CTC blank, 1..18383 = character_dict entries, 18384 = space (" ", use_space_char=true).
function parseCharacterDict(ymlText) {
  const lines = ymlText.split(/\r?\n/);
  const start = lines.findIndex((l) => l.trim() === "character_dict:");
  if (start < 0) throw new Error("character_dict not found in inference.yml");
  const chars = [""]; // index 0 = CTC blank
  for (let i = start + 1; i < lines.length; i++) {
    const line = lines[i];
    if (!line.startsWith("  - ")) break;
    let v = line.slice(4);
    if (v.length >= 2 && v[0] === "'" && v[v.length - 1] === "'") {
      v = v.slice(1, -1).replace(/''/g, "'");
    } else if (v.length >= 2 && v[0] === '"' && v[v.length - 1] === '"') {
      v = v.slice(1, -1).replace(/\\"/g, '"').replace(/\\\\/g, "\\");
    }
    chars.push(v);
  }
  chars.push(" "); // trailing space token (index 18384)
  return chars;
}

async function ensureLoaded() {
  if (detSession && recSession && charset) {
    post({ type: "ready", device, dictSize: charset.length - 2 });
    return;
  }
  ort = await import(ORT_URL);
  ort.env.wasm.wasmPaths = ORT_WASM;
  ort.env.wasm.numThreads = 1; // works everywhere without requiring SharedArrayBuffer

  const [detBytes, recBytes, ymlBytes] = await Promise.all([
    fetchCachedBytes(DET_ONNX_URL, DET_CACHE_KEY, "PP-OCRv5_mobile_det_onnx/inference.onnx"),
    fetchCachedBytes(REC_ONNX_URL, REC_CACHE_KEY, "PP-OCRv5_mobile_rec_onnx/inference.onnx"),
    fetchCachedBytes(
      REC_YML_URL,
      YML_CACHE_KEY,
      "PP-OCRv5_mobile_rec_onnx/inference.yml",
      "text/yaml; charset=utf-8",
    ),
  ]);

  const ymlText = new TextDecoder("utf-8").decode(ymlBytes);
  charset = parseCharacterDict(ymlText);

  detSession = await ort.InferenceSession.create(detBytes, { executionProviders: ["wasm"] });
  recSession = await ort.InferenceSession.create(recBytes, { executionProviders: ["wasm"] });
  detInputName = detSession.inputNames[0];
  detOutputName = detSession.outputNames[0];
  recInputName = recSession.inputNames[0];
  recOutputName = recSession.outputNames[0];

  post({ type: "ready", device, dictSize: charset.length - 2 });
}

async function disposeSessions() {
  try {
    await detSession?.release?.();
  } catch { /* ignore */ }
  try {
    await recSession?.release?.();
  } catch { /* ignore */ }
  detSession = null;
  recSession = null;
  charset = null;
  post({ type: "disposed" });
}

// ── Step 1: DBNet preprocessing & postprocessing ────────────────────────────────────────────────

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
    // BGR order per PP-OCRv5_mobile_det_onnx/inference.yml (img_mode: BGR)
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

// Rotating-calipers minimum-area rectangle + exact DBNet edge-normal unclip expansion.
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

  // DBNet official Vatti-offset distance d = (area * unclip_ratio) / perimeter
  const perimeter = 2 * (du + dv);
  const d = perimeter > 0 ? (c.area * unclipRatio) / perimeter : 0;
  // Slightly tighter horizontal expansion than vertical keeps adjacent words/lines clean.
  const duPad = d;
  const dvPad = d;

  const corner = (u, v) => ({ x: c.ux * u + c.vx * v, y: c.uy * u + c.vy * v });
  return [
    corner(c.minu - duPad, c.minv - dvPad),
    corner(c.maxu + duPad, c.minv - dvPad),
    corner(c.maxu + duPad, c.maxv + dvPad),
    corner(c.minu - duPad, c.maxv + dvPad),
  ];
}

// Canonicalize quad corners to [TL, TR, BR, BL] with edge 0→1 as the reading-direction axis.
function canonicalizeQuad(pts, imgW, imgH) {
  const clamped = pts.map((p) => ({
    x: Math.max(0, Math.min(imgW, p.x)),
    y: Math.max(0, Math.min(imgH, p.y)),
  }));
  const d01 = Math.hypot(clamped[1].x - clamped[0].x, clamped[1].y - clamped[0].y);
  const d03 = Math.hypot(clamped[3].x - clamped[0].x, clamped[3].y - clamped[0].y);
  let q = clamped;
  // Make edge 0→1 the longer axis (the text baseline)
  if (d03 > d01) {
    q = [clamped[3], clamped[0], clamped[1], clamped[2]];
  }
  // Ensure edge 0→1 runs left-to-right (or top-to-bottom if strictly vertical)
  const dx = q[1].x - q[0].x;
  const dy = q[1].y - q[0].y;
  if (dx < -1e-3 || (Math.abs(dx) <= 1e-3 && dy < 0)) {
    q = [q[2], q[3], q[0], q[1]];
  }
  // Ensure positive orientation (edge 0→3 points downward relative to 0→1)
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
  const thresh = opts.detThresh ?? 0.3;
  const boxThresh = opts.boxThresh ?? 0.55;
  const unclipRatio = opts.unclipRatio ?? 1.5;
  const sx = imgW / nw;
  const sy = imgH / nh;

  const N = nw * nh;
  const bin = new Uint8Array(N);
  for (let i = 0; i < N; i++) bin[i] = prob[i] > thresh ? 1 : 0;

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
    const angleDeg = (angleRad * 180) / Math.PI;

    boxes.push({
      points: quad,
      box: { x0, y0, x1, y1 },
      cx,
      cy,
      w,
      h,
      angleRad,
      angle: Math.round(angleDeg * 10) / 10,
      detScore,
    });
  }

  // Natural reading order: sort top-to-bottom, grouping boxes within half a line-height left-to-right
  boxes.sort((a, b) => a.cy - b.cy || a.cx - b.cx);
  for (let i = 0; i < boxes.length - 1; i++) {
    for (let j = i; j >= 0; j--) {
      const a = boxes[j];
      const b = boxes[j + 1];
      const tol = Math.min(a.h, b.h) * 0.5;
      if (Math.abs(a.cy - b.cy) < tol && b.cx < a.cx) {
        boxes[j] = b;
        boxes[j + 1] = a;
      } else {
        break;
      }
    }
  }
  return boxes;
}

// ── Step 2: Deskewed oriented crop + CTC text recognition ───────────────────────────────────────

function cropOrientedLine(bitmap, region) {
  const targetH = 48;
  // Slight padding on width so first/last glyph strokes aren't clipped by the crop edge
  const padW = Math.min(8, region.h * 0.15);
  const srcW = region.w + padW * 2;
  const srcH = region.h;
  const targetW = Math.max(32, Math.min(2048, Math.round(srcW * (targetH / Math.max(4, srcH)))));

  const canvas = new OffscreenCanvas(targetW, targetH);
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.fillStyle = "#ffffff";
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
    // BGR order, (v/255 - 0.5) / 0.5
    out[0 * N + i] = (data[p + 2] / 255 - 0.5) / 0.5;
    out[1 * N + i] = (data[p + 1] / 255 - 0.5) / 0.5;
    out[2 * N + i] = (data[p + 0] / 255 - 0.5) / 0.5;
  }
  return { data: out, targetW, targetH };
}

function decodeCTC(data, T, V) {
  const chars = [];
  let text = "";
  let prev = 0;
  let scoreSum = 0;

  for (let t = 0; t < T; t++) {
    const base = t * V;
    let bestIdx = 0;
    let bestVal = -Infinity;
    for (let v = 0; v < V; v++) {
      const val = data[base + v];
      if (val > bestVal) {
        bestVal = val;
        bestIdx = v;
      }
    }
    if (bestIdx !== 0 && bestIdx !== prev) {
      const ch = charset[bestIdx] ?? "";
      if (ch) {
        text += ch;
        const prob = Math.max(0, Math.min(1, bestVal));
        scoreSum += prob;
        chars.push({ char: ch, prob: Math.round(prob * 1000) / 1000, step: t });
      }
    }
    prev = bestIdx;
  }

  const trimmed = text.trim();
  const recScore = chars.length > 0 ? scoreSum / chars.length : 0;
  return { text: trimmed, recScore, chars, timeSteps: T };
}

async function runOcr(id, bitmap, opts = {}) {
  await ensureLoaded();
  const limit = opts.limit ?? 960;
  const maxLines = opts.maxLines ?? 60;
  const minRecScore = opts.minRecScore ?? 0.3;
  const imgW = bitmap.width;
  const imgH = bitmap.height;

  const t0 = performance.now();
  const { data: detData, nw, nh } = preprocessDet(bitmap, limit);
  const detResults = await detSession.run({
    [detInputName]: new ort.Tensor("float32", detData, [1, 3, nh, nw]),
  });
  const detOut = detResults[detOutputName];
  const prob = detOut.data;
  const detMs = Math.round(performance.now() - t0);

  const rawBoxes = decodeDB(prob, nw, nh, opts, imgW, imgH);
  const selected = rawBoxes.slice(0, maxLines);

  // Convert DB probability map to Uint8 heatmap buffer for "See inside"
  const heat = new Uint8ClampedArray(nw * nh);
  for (let i = 0; i < prob.length; i++) {
    heat[i] = Math.round(Math.max(0, Math.min(1, prob[i])) * 255);
  }

  // Step 2: Run PP-OCRv5 Mobile recognizer on each detected oriented box
  const tRec0 = performance.now();
  const lines = [];
  for (const r of selected) {
    const tr = performance.now();
    const { data: recData, targetW, targetH } = cropOrientedLine(bitmap, r);
    const recRes = await recSession.run({
      [recInputName]: new ort.Tensor("float32", recData, [1, 3, targetH, targetW]),
    });
    const recOut = recRes[recOutputName];
    const T = recOut.dims[1];
    const V = recOut.dims[2];
    const decoded = decodeCTC(recOut.data, T, V);
    const lineRecMs = Math.round(performance.now() - tr);

    if (decoded.text.length > 0 && decoded.recScore >= minRecScore) {
      lines.push({
        text: decoded.text,
        recScore: Math.round(decoded.recScore * 10000) / 10000,
        detScore: Math.round(r.detScore * 10000) / 10000,
        points: r.points,
        box: r.box,
        angle: r.angle,
        chars: decoded.chars,
        timeSteps: decoded.timeSteps,
        cropW: targetW,
        recMs: lineRecMs,
      });
    }
  }
  bitmap.close?.();

  const recMs = Math.round(performance.now() - tRec0);
  const totalMs = Math.round(performance.now() - t0);

  post(
    {
      type: "result",
      id,
      lines,
      totalBoxesDetected: rawBoxes.length,
      heat,
      mapW: nw,
      mapH: nh,
      imgW,
      imgH,
      detMs,
      recMs,
      totalMs,
      device,
      dictSize: charset.length - 2,
    },
    [heat.buffer],
  );
}

self.addEventListener("message", async (e) => {
  const { type } = e.data || {};
  try {
    if (type === "load") await ensureLoaded();
    else if (type === "run") await runOcr(e.data.id, e.data.bitmap, e.data.opts);
    else if (type === "dispose") await disposeSessions();
  } catch (err) {
    post({ type: "error", id: e.data?.id, message: String(err?.message ?? err) });
  }
});

import "../../lib/cos-worker-bridge.mjs";
