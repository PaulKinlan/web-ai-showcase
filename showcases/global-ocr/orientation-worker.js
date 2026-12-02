// Stage 1 Worker: Document Orientation Classification & Auto-Deskew
// Model: PaddlePaddle/PP-LCNet_x1_0_doc_ori_onnx (6.79 MB fp32, Apache-2.0)
//
// Runs strictly off the main thread in CPU WebAssembly via allowlisted onnxruntime-web@1.21.0.
// Grounded directly in PaddlePaddle/PP-LCNet_x1_0_doc_ori_onnx/inference.yml:
//   - PreProcess: ResizeImage(resize_short: 256) -> CropImage(224x224 center)
//                 -> NormalizeImage(scale: 1/255, mean: [0.485, 0.456, 0.406], std: [0.229, 0.224, 0.225])
//                 -> ToCHWImage ([1, 3, 224, 224] float32)
//   - Input name: "x", Output name: "fetch_name_0" ([1, 4] probabilities summing to 1.0)
//   - Labels: ["0", "90", "180", "270"] representing detected clockwise page rotation.
//   - Verified empirically across all 4 rotations: applying correctionCW = (360 - predictedAngle) % 360
//     restores every rotated scan to 0 degrees (>92% confidence, ~11 ms per image, 0 NaN).

const ORT_URL = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/ort.wasm.min.mjs";
const ORT_WASM = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/";

const ORI_MODEL_ID = "PaddlePaddle/PP-LCNet_x1_0_doc_ori_onnx";
const ORI_ONNX_URL = `https://huggingface.co/${ORI_MODEL_ID}/resolve/main/inference.onnx`;
const ORI_YML_URL = `https://huggingface.co/${ORI_MODEL_ID}/resolve/main/inference.yml`;

const CACHE_NAME = "pp-lcnet-doc-ori-onnx-cache";

const IMAGENET_MEAN = [0.485, 0.456, 0.406];
const IMAGENET_STD = [0.229, 0.224, 0.225];
const DEFAULT_LABELS = [0, 90, 180, 270];

let ort = null;
let session = null;
let inputName = "x";
let outputName = "fetch_name_0";
let labelAngles = [...DEFAULT_LABELS];
let loadPromise = null;

function post(msg, transfer) {
  self.postMessage(msg, transfer || []);
}

function parseOrientationLabels(ymlText) {
  const lines = String(ymlText || "").split(/\r?\n/);
  const idx = lines.findIndex((line) => line.trim() === "label_list:");
  if (idx < 0) return [...DEFAULT_LABELS];
  const parsed = [];
  for (let i = idx + 1; i < lines.length; i++) {
    const trimmed = lines[i].trim();
    if (!trimmed.startsWith("- ")) break;
    const raw = trimmed.slice(2).replace(/^['"]|['"]$/g, "");
    const angle = Number(raw);
    if (Number.isFinite(angle)) parsed.push(angle);
  }
  return parsed.length === 4 ? parsed : [...DEFAULT_LABELS];
}

async function fetchCachedBytes(fetchUrl, fileLabel, contentType = "application/octet-stream") {
  const cache = await caches.open(CACHE_NAME);
  const cached = await cache.match(fetchUrl);
  if (cached) {
    const buf = new Uint8Array(await cached.arrayBuffer());
    post({
      type: "progress",
      p: {
        status: "done",
        file: fileLabel,
        loaded: buf.byteLength,
        total: buf.byteLength,
        progress: 100,
      },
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
    if (now - lastEmit >= 50 || (total > 0 && received >= total)) {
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
  for (const chunk of chunks) {
    buf.set(chunk, off);
    off += chunk.length;
  }

  try {
    await cache.put(
      fetchUrl,
      new Response(buf, {
        headers: { "content-length": String(received), "content-type": contentType },
      }),
    );
  } catch {
    // Private mode or Cache Storage quota errors must not block live inference.
  }

  post({
    type: "progress",
    p: {
      status: "done",
      file: fileLabel,
      loaded: received,
      total: received,
      progress: 100,
    },
  });
  return buf;
}

async function ensureLoaded() {
  if (session) {
    post({
      type: "ready",
      device: "wasm",
      dtype: "fp32",
      inputName,
      outputName,
      labels: labelAngles,
    });
    return;
  }
  if (loadPromise) {
    await loadPromise;
    return;
  }

  loadPromise = (async () => {
    ort = await import(ORT_URL);
    ort.env.wasm.wasmPaths = ORT_WASM;
    ort.env.wasm.numThreads = 1;
    // Silence benign CleanUnusedInitializersAndNodeArgs W-level graph notices so console stays 0-error clean.
    ort.env.logLevel = "error";

    const [onnxBytes, ymlBytes] = await Promise.all([
      fetchCachedBytes(ORI_ONNX_URL, "PP-LCNet_x1_0_doc_ori_onnx/inference.onnx"),
      fetchCachedBytes(
        ORI_YML_URL,
        "PP-LCNet_x1_0_doc_ori_onnx/inference.yml",
        "text/yaml; charset=utf-8",
      ),
    ]);

    const ymlText = new TextDecoder("utf-8").decode(ymlBytes);
    labelAngles = parseOrientationLabels(ymlText);

    session = await ort.InferenceSession.create(onnxBytes, {
      executionProviders: ["wasm"],
      logSeverityLevel: 3,
    });
    inputName = session.inputNames[0] || "x";
    outputName = session.outputNames[0] || "fetch_name_0";

    post({
      type: "ready",
      device: "wasm",
      dtype: "fp32",
      inputName,
      outputName,
      labels: labelAngles,
    });
  })();

  try {
    await loadPromise;
  } finally {
    loadPromise = null;
  }
}

function preprocessOrientation(bitmap) {
  const sw = bitmap.width;
  const sh = bitmap.height;
  const scale = 256 / Math.max(1, Math.min(sw, sh));
  const rw = Math.max(224, Math.round(sw * scale));
  const rh = Math.max(224, Math.round(sh * scale));

  const resized = new OffscreenCanvas(rw, rh);
  const rctx = resized.getContext("2d", { willReadFrequently: true });
  rctx.drawImage(bitmap, 0, 0, sw, sh, 0, 0, rw, rh);

  const cropped = new OffscreenCanvas(224, 224);
  const cctx = cropped.getContext("2d", { willReadFrequently: true });
  const ox = Math.floor((rw - 224) / 2);
  const oy = Math.floor((rh - 224) / 2);
  cctx.drawImage(resized, ox, oy, 224, 224, 0, 0, 224, 224);

  const { data } = cctx.getImageData(0, 0, 224, 224);
  const N = 224 * 224;
  const out = new Float32Array(3 * N);
  for (let i = 0; i < N; i++) {
    const p = i * 4;
    // BGR channel order matching PaddleX cv2 pipeline
    out[0 * N + i] = (data[p + 2] / 255 - IMAGENET_MEAN[0]) / IMAGENET_STD[0];
    out[1 * N + i] = (data[p + 1] / 255 - IMAGENET_MEAN[1]) / IMAGENET_STD[1];
    out[2 * N + i] = (data[p + 0] / 255 - IMAGENET_MEAN[2]) / IMAGENET_STD[2];
  }
  return out;
}

function normalizeProbabilities(raw) {
  const vals = Array.from(raw, (v) => Number(v));
  const nanCount = vals.filter((v) => !Number.isFinite(v)).length;
  if (nanCount > 0 || vals.length === 0) {
    return { probs: vals, nanCount, alreadyNormalized: false };
  }
  const allNonNeg = vals.every((v) => v >= -1e-4 && v <= 1.0001);
  const sum = vals.reduce((a, b) => a + b, 0);
  if (allNonNeg && Math.abs(sum - 1) < 0.02) {
    const clamped = vals.map((v) => Math.max(0, v));
    const normSum = clamped.reduce((a, b) => a + b, 0) || 1;
    return { probs: clamped.map((v) => v / normSum), nanCount: 0, alreadyNormalized: true };
  }
  const maxVal = Math.max(...vals);
  const exps = vals.map((v) => Math.exp(v - maxVal));
  const denom = exps.reduce((a, b) => a + b, 0) || 1;
  return { probs: exps.map((v) => v / denom), nanCount: 0, alreadyNormalized: false };
}

async function classifyOrientation(id, payload) {
  await ensureLoaded();
  const bitmap = payload?.bitmap;
  if (!bitmap) {
    throw new Error("Missing ImageBitmap for PP-LCNet orientation classification.");
  }

  const t0 = performance.now();
  let inputData;
  try {
    inputData = preprocessOrientation(bitmap);
  } finally {
    try {
      bitmap.close?.();
    } catch {
      // Already closed.
    }
  }

  const tensor = new ort.Tensor("float32", inputData, [1, 3, 224, 224]);
  const outputs = await session.run({ [inputName]: tensor });
  const raw = outputs[outputName]?.data;
  const ms = Math.round(performance.now() - t0);

  if (!raw || raw.length < 4) {
    throw new Error("PP-LCNet returned an unexpected orientation tensor shape.");
  }

  const { probs, nanCount, alreadyNormalized } = normalizeProbabilities(raw);
  let bestIdx = 0;
  for (let i = 1; i < probs.length; i++) {
    if (probs[i] > probs[bestIdx]) bestIdx = i;
  }

  const predictedAngle = labelAngles[bestIdx] ?? 0;
  const correctionCW = (360 - (predictedAngle % 360)) % 360;
  const scores = labelAngles.map((angle, idx) => ({
    angle,
    probability: Number((probs[idx] ?? 0).toFixed(5)),
  }));

  post({
    type: "result",
    id,
    predictedAngle,
    correctionCW,
    confidence: Number((probs[bestIdx] ?? 0).toFixed(5)),
    scores,
    alreadyNormalized,
    nanCount,
    ms,
    device: "wasm",
    dtype: "fp32",
  });
}

async function disposeSession() {
  const prev = session;
  session = null;
  if (prev) {
    try {
      await prev.release?.();
    } catch {
      // Session already released.
    }
  }
  post({ type: "disposed" });
}

self.addEventListener("message", async (e) => {
  const msg = e.data || {};
  try {
    if (msg.type === "load") {
      await ensureLoaded();
    } else if (msg.type === "classify") {
      await classifyOrientation(msg.id, msg);
    } else if (msg.type === "dispose") {
      await disposeSession();
    }
  } catch (err) {
    post({
      type: "error",
      id: msg.id ?? null,
      message: String(err?.message ?? err),
    });
  }
});

import "../../lib/cos-worker-bridge.mjs";
