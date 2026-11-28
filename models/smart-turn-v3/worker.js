// Smart-Turn v3 semantic end-of-turn worker — runs Whisper 80-bin log-mel feature extraction and
// ONNX Runtime Web WASM inference strictly off the main thread.
//
// Upstream model: pipecat-ai/smart-turn-v3 (BSD-2-Clause, Whisper Tiny encoder ~8M + linear head)
// ONNX weights:   onnx-community/smart-turn-v3-ONNX · onnx/model_quantized.onnx (8.58 MB q8)
// Runtime:        onnxruntime-web@1.21.0 (isolated raw-ORT worker pin; transformers.js 3.7.5 has no
//                 WhisperForAudioClassification class) + AutoFeatureExtractor from shared TRANSFORMERS_URL
// Audio contract: 16,000 Hz mono Float32Array, last 8.0 s (128,000 samples) LEFT-PADDED with zeros
//                 so the latest speech ends right-aligned at frame 800.
// Tensor shape:   input_features [1, 80, 800] float32 -> logits [1, 1] float32 -> sigmoid(logit)

import { TRANSFORMERS_URL } from "/web-ai-showcase/lib/webai.js";
import {
  classifyTurn,
  DEFAULT_THRESHOLD,
  describeWindowAlignment,
  generateSlidingWindows,
  leftPadTo8s,
  MEL_BINS,
  MEL_FRAMES,
  MODEL_FILE,
  MODEL_REPO,
  rightPadTo8s,
  SAMPLE_RATE,
  sigmoid,
  WINDOW_SAMPLES,
} from "./smart-turn-core.mjs";

const ORT_URL = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/ort.wasm.min.mjs";
const ORT_WASM = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/";
const MODEL_URL = `https://huggingface.co/${MODEL_REPO}/resolve/main/${MODEL_FILE}`;
const CACHE_NAME = "smart-turn-v3-onnx-cache";

let ort = null;
let session = null;
let extractor = null;
let inputName = "input_features";
let outputName = "logits";
let loadPromise = null;

// Strictly FIFO serialization queue for all ONNX Runtime WASM session operations.
let opQueue = Promise.resolve();
let activeScanJobId = 0;
const cancelledScanIds = new Set();

function post(msg, transfer = []) {
  self.postMessage(msg, transfer);
}

function enqueueOp(fn) {
  const next = opQueue.then(fn, fn);
  opQueue = next.catch(() => {});
  return next;
}

/**
 * Fetch and cache onnx/model_quantized.onnx inside Cache Storage under its exact Hugging Face URL
 * so lib/model-cache.js auto-initialises on repeat visits and Clear cached model works cleanly.
 */
async function fetchCachedOnnx() {
  post({ type: "progress", p: { status: "initiate", name: MODEL_REPO, file: MODEL_FILE } });

  let cache = null;
  try {
    if ("caches" in self) {
      cache = await caches.open(CACHE_NAME);
      const hit = await cache.match(MODEL_URL);
      if (hit) {
        const ab = await hit.arrayBuffer();
        post({
          type: "progress",
          p: {
            status: "progress",
            name: MODEL_REPO,
            file: MODEL_FILE,
            loaded: ab.byteLength,
            total: ab.byteLength,
            progress: 100,
          },
        });
        post({
          type: "progress",
          p: { status: "done", name: MODEL_REPO, file: MODEL_FILE, loaded: ab.byteLength, total: ab.byteLength },
        });
        return new Uint8Array(ab);
      }
    }
  } catch {
    cache = null; // Cache Storage unavailable (private mode); proceed with network fetch.
  }

  let lastErr = null;
  for (let attempt = 0; attempt < 3; attempt++) {
    try {
      const net = await fetch(MODEL_URL);
      if (!net.ok || !net.body) {
        throw new Error(`HTTP ${net.status} downloading ${MODEL_FILE}`);
      }
      const total = Number(net.headers.get("content-length")) || 0;
      const reader = net.body.getReader();
      const chunks = [];
      let received = 0;
      let lastReport = 0;

      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        chunks.push(value);
        received += value.length;
        const now = performance.now();
        if (now - lastReport >= 60 || (total > 0 && received >= total)) {
          lastReport = now;
          const denom = total || received;
          post({
            type: "progress",
            p: {
              status: "progress",
              name: MODEL_REPO,
              file: MODEL_FILE,
              loaded: received,
              total: denom,
              progress: denom > 0 ? (received / denom) * 100 : 0,
            },
          });
        }
      }

      if (total > 0 && received < total) {
        throw new Error(`Truncated download for ${MODEL_FILE} (${received}/${total} bytes)`);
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
            MODEL_URL,
            new Response(buf, {
              headers: {
                "content-length": String(received),
                "content-type": "application/octet-stream",
              },
            }),
          );
        } catch {
          // Storage quota exceeded or opaque cache failure; inference still proceeds cleanly.
        }
      }

      post({
        type: "progress",
        p: {
          status: "progress",
          name: MODEL_REPO,
          file: MODEL_FILE,
          loaded: received,
          total: received,
          progress: 100,
        },
      });
      post({
        type: "progress",
        p: { status: "done", name: MODEL_REPO, file: MODEL_FILE, loaded: received, total: received },
      });
      return buf;
    } catch (err) {
      lastErr = err;
      if (attempt < 2) {
        await new Promise((r) => setTimeout(r, 1000 * (attempt + 1)));
      }
    }
  }
  throw lastErr;
}

async function importWithRetry(url, attempts = 3) {
  let lastErr = null;
  for (let i = 0; i < attempts; i++) {
    try {
      return await import(url);
    } catch (err) {
      lastErr = err;
      if (i < attempts - 1) {
        await new Promise((r) => setTimeout(r, 800 * (i + 1)));
      }
    }
  }
  throw lastErr;
}

async function ensureLoaded() {
  if (session && extractor) return;
  if (!loadPromise) {
    loadPromise = (async () => {
      const [tfMod, ortMod] = await Promise.all([
        importWithRetry(TRANSFORMERS_URL),
        importWithRetry(ORT_URL),
      ]);
      tfMod.env.allowLocalModels = false;
      ort = ortMod;
      ort.env.wasm.wasmPaths = ORT_WASM;
      ort.env.wasm.numThreads = 1; // Safe without COOP/COEP headers on static GitHub Pages hosts.

      const [feat, onnxBytes] = await Promise.all([
        tfMod.AutoFeatureExtractor.from_pretrained(MODEL_REPO, {
          progress_callback: (p) => post({ type: "progress", p }),
        }),
        fetchCachedOnnx(),
      ]);

      extractor = feat;
      session = await ort.InferenceSession.create(onnxBytes, {
        executionProviders: ["wasm"],
      });
      inputName = session.inputNames.includes("input_features")
        ? "input_features"
        : session.inputNames[0];
      outputName = session.outputNames.includes("logits")
        ? "logits"
        : session.outputNames[0];
    })().catch((err) => {
      loadPromise = null;
      session = null;
      extractor = null;
      throw err;
    });
  }
  await loadPromise;
}

/**
 * Downsample the real [1, 80, 800] Whisper log-mel spectrogram into a compact [rows, cols]
 * Float32Array for responsive main-thread Canvas 2D inspection.
 */
function downsampleMelPreview(melData, rows = MEL_BINS, cols = MEL_FRAMES, outRows = 40, outCols = 160) {
  const preview = new Float32Array(outRows * outCols);
  const rScale = rows / outRows;
  const cScale = cols / outCols;
  for (let r = 0; r < outRows; r++) {
    const r0 = Math.floor(r * rScale);
    const r1 = Math.min(rows, Math.max(r0 + 1, Math.floor((r + 1) * rScale)));
    for (let c = 0; c < outCols; c++) {
      const c0 = Math.floor(c * cScale);
      const c1 = Math.min(cols, Math.max(c0 + 1, Math.floor((c + 1) * cScale)));
      let sum = 0;
      let count = 0;
      for (let rr = r0; rr < r1; rr++) {
        const rowOff = rr * cols;
        for (let cc = c0; cc < c1; cc++) {
          sum += melData[rowOff + cc];
          count++;
        }
      }
      preview[r * outCols + c] = count > 0 ? sum / count : 0;
    }
  }
  return { data: preview, rows: outRows, cols: outCols };
}

/**
 * Core single-window inference pipeline:
 *   1) Frame 16 kHz mono PCM into an 8.0 s (128,000-sample) window (left-padded by default).
 *   2) Compute Whisper 80-bin log-mel spectrogram [1, 80, 800] via AutoFeatureExtractor.
 *   3) Run Smart-Turn v3 q8 ONNX graph via onnxruntime-web WASM -> raw logit -> sigmoid prob.
 */
async function predictWindow(pcm, {
  sr = SAMPLE_RATE,
  threshold = DEFAULT_THRESHOLD,
  paddingMode = "left",
  includeMelPreview = false,
} = {}) {
  await ensureLoaded();
  const t0 = performance.now();

  const align = describeWindowAlignment(pcm?.length ?? 0, sr);
  const windowed = paddingMode === "right"
    ? rightPadTo8s(pcm, sr)
    : leftPadTo8s(pcm, sr);

  const tExt0 = performance.now();
  const features = await extractor(windowed);
  const extractMs = Math.round(performance.now() - tExt0);

  const melTensor = features?.input_features;
  if (!melTensor || !melTensor.data) {
    throw new Error("WhisperFeatureExtractor did not return input_features.");
  }
  const dims = Array.from(melTensor.dims || [1, MEL_BINS, MEL_FRAMES]);
  const melData = melTensor.data instanceof Float32Array
    ? melTensor.data
    : new Float32Array(melTensor.data);

  const tInf0 = performance.now();
  const inputTensor = new ort.Tensor("float32", melData, dims);
  const out = await session.run({ [inputName]: inputTensor });
  const inferMs = Math.round(performance.now() - tInf0);

  const outTensor = out[outputName];
  if (!outTensor || !outTensor.data || outTensor.data.length === 0) {
    throw new Error(`ONNX session returned empty output "${outputName}".`);
  }
  const logit = Number(outTensor.data[0]);
  const prob = sigmoid(logit);
  const cls = classifyTurn(prob, threshold);
  const ms = Math.round(performance.now() - t0);

  const melPreview = includeMelPreview
    ? downsampleMelPreview(melData, dims[1] || MEL_BINS, dims[2] || MEL_FRAMES)
    : null;

  return {
    logit,
    prob: cls.prob,
    complete: cls.complete,
    label: cls.label,
    shortLabel: cls.shortLabel,
    confidence: cls.confidence,
    threshold: cls.threshold,
    ms,
    extractMs,
    inferMs,
    inputShape: dims,
    outputShape: Array.from(outTensor.dims || [1, 1]),
    paddingMode: paddingMode === "right" ? "right" : "left",
    speechSamples: align.speechSamples,
    padSamples: align.padSamples,
    truncatedSamples: align.truncatedSamples,
    durationSec: align.durationSec,
    device: "wasm",
    melPreview,
  };
}

async function handlePredict(id, pcm, opts = {}) {
  const res = await predictWindow(pcm, opts);
  const transfer = [];
  let melPayload = null;
  if (res.melPreview) {
    melPayload = {
      data: res.melPreview.data,
      rows: res.melPreview.rows,
      cols: res.melPreview.cols,
    };
    transfer.push(res.melPreview.data.buffer);
  }
  post(
    {
      type: "result",
      mode: "predict",
      id,
      logit: res.logit,
      prob: res.prob,
      complete: res.complete,
      label: res.label,
      shortLabel: res.shortLabel,
      confidence: res.confidence,
      threshold: res.threshold,
      ms: res.ms,
      extractMs: res.extractMs,
      inferMs: res.inferMs,
      inputShape: res.inputShape,
      outputShape: res.outputShape,
      paddingMode: res.paddingMode,
      speechSamples: res.speechSamples,
      padSamples: res.padSamples,
      truncatedSamples: res.truncatedSamples,
      durationSec: res.durationSec,
      device: res.device,
      melPreview: melPayload,
    },
    transfer,
  );
}

async function handleScanTimeline(id, pcm, opts = {}) {
  await ensureLoaded();
  const sr = Number(opts.sr) > 0 ? Number(opts.sr) : SAMPLE_RATE;
  const stepSec = Number(opts.stepSec) > 0 ? Number(opts.stepSec) : 0.5;
  const minSec = Number(opts.minSec) > 0 ? Number(opts.minSec) : stepSec;
  const threshold = Number.isFinite(Number(opts.threshold)) ? Number(opts.threshold) : DEFAULT_THRESHOLD;

  const windows = generateSlidingWindows(pcm, { stepSec, minSec, sr });
  const timeline = [];
  const t0 = performance.now();
  let cancelled = false;

  for (let i = 0; i < windows.length; i++) {
    if (cancelledScanIds.has(id) || activeScanJobId !== id) {
      cancelled = true;
      break;
    }
    const w = windows[i];
    const slice = pcm.subarray(0, w.sampleEnd);
    const res = await predictWindow(slice, { sr, threshold, paddingMode: "left", includeMelPreview: false });
    if (cancelledScanIds.has(id) || activeScanJobId !== id) {
      cancelled = true;
      break;
    }
    const point = {
      index: w.index,
      tSec: w.tSec,
      frac: w.frac,
      prob: res.prob,
      logit: res.logit,
      complete: res.complete,
      label: res.label,
      ms: res.ms,
      extractMs: res.extractMs,
      inferMs: res.inferMs,
    };
    timeline.push(point);
    post({
      type: "scanProgress",
      id,
      step: i + 1,
      total: windows.length,
      point,
    });
  }

  cancelledScanIds.delete(id);
  const totalMs = Math.round(performance.now() - t0);
  const meanWindowMs = timeline.length
    ? Math.round(timeline.reduce((acc, p) => acc + p.ms, 0) / timeline.length)
    : 0;

  post({
    type: "result",
    mode: "timeline",
    id,
    timeline,
    totalMs,
    meanWindowMs,
    cancelled,
    device: "wasm",
  });
}

async function handleDispose() {
  const old = session;
  session = null;
  extractor = null;
  loadPromise = null;
  if (old) {
    try {
      await old.release?.();
    } catch {
      // Ignore ORT release errors during teardown.
    }
  }
  post({ type: "disposed" });
}

self.addEventListener("message", async (e) => {
  const { type, id } = e.data || {};
  try {
    if (type === "cancel") {
      if (id != null) cancelledScanIds.add(id);
      if (id == null || activeScanJobId === id) activeScanJobId = 0;
      return;
    }
    if (type === "load") {
      await ensureLoaded();
      // Always emit ready even when already initialised so coalesced or retried callers never stall.
      post({
        type: "ready",
        device: "wasm",
        inputNames: session ? [...session.inputNames] : [inputName],
        outputNames: session ? [...session.outputNames] : [outputName],
        sampleRate: SAMPLE_RATE,
        windowSamples: WINDOW_SAMPLES,
      });
    } else if (type === "predict") {
      await enqueueOp(() => handlePredict(id, e.data.pcm, e.data.opts));
    } else if (type === "scanTimeline") {
      activeScanJobId = id;
      cancelledScanIds.delete(id);
      await enqueueOp(() => handleScanTimeline(id, e.data.pcm, e.data.opts));
    } else if (type === "dispose") {
      activeScanJobId = 0;
      await enqueueOp(() => handleDispose());
    }
  } catch (err) {
    console.error("[smart-turn-v3 worker] error:", err);
    post({ type: "error", id, message: String(err?.message ?? err) });
  }
});
