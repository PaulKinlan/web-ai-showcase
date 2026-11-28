// WeSpeaker ResNet34-LM Web Worker — off-main-thread 256-d speaker voiceprint extraction
// via shared ../../lib/webai.js (Transformers.js 3.7.5, CPU WASM q8, 6.69 MB).
//
// Upstream: Wespeaker/wespeaker-voxceleb-resnet34-LM (CC-BY-4.0)
// ONNX:     onnx-community/wespeaker-voxceleb-resnet34-LM (q8 WASM, 6.69 MB)
// API:      AutoFeatureExtractor (WeSpeakerFeatureExtractor, 16 kHz, 80-bin fbank)
//           + AutoModel (ResNet34-LM) -> L2-normalized last_hidden_state [1, 256].

import { TRANSFORMERS_URL } from "../../lib/webai.js";
import {
  EMBEDDING_DIM,
  FBANK_BINS,
  l2Normalize,
  MIN_SAMPLES,
  SAMPLE_RATE,
  WASM_DTYPE,
  WASM_SIZE_MB,
} from "./wespeaker-core.mjs";

let featureExtractor = null;
let model = null;
let device = "wasm";
let loadingPromise = null;
let loadEpoch = 0;
let disposeEpoch = 0;

// Strictly FIFO serialization of all ONNX Runtime model operations (load, embed, dispose).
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

function post(msg) {
  self.postMessage(msg);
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
  if (finished || now - prev >= 150) {
    lastProgressAt.set(key, now);
    post({ type: "progress", p });
  }
}

async function disposeLoaded() {
  const prevModel = model;
  model = null;
  featureExtractor = null;
  loadingPromise = null;
  if (prevModel) {
    try {
      await prevModel.dispose?.();
    } catch { /* ignore disposal errors on teardown */ }
  }
}

async function ensureLoaded({ emitReady = true } = {}) {
  if (model && featureExtractor) {
    if (emitReady) {
      post({
        type: "ready",
        device,
        dtype: WASM_DTYPE,
        sizeMB: WASM_SIZE_MB,
        dim: EMBEDDING_DIM,
        sampleRate: SAMPLE_RATE,
        fbankBins: FBANK_BINS,
      });
    }
    return { model, featureExtractor };
  }

  if (loadingPromise) {
    const existing = await loadingPromise;
    if (emitReady && model && featureExtractor) {
      post({
        type: "ready",
        device,
        dtype: WASM_DTYPE,
        sizeMB: WASM_SIZE_MB,
        dim: EMBEDDING_DIM,
        sampleRate: SAMPLE_RATE,
        fbankBins: FBANK_BINS,
      });
    }
    return existing;
  }

  const myLoadEpoch = ++loadEpoch;
  const myDisposeEpoch = disposeEpoch;

  const task = (async () => {
    const { AutoFeatureExtractor, AutoModel, env } = await import(TRANSFORMERS_URL);
    env.allowLocalModels = false;

    const loadedExtractor = await AutoFeatureExtractor.from_pretrained(
      "onnx-community/wespeaker-voxceleb-resnet34-LM",
      {
        progress_callback: postProgress,
      },
    );

    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
      throw makeCancelError("Model load cancelled by dispose or newer load");
    }

    const loadedModel = await AutoModel.from_pretrained(
      "onnx-community/wespeaker-voxceleb-resnet34-LM",
      {
        device: "wasm",
        dtype: "q8",
        progress_callback: postProgress,
      },
    );

    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
      try {
        await loadedModel?.dispose?.();
      } catch { /* ignore */ }
      throw makeCancelError("Model load cancelled by dispose or newer load");
    }

    featureExtractor = loadedExtractor;
    model = loadedModel;
    device = "wasm";
    return { model, featureExtractor };
  })();

  loadingPromise = task;
  try {
    const resolved = await task;
    if (emitReady && myLoadEpoch === loadEpoch && myDisposeEpoch === disposeEpoch) {
      post({
        type: "ready",
        device,
        dtype: WASM_DTYPE,
        sizeMB: WASM_SIZE_MB,
        dim: EMBEDDING_DIM,
        sampleRate: SAMPLE_RATE,
        fbankBins: FBANK_BINS,
      });
    }
    return resolved;
  } finally {
    if (loadingPromise === task) {
      loadingPromise = null;
    }
  }
}

function ensureMinAudioLength(audio) {
  const src = audio instanceof Float32Array ? audio : Float32Array.from(audio || []);
  if (src.length >= MIN_SAMPLES) return src;
  const padded = new Float32Array(MIN_SAMPLES);
  padded.set(src);
  return padded;
}

/**
 * Extract L2-normalized 256-d WeSpeaker ResNet34-LM voiceprints for one or more 16 kHz mono clips.
 */
async function embed({ id, clips = [] }) {
  const myDisposeEpoch = disposeEpoch;
  if (!model || !featureExtractor) {
    await ensureLoaded({ emitReady: false });
  }
  const myLoadEpoch = loadEpoch;
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !model || !featureExtractor) {
    throw makeCancelError("Embed cancelled by dispose or reload");
  }

  const list = Array.isArray(clips) ? clips : [];
  if (list.length === 0) {
    post({
      type: "result",
      id,
      keys: [],
      embeddings: [],
      rawNorms: [],
      postNorms: [],
      fbankFrames: [],
      durationsSec: [],
      finiteCounts: [],
      dim: EMBEDDING_DIM,
      ms: 0,
      device,
      dtype: WASM_DTYPE,
    });
    return;
  }

  const t0 = performance.now();
  const keys = [];
  const embeddings = [];
  const rawNorms = [];
  const postNorms = [];
  const fbankFrames = [];
  const durationsSec = [];
  const finiteCounts = [];
  let dim = EMBEDDING_DIM;

  for (let i = 0; i < list.length; i++) {
    if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !model || !featureExtractor) {
      throw makeCancelError("Embed cancelled mid-batch by dispose or reload");
    }

    const item = list[i];
    const audio = ensureMinAudioLength(item?.audio);
    const inputs = await featureExtractor(audio);

    if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !model) {
      throw makeCancelError("Embed cancelled after feature extraction");
    }

    const out = await model(inputs);

    if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
      throw makeCancelError("Embed result discarded after dispose or reload");
    }

    const hidden = out?.last_hidden_state;
    if (!hidden || !hidden.data || !hidden.dims) {
      throw new Error("WeSpeaker model returned no last_hidden_state tensor");
    }
    dim = hidden.dims[hidden.dims.length - 1] || EMBEDDING_DIM;
    const rawVec = hidden.data.subarray(0, dim);

    let finiteCount = 0;
    for (let k = 0; k < rawVec.length; k++) {
      if (Number.isFinite(rawVec[k])) finiteCount += 1;
    }

    const { vector: unitVec, norm: rawNorm } = l2Normalize(rawVec);
    let postSq = 0;
    for (let k = 0; k < unitVec.length; k++) postSq += unitVec[k] * unitVec[k];

    const frames = inputs?.input_features?.dims?.[1] ?? 0;
    keys.push(item?.key ?? `clip-${i + 1}`);
    embeddings.push(Array.from(unitVec));
    rawNorms.push(rawNorm);
    postNorms.push(Math.sqrt(postSq));
    fbankFrames.push(frames);
    durationsSec.push((item?.audio?.length || audio.length) / SAMPLE_RATE);
    finiteCounts.push(finiteCount);
  }

  const ms = Math.round(performance.now() - t0);
  post({
    type: "result",
    id,
    keys,
    embeddings,
    rawNorms,
    postNorms,
    fbankFrames,
    durationsSec,
    finiteCounts,
    dim,
    ms,
    device,
    dtype: WASM_DTYPE,
  });
}

self.addEventListener("message", (e) => {
  const msg = e.data;
  if (!msg || typeof msg.type !== "string") return;

  if (msg.type === "load") {
    enqueueOp(async () => {
      try {
        await ensureLoaded({ emitReady: true });
      } catch (err) {
        if (err?.cancelledByEpoch) return;
        post({ type: "error", id: null, message: String(err?.message ?? err) });
      }
    });
  } else if (msg.type === "embed") {
    enqueueOp(async () => {
      try {
        await embed(msg);
      } catch (err) {
        if (err?.cancelledByEpoch) return;
        post({ type: "error", id: msg.id ?? null, message: String(err?.message ?? err) });
      }
    });
  } else if (msg.type === "dispose") {
    disposeEpoch += 1;
    loadEpoch += 1;
    enqueueOp(async () => {
      await disposeLoaded();
      post({ type: "disposed" });
    });
  }
});
