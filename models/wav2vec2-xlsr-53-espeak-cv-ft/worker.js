// Wav2Vec2 XLSR-53 eSpeak IPA Phoneme Recognition Web Worker.
//
// Upstream: facebook/wav2vec2-xlsr-53-espeak-cv-ft (Apache-2.0, Wav2Vec2ForCTC)
// ONNX:     air-air/xlsr-53-espeak-student-ONNX (76.81 MB q4 WASM, 8-layer distilled student)
// Runtime:  Shared Transformers.js 3.7.5 pin via ../../lib/webai.js (no local pin override)
//
// WHY AutoFeatureExtractor + AutoModelForCTC + vocab.json INSTEAD OF pipeline():
// tokenizer_class = Wav2Vec2PhonemeCTCTokenizer is absent in Transformers.js 3.7.5 and the repo
// ships no tokenizer.json, so pipeline("automatic-speech-recognition") throws. Loading the real
// Wav2Vec2FeatureExtractor + Wav2Vec2ForCTC ONNX graph directly and fetching vocab.json (392 IPA
// tokens) runs real CTC inference AND exposes raw 20 ms frame posteriors, entropy, and timings.

import { TRANSFORMERS_URL } from "../../lib/webai.js";
import {
  decodeCtcLogits,
  MIN_AUDIO_SAMPLES,
  MODEL_DEVICE,
  MODEL_DTYPE,
  MODEL_ID,
  parseVocabJson,
  SAMPLE_RATE,
  VOCAB_URL,
} from "./phoneme-core.mjs";

const LITERAL_MODEL_ID = "air-air/xlsr-53-espeak-student-ONNX";
const TRANSFORMERS_CACHE_NAME = "transformers-cache";

let mod = null;
let featureExtractor = null;
let model = null;
let idToToken = null;
let loadingPromise = null;
let loadEpoch = 0;
let disposeEpoch = 0;

// Strictly FIFO serialization of all ONNX Runtime WASM operations (load, run, dispose).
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

async function fetchVocabCached() {
  if ("caches" in self) {
    try {
      const cache = await caches.open(TRANSFORMERS_CACHE_NAME);
      const cached = await cache.match(VOCAB_URL);
      if (cached && cached.ok) {
        return parseVocabJson(await cached.json());
      }
      const res = await fetch(VOCAB_URL);
      if (!res.ok) {
        throw new Error(`Failed to fetch vocab.json (${res.status})`);
      }
      try {
        await cache.put(VOCAB_URL, res.clone());
      } catch { /* ignore storage quota errors on small vocab */ }
      return parseVocabJson(await res.json());
    } catch (err) {
      // Fall through to plain fetch if Cache Storage is unavailable (e.g. restricted context).
      if (err?.message?.includes("Failed to fetch vocab.json")) throw err;
    }
  }
  const res = await fetch(VOCAB_URL);
  if (!res.ok) {
    throw new Error(`Failed to fetch vocab.json (${res.status})`);
  }
  return parseVocabJson(await res.json());
}

async function releaseCurrentModel() {
  const oldModel = model;
  model = null;
  featureExtractor = null;
  idToToken = null;
  if (oldModel) {
    try {
      await oldModel.dispose?.();
    } catch { /* ignore disposal errors */ }
  }
}

async function ensureLoaded({ emitReady = true, loadId = null, reqDispose = disposeEpoch } = {}) {
  if (reqDispose !== disposeEpoch) {
    throw makeCancelError("XLSR phoneme load cancelled by dispose");
  }
  if (model && featureExtractor && idToToken) {
    const info = { device: MODEL_DEVICE, dtype: MODEL_DTYPE, vocabSize: idToToken.length };
    if (emitReady) post({ type: "ready", ...info, loadId });
    return info;
  }
  if (loadingPromise) {
    const res = await loadingPromise;
    if (emitReady && model && reqDispose === disposeEpoch) {
      post({ type: "ready", ...res, loadId });
    }
    return res;
  }

  const myLoadEpoch = ++loadEpoch;
  const myDisposeEpoch = reqDispose;
  const isStale = () => myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch;

  const task = (async () => {
    if (!mod) mod = await import(TRANSFORMERS_URL);
    if (isStale()) {
      throw makeCancelError("XLSR phoneme load cancelled by dispose or newer load");
    }

    const { AutoFeatureExtractor, AutoModelForCTC, env } = mod;
    env.allowLocalModels = false;

    const loadedVocab = await fetchVocabCached();
    if (isStale()) {
      throw makeCancelError("XLSR phoneme load cancelled by dispose or newer load");
    }

    const loadedExtractor = await AutoFeatureExtractor.from_pretrained(LITERAL_MODEL_ID, {
      progress_callback: (p) => {
        if (!isStale()) postProgress(p);
      },
    });
    if (isStale()) {
      throw makeCancelError("XLSR phoneme load cancelled by dispose or newer load");
    }

    const loadedModel = await AutoModelForCTC.from_pretrained(LITERAL_MODEL_ID, {
      device: MODEL_DEVICE,
      dtype: MODEL_DTYPE,
      progress_callback: (p) => {
        if (!isStale()) postProgress(p);
      },
    });
    if (isStale()) {
      try {
        await loadedModel?.dispose?.();
      } catch { /* ignore */ }
      throw makeCancelError("XLSR phoneme load cancelled by dispose or newer load");
    }

    idToToken = loadedVocab;
    featureExtractor = loadedExtractor;
    model = loadedModel;
    return { device: MODEL_DEVICE, dtype: MODEL_DTYPE, vocabSize: idToToken.length };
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

function normalizeAudioInput(rawAudio) {
  if (!(rawAudio instanceof Float32Array)) {
    throw new Error("Audio input must be a 16 kHz mono Float32Array");
  }
  if (rawAudio.length === 0) {
    throw new Error("Audio clip is empty");
  }
  if (rawAudio.length >= MIN_AUDIO_SAMPLES) return rawAudio;
  const padded = new Float32Array(MIN_AUDIO_SAMPLES);
  padded.set(rawAudio);
  return padded;
}

async function runInference(id, rawAudio, audioDur, opts = {}, reqDispose = disposeEpoch) {
  if (reqDispose !== disposeEpoch) {
    throw makeCancelError("XLSR phoneme inference cancelled by dispose");
  }
  await ensureLoaded({ emitReady: false, reqDispose });
  if (reqDispose !== disposeEpoch || !model || !featureExtractor || !idToToken) {
    throw makeCancelError("XLSR phoneme inference cancelled by dispose");
  }

  const audio = normalizeAudioInput(rawAudio);
  const t0 = performance.now();
  const inputs = await featureExtractor(audio);
  if (reqDispose !== disposeEpoch || !model) {
    throw makeCancelError("XLSR phoneme inference cancelled by dispose");
  }
  const { logits } = await model(inputs);
  const inferMs = Math.round(performance.now() - t0);

  if (reqDispose !== disposeEpoch) {
    throw makeCancelError("XLSR phoneme inference cancelled by dispose");
  }

  const dims = Array.from(logits.dims || []);
  const numFrames = dims[1] ?? 0;
  const vocabSize = dims[2] ?? 0;
  const audioSec = Number.isFinite(audioDur) && audioDur > 0 ? audioDur : audio.length / SAMPLE_RATE;

  const decoded = decodeCtcLogits(logits.data, numFrames, vocabSize, idToToken, audioSec, {
    confidenceThreshold: opts?.confidenceThreshold ?? 0.0,
    mergeDuplicates: opts?.mergeDuplicates !== false,
    topK: opts?.topK ?? 3,
  });

  post({
    type: "result",
    id,
    modelId: MODEL_ID,
    device: MODEL_DEVICE,
    dtype: MODEL_DTYPE,
    dims,
    inferMs,
    ipa: decoded.ipa,
    phonemes: decoded.phonemes,
    frames: decoded.frames,
    stats: decoded.stats,
  });
}

self.addEventListener("message", async (e) => {
  const data = e.data || {};
  const { type, id } = data;
  try {
    if (type === "load") {
      const reqDispose = disposeEpoch;
      await enqueueOp(() => ensureLoaded({ emitReady: true, loadId: id ?? null, reqDispose }));
    } else if (type === "run") {
      const reqDispose = disposeEpoch;
      await enqueueOp(() => runInference(id, data.audio, data.audioDur, data.opts, reqDispose));
    } else if (type === "dispose") {
      disposeEpoch += 1;
      loadEpoch += 1;
      loadingPromise = null;
      await enqueueOp(async () => {
        await releaseCurrentModel();
        post({ type: "disposed", id: id ?? null });
      });
    }
  } catch (err) {
    if (err?.cancelledByEpoch) return;
    post({
      type: "error",
      id: id ?? null,
      message: String(err?.message ?? err),
    });
  }
});
