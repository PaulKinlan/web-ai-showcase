// Ultravox v0.5 Llama-3.2-1B Web Worker — ALL audio-to-LLM inference off the main thread.
// Model: onnx-community/ultravox-v0_5-llama-3_2-1b-ONNX (MIT, base fixie-ai/ultravox-v0_5-llama-3_2-1b).
//
// Runtime pin: @huggingface/transformers@4.3.2 scoped to THIS worker only — UltravoxProcessor and
// UltravoxModel (Whisper-large-v3-turbo encoder -> stack-8 SwiGLU projector -> Llama-3.2-1B) are
// absent from the shared lib/webai.js pin (3.7.5), which stays untouched.
//
// Stage 0 finding carried here: running onnx/audio_encoder_q4f16.onnx on Apple Metal-3 WebGPU silently
// zeroed 69/70 projected audio frames, so the model is loaded with SPLIT execution providers:
//   { audio_encoder: "wasm", embed_tokens: "webgpu", decoder_model_merged: "webgpu" }
// with an explicit dtype per module (q8 embed + q4f16 encoder/decoder = 1,382.7 MB when the adapter has
// shader-f16, else q8/q4/q4 = 1,534.8 MB). The page reports the active/total frame count of every
// audio_features tensor so a regression to zeroed frames is visible, never silent.
//
// Caching: resumable SHA-256-verified prefetch into "transformers-cache" (../../lib/model-prefetch.mjs)
// so lib/model-cache.js auto-initialises on warm visits; per-clip audio_features LRU cache so follow-up
// turns on the same clip skip the encoder entirely (~200 ms TTFT).

import { prefetchModel } from "../../lib/model-prefetch.mjs";
import { DEVICE_SPLIT, selectDtypeSplit } from "./ultravox-core.mjs";

const TRANSFORMERS_URL = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2";
const MAX_CACHED_CLIPS = 6;

let tjs = null;
let processor = null;
let model = null;
let info = null;
let loadingPromise = null;
let disposeEpoch = 0;
let opQueue = Promise.resolve();
let activeStopper = null;
let activeRunId = null;
const cancelledRuns = new Set();

const audioFeatureCache = new Map();
let activeClipKey = "";
let lastEncode = null;

function post(msg) {
  self.postMessage(msg);
}

function enqueueOp(fn) {
  const next = opQueue.then(fn, fn);
  opQueue = next.catch(() => {});
  return next;
}

function makeCancelError(message) {
  const err = new Error(message);
  err.cancelledByEpoch = true;
  err.isDisposed = true;
  return err;
}

const lastProgressAt = new Map();
function emitProgress(ev) {
  if (!ev) return;
  const status = ev.status || "progress";
  const file = String(ev.file || "");
  if (status === "progress") {
    const now = performance.now();
    const finished = ev.total && ev.loaded >= ev.total;
    if (!finished && now - (lastProgressAt.get(file) || 0) < 150) return;
    lastProgressAt.set(file, now);
  }
  const progress =
    ev.total > 0 && Number.isFinite(ev.loaded) ? Math.min(100, (ev.loaded / ev.total) * 100) : status === "done" ? 100 : 0;
  post({
    type: "progress",
    p: {
      status: status === "file-verifying" ? "progress" : status,
      name: "onnx-community/ultravox-v0_5-llama-3_2-1b-ONNX",
      file,
      loaded: Number(ev.loaded || 0),
      total: Number(ev.total || 0),
      progress,
    },
  });
}

async function detectWebGpu() {
  if (typeof navigator === "undefined" || !("gpu" in navigator)) {
    return { supported: false, hasF16: false, reason: "navigator.gpu is unavailable in this browser." };
  }
  try {
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) return { supported: false, hasF16: false, reason: "navigator.gpu.requestAdapter() returned null." };
    const ai = adapter.info || {};
    return {
      supported: true,
      hasF16: Boolean(adapter.features && adapter.features.has("shader-f16")),
      adapter: [ai.vendor, ai.architecture].filter(Boolean).join(" / ") || "WebGPU",
    };
  } catch (err) {
    return { supported: false, hasF16: false, reason: String(err?.message || err) };
  }
}

function describeError(err) {
  const raw = String(err?.message ?? err);
  if (/out of memory|OOM|Array buffer allocation failed|RuntimeError: memory/i.test(raw)) {
    return new Error(`Insufficient GPU or system memory for Ultravox v0.5 1B (~1,382.7 MB). Close heavy tabs and retry. (${raw})`);
  }
  if (/no available backend|Failed to get GPU adapter|requestAdapter|webgpu/i.test(raw)) {
    return new Error(`needs-webgpu: Ultravox's Llama-3.2-1B decoder needs a usable WebGPU adapter. (${raw})`);
  }
  return err instanceof Error ? err : new Error(raw);
}

function inspectAudioFeatures(tensor) {
  const dims = Array.isArray(tensor?.dims) ? Array.from(tensor.dims) : [];
  const data = tensor?.data;
  const totalFrames = dims.length >= 2 ? dims[dims.length - 2] : 0;
  const hidden = dims.length >= 1 ? dims[dims.length - 1] : 1;
  if (!data || typeof data.length !== "number" || !totalFrames) {
    return { dims, nanCount: 0, nonZeroFrames: 0, totalFrames, frameNorms: [] };
  }
  let nanCount = 0;
  let nonZeroFrames = 0;
  const frameNorms = new Array(totalFrames);
  for (let f = 0; f < totalFrames; f++) {
    let sq = 0;
    let nz = false;
    const base = f * hidden;
    for (let c = 0; c < hidden; c++) {
      const v = Number(data[base + c]);
      if (!Number.isFinite(v)) {
        nanCount++;
        continue;
      }
      if (v !== 0) nz = true;
      sq += v * v;
    }
    if (nz) nonZeroFrames++;
    frameNorms[f] = Number(Math.sqrt(sq).toFixed(3));
  }
  return { dims, nanCount, nonZeroFrames, totalFrames, frameNorms };
}

function installAudioFeatureCache(m) {
  const session = m?.sessions?.audio_encoder;
  if (!session || session.__uvxCache) return;
  const run = session.run.bind(session);
  session.run = async (feeds, ...rest) => {
    const key = activeClipKey;
    if (key && audioFeatureCache.has(key)) {
      const hit = audioFeatureCache.get(key);
      audioFeatureCache.delete(key);
      audioFeatureCache.set(key, hit);
      lastEncode = { audioEncoderMs: 0, audioCacheHit: true, ...hit.stats };
      return hit.out;
    }
    const t0 = performance.now();
    const out = await run(feeds, ...rest);
    const audioEncoderMs = Math.round(performance.now() - t0);
    const firstKey = Object.keys(out || {})[0];
    const stats = inspectAudioFeatures(firstKey ? out[firstKey] : null);
    if (key) {
      if (audioFeatureCache.size >= MAX_CACHED_CLIPS) audioFeatureCache.delete(audioFeatureCache.keys().next().value);
      audioFeatureCache.set(key, { out, stats });
    }
    lastEncode = { audioEncoderMs, audioCacheHit: false, ...stats };
    return out;
  };
  session.__uvxCache = true;
}

async function ensureLoaded({ loadId = null, reqEpoch = disposeEpoch } = {}) {
  if (reqEpoch !== disposeEpoch) throw makeCancelError("Ultravox load cancelled by release");
  if (model && processor && info) {
    post({ type: "ready", ...info, loadId });
    return info;
  }
  if (loadingPromise) {
    const i = await loadingPromise;
    post({ type: "ready", ...i, loadId });
    return i;
  }
  const isStale = () => reqEpoch !== disposeEpoch;
  const task = (async () => {
    const cap = await detectWebGpu();
    if (!cap.supported) throw new Error(`needs-webgpu: ${cap.reason}`);
    const split = selectDtypeSplit(cap.hasF16);
    try {
      await prefetchModel({
        modelId: "onnx-community/ultravox-v0_5-llama-3_2-1b-ONNX",
        files: split.files,
        onEvent: (ev) => {
          if (!isStale()) emitProgress(ev);
        },
      });
    } catch (prefetchErr) {
      if (isStale() || prefetchErr?.cancelledByEpoch) throw makeCancelError("Ultravox load cancelled by release");
      // paths-info metadata hiccup: fall through to Transformers.js' own (non-resumable) fetch.
    }
    if (isStale()) throw makeCancelError("Ultravox load cancelled by release");
    if (!tjs) {
      tjs = await import(TRANSFORMERS_URL);
      tjs.env.allowLocalModels = false;
    }
    const t0 = performance.now();
    const proc = await tjs.UltravoxProcessor.from_pretrained("onnx-community/ultravox-v0_5-llama-3_2-1b-ONNX", {
      progress_callback: (p) => {
        if (!isStale()) emitProgress(p);
      },
    });
    const m = await tjs.UltravoxModel.from_pretrained("onnx-community/ultravox-v0_5-llama-3_2-1b-ONNX", {
      device: { ...DEVICE_SPLIT },
      dtype: { ...split.dtype },
      progress_callback: (p) => {
        if (!isStale()) emitProgress(p);
      },
    });
    if (isStale()) {
      await m?.dispose?.().catch(() => {});
      throw makeCancelError("Ultravox load cancelled by release");
    }
    installAudioFeatureCache(m);
    processor = proc;
    model = m;
    return {
      device: "webgpu + wasm audio_encoder",
      deviceSplit: { ...DEVICE_SPLIT },
      dtype: split.summary,
      hasF16: cap.hasF16,
      adapter: cap.adapter,
      sizeMB: split.sizeMB,
      initMs: Math.round(performance.now() - t0),
      sessions: Object.keys(m.sessions ?? {}),
    };
  })();
  loadingPromise = task;
  try {
    info = await task;
    if (!isStale()) post({ type: "ready", ...info, loadId });
    return info;
  } catch (err) {
    if (err?.cancelledByEpoch || isStale()) throw makeCancelError("Ultravox load cancelled");
    throw describeError(err);
  } finally {
    if (loadingPromise === task) loadingPromise = null;
  }
}

async function runReason(msg, reqEpoch) {
  const { id } = msg;
  await ensureLoaded({ reqEpoch });
  if (reqEpoch !== disposeEpoch) throw makeCancelError("Ultravox run cancelled by release");
  if (cancelledRuns.has(id)) {
    cancelledRuns.delete(id);
    throw makeCancelError("Ultravox run cancelled before start");
  }
  const pcm = msg.pcm instanceof Float32Array ? msg.pcm : new Float32Array(msg.pcm || 0);
  if (pcm.length < 1600) throw new Error("Audio clip is too short (< 0.1 s) for audio-language reasoning.");
  const messages = Array.isArray(msg.messages) ? msg.messages : [];
  if (!messages.length) throw new Error("No chat messages supplied.");
  const maxNewTokens = Math.max(16, Math.min(384, Number(msg.maxNewTokens) || 128));
  const temperature = Math.max(0, Math.min(1.2, Number(msg.temperature) || 0));
  const repetitionPenalty = Math.max(1, Math.min(1.5, Number(msg.repetitionPenalty) || 1.08));

  const tPrep = performance.now();
  const chatText = processor.tokenizer.apply_chat_template(messages, { add_generation_prompt: true, tokenize: false });
  const inputs = await processor(chatText, pcm);
  const prepMs = Math.round(performance.now() - tPrep);
  const audioValuesDims = inputs.audio_values ? Array.from(inputs.audio_values.dims) : [];
  const inputLen = inputs.input_ids.dims.at(-1);
  let melNanCount = 0;
  const mel = inputs.audio_values?.data;
  if (mel) for (let i = 0; i < mel.length; i++) if (!Number.isFinite(mel[i])) melNanCount++;
  post({ type: "prefill", id, chatText, inputTokens: inputLen, audioValuesDims, prepMs, melNanCount });

  activeClipKey = String(msg.clipKey || `pcm-${pcm.length}`);
  lastEncode = null;
  const stopper = tjs.InterruptableStoppingCriteria ? new tjs.InterruptableStoppingCriteria() : null;
  activeStopper = stopper;
  activeRunId = id;

  let ttftMs = null;
  let streamed = "";
  let tokenCount = 0;
  let lastEmit = 0;
  const tGen = performance.now();
  const streamer = new tjs.TextStreamer(processor.tokenizer, {
    skip_prompt: true,
    skip_special_tokens: true,
    callback_function: (chunk) => {
      if (!chunk) return;
      if (ttftMs === null) ttftMs = Math.round(performance.now() - tGen);
      streamed += chunk;
      tokenCount += 1;
      const now = performance.now();
      if (now - lastEmit >= 45) {
        lastEmit = now;
        post({
          type: "token",
          id,
          accumulated: streamed,
          tokenCount,
          ttftMs,
          audioEncoderMs: lastEncode?.audioEncoderMs ?? null,
          audioCacheHit: Boolean(lastEncode?.audioCacheHit),
        });
      }
    },
  });
  const genOpts = {
    ...inputs,
    max_new_tokens: maxNewTokens,
    do_sample: temperature > 0.05,
    repetition_penalty: repetitionPenalty,
    streamer,
  };
  if (genOpts.do_sample) {
    genOpts.temperature = temperature;
    genOpts.top_p = 0.9;
  }
  if (stopper) genOpts.stopping_criteria = [stopper];
  let outIds;
  try {
    outIds = await model.generate(genOpts);
  } finally {
    if (activeStopper === stopper) activeStopper = null;
    if (activeRunId === id) activeRunId = null;
  }
  if (reqEpoch !== disposeEpoch) throw makeCancelError("Ultravox run cancelled by release");
  const genMs = Math.round(performance.now() - tGen);
  const newIds = outIds.slice(null, [inputLen, null]);
  const newTokens = newIds.dims.at(-1);
  const answer = processor.batch_decode(newIds, { skip_special_tokens: true })[0].trim();
  const effTtft = ttftMs ?? genMs;
  const decodeTokPerSec = newTokens > 1 ? Number((((newTokens - 1) / Math.max(1, genMs - effTtft)) * 1000).toFixed(1)) : 0;
  const stoppedEarly = Boolean(stopper?.interrupted) || cancelledRuns.has(id);
  cancelledRuns.delete(id);
  post({
    type: "result",
    id,
    answer,
    chatText,
    prepMs,
    ttftMs: effTtft,
    genMs,
    newTokens,
    inputTokens: inputLen,
    audioValuesDims,
    audioFeaturesDims: lastEncode?.dims || [],
    audioNonZeroFrames: lastEncode?.nonZeroFrames ?? 0,
    audioTotalFrames: lastEncode?.totalFrames ?? 0,
    frameNorms: lastEncode?.frameNorms || [],
    audioEncoderMs: lastEncode?.audioEncoderMs ?? 0,
    audioCacheHit: Boolean(lastEncode?.audioCacheHit),
    decodeTokPerSec,
    e2eTokPerSec: genMs > 0 ? Number(((newTokens / genMs) * 1000).toFixed(1)) : 0,
    nanCount: melNanCount + (lastEncode?.nanCount ?? 0),
    temperature,
    stoppedEarly,
    device: info?.device || "webgpu + wasm audio_encoder",
    dtype: info?.dtype || "q8/q4f16/q4f16",
  });
}

async function releaseLoaded() {
  try {
    activeStopper?.interrupt?.();
  } catch {
    // ignore
  }
  activeStopper = null;
  audioFeatureCache.clear();
  lastEncode = null;
  const prev = model;
  model = null;
  processor = null;
  info = null;
  try {
    await prev?.dispose?.();
  } catch {
    // best-effort session release
  }
}

self.onmessage = (ev) => {
  const data = ev.data || {};
  const { type } = data;
  if (type === "stop") {
    if (data.id != null && data.id !== activeRunId) cancelledRuns.add(data.id);
    try {
      activeStopper?.interrupt?.();
    } catch {
      // ignore
    }
    return;
  }
  if (type === "clear-audio-cache") {
    const n = audioFeatureCache.size;
    audioFeatureCache.clear();
    post({ type: "audio-cache-cleared", id: data.id ?? null, cleared: n });
    return;
  }
  if (type === "dispose") {
    disposeEpoch += 1;
    void releaseLoaded().then(() => post({ type: "disposed" }));
    return;
  }
  const reqEpoch = disposeEpoch;
  if (type === "load") {
    void enqueueOp(async () => {
      try {
        await ensureLoaded({ loadId: data.loadId ?? null, reqEpoch });
      } catch (err) {
        if (err?.cancelledByEpoch || reqEpoch !== disposeEpoch) return;
        post({ type: "error", id: null, loadId: data.loadId ?? null, message: String(err?.message || err) });
      }
    });
    return;
  }
  if (type === "reason") {
    void enqueueOp(async () => {
      try {
        await runReason(data, reqEpoch);
      } catch (err) {
        if (reqEpoch !== disposeEpoch) return;
        post({
          type: "error",
          id: data.id ?? null,
          cancelled: Boolean(err?.cancelledByEpoch),
          message: String(err?.message || err),
        });
      }
    });
  }
};
