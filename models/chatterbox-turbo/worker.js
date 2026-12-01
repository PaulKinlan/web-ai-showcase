// Chatterbox Turbo Web Worker — off-main-thread zero-shot voice cloning + paralinguistic cues.
//
// Upstream : ResembleAI/chatterbox-turbo (MIT, 350M parameters, 24 kHz mono)
// ONNX     : ResembleAI/chatterbox-turbo-ONNX (commit d21799bd0354adb85e348b8a0442a8405110a2cf)
// Weights  : 561.81 MB q4f16 across 4 WebGPU ONNX graphs (+ 3.56 MB tokenizer/configs = 565.37 MB)
//            (embed_tokens 33.65 MB, speech_encoder 178.51 MB, language_model 184.26 MB,
//             conditional_decoder 165.39 MB). Non-f16 WebGPU fallback: q4 (721.36 MB graphs).
// Runtime  : Worker-local Transformers.js 4.3.2 pin ONLY (lib/webai.js untouched at 3.7.5).
//
// Pre-encodes each reference speaker once via model.encode_speech(input_values) and caches the
// 4 conditioning tensors (audio_features, audio_tokens, speaker_embeddings, speaker_features)
// across every prompt sharing the same refKey.

import {
  clamp,
  computeAudioStats,
  extractParalinguisticTags,
  Q4_SIZE_MB,
  Q4F16_SIZE_MB,
  SAMPLE_RATE,
} from "./chatterbox-core.mjs";

const TRANSFORMERS_URL = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2";

let lib = null;
let model = null;
let processor = null;
let activeDevice = "webgpu";
let activeDtype = "q4f16";
let activeSizeMB = Q4F16_SIZE_MB;
let adapterLabel = "WebGPU";
let shaderF16 = false;
let loadingPromise = null;
let loadEpoch = 0;
let disposeEpoch = 0;

let cachedSpeakerKey = null;
let cachedSpeaker = null;
let cachedSpeakerTensors = [];

// Strict FIFO serialization for all WebGPU / ONNX Runtime operations (load, encode, clone, dispose).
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
  if (transfer && transfer.length) {
    self.postMessage(msg, transfer);
  } else {
    self.postMessage(msg);
  }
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

async function detectWebGpuF16() {
  if (typeof navigator === "undefined" || !("gpu" in navigator)) {
    return { supported: false, f16: false, label: "Unavailable" };
  }
  try {
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) return { supported: false, f16: false, label: "Unavailable" };
    const f16 = Boolean(adapter.features?.has?.("shader-f16"));
    const info = adapter.info || {};
    const parts = [info.vendor, info.architecture].filter(Boolean);
    return {
      supported: true,
      f16,
      label: parts.length ? parts.join(" / ") : "WebGPU",
    };
  } catch {
    return { supported: false, f16: false, label: "Unavailable" };
  }
}

function describeError(err) {
  const raw = String(err?.message ?? err);
  if (/Failed to get GPU adapter|requestAdapter|no available backend/i.test(raw)) {
    return new Error(
      `WebGPU adapter unavailable for Chatterbox Turbo (~561.81 MB q4f16 requires WebGPU). (${raw})`,
    );
  }
  if (/out of memory|OOM|Array buffer allocation failed/i.test(raw)) {
    return new Error(
      `Browser/GPU memory exhausted loading Chatterbox Turbo (~561.81 MB q4f16). Close other tabs and retry. (${raw})`,
    );
  }
  return err instanceof Error ? err : new Error(raw);
}

async function disposeSpeakerCache() {
  const prev = cachedSpeaker;
  cachedSpeaker = null;
  cachedSpeakerKey = null;
  cachedSpeakerTensors = [];
  if (prev) {
    for (const tensor of Object.values(prev)) {
      try {
        tensor?.dispose?.();
      } catch { /* ignore tensor cleanup errors */ }
    }
  }
}

async function disposeLoaded() {
  loadingPromise = null;
  await disposeSpeakerCache();
  const prevModel = model;
  model = null;
  processor = null;
  if (prevModel) {
    try {
      await prevModel.dispose?.();
    } catch { /* ignore disposal errors */ }
  }
}

function summarizeSpeakerTensors(encoded) {
  if (!encoded || typeof encoded !== "object") return [];
  return Object.entries(encoded).map(([name, tensor]) => {
    const dims = Array.isArray(tensor?.dims) ? [...tensor.dims] : [];
    const elements = dims.length ? dims.reduce((a, b) => a * b, 1) : Number(tensor?.size) || 0;
    return {
      name,
      dims,
      elements,
      dtype: String(tensor?.type || "tensor"),
      location: String(tensor?.location || "webgpu"),
    };
  });
}

function inspectPromptTokens(procText, cleanText) {
  const rawIds = procText?.input_ids?.data ? Array.from(procText.input_ids.data, Number) : [];
  const tokenCount = procText?.input_ids?.dims?.[1] ?? rawIds.length;
  const pieces = [];
  const tokenizer = processor?.tokenizer;
  for (let i = 0; i < Math.min(rawIds.length, 48); i++) {
    const tid = rawIds[i];
    let textPiece = "";
    try {
      if (typeof tokenizer?.decode === "function") {
        textPiece = String(tokenizer.decode([tid], { skip_special_tokens: false }));
      }
    } catch {
      textPiece = `#${tid}`;
    }
    const isParalinguistic = tid >= 50257 || /^\[[a-zA-Z ]+\]$/.test(textPiece.trim());
    pieces.push({ id: tid, text: textPiece, isParalinguistic });
  }
  return {
    tokenCount,
    pieces,
    detectedTags: extractParalinguisticTags(cleanText),
  };
}

function currentInfo() {
  return {
    device: activeDevice,
    dtype: activeDtype,
    sizeMB: activeSizeMB,
    shaderF16,
    adapterLabel,
    sessions: Object.keys(model?.sessions || {}),
  };
}

async function ensureLoaded(
  { emitReady = true, loadId = null, reqDisposeEpoch = disposeEpoch } = {},
) {
  if (reqDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("Chatterbox Turbo load cancelled by dispose");
  }

  if (loadingPromise) {
    const info = await loadingPromise;
    if (emitReady && model && processor && reqDisposeEpoch === disposeEpoch) {
      post({ type: "ready", ...info, loadId });
    }
    return info;
  }

  if (model && processor) {
    const info = currentInfo();
    if (emitReady) post({ type: "ready", ...info, loadId });
    return info;
  }

  const myLoadEpoch = ++loadEpoch;
  const myDisposeEpoch = reqDisposeEpoch;
  const isStale = () => myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch;

  const task = (async () => {
    const gpu = await detectWebGpuF16();
    if (!gpu.supported) {
      throw new Error(
        "WebGPU is unavailable in this browser. Chatterbox Turbo (~561.81 MB q4f16) requires WebGPU.",
      );
    }
    if (isStale()) throw makeCancelError("Chatterbox Turbo load cancelled before import");

    activeDevice = "webgpu";
    shaderF16 = gpu.f16;
    activeDtype = gpu.f16 ? "q4f16" : "q4";
    activeSizeMB = gpu.f16 ? Q4F16_SIZE_MB : Q4_SIZE_MB;
    adapterLabel = gpu.label;

    if (!lib) {
      lib = await import(TRANSFORMERS_URL);
      lib.env.allowLocalModels = false;
    }
    if (isStale()) throw makeCancelError("Chatterbox Turbo load cancelled after import");

    const { AutoConfig, AutoProcessor, ChatterboxModel } = lib;

    // Exact literal model IDs at all from_pretrained call sites (statically extractable).
    const [config, loadedProcessor] = await Promise.all([
      AutoConfig.from_pretrained("ResembleAI/chatterbox-turbo-ONNX", {
        progress_callback: postProgress,
      }),
      AutoProcessor.from_pretrained("ResembleAI/chatterbox-turbo-ONNX", {
        progress_callback: postProgress,
      }),
    ]);
    if (isStale()) throw makeCancelError("Chatterbox Turbo load cancelled after processor load");

    // Set explicit architecture so Transformers.js resolves MODEL_TYPES.Chatterbox cleanly.
    config.architectures = ["ChatterboxModel"];

    const dtypeMap = {
      embed_tokens: activeDtype,
      speech_encoder: activeDtype,
      language_model: activeDtype,
      conditional_decoder: activeDtype,
    };

    let loadedModel;
    try {
      loadedModel = await ChatterboxModel.from_pretrained("ResembleAI/chatterbox-turbo-ONNX", {
        config,
        device: activeDevice,
        dtype: dtypeMap,
        progress_callback: postProgress,
      });
    } catch (err) {
      throw describeError(err);
    }

    if (isStale()) {
      try {
        await loadedModel?.dispose?.();
      } catch { /* ignore */ }
      throw makeCancelError("Chatterbox Turbo load cancelled by dispose or reload");
    }

    model = loadedModel;
    processor = loadedProcessor;
    return currentInfo();
  })();

  loadingPromise = task;
  try {
    const info = await task;
    if (emitReady && !isStale()) {
      post({ type: "ready", ...info, loadId });
    }
    return info;
  } finally {
    if (loadingPromise === task) {
      loadingPromise = null;
    }
  }
}

async function ensureSpeakerEncoded(refPcm24k, refKey, forceReencode = false) {
  if (
    !forceReencode &&
    cachedSpeaker &&
    cachedSpeakerKey &&
    refKey &&
    cachedSpeakerKey === refKey
  ) {
    return {
      speaker: cachedSpeaker,
      encMs: 0,
      cached: true,
      refKey: cachedSpeakerKey,
      speakerTensors: cachedSpeakerTensors,
    };
  }
  const pcm = refPcm24k instanceof Float32Array ? refPcm24k : new Float32Array(refPcm24k || []);
  if (!pcm.length) {
    throw new Error("Reference speaker audio (24 kHz mono PCM) is required before voice cloning.");
  }
  await disposeSpeakerCache();
  const procAudio = await processor.feature_extractor(pcm);
  const t0 = performance.now();
  let encoded;
  try {
    encoded = await model.encode_speech(procAudio.input_values);
  } finally {
    try {
      procAudio?.input_values?.dispose?.();
    } catch { /* ignore */ }
  }
  const encMs = Math.max(1, Math.round(performance.now() - t0));
  const tensors = summarizeSpeakerTensors(encoded);
  cachedSpeaker = encoded;
  cachedSpeakerKey = refKey || `ref-${pcm.length}`;
  cachedSpeakerTensors = tensors;
  return {
    speaker: encoded,
    encMs,
    cached: false,
    refKey: cachedSpeakerKey,
    speakerTensors: tensors,
  };
}

async function encodeSpeakerOnly(
  { id, refPcm24k, refKey, forceReencode = false },
  reqDisposeEpoch = disposeEpoch,
) {
  const myDisposeEpoch = reqDisposeEpoch;
  if (myDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("Speaker encode cancelled by dispose");
  }
  if (!model || !processor) {
    await ensureLoaded({ emitReady: false, reqDisposeEpoch: myDisposeEpoch });
  }
  const myLoadEpoch = loadEpoch;
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !model) {
    throw makeCancelError("Speaker encode cancelled by dispose or reload");
  }
  const res = await ensureSpeakerEncoded(refPcm24k, refKey, Boolean(forceReencode));
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
    throw makeCancelError("Speaker encode discarded after dispose");
  }
  post({
    type: "speaker-encoded",
    id,
    encMs: res.encMs,
    cachedSpeaker: res.cached,
    refKey: res.refKey,
    speakerTensors: res.speakerTensors,
    device: activeDevice,
    dtype: activeDtype,
    adapterLabel,
  });
}

async function cloneSpeech(
  {
    id,
    text,
    refPcm24k,
    refKey,
    forceReencode = false,
    temperature = 0.78,
    topP = 0.92,
    repetitionPenalty = 1.2,
    maxNewTokens = 260,
    doSample = true,
  },
  reqDisposeEpoch = disposeEpoch,
) {
  const myDisposeEpoch = reqDisposeEpoch;
  if (myDisposeEpoch !== disposeEpoch) {
    throw makeCancelError("Voice clone cancelled by dispose");
  }
  if (!model || !processor) {
    await ensureLoaded({ emitReady: false, reqDisposeEpoch: myDisposeEpoch });
  }
  const myLoadEpoch = loadEpoch;
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch || !model) {
    throw makeCancelError("Voice clone cancelled by dispose or reload");
  }

  const cleanText = String(text ?? "").trim();
  if (!cleanText) {
    throw new Error("Enter a prompt before synthesizing speech.");
  }

  const { speaker, encMs, cached, refKey: usedRefKey, speakerTensors } =
    await ensureSpeakerEncoded(refPcm24k, refKey, Boolean(forceReencode));
  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
    throw makeCancelError("Voice clone cancelled after speaker encoding");
  }

  const procText = await processor(cleanText, null);
  const tokenInfo = inspectPromptTokens(procText, cleanText);

  const temp = clamp(Number(temperature) || 0.78, 0.5, 1.2);
  const pTop = clamp(Number(topP) || 0.92, 0.7, 0.99);
  const repPen = clamp(Number(repetitionPenalty) || 1.2, 1.0, 1.5);
  const maxTokens = Math.max(64, Math.min(480, Math.trunc(Number(maxNewTokens) || 260)));

  const genOpts = {
    input_ids: procText.input_ids,
    attention_mask: procText.attention_mask,
    ...speaker,
    max_new_tokens: maxTokens,
    repetition_penalty: repPen,
  };
  const samplingActive = Boolean(doSample) && temp > 0.65;
  if (samplingActive) {
    genOpts.do_sample = true;
    genOpts.temperature = temp;
    genOpts.top_p = pTop;
  }

  const tGen = performance.now();
  let waveform = null;
  try {
    waveform = await model.generate(genOpts);
  } finally {
    try {
      procText?.input_ids?.dispose?.();
      procText?.attention_mask?.dispose?.();
    } catch { /* ignore */ }
  }
  const genMs = Math.max(1, Math.round(performance.now() - tGen));

  if (myDisposeEpoch !== disposeEpoch || myLoadEpoch !== loadEpoch) {
    try {
      waveform?.dispose?.();
    } catch { /* ignore */ }
    throw makeCancelError("Voice clone result discarded after dispose or reload");
  }

  const raw = waveform?.data;
  const pcm = raw instanceof Float32Array ? Float32Array.from(raw) : new Float32Array(raw || []);
  try {
    waveform?.dispose?.();
  } catch { /* ignore */ }

  const stats = computeAudioStats(pcm, SAMPLE_RATE);
  const durSec = pcm.length / SAMPLE_RATE;
  const rtf = durSec > 0 ? Math.round(((genMs / 1000) / durSec) * 100) / 100 : 0;

  if (!pcm.length || !stats.finite) {
    throw new Error(
      `Chatterbox Turbo returned invalid audio (${pcm.length} samples, ${stats.nan} NaN).`,
    );
  }

  post(
    {
      type: "result",
      id,
      pcm,
      rate: SAMPLE_RATE,
      durSec,
      encMs,
      genMs,
      ms: encMs + genMs,
      rtf,
      cachedSpeaker: cached,
      refKey: usedRefKey,
      speakerTensors,
      rms: stats.rms,
      peak: stats.peak,
      rmsDbfs: stats.rmsDbfs,
      peakDbfs: stats.peakDbfs,
      nan: stats.nan,
      finite: stats.finite,
      promptTokens: tokenInfo.tokenCount,
      tokenPieces: tokenInfo.pieces,
      detectedTags: tokenInfo.detectedTags,
      samplingActive,
      temperature: temp,
      topP: pTop,
      repetitionPenalty: repPen,
      maxNewTokens: maxTokens,
      device: activeDevice,
      dtype: activeDtype,
      sizeMB: activeSizeMB,
      shaderF16,
      adapterLabel,
      sessions: Object.keys(model?.sessions || {}),
    },
    [pcm.buffer],
  );
}

self.addEventListener("message", async (e) => {
  const data = e.data || {};
  const { type } = data;
  try {
    if (type === "dispose") {
      // Single synchronous disposeEpoch + loadEpoch increment inside type === "dispose" ONLY.
      disposeEpoch += 1;
      loadEpoch += 1;
      await enqueueOp(async () => {
        await disposeLoaded();
        post({ type: "disposed" });
      });
      return;
    }

    if (type === "load") {
      const reqDisposeEpoch = disposeEpoch;
      await enqueueOp(() =>
        ensureLoaded({
          emitReady: true,
          loadId: data.loadId ?? null,
          reqDisposeEpoch,
        })
      );
    } else if (type === "encode-speaker") {
      const reqDisposeEpoch = disposeEpoch;
      await enqueueOp(() => encodeSpeakerOnly(data, reqDisposeEpoch));
    } else if (type === "clone") {
      const reqDisposeEpoch = disposeEpoch;
      await enqueueOp(() => cloneSpeech(data, reqDisposeEpoch));
    } else if (type === "clear-speaker") {
      await enqueueOp(async () => {
        await disposeSpeakerCache();
        post({ type: "speaker-cleared", id: data.id });
      });
    }
  } catch (err) {
    if (err?.cancelledByEpoch) return;
    post({
      type: "error",
      id: data.id ?? null,
      loadId: data.loadId ?? null,
      message: String(err?.message ?? err),
    });
  }
});
