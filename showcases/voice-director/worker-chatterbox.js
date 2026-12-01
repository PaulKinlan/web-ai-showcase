// Voice Director Stage 1 worker — Zero-shot voice cloning with paralinguistic cues off the main thread.
//
// Model:   ResembleAI/chatterbox-turbo-ONNX (MIT, commit d21799bd0354adb85e348b8a0442a8405110a2cf)
// Weights: ~561.8 MB q4f16 across 4 WebGPU ONNX graphs (embed_tokens 33.7 MB, speech_encoder 178.5 MB,
//          language_model 184.3 MB, conditional_decoder 165.4 MB) — 24 kHz mono PCM output.
// Runtime: Isolated local Transformers.js 4.3.2 pin (never modifies shared lib/webai.js).
//
// Pre-encodes the active reference speaker once via model.encode_speech(input_values) and caches the
// four conditioning tensors (audio_features, audio_tokens, speaker_embeddings, speaker_features) across
// every cue beat that shares the same trimmed reference clip.

import { computeAudioStats, SAMPLE_RATE } from "./director-core.mjs";

const TRANSFORMERS_URL = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2";

let lib = null;
let model = null;
let processor = null;
let activeDevice = "webgpu";
let activeDtype = "q4f16";
let cachedSpeakerKey = null;
let cachedSpeaker = null;
let loadingPromise = null;

function post(msg, transfer = []) {
  self.postMessage(msg, transfer);
}

async function getLib() {
  if (!lib) {
    lib = await import(TRANSFORMERS_URL);
    lib.env.allowLocalModels = false;
  }
  return lib;
}

async function detectWebGpuF16() {
  if (typeof navigator === "undefined" || !("gpu" in navigator)) {
    return { supported: false, f16: false };
  }
  try {
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) return { supported: false, f16: false };
    return { supported: true, f16: Boolean(adapter.features?.has?.("shader-f16")) };
  } catch {
    return { supported: false, f16: false };
  }
}

function describeError(err) {
  const raw = String(err?.message ?? err);
  if (/Failed to get GPU adapter|requestAdapter|no available backend/i.test(raw)) {
    return new Error(`WebGPU adapter unavailable for Chatterbox Turbo. Use Kitten TTS 2 Pico CPU Draft mode instead. (${raw})`);
  }
  if (/out of memory|OOM|Array buffer allocation failed/i.test(raw)) {
    return new Error(`Ran out of GPU/browser memory loading Chatterbox Turbo (~562 MB q4f16). Close other tabs and retry. (${raw})`);
  }
  return err instanceof Error ? err : new Error(raw);
}

async function ensureLoaded() {
  if (model && processor) return;
  if (loadingPromise) return loadingPromise;

  loadingPromise = (async () => {
    const gpu = await detectWebGpuF16();
    if (!gpu.supported) {
      throw new Error("WebGPU is unavailable in this browser. Chatterbox Turbo voice cloning requires WebGPU.");
    }
    activeDevice = "webgpu";
    activeDtype = gpu.f16 ? "q4f16" : "q4";

    const { AutoConfig, AutoProcessor, ChatterboxModel } = await getLib();
    const onProgress = (p) => post({ type: "progress", p });

    const [config, loadedProcessor] = await Promise.all([
      AutoConfig.from_pretrained("ResembleAI/chatterbox-turbo-ONNX", { progress_callback: onProgress }),
      AutoProcessor.from_pretrained("ResembleAI/chatterbox-turbo-ONNX", { progress_callback: onProgress }),
    ]);
    // Set explicit architecture so Transformers.js resolves MODEL_TYPES.Chatterbox without warnings.
    config.architectures = ["ChatterboxModel"];

    const dtypeMap = {
      embed_tokens: activeDtype,
      speech_encoder: activeDtype,
      language_model: activeDtype,
      conditional_decoder: activeDtype,
    };

    try {
      model = await ChatterboxModel.from_pretrained("ResembleAI/chatterbox-turbo-ONNX", {
        config,
        device: activeDevice,
        dtype: dtypeMap,
        progress_callback: onProgress,
      });
    } catch (err) {
      throw describeError(err);
    }
    processor = loadedProcessor;
  })().finally(() => {
    loadingPromise = null;
  });

  return loadingPromise;
}

async function disposeSpeakerCache() {
  if (cachedSpeaker) {
    for (const tensor of Object.values(cachedSpeaker)) {
      try {
        tensor?.dispose?.();
      } catch {
        // Ignore tensor cleanup errors.
      }
    }
  }
  cachedSpeaker = null;
  cachedSpeakerKey = null;
}

async function ensureSpeakerEncoded(refPcm24k, refKey) {
  if (cachedSpeaker && cachedSpeakerKey && refKey && cachedSpeakerKey === refKey) {
    return { speaker: cachedSpeaker, encMs: 0, cached: true };
  }
  if (!refPcm24k || !refPcm24k.length) {
    throw new Error("Reference speaker audio (24 kHz mono PCM) is required before voice cloning.");
  }
  await disposeSpeakerCache();
  const procAudio = await processor.feature_extractor(refPcm24k);
  const t0 = performance.now();
  const encoded = await model.encode_speech(procAudio.input_values);
  const encMs = Math.round(performance.now() - t0);
  cachedSpeaker = encoded;
  cachedSpeakerKey = refKey || `ref-${refPcm24k.length}`;
  return { speaker: encoded, encMs, cached: false };
}

async function cloneLine(id, { text, refPcm24k, refKey, temperature = 0.75, repetitionPenalty = 1.2, maxNewTokens = 260 } = {}) {
  await ensureLoaded();
  const cleanText = String(text ?? "").trim();
  if (!cleanText) throw new Error("Enter a cue line before rendering a voice-cloned take.");

  const { speaker, encMs, cached } = await ensureSpeakerEncoded(refPcm24k, refKey);
  const procText = await processor(cleanText, null);
  const temp = Math.max(0.5, Math.min(1.2, Number(temperature) || 0.75));
  const repPen = Math.max(1.0, Math.min(1.5, Number(repetitionPenalty) || 1.2));
  const maxTokens = Math.max(64, Math.min(480, Math.trunc(Number(maxNewTokens) || 260)));

  const genOpts = {
    input_ids: procText.input_ids,
    attention_mask: procText.attention_mask,
    ...speaker,
    max_new_tokens: maxTokens,
    repetition_penalty: repPen,
  };
  if (temp > 0.65) {
    genOpts.do_sample = true;
    genOpts.temperature = temp;
    genOpts.top_p = 0.92;
  }

  const tGen = performance.now();
  const waveform = await model.generate(genOpts);
  const genMs = Math.round(performance.now() - tGen);

  const raw = waveform?.data;
  const pcm = raw instanceof Float32Array ? Float32Array.from(raw) : new Float32Array(raw || []);
  const stats = computeAudioStats(pcm);
  const durSec = pcm.length / SAMPLE_RATE;
  const rtf = durSec > 0 ? Math.round(((genMs / 1000) / durSec) * 100) / 100 : 0;

  if (!pcm.length || !stats.finite) {
    throw new Error(`Chatterbox Turbo returned invalid audio (${pcm.length} samples, ${stats.nan} NaN).`);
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
      rms: stats.rms,
      peak: stats.peak,
      nan: stats.nan,
      finite: stats.finite,
      promptTokens: procText.input_ids?.dims?.[1] ?? 0,
      device: activeDevice,
      dtype: activeDtype,
    },
    [pcm.buffer],
  );
}

async function disposeModel() {
  await disposeSpeakerCache();
  if (model) {
    try {
      await model.dispose?.();
    } catch {
      // Ignore disposal errors.
    }
  }
  model = null;
  processor = null;
  post({ type: "disposed" });
}

self.addEventListener("message", async (e) => {
  const d = e.data || {};
  try {
    if (d.type === "load") {
      await ensureLoaded();
      post({
        type: "ready",
        device: activeDevice,
        dtype: activeDtype,
        sessions: Object.keys(model?.sessions || {}),
      });
    } else if (d.type === "clone") {
      await cloneLine(d.id, d);
    } else if (d.type === "clear-speaker") {
      await disposeSpeakerCache();
      post({ type: "speaker-cleared", id: d.id });
    } else if (d.type === "dispose") {
      await disposeModel();
    }
  } catch (err) {
    post({ type: "error", id: d.id, message: String(err?.message ?? err) });
  }
});
