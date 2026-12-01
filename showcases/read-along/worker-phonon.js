// Read-Along Studio Stage 1 Worker — Phonon-31M Streaming Neural Codec TTS off the main thread.
//
// Model:   onnx-community/phonon-31m-en-ONNX (Apache-2.0, commit f0f522a750bf515227cb478abb97b2ffca7e6d8c)
// Runtime: Isolated local Transformers.js 4.3.2 pin (lib/webai.js remains untouched at 3.7.5).
// Graphs:  onnx/model_<dtype>.onnx (6-layer flow LM, 8 frames/step @ 12.5 Hz) +
//          onnx/mimi_decoder_<dtype>.onnx (Mimi neural codec -> 24 kHz mono PCM).
// Budgets: WebGPU q4f16 = 35.0 MB (0.29x RTF), WebGPU q4 = 51.7 MB, CPU WASM int8 = 64.4 MB (0.29x RTF).
// Streams sentence-by-sentence with transferable Float32Array PCM buffers so read-along playback starts fast.

import { computeAudioStats, SAMPLE_RATE } from "./read-along-core.mjs";

const TRANSFORMERS_URL = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2";
const HF_RAW_BASE = "https://huggingface.co/onnx-community/phonon-31m-en-ONNX/resolve/main";

let lib = null;
let modelConfig = null;
let genConfig = null;
let tokenizer = null;
let flowModel = null;
let mimiModel = null;
let activeDevice = "wasm";
let activeDtype = "int8";
let activeRunEpoch = 0;
let loadingPromise = null;
const voiceCache = new Map();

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

async function loadSessions(device, dtype, onProgress) {
  const { PreTrainedModel } = await getLib();
  // Pass EncoderOnly marker on shallow config clone so each single-file ONNX graph loads without warnings.
  const sessionConfig = { ...modelConfig, architectures: ["BertModel"] };
  const loadedFlow = await PreTrainedModel.from_pretrained("onnx-community/phonon-31m-en-ONNX", {
    config: sessionConfig,
    model_file_name: "model",
    dtype,
    device,
    use_external_data_format: true,
    progress_callback: onProgress,
  });
  const loadedMimi = await PreTrainedModel.from_pretrained("onnx-community/phonon-31m-en-ONNX", {
    config: sessionConfig,
    model_file_name: "mimi_decoder",
    dtype,
    device,
    use_external_data_format: true,
    progress_callback: onProgress,
  });
  return { loadedFlow, loadedMimi };
}

async function ensureLoaded() {
  if (flowModel && mimiModel && tokenizer && modelConfig) return;
  if (loadingPromise) return loadingPromise;

  loadingPromise = (async () => {
    const { AutoConfig, AutoTokenizer } = await getLib();
    const onProgress = (p) => post({ type: "progress", p });

    const [cfg, tok, gCfg] = await Promise.all([
      AutoConfig.from_pretrained("onnx-community/phonon-31m-en-ONNX", { progress_callback: onProgress }),
      AutoTokenizer.from_pretrained("onnx-community/phonon-31m-en-ONNX", { progress_callback: onProgress }),
      fetch(`${HF_RAW_BASE}/generation_config.json`)
        .then((r) => (r.ok ? r.json() : {}))
        .catch(() => ({})),
    ]);
    modelConfig = cfg;
    tokenizer = tok;
    genConfig = {
      do_sample: gCfg.do_sample ?? true,
      temperature: gCfg.temperature ?? 0.3,
      eos_threshold: gCfg.eos_threshold ?? 4.0,
      min_frames_before_eos: gCfg.min_frames_before_eos ?? 0,
    };

    const gpu = await detectWebGpuF16();
    const preferredDevice = gpu.supported ? "webgpu" : "wasm";
    const preferredDtype = gpu.supported ? (gpu.f16 ? "q4f16" : "q4") : "int8";

    try {
      const { loadedFlow, loadedMimi } = await loadSessions(preferredDevice, preferredDtype, onProgress);
      flowModel = loadedFlow;
      mimiModel = loadedMimi;
      activeDevice = preferredDevice;
      activeDtype = preferredDtype;
    } catch (primaryErr) {
      if (preferredDevice !== "wasm") {
        onProgress({ status: "initiate", file: "WebGPU unavailable — falling back to CPU WASM int8" });
        const { loadedFlow, loadedMimi } = await loadSessions("wasm", "int8", onProgress);
        flowModel = loadedFlow;
        mimiModel = loadedMimi;
        activeDevice = "wasm";
        activeDtype = "int8";
      } else {
        throw primaryErr;
      }
    }
  })().finally(() => {
    loadingPromise = null;
  });

  return loadingPromise;
}

/**
 * Fetch and cache a gradium/phonon-voices binary prompt ([512, frames] channel-first float32),
 * transposing it to [frames, 512] as expected by Phonon's `audio_prompt_latents` input.
 */
async function getVoiceLatents(voiceId) {
  const safeId = String(voiceId || "LMDIYE0Oa377Qh6Z").replace(/[^A-Za-z0-9_-]/g, "");
  if (voiceCache.has(safeId)) return voiceCache.get(safeId);

  const url = `${HF_RAW_BASE}/voices/${safeId}.bin`;
  const resp = await fetch(url);
  if (!resp.ok) {
    throw new Error(`Could not fetch Phonon voice "${safeId}" (HTTP ${resp.status}).`);
  }
  const flat = new Float32Array(await resp.arrayBuffer());
  const voiceDim = modelConfig?.audio_prompt_dim || 512;
  if (!flat.length || flat.length % voiceDim !== 0) {
    throw new Error(`Invalid Phonon voice buffer length (${flat.length} floats) for "${safeId}".`);
  }
  const frames = flat.length / voiceDim;
  const transposed = new Float32Array(flat.length);
  for (let c = 0; c < voiceDim; c++) {
    for (let f = 0; f < frames; f++) {
      transposed[f * voiceDim + c] = flat[c * frames + f];
    }
  }
  const entry = { data: transposed, frames, dim: voiceDim };
  voiceCache.set(safeId, entry);
  return entry;
}

function encodeWithByteFallback(text) {
  return tokenizer.tokenize(text).flatMap((piece) => {
    const id = tokenizer.convert_tokens_to_ids(piece);
    if (id != null) return [id];
    const bytes = tokenizer.convert_tokens_to_ids(
      Array.from(new TextEncoder().encode(piece), (b) => `<0x${b.toString(16).toUpperCase().padStart(2, "0")}>`),
    );
    return bytes.every((x) => x != null) ? bytes : [tokenizer.unk_token_id];
  });
}

function makeGaussianNoise(len, temperature) {
  const out = new Float32Array(len);
  if (!temperature || temperature <= 0) return out;
  const scale = Math.sqrt(temperature);
  for (let i = 0; i < len; i += 2) {
    const u1 = Math.max(1e-7, 1 - Math.random());
    const u2 = Math.random();
    const radius = Math.sqrt(-2 * Math.log(u1)) * scale;
    const theta = 2 * Math.PI * u2;
    out[i] = radius * Math.cos(theta);
    if (i + 1 < len) out[i + 1] = radius * Math.sin(theta);
  }
  return out;
}

async function synthesizeSentence(sentenceText, voiceEntry, temperature) {
  const { Tensor } = await getLib();
  const flowSess = flowModel.sessions.model;
  const mimiSess = mimiModel.sessions.model;

  let clean = String(sentenceText ?? "").trim().replace(/\s+/g, " ");
  if (!clean) return null;
  if (/[\p{L}\p{N}]$/u.test(clean)) clean += ".";

  const textIds = encodeWithByteFallback(clean);
  if (!textIds.length) return null;

  const numLayers = modelConfig.num_hidden_layers || 6;
  const numKvHeads = modelConfig.num_key_value_heads || 8;
  const headDim = modelConfig.head_dim || 64;
  const latentDim = modelConfig.latent_dim || 32;
  const frameRate = modelConfig.frame_rate || 12.5;
  const noiseMeta = flowSess.inputMetadata?.find?.((m) => m.name === "noise");
  const blockSize = noiseMeta?.shape?.[1] || 8;
  const kvMeta = flowSess.inputMetadata?.find?.((m) => m.name === "past_key_values.0.key");
  const kvIsF16 = kvMeta?.type === "float16" || activeDtype.endsWith("f16") || activeDtype === "fp16";

  const makeEmptyKv = () =>
    kvIsF16
      ? new Tensor("float16", new Uint16Array(0), [1, numKvHeads, 0, headDim])
      : new Tensor("float32", new Float32Array(0), [1, numKvHeads, 0, headDim]);

  const cache = {};
  for (let i = 0; i < numLayers; i++) {
    cache[`past_key_values.${i}.key`] = makeEmptyKv();
    cache[`past_key_values.${i}.value`] = makeEmptyKv();
  }
  cache["past_key_values.audio_latents"] = new Tensor("float32", new Float32Array(0), [1, 0, latentDim]);

  const promptInputs = {
    input_ids: new Tensor("int64", BigInt64Array.from(textIds, BigInt), [1, textIds.length]),
    audio_prompt_latents: new Tensor("float32", voiceEntry.data, [1, voiceEntry.frames, voiceEntry.dim]),
  };
  const emptyInputs = {
    input_ids: new Tensor("int64", new BigInt64Array(0), [1, 0]),
    audio_prompt_latents: new Tensor("float32", new Float32Array(0), [1, 0, voiceEntry.dim]),
  };

  const wordCount = clean.split(/\s+/).length;
  const tailFrames = wordCount <= 4 ? 3 : 1;
  const maxFrames = Math.max(blockSize, Math.ceil((textIds.length / 3 + 2.5) * frameRate));
  const eosThreshold = genConfig.eos_threshold ?? 4.0;
  const minFrames = genConfig.min_frames_before_eos ?? 0;

  let audioLatents = null;
  let numFrames = 0;
  let stopFrame = null;
  let steps = 0;

  const tGen0 = performance.now();
  try {
    while (numFrames < Math.min(stopFrame ?? maxFrames, maxFrames)) {
      const prefill = numFrames === 0;
      const pastLen = cache["past_key_values.0.key"].dims[2];
      const stepLen = blockSize + (prefill ? voiceEntry.frames + textIds.length : 0);
      const posData = new BigInt64Array(stepLen);
      for (let i = 0; i < stepLen; i++) posData[i] = BigInt(pastLen + i);
      const maskData = new BigInt64Array(pastLen + stepLen).fill(1n);
      const noiseData = makeGaussianNoise(blockSize * latentDim, temperature);

      const outputs = await flowSess.run({
        ...(prefill ? promptInputs : emptyInputs),
        ...cache,
        position_ids: new Tensor("int64", posData, [1, stepLen]),
        attention_mask: new Tensor("int64", maskData, [1, pastLen + stepLen]),
        noise: new Tensor("float32", noiseData, [1, blockSize, latentDim]),
      });
      steps += 1;

      for (const [k, v] of Object.entries(outputs)) {
        if (k.startsWith("present.")) {
          const pastKey = k.replace("present.", "past_key_values.");
          if (cache[pastKey]?.location === "gpu-buffer") cache[pastKey].dispose();
          cache[pastKey] = v;
        }
      }
      if (audioLatents?.location === "gpu-buffer") audioLatents.dispose();
      audioLatents = outputs.audio_latents;

      const eosData = await outputs.eos_logits.getData();
      if (stopFrame === null) {
        for (let i = 0; i < eosData.length; i++) {
          if (numFrames + i >= minFrames && eosData[i] > eosThreshold) {
            stopFrame = numFrames + i + tailFrames + 1;
            break;
          }
        }
      }
      if (outputs.eos_logits?.location === "gpu-buffer") outputs.eos_logits.dispose();
      numFrames += blockSize;
    }

    const finalFrames = Math.min(numFrames, stopFrame ?? maxFrames, maxFrames);
    const tDec0 = performance.now();
    const decoded = await mimiSess.run({
      audio_latents: audioLatents,
      num_frames: new Tensor("int64", BigInt64Array.from([BigInt(finalFrames)]), [1]),
    });
    const decMs = Math.round(performance.now() - tDec0);
    const genMs = Math.round(performance.now() - tGen0);

    const rawPcm = await decoded.audio_values.getData();
    const audioLen = Number((await decoded.audio_lengths.getData())[0]);
    const pcm = Float32Array.from(rawPcm.subarray(0, Math.min(rawPcm.length, audioLen)));

    if (decoded.audio_values?.location === "gpu-buffer") decoded.audio_values.dispose();
    if (decoded.audio_lengths?.location === "gpu-buffer") decoded.audio_lengths.dispose();

    const stats = computeAudioStats(pcm);
    if (!stats.finite) {
      throw new Error(`Phonon-31M returned non-finite PCM (${stats.nan} NaN samples).`);
    }
    const durSec = Number((pcm.length / SAMPLE_RATE).toFixed(3));
    return { pcm, durSec, genMs, decMs, steps, numFrames: finalFrames, stats };
  } finally {
    for (const t of Object.values(cache)) {
      if (t?.location === "gpu-buffer") t.dispose();
    }
    if (audioLatents?.location === "gpu-buffer") audioLatents.dispose();
  }
}

async function runStream(id, { sentences = [], voiceId = "LMDIYE0Oa377Qh6Z", temperature = 0.3 } = {}) {
  await ensureLoaded();
  const epoch = ++activeRunEpoch;
  const voiceEntry = await getVoiceLatents(voiceId);
  const temp = Number.isFinite(Number(temperature)) ? Math.max(0, Math.min(1.0, Number(temperature))) : 0.3;

  let totalGenMs = 0;
  let totalDurSec = 0;
  let totalNan = 0;
  const list = Array.isArray(sentences) ? sentences : [];

  for (let i = 0; i < list.length; i++) {
    if (epoch !== activeRunEpoch) {
      post({ type: "cancelled", id });
      return;
    }
    const item = list[i];
    const res = await synthesizeSentence(item.text, voiceEntry, temp);
    if (epoch !== activeRunEpoch) {
      post({ type: "cancelled", id });
      return;
    }
    if (!res) continue;
    totalGenMs += res.genMs;
    totalDurSec += res.durSec;
    totalNan += res.stats.nan;

    post(
      {
        type: "chunk",
        id,
        chunkIndex: i,
        totalChunks: list.length,
        sentenceIndex: item.sentenceIndex ?? i,
        pcm: res.pcm,
        rate: SAMPLE_RATE,
        durSec: res.durSec,
        genMs: res.genMs,
        decMs: res.decMs,
        steps: res.steps,
        numFrames: res.numFrames,
        rms: res.stats.rms,
        peak: res.stats.peak,
        nan: res.stats.nan,
        finite: res.stats.finite,
        device: activeDevice,
        dtype: activeDtype,
      },
      [res.pcm.buffer],
    );
  }

  const rtf = totalDurSec > 0 ? Number(((totalGenMs / 1000) / totalDurSec).toFixed(2)) : 0;
  post({
    type: "result",
    id,
    totalChunks: list.length,
    totalGenMs,
    totalDurSec: Number(totalDurSec.toFixed(3)),
    rtf,
    nan: totalNan,
    device: activeDevice,
    dtype: activeDtype,
  });
}

async function disposeModel() {
  activeRunEpoch += 1;
  try {
    await flowModel?.dispose?.();
  } catch {
    // Ignore dispose errors
  }
  try {
    await mimiModel?.dispose?.();
  } catch {
    // Ignore dispose errors
  }
  flowModel = null;
  mimiModel = null;
  tokenizer = null;
  modelConfig = null;
  voiceCache.clear();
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
        sampleRate: SAMPLE_RATE,
      });
    } else if (d.type === "synthesize") {
      await runStream(d.id, d);
    } else if (d.type === "cancel") {
      activeRunEpoch += 1;
    } else if (d.type === "dispose") {
      await disposeModel();
    }
  } catch (err) {
    post({ type: "error", id: d.id, message: String(err?.message ?? err) });
  }
});
