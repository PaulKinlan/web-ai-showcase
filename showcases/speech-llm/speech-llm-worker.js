// Direct Speech-to-Text Conversational LLM Worker
// Model: onnx-community/ultravox-v0_5-llama-3_2-1b-ONNX (Ultravox v0.5 Llama-3.2-1B, MIT)
//
// Pinned LOCALLY to @huggingface/transformers@4.3.2 because UltravoxProcessor / UltravoxModel
// WebGPU + split-EP execution requires v4 (never modifies shared lib/webai.js at 3.7.5).
//
// Stage 0 live Chrome Metal-3 WebGPU probe findings:
//   - Voxtral-Mini-3B-2507-ONNX (~2.73 GB incl. a single 2,065.3 MB external-data blob) exceeded
//     browser transfer/memory feasibility; pivoted to Ultravox v0.5 Llama-3.2-1B (~1,382.7 MB total,
//     zero external-data sidecars: embed_tokens_quantized 262.7 MB + audio_encoder_q4f16 396.1 MB +
//     decoder_model_merged_q4f16 712.3 MB + tokenizer 11.6 MB).
//   - Running audio_encoder_q4f16.onnx on Metal-3 WebGPU zeroed 69/70 output audio frames
//     (141,312 / 143,360 zeros); assigning split EPs ({ audio_encoder: "wasm", embed_tokens: "webgpu",
//     decoder_model_merged: "webgpu" }) restores 69/70 non-zero embeddings (0 NaN), runs audio encode
//     in ~2.1-4.9 s under COOP/COEP threaded WASM, caches audio_features per clip for ~110-240 ms
//     follow-up TTFT, and decodes Llama-3.2-1B on Metal-3 WebGPU at ~94-117 tok/s.

const TRANSFORMERS_URL = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2";
const MAX_CACHED_CLIPS = 4;

let lib = null;
let processor = null;
let model = null;
let loadPromise = null;
let activeDtypeSummary = "q8/q4f16/q4f16";
let activeHasF16 = true;
let activeAdapterTag = "WebGPU";

// Per-clip audio_features cache so follow-up turns on the same clip avoid re-running the encoder.
const audioFeatureCache = new Map();
let activeRunClipKey = "";
let lastAudioEncodeMeta = null;

function post(msg) {
  self.postMessage(msg);
}

async function detectWebGpuCapability() {
  if (typeof navigator === "undefined" || !("gpu" in navigator)) {
    return { supported: false, hasF16: false, reason: "navigator.gpu is unavailable in this browser." };
  }
  try {
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) {
      return { supported: false, hasF16: false, reason: "navigator.gpu.requestAdapter() returned null." };
    }
    const info = adapter.info || {};
    return {
      supported: true,
      hasF16: Boolean(adapter.features && adapter.features.has("shader-f16")),
      vendor: info.vendor || "",
      architecture: info.architecture || "",
    };
  } catch (err) {
    return { supported: false, hasF16: false, reason: String(err?.message || err) };
  }
}

function describeLoadError(err) {
  const raw = String(err?.message ?? err);
  if (/out of memory|OOM|Array buffer allocation failed|RuntimeError: memory/i.test(raw)) {
    return new Error(
      `Insufficient GPU or system memory while loading Ultravox v0.5 1B (~1,382.7 MB). Close heavy tabs and retry. (Original: ${raw})`,
    );
  }
  if (/no available backend|Failed to get GPU adapter|requestAdapter|WebGPU/i.test(raw)) {
    return new Error(
      `WebGPU is required for Ultravox v0.5 Llama-3.2-1B decoder inference. Use the 2.2 MB CPU Silero VAD audio inspector on CPU-only browsers. (Original: ${raw})`,
    );
  }
  return err instanceof Error ? err : new Error(raw);
}

async function getLib() {
  if (!lib) {
    lib = await import(TRANSFORMERS_URL);
    lib.env.allowLocalModels = false;
  }
  return lib;
}

function inspectTensorStats(tensor) {
  const dims = Array.isArray(tensor?.dims) ? Array.from(tensor.dims) : [];
  const data = tensor?.data;
  if (!data || typeof data.length !== "number") {
    return { dims, nanCount: 0, nonZeroFrames: 0, totalFrames: dims[1] || 0 };
  }
  let nanCount = 0;
  for (let i = 0; i < data.length; i++) {
    if (!Number.isFinite(data[i])) nanCount++;
  }
  const totalFrames = dims.length >= 2 ? dims[1] : 0;
  const hidden = dims.length >= 3 ? dims[2] : 1;
  let nonZeroFrames = 0;
  for (let f = 0; f < totalFrames; f++) {
    const base = f * hidden;
    for (let c = 0; c < hidden; c++) {
      if (data[base + c] !== 0) {
        nonZeroFrames++;
        break;
      }
    }
  }
  return { dims, nanCount, nonZeroFrames, totalFrames };
}

function installAudioEncoderCache(ultravoxModel) {
  const session = ultravoxModel?.sessions?.audio_encoder;
  if (!session || session.__speechLlmCacheInstalled) return;
  const origRun = session.run.bind(session);
  session.run = async (feeds, ...rest) => {
    const key = activeRunClipKey;
    if (key && audioFeatureCache.has(key)) {
      const entry = audioFeatureCache.get(key);
      // Refresh LRU ordering
      audioFeatureCache.delete(key);
      audioFeatureCache.set(key, entry);
      lastAudioEncodeMeta = {
        audioEncoderMs: 0,
        audioCacheHit: true,
        ...entry.stats,
      };
      return entry.out;
    }

    const t0 = performance.now();
    const out = await origRun(feeds, ...rest);
    const audioEncoderMs = Math.round(performance.now() - t0);
    const firstKey = Object.keys(out || {})[0];
    const stats = inspectTensorStats(firstKey ? out[firstKey] : null);
    if (key) {
      if (audioFeatureCache.size >= MAX_CACHED_CLIPS) {
        const oldestKey = audioFeatureCache.keys().next().value;
        audioFeatureCache.delete(oldestKey);
      }
      audioFeatureCache.set(key, { out, stats });
    }
    lastAudioEncodeMeta = {
      audioEncoderMs,
      audioCacheHit: false,
      ...stats,
    };
    return out;
  };
  session.__speechLlmCacheInstalled = true;
}

async function ensureLoaded() {
  if (model && processor) {
    post({
      type: "ready",
      device: "webgpu + wasm audio_encoder",
      dtype: activeDtypeSummary,
      hasF16: activeHasF16,
      adapter: activeAdapterTag,
      sessions: Object.keys(model.sessions ?? {}),
    });
    return;
  }
  if (loadPromise) {
    await loadPromise;
    return;
  }

  loadPromise = (async () => {
    const cap = await detectWebGpuCapability();
    if (!cap.supported) {
      throw new Error("needs-webgpu");
    }
    const audioDtype = cap.hasF16 ? "q4f16" : "q4";
    const decoderDtype = cap.hasF16 ? "q4f16" : "q4";
    const tjs = await getLib();
    const onProgress = (p) => post({ type: "progress", p });

    try {
      processor = await tjs.UltravoxProcessor.from_pretrained(
        "onnx-community/ultravox-v0_5-llama-3_2-1b-ONNX",
        { progress_callback: onProgress },
      );
      model = await tjs.UltravoxModel.from_pretrained(
        "onnx-community/ultravox-v0_5-llama-3_2-1b-ONNX",
        {
          device: {
            audio_encoder: "wasm",
            embed_tokens: "webgpu",
            decoder_model_merged: "webgpu",
          },
          dtype: {
            embed_tokens: "q8",
            audio_encoder: audioDtype,
            decoder_model_merged: decoderDtype,
          },
          progress_callback: onProgress,
        },
      );
      installAudioEncoderCache(model);
      activeHasF16 = cap.hasF16;
      activeDtypeSummary = `q8/${audioDtype}/${decoderDtype}`;
      activeAdapterTag = [cap.vendor, cap.architecture].filter(Boolean).join(" / ") || "WebGPU";
    } catch (err) {
      model = null;
      processor = null;
      throw describeLoadError(err);
    }

    post({
      type: "ready",
      device: "webgpu + wasm audio_encoder",
      dtype: activeDtypeSummary,
      hasF16: activeHasF16,
      adapter: activeAdapterTag,
      sessions: Object.keys(model.sessions ?? {}),
    });
  })();

  try {
    await loadPromise;
  } finally {
    loadPromise = null;
  }
}

async function runSpeechReason(id, payload) {
  await ensureLoaded();
  const tjs = await getLib();

  const pcm = payload?.pcm instanceof Float32Array ? payload.pcm : new Float32Array(payload?.pcm || 0);
  if (pcm.length < 400) {
    throw new Error("Audio clip is too short for direct audio-language reasoning.");
  }
  const clipKey = String(payload?.clipKey || `pcm-${pcm.length}`);
  const systemPrompt = String(
    payload?.systemPrompt ||
      "You are a concise, accurate voice-native speech-language assistant listening directly to raw audio embeddings.",
  ).trim();
  const userPrompt = String(payload?.userPrompt || "").trim();
  if (!userPrompt) {
    throw new Error("Enter a prompt or pick a Direct Reasoning preset first.");
  }
  const maxNewTokens = Math.max(48, Math.min(384, Number(payload?.maxNewTokens) || 160));
  const temperature = Math.max(0, Math.min(1.0, Number(payload?.temperature) || 0));
  const priorTurns = Array.isArray(payload?.history) ? payload.history.slice(-3) : [];

  const tPrep0 = performance.now();
  const messages = [{ role: "system", content: systemPrompt }];
  if (priorTurns.length > 0) {
    messages.push({
      role: "user",
      content: `${priorTurns[0].prompt}\n<|audio|>`,
    });
    messages.push({
      role: "assistant",
      content: String(priorTurns[0].answer || ""),
    });
    for (let i = 1; i < priorTurns.length; i++) {
      messages.push({ role: "user", content: String(priorTurns[i].prompt || "") });
      messages.push({ role: "assistant", content: String(priorTurns[i].answer || "") });
    }
    messages.push({ role: "user", content: userPrompt });
  } else {
    // Grounding <|audio|> inside the user turn feeds audio embeddings directly to Llama-3.2-1B
    messages.push({
      role: "user",
      content: `${userPrompt}\n<|audio|>`,
    });
  }

  const chatText = processor.tokenizer.apply_chat_template(messages, {
    add_generation_prompt: true,
    tokenize: false,
  });
  const inputs = await processor(chatText, pcm);
  const prepMs = Math.round(performance.now() - tPrep0);

  const audioValuesDims = inputs.audio_values ? Array.from(inputs.audio_values.dims) : [];
  const inputIdsDims = inputs.input_ids ? Array.from(inputs.input_ids.dims) : [];
  const audioTokenCount = Array.isArray(inputs.audio_token_len)
    ? Number(inputs.audio_token_len[0] || 0)
    : 0;

  let melNanCount = 0;
  if (inputs.audio_values?.data) {
    const melData = inputs.audio_values.data;
    for (let i = 0; i < melData.length; i++) {
      if (!Number.isFinite(melData[i])) melNanCount++;
    }
  }

  activeRunClipKey = clipKey;
  lastAudioEncodeMeta = null;

  let ttftMs = null;
  let streamed = "";
  let tokenCount = 0;
  let lastEmit = 0;
  const tGen0 = performance.now();

  const streamer = new tjs.TextStreamer(processor.tokenizer, {
    skip_prompt: true,
    skip_special_tokens: true,
    callback_function: (chunk) => {
      if (!chunk) return;
      if (ttftMs === null) {
        ttftMs = Math.round(performance.now() - tGen0);
      }
      streamed += chunk;
      tokenCount += 1;
      const now = performance.now();
      if (now - lastEmit >= 45) {
        lastEmit = now;
        post({
          type: "token",
          id,
          text: chunk,
          accumulated: streamed,
          tokenCount,
          ttftMs,
          audioEncoderMs: lastAudioEncodeMeta?.audioEncoderMs ?? null,
          audioCacheHit: Boolean(lastAudioEncodeMeta?.audioCacheHit),
        });
      }
    },
  });

  const genOpts = {
    ...inputs,
    max_new_tokens: maxNewTokens,
    do_sample: temperature > 0.05,
    repetition_penalty: 1.08,
    streamer,
  };
  if (genOpts.do_sample) {
    genOpts.temperature = temperature;
    genOpts.top_p = 0.9;
  }

  const outIds = await model.generate(genOpts);
  const genMs = Math.round(performance.now() - tGen0);
  const inputLen = inputs.input_ids.dims.at(-1);
  const newIds = outIds.slice(null, [inputLen, null]);
  const newTokens = newIds.dims.at(-1);
  const answer = processor.batch_decode(newIds, { skip_special_tokens: true })[0].trim();

  const effectiveTtft = ttftMs ?? genMs;
  const decodeSpanMs = Math.max(1, genMs - effectiveTtft);
  const decodeTokPerSec =
    newTokens > 1 ? Number((((newTokens - 1) / decodeSpanMs) * 1000).toFixed(1)) : 0;
  const e2eTokPerSec = genMs > 0 ? Number(((newTokens / genMs) * 1000).toFixed(1)) : 0;
  const nanCount = melNanCount + (lastAudioEncodeMeta?.nanCount ?? 0);

  post({
    type: "result",
    id,
    answer,
    prepMs,
    ttftMs: effectiveTtft,
    genMs,
    newTokens,
    inputTokens: inputLen,
    audioTokenCount,
    audioValuesDims,
    inputIdsDims,
    audioFeaturesDims: lastAudioEncodeMeta?.dims || [],
    audioNonZeroFrames: lastAudioEncodeMeta?.nonZeroFrames ?? 0,
    audioTotalFrames: lastAudioEncodeMeta?.totalFrames ?? 0,
    audioEncoderMs: lastAudioEncodeMeta?.audioEncoderMs ?? 0,
    audioCacheHit: Boolean(lastAudioEncodeMeta?.audioCacheHit),
    decodeTokPerSec,
    e2eTokPerSec,
    nanCount,
    device: "webgpu + wasm audio_encoder",
    dtype: activeDtypeSummary,
  });
}

async function disposeModel() {
  audioFeatureCache.clear();
  if (model && typeof model.dispose === "function") {
    try {
      await model.dispose();
    } catch {
      // Best-effort session release.
    }
  }
  model = null;
  processor = null;
  lastAudioEncodeMeta = null;
}

self.onmessage = async (ev) => {
  const msg = ev.data || {};
  try {
    if (msg.type === "load") {
      await ensureLoaded();
    } else if (msg.type === "reason") {
      await runSpeechReason(msg.id, msg);
    } else if (msg.type === "dispose") {
      await disposeModel();
      post({ type: "disposed" });
    }
  } catch (err) {
    post({
      type: "error",
      id: msg.id ?? null,
      message: String(err?.message || err),
    });
  }
};
