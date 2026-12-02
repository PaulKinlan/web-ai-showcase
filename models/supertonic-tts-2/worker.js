// Supertonic TTS 2 worker — ultra-fast 44.1 kHz flow-matching TTS off the main thread.
//
// Model:   Supertone/supertonic-2 (openrail)
// ONNX:    onnx-community/Supertonic-TTS-2-ONNX (68d4d9420d0e0e51d14656e1ec5c9b091490b49e)
// Runtime: @huggingface/transformers@4.3.0 (local escape hatch; Supertonic architecture absent in 3.7.5)
// Size:    262.9 MB decimal fp32 (latent_denoiser 132.50 + voice_decoder 101.41 + text_encoder 28.96 + voice 0.05)
// Output:  44.1 kHz mono Float32Array PCM (~0.26x RTF on plain CPU WASM) across 10 voices & 5 languages.

import {
  clampSynthOpts,
  computeAudioStats,
  encodeMonoWav,
  MODEL_REPO,
  SAMPLE_RATE,
  voiceEmbeddingUrl,
  wrapLanguageTag,
} from "./supertonic-core.mjs";

const TRANSFORMERS_URL = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.0";

let ttsPipe = null;
let activeDevice = "wasm";

function post(msg, transfer = []) {
  self.postMessage(msg, transfer);
}

async function ensureLoaded() {
  if (ttsPipe) {
    post({ type: "ready", device: activeDevice });
    return;
  }
  const mod = await import(TRANSFORMERS_URL);
  const { pipeline, env } = mod;
  env.allowLocalModels = false;

  activeDevice = "wasm";
  ttsPipe = await pipeline("text-to-speech", MODEL_REPO, {
    device: "wasm",
    dtype: "fp32",
    progress_callback: (p) => post({ type: "progress", p }),
  });
  post({ type: "ready", device: activeDevice });
}

async function synthesize(id, text, rawOpts = {}) {
  await ensureLoaded();
  const opts = clampSynthOpts(rawOpts);
  const tagged = wrapLanguageTag(text, opts.lang);
  const speakerUrl = voiceEmbeddingUrl(opts.voice);

  const t0 = performance.now();
  const out = await ttsPipe(tagged, {
    speaker_embeddings: speakerUrl,
    num_inference_steps: opts.steps,
    speed: opts.speed,
  });
  const ms = Math.round(performance.now() - t0);

  const rate = out?.sampling_rate || SAMPLE_RATE;
  const pcm = out?.audio instanceof Float32Array ? out.audio : new Float32Array(out?.audio || []);
  const durSec = pcm.length / rate;
  const rtf = durSec > 0 ? Math.round(((ms / 1000) / durSec) * 100) / 100 : 0;
  const stats = computeAudioStats(pcm);
  const wav = encodeMonoWav(pcm, rate);

  post(
    {
      type: "result",
      id,
      pcm,
      wav,
      rate,
      durSec,
      ms,
      rtf,
      rms: stats.rms,
      peak: stats.peak,
      finite: stats.finite,
      tagged,
      opts,
      device: activeDevice,
    },
    [pcm.buffer, wav],
  );
}

async function disposeModel() {
  if (ttsPipe) {
    try {
      await ttsPipe.dispose?.();
    } catch {
      // Ignore cleanup errors.
    }
    ttsPipe = null;
  }
  post({ type: "disposed" });
}

self.addEventListener("message", async (e) => {
  const { type, id } = e.data || {};
  try {
    if (type === "load") await ensureLoaded();
    else if (type === "synthesize") await synthesize(id, e.data.text, e.data.opts);
    else if (type === "dispose") await disposeModel();
  } catch (err) {
    console.error("[supertonic-tts-2 worker] error:", err);
    post({ type: "error", id, message: String(err?.message ?? err) });
  }
});

import "../../lib/cos-worker-bridge.mjs";
