// NVIDIA Parakeet CTC 0.6B worker — non-autoregressive FastConformer-CTC ASR off the main thread.
//
// Canonical: nvidia/parakeet-ctc-0.6b (CC-BY-4.0)
// ONNX repo: onnx-community/parakeet-ctc-0.6b-ONNX (7df2cab7aed886b8b7f80d68a8214007e4847601)
// Runtime:   @huggingface/transformers@4.3.0 (local escape hatch; ParakeetForCTC absent in 3.7.5)
// Backends:  Prefers WebGPU q4f16 (455.4 MB) when adapter + shader-f16 exist;
//            honest fallback to CPU WASM int8 (612.7 MB: model_int8.onnx 1.30 MB +
//            model_int8.onnx_data 610.97 MB + tokenizer.json 0.41 MB).

import {
  computeWordStats,
  MODEL_REPO,
  padForFastConformerSubsampling,
  SAMPLE_RATE,
} from "./parakeet-core.mjs";

const TRANSFORMERS_URL = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.0";

let asrPipe = null;
let activeDevice = "wasm";
let activeDtype = "int8";
let fallbackReason = null;

function post(msg) {
  self.postMessage(msg);
}

async function probeWebGpuF16() {
  if (typeof navigator === "undefined" || !("gpu" in navigator)) {
    return { ok: false, reason: "WebGPU API unavailable" };
  }
  try {
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) return { ok: false, reason: "no WebGPU adapter" };
    if (!adapter.features?.has("shader-f16")) {
      return { ok: false, reason: "WebGPU adapter lacks shader-f16" };
    }
    return { ok: true, reason: null };
  } catch (err) {
    return { ok: false, reason: String(err?.message ?? err) };
  }
}

async function ensureLoaded() {
  if (asrPipe) {
    post({ type: "ready", device: activeDevice, dtype: activeDtype, fallbackReason });
    return;
  }

  const mod = await import(TRANSFORMERS_URL);
  const { pipeline, env } = mod;
  env.allowLocalModels = false;

  const progress_callback = (p) => post({ type: "progress", p });
  const gpuProbe = await probeWebGpuF16();

  if (gpuProbe.ok) {
    try {
      asrPipe = await pipeline("automatic-speech-recognition", MODEL_REPO, {
        device: "webgpu",
        dtype: "q4f16",
        progress_callback,
      });
      activeDevice = "webgpu";
      activeDtype = "q4f16";
      fallbackReason = null;
      post({ type: "ready", device: activeDevice, dtype: activeDtype, fallbackReason });
      return;
    } catch (err) {
      fallbackReason = `WebGPU q4f16 init failed (${String(err?.message ?? err)}); fell back to WASM int8`;
    }
  } else {
    fallbackReason = `${gpuProbe.reason}; running CPU WASM int8`;
  }

  asrPipe = await pipeline("automatic-speech-recognition", MODEL_REPO, {
    device: "wasm",
    dtype: "int8",
    progress_callback,
  });
  activeDevice = "wasm";
  activeDtype = "int8";
  post({ type: "ready", device: activeDevice, dtype: activeDtype, fallbackReason });
}

async function transcribe(id, audio, durSec) {
  await ensureLoaded();
  const pcm = audio instanceof Float32Array ? audio : new Float32Array(audio || []);
  const audioDur = Number.isFinite(Number(durSec)) && Number(durSec) > 0
    ? Number(durSec)
    : pcm.length / SAMPLE_RATE;

  const safePcm = padForFastConformerSubsampling(pcm);
  const t0 = performance.now();
  const out = await asrPipe(safePcm);
  const ms = Math.round(performance.now() - t0);

  const rawText = typeof out === "string"
    ? out
    : (out?.text ?? (Array.isArray(out) ? out[0]?.text : "") ?? "");
  const text = String(rawText).trim();
  const stats = computeWordStats(text, ms, audioDur);

  post({
    type: "result",
    id,
    text,
    ...stats,
    device: activeDevice,
    dtype: activeDtype,
    fallbackReason,
  });
}

async function disposeModel() {
  if (asrPipe) {
    try {
      await asrPipe.dispose?.();
    } catch {
      // Ignore runtime teardown errors.
    }
    asrPipe = null;
  }
  post({ type: "disposed" });
}

self.addEventListener("message", async (e) => {
  const { type, id } = e.data || {};
  try {
    if (type === "load") await ensureLoaded();
    else if (type === "transcribe") await transcribe(id, e.data.audio, e.data.durSec);
    else if (type === "dispose") await disposeModel();
  } catch (err) {
    console.error("[parakeet-ctc-0-6b worker] error:", err);
    post({ type: "error", id, message: String(err?.message ?? err) });
  }
});

import "../../lib/cos-worker-bridge.mjs";
