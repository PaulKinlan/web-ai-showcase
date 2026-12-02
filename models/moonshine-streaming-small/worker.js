// Moonshine Streaming Small worker — runs ALL ASR inference off the main thread.
//
// Model:   UsefulSensors/moonshine-streaming-small (MIT)
// ONNX:    Workmind/moonshine-streaming-small-ONNX (bfd8beba2893ce694f67ce7c7424843ba3ae91eb, MIT)
// Runtime: @huggingface/transformers@4.3.0 (local escape hatch; streaming Moonshine requires v4)
// Backend: WASM q8 (169.5 MB decimal: encoder 74.92 MB + merged decoder 90.83 MB + tokenizer/configs)
// Gotcha:  Encoder reshape REQUIRES audio.length % 80 === 0 (5 ms @ 16 kHz); we auto-pad trailing zeros.

import {
  computeRtf,
  FRAME_ALIGNMENT,
  inspectFrameAlignment,
  MODEL_REPO,
  padToFrameMultiple,
  SAMPLE_RATE,
} from "./streaming-core.mjs";

const TRANSFORMERS_URL = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.0";

let asrPipe = null;
let loadingPromise = null;
let activeDevice = "wasm";

function post(msg, transfer = []) {
  self.postMessage(msg, transfer);
}

async function ensureLoaded() {
  if (asrPipe) {
    post({ type: "ready", device: activeDevice });
    return asrPipe;
  }
  if (!loadingPromise) {
    loadingPromise = (async () => {
      const mod = await import(TRANSFORMERS_URL);
      const { pipeline, env } = mod;
      env.allowLocalModels = false;

      activeDevice = "wasm";
      const loaded = await pipeline("automatic-speech-recognition", MODEL_REPO, {
        device: "wasm",
        dtype: "q8",
        progress_callback: (p) => post({ type: "progress", p }),
      });
      asrPipe = loaded;
      return loaded;
    })().catch((err) => {
      loadingPromise = null;
      throw err;
    });
  }
  const pipe = await loadingPromise;
  post({ type: "ready", device: activeDevice });
  return pipe;
}

async function transcribe(id, audio, opts = {}) {
  const pipe = await ensureLoaded();
  const pcm = audio instanceof Float32Array ? audio : new Float32Array(audio || []);
  const align = inspectFrameAlignment(pcm.length, FRAME_ALIGNMENT, SAMPLE_RATE);

  if (!pcm.length) {
    post({
      type: "result",
      id,
      text: "",
      ms: 0,
      tokens: 0,
      tokPerSec: 0,
      audioSec: 0,
      rtf: 0,
      speedup: 0,
      originalSamples: 0,
      paddedSamples: 0,
      padSamples: 0,
      device: activeDevice,
    });
    return;
  }

  // Critical: Moonshine Streaming Small's encoder reshape throws ReshapeHelper if length % 80 !== 0.
  const padded = padToFrameMultiple(pcm, FRAME_ALIGNMENT);

  const t0 = performance.now();
  const output = await pipe(padded);
  const ms = Math.max(1, Math.round(performance.now() - t0));

  const text = (
    Array.isArray(output) ? output.map((o) => o?.text || "").join(" ") : (output?.text || "")
  )
    .replace(/\s+/g, " ")
    .trim();

  let tokens = null;
  try {
    const enc = pipe.tokenizer(text);
    tokens = enc?.input_ids?.dims
      ? enc.input_ids.dims[enc.input_ids.dims.length - 1]
      : (enc?.input_ids?.size ?? null);
  } catch {
    tokens = null;
  }

  const audioSec = Number(opts.audioDur) > 0 ? Number(opts.audioDur) : pcm.length / SAMPLE_RATE;
  const rtf = computeRtf(ms, audioSec);
  const speedup = ms > 0 ? Math.round((audioSec / (ms / 1000)) * 100) / 100 : 0;
  const tokPerSec = tokens && ms > 0 ? Math.round((tokens / (ms / 1000)) * 10) / 10 : null;

  post({
    type: "result",
    id,
    text,
    ms,
    tokens,
    tokPerSec,
    audioSec,
    rtf,
    speedup,
    originalSamples: align.originalSamples,
    paddedSamples: align.alignedSamples,
    padSamples: align.padSamples,
    device: activeDevice,
  });
}

async function disposeModel() {
  loadingPromise = null;
  if (asrPipe) {
    try {
      await asrPipe.dispose?.();
    } catch {
      // Ignore runtime cleanup errors.
    }
    asrPipe = null;
  }
  post({ type: "disposed" });
}

self.addEventListener("message", async (e) => {
  const { type, id } = e.data || {};
  try {
    if (type === "load") await ensureLoaded();
    else if (type === "transcribe") await transcribe(id, e.data.audio, e.data.opts);
    else if (type === "dispose") await disposeModel();
  } catch (err) {
    console.error("[moonshine-streaming-small worker] error:", err);
    post({ type: "error", id, message: String(err?.message ?? err) });
  }
});

import "../../lib/cos-worker-bridge.mjs";
