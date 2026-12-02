// Read-Along Studio Stage 2 Worker — Kokoro-82M Timestamped TTS with native phoneme durations.
//
// Model:   onnx-community/Kokoro-82M-v1.0-ONNX-timestamped (Apache-2.0, commit dd4401a9add81ac692d20e240d22ec9dda82cc29)
// Runtime: kokoro-js 1.2.1 (CPU WASM q8, 92.36 MB onnx/model_quantized.onnx + 0.52 MB voice .bin).
// Outputs: Intercepts the single forward pass on tts.model to capture BOTH `waveform` (24 kHz PCM)
//          AND native `durations` (~600 samples / 25 ms per neural duration frame) alongside decoded IPA token labels.

import { clamp, computeAudioStats, MAX_SPEED, MIN_SPEED, SAMPLE_RATE } from "./read-along-core.mjs";

const KOKORO_URL = "https://cdn.jsdelivr.net/npm/kokoro-js@1.2.1/+esm";

let tts = null;
let loadingPromise = null;
let lastCapture = null;
let activeRunEpoch = 0;

function post(msg, transfer = []) {
  self.postMessage(msg, transfer);
}

async function ensureLoaded() {
  if (tts) return;
  if (loadingPromise) return loadingPromise;

  loadingPromise = (async () => {
    const { KokoroTTS } = await import(KOKORO_URL);
    const onProgress = (p) => post({ type: "progress", p });

    const instance = await KokoroTTS.from_pretrained("onnx-community/Kokoro-82M-v1.0-ONNX-timestamped", {
      dtype: "q8",
      device: "wasm",
      progress_callback: onProgress,
    });

    // Wrap tts.model once so every generate() call captures native `durations` on its single forward pass.
    const rawModel = instance.model;
    instance.model = async function capturedModelCall(inputs) {
      const out = await rawModel(inputs);
      lastCapture = {
        inputIds: Array.from(inputs.input_ids.data, Number),
        durations: out.durations ? Array.from(out.durations.data, Number) : null,
        outputKeys: Object.keys(out),
      };
      return out;
    };

    tts = instance;
  })().finally(() => {
    loadingPromise = null;
  });

  return loadingPromise;
}

async function runStream(id, { sentences = [], voiceId = "af_heart", speed = 1.0 } = {}) {
  await ensureLoaded();
  const epoch = ++activeRunEpoch;
  const safeVoice = tts.voices && Object.hasOwn(tts.voices, voiceId) ? voiceId : "af_heart";
  const safeSpeed = clamp(Number(speed) || 1.0, MIN_SPEED, MAX_SPEED);
  const list = Array.isArray(sentences) ? sentences : [];

  let totalGenMs = 0;
  let totalDurSec = 0;
  let totalNan = 0;

  for (let i = 0; i < list.length; i++) {
    if (epoch !== activeRunEpoch) {
      post({ type: "cancelled", id });
      return;
    }
    const item = list[i];
    const clean = String(item?.text ?? "").trim();
    if (!clean) continue;

    lastCapture = null;
    const t0 = performance.now();
    const audio = await tts.generate(clean, { voice: safeVoice, speed: safeSpeed });
    const genMs = Math.round(performance.now() - t0);

    if (epoch !== activeRunEpoch) {
      post({ type: "cancelled", id });
      return;
    }

    const rawPcm = audio?.audio;
    const pcm = rawPcm instanceof Float32Array ? Float32Array.from(rawPcm) : new Float32Array(rawPcm || []);
    const rate = audio?.sampling_rate || SAMPLE_RATE;
    const stats = computeAudioStats(pcm);
    if (!stats.finite) {
      throw new Error(`Kokoro-82M Timestamped returned non-finite PCM (${stats.nan} NaN samples).`);
    }

    const durSec = Number((pcm.length / rate).toFixed(3));
    totalGenMs += genMs;
    totalDurSec += durSec;
    totalNan += stats.nan;

    const capture = lastCapture || { inputIds: [], durations: null, outputKeys: [] };
    const tokenLabels = capture.inputIds.map((tokId) => tts.tokenizer.decode([tokId]));
    const durSum = Array.isArray(capture.durations)
      ? capture.durations.reduce((a, b) => a + (Number.isFinite(b) ? b : 0), 0)
      : 0;
    const samplesPerFrame = durSum > 0 ? Number((pcm.length / durSum).toFixed(2)) : null;

    post(
      {
        type: "chunk",
        id,
        chunkIndex: i,
        totalChunks: list.length,
        sentenceIndex: item.sentenceIndex ?? i,
        pcm,
        rate,
        durSec,
        genMs,
        inputIds: capture.inputIds,
        durations: capture.durations,
        tokenLabels,
        samplesPerFrame,
        hasNativeDurations: Array.isArray(capture.durations) && capture.durations.length > 0,
        rms: stats.rms,
        peak: stats.peak,
        nan: stats.nan,
        finite: stats.finite,
        device: "wasm",
        dtype: "q8",
      },
      [pcm.buffer],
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
    device: "wasm",
    dtype: "q8",
  });
}

async function disposeModel() {
  activeRunEpoch += 1;
  try {
    await tts?.model?.dispose?.();
  } catch {
    // Ignore dispose errors
  }
  tts = null;
  lastCapture = null;
  post({ type: "disposed" });
}

self.addEventListener("message", async (e) => {
  const d = e.data || {};
  try {
    if (d.type === "load") {
      await ensureLoaded();
      const outputs = tts?.model?.sessions?.model?.outputNames || ["waveform", "durations"];
      post({
        type: "ready",
        device: "wasm",
        dtype: "q8",
        sampleRate: SAMPLE_RATE,
        outputs,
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

import "../../lib/cos-worker-bridge.mjs";
