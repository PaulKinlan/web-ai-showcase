// SNAC 24kHz Neural Audio Codec worker — runs all encoder/decoder ONNX inference off the main thread.
//
// Upstream model: hubertsiuzdak/snac_24khz (MIT, 19.8M params, 24 kHz mono, ~0.98 kbps asymptotic / ~1.01 kbps on 2s clips)
// Browser ONNX:   onnx-community/snac_24khz-ONNX (shared Transformers.js pin via lib/webai.js)
// Backend policy (live-verified on real speech via Moonshine ASR intelligibility):
//   - WebGPU fp32 (80.26 MB: encoder_model.onnx 27.66 MB + decoder_model.onnx 52.60 MB) when a real
//     WebGPU adapter is available — exact codebooks, 100% JFK ASR word preservation, ~4-14x faster than WASM.
//   - CPU WASM fp32 (same 80.26 MB artifacts) fallback when no GPU adapter is present — ~2x faster than
//     q8 on WASM with zero quantization drift.
//   - Why not fp16 (40.23 MB)? Live testing proved SNAC's Snake1D / WeightNorm layers attenuate speech by
//     -6 to -14 dB in fp16 and collapse JFK ASR intelligibility to 0%; fp32 preserves 100% intelligibility
//     and shares one identical cached artifact across WebGPU and WASM.

import { TRANSFORMERS_URL } from "/web-ai-showcase/lib/webai.js";
import {
  clampCode,
  computeBitrateStats,
  computeSnrAndResidual,
  encodeMonoWav,
  MODEL_ID,
  normalizeCodeTiers,
  SAMPLE_RATE,
} from "./snac-core.mjs";

let transformers = null;
let model = null;
let featureExtractor = null;
let loadPromise = null;
let activeDevice = "wasm";
let activeDtype = "fp32";
let fallbackReason = null;
let encoderOutputNames = ["audio_codes.0", "audio_codes.1", "audio_codes.2"];
let decoderInputNames = ["audio_codes.0", "audio_codes.1", "audio_codes.2"];
let decoderOutputNames = ["audio_values"];

function post(msg, transfer = []) {
  self.postMessage(msg, transfer);
}

/** Probe for a real WebGPU adapter (fp32 ONNX works on any WebGPU adapter without shader-f16). */
async function probeWebGpu() {
  if (typeof navigator === "undefined" || !("gpu" in navigator)) {
    return { ok: false, reason: "WebGPU API unavailable; using CPU WASM fp32" };
  }
  try {
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) {
      return { ok: false, reason: "No WebGPU adapter found; using CPU WASM fp32" };
    }
    return { ok: true, reason: null };
  } catch (err) {
    return {
      ok: false,
      reason: `WebGPU probe failed (${err?.message || err}); using CPU WASM fp32`,
    };
  }
}

function buildReadyMeta() {
  return {
    modelId: MODEL_ID,
    sampleRate: SAMPLE_RATE,
    encoderOutputNames: [...encoderOutputNames],
    decoderInputNames: [...decoderInputNames],
    decoderOutputNames: [...decoderOutputNames],
  };
}

function postReady() {
  post({
    type: "ready",
    device: activeDevice,
    dtype: activeDtype,
    fallbackReason,
    meta: buildReadyMeta(),
  });
}

/** Coalesced single-flight load of SnacModel + SnacFeatureExtractor via shared Transformers.js pin. */
async function ensureLoaded(preferredDevice = null) {
  if (model && featureExtractor) return;
  if (!loadPromise) {
    loadPromise = (async () => {
      const mod = await import(TRANSFORMERS_URL);
      transformers = mod;
      mod.env.allowLocalModels = false;

      const onProgress = (p) => post({ type: "progress", p });

      let wantDevice = "wasm";
      const wantDtype = "fp32";
      let reason = null;

      if (preferredDevice === "wasm") {
        reason = "CPU WASM fp32 explicitly requested";
      } else {
        const probe = await probeWebGpu();
        if (probe.ok) {
          wantDevice = "webgpu";
        } else {
          reason = probe.reason;
        }
      }

      let loadedModel = null;
      try {
        loadedModel = await mod.SnacModel.from_pretrained(MODEL_ID, {
          device: wantDevice,
          dtype: wantDtype,
          progress_callback: onProgress,
        });
      } catch (err) {
        if (wantDevice === "webgpu") {
          reason = `WebGPU fp32 init failed (${err?.message || err}); fell back to CPU WASM fp32`;
          wantDevice = "wasm";
          loadedModel = await mod.SnacModel.from_pretrained(MODEL_ID, {
            device: "wasm",
            dtype: "fp32",
            progress_callback: onProgress,
          });
        } else {
          throw err;
        }
      }

      const loadedExtractor = await mod.SnacFeatureExtractor.from_pretrained(MODEL_ID, {
        progress_callback: onProgress,
      });

      const encNames = loadedModel?.sessions?.encoder_model?.outputNames;
      const decInNames = loadedModel?.sessions?.decoder_model?.inputNames;
      const decOutNames = loadedModel?.sessions?.decoder_model?.outputNames;
      if (Array.isArray(encNames) && encNames.length === 3) {
        encoderOutputNames = [...encNames];
      }
      if (Array.isArray(decInNames) && decInNames.length === 3) {
        decoderInputNames = [...decInNames];
      }
      if (Array.isArray(decOutNames) && decOutNames.length >= 1) {
        decoderOutputNames = [...decOutNames];
      }

      model = loadedModel;
      featureExtractor = loadedExtractor;
      activeDevice = wantDevice;
      activeDtype = wantDtype;
      fallbackReason = reason;
    })().catch((err) => {
      loadPromise = null;
      model = null;
      featureExtractor = null;
      throw err;
    });
  }
  await loadPromise;
}

/** Extract 3 hierarchical integer codebooks [coarse 12Hz, mid 24Hz, fine 48Hz] from a 24 kHz mono clip. */
async function encodeAudio(audio) {
  await ensureLoaded();
  const pcm = audio instanceof Float32Array ? audio : Float32Array.from(audio || []);
  if (!pcm.length) {
    throw new Error("Audio input is empty — load or record a 24 kHz clip first.");
  }
  const t0 = performance.now();
  const inputs = await featureExtractor(pcm);
  const encoded = await model.encode(inputs);
  const encodeMs = Math.round(performance.now() - t0);

  const codes = encoderOutputNames.map((name, idx) => {
    const tensor = encoded[name] ?? Object.values(encoded)[idx];
    if (!tensor?.data) {
      throw new Error(`Missing SNAC encoder output "${name}" at tier ${idx}.`);
    }
    const data = tensor.data;
    const arr = new Int32Array(data.length);
    for (let i = 0; i < data.length; i++) {
      arr[i] = clampCode(data[i]);
    }
    return arr;
  });

  const shapes = codes.map((c) => [1, c.length]);
  return { codes, shapes, encodeMs, inputSamples: pcm.length, durationSec: pcm.length / SAMPLE_RATE };
}

/** Decode 3-tier discrete token arrays (raw, ablated, or cross-spliced) back into 24 kHz mono PCM. */
async function decodeCodes(rawCodes, targetSamples = null) {
  await ensureLoaded();
  const norm = normalizeCodeTiers(rawCodes);
  const feeds = {};
  for (let t = 0; t < 3; t++) {
    const key = decoderInputNames[t];
    const big = BigInt64Array.from(norm[t], (v) => BigInt(v));
    feeds[key] = new transformers.Tensor("int64", big, [1, norm[t].length]);
  }

  const t0 = performance.now();
  const decoded = await model.decode(feeds);
  const decodeMs = Math.round(performance.now() - t0);

  const outTensor = decoded[decoderOutputNames[0]] ?? decoded.audio_values ?? Object.values(decoded)[0];
  if (!outTensor?.data) {
    throw new Error("SNAC decoder did not return audio_values.");
  }
  const fullPcm =
    outTensor.data instanceof Float32Array ? outTensor.data : Float32Array.from(outTensor.data);
  const rawDecodedSamples = fullPcm.length;
  const trimLen =
    Number.isFinite(Number(targetSamples)) && Number(targetSamples) > 0 && Number(targetSamples) < rawDecodedSamples
      ? Math.round(Number(targetSamples))
      : rawDecodedSamples;
  const pcm = fullPcm.slice(0, trimLen);
  return {
    pcm,
    rawDecodedSamples,
    outputSamples: pcm.length,
    durationSec: pcm.length / SAMPLE_RATE,
    decodeMs,
  };
}

// Serialize every ONNX Runtime session operation strictly FIFO to prevent concurrent WASM "Session already started".
let opQueue = Promise.resolve();

function enqueueOp(fn) {
  const next = opQueue.then(fn, fn);
  opQueue = next.catch(() => {});
  return next;
}

self.addEventListener("message", async (e) => {
  const msg = e.data || {};
  const { type, id } = msg;
  try {
    if (type === "load") {
      await ensureLoaded(msg.device ?? null);
      // Always emit ready even when already loaded so coalesced/retried callers never stall.
      postReady();
    } else if (type === "encode") {
      await enqueueOp(async () => {
        const res = await encodeAudio(msg.audio);
        const bitrate = computeBitrateStats(res.codes, res.durationSec);
        post(
          {
            type: "result",
            op: "encode",
            id,
            codes: res.codes,
            shapes: res.shapes,
            inputSamples: res.inputSamples,
            durationSec: res.durationSec,
            encodeMs: res.encodeMs,
            bitrate,
            device: activeDevice,
            dtype: activeDtype,
            fallbackReason,
          },
          [res.codes[0].buffer, res.codes[1].buffer, res.codes[2].buffer],
        );
      });
    } else if (type === "decode") {
      await enqueueOp(async () => {
        const res = await decodeCodes(msg.codes, msg.targetSamples ?? null);
        const wav = encodeMonoWav(res.pcm, SAMPLE_RATE, { normalize: false });
        post(
          {
            type: "result",
            op: "decode",
            id,
            pcm: res.pcm,
            wav,
            sampleRate: SAMPLE_RATE,
            rawDecodedSamples: res.rawDecodedSamples,
            outputSamples: res.outputSamples,
            durationSec: res.durationSec,
            decodeMs: res.decodeMs,
            device: activeDevice,
            dtype: activeDtype,
            fallbackReason,
          },
          [res.pcm.buffer, wav],
        );
      });
    } else if (type === "roundtrip") {
      await enqueueOp(async () => {
        const origPcm = msg.audio instanceof Float32Array ? msg.audio : Float32Array.from(msg.audio || []);
        const enc = await encodeAudio(origPcm);
        const dec = await decodeCodes(enc.codes, enc.inputSamples);
        const bitrate = computeBitrateStats(enc.codes, enc.durationSec);
        const quality = computeSnrAndResidual(origPcm, dec.pcm, SAMPLE_RATE);
        const wav = encodeMonoWav(dec.pcm, SAMPLE_RATE, { normalize: false });
        const residualWav = encodeMonoWav(quality.residual, SAMPLE_RATE, { normalize: false });

        post(
          {
            type: "result",
            op: "roundtrip",
            id,
            codes: enc.codes,
            shapes: enc.shapes,
            pcm: dec.pcm,
            wav,
            residual: quality.residual,
            residualWav,
            sampleRate: SAMPLE_RATE,
            inputSamples: enc.inputSamples,
            rawDecodedSamples: dec.rawDecodedSamples,
            outputSamples: dec.outputSamples,
            durationSec: enc.durationSec,
            encodeMs: enc.encodeMs,
            decodeMs: dec.decodeMs,
            totalMs: enc.encodeMs + dec.decodeMs,
            bitrate,
            quality: {
              snrDb: quality.snrDb,
              siSdrDb: quality.siSdrDb,
              correlation: quality.correlation,
              envelopeCorr: quality.envelopeCorr,
              rmsOriginal: quality.rmsOriginal,
              rmsReconstructed: quality.rmsReconstructed,
              rmsResidual: quality.rmsResidual,
              peakOriginal: quality.peakOriginal,
              peakReconstructed: quality.peakReconstructed,
              bandDeltaDb: quality.bandDeltaDb,
            },
            device: activeDevice,
            dtype: activeDtype,
            fallbackReason,
          },
          [
            enc.codes[0].buffer,
            enc.codes[1].buffer,
            enc.codes[2].buffer,
            dec.pcm.buffer,
            wav,
            quality.residual.buffer,
            residualWav,
          ],
        );
      });
    } else if (type === "dispose") {
      await enqueueOp(async () => {
        const old = model;
        model = null;
        featureExtractor = null;
        loadPromise = null;
        try {
          await old?.dispose?.();
        } catch {
          // Ignore ORT disposal errors on teardown.
        }
        post({ type: "disposed" });
      });
    }
  } catch (err) {
    console.error("[snac-24khz-audio-codec worker] error:", err);
    post({ type: "error", id, message: String(err?.message ?? err) });
  }
});
