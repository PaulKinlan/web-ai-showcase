// Photo Geo-Detective Optional Stage 2 Dedicated Web Worker — Qwen3.5-0.8B VLM (Apache-2.0)
//
// Model:    onnx-community/Qwen3.5-0.8B-ONNX (qwen3_5, Apache-2.0, ~666.1 MB q4f16 WebGPU)
// Runtime:  Local escape-hatch pin to @huggingface/transformers@4.3.2 (scoped strictly to this worker)
//           because model_type "qwen3_5" / Qwen3_5ForConditionalGeneration requires Transformers.js >= 4.3.2.
// Caching:  Resumable SHA-256-verified prefetch into "transformers-cache" via ../../lib/model-prefetch.mjs.
// Fallback: Stage 1 GeoCLIP runs standalone on CPU WASM when WebGPU is absent.

import { prefetchModel } from "../../lib/model-prefetch.mjs";
import { QWEN35_SIZE_MB } from "./geo-core.mjs";

const TRANSFORMERS_V4_URL =
  "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2";

let mod = null;
let processor = null;
let model = null;
let activeDtype = "q4f16";
let loadPromise = null;
let activeAbortController = null;

let loadEpoch = 0;
let disposeEpoch = 0;
let opQueue = Promise.resolve();

function post(msg) {
  self.postMessage(msg);
}

function makeCancelledError() {
  const err = new Error("Qwen3.5 operation cancelled by dispose/reload epoch");
  err.cancelledByEpoch = true;
  err.isDisposed = true;
  return err;
}

function assertEpoch(myLoadEpoch, myDisposeEpoch) {
  if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
    throw makeCancelledError();
  }
}

function enqueueOp(fn) {
  const next = opQueue.then(fn, fn);
  opQueue = next.catch(() => {});
  return next;
}

const lastProgressAt = new Map();
function emitProgress(ev) {
  if (!ev) return;
  const status = ev.status || "progress";
  const file = String(ev.file || "");
  if (status === "progress") {
    const now = performance.now();
    const prev = lastProgressAt.get(file) || 0;
    const finished = ev.total && ev.loaded >= ev.total;
    if (!finished && now - prev < 180) return;
    lastProgressAt.set(file, now);
  }
  const progress =
    ev.total > 0 && Number.isFinite(ev.loaded)
      ? Math.min(100, (ev.loaded / ev.total) * 100)
      : status === "done"
        ? 100
        : 0;
  post({
    type: "progress",
    p: {
      status: status === "file-verifying" ? "progress" : status,
      name: "onnx-community/Qwen3.5-0.8B-ONNX",
      file,
      loaded: Number(ev.loaded || 0),
      total: Number(ev.total || 0),
      progress,
    },
  });
}

async function detectWebGpuF16() {
  if (typeof navigator === "undefined" || !("gpu" in navigator)) {
    throw new Error(
      "WebGPU is unavailable in this browser. Stage 1 GeoCLIP works standalone on CPU WebAssembly.",
    );
  }
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) {
    throw new Error(
      "No WebGPU adapter found on this device. Stage 1 GeoCLIP works standalone on CPU WebAssembly.",
    );
  }
  return Boolean(adapter.features?.has?.("shader-f16"));
}

async function releaseLoaded() {
  if (activeAbortController) {
    try {
      activeAbortController.abort(makeCancelledError());
    } catch { /* ignore */ }
    activeAbortController = null;
  }
  const prevModel = model;
  model = null;
  processor = null;
  try {
    await prevModel?.dispose?.();
  } catch { /* ignore */ }
}

async function ensureLoaded(reqDisposeEpoch) {
  if (reqDisposeEpoch !== disposeEpoch) throw makeCancelledError();
  if (model && processor) {
    return {
      device: "webgpu",
      dtype: activeDtype,
      sizeMB: QWEN35_SIZE_MB,
    };
  }
  if (loadPromise) return loadPromise;

  const myLoadEpoch = ++loadEpoch;
  const myDisposeEpoch = disposeEpoch;
  const ac = new AbortController();
  activeAbortController = ac;

  const task = (async () => {
    const hasF16 = await detectWebGpuF16();
    assertEpoch(myLoadEpoch, myDisposeEpoch);

    const q = hasF16 ? "q4f16" : "q4";
    activeDtype = q;

    const files = [
      "config.json",
      "generation_config.json",
      "preprocessor_config.json",
      "processor_config.json",
      "tokenizer_config.json",
      "tokenizer.json",
      `onnx/vision_encoder_${q}.onnx`,
      `onnx/vision_encoder_${q}.onnx_data`,
      `onnx/embed_tokens_${q}.onnx`,
      `onnx/embed_tokens_${q}.onnx_data`,
      `onnx/decoder_model_merged_${q}.onnx`,
      `onnx/decoder_model_merged_${q}.onnx_data`,
    ];

    await prefetchModel({
      modelId: "onnx-community/Qwen3.5-0.8B-ONNX",
      files,
      signal: ac.signal,
      onEvent: (ev) => {
        if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) return;
        emitProgress(ev);
      },
    });
    assertEpoch(myLoadEpoch, myDisposeEpoch);

    if (!mod) {
      mod = await import(TRANSFORMERS_V4_URL);
      mod.env.allowLocalModels = false;
    }
    assertEpoch(myLoadEpoch, myDisposeEpoch);

    const tInit = performance.now();
    const proc = await mod.AutoProcessor.from_pretrained("onnx-community/Qwen3.5-0.8B-ONNX", {
      progress_callback: (p) => emitProgress(p),
    });
    assertEpoch(myLoadEpoch, myDisposeEpoch);

    const ModelClass = mod.Qwen3_5ForConditionalGeneration || mod.AutoModelForImageTextToText;
    const loadedModel = await ModelClass.from_pretrained("onnx-community/Qwen3.5-0.8B-ONNX", {
      device: "webgpu",
      dtype: {
        embed_tokens: q,
        vision_encoder: q,
        decoder_model_merged: q,
      },
      progress_callback: (p) => emitProgress(p),
    });
    if (myLoadEpoch !== loadEpoch || myDisposeEpoch !== disposeEpoch) {
      await loadedModel?.dispose?.().catch(() => {});
      throw makeCancelledError();
    }

    processor = proc;
    model = loadedModel;
    if (activeAbortController === ac) activeAbortController = null;

    return {
      device: "webgpu",
      dtype: q,
      sizeMB: QWEN35_SIZE_MB,
      initMs: Math.round(performance.now() - tInit),
    };
  })();

  loadPromise = task;
  try {
    return await task;
  } finally {
    if (loadPromise === task) loadPromise = null;
  }
}

self.addEventListener("message", (event) => {
  const msg = event.data || {};

  if (msg.type === "dispose") {
    disposeEpoch += 1;
    loadEpoch += 1;
    loadPromise = null;
    if (activeAbortController) {
      try {
        activeAbortController.abort(makeCancelledError());
      } catch { /* ignore */ }
      activeAbortController = null;
    }
    enqueueOp(async () => {
      await releaseLoaded();
      post({ type: "disposed", id: msg.id ?? null });
    });
    return;
  }

  if (msg.type === "load") {
    const reqDisposeEpoch = disposeEpoch;
    enqueueOp(async () => {
      try {
        const info = await ensureLoaded(reqDisposeEpoch);
        if (reqDisposeEpoch !== disposeEpoch) return;
        post({ type: "ready", id: msg.id ?? null, ...info });
      } catch (err) {
        if (err?.cancelledByEpoch || err?.name === "AbortError" || reqDisposeEpoch !== disposeEpoch) {
          return;
        }
        post({
          type: "error",
          id: msg.id ?? null,
          message: String(err?.message || err || "Qwen3.5 load failed"),
        });
      }
    });
    return;
  }

  if (msg.type === "explain") {
    const reqDisposeEpoch = disposeEpoch;
    enqueueOp(async () => {
      try {
        await ensureLoaded(reqDisposeEpoch);
        if (reqDisposeEpoch !== disposeEpoch) return;

        const rgba = new Uint8ClampedArray(msg.rgbaBuffer);
        const width = Number(msg.width) || 384;
        const height = Number(msg.height) || 256;
        const rawImage = new mod.RawImage(rgba, width, height, 4).rgb();

        const topRegion = String(msg.topRegion || "").trim();
        const contextHint = topRegion
          ? `GeoCLIP ranked "${topRegion}" highest from raw pixels alone.`
          : "";
        const promptText =
          `You are a visual privacy auditor inspecting an EXIF-stripped photo. ${contextHint} ` +
          "Give 3 concise single-sentence clues visible in the image (signage, architecture, " +
          "skyline, geology, foliage, or infrastructure) that expose its location, plus 1 brief redaction tip. Plain text only, no Markdown.";

        const messages = [
          {
            role: "user",
            content: [
              { type: "image" },
              { type: "text", text: promptText },
            ],
          },
        ];

        const formatted = processor.apply_chat_template(messages, {
          add_generation_prompt: true,
          enable_thinking: false,
        });
        const inputs = await processor(formatted, rawImage);
        if (reqDisposeEpoch !== disposeEpoch) return;

        let streamed = "";
        let tokenCount = 0;
        let ttftMs = null;
        const tStart = performance.now();

        const streamer = new mod.TextStreamer(processor.tokenizer, {
          skip_prompt: true,
          skip_special_tokens: true,
          callback_function: (chunk) => {
            if (reqDisposeEpoch !== disposeEpoch) return;
            if (ttftMs == null) ttftMs = Math.round(performance.now() - tStart);
            tokenCount += 1;
            streamed += chunk;
            post({
              type: "token",
              id: msg.id ?? null,
              chunk,
              text: streamed,
              tokenCount,
            });
          },
        });

        await model.generate({
          ...inputs,
          max_new_tokens: Math.min(220, Math.max(64, Number(msg.maxNewTokens) || 168)),
          do_sample: false,
          streamer,
        });
        if (reqDisposeEpoch !== disposeEpoch) return;

        const genMs = Math.round(performance.now() - tStart);
        post({
          type: "explained",
          id: msg.id ?? null,
          text: streamed.trim(),
          tokenCount,
          ttftMs: ttftMs ?? genMs,
          genMs,
          dtype: activeDtype,
        });
      } catch (err) {
        if (err?.cancelledByEpoch || err?.name === "AbortError" || reqDisposeEpoch !== disposeEpoch) {
          return;
        }
        post({
          type: "error",
          id: msg.id ?? null,
          message: String(err?.message || err || "Qwen3.5 explanation failed"),
        });
      }
    });
  }
});
