// Ink Notes — Stage 3 TrOCR Handwritten Line Recognition Web Worker
// Model:   Xenova/trocr-small-handwritten (task: image-to-text, 64.0 MB q8, MIT)
// Runtime: Shared ../../lib/webai.js Transformers.js 3.7.5 CPU WASM (zero new runtime pins)
// Protocol: Typed WorkerClient/serveWorker protocol via ../../lib/worker-protocol.js
//           with live token streaming via TextStreamer.

import { loadPipeline, TRANSFORMERS_URL } from "../../lib/webai.js";
import { serveWorker } from "../../lib/worker-protocol.js";

let pipe = null;
let mod = null;
let device = "wasm";
let loadPromise = null;

async function ensureLoaded(onProgress, signal) {
  if (pipe) return { device, loadMs: 0 };
  if (loadPromise) return loadPromise;

  loadPromise = (async () => {
    const t0 = performance.now();
    mod = await import(TRANSFORMERS_URL);
    const loaded = await loadPipeline({
      task: "image-to-text",
      model: "Xenova/trocr-small-handwritten",
      backend: "wasm",
      dtype: "q8",
      onProgress: (p) => onProgress?.(p),
    });

    if (signal?.aborted) {
      await loaded.pipe?.dispose?.().catch?.(() => {});
      throw signal.reason ?? new DOMException("Aborted", "AbortError");
    }

    pipe = loaded.pipe;
    device = loaded.device || "wasm";
    return { device, loadMs: Math.round(performance.now() - t0) };
  })();

  try {
    return await loadPromise;
  } finally {
    loadPromise = null;
  }
}

serveWorker({
  methods: {
    async load(_payload, { signal, onProgress }) {
      return ensureLoaded(onProgress, signal);
    },

    async recognize(payload, { signal, onProgress }) {
      const imageUrl = payload?.imageUrl;
      if (!imageUrl || typeof imageUrl !== "string") {
        throw new Error("TrOCR recognize requires a cropped line image data URL");
      }

      await ensureLoaded(onProgress, signal);
      if (signal?.aborted) throw signal.reason ?? new DOMException("Aborted", "AbortError");

      const { TextStreamer } = mod;
      const t0 = performance.now();
      let tokenCount = 0;

      const streamer = new TextStreamer(pipe.tokenizer, {
        skip_prompt: true,
        skip_special_tokens: true,
        callback_function: (token) => {
          if (!token || signal?.aborted) return;
          onProgress?.({
            status: "token",
            lineId: payload?.lineId || null,
            token,
            t: Math.round(performance.now() - t0),
            i: tokenCount++,
          });
        },
      });

      const maxNewTokens = Math.max(8, Math.min(72, Number(payload?.maxTokens) || 48));
      const out = await pipe(imageUrl, {
        max_new_tokens: maxNewTokens,
        streamer,
      });

      const text = (Array.isArray(out) ? out[0]?.generated_text : out?.generated_text) ?? "";
      const ms = Math.round(performance.now() - t0);
      return {
        lineId: payload?.lineId || null,
        text: text.trim(),
        tokens: tokenCount,
        ms,
        device,
      };
    },
  },

  async onDispose() {
    const p = pipe;
    pipe = null;
    loadPromise = null;
    if (p && typeof p.dispose === "function") {
      await p.dispose().catch(() => {});
    }
  },
});
