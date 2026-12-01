// Pure ESM off-main-thread pixel redaction worker (Mosaic Pixelate, Gaussian Blur, Solid Black Bar).
// Uses transferable ArrayBuffers so scrubbing intensity/padding or painting manual privacy brush
// boxes never stalls the main UI thread or harms Interaction to Next Paint (INP).

import { applyRedactionsToRgba } from "./street-core.mjs";

self.addEventListener("message", (e) => {
  const { type, id, rgba, width, height, regions, options } = e.data || {};
  if (type !== "redact") return;
  try {
    const t0 = performance.now();
    const src = rgba instanceof Uint8ClampedArray ? rgba : new Uint8ClampedArray(rgba);
    const out = applyRedactionsToRgba(src, width, height, regions, options);
    const renderMs = Math.round((performance.now() - t0) * 10) / 10;
    self.postMessage(
      {
        type: "redacted",
        id,
        rgba: out.rgba,
        width,
        height,
        appliedCount: out.appliedCount,
        redactedCoveragePct: out.redactedCoveragePct,
        renderMs,
      },
      [out.rgba.buffer],
    );
  } catch (err) {
    self.postMessage({ type: "error", id, message: String(err?.message ?? err) });
  }
});
