// Pure ESM Off-Main-Thread Compositor, Optical Motion Tracker & BiRefNet Alpha Fusion Worker.
// Keeps every per-pixel blur, Color Pop, Transparent Cutout, SAD motion estimation, and alpha
// fusion strictly off the main thread using transferable ArrayBuffers.

import {
  compositeEffectFrame,
  estimateFrameMotionShift,
  extractMaskMetrics,
  fuseBirefnetAlphaIntoMask,
  rgbaToLumaUint8,
} from "./motion-core.mjs";

self.addEventListener("message", (event) => {
  const msg = event.data;
  if (!msg || typeof msg !== "object") return;

  try {
    if (msg.type === "composite") {
      const t0 = performance.now();
      const srcRgba = new Uint8ClampedArray(msg.srcRgba);
      const maskU8 = msg.mask ? new Uint8Array(msg.mask) : null;
      const { displayRgba, exportRgba } = compositeEffectFrame(
        srcRgba,
        maskU8,
        msg.width,
        msg.height,
        msg.options || {},
      );
      self.postMessage(
        {
          type: "composited",
          id: msg.id,
          displayRgba: displayRgba.buffer,
          exportRgba: exportRgba.buffer,
          width: msg.width,
          height: msg.height,
          ms: Number((performance.now() - t0).toFixed(1)),
        },
        [displayRgba.buffer, exportRgba.buffer],
      );
      return;
    }

    if (msg.type === "track-shift") {
      const t0 = performance.now();
      const prevLuma = rgbaToLumaUint8(new Uint8ClampedArray(msg.prevRgba), msg.width, msg.height);
      const currLuma = rgbaToLumaUint8(new Uint8ClampedArray(msg.currRgba), msg.width, msg.height);
      const shift = estimateFrameMotionShift(
        prevLuma,
        currLuma,
        msg.width,
        msg.height,
        msg.prevBbox,
        msg.searchRadius || 48,
      );
      self.postMessage({
        type: "shifted",
        id: msg.id,
        shift,
        ms: Number((performance.now() - t0).toFixed(1)),
      });
      return;
    }

    if (msg.type === "fuse-birefnet") {
      const t0 = performance.now();
      const samMask = new Uint8Array(msg.samMask);
      const biAlpha = new Uint8Array(msg.birefnetAlpha);
      const fused = fuseBirefnetAlphaIntoMask(
        samMask,
        msg.width,
        msg.height,
        biAlpha,
        msg.birefnetSize || 512,
        msg.cropBox,
        msg.blendWeight ?? 0.85,
      );
      const metrics = extractMaskMetrics(fused, msg.width, msg.height, 128);
      self.postMessage(
        {
          type: "fused",
          id: msg.id,
          fusedAlpha: fused.buffer,
          metrics,
          ms: Number((performance.now() - t0).toFixed(1)),
        },
        [fused.buffer],
      );
      return;
    }
  } catch (err) {
    self.postMessage({
      type: "error",
      id: msg.id,
      message: err?.message || String(err),
    });
  }
});
