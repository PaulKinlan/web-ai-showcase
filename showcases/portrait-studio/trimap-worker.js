// Pure-JS off-main-thread geometry & pixel-processing worker for Portrait Studio.
// Zero external dependencies and zero CDN imports: runs exact O(W*H) Euclidean Distance
// Transform trimap generation, hair-strand alpha feathering, and backdrop compositing
// strictly off the main thread so brush painting and slider tuning stay responsive (< 4 ms INP).

import {
  bilinearUpsampleSaliency,
  buildAlphaVisualRgba,
  buildTrimapFromSaliency,
  buildTrimapVisualRgba,
  compositePortraitMatte,
  summarizeTrimap,
} from "./portrait-core.mjs";

function post(msg, transfer = []) {
  self.postMessage(msg, transfer);
}

self.addEventListener("message", (event) => {
  const data = event.data || {};
  const { type, id } = data;
  try {
    if (type === "build-trimap") {
      const t0 = performance.now();
      const mask320 = data.mask320 instanceof Float32Array
        ? data.mask320
        : new Float32Array(data.mask320);
      const saliencyU8 = bilinearUpsampleSaliency(
        mask320,
        data.maskSide,
        data.drawW,
        data.drawH,
        data.width,
        data.height,
      );
      const trimap = buildTrimapFromSaliency(saliencyU8, data.width, data.height, {
        threshold: data.threshold,
        unknownBandPx: data.unknownBandPx,
        hairCrownBoost: data.hairCrownBoost,
      });
      const stats = summarizeTrimap(trimap);
      const ms = Math.round((performance.now() - t0) * 10) / 10;
      post(
        {
          type: "trimap-ready",
          id,
          width: data.width,
          height: data.height,
          saliencyU8,
          trimap,
          stats,
          ms,
        },
        [saliencyU8.buffer, trimap.buffer],
      );
    } else if (type === "rebuild-trimap") {
      const t0 = performance.now();
      const saliencyU8 = data.saliencyU8 instanceof Uint8Array
        ? data.saliencyU8
        : new Uint8Array(data.saliencyU8);
      const trimap = buildTrimapFromSaliency(saliencyU8, data.width, data.height, {
        threshold: data.threshold,
        unknownBandPx: data.unknownBandPx,
        hairCrownBoost: data.hairCrownBoost,
      });
      const stats = summarizeTrimap(trimap);
      const ms = Math.round((performance.now() - t0) * 10) / 10;
      post(
        {
          type: "trimap-ready",
          id,
          width: data.width,
          height: data.height,
          trimap,
          stats,
          ms,
        },
        [trimap.buffer],
      );
    } else if (type === "composite") {
      const t0 = performance.now();
      const sourceRgba = data.sourceRgba instanceof Uint8ClampedArray
        ? data.sourceRgba
        : new Uint8ClampedArray(data.sourceRgba);
      const alphaU8 = data.alphaU8 instanceof Uint8Array
        ? data.alphaU8
        : new Uint8Array(data.alphaU8);
      const trimap = data.trimap instanceof Uint8Array
        ? data.trimap
        : data.trimap
        ? new Uint8Array(data.trimap)
        : null;

      const { displayRgba, transparentRgba, effectiveAlpha } = compositePortraitMatte(
        sourceRgba,
        alphaU8,
        data.width,
        data.height,
        {
          backdropId: data.backdropId,
          featherPx: data.featherPx,
        },
      );
      const alphaVisRgba = buildAlphaVisualRgba(effectiveAlpha, data.width, data.height);
      const trimapVisRgba = trimap
        ? buildTrimapVisualRgba(sourceRgba, trimap, data.width, data.height)
        : null;
      const ms = Math.round((performance.now() - t0) * 10) / 10;

      const transfer = [
        displayRgba.buffer,
        transparentRgba.buffer,
        effectiveAlpha.buffer,
        alphaVisRgba.buffer,
      ];
      if (trimapVisRgba) transfer.push(trimapVisRgba.buffer);

      post(
        {
          type: "composite-ready",
          id,
          width: data.width,
          height: data.height,
          displayRgba,
          transparentRgba,
          effectiveAlpha,
          alphaVisRgba,
          trimapVisRgba,
          ms,
        },
        transfer,
      );
    }
  } catch (err) {
    post({
      type: "error",
      id: id ?? null,
      message: String(err?.message ?? err),
    });
  }
});
