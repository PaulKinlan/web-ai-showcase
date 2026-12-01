// Dedicated off-main-thread compositor worker for Colorize & Manga Ink Studio.
// Runs CIE-Lab chrominance/sepia/grayscale-preserve grading and procedural 45° halftone
// screentone + Informative Drawings ink + AnimeGAN cel-paint compositing off the UI thread,
// transferring ImageBitmaps back so interactive sliders keep main-thread INP crisp.

import {
  compositeMangaInk,
  desaturateToVintagePlate,
  gradeVintageColorize,
} from "./ink-color-core.mjs";

const buffers = {
  // Source plate pixel cache (for instant vintage grayscale preview & manga tone fallback)
  srcRgba: null,
  srcW: 0,
  srcH: 0,

  // DDColor full-res pixel caches
  ddGrayRgba: null,
  ddColorRgba: null,
  ddW: 0,
  ddH: 0,

  // Manga Ink + AnimeGAN pixel caches (resampled cleanly to common canvas dimensions)
  lineRgba: null,
  celRgba: null,
  mangaW: 0,
  mangaH: 0,
};

function bitmapToRgba(bitmap, targetW, targetH) {
  const w = targetW || bitmap.width;
  const h = targetH || bitmap.height;
  const c = new OffscreenCanvas(w, h);
  const ctx = c.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(bitmap, 0, 0, w, h);
  return ctx.getImageData(0, 0, w, h).data;
}

async function rgbaToBitmap(rgba, width, height) {
  return await createImageBitmap(new ImageData(rgba, width, height));
}

self.addEventListener("message", async (e) => {
  const msg = e.data;
  if (!msg || typeof msg !== "object") return;
  const { type, id } = msg;

  try {
    if (type === "setSource") {
      const bmp = msg.bitmap;
      const w = msg.w || bmp.width;
      const h = msg.h || bmp.height;
      const src = bitmapToRgba(bmp, w, h);
      bmp.close?.();
      buffers.srcRgba = src;
      buffers.srcW = w;
      buffers.srcH = h;
      buffers.ddGrayRgba = null;
      buffers.ddColorRgba = null;
      buffers.lineRgba = null;
      buffers.celRgba = null;

      const gray = desaturateToVintagePlate(src, w, h);
      const grayBmp = await rgbaToBitmap(gray, w, h);
      self.postMessage({ type: "sourceReady", id, grayBmp, w, h }, [grayBmp]);
      return;
    }

    if (type === "setDDColor") {
      const { grayBmp, colorBmp } = msg;
      const w = grayBmp.width;
      const h = grayBmp.height;
      buffers.ddGrayRgba = bitmapToRgba(grayBmp, w, h);
      buffers.ddColorRgba = bitmapToRgba(colorBmp, w, h);
      buffers.ddW = w;
      buffers.ddH = h;
      grayBmp.close?.();
      colorBmp.close?.();
      self.postMessage({ type: "ddReady", id, w, h });
      return;
    }

    if (type === "setMangaLayers") {
      const { lineBmp, celBmp, srcBmp } = msg;
      const w = lineBmp.width;
      const h = lineBmp.height;
      buffers.lineRgba = bitmapToRgba(lineBmp, w, h);
      buffers.celRgba = celBmp ? bitmapToRgba(celBmp, w, h) : null;
      if (srcBmp) {
        buffers.srcRgba = bitmapToRgba(srcBmp, w, h);
        buffers.srcW = w;
        buffers.srcH = h;
        srcBmp.close?.();
      }
      buffers.mangaW = w;
      buffers.mangaH = h;
      lineBmp.close?.();
      celBmp?.close?.();
      self.postMessage({ type: "mangaReady", id, w, h });
      return;
    }

    if (type === "gradeVintage") {
      if (!buffers.ddGrayRgba || !buffers.ddColorRgba) {
        self.postMessage({ type: "error", id, message: "DDColor layers not cached in compositor" });
        return;
      }
      const t0 = performance.now();
      const graded = gradeVintageColorize(
        buffers.ddGrayRgba,
        buffers.ddColorRgba,
        buffers.ddW,
        buffers.ddH,
        msg.opts || {},
      );
      const resultBmp = await rgbaToBitmap(graded.rgba, graded.width, graded.height);
      const ms = Math.round(performance.now() - t0);
      self.postMessage(
        {
          type: "result",
          id,
          mode: "vintage",
          resultBmp,
          w: graded.width,
          h: graded.height,
          meanChroma: graded.meanChroma,
          nanCount: graded.nanCount,
          ms,
        },
        [resultBmp],
      );
      return;
    }

    if (type === "renderManga") {
      if (!buffers.lineRgba) {
        self.postMessage({ type: "error", id, message: "Line-art layer not cached in compositor" });
        return;
      }
      const t0 = performance.now();
      const comp = compositeMangaInk({
        lineRgba: buffers.lineRgba,
        celRgba: buffers.celRgba,
        srcRgba: buffers.srcW === buffers.mangaW && buffers.srcH === buffers.mangaH ? buffers.srcRgba : null,
        width: buffers.mangaW,
        height: buffers.mangaH,
        ...(msg.opts || {}),
      });
      const resultBmp = await rgbaToBitmap(comp.rgba, comp.width, comp.height);
      const ms = Math.round(performance.now() - t0);
      self.postMessage(
        {
          type: "result",
          id,
          mode: "manga",
          resultBmp,
          w: comp.width,
          h: comp.height,
          inkCoverage: comp.inkCoverage,
          halftoneCoverage: comp.halftoneCoverage,
          nanCount: comp.nanCount,
          ms,
        },
        [resultBmp],
      );
      return;
    }

    if (type === "dispose") {
      buffers.srcRgba = null;
      buffers.ddGrayRgba = null;
      buffers.ddColorRgba = null;
      buffers.lineRgba = null;
      buffers.celRgba = null;
      self.postMessage({ type: "disposed", id });
    }
  } catch (err) {
    self.postMessage({ type: "error", id, message: String(err?.message ?? err) });
  }
});
